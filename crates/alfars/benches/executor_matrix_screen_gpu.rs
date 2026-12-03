//! MatrixScreen pure-T1 GPU backend benchmark (optional `gpu` feature): pure
//! matrix date-parallel kernel (no suspension/limit freeze) via `cudarc` +
//! NVRTC, verified against a CPU scalar reference with an explicit parity gate.
//!
//! # Semantics (original T1 — NOT the production kernel)
//!
//! Pure matrix form (matrix-backtest-tiers §2): holding_weight = W[t−1],
//! trading_weight = ΔW unfiltered, bilateral cost same-period, no
//! suspension/limit freeze state machine. Per cell (kernel op order):
//!
//! ```text
//! t = 0: dw = W[0,i];      r = dw*(C[0,i]/E[0,i] - 1)
//! t > 0: dw = W[t,i]-W[t-1,i]; r = dw*(C[t,i]/E[t,i] - 1) + W[t-1,i]*(C[t,i]/C[t-1,i] - 1)
//! both:  r -= max(dw,0)*buy_rate + max(-dw,0)*sell_rate
//! ret[t] = Σ_i r   nav[0]=1, nav[t+1]=nav[t]*(1+ret[t]) (host-side compound)
//! ```
//!
//! Outputs are comparable to the production `t1_nav_flat` as throughput
//! only, never as P&L (the freeze semantics differ by design).
//!
//! # Parity gate (runs BEFORE any timing, both scales)
//!
//! GPU vs CPU scalar reference, FP64: max relative error ≤1e-12 on `ret`
//! AND on the compounded `nav`. Registered deviation (batch-1 report §5.2):
//! the GPU per-day reduction is a fixed lane-strided tree order, the CPU
//! reference is A-01 serial asset-ascending — tolerance parity is claimed,
//! bitwise parity is NOT. Gate failure = panic with the observed error.
//!
//! # Fixture
//!
//! xorshift64* mirroring `benches/executor_matrix_screen.rs:65-114`, 0% NaN
//! variant (original T1 has no mask concept; the incumbent bench's 1%
//! suspension spans exist for the production freeze path only). Improvement
//! over the batch-1 probe: prod scale (5000×7500) uses the SAME bit-exact
//! xorshift fixture — the probe's PCG64 deviation was pure-Python speed
//! pressure, which does not exist here.
//!
//! # Bench rows (both scales: 4000×250 bench, 5000×7500 prod)
//!
//! - `kernel_only`: panels resident, one `t1_orig_day` launch per iteration.
//! - `ten_bin_mirrored`: mirrors the incumbent bench's bin loop — host
//!   rescale + pageable H2D per bin (10 kernel calls per iteration).
//! - `ten_bin_resident`: panels uploaded once, per-bin rescale ON DEVICE via
//!   `scale_f64` (the fusion headroom named in the incumbent bench header).
//!
//! # Hard-skip (plan §5)
//!
//! No CUDA device / driver / NVRTC ⇒ the reason is printed and the bench
//! exits successfully without benchmarking — CI and GPU-less hosts stay
//! green.

use alfars::executor::gpu_t1::{GpuT1, compound_nav};
use alfars::executor::research::T1CostDecl;
use criterion::{Criterion, criterion_group, criterion_main};

const N_BINS: usize = 10;
const SEED: u64 = 0xB12_57A6E_4;
/// Parity tolerance (relative): registered deviation — lane-strided tree
/// order vs serial asset-ascending; NOT bitwise.
const PARITY_TOL: f64 = 1e-12;
/// (n_days, n_assets): bench scale, then prod scale.
const SCALES: [(usize, usize); 2] = [(250, 4000), (7500, 5000)];

/// Deterministic pseudo-random f64 in [0, 1) (xorshift64*; bit-exact port of
/// the incumbent bench fixture — same seed gives the same panels).
struct Lcg(u64);

impl Lcg {
    fn next_f64(&mut self) -> f64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        (x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// One screen panel, 0% NaN variant of the incumbent fixture: dense small
/// long weights (every lane touched every day), strictly positive closes and
/// exec prices, all row-major n_days × n_assets.
fn fixture(seed: u64, n_days: usize, n_assets: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut rng = Lcg(seed);
    let cells = n_days * n_assets;
    let mut weights = vec![0.0; cells];
    let mut closes = vec![0.0; cells];
    let mut execs = vec![0.0; cells];
    let mut base = vec![0.0; n_assets];
    for b in base.iter_mut() {
        *b = 5.0 + 95.0 * rng.next_f64();
    }
    for t in 0..n_days {
        for i in 0..n_assets {
            let o = t * n_assets + i;
            base[i] *= 1.0 + (rng.next_f64() - 0.5) * 0.04;
            closes[o] = base[i];
            execs[o] = base[i] * (1.0 + (rng.next_f64() - 0.5) * 0.002);
            weights[o] = (0.0005 * rng.next_f64()).max(0.0);
        }
    }
    (weights, closes, execs)
}

/// CPU scalar original-T1 reference: date-serial outer loop, serial
/// asset-ascending inner loop (A-01 order), FP64, one fused pass. The
/// per-cell operation sequence matches the CUDA kernel exactly (including
/// the predicated t=0 form and both `max` cost terms); only the per-day
/// summation order differs from the GPU's lane-strided tree reduce.
fn cpu_serial_original(
    weights: &[f64],
    closes: &[f64],
    execs: &[f64],
    n: usize,
    n_assets: usize,
    cost: &T1CostDecl,
) -> Vec<f64> {
    let buy_rate = cost.buy_fee + cost.buy_slippage;
    let sell_rate = cost.sell_fee + cost.sell_slippage;
    let mut ret = vec![0.0; n];
    for t in 0..n {
        let row = t * n_assets;
        let prev = if t > 0 { row - n_assets } else { row };
        let mut r_day = 0.0;
        for i in 0..n_assets {
            let w_t = weights[row + i];
            let w_p = if t > 0 { weights[prev + i] } else { 0.0 };
            let c_t = closes[row + i];
            let c_p = if t > 0 { closes[prev + i] } else { 1.0 };
            let e_t = execs[row + i];
            let dw = w_t - w_p;
            let mut r = dw * (c_t / e_t - 1.0);
            if t > 0 {
                r += w_p * (c_t / c_p - 1.0);
            }
            r -= dw.max(0.0) * buy_rate + (-dw).max(0.0) * sell_rate;
            r_day += r;
        }
        ret[t] = r_day;
    }
    ret
}

/// max_i |a_i − b_i| / max(|b_i|, 1e-30) — the probe's relative-error form.
fn max_rel_err(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "parity inputs must have equal length");
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs() / y.abs().max(1e-30))
        .fold(0.0, f64::max)
}

/// Parity gate (mirrors the incumbent `check_parity` pattern): GPU vs CPU
/// scalar reference on `ret` AND `nav`, tolerance ≤1e-12 relative, at the
/// given scale. Panics with the observed error on gate failure.
fn check_parity(
    gpu: &GpuT1,
    weights: &[f64],
    closes: &[f64],
    execs: &[f64],
    n_days: usize,
    n_assets: usize,
    cost: &T1CostDecl,
) {
    let ret_cpu = cpu_serial_original(weights, closes, execs, n_days, n_assets, cost);
    let nav_cpu = compound_nav(&ret_cpu);
    let panels = gpu
        .upload(weights, closes, execs, n_days, n_assets)
        .expect("parity panel upload succeeds");
    let ret_gpu = gpu
        .run_day_kernel(&panels, n_days, n_assets, cost)
        .expect("parity kernel launch succeeds");
    let nav_gpu = compound_nav(&ret_gpu);
    let ret_err = max_rel_err(&ret_gpu, &ret_cpu);
    let nav_err = max_rel_err(&nav_gpu, &nav_cpu);
    println!(
        "parity {n_assets}x{n_days}: ret max rel err {ret_err:.3e}, nav max rel err {nav_err:.3e} (gate <= {PARITY_TOL:.0e})"
    );
    assert!(
        ret_err <= PARITY_TOL,
        "GPU ret drifted from the CPU scalar reference: max rel err {ret_err:.3e} > {PARITY_TOL:.0e} ({n_assets}x{n_days})"
    );
    assert!(
        nav_err <= PARITY_TOL,
        "GPU nav drifted from the CPU scalar reference: max rel err {nav_err:.3e} > {PARITY_TOL:.0e} ({n_assets}x{n_days})"
    );
}

fn bench(c: &mut Criterion) {
    // Hard-skip (plan §5): no GPU/driver/NVRTC ⇒ printed reason, success.
    let gpu = match GpuT1::new() {
        Ok(gpu) => gpu,
        Err(error) => {
            println!("executor_matrix_screen_gpu: hard-skip — {error}");
            return;
        }
    };
    let cost = T1CostDecl::defaults();
    let mut group = c.benchmark_group("executor_matrix_screen_gpu");
    for (n_days, n_assets) in SCALES {
        let cells = n_days * n_assets;
        let (weights, closes, execs) = fixture(SEED, n_days, n_assets);
        // The parity gate runs BEFORE any timing at each scale.
        check_parity(&gpu, &weights, &closes, &execs, n_days, n_assets, &cost);
        let panels = gpu
            .upload(&weights, &closes, &execs, n_days, n_assets)
            .expect("bench panel upload succeeds");
        let label = format!("{n_assets}x{n_days}");
        group.bench_function(format!("kernel_only_{label}"), |b| {
            b.iter(|| {
                let ret = gpu
                    .run_day_kernel(&panels, n_days, n_assets, &cost)
                    .expect("kernel launch succeeds");
                let _ = std::hint::black_box(ret);
            })
        });
        group.bench_function(format!("ten_bin_mirrored_{label}"), |b| {
            b.iter(|| {
                // Incumbent-mirrored: per-bin host rescale + pageable H2D.
                for bin in 0..N_BINS {
                    let scale = 1.0 + bin as f64 * 0.001;
                    let w: Vec<f64> = weights.iter().map(|x| x * scale).collect();
                    let w_dev = gpu
                        .upload_weights(&w, n_days, n_assets)
                        .expect("per-bin weights upload succeeds");
                    let ret = gpu
                        .run_day_kernel_w(&w_dev, &panels, n_days, n_assets, &cost)
                        .expect("kernel launch succeeds");
                    let _ = std::hint::black_box(ret);
                }
            })
        });
        group.bench_function(format!("ten_bin_resident_{label}"), |b| {
            b.iter(|| {
                // Device-resident: panels uploaded once, per-bin rescale on
                // device via scale_f64.
                for bin in 0..N_BINS {
                    let scale = 1.0 + bin as f64 * 0.001;
                    let w_dev = gpu
                        .scale_weights(&panels.weights, scale, cells)
                        .expect("on-device rescale succeeds");
                    let ret = gpu
                        .run_day_kernel_w(&w_dev, &panels, n_days, n_assets, &cost)
                        .expect("kernel launch succeeds");
                    let _ = std::hint::black_box(ret);
                }
            })
        });
    }
    group.finish();
}

criterion_group!(benches, bench);
criterion_main!(benches);
