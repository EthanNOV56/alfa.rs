//! MatrixScreen T1 kernel benchmark: single-core SIMD full-plane rewrite of
//! `t1_nav_flat` — **implemented, measured, rejected, and preserved here as a
//! documented performance detour** (the production kernel stays date-serial).
//! Fixture is an in-memory constructed 4000-asset × 250-day × 10-bin panel.
//!
//! # Measurement record (2026-08-19, criterion, 100 samples)
//!
//! Hardware: Intel(R) Core(TM) Ultra 9 285H (16 CPUs), 30 GB RAM, single
//! thread (all three forms are single-threaded; packed SSE2/AVX ops
//! `divpd`/`mulpd`/`maxpd` confirmed present in the optimized plane binary
//! via objdump — SIMD did engage, it just did not pay).
//! Fixture: 4000 assets × 250 days × 10 bin variants per iteration;
//! dense small long weights (every lane touched every day) + suspension
//! spans (NaN exec) for 1% of assets at staggered windows (freeze path
//! exercised). Per-iteration work = 10 kernel calls over a 1.0M-cell panel.
//!
//! | form | wall time | vs serial |
//! |---|---|---|
//! | serial kernel (production) | ~51.2 ms | 1.0× |
//! | plane SIMD v1 (per-asset column walk Phase A) | ~170.6 ms | 3.3× SLOWER |
//! | plane SIMD v2 (day-major Phase A + active-chunk gating) | ~121.5 ms | 2.4× SLOWER |
//!
//! numpy cross-check (same machine, same scale/shape, per-10-bins with the
//! same per-bin rescale on both sides; numpy 2.4.3): naive op-by-op
//! ~175.5 ms, fused preallocated `out=` form ~89.8 ms — the serial Rust
//! kernel beats best-case numpy 1.8×, confirming the hardware and the
//! serial algorithm are NOT the bottleneck; the plane form was the slow
//! one (numpy materializes intermediate planes per op, ~8 plane passes
//! even fused; the serial Rust kernel fuses everything into one streaming
//! pass). Independent pure-NumPy parity is maintained in
//! `py-alfars/tests/oracles/t1_backtest_oracle.py`.
//!
//! Verdict: the kernel is memory-bound, not FP-bound. The plane form pays
//! 2×n×assets f64 plane writes + re-reads (16 MB round-trip at this scale)
//! and per-chunk copy overhead; SIMD lane gains on the two divisions per
//! cell cannot cover that traffic, and in sparse regimes (real layered
//! matrices are ~1/bins dense per layer) the serial kernel's early-continue
//! skips the FP work entirely. Root causes documented: v1's Phase A walked
//! the row-major planes column-wise (32 KB stride per step); v2 fixed the
//! orientation and added chunk-level activity gating — still underwater.
//! If this kernel ever becomes hot for real (mine-phase bulk screening),
//! the money is in (a) fusing the bins+long-short+legs matrices over the
//! SHARED price streams inside `run_matrix` (price rows are re-streamed per
//! matrix today — ÷~4 traffic), and (b) parallelism ACROSS factors at the
//! pipeline level, not SIMD within one screen.
//!
//! `scalar_reference` is a byte-faithful copy of the pre-vectorization
//! kernel kept INSIDE this bench file, so the before/after comparison
//! survives kernel rewrites; `plane_simd_reference` is the rejected plane
//! form (v2), kept for future re-measurement on different hardware/scale.
//! The setup asserts all three forms agree BITWISE on the fixture before
//! timing anything.

use alfars::executor::{NavMode, T1CostDecl, t1_nav_flat_core};
use criterion::{Criterion, criterion_group, criterion_main};

const N_ASSETS: usize = 4000;
const N_DAYS: usize = 250;
const N_BINS: usize = 10;

/// Deterministic pseudo-random f64 in [0, 1) (xorshift64*; reproducible
/// fixture, no external data, no rand dependency).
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

/// One screen panel: dense small long weights (every lane touched every
/// day), strictly positive closes, and suspension spans (NaN exec) for 1%
/// of the assets at staggered day windows to exercise the freeze path.
/// Returns (weights, closes, execs), all row-major n_days × n_assets.
fn fixture(seed: u64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut rng = Lcg(seed);
    let cells = N_DAYS * N_ASSETS;
    let mut weights = vec![0.0; cells];
    let mut closes = vec![0.0; cells];
    let mut execs = vec![0.0; cells];
    // Per-asset base price drifting daily; weights dense in [0, 0.0005].
    let mut base = vec![0.0; N_ASSETS];
    for b in base.iter_mut() {
        *b = 5.0 + 95.0 * rng.next_f64();
    }
    for t in 0..N_DAYS {
        for i in 0..N_ASSETS {
            let o = t * N_ASSETS + i;
            base[i] *= 1.0 + (rng.next_f64() - 0.5) * 0.04;
            closes[o] = base[i];
            execs[o] = base[i] * (1.0 + (rng.next_f64() - 0.5) * 0.002);
            // Slow weight drift ⇒ most lanes trade a small ΔW every day.
            weights[o] = (0.0005 * rng.next_f64()).max(0.0);
        }
    }
    // Suspension spans: asset i (i % 100 == 0) suspends for 10 days
    // starting at a staggered day; exec goes NaN (cr-068 freeze input).
    for i in (0..N_ASSETS).step_by(100) {
        let start = 20 + (i / 100) % 200;
        for t in start..(start + 10).min(N_DAYS) {
            execs[t * N_ASSETS + i] = f64::NAN;
        }
    }
    (weights, closes, execs)
}

// --- Pre-vectorization kernel reference (byte-faithful copy of the
// working-tree `t1_nav_flat` before the B12 stage-4 rewrite; bench-only).
// Kept so the before/after wall-time comparison runs in one process.

#[derive(Debug, Clone, PartialEq)]
struct RefFreezeEvent {
    instrument: usize,
    start: usize,
    end: Option<usize>,
    days: usize,
}

struct RefNav {
    nav: Vec<f64>,
    ret: Vec<f64>,
    freeze_events: Vec<RefFreezeEvent>,
}

#[allow(
    clippy::too_many_arguments,
    reason = "Scalar reference mirrors t1_nav_flat_core parameter list for bitwise benchmark parity"
)]
fn t1_nav_flat_scalar_reference(
    weights: &[f64],
    closes: &[f64],
    exec_prices: &[f64],
    n: usize,
    n_assets: usize,
    cost: &T1CostDecl,
    capital: f64,
    nav_mode: NavMode,
    prev_weights: Option<&[f64]>,
    prev_closes: Option<&[f64]>,
) -> Result<RefNav, String> {
    let mut ret = vec![0.0; n];
    let mut nav = vec![capital; n + 1];
    let mut cum_ret = 0.0;
    let mut effective: Vec<f64> = match prev_weights {
        Some(prev) => prev.to_vec(),
        None => vec![0.0; n_assets],
    };
    let mut last_close: Vec<Option<f64>> = match prev_closes {
        Some(prev) => prev
            .iter()
            .map(|value| (value.is_finite() && *value > 0.0).then_some(*value))
            .collect(),
        None => vec![None; n_assets],
    };
    let mut freeze_start: Vec<Option<usize>> = vec![None; n_assets];
    let mut freeze_events = Vec::new();
    for t in 0..n {
        let row_start = t * n_assets;
        let row_end = row_start + n_assets;
        let row = &weights[row_start..row_end];
        let mut r = 0.0;
        for i in 0..n_assets {
            let offset = row_start + i;
            let target = row[i];
            let holding = effective[i];
            let dw = target - holding;
            let exec = exec_prices[offset];
            let exec_ok = exec.is_finite() && exec > 0.0;
            if dw != 0.0 && !exec_ok {
                if freeze_start[i].is_none() {
                    freeze_start[i] = Some(t);
                }
                continue;
            }
            if let Some(start) = freeze_start[i].take() {
                freeze_events.push(RefFreezeEvent {
                    instrument: i,
                    start,
                    end: Some(t - 1),
                    days: t - start,
                });
            }
            let close = closes[offset];
            let close_ok = close.is_finite() && close > 0.0;
            if holding != 0.0 {
                if !close_ok {
                    return Err(format!(
                        "t1 kernel: close must be finite positive when held (t={t}, i={i}, got {close})"
                    ));
                }
                if let Some(denominator) = last_close[i] {
                    r += holding * (close / denominator - 1.0);
                }
            }
            if dw != 0.0 {
                if !close_ok {
                    return Err(format!(
                        "t1 kernel: close must be finite positive when traded (t={t}, i={i}, got {close})"
                    ));
                }
                r += dw * (close / exec - 1.0);
                let buy_rate = cost.buy_fee + cost.buy_slippage;
                let sell_rate = cost.sell_fee + cost.sell_slippage;
                r -= dw.max(0.0) * buy_rate + (-dw).max(0.0) * sell_rate;
            }
            if close_ok {
                last_close[i] = Some(close);
            }
            effective[i] = target;
        }
        ret[t] = r;
        match nav_mode {
            NavMode::Compound => nav[t + 1] = nav[t] * (1.0 + r),
            NavMode::Additive => {
                cum_ret += r;
                nav[t + 1] = capital * (1.0 + cum_ret);
            }
        }
    }
    for (i, start) in freeze_start.iter().enumerate() {
        if let Some(start) = start {
            freeze_events.push(RefFreezeEvent {
                instrument: i,
                start: *start,
                end: None,
                days: n - start,
            });
        }
    }
    Ok(RefNav {
        nav,
        ret,
        freeze_events,
    })
}

// --- Rejected full-plane SIMD form (B12 stage 4 v2; measured 121.5 ms vs
// 51.2 ms serial on this fixture — see the header measurement record).
// Bench-local reference for future re-measurement; NOT production code.

/// Fixed SIMD width of the vectorized day pass: four f64 lanes per chunk.
const T1_LANES: usize = 4;

struct T1Lane {
    hold: f64,
    trade: f64,
    cost: f64,
    violation: bool,
}

/// Per-lane contribution math: the exact FP operation sequence of the
/// scalar kernel cell, expressed branch-free so the fixed-width chunk loop
/// auto-vectorizes (selects only — never 0/1 multiplication — so a NaN
/// lane blends to exactly 0.0).
#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    reason = "Branch-free SIMD lane kernel accepts explicit per-cell inputs to avoid struct packing overhead"
)]
fn t1_lane(
    target: f64,
    holding: f64,
    close: f64,
    exec: f64,
    denominator: f64,
    has_baseline: bool,
    buy_rate: f64,
    sell_rate: f64,
) -> T1Lane {
    let dw = target - holding;
    let exec_ok = exec.is_finite() && exec > 0.0;
    let close_ok = close.is_finite() && close > 0.0;
    // Freeze judgment (A-06): trade required × exec price unavailable.
    let frozen = dw != 0.0 && !exec_ok;
    let touched = holding != 0.0 || dw != 0.0;
    // Fail-closed violation (E-2⑤): a non-frozen touched cell needs a
    // valid close; violation days are rescanned by `t1_day_violation`.
    let violation = !frozen && touched && !close_ok;
    let denominator = if has_baseline { denominator } else { 1.0 };
    let hold = if !frozen && holding != 0.0 && has_baseline && close_ok {
        holding * (close / denominator - 1.0)
    } else {
        0.0
    };
    let trade = if !frozen && dw != 0.0 {
        dw * (close / exec - 1.0)
    } else {
        0.0
    };
    let cost = if !frozen && dw != 0.0 {
        dw.max(0.0) * buy_rate + (-dw).max(0.0) * sell_rate
    } else {
        0.0
    };
    T1Lane {
        hold,
        trade,
        cost,
        violation,
    }
}

/// Violation-day rewalk: exceptional fail-closed day rescan raising the
/// scalar kernel's exact Err form/message/order.
#[cold]
fn t1_day_violation(
    t: usize,
    row: &[f64],
    close_row: &[f64],
    exec_row: &[f64],
    effective_row: &[f64],
) -> String {
    for i in 0..row.len() {
        let dw = row[i] - effective_row[i];
        let exec = exec_row[i];
        let exec_ok = exec.is_finite() && exec > 0.0;
        if dw != 0.0 && !exec_ok {
            continue;
        }
        let close = close_row[i];
        let close_ok = close.is_finite() && close > 0.0;
        if effective_row[i] != 0.0 && !close_ok {
            return format!(
                "t1 kernel: close must be finite positive when held (t={t}, i={i}, got {close})"
            );
        }
        if dw != 0.0 && !close_ok {
            return format!(
                "t1 kernel: close must be finite positive when traded (t={t}, i={i}, got {close})"
            );
        }
    }
    unreachable!("t1 kernel: violation-day rewalk found no violating cell")
}

/// Full-plane SIMD kernel (stage 4 v2): Phase A materializes the state
/// planes day-major (selections only); Phase B computes the FP return plane
/// cell-independent over fixed-width chunks with active-chunk gating;
/// per-day reduction serial asset-ascending (A-01 fixed order); freeze
/// events extracted from the mask plane afterwards. Bitwise identical to
/// the scalar reference (asserted in `check_parity`).
#[allow(
    clippy::too_many_arguments,
    reason = "Plane SIMD reference mirrors t1_nav_flat_core parameter list for bitwise benchmark parity"
)]
fn t1_nav_flat_plane_simd(
    weights: &[f64],
    closes: &[f64],
    exec_prices: &[f64],
    n: usize,
    n_assets: usize,
    cost: &T1CostDecl,
    capital: f64,
    nav_mode: NavMode,
    prev_weights: Option<&[f64]>,
    prev_closes: Option<&[f64]>,
) -> Result<RefNav, String> {
    let buy_rate = cost.buy_fee + cost.buy_slippage;
    let sell_rate = cost.sell_fee + cost.sell_slippage;
    let words = n_assets.div_ceil(64);
    // ---- Phase A: state-plane materialization (selections/copies only).
    let mut effective = vec![0.0; n * n_assets];
    let mut last_close = vec![0.0; n * n_assets];
    let mut freeze_plane = vec![0u64; n * words];
    let mut active_plane = vec![0u64; n * words];
    let mut eff_state: Vec<f64> = match prev_weights {
        Some(prev) => prev.to_vec(),
        None => vec![0.0; n_assets],
    };
    let mut lc_state: Vec<f64> = match prev_closes {
        Some(prev) => prev
            .iter()
            .map(|value| {
                if value.is_finite() && *value > 0.0 {
                    *value
                } else {
                    0.0
                }
            })
            .collect(),
        None => vec![0.0; n_assets],
    };
    for t in 0..n {
        let row_start = t * n_assets;
        for i in 0..n_assets {
            let o = row_start + i;
            let target = weights[o];
            let exec = exec_prices[o];
            let eff = eff_state[i];
            // Freeze judgment (A-06): trade required × exec unavailable.
            let frozen = target - eff != 0.0 && !(exec.is_finite() && exec > 0.0);
            effective[o] = eff;
            last_close[o] = lc_state[i];
            if frozen {
                freeze_plane[t * words + i / 64] |= 1u64 << (i % 64);
            } else {
                if target != eff || eff != 0.0 {
                    active_plane[t * words + i / 64] |= 1u64 << (i % 64);
                }
                eff_state[i] = target;
                let close = closes[o];
                if close.is_finite() && close > 0.0 {
                    lc_state[i] = close;
                }
            }
        }
    }
    // ---- Phase B: FP return plane, fully cell-independent; inactive
    // chunks (all lanes flat or frozen) skipped — their contributions are
    // exact zeros and they never violate.
    let mut ret = vec![0.0; n];
    let mut nav = vec![capital; n + 1];
    let mut cum_ret = 0.0;
    let mut hold_leg = vec![0.0; n_assets];
    let mut trade_leg = vec![0.0; n_assets];
    let mut cost_leg = vec![0.0; n_assets];
    for t in 0..n {
        let row_start = t * n_assets;
        let row_end = row_start + n_assets;
        let row = &weights[row_start..row_end];
        let close_row = &closes[row_start..row_end];
        let exec_row = &exec_prices[row_start..row_end];
        let hold_row = &effective[row_start..row_end];
        let denom_row = &last_close[row_start..row_end];
        let active_row = &active_plane[t * words..t * words + words];
        hold_leg.fill(0.0);
        trade_leg.fill(0.0);
        cost_leg.fill(0.0);
        let mut violations = 0u32;
        let n_chunks = n_assets / T1_LANES;
        for chunk in 0..n_chunks {
            let base = chunk * T1_LANES;
            // base is a multiple of T1_LANES, so the nibble never straddles
            // a 64-bit word boundary.
            let nibble = (active_row[base / 64] >> (base % 64)) & ((1u64 << T1_LANES) - 1);
            if nibble == 0 {
                continue;
            }
            let target: [f64; T1_LANES] = row[base..base + T1_LANES].try_into().unwrap();
            let holding: [f64; T1_LANES] = hold_row[base..base + T1_LANES].try_into().unwrap();
            let close: [f64; T1_LANES] = close_row[base..base + T1_LANES].try_into().unwrap();
            let exec: [f64; T1_LANES] = exec_row[base..base + T1_LANES].try_into().unwrap();
            let baseline: [f64; T1_LANES] = denom_row[base..base + T1_LANES].try_into().unwrap();
            let mut hold_out = [0.0; T1_LANES];
            let mut trade_out = [0.0; T1_LANES];
            let mut cost_out = [0.0; T1_LANES];
            for k in 0..T1_LANES {
                let lane = t1_lane(
                    target[k],
                    holding[k],
                    close[k],
                    exec[k],
                    baseline[k],
                    baseline[k] != 0.0,
                    buy_rate,
                    sell_rate,
                );
                hold_out[k] = lane.hold;
                trade_out[k] = lane.trade;
                cost_out[k] = lane.cost;
                violations += lane.violation as u32;
            }
            hold_leg[base..base + T1_LANES].copy_from_slice(&hold_out);
            trade_leg[base..base + T1_LANES].copy_from_slice(&trade_out);
            cost_leg[base..base + T1_LANES].copy_from_slice(&cost_out);
        }
        // Tail lanes: identical per-lane math, scalar form.
        for i in n_chunks * T1_LANES..n_assets {
            if active_row[i / 64] >> (i % 64) & 1 == 0 {
                continue;
            }
            let lane = t1_lane(
                row[i],
                hold_row[i],
                close_row[i],
                exec_row[i],
                denom_row[i],
                denom_row[i] != 0.0,
                buy_rate,
                sell_rate,
            );
            hold_leg[i] = lane.hold;
            trade_leg[i] = lane.trade;
            cost_leg[i] = lane.cost;
            violations += lane.violation as u32;
        }
        if violations > 0 {
            return Err(t1_day_violation(t, row, close_row, exec_row, hold_row));
        }
        // Fixed-order reduction (A-01: serial, asset-ascending).
        let mut r = 0.0;
        for i in 0..n_assets {
            r += hold_leg[i];
            r += trade_leg[i];
            r -= cost_leg[i];
        }
        ret[t] = r;
        match nav_mode {
            NavMode::Compound => nav[t + 1] = nav[t] * (1.0 + r),
            NavMode::Additive => {
                cum_ret += r;
                nav[t + 1] = capital * (1.0 + cum_ret);
            }
        }
    }
    // Freeze events from the mask plane: per-asset maximal runs; closed
    // spans ordered by (resume day, instrument) via stable sort by end day,
    // then unclosed spans by instrument ascending — reproducing the scalar
    // kernel's day-scan push order exactly.
    let mut closed: Vec<RefFreezeEvent> = Vec::new();
    let mut unclosed: Vec<RefFreezeEvent> = Vec::new();
    for i in 0..n_assets {
        let mut t = 0;
        while t < n {
            if freeze_plane[t * words + i / 64] >> (i % 64) & 1 == 1 {
                let start = t;
                while t < n && freeze_plane[t * words + i / 64] >> (i % 64) & 1 == 1 {
                    t += 1;
                }
                let days = t - start;
                if t == n {
                    unclosed.push(RefFreezeEvent {
                        instrument: i,
                        start,
                        end: None,
                        days,
                    });
                } else {
                    closed.push(RefFreezeEvent {
                        instrument: i,
                        start,
                        end: Some(t - 1),
                        days,
                    });
                }
            } else {
                t += 1;
            }
        }
    }
    closed.sort_by_key(|event| event.end.unwrap_or(0));
    closed.extend(unclosed);
    Ok(RefNav {
        nav,
        ret,
        freeze_events: closed,
    })
}

fn check_parity(weights: &[f64], closes: &[f64], execs: &[f64], cost: &T1CostDecl) {
    let reference = t1_nav_flat_scalar_reference(
        weights,
        closes,
        execs,
        N_DAYS,
        N_ASSETS,
        cost,
        1.0,
        NavMode::Compound,
        None,
        None,
    )
    .expect("reference kernel completes on the fixture");
    let out = t1_nav_flat_core(
        weights,
        closes,
        execs,
        N_DAYS,
        N_ASSETS,
        cost,
        1.0,
        NavMode::Compound,
        None,
        None,
    )
    .expect("t1_nav_flat_core completes on the fixture");
    let (nav, ret, n_events) = (out.nav, out.ret, out.freeze_events.len());
    assert_eq!(
        ret, reference.ret,
        "kernel returns drifted from the scalar reference"
    );
    assert_eq!(
        nav, reference.nav,
        "kernel NAV drifted from the scalar reference"
    );
    assert_eq!(
        n_events,
        reference.freeze_events.len(),
        "freeze event count drifted"
    );
    let plane = t1_nav_flat_plane_simd(
        weights,
        closes,
        execs,
        N_DAYS,
        N_ASSETS,
        cost,
        1.0,
        NavMode::Compound,
        None,
        None,
    )
    .expect("plane kernel completes on the fixture");
    assert_eq!(
        plane.ret, reference.ret,
        "plane form returns drifted from the scalar reference"
    );
    assert_eq!(
        plane.nav, reference.nav,
        "plane form NAV drifted from the scalar reference"
    );
    assert_eq!(
        plane.freeze_events, reference.freeze_events,
        "plane form freeze events drifted"
    );
}

fn bench(c: &mut Criterion) {
    let cost = T1CostDecl::defaults();
    let (weights, closes, execs) = fixture(0xB12_57A6E_4);
    check_parity(&weights, &closes, &execs, &cost);
    let mut group = c.benchmark_group("executor_matrix_screen");
    group.bench_function("kernel_library", |b| {
        b.iter(|| {
            // 10-bin screen: the same panel screened under 10 deterministic
            // weight variants (bin k scales the base matrix).
            for bin in 0..N_BINS {
                let scale = 1.0 + bin as f64 * 0.001;
                let w: Vec<f64> = weights.iter().map(|x| x * scale).collect();
                let out = t1_nav_flat_core(
                    std::hint::black_box(&w),
                    std::hint::black_box(&closes),
                    std::hint::black_box(&execs),
                    N_DAYS,
                    N_ASSETS,
                    &cost,
                    1.0,
                    NavMode::Compound,
                    None,
                    None,
                )
                .expect("bench fixture valid");
                let _ = std::hint::black_box(out);
            }
        })
    });
    group.bench_function("kernel_scalar_reference", |b| {
        b.iter(|| {
            for bin in 0..N_BINS {
                let scale = 1.0 + bin as f64 * 0.001;
                let w: Vec<f64> = weights.iter().map(|x| x * scale).collect();
                let out = t1_nav_flat_scalar_reference(
                    std::hint::black_box(&w),
                    std::hint::black_box(&closes),
                    std::hint::black_box(&execs),
                    N_DAYS,
                    N_ASSETS,
                    &cost,
                    1.0,
                    NavMode::Compound,
                    None,
                    None,
                );
                let _ = std::hint::black_box(out);
            }
        })
    });
    // The rejected plane-SIMD form, kept measured for the record (header).
    group.bench_function("kernel_plane_simd_reference", |b| {
        b.iter(|| {
            for bin in 0..N_BINS {
                let scale = 1.0 + bin as f64 * 0.001;
                let w: Vec<f64> = weights.iter().map(|x| x * scale).collect();
                let out = t1_nav_flat_plane_simd(
                    std::hint::black_box(&w),
                    std::hint::black_box(&closes),
                    std::hint::black_box(&execs),
                    N_DAYS,
                    N_ASSETS,
                    &cost,
                    1.0,
                    NavMode::Compound,
                    None,
                    None,
                );
                let _ = std::hint::black_box(out);
            }
        })
    });
    group.finish();
}

criterion_group!(benches, bench);
criterion_main!(benches);
