//! GPU pure-T1 backend (optional `gpu` feature): pure matrix, date-parallel
//! T1 kernel without suspension/limit freeze, implemented via `cudarc` + NVRTC
//! runtime compilation. A benchmark/measurement backend — the production kernel
//! stays `t1_nav_flat` (date-serial with the freeze state machine, `research.rs`).
//!
//! Semantics differ from production T1 BY DESIGN (original T1 = pure matrix
//! form, matrix-backtest-tiers §2): outputs are comparable as throughput
//! against the production kernel, never as P&L. Parity is claimed only
//! against the CPU scalar original-T1 reference (see
//! `benches/executor_matrix_screen_gpu.rs`) at tolerance ≤1e-12 relative —
//! the per-day reduction here is a fixed lane-strided tree order, not A-01
//! serial asset-ascending (registered deviation; bitwise parity not claimed).
//!
//! CUDA C is the batch-1 probe source verbatim (`scripts/t1_gpu_crossover_probe.py`
//! KERNEL_SRC, FP64, no atomics, block-per-day 256 threads) plus one trivial
//! elementwise scale kernel for the device-resident 10-bin bench row.
//!
//! Hard-skip contract (plan §5): every failure mode (no driver, no device,
//! no NVRTC, compile/launch errors) is a documented [`GpuT1Error`] — library
//! code never panics; the bench prints the reason and exits successfully.

use std::sync::Arc;

use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};

use crate::cost::T1CostDecl;

/// Block width of the day kernel — matches the probe (256 threads) and the
/// kernel's statically-sized `__shared__ double partial[256]`.
const T1_BLOCK: u32 = 256;

/// CUDA C source: the batch-1 probe kernel verbatim plus an elementwise
/// scale kernel (`dst = src * factor`) for the device-resident bench row.
/// FP64 throughout; no fast-math flags are passed to NVRTC, so IEEE FP64
/// semantics (incl. `fmax` cost terms) are preserved.
/// Uses `long long` (64-bit signed on both Linux LP64 and Windows LLP64)
/// for flat offsets and loop counters to match Rust `i64` across platforms.
const KERNEL_SRC: &str = r#"
extern "C" __global__ void t1_orig_day(
    const double* __restrict__ W, const double* __restrict__ C,
    const double* __restrict__ E, double* __restrict__ ret,
    int n_days, int n_assets, double buy_rate, double sell_rate)
{
    int t = blockIdx.x;
    if (t >= n_days) return;
    long long base = (long long)t * (long long)n_assets;
    long long prev = (t > 0) ? base - (long long)n_assets : base;  // clamped; guarded below
    double acc = 0.0;
    for (long long i = threadIdx.x; i < (long long)n_assets; i += blockDim.x) {
        double w_t = W[base + i];
        double w_p = (t > 0) ? W[prev + i] : 0.0;
        double c_t = C[base + i];
        double c_p = (t > 0) ? C[prev + i] : 1.0;
        double e_t = E[base + i];
        double dw = w_t - w_p;
        double r = dw * (c_t / e_t - 1.0);
        if (t > 0) r += w_p * (c_t / c_p - 1.0);
        r -= fmax(dw, 0.0) * buy_rate + fmax(-dw, 0.0) * sell_rate;
        acc += r;
    }
    // Fixed-order block reduction: deterministic per launch config, but the
    // lane-strided partial order is NOT A-01 serial asset-ascending.
    __shared__ double partial[256];
    partial[threadIdx.x] = acc;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) partial[threadIdx.x] += partial[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) ret[t] = partial[0];
}

extern "C" __global__ void scale_f64(
    const double* __restrict__ src, double* __restrict__ dst,
    double factor, long long n)
{
    long long stride = (long long)gridDim.x * (long long)blockDim.x;
    for (long long i = (long long)blockIdx.x * (long long)blockDim.x + threadIdx.x;
         i < n;
         i += stride) {
        dst[i] = src[i] * factor;
    }
}
"#;

/// GPU backend failure (plan §5 hard-skip contract): every variant is a
/// loud, documented reason — the bench prints it and exits successfully.
#[derive(Debug)]
pub enum GpuT1Error {
    /// CUDA driver/context/stream unavailable (no GPU, no driver, or the
    /// runtime-loaded `libcuda` could not be resolved), or a driver call
    /// (alloc/memcpy/launch/sync) failed at run time.
    Driver(String),
    /// NVRTC unavailable (runtime-loaded `libnvrtc` not found) or the
    /// kernel source failed to compile.
    Compile(String),
    /// Input panel shapes are inconsistent (all three must be `n × n_assets`,
    /// both non-zero and within kernel index range).
    Shape(String),
}

impl std::fmt::Display for GpuT1Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Driver(msg) => write!(f, "GPU driver error: {msg}"),
            Self::Compile(msg) => write!(f, "NVRTC compile error: {msg}"),
            Self::Shape(msg) => write!(f, "GPU T1 shape error: {msg}"),
        }
    }
}

impl std::error::Error for GpuT1Error {}

/// GPU pure-T1 backend handle: driver context on device 0 plus the two
/// NVRTC-compiled kernels (`t1_orig_day`, `scale_f64`). Construction is the
/// availability probe — if `GpuT1::new()` succeeds, the backend is usable.
pub struct GpuT1 {
    stream: Arc<CudaStream>,
    t1_day: CudaFunction,
    scale: CudaFunction,
}

/// Device-resident input panels (flat row-major `n × n_assets` f64, same
/// layout as the CPU kernel). `weights` is kept separate from the shared
/// price panels so the device-resident bench row can rescale on-device.
pub struct GpuT1Panels {
    pub weights: CudaSlice<f64>,
    pub closes: CudaSlice<f64>,
    pub execs: CudaSlice<f64>,
}

impl GpuT1 {
    /// Device 0 context + NVRTC compile + module load. NVRTC is resolved at
    /// run time (cudarc `dynamic-loading`): search order = `CUDA_PATH` /
    /// `CUDA_HOME` → the pip `nvidia-cuda-nvrtc-cu12` package lib/bin dir →
    /// [`GpuT1Error::Compile`] naming the failure.
    pub fn new() -> Result<Self, GpuT1Error> {
        let ctx = CudaContext::new(0).map_err(|e| {
            GpuT1Error::Driver(format!(
                "CUDA driver context on device 0 unavailable (no GPU/driver, or libcuda not resolvable): {e:?}"
            ))
        })?;
        let stream = ctx.default_stream();
        let ptx = cudarc::nvrtc::compile_ptx(KERNEL_SRC).map_err(|e| {
            GpuT1Error::Compile(format!(
                "NVRTC compile of the embedded original-T1 kernel failed (libnvrtc not resolvable or compile error): {e:?}"
            ))
        })?;
        let module = ctx.load_module(ptx).map_err(|e| {
            GpuT1Error::Driver(format!("loading the NVRTC-compiled module failed: {e:?}"))
        })?;
        let t1_day = module.load_function("t1_orig_day").map_err(|e| {
            GpuT1Error::Driver(format!(
                "kernel symbol t1_orig_day missing from module: {e:?}"
            ))
        })?;
        let scale = module.load_function("scale_f64").map_err(|e| {
            GpuT1Error::Driver(format!(
                "kernel symbol scale_f64 missing from module: {e:?}"
            ))
        })?;
        Ok(Self {
            stream,
            t1_day,
            scale,
        })
    }

    /// Shape check shared by every entry point: three flat panels, each
    /// exactly `n × n_assets`; axes non-zero; indices fit the kernel's
    /// `int`/`long long` mix (64-bit `long long` loops and flat offsets).
    fn check_shape(cells: usize, n: usize, n_assets: usize) -> Result<(i32, i32), GpuT1Error> {
        if n == 0 || n_assets == 0 {
            return Err(GpuT1Error::Shape("empty panel axes (n/n_assets)".into()));
        }
        let expected = n.checked_mul(n_assets).ok_or_else(|| {
            GpuT1Error::Shape(format!("panel axes overflow (n={n}, n_assets={n_assets})"))
        })?;
        if cells != expected {
            return Err(GpuT1Error::Shape(format!(
                "panel len {cells} != n × n_assets ({n} × {n_assets})"
            )));
        }
        if n > i32::MAX as usize || n_assets > i32::MAX as usize || cells > i64::MAX as usize {
            return Err(GpuT1Error::Shape(format!(
                "panel axes exceed kernel index range (n={n}, n_assets={n_assets})"
            )));
        }
        Ok((n as i32, n_assets as i32))
    }

    fn scale_grid_blocks(cells: usize) -> Result<u32, GpuT1Error> {
        if cells == 0 {
            return Err(GpuT1Error::Shape("empty panel (cells=0)".into()));
        }
        if cells > i64::MAX as usize {
            return Err(GpuT1Error::Shape(format!(
                "panel exceeds kernel index range (cells={cells})"
            )));
        }
        let raw_blocks = cells.div_ceil(T1_BLOCK as usize);
        u32::try_from(raw_blocks)
            .ok()
            .filter(|&blocks| blocks > 0 && blocks <= i32::MAX as u32)
            .ok_or_else(|| {
                GpuT1Error::Shape(format!(
                    "scale_f64 grid dimension exceeds CUDA 1D launch limit (cells={cells}, blocks={raw_blocks})"
                ))
            })
    }

    fn check_slice_context<T>(&self, name: &str, slice: &CudaSlice<T>) -> Result<(), GpuT1Error> {
        if slice.context() != self.stream.context() {
            return Err(GpuT1Error::Driver(format!(
                "{name} device buffer belongs to a different CUDA context than this GpuT1 handle"
            )));
        }
        Ok(())
    }

    /// Upload the three panels to the device (pageable H2D, blocking on the
    /// default stream). Mirrors the incumbent flow's per-call cost.
    pub fn upload(
        &self,
        weights: &[f64],
        closes: &[f64],
        execs: &[f64],
        n: usize,
        n_assets: usize,
    ) -> Result<GpuT1Panels, GpuT1Error> {
        Self::check_shape(weights.len(), n, n_assets)?;
        Self::check_shape(closes.len(), n, n_assets)?;
        Self::check_shape(execs.len(), n, n_assets)?;
        let weights = self
            .stream
            .clone_htod(weights)
            .map_err(|e| GpuT1Error::Driver(format!("weights H2D failed: {e:?}")))?;
        let closes = self
            .stream
            .clone_htod(closes)
            .map_err(|e| GpuT1Error::Driver(format!("closes H2D failed: {e:?}")))?;
        let execs = self
            .stream
            .clone_htod(execs)
            .map_err(|e| GpuT1Error::Driver(format!("execs H2D failed: {e:?}")))?;
        Ok(GpuT1Panels {
            weights,
            closes,
            execs,
        })
    }

    /// Upload one weight matrix (the 10-bin mirrored row's per-bin H2D).
    pub fn upload_weights(
        &self,
        weights: &[f64],
        n: usize,
        n_assets: usize,
    ) -> Result<CudaSlice<f64>, GpuT1Error> {
        Self::check_shape(weights.len(), n, n_assets)?;
        self.stream
            .clone_htod(weights)
            .map_err(|e| GpuT1Error::Driver(format!("weights H2D failed: {e:?}")))
    }

    /// Launch `t1_orig_day` (block-per-day, 256 threads) against already
    /// resident panels and return the daily return series (length `n`).
    /// Output buffer allocation + D2H are per call, mirroring the probe.
    pub fn run_day_kernel(
        &self,
        panels: &GpuT1Panels,
        n: usize,
        n_assets: usize,
        cost: &T1CostDecl,
    ) -> Result<Vec<f64>, GpuT1Error> {
        self.run_day_kernel_w(&panels.weights, panels, n, n_assets, cost)
    }

    /// Same launch with an alternate weight buffer (scaled or per-bin
    /// upload) against the shared resident price panels.
    pub fn run_day_kernel_w(
        &self,
        weights: &CudaSlice<f64>,
        panels: &GpuT1Panels,
        n: usize,
        n_assets: usize,
        cost: &T1CostDecl,
    ) -> Result<Vec<f64>, GpuT1Error> {
        self.check_slice_context("weights", weights)?;
        self.check_slice_context("closes", &panels.closes)?;
        self.check_slice_context("execs", &panels.execs)?;
        let (n_days, n_assets_i) = Self::check_shape(weights.len(), n, n_assets)?;
        Self::check_shape(panels.closes.len(), n, n_assets)?;
        Self::check_shape(panels.execs.len(), n, n_assets)?;
        let mut ret_dev = self
            .stream
            .alloc_zeros::<f64>(n)
            .map_err(|e| GpuT1Error::Driver(format!("ret device alloc failed: {e:?}")))?;
        let buy_rate = cost.buy_fee + cost.buy_slippage;
        let sell_rate = cost.sell_fee + cost.sell_slippage;
        let cfg = LaunchConfig {
            grid_dim: (n as u32, 1, 1),
            block_dim: (T1_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = self.stream.launch_builder(&self.t1_day);
        builder
            .arg(weights)
            .arg(&panels.closes)
            .arg(&panels.execs)
            .arg(&mut ret_dev)
            .arg(&n_days)
            .arg(&n_assets_i)
            .arg(&buy_rate)
            .arg(&sell_rate);
        #[allow(
            unsafe_code,
            reason = "cudarc kernel launch FFI; argument types match KERNEL_SRC signature 1:1 and device slices outlive the stream launch"
        )]
        // SAFETY: cudarc marks `launch` unsafe because kernel-argument types are not
        // checked against the device signature; the argument list above is a
        // 1:1 mapping of `KERNEL_SRC` t1_orig_day (4 pointers, 2 ints, 2
        // doubles) and the slices outlive the launch via cudarc's event
        // tracking.
        unsafe { builder.launch(cfg) }
            .map_err(|e| GpuT1Error::Driver(format!("t1_orig_day launch failed: {e:?}")))?;
        self.stream
            .clone_dtoh(&ret_dev)
            .map_err(|e| GpuT1Error::Driver(format!("ret D2H failed: {e:?}")))
    }

    /// On-device weight rescale (`scale_f64`, 256-thread bounded grid-stride
    /// elementwise form): allocates and returns `weights × factor` on the
    /// device. The device-resident 10-bin row's per-bin cost.
    pub fn scale_weights(
        &self,
        weights: &CudaSlice<f64>,
        factor: f64,
        cells: usize,
    ) -> Result<CudaSlice<f64>, GpuT1Error> {
        self.check_slice_context("weights", weights)?;
        let blocks = Self::scale_grid_blocks(cells)?;
        if weights.len() != cells {
            return Err(GpuT1Error::Shape(format!(
                "weights device buffer len {} != cells ({cells})",
                weights.len()
            )));
        }
        let n_i64 = cells as i64;
        let mut out = self
            .stream
            .alloc_zeros::<f64>(cells)
            .map_err(|e| GpuT1Error::Driver(format!("scaled weights alloc failed: {e:?}")))?;
        let cfg = LaunchConfig {
            grid_dim: (blocks, 1, 1),
            block_dim: (T1_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = self.stream.launch_builder(&self.scale);
        builder.arg(weights).arg(&mut out).arg(&factor).arg(&n_i64);
        #[allow(
            unsafe_code,
            reason = "cudarc kernel launch FFI; argument types match KERNEL_SRC signature 1:1 and device slices outlive the stream launch"
        )]
        // SAFETY: Same justification as the day-kernel launch: arguments map 1:1 to
        // `KERNEL_SRC` scale_f64 (2 pointers, 1 double, 1 long long), `weights.len() == cells`,
        // all buffers belong to `self.stream.context()`, and device buffers outlive the launch
        // via cudarc stream tracking.
        unsafe { builder.launch(cfg) }
            .map_err(|e| GpuT1Error::Driver(format!("scale_f64 launch failed: {e:?}")))?;
        Ok(out)
    }
}

/// Compound NAV from a daily return series (host-side, `capital ≡ 1`
/// convention; `nav[0] = 1.0`, length `n + 1`) — identical to the CPU
/// reference and the probe's `compound_nav`.
pub fn compound_nav(ret: &[f64]) -> Vec<f64> {
    let mut nav = vec![1.0; ret.len() + 1];
    for (t, r) in ret.iter().enumerate() {
        nav[t + 1] = nav[t] * (1.0 + r);
    }
    nav
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_kernel_abi_and_grid_bounds_are_sound() {
        // Every 64-bit integer in KERNEL_SRC must be `long long` (never bare `long`,
        // which is 32-bit on Windows LLP64).
        let stripped = KERNEL_SRC.replace("long long", "");
        assert!(
            !stripped.contains("long"),
            "KERNEL_SRC must not contain bare `long` (LLP64 ABI mismatch)"
        );
        assert!(KERNEL_SRC.contains("for (long long i = threadIdx.x; i < (long long)n_assets;"));
        assert!(KERNEL_SRC.contains("double factor, long long n)"));

        // Zero and overflowing cell counts fail closed.
        assert!(matches!(
            GpuT1::scale_grid_blocks(0),
            Err(GpuT1Error::Shape(_))
        ));
        assert!(matches!(
            GpuT1::scale_grid_blocks(usize::MAX),
            Err(GpuT1Error::Shape(_))
        ));
        let max_supported_cells = (i32::MAX as usize) * (T1_BLOCK as usize);
        assert_eq!(
            GpuT1::scale_grid_blocks(max_supported_cells).unwrap(),
            i32::MAX as u32
        );
        assert!(matches!(
            GpuT1::scale_grid_blocks(max_supported_cells + 1),
            Err(GpuT1Error::Shape(_))
        ));
        assert_eq!(GpuT1::scale_grid_blocks(1).unwrap(), 1);
        assert_eq!(GpuT1::scale_grid_blocks(256).unwrap(), 1);
        assert_eq!(GpuT1::scale_grid_blocks(257).unwrap(), 2);
    }
}
