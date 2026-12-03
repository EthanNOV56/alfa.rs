//! CR-190 diagnostic only: genuine, once-lagged Mine candidate planes enter
//! this probe through the retained real-data test harness. No discovery or
//! warehouse execution path dispatches to CUDA.

use std::sync::Arc;
use std::time::Instant;

use cudarc::driver::{CudaContext, CudaFunction, CudaStream, LaunchConfig, PushKernelArg};
use serde::Serialize;

const MAX_PANELS: usize = 32;
const MAX_DEVICE_BYTES: u64 = 4 * 1024 * 1024 * 1024;
const MAX_HOST_BYTES: u64 = 8 * 1024 * 1024 * 1024;
const BLOCK: u32 = 256;

const KERNEL: &str = r#"
extern "C" __global__ void paired_pearson(
    const double* values, const unsigned char* valid,
    double* coefficients, unsigned long long* counts,
    unsigned long long cells, int panels)
{
    int pair = blockIdx.x;
    int left = 0;
    int ordinal = pair;
    while (ordinal >= panels - left - 1) {
        ordinal -= panels - left - 1;
        ++left;
    }
    int right = left + ordinal + 1;
    unsigned long long lbase = ((unsigned long long)left) * cells;
    unsigned long long rbase = ((unsigned long long)right) * cells;
    __shared__ double sx[256], sy[256], cross[256];
    __shared__ unsigned long long ns[256];
    double xsum = 0.0, ysum = 0.0;
    unsigned long long count = 0;
    for (unsigned long long i = threadIdx.x; i < cells; i += blockDim.x) {
        if (valid[lbase + i] && valid[rbase + i]) {
            xsum += values[lbase + i];
            ysum += values[rbase + i];
            ++count;
        }
    }
    sx[threadIdx.x] = xsum;
    sy[threadIdx.x] = ysum;
    ns[threadIdx.x] = count;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            sx[threadIdx.x] += sx[threadIdx.x + stride];
            sy[threadIdx.x] += sy[threadIdx.x + stride];
            ns[threadIdx.x] += ns[threadIdx.x + stride];
        }
        __syncthreads();
    }
    double xmean = sx[0] / (double)ns[0];
    double ymean = sy[0] / (double)ns[0];
    count = ns[0];
    // All lanes read the means before reusing their shared slots.
    __syncthreads();
    double xx = 0.0, yy = 0.0, xy = 0.0;
    for (unsigned long long i = threadIdx.x; i < cells; i += blockDim.x) {
        if (valid[lbase + i] && valid[rbase + i]) {
            double x = values[lbase + i] - xmean;
            double y = values[rbase + i] - ymean;
            xx += x * x;
            yy += y * y;
            xy += x * y;
        }
    }
    sx[threadIdx.x] = xx;
    sy[threadIdx.x] = yy;
    cross[threadIdx.x] = xy;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            sx[threadIdx.x] += sx[threadIdx.x + stride];
            sy[threadIdx.x] += sy[threadIdx.x + stride];
            cross[threadIdx.x] += cross[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        counts[pair] = count;
        coefficients[pair] = count >= 2 && sx[0] > 0.0 && sy[0] > 0.0
            ? cross[0] / (sqrt(sx[0]) * sqrt(sy[0])) : nan("");
    }
}
"#;

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SimilarityPair {
    pub left: usize,
    pub right: usize,
    pub valid_pairs: u64,
    pub coefficient: Option<f64>,
}

#[derive(Debug, Serialize)]
pub struct SimilarityWarmRun {
    pub cpu_first: bool,
    pub cpu_ns: u64,
    pub gpu_end_to_end_ns: u64,
    pub gpu_kernel_ns: u64,
}

#[derive(Debug, Serialize)]
pub struct SimilarityProbeReport {
    pub schema: &'static str,
    pub panels: usize,
    pub cells_per_panel: usize,
    pub pairs: usize,
    pub estimated_host_bytes: u64,
    pub estimated_device_bytes: u64,
    pub device: Option<String>,
    pub cpu_cold_ns: u64,
    pub gpu_cold_ns: Option<u64>,
    pub warm_runs: Vec<SimilarityWarmRun>,
    pub cpu: Vec<SimilarityPair>,
    pub gpu: Option<Vec<SimilarityPair>>,
    pub numerical_parity: bool,
    pub maximum_coefficient_error: Option<f64>,
    pub median_end_to_end_speedup: Option<f64>,
    pub disposition: String,
    pub detail: String,
}

fn nanos(start: Instant) -> u64 {
    u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

fn cpu_pairs(panels: &[Arc<[Option<f64>]>]) -> Vec<SimilarityPair> {
    let mut pairs = Vec::with_capacity(panels.len() * (panels.len() - 1) / 2);
    for left in 0..panels.len() {
        for right in left + 1..panels.len() {
            let valid_pairs = panels[left]
                .iter()
                .zip(panels[right].iter())
                .filter(|(left, right)| {
                    left.is_some_and(f64::is_finite) && right.is_some_and(f64::is_finite)
                })
                .count() as u64;
            pairs.push(SimilarityPair {
                left,
                right,
                valid_pairs,
                coefficient: super::panel::correlation(&panels[left], &panels[right]),
            });
        }
    }
    pairs
}

fn compare(cpu: &[SimilarityPair], gpu: &[SimilarityPair]) -> (bool, f64) {
    let mut same = cpu.len() == gpu.len();
    let mut maximum = 0.0f64;
    for (cpu, gpu) in cpu.iter().zip(gpu) {
        same &= (cpu.left, cpu.right, cpu.valid_pairs) == (gpu.left, gpu.right, gpu.valid_pairs);
        match (cpu.coefficient, gpu.coefficient) {
            (None, None) => {}
            (Some(expected), Some(actual)) => {
                let difference = (expected - actual).abs();
                maximum = maximum.max(difference);
                same &= difference <= 1e-12 + 1e-12 * expected.abs();
                same &= (expected.abs() >= 0.95) == (actual.abs() >= 0.95);
            }
            _ => same = false,
        }
    }
    (same, maximum)
}

struct DeviceProbe {
    stream: Arc<CudaStream>,
    kernel: CudaFunction,
    name: String,
}

impl DeviceProbe {
    fn new() -> Result<Self, String> {
        let context = CudaContext::new(0).map_err(|error| format!("CUDA context: {error:?}"))?;
        let name = context
            .name()
            .map_err(|error| format!("CUDA device: {error:?}"))?;
        let ptx = cudarc::nvrtc::compile_ptx_with_opts(
            KERNEL,
            cudarc::nvrtc::CompileOptions {
                fmad: Some(false),
                use_fast_math: Some(false),
                prec_div: Some(true),
                prec_sqrt: Some(true),
                ..Default::default()
            },
        )
        .map_err(|error| format!("NVRTC: {error:?}"))?;
        let module = context
            .load_module(ptx)
            .map_err(|error| format!("CUDA module: {error:?}"))?;
        let kernel = module
            .load_function("paired_pearson")
            .map_err(|error| format!("CUDA kernel: {error:?}"))?;
        Ok(Self {
            stream: context.default_stream(),
            kernel,
            name,
        })
    }

    fn run(&self, panels: &[Arc<[Option<f64>]>]) -> Result<(Vec<SimilarityPair>, u64), String> {
        let cells = panels[0].len();
        let pair_count = panels.len() * (panels.len() - 1) / 2;
        let mut values = Vec::new();
        let mut valid = Vec::new();
        values
            .try_reserve_exact(cells * panels.len())
            .map_err(|_| "host value allocation")?;
        valid
            .try_reserve_exact(cells * panels.len())
            .map_err(|_| "host mask allocation")?;
        for panel in panels {
            for value in panel.iter() {
                let value = value.filter(|number| number.is_finite());
                valid.push(u8::from(value.is_some()));
                values.push(value.unwrap_or(0.0));
            }
        }
        let device_values = self
            .stream
            .clone_htod(&values)
            .map_err(|error| format!("value upload: {error:?}"))?;
        let device_valid = self
            .stream
            .clone_htod(&valid)
            .map_err(|error| format!("mask upload: {error:?}"))?;
        let mut coefficients = self
            .stream
            .alloc_zeros::<f64>(pair_count)
            .map_err(|error| format!("coefficient allocation: {error:?}"))?;
        let mut counts = self
            .stream
            .alloc_zeros::<u64>(pair_count)
            .map_err(|error| format!("count allocation: {error:?}"))?;
        let flags = Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT);
        let start = self
            .stream
            .record_event(flags)
            .map_err(|error| format!("start event: {error:?}"))?;
        let cells = cells as u64;
        let panel_count = panels.len() as i32;
        let mut launch = self.stream.launch_builder(&self.kernel);
        launch
            .arg(&device_values)
            .arg(&device_valid)
            .arg(&mut coefficients)
            .arg(&mut counts)
            .arg(&cells)
            .arg(&panel_count);
        // SAFETY: run_similarity_probe checked all same-size axes, count<=32,
        // checked allocation products and caps before entry. The kernel's
        // f64/u8/f64/u64 pointer and u64/i32 arguments match this exact list;
        // one block owns each output pair, every lane stays within the input
        // arrays, and cudarc keeps allocations live through stream completion.
        // This isolated FFI is required to measure CUDA; no speedup is assumed.
        #[allow(unsafe_code)]
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: (pair_count as u32, 1, 1),
                block_dim: (BLOCK, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|error| format!("kernel launch: {error:?}"))?;
        let end = self
            .stream
            .record_event(flags)
            .map_err(|error| format!("end event: {error:?}"))?;
        let coefficients = self
            .stream
            .clone_dtoh(&coefficients)
            .map_err(|error| format!("coefficient download: {error:?}"))?;
        let counts = self
            .stream
            .clone_dtoh(&counts)
            .map_err(|error| format!("count download: {error:?}"))?;
        self.stream
            .synchronize()
            .map_err(|error| format!("stream completion: {error:?}"))?;
        let kernel_ns = (f64::from(
            start
                .elapsed_ms(&end)
                .map_err(|error| format!("kernel timing: {error:?}"))?,
        ) * 1_000_000.0) as u64;
        let mut pairs = Vec::with_capacity(pair_count);
        for left in 0..panels.len() {
            for right in left + 1..panels.len() {
                let ordinal = pairs.len();
                pairs.push(SimilarityPair {
                    left,
                    right,
                    valid_pairs: counts[ordinal],
                    coefficient: coefficients[ordinal]
                        .is_finite()
                        .then_some(coefficients[ordinal]),
                });
            }
        }
        Ok((pairs, kernel_ns))
    }
}

/// Measure one admitted, immutable workload. CPU planes are authoritative;
/// absence of CUDA, mismatch or short measurements is explicitly inconclusive.
pub fn run_similarity_probe(
    panels: &[Arc<[Option<f64>]>],
) -> Result<SimilarityProbeReport, String> {
    if !(2..=MAX_PANELS).contains(&panels.len()) {
        return Err("probe requires 2..=32 actual candidate panels".into());
    }
    let cells = panels[0].len();
    if cells == 0 || panels.iter().any(|panel| panel.len() != cells) {
        return Err("probe candidate axes must be nonempty and identical".into());
    }
    let pair_count = panels.len() * (panels.len() - 1) / 2;
    let elements = (cells as u64)
        .checked_mul(panels.len() as u64)
        .ok_or("probe size overflow")?;
    let device_bytes = elements
        .checked_mul(9)
        .and_then(|value| value.checked_add(pair_count as u64 * 16))
        .ok_or("probe device accounting overflow")?;
    // Retained Option<f64> planes + packed f64/u8 arrays + one CPU pair's
    // temporary observations (including geometric Vec capacity) + output slots.
    // CUDA context/driver memory
    // is external to these explicit allocations and is not claimed measured.
    let cpu_pair_bytes = (cells as u64)
        .checked_mul(32)
        .ok_or("probe CPU pair accounting overflow")?;
    let host_bytes = elements
        .checked_mul(25)
        .and_then(|value| value.checked_add(cpu_pair_bytes))
        .and_then(|value| value.checked_add(pair_count as u64 * 512 + 64 * 1024))
        .ok_or("probe host accounting overflow")?;
    if device_bytes > MAX_DEVICE_BYTES || host_bytes > MAX_HOST_BYTES {
        return Err(format!(
            "probe refuses {host_bytes} host/{device_bytes} device bytes; caps are {MAX_HOST_BYTES}/{MAX_DEVICE_BYTES}"
        ));
    }
    let cpu_start = Instant::now();
    let cpu = cpu_pairs(panels);
    let cpu_cold_ns = nanos(cpu_start);
    let mut report = SimilarityProbeReport {
        schema: "alfars.mine-similarity-probe.v1",
        panels: panels.len(),
        cells_per_panel: cells,
        pairs: pair_count,
        estimated_host_bytes: host_bytes,
        estimated_device_bytes: device_bytes,
        device: None,
        cpu_cold_ns,
        gpu_cold_ns: None,
        warm_runs: Vec::new(),
        cpu,
        gpu: None,
        numerical_parity: false,
        maximum_coefficient_error: None,
        median_end_to_end_speedup: None,
        disposition: "unavailable".into(),
        detail: String::new(),
    };
    let cold_start = Instant::now();
    let device = match std::panic::catch_unwind(DeviceProbe::new) {
        Ok(Ok(device)) => device,
        Ok(Err(detail)) => {
            report.detail = detail;
            return Ok(report);
        }
        Err(_) => {
            report.detail = "CUDA/NVRTC dynamic library loader unavailable".into();
            return Ok(report);
        }
    };
    report.device = Some(device.name.clone());
    let (first, _) = match device.run(panels) {
        Ok(value) => value,
        Err(detail) => {
            report.detail = detail;
            return Ok(report);
        }
    };
    report.gpu_cold_ns = Some(nanos(cold_start));
    let (mut parity, mut maximum) = compare(&report.cpu, &first);
    report.gpu = Some(first);
    for iteration in 0..7 {
        let cpu_first = iteration % 2 == 0;
        let cpu_run = || {
            let start = Instant::now();
            let pairs = cpu_pairs(panels);
            (pairs, nanos(start))
        };
        let gpu_run = || {
            let start = Instant::now();
            device
                .run(panels)
                .map(|(pairs, kernel)| (pairs, kernel, nanos(start)))
        };
        let measured = if cpu_first {
            let (cpu, cpu_ns) = cpu_run();
            gpu_run().map(|(gpu, kernel, elapsed)| (cpu, cpu_ns, gpu, kernel, elapsed))
        } else {
            gpu_run().map(|(gpu, kernel, elapsed)| {
                let (cpu, cpu_ns) = cpu_run();
                (cpu, cpu_ns, gpu, kernel, elapsed)
            })
        };
        let (cpu_result, cpu_ns, gpu_result, kernel_ns, gpu_ns) = match measured {
            Ok(measured) => measured,
            Err(detail) => {
                report.disposition = "inconclusive".into();
                report.detail = format!("warm run {} incomplete: {detail}", iteration + 1);
                return Ok(report);
            }
        };
        parity &= cpu_result == report.cpu;
        let (same, error) = compare(&report.cpu, &gpu_result);
        parity &= same;
        maximum = maximum.max(error);
        report.warm_runs.push(SimilarityWarmRun {
            cpu_first,
            cpu_ns,
            gpu_end_to_end_ns: gpu_ns,
            gpu_kernel_ns: kernel_ns,
        });
    }
    let mut cpu_times = report
        .warm_runs
        .iter()
        .map(|run| run.cpu_ns)
        .collect::<Vec<_>>();
    let mut gpu_times = report
        .warm_runs
        .iter()
        .map(|run| run.gpu_end_to_end_ns)
        .collect::<Vec<_>>();
    cpu_times.sort_unstable();
    gpu_times.sort_unstable();
    let speedup = cpu_times[3] as f64 / gpu_times[3].max(1) as f64;
    report.numerical_parity = parity;
    report.maximum_coefficient_error = Some(maximum);
    report.median_end_to_end_speedup = Some(speedup);
    if !parity {
        report.disposition = "inconclusive".into();
        report.detail = "coefficient/count/definedness/threshold parity failed".into();
    } else if cpu_times[3] < 1_000_000 {
        report.disposition = "inconclusive".into();
        report.detail =
            "median CPU work below 1 ms; workload too short for acceleration claim".into();
    } else if speedup >= 1.2 {
        report.disposition = "promising".into();
        report.detail = "numerical parity and at least 1.2x median end-to-end speedup".into();
    } else {
        report.disposition = "slower".into();
        report.detail = "numerical parity; median end-to-end speedup below 1.2x".into();
    }
    Ok(report)
}
