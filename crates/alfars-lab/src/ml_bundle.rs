//! Pure-Rust zero-PII desensitized ML bundle export and verified round-trip import (`AF-146` Phase 1).
//!
//! Enables off-machine GPU training (e.g. Colab) without leaking dates, tickers, feature names,
//! cutoff strings, raw price scales, or post-cutoff label tails:
//! - Applies strictly causal cross-sectional transforms per `(t, f)` (`cs_rank`, `cs_rank_gauss`,
//!   `cs_zscore`) over finite masked cells.
//! - Physically erases the trailing `purge_gap` label rows (`t >= T.saturating_sub(purge_gap)`)
//!   and masked-out label cells to `NaN`.
//! - Permutes both asset and feature axes deterministically via SplitMix64 (`seed`).
//! - Emits standard NumPy `.npy` v1.0 payloads (`features.npy`, optional `labels.npy`, `mask.npy`)
//!   and a zero-PII `manifest.json` inside `bundle_dir`, while storing the inverse key strictly
//!   outside `bundle_dir` at `key_path`.
//! - Round-trip import fails closed on `bundle_id`, shape, or permutation mismatch.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::LabError;

const NPY_MAGIC: &[u8; 6] = b"\x93NUMPY";
const BUNDLE_ID_DOMAIN: &[u8] = b"alfars.desensitized-bundle.v1\0";

/// Causal cross-sectional feature transform applied per `(t, f)` during desensitized export.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BundleTransform {
    #[default]
    CsRank,
    CsRankGauss,
    CsZscore,
}

impl BundleTransform {
    pub fn parse(s: &str) -> Result<Self, LabError> {
        match s {
            "cs_rank" => Ok(Self::CsRank),
            "cs_rank_gauss" => Ok(Self::CsRankGauss),
            "cs_zscore" => Ok(Self::CsZscore),
            other => Err(LabError::Internal(format!(
                "unknown bundle transform {other:?} (expected 'cs_rank', 'cs_rank_gauss', or 'cs_zscore')"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::CsRank => "cs_rank",
            Self::CsRankGauss => "cs_rank_gauss",
            Self::CsZscore => "cs_zscore",
        }
    }
}

/// Request payload for `export_desensitized_bundle`.
pub struct DesensitizedExportRequest<'a> {
    /// Row-major `(T, N, F)` feature tensor.
    pub features: &'a [f64],
    /// Optional row-major `(T, N)` label matrix.
    pub labels: Option<&'a [f64]>,
    /// Optional row-major `(T, N)` boolean eligibility mask.
    pub mask: Option<&'a [bool]>,
    pub dates: &'a [String],
    pub codes: &'a [String],
    pub feature_names: &'a [String],
    pub cutoff: &'a str,
    pub purge_gap: usize,
    pub transform: BundleTransform,
    pub seed: u64,
    pub bundle_dir: &'a Path,
    pub key_path: &'a Path,
}

/// Result metadata returned by `export_desensitized_bundle`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DesensitizedExportResult {
    pub bundle_id: String,
    pub bundle_dir: PathBuf,
    pub key_path: PathBuf,
    pub n_dates: usize,
    pub n_assets: usize,
    pub n_features: usize,
    pub transform: String,
    pub purge_gap: usize,
    pub manifest_sha256: String,
}

/// Restored prediction matrix returned by `import_desensitized_predictions*`.
#[derive(Debug, Clone, PartialEq)]
pub struct DesensitizedImportResult {
    /// Row-major `(T, N)` predictions restored to original asset order.
    pub values: Vec<f64>,
    pub dates: Vec<String>,
    pub codes: Vec<String>,
    pub cutoff: String,
    pub bundle_id: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct BundleManifest {
    bundle_id: String,
    shape: [usize; 3],
    transform: String,
    purge_gap: usize,
    files: Vec<String>,
    sha256: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct BundlePrivateKey {
    bundle_id: String,
    cutoff: String,
    dates: Vec<String>,
    codes: Vec<String>,
    feature_names: Vec<String>,
    asset_perm: Vec<usize>,
    feature_perm: Vec<usize>,
    shape: [usize; 3],
}

// ---------------------------------------------------------------------------
// Deterministic PRNG (SplitMix64)
// ---------------------------------------------------------------------------

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn shuffle(&mut self, slice: &mut [usize]) {
        for i in (1..slice.len()).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }
}

// ---------------------------------------------------------------------------
// Path containment safety guard
// ---------------------------------------------------------------------------

fn normalize_path_best_effort(path: &Path) -> Result<PathBuf, LabError> {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|e| LabError::Internal(format!("ml_bundle: current_dir failed: {e}")))?
            .join(path)
    };

    // Lexical normalization first.
    let mut lex = PathBuf::new();
    for comp in abs.components() {
        match comp {
            Component::Prefix(p) => lex.push(p.as_os_str()),
            Component::RootDir => lex.push(comp.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                lex.pop();
            }
            Component::Normal(s) => lex.push(s),
        }
    }

    // Resolve symlinks on the longest existing ancestor prefix.
    let mut existing = lex.as_path();
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    while !existing.exists() {
        let Some(name) = existing.file_name() else {
            break;
        };
        tail.push(name.to_os_string());
        let Some(parent) = existing.parent() else {
            break;
        };
        existing = parent;
    }
    let mut out = if existing.exists() {
        fs::canonicalize(existing).unwrap_or_else(|_| existing.to_path_buf())
    } else {
        existing.to_path_buf()
    };
    for part in tail.into_iter().rev() {
        out.push(part);
    }
    Ok(out)
}

fn ensure_key_outside_bundle_dir(bundle_dir: &Path, key_path: &Path) -> Result<(), LabError> {
    let norm_bundle = normalize_path_best_effort(bundle_dir)?;
    let norm_key = normalize_path_best_effort(key_path)?;
    if norm_key == norm_bundle || norm_key.starts_with(&norm_bundle) {
        return Err(LabError::Internal(format!(
            "ml_bundle: key_path ({}) must NOT be inside bundle_dir ({}) to prevent accidental private key upload",
            key_path.display(),
            bundle_dir.display()
        )));
    }
    if norm_bundle.starts_with(&norm_key) {
        return Err(LabError::Internal(format!(
            "ml_bundle: bundle_dir ({}) must not be inside key_path ({})",
            bundle_dir.display(),
            key_path.display()
        )));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Causal cross-sectional transforms (Acklam rational inverse normal CDF)
// ---------------------------------------------------------------------------

/// Peter Acklam's rational approximation for the inverse standard normal CDF `Phi^{-1}(p)`
/// (max relative error < 1.15e-9 across `(0, 1)`).
fn acklam_norm_inv(p: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969_683_028_665_376e+01,
        2.209_460_984_245_205e+02,
        -2.759_285_104_469_687e+02,
        1.383_577_518_672_69e+02,
        -3.066_479_806_614_716e+01,
        2.506_628_277_459_239e+00,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e+01,
        1.615_858_368_580_409e+02,
        -1.556_989_798_598_866e+02,
        6.680_131_188_771_972e+01,
        -1.328_068_155_288_572e+01,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-03,
        -3.223_964_580_411_365e-01,
        -2.400_758_277_161_838e+00,
        -2.549_732_539_343_734e+00,
        4.374_664_141_464_968e+00,
        2.938_163_982_698_783e+00,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-03,
        3.224_671_290_700_398e-01,
        2.445_134_137_142_996e+00,
        3.754_408_661_907_416e+00,
    ];
    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    let p = p.clamp(1e-12, 1.0 - 1e-12);
    if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

/// Apply causal cross-sectional transform in place over finite entries of `slice`.
fn transform_cs_slice(slice: &mut [f64], transform: BundleTransform) {
    match transform {
        BundleTransform::CsRank | BundleTransform::CsRankGauss => {
            let mut order: Vec<(f64, usize)> = slice
                .iter()
                .enumerate()
                .filter_map(|(i, &v)| v.is_finite().then_some((if v == 0.0 { 0.0 } else { v }, i)))
                .collect();
            let k = order.len();
            if k == 0 {
                return;
            }
            if let [(_, idx0)] = order.as_slice() {
                if let Some(slot) = slice.get_mut(*idx0) {
                    *slot = 0.0;
                }
                return;
            }
            order.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            let mut i = 0usize;
            while let Some(&(val_i, _)) = order.get(i) {
                let bits_i = val_i.to_bits();
                let mut j = i + 1;
                while order.get(j).is_some_and(|&(vj, _)| vj.to_bits() == bits_i) {
                    j += 1;
                }
                let val = if transform == BundleTransform::CsRank {
                    // Centered average rank in [-1.0, 1.0].
                    let avg_rank0 = 0.5 * ((i + j - 1) as f64);
                    2.0 * (avg_rank0 / ((k - 1) as f64)) - 1.0
                } else {
                    // Van der Waerden probability p = avg_rank_1based / (k + 1) in (0, 1).
                    let avg_rank1 = 0.5 * ((i + 1 + j) as f64);
                    let p = avg_rank1 / ((k + 1) as f64);
                    acklam_norm_inv(p)
                };
                for &(_, idx) in order.get(i..j).unwrap_or_default() {
                    if let Some(slot) = slice.get_mut(idx) {
                        *slot = val;
                    }
                }
                i = j;
            }
        }
        BundleTransform::CsZscore => {
            let mut sum = 0.0_f64;
            let mut cnt = 0usize;
            for &v in slice.iter() {
                if v.is_finite() {
                    sum += v;
                    cnt += 1;
                }
            }
            if cnt == 0 {
                return;
            }
            if cnt == 1 {
                for v in slice.iter_mut() {
                    if v.is_finite() {
                        *v = 0.0;
                    }
                }
                return;
            }
            let mean = sum / (cnt as f64);
            let mut ss = 0.0_f64;
            for &v in slice.iter() {
                if v.is_finite() {
                    let d = v - mean;
                    ss += d * d;
                }
            }
            let std = (ss / ((cnt - 1) as f64)).sqrt();
            if std <= 1e-12 || !std.is_finite() {
                for v in slice.iter_mut() {
                    if v.is_finite() {
                        *v = 0.0;
                    }
                }
            } else {
                for v in slice.iter_mut() {
                    if v.is_finite() {
                        *v = (*v - mean) / std;
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Standard NumPy `.npy` v1.0 writer & v1.0/v2.0/v3.0 2D reader
// ---------------------------------------------------------------------------

fn encode_npy_v1_header(descr: &str, shape: &[usize]) -> Result<Vec<u8>, LabError> {
    let shape_str = match shape {
        [d0] => format!("({d0},)"),
        _ => {
            let parts: Vec<String> = shape.iter().map(usize::to_string).collect();
            format!("({})", parts.join(", "))
        }
    };
    let mut dict =
        format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape_str}, }}");
    // Total preamble (6 magic + 2 version + 2 header_len + header_bytes) must be 64-byte aligned.
    let preamble_without_pad = 10 + dict.len() + 1; // +1 for trailing '\n'
    let rem = preamble_without_pad % 64;
    let pad = if rem == 0 { 0 } else { 64 - rem };
    for _ in 0..pad {
        dict.push(' ');
    }
    dict.push('\n');
    let header_len = u16::try_from(dict.len())
        .map_err(|_| LabError::Internal("ml_bundle: npy v1.0 header exceeds 65535 bytes".into()))?;
    let mut out = Vec::with_capacity(10 + dict.len());
    out.extend_from_slice(NPY_MAGIC);
    out.push(1u8);
    out.push(0u8);
    out.extend_from_slice(&header_len.to_le_bytes());
    out.extend_from_slice(dict.as_bytes());
    Ok(out)
}

fn encode_npy_f32(values: &[f32], shape: &[usize]) -> Result<Vec<u8>, LabError> {
    let header = encode_npy_v1_header("<f4", shape)?;
    let mut buf = Vec::with_capacity(header.len() + values.len() * 4);
    buf.extend_from_slice(&header);
    for &v in values {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    Ok(buf)
}

fn encode_npy_bool(values: &[bool], shape: &[usize]) -> Result<Vec<u8>, LabError> {
    let header = encode_npy_v1_header("|b1", shape)?;
    let mut buf = Vec::with_capacity(header.len() + values.len());
    buf.extend_from_slice(&header);
    for &b in values {
        buf.push(u8::from(b));
    }
    Ok(buf)
}

fn parse_npy_header_str_field<'a>(header: &'a str, key: &str) -> Option<&'a str> {
    let single = format!("'{key}'");
    let double = format!("\"{key}\"");
    let (_, after_key) = header
        .split_once(&single)
        .or_else(|| header.split_once(&double))?;
    let rest = after_key.split_once(':')?.1.trim_start();
    let (quote, inner) = rest
        .strip_prefix('\'')
        .map(|s| ('\'', s))
        .or_else(|| rest.strip_prefix('"').map(|s| ('"', s)))?;
    inner.split_once(quote).map(|(val, _)| val)
}

fn parse_npy_header_bool_field(header: &str, key: &str) -> Option<bool> {
    let single = format!("'{key}'");
    let double = format!("\"{key}\"");
    let (_, after_key) = header
        .split_once(&single)
        .or_else(|| header.split_once(&double))?;
    let rest = after_key.split_once(':')?.1.trim_start();
    if rest.starts_with("False") {
        Some(false)
    } else if rest.starts_with("True") {
        Some(true)
    } else {
        None
    }
}

fn parse_npy_header_shape_2d(header: &str) -> Result<(usize, usize), LabError> {
    let (_, after_key) = header
        .split_once("'shape'")
        .or_else(|| header.split_once("\"shape\""))
        .ok_or_else(|| LabError::Internal("ml_bundle: npy header missing 'shape'".into()))?;
    let (_, inside) = after_key
        .split_once('(')
        .ok_or_else(|| LabError::Internal("ml_bundle: npy header shape missing '('".into()))?;
    let (dims_str, _) = inside
        .split_once(')')
        .ok_or_else(|| LabError::Internal("ml_bundle: npy header shape missing ')'".into()))?;
    let dims: Result<Vec<usize>, _> = dims_str
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| {
            s.parse::<usize>().map_err(|_| {
                LabError::Internal(format!("ml_bundle: invalid npy shape dimension {s:?}"))
            })
        })
        .collect();
    let dims = dims?;
    let [r, c] = dims.as_slice() else {
        return Err(LabError::Internal(format!(
            "ml_bundle: expected 2D prediction .npy array, got shape {dims:?}"
        )));
    };
    Ok((*r, *c))
}

fn read_npy_2d_f64(bytes: &[u8]) -> Result<(Vec<f64>, usize, usize), LabError> {
    let Some(magic) = bytes.get(..6) else {
        return Err(LabError::Internal(
            "ml_bundle: invalid .npy file (missing \\x93NUMPY magic)".into(),
        ));
    };
    if bytes.len() < 10 || magic != NPY_MAGIC {
        return Err(LabError::Internal(
            "ml_bundle: invalid .npy file (missing \\x93NUMPY magic)".into(),
        ));
    }
    let major = bytes.get(6).copied().unwrap_or(0);
    let minor = bytes.get(7).copied().unwrap_or(0);
    let (header_len, data_start) = match (major, minor) {
        (1, 0) => {
            let hbytes: [u8; 2] = bytes
                .get(8..10)
                .and_then(|s| s.try_into().ok())
                .ok_or_else(|| LabError::Internal("ml_bundle: truncated .npy v1 header".into()))?;
            let hlen = u16::from_le_bytes(hbytes) as usize;
            (hlen, 10 + hlen)
        }
        (2, 0) | (3, 0) => {
            let hbytes: [u8; 4] = bytes
                .get(8..12)
                .and_then(|s| s.try_into().ok())
                .ok_or_else(|| {
                    LabError::Internal("ml_bundle: truncated .npy v2/v3 header".into())
                })?;
            let hlen = u32::from_le_bytes(hbytes) as usize;
            (hlen, 12 + hlen)
        }
        _ => {
            return Err(LabError::Internal(format!(
                "ml_bundle: unsupported .npy format version {major}.{minor}"
            )));
        }
    };
    let header_start = data_start
        .checked_sub(header_len)
        .ok_or_else(|| LabError::Internal("ml_bundle: invalid .npy header offset".into()))?;
    let header_bytes = bytes
        .get(header_start..data_start)
        .ok_or_else(|| LabError::Internal("ml_bundle: truncated .npy header payload".into()))?;
    let header = std::str::from_utf8(header_bytes)
        .map_err(|e| LabError::Internal(format!("ml_bundle: non-UTF8 .npy header: {e}")))?;

    let descr = parse_npy_header_str_field(header, "descr")
        .ok_or_else(|| LabError::Internal("ml_bundle: .npy header missing 'descr'".into()))?;
    let fortran_order = parse_npy_header_bool_field(header, "fortran_order").ok_or_else(|| {
        LabError::Internal("ml_bundle: .npy header missing 'fortran_order'".into())
    })?;
    let (rows, cols) = parse_npy_header_shape_2d(header)?;

    let n_elems = rows
        .checked_mul(cols)
        .ok_or_else(|| LabError::Internal("ml_bundle: .npy shape overflow".into()))?;
    let payload = bytes
        .get(data_start..)
        .ok_or_else(|| LabError::Internal("ml_bundle: truncated .npy payload".into()))?;

    let (elem_size, is_f64, big_endian) = match descr {
        "<f4" | "=f4" | "f4" => (4usize, false, false),
        ">f4" => (4usize, false, true),
        "<f8" | "=f8" | "f8" => (8usize, true, false),
        ">f8" => (8usize, true, true),
        other => {
            return Err(LabError::Internal(format!(
                "ml_bundle: unsupported .npy dtype {other:?} (expected float32 or float64)"
            )));
        }
    };
    let expected_bytes = n_elems
        .checked_mul(elem_size)
        .ok_or_else(|| LabError::Internal("ml_bundle: .npy payload byte length overflow".into()))?;
    if payload.len() != expected_bytes {
        return Err(LabError::Internal(format!(
            "ml_bundle: .npy payload size {} != expected {expected_bytes} for shape ({rows}, {cols}) dtype {descr}",
            payload.len()
        )));
    }

    let mut raw = Vec::with_capacity(n_elems);
    if is_f64 {
        let (chunks, _) = payload.as_chunks::<8>();
        for &arr in chunks {
            let v = if big_endian {
                f64::from_be_bytes(arr)
            } else {
                f64::from_le_bytes(arr)
            };
            raw.push(v);
        }
    } else {
        let (chunks, _) = payload.as_chunks::<4>();
        for &arr in chunks {
            let v = if big_endian {
                f32::from_be_bytes(arr)
            } else {
                f32::from_le_bytes(arr)
            };
            raw.push(f64::from(v));
        }
    }

    if !fortran_order {
        return Ok((raw, rows, cols));
    }
    // Transpose column-major (Fortran order) to row-major (C order).
    let mut c_order = vec![0.0_f64; n_elems];
    for c in 0..cols {
        for r in 0..rows {
            if let (Some(dst), Some(&src)) = (c_order.get_mut(r * cols + c), raw.get(c * rows + r))
            {
                *dst = src;
            }
        }
    }
    Ok((c_order, rows, cols))
}

fn bytes_to_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut hex = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        hex.push(HEX.get((byte >> 4) as usize).copied().unwrap_or(b'0') as char);
        hex.push(HEX.get((byte & 0x0f) as usize).copied().unwrap_or(b'0') as char);
    }
    hex
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    bytes_to_hex(digest.as_slice())
}

fn compute_bundle_id(
    shape: [usize; 3],
    transform: &str,
    purge_gap: usize,
    features_npy: &[u8],
    labels_npy: Option<&[u8]>,
    mask_npy: &[u8],
) -> String {
    let [n_dates, n_assets, n_features] = shape;
    let mut id_hasher = Sha256::new();
    id_hasher.update(BUNDLE_ID_DOMAIN);
    id_hasher.update((n_dates as u64).to_le_bytes());
    id_hasher.update((n_assets as u64).to_le_bytes());
    id_hasher.update((n_features as u64).to_le_bytes());
    id_hasher.update((transform.len() as u64).to_le_bytes());
    id_hasher.update(transform.as_bytes());
    id_hasher.update((purge_gap as u64).to_le_bytes());
    id_hasher.update((features_npy.len() as u64).to_le_bytes());
    id_hasher.update(features_npy);
    if let Some(l_bytes) = labels_npy {
        id_hasher.update([1u8]);
        id_hasher.update((l_bytes.len() as u64).to_le_bytes());
        id_hasher.update(l_bytes);
    } else {
        id_hasher.update([0u8]);
    }
    id_hasher.update((mask_npy.len() as u64).to_le_bytes());
    id_hasher.update(mask_npy);
    let id_digest = id_hasher.finalize();
    bytes_to_hex(id_digest.as_slice().get(..16).unwrap_or_default())
}

// ---------------------------------------------------------------------------
// Public Export & Import Entry Points
// ---------------------------------------------------------------------------

/// Export a zero-PII desensitized ML bundle (`.npy` payloads + `manifest.json`) to `bundle_dir`
/// and persist the matching inverse permutation & identity key separately at `key_path`.
pub fn export_desensitized_bundle(
    req: &DesensitizedExportRequest<'_>,
) -> Result<DesensitizedExportResult, LabError> {
    if req.purge_gap == 0 {
        return Err(LabError::Internal(
            "ml_bundle: purge_gap must be >= 1 to physically erase post-cutoff label tails".into(),
        ));
    }
    let n_dates = req.dates.len();
    let n_assets = req.codes.len();
    let n_features = req.feature_names.len();
    if n_dates == 0 || n_assets == 0 || n_features == 0 {
        return Err(LabError::Internal(format!(
            "ml_bundle: non-empty dates, codes, and feature_names required (got T={n_dates}, N={n_assets}, F={n_features})"
        )));
    }
    if req.cutoff.trim().is_empty() {
        return Err(LabError::Internal(
            "ml_bundle: cutoff must be non-empty".into(),
        ));
    }

    let tn = n_dates
        .checked_mul(n_assets)
        .ok_or_else(|| LabError::Internal("ml_bundle: T*N overflow".into()))?;
    let tnf = tn
        .checked_mul(n_features)
        .ok_or_else(|| LabError::Internal("ml_bundle: T*N*F overflow".into()))?;
    if req.features.len() != tnf {
        return Err(LabError::Internal(format!(
            "ml_bundle: features length {} != T*N*F ({tnf})",
            req.features.len()
        )));
    }
    if let Some(labels) = req.labels
        && labels.len() != tn
    {
        return Err(LabError::Internal(format!(
            "ml_bundle: labels length {} != T*N ({tn})",
            labels.len()
        )));
    }
    if let Some(mask) = req.mask
        && mask.len() != tn
    {
        return Err(LabError::Internal(format!(
            "ml_bundle: mask length {} != T*N ({tn})",
            mask.len()
        )));
    }

    ensure_key_outside_bundle_dir(req.bundle_dir, req.key_path)?;

    // 1. Apply causal cross-sectional transform independently on each (t, f) over finite masked cells.
    let mut transformed_features = vec![f64::NAN; tnf];
    let mut cs_buf = vec![f64::NAN; n_assets];
    for t in 0..n_dates {
        let mask_row = req
            .mask
            .and_then(|m| m.get(t * n_assets..(t + 1) * n_assets));
        for f in 0..n_features {
            for (i, slot) in cs_buf.iter_mut().enumerate().take(n_assets) {
                let active = mask_row.is_none_or(|m| m.get(i).copied().unwrap_or(false));
                let raw = req
                    .features
                    .get((t * n_assets + i) * n_features + f)
                    .copied()
                    .unwrap_or(f64::NAN);
                *slot = if active && raw.is_finite() {
                    raw
                } else {
                    f64::NAN
                };
            }
            transform_cs_slice(&mut cs_buf, req.transform);
            for (i, &val) in cs_buf.iter().enumerate().take(n_assets) {
                if let Some(dst) = transformed_features.get_mut((t * n_assets + i) * n_features + f)
                {
                    *dst = val;
                }
            }
        }
    }

    // 2. Deterministic SplitMix64 permutations: perm[new_pos] = orig_idx.
    let mut rng = SplitMix64::new(req.seed);
    let mut asset_perm: Vec<usize> = (0..n_assets).collect();
    rng.shuffle(&mut asset_perm);
    let mut feature_perm: Vec<usize> = (0..n_features).collect();
    rng.shuffle(&mut feature_perm);

    // 3. Permute features -> float32 (T, N_perm, F_perm).
    let mut perm_features = vec![f32::NAN; tnf];
    for t in 0..n_dates {
        for (p_a, &orig_a) in asset_perm.iter().enumerate() {
            let dst_off = (t * n_assets + p_a) * n_features;
            let src_off = (t * n_assets + orig_a) * n_features;
            for (p_f, &orig_f) in feature_perm.iter().enumerate() {
                let v = transformed_features
                    .get(src_off + orig_f)
                    .copied()
                    .unwrap_or(f64::NAN);
                if let Some(dst) = perm_features.get_mut(dst_off + p_f) {
                    *dst = if v.is_finite() { v as f32 } else { f32::NAN };
                }
            }
        }
    }

    // 4. Permute mask -> bool (T, N_perm).
    let mut perm_mask = vec![true; tn];
    if let Some(mask) = req.mask {
        for t in 0..n_dates {
            let row_off = t * n_assets;
            for (p_a, &orig_a) in asset_perm.iter().enumerate() {
                if let (Some(dst), Some(&src)) =
                    (perm_mask.get_mut(row_off + p_a), mask.get(row_off + orig_a))
                {
                    *dst = src;
                }
            }
        }
    }

    // 5. Optional labels: physically erase last `purge_gap` rows AND masked-out cells to NaN,
    //    then permute -> float32 (T, N_perm).
    let perm_labels: Option<Vec<f32>> = req.labels.map(|raw_labels| {
        let purge_start = n_dates.saturating_sub(req.purge_gap);
        let mut out = vec![f32::NAN; tn];
        for t in 0..purge_start {
            let row_off = t * n_assets;
            for (p_a, &orig_a) in asset_perm.iter().enumerate() {
                if !perm_mask.get(row_off + p_a).copied().unwrap_or(false) {
                    continue;
                }
                let v = raw_labels
                    .get(row_off + orig_a)
                    .copied()
                    .unwrap_or(f64::NAN);
                if v.is_finite()
                    && let Some(dst) = out.get_mut(row_off + p_a)
                {
                    *dst = v as f32;
                }
            }
        }
        out
    });

    // 6. Encode standard `.npy` v1.0 payloads.
    let features_npy = encode_npy_f32(&perm_features, &[n_dates, n_assets, n_features])?;
    let labels_npy = match &perm_labels {
        Some(l) => Some(encode_npy_f32(l, &[n_dates, n_assets])?),
        None => None,
    };
    let mask_npy = encode_npy_bool(&perm_mask, &[n_dates, n_assets])?;

    // 7. Compute cryptographic 32-hex `bundle_id` over transformed `.npy` payloads + metadata.
    let tf_str = req.transform.as_str();
    let bundle_id = compute_bundle_id(
        [n_dates, n_assets, n_features],
        tf_str,
        req.purge_gap,
        &features_npy,
        labels_npy.as_deref(),
        &mask_npy,
    );

    // 8. Persist `.npy` payloads and zero-PII `manifest.json` in `bundle_dir`.
    fs::create_dir_all(req.bundle_dir).map_err(|e| {
        LabError::Internal(format!(
            "ml_bundle: failed to create bundle_dir {}: {e}",
            req.bundle_dir.display()
        ))
    })?;

    let mut files = Vec::new();
    let mut sha256_map = BTreeMap::new();

    fs::write(req.bundle_dir.join("features.npy"), &features_npy)
        .map_err(|e| LabError::Internal(format!("ml_bundle: failed to write features.npy: {e}")))?;
    files.push("features.npy".to_string());
    sha256_map.insert("features.npy".to_string(), sha256_hex(&features_npy));

    if let Some(ref l_bytes) = labels_npy {
        fs::write(req.bundle_dir.join("labels.npy"), l_bytes).map_err(|e| {
            LabError::Internal(format!("ml_bundle: failed to write labels.npy: {e}"))
        })?;
        files.push("labels.npy".to_string());
        sha256_map.insert("labels.npy".to_string(), sha256_hex(l_bytes));
    }

    fs::write(req.bundle_dir.join("mask.npy"), &mask_npy)
        .map_err(|e| LabError::Internal(format!("ml_bundle: failed to write mask.npy: {e}")))?;
    files.push("mask.npy".to_string());
    sha256_map.insert("mask.npy".to_string(), sha256_hex(&mask_npy));

    let manifest = BundleManifest {
        bundle_id: bundle_id.clone(),
        shape: [n_dates, n_assets, n_features],
        transform: tf_str.to_string(),
        purge_gap: req.purge_gap,
        files,
        sha256: sha256_map,
    };
    let manifest_bytes = serde_json::to_vec_pretty(&manifest).map_err(|e| {
        LabError::Internal(format!("ml_bundle: manifest serialization failed: {e}"))
    })?;
    let manifest_sha256 = sha256_hex(&manifest_bytes);
    fs::write(req.bundle_dir.join("manifest.json"), &manifest_bytes).map_err(|e| {
        LabError::Internal(format!("ml_bundle: failed to write manifest.json: {e}"))
    })?;

    // 9. Persist `private_key.json` separately at `key_path`.
    if let Some(parent) = req.key_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| {
            LabError::Internal(format!(
                "ml_bundle: failed to create key_path parent {}: {e}",
                parent.display()
            ))
        })?;
    }
    let priv_key = BundlePrivateKey {
        bundle_id: bundle_id.clone(),
        cutoff: req.cutoff.to_string(),
        dates: req.dates.to_vec(),
        codes: req.codes.to_vec(),
        feature_names: req.feature_names.to_vec(),
        asset_perm,
        feature_perm,
        shape: [n_dates, n_assets, n_features],
    };
    let key_bytes = serde_json::to_vec_pretty(&priv_key).map_err(|e| {
        LabError::Internal(format!("ml_bundle: private key serialization failed: {e}"))
    })?;
    fs::write(req.key_path, &key_bytes).map_err(|e| {
        LabError::Internal(format!(
            "ml_bundle: failed to write private key {}: {e}",
            req.key_path.display()
        ))
    })?;

    Ok(DesensitizedExportResult {
        bundle_id,
        bundle_dir: req.bundle_dir.to_path_buf(),
        key_path: req.key_path.to_path_buf(),
        n_dates,
        n_assets,
        n_features,
        transform: tf_str.to_string(),
        purge_gap: req.purge_gap,
        manifest_sha256,
    })
}

fn validate_bijection(perm: &[usize], expected_len: usize, label: &str) -> Result<(), LabError> {
    if perm.len() != expected_len {
        return Err(LabError::Internal(format!(
            "ml_bundle: {label} length {} != expected {expected_len}",
            perm.len()
        )));
    }
    let mut seen = vec![false; expected_len];
    for &idx in perm {
        let Some(slot) = seen.get_mut(idx) else {
            return Err(LabError::Internal(format!(
                "ml_bundle: {label} is not a valid permutation of 0..{expected_len}"
            )));
        };
        if *slot {
            return Err(LabError::Internal(format!(
                "ml_bundle: {label} is not a valid permutation of 0..{expected_len}"
            )));
        }
        *slot = true;
    }
    Ok(())
}

/// Verify `expected_bundle_id` and `(pred_t, pred_n)` against `private_key.json` at `key_path`,
/// then invert `asset_perm` to restore predictions to original `(T, N)` asset order.
pub fn import_desensitized_predictions(
    pred_values: &[f64],
    pred_t: usize,
    pred_n: usize,
    expected_bundle_id: &str,
    key_path: &Path,
) -> Result<DesensitizedImportResult, LabError> {
    let key_bytes = fs::read(key_path).map_err(|e| {
        LabError::Internal(format!(
            "ml_bundle: failed to read private key {}: {e}",
            key_path.display()
        ))
    })?;
    let key: BundlePrivateKey = serde_json::from_slice(&key_bytes).map_err(|e| {
        LabError::Internal(format!(
            "ml_bundle: invalid private key JSON {}: {e}",
            key_path.display()
        ))
    })?;

    if key.bundle_id != expected_bundle_id {
        return Err(LabError::Internal(format!(
            "ml_bundle: bundle_id mismatch (expected {expected_bundle_id:?}, key has {:?})",
            key.bundle_id
        )));
    }
    let [key_t, key_n, _key_f] = key.shape;
    if key.dates.len() != key_t || key.codes.len() != key_n {
        return Err(LabError::Internal(format!(
            "ml_bundle: corrupted private key shape {:?} vs dates={} codes={}",
            key.shape,
            key.dates.len(),
            key.codes.len()
        )));
    }
    if pred_t != key_t || pred_n != key_n {
        return Err(LabError::Internal(format!(
            "ml_bundle: prediction shape ({pred_t}, {pred_n}) != bundle shape ({key_t}, {key_n})"
        )));
    }
    let expected_len = pred_t
        .checked_mul(pred_n)
        .ok_or_else(|| LabError::Internal("ml_bundle: prediction shape overflow".into()))?;
    if pred_values.len() != expected_len {
        return Err(LabError::Internal(format!(
            "ml_bundle: pred_values length {} != expected {expected_len}",
            pred_values.len()
        )));
    }
    validate_bijection(&key.asset_perm, key_n, "asset_perm")?;

    // Invert asset permutation: perm[p_a] = orig_a => restored[t, orig_a] = pred[t, p_a].
    let mut restored = vec![f64::NAN; expected_len];
    for t in 0..pred_t {
        let off = t * pred_n;
        for (p_a, &orig_a) in key.asset_perm.iter().enumerate() {
            if let (Some(dst), Some(&src)) =
                (restored.get_mut(off + orig_a), pred_values.get(off + p_a))
            {
                *dst = src;
            }
        }
    }

    Ok(DesensitizedImportResult {
        values: restored,
        dates: key.dates,
        codes: key.codes,
        cutoff: key.cutoff,
        bundle_id: key.bundle_id,
    })
}

/// Strictly verify a desensitized bundle directory (`manifest.json` + allowlisted `.npy` files)
/// before off-machine packaging or upload (`AF-148`).
///
/// Fails closed if:
/// - `manifest.json` is missing or malformed;
/// - `expected_bundle_id` is supplied and differs from `manifest.bundle_id`;
/// - `manifest.files` contains any filename outside `["features.npy", "mask.npy", "labels.npy"]`,
///   duplicates, or omits `features.npy` / `mask.npy`;
/// - any file's SHA-256 checksum disagrees with `manifest.sha256` (or entry is missing/extra);
/// - recomputed cryptographic `bundle_id` disagrees with `manifest.bundle_id`.
///
/// Returns `(manifest.bundle_id, files)` where `files` starts with `("manifest.json", manifest_bytes)`
/// followed by each verified `(fname, bytes)`.
type VerifiedBundleFiles = (String, Vec<(String, Vec<u8>)>);

pub fn verify_desensitized_bundle_dir(
    bundle_dir: &Path,
    expected_bundle_id: Option<&str>,
) -> Result<VerifiedBundleFiles, LabError> {
    let manifest_path = bundle_dir.join("manifest.json");
    let manifest_meta = fs::symlink_metadata(&manifest_path).map_err(|e| {
        LabError::Internal(format!(
            "ml_bundle: failed to stat manifest.json {}: {e}",
            manifest_path.display()
        ))
    })?;
    if !manifest_meta.file_type().is_file() {
        return Err(LabError::Internal(format!(
            "ml_bundle: manifest.json {} must be a regular file",
            manifest_path.display()
        )));
    }
    let manifest_bytes = fs::read(&manifest_path).map_err(|e| {
        LabError::Internal(format!(
            "ml_bundle: failed to read manifest.json {}: {e}",
            manifest_path.display()
        ))
    })?;
    let manifest: BundleManifest = serde_json::from_slice(&manifest_bytes).map_err(|e| {
        LabError::Internal(format!(
            "ml_bundle: invalid manifest.json {}: {e}",
            manifest_path.display()
        ))
    })?;

    if let Some(exp) = expected_bundle_id
        && manifest.bundle_id != exp
    {
        return Err(LabError::Internal(format!(
            "ml_bundle: bundle_id mismatch (expected {exp:?}, manifest has {:?})",
            manifest.bundle_id
        )));
    }
    if manifest.purge_gap == 0 {
        return Err(LabError::Internal(
            "ml_bundle: manifest purge_gap must be >= 1".into(),
        ));
    }
    BundleTransform::parse(&manifest.transform)?;

    let mut seen_files: BTreeSet<&str> = BTreeSet::new();
    for fname in &manifest.files {
        if !matches!(fname.as_str(), "features.npy" | "mask.npy" | "labels.npy") {
            return Err(LabError::Internal(format!(
                "ml_bundle: manifest contains disallowed file {fname:?}"
            )));
        }
        if !seen_files.insert(fname.as_str()) {
            return Err(LabError::Internal(format!(
                "ml_bundle: manifest contains duplicate file {fname:?}"
            )));
        }
    }
    if !seen_files.contains("features.npy") || !seen_files.contains("mask.npy") {
        return Err(LabError::Internal(
            "ml_bundle: manifest missing required features.npy or mask.npy".into(),
        ));
    }
    for key in manifest.sha256.keys() {
        if !seen_files.contains(key.as_str()) {
            return Err(LabError::Internal(format!(
                "ml_bundle: manifest sha256 contains disallowed file {key:?}"
            )));
        }
    }

    let canonical_manifest_bytes = serde_json::to_vec_pretty(&manifest).map_err(|e| {
        LabError::Internal(format!(
            "ml_bundle: failed to serialize canonical manifest.json: {e}"
        ))
    })?;
    let mut verified_files: Vec<(String, Vec<u8>)> = Vec::with_capacity(1 + manifest.files.len());
    verified_files.push(("manifest.json".to_string(), canonical_manifest_bytes));

    let mut features_idx: Option<usize> = None;
    let mut labels_idx: Option<usize> = None;
    let mut mask_idx: Option<usize> = None;

    for fname in &manifest.files {
        let expected_sha = manifest.sha256.get(fname).ok_or_else(|| {
            LabError::Internal(format!(
                "ml_bundle: manifest missing sha256 entry for {fname:?}"
            ))
        })?;
        let file_path = bundle_dir.join(fname);
        let file_meta = fs::symlink_metadata(&file_path).map_err(|e| {
            LabError::Internal(format!(
                "ml_bundle: failed to stat manifest file {}: {e}",
                file_path.display()
            ))
        })?;
        if !file_meta.file_type().is_file() {
            return Err(LabError::Internal(format!(
                "ml_bundle: manifest file {} must be a regular file",
                file_path.display()
            )));
        }
        let bytes = fs::read(&file_path).map_err(|e| {
            LabError::Internal(format!(
                "ml_bundle: failed to read manifest file {}: {e}",
                file_path.display()
            ))
        })?;
        let actual_sha = sha256_hex(&bytes);
        if &actual_sha != expected_sha {
            return Err(LabError::Internal(format!(
                "ml_bundle: sha256 mismatch (tampered file {fname:?}: expected {expected_sha}, got {actual_sha})"
            )));
        }
        let slot_idx = verified_files.len();
        match fname.as_str() {
            "features.npy" => features_idx = Some(slot_idx),
            "labels.npy" => labels_idx = Some(slot_idx),
            "mask.npy" => mask_idx = Some(slot_idx),
            _ => {
                return Err(LabError::Internal(format!(
                    "ml_bundle: manifest contains disallowed file {fname:?}"
                )));
            }
        }
        verified_files.push((fname.clone(), bytes));
    }

    let features_bytes = features_idx
        .and_then(|idx| verified_files.get(idx))
        .map(|(_, b)| b.as_slice())
        .ok_or_else(|| {
            LabError::Internal("ml_bundle: manifest missing required features.npy".into())
        })?;
    let mask_bytes = mask_idx
        .and_then(|idx| verified_files.get(idx))
        .map(|(_, b)| b.as_slice())
        .ok_or_else(|| {
            LabError::Internal("ml_bundle: manifest missing required mask.npy".into())
        })?;
    let labels_bytes = labels_idx
        .and_then(|idx| verified_files.get(idx))
        .map(|(_, b)| b.as_slice());

    let recomputed_id = compute_bundle_id(
        manifest.shape,
        &manifest.transform,
        manifest.purge_gap,
        features_bytes,
        labels_bytes,
        mask_bytes,
    );
    if recomputed_id != manifest.bundle_id {
        return Err(LabError::Internal(format!(
            "ml_bundle: bundle_id mismatch (tampered manifest or payload: manifest has {:?}, recomputed {recomputed_id:?})",
            manifest.bundle_id
        )));
    }

    Ok((manifest.bundle_id, verified_files))
}

/// Decode a 2D float32/float64 `.npy` prediction matrix from raw bytes and restore original
/// `(T, N)` asset order via [`import_desensitized_predictions`].
pub fn import_desensitized_predictions_npy_bytes(
    bytes: &[u8],
    expected_bundle_id: &str,
    key_path: &Path,
) -> Result<DesensitizedImportResult, LabError> {
    let (values, rows, cols) = read_npy_2d_f64(bytes)?;
    import_desensitized_predictions(&values, rows, cols, expected_bundle_id, key_path)
}

/// Read a 2D float32/float64 `.npy` prediction matrix from `npy_path` and restore original
/// `(T, N)` asset order via [`import_desensitized_predictions_npy_bytes`].
pub fn import_desensitized_predictions_npy(
    npy_path: &Path,
    expected_bundle_id: &str,
    key_path: &Path,
) -> Result<DesensitizedImportResult, LabError> {
    let bytes = fs::read(npy_path).map_err(|e| {
        LabError::Internal(format!(
            "ml_bundle: failed to read predictions .npy {}: {e}",
            npy_path.display()
        ))
    })?;
    import_desensitized_predictions_npy_bytes(&bytes, expected_bundle_id, key_path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn export_and_import_roundtrip_zero_pii_and_purge_erasure() {
        let tmp = tempfile::tempdir().unwrap();
        let bundle_dir = tmp.path().join("upload_bundle");
        let key_path = tmp.path().join("secrets").join("private_key.json");

        let dates: Vec<String> = (0..6).map(|d| format!("2024-01-0{}", d + 2)).collect();
        let codes = vec![
            "000001.SZ".to_string(),
            "600519.SH".to_string(),
            "300750.SZ".to_string(),
            "601318.SH".to_string(),
        ];
        let feature_names = vec!["secret_alpha_1".to_string(), "secret_alpha_2".to_string()];
        let t_len = dates.len();
        let n_len = codes.len();
        let f_len = feature_names.len();

        let mut features = vec![0.0_f64; t_len * n_len * f_len];
        let mut labels = vec![0.0_f64; t_len * n_len];
        let mut mask = vec![true; t_len * n_len];
        for t in 0..t_len {
            for i in 0..n_len {
                features[(t * n_len + i) * f_len] = (t as f64) * 10.0 + (i as f64) * 1.5;
                features[(t * n_len + i) * f_len + 1] = ((i * 7 + t * 3) % 11) as f64;
                labels[t * n_len + i] = (t * 100 + i) as f64;
            }
        }
        // Mask out cell (1, 2)
        mask[1 * n_len + 2] = false;

        let req = DesensitizedExportRequest {
            features: &features,
            labels: Some(&labels),
            mask: Some(&mask),
            dates: &dates,
            codes: &codes,
            feature_names: &feature_names,
            cutoff: "2024-01-07",
            purge_gap: 2,
            transform: BundleTransform::CsRankGauss,
            seed: 42,
            bundle_dir: &bundle_dir,
            key_path: &key_path,
        };
        let res = export_desensitized_bundle(&req).unwrap();
        assert_eq!(res.bundle_id.len(), 32);
        assert_eq!(res.n_dates, t_len);
        assert_eq!(res.n_assets, n_len);
        assert_eq!(res.n_features, f_len);
        assert_eq!(res.transform, "cs_rank_gauss");
        assert_eq!(res.purge_gap, 2);

        // Zero-PII check on manifest.json
        let manifest_txt = fs::read_to_string(bundle_dir.join("manifest.json")).unwrap();
        for pii in [
            "2024-01-02",
            "2024-01-07",
            "000001.SZ",
            "600519.SH",
            "secret_alpha_1",
            "secret_alpha_2",
        ] {
            assert!(
                !manifest_txt.contains(pii),
                "manifest leaked PII token {pii:?}: {manifest_txt}"
            );
        }

        // Physical purge erasure check on labels.npy
        let labels_bytes = fs::read(bundle_dir.join("labels.npy")).unwrap();
        let (lbl_vals, lr, lc) = read_npy_2d_f64(&labels_bytes).unwrap();
        assert_eq!((lr, lc), (t_len, n_len));
        // Last purge_gap = 2 rows (t = 4, 5) must be 100% NaN
        for t in (t_len - 2)..t_len {
            for c in 0..n_len {
                assert!(
                    lbl_vals[t * n_len + c].is_nan(),
                    "tail label ({t}, {c}) was not erased"
                );
            }
        }

        // Round-trip predictions via .npy (use permuted labels.npy as synthetic predictions!)
        let imported = import_desensitized_predictions_npy(
            &bundle_dir.join("labels.npy"),
            &res.bundle_id,
            &key_path,
        )
        .unwrap();
        assert_eq!(imported.dates, dates);
        assert_eq!(imported.codes, codes);
        assert_eq!(imported.cutoff, "2024-01-07");
        assert_eq!(imported.bundle_id, res.bundle_id);
        // Cell (1, 2) was masked out -> NaN
        assert!(imported.values[1 * n_len + 2].is_nan());
        // Non-purged, non-masked cell (2, 3) matches original label exactly
        assert_eq!(imported.values[2 * n_len + 3], labels[2 * n_len + 3]);

        // Fail-closed checks: wrong bundle_id and wrong shape
        assert!(
            import_desensitized_predictions(
                &lbl_vals,
                t_len,
                n_len,
                "00000000000000000000000000000000",
                &key_path
            )
            .is_err()
        );
        assert!(
            import_desensitized_predictions(&lbl_vals, t_len - 1, n_len, &res.bundle_id, &key_path)
                .is_err()
        );
    }

    #[test]
    fn key_inside_bundle_dir_is_rejected() {
        let tmp = tempfile::tempdir().unwrap();
        let bundle_dir = tmp.path().join("bundle");
        let bad_key = bundle_dir.join("private_key.json");
        let req = DesensitizedExportRequest {
            features: &[1.0, 2.0],
            labels: None,
            mask: None,
            dates: &["2024-01-02".into()],
            codes: &["A".into(), "B".into()],
            feature_names: &["f0".into()],
            cutoff: "2024-01-02",
            purge_gap: 1,
            transform: BundleTransform::CsRank,
            seed: 7,
            bundle_dir: &bundle_dir,
            key_path: &bad_key,
        };
        let err = export_desensitized_bundle(&req).unwrap_err();
        assert!(format!("{err:?}").contains("must NOT be inside bundle_dir"));
    }

    #[test]
    fn acklam_norm_inv_symmetry_and_accuracy() {
        assert!(acklam_norm_inv(0.5).abs() < 1e-12);
        assert!((acklam_norm_inv(0.8413447460685429) - 1.0).abs() < 1e-8);
        assert!((acklam_norm_inv(0.15865525393145707) + 1.0).abs() < 1e-8);
        assert!((acklam_norm_inv(0.9772498680518208) - 2.0).abs() < 1e-8);
        assert!((acklam_norm_inv(0.0013498980316300933) + 3.0).abs() < 1e-7);
    }

    #[test]
    fn verify_desensitized_bundle_dir_valid_and_fail_closed() {
        let tmp = tempfile::tempdir().unwrap();
        let bundle_dir = tmp.path().join("bundle");
        let key_path = tmp.path().join("private_key.json");

        let dates: Vec<String> = (0..4).map(|d| format!("2024-02-0{}", d + 1)).collect();
        let codes = vec!["000001.SZ".to_string(), "600519.SH".to_string()];
        let feature_names = vec!["f0".to_string(), "f1".to_string()];
        let features: Vec<f64> = (0..(4 * 2 * 2)).map(|i| i as f64 * 0.5).collect();
        let labels: Vec<f64> = (0..(4 * 2)).map(|i| i as f64).collect();
        let mask = vec![true; 4 * 2];

        let req = DesensitizedExportRequest {
            features: &features,
            labels: Some(&labels),
            mask: Some(&mask),
            dates: &dates,
            codes: &codes,
            feature_names: &feature_names,
            cutoff: "2024-02-04",
            purge_gap: 1,
            transform: BundleTransform::CsRank,
            seed: 99,
            bundle_dir: &bundle_dir,
            key_path: &key_path,
        };
        let res = export_desensitized_bundle(&req).unwrap();

        // 1. Valid bundle passes both with expected_bundle_id=None and Some(&res.bundle_id).
        let (bid, files) = verify_desensitized_bundle_dir(&bundle_dir, None).unwrap();
        assert_eq!(bid, res.bundle_id);
        let names: Vec<&str> = files.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(
            names,
            vec!["manifest.json", "features.npy", "labels.npy", "mask.npy"]
        );
        let (bid2, _) = verify_desensitized_bundle_dir(&bundle_dir, Some(&res.bundle_id)).unwrap();
        assert_eq!(bid2, res.bundle_id);

        // Extra stray file inside bundle_dir (e.g. accidental file) is ignored by manifest allowlist.
        fs::write(bundle_dir.join("stray_notes.txt"), b"should not be packed").unwrap();
        let (_, files_after_stray) =
            verify_desensitized_bundle_dir(&bundle_dir, Some(&res.bundle_id)).unwrap();
        assert_eq!(files_after_stray.len(), 4);
        assert!(
            files_after_stray
                .iter()
                .all(|(n, _)| n != "stray_notes.txt")
        );

        // 2. Mismatched expected_bundle_id fails closed.
        let err = verify_desensitized_bundle_dir(&bundle_dir, Some("deadbeef")).unwrap_err();
        assert!(format!("{err:?}").contains("bundle_id mismatch"));

        // 3. Tampered .npy fails closed with sha256 / tampered error.
        let feat_path = bundle_dir.join("features.npy");
        let orig_feat = fs::read(&feat_path).unwrap();
        let mut tampered_feat = orig_feat.clone();
        *tampered_feat.last_mut().unwrap() ^= 0xff;
        fs::write(&feat_path, &tampered_feat).unwrap();
        let err = verify_desensitized_bundle_dir(&bundle_dir, None).unwrap_err();
        assert!(
            format!("{err:?}").contains("sha256") && format!("{err:?}").contains("tampered"),
            "unexpected error: {err:?}"
        );
        // Restore features.npy.
        fs::write(&feat_path, &orig_feat).unwrap();

        // 4. Unexpected / key file or path traversal in manifest.files fails closed.
        let manifest_path = bundle_dir.join("manifest.json");
        let orig_manifest = fs::read(&manifest_path).unwrap();
        for bad_name in [
            "private_key.json",
            "../private_key.json",
            "sub/features.npy",
        ] {
            let mut m: BundleManifest = serde_json::from_slice(&orig_manifest).unwrap();
            m.files.push(bad_name.to_string());
            fs::write(&manifest_path, serde_json::to_vec(&m).unwrap()).unwrap();
            let err = verify_desensitized_bundle_dir(&bundle_dir, None).unwrap_err();
            assert!(
                format!("{err:?}").contains("disallowed file"),
                "expected disallowed file error for {bad_name:?}, got: {err:?}"
            );
        }

        // 5. Missing required mask.npy in manifest.files fails closed.
        {
            let mut m: BundleManifest = serde_json::from_slice(&orig_manifest).unwrap();
            m.files.retain(|f| f != "mask.npy");
            fs::write(&manifest_path, serde_json::to_vec(&m).unwrap()).unwrap();
            let err = verify_desensitized_bundle_dir(&bundle_dir, None).unwrap_err();
            assert!(format!("{err:?}").contains("missing required"));
        }

        // 6. Tampered manifest metadata (purge_gap changed while .npy checksums match) fails recomputed bundle_id.
        {
            let mut m: BundleManifest = serde_json::from_slice(&orig_manifest).unwrap();
            m.purge_gap = 2;
            fs::write(&manifest_path, serde_json::to_vec(&m).unwrap()).unwrap();
            let err = verify_desensitized_bundle_dir(&bundle_dir, None).unwrap_err();
            assert!(
                format!("{err:?}").contains("bundle_id mismatch")
                    && format!("{err:?}").contains("tampered"),
                "unexpected error: {err:?}"
            );
        }
    }

    #[test]
    fn import_desensitized_predictions_npy_bytes_matches_file_import() {
        let tmp = tempfile::tempdir().unwrap();
        let bundle_dir = tmp.path().join("bundle");
        let key_path = tmp.path().join("secrets").join("private_key.json");

        let dates: Vec<String> = (0..5).map(|d| format!("2024-03-0{}", d + 1)).collect();
        let codes = vec![
            "000001.SZ".to_string(),
            "600519.SH".to_string(),
            "300750.SZ".to_string(),
        ];
        let feature_names = vec!["f0".to_string()];
        let features: Vec<f64> = (0..(5 * 3)).map(|i| (i as f64) * 1.25).collect();
        let labels: Vec<f64> = (0..(5 * 3)).map(|i| (i as f64) + 10.0).collect();

        let req = DesensitizedExportRequest {
            features: &features,
            labels: Some(&labels),
            mask: None,
            dates: &dates,
            codes: &codes,
            feature_names: &feature_names,
            cutoff: "2024-03-05",
            purge_gap: 1,
            transform: BundleTransform::CsZscore,
            seed: 123,
            bundle_dir: &bundle_dir,
            key_path: &key_path,
        };
        let res = export_desensitized_bundle(&req).unwrap();
        let npy_path = bundle_dir.join("labels.npy");
        let npy_bytes = fs::read(&npy_path).unwrap();

        let from_file =
            import_desensitized_predictions_npy(&npy_path, &res.bundle_id, &key_path).unwrap();
        let from_bytes =
            import_desensitized_predictions_npy_bytes(&npy_bytes, &res.bundle_id, &key_path)
                .unwrap();

        assert_eq!(from_bytes.dates, from_file.dates);
        assert_eq!(from_bytes.codes, from_file.codes);
        assert_eq!(from_bytes.cutoff, from_file.cutoff);
        assert_eq!(from_bytes.bundle_id, from_file.bundle_id);
        assert_eq!(from_bytes.values.len(), from_file.values.len());
        for (a, b) in from_bytes.values.iter().zip(from_file.values.iter()) {
            if a.is_nan() {
                assert!(b.is_nan());
            } else {
                assert_eq!(a, b);
            }
        }
    }
}
