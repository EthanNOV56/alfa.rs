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
#[cfg(unix)]
use std::ffi::OsStr;
use std::fs;
use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};

use alfars_contracts::market::missing::MissingReason;
use alfars_core::time::{Date, MarketTz, TradingDate};
use alfars_expr::kernels::cs::{CsStandardizeMode, standardize_row_in_place};
use alfars_persistence::atomic::{AtomicWriteOptions, write_bytes_atomic};
use alfars_persistence::fs::credential::{CredentialReadPolicy, read_secret_bytes};
use alfars_persistence::fs::read_regular_nofollow_bounded;
#[cfg(unix)]
use alfars_persistence::fs::unix::UnixDirectoryChain;
#[cfg(windows)]
use alfars_persistence::fs::windows::WindowsStableDirectory;
use alfars_strat::StratError;

use super::label::{EvaluatedResearchLabel, evaluate_research_label};
use crate::Sha256Hasher;
use crate::data::data_env::format_ymd;
use crate::data::factor_record::FactorValueRecord;
use crate::error::LabError;
use crate::factors::postprocess::resolve_strat_mask;
use crate::session::{AlfarsLab, resolve_symbols};

const NPY_MAGIC: &[u8; 6] = b"\x93NUMPY";
const MAX_PREDICTIONS_NPY_BYTES: usize = 512 * 1024 * 1024;
const BUNDLE_ID_DOMAIN: &[u8] = b"alfars.desensitized-bundle.v1\0";
const PRIVATE_KEY_READ_POLICY: CredentialReadPolicy = CredentialReadPolicy {
    max_bytes: 64 * 1024 * 1024,
    allowed_unix_modes: &[0o400, 0o600],
    require_same_owner: true,
    reject_nul_bytes: true,
};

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

fn lexical_absolute(path: &Path) -> Result<PathBuf, LabError> {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|e| LabError::Internal(format!("ml_bundle: current_dir failed: {e}")))?
            .join(path)
    };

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
    Ok(lex)
}

fn normalize_path_best_effort(path: &Path) -> Result<PathBuf, LabError> {
    let lex = lexical_absolute(path)?;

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

fn write_bundle_file_atomic(path: &Path, bytes: &[u8], label: &str) -> Result<(), LabError> {
    let options = AtomicWriteOptions {
        create_parents: true,
        unix_mode: Some(0o600),
        sync_parent: true,
    };
    write_bytes_atomic(path, bytes, &options).map_err(|e| {
        LabError::Internal(format!(
            "ml_bundle: failed to atomically write {label} {}: {e}",
            path.display()
        ))
    })
}

/// Anchored bundle directory reader enforcing `O_NOFOLLOW` and anti-TOCTOU file
/// identity checks on every bundle member read (ADR-020 Stage 1b Defect #8).
struct AnchoredBundleDir {
    #[cfg(unix)]
    chain: UnixDirectoryChain,
    #[cfg(windows)]
    guard: WindowsStableDirectory,
    #[cfg(windows)]
    root: PathBuf,
    display_root: PathBuf,
}

impl AnchoredBundleDir {
    fn open(bundle_dir: &Path) -> Result<Self, LabError> {
        #[cfg(unix)]
        {
            let abs_dir = lexical_absolute(bundle_dir)?;
            let chain = UnixDirectoryChain::open(&abs_dir).map_err(|e| {
                LabError::Internal(format!(
                    "ml_bundle: failed to anchor bundle_dir {} without following symlinks: {e}",
                    bundle_dir.display()
                ))
            })?;
            Ok(Self {
                chain,
                display_root: bundle_dir.to_path_buf(),
            })
        }
        #[cfg(windows)]
        {
            let abs_dir =
                alfars_persistence::fs::windows_lexical_absolute(bundle_dir).map_err(|e| {
                    LabError::Internal(format!(
                        "ml_bundle: invalid Windows bundle_dir {}: {e}",
                        bundle_dir.display()
                    ))
                })?;
            let guard = WindowsStableDirectory::open(&abs_dir).map_err(|e| {
                LabError::Internal(format!(
                    "ml_bundle: failed to anchor Windows bundle_dir {}: {e}",
                    bundle_dir.display()
                ))
            })?;
            Ok(Self {
                guard,
                root: abs_dir,
                display_root: bundle_dir.to_path_buf(),
            })
        }
        #[cfg(not(any(unix, windows)))]
        {
            Err(LabError::Internal(format!(
                "ml_bundle: no-follow bundle verification unsupported on this platform ({})",
                bundle_dir.display()
            )))
        }
    }

    fn read_regular_file(&self, file_name: &str) -> Result<Vec<u8>, LabError> {
        #[cfg(unix)]
        {
            self.chain
                .read_regular_file_verified_with_hook(&[OsStr::new(file_name)], || {})
                .map_err(|e| {
                    LabError::Internal(format!(
                        "ml_bundle: failed to read {file_name} in {} via O_NOFOLLOW: {e}",
                        self.display_root.display()
                    ))
                })
        }
        #[cfg(windows)]
        {
            use std::io::Read;
            use std::os::windows::fs::OpenOptionsExt;

            self.guard.revalidate().map_err(|e| {
                LabError::Internal(format!(
                    "ml_bundle: bundle_dir {} revalidation failed: {e}",
                    self.display_root.display()
                ))
            })?;
            let path = self.root.join(file_name);
            let mut file = fs::OpenOptions::new()
                .read(true)
                .custom_flags(0x0020_0000) // FILE_FLAG_OPEN_REPARSE_POINT
                .open(&path)
                .map_err(|e| {
                    LabError::Internal(format!(
                        "ml_bundle: failed to open {file_name} in {}: {e}",
                        self.display_root.display()
                    ))
                })?;
            let meta = file.metadata().map_err(|e| {
                LabError::Internal(format!(
                    "ml_bundle: failed to stat opened {file_name} in {}: {e}",
                    self.display_root.display()
                ))
            })?;
            if !meta.file_type().is_file() {
                return Err(LabError::Internal(format!(
                    "ml_bundle: {file_name} in {} must be a regular file",
                    self.display_root.display()
                )));
            }
            let mut bytes = Vec::new();
            file.read_to_end(&mut bytes).map_err(|e| {
                LabError::Internal(format!(
                    "ml_bundle: failed to read {file_name} in {}: {e}",
                    self.display_root.display()
                ))
            })?;
            self.guard.revalidate().map_err(|e| {
                LabError::Internal(format!(
                    "ml_bundle: bundle_dir {} changed during read of {file_name}: {e}",
                    self.display_root.display()
                ))
            })?;
            Ok(bytes)
        }
        #[cfg(not(any(unix, windows)))]
        {
            let _ = file_name;
            Err(LabError::Internal(format!(
                "ml_bundle: no-follow bundle verification unsupported on this platform ({})",
                self.display_root.display()
            )))
        }
    }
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
// Causal cross-sectional transforms (delegated to L2 alfars_expr::kernels::cs)
// ---------------------------------------------------------------------------

/// Apply causal cross-sectional transform in place over finite entries of `slice`.
fn transform_cs_slice(slice: &mut [f64], transform: BundleTransform) {
    match transform {
        BundleTransform::CsRank => standardize_row_in_place(
            slice,
            CsStandardizeMode::Rank {
                lo: -1.0,
                hi: 1.0,
                singleton_zero: true,
            },
            None,
        ),
        BundleTransform::CsRankGauss => standardize_row_in_place(
            slice,
            CsStandardizeMode::RankGaussVanDerWaerden {
                singleton_zero: true,
            },
            None,
        ),
        BundleTransform::CsZscore => standardize_row_in_place(
            slice,
            CsStandardizeMode::ZScore {
                relative_floor: Some(1e-12),
                singleton_zero: true,
            },
            Some(1.0),
        ),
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
    Sha256Hasher::digest_hex(bytes)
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
    let mut id_hasher = Sha256Hasher::new();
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
    bytes_to_hex(id_digest.get(..16).unwrap_or_default())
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

    // 8. Atomically persist `.npy` payloads and zero-PII `manifest.json` in `bundle_dir`
    //    via L1 `write_bytes_atomic` (`manifest.json` published last as commit barrier).
    let mut files = Vec::new();
    let mut sha256_map = BTreeMap::new();

    write_bundle_file_atomic(
        &req.bundle_dir.join("features.npy"),
        &features_npy,
        "features.npy",
    )?;
    files.push("features.npy".to_string());
    sha256_map.insert("features.npy".to_string(), sha256_hex(&features_npy));

    if let Some(ref l_bytes) = labels_npy {
        write_bundle_file_atomic(&req.bundle_dir.join("labels.npy"), l_bytes, "labels.npy")?;
        files.push("labels.npy".to_string());
        sha256_map.insert("labels.npy".to_string(), sha256_hex(l_bytes));
    }

    write_bundle_file_atomic(&req.bundle_dir.join("mask.npy"), &mask_npy, "mask.npy")?;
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
    write_bundle_file_atomic(
        &req.bundle_dir.join("manifest.json"),
        &manifest_bytes,
        "manifest.json",
    )?;

    // 9. Atomically persist `private_key.json` separately at `key_path` with owner-only `0o600`.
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
    write_bundle_file_atomic(req.key_path, &key_bytes, "private key")?;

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
    let key_secret = read_secret_bytes(key_path, &PRIVATE_KEY_READ_POLICY).map_err(|e| {
        LabError::Internal(format!(
            "ml_bundle: failed to read private key {}: {e}",
            key_path.display()
        ))
    })?;
    let key: BundlePrivateKey = serde_json::from_slice(key_secret.as_slice()).map_err(|e| {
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
    let anchored = AnchoredBundleDir::open(bundle_dir)?;
    let manifest_bytes = anchored.read_regular_file("manifest.json")?;
    let manifest: BundleManifest = serde_json::from_slice(&manifest_bytes).map_err(|e| {
        LabError::Internal(format!(
            "ml_bundle: invalid manifest.json {}: {e}",
            bundle_dir.join("manifest.json").display()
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
        let bytes = anchored.read_regular_file(fname)?;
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
    let bytes =
        read_regular_nofollow_bounded(npy_path, MAX_PREDICTIONS_NPY_BYTES).map_err(|e| {
            LabError::Internal(format!(
                "ml_bundle: failed to read predictions .npy {}: {e}",
                npy_path.display()
            ))
        })?;
    import_desensitized_predictions_npy_bytes(&bytes, expected_bundle_id, key_path)
}

/// High-level session request for exporting a zero-PII desensitized ML bundle (`AF-146`).
pub struct LabDesensitizedBundleRequest<'a> {
    pub factors: &'a [&'a FactorValueRecord],
    pub feature_names: &'a [String],
    pub mask_expr: Option<&'a str>,
    pub mask_factor: Option<&'a FactorValueRecord>,
    pub label_expr: Option<&'a str>,
    pub purge_gap: Option<usize>,
    pub transform: BundleTransform,
    pub seed: u64,
    pub bundle_dir: &'a Path,
    pub key_path: &'a Path,
}

fn format_trading_day(td: TradingDate) -> String {
    Date::try_from(td)
        .map(format_ymd)
        .unwrap_or_else(|_| format!("day-{}", td.days()))
}

fn ml_invalid(detail: impl Into<String>) -> LabError {
    LabError::Strat(StratError::InvalidRequest {
        detail: detail.into(),
    })
}

impl AlfarsLab {
    /// Validate factor axes & PIT cutoff (`max_date <= cutoff`), resolve mask and optional
    /// label (enforcing `purge_gap >= required_purge_sessions + 1` fail-closed with
    /// `LabError::Lookahead`), canonically sort symbols, pack `(T, N, F)` tensors, and emit
    /// the hardened zero-PII bundle via [`export_desensitized_bundle`].
    pub fn export_desensitized_bundle(
        &mut self,
        req: &LabDesensitizedBundleRequest<'_>,
    ) -> Result<DesensitizedExportResult, LabError> {
        self.ensure_open()?;
        let first = req
            .factors
            .first()
            .ok_or_else(|| ml_invalid("ml.export_bundle requires at least one factor"))?;
        let dates = first.dates();
        let instruments = first.instruments();
        let n_dates = dates.len();
        let n_assets = instruments.len();
        let n_features = req.factors.len();
        if n_dates == 0 || n_assets == 0 {
            return Err(ml_invalid(
                "ml.export_bundle requires non-empty factor axes",
            ));
        }
        if req.feature_names.len() != n_features {
            return Err(ml_invalid(format!(
                "ml.export_bundle: feature_names length ({}) does not match factors length ({n_features})",
                req.feature_names.len()
            )));
        }
        for (idx, rec) in req.factors.iter().enumerate().skip(1) {
            if rec.dates() != dates || rec.instruments() != instruments {
                let fname = req.feature_names.get(idx).map(String::as_str).unwrap_or("");
                return Err(ml_invalid(format!(
                    "ml.export_bundle: factor[{idx}] ({fname:?}) dates/instruments axis does not match factor[0]"
                )));
            }
        }

        let cutoff_as_of = self.research_as_of()?.ok_or_else(|| {
            ml_invalid(
                "ml.export_bundle requires a research cutoff (call lab.set_cutoff(...) first)",
            )
        })?;
        let cutoff_date = cutoff_as_of
            .date_in(MarketTz::Utc)
            .map_err(|e| ml_invalid(format!("research cutoff out of range: {e}")))?;
        let cutoff_td = TradingDate::from(cutoff_date);
        if let Some(last_date) = dates.last()
            && *last_date > cutoff_td
        {
            return Err(LabError::Lookahead {
                detail: format!(
                    "ml.export_bundle: factor max date {} exceeds Lab research cutoff {}",
                    format_trading_day(*last_date),
                    format_ymd(cutoff_date),
                ),
            });
        }
        let cutoff_str = format_ymd(cutoff_date);

        let cap = self.budget_max_bytes().unwrap_or(4 << 30);
        let eff_threads = self.budget_max_threads();
        let resolved_mask = if req.mask_expr.is_some() || req.mask_factor.is_some() {
            resolve_strat_mask(
                self,
                first,
                req.mask_expr,
                req.mask_factor,
                cap,
                eff_threads,
            )?
        } else {
            None
        };

        let tn = n_dates
            .checked_mul(n_assets)
            .ok_or_else(|| LabError::ResourceLimit {
                detail: "ml.export_bundle: shape overflow".into(),
            })?;
        let mut active_raw = vec![true; tn];
        for (cell, active_slot) in active_raw.iter_mut().enumerate() {
            if let Some(ref m) = resolved_mask
                && !m.get(cell).copied().unwrap_or(false)
            {
                *active_slot = false;
                continue;
            }
            if req.factors.iter().any(|f| {
                matches!(
                    f.panel().missing.get(cell).and_then(Option::as_ref),
                    Some(MissingReason::NotInUniverse | MissingReason::NotTradable)
                )
            }) {
                *active_slot = false;
            }
        }

        let (labels_raw, effective_purge_gap): (Option<Vec<f64>>, usize) = match req.label_expr {
            Some(label_expr) => {
                let evaluated: EvaluatedResearchLabel = evaluate_research_label(
                    self,
                    req.factors,
                    Some(label_expr),
                    Some(&active_raw),
                    None,
                    cap,
                )?;
                let min_purge = evaluated.required_purge_sessions.saturating_add(1).max(1);
                let eff_purge = match req.purge_gap {
                    Some(0) => {
                        return Err(ml_invalid("ml.export_bundle: purge_gap must be >= 1"));
                    }
                    Some(user_p) if user_p < min_purge => {
                        return Err(LabError::Lookahead {
                            detail: format!(
                                "ml.export_bundle: explicit purge_gap={user_p} is smaller than required purge_gap={min_purge} (label_horizon={} + 1) for label {:?}",
                                evaluated.required_purge_sessions, evaluated.label_expr
                            ),
                        });
                    }
                    Some(user_p) => user_p,
                    None => min_purge,
                };
                let plane: Vec<f64> = evaluated
                    .evidence
                    .panel
                    .values
                    .iter()
                    .map(|v| v.filter(|x| x.is_finite()).unwrap_or(f64::NAN))
                    .collect();
                (Some(plane), eff_purge)
            }
            None => {
                let eff_purge = match req.purge_gap {
                    Some(0) => {
                        return Err(ml_invalid("ml.export_bundle: purge_gap must be >= 1"));
                    }
                    Some(user_p) => user_p,
                    None => 1,
                };
                (None, eff_purge)
            }
        };

        let raw_codes = resolve_symbols(self, instruments).unwrap_or_else(|_| {
            instruments
                .iter()
                .map(|id| id.as_u64().to_string())
                .collect()
        });
        let mut col_order: Vec<usize> = (0..n_assets).collect();
        col_order.sort_by(|&a, &b| raw_codes.get(a).cmp(&raw_codes.get(b)));
        let sorted_codes: Vec<String> = col_order
            .iter()
            .filter_map(|&c| raw_codes.get(c).cloned())
            .collect();
        let date_strs: Vec<String> = dates.iter().copied().map(format_trading_day).collect();

        let tnf = tn
            .checked_mul(n_features)
            .ok_or_else(|| LabError::ResourceLimit {
                detail: "ml.export_bundle: tensor shape overflow".into(),
            })?;
        let mut features_tensor = vec![f64::NAN; tnf];
        let mut mask_sorted = vec![false; tn];
        let mut labels_sorted = labels_raw.as_ref().map(|_| vec![f64::NAN; tn]);

        for t in 0..n_dates {
            let row_off = t * n_assets;
            for (new_a, &orig_a) in col_order.iter().enumerate() {
                let src_cell = row_off + orig_a;
                let dst_cell = row_off + new_a;
                let active = active_raw.get(src_cell).copied().unwrap_or(false);
                if let Some(m_slot) = mask_sorted.get_mut(dst_cell) {
                    *m_slot = active;
                }
                if let (Some(src_l), Some(dst_l)) = (&labels_raw, &mut labels_sorted)
                    && let Some(l_slot) = dst_l.get_mut(dst_cell)
                {
                    *l_slot = if active {
                        src_l.get(src_cell).copied().unwrap_or(f64::NAN)
                    } else {
                        f64::NAN
                    };
                }
                let feat_dst = dst_cell * n_features;
                for (f_idx, rec) in req.factors.iter().enumerate() {
                    let v = if active
                        && rec
                            .panel()
                            .missing
                            .get(src_cell)
                            .and_then(Option::as_ref)
                            .is_none()
                    {
                        rec.values()
                            .get(src_cell)
                            .copied()
                            .flatten()
                            .filter(|x| x.is_finite())
                            .unwrap_or(f64::NAN)
                    } else {
                        f64::NAN
                    };
                    if let Some(f_slot) = features_tensor.get_mut(feat_dst + f_idx) {
                        *f_slot = v;
                    }
                }
            }
        }

        let export_req = DesensitizedExportRequest {
            features: &features_tensor,
            labels: labels_sorted.as_deref(),
            mask: Some(&mask_sorted),
            dates: &date_strs,
            codes: &sorted_codes,
            feature_names: req.feature_names,
            cutoff: &cutoff_str,
            purge_gap: effective_purge_gap,
            transform: req.transform,
            seed: req.seed,
            bundle_dir: req.bundle_dir,
            key_path: req.key_path,
        };
        export_desensitized_bundle(&export_req)
    }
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
    fn cs_rank_gauss_uses_l2_van_der_waerden_symmetrically() {
        let mut slice = [1.0, 2.0, 3.0, 4.0, 5.0];
        transform_cs_slice(&mut slice, BundleTransform::CsRankGauss);
        assert!(slice[2].abs() < 1e-14);
        assert!((slice[0] + slice[4]).abs() < 1e-14);
        assert!((slice[1] + slice[3]).abs() < 1e-14);
        // Phi^{-1}(5/6) = 0.967421566101701 (exact Van der Waerden quantile).
        assert!((slice[4] - 0.967421566101701_f64).abs() < 1e-14);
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

    #[cfg(unix)]
    #[test]
    fn private_key_has_0o600_and_bundle_and_key_reject_symlinks_and_world_readable() {
        use std::os::unix::fs::{PermissionsExt, symlink};

        let tmp = tempfile::tempdir().unwrap();
        let bundle_dir = tmp.path().join("bundle");
        let key_path = tmp.path().join("secrets").join("private_key.json");

        let dates = vec!["2024-04-01".to_string(), "2024-04-02".to_string()];
        let codes = vec!["000001.SZ".to_string(), "600519.SH".to_string()];
        let feature_names = vec!["f0".to_string()];
        let features = vec![1.0, 2.0, 3.0, 4.0];
        let labels = vec![0.1, 0.2, 0.3, 0.4];

        let req = DesensitizedExportRequest {
            features: &features,
            labels: Some(&labels),
            mask: None,
            dates: &dates,
            codes: &codes,
            feature_names: &feature_names,
            cutoff: "2024-04-02",
            purge_gap: 1,
            transform: BundleTransform::CsRank,
            seed: 55,
            bundle_dir: &bundle_dir,
            key_path: &key_path,
        };
        let res = export_desensitized_bundle(&req).unwrap();

        // 1. private_key.json must be strictly owner-only 0o600.
        let key_mode = fs::metadata(&key_path).unwrap().permissions().mode() & 0o777;
        assert_eq!(key_mode, 0o600, "private_key.json must have mode 0o600");

        // 2. Hard-linked features.npy inside bundle_dir must be rejected fail-closed.
        let hardlink_alias = tmp.path().join("feat_hardlink.npy");
        fs::hard_link(bundle_dir.join("features.npy"), &hardlink_alias).unwrap();
        let err = verify_desensitized_bundle_dir(&bundle_dir, Some(&res.bundle_id)).unwrap_err();
        assert!(
            format!("{err:?}").contains("hard-link"),
            "expected hard-link rejection, got: {err:?}"
        );
        fs::remove_file(&hardlink_alias).unwrap();
        assert!(verify_desensitized_bundle_dir(&bundle_dir, Some(&res.bundle_id)).is_ok());

        // 3. Symlink bundle_dir must be rejected via O_NOFOLLOW directory chain.
        let bundle_link = tmp.path().join("bundle_symlink");
        symlink(&bundle_dir, &bundle_link).unwrap();
        assert!(
            verify_desensitized_bundle_dir(&bundle_link, Some(&res.bundle_id)).is_err(),
            "symlink bundle_dir must fail closed"
        );

        // 4. Symlink member inside bundle_dir (features.npy -> external target) must be rejected.
        let ext_feat = tmp.path().join("external_features.npy");
        fs::copy(bundle_dir.join("features.npy"), &ext_feat).unwrap();
        fs::remove_file(bundle_dir.join("features.npy")).unwrap();
        symlink(&ext_feat, bundle_dir.join("features.npy")).unwrap();
        let err = verify_desensitized_bundle_dir(&bundle_dir, Some(&res.bundle_id)).unwrap_err();
        assert!(
            format!("{err:?}").contains("symlink"),
            "expected symlink rejection for features.npy, got: {err:?}"
        );
        fs::remove_file(bundle_dir.join("features.npy")).unwrap();
        fs::copy(&ext_feat, bundle_dir.join("features.npy")).unwrap();

        // 5. Symlink manifest.json must be rejected.
        let ext_manifest = tmp.path().join("external_manifest.json");
        fs::copy(bundle_dir.join("manifest.json"), &ext_manifest).unwrap();
        fs::remove_file(bundle_dir.join("manifest.json")).unwrap();
        symlink(&ext_manifest, bundle_dir.join("manifest.json")).unwrap();
        assert!(
            verify_desensitized_bundle_dir(&bundle_dir, Some(&res.bundle_id)).is_err(),
            "symlink manifest.json must fail closed"
        );

        // 6. Symlink private_key.json must be rejected on import.
        let key_link = tmp.path().join("key_symlink.json");
        symlink(&key_path, &key_link).unwrap();
        assert!(
            import_desensitized_predictions(&[0.0; 4], 2, 2, &res.bundle_id, &key_link).is_err(),
            "symlink key_path must fail closed"
        );

        // 7. World-readable (0o644) private_key.json must be rejected by CredentialReadPolicy.
        fs::set_permissions(&key_path, fs::Permissions::from_mode(0o644)).unwrap();
        assert!(
            import_desensitized_predictions(&[0.0; 4], 2, 2, &res.bundle_id, &key_path).is_err(),
            "0o644 private_key.json must fail closed"
        );
        fs::set_permissions(&key_path, fs::Permissions::from_mode(0o600)).unwrap();
        assert!(
            import_desensitized_predictions(&[0.0; 4], 2, 2, &res.bundle_id, &key_path).is_ok()
        );
    }
}
