//! Content-addressed research factor disk cache (`.afac` binary container).
//!
//! Stores lossless `FactorValueRecord` panels using dense presence packing,
//! byte-shuffled IEEE-754 `f64` planes, LZ4 block compression, and SHA-256
//! integrity verification over `(header_json || compressed_payload)`.
//!
//! Cache invalidation is strictly content-bound:
//! - Raw factor keys bind canonical AST expression, direction, market, frequency,
//!   window, cutoff, calendar lineage, price basis, PIT participation mask,
//!   instrument axis, security code-history snapshot, and full-file SHA-256
//!   digests of every physical source file backing the referenced fields.
//! - Post-processed factor keys bind `(raw_factor.deterministic_fingerprint,
//!   postprocess_config, mv_identity_digest, pit_shenwan_source_digest,
//!   research_cutoff)` per Carbon Round-2 guardrail N2.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use crate::Sha256Hasher as Sha256;
use serde::{Deserialize, Serialize};

use alfars_contracts::market::missing::MissingReason;
use alfars_core::time::{
    Date, DateRange, Frequency, ResearchCtx, ResearchCutoff, Timestamp, TradingDate,
};
use alfars_data::FieldName;
use alfars_data::storage::sources::tushare::hive::checked_partition_file;
use alfars_data::storage::sources::tushare::source::TushareProduct;
use alfars_persistence::atomic::{AtomicWriteOptions, write_bytes_atomic};
use alfars_persistence::compress::{CompressionLevel, compress_block, decompress_block_exact};

use crate::dataspec::factor_record::{FactorDataRefs, FactorValueRecord, date_to_ymd_i64};
use crate::error::LabError;
use crate::session::AlfarsLab;
pub use crate::session::{IndustrySpec, SessionSourceDigestCache};

const AFAC_MAGIC: &[u8; 4] = b"AFAC";
const AFAC_VERSION: u32 = 1;
const AFAC_HEADER_BYTES: usize = 80;
const CACHE_SCHEMA: &str = "alfars-factor-cache.v1";
const RAW_KEY_SCHEMA: &str = "alfars-raw-factor-cache.v1";
const POSTPROCESS_KEY_SCHEMA: &str = "alfars-postprocess-cache.v1";

/// Columns supplied by TuShare `daily_basic` (kept aligned with `src/data/tushare/source.rs`).
const TUSHARE_DAILY_BASIC_COLUMNS: [&str; 15] = [
    "turnover_rate",
    "turnover_rate_f",
    "volume_ratio",
    "pe",
    "pe_ttm",
    "pb",
    "ps",
    "ps_ttm",
    "dv_ratio",
    "dv_ttm",
    "total_share",
    "float_share",
    "free_share",
    "total_mv",
    "circ_mv",
];

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WinsorizeSpec {
    /// Scaled MAD: clamp to `[median - k * 1.4826 * MAD, median + k * 1.4826 * MAD]`.
    Mad(f64),
    /// Standard deviation: clamp to `[mean - k * std, mean + k * std]`.
    Sigma(f64),
    /// Cross-sectional empirical quantile clipping `[q_lo, q_hi]`.
    Quantile(f64, f64),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SizeSpec {
    CircMv,
    TotalMv,
    CircMvNl,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegressWeightSpec {
    Ols,
    SqrtMv,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MissingIndustryPolicy {
    Drop,
    OtherBucket,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StandardizeSpec {
    ZScore,
    Rank,
    RankGauss,
}

#[derive(Debug, Clone)]
pub struct PostprocessConfig {
    pub winsorize: Option<WinsorizeSpec>,
    pub industry: Option<IndustrySpec>,
    pub size: Option<SizeSpec>,
    pub weights: RegressWeightSpec,
    pub missing_industry: MissingIndustryPolicy,
    pub standardize: Option<StandardizeSpec>,
}

impl Default for PostprocessConfig {
    fn default() -> Self {
        Self {
            winsorize: Some(WinsorizeSpec::Mad(5.0)),
            industry: Some(IndustrySpec::SwL1),
            size: Some(SizeSpec::CircMv),
            weights: RegressWeightSpec::Ols,
            missing_industry: MissingIndustryPolicy::Drop,
            standardize: Some(StandardizeSpec::ZScore),
        }
    }
}

impl PostprocessConfig {
    pub fn validate(&self) -> Result<(), LabError> {
        if let Some(w) = self.winsorize {
            match w {
                WinsorizeSpec::Mad(k) | WinsorizeSpec::Sigma(k) => {
                    if !k.is_finite() || k <= 0.0 {
                        return Err(LabError::Internal(format!(
                            "winsorize threshold must be finite positive (got {k})"
                        )));
                    }
                }
                WinsorizeSpec::Quantile(lo, hi) => {
                    if !lo.is_finite()
                        || !hi.is_finite()
                        || !(0.0..=1.0).contains(&lo)
                        || !(0.0..=1.0).contains(&hi)
                        || lo >= hi
                    {
                        return Err(LabError::Internal(format!(
                            "winsorize quantile bounds must satisfy 0 <= lo < hi <= 1 (got {lo}, {hi})"
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    pub fn canonical_label(&self) -> String {
        let w = match self.winsorize {
            None => "none".to_string(),
            Some(WinsorizeSpec::Mad(k)) => format!("mad({k:.3})"),
            Some(WinsorizeSpec::Sigma(k)) => format!("sigma({k:.3})"),
            Some(WinsorizeSpec::Quantile(lo, hi)) => format!("quantile({lo:.4},{hi:.4})"),
        };
        let ind = match self.industry {
            None => "none",
            Some(IndustrySpec::SwL1) => "sw_l1",
            Some(IndustrySpec::SwL2) => "sw_l2",
        };
        let sz = match self.size {
            None => "none",
            Some(SizeSpec::CircMv) => "log_circ_mv",
            Some(SizeSpec::TotalMv) => "log_total_mv",
            Some(SizeSpec::CircMvNl) => "log_circ_mv_nl",
        };
        let wt = match self.weights {
            RegressWeightSpec::Ols => "ols",
            RegressWeightSpec::SqrtMv => "sqrt_mv",
        };
        let miss = match self.missing_industry {
            MissingIndustryPolicy::Drop => "drop",
            MissingIndustryPolicy::OtherBucket => "other",
        };
        let std_s = match self.standardize {
            None => "none",
            Some(StandardizeSpec::ZScore) => "zscore",
            Some(StandardizeSpec::Rank) => "rank",
            Some(StandardizeSpec::RankGauss) => "rank_gauss",
        };
        format!("postprocess(w={w},ind={ind},size={sz},wt={wt},miss={miss},std={std_s})")
    }

    pub(crate) fn mv_field(&self) -> Option<&'static str> {
        match self.size {
            Some(SizeSpec::CircMv | SizeSpec::CircMvNl) => Some("circ_mv"),
            Some(SizeSpec::TotalMv) => Some("total_mv"),
            None => match self.weights {
                RegressWeightSpec::SqrtMv => Some("circ_mv"),
                RegressWeightSpec::Ols => None,
            },
        }
    }

    pub(crate) fn size_term_count(&self) -> usize {
        match self.size {
            None => 0,
            Some(SizeSpec::CircMv | SizeSpec::TotalMv) => 1,
            Some(SizeSpec::CircMvNl) => 2,
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct FactorCacheEnvelope {
    cache_schema: String,
    cache_key: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    extra_provenance: Option<serde_json::Value>,
    record_meta: FactorValueRecord,
}

fn hex_digest(bytes: impl AsRef<[u8]>) -> String {
    bytes.as_ref().iter().map(|b| format!("{b:02x}")).collect()
}

fn hash_json<T: Serialize>(value: &T) -> Result<String, LabError> {
    let bytes = serde_json::to_vec(value)
        .map_err(|e| LabError::Internal(format!("factor cache key encode failed: {e}")))?;
    Ok(hex_digest(Sha256::digest(bytes)))
}

fn missing_to_code(missing: &Option<MissingReason>) -> u8 {
    match missing {
        None => 0,
        Some(MissingReason::Missing) => 1,
        Some(MissingReason::NotTradable) => 2,
        Some(MissingReason::Zero) => 3,
        Some(MissingReason::NotInUniverse) => 4,
    }
}

fn code_to_missing(code: u8) -> Result<Option<MissingReason>, LabError> {
    match code {
        0 => Ok(None),
        1 => Ok(Some(MissingReason::Missing)),
        2 => Ok(Some(MissingReason::NotTradable)),
        3 => Ok(Some(MissingReason::Zero)),
        4 => Ok(Some(MissingReason::NotInUniverse)),
        other => Err(LabError::Internal(format!(
            "factor cache invalid missing-reason code {other}"
        ))),
    }
}

fn encode_cell_payload(
    values: &[Option<f64>],
    missing: &[Option<MissingReason>],
) -> Result<(usize, Vec<u8>), LabError> {
    if values.len() != missing.len() {
        return Err(LabError::Internal(
            "factor cache encode: values/missing length mismatch".into(),
        ));
    }
    let cells = values.len();
    let present_count = values.iter().filter(|v| v.is_some()).count();
    let raw_len = cells
        .checked_add(
            present_count
                .checked_mul(8)
                .ok_or_else(|| LabError::Internal("factor cache payload size overflow".into()))?,
        )
        .ok_or_else(|| LabError::Internal("factor cache payload size overflow".into()))?;
    if i32::try_from(raw_len).is_err() {
        return Err(LabError::Internal(format!(
            "factor cache uncompressed payload {raw_len} exceeds LZ4 block limit"
        )));
    }
    let mut raw = vec![0u8; raw_len];
    let mut present_idx = 0usize;
    let planes_offset = cells;
    for i in 0..cells {
        let miss_code = missing_to_code(&missing[i]);
        if let Some(v) = values[i] {
            raw[i] = 1u8 | (miss_code << 1);
            let bits = v.to_bits().to_le_bytes();
            for (b, &byte) in bits.iter().enumerate() {
                raw[planes_offset + b * present_count + present_idx] = byte;
            }
            present_idx += 1;
        } else {
            raw[i] = miss_code << 1;
        }
    }
    debug_assert_eq!(present_idx, present_count);
    Ok((present_count, raw))
}

type DecodedCellPlanes = (Vec<Option<f64>>, Vec<Option<MissingReason>>);
type FileHashChunk = Vec<(usize, [u8; 32])>;

fn decode_cell_payload(
    raw: &[u8],
    cells: usize,
    present_count: usize,
) -> Result<DecodedCellPlanes, LabError> {
    let expected_len = cells
        .checked_add(
            present_count
                .checked_mul(8)
                .ok_or_else(|| LabError::Internal("factor cache decode size overflow".into()))?,
        )
        .ok_or_else(|| LabError::Internal("factor cache decode size overflow".into()))?;
    if raw.len() != expected_len {
        return Err(LabError::Internal(format!(
            "factor cache decompressed length {} != expected {expected_len}",
            raw.len()
        )));
    }
    let tags = &raw[..cells];
    let planes = &raw[cells..];
    let mut values = Vec::with_capacity(cells);
    let mut missing = Vec::with_capacity(cells);
    let mut present_idx = 0usize;
    for &tag in tags {
        if tag & 0xF0 != 0 {
            return Err(LabError::Internal(format!(
                "factor cache invalid cell tag byte {tag:#04x}"
            )));
        }
        let has_val = (tag & 0x01) != 0;
        let miss = code_to_missing((tag >> 1) & 0x07)?;
        if has_val {
            if present_idx >= present_count {
                return Err(LabError::Internal(
                    "factor cache tag stream exceeds declared present_count".into(),
                ));
            }
            let mut bits = [0u8; 8];
            for (b, slot) in bits.iter_mut().enumerate() {
                *slot = planes[b * present_count + present_idx];
            }
            values.push(Some(f64::from_bits(u64::from_le_bytes(bits))));
            present_idx += 1;
        } else {
            values.push(None);
        }
        missing.push(miss);
    }
    if present_idx != present_count {
        return Err(LabError::Internal(format!(
            "factor cache decoded {present_idx} present cells != declared {present_count}"
        )));
    }
    Ok((values, missing))
}

fn atomic_write_bytes(path: &Path, bytes: &[u8]) -> Result<(), LabError> {
    let options = AtomicWriteOptions {
        create_parents: true,
        unix_mode: Some(0o600),
        sync_parent: true,
    };
    write_bytes_atomic(path, bytes, &options)
        .map_err(|e| LabError::Internal(format!("factor cache atomic write failed: {e}")))
}

pub fn cache_file_path(cache_dir: &Path, prefix: &str, cache_key: &str) -> PathBuf {
    cache_dir.join(format!("{prefix}_{cache_key}.afac"))
}

/// Atomically serialize and persist a `FactorValueRecord` into `path` (`.afac` v1).
pub fn write_cached_factor(
    path: &Path,
    cache_key: &str,
    record: &FactorValueRecord,
    extra_provenance: Option<serde_json::Value>,
) -> Result<(), LabError> {
    let panel = record.panel();
    let cells = panel.values.len();
    let (present_count, raw_payload) = encode_cell_payload(&panel.values, &panel.missing)?;
    let compressed = compress_block(&raw_payload, CompressionLevel::Fast)
        .map_err(|e| LabError::Internal(format!("factor cache LZ4 compress failed: {e}")))?;
    let envelope = FactorCacheEnvelope {
        cache_schema: CACHE_SCHEMA.to_string(),
        cache_key: cache_key.to_string(),
        extra_provenance,
        record_meta: record.clone_metadata_without_cells(),
    };
    let header_json = serde_json::to_vec(&envelope)
        .map_err(|e| LabError::Internal(format!("factor cache header encode failed: {e}")))?;
    if i32::try_from(header_json.len()).is_err() {
        return Err(LabError::Internal(format!(
            "factor cache header JSON {} exceeds LZ4 block limit",
            header_json.len()
        )));
    }
    let header_compressed = compress_block(&header_json, CompressionLevel::Fast)
        .map_err(|e| LabError::Internal(format!("factor cache header LZ4 compress failed: {e}")))?;

    let mut hasher = Sha256::new();
    hasher.update(&header_compressed);
    hasher.update(&compressed);
    let digest: [u8; 32] = hasher.finalize();

    let total_len = AFAC_HEADER_BYTES
        .checked_add(header_compressed.len())
        .and_then(|n| n.checked_add(compressed.len()))
        .ok_or_else(|| LabError::Internal("factor cache file size overflow".into()))?;
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(AFAC_MAGIC);
    out.extend_from_slice(&AFAC_VERSION.to_le_bytes());
    out.extend_from_slice(&(header_json.len() as u64).to_le_bytes());
    out.extend_from_slice(&(header_compressed.len() as u64).to_le_bytes());
    out.extend_from_slice(&(cells as u64).to_le_bytes());
    out.extend_from_slice(&(present_count as u64).to_le_bytes());
    out.extend_from_slice(&(compressed.len() as u64).to_le_bytes());
    out.extend_from_slice(&digest);
    out.extend_from_slice(&header_compressed);
    out.extend_from_slice(&compressed);
    atomic_write_bytes(path, &out)
}

fn read_u64_le(bytes: &[u8], off: usize) -> u64 {
    let mut b = [0u8; 8];
    b.copy_from_slice(&bytes[off..off + 8]);
    u64::from_le_bytes(b)
}

/// Read, budget-check, tamper-verify, and decode a cached `.afac` file.
/// Fails closed on insufficient `max_bytes`, truncation, checksum mismatch,
/// cache-key spoofing, or structural record corruption.
pub fn read_cached_factor(
    path: &Path,
    expected_key: &str,
    max_bytes: u64,
    live_bytes: u64,
) -> Result<FactorValueRecord, LabError> {
    let mut file = fs::File::open(path)
        .map_err(|e| LabError::Internal(format!("factor cache open failed: {e}")))?;
    let file_len = file
        .metadata()
        .map_err(|e| LabError::Internal(format!("factor cache stat failed: {e}")))?
        .len();
    if file_len < AFAC_HEADER_BYTES as u64 {
        return Err(LabError::Internal(format!(
            "factor cache truncated header ({file_len} bytes): {}",
            path.display()
        )));
    }
    let mut hdr = [0u8; AFAC_HEADER_BYTES];
    file.read_exact(&mut hdr)
        .map_err(|e| LabError::Internal(format!("factor cache header read failed: {e}")))?;
    if &hdr[0..4] != AFAC_MAGIC {
        return Err(LabError::Internal(format!(
            "factor cache invalid magic: {}",
            path.display()
        )));
    }
    let version = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
    if version != AFAC_VERSION {
        return Err(LabError::Internal(format!(
            "factor cache unsupported format version {version} (expected {AFAC_VERSION})"
        )));
    }
    let header_uncompressed_len = read_u64_le(&hdr, 8);
    let header_compressed_len = read_u64_le(&hdr, 16);
    let cells = read_u64_le(&hdr, 24);
    let present_count = read_u64_le(&hdr, 32);
    let compressed_len = read_u64_le(&hdr, 40);
    let stored_digest = &hdr[48..80];

    let expected_file_len = (AFAC_HEADER_BYTES as u64)
        .checked_add(header_compressed_len)
        .and_then(|n| n.checked_add(compressed_len))
        .ok_or_else(|| LabError::Internal("factor cache header length overflow".into()))?;
    if expected_file_len != file_len {
        return Err(LabError::Internal(format!(
            "factor cache length mismatch: header declares {expected_file_len} bytes, file has {file_len}"
        )));
    }
    if present_count > cells {
        return Err(LabError::Internal(format!(
            "factor cache corrupt counts: present_count {present_count} > cells {cells}"
        )));
    }
    if i32::try_from(header_uncompressed_len).is_err() {
        return Err(LabError::Internal(format!(
            "factor cache uncompressed header {header_uncompressed_len} exceeds LZ4 block limit"
        )));
    }
    let raw_len = cells
        .checked_add(
            present_count
                .checked_mul(8)
                .ok_or_else(|| LabError::ResourceLimit {
                    detail: "factor cache uncompressed length overflow".into(),
                })?,
        )
        .ok_or_else(|| LabError::ResourceLimit {
            detail: "factor cache uncompressed length overflow".into(),
        })?;
    if i32::try_from(raw_len).is_err() {
        return Err(LabError::Internal(format!(
            "factor cache uncompressed payload {raw_len} exceeds LZ4 block limit"
        )));
    }
    let output_panel_bytes = cells
        .checked_mul(
            (std::mem::size_of::<Option<f64>>() + std::mem::size_of::<Option<MissingReason>>())
                as u64,
        )
        .ok_or_else(|| LabError::ResourceLimit {
            detail: "factor cache panel memory overflow".into(),
        })?;
    // Pre-allocation budget gate covering compressed buffers + LZ4 outputs + decoded FactorValueRecord.
    let required_bytes = header_compressed_len
        .saturating_add(header_uncompressed_len)
        .saturating_add(compressed_len)
        .saturating_add(raw_len)
        .saturating_add(output_panel_bytes);
    if live_bytes.saturating_add(required_bytes) > max_bytes {
        return Err(LabError::ResourceLimit {
            detail: format!(
                "factor cache load requires {} bytes (live {live_bytes} + decode {required_bytes}) > max_bytes ({max_bytes})",
                live_bytes.saturating_add(required_bytes)
            ),
        });
    }

    let header_comp_usize = usize::try_from(header_compressed_len).map_err(|_| {
        LabError::Internal("factor cache header_compressed_len exceeds usize".into())
    })?;
    let compressed_len_usize = usize::try_from(compressed_len)
        .map_err(|_| LabError::Internal("factor cache compressed_len exceeds usize".into()))?;
    let cells_usize = usize::try_from(cells)
        .map_err(|_| LabError::Internal("factor cache cells exceeds usize".into()))?;
    let present_usize = usize::try_from(present_count)
        .map_err(|_| LabError::Internal("factor cache present_count exceeds usize".into()))?;

    let mut header_compressed = vec![0u8; header_comp_usize];
    file.read_exact(&mut header_compressed)
        .map_err(|e| LabError::Internal(format!("factor cache header body read failed: {e}")))?;
    let mut compressed = vec![0u8; compressed_len_usize];
    file.read_exact(&mut compressed)
        .map_err(|e| LabError::Internal(format!("factor cache payload read failed: {e}")))?;

    let mut hasher = Sha256::new();
    hasher.update(&header_compressed);
    hasher.update(&compressed);
    let actual_digest: [u8; 32] = hasher.finalize();
    if actual_digest.as_slice() != stored_digest {
        return Err(LabError::Internal(format!(
            "factor cache SHA-256 integrity mismatch (corrupt or tampered file): {}",
            path.display()
        )));
    }

    let header_uncompressed_usize = usize::try_from(header_uncompressed_len).map_err(|_| {
        LabError::Internal("factor cache header_uncompressed_len exceeds usize".into())
    })?;
    let raw_len_usize = usize::try_from(raw_len)
        .map_err(|_| LabError::Internal("factor cache raw_len exceeds usize".into()))?;
    let max_decompress_bytes =
        usize::try_from(max_bytes.saturating_sub(live_bytes)).unwrap_or(usize::MAX);

    let header_json = decompress_block_exact(
        &header_compressed,
        header_uncompressed_usize,
        max_decompress_bytes,
    )
    .map_err(|e| LabError::Internal(format!("factor cache header LZ4 decompress failed: {e}")))?;
    drop(header_compressed);
    let envelope: FactorCacheEnvelope = serde_json::from_slice(&header_json)
        .map_err(|e| LabError::Internal(format!("factor cache envelope decode failed: {e}")))?;
    drop(header_json);
    if envelope.cache_schema != CACHE_SCHEMA {
        return Err(LabError::Internal(format!(
            "factor cache schema mismatch: got {:?}, expected {CACHE_SCHEMA:?}",
            envelope.cache_schema
        )));
    }
    if envelope.cache_key != expected_key {
        return Err(LabError::Internal(format!(
            "factor cache key mismatch (file key {:?} != expected {expected_key:?})",
            envelope.cache_key
        )));
    }

    let raw_payload = decompress_block_exact(&compressed, raw_len_usize, max_decompress_bytes)
        .map_err(|e| LabError::Internal(format!("factor cache LZ4 decompress failed: {e}")))?;
    drop(compressed);
    let (values, missing) = decode_cell_payload(&raw_payload, cells_usize, present_usize)?;
    drop(raw_payload);

    envelope
        .record_meta
        .attach_cached_cells(values, missing)
        .map_err(|e| LabError::Internal(format!("factor cache record invalid: {e:?}")))
}

// ---------------------------------------------------------------------------
// Content-addressed source file digests (full-file SHA-256 with stat-guarded
// in-session memoization).
// ---------------------------------------------------------------------------

fn file_stat_token(meta: &fs::Metadata) -> String {
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or((0u64, 0u32), |d| (d.as_secs(), d.subsec_nanos()));
    #[cfg(unix)]
    let unix_extra = {
        use std::os::unix::fs::MetadataExt;
        format!(":{}:{}:{}", meta.ino(), meta.ctime(), meta.ctime_nsec())
    };
    #[cfg(not(unix))]
    let unix_extra = String::new();
    format!("{}:{}:{}{unix_extra}", meta.len(), mtime.0, mtime.1)
}

fn sha256_file(path: &Path) -> Result<[u8; 32], LabError> {
    let mut f = fs::File::open(path).map_err(|e| {
        LabError::Internal(format!(
            "factor cache source hash open {} failed: {e}",
            path.display()
        ))
    })?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65_536];
    loop {
        let n = f.read(&mut buf).map_err(|e| {
            LabError::Internal(format!(
                "factor cache source hash read {} failed: {e}",
                path.display()
            ))
        })?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize())
}

fn hash_file_list_content(
    lab: &mut AlfarsLab,
    slot: String,
    labeled_paths: &[(String, PathBuf)],
    max_threads: Option<usize>,
) -> Result<String, LabError> {
    let mut stat_hasher = Sha256::new();
    stat_hasher.update(b"stat-sig.v1\0");
    let mut present_indices: Vec<usize> = Vec::with_capacity(labeled_paths.len());
    for (idx, (label, path)) in labeled_paths.iter().enumerate() {
        stat_hasher.update(label.as_bytes());
        stat_hasher.update(b"\0");
        match fs::metadata(path) {
            Ok(meta) if meta.is_file() => {
                stat_hasher.update(b"F:");
                stat_hasher.update(file_stat_token(&meta).as_bytes());
                stat_hasher.update(b"\0");
                present_indices.push(idx);
            }
            _ => {
                stat_hasher.update(b"M\0");
            }
        }
    }
    let stat_sig = hex_digest(stat_hasher.finalize());
    if let Some(cached) = lab.source_digest_cache().get(&slot, &stat_sig) {
        return Ok(cached.to_string());
    }

    let n_workers = max_threads
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(usize::from)
                .unwrap_or(1)
        })
        .clamp(1, present_indices.len().max(1));

    let mut per_file_digests: Vec<Option<[u8; 32]>> = vec![None; labeled_paths.len()];
    if n_workers <= 1 || present_indices.len() < 16 {
        for &idx in &present_indices {
            per_file_digests[idx] = Some(sha256_file(&labeled_paths[idx].1)?);
        }
    } else {
        let chunk_size = present_indices.len().div_ceil(n_workers).max(1);
        let results: Result<Vec<FileHashChunk>, LabError> = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for chunk in present_indices.chunks(chunk_size) {
                handles.push(scope.spawn(move || -> Result<FileHashChunk, LabError> {
                    let mut local = Vec::with_capacity(chunk.len());
                    for &idx in chunk {
                        local.push((idx, sha256_file(&labeled_paths[idx].1)?));
                    }
                    Ok(local)
                }));
            }
            let mut out = Vec::with_capacity(handles.len());
            for h in handles {
                let part = h
                    .join()
                    .map_err(|_| LabError::Internal("source hash worker panicked".into()))??;
                out.push(part);
            }
            Ok(out)
        });
        for part in results? {
            for (idx, d) in part {
                per_file_digests[idx] = Some(d);
            }
        }
    }

    let mut content_hasher = Sha256::new();
    content_hasher.update(b"content-sig.v1\0");
    for (idx, (label, _)) in labeled_paths.iter().enumerate() {
        content_hasher.update(label.as_bytes());
        content_hasher.update(b"\0");
        if let Some(d) = per_file_digests[idx] {
            content_hasher.update(b"F:");
            content_hasher.update(d);
        } else {
            content_hasher.update(b"M");
        }
    }
    let content_digest = hex_digest(content_hasher.finalize());
    lab.source_digest_cache_mut()
        .insert(slot, stat_sig, content_digest.clone());
    Ok(content_digest)
}

fn format_trading_date_ymd(td: TradingDate) -> Result<String, LabError> {
    let date = Date::try_from(td)
        .map_err(|e| LabError::Internal(format!("factor cache invalid trading date: {e}")))?;
    let naive = chrono::NaiveDate::try_from(date)
        .map_err(|e| LabError::Internal(format!("factor cache invalid date: {e}")))?;
    Ok(naive.format("%Y%m%d").to_string())
}

fn collect_sorted_files(root: &Path) -> Result<Vec<(String, PathBuf)>, LabError> {
    if let Ok(meta) = fs::symlink_metadata(root)
        && meta.file_type().is_symlink()
    {
        return Err(LabError::Internal(format!(
            "factor cache refuses symlink root: {}",
            root.display()
        )));
    }
    if root.is_file() {
        let name = root
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("file")
            .to_string();
        return Ok(vec![(name, root.to_path_buf())]);
    }
    if !root.is_dir() {
        return Ok(Vec::new());
    }
    let mut stack = vec![root.to_path_buf()];
    let mut files = Vec::new();
    while let Some(dir) = stack.pop() {
        let rd = fs::read_dir(&dir).map_err(|e| {
            LabError::Internal(format!(
                "factor cache read_dir {} failed: {e}",
                dir.display()
            ))
        })?;
        for entry in rd {
            let entry = entry.map_err(|e| {
                LabError::Internal(format!(
                    "factor cache dir entry {} failed: {e}",
                    dir.display()
                ))
            })?;
            let p = entry.path();
            let ft = entry.file_type().map_err(|e| {
                LabError::Internal(format!(
                    "factor cache file_type {} failed: {e}",
                    p.display()
                ))
            })?;
            if ft.is_symlink() {
                return Err(LabError::Internal(format!(
                    "factor cache refuses symlink in source tree: {}",
                    p.display()
                )));
            }
            if ft.is_dir() {
                stack.push(p);
            } else if ft.is_file() {
                let rel = p
                    .strip_prefix(root)
                    .unwrap_or(&p)
                    .to_string_lossy()
                    .into_owned();
                files.push((rel, p));
            }
        }
    }
    files.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(files)
}

fn tushare_table_digest(
    lab: &mut AlfarsLab,
    tushare_root: &str,
    table: &str,
    ymds: &[String],
    max_threads: Option<usize>,
) -> Result<String, LabError> {
    let hive = Path::new(tushare_root).join("hive");
    let mut labeled_paths = Vec::new();
    if ymds.is_empty() {
        let p = hive.join(table).join(format!("{table}.parquet"));
        labeled_paths.push((format!("{table}/{table}.parquet"), p));
    } else {
        labeled_paths.reserve(ymds.len());
        for ymd in ymds {
            let p = checked_partition_file(&hive, table, "trade_date", ymd)
                .map_err(|e| LabError::Internal(format!("factor cache partition path: {e}")))?;
            labeled_paths.push((format!("{table}/{ymd}"), p));
        }
    }
    let range_tag = if ymds.is_empty() {
        "full".to_string()
    } else {
        format!(
            "{}..{}#{}",
            ymds.first().map(String::as_str).unwrap_or(""),
            ymds.last().map(String::as_str).unwrap_or(""),
            ymds.len()
        )
    };
    let slot = format!("tushare:{tushare_root}:{table}:{range_tag}");
    hash_file_list_content(lab, slot, &labeled_paths, max_threads)
}

#[allow(
    clippy::too_many_arguments,
    reason = "content-addressed source digest mirrors cache key inputs"
)]
fn dataset_source_digest(
    lab: &mut AlfarsLab,
    dataset_name: &str,
    physical_fields: &[String],
    ymds: &[String],
    cutoff_micros: u64,
    max_threads: Option<usize>,
    daily_basic_only: bool,
) -> Result<Option<(String, Option<String>)>, LabError> {
    let tushare_hooks = lab.tushare_hooks();
    let (
        tushare_info,
        generic_root,
        code_history_digest,
        code_change_catalog_sha,
        source_meta_digest,
    ) = {
        let Some(data_env) = lab.data_env() else {
            return Ok(None);
        };
        if data_env.has_onboarding_inputs() {
            return Ok(None);
        }
        let Some(source_name) = data_env.env.dataset_sources.get(dataset_name).cloned() else {
            return Ok(None);
        };
        let tushare = data_env.env.tushare_roots.get(&source_name).map(|root| {
            let prod = data_env
                .env
                .tushare_products
                .get(&source_name)
                .copied()
                .unwrap_or(TushareProduct::Stock);
            (root.clone(), prod)
        });
        let generic = data_env.env.source_roots.get(&source_name).cloned();
        let (ccc_sha, ch_digest) = if let Some(hooks) = tushare_hooks.as_ref() {
            hooks.tushare_code_history_tag(
                data_env,
                &source_name,
                Timestamp::from_micros(cutoff_micros),
            )?
        } else {
            (None, None)
        };
        let schema_map_entries: Vec<(String, String, String, String, String)> = data_env
            .env
            .source_schema_maps
            .get(&source_name)
            .map(|m| {
                let mut pairs: Vec<(String, String, String, String, String)> = m
                    .entries
                    .iter()
                    .map(|e| {
                        (
                            e.source_column.clone(),
                            e.field.as_str().to_string(),
                            format!("{:?}", e.dtype),
                            format!("{:?}", e.unit_from),
                            format!("{:?}", e.tz_from),
                        )
                    })
                    .collect();
                pairs.sort();
                pairs
            })
            .unwrap_or_default();
        let derive = data_env
            .env
            .source_derive
            .get(&source_name)
            .cloned()
            .unwrap_or_default();
        let layout = data_env
            .env
            .source_layouts
            .get(&source_name)
            .cloned()
            .flatten();
        let part_keys = data_env
            .env
            .partition_keys
            .get(dataset_name)
            .cloned()
            .unwrap_or_default();
        let source_meta = hash_json(&(&schema_map_entries, &derive, &layout, &part_keys))?;
        (tushare, generic, ch_digest, ccc_sha, source_meta)
    };

    if let Some((root, product)) = tushare_info {
        let hooks = tushare_hooks.as_ref().ok_or_else(|| {
            LabError::Internal(
                "Tushare source digest requires Tushare legacy hooks (bind via AlfarsLab.from_config)"
                    .into(),
            )
        })?;
        let basic_table: Option<&str> = match product {
            TushareProduct::Stock => Some("stock_basic"),
            TushareProduct::Fund => Some("fund_basic"),
            TushareProduct::Cb => {
                let has_cb_basic_file = std::path::Path::new(&root)
                    .join("hive")
                    .join("cb_basic.parquet")
                    .exists();
                let has_cb_basic_state = hooks
                    .tushare_observation_snapshot(&root, &["cb_basic"])
                    .is_ok();
                if has_cb_basic_file && has_cb_basic_state {
                    Some("cb_basic")
                } else {
                    None
                }
            }
            TushareProduct::Index
            | TushareProduct::Futures
            | TushareProduct::Option
            | TushareProduct::Macro => None,
            TushareProduct::Calendar => return Ok(None),
        };
        let daily_table = product.daily_table();
        let has_adj = product.has_adj_table();
        let adj_table = product.adj_table();
        let needs_daily_basic = product == TushareProduct::Stock
            && physical_fields
                .iter()
                .any(|f| TUSHARE_DAILY_BASIC_COLUMNS.contains(&f.as_str()));

        let mut prereqs: Vec<&str> = Vec::with_capacity(5);
        if let Some(bt) = basic_table {
            prereqs.push(bt);
        }
        prereqs.push("trade_cal");
        prereqs.push(daily_table);
        if has_adj {
            prereqs.push(adj_table);
        }
        if needs_daily_basic {
            prereqs.push("daily_basic");
        }
        // F3.1: Match TushareHiveSource's pending_run & before/after observation_snapshot
        // fence so cache lookups never bypass durable writer locks or hash torn updates.
        let obs_before = hooks.tushare_observation_snapshot(&root, &prereqs)?;

        let mut table_digests: BTreeMap<String, String> = BTreeMap::new();
        if let Some(bt) = basic_table {
            table_digests.insert(
                bt.to_string(),
                tushare_table_digest(lab, &root, bt, &[], max_threads)?,
            );
        }
        table_digests.insert(
            "trade_cal".to_string(),
            tushare_table_digest(lab, &root, "trade_cal", &[], max_threads)?,
        );
        // N1.3: Raw postprocess MV reads only `daily_basic` (+ stock_basic/trade_cal);
        // skip hashing `daily` + `adj_factor` files when `daily_basic_only` is true.
        if !(daily_basic_only && needs_daily_basic) {
            table_digests.insert(
                daily_table.to_string(),
                tushare_table_digest(lab, &root, daily_table, ymds, max_threads)?,
            );
            if has_adj {
                table_digests.insert(
                    adj_table.to_string(),
                    tushare_table_digest(lab, &root, adj_table, ymds, max_threads)?,
                );
            }
        }
        if needs_daily_basic {
            table_digests.insert(
                "daily_basic".to_string(),
                tushare_table_digest(lab, &root, "daily_basic", ymds, max_threads)?,
            );
        }

        let obs_after = hooks.tushare_observation_snapshot(&root, &prereqs)?;
        if obs_after != obs_before {
            return Err(LabError::Internal(
                "Tushare fetch state changed while computing factor cache source digest".into(),
            ));
        }

        let digest = hash_json(&(
            "tushare.v2",
            &root,
            format!("{product:?}"),
            &code_change_catalog_sha,
            &source_meta_digest,
            &obs_before,
            &table_digests,
        ))?;
        return Ok(Some((digest, code_history_digest)));
    }

    if let Some(root) = generic_root {
        let files = collect_sorted_files(Path::new(&root))?;
        let slot = format!("generic:{root}");
        let files_digest = hash_file_list_content(lab, slot, &files, max_threads)?;
        let digest = hash_json(&(
            "generic.v2",
            &root,
            &code_change_catalog_sha,
            &source_meta_digest,
            &files_digest,
        ))?;
        return Ok(Some((digest, code_history_digest)));
    }

    Ok(None)
}

/// Compute the content-addressed raw factor cache key for one expression
/// candidate BEFORE `resolve_factor_panel_inputs_projected` / `assemble_factor_panel`.
///
/// Uses strictly THIS candidate's `referenced_fields` (never the chunk's union),
/// so `lab.factor.eval(...)` and `lab.factor.eval_many(...)` share identical
/// `.afac` files. Returns `Ok(None)` when the environment has in-memory
/// onboarding inputs or non-file datasets (gracefully bypassing disk cache).
#[allow(clippy::too_many_arguments)]
pub fn compute_raw_factor_cache_key(
    lab: &mut AlfarsLab,
    expression_key: &str,
    raw_expression: &str,
    direction: &str,
    normalization: &str,
    factor_id: u64,
    market: &str,
    frequency: Frequency,
    window: DateRange,
    cutoff_micros: u64,
    refs: &FactorDataRefs,
    referenced_fields: &[FieldName],
    max_threads: Option<usize>,
) -> Result<Option<String>, LabError> {
    let (calendar_lineage_json, ymds, instruments, datasets_by_field_group) = {
        let Some(data_env) = lab.data_env() else {
            return Ok(None);
        };
        if data_env.has_onboarding_inputs() {
            return Ok(None);
        }
        let cal = data_env
            .env
            .bound_calendar()
            .map_err(|e| LabError::Internal(format!("factor cache calendar: {e:?}")))?;
        let lin = cal.lineage();
        let cal_tuple = (
            lin.source().to_string(),
            lin.market().to_string(),
            format!("{:?}", lin.kind()),
            format!("{:?}", lin.version()),
            lin.published_at().micros(),
            lin.rule_schema().to_string(),
            lin.content_fingerprint().to_string(),
        );
        let ymds: Vec<String> = cal
            .semantics()
            .trading_days_in(window)
            .iter()
            .copied()
            .map(format_trading_date_ymd)
            .collect::<Result<Vec<_>, _>>()?;

        let mut instruments: BTreeSet<String> = BTreeSet::new();
        let mut all_datasets: BTreeSet<String> = BTreeSet::new();
        // F1: Apply the exact same session `lab.set_universe(...)` filter as
        // `resolve_factor_panel_inputs_with_options` (scheduler.rs:3293-3297)
        // when `refs.universe.is_none()` so filtered subsets never collide with
        // the unfiltered supply.
        let apply_session_filter = refs.universe.is_none() && !data_env.universe_symbols.is_empty();
        for input in &refs.inputs {
            if apply_session_filter
                && !data_env
                    .universe_symbols
                    .iter()
                    .any(|s| s == &input.pool.instrument)
            {
                continue;
            }
            instruments.insert(input.pool.instrument.clone());
            all_datasets.insert(input.pool.dataset.clone());
        }
        if instruments.is_empty() {
            return Ok(None);
        }
        let instruments_vec: Vec<String> = instruments.into_iter().collect();

        let base_price_basis = if frequency == Frequency::D1 {
            alfars_data::PanelPriceBasis::BackwardAdjusted {
                anchor: alfars_data::AdjustmentAnchor::Cumulative,
            }
        } else {
            alfars_data::PanelPriceBasis::Raw
        };
        let mut base_fields: Vec<FieldName> = Vec::new();
        let mut asof_fields: Vec<String> = Vec::new();
        for f in referenced_fields {
            let (_, name) = alfars_expr::ast::split_field(f.as_str());
            if name.ends_with("_asof") {
                asof_fields.push(name.to_string());
            } else {
                base_fields.push(FieldName::new(name));
            }
        }
        let physical_base: Vec<String> =
            alfars_data::required_physical_input_fields(&base_fields, base_price_basis)
                .into_iter()
                .map(|f| f.as_str().to_string())
                .collect();
        asof_fields.sort();
        asof_fields.dedup();

        let mut ds_groups: Vec<(String, Vec<String>)> = Vec::new();
        for ds in all_datasets {
            let handle =
                data_env.env.registry.resolve(&ds).map_err(|e| {
                    LabError::Internal(format!("factor cache dataset {ds:?}: {e:?}"))
                })?;
            if data_env.env.registry.is_q1_asof(&handle) {
                if !asof_fields.is_empty() {
                    ds_groups.push((ds, asof_fields.clone()));
                }
            } else if !physical_base.is_empty() {
                ds_groups.push((ds, physical_base.clone()));
            }
        }
        (cal_tuple, ymds, instruments_vec, ds_groups)
    };

    if datasets_by_field_group.is_empty() {
        return Ok(None);
    }

    let mut source_digests: Vec<(String, String, Option<String>)> =
        Vec::with_capacity(datasets_by_field_group.len());
    for (ds, phys_cols) in &datasets_by_field_group {
        let Some((src_digest, ch_digest)) =
            dataset_source_digest(lab, ds, phys_cols, &ymds, cutoff_micros, max_threads, false)?
        else {
            return Ok(None);
        };
        source_digests.push((ds.to_string(), src_digest, ch_digest));
    }

    let price_basis_tag = if frequency == Frequency::D1 {
        "backward_adjusted_cumulative"
    } else {
        "raw"
    };
    let mask_fp = refs.mask.as_ref().map(|m| m.fingerprint.as_str());
    #[derive(Serialize)]
    struct RawCacheKeyPayload<'a> {
        schema: &'static str,
        expression_key: &'a str,
        raw_expression: &'a str,
        direction: &'a str,
        normalization: &'a str,
        factor_id: u64,
        market: &'a str,
        frequency: &'static str,
        window_start_days: u32,
        window_end_days: u32,
        cutoff_micros: u64,
        calendar: &'a (String, String, String, String, u64, String, String),
        price_basis: &'static str,
        mask_fingerprint: Option<&'a str>,
        instruments: &'a [String],
        datasets_by_field_group: &'a [(String, Vec<String>)],
        source_digests: &'a [(String, String, Option<String>)],
    }
    let key = hash_json(&RawCacheKeyPayload {
        schema: RAW_KEY_SCHEMA,
        expression_key,
        raw_expression,
        direction,
        normalization,
        factor_id,
        market,
        frequency: alfars_data::catalog_frequency_label(frequency),
        window_start_days: window.start().days(),
        window_end_days: window.end().days(),
        cutoff_micros,
        calendar: &calendar_lineage_json,
        price_basis: price_basis_tag,
        mask_fingerprint: mask_fp,
        instruments: &instruments,
        datasets_by_field_group: &datasets_by_field_group,
        source_digests: &source_digests,
    })?;
    Ok(Some(key))
}

#[derive(Serialize)]
struct CanonicalPostprocessConfig {
    winsorize: (&'static str, u64, u64),
    industry: &'static str,
    size: &'static str,
    weights: &'static str,
    missing_industry: &'static str,
    standardize: &'static str,
}

fn canonical_postprocess_config(cfg: &PostprocessConfig) -> CanonicalPostprocessConfig {
    let winsorize = match cfg.winsorize {
        None => ("none", 0, 0),
        Some(WinsorizeSpec::Mad(k)) => ("mad", k.to_bits(), 0),
        Some(WinsorizeSpec::Sigma(k)) => ("sigma", k.to_bits(), 0),
        Some(WinsorizeSpec::Quantile(lo, hi)) => ("quantile", lo.to_bits(), hi.to_bits()),
    };
    let industry = match cfg.industry {
        None => "none",
        Some(IndustrySpec::SwL1) => "sw_l1",
        Some(IndustrySpec::SwL2) => "sw_l2",
    };
    let size = match cfg.size {
        None => "none",
        Some(SizeSpec::CircMv) => "log_circ_mv",
        Some(SizeSpec::TotalMv) => "log_total_mv",
        Some(SizeSpec::CircMvNl) => "log_circ_mv_nl",
    };
    let weights = match cfg.weights {
        RegressWeightSpec::Ols => "ols",
        RegressWeightSpec::SqrtMv => "sqrt_mv",
    };
    let missing_industry = match cfg.missing_industry {
        MissingIndustryPolicy::Drop => "drop",
        MissingIndustryPolicy::OtherBucket => "other",
    };
    let standardize = match cfg.standardize {
        None => "none",
        Some(StandardizeSpec::ZScore) => "zscore",
        Some(StandardizeSpec::Rank) => "rank",
        Some(StandardizeSpec::RankGauss) => "rank_gauss",
    };
    CanonicalPostprocessConfig {
        winsorize,
        industry,
        size,
        weights,
        missing_industry,
        standardize,
    }
}

/// Compute the content-bound MV source digest for `dates[0..n_dates-1]` without
/// materializing `daily_basic` into `Pool` (so cold postprocess cache hits
/// bypass the 28-second Pool materialization while still invalidating on any
/// `daily_basic` / calendar / code-history change).
pub fn compute_postprocess_mv_source_digest(
    lab: &mut AlfarsLab,
    dates: &[TradingDate],
    instruments: &[alfars_core::ids::InstrumentId],
    mv_field: &str,
    cutoff_micros: u64,
    max_threads: Option<usize>,
) -> Result<Option<String>, LabError> {
    let (dataset_name, cal_tuple, ymds) = {
        let Some(data_env) = lab.data_env() else {
            return Ok(None);
        };
        if data_env.has_onboarding_inputs() {
            return Ok(None);
        }
        let binding = data_env
            .env
            .market_input("CN", Frequency::D1)
            .map_err(|e| LabError::Internal(format!("postprocess cache market binding: {e:?}")))?;
        let cal = data_env
            .env
            .bound_calendar()
            .map_err(|e| LabError::Internal(format!("postprocess cache calendar: {e:?}")))?;
        let lin = cal.lineage();
        let cal_tuple = (
            lin.source().to_string(),
            lin.market().to_string(),
            format!("{:?}", lin.kind()),
            format!("{:?}", lin.version()),
            lin.published_at().micros(),
            lin.rule_schema().to_string(),
            lin.content_fingerprint().to_string(),
        );
        // Postprocess row `t >= 1` strictly reads `dates[t - 1]`.
        let ymds: Vec<String> = dates[..dates.len().saturating_sub(1)]
            .iter()
            .copied()
            .map(format_trading_date_ymd)
            .collect::<Result<Vec<_>, _>>()?;
        (binding.dataset().to_string(), cal_tuple, ymds)
    };

    let phys_cols = vec![mv_field.to_string()];
    let Some((src_digest, ch_digest)) = dataset_source_digest(
        lab,
        &dataset_name,
        &phys_cols,
        &ymds,
        cutoff_micros,
        max_threads,
        true,
    )?
    else {
        return Ok(None);
    };
    let inst_u64: Vec<u64> = instruments.iter().map(|i| i.as_u64()).collect();
    let date_days: Vec<u32> = dates
        .iter()
        .map(|d| Date::try_from(*d).map(Date::days))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| LabError::Internal(format!("factor cache invalid date: {e}")))?;
    let digest = hash_json(&(
        "postprocess-mv-source.v1",
        &dataset_name,
        mv_field,
        &date_days,
        &inst_u64,
        &cal_tuple,
        &src_digest,
        &ch_digest,
    ))?;
    Ok(Some(digest))
}

/// Compute a cohort- and session-independent content/provenance SHA-256 digest
/// of a `FactorValueRecord` over its axes, metadata, `mask_fingerprint`, and
/// exact IEEE-754 cell bits + `MissingReason` tags (F2).
///
/// Unlike `FactorValueRecord::deterministic_fingerprint`, this digest is invariant
/// to session-local `Pool` `DataVersion` wall-clock timestamps and column-load
/// history, preventing spurious `pp_*.afac` misses across `eval` / `eval_many`
/// and across sessions while still changing on any 1-bit cell or metadata edit.
pub fn factor_content_identity_digest(factor: &FactorValueRecord) -> String {
    let mut h = Sha256::new();
    h.update(b"factor-content-identity.v1\0");
    h.update([factor.lag_sessions()]);
    h.update((factor.frequency_code().len() as u64).to_le_bytes());
    h.update(factor.frequency_code().as_bytes());
    h.update((factor.direction().len() as u64).to_le_bytes());
    h.update(factor.direction().as_bytes());
    h.update((factor.expression().len() as u64).to_le_bytes());
    h.update(factor.expression().as_bytes());
    h.update((factor.normalization().len() as u64).to_le_bytes());
    h.update(factor.normalization().as_bytes());
    if let Some(mask) = factor.mask_fingerprint() {
        h.update([1u8]);
        h.update((mask.len() as u64).to_le_bytes());
        h.update(mask.as_bytes());
    } else {
        h.update([0u8]);
    }
    let panel = factor.panel();
    h.update((panel.dates.len() as u64).to_le_bytes());
    for d in &panel.dates {
        h.update(d.days().to_le_bytes());
    }
    h.update((panel.instruments.len() as u64).to_le_bytes());
    for id in &panel.instruments {
        h.update(id.as_u64().to_le_bytes());
    }
    h.update((panel.values.len() as u64).to_le_bytes());
    for (v, m) in panel.values.iter().zip(panel.missing.iter()) {
        let miss_code = missing_to_code(m);
        if let Some(x) = v {
            h.update([1u8 | (miss_code << 1)]);
            h.update(x.to_bits().to_le_bytes());
        } else {
            h.update([miss_code << 1]);
        }
    }
    hex_digest(h.finalize())
}

/// Compute the Carbon-N2-compliant postprocess disk cache key binding:
/// `(raw_factor_content_identity, postprocess_config, mv_identity,
///   pit_shenwan_source_digest, research_cutoff)`.
pub fn compute_postprocess_cache_key(
    raw_factor_identity: &str,
    cfg: &PostprocessConfig,
    mv_identity: Option<&str>,
    pit_shenwan_source_digest: Option<&str>,
    research_cutoff_micros: u64,
) -> Result<String, LabError> {
    let canonical_cfg = canonical_postprocess_config(cfg);
    hash_json(&(
        POSTPROCESS_KEY_SCHEMA,
        raw_factor_identity,
        canonical_cfg,
        mv_identity,
        pit_shenwan_source_digest,
        research_cutoff_micros,
    ))
}

/// Compute the PIT Shenwan source digest at `cutoff` for `dates` and `ind_spec`,
/// memoized in-session against a filesystem stat signature of the Shenwan PIT
/// trees so any PIT snapshot addition/modification invalidates immediately and
/// any pre-`observed_at` cutoff still fails closed via `pit_shenwan_source_digest`.
pub fn cached_pit_shenwan_source_digest(
    lab: &mut AlfarsLab,
    dates: &[TradingDate],
    cutoff: Timestamp,
    ind_spec: IndustrySpec,
) -> Result<String, LabError> {
    let hooks = lab.tushare_hooks().ok_or_else(|| {
        LabError::Internal(format!(
            "postprocess universe lake for industry={ind_spec:?}: Tushare legacy hooks unavailable \
             (hint: Shenwan industry neutralization requires a configured Tushare lake; \
             on non-equity or Parquet/DataFrame labs, pass `industry=None, size=None` \
             and optionally custom `neutralize=[...]`)"
        ))
    })?;
    let level_tag = match ind_spec {
        IndustrySpec::SwL1 => "L1",
        IndustrySpec::SwL2 => "L2",
    };
    let (slot, stat_sig) = {
        let data_env = lab.data_env().ok_or_else(|| {
            LabError::Internal("postprocess requires AlfarsLab.from_config".into())
        })?;
        let cal_source = data_env
            .env
            .bound_calendar()
            .map_err(|e| LabError::Internal(format!("postprocess calendar: {e:?}")))?
            .lineage()
            .source()
            .to_string();
        let tushare_root = data_env
            .env
            .tushare_roots
            .get(&cal_source)
            .cloned()
            .unwrap_or_default();
        let mut need_sw2014 = false;
        let mut need_sw2021 = false;
        for d in dates {
            let civil = Date::try_from(*d).map_err(|e| {
                LabError::Internal(format!("postprocess invalid trading date: {e}"))
            })?;
            if date_to_ymd_i64(civil) < 20_211_213 {
                need_sw2014 = true;
            } else {
                need_sw2021 = true;
            }
        }
        let (ccc_sha_opt, ch_tag_opt) =
            hooks.tushare_code_history_tag(data_env, &cal_source, cutoff)?;
        let ccc_sha = ccc_sha_opt.as_deref().unwrap_or("none");
        let ch_tag = ch_tag_opt.as_deref().unwrap_or("none");
        let slot = format!(
            "pit-shenwan:{tushare_root}:{}:{level_tag}:{}:{}:{ccc_sha}:{ch_tag}",
            cutoff.micros(),
            u8::from(need_sw2014),
            u8::from(need_sw2021)
        );
        let mut h = Sha256::new();
        h.update(b"pit-shenwan-stat.v1\0");
        if !tushare_root.is_empty() {
            let pit_root = Path::new(&tushare_root).join("pit");
            for (needed, tables) in [
                (need_sw2014, ["index_classify_sw2014", "index_member"]),
                (need_sw2021, ["index_classify", "index_member_all"]),
            ] {
                if !needed {
                    continue;
                }
                for tbl in tables {
                    let files = collect_sorted_files(&pit_root.join(tbl))?;
                    h.update(tbl.as_bytes());
                    h.update(b"\0");
                    for (rel, path) in &files {
                        h.update(rel.as_bytes());
                        h.update(b"\0");
                        if let Ok(meta) = fs::metadata(path) {
                            h.update(file_stat_token(&meta).as_bytes());
                        }
                        h.update(b"\0");
                    }
                }
            }
        }
        (slot, hex_digest(h.finalize()))
    };

    if let Some(cached) = lab.source_digest_cache().get(&slot, &stat_sig) {
        return Ok(cached.to_string());
    }

    let research_ctx = ResearchCtx::new(ResearchCutoff::at(cutoff), 0);
    let data_env = lab
        .data_env()
        .ok_or_else(|| LabError::Internal("postprocess requires AlfarsLab.from_config".into()))?;
    let digest =
        hooks.pit_shenwan_source_digest(data_env, cutoff, research_ctx, dates, ind_spec)?;
    lab.source_digest_cache_mut()
        .insert(slot, stat_sig, digest.clone());
    Ok(digest)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cell_payload_roundtrip_is_bit_exact_including_neg_zero_and_all_missing_reasons() {
        let values = vec![
            Some(0.0_f64),
            Some(-0.0_f64),
            Some(std::f64::consts::PI),
            Some(-1.23456789e-15),
            None,
            None,
            None,
            None,
            Some(42.0),
        ];
        let missing = vec![
            None,
            None,
            None,
            Some(MissingReason::Zero),
            None,
            Some(MissingReason::Missing),
            Some(MissingReason::NotTradable),
            Some(MissingReason::NotInUniverse),
            Some(MissingReason::NotInUniverse),
        ];
        let (present, raw) = encode_cell_payload(&values, &missing).expect("encode");
        assert_eq!(present, 5);
        let compressed = compress_block(&raw, CompressionLevel::Fast).expect("lz4 compress");
        let decompressed =
            decompress_block_exact(&compressed, raw.len(), raw.len()).expect("lz4 decompress");
        let (dec_values, dec_missing) =
            decode_cell_payload(&decompressed, values.len(), present).expect("decode");
        assert_eq!(dec_missing, missing);
        assert_eq!(dec_values.len(), values.len());
        for (a, b) in values.iter().zip(dec_values.iter()) {
            match (a, b) {
                (Some(x), Some(y)) => assert_eq!(x.to_bits(), y.to_bits()),
                (None, None) => {}
                _ => panic!("presence mismatch"),
            }
        }
    }

    #[test]
    fn corrupt_tag_or_length_fails_closed() {
        let mut raw = vec![0x80u8, 0u8]; // invalid high bit 0x80
        assert!(decode_cell_payload(&raw, 2, 0).is_err());
        raw[0] = 5u8 << 1; // invalid missing code 5
        assert!(decode_cell_payload(&raw, 2, 0).is_err());
        raw[0] = 0; // valid tags, wrong present_count
        assert!(decode_cell_payload(&raw, 2, 1).is_err());
    }
}
