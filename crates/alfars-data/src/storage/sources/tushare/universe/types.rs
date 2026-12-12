//! Pure-leaf PIT universe definitions, `UniverseLake` state, `ListingContext` types, and cell/date helpers (L1).
//!
//! Zero imports from `universe_listing`, `factor_state`, `backup_listings`,
//! `pit_neutral_snapshots`, `official_industry`, or `style_inputs` — breaks the
//! intra-`tushare` SCC cleanly.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use alfars_core::time::{Date, Timestamp, TradingDate};
use arrow::array::{Array, Int32Array, Int64Array, LargeStringArray, StringArray};
use arrow::record_batch::RecordBatch;
use arrow::util::display::array_value_to_string;
use chrono::{Datelike, TimeZone, Utc};

use super::super::hive::{partition_file, read_parquet};
use super::super::pit_helpers::{FetchLock, inspect_file};
use super::super::source::required_date_text;
use crate::{DataError, Sha256Hasher};

/// Closed exclude vocabulary (cr-061; cr-065 parameterizes listed_lt;
/// cr-204 adds `bse` and `prev_close_lt:<P>`).
/// Extending it is a CR action; unknown entries are construction-time
/// errors, never ignored.
pub const EXCLUDE_VOCAB: [&str; 3] = ["st", "suspended", "bse"];

/// cr-204: parse `prev_close_lt:<P>` where `<P>` is a strictly positive finite
/// ASCII decimal/integer (no sign, no exponent, no whitespace).
pub fn parse_prev_close_lt(entry: &str) -> Option<f64> {
    let rest = entry.strip_prefix("prev_close_lt:")?;
    if rest.is_empty() {
        return None;
    }
    let mut dot_seen = false;
    let mut digits_before = 0usize;
    let mut digits_after = 0usize;
    for b in rest.bytes() {
        if b == b'.' {
            if dot_seen {
                return None;
            }
            dot_seen = true;
        } else if b.is_ascii_digit() {
            if dot_seen {
                digits_after += 1;
            } else {
                digits_before += 1;
            }
        } else {
            return None;
        }
    }
    if digits_before == 0 || (dot_seen && digits_after == 0) {
        return None;
    }
    let price = rest.parse::<f64>().ok()?;
    (price.is_finite() && price > 0.0).then_some(price)
}

/// cr-065 / cr-204: vocabulary check accepting static entries plus the
/// `listed_lt:<N>y` and `prev_close_lt:<P>` parameterized families.
pub fn exclude_is_valid(entry: &str) -> bool {
    EXCLUDE_VOCAB.contains(&entry)
        || entry.strip_prefix("listed_lt:").is_some_and(|rest| {
            let years = rest.strip_suffix('y').unwrap_or("");
            !years.is_empty()
                && years.bytes().all(|b| b.is_ascii_digit())
                && years.parse::<u32>().is_ok_and(|n| n > 0)
        })
        || parse_prev_close_lt(entry).is_some()
}

/// cr-204: extract the unique `prev_close_lt:<P>` threshold, rejecting
/// conflicting thresholds in the same exclude list.
pub(super) fn prev_close_lt_threshold(excludes: &[String]) -> Result<Option<f64>, UniverseError> {
    let mut found: Option<f64> = None;
    for e in excludes {
        if let Some(p) = parse_prev_close_lt(e) {
            if let Some(prev) = found
                && prev.to_bits() != p.to_bits()
            {
                return Err(UniverseError::vocabulary(format!(
                    "conflicting prev_close_lt thresholds ({prev} vs {p})"
                )));
            }
            found = Some(p);
        }
    }
    Ok(found)
}

/// cr-065: rank-base forms — `cap_top(N)` / `float_cap_top(N)` /
/// `free_cap_top(N)` over the day's daily_basic cross-section (exclude
/// FIRST, then rank: pool = whole market − excludes, take top N of the
/// pool; pool < N → the whole pool — early markets are simply small).
pub enum RankBase {
    CapTop(usize),
    FloatCapTop(usize),
    FreeCapTop(usize),
}

/// cr-065: the FIRST `listed_lt:Ny` entry's year count (family mutually
/// exclusive by vocabulary — one entry per define is the sane form).
pub(super) fn listed_lt_years(excludes: &[String]) -> Option<i32> {
    excludes.iter().find_map(|e| {
        let rest = e.strip_prefix("listed_lt:")?;
        let years = rest.strip_suffix('y')?;
        years.parse::<i32>().ok()
    })
}

/// Civil-year addition with the 2/29 → 2/28 collapse (mirrors the
/// cr-061 `civil_anniversary` arithmetic, parameterized).
pub(in super::super) fn add_civil_years(date: Date, years: i32) -> Option<Date> {
    let naive = chrono::NaiveDate::try_from(date).ok()?;
    let (month, day) = (naive.month(), naive.day());
    let clamped = if month == 2 && day == 29 { 28 } else { day };
    Date::from_civil(naive.year().checked_add(years)?, month as u8, clamped as u8)
}

pub fn parse_rank_base(declared: &str) -> Option<RankBase> {
    for (prefix, kind) in [
        ("cap_top(", 0usize),
        ("float_cap_top(", 1),
        ("free_cap_top(", 2),
    ] {
        if let Some(rest) = declared.strip_prefix(prefix)
            && let Some(num) = rest.strip_suffix(')')
            && !num.is_empty()
            && num.bytes().all(|b| b.is_ascii_digit())
            && let Ok(n) = num.parse::<usize>()
            && n > 0
        {
            return Some(match kind {
                0 => RankBase::CapTop(n),
                1 => RankBase::FloatCapTop(n),
                _ => RankBase::FreeCapTop(n),
            });
        }
    }
    None
}

/// Fixed base aliases → the SSE-publication index code (the cross-market CSI
/// indices publish on both exchanges; `index_weight` files are keyed by the
/// code the fetcher targeted — the SSE one). Raw index codes pass through.
pub const BASE_ALIASES: [(&str, &str); 4] = [
    ("hs300", "000300.SH"),
    ("zz500", "000905.SH"),
    ("zz1000", "000852.SH"),
    ("sz50", "000016.SH"),
];

/// Raw index-code form: 6 ASCII digits + exchange suffix (SH/SZ/BJ/CSI).
pub(super) fn is_raw_index_code(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() == 9
        && b[..6].iter().all(|c| c.is_ascii_digit())
        && (s.ends_with(".SH") || s.ends_with(".SZ") || s.ends_with(".BJ") || s.ends_with(".CSI"))
}

/// Named PIT universe definition (persisted under checkpoint key
/// `lab.universes`; serde JSON). `ingredients` records the define-time
/// provenance of every table read (rows/extents fingerprints) — provenance
/// documentation, not a hard reproducibility gate (`members` is a pure query
/// over the current lake; artifact staining stays with artifacts, I-47).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct UniverseDefinition {
    pub name: String,
    /// Declared base as written by the user (alias or raw code).
    pub base_alias: String,
    /// Resolved index code the membership is read from.
    pub base: String,
    pub excludes: Vec<String>,
    /// Fingerprint of the total symbol axis at define time.
    pub axis_fingerprint: String,
    /// Per-ingredient provenance fingerprints at define time.
    pub ingredients: BTreeMap<String, String>,
}

/// Data-owned projection of a named PIT universe definition.
///
/// Private fields prevent downstream identity owners from accepting opaque
/// base/exclusion strings. `UniverseLake::resolve_selection` is the sole
/// public constructor and verifies the definition through Data first.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedUniverseSelection {
    pub(super) resolved_base: String,
    pub(super) sorted_excludes: Vec<String>,
}

impl ResolvedUniverseSelection {
    pub fn bounded_research_supported(&self) -> bool {
        match self.resolved_base.as_str() {
            "000300.SH" => self.sorted_excludes.is_empty(),
            "free_cap_top(4000)" => validate_excludes(&self.sorted_excludes).is_ok(),
            _ => false,
        }
    }
    pub fn resolved_base(&self) -> &str {
        &self.resolved_base
    }

    pub fn sorted_excludes(&self) -> &[String] {
        &self.sorted_excludes
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum UniverseError {
    /// Closed-vocabulary violation (unknown exclude/base form).
    Vocabulary { detail: String },
    /// An ingredient table/file is absent from the lake (fetch gap).
    IngredientMissing { what: String, path: PathBuf },
    /// The query day lies outside an ingredient's coverage.
    Coverage { detail: String },
    /// The query day is not a trading day (SSE calendar authority).
    NotTradingDay { day: String },
}

impl UniverseError {
    pub fn vocabulary(detail: impl Into<String>) -> Self {
        Self::Vocabulary {
            detail: detail.into(),
        }
    }
}

impl std::fmt::Display for UniverseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Vocabulary { detail } => write!(f, "universe vocabulary: {detail}"),
            Self::IngredientMissing { what, path } => {
                write!(
                    f,
                    "universe ingredient missing: {what} at {}",
                    path.display()
                )
            }
            Self::Coverage { detail } => write!(f, "universe coverage: {detail}"),
            Self::NotTradingDay { day } => write!(f, "{day} is not a trading day (SSE calendar)"),
        }
    }
}

impl std::error::Error for UniverseError {}

/// The Tushare lake the organ reads (`save_dir` root; resolution follows the
/// TushareConfig chain — explicit path > `~/.alfars/config.toml` >
/// `<cwd>/.data/tushare`).
pub(super) type ProjectionPitCache = std::sync::Arc<
    std::sync::RwLock<
        BTreeMap<
            (String, Option<String>, String),
            crate::storage::sources::tushare::hive::PitSnapshot,
        >,
    >,
>;

#[derive(Debug, Clone)]
pub struct UniverseLake {
    pub(in super::super) root: PathBuf,
    pub(in super::super) code_change_catalog: Option<std::sync::Arc<crate::CodeChangeCatalog>>,
    pub(in super::super) security_code_history:
        Option<std::sync::Arc<super::super::security_code_history::SecurityCodeHistory>>,
    pub(in super::super) security_code_history_as_of: Option<alfars_core::time::Timestamp>,
    pub(in super::super) listing_context: Option<std::sync::Arc<ListingContext>>,
    pub(in super::super) projection_pit_cache: Option<ProjectionPitCache>,
    /// cr-066 §2.6 amortization: per-organ-lifetime memoization. The lake
    /// content is immutable within one organ's lifetime (an organ lives
    /// inside a single submit's participation materialization and never
    /// crosses a data.sync), so these caches cannot go stale. Backed by
    /// `Arc<RwLock<_>>` so parallel participation resolution can share one
    /// warmed organ safely across worker threads.
    pub(in super::super) stock_basic_cache:
        std::sync::Arc<std::sync::RwLock<Option<std::sync::Arc<RecordBatch>>>>,
    pub(in super::super) delist_cache: DelistCache,
    pub(in super::super) trade_cal_cache:
        std::sync::Arc<std::sync::RwLock<Option<std::sync::Arc<RecordBatch>>>>,
    pub(in super::super) index_members_cache: IndexMembersCache,
    /// namechange per-symbol batches; `None` = remembered "no file" (the
    /// st layer treats a missing file as "never ST", and re-probing the
    /// filesystem per day is the read amplification this cache removes).
    pub(in super::super) namechange_cache: std::sync::Arc<
        std::sync::RwLock<std::collections::HashMap<String, Option<std::sync::Arc<RecordBatch>>>>,
    >,
}

pub(super) type DelistCache =
    std::sync::Arc<std::sync::RwLock<Option<std::sync::Arc<BTreeMap<String, i64>>>>>;
pub(super) type IndexMembersCache =
    std::sync::Arc<std::sync::RwLock<BTreeMap<String, BTreeMap<i64, Vec<String>>>>>;

// ---------------------------------------------------------------------------
// Arrow cell readers (vendor-shaped parquet read defensively:
// Utf8/LargeUtf8 + Int32/Int64; null = None)
// ---------------------------------------------------------------------------

pub fn cell_str(batch: &RecordBatch, name: &str, row: usize) -> Option<String> {
    let array = batch.column_by_name(name)?;
    if array.is_null(row) {
        return None;
    }
    if let Some(a) = array.as_any().downcast_ref::<StringArray>() {
        return Some(a.value(row).to_string());
    }
    if let Some(a) = array.as_any().downcast_ref::<LargeStringArray>() {
        return Some(a.value(row).to_string());
    }
    None
}

pub(super) fn industry_code(
    batch: &RecordBatch,
    name: &str,
    row: usize,
) -> Result<String, UniverseError> {
    let code = batch
        .column_by_name(name)
        .filter(|column| !column.is_null(row))
        .and_then(|column| array_value_to_string(column.as_ref(), row).ok())
        .filter(|value| value.len() == 6 && value.bytes().all(|b| b.is_ascii_digit()));
    code.ok_or_else(|| UniverseError::Coverage {
        detail: format!("invalid taxonomy {name} at row {row}; require six decimal digits"),
    })
}

pub fn cell_f64(batch: &RecordBatch, name: &str, row: usize) -> Option<f64> {
    let array = batch.column_by_name(name)?;
    if array.is_null(row) {
        return None;
    }
    use arrow::array::Float32Array;
    if let Some(a) = array.as_any().downcast_ref::<arrow::array::Float64Array>() {
        return Some(a.value(row));
    }
    if let Some(a) = array.as_any().downcast_ref::<Float32Array>() {
        return Some(a.value(row) as f64);
    }
    None
}

pub(super) fn cell_i64(batch: &RecordBatch, name: &str, row: usize) -> Option<i64> {
    let array = batch.column_by_name(name)?;
    if array.is_null(row) {
        return None;
    }
    if let Some(a) = array.as_any().downcast_ref::<Int32Array>() {
        return Some(a.value(row) as i64);
    }
    if let Some(a) = array.as_any().downcast_ref::<Int64Array>() {
        return Some(a.value(row));
    }
    None
}

pub fn read_batch(path: &Path, what: &str) -> Result<RecordBatch, UniverseError> {
    if !path.exists() {
        return Err(UniverseError::IngredientMissing {
            what: what.to_string(),
            path: path.to_path_buf(),
        });
    }
    read_parquet(path).map_err(|e| UniverseError::Coverage {
        detail: format!("cannot read {what} at {}: {e:?}", path.display()),
    })
}

// ---------------------------------------------------------------------------
// Date helpers (lake tables key dates as YYYYMMDD integers)
// ---------------------------------------------------------------------------

pub(in super::super) fn ymd_to_date(v: i64) -> Option<Date> {
    // YYYYMMDD = 8 digits (the 7-digit bounds bug silently dropped every
    // real date and under-detected the sub-new layer — caught by the
    // sugar smoke, cr-061).
    if !(10_000_000..=99_999_999).contains(&v) {
        return None;
    }
    let year = (v / 10_000) as i32;
    let month = ((v % 10_000) / 100) as u8;
    let day = (v % 100) as u8;
    Date::from_civil(year, month, day)
}

pub fn date_to_ymd(d: Date) -> i64 {
    chrono::NaiveDate::try_from(d)
        .map(|naive| naive.year() as i64 * 10_000 + naive.month() as i64 * 100 + naive.day() as i64)
        .unwrap_or(0)
}

pub(super) fn membership_active_on(
    in_date: i64,
    out_date: Option<i64>,
    day: i64,
    include_out_date: bool,
) -> bool {
    in_date <= day
        && out_date.is_none_or(|end| {
            if include_out_date {
                day <= end
            } else {
                day < end
            }
        })
}

pub(super) fn cell_date_ymd(
    batch: &RecordBatch,
    name: &str,
    row: usize,
) -> Result<Option<i64>, UniverseError> {
    let array = batch
        .column_by_name(name)
        .ok_or_else(|| UniverseError::Coverage {
            detail: format!("row {row} lacks required date column {name:?}"),
        })?;
    if array.is_null(row) {
        return Ok(None);
    }
    let rendered =
        array_value_to_string(array.as_ref(), row).map_err(|error| UniverseError::Coverage {
            detail: format!("row {row} cannot render date column {name:?}: {error}"),
        })?;
    if rendered.trim().is_empty() {
        return Ok(None);
    }
    let value = cell_i64(batch, name, row)
        .or_else(|| rendered.parse().ok())
        .ok_or_else(|| UniverseError::Coverage {
            detail: format!("row {row} has non-date value {:?} in {name:?}", rendered),
        })?;
    if ymd_to_date(value).is_none() {
        return Err(UniverseError::Coverage {
            detail: format!("row {row} has invalid YYYYMMDD {value} in {name:?}"),
        });
    }
    Ok(Some(value))
}

pub fn visibility_cutoff(ctx: &alfars_core::time::VisibilityCtx) -> Result<String, UniverseError> {
    use alfars_core::time::{ResearchCutoff, VisibilityCtx};
    let micros = match ctx {
        VisibilityCtx::Research(research) => match research.cutoff() {
            ResearchCutoff::Instant(timestamp) => timestamp.micros().saturating_sub(1),
            ResearchCutoff::Date(date) => date
                .days()
                .saturating_add(1)
                .saturating_mul(86_400_000_000)
                .saturating_sub(1),
        },
        VisibilityCtx::PseudoProd(_) | VisibilityCtx::Prod(_) => {
            return Err(UniverseError::Coverage {
                detail: "neutral benchmark ownership is research-lane only".into(),
            });
        }
    };
    let instant = Utc
        .timestamp_micros(micros as i64)
        .single()
        .ok_or_else(|| UniverseError::Coverage {
            detail: "visibility cutoff is outside chrono range".into(),
        })?;
    Ok(instant.format("%Y%m%dT%H%M%S%fZ").to_string())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShenwanLevel {
    L1,
    L2,
}

#[derive(Debug, Clone)]
pub struct ShenwanIndustryPanel {
    /// Row-major `dates x symbols` industry bucket ids (`-1` = missing).
    pub codes: Vec<i16>,
    /// Label dictionary indexed by non-negative entries of `codes`.
    pub labels: Vec<String>,
    /// Deterministic SHA-256 digest over every `PitSourceIdentity` read at the
    /// query cutoff (`index_classify*` + all `index_member*` L2 checkpoints).
    pub source_digest: String,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ListingSource {
    pub as_of: Timestamp,
    pub fingerprint: String,
    pub latest_observation_micros: u64,
}

pub(in super::super) struct ListingContext {
    pub(in super::super) dates: BTreeMap<String, (i64, Option<i64>)>,
    pub(in super::super) supplementary: BTreeMap<String, i64>,
    pub(in super::super) source: ListingSource,
    pub(in super::super) retained_bytes: usize,
    pub(in super::super) cap: usize,
    // Public construction owns the lease. Internal construction borrows the
    // enclosing acquisition's lifetime, which already owns this same lock.
    pub(in super::super) lease: Option<FetchLock>,
}

impl std::fmt::Debug for ListingContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ListingContext")
            .field("source", &self.source)
            .field("retained_bytes", &self.retained_bytes)
            .field("owns_lease", &self.lease.is_some())
            .finish()
    }
}

pub(in super::super) fn listing_error(detail: impl std::fmt::Display) -> UniverseError {
    UniverseError::Coverage {
        detail: format!("listing-age context: {detail}"),
    }
}

pub(in super::super) fn validate_excludes(excludes: &[String]) -> Result<(), UniverseError> {
    let mut age = None;
    for entry in excludes {
        let years = entry
            .strip_prefix("listed_lt:")
            .and_then(|s| s.strip_suffix('y'))
            .and_then(|s| s.parse::<i32>().ok())
            .filter(|n| *n > 0)
            .ok_or_else(|| {
                UniverseError::vocabulary(
                    "bounded research supports one valid listed_lt:Ny exclusion",
                )
            })?;
        if age.is_some_and(|prior| prior != years) {
            return Err(UniverseError::vocabulary(
                "different listing-age exclusions are ambiguous",
            ));
        }
        age = Some(years);
    }
    Ok(())
}

impl ListingContext {
    pub(in super::super) fn membership_grant(&self) -> usize {
        self.cap - self.retained_bytes
    }

    pub(in super::super) fn subnew(
        &self,
        candidates: &BTreeSet<String>,
        day: Date,
        years: i32,
    ) -> Result<BTreeSet<String>, UniverseError> {
        let mut young = BTreeSet::new();
        for code in candidates {
            let listed = self
                .dates
                .get(code)
                .map(|d| d.0)
                .or_else(|| self.supplementary.get(code).copied())
                .ok_or_else(|| {
                    listing_error(format!(
                        "stock_basic and bak_basic lack listing date for {code}"
                    ))
                })?;
            let anniversary = ymd_to_date(listed)
                .and_then(|d| add_civil_years(d, years))
                .ok_or_else(|| listing_error(format!("invalid listing anniversary for {code}")))?;
            if day < anniversary {
                young.insert(code.clone());
            }
        }
        Ok(young)
    }
}

pub fn shanghai_trading_date(
    at: alfars_core::time::Timestamp,
) -> Result<TradingDate, UniverseError> {
    at.trading_date_in(alfars_core::time::MarketTz::AsiaShanghai)
        .map_err(|detail| UniverseError::Coverage {
            detail: detail.to_string(),
        })
}

pub(super) fn shanghai_date(at: alfars_core::time::Timestamp) -> Result<Date, UniverseError> {
    at.date_in(alfars_core::time::MarketTz::AsiaShanghai)
        .map_err(|detail| UniverseError::Coverage {
            detail: detail.to_string(),
        })
}

fn coverage_err(message: impl Into<String>) -> DataError {
    DataError::Contract {
        detail: format!("factor coverage: {}", message.into()),
    }
}

pub(in super::super) fn validate_rank_partition(
    batch: &RecordBatch,
    ymd: &str,
) -> Result<(), DataError> {
    use arrow::datatypes::DataType;
    for name in ["close", "free_share"] {
        let column = batch
            .column_by_name(name)
            .ok_or_else(|| coverage_err(format!("rank daily_basic lacks {name}")))?;
        if !matches!(
            column.data_type(),
            DataType::Float32 | DataType::Float64 | DataType::Null
        ) {
            return Err(coverage_err(format!(
                "rank daily_basic {name} is not a floating-point column"
            )));
        }
    }
    let symbols = batch
        .column_by_name("ts_code")
        .ok_or_else(|| coverage_err("rank daily_basic lacks ts_code"))?;
    if !matches!(symbols.data_type(), DataType::Utf8 | DataType::LargeUtf8) {
        return Err(coverage_err("rank daily_basic ts_code is not text"));
    }
    let mut seen = BTreeSet::new();
    for row in 0..batch.num_rows() {
        let symbol = cell_str(batch, "ts_code", row)
            .ok_or_else(|| coverage_err("rank daily_basic has a null symbol"))?;
        if symbol.len() != 9
            || !symbol.as_bytes()[..6].iter().all(u8::is_ascii_digit)
            || ![".SH", ".SZ", ".BJ"]
                .iter()
                .any(|suffix| symbol.ends_with(suffix))
            || !seen.insert(symbol)
        {
            return Err(coverage_err(
                "rank daily_basic has an invalid or duplicate symbol",
            ));
        }
        if batch.column_by_name("trade_date").is_some()
            && required_date_text(batch, "trade_date", row).map_err(coverage_err)? != ymd
        {
            return Err(coverage_err(
                "rank daily_basic date differs from its partition",
            ));
        }
        let close = cell_f64(batch, "close", row);
        let shares = cell_f64(batch, "free_share", row);
        if close.is_some_and(|v| !v.is_finite())
            || shares.is_some_and(|v| !v.is_finite())
            || close.zip(shares).is_some_and(|(c, s)| !(c * s).is_finite())
        {
            return Err(coverage_err(
                "rank daily_basic has a nonfinite ranking input",
            ));
        }
    }
    Ok(())
}

pub(crate) fn ranked_members_budget(
    root: &Path,
    dates: &[Date],
    retained_members: usize,
    cap: u64,
) -> Result<(), DataError> {
    let retained = (retained_members as u64)
        .checked_mul(128)
        .and_then(|n| n.checked_add(65536))
        .ok_or_else(|| coverage_err("rank membership allocation overflow"))?;
    let available = cap
        .checked_sub(retained)
        .ok_or_else(|| DataError::ResourceLimit {
            detail: "rank membership owner exceeds cap".into(),
        })?;
    let mut digest = Sha256Hasher::new();
    for day in dates {
        let ymd = chrono::NaiveDate::try_from(*day)
            .map_err(|e| coverage_err(e.to_string()))?
            .format("%Y%m%d")
            .to_string();
        let path = partition_file(&root.join("hive"), "daily_basic", "trade_date", &ymd)
            .map_err(|e| coverage_err(e.to_string()))?;
        inspect_file(&path, "rank daily_basic", &mut digest, available)?;
        let batch = read_parquet(&path).map_err(|e| coverage_err(e.to_string()))?;
        validate_rank_partition(&batch, &ymd)?;
    }
    Ok(())
}
