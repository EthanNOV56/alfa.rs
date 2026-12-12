//! Passive declarative, asset-agnostic FactorWarehouse JSON catalog registry
//! (ADR-018 Stage 2 — orthogonal core leaf above `types`).
//!
//! Owns durable factor-catalog persistence, canonical SHA-256 identity digests
//! (via L0a `Sha256Sink`), AST synonym alias deduplication, fail-closed
//! `WarehouseMode::{ResearchRw, ProductionRo}` isolation, passive BH/BY-FDR &
//! statistical-power policy revision (via clean core L2 `alfars-diag`), and
//! atomic JSON publication (via clean core L1 `alfars-persistence`).
//!
//! Strictly passive: zero market-data access, zero compute batch runners,
//! zero `chrono`, zero `sha2`, zero `parking_lot`, zero HTML/Markdown UI rendering.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use alfars_contracts::governance::artifact_closure::WarehouseMode;
use alfars_core::time::Date;
use alfars_diag::{bh_fdr_nan_safe, by_fdr_nan_safe, statistical_power};
use alfars_expr::{FactorError, OperatorRegistry, parse_checked_program};
use alfars_persistence::PersistenceError;
use alfars_persistence::atomic::{AtomicWriteOptions, write_bytes_atomic};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::types::{hex_digest, sha256_digest};

const WAREHOUSE_SCHEMA_VERSION: u32 = 2;
const WAREHOUSE_FILE_NAME: &str = "factor_warehouse_v1.json";

/// Typed error domain for passive declarative factor-catalog persistence and validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeclarativeWarehouseError {
    /// Invalid config field, asset class, date, role/status filter, expression syntax, or bound.
    InvalidInput(String),
    /// Requested `store_dir`, asset-class state file, or `release_id` does not exist.
    NotFound(String),
    /// Mutating operation attempted under `WarehouseMode::ProductionRo`.
    ReadOnlyViolation(String),
    /// Fail-closed AST firewall rejected lookahead label-only ops (`fwd_ret`, `fwd_ret_c2c`).
    Lookahead(String),
    /// Underlying filesystem read, JSON parse/encode, atomic write, schema version, or mutex failure.
    Storage(String),
}

impl fmt::Display for DeclarativeWarehouseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg)
            | Self::NotFound(msg)
            | Self::ReadOnlyViolation(msg)
            | Self::Lookahead(msg)
            | Self::Storage(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for DeclarativeWarehouseError {}

impl From<PersistenceError> for DeclarativeWarehouseError {
    fn from(error: PersistenceError) -> Self {
        match error {
            PersistenceError::NotFound => Self::NotFound(error.to_string()),
            PersistenceError::ReadOnlyViolation(msg) => Self::ReadOnlyViolation(msg),
            PersistenceError::InvalidConfig(msg) => Self::InvalidInput(msg),
            other => Self::Storage(other.to_string()),
        }
    }
}

fn default_ic_horizons() -> Vec<usize> {
    vec![1, 5, 10, 20]
}

fn normalize_opt_text(raw: &Option<String>) -> Option<String> {
    raw.as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
}

/// Custom JSON codec for `Option<f64>` preserving non-finite values as `null`.
mod serde_opt_f64 {
    use super::{Deserialize, Deserializer, Serializer};

    pub(super) fn serialize<S: Serializer>(
        val: &Option<f64>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        match val {
            Some(v) if v.is_finite() => serializer.serialize_some(v),
            _ => serializer.serialize_none(),
        }
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<f64>, D::Error> {
        Option::<f64>::deserialize(deserializer)
    }
}

/// Custom JSON codec for `f64` preserving non-finite values as `null` -> `NaN`.
mod serde_f64_or_nan {
    use super::{Deserialize, Deserializer, Serializer};

    pub(super) fn serialize<S: Serializer>(val: &f64, serializer: S) -> Result<S::Ok, S::Error> {
        if val.is_finite() {
            serializer.serialize_f64(*val)
        } else {
            serializer.serialize_none()
        }
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<f64, D::Error> {
        let opt = Option::<f64>::deserialize(deserializer)?;
        Ok(opt.unwrap_or(f64::NAN))
    }
}

/// Custom JSON codec for `Vec<Vec<f64>>` preserving non-finite values as `null` <-> `NaN`.
mod serde_matrix_f64 {
    use super::{Deserialize, Deserializer, Serialize, Serializer};

    pub(super) fn serialize<S: Serializer>(
        val: &[Vec<f64>],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let encoded: Vec<Vec<Option<f64>>> = val
            .iter()
            .map(|row| {
                row.iter()
                    .map(|&v| if v.is_finite() { Some(v) } else { None })
                    .collect()
            })
            .collect();
        encoded.serialize(serializer)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<Vec<f64>>, D::Error> {
        let decoded = Vec::<Vec<Option<f64>>>::deserialize(deserializer)?;
        Ok(decoded
            .into_iter()
            .map(|row| row.into_iter().map(|opt| opt.unwrap_or(f64::NAN)).collect())
            .collect())
    }
}

fn sha256_hex(input: &str) -> String {
    hex_digest(sha256_digest(input.as_bytes()))
}

fn now_micros() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()
        .and_then(|dur| u64::try_from(dur.as_micros()).ok())
        .filter(|&us| us > 0)
        .unwrap_or(1)
}

/// Format UTC epoch microseconds as an RFC 3339 timestamp string using pure Gregorian
/// civil-calendar arithmetic (Howard Hinnant's `civil_from_days`), avoiding any `chrono` dep.
fn format_utc_rfc3339_from_micros(micros: u64) -> Option<String> {
    if micros == 0 {
        return None;
    }
    let total_secs = micros / 1_000_000;
    let subsec_micros = micros % 1_000_000;
    let days = i64::try_from(total_secs / 86_400).ok()?;
    let secs_of_day = total_secs % 86_400;
    let hour = secs_of_day / 3_600;
    let minute = (secs_of_day % 3_600) / 60;
    let second = secs_of_day % 60;

    let z = days.checked_add(719_468)?;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(month <= 2);

    if subsec_micros == 0 {
        Some(format!(
            "{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}+00:00"
        ))
    } else {
        Some(format!(
            "{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}.{subsec_micros:06}+00:00"
        ))
    }
}

fn sanitize_asset_class(raw: &str) -> Result<String, DeclarativeWarehouseError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "." || trimmed == ".." {
        return Err(DeclarativeWarehouseError::InvalidInput(format!(
            "FactorWarehouse asset_class must be a non-empty identifier (got {raw:?})"
        )));
    }
    let sanitized: String = trimmed
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if sanitized.chars().all(|c| c == '_') {
        return Err(DeclarativeWarehouseError::InvalidInput(format!(
            "FactorWarehouse asset_class {raw:?} has no alphanumeric characters"
        )));
    }
    Ok(sanitized)
}

fn validate_iso_date(raw: &str, field: &str) -> Result<Date, DeclarativeWarehouseError> {
    let trimmed = raw.trim();
    let mut parts = trimmed.split('-');
    let invalid = || {
        DeclarativeWarehouseError::InvalidInput(format!(
            "FactorWarehouse invalid {field} date {raw:?} (expected YYYY-MM-DD)"
        ))
    };
    let (Some(y_str), Some(m_str), Some(d_str), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return Err(invalid());
    };
    if y_str.len() != 4
        || m_str.len() != 2
        || d_str.len() != 2
        || !y_str.bytes().all(|b| b.is_ascii_digit())
        || !m_str.bytes().all(|b| b.is_ascii_digit())
        || !d_str.bytes().all(|b| b.is_ascii_digit())
    {
        return Err(invalid());
    }
    let year: i32 = y_str.parse().map_err(|_| invalid())?;
    let month: u8 = m_str.parse().map_err(|_| invalid())?;
    let day: u8 = d_str.parse().map_err(|_| invalid())?;
    Date::from_civil(year, month, day).ok_or_else(invalid)
}

/// Tiered factor role separating monotonic alpha primitives from PIT regime/state context features.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FactorRole {
    /// Monotonic alpha primitive subject to full Train-only FDR, minimum_effect, monotonicity & power gates.
    #[default]
    Alpha,
    /// PIT regime/state context feature admitted on causality + truncation (`tol=0.0`) + coverage/finite hygiene.
    Context,
}

impl FactorRole {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Alpha => "alpha",
            Self::Context => "context",
        }
    }

    pub fn parse(raw: &str) -> Result<Self, DeclarativeWarehouseError> {
        match raw.trim() {
            "alpha" => Ok(Self::Alpha),
            "context" => Ok(Self::Context),
            other => Err(DeclarativeWarehouseError::InvalidInput(format!(
                "factor role must be 'alpha' or 'context' (got {other:?})"
            ))),
        }
    }
}

/// Declarative lifecycle state mirroring the institutional FactorWarehouse vocabulary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeclarativeLifecycle {
    Sandbox,
    Candidate,
    Registered,
    Rejected,
    Invalidated,
    Retired,
}

impl DeclarativeLifecycle {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Sandbox => "sandbox",
            Self::Candidate => "candidate",
            Self::Registered => "registered",
            Self::Rejected => "rejected",
            Self::Invalidated => "invalidated",
            Self::Retired => "retired",
        }
    }

    pub fn parse_filter(raw: &str) -> Result<Option<Self>, DeclarativeWarehouseError> {
        match raw.trim() {
            "any" => Ok(None),
            "sandbox" => Ok(Some(Self::Sandbox)),
            "candidate" => Ok(Some(Self::Candidate)),
            "registered" => Ok(Some(Self::Registered)),
            "rejected" => Ok(Some(Self::Rejected)),
            "invalidated" => Ok(Some(Self::Invalidated)),
            "retired" => Ok(Some(Self::Retired)),
            other => Err(DeclarativeWarehouseError::InvalidInput(format!(
                "unknown factor lifecycle filter {other:?} (expected 'any', 'sandbox', 'candidate', 'registered', 'rejected', 'invalidated', or 'retired')"
            ))),
        }
    }
}

/// Declarative freshness state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeclarativeFreshness {
    Valid,
    Due,
    Invalid,
}

impl DeclarativeFreshness {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Valid => "valid",
            Self::Due => "due",
            Self::Invalid => "invalid",
        }
    }

    pub fn parse_filter(raw: &str) -> Result<Option<Self>, DeclarativeWarehouseError> {
        match raw.trim() {
            "any" => Ok(None),
            "valid" => Ok(Some(Self::Valid)),
            "due" => Ok(Some(Self::Due)),
            "invalid" => Ok(Some(Self::Invalid)),
            other => Err(DeclarativeWarehouseError::InvalidInput(format!(
                "unknown factor freshness filter {other:?} (expected 'any', 'valid', 'due', or 'invalid')"
            ))),
        }
    }
}

/// Anti-snooping out-of-sample / holdout freshness verdict.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeclarativeOosVerdict {
    Fresh,
    Reused,
}

impl DeclarativeOosVerdict {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fresh => "fresh",
            Self::Reused => "reused",
        }
    }
}

/// Statistical power assessment status.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeclarativePowerStatus {
    Adequate,
    Inadequate,
    NotEvaluated,
}

impl DeclarativePowerStatus {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Adequate => "adequate",
            Self::Inadequate => "inadequate",
            Self::NotEvaluated => "not_evaluated",
        }
    }
}

/// Disposition for an entry in a declarative factor batch report.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeclarativeDisposition {
    Registered,
    Rejected,
    KeptValid,
    MarkedDue,
    Revalidated,
    RemainsDue,
    ExactAlias,
}

impl DeclarativeDisposition {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Registered => "registered",
            Self::Rejected => "rejected",
            Self::KeptValid => "kept_valid",
            Self::MarkedDue => "marked_due",
            Self::Revalidated => "revalidated",
            Self::RemainsDue => "remains_due",
            Self::ExactAlias => "exact_alias",
        }
    }
}

/// Configuration for declarative `FactorWarehouse` binding (`AF-107`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeclarativeWarehouseConfig {
    pub store_dir: PathBuf,
    pub asset_class: String,
    pub is_val_max_date: Option<String>,
    pub fdr_method: String,
    pub fdr_alpha: f64,
    pub minimum_effect: f64,
    pub desired_power: f64,
    pub min_monotonicity: f64,
    pub min_coverage: f64,
    pub min_finite_ratio: f64,
    pub require_truncation_audit: bool,
    pub actor: String,
    pub family: String,
    pub groups: usize,
    pub ic_horizon: usize,
    #[serde(default = "default_ic_horizons")]
    pub ic_horizons: Vec<usize>,
    pub execution: String,
}

impl Default for DeclarativeWarehouseConfig {
    fn default() -> Self {
        Self {
            store_dir: PathBuf::new(),
            asset_class: "default".to_string(),
            is_val_max_date: None,
            fdr_method: "bh".to_string(),
            fdr_alpha: 0.05,
            minimum_effect: 0.02,
            desired_power: 0.80,
            min_monotonicity: 0.50,
            min_coverage: 0.50,
            min_finite_ratio: 0.80,
            require_truncation_audit: true,
            actor: "researcher".to_string(),
            family: "default".to_string(),
            groups: 5,
            ic_horizon: 5,
            ic_horizons: default_ic_horizons(),
            execution: "open".to_string(),
        }
    }
}

impl DeclarativeWarehouseConfig {
    pub fn validate(&self) -> Result<(), DeclarativeWarehouseError> {
        if self.store_dir.as_os_str().is_empty() {
            return Err(DeclarativeWarehouseError::InvalidInput(
                "FactorWarehouseConfig.store_dir must be a non-empty path (or set ALFARS_WAREHOUSE_DIR)"
                    .into(),
            ));
        }
        sanitize_asset_class(&self.asset_class)?;
        if let Some(ref d) = self.is_val_max_date {
            validate_iso_date(d, "is_val_max_date")?;
        }
        if !matches!(self.fdr_method.as_str(), "bh" | "by") {
            return Err(DeclarativeWarehouseError::InvalidInput(format!(
                "FactorWarehouseConfig.fdr_method must be 'bh' or 'by' (got {:?})",
                self.fdr_method
            )));
        }
        if !(self.fdr_alpha.is_finite() && self.fdr_alpha > 0.0 && self.fdr_alpha < 1.0) {
            return Err(DeclarativeWarehouseError::InvalidInput(format!(
                "FactorWarehouseConfig.fdr_alpha must be in (0, 1) (got {})",
                self.fdr_alpha
            )));
        }
        if !(self.minimum_effect.is_finite() && self.minimum_effect >= 0.0) {
            return Err(DeclarativeWarehouseError::InvalidInput(format!(
                "FactorWarehouseConfig.minimum_effect must be finite >= 0 (got {})",
                self.minimum_effect
            )));
        }
        if !(self.desired_power.is_finite() && self.desired_power > 0.0 && self.desired_power < 1.0)
        {
            return Err(DeclarativeWarehouseError::InvalidInput(format!(
                "FactorWarehouseConfig.desired_power must be in (0, 1) (got {})",
                self.desired_power
            )));
        }
        if !(self.min_monotonicity.is_finite()
            && self.min_monotonicity >= -1.0
            && self.min_monotonicity <= 1.0)
        {
            return Err(DeclarativeWarehouseError::InvalidInput(format!(
                "FactorWarehouseConfig.min_monotonicity must be in [-1, 1] (got {})",
                self.min_monotonicity
            )));
        }
        if !(self.min_coverage.is_finite() && (0.0..=1.0).contains(&self.min_coverage)) {
            return Err(DeclarativeWarehouseError::InvalidInput(format!(
                "FactorWarehouseConfig.min_coverage must be in [0, 1] (got {})",
                self.min_coverage
            )));
        }
        if !(self.min_finite_ratio.is_finite() && (0.0..=1.0).contains(&self.min_finite_ratio)) {
            return Err(DeclarativeWarehouseError::InvalidInput(format!(
                "FactorWarehouseConfig.min_finite_ratio must be in [0, 1] (got {})",
                self.min_finite_ratio
            )));
        }
        if self.actor.trim().is_empty() {
            return Err(DeclarativeWarehouseError::InvalidInput(
                "FactorWarehouseConfig.actor must be non-empty".into(),
            ));
        }
        if self.family.trim().is_empty() {
            return Err(DeclarativeWarehouseError::InvalidInput(
                "FactorWarehouseConfig.family must be non-empty".into(),
            ));
        }
        if self.groups < 2 {
            return Err(DeclarativeWarehouseError::InvalidInput(format!(
                "FactorWarehouseConfig.groups must be >= 2 (got {})",
                self.groups
            )));
        }
        if self.ic_horizon == 0 {
            return Err(DeclarativeWarehouseError::InvalidInput(
                "FactorWarehouseConfig.ic_horizon must be >= 1".into(),
            ));
        }
        if self.ic_horizons.is_empty() || self.ic_horizons.contains(&0) {
            return Err(DeclarativeWarehouseError::InvalidInput(
                "FactorWarehouseConfig.ic_horizons must be non-empty with all horizons >= 1".into(),
            ));
        }
        if !matches!(self.execution.as_str(), "open" | "vwap" | "close") {
            return Err(DeclarativeWarehouseError::InvalidInput(format!(
                "FactorWarehouseConfig.execution must be 'open', 'vwap', or 'close' (got {:?})",
                self.execution
            )));
        }
        Ok(())
    }

    #[must_use]
    pub fn policy_id(&self, family_id: &str) -> String {
        let payload = format!(
            "policy:v1|{}|{}|{:.8}|{:.8}|{:.8}|{:.8}|{:.8}|{:.8}|{}",
            family_id,
            self.fdr_method,
            self.fdr_alpha,
            self.minimum_effect,
            self.desired_power,
            self.min_monotonicity,
            self.min_coverage,
            self.min_finite_ratio,
            self.require_truncation_audit
        );
        sha256_hex(&payload)
    }

    #[must_use]
    pub fn family_id(&self, family_alias: &str) -> String {
        let payload = format!("family:v1|{}|{}", self.asset_class, family_alias.trim());
        sha256_hex(&payload)
    }
}

/// Multi-horizon Train-only Rank IC decay statistics for a single holding horizon.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IcDecayHorizonStats {
    #[serde(default, with = "serde_f64_or_nan")]
    pub mean_ic: f64,
    #[serde(default, with = "serde_f64_or_nan")]
    pub ann_icir: f64,
    #[serde(default, with = "serde_f64_or_nan")]
    pub hac_t: f64,
    #[serde(default, with = "serde_f64_or_nan")]
    pub p_value: f64,
    #[serde(default, with = "serde_f64_or_nan")]
    pub win_rate: f64,
    pub days: usize,
}

/// Calendar-year Train-only primary-horizon Rank IC stability breakdown.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct YearlyIcStats {
    pub days: usize,
    #[serde(default, with = "serde_f64_or_nan")]
    pub mean_ic: f64,
    #[serde(default, with = "serde_f64_or_nan")]
    pub ann_icir: f64,
    #[serde(default, with = "serde_f64_or_nan")]
    pub win_rate: f64,
}

/// Per-quantile Train-only backtest summary (`bucket` is 1-indexed `1..=groups`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuantileBucketStats {
    pub bucket: usize,
    #[serde(default, with = "serde_f64_or_nan")]
    pub ann_return: f64,
    #[serde(default, with = "serde_f64_or_nan")]
    pub sharpe: f64,
    #[serde(default, with = "serde_f64_or_nan")]
    pub max_drawdown: f64,
    #[serde(default, with = "serde_f64_or_nan")]
    pub avg_daily_turnover: f64,
}

/// Persisted Train-only quantile backtest profile & curves (`dates <= eval_window.1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuantileProfilePayload {
    pub groups: usize,
    pub buckets: Vec<QuantileBucketStats>,
    pub dates: Vec<String>,
    pub cum_bucket_nav: Vec<Vec<f64>>,
    pub cum_rank_ic: Vec<f64>,
}

/// Nearest peer factor entry from the Train-only cross-sectional Spearman correlation matrix.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NearestPeerEntry {
    pub release_id: String,
    pub display_name: String,
    pub pillar: Option<String>,
    pub role: FactorRole,
    #[serde(default, with = "serde_f64_or_nan")]
    pub spearman_corr: f64,
}

/// Persisted Train-only distribution & yearly coverage summary (primarily for `role = "context"`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DistributionSummaryPayload {
    #[serde(default, with = "serde_opt_f64")]
    pub p05: Option<f64>,
    #[serde(default, with = "serde_opt_f64")]
    pub p25: Option<f64>,
    #[serde(default, with = "serde_opt_f64")]
    pub p50: Option<f64>,
    #[serde(default, with = "serde_opt_f64")]
    pub p75: Option<f64>,
    #[serde(default, with = "serde_opt_f64")]
    pub p95: Option<f64>,
    #[serde(default, with = "serde_opt_f64")]
    pub skew: Option<f64>,
    #[serde(default, with = "serde_opt_f64")]
    pub kurtosis: Option<f64>,
    #[serde(default)]
    pub yearly_coverage: BTreeMap<String, f64>,
}

/// Input specification for reserving or testing a factor in the declarative warehouse.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeclarativeCandidateInput {
    pub name: String,
    pub expression: String,
    pub universe: Option<String>,
    pub direction: String,
    pub role: FactorRole,
    pub tags: Vec<String>,
    pub market: String,
    pub supersedes: Option<String>,
    pub revision_reason: Option<String>,
    /// Optional pre-audited PIT truncation max abs diff (`0.0` = passed).
    #[serde(default, with = "serde_opt_f64")]
    pub truncation_max_diff: Option<f64>,
    /// Optional caller-provided Paper-vs-Live annualized return gap diagnostic.
    #[serde(default, with = "serde_opt_f64")]
    pub paper_vs_live_gap: Option<f64>,
    /// Optional caller-provided max absolute correlation against peer factors.
    #[serde(default, with = "serde_opt_f64")]
    pub max_peer_corr: Option<f64>,
    /// Optional research pillar / factor category metadata (`AF-112`).
    #[serde(default)]
    pub pillar: Option<String>,
    /// Optional economic hypothesis description (`AF-112`).
    #[serde(default)]
    pub hypothesis: Option<String>,
}

/// Reservation receipt returned by `DeclarativeFactorWarehouse::reserve`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeclarativeReservation {
    pub candidate_id: String,
    pub definition_id: String,
    pub release_id: String,
    pub factor_id: u64,
    pub existing_definition_alias: bool,
    pub role: FactorRole,
    pub canonical_ast_hash: String,
}

/// Stored synonym alias for a release.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeclarativeAliasRecord {
    pub candidate_id: String,
    pub release_id: String,
    pub name: String,
    pub expression: String,
    pub universe: String,
    pub direction: String,
    pub role: FactorRole,
    pub tags: Vec<String>,
    pub market: String,
    pub supersedes: Option<String>,
    pub revision_reason: Option<String>,
    #[serde(default)]
    pub pillar: Option<String>,
    #[serde(default)]
    pub hypothesis: Option<String>,
    pub registered_at_micros: u64,
}

/// Durable policy record per hypothesis family.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeclarativeFamilyPolicy {
    pub family_id: String,
    pub family_alias: String,
    pub policy_id: String,
    pub fdr_method: String,
    pub fdr_alpha: f64,
    pub minimum_effect: f64,
    pub desired_power: f64,
    pub min_monotonicity: f64,
    pub min_coverage: f64,
    pub min_finite_ratio: f64,
    pub require_truncation_audit: bool,
    pub actor: String,
    pub reason: String,
    pub updated_at_micros: u64,
}

/// Durable warehouse record / decision event for a single factor release.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeclarativeFactorRecord {
    pub release_id: String,
    pub definition_id: String,
    pub display_name: String,
    pub expression: String,
    pub canonical_ast_hash: String,
    pub universe: String,
    pub direction: String,
    pub role: FactorRole,
    pub asset_class: String,
    pub alias_count: usize,
    pub tags: Vec<String>,
    pub factor_id: u64,
    pub family_id: String,
    pub policy_id: String,
    pub cohort_id: Option<String>,
    pub attempt_id: Option<String>,
    pub warehouse_batch_id: String,
    pub decision_event_id: String,
    pub decision: String,
    pub admission_rejections: Vec<String>,
    pub lifecycle: DeclarativeLifecycle,
    pub freshness: DeclarativeFreshness,
    pub disposition: Option<DeclarativeDisposition>,
    pub eval_window: Option<(String, String)>,
    #[serde(default, with = "serde_opt_f64")]
    pub mean_ic: Option<f64>,
    #[serde(default, with = "serde_opt_f64")]
    pub hac_t: Option<f64>,
    #[serde(default, with = "serde_opt_f64")]
    pub raw_p_value: Option<f64>,
    #[serde(default, with = "serde_f64_or_nan")]
    pub effective_p_value: f64,
    #[serde(default, with = "serde_opt_f64")]
    pub adjusted_q_value: Option<f64>,
    #[serde(default, with = "serde_opt_f64")]
    pub observed_effect: Option<f64>,
    #[serde(default, with = "serde_f64_or_nan")]
    pub minimum_effect: f64,
    pub meets_minimum_effect: bool,
    #[serde(default, with = "serde_opt_f64")]
    pub monotonicity: Option<f64>,
    #[serde(default, with = "serde_opt_f64")]
    pub coverage: Option<f64>,
    #[serde(default, with = "serde_opt_f64")]
    pub finite_ratio: Option<f64>,
    #[serde(default, with = "serde_opt_f64")]
    pub truncation_max_diff: Option<f64>,
    #[serde(default, with = "serde_opt_f64")]
    pub paper_return_ann: Option<f64>,
    #[serde(default, with = "serde_opt_f64")]
    pub live_return_ann: Option<f64>,
    #[serde(default, with = "serde_opt_f64")]
    pub paper_vs_live_gap: Option<f64>,
    #[serde(default, with = "serde_opt_f64")]
    pub max_peer_corr: Option<f64>,
    pub power_status: Option<DeclarativePowerStatus>,
    pub out_of_sample_verdict: Option<DeclarativeOosVerdict>,
    pub m_cum: usize,
    pub actor: String,
    pub reason: String,
    pub event_sequence: u64,
    pub at_micros: u64,
    pub is_current: bool,
    /// Optional research pillar / factor category metadata (`AF-112`).
    #[serde(default)]
    pub pillar: Option<String>,
    /// Optional economic hypothesis description (`AF-112`).
    #[serde(default)]
    pub hypothesis: Option<String>,
    /// Multi-horizon Train-only Rank IC decay statistics (`AF-112`, `None` for `context`).
    #[serde(default)]
    pub ic_decay: Option<BTreeMap<usize, IcDecayHorizonStats>>,
    /// Average 1-day cross-sectional Spearman rank autocorrelation inside `eval_window` (`AF-112`).
    #[serde(default, with = "serde_opt_f64")]
    pub rank_autocorr: Option<f64>,
    /// Calendar-year Train-only primary-horizon Rank IC breakdown (`AF-112`, `None` for `context`).
    #[serde(default)]
    pub yearly_ic: Option<BTreeMap<String, YearlyIcStats>>,
    /// Persisted Train-only quantile profile & curves strictly `<= eval_window.1` (`AF-112`, `None` for `context`).
    #[serde(default)]
    pub quantile_profile: Option<QuantileProfilePayload>,
    /// Top-8 nearest admitted peers sorted by descending `|spearman_corr|` (`AF-112`).
    #[serde(default)]
    pub nearest_peers: Vec<NearestPeerEntry>,
    /// Train-only distribution & yearly coverage summary (`AF-112`, populated for `context`).
    #[serde(default)]
    pub distribution_summary: Option<DistributionSummaryPayload>,
}

/// Paginated list response from `DeclarativeFactorWarehouse::list`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeclarativeFactorPage {
    pub records: Vec<DeclarativeFactorRecord>,
    pub next_after_release_id: Option<String>,
    pub m_cum: usize,
    pub asset_class: String,
}

/// Decision history response from `DeclarativeFactorWarehouse::history`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeclarativeFactorHistory {
    pub release_id: String,
    pub records: Vec<DeclarativeFactorRecord>,
    pub current: DeclarativeFactorRecord,
    pub next_event_id: Option<String>,
}

/// Batch test / policy revision report from `DeclarativeFactorWarehouse::revise_policy` or batch runners.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeclarativeFactorBatchReport {
    pub family_id: String,
    pub policy_id: String,
    pub trigger: String,
    pub cohort_id: Option<String>,
    pub warehouse_batch_id: String,
    pub eval_window: Option<(String, String)>,
    pub m_cum: usize,
    pub entries: Vec<DeclarativeFactorRecord>,
    pub lifecycle_updates: Vec<DeclarativeFactorRecord>,
    pub decision_event_ids: Vec<String>,
}

/// Read-only overview summary for a single `(store_dir, asset_class)` warehouse (`AF-111`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeclarativeWarehouseSummary {
    pub asset_class: String,
    pub is_val_max_date: Option<String>,
    pub active_policies: Vec<DeclarativeFamilyPolicy>,
    pub m_cum: usize,
    pub admitted_alpha_count: usize,
    pub admitted_context_count: usize,
    pub graveyard_count: usize,
    pub total_releases: usize,
    pub last_updated_micros: u64,
    pub last_updated_iso: Option<String>,
}

/// Filtered read-only view of the persisted pairwise Spearman correlation matrix (`AF-111`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PersistedCorrMatrixView {
    pub release_ids: Vec<String>,
    pub display_names: Vec<String>,
    pub pillars: Vec<Option<String>>,
    pub roles: Vec<FactorRole>,
    #[serde(default, with = "serde_matrix_f64")]
    pub matrix: Vec<Vec<f64>>,
    #[serde(default)]
    pub n_obs: Vec<Vec<usize>>,
    pub method: String,
    pub computed_window: Option<(String, String)>,
    #[serde(default, with = "serde_f64_or_nan")]
    pub max_abs_offdiag: f64,
}

/// Persisted pairwise Spearman correlation snapshot stored inside [`DeclarativeWarehouseState`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PersistedCorrSnapshot {
    pub release_ids: Vec<String>,
    pub display_names: Vec<String>,
    pub pillars: Vec<Option<String>>,
    pub roles: Vec<FactorRole>,
    pub statuses: Vec<DeclarativeLifecycle>,
    #[serde(default, with = "serde_matrix_f64")]
    pub matrix: Vec<Vec<f64>>,
    #[serde(default)]
    pub n_obs: Vec<Vec<usize>>,
    pub computed_window: Option<(String, String)>,
    pub updated_at_micros: u64,
}

/// Durable persisted attempt kept for honest cross-session `M_cum` and `revise_policy`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AlphaAttemptRecord {
    pub attempt_id: String,
    pub release_id: String,
    pub definition_id: String,
    pub canonical_ast_hash: String,
    #[serde(default)]
    pub universe: String,
    pub family_id: String,
    pub eval_window: (String, String),
    #[serde(default, with = "serde_f64_or_nan")]
    pub effective_p_value: f64,
    #[serde(default, with = "serde_opt_f64")]
    pub raw_p_value: Option<f64>,
    #[serde(default, with = "serde_opt_f64")]
    pub mean_ic: Option<f64>,
    #[serde(default, with = "serde_opt_f64")]
    pub std_rank_ic: Option<f64>,
    #[serde(default)]
    pub scored_days: Option<usize>,
    #[serde(default, with = "serde_opt_f64")]
    pub hac_t: Option<f64>,
    #[serde(default, with = "serde_opt_f64")]
    pub monotonicity: Option<f64>,
    #[serde(default, with = "serde_opt_f64")]
    pub coverage: Option<f64>,
    #[serde(default, with = "serde_opt_f64")]
    pub finite_ratio: Option<f64>,
    #[serde(default, with = "serde_opt_f64")]
    pub truncation_max_diff: Option<f64>,
    #[serde(default, with = "serde_opt_f64")]
    pub paper_return_ann: Option<f64>,
    #[serde(default, with = "serde_opt_f64")]
    pub live_return_ann: Option<f64>,
    #[serde(default, with = "serde_opt_f64")]
    pub paper_vs_live_gap: Option<f64>,
    #[serde(default, with = "serde_opt_f64")]
    pub max_peer_corr: Option<f64>,
    pub power_status: DeclarativePowerStatus,
    pub out_of_sample_verdict: DeclarativeOosVerdict,
    pub evaluation_failed: bool,
    pub recorded_at_micros: u64,
}

impl AlphaAttemptRecord {
    #[must_use]
    pub fn hypothesis_key(&self) -> String {
        format!(
            "{}|{}|{}|{}",
            self.eval_window.0, self.eval_window.1, self.universe, self.canonical_ast_hash
        )
    }

    #[must_use]
    fn ledger_match_key(&self) -> String {
        format!(
            "{}|{}|{}",
            self.eval_window.0, self.eval_window.1, self.canonical_ast_hash
        )
    }
}

/// On-disk atomic JSON state for one `(store_dir, asset_class)` declarative factor warehouse.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeclarativeWarehouseState {
    pub schema_version: u32,
    pub asset_class: String,
    pub next_factor_id: u64,
    pub next_event_seq: u64,
    pub policies: BTreeMap<String, DeclarativeFamilyPolicy>,
    /// `release_id -> current DeclarativeFactorRecord`
    pub current: BTreeMap<String, DeclarativeFactorRecord>,
    /// `release_id -> chronological Vec<DeclarativeFactorRecord>`
    pub history: BTreeMap<String, Vec<DeclarativeFactorRecord>>,
    /// `release_id -> Vec<DeclarativeAliasRecord>`
    pub aliases: BTreeMap<String, Vec<DeclarativeAliasRecord>>,
    /// `(definition_id, universe) -> release_id` for latest revision lookup
    pub def_universe_to_release: BTreeMap<String, String>,
    /// All alpha hypothesis attempts (accepted + graveyard-rejected) for honest `M_cum` & `revise_policy`.
    pub alpha_attempts: Vec<AlphaAttemptRecord>,
    /// External TrialLedger alpha trials observed by this warehouse (`"{start}|{end}|{ast_hash}" -> p_value`),
    /// retained across sessions so `revise_policy` and `list()` can never shrink `M_cum`.
    #[serde(default)]
    pub external_ledger_trials: BTreeMap<String, f64>,
    /// Set of `"{definition_id}|{eval_window.0}|{eval_window.1}"` keys already tested for anti-snooping.
    pub tested_windows: BTreeSet<String>,
    /// Persisted Train/Val OOS firewall ceiling (`AF-111`/`AF-112`).
    #[serde(default)]
    pub is_val_max_date: Option<String>,
    /// Last atomic mutation timestamp in epoch microseconds (`AF-111`/`AF-112`).
    #[serde(default)]
    pub last_updated_micros: u64,
    /// Persisted Train-only pairwise Spearman correlation matrix snapshot (`AF-111`/`AF-112`).
    #[serde(default)]
    pub corr_snapshot: Option<PersistedCorrSnapshot>,
}

impl DeclarativeWarehouseState {
    fn empty(asset_class: &str) -> Self {
        Self {
            schema_version: WAREHOUSE_SCHEMA_VERSION,
            asset_class: asset_class.to_string(),
            next_factor_id: 1,
            next_event_seq: 1,
            policies: BTreeMap::new(),
            current: BTreeMap::new(),
            history: BTreeMap::new(),
            aliases: BTreeMap::new(),
            def_universe_to_release: BTreeMap::new(),
            alpha_attempts: Vec::new(),
            external_ledger_trials: BTreeMap::new(),
            tested_windows: BTreeSet::new(),
            is_val_max_date: None,
            last_updated_micros: 0,
            corr_snapshot: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FileStamp {
    mtime_nanos: Option<u128>,
    file_len: u64,
    #[cfg(unix)]
    ino: u64,
}

fn read_file_stamp(path: &Path) -> Result<FileStamp, DeclarativeWarehouseError> {
    let meta = fs::metadata(path).map_err(|e| {
        DeclarativeWarehouseError::Storage(format!(
            "declarative FactorWarehouse metadata failed ({}): {e}",
            path.display()
        ))
    })?;
    let mtime_nanos = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos());
    #[cfg(unix)]
    let ino = {
        use std::os::unix::fs::MetadataExt;
        meta.ino()
    };
    Ok(FileStamp {
        mtime_nanos,
        file_len: meta.len(),
        #[cfg(unix)]
        ino,
    })
}

struct CachedWarehouseState {
    stamp: FileStamp,
    state: DeclarativeWarehouseState,
}

fn config_from_persisted_state(
    store_dir: PathBuf,
    asset_class: &str,
    state: &DeclarativeWarehouseState,
) -> DeclarativeWarehouseConfig {
    let mut cfg = DeclarativeWarehouseConfig {
        store_dir,
        asset_class: if state.asset_class.trim().is_empty() {
            asset_class.trim().to_string()
        } else {
            state.asset_class.clone()
        },
        is_val_max_date: state.is_val_max_date.clone(),
        ..Default::default()
    };
    if let Some(latest_policy) = state.policies.values().max_by_key(|p| p.updated_at_micros) {
        cfg.fdr_method = latest_policy.fdr_method.clone();
        cfg.fdr_alpha = latest_policy.fdr_alpha;
        cfg.minimum_effect = latest_policy.minimum_effect;
        cfg.desired_power = latest_policy.desired_power;
        cfg.min_monotonicity = latest_policy.min_monotonicity;
        cfg.min_coverage = latest_policy.min_coverage;
        cfg.min_finite_ratio = latest_policy.min_finite_ratio;
        cfg.require_truncation_audit = latest_policy.require_truncation_audit;
        cfg.actor = latest_policy.actor.clone();
        cfg.family = latest_policy.family_alias.clone();
    }
    cfg
}

struct KeptCorrEntry {
    orig_idx: usize,
    release_id: String,
    display_name: String,
    pillar: Option<String>,
    role: FactorRole,
}

/// Filter a persisted correlation snapshot by optional `role` and `status_filter`,
/// refreshing metadata from `state.current` and returning `None` if `< 2` factors match.
fn filter_corr_snapshot(
    snap: &PersistedCorrSnapshot,
    current: &BTreeMap<String, DeclarativeFactorRecord>,
    role: Option<FactorRole>,
    status_filter: Option<DeclarativeLifecycle>,
) -> Option<PersistedCorrMatrixView> {
    let mut kept: Vec<KeptCorrEntry> = Vec::new();
    for (idx, rel_id) in snap.release_ids.iter().enumerate() {
        let (disp, pillar, eff_role, eff_status) = if let Some(rec) = current.get(rel_id) {
            (
                rec.display_name.clone(),
                rec.pillar.clone(),
                rec.role,
                rec.lifecycle,
            )
        } else {
            let disp = snap
                .display_names
                .get(idx)
                .cloned()
                .unwrap_or_else(|| rel_id.clone());
            let pillar = snap.pillars.get(idx).cloned().flatten();
            let eff_role = snap.roles.get(idx).copied().unwrap_or(FactorRole::Alpha);
            let eff_status = snap
                .statuses
                .get(idx)
                .copied()
                .unwrap_or(DeclarativeLifecycle::Candidate);
            (disp, pillar, eff_role, eff_status)
        };

        if let Some(req_role) = role
            && eff_role != req_role
        {
            continue;
        }
        if let Some(req_status) = status_filter
            && eff_status != req_status
        {
            continue;
        }
        kept.push(KeptCorrEntry {
            orig_idx: idx,
            release_id: rel_id.clone(),
            display_name: disp,
            pillar,
            role: eff_role,
        });
    }

    let k = kept.len();
    if k < 2 {
        return None;
    }

    let mut release_ids = Vec::with_capacity(k);
    let mut display_names = Vec::with_capacity(k);
    let mut pillars = Vec::with_capacity(k);
    let mut roles = Vec::with_capacity(k);
    let mut orig_indices = Vec::with_capacity(k);
    for entry in kept {
        orig_indices.push(entry.orig_idx);
        release_ids.push(entry.release_id);
        display_names.push(entry.display_name);
        pillars.push(entry.pillar);
        roles.push(entry.role);
    }

    let mut matrix = Vec::with_capacity(k);
    let mut n_obs = Vec::with_capacity(k);
    let mut max_abs_offdiag = f64::NAN;

    for (i, &oi) in orig_indices.iter().enumerate() {
        let mut row_v = Vec::with_capacity(k);
        let mut row_n = Vec::with_capacity(k);
        for (j, &oj) in orig_indices.iter().enumerate() {
            let v = snap
                .matrix
                .get(oi)
                .and_then(|r| r.get(oj))
                .copied()
                .unwrap_or(f64::NAN);
            let n = snap
                .n_obs
                .get(oi)
                .and_then(|r| r.get(oj))
                .copied()
                .unwrap_or(0);
            if i != j && v.is_finite() {
                let abs_v = v.abs();
                if max_abs_offdiag.is_nan() || abs_v > max_abs_offdiag {
                    max_abs_offdiag = abs_v;
                }
            }
            row_v.push(v);
            row_n.push(n);
        }
        matrix.push(row_v);
        n_obs.push(row_n);
    }

    Some(PersistedCorrMatrixView {
        release_ids,
        display_names,
        pillars,
        roles,
        matrix,
        n_obs,
        method: "spearman".to_string(),
        computed_window: snap.computed_window.clone(),
        max_abs_offdiag,
    })
}

/// Canonicalize an expression via clean core `alfars-expr`, rejecting any lookahead label-only ops.
fn canonicalize_candidate(
    input: &DeclarativeCandidateInput,
) -> Result<(String, String, String, String, Vec<String>), DeclarativeWarehouseError> {
    let name = input.name.trim();
    let expr = input.expression.trim();
    if name.is_empty() || expr.is_empty() {
        return Err(DeclarativeWarehouseError::InvalidInput(
            "FactorCandidate name and expression must be non-empty".into(),
        ));
    }
    if !matches!(input.direction.as_str(), "long" | "reverse") {
        return Err(DeclarativeWarehouseError::InvalidInput(format!(
            "FactorCandidate direction must be 'long' or 'reverse' (got {:?})",
            input.direction
        )));
    }
    if let Err(err) = alfars_expr::parser::reject_label_only_ops(expr) {
        return Err(match err {
            FactorError::ContractViolation { detail } => {
                DeclarativeWarehouseError::Lookahead(detail)
            }
            other => DeclarativeWarehouseError::InvalidInput(format!(
                "factor expression {name:?} causal check failed: {other:?}"
            )),
        });
    }
    let operators = OperatorRegistry::platform();
    let checked = parse_checked_program(expr, &operators).map_err(|e| {
        DeclarativeWarehouseError::InvalidInput(format!(
            "factor expression {name:?} parse failed: {e:?}"
        ))
    })?;
    let canonical_expr = checked.normalized().canonical();
    let ast_hash = checked.normalized().key().0.clone();
    let universe = input
        .universe
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("default")
        .to_string();
    let mut tags: Vec<String> = input
        .tags
        .iter()
        .map(|t| t.trim().to_string())
        .filter(|t| !t.is_empty())
        .collect();
    tags.sort();
    tags.dedup();
    Ok((
        canonical_expr,
        ast_hash,
        universe,
        input.direction.clone(),
        tags,
    ))
}

/// Thread-safe handle to a passive declarative `FactorWarehouse` enforcing
/// physical [`WarehouseMode::ResearchRw`] / [`WarehouseMode::ProductionRo`] isolation.
pub struct DeclarativeFactorWarehouse {
    config: DeclarativeWarehouseConfig,
    sanitized_asset: String,
    mode: WarehouseMode,
    state_lock: Mutex<Option<CachedWarehouseState>>,
}

impl DeclarativeFactorWarehouse {
    /// Construct and validate a read-write (`WarehouseMode::ResearchRw`) declarative catalog handle.
    pub fn new(config: DeclarativeWarehouseConfig) -> Result<Self, DeclarativeWarehouseError> {
        config.validate()?;
        let sanitized_asset = sanitize_asset_class(&config.asset_class)?;
        Ok(Self {
            config,
            sanitized_asset,
            mode: WarehouseMode::ResearchRw,
            state_lock: Mutex::new(None),
        })
    }

    /// Open an existing declarative catalog strictly in `WarehouseMode::ProductionRo` (`AF-111`).
    ///
    /// Requires zero market-data dependencies and fails closed if `store_dir`
    /// or `<store_dir>/<asset_class>/factor_warehouse_v1.json` does not exist.
    pub fn open_readonly(
        store_dir: PathBuf,
        asset_class: &str,
    ) -> Result<Self, DeclarativeWarehouseError> {
        if store_dir.as_os_str().is_empty() || !store_dir.exists() {
            return Err(DeclarativeWarehouseError::NotFound(format!(
                "FactorWarehouse store_dir does not exist (not found): {}",
                store_dir.display()
            )));
        }
        if !store_dir.is_dir() {
            return Err(DeclarativeWarehouseError::InvalidInput(format!(
                "FactorWarehouse store_dir is not a directory: {}",
                store_dir.display()
            )));
        }
        let sanitized_asset = sanitize_asset_class(asset_class)?;
        let state_path = store_dir.join(&sanitized_asset).join(WAREHOUSE_FILE_NAME);
        if !state_path.exists() || !state_path.is_file() {
            return Err(DeclarativeWarehouseError::NotFound(format!(
                "FactorWarehouse asset_class {asset_class:?} not found (state file does not exist: {})",
                state_path.display()
            )));
        }
        let stamp = read_file_stamp(&state_path)?;
        let state = Self::parse_state_file(&state_path)?;
        let config = config_from_persisted_state(store_dir, asset_class, &state);
        Ok(Self {
            config,
            sanitized_asset,
            mode: WarehouseMode::ProductionRo,
            state_lock: Mutex::new(Some(CachedWarehouseState { stamp, state })),
        })
    }

    /// Discover sorted asset-class subdirectories under `store_dir` containing a persisted
    /// `factor_warehouse_v1.json` warehouse (`AF-111`). Fails closed if `store_dir` is missing.
    pub fn list_asset_classes(store_dir: &Path) -> Result<Vec<String>, DeclarativeWarehouseError> {
        if store_dir.as_os_str().is_empty() || !store_dir.exists() {
            return Err(DeclarativeWarehouseError::NotFound(format!(
                "FactorWarehouse store_dir does not exist (not found): {}",
                store_dir.display()
            )));
        }
        if !store_dir.is_dir() {
            return Err(DeclarativeWarehouseError::InvalidInput(format!(
                "FactorWarehouse store_dir is not a directory: {}",
                store_dir.display()
            )));
        }
        let entries = fs::read_dir(store_dir).map_err(|e| {
            DeclarativeWarehouseError::Storage(format!(
                "FactorWarehouse list_asset_classes read_dir failed ({}): {e}",
                store_dir.display()
            ))
        })?;
        let mut assets = Vec::new();
        for entry_res in entries {
            let entry = entry_res.map_err(|e| {
                DeclarativeWarehouseError::Storage(format!(
                    "FactorWarehouse list_asset_classes entry failed ({}): {e}",
                    store_dir.display()
                ))
            })?;
            let path = entry.path();
            if path.is_dir() && path.join(WAREHOUSE_FILE_NAME).is_file() {
                let fname = entry.file_name();
                if let Some(name) = fname.to_str()
                    && !name.is_empty()
                {
                    assets.push(name.to_string());
                }
            }
        }
        assets.sort();
        Ok(assets)
    }

    /// Active warehouse isolation mode (`ResearchRw` or `ProductionRo`).
    #[must_use]
    pub fn mode(&self) -> WarehouseMode {
        self.mode
    }

    /// Returns `true` when this handle was opened via `open_readonly` (`ProductionRo`).
    #[must_use]
    pub fn is_read_only(&self) -> bool {
        self.mode.is_read_only()
    }

    #[must_use]
    pub fn config(&self) -> &DeclarativeWarehouseConfig {
        &self.config
    }

    fn ensure_writable(&self) -> Result<(), DeclarativeWarehouseError> {
        if self.mode.is_read_only() {
            return Err(DeclarativeWarehouseError::ReadOnlyViolation(
                "FactorWarehouse opened in read-only mode; mutations are forbidden".into(),
            ));
        }
        Ok(())
    }

    fn state_path(&self) -> PathBuf {
        self.config
            .store_dir
            .join(&self.sanitized_asset)
            .join(WAREHOUSE_FILE_NAME)
    }

    fn parse_state_file(
        path: &Path,
    ) -> Result<DeclarativeWarehouseState, DeclarativeWarehouseError> {
        let raw = fs::read_to_string(path).map_err(|e| {
            DeclarativeWarehouseError::Storage(format!(
                "declarative FactorWarehouse read failed ({}): {e}",
                path.display()
            ))
        })?;
        let state: DeclarativeWarehouseState = serde_json::from_str(&raw).map_err(|e| {
            DeclarativeWarehouseError::Storage(format!(
                "declarative FactorWarehouse JSON parse failed ({}): {e}",
                path.display()
            ))
        })?;
        if state.schema_version != 1 && state.schema_version != WAREHOUSE_SCHEMA_VERSION {
            return Err(DeclarativeWarehouseError::Storage(format!(
                "unsupported declarative FactorWarehouse schema_version {} (expected 1 or {WAREHOUSE_SCHEMA_VERSION})",
                state.schema_version
            )));
        }
        Ok(state)
    }

    fn load_state_cached(
        &self,
        cache_slot: &mut Option<CachedWarehouseState>,
    ) -> Result<(DeclarativeWarehouseState, bool), DeclarativeWarehouseError> {
        let path = self.state_path();
        if !path.exists() {
            if self.mode.is_read_only() {
                return Err(DeclarativeWarehouseError::NotFound(format!(
                    "declarative FactorWarehouse state file not found ({})",
                    path.display()
                )));
            }
            let was_cached = cache_slot.take().is_some();
            return Ok((
                DeclarativeWarehouseState::empty(&self.config.asset_class),
                was_cached,
            ));
        }
        let stamp = read_file_stamp(&path)?;
        if let Some(cached) = cache_slot.as_ref()
            && cached.stamp == stamp
        {
            return Ok((cached.state.clone(), false));
        }
        let state = Self::parse_state_file(&path)?;
        *cache_slot = Some(CachedWarehouseState {
            stamp,
            state: state.clone(),
        });
        Ok((state, true))
    }

    /// Check underlying state-file metadata and reload from disk if modified (`AF-111`).
    ///
    /// Returns `Ok(true)` if fresh state was loaded from disk, `Ok(false)` if unchanged.
    pub fn reload(&self) -> Result<bool, DeclarativeWarehouseError> {
        let mut cache_slot = self.state_lock.lock().map_err(|_| {
            DeclarativeWarehouseError::Storage("declarative FactorWarehouse lock poisoned".into())
        })?;
        let (_state, reloaded) = self.load_state_cached(&mut cache_slot)?;
        Ok(reloaded)
    }

    fn save_state_atomic(
        &self,
        state: &mut DeclarativeWarehouseState,
        cache_slot: &mut Option<CachedWarehouseState>,
    ) -> Result<(), DeclarativeWarehouseError> {
        self.ensure_writable()?;
        state.schema_version = WAREHOUSE_SCHEMA_VERSION;
        state.last_updated_micros = now_micros();
        if self.config.is_val_max_date.is_some() {
            state.is_val_max_date = self.config.is_val_max_date.clone();
        }
        let path = self.state_path();
        let encoded = serde_json::to_vec_pretty(state).map_err(|e| {
            DeclarativeWarehouseError::Storage(format!(
                "declarative FactorWarehouse encode failed: {e}"
            ))
        })?;
        let options = AtomicWriteOptions {
            create_parents: true,
            unix_mode: Some(0o600),
            sync_parent: true,
        };
        write_bytes_atomic(&path, &encoded, &options).map_err(|e| {
            DeclarativeWarehouseError::Storage(format!(
                "declarative FactorWarehouse atomic save failed ({}): {e}",
                path.display()
            ))
        })?;
        *cache_slot = read_file_stamp(&path)
            .ok()
            .map(|stamp| CachedWarehouseState {
                stamp,
                state: state.clone(),
            });
        Ok(())
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Derives canonical definition, release, and candidate SHA-256 IDs from normalized inputs"
    )]
    fn derive_ids(
        &self,
        ast_hash: &str,
        direction: &str,
        role: FactorRole,
        universe: &str,
        revision: u32,
        name: &str,
        tags: &[String],
    ) -> (String, String, String) {
        let def_id = sha256_hex(&format!(
            "def:v1|{}|{}|{}",
            ast_hash,
            direction,
            role.as_str()
        ));
        let rel_id = sha256_hex(&format!(
            "rel:v1|{}|{}|{}|{}",
            def_id, universe, self.config.asset_class, revision
        ));
        let cand_id = sha256_hex(&format!(
            "cand:v1|{}|{}|{}",
            rel_id,
            name.trim(),
            tags.join(",")
        ));
        (def_id, rel_id, cand_id)
    }

    /// Load a cloned snapshot of the current persisted state without holding the internal
    /// mutex across external market evaluation (consumed by `alfars-lab` batch runners).
    pub fn load_state_snapshot(
        &self,
    ) -> Result<DeclarativeWarehouseState, DeclarativeWarehouseError> {
        let mut cache_slot = self.state_lock.lock().map_err(|_| {
            DeclarativeWarehouseError::Storage("declarative FactorWarehouse lock poisoned".into())
        })?;
        let (state, _) = self.load_state_cached(&mut cache_slot)?;
        Ok(state)
    }

    /// Reserve a candidate inside a caller-owned transactional [`DeclarativeWarehouseState`].
    ///
    /// Rejects `ProductionRo` handles fail-closed.
    pub fn reserve_in_state(
        &self,
        state: &mut DeclarativeWarehouseState,
        input: &DeclarativeCandidateInput,
    ) -> Result<DeclarativeReservation, DeclarativeWarehouseError> {
        self.ensure_writable()?;
        let (_canonical_expr, ast_hash, universe, direction, tags) = canonicalize_candidate(input)?;
        let revision = if let Some(ref sup) = input.supersedes {
            if let Some(prev) = state.current.get(sup) {
                let prev_count = state.history.get(&prev.release_id).map_or(1, Vec::len);
                u32::try_from(prev_count.saturating_add(1)).unwrap_or(2)
            } else {
                return Err(DeclarativeWarehouseError::NotFound(format!(
                    "factor supersedes release_id {sup:?} not found in warehouse"
                )));
            }
        } else {
            1
        };

        let (def_id, rel_id, cand_id) = self.derive_ids(
            &ast_hash,
            &direction,
            input.role,
            &universe,
            revision,
            &input.name,
            &tags,
        );
        let lookup_key = format!("{def_id}|{universe}");
        let existing_release = state.def_universe_to_release.get(&lookup_key).cloned();

        let norm_pillar = normalize_opt_text(&input.pillar);
        let norm_hypothesis = normalize_opt_text(&input.hypothesis);

        if let Some(existing_rel_id) = existing_release
            && input.supersedes.is_none()
            && let Some(rec) = state.current.get_mut(&existing_rel_id)
        {
            if rec.pillar.is_none() && norm_pillar.is_some() {
                rec.pillar = norm_pillar.clone();
            }
            if rec.hypothesis.is_none() && norm_hypothesis.is_some() {
                rec.hypothesis = norm_hypothesis.clone();
            }
            let alias_list = state.aliases.entry(existing_rel_id.clone()).or_default();
            let already_alias = alias_list
                .iter()
                .any(|a| a.candidate_id == cand_id || a.name == input.name.trim());
            if !already_alias {
                alias_list.push(DeclarativeAliasRecord {
                    candidate_id: cand_id.clone(),
                    release_id: existing_rel_id.clone(),
                    name: input.name.trim().to_string(),
                    expression: input.expression.trim().to_string(),
                    universe: universe.clone(),
                    direction: direction.clone(),
                    role: input.role,
                    tags: tags.clone(),
                    market: input.market.clone(),
                    supersedes: input.supersedes.clone(),
                    revision_reason: input.revision_reason.clone(),
                    pillar: norm_pillar,
                    hypothesis: norm_hypothesis,
                    registered_at_micros: now_micros(),
                });
                rec.alias_count = alias_list.len();
            }
            return Ok(DeclarativeReservation {
                candidate_id: cand_id,
                definition_id: def_id,
                release_id: existing_rel_id,
                factor_id: rec.factor_id,
                existing_definition_alias: true,
                role: input.role,
                canonical_ast_hash: ast_hash,
            });
        }

        let factor_id = state.next_factor_id;
        state.next_factor_id = state.next_factor_id.saturating_add(1);
        let event_seq = state.next_event_seq;
        state.next_event_seq = state.next_event_seq.saturating_add(1);
        let at = now_micros();
        let family_id = self.config.family_id(&self.config.family);
        let policy_id = self.config.policy_id(&family_id);
        let batch_id = sha256_hex(&format!("reserve-batch|{}|{}", rel_id, event_seq));
        let event_id = sha256_hex(&format!("event|{}|{}|reserve", rel_id, event_seq));

        let alias_entry = DeclarativeAliasRecord {
            candidate_id: cand_id.clone(),
            release_id: rel_id.clone(),
            name: input.name.trim().to_string(),
            expression: input.expression.trim().to_string(),
            universe: universe.clone(),
            direction: direction.clone(),
            role: input.role,
            tags: tags.clone(),
            market: input.market.clone(),
            supersedes: input.supersedes.clone(),
            revision_reason: input.revision_reason.clone(),
            pillar: norm_pillar.clone(),
            hypothesis: norm_hypothesis.clone(),
            registered_at_micros: at,
        };
        state.aliases.insert(rel_id.clone(), vec![alias_entry]);

        let m_cum = count_unique_alpha_attempts(
            &state.alpha_attempts,
            &state.external_ledger_trials,
            &family_id,
        );
        let record = DeclarativeFactorRecord {
            release_id: rel_id.clone(),
            definition_id: def_id.clone(),
            display_name: input.name.trim().to_string(),
            expression: input.expression.trim().to_string(),
            canonical_ast_hash: ast_hash.clone(),
            universe: universe.clone(),
            direction,
            role: input.role,
            asset_class: self.config.asset_class.clone(),
            alias_count: 1,
            tags,
            factor_id,
            family_id,
            policy_id,
            cohort_id: None,
            attempt_id: None,
            warehouse_batch_id: batch_id,
            decision_event_id: event_id,
            decision: "reserve".to_string(),
            admission_rejections: Vec::new(),
            lifecycle: DeclarativeLifecycle::Candidate,
            freshness: DeclarativeFreshness::Due,
            disposition: None,
            eval_window: None,
            mean_ic: None,
            hac_t: None,
            raw_p_value: None,
            effective_p_value: 1.0,
            adjusted_q_value: None,
            observed_effect: None,
            minimum_effect: self.config.minimum_effect,
            meets_minimum_effect: false,
            monotonicity: None,
            coverage: None,
            finite_ratio: None,
            truncation_max_diff: input.truncation_max_diff,
            paper_return_ann: None,
            live_return_ann: None,
            paper_vs_live_gap: if input.role == FactorRole::Context {
                None
            } else {
                input.paper_vs_live_gap
            },
            max_peer_corr: input.max_peer_corr,
            power_status: None,
            out_of_sample_verdict: None,
            m_cum,
            actor: self.config.actor.clone(),
            reason: "reserve candidate".to_string(),
            event_sequence: event_seq,
            at_micros: at,
            is_current: true,
            pillar: norm_pillar,
            hypothesis: norm_hypothesis,
            ic_decay: None,
            rank_autocorr: None,
            yearly_ic: None,
            quantile_profile: None,
            nearest_peers: Vec::new(),
            distribution_summary: None,
        };

        state
            .def_universe_to_release
            .insert(lookup_key, rel_id.clone());
        state.current.insert(rel_id.clone(), record.clone());
        state
            .history
            .entry(rel_id.clone())
            .or_default()
            .push(record);

        Ok(DeclarativeReservation {
            candidate_id: cand_id,
            definition_id: def_id,
            release_id: rel_id,
            factor_id,
            existing_definition_alias: false,
            role: input.role,
            canonical_ast_hash: ast_hash,
        })
    }

    /// Atomically persist a caller-updated [`DeclarativeWarehouseState`] via L1
    /// `write_bytes_atomic` and refresh the in-memory stamp cache. Rejects `ProductionRo`.
    pub fn commit_state_atomic(
        &self,
        state: &mut DeclarativeWarehouseState,
    ) -> Result<(), DeclarativeWarehouseError> {
        self.ensure_writable()?;
        let mut cache_slot = self.state_lock.lock().map_err(|_| {
            DeclarativeWarehouseError::Storage("declarative FactorWarehouse lock poisoned".into())
        })?;
        self.save_state_atomic(state, &mut cache_slot)
    }

    /// Reserve a factor candidate (performing canonical AST synonym deduplication).
    ///
    /// Rejects `ProductionRo` handles fail-closed before touching the lock or disk.
    pub fn reserve(
        &self,
        input: &DeclarativeCandidateInput,
    ) -> Result<DeclarativeReservation, DeclarativeWarehouseError> {
        self.ensure_writable()?;
        let mut cache_slot = self.state_lock.lock().map_err(|_| {
            DeclarativeWarehouseError::Storage("declarative FactorWarehouse lock poisoned".into())
        })?;
        let (mut state, _) = self.load_state_cached(&mut cache_slot)?;
        let res = self.reserve_in_state(&mut state, input)?;
        self.save_state_atomic(&mut state, &mut cache_slot)?;
        Ok(res)
    }

    /// Retrieve current record for `release_id`.
    pub fn get(
        &self,
        release_id: &str,
    ) -> Result<DeclarativeFactorRecord, DeclarativeWarehouseError> {
        let mut cache_slot = self.state_lock.lock().map_err(|_| {
            DeclarativeWarehouseError::Storage("declarative FactorWarehouse lock poisoned".into())
        })?;
        let (state, _) = self.load_state_cached(&mut cache_slot)?;
        state.current.get(release_id).cloned().ok_or_else(|| {
            DeclarativeWarehouseError::NotFound(format!(
                "factor release_id {release_id:?} not found in declarative FactorWarehouse"
            ))
        })
    }

    fn build_history(
        state: &DeclarativeWarehouseState,
        release_id: &str,
        after_event_id: Option<&str>,
        limit: usize,
    ) -> Result<DeclarativeFactorHistory, DeclarativeWarehouseError> {
        let current = state.current.get(release_id).cloned().ok_or_else(|| {
            DeclarativeWarehouseError::NotFound(format!(
                "factor release_id {release_id:?} not found in declarative FactorWarehouse"
            ))
        })?;
        let all_events = state.history.get(release_id).cloned().unwrap_or_default();
        let start_idx = if let Some(cursor) = after_event_id {
            all_events
                .iter()
                .position(|r| r.decision_event_id == cursor)
                .map_or(0, |p| p + 1)
        } else {
            0
        };
        let eff_limit = limit.max(1);
        let slice: Vec<DeclarativeFactorRecord> = all_events
            .iter()
            .skip(start_idx)
            .take(eff_limit)
            .cloned()
            .collect();
        let next_event_id = if start_idx + slice.len() < all_events.len() {
            slice.last().map(|r| r.decision_event_id.clone())
        } else {
            None
        };
        Ok(DeclarativeFactorHistory {
            release_id: release_id.to_string(),
            records: slice,
            current,
            next_event_id,
        })
    }

    fn build_aliases(
        state: &DeclarativeWarehouseState,
        release_id: &str,
        after_candidate_id: Option<&str>,
        limit: usize,
    ) -> Result<Vec<DeclarativeAliasRecord>, DeclarativeWarehouseError> {
        if !state.current.contains_key(release_id) {
            return Err(DeclarativeWarehouseError::NotFound(format!(
                "factor release_id {release_id:?} not found in declarative FactorWarehouse"
            )));
        }
        let all = state.aliases.get(release_id).cloned().unwrap_or_default();
        let start_idx = if let Some(cursor) = after_candidate_id {
            all.iter()
                .position(|a| a.candidate_id == cursor)
                .map_or(0, |p| p + 1)
        } else {
            0
        };
        Ok(all.into_iter().skip(start_idx).take(limit.max(1)).collect())
    }

    /// Paginated chronological decision history for `release_id`.
    pub fn history(
        &self,
        release_id: &str,
        after_event_id: Option<&str>,
        limit: usize,
    ) -> Result<DeclarativeFactorHistory, DeclarativeWarehouseError> {
        let mut cache_slot = self.state_lock.lock().map_err(|_| {
            DeclarativeWarehouseError::Storage("declarative FactorWarehouse lock poisoned".into())
        })?;
        let (state, _) = self.load_state_cached(&mut cache_slot)?;
        Self::build_history(&state, release_id, after_event_id, limit)
    }

    /// Paginated synonym aliases registered under `release_id`.
    pub fn aliases(
        &self,
        release_id: &str,
        after_candidate_id: Option<&str>,
        limit: usize,
    ) -> Result<Vec<DeclarativeAliasRecord>, DeclarativeWarehouseError> {
        let mut cache_slot = self.state_lock.lock().map_err(|_| {
            DeclarativeWarehouseError::Storage("declarative FactorWarehouse lock poisoned".into())
        })?;
        let (state, _) = self.load_state_cached(&mut cache_slot)?;
        Self::build_aliases(&state, release_id, after_candidate_id, limit)
    }

    /// Single-snapshot atomic read of `(record, history, aliases)` for `release_id`
    /// under one `state_lock` acquisition, eliminating torn multi-lock detail views
    /// in `alfars-lab::governance::factor_board` (`ADR-020` Stage 1b Defect #5).
    pub fn detail_snapshot(
        &self,
        release_id: &str,
        history_limit: usize,
        aliases_limit: usize,
    ) -> Result<
        (
            DeclarativeFactorRecord,
            DeclarativeFactorHistory,
            Vec<DeclarativeAliasRecord>,
        ),
        DeclarativeWarehouseError,
    > {
        let mut cache_slot = self.state_lock.lock().map_err(|_| {
            DeclarativeWarehouseError::Storage("declarative FactorWarehouse lock poisoned".into())
        })?;
        let (state, _) = self.load_state_cached(&mut cache_slot)?;
        let history = Self::build_history(&state, release_id, None, history_limit)?;
        let record = history.current.clone();
        let aliases = Self::build_aliases(&state, release_id, None, aliases_limit)?;
        Ok((record, history, aliases))
    }

    /// Filtered keyset-paginated listing across lifecycle, freshness, family, tags, and role.
    #[allow(
        clippy::too_many_arguments,
        reason = "Preserves established multi-axis catalog filter API consumed by alfars-lab and alfars-py"
    )]
    pub fn list(
        &self,
        status: Option<DeclarativeLifecycle>,
        freshness: Option<DeclarativeFreshness>,
        family_id: Option<&str>,
        tags: &[String],
        role: Option<FactorRole>,
        after_release_id: Option<&str>,
        limit: usize,
    ) -> Result<DeclarativeFactorPage, DeclarativeWarehouseError> {
        let status_str = status.map_or("any", DeclarativeLifecycle::as_str);
        let freshness_str = freshness.map_or("any", DeclarativeFreshness::as_str);
        let tags_opt = if tags.is_empty() { None } else { Some(tags) };
        self.list_filtered(
            status_str,
            freshness_str,
            family_id,
            tags_opt,
            role,
            None,
            None,
            after_release_id,
            limit,
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Shared single-snapshot filter builder invoked by list_filtered and summary_and_list_filtered"
    )]
    fn build_list_filtered(
        &self,
        state: &DeclarativeWarehouseState,
        status_filter: Option<DeclarativeLifecycle>,
        freshness_filter: Option<DeclarativeFreshness>,
        family_id: Option<&str>,
        tags: Option<&[String]>,
        role: Option<FactorRole>,
        pillar: Option<&str>,
        search: Option<&str>,
        after_release_id: Option<&str>,
        limit: usize,
    ) -> DeclarativeFactorPage {
        let resolved_family_filter = family_id.map(|raw| {
            if state.policies.contains_key(raw)
                || state.current.values().any(|r| r.family_id == raw)
                || state.alpha_attempts.iter().any(|a| a.family_id == raw)
            {
                raw.to_string()
            } else {
                let candidate_hash = self.config.family_id(raw);
                if state.policies.contains_key(&candidate_hash)
                    || state
                        .current
                        .values()
                        .any(|r| r.family_id == candidate_hash)
                    || state
                        .alpha_attempts
                        .iter()
                        .any(|a| a.family_id == candidate_hash)
                {
                    candidate_hash
                } else {
                    raw.to_string()
                }
            }
        });

        let m_cum = if let Some(ref fam) = resolved_family_filter {
            count_unique_alpha_attempts(&state.alpha_attempts, &state.external_ledger_trials, fam)
        } else {
            let default_fam = self.config.family_id(&self.config.family);
            if state.policies.contains_key(&default_fam)
                || state
                    .alpha_attempts
                    .iter()
                    .any(|a| a.family_id == default_fam)
            {
                count_unique_alpha_attempts(
                    &state.alpha_attempts,
                    &state.external_ledger_trials,
                    &default_fam,
                )
            } else {
                count_unique_alpha_attempts_all(
                    &state.alpha_attempts,
                    &state.external_ledger_trials,
                )
            }
        };

        let pillar_needle = pillar
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_lowercase);
        let search_needle = search
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_lowercase);
        let req_tags = tags.unwrap_or(&[]);

        let mut matching: Vec<DeclarativeFactorRecord> = state
            .current
            .values()
            .filter(|rec| {
                if let Some(st) = status_filter
                    && rec.lifecycle != st
                {
                    return false;
                }
                if let Some(fr) = freshness_filter
                    && rec.freshness != fr
                {
                    return false;
                }
                if let Some(ref fam) = resolved_family_filter
                    && rec.family_id != *fam
                {
                    return false;
                }
                if let Some(r) = role
                    && rec.role != r
                {
                    return false;
                }
                if !req_tags.is_empty()
                    && !req_tags.iter().all(|t| rec.tags.iter().any(|rt| rt == t))
                {
                    return false;
                }
                if let Some(ref p_target) = pillar_needle
                    && !rec
                        .pillar
                        .as_deref()
                        .is_some_and(|rp| rp.trim().to_lowercase() == *p_target)
                {
                    return false;
                }
                if let Some(ref needle) = search_needle {
                    let hit = rec.display_name.to_lowercase().contains(needle)
                        || rec.release_id.to_lowercase().contains(needle)
                        || rec.expression.to_lowercase().contains(needle)
                        || rec
                            .pillar
                            .as_deref()
                            .is_some_and(|p| p.to_lowercase().contains(needle))
                        || rec
                            .hypothesis
                            .as_deref()
                            .is_some_and(|h| h.to_lowercase().contains(needle))
                        || rec.tags.iter().any(|t| t.to_lowercase().contains(needle));
                    if !hit {
                        return false;
                    }
                }
                true
            })
            .cloned()
            .collect();

        matching.sort_by(|a, b| a.release_id.cmp(&b.release_id));

        let start_idx = if let Some(cursor) = after_release_id {
            matching
                .iter()
                .position(|r| r.release_id.as_str() > cursor)
                .unwrap_or(matching.len())
        } else {
            0
        };

        let eff_limit = limit.max(1);
        let records: Vec<DeclarativeFactorRecord> = matching
            .iter()
            .skip(start_idx)
            .take(eff_limit)
            .cloned()
            .collect();
        let next_after_release_id = if start_idx + records.len() < matching.len() {
            records.last().map(|r| r.release_id.clone())
        } else {
            None
        };

        let asset_class = if state.asset_class.trim().is_empty() {
            self.config.asset_class.clone()
        } else {
            state.asset_class.clone()
        };

        DeclarativeFactorPage {
            records,
            next_after_release_id,
            m_cum,
            asset_class,
        }
    }

    fn build_summary(&self, state: &DeclarativeWarehouseState) -> DeclarativeWarehouseSummary {
        let asset_class = if state.asset_class.trim().is_empty() {
            self.config.asset_class.clone()
        } else {
            state.asset_class.clone()
        };
        let is_val_max_date = state
            .is_val_max_date
            .clone()
            .or_else(|| self.config.is_val_max_date.clone());
        let active_policies: Vec<DeclarativeFamilyPolicy> =
            state.policies.values().cloned().collect();
        let m_cum =
            count_unique_alpha_attempts_all(&state.alpha_attempts, &state.external_ledger_trials);

        let mut admitted_alpha_count = 0usize;
        let mut admitted_context_count = 0usize;
        let mut graveyard_count = 0usize;
        for rec in state.current.values() {
            match (rec.role, rec.lifecycle) {
                (FactorRole::Alpha, DeclarativeLifecycle::Registered) => {
                    admitted_alpha_count += 1;
                }
                (FactorRole::Context, DeclarativeLifecycle::Registered) => {
                    admitted_context_count += 1;
                }
                (_, DeclarativeLifecycle::Rejected) => {
                    graveyard_count += 1;
                }
                _ => {}
            }
        }
        let total_releases = state.current.len();

        let last_updated_micros = if state.last_updated_micros > 0 {
            state.last_updated_micros
        } else {
            let max_rec = state
                .current
                .values()
                .map(|r| r.at_micros)
                .max()
                .unwrap_or(0);
            let max_pol = state
                .policies
                .values()
                .map(|p| p.updated_at_micros)
                .max()
                .unwrap_or(0);
            max_rec.max(max_pol)
        };
        let last_updated_iso = format_utc_rfc3339_from_micros(last_updated_micros);

        DeclarativeWarehouseSummary {
            asset_class,
            is_val_max_date,
            active_policies,
            m_cum,
            admitted_alpha_count,
            admitted_context_count,
            graveyard_count,
            total_releases,
            last_updated_micros,
            last_updated_iso,
        }
    }

    /// Extended filtered keyset-paginated listing adding `pillar` (exact case-insensitive)
    /// and `search` (case-insensitive substring over name/id/expression/pillar/hypothesis/tags)
    /// (`AF-111`).
    #[allow(
        clippy::too_many_arguments,
        reason = "Preserves established AF-111 catalog filter API with pillar and substring search"
    )]
    pub fn list_filtered(
        &self,
        status: &str,
        freshness: &str,
        family_id: Option<&str>,
        tags: Option<&[String]>,
        role: Option<FactorRole>,
        pillar: Option<&str>,
        search: Option<&str>,
        after_release_id: Option<&str>,
        limit: usize,
    ) -> Result<DeclarativeFactorPage, DeclarativeWarehouseError> {
        let status_filter = DeclarativeLifecycle::parse_filter(status)?;
        let freshness_filter = DeclarativeFreshness::parse_filter(freshness)?;
        let mut cache_slot = self.state_lock.lock().map_err(|_| {
            DeclarativeWarehouseError::Storage("declarative FactorWarehouse lock poisoned".into())
        })?;
        let (state, _) = self.load_state_cached(&mut cache_slot)?;
        Ok(self.build_list_filtered(
            &state,
            status_filter,
            freshness_filter,
            family_id,
            tags,
            role,
            pillar,
            search,
            after_release_id,
            limit,
        ))
    }

    /// Single-snapshot atomic read of `(summary, filtered_page)` under one
    /// `state_lock` acquisition, guaranteeing consistent `summary` and `records`
    /// for `alfars-lab::governance::factor_board` (`ADR-020` Stage 1b Defect #5).
    #[allow(
        clippy::too_many_arguments,
        reason = "Matches list_filtered filter axis signature for single-snapshot HTTP serving"
    )]
    pub fn summary_and_list_filtered(
        &self,
        status: &str,
        freshness: &str,
        family_id: Option<&str>,
        tags: Option<&[String]>,
        role: Option<FactorRole>,
        pillar: Option<&str>,
        search: Option<&str>,
        after_release_id: Option<&str>,
        limit: usize,
    ) -> Result<(DeclarativeWarehouseSummary, DeclarativeFactorPage), DeclarativeWarehouseError>
    {
        let status_filter = DeclarativeLifecycle::parse_filter(status)?;
        let freshness_filter = DeclarativeFreshness::parse_filter(freshness)?;
        let mut cache_slot = self.state_lock.lock().map_err(|_| {
            DeclarativeWarehouseError::Storage("declarative FactorWarehouse lock poisoned".into())
        })?;
        let (state, _) = self.load_state_cached(&mut cache_slot)?;
        let summary = self.build_summary(&state);
        let page = self.build_list_filtered(
            &state,
            status_filter,
            freshness_filter,
            family_id,
            tags,
            role,
            pillar,
            search,
            after_release_id,
            limit,
        );
        Ok((summary, page))
    }

    /// Return a read-only overview summary for this warehouse (`AF-111`).
    pub fn summary(&self) -> Result<DeclarativeWarehouseSummary, DeclarativeWarehouseError> {
        let mut cache_slot = self.state_lock.lock().map_err(|_| {
            DeclarativeWarehouseError::Storage("declarative FactorWarehouse lock poisoned".into())
        })?;
        let (state, _) = self.load_state_cached(&mut cache_slot)?;
        Ok(self.build_summary(&state))
    }

    /// Read the persisted Train-only pairwise Spearman correlation matrix filtered by
    /// `role` and `status` (`"any"` or lifecycle state), returning `Ok(None)` if no
    /// snapshot exists or `< 2` factors match (`AF-111`). Zero market-data access.
    pub fn corr_matrix_with_meta(
        &self,
        role: Option<FactorRole>,
        status: &str,
    ) -> Result<Option<PersistedCorrMatrixView>, DeclarativeWarehouseError> {
        let status_filter = DeclarativeLifecycle::parse_filter(status)?;
        let mut cache_slot = self.state_lock.lock().map_err(|_| {
            DeclarativeWarehouseError::Storage("declarative FactorWarehouse lock poisoned".into())
        })?;
        let (state, _) = self.load_state_cached(&mut cache_slot)?;
        let Some(ref snap) = state.corr_snapshot else {
            return Ok(None);
        };
        Ok(filter_corr_snapshot(
            snap,
            &state.current,
            role,
            status_filter,
        ))
    }

    /// Revise multiple-testing / admission policy for a family and re-score all persisted attempts
    /// without re-evaluating market data.
    ///
    /// `extra_external_trials` merges any live `TrialLedger` records (`(ledger_match_key, p_value)`)
    /// with persisted external trials so `M_cum` can never shrink across policy revisions.
    /// Rejects `ProductionRo` handles fail-closed.
    #[allow(
        clippy::too_many_arguments,
        reason = "Preserves explicit declarative policy-revision contract with external trial merge"
    )]
    pub fn revise_policy_with_external_trials(
        &self,
        family_id: &str,
        fdr_method: &str,
        fdr_alpha: f64,
        minimum_effect: f64,
        desired_power: f64,
        min_monotonicity: Option<f64>,
        actor: &str,
        reason: &str,
        extra_external_trials: &[(String, f64)],
    ) -> Result<DeclarativeFactorBatchReport, DeclarativeWarehouseError> {
        self.ensure_writable()?;
        if !matches!(fdr_method, "bh" | "by") {
            return Err(DeclarativeWarehouseError::InvalidInput(format!(
                "fdr_method must be 'bh' or 'by' (got {fdr_method:?})"
            )));
        }
        if !(fdr_alpha.is_finite() && fdr_alpha > 0.0 && fdr_alpha < 1.0) {
            return Err(DeclarativeWarehouseError::InvalidInput(format!(
                "fdr_alpha must be in (0, 1) (got {fdr_alpha})"
            )));
        }
        if !(minimum_effect.is_finite() && minimum_effect >= 0.0) {
            return Err(DeclarativeWarehouseError::InvalidInput(format!(
                "minimum_effect must be finite >= 0 (got {minimum_effect})"
            )));
        }
        if !(desired_power.is_finite() && desired_power > 0.0 && desired_power < 1.0) {
            return Err(DeclarativeWarehouseError::InvalidInput(format!(
                "desired_power must be in (0, 1) (got {desired_power})"
            )));
        }
        if let Some(mono) = min_monotonicity
            && !(mono.is_finite() && (-1.0..=1.0).contains(&mono))
        {
            return Err(DeclarativeWarehouseError::InvalidInput(format!(
                "min_monotonicity must be in [-1, 1] (got {mono})"
            )));
        }
        if actor.trim().is_empty() || reason.trim().is_empty() {
            return Err(DeclarativeWarehouseError::InvalidInput(
                "actor and reason must be non-empty".into(),
            ));
        }

        let mut cache_slot = self.state_lock.lock().map_err(|_| {
            DeclarativeWarehouseError::Storage("declarative FactorWarehouse lock poisoned".into())
        })?;
        let (mut state, _) = self.load_state_cached(&mut cache_slot)?;

        for (k, p) in extra_external_trials {
            let clamped = if p.is_finite() {
                p.clamp(0.0, 1.0)
            } else {
                1.0
            };
            state.external_ledger_trials.insert(k.clone(), clamped);
        }

        let resolved_family_id = if state.policies.contains_key(family_id) {
            family_id.to_string()
        } else {
            let candidate_hash = self.config.family_id(family_id);
            if state.policies.contains_key(&candidate_hash)
                || state
                    .alpha_attempts
                    .iter()
                    .any(|a| a.family_id == candidate_hash)
            {
                candidate_hash
            } else {
                family_id.to_string()
            }
        };

        let existing_policy = state.policies.get(&resolved_family_id).cloned();
        let eff_mono = min_monotonicity.unwrap_or_else(|| {
            existing_policy
                .as_ref()
                .map_or(self.config.min_monotonicity, |p| p.min_monotonicity)
        });
        let eff_cov = existing_policy
            .as_ref()
            .map_or(self.config.min_coverage, |p| p.min_coverage);
        let eff_fin = existing_policy
            .as_ref()
            .map_or(self.config.min_finite_ratio, |p| p.min_finite_ratio);
        let eff_trunc = existing_policy
            .as_ref()
            .map_or(self.config.require_truncation_audit, |p| {
                p.require_truncation_audit
            });
        let fam_alias = existing_policy
            .as_ref()
            .map_or_else(|| self.config.family.clone(), |p| p.family_alias.clone());

        let new_policy_id = sha256_hex(&format!(
            "policy:v1|{}|{}|{:.8}|{:.8}|{:.8}|{:.8}|{:.8}|{:.8}|{}",
            resolved_family_id,
            fdr_method,
            fdr_alpha,
            minimum_effect,
            desired_power,
            eff_mono,
            eff_cov,
            eff_fin,
            eff_trunc
        ));
        let at = now_micros();
        let batch_id = sha256_hex(&format!(
            "policy-rev|{}|{}|{}",
            resolved_family_id, new_policy_id, at
        ));

        let new_policy = DeclarativeFamilyPolicy {
            family_id: resolved_family_id.clone(),
            family_alias: fam_alias,
            policy_id: new_policy_id.clone(),
            fdr_method: fdr_method.to_string(),
            fdr_alpha,
            minimum_effect,
            desired_power,
            min_monotonicity: eff_mono,
            min_coverage: eff_cov,
            min_finite_ratio: eff_fin,
            require_truncation_audit: eff_trunc,
            actor: actor.trim().to_string(),
            reason: reason.trim().to_string(),
            updated_at_micros: at,
        };
        state
            .policies
            .insert(resolved_family_id.clone(), new_policy.clone());

        let family_attempts: Vec<&AlphaAttemptRecord> = state
            .alpha_attempts
            .iter()
            .filter(|a| a.family_id == resolved_family_id)
            .collect();
        let persisted_ext: Vec<(String, f64)> = state
            .external_ledger_trials
            .iter()
            .map(|(k, &p)| (k.clone(), p))
            .collect();
        let (m_cum, q_by_hyp) = compute_fdr_map(&family_attempts, &persisted_ext, fdr_method);

        let mut lifecycle_updates = Vec::new();
        let mut decision_event_ids = Vec::new();

        let mut latest_attempt_by_release: BTreeMap<String, AlphaAttemptRecord> = BTreeMap::new();
        for att in state
            .alpha_attempts
            .iter()
            .filter(|a| a.family_id == resolved_family_id)
        {
            latest_attempt_by_release.insert(att.release_id.clone(), att.clone());
        }

        let release_ids: Vec<String> = latest_attempt_by_release.keys().cloned().collect();
        for rel_id in release_ids {
            let Some(att) = latest_attempt_by_release.get(&rel_id) else {
                continue;
            };
            let Some(prev_rec) = state.current.get(&rel_id).cloned() else {
                continue;
            };
            if prev_rec.role != FactorRole::Alpha {
                continue;
            }
            let q_val = q_by_hyp.get(&att.hypothesis_key()).copied().unwrap_or(1.0);
            let power_status = match (att.mean_ic, att.std_rank_ic, att.scored_days) {
                (Some(mic), Some(sic), Some(days)) => {
                    estimate_power_status(mic, sic, days, fdr_alpha, desired_power)
                }
                _ => att.power_status,
            };
            let rejections = evaluate_alpha_rejections(
                att.mean_ic,
                q_val,
                att.monotonicity,
                att.coverage,
                att.finite_ratio,
                att.truncation_max_diff,
                power_status,
                att.out_of_sample_verdict,
                att.evaluation_failed,
                &new_policy,
            );
            let passed = rejections.is_empty();
            let (new_lifecycle, new_freshness, new_decision, new_disp) =
                transition_lifecycle(prev_rec.lifecycle, prev_rec.freshness, passed);

            let seq = state.next_event_seq;
            state.next_event_seq = state.next_event_seq.saturating_add(1);
            let event_id = sha256_hex(&format!("event|{}|{}|{}", rel_id, seq, new_decision));

            if let Some(hist) = state.history.get_mut(&rel_id) {
                for old in hist.iter_mut() {
                    old.is_current = false;
                }
            }

            let mut updated = prev_rec;
            updated.policy_id = new_policy_id.clone();
            updated.warehouse_batch_id = batch_id.clone();
            updated.decision_event_id = event_id.clone();
            updated.decision = new_decision.to_string();
            updated.admission_rejections = rejections;
            updated.lifecycle = new_lifecycle;
            updated.freshness = new_freshness;
            updated.disposition = Some(new_disp);
            updated.adjusted_q_value = Some(q_val);
            updated.minimum_effect = minimum_effect;
            updated.meets_minimum_effect = att
                .mean_ic
                .is_some_and(|ic| ic.is_finite() && ic >= minimum_effect);
            updated.power_status = Some(power_status);
            updated.m_cum = m_cum;
            updated.actor = actor.trim().to_string();
            updated.reason = reason.trim().to_string();
            updated.event_sequence = seq;
            updated.at_micros = at;
            updated.is_current = true;

            state.current.insert(rel_id.clone(), updated.clone());
            state
                .history
                .entry(rel_id)
                .or_default()
                .push(updated.clone());
            decision_event_ids.push(event_id);
            lifecycle_updates.push(updated);
        }

        self.save_state_atomic(&mut state, &mut cache_slot)?;
        Ok(DeclarativeFactorBatchReport {
            family_id: resolved_family_id,
            policy_id: new_policy_id,
            trigger: "policy_revision".to_string(),
            cohort_id: None,
            warehouse_batch_id: batch_id,
            eval_window: None,
            m_cum,
            entries: Vec::new(),
            lifecycle_updates,
            decision_event_ids,
        })
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Thin convenience wrapper over revise_policy_with_external_trials"
    )]
    pub fn revise_policy(
        &self,
        family_id: &str,
        fdr_method: &str,
        fdr_alpha: f64,
        minimum_effect: f64,
        desired_power: f64,
        min_monotonicity: Option<f64>,
        actor: &str,
        reason: &str,
    ) -> Result<DeclarativeFactorBatchReport, DeclarativeWarehouseError> {
        self.revise_policy_with_external_trials(
            family_id,
            fdr_method,
            fdr_alpha,
            minimum_effect,
            desired_power,
            min_monotonicity,
            actor,
            reason,
            &[],
        )
    }
}

/// Estimate two-sided normal-approximation statistical power status using clean core L2 `alfars-diag`.
#[must_use]
pub fn estimate_power_status(
    mean_ic: f64,
    std_ic: f64,
    scored_days: usize,
    fdr_alpha: f64,
    desired_power: f64,
) -> DeclarativePowerStatus {
    if !mean_ic.is_finite() || !std_ic.is_finite() || std_ic <= 0.0 || scored_days < 2 {
        return DeclarativePowerStatus::NotEvaluated;
    }
    let se = std_ic / (scored_days as f64).sqrt();
    let power = statistical_power(mean_ic, se, fdr_alpha);
    if !power.is_finite() {
        return DeclarativePowerStatus::NotEvaluated;
    }
    if power >= desired_power {
        DeclarativePowerStatus::Adequate
    } else {
        DeclarativePowerStatus::Inadequate
    }
}

/// Deterministic 6-transition lifecycle/freshness state machine for admission & policy revision.
#[must_use]
pub fn transition_lifecycle(
    prev_lifecycle: DeclarativeLifecycle,
    prev_freshness: DeclarativeFreshness,
    passed: bool,
) -> (
    DeclarativeLifecycle,
    DeclarativeFreshness,
    &'static str,
    DeclarativeDisposition,
) {
    match (prev_lifecycle, prev_freshness, passed) {
        (DeclarativeLifecycle::Registered, DeclarativeFreshness::Due, true) => (
            DeclarativeLifecycle::Registered,
            DeclarativeFreshness::Valid,
            "revalidate",
            DeclarativeDisposition::Revalidated,
        ),
        (DeclarativeLifecycle::Registered, DeclarativeFreshness::Due, false) => (
            DeclarativeLifecycle::Registered,
            DeclarativeFreshness::Due,
            "confirm_due",
            DeclarativeDisposition::RemainsDue,
        ),
        (DeclarativeLifecycle::Registered, _, true) => (
            DeclarativeLifecycle::Registered,
            DeclarativeFreshness::Valid,
            "confirm_valid",
            DeclarativeDisposition::KeptValid,
        ),
        (DeclarativeLifecycle::Registered, _, false) => (
            DeclarativeLifecycle::Registered,
            DeclarativeFreshness::Due,
            "mark_due",
            DeclarativeDisposition::MarkedDue,
        ),
        (_, _, true) => (
            DeclarativeLifecycle::Registered,
            DeclarativeFreshness::Valid,
            "register",
            DeclarativeDisposition::Registered,
        ),
        (_, _, false) => (
            DeclarativeLifecycle::Rejected,
            DeclarativeFreshness::Invalid,
            "reject",
            DeclarativeDisposition::Rejected,
        ),
    }
}

/// Check interval-overlap anti-snooping across persisted `"{definition_id}|{start}|{end}"` keys.
#[must_use]
pub fn has_overlapping_tested_window(
    tested_windows: &BTreeSet<String>,
    definition_id: &str,
    start_iso: &str,
    end_iso: &str,
) -> bool {
    for entry in tested_windows {
        let mut parts = entry.splitn(3, '|');
        let (Some(def), Some(prev_s), Some(prev_e)) = (parts.next(), parts.next(), parts.next())
        else {
            continue;
        };
        if def == definition_id && start_iso <= prev_e && prev_s <= end_iso {
            return true;
        }
    }
    false
}

fn count_unique_alpha_attempts(
    attempts: &[AlphaAttemptRecord],
    external_ledger_trials: &BTreeMap<String, f64>,
    family_id: &str,
) -> usize {
    let mut hyp_keys: BTreeSet<String> = BTreeSet::new();
    let mut ledger_keys_covered: BTreeSet<String> = BTreeSet::new();
    for att in attempts.iter().filter(|a| a.family_id == family_id) {
        hyp_keys.insert(att.hypothesis_key());
        ledger_keys_covered.insert(att.ledger_match_key());
    }
    let extra_ext = external_ledger_trials
        .keys()
        .filter(|k| !ledger_keys_covered.contains(*k))
        .count();
    hyp_keys.len().saturating_add(extra_ext)
}

fn count_unique_alpha_attempts_all(
    attempts: &[AlphaAttemptRecord],
    external_ledger_trials: &BTreeMap<String, f64>,
) -> usize {
    let mut hyp_keys: BTreeSet<String> = BTreeSet::new();
    let mut ledger_keys_covered: BTreeSet<String> = BTreeSet::new();
    for att in attempts {
        hyp_keys.insert(att.hypothesis_key());
        ledger_keys_covered.insert(att.ledger_match_key());
    }
    let extra_ext = external_ledger_trials
        .keys()
        .filter(|k| !ledger_keys_covered.contains(*k))
        .count();
    hyp_keys.len().saturating_add(extra_ext)
}

/// Compute cumulative BH or BY FDR q-values over the deduplicated union of
/// warehouse alpha hypotheses (`"{start}|{end}|{universe}|{ast_hash}"`) and
/// external `TrialLedger` alpha trials (`"{start}|{end}|{ast_hash}"`).
///
/// Distinct `(eval_window, universe, canonical_ast_hash)` hypotheses are NEVER
/// collapsed; external `TrialLedger` entries already represented by a warehouse
/// attempt with matching `(eval_window, canonical_ast_hash)` are counted once.
#[must_use]
pub fn compute_fdr_map(
    family_attempts: &[&AlphaAttemptRecord],
    external_trials: &[(String, f64)],
    fdr_method: &str,
) -> (usize, HashMap<String, f64>) {
    let mut p_by_key: BTreeMap<String, f64> = BTreeMap::new();
    let mut covered_ledger_keys: BTreeSet<String> = BTreeSet::new();

    for att in family_attempts {
        let clamped = if att.effective_p_value.is_finite() {
            att.effective_p_value.clamp(0.0, 1.0)
        } else {
            1.0
        };
        p_by_key.insert(att.hypothesis_key(), clamped);
        covered_ledger_keys.insert(att.ledger_match_key());
    }

    for (ext_key, p) in external_trials {
        if covered_ledger_keys.contains(ext_key) {
            continue;
        }
        let clamped = if p.is_finite() {
            p.clamp(0.0, 1.0)
        } else {
            1.0
        };
        p_by_key.insert(format!("ext|{ext_key}"), clamped);
    }

    let m = p_by_key.len();
    if m == 0 {
        return (0, HashMap::new());
    }

    let (keys, pvals): (Vec<String>, Vec<f64>) = p_by_key.into_iter().unzip();
    let adj = if fdr_method == "by" {
        by_fdr_nan_safe(&pvals)
    } else {
        bh_fdr_nan_safe(&pvals)
    };
    let out = keys.into_iter().zip(adj).collect();
    (m, out)
}

/// Evaluate all nine fail-closed Train-only admission predicates for `FactorRole::Alpha`.
#[allow(
    clippy::too_many_arguments,
    reason = "Evaluates all nine fail-closed Train-only alpha admission predicates"
)]
#[must_use]
pub fn evaluate_alpha_rejections(
    mean_ic: Option<f64>,
    adjusted_q: f64,
    monotonicity: Option<f64>,
    coverage: Option<f64>,
    finite_ratio: Option<f64>,
    truncation_max_diff: Option<f64>,
    power_status: DeclarativePowerStatus,
    oos_verdict: DeclarativeOosVerdict,
    evaluation_failed: bool,
    policy: &DeclarativeFamilyPolicy,
) -> Vec<String> {
    let mut reasons = Vec::new();
    if evaluation_failed {
        reasons.push("evaluation_failed".to_string());
    }
    if !adjusted_q.is_finite() || adjusted_q > policy.fdr_alpha {
        reasons.push("multiple_testing_not_selected".to_string());
    }
    if oos_verdict != DeclarativeOosVerdict::Fresh {
        reasons.push("holdout_not_fresh".to_string());
    }
    if !mean_ic.is_some_and(|ic| ic.is_finite() && ic >= policy.minimum_effect) {
        reasons.push("minimum_effect_not_met".to_string());
    }
    if power_status == DeclarativePowerStatus::Inadequate {
        reasons.push("power_not_adequate".to_string());
    }
    if !monotonicity.is_some_and(|m| m.is_finite() && m >= policy.min_monotonicity) {
        reasons.push("monotonicity_not_met".to_string());
    }
    if !coverage.is_some_and(|cov| cov.is_finite() && cov >= policy.min_coverage) {
        reasons.push("coverage_too_low".to_string());
    }
    if !finite_ratio.is_some_and(|fin| fin.is_finite() && fin >= policy.min_finite_ratio) {
        reasons.push("finite_ratio_too_low".to_string());
    }
    if policy.require_truncation_audit
        && !truncation_max_diff.is_some_and(|d| d.is_finite() && d == 0.0)
    {
        reasons.push("truncation_audit_failed".to_string());
    }
    reasons
}

/// Evaluate fail-closed causality, coverage, finite-ratio, and truncation predicates for `FactorRole::Context`.
#[must_use]
pub fn evaluate_context_rejections(
    coverage: Option<f64>,
    finite_ratio: Option<f64>,
    truncation_max_diff: Option<f64>,
    evaluation_failed: bool,
    policy: &DeclarativeFamilyPolicy,
) -> Vec<String> {
    let mut reasons = Vec::new();
    if evaluation_failed {
        reasons.push("evaluation_failed".to_string());
    }
    if !coverage.is_some_and(|cov| cov.is_finite() && cov >= policy.min_coverage) {
        reasons.push("coverage_too_low".to_string());
    }
    if !finite_ratio.is_some_and(|fin| fin.is_finite() && fin >= policy.min_finite_ratio) {
        reasons.push("finite_ratio_too_low".to_string());
    }
    if policy.require_truncation_audit
        && !truncation_max_diff.is_some_and(|d| d.is_finite() && d == 0.0)
    {
        reasons.push("truncation_audit_failed".to_string());
    }
    reasons
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_candidate(name: &str, expr: &str, role: FactorRole) -> DeclarativeCandidateInput {
        DeclarativeCandidateInput {
            name: name.to_string(),
            expression: expr.to_string(),
            universe: Some("U_entry".to_string()),
            direction: "long".to_string(),
            role,
            tags: vec!["val".to_string(), "alpha_tag".to_string()],
            market: "cn_cb".to_string(),
            supersedes: None,
            revision_reason: None,
            truncation_max_diff: Some(0.0),
            paper_vs_live_gap: Some(0.01),
            max_peer_corr: None,
            pillar: Some("Valuation".to_string()),
            hypothesis: Some("Mean reversion on convertible spread".to_string()),
        }
    }

    #[test]
    fn canonical_sha256_golden_digests_match_standard_sha256() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = DeclarativeWarehouseConfig {
            store_dir: dir.path().to_path_buf(),
            asset_class: "cn_cb".to_string(),
            family: "cb_alpha".to_string(),
            ..Default::default()
        };
        let fam_id = cfg.family_id("cb_alpha");
        assert_eq!(
            fam_id,
            "0322a4cac6682ca2251df2021c1fb24ee689036ab65c8b2ef1c7b47cc4aa1834"
        );
        let pol_id = cfg.policy_id(&fam_id);
        assert_eq!(
            pol_id,
            "98875d5723782c9ba13106156899d94c770deefe89ef90d98f496f39e8c56447"
        );

        let wh = DeclarativeFactorWarehouse::new(cfg).unwrap();
        let cand = sample_candidate("f_alpha", "cs_rank(close)", FactorRole::Alpha);
        let res = wh.reserve(&cand).unwrap();
        let expected_def = sha256_hex(&format!("def:v1|{}|long|alpha", res.canonical_ast_hash));
        let expected_rel = sha256_hex(&format!("rel:v1|{expected_def}|U_entry|cn_cb|1"));
        let expected_cand = sha256_hex(&format!("cand:v1|{expected_rel}|f_alpha|alpha_tag,val"));
        assert_eq!(res.definition_id, expected_def);
        assert_eq!(res.release_id, expected_rel);
        assert_eq!(res.candidate_id, expected_cand);
    }

    #[test]
    fn reserve_deduplicates_aliases_isolates_roles_bumps_supersedes_and_blocks_lookahead() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = DeclarativeWarehouseConfig {
            store_dir: dir.path().to_path_buf(),
            asset_class: "cn_cb".to_string(),
            ..Default::default()
        };
        let wh = DeclarativeFactorWarehouse::new(cfg).unwrap();
        assert_eq!(wh.mode(), WarehouseMode::ResearchRw);
        assert!(!wh.is_read_only());

        // Lookahead firewall rejects fwd_ret / fwd_ret_c2c fail-closed.
        let leak = sample_candidate("leak", "fwd_ret(close, 5)", FactorRole::Alpha);
        assert!(matches!(
            wh.reserve(&leak),
            Err(DeclarativeWarehouseError::Lookahead(_))
        ));
        let leak_c2c = sample_candidate("leak2", "fwd_ret_c2c(close, 1)", FactorRole::Alpha);
        assert!(matches!(
            wh.reserve(&leak_c2c),
            Err(DeclarativeWarehouseError::Lookahead(_))
        ));

        let c1 = sample_candidate("alpha_v1", "cs_rank(close)", FactorRole::Alpha);
        let r1 = wh.reserve(&c1).unwrap();
        assert!(!r1.existing_definition_alias);

        // Whitespace/parentheses synonym -> exact alias reuse.
        let mut c2 = c1.clone();
        c2.name = "alpha_v1_syn".to_string();
        c2.expression = "cs_rank( (close) )".to_string();
        let r2 = wh.reserve(&c2).unwrap();
        assert!(r2.existing_definition_alias);
        assert_eq!(r2.release_id, r1.release_id);
        assert_eq!(r2.factor_id, r1.factor_id);
        assert_eq!(wh.aliases(&r1.release_id, None, 100).unwrap().len(), 2);

        // Role isolation: same expression under Context creates a separate release.
        let mut c3 = c1.clone();
        c3.name = "ctx_close".to_string();
        c3.role = FactorRole::Context;
        let r3 = wh.reserve(&c3).unwrap();
        assert!(!r3.existing_definition_alias);
        assert_ne!(r3.release_id, r1.release_id);

        // Supersedes bumps revision deterministically and rejects missing predecessor.
        let mut c4 = c1.clone();
        c4.name = "alpha_v2".to_string();
        c4.supersedes = Some(r1.release_id.clone());
        let r4 = wh.reserve(&c4).unwrap();
        assert!(!r4.existing_definition_alias);
        assert_ne!(r4.release_id, r1.release_id);
        assert_eq!(r4.definition_id, r1.definition_id);

        let mut bad_sup = c1;
        bad_sup.supersedes = Some("missing_release".to_string());
        assert!(matches!(
            wh.reserve(&bad_sup),
            Err(DeclarativeWarehouseError::NotFound(_))
        ));
    }

    #[test]
    fn production_ro_mode_forbids_all_mutations_and_supports_atomic_reload() {
        let dir = tempfile::tempdir().unwrap();
        let store_dir = dir.path().join("wh");

        // Missing store_dir / asset_class / traversal fail closed.
        assert!(matches!(
            DeclarativeFactorWarehouse::open_readonly(store_dir.clone(), "cn_cb"),
            Err(DeclarativeWarehouseError::NotFound(_))
        ));
        assert!(matches!(
            DeclarativeFactorWarehouse::list_asset_classes(&store_dir),
            Err(DeclarativeWarehouseError::NotFound(_))
        ));

        let rw = DeclarativeFactorWarehouse::new(DeclarativeWarehouseConfig {
            store_dir: store_dir.clone(),
            asset_class: "cn_cb".to_string(),
            is_val_max_date: Some("2023-12-29".to_string()),
            ..Default::default()
        })
        .unwrap();
        let r1 = rw
            .reserve(&sample_candidate("f1", "cs_rank(close)", FactorRole::Alpha))
            .unwrap();

        assert!(matches!(
            DeclarativeFactorWarehouse::open_readonly(store_dir.clone(), ".."),
            Err(DeclarativeWarehouseError::InvalidInput(_))
        ));
        assert!(matches!(
            DeclarativeFactorWarehouse::open_readonly(store_dir.clone(), "missing"),
            Err(DeclarativeWarehouseError::NotFound(_))
        ));
        assert_eq!(
            DeclarativeFactorWarehouse::list_asset_classes(&store_dir).unwrap(),
            vec!["cn_cb".to_string()]
        );

        let ro = DeclarativeFactorWarehouse::open_readonly(store_dir.clone(), "cn_cb").unwrap();
        assert_eq!(ro.mode(), WarehouseMode::ProductionRo);
        assert!(ro.is_read_only());

        let state_file = store_dir.join("cn_cb").join(WAREHOUSE_FILE_NAME);
        let bytes_before = fs::read(&state_file).unwrap();

        // Every mutating method fails closed with ReadOnlyViolation.
        assert!(matches!(
            ro.reserve(&sample_candidate("f2", "cs_rank(open)", FactorRole::Alpha)),
            Err(DeclarativeWarehouseError::ReadOnlyViolation(_))
        ));
        assert!(matches!(
            ro.revise_policy("default", "bh", 0.05, 0.02, 0.80, None, "a", "r"),
            Err(DeclarativeWarehouseError::ReadOnlyViolation(_))
        ));
        let mut snap = ro.load_state_snapshot().unwrap();
        assert!(matches!(
            ro.reserve_in_state(
                &mut snap,
                &sample_candidate("f3", "cs_rank(high)", FactorRole::Alpha)
            ),
            Err(DeclarativeWarehouseError::ReadOnlyViolation(_))
        ));
        assert!(matches!(
            ro.commit_state_atomic(&mut snap),
            Err(DeclarativeWarehouseError::ReadOnlyViolation(_))
        ));
        assert_eq!(fs::read(&state_file).unwrap(), bytes_before);

        // Reload detects unchanged vs externally updated atomic commit.
        assert!(!ro.reload().unwrap());
        let r2 = rw
            .reserve(&sample_candidate("f2", "cs_rank(open)", FactorRole::Alpha))
            .unwrap();
        assert!(ro.reload().unwrap());
        assert!(!ro.reload().unwrap());
        assert_eq!(ro.get(&r1.release_id).unwrap().display_name, "f1");
        assert_eq!(ro.get(&r2.release_id).unwrap().display_name, "f2");
        let summary = ro.summary().unwrap();
        assert_eq!(summary.total_releases, 2);
        assert_eq!(summary.is_val_max_date.as_deref(), Some("2023-12-29"));
        assert!(summary.last_updated_iso.is_some());
    }

    #[test]
    fn bh_by_fdr_power_and_policy_revision_lifecycle_transitions() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = DeclarativeWarehouseConfig {
            store_dir: dir.path().to_path_buf(),
            asset_class: "cn_cb".to_string(),
            family: "cb_alpha".to_string(),
            fdr_alpha: 0.05,
            minimum_effect: 0.02,
            desired_power: 0.80,
            min_monotonicity: 0.50,
            ..Default::default()
        };
        let fam_id = cfg.family_id("cb_alpha");
        let wh = DeclarativeFactorWarehouse::new(cfg).unwrap();

        let r1 = wh
            .reserve(&sample_candidate(
                "strong_a",
                "cs_rank(close)",
                FactorRole::Alpha,
            ))
            .unwrap();
        let r2 = wh
            .reserve(&sample_candidate(
                "weak_b",
                "cs_rank(open)",
                FactorRole::Alpha,
            ))
            .unwrap();

        let mut state = wh.load_state_snapshot().unwrap();
        let make_attempt =
            |res: &DeclarativeReservation, p: f64, ic: f64, mono: f64| AlphaAttemptRecord {
                attempt_id: format!("att-{}", res.release_id),
                release_id: res.release_id.clone(),
                definition_id: res.definition_id.clone(),
                canonical_ast_hash: res.canonical_ast_hash.clone(),
                universe: "U_entry".to_string(),
                family_id: fam_id.clone(),
                eval_window: ("2020-01-02".into(), "2022-12-30".into()),
                effective_p_value: p,
                raw_p_value: Some(p),
                mean_ic: Some(ic),
                std_rank_ic: Some(0.08),
                scored_days: Some(250),
                hac_t: Some(3.5),
                monotonicity: Some(mono),
                coverage: Some(1.0),
                finite_ratio: Some(1.0),
                truncation_max_diff: Some(0.0),
                paper_return_ann: Some(0.15),
                live_return_ann: Some(0.12),
                paper_vs_live_gap: Some(0.03),
                max_peer_corr: None,
                power_status: estimate_power_status(ic, 0.08, 250, 0.05, 0.80),
                out_of_sample_verdict: DeclarativeOosVerdict::Fresh,
                evaluation_failed: false,
                recorded_at_micros: 100,
            };
        let a1 = make_attempt(&r1, 0.001, 0.06, 0.90);
        let a2 = make_attempt(&r2, 0.40, 0.01, 0.20);
        let k1 = a1.hypothesis_key();
        let k2 = a2.hypothesis_key();
        let refs = vec![&a1, &a2];

        // Analytic BH & BY check.
        let (m_bh, bh) = compute_fdr_map(&refs, &[], "bh");
        assert_eq!(m_bh, 2);
        assert!((bh[&k1] - 0.002).abs() < 1e-12);
        assert!((bh[&k2] - 0.40).abs() < 1e-12);

        let c2 = 1.5; // H_2 = 1 + 1/2
        let (m_by, by) = compute_fdr_map(&refs, &[], "by");
        assert_eq!(m_by, 2);
        assert!((by[&k1] - (2.0 * c2 * 0.001)).abs() < 1e-12);
        assert!((by[&k2] - (2.0 * c2 / 2.0 * 0.40)).abs() < 1e-12);

        state.alpha_attempts.push(a1.clone());
        state.alpha_attempts.push(a2);
        wh.commit_state_atomic(&mut state).unwrap();

        // Revise policy with external trial (overlap counted once + 1 new external => M_cum = 3).
        let ext = vec![
            (a1.ledger_match_key(), 0.001),
            ("2020-01-02|2022-12-30|external_hash".to_string(), 0.80),
        ];
        let rev1 = wh
            .revise_policy_with_external_trials(
                "cb_alpha",
                "bh",
                0.05,
                0.02,
                0.80,
                Some(0.50),
                "pm",
                "initial admission",
                &ext,
            )
            .unwrap();
        assert_eq!(rev1.m_cum, 3);
        let rec1 = wh.get(&r1.release_id).unwrap();
        let rec2 = wh.get(&r2.release_id).unwrap();
        assert_eq!(rec1.lifecycle, DeclarativeLifecycle::Registered);
        assert_eq!(rec1.freshness, DeclarativeFreshness::Valid);
        assert_eq!(rec1.power_status, Some(DeclarativePowerStatus::Adequate));
        assert_eq!(rec2.lifecycle, DeclarativeLifecycle::Rejected);
        assert_eq!(rec2.freshness, DeclarativeFreshness::Invalid);
        assert!(!rec2.admission_rejections.is_empty());

        // Tighten minimum_effect above 0.06 -> Registered+Valid transitions to Registered+Due.
        let rev2 = wh
            .revise_policy(
                "cb_alpha",
                "by",
                0.05,
                0.10,
                0.80,
                Some(0.50),
                "pm",
                "tighten effect",
            )
            .unwrap();
        assert_eq!(rev2.m_cum, 3); // External trial persisted; M_cum never shrinks!
        let rec1_due = wh.get(&r1.release_id).unwrap();
        assert_eq!(rec1_due.lifecycle, DeclarativeLifecycle::Registered);
        assert_eq!(rec1_due.freshness, DeclarativeFreshness::Due);
        assert_eq!(
            rec1_due.disposition,
            Some(DeclarativeDisposition::MarkedDue)
        );

        // Relax back to 0.02 -> Registered+Due transitions to Registered+Valid (Revalidated).
        let rev3 = wh
            .revise_policy(
                "cb_alpha",
                "bh",
                0.05,
                0.02,
                0.80,
                Some(0.50),
                "pm",
                "relax effect",
            )
            .unwrap();
        assert_eq!(rev3.m_cum, 3);
        let rec1_reval = wh.get(&r1.release_id).unwrap();
        assert_eq!(rec1_reval.freshness, DeclarativeFreshness::Valid);
        assert_eq!(
            rec1_reval.disposition,
            Some(DeclarativeDisposition::Revalidated)
        );
        let hist = wh.history(&r1.release_id, None, 20).unwrap();
        assert_eq!(hist.records.len(), 4); // reserve + 3 policy revisions
        assert!(hist.records[..3].iter().all(|r| !r.is_current));
        assert!(hist.records[3].is_current);
    }

    #[test]
    fn utc_rfc3339_formatting_and_iso_date_validation_without_chrono() {
        assert_eq!(format_utc_rfc3339_from_micros(0), None);
        assert_eq!(
            format_utc_rfc3339_from_micros(1_700_000_000_000_000).as_deref(),
            Some("2023-11-14T22:13:20+00:00")
        );
        // 2024-02-29T12:34:56.000789+00:00 (leap day check)
        let leap_days: u64 = 19_782; // 2024-02-29 days since 1970-01-01
        let leap_us = (leap_days * 86_400 + 12 * 3_600 + 34 * 60 + 56) * 1_000_000 + 789;
        assert_eq!(
            format_utc_rfc3339_from_micros(leap_us).as_deref(),
            Some("2024-02-29T12:34:56.000789+00:00")
        );

        assert!(validate_iso_date("2024-02-29", "d").is_ok());
        assert!(validate_iso_date("2023-02-29", "d").is_err());
        assert!(validate_iso_date("2024/02/28", "d").is_err());
        assert!(validate_iso_date("2024-2-08", "d").is_err());
    }
}
