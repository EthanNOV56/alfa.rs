//! Passive declarative FactorWarehouse DTOs, lifecycle enums, config, and serialization helpers.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use alfars_core::time::Date;
use alfars_persistence::PersistenceError;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::types::{hex_digest, sha256_digest};

pub(super) const WAREHOUSE_SCHEMA_VERSION: u32 = 2;
pub(super) const WAREHOUSE_FILE_NAME: &str = "factor_warehouse_v1.json";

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

pub(super) fn normalize_opt_text(raw: &Option<String>) -> Option<String> {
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

pub(super) fn sha256_hex(input: &str) -> String {
    hex_digest(sha256_digest(input.as_bytes()))
}

pub(super) fn now_micros() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()
        .and_then(|dur| u64::try_from(dur.as_micros()).ok())
        .filter(|&us| us > 0)
        .unwrap_or(1)
}

/// Format UTC epoch microseconds as an RFC 3339 timestamp string using pure Gregorian
/// civil-calendar arithmetic (Howard Hinnant's `civil_from_days`), avoiding any `chrono` dep.
pub(super) fn format_utc_rfc3339_from_micros(micros: u64) -> Option<String> {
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

pub(super) fn sanitize_asset_class(raw: &str) -> Result<String, DeclarativeWarehouseError> {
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

pub(super) fn validate_iso_date(raw: &str, field: &str) -> Result<Date, DeclarativeWarehouseError> {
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
    pub(super) fn ledger_match_key(&self) -> String {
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
    pub(super) fn empty(asset_class: &str) -> Self {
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
