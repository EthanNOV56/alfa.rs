//! Declarative, asset-agnostic FactorWarehouse for `AlfarsLab.from_data_spec(...)` (`AF-107`).
//!
//! Keeps the frozen CR-074/W3 A-share `FactorWarehouse` surface 100% untouched while
//! providing a lightweight, durable, multi-asset warehouse with:
//! - Declarative binding via `FactorWarehouseConfig` / `lab.configure_factor_warehouse(...)`
//! - Tiered factor roles:
//!   - `role = "alpha"`: full Train-only admission gates (PIT truncation `tol = 0.0`,
//!     cumulative BH/BY-FDR shared with `TrialLedger`, `minimum_effect`, quantile monotonicity,
//!     statistical power, Paper-vs-Live diagnostics, pairwise orthogonality metadata).
//!   - `role = "context"`: strict PIT truncation `tol = 0.0`, coverage & finite-ratio hygiene,
//!     and AST synonym deduplication without unconditional monotonicity/IC rejection.
//! - Graveyard persistence: rejected candidates remain persisted with structured
//!   `admission_rejections` and remain counted in cumulative `M_cum` (never silently dropped).
//! - Anti-snooping `out_of_sample_verdict ("fresh" | "reused")` and strict Train-only
//!   OOS firewall (`window.end <= train_end <= lab.cutoff <= is_val_max_date`).
//! - Read-only Train-only Markdown / HTML catalog export.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use chrono::{Datelike, NaiveDate, Utc};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use sha2::{Digest, Sha256};
use uuid::Uuid;

use alfars_core::finmath::{norm_cdf, norm_inv_scalar};
use alfars_core::time::{Date, DateRange, Frequency, ResearchCutoff, Timestamp, TradingDate};
use alfars_expr::OperatorRegistry;

use super::AlfarsLab;
use super::error::LabError;
use super::factor_corr::{
    FactorCorrMatrixReport, FactorCorrMethod, FactorCorrRequest, compute_factor_corr_matrix,
};
use super::factor_matrix::{FactorMatrixCandidate, FactorMatrixRequest, run_factor_matrix};
use super::records::FactorValueRecord;
use super::t2_weights::{
    ExplicitExecution, ExplicitRebalance, FeeSchedule, QuantileBacktestRequest,
    run_quantile_backtest,
};
use super::trial_ledger::{FactorTrialRecord, TrialLedgerMode, TrialScopeKey, TrialSplitRole};

#[path = "declarative_warehouse_diag.rs"]
pub mod diag;

pub use diag::{
    DeclarativeWarehouseSummary, DistributionSummaryPayload, IcDecayHorizonStats, NearestPeerEntry,
    PersistedCorrMatrixView, QuantileBucketStats, QuantileProfilePayload, YearlyIcStats,
};

const WAREHOUSE_SCHEMA_VERSION: u32 = 2;
const WAREHOUSE_FILE_NAME: &str = "factor_warehouse_v1.json";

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
    use super::*;

    pub fn serialize<S: Serializer>(val: &Option<f64>, serializer: S) -> Result<S::Ok, S::Error> {
        match val {
            Some(v) if v.is_finite() => serializer.serialize_some(v),
            _ => serializer.serialize_none(),
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<f64>, D::Error> {
        Option::<f64>::deserialize(deserializer)
    }
}

/// Custom JSON codec for `f64` preserving non-finite values as `null` -> `NaN`.
mod serde_f64_or_nan {
    use super::*;

    pub fn serialize<S: Serializer>(val: &f64, serializer: S) -> Result<S::Ok, S::Error> {
        if val.is_finite() {
            serializer.serialize_f64(*val)
        } else {
            serializer.serialize_none()
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<f64, D::Error> {
        let opt = Option::<f64>::deserialize(deserializer)?;
        Ok(opt.unwrap_or(f64::NAN))
    }
}

fn sha256_hex(input: &str) -> String {
    let digest = Sha256::digest(input.as_bytes());
    let mut out = String::with_capacity(64);
    for byte in digest {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

fn now_micros() -> u64 {
    let dt = Utc::now();
    u64::try_from(dt.timestamp_micros()).unwrap_or(1)
}

fn now_rfc3339() -> String {
    Utc::now().to_rfc3339()
}

fn sanitize_asset_class(raw: &str) -> Result<String, LabError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "." || trimmed == ".." {
        return Err(LabError::Internal(format!(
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
        return Err(LabError::Internal(format!(
            "FactorWarehouse asset_class {raw:?} has no alphanumeric characters"
        )));
    }
    Ok(sanitized)
}

fn validate_iso_date(raw: &str, field: &str) -> Result<NaiveDate, LabError> {
    NaiveDate::parse_from_str(raw.trim(), "%Y-%m-%d").map_err(|e| {
        LabError::Internal(format!(
            "FactorWarehouse invalid {field} date {raw:?} (expected YYYY-MM-DD): {e}"
        ))
    })
}

fn naive_to_date(nd: NaiveDate) -> Result<Date, LabError> {
    Date::from_civil(nd.year(), nd.month() as u8, nd.day() as u8)
        .ok_or_else(|| LabError::Internal(format!("invalid civil date {nd}")))
}

fn date_to_iso(d: Date) -> String {
    NaiveDate::try_from(d)
        .map(|nd| nd.format("%Y-%m-%d").to_string())
        .unwrap_or_else(|_| format!("day-{}", d.days()))
}

fn end_of_day_timestamp(d: Date) -> Result<Timestamp, LabError> {
    let micros = u64::from(d.days() + 1)
        .checked_mul(86_400_000_000)
        .ok_or_else(|| LabError::Internal("cutoff timestamp overflow".into()))?;
    Ok(Timestamp::from_micros(micros))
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
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Alpha => "alpha",
            Self::Context => "context",
        }
    }

    pub fn parse(raw: &str) -> Result<Self, LabError> {
        match raw.trim() {
            "alpha" => Ok(Self::Alpha),
            "context" => Ok(Self::Context),
            other => Err(LabError::Internal(format!(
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

    pub fn parse_filter(raw: &str) -> Result<Option<Self>, LabError> {
        match raw.trim() {
            "any" => Ok(None),
            "sandbox" => Ok(Some(Self::Sandbox)),
            "candidate" => Ok(Some(Self::Candidate)),
            "registered" => Ok(Some(Self::Registered)),
            "rejected" => Ok(Some(Self::Rejected)),
            "invalidated" => Ok(Some(Self::Invalidated)),
            "retired" => Ok(Some(Self::Retired)),
            other => Err(LabError::Internal(format!(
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
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Valid => "valid",
            Self::Due => "due",
            Self::Invalid => "invalid",
        }
    }

    pub fn parse_filter(raw: &str) -> Result<Option<Self>, LabError> {
        match raw.trim() {
            "any" => Ok(None),
            "valid" => Ok(Some(Self::Valid)),
            "due" => Ok(Some(Self::Due)),
            "invalid" => Ok(Some(Self::Invalid)),
            other => Err(LabError::Internal(format!(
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
    pub fn validate(&self) -> Result<(), LabError> {
        if self.store_dir.as_os_str().is_empty() {
            return Err(LabError::Internal(
                "FactorWarehouseConfig.store_dir must be a non-empty path (or set ALFARS_WAREHOUSE_DIR)"
                    .into(),
            ));
        }
        sanitize_asset_class(&self.asset_class)?;
        if let Some(ref d) = self.is_val_max_date {
            validate_iso_date(d, "is_val_max_date")?;
        }
        if !matches!(self.fdr_method.as_str(), "bh" | "by") {
            return Err(LabError::Internal(format!(
                "FactorWarehouseConfig.fdr_method must be 'bh' or 'by' (got {:?})",
                self.fdr_method
            )));
        }
        if !(self.fdr_alpha.is_finite() && self.fdr_alpha > 0.0 && self.fdr_alpha < 1.0) {
            return Err(LabError::Internal(format!(
                "FactorWarehouseConfig.fdr_alpha must be in (0, 1) (got {})",
                self.fdr_alpha
            )));
        }
        if !(self.minimum_effect.is_finite() && self.minimum_effect >= 0.0) {
            return Err(LabError::Internal(format!(
                "FactorWarehouseConfig.minimum_effect must be finite >= 0 (got {})",
                self.minimum_effect
            )));
        }
        if !(self.desired_power.is_finite() && self.desired_power > 0.0 && self.desired_power < 1.0)
        {
            return Err(LabError::Internal(format!(
                "FactorWarehouseConfig.desired_power must be in (0, 1) (got {})",
                self.desired_power
            )));
        }
        if !(self.min_monotonicity.is_finite()
            && self.min_monotonicity >= -1.0
            && self.min_monotonicity <= 1.0)
        {
            return Err(LabError::Internal(format!(
                "FactorWarehouseConfig.min_monotonicity must be in [-1, 1] (got {})",
                self.min_monotonicity
            )));
        }
        if !(self.min_coverage.is_finite() && (0.0..=1.0).contains(&self.min_coverage)) {
            return Err(LabError::Internal(format!(
                "FactorWarehouseConfig.min_coverage must be in [0, 1] (got {})",
                self.min_coverage
            )));
        }
        if !(self.min_finite_ratio.is_finite() && (0.0..=1.0).contains(&self.min_finite_ratio)) {
            return Err(LabError::Internal(format!(
                "FactorWarehouseConfig.min_finite_ratio must be in [0, 1] (got {})",
                self.min_finite_ratio
            )));
        }
        if self.actor.trim().is_empty() {
            return Err(LabError::Internal(
                "FactorWarehouseConfig.actor must be non-empty".into(),
            ));
        }
        if self.family.trim().is_empty() {
            return Err(LabError::Internal(
                "FactorWarehouseConfig.family must be non-empty".into(),
            ));
        }
        if self.groups < 2 {
            return Err(LabError::Internal(format!(
                "FactorWarehouseConfig.groups must be >= 2 (got {})",
                self.groups
            )));
        }
        if self.ic_horizon == 0 {
            return Err(LabError::Internal(
                "FactorWarehouseConfig.ic_horizon must be >= 1".into(),
            ));
        }
        if self.ic_horizons.is_empty() || self.ic_horizons.contains(&0) {
            return Err(LabError::Internal(
                "FactorWarehouseConfig.ic_horizons must be non-empty with all horizons >= 1".into(),
            ));
        }
        if !matches!(self.execution.as_str(), "open" | "vwap" | "close") {
            return Err(LabError::Internal(format!(
                "FactorWarehouseConfig.execution must be 'open', 'vwap', or 'close' (got {:?})",
                self.execution
            )));
        }
        Ok(())
    }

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

    pub fn family_id(&self, family_alias: &str) -> String {
        let payload = format!("family:v1|{}|{}", self.asset_class, family_alias.trim());
        sha256_hex(&payload)
    }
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

/// Batch test / policy revision report from `DeclarativeFactorWarehouse::test_batch` / `revise_policy`.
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

/// Durable persisted attempt kept for honest cross-session `M_cum` and `revise_policy`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct AlphaAttemptRecord {
    attempt_id: String,
    release_id: String,
    definition_id: String,
    canonical_ast_hash: String,
    #[serde(default)]
    universe: String,
    family_id: String,
    eval_window: (String, String),
    #[serde(default, with = "serde_f64_or_nan")]
    effective_p_value: f64,
    #[serde(default, with = "serde_opt_f64")]
    raw_p_value: Option<f64>,
    #[serde(default, with = "serde_opt_f64")]
    mean_ic: Option<f64>,
    #[serde(default, with = "serde_opt_f64")]
    std_rank_ic: Option<f64>,
    #[serde(default)]
    scored_days: Option<usize>,
    #[serde(default, with = "serde_opt_f64")]
    hac_t: Option<f64>,
    #[serde(default, with = "serde_opt_f64")]
    monotonicity: Option<f64>,
    #[serde(default, with = "serde_opt_f64")]
    coverage: Option<f64>,
    #[serde(default, with = "serde_opt_f64")]
    finite_ratio: Option<f64>,
    #[serde(default, with = "serde_opt_f64")]
    truncation_max_diff: Option<f64>,
    #[serde(default, with = "serde_opt_f64")]
    paper_return_ann: Option<f64>,
    #[serde(default, with = "serde_opt_f64")]
    live_return_ann: Option<f64>,
    #[serde(default, with = "serde_opt_f64")]
    paper_vs_live_gap: Option<f64>,
    #[serde(default, with = "serde_opt_f64")]
    max_peer_corr: Option<f64>,
    power_status: DeclarativePowerStatus,
    out_of_sample_verdict: DeclarativeOosVerdict,
    evaluation_failed: bool,
    recorded_at_micros: u64,
}

impl AlphaAttemptRecord {
    fn hypothesis_key(&self) -> String {
        format!(
            "{}|{}|{}|{}",
            self.eval_window.0, self.eval_window.1, self.universe, self.canonical_ast_hash
        )
    }

    fn ledger_match_key(&self) -> String {
        format!(
            "{}|{}|{}",
            self.eval_window.0, self.eval_window.1, self.canonical_ast_hash
        )
    }
}

/// On-disk atomic JSON state for one `(store_dir, asset_class)` declarative factor warehouse.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct WarehouseStateFile {
    schema_version: u32,
    asset_class: String,
    next_factor_id: u64,
    next_event_seq: u64,
    policies: BTreeMap<String, DeclarativeFamilyPolicy>,
    /// `release_id -> current DeclarativeFactorRecord`
    current: BTreeMap<String, DeclarativeFactorRecord>,
    /// `release_id -> chronological Vec<DeclarativeFactorRecord>`
    history: BTreeMap<String, Vec<DeclarativeFactorRecord>>,
    /// `release_id -> Vec<DeclarativeAliasRecord>`
    aliases: BTreeMap<String, Vec<DeclarativeAliasRecord>>,
    /// `(definition_id, universe) -> release_id` for latest revision lookup
    def_universe_to_release: BTreeMap<String, String>,
    /// All alpha hypothesis attempts (accepted + graveyard-rejected) for honest `M_cum` & `revise_policy`.
    alpha_attempts: Vec<AlphaAttemptRecord>,
    /// External TrialLedger alpha trials observed by this warehouse (`"{start}|{end}|{ast_hash}" -> p_value`),
    /// retained across sessions so `revise_policy` and `list()` can never shrink `M_cum`.
    #[serde(default)]
    external_ledger_trials: BTreeMap<String, f64>,
    /// Set of `"{definition_id}|{eval_window.0}|{eval_window.1}"` keys already tested for anti-snooping.
    tested_windows: BTreeSet<String>,
    /// Persisted Train/Val OOS firewall ceiling (`AF-111`/`AF-112`).
    #[serde(default)]
    is_val_max_date: Option<String>,
    /// Last atomic mutation timestamp in epoch microseconds (`AF-111`/`AF-112`).
    #[serde(default)]
    last_updated_micros: u64,
    /// Persisted Train-only pairwise Spearman correlation matrix snapshot (`AF-111`/`AF-112`).
    #[serde(default)]
    corr_snapshot: Option<diag::PersistedCorrSnapshot>,
}

impl WarehouseStateFile {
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

fn read_file_stamp(path: &Path) -> Result<FileStamp, LabError> {
    let meta = fs::metadata(path).map_err(|e| {
        LabError::Internal(format!(
            "declarative FactorWarehouse metadata failed ({}): {e}",
            path.display()
        ))
    })?;
    let mtime_nanos = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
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
    state: WarehouseStateFile,
}

fn config_from_persisted_state(
    store_dir: PathBuf,
    asset_class: &str,
    state: &WarehouseStateFile,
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

/// RAII scope guard that temporarily clamps `lab.cutoff` and `lab.data_range`
/// (clearing session caches on both entry and exit) and unconditionally restores
/// original bounds on drop — even across panics/unwinds.
struct LabWindowGuard<'a> {
    lab: &'a mut AlfarsLab,
    orig_cutoff: Option<Timestamp>,
    orig_data_range: Option<DateRange>,
}

impl<'a> LabWindowGuard<'a> {
    fn clamp_to(
        lab: &'a mut AlfarsLab,
        end_date: Date,
        fallback_start: Date,
    ) -> Result<Self, LabError> {
        let orig_cutoff = lab.cutoff;
        let orig_data_range = lab.data_range;
        let end_ts = end_of_day_timestamp(end_date)?;
        let clamped_cutoff = match orig_cutoff {
            Some(c) if c < end_ts => Some(c),
            _ => Some(end_ts),
        };
        let clamped_start = orig_data_range.map_or(fallback_start, |dr| dr.start().min(end_date));
        let clamped_range = DateRange::new(clamped_start, end_date)
            .or_else(|| DateRange::new(end_date, end_date))
            .ok_or_else(|| LabError::Internal("invalid clamped DateRange".into()))?;
        lab.set_cutoff_raw_internal(clamped_cutoff);
        lab.set_data_range_raw_internal(Some(clamped_range));
        Ok(Self {
            lab,
            orig_cutoff,
            orig_data_range,
        })
    }
}

impl Drop for LabWindowGuard<'_> {
    fn drop(&mut self) {
        self.lab.set_cutoff_raw_internal(self.orig_cutoff);
        self.lab.set_data_range_raw_internal(self.orig_data_range);
    }
}

/// Thread-safe handle to a declarative `FactorWarehouse` (either read-write bound to an
/// `AlfarsLab` or standalone read-only opened via `open_readonly` without market data).
pub struct DeclarativeFactorWarehouse {
    config: DeclarativeWarehouseConfig,
    sanitized_asset: String,
    read_only: bool,
    state_lock: Mutex<Option<CachedWarehouseState>>,
}

impl DeclarativeFactorWarehouse {
    /// Construct and validate a declarative warehouse handle (ensures store dir on first write).
    pub fn new(config: DeclarativeWarehouseConfig) -> Result<Self, LabError> {
        config.validate()?;
        let sanitized_asset = sanitize_asset_class(&config.asset_class)?;
        Ok(Self {
            config,
            sanitized_asset,
            read_only: false,
            state_lock: Mutex::new(None),
        })
    }

    /// Open an existing declarative `FactorWarehouse` in standalone read-only mode (`AF-111`).
    ///
    /// Requires zero `AlfarsLab` / market-data dependencies and fails closed if `store_dir`
    /// or `<store_dir>/<asset_class>/factor_warehouse_v1.json` does not exist.
    pub fn open_readonly(store_dir: PathBuf, asset_class: &str) -> Result<Self, LabError> {
        if store_dir.as_os_str().is_empty() || !store_dir.exists() || !store_dir.is_dir() {
            return Err(LabError::Internal(format!(
                "FactorWarehouse store_dir does not exist (not found): {}",
                store_dir.display()
            )));
        }
        let sanitized_asset = sanitize_asset_class(asset_class)?;
        let state_path = store_dir.join(&sanitized_asset).join(WAREHOUSE_FILE_NAME);
        if !state_path.exists() || !state_path.is_file() {
            return Err(LabError::Internal(format!(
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
            read_only: true,
            state_lock: Mutex::new(Some(CachedWarehouseState { stamp, state })),
        })
    }

    /// Discover all asset-class subdirectories under `store_dir` containing a persisted
    /// `factor_warehouse_v1.json` warehouse (`AF-111`). Fails closed if `store_dir` is missing.
    pub fn list_asset_classes(store_dir: &Path) -> Result<Vec<String>, LabError> {
        if store_dir.as_os_str().is_empty() || !store_dir.exists() {
            return Err(LabError::Internal(format!(
                "FactorWarehouse store_dir does not exist (not found): {}",
                store_dir.display()
            )));
        }
        if !store_dir.is_dir() {
            return Err(LabError::Internal(format!(
                "FactorWarehouse store_dir is not a directory: {}",
                store_dir.display()
            )));
        }
        let entries = fs::read_dir(store_dir).map_err(|e| {
            LabError::Internal(format!(
                "FactorWarehouse list_asset_classes read_dir failed ({}): {e}",
                store_dir.display()
            ))
        })?;
        let mut assets = Vec::new();
        for entry_res in entries {
            let entry = entry_res.map_err(|e| {
                LabError::Internal(format!(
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

    /// Returns `true` when this handle was opened via `open_readonly` and forbids mutations.
    pub fn is_read_only(&self) -> bool {
        self.read_only
    }

    pub fn config(&self) -> &DeclarativeWarehouseConfig {
        &self.config
    }

    fn ensure_writable(&self) -> Result<(), LabError> {
        if self.read_only {
            return Err(LabError::Internal(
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

    fn parse_state_file(path: &Path) -> Result<WarehouseStateFile, LabError> {
        let raw = fs::read_to_string(path).map_err(|e| {
            LabError::Internal(format!(
                "declarative FactorWarehouse read failed ({}): {e}",
                path.display()
            ))
        })?;
        let state: WarehouseStateFile = serde_json::from_str(&raw).map_err(|e| {
            LabError::Internal(format!(
                "declarative FactorWarehouse JSON parse failed ({}): {e}",
                path.display()
            ))
        })?;
        if state.schema_version != 1 && state.schema_version != WAREHOUSE_SCHEMA_VERSION {
            return Err(LabError::Internal(format!(
                "unsupported declarative FactorWarehouse schema_version {} (expected 1 or {WAREHOUSE_SCHEMA_VERSION})",
                state.schema_version
            )));
        }
        Ok(state)
    }

    fn load_state_cached(
        &self,
        cache_slot: &mut Option<CachedWarehouseState>,
    ) -> Result<(WarehouseStateFile, bool), LabError> {
        let path = self.state_path();
        if !path.exists() {
            if self.read_only {
                return Err(LabError::Internal(format!(
                    "declarative FactorWarehouse state file not found ({})",
                    path.display()
                )));
            }
            let was_cached = cache_slot.take().is_some();
            return Ok((
                WarehouseStateFile::empty(&self.config.asset_class),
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
    pub fn reload(&self) -> Result<bool, LabError> {
        let mut cache_slot = self
            .state_lock
            .lock()
            .map_err(|_| LabError::Internal("declarative FactorWarehouse lock poisoned".into()))?;
        let (_state, reloaded) = self.load_state_cached(&mut cache_slot)?;
        Ok(reloaded)
    }

    fn save_state_atomic(
        &self,
        state: &mut WarehouseStateFile,
        cache_slot: &mut Option<CachedWarehouseState>,
    ) -> Result<(), LabError> {
        self.ensure_writable()?;
        state.schema_version = WAREHOUSE_SCHEMA_VERSION;
        state.last_updated_micros = now_micros();
        if self.config.is_val_max_date.is_some() {
            state.is_val_max_date = self.config.is_val_max_date.clone();
        }
        let path = self.state_path();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| {
                LabError::Internal(format!(
                    "declarative FactorWarehouse mkdir failed ({}): {e}",
                    parent.display()
                ))
            })?;
        }
        let encoded = serde_json::to_vec_pretty(state).map_err(|e| {
            LabError::Internal(format!("declarative FactorWarehouse encode failed: {e}"))
        })?;
        let parent = path.parent().unwrap_or_else(|| Path::new("."));
        let tmp_name = format!(".{WAREHOUSE_FILE_NAME}.tmp.{}", Uuid::new_v4());
        let tmp_path = parent.join(tmp_name);
        {
            let mut file = File::create(&tmp_path).map_err(|e| {
                LabError::Internal(format!(
                    "declarative FactorWarehouse temp create failed ({}): {e}",
                    tmp_path.display()
                ))
            })?;
            file.write_all(&encoded).map_err(|e| {
                LabError::Internal(format!(
                    "declarative FactorWarehouse temp write failed ({}): {e}",
                    tmp_path.display()
                ))
            })?;
            file.sync_all().map_err(|e| {
                LabError::Internal(format!(
                    "declarative FactorWarehouse temp sync failed ({}): {e}",
                    tmp_path.display()
                ))
            })?;
        }
        if path.exists() && cfg!(windows) {
            // On Windows, `fs::rename` fails if destination already exists unless replaced.
            let backup = parent.join(format!(".{WAREHOUSE_FILE_NAME}.bak.{}", Uuid::new_v4()));
            if let Err(e) = fs::rename(&path, &backup) {
                let _cleanup = fs::remove_file(&tmp_path);
                return Err(LabError::Internal(format!(
                    "declarative FactorWarehouse atomic swap backup failed: {e}"
                )));
            }
            if let Err(e) = fs::rename(&tmp_path, &path) {
                let _restore = fs::rename(&backup, &path);
                let _cleanup = fs::remove_file(&tmp_path);
                return Err(LabError::Internal(format!(
                    "declarative FactorWarehouse atomic swap rename failed: {e}"
                )));
            }
            let _cleanup = fs::remove_file(&backup);
        } else {
            fs::rename(&tmp_path, &path).map_err(|e| {
                let _cleanup = fs::remove_file(&tmp_path);
                LabError::Internal(format!(
                    "declarative FactorWarehouse atomic rename failed ({} -> {}): {e}",
                    tmp_path.display(),
                    path.display()
                ))
            })?;
        }
        *cache_slot = read_file_stamp(&path)
            .ok()
            .map(|stamp| CachedWarehouseState {
                stamp,
                state: state.clone(),
            });
        Ok(())
    }

    /// Canonicalize an expression via `alfars-expr`, rejecting any lookahead label-only ops.
    fn canonicalize_candidate(
        &self,
        input: &DeclarativeCandidateInput,
    ) -> Result<(String, String, String, String, Vec<String>), LabError> {
        let name = input.name.trim();
        let expr = input.expression.trim();
        if name.is_empty() || expr.is_empty() {
            return Err(LabError::Internal(
                "FactorCandidate name and expression must be non-empty".into(),
            ));
        }
        if !matches!(input.direction.as_str(), "long" | "reverse") {
            return Err(LabError::Internal(format!(
                "FactorCandidate direction must be 'long' or 'reverse' (got {:?})",
                input.direction
            )));
        }
        crate::strat_label::reject_label_only_ops(expr)?;
        let operators = OperatorRegistry::platform();
        let checked = alfars_expr::parse_checked_program(expr, &operators).map_err(|e| {
            LabError::Internal(format!("factor expression {name:?} parse failed: {e:?}"))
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

    #[allow(clippy::too_many_arguments)]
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

    fn reserve_in_state(
        &self,
        state: &mut WarehouseStateFile,
        input: &DeclarativeCandidateInput,
    ) -> Result<DeclarativeReservation, LabError> {
        let (_canonical_expr, ast_hash, universe, direction, tags) =
            self.canonicalize_candidate(input)?;
        let revision = if let Some(ref sup) = input.supersedes {
            if let Some(prev) = state.current.get(sup) {
                // Bump revision deterministically above predecessor
                let prev_count = state.history.get(&prev.release_id).map_or(1, Vec::len);
                u32::try_from(prev_count.saturating_add(1)).unwrap_or(2)
            } else {
                return Err(LabError::Internal(format!(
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

    /// Reserve a factor candidate (performing canonical AST synonym deduplication).
    pub fn reserve(
        &self,
        input: &DeclarativeCandidateInput,
    ) -> Result<DeclarativeReservation, LabError> {
        self.ensure_writable()?;
        let mut cache_slot = self
            .state_lock
            .lock()
            .map_err(|_| LabError::Internal("declarative FactorWarehouse lock poisoned".into()))?;
        let (mut state, _) = self.load_state_cached(&mut cache_slot)?;
        let res = self.reserve_in_state(&mut state, input)?;
        self.save_state_atomic(&mut state, &mut cache_slot)?;
        Ok(res)
    }

    /// Retrieve current record for `release_id`.
    pub fn get(&self, release_id: &str) -> Result<DeclarativeFactorRecord, LabError> {
        let mut cache_slot = self
            .state_lock
            .lock()
            .map_err(|_| LabError::Internal("declarative FactorWarehouse lock poisoned".into()))?;
        let (state, _) = self.load_state_cached(&mut cache_slot)?;
        state.current.get(release_id).cloned().ok_or_else(|| {
            LabError::Internal(format!(
                "factor release_id {release_id:?} not found in declarative FactorWarehouse"
            ))
        })
    }

    /// Paginated chronological decision history for `release_id`.
    pub fn history(
        &self,
        release_id: &str,
        after_event_id: Option<&str>,
        limit: usize,
    ) -> Result<DeclarativeFactorHistory, LabError> {
        let mut cache_slot = self
            .state_lock
            .lock()
            .map_err(|_| LabError::Internal("declarative FactorWarehouse lock poisoned".into()))?;
        let (state, _) = self.load_state_cached(&mut cache_slot)?;
        let current = state.current.get(release_id).cloned().ok_or_else(|| {
            LabError::Internal(format!(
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

    /// Paginated synonym aliases registered under `release_id`.
    pub fn aliases(
        &self,
        release_id: &str,
        after_candidate_id: Option<&str>,
        limit: usize,
    ) -> Result<Vec<DeclarativeAliasRecord>, LabError> {
        let mut cache_slot = self
            .state_lock
            .lock()
            .map_err(|_| LabError::Internal("declarative FactorWarehouse lock poisoned".into()))?;
        let (state, _) = self.load_state_cached(&mut cache_slot)?;
        if !state.current.contains_key(release_id) {
            return Err(LabError::Internal(format!(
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

    /// Filtered keyset-paginated listing across lifecycle, freshness, family, tags, and role.
    #[allow(clippy::too_many_arguments)]
    pub fn list(
        &self,
        status: Option<DeclarativeLifecycle>,
        freshness: Option<DeclarativeFreshness>,
        family_id: Option<&str>,
        tags: &[String],
        role: Option<FactorRole>,
        after_release_id: Option<&str>,
        limit: usize,
    ) -> Result<DeclarativeFactorPage, LabError> {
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

    /// Extended filtered keyset-paginated listing adding `pillar` (exact case-insensitive)
    /// and `search` (case-insensitive substring over name/id/expression/pillar/hypothesis/tags)
    /// (`AF-111`).
    #[allow(clippy::too_many_arguments)]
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
    ) -> Result<DeclarativeFactorPage, LabError> {
        let status_filter = DeclarativeLifecycle::parse_filter(status)?;
        let freshness_filter = DeclarativeFreshness::parse_filter(freshness)?;
        let mut cache_slot = self
            .state_lock
            .lock()
            .map_err(|_| LabError::Internal("declarative FactorWarehouse lock poisoned".into()))?;
        let (state, _) = self.load_state_cached(&mut cache_slot)?;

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
            state.asset_class
        };

        Ok(DeclarativeFactorPage {
            records,
            next_after_release_id,
            m_cum,
            asset_class,
        })
    }

    /// Return a read-only overview summary for this warehouse (`AF-111`).
    pub fn summary(&self) -> Result<DeclarativeWarehouseSummary, LabError> {
        let mut cache_slot = self
            .state_lock
            .lock()
            .map_err(|_| LabError::Internal("declarative FactorWarehouse lock poisoned".into()))?;
        let (state, _) = self.load_state_cached(&mut cache_slot)?;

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
        let last_updated_iso = if last_updated_micros > 0 {
            i64::try_from(last_updated_micros)
                .ok()
                .and_then(chrono::DateTime::from_timestamp_micros)
                .map(|dt| dt.to_rfc3339())
        } else {
            None
        };

        Ok(DeclarativeWarehouseSummary {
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
        })
    }

    /// Read the persisted Train-only pairwise Spearman correlation matrix filtered by
    /// `role` and `status` (`"any"` or lifecycle state), returning `Ok(None)` if no
    /// snapshot exists or `< 2` factors match (`AF-111`). Zero market-data access.
    pub fn corr_matrix_with_meta(
        &self,
        role: Option<FactorRole>,
        status: &str,
    ) -> Result<Option<PersistedCorrMatrixView>, LabError> {
        let status_filter = DeclarativeLifecycle::parse_filter(status)?;
        let mut cache_slot = self
            .state_lock
            .lock()
            .map_err(|_| LabError::Internal("declarative FactorWarehouse lock poisoned".into()))?;
        let (state, _) = self.load_state_cached(&mut cache_slot)?;
        let Some(ref snap) = state.corr_snapshot else {
            return Ok(None);
        };
        Ok(diag::filter_corr_snapshot(
            snap,
            &state.current,
            role,
            status_filter,
        ))
    }

    /// Read the persisted Train-only pairwise Spearman correlation matrix as a row-major
    /// `FactorCorrMatrixReport` (`AF-111`). Zero market-data access.
    pub fn corr_matrix(
        &self,
        role: Option<FactorRole>,
        status: &str,
    ) -> Result<Option<FactorCorrMatrixReport>, LabError> {
        let Some(view) = self.corr_matrix_with_meta(role, status)? else {
            return Ok(None);
        };
        let k = view.display_names.len();
        let mut values = Vec::with_capacity(k * k);
        let mut valid_days = Vec::with_capacity(k * k);
        for i in 0..k {
            for j in 0..k {
                let v = view
                    .matrix
                    .get(i)
                    .and_then(|r| r.get(j))
                    .copied()
                    .unwrap_or(f64::NAN);
                let n = view
                    .n_obs
                    .get(i)
                    .and_then(|r| r.get(j))
                    .copied()
                    .unwrap_or(0);
                values.push(v);
                valid_days.push(n);
            }
        }
        Ok(Some(FactorCorrMatrixReport {
            names: view.display_names,
            values,
            valid_days,
            method: FactorCorrMethod::Spearman,
            max_abs_offdiag: view.max_abs_offdiag,
        }))
    }

    /// Revise multiple-testing / admission policy for a family and re-score all persisted attempts
    /// without re-evaluating market data.
    ///
    /// `extra_external_trials` merges any live `TrialLedger` records (`(ledger_match_key, p_value)`)
    /// with persisted external trials so `M_cum` can never shrink across policy revisions.
    #[allow(clippy::too_many_arguments)]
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
    ) -> Result<DeclarativeFactorBatchReport, LabError> {
        self.ensure_writable()?;
        if !matches!(fdr_method, "bh" | "by") {
            return Err(LabError::Internal(format!(
                "fdr_method must be 'bh' or 'by' (got {fdr_method:?})"
            )));
        }
        if !(fdr_alpha.is_finite() && fdr_alpha > 0.0 && fdr_alpha < 1.0) {
            return Err(LabError::Internal(format!(
                "fdr_alpha must be in (0, 1) (got {fdr_alpha})"
            )));
        }
        if !(minimum_effect.is_finite() && minimum_effect >= 0.0) {
            return Err(LabError::Internal(format!(
                "minimum_effect must be finite >= 0 (got {minimum_effect})"
            )));
        }
        if !(desired_power.is_finite() && desired_power > 0.0 && desired_power < 1.0) {
            return Err(LabError::Internal(format!(
                "desired_power must be in (0, 1) (got {desired_power})"
            )));
        }
        if let Some(mono) = min_monotonicity
            && !(mono.is_finite() && (-1.0..=1.0).contains(&mono))
        {
            return Err(LabError::Internal(format!(
                "min_monotonicity must be in [-1, 1] (got {mono})"
            )));
        }
        if actor.trim().is_empty() || reason.trim().is_empty() {
            return Err(LabError::Internal(
                "actor and reason must be non-empty".into(),
            ));
        }

        let mut cache_slot = self
            .state_lock
            .lock()
            .map_err(|_| LabError::Internal("declarative FactorWarehouse lock poisoned".into()))?;
        let (mut state, _) = self.load_state_cached(&mut cache_slot)?;

        for (k, p) in extra_external_trials {
            let clamped = if p.is_finite() {
                p.clamp(0.0, 1.0)
            } else {
                1.0
            };
            state.external_ledger_trials.insert(k.clone(), clamped);
        }

        // Allow passing either family_id hash or family alias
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

        // Recompute BH/BY q-values over ALL unique alpha attempts + external TrialLedger trials.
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

        // Find latest attempt per release_id in this family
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
            // Recompute power_status under revised (fdr_alpha, desired_power) when raw stats are available.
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

    #[allow(clippy::too_many_arguments)]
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
    ) -> Result<DeclarativeFactorBatchReport, LabError> {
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

    /// Export a strictly Train-only read-only catalog report in `"markdown"` or `"html"` format.
    pub fn export_catalog(
        &self,
        format: &str,
        role: Option<FactorRole>,
        include_graveyard: bool,
    ) -> Result<String, LabError> {
        if !matches!(format, "markdown" | "md" | "html") {
            return Err(LabError::Internal(format!(
                "export_catalog format must be 'markdown' or 'html' (got {format:?})"
            )));
        }
        let page = self.list(None, None, None, &[], role, None, usize::MAX)?;
        let render_cfg = if self.read_only {
            let mut cache_slot = self.state_lock.lock().map_err(|_| {
                LabError::Internal("declarative FactorWarehouse lock poisoned".into())
            })?;
            let (state, _) = self.load_state_cached(&mut cache_slot)?;
            config_from_persisted_state(
                self.config.store_dir.clone(),
                &self.config.asset_class,
                &state,
            )
        } else {
            self.config.clone()
        };
        if format == "html" {
            Ok(render_catalog_html(&render_cfg, &page, include_graveyard))
        } else {
            Ok(render_catalog_markdown(
                &render_cfg,
                &page,
                include_graveyard,
            ))
        }
    }
}

/// Optional per-call overrides for `lab.factor.test_batch(...)` on declarative warehouse.
#[derive(Debug, Clone, Default)]
pub struct DeclarativeBatchOptions {
    pub fdr_alpha: Option<f64>,
    pub reason: Option<String>,
    pub window: Option<(String, String)>,
    pub train_end: Option<String>,
    pub groups: Option<usize>,
    pub ic_horizon: Option<usize>,
    pub execution: Option<String>,
    pub default_mask: Option<String>,
    pub actor: Option<String>,
    pub family: Option<String>,
}

/// Execute a policy revision on `AlfarsLab`, pulling live `TrialLedger` records
/// (fail-closed) so `M_cum` can never shrink or launder rejected factors across sessions.
#[allow(clippy::too_many_arguments)]
pub fn run_declarative_revise_policy(
    lab: &AlfarsLab,
    family_id: &str,
    fdr_method: &str,
    fdr_alpha: f64,
    minimum_effect: f64,
    desired_power: f64,
    min_monotonicity: Option<f64>,
    actor: &str,
    reason: &str,
) -> Result<DeclarativeFactorBatchReport, LabError> {
    let wh = lab.declarative_factor_warehouse().ok_or_else(|| {
        LabError::Internal(
            "FactorWarehouse is not configured; call lab.configure_factor_warehouse(store_dir, asset_class=...) first".into(),
        )
    })?;
    let mut live_external: Vec<(String, f64)> = Vec::new();
    if lab.trial_ledger_mode() != TrialLedgerMode::Off {
        let asset_class = lab.trial_ledger().map_or_else(
            || wh.config().asset_class.clone(),
            |l| l.config().asset_class.clone(),
        );
        let scope_key = TrialScopeKey {
            asset_class,
            split_role: TrialSplitRole::Train,
            window_start: String::new(),
            window_end: String::new(),
        };
        let summary = lab.query_factor_ledger(&scope_key)?;
        for entry in summary.entries {
            let p = if entry.record.p_value.is_finite() {
                entry.record.p_value.clamp(0.0, 1.0)
            } else {
                1.0
            };
            let key = format!(
                "{}|{}|{}",
                entry.record.eval_window.0,
                entry.record.eval_window.1,
                entry.record.canonical_expr_ast_hash
            );
            live_external.push((key, p));
        }
    }
    wh.revise_policy_with_external_trials(
        family_id,
        fdr_method,
        fdr_alpha,
        minimum_effect,
        desired_power,
        min_monotonicity,
        actor,
        reason,
        &live_external,
    )
}

/// Execute a full Train-only declarative admission batch on `AlfarsLab`.
///
/// Enforces:
/// 1. Strict OOS/PIT firewall: `eval_window.end <= train_end <= lab.cutoff <= is_val_max_date`
///    and requires an active `lab.cutoff` upfront (fail-closed).
/// 2. AST synonym deduplication (`exact_alias`) and label-op rejection (`fwd_ret` forbidden).
/// 3. Tiered roles (`role="alpha"` vs `role="context"`).
/// 4. Cutoff-clamped evaluation (`<= eval_window.end`) + internal cutoff-truncated PIT invariance
///    check (`tol = 0.0`, non-bypassable when `require_truncation_audit = true`).
/// 5. Shared honest cumulative `M_cum` with `TrialLedger` (fail-closed, persisted across revisions).
/// 6. Graveyard persistence for all rejected / evaluation-failed candidates.
pub fn run_declarative_test_batch(
    lab: &mut AlfarsLab,
    candidates: &[DeclarativeCandidateInput],
    opts: &DeclarativeBatchOptions,
) -> Result<DeclarativeFactorBatchReport, LabError> {
    if candidates.is_empty() {
        return Err(LabError::Internal(
            "test_batch requires at least one candidate".into(),
        ));
    }

    let config = {
        let wh = lab.declarative_factor_warehouse().ok_or_else(|| {
            LabError::Internal(
                "FactorWarehouse is not configured; call lab.configure_factor_warehouse(store_dir, asset_class=...) first".into(),
            )
        })?;
        wh.ensure_writable()?;
        wh.config().clone()
    };

    let eff_alpha = opts.fdr_alpha.unwrap_or(config.fdr_alpha);
    if !(eff_alpha.is_finite() && eff_alpha > 0.0 && eff_alpha < 1.0) {
        return Err(LabError::Internal(format!(
            "fdr_alpha must be in (0, 1) (got {eff_alpha})"
        )));
    }
    let eff_groups = opts.groups.unwrap_or(config.groups);
    if eff_groups < 2 {
        return Err(LabError::Internal(format!(
            "groups must be >= 2 (got {eff_groups})"
        )));
    }
    let eff_horizon = opts.ic_horizon.unwrap_or(config.ic_horizon);
    if eff_horizon == 0 {
        return Err(LabError::Internal("ic_horizon must be >= 1".into()));
    }
    let eff_exec_str = opts
        .execution
        .as_deref()
        .unwrap_or(config.execution.as_str());
    let eff_exec = match eff_exec_str {
        "open" => ExplicitExecution::Open,
        "vwap" => ExplicitExecution::Vwap,
        "close" => ExplicitExecution::Close,
        other => {
            return Err(LabError::Internal(format!(
                "execution must be 'open', 'vwap', or 'close' (got {other:?})"
            )));
        }
    };
    let eff_family_alias = opts
        .family
        .as_deref()
        .unwrap_or(config.family.as_str())
        .trim()
        .to_string();
    let eff_actor = opts
        .actor
        .as_deref()
        .unwrap_or(config.actor.as_str())
        .trim()
        .to_string();
    let eff_reason = opts
        .reason
        .as_deref()
        .unwrap_or("declarative factor batch test")
        .trim()
        .to_string();

    // 1. Require active lab.cutoff upfront (fail-closed) & strictly validate Train-only eval_window.
    // Note: AlfarsLab stores cutoff as exclusive next-day midnight ((d + 1) * 86_400_000_000),
    // so subtracting 1 microsecond recovers the exact inclusive cutoff date (matching audit_truncation).
    let Some(cutoff_ts) = lab.cutoff else {
        return Err(LabError::Internal(
            "FactorWarehouse test_batch requires an active research cutoff (set_cutoff / cutoff=...)"
                .into(),
        ));
    };
    let lab_cutoff_date: Option<NaiveDate> = {
        let last_micros = cutoff_ts.micros().saturating_sub(1);
        chrono::DateTime::from_timestamp_micros(last_micros as i64).map(|dt| dt.date_naive())
    };
    let raw_eval_window = resolve_and_enforce_train_window(
        lab,
        opts.window.as_ref(),
        opts.train_end.as_deref(),
        lab_cutoff_date,
        config.is_val_max_date.as_deref(),
    )?;
    let win_start_nd = validate_iso_date(&raw_eval_window.0, "window[0]")?;
    let raw_win_end_nd = validate_iso_date(&raw_eval_window.1, "window[1]")?;
    let win_start_date = naive_to_date(win_start_nd)?;
    let raw_win_end_date = naive_to_date(raw_win_end_nd)?;
    // AF-110: after the fail-closed OOS firewall passes on raw window[1], snap the
    // effective end date strictly downward to the last admitted trading session in
    // [window[0], window[1]] <= lab.as_of (matching AF-041 semantics) so no internal
    // PanelSpec, quantile backtest, truncation probe, or metadata record ever receives
    // an unsnapped weekend/holiday end date.
    let win_end_date =
        snap_window_end_to_trading_session(lab, win_start_date, raw_win_end_date, cutoff_ts)?;
    let eval_window = (raw_eval_window.0.clone(), date_to_iso(win_end_date));
    let win_end_ts = end_of_day_timestamp(win_end_date)?;

    // 2. Reserve all candidates first (holding the bound warehouse lock during load/reserve).
    let mut state = {
        let wh = lab
            .declarative_factor_warehouse()
            .ok_or_else(|| LabError::Internal("FactorWarehouse is not configured".into()))?;
        let mut cache_slot = wh
            .state_lock
            .lock()
            .map_err(|_| LabError::Internal("declarative FactorWarehouse lock poisoned".into()))?;
        let (st, _) = wh.load_state_cached(&mut cache_slot)?;
        st
    };

    let family_id = config.family_id(&eff_family_alias);
    let mut eff_config = config.clone();
    eff_config.fdr_alpha = eff_alpha;
    let policy_id = eff_config.policy_id(&family_id);
    let at = now_micros();

    let policy = DeclarativeFamilyPolicy {
        family_id: family_id.clone(),
        family_alias: eff_family_alias.clone(),
        policy_id: policy_id.clone(),
        fdr_method: eff_config.fdr_method.clone(),
        fdr_alpha: eff_alpha,
        minimum_effect: eff_config.minimum_effect,
        desired_power: eff_config.desired_power,
        min_monotonicity: eff_config.min_monotonicity,
        min_coverage: eff_config.min_coverage,
        min_finite_ratio: eff_config.min_finite_ratio,
        require_truncation_audit: eff_config.require_truncation_audit,
        actor: eff_actor.clone(),
        reason: eff_reason.clone(),
        updated_at_micros: at,
    };
    state.policies.insert(family_id.clone(), policy.clone());

    let mut prepared_items: Vec<(DeclarativeCandidateInput, DeclarativeReservation, bool)> =
        Vec::with_capacity(candidates.len());
    let mut seen_rel_in_batch: BTreeSet<String> = BTreeSet::new();

    {
        let wh = lab
            .declarative_factor_warehouse()
            .ok_or_else(|| LabError::Internal("FactorWarehouse is not configured".into()))?;
        for cand in candidates {
            let mut normalized = cand.clone();
            // B5: treat unset or placeholder "default" universe as falling back to opts.default_mask.
            let is_unspecified_univ = normalized
                .universe
                .as_deref()
                .is_none_or(|u| u.trim().is_empty() || u.trim() == "default");
            if is_unspecified_univ && opts.default_mask.is_some() {
                normalized.universe = opts.default_mask.clone();
            }
            let reservation = wh.reserve_in_state(&mut state, &normalized)?;
            let is_intra_alias = !seen_rel_in_batch.insert(reservation.release_id.clone());
            prepared_items.push((normalized, reservation, is_intra_alias));
        }
    }

    // 3. Evaluate each unique representative candidate strictly clamped to `<= win_end_date`.
    struct EvalOutcome {
        record_opt: Option<FactorValueRecord>,
        mean_ic: Option<f64>,
        std_rank_ic: Option<f64>,
        scored_days: Option<usize>,
        hac_t: Option<f64>,
        raw_p_value: Option<f64>,
        effective_p_value: f64,
        monotonicity: Option<f64>,
        coverage: Option<f64>,
        finite_ratio: Option<f64>,
        truncation_max_diff: Option<f64>,
        paper_return_ann: Option<f64>,
        live_return_ann: Option<f64>,
        paper_vs_live_gap: Option<f64>,
        power_status: DeclarativePowerStatus,
        evaluation_failed: bool,
        failure_detail: Option<String>,
        ic_decay: Option<BTreeMap<usize, IcDecayHorizonStats>>,
        rank_autocorr: Option<f64>,
        yearly_ic: Option<BTreeMap<String, YearlyIcStats>>,
        quantile_profile: Option<QuantileProfilePayload>,
        distribution_summary: Option<DistributionSummaryPayload>,
    }

    let mut eval_by_release: HashMap<String, EvalOutcome> = HashMap::new();
    let eff_bytes = lab.budget_max_bytes().unwrap_or(8_589_934_592);
    let eff_threads = lab.budget_max_threads();

    for (cand, res, is_intra_alias) in &prepared_items {
        if *is_intra_alias {
            continue;
        }
        let mask_opt = cand
            .universe
            .as_deref()
            .filter(|u| !u.is_empty() && *u != "default");

        let mat_cand = FactorMatrixCandidate {
            key: res.release_id.clone(),
            aliases: Vec::new(),
            name: cand.name.clone(),
            expression: cand.expression.clone(),
            direction: cand.direction.clone(),
            class: None,
            factor_id: None,
        };
        let cand_slice = [mat_cand];
        let mat_req = FactorMatrixRequest {
            universe: None,
            mask: mask_opt,
            frequency: Frequency::D1,
            market: "CN",
            candidates: &cand_slice,
            max_task_allocation_bytes: eff_bytes,
            max_threads: eff_threads,
            cache_dir: None,
            caller_retained_bytes: 0,
        };

        // B3: clamp lab.cutoff & lab.data_range strictly to `<= win_end_date` via RAII guard
        // so post-window (e.g. Val) observations can never leak into `(t_mid, win_end]`.
        let mut evaluated_records: Vec<FactorValueRecord> = Vec::with_capacity(1);
        let eval_res = {
            let clamped = LabWindowGuard::clamp_to(lab, win_end_date, win_start_date)?;
            run_factor_matrix(clamped.lab, &mat_req, &mut |val| {
                evaluated_records.push(val.record);
                Ok(())
            })
        };

        let factor_rec = match eval_res {
            Ok(outcome) => {
                if let Some(rec) = evaluated_records.pop() {
                    rec
                } else {
                    let msg = outcome
                        .failures
                        .first()
                        .map(|f| format!("[{}] {}", f.stage, f.message))
                        .unwrap_or_else(|| "factor evaluation produced no values".into());
                    eval_by_release.insert(
                        res.release_id.clone(),
                        EvalOutcome {
                            record_opt: None,
                            mean_ic: None,
                            std_rank_ic: None,
                            scored_days: None,
                            hac_t: None,
                            raw_p_value: None,
                            effective_p_value: 1.0,
                            monotonicity: None,
                            coverage: Some(0.0),
                            finite_ratio: Some(0.0),
                            truncation_max_diff: Some(f64::INFINITY),
                            paper_return_ann: None,
                            live_return_ann: None,
                            paper_vs_live_gap: if cand.role == FactorRole::Context {
                                None
                            } else {
                                cand.paper_vs_live_gap
                            },
                            power_status: DeclarativePowerStatus::NotEvaluated,
                            evaluation_failed: true,
                            failure_detail: Some(msg),
                            ic_decay: None,
                            rank_autocorr: None,
                            yearly_ic: None,
                            quantile_profile: None,
                            distribution_summary: None,
                        },
                    );
                    continue;
                }
            }
            Err(e) => {
                eval_by_release.insert(
                    res.release_id.clone(),
                    EvalOutcome {
                        record_opt: None,
                        mean_ic: None,
                        std_rank_ic: None,
                        scored_days: None,
                        hac_t: None,
                        raw_p_value: None,
                        effective_p_value: 1.0,
                        monotonicity: None,
                        coverage: Some(0.0),
                        finite_ratio: Some(0.0),
                        truncation_max_diff: Some(f64::INFINITY),
                        paper_return_ann: None,
                        live_return_ann: None,
                        paper_vs_live_gap: if cand.role == FactorRole::Context {
                            None
                        } else {
                            cand.paper_vs_live_gap
                        },
                        power_status: DeclarativePowerStatus::NotEvaluated,
                        evaluation_failed: true,
                        failure_detail: Some(e.to_string()),
                        ic_decay: None,
                        rank_autocorr: None,
                        yearly_ic: None,
                        quantile_profile: None,
                        distribution_summary: None,
                    },
                );
                continue;
            }
        };

        // Compute coverage & finite ratio strictly inside `eval_window`.
        let (coverage, finite_ratio) =
            compute_window_hygiene(&factor_rec, win_start_date, win_end_date);

        // B2: ALWAYS run internal cutoff truncation audit when required (never trust caller-supplied 0.0).
        // Catch per-candidate probe failures into graveyard without aborting the rest of the batch.
        let (trunc_diff, trunc_probe_failed, trunc_err_detail) = if policy.require_truncation_audit
        {
            match run_internal_cutoff_truncation_check(
                lab,
                cand,
                mask_opt,
                &factor_rec,
                win_start_date,
                win_end_date,
                eff_bytes,
                eff_threads,
            ) {
                Ok(diff) => (Some(diff), false, None),
                Err(e) => (
                    Some(f64::INFINITY),
                    true,
                    Some(format!("truncation probe failed: {e}")),
                ),
            }
        } else {
            (None, false, None)
        };

        if cand.role == FactorRole::Context {
            let rank_autocorr =
                diag::compute_window_rank_autocorr(&factor_rec, win_start_date, win_end_date);
            let distribution_summary =
                diag::compute_distribution_summary(&factor_rec, win_start_date, win_end_date);
            eval_by_release.insert(
                res.release_id.clone(),
                EvalOutcome {
                    record_opt: Some(factor_rec),
                    mean_ic: None,
                    std_rank_ic: None,
                    scored_days: None,
                    hac_t: None,
                    raw_p_value: None,
                    effective_p_value: 1.0,
                    monotonicity: None,
                    coverage: Some(coverage),
                    finite_ratio: Some(finite_ratio),
                    truncation_max_diff: trunc_diff,
                    paper_return_ann: None,
                    live_return_ann: None,
                    paper_vs_live_gap: None,
                    power_status: DeclarativePowerStatus::NotEvaluated,
                    evaluation_failed: trunc_probe_failed,
                    failure_detail: trunc_err_detail,
                    ic_decay: None,
                    rank_autocorr,
                    yearly_ic: None,
                    quantile_profile: None,
                    distribution_summary,
                },
            );
            continue;
        }

        // Alpha role: run causal Train-only quantile & Rank IC backtest via `t2_weights`.
        let q_res = run_alpha_quantile_eval(
            lab,
            &factor_rec,
            win_start_date,
            win_end_date,
            win_end_ts,
            eff_groups,
            eff_horizon,
            &config.ic_horizons,
            eff_exec,
            eff_bytes,
            eff_threads,
        );

        match q_res {
            Ok(q_rep) => {
                // Primary admission metrics stay strictly tied to the single pre-registered `eff_horizon`.
                let ic_summary = match eff_exec {
                    ExplicitExecution::Open => &q_rep.rank_ic_open,
                    ExplicitExecution::Vwap => &q_rep.rank_ic_vwap,
                    ExplicitExecution::Close => &q_rep.rank_ic_close,
                };
                let mean_ic = ic_summary.mean_rank_ic;
                let hac_t = ic_summary.t_stat_hac;
                let raw_p = if hac_t.is_finite() {
                    Some((2.0 * (1.0 - norm_cdf(hac_t.abs()))).clamp(0.0, 1.0))
                } else {
                    None
                };
                let eff_p = if trunc_probe_failed {
                    1.0
                } else {
                    raw_p.unwrap_or(1.0)
                };
                let mono = if q_rep.decile_geometry.full.spearman_mono.is_finite() {
                    Some(q_rep.decile_geometry.full.spearman_mono)
                } else {
                    None
                };
                let paper_ann = if q_rep.top_minus_bottom_gross.ann_return.is_finite() {
                    Some(q_rep.top_minus_bottom_gross.ann_return)
                } else {
                    None
                };
                let live_ann = if q_rep.top_minus_bottom_net.ann_return.is_finite() {
                    Some(q_rep.top_minus_bottom_net.ann_return)
                } else {
                    None
                };
                let pvl_gap = cand.paper_vs_live_gap.or(match (paper_ann, live_ann) {
                    (Some(p), Some(l)) => Some(p - l),
                    _ => None,
                });
                let power_status = estimate_power_status(
                    mean_ic,
                    ic_summary.std_rank_ic,
                    ic_summary.scored_days,
                    eff_alpha,
                    policy.desired_power,
                );
                let ic_decay = diag::extract_ic_decay(&q_rep, eff_exec);
                let yearly_ic = diag::extract_yearly_ic(ic_summary);
                let quantile_profile =
                    diag::extract_quantile_profile(&q_rep, ic_summary, &eval_window.1);
                let rank_autocorr = if q_rep.rank_autocorr.lag_1_scored_days > 0
                    && q_rep.rank_autocorr.lag_1_mean.is_finite()
                {
                    Some(q_rep.rank_autocorr.lag_1_mean)
                } else {
                    diag::compute_window_rank_autocorr(&factor_rec, win_start_date, win_end_date)
                };

                eval_by_release.insert(
                    res.release_id.clone(),
                    EvalOutcome {
                        record_opt: Some(factor_rec),
                        mean_ic: if mean_ic.is_finite() {
                            Some(mean_ic)
                        } else {
                            None
                        },
                        std_rank_ic: if ic_summary.std_rank_ic.is_finite() {
                            Some(ic_summary.std_rank_ic)
                        } else {
                            None
                        },
                        scored_days: Some(ic_summary.scored_days),
                        hac_t: if hac_t.is_finite() { Some(hac_t) } else { None },
                        raw_p_value: raw_p,
                        effective_p_value: eff_p,
                        monotonicity: mono,
                        coverage: Some(coverage),
                        finite_ratio: Some(finite_ratio),
                        truncation_max_diff: trunc_diff,
                        paper_return_ann: paper_ann,
                        live_return_ann: live_ann,
                        paper_vs_live_gap: pvl_gap,
                        power_status,
                        evaluation_failed: trunc_probe_failed,
                        failure_detail: trunc_err_detail,
                        ic_decay,
                        rank_autocorr,
                        yearly_ic,
                        quantile_profile,
                        distribution_summary: None,
                    },
                );
            }
            Err(e) => {
                // Failed/sparse alpha evaluation MUST NOT abort the batch: record in graveyard at p=1.0!
                let rank_autocorr =
                    diag::compute_window_rank_autocorr(&factor_rec, win_start_date, win_end_date);
                eval_by_release.insert(
                    res.release_id.clone(),
                    EvalOutcome {
                        record_opt: Some(factor_rec),
                        mean_ic: None,
                        std_rank_ic: None,
                        scored_days: None,
                        hac_t: None,
                        raw_p_value: None,
                        effective_p_value: 1.0,
                        monotonicity: None,
                        coverage: Some(coverage),
                        finite_ratio: Some(finite_ratio),
                        truncation_max_diff: trunc_diff,
                        paper_return_ann: None,
                        live_return_ann: None,
                        paper_vs_live_gap: cand.paper_vs_live_gap,
                        power_status: DeclarativePowerStatus::NotEvaluated,
                        evaluation_failed: true,
                        failure_detail: Some(e.to_string()),
                        ic_decay: None,
                        rank_autocorr,
                        yearly_ic: None,
                        quantile_profile: None,
                        distribution_summary: None,
                    },
                );
            }
        }
    }

    // 4. Evaluate existing active (`Registered`) warehouse releases not in the current batch
    //    (strictly clamped to `eval_window`) and compute the Train-only pairwise Spearman
    //    correlation matrix across all active + batch factors (`AF-112`).
    let mut existing_peers_by_mask: BTreeMap<Option<String>, Vec<FactorMatrixCandidate>> =
        BTreeMap::new();
    for (rel_id, rec) in &state.current {
        if rec.lifecycle != DeclarativeLifecycle::Registered || eval_by_release.contains_key(rel_id)
        {
            continue;
        }
        let mask_key = {
            let trimmed = rec.universe.trim();
            if trimmed.is_empty() || trimmed == "default" {
                None
            } else {
                Some(trimmed.to_string())
            }
        };
        existing_peers_by_mask
            .entry(mask_key)
            .or_default()
            .push(FactorMatrixCandidate {
                key: rel_id.clone(),
                aliases: Vec::new(),
                name: rec.display_name.clone(),
                expression: rec.expression.clone(),
                direction: rec.direction.clone(),
                class: None,
                factor_id: None,
            });
    }

    let mut peer_panels: HashMap<String, FactorValueRecord> = HashMap::new();
    for (mask_key, peer_cands) in &existing_peers_by_mask {
        if peer_cands.is_empty() {
            continue;
        }
        let peer_req = FactorMatrixRequest {
            universe: None,
            mask: mask_key.as_deref(),
            frequency: Frequency::D1,
            market: "CN",
            candidates: peer_cands,
            max_task_allocation_bytes: eff_bytes,
            max_threads: eff_threads,
            cache_dir: None,
            caller_retained_bytes: 0,
        };
        let eval_peer_res = {
            let clamped = LabWindowGuard::clamp_to(lab, win_end_date, win_start_date)?;
            run_factor_matrix(clamped.lab, &peer_req, &mut |val| {
                for alias_key in &val.meta.aliases {
                    peer_panels.insert(alias_key.clone(), val.record.clone());
                }
                peer_panels.insert(val.meta.key, val.record);
                Ok(())
            })
        };
        if let Err(e) = eval_peer_res {
            tracing::warn!("declarative FactorWarehouse peer panel eval skipped: {e}");
        }
    }

    let mut peer_corr_by_release: HashMap<String, f64> = HashMap::new();
    let mut corr_report_opt: Option<FactorCorrMatrixReport> = None;
    let mut all_corr_refs: Vec<(String, &FactorValueRecord)> = eval_by_release
        .iter()
        .filter_map(|(rel_id, out)| out.record_opt.as_ref().map(|rec| (rel_id.clone(), rec)))
        .chain(
            peer_panels
                .iter()
                .map(|(rel_id, rec)| (rel_id.clone(), rec)),
        )
        .collect();
    all_corr_refs.sort_by(|a, b| a.0.cmp(&b.0));

    if all_corr_refs.len() >= 2 {
        let corr_req = FactorCorrRequest {
            method: FactorCorrMethod::Spearman,
            window: Some((
                TradingDate::from_days(u64::from(win_start_date.days())),
                TradingDate::from_days(u64::from(win_end_date.days())),
            )),
            min_obs: 3,
            min_days: 1,
            cutoff: Some(TradingDate::from_days(u64::from(win_end_date.days()))),
        };
        match compute_factor_corr_matrix(lab, &all_corr_refs, None, &corr_req, eff_threads) {
            Ok(corr_rep) => {
                let k = corr_rep.names.len();
                for (i, name) in corr_rep.names.iter().enumerate() {
                    let mut max_abs = 0.0_f64;
                    let mut found = false;
                    for j in 0..k {
                        if i == j {
                            continue;
                        }
                        if let Some(&v) = corr_rep.values.get(i * k + j)
                            && v.is_finite()
                        {
                            max_abs = max_abs.max(v.abs());
                            found = true;
                        }
                    }
                    if found {
                        peer_corr_by_release.insert(name.clone(), max_abs);
                    }
                }
                corr_report_opt = Some(corr_rep);
            }
            Err(e) => {
                tracing::warn!("declarative FactorWarehouse pairwise corr_matrix skipped: {e}");
            }
        }
    }

    // 5. Sync all non-alias alpha candidates into TrialLedger (when active) & collect external TrialLedger p-values.
    let label_spec = format!("fwd_ret({eff_exec_str},{eff_horizon})");
    let ledger_mode = lab.trial_ledger_mode();
    if ledger_mode == TrialLedgerMode::Record {
        for (cand, res, is_intra_alias) in &prepared_items {
            if *is_intra_alias || cand.role != FactorRole::Alpha {
                continue;
            }
            if let Some(out) = eval_by_release.get(&res.release_id) {
                let rec = FactorTrialRecord {
                    dataset_fingerprint: config.asset_class.clone(),
                    eval_window: eval_window.clone(),
                    label_spec: label_spec.clone(),
                    canonical_expr_ast_hash: res.canonical_ast_hash.clone(),
                    factor_name: cand.name.clone(),
                    mean_ic: out.mean_ic.unwrap_or(f64::NAN),
                    hac_t: out.hac_t.unwrap_or(f64::NAN),
                    p_value: out.effective_p_value,
                    recorded_at: now_rfc3339(),
                };
                // Propagate OOS firewall errors strictly (fail-closed).
                lab.record_factor_trial(rec)?;
            }
        }
    }

    // B1: Pull existing TrialLedger alpha trials fail-closed (never silently swallow read/firewall errors)
    // and persist them into `state.external_ledger_trials` so `revise_policy` and `list()` share M_cum.
    if ledger_mode != TrialLedgerMode::Off {
        let asset_class = lab.trial_ledger().map_or_else(
            || config.asset_class.clone(),
            |l| l.config().asset_class.clone(),
        );
        let mut query_windows = vec![eval_window.clone()];
        if raw_eval_window != eval_window {
            query_windows.push(raw_eval_window.clone());
        }
        for (w_start, w_end) in query_windows {
            let scope_key = TrialScopeKey {
                asset_class: asset_class.clone(),
                split_role: TrialSplitRole::Train,
                window_start: w_start,
                window_end: w_end,
            };
            let summary = lab.query_factor_ledger(&scope_key)?;
            for entry in summary.entries {
                let p = if entry.record.p_value.is_finite() {
                    entry.record.p_value.clamp(0.0, 1.0)
                } else {
                    1.0
                };
                let key = format!(
                    "{}|{}|{}",
                    entry.record.eval_window.0,
                    entry.record.eval_window.1,
                    entry.record.canonical_expr_ast_hash
                );
                state.external_ledger_trials.insert(key, p);
            }
        }
    }

    // 6. Create cohort & append new alpha attempts BEFORE computing cumulative BH/BY-FDR.
    let cohort_id = sha256_hex(&format!(
        "cohort|{}|{}|{}|{}|{}",
        family_id, policy_id, eval_window.0, eval_window.1, at
    ));
    let batch_id = sha256_hex(&format!("batch|{}|{}", cohort_id, at));

    let mut attempt_by_release: HashMap<String, AlphaAttemptRecord> = HashMap::new();
    let mut oos_verdict_by_release: HashMap<String, DeclarativeOosVerdict> = HashMap::new();

    for (cand, res, is_intra_alias) in &prepared_items {
        if *is_intra_alias {
            continue;
        }
        // Interval-overlap anti-snooping per definition_id (s1 <= e2 && s2 <= e1).
        let oos_verdict = if has_overlapping_tested_window(
            &state.tested_windows,
            &res.definition_id,
            &eval_window.0,
            &eval_window.1,
        ) {
            DeclarativeOosVerdict::Reused
        } else {
            DeclarativeOosVerdict::Fresh
        };
        oos_verdict_by_release.insert(res.release_id.clone(), oos_verdict);

        let universe_name = cand
            .universe
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("default")
            .to_string();

        if cand.role == FactorRole::Alpha
            && let Some(out) = eval_by_release.get(&res.release_id)
        {
            let attempt_id = sha256_hex(&format!("attempt|{}|{}", cohort_id, res.release_id));
            let peer_corr = cand
                .max_peer_corr
                .or_else(|| peer_corr_by_release.get(&res.release_id).copied());
            let att = AlphaAttemptRecord {
                attempt_id,
                release_id: res.release_id.clone(),
                definition_id: res.definition_id.clone(),
                canonical_ast_hash: res.canonical_ast_hash.clone(),
                universe: universe_name,
                family_id: family_id.clone(),
                eval_window: eval_window.clone(),
                effective_p_value: out.effective_p_value,
                raw_p_value: out.raw_p_value,
                mean_ic: out.mean_ic,
                std_rank_ic: out.std_rank_ic,
                scored_days: out.scored_days,
                hac_t: out.hac_t,
                monotonicity: out.monotonicity,
                coverage: out.coverage,
                finite_ratio: out.finite_ratio,
                truncation_max_diff: out.truncation_max_diff,
                paper_return_ann: out.paper_return_ann,
                live_return_ann: out.live_return_ann,
                paper_vs_live_gap: out.paper_vs_live_gap,
                max_peer_corr: peer_corr,
                power_status: out.power_status,
                out_of_sample_verdict: oos_verdict,
                evaluation_failed: out.evaluation_failed,
                recorded_at_micros: at,
            };
            state.alpha_attempts.push(att.clone());
            attempt_by_release.insert(res.release_id.clone(), att);
        }
        let win_key = format!("{}|{}|{}", res.definition_id, eval_window.0, eval_window.1);
        state.tested_windows.insert(win_key);
    }

    // Compute cumulative BH/BY-FDR across all persisted family alpha attempts + TrialLedger union.
    let family_attempts: Vec<&AlphaAttemptRecord> = state
        .alpha_attempts
        .iter()
        .filter(|a| a.family_id == family_id)
        .collect();
    let persisted_ext: Vec<(String, f64)> = state
        .external_ledger_trials
        .iter()
        .map(|(k, &p)| (k.clone(), p))
        .collect();
    let (m_cum, q_by_hyp) = compute_fdr_map(&family_attempts, &persisted_ext, &policy.fdr_method);

    // 7. Apply admission decisions & persist immutable history events atomically.
    let mut entries = Vec::with_capacity(prepared_items.len());
    let mut lifecycle_updates = Vec::new();
    let mut decision_event_ids = Vec::new();

    for (cand, res, is_intra_alias) in &prepared_items {
        if *is_intra_alias {
            if let Some(mut existing) = state.current.get(&res.release_id).cloned() {
                existing.disposition = Some(DeclarativeDisposition::ExactAlias);
                entries.push(existing);
            }
            continue;
        }

        let Some(out) = eval_by_release.get(&res.release_id) else {
            continue;
        };
        let oos_verdict = oos_verdict_by_release
            .get(&res.release_id)
            .copied()
            .unwrap_or(DeclarativeOosVerdict::Fresh);
        let peer_corr = cand
            .max_peer_corr
            .or_else(|| peer_corr_by_release.get(&res.release_id).copied());

        let (q_val_opt, rejections) = match cand.role {
            FactorRole::Alpha => {
                let hyp_key = attempt_by_release
                    .get(&res.release_id)
                    .map(AlphaAttemptRecord::hypothesis_key)
                    .unwrap_or_else(|| {
                        format!(
                            "{}|{}|default|{}",
                            eval_window.0, eval_window.1, res.canonical_ast_hash
                        )
                    });
                let q = q_by_hyp.get(&hyp_key).copied().unwrap_or(1.0);
                let rej = evaluate_alpha_rejections(
                    out.mean_ic,
                    q,
                    out.monotonicity,
                    out.coverage,
                    out.finite_ratio,
                    out.truncation_max_diff,
                    out.power_status,
                    oos_verdict,
                    out.evaluation_failed,
                    &policy,
                );
                (Some(q), rej)
            }
            FactorRole::Context => {
                let rej = evaluate_context_rejections(
                    out.coverage,
                    out.finite_ratio,
                    out.truncation_max_diff,
                    out.evaluation_failed,
                    &policy,
                );
                (None, rej)
            }
        };

        let passed = rejections.is_empty();
        let (prev_lifecycle, prev_freshness) = state.current.get(&res.release_id).map_or(
            (DeclarativeLifecycle::Candidate, DeclarativeFreshness::Due),
            |r| (r.lifecycle, r.freshness),
        );

        let (lifecycle, freshness, decision, disposition) =
            transition_lifecycle(prev_lifecycle, prev_freshness, passed);

        let seq = state.next_event_seq;
        state.next_event_seq = state.next_event_seq.saturating_add(1);
        let event_id = sha256_hex(&format!("event|{}|{}|{}", res.release_id, seq, decision));

        if let Some(hist) = state.history.get_mut(&res.release_id) {
            for old in hist.iter_mut() {
                old.is_current = false;
            }
        }

        let base = state.current.get(&res.release_id).cloned().ok_or_else(|| {
            LabError::Internal("reserved factor record missing during batch commit".into())
        })?;
        let attempt_id = attempt_by_release
            .get(&res.release_id)
            .map(|a| a.attempt_id.clone())
            .or_else(|| {
                Some(sha256_hex(&format!(
                    "ctx-attempt|{}|{}",
                    cohort_id, res.release_id
                )))
            });

        let reason_text = if let Some(ref detail) = out.failure_detail {
            format!("{eff_reason} (eval_error: {detail})")
        } else {
            eff_reason.clone()
        };

        let record = DeclarativeFactorRecord {
            release_id: res.release_id.clone(),
            definition_id: res.definition_id.clone(),
            display_name: base.display_name,
            expression: base.expression,
            canonical_ast_hash: res.canonical_ast_hash.clone(),
            universe: base.universe,
            direction: base.direction,
            role: cand.role,
            asset_class: config.asset_class.clone(),
            alias_count: base.alias_count,
            tags: base.tags,
            factor_id: base.factor_id,
            family_id: family_id.clone(),
            policy_id: policy_id.clone(),
            cohort_id: Some(cohort_id.clone()),
            attempt_id,
            warehouse_batch_id: batch_id.clone(),
            decision_event_id: event_id.clone(),
            decision: decision.to_string(),
            admission_rejections: rejections,
            lifecycle,
            freshness,
            disposition: Some(disposition),
            eval_window: Some(eval_window.clone()),
            mean_ic: out.mean_ic,
            hac_t: out.hac_t,
            raw_p_value: out.raw_p_value,
            effective_p_value: out.effective_p_value,
            adjusted_q_value: q_val_opt,
            observed_effect: out.mean_ic,
            minimum_effect: policy.minimum_effect,
            meets_minimum_effect: match cand.role {
                FactorRole::Alpha => out
                    .mean_ic
                    .is_some_and(|ic| ic.is_finite() && ic >= policy.minimum_effect),
                FactorRole::Context => true,
            },
            monotonicity: out.monotonicity,
            coverage: out.coverage,
            finite_ratio: out.finite_ratio,
            truncation_max_diff: out.truncation_max_diff,
            paper_return_ann: out.paper_return_ann,
            live_return_ann: out.live_return_ann,
            paper_vs_live_gap: if cand.role == FactorRole::Context {
                None
            } else {
                out.paper_vs_live_gap
            },
            max_peer_corr: peer_corr,
            power_status: Some(out.power_status),
            out_of_sample_verdict: Some(oos_verdict),
            m_cum,
            actor: eff_actor.clone(),
            reason: reason_text,
            event_sequence: seq,
            at_micros: at,
            is_current: true,
            pillar: normalize_opt_text(&cand.pillar).or(base.pillar),
            hypothesis: normalize_opt_text(&cand.hypothesis).or(base.hypothesis),
            ic_decay: if cand.role == FactorRole::Context {
                None
            } else {
                out.ic_decay.clone()
            },
            rank_autocorr: out.rank_autocorr,
            yearly_ic: if cand.role == FactorRole::Context {
                None
            } else {
                out.yearly_ic.clone()
            },
            quantile_profile: if cand.role == FactorRole::Context {
                None
            } else {
                out.quantile_profile.clone()
            },
            nearest_peers: Vec::new(),
            distribution_summary: if cand.role == FactorRole::Context {
                out.distribution_summary.clone()
            } else {
                None
            },
        };

        state.current.insert(res.release_id.clone(), record.clone());
        state
            .history
            .entry(res.release_id.clone())
            .or_default()
            .push(record.clone());
        decision_event_ids.push(event_id);
        lifecycle_updates.push(record.clone());
        entries.push(record);
    }

    // 8. Finalize `nearest_peers` (top-8 other admitted/active releases) & persist `corr_snapshot`
    //    using final authoritative lifecycles in `state.current` (`AF-112`).
    if let Some(ref corr_rep) = corr_report_opt {
        let nearest_peers_map = diag::build_nearest_peers_map(corr_rep, &state.current, 8);
        let explicit_peer_corr: BTreeSet<String> = prepared_items
            .iter()
            .filter(|(c, _, is_alias)| !*is_alias && c.max_peer_corr.is_some())
            .map(|(_, r, _)| r.release_id.clone())
            .collect();

        for (rel_id, peers) in &nearest_peers_map {
            let max_from_peers = peers
                .first()
                .map(|p| p.spearman_corr.abs())
                .filter(|v| v.is_finite());
            if let Some(cur) = state.current.get_mut(rel_id) {
                cur.nearest_peers = peers.clone();
                if !explicit_peer_corr.contains(rel_id)
                    && let Some(m) = max_from_peers
                {
                    cur.max_peer_corr = Some(m);
                }
            }
            if let Some(hist) = state.history.get_mut(rel_id)
                && let Some(last) = hist.last_mut()
                && last.at_micros == at
            {
                last.nearest_peers = peers.clone();
                if !explicit_peer_corr.contains(rel_id)
                    && let Some(m) = max_from_peers
                {
                    last.max_peer_corr = Some(m);
                }
            }
        }
        for rec in &mut entries {
            if let Some(peers) = nearest_peers_map.get(&rec.release_id) {
                rec.nearest_peers = peers.clone();
                if !explicit_peer_corr.contains(&rec.release_id)
                    && let Some(m) = peers
                        .first()
                        .map(|p| p.spearman_corr.abs())
                        .filter(|v| v.is_finite())
                {
                    rec.max_peer_corr = Some(m);
                }
            }
        }
        for rec in &mut lifecycle_updates {
            if let Some(peers) = nearest_peers_map.get(&rec.release_id) {
                rec.nearest_peers = peers.clone();
                if !explicit_peer_corr.contains(&rec.release_id)
                    && let Some(m) = peers
                        .first()
                        .map(|p| p.spearman_corr.abs())
                        .filter(|v| v.is_finite())
                {
                    rec.max_peer_corr = Some(m);
                }
            }
        }

        state.corr_snapshot = Some(diag::build_persisted_corr_snapshot(
            corr_rep,
            &state.current,
            &eval_window,
            at,
        ));
    }

    // Persist atomically under the bound warehouse's mutex.
    {
        let wh = lab
            .declarative_factor_warehouse()
            .ok_or_else(|| LabError::Internal("FactorWarehouse is not configured".into()))?;
        let mut cache_slot = wh
            .state_lock
            .lock()
            .map_err(|_| LabError::Internal("declarative FactorWarehouse lock poisoned".into()))?;
        wh.save_state_atomic(&mut state, &mut cache_slot)?;
    }

    Ok(DeclarativeFactorBatchReport {
        family_id,
        policy_id,
        trigger: "cohort".to_string(),
        cohort_id: Some(cohort_id),
        warehouse_batch_id: batch_id,
        eval_window: Some(eval_window),
        m_cum,
        entries,
        lifecycle_updates,
        decision_event_ids,
    })
}

fn resolve_and_enforce_train_window(
    lab: &AlfarsLab,
    explicit_window: Option<&(String, String)>,
    train_end: Option<&str>,
    lab_cutoff: Option<NaiveDate>,
    is_val_max_date: Option<&str>,
) -> Result<(String, String), LabError> {
    let max_val_nd = match is_val_max_date {
        Some(raw) => Some(validate_iso_date(raw, "is_val_max_date")?),
        None => None,
    };
    let train_end_nd = match train_end {
        Some(raw) => Some(validate_iso_date(raw, "train_end")?),
        None => None,
    };

    // Fail-closed: if lab.cutoff itself exceeds is_val_max_date, forbid warehouse admission writes!
    if let (Some(lc), Some(mv)) = (lab_cutoff, max_val_nd)
        && lc > mv
    {
        return Err(LabError::Lookahead {
            detail: format!(
                "OOS firewall: lab.cutoff ({lc}) exceeds FactorWarehouse is_val_max_date ({mv}); \
                 factor admission must run strictly on Train-only labs"
            ),
        });
    }

    let (start_nd, end_nd) = if let Some((s, e)) = explicit_window {
        (
            validate_iso_date(s, "window[0]")?,
            validate_iso_date(e, "window[1]")?,
        )
    } else if let Some(dr) = lab.data_range {
        let s = NaiveDate::try_from(dr.start())
            .map_err(|e| LabError::Internal(format!("invalid data_range start: {e}")))?;
        let mut e = NaiveDate::try_from(dr.end())
            .map_err(|e| LabError::Internal(format!("invalid data_range end: {e}")))?;
        if let Some(te) = train_end_nd
            && e > te
        {
            e = te;
        }
        if let Some(lc) = lab_cutoff
            && e > lc
        {
            e = lc;
        }
        if let Some(mv) = max_val_nd
            && e > mv
        {
            e = mv;
        }
        (s, e)
    } else {
        return Err(LabError::Internal(
            "FactorWarehouse test_batch requires window=(start, end) or an active lab data_range"
                .into(),
        ));
    };

    if start_nd > end_nd {
        return Err(LabError::Internal(format!(
            "FactorWarehouse eval window start ({start_nd}) must be <= end ({end_nd})"
        )));
    }
    if let Some(te) = train_end_nd
        && end_nd > te
    {
        return Err(LabError::Lookahead {
            detail: format!("OOS firewall: eval_window end ({end_nd}) exceeds train_end ({te})"),
        });
    }
    if let Some(lc) = lab_cutoff
        && end_nd > lc
    {
        return Err(LabError::Lookahead {
            detail: format!("OOS firewall: eval_window end ({end_nd}) exceeds lab.cutoff ({lc})"),
        });
    }
    if let Some(mv) = max_val_nd
        && end_nd > mv
    {
        return Err(LabError::Lookahead {
            detail: format!(
                "OOS firewall: eval_window end ({end_nd}) exceeds FactorWarehouse is_val_max_date ({mv})"
            ),
        });
    }
    Ok((
        start_nd.format("%Y-%m-%d").to_string(),
        end_nd.format("%Y-%m-%d").to_string(),
    ))
}

/// Causally snap a validated Train-only window end date strictly downward to the
/// latest bound-calendar trading session in `[win_start, raw_win_end]` admitted by
/// `cutoff_ts` (`AF-110`, matching `AF-041` semantics).
///
/// Must only be called after `resolve_and_enforce_train_window` has verified the
/// fail-closed OOS firewall (`raw_win_end <= min(train_end, lab.cutoff, is_val_max_date)`).
/// Fails cleanly if no admitted trading sessions exist within `[win_start, raw_win_end]`.
fn snap_window_end_to_trading_session(
    lab: &AlfarsLab,
    win_start: Date,
    raw_win_end: Date,
    cutoff_ts: Timestamp,
) -> Result<Date, LabError> {
    let Some(env) = lab.data_env.as_ref() else {
        return Ok(raw_win_end);
    };
    let Ok(calendar) = env.env.bound_calendar() else {
        return Ok(raw_win_end);
    };
    let Some(range) = DateRange::new(win_start, raw_win_end) else {
        return Err(LabError::Internal(format!(
            "FactorWarehouse eval window start ({}) must be <= end ({})",
            date_to_iso(win_start),
            date_to_iso(raw_win_end),
        )));
    };
    let trading_days = calendar.semantics().trading_days_in(range);
    if trading_days.is_empty() {
        return Err(LabError::Internal(format!(
            "FactorWarehouse eval window ({}, {}) contains no trading sessions",
            date_to_iso(win_start),
            date_to_iso(raw_win_end),
        )));
    }
    let cutoff_as_of = Timestamp::from_micros(cutoff_ts.micros().saturating_sub(1));
    let as_of_day = calendar
        .semantics()
        .trading_date_of(cutoff_as_of)
        .map_err(|error| LabError::Internal(format!("FactorWarehouse cutoff lookup: {error}")))?;
    let cutoff_rc = ResearchCutoff::at(cutoff_ts);
    let snapped_td = trading_days
        .iter()
        .copied()
        .rev()
        .find(|td| *td <= as_of_day && cutoff_rc.admits_research_date(*td))
        .ok_or_else(|| {
            LabError::Internal(format!(
                "FactorWarehouse eval window ({}, {}) contains no trading sessions admitted on or before cutoff",
                date_to_iso(win_start),
                date_to_iso(raw_win_end),
            ))
        })?;
    Date::try_from(snapped_td)
        .map_err(|e| LabError::Internal(format!("snapped trading date out of range: {e}")))
}

fn compute_window_hygiene(rec: &FactorValueRecord, win_start: Date, win_end: Date) -> (f64, f64) {
    let dates = rec.dates();
    let n_inst = rec.instruments().len();
    if dates.is_empty() || n_inst == 0 {
        return (0.0, 0.0);
    }
    let values = rec.values();
    let missing = rec.missing();

    let mut total_window_days = 0usize;
    let mut covered_days = 0usize;
    let mut active_cells = 0usize;
    let mut finite_cells = 0usize;

    let win_start_td = TradingDate::from(win_start);
    let win_end_td = TradingDate::from(win_end);
    for (t, &td) in dates.iter().enumerate() {
        if td < win_start_td || td > win_end_td {
            continue;
        }
        total_window_days += 1;
        let row_off = t * n_inst;
        let mut row_has_valid = false;
        for i in 0..n_inst {
            let idx = row_off + i;
            let is_out = missing
                .get(idx)
                .and_then(|m| m.as_deref())
                .is_some_and(|s| s == "NotInUniverse");
            if is_out {
                continue;
            }
            active_cells += 1;
            if let Some(Some(v)) = values.get(idx)
                && v.is_finite()
            {
                finite_cells += 1;
                row_has_valid = true;
            }
        }
        if row_has_valid {
            covered_days += 1;
        }
    }

    let coverage = if total_window_days > 0 {
        (covered_days as f64) / (total_window_days as f64)
    } else {
        0.0
    };
    let finite_ratio = if active_cells > 0 {
        (finite_cells as f64) / (active_cells as f64)
    } else {
        0.0
    };
    (coverage, finite_ratio)
}

#[allow(clippy::too_many_arguments)]
fn run_internal_cutoff_truncation_check(
    lab: &mut AlfarsLab,
    cand: &DeclarativeCandidateInput,
    mask_opt: Option<&str>,
    full_rec: &FactorValueRecord,
    win_start: Date,
    win_end: Date,
    eff_bytes: u64,
    eff_threads: Option<usize>,
) -> Result<f64, LabError> {
    let win_start_td = TradingDate::from(win_start);
    let win_end_td = TradingDate::from(win_end);
    let window_dates: Vec<Date> = full_rec
        .dates()
        .iter()
        .copied()
        .filter(|&td| td >= win_start_td && td <= win_end_td)
        .filter_map(|td| Date::try_from(td).ok())
        .collect();
    // B2: fail closed on degenerate < 2-day windows rather than falsely passing tol=0.0.
    if window_dates.len() < 2 {
        return Ok(f64::INFINITY);
    }
    let mid_idx = window_dates.len() / 2;
    let Some(&t_mid) = window_dates.get(mid_idx.saturating_sub(1)) else {
        return Ok(f64::INFINITY);
    };

    let mat_cand = FactorMatrixCandidate {
        key: "trunc_probe".to_string(),
        aliases: Vec::new(),
        name: cand.name.clone(),
        expression: cand.expression.clone(),
        direction: cand.direction.clone(),
        class: None,
        factor_id: None,
    };
    let cand_slice = [mat_cand];
    let mat_req = FactorMatrixRequest {
        universe: None,
        mask: mask_opt,
        frequency: Frequency::D1,
        market: "CN",
        candidates: &cand_slice,
        max_task_allocation_bytes: eff_bytes,
        max_threads: eff_threads,
        cache_dir: None,
        caller_retained_bytes: 0,
    };
    let mut trunc_records: Vec<FactorValueRecord> = Vec::with_capacity(1);
    let eval_res = {
        // B3: RAII guard clamps cutoff & data_range to t_mid and restores + clears caches on drop.
        let clamped = LabWindowGuard::clamp_to(lab, t_mid, win_start)?;
        run_factor_matrix(clamped.lab, &mat_req, &mut |val| {
            trunc_records.push(val.record);
            Ok(())
        })
    };

    eval_res?;
    let Some(trunc_rec) = trunc_records.pop() else {
        return Ok(f64::INFINITY);
    };

    // Map instruments and dates to compare every (date <= t_mid, instrument) bit-for-bit.
    let full_inst_pos: HashMap<_, usize> = full_rec
        .instruments()
        .iter()
        .enumerate()
        .map(|(i, id)| (*id, i))
        .collect();
    let full_date_pos: HashMap<TradingDate, usize> = full_rec
        .dates()
        .iter()
        .enumerate()
        .map(|(t, &td)| (td, t))
        .collect();

    let full_n_inst = full_rec.instruments().len();
    let trunc_n_inst = trunc_rec.instruments().len();
    let full_vals = full_rec.values();
    let trunc_vals = trunc_rec.values();

    let t_mid_td = TradingDate::from(t_mid);
    let mut max_diff = 0.0_f64;
    for (t_tr, &td) in trunc_rec.dates().iter().enumerate() {
        if td > t_mid_td {
            continue;
        }
        let Some(&t_full) = full_date_pos.get(&td) else {
            return Ok(f64::INFINITY);
        };
        for (i_tr, inst) in trunc_rec.instruments().iter().enumerate() {
            let Some(&i_full) = full_inst_pos.get(inst) else {
                return Ok(f64::INFINITY);
            };
            let v_tr = trunc_vals
                .get(t_tr * trunc_n_inst + i_tr)
                .and_then(|opt| *opt)
                .unwrap_or(f64::NAN);
            let v_full = full_vals
                .get(t_full * full_n_inst + i_full)
                .and_then(|opt| *opt)
                .unwrap_or(f64::NAN);
            if v_tr.is_nan() && v_full.is_nan() {
                continue;
            }
            if !v_tr.is_finite() || !v_full.is_finite() {
                return Ok(f64::INFINITY);
            }
            let diff = (v_tr - v_full).abs();
            if diff > max_diff {
                max_diff = diff;
            }
        }
    }
    Ok(max_diff)
}

#[allow(clippy::too_many_arguments)]
fn run_alpha_quantile_eval(
    lab: &mut AlfarsLab,
    rec: &FactorValueRecord,
    win_start: Date,
    win_end: Date,
    win_end_ts: Timestamp,
    groups: usize,
    ic_horizon: usize,
    ic_horizons: &[usize],
    execution: ExplicitExecution,
    eff_bytes: u64,
    eff_threads: Option<usize>,
) -> Result<super::t2_weights::QuantileBacktestReport, LabError> {
    let dates = rec.dates().to_vec();
    let instruments = rec.instruments().to_vec();
    let symbols = super::t2_weights::resolve_symbols(lab, &instruments)?;

    // Restrict dates strictly to <= win_end so quantile backtest never peeks past eval_window.
    let n_inst = instruments.len();
    let win_end_td = TradingDate::from(win_end);
    let keep_indices: Vec<usize> = dates
        .iter()
        .enumerate()
        .filter(|&(_, &td)| td <= win_end_td)
        .map(|(t, _)| t)
        .collect();
    if keep_indices.len() < 2 {
        return Err(LabError::Internal(
            "insufficient trading dates inside eval_window for quantile backtest".into(),
        ));
    }

    let src_vals = rec.values();
    let src_missing = rec.missing();
    let has_outside = src_missing
        .iter()
        .any(|m| m.as_deref() == Some("NotInUniverse"));

    let mut sliced_dates = Vec::with_capacity(keep_indices.len());
    let mut sliced_vals = Vec::with_capacity(keep_indices.len() * n_inst);
    let mut sliced_valid = Vec::with_capacity(keep_indices.len() * n_inst);
    let mut sliced_outside = if has_outside {
        Some(Vec::with_capacity(keep_indices.len() * n_inst))
    } else {
        None
    };

    for &t in &keep_indices {
        if let Some(&dt) = dates.get(t) {
            sliced_dates.push(dt);
        }
        let start = t * n_inst;
        for i in 0..n_inst {
            let idx = start + i;
            let opt_v = src_vals.get(idx).and_then(|opt| *opt);
            match opt_v {
                Some(v) if v.is_finite() => {
                    sliced_vals.push(v);
                    sliced_valid.push(true);
                }
                _ => {
                    sliced_vals.push(f64::NAN);
                    sliced_valid.push(false);
                }
            }
            if let Some(dst) = sliced_outside.as_mut() {
                let is_out = src_missing
                    .get(idx)
                    .and_then(|m| m.as_deref())
                    .is_some_and(|s| s == "NotInUniverse");
                dst.push(is_out);
            }
        }
    }

    let win_start_td = TradingDate::from(win_start);
    let warmup = sliced_dates
        .iter()
        .position(|&td| td >= win_start_td)
        .unwrap_or(1)
        .max(1);

    let req = QuantileBacktestRequest {
        dates: sliced_dates,
        instruments,
        symbols,
        values: sliced_vals,
        valid_mask: sliced_valid,
        groups,
        rebalance_every: 1,
        warmup,
        auto_warmup: false,
        research_cutoff: win_end_ts,
        booksize: 1_000_000.0,
        cost: alfars_executor::MatrixCostDecl {
            buy_fee: 0.0005,
            sell_fee: 0.0005,
            buy_slippage: 0.0,
            sell_slippage: 0.0,
        },
        fee_schedule: FeeSchedule::Constant,
        max_task_allocation_bytes: eff_bytes,
        max_threads: eff_threads,
        cache_dir: None,
        ignore_tradability: true,
        execution,
        rebalance: ExplicitRebalance::Daily,
        outside_participation: sliced_outside,
        include_reverse_ls: false,
        oos_start: None,
        ic_horizon,
        ic_horizons: if ic_horizons.is_empty() {
            None
        } else {
            Some(ic_horizons.to_vec())
        },
        ic_only: false,
        return_series: true,
        role_thresholds: super::t2_weights::RoleThresholds::default(),
        mr_bootstrap_reps: 0,
        mr_block_len: 5.0,
        mr_seed: 42,
        factor_name: None,
        min_obs_policy: super::t2_weights::QuantileMinObsPolicy::Raise,
    };
    run_quantile_backtest(lab, &req)
}

fn estimate_power_status(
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
    if !se.is_finite() || se <= 0.0 {
        return DeclarativePowerStatus::NotEvaluated;
    }
    let z_crit = norm_inv_scalar(1.0 - fdr_alpha / 2.0);
    if !z_crit.is_finite() {
        return DeclarativePowerStatus::NotEvaluated;
    }
    let power = norm_cdf(mean_ic.abs() / se - z_crit);
    if power >= desired_power {
        DeclarativePowerStatus::Adequate
    } else {
        DeclarativePowerStatus::Inadequate
    }
}

fn transition_lifecycle(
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

fn has_overlapping_tested_window(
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
fn compute_fdr_map(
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

    let mut pairs: Vec<(String, f64)> = p_by_key.into_iter().collect();
    pairs.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

    let c_m: f64 = if fdr_method == "by" {
        (1..=m).map(|k| 1.0 / (k as f64)).sum()
    } else {
        1.0
    };
    let m_f = m as f64;
    let mut adj: Vec<f64> = pairs
        .iter()
        .enumerate()
        .map(|(idx, (_, p))| {
            let rank = (idx + 1) as f64;
            ((m_f * c_m / rank) * (*p)).clamp(0.0, 1.0)
        })
        .collect();
    let mut running_min = 1.0_f64;
    for q in adj.iter_mut().rev() {
        if *q > running_min {
            *q = running_min;
        } else {
            running_min = *q;
        }
    }

    let mut out = HashMap::with_capacity(m);
    for ((key, _), q) in pairs.into_iter().zip(adj) {
        out.insert(key, q);
    }
    (m, out)
}

#[allow(clippy::too_many_arguments)]
fn evaluate_alpha_rejections(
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
    // B4: fail closed whenever monotonicity, coverage, or finite_ratio is None / non-finite.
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

fn evaluate_context_rejections(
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

fn fmt_opt_f64(val: Option<f64>, digits: usize) -> String {
    match val {
        Some(v) if v.is_finite() => format!("{v:.digits$}"),
        _ => "—".to_string(),
    }
}

fn html_escape(raw: &str) -> String {
    raw.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
}

fn push_line(buf: &mut String, line: &str) {
    buf.push_str(line);
    buf.push('\n');
}

/// Render a read-only Train-only Markdown catalog (admitted alpha, admitted context, graveyard).
pub fn render_catalog_markdown(
    config: &DeclarativeWarehouseConfig,
    page: &DeclarativeFactorPage,
    include_graveyard: bool,
) -> String {
    let mut md = String::new();
    push_line(
        &mut md,
        &format!("# FactorWarehouse Catalog (`{}`)", config.asset_class),
    );
    md.push('\n');
    push_line(
        &mut md,
        &format!(
            "- **Scope**: Train-only (OOS/Val/Test returns excluded) | **is_val_max_date**: `{}`",
            config.is_val_max_date.as_deref().unwrap_or("unset")
        ),
    );
    push_line(
        &mut md,
        &format!(
            "- **Policy**: FDR=`{}` (`alpha={:.3}`), `minimum_effect={:.4}`, `min_monotonicity={:.2}`, `M_cum={}`",
            config.fdr_method,
            config.fdr_alpha,
            config.minimum_effect,
            config.min_monotonicity,
            page.m_cum
        ),
    );
    md.push('\n');

    let alpha_admitted: Vec<&DeclarativeFactorRecord> = page
        .records
        .iter()
        .filter(|r| r.role == FactorRole::Alpha && r.lifecycle == DeclarativeLifecycle::Registered)
        .collect();
    let context_admitted: Vec<&DeclarativeFactorRecord> = page
        .records
        .iter()
        .filter(|r| {
            r.role == FactorRole::Context && r.lifecycle == DeclarativeLifecycle::Registered
        })
        .collect();
    let graveyard: Vec<&DeclarativeFactorRecord> = page
        .records
        .iter()
        .filter(|r| r.lifecycle == DeclarativeLifecycle::Rejected)
        .collect();

    push_line(
        &mut md,
        &format!("## Admitted Alpha Factors ({})", alpha_admitted.len()),
    );
    md.push('\n');
    push_line(
        &mut md,
        "| Name | Release ID | Mean IC | HAC t | q-value | Mono | Coverage | Trunc Diff | OOS |",
    );
    push_line(&mut md, "|---|---|---:|---:|---:|---:|---:|---:|---|");
    for r in &alpha_admitted {
        let short_id: String = r.release_id.chars().take(12).collect();
        push_line(
            &mut md,
            &format!(
                "| `{}` | `{}` | {} | {} | {} | {} | {} | {} | {} |",
                r.display_name,
                short_id,
                fmt_opt_f64(r.mean_ic, 4),
                fmt_opt_f64(r.hac_t, 2),
                fmt_opt_f64(r.adjusted_q_value, 4),
                fmt_opt_f64(r.monotonicity, 2),
                fmt_opt_f64(r.coverage, 3),
                fmt_opt_f64(r.truncation_max_diff, 1),
                r.out_of_sample_verdict
                    .map_or("—", DeclarativeOosVerdict::as_str),
            ),
        );
    }
    md.push('\n');

    push_line(
        &mut md,
        &format!("## Admitted Context Features ({})", context_admitted.len()),
    );
    md.push('\n');
    push_line(
        &mut md,
        "| Name | Release ID | Coverage | Finite Ratio | Trunc Diff | Aliases |",
    );
    push_line(&mut md, "|---|---|---:|---:|---:|---:|");
    for r in &context_admitted {
        let short_id: String = r.release_id.chars().take(12).collect();
        push_line(
            &mut md,
            &format!(
                "| `{}` | `{}` | {} | {} | {} | {} |",
                r.display_name,
                short_id,
                fmt_opt_f64(r.coverage, 3),
                fmt_opt_f64(r.finite_ratio, 3),
                fmt_opt_f64(r.truncation_max_diff, 1),
                r.alias_count,
            ),
        );
    }

    if include_graveyard {
        md.push('\n');
        push_line(
            &mut md,
            &format!("## Falsified Graveyard ({})", graveyard.len()),
        );
        md.push('\n');
        push_line(&mut md, "| Name | Role | Mean IC | q-value | Rejections |");
        push_line(&mut md, "|---|---|---:|---:|---|");
        for r in &graveyard {
            push_line(
                &mut md,
                &format!(
                    "| `{}` | `{}` | {} | {} | `{}` |",
                    r.display_name,
                    r.role.as_str(),
                    fmt_opt_f64(r.mean_ic, 4),
                    fmt_opt_f64(r.adjusted_q_value, 4),
                    r.admission_rejections.join(", "),
                ),
            );
        }
    }
    md
}

/// Render a read-only Train-only static HTML catalog report.
pub fn render_catalog_html(
    config: &DeclarativeWarehouseConfig,
    page: &DeclarativeFactorPage,
    include_graveyard: bool,
) -> String {
    let mut html = String::new();
    push_line(
        &mut html,
        "<!doctype html><html><head><meta charset=\"utf-8\">",
    );
    push_line(
        &mut html,
        &format!(
            "<title>FactorWarehouse Catalog — {}</title>",
            html_escape(&config.asset_class)
        ),
    );
    push_line(
        &mut html,
        "<style>body{font-family:system-ui,sans-serif;margin:24px}table{border-collapse:collapse;width:100%;margin-bottom:24px}th,td{border:1px solid #ddd;padding:6px 10px;text-align:left}th{background:#f4f6f8}</style>",
    );
    push_line(&mut html, "</head><body>");
    push_line(
        &mut html,
        &format!(
            "<h1>FactorWarehouse Catalog ({})</h1>",
            html_escape(&config.asset_class)
        ),
    );
    push_line(
        &mut html,
        &format!(
            "<p><strong>Train-only</strong> | is_val_max_date: <code>{}</code> | FDR: <code>{}</code> (alpha={:.3}) | M_cum: <strong>{}</strong></p>",
            html_escape(config.is_val_max_date.as_deref().unwrap_or("unset")),
            html_escape(&config.fdr_method),
            config.fdr_alpha,
            page.m_cum,
        ),
    );

    let mut sections: Vec<(&str, Vec<&DeclarativeFactorRecord>)> = vec![
        (
            "Admitted Alpha Factors",
            page.records
                .iter()
                .filter(|r| {
                    r.role == FactorRole::Alpha && r.lifecycle == DeclarativeLifecycle::Registered
                })
                .collect(),
        ),
        (
            "Admitted Context Features",
            page.records
                .iter()
                .filter(|r| {
                    r.role == FactorRole::Context && r.lifecycle == DeclarativeLifecycle::Registered
                })
                .collect(),
        ),
    ];
    if include_graveyard {
        sections.push((
            "Falsified Graveyard",
            page.records
                .iter()
                .filter(|r| r.lifecycle == DeclarativeLifecycle::Rejected)
                .collect(),
        ));
    }

    for (title, rows) in sections {
        push_line(
            &mut html,
            &format!("<h2>{} ({})</h2>", html_escape(title), rows.len()),
        );
        push_line(
            &mut html,
            "<table><thead><tr><th>Name</th><th>Role</th><th>Lifecycle</th><th>Mean IC</th><th>HAC t</th><th>q-value</th><th>Mono</th><th>Coverage</th><th>Trunc Diff</th><th>Rejections</th></tr></thead><tbody>",
        );
        for r in rows {
            push_line(
                &mut html,
                &format!(
                    "<tr><td><code>{}</code></td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td><code>{}</code></td></tr>",
                    html_escape(&r.display_name),
                    r.role.as_str(),
                    r.lifecycle.as_str(),
                    fmt_opt_f64(r.mean_ic, 4),
                    fmt_opt_f64(r.hac_t, 2),
                    fmt_opt_f64(r.adjusted_q_value, 4),
                    fmt_opt_f64(r.monotonicity, 2),
                    fmt_opt_f64(r.coverage, 3),
                    fmt_opt_f64(r.truncation_max_diff, 1),
                    html_escape(&r.admission_rejections.join(", ")),
                ),
            );
        }
        push_line(&mut html, "</tbody></table>");
    }
    push_line(&mut html, "</body></html>");
    html
}

/// Format a `Date` as ISO string (re-exported for helper callers).
pub fn format_date_iso(d: Date) -> String {
    date_to_iso(d)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bh_and_by_fdr_match_exact_analytic_values() {
        let make = |hash: &str, p: f64| AlphaAttemptRecord {
            attempt_id: format!("att-{hash}"),
            release_id: format!("rel-{hash}"),
            definition_id: format!("def-{hash}"),
            canonical_ast_hash: hash.to_string(),
            universe: "default".to_string(),
            family_id: "fam".to_string(),
            eval_window: ("2020-01-01".into(), "2022-12-31".into()),
            effective_p_value: p,
            raw_p_value: Some(p),
            mean_ic: Some(0.05),
            std_rank_ic: Some(0.08),
            scored_days: Some(250),
            hac_t: Some(3.0),
            monotonicity: Some(0.9),
            coverage: Some(1.0),
            finite_ratio: Some(1.0),
            truncation_max_diff: Some(0.0),
            paper_return_ann: None,
            live_return_ann: None,
            paper_vs_live_gap: None,
            max_peer_corr: None,
            power_status: DeclarativePowerStatus::Adequate,
            out_of_sample_verdict: DeclarativeOosVerdict::Fresh,
            evaluation_failed: false,
            recorded_at_micros: 1,
        };
        let a1 = make("h1", 0.01);
        let a2 = make("h2", 0.04);
        let a3 = make("h3", 0.03);
        let k1 = a1.hypothesis_key();
        let k2 = a2.hypothesis_key();
        let k3 = a3.hypothesis_key();
        let refs = vec![&a1, &a2, &a3];

        // BH for p = [0.01, 0.03, 0.04], m=3:
        // rank 1: 3/1 * 0.01 = 0.03
        // rank 2: 3/2 * 0.03 = 0.045 -> min with rank 3 (0.04) = 0.04
        // rank 3: 3/3 * 0.04 = 0.04
        let (m, bh) = compute_fdr_map(&refs, &[], "bh");
        assert_eq!(m, 3);
        assert!((bh[&k1] - 0.03).abs() < 1e-12);
        assert!((bh[&k3] - 0.04).abs() < 1e-12);
        assert!((bh[&k2] - 0.04).abs() < 1e-12);

        // BY harmonic c(3) = 1 + 1/2 + 1/3 = 11/6
        let c3 = 1.0 + 0.5 + 1.0 / 3.0;
        let (m_by, by) = compute_fdr_map(&refs, &[], "by");
        assert_eq!(m_by, 3);
        assert!((by[&k1] - (3.0 * c3 * 0.01)).abs() < 1e-12);
        assert!((by[&k3] - (3.0 * c3 / 3.0 * 0.04)).abs() < 1e-12);
        assert!((by[&k2] - (3.0 * c3 / 3.0 * 0.04)).abs() < 1e-12);

        // Shared deduplicated union with external TrialLedger record:
        // h1 overlaps on "{start}|{end}|{hash}" (counted once), h4 is external -> m_cum = 4.
        let ext = vec![
            (a1.ledger_match_key(), 0.01),
            ("2020-01-01|2022-12-31|h4".to_string(), 0.50),
        ];
        let (m_union, bh_union) = compute_fdr_map(&refs, &ext, "bh");
        assert_eq!(m_union, 4);
        assert!((bh_union[&k1] - 0.04).abs() < 1e-12);
    }

    #[test]
    fn reserve_deduplicates_ast_synonyms_and_isolates_roles() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = DeclarativeWarehouseConfig {
            store_dir: dir.path().to_path_buf(),
            asset_class: "cn_cb".to_string(),
            ..Default::default()
        };
        let wh = DeclarativeFactorWarehouse::new(cfg).unwrap();

        let c1 = DeclarativeCandidateInput {
            name: "alpha_v1".into(),
            expression: "cs_rank(close)".into(),
            universe: Some("U_entry".into()),
            direction: "long".into(),
            role: FactorRole::Alpha,
            tags: vec!["val".into()],
            market: "cn_cb".into(),
            supersedes: None,
            revision_reason: None,
            truncation_max_diff: None,
            paper_vs_live_gap: None,
            max_peer_corr: None,
            pillar: None,
            hypothesis: None,
        };
        let r1 = wh.reserve(&c1).unwrap();
        assert!(!r1.existing_definition_alias);

        // Same canonical AST (whitespace/parentheses) -> exact synonym deduplication!
        let mut c2 = c1.clone();
        c2.name = "alpha_v1_synonym".into();
        c2.expression = "cs_rank( (close) )".into();
        let r2 = wh.reserve(&c2).unwrap();
        assert!(r2.existing_definition_alias);
        assert_eq!(r2.release_id, r1.release_id);
        assert_eq!(wh.aliases(&r1.release_id, None, 100).unwrap().len(), 2);

        // Same expression under role="context" MUST be a distinct release (role isolation)!
        let mut c3 = c1.clone();
        c3.name = "ctx_close_rank".into();
        c3.role = FactorRole::Context;
        let r3 = wh.reserve(&c3).unwrap();
        assert!(!r3.existing_definition_alias);
        assert_ne!(r3.release_id, r1.release_id);
    }
}
