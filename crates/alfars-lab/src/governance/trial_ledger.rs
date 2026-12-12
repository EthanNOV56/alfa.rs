//! Persistent cross-session, asset-scoped 3-ledger trial governance (`AF-062`).
//!
//! Provides strict opt-in (`TrialLedgerMode::Off` by default — zero disk I/O)
//! cross-session multiple-testing accounting with an unbypassable OOS firewall:
//!
//! 1. **Factor Ledger (`Train`)**: deduplicated factor screening trials with
//!    cumulative Benjamini-Hochberg (`bh_q`) and Benjamini-Yekutieli (`by_q`)
//!    FDR adjustment across the full cross-session pool `m_cum`.
//! 2. **Strategy Ledger (`Val`)**: deduplicated strategy trials with pairwise
//!    aligned return correlation matrix, effective independent trial count
//!    (`n_eff_corr`, `n_eff_eigen`), empirical cross-trial Sharpe dispersion
//!    (`sr_trials_std_ann`), and Bailey & Lopez de Prado (2014) cumulative
//!    Deflated Sharpe Ratio (`cumulative_dsr`).
//! 3. **Test Unseal Counter (`Test`)**: append-only audit counter recording ONLY
//!    unseal metadata (`strategy_fingerprint`, `eval_window`,
//!    `pre_registered_gate_meta`, `recorded_at`). Never stores Test return
//!    curves or Test scores, and is never read by Train/Val ledger queries.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use alfars_persistence::PersistenceError;
use alfars_persistence::atomic::lock::ExclusiveFileLock;
use alfars_persistence::atomic::{AtomicWriteOptions, write_bytes_atomic};
use alfars_persistence::fs::read_regular_nofollow_bounded;
use alfars_risk::effective_rank_eigen;

use crate::error::LabError;

const LEDGER_SCHEMA_VERSION: u32 = 1;
const PERIODS_PER_YEAR: f64 = 252.0;
const LOCK_ACQUIRE_TIMEOUT: Duration = Duration::from_secs(10);
const LOCK_INITIAL_BACKOFF: Duration = Duration::from_millis(1);
const LOCK_MAX_BACKOFF: Duration = Duration::from_millis(50);
const MAX_TRIAL_LEDGER_TOML_BYTES: usize = 1024 * 1024;
const MAX_TRIAL_LEDGER_JSON_BYTES: usize = 64 * 1024 * 1024;

const FACTOR_LEDGER_FILE: &str = "factor_ledger.json";
const STRATEGY_LEDGER_FILE: &str = "strategy_ledger.json";
const TEST_UNSEAL_LEDGER_FILE: &str = "test_unseal_ledger.json";

/// Custom JSON codec for `f64` that preserves `NaN` / non-finite floats as `null`
/// across serde_json round-trips instead of failing deserialization.
mod serde_f64_or_nan {
    use super::*;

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

/// Custom JSON codec for `Vec<f64>` preserving non-finite elements as `null`.
mod serde_vec_f64_or_nan {
    use super::*;

    pub(super) fn serialize<S: Serializer>(vals: &[f64], serializer: S) -> Result<S::Ok, S::Error> {
        let mapped: Vec<Option<f64>> = vals
            .iter()
            .map(|&v| if v.is_finite() { Some(v) } else { None })
            .collect();
        mapped.serialize(serializer)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<f64>, D::Error> {
        let mapped = Vec::<Option<f64>>::deserialize(deserializer)?;
        Ok(mapped.into_iter().map(|v| v.unwrap_or(f64::NAN)).collect())
    }
}

/// Operating mode of a [`TrialLedger`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum TrialLedgerMode {
    /// Disabled (default): zero disk I/O; records are no-ops and queries return empty.
    #[default]
    Off,
    /// Read-only inspection: queries persisted ledgers cleanly without mutating disk files.
    Readonly,
    /// Active recording: appends deduplicated trials atomically to disk.
    Record,
}

/// Logical data-split role governing which ledger may be accessed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TrialSplitRole {
    Train,
    Val,
    Test,
}

/// Compute canonical expression hash for a factor signal, normalizing through
/// L2 `alfars_expr::parse_checked_program` when an expression is available and
/// falling back to L0a SHA-256 hex digest otherwise.
pub fn canonical_expr_hash(
    expression: Option<&str>,
    deterministic_fingerprint: Option<&str>,
    fallback_key: &str,
) -> String {
    if let Some(expr) = expression.map(str::trim).filter(|s| !s.is_empty()) {
        let operators = alfars_expr::OperatorRegistry::platform();
        if let Ok(checked) = alfars_expr::parse_checked_program(expr, &operators) {
            return checked.normalized().key().0.clone();
        }
        return crate::Sha256Hasher::digest_hex(expr.as_bytes());
    }
    if let Some(fp) = deterministic_fingerprint
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return crate::Sha256Hasher::digest_hex(fp.as_bytes());
    }
    crate::Sha256Hasher::digest_hex(fallback_key.as_bytes())
}

/// Per-factor summary outcome recorded into the Train factor trial ledger during
/// batch quantile screening (`backtest_quantiles_many`).
#[derive(Debug, Clone)]
pub struct FactorBatchTrialOutcome {
    pub factor_name: String,
    pub expr_hash: String,
    pub mean_ic: f64,
    pub hac_t: f64,
    pub p_value: f64,
}

/// Per-strategy evaluation input recorded into the Val strategy trial ledger
/// during batch strategy comparison (`backtest_many`).
#[derive(Debug, Clone)]
pub struct StrategyBatchTrialInput {
    pub strategy_name: String,
    pub pipeline_fingerprint: String,
    pub exec_fingerprint: String,
    pub eval_window: (String, String),
    pub sharpe_ann: f64,
    pub daily_dates: Vec<String>,
    pub daily_returns: Vec<f64>,
}

/// Scope key identifying an asset-class ledger slice for querying.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TrialScopeKey {
    pub asset_class: String,
    pub split_role: TrialSplitRole,
    pub window_start: String,
    pub window_end: String,
}

/// Configuration for constructing a [`TrialLedger`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrialLedgerConfig {
    pub store_dir: PathBuf,
    pub mode: TrialLedgerMode,
    pub asset_class: String,
    /// Optional upper bound (`YYYY-MM-DD`) separating Train/Val from Test.
    /// When set, Train/Val writes whose `eval_window.1 > is_val_max_date` fail closed.
    pub is_val_max_date: Option<String>,
}

impl Default for TrialLedgerConfig {
    fn default() -> Self {
        Self {
            store_dir: PathBuf::new(),
            mode: TrialLedgerMode::Off,
            asset_class: "default".to_string(),
            is_val_max_date: None,
        }
    }
}

/// Resolve a workspace-level shared ledger anchor when `store_dir` is omitted (`AF-099`).
///
/// Precedence: explicit `store_dir` > `ALFARS_TRIAL_LEDGER_DIR` env var > `[trial_ledger]` TOML `store_dir`.
pub fn resolve_trial_ledger_store_dir(
    explicit: Option<PathBuf>,
    config_fallback: Option<PathBuf>,
    mode: TrialLedgerMode,
) -> Result<PathBuf, LabError> {
    if let Some(p) = explicit
        && !p.as_os_str().is_empty()
    {
        return Ok(p);
    }
    if let Ok(env_val) = std::env::var("ALFARS_TRIAL_LEDGER_DIR") {
        let trimmed = env_val.trim();
        if !trimmed.is_empty() {
            return Ok(PathBuf::from(trimmed));
        }
    }
    if let Some(p) = config_fallback
        && !p.as_os_str().is_empty()
    {
        return Ok(p);
    }
    if mode == TrialLedgerMode::Off {
        return Ok(PathBuf::new());
    }
    Err(LabError::Internal(
        "TrialLedgerConfig(mode != 'off') requires store_dir, ALFARS_TRIAL_LEDGER_DIR, or [trial_ledger].store_dir in config TOML"
            .into(),
    ))
}

/// Load optional `[trial_ledger]` section from a `from_config` TOML file (`AF-099`).
pub fn load_trial_ledger_config_from_toml(
    path: &Path,
) -> Result<Option<TrialLedgerConfig>, LabError> {
    let Ok(raw_bytes) = read_regular_nofollow_bounded(path, MAX_TRIAL_LEDGER_TOML_BYTES) else {
        return Ok(None);
    };
    let Ok(raw_toml) = String::from_utf8(raw_bytes) else {
        return Ok(None);
    };
    let Ok(parsed_val) = toml::from_str::<toml::Value>(&raw_toml) else {
        return Ok(None);
    };
    let Some(tl_tbl) = parsed_val.get("trial_ledger").and_then(|v| v.as_table()) else {
        return Ok(None);
    };
    let mode_str = tl_tbl.get("mode").and_then(|v| v.as_str()).unwrap_or("off");
    let mode = match mode_str {
        "off" => TrialLedgerMode::Off,
        "readonly" => TrialLedgerMode::Readonly,
        "record" => TrialLedgerMode::Record,
        other => {
            return Err(LabError::Internal(format!(
                "[trial_ledger].mode must be 'off', 'readonly', or 'record' (got {other:?})"
            )));
        }
    };
    let toml_dir = tl_tbl
        .get("store_dir")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
        .map(|s| PathBuf::from(s.trim()));
    let store_dir = resolve_trial_ledger_store_dir(None, toml_dir, mode)?;
    let asset_class = tl_tbl
        .get("asset_class")
        .and_then(|v| v.as_str())
        .unwrap_or("default")
        .to_string();
    let is_val_max_date = tl_tbl
        .get("is_val_max_date")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.trim().to_string());
    Ok(Some(TrialLedgerConfig {
        store_dir,
        mode,
        asset_class,
        is_val_max_date,
    }))
}

/// Single factor screening trial recorded in the `Train` factor ledger.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FactorTrialRecord {
    pub dataset_fingerprint: String,
    pub eval_window: (String, String),
    pub label_spec: String,
    pub canonical_expr_ast_hash: String,
    pub factor_name: String,
    #[serde(with = "serde_f64_or_nan")]
    pub mean_ic: f64,
    #[serde(with = "serde_f64_or_nan")]
    pub hac_t: f64,
    #[serde(with = "serde_f64_or_nan")]
    pub p_value: f64,
    pub recorded_at: String,
}

impl FactorTrialRecord {
    fn dedup_key(&self) -> (&str, &str, &str, &str, &str) {
        (
            self.dataset_fingerprint.as_str(),
            self.eval_window.0.as_str(),
            self.eval_window.1.as_str(),
            self.label_spec.as_str(),
            self.canonical_expr_ast_hash.as_str(),
        )
    }
}

/// Factor trial entry enriched with cumulative cross-session BH/BY q-values.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FactorLedgerEntryWithFdr {
    pub record: FactorTrialRecord,
    #[serde(with = "serde_f64_or_nan")]
    pub bh_q: f64,
    #[serde(with = "serde_f64_or_nan")]
    pub by_q: f64,
}

/// Summary returned by [`TrialLedger::query_factor_ledger`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FactorLedgerSummary {
    pub m_cum: usize,
    pub entries: Vec<FactorLedgerEntryWithFdr>,
}

/// Single strategy evaluation trial recorded in the `Val` strategy ledger.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StrategyTrialRecord {
    pub dataset_fingerprint: String,
    pub eval_window: (String, String),
    pub pipeline_fingerprint: String,
    pub exec_fingerprint: String,
    pub strategy_name: String,
    #[serde(with = "serde_f64_or_nan")]
    pub sharpe_ann: f64,
    #[serde(with = "serde_f64_or_nan")]
    pub skewness: f64,
    #[serde(with = "serde_f64_or_nan")]
    pub excess_kurtosis: f64,
    pub n_obs: usize,
    pub daily_dates: Vec<String>,
    #[serde(with = "serde_vec_f64_or_nan")]
    pub daily_returns: Vec<f64>,
    pub recorded_at: String,
}

impl StrategyTrialRecord {
    fn dedup_key(&self) -> (&str, &str, &str, &str, &str) {
        (
            self.dataset_fingerprint.as_str(),
            self.eval_window.0.as_str(),
            self.eval_window.1.as_str(),
            self.pipeline_fingerprint.as_str(),
            self.exec_fingerprint.as_str(),
        )
    }
}

/// Strategy trial entry enriched with cumulative Deflated Sharpe Ratio.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StrategyLedgerEntryWithDsr {
    pub record: StrategyTrialRecord,
    #[serde(with = "serde_f64_or_nan")]
    pub cumulative_dsr: f64,
    #[serde(with = "serde_f64_or_nan")]
    pub sr_benchmark_ann: f64,
}

/// Summary returned by [`TrialLedger::query_strategy_ledger`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StrategyLedgerSummary {
    pub n_strategies: usize,
    /// Primary effective number of independent trials (`n_eff_eigen`).
    #[serde(with = "serde_f64_or_nan")]
    pub n_eff: f64,
    /// Correlation-based effective trials: `1 + (K - 1) * (1 - mean_pos_offdiag_corr)`.
    #[serde(with = "serde_f64_or_nan")]
    pub n_eff_corr: f64,
    /// Participation-ratio eigenvalue effective trials: `(sum lambda_i)^2 / sum lambda_i^2`.
    #[serde(with = "serde_f64_or_nan")]
    pub n_eff_eigen: f64,
    /// Sample standard deviation of `sharpe_ann` across unique recorded strategies (`0.0` if `K < 2`).
    #[serde(with = "serde_f64_or_nan")]
    pub sr_trials_std_ann: f64,
    /// Row-major `K x K` pairwise aligned return correlation matrix.
    #[serde(with = "serde_vec_f64_or_nan")]
    pub corr_matrix: Vec<f64>,
    pub entries: Vec<StrategyLedgerEntryWithDsr>,
}

/// Audit-only Test unseal event record.
///
/// Strictly forbids storing Test return curves or Test performance metrics.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TestUnsealRecord {
    pub strategy_fingerprint: String,
    pub eval_window: (String, String),
    pub pre_registered_gate_meta: String,
    pub recorded_at: String,
}

/// Summary returned by [`TrialLedger::query_test_unseals`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TestUnsealSummary {
    pub n_test_unseals: usize,
    pub entries: Vec<TestUnsealRecord>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct FactorLedgerFile {
    schema_version: u32,
    asset_class: String,
    records: Vec<FactorTrialRecord>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct StrategyLedgerFile {
    schema_version: u32,
    asset_class: String,
    records: Vec<StrategyTrialRecord>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct TestUnsealLedgerFile {
    schema_version: u32,
    asset_class: String,
    records: Vec<TestUnsealRecord>,
}

/// Sanitize an `asset_class` string into a safe single directory name component.
fn sanitize_asset_class(raw: &str) -> Result<String, LabError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "." || trimmed == ".." {
        return Err(LabError::Internal(format!(
            "trial ledger asset_class must be a non-empty identifier (got {raw:?})"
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
            "trial ledger asset_class {raw:?} has no alphanumeric characters"
        )));
    }
    Ok(sanitized)
}

fn read_json_if_exists<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<Option<T>, LabError> {
    let bytes = match read_regular_nofollow_bounded(path, MAX_TRIAL_LEDGER_JSON_BYTES) {
        Ok(bytes) => bytes,
        Err(PersistenceError::NotFound) => return Ok(None),
        Err(e) => {
            return Err(LabError::Internal(format!(
                "trial ledger read failed ({}): {e}",
                path.display()
            )));
        }
    };
    let parsed = serde_json::from_slice::<T>(&bytes).map_err(|e| {
        LabError::Internal(format!(
            "trial ledger parse failed ({}): {e}",
            path.display()
        ))
    })?;
    Ok(Some(parsed))
}

fn acquire_file_lock_with_timeout(
    lock_path: &Path,
    timeout: Duration,
) -> Result<ExclusiveFileLock, LabError> {
    if let Some(parent) = lock_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| {
            LabError::Internal(format!(
                "trial ledger create directory failed ({}): {e}",
                parent.display()
            ))
        })?;
    }
    let deadline = Instant::now() + timeout;
    let mut backoff = LOCK_INITIAL_BACKOFF;
    loop {
        match ExclusiveFileLock::try_acquire(lock_path) {
            Ok(lock) => return Ok(lock),
            Err(PersistenceError::Busy(reason)) => {
                let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                    return Err(LabError::Internal(format!(
                        "trial ledger cross-process lock timed out ({}): {reason}",
                        lock_path.display()
                    )));
                };
                if remaining.is_zero() {
                    return Err(LabError::Internal(format!(
                        "trial ledger cross-process lock timed out ({}): {reason}",
                        lock_path.display()
                    )));
                }
                std::thread::sleep(backoff.min(remaining));
                backoff = backoff.saturating_mul(2).min(LOCK_MAX_BACKOFF);
            }
            Err(err) => {
                return Err(LabError::Internal(format!(
                    "trial ledger cross-process lock failed ({}): {err}",
                    lock_path.display()
                )));
            }
        }
    }
}

fn write_json_atomic<T: Serialize>(path: &Path, value: &T) -> Result<(), LabError> {
    let payload = serde_json::to_vec_pretty(value)
        .map_err(|e| LabError::Internal(format!("trial ledger serialize failed: {e}")))?;
    let options = AtomicWriteOptions {
        create_parents: true,
        unix_mode: Some(0o600),
        sync_parent: true,
    };
    write_bytes_atomic(path, &payload, &options).map_err(|e| {
        LabError::Internal(format!(
            "trial ledger atomic write failed ({}): {e}",
            path.display()
        ))
    })
}

fn matches_window(record_window: &(String, String), scope: &TrialScopeKey) -> bool {
    if scope.window_start.is_empty() && scope.window_end.is_empty() {
        return true;
    }
    let start_ok = scope.window_start.is_empty() || record_window.0 == scope.window_start;
    let end_ok = scope.window_end.is_empty() || record_window.1 == scope.window_end;
    start_ok && end_ok
}

/// Compute cumulative Benjamini-Hochberg (`bh_q`) and Benjamini-Yekutieli (`by_q`)
/// step-up adjusted q-values across `records`, conservatively mapping non-finite
/// p-values to `1.0` so cumulative family size `m == records.len()` before masking
/// original non-finite slots back to `f64::NAN`.
fn compute_fdr_adjustments(records: &[FactorTrialRecord]) -> (Vec<f64>, Vec<f64>) {
    if records.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let conservative_p: Vec<f64> = records
        .iter()
        .map(|r| {
            if r.p_value.is_finite() {
                r.p_value.clamp(0.0, 1.0)
            } else {
                1.0
            }
        })
        .collect();
    let mut bh_q = alfars_diag::bh_fdr_nan_safe(&conservative_p);
    let mut by_q = alfars_diag::by_fdr_nan_safe(&conservative_p);
    for (i, r) in records.iter().enumerate() {
        if !r.p_value.is_finite() {
            if let Some(slot) = bh_q.get_mut(i) {
                *slot = f64::NAN;
            }
            if let Some(slot) = by_q.get_mut(i) {
                *slot = f64::NAN;
            }
        }
    }
    (bh_q, by_q)
}

/// Compute Pearson correlation over date-aligned finite overlapping return observations.
fn aligned_return_corr(
    a: &std::collections::BTreeMap<&str, f64>,
    b: &std::collections::BTreeMap<&str, f64>,
) -> f64 {
    let (small, large) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    let mut xs: Vec<f64> = Vec::with_capacity(small.len());
    let mut ys: Vec<f64> = Vec::with_capacity(small.len());
    for (&dt, &va) in small {
        if let Some(&vb) = large.get(dt)
            && va.is_finite()
            && vb.is_finite()
        {
            xs.push(va);
            ys.push(vb);
        }
    }
    alfars_diag::pearson_corr(&xs, &ys).unwrap_or(0.0)
}

/// Compute Bailey & Lopez de Prado (2014) cumulative Deflated Sharpe Ratio from
/// stored strategy summary moments and cross-trial parameters.
fn compute_strategy_dsr(
    rec: &StrategyTrialRecord,
    n_trials: usize,
    sr_trials_std_ann: f64,
) -> (f64, f64) {
    if !sr_trials_std_ann.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    let res = alfars_diag::deflated_sharpe_from_moments(
        rec.sharpe_ann,
        rec.skewness,
        rec.excess_kurtosis,
        rec.n_obs,
        n_trials,
        PERIODS_PER_YEAR,
        Some(sr_trials_std_ann.max(0.0)),
    );
    (res.dsr, res.sr_benchmark_ann)
}

/// Persistent asset-scoped 3-ledger trial governance handle (`AF-062`).
pub struct TrialLedger {
    config: TrialLedgerConfig,
    io_lock: Mutex<()>,
}

impl std::fmt::Debug for TrialLedger {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TrialLedger")
            .field("config", &self.config)
            .finish()
    }
}

impl TrialLedger {
    /// Create a new [`TrialLedger`] from `config`.
    ///
    /// Performs **zero disk I/O** on construction regardless of mode.
    pub fn new(config: TrialLedgerConfig) -> Result<Self, LabError> {
        if config.mode != TrialLedgerMode::Off {
            let _ = sanitize_asset_class(&config.asset_class)?;
            if config.store_dir.as_os_str().is_empty() {
                return Err(LabError::Internal(
                    "trial ledger store_dir must be non-empty when mode != Off".into(),
                ));
            }
        }
        Ok(Self {
            config,
            io_lock: Mutex::new(()),
        })
    }

    pub fn config(&self) -> &TrialLedgerConfig {
        &self.config
    }

    pub fn mode(&self) -> TrialLedgerMode {
        self.config.mode
    }

    fn ledger_path(&self, asset_class: &str, filename: &str) -> Result<PathBuf, LabError> {
        let safe = sanitize_asset_class(asset_class)?;
        Ok(self.config.store_dir.join(safe).join(filename))
    }

    fn acquire_ledger_lock(
        &self,
        asset_class: &str,
        filename: &str,
    ) -> Result<ExclusiveFileLock, LabError> {
        let safe = sanitize_asset_class(asset_class)?;
        let lock_path = self
            .config
            .store_dir
            .join(safe)
            .join(format!("{filename}.lock"));
        acquire_file_lock_with_timeout(&lock_path, LOCK_ACQUIRE_TIMEOUT)
    }

    fn enforce_is_val_boundary(&self, eval_end: &str, role: &str) -> Result<(), LabError> {
        if let Some(ref max_date) = self.config.is_val_max_date
            && !max_date.is_empty()
            && eval_end > max_date.as_str()
        {
            return Err(LabError::Lookahead {
                detail: format!(
                    "trial ledger {role} eval_window end ({eval_end}) exceeds is_val_max_date ({max_date})"
                ),
            });
        }
        Ok(())
    }

    /// Record a `Train` factor screening trial.
    ///
    /// - Returns `Ok(false)` with zero disk I/O when `mode == Off`.
    /// - Returns `Err` without touching disk when `mode == Readonly`.
    /// - Returns `Ok(true)` if newly appended, `Ok(false)` if deduplicated by
    ///   `(dataset_fingerprint, eval_window, label_spec, canonical_expr_ast_hash)`.
    pub fn record_factor_trial(&self, record: FactorTrialRecord) -> Result<bool, LabError> {
        match self.config.mode {
            TrialLedgerMode::Off => return Ok(false),
            TrialLedgerMode::Readonly => {
                return Err(LabError::Internal(
                    "trial ledger is in readonly mode; cannot record factor trial".into(),
                ));
            }
            TrialLedgerMode::Record => {}
        }
        self.enforce_is_val_boundary(&record.eval_window.1, "Train factor")?;

        let _guard = self
            .io_lock
            .lock()
            .map_err(|_| LabError::Internal("trial ledger lock poisoned".into()))?;
        let _file_lock = self.acquire_ledger_lock(&self.config.asset_class, FACTOR_LEDGER_FILE)?;
        let path = self.ledger_path(&self.config.asset_class, FACTOR_LEDGER_FILE)?;
        let mut file_data =
            read_json_if_exists::<FactorLedgerFile>(&path)?.unwrap_or_else(|| FactorLedgerFile {
                schema_version: LEDGER_SCHEMA_VERSION,
                asset_class: self.config.asset_class.clone(),
                records: Vec::new(),
            });

        let new_key = record.dedup_key();
        if file_data.records.iter().any(|r| r.dedup_key() == new_key) {
            return Ok(false);
        }
        file_data.records.push(record);
        write_json_atomic(&path, &file_data)?;
        Ok(true)
    }

    /// Query the `Train` factor ledger for `scope`, recomputing cumulative
    /// BH (`bh_q`) and BY (`by_q`) q-values across the full deduplicated pool `m_cum`.
    ///
    /// Never reads `test_unseal_ledger.json` and rejects `TrialSplitRole::Test`.
    pub fn query_factor_ledger(
        &self,
        scope: &TrialScopeKey,
    ) -> Result<FactorLedgerSummary, LabError> {
        if scope.split_role == TrialSplitRole::Test {
            return Err(LabError::Lookahead {
                detail: "OOS firewall: query_factor_ledger forbids TrialSplitRole::Test".into(),
            });
        }
        if self.config.mode == TrialLedgerMode::Off {
            return Ok(FactorLedgerSummary {
                m_cum: 0,
                entries: Vec::new(),
            });
        }

        let _guard = self
            .io_lock
            .lock()
            .map_err(|_| LabError::Internal("trial ledger lock poisoned".into()))?;
        let path = self.ledger_path(&scope.asset_class, FACTOR_LEDGER_FILE)?;
        let Some(file_data) = read_json_if_exists::<FactorLedgerFile>(&path)? else {
            return Ok(FactorLedgerSummary {
                m_cum: 0,
                entries: Vec::new(),
            });
        };

        // Enforce deduplication defensively even if a file was edited externally.
        let mut seen: HashMap<(String, String, String, String, String), ()> = HashMap::new();
        let mut matched: Vec<FactorTrialRecord> = Vec::new();
        for rec in file_data.records {
            if !matches_window(&rec.eval_window, scope) {
                continue;
            }
            let key = (
                rec.dataset_fingerprint.clone(),
                rec.eval_window.0.clone(),
                rec.eval_window.1.clone(),
                rec.label_spec.clone(),
                rec.canonical_expr_ast_hash.clone(),
            );
            if seen.insert(key, ()).is_none() {
                matched.push(rec);
            }
        }

        let m_cum = matched.len();
        let (bh_qs, by_qs) = compute_fdr_adjustments(&matched);
        let entries = matched
            .into_iter()
            .zip(bh_qs)
            .zip(by_qs)
            .map(|((record, bh_q), by_q)| FactorLedgerEntryWithFdr { record, bh_q, by_q })
            .collect();

        Ok(FactorLedgerSummary { m_cum, entries })
    }

    /// Record a `Val` strategy trial.
    ///
    /// - Returns `Ok(false)` with zero disk I/O when `mode == Off`.
    /// - Returns `Err` without touching disk when `mode == Readonly`.
    /// - Returns `Ok(true)` if newly appended, `Ok(false)` if deduplicated by
    ///   `(dataset_fingerprint, eval_window, pipeline_fingerprint, exec_fingerprint)`.
    pub fn record_strategy_trial(&self, record: StrategyTrialRecord) -> Result<bool, LabError> {
        match self.config.mode {
            TrialLedgerMode::Off => return Ok(false),
            TrialLedgerMode::Readonly => {
                return Err(LabError::Internal(
                    "trial ledger is in readonly mode; cannot record strategy trial".into(),
                ));
            }
            TrialLedgerMode::Record => {}
        }
        if record.daily_dates.len() != record.daily_returns.len() {
            return Err(LabError::Internal(format!(
                "strategy trial daily_dates length ({}) != daily_returns length ({})",
                record.daily_dates.len(),
                record.daily_returns.len()
            )));
        }
        self.enforce_is_val_boundary(&record.eval_window.1, "Val strategy")?;

        let _guard = self
            .io_lock
            .lock()
            .map_err(|_| LabError::Internal("trial ledger lock poisoned".into()))?;
        let _file_lock =
            self.acquire_ledger_lock(&self.config.asset_class, STRATEGY_LEDGER_FILE)?;
        let path = self.ledger_path(&self.config.asset_class, STRATEGY_LEDGER_FILE)?;
        let mut file_data =
            read_json_if_exists::<StrategyLedgerFile>(&path)?.unwrap_or_else(|| {
                StrategyLedgerFile {
                    schema_version: LEDGER_SCHEMA_VERSION,
                    asset_class: self.config.asset_class.clone(),
                    records: Vec::new(),
                }
            });

        let new_key = record.dedup_key();
        if file_data.records.iter().any(|r| r.dedup_key() == new_key) {
            return Ok(false);
        }
        file_data.records.push(record);
        write_json_atomic(&path, &file_data)?;
        Ok(true)
    }

    /// Query the `Val` strategy ledger for `scope`, computing pairwise aligned
    /// return correlation matrix, `n_eff_corr`, `n_eff_eigen`, empirical
    /// `sr_trials_std_ann`, and per-strategy `cumulative_dsr`.
    ///
    /// Never reads `test_unseal_ledger.json` and rejects `TrialSplitRole::Test`.
    pub fn query_strategy_ledger(
        &self,
        scope: &TrialScopeKey,
    ) -> Result<StrategyLedgerSummary, LabError> {
        if scope.split_role == TrialSplitRole::Test {
            return Err(LabError::Lookahead {
                detail: "OOS firewall: query_strategy_ledger forbids TrialSplitRole::Test".into(),
            });
        }
        if self.config.mode == TrialLedgerMode::Off {
            return Ok(StrategyLedgerSummary {
                n_strategies: 0,
                n_eff: 0.0,
                n_eff_corr: 0.0,
                n_eff_eigen: 0.0,
                sr_trials_std_ann: 0.0,
                corr_matrix: Vec::new(),
                entries: Vec::new(),
            });
        }

        let _guard = self
            .io_lock
            .lock()
            .map_err(|_| LabError::Internal("trial ledger lock poisoned".into()))?;
        let path = self.ledger_path(&scope.asset_class, STRATEGY_LEDGER_FILE)?;
        let Some(file_data) = read_json_if_exists::<StrategyLedgerFile>(&path)? else {
            return Ok(StrategyLedgerSummary {
                n_strategies: 0,
                n_eff: 0.0,
                n_eff_corr: 0.0,
                n_eff_eigen: 0.0,
                sr_trials_std_ann: 0.0,
                corr_matrix: Vec::new(),
                entries: Vec::new(),
            });
        };

        let mut seen: HashMap<(String, String, String, String, String), ()> = HashMap::new();
        let mut matched: Vec<StrategyTrialRecord> = Vec::new();
        for rec in file_data.records {
            if !matches_window(&rec.eval_window, scope) {
                continue;
            }
            let key = (
                rec.dataset_fingerprint.clone(),
                rec.eval_window.0.clone(),
                rec.eval_window.1.clone(),
                rec.pipeline_fingerprint.clone(),
                rec.exec_fingerprint.clone(),
            );
            if seen.insert(key, ()).is_none() {
                matched.push(rec);
            }
        }

        let k = matched.len();
        if k == 0 {
            return Ok(StrategyLedgerSummary {
                n_strategies: 0,
                n_eff: 0.0,
                n_eff_corr: 0.0,
                n_eff_eigen: 0.0,
                sr_trials_std_ann: 0.0,
                corr_matrix: Vec::new(),
                entries: Vec::new(),
            });
        }

        // Build per-strategy date -> return maps (BTreeMap for deterministic f64 summation order).
        let ret_maps: Vec<std::collections::BTreeMap<&str, f64>> = matched
            .iter()
            .map(|r| {
                r.daily_dates
                    .iter()
                    .zip(r.daily_returns.iter())
                    .filter(|(_, v)| v.is_finite())
                    .map(|(d, &v)| (d.as_str(), v))
                    .collect()
            })
            .collect();

        let mut corr_matrix = vec![0.0_f64; k * k];
        let mut pos_corr_sum = 0.0_f64;
        let mut offdiag_pairs = 0usize;
        for (i, map_i) in ret_maps.iter().enumerate() {
            if let Some(slot) = corr_matrix.get_mut(i * k + i) {
                *slot = 1.0;
            }
            if let Some(rest) = ret_maps.get((i + 1)..) {
                for (offset, map_j) in rest.iter().enumerate() {
                    let j = i + 1 + offset;
                    let rho = aligned_return_corr(map_i, map_j);
                    if let Some(slot) = corr_matrix.get_mut(i * k + j) {
                        *slot = rho;
                    }
                    if let Some(slot) = corr_matrix.get_mut(j * k + i) {
                        *slot = rho;
                    }
                    pos_corr_sum += rho.max(0.0);
                    offdiag_pairs += 1;
                }
            }
        }

        let k_f = k as f64;
        let n_eff_corr = if k <= 1 {
            1.0
        } else {
            let mean_pos = pos_corr_sum / (offdiag_pairs as f64);
            (1.0 + (k_f - 1.0) * (1.0 - mean_pos)).clamp(1.0, k_f)
        };

        let n_eff_eigen = effective_rank_eigen(&corr_matrix, k)
            .map_err(|e| LabError::Internal(format!("trial ledger effective rank: {e}")))?;

        let n_eff = n_eff_eigen;

        // Empirical sample standard deviation of annualized Sharpe across unique strategies.
        let finite_srs: Vec<f64> = matched
            .iter()
            .map(|r| r.sharpe_ann)
            .filter(|v| v.is_finite())
            .collect();
        let sr_trials_std_ann = if finite_srs.len() < 2 {
            0.0
        } else {
            let m = finite_srs.len() as f64;
            let mean = finite_srs.iter().sum::<f64>() / m;
            let var = finite_srs.iter().map(|&s| (s - mean).powi(2)).sum::<f64>()
                / ((finite_srs.len() - 1) as f64);
            var.sqrt()
        };

        let n_trials = if k <= 1 || n_eff <= 1.0 + 1e-12 {
            1usize
        } else {
            n_eff.ceil().max(1.0) as usize
        };

        let entries: Vec<StrategyLedgerEntryWithDsr> = matched
            .into_iter()
            .map(|record| {
                let (cumulative_dsr, sr_benchmark_ann) =
                    compute_strategy_dsr(&record, n_trials, sr_trials_std_ann);
                StrategyLedgerEntryWithDsr {
                    record,
                    cumulative_dsr,
                    sr_benchmark_ann,
                }
            })
            .collect();

        Ok(StrategyLedgerSummary {
            n_strategies: k,
            n_eff,
            n_eff_corr,
            n_eff_eigen,
            sr_trials_std_ann,
            corr_matrix,
            entries,
        })
    }

    /// Append an audit-only `Test` unseal event.
    ///
    /// - Returns `Ok(false)` with zero disk I/O when `mode == Off`.
    /// - Returns `Err` without touching disk when `mode == Readonly`.
    /// - Always appends in `Record` mode so every Test unseal is audited.
    pub fn record_test_unseal(&self, record: TestUnsealRecord) -> Result<bool, LabError> {
        match self.config.mode {
            TrialLedgerMode::Off => return Ok(false),
            TrialLedgerMode::Readonly => {
                return Err(LabError::Internal(
                    "trial ledger is in readonly mode; cannot record test unseal".into(),
                ));
            }
            TrialLedgerMode::Record => {}
        }

        let _guard = self
            .io_lock
            .lock()
            .map_err(|_| LabError::Internal("trial ledger lock poisoned".into()))?;
        let _file_lock =
            self.acquire_ledger_lock(&self.config.asset_class, TEST_UNSEAL_LEDGER_FILE)?;
        let path = self.ledger_path(&self.config.asset_class, TEST_UNSEAL_LEDGER_FILE)?;
        let mut file_data =
            read_json_if_exists::<TestUnsealLedgerFile>(&path)?.unwrap_or_else(|| {
                TestUnsealLedgerFile {
                    schema_version: LEDGER_SCHEMA_VERSION,
                    asset_class: self.config.asset_class.clone(),
                    records: Vec::new(),
                }
            });

        file_data.records.push(record);
        write_json_atomic(&path, &file_data)?;
        Ok(true)
    }

    /// Query the append-only `Test` unseal counter for `asset_class`.
    ///
    /// Returns audit metadata only — never contains Test returns or scores.
    pub fn query_test_unseals(&self, asset_class: &str) -> Result<TestUnsealSummary, LabError> {
        if self.config.mode == TrialLedgerMode::Off {
            return Ok(TestUnsealSummary {
                n_test_unseals: 0,
                entries: Vec::new(),
            });
        }

        let _guard = self
            .io_lock
            .lock()
            .map_err(|_| LabError::Internal("trial ledger lock poisoned".into()))?;
        let path = self.ledger_path(asset_class, TEST_UNSEAL_LEDGER_FILE)?;
        let Some(file_data) = read_json_if_exists::<TestUnsealLedgerFile>(&path)? else {
            return Ok(TestUnsealSummary {
                n_test_unseals: 0,
                entries: Vec::new(),
            });
        };

        let n_test_unseals = file_data.records.len();
        Ok(TestUnsealSummary {
            n_test_unseals,
            entries: file_data.records,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Barrier};

    #[test]
    fn multi_instance_concurrent_rmw_loses_zero_factor_strategy_or_unseal_updates() {
        let dir = tempfile::tempdir().unwrap();
        let store_dir = dir.path().join("trial_store");
        let n_threads = 8usize;
        let per_thread_factors = 6usize;
        let per_thread_strategies = 4usize;
        let per_thread_unseals = 3usize;
        let barrier = Arc::new(Barrier::new(n_threads));

        let mut handles = Vec::with_capacity(n_threads);
        for tid in 0..n_threads {
            let store_dir = store_dir.clone();
            let barrier = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                // Each thread constructs its own distinct `TrialLedger` handle targeting
                // the same `store_dir`, exercising cross-instance `ExclusiveFileLock` RMW.
                let ledger = TrialLedger::new(TrialLedgerConfig {
                    store_dir,
                    mode: TrialLedgerMode::Record,
                    asset_class: "cn_ashare".to_string(),
                    is_val_max_date: Some("2024-12-31".to_string()),
                })
                .unwrap();
                barrier.wait();

                let mut factor_appends = 0usize;
                for idx in 0..per_thread_factors {
                    let rec = FactorTrialRecord {
                        dataset_fingerprint: "ds_fp_v1".to_string(),
                        eval_window: ("2024-01-02".to_string(), "2024-06-28".to_string()),
                        label_spec: "fwd_ret_1d".to_string(),
                        canonical_expr_ast_hash: format!("ast_t{tid}_i{idx}"),
                        factor_name: format!("fac_t{tid}_i{idx}"),
                        mean_ic: 0.03 + 0.001 * (idx as f64),
                        hac_t: 2.5,
                        p_value: 0.01 * ((idx + 1) as f64),
                        recorded_at: "2024-07-01T00:00:00Z".to_string(),
                    };
                    if ledger.record_factor_trial(rec.clone()).unwrap() {
                        factor_appends += 1;
                    }
                    // Duplicate retry must be deduplicated cleanly.
                    assert!(!ledger.record_factor_trial(rec).unwrap());
                }

                let mut strat_appends = 0usize;
                for idx in 0..per_thread_strategies {
                    let s = StrategyTrialRecord {
                        dataset_fingerprint: "ds_fp_v1".to_string(),
                        eval_window: ("2024-07-01".to_string(), "2024-12-31".to_string()),
                        pipeline_fingerprint: format!("pipe_t{tid}_i{idx}"),
                        exec_fingerprint: "exec_v1".to_string(),
                        strategy_name: format!("strat_t{tid}_i{idx}"),
                        sharpe_ann: 1.2 + 0.05 * (tid as f64) + 0.01 * (idx as f64),
                        skewness: 0.0,
                        excess_kurtosis: 0.0,
                        n_obs: 60,
                        daily_dates: vec![
                            "2024-07-01".to_string(),
                            "2024-07-02".to_string(),
                            "2024-07-03".to_string(),
                            "2024-07-04".to_string(),
                        ],
                        daily_returns: vec![
                            0.01 * ((tid + 1) as f64),
                            -0.005 * ((idx + 1) as f64),
                            0.008,
                            0.002 * ((tid + idx + 1) as f64),
                        ],
                        recorded_at: "2025-01-02T00:00:00Z".to_string(),
                    };
                    if ledger.record_strategy_trial(s).unwrap() {
                        strat_appends += 1;
                    }
                }

                let mut unseal_appends = 0usize;
                for idx in 0..per_thread_unseals {
                    let u = TestUnsealRecord {
                        strategy_fingerprint: format!("strat_t{tid}_i{idx}"),
                        eval_window: ("2025-01-02".to_string(), "2025-06-30".to_string()),
                        pre_registered_gate_meta: "gate_v1".to_string(),
                        recorded_at: "2025-07-01T00:00:00Z".to_string(),
                    };
                    if ledger.record_test_unseal(u).unwrap() {
                        unseal_appends += 1;
                    }
                }
                (factor_appends, strat_appends, unseal_appends)
            }));
        }

        let mut total_factors = 0usize;
        let mut total_strats = 0usize;
        let mut total_unseals = 0usize;
        for h in handles {
            let (f, s, u) = h.join().unwrap();
            total_factors += f;
            total_strats += s;
            total_unseals += u;
        }
        assert_eq!(total_factors, n_threads * per_thread_factors);
        assert_eq!(total_strats, n_threads * per_thread_strategies);
        assert_eq!(total_unseals, n_threads * per_thread_unseals);

        let reader = TrialLedger::new(TrialLedgerConfig {
            store_dir,
            mode: TrialLedgerMode::Readonly,
            asset_class: "cn_ashare".to_string(),
            is_val_max_date: Some("2024-12-31".to_string()),
        })
        .unwrap();

        let factor_summary = reader
            .query_factor_ledger(&TrialScopeKey {
                asset_class: "cn_ashare".to_string(),
                split_role: TrialSplitRole::Train,
                window_start: String::new(),
                window_end: String::new(),
            })
            .unwrap();
        assert_eq!(factor_summary.m_cum, n_threads * per_thread_factors);
        assert_eq!(factor_summary.entries.len(), n_threads * per_thread_factors);

        let strategy_summary = reader
            .query_strategy_ledger(&TrialScopeKey {
                asset_class: "cn_ashare".to_string(),
                split_role: TrialSplitRole::Val,
                window_start: String::new(),
                window_end: String::new(),
            })
            .unwrap();
        assert_eq!(
            strategy_summary.n_strategies,
            n_threads * per_thread_strategies
        );

        let unseal_summary = reader.query_test_unseals("cn_ashare").unwrap();
        assert_eq!(
            unseal_summary.n_test_unseals,
            n_threads * per_thread_unseals
        );
    }

    #[test]
    fn contended_cross_process_lock_fails_closed_on_timeout() {
        let dir = tempfile::tempdir().unwrap();
        let lock_path = dir.path().join("cn_ashare").join("factor_ledger.json.lock");
        fs::create_dir_all(lock_path.parent().unwrap()).unwrap();
        let held = ExclusiveFileLock::try_acquire(&lock_path).unwrap();

        let err = acquire_file_lock_with_timeout(&lock_path, Duration::from_millis(40))
            .err()
            .expect("contended lock must fail closed");
        assert!(
            format!("{err:?}").contains("timed out"),
            "expected lock timeout error, got: {err:?}"
        );

        drop(held);
        let reacquired = acquire_file_lock_with_timeout(&lock_path, Duration::from_millis(200));
        assert!(reacquired.is_ok(), "lock must succeed once released");
    }
}
