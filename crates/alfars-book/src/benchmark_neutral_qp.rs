//! Closed long-only benchmark-neutral Clarabel profile (CR-083).

use std::collections::{BTreeMap, BTreeSet};

use clarabel::algebra::CscMatrix;
use clarabel::solver::{
    DefaultSettingsBuilder, DefaultSolver, IPSolver, NonnegativeConeT, SolverStatus, ZeroConeT,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use alfars_core::contracts::data_views::{BenchmarkWeightView, IndustryMembershipView};
use alfars_core::contracts::expr_ids::FactorReleaseId;
use alfars_core::contracts::signal::{SignalArtifactRef, SignalValues};
use alfars_core::temporal::Timestamp;
use alfars_risk::{CovarianceView, ExposurePreprocessDeclaration, StyleExposureView};

use super::{FeasibilityError, Optimizer};

const REQUEST_DOMAIN: &[u8] = b"alfars.opt-request\0";
const PROBLEM_DOMAIN: &[u8] = b"alfars.opt-problem\0";
const WEIGHTS_DOMAIN: &[u8] = b"alfars.opt-weights\0";

fn push_str(hash: &mut Sha256, value: &str) {
    hash.update((value.len() as u64).to_be_bytes());
    hash.update(value.as_bytes());
}

fn finish(hash: Sha256) -> String {
    use std::fmt::Write as _;
    hash.finalize()
        .iter()
        .fold(String::with_capacity(64), |mut output, byte| {
            write!(&mut output, "{byte:02x}").expect("write to String");
            output
        })
}

fn is_hash(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn producer_code_hash() -> String {
    let mut hash = Sha256::new();
    hash.update(b"alfars.opt-clarabel-producer\0");
    hash.update(env!("CARGO_PKG_VERSION").as_bytes());
    hash.update(alfars_core::build_info::git_hash().as_bytes());
    hash.update(b"clarabel-0.11.1-qdldl");
    finish(hash)
}

pub use alfars_core::contracts::opt_ids::{OptIdError, OptRunId, WeightArtifactId};

pub fn derive_weight_artifact_id(
    problem_fingerprint: &str,
    asset_keys: &[u64],
    weights: &[f64],
) -> Result<WeightArtifactId, FeasibilityError> {
    if !is_hash(problem_fingerprint)
        || asset_keys.is_empty()
        || asset_keys.len() != weights.len()
        || !asset_keys.windows(2).all(|pair| pair[0] < pair[1])
        || weights.iter().any(|value| !value.is_finite())
    {
        return Err(FeasibilityError::Declaration {
            reason: "weight artifact preimage is incomplete or invalid".into(),
        });
    }
    let mut hash = Sha256::new();
    hash.update(WEIGHTS_DOMAIN);
    push_str(&mut hash, problem_fingerprint);
    for (asset, weight) in asset_keys.iter().zip(weights) {
        hash.update(asset.to_be_bytes());
        hash.update(weight.to_bits().to_be_bytes());
    }
    Ok(WeightArtifactId::from_verified_hash(finish(hash)))
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChinaStyleExposureDimension {
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub name: String,
    pub release_id: FactorReleaseId,
    pub preprocess: ExposurePreprocessDeclaration,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChinaStyleExposureSet {
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    pub dimensions: Vec<ChinaStyleExposureDimension>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClarabelSolverDeclaration {
    pub tolerance: f64,
    pub max_iterations: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NeutralObjectiveDeclaration {
    pub risk_aversion: f64,
    pub turnover_l2: f64,
    pub regularization_l2: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NeutralConstraintDeclaration {
    pub max_position: Option<f64>,
    pub industry_neutral: bool,
    pub style_neutral: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OptRunRequest {
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub strat_fingerprint: String,
    pub rebalance_at: Timestamp,
    pub previous_run: Option<OptRunId>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub universe_name: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub return_dataset_name: String,
    pub style_set: ChinaStyleExposureSet,
    pub covariance: alfars_risk::LedoitWolfDeclaration,
    pub objective: NeutralObjectiveDeclaration,
    pub solver: ClarabelSolverDeclaration,
    pub constraints: NeutralConstraintDeclaration,
    pub max_task_allocation_bytes: usize,
}

impl OptRunRequest {
    pub fn validate(&self) -> Result<(), FeasibilityError> {
        if !is_hash(&self.strat_fingerprint)
            || self.universe_name.trim().is_empty()
            || self.return_dataset_name.trim().is_empty()
            || self.max_task_allocation_bytes == 0
        {
            return Err(FeasibilityError::Declaration {
                reason: "Opt request requires owner hash, registry names and positive task cap"
                    .into(),
            });
        }
        if self.constraints.style_neutral && self.style_set.dimensions.is_empty() {
            return Err(FeasibilityError::Declaration {
                reason: "style_neutral=True requires a nonempty ordered style set".into(),
            });
        }
        let mut names = BTreeSet::new();
        let mut releases = BTreeSet::new();
        for dimension in &self.style_set.dimensions {
            if dimension.name.trim().is_empty()
                || !names.insert(dimension.name.as_str())
                || !releases.insert(dimension.release_id.as_str())
            {
                return Err(FeasibilityError::Declaration {
                    reason: "style names/releases must be nonempty and duplicate-free".into(),
                });
            }
            if dimension
                .preprocess
                .winsorize_quantile
                .is_some_and(|value| !value.is_finite() || value <= 0.0 || value >= 0.5)
            {
                return Err(FeasibilityError::Declaration {
                    reason: "style winsorize quantile must lie in (0,0.5)".into(),
                });
            }
        }
        let objective = &self.objective;
        if !objective.risk_aversion.is_finite()
            || objective.risk_aversion <= 0.0
            || !objective.turnover_l2.is_finite()
            || objective.turnover_l2 < 0.0
            || !objective.regularization_l2.is_finite()
            || objective.regularization_l2 < 0.0
        {
            return Err(FeasibilityError::Declaration {
                reason: "neutral objective coefficients are outside the closed nonnegative profile"
                    .into(),
            });
        }
        if !self.solver.tolerance.is_finite()
            || self.solver.tolerance <= 0.0
            || self.solver.tolerance > 1e-4
            || self.solver.max_iterations == 0
            || self.solver.max_iterations > 1_000_000
        {
            return Err(FeasibilityError::Declaration {
                reason: "Clarabel tolerance/iteration declaration is outside the closed range"
                    .into(),
            });
        }
        if self
            .constraints
            .max_position
            .is_some_and(|value| !value.is_finite() || value <= 0.0 || value > 1.0)
        {
            return Err(FeasibilityError::Declaration {
                reason: "max_position must lie in (0,1]".into(),
            });
        }
        if self.covariance.minimum_observations < 2
            || self.covariance.lookback_sessions < self.covariance.minimum_observations
        {
            return Err(FeasibilityError::Declaration {
                reason: "invalid Ledoit-Wolf observation declaration".into(),
            });
        }
        Ok(())
    }

    pub fn deterministic_fingerprint(&self) -> Result<String, FeasibilityError> {
        self.validate()?;
        let payload = serde_json::to_vec(self).map_err(|error| FeasibilityError::Declaration {
            reason: format!("Opt request encoding failed: {error}"),
        })?;
        let mut hash = Sha256::new();
        hash.update(REQUEST_DOMAIN);
        hash.update((payload.len() as u64).to_be_bytes());
        hash.update(payload);
        Ok(finish(hash))
    }
}

/// Exact Strat owner projection used to construct the QP.
#[derive(Debug, Clone, PartialEq)]
pub struct NeutralOptInput {
    request: OptRunRequest,
    request_fingerprint: String,
    strat_fingerprint: String,
    signal_fingerprint: String,
    asset_keys: Vec<u64>,
    expected_returns: Vec<f64>,
}

impl NeutralOptInput {
    pub fn from_signal_ref(
        request: &OptRunRequest,
        artifact: SignalArtifactRef<'_>,
        signal: &SignalValues,
    ) -> Result<Self, FeasibilityError> {
        request.validate()?;
        if !is_hash(artifact.deterministic_fingerprint) {
            return Err(FeasibilityError::Declaration {
                reason: "Strat owner fingerprint is invalid".into(),
            });
        }
        if request.strat_fingerprint != artifact.deterministic_fingerprint
            || signal != artifact.signal
        {
            return Err(FeasibilityError::Declaration {
                reason: "Opt request/SignalValues do not exact-join the Strat owner".into(),
            });
        }
        if signal.rows.is_empty() || signal.instruments.is_empty() {
            return Err(FeasibilityError::Declaration {
                reason: "Strat signal has no rebalance row or assets".into(),
            });
        }
        let rebalance_date = alfars_core::temporal::shanghai_trading_date(request.rebalance_at)
            .map_err(|error| FeasibilityError::Declaration {
                reason: format!("Opt rebalance date is invalid: {error}"),
            })?;
        let mut matching_rows = signal
            .rows
            .iter()
            .enumerate()
            .filter_map(|(index, date)| (*date == rebalance_date).then_some(index));
        let row = matching_rows
            .next()
            .ok_or_else(|| FeasibilityError::Declaration {
                reason: "Strat signal has no row on the exact Opt rebalance date".into(),
            })?;
        if matching_rows.next().is_some() {
            return Err(FeasibilityError::Declaration {
                reason: "Strat signal repeats the exact Opt rebalance date".into(),
            });
        }
        let n = signal.instruments.len();
        let start = row
            .checked_mul(n)
            .ok_or_else(|| FeasibilityError::ResourceLimit {
                requested: usize::MAX,
                limit: request.max_task_allocation_bytes,
                stage: "neutral Opt signal projection".into(),
            })?;
        let expected_returns = signal.values[start..start + n].to_vec();
        if expected_returns.iter().any(|value| !value.is_finite())
            || signal.missing[start..start + n].iter().any(Option::is_some)
        {
            return Err(FeasibilityError::Declaration {
                reason: "active Opt signal row contains a missing/nonfinite value".into(),
            });
        }
        let mut signal_hash = Sha256::new();
        signal_hash.update(b"alfars.opt-signal-owner\0");
        for instrument in &signal.instruments {
            signal_hash.update(instrument.as_u64().to_be_bytes());
        }
        for value in &expected_returns {
            signal_hash.update(value.to_bits().to_be_bytes());
        }
        Ok(Self {
            request: request.clone(),
            request_fingerprint: request.deterministic_fingerprint()?,
            strat_fingerprint: artifact.deterministic_fingerprint.to_string(),
            signal_fingerprint: finish(signal_hash),
            asset_keys: signal
                .instruments
                .iter()
                .map(|value| value.as_u64())
                .collect(),
            expected_returns,
        })
    }

    #[cfg(test)]
    pub fn from_owner_projection(
        request: OptRunRequest,
        asset_keys: Vec<u64>,
        expected_returns: Vec<f64>,
        signal_fingerprint: String,
    ) -> Result<Self, FeasibilityError> {
        request.validate()?;
        if asset_keys.is_empty()
            || asset_keys.len() != expected_returns.len()
            || !asset_keys.windows(2).all(|pair| pair[0] < pair[1])
            || expected_returns.iter().any(|value| !value.is_finite())
            || !is_hash(&signal_fingerprint)
        {
            return Err(FeasibilityError::Declaration {
                reason: "invalid owner-resolved neutral signal projection".into(),
            });
        }
        Ok(Self {
            request_fingerprint: request.deterministic_fingerprint()?,
            strat_fingerprint: request.strat_fingerprint.clone(),
            request,
            signal_fingerprint,
            asset_keys,
            expected_returns,
        })
    }

    pub fn asset_keys(&self) -> &[u64] {
        &self.asset_keys
    }

    pub fn expected_returns(&self) -> &[f64] {
        &self.expected_returns
    }

    pub fn request_fingerprint(&self) -> &str {
        &self.request_fingerprint
    }
}

pub struct NeutralityInputs<'a> {
    pub industries: &'a dyn IndustryMembershipView,
    pub benchmark: &'a dyn BenchmarkWeightView,
    pub styles: &'a StyleExposureView,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OptResourcePlan {
    assets: usize,
    sessions: usize,
    groups: usize,
    styles: usize,
    rows: usize,
    p_nonzeros: usize,
    a_nonzeros: usize,
    input_bytes: usize,
    risk_workspace_bytes: usize,
    matrix_bytes: usize,
    output_artifact_bytes: usize,
    logical_bytes: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OptResourceUsage {
    pub sessions: usize,
    pub source_owner_bytes: usize,
}

struct JsonByteCounter(usize);

impl std::io::Write for JsonByteCounter {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0 = self
            .0
            .checked_add(bytes.len())
            .ok_or_else(|| std::io::Error::other("JSON logical size overflow"))?;
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn exact_json_bytes(value: &impl Serialize) -> Result<usize, FeasibilityError> {
    let mut counter = JsonByteCounter(0);
    serde_json::to_writer(&mut counter, value).map_err(|_| FeasibilityError::ResourceLimit {
        requested: usize::MAX,
        limit: usize::MAX,
        stage: "Opt owner JSON logical size".into(),
    })?;
    Ok(counter.0)
}

/// Canonical immutable Clarabel problem bytes.  The solver receives matrices
/// reconstructed from these exact arrays; restart compares the complete
/// owner rather than trusting only a digest embedded in solve evidence.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OptProblemArtifact {
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    request_fingerprint: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    problem_fingerprint: String,
    p_rows: usize,
    p_columns: usize,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    p_colptr: Vec<usize>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    p_rowval: Vec<usize>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    p_nzval: Vec<f64>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    q: Vec<f64>,
    a_rows: usize,
    a_columns: usize,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    a_colptr: Vec<usize>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    a_rowval: Vec<usize>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    a_nzval: Vec<f64>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    b: Vec<f64>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec_string")]
    cones: Vec<String>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    settings: String,
}

impl OptProblemArtifact {
    pub fn problem_fingerprint(&self) -> &str {
        &self.problem_fingerprint
    }

    pub fn request_fingerprint(&self) -> &str {
        &self.request_fingerprint
    }
}

impl OptResourcePlan {
    pub fn assets(&self) -> usize {
        self.assets
    }
    pub fn groups(&self) -> usize {
        self.groups
    }
    pub fn sessions(&self) -> usize {
        self.sessions
    }
    pub fn styles(&self) -> usize {
        self.styles
    }
    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn p_nonzeros(&self) -> usize {
        self.p_nonzeros
    }
    pub fn a_nonzeros(&self) -> usize {
        self.a_nonzeros
    }
    pub fn input_bytes(&self) -> usize {
        self.input_bytes
    }
    pub fn matrix_bytes(&self) -> usize {
        self.matrix_bytes
    }
    pub fn risk_workspace_bytes(&self) -> usize {
        self.risk_workspace_bytes
    }
    pub fn output_artifact_bytes(&self) -> usize {
        self.output_artifact_bytes
    }
    pub fn logical_bytes(&self) -> usize {
        self.logical_bytes
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OptSolveEvidence {
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    request_fingerprint: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    problem_fingerprint: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    status: String,
    iterations: usize,
    objective_value: f64,
    weight_sum_residual: f64,
    max_industry_residual: f64,
    max_style_residual: f64,
    max_bound_residual: f64,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    covariance_fingerprint: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    membership_fingerprint: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    benchmark_fingerprint: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    style_fingerprint: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    strat_fingerprint: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    signal_fingerprint: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    solver_producer_code_hash: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    weight_content_id: String,
    resource_plan: OptResourcePlan,
}

impl OptSolveEvidence {
    pub fn request_fingerprint(&self) -> &str {
        &self.request_fingerprint
    }
    pub fn problem_fingerprint(&self) -> &str {
        &self.problem_fingerprint
    }
    pub fn status(&self) -> &str {
        &self.status
    }
    pub fn iterations(&self) -> usize {
        self.iterations
    }
    pub fn objective_value(&self) -> f64 {
        self.objective_value
    }
    pub fn weight_sum_residual(&self) -> f64 {
        self.weight_sum_residual
    }
    pub fn max_industry_residual(&self) -> f64 {
        self.max_industry_residual
    }
    pub fn max_style_residual(&self) -> f64 {
        self.max_style_residual
    }
    pub fn max_bound_residual(&self) -> f64 {
        self.max_bound_residual
    }
    pub fn covariance_fingerprint(&self) -> &str {
        &self.covariance_fingerprint
    }
    pub fn membership_fingerprint(&self) -> &str {
        &self.membership_fingerprint
    }
    pub fn benchmark_fingerprint(&self) -> &str {
        &self.benchmark_fingerprint
    }
    pub fn style_fingerprint(&self) -> &str {
        &self.style_fingerprint
    }
    pub fn strat_fingerprint(&self) -> &str {
        &self.strat_fingerprint
    }
    pub fn signal_fingerprint(&self) -> &str {
        &self.signal_fingerprint
    }
    pub fn solver_producer_code_hash(&self) -> &str {
        &self.solver_producer_code_hash
    }
    pub fn weight_content_id(&self) -> &str {
        &self.weight_content_id
    }
    pub fn resource_plan(&self) -> &OptResourcePlan {
        &self.resource_plan
    }

    pub fn deterministic_fingerprint(&self) -> String {
        let mut hash = Sha256::new();
        hash.update(b"alfars.opt-solve-evidence\0");
        for value in [
            self.request_fingerprint.as_str(),
            self.problem_fingerprint.as_str(),
            self.status.as_str(),
            self.covariance_fingerprint.as_str(),
            self.membership_fingerprint.as_str(),
            self.benchmark_fingerprint.as_str(),
            self.style_fingerprint.as_str(),
            self.strat_fingerprint.as_str(),
            self.signal_fingerprint.as_str(),
            self.solver_producer_code_hash.as_str(),
            self.weight_content_id.as_str(),
        ] {
            push_str(&mut hash, value);
        }
        hash.update((self.iterations as u64).to_be_bytes());
        for value in [
            self.objective_value,
            self.weight_sum_residual,
            self.max_industry_residual,
            self.max_style_residual,
            self.max_bound_residual,
        ] {
            hash.update(value.to_bits().to_be_bytes());
        }
        for value in [
            self.resource_plan.assets,
            self.resource_plan.sessions,
            self.resource_plan.groups,
            self.resource_plan.styles,
            self.resource_plan.rows,
            self.resource_plan.p_nonzeros,
            self.resource_plan.a_nonzeros,
            self.resource_plan.input_bytes,
            self.resource_plan.risk_workspace_bytes,
            self.resource_plan.matrix_bytes,
            self.resource_plan.output_artifact_bytes,
            self.resource_plan.logical_bytes,
        ] {
            hash.update((value as u64).to_be_bytes());
        }
        finish(hash)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct OptSolveOutput {
    asset_keys: Vec<u64>,
    weights: Vec<f64>,
    problem: OptProblemArtifact,
    evidence: OptSolveEvidence,
}

impl OptSolveOutput {
    pub fn asset_keys(&self) -> &[u64] {
        &self.asset_keys
    }
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }
    pub fn evidence(&self) -> &OptSolveEvidence {
        &self.evidence
    }

    pub fn problem(&self) -> &OptProblemArtifact {
        &self.problem
    }
}

fn checked_add(a: usize, b: usize, limit: usize, stage: &str) -> Result<usize, FeasibilityError> {
    a.checked_add(b)
        .ok_or_else(|| FeasibilityError::ResourceLimit {
            requested: usize::MAX,
            limit,
            stage: stage.into(),
        })
}

fn checked_mul(a: usize, b: usize, limit: usize, stage: &str) -> Result<usize, FeasibilityError> {
    a.checked_mul(b)
        .ok_or_else(|| FeasibilityError::ResourceLimit {
            requested: usize::MAX,
            limit,
            stage: stage.into(),
        })
}

pub fn preflight_neutral_resource_plan(
    request: &OptRunRequest,
    n: usize,
    groups: usize,
    industry_name_bytes: usize,
    usage: OptResourceUsage,
) -> Result<OptResourcePlan, FeasibilityError> {
    let styles = request.style_set.dimensions.len();
    let sessions = usage.sessions;
    let cap = request.max_task_allocation_bytes;
    let max_iterations = request.solver.max_iterations;
    let eq_groups = if request.constraints.industry_neutral {
        groups
    } else {
        0
    };
    let eq_styles = if request.constraints.style_neutral {
        styles
    } else {
        0
    };
    if n == 0
        || n > 5_000
        || sessions == 0
        || sessions > request.covariance.lookback_sessions
        || sessions < request.covariance.minimum_observations
        || sessions > 20_000
        || (request.constraints.industry_neutral && groups == 0)
        || groups > 512
        || (request.constraints.style_neutral && styles == 0)
        || styles > 128
        || max_iterations > 1_000_000
    {
        return Err(FeasibilityError::ResourceLimit {
            requested: n.max(sessions).max(groups).max(styles).max(max_iterations),
            limit: 20_000,
            stage: "neutral Opt closed dimensions".into(),
        });
    }
    let rows = checked_add(
        checked_add(
            checked_add(1, eq_groups, cap, "Opt rows")?,
            eq_styles,
            cap,
            "Opt rows",
        )?,
        checked_mul(2, n, cap, "Opt rows")?,
        cap,
        "Opt rows",
    )?;
    let p_nonzeros = checked_mul(n, n + 1, cap, "Opt P nonzeros")? / 2;
    let base_per_asset = 3 + usize::from(request.constraints.industry_neutral);
    let a_nonzeros = checked_add(
        checked_mul(base_per_asset, n, cap, "Opt A nonzeros")?,
        checked_mul(n, eq_styles, cap, "Opt A nonzeros")?,
        cap,
        "Opt A nonzeros",
    )?;
    if rows > 20_000 || p_nonzeros > 20_000_000 || a_nonzeros > 5_000_000 {
        return Err(FeasibilityError::ResourceLimit {
            requested: rows.max(p_nonzeros).max(a_nonzeros),
            limit: 20_000_000,
            stage: "neutral Opt closed rows/nonzeros".into(),
        });
    }
    let usize_bytes = std::mem::size_of::<usize>();
    let f64_bytes = std::mem::size_of::<f64>();
    let axis_bytes = checked_mul(n, std::mem::size_of::<u64>(), cap, "Opt input axis")?;
    let return_cells = checked_mul(sessions, n, cap, "Opt return input cells")?;
    let covariance_cells = checked_mul(n, n, cap, "Opt covariance cells")?;
    let style_cells = checked_mul(n, styles, cap, "Opt style cells")?;
    let style_name_bytes =
        request
            .style_set
            .dimensions
            .iter()
            .try_fold(0usize, |total, dimension| {
                let with_name =
                    checked_add(total, dimension.name.len(), cap, "Opt style-name bytes")?;
                checked_add(with_name, 64, cap, "Opt style-name identity bytes")
            })?;
    let request_owner = exact_json_bytes(request)?;
    let covariance_workspace_cells = checked_add(
        checked_mul(sessions, n, cap, "Opt centered-return cells")?,
        checked_add(
            checked_mul(3, covariance_cells, cap, "Opt covariance matrix workspace")?,
            checked_mul(2, n, cap, "Opt covariance vector workspace")?,
            cap,
            "Opt covariance workspace cells",
        )?,
        cap,
        "Opt covariance workspace cells",
    )?;
    let risk_workspace_bytes = [
        checked_mul(
            covariance_workspace_cells,
            f64_bytes,
            cap,
            "Opt covariance workspace bytes",
        )?,
        checked_mul(style_cells, f64_bytes, cap, "Opt style output bytes")?,
        checked_mul(
            n,
            usize_bytes + f64_bytes,
            cap,
            "Opt one-style sort workspace",
        )?,
    ]
    .into_iter()
    .try_fold(0usize, |total, bytes| {
        checked_add(total, bytes, cap, "Opt Risk workspace")
    })?;
    let mut input_bytes = 0usize;
    for bytes in [
        axis_bytes,
        checked_mul(return_cells, f64_bytes, cap, "Opt return input bytes")?,
        checked_mul(
            sessions,
            std::mem::size_of::<u64>(),
            cap,
            "Opt return dates",
        )?,
        checked_mul(
            covariance_cells,
            f64_bytes,
            cap,
            "Opt covariance input bytes",
        )?,
        checked_mul(style_cells, f64_bytes, cap, "Opt style input bytes")?,
        style_cells,
        checked_mul(styles, 64, cap, "Opt style source fingerprints")?,
        checked_mul(n, f64_bytes * 4, cap, "Opt signal/benchmark input bytes")?,
        industry_name_bytes,
        style_name_bytes,
        request_owner,
        usage.source_owner_bytes,
        risk_workspace_bytes,
    ] {
        input_bytes = checked_add(input_bytes, bytes, cap, "Opt complete input bytes")?;
    }
    let p_csc = checked_add(
        checked_mul(n + 1, usize_bytes, cap, "Opt P colptr bytes")?,
        checked_mul(
            p_nonzeros,
            usize_bytes + f64_bytes,
            cap,
            "Opt P row/value bytes",
        )?,
        cap,
        "Opt P CSC bytes",
    )?;
    let a_csc = checked_add(
        checked_mul(n + 1, usize_bytes, cap, "Opt A colptr bytes")?,
        checked_mul(
            a_nonzeros,
            usize_bytes + f64_bytes,
            cap,
            "Opt A row/value bytes",
        )?,
        cap,
        "Opt A CSC bytes",
    )?;
    let vector_bytes = checked_mul(n + rows, f64_bytes, cap, "Opt q/b bytes")?;
    let one_matrix_set = checked_add(
        checked_add(p_csc, a_csc, cap, "Opt CSC bytes")?,
        vector_bytes,
        cap,
        "Opt complete problem bytes",
    )?;
    // The immutable problem owner and the exact solver input coexist before
    // Clarabel construction. Clarabel's internal workspace is separately
    // bounded by the closed dimensions/nonzeros, as frozen by A-19.
    let matrix_bytes = checked_mul(one_matrix_set, 2, cap, "Opt problem+solver bytes")?;
    let equality_rows = checked_add(
        checked_add(1, eq_groups, cap, "Opt equality rows")?,
        eq_styles,
        cap,
        "Opt equality rows",
    )?;
    let cone_strings = [
        format!("{:?}", ZeroConeT::<f64>(equality_rows)),
        format!("{:?}", NonnegativeConeT::<f64>(2 * n)),
    ];
    let settings_string = format!(
        "{:?}",
        DefaultSettingsBuilder::<f64>::default()
            .max_iter(request.solver.max_iterations as u32)
            .verbose(false)
            .tol_feas(request.solver.tolerance)
            .tol_gap_abs(request.solver.tolerance)
            .tol_gap_rel(request.solver.tolerance)
            .max_threads(1)
            .direct_solve_method("qdldl".to_string())
            .build()
            .map_err(|error| FeasibilityError::Declaration {
                reason: format!("Clarabel settings rejected during resource planning: {error}"),
            })?
    );
    let cone_heap_bytes = cone_strings.iter().try_fold(
        checked_mul(
            cone_strings.len(),
            std::mem::size_of::<String>(),
            cap,
            "Opt cone String carriers",
        )?,
        |total, cone| checked_add(total, cone.len(), cap, "Opt cone payload bytes"),
    )?;
    let problem_owner = [
        std::mem::size_of::<OptProblemArtifact>(),
        one_matrix_set,
        2 * 64,
        cone_heap_bytes,
        settings_string.len(),
    ]
    .into_iter()
    .try_fold(0usize, |total, bytes| {
        checked_add(total, bytes, cap, "Opt complete problem owner")
    })?;
    let weight_owner = [
        std::mem::size_of::<WeightArtifactId>(),
        std::mem::size_of::<String>(),
        2 * std::mem::size_of::<Vec<u8>>(),
        axis_bytes,
        checked_mul(n, f64_bytes, cap, "Opt weights")?,
        2 * 64,
    ]
    .into_iter()
    .try_fold(0usize, |total, bytes| {
        checked_add(total, bytes, cap, "Opt complete weight owner")
    })?;
    let evidence_owner = checked_add(
        std::mem::size_of::<OptSolveEvidence>(),
        10 * 64 + "solved".len(),
        cap,
        "Opt complete evidence owner",
    )?;
    let comparison_owner = checked_add(
        std::mem::size_of::<alfars_core::contracts::diag_ids::OptCmpReport>(),
        3 * 64 + "solved".len(),
        cap,
        "Opt complete comparison owner",
    )?;
    let book_owner = checked_add(
        std::mem::size_of::<super::Book>(),
        checked_add(
            axis_bytes,
            3 * 64
                + std::mem::size_of::<alfars_core::temporal::TradingDate>()
                + std::mem::size_of::<super::NumericalQualityMarkers>(),
            cap,
            "Opt Book backing carriers",
        )?,
        cap,
        "Opt complete Book owner",
    )?;
    let base_roles = [
        "preparation",
        "strat",
        "universe",
        "membership",
        "benchmark",
        "returns",
        "covariance",
        "styles",
        "problem",
        "weights",
        "solve-evidence",
        "comparison",
        "book",
    ];
    let edge_inline_bytes = 2 * std::mem::size_of::<String>();
    let mut dependency_edges = base_roles.into_iter().try_fold(0usize, |total, role| {
        checked_add(
            total,
            edge_inline_bytes + role.len() + 64,
            cap,
            "Opt dependency edge owner",
        )
    })?;
    if request.previous_run.is_some() {
        dependency_edges = checked_add(
            dependency_edges,
            edge_inline_bytes + "previous-run".len() + 64,
            cap,
            "Opt dependency edge owner",
        )?;
    }
    for index in 0..styles {
        for prefix in ["style-release-", "style-value-", "style-value-content-"] {
            dependency_edges = checked_add(
                dependency_edges,
                edge_inline_bytes + prefix.len() + index.to_string().len() + 64,
                cap,
                "Opt dependency edge owner",
            )?;
        }
    }
    let style_endpoint_owner = checked_mul(
        styles,
        4 * (std::mem::size_of::<String>() + 64),
        cap,
        "Opt ordered style endpoint owner",
    )?;
    let embedded_run_owners = [
        request_owner,
        style_endpoint_owner,
        weight_owner,
        evidence_owner,
        comparison_owner,
        book_owner,
        dependency_edges,
    ]
    .into_iter()
    .try_fold(0usize, |total, bytes| {
        checked_add(total, bytes, cap, "Opt embedded run owners")
    })?;
    // OptRun duplicates fourteen stable owner identifiers at top level (run,
    // preparation, request/source/problem/evidence/book identities and the
    // WeightArtifactId).  Count both each owned String carrier and its fixed
    // 64-byte payload; the embedded owner calculations above count the nested
    // objects, not these independently allocated run fields.
    let run_top_level_identities = checked_mul(
        14,
        std::mem::size_of::<String>() + 64,
        cap,
        "Opt run top-level owner identities",
    )?;
    let run_owner = [
        std::mem::size_of::<OptRunRequest>(),
        4 * std::mem::size_of::<Vec<u8>>(),
        axis_bytes,
        checked_mul(n, f64_bytes, cap, "Opt run weights")?,
        embedded_run_owners,
        run_top_level_identities,
    ]
    .into_iter()
    .try_fold(0usize, |total, bytes| {
        checked_add(total, bytes, cap, "Opt complete run owner bytes")
    })?;
    let output_artifact_bytes = checked_add(
        problem_owner,
        checked_add(
            weight_owner,
            checked_add(
                evidence_owner,
                checked_add(
                    comparison_owner,
                    checked_add(book_owner, run_owner, cap, "Opt Book/run owners")?,
                    cap,
                    "Opt comparison/final owners",
                )?,
                cap,
                "Opt evidence/final owners",
            )?,
            cap,
            "Opt output owner bytes",
        )?,
        cap,
        "Opt artifact bytes",
    )?;
    if output_artifact_bytes > 512 * 1024 * 1024 {
        return Err(FeasibilityError::ResourceLimit {
            requested: output_artifact_bytes,
            limit: 512 * 1024 * 1024,
            stage: "neutral Opt closed artifact bytes".into(),
        });
    }
    let logical_bytes = checked_add(
        input_bytes,
        checked_add(
            matrix_bytes,
            output_artifact_bytes,
            cap,
            "Opt matrix/output bytes",
        )?,
        cap,
        "Opt total logical bytes",
    )?;
    if logical_bytes > cap {
        return Err(FeasibilityError::ResourceLimit {
            requested: logical_bytes,
            limit: cap,
            stage: "neutral Opt construction".into(),
        });
    }
    Ok(OptResourcePlan {
        assets: n,
        sessions,
        groups,
        styles,
        rows,
        p_nonzeros,
        a_nonzeros,
        input_bytes,
        risk_workspace_bytes,
        matrix_bytes,
        output_artifact_bytes,
        logical_bytes,
    })
}

impl Optimizer {
    pub fn optimize_neutral(
        &mut self,
        input: &NeutralOptInput,
        previous_weights: Option<&[f64]>,
        covariance: &CovarianceView,
        neutrality: &NeutralityInputs<'_>,
        resource_plan: &OptResourcePlan,
    ) -> Result<OptSolveOutput, FeasibilityError> {
        input.request.validate()?;
        let n = input.asset_keys.len();
        if covariance.asset_keys != input.asset_keys
            || covariance.covariance.dim != n
            || covariance.covariance.data.len() != n.saturating_mul(n)
            || covariance
                .covariance
                .data
                .iter()
                .any(|value| !value.is_finite())
            || neutrality.industries.asset_keys() != input.asset_keys
            || neutrality.benchmark.asset_keys() != input.asset_keys
            || neutrality.styles.asset_keys() != input.asset_keys
            || neutrality
                .benchmark
                .unit_weights()
                .iter()
                .any(|value| !value.is_finite())
            || neutrality
                .styles
                .values()
                .iter()
                .any(|value| !value.is_finite())
        {
            return Err(FeasibilityError::Declaration {
                reason: "signal/covariance/industry/benchmark/style axes differ".into(),
            });
        }
        let group_count = neutrality
            .industries
            .industries()
            .iter()
            .enumerate()
            .filter(|(index, value)| !neutrality.industries.industries()[..*index].contains(value))
            .count();
        let plan = resource_plan.clone();
        if plan.assets != n
            || plan.groups != group_count
            || plan.styles != neutrality.styles.names().len()
            || plan.sessions < input.request.covariance.minimum_observations
            || plan.sessions > input.request.covariance.lookback_sessions
            || plan.logical_bytes > input.request.max_task_allocation_bytes
        {
            return Err(FeasibilityError::ResourceLimit {
                requested: plan.logical_bytes,
                limit: input.request.max_task_allocation_bytes,
                stage: "neutral Opt owner-derived resource plan mismatch".into(),
            });
        }
        if !input
            .request
            .style_set
            .dimensions
            .iter()
            .map(|dimension| dimension.name.as_str())
            .eq(neutrality.styles.names().iter().map(String::as_str))
        {
            return Err(FeasibilityError::Declaration {
                reason: "style view order differs from request declaration".into(),
            });
        }
        let previous = match (previous_weights, input.request.previous_run.as_ref()) {
            (Some(weights), Some(_))
                if weights.len() == n && weights.iter().all(|x| x.is_finite()) =>
            {
                weights
            }
            (None, None) => &[],
            _ => {
                return Err(FeasibilityError::Declaration {
                    reason: "previous-run weight owner is absent, foreign, or has a different axis"
                        .into(),
                });
            }
        };
        let mut group_assets: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
        for (asset, industry) in neutrality.industries.industries().iter().enumerate() {
            group_assets.entry(industry).or_default().push(asset);
        }
        let k = neutrality.styles.names().len();
        debug_assert_eq!(group_assets.len(), plan.groups);
        let gamma = input.request.objective.turnover_l2;
        let rho = input.request.objective.regularization_l2;
        let lambda = input.request.objective.risk_aversion;
        let upper = input.request.constraints.max_position.unwrap_or(1.0);

        let mut p_colptr = Vec::with_capacity(n + 1);
        let mut p_rowval = Vec::with_capacity(plan.p_nonzeros);
        let mut p_nzval = Vec::with_capacity(plan.p_nonzeros);
        p_colptr.push(0);
        for column in 0..n {
            for row in 0..=column {
                p_rowval.push(row);
                let diagonal = if row == column {
                    2.0 * (gamma + rho)
                } else {
                    0.0
                };
                let value = covariance.covariance.at(row, column) + diagonal;
                if !value.is_finite() {
                    return Err(FeasibilityError::Declaration {
                        reason: "constructed Clarabel P contains a nonfinite coefficient".into(),
                    });
                }
                p_nzval.push(value);
            }
            p_colptr.push(p_rowval.len());
        }
        let p = CscMatrix::new(n, n, p_colptr, p_rowval, p_nzval);
        let q: Vec<f64> = input
            .expected_returns
            .iter()
            .enumerate()
            .map(|(asset, expected)| {
                -lambda * expected
                    - if previous.is_empty() {
                        0.0
                    } else {
                        2.0 * gamma * previous[asset]
                    }
            })
            .collect();
        if q.iter().any(|value| !value.is_finite()) {
            return Err(FeasibilityError::Declaration {
                reason: "constructed Clarabel q contains a nonfinite coefficient".into(),
            });
        }
        let enforce_ind = input.request.constraints.industry_neutral;
        let enforce_sty = input.request.constraints.style_neutral;
        let eq_groups = if enforce_ind { group_assets.len() } else { 0 };
        let eq_styles = if enforce_sty { k } else { 0 };
        let equality_rows = 1 + eq_groups + eq_styles;
        let lower_start = equality_rows;
        let upper_start = lower_start + n;
        let group_row: BTreeMap<&str, usize> = group_assets
            .keys()
            .enumerate()
            .map(|(index, group)| (*group, 1 + index))
            .collect();
        let mut a_colptr = Vec::with_capacity(n + 1);
        let mut a_rowval = Vec::with_capacity(plan.a_nonzeros);
        let mut a_nzval = Vec::with_capacity(plan.a_nonzeros);
        a_colptr.push(0);
        for asset in 0..n {
            a_rowval.push(0);
            a_nzval.push(1.0);
            if enforce_ind {
                a_rowval.push(group_row[neutrality.industries.industries()[asset].as_str()]);
                a_nzval.push(1.0);
            }
            if enforce_sty {
                for style in 0..k {
                    a_rowval.push(1 + eq_groups + style);
                    a_nzval.push(neutrality.styles.values()[asset * k + style]);
                }
            }
            a_rowval.push(lower_start + asset);
            a_nzval.push(-1.0);
            a_rowval.push(upper_start + asset);
            a_nzval.push(1.0);
            a_colptr.push(a_rowval.len());
        }
        let a = CscMatrix::new(plan.rows, n, a_colptr, a_rowval, a_nzval);
        let mut b = Vec::with_capacity(plan.rows);
        b.push(1.0);
        if enforce_ind {
            for assets in group_assets.values() {
                b.push(
                    assets
                        .iter()
                        .map(|asset| neutrality.benchmark.unit_weights()[*asset])
                        .sum(),
                );
            }
        }
        if enforce_sty {
            for style in 0..k {
                b.push(
                    (0..n)
                        .map(|asset| {
                            neutrality.benchmark.unit_weights()[asset]
                                * neutrality.styles.values()[asset * k + style]
                        })
                        .sum(),
                );
            }
        }
        b.extend(std::iter::repeat_n(0.0, n));
        b.extend(std::iter::repeat_n(upper, n));
        if b.iter().any(|value| !value.is_finite()) {
            return Err(FeasibilityError::Declaration {
                reason: "constructed Clarabel b contains a nonfinite coefficient".into(),
            });
        }
        let cones = [ZeroConeT(equality_rows), NonnegativeConeT(2 * n)];
        let tolerance = input.request.solver.tolerance;
        let settings = DefaultSettingsBuilder::<f64>::default()
            .max_iter(input.request.solver.max_iterations as u32)
            .verbose(false)
            .tol_feas(tolerance)
            .tol_gap_abs(tolerance)
            .tol_gap_rel(tolerance)
            .max_threads(1)
            .direct_solve_method("qdldl".to_string())
            .build()
            .map_err(|error| FeasibilityError::Declaration {
                reason: format!("Clarabel settings rejected: {error}"),
            })?;

        let mut problem_hash = Sha256::new();
        problem_hash.update(PROBLEM_DOMAIN);
        push_str(&mut problem_hash, &input.request_fingerprint);
        for matrix in [&p, &a] {
            problem_hash.update((matrix.m as u64).to_be_bytes());
            problem_hash.update((matrix.n as u64).to_be_bytes());
            for value in &matrix.colptr {
                problem_hash.update((*value as u64).to_be_bytes());
            }
            for value in &matrix.rowval {
                problem_hash.update((*value as u64).to_be_bytes());
            }
            for value in &matrix.nzval {
                problem_hash.update(value.to_bits().to_be_bytes());
            }
        }
        for value in q.iter().chain(&b) {
            problem_hash.update(value.to_bits().to_be_bytes());
        }
        for cone in &cones {
            push_str(&mut problem_hash, &format!("{cone:?}"));
        }
        push_str(&mut problem_hash, &format!("{settings:?}"));
        let problem_fingerprint = finish(problem_hash);
        let problem = OptProblemArtifact {
            request_fingerprint: input.request_fingerprint.clone(),
            problem_fingerprint: problem_fingerprint.clone(),
            p_rows: p.m,
            p_columns: p.n,
            p_colptr: p.colptr.clone(),
            p_rowval: p.rowval.clone(),
            p_nzval: p.nzval.clone(),
            q: q.clone(),
            a_rows: a.m,
            a_columns: a.n,
            a_colptr: a.colptr.clone(),
            a_rowval: a.rowval.clone(),
            a_nzval: a.nzval.clone(),
            b: b.clone(),
            cones: cones.iter().map(|cone| format!("{cone:?}")).collect(),
            settings: format!("{settings:?}"),
        };
        let mut solver = DefaultSolver::new(&p, &q, &a, &b, &cones, settings).map_err(|error| {
            FeasibilityError::InfeasibleSet {
                reason: format!("Clarabel construction failed: {error}"),
            }
        })?;
        solver.solve();
        if solver.solution.status != SolverStatus::Solved {
            return Err(FeasibilityError::InfeasibleSet {
                reason: format!("Clarabel status is {}", solver.solution.status),
            });
        }
        let weights = solver.solution.x.clone();
        if weights.len() != n || weights.iter().any(|value| !value.is_finite()) {
            return Err(FeasibilityError::InfeasibleSet {
                reason: "Clarabel returned invalid weights".into(),
            });
        }
        let weight_sum_residual = (weights.iter().sum::<f64>() - 1.0).abs();
        let max_bound_residual = weights
            .iter()
            .map(|weight| (-*weight).max(*weight - upper).max(0.0))
            .fold(0.0, f64::max);
        let max_industry_residual = if enforce_ind {
            group_assets
                .values()
                .map(|assets| {
                    assets
                        .iter()
                        .map(|asset| weights[*asset] - neutrality.benchmark.unit_weights()[*asset])
                        .sum::<f64>()
                        .abs()
                })
                .fold(0.0, f64::max)
        } else {
            0.0
        };
        let max_style_residual = if enforce_sty {
            (0..k)
                .map(|style| {
                    (0..n)
                        .map(|asset| {
                            (weights[asset] - neutrality.benchmark.unit_weights()[asset])
                                * neutrality.styles.values()[asset * k + style]
                        })
                        .sum::<f64>()
                        .abs()
                })
                .fold(0.0, f64::max)
        } else {
            0.0
        };
        if [
            weight_sum_residual,
            max_bound_residual,
            max_industry_residual,
            max_style_residual,
        ]
        .into_iter()
        .any(|residual| !residual.is_finite() || residual > tolerance)
        {
            return Err(FeasibilityError::InfeasibleSet {
                reason: "independent neutral-weight residual exceeds solver tolerance".into(),
            });
        }
        let objective_value = {
            let mut risk = 0.0;
            for i in 0..n {
                for j in 0..n {
                    risk += 0.5 * weights[i] * covariance.covariance.at(i, j) * weights[j];
                }
            }
            let expected = -lambda
                * weights
                    .iter()
                    .zip(&input.expected_returns)
                    .map(|(weight, value)| weight * value)
                    .sum::<f64>();
            let turnover = if previous.is_empty() {
                gamma * weights.iter().map(|weight| weight * weight).sum::<f64>()
            } else {
                gamma
                    * weights
                        .iter()
                        .zip(previous)
                        .map(|(weight, old)| (weight - old) * (weight - old))
                        .sum::<f64>()
            };
            let regularization = rho * weights.iter().map(|weight| weight * weight).sum::<f64>();
            risk + expected + turnover + regularization
        };
        if !objective_value.is_finite() {
            return Err(FeasibilityError::Declaration {
                reason: "recomputed neutral objective is nonfinite".into(),
            });
        }
        let weight_content_id =
            derive_weight_artifact_id(&problem_fingerprint, &input.asset_keys, &weights)?
                .as_str()
                .to_string();
        let evidence = OptSolveEvidence {
            request_fingerprint: input.request_fingerprint.clone(),
            problem_fingerprint,
            status: "solved".into(),
            iterations: solver.solution.iterations as usize,
            objective_value,
            weight_sum_residual,
            max_industry_residual,
            max_style_residual,
            max_bound_residual,
            covariance_fingerprint: covariance.version.clone(),
            membership_fingerprint: neutrality.industries.fingerprint().to_string(),
            benchmark_fingerprint: neutrality.benchmark.fingerprint().to_string(),
            style_fingerprint: neutrality.styles.fingerprint().to_string(),
            strat_fingerprint: input.strat_fingerprint.clone(),
            signal_fingerprint: input.signal_fingerprint.clone(),
            solver_producer_code_hash: producer_code_hash(),
            weight_content_id,
            resource_plan: plan,
        };
        Ok(OptSolveOutput {
            asset_keys: input.asset_keys.clone(),
            weights,
            problem,
            evidence,
        })
    }
}

#[cfg(test)]
pub mod tests {
    use std::collections::BTreeMap;
    use std::io::Write as _;
    use std::process::{Command, Stdio};
    use std::sync::Arc;

    use crate::diag::DiagEngine;
    use alfars_core::temporal::{
        FrozenClock, ResearchCtx, ResearchCutoff, TradingDate, VisibilityCtx,
    };
    use alfars_data::universe::{UniverseDefinition, UniverseLake};
    use alfars_data::{Archive, DatasetRegistry, Master, Pool, Store};
    use alfars_risk::{CovarianceMatrix, RiskModelId, RiskService, StyleExposureInput};

    use super::*;

    pub fn real_inputs(
        cap: usize,
    ) -> (
        NeutralOptInput,
        CovarianceView,
        alfars_data::IndustryMembershipSnapshot,
        alfars_data::BenchmarkWeightSnapshot,
        StyleExposureView,
    ) {
        let root = alfars_data::testkit::require_tushare_root("opt_neutrality_real_inputs");
        let lake = UniverseLake::from_root(root);
        let selection = lake
            .resolve_selection(&UniverseDefinition {
                name: "b19-hs300".into(),
                base_alias: "hs300".into(),
                base: "000300.SH".into(),
                excludes: Vec::new(),
                axis_fingerprint: String::new(),
                ingredients: BTreeMap::new(),
            })
            .expect("real universe selection");
        let store = Store::new();
        let archive = Arc::new(Archive::new(&store));
        let registry = DatasetRegistry::new();
        let master = Master::new(&archive, &registry);
        let pool = Pool::new(archive, &master, &registry);
        let at = Timestamp::from_civil_utc(2026, 7, 31, 7, 0, 0, 0).unwrap();
        let universe = lake
            .benchmark_universe(
                &pool,
                &VisibilityCtx::Research(ResearchCtx::new(
                    ResearchCutoff::at(Timestamp::from_civil_utc(2026, 8, 26, 0, 0, 0, 0).unwrap()),
                    0,
                )),
                &selection,
                at,
            )
            .expect("real benchmark universe");
        let benchmark = universe.benchmark().clone();
        let industries = universe.industries().clone();
        let n = benchmark.asset_keys().len();
        let style_source = vec![benchmark.fingerprint().to_string()];
        let style_input = StyleExposureInput::from_owner_values(
            TradingDate::from_days(at.date().days() as u64),
            benchmark.asset_keys().to_vec(),
            vec!["transparent_size_proxy".into()],
            benchmark.raw_percent_weights().to_vec(),
            vec![true; n],
            style_source,
            vec![ExposurePreprocessDeclaration {
                winsorize_quantile: Some(0.01),
                standardize: true,
            }],
        )
        .expect("real style input");
        let styles = RiskService::new()
            .style_exposures(style_input, at)
            .expect("processed real style");
        let mut covariance = ndarray::Array2::zeros((n, n));
        for asset in 0..n {
            // Positive diagonal derived from the real vendor weight.  This
            // anchor checks matrix/solver plumbing; Ledoit-Wolf correctness
            // is anchored independently against sklearn on real returns.
            covariance[[asset, asset]] = benchmark.unit_weights()[asset] + 1e-6;
        }
        let covariance = CovarianceView {
            model: RiskModelId::new(83),
            at,
            covariance: CovarianceMatrix::new(covariance),
            version: "c".repeat(64),
            asset_keys: benchmark.asset_keys().to_vec(),
            declaration: alfars_risk::LedoitWolfDeclaration {
                lookback_sessions: 2,
                minimum_observations: 2,
            },
            input_fingerprint: benchmark.fingerprint().to_string(),
            shrinkage: 0.0,
            producer_code_hash: "d".repeat(64),
        };
        let request = OptRunRequest {
            strat_fingerprint: "a".repeat(64),
            rebalance_at: at,
            previous_run: None,
            universe_name: "b19-hs300".into(),
            return_dataset_name: "stock_1d".into(),
            style_set: ChinaStyleExposureSet {
                dimensions: vec![ChinaStyleExposureDimension {
                    name: "transparent_size_proxy".into(),
                    release_id: FactorReleaseId::parse("b".repeat(64)).unwrap(),
                    preprocess: ExposurePreprocessDeclaration {
                        winsorize_quantile: Some(0.01),
                        standardize: true,
                    },
                }],
            },
            covariance: alfars_risk::LedoitWolfDeclaration {
                lookback_sessions: 60,
                minimum_observations: 20,
            },
            objective: NeutralObjectiveDeclaration {
                risk_aversion: 1.0,
                turnover_l2: 0.0,
                regularization_l2: 1e-6,
            },
            solver: ClarabelSolverDeclaration {
                tolerance: 1e-8,
                max_iterations: 500,
            },
            constraints: NeutralConstraintDeclaration {
                max_position: Some(0.1),
                industry_neutral: true,
                style_neutral: true,
            },
            max_task_allocation_bytes: cap,
        };
        let input = NeutralOptInput::from_owner_projection(
            request,
            benchmark.asset_keys().to_vec(),
            benchmark.unit_weights().to_vec(),
            "e".repeat(64),
        )
        .expect("neutral input");
        (input, covariance, industries, benchmark, styles)
    }

    pub fn direct_resource_plan(
        input: &NeutralOptInput,
        industries: &alfars_data::IndustryMembershipSnapshot,
        styles: &StyleExposureView,
    ) -> Result<OptResourcePlan, FeasibilityError> {
        let groups = industries
            .industries()
            .iter()
            .collect::<std::collections::BTreeSet<_>>()
            .len();
        let industry_name_bytes = industries.industries().iter().map(String::len).sum();
        assert_eq!(
            styles.names().len(),
            input.request.style_set.dimensions.len()
        );
        preflight_neutral_resource_plan(
            &input.request,
            input.asset_keys().len(),
            groups,
            industry_name_bytes,
            OptResourceUsage {
                sessions: input.request.covariance.lookback_sessions,
                source_owner_bytes: 0,
            },
        )
    }

    fn solve_real(cap: usize) -> Result<OptSolveOutput, FeasibilityError> {
        let (input, covariance, industries, benchmark, styles) = real_inputs(cap);
        let plan = direct_resource_plan(&input, &industries, &styles)?;
        Optimizer::new().optimize_neutral(
            &input,
            None,
            &covariance,
            &NeutralityInputs {
                industries: &industries,
                benchmark: &benchmark,
                styles: &styles,
            },
            &plan,
        )
    }

    #[test]
    fn opt_shenwan_l2_neutrality_clarabel_real_data() {
        let output = solve_real(256 * 1024 * 1024).expect("Clarabel real benchmark solve");
        assert!(output.evidence().max_industry_residual() <= 1e-8);
    }

    #[test]
    fn opt_expr_style_neutrality_clarabel_real_data() {
        let output = solve_real(256 * 1024 * 1024).expect("Clarabel real style solve");
        assert!(output.evidence().max_style_residual() <= 1e-8);
    }

    #[test]
    fn opt_clarabel_status_residual_and_book_join() {
        let output = solve_real(256 * 1024 * 1024).expect("verified solve");
        assert_eq!(output.evidence().status(), "solved");
        assert!(output.evidence().weight_sum_residual() <= 1e-8);
        assert!(output.evidence().max_bound_residual() <= 1e-8);
        assert_eq!(output.evidence().weight_content_id().len(), 64);
    }

    #[test]
    fn opt_comparison_real_owner_residuals() {
        let (input, covariance, industries, benchmark, styles) = real_inputs(256 * 1024 * 1024);
        let neutrality = NeutralityInputs {
            industries: &industries,
            benchmark: &benchmark,
            styles: &styles,
        };
        let plan = direct_resource_plan(&input, &industries, &styles).unwrap();
        let output = Optimizer::new()
            .optimize_neutral(&input, None, &covariance, &neutrality, &plan)
            .expect("verified real-owner solve");
        let comparison = DiagEngine::new(
            &FrozenClock::new(input.request.rebalance_at),
            ResearchCutoff::at(input.request.rebalance_at),
        )
        .opt_cmp(
            output.weights(),
            output.evidence(),
            &neutrality,
            input.request.solver.tolerance,
            input.request.constraints.max_position,
        )
        .expect("independent real-owner residual comparison");
        assert_eq!(comparison.status(), "solved");
        assert_eq!(
            comparison.weight_artifact_fingerprint(),
            output.evidence().weight_content_id()
        );
        assert!(comparison.weight_sum_residual() <= input.request.solver.tolerance);
        assert!(comparison.max_industry_residual() <= input.request.solver.tolerance);
        assert!(comparison.max_style_residual() <= input.request.solver.tolerance);
        assert!(comparison.max_bound_residual() <= input.request.solver.tolerance);

        let mut tampered_evidence = output.evidence().clone();
        tampered_evidence.max_bound_residual = 0.75;
        let independently_recomputed = DiagEngine::new(
            &FrozenClock::new(input.request.rebalance_at),
            ResearchCutoff::at(input.request.rebalance_at),
        )
        .opt_cmp(
            output.weights(),
            &tampered_evidence,
            &neutrality,
            input.request.solver.tolerance,
            input.request.constraints.max_position,
        )
        .expect("Diag recomputes rather than copying Opt residual fields");
        assert_ne!(
            independently_recomputed.max_bound_residual(),
            tampered_evidence.max_bound_residual()
        );

        let mut invalid_weights = output.weights().to_vec();
        invalid_weights[0] += 0.01;
        let rejected = DiagEngine::new(
            &FrozenClock::new(input.request.rebalance_at),
            ResearchCutoff::at(input.request.rebalance_at),
        )
        .opt_cmp(
            &invalid_weights,
            output.evidence(),
            &neutrality,
            input.request.solver.tolerance,
            input.request.constraints.max_position,
        );
        assert!(
            rejected.is_err(),
            "Diag must reject independently bad weights"
        );
    }

    #[test]
    fn opt_resource_plan_cap_and_cap_minus_one_real_data() {
        let output = solve_real(256 * 1024 * 1024).expect("derive real resource plan");
        let mut exact = output.evidence().resource_plan().logical_bytes();
        loop {
            let (candidate, _, industries, _, styles) = real_inputs(exact);
            let derived = direct_resource_plan(&candidate, &industries, &styles)
                .expect("derive exact-cap fixed point")
                .logical_bytes();
            if derived == exact {
                break;
            }
            exact = derived;
        }
        let (mut exact_input, covariance, industries, benchmark, styles) = real_inputs(exact);
        exact_input.request.max_task_allocation_bytes = exact;
        let exact_plan = direct_resource_plan(&exact_input, &industries, &styles)
            .expect("exact logical cap derives the same complete plan");
        let exact_output = Optimizer::new()
            .optimize_neutral(
                &exact_input,
                None,
                &covariance,
                &NeutralityInputs {
                    industries: &industries,
                    benchmark: &benchmark,
                    styles: &styles,
                },
                &exact_plan,
            )
            .expect("exact logical cap admits the complete real solve");
        assert_eq!(
            exact_output.evidence().resource_plan().logical_bytes(),
            exact
        );

        let (mut input, _, industries, _, styles) = real_inputs(exact - 1);
        input.request.max_task_allocation_bytes = exact - 1;
        let error = direct_resource_plan(&input, &industries, &styles).unwrap_err();
        assert!(matches!(error, FeasibilityError::ResourceLimit { .. }));
    }

    #[test]
    fn opt_clarabel_problem_matrix_python_parity_real_data() {
        let (base_input, covariance, industries, benchmark, styles) =
            real_inputs(256 * 1024 * 1024);
        let previous = benchmark.unit_weights().to_vec();
        let mut request = base_input.request.clone();
        request.previous_run = Some(OptRunId::parse(&"9".repeat(64)).unwrap());
        request.objective.turnover_l2 = 0.35;
        let input = NeutralOptInput::from_owner_projection(
            request,
            base_input.asset_keys.clone(),
            base_input.expected_returns.clone(),
            base_input.signal_fingerprint.clone(),
        )
        .expect("turnover-aware owner input");
        let plan = direct_resource_plan(&input, &industries, &styles).unwrap();
        let actual = Optimizer::new()
            .optimize_neutral(
                &input,
                Some(&previous),
                &covariance,
                &NeutralityInputs {
                    industries: &industries,
                    benchmark: &benchmark,
                    styles: &styles,
                },
                &plan,
            )
            .expect("Rust Clarabel solve");
        let request = serde_json::json!({
            "expected": input.expected_returns,
            "covariance": covariance.covariance.data,
            "industries": industries.industries(),
            "benchmark": benchmark.unit_weights(),
            "styles": styles.values(),
            "style_count": styles.names().len(),
            "lambda": input.request.objective.risk_aversion,
            "gamma": input.request.objective.turnover_l2,
            "rho": input.request.objective.regularization_l2,
            "previous": previous,
            "upper": input.request.constraints.max_position.unwrap_or(1.0),
            "tolerance": input.request.solver.tolerance,
            "max_iterations": input.request.solver.max_iterations,
        });
        let script = r#"
import json, sys
import numpy as np
import scipy.sparse as sp
import clarabel
p = json.load(sys.stdin)
mu = np.asarray(p["expected"], dtype=np.float64)
n = mu.size
sigma = np.asarray(p["covariance"], dtype=np.float64).reshape((n, n))
benchmark = np.asarray(p["benchmark"], dtype=np.float64)
previous = np.asarray(p["previous"], dtype=np.float64)
styles = np.asarray(p["styles"], dtype=np.float64).reshape((n, p["style_count"]))
groups = sorted(set(p["industries"]))
P = sp.triu(sp.csc_matrix(sigma + 2.0 * (p["gamma"] + p["rho"]) * np.eye(n))).tocsc()
q = -p["lambda"] * mu - 2.0 * p["gamma"] * previous
rows = [np.ones(n)]
b = [1.0]
for group in groups:
    mask = np.asarray([name == group for name in p["industries"]], dtype=np.float64)
    rows.append(mask)
    b.append(float(mask @ benchmark))
for style in range(p["style_count"]):
    rows.append(styles[:, style])
    b.append(float(styles[:, style] @ benchmark))
rows.extend([-np.eye(n)[i] for i in range(n)])
b.extend([0.0] * n)
rows.extend([np.eye(n)[i] for i in range(n)])
b.extend([p["upper"]] * n)
A = sp.csc_matrix(np.vstack(rows))
b = np.asarray(b, dtype=np.float64)
settings = clarabel.DefaultSettings()
settings.verbose = False
settings.max_iter = p["max_iterations"]
settings.tol_feas = p["tolerance"]
settings.tol_gap_abs = p["tolerance"]
settings.tol_gap_rel = p["tolerance"]
settings.direct_solve_method = "qdldl"
cones = [clarabel.ZeroConeT(1 + len(groups) + p["style_count"]), clarabel.NonnegativeConeT(2 * n)]
solution = clarabel.DefaultSolver(P, q, A, b, cones, settings).solve()
weights = np.asarray(solution.x, dtype=np.float64)
objective = (
    0.5 * weights @ sigma @ weights
    - p["lambda"] * weights @ mu
    + p["gamma"] * ((weights - previous) @ (weights - previous))
    + p["rho"] * weights @ weights
)
json.dump({"status": str(solution.status), "weights": weights.tolist(), "objective": float(objective)}, sys.stdout)
"#;
        let mut child =
            Command::new(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(".venv/bin/python"))
                .args(["-c", script])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .expect("pinned Python Clarabel oracle environment");
        child
            .stdin
            .take()
            .expect("oracle stdin")
            .write_all(request.to_string().as_bytes())
            .expect("oracle request write");
        let output = child.wait_with_output().expect("Python Clarabel exit");
        assert!(
            output.status.success(),
            "Python Clarabel failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let expected: serde_json::Value =
            serde_json::from_slice(&output.stdout).expect("Python Clarabel JSON");
        assert_eq!(expected["status"].as_str(), Some("Solved"));
        let expected_weights: Vec<f64> = expected["weights"]
            .as_array()
            .expect("weight array")
            .iter()
            .map(|value| value.as_f64().expect("finite weight"))
            .collect();
        assert_eq!(expected_weights.len(), actual.weights().len());
        for (rust, python) in actual.weights().iter().zip(&expected_weights) {
            assert!((rust - python).abs() <= 1e-8, "{rust} != {python}");
        }
        let expected_objective = expected["objective"].as_f64().expect("objective");
        assert!((actual.evidence().objective_value() - expected_objective).abs() <= 1e-8);
    }

    #[test]
    fn opt_neutrality_missing_owner_rejects_without_artifact() {
        let (input, covariance, industries, benchmark, _) = real_inputs(256 * 1024 * 1024);
        let mut foreign_axis = benchmark.asset_keys().to_vec();
        *foreign_axis.last_mut().unwrap() = foreign_axis.last().unwrap() + 1;
        let foreign_input = StyleExposureInput::from_owner_values(
            alfars_data::universe::shanghai_trading_date(input.request.rebalance_at).unwrap(),
            foreign_axis,
            vec!["transparent_size_proxy".into()],
            benchmark.raw_percent_weights().to_vec(),
            vec![true; benchmark.asset_keys().len()],
            vec![benchmark.fingerprint().to_string()],
            vec![ExposurePreprocessDeclaration {
                winsorize_quantile: Some(0.01),
                standardize: true,
            }],
        )
        .expect("well-shaped foreign style owner");
        let styles = RiskService::new()
            .style_exposures(foreign_input, input.request.rebalance_at)
            .expect("well-shaped foreign style view");
        let plan = direct_resource_plan(&input, &industries, &styles).unwrap();
        let result = Optimizer::new().optimize_neutral(
            &input,
            None,
            &covariance,
            &NeutralityInputs {
                industries: &industries,
                benchmark: &benchmark,
                styles: &styles,
            },
            &plan,
        );
        assert!(matches!(result, Err(FeasibilityError::Declaration { .. })));
    }

    #[test]
    fn opt_neutral_closed_profile_rejects_legacy_terms() {
        let (input, _, _, _, _) = real_inputs(256 * 1024 * 1024);
        let mut wire = serde_json::to_value(&input.request).unwrap();
        wire.as_object_mut()
            .unwrap()
            .insert("turnover_l1".into(), serde_json::json!(0.1));
        assert!(serde_json::from_value::<OptRunRequest>(wire).is_err());
    }

    #[test]
    fn opt_neutrality_no_downstream_lag_symbols() {
        let source = include_str!("../lab/opt_run.rs");
        assert!(!source.contains("lag_sessions"));
        assert!(!source.contains("shift("));
        assert!(source.contains("replay_strat_factor"));
    }

    #[test]
    fn opt_dependency_versions_features_exact() {
        let cargo = include_str!("../../../Cargo.toml");
        let lock = include_str!("../../../Cargo.lock");
        assert!(cargo.contains(
            "clarabel = { version = \"=0.11.1\", default-features = false, features = [\"serde\"] }"
        ));
        assert!(!cargo.contains("clarabel = { path ="));
        assert!(!cargo.contains("vendor/clarabel"));
        let dependency = cargo
            .lines()
            .find(|line| line.starts_with("clarabel = { version"))
            .expect("Clarabel dependency declaration");
        assert!(dependency.contains("features = [\"serde\"]"));
        let locked = lock
            .split("[[package]]")
            .find(|package| package.contains("\nname = \"clarabel\"\n"))
            .expect("locked Clarabel package");
        assert!(locked.contains("version = \"0.11.1\""));
        assert!(
            locked.contains("source = \"registry+https://github.com/rust-lang/crates.io-index\"")
        );
        assert!(locked.contains(
            "checksum = \"d950c870fad4feed732bc3f7da489d223ba3911eac0522e6512eed7e659cfafe\""
        ));
        for selected in ["serde", "serde-big-array", "serde_json"] {
            assert!(locked.contains(&format!(" \"{selected}\",")));
        }
        let opt_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/opt");
        let opt_sources = std::fs::read_dir(&opt_dir)
            .expect("read src/opt")
            .map(|entry| entry.expect("src/opt entry").path())
            .filter(|path| path.extension().is_some_and(|ext| ext == "rs"))
            .collect::<Vec<_>>();
        assert_eq!(opt_sources.len(), 11, "update the closed src/opt roster");
        for path in opt_sources {
            let opt_source = std::fs::read_to_string(&path).expect("read src/opt source");
            for forbidden in [
                format!("SolverJSON{}", "ReadWrite"),
                format!("save{}file", "_to_"),
                format!("load{}file", "_from_"),
            ] {
                assert!(
                    !opt_source.contains(&forbidden),
                    "Clarabel JSON I/O is forbidden in {}",
                    path.display()
                );
            }
        }
        assert!(producer_code_hash().len() == 64);
    }

    #[test]
    fn opt_public_rust_python_surface_owner_complete() {
        fn assert_public_request(_: OptRunRequest) {}
        let (input, _, _, _, _) = real_inputs(256 * 1024 * 1024);
        assert_public_request(input.request);
        let rust = include_str!("../pybind.rs");
        let pyi = include_str!("../../../alfars/__init__.pyi");
        for symbol in [
            "prepare_opt",
            "complete_opt",
            "get_opt",
            "get_opt_comparison",
            "OptPreparation",
            "OptRun",
            "OptComparison",
        ] {
            assert!(rust.contains(symbol), "Rust Python surface lacks {symbol}");
            assert!(pyi.contains(symbol), "stub surface lacks {symbol}");
        }
    }
}
