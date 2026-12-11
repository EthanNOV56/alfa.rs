//! Temporary policy-quarantined CR-083 warehouse benchmark-neutral Clarabel profile & L3
//! `OptRun` memory preflight (ADR-013).
//!
//! Delegates all Clarabel settings, cone construction, and interior-point solves to core
//! `crate::qp`, and delegates all SHA-256 hashing and exact JSON byte counting to L0a
//! `alfars_core::codec::canonical_json`.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write as _;

use clarabel::algebra::CscMatrix;
use clarabel::solver::SolverStatus;
use serde::{Deserialize, Serialize};

use alfars_contracts::alpha::signal::{SignalArtifactRef, SignalValues};
use alfars_contracts::domain_ids::expr::FactorReleaseId;
use alfars_contracts::domain_ids::opt::{OptRunId, WeightArtifactId};
use alfars_contracts::market::data_views::{BenchmarkWeightView, IndustryMembershipView};
use alfars_core::codec::canonical_json::{
    Sha256Sink, canonical_json_exact_len, canonical_json_to_vec,
};
use alfars_core::ids::{Sha256Hex, is_valid_sha256_hex};
use alfars_core::time::{MarketTz, Timestamp};
use alfars_risk::{CovarianceView, ExposurePreprocessDeclaration, StyleExposureView};

use crate::book::{Book, NumericalQualityMarkers};
use crate::error::FeasibilityError;
use crate::qp::{ClarabelSolverDeclaration, LinearQpSettings, build_linear_cones, solve_linear_qp};

const REQUEST_DOMAIN: &[u8] = b"alfars.opt-request\0";
const PROBLEM_DOMAIN: &[u8] = b"alfars.opt-problem\0";
const WEIGHTS_DOMAIN: &[u8] = b"alfars.opt-weights\0";

fn write_sink(sink: &mut Sha256Sink, bytes: &[u8]) -> Result<(), FeasibilityError> {
    sink.write_all(bytes)
        .map_err(|error| FeasibilityError::Declaration {
            reason: format!("Opt SHA-256 stream error: {error}"),
        })
}

fn push_str(sink: &mut Sha256Sink, value: &str) -> Result<(), FeasibilityError> {
    write_sink(sink, &(value.len() as u64).to_be_bytes())?;
    write_sink(sink, value.as_bytes())
}

fn write_sink_infallible(sink: &mut Sha256Sink, bytes: &[u8]) {
    let _ = sink.write_all(bytes);
}

fn push_str_infallible(sink: &mut Sha256Sink, value: &str) {
    write_sink_infallible(sink, &(value.len() as u64).to_be_bytes());
    write_sink_infallible(sink, value.as_bytes());
}

fn finish_hex(sink: Sha256Sink) -> String {
    Sha256Hex::<()>::from_bytes(sink.finish().1).into_inner()
}

fn producer_code_hash() -> String {
    let mut sink = Sha256Sink::new();
    write_sink_infallible(&mut sink, b"alfars.opt-clarabel-producer\0");
    write_sink_infallible(&mut sink, env!("CARGO_PKG_VERSION").as_bytes());
    write_sink_infallible(&mut sink, alfars_core::provenance::git_hash().as_bytes());
    write_sink_infallible(&mut sink, b"clarabel-0.11.1-qdldl");
    finish_hex(sink)
}

pub fn derive_weight_artifact_id(
    problem_fingerprint: &str,
    asset_keys: &[u64],
    weights: &[f64],
) -> Result<WeightArtifactId, FeasibilityError> {
    if !is_valid_sha256_hex(problem_fingerprint)
        || asset_keys.is_empty()
        || asset_keys.len() != weights.len()
        || !asset_keys.windows(2).all(|pair| pair[0] < pair[1])
        || weights.iter().any(|value| !value.is_finite())
    {
        return Err(FeasibilityError::Declaration {
            reason: "weight artifact preimage is incomplete or invalid".into(),
        });
    }
    let mut sink = Sha256Sink::new();
    write_sink(&mut sink, WEIGHTS_DOMAIN)?;
    push_str(&mut sink, problem_fingerprint)?;
    for (asset, weight) in asset_keys.iter().zip(weights) {
        write_sink(&mut sink, &asset.to_be_bytes())?;
        write_sink(&mut sink, &weight.to_bits().to_be_bytes())?;
    }
    Ok(WeightArtifactId::from_digest(sink.finish().1))
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChinaStyleExposureDimension {
    pub name: String,
    pub release_id: FactorReleaseId,
    pub preprocess: ExposurePreprocessDeclaration,
}

impl ChinaStyleExposureDimension {
    pub fn validate(&self) -> Result<(), FeasibilityError> {
        if self.name.trim().is_empty() {
            return Err(FeasibilityError::Declaration {
                reason: "style names/releases must be nonempty and duplicate-free".into(),
            });
        }
        if self.preprocess.validate().is_err() {
            return Err(FeasibilityError::Declaration {
                reason: "style winsorize quantile must lie in (0,0.5)".into(),
            });
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChinaStyleExposureSet {
    pub dimensions: Vec<ChinaStyleExposureDimension>,
}

impl ChinaStyleExposureSet {
    pub fn validate(&self) -> Result<(), FeasibilityError> {
        let mut names = BTreeSet::new();
        let mut releases = BTreeSet::new();
        for dimension in &self.dimensions {
            dimension.validate()?;
            if !names.insert(dimension.name.as_str())
                || !releases.insert(dimension.release_id.as_str())
            {
                return Err(FeasibilityError::Declaration {
                    reason: "style names/releases must be nonempty and duplicate-free".into(),
                });
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NeutralObjectiveDeclaration {
    pub risk_aversion: f64,
    pub turnover_l2: f64,
    pub regularization_l2: f64,
}

impl NeutralObjectiveDeclaration {
    pub fn validate(&self) -> Result<(), FeasibilityError> {
        if !self.risk_aversion.is_finite()
            || self.risk_aversion <= 0.0
            || !self.turnover_l2.is_finite()
            || self.turnover_l2 < 0.0
            || !self.regularization_l2.is_finite()
            || self.regularization_l2 < 0.0
        {
            return Err(FeasibilityError::Declaration {
                reason: "neutral objective coefficients are outside the closed nonnegative profile"
                    .into(),
            });
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NeutralConstraintDeclaration {
    pub max_position: Option<f64>,
    pub industry_neutral: bool,
    pub style_neutral: bool,
}

impl NeutralConstraintDeclaration {
    pub fn validate(&self) -> Result<(), FeasibilityError> {
        if self
            .max_position
            .is_some_and(|value| !value.is_finite() || value <= 0.0 || value > 1.0)
        {
            return Err(FeasibilityError::Declaration {
                reason: "max_position must lie in (0,1]".into(),
            });
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OptRunRequest {
    pub strat_fingerprint: String,
    pub rebalance_at: Timestamp,
    pub previous_run: Option<OptRunId>,
    pub universe_name: String,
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
        if !is_valid_sha256_hex(&self.strat_fingerprint)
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
        self.style_set.validate()?;
        self.objective.validate()?;
        self.solver.validate()?;
        self.constraints.validate()?;
        if self.covariance.validate().is_err() {
            return Err(FeasibilityError::Declaration {
                reason: "invalid Ledoit-Wolf observation declaration".into(),
            });
        }
        Ok(())
    }

    pub fn deterministic_fingerprint(&self) -> Result<String, FeasibilityError> {
        self.validate()?;
        let payload =
            canonical_json_to_vec(self).map_err(|error| FeasibilityError::Declaration {
                reason: format!("Opt request encoding failed: {error}"),
            })?;
        let mut sink = Sha256Sink::new();
        write_sink(&mut sink, REQUEST_DOMAIN)?;
        write_sink(&mut sink, &(payload.len() as u64).to_be_bytes())?;
        write_sink(&mut sink, &payload)?;
        Ok(finish_hex(sink))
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
        if !is_valid_sha256_hex(artifact.deterministic_fingerprint) {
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
        let rebalance_date = request
            .rebalance_at
            .trading_date_in(MarketTz::AsiaShanghai)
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
        let mut signal_sink = Sha256Sink::new();
        write_sink(&mut signal_sink, b"alfars.opt-signal-owner\0")?;
        for instrument in &signal.instruments {
            write_sink(&mut signal_sink, &instrument.as_u64().to_be_bytes())?;
        }
        for value in &expected_returns {
            write_sink(&mut signal_sink, &value.to_bits().to_be_bytes())?;
        }
        Ok(Self {
            request: request.clone(),
            request_fingerprint: request.deterministic_fingerprint()?,
            strat_fingerprint: artifact.deterministic_fingerprint.to_string(),
            signal_fingerprint: finish_hex(signal_sink),
            asset_keys: signal
                .instruments
                .iter()
                .map(|value| value.as_u64())
                .collect(),
            expected_returns,
        })
    }

    pub fn asset_keys(&self) -> &[u64] {
        &self.asset_keys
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

fn exact_json_bytes(value: &impl Serialize) -> Result<usize, FeasibilityError> {
    canonical_json_exact_len(value).map_err(|_| FeasibilityError::ResourceLimit {
        requested: usize::MAX,
        limit: usize::MAX,
        stage: "Opt owner JSON logical size".into(),
    })
}

/// Canonical immutable Clarabel problem bytes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OptProblemArtifact {
    request_fingerprint: String,
    problem_fingerprint: String,
    p_rows: usize,
    p_columns: usize,
    p_colptr: Vec<usize>,
    p_rowval: Vec<usize>,
    p_nzval: Vec<f64>,
    q: Vec<f64>,
    a_rows: usize,
    a_columns: usize,
    a_colptr: Vec<usize>,
    a_rowval: Vec<usize>,
    a_nzval: Vec<f64>,
    b: Vec<f64>,
    cones: Vec<String>,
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

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OptSolveEvidence {
    request_fingerprint: String,
    problem_fingerprint: String,
    status: String,
    iterations: usize,
    objective_value: f64,
    weight_sum_residual: f64,
    max_industry_residual: f64,
    max_style_residual: f64,
    max_bound_residual: f64,
    covariance_fingerprint: String,
    membership_fingerprint: String,
    benchmark_fingerprint: String,
    style_fingerprint: String,
    strat_fingerprint: String,
    signal_fingerprint: String,
    solver_producer_code_hash: String,
    weight_content_id: String,
    resource_plan: OptResourcePlan,
}

impl OptSolveEvidence {
    pub fn problem_fingerprint(&self) -> &str {
        &self.problem_fingerprint
    }
    pub fn status(&self) -> &str {
        &self.status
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

    pub fn deterministic_fingerprint(&self) -> String {
        let mut sink = Sha256Sink::new();
        write_sink_infallible(&mut sink, b"alfars.opt-solve-evidence\0");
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
            push_str_infallible(&mut sink, value);
        }
        write_sink_infallible(&mut sink, &(self.iterations as u64).to_be_bytes());
        for value in [
            self.objective_value,
            self.weight_sum_residual,
            self.max_industry_residual,
            self.max_style_residual,
            self.max_bound_residual,
        ] {
            write_sink_infallible(&mut sink, &value.to_bits().to_be_bytes());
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
            write_sink_infallible(&mut sink, &(value as u64).to_be_bytes());
        }
        finish_hex(sink)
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
    let covariance_workspace_bytes =
        alfars_risk::dense_lw_workspace_bytes(n, sessions).map_err(|_| {
            FeasibilityError::ResourceLimit {
                requested: usize::MAX,
                limit: cap,
                stage: "Opt covariance workspace bytes".into(),
            }
        })?;
    let risk_workspace_bytes = [
        covariance_workspace_bytes,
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
    let matrix_bytes = checked_mul(one_matrix_set, 2, cap, "Opt problem+solver bytes")?;
    let equality_rows = checked_add(
        checked_add(1, eq_groups, cap, "Opt equality rows")?,
        eq_styles,
        cap,
        "Opt equality rows",
    )?;
    let cones = build_linear_cones(equality_rows, 2 * n);
    let cone_strings: Vec<String> = cones.iter().map(|cone| format!("{cone:?}")).collect();
    let settings =
        LinearQpSettings::standard(request.solver.tolerance, request.solver.max_iterations)
            .build()?;
    let settings_string = format!("{settings:?}");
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
        std::mem::size_of::<alfars_contracts::domain_ids::diag::OptCmpReport>(),
        3 * 64 + "solved".len(),
        cap,
        "Opt complete comparison owner",
    )?;
    let book_owner = checked_add(
        std::mem::size_of::<Book>(),
        checked_add(
            axis_bytes,
            3 * 64
                + std::mem::size_of::<alfars_core::time::TradingDate>()
                + std::mem::size_of::<NumericalQualityMarkers>(),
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

/// Stateless CR-083 benchmark-neutral Clarabel QP solve delegating solver invocation to core `crate::qp`.
pub fn optimize_neutral(
    input: &NeutralOptInput,
    previous_weights: Option<&[f64]>,
    covariance: &CovarianceView,
    neutrality: &NeutralityInputs<'_>,
    resource_plan: &OptResourcePlan,
) -> Result<OptSolveOutput, FeasibilityError> {
    input.request.validate()?;
    let n = input.asset_keys.len();
    if covariance.asset_keys != input.asset_keys
        || covariance.covariance.dim() != n
        || covariance.covariance.as_slice().len() != n.saturating_mul(n)
        || covariance
            .covariance
            .as_slice()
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
        (Some(weights), Some(_)) if weights.len() == n && weights.iter().all(|x| x.is_finite()) => {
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
            let entry = covariance.covariance.get(row, column).ok_or_else(|| {
                FeasibilityError::Declaration {
                    reason: "covariance index out of bounds".into(),
                }
            })?;
            let value = entry + diagonal;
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
    let cones = build_linear_cones(equality_rows, 2 * n);
    let tolerance = input.request.solver.tolerance;
    let settings =
        LinearQpSettings::standard(tolerance, input.request.solver.max_iterations).build()?;

    let mut problem_sink = Sha256Sink::new();
    write_sink(&mut problem_sink, PROBLEM_DOMAIN)?;
    push_str(&mut problem_sink, &input.request_fingerprint)?;
    for matrix in [&p, &a] {
        write_sink(&mut problem_sink, &(matrix.m as u64).to_be_bytes())?;
        write_sink(&mut problem_sink, &(matrix.n as u64).to_be_bytes())?;
        for value in &matrix.colptr {
            write_sink(&mut problem_sink, &(*value as u64).to_be_bytes())?;
        }
        for value in &matrix.rowval {
            write_sink(&mut problem_sink, &(*value as u64).to_be_bytes())?;
        }
        for value in &matrix.nzval {
            write_sink(&mut problem_sink, &value.to_bits().to_be_bytes())?;
        }
    }
    for value in q.iter().chain(&b) {
        write_sink(&mut problem_sink, &value.to_bits().to_be_bytes())?;
    }
    for cone in &cones {
        push_str(&mut problem_sink, &format!("{cone:?}"))?;
    }
    let settings_string = format!("{settings:?}");
    push_str(&mut problem_sink, &settings_string)?;
    let problem_fingerprint = finish_hex(problem_sink);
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
        settings: settings_string,
    };

    let solved = solve_linear_qp(&p, &q, &a, &b, &cones, settings, None)?;
    if solved.status != SolverStatus::Solved {
        return Err(FeasibilityError::InfeasibleSet {
            reason: format!("Clarabel status is {}", solved.status),
        });
    }
    let weights = solved.x;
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
        let risk =
            0.5 * alfars_risk::portfolio_variance(covariance.covariance.as_slice(), &weights)
                .map_err(|e| FeasibilityError::Declaration {
                    reason: format!("recomputed neutral risk variance failed: {e}"),
                })?;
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
        iterations: solved.iterations,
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

#[cfg(test)]
mod tests {
    use super::*;
    use alfars_contracts::market::data_views::DataViewError;
    use alfars_core::ids::InstrumentId;
    use alfars_core::time::TradingDate;
    use alfars_risk::{
        CovarianceMatrix, LedoitWolfDeclaration, RiskModelId, StyleExposureInput, style_exposures,
    };

    struct SyntheticIndustries {
        as_of: TradingDate,
        asset_keys: Vec<u64>,
        industries: Vec<String>,
        fp: String,
    }

    impl IndustryMembershipView for SyntheticIndustries {
        fn as_of(&self) -> TradingDate {
            self.as_of
        }
        fn asset_keys(&self) -> &[u64] {
            &self.asset_keys
        }
        fn industries(&self) -> &[String] {
            &self.industries
        }
        fn fingerprint(&self) -> &str {
            &self.fp
        }
        fn logical_owner_bytes(&self) -> Result<usize, DataViewError> {
            Ok(512)
        }
        fn project_assets(
            &self,
            _keys: &[u64],
        ) -> Result<Box<dyn IndustryMembershipView>, DataViewError> {
            Err(DataViewError::new("unused"))
        }
    }

    struct SyntheticBenchmark {
        trade_date: TradingDate,
        asset_keys: Vec<u64>,
        unit_weights: Vec<f64>,
        fp: String,
    }

    impl BenchmarkWeightView for SyntheticBenchmark {
        fn trade_date(&self) -> TradingDate {
            self.trade_date
        }
        fn asset_keys(&self) -> &[u64] {
            &self.asset_keys
        }
        fn unit_weights(&self) -> &[f64] {
            &self.unit_weights
        }
        fn fingerprint(&self) -> &str {
            &self.fp
        }
        fn logical_owner_bytes(&self) -> Result<usize, DataViewError> {
            Ok(512)
        }
    }

    #[test]
    fn offline_synthetic_neutral_qp_preflight_and_solve() {
        let at = Timestamp::from_civil_utc(2025, 4, 2, 7, 0, 0, 0).unwrap();
        let day = at.trading_date_in(MarketTz::AsiaShanghai).unwrap();
        let asset_keys = vec![10, 20, 30, 40, 50, 60];
        let n = asset_keys.len();
        let industries = SyntheticIndustries {
            as_of: day,
            asset_keys: asset_keys.clone(),
            industries: vec![
                "FIN".into(),
                "FIN".into(),
                "FIN".into(),
                "TECH".into(),
                "TECH".into(),
                "TECH".into(),
            ],
            fp: "1".repeat(64),
        };
        let benchmark = SyntheticBenchmark {
            trade_date: day,
            asset_keys: asset_keys.clone(),
            unit_weights: vec![0.20, 0.15, 0.15, 0.20, 0.15, 0.15],
            fp: "2".repeat(64),
        };
        let style_input = StyleExposureInput::from_owner_values(
            day,
            asset_keys.clone(),
            vec!["size".into()],
            vec![1.0, 2.0, 3.0, 1.5, 2.5, 3.5],
            vec![true; n],
            vec!["3".repeat(64)],
            vec![ExposurePreprocessDeclaration {
                winsorize_quantile: None,
                standardize: true,
            }],
        )
        .unwrap();
        let styles = style_exposures(style_input, at, MarketTz::AsiaShanghai).unwrap();
        let mut cov_data = vec![0.0; n * n];
        for i in 0..n {
            cov_data[i * n + i] = 0.04 + 0.005 * (i as f64);
        }
        let covariance = CovarianceView {
            model: RiskModelId::new(83),
            at,
            covariance: CovarianceMatrix::try_new(n, cov_data).unwrap(),
            version: "4".repeat(64),
            asset_keys: asset_keys.clone(),
            declaration: LedoitWolfDeclaration {
                lookback_sessions: 20,
                minimum_observations: 10,
            },
            input_fingerprint: "5".repeat(64),
            shrinkage: 0.0,
            producer_code_hash: "6".repeat(64),
        };
        let strat_fp = "a".repeat(64);
        let request = OptRunRequest {
            strat_fingerprint: strat_fp.clone(),
            rebalance_at: at,
            previous_run: None,
            universe_name: "synthetic-6".into(),
            return_dataset_name: "stock_1d".into(),
            style_set: ChinaStyleExposureSet {
                dimensions: vec![ChinaStyleExposureDimension {
                    name: "size".into(),
                    release_id: FactorReleaseId::parse("b".repeat(64)).unwrap(),
                    preprocess: ExposurePreprocessDeclaration {
                        winsorize_quantile: None,
                        standardize: true,
                    },
                }],
            },
            covariance: LedoitWolfDeclaration {
                lookback_sessions: 20,
                minimum_observations: 10,
            },
            objective: NeutralObjectiveDeclaration {
                risk_aversion: 1.0,
                turnover_l2: 0.0,
                regularization_l2: 1e-4,
            },
            solver: ClarabelSolverDeclaration {
                tolerance: 1e-8,
                max_iterations: 500,
            },
            constraints: NeutralConstraintDeclaration {
                max_position: Some(0.4),
                industry_neutral: true,
                style_neutral: true,
            },
            max_task_allocation_bytes: 64 * 1024 * 1024,
        };
        let instruments: Vec<InstrumentId> =
            asset_keys.iter().copied().map(InstrumentId::new).collect();
        let signal = SignalValues::new(
            vec![day],
            instruments,
            vec![0.08, -0.02, -0.06, 0.05, 0.01, -0.06],
            vec![None; n],
        )
        .unwrap();
        let input = NeutralOptInput::from_signal_ref(
            &request,
            SignalArtifactRef {
                deterministic_fingerprint: &strat_fp,
                signal: &signal,
            },
            &signal,
        )
        .unwrap();
        let plan = preflight_neutral_resource_plan(
            &request,
            n,
            2,
            24,
            OptResourceUsage {
                sessions: 15,
                source_owner_bytes: 2048,
            },
        )
        .unwrap();
        let neutrality = NeutralityInputs {
            industries: &industries,
            benchmark: &benchmark,
            styles: &styles,
        };
        let out = optimize_neutral(&input, None, &covariance, &neutrality, &plan).unwrap();
        assert_eq!(out.evidence().status(), "solved");
        assert!((out.weights().iter().sum::<f64>() - 1.0).abs() <= 1e-8);
        assert_eq!(out.evidence().deterministic_fingerprint().len(), 64);
        let derived = derive_weight_artifact_id(
            out.problem().problem_fingerprint(),
            out.asset_keys(),
            out.weights(),
        )
        .unwrap();
        assert_eq!(derived.as_str(), out.evidence().weight_content_id());
    }
}
