//! CR-083 owner-complete neutral Opt orchestration.

use std::borrow::Cow;

use crate::Sha256Hasher as Sha256;
use serde::{Deserialize, Serialize};

use alfars_book::legacy::neutral_qp::{
    NeutralOptInput, NeutralityInputs, OptProblemArtifact, OptResourcePlan, OptResourceUsage,
    OptRunRequest, OptSolveEvidence, OptSolveOutput, derive_weight_artifact_id, optimize_neutral,
    preflight_neutral_resource_plan,
};
use alfars_book::{Book, NumericalQualityMarkers, SolveStatus};
use alfars_contracts::domain_ids::opt::{OptRunId, WeightArtifactId};
use alfars_core::codec::canonical_json::canonical_json_exact_len;
use alfars_core::codec::json::{JsonError, JsonLimits, deserialize_json_bounded};
use alfars_core::time::{ResearchCutoff, VisibilityCtx};
use alfars_data::legacy::execution::LegacyExecutionEnvExt;
use alfars_data::legacy::research::LegacyResearchPoolExt;
use alfars_data::legacy::research::universe::UniverseLake;
use alfars_diag::{OptCmpReport, OptNeutralityInput, verify_opt_neutrality};
use alfars_persistence::{Checkpoint, CheckpointInsert};
use alfars_risk::{StyleExposureInput, ledoit_wolf_from_view, style_exposures};

use crate::error::LabError;
use crate::legacy::factor_warehouse::{self, ReplayedStratFactor, warehouse_state};
use crate::legacy::strat_legacy::{LegacyLabStratExt, run as strat_run};
use crate::legacy::task_graph::lab_methods::{empty_factor_registry, factor_registry_ref};
use crate::legacy::task_graph::scheduler::{TaskId, TaskOutcome};
use crate::legacy::task_graph::tushare_hooks::{load_universes_from_store, universe_err};
use crate::session::AlfarsLab;

const OWNER_CODEC_VERSION: u8 = 1;
pub(crate) const OPT_PREPARATION_KEY_PREFIX: &str = "lab.opt.preparation.";
pub(crate) const OPT_WEIGHT_KEY_PREFIX: &str = "lab.opt.weight.";
pub(crate) const OPT_COMPARISON_KEY_PREFIX: &str = "lab.opt.comparison.";
pub(crate) const OPT_RUN_KEY_PREFIX: &str = "lab.opt.run.";
pub(crate) const OPT_PROBLEM_KEY_PREFIX: &str = "lab.opt.problem.";
pub(crate) const OPT_EVIDENCE_KEY_PREFIX: &str = "lab.opt.evidence.";
pub(crate) const OPT_BOOK_KEY_PREFIX: &str = "lab.opt.book.";
pub(crate) const OPT_ACCOUNT_SOURCE_KEY_PREFIX: &str = "lab.opt.account-source.";
pub(crate) const PREPARATION_CODEC: &str = "alfars-opt-preparation-v1";
pub(crate) const WEIGHT_CODEC: &str = "alfars-opt-weight-v1";
pub(crate) const COMPARISON_CODEC: &str = "alfars-opt-comparison-v1";
pub(crate) const RUN_CODEC: &str = "alfars-opt-run-v1";
pub(crate) const PROBLEM_CODEC: &str = "alfars-opt-problem-v1";
pub(crate) const EVIDENCE_CODEC: &str = "alfars-opt-solve-evidence-v1";
pub(crate) const BOOK_CODEC: &str = "alfars-opt-book-v1";
pub(crate) const ACCOUNT_SOURCE_CODEC: &str = "alfars-opt-account-source-v1";

fn finish(hash: Sha256) -> String {
    hash.finalize_hex()
}

fn push_str(hash: &mut Sha256, value: &str) {
    hash.update((value.len() as u64).to_be_bytes());
    hash.update(value.as_bytes());
}

fn opt_error(label: &str, error: impl std::fmt::Debug) -> LabError {
    LabError::Internal(format!("{label}: {error:?}"))
}

fn require_exact_asset_axis(label: &str, actual: &[u64], expected: &[u64]) -> Result<(), LabError> {
    if actual != expected {
        return Err(LabError::Internal(format!(
            "{label} asset axis differs from the exact benchmark/Strat axis"
        )));
    }
    Ok(())
}

struct LogicalJsonCounter(usize);

impl std::io::Write for LogicalJsonCounter {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0 = self
            .0
            .checked_add(bytes.len())
            .ok_or_else(|| std::io::Error::other("Opt logical JSON size overflow"))?;
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn logical_json_bytes(value: &impl Serialize) -> Result<usize, LabError> {
    let mut counter = LogicalJsonCounter(0);
    serde_json::to_writer(&mut counter, value).map_err(|error| LabError::ResourceLimit {
        detail: format!("Opt logical owner sizing failed: {error}"),
    })?;
    Ok(counter.0)
}

fn checked_owner_bytes(total: usize, bytes: usize) -> Result<usize, LabError> {
    total
        .checked_add(bytes)
        .ok_or_else(|| LabError::ResourceLimit {
            detail: "Opt source-owner logical size overflow".into(),
        })
}

fn replayed_style_owner_bytes(replayed: &ReplayedStratFactor) -> Result<usize, LabError> {
    let panel = &replayed.panel;
    let panel_bytes = [
        panel.release_id.as_str().len(),
        std::mem::size_of::<alfars_contracts::domain_ids::expr::FactorId>(),
        panel
            .dates
            .len()
            .checked_mul(std::mem::size_of::<alfars_core::time::TradingDate>())
            .ok_or_else(|| LabError::ResourceLimit {
                detail: "Opt style date owner size overflow".into(),
            })?,
        panel
            .instruments
            .len()
            .checked_mul(std::mem::size_of::<alfars_core::ids::InstrumentId>())
            .ok_or_else(|| LabError::ResourceLimit {
                detail: "Opt style axis owner size overflow".into(),
            })?,
        panel
            .values
            .len()
            .checked_mul(std::mem::size_of::<Option<f64>>())
            .ok_or_else(|| LabError::ResourceLimit {
                detail: "Opt style value owner size overflow".into(),
            })?,
        panel
            .missing
            .len()
            .checked_mul(std::mem::size_of::<
                Option<alfars_contracts::market::missing::MissingReason>,
            >())
            .ok_or_else(|| LabError::ResourceLimit {
                detail: "Opt style missing owner size overflow".into(),
            })?,
        logical_json_bytes(&replayed.input)?,
        logical_json_bytes(&replayed.binding)?,
        replayed.research_scope_id.as_str().len(),
        replayed.calendar_fingerprint.len(),
        replayed.decision_event_id.as_str().len(),
    ];
    panel_bytes
        .into_iter()
        .try_fold(0usize, checked_owner_bytes)
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct OptOwnerEnvelope<T> {
    format: String,
    version: u8,
    payload: T,
}

fn opt_checkpoint_error(label: &str, error: alfars_persistence::PersistenceError) -> LabError {
    AlfarsLab::map_persistence_error(error, |error| {
        LabError::Internal(format!("{label}: {error}"))
    })
}

fn put_exact<T: Serialize>(
    lab: &AlfarsLab,
    key: String,
    format: &str,
    value: &T,
) -> Result<(), LabError> {
    let envelope = OptOwnerEnvelope {
        format: format.to_string(),
        version: OWNER_CODEC_VERSION,
        payload: value,
    };
    let bytes = serde_json::to_vec(&envelope)
        .map_err(|error| LabError::Internal(format!("Opt owner encode failed: {error}")))?;
    lab.checkpoint_store()
        .insert_if_absent_exact(&Checkpoint::new(key), &bytes)
        .map(|_: CheckpointInsert| ())
        .map_err(|error| opt_checkpoint_error("Opt immutable checkpoint failed", error))
}

fn load_owner<T: serde::de::DeserializeOwned>(
    lab: &AlfarsLab,
    key: String,
    expected_format: &str,
) -> Result<T, LabError> {
    let bytes = lab
        .checkpoint_store()
        .load(&Checkpoint::new(key))
        .map_err(|error| opt_checkpoint_error("Opt owner load failed", error))?;
    let envelope: OptOwnerEnvelope<T> = serde_json::from_slice(&bytes).map_err(|error| {
        let detail = error.to_string();
        if detail.contains("resource limit:") {
            LabError::ResourceLimit {
                detail: format!("committed Opt owner decode failed: {detail}"),
            }
        } else {
            LabError::UnsupportedFormat {
                found: "non-JSON-or-legacy".into(),
            }
        }
    })?;
    if envelope.format != expected_format || envelope.version != OWNER_CODEC_VERSION {
        return Err(LabError::UnsupportedFormat {
            found: format!("{}@{}", envelope.format, envelope.version),
        });
    }
    Ok(envelope.payload)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct OptWeightArtifact {
    pub(crate) id: WeightArtifactId,
    pub(crate) problem_fingerprint: String,
    pub(crate) asset_keys: Vec<u64>,
    pub(crate) weights: Vec<f64>,
}

impl OptWeightArtifact {
    fn validate_owner(&self) -> Result<(), LabError> {
        let expected =
            derive_weight_artifact_id(&self.problem_fingerprint, &self.asset_keys, &self.weights)
                .map_err(|error| opt_error("weight artifact identity", error))?;
        if expected != self.id {
            return Err(LabError::Internal(
                "Opt weight endpoint id does not match its complete payload".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct OptDependencyEdge {
    pub(crate) role: String,
    pub(crate) owner_id: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct OptStyleOwnerEndpoint {
    pub(crate) release_id: alfars_contracts::domain_ids::expr::FactorReleaseId,
    pub(crate) value_id: alfars_contracts::domain_ids::warehouse::FactorValueId,
    pub(crate) value_content_id: alfars_contracts::domain_ids::warehouse::FactorValueContentId,
    pub(crate) factor_value_fingerprint: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct OptAccountSourceBinding {
    pub(crate) opt_run_id: OptRunId,
    pub(crate) request_fingerprint: String,
    pub(crate) strat_fingerprint: String,
    pub(crate) return_fingerprint: String,
    pub(crate) research_cutoff_micros: u64,
    pub(crate) research_scope_id: String,
    pub(crate) calendar_fingerprint: String,
    pub(crate) return_dataset_name: String,
    pub(crate) source_name: String,
    pub(crate) source_configuration_fingerprint: String,
    pub(super) source_commitment: String,
    pub(super) deterministic_fingerprint: String,
}

impl OptAccountSourceBinding {
    fn computed_source_commitment(&self) -> String {
        opt_account_source_commitment(
            &self.request_fingerprint,
            &self.strat_fingerprint,
            &self.return_fingerprint,
            self.research_cutoff_micros,
            &self.research_scope_id,
            &self.calendar_fingerprint,
            &self.return_dataset_name,
            &self.source_name,
            &self.source_configuration_fingerprint,
        )
    }

    fn computed_fingerprint(&self) -> String {
        let mut hash = Sha256::new();
        hash.update(b"alfars.opt-account-source\0");
        for value in [
            self.opt_run_id.as_str(),
            self.request_fingerprint.as_str(),
            self.strat_fingerprint.as_str(),
            self.return_fingerprint.as_str(),
        ] {
            push_str(&mut hash, value);
        }
        hash.update(self.research_cutoff_micros.to_be_bytes());
        for value in [
            self.research_scope_id.as_str(),
            self.calendar_fingerprint.as_str(),
            self.return_dataset_name.as_str(),
            self.source_name.as_str(),
            self.source_configuration_fingerprint.as_str(),
            self.source_commitment.as_str(),
        ] {
            push_str(&mut hash, value);
        }
        finish(hash)
    }

    fn validate_owner(&self, run: &OptRunRecord) -> Result<(), LabError> {
        if self.opt_run_id != run.id
            || self.request_fingerprint != run.request_fingerprint
            || self.strat_fingerprint != run.strat_fingerprint
            || self.return_fingerprint != run.return_fingerprint
            || self.return_dataset_name != run.request.return_dataset_name
            || self.research_cutoff_micros == 0
            || self.research_scope_id.len() != 64
            || self.calendar_fingerprint.len() != 64
            || self.source_name.trim().is_empty()
            || self.source_configuration_fingerprint.len() != 64
            || self.source_commitment != self.computed_source_commitment()
            || self.deterministic_fingerprint != self.computed_fingerprint()
        {
            return Err(LabError::Internal(
                "Opt account-source binding does not match its immutable run".into(),
            ));
        }
        Ok(())
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "Legacy Opt account source commitment hashes all canonical Opt binding fields explicitly"
)]
fn opt_account_source_commitment(
    request_fingerprint: &str,
    strat_fingerprint: &str,
    return_fingerprint: &str,
    research_cutoff_micros: u64,
    research_scope_id: &str,
    calendar_fingerprint: &str,
    return_dataset_name: &str,
    source_name: &str,
    source_configuration_fingerprint: &str,
) -> String {
    let mut hash = Sha256::new();
    hash.update(b"alfars.opt-account-source-commitment\0");
    for value in [request_fingerprint, strat_fingerprint, return_fingerprint] {
        push_str(&mut hash, value);
    }
    hash.update(research_cutoff_micros.to_be_bytes());
    for value in [
        research_scope_id,
        calendar_fingerprint,
        return_dataset_name,
        source_name,
        source_configuration_fingerprint,
    ] {
        push_str(&mut hash, value);
    }
    finish(hash)
}

fn exact_opt_dependency_edges(
    preparation: &OptPreparation,
    problem: &OptProblemArtifact,
    weight: &OptWeightArtifact,
    evidence: &OptSolveEvidence,
    comparison: &OptCmpReport,
    book: &Book,
    account_source_commitment: Option<&str>,
) -> Vec<OptDependencyEdge> {
    let solve_evidence_fingerprint = evidence.deterministic_fingerprint();
    let mut edges = vec![
        ("preparation", preparation.id.clone()),
        ("strat", preparation.strat_fingerprint.clone()),
        ("universe", preparation.universe_fingerprint.clone()),
        ("membership", preparation.membership_fingerprint.clone()),
        ("benchmark", preparation.benchmark_fingerprint.clone()),
        ("returns", preparation.return_fingerprint.clone()),
        ("covariance", preparation.covariance_fingerprint.clone()),
        ("styles", preparation.style_fingerprint.clone()),
        ("problem", problem.problem_fingerprint().to_string()),
        ("weights", weight.id.as_str().to_string()),
        ("solve-evidence", solve_evidence_fingerprint),
        (
            "comparison",
            comparison.deterministic_fingerprint().to_string(),
        ),
        ("book", book.fingerprint().to_string()),
    ]
    .into_iter()
    .map(|(role, owner_id)| OptDependencyEdge {
        role: role.to_string(),
        owner_id,
    })
    .collect::<Vec<_>>();
    for (index, endpoint) in preparation.style_owners.iter().enumerate() {
        edges.push(OptDependencyEdge {
            role: format!("style-release-{index}"),
            owner_id: endpoint.release_id.as_str().to_string(),
        });
        edges.push(OptDependencyEdge {
            role: format!("style-value-{index}"),
            owner_id: endpoint.value_id.as_str().to_string(),
        });
        edges.push(OptDependencyEdge {
            role: format!("style-value-content-{index}"),
            owner_id: endpoint.value_content_id.as_str().to_string(),
        });
    }
    if let Some(previous) = preparation.request.previous_run.as_ref() {
        edges.push(OptDependencyEdge {
            role: "previous-run".into(),
            owner_id: previous.as_str().to_string(),
        });
    }
    if let Some(commitment) = account_source_commitment {
        edges.push(OptDependencyEdge {
            role: "account-source".into(),
            owner_id: commitment.to_string(),
        });
    }
    edges
}

fn opt_run_id_from_endpoints(
    preparation: &OptPreparation,
    problem: &OptProblemArtifact,
    weight: &OptWeightArtifact,
    evidence: &OptSolveEvidence,
    comparison: &OptCmpReport,
    book: &Book,
    account_source_commitment: Option<&str>,
) -> Result<OptRunId, LabError> {
    let mut identity = Sha256::new();
    identity.update(b"alfars.opt-run\0");
    for value in [
        preparation.id.as_str(),
        preparation.request_fingerprint.as_str(),
        problem.problem_fingerprint(),
        evidence.deterministic_fingerprint().as_str(),
        weight.id.as_str(),
        comparison.deterministic_fingerprint(),
        book.fingerprint(),
    ] {
        push_str(&mut identity, value);
    }
    if let Some(commitment) = account_source_commitment {
        push_str(&mut identity, commitment);
    }
    OptRunId::parse(&finish(identity))
        .map_err(|e| LabError::Internal(format!("SHA-256 OptRunId invalid: {e}")))
}

fn committed_opt_json_error(context: &'static str, error: impl std::fmt::Display) -> LabError {
    LabError::ResourceLimit {
        detail: format!("committed Opt {context}: {error}"),
    }
}

fn decode_committed_opt_owner_bytes<T>(
    bytes: Cow<'_, [u8]>,
    expected_format: &str,
    artifact_cap: usize,
    budget_remaining: usize,
) -> Result<(T, usize, usize), LabError>
where
    T: serde::de::DeserializeOwned + Serialize,
{
    let encoded_len = bytes.len();
    if encoded_len > artifact_cap {
        return Err(LabError::ResourceLimit {
            detail: format!(
                "committed Opt owner requires {encoded_len} bytes above the {artifact_cap}-byte artifact cap",
            ),
        });
    }
    if encoded_len > budget_remaining {
        return Err(LabError::ResourceLimit {
            detail: format!(
                "committed Opt owner requires {encoded_len} bytes above the {budget_remaining}-byte task budget",
            ),
        });
    }
    let envelope: OptOwnerEnvelope<T> = deserialize_json_bounded(
        bytes.as_ref(),
        JsonLimits {
            max_input_bytes: artifact_cap.min(budget_remaining),
            max_depth: 128,
        },
    )
    .map_err(|error| match error {
        JsonError::InputTooLarge { .. } | JsonError::DepthLimitExceeded { .. } => {
            committed_opt_json_error("bounded JSON preflight", error)
        }
        JsonError::DuplicateKey { .. } | JsonError::InvalidJson(_) => LabError::UnsupportedFormat {
            found: "non-JSON-or-legacy".into(),
        },
    })?;
    if envelope.format != expected_format || envelope.version != OWNER_CODEC_VERSION {
        return Err(LabError::UnsupportedFormat {
            found: format!("{}@{}", envelope.format, envelope.version),
        });
    }
    let logical_live = canonical_json_exact_len(&envelope.payload)
        .map_err(|error| committed_opt_json_error("decoded-owner accounting failed", error))?;
    if logical_live > budget_remaining {
        return Err(LabError::ResourceLimit {
            detail: format!(
                "committed Opt decoded owner requires {logical_live} bytes above the {budget_remaining}-byte task budget",
            ),
        });
    }
    Ok((envelope.payload, logical_live, encoded_len))
}

pub struct CommittedOptAccountProjection {
    pub run: OptRunRecord,
    pub strat_fingerprint: String,
    pub source_commitment: String,
    pub research_scope_id: String,
    pub calendar_fingerprint: String,
    pub return_dataset_name: String,
    pub research_cutoff_micros: u64,
    pub source_name: String,
    pub source_configuration_fingerprint: String,
    /// Exact logical peak above the caller-retained baseline while reopening
    /// the complete immutable Opt endpoint set.
    pub replay_phase_bytes: usize,
}

/// One fully validated immutable Opt owner node.
///
/// Previous Opt runs and the referenced Strat are deliberately not retained
/// here. The shared walker validates them iteratively and drops each node
/// before advancing, while the bundle layer uses this one-node view to derive
/// its exact materialized endpoints and semantic leaves.
pub(crate) struct CommittedOptNodeProjection {
    pub(crate) run: OptRunRecord,
    pub(crate) preparation: OptPreparation,
    pub(crate) problem: OptProblemArtifact,
    pub(crate) weight: OptWeightArtifact,
    pub(crate) evidence: OptSolveEvidence,
    pub(crate) comparison: OptCmpReport,
    pub(crate) book: Book,
    pub(crate) account_source: Option<OptAccountSourceBinding>,
}

impl CommittedOptNodeProjection {
    pub(crate) fn visit_materialized_endpoints(
        &self,
        mut visit: impl FnMut(&'static str, &str, &'static str),
    ) {
        visit(OPT_RUN_KEY_PREFIX, self.run.id.as_str(), RUN_CODEC);
        if self.account_source.is_some() {
            visit(
                OPT_ACCOUNT_SOURCE_KEY_PREFIX,
                self.run.id.as_str(),
                ACCOUNT_SOURCE_CODEC,
            );
        }
        visit(
            OPT_PREPARATION_KEY_PREFIX,
            &self.preparation.id,
            PREPARATION_CODEC,
        );
        visit(
            OPT_PROBLEM_KEY_PREFIX,
            self.problem.problem_fingerprint(),
            PROBLEM_CODEC,
        );
        visit(OPT_WEIGHT_KEY_PREFIX, self.weight.id.as_str(), WEIGHT_CODEC);
        visit(
            OPT_EVIDENCE_KEY_PREFIX,
            self.evidence.deterministic_fingerprint().as_str(),
            EVIDENCE_CODEC,
        );
        visit(
            OPT_COMPARISON_KEY_PREFIX,
            self.comparison.deterministic_fingerprint(),
            COMPARISON_CODEC,
        );
        visit(OPT_BOOK_KEY_PREFIX, self.book.fingerprint(), BOOK_CODEC);
    }
}

pub(crate) struct CommittedOptNode {
    pub(crate) projection: CommittedOptNodeProjection,
    pub(crate) live_bytes: usize,
    pub(crate) phase_peak_bytes: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CommittedOptFrameState {
    Enter,
    Exit,
}

struct CommittedOptFrame {
    id: String,
    depth: usize,
    state: CommittedOptFrameState,
}

struct CommittedOptWalk {
    root: CommittedOptNodeProjection,
    replay_phase_bytes: usize,
}

fn try_copy_committed_opt_id(value: &str, detail: &'static str) -> Result<String, LabError> {
    let mut output = String::new();
    output
        .try_reserve_exact(value.len())
        .map_err(|_| LabError::ResourceLimit {
            detail: detail.into(),
        })?;
    output.push_str(value);
    Ok(output)
}

fn parse_owned_committed_opt_id(value: String) -> Result<OptRunId, LabError> {
    if value.len() != 64
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err(LabError::Internal(
            "committed Opt work id is not lowercase SHA-256".into(),
        ));
    }
    OptRunId::deserialize(serde::de::value::StringDeserializer::<
        serde::de::value::Error,
    >::new(value))
    .map_err(|_| LabError::Internal("committed Opt owned work id decode failed".into()))
}

fn committed_opt_walk_live_bytes(
    work: &Vec<CommittedOptFrame>,
    visiting: &Vec<String>,
    visited: &Vec<String>,
    root_live_bytes: usize,
) -> Result<usize, LabError> {
    fn vec_capacity_bytes<T>(values: &Vec<T>) -> Result<usize, LabError> {
        values
            .capacity()
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| LabError::ResourceLimit {
                detail: "committed Opt traversal carrier capacity overflow".into(),
            })
    }
    let frame_strings = work.iter().try_fold(0usize, |total, frame| {
        total
            .checked_add(frame.id.capacity())
            .ok_or_else(|| LabError::ResourceLimit {
                detail: "committed Opt work id capacity overflow".into(),
            })
    })?;
    let visiting_strings = visiting.iter().try_fold(0usize, |total, value| {
        total
            .checked_add(value.capacity())
            .ok_or_else(|| LabError::ResourceLimit {
                detail: "committed Opt visiting id capacity overflow".into(),
            })
    })?;
    let visited_strings = visited.iter().try_fold(0usize, |total, value| {
        total
            .checked_add(value.capacity())
            .ok_or_else(|| LabError::ResourceLimit {
                detail: "committed Opt visited id capacity overflow".into(),
            })
    })?;
    std::mem::size_of::<Vec<CommittedOptFrame>>()
        .checked_add(std::mem::size_of::<Vec<String>>() * 2)
        .and_then(|bytes| bytes.checked_add(vec_capacity_bytes(work).ok()?))
        .and_then(|bytes| bytes.checked_add(vec_capacity_bytes(visiting).ok()?))
        .and_then(|bytes| bytes.checked_add(vec_capacity_bytes(visited).ok()?))
        .and_then(|bytes| bytes.checked_add(frame_strings))
        .and_then(|bytes| bytes.checked_add(visiting_strings))
        .and_then(|bytes| bytes.checked_add(visited_strings))
        .and_then(|bytes| bytes.checked_add(root_live_bytes))
        .ok_or_else(|| LabError::ResourceLimit {
            detail: "committed Opt traversal live-byte overflow".into(),
        })
}

#[allow(
    clippy::too_many_arguments,
    reason = "Legacy committed Opt DFS stack push checks memory budget alongside frame state"
)]
fn push_committed_opt_frame_owned_checked(
    work: &mut Vec<CommittedOptFrame>,
    id: String,
    depth: usize,
    state: CommittedOptFrameState,
    max_depth: usize,
    task_cap: usize,
    retained_baseline_bytes: usize,
    visiting: &Vec<String>,
    visited: &Vec<String>,
    root_live_bytes: usize,
) -> Result<(), LabError> {
    if depth > max_depth {
        return Err(LabError::ResourceLimit {
            detail: "committed Opt dependency depth exceeds the task-derived maximum".into(),
        });
    }
    work.try_reserve_exact(1)
        .map_err(|_| LabError::ResourceLimit {
            detail: "committed Opt work-frame allocation failed".into(),
        })?;
    let live = committed_opt_walk_live_bytes(work, visiting, visited, root_live_bytes)?
        .checked_add(id.capacity())
        .ok_or_else(|| LabError::ResourceLimit {
            detail: "committed Opt prospective work id capacity overflow".into(),
        })?;
    let total =
        retained_baseline_bytes
            .checked_add(live)
            .ok_or_else(|| LabError::ResourceLimit {
                detail: "committed Opt frame admission overflow".into(),
            })?;
    if total > task_cap {
        return Err(LabError::ResourceLimit {
            detail: "committed Opt frame admission exceeds the task cap".into(),
        });
    }
    work.push(CommittedOptFrame { id, depth, state });
    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    reason = "Legacy committed Opt DFS visiting-set insertion tracks explicit memory budget accounting"
)]
fn push_committed_opt_visiting_checked(
    work: &Vec<CommittedOptFrame>,
    visiting: &mut Vec<String>,
    visited: &Vec<String>,
    value: String,
    task_cap: usize,
    retained_baseline_bytes: usize,
    root_live_bytes: usize,
    additional_local_bytes: usize,
) -> Result<(), LabError> {
    visiting
        .try_reserve_exact(1)
        .map_err(|_| LabError::ResourceLimit {
            detail: "committed Opt visiting-set allocation failed".into(),
        })?;
    let prospective = committed_opt_walk_live_bytes(work, visiting, visited, root_live_bytes)?
        .checked_add(value.capacity())
        .and_then(|bytes| bytes.checked_add(additional_local_bytes))
        .and_then(|bytes| bytes.checked_add(retained_baseline_bytes))
        .ok_or_else(|| LabError::ResourceLimit {
            detail: "committed Opt visiting-set admission overflow".into(),
        })?;
    if prospective > task_cap {
        return Err(LabError::ResourceLimit {
            detail: "committed Opt visiting-set admission exceeds the task cap".into(),
        });
    }
    visiting.push(value);
    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    reason = "Legacy committed Opt DFS visited-set insertion tracks explicit memory budget accounting"
)]
fn push_committed_opt_visited_checked(
    work: &Vec<CommittedOptFrame>,
    visiting: &Vec<String>,
    visited: &mut Vec<String>,
    value: String,
    task_cap: usize,
    retained_baseline_bytes: usize,
    root_live_bytes: usize,
) -> Result<(), LabError> {
    visited
        .try_reserve_exact(1)
        .map_err(|_| LabError::ResourceLimit {
            detail: "committed Opt visited-set allocation failed".into(),
        })?;
    let prospective = committed_opt_walk_live_bytes(work, visiting, visited, root_live_bytes)?
        .checked_add(value.capacity())
        .and_then(|bytes| bytes.checked_add(retained_baseline_bytes))
        .ok_or_else(|| LabError::ResourceLimit {
            detail: "committed Opt visited-set admission overflow".into(),
        })?;
    if prospective > task_cap {
        return Err(LabError::ResourceLimit {
            detail: "committed Opt visited-set admission exceeds the task cap".into(),
        });
    }
    visited.push(value);
    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    reason = "Legacy committed Opt DFS frame construction passes bounded traversal accumulators explicitly"
)]
fn push_committed_opt_frame(
    work: &mut Vec<CommittedOptFrame>,
    id: &str,
    depth: usize,
    state: CommittedOptFrameState,
    max_depth: usize,
    task_cap: usize,
    retained_baseline_bytes: usize,
    visiting: &Vec<String>,
    visited: &Vec<String>,
    root_live_bytes: usize,
) -> Result<(), LabError> {
    let id = try_copy_committed_opt_id(id, "committed Opt work id allocation failed")?;
    push_committed_opt_frame_owned_checked(
        work,
        id,
        depth,
        state,
        max_depth,
        task_cap,
        retained_baseline_bytes,
        visiting,
        visited,
        root_live_bytes,
    )
}

pub(crate) struct CommittedOptVisit {
    pub(crate) previous: Option<String>,
    /// Long-lived visitor output retained while subsequent nodes are visited.
    pub(crate) retained_root_bytes: usize,
}

impl CommittedOptVisit {
    pub(crate) fn from_previous(
        previous: Option<&OptRunId>,
        retained_root_bytes: usize,
        maximum_copy_bytes: usize,
    ) -> Result<Self, LabError> {
        let previous = previous
            .map(|previous| {
                if previous.as_str().len() > maximum_copy_bytes {
                    return Err(LabError::ResourceLimit {
                        detail: "committed Opt previous id exceeds its remaining task budget"
                            .into(),
                    });
                }
                let copied = try_copy_committed_opt_id(
                    previous.as_str(),
                    "committed Opt previous id allocation failed",
                )?;
                if copied.capacity() > maximum_copy_bytes {
                    return Err(LabError::ResourceLimit {
                        detail:
                            "committed Opt previous id capacity exceeds its remaining task budget"
                                .into(),
                    });
                }
                Ok(copied)
            })
            .transpose()?;
        Ok(Self {
            previous,
            retained_root_bytes,
        })
    }
}

/// Shared non-recursive previous-Opt graph walk used by committed lookup and
/// by bundle discovery/revalidation over authoritative snapshot bytes.
#[allow(
    clippy::too_many_arguments,
    reason = "shared iterative Opt graph walker threads explicit depth and memory caps"
)]
pub(crate) fn walk_committed_opt_ids<F>(
    root_id: &OptRunId,
    max_depth: usize,
    task_cap: usize,
    retained_baseline_bytes: usize,
    mut visit: F,
) -> Result<(), LabError>
where
    F: FnMut(&OptRunId, usize, usize) -> Result<CommittedOptVisit, LabError>,
{
    if task_cap == 0 || retained_baseline_bytes > task_cap {
        return Err(LabError::ResourceLimit {
            detail: "committed Opt id walk received invalid resource bounds".into(),
        });
    }
    let mut work = Vec::new();
    let mut visiting: Vec<String> = Vec::new();
    let mut visited: Vec<String> = Vec::new();
    push_committed_opt_frame(
        &mut work,
        root_id.as_str(),
        0,
        CommittedOptFrameState::Enter,
        max_depth,
        task_cap,
        retained_baseline_bytes,
        &visiting,
        &visited,
        0,
    )?;
    let mut retained_root_bytes = 0usize;

    while let Some(frame) = work.pop() {
        match frame.state {
            CommittedOptFrameState::Exit => {
                let position = visiting
                    .iter()
                    .position(|candidate| candidate == &frame.id)
                    .ok_or_else(|| {
                        LabError::Internal("committed Opt DFS exit lacks its visiting owner".into())
                    })?;
                let completed = visiting.remove(position);
                drop(frame.id);
                if !visited.iter().any(|candidate| candidate == &completed) {
                    push_committed_opt_visited_checked(
                        &work,
                        &visiting,
                        &mut visited,
                        completed,
                        task_cap,
                        retained_baseline_bytes,
                        retained_root_bytes,
                    )?;
                }
            }
            CommittedOptFrameState::Enter => {
                if visited.iter().any(|candidate| candidate == &frame.id) {
                    continue;
                }
                if visiting.iter().any(|candidate| candidate == &frame.id) {
                    return Err(LabError::Internal(
                        "Opt previous-run dependency cycle detected".into(),
                    ));
                }
                let parsed_storage = try_copy_committed_opt_id(
                    &frame.id,
                    "committed Opt parsed id allocation failed",
                )?;
                let parsed_capacity = parsed_storage.capacity();
                let parsed = parse_owned_committed_opt_id(parsed_storage)?;
                let visiting_id = try_copy_committed_opt_id(
                    &frame.id,
                    "committed Opt visiting id allocation failed",
                )?;
                let local_id_bytes = frame
                    .id
                    .capacity()
                    .checked_add(parsed_capacity)
                    .and_then(|bytes| bytes.checked_add(std::mem::size_of::<OptRunId>()))
                    .ok_or_else(|| LabError::ResourceLimit {
                        detail: "committed Opt local id admission overflow".into(),
                    })?;
                push_committed_opt_visiting_checked(
                    &work,
                    &mut visiting,
                    &visited,
                    visiting_id,
                    task_cap,
                    retained_baseline_bytes,
                    retained_root_bytes,
                    local_id_bytes,
                )?;
                let callback_baseline = retained_baseline_bytes
                    .checked_add(parsed_capacity)
                    .and_then(|bytes| bytes.checked_add(std::mem::size_of::<OptRunId>()))
                    .ok_or_else(|| LabError::ResourceLimit {
                        detail: "committed Opt callback baseline overflow".into(),
                    })?;
                push_committed_opt_frame_owned_checked(
                    &mut work,
                    frame.id,
                    frame.depth,
                    CommittedOptFrameState::Exit,
                    max_depth,
                    task_cap,
                    callback_baseline,
                    &visiting,
                    &visited,
                    retained_root_bytes,
                )?;

                let walk_live =
                    committed_opt_walk_live_bytes(&work, &visiting, &visited, retained_root_bytes)?;
                let node_baseline = retained_baseline_bytes
                    .checked_add(walk_live)
                    .and_then(|bytes| {
                        bytes.checked_add(std::mem::size_of::<OptRunId>() + parsed_capacity)
                    })
                    .ok_or_else(|| LabError::ResourceLimit {
                        detail: "committed Opt traversal retained-byte overflow".into(),
                    })?;
                if node_baseline > task_cap {
                    return Err(LabError::ResourceLimit {
                        detail: "committed Opt traversal exceeds the task cap before owner load"
                            .into(),
                    });
                }
                let outcome = visit(&parsed, frame.depth, node_baseline)?;
                drop(parsed);
                retained_root_bytes = outcome.retained_root_bytes;
                if let Some(previous) = outcome.previous {
                    let next_depth =
                        frame
                            .depth
                            .checked_add(1)
                            .ok_or_else(|| LabError::ResourceLimit {
                                detail: "committed Opt dependency depth overflow".into(),
                            })?;
                    push_committed_opt_frame_owned_checked(
                        &mut work,
                        previous,
                        next_depth,
                        CommittedOptFrameState::Enter,
                        max_depth,
                        task_cap,
                        retained_baseline_bytes,
                        &visiting,
                        &visited,
                        retained_root_bytes,
                    )?;
                }
            }
        }
    }
    Ok(())
}

fn load_committed_opt_node(
    lab: &AlfarsLab,
    id: &OptRunId,
    artifact_cap: usize,
    task_cap: usize,
    retained_baseline_bytes: usize,
    require_account_source: bool,
) -> Result<CommittedOptNode, LabError> {
    if artifact_cap == 0 || task_cap == 0 || retained_baseline_bytes > task_cap {
        return Err(LabError::ResourceLimit {
            detail: "committed Opt node received invalid resource bounds".into(),
        });
    }
    let available_task_budget = task_cap - retained_baseline_bytes;
    decode_committed_opt_node_from_source(
        id,
        artifact_cap,
        available_task_budget,
        require_account_source,
        |key, maximum_bytes| {
            lab.checkpoint_store()
                .load_bounded(&Checkpoint::new(key), maximum_bytes)
                .map(Cow::Owned)
                .map_err(|error| {
                    AlfarsLab::map_persistence_error(error, |error| match error {
                        alfars_persistence::PersistenceError::LimitExceeded(detail) => {
                            LabError::ResourceLimit { detail }
                        }
                        other => {
                            LabError::Internal(format!("Opt owner bounded load failed: {other}"))
                        }
                    })
                })
        },
    )
}

/// Decode and validate one immutable Opt node from caller-provided exact
/// checkpoint bytes. The caller can borrow from an authoritative batch
/// snapshot; normal committed lookup supplies owned bounded loads.
pub(crate) fn decode_committed_opt_node_from_source<'a, F>(
    id: &OptRunId,
    artifact_cap: usize,
    task_budget: usize,
    require_account_source: bool,
    mut source: F,
) -> Result<CommittedOptNode, LabError>
where
    F: FnMut(&str, usize) -> Result<Cow<'a, [u8]>, LabError>,
{
    if artifact_cap == 0 || task_budget == 0 {
        return Err(LabError::ResourceLimit {
            detail: "committed Opt decoder received invalid resource bounds".into(),
        });
    }
    let mut live_bytes = 0usize;
    let mut phase_peak_bytes = 0usize;
    macro_rules! load_endpoint {
        ($owner:ty, $key:expr, $codec:expr, $label:literal) => {{
            let key = $key;
            let available =
                task_budget
                    .checked_sub(live_bytes)
                    .ok_or_else(|| LabError::ResourceLimit {
                        detail: concat!("committed Opt ", $label, " has no task budget").into(),
                    })?;
            let bytes = source(&key, artifact_cap.min(available))?;
            let (owner, owner_live, encoded_len): ($owner, _, _) =
                decode_committed_opt_owner_bytes(bytes, $codec, artifact_cap, available)?;
            let step_peak = live_bytes
                .checked_add(encoded_len.max(owner_live))
                .ok_or_else(|| LabError::ResourceLimit {
                    detail: concat!("committed Opt ", $label, " peak overflow").into(),
                })?;
            phase_peak_bytes = phase_peak_bytes.max(step_peak);
            live_bytes =
                live_bytes
                    .checked_add(owner_live)
                    .ok_or_else(|| LabError::ResourceLimit {
                        detail: concat!("committed Opt ", $label, " live overflow").into(),
                    })?;
            owner
        }};
    }

    let run = load_endpoint!(
        OptRunRecord,
        format!("{OPT_RUN_KEY_PREFIX}{}", id.as_str()),
        RUN_CODEC,
        "run"
    );
    if &run.id != id {
        return Err(LabError::Internal("OptRun key/format mismatch".into()));
    }

    let mut account_edges = run
        .dependency_edges
        .iter()
        .filter(|edge| edge.role == "account-source");
    let account_edge = account_edges.next();
    if account_edges.next().is_some() {
        return Err(LabError::Internal(
            "OptRun declares multiple account-source edges".into(),
        ));
    }
    if require_account_source && account_edge.is_none() {
        return Err(LabError::Internal(
            "T3 committed OptRun lacks its account-source binding".into(),
        ));
    }
    let account_source = account_edge
        .map(|edge| {
            let owner = load_endpoint!(
                OptAccountSourceBinding,
                format!("{OPT_ACCOUNT_SOURCE_KEY_PREFIX}{}", id.as_str()),
                ACCOUNT_SOURCE_CODEC,
                "account-source binding"
            );
            owner.validate_owner(&run)?;
            if owner.source_commitment != edge.owner_id {
                return Err(LabError::Internal(
                    "Opt account-source edge differs from its owner commitment".into(),
                ));
            }
            Ok(owner)
        })
        .transpose()?;

    let problem = load_endpoint!(
        OptProblemArtifact,
        format!("{OPT_PROBLEM_KEY_PREFIX}{}", run.problem_fingerprint),
        PROBLEM_CODEC,
        "problem"
    );
    let weight = load_endpoint!(
        OptWeightArtifact,
        format!("{OPT_WEIGHT_KEY_PREFIX}{}", run.weights_artifact.as_str()),
        WEIGHT_CODEC,
        "weight"
    );
    weight.validate_owner()?;
    let evidence = load_endpoint!(
        OptSolveEvidence,
        format!(
            "{OPT_EVIDENCE_KEY_PREFIX}{}",
            run.solve_evidence_fingerprint
        ),
        EVIDENCE_CODEC,
        "solve evidence"
    );
    let comparison = load_endpoint!(
        OptCmpReport,
        format!(
            "{OPT_COMPARISON_KEY_PREFIX}{}",
            run.comparison.deterministic_fingerprint()
        ),
        COMPARISON_CODEC,
        "comparison"
    );
    let book = load_endpoint!(
        Book,
        format!("{OPT_BOOK_KEY_PREFIX}{}", run.book_fingerprint),
        BOOK_CODEC,
        "Book"
    );
    let preparation = load_endpoint!(
        OptPreparation,
        format!("{OPT_PREPARATION_KEY_PREFIX}{}", run.preparation_id),
        PREPARATION_CODEC,
        "preparation"
    );
    preparation.validate_owner()?;

    let account_commitment = account_source
        .as_ref()
        .map(|binding| binding.source_commitment.as_str());
    if weight.id != run.weights_artifact
        || weight.problem_fingerprint != run.problem_fingerprint
        || weight.asset_keys != run.asset_keys
        || weight.weights != run.weights
        || evidence != run.evidence
        || evidence.deterministic_fingerprint() != run.solve_evidence_fingerprint
        || problem.problem_fingerprint() != run.problem_fingerprint
        || comparison != run.comparison
        || !comparison.validate_owner()
        || book != run.book
        || book.fingerprint() != run.book_fingerprint
        || book
            .validate_verified_metadata(alfars_core::time::MarketTz::AsiaShanghai)
            .is_err()
        || preparation.id != run.preparation_id
        || preparation.request != run.request
        || preparation.request_fingerprint != run.request_fingerprint
        || preparation.strat_fingerprint != run.strat_fingerprint
        || preparation.universe_fingerprint != run.universe_fingerprint
        || preparation.membership_fingerprint != run.membership_fingerprint
        || preparation.benchmark_fingerprint != run.benchmark_fingerprint
        || preparation.return_fingerprint != run.return_fingerprint
        || preparation.covariance_fingerprint != run.covariance_fingerprint
        || preparation.style_fingerprint != run.style_fingerprint
        || preparation.style_owners != run.style_owners
        || run.dependency_edges
            != exact_opt_dependency_edges(
                &preparation,
                &problem,
                &weight,
                &evidence,
                &comparison,
                &book,
                account_commitment,
            )
        || opt_run_id_from_endpoints(
            &preparation,
            &problem,
            &weight,
            &evidence,
            &comparison,
            &book,
            account_commitment,
        )? != run.id
    {
        return Err(LabError::Internal(
            "OptRun committed endpoint set is incomplete or foreign".into(),
        ));
    }

    Ok(CommittedOptNode {
        projection: CommittedOptNodeProjection {
            run,
            preparation,
            problem,
            weight,
            evidence,
            comparison,
            book,
            account_source,
        },
        live_bytes,
        phase_peak_bytes,
    })
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OptPreparation {
    pub(crate) id: String,
    pub(crate) request: OptRunRequest,
    pub(crate) request_fingerprint: String,
    pub(crate) strat_fingerprint: String,
    pub(crate) universe_fingerprint: String,
    pub(crate) membership_fingerprint: String,
    pub(crate) benchmark_fingerprint: String,
    pub(crate) return_fingerprint: String,
    pub(crate) covariance_fingerprint: String,
    pub(crate) style_fingerprint: String,
    pub(crate) style_owners: Vec<OptStyleOwnerEndpoint>,
    pub(crate) resource_plan: OptResourcePlan,
}

impl OptPreparation {
    pub fn id(&self) -> &str {
        &self.id
    }

    pub fn request_fingerprint(&self) -> &str {
        &self.request_fingerprint
    }

    fn computed_id(&self) -> Result<String, LabError> {
        let request_fingerprint = self
            .request
            .deterministic_fingerprint()
            .map_err(|error| opt_error("Opt preparation request identity", error))?;
        if request_fingerprint != self.request_fingerprint
            || self.strat_fingerprint != self.request.strat_fingerprint
        {
            return Err(LabError::Internal(
                "Opt preparation request identity differs from its payload".into(),
            ));
        }
        let mut hash = Sha256::new();
        hash.update(b"alfars.opt-preparation\0");
        for value in [
            self.request_fingerprint.as_str(),
            self.strat_fingerprint.as_str(),
            self.universe_fingerprint.as_str(),
            self.membership_fingerprint.as_str(),
            self.benchmark_fingerprint.as_str(),
            self.return_fingerprint.as_str(),
            self.covariance_fingerprint.as_str(),
            self.style_fingerprint.as_str(),
        ] {
            push_str(&mut hash, value);
        }
        for endpoint in &self.style_owners {
            for value in [
                endpoint.release_id.as_str(),
                endpoint.value_id.as_str(),
                endpoint.value_content_id.as_str(),
                endpoint.factor_value_fingerprint.as_str(),
            ] {
                push_str(&mut hash, value);
            }
        }
        let resource_plan = serde_json::to_vec(&self.resource_plan).map_err(|error| {
            LabError::Internal(format!("Opt resource-plan encode failed: {error}"))
        })?;
        hash.update((resource_plan.len() as u64).to_be_bytes());
        hash.update(resource_plan);
        Ok(finish(hash))
    }

    fn validate_owner(&self) -> Result<(), LabError> {
        if self.computed_id()? != self.id {
            return Err(LabError::Internal(
                "Opt preparation id differs from its complete payload".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OptRunRecord {
    pub(crate) id: OptRunId,
    pub(crate) preparation_id: String,
    pub(crate) request: OptRunRequest,
    pub(crate) request_fingerprint: String,
    pub(crate) strat_fingerprint: String,
    pub(crate) universe_fingerprint: String,
    pub(crate) membership_fingerprint: String,
    pub(crate) benchmark_fingerprint: String,
    pub(crate) return_fingerprint: String,
    pub(crate) covariance_fingerprint: String,
    pub(crate) style_fingerprint: String,
    pub(crate) style_owners: Vec<OptStyleOwnerEndpoint>,
    pub(crate) problem_fingerprint: String,
    pub(crate) solve_evidence_fingerprint: String,
    pub(crate) asset_keys: Vec<u64>,
    pub(crate) weights_artifact: WeightArtifactId,
    pub(crate) weights: Vec<f64>,
    pub(crate) evidence: OptSolveEvidence,
    pub(crate) comparison: OptCmpReport,
    pub(crate) book_fingerprint: String,
    pub(crate) book: Book,
    pub(crate) dependency_edges: Vec<OptDependencyEdge>,
}

impl OptRunRecord {
    pub fn id(&self) -> &OptRunId {
        &self.id
    }
    pub fn request_fingerprint(&self) -> &str {
        &self.request_fingerprint
    }
    pub fn weights_artifact(&self) -> &WeightArtifactId {
        &self.weights_artifact
    }
    pub fn comparison(&self) -> &OptCmpReport {
        &self.comparison
    }
    pub fn book(&self) -> &Book {
        &self.book
    }
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }
    pub fn strat_fingerprint(&self) -> &str {
        &self.strat_fingerprint
    }
}

struct ResolvedOptInputs {
    neutral: NeutralOptInput,
    universe: alfars_data::legacy::research::BenchmarkUniverseSnapshot,
    returns: alfars_data::legacy::research::DailyReturnSnapshot,
    covariance: alfars_risk::CovarianceView,
    styles: alfars_risk::StyleExposureView,
    style_owners: Vec<OptStyleOwnerEndpoint>,
    resource_plan: OptResourcePlan,
    research_cutoff_micros: u64,
    research_scope_id: String,
    calendar_fingerprint: String,
    daily_source: alfars_data::legacy::execution::AccountDailySourceIdentity,
}

struct RecomputedOptSolve {
    output: OptSolveOutput,
    weight: OptWeightArtifact,
}

impl ResolvedOptInputs {
    fn preparation(&self, request: &OptRunRequest) -> Result<OptPreparation, LabError> {
        let request_fingerprint = request
            .deterministic_fingerprint()
            .map_err(|error| opt_error("Opt request identity", error))?;
        let mut hash = Sha256::new();
        hash.update(b"alfars.opt-preparation\0");
        for value in [
            request_fingerprint.as_str(),
            request.strat_fingerprint.as_str(),
            self.universe.fingerprint(),
            self.universe.industries().fingerprint(),
            self.universe.benchmark().fingerprint(),
            self.returns.fingerprint(),
            self.covariance.version.as_str(),
            self.styles.fingerprint(),
        ] {
            push_str(&mut hash, value);
        }
        for endpoint in &self.style_owners {
            for value in [
                endpoint.release_id.as_str(),
                endpoint.value_id.as_str(),
                endpoint.value_content_id.as_str(),
                endpoint.factor_value_fingerprint.as_str(),
            ] {
                push_str(&mut hash, value);
            }
        }
        let resource_plan = serde_json::to_vec(&self.resource_plan).map_err(|error| {
            LabError::Internal(format!("Opt resource-plan encode failed: {error}"))
        })?;
        hash.update((resource_plan.len() as u64).to_be_bytes());
        hash.update(resource_plan);
        Ok(OptPreparation {
            id: finish(hash),
            request: request.clone(),
            request_fingerprint,
            strat_fingerprint: request.strat_fingerprint.clone(),
            universe_fingerprint: self.universe.fingerprint().to_string(),
            membership_fingerprint: self.universe.industries().fingerprint().to_string(),
            benchmark_fingerprint: self.universe.benchmark().fingerprint().to_string(),
            return_fingerprint: self.returns.fingerprint().to_string(),
            covariance_fingerprint: self.covariance.version.clone(),
            style_fingerprint: self.styles.fingerprint().to_string(),
            style_owners: self.style_owners.clone(),
            resource_plan: self.resource_plan.clone(),
        })
    }
}

pub(crate) fn run_opt_task(
    lab: &mut AlfarsLab,
    node_id: &TaskId,
    inputs: &[String],
    outputs: &[String],
) -> Result<TaskOutcome, LabError> {
    lab.run_opt_task_inner(node_id, inputs, outputs)
}

pub(super) fn prepare_opt_impl(
    lab: &mut AlfarsLab,
    request: OptRunRequest,
) -> Result<OptPreparation, LabError> {
    lab.prepare_opt_inner(request)
}

pub(super) fn complete_opt_impl(
    lab: &mut AlfarsLab,
    preparation: &OptPreparation,
) -> Result<OptRunRecord, LabError> {
    lab.complete_opt_inner(preparation)
}

pub(super) fn get_opt_impl(lab: &AlfarsLab, id: &OptRunId) -> Result<OptRunRecord, LabError> {
    lab.get_opt_public_inner(id)
}

pub(super) fn committed_opt_impl(
    lab: &AlfarsLab,
    id: &OptRunId,
    max_artifact_bytes: usize,
    max_task_allocation_bytes: usize,
) -> Result<OptRunRecord, LabError> {
    lab.committed_opt_inner(id, max_artifact_bytes, max_task_allocation_bytes)
}

pub(super) fn get_opt_committed_for_account_impl(
    lab: &AlfarsLab,
    id: &OptRunId,
    artifact_cap: usize,
    task_cap: usize,
    retained_baseline_bytes: usize,
) -> Result<CommittedOptAccountProjection, LabError> {
    lab.get_opt_committed_for_account_inner(id, artifact_cap, task_cap, retained_baseline_bytes)
}

pub(super) fn get_opt_comparison_impl(
    lab: &AlfarsLab,
    fingerprint: &str,
) -> Result<OptCmpReport, LabError> {
    lab.get_opt_comparison_inner(fingerprint)
}

trait OptRunInternalExt {
    fn run_opt_task_inner(
        &mut self,
        node_id: &TaskId,
        inputs: &[String],
        outputs: &[String],
    ) -> Result<TaskOutcome, LabError>;
    fn resolve_opt_inputs(&self, request: &OptRunRequest) -> Result<ResolvedOptInputs, LabError>;
    fn resolve_opt_inputs_with_visibility(
        &self,
        request: &OptRunRequest,
        ctx: &VisibilityCtx,
    ) -> Result<ResolvedOptInputs, LabError>;
    fn prepare_opt_inner(&mut self, request: OptRunRequest) -> Result<OptPreparation, LabError>;
    fn recompute_opt_solve(
        &self,
        preparation: &OptPreparation,
        resolved: &ResolvedOptInputs,
        previous_record: Option<&OptRunRecord>,
    ) -> Result<RecomputedOptSolve, LabError>;
    fn derive_opt_comparison_book_id(
        &self,
        preparation: &OptPreparation,
        resolved: &ResolvedOptInputs,
        problem: &OptProblemArtifact,
        weight: &OptWeightArtifact,
        evidence: &OptSolveEvidence,
        cutoff: alfars_core::time::Timestamp,
    ) -> Result<(OptCmpReport, Book), LabError>;
    fn complete_opt_inner(
        &mut self,
        preparation: &OptPreparation,
    ) -> Result<OptRunRecord, LabError>;
    fn get_opt_public_inner(&self, id: &OptRunId) -> Result<OptRunRecord, LabError>;
    fn committed_opt_inner(
        &self,
        id: &OptRunId,
        max_artifact_bytes: usize,
        max_task_allocation_bytes: usize,
    ) -> Result<OptRunRecord, LabError>;
    fn get_opt_committed_for_account_inner(
        &self,
        id: &OptRunId,
        artifact_cap: usize,
        task_cap: usize,
        retained_baseline_bytes: usize,
    ) -> Result<CommittedOptAccountProjection, LabError>;
    fn walk_committed_opt(
        &self,
        root_id: &OptRunId,
        artifact_cap: usize,
        task_cap: usize,
        retained_baseline_bytes: usize,
        require_root_account_source: bool,
    ) -> Result<CommittedOptWalk, LabError>;
    fn get_opt_inner(
        &self,
        id: &OptRunId,
        visited: &mut std::collections::BTreeSet<String>,
        cutoff: alfars_core::time::Timestamp,
    ) -> Result<OptRunRecord, LabError>;
    fn get_opt_comparison_inner(&self, fingerprint: &str) -> Result<OptCmpReport, LabError>;
}

impl OptRunInternalExt for AlfarsLab {
    fn run_opt_task_inner(
        &mut self,
        node_id: &TaskId,
        inputs: &[String],
        outputs: &[String],
    ) -> Result<TaskOutcome, LabError> {
        if inputs.len() != 1 {
            return Err(LabError::Internal(
                "typed neutral BookRun requires exactly one OptRunRequest".into(),
            ));
        }
        let request: OptRunRequest = serde_json::from_str(&inputs[0])
            .map_err(|error| LabError::Internal(format!("Opt request decode failed: {error}")))?;
        let fingerprint = request
            .deterministic_fingerprint()
            .map_err(|error| opt_error("Opt request identity", error))?;
        validate_opt_task_identity(node_id, outputs, &fingerprint)?;
        let preparation = self.prepare_opt_inner(request)?;
        let run = self.complete_opt_inner(&preparation)?;
        Ok(TaskOutcome {
            artifacts: vec![format!("opt:{}", run.id().as_str())],
            audit_ids: Vec::new(),
        })
    }

    fn resolve_opt_inputs(&self, request: &OptRunRequest) -> Result<ResolvedOptInputs, LabError> {
        let research = self.research_ctx().ok_or_else(|| LabError::Lookahead {
            detail: "prepare_opt requires a research cutoff".into(),
        })?;
        self.resolve_opt_inputs_with_visibility(request, &VisibilityCtx::Research(research))
    }

    fn resolve_opt_inputs_with_visibility(
        &self,
        request: &OptRunRequest,
        ctx: &VisibilityCtx,
    ) -> Result<ResolvedOptInputs, LabError> {
        request
            .validate()
            .map_err(|error| opt_error("Opt request", error))?;
        let research_cutoff_micros = match ctx {
            VisibilityCtx::Research(research) => match research.cutoff() {
                ResearchCutoff::Instant(instant) => instant.micros(),
                ResearchCutoff::Date(_) => {
                    return Err(LabError::Lookahead {
                        detail: "Opt/T3 source identity requires an exact instant cutoff".into(),
                    });
                }
            },
            _ => {
                return Err(LabError::Lookahead {
                    detail: "Opt source identity is research-lane only".into(),
                });
            }
        };
        let record = self.get_strat(&request.strat_fingerprint)?;
        let strat_snapshot = self.strat_input_snapshot(&record)?;
        let profile = warehouse_state(self)
            .and_then(|s| s.factor_research_profile.as_ref())
            .ok_or_else(|| {
                LabError::Internal("Opt requires the committed factor research profile".into())
            })?;
        if profile.universe != request.universe_name || profile.market != "CN" {
            return Err(LabError::Internal(
                "Opt universe/market differs from the committed Strat factor scope".into(),
            ));
        }
        let definitions = load_universes_from_store(self.checkpoint_store())?;
        let definition = definitions
            .get(&request.universe_name)
            .ok_or_else(|| LabError::Universe {
                detail: format!("universe {:?} is not defined", request.universe_name),
            })?
            .clone();
        drop(definitions);
        let data = self.data_env_ref().ok_or_else(|| {
            LabError::Internal("prepare_opt requires the configured Data environment".into())
        })?;
        let daily_source = data
            .env
            .account_daily_source_identity(&request.return_dataset_name)
            .map_err(|error| opt_error("Opt daily-source identity", error))?;
        let dataset = data
            .env
            .datasets
            .iter()
            .find(|(name, _)| name == &request.return_dataset_name)
            .map(|(_, handle)| *handle)
            .ok_or_else(|| {
                LabError::Internal(format!(
                    "return dataset {:?} is not registered",
                    request.return_dataset_name
                ))
            })?;
        let root = std::path::PathBuf::from(&daily_source.root);
        let lake = UniverseLake::from_root(root);
        let selection = lake.resolve_selection(&definition).map_err(universe_err)?;
        let universe = lake
            .benchmark_universe(&data.pool, ctx, &selection, request.rebalance_at)
            .map_err(universe_err)?;
        drop(selection);
        drop(definition);
        drop(lake);
        let returns = data
            .pool
            .daily_simple_returns(
                ctx,
                &dataset,
                &universe,
                request.rebalance_at,
                request.covariance.lookback_sessions,
                request.covariance.minimum_observations,
            )
            .map_err(|error| opt_error("daily return owner", error))?;
        let store = warehouse_state(self)
            .and_then(|s| s.factor_warehouse.as_ref())
            .ok_or_else(|| {
                LabError::Internal("prepare_opt requires the committed factor warehouse".into())
            })?;
        let n = universe.benchmark().asset_keys().len();
        let k = request.style_set.dimensions.len();
        let expected_axis = universe.benchmark().asset_keys();
        let style_date =
            alfars_data::legacy::research::universe::shanghai_trading_date(request.rebalance_at)
                .map_err(universe_err)?;
        let empty_registry = empty_factor_registry();
        let registry = factor_registry_ref(self).unwrap_or(&empty_registry);
        let mut replayed_factors = Vec::with_capacity(k);
        for declaration in &request.style_set.dimensions {
            let replayed =
                factor_warehouse::replay_strat_factor(store, registry, &declaration.release_id)?;
            if replayed.research_scope_id != strat_snapshot.research_scope_id
                || replayed.calendar_fingerprint != strat_snapshot.calendar_fingerprint
            {
                return Err(LabError::Internal(format!(
                    "style {:?} scope/calendar differs from the immutable Strat input",
                    declaration.name
                )));
            }
            if replayed.panel.instruments.len() != expected_axis.len()
                || !replayed
                    .panel
                    .instruments
                    .iter()
                    .copied()
                    .map(alfars_core::ids::InstrumentId::as_u64)
                    .eq(expected_axis.iter().copied())
            {
                return Err(LabError::Internal(format!(
                    "style {:?} asset axis differs from the exact benchmark/Strat axis",
                    declaration.name
                )));
            }
            replayed
                .panel
                .dates
                .iter()
                .position(|date| *date == style_date)
                .ok_or_else(|| {
                    LabError::Internal(format!(
                        "style {:?} has no value row on the rebalance date",
                        declaration.name
                    ))
                })?;
            replayed_factors.push(replayed);
        }

        let mut source_owner_bytes = logical_json_bytes(&record)?;
        source_owner_bytes =
            checked_owner_bytes(source_owner_bytes, logical_json_bytes(&strat_snapshot)?)?;
        source_owner_bytes = checked_owner_bytes(
            source_owner_bytes,
            universe
                .logical_owner_bytes()
                .map_err(|error| opt_error("benchmark universe logical size", error))?,
        )?;
        source_owner_bytes = checked_owner_bytes(
            source_owner_bytes,
            returns
                .logical_owner_bytes()
                .map_err(|error| opt_error("daily return logical size", error))?,
        )?;
        for replayed in &replayed_factors {
            source_owner_bytes =
                checked_owner_bytes(source_owner_bytes, replayed_style_owner_bytes(replayed)?)?;
        }
        if let Some(previous) = request.previous_run.as_ref() {
            let bytes = self
                .checkpoint_store()
                .load(&Checkpoint::new(format!(
                    "lab.opt.run.{}",
                    previous.as_str()
                )))
                .map_err(|error| opt_checkpoint_error("prior Opt owner load failed", error))?;
            source_owner_bytes = checked_owner_bytes(source_owner_bytes, bytes.len())?;
        }
        let industry_name_bytes = universe
            .industries()
            .industries()
            .iter()
            .try_fold(0usize, |total, value| total.checked_add(value.len()))
            .ok_or_else(|| LabError::ResourceLimit {
                detail: "Opt industry-name byte count overflow".into(),
            })?;
        let group_count = universe
            .industries()
            .industries()
            .iter()
            .enumerate()
            .filter(|(index, value)| !universe.industries().industries()[..*index].contains(value))
            .count();
        let resource_plan = preflight_neutral_resource_plan(
            request,
            n,
            group_count,
            industry_name_bytes,
            OptResourceUsage {
                sessions: returns.dates().len(),
                source_owner_bytes,
            },
        )
        .map_err(|error| opt_error("Opt pre-allocation resource plan", error))?;

        let covariance = ledoit_wolf_from_view(&request.covariance, &returns, request.rebalance_at)
            .map_err(|error| opt_error("Ledoit-Wolf owner", error))?;
        let cells = n.checked_mul(k).ok_or_else(|| LabError::ResourceLimit {
            detail: "style exposure matrix shape overflow".into(),
        })?;
        let mut values = vec![f64::NAN; cells];
        let mut participation = vec![false; cells];
        let mut source_fingerprints = Vec::with_capacity(k);
        let mut style_owners = Vec::with_capacity(k);
        for (dimension, (declaration, replayed)) in request
            .style_set
            .dimensions
            .iter()
            .zip(&replayed_factors)
            .enumerate()
        {
            let row = replayed
                .panel
                .dates
                .iter()
                .position(|date| *date == style_date)
                .ok_or_else(|| {
                    LabError::Internal(format!(
                        "style {:?} missing validated rebalance row",
                        declaration.name
                    ))
                })?;
            for asset in 0..n {
                let source_index = row * n + asset;
                let target_index = asset * k + dimension;
                let value = replayed.panel.values[source_index].ok_or_else(|| {
                    LabError::Internal(format!(
                        "style {:?} is missing benchmark asset {asset} on the rebalance date",
                        declaration.name
                    ))
                })?;
                if replayed.panel.missing[source_index].is_some() || !value.is_finite() {
                    return Err(LabError::Internal(format!(
                        "style {:?} has a missing/nonfinite active benchmark cell",
                        declaration.name
                    )));
                }
                values[target_index] = value;
                participation[target_index] = true;
            }
            style_owners.push(OptStyleOwnerEndpoint {
                release_id: replayed.input.release_id.clone(),
                value_id: replayed.input.value_id.clone(),
                value_content_id: replayed.input.value_content_id.clone(),
                factor_value_fingerprint: replayed.input.factor_value_fingerprint.clone(),
            });
            source_fingerprints.push(replayed.input.factor_value_fingerprint.clone());
        }
        let style_input = StyleExposureInput::from_owner_values(
            style_date,
            expected_axis.to_vec(),
            request
                .style_set
                .dimensions
                .iter()
                .map(|dimension| dimension.name.clone())
                .collect(),
            values,
            participation,
            source_fingerprints,
            request
                .style_set
                .dimensions
                .iter()
                .map(|dimension| dimension.preprocess.clone())
                .collect(),
        )
        .map_err(|error| opt_error("style owner input", error))?;
        let styles = style_exposures(
            style_input,
            request.rebalance_at,
            alfars_core::time::MarketTz::AsiaShanghai,
        )
        .map_err(|error| opt_error("style owner view", error))?;
        record
            .validate()
            .map_err(|error| opt_error("Strat owner validation failed", error))?;
        let neutral = NeutralOptInput::from_signal_ref(
            request,
            record.as_signal_artifact_ref(),
            &record.signal,
        )
        .map_err(|error| opt_error("neutral Strat projection", error))?;
        Ok(ResolvedOptInputs {
            neutral,
            universe,
            returns,
            covariance,
            styles,
            style_owners,
            resource_plan,
            research_cutoff_micros,
            research_scope_id: strat_snapshot.research_scope_id.as_str().to_string(),
            calendar_fingerprint: strat_snapshot.calendar_fingerprint.clone(),
            daily_source,
        })
    }

    fn prepare_opt_inner(&mut self, request: OptRunRequest) -> Result<OptPreparation, LabError> {
        let resolved = self.resolve_opt_inputs(&request)?;
        let preparation = resolved.preparation(&request)?;
        put_exact(
            self,
            format!("lab.opt.preparation.{}", preparation.id),
            PREPARATION_CODEC,
            &preparation,
        )?;
        Ok(preparation)
    }

    fn recompute_opt_solve(
        &self,
        preparation: &OptPreparation,
        resolved: &ResolvedOptInputs,
        previous_record: Option<&OptRunRecord>,
    ) -> Result<RecomputedOptSolve, LabError> {
        if preparation.request.previous_run.as_ref() != previous_record.map(OptRunRecord::id) {
            return Err(LabError::Internal(
                "Opt previous-run owner does not match the request".into(),
            ));
        }
        if let Some(previous) = previous_record {
            require_exact_asset_axis(
                "Opt previous-run",
                &previous.asset_keys,
                resolved.neutral.asset_keys(),
            )?;
        }
        let previous_weights = previous_record.map(OptRunRecord::weights);
        let neutrality = NeutralityInputs {
            industries: resolved.universe.industries(),
            benchmark: resolved.universe.benchmark(),
            styles: &resolved.styles,
        };
        let output = optimize_neutral(
            &resolved.neutral,
            previous_weights,
            &resolved.covariance,
            &neutrality,
            &resolved.resource_plan,
        )
        .map_err(|error| opt_error("neutral Clarabel solve", error))?;
        let weight_id = WeightArtifactId::parse(output.evidence().weight_content_id())
            .map_err(|error| opt_error("weight content id", error))?;
        let weight = OptWeightArtifact {
            id: weight_id,
            problem_fingerprint: output.problem().problem_fingerprint().to_string(),
            asset_keys: output.asset_keys().to_vec(),
            weights: output.weights().to_vec(),
        };
        Ok(RecomputedOptSolve { output, weight })
    }

    fn derive_opt_comparison_book_id(
        &self,
        preparation: &OptPreparation,
        resolved: &ResolvedOptInputs,
        problem: &OptProblemArtifact,
        weight: &OptWeightArtifact,
        evidence: &OptSolveEvidence,
        _cutoff: alfars_core::time::Timestamp,
    ) -> Result<(OptCmpReport, Book), LabError> {
        weight.validate_owner()?;
        if problem.request_fingerprint() != preparation.request_fingerprint
            || problem.problem_fingerprint() != evidence.problem_fingerprint()
            || weight.problem_fingerprint != problem.problem_fingerprint()
            || weight.id.as_str() != evidence.weight_content_id()
            || weight.asset_keys != resolved.neutral.asset_keys()
            || weight.weights.len() != weight.asset_keys.len()
            || weight.weights.iter().any(|value| !value.is_finite())
        {
            return Err(LabError::Internal(
                "Opt immutable problem/weight/evidence endpoints do not exact-join".into(),
            ));
        }
        if resolved.styles.asset_keys().len() != weight.weights.len() {
            return Err(LabError::Internal(
                "Opt comparison failed: Opt comparison owner shapes/tolerance are invalid".into(),
            ));
        }
        let solve_evidence_fp = evidence.deterministic_fingerprint();
        let comparison = verify_opt_neutrality(&OptNeutralityInput {
            weights: &weight.weights,
            benchmark_weights: resolved.universe.benchmark().unit_weights(),
            industries: resolved.universe.industries().industries(),
            style_values: resolved.styles.values(),
            n_styles: resolved.styles.names().len(),
            solve_status: evidence.status(),
            solve_evidence_fingerprint: &solve_evidence_fp,
            weight_artifact_fingerprint: evidence.weight_content_id(),
            tolerance: preparation.request.solver.tolerance,
            max_position: preparation.request.constraints.max_position,
        })
        .map_err(|error| LabError::Internal(format!("Opt comparison failed: {error}")))?;
        let book = Book::verified_metadata(
            preparation.request.rebalance_at,
            weight
                .asset_keys
                .iter()
                .copied()
                .map(alfars_core::ids::InstrumentId::new)
                .collect(),
            NumericalQualityMarkers {
                condition_number: None,
                solve_status: SolveStatus::Converged,
                constraint_violations: Vec::new(),
            },
            &weight.id,
            evidence.signal_fingerprint(),
            alfars_core::time::MarketTz::AsiaShanghai,
        )
        .map_err(|error| opt_error("neutral Book", error))?;
        book.validate_verified_metadata(alfars_core::time::MarketTz::AsiaShanghai)
            .map_err(|error| opt_error("neutral Book owner", error))?;
        Ok((comparison, book))
    }

    fn complete_opt_inner(
        &mut self,
        preparation: &OptPreparation,
    ) -> Result<OptRunRecord, LabError> {
        let persisted: OptPreparation = load_owner(
            self,
            format!("lab.opt.preparation.{}", preparation.id),
            PREPARATION_CODEC,
        )?;
        if &persisted != preparation {
            return Err(LabError::Internal(
                "OptPreparation differs from its immutable checkpoint".into(),
            ));
        }
        let resolved = self.resolve_opt_inputs(&preparation.request)?;
        if resolved.preparation(&preparation.request)? != *preparation {
            return Err(LabError::Internal(
                "Opt source owners changed after preparation".into(),
            ));
        }
        let previous = preparation
            .request
            .previous_run
            .as_ref()
            .map(|id| self.get_opt_public_inner(id))
            .transpose()?;
        let recomputed = self.recompute_opt_solve(preparation, &resolved, previous.as_ref())?;
        let evidence_fingerprint = recomputed.output.evidence().deterministic_fingerprint();
        put_exact(
            self,
            format!(
                "lab.opt.problem.{}",
                recomputed.output.problem().problem_fingerprint()
            ),
            PROBLEM_CODEC,
            recomputed.output.problem(),
        )?;
        put_exact(
            self,
            format!("lab.opt.weight.{}", recomputed.weight.id.as_str()),
            WEIGHT_CODEC,
            &recomputed.weight,
        )?;
        put_exact(
            self,
            format!("lab.opt.evidence.{evidence_fingerprint}"),
            EVIDENCE_CODEC,
            recomputed.output.evidence(),
        )?;
        let problem: OptProblemArtifact = load_owner(
            self,
            format!(
                "lab.opt.problem.{}",
                recomputed.output.problem().problem_fingerprint()
            ),
            PROBLEM_CODEC,
        )?;
        let weight: OptWeightArtifact = load_owner(
            self,
            format!("lab.opt.weight.{}", recomputed.weight.id.as_str()),
            WEIGHT_CODEC,
        )?;
        weight.validate_owner()?;
        let evidence: OptSolveEvidence = load_owner(
            self,
            format!("lab.opt.evidence.{evidence_fingerprint}"),
            EVIDENCE_CODEC,
        )?;
        if problem != *recomputed.output.problem()
            || weight != recomputed.weight
            || evidence != *recomputed.output.evidence()
        {
            return Err(LabError::Internal(
                "Opt persisted problem/weight/evidence changed before Diag".into(),
            ));
        }
        let cutoff = self.epoch_cutoff().ok_or_else(|| LabError::Lookahead {
            detail: "Opt comparison requires a research cutoff".into(),
        })?;
        let account_source_commitment = opt_account_source_commitment(
            &preparation.request_fingerprint,
            &preparation.strat_fingerprint,
            &preparation.return_fingerprint,
            resolved.research_cutoff_micros,
            &resolved.research_scope_id,
            &resolved.calendar_fingerprint,
            &preparation.request.return_dataset_name,
            &resolved.daily_source.source_name,
            &resolved.daily_source.configuration_fingerprint,
        );
        let (comparison, book) = self.derive_opt_comparison_book_id(
            preparation,
            &resolved,
            &problem,
            &weight,
            &evidence,
            cutoff,
        )?;
        let id = opt_run_id_from_endpoints(
            preparation,
            &problem,
            &weight,
            &evidence,
            &comparison,
            &book,
            Some(&account_source_commitment),
        )?;
        let mut account_source = OptAccountSourceBinding {
            opt_run_id: id.clone(),
            request_fingerprint: preparation.request_fingerprint.clone(),
            strat_fingerprint: preparation.strat_fingerprint.clone(),
            return_fingerprint: preparation.return_fingerprint.clone(),
            research_cutoff_micros: resolved.research_cutoff_micros,
            research_scope_id: resolved.research_scope_id.clone(),
            calendar_fingerprint: resolved.calendar_fingerprint.clone(),
            return_dataset_name: preparation.request.return_dataset_name.clone(),
            source_name: resolved.daily_source.source_name.clone(),
            source_configuration_fingerprint: resolved
                .daily_source
                .configuration_fingerprint
                .clone(),
            source_commitment: account_source_commitment,
            deterministic_fingerprint: String::new(),
        };
        account_source.deterministic_fingerprint = account_source.computed_fingerprint();
        put_exact(
            self,
            format!(
                "lab.opt.comparison.{}",
                comparison.deterministic_fingerprint()
            ),
            COMPARISON_CODEC,
            &comparison,
        )?;
        let persisted_comparison: OptCmpReport = load_owner(
            self,
            format!(
                "lab.opt.comparison.{}",
                comparison.deterministic_fingerprint()
            ),
            COMPARISON_CODEC,
        )?;
        if persisted_comparison != comparison || !persisted_comparison.validate_owner() {
            return Err(LabError::Internal(
                "Opt comparison changed before Book publication".into(),
            ));
        }
        put_exact(
            self,
            format!("lab.opt.book.{}", book.fingerprint()),
            BOOK_CODEC,
            &book,
        )?;
        let persisted_book: Book = load_owner(
            self,
            format!("lab.opt.book.{}", book.fingerprint()),
            BOOK_CODEC,
        )?;
        if persisted_book != book
            || persisted_book
                .validate_verified_metadata(alfars_core::time::MarketTz::AsiaShanghai)
                .is_err()
        {
            return Err(LabError::Internal(
                "Opt Book changed before final run publication".into(),
            ));
        }
        let dependency_edges = exact_opt_dependency_edges(
            preparation,
            &problem,
            &weight,
            &evidence,
            &comparison,
            &book,
            Some(&account_source.source_commitment),
        );
        let run = OptRunRecord {
            id: id.clone(),
            preparation_id: preparation.id.clone(),
            request: preparation.request.clone(),
            request_fingerprint: preparation.request_fingerprint.clone(),
            strat_fingerprint: preparation.strat_fingerprint.clone(),
            universe_fingerprint: preparation.universe_fingerprint.clone(),
            membership_fingerprint: preparation.membership_fingerprint.clone(),
            benchmark_fingerprint: preparation.benchmark_fingerprint.clone(),
            return_fingerprint: preparation.return_fingerprint.clone(),
            covariance_fingerprint: preparation.covariance_fingerprint.clone(),
            style_fingerprint: preparation.style_fingerprint.clone(),
            style_owners: preparation.style_owners.clone(),
            problem_fingerprint: problem.problem_fingerprint().to_string(),
            solve_evidence_fingerprint: evidence_fingerprint,
            asset_keys: weight.asset_keys.clone(),
            weights_artifact: weight.id.clone(),
            weights: weight.weights.clone(),
            evidence,
            comparison,
            book_fingerprint: book.fingerprint().to_string(),
            book,
            dependency_edges,
        };
        account_source.opt_run_id = id.clone();
        account_source.deterministic_fingerprint = account_source.computed_fingerprint();
        account_source.validate_owner(&run)?;
        put_exact(
            self,
            format!("lab.opt.account-source.{}", id.as_str()),
            ACCOUNT_SOURCE_CODEC,
            &account_source,
        )?;
        put_exact(
            self,
            format!("lab.opt.run.{}", id.as_str()),
            RUN_CODEC,
            &run,
        )?;
        Ok(run)
    }

    fn get_opt_public_inner(&self, id: &OptRunId) -> Result<OptRunRecord, LabError> {
        let cutoff = self.epoch_cutoff().ok_or_else(|| LabError::Lookahead {
            detail: "Opt restart requires a research cutoff".into(),
        })?;
        self.get_opt_inner(id, &mut std::collections::BTreeSet::new(), cutoff)
    }

    fn committed_opt_inner(
        &self,
        id: &OptRunId,
        max_artifact_bytes: usize,
        max_task_allocation_bytes: usize,
    ) -> Result<OptRunRecord, LabError> {
        self.walk_committed_opt(id, max_artifact_bytes, max_task_allocation_bytes, 0, false)
            .map(|walk| walk.root.run)
    }

    fn get_opt_committed_for_account_inner(
        &self,
        id: &OptRunId,
        artifact_cap: usize,
        task_cap: usize,
        retained_baseline_bytes: usize,
    ) -> Result<CommittedOptAccountProjection, LabError> {
        let walk =
            self.walk_committed_opt(id, artifact_cap, task_cap, retained_baseline_bytes, true)?;
        let account_source = walk.root.account_source.ok_or_else(|| {
            LabError::Internal("T3 committed OptRun lacks its account-source binding".into())
        })?;
        Ok(CommittedOptAccountProjection {
            run: walk.root.run,
            strat_fingerprint: account_source.strat_fingerprint,
            source_commitment: account_source.source_commitment,
            research_scope_id: account_source.research_scope_id,
            calendar_fingerprint: account_source.calendar_fingerprint,
            return_dataset_name: account_source.return_dataset_name,
            research_cutoff_micros: account_source.research_cutoff_micros,
            source_name: account_source.source_name,
            source_configuration_fingerprint: account_source.source_configuration_fingerprint,
            replay_phase_bytes: walk.replay_phase_bytes,
        })
    }

    fn walk_committed_opt(
        &self,
        root_id: &OptRunId,
        artifact_cap: usize,
        task_cap: usize,
        retained_baseline_bytes: usize,
        require_root_account_source: bool,
    ) -> Result<CommittedOptWalk, LabError> {
        if artifact_cap == 0 || task_cap == 0 || retained_baseline_bytes > task_cap {
            return Err(LabError::ResourceLimit {
                detail: "committed Opt replay received invalid resource bounds".into(),
            });
        }
        let available = task_cap - retained_baseline_bytes;
        let id_bytes =
            root_id
                .as_str()
                .len()
                .checked_mul(2)
                .ok_or_else(|| LabError::ResourceLimit {
                    detail: "committed Opt id depth bound overflow".into(),
                })?;
        let per_depth = std::mem::size_of::<CommittedOptFrame>()
            .checked_mul(2)
            .and_then(|bytes| {
                std::mem::size_of::<String>()
                    .checked_mul(2)
                    .and_then(|headers| headers.checked_add(id_bytes))
                    .and_then(|ids| bytes.checked_add(ids))
            })
            .ok_or_else(|| LabError::ResourceLimit {
                detail: "committed Opt work-frame bound overflow".into(),
            })?
            .max(1);
        let max_depth = available / per_depth;
        let mut root = None;
        let mut retained_root_bytes = 0usize;
        let mut phase_peak = retained_baseline_bytes;

        walk_committed_opt_ids(
            root_id,
            max_depth,
            task_cap,
            retained_baseline_bytes,
            |id, depth, node_baseline| {
                let require_account_source = require_root_account_source && depth == 0;
                let node = load_committed_opt_node(
                    self,
                    id,
                    artifact_cap,
                    task_cap,
                    node_baseline,
                    require_account_source,
                )?;
                phase_peak = phase_peak.max(
                    node_baseline
                        .checked_add(node.phase_peak_bytes)
                        .ok_or_else(|| LabError::ResourceLimit {
                            detail: "committed Opt owner phase peak overflow".into(),
                        })?,
                );
                let strat_baseline =
                    node_baseline.checked_add(node.live_bytes).ok_or_else(|| {
                        LabError::ResourceLimit {
                            detail: "committed Opt/Strat retained-byte overflow".into(),
                        }
                    })?;
                let strat = strat_run::committed_strat_projection(
                    self,
                    node.projection.run.strat_fingerprint(),
                    artifact_cap,
                    task_cap,
                    strat_baseline,
                )?;
                phase_peak = phase_peak.max(
                    strat_baseline
                        .checked_add(strat.replay_phase_bytes)
                        .ok_or_else(|| LabError::ResourceLimit {
                            detail: "committed Opt Strat phase peak overflow".into(),
                        })?,
                );
                drop(strat);

                let previous = node.projection.run.request.previous_run.as_ref();
                let maximum_previous_bytes =
                    task_cap.checked_sub(strat_baseline).ok_or_else(|| {
                        LabError::ResourceLimit {
                            detail: "committed Opt previous id has no remaining task budget".into(),
                        }
                    })?;
                let outcome = CommittedOptVisit::from_previous(
                    previous,
                    node.live_bytes,
                    maximum_previous_bytes,
                )?;
                let retained_root_bytes = if depth == 0 {
                    let live = node.live_bytes;
                    root = Some(node.projection);
                    retained_root_bytes = live;
                    live
                } else {
                    drop(node);
                    retained_root_bytes
                };
                Ok(CommittedOptVisit {
                    retained_root_bytes,
                    ..outcome
                })
            },
        )?;

        let root = root.ok_or_else(|| {
            LabError::Internal("committed Opt traversal did not retain its root".into())
        })?;
        if phase_peak > task_cap {
            return Err(LabError::ResourceLimit {
                detail: "committed Opt traversal exceeds the task cap".into(),
            });
        }
        Ok(CommittedOptWalk {
            root,
            replay_phase_bytes: phase_peak - retained_baseline_bytes,
        })
    }
    fn get_opt_inner(
        &self,
        id: &OptRunId,
        visited: &mut std::collections::BTreeSet<String>,
        cutoff: alfars_core::time::Timestamp,
    ) -> Result<OptRunRecord, LabError> {
        if !visited.insert(id.as_str().to_string()) {
            return Err(LabError::Internal(
                "Opt previous-run dependency cycle detected".into(),
            ));
        }
        let run: OptRunRecord =
            load_owner(self, format!("lab.opt.run.{}", id.as_str()), RUN_CODEC)?;
        if &run.id != id {
            return Err(LabError::Internal("OptRun key/format mismatch".into()));
        }
        let problem: OptProblemArtifact = load_owner(
            self,
            format!("lab.opt.problem.{}", run.problem_fingerprint),
            PROBLEM_CODEC,
        )?;
        let weight: OptWeightArtifact = load_owner(
            self,
            format!("lab.opt.weight.{}", run.weights_artifact.as_str()),
            WEIGHT_CODEC,
        )?;
        weight.validate_owner()?;
        if weight.id != run.weights_artifact
            || weight.problem_fingerprint != run.problem_fingerprint
            || weight.asset_keys != run.asset_keys
            || weight.weights != run.weights
        {
            return Err(LabError::Internal(
                "OptRun weight artifact differs from the run owner".into(),
            ));
        }
        let evidence: OptSolveEvidence = load_owner(
            self,
            format!("lab.opt.evidence.{}", run.solve_evidence_fingerprint),
            EVIDENCE_CODEC,
        )?;
        if evidence != run.evidence
            || evidence.deterministic_fingerprint() != run.solve_evidence_fingerprint
            || problem.problem_fingerprint() != run.problem_fingerprint
        {
            return Err(LabError::Internal(
                "OptRun problem/solve-evidence endpoints differ from the run owner".into(),
            ));
        }
        let comparison: OptCmpReport = load_owner(
            self,
            format!(
                "lab.opt.comparison.{}",
                run.comparison.deterministic_fingerprint()
            ),
            COMPARISON_CODEC,
        )?;
        if comparison != run.comparison || !comparison.validate_owner() {
            return Err(LabError::Internal(
                "OptRun comparison differs from the run owner".into(),
            ));
        }
        let book: Book = load_owner(
            self,
            format!("lab.opt.book.{}", run.book_fingerprint),
            BOOK_CODEC,
        )?;
        if book != run.book
            || book.fingerprint() != run.book_fingerprint
            || book
                .validate_verified_metadata(alfars_core::time::MarketTz::AsiaShanghai)
                .is_err()
        {
            return Err(LabError::Internal(
                "OptRun Book endpoint differs from the run owner".into(),
            ));
        }
        let preparation: OptPreparation = load_owner(
            self,
            format!("lab.opt.preparation.{}", run.preparation_id),
            PREPARATION_CODEC,
        )?;
        preparation.validate_owner()?;
        if preparation.id != run.preparation_id
            || preparation.request != run.request
            || preparation.request_fingerprint != run.request_fingerprint
            || preparation.style_owners != run.style_owners
        {
            return Err(LabError::Internal(
                "OptRun does not exact-join its preparation owner".into(),
            ));
        }
        let account_source = run
            .dependency_edges
            .iter()
            .find(|edge| edge.role == "account-source")
            .map(|edge| {
                let binding: OptAccountSourceBinding = load_owner(
                    self,
                    format!("lab.opt.account-source.{}", run.id.as_str()),
                    ACCOUNT_SOURCE_CODEC,
                )?;
                binding.validate_owner(&run)?;
                if binding.source_commitment != edge.owner_id {
                    return Err(LabError::Internal(
                        "Opt account-source edge differs from its owner commitment".into(),
                    ));
                }
                Ok(binding)
            })
            .transpose()?;
        let account_source_commitment = account_source
            .as_ref()
            .map(|binding| binding.source_commitment.as_str());
        if run.dependency_edges
            != exact_opt_dependency_edges(
                &preparation,
                &problem,
                &weight,
                &evidence,
                &comparison,
                &book,
                account_source_commitment,
            )
        {
            return Err(LabError::Internal(
                "OptRun dependency edge set is missing, extra, reordered, or foreign".into(),
            ));
        }
        let visibility = VisibilityCtx::Research(alfars_core::time::ResearchCtx::new(
            ResearchCutoff::at(cutoff),
            0,
        ));
        let resolved = self.resolve_opt_inputs_with_visibility(&run.request, &visibility)?;
        if resolved.preparation(&run.request)? != preparation {
            return Err(LabError::Internal(
                "OptRun source owners changed on restart".into(),
            ));
        }
        let previous = run
            .request
            .previous_run
            .as_ref()
            .map(|prior| self.get_opt_inner(prior, visited, cutoff))
            .transpose()?;
        let recomputed = self.recompute_opt_solve(&preparation, &resolved, previous.as_ref())?;
        let (recomputed_comparison, recomputed_book) = self.derive_opt_comparison_book_id(
            &preparation,
            &resolved,
            &problem,
            &weight,
            &evidence,
            cutoff,
        )?;
        let recomputed_id = opt_run_id_from_endpoints(
            &preparation,
            &problem,
            &weight,
            &evidence,
            &recomputed_comparison,
            &recomputed_book,
            account_source_commitment,
        )?;
        if recomputed_id != run.id
            || recomputed.output.problem() != &problem
            || recomputed.weight != weight
            || recomputed.output.evidence() != &evidence
            || recomputed_comparison != comparison
            || recomputed_book != book
        {
            return Err(LabError::Internal(
                "OptRun changed under owner-complete restart recomputation".into(),
            ));
        }
        visited.remove(id.as_str());
        Ok(run)
    }

    fn get_opt_comparison_inner(&self, fingerprint: &str) -> Result<OptCmpReport, LabError> {
        let comparison: OptCmpReport = load_owner(
            self,
            format!("lab.opt.comparison.{fingerprint}"),
            COMPARISON_CODEC,
        )?;
        if !comparison.validate_owner() || comparison.deterministic_fingerprint() != fingerprint {
            return Err(LabError::Internal(
                "Opt comparison key/fingerprint mismatch".into(),
            ));
        }
        Ok(comparison)
    }
}

fn validate_opt_task_identity(
    node_id: &TaskId,
    outputs: &[String],
    request_fingerprint: &str,
) -> Result<(), LabError> {
    let task_identity = format!("opt-{request_fingerprint}");
    if node_id.as_str() != task_identity || outputs != [task_identity] {
        return Err(LabError::IdempotencyConflict {
            task_id: node_id.as_str().to_string(),
        });
    }
    Ok(())
}

#[cfg(test)]
pub mod tests {
    use alfars_audit::{AuditEngine, SignerHandle};
    use alfars_book::legacy::neutral_qp::{
        ChinaStyleExposureDimension, ChinaStyleExposureSet, NeutralConstraintDeclaration,
        NeutralObjectiveDeclaration, NeutralityInputs,
    };
    use alfars_book::{Book, ClarabelSolverDeclaration, NumericalQualityMarkers, SolveStatus};
    use alfars_contracts::alpha::signal::{SignalArtifactRef, SignalValues};
    use alfars_contracts::domain_ids::expr::FactorReleaseId;
    use alfars_contracts::domain_ids::opt::WeightArtifactId;
    use alfars_contracts::market::data_views::{
        BenchmarkWeightView, DataViewError, IndustryMembershipView,
    };
    use alfars_core::ids::StorageHandle;
    use alfars_core::time::FrozenClock;
    use alfars_persistence::PersistenceStore;

    use super::*;
    use crate::legacy::execution_legacy::LegacyLabExecutionExt;
    use crate::legacy::factor_warehouse::warehouse_state_mut;
    use crate::legacy::opt_portfolio_legacy::LegacyLabOptExt;
    use crate::legacy::strat_legacy::LegacyLabStratExt;

    #[derive(Debug, Serialize, Deserialize)]
    struct AccountOptDecodeProbe {
        cells: Vec<u64>,
    }

    #[test]
    fn committed_opt_walk_checks_depth_before_child_push() {
        let root = OptRunId::parse(&"a".repeat(64)).expect("root Opt id");
        let child = "b".repeat(64);
        let mut visits = 0usize;
        let error = walk_committed_opt_ids(&root, 0, 1024 * 1024, 0, |_id, _depth, _| {
            visits += 1;
            Ok(CommittedOptVisit {
                previous: Some(child.clone()),
                retained_root_bytes: 0,
            })
        })
        .expect_err("depth-one dependency must reject before its frame push");
        assert!(matches!(error, LabError::ResourceLimit { .. }));
        assert_eq!(visits, 1);
    }

    #[test]
    fn committed_opt_walk_cycle_and_initial_task_bound_are_typed() {
        let root = OptRunId::parse(&"c".repeat(64)).expect("root Opt id");
        let other = "d".repeat(64);
        let root_text = root.as_str().to_string();
        let mut visits = 0usize;
        let cycle = walk_committed_opt_ids(&root, 4, 1024 * 1024, 0, |id, _depth, _| {
            visits += 1;
            Ok(CommittedOptVisit {
                previous: Some(if id == &root {
                    other.clone()
                } else {
                    root_text.clone()
                }),
                retained_root_bytes: 0,
            })
        })
        .expect_err("visiting-set cycle must reject");
        assert!(matches!(cycle, LabError::Internal(_)));
        assert_eq!(visits, 2);

        let tiny = walk_committed_opt_ids(&root, 4, 1, 0, |_id, _depth, _| {
            panic!("task admission must reject before visiting the root")
        })
        .expect_err("one-byte task cap must reject the initial frame");
        assert!(matches!(tiny, LabError::ResourceLimit { .. }));
    }

    #[test]
    fn committed_opt_previous_copy_obeys_remaining_task_budget() {
        let previous = OptRunId::parse(&"e".repeat(64)).expect("previous Opt id");
        assert!(matches!(
            CommittedOptVisit::from_previous(Some(&previous), 0, 63),
            Err(LabError::ResourceLimit { .. })
        ));
    }

    #[test]
    fn opt_account_owner_decode_reservation_failure_is_typed() {
        let bytes = serde_json::to_vec(&OptOwnerEnvelope {
            format: "alfars-opt-account-decode-probe-v1".to_string(),
            version: OWNER_CODEC_VERSION,
            payload: AccountOptDecodeProbe { cells: vec![1] },
        })
        .expect("probe Opt owner encode");
        let tight_cap = bytes.len().saturating_sub(1);
        let error = decode_committed_opt_owner_bytes::<AccountOptDecodeProbe>(
            Cow::Owned(bytes),
            "alfars-opt-account-decode-probe-v1",
            tight_cap,
            1024 * 1024,
        )
        .expect_err("oversized committed Opt owner must fail");
        assert!(matches!(error, LabError::ResourceLimit { .. }));
    }

    #[test]
    fn opt_typed_task_identity_matches_public_config_projection() {
        let fingerprint = "a".repeat(64);
        let identity = format!("opt-{fingerprint}");
        validate_opt_task_identity(
            &TaskId::new(identity.clone()),
            std::slice::from_ref(&identity),
            &fingerprint,
        )
        .expect("OptimizeConfig.to_spec task identity must dispatch");
        assert!(
            validate_opt_task_identity(
                &TaskId::new(identity),
                std::slice::from_ref(&fingerprint),
                &fingerprint,
            )
            .is_err(),
            "the retired bare-fingerprint output must not dispatch"
        );
    }

    #[test]
    fn opt_exact_axis_rejects_superset_and_same_length_foreign_owner() {
        let expected = [1, 2, 3];
        require_exact_asset_axis("exact", &expected, &expected).unwrap();
        assert!(require_exact_asset_axis("superset", &[1, 2, 3, 4], &expected).is_err());
        assert!(require_exact_asset_axis("foreign", &[1, 2, 4], &expected).is_err());
        assert!(require_exact_asset_axis("reordered", &[2, 1, 3], &expected).is_err());
    }

    #[test]
    fn opt_owner_codec_unknown_and_legacy_reject_typed() {
        let at = alfars_core::time::Timestamp::from_micros(83);
        let clock = FrozenClock::new(at);
        let persistence =
            PersistenceStore::new(StorageHandle::new(83), "opt-codec-test".to_string());
        let audit = AuditEngine::new(&clock, SignerHandle::new(), StorageHandle::new(83));
        let lab = AlfarsLab::new(Box::new(clock), persistence, audit);
        let store = lab.checkpoint_store();

        let legacy_key = Checkpoint::new("lab.opt.weight.legacy");
        store.save(&legacy_key, br#"{"weights":[1.0]}"#).unwrap();
        let legacy =
            load_owner::<OptWeightArtifact>(&lab, "lab.opt.weight.legacy".into(), WEIGHT_CODEC);
        assert!(matches!(legacy, Err(LabError::UnsupportedFormat { .. })));

        let unknown_key = Checkpoint::new("lab.opt.weight.unknown");
        store
            .save(
                &unknown_key,
                br#"{"format":"alfars-opt-weight-v2","version":2,"payload":{}}"#,
            )
            .unwrap();
        let unknown =
            load_owner::<OptWeightArtifact>(&lab, "lab.opt.weight.unknown".into(), WEIGHT_CODEC);
        assert!(matches!(unknown, Err(LabError::UnsupportedFormat { .. })));
    }

    #[test]
    fn opt_endpoint_payload_identity_rejects_tamper() {
        struct SyntheticInd {
            as_of: alfars_core::time::TradingDate,
            asset_keys: Vec<u64>,
            industries: Vec<String>,
            fp: String,
        }
        impl IndustryMembershipView for SyntheticInd {
            fn as_of(&self) -> alfars_core::time::TradingDate {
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
        struct SyntheticBench {
            trade_date: alfars_core::time::TradingDate,
            asset_keys: Vec<u64>,
            unit_weights: Vec<f64>,
            fp: String,
        }
        impl BenchmarkWeightView for SyntheticBench {
            fn trade_date(&self) -> alfars_core::time::TradingDate {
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
        let at = alfars_core::time::Timestamp::from_civil_utc(2025, 4, 2, 7, 0, 0, 0).unwrap();
        let day = at
            .trading_date_in(alfars_core::time::MarketTz::AsiaShanghai)
            .unwrap();
        let asset_keys = vec![10, 20, 30, 40];
        let n = asset_keys.len();
        let industries = SyntheticInd {
            as_of: day,
            asset_keys: asset_keys.clone(),
            industries: vec!["FIN".into(), "FIN".into(), "TECH".into(), "TECH".into()],
            fp: "1".repeat(64),
        };
        let benchmark = SyntheticBench {
            trade_date: day,
            asset_keys: asset_keys.clone(),
            unit_weights: vec![0.3, 0.2, 0.3, 0.2],
            fp: "2".repeat(64),
        };
        let style_input = StyleExposureInput::from_owner_values(
            day,
            asset_keys.clone(),
            vec!["size".into()],
            vec![1.0, 2.0, 1.5, 2.5],
            vec![true; n],
            vec!["3".repeat(64)],
            vec![alfars_risk::ExposurePreprocessDeclaration {
                winsorize_quantile: None,
                standardize: true,
            }],
        )
        .unwrap();
        let styles =
            style_exposures(style_input, at, alfars_core::time::MarketTz::AsiaShanghai).unwrap();
        let mut cov_data = vec![0.0; n * n];
        for i in 0..n {
            cov_data[i * n + i] = 0.04 + 0.005 * (i as f64);
        }
        let covariance = alfars_risk::CovarianceView {
            model: alfars_risk::RiskModelId::new(83),
            at,
            covariance: alfars_risk::CovarianceMatrix::try_new(n, cov_data).unwrap(),
            version: "4".repeat(64),
            asset_keys: asset_keys.clone(),
            declaration: alfars_risk::LedoitWolfDeclaration {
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
            universe_name: "synthetic-4".into(),
            return_dataset_name: "stock_1d".into(),
            style_set: ChinaStyleExposureSet {
                dimensions: vec![ChinaStyleExposureDimension {
                    name: "size".into(),
                    release_id: FactorReleaseId::parse("b".repeat(64)).unwrap(),
                    preprocess: alfars_risk::ExposurePreprocessDeclaration {
                        winsorize_quantile: None,
                        standardize: true,
                    },
                }],
            },
            covariance: alfars_risk::LedoitWolfDeclaration {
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
                max_position: Some(0.5),
                industry_neutral: true,
                style_neutral: true,
            },
            max_task_allocation_bytes: 256 * 1024 * 1024,
        };
        let signal = SignalValues::new(
            vec![day],
            asset_keys
                .iter()
                .copied()
                .map(alfars_core::ids::InstrumentId::new)
                .collect(),
            vec![0.05, -0.02, 0.03, -0.06],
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
        let neutrality = NeutralityInputs {
            industries: &industries,
            benchmark: &benchmark,
            styles: &styles,
        };
        let resource_plan = preflight_neutral_resource_plan(
            &request,
            n,
            2,
            16,
            OptResourceUsage {
                sessions: 15,
                source_owner_bytes: 2048,
            },
        )
        .expect("synthetic direct resource plan");
        let output = optimize_neutral(&input, None, &covariance, &neutrality, &resource_plan)
            .expect("synthetic PIT owner solve");
        let at = covariance.at;
        let solve_evidence_fp = output.evidence().deterministic_fingerprint();
        let comparison = verify_opt_neutrality(&OptNeutralityInput {
            weights: output.weights(),
            benchmark_weights: neutrality.benchmark.unit_weights(),
            industries: neutrality.industries.industries(),
            style_values: neutrality.styles.values(),
            n_styles: neutrality.styles.names().len(),
            solve_status: output.evidence().status(),
            solve_evidence_fingerprint: &solve_evidence_fp,
            weight_artifact_fingerprint: output.evidence().weight_content_id(),
            tolerance: 1e-8,
            max_position: None,
        })
        .expect("real owner comparison");
        let weight_id = WeightArtifactId::parse(output.evidence().weight_content_id()).unwrap();
        let book = Book::verified_metadata(
            at,
            output
                .asset_keys()
                .iter()
                .copied()
                .map(alfars_core::ids::InstrumentId::new)
                .collect(),
            NumericalQualityMarkers {
                condition_number: None,
                solve_status: SolveStatus::Converged,
                constraint_violations: Vec::new(),
            },
            &weight_id,
            output.evidence().signal_fingerprint(),
            alfars_core::time::MarketTz::AsiaShanghai,
        )
        .expect("weight-bound neutral Book");

        let clock = FrozenClock::new(at);
        let persistence =
            PersistenceStore::new(StorageHandle::new(83), "opt-restart-test".to_string());
        let audit = AuditEngine::new(&clock, SignerHandle::new(), StorageHandle::new(83));
        let lab = AlfarsLab::new(Box::new(clock), persistence, audit);
        put_exact(
            &lab,
            format!("lab.opt.weight.{}", weight_id.as_str()),
            WEIGHT_CODEC,
            &OptWeightArtifact {
                id: weight_id.clone(),
                problem_fingerprint: output.problem().problem_fingerprint().to_string(),
                asset_keys: output.asset_keys().to_vec(),
                weights: output.weights().to_vec(),
            },
        )
        .expect("persist immutable weights");
        put_exact(
            &lab,
            format!(
                "lab.opt.comparison.{}",
                comparison.deterministic_fingerprint()
            ),
            COMPARISON_CODEC,
            &comparison,
        )
        .expect("persist immutable comparison");
        let reopened_weight: OptWeightArtifact = load_owner(
            &lab,
            format!("lab.opt.weight.{}", weight_id.as_str()),
            WEIGHT_CODEC,
        )
        .expect("restart weight owner");
        let reopened_comparison: OptCmpReport = load_owner(
            &lab,
            format!(
                "lab.opt.comparison.{}",
                comparison.deterministic_fingerprint()
            ),
            COMPARISON_CODEC,
        )
        .expect("restart comparison owner");
        reopened_weight
            .validate_owner()
            .expect("restart recomputes weight identity");
        assert!(reopened_comparison.validate_owner());
        assert_eq!(reopened_weight.weights, output.weights());
        assert_eq!(reopened_comparison, comparison);
        assert_eq!(book.weights_artifact(), weight_id.as_str());

        let mut foreign_problem = reopened_weight.clone();
        foreign_problem.problem_fingerprint = "f".repeat(64);
        assert!(foreign_problem.validate_owner().is_err());
        let mut book_wire = serde_json::to_value(&book).expect("Book wire");
        book_wire["neutral_signal_fingerprint"] = serde_json::Value::String("f".repeat(64));
        let changed_book: Book = serde_json::from_value(book_wire).expect("changed Book wire");
        assert!(
            changed_book
                .validate_verified_metadata(alfars_core::time::MarketTz::AsiaShanghai)
                .is_err()
        );
        let mut relaxed_book_wire = serde_json::to_value(&book).expect("Book wire");
        relaxed_book_wire["relax_events"] = serde_json::json!([{
            "at": at,
            "level": 1,
            "step": {
                "category": "position_cap",
                "upper_limit": 0.2,
                "requires_approval": false
            },
            "reason": "hostile legacy relaxation",
            "approval": null
        }]);
        let relaxed_book: Book =
            serde_json::from_value(relaxed_book_wire).expect("hostile relaxed Book wire");
        assert!(
            relaxed_book
                .validate_verified_metadata(alfars_core::time::MarketTz::AsiaShanghai)
                .is_err(),
            "the neutral Book profile must make legacy relaxation unrepresentable"
        );

        let mut self_hashed_comparison_wire =
            serde_json::to_value(&comparison).expect("comparison wire");
        self_hashed_comparison_wire["max_bound_residual"] = serde_json::json!(0.75);
        self_hashed_comparison_wire["deterministic_fingerprint"] =
            serde_json::Value::String(String::new());
        let unsigned_comparison: OptCmpReport =
            serde_json::from_value(self_hashed_comparison_wire.clone())
                .expect("unsigned hostile comparison");
        self_hashed_comparison_wire["deterministic_fingerprint"] =
            serde_json::Value::String(unsigned_comparison.computed_fingerprint());
        let self_hashed_comparison: OptCmpReport =
            serde_json::from_value(self_hashed_comparison_wire)
                .expect("self-hashed hostile comparison");
        assert!(
            !self_hashed_comparison.validate_owner(),
            "a solved comparison above tolerance must reject even when self-hashed"
        );

        let tamper_clock = FrozenClock::new(at);
        let tamper_persistence =
            PersistenceStore::new(StorageHandle::new(84), "opt-comparison-tamper".to_string());
        let tamper_audit =
            AuditEngine::new(&tamper_clock, SignerHandle::new(), StorageHandle::new(84));
        let tamper_lab = AlfarsLab::new(Box::new(tamper_clock), tamper_persistence, tamper_audit);
        let mut comparison_wire = serde_json::to_value(OptOwnerEnvelope {
            format: COMPARISON_CODEC.to_string(),
            version: OWNER_CODEC_VERSION,
            payload: comparison.clone(),
        })
        .expect("comparison envelope");
        comparison_wire["payload"]["max_bound_residual"] = serde_json::json!(0.75);
        tamper_lab
            .checkpoint_store()
            .save(
                &Checkpoint::new(format!(
                    "lab.opt.comparison.{}",
                    comparison.deterministic_fingerprint()
                )),
                &serde_json::to_vec(&comparison_wire).expect("tampered comparison encode"),
            )
            .expect("write hostile comparison owner");
        assert!(
            tamper_lab
                .get_opt_comparison(comparison.deterministic_fingerprint())
                .is_err(),
            "standalone comparison lookup must recompute the complete owner identity"
        );

        let source = include_str!("opt_run.rs");
        for owner_step in [
            "get_strat",
            "replay_strat_factor",
            "ledoit_wolf_from_view",
            "style_exposures",
            "optimize_neutral",
            "opt_cmp",
            "verified_metadata",
        ] {
            assert!(
                source.contains(owner_step),
                "missing Lab owner step {owner_step}"
            );
        }
    }

    #[cfg(target_os = "linux")]
    pub use super::super::real_opt_fixture::{RealOptFixture, real_opt_fixture};

    #[cfg(target_os = "linux")]
    pub struct RealResearchBundleRoots {
        pub account: alfars_executor::legacy::account_matrix::AccountBacktestRecord,
        pub recursive_opt: OptRunRecord,
        pub strat_fingerprint: String,
        pub account_exact_cap: usize,
    }

    #[cfg(target_os = "linux")]
    pub fn complete_recursive_real_opt(fixture: &mut RealOptFixture) -> OptRunRecord {
        if let Some(run) = fixture.recursive_run.as_ref() {
            assert_eq!(run.request.previous_run.as_ref(), Some(fixture.run.id()));
            return run.clone();
        }
        let mut request = fixture.run.request.clone();
        request.previous_run = Some(fixture.run.id().clone());
        request.objective.turnover_l2 = 0.5;
        let preparation = fixture
            .lab
            .prepare_opt(request)
            .expect("prepare the recursive accepted real Opt owner");
        let run = fixture
            .lab
            .complete_opt(&preparation)
            .expect("complete the recursive accepted real Opt owner");
        assert_eq!(run.request.previous_run.as_ref(), Some(fixture.run.id()));
        fixture.recursive_run = Some(run.clone());
        run
    }

    #[cfg(target_os = "linux")]
    pub fn complete_real_research_bundle_roots(
        fixture: &mut RealOptFixture,
    ) -> RealResearchBundleRoots {
        let recursive_opt = complete_recursive_real_opt(fixture);
        let strat_fingerprint = fixture.run.strat_fingerprint.clone();
        if let Some((account, account_exact_cap)) = fixture.account_run.as_ref() {
            return RealResearchBundleRoots {
                account: account.clone(),
                recursive_opt,
                strat_fingerprint,
                account_exact_cap: *account_exact_cap,
            };
        }

        let corporate_date =
            alfars_core::time::Date::from_civil(2024, 6, 14).expect("corporate-action date");
        let corporate_window = alfars_core::time::DateRange::new(corporate_date, corporate_date)
            .expect("single authentic corporate-action session");
        let corporate_instrument = alfars_data::storage::sources::stable_instrument_id("600406.SH");
        let corporate_visibility =
            alfars_core::time::VisibilityCtx::Research(alfars_core::time::ResearchCtx::new(
                alfars_core::time::ResearchCutoff::at(
                    alfars_core::time::Timestamp::from_civil_utc(2026, 8, 27, 23, 59, 59, 999_999)
                        .expect("account research cutoff"),
                ),
                0,
            ));
        let corporate_owner = fixture
            .lab
            .data_env_ref()
            .expect("bound real Data environment")
            .env
            .account_market_snapshot(
                "stock_1d",
                corporate_window,
                &corporate_visibility,
                std::slice::from_ref(&corporate_instrument),
                0,
                8,
                8,
                256 * 1024 * 1024,
            )
            .expect("authentic 600406.SH row must construct a valid Data owner");
        assert_eq!(corporate_owner.predecessor_close, [Some(24.14)]);
        assert_eq!(corporate_owner.predecessor_adjustment_factor, [Some(49.38)]);
        assert_eq!(corporate_owner.previous_close, [Some(23.60)]);
        assert_eq!(corporate_owner.adjustment_factor, [Some(50.5099)]);

        fixture
            .lab
            .set_cutoff(
                alfars_core::time::Timestamp::from_civil_utc(2026, 8, 28, 12, 0, 0, 0)
                    .expect("different Lab session cutoff"),
            )
            .expect("move the Lab session beyond the request-owned cutoff");
        let rebalance_date =
            alfars_core::time::Date::try_from(fixture.run.book().rebalance_dates()[0])
                .expect("rebalance date");
        let request = alfars_executor::legacy::account_matrix::AccountBacktestRequest {
            ordered_opt_runs: vec![fixture.run.id().clone()],
            window: alfars_core::time::DateRange::new(rebalance_date, rebalance_date)
                .expect("single-session account window"),
            research_cutoff: alfars_core::time::Timestamp::from_civil_utc(
                2026, 8, 27, 23, 59, 59, 999_999,
            )
            .expect("account research cutoff"),
            data: alfars_executor::legacy::account_matrix::AccountDataAuthorityDecl {
                market_dataset: "stock_1d".into(),
                rule_catalog: "cn_cash_equity_v1".into(),
            },
            initial_cash: 10_000_000.0,
            execution: alfars_executor::legacy::account_matrix::AccountExecutionDecl {
                benchmark:
                    alfars_executor::legacy::account_matrix::AccountBarBenchmark::CanonicalDailyVwap,
                cost: alfars_executor::legacy::account_matrix::AccountCostDecl {
                    commission_rate: 0.0003,
                    minimum_commission: 5.0,
                    fixed_fee_per_execution_event: 0.0,
                    sell_stamp_rate: 0.0005,
                    impact: alfars_executor::legacy::account_matrix::AccountImpactDecl::FlatBps {
                        adverse_bps: 2.0,
                    },
                },
                minimum_rebalance_notional: 0.0,
                maximum_participation: 0.1,
            },
            max_dates: 8,
            max_assets: 1_000,
            max_cells: 8_000,
            max_fills: 8_000,
            max_artifact_bytes: 256 * 1024 * 1024,
            max_task_allocation_bytes: 1024 * 1024 * 1024,
        };
        let prepared = fixture
            .lab
            .prepare_account_backtest(request)
            .expect("prepare owner-complete account run");
        let account_exact_cap = prepared.resource_plan().peak_live_bytes;
        let account = fixture
            .lab
            .complete_account_backtest(prepared)
            .expect("complete owner-complete account run");
        fixture.account_run = Some((account.clone(), account_exact_cap));
        RealResearchBundleRoots {
            account,
            recursive_opt,
            strat_fingerprint,
            account_exact_cap,
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires local Tushare lake"]
    fn lab_strat_to_neutral_book_real_data_restart() {
        let fixture = real_opt_fixture().unwrap();
        let reopened = fixture
            .lab
            .get_opt(fixture.run.id())
            .expect("repeat complete owner restart");
        assert_eq!(reopened, fixture.run);
        assert_eq!(reopened.comparison().status(), "solved");
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires local Tushare lake"]
    fn strat_committed_downstream_restart_without_current_state() {
        let mut fixture = real_opt_fixture().unwrap();
        let strat_fingerprint = fixture.run.strat_fingerprint.clone();
        let retained_data = fixture.lab.test_data_env_slot_mut().take();
        let (retained_warehouse, retained_profile) = {
            let ws = warehouse_state_mut(&mut fixture.lab);
            (
                ws.factor_warehouse.take(),
                ws.factor_research_profile.take(),
            )
        };
        let replay = fixture.lab.reopen_strat_committed_for_portfolio(
            &strat_fingerprint,
            256 * 1024 * 1024,
            2 * 1024 * 1024 * 1024,
            0,
        );
        *fixture.lab.test_data_env_slot_mut() = retained_data;
        {
            let ws = warehouse_state_mut(&mut fixture.lab);
            ws.factor_warehouse = retained_warehouse;
            ws.factor_research_profile = retained_profile;
        }
        replay.expect("committed Strat endpoint replay needs no current Data/config/warehouse");
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires local Tushare lake"]
    fn opt_restart_foreign_endpoint_and_edge_reject() {
        let fixture = real_opt_fixture().unwrap();
        let checkpoint_store = fixture.lab.checkpoint_store();
        let run_key = Checkpoint::new(format!("lab.opt.run.{}", fixture.run.id().as_str()));
        let original_run = checkpoint_store
            .load(&run_key)
            .expect("committed OptRun bytes");
        let mut run_wire: serde_json::Value =
            serde_json::from_slice(&original_run).expect("OptRun envelope");
        run_wire["payload"]["dependency_edges"][0]["owner_id"] =
            serde_json::Value::String("f".repeat(64));
        checkpoint_store
            .save(
                &run_key,
                &serde_json::to_vec(&run_wire).expect("foreign edge wire"),
            )
            .expect("install foreign edge");
        assert!(
            fixture.lab.get_opt(fixture.run.id()).is_err(),
            "a foreign dependency edge must reject during complete restart"
        );
        checkpoint_store
            .save(&run_key, &original_run)
            .expect("restore OptRun owner");

        let preparation_key = Checkpoint::new(format!(
            "lab.opt.preparation.{}",
            fixture.run.preparation_id
        ));
        let original_preparation = checkpoint_store
            .load(&preparation_key)
            .expect("committed preparation endpoint");
        let mut preparation_wire: serde_json::Value =
            serde_json::from_slice(&original_preparation).expect("preparation envelope");
        preparation_wire["payload"]["return_fingerprint"] =
            serde_json::Value::String("e".repeat(64));
        let mut nested_run_wire: serde_json::Value =
            serde_json::from_slice(&original_run).expect("nested OptRun envelope");
        nested_run_wire["payload"]["return_fingerprint"] =
            serde_json::Value::String("e".repeat(64));
        let returns_edge = nested_run_wire["payload"]["dependency_edges"]
            .as_array_mut()
            .expect("dependency edge array")
            .iter_mut()
            .find(|edge| edge["role"] == "returns")
            .expect("returns dependency edge");
        returns_edge["owner_id"] = serde_json::Value::String("e".repeat(64));
        checkpoint_store
            .save(
                &preparation_key,
                &serde_json::to_vec(&preparation_wire).expect("resealed preparation wire"),
            )
            .expect("install nested preparation tamper");
        checkpoint_store
            .save(
                &run_key,
                &serde_json::to_vec(&nested_run_wire).expect("resealed nested run wire"),
            )
            .expect("install matching nested run tamper");
        assert!(
            fixture
                .lab
                .get_opt_committed_for_account(
                    fixture.run.id(),
                    256 * 1024 * 1024,
                    1024 * 1024 * 1024,
                    0,
                )
                .is_err(),
            "a consistently nested provenance tamper must fail preparation-id recomputation"
        );
        checkpoint_store
            .save(&preparation_key, &original_preparation)
            .expect("restore preparation endpoint");
        checkpoint_store
            .save(&run_key, &original_run)
            .expect("restore OptRun after nested tamper");

        let account_source_key = Checkpoint::new(format!(
            "lab.opt.account-source.{}",
            fixture.run.id().as_str()
        ));
        let original_account_source = checkpoint_store
            .load(&account_source_key)
            .expect("committed account-source endpoint");
        let mut source_envelope: OptOwnerEnvelope<OptAccountSourceBinding> =
            serde_json::from_slice(&original_account_source).expect("account-source envelope");
        source_envelope.payload.source_configuration_fingerprint = "f".repeat(64);
        source_envelope.payload.source_commitment =
            source_envelope.payload.computed_source_commitment();
        source_envelope.payload.deterministic_fingerprint =
            source_envelope.payload.computed_fingerprint();
        let mut source_run_envelope: OptOwnerEnvelope<OptRunRecord> =
            serde_json::from_slice(&original_run).expect("source-bound OptRun envelope");
        source_run_envelope
            .payload
            .dependency_edges
            .iter_mut()
            .find(|edge| edge.role == "account-source")
            .expect("account-source dependency edge")
            .owner_id = source_envelope.payload.source_commitment.clone();
        checkpoint_store
            .save(
                &account_source_key,
                &serde_json::to_vec(&source_envelope).expect("resealed source binding"),
            )
            .expect("install resealed source binding");
        checkpoint_store
            .save(
                &run_key,
                &serde_json::to_vec(&source_run_envelope).expect("resealed source-bound run"),
            )
            .expect("install matching source edge tamper");
        assert!(
            fixture
                .lab
                .get_opt_committed_for_account(
                    fixture.run.id(),
                    256 * 1024 * 1024,
                    1024 * 1024 * 1024,
                    0,
                )
                .is_err(),
            "same-dataset foreign source/cutoff commitment must change the root OptRun id"
        );
        checkpoint_store
            .save(&account_source_key, &original_account_source)
            .expect("restore account-source endpoint");
        checkpoint_store
            .save(&run_key, &original_run)
            .expect("restore OptRun after source tamper");

        let weight_key = Checkpoint::new(format!(
            "lab.opt.weight.{}",
            fixture.run.weights_artifact().as_str()
        ));
        let original_weight = checkpoint_store
            .load(&weight_key)
            .expect("committed weight endpoint");
        let mut weight_wire: serde_json::Value =
            serde_json::from_slice(&original_weight).expect("weight envelope");
        weight_wire["payload"]["problem_fingerprint"] = serde_json::Value::String("f".repeat(64));
        checkpoint_store
            .save(
                &weight_key,
                &serde_json::to_vec(&weight_wire).expect("foreign endpoint wire"),
            )
            .expect("install foreign endpoint");
        assert!(
            fixture.lab.get_opt(fixture.run.id()).is_err(),
            "a foreign weight endpoint must reject during complete restart"
        );
        checkpoint_store
            .save(&weight_key, &original_weight)
            .expect("restore weight endpoint");
        assert_eq!(
            fixture
                .lab
                .get_opt(fixture.run.id())
                .expect("restored owner graph")
                .id(),
            fixture.run.id()
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires local Tushare lake"]
    fn opt_book_weight_artifact_identity_and_prior_run_restart() {
        let mut fixture = real_opt_fixture().unwrap();
        let prior_id = fixture.run.id().clone();
        let prior_weight_id = fixture.run.weights_artifact().clone();
        let mut request = fixture.run.request.clone();
        request.previous_run = Some(prior_id.clone());
        request.objective.turnover_l2 = 0.5;
        let preparation = fixture
            .lab
            .prepare_opt(request)
            .expect("prepare exact prior-run Opt owner");
        let completed = fixture
            .lab
            .complete_opt(&preparation)
            .expect("complete exact prior-run Opt owner");
        let reopened = fixture
            .lab
            .get_opt(completed.id())
            .expect("restart recursively reopens the prior OptRun");
        assert_eq!(reopened, completed);
        assert_eq!(reopened.request.previous_run.as_ref(), Some(&prior_id));
        let prior_weight: OptWeightArtifact = load_owner(
            &fixture.lab,
            format!("lab.opt.weight.{}", prior_weight_id.as_str()),
            WEIGHT_CODEC,
        )
        .expect("reopen prior immutable WeightArtifact");
        prior_weight
            .validate_owner()
            .expect("prior weight identity");
        assert_eq!(prior_weight.id, prior_weight_id);
        assert_eq!(reopened.asset_keys, fixture.run.asset_keys);

        fixture
            .lab
            .get_opt_committed_for_account(completed.id(), 256 * 1024 * 1024, 1024 * 1024 * 1024, 0)
            .expect("T3 committed-only replay recursively authenticates the prior run");
        let checkpoints = fixture.lab.checkpoint_store();
        let prior_weight_key =
            Checkpoint::new(format!("lab.opt.weight.{}", prior_weight_id.as_str()));
        let original_prior_weight = checkpoints
            .load(&prior_weight_key)
            .expect("prior weight endpoint bytes");
        let mut hostile_prior: serde_json::Value =
            serde_json::from_slice(&original_prior_weight).expect("prior weight endpoint envelope");
        hostile_prior["payload"]["weights"][0] = serde_json::json!(0.123456789);
        checkpoints
            .save(
                &prior_weight_key,
                &serde_json::to_vec(&hostile_prior).expect("hostile prior weight bytes"),
            )
            .expect("install hostile prior weight endpoint");
        assert!(
            fixture
                .lab
                .get_opt_committed_for_account(
                    completed.id(),
                    256 * 1024 * 1024,
                    1024 * 1024 * 1024,
                    0,
                )
                .is_err(),
            "T3 committed-only replay must reject a tampered recursive prior endpoint"
        );
        checkpoints
            .save(&prior_weight_key, &original_prior_weight)
            .expect("restore prior weight endpoint");
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires local Tushare lake"]
    fn lab_opt_to_account_backtest_real_data_restart() {
        let mut fixture = real_opt_fixture().unwrap();
        let roots = complete_real_research_bundle_roots(&mut fixture);
        let completed = roots.account;
        let exact_cap = roots.account_exact_cap;
        assert_eq!(
            roots.recursive_opt.strat_fingerprint,
            roots.strat_fingerprint
        );
        assert_eq!(
            roots.recursive_opt.request.previous_run.as_ref(),
            Some(fixture.run.id())
        );
        let reopened = fixture
            .lab
            .get_account_backtest(completed.id())
            .expect("restart-recompute account run");
        assert_eq!(reopened, completed);
        assert_eq!(reopened.ordered_opt_runs(), &[fixture.run.id().clone()]);

        let retained_data = fixture.lab.test_data_env_slot_mut().take();
        let (retained_warehouse, retained_profile) = {
            let ws = warehouse_state_mut(&mut fixture.lab);
            (
                ws.factor_warehouse.take(),
                ws.factor_research_profile.take(),
            )
        };
        let owner_only = fixture
            .lab
            .get_account_backtest(completed.id())
            .expect("T3 restart uses only committed owners, not current Data/config/warehouse");
        assert_eq!(owner_only, completed);
        *fixture.lab.test_data_env_slot_mut() = retained_data;
        {
            let ws = warehouse_state_mut(&mut fixture.lab);
            ws.factor_warehouse = retained_warehouse;
            ws.factor_research_profile = retained_profile;
        }

        let checkpoints = fixture.lab.checkpoint_store();
        for key in [
            format!("lab.t3.request.{}", completed.request_fingerprint()),
            format!("lab.t3.market.{}", completed.market_fingerprint()),
            format!("lab.t3.rules.{}", completed.rule_fingerprint()),
            format!("lab.t3.run.{}", completed.id().as_str()),
        ] {
            checkpoints
                .load(&Checkpoint::new(key))
                .expect("exact frozen T3 checkpoint key exists");
        }

        let mut exact_request = completed.request().clone();
        exact_request.max_task_allocation_bytes = exact_cap;
        let exact_prepared = fixture
            .lab
            .prepare_account_backtest(exact_request.clone())
            .expect("public prepare succeeds at the exact logical cap");
        assert_eq!(exact_prepared.resource_plan().peak_live_bytes, exact_cap);
        let exact_completed = fixture
            .lab
            .complete_account_backtest(exact_prepared)
            .expect("public complete/get succeeds at the exact logical cap");
        assert_eq!(
            fixture
                .lab
                .get_account_backtest(exact_completed.id())
                .expect("exact-cap owner restarts"),
            exact_completed
        );
        exact_request.max_task_allocation_bytes = exact_cap - 1;
        assert!(matches!(
            fixture.lab.prepare_account_backtest(exact_request),
            Err(LabError::ResourceLimit { .. })
        ));
    }
}
