//! CR-083 owner-complete neutral Opt orchestration.

use std::borrow::Cow;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use alfars_book::{
    Book, NeutralOptInput, NeutralityInputs, NumericalQualityMarkers, OptProblemArtifact, OptRunId,
    OptRunRequest, OptSolveEvidence, OptSolveOutput, Optimizer, SolveStatus, WeightArtifactId,
};
use alfars_core::resource::{
    AllocationLedger, BoundedJsonDeserializeError, BoundedJsonLimits, FixedNodeProbe,
    parse_bounded_json,
};
use alfars_core::temporal::{ResearchCutoff, VisibilityCtx};
use alfars_data::universe::UniverseLake;
use alfars_diag::{DiagEngine, OptCmpReport};
use alfars_persistence::{Checkpoint, CheckpointInsert};
use alfars_risk::{RiskService, StyleExposureInput};

use super::{AlfarsLab, LabError};

const OWNER_CODEC_VERSION: u8 = 1;
pub(super) const OPT_PREPARATION_KEY_PREFIX: &str = "lab.opt.preparation.";
pub(super) const OPT_WEIGHT_KEY_PREFIX: &str = "lab.opt.weight.";
pub(super) const OPT_COMPARISON_KEY_PREFIX: &str = "lab.opt.comparison.";
pub(super) const OPT_RUN_KEY_PREFIX: &str = "lab.opt.run.";
pub(super) const OPT_PROBLEM_KEY_PREFIX: &str = "lab.opt.problem.";
pub(super) const OPT_EVIDENCE_KEY_PREFIX: &str = "lab.opt.evidence.";
pub(super) const OPT_BOOK_KEY_PREFIX: &str = "lab.opt.book.";
pub(super) const OPT_ACCOUNT_SOURCE_KEY_PREFIX: &str = "lab.opt.account-source.";
pub(super) const PREPARATION_CODEC: &str = "alfars-opt-preparation-v1";
pub(super) const WEIGHT_CODEC: &str = "alfars-opt-weight-v1";
pub(super) const COMPARISON_CODEC: &str = "alfars-opt-comparison-v1";
pub(super) const RUN_CODEC: &str = "alfars-opt-run-v1";
pub(super) const PROBLEM_CODEC: &str = "alfars-opt-problem-v1";
pub(super) const EVIDENCE_CODEC: &str = "alfars-opt-solve-evidence-v1";
pub(super) const BOOK_CODEC: &str = "alfars-opt-book-v1";
pub(super) const ACCOUNT_SOURCE_CODEC: &str = "alfars-opt-account-source-v1";

fn finish(hash: Sha256) -> String {
    use std::fmt::Write as _;
    hash.finalize()
        .iter()
        .fold(String::with_capacity(64), |mut output, byte| {
            write!(&mut output, "{byte:02x}").expect("write to String");
            output
        })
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

fn replayed_style_owner_bytes(
    replayed: &super::factor_warehouse::ReplayedStratFactor,
) -> Result<usize, LabError> {
    let panel = &replayed.panel;
    let panel_bytes = [
        panel.release_id.as_str().len(),
        std::mem::size_of::<alfars_expr::FactorId>(),
        panel
            .dates
            .len()
            .checked_mul(std::mem::size_of::<alfars_core::temporal::TradingDate>())
            .ok_or_else(|| LabError::ResourceLimit {
                detail: "Opt style date owner size overflow".into(),
            })?,
        panel
            .instruments
            .len()
            .checked_mul(std::mem::size_of::<alfars_data::InstrumentId>())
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
            .checked_mul(std::mem::size_of::<Option<alfars_data::MissingReason>>())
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
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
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
pub(super) struct OptWeightArtifact {
    pub(super) id: WeightArtifactId,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub(super) problem_fingerprint: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    pub(super) asset_keys: Vec<u64>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    pub(super) weights: Vec<f64>,
}

impl OptWeightArtifact {
    fn validate_owner(&self) -> Result<(), LabError> {
        let expected = alfars_book::neutral::derive_weight_artifact_id(
            &self.problem_fingerprint,
            &self.asset_keys,
            &self.weights,
        )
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
pub(super) struct OptDependencyEdge {
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub(super) role: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub(super) owner_id: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct OptStyleOwnerEndpoint {
    pub(super) release_id: alfars_expr::FactorReleaseId,
    pub(super) value_id: alfars_core::contracts::warehouse_ids::FactorValueId,
    pub(super) value_content_id: alfars_core::contracts::warehouse_ids::FactorValueContentId,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub(super) factor_value_fingerprint: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct OptAccountSourceBinding {
    pub(super) opt_run_id: OptRunId,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub(super) request_fingerprint: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub(super) strat_fingerprint: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub(super) return_fingerprint: String,
    pub(super) research_cutoff_micros: u64,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub(super) research_scope_id: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub(super) calendar_fingerprint: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub(super) return_dataset_name: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub(super) source_name: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub(super) source_configuration_fingerprint: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub(super) source_commitment: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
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

#[allow(clippy::too_many_arguments)]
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
) -> OptRunId {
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
    OptRunId::parse(&finish(identity)).expect("SHA-256 OptRunId")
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
    ledger: &mut AllocationLedger,
    probe: &mut FixedNodeProbe,
) -> Result<(T, usize), LabError>
where
    T: serde::de::DeserializeOwned + Serialize,
{
    if bytes.len() > artifact_cap {
        return Err(LabError::ResourceLimit {
            detail: format!(
                "committed Opt owner requires {} bytes above the {}-byte artifact cap",
                bytes.len(),
                artifact_cap
            ),
        });
    }
    let before = ledger.current();
    let owned_capacity = match &bytes {
        Cow::Borrowed(_) => 0,
        Cow::Owned(value) => value.capacity(),
    };
    if owned_capacity != 0 {
        ledger
            .charge_capacity("committed Opt encoded owner", owned_capacity)
            .map_err(|error| committed_opt_json_error("encoded owner admission", error))?;
    }
    let scalar_bound = bytes.len().max(1);
    let proxy = parse_bounded_json(
        bytes.as_ref(),
        BoundedJsonLimits {
            max_input_bytes: artifact_cap,
            max_depth: scalar_bound,
            max_string_bytes: scalar_bound,
            max_number_bytes: scalar_bound,
            max_container_entries: scalar_bound,
            max_total_entries: scalar_bound,
            max_total_values: scalar_bound,
        },
        ledger,
    )
    .map_err(|error| {
        if error.allocation().is_some() {
            committed_opt_json_error("bounded JSON preflight", error)
        } else {
            LabError::UnsupportedFormat {
                found: "non-JSON-or-legacy".into(),
            }
        }
    })?;
    let envelope = proxy
        .deserialize_owned::<OptOwnerEnvelope<T>>(ledger, probe)
        .map_err(|error| match error {
            BoundedJsonDeserializeError::Allocation(_) => {
                committed_opt_json_error("bounded owner decode", error)
            }
            BoundedJsonDeserializeError::Invalid(_) => LabError::UnsupportedFormat {
                found: "non-JSON-or-legacy".into(),
            },
        })?;
    if owned_capacity != 0 {
        ledger.release(owned_capacity);
    }
    if envelope.format != expected_format || envelope.version != OWNER_CODEC_VERSION {
        return Err(LabError::UnsupportedFormat {
            found: format!("{}@{}", envelope.format, envelope.version),
        });
    }
    let logical_live = alfars_core::resource::live_bytes(&envelope.payload)
        .map_err(|error| committed_opt_json_error("decoded-owner accounting failed", error))?;
    let charged = ledger
        .current()
        .checked_sub(before)
        .ok_or_else(|| LabError::ResourceLimit {
            detail: "committed Opt decoded-owner ledger underflow".into(),
        })?;
    if charged < logical_live {
        ledger
            .charge_capacity("committed Opt decoded owner", logical_live - charged)
            .map_err(|error| committed_opt_json_error("decoded owner admission", error))?;
    }
    Ok((envelope.payload, ledger.current() - before))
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
pub(super) struct CommittedOptNodeProjection {
    pub(super) run: OptRunRecord,
    pub(super) preparation: OptPreparation,
    pub(super) problem: OptProblemArtifact,
    pub(super) weight: OptWeightArtifact,
    pub(super) evidence: OptSolveEvidence,
    pub(super) comparison: OptCmpReport,
    pub(super) book: Book,
    pub(super) account_source: Option<OptAccountSourceBinding>,
}

impl CommittedOptNodeProjection {
    pub(super) fn visit_materialized_endpoints(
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

pub(super) struct CommittedOptNode {
    pub(super) projection: CommittedOptNodeProjection,
    pub(super) live_bytes: usize,
    pub(super) phase_peak_bytes: usize,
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

#[allow(clippy::too_many_arguments)]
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

#[allow(clippy::too_many_arguments)]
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

#[allow(clippy::too_many_arguments)]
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

#[allow(clippy::too_many_arguments)]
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

pub(super) struct CommittedOptVisit {
    pub(super) previous: Option<String>,
    /// Long-lived visitor output retained while subsequent nodes are visited.
    pub(super) retained_root_bytes: usize,
}

impl CommittedOptVisit {
    pub(super) fn from_previous(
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
#[allow(clippy::too_many_arguments)]
pub(super) fn walk_committed_opt_ids<F>(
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
    let mut ledger = AllocationLedger::new(task_cap);
    ledger
        .charge_capacity(
            "committed Opt caller-retained baseline",
            retained_baseline_bytes,
        )
        .map_err(|error| committed_opt_json_error("baseline admission", error))?;
    let mut probe = FixedNodeProbe::disabled();
    decode_committed_opt_node_from_source(
        id,
        artifact_cap,
        &mut ledger,
        &mut probe,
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
pub(super) fn decode_committed_opt_node_from_source<'a, F>(
    id: &OptRunId,
    artifact_cap: usize,
    ledger: &mut AllocationLedger,
    probe: &mut FixedNodeProbe,
    require_account_source: bool,
    mut source: F,
) -> Result<CommittedOptNode, LabError>
where
    F: FnMut(&str, usize) -> Result<Cow<'a, [u8]>, LabError>,
{
    if artifact_cap == 0 || ledger.limit() == 0 || ledger.current() > ledger.limit() {
        return Err(LabError::ResourceLimit {
            detail: "committed Opt decoder received invalid resource bounds".into(),
        });
    }
    let starting_live = ledger.current();
    macro_rules! load_endpoint {
        ($owner:ty, $key:expr, $codec:expr, $label:literal) => {{
            let key = $key;
            let available = ledger
                .limit()
                .checked_sub(ledger.current())
                .ok_or_else(|| LabError::ResourceLimit {
                    detail: concat!("committed Opt ", $label, " has no task budget").into(),
                })?;
            let bytes = source(&key, artifact_cap.min(available))?;
            let (owner, _live): ($owner, _) =
                decode_committed_opt_owner_bytes(bytes, $codec, artifact_cap, ledger, probe)?;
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
        || book.validate_verified_metadata().is_err()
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
        ) != run.id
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
        live_bytes: ledger.current().checked_sub(starting_live).ok_or_else(|| {
            LabError::ResourceLimit {
                detail: "committed Opt node ledger underflow".into(),
            }
        })?,
        phase_peak_bytes: ledger.peak().saturating_sub(starting_live),
    })
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OptPreparation {
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub(super) id: String,
    pub(super) request: OptRunRequest,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub(super) request_fingerprint: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub(super) strat_fingerprint: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub(super) universe_fingerprint: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub(super) membership_fingerprint: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub(super) benchmark_fingerprint: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub(super) return_fingerprint: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub(super) covariance_fingerprint: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub(super) style_fingerprint: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    pub(super) style_owners: Vec<OptStyleOwnerEndpoint>,
    pub(super) resource_plan: alfars_book::OptResourcePlan,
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
    pub(super) id: OptRunId,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub(super) preparation_id: String,
    pub(super) request: OptRunRequest,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub(super) request_fingerprint: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub(super) strat_fingerprint: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub(super) universe_fingerprint: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub(super) membership_fingerprint: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub(super) benchmark_fingerprint: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub(super) return_fingerprint: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub(super) covariance_fingerprint: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub(super) style_fingerprint: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    pub(super) style_owners: Vec<OptStyleOwnerEndpoint>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub(super) problem_fingerprint: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub(super) solve_evidence_fingerprint: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    pub(super) asset_keys: Vec<u64>,
    pub(super) weights_artifact: WeightArtifactId,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    pub(super) weights: Vec<f64>,
    pub(super) evidence: OptSolveEvidence,
    pub(super) comparison: OptCmpReport,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub(super) book_fingerprint: String,
    pub(super) book: Book,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    pub(super) dependency_edges: Vec<OptDependencyEdge>,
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
    universe: alfars_data::BenchmarkUniverseSnapshot,
    returns: alfars_data::DailyReturnSnapshot,
    covariance: alfars_risk::CovarianceView,
    styles: alfars_risk::StyleExposureView,
    style_owners: Vec<OptStyleOwnerEndpoint>,
    resource_plan: alfars_book::OptResourcePlan,
    research_cutoff_micros: u64,
    research_scope_id: String,
    calendar_fingerprint: String,
    daily_source: alfars_data::AccountDailySourceIdentity,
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

impl AlfarsLab {
    pub fn run_opt_task(
        &mut self,
        node_id: &crate::TaskId,
        inputs: &[String],
        outputs: &[String],
    ) -> Result<crate::scheduler::TaskOutcome, LabError> {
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
        let preparation = self.prepare_opt(request)?;
        let run = self.complete_opt(&preparation)?;
        Ok(crate::scheduler::TaskOutcome {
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
        let profile = self.factor_research_profile.as_ref().ok_or_else(|| {
            LabError::Internal("Opt requires the committed factor research profile".into())
        })?;
        if profile.universe != request.universe_name || profile.market != "CN" {
            return Err(LabError::Internal(
                "Opt universe/market differs from the committed Strat factor scope".into(),
            ));
        }
        let definitions = self.load_universes()?;
        let definition = definitions
            .get(&request.universe_name)
            .ok_or_else(|| LabError::Universe {
                detail: format!("universe {:?} is not defined", request.universe_name),
            })?
            .clone();
        drop(definitions);
        let data = self.data_env.as_ref().ok_or_else(|| {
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
        let selection = lake
            .resolve_selection(&definition)
            .map_err(AlfarsLab::universe_err)?;
        let universe = lake
            .benchmark_universe(&data.pool, ctx, &selection, request.rebalance_at)
            .map_err(AlfarsLab::universe_err)?;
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
        let store = self.factor_warehouse.as_ref().ok_or_else(|| {
            LabError::Internal("prepare_opt requires the committed factor warehouse".into())
        })?;
        let n = universe.benchmark().asset_keys().len();
        let k = request.style_set.dimensions.len();
        let expected_axis = universe.benchmark().asset_keys();
        let style_date = alfars_data::universe::shanghai_trading_date(request.rebalance_at)
            .map_err(AlfarsLab::universe_err)?;
        let mut replayed_factors = Vec::with_capacity(k);
        for declaration in &request.style_set.dimensions {
            let replayed = super::factor_warehouse::replay_strat_factor(
                store,
                &self.registry,
                &declaration.release_id,
            )?;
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
                    .map(alfars_data::InstrumentId::as_u64)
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
        let resource_plan = alfars_book::preflight_neutral_resource_plan(
            request,
            n,
            group_count,
            industry_name_bytes,
            alfars_book::OptResourceUsage {
                sessions: returns.dates().len(),
                source_owner_bytes,
            },
        )
        .map_err(|error| opt_error("Opt pre-allocation resource plan", error))?;

        let risk = RiskService::new();
        let covariance = risk
            .ledoit_wolf_covariance(&request.covariance, &returns, request.rebalance_at)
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
                .expect("validated style row");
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
        let styles = risk
            .style_exposures(style_input, request.rebalance_at)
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

    pub fn prepare_opt(&mut self, request: OptRunRequest) -> Result<OptPreparation, LabError> {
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
        let output = Optimizer::new()
            .optimize_neutral(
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
        cutoff: alfars_core::temporal::Timestamp,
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
        let neutrality = NeutralityInputs {
            industries: resolved.universe.industries(),
            benchmark: resolved.universe.benchmark(),
            styles: &resolved.styles,
        };
        let comparison = DiagEngine::new(&*self.clock, ResearchCutoff::at(cutoff))
            .opt_cmp(
                &weight.weights,
                evidence,
                &neutrality,
                preparation.request.solver.tolerance,
                preparation.request.constraints.max_position,
            )
            .map_err(|error| LabError::Internal(format!("Opt comparison failed: {error}")))?;
        let book = Book::verified_metadata(
            preparation.request.rebalance_at,
            weight
                .asset_keys
                .iter()
                .copied()
                .map(alfars_data::InstrumentId::new)
                .collect(),
            NumericalQualityMarkers {
                condition_number: None,
                solve_status: SolveStatus::Converged,
                constraint_violations: Vec::new(),
            },
            &weight.id,
            evidence.signal_fingerprint(),
        )
        .map_err(|error| opt_error("neutral Book", error))?;
        book.validate_verified_metadata()
            .map_err(|error| opt_error("neutral Book owner", error))?;
        Ok((comparison, book))
    }

    pub fn complete_opt(&mut self, preparation: &OptPreparation) -> Result<OptRunRecord, LabError> {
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
            .map(|id| self.get_opt(id))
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
        let cutoff = self.cutoff.ok_or_else(|| LabError::Lookahead {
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
        );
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
        if persisted_book != book || persisted_book.validate_verified_metadata().is_err() {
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

    pub fn get_opt(&self, id: &OptRunId) -> Result<OptRunRecord, LabError> {
        let cutoff = self.cutoff.ok_or_else(|| LabError::Lookahead {
            detail: "Opt restart requires a research cutoff".into(),
        })?;
        self.get_opt_inner(id, &mut std::collections::BTreeSet::new(), cutoff)
    }

    pub fn committed_opt(
        &self,
        id: &OptRunId,
        max_artifact_bytes: usize,
        max_task_allocation_bytes: usize,
    ) -> Result<OptRunRecord, LabError> {
        self.walk_committed_opt(id, max_artifact_bytes, max_task_allocation_bytes, 0, false)
            .map(|walk| walk.root.run)
    }

    pub fn get_opt_committed_for_account(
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
                let strat = self.committed_strat_projection(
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
        cutoff: alfars_core::temporal::Timestamp,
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
            || book.validate_verified_metadata().is_err()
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
        let visibility = VisibilityCtx::Research(alfars_core::temporal::ResearchCtx::new(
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
        );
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

    pub fn get_opt_comparison(&self, fingerprint: &str) -> Result<OptCmpReport, LabError> {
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
    node_id: &crate::TaskId,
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
    use alfars_book::{
        Book, NeutralityInputs, NumericalQualityMarkers, Optimizer, SolveStatus, WeightArtifactId,
    };
    use alfars_core::temporal::{FrozenClock, ResearchCutoff};
    use alfars_data::StorageHandle;
    use alfars_diag::DiagEngine;
    use alfars_persistence::PersistenceStore;

    use super::*;

    #[derive(Debug, Serialize, Deserialize)]
    struct AccountOptDecodeProbe {
        #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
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
        alfars_core::resource::fail_next_owner_reservation_for_test();
        let mut ledger = AllocationLedger::new(1024 * 1024);
        let error = decode_committed_opt_owner_bytes::<AccountOptDecodeProbe>(
            Cow::Owned(bytes),
            "alfars-opt-account-decode-probe-v1",
            1024 * 1024,
            &mut ledger,
            &mut FixedNodeProbe::disabled(),
        )
        .expect_err("injected committed Opt reservation must fail");
        assert!(matches!(error, LabError::ResourceLimit { .. }));
    }

    #[test]
    fn opt_typed_task_identity_matches_public_config_projection() {
        let fingerprint = "a".repeat(64);
        let identity = format!("opt-{fingerprint}");
        validate_opt_task_identity(
            &crate::TaskId::new(identity.clone()),
            std::slice::from_ref(&identity),
            &fingerprint,
        )
        .expect("OptimizeConfig.to_spec task identity must dispatch");
        assert!(
            validate_opt_task_identity(
                &crate::TaskId::new(identity),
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
        let at = alfars_core::temporal::Timestamp::from_micros(83);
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
        let (input, covariance, industries, benchmark, styles) =
            alfars_book::test_real_neutral_inputs(256 * 1024 * 1024);
        let neutrality = NeutralityInputs {
            industries: &industries,
            benchmark: &benchmark,
            styles: &styles,
        };
        let resource_plan =
            alfars_book::test_real_neutral_resource_plan(&input, &industries, &styles)
                .expect("real direct resource plan");
        let output = Optimizer::new()
            .optimize_neutral(&input, None, &covariance, &neutrality, &resource_plan)
            .expect("real PIT owner solve");
        let at = covariance.at;
        let comparison = DiagEngine::new(&FrozenClock::new(at), ResearchCutoff::at(at))
            .opt_cmp(output.weights(), output.evidence(), &neutrality, 1e-8, None)
            .expect("real owner comparison");
        let weight_id = WeightArtifactId::parse(output.evidence().weight_content_id()).unwrap();
        let book = Book::verified_metadata(
            at,
            output
                .asset_keys()
                .iter()
                .copied()
                .map(alfars_data::InstrumentId::new)
                .collect(),
            NumericalQualityMarkers {
                condition_number: None,
                solve_status: SolveStatus::Converged,
                constraint_violations: Vec::new(),
            },
            &weight_id,
            output.evidence().signal_fingerprint(),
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
        assert!(changed_book.validate_verified_metadata().is_err());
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
            relaxed_book.validate_verified_metadata().is_err(),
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
            "ledoit_wolf_covariance",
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
    pub struct RealOptFixture {
        pub lab: AlfarsLab,
        pub run: OptRunRecord,
        recursive_run: Option<OptRunRecord>,
        account_run: Option<(alfars_executor::AccountBacktestRecord, usize)>,
        _directory: tempfile::TempDir,
    }

    #[cfg(target_os = "linux")]
    pub struct RealResearchBundleRoots {
        pub account: alfars_executor::AccountBacktestRecord,
        pub recursive_opt: OptRunRecord,
        pub strat_fingerprint: String,
        pub account_exact_cap: usize,
    }

    #[cfg(target_os = "linux")]
    static REAL_OPT_FIXTURE: std::sync::OnceLock<std::sync::Mutex<RealOptFixture>> =
        std::sync::OnceLock::new();

    #[cfg(target_os = "linux")]
    fn build_real_opt_fixture() -> RealOptFixture {
        let lake = alfars_data::testkit::require_tushare_root(
            "lab_strat_to_neutral_book_real_data_restart",
        );
        let directory = tempfile::tempdir().expect("real Opt Lab directory");
        let warehouse = directory.path().join("warehouse");
        let rule_root =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/rules/cn_cash_equity_v1");
        let config_path = directory.path().join("opt-real.toml");
        let config = format!(
            r#"version = 1

[env]
scope = "research"

[data]
calendar_source = "tushare_daily"

[data.routes]
"1d" = "stock_1d"

[[data.sources]]
name = "tushare_daily"
kind = "tushare"
transport = "FileScan"
params = {{ root = "{}" }}
rename = {{ ts_code = "symbol", trade_date = "trade_date", open = "open", close = "close", pre_close = "prev_close", vol = "volume", amount = "amount", adj_factor = "adj_factor" }}
derive = ["vwap"]

[[data.datasets]]
name = "stock_1d"
source = "tushare_daily"
frequency = "1d"

[[data.market_inputs]]
market = "CN"
frequency = "1d"
dataset = "stock_1d"

[[data.rule_catalogs]]
name = "cn_cash_equity_v1"
root = "{}"
format = "alfars-cn-cash-equity-rules-v1"
relative_path = "cn_cash_equity_v1.csv"

[[data.rule_catalogs.documents]]
url = "https://www.sse.com.cn/lawandrules/sselawsrules2025/repeal/rules/c/c_20250612_10824490.shtml"
sha256 = "b727db65ec036fd36a4564a10c1edb996629418055991c131d49c39413e22526"
relative_path = "documents/sse_rules_2023_citation.txt"

[[data.rule_catalogs.documents]]
url = "https://www.sse.com.cn/lawandrules/sselawsrules2025/stocks/exchange/c/c_20260424_10816482.shtml"
sha256 = "497a836e6fee440b13865c648290fe55d708d2f8fb6ebcdfc4429e7c4afc4030"
relative_path = "documents/sse_rules_2026_citation.txt"

[[data.rule_catalogs.documents]]
url = "https://docs.static.szse.cn/www/lawrules/rule/repeal/rules/W020230217564423808793.pdf"
sha256 = "bb259bc453218c3a88cbe07d17dabe64dfd2cc00c39c08a11ae2cd8b05076263"
relative_path = "documents/szse_rules_2023_citation.txt"

[[data.rule_catalogs.documents]]
url = "https://docs.static.szse.cn/www/lawrules/rule/trade/current/W020260424690713155663.pdf"
sha256 = "9c55c2d77406fa0e06dbee05412c7a25626fdb981634b76bad457dc31944031c"
relative_path = "documents/szse_rules_2026_citation.txt"

[factor_warehouse]
format_version = 1
research_namespace = "rust-real-hs300-opt"
root = "{}"
max_artifact_bytes = 1073741824
max_inline_metadata_bytes = 262144
max_batch_metadata_bytes = 16777216
max_batch_metadata_rows = 10000
max_batch_candidates = 16
max_query_rows = 64
orphan_grace_micros = 86400000000

[factor_warehouse.research]
family_alias = "rust-real-hs300-opt"
family_description = "Real-lake Rust Factor-Strat-Opt journey"
market = "CN"
universe = "hs300_rust_opt"
fdr_method = "bh"
fdr_alpha = 0.99
minimum_effect = 0.070
desired_power = 0.51
actor = "rust-opt-acceptance"
window = ["2024-01-02", "2024-06-14"]
folds = [
  [["2024-01-02", "2024-02-29"], ["2024-03-01", "2024-03-29"]],
  [["2024-04-01", "2024-04-30"], ["2024-05-06", "2024-05-31"]],
]
final_holdout = ["2024-06-03", "2024-06-14"]
bins = 5
booksize = 1000000.0
capacity_booksize = 1000000.0
participation_cap = 0.05
max_task_allocation_bytes = 2147483648
"#,
            lake.display(),
            rule_root.display(),
            warehouse.display()
        );
        std::fs::write(&config_path, config).expect("write real Opt config");

        let env = alfars_data::from_config(&config_path).expect("assemble real Data env");
        let dataset = env
            .datasets
            .iter()
            .find_map(|(name, handle)| (name == "stock_1d").then_some(*handle))
            .expect("stock_1d dataset handle");
        let scope = env.scope.clone();
        let route = env.routes["1d"].clone();
        let cutoff =
            alfars_core::temporal::Timestamp::from_civil_utc(2026, 8, 27, 23, 59, 59, 999_999)
                .expect("review cutoff");
        let clock = FrozenClock::new(cutoff);
        let persistence = PersistenceStore::new(
            StorageHandle::new(8300),
            "opt-public-real-restart".to_string(),
        );
        let audit = AuditEngine::new(&clock, SignerHandle::new(), StorageHandle::new(8300));
        let mut lab = AlfarsLab::new(Box::new(clock), persistence, audit);
        lab.bind_data_pool(alfars_data::DataPool::new(alfars_data::DataVersion {
            dataset,
            schema: alfars_data::SchemaVersion { major: 1, minor: 0 },
            fingerprint: format!("config:{scope}:{route}"),
            created_at: alfars_core::temporal::Timestamp::from_micros(0),
            supersedes: None,
        }));
        lab.bind_profile(&scope, None);
        lab.bind_data_env(env);
        let (warehouse_config, profile) = crate::load_factor_warehouse_config(&config_path)
            .expect("load warehouse profile")
            .expect("warehouse profile present");
        lab.bind_factor_warehouse(warehouse_config, profile)
            .expect("bind real factor warehouse");
        lab.set_cutoff(cutoff).expect("set research cutoff");
        let data_range = alfars_core::temporal::DateRange::new(
            alfars_core::temporal::Date::from_civil(2024, 1, 2).unwrap(),
            alfars_core::temporal::Date::from_civil(2024, 6, 14).unwrap(),
        )
        .unwrap();
        lab.set_data_range(data_range).expect("set factor window");
        lab.universe_define("hs300_rust_opt", "hs300", Vec::new(), None)
            .expect("define real benchmark universe");
        crate::scheduler::sync_dataset(
            lab.data_env.as_mut().expect("Lab Data env"),
            "stock_1d",
            Some(data_range),
            alfars_data::SyncMode::FullBaseline,
        )
        .expect("sync real factor/return dataset");

        let evidence = alfars_expr::GateEvidence {
            definition_doc: "docs/user-guide/expression-engine.md".into(),
            inspection_report: "docs/architecture/verification-and-oracles.md".into(),
            code_id: "src/expr/factor_warehouse.rs".into(),
            dependency_data: vec![dataset],
            version: "phase-two".into(),
            author: "rust-opt-acceptance".into(),
        };
        let declarations = [
            (
                "close-rank",
                "cs_rank(close)",
                alfars_expr::FactorDirection::Long,
            ),
            (
                "close-rank-alias",
                "cs_rank(close)",
                alfars_expr::FactorDirection::Long,
            ),
            (
                "close-rank-reverse",
                "cs_rank(close)",
                alfars_expr::FactorDirection::Reverse,
            ),
            (
                "return-rank-reverse",
                "cs_rank(returns(close))",
                alfars_expr::FactorDirection::Reverse,
            ),
            (
                "return-rank-5-long",
                "cs_rank(ts_mean(returns(close), 5))",
                alfars_expr::FactorDirection::Long,
            ),
            (
                "return-rank-10-long",
                "cs_rank(ts_mean(returns(close), 10))",
                alfars_expr::FactorDirection::Long,
            ),
        ];
        let candidates = declarations
            .into_iter()
            .map(|(name, expression, direction)| crate::FactorCandidateSpec {
                name: name.into(),
                tags: vec!["rust".into(), "real-lake".into(), "opt".into()],
                expression: expression.into(),
                evidence: evidence.clone(),
                market: "CN".into(),
                universe: "hs300_rust_opt".into(),
                direction,
                supersedes: None,
                revision_reason: None,
            })
            .collect();
        let request = lab
            .default_factor_batch_request(
                candidates,
                None,
                Some("real Rust Opt owner cohort".into()),
            )
            .expect("construct factor batch request");
        let task = crate::factor_research::FactorBatchTaskRequest::TestCohort(Box::new(request));
        lab.run_factor_batch_task(&[
            serde_json::to_string(&task).expect("factor batch request wire"),
            cutoff.micros().to_string(),
            "1".repeat(64),
        ])
        .expect("publish real factor cohort");
        let page = lab
            .factor_list(
                Some(alfars_expr::FactorLifecycle::Registered),
                Some(alfars_expr::FactorFreshness::Valid),
                None,
                &[],
                None,
                16,
            )
            .expect("list admitted factor owners");
        let release_ids = page
            .records
            .iter()
            .map(|record| record.release_id.clone())
            .take(2)
            .collect::<Vec<_>>();
        assert_eq!(
            release_ids.len(),
            2,
            "real cohort must retain two Strat inputs"
        );

        let lgbm = alfars_strat::LgbmTrainingDecl::new(
            10,
            std::collections::BTreeMap::from([
                ("objective".into(), "regression".into()),
                ("metric".into(), "l2".into()),
                ("boosting_type".into(), "gbdt".into()),
                ("num_leaves".into(), "7".into()),
                ("max_depth".into(), "3".into()),
                ("learning_rate".into(), "0.05".into()),
                ("n_estimators".into(), "2".into()),
                ("min_data_in_leaf".into(), "20".into()),
                ("feature_fraction".into(), "1.0".into()),
                ("bagging_fraction".into(), "1.0".into()),
                ("bagging_freq".into(), "0".into()),
                ("lambda_l1".into(), "0.0".into()),
                ("lambda_l2".into(), "0.0".into()),
                ("max_bin".into(), "255".into()),
                ("deterministic".into(), "true".into()),
                ("force_col_wise".into(), "true".into()),
            ]),
            17,
            1,
            32,
            4 * 1024 * 1024,
            32 * 1024 * 1024,
        )
        .expect("construct pinned native LightGBM declaration");
        let strat_request = alfars_strat::StratRunRequest {
            release_ids: release_ids.clone(),
            method: alfars_strat::SynthesisMethod::Model(alfars_strat::native_lightgbm_model_id()),
            lgbm: Some(lgbm),
            fit_window: alfars_core::temporal::DateRange::new(
                alfars_core::temporal::Date::from_civil(2024, 1, 2).unwrap(),
                alfars_core::temporal::Date::from_civil(2024, 4, 30).unwrap(),
            )
            .unwrap(),
            inference_window: alfars_core::temporal::DateRange::new(
                alfars_core::temporal::Date::from_civil(2024, 5, 6).unwrap(),
                alfars_core::temporal::Date::from_civil(2024, 5, 20).unwrap(),
            )
            .unwrap(),
            mapping: alfars_strat::SignalMapping::new(
                alfars_strat::MappingShape::ZScore,
                None,
                alfars_strat::SignConvention::AsIs,
            ),
            benchmark: alfars_strat::StratBenchmarkDecl {
                inverse_volatility_lookback_days: 8,
                inverse_volatility_min_observations: 5,
                inverse_volatility_floor: 1e-6,
                minimum_pairs_per_date: 20,
            },
            max_task_allocation_bytes: 2 * 1024 * 1024 * 1024,
        };
        let strat_preparation = lab
            .prepare_strat(strat_request)
            .expect("prepare real Strat");
        let strat = lab
            .complete_strat(&strat_preparation.preparation_id)
            .expect("complete real Strat");
        assert!(
            strat.model_artifact_fingerprint.is_some(),
            "the primary real Factor -> Strat -> Opt journey must use the native LightGBM model"
        );

        let opt_request = alfars_book::OptRunRequest {
            strat_fingerprint: strat.deterministic_fingerprint.clone(),
            rebalance_at: alfars_core::temporal::Timestamp::from_civil_utc(2024, 5, 20, 7, 0, 0, 0)
                .unwrap(),
            previous_run: None,
            universe_name: "hs300_rust_opt".into(),
            return_dataset_name: "stock_1d".into(),
            style_set: alfars_book::ChinaStyleExposureSet {
                dimensions: release_ids
                    .into_iter()
                    .enumerate()
                    .map(
                        |(index, release_id)| alfars_book::ChinaStyleExposureDimension {
                            name: format!("expr_style_{index}"),
                            release_id,
                            preprocess: alfars_risk::ExposurePreprocessDeclaration {
                                winsorize_quantile: Some(0.01),
                                standardize: true,
                            },
                        },
                    )
                    .collect(),
            },
            covariance: alfars_risk::LedoitWolfDeclaration {
                lookback_sessions: 2,
                minimum_observations: 2,
            },
            objective: alfars_book::NeutralObjectiveDeclaration {
                risk_aversion: 1.0,
                turnover_l2: 0.0,
                regularization_l2: 1e-6,
            },
            solver: alfars_book::ClarabelSolverDeclaration {
                tolerance: 1e-14,
                max_iterations: 500,
            },
            constraints: alfars_book::NeutralConstraintDeclaration {
                max_position: Some(0.1),
                industry_neutral: true,
                style_neutral: true,
            },
            max_task_allocation_bytes: 2 * 1024 * 1024 * 1024,
        };
        let opt_preparation = lab
            .prepare_opt(opt_request)
            .expect("prepare public Opt owner");
        let completed = lab
            .complete_opt(&opt_preparation)
            .expect("complete public Opt owner");
        let reopened = lab.get_opt(completed.id()).expect("restart-recompute Opt");
        assert_eq!(reopened, completed);
        assert_eq!(reopened.comparison().status(), "solved");
        assert_eq!(
            reopened.book().weights_artifact(),
            reopened.weights_artifact().as_str()
        );
        let portfolio = crate::scheduler::run_portfolio(&[
            serde_json::json!({ "fingerprint": reopened.book().fingerprint() }).to_string(),
        ])
        .expect("assemble the accepted T4 single-book Portfolio identity");
        let record: crate::records::PortfolioRecord = serde_json::from_str(
            portfolio
                .strip_prefix("portfolio:")
                .expect("portfolio artifact prefix"),
        )
        .expect("portfolio owner wire");
        assert_eq!(record.book_fingerprint, reopened.book().fingerprint());
        RealOptFixture {
            lab,
            run: reopened,
            recursive_run: None,
            account_run: None,
            _directory: directory,
        }
    }

    #[cfg(target_os = "linux")]
    pub fn real_opt_fixture() -> std::sync::MutexGuard<'static, RealOptFixture> {
        REAL_OPT_FIXTURE
            .get_or_init(|| std::sync::Mutex::new(build_real_opt_fixture()))
            .lock()
            .expect("real Opt fixture lock")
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
            alfars_core::temporal::Date::from_civil(2024, 6, 14).expect("corporate-action date");
        let corporate_window =
            alfars_core::temporal::DateRange::new(corporate_date, corporate_date)
                .expect("single authentic corporate-action session");
        let corporate_instrument = alfars_data::sources::stable_instrument_id("600406.SH");
        let corporate_visibility = alfars_core::temporal::VisibilityCtx::Research(
            alfars_core::temporal::ResearchCtx::new(
                alfars_core::temporal::ResearchCutoff::at(
                    alfars_core::temporal::Timestamp::from_civil_utc(
                        2026, 8, 27, 23, 59, 59, 999_999,
                    )
                    .expect("account research cutoff"),
                ),
                0,
            ),
        );
        let corporate_owner = fixture
            .lab
            .data_env
            .as_ref()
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
                alfars_core::temporal::Timestamp::from_civil_utc(2026, 8, 28, 12, 0, 0, 0)
                    .expect("different Lab session cutoff"),
            )
            .expect("move the Lab session beyond the request-owned cutoff");
        let rebalance_date = fixture.run.book().rebalance_dates()[0].date();
        let request = alfars_executor::AccountBacktestRequest {
            ordered_opt_runs: vec![fixture.run.id().clone()],
            window: alfars_core::temporal::DateRange::new(rebalance_date, rebalance_date)
                .expect("single-session account window"),
            research_cutoff: alfars_core::temporal::Timestamp::from_civil_utc(
                2026, 8, 27, 23, 59, 59, 999_999,
            )
            .expect("account research cutoff"),
            data: alfars_executor::AccountDataAuthorityDecl {
                market_dataset: "stock_1d".into(),
                rule_catalog: "cn_cash_equity_v1".into(),
            },
            initial_cash: 10_000_000.0,
            execution: alfars_executor::AccountExecutionDecl {
                benchmark: alfars_executor::AccountBarBenchmark::CanonicalDailyVwap,
                cost: alfars_executor::AccountCostDecl {
                    commission_rate: 0.0003,
                    minimum_commission: 5.0,
                    fixed_fee_per_execution_event: 0.0,
                    sell_stamp_rate: 0.0005,
                    impact: alfars_executor::AccountImpactDecl::FlatBps { adverse_bps: 2.0 },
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
    fn lab_strat_to_neutral_book_real_data_restart() {
        let fixture = real_opt_fixture();
        let reopened = fixture
            .lab
            .get_opt(fixture.run.id())
            .expect("repeat complete owner restart");
        assert_eq!(reopened, fixture.run);
        assert_eq!(reopened.comparison().status(), "solved");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn strat_committed_downstream_restart_without_current_state() {
        let mut fixture = real_opt_fixture();
        let strat_fingerprint = fixture.run.strat_fingerprint.clone();
        let retained_data = fixture.lab.data_env.take();
        let retained_warehouse = fixture.lab.factor_warehouse.take();
        let retained_profile = fixture.lab.factor_research_profile.take();
        let replay = fixture.lab.reopen_strat_committed_for_portfolio(
            &strat_fingerprint,
            256 * 1024 * 1024,
            2 * 1024 * 1024 * 1024,
            0,
        );
        fixture.lab.data_env = retained_data;
        fixture.lab.factor_warehouse = retained_warehouse;
        fixture.lab.factor_research_profile = retained_profile;
        replay.expect("committed Strat endpoint replay needs no current Data/config/warehouse");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn opt_restart_foreign_endpoint_and_edge_reject() {
        let fixture = real_opt_fixture();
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
    fn opt_book_weight_artifact_identity_and_prior_run_restart() {
        let mut fixture = real_opt_fixture();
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
    fn lab_opt_to_account_backtest_real_data_restart() {
        let mut fixture = real_opt_fixture();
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

        let retained_data = fixture.lab.data_env.take();
        let retained_warehouse = fixture.lab.factor_warehouse.take();
        let retained_profile = fixture.lab.factor_research_profile.take();
        let owner_only = fixture
            .lab
            .get_account_backtest(completed.id())
            .expect("T3 restart uses only committed owners, not current Data/config/warehouse");
        assert_eq!(owner_only, completed);
        fixture.lab.data_env = retained_data;
        fixture.lab.factor_warehouse = retained_warehouse;
        fixture.lab.factor_research_profile = retained_profile;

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
            Err(super::LabError::ResourceLimit { .. })
        ));
    }
}
