//! CR-082 owner-complete Strat orchestration.

use std::borrow::Cow;
use std::collections::HashMap;

use crate::Sha256Hasher;
use alfars_contracts::alpha::signal::SignalValues;
use alfars_core::codec::canonical_json::canonical_json_exact_len;
use alfars_core::codec::json::{JsonError, JsonLimits, deserialize_json_bounded};
use alfars_core::time::{DateRange, TradingDate};
use alfars_data::legacy::research::LabelMissingReason;
use alfars_diag::{StratBenchmarkComparison, StratBenchmarkInput, compare_strat_benchmarks};
use alfars_persistence::{Checkpoint, CheckpointInsert, PersistenceError};
use alfars_strat::legacy::factor_warehouse::{
    BuiltinMethod, LgbmArtifactSeries, ModelHyperparams, ModelId, ModelParams, ModelSnapshot,
    ModelVersion, NATIVE_LGBM_MODEL_ID, OwnerFactorPanel, StratCommonLabel, StratInputSnapshot,
    StratLabelEvidenceView, StratOwnerSynthesisRecord, StratPreparation, StratRecord,
    StratResourceDimensions, StratResourcePlan, StratRunRequest, StratTrainingBatch,
    StratTrainingLayout, SynthesisMethod, SynthesisVersionGovernance, WeightVersion,
    predict_lgbm_window, synthesize_owner_builtin, train_native_lightgbm_series,
};
use alfars_strat::{DateWalkForwardChunk, FactorPanelView, StratStage, walk_forward_windows};

use super::strat_model_versions_slot;
use crate::error::LabError;
use crate::legacy::factor_warehouse::{self, warehouse_state};
use crate::legacy::task_graph::lab_methods::{empty_factor_registry, factor_registry_ref};
use crate::session::AlfarsLab;

pub(crate) const STRAT_RUN_KEY_PREFIX: &str = "lab.strat.run.";
pub(crate) const STRAT_INPUT_KEY_PREFIX: &str = "lab.strat.input.";
pub(crate) const STRAT_LABEL_KEY_PREFIX: &str = "lab.strat.label.";
pub(crate) const STRAT_COMPARISON_KEY_PREFIX: &str = "lab.strat.diag.";
pub(crate) const STRAT_REFERENCE_KEY_PREFIX: &str = "lab.strat.reference.";
pub(crate) const STRAT_MODEL_KEY_PREFIX: &str = "lab.strat.model.";
pub(crate) const STRAT_RUN_CODEC: &str = "alfars-strat-run-raw-json-v1";
pub(crate) const STRAT_INPUT_CODEC: &str = "alfars-strat-input-raw-json-v1";
pub(crate) const STRAT_LABEL_CODEC: &str = "alfars-strat-common-label-raw-json-v1";
pub(crate) const STRAT_COMPARISON_CODEC: &str = "alfars-strat-comparison-raw-json-v1";
pub(crate) const STRAT_REFERENCE_CODEC: &str = "alfars-strat-reference-raw-json-v1";
pub(crate) const STRAT_MODEL_CODEC: &str = "alfars-strat-model-raw-json-v1";

struct ReplayedStratRequest {
    snapshot: StratInputSnapshot,
    common_label: StratCommonLabel,
    panels: Vec<OwnerFactorPanel>,
    decisions: Vec<alfars_contracts::domain_ids::audit::DecisionEventId>,
}

struct ReplayedBuiltinStrat {
    equal_version: WeightVersion,
    equal_signal: SignalValues,
    ic_version: WeightVersion,
    ic_signal: SignalValues,
    inverse_version: WeightVersion,
    inverse_signal: SignalValues,
}

/// One fully validated, source-state-free Strat owner closure.
///
/// The bundle walker consumes this projection so the same exact owner bytes
/// are not decoded a second time merely to derive checkpoint endpoints.
pub(crate) struct CommittedStratProjection {
    pub(crate) run: StratRecord,
    pub(crate) input: StratInputSnapshot,
    pub(crate) common_label: StratCommonLabel,
    pub(crate) comparison: StratBenchmarkComparison,
    pub(crate) reference: Option<StratTrainingBatch>,
    pub(crate) model: Option<LgbmArtifactSeries>,
    pub(crate) replay_phase_bytes: usize,
}

impl CommittedStratProjection {
    pub(crate) fn visit_materialized_endpoints(
        &self,
        mut visit: impl FnMut(&'static str, &str, &'static str),
    ) {
        visit(
            STRAT_RUN_KEY_PREFIX,
            &self.run.deterministic_fingerprint,
            STRAT_RUN_CODEC,
        );
        visit(
            STRAT_INPUT_KEY_PREFIX,
            &self.run.preparation_id,
            STRAT_INPUT_CODEC,
        );
        visit(
            STRAT_LABEL_KEY_PREFIX,
            &self.common_label.deterministic_fingerprint,
            STRAT_LABEL_CODEC,
        );
        visit(
            STRAT_COMPARISON_KEY_PREFIX,
            &self.comparison.deterministic_fingerprint,
            STRAT_COMPARISON_CODEC,
        );
        if self.reference.is_some() {
            visit(
                STRAT_REFERENCE_KEY_PREFIX,
                &self.run.preparation_id,
                STRAT_REFERENCE_CODEC,
            );
        }
        if let Some(model) = self.model.as_ref() {
            visit(
                STRAT_MODEL_KEY_PREFIX,
                &model.deterministic_fingerprint,
                STRAT_MODEL_CODEC,
            );
        }
    }
}

type RecomputedStratSubject = (
    SignalValues,
    Vec<ModelVersion>,
    Option<String>,
    Option<(u64, String)>,
);

fn strat_error(error: alfars_strat::StratError) -> LabError {
    LabError::Strat(error)
}

fn persistence_error(label: &str, error: PersistenceError) -> LabError {
    AlfarsLab::map_persistence_error(error, |error| {
        LabError::Internal(format!("{label}: {error}"))
    })
}

fn put_exact<T: serde::Serialize>(lab: &AlfarsLab, key: String, value: &T) -> Result<(), LabError> {
    let bytes = serde_json::to_vec(value)
        .map_err(|error| LabError::Internal(format!("Strat owner encode failed: {error}")))?;
    lab.checkpoint_store()
        .insert_if_absent_exact(&Checkpoint::new(key), &bytes)
        .map(|_: CheckpointInsert| ())
        .map_err(|error| persistence_error("Strat immutable checkpoint", error))
}

fn load_owner<T: serde::de::DeserializeOwned>(lab: &AlfarsLab, key: String) -> Result<T, LabError> {
    let bytes = lab
        .checkpoint_store()
        .load(&Checkpoint::new(key))
        .map_err(|error| persistence_error("Strat owner load", error))?;
    serde_json::from_slice(&bytes)
        .map_err(|error| LabError::Internal(format!("Strat owner decode failed: {error}")))
}

fn committed_strat_json_error(context: &'static str, error: impl std::fmt::Display) -> LabError {
    LabError::ResourceLimit {
        detail: format!("committed Strat {context}: {error}"),
    }
}

fn decode_committed_strat_owner_bytes<T>(
    bytes: Cow<'_, [u8]>,
    artifact_cap: usize,
    budget_remaining: usize,
) -> Result<(T, usize, usize), LabError>
where
    T: serde::de::DeserializeOwned + serde::Serialize,
{
    let encoded_len = bytes.len();
    if encoded_len > artifact_cap {
        return Err(LabError::ResourceLimit {
            detail: format!(
                "committed Strat owner requires {encoded_len} bytes above the {artifact_cap}-byte artifact cap",
            ),
        });
    }
    if encoded_len > budget_remaining {
        return Err(LabError::ResourceLimit {
            detail: format!(
                "committed Strat owner requires {encoded_len} bytes above the {budget_remaining}-byte task budget",
            ),
        });
    }
    let owner: T = deserialize_json_bounded(
        bytes.as_ref(),
        JsonLimits {
            max_input_bytes: artifact_cap.min(budget_remaining),
            max_depth: 128,
        },
    )
    .map_err(|error| match error {
        JsonError::InputTooLarge { .. } | JsonError::DepthLimitExceeded { .. } => {
            committed_strat_json_error("bounded JSON preflight", error)
        }
        JsonError::DuplicateKey { .. } | JsonError::InvalidJson(_) => {
            strat_error(alfars_strat::StratError::OwnerMismatch {
                detail: format!("committed Strat owner is not exact JSON: {error}"),
            })
        }
    })?;
    let logical_live = canonical_json_exact_len(&owner)
        .map_err(|error| committed_strat_json_error("decoded-owner accounting failed", error))?;
    if logical_live > budget_remaining {
        return Err(LabError::ResourceLimit {
            detail: format!(
                "committed Strat decoded owner requires {logical_live} bytes above the {budget_remaining}-byte task budget",
            ),
        });
    }
    Ok((owner, logical_live, encoded_len))
}

fn committed_strat_signal_fingerprint(signal: &SignalValues) -> Result<String, LabError> {
    let bytes = serde_json::to_vec(signal)
        .map_err(|error| LabError::Internal(format!("Strat signal encode failed: {error}")))?;
    let mut hash = Sha256Hasher::new();
    hash.update(b"alfars.strat-signal\0");
    hash.update((bytes.len() as u64).to_be_bytes());
    hash.update(bytes);
    Ok(hash.finalize_hex())
}

fn committed_json_string_map_matches(
    value: Option<&serde_json::Value>,
    expected: &std::collections::BTreeMap<String, String>,
) -> bool {
    let Some(object) = value.and_then(serde_json::Value::as_object) else {
        return false;
    };
    object.len() == expected.len()
        && expected.iter().all(|(key, expected_value)| {
            object.get(key).and_then(serde_json::Value::as_str) == Some(expected_value.as_str())
        })
}

fn selected_rows(dates: &[TradingDate], window: DateRange) -> Vec<usize> {
    dates
        .iter()
        .enumerate()
        .filter_map(|(index, date)| {
            (*date >= TradingDate::from(window.start()) && *date <= TradingDate::from(window.end()))
                .then_some(index)
        })
        .collect()
}

fn derive_resource_plan(
    replay: &ReplayedStratRequest,
    request: &StratRunRequest,
) -> Result<StratResourcePlan, LabError> {
    let (fit_rows, inference_rows, window_count) =
        resource_schedule_dimensions(&replay.snapshot.dates, request)?;
    StratResourcePlan::derive(
        StratResourceDimensions {
            release_count: request.release_ids.len(),
            date_count: replay.snapshot.dates.len(),
            instrument_count: replay.snapshot.instruments.len(),
            fit_rows,
            inference_rows,
            window_count,
        },
        request.lgbm.as_ref(),
        request.max_task_allocation_bytes,
    )
    .map_err(strat_error)
}

fn resource_schedule_dimensions(
    dates: &[TradingDate],
    request: &StratRunRequest,
) -> Result<(usize, usize, usize), LabError> {
    let inference_rows = selected_rows(dates, request.inference_window).len();
    let (fit_rows, window_count) = match &request.lgbm {
        Some(training) => {
            let windows = walk_forward_windows(
                dates,
                request.fit_window,
                request.inference_window,
                training.cadence_days,
            )
            .map_err(strat_error)?;
            let maximum_fit_rows = maximum_walk_forward_fit_rows(dates, &windows)?;
            (maximum_fit_rows, windows.len())
        }
        None => (selected_rows(dates, request.fit_window).len(), 0),
    };
    Ok((fit_rows, inference_rows, window_count))
}

fn maximum_walk_forward_fit_rows(
    dates: &[TradingDate],
    windows: &[DateWalkForwardChunk],
) -> Result<usize, LabError> {
    windows
        .iter()
        .map(|window| selected_rows(dates, window.training_window).len())
        .max()
        .ok_or_else(|| {
            strat_error(alfars_strat::StratError::InvalidRequest {
                detail: "walk-forward schedule has no training window".into(),
            })
        })
}

fn materialize_training_batch(
    replay: &ReplayedStratRequest,
    request: &StratRunRequest,
    plan: StratResourcePlan,
) -> Result<Option<StratTrainingBatch>, LabError> {
    request
        .lgbm
        .clone()
        .map(|training| {
            let mut factor_values = Vec::new();
            let mut factor_missing = Vec::new();
            for panel in &replay.panels {
                factor_values.extend_from_slice(&panel.values);
                factor_missing.extend_from_slice(&panel.missing);
            }
            let batch = StratTrainingBatch {
                format_version: 1,
                preparation_id: replay.snapshot.deterministic_fingerprint.clone(),
                feature_release_ids: request.release_ids.clone(),
                dates: replay.snapshot.dates.clone(),
                instruments: replay.snapshot.instruments.clone(),
                layout: StratTrainingLayout::FactorDateInstrumentC,
                factor_values,
                factor_missing,
                labels: replay.common_label.values.clone(),
                label_missing: replay.common_label.missing.clone(),
                fit_window: request.fit_window,
                inference_window: request.inference_window,
                training,
                resource_plan: plan,
                deterministic_fingerprint: String::new(),
            }
            .seal()
            .map_err(strat_error)?;
            let encoded_len = serde_json::to_vec(&batch)
                .map_err(|error| {
                    LabError::Internal(format!("Strat reference encode failed: {error}"))
                })?
                .len();
            if encoded_len > batch.resource_plan.maximum_reference_bytes as usize {
                return Err(strat_error(alfars_strat::StratError::ResourceLimit {
                    requested: encoded_len as u64,
                    limit: batch.resource_plan.maximum_reference_bytes,
                    stage: StratStage::OwnerEncoding,
                }));
            }
            Ok(batch)
        })
        .transpose()
}

fn signal_values_exact(left: &SignalValues, right: &SignalValues) -> bool {
    left.rows == right.rows
        && left.instruments == right.instruments
        && left.missing == right.missing
        && left.values.len() == right.values.len()
        && left
            .values
            .iter()
            .zip(&right.values)
            .all(|(left, right)| left.to_bits() == right.to_bits())
}

fn label_missing_reason_tag(reason: LabelMissingReason) -> &'static str {
    match reason {
        LabelMissingReason::OutsideParticipation => "OutsideParticipation",
        LabelMissingReason::ReturnSessionUnavailable => "ReturnSessionUnavailable",
        LabelMissingReason::CloseMissing => "CloseMissing",
        LabelMissingReason::PrevCloseMissing => "PrevCloseMissing",
        LabelMissingReason::NonfiniteOrNonpositiveClose => "NonfiniteOrNonpositiveClose",
        LabelMissingReason::NonfiniteOrNonpositivePrevClose => "NonfiniteOrNonpositivePrevClose",
    }
}

fn owner_panel_views(panels: &[OwnerFactorPanel]) -> Vec<FactorPanelView<'_>> {
    panels
        .iter()
        .map(|panel| FactorPanelView {
            dates: &panel.dates,
            instruments: &panel.instruments,
            values: &panel.values,
            missing: &panel.missing,
        })
        .collect()
}

fn record_model_version(
    versions: &mut HashMap<ModelId, Vec<ModelVersion>>,
    version: ModelVersion,
) -> Result<(), LabError> {
    if version.model.as_str() != NATIVE_LGBM_MODEL_ID {
        return Err(strat_error(alfars_strat::StratError::OwnerMismatch {
            detail: format!("unknown Strat model {:?}", version.model.as_str()),
        }));
    }
    let chain = versions.entry(version.model.clone()).or_default();
    if let Some(existing) = chain.iter().find(|item| item.id == version.id) {
        if existing == &version {
            return Ok(());
        }
        return Err(strat_error(alfars_strat::StratError::OwnerMismatch {
            detail: "same model-version id has different bytes".into(),
        }));
    }
    if let Some(predecessor) = version.record.supersedes()
        && !chain.iter().any(|item| &item.id == predecessor)
    {
        return Err(strat_error(alfars_strat::StratError::OwnerMismatch {
            detail: "model-version predecessor is absent".into(),
        }));
    }
    chain.push(version);
    Ok(())
}

pub(super) fn strat_input_snapshot_impl(
    lab: &AlfarsLab,
    record: &StratRecord,
) -> Result<StratInputSnapshot, LabError> {
    lab.strat_input_snapshot_inner(record)
}

pub(super) fn prepare_strat_impl(
    lab: &mut AlfarsLab,
    request: StratRunRequest,
) -> Result<StratPreparation, LabError> {
    lab.prepare_strat_inner(request)
}

pub(super) fn complete_strat_impl(
    lab: &mut AlfarsLab,
    preparation_id: &str,
) -> Result<StratRecord, LabError> {
    lab.complete_strat_inner(preparation_id)
}

pub(super) fn get_strat_impl(lab: &AlfarsLab, fingerprint: &str) -> Result<StratRecord, LabError> {
    lab.get_strat_inner(fingerprint)
}

pub(super) fn committed_strat_impl(
    lab: &AlfarsLab,
    fingerprint: &str,
    max_artifact_bytes: usize,
    max_task_allocation_bytes: usize,
) -> Result<StratRecord, LabError> {
    lab.committed_strat_inner(fingerprint, max_artifact_bytes, max_task_allocation_bytes)
}

pub(super) fn reopen_strat_committed_for_portfolio_impl(
    lab: &AlfarsLab,
    fingerprint: &str,
    artifact_cap: usize,
    task_cap: usize,
    retained_baseline_bytes: usize,
) -> Result<(), LabError> {
    lab.reopen_strat_committed_for_portfolio_inner(
        fingerprint,
        artifact_cap,
        task_cap,
        retained_baseline_bytes,
    )
}

pub(crate) fn committed_strat_projection(
    lab: &AlfarsLab,
    fingerprint: &str,
    artifact_cap: usize,
    task_cap: usize,
    retained_baseline_bytes: usize,
) -> Result<CommittedStratProjection, LabError> {
    lab.committed_strat_projection_inner(
        fingerprint,
        artifact_cap,
        task_cap,
        retained_baseline_bytes,
    )
}

pub(crate) fn decode_committed_strat_projection<'a, F>(
    lab: &AlfarsLab,
    fingerprint: &str,
    artifact_cap: usize,
    task_budget: usize,
    source: F,
) -> Result<CommittedStratProjection, LabError>
where
    F: FnMut(&str, usize) -> Result<Cow<'a, [u8]>, LabError>,
{
    lab.decode_committed_strat_projection_inner(fingerprint, artifact_cap, task_budget, source)
}

pub(super) fn get_strat_comparison_impl(
    lab: &AlfarsLab,
    fingerprint: &str,
) -> Result<StratBenchmarkComparison, LabError> {
    lab.get_strat_comparison_inner(fingerprint)
}

trait StratRunInternalExt {
    fn strat_input_snapshot_inner(
        &self,
        record: &StratRecord,
    ) -> Result<StratInputSnapshot, LabError>;
    fn replay_strat_request(
        &self,
        request: &StratRunRequest,
    ) -> Result<ReplayedStratRequest, LabError>;
    fn prepare_strat_inner(
        &mut self,
        request: StratRunRequest,
    ) -> Result<StratPreparation, LabError>;
    fn complete_strat_inner(&mut self, preparation_id: &str) -> Result<StratRecord, LabError>;
    fn recompute_strat_subject(
        &self,
        record: &StratRecord,
        expected: &StratInputSnapshot,
        replay: &ReplayedStratRequest,
        effective_date: TradingDate,
        builtins: &ReplayedBuiltinStrat,
    ) -> Result<RecomputedStratSubject, LabError>;
    fn replay_strat_record(&self, record: &StratRecord) -> Result<(), LabError>;
    fn get_strat_inner(&self, fingerprint: &str) -> Result<StratRecord, LabError>;
    fn committed_strat_inner(
        &self,
        fingerprint: &str,
        max_artifact_bytes: usize,
        max_task_allocation_bytes: usize,
    ) -> Result<StratRecord, LabError>;
    fn reopen_strat_committed_for_portfolio_inner(
        &self,
        fingerprint: &str,
        artifact_cap: usize,
        task_cap: usize,
        retained_baseline_bytes: usize,
    ) -> Result<(), LabError>;
    fn committed_strat_projection_inner(
        &self,
        fingerprint: &str,
        artifact_cap: usize,
        task_cap: usize,
        retained_baseline_bytes: usize,
    ) -> Result<CommittedStratProjection, LabError>;
    fn decode_committed_strat_projection_inner<'a, F>(
        &self,
        fingerprint: &str,
        artifact_cap: usize,
        task_budget: usize,
        source: F,
    ) -> Result<CommittedStratProjection, LabError>
    where
        F: FnMut(&str, usize) -> Result<Cow<'a, [u8]>, LabError>;
    fn get_strat_comparison_inner(
        &self,
        fingerprint: &str,
    ) -> Result<StratBenchmarkComparison, LabError>;
}

impl StratRunInternalExt for AlfarsLab {
    fn strat_input_snapshot_inner(
        &self,
        record: &StratRecord,
    ) -> Result<StratInputSnapshot, LabError> {
        record.validate().map_err(strat_error)?;
        let snapshot: StratInputSnapshot =
            load_owner(self, format!("lab.strat.input.{}", record.preparation_id))?;
        snapshot.validate().map_err(strat_error)?;
        if snapshot.request != record.request
            || snapshot.research_scope_id != record.research_scope_id
            || snapshot.inputs != record.inputs
            || snapshot.deterministic_fingerprint != record.preparation_id
        {
            return Err(strat_error(alfars_strat::StratError::OwnerMismatch {
                detail: "StratRecord does not exact-join its immutable input snapshot".into(),
            }));
        }
        Ok(snapshot)
    }

    fn replay_strat_request(
        &self,
        request: &StratRunRequest,
    ) -> Result<ReplayedStratRequest, LabError> {
        request.validate().map_err(strat_error)?;
        let store = warehouse_state(self)
            .and_then(|s| s.factor_warehouse.as_ref())
            .ok_or_else(|| LabError::DependencyFailed {
                task: "FactorWarehouse".into(),
                reason: "not configured".into(),
            })?;
        let mut replayed = Vec::new();
        replayed
            .try_reserve_exact(request.release_ids.len())
            .map_err(|_| LabError::ResourceLimit {
                detail: "Strat owner replay roster allocation failed".into(),
            })?;
        for release in &request.release_ids {
            let empty_registry = empty_factor_registry();
            let registry = factor_registry_ref(self).unwrap_or(&empty_registry);
            replayed.push(factor_warehouse::replay_strat_factor(
                store, registry, release,
            )?);
        }
        let first = &replayed[0];
        if replayed.iter().any(|owner| {
            owner.research_scope_id != first.research_scope_id
                || owner.calendar_fingerprint != first.calendar_fingerprint
                || owner.panel.dates != first.panel.dates
                || owner.panel.instruments != first.panel.instruments
        }) {
            return Err(strat_error(alfars_strat::StratError::OwnerMismatch {
                detail: "Strat releases do not share exact scope/calendar/axes".into(),
            }));
        }
        let fit_rows = selected_rows(&first.panel.dates, request.fit_window);
        let inference_rows = selected_rows(&first.panel.dates, request.inference_window);
        let (Some(&fit_last), Some(&inf_first)) = (fit_rows.last(), inference_rows.first()) else {
            return Err(strat_error(alfars_strat::StratError::InvalidRequest {
                detail: "fit_window.end must be the owner-calendar predecessor of inference_window.start".into(),
            }));
        };
        if fit_last.checked_add(1) != Some(inf_first)
            || first.panel.dates[fit_last] != TradingDate::from(request.fit_window.end())
            || first.panel.dates[inf_first] != TradingDate::from(request.inference_window.start())
        {
            return Err(strat_error(alfars_strat::StratError::InvalidRequest {
                detail: "fit_window.end must be the owner-calendar predecessor of inference_window.start".into(),
            }));
        }
        let binding_fingerprints = replayed
            .iter()
            .map(|owner| owner.binding.deterministic_fingerprint.clone())
            .collect::<Vec<_>>();
        let first_label_version = &first.binding.label.source_input_version;
        for owner in &replayed {
            owner.binding.label.validate().map_err(|_| {
                strat_error(alfars_strat::StratError::OwnerMismatch {
                    detail: "strict label owner is invalid".into(),
                })
            })?;
            if &owner.binding.label.source_input_version != first_label_version {
                return Err(strat_error(alfars_strat::StratError::OwnerMismatch {
                    detail: "strict labels do not share axes/panel version".into(),
                }));
            }
        }
        let missing_tag_vecs: Vec<Vec<Option<&'static str>>> = replayed
            .iter()
            .map(|owner| {
                owner
                    .binding
                    .label
                    .panel
                    .missing
                    .iter()
                    .map(|reason| reason.map(label_missing_reason_tag))
                    .collect()
            })
            .collect();
        let label_views: Vec<StratLabelEvidenceView<'_>> = replayed
            .iter()
            .zip(&missing_tag_vecs)
            .map(|(owner, tags)| StratLabelEvidenceView {
                panel_version_fingerprint: &owner.binding.label.source_input_version.fingerprint,
                dates: &owner.binding.label.panel.dates,
                instruments: &owner.binding.label.panel.instruments,
                values: &owner.binding.label.panel.values,
                missing_reason_tags: tags,
            })
            .collect();
        let common_label =
            StratCommonLabel::derive(binding_fingerprints, &label_views).map_err(strat_error)?;
        let mut snapshot = StratInputSnapshot {
            format_version: 1,
            request: request.clone(),
            research_scope_id: first.research_scope_id.clone(),
            inputs: replayed.iter().map(|owner| owner.input.clone()).collect(),
            common_label_fingerprint: common_label.deterministic_fingerprint.clone(),
            dates: first.panel.dates.clone(),
            instruments: first.panel.instruments.clone(),
            calendar_fingerprint: first.calendar_fingerprint.clone(),
            deterministic_fingerprint: String::new(),
        };
        snapshot = snapshot.seal().map_err(strat_error)?;
        let decisions = replayed
            .iter()
            .map(|owner| owner.decision_event_id.clone())
            .collect();
        Ok(ReplayedStratRequest {
            snapshot,
            common_label,
            panels: replayed.into_iter().map(|owner| owner.panel).collect(),
            decisions,
        })
    }

    fn prepare_strat_inner(
        &mut self,
        request: StratRunRequest,
    ) -> Result<StratPreparation, LabError> {
        request.validate_submission().map_err(strat_error)?;
        let replay = self.replay_strat_request(&request)?;
        let plan = derive_resource_plan(&replay, &request)?;
        let preparation_id = replay.snapshot.deterministic_fingerprint.clone();
        put_exact(
            self,
            format!(
                "lab.strat.label.{}",
                replay.common_label.deterministic_fingerprint
            ),
            &replay.common_label,
        )?;
        put_exact(
            self,
            format!("lab.strat.input.{preparation_id}"),
            &replay.snapshot,
        )?;
        let training_batch = materialize_training_batch(&replay, &request, plan)?;
        if let Some(batch) = &training_batch {
            put_exact(self, format!("lab.strat.reference.{preparation_id}"), batch)?;
        }
        Ok(StratPreparation {
            preparation_id,
            request_fingerprint: request.deterministic_fingerprint().map_err(strat_error)?,
            reference_batch: training_batch,
        })
    }

    fn complete_strat_inner(&mut self, preparation_id: &str) -> Result<StratRecord, LabError> {
        let expected: StratInputSnapshot =
            load_owner(self, format!("lab.strat.input.{preparation_id}"))?;
        expected.validate().map_err(strat_error)?;
        expected
            .request
            .validate_submission()
            .map_err(strat_error)?;
        let replay = self.replay_strat_request(&expected.request)?;
        if replay.snapshot != expected {
            return Err(strat_error(alfars_strat::StratError::OwnerMismatch {
                detail: "Strat source owners changed since preparation".into(),
            }));
        }
        let persisted_label: StratCommonLabel = load_owner(
            self,
            format!("lab.strat.label.{}", expected.common_label_fingerprint),
        )?;
        if persisted_label != replay.common_label {
            return Err(strat_error(alfars_strat::StratError::OwnerMismatch {
                detail: "persisted common label differs from owner rederivation".into(),
            }));
        }
        let effective_date = *selected_rows(&expected.dates, expected.request.inference_window)
            .first()
            .and_then(|row| expected.dates.get(*row))
            .ok_or_else(|| {
                strat_error(alfars_strat::StratError::InvalidRequest {
                    detail: "inference effective date is absent".into(),
                })
            })?;
        let governance = StratOwnerSynthesisRecord {
            input_snapshot_fingerprint: expected.deterministic_fingerprint.clone(),
            ordered_release_decision_event_ids: replay.decisions.clone(),
            effective_date,
            supersedes: None,
            deterministic_fingerprint: String::new(),
        }
        .seal()
        .map_err(strat_error)?;
        let (equal_version, equal_signal) = synthesize_owner_builtin(
            &BuiltinMethod::EqualWeight,
            &replay.panels,
            &replay.common_label,
            expected.request.fit_window,
            expected.request.inference_window,
            governance.clone(),
        )
        .map_err(strat_error)?;
        let (ic_version, ic_signal) = synthesize_owner_builtin(
            &BuiltinMethod::ICWeighted {
                lookback_days: None,
            },
            &replay.panels,
            &replay.common_label,
            expected.request.fit_window,
            expected.request.inference_window,
            governance.clone(),
        )
        .map_err(strat_error)?;
        let inverse_method = BuiltinMethod::InverseVolatility {
            lookback_days: expected.request.benchmark.inverse_volatility_lookback_days,
            min_observations: expected
                .request
                .benchmark
                .inverse_volatility_min_observations,
            volatility_floor: expected.request.benchmark.inverse_volatility_floor,
        };
        let (inverse_version, inverse_signal) = synthesize_owner_builtin(
            &inverse_method,
            &replay.panels,
            &replay.common_label,
            expected.request.fit_window,
            expected.request.inference_window,
            governance.clone(),
        )
        .map_err(strat_error)?;

        let mut parameter_version = None;
        let mut model_versions = Vec::new();
        let mut model_artifact_fingerprint = None;
        let (subject, model_build): (SignalValues, Option<(u64, String)>) = match &expected
            .request
            .method
        {
            SynthesisMethod::Builtin(BuiltinMethod::EqualWeight) => {
                parameter_version = Some(equal_version);
                (equal_signal.clone(), None)
            }
            SynthesisMethod::Builtin(BuiltinMethod::ICWeighted { .. }) => {
                parameter_version = Some(ic_version);
                (ic_signal.clone(), None)
            }
            SynthesisMethod::Builtin(BuiltinMethod::InverseVolatility { .. }) => {
                parameter_version = Some(inverse_version);
                (inverse_signal.clone(), None)
            }
            SynthesisMethod::Model(model_id) => {
                let training = expected.request.lgbm.as_ref().ok_or_else(|| {
                    strat_error(alfars_strat::StratError::InvalidRequest {
                        detail: "model request lacks LightGBM declaration".into(),
                    })
                })?;
                let windows = walk_forward_windows(
                    &expected.dates,
                    expected.request.fit_window,
                    expected.request.inference_window,
                    training.cadence_days,
                )
                .map_err(strat_error)?;
                let plan = derive_resource_plan(&replay, &expected.request)?;
                let training_batch = materialize_training_batch(&replay, &expected.request, plan)?
                    .ok_or_else(|| {
                        strat_error(alfars_strat::StratError::OwnerMismatch {
                            detail: "native LightGBM owner batch is absent".into(),
                        })
                    })?;
                let series =
                    train_native_lightgbm_series(&training_batch, &windows).map_err(strat_error)?;
                series
                    .validate(
                        preparation_id,
                        training,
                        replay.panels.len(),
                        expected.instruments.len(),
                        &windows,
                    )
                    .map_err(strat_error)?;
                put_exact(
                    self,
                    format!("lab.strat.model.{}", series.deterministic_fingerprint),
                    &series,
                )?;
                let persisted_series: LgbmArtifactSeries = load_owner(
                    self,
                    format!("lab.strat.model.{}", series.deterministic_fingerprint),
                )?;
                model_artifact_fingerprint = Some(series.deterministic_fingerprint.clone());
                let feature_views = owner_panel_views(&replay.panels);
                let mut combined_values = Vec::new();
                let mut combined_missing = Vec::new();
                let mut combined_dates = Vec::new();
                let mut predecessor = None;
                for (
                    ordinal,
                    (
                        DateWalkForwardChunk {
                            training_window,
                            inference_window,
                            ..
                        },
                        artifact,
                    ),
                ) in windows.iter().zip(&series.windows).enumerate()
                {
                    let mut hyperparams = ModelHyperparams::new();
                    hyperparams.insert(
                        "parameters",
                        serde_json::to_value(&training.parameters).map_err(|error| {
                            LabError::Internal(format!(
                                "LightGBM parameters encode failed: {error}"
                            ))
                        })?,
                    );
                    hyperparams.insert("cadence_days", training.cadence_days.into());
                    let mut params = ModelParams::new();
                    params.insert(
                        "series_fingerprint",
                        series.deterministic_fingerprint.clone().into(),
                    );
                    params.insert("window_ordinal", (ordinal as u64).into());
                    params.insert(
                        "model_fingerprint",
                        artifact.deterministic_fingerprint.clone().into(),
                    );
                    let snapshot = ModelSnapshot::new(
                        &training.producer_code_hash,
                        *training_window,
                        hyperparams,
                        training.seed,
                        &training.package_version,
                        params,
                    );
                    let window_governance = StratOwnerSynthesisRecord {
                        input_snapshot_fingerprint: expected.deterministic_fingerprint.clone(),
                        ordered_release_decision_event_ids: replay.decisions.clone(),
                        effective_date,
                        supersedes: predecessor.clone(),
                        deterministic_fingerprint: String::new(),
                    }
                    .seal()
                    .map_err(strat_error)?;
                    let version = ModelVersion::from_native_artifact(
                        model_id.clone(),
                        snapshot,
                        window_governance,
                    )
                    .map_err(strat_error)?;
                    predecessor = Some(version.id.clone());
                    {
                        let versions_slot = strat_model_versions_slot(self)?;
                        let mut versions_guard = versions_slot.versions.lock().map_err(|_| {
                            LabError::Internal("Strat model version store poisoned".into())
                        })?;
                        record_model_version(&mut versions_guard, version.clone())?;
                    }
                    let predicted = predict_lgbm_window(
                        &persisted_series,
                        &version,
                        &feature_views,
                        *inference_window,
                    )
                    .map_err(strat_error)?;
                    combined_dates.extend(predicted.rows);
                    combined_values.extend(predicted.values);
                    combined_missing.extend(predicted.missing);
                    model_versions.push(version);
                }
                let signal = SignalValues::new(
                    combined_dates,
                    expected.instruments.clone(),
                    combined_values,
                    combined_missing,
                )
                .map_err(|e| strat_error(e.into()))?;
                (
                    signal,
                    Some((training.seed, training.package_version.clone())),
                )
            }
            _ => {
                return Err(strat_error(alfars_strat::StratError::InvalidRequest {
                    detail: "unsupported CR-082 synthesis method".into(),
                }));
            }
        };
        expected.validate().map_err(|error| {
            LabError::Internal(format!("Strat preparation validation failed: {error:?}"))
        })?;
        replay.common_label.validate().map_err(|error| {
            LabError::Internal(format!("Strat common label validation failed: {error:?}"))
        })?;
        expected.request.benchmark.validate().map_err(|error| {
            LabError::Internal(format!("Strat benchmark declaration failed: {error:?}"))
        })?;
        let model_build_ref = model_build
            .as_ref()
            .map(|(seed, package)| (*seed, package.as_str()));
        let comparison = compare_strat_benchmarks(&StratBenchmarkInput {
            preparation_id: &expected.deterministic_fingerprint,
            research_scope_id: &expected.research_scope_id,
            inference_window: expected.request.inference_window,
            preparation_common_label_fingerprint: &expected.common_label_fingerprint,
            common_label_fingerprint: &replay.common_label.deterministic_fingerprint,
            label_dates: &replay.common_label.dates,
            label_instruments: &replay.common_label.instruments,
            label_values: &replay.common_label.values,
            subject: &subject,
            equal_weight: &equal_signal,
            ic_weighted: &ic_signal,
            inverse_volatility: &inverse_signal,
            minimum_pairs_per_date: expected.request.benchmark.minimum_pairs_per_date,
            model_build: model_build_ref,
        })
        .map_err(|error| LabError::Internal(format!("Strat Diag comparison failed: {error:?}")))?;
        put_exact(
            self,
            format!("lab.strat.diag.{}", comparison.deterministic_fingerprint),
            &comparison,
        )?;
        let record = StratRecord {
            format_version: 1,
            preparation_id: preparation_id.to_string(),
            request: expected.request.clone(),
            research_scope_id: expected.research_scope_id.clone(),
            inputs: expected.inputs.clone(),
            parameter_version,
            model_versions,
            model_artifact_fingerprint,
            signal: subject,
            benchmark_comparison_fingerprint: comparison.deterministic_fingerprint,
            deterministic_fingerprint: String::new(),
        }
        .seal()
        .map_err(strat_error)?;
        put_exact(
            self,
            format!("lab.strat.run.{}", record.deterministic_fingerprint),
            &record,
        )?;
        self.replay_strat_record(&record)?;
        Ok(record)
    }

    fn recompute_strat_subject(
        &self,
        record: &StratRecord,
        expected: &StratInputSnapshot,
        replay: &ReplayedStratRequest,
        effective_date: TradingDate,
        builtins: &ReplayedBuiltinStrat,
    ) -> Result<RecomputedStratSubject, LabError> {
        match &expected.request.method {
            SynthesisMethod::Builtin(BuiltinMethod::EqualWeight) => {
                if record.parameter_version.as_ref() != Some(&builtins.equal_version) {
                    return Err(strat_error(alfars_strat::StratError::OwnerMismatch {
                        detail: "equal-weight parameter version changed on restart".into(),
                    }));
                }
                Ok((builtins.equal_signal.clone(), Vec::new(), None, None))
            }
            SynthesisMethod::Builtin(BuiltinMethod::ICWeighted { .. }) => {
                if record.parameter_version.as_ref() != Some(&builtins.ic_version) {
                    return Err(strat_error(alfars_strat::StratError::OwnerMismatch {
                        detail: "IC-weighted parameter version changed on restart".into(),
                    }));
                }
                Ok((builtins.ic_signal.clone(), Vec::new(), None, None))
            }
            SynthesisMethod::Builtin(BuiltinMethod::InverseVolatility { .. }) => {
                if record.parameter_version.as_ref() != Some(&builtins.inverse_version) {
                    return Err(strat_error(alfars_strat::StratError::OwnerMismatch {
                        detail: "inverse-volatility parameter version changed on restart".into(),
                    }));
                }
                Ok((builtins.inverse_signal.clone(), Vec::new(), None, None))
            }
            SynthesisMethod::Model(model_id) => {
                let training = expected.request.lgbm.as_ref().ok_or_else(|| {
                    strat_error(alfars_strat::StratError::OwnerMismatch {
                        detail: "model restart lacks its training declaration".into(),
                    })
                })?;
                let fingerprint = record.model_artifact_fingerprint.as_ref().ok_or_else(|| {
                    strat_error(alfars_strat::StratError::OwnerMismatch {
                        detail: "model restart lacks its artifact fingerprint".into(),
                    })
                })?;
                let series: LgbmArtifactSeries =
                    load_owner(self, format!("lab.strat.model.{fingerprint}"))?;
                let windows = walk_forward_windows(
                    &expected.dates,
                    expected.request.fit_window,
                    expected.request.inference_window,
                    training.cadence_days,
                )
                .map_err(strat_error)?;
                series
                    .validate(
                        &record.preparation_id,
                        training,
                        replay.panels.len(),
                        expected.instruments.len(),
                        &windows,
                    )
                    .map_err(strat_error)?;
                if series.deterministic_fingerprint != *fingerprint {
                    return Err(strat_error(alfars_strat::StratError::OwnerMismatch {
                        detail: "model artifact key changed on restart".into(),
                    }));
                }
                let feature_views = owner_panel_views(&replay.panels);
                let mut versions = Vec::new();
                let mut rows = Vec::new();
                let mut values = Vec::new();
                let mut missing = Vec::new();
                let mut predecessor = None;
                for (
                    ordinal,
                    (
                        DateWalkForwardChunk {
                            training_window,
                            inference_window,
                            ..
                        },
                        artifact,
                    ),
                ) in windows.iter().zip(&series.windows).enumerate()
                {
                    let mut hyperparams = ModelHyperparams::new();
                    hyperparams.insert(
                        "parameters",
                        serde_json::to_value(&training.parameters).map_err(|error| {
                            LabError::Internal(format!(
                                "LightGBM parameters encode failed: {error}"
                            ))
                        })?,
                    );
                    hyperparams.insert("cadence_days", training.cadence_days.into());
                    let mut params = ModelParams::new();
                    params.insert(
                        "series_fingerprint",
                        series.deterministic_fingerprint.clone().into(),
                    );
                    params.insert("window_ordinal", (ordinal as u64).into());
                    params.insert(
                        "model_fingerprint",
                        artifact.deterministic_fingerprint.clone().into(),
                    );
                    let snapshot = ModelSnapshot::new(
                        &training.producer_code_hash,
                        *training_window,
                        hyperparams,
                        training.seed,
                        &training.package_version,
                        params,
                    );
                    let governance = StratOwnerSynthesisRecord {
                        input_snapshot_fingerprint: expected.deterministic_fingerprint.clone(),
                        ordered_release_decision_event_ids: replay.decisions.clone(),
                        effective_date,
                        supersedes: predecessor.clone(),
                        deterministic_fingerprint: String::new(),
                    }
                    .seal()
                    .map_err(strat_error)?;
                    let version =
                        ModelVersion::from_native_artifact(model_id.clone(), snapshot, governance)
                            .map_err(strat_error)?;
                    predecessor = Some(version.id.clone());
                    {
                        let versions_slot = strat_model_versions_slot(self)?;
                        let mut versions_guard = versions_slot.versions.lock().map_err(|_| {
                            LabError::Internal("Strat model version store poisoned".into())
                        })?;
                        record_model_version(&mut versions_guard, version.clone())?;
                    }
                    let predicted =
                        predict_lgbm_window(&series, &version, &feature_views, *inference_window)
                            .map_err(strat_error)?;
                    rows.extend(predicted.rows);
                    values.extend(predicted.values);
                    missing.extend(predicted.missing);
                    versions.push(version);
                }
                Ok((
                    SignalValues::new(rows, expected.instruments.clone(), values, missing)
                        .map_err(|e| strat_error(e.into()))?,
                    versions,
                    Some(fingerprint.clone()),
                    Some((training.seed, training.package_version.clone())),
                ))
            }
            _ => Err(strat_error(alfars_strat::StratError::InvalidRequest {
                detail: "unsupported CR-082 synthesis method".into(),
            })),
        }
    }

    fn replay_strat_record(&self, record: &StratRecord) -> Result<(), LabError> {
        record.validate().map_err(strat_error)?;
        let expected: StratInputSnapshot =
            load_owner(self, format!("lab.strat.input.{}", record.preparation_id))?;
        let replay = self.replay_strat_request(&record.request)?;
        if replay.snapshot != expected || expected.inputs != record.inputs {
            return Err(strat_error(alfars_strat::StratError::OwnerMismatch {
                detail: "Strat restart input owner recomputation failed".into(),
            }));
        }
        let persisted_label: StratCommonLabel = load_owner(
            self,
            format!("lab.strat.label.{}", expected.common_label_fingerprint),
        )?;
        if persisted_label != replay.common_label {
            return Err(strat_error(alfars_strat::StratError::OwnerMismatch {
                detail: "Strat restart common-label recomputation failed".into(),
            }));
        }
        let effective_date = *selected_rows(&expected.dates, expected.request.inference_window)
            .first()
            .and_then(|row| expected.dates.get(*row))
            .ok_or_else(|| {
                strat_error(alfars_strat::StratError::InvalidRequest {
                    detail: "inference effective date is absent".into(),
                })
            })?;
        let governance = StratOwnerSynthesisRecord {
            input_snapshot_fingerprint: expected.deterministic_fingerprint.clone(),
            ordered_release_decision_event_ids: replay.decisions.clone(),
            effective_date,
            supersedes: None,
            deterministic_fingerprint: String::new(),
        }
        .seal()
        .map_err(strat_error)?;
        let (equal_version, equal_signal) = synthesize_owner_builtin(
            &BuiltinMethod::EqualWeight,
            &replay.panels,
            &replay.common_label,
            expected.request.fit_window,
            expected.request.inference_window,
            governance.clone(),
        )
        .map_err(strat_error)?;
        let (ic_version, ic_signal) = synthesize_owner_builtin(
            &BuiltinMethod::ICWeighted {
                lookback_days: None,
            },
            &replay.panels,
            &replay.common_label,
            expected.request.fit_window,
            expected.request.inference_window,
            governance.clone(),
        )
        .map_err(strat_error)?;
        let inverse_method = BuiltinMethod::InverseVolatility {
            lookback_days: expected.request.benchmark.inverse_volatility_lookback_days,
            min_observations: expected
                .request
                .benchmark
                .inverse_volatility_min_observations,
            volatility_floor: expected.request.benchmark.inverse_volatility_floor,
        };
        let (inverse_version, inverse_signal) = synthesize_owner_builtin(
            &inverse_method,
            &replay.panels,
            &replay.common_label,
            expected.request.fit_window,
            expected.request.inference_window,
            governance,
        )
        .map_err(strat_error)?;
        let builtins = ReplayedBuiltinStrat {
            equal_version,
            equal_signal,
            ic_version,
            ic_signal,
            inverse_version,
            inverse_signal,
        };
        let (subject, model_versions, model_fingerprint, model_build) =
            self.recompute_strat_subject(record, &expected, &replay, effective_date, &builtins)?;
        if !signal_values_exact(&subject, &record.signal)
            || model_versions != record.model_versions
            || model_fingerprint != record.model_artifact_fingerprint
        {
            return Err(strat_error(alfars_strat::StratError::OwnerMismatch {
                detail: "Strat signal/model lineage changed on restart".into(),
            }));
        }
        let comparison: StratBenchmarkComparison = load_owner(
            self,
            format!("lab.strat.diag.{}", record.benchmark_comparison_fingerprint),
        )?;
        comparison.validate().map_err(|error| {
            LabError::Internal(format!("Strat comparison replay failed: {error:?}"))
        })?;
        expected.validate().map_err(|error| {
            LabError::Internal(format!(
                "Strat preparation replay validation failed: {error:?}"
            ))
        })?;
        replay.common_label.validate().map_err(|error| {
            LabError::Internal(format!(
                "Strat common label replay validation failed: {error:?}"
            ))
        })?;
        expected.request.benchmark.validate().map_err(|error| {
            LabError::Internal(format!(
                "Strat benchmark replay validation failed: {error:?}"
            ))
        })?;
        let model_build_ref = model_build
            .as_ref()
            .map(|(seed, package)| (*seed, package.as_str()));
        let recomputed = compare_strat_benchmarks(&StratBenchmarkInput {
            preparation_id: &expected.deterministic_fingerprint,
            research_scope_id: &expected.research_scope_id,
            inference_window: expected.request.inference_window,
            preparation_common_label_fingerprint: &expected.common_label_fingerprint,
            common_label_fingerprint: &replay.common_label.deterministic_fingerprint,
            label_dates: &replay.common_label.dates,
            label_instruments: &replay.common_label.instruments,
            label_values: &replay.common_label.values,
            subject: &subject,
            equal_weight: &builtins.equal_signal,
            ic_weighted: &builtins.ic_signal,
            inverse_volatility: &builtins.inverse_signal,
            minimum_pairs_per_date: expected.request.benchmark.minimum_pairs_per_date,
            model_build: model_build_ref,
        })
        .map_err(|error| {
            LabError::Internal(format!("Strat comparison recompute failed: {error:?}"))
        })?;
        if recomputed != comparison {
            return Err(strat_error(alfars_strat::StratError::OwnerMismatch {
                detail: "Strat comparison changed on restart".into(),
            }));
        }
        Ok(())
    }

    fn get_strat_inner(&self, fingerprint: &str) -> Result<StratRecord, LabError> {
        let record: StratRecord = load_owner(self, format!("lab.strat.run.{fingerprint}"))?;
        if record.deterministic_fingerprint != fingerprint {
            return Err(strat_error(alfars_strat::StratError::OwnerMismatch {
                detail: "Strat run key/fingerprint mismatch".into(),
            }));
        }
        self.replay_strat_record(&record)?;
        Ok(record)
    }

    fn committed_strat_inner(
        &self,
        fingerprint: &str,
        max_artifact_bytes: usize,
        max_task_allocation_bytes: usize,
    ) -> Result<StratRecord, LabError> {
        self.committed_strat_projection_inner(
            fingerprint,
            max_artifact_bytes,
            max_task_allocation_bytes,
            0,
        )
        .map(|projection| projection.run)
    }

    fn reopen_strat_committed_for_portfolio_inner(
        &self,
        fingerprint: &str,
        artifact_cap: usize,
        task_cap: usize,
        retained_baseline_bytes: usize,
    ) -> Result<(), LabError> {
        self.committed_strat_projection_inner(
            fingerprint,
            artifact_cap,
            task_cap,
            retained_baseline_bytes,
        )
        .map(|_| ())
    }

    fn committed_strat_projection_inner(
        &self,
        fingerprint: &str,
        artifact_cap: usize,
        task_cap: usize,
        retained_baseline_bytes: usize,
    ) -> Result<CommittedStratProjection, LabError> {
        if artifact_cap == 0 || task_cap == 0 || retained_baseline_bytes > task_cap {
            return Err(LabError::ResourceLimit {
                detail: "committed Strat replay received invalid resource bounds".into(),
            });
        }
        let available_task_budget = task_cap - retained_baseline_bytes;
        self.decode_committed_strat_projection_inner(
            fingerprint,
            artifact_cap,
            available_task_budget,
            |key, maximum_bytes| {
                self.checkpoint_store()
                    .load_bounded(&Checkpoint::new(key), maximum_bytes)
                    .map(Cow::Owned)
                    .map_err(|error| {
                        AlfarsLab::map_persistence_error(error, |error| match error {
                            PersistenceError::NotFound => {
                                strat_error(alfars_strat::StratError::OwnerMismatch {
                                    detail: format!("committed Strat owner {key:?} is missing"),
                                })
                            }
                            PersistenceError::LimitExceeded(detail) => {
                                LabError::ResourceLimit { detail }
                            }
                            other => persistence_error("committed Strat owner load", other),
                        })
                    })
            },
        )
    }

    /// Decode and validate one exact Strat owner closure from caller-provided
    /// checkpoint bytes. Borrowed bytes support authoritative batch snapshots;
    /// owned bytes support the normal committed lookup without a second codec.
    fn decode_committed_strat_projection_inner<'a, F>(
        &self,
        fingerprint: &str,
        artifact_cap: usize,
        task_budget: usize,
        mut source: F,
    ) -> Result<CommittedStratProjection, LabError>
    where
        F: FnMut(&str, usize) -> Result<Cow<'a, [u8]>, LabError>,
    {
        if artifact_cap == 0 || task_budget == 0 {
            return Err(LabError::ResourceLimit {
                detail: "committed Strat decoder received invalid resource bounds".into(),
            });
        }
        let mut live_bytes = 0usize;
        let mut replay_phase_bytes = 0usize;
        macro_rules! reopen_owner {
            ($owner:ty, $key:expr, $label:literal) => {{
                let key = $key;
                let available =
                    task_budget
                        .checked_sub(live_bytes)
                        .ok_or_else(|| LabError::ResourceLimit {
                            detail: concat!("committed Strat ", $label, " has no task budget")
                                .into(),
                        })?;
                let bytes = source(&key, artifact_cap.min(available))?;
                let (owner, owner_live, encoded_len): ($owner, _, _) =
                    decode_committed_strat_owner_bytes(bytes, artifact_cap, available)?;
                let step_peak = live_bytes
                    .checked_add(encoded_len.max(owner_live))
                    .ok_or_else(|| LabError::ResourceLimit {
                        detail: concat!("committed Strat ", $label, " peak overflow").into(),
                    })?;
                replay_phase_bytes = replay_phase_bytes.max(step_peak);
                live_bytes =
                    live_bytes
                        .checked_add(owner_live)
                        .ok_or_else(|| LabError::ResourceLimit {
                            detail: concat!("committed Strat ", $label, " live overflow").into(),
                        })?;
                owner
            }};
        }

        let record = reopen_owner!(
            StratRecord,
            format!("{STRAT_RUN_KEY_PREFIX}{fingerprint}"),
            "run"
        );
        record.validate().map_err(strat_error)?;
        if record.deterministic_fingerprint != fingerprint {
            return Err(strat_error(alfars_strat::StratError::OwnerMismatch {
                detail: "committed Strat run key/fingerprint mismatch".into(),
            }));
        }

        let snapshot = reopen_owner!(
            StratInputSnapshot,
            format!("{STRAT_INPUT_KEY_PREFIX}{}", record.preparation_id),
            "input snapshot"
        );
        snapshot.validate().map_err(strat_error)?;
        if snapshot.deterministic_fingerprint != record.preparation_id
            || snapshot.request != record.request
            || snapshot.research_scope_id != record.research_scope_id
            || snapshot.inputs != record.inputs
        {
            return Err(strat_error(alfars_strat::StratError::OwnerMismatch {
                detail: "committed Strat input snapshot does not exact-join its run".into(),
            }));
        }

        let label = reopen_owner!(
            StratCommonLabel,
            format!(
                "{STRAT_LABEL_KEY_PREFIX}{}",
                snapshot.common_label_fingerprint
            ),
            "common label"
        );
        label.validate().map_err(strat_error)?;
        if label.deterministic_fingerprint != snapshot.common_label_fingerprint
            || label.dates != snapshot.dates
            || label.instruments != snapshot.instruments
            || label.ordered_binding_fingerprints.len() != snapshot.inputs.len()
            || label
                .ordered_binding_fingerprints
                .iter()
                .zip(&snapshot.inputs)
                .any(|(binding, input)| binding != &input.strict_binding_fingerprint)
        {
            return Err(strat_error(alfars_strat::StratError::OwnerMismatch {
                detail: "committed Strat common-label endpoint does not exact-join its input"
                    .into(),
            }));
        }

        let signal_cells = record
            .signal
            .rows
            .len()
            .checked_mul(record.signal.instruments.len())
            .ok_or_else(|| LabError::ResourceLimit {
                detail: "committed Strat signal shape overflow".into(),
            })?;
        if record.signal.instruments != snapshot.instruments
            || record.signal.values.len() != signal_cells
            || record.signal.missing.len() != signal_cells
            || record
                .signal
                .values
                .iter()
                .zip(&record.signal.missing)
                .any(|(value, missing)| value.is_nan() && missing.is_none())
        {
            return Err(strat_error(alfars_strat::StratError::OwnerMismatch {
                detail: "committed Strat signal shape/provenance is invalid".into(),
            }));
        }

        let comparison = reopen_owner!(
            StratBenchmarkComparison,
            format!(
                "{STRAT_COMPARISON_KEY_PREFIX}{}",
                record.benchmark_comparison_fingerprint
            ),
            "comparison"
        );
        comparison.validate().map_err(|_| {
            strat_error(alfars_strat::StratError::OwnerMismatch {
                detail: "committed Strat comparison owner is invalid".into(),
            })
        })?;
        let expected_seed = record.request.lgbm.as_ref().map(|training| training.seed);
        let expected_package = record
            .request
            .lgbm
            .as_ref()
            .map(|training| training.package_version.as_str());
        if comparison.deterministic_fingerprint != record.benchmark_comparison_fingerprint
            || comparison.preparation_id != record.preparation_id
            || comparison.research_scope_id != record.research_scope_id
            || comparison.inference_window != record.request.inference_window
            || comparison.dates != record.signal.rows
            || comparison.instruments != record.signal.instruments
            || comparison.common_label_fingerprint != snapshot.common_label_fingerprint
            || comparison.subject.signal_fingerprint
                != committed_strat_signal_fingerprint(&record.signal)?
            || comparison.seed != expected_seed
            || comparison.package_version.as_deref() != expected_package
        {
            return Err(strat_error(alfars_strat::StratError::OwnerMismatch {
                detail: "committed Strat comparison does not exact-join its run".into(),
            }));
        }

        let mut reference_owner = None;
        let mut model_owner = None;
        if let Some(training) = record.request.lgbm.as_ref() {
            let reference = reopen_owner!(
                StratTrainingBatch,
                format!("{STRAT_REFERENCE_KEY_PREFIX}{}", record.preparation_id),
                "reference batch"
            );
            reference.validate().map_err(strat_error)?;
            let (fit_rows, inference_rows, window_count) =
                resource_schedule_dimensions(&snapshot.dates, &record.request)?;
            let expected_plan = StratResourcePlan::derive(
                StratResourceDimensions {
                    release_count: record.request.release_ids.len(),
                    date_count: snapshot.dates.len(),
                    instrument_count: snapshot.instruments.len(),
                    fit_rows,
                    inference_rows,
                    window_count,
                },
                Some(training),
                record.request.max_task_allocation_bytes,
            )
            .map_err(strat_error)?;
            if reference.preparation_id != record.preparation_id
                || reference.feature_release_ids != record.request.release_ids
                || reference.dates != snapshot.dates
                || reference.instruments != snapshot.instruments
                || reference.fit_window != record.request.fit_window
                || reference.inference_window != record.request.inference_window
                || reference.training != *training
                || reference.resource_plan != expected_plan
            {
                return Err(strat_error(alfars_strat::StratError::OwnerMismatch {
                    detail: "committed Strat training batch does not exact-join its run".into(),
                }));
            }

            let model_fingerprint =
                record
                    .model_artifact_fingerprint
                    .as_deref()
                    .ok_or_else(|| {
                        strat_error(alfars_strat::StratError::OwnerMismatch {
                            detail: "committed model Strat lacks its artifact fingerprint".into(),
                        })
                    })?;
            let series = reopen_owner!(
                LgbmArtifactSeries,
                format!("{STRAT_MODEL_KEY_PREFIX}{model_fingerprint}"),
                "model series"
            );
            let windows = walk_forward_windows(
                &snapshot.dates,
                record.request.fit_window,
                record.request.inference_window,
                training.cadence_days,
            )
            .map_err(strat_error)?;
            series
                .validate(
                    &record.preparation_id,
                    training,
                    record.request.release_ids.len(),
                    snapshot.instruments.len(),
                    &windows,
                )
                .map_err(strat_error)?;
            if series.deterministic_fingerprint != model_fingerprint
                || record.model_versions.len() != series.windows.len()
            {
                return Err(strat_error(alfars_strat::StratError::OwnerMismatch {
                    detail: "committed Strat model endpoint roster differs from its run".into(),
                }));
            }
            let model = match &record.request.method {
                SynthesisMethod::Model(model) => model,
                SynthesisMethod::Builtin(_) => {
                    return Err(strat_error(alfars_strat::StratError::OwnerMismatch {
                        detail: "committed Strat model endpoint has a builtin declaration".into(),
                    }));
                }
            };
            let mut previous = None;
            for (ordinal, ((version, artifact), window)) in record
                .model_versions
                .iter()
                .zip(&series.windows)
                .zip(&windows)
                .enumerate()
            {
                let governance = match &version.record {
                    SynthesisVersionGovernance::OwnerSynthesis(governance) => governance,
                    SynthesisVersionGovernance::Adjustment(_) => {
                        return Err(strat_error(alfars_strat::StratError::OwnerMismatch {
                            detail: "committed Strat model version has foreign governance".into(),
                        }));
                    }
                };
                governance.validate().map_err(strat_error)?;
                if record.model_versions[..ordinal]
                    .iter()
                    .any(|seen| seen.id == version.id)
                    || &version.model != model
                    || version.snapshot.code_commit != training.producer_code_hash()
                    || version.snapshot.data_window != window.training_window
                    || version.snapshot.seed != training.seed
                    || version.snapshot.framework_version != training.package_version
                    || !committed_json_string_map_matches(
                        version.snapshot.hyperparams.get("parameters"),
                        &training.parameters,
                    )
                    || version
                        .snapshot
                        .hyperparams
                        .get("cadence_days")
                        .and_then(serde_json::Value::as_u64)
                        != Some(training.cadence_days as u64)
                    || version
                        .snapshot
                        .params
                        .get("series_fingerprint")
                        .and_then(serde_json::Value::as_str)
                        != Some(model_fingerprint)
                    || version
                        .snapshot
                        .params
                        .get("window_ordinal")
                        .and_then(serde_json::Value::as_u64)
                        != Some(ordinal as u64)
                    || version
                        .snapshot
                        .params
                        .get("model_fingerprint")
                        .and_then(serde_json::Value::as_str)
                        != Some(artifact.deterministic_fingerprint.as_str())
                    || governance.input_snapshot_fingerprint != record.preparation_id
                    || governance.supersedes.as_ref() != previous
                {
                    return Err(strat_error(alfars_strat::StratError::OwnerMismatch {
                        detail: "committed Strat model version chain is foreign or cyclic".into(),
                    }));
                }
                previous = Some(&version.id);
            }
            reference_owner = Some(reference);
            model_owner = Some(series);
        }

        if live_bytes > task_budget {
            return Err(LabError::ResourceLimit {
                detail: format!(
                    "committed Strat projection requires {live_bytes} bytes above the {task_budget}-byte task budget"
                ),
            });
        }
        Ok(CommittedStratProjection {
            run: record,
            input: snapshot,
            common_label: label,
            comparison,
            reference: reference_owner,
            model: model_owner,
            replay_phase_bytes,
        })
    }

    fn get_strat_comparison_inner(
        &self,
        fingerprint: &str,
    ) -> Result<StratBenchmarkComparison, LabError> {
        let comparison: StratBenchmarkComparison =
            load_owner(self, format!("lab.strat.diag.{fingerprint}"))?;
        comparison
            .validate()
            .map_err(|error| LabError::Internal(format!("Strat comparison invalid: {error:?}")))?;
        if comparison.deterministic_fingerprint != fingerprint {
            return Err(strat_error(alfars_strat::StratError::OwnerMismatch {
                detail: "Strat comparison key/fingerprint mismatch".into(),
            }));
        }
        Ok(comparison)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use alfars_core::time::Date;

    use super::super::LegacyLabStratExt;
    use super::*;

    #[derive(Debug, serde::Serialize, serde::Deserialize)]
    struct StratDecodeProbe {
        cells: Vec<u64>,
    }

    #[test]
    fn committed_strat_owner_decode_reservation_failure_is_typed() {
        let bytes = serde_json::to_vec(&StratDecodeProbe { cells: vec![1] })
            .expect("probe Strat owner encode");
        let tight_cap = bytes.len().saturating_sub(1);
        let error = decode_committed_strat_owner_bytes::<StratDecodeProbe>(
            Cow::Owned(bytes),
            tight_cap,
            1024 * 1024,
        )
        .expect_err("oversized committed Strat owner must fail");
        assert!(matches!(error, LabError::ResourceLimit { .. }));
    }

    fn trading_dates() -> Vec<TradingDate> {
        [1_u64, 2, 4, 5, 8, 9]
            .into_iter()
            .map(TradingDate::from_days)
            .collect()
    }

    fn declaration() -> alfars_strat::LgbmTrainingDecl {
        alfars_strat::LgbmTrainingDecl {
            cadence_days: 2,
            parameters: BTreeMap::from([
                ("objective".into(), "regression".into()),
                ("metric".into(), "l2".into()),
                ("boosting_type".into(), "gbdt".into()),
                ("num_leaves".into(), "4".into()),
                ("max_depth".into(), "3".into()),
                ("learning_rate".into(), "0.1".into()),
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
            seed: 7,
            num_threads: 1,
            histogram_pool_size_mb: 1,
            package_version: alfars_strat::NATIVE_LGBM_PACKAGE_VERSION.into(),
            producer_code_hash: "test-build".into(),
            max_model_bytes_per_window: 1_000_000,
            max_artifact_series_bytes: 2_000_000,
        }
    }

    #[test]
    fn strat_fit_window_calendar_predecessor_exact() {
        let dates = trading_dates();
        let windows = walk_forward_windows(
            &dates,
            DateRange::new(
                Date::try_from(dates[0]).unwrap(),
                Date::try_from(dates[2]).unwrap(),
            )
            .unwrap(),
            DateRange::new(
                Date::try_from(dates[3]).unwrap(),
                Date::try_from(dates[5]).unwrap(),
            )
            .unwrap(),
            2,
        )
        .unwrap();
        assert_eq!(
            TradingDate::from(windows[0].training_window.end()),
            dates[2]
        );
        assert_eq!(
            TradingDate::from(windows[0].inference_window.start()),
            dates[3]
        );
        assert_eq!(
            TradingDate::from(windows[1].training_window.end()),
            dates[4]
        );
        assert_eq!(
            TradingDate::from(windows[1].inference_window.start()),
            dates[5]
        );
    }

    #[test]
    fn strat_lgbm_walk_forward_no_lookahead() {
        let dates = trading_dates();
        let windows = walk_forward_windows(
            &dates,
            DateRange::new(
                Date::try_from(dates[0]).unwrap(),
                Date::try_from(dates[2]).unwrap(),
            )
            .unwrap(),
            DateRange::new(
                Date::try_from(dates[3]).unwrap(),
                Date::try_from(dates[5]).unwrap(),
            )
            .unwrap(),
            2,
        )
        .unwrap();
        assert!(
            windows
                .iter()
                .all(|w| w.training_window.end() < w.inference_window.start())
        );
        assert_eq!(windows.iter().map(|w| w.inference_rows).sum::<usize>(), 3);
    }

    #[test]
    fn strat_lgbm_expanding_fit_resource_bound_exact() {
        let dates = trading_dates();
        let windows = walk_forward_windows(
            &dates,
            DateRange::new(
                Date::try_from(dates[0]).unwrap(),
                Date::try_from(dates[2]).unwrap(),
            )
            .unwrap(),
            DateRange::new(
                Date::try_from(dates[3]).unwrap(),
                Date::try_from(dates[5]).unwrap(),
            )
            .unwrap(),
            2,
        )
        .unwrap();
        assert_eq!(selected_rows(&dates, windows[0].training_window).len(), 3);
        assert_eq!(selected_rows(&dates, windows[1].training_window).len(), 5);
        assert_eq!(maximum_walk_forward_fit_rows(&dates, &windows).unwrap(), 5);
    }

    #[test]
    fn strat_lgbm_window_series_complete() {
        let dates = trading_dates();
        let windows = walk_forward_windows(
            &dates,
            DateRange::new(
                Date::try_from(dates[0]).unwrap(),
                Date::try_from(dates[2]).unwrap(),
            )
            .unwrap(),
            DateRange::new(
                Date::try_from(dates[3]).unwrap(),
                Date::try_from(dates[5]).unwrap(),
            )
            .unwrap(),
            2,
        )
        .unwrap();
        let mut series = LgbmArtifactSeries {
            format_version: 1,
            preparation_id: "preparation".into(),
            package_version: alfars_strat::NATIVE_LGBM_PACKAGE_VERSION.into(),
            producer_code_hash: "test-build".into(),
            windows: windows
                .iter()
                .enumerate()
                .map(
                    |(ordinal, w)| alfars_strat::legacy::factor_warehouse::LgbmWindowArtifact {
                        ordinal,
                        training_window: w.training_window,
                        inference_window: w.inference_window,
                        model_bytes: vec![ordinal as u8 + 1],
                        predictions: vec![Some(ordinal as f64); w.inference_rows * 2],
                        feature_importance: vec![1.0, 2.0],
                        deterministic_fingerprint: String::new(),
                    },
                )
                .collect(),
            deterministic_fingerprint: String::new(),
        };
        series = series.seal().unwrap();
        series
            .validate("preparation", &declaration(), 2, 2, &windows)
            .unwrap();
        assert_eq!(series.windows.len(), windows.len());
    }

    #[test]
    fn strat_model_version_chain_validation_exact() {
        use alfars_contracts::domain_ids::audit::DecisionEventId;
        use alfars_strat::legacy::factor_warehouse::{
            SynthesisParamVersionId, native_lightgbm_model_id,
        };

        let make_ver = |supersedes: Option<SynthesisParamVersionId>, seed: u64| {
            let gov = StratOwnerSynthesisRecord {
                input_snapshot_fingerprint: "a".repeat(64),
                ordered_release_decision_event_ids: vec![
                    DecisionEventId::parse("b".repeat(64)).unwrap(),
                    DecisionEventId::parse("c".repeat(64)).unwrap(),
                ],
                effective_date: TradingDate::from_days(3),
                supersedes,
                deterministic_fingerprint: String::new(),
            }
            .seal()
            .unwrap();
            ModelVersion::from_native_artifact(
                native_lightgbm_model_id(),
                ModelSnapshot::new(
                    "test-build",
                    DateRange::new(Date::from_days(1), Date::from_days(2)).unwrap(),
                    ModelHyperparams::new(),
                    seed,
                    alfars_strat::NATIVE_LGBM_PACKAGE_VERSION,
                    ModelParams::new(),
                ),
                gov,
            )
            .unwrap()
        };

        let mut versions = HashMap::new();
        let first = make_ver(None, 7);
        let second = make_ver(Some(first.id.clone()), 8);
        record_model_version(&mut versions, first.clone()).unwrap();
        record_model_version(&mut versions, first.clone()).unwrap(); // idempotent replay
        record_model_version(&mut versions, second.clone()).unwrap();
        assert_eq!(versions[&native_lightgbm_model_id()], vec![first, second]);

        let foreign = make_ver(Some(SynthesisParamVersionId::new("foreign")), 9);
        assert!(record_model_version(&mut versions, foreign).is_err());
    }
}
