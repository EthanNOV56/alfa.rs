//! CR-124: model feature selection from a completed, pre-2020 warehouse cohort.
use std::collections::BTreeSet;
use std::mem::size_of;

use serde::Serialize;

use crate::error::LabError;
use crate::legacy::factor_warehouse::onboarding::{
    FrozenOnboarding, OnboardingCandidate, load_plan, onboarding_publication,
};
use crate::legacy::factor_warehouse::{self, LegacyLabWarehouseExt, warehouse_state};
use crate::session::AlfarsLab;
use alfars_contracts::domain_ids::audit::DecisionEventId;
use alfars_contracts::domain_ids::expr::{
    FactorDirection, FactorFreshness, FactorLifecycle, FactorReleaseId,
};
use alfars_core::ids::InstrumentId;
use alfars_core::time::{Date, DateRange, TradingDate};
use alfars_expr::OperatorRegistry;
use alfars_warehouse::FactorValueId;
use alfars_warehouse::legacy::w2_diag::{SimilarityMethod, SimilarityResult, SimilarityValuePanel};

#[derive(Clone, Debug, Serialize)]
pub struct StratSelectedFactor {
    pub definition_id: String,
    pub release_id: FactorReleaseId,
    pub direction: FactorDirection,
    pub observed_effect: f64,
    pub adjusted_q_value: f64,
    pub value_id: FactorValueId,
    pub decision_event_id: DecisionEventId,
}

#[derive(Clone, Debug, Serialize)]
pub struct StratSelectionExclusion {
    pub definition_id: String,
    pub release_id: FactorReleaseId,
    pub reason: String,
    pub peer_release_id: Option<FactorReleaseId>,
    pub correlation: Option<f64>,
    pub pair_count: Option<usize>,
}

#[derive(Clone, Debug, Serialize)]
pub struct StratLibrarySelectionSummary {
    pub plan_id: String,
    pub warehouse_batch_id: alfars_warehouse::WarehouseBatchId,
    pub selection_window: DateRange,
    pub target_count: usize,
    pub max_abs_spearman: f64,
    pub eligible_count: usize,
    pub selected: Vec<StratSelectedFactor>,
    pub excluded: Vec<StratSelectionExclusion>,
}

/// No public constructor or deserializer: copied summaries cannot authorize a fit.
#[derive(Clone, Debug)]
pub struct StratLibrarySelection {
    pub(super) summary: StratLibrarySelectionSummary,
    pub(super) frozen: FrozenOnboarding,
}

impl StratLibrarySelection {
    pub fn summary(&self) -> &StratLibrarySelectionSummary {
        &self.summary
    }
}

fn invalid(detail: impl Into<String>) -> LabError {
    LabError::Strat(alfars_strat::StratError::InvalidRequest {
        detail: format!("LightGBM library selection: {}", detail.into()),
    })
}

fn resource(detail: impl Into<String>) -> LabError {
    LabError::ResourceLimit {
        detail: detail.into(),
    }
}

type Cell = (TradingDate, InstrumentId, f64);

fn compact(value: &SimilarityValuePanel, window: DateRange) -> Result<Vec<Cell>, LabError> {
    let assets = value.instruments.len();
    let count = value
        .dates
        .iter()
        .enumerate()
        .filter(|(_, date)| {
            **date >= TradingDate::from(window.start()) && **date <= TradingDate::from(window.end())
        })
        .map(|(t, _)| {
            (0..assets)
                .filter(|i| {
                    value.participation[t * assets + i]
                        && value.values[t * assets + i].is_some_and(f64::is_finite)
                })
                .count()
        })
        .sum();
    let mut rows = Vec::new();
    rows.try_reserve_exact(count)
        .map_err(|e| resource(e.to_string()))?;
    for (t, date) in value.dates.iter().enumerate() {
        if *date < TradingDate::from(window.start()) || *date > TradingDate::from(window.end()) {
            continue;
        }
        for (i, instrument) in value.instruments.iter().enumerate() {
            if value.participation[t * assets + i]
                && let Some(number) = value.values[t * assets + i].filter(|v| v.is_finite())
            {
                rows.push((*date, *instrument, number));
            }
        }
    }
    Ok(rows)
}

fn pairwise(left: &[Cell], right: &[Cell]) -> Result<(SimilarityResult, usize), LabError> {
    let mut pairs = Vec::new();
    pairs
        .try_reserve_exact(left.len().min(right.len()))
        .map_err(|e| resource(e.to_string()))?;
    let (mut i, mut j) = (0, 0);
    while i < left.len() && j < right.len() {
        match (left[i].0, left[i].1).cmp(&(right[j].0, right[j].1)) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                pairs.push((left[i].2, right[j].2));
                i += 1;
                j += 1;
            }
        }
    }
    let result = alfars_warehouse::legacy::w2_diag::correlation_result(
        &pairs,
        SimilarityMethod::SpearmanValue,
    )
    .map_err(|e| invalid(format!("pairwise correlation: {e:?}")))?;
    Ok((result, pairs.len()))
}

pub(crate) fn validate_lgbm_selection_context(
    lab: &AlfarsLab,
    frozen: &FrozenOnboarding,
) -> Result<(), LabError> {
    lab.validate_lgbm_selection_context_inner(frozen)
}

pub(super) fn select_lgbm_factors_impl(
    lab: &AlfarsLab,
    plan_id: &str,
    target_count: usize,
    max_abs_spearman: f64,
    max_task_allocation_bytes: usize,
) -> Result<StratLibrarySelection, LabError> {
    lab.select_lgbm_factors_inner(
        plan_id,
        target_count,
        max_abs_spearman,
        max_task_allocation_bytes,
    )
}

trait StratLibraryInternalExt {
    fn validate_lgbm_selection_context_inner(
        &self,
        frozen: &FrozenOnboarding,
    ) -> Result<(), LabError>;
    fn select_lgbm_factors_inner(
        &self,
        plan_id: &str,
        target_count: usize,
        max_abs_spearman: f64,
        max_task_allocation_bytes: usize,
    ) -> Result<StratLibrarySelection, LabError>;
}

impl StratLibraryInternalExt for AlfarsLab {
    fn validate_lgbm_selection_context_inner(
        &self,
        frozen: &FrozenOnboarding,
    ) -> Result<(), LabError> {
        let research = self
            .research_ctx()
            .ok_or_else(|| invalid("research cutoff is required"))?;
        let cutoff = crate::legacy::local_mine_legacy::mine_phase::simple_hash(&format!(
            "{:?}|{}",
            research.cutoff(),
            research.generation()
        ))
        .to_string();
        if let Some(detail) = self.epoch_load_error() {
            return Err(LabError::Lookahead {
                detail: format!("selection research epoch: {detail}"),
            });
        }
        if cutoff != frozen.cohort.cutoff_fingerprint
            || u64::from(research.generation()) != frozen.cohort.generation
        {
            return Err(LabError::Lookahead {
                detail: "selection research cutoff or generation differs from admission".into(),
            });
        }
        if self.factor_catalog(None)?.library_version != frozen.projection.library_version {
            return Err(invalid("library differs from admission"));
        }
        let boundary = Date::from_civil(2020, 1, 1)
            .ok_or_else(|| invalid("invalid admission boundary date"))?;
        let boundary_td = TradingDate::from(boundary);
        let plan = &frozen.projection;
        if plan.admission_window.end() >= boundary
            || plan.final_holdout.end() >= boundary
            || plan.execution_window.end() >= boundary
            || plan
                .calculation_windows
                .values()
                .any(|w| w.end() >= boundary)
            || plan
                .folds
                .iter()
                .any(|fold| fold.train.end >= boundary_td || fold.validation.end >= boundary_td)
        {
            return Err(invalid(
                "selection requires entirely pre-2020 admission evidence",
            ));
        }
        Ok(())
    }

    fn select_lgbm_factors_inner(
        &self,
        plan_id: &str,
        target_count: usize,
        max_abs_spearman: f64,
        max_task_allocation_bytes: usize,
    ) -> Result<StratLibrarySelection, LabError> {
        if target_count == 0
            || !max_abs_spearman.is_finite()
            || max_abs_spearman <= 0.0
            || max_abs_spearman > 1.0
        {
            return Err(invalid(
                "target must be positive and correlation bound in (0, 1]",
            ));
        }
        // Metadata and the immutable catalog coexist with the current owner.
        let metadata_bytes = 32 * 1024 * 1024;
        if max_task_allocation_bytes <= metadata_bytes {
            return Err(resource("selection cap cannot hold its metadata"));
        }
        let store = warehouse_state(self)
            .and_then(|s| s.factor_warehouse.as_ref())
            .ok_or_else(|| invalid("configured factor warehouse is required"))?;
        let frozen = load_plan(store, plan_id)?;
        self.validate_lgbm_selection_context_inner(&frozen)?;
        let publication = onboarding_publication(self, &frozen)?
            .ok_or_else(|| invalid("the frozen cohort has no completed warehouse publication"))?;
        if publication.entries.len() != frozen.projection.candidates.len()
            || publication.cohort_id.as_ref() != Some(&frozen.cohort.id)
        {
            return Err(invalid(
                "published candidate roster differs from the frozen cohort",
            ));
        }
        let mut eligible: Vec<(OnboardingCandidate, StratSelectedFactor)> = Vec::new();
        for entry in &publication.entries {
            let candidate = frozen
                .projection
                .candidates
                .iter()
                .find(|candidate| {
                    candidate.candidate_id == entry.candidate_id
                        && candidate.release_id == entry.release_id
                })
                .ok_or_else(|| invalid("published candidate is absent from frozen roster"))?;
            let current = self.factor_get(&entry.release_id)?;
            if current.lifecycle != FactorLifecycle::Registered
                || current.freshness != FactorFreshness::Valid
            {
                continue;
            }
            if current.cohort_id.as_ref() != Some(&frozen.cohort.id)
                || current.family_id != frozen.cohort.family_id
                || current.value_id.as_ref() != Some(&entry.value_id)
                || current.definition_id != entry.definition_id
            {
                return Err(invalid(
                    "current admission does not belong to the frozen candidate",
                ));
            }
            let effect = current
                .observed_effect
                .filter(|v| v.is_finite() && *v > 0.0)
                .ok_or_else(|| invalid("registered factor lacks a positive measured effect"))?;
            let q = current
                .adjusted_q_value
                .filter(|v| v.is_finite() && (0.0..=1.0).contains(v))
                .ok_or_else(|| invalid("registered factor lacks a finite adjusted q-value"))?;
            eligible.push((
                candidate.clone(),
                StratSelectedFactor {
                    definition_id: candidate.definition_id.clone(),
                    release_id: entry.release_id.clone(),
                    direction: candidate.direction,
                    observed_effect: effect,
                    adjusted_q_value: q,
                    value_id: entry.value_id.clone(),
                    decision_event_id: current.decision_event_id,
                },
            ));
        }
        eligible.sort_by(|a, b| {
            b.1.observed_effect
                .total_cmp(&a.1.observed_effect)
                .then(a.1.adjusted_q_value.total_cmp(&b.1.adjusted_q_value))
                .then(a.1.release_id.as_str().cmp(b.1.release_id.as_str()))
        });
        let mut summary = StratLibrarySelectionSummary {
            plan_id: plan_id.into(),
            warehouse_batch_id: publication.warehouse_batch_id,
            selection_window: frozen.projection.admission_window,
            target_count,
            max_abs_spearman,
            eligible_count: eligible.len(),
            selected: Vec::new(),
            excluded: Vec::new(),
        };
        let mut seen = BTreeSet::new();
        let mut retained: Vec<Vec<Cell>> = Vec::new();
        let mut retained_bytes = metadata_bytes;
        let operators = OperatorRegistry::platform();
        for (candidate, entry) in eligible {
            let mut exclusion = StratSelectionExclusion {
                definition_id: entry.definition_id.clone(),
                release_id: entry.release_id.clone(),
                reason: String::new(),
                peer_release_id: None,
                correlation: None,
                pair_count: None,
            };
            let definition = self.factor_definition(&entry.definition_id)?;
            if seen.contains(&definition.expression_key) {
                exclusion.reason = "duplicate_definition_or_opposite_direction".into();
            } else if summary.selected.len() == target_count {
                exclusion.reason = "target_count_reached".into();
            } else {
                let available = max_task_allocation_bytes
                    .checked_sub(retained_bytes)
                    .ok_or_else(|| resource("selected values exhaust the selection cap"))?;
                let reopened = factor_warehouse::reopen_checkpoint_phase_one(
                    store,
                    &candidate.checkpoint_key,
                    &operators,
                    available as u64,
                )?;
                if reopened.definition_id != entry.definition_id
                    || reopened.candidate.id != candidate.candidate_id
                    || reopened.release.release.id != entry.release_id
                    || reopened.release.release.direction != candidate.direction
                    || reopened.release.release.definition_id
                        != publication
                            .entries
                            .iter()
                            .find(|e| e.candidate_id == candidate.candidate_id)
                            .ok_or_else(|| invalid("published candidate disappeared"))?
                            .definition_id
                    || reopened.owner.similarity_value().value_id != entry.value_id
                    || reopened
                        .owner
                        .shared_strict_binding()
                        .test_declaration_fingerprint
                        != frozen.cohort.test_declaration_fingerprint
                {
                    return Err(invalid(
                        "completed owner differs from selected warehouse evidence",
                    ));
                }
                let value = reopened.owner.similarity_value();
                // Current compact output coexists with decoded owner; pair workspace
                // includes tuples, both rank vectors, sorting and temporary rank copies.
                let bound = value
                    .values
                    .len()
                    .checked_mul(size_of::<Cell>() + 128)
                    .and_then(|n| n.checked_add(reopened.loader_allocation_bytes as usize))
                    .ok_or_else(|| resource("selection workspace overflow"))?;
                if bound > available {
                    return Err(resource(format!(
                        "selection requires {bound} bytes in addition to retained {retained_bytes}"
                    )));
                }
                let rows = compact(value, summary.selection_window)?;
                drop(reopened);
                for (peer, peer_rows) in summary.selected.iter().zip(&retained) {
                    let (result, count) = pairwise(&rows, peer_rows)?;
                    match result {
                        SimilarityResult::ResidualRankIc { .. } => {
                            return Err(invalid("value correlation returned a residual statistic"));
                        }
                        SimilarityResult::Correlation { statistic }
                            if statistic.abs() < max_abs_spearman => {}
                        SimilarityResult::Correlation { statistic } => {
                            exclusion.reason = "correlation_at_or_above_bound".into();
                            exclusion.peer_release_id = Some(peer.release_id.clone());
                            exclusion.correlation = Some(statistic);
                            exclusion.pair_count = Some(count);
                            break;
                        }
                        SimilarityResult::NotEvaluated { reason } => {
                            exclusion.reason = format!("correlation_not_evaluated:{reason:?}");
                            exclusion.peer_release_id = Some(peer.release_id.clone());
                            exclusion.pair_count = Some(count);
                            break;
                        }
                    }
                }
                if exclusion.reason.is_empty() {
                    retained_bytes += rows.capacity() * size_of::<Cell>();
                    seen.insert(definition.expression_key);
                    retained.push(rows);
                    summary.selected.push(entry);
                    continue;
                }
            }
            summary.excluded.push(exclusion);
        }
        Ok(StratLibrarySelection { summary, frozen })
    }
}
