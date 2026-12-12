//! Policy-quarantined legacy W2/CR-082 Strat orchestration, catalog/library
//! LightGBM selection & research, and termination-policy replay (`ADR-020` Stage 1a-ii).

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use alfars_core::time::{DateRange, ResearchCutoff, VisibilityCtx};
use alfars_data::legacy::research::{LegacyResearchEnvExt, TerminationNoticeSnapshot};
use alfars_diag::StratBenchmarkComparison;
use alfars_strat::legacy::factor_warehouse::{
    ModelId, ModelVersion, StratInputSnapshot, StratPreparation, StratRecord, StratRunRequest,
};

use crate::error::LabError;
use crate::modeling::lgbm::StratLgbmResearch;
use crate::research_termination::{
    invalid as termination_invalid, termination_policy_tag, write_sidecar_payload,
};
use crate::session::AlfarsLab;

pub mod catalog;
pub(crate) mod catalog_source;
pub(crate) mod feature_columns;
pub mod lgbm_research;
pub mod library;
pub mod run;

pub use catalog::{
    StratCatalogExclusion, StratCatalogFactor, StratCatalogSelection, StratCatalogSelectionSummary,
};
pub use catalog_source::StratCatalogPlanSummary;
pub use lgbm_research::{StratFactorBenchmark, StratFactorBenchmarks, StratResearchBacktest};
pub use library::{
    StratLibrarySelection, StratLibrarySelectionSummary, StratSelectedFactor,
    StratSelectionExclusion,
};

/// Type-erased legacy Strat termination cache stored in `LegacySessionSlots`.
#[derive(Default)]
pub(crate) struct LegacyStratState {
    pub(crate) research_termination: Option<Option<Arc<TerminationNoticeSnapshot>>>,
}

/// Shared interior-mutable model-version cache stored in `LegacySessionSlots`
/// so both `&mut self` (`complete_strat`) and `&self` (`get_strat` replay) can
/// lazily initialize and lock it.
#[derive(Default)]
pub(crate) struct StratModelVersionsSlot {
    pub(crate) versions: Mutex<HashMap<ModelId, Vec<ModelVersion>>>,
}

pub(crate) fn strat_state_mut(lab: &mut AlfarsLab) -> &mut LegacyStratState {
    lab.legacy_slots_mut()
        .get_or_insert_with(LegacyStratState::default)
}

pub(crate) fn strat_model_versions_slot(
    lab: &AlfarsLab,
) -> Result<Arc<StratModelVersionsSlot>, LabError> {
    lab.legacy_slots()
        .get_or_init_shared::<StratModelVersionsSlot>()
}

pub(crate) fn termination_tag(source: Option<&TerminationNoticeSnapshot>) -> serde_json::Value {
    match source {
        Some(source) => termination_policy_tag(
            Some(source.fingerprint()),
            Some(source.run_cutoff().micros()),
        ),
        None => termination_policy_tag(None, None),
    }
}

pub(crate) fn termination_sidecar(
    source: &TerminationNoticeSnapshot,
) -> impl serde::Serialize + '_ {
    #[derive(serde::Serialize)]
    struct View<'a> {
        schema: &'static str,
        policy: &'static str,
        data_cutoff_micros: u64,
        source: &'a TerminationNoticeSnapshot,
    }
    View {
        schema: "termination-replay-policy.v1",
        policy: "public-termination-exit.v1",
        data_cutoff_micros: source.run_cutoff().micros(),
        source,
    }
}

pub(crate) fn research_termination_source(
    lab: &mut AlfarsLab,
    cap: usize,
) -> Result<Option<Arc<TerminationNoticeSnapshot>>, LabError> {
    let context = lab
        .research_ctx()
        .ok_or_else(|| termination_invalid("Research cutoff required"))?;
    let (_, visibility) =
        crate::legacy::task_graph::scheduler::research_share_exchange_query(context)?;
    let cutoff = match &visibility {
        VisibilityCtx::Research(ctx) => match ctx.cutoff() {
            ResearchCutoff::Instant(t) => t,
            _ => return Err(termination_invalid("exact cutoff required")),
        },
        _ => return Err(termination_invalid("Research visibility required")),
    };
    if let Some(Some(source)) = lab
        .legacy_slots()
        .get::<LegacyStratState>()
        .and_then(|s| s.research_termination.as_ref())
    {
        if source.run_cutoff() != cutoff {
            return Err(termination_invalid("sealed Data cutoff changed"));
        }
        return Ok(Some(Arc::clone(source)));
    }
    let source = match std::env::var("ALFARS_RESEARCH_TERMINATION_CATALOG") {
        Err(std::env::VarError::NotPresent) => None,
        Err(e) => return Err(termination_invalid(e)),
        Ok(catalog) => {
            if catalog.trim().is_empty() || catalog.trim() != catalog {
                return Err(termination_invalid("empty or padded catalog"));
            }
            let env = lab
                .data_env_ref()
                .ok_or_else(|| termination_invalid("configured Data required"))?;
            Some(Arc::new(
                env.env
                    .termination_notice_snapshot(&catalog, &visibility, cap.min(8 * 1024 * 1024))
                    .map_err(termination_invalid)?,
            ))
        }
    };
    if let (Some(source), Some(path)) = (
        &source,
        std::env::var_os("ALFARS_RESEARCH_TERMINATION_SIDECAR"),
    ) {
        write_sidecar_payload(&termination_sidecar(source), std::path::Path::new(&path))?;
    }
    strat_state_mut(lab).research_termination = Some(source.clone());
    Ok(source)
}

/// Extension trait exposing quarantined legacy Strat / W2-LightGBM / catalog
/// verbs on core `AlfarsLab`.
pub trait LegacyLabStratExt {
    fn strat_input_snapshot(&self, record: &StratRecord) -> Result<StratInputSnapshot, LabError>;
    fn prepare_strat(&mut self, request: StratRunRequest) -> Result<StratPreparation, LabError>;
    fn complete_strat(&mut self, preparation_id: &str) -> Result<StratRecord, LabError>;
    fn get_strat(&self, fingerprint: &str) -> Result<StratRecord, LabError>;
    fn committed_strat(
        &self,
        fingerprint: &str,
        max_artifact_bytes: usize,
        max_task_allocation_bytes: usize,
    ) -> Result<StratRecord, LabError>;
    fn reopen_strat_committed_for_portfolio(
        &self,
        fingerprint: &str,
        artifact_cap: usize,
        task_cap: usize,
        retained_baseline_bytes: usize,
    ) -> Result<(), LabError>;
    fn get_strat_comparison(&self, fingerprint: &str)
    -> Result<StratBenchmarkComparison, LabError>;
    fn plan_strat_catalog(
        &mut self,
        universe: &str,
        selection_window: DateRange,
        ids: Option<Vec<String>>,
        max_task_allocation_bytes: usize,
        share_exchange_catalog: Option<String>,
    ) -> Result<StratCatalogPlanSummary, LabError>;
    fn select_lgbm_catalog(
        &mut self,
        plan_id: &str,
        max_abs_spearman: f64,
        max_task_allocation_bytes: usize,
    ) -> Result<StratCatalogSelection, LabError>;
    fn select_lgbm_factors(
        &self,
        plan_id: &str,
        target_count: usize,
        max_abs_spearman: f64,
        max_task_allocation_bytes: usize,
    ) -> Result<StratLibrarySelection, LabError>;
    #[allow(
        clippy::too_many_arguments,
        reason = "legacy W2 library LightGBM research preserves exact window and cadence parameters"
    )]
    fn research_lgbm_library(
        &mut self,
        selection: &StratLibrarySelection,
        fit_window: DateRange,
        inference_window: DateRange,
        cadence_days: usize,
        n_estimators: usize,
        max_task_allocation_bytes: usize,
    ) -> Result<StratLgbmResearch, LabError>;
    #[allow(
        clippy::too_many_arguments,
        reason = "legacy W2 catalog LightGBM research preserves exact window and cadence parameters"
    )]
    fn research_lgbm_catalog(
        &mut self,
        selection: &StratCatalogSelection,
        fit_window: DateRange,
        inference_window: DateRange,
        cadence_days: usize,
        n_estimators: usize,
        max_task_allocation_bytes: usize,
    ) -> Result<StratLgbmResearch, LabError>;
    #[allow(
        clippy::too_many_arguments,
        reason = "legacy W2 benchmark research preserves exact roster, window, and cadence parameters"
    )]
    fn research_factor_benchmarks(
        &mut self,
        plan_id: &str,
        definition_ids: &[String],
        fit_window: DateRange,
        inference_window: DateRange,
        cadence_days: usize,
        max_task_allocation_bytes: usize,
    ) -> Result<StratFactorBenchmarks, LabError>;
    fn backtest_lgbm_research(
        &mut self,
        research: &StratLgbmResearch,
        max_task_allocation_bytes: usize,
    ) -> Result<StratResearchBacktest, LabError>;
    fn backtest_factor_benchmark(
        &mut self,
        benchmark: &StratFactorBenchmark,
        max_task_allocation_bytes: usize,
    ) -> Result<StratResearchBacktest, LabError>;
    fn backtest_lgbm_opt(
        &mut self,
        research: &StratLgbmResearch,
        window: DateRange,
        max_task_allocation_bytes: usize,
    ) -> Result<StratResearchBacktest, LabError>;
    fn backtest_factor_opt(
        &mut self,
        benchmark: &StratFactorBenchmark,
        window: DateRange,
        max_task_allocation_bytes: usize,
    ) -> Result<StratResearchBacktest, LabError>;
}

impl LegacyLabStratExt for AlfarsLab {
    fn strat_input_snapshot(&self, record: &StratRecord) -> Result<StratInputSnapshot, LabError> {
        run::strat_input_snapshot_impl(self, record)
    }

    fn prepare_strat(&mut self, request: StratRunRequest) -> Result<StratPreparation, LabError> {
        run::prepare_strat_impl(self, request)
    }

    fn complete_strat(&mut self, preparation_id: &str) -> Result<StratRecord, LabError> {
        run::complete_strat_impl(self, preparation_id)
    }

    fn get_strat(&self, fingerprint: &str) -> Result<StratRecord, LabError> {
        run::get_strat_impl(self, fingerprint)
    }

    fn committed_strat(
        &self,
        fingerprint: &str,
        max_artifact_bytes: usize,
        max_task_allocation_bytes: usize,
    ) -> Result<StratRecord, LabError> {
        run::committed_strat_impl(
            self,
            fingerprint,
            max_artifact_bytes,
            max_task_allocation_bytes,
        )
    }

    fn reopen_strat_committed_for_portfolio(
        &self,
        fingerprint: &str,
        artifact_cap: usize,
        task_cap: usize,
        retained_baseline_bytes: usize,
    ) -> Result<(), LabError> {
        run::reopen_strat_committed_for_portfolio_impl(
            self,
            fingerprint,
            artifact_cap,
            task_cap,
            retained_baseline_bytes,
        )
    }

    fn get_strat_comparison(
        &self,
        fingerprint: &str,
    ) -> Result<StratBenchmarkComparison, LabError> {
        run::get_strat_comparison_impl(self, fingerprint)
    }

    fn plan_strat_catalog(
        &mut self,
        universe: &str,
        selection_window: DateRange,
        ids: Option<Vec<String>>,
        max_task_allocation_bytes: usize,
        share_exchange_catalog: Option<String>,
    ) -> Result<StratCatalogPlanSummary, LabError> {
        catalog_source::plan_strat_catalog_impl(
            self,
            universe,
            selection_window,
            ids,
            max_task_allocation_bytes,
            share_exchange_catalog,
        )
    }

    fn select_lgbm_catalog(
        &mut self,
        plan_id: &str,
        max_abs_spearman: f64,
        max_task_allocation_bytes: usize,
    ) -> Result<StratCatalogSelection, LabError> {
        catalog::select_lgbm_catalog_impl(
            self,
            plan_id,
            max_abs_spearman,
            max_task_allocation_bytes,
        )
    }

    fn select_lgbm_factors(
        &self,
        plan_id: &str,
        target_count: usize,
        max_abs_spearman: f64,
        max_task_allocation_bytes: usize,
    ) -> Result<StratLibrarySelection, LabError> {
        library::select_lgbm_factors_impl(
            self,
            plan_id,
            target_count,
            max_abs_spearman,
            max_task_allocation_bytes,
        )
    }

    fn research_lgbm_library(
        &mut self,
        selection: &StratLibrarySelection,
        fit_window: DateRange,
        inference_window: DateRange,
        cadence_days: usize,
        n_estimators: usize,
        max_task_allocation_bytes: usize,
    ) -> Result<StratLgbmResearch, LabError> {
        lgbm_research::library::research_lgbm_library_impl(
            self,
            selection,
            fit_window,
            inference_window,
            cadence_days,
            n_estimators,
            max_task_allocation_bytes,
        )
    }

    fn research_lgbm_catalog(
        &mut self,
        selection: &StratCatalogSelection,
        fit_window: DateRange,
        inference_window: DateRange,
        cadence_days: usize,
        n_estimators: usize,
        max_task_allocation_bytes: usize,
    ) -> Result<StratLgbmResearch, LabError> {
        lgbm_research::library::research_lgbm_catalog_impl(
            self,
            selection,
            fit_window,
            inference_window,
            cadence_days,
            n_estimators,
            max_task_allocation_bytes,
        )
    }

    fn research_factor_benchmarks(
        &mut self,
        plan_id: &str,
        definition_ids: &[String],
        fit_window: DateRange,
        inference_window: DateRange,
        cadence_days: usize,
        max_task_allocation_bytes: usize,
    ) -> Result<StratFactorBenchmarks, LabError> {
        lgbm_research::benchmarks::research_factor_benchmarks_impl(
            self,
            plan_id,
            definition_ids,
            fit_window,
            inference_window,
            cadence_days,
            max_task_allocation_bytes,
        )
    }

    fn backtest_lgbm_research(
        &mut self,
        research: &StratLgbmResearch,
        max_task_allocation_bytes: usize,
    ) -> Result<StratResearchBacktest, LabError> {
        lgbm_research::execution::backtest_lgbm_research_impl(
            self,
            research,
            max_task_allocation_bytes,
        )
    }

    fn backtest_factor_benchmark(
        &mut self,
        benchmark: &StratFactorBenchmark,
        max_task_allocation_bytes: usize,
    ) -> Result<StratResearchBacktest, LabError> {
        lgbm_research::execution::backtest_factor_benchmark_impl(
            self,
            benchmark,
            max_task_allocation_bytes,
        )
    }

    fn backtest_lgbm_opt(
        &mut self,
        research: &StratLgbmResearch,
        window: DateRange,
        max_task_allocation_bytes: usize,
    ) -> Result<StratResearchBacktest, LabError> {
        lgbm_research::execution::backtest_lgbm_opt_impl(
            self,
            research,
            window,
            max_task_allocation_bytes,
        )
    }

    fn backtest_factor_opt(
        &mut self,
        benchmark: &StratFactorBenchmark,
        window: DateRange,
        max_task_allocation_bytes: usize,
    ) -> Result<StratResearchBacktest, LabError> {
        lgbm_research::execution::backtest_factor_opt_impl(
            self,
            benchmark,
            window,
            max_task_allocation_bytes,
        )
    }
}
