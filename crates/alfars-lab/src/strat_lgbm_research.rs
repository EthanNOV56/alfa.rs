//! CR-123: ephemeral chronological fits from genuine FactorRun products.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use rayon::prelude::*;

use super::records::FactorValueRecord;
use super::strat_catalog_source::{CatalogInputs, CatalogSource};
use super::strat_label::{
    FitMode, build_walkforward_schedule, check_label_version_with_pool, evaluate_strat_label,
    resolve_strat_mask, resolve_walkforward_windows,
};
use super::strat_linear_research::prepare_feature_matrix;
use super::{AlfarsLab, LabError, StratPreview};
use alfars_contracts::market::missing::MissingReason;
use alfars_core::time::DateRange;
use alfars_diag::FactorLabelEvidence;
use alfars_strat::{
    FeatureTransformKind, LgbmTrainingDecl, PreviewMethod, ResearchLgbmParams, StratError,
    fit_predict_research, post_zscore_plane,
};

#[path = "strat_factor_benchmarks.rs"]
mod benchmarks;
#[path = "strat_lgbm_backtest.rs"]
mod execution;
#[path = "strat_library_research.rs"]
pub(crate) mod library;
#[path = "strat_research_parallel.rs"]
pub(crate) mod parallel;
pub use execution::StratResearchBacktest;
#[path = "strat_fitted_scores.rs"]
mod fitted;
use fitted::{FittedScores, PREDICTION_ROWS};

// Public producers always retain their projection reserve. The native variant
// requires a capability constructible only inside the private replay driver.
#[derive(Clone, Copy)]
enum ResearchProjection {
    Public,
    #[cfg(test)]
    Native(execution::native_replay_real::NativeReplayPermit),
}

impl ResearchProjection {
    fn model(self, allocation: library::ResearchAllocation) -> library::ResearchAllocation {
        match self {
            Self::Public => allocation,
            #[cfg(test)]
            Self::Native(_) => {
                let mut native = allocation;
                // This already includes all native final prediction owners,
                // label restoration, baseline, fitted/output planes and scratch.
                native.projection = native.prediction;
                native
            }
        }
    }

    fn pair(self, allocation: library::BenchmarkAllocation) -> library::BenchmarkAllocation {
        match self {
            Self::Public => allocation,
            #[cfg(test)]
            Self::Native(_) => {
                let mut native = allocation;
                native.projection = native.finalization;
                native
            }
        }
    }

    fn pair_retained(
        self,
        equal: &StratFactorBenchmark,
        ic: &StratFactorBenchmark,
    ) -> Result<usize, LabError> {
        match self {
            Self::Public => factor_benchmark_pair_retained_bytes(equal, ic),
            #[cfg(test)]
            Self::Native(_) => factor_benchmark_pair_native_retained_bytes(equal, ic),
        }
    }
}

#[derive(Clone, Debug)]
enum ResearchSelection {
    Admitted(Box<super::StratLibrarySelection>),
    Catalog(Box<super::StratCatalogSelection>),
    CatalogRoster(CatalogBenchmarkRoster),
}

#[derive(Clone, Debug)]
struct CatalogBenchmarkRoster {
    source: CatalogSource,
    selected_indices: Vec<usize>,
    summary: serde_json::Value,
}

impl ResearchSelection {
    fn inputs(&self) -> CatalogInputs<'_> {
        match self {
            Self::Admitted(selection) => CatalogInputs::Onboarding(&selection.frozen),
            Self::Catalog(selection) => selection.source.inputs(),
            Self::CatalogRoster(selection) => selection.source.inputs(),
        }
    }

    fn count(&self) -> usize {
        match self {
            Self::Admitted(selection) => selection.summary.selected.len(),
            Self::Catalog(selection) => selection.summary.selected.len(),
            Self::CatalogRoster(selection) => selection.selected_indices.len(),
        }
    }

    fn origin_name(&self) -> &'static str {
        match self {
            Self::Admitted(_) => "admitted_library",
            Self::Catalog(_) => "experimental_unadmitted_catalog",
            Self::CatalogRoster(_) => "experimental_unadmitted_catalog_benchmark",
        }
    }

    fn summary_json(&self) -> Result<serde_json::Value, LabError> {
        match self {
            Self::Admitted(selection) => serde_json::to_value(&selection.summary),
            Self::Catalog(selection) => serde_json::to_value(&selection.summary),
            Self::CatalogRoster(selection) => Ok(selection.summary.clone()),
        }
        .map_err(|error| invalid(error.to_string()))
    }
}

impl AlfarsLab {
    fn catalog_benchmark_roster(
        &self,
        frozen: CatalogInputs<'_>,
        definition_ids: &[String],
    ) -> Result<(Vec<usize>, serde_json::Value), LabError> {
        if definition_ids.len() < 2
            || definition_ids.iter().collect::<BTreeSet<_>>().len() != definition_ids.len()
        {
            return Err(invalid(
                "benchmark roster requires at least two unique definition IDs",
            ));
        }
        let (calculation_window, declarations) = self.catalog_declarations(frozen)?;
        let mut selected_indices = Vec::with_capacity(definition_ids.len());
        let mut selected = Vec::with_capacity(definition_ids.len());
        let mut expressions = BTreeSet::new();
        for id in definition_ids {
            let (index, definition) = declarations
                .iter()
                .find(|(_, d)| &d.definition_id == id)
                .ok_or_else(|| {
                    invalid(format!(
                        "{id}: benchmark definition is absent from frozen plan"
                    ))
                })?;
            if !expressions.insert(&definition.expression_key) {
                return Err(invalid(
                    "benchmark roster contains duplicate expression keys",
                ));
            }
            selected_indices.push(*index);
            selected.push(serde_json::json!({
                "definition_id": definition.definition_id,
                "name": definition.name,
                "source_ids": definition.source_ids,
                "expression_key": definition.expression_key,
                "direction": frozen.candidate(*index).direction,
                "published_direction": definition.direction,
                "calculation_window": calculation_window,
            }));
        }
        let summary = serde_json::json!({
            "origin": "experimental_unadmitted_catalog_benchmark",
            "plan_id": frozen.plan_id(),
            "library_version": frozen.library_version(),
            "cutoff_fingerprint": frozen.cutoff_fingerprint(),
            "selection_window": frozen.selection_window(),
            "calculation_window": calculation_window,
            "source_identity": frozen.data_dependencies(),
            "source_content_fingerprint": frozen.coverage().content_fingerprint,
            "selected": selected,
        });
        Ok((selected_indices, summary))
    }

    fn prepare_catalog_benchmark_roster(
        &mut self,
        plan_id: &str,
        definition_ids: &[String],
    ) -> Result<ResearchSelection, LabError> {
        let store = self
            .factor_warehouse
            .as_ref()
            .ok_or_else(|| invalid("configured factor warehouse is required"))?;
        let source = CatalogSource::load(store, plan_id)?;
        let frozen = source.inputs();
        let universe = &frozen.coverage().universe;
        self.universe_define(
            &universe.name,
            &universe.base_alias,
            universe.excludes.clone(),
            None,
        )?;
        let (selected_indices, summary) = self.catalog_benchmark_roster(frozen, definition_ids)?;
        Ok(ResearchSelection::CatalogRoster(CatalogBenchmarkRoster {
            source,
            selected_indices,
            summary,
        }))
    }

    fn validate_research_selection(
        &mut self,
        selection: &ResearchSelection,
    ) -> Result<(), LabError> {
        selection.inputs().validate_context(self)?;
        let universe = &selection.inputs().coverage().universe;
        self.universe_define(
            &universe.name,
            &universe.base_alias,
            universe.excludes.clone(),
            None,
        )?;
        match selection {
            ResearchSelection::Catalog(catalog) => self.validate_catalog_selection(catalog),
            ResearchSelection::CatalogRoster(roster) => {
                let ids = roster
                    .selected_indices
                    .iter()
                    .map(|index| {
                        let inputs = roster.source.inputs();
                        if *index >= inputs.specifications().len() {
                            return Err(invalid("benchmark roster index is outside frozen plan"));
                        }
                        Ok(inputs.candidate(*index).definition_id.clone())
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let (indices, summary) =
                    self.catalog_benchmark_roster(roster.source.inputs(), &ids)?;
                if indices != roster.selected_indices || summary != roster.summary {
                    return Err(invalid(
                        "benchmark roster differs from current frozen factory",
                    ));
                }
                Ok(())
            }
            ResearchSelection::Admitted(admitted) => {
                let publication = self
                    .onboarding_publication(&admitted.frozen)?
                    .ok_or_else(|| invalid("selected cohort publication is absent"))?;
                if publication.warehouse_batch_id != admitted.summary.warehouse_batch_id {
                    return Err(invalid("selected warehouse publication changed"));
                }
                for selected in &admitted.summary.selected {
                    let current = self.factor_get(&selected.release_id)?;
                    if current.decision_event_id != selected.decision_event_id
                        || current.lifecycle
                            != alfars_contracts::domain_ids::expr::FactorLifecycle::Registered
                        || current.freshness
                            != alfars_contracts::domain_ids::expr::FactorFreshness::Valid
                        || current.value_id.as_ref() != Some(&selected.value_id)
                    {
                        return Err(invalid(
                            "selected factor admission is stale; reconstruct selection",
                        ));
                    }
                }
                Ok(())
            }
        }
    }
}

#[derive(Debug)]
struct LibraryExecutionOrigin {
    termination_notices: Option<Arc<alfars_data::legacy::research::TerminationNoticeSnapshot>>,
    selection: ResearchSelection,
    coverage: alfars_data::legacy::research::factor_coverage::DailyFactorCoverage,
    required_fields: BTreeMap<String, String>,
    calculation_window: DateRange,
    inference_window: DateRange,
}

/// A genuine native factor-score result with a sealed execution origin.
///
/// ```compile_fail
/// fn strat_factor_benchmark_origin_boundary(value: &mut alfars::lab::StratFactorBenchmark) {
///     value.baseline.signal.values[0] = 0.0;
/// }
/// ```
/// ```compile_fail
/// fn strat_factor_benchmark_origin_boundary(value: &mut alfars::lab::StratFactorBenchmark) {
///     value.values()[0] = 0.0;
/// }
/// ```
/// ```compile_fail
/// fn strat_factor_benchmark_origin_boundary() {
///     let _ = alfars::lab::StratFactorBenchmark::default();
/// }
/// ```
#[derive(Debug)]
pub struct StratFactorBenchmark {
    fitted: FittedScores,
    baseline: StratPreview,
    label: Arc<FactorLabelEvidence>,
    summary: serde_json::Value,
    origin: Arc<LibraryExecutionOrigin>,
    estimated_allocation_bytes: usize,
    retained_allocation_bytes: usize,
}

// The computation peak includes temporary Data and accumulation planes. Replay
// instead retains both returned scores, one shared label and one shared origin.
fn factor_benchmark_pair_retained_bytes(
    equal: &StratFactorBenchmark,
    ic: &StratFactorBenchmark,
) -> Result<usize, LabError> {
    let fitted_bytes = equal
        .fitted
        .retained_bytes()?
        .checked_add(ic.fitted.retained_bytes()?)
        .ok_or_else(|| resource("fitted pair retained allocation overflow"))?;
    factor_benchmark_pair_owner_bytes(equal, ic, fitted_bytes)
}

#[cfg(test)]
fn factor_benchmark_pair_native_retained_bytes(
    equal: &StratFactorBenchmark,
    ic: &StratFactorBenchmark,
) -> Result<usize, LabError> {
    let fitted_bytes = equal
        .fitted
        .native_retained_bytes()?
        .checked_add(ic.fitted.native_retained_bytes()?)
        .ok_or_else(|| resource("native fitted pair retained allocation overflow"))?;
    factor_benchmark_pair_owner_bytes(equal, ic, fitted_bytes)
}

fn factor_benchmark_pair_owner_bytes(
    equal: &StratFactorBenchmark,
    ic: &StratFactorBenchmark,
    fitted_bytes: usize,
) -> Result<usize, LabError> {
    use std::mem::size_of;
    if !Arc::ptr_eq(&equal.label, &ic.label) || !Arc::ptr_eq(&equal.origin, &ic.origin) {
        return Err(invalid(
            "benchmark pair must share its native label and origin",
        ));
    }
    let left = &equal.baseline.signal;
    let right = &ic.baseline.signal;
    let label = equal.label();
    let origin = &equal.origin;
    let planes = [
        (left.values.capacity(), size_of::<f64>()),
        (right.values.capacity(), size_of::<f64>()),
        (left.missing.capacity(), size_of::<Option<MissingReason>>()),
        (right.missing.capacity(), size_of::<Option<MissingReason>>()),
        (
            left.rows.capacity(),
            size_of::<alfars_core::time::TradingDate>(),
        ),
        (
            right.rows.capacity(),
            size_of::<alfars_core::time::TradingDate>(),
        ),
        (
            left.instruments.capacity(),
            size_of::<alfars_core::ids::InstrumentId>(),
        ),
        (
            right.instruments.capacity(),
            size_of::<alfars_core::ids::InstrumentId>(),
        ),
        (label.panel.values.capacity(), size_of::<Option<f64>>()),
        (
            label.panel.missing.capacity(),
            size_of::<Option<alfars_diag::LabelMissingReason>>(),
        ),
        (
            label.panel.dates.capacity(),
            size_of::<alfars_core::time::TradingDate>(),
        ),
        (
            label.panel.instruments.capacity(),
            size_of::<alfars_core::ids::InstrumentId>(),
        ),
    ]
    .into_iter()
    .try_fold(0usize, |total, (capacity, size)| {
        capacity
            .checked_mul(size)
            .and_then(|bytes| total.checked_add(bytes))
            .ok_or_else(|| resource("benchmark retained planes overflow"))
    })?;
    let metadata = alfars_core::codec::canonical_json::canonical_json_exact_len(&(
        (&equal.summary, &ic.summary),
        (&equal.baseline.method, &ic.baseline.method),
        (
            &equal.baseline.factor_fingerprints,
            &ic.baseline.factor_fingerprints,
        ),
        (
            &equal.baseline.input_version_fingerprints,
            &ic.baseline.input_version_fingerprints,
        ),
        (
            origin.selection.inputs(),
            origin.selection.summary_json()?,
            &origin.coverage,
            &origin.required_fields,
        ),
        (
            &label.schema_version,
            &label.panel.schema_version,
            &label.panel.payload_fingerprint,
        ),
        (
            &label.source_input_version,
            &label.source_payload_fingerprint,
            &label.deterministic_fingerprint,
        ),
    ))
    .map_err(resource)?;
    // Metadata has growable strings/maps; retain a doubled logical bound and
    // fixed headroom for carrier/Arc headers and replay's small structural work.
    metadata
        .checked_mul(2)
        .and_then(|bytes| bytes.checked_add(planes))
        .and_then(|bytes| bytes.checked_add(fitted_bytes))
        .and_then(|bytes| bytes.checked_add(64 * 1024 * 1024))
        .ok_or_else(|| resource("benchmark retained metadata overflow"))
}

impl StratFactorBenchmark {
    pub fn fitted_dates(&self) -> &[alfars_core::time::TradingDate] {
        &self.fitted.dates
    }
    pub fn fitted_values(&self) -> &[f64] {
        &self.fitted.values
    }
    pub fn fitted_missing(&self) -> &[Option<MissingReason>] {
        &self.fitted.missing
    }
    pub fn fitted_summary(&self) -> &serde_json::Value {
        &self.fitted.summary
    }
    pub fn baseline(&self) -> &StratPreview {
        &self.baseline
    }
    pub fn values(&self) -> &[f64] {
        &self.baseline.signal.values
    }
    pub fn missing(&self) -> &[Option<MissingReason>] {
        &self.baseline.signal.missing
    }
    pub fn label(&self) -> &FactorLabelEvidence {
        &self.label
    }
    pub fn summary(&self) -> &serde_json::Value {
        &self.summary
    }
    pub fn estimated_allocation_bytes(&self) -> usize {
        self.estimated_allocation_bytes
    }
}

/// The two immutable scores produced together from one genuine catalog roster.
#[derive(Debug)]
pub struct StratFactorBenchmarks {
    equal_weight: Arc<StratFactorBenchmark>,
    ic_weighted: Arc<StratFactorBenchmark>,
}

impl StratFactorBenchmarks {
    pub fn equal_weight(&self) -> &StratFactorBenchmark {
        &self.equal_weight
    }
    pub fn ic_weighted(&self) -> &StratFactorBenchmark {
        &self.ic_weighted
    }
    pub fn equal_weight_handle(&self) -> Arc<StratFactorBenchmark> {
        Arc::clone(&self.equal_weight)
    }
    pub fn ic_weighted_handle(&self) -> Arc<StratFactorBenchmark> {
        Arc::clone(&self.ic_weighted)
    }
}

#[derive(Debug, serde::Serialize)]
pub struct StratResearchWindow {
    pub training_start: u64,
    pub training_end: u64,
    pub inference_start: u64,
    pub inference_end: u64,
    pub training_samples: usize,
    pub model_text: String,
    pub feature_importance: Vec<f64>,
}

/// Ephemeral native research result, deliberately not a persistent Strat owner.
///
/// External Rust callers cannot replace native predictions or mutate getters.
/// ```compile_fail
/// fn strat_lgbm_t2_origin_boundary(value: &mut alfars::lab::StratLgbmResearch) {
///     value.values[0] = 0.0;
/// }
/// ```
/// ```compile_fail
/// fn strat_lgbm_t2_origin_boundary(value: &mut alfars::lab::StratLgbmResearch) {
///     value.values()[0] = 0.0;
/// }
/// ```
/// ```compile_fail
/// fn strat_fitted_scores_origin_boundary(value: &mut alfars::lab::StratLgbmResearch) {
///     value.fitted_values()[0] = 0.0;
/// }
/// ```
#[derive(Debug)]
pub struct StratLgbmResearch {
    fitted: FittedScores,
    baseline: StratPreview,
    library_selection: Option<super::strat_library::StratLibrarySelectionSummary>,
    catalog_selection: Option<super::StratCatalogSelectionSummary>,
    values: Vec<f64>,
    missing: Vec<Option<MissingReason>>,
    label: FactorLabelEvidence,
    parameters: serde_json::Value,
    windows: Vec<StratResearchWindow>,
    feature_names: Vec<String>,
    estimated_allocation_bytes: usize,
    origin: Option<LibraryExecutionOrigin>,
}

impl StratLgbmResearch {
    pub fn fitted_dates(&self) -> &[alfars_core::time::TradingDate] {
        &self.fitted.dates
    }
    pub fn fitted_values(&self) -> &[f64] {
        &self.fitted.values
    }
    pub fn fitted_missing(&self) -> &[Option<MissingReason>] {
        &self.fitted.missing
    }
    pub fn fitted_summary(&self) -> &serde_json::Value {
        &self.fitted.summary
    }
    pub fn baseline(&self) -> &StratPreview {
        &self.baseline
    }
    pub fn has_native_library_origin(&self) -> bool {
        self.origin.is_some()
    }
    pub fn values(&self) -> &[f64] {
        &self.values
    }
    pub fn missing(&self) -> &[Option<MissingReason>] {
        &self.missing
    }
    pub fn label(&self) -> &FactorLabelEvidence {
        &self.label
    }
    pub fn parameters(&self) -> &serde_json::Value {
        &self.parameters
    }
    pub fn windows(&self) -> &[StratResearchWindow] {
        &self.windows
    }
    pub fn feature_names(&self) -> &[String] {
        &self.feature_names
    }
    pub fn estimated_allocation_bytes(&self) -> usize {
        self.estimated_allocation_bytes
    }
    pub fn catalog_selection(&self) -> Option<&super::StratCatalogSelectionSummary> {
        self.catalog_selection.as_ref()
    }
    pub fn library_selection(&self) -> Option<&super::StratLibrarySelectionSummary> {
        self.library_selection.as_ref()
    }

    /// Convert OOS (or `include_fitted=True` combined) LightGBM predictions into a
    /// `lag_sessions == 1` `FactorValueRecord` preserving `NotInUniverse` and Lab
    /// `as_of`/calendar provenance (AF-018).
    pub fn to_factor_record(
        &self,
        name: Option<&str>,
        include_fitted: bool,
    ) -> Result<FactorValueRecord, LabError> {
        let dates = &self.baseline.signal.rows;
        let instruments = &self.baseline.signal.instruments;
        let n_assets = instruments.len();
        let mut vals = self.values.clone();
        let mut miss = self.missing.clone();
        if include_fitted && !self.fitted.dates.is_empty() {
            let date_map: BTreeMap<alfars_core::time::TradingDate, usize> = dates
                .iter()
                .copied()
                .enumerate()
                .map(|(i, d)| (d, i))
                .collect();
            for (fr, &fd) in self.fitted.dates.iter().enumerate() {
                if let Some(&tr) = date_map.get(&fd) {
                    let src_off = fr * n_assets;
                    let dst_off = tr * n_assets;
                    for a in 0..n_assets {
                        if miss[dst_off + a].is_some() && self.fitted.missing[src_off + a].is_none()
                        {
                            vals[dst_off + a] = self.fitted.values[src_off + a];
                            miss[dst_off + a] = None;
                        }
                    }
                }
            }
        }
        let label = name.unwrap_or("strat_lgbm_oos").to_string();
        FactorValueRecord::from_signal_values(
            dates.clone(),
            instruments.clone(),
            &vals,
            &miss,
            label,
            self.baseline.market.clone(),
            self.baseline.as_of_micros,
            self.baseline.calendar.clone(),
            self.baseline.stable_calendar.clone(),
        )
        .map_err(|e| invalid(format!("StratLgbmResearch.to_factor failed: {e}")))
    }
}

/// Configurable walk-forward LightGBM options (AF-015 / AF-016 / AF-017 / AF-019 / AF-133).
#[derive(Debug, Clone)]
pub struct ResearchLgbmOptions {
    pub label: Option<String>,
    pub mask_expr: Option<String>,
    pub fit_mode: FitMode,
    pub rolling_window_days: Option<usize>,
    pub purge_gap: Option<usize>,
    pub lgbm_params: BTreeMap<String, String>,
    pub feature_transform: FeatureTransformKind,
    pub post_zscore: bool,
    pub include_model_text: bool,
    pub max_threads: Option<usize>,
    pub feature_names: Option<Vec<String>>,
    /// AF-133: Optional name-keyed feature monotonicity constraints (`feature_name -> -1 | 0 | 1`).
    /// Validated against resolved `feature_names` (fail-closed on unknown names) and mapped in
    /// exact feature order (unspecified features default to `0`).
    pub monotone_constraints: Option<BTreeMap<String, i8>>,
}

impl Default for ResearchLgbmOptions {
    fn default() -> Self {
        Self {
            label: None,
            mask_expr: None,
            fit_mode: FitMode::Expanding,
            rolling_window_days: None,
            purge_gap: None,
            lgbm_params: BTreeMap::new(),
            feature_transform: FeatureTransformKind::None,
            post_zscore: false,
            include_model_text: false,
            max_threads: None,
            feature_names: None,
            monotone_constraints: None,
        }
    }
}

fn resolve_lgbm_feature_names(
    factors: &[&FactorValueRecord],
    explicit: Option<&[String]>,
) -> Vec<String> {
    let features = factors.len();
    match explicit {
        Some(names) if names.len() == features => names.to_vec(),
        _ => factors
            .iter()
            .enumerate()
            .map(|(i, f)| {
                let expr = f.expression();
                if expr.is_empty() {
                    format!("f{i}")
                } else {
                    expr.to_string()
                }
            })
            .collect(),
    }
}

fn resolve_lgbm_monotone_constraints(
    named: Option<&BTreeMap<String, i8>>,
    feature_names: &[String],
    lgbm_params: &mut ResearchLgbmParams,
) -> Result<(), LabError> {
    if let Some(map) = named {
        if lgbm_params.monotone_constraints.is_some() {
            return Err(invalid(
                "pass monotone_constraints either via ResearchLgbmOptions.monotone_constraints or lgbm_params['monotone_constraints'], not both",
            ));
        }
        if map.is_empty() {
            return Err(invalid(
                "LightGBM monotone_constraints map must not be empty when specified",
            ));
        }
        let mut resolved = vec![0_i8; feature_names.len()];
        for (name, &dir) in map {
            if !(-1..=1).contains(&dir) {
                return Err(invalid(format!(
                    "LightGBM monotone_constraints[{name:?}] must be in {{-1, 0, 1}} (got {dir})"
                )));
            }
            let mut matched = false;
            for (idx, fname) in feature_names.iter().enumerate() {
                if fname == name {
                    resolved[idx] = dir;
                    matched = true;
                }
            }
            if !matched {
                return Err(invalid(format!(
                    "LightGBM monotone_constraints references unknown feature {name:?} (available: {feature_names:?})"
                )));
            }
        }
        lgbm_params.monotone_constraints = Some(resolved);
    }
    if let Some(ref mc) = lgbm_params.monotone_constraints
        && mc.len() != feature_names.len()
    {
        return Err(invalid(format!(
            "LightGBM monotone_constraints length {} != feature count {}",
            mc.len(),
            feature_names.len()
        )));
    }
    lgbm_params.validate().map_err(LabError::Strat)?;
    Ok(())
}

fn invalid(detail: impl Into<String>) -> LabError {
    LabError::Strat(StratError::InvalidRequest {
        detail: detail.into(),
    })
}

fn resource(detail: impl std::fmt::Display) -> LabError {
    LabError::ResourceLimit {
        detail: format!("LightGBM research: {detail}"),
    }
}

fn buffer<T>(capacity: usize) -> Result<Vec<T>, LabError> {
    let mut values = Vec::new();
    values.try_reserve_exact(capacity).map_err(resource)?;
    Ok(values)
}

pub(super) fn declaration(
    cadence: usize,
    trees: usize,
    model_bytes: usize,
) -> Result<LgbmTrainingDecl, LabError> {
    let mut parameters: BTreeMap<String, String> = [
        ("objective", "regression"),
        ("metric", "l2"),
        ("boosting_type", "gbdt"),
        ("num_leaves", "7"),
        ("max_depth", "3"),
        ("learning_rate", "0.05"),
        ("min_data_in_leaf", "20"),
        ("feature_fraction", "1.0"),
        ("bagging_fraction", "1.0"),
        ("bagging_freq", "0"),
        ("lambda_l1", "0.0"),
        ("lambda_l2", "0.0"),
        ("max_bin", "255"),
        ("deterministic", "true"),
        ("force_col_wise", "true"),
    ]
    .into_iter()
    .map(|(key, value)| (key.into(), value.into()))
    .collect();
    parameters.insert("n_estimators".into(), trees.to_string());
    LgbmTrainingDecl::new(cadence, parameters, 17, 1, 32, 4 * 1024 * 1024, model_bytes)
        .map_err(LabError::Strat)
}

#[cfg(test)]
#[allow(dead_code)]
fn unavailable(factors: &[&FactorValueRecord], cell: usize) -> Option<MissingReason> {
    if factors
        .iter()
        .any(|factor| factor.panel().missing[cell] == Some(MissingReason::NotTradable))
    {
        Some(MissingReason::NotTradable)
    } else if factors
        .iter()
        .any(|factor| factor.panel().missing[cell] == Some(MissingReason::NotInUniverse))
    {
        Some(MissingReason::NotInUniverse)
    } else if factors.iter().any(|factor| factor.values()[cell].is_some()) {
        None
    } else {
        Some(MissingReason::Missing)
    }
}

pub(crate) fn check_label_version(
    label: &alfars_data::legacy::research::StablePanelVersion,
    feature: &alfars_data::legacy::research::StablePanelVersion,
) -> Result<(), LabError> {
    check_label_version_with_pool(label, feature, None)
}

impl AlfarsLab {
    // The explicit inputs mirror the small public research surface.
    #[allow(clippy::too_many_arguments)]
    pub fn research_lgbm(
        &mut self,
        factors: &[&FactorValueRecord],
        fit_window: DateRange,
        inference_window: DateRange,
        cadence_days: usize,
        n_estimators: usize,
        max_task_allocation_bytes: usize,
    ) -> Result<StratLgbmResearch, LabError> {
        self.research_lgbm_with_options(
            factors,
            None,
            fit_window,
            inference_window,
            cadence_days,
            n_estimators,
            ResearchLgbmOptions::default(),
            max_task_allocation_bytes,
        )
    }

    /// Configurable, parallel walk-forward LightGBM research engine
    /// (AF-015 / AF-016 / AF-017 / AF-019).
    #[allow(clippy::too_many_arguments)]
    pub fn research_lgbm_with_options(
        &mut self,
        factors: &[&FactorValueRecord],
        mask_factor: Option<&FactorValueRecord>,
        fit_window: DateRange,
        inference_window: DateRange,
        cadence_days: usize,
        n_estimators: usize,
        options: ResearchLgbmOptions,
        max_task_allocation_bytes: usize,
    ) -> Result<StratLgbmResearch, LabError> {
        if cadence_days == 0 || n_estimators == 0 {
            return Err(invalid("LightGBM cadence and tree count must be positive"));
        }
        let mut lgbm_params = ResearchLgbmParams::defaults(n_estimators);
        lgbm_params.include_model_text = options.include_model_text;
        lgbm_params
            .apply_overrides(&options.lgbm_params)
            .map_err(LabError::Strat)?;
        let explicit_lgbm_threads = options.lgbm_params.contains_key("num_threads");

        let first = *factors
            .first()
            .ok_or_else(|| invalid("LightGBM research requires at least one factor"))?;
        let resolved_feature_names =
            resolve_lgbm_feature_names(factors, options.feature_names.as_deref());
        resolve_lgbm_monotone_constraints(
            options.monotone_constraints.as_ref(),
            &resolved_feature_names,
            &mut lgbm_params,
        )?;
        let resolved_mask = resolve_strat_mask(
            self,
            first,
            options.mask_expr.as_deref(),
            mask_factor,
            max_task_allocation_bytes as u64,
            options.max_threads.or_else(|| self.budget_max_threads()),
        )?;

        // Validates immutable factors, cutoff, complete lineage, axes and one lag.
        let baseline = self.preview_strat_ext_allow_single(
            factors,
            PreviewMethod::RankAverage,
            None,
            resolved_mask.as_deref(),
            alfars_strat::MissingPolicy::Renormalize,
            max_task_allocation_bytes,
        )?;
        if first.market() != "CN" {
            return Err(invalid(
                "LightGBM research currently requires daily CN factors",
            ));
        }
        let dates = first.dates().to_vec();
        let assets = first.instruments().len();
        let n_dates = dates.len();
        let cells = n_dates
            .checked_mul(assets)
            .ok_or_else(|| resource("shape overflow"))?;
        let features = factors.len();
        let cutoff_date = self.cutoff.map(|ts| {
            let days = ts.micros().saturating_sub(1) / 86_400_000_000;
            alfars_core::time::Date::from_days(days as u32)
        });
        let (fit_start, _fit_end, inference_start, inference_end) =
            resolve_walkforward_windows(&dates, fit_window, inference_window, cutoff_date)?;

        let window_count = (inference_end - inference_start + 1).div_ceil(cadence_days);
        let model_bytes = if options.include_model_text {
            window_count
                .checked_mul(4 * 1024 * 1024)
                .ok_or_else(|| resource("model size overflow"))?
        } else {
            window_count.saturating_mul(64 * 1024)
        };
        // AF-124: Mask-aware memory accounting (counts active cells under `resolved_mask`
        // and factor `NotInUniverse` instead of charging dense unmasked training buffers
        // and dense Python fitted-score projections across masked-out stocks).
        let fit_cell_start = fit_start.saturating_mul(assets);
        let fit_cell_end = inference_start.saturating_mul(assets);
        let mut active_cells = 0usize;
        let mut active_fit_cells = 0usize;
        for cell in 0..cells {
            let masked_out = resolved_mask.as_deref().is_some_and(|m| !m[cell])
                || factors
                    .iter()
                    .any(|f| f.panel().missing[cell] == Some(MissingReason::NotInUniverse));
            if !masked_out {
                active_cells += 1;
                if cell >= fit_cell_start && cell < fit_cell_end {
                    active_fit_cells += 1;
                }
            }
        }
        let fitted_allowance = FittedScores::allocation_bound_masked(
            inference_start - fit_start,
            assets,
            active_fit_cells,
            features,
        )?;
        let x_all_and_planes_bytes = features
            .checked_mul(8)
            .and_then(|value| value.checked_add(16))
            .and_then(|width| cells.checked_mul(width))
            .ok_or_else(|| resource("feature matrix size overflow"))?;
        let active_train_bytes = features
            .checked_mul(8)
            .and_then(|value| value.checked_add(32))
            .and_then(|width| active_cells.checked_mul(width))
            .ok_or_else(|| resource("active training matrix size overflow"))?;
        let estimate = x_all_and_planes_bytes
            .checked_add(active_train_bytes)
            .and_then(|value| value.checked_add(model_bytes))
            .and_then(|value| value.checked_add(fitted_allowance))
            .and_then(|value| value.checked_add(32 * 1024 * 1024))
            .and_then(|value| value.checked_add(baseline.estimated_allocation_bytes))
            .ok_or_else(|| resource("allocation estimate overflow"))?;
        let data_budget = max_task_allocation_bytes
            .checked_sub(estimate)
            .filter(|value| *value > 0)
            .ok_or_else(|| {
                resource(format!(
                    "requires more than {estimate} bytes including the Data stage; cap is {max_task_allocation_bytes}"
                ))
            })?;

        let evaluated_label = evaluate_strat_label(
            self,
            factors,
            options.label.as_deref(),
            resolved_mask.as_deref(),
            options.purge_gap,
            data_budget as u64,
        )?;
        let effective_purge = evaluated_label.effective_purge_sessions;
        let schedule = build_walkforward_schedule(
            fit_start,
            inference_start,
            inference_end,
            cadence_days,
            options.fit_mode,
            options.rolling_window_days,
            effective_purge,
        )?;

        // Pre-pack contiguous row-major feature matrix ONCE across all windows
        // (eliminates O(W * T * N * F) pointer chasing across separate factor vectors).
        let (x_all, cell_missing) = prepare_feature_matrix(
            factors,
            resolved_mask.as_deref(),
            options.feature_transform,
            None,
        );
        let label_vals = &evaluated_label.evidence.panel.values;

        // Resolve Rayon parallelism across independent walk-forward windows.
        // Keep per-window LightGBM num_threads=1 when running multiple windows
        // concurrently to avoid thread oversubscription AND preserve deterministic=True!
        let requested_threads = options.max_threads.or_else(|| self.budget_max_threads());
        let workers = parallel::Workers::resolve(requested_threads, true)?;
        let window_workers = workers.count().min(schedule.len().max(1)).max(1);
        if !explicit_lgbm_threads {
            if window_workers == 1 && workers.count() > 1 {
                lgbm_params.num_threads = workers.count();
            } else {
                lgbm_params.num_threads = 1;
            }
        }

        let fit_slice_for_w0 =
            &x_all[fit_start * assets * features..inference_start * assets * features];

        let run_window = |w_idx: usize,
                          (tr_s, tr_e, inf_s, inf_e): (usize, usize, usize, usize)|
         -> Result<
            (
                usize,
                usize,
                usize,
                usize,
                usize,
                alfars_strat::ResearchLgbmFit,
            ),
            LabError,
        > {
            let tr_cell_start = tr_s * assets;
            let tr_cell_end = (tr_e + 1) * assets;
            let active_tr_rows = (tr_cell_start..tr_cell_end)
                .filter(|&cell| {
                    cell_missing[cell].is_none() && label_vals[cell].is_some_and(|v| v.is_finite())
                })
                .count();
            if active_tr_rows == 0 {
                return Err(invalid("LightGBM window has no measured training rows"));
            }
            let mut x_tr = Vec::with_capacity(active_tr_rows * features);
            let mut y_tr = Vec::with_capacity(active_tr_rows);
            for cell in tr_cell_start..tr_cell_end {
                if cell_missing[cell].is_some() {
                    continue;
                }
                let Some(target) = label_vals[cell].filter(|v| v.is_finite()) else {
                    continue;
                };
                let target = target as f32;
                if !target.is_finite() {
                    return Err(invalid("LightGBM label is outside finite f32 range"));
                }
                let off = cell * features;
                x_tr.extend_from_slice(&x_all[off..off + features]);
                y_tr.push(target);
            }
            if y_tr.is_empty() {
                return Err(invalid("LightGBM window has no measured training rows"));
            }
            let inf_slice = &x_all[inf_s * assets * features..(inf_e + 1) * assets * features];
            let fit_slice = if w_idx == 0 {
                Some(fit_slice_for_w0)
            } else {
                None
            };
            let fitted =
                fit_predict_research(&lgbm_params, &x_tr, &y_tr, inf_slice, fit_slice, features)
                    .map_err(LabError::Strat)?;
            Ok((tr_s, tr_e, inf_s, inf_e, y_tr.len(), fitted))
        };

        let window_outputs: Vec<_> = if window_workers > 1 {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(window_workers)
                .build()
                .map_err(resource)?;
            // Largest-first (LPT) dispatch: expanding windows grow toward the end,
            // so scheduling in reverse avoids long-tail stragglers on multi-core CPUs.
            let mut indexed: Vec<(usize, _)> = pool.install(|| {
                (0..schedule.len())
                    .into_par_iter()
                    .rev()
                    .map(|w_idx| run_window(w_idx, schedule[w_idx]).map(|out| (w_idx, out)))
                    .collect::<Result<Vec<_>, _>>()
            })?;
            indexed.sort_unstable_by_key(|(w_idx, _)| *w_idx);
            indexed.into_iter().map(|(_, out)| out).collect()
        } else {
            schedule
                .iter()
                .enumerate()
                .map(|(w_idx, &w)| run_window(w_idx, w))
                .collect::<Result<Vec<_>, _>>()?
        };

        let mut values = buffer(cells)?;
        values.resize(cells, f64::NAN);
        let mut missing = buffer(cells)?;
        missing.resize(cells, Some(MissingReason::Missing));
        for c in 0..cells {
            if matches!(
                cell_missing[c],
                Some(MissingReason::NotInUniverse) | Some(MissingReason::NotTradable)
            ) {
                missing[c] = cell_missing[c].clone();
            }
        }
        let mut windows = buffer(schedule.len())?;
        let mut fitted_scores = FittedScores::new(
            &dates[fit_start..inference_start],
            assets,
            "lightgbm",
            "borrowed_factor_research",
        )?;

        for (w_idx, (tr_s, tr_e, inf_s, inf_e, train_n, fitted)) in
            window_outputs.into_iter().enumerate()
        {
            if w_idx == 0
                && let Some(fp) = fitted.fitted_predictions
            {
                for (offset, prediction) in fp.into_iter().enumerate() {
                    let cell = fit_start * assets + offset;
                    fitted_scores.missing[offset] = cell_missing[cell].clone();
                    if fitted_scores.missing[offset].is_none() {
                        fitted_scores.values[offset] = prediction;
                    }
                }
            }
            for (offset, prediction) in fitted.predictions.into_iter().enumerate() {
                let cell = inf_s * assets + offset;
                missing[cell] = cell_missing[cell].clone();
                if missing[cell].is_none() {
                    values[cell] = prediction;
                }
            }
            windows.push(StratResearchWindow {
                training_start: dates[tr_s].days(),
                training_end: dates[tr_e].days(),
                inference_start: dates[inf_s].days(),
                inference_end: dates[inf_e].days(),
                training_samples: train_n,
                model_text: fitted.model_text,
                feature_importance: fitted.feature_importance,
            });
        }

        if options.post_zscore {
            post_zscore_plane(&mut values, n_dates, assets);
        }

        let mut params_json = lgbm_params.to_json();
        if let Some(obj) = params_json.as_object_mut() {
            obj.insert(
                "label".into(),
                serde_json::json!(evaluated_label.label_expr),
            );
            obj.insert(
                "required_purge_sessions".into(),
                serde_json::json!(evaluated_label.required_purge_sessions),
            );
            obj.insert(
                "effective_purge_sessions".into(),
                serde_json::json!(evaluated_label.effective_purge_sessions),
            );
            obj.insert(
                "fit_mode".into(),
                serde_json::json!(options.fit_mode.as_str()),
            );
            obj.insert(
                "rolling_window_days".into(),
                serde_json::json!(options.rolling_window_days),
            );
            obj.insert(
                "feature_transform".into(),
                serde_json::json!(options.feature_transform.as_str()),
            );
            obj.insert("post_zscore".into(), serde_json::json!(options.post_zscore));
            obj.insert(
                "include_model_text".into(),
                serde_json::json!(options.include_model_text),
            );
            obj.insert("window_workers".into(), serde_json::json!(window_workers));
        }

        Ok(StratLgbmResearch {
            fitted: fitted_scores,
            baseline,
            library_selection: None,
            catalog_selection: None,
            origin: None,
            values,
            missing,
            label: evaluated_label.evidence,
            windows,
            feature_names: resolved_feature_names,
            parameters: params_json,
            estimated_allocation_bytes: estimate,
        })
    }

    /// Fit a single walk-forward LightGBM window anchored to `(fit_window, cadence_days, refit_mode)`
    /// and predict an unlagged `as_of` live feature cross-section (`AF-093`, `AF-094`).
    ///
    /// Guarantees bit-exact parity with [`AlfarsLab::research_lgbm_with_options`] while working
    /// cleanly at the live edge (`as_of == lab.cutoff`).
    #[allow(clippy::too_many_arguments)]
    pub fn research_lgbm_live_row(
        &mut self,
        factors: &[&FactorValueRecord],
        mask_factor: Option<&FactorValueRecord>,
        raw_as_of_features: &[Vec<f64>],
        live_mask_row: Option<&[bool]>,
        as_of_idx: usize,
        fit_window: Option<DateRange>,
        cadence_days: usize,
        n_estimators: usize,
        refit_mode: crate::live_predict::LiveRefitMode,
        options: ResearchLgbmOptions,
        max_task_allocation_bytes: usize,
    ) -> Result<Vec<f64>, LabError> {
        if cadence_days == 0 || n_estimators == 0 {
            return Err(invalid("LightGBM cadence and tree count must be positive"));
        }
        let features = factors.len();
        if features == 0 {
            return Err(invalid(
                "LightGBM live inference requires at least one factor",
            ));
        }
        if raw_as_of_features.len() != features {
            return Err(invalid(format!(
                "research_lgbm_live_row raw feature count {} != factor count {features}",
                raw_as_of_features.len()
            )));
        }

        let mut lgbm_params = ResearchLgbmParams::defaults(n_estimators);
        lgbm_params.include_model_text = false;
        lgbm_params
            .apply_overrides(&options.lgbm_params)
            .map_err(LabError::Strat)?;
        let resolved_feature_names =
            resolve_lgbm_feature_names(factors, options.feature_names.as_deref());
        resolve_lgbm_monotone_constraints(
            options.monotone_constraints.as_ref(),
            &resolved_feature_names,
            &mut lgbm_params,
        )?;
        if !options.lgbm_params.contains_key("num_threads") {
            let requested_threads = options.max_threads.or_else(|| self.budget_max_threads());
            let workers = parallel::Workers::resolve(requested_threads, true)?;
            lgbm_params.num_threads = workers.count().max(1);
        }

        let first = *factors
            .first()
            .ok_or_else(|| invalid("LightGBM live inference requires at least one factor"))?;
        let resolved_mask = resolve_strat_mask(
            self,
            first,
            options.mask_expr.as_deref(),
            mask_factor,
            max_task_allocation_bytes as u64,
            options.max_threads.or_else(|| self.budget_max_threads()),
        )?;

        let dates = first.dates().to_vec();
        let assets = first.instruments().len();
        let data_budget = (max_task_allocation_bytes as u64).max(64 * 1024 * 1024);
        let evaluated_label = evaluate_strat_label(
            self,
            factors,
            options.label.as_deref(),
            resolved_mask.as_deref(),
            options.purge_gap,
            data_budget,
        )?;
        let effective_purge = evaluated_label.effective_purge_sessions;
        let (tr_s, tr_e) = crate::strat_label::resolve_live_refit_train_window(
            &dates,
            as_of_idx,
            fit_window,
            cadence_days,
            options.fit_mode,
            options.rolling_window_days,
            effective_purge,
            refit_mode,
        )?;

        let (x_all, cell_missing) = prepare_feature_matrix(
            factors,
            resolved_mask.as_deref(),
            options.feature_transform,
            None,
        );
        let label_vals = &evaluated_label.evidence.panel.values;

        let tr_cell_start = tr_s * assets;
        let tr_cell_end = (tr_e + 1) * assets;
        let active_tr_rows = (tr_cell_start..tr_cell_end)
            .filter(|&cell| {
                cell_missing[cell].is_none() && label_vals[cell].is_some_and(|v| v.is_finite())
            })
            .count();
        if active_tr_rows == 0 {
            return Err(invalid(
                "LightGBM live window has no measured training rows",
            ));
        }
        let mut x_tr = Vec::with_capacity(active_tr_rows * features);
        let mut y_tr = Vec::with_capacity(active_tr_rows);
        for cell in tr_cell_start..tr_cell_end {
            if cell_missing[cell].is_some() {
                continue;
            }
            let Some(target) = label_vals[cell].filter(|v| v.is_finite()) else {
                continue;
            };
            let target = target as f32;
            if !target.is_finite() {
                return Err(invalid("LightGBM label is outside finite f32 range"));
            }
            let off = cell * features;
            x_tr.extend_from_slice(&x_all[off..off + features]);
            y_tr.push(target);
        }
        if y_tr.is_empty() {
            return Err(invalid(
                "LightGBM live window has no measured training rows",
            ));
        }

        // Transform the single unlagged `as_of` feature cross-section using the exact same
        // cross-sectional kernel (`ImputePolicy::Drop`, matching `prepare_feature_matrix(..., None)`).
        let transformed: Vec<Vec<f64>> = raw_as_of_features
            .iter()
            .map(|f| {
                crate::live_predict::transform_live_feature_row(
                    f,
                    live_mask_row,
                    options.feature_transform,
                    alfars_strat::ImputePolicy::Drop,
                )
            })
            .collect();

        let n_live = raw_as_of_features[0].len();
        let mut x_live = vec![f64::NAN; n_live * features];
        for a in 0..n_live {
            for f_idx in 0..features {
                x_live[a * features + f_idx] = transformed[f_idx][a];
            }
        }

        let fitted = fit_predict_research(&lgbm_params, &x_tr, &y_tr, &x_live, None, features)
            .map_err(LabError::Strat)?;

        let mut out = vec![f64::NAN; n_live];
        for a in 0..n_live {
            let active = live_mask_row.is_none_or(|m| m[a]);
            let any_finite = raw_as_of_features.iter().any(|f| f[a].is_finite());
            if active && any_finite && fitted.predictions[a].is_finite() {
                out[a] = fitted.predictions[a];
            }
        }
        if options.post_zscore {
            alfars_strat::transform_cs_row_in_place(&mut out, FeatureTransformKind::CsZScore);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alfars_core::time::{
        Date, Frequency, ResearchCtx, ResearchCutoff, Timestamp, VisibilityCtx,
    };
    use alfars_data::legacy::research::StablePanelVersion;
    use alfars_data::{FieldName, Master, PanelInput, PanelPriceBasis, PanelSpec, SyncMode, Usage};

    #[test]
    fn strat_research_label_version_real_data() {
        let mut fixture = alfars_data::testkit::tushare_daily_two_symbols_window(
            "strat_research_label_version_real_data",
            Date::from_civil(2024, 6, 11).unwrap(),
            Date::from_civil(2024, 6, 14).unwrap(),
            Some(4),
        );
        let master = Master::new(&fixture.env.archive, &fixture.env.registry);
        let pool = fixture.env.pool(&master);
        fixture
            .env
            .feed
            .sync(
                &pool,
                &fixture.source,
                &fixture.factor_table.1,
                SyncMode::FullBaseline,
                Some(fixture.window),
            )
            .unwrap();
        let context = VisibilityCtx::Research(ResearchCtx::new(
            ResearchCutoff::Instant(Timestamp::from_micros(fixture.as_of.micros() + 1)),
            0,
        ));
        let version = |names: &[&str]| {
            let fields = names
                .iter()
                .copied()
                .map(FieldName::new)
                .collect::<Vec<_>>();
            let inputs = fixture
                .symbols
                .iter()
                .map(|symbol| {
                    PanelInput::new(
                        fixture.factor_table.1,
                        alfars_data::storage::sources::stable_instrument_id(symbol),
                        fields.clone(),
                    )
                })
                .collect();
            let spec = PanelSpec::try_new(
                &fixture.env.registry,
                &fixture.env.symbol_ids,
                "CN".into(),
                inputs,
                fields,
                fixture.window,
                fixture.as_of,
                Frequency::D1,
                None,
                Usage::Research,
                PanelPriceBasis::Raw,
            )
            .unwrap();
            let panel = pool.panel(&context, &fixture.calendar, &spec).unwrap();
            StablePanelVersion::from_runtime(
                panel.version(),
                panel.dates(),
                panel.instruments(),
                &fixture.env.registry,
                "1d",
                None,
                None,
            )
            .unwrap()
        };
        let feature = version(&["close"]);
        let label = version(&["close", "open"]);
        // Real selected fields differ; shared source revisions must still agree.
        check_label_version(&label, &feature).unwrap();
        let mut corrected_identity = label.clone();
        // Adversarial provenance only. No price, volume, date or market row is fabricated.
        corrected_identity.inputs[0]
            .source
            .current
            .content_fingerprint
            .push_str(".changed");
        assert!(matches!(check_label_version(&corrected_identity, &feature),
            Err(LabError::Strat(StratError::InvalidRequest { detail })) if detail.contains("versions differ")));
        let mut different_cutoff = label;
        different_cutoff.as_of_micros += 1;
        assert!(check_label_version(&different_cutoff, &feature).is_err());
    }
}
