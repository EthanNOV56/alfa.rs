//! CR-123: ephemeral chronological fits from genuine FactorRun products.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use super::catalog::{self, StratCatalogSelection};
use super::catalog_source::{CatalogInputs, CatalogSource};
use super::library::StratLibrarySelection;
use crate::data::FactorPanelLineage;
use crate::error::LabError;
use crate::legacy::factor_warehouse::{LegacyLabWarehouseExt, onboarding, warehouse_state};
use crate::legacy::task_graph::lab_methods::LegacyLabTaskGraphExt;
use crate::modeling::label::{
    LabelMissingKind, LabelPanelEvidence, LabelPanelWire, check_label_version_with_pool,
};
use crate::modeling::lgbm::{
    FittedScores, PREDICTION_ROWS, StratLgbmResearch, StratResearchWindow,
    lgbm_declaration as declaration,
};
use crate::modeling::preview::StratPreview;
use crate::session::AlfarsLab;
use alfars_contracts::market::missing::MissingReason;
use alfars_core::time::DateRange;
use alfars_diag::legacy::factor_evidence::{FactorLabelEvidence, LabelMissingReason};
use alfars_strat::StratError;

pub(crate) mod benchmarks;
pub(crate) mod execution;
pub(crate) mod library;
pub(crate) mod parallel;
pub use execution::StratResearchBacktest;

// Public producers always retain their projection reserve. The native variant
// requires a capability constructible only inside the private replay driver.
#[derive(Clone, Copy)]
enum ResearchProjection {
    Public,
}

impl ResearchProjection {
    fn model(self, allocation: library::ResearchAllocation) -> library::ResearchAllocation {
        match self {
            Self::Public => allocation,
        }
    }

    fn pair(self, allocation: library::BenchmarkAllocation) -> library::BenchmarkAllocation {
        match self {
            Self::Public => allocation,
        }
    }

    fn pair_retained(
        self,
        equal: &StratFactorBenchmark,
        ic: &StratFactorBenchmark,
    ) -> Result<usize, LabError> {
        match self {
            Self::Public => factor_benchmark_pair_retained_bytes(equal, ic),
        }
    }
}

#[derive(Clone, Debug)]
enum ResearchSelection {
    Admitted(Box<StratLibrarySelection>),
    Catalog(Box<StratCatalogSelection>),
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

fn catalog_benchmark_roster(
    lab: &AlfarsLab,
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
    let (calculation_window, declarations) = catalog::catalog_declarations(lab, frozen)?;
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
    lab: &mut AlfarsLab,
    plan_id: &str,
    definition_ids: &[String],
) -> Result<ResearchSelection, LabError> {
    let source = {
        let store = warehouse_state(lab)
            .and_then(|s| s.factor_warehouse.as_ref())
            .ok_or_else(|| invalid("configured factor warehouse is required"))?;
        CatalogSource::load(store, plan_id)?
    };
    let (selected_indices, summary) = {
        let frozen = source.inputs();
        let universe = frozen.coverage().universe.clone();
        lab.universe_define(
            &universe.name,
            &universe.base_alias,
            universe.excludes,
            None,
        )?;
        catalog_benchmark_roster(lab, source.inputs(), definition_ids)?
    };
    Ok(ResearchSelection::CatalogRoster(CatalogBenchmarkRoster {
        source,
        selected_indices,
        summary,
    }))
}

fn validate_research_selection(
    lab: &mut AlfarsLab,
    selection: &ResearchSelection,
) -> Result<(), LabError> {
    selection.inputs().validate_context(lab)?;
    let universe = selection.inputs().coverage().universe.clone();
    lab.universe_define(
        &universe.name,
        &universe.base_alias,
        universe.excludes,
        None,
    )?;
    match selection {
        ResearchSelection::Catalog(cat) => catalog::validate_catalog_selection(lab, cat),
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
            let (indices, summary) = catalog_benchmark_roster(lab, roster.source.inputs(), &ids)?;
            if indices != roster.selected_indices || summary != roster.summary {
                return Err(invalid(
                    "benchmark roster differs from current frozen factory",
                ));
            }
            Ok(())
        }
        ResearchSelection::Admitted(admitted) => {
            let publication = onboarding::onboarding_publication(lab, &admitted.frozen)?
                .ok_or_else(|| invalid("selected cohort publication is absent"))?;
            if publication.warehouse_batch_id != admitted.summary.warehouse_batch_id {
                return Err(invalid("selected warehouse publication changed"));
            }
            for selected in &admitted.summary.selected {
                let current = lab.factor_get(&selected.release_id)?;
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
            size_of::<Option<LabelMissingReason>>(),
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

fn stable_panel_to_lineage(
    v: &alfars_data::legacy::research::StablePanelVersion,
) -> Result<FactorPanelLineage, LabError> {
    let bytes = serde_json::to_vec(v).map_err(|e| invalid(format!("panel lineage encode: {e}")))?;
    serde_json::from_slice(&bytes).map_err(|e| invalid(format!("panel lineage decode: {e}")))
}

pub(crate) fn check_label_version(
    label: &alfars_data::legacy::research::StablePanelVersion,
    feature: &alfars_data::legacy::research::StablePanelVersion,
) -> Result<(), LabError> {
    let label_l = stable_panel_to_lineage(label)?;
    let feature_l = stable_panel_to_lineage(feature)?;
    check_label_version_with_pool(&label_l, &feature_l, None)
}

pub(crate) fn check_label_version_lineage(
    label: &alfars_data::legacy::research::StablePanelVersion,
    feature: &FactorPanelLineage,
) -> Result<(), LabError> {
    let label_l = stable_panel_to_lineage(label)?;
    check_label_version_with_pool(&label_l, feature, None)
}

pub(crate) fn factor_label_to_core_evidence(
    label: FactorLabelEvidence,
) -> Result<LabelPanelEvidence, LabError> {
    let source_input_version = stable_panel_to_lineage(&label.source_input_version)?;
    let missing = label
        .panel
        .missing
        .into_iter()
        .map(|m| {
            m.map(|reason| match reason {
                LabelMissingReason::OutsideParticipation => LabelMissingKind::OutsideParticipation,
                LabelMissingReason::ReturnSessionUnavailable => {
                    LabelMissingKind::ReturnSessionUnavailable
                }
                LabelMissingReason::CloseMissing => LabelMissingKind::CloseMissing,
                LabelMissingReason::PrevCloseMissing => LabelMissingKind::PrevCloseMissing,
                LabelMissingReason::NonfiniteOrNonpositiveClose => {
                    LabelMissingKind::NonfiniteOrNonpositiveClose
                }
                LabelMissingReason::NonfiniteOrNonpositivePrevClose => {
                    LabelMissingKind::NonfiniteOrNonpositivePrevClose
                }
            })
        })
        .collect();
    Ok(LabelPanelEvidence {
        schema_version: label.schema_version,
        panel: LabelPanelWire {
            schema_version: label.panel.schema_version,
            dates: label.panel.dates,
            instruments: label.panel.instruments,
            values: label.panel.values,
            missing,
            payload_fingerprint: label.panel.payload_fingerprint,
        },
        source_input_version,
        source_payload_fingerprint: label.source_payload_fingerprint,
        deterministic_fingerprint: label.deterministic_fingerprint,
    })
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
    #[ignore = "requires local Tushare lake"]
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
