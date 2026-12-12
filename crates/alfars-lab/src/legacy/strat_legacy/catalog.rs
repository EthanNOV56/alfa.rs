//! CR-139: explicit pre-admission research from genuine frozen daily definitions.
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use serde::Serialize;

use super::catalog_source::{CatalogInputs, CatalogSource};
use super::feature_columns::FeatureColumns;
use super::lgbm_research::check_label_version_lineage;
use super::lgbm_research::library::{library_labels, preflight_library_features};
use super::lgbm_research::parallel::{FeatureJob, feature_batch, feature_stream};
use super::research_termination_source;
use crate::error::LabError;
use crate::factors::library::{LibraryDefinition, LibraryDirection};
use crate::legacy::factor_warehouse::{LegacyLabWarehouseExt, warehouse_state};
use crate::legacy::task_graph::lab_methods::{LegacyLabTaskGraphExt, LegacyTaskGraphState};
use crate::legacy::task_graph::records::FactorValueRecord;
use crate::legacy::task_graph::scheduler;
use crate::parallel::{ResearchPool, Workers};
use crate::session::AlfarsLab;
use alfars_contracts::domain_ids::expr::FactorDirection;
use alfars_core::time::{DateRange, TradingDate};
use alfars_data::legacy::research::LegacyResearchEnvExt;
use alfars_expr::OperatorRegistry;

const ORIGIN: &str = "experimental_unadmitted_catalog";
const METADATA_BYTES: usize = 32 * 1024 * 1024;
const MIN_PAIRS: usize = 20;

#[derive(Clone, Debug, Serialize)]
pub struct StratCatalogFactor {
    pub definition_id: String,
    pub name: String,
    pub source_ids: Vec<String>,
    pub expression_key: String,
    pub direction: FactorDirection,
    pub published_direction: LibraryDirection,
    pub calculation_window: DateRange,
    pub mean_rank_ic: Option<f64>,
    pub strength: Option<f64>,
    pub ic_dates: usize,
    pub finite_cells: usize,
    pub max_abs_selected_correlation: Option<f64>,
    pub max_correlation_peer_definition_id: Option<String>,
    pub max_correlation_pair_count: Option<usize>,
}

#[derive(Clone, Debug, Serialize)]
pub struct StratCatalogExclusion {
    pub definition_id: String,
    pub reason: String,
    pub peer_definition_id: Option<String>,
    pub correlation: Option<f64>,
    pub pair_count: Option<usize>,
}

#[derive(Clone, Debug, Serialize)]
pub struct StratCatalogSelectionSummary {
    pub origin: String,
    pub plan_id: String,
    pub library_version: String,
    pub cutoff_fingerprint: String,
    pub selection_window: DateRange,
    pub calculation_window: DateRange,
    pub max_abs_spearman: f64,
    pub correlation_comparisons: usize,
    pub pool: Vec<StratCatalogFactor>,
    pub selected: Vec<StratCatalogFactor>,
    pub excluded: Vec<StratCatalogExclusion>,
    pub source_identity: BTreeMap<String, String>,
    pub source_content_fingerprint: String,
}

/// Only native selection constructs this capability; summaries cannot authorize fits.
#[derive(Clone, Debug)]
pub struct StratCatalogSelection {
    pub(super) summary: StratCatalogSelectionSummary,
    pub(super) source: CatalogSource,
    pub(super) selected_indices: Vec<usize>,
}

impl StratCatalogSelection {
    pub fn summary(&self) -> &StratCatalogSelectionSummary {
        &self.summary
    }
}

fn invalid(detail: impl Into<String>) -> LabError {
    LabError::Strat(alfars_strat::StratError::InvalidRequest {
        detail: format!("LightGBM catalog selection: {}", detail.into()),
    })
}

fn resource(detail: impl std::fmt::Display) -> LabError {
    LabError::ResourceLimit {
        detail: format!("LightGBM catalog selection: {detail}"),
    }
}

fn filled<T: Clone>(count: usize, value: T) -> Result<Vec<T>, LabError> {
    let mut result = Vec::new();
    result.try_reserve_exact(count).map_err(resource)?;
    result.resize(count, value);
    Ok(result)
}

fn direction(published: LibraryDirection) -> FactorDirection {
    match published {
        LibraryDirection::Positive | LibraryDirection::Both => FactorDirection::Long,
        LibraryDirection::Negative => FactorDirection::Reverse,
    }
}

fn exclusion(id: &str, reason: &str) -> StratCatalogExclusion {
    StratCatalogExclusion {
        definition_id: id.into(),
        reason: reason.into(),
        peer_definition_id: None,
        correlation: None,
        pair_count: None,
    }
}

fn sorted_finite(values: &[f64]) -> Result<Vec<u32>, LabError> {
    if values.len() > u32::MAX as usize {
        return Err(resource("compact row indices exceed u32 capacity"));
    }
    let mut order = Vec::new();
    order.try_reserve_exact(values.len()).map_err(resource)?;
    order.extend(
        values
            .iter()
            .enumerate()
            .filter_map(|(i, v)| v.is_finite().then_some(i as u32)),
    );
    order.sort_unstable_by(|a, b| {
        values[*a as usize]
            .total_cmp(&values[*b as usize])
            .then(a.cmp(b))
    });
    Ok(order)
}

// Orders may span more observations than this pair. Ranks are always rebuilt
// on the exact finite intersection, including numeric ties across signed zero.
fn intersection_ranks(values: &[f64], order: &[u32], other: &[f64], ranks: &mut [f64]) -> usize {
    ranks.fill(f64::NAN);
    let mut cursor = 0;
    let mut count = 0;
    while cursor < order.len() {
        let start = cursor;
        let value = values[order[start] as usize];
        let mut tied = 0;
        while cursor < order.len() && values[order[cursor] as usize] == value {
            tied += usize::from(other[order[cursor] as usize].is_finite());
            cursor += 1;
        }
        if tied != 0 {
            let rank = count as f64 + (tied as f64 + 1.0) / 2.0;
            for &row in &order[start..cursor] {
                if other[row as usize].is_finite() {
                    ranks[row as usize] = rank;
                }
            }
            count += tied;
        }
    }
    count
}

// Compensate centered moment sums over the complete historical pair mask.
// Plain accumulation loses the required 1e-12 Spearman accuracy on real ties.
fn compensated_add(total: &mut (f64, f64), value: f64) {
    let next = total.0 + value;
    total.1 += if total.0.abs() >= value.abs() {
        (total.0 - next) + value
    } else {
        (value - next) + total.0
    };
    total.0 = next;
}

fn pair_correlation(
    left: &[f64],
    left_order: &[u32],
    right: &[f64],
    right_order: &[u32],
    left_ranks: &mut [f64],
    right_ranks: &mut [f64],
) -> (Option<f64>, usize) {
    let count = intersection_ranks(left, left_order, right, left_ranks);
    if count < MIN_PAIRS {
        return (None, count);
    }
    intersection_ranks(right, right_order, left, right_ranks);
    let mut left_sum = (0.0, 0.0);
    let mut right_sum = (0.0, 0.0);
    for (&x, &y) in left_ranks.iter().zip(right_ranks.iter()) {
        if x.is_finite() && y.is_finite() {
            compensated_add(&mut left_sum, x);
            compensated_add(&mut right_sum, y);
        }
    }
    let left_mean = (left_sum.0 + left_sum.1) / count as f64;
    let right_mean = (right_sum.0 + right_sum.1) / count as f64;
    let (mut cross, mut left_ss, mut right_ss) = ((0.0, 0.0), (0.0, 0.0), (0.0, 0.0));
    for (&x, &y) in left_ranks.iter().zip(right_ranks.iter()) {
        if x.is_finite() && y.is_finite() {
            let dx = x - left_mean;
            let dy = y - right_mean;
            compensated_add(&mut cross, dx * dy);
            compensated_add(&mut left_ss, dx * dx);
            compensated_add(&mut right_ss, dy * dy);
        }
    }
    let denominator = (left_ss.0 + left_ss.1).sqrt() * (right_ss.0 + right_ss.1).sqrt();
    if denominator == 0.0 || !denominator.is_finite() {
        (None, count)
    } else {
        (
            Some(((cross.0 + cross.1) / denominator).clamp(-1.0, 1.0)),
            count,
        )
    }
}

type Correlation = (Option<f64>, usize);

// Only visited errors matter: an earlier serial rejection ends the comparison.
fn visited_correlations(
    batch: Vec<Result<Correlation, LabError>>,
    bound: f64,
) -> Result<Vec<Correlation>, LabError> {
    let mut visited = Vec::with_capacity(batch.len());
    for result in batch {
        let pair = result?;
        let reject = pair.0.is_none_or(|value| value.abs() >= bound);
        visited.push(pair);
        if reject {
            break;
        }
    }
    Ok(visited)
}

fn correlation_batch(
    pool: &ResearchPool,
    columns: &FeatureColumns,
    values: &[f64],
    sorted: &[u32],
    peers: &[usize],
) -> Result<Vec<Result<Correlation, LabError>>, LabError> {
    // Each peer is a distinct retained column. A File's borrowed reader shares
    // its cursor, so parallelism across candidates (or duplicate peers) is not allowed.
    let peers = &peers[..peers.len().min(pool.workers())];
    if peers.iter().collect::<BTreeSet<_>>().len() != peers.len() {
        return Err(invalid("parallel correlation peers must be distinct"));
    }
    let bytes = (values.len() as u64)
        .checked_mul(28)
        .and_then(|n| n.checked_add(128 * 1024))
        .ok_or_else(|| resource("correlation workspace overflow"))?;
    pool.map(&vec![bytes; peers.len()], |i, _cap| {
        let peer_values = columns.read_column(peers[i]).map_err(LabError::Strat)?;
        let peer_order = columns.read_order(peers[i]).map_err(LabError::Strat)?;
        let mut left_ranks = filled(values.len(), f64::NAN)?;
        let mut right_ranks = filled(values.len(), f64::NAN)?;
        Ok(pair_correlation(
            values,
            sorted,
            &peer_values,
            &peer_order,
            &mut left_ranks,
            &mut right_ranks,
        ))
    })
}

fn daily_strength(
    values: &[f64],
    labels: &[f64],
    offsets: &[usize],
) -> Result<(Option<f64>, usize), LabError> {
    let maximum = offsets.windows(2).map(|w| w[1] - w[0]).max().unwrap_or(0);
    let mut left_ranks = filled(maximum, f64::NAN)?;
    let mut right_ranks = filled(maximum, f64::NAN)?;
    let mut sum = 0.0;
    let mut count = 0;
    for day in offsets.windows(2) {
        let left = &values[day[0]..day[1]];
        let right = &labels[day[0]..day[1]];
        let left_order = sorted_finite(left)?;
        let right_order = sorted_finite(right)?;
        if let (Some(statistic), _) = pair_correlation(
            left,
            &left_order,
            right,
            &right_order,
            &mut left_ranks[..left.len()],
            &mut right_ranks[..left.len()],
        ) {
            sum += statistic;
            count += 1;
        }
    }
    Ok(((count != 0).then(|| sum / count as f64), count))
}

pub(super) fn catalog_declarations(
    lab: &AlfarsLab,
    frozen: CatalogInputs<'_>,
) -> Result<(DateRange, Vec<(usize, LibraryDefinition)>), LabError> {
    lab.catalog_declarations_inner(frozen)
}

pub(crate) fn validate_catalog_selection(
    lab: &AlfarsLab,
    selection: &StratCatalogSelection,
) -> Result<(), LabError> {
    lab.validate_catalog_selection_inner(selection)
}

pub(super) fn select_lgbm_catalog_impl(
    lab: &mut AlfarsLab,
    plan_id: &str,
    max_abs_spearman: f64,
    max_task_allocation_bytes: usize,
) -> Result<StratCatalogSelection, LabError> {
    lab.select_lgbm_catalog_inner(plan_id, max_abs_spearman, max_task_allocation_bytes)
}

trait StratCatalogInternalExt {
    fn catalog_declarations_inner(
        &self,
        frozen: CatalogInputs<'_>,
    ) -> Result<(DateRange, Vec<(usize, LibraryDefinition)>), LabError>;
    fn validate_catalog_selection_inner(
        &self,
        selection: &StratCatalogSelection,
    ) -> Result<(), LabError>;
    fn select_lgbm_catalog_inner(
        &mut self,
        plan_id: &str,
        max_abs_spearman: f64,
        max_task_allocation_bytes: usize,
    ) -> Result<StratCatalogSelection, LabError>;
}

impl StratCatalogInternalExt for AlfarsLab {
    // All candidates are checked before acquiring observations, even if their
    // opposite sign or exact expression duplicate will not be evaluated.
    fn catalog_declarations_inner(
        &self,
        frozen: CatalogInputs<'_>,
    ) -> Result<(DateRange, Vec<(usize, LibraryDefinition)>), LabError> {
        frozen.validate_context(self)?;
        let first = frozen
            .candidates()
            .next()
            .ok_or_else(|| invalid("frozen pool is empty"))?;
        let calculation_window = first.calculation_window;
        if calculation_window.end() != frozen.selection_window().end()
            || calculation_window.start() > frozen.selection_window().start()
            || frozen.coverage().days.first().map(|d| d.date) != Some(calculation_window.start())
            || frozen.coverage().days.last().map(|d| d.date) != Some(calculation_window.end())
            || frozen
                .candidates()
                .any(|c| c.calculation_window != calculation_window)
        {
            return Err(invalid(
                "catalog route requires one exact frozen full-history window for all candidates",
            ));
        }
        let env = &self
            .data_env_ref()
            .ok_or_else(|| invalid("configured Data is required"))?
            .env;
        if env.routes.get("1d") != Some(&frozen.coverage().dataset)
            || env.dataset_sources.get(&frozen.coverage().dataset)
                != Some(&frozen.coverage().source)
        {
            return Err(invalid(
                "configured daily source differs from frozen catalog",
            ));
        }
        for (key, expected) in [
            ("dataset", &frozen.coverage().dataset),
            ("source", &frozen.coverage().source),
            ("content", &frozen.coverage().content_fingerprint),
            ("calendar", &frozen.coverage().calendar_fingerprint),
        ] {
            if frozen.data_dependencies().get(key) != Some(expected) {
                return Err(invalid("frozen source and coverage identities disagree"));
            }
        }
        let ids = frozen.definition_ids().iter().collect::<BTreeSet<_>>();
        let candidate_ids = frozen
            .candidates()
            .map(|c| c.definition_id)
            .collect::<BTreeSet<_>>();
        if ids.len() != frozen.definition_ids().len() || ids != candidate_ids {
            return Err(invalid(
                "definition inventory differs from candidate roster",
            ));
        }
        let fit_start = frozen
            .coverage()
            .days
            .iter()
            .position(|d| d.date == frozen.selection_window().start())
            .ok_or_else(|| invalid("selection start is not a measured trading date"))?;
        let mut declarations = Vec::with_capacity(ids.len());
        for id in ids {
            let definition = self.factor_definition(id)?;
            if definition.definition_id != *id
                || definition.library_version != frozen.library_version()
                || definition.warmup.minimum_observations > fit_start as u64
            {
                return Err(invalid(format!(
                    "{id}: changed identity or insufficient genuine warm-up"
                )));
            }
            if frozen.calculation_window(id) != Some(calculation_window) {
                return Err(invalid(format!("{id}: frozen calculation window differs")));
            }
            for field in &definition.required_fields {
                let name = field
                    .name
                    .strip_prefix("1d:")
                    .ok_or_else(|| invalid("catalog field is not daily"))?;
                let observed = frozen
                    .coverage()
                    .fields
                    .get(name)
                    .ok_or_else(|| invalid(format!("{id}: frozen field {name} is absent")))?;
                if observed.unit != field.unit {
                    return Err(invalid(format!(
                        "{id}: frozen field unit differs for {name}"
                    )));
                }
                let first = observed
                    .first_observation
                    .and_then(|date| {
                        frozen
                            .coverage()
                            .days
                            .iter()
                            .position(|day| day.date == date)
                    })
                    .ok_or_else(|| {
                        invalid(format!("{id}: {name} has no authentic observed start"))
                    })?;
                if fit_start
                    .checked_sub(first)
                    .is_none_or(|support| (support as u64) < definition.warmup.minimum_observations)
                {
                    return Err(invalid(format!(
                        "{id}: {name} has insufficient genuine warm-up"
                    )));
                }
            }
            let chosen_direction = direction(definition.direction);
            let mut chosen = None;
            for (index, declared) in frozen
                .candidates()
                .enumerate()
                .filter(|(_, c)| c.definition_id == id)
            {
                let saved = &frozen.specifications()[index];
                let mut current =
                    self.factor_library_candidate(id, &saved.universe, declared.direction)?;
                // Build/actor provenance belongs to the frozen declaration; the
                // current financial factory identity must otherwise match exactly.
                current.evidence.code_id = saved.evidence.code_id.clone();
                current.evidence.author = saved.evidence.author.clone();
                if current != *saved
                    || declared.source_ids != &definition.source_ids
                    || saved.universe != frozen.coverage().universe.name
                    || saved.direction != declared.direction
                {
                    return Err(invalid(format!(
                        "{id}: current factory differs from frozen declaration"
                    )));
                }
                if declared.direction == chosen_direction && chosen.replace(index).is_some() {
                    return Err(invalid(format!("{id}: duplicate frozen direction")));
                }
            }
            declarations.push((
                chosen.ok_or_else(|| invalid(format!("{id}: published direction is absent")))?,
                definition,
            ));
        }
        Ok((calculation_window, declarations))
    }

    fn validate_catalog_selection_inner(
        &self,
        selection: &StratCatalogSelection,
    ) -> Result<(), LabError> {
        let inputs = selection.source.inputs();
        let (window, declarations) = self.catalog_declarations_inner(inputs)?;
        let summary = &selection.summary;
        if summary.origin != ORIGIN
            || summary.calculation_window != window
            || summary.plan_id != inputs.plan_id()
            || summary.library_version != inputs.library_version()
            || summary.cutoff_fingerprint != inputs.cutoff_fingerprint()
            || summary.selection_window != inputs.selection_window()
            || &summary.source_identity != inputs.data_dependencies()
            || summary.source_content_fingerprint != inputs.coverage().content_fingerprint
            || summary.pool.len() != declarations.len()
            || summary.selected.len() != selection.selected_indices.len()
        {
            return Err(invalid(
                "catalog selection no longer matches its frozen identity",
            ));
        }
        for (selected, index) in summary.selected.iter().zip(&selection.selected_indices) {
            if !declarations.iter().any(|(i, d)| {
                *i == *index
                    && d.definition_id == selected.definition_id
                    && direction(d.direction) == selected.direction
                    && d.expression_key == selected.expression_key
            }) {
                return Err(invalid(
                    "selected order differs from the exact frozen factory",
                ));
            }
        }
        Ok(())
    }

    fn select_lgbm_catalog_inner(
        &mut self,
        plan_id: &str,
        max_abs_spearman: f64,
        max_task_allocation_bytes: usize,
    ) -> Result<StratCatalogSelection, LabError> {
        let termination_notices = research_termination_source(self, max_task_allocation_bytes)?;
        let termination_bytes = termination_notices
            .as_ref()
            .map_or(0, |s| s.estimated_allocation_bytes());
        let max_task_allocation_bytes = max_task_allocation_bytes
            .checked_sub(termination_bytes)
            .ok_or_else(|| resource("termination source exceeds research grant"))?;
        let workers = Workers::from_env()?;
        if !max_abs_spearman.is_finite() || max_abs_spearman <= 0.0 || max_abs_spearman > 1.0 {
            return Err(invalid("correlation bound must be in (0, 1]"));
        }
        if max_task_allocation_bytes <= METADATA_BYTES {
            return Err(resource("cap cannot hold catalog metadata"));
        }
        let store = warehouse_state(self)
            .and_then(|s| s.factor_warehouse.as_ref())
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
        let (calculation_window, declarations) = self.catalog_declarations_inner(frozen)?;
        let selection_window = frozen.selection_window();
        let mut summary = StratCatalogSelectionSummary {
            origin: ORIGIN.into(),
            plan_id: plan_id.into(),
            library_version: frozen.library_version().to_string(),
            cutoff_fingerprint: frozen.cutoff_fingerprint().to_string(),
            selection_window,
            calculation_window,
            max_abs_spearman,
            correlation_comparisons: 0,
            pool: Vec::with_capacity(declarations.len()),
            selected: Vec::new(),
            excluded: Vec::new(),
            source_identity: frozen.data_dependencies().clone(),
            source_content_fingerprint: frozen.coverage().content_fingerprint.clone(),
        };
        let mut seen = BTreeMap::new();
        let mut work = Vec::new();
        for (index, definition) in declarations {
            let pool_index = summary.pool.len();
            let id = definition.definition_id.clone();
            summary.pool.push(StratCatalogFactor {
                definition_id: id.clone(),
                name: definition.name,
                source_ids: definition.source_ids,
                expression_key: definition.expression_key.clone(),
                direction: direction(definition.direction),
                published_direction: definition.direction,
                calculation_window,
                mean_rank_ic: None,
                strength: None,
                ic_dates: 0,
                finite_cells: 0,
                max_abs_selected_correlation: None,
                max_correlation_peer_definition_id: None,
                max_correlation_pair_count: None,
            });
            if let Some(peer) = seen.get(&definition.expression_key) {
                let mut excluded = exclusion(&id, "duplicate_expression");
                excluded.peer_definition_id = Some(String::clone(peer));
                summary.excluded.push(excluded);
            } else {
                seen.insert(definition.expression_key, id);
                let reservation = self.reserve_factor_candidate(&frozen.specifications()[index])?;
                if &reservation.release_id != frozen.candidate(index).release_id
                    || &reservation.candidate_id != frozen.candidate(index).candidate_id
                {
                    return Err(invalid("saved declaration resolves to a different release"));
                }
                work.push((index, pool_index, reservation));
            }
        }
        let days = frozen.coverage().days.len();
        let assets = frozen.coverage().symbols.len();
        let cells = days
            .checked_mul(assets)
            .ok_or_else(|| resource("full shape overflow"))?;
        let rows = frozen
            .coverage()
            .days
            .iter()
            .filter(|d| d.date >= selection_window.start() && d.date <= selection_window.end())
            .try_fold(0usize, |n, d| n.checked_add(d.members))
            .ok_or_else(|| resource("member shape overflow"))?;
        if rows == 0 || rows > u32::MAX as usize {
            return Err(resource(
                "selection member rows are empty or exceed u32 capacity",
            ));
        }
        // One current column, compact labels/indices and daily scratch coexist
        // with Data. Pair screening later keeps only candidate and peer columns.
        let retained = rows
            .checked_mul(40)
            .and_then(|n| cells.checked_mul(256).and_then(|r| n.checked_add(r)))
            .and_then(|n| n.checked_add(METADATA_BYTES))
            .ok_or_else(|| resource("calculation allowance overflow"))?;
        let correlation_peak = rows
            .checked_mul(40)
            .and_then(|n| n.checked_add(METADATA_BYTES))
            .ok_or_else(|| resource("correlation allowance overflow"))?;
        if correlation_peak > max_task_allocation_bytes {
            return Err(resource(format!(
                "exact correlation needs {correlation_peak} bytes; cap is {max_task_allocation_bytes}"
            )));
        }
        let data_budget = max_task_allocation_bytes
            .checked_sub(retained)
            .filter(|n| *n > 0)
            .ok_or_else(|| {
                resource(format!(
                    "retained calculation allowance {retained} exceeds cap"
                ))
            })?;
        let warehouse_root = warehouse_state(self)
            .and_then(|s| s.factor_warehouse.as_ref())
            .ok_or_else(|| invalid("configured warehouse is required for private staging"))?
            .config()
            .root
            .clone();
        let required: BTreeMap<_, _> = frozen
            .coverage()
            .fields
            .iter()
            .map(|(name, field)| (name.clone(), field.unit.clone()))
            .collect();
        preflight_library_features(
            work.iter()
                .map(|(index, _, _)| &frozen.specifications()[*index]),
            frozen.coverage(),
            required.len(),
            retained as u64,
            workers,
            max_task_allocation_bytes as u64,
        )?;
        let mut columns =
            FeatureColumns::new(&warehouse_root, rows, work.len()).map_err(LabError::Strat)?;
        let context = self
            .research_ctx()
            .ok_or_else(|| invalid("research cutoff is required"))?;
        let (as_of, visibility) = scheduler::research_panel_query(context)?;
        let (data_env, slots) = self.data_env_mut_and_legacy_slots();
        let env = data_env.ok_or_else(|| invalid("configured Data is required"))?;
        if env.has_onboarding_inputs() {
            return Err(invalid("another bounded preparation is active on this Lab"));
        }
        tracing::info!(
            "Catalog selection: {} definitions, {} distinct expressions; genuine Data preparation",
            summary.pool.len(),
            work.len()
        );
        let inputs = Arc::new(
            env.env
                .materialize_daily_factor_inputs(
                    frozen.coverage(),
                    &required,
                    calculation_window,
                    as_of,
                    &visibility,
                    data_budget as u64,
                )
                .map_err(|e| scheduler::data_resource_error("catalog Data materialization", e))?,
        );
        if inputs.dates().len() != days
            || inputs.instruments().len() != assets
            || inputs
                .dates()
                .iter()
                .zip(&frozen.coverage().days)
                .any(|(date, day)| *date != TradingDate::from(day.date))
        {
            return Err(invalid(
                "materialized axes differ from frozen catalog coverage",
            ));
        }
        let mut row_cells = Vec::new();
        row_cells.try_reserve_exact(rows).map_err(resource)?;
        let mut day_offsets = Vec::with_capacity(days + 1);
        for (t, members) in inputs.participation.iter().enumerate() {
            if inputs.dates()[t] < TradingDate::from(selection_window.start())
                || inputs.dates()[t] > TradingDate::from(selection_window.end())
            {
                continue;
            }
            day_offsets.push(row_cells.len());
            if members.len() != frozen.coverage().days[t].members {
                return Err(invalid("materialized participation differs from coverage"));
            }
            for instrument in members {
                let i = inputs
                    .instruments()
                    .binary_search(instrument)
                    .map_err(|_| invalid("member absent from Data axis"))?;
                row_cells.push(t * assets + i);
            }
        }
        day_offsets.push(row_cells.len());
        if row_cells.len() != rows {
            return Err(invalid("materialized member rows differ from frozen count"));
        }
        let operators = OperatorRegistry::platform();
        let mut valid_columns = Vec::with_capacity(work.len());
        let mut compact_labels = Vec::new();
        let pool = ResearchPool::new(
            workers,
            inputs
                .retained_allocation_bytes
                .checked_add(retained as u64)
                .ok_or_else(|| resource("catalog shared overflow"))?,
            max_task_allocation_bytes as u64,
        )?;
        let registry = slots.get::<LegacyTaskGraphState>().map(|s| &s.registry);
        let jobs = work
            .iter()
            .map(|(index, _, reservation)| {
                let release = registry
                    .and_then(|r| r.stable_input_for_local(&reservation.local_factor_id))
                    .ok_or_else(|| invalid("reserved factor lost its stable binding"))?;
                Ok(FeatureJob {
                    candidate: &frozen.specifications()[*index],
                    reservation,
                    release: &release.release,
                })
            })
            .collect::<Result<Vec<_>, LabError>>()?;
        let first = feature_batch(
            &pool,
            &jobs,
            0,
            &env.env,
            &inputs,
            &operators,
            calculation_window,
            retained as u64,
        )?
        .pop()
        .ok_or_else(|| invalid("no feature for label acquisition"))??;
        if first.dates() != inputs.dates() || first.instruments() != inputs.instruments() {
            return Err(invalid(
                "calculated factor differs from authentic Data axes",
            ));
        }

        let remaining = (data_budget as u64)
            .checked_sub(inputs.retained_allocation_bytes)
            .and_then(|n| n.checked_sub(pool.overhead()))
            .ok_or_else(|| resource("Data owner exceeds budget"))?;
        let labels = library_labels(env, &inputs, &first, calculation_window, remaining, context)?;
        if labels.panel.dates != first.dates() || labels.panel.instruments != first.instruments() {
            return Err(invalid("label and factor axes differ"));
        }
        compact_labels.try_reserve_exact(rows).map_err(resource)?;
        compact_labels.extend(row_cells.iter().map(|cell| {
            labels.panel.values[*cell]
                .filter(|v| v.is_finite())
                .unwrap_or(f64::NAN)
        }));
        let label_version = labels.source_input_version;
        drop(labels.panel);

        let mut consume = |ordinal: usize, factor: FactorValueRecord| -> Result<(), LabError> {
            let (_, pool_index, _) = &work[ordinal];
            let row = &summary.pool[*pool_index];
            tracing::debug!(
                "Catalog feature {}/{}: {}",
                ordinal + 1,
                work.len(),
                row.name
            );
            if factor.dates() != inputs.dates() || factor.instruments() != inputs.instruments() {
                return Err(invalid(
                    "calculated factor differs from authentic Data axes",
                ));
            }

            check_label_version_lineage(&label_version, factor.stable_input_version())?;
            let mut values = Vec::new();
            values.try_reserve_exact(rows).map_err(resource)?;
            values.extend(row_cells.iter().map(|cell| {
                factor.values()[*cell]
                    .filter(|v| v.is_finite())
                    .unwrap_or(f64::NAN)
            }));
            drop(factor);
            let (mean, ic_dates) = daily_strength(&values, &compact_labels, &day_offsets)?;
            let row = &mut summary.pool[*pool_index];
            row.mean_rank_ic = mean;
            row.strength = mean.map(f64::abs);
            row.ic_dates = ic_dates;
            row.finite_cells = values.iter().filter(|v| v.is_finite()).count();
            if mean.is_none() {
                summary
                    .excluded
                    .push(exclusion(&row.definition_id, "no_valid_daily_rank_ic"));
                valid_columns.push(false);
            } else {
                valid_columns.push(true);
            }
            columns
                .write_column(ordinal, values.into_iter())
                .map_err(LabError::Strat)?;
            Ok(())
        };
        consume(0, first)?;
        feature_stream(
            &pool,
            &jobs[1..],
            &env.env,
            &inputs,
            &operators,
            calculation_window,
            retained as u64,
            |i, factor| consume(i + 1, factor),
        )?;
        drop(pool);
        columns.seal().map_err(LabError::Strat)?;
        // Source leases and full panels are gone before sorted row caches grow.
        drop((
            inputs,
            compact_labels,
            row_cells,
            day_offsets,
            label_version,
        ));
        let order = {
            let mut ranked = (0..work.len())
                .filter(|i| valid_columns[*i])
                .map(|i| {
                    let entry = work
                        .get(i)
                        .and_then(|w| summary.pool.get(w.1))
                        .ok_or_else(|| invalid("valid catalog column missing pool entry"))?;
                    let strength = entry
                        .strength
                        .ok_or_else(|| invalid("valid catalog column missing strength"))?;
                    Ok((i, strength, entry.definition_id.as_str()))
                })
                .collect::<Result<Vec<(usize, f64, &str)>, LabError>>()?;
            ranked.sort_by(
                |(_, left_strength, left_id), (_, right_strength, right_id)| {
                    right_strength
                        .total_cmp(left_strength)
                        .then(left_id.cmp(right_id))
                },
            );
            ranked.into_iter().map(|(i, _, _)| i).collect::<Vec<_>>()
        };
        let correlation_shared = (rows as u64)
            .checked_mul(12)
            .and_then(|n| n.checked_add(METADATA_BYTES as u64))
            .ok_or_else(|| resource("correlation shared overflow"))?;
        let pool = ResearchPool::new(
            workers,
            correlation_shared,
            max_task_allocation_bytes as u64,
        )?;
        let mut retained_columns: Vec<usize> = Vec::new();
        let mut selected_indices = Vec::new();
        let correlation_candidates = order.len();
        for (ordinal, column) in order.into_iter().enumerate() {
            let values = columns.read_column(column).map_err(LabError::Strat)?;
            let sorted = sorted_finite(&values)?;
            let row = &summary.pool[work[column].1];
            let mut rejection = None;
            let mut maximum: Option<(f64, String, usize)> = None;
            let mut next_peer = 0;
            'peers: while next_peer < retained_columns.len() {
                let batch = correlation_batch(
                    &pool,
                    &columns,
                    &values,
                    &sorted,
                    &retained_columns[next_peer..],
                )?;
                let start = next_peer;
                next_peer += batch.len();
                for (offset, (statistic, count)) in visited_correlations(batch, max_abs_spearman)?
                    .into_iter()
                    .enumerate()
                {
                    let peer = retained_columns[start + offset];
                    summary.correlation_comparisons += 1;
                    if let Some(value) = statistic
                        && maximum
                            .as_ref()
                            .is_none_or(|(prior, _, _)| value.abs() > *prior)
                    {
                        maximum = Some((
                            value.abs(),
                            summary.pool[work[peer].1].definition_id.clone(),
                            count,
                        ));
                    }
                    if statistic.is_none_or(|value| value.abs() >= max_abs_spearman) {
                        let mut excluded = exclusion(
                            &row.definition_id,
                            if statistic.is_some() {
                                "correlation_at_or_above_bound"
                            } else {
                                "correlation_not_evaluated"
                            },
                        );
                        excluded.peer_definition_id =
                            Some(summary.pool[work[peer].1].definition_id.clone());
                        excluded.correlation = statistic;
                        excluded.pair_count = Some(count);
                        rejection = Some(excluded);
                        break 'peers;
                    }
                }
            }
            if let Some(excluded) = rejection {
                summary.excluded.push(excluded);
            } else {
                columns
                    .write_order(column, &sorted)
                    .map_err(LabError::Strat)?;
                retained_columns.push(column);
                selected_indices.push(work[column].0);
                let row = &mut summary.pool[work[column].1];
                if let Some((statistic, peer, count)) = maximum {
                    row.max_abs_selected_correlation = Some(statistic);
                    row.max_correlation_peer_definition_id = Some(peer);
                    row.max_correlation_pair_count = Some(count);
                }
                summary.selected.push(row.clone());
            }
            tracing::debug!(
                "Catalog correlation {}/{}: {} retained",
                ordinal + 1,
                correlation_candidates,
                summary.selected.len()
            );
        }
        if summary.selected.len() + summary.excluded.len() != summary.pool.len() {
            return Err(invalid("pool disposition accounting differs"));
        }
        Ok(StratCatalogSelection {
            summary,
            source,
            selected_indices,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires authentic factor planes retained by the ranked consumer witness"]
    fn research_parallel_correlation_real() {
        let root = std::path::PathBuf::from(
            std::env::var_os("ALFARS_TEST_RANKED_CATALOG_ORACLE_DIR").unwrap(),
        );
        let output =
            std::path::PathBuf::from(std::env::var_os("ALFARS_TEST_PARALLEL_OUTPUT").unwrap());
        let metadata: serde_json::Value =
            serde_json::from_slice(&std::fs::read(root.join("metadata.json")).unwrap()).unwrap();
        let features = metadata["features"].as_array().unwrap();
        let rows = metadata["dates"].as_array().unwrap().len()
            * metadata["instruments"].as_array().unwrap().len();
        let retained = (rows * (features.len() * 12 + 40) + METADATA_BYTES) as u64;
        let cap = 512 * 1024 * 1024;
        let mut columns = FeatureColumns::new(&output, rows, features.len() + 1).unwrap();
        let originals = features
            .iter()
            .map(|feature| {
                let bytes =
                    std::fs::read(root.join(feature["values_file"].as_str().unwrap())).unwrap();
                assert_eq!(bytes.len(), rows * 8);
                bytes
                    .chunks_exact(8)
                    .map(|bytes| f64::from_le_bytes(bytes.try_into().unwrap()))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        for (i, values) in originals.iter().enumerate() {
            columns.write_column(i, values.iter().copied()).unwrap();
        }
        // Real values, with deliberately absent order metadata for the failure probe.
        columns
            .write_column(features.len(), originals[0].iter().copied())
            .unwrap();
        columns.seal().unwrap();
        let orders = originals
            .iter()
            .map(|values| sorted_finite(values).unwrap())
            .collect::<Vec<_>>();
        for (i, order) in orders.iter().enumerate() {
            columns.write_order(i, order).unwrap();
        }
        let peers = (0..features.len()).collect::<Vec<_>>();
        let pool = ResearchPool::new(Workers::for_test(8), retained, cap).unwrap();
        let mut report = Vec::new();
        let mut left = filled(rows, f64::NAN).unwrap();
        let mut right = filled(rows, f64::NAN).unwrap();
        for (i, values) in originals.iter().enumerate() {
            let parallel = correlation_batch(&pool, &columns, values, &orders[i], &peers).unwrap();
            assert_eq!(parallel.len(), peers.len());
            for (j, actual) in parallel.into_iter().enumerate() {
                let expected = pair_correlation(
                    values,
                    &orders[i],
                    &originals[j],
                    &orders[j],
                    &mut left,
                    &mut right,
                );
                let actual = actual.unwrap();
                assert_eq!(
                    (actual.0.map(f64::to_bits), actual.1),
                    (expected.0.map(f64::to_bits), expected.1)
                );
                report.push(
                    serde_json::json!({"left":i,"right":j,"statistic":actual.0,"pairs":actual.1}),
                );
            }
        }
        let error_batch = correlation_batch(
            &pool,
            &columns,
            &originals[0],
            &orders[0],
            &[0, features.len()],
        )
        .unwrap();
        assert_eq!(error_batch[0].as_ref().unwrap().0, Some(1.0));
        assert!(
            error_batch[1]
                .as_ref()
                .unwrap_err()
                .to_string()
                .contains("unwritten sorted order")
        );
        assert_eq!(visited_correlations(error_batch, 0.70).unwrap().len(), 1);
        let early_error = correlation_batch(
            &pool,
            &columns,
            &originals[0],
            &orders[0],
            &[features.len(), 0],
        )
        .unwrap();
        assert!(visited_correlations(early_error, 0.70).is_err());
        // Separate authentic immutable factor arrays under coexisting local pools.
        let other_pool = ResearchPool::new(Workers::for_test(1), retained, cap).unwrap();
        let other =
            correlation_batch(&other_pool, &columns, &originals[1], &orders[1], &[0]).unwrap();
        assert_eq!(
            other[0].as_ref().unwrap(),
            &pair_correlation(
                &originals[1],
                &orders[1],
                &originals[0],
                &orders[0],
                &mut left,
                &mut right
            )
        );
        drop(other_pool);
        assert!(correlation_batch(&pool, &columns, &originals[0], &orders[0], &[0, 0]).is_err());
        let (peak_active, peak_grant) = pool.measurements();
        assert!(peak_active > 1);
        assert!(peak_grant <= cap);
        let report = serde_json::json!({"results":report,"rows":rows,"peak_active":peak_active,"peak_grant":peak_grant,"cap":cap,
        "ordered_error":true,"duplicate_readers_rejected":true,
        "later_error_discarded":true,"earlier_error_propagated":true,"separate_immutable_inputs":true});
        serde_json::to_writer_pretty(
            std::fs::File::create(output.join("parallel-correlation.json")).unwrap(),
            &report,
        )
        .unwrap();
        println!("PARALLEL_CORRELATION_REAL {report}");
    }

    #[test]
    #[ignore = "requires genuine catalog oracle files and independent SciPy correlation references"]
    fn strat_catalog_correlation_real_witness() {
        let directory = std::path::PathBuf::from(
            std::env::var_os("ALFARS_TEST_LGBM_CATALOG_ORACLE_DIR").unwrap(),
        );
        let read_json = |path: &std::path::Path| -> serde_json::Value {
            serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
        };
        let metadata = read_json(&directory.join("metadata.json"));
        let run = directory.parent().unwrap();
        let selection = read_json(&run.join("catalog-real-fixture/selection.json"));
        let references = read_json(&run.join("catalog-correlation-accuracy.json"));
        assert_eq!(metadata["plan_id"], selection["plan_id"]);
        assert_eq!(metadata["selection_window"], selection["selection_window"]);
        assert_eq!(metadata["source_identity"], selection["source_identity"]);
        assert_eq!(metadata["lag_sessions"], 1);
        let features = metadata["features"].as_array().unwrap();
        assert_eq!(features.len(), 6);
        let days = metadata["dates"].as_array().unwrap();
        let width = metadata["instruments"].as_array().unwrap().len();
        let cells = days.len().checked_mul(width).unwrap();
        let membership =
            std::fs::read(directory.join(metadata["participation_file"].as_str().unwrap()))
                .unwrap();
        assert_eq!(membership.len(), cells);
        assert!(membership.iter().all(|value| *value <= 1));
        let start = selection["selection_window"]["start"].as_i64().unwrap();
        let end = selection["selection_window"]["end"].as_i64().unwrap();
        assert!(
            end < alfars_core::time::Date::from_civil(2020, 1, 1)
                .unwrap()
                .days() as i64
        );
        let rows = (0..cells)
            .filter(|cell| {
                let day = days[*cell / width].as_i64().unwrap();
                day >= start && day <= end && membership[*cell] == 1
            })
            .collect::<Vec<_>>();
        // Compact values/orders, row indices, two ranks, a sign transform, and one
        // streamed-file decode coexist; no lake or source acquisition is needed.
        let estimate = rows.len() * (features.len() * 12 + 32) + cells * 9 + 16 * 1024 * 1024;
        assert!(
            estimate <= 200 * 1024 * 1024,
            "real witness exceeds its 200 MiB allowance"
        );
        let mut columns = BTreeMap::new();
        for feature in features {
            let index = columns.len();
            let saved = &selection["selected"][index];
            assert_eq!(feature["definition_id"], saved["definition_id"]);
            assert_eq!(
                metadata["selected_definition_ids"][index],
                saved["definition_id"]
            );
            let bytes =
                std::fs::read(directory.join(feature["values_file"].as_str().unwrap())).unwrap();
            let missing =
                std::fs::read(directory.join(feature["missing_file"].as_str().unwrap())).unwrap();
            assert_eq!(bytes.len(), cells * 8);
            assert_eq!(missing.len(), cells);
            let values = rows
                .iter()
                .map(|cell| {
                    let value =
                        f64::from_le_bytes(bytes[cell * 8..cell * 8 + 8].try_into().unwrap());
                    assert!(missing[*cell] <= 4);
                    assert_eq!(value.is_finite(), missing[*cell] == 0);
                    value
                })
                .collect::<Vec<_>>();
            let order = sorted_finite(&values).unwrap();
            assert!(
                columns
                    .insert(saved["name"].as_str().unwrap().to_string(), (values, order))
                    .is_none()
            );
        }
        let mut left_ranks = vec![f64::NAN; rows.len()];
        let mut right_ranks = vec![f64::NAN; rows.len()];
        let results = references["results"].as_array().unwrap();
        assert_eq!(results.len(), features.len() * (features.len() - 1) / 2);
        let mut maximum = 0.0_f64;
        for expected in results {
            let (left, left_order) = &columns[expected["left"].as_str().unwrap()];
            let (right, right_order) = &columns[expected["right"].as_str().unwrap()];
            let (actual, count) = pair_correlation(
                left,
                left_order,
                right,
                right_order,
                &mut left_ranks,
                &mut right_ranks,
            );
            assert_eq!(count as u64, expected["pairs"].as_u64().unwrap());
            let error = (actual.unwrap() - expected["reference"].as_f64().unwrap()).abs();
            assert!(
                error <= 1e-12,
                "external Spearman mismatch: {expected}, error={error}"
            );
            maximum = maximum.max(error);
        }
        let (values, order) = columns.values().next().unwrap();
        let (same, same_count) = pair_correlation(
            values,
            order,
            values,
            order,
            &mut left_ranks,
            &mut right_ranks,
        );
        assert!((same.unwrap() - 1.0).abs() <= 1e-12);
        let reversed = values.iter().map(|value| -*value).collect::<Vec<_>>();
        let reverse_order = sorted_finite(&reversed).unwrap();
        let (reverse, reverse_count) = pair_correlation(
            values,
            order,
            &reversed,
            &reverse_order,
            &mut left_ranks,
            &mut right_ranks,
        );
        assert_eq!(same_count, reverse_count);
        assert!((reverse.unwrap() + 1.0).abs() <= 1e-12);
        let (tied, tied_order) = &columns["technical.imax_10:root"];
        let actual_tie = tied_order
            .windows(MIN_PAIRS)
            .find(|group| tied[group[0] as usize] == tied[group[MIN_PAIRS - 1] as usize])
            .unwrap();
        let constant = actual_tie
            .iter()
            .map(|row| tied[*row as usize])
            .collect::<Vec<_>>();
        let constant_order = sorted_finite(&constant).unwrap();
        assert_eq!(
            pair_correlation(
                &constant,
                &constant_order,
                &constant,
                &constant_order,
                &mut left_ranks[..MIN_PAIRS],
                &mut right_ranks[..MIN_PAIRS]
            ),
            (None, MIN_PAIRS)
        );
        println!(
            "REAL_CATALOG_CORRELATION comparisons={} max_abs_error={maximum:e} same={} reverse={} authentic_constant_pairs={} constant_value={}",
            results.len(),
            same.unwrap(),
            reverse.unwrap(),
            constant.len(),
            constant[0]
        );
    }
}
