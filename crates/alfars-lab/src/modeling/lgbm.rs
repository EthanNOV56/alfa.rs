//! Declarative parallel walk-forward LightGBM modeling engine (`AF-015`..`AF-133`)
//! and pure initial-fit score carrier (`FittedScores`), zero-legacy core.

use std::collections::BTreeMap;

use rayon::prelude::*;

use alfars_contracts::market::missing::MissingReason;
use alfars_core::time::{Date, DateRange, TradingDate};
use alfars_learn::{
    RefitCadence, ResearchLgbmFitInput, build_walkforward_schedule_with_cadence,
    fit_predict_research_ext, is_ranking_objective,
};
use alfars_strat::{
    FeatureTransformKind, FitMode, ImputePolicy, LiveRefitMode, PreviewMethod, ResearchLgbmParams,
    StratError, WalkForwardBounds, WalkForwardWindow, post_zscore_plane, prepare_feature_matrix,
    resolve_lgbm_monotone_constraints, resolve_live_refit_train_window,
    resolve_walkforward_windows, transform_and_impute_cs_row,
};

use crate::data::factor_record::FactorValueRecord;
use crate::error::LabError;
use crate::factors::matrix::eval_lagged_expr_aligned;
use crate::factors::postprocess::resolve_strat_mask;
use crate::modeling::label::{LabelPanelEvidence, evaluate_research_label, factor_panel_views};
use crate::modeling::preview::{StratPreview, preview_strat_ext_allow_single};
use crate::parallel::Workers;
use crate::session::AlfarsLab;

const PREDICTION_ROWS: usize = 1024;
const CELL_BYTES: usize = 256;
const DATE_BYTES: usize = 128;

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

pub(crate) fn buffer<T>(capacity: usize) -> Result<Vec<T>, LabError> {
    let mut values = Vec::new();
    values.try_reserve_exact(capacity).map_err(resource)?;
    Ok(values)
}

/// Initial-fit diagnostics carried by `StratLgbmResearch` (and legacy W2 benchmarks).
#[derive(Debug)]
pub(crate) struct FittedScores {
    pub(crate) dates: Vec<TradingDate>,
    pub(crate) values: Vec<f64>,
    pub(crate) missing: Vec<Option<MissingReason>>,
    pub(crate) summary: serde_json::Value,
}

impl FittedScores {
    pub(crate) fn allocation_bound(
        days: usize,
        assets: usize,
        features: usize,
    ) -> Result<usize, LabError> {
        days.checked_mul(assets)
            .and_then(|cells| cells.checked_mul(CELL_BYTES))
            .and_then(|bytes| {
                days.checked_mul(DATE_BYTES)
                    .and_then(|n| bytes.checked_add(n))
            })
            .and_then(|bytes| {
                features
                    .checked_mul(PREDICTION_ROWS * 16)
                    .and_then(|n| bytes.checked_add(n))
            })
            .and_then(|bytes| bytes.checked_add(16 * 1024 * 1024))
            .ok_or_else(|| resource("fitted-score allocation overflow"))
    }

    pub(crate) fn allocation_bound_masked(
        days: usize,
        assets: usize,
        active_cells: usize,
        features: usize,
    ) -> Result<usize, LabError> {
        let total_cells = days
            .checked_mul(assets)
            .ok_or_else(|| resource("fitted-score shape overflow"))?;
        let full = Self::allocation_bound(days, assets, features)?;
        if active_cells >= total_cells {
            return Ok(full);
        }
        let native_dense = total_cells
            .checked_mul(size_of::<f64>() + size_of::<Option<MissingReason>>())
            .ok_or_else(|| resource("fitted-score native allocation overflow"))?;
        let active_proj = active_cells
            .checked_mul(CELL_BYTES)
            .ok_or_else(|| resource("fitted-score active projection overflow"))?;
        let masked_total = native_dense
            .checked_add(active_proj)
            .and_then(|bytes| {
                days.checked_mul(DATE_BYTES)
                    .and_then(|n| bytes.checked_add(n))
            })
            .and_then(|bytes| {
                features
                    .checked_mul(PREDICTION_ROWS * 16)
                    .and_then(|n| bytes.checked_add(n))
            })
            .and_then(|bytes| bytes.checked_add(16 * 1024 * 1024))
            .ok_or_else(|| resource("fitted-score masked allocation overflow"))?;
        Ok(masked_total.min(full))
    }

    pub(crate) fn new(
        dates: &[TradingDate],
        assets: usize,
        method: &str,
        origin: &str,
    ) -> Result<Self, LabError> {
        let cells = dates
            .len()
            .checked_mul(assets)
            .ok_or_else(|| resource("fitted-score shape overflow"))?;
        let mut values = buffer(cells)?;
        values.resize(cells, f64::NAN);
        let mut missing = buffer(cells)?;
        missing.resize(cells, Some(MissingReason::Missing));
        let mut rows = buffer(dates.len())?;
        rows.extend_from_slice(dates);
        Ok(Self {
            dates: rows,
            values,
            missing,
            summary: serde_json::json!({
                "kind": "fitted_in_sample", "method": method, "origin": origin,
                "fit_window": {
                    "start": dates.first().copied().map_or(0, TradingDate::days),
                    "end": dates.last().copied().map_or(0, TradingDate::days),
                },
                "initial_window_index": 0, "lag_sessions": 1,
                "lineage": "parent result: same instruments, factor and Data identities, and initial model/IC window",
                "qualification": "Training-period diagnostic using the initial fitted model or weights and potentially full-fit feature selection; not OOS evidence, admission or standalone execution authority. The sealed parent may authorize retrospective research replay.",
                "source_qualification": if origin.starts_with("experimental_") {
                    "retrospective research under revised Alpha190 numerical policy following 2021 domain inspection; not an untouched holdout"
                } else { "unchanged parent research qualification" },
            }),
        })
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
#[derive(Debug)]
pub struct StratLgbmResearch {
    fitted: FittedScores,
    baseline: StratPreview,
    library_selection: Option<serde_json::Value>,
    catalog_selection: Option<serde_json::Value>,
    values: Vec<f64>,
    missing: Vec<Option<MissingReason>>,
    label: LabelPanelEvidence,
    parameters: serde_json::Value,
    windows: Vec<StratResearchWindow>,
    feature_names: Vec<String>,
    estimated_allocation_bytes: usize,
}

impl StratLgbmResearch {
    pub fn fitted_dates(&self) -> &[TradingDate] {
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
        &self.values
    }
    pub fn missing(&self) -> &[Option<MissingReason>] {
        &self.missing
    }
    pub fn label(&self) -> &LabelPanelEvidence {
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
    pub fn catalog_selection(&self) -> Option<&serde_json::Value> {
        self.catalog_selection.as_ref()
    }
    pub fn library_selection(&self) -> Option<&serde_json::Value> {
        self.library_selection.as_ref()
    }

    /// Convert OOS (or `include_fitted=True` combined) LightGBM predictions into a
    /// `lag_sessions == 1` `FactorValueRecord` preserving `NotInUniverse` and Lab
    /// `as_of`/calendar provenance (`AF-018`).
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
            let date_map: BTreeMap<TradingDate, usize> = dates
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
        )
        .map_err(|e| invalid(format!("StratLgbmResearch.to_factor failed: {e}")))
    }
}

/// Configurable walk-forward LightGBM options (`AF-015`..`AF-133`, extended ArborSum `0.2.1`).
#[derive(Debug, Clone)]
pub struct ResearchLgbmOptions {
    pub label: Option<String>,
    pub mask_expr: Option<String>,
    pub fit_mode: FitMode,
    pub rolling_window_days: Option<usize>,
    pub refit_cadence: Option<RefitCadence>,
    pub purge_gap: Option<usize>,
    pub lgbm_params: BTreeMap<String, String>,
    pub feature_transform: FeatureTransformKind,
    pub post_zscore: bool,
    pub include_model_text: bool,
    pub max_threads: Option<usize>,
    pub feature_names: Option<Vec<String>>,
    pub monotone_constraints: Option<BTreeMap<String, i8>>,
    pub sample_weight_expr: Option<String>,
    pub eval_frac: Option<f64>,
    pub early_stopping_rounds: Option<u32>,
    pub train_stride: usize,
    pub ndcg_truncation: Option<u32>,
}

impl Default for ResearchLgbmOptions {
    fn default() -> Self {
        Self {
            label: None,
            mask_expr: None,
            fit_mode: FitMode::Expanding,
            rolling_window_days: None,
            refit_cadence: None,
            purge_gap: None,
            lgbm_params: BTreeMap::new(),
            feature_transform: FeatureTransformKind::None,
            post_zscore: false,
            include_model_text: false,
            max_threads: None,
            feature_names: None,
            monotone_constraints: None,
            sample_weight_expr: None,
            eval_frac: None,
            early_stopping_rounds: None,
            train_stride: 1,
            ndcg_truncation: None,
        }
    }
}

struct AssembledLgbmBlock {
    features: Vec<f64>,
    labels: Vec<f32>,
    weights: Option<Vec<f64>>,
    groups: Option<Vec<u32>>,
}

#[allow(
    clippy::too_many_arguments,
    reason = "assembling a purged training or validation block requires panel slices, date range, and ranking/weight flags"
)]
fn assemble_lgbm_date_range(
    x_all: &[f64],
    cell_missing: &[Option<MissingReason>],
    label_vals: &[Option<f64>],
    sample_weights_plane: Option<&[f64]>,
    date_start: usize,
    date_end: usize,
    assets: usize,
    features: usize,
    is_ranking: bool,
    ctx_label: &str,
) -> Result<AssembledLgbmBlock, LabError> {
    let mut out_x = Vec::new();
    let mut out_y = Vec::new();
    let mut out_w: Option<Vec<f64>> = sample_weights_plane.map(|_| Vec::new());
    let mut out_g: Option<Vec<u32>> = is_ranking.then(Vec::new);

    for t in date_start..=date_end {
        let row_start = t * assets;
        let mut row_cells: Vec<(usize, f32, f64)> = Vec::new();
        for a in 0..assets {
            let cell = row_start + a;
            if cell_missing[cell].is_some() {
                continue;
            }
            let Some(target) = label_vals[cell].filter(|v| v.is_finite()) else {
                continue;
            };
            let target_f32 = target as f32;
            if !target_f32.is_finite() {
                return Err(invalid(format!(
                    "LightGBM {ctx_label} label is outside finite f32 range"
                )));
            }
            let w_val = if let Some(wp) = sample_weights_plane {
                let raw_w = wp[cell];
                if !raw_w.is_finite() || raw_w < 0.0 {
                    return Err(invalid(format!(
                        "LightGBM {ctx_label} sample_weight at date_idx={t} asset={a} must be finite >= 0 (got {raw_w})"
                    )));
                }
                raw_w
            } else {
                1.0
            };
            row_cells.push((cell, target_f32, w_val));
        }
        if row_cells.is_empty() {
            continue;
        }
        let group_count = u32::try_from(row_cells.len())
            .map_err(|_| invalid(format!("LightGBM {ctx_label} group size exceeds u32")))?;
        // For ranking objectives, ArborSum requires query-uniform weights per date group.
        let group_mean_w = if is_ranking && sample_weights_plane.is_some() {
            row_cells.iter().map(|&(_, _, w)| w).sum::<f64>() / (row_cells.len() as f64)
        } else {
            1.0
        };
        for &(cell, target_f32, w_val) in &row_cells {
            let off = cell * features;
            out_x.extend_from_slice(&x_all[off..off + features]);
            out_y.push(target_f32);
            if let Some(ref mut wv) = out_w {
                wv.push(if is_ranking { group_mean_w } else { w_val });
            }
        }
        if let Some(ref mut gv) = out_g {
            gv.push(group_count);
        }
    }

    if out_y.is_empty() {
        return Err(invalid(format!(
            "LightGBM {ctx_label} window has no measured rows"
        )));
    }
    Ok(AssembledLgbmBlock {
        features: out_x,
        labels: out_y,
        weights: out_w,
        groups: out_g,
    })
}

struct PurgedDateSplit {
    fit_start: usize,
    fit_end: usize,
    eval_span: Option<(usize, usize)>,
}

fn split_purged_train_eval_dates(
    tr_s: usize,
    tr_e: usize,
    eval_frac: Option<f64>,
    effective_purge: usize,
) -> Result<PurgedDateSplit, LabError> {
    let Some(ef) = eval_frac else {
        return Ok(PurgedDateSplit {
            fit_start: tr_s,
            fit_end: tr_e,
            eval_span: None,
        });
    };
    if !ef.is_finite() || ef <= 0.0 || ef >= 1.0 {
        return Err(invalid(format!(
            "LightGBM eval_frac must be finite in (0.0, 1.0) (got {ef})"
        )));
    }
    let total_days = tr_e.saturating_sub(tr_s) + 1;
    let eval_days = ((total_days as f64) * ef).round() as usize;
    let eval_days = eval_days.max(1);
    let eval_s = tr_e
        .checked_add(1)
        .and_then(|end_excl| end_excl.checked_sub(eval_days))
        .ok_or_else(|| invalid("LightGBM eval_frac split index underflow"))?;
    let purge_span = effective_purge.saturating_add(1);
    let Some(fit_e) = eval_s.checked_sub(purge_span) else {
        return Err(invalid(format!(
            "LightGBM eval_frac={ef} with purge_gap={effective_purge} leaves no training dates"
        )));
    };
    if fit_e < tr_s {
        return Err(invalid(format!(
            "LightGBM eval_frac={ef} with purge_gap={effective_purge} leaves no training dates in [{tr_s}..={tr_e}]"
        )));
    }
    Ok(PurgedDateSplit {
        fit_start: tr_s,
        fit_end: fit_e,
        eval_span: Some((eval_s, tr_e)),
    })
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

/// Run walk-forward LightGBM with default options.
#[allow(
    clippy::too_many_arguments,
    reason = "public walk-forward LightGBM entry point mirrors research options"
)]
pub fn research_lgbm(
    lab: &mut AlfarsLab,
    factors: &[&FactorValueRecord],
    fit_window: DateRange,
    inference_window: DateRange,
    cadence_days: usize,
    n_estimators: usize,
    max_task_allocation_bytes: usize,
) -> Result<StratLgbmResearch, LabError> {
    research_lgbm_with_options(
        lab,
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

fn resolve_lgbm_window_workers(
    total_workers: usize,
    schedule_len: usize,
    explicit_lgbm_threads: bool,
    lgbm_num_threads: &mut usize,
) -> usize {
    if explicit_lgbm_threads {
        let per_worker = (*lgbm_num_threads).max(1);
        (total_workers / per_worker).min(schedule_len.max(1)).max(1)
    } else {
        let ww = total_workers.min(schedule_len.max(1)).max(1);
        if ww == 1 && total_workers > 1 {
            *lgbm_num_threads = total_workers;
        } else {
            *lgbm_num_threads = 1;
        }
        ww
    }
}

/// Configurable, parallel walk-forward LightGBM research engine (`AF-015`..`AF-133`).
#[allow(
    clippy::too_many_arguments,
    reason = "walk-forward LightGBM entry point mirrors declarative pipeline parameters"
)]
pub fn research_lgbm_with_options(
    lab: &mut AlfarsLab,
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
    if options.train_stride == 0 {
        return Err(invalid("LightGBM train_stride must be >= 1"));
    }
    if let Some(ef) = options.eval_frac
        && (!ef.is_finite() || ef <= 0.0 || ef >= 1.0)
    {
        return Err(invalid(format!(
            "LightGBM eval_frac must be finite in (0.0, 1.0) (got {ef})"
        )));
    }
    let mut lgbm_params = ResearchLgbmParams::defaults(n_estimators);
    lgbm_params.include_model_text = options.include_model_text;
    lgbm_params
        .apply_overrides(&options.lgbm_params)
        .map_err(LabError::from)?;
    if let Some(es) = options.early_stopping_rounds {
        lgbm_params.early_stopping_rounds = Some(es);
    }
    if options.train_stride > 1 {
        lgbm_params.train_stride = options.train_stride;
    }
    if let Some(ndcg_k) = options.ndcg_truncation {
        lgbm_params.ndcg_truncation = Some(ndcg_k);
    }
    let explicit_lgbm_threads = options.lgbm_params.contains_key("num_threads");

    let first = *factors
        .first()
        .ok_or_else(|| invalid("LightGBM research requires at least one factor"))?;
    let resolved_feature_names =
        resolve_lgbm_feature_names(factors, options.feature_names.as_deref());
    lgbm_params.monotone_constraints = resolve_lgbm_monotone_constraints(
        &resolved_feature_names,
        lgbm_params.monotone_constraints.as_deref(),
        options.monotone_constraints.as_ref(),
    )
    .map_err(LabError::from)?;
    lgbm_params.validate().map_err(LabError::from)?;
    let resolved_mask = resolve_strat_mask(
        lab,
        first,
        options.mask_expr.as_deref(),
        mask_factor,
        max_task_allocation_bytes as u64,
        options.max_threads.or_else(|| lab.budget_max_threads()),
    )?;

    let baseline = preview_strat_ext_allow_single(
        lab,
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
    let cutoff_date = lab.epoch_snapshot().map(|(ts, _)| {
        let days = ts.micros().saturating_sub(1) / 86_400_000_000;
        Date::from_days(days as u32)
    });
    let WalkForwardBounds {
        fit_start,
        inf_start: inference_start,
        inf_end: inference_end,
        ..
    } = resolve_walkforward_windows(&dates, fit_window, inference_window)
        .map_err(LabError::from)?;
    if let Some(cut) = cutoff_date
        && dates[inference_end] > TradingDate::from(cut)
    {
        return Err(LabError::Lookahead {
            detail: format!(
                "resolved inference_window end {:?} exceeds Lab research cutoff {:?}",
                dates[inference_end], cut
            ),
        });
    }

    let window_count = (inference_end - inference_start + 1).div_ceil(cadence_days);
    let model_bytes = if options.include_model_text {
        window_count
            .checked_mul(4 * 1024 * 1024)
            .ok_or_else(|| resource("model size overflow"))?
    } else {
        window_count.saturating_mul(64 * 1024)
    };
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

    let evaluated_label = evaluate_research_label(
        lab,
        factors,
        options.label.as_deref(),
        resolved_mask.as_deref(),
        options.purge_gap,
        data_budget as u64,
    )?;
    let effective_purge = evaluated_label.effective_purge_sessions;
    let eff_cadence = options
        .refit_cadence
        .unwrap_or(RefitCadence::TradingDays(cadence_days));
    let schedule = build_walkforward_schedule_with_cadence(
        &dates,
        fit_start,
        inference_start,
        inference_end,
        eff_cadence,
        options.fit_mode,
        options.rolling_window_days,
        effective_purge,
    )
    .map_err(LabError::from)?;

    let sample_weight_plane: Option<Vec<f64>> = match options.sample_weight_expr.as_deref() {
        Some(expr) if !expr.trim().is_empty() => Some(eval_lagged_expr_aligned(
            lab,
            &dates,
            first.instruments(),
            expr,
            data_budget as u64,
            options.max_threads.or_else(|| lab.budget_max_threads()),
        )?),
        _ => None,
    };

    let panel_views = factor_panel_views(factors);
    let (x_all, cell_missing) = prepare_feature_matrix(
        &panel_views,
        resolved_mask.as_deref(),
        options.feature_transform,
        None,
    )
    .map_err(LabError::Strat)?;
    let label_vals = &evaluated_label.evidence.panel.values;
    let is_ranking = is_ranking_objective(&lgbm_params.objective);
    let eval_frac = options.eval_frac;
    let train_stride = lgbm_params.train_stride;

    let requested_threads = options.max_threads.or_else(|| lab.budget_max_threads());
    let workers = Workers::resolve(requested_threads, true)?;
    let window_workers = resolve_lgbm_window_workers(
        workers.count(),
        schedule.len(),
        explicit_lgbm_threads,
        &mut lgbm_params.num_threads,
    );

    let fit_slice_for_w0 =
        &x_all[fit_start * assets * features..inference_start * assets * features];

    let run_window = |w_idx: usize,
                      WalkForwardWindow {
                          train_start: tr_s,
                          train_end: tr_e,
                          inf_start: inf_s,
                          inf_end: inf_e,
                      }: WalkForwardWindow|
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
        let PurgedDateSplit {
            fit_start: fit_s,
            fit_end: fit_e,
            eval_span,
        } = split_purged_train_eval_dates(tr_s, tr_e, eval_frac, effective_purge)?;
        let train_blk = assemble_lgbm_date_range(
            &x_all,
            &cell_missing,
            label_vals,
            sample_weight_plane.as_deref(),
            fit_s,
            fit_e,
            assets,
            features,
            is_ranking,
            "training",
        )?;
        let eval_blk = match eval_span {
            Some((ev_s, ev_e)) => Some(assemble_lgbm_date_range(
                &x_all,
                &cell_missing,
                label_vals,
                sample_weight_plane.as_deref(),
                ev_s,
                ev_e,
                assets,
                features,
                is_ranking,
                "eval_set",
            )?),
            None => None,
        };
        let inf_slice = &x_all[inf_s * assets * features..(inf_e + 1) * assets * features];
        let fit_slice = if w_idx == 0 {
            Some(fit_slice_for_w0)
        } else {
            None
        };
        let fit_input = ResearchLgbmFitInput {
            training_features: &train_blk.features,
            labels: &train_blk.labels,
            inference_features: inf_slice,
            fitted_features: fit_slice,
            feature_count: features,
            sample_weights: train_blk.weights.as_deref(),
            groups: train_blk.groups.as_deref(),
            eval_features: eval_blk.as_ref().map(|b| b.features.as_slice()),
            eval_labels: eval_blk.as_ref().map(|b| b.labels.as_slice()),
            eval_sample_weights: eval_blk.as_ref().and_then(|b| b.weights.as_deref()),
            eval_groups: eval_blk.as_ref().and_then(|b| b.groups.as_deref()),
            train_stride,
        };
        let fitted = fit_predict_research_ext(&lgbm_params, &fit_input).map_err(LabError::from)?;
        Ok((tr_s, tr_e, inf_s, inf_e, train_blk.labels.len(), fitted))
    };

    let window_outputs: Vec<_> = if window_workers > 1 {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(window_workers)
            .build()
            .map_err(resource)?;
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
#[allow(
    clippy::too_many_arguments,
    reason = "live-row LightGBM refit mirrors research_lgbm_with_options plus live feature slices"
)]
pub fn research_lgbm_live_row(
    lab: &mut AlfarsLab,
    factors: &[&FactorValueRecord],
    mask_factor: Option<&FactorValueRecord>,
    raw_as_of_features: &[Vec<f64>],
    live_mask_row: Option<&[bool]>,
    as_of_idx: usize,
    fit_window: Option<DateRange>,
    cadence_days: usize,
    n_estimators: usize,
    refit_mode: LiveRefitMode,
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
        .map_err(LabError::from)?;
    if let Some(es) = options.early_stopping_rounds {
        lgbm_params.early_stopping_rounds = Some(es);
    }
    if options.train_stride > 1 {
        lgbm_params.train_stride = options.train_stride;
    }
    if let Some(ndcg_k) = options.ndcg_truncation {
        lgbm_params.ndcg_truncation = Some(ndcg_k);
    }
    let resolved_feature_names =
        resolve_lgbm_feature_names(factors, options.feature_names.as_deref());
    lgbm_params.monotone_constraints = resolve_lgbm_monotone_constraints(
        &resolved_feature_names,
        lgbm_params.monotone_constraints.as_deref(),
        options.monotone_constraints.as_ref(),
    )
    .map_err(LabError::from)?;
    lgbm_params.validate().map_err(LabError::from)?;
    if !options.lgbm_params.contains_key("num_threads") {
        let requested_threads = options.max_threads.or_else(|| lab.budget_max_threads());
        let workers = Workers::resolve(requested_threads, true)?;
        lgbm_params.num_threads = workers.count().max(1);
    }

    let first = *factors
        .first()
        .ok_or_else(|| invalid("LightGBM live inference requires at least one factor"))?;
    let resolved_mask = resolve_strat_mask(
        lab,
        first,
        options.mask_expr.as_deref(),
        mask_factor,
        max_task_allocation_bytes as u64,
        options.max_threads.or_else(|| lab.budget_max_threads()),
    )?;

    let dates = first.dates().to_vec();
    let assets = first.instruments().len();
    let data_budget = (max_task_allocation_bytes as u64).max(64 * 1024 * 1024);
    let evaluated_label = evaluate_research_label(
        lab,
        factors,
        options.label.as_deref(),
        resolved_mask.as_deref(),
        options.purge_gap,
        data_budget,
    )?;
    let effective_purge = evaluated_label.effective_purge_sessions;
    let (tr_s, tr_e) = resolve_live_refit_train_window(
        &dates,
        as_of_idx,
        fit_window,
        cadence_days,
        options.fit_mode,
        options.rolling_window_days,
        effective_purge,
        refit_mode,
    )
    .map_err(LabError::from)?;

    let sample_weight_plane: Option<Vec<f64>> = match options.sample_weight_expr.as_deref() {
        Some(expr) if !expr.trim().is_empty() => Some(eval_lagged_expr_aligned(
            lab,
            &dates,
            first.instruments(),
            expr,
            data_budget,
            options.max_threads.or_else(|| lab.budget_max_threads()),
        )?),
        _ => None,
    };

    let panel_views = factor_panel_views(factors);
    let (x_all, cell_missing) = prepare_feature_matrix(
        &panel_views,
        resolved_mask.as_deref(),
        options.feature_transform,
        None,
    )
    .map_err(LabError::Strat)?;
    let label_vals = &evaluated_label.evidence.panel.values;
    let is_ranking = is_ranking_objective(&lgbm_params.objective);
    let PurgedDateSplit {
        fit_start: fit_s,
        fit_end: fit_e,
        eval_span,
    } = split_purged_train_eval_dates(tr_s, tr_e, options.eval_frac, effective_purge)?;
    let train_blk = assemble_lgbm_date_range(
        &x_all,
        &cell_missing,
        label_vals,
        sample_weight_plane.as_deref(),
        fit_s,
        fit_e,
        assets,
        features,
        is_ranking,
        "live training",
    )?;
    let eval_blk = match eval_span {
        Some((ev_s, ev_e)) => Some(assemble_lgbm_date_range(
            &x_all,
            &cell_missing,
            label_vals,
            sample_weight_plane.as_deref(),
            ev_s,
            ev_e,
            assets,
            features,
            is_ranking,
            "live eval_set",
        )?),
        None => None,
    };

    let transformed: Vec<Vec<f64>> = raw_as_of_features
        .iter()
        .map(|f| {
            transform_and_impute_cs_row(
                f,
                live_mask_row,
                options.feature_transform,
                ImputePolicy::Drop,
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

    let fit_input = ResearchLgbmFitInput {
        training_features: &train_blk.features,
        labels: &train_blk.labels,
        inference_features: &x_live,
        fitted_features: None,
        feature_count: features,
        sample_weights: train_blk.weights.as_deref(),
        groups: train_blk.groups.as_deref(),
        eval_features: eval_blk.as_ref().map(|b| b.features.as_slice()),
        eval_labels: eval_blk.as_ref().map(|b| b.labels.as_slice()),
        eval_sample_weights: eval_blk.as_ref().and_then(|b| b.weights.as_deref()),
        eval_groups: eval_blk.as_ref().and_then(|b| b.groups.as_deref()),
        train_stride: lgbm_params.train_stride,
    };
    let fitted = fit_predict_research_ext(&lgbm_params, &fit_input).map_err(LabError::from)?;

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_lgbm_threads_caps_window_workers_to_avoid_oversubscription() {
        let mut threads = 4usize;
        assert_eq!(resolve_lgbm_window_workers(8, 10, true, &mut threads), 2);
        assert_eq!(threads, 4);

        let mut many_threads = 16usize;
        assert_eq!(
            resolve_lgbm_window_workers(8, 10, true, &mut many_threads),
            1
        );
        assert_eq!(many_threads, 16);

        // Implicit threads: multi-window gets 1 thread per booster, single-window gets all workers.
        let mut auto_multi = 4usize;
        assert_eq!(resolve_lgbm_window_workers(8, 5, false, &mut auto_multi), 5);
        assert_eq!(auto_multi, 1);

        let mut auto_single = 1usize;
        assert_eq!(
            resolve_lgbm_window_workers(8, 1, false, &mut auto_single),
            1
        );
        assert_eq!(auto_single, 8);
    }
}
