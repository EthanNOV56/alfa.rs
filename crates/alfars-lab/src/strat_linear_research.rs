//! Native walk-forward regularized linear synthesis (`research_linear`: OLS,
//! Ridge, RidgeCV, Lasso, LassoCV, ElasticNet, ElasticNetCV) with purged
//! date-grouped TimeSeriesSplit CV and Rayon parallelism (AF-017 / AF-019).

use std::collections::BTreeMap;

use rayon::prelude::*;

use alfars_contracts::market::missing::MissingReason;
use alfars_core::time::{DateRange, TradingDate};
use alfars_diag::legacy::factor_evidence::FactorLabelEvidence;
use alfars_strat::{
    FeatureTransformKind, FitMode, GramStats, ImputePolicy, LinearModelKind, LinearWfConfig,
    LiveRefitMode, PrefixGrams, PreviewMethod, StratError, WalkForwardBounds, WalkForwardWindow,
    accumulate_per_date_grams, build_walkforward_schedule, fit_linear_window, post_zscore_plane,
    prepare_feature_matrix, resolve_live_refit_train_window, resolve_walkforward_windows,
    score_linear_live_row,
};

use super::records::FactorValueRecord;
use super::strat_label::{evaluate_strat_label, factor_panel_views, resolve_strat_mask};
use super::strat_lgbm_research::parallel::Workers;
use super::{AlfarsLab, LabError, StratPreview};

fn invalid(detail: impl Into<String>) -> LabError {
    LabError::Strat(StratError::InvalidRequest {
        detail: detail.into(),
    })
}

fn resource(detail: impl std::fmt::Display) -> LabError {
    LabError::ResourceLimit {
        detail: format!("Linear research: {detail}"),
    }
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct StratLinearWindow {
    pub training_start: u64,
    pub training_end: u64,
    pub inference_start: u64,
    pub inference_end: u64,
    pub training_samples: usize,
    pub alpha: f64,
    pub intercept: f64,
    pub coefficients: BTreeMap<String, f64>,
    pub n_nonzero: usize,
}

#[derive(Debug)]
pub struct StratLinearResearch {
    baseline: StratPreview,
    fitted_dates: Vec<TradingDate>,
    fitted_values: Vec<f64>,
    fitted_missing: Vec<Option<MissingReason>>,
    fitted_summary: serde_json::Value,
    values: Vec<f64>,
    missing: Vec<Option<MissingReason>>,
    label: FactorLabelEvidence,
    parameters: serde_json::Value,
    windows: Vec<StratLinearWindow>,
    estimated_allocation_bytes: usize,
}

impl StratLinearResearch {
    pub fn baseline(&self) -> &StratPreview {
        &self.baseline
    }
    pub fn fitted_dates(&self) -> &[TradingDate] {
        &self.fitted_dates
    }
    pub fn fitted_values(&self) -> &[f64] {
        &self.fitted_values
    }
    pub fn fitted_missing(&self) -> &[Option<MissingReason>] {
        &self.fitted_missing
    }
    pub fn fitted_summary(&self) -> &serde_json::Value {
        &self.fitted_summary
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
    pub fn windows(&self) -> &[StratLinearWindow] {
        &self.windows
    }
    pub fn estimated_allocation_bytes(&self) -> usize {
        self.estimated_allocation_bytes
    }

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
        if include_fitted && !self.fitted_dates.is_empty() {
            let date_map: BTreeMap<TradingDate, usize> = dates
                .iter()
                .copied()
                .enumerate()
                .map(|(i, d)| (d, i))
                .collect();
            for (fr, &fd) in self.fitted_dates.iter().enumerate() {
                if let Some(&tr) = date_map.get(&fd) {
                    let src_off = fr * n_assets;
                    let dst_off = tr * n_assets;
                    for a in 0..n_assets {
                        if miss[dst_off + a].is_some() && self.fitted_missing[src_off + a].is_none()
                        {
                            vals[dst_off + a] = self.fitted_values[src_off + a];
                            miss[dst_off + a] = None;
                        }
                    }
                }
            }
        }
        let label = name.unwrap_or("strat_linear_oos").to_string();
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
        .map_err(|e| invalid(format!("StratLinearResearch.to_factor failed: {e}")))
    }
}

#[derive(Debug, Clone)]
pub struct ResearchLinearOptions {
    pub model: LinearModelKind,
    pub label: Option<String>,
    pub mask_expr: Option<String>,
    pub fit_mode: FitMode,
    pub rolling_window_days: Option<usize>,
    pub purge_gap: Option<usize>,
    pub alpha: Option<f64>,
    pub alphas: Option<Vec<f64>>,
    pub l1_ratio: f64,
    pub cv_folds: usize,
    pub positive: bool,
    pub fit_intercept: bool,
    pub l1_normalize: bool,
    pub feature_transform: FeatureTransformKind,
    pub impute: ImputePolicy,
    pub post_zscore: bool,
    pub max_threads: Option<usize>,
    pub feature_names: Option<Vec<String>>,
    pub fixed_weights: Option<Vec<f64>>,
    pub min_feature_weight: Option<f64>,
    pub max_feature_weight: Option<f64>,
}

impl Default for ResearchLinearOptions {
    fn default() -> Self {
        Self {
            model: LinearModelKind::LassoCv,
            label: Some("cs_rank_gauss(fwd_ret(vwap, 5))".into()),
            mask_expr: None,
            fit_mode: FitMode::Expanding,
            rolling_window_days: None,
            purge_gap: None,
            alpha: None,
            alphas: None,
            l1_ratio: 0.5,
            cv_folds: 5,
            positive: false,
            fit_intercept: false,
            l1_normalize: false,
            feature_transform: FeatureTransformKind::CsRank,
            impute: ImputePolicy::Zero,
            post_zscore: false,
            max_threads: None,
            feature_names: None,
            fixed_weights: None,
            min_feature_weight: None,
            max_feature_weight: None,
        }
    }
}

impl AlfarsLab {
    #[allow(clippy::too_many_arguments)]
    pub fn research_linear(
        &mut self,
        factors: &[&FactorValueRecord],
        mask_factor: Option<&FactorValueRecord>,
        fit_window: DateRange,
        inference_window: DateRange,
        cadence_days: usize,
        options: ResearchLinearOptions,
        max_task_allocation_bytes: usize,
    ) -> Result<StratLinearResearch, LabError> {
        let wf_cfg = LinearWfConfig {
            model: options.model,
            alpha: options.alpha,
            alphas: options.alphas.clone(),
            l1_ratio: options.l1_ratio,
            cv_folds: options.cv_folds,
            positive: options.positive,
            fit_intercept: options.fit_intercept,
            l1_normalize: options.l1_normalize,
            fixed_weights: options.fixed_weights.clone(),
            min_feature_weight: options.min_feature_weight,
            max_feature_weight: options.max_feature_weight,
            tol: 1e-7,
            max_iter: 2000,
        };
        let p = factors.len();
        wf_cfg.validate_for_features(p).map_err(LabError::Strat)?;

        let first = *factors
            .first()
            .ok_or_else(|| invalid("research_linear requires at least one factor"))?;
        let resolved_mask = resolve_strat_mask(
            self,
            first,
            options.mask_expr.as_deref(),
            mask_factor,
            max_task_allocation_bytes as u64,
            options.max_threads.or_else(|| self.budget_max_threads()),
        )?;

        let baseline = self.preview_strat_ext_allow_single(
            factors,
            PreviewMethod::RankAverage,
            None,
            resolved_mask.as_deref(),
            alfars_strat::MissingPolicy::Renormalize,
            max_task_allocation_bytes,
        )?;
        let dates = first.dates().to_vec();
        let assets = first.instruments().len();
        let n_dates = dates.len();
        let cells = n_dates
            .checked_mul(assets)
            .ok_or_else(|| resource("shape overflow"))?;
        let cutoff_date = self.cutoff.map(|ts| {
            let days = ts.micros().saturating_sub(1) / 86_400_000_000;
            alfars_core::time::Date::from_days(days as u32)
        });
        let WalkForwardBounds {
            fit_start,
            inf_start,
            inf_end,
            ..
        } = resolve_walkforward_windows(&dates, fit_window, inference_window)
            .map_err(LabError::Strat)?;
        if let Some(cut) = cutoff_date
            && dates[inf_end] > TradingDate::from(cut)
        {
            return Err(LabError::Lookahead {
                detail: format!(
                    "resolved inference_window end {:?} exceeds Lab research cutoff {:?}",
                    dates[inf_end], cut
                ),
            });
        }

        let is_label_free = options.model.is_label_free() || options.fixed_weights.is_some();
        let data_budget = (max_task_allocation_bytes as u64).max(64 * 1024 * 1024);
        let (evaluated_label, has_label_values) = if is_label_free && options.label.is_none() {
            (
                crate::strat_label::build_label_free_evidence(
                    first,
                    options.purge_gap.unwrap_or(0),
                ),
                false,
            )
        } else {
            let ev = evaluate_strat_label(
                self,
                factors,
                options.label.as_deref(),
                resolved_mask.as_deref(),
                options.purge_gap,
                data_budget,
            )?;
            (ev, true)
        };
        let effective_purge = evaluated_label.effective_purge_sessions;
        let schedule = build_walkforward_schedule(
            fit_start,
            inf_start,
            inf_end,
            cadence_days,
            options.fit_mode,
            options.rolling_window_days,
            effective_purge,
        )
        .map_err(LabError::Strat)?;

        let feature_names: Vec<String> = match options.feature_names {
            Some(ref names) if names.len() == p => names.clone(),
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
        };

        let panel_views = factor_panel_views(factors);
        let (x_all, cell_missing) = prepare_feature_matrix(
            &panel_views,
            resolved_mask.as_deref(),
            options.feature_transform,
            Some(options.impute),
        )
        .map_err(LabError::Strat)?;

        let workers = Workers::resolve(
            options.max_threads.or_else(|| self.budget_max_threads()),
            true,
        )?;
        let pool = if workers.count() > 1 {
            Some(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(workers.count())
                    .build()
                    .map_err(resource)?,
            )
        } else {
            None
        };

        // Step 1: Compute per-date GramStats in parallel (O(T * N * p^2) once!),
        // or build zero PrefixGrams immediately for label-free models (AF-047).
        let per_date_grams: Vec<GramStats> = if has_label_values {
            let label_plane: Vec<f64> = evaluated_label
                .evidence
                .panel
                .values
                .iter()
                .map(|v| v.filter(|x| x.is_finite()).unwrap_or(f64::NAN))
                .collect();
            match &pool {
                Some(tp) => tp.install(|| {
                    accumulate_per_date_grams(
                        &x_all,
                        &cell_missing,
                        &label_plane,
                        n_dates,
                        assets,
                        p,
                    )
                }),
                None => accumulate_per_date_grams(
                    &x_all,
                    &cell_missing,
                    &label_plane,
                    n_dates,
                    assets,
                    p,
                ),
            }
            .map_err(LabError::Strat)?
        } else {
            (0..n_dates).map(|_| GramStats::zeros(p)).collect()
        };
        let prefix = PrefixGrams::build(per_date_grams, p);

        // Step 2: Fit every walk-forward window in parallel (O(p^2) per CV fold/alpha!)
        let fit_one = |&WalkForwardWindow {
                           train_start: tr_s,
                           train_end: tr_e,
                           inf_start: inf_s,
                           inf_end: inf_e,
                       }: &WalkForwardWindow| {
            let fit = fit_linear_window(&prefix, tr_s, tr_e, effective_purge, &wf_cfg)
                .map_err(LabError::Strat)?;
            Ok::<_, LabError>((tr_s, tr_e, inf_s, inf_e, fit))
        };
        let window_fits: Vec<_> = match &pool {
            Some(tp) => tp.install(|| {
                schedule
                    .par_iter()
                    .map(fit_one)
                    .collect::<Result<Vec<_>, _>>()
            })?,
            None => schedule
                .iter()
                .map(fit_one)
                .collect::<Result<Vec<_>, _>>()?,
        };

        // Step 3: Assemble OOS predictions & window 0 fitted scores
        let mut values = vec![f64::NAN; cells];
        let mut missing: Vec<Option<MissingReason>> = vec![Some(MissingReason::Missing); cells];
        // Preserve NotInUniverse / NotTradable across full panel
        for c in 0..cells {
            if matches!(
                cell_missing[c],
                Some(MissingReason::NotInUniverse) | Some(MissingReason::NotTradable)
            ) {
                missing[c] = cell_missing[c].clone();
            }
        }
        let mut windows = Vec::with_capacity(window_fits.len());

        let fit_date_slice = dates[fit_start..inf_start].to_vec();
        let fit_cells = fit_date_slice.len() * assets;
        let mut fitted_values = vec![f64::NAN; fit_cells];
        let mut fitted_missing: Vec<Option<MissingReason>> =
            vec![Some(MissingReason::Missing); fit_cells];

        for (w_idx, (tr_s, tr_e, inf_s, inf_e, fit)) in window_fits.into_iter().enumerate() {
            let predict_cell = |cell: usize| -> f64 {
                let row = &x_all[cell * p..(cell + 1) * p];
                let mut acc = fit.intercept;
                for f in 0..p {
                    acc += row[f] * fit.coefficients[f];
                }
                acc
            };
            if w_idx == 0 {
                for d in fit_start..inf_start {
                    for a in 0..assets {
                        let cell = d * assets + a;
                        let local = (d - fit_start) * assets + a;
                        fitted_missing[local] = cell_missing[cell].clone();
                        if fitted_missing[local].is_none() {
                            let pred = predict_cell(cell);
                            if pred.is_finite() {
                                fitted_values[local] = pred;
                            } else {
                                fitted_missing[local] = Some(MissingReason::Missing);
                            }
                        }
                    }
                }
            }
            for d in inf_s..=inf_e {
                for a in 0..assets {
                    let cell = d * assets + a;
                    missing[cell] = cell_missing[cell].clone();
                    if missing[cell].is_none() {
                        let pred = predict_cell(cell);
                        if pred.is_finite() {
                            values[cell] = pred;
                        } else {
                            missing[cell] = Some(MissingReason::Missing);
                        }
                    }
                }
            }
            let coefficients: BTreeMap<String, f64> = feature_names
                .iter()
                .cloned()
                .zip(fit.coefficients)
                .collect();
            windows.push(StratLinearWindow {
                training_start: dates[tr_s].days(),
                training_end: dates[tr_e].days(),
                inference_start: dates[inf_s].days(),
                inference_end: dates[inf_e].days(),
                training_samples: fit.training_samples,
                alpha: fit.alpha,
                intercept: fit.intercept,
                coefficients,
                n_nonzero: fit.n_nonzero,
            });
        }

        if options.post_zscore {
            post_zscore_plane(&mut values, n_dates, assets);
        }

        let fitted_summary = serde_json::json!({
            "kind": "fitted_in_sample",
            "method": options.model.as_str(),
            "origin": "borrowed_factor_research",
            "fit_window": {
                "start": fit_date_slice[0].days(),
                "end": fit_date_slice[fit_date_slice.len() - 1].days(),
            },
            "initial_window_index": 0,
            "lag_sessions": 1,
        });
        let parameters = serde_json::json!({
            "model": options.model.as_str(),
            "label": evaluated_label.label_expr,
            "required_purge_sessions": evaluated_label.required_purge_sessions,
            "effective_purge_sessions": evaluated_label.effective_purge_sessions,
            "cadence_days": cadence_days,
            "fit_mode": options.fit_mode.as_str(),
            "rolling_window_days": options.rolling_window_days,
            "alpha": options.alpha,
            "l1_ratio": options.l1_ratio,
            "cv_folds": options.cv_folds,
            "positive": options.positive,
            "fit_intercept": options.fit_intercept,
            "l1_normalize": options.l1_normalize,
            "feature_transform": options.feature_transform.as_str(),
            "impute": options.impute.as_str(),
            "post_zscore": options.post_zscore,
            "num_workers": workers.count(),
        });

        let estimated_allocation_bytes = cells
            .saturating_mul(p.saturating_mul(8).saturating_add(32))
            .saturating_add(baseline.estimated_allocation_bytes);

        Ok(StratLinearResearch {
            baseline,
            fitted_dates: fit_date_slice,
            fitted_values,
            fitted_missing,
            fitted_summary,
            values,
            missing,
            label: evaluated_label.evidence,
            parameters,
            windows,
            estimated_allocation_bytes,
        })
    }

    /// Fit a single walk-forward linear window anchored to `(fit_window, cadence_days, refit_mode)`
    /// and score an unlagged `as_of` live feature cross-section (`AF-094`, `AF-095`).
    ///
    /// Guarantees `< 1e-12` signal parity with [`AlfarsLab::research_linear_with_options`] while
    /// working cleanly even at the live edge (`as_of == lab.cutoff`).
    #[allow(clippy::too_many_arguments)]
    pub fn research_linear_live_row(
        &mut self,
        factors: &[&FactorValueRecord],
        mask_factor: Option<&FactorValueRecord>,
        raw_as_of_features: &[Vec<f64>],
        live_mask_row: Option<&[bool]>,
        as_of_idx: usize,
        fit_window: Option<DateRange>,
        cadence_days: usize,
        refit_mode: LiveRefitMode,
        options: ResearchLinearOptions,
        max_task_allocation_bytes: usize,
    ) -> Result<Vec<f64>, LabError> {
        let p = factors.len();
        if p == 0 {
            return Err(invalid(
                "research_linear_live_row requires at least one factor",
            ));
        }
        if raw_as_of_features.len() != p {
            return Err(invalid(format!(
                "research_linear_live_row raw feature count {} != factor count {p}",
                raw_as_of_features.len()
            )));
        }

        // Fast path for 0-DOF label-free equal_weight / fixed_weights models.
        let is_label_free = options.model.is_label_free() || options.fixed_weights.is_some();
        if is_label_free {
            let coefs: Vec<f64> = if let Some(ref fw) = options.fixed_weights {
                if fw.len() != p {
                    return Err(invalid(format!(
                        "fixed_weights length {} != feature count {p}",
                        fw.len()
                    )));
                }
                if options.l1_normalize {
                    let s: f64 = fw.iter().map(|v| v.abs()).sum();
                    if s > 1e-12 {
                        fw.iter().map(|v| v / s).collect()
                    } else {
                        vec![0.0; p]
                    }
                } else {
                    fw.clone()
                }
            } else {
                vec![1.0 / (p as f64); p]
            };
            let raw_slices: Vec<&[f64]> = raw_as_of_features.iter().map(Vec::as_slice).collect();
            return score_linear_live_row(
                &raw_slices,
                live_mask_row,
                &coefs,
                0.0,
                options.feature_transform,
                options.impute,
                options.post_zscore,
            )
            .map_err(LabError::Strat);
        }

        let wf_cfg = LinearWfConfig {
            model: options.model,
            alpha: options.alpha,
            alphas: options.alphas.clone(),
            l1_ratio: options.l1_ratio,
            cv_folds: options.cv_folds,
            positive: options.positive,
            fit_intercept: options.fit_intercept,
            l1_normalize: options.l1_normalize,
            fixed_weights: options.fixed_weights.clone(),
            min_feature_weight: options.min_feature_weight,
            max_feature_weight: options.max_feature_weight,
            tol: 1e-7,
            max_iter: 2000,
        };
        wf_cfg.validate_for_features(p).map_err(LabError::Strat)?;

        let first = *factors
            .first()
            .ok_or_else(|| invalid("research_linear_live_row requires at least one factor"))?;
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
        .map_err(LabError::Strat)?;

        let panel_views = factor_panel_views(factors);
        let (x_all, cell_missing) = prepare_feature_matrix(
            &panel_views,
            resolved_mask.as_deref(),
            options.feature_transform,
            Some(options.impute),
        )
        .map_err(LabError::Strat)?;

        let win_dates = tr_e - tr_s + 1;
        let cell_start = tr_s * assets;
        let cell_end = (tr_e + 1) * assets;
        let label_plane: Vec<f64> = evaluated_label.evidence.panel.values[cell_start..cell_end]
            .iter()
            .map(|v| v.filter(|x| x.is_finite()).unwrap_or(f64::NAN))
            .collect();
        let per_date_grams = accumulate_per_date_grams(
            &x_all[cell_start * p..cell_end * p],
            &cell_missing[cell_start..cell_end],
            &label_plane,
            win_dates,
            assets,
            p,
        )
        .map_err(LabError::Strat)?;
        let prefix = PrefixGrams::build(per_date_grams, p);
        let fit = fit_linear_window(&prefix, 0, win_dates - 1, effective_purge, &wf_cfg)
            .map_err(LabError::Strat)?;

        let raw_slices: Vec<&[f64]> = raw_as_of_features.iter().map(Vec::as_slice).collect();
        score_linear_live_row(
            &raw_slices,
            live_mask_row,
            &fit.coefficients,
            fit.intercept,
            options.feature_transform,
            options.impute,
            options.post_zscore,
        )
        .map_err(LabError::Strat)
    }
}
