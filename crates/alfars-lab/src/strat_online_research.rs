//! Strictly causal PIT Online Expert Stacking research engine (`AF-132`).
//!
//! Combines `K` lagged (`lag_sessions == 1`) cross-sectional factor or model score
//! panels online using Fixed-Share (Herbster & Warmuth 1998) or Discounted-MWU
//! via `alfars_strat::run_online_expert`, while enforcing Lab `cutoff`, AST-derived
//! `purge_gap >= label_horizon + 1`, PIT dynamic masking, and causal per-expert
//! cross-sectional transforms.

use std::collections::BTreeMap;

use alfars_contracts::market::missing::MissingReason;
use alfars_core::ids::InstrumentId;
use alfars_core::time::{Date, DateRange, TradingDate};
use alfars_diag::legacy::factor_evidence::FactorLabelEvidence;
use alfars_strat::{
    FeatureTransformKind, LiveOnlineExpertOutcome, MissingPolicy, OnlineExpertConfig,
    OnlineExpertMethod, OnlineExpertSummary, OnlineLossKind, PreviewMethod, StratError,
    WalkForwardBounds, build_expert_planes, resolve_walkforward_windows, run_online_expert,
    score_online_expert_live_row,
};

use super::records::FactorValueRecord;
use super::strat_label::{evaluate_strat_label, factor_panel_views, resolve_strat_mask};
use super::{AlfarsLab, LabError, StratPreview};

fn invalid(detail: impl Into<String>) -> LabError {
    LabError::Strat(StratError::InvalidRequest {
        detail: detail.into(),
    })
}

fn resource(detail: impl std::fmt::Display) -> LabError {
    LabError::ResourceLimit {
        detail: format!("Online expert research: {detail}"),
    }
}

/// Configurable strictly causal PIT online expert stacking options (`AF-132`).
#[derive(Debug, Clone)]
pub struct OnlineExpertResearchOptions {
    pub method: OnlineExpertMethod,
    pub eta: f64,
    pub alpha_share: f64,
    pub discount: f64,
    pub loss: OnlineLossKind,
    /// Optional explicit purge gap override. Automatically defaults to
    /// `label_required_purge_sessions + 1` (and always `>= 1`); fails closed with
    /// `LabError::Lookahead` if an explicit override is smaller than `label_horizon + 1`.
    pub purge_gap: Option<usize>,
    pub min_obs: usize,
    pub label: Option<String>,
    pub mask_expr: Option<String>,
    pub feature_transform: FeatureTransformKind,
    pub post_zscore: bool,
    pub max_threads: Option<usize>,
    pub feature_names: Option<Vec<String>>,
}

impl Default for OnlineExpertResearchOptions {
    fn default() -> Self {
        let cfg = OnlineExpertConfig::default();
        Self {
            method: cfg.method,
            eta: cfg.eta,
            alpha_share: cfg.alpha_share,
            discount: cfg.discount,
            loss: cfg.loss,
            purge_gap: None,
            min_obs: cfg.min_obs,
            label: None,
            mask_expr: None,
            feature_transform: FeatureTransformKind::None,
            post_zscore: cfg.post_zscore,
            max_threads: None,
            feature_names: None,
        }
    }
}

impl OnlineExpertResearchOptions {
    /// Construct options seeded from an `OnlineExpertConfig`.
    pub fn from_config(config: OnlineExpertConfig) -> Self {
        Self {
            method: config.method,
            eta: config.eta,
            alpha_share: config.alpha_share,
            discount: config.discount,
            loss: config.loss,
            purge_gap: Some(config.purge_gap),
            min_obs: config.min_obs,
            label: None,
            mask_expr: None,
            feature_transform: FeatureTransformKind::None,
            post_zscore: config.post_zscore,
            max_threads: None,
            feature_names: None,
        }
    }

    pub fn to_config(&self, effective_purge_gap: usize) -> OnlineExpertConfig {
        OnlineExpertConfig {
            method: self.method,
            eta: self.eta,
            alpha_share: self.alpha_share,
            discount: self.discount,
            loss: self.loss,
            purge_gap: effective_purge_gap,
            min_obs: self.min_obs,
            post_zscore: self.post_zscore,
        }
    }
}

/// Strictly causal PIT online expert stacking research result (`AF-132`).
#[derive(Debug)]
pub struct OnlineExpertResearchResult {
    baseline: StratPreview,
    dates: Vec<TradingDate>,
    instruments: Vec<InstrumentId>,
    expert_names: Vec<String>,
    values: Vec<f64>,
    missing: Vec<Option<MissingReason>>,
    weights: Vec<f64>,
    n_eff: Vec<f64>,
    n_updates: usize,
    final_weights: BTreeMap<String, f64>,
    mean_n_eff: f64,
    min_n_eff: f64,
    weight_turnover: f64,
    label: FactorLabelEvidence,
    parameters: serde_json::Value,
    estimated_allocation_bytes: usize,
}

impl OnlineExpertResearchResult {
    pub fn baseline(&self) -> &StratPreview {
        &self.baseline
    }
    pub fn dates(&self) -> &[TradingDate] {
        &self.dates
    }
    pub fn instruments(&self) -> &[InstrumentId] {
        &self.instruments
    }
    pub fn expert_names(&self) -> &[String] {
        &self.expert_names
    }
    pub fn values(&self) -> &[f64] {
        &self.values
    }
    pub fn missing(&self) -> &[Option<MissingReason>] {
        &self.missing
    }
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }
    pub fn n_eff(&self) -> &[f64] {
        &self.n_eff
    }
    pub fn n_updates(&self) -> usize {
        self.n_updates
    }
    pub fn final_weights(&self) -> &BTreeMap<String, f64> {
        &self.final_weights
    }
    pub fn mean_n_eff(&self) -> f64 {
        self.mean_n_eff
    }
    pub fn min_n_eff(&self) -> f64 {
        self.min_n_eff
    }
    pub fn weight_turnover(&self) -> f64 {
        self.weight_turnover
    }
    pub fn label(&self) -> &FactorLabelEvidence {
        &self.label
    }
    pub fn parameters(&self) -> &serde_json::Value {
        &self.parameters
    }
    pub fn estimated_allocation_bytes(&self) -> usize {
        self.estimated_allocation_bytes
    }

    /// Convert the causal online expert combined signal into a `lag_sessions == 1`
    /// `FactorValueRecord` carrying exact `NotInUniverse`/`NotTradable` provenance.
    pub fn to_factor_record(&self, name: Option<&str>) -> Result<FactorValueRecord, LabError> {
        let label = name.unwrap_or("strat_online_oos").to_string();
        FactorValueRecord::from_signal_values(
            self.dates.clone(),
            self.instruments.clone(),
            &self.values,
            &self.missing,
            label,
            self.baseline.market.clone(),
            self.baseline.as_of_micros,
            self.baseline.calendar.clone(),
            self.baseline.stable_calendar.clone(),
        )
        .map_err(|e| invalid(format!("OnlineExpertResearchResult.to_factor failed: {e}")))
    }
}

fn resolve_expert_names(
    factors: &[&FactorValueRecord],
    explicit: Option<&[String]>,
) -> Vec<String> {
    let k = factors.len();
    match explicit {
        Some(names) if names.len() == k => names.to_vec(),
        _ => factors
            .iter()
            .enumerate()
            .map(|(i, f)| {
                let expr = f.expression();
                if expr.is_empty() {
                    format!("expert_{i}")
                } else {
                    expr.to_string()
                }
            })
            .collect(),
    }
}

impl AlfarsLab {
    /// Strictly causal PIT Online Expert Stacking (`Fixed-Share` / `Discounted-MWU`)
    /// over `K >= 1` lagged `FactorValueRecord` expert score panels (`AF-132`).
    ///
    /// Enforces `cutoff`, `purge_gap >= label_horizon + 1` (and always `>= 1`),
    /// evaluates the declarative label and optional PIT mask strictly `<= cutoff`,
    /// applies optional per-expert cross-sectional transforms (`cs_rank`, `cs_zscore`,
    /// `cs_rank_gauss`), and computes causal weight trajectory + `N_eff` + turnover
    /// diagnostics.
    #[allow(clippy::too_many_arguments)]
    pub fn research_online(
        &mut self,
        factors: &[&FactorValueRecord],
        mask_factor: Option<&FactorValueRecord>,
        fit_window: DateRange,
        inference_window: Option<DateRange>,
        options: OnlineExpertResearchOptions,
        max_task_allocation_bytes: usize,
    ) -> Result<OnlineExpertResearchResult, LabError> {
        let n_experts = factors.len();
        let first = *factors
            .first()
            .ok_or_else(|| invalid("online expert research requires at least one factor"))?;

        let resolved_mask = resolve_strat_mask(
            self,
            first,
            options.mask_expr.as_deref(),
            mask_factor,
            max_task_allocation_bytes as u64,
            options.max_threads.or_else(|| self.budget_max_threads()),
        )?;

        // Validates cutoff, axes, lag == 1, lineage, duplicate check, and budget.
        let baseline = self.preview_strat_ext_allow_single(
            factors,
            PreviewMethod::RankAverage,
            None,
            resolved_mask.as_deref(),
            MissingPolicy::Renormalize,
            max_task_allocation_bytes,
        )?;

        let dates = first.dates().to_vec();
        let instruments = first.instruments().to_vec();
        let n_dates = dates.len();
        let n_assets = instruments.len();
        let cells = n_dates
            .checked_mul(n_assets)
            .ok_or_else(|| resource("shape overflow"))?;

        let cutoff_date = self.cutoff.map(|ts| {
            let days = ts.micros().saturating_sub(1) / 86_400_000_000;
            Date::from_days(days as u32)
        });

        let (start_idx, score_start, score_end) = match inference_window {
            Some(inf_win) => {
                let WalkForwardBounds {
                    fit_start,
                    inf_start,
                    inf_end,
                    ..
                } = resolve_walkforward_windows(&dates, fit_window, inf_win)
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
                (fit_start, inf_start, inf_end)
            }
            None => {
                let fit_start = dates
                    .iter()
                    .position(|d| *d >= TradingDate::from(fit_window.start()))
                    .ok_or_else(|| invalid("fit_window contains no trading sessions"))?;
                let fit_end = dates
                    .iter()
                    .rposition(|d| *d <= TradingDate::from(fit_window.end()))
                    .ok_or_else(|| invalid("fit_window contains no trading sessions"))?;
                if fit_start > fit_end {
                    return Err(invalid("fit_window contains no trading sessions"));
                }
                if let Some(cut) = cutoff_date
                    && let Some(end_date) = dates.get(fit_end)
                    && *end_date > TradingDate::from(cut)
                {
                    let end_civil = Date::try_from(*end_date)
                        .map_err(|e| invalid(format!("invalid fit_window end date: {e}")))?;
                    return Err(LabError::Lookahead {
                        detail: format!(
                            "resolved fit_window end {end_civil:?} exceeds Lab research cutoff {cut:?}"
                        ),
                    });
                }
                (fit_start, fit_start, fit_end)
            }
        };

        let run_dates = score_end + 1;
        let run_cells = run_dates
            .checked_mul(n_assets)
            .ok_or_else(|| resource("run shape overflow"))?;

        let expert_bytes = run_cells
            .checked_mul(n_experts)
            .and_then(|n| n.checked_mul(size_of::<f64>()))
            .ok_or_else(|| resource("expert planes allocation overflow"))?;
        let output_bytes = cells
            .checked_mul(size_of::<f64>() + size_of::<Option<MissingReason>>() + 8)
            .ok_or_else(|| resource("output allocation overflow"))?;
        let estimate = expert_bytes
            .checked_add(output_bytes)
            .and_then(|v| v.checked_add(baseline.estimated_allocation_bytes))
            .ok_or_else(|| resource("allocation estimate overflow"))?;
        let data_budget = max_task_allocation_bytes
            .checked_sub(estimate)
            .filter(|&v| v > 0)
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
            None,
            data_budget as u64,
        )?;
        // Online expert update at scoring row `t` consumes realized label at row `s` iff
        // `s + purge_gap <= t`. Since factors are 1-session lagged (row `t` uses data up to `t-1`)
        // and label at row `s` settles at `s + required_purge_sessions`, strict PIT causality
        // requires `s + required_purge_sessions <= t - 1`, i.e., `purge_gap >= label_horizon + 1`.
        let min_online_purge_gap = evaluated_label.required_purge_sessions.saturating_add(1);
        if let Some(user_p) = options.purge_gap
            && user_p < min_online_purge_gap
        {
            return Err(LabError::Lookahead {
                detail: format!(
                    "online expert research: explicit purge_gap={user_p} is smaller than required purge_gap={min_online_purge_gap} (label_horizon={} + 1) for label {:?}",
                    evaluated_label.required_purge_sessions, evaluated_label.label_expr
                ),
            });
        }
        let effective_purge_gap = options.purge_gap.unwrap_or(min_online_purge_gap).max(1);
        let config = options.to_config(effective_purge_gap);
        config.validate().map_err(LabError::Strat)?;

        let expert_names = resolve_expert_names(factors, options.feature_names.as_deref());
        let panel_views = factor_panel_views(factors);
        let (expert_planes, active_mask, cell_missing_run) = build_expert_planes(
            &panel_views,
            resolved_mask.as_deref(),
            run_dates,
            options.feature_transform,
        )
        .map_err(LabError::Strat)?;
        let expert_slices: Vec<&[f64]> = expert_planes.iter().map(Vec::as_slice).collect();
        let label_plane: Vec<f64> = evaluated_label
            .evidence
            .panel
            .values
            .get(..run_cells)
            .unwrap_or_default()
            .iter()
            .map(|v| v.filter(|x| x.is_finite()).unwrap_or(f64::NAN))
            .collect();

        let out = run_online_expert(
            &expert_slices,
            &label_plane,
            Some(&active_mask),
            run_dates,
            n_assets,
            start_idx,
            &config,
        )
        .map_err(LabError::Strat)?;

        // Assemble full `(n_dates, n_assets)` score plane (preserving NotInUniverse/NotTradable
        // everywhere, and emitting OOS scores strictly over `score_start..=score_end`).
        let mut values = vec![f64::NAN; cells];
        let mut missing: Vec<Option<MissingReason>> = vec![Some(MissingReason::Missing); cells];
        for (cell, slot) in missing.iter_mut().enumerate().take(cells) {
            if let Some(ref m) = resolved_mask
                && !m.get(cell).copied().unwrap_or(false)
            {
                *slot = Some(MissingReason::NotInUniverse);
                continue;
            }
            if factors.iter().any(|f| {
                f.panel()
                    .missing
                    .get(cell)
                    .is_some_and(|r| *r == Some(MissingReason::NotTradable))
            }) {
                *slot = Some(MissingReason::NotTradable);
            } else if factors.iter().any(|f| {
                f.panel()
                    .missing
                    .get(cell)
                    .is_some_and(|r| *r == Some(MissingReason::NotInUniverse))
            }) {
                *slot = Some(MissingReason::NotInUniverse);
            }
        }
        for d in score_start..=score_end {
            let row_off = d * n_assets;
            for a in 0..n_assets {
                let cell = row_off + a;
                let miss_run = cell_missing_run.get(cell).and_then(Clone::clone);
                if let Some(miss_slot) = missing.get_mut(cell) {
                    if let Some(reason) = miss_run {
                        *miss_slot = Some(reason);
                    } else {
                        let v = out.scores.get(cell).copied().unwrap_or(f64::NAN);
                        if v.is_finite() {
                            if let Some(val_slot) = values.get_mut(cell) {
                                *val_slot = v;
                            }
                            *miss_slot = None;
                        } else {
                            *miss_slot = Some(MissingReason::Missing);
                        }
                    }
                }
            }
        }

        // Pad weight trajectory & n_eff to full `n_dates` axis (NaN outside `start_idx..=score_end`).
        let mut weights = vec![f64::NAN; n_dates * n_experts];
        let mut n_eff = vec![f64::NAN; n_dates];
        if let Some(w_dst) = weights.get_mut(..run_dates * n_experts) {
            w_dst.copy_from_slice(&out.weights);
        }
        if let Some(neff_dst) = n_eff.get_mut(..run_dates) {
            neff_dst.copy_from_slice(&out.n_eff);
        }

        // Compute summary diagnostics over the active scored range `score_start..=score_end`.
        let OnlineExpertSummary {
            final_weights: final_w_vec,
            mean_n_eff,
            min_n_eff,
            weight_turnover,
        } = out.summarize(score_start, score_end);
        let final_weights: BTreeMap<String, f64> =
            expert_names.iter().cloned().zip(final_w_vec).collect();

        let parameters = serde_json::json!({
            "method": config.method.as_str(),
            "eta": config.eta,
            "alpha_share": config.alpha_share,
            "discount": config.discount,
            "loss": config.loss.as_str(),
            "min_obs": config.min_obs,
            "post_zscore": config.post_zscore,
            "feature_transform": options.feature_transform.as_str(),
            "label": evaluated_label.label_expr,
            "label_required_purge_sessions": evaluated_label.required_purge_sessions,
            "min_online_purge_gap": min_online_purge_gap,
            "effective_purge_gap": effective_purge_gap,
            "start_date": dates.get(start_idx).copied().map_or(0, TradingDate::days),
            "score_start_date": dates.get(score_start).copied().map_or(0, TradingDate::days),
            "score_end_date": dates.get(score_end).copied().map_or(0, TradingDate::days),
            "n_experts": n_experts,
            "n_updates": out.n_updates,
            "mean_n_eff": mean_n_eff,
            "min_n_eff": min_n_eff,
            "weight_turnover": weight_turnover,
        });

        Ok(OnlineExpertResearchResult {
            baseline,
            dates,
            instruments,
            expert_names,
            values,
            missing,
            weights,
            n_eff,
            n_updates: out.n_updates,
            final_weights,
            mean_n_eff,
            min_n_eff,
            weight_turnover,
            label: evaluated_label.evidence,
            parameters,
            estimated_allocation_bytes: estimate,
        })
    }

    /// Compute exact PIT causal online expert weights and score a single unlagged
    /// `as_of` live cross-section (`AF-132`), bit-exact with [`AlfarsLab::research_online`].
    ///
    /// Returns `(live_scores, weights, n_eff, n_updates)`.
    #[allow(clippy::too_many_arguments)]
    pub fn research_online_live_row(
        &mut self,
        factors: &[&FactorValueRecord],
        mask_factor: Option<&FactorValueRecord>,
        raw_as_of_features: &[Vec<f64>],
        live_mask_row: Option<&[bool]>,
        as_of_idx: usize,
        fit_window: Option<DateRange>,
        options: OnlineExpertResearchOptions,
        max_task_allocation_bytes: usize,
    ) -> Result<(Vec<f64>, Vec<f64>, f64, usize), LabError> {
        let n_experts = factors.len();
        let first = *factors
            .first()
            .ok_or_else(|| invalid("online expert live inference requires at least one factor"))?;
        if raw_as_of_features.len() != n_experts {
            return Err(invalid(format!(
                "research_online_live_row raw feature count {} != expert count {n_experts}",
                raw_as_of_features.len()
            )));
        }

        let resolved_mask = resolve_strat_mask(
            self,
            first,
            options.mask_expr.as_deref(),
            mask_factor,
            max_task_allocation_bytes as u64,
            options.max_threads.or_else(|| self.budget_max_threads()),
        )?;

        let dates = first.dates().to_vec();
        let n_dates = dates.len();
        let n_assets = first.instruments().len();
        for (idx, row) in raw_as_of_features.iter().enumerate() {
            if row.len() != n_assets {
                return Err(LabError::Internal(format!(
                    "research_online_live_row raw_as_of_features[{idx}] length {} != n_assets {n_assets}",
                    row.len()
                )));
            }
        }
        if let Some(mask_row) = live_mask_row
            && mask_row.len() != n_assets
        {
            return Err(LabError::Internal(format!(
                "research_online_live_row live_mask_row length {} != n_assets {n_assets}",
                mask_row.len()
            )));
        }
        if as_of_idx >= n_dates {
            return Err(invalid(format!(
                "research_online_live_row as_of_idx {as_of_idx} >= n_dates {n_dates}"
            )));
        }
        let start_idx = match fit_window {
            Some(fw) => dates
                .iter()
                .position(|d| *d >= TradingDate::from(fw.start()))
                .ok_or_else(|| invalid("fit_window contains no trading sessions"))?,
            None => 0usize,
        };

        let data_budget = (max_task_allocation_bytes as u64).max(64 * 1024 * 1024);
        let evaluated_label = evaluate_strat_label(
            self,
            factors,
            options.label.as_deref(),
            resolved_mask.as_deref(),
            None,
            data_budget,
        )?;
        let min_online_purge_gap = evaluated_label.required_purge_sessions.saturating_add(1);
        if let Some(user_p) = options.purge_gap
            && user_p < min_online_purge_gap
        {
            return Err(LabError::Lookahead {
                detail: format!(
                    "online expert live inference: explicit purge_gap={user_p} is smaller than required purge_gap={min_online_purge_gap} (label_horizon={} + 1)",
                    evaluated_label.required_purge_sessions
                ),
            });
        }
        let effective_purge_gap = options.purge_gap.unwrap_or(min_online_purge_gap).max(1);
        let config = options.to_config(effective_purge_gap);
        config.validate().map_err(LabError::Strat)?;

        let hist_dates = as_of_idx + 1;
        let hist_cells = hist_dates * n_assets;
        let panel_views = factor_panel_views(factors);
        let (expert_planes, active_mask, _) = build_expert_planes(
            &panel_views,
            resolved_mask.as_deref(),
            hist_dates,
            options.feature_transform,
        )
        .map_err(LabError::Strat)?;
        let expert_slices: Vec<&[f64]> = expert_planes.iter().map(Vec::as_slice).collect();
        let label_plane: Vec<f64> = evaluated_label
            .evidence
            .panel
            .values
            .get(..hist_cells)
            .unwrap_or_default()
            .iter()
            .map(|v| v.filter(|x| x.is_finite()).unwrap_or(f64::NAN))
            .collect();

        // Live inference at close of `as_of_idx` targets next-day execution `t_exec = as_of_idx + 1`.
        let raw_live_slices: Vec<&[f64]> = raw_as_of_features.iter().map(Vec::as_slice).collect();
        let LiveOnlineExpertOutcome {
            scores: live_scores,
            weights,
            n_eff,
            n_updates,
        } = score_online_expert_live_row(
            &expert_slices,
            &label_plane,
            Some(&active_mask),
            hist_dates,
            n_assets,
            start_idx,
            as_of_idx + 1,
            &raw_live_slices,
            live_mask_row,
            options.feature_transform,
            &config,
        )
        .map_err(LabError::Strat)?;

        Ok((live_scores, weights, n_eff, n_updates))
    }
}
