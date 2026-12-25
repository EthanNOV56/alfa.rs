//! Unconditional purged walk-forward neural modeling engine (`L3`) delegating to
//! `alfars_learn::nn_spec::fit_predict_neural_window`.
//!
//! Always compiled regardless of the `nn` feature flag so `alfars-lab`, `alfars`, and
//! `alfars-py` present an identical surface. Fails closed with `StratError::FeatureDisabled`
//! when built without `--features nn`, and executes pure-Rust Burn `0.22.1` training
//! deterministically across seeds when `--features nn` is enabled.

use alfars_contracts::market::missing::MissingReason;
use alfars_core::time::{Date, DateRange, TradingDate};
use alfars_learn::nn_spec::{
    NeuralLossKind, NeuralModelKind, NeuralPanelInput, NeuralTrainConfig, SubspaceProjectionKind,
    fit_predict_neural_window,
};
use alfars_learn::{
    FitMode, RefitCadence, WalkForwardBounds, WalkForwardWindow,
    build_walkforward_schedule_with_cadence, resolve_walkforward_windows,
};
use alfars_strat::{
    FeatureTransformKind, PreviewMethod, StratError, post_zscore_plane, prepare_feature_matrix,
};
use serde_json::json;

use crate::data::factor_record::FactorValueRecord;
use crate::error::LabError;
use crate::factors::matrix::eval_lagged_expr_aligned;
use crate::factors::postprocess::resolve_strat_mask;
use crate::modeling::label::{LabelPanelEvidence, evaluate_research_label, factor_panel_views};
use crate::modeling::lgbm::buffer;
use crate::modeling::preview::{StratPreview, preview_strat_ext_allow_single};
use crate::session::AlfarsLab;

fn invalid(detail: impl Into<String>) -> LabError {
    LabError::Strat(StratError::InvalidRequest {
        detail: detail.into(),
    })
}

fn resource(detail: impl std::fmt::Display) -> LabError {
    LabError::ResourceLimit {
        detail: format!("Neural research: {detail}"),
    }
}

/// Per-window neural walk-forward diagnostic summary.
#[derive(Debug, Clone, serde::Serialize)]
pub struct StratNeuralWindow {
    pub training_start: u64,
    pub training_end: u64,
    pub inference_start: u64,
    pub inference_end: u64,
    pub training_samples: usize,
    pub seed_final_losses: Vec<f64>,
    pub seeds_used: Vec<u64>,
}

/// Ephemeral walk-forward neural research result matching `StratLgbmResearch` accessors.
#[derive(Debug)]
pub struct StratNeuralResearch {
    baseline: StratPreview,
    values: Vec<f64>,
    missing: Vec<Option<MissingReason>>,
    label: LabelPanelEvidence,
    parameters: serde_json::Value,
    windows: Vec<StratNeuralWindow>,
    feature_names: Vec<String>,
    estimated_allocation_bytes: usize,
}

impl StratNeuralResearch {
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
    pub fn windows(&self) -> &[StratNeuralWindow] {
        &self.windows
    }
    pub fn feature_names(&self) -> &[String] {
        &self.feature_names
    }
    pub fn estimated_allocation_bytes(&self) -> usize {
        self.estimated_allocation_bytes
    }

    /// Convert strictly OOS neural predictions into a lagged (`lag_sessions == 1`)
    /// `FactorValueRecord` preserving `NotInUniverse`/`NotTradable` and Lab provenance.
    pub fn to_factor_record(
        &self,
        name: Option<&str>,
        _include_fitted: bool,
    ) -> Result<FactorValueRecord, LabError> {
        let dates = &self.baseline.signal.rows;
        let instruments = &self.baseline.signal.instruments;
        let label = name.unwrap_or("strat_neural_oos").to_string();
        FactorValueRecord::from_signal_values(
            dates.clone(),
            instruments.clone(),
            &self.values,
            &self.missing,
            label,
            self.baseline.market.clone(),
            self.baseline.as_of_micros,
            self.baseline.calendar.clone(),
        )
        .map_err(|e| invalid(format!("StratNeuralResearch.to_factor failed: {e}")))
    }
}

/// Configurable walk-forward neural modeling options.
#[derive(Debug, Clone)]
pub struct ResearchNeuralOptions {
    pub model_kind: NeuralModelKind,
    pub projection: SubspaceProjectionKind,
    pub basis_exprs: Vec<String>,
    pub macro_exprs: Vec<String>,
    pub loss: NeuralLossKind,
    pub hidden_dims: Vec<usize>,
    pub macro_lstm_hidden: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub conv_kernel: usize,
    pub seq_len: usize,
    pub dropout: f64,
    pub epochs: usize,
    pub lr: f64,
    pub weight_decay: f64,
    pub seeds: Vec<u64>,
    pub grad_clip_norm: Option<f64>,
    pub label: Option<String>,
    pub mask_expr: Option<String>,
    pub fit_mode: FitMode,
    pub rolling_window_days: Option<usize>,
    pub refit_cadence: Option<RefitCadence>,
    pub purge_gap: Option<usize>,
    pub feature_transform: FeatureTransformKind,
    pub post_zscore: bool,
    pub max_threads: Option<usize>,
    pub feature_names: Option<Vec<String>>,
}

impl Default for ResearchNeuralOptions {
    fn default() -> Self {
        let def = NeuralTrainConfig::default();
        Self {
            model_kind: def.model_kind,
            projection: def.projection,
            basis_exprs: Vec::new(),
            macro_exprs: Vec::new(),
            loss: def.loss,
            hidden_dims: def.hidden_dims,
            macro_lstm_hidden: def.macro_lstm_hidden,
            d_model: def.d_model,
            n_heads: def.n_heads,
            conv_kernel: def.conv_kernel,
            seq_len: def.seq_len,
            dropout: def.dropout,
            epochs: def.epochs,
            lr: def.lr,
            weight_decay: def.weight_decay,
            seeds: def.seeds,
            grad_clip_norm: def.grad_clip_norm,
            label: None,
            mask_expr: None,
            fit_mode: FitMode::Expanding,
            rolling_window_days: None,
            refit_cadence: None,
            purge_gap: None,
            feature_transform: FeatureTransformKind::CsRank,
            post_zscore: false,
            max_threads: None,
            feature_names: None,
        }
    }
}

impl ResearchNeuralOptions {
    /// Convert into pure L2a [`NeuralTrainConfig`] and validate invariants.
    pub fn to_train_config(&self) -> Result<NeuralTrainConfig, LabError> {
        let cfg = NeuralTrainConfig {
            model_kind: self.model_kind,
            projection: self.projection,
            loss: self.loss.clone(),
            hidden_dims: self.hidden_dims.clone(),
            macro_lstm_hidden: self.macro_lstm_hidden,
            d_model: self.d_model,
            n_heads: self.n_heads,
            conv_kernel: self.conv_kernel,
            seq_len: self.seq_len,
            dropout: self.dropout,
            epochs: self.epochs,
            lr: self.lr,
            weight_decay: self.weight_decay,
            seeds: self.seeds.clone(),
            grad_clip_norm: self.grad_clip_norm,
        };
        cfg.validate().map_err(LabError::from)?;
        Ok(cfg)
    }
}

fn resolve_neural_feature_names(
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

/// Evaluate lagged basis expressions into row-major `(n_dates, n_assets, basis_cols)`.
fn assemble_basis_tensor(
    lab: &mut AlfarsLab,
    dates: &[TradingDate],
    instruments: &[alfars_core::ids::InstrumentId],
    basis_exprs: &[String],
    max_bytes: u64,
    max_threads: Option<usize>,
) -> Result<Vec<f64>, LabError> {
    let n_dates = dates.len();
    let n_assets = instruments.len();
    let b_cols = basis_exprs.len();
    let mut planes = Vec::with_capacity(b_cols);
    for expr in basis_exprs {
        planes.push(eval_lagged_expr_aligned(
            lab,
            dates,
            instruments,
            expr,
            max_bytes,
            max_threads,
        )?);
    }
    let cells = n_dates
        .checked_mul(n_assets)
        .and_then(|c| c.checked_mul(b_cols))
        .ok_or_else(|| resource("basis tensor shape overflow"))?;
    let mut out = vec![0.0_f64; cells];
    for c in 0..(n_dates * n_assets) {
        let base = c * b_cols;
        for (j, plane) in planes.iter().enumerate() {
            let v = plane[c];
            out[base + j] = if v.is_finite() { v } else { f64::NAN };
        }
    }
    Ok(out)
}

/// Evaluate lagged macro expressions into row-major `(n_dates, macro_dim)` via
/// per-date cross-sectional finite means (strictly lagged, zero lookahead).
fn assemble_macro_tensor(
    lab: &mut AlfarsLab,
    dates: &[TradingDate],
    instruments: &[alfars_core::ids::InstrumentId],
    macro_exprs: &[String],
    max_bytes: u64,
    max_threads: Option<usize>,
) -> Result<Vec<f64>, LabError> {
    let n_dates = dates.len();
    let n_assets = instruments.len();
    let m_dim = macro_exprs.len();
    let mut planes = Vec::with_capacity(m_dim);
    for expr in macro_exprs {
        planes.push(eval_lagged_expr_aligned(
            lab,
            dates,
            instruments,
            expr,
            max_bytes,
            max_threads,
        )?);
    }
    let mut out = vec![0.0_f64; n_dates.saturating_mul(m_dim)];
    for t in 0..n_dates {
        let row_off = t * n_assets;
        for (j, plane) in planes.iter().enumerate() {
            let mut sum = 0.0_f64;
            let mut cnt = 0usize;
            for a in 0..n_assets {
                let v = plane[row_off + a];
                if v.is_finite() {
                    sum += v;
                    cnt += 1;
                }
            }
            out[t * m_dim + j] = if cnt > 0 { sum / (cnt as f64) } else { 0.0 };
        }
    }
    Ok(out)
}

/// Run purged walk-forward neural modeling unconditionally calling
/// `alfars_learn::nn_spec::fit_predict_neural_window` (fails closed with
/// `StratError::FeatureDisabled` when compiled without `--features nn`).
#[allow(
    clippy::too_many_arguments,
    reason = "walk-forward neural entry point mirrors research_lgbm_with_options signature"
)]
pub fn research_neural(
    lab: &mut AlfarsLab,
    factors: &[&FactorValueRecord],
    mask_factor: Option<&FactorValueRecord>,
    fit_window: DateRange,
    inference_window: DateRange,
    cadence_days: usize,
    options: ResearchNeuralOptions,
    max_task_allocation_bytes: usize,
) -> Result<StratNeuralResearch, LabError> {
    if cadence_days == 0 {
        return Err(invalid("Neural cadence_days must be positive"));
    }
    let train_cfg = options.to_train_config()?;
    let first = *factors
        .first()
        .ok_or_else(|| invalid("Neural research requires at least one factor"))?;
    if train_cfg.projection == SubspaceProjectionKind::BasisMatrix && options.basis_exprs.is_empty()
    {
        return Err(invalid(
            "SubspaceProjectionKind::BasisMatrix requires non-empty basis_exprs",
        ));
    }
    if train_cfg.macro_lstm_hidden > 0 && options.macro_exprs.is_empty() {
        return Err(invalid(
            "macro_lstm_hidden > 0 requires non-empty macro_exprs",
        ));
    }

    let resolved_feature_names =
        resolve_neural_feature_names(factors, options.feature_names.as_deref());
    let eff_threads = options.max_threads.or_else(|| lab.budget_max_threads());
    let resolved_mask = resolve_strat_mask(
        lab,
        first,
        options.mask_expr.as_deref(),
        mask_factor,
        max_task_allocation_bytes as u64,
        eff_threads,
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

    let dates = first.dates().to_vec();
    let assets = first.instruments().len();
    let n_dates = dates.len();
    let features = factors.len();
    let cells = n_dates
        .checked_mul(assets)
        .ok_or_else(|| resource("shape overflow"))?;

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

    let estimate = cells
        .checked_mul(features.saturating_add(4))
        .and_then(|v| v.checked_mul(8))
        .and_then(|v| v.checked_add(16 * 1024 * 1024))
        .and_then(|v| v.checked_add(baseline.estimated_allocation_bytes))
        .ok_or_else(|| resource("allocation estimate overflow"))?;
    let data_budget = max_task_allocation_bytes
        .checked_sub(estimate)
        .filter(|v| *v > 0)
        .ok_or_else(|| {
            resource(format!(
                "requires more than {estimate} bytes; cap is {max_task_allocation_bytes}"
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

    let basis_all: Option<Vec<f64>> = if !options.basis_exprs.is_empty() {
        Some(assemble_basis_tensor(
            lab,
            &dates,
            first.instruments(),
            &options.basis_exprs,
            data_budget as u64,
            eff_threads,
        )?)
    } else {
        None
    };
    let basis_cols = options.basis_exprs.len();

    let macro_all: Option<Vec<f64>> = if !options.macro_exprs.is_empty() {
        Some(assemble_macro_tensor(
            lab,
            &dates,
            first.instruments(),
            &options.macro_exprs,
            data_budget as u64,
            eff_threads,
        )?)
    } else {
        None
    };
    let macro_dim = options.macro_exprs.len();

    let panel_views = factor_panel_views(factors);
    let (x_all, cell_missing) = prepare_feature_matrix(
        &panel_views,
        resolved_mask.as_deref(),
        options.feature_transform,
        None,
    )
    .map_err(LabError::Strat)?;
    let label_vals = &evaluated_label.evidence.panel.values;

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
    let mut windows = Vec::with_capacity(schedule.len());

    for WalkForwardWindow {
        train_start: tr_s,
        train_end: tr_e,
        inf_start: inf_s,
        inf_end: inf_e,
    } in schedule
    {
        let n_tr = tr_e - tr_s + 1;
        // Assemble eval contiguously from `tr_e + 1` through `inf_e` so `[train; eval]` spans
        // `tr_s ..= inf_e` with zero purge-gap discontinuity in `CausalConvTransformer` or
        // `MacroLstmEncoder` causal history (labels remain strictly confined to `tr_s ..= tr_e`).
        let ev_start = tr_e + 1;
        let gap_days = inf_s.saturating_sub(ev_start);
        let n_ev_full = inf_e - ev_start + 1;
        let tr_cells = n_tr * assets;
        let ev_cells = n_ev_full * assets;

        let mut tr_x = vec![0.0_f64; tr_cells * features];
        let mut tr_y = vec![0.0_f64; tr_cells];
        let mut tr_mask = vec![false; tr_cells];
        let mut tr_basis = basis_all
            .as_ref()
            .map(|_| vec![0.0_f64; tr_cells * basis_cols]);
        let mut train_samples = 0usize;

        for dt in 0..n_tr {
            let t = tr_s + dt;
            for a in 0..assets {
                let global_cell = t * assets + a;
                let local_cell = dt * assets + a;
                let x_src = &x_all[global_cell * features..(global_cell + 1) * features];
                let x_finite = x_src.iter().all(|v| v.is_finite());
                let basis_finite = basis_all.as_ref().is_none_or(|ba| {
                    ba[global_cell * basis_cols..(global_cell + 1) * basis_cols]
                        .iter()
                        .all(|v| v.is_finite())
                });
                let y_opt = label_vals[global_cell].filter(|v| v.is_finite());
                if cell_missing[global_cell].is_none()
                    && x_finite
                    && basis_finite
                    && let Some(yv) = y_opt
                {
                    tr_x[local_cell * features..(local_cell + 1) * features].copy_from_slice(x_src);
                    tr_y[local_cell] = yv;
                    tr_mask[local_cell] = true;
                    if let (Some(src_b), Some(dst_b)) = (basis_all.as_ref(), tr_basis.as_mut()) {
                        dst_b[local_cell * basis_cols..(local_cell + 1) * basis_cols]
                            .copy_from_slice(
                                &src_b[global_cell * basis_cols..(global_cell + 1) * basis_cols],
                            );
                    }
                    train_samples += 1;
                }
            }
        }

        let mut ev_x = vec![0.0_f64; ev_cells * features];
        let mut ev_mask = vec![false; ev_cells];
        let mut ev_basis = basis_all
            .as_ref()
            .map(|_| vec![0.0_f64; ev_cells * basis_cols]);
        for dt in 0..n_ev_full {
            let t = ev_start + dt;
            for a in 0..assets {
                let global_cell = t * assets + a;
                let local_cell = dt * assets + a;
                let x_src = &x_all[global_cell * features..(global_cell + 1) * features];
                let x_finite = x_src.iter().all(|v| v.is_finite());
                let basis_finite = basis_all.as_ref().is_none_or(|ba| {
                    ba[global_cell * basis_cols..(global_cell + 1) * basis_cols]
                        .iter()
                        .all(|v| v.is_finite())
                });
                if cell_missing[global_cell].is_none() && x_finite && basis_finite {
                    ev_x[local_cell * features..(local_cell + 1) * features].copy_from_slice(x_src);
                    ev_mask[local_cell] = true;
                    if let (Some(src_b), Some(dst_b)) = (basis_all.as_ref(), ev_basis.as_mut()) {
                        dst_b[local_cell * basis_cols..(local_cell + 1) * basis_cols]
                            .copy_from_slice(
                                &src_b[global_cell * basis_cols..(global_cell + 1) * basis_cols],
                            );
                    }
                }
            }
        }

        let tr_macro_slice = macro_all
            .as_ref()
            .map(|ma| &ma[tr_s * macro_dim..(tr_e + 1) * macro_dim]);
        let ev_macro_slice = macro_all
            .as_ref()
            .map(|ma| &ma[ev_start * macro_dim..(inf_e + 1) * macro_dim]);

        let panel_input = NeuralPanelInput {
            train_features: &tr_x,
            train_targets: &tr_y,
            train_active_mask: &tr_mask,
            train_basis: tr_basis.as_deref(),
            train_macro: tr_macro_slice,
            eval_features: &ev_x,
            eval_active_mask: &ev_mask,
            eval_basis: ev_basis.as_deref(),
            eval_macro: ev_macro_slice,
            n_train_dates: n_tr,
            n_eval_dates: n_ev_full,
            n_assets: assets,
            n_features: features,
            basis_cols,
            macro_dim,
        };

        let win_fit =
            fit_predict_neural_window(&train_cfg, &panel_input).map_err(LabError::from)?;

        for dt in gap_days..n_ev_full {
            let t = ev_start + dt;
            for a in 0..assets {
                let global_cell = t * assets + a;
                let local_cell = dt * assets + a;
                if ev_mask[local_cell] && win_fit.predictions[local_cell].is_finite() {
                    values[global_cell] = win_fit.predictions[local_cell];
                    missing[global_cell] = None;
                } else {
                    missing[global_cell] = cell_missing[global_cell]
                        .clone()
                        .or(Some(MissingReason::Missing));
                }
            }
        }

        windows.push(StratNeuralWindow {
            training_start: dates[tr_s].days(),
            training_end: dates[tr_e].days(),
            inference_start: dates[inf_s].days(),
            inference_end: dates[inf_e].days(),
            training_samples: train_samples,
            seed_final_losses: win_fit.seed_final_losses,
            seeds_used: win_fit.seeds_used,
        });
    }

    if options.post_zscore {
        post_zscore_plane(&mut values, n_dates, assets);
    }

    let parameters = json!({
        "model_kind": train_cfg.model_kind.as_str(),
        "projection": train_cfg.projection.as_str(),
        "loss": train_cfg.loss,
        "hidden_dims": train_cfg.hidden_dims,
        "macro_lstm_hidden": train_cfg.macro_lstm_hidden,
        "d_model": train_cfg.d_model,
        "n_heads": train_cfg.n_heads,
        "conv_kernel": train_cfg.conv_kernel,
        "seq_len": train_cfg.seq_len,
        "dropout": train_cfg.dropout,
        "epochs": train_cfg.epochs,
        "lr": train_cfg.lr,
        "weight_decay": train_cfg.weight_decay,
        "seeds": train_cfg.seeds,
        "grad_clip_norm": train_cfg.grad_clip_norm,
        "label": evaluated_label.label_expr,
        "required_purge_sessions": evaluated_label.required_purge_sessions,
        "effective_purge_sessions": evaluated_label.effective_purge_sessions,
        "fit_mode": options.fit_mode.as_str(),
        "rolling_window_days": options.rolling_window_days,
        "feature_transform": options.feature_transform.as_str(),
        "post_zscore": options.post_zscore,
    });

    Ok(StratNeuralResearch {
        baseline,
        values,
        missing,
        label: evaluated_label.evidence,
        parameters,
        windows,
        feature_names: resolved_feature_names,
        estimated_allocation_bytes: estimate,
    })
}
