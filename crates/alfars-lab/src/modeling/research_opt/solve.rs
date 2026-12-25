//! Lagged optimization context preloading, trailing covariance estimation,
//! and single-date cross-sectional solver dispatch (`research_qp`, `kkt`, `erc`,
//! `top_k`, `rank_linear`).

use std::collections::{BTreeMap, BTreeSet, HashMap};

use alfars_book::erc::{
    GroupRiskBudgetSpec, group_labels_row_from_ids, resolve_group_risk_budgets,
};
use alfars_book::prep::{
    AssetBoxInputs, PortfolioMode, PreparedSection, SectionPrepInput,
    adjust_turnover_cap_for_feasibility, effective_max_weights, min_feasible_turnover,
    pinned_disqualified_weight, prepare_section, transform_alpha,
};
use alfars_book::{
    KktSolveParams, ResearchQpCovariance, ResearchQpMode, ResearchQpProblem, solve_kkt_section,
    solve_research_qp, solve_risk_budget,
};
use alfars_core::ids::InstrumentId;
use alfars_core::time::{Date, DateRange, ResearchCtx, ResearchCutoff, Timestamp, TradingDate};
use alfars_data::PanelPriceBasis;
use alfars_risk::cov::masked::{
    MaskedCovarianceEstimate, count_finite_returns_in_window, estimate_masked_covariance,
    estimate_masked_covariance_factorized, expand_to_dense,
};

use super::spec::{
    LaggedPlaneInput, ResearchCovModel, ResearchOptExtras, ResearchOptSolver, ResearchOptSpec,
    ResearchSignalInput, RiskBudgetsSpec,
};
use crate::data::data_env::materialize_dataset_columns_on_demand;
use crate::data::panel_lineage::factor_market_role;
use crate::error::LabError;
use crate::execution::t2_weights::{format_ymd, resolve_market_dataset};
use crate::factors::matrix::{eval_lagged_expr_aligned, eval_raw_factor_matrix};
use crate::session::AlfarsLab;

fn align_lagged_plane(
    plane: &LaggedPlaneInput,
    dates: &[TradingDate],
    instruments: &[InstrumentId],
    role: &str,
) -> Result<Vec<f64>, LabError> {
    if plane.lag_sessions != 1 {
        return Err(LabError::Lookahead {
            detail: format!(
                "Opt {role} Factor must have lag_sessions == 1, got {}",
                plane.lag_sessions
            ),
        });
    }
    let n_dates = dates.len();
    let n_assets = instruments.len();
    let src_d: HashMap<TradingDate, usize> = plane
        .dates
        .iter()
        .copied()
        .enumerate()
        .map(|(i, d)| (d, i))
        .collect();
    let src_i: HashMap<InstrumentId, usize> = plane
        .instruments
        .iter()
        .copied()
        .enumerate()
        .map(|(i, id)| (id, i))
        .collect();
    let src_cols = plane.instruments.len();
    let mut out = vec![f64::NAN; n_dates * n_assets];
    for (t, d) in dates.iter().enumerate() {
        let Some(&sr) = src_d.get(d) else {
            continue;
        };
        for (a, id) in instruments.iter().enumerate() {
            if let Some(&sc) = src_i.get(id) {
                out[t * n_assets + a] = plane.values[sr * src_cols + sc];
            }
        }
    }
    Ok(out)
}

/// Evaluate unlagged `close` prices aligned to `(dates, instruments)` strictly <= cutoff,
/// then compute daily close-to-close returns (`ret[s] = close[s]/close[s-1] - 1` for `s >= 1`).
/// When solving day `t`, only rows `s < t` (strictly `<= dates[t - 1]`) are ever accessed.
fn load_daily_returns_matrix(
    lab: &mut AlfarsLab,
    dates: &[TradingDate],
    instruments: &[InstrumentId],
    max_bytes: u64,
    max_threads: Option<usize>,
) -> Result<Vec<f64>, LabError> {
    let raw = eval_raw_factor_matrix(
        lab,
        "close",
        "long",
        None,
        None,
        "CN",
        max_bytes,
        max_threads,
    )?;
    let n_dates = dates.len();
    let n_assets = instruments.len();
    let raw_d: HashMap<TradingDate, usize> = raw
        .dates
        .iter()
        .copied()
        .enumerate()
        .map(|(i, d)| (d, i))
        .collect();
    let raw_i: HashMap<InstrumentId, usize> = raw
        .instruments
        .iter()
        .copied()
        .enumerate()
        .map(|(i, id)| (id, i))
        .collect();
    let raw_cols = raw.instruments.len();
    let mut closes = vec![f64::NAN; n_dates * n_assets];
    for (t, d) in dates.iter().enumerate() {
        let Some(&sr) = raw_d.get(d) else {
            continue;
        };
        for (a, id) in instruments.iter().enumerate() {
            if let Some(&sc) = raw_i.get(id) {
                closes[t * n_assets + a] = raw.values[sr * raw_cols + sc];
            }
        }
    }
    let mut rets = vec![f64::NAN; n_dates * n_assets];
    for t in 1..n_dates {
        for a in 0..n_assets {
            let p0 = closes[(t - 1) * n_assets + a];
            let p1 = closes[t * n_assets + a];
            if p0.is_finite() && p0 > 0.0 && p1.is_finite() && p1 > 0.0 {
                rets[t * n_assets + a] = p1 / p0 - 1.0;
            }
        }
    }
    Ok(rets)
}

pub(super) struct PreparedOptContext {
    pub(super) mask: Option<Vec<bool>>,
    pub(super) max_w_plane: Option<Vec<f64>>,
    pub(super) min_w_plane: Option<Vec<f64>>,
    pub(super) adv_plane: Option<Vec<f64>>,
    pub(super) group_plane: Option<Vec<i64>>,
    pub(super) group_static: Option<Vec<i64>>,
    pub(super) style_planes: Vec<(String, Vec<f64>)>,
    pub(super) style_bounds_vec: Option<Vec<f64>>,
    pub(super) benchmark_plane: Option<Vec<f64>>,
    pub(super) benchmark_equal_weight: bool,
    pub(super) risk_budgets_plane: Option<Vec<f64>>,
    pub(super) risk_budgets_static: Option<Vec<f64>>,
    pub(super) returns_plane: Option<Vec<f64>>,
    pub(super) target_sum_by_t: Option<Vec<f64>>,
    pub(super) gross_limit_by_t: Option<Vec<f64>>,
}

#[allow(
    clippy::too_many_arguments,
    clippy::type_complexity,
    reason = "preloading bare lagged optimization planes returns map and optional returns matrix"
)]
fn preload_bare_lagged_fields(
    lab: &mut AlfarsLab,
    dates: &[TradingDate],
    instruments: &[InstrumentId],
    symbols: &[String],
    candidate_exprs: &[&str],
    need_close_returns: bool,
    cutoff: Timestamp,
    max_bytes: u64,
    max_threads: Option<usize>,
) -> Result<(HashMap<String, Vec<f64>>, Option<Vec<f64>>), LabError> {
    let mut lagged_map = HashMap::new();
    if dates.is_empty() || instruments.is_empty() {
        return Ok((lagged_map, None));
    }
    let resolved_exprs: Vec<(&str, String)> = candidate_exprs
        .iter()
        .filter_map(|&raw| {
            let trimmed = raw.trim();
            if let Some(def) = lab.field_universe_def(trimmed) {
                if def.parent.is_some() {
                    return None;
                }
                return Some((raw, def.expr.clone()));
            }
            Some((raw, trimmed.to_string()))
        })
        .collect();

    let Some(env) = lab.data_env_mut() else {
        return Ok((lagged_map, None));
    };
    for (instrument, symbol) in instruments.iter().zip(symbols) {
        env.env
            .symbol_ids
            .entry(instrument.as_u64())
            .or_insert_with(|| symbol.clone());
    }
    let Ok(market_dataset) = resolve_market_dataset(&env.env) else {
        return Ok((lagged_map, None));
    };
    let dataset_fields: BTreeSet<String> = env
        .env
        .registry
        .resolve(&market_dataset)
        .ok()
        .and_then(|handle| env.env.registry.panel_metadata(&handle).ok())
        .map(|meta| {
            meta.contract
                .fields
                .iter()
                .map(|f| f.name.as_str().to_string())
                .collect()
        })
        .unwrap_or_default();

    let mut bare_cols: Vec<String> = Vec::new();
    for (_, eff) in &resolved_exprs {
        if dataset_fields.contains(eff) && !bare_cols.iter().any(|c| c == eff) {
            bare_cols.push(eff.clone());
        }
    }
    let has_adj_factor = dataset_fields.contains("adj_factor");
    let can_load_close = need_close_returns && dataset_fields.contains("close");
    if can_load_close {
        if !bare_cols.iter().any(|c| c == "close") {
            bare_cols.push("close".to_string());
        }
        if has_adj_factor && !bare_cols.iter().any(|c| c == "adj_factor") {
            bare_cols.push("adj_factor".to_string());
        }
    }
    if bare_cols.is_empty() {
        return Ok((lagged_map, None));
    }

    let first_date = Date::try_from(dates[0])
        .map_err(|e| LabError::Internal(format!("opt preload start date invalid: {e}")))?;
    let last_date = Date::try_from(dates[dates.len() - 1])
        .map_err(|e| LabError::Internal(format!("opt preload end date invalid: {e}")))?;
    let window = DateRange::new(first_date, last_date)
        .ok_or_else(|| LabError::Internal("opt preload window invalid".into()))?;
    materialize_dataset_columns_on_demand(
        env,
        &market_dataset,
        window,
        &bare_cols,
        None,
        Some(max_bytes),
        max_threads,
    )?;
    let calendar = env
        .env
        .bound_calendar()
        .map_err(|e| LabError::Internal(format!("opt calendar: {e:?}")))?
        .clone();
    let rctx = ResearchCtx::new(ResearchCutoff::at(cutoff), 0);
    let n_dates = dates.len();
    let n_assets = instruments.len();

    let mut extracted_eff: HashMap<String, Vec<f64>> = HashMap::new();
    for (_, eff) in &resolved_exprs {
        if !dataset_fields.contains(eff) || extracted_eff.contains_key(eff) {
            continue;
        }
        let panel = factor_market_role(
            env,
            &calendar,
            rctx,
            dates,
            instruments,
            eff,
            PanelPriceBasis::Raw,
            None,
            "research-opt-field.v1",
            max_bytes,
        )?;
        let raw = panel
            .core
            .channel_values(0)
            .map_err(|e| LabError::Internal(format!("opt field {eff:?} channel: {e:?}")))?;
        let mut lagged = vec![f64::NAN; n_dates * n_assets];
        for t in 1..n_dates {
            let src = (t - 1) * n_assets;
            let dst = t * n_assets;
            lagged[dst..dst + n_assets].copy_from_slice(&raw[src..src + n_assets]);
        }
        extracted_eff.insert(eff.clone(), lagged);
    }
    for (raw_key, eff) in resolved_exprs {
        if let Some(plane) = extracted_eff.get(&eff) {
            lagged_map.insert(raw_key.to_string(), plane.clone());
        }
    }

    let returns_plane = if can_load_close {
        let basis = if has_adj_factor {
            PanelPriceBasis::BackwardAdjusted {
                anchor: alfars_data::AdjustmentAnchor::FirstValid,
            }
        } else {
            PanelPriceBasis::Raw
        };
        let panel = factor_market_role(
            env,
            &calendar,
            rctx,
            dates,
            instruments,
            "close",
            basis,
            None,
            "research-opt-close.v1",
            max_bytes,
        )?;
        let closes = panel
            .core
            .channel_values(0)
            .map_err(|e| LabError::Internal(format!("opt close channel: {e:?}")))?;
        let mut rets = vec![f64::NAN; n_dates * n_assets];
        for t in 1..n_dates {
            for a in 0..n_assets {
                let p0 = closes[(t - 1) * n_assets + a];
                let p1 = closes[t * n_assets + a];
                if p0.is_finite() && p0 > 0.0 && p1.is_finite() && p1 > 0.0 {
                    rets[t * n_assets + a] = p1 / p0 - 1.0;
                }
            }
        }
        Some(rets)
    } else {
        None
    };

    Ok((lagged_map, returns_plane))
}

#[allow(
    clippy::too_many_arguments,
    reason = "single-date research optimizer context preparation and solver dispatch carry full constraint planes"
)]
pub(super) fn prepare_opt_context(
    lab: &mut AlfarsLab,
    signal: &ResearchSignalInput,
    spec: &ResearchOptSpec,
    extras: &ResearchOptExtras,
    cutoff: Timestamp,
    max_bytes: u64,
    max_threads: Option<usize>,
) -> Result<PreparedOptContext, LabError> {
    let dates = &signal.dates;
    let instruments = &signal.instruments;
    let n_dates = dates.len();
    let n_assets = instruments.len();

    let mut candidate_exprs: Vec<&str> = Vec::new();
    if extras.mask_plane.is_none()
        && let Some(ref e) = spec.mask_expr
    {
        candidate_exprs.push(e.as_str());
    }
    if extras.max_weight_plane.is_none()
        && let Some(ref e) = spec.max_weight_expr
    {
        candidate_exprs.push(e.as_str());
    }
    if extras.min_weight_plane.is_none()
        && let Some(ref e) = spec.min_weight_expr
    {
        candidate_exprs.push(e.as_str());
    }
    if extras.adv_plane.is_none()
        && let Some(ref e) = spec.adv_expr
    {
        candidate_exprs.push(e.as_str());
    }
    if spec.group_map.is_none()
        && let Some(ref e) = spec.group_field
    {
        candidate_exprs.push(e.as_str());
    }
    for e in &spec.style_exprs {
        candidate_exprs.push(e.as_str());
    }
    if extras.benchmark_plane.is_none()
        && let Some(ref e) = spec.benchmark_expr
        && e.trim() != "equal_weight"
    {
        candidate_exprs.push(e.as_str());
    }
    if extras.risk_budgets_plane.is_none()
        && let Some(RiskBudgetsSpec::Field(ref e)) = spec.risk_budgets
    {
        candidate_exprs.push(e.as_str());
    }
    if extras.target_sum_plane.is_none()
        && let Some(ref e) = spec.target_sum_expr
    {
        candidate_exprs.push(e.as_str());
    }
    if extras.gross_limit_plane.is_none()
        && let Some(ref e) = spec.gross_limit_expr
    {
        candidate_exprs.push(e.as_str());
    }

    let need_returns = spec.covariance != ResearchCovModel::None
        || spec.rebalance_every > 1
        || spec.drift_band.is_some()
        || spec.max_hold_days.is_some();
    let (mut preloaded, preloaded_rets) = preload_bare_lagged_fields(
        lab,
        dates,
        instruments,
        &signal.symbols,
        &candidate_exprs,
        need_returns,
        cutoff,
        max_bytes,
        max_threads,
    )?;

    let mut resolve_expr_plane = |lab: &mut AlfarsLab, expr: &str| -> Result<Vec<f64>, LabError> {
        if let Some(p) = preloaded.remove(expr) {
            Ok(p)
        } else {
            eval_lagged_expr_aligned(lab, dates, instruments, expr, max_bytes, max_threads)
        }
    };

    let mask = if let Some(ref mp) = extras.mask_plane {
        let aligned = align_lagged_plane(mp, dates, instruments, "mask")?;
        Some(
            aligned
                .into_iter()
                .map(|v| v.is_finite() && v > 0.0)
                .collect(),
        )
    } else if let Some(ref expr) = spec.mask_expr {
        let lagged = resolve_expr_plane(lab, expr)?;
        Some(
            lagged
                .into_iter()
                .map(|v| v.is_finite() && v != 0.0)
                .collect(),
        )
    } else {
        None
    };

    let max_w_plane = if let Some(ref p) = extras.max_weight_plane {
        Some(align_lagged_plane(p, dates, instruments, "max_weight")?)
    } else if let Some(ref expr) = spec.max_weight_expr {
        Some(resolve_expr_plane(lab, expr)?)
    } else {
        None
    };

    let min_w_plane = if let Some(ref p) = extras.min_weight_plane {
        Some(align_lagged_plane(p, dates, instruments, "min_weight")?)
    } else if let Some(ref expr) = spec.min_weight_expr {
        Some(resolve_expr_plane(lab, expr)?)
    } else {
        None
    };

    let adv_plane = if let Some(ref p) = extras.adv_plane {
        Some(align_lagged_plane(p, dates, instruments, "adv")?)
    } else if let Some(ref expr) = spec.adv_expr {
        Some(resolve_expr_plane(lab, expr)?)
    } else {
        None
    };

    let (group_plane, group_static) = if let Some(ref gmap) = spec.group_map {
        let static_ids: Vec<i64> = signal
            .symbols
            .iter()
            .map(|sym| *gmap.get(sym).unwrap_or(&-1))
            .collect();
        (None, Some(static_ids))
    } else if let Some(ref gfield) = spec.group_field {
        let lagged = resolve_expr_plane(lab, gfield)?;
        let ids: Vec<i64> = lagged
            .into_iter()
            .map(|v| if v.is_finite() { v.round() as i64 } else { -1 })
            .collect();
        (Some(ids), None)
    } else {
        (None, None)
    };

    let mut style_planes = Vec::new();
    let style_expr_names = spec.resolved_style_names();
    for (expr, label) in spec.style_exprs.iter().zip(style_expr_names) {
        let lagged = resolve_expr_plane(lab, expr)?;
        style_planes.push((label, lagged));
    }
    for sp in &extras.style_planes {
        let aligned = align_lagged_plane(sp, dates, instruments, "style")?;
        style_planes.push((sp.name.clone(), aligned));
    }

    let style_bounds_vec = if !style_planes.is_empty() && !spec.style_neutral {
        if let Some(ref bmap) = spec.style_bound_map {
            let mut v = Vec::with_capacity(style_planes.len());
            for (name, _) in &style_planes {
                let b = bmap.get(name).copied().ok_or_else(|| {
                    LabError::Internal(format!("style_bounds missing entry for style {name:?}"))
                })?;
                if !b.is_finite() || b < 0.0 {
                    return Err(LabError::Internal(format!(
                        "style_bounds[{name:?}] must be finite >= 0 (got {b})"
                    )));
                }
                v.push(b);
            }
            Some(v)
        } else if let Some(s) = spec.style_bound_scalar {
            if !s.is_finite() || s < 0.0 {
                return Err(LabError::Internal(format!(
                    "style_bounds must be finite >= 0 (got {s})"
                )));
            }
            Some(vec![s; style_planes.len()])
        } else {
            None
        }
    } else {
        None
    };

    let (benchmark_plane, benchmark_equal_weight) = if let Some(ref p) = extras.benchmark_plane {
        (
            Some(align_lagged_plane(
                p,
                dates,
                instruments,
                "benchmark_weights",
            )?),
            false,
        )
    } else if spec.is_equal_weight_benchmark() {
        (None, true)
    } else if let Some(ref expr) = spec.benchmark_expr {
        (Some(resolve_expr_plane(lab, expr)?), false)
    } else if let Some(ref bw) = spec.benchmark_weights {
        if bw.len() != n_assets {
            return Err(LabError::Internal(format!(
                "benchmark_weights length {} != n_assets ({n_assets})",
                bw.len()
            )));
        }
        // AF-057: positional benchmark_weights follow canonical lexicographical symbol order;
        // remap into signal.symbols's internal order when unsorted.
        let aligned_bw = remap_canonical_1d(bw, &signal.symbols);
        let mut flat = Vec::with_capacity(n_dates * n_assets);
        for _ in 0..n_dates {
            flat.extend_from_slice(&aligned_bw);
        }
        (Some(flat), false)
    } else {
        (None, false)
    };

    let (risk_budgets_plane, risk_budgets_static) = if let Some(ref p) = extras.risk_budgets_plane {
        (
            Some(align_lagged_plane(p, dates, instruments, "risk_budgets")?),
            None,
        )
    } else {
        match &spec.risk_budgets {
            Some(RiskBudgetsSpec::Field(expr)) => (Some(resolve_expr_plane(lab, expr)?), None),
            Some(RiskBudgetsSpec::Map(map)) => {
                let static_rb: Vec<f64> = signal
                    .symbols
                    .iter()
                    .map(|sym| map.get(sym).copied().unwrap_or(0.0))
                    .collect();
                (None, Some(static_rb))
            }
            Some(RiskBudgetsSpec::Vector(vec)) => {
                if vec.len() != n_assets {
                    return Err(LabError::Internal(format!(
                        "risk_budgets length {} != n_assets ({n_assets})",
                        vec.len()
                    )));
                }
                (None, Some(remap_canonical_1d(vec, &signal.symbols)))
            }
            Some(
                RiskBudgetsSpec::Equal | RiskBudgetsSpec::EqualGroup | RiskBudgetsSpec::GroupMap(_),
            )
            | None => (None, None),
        }
    };

    let returns_plane = if need_returns {
        if let Some(r) = preloaded_rets {
            Some(r)
        } else {
            load_daily_returns_matrix(lab, dates, instruments, max_bytes, max_threads).ok()
        }
    } else {
        None
    };

    // AF-042: resolve optional time-varying target_sum & gross_limit per signal date.
    let collapse_plane_to_series =
        |plane: &[f64], default_val: f64, label: &str| -> Result<Vec<f64>, LabError> {
            let mut out = Vec::with_capacity(n_dates);
            for t in 0..n_dates {
                let row = &plane[t * n_assets..(t + 1) * n_assets];
                let mut sum = 0.0;
                let mut cnt = 0usize;
                for &v in row {
                    if v.is_finite() {
                        sum += v;
                        cnt += 1;
                    }
                }
                let val = if cnt > 0 {
                    sum / (cnt as f64)
                } else {
                    default_val
                };
                if !val.is_finite() {
                    return Err(LabError::Internal(format!(
                        "BookSpec.{label} evaluated to non-finite value at t={t}"
                    )));
                }
                out.push(val);
            }
            Ok(out)
        };

    let target_sum_default = spec.effective_target_sum();
    let target_sum_by_t = if let Some(ref p) = extras.target_sum_plane {
        let aligned = align_lagged_plane(p, dates, instruments, "target_sum")?;
        Some(collapse_plane_to_series(
            &aligned,
            target_sum_default,
            "target_sum",
        )?)
    } else if let Some(ref expr) = spec.target_sum_expr {
        let lagged = resolve_expr_plane(lab, expr)?;
        Some(collapse_plane_to_series(
            &lagged,
            target_sum_default,
            "target_sum",
        )?)
    } else if let Some(ref series) = spec.target_sum_series {
        if series.len() == n_dates {
            Some(series.clone())
        } else {
            return Err(LabError::Internal(format!(
                "BookSpec.target_sum sequence length {} != signal dates length ({n_dates})",
                series.len()
            )));
        }
    } else if let Some(ref map) = spec.target_sum_by_date {
        let mut out = Vec::with_capacity(n_dates);
        for &d in dates {
            let ds = Date::try_from(d)
                .map(format_ymd)
                .unwrap_or_else(|_| format!("day-{}", d.days()));
            out.push(map.get(&ds).copied().unwrap_or(target_sum_default));
        }
        Some(out)
    } else {
        None
    };

    let gross_limit_default = spec.gross_limit.unwrap_or(2.0);
    let gross_limit_by_t = if let Some(ref p) = extras.gross_limit_plane {
        let aligned = align_lagged_plane(p, dates, instruments, "gross_limit")?;
        Some(collapse_plane_to_series(
            &aligned,
            gross_limit_default,
            "gross_limit",
        )?)
    } else if let Some(ref expr) = spec.gross_limit_expr {
        let lagged = resolve_expr_plane(lab, expr)?;
        Some(collapse_plane_to_series(
            &lagged,
            gross_limit_default,
            "gross_limit",
        )?)
    } else if let Some(ref series) = spec.gross_limit_series {
        if series.len() == n_dates {
            Some(series.clone())
        } else {
            return Err(LabError::Internal(format!(
                "BookSpec.gross_limit sequence length {} != signal dates length ({n_dates})",
                series.len()
            )));
        }
    } else if let Some(ref map) = spec.gross_limit_by_date {
        let mut out = Vec::with_capacity(n_dates);
        for &d in dates {
            let ds = Date::try_from(d)
                .map(format_ymd)
                .unwrap_or_else(|_| format!("day-{}", d.days()));
            out.push(map.get(&ds).copied().unwrap_or(gross_limit_default));
        }
        Some(out)
    } else {
        None
    };

    Ok(PreparedOptContext {
        mask,
        max_w_plane,
        min_w_plane,
        adv_plane,
        group_plane,
        group_static,
        style_planes,
        style_bounds_vec,
        benchmark_plane,
        benchmark_equal_weight,
        risk_budgets_plane,
        risk_budgets_static,
        returns_plane,
        target_sum_by_t,
        gross_limit_by_t,
    })
}

#[inline]
pub(crate) fn remap_canonical_1d(vals: &[f64], symbols: &[String]) -> Vec<f64> {
    let n = vals.len();
    if symbols.len() == n && symbols.windows(2).any(|w| w[0] > w[1]) {
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| symbols[a].cmp(&symbols[b]));
        let mut remapped = vec![0.0_f64; n];
        for (sorted_pos, &internal_idx) in order.iter().enumerate() {
            remapped[internal_idx] = vals[sorted_pos];
        }
        remapped
    } else {
        vals.to_vec()
    }
}

pub(super) struct SingleDateSolveOutput {
    pub(super) weights: Vec<f64>,
    pub(super) status: String,
    pub(super) max_residual: f64,
    pub(super) eligible_mask: Vec<bool>,
}

#[allow(
    clippy::too_many_arguments,
    reason = "single-date research optimizer context preparation and solver dispatch carry full constraint planes"
)]
pub(super) fn solve_single_date(
    t: usize,
    date_label: &str,
    signal: &ResearchSignalInput,
    ctx: &PreparedOptContext,
    spec: &ResearchOptSpec,
    h_prev: &[f64],
    can_buy: Option<&[bool]>,
    can_sell: Option<&[bool]>,
    allow_cov_warmup: bool,
) -> Result<SingleDateSolveOutput, LabError> {
    let n = signal.instruments.len();
    let row_off = t * n;
    let sig_row = signal
        .values
        .get(row_off..row_off + n)
        .ok_or_else(|| LabError::Internal("signal values row out of bounds".into()))?;
    let val_row = signal
        .valid_mask
        .get(row_off..row_off + n)
        .ok_or_else(|| LabError::Internal("signal valid_mask row out of bounds".into()))?;

    let mut elig = vec![false; n];
    let mut any_elig = false;
    for (i, ((e_slot, &sig_i), &val_i)) in elig
        .iter_mut()
        .zip(sig_row)
        .zip(val_row)
        .enumerate()
        .take(n)
    {
        let mask_ok = ctx
            .mask
            .as_ref()
            .is_none_or(|m| m.get(row_off + i).copied().unwrap_or(false));
        if mask_ok && val_i && sig_i.is_finite() {
            *e_slot = true;
            any_elig = true;
        }
    }
    if !any_elig {
        return Ok(SingleDateSolveOutput {
            weights: h_prev.to_vec(),
            status: "skipped_no_signal".into(),
            max_residual: 0.0,
            eligible_mask: elig,
        });
    }

    let eff_min_obs = spec.cov_min_obs.max(2);
    let cov_win_end = t;
    let cov_win_start = t.saturating_sub(spec.cov_lookback).max(1).min(cov_win_end);

    // AF-115 / AF-144: enforce per-asset `obs_i >= cov_min_obs` (and >= 2) strictly over `< t`
    // without zero-filling missing / unlisted returns.
    let obs_counts: Option<Vec<usize>> = if spec.covariance != ResearchCovModel::None {
        let Some(rets) = ctx.returns_plane.as_ref() else {
            if allow_cov_warmup {
                return Ok(SingleDateSolveOutput {
                    weights: h_prev.to_vec(),
                    status: "warmup_cov".into(),
                    max_residual: 0.0,
                    eligible_mask: elig,
                });
            }
            return Err(LabError::Internal(
                "covariance estimation requires returns plane".into(),
            ));
        };
        let counts = count_finite_returns_in_window(rets, n, cov_win_start..cov_win_end);
        for (e, &cnt) in elig.iter_mut().zip(&counts) {
            if cnt < eff_min_obs {
                *e = false;
            }
        }
        if !elig.iter().any(|&e| e) {
            if allow_cov_warmup {
                return Ok(SingleDateSolveOutput {
                    weights: h_prev.to_vec(),
                    status: "warmup_cov".into(),
                    max_residual: 0.0,
                    eligible_mask: elig,
                });
            }
            return Err(LabError::Internal(format!(
                "covariance on {date_label}: no eligible assets have >= {eff_min_obs} prior return observations"
            )));
        }
        Some(counts)
    } else {
        None
    };

    let default_min_w = spec.min_weight.unwrap_or(match spec.mode {
        PortfolioMode::LongOnly => 0.0,
        PortfolioMode::MarketNeutral | PortfolioMode::Signed => -spec.max_weight,
    });
    let max_w_row = ctx
        .max_w_plane
        .as_deref()
        .and_then(|p| p.get(row_off..row_off + n));
    let adv_row = ctx
        .adv_plane
        .as_deref()
        .and_then(|p| p.get(row_off..row_off + n));
    let vol_ubs = effective_max_weights(
        n,
        spec.max_weight,
        max_w_row,
        adv_row,
        spec.aum,
        spec.adv_cap_frac,
    );
    let min_w_row = ctx
        .min_w_plane
        .as_deref()
        .and_then(|p| p.get(row_off..row_off + n));
    let min_ws: Vec<f64> = (0..n)
        .map(|i| {
            min_w_row
                .and_then(|r| r.get(i).copied().filter(|v| v.is_finite()))
                .unwrap_or(default_min_w)
        })
        .collect();

    let target_sum_base = ctx
        .target_sum_by_t
        .as_ref()
        .map(|v| v[t])
        .unwrap_or_else(|| spec.effective_target_sum());
    let eff_gross_limit = ctx
        .gross_limit_by_t
        .as_ref()
        .map(|v| v[t])
        .or(spec.gross_limit);
    let cur_invested: f64 = h_prev.iter().sum();
    let (eff_target_sum, mut eff_max_to, eff_min_pos) =
        if spec.mode == PortfolioMode::LongOnly && spec.ramp_daily_deploy < target_sum_base {
            let tgt = target_sum_base.min(cur_invested + spec.ramp_daily_deploy);
            let max_to = if cur_invested < target_sum_base - 0.01 {
                None
            } else {
                spec.max_turnover_1way
            };
            let min_pos = if tgt >= target_sum_base - 0.01 {
                spec.min_pos_weight
            } else {
                0.0
            };
            (tgt, max_to, min_pos)
        } else {
            (target_sum_base, spec.max_turnover_1way, spec.min_pos_weight)
        };

    // AF-127: ERC / Risk Budgeting solver path over eligible assets with valid covariance history.
    if matches!(
        spec.solver,
        ResearchOptSolver::Erc | ResearchOptSolver::RiskBudget
    ) {
        let mut pinned_weights = vec![0.0_f64; n];
        let mut pinned_sum = 0.0_f64;
        let mut elig_idx = Vec::new();
        for i in 0..n {
            if elig[i] {
                elig_idx.push(i);
            } else if h_prev[i].abs() > 1e-9 {
                let w_pin = pinned_disqualified_weight(
                    spec.mode,
                    spec.disqualified_policy,
                    AssetBoxInputs {
                        h_prev: h_prev[i],
                        min_weight: min_ws[i],
                        max_weight: vol_ubs[i],
                        can_buy: can_buy.is_none_or(|v| v[i]),
                        can_sell: can_sell.is_none_or(|v| v[i]),
                    },
                );
                pinned_weights[i] = w_pin;
                pinned_sum += w_pin;
            }
        }
        let n_elig = elig_idx.len();
        if n_elig == 0 {
            return Ok(SingleDateSolveOutput {
                weights: pinned_weights,
                status: "skipped_empty".into(),
                max_residual: 0.0,
                eligible_mask: elig,
            });
        }
        let rets = ctx.returns_plane.as_ref().ok_or_else(|| {
            LabError::Internal("ERC/RiskBudget covariance requires returns plane".into())
        })?;
        let cov_out = match spec
            .covariance
            .to_masked_method(spec.cov_halflife, spec.cov_diag_shrink)
        {
            None => MaskedCovarianceEstimate::Warmup("covariance model is none".into()),
            Some(method) => estimate_masked_covariance(
                method,
                rets,
                n,
                cov_win_start..cov_win_end,
                &elig_idx,
                eff_min_obs,
            )
            .map_err(|e| LabError::Internal(format!("ERC/RiskBudget cov: {e}")))?,
        };
        let cov_dense = match cov_out {
            MaskedCovarianceEstimate::Warmup(msg) => {
                if allow_cov_warmup {
                    return Ok(SingleDateSolveOutput {
                        weights: h_prev.to_vec(),
                        status: "warmup_cov".into(),
                        max_residual: 0.0,
                        eligible_mask: elig,
                    });
                }
                return Err(LabError::Internal(format!(
                    "ERC/RiskBudget covariance on {date_label}: {msg}"
                )));
            }
            est => expand_to_dense(est, n_elig)
                .map_err(|e| LabError::Internal(format!("ERC/RiskBudget cov expand: {e}")))?,
        };
        let budgets: Vec<f64> = if spec.solver == ResearchOptSolver::Erc {
            vec![1.0 / (n_elig as f64); n_elig]
        } else if let Some(ref plane) = ctx.risk_budgets_plane {
            elig_idx
                .iter()
                .map(|&i| plane.get(row_off + i).copied().unwrap_or(0.0))
                .collect()
        } else if let Some(ref st) = ctx.risk_budgets_static {
            elig_idx
                .iter()
                .map(|&i| st.get(i).copied().unwrap_or(0.0))
                .collect()
        } else if let Some(rb @ (RiskBudgetsSpec::EqualGroup | RiskBudgetsSpec::GroupMap(_))) =
            spec.risk_budgets.as_ref()
        {
            let gids_slice: &[i64] = if let Some(ref gs) = ctx.group_static {
                gs.as_slice()
            } else if let Some(ref gp) = ctx.group_plane {
                gp.get(row_off..row_off + n).unwrap_or(&[])
            } else {
                return Err(LabError::Internal(
                    "risk_budgets='equal_group' / group_risk_budgets requires group= to be specified"
                        .into(),
                ));
            };
            let labels_row = group_labels_row_from_ids(
                gids_slice,
                spec.group_labels.as_ref(),
                spec.group_map.as_ref(),
            );
            let group_spec = match rb {
                RiskBudgetsSpec::EqualGroup => GroupRiskBudgetSpec::EqualGroup,
                RiskBudgetsSpec::GroupMap(map) => GroupRiskBudgetSpec::GroupMap(map),
                _ => {
                    return Err(LabError::Internal(
                        "resolve_group_risk_budgets requires EqualGroup or GroupMap".into(),
                    ));
                }
            };
            resolve_group_risk_budgets(group_spec, &elig_idx, &labels_row)
                .map_err(|e| LabError::Internal(e.to_string()))?
        } else {
            vec![1.0 / (n_elig as f64); n_elig]
        };
        let rb_target_sum = (eff_target_sum - pinned_sum).max(0.0);
        let sol = solve_risk_budget(
            &cov_dense,
            n_elig,
            &budgets,
            rb_target_sum,
            spec.solver_tol,
            spec.solver_max_iter,
        )
        .map_err(|e| {
            LabError::Internal(format!(
                "{} solve failed on {date_label}: {e}",
                spec.solver.as_str()
            ))
        })?;
        let mut full = pinned_weights;
        for (&i, &w) in elig_idx.iter().zip(&sol.weights) {
            if let Some(slot) = full.get_mut(i) {
                *slot = w;
            }
        }
        let status = if sol.converged {
            "solved".to_string()
        } else {
            "almost_solved".to_string()
        };
        return Ok(SingleDateSolveOutput {
            weights: full,
            status,
            max_residual: sol.max_budget_error,
            eligible_mask: elig,
        });
    }

    // Separate held assets that lack `cov_min_obs` returns into pinned weights (respecting
    // `disqualified_policy` and `can_sell`) so every asset passed into the covariance matrix
    // satisfies `obs_i >= cov_min_obs`.
    let alpha_full = transform_alpha(sig_row, &elig, spec.alpha_transform);
    let PreparedSection {
        act_idx,
        alpha_act,
        hp_act,
        lb_act,
        ub_act,
        pinned_weights,
        pinned_sum,
        pinned_gross,
        pinned_l1_delta,
    } = prepare_section(&SectionPrepInput {
        mode: spec.mode,
        disqualified_policy: spec.disqualified_policy,
        alpha: &alpha_full,
        eligible: &elig,
        h_prev,
        min_weights: &min_ws,
        max_weights: &vol_ubs,
        can_buy,
        can_sell,
        obs_counts: obs_counts.as_deref(),
        min_cov_obs: eff_min_obs,
        eligible_only_active: false,
    })
    .map_err(|e| LabError::Internal(e.to_string()))?;
    if act_idx.is_empty() {
        return Ok(SingleDateSolveOutput {
            weights: pinned_weights,
            status: "skipped_empty".into(),
            max_residual: 0.0,
            eligible_mask: elig,
        });
    }
    let m = act_idx.len();

    let group_act: Option<Vec<i64>> = if let Some(ref gs) = ctx.group_static {
        Some(
            act_idx
                .iter()
                .map(|&i| gs.get(i).copied().unwrap_or(-1))
                .collect(),
        )
    } else {
        ctx.group_plane.as_ref().map(|gp| {
            act_idx
                .iter()
                .map(|&i| gp.get(row_off + i).copied().unwrap_or(-1))
                .collect()
        })
    };

    let enforce_target_sum = match spec.mode {
        PortfolioMode::LongOnly | PortfolioMode::MarketNeutral => true,
        PortfolioMode::Signed => ctx.target_sum_by_t.is_some() || spec.has_explicit_target_sum(),
    };
    let eff_target_sum_sub = eff_target_sum - pinned_sum;
    let eff_gross_limit_sub = eff_gross_limit.map(|g| (g - pinned_gross).max(0.0));
    let eff_net_bounds_sub = if enforce_target_sum {
        None
    } else {
        spec.net_bounds
            .map(|(lo, hi)| (lo - pinned_sum, hi - pinned_sum))
    };
    if pinned_l1_delta > 0.0 {
        eff_max_to = eff_max_to.map(|cap| (cap - 0.5 * pinned_l1_delta).max(0.0));
    }

    // Initial deployment from all-cash (or mandatory exposure/box shift from AF-042 / AF-049)
    // cannot mathematically satisfy a steady-state max_turnover_1way cap strictly smaller than
    // the unavoidable box-clamp + net-exposure change; relax only the unavoidable minimum so
    // Clarabel QP never trips PrimalInfeasible on day 0 or cash re-entry.
    let min_feasible_to = if eff_max_to.is_some() {
        min_feasible_turnover(
            &hp_act,
            &lb_act,
            &ub_act,
            enforce_target_sum.then_some(eff_target_sum_sub),
            eff_net_bounds_sub,
        )
    } else {
        0.0
    };
    eff_max_to = adjust_turnover_cap_for_feasibility(
        spec.mode,
        cur_invested,
        eff_target_sum,
        eff_max_to,
        min_feasible_to,
    );

    let (w_act, status, max_res) = match spec.solver {
        ResearchOptSolver::Kkt => {
            let w = solve_kkt_section(
                &alpha_act,
                &hp_act,
                &lb_act,
                &ub_act,
                group_act.as_deref(),
                &KktSolveParams {
                    gamma: spec.gamma,
                    lam_tc: spec.turnover_l1,
                    max_group_weight: spec.max_group_weight,
                    max_turnover_1way: eff_max_to,
                    min_pos_weight: eff_min_pos,
                    target_sum: eff_target_sum_sub,
                },
            )
            .map_err(|e| LabError::Internal(format!("KKT solve failed on {date_label}: {e}")))?;

            let mut res = (w.iter().sum::<f64>() - eff_target_sum_sub).abs();
            for k in 0..m {
                res = res.max((lb_act[k] - w[k]).max(0.0));
                res = res.max((w[k] - ub_act[k]).max(0.0));
            }
            (w, "solved".to_string(), res)
        }
        ResearchOptSolver::Qp => {
            // Assemble strictly prior trailing return matrix (rows < t, i.e., <= dates[t - 1]).
            // Prefer exact low-rank factorization (`Sigma = diag(d) + B^T B`) when complete-case
            // and `k < m / 2`, reducing Clarabel QDLDL KKT factorization from O(N^3) to O(N * K^2).
            let cov_est = match spec
                .covariance
                .to_masked_method(spec.cov_halflife, spec.cov_diag_shrink)
            {
                None => None,
                Some(method) => {
                    let rets = ctx.returns_plane.as_ref().ok_or_else(|| {
                        LabError::Internal("QP covariance requires returns plane".into())
                    })?;
                    match estimate_masked_covariance_factorized(
                        method,
                        rets,
                        n,
                        cov_win_start..cov_win_end,
                        &act_idx,
                        eff_min_obs,
                    )
                    .map_err(|e| LabError::Internal(format!("QP cov: {e}")))?
                    {
                        MaskedCovarianceEstimate::Warmup(msg) => {
                            if allow_cov_warmup {
                                return Ok(SingleDateSolveOutput {
                                    weights: h_prev.to_vec(),
                                    status: "warmup_cov".into(),
                                    max_residual: 0.0,
                                    eligible_mask: elig,
                                });
                            }
                            return Err(LabError::Internal(format!(
                                "QP covariance on {date_label}: {msg}"
                            )));
                        }
                        est => Some(est),
                    }
                }
            };
            let cov_arg = match cov_est.as_ref() {
                Some(MaskedCovarianceEstimate::Dense(d)) => {
                    ResearchQpCovariance::Dense(d.as_slice())
                }
                Some(MaskedCovarianceEstimate::Diagonal(v)) => {
                    ResearchQpCovariance::Diagonal(v.as_slice())
                }
                Some(MaskedCovarianceEstimate::LowRank(lr)) => ResearchQpCovariance::LowRank {
                    diag: lr.diag.as_slice(),
                    factors_k_by_n: lr.factors_k_by_n.as_slice(),
                    k: lr.n_factors,
                },
                Some(MaskedCovarianceEstimate::Warmup(_)) | None => ResearchQpCovariance::None,
            };

            let n_styles = ctx.style_planes.len();
            let styles_act: Option<Vec<f64>> = if n_styles > 0 {
                let mut mat = Vec::with_capacity(m * n_styles);
                for &i in &act_idx {
                    for (_, sp) in &ctx.style_planes {
                        let v = sp[row_off + i];
                        mat.push(if v.is_finite() { v } else { 0.0 });
                    }
                }
                Some(mat)
            } else {
                None
            };

            let bench_act: Option<Vec<f64>> = if ctx.benchmark_equal_weight {
                let n_elig = act_idx.iter().filter(|&&i| elig[i]).count();
                let w_ew = if n_elig > 0 {
                    1.0 / (n_elig as f64)
                } else {
                    0.0
                };
                Some(
                    act_idx
                        .iter()
                        .map(|&i| if elig[i] { w_ew } else { 0.0 })
                        .collect(),
                )
            } else {
                ctx.benchmark_plane.as_ref().map(|bp| {
                    act_idx
                        .iter()
                        .map(|&i| {
                            let v = bp[row_off + i];
                            if v.is_finite() { v } else { 0.0 }
                        })
                        .collect()
                })
            };
            let eff_active_risk = spec.active_risk.unwrap_or(bench_act.is_some());

            let qp_mode = match spec.mode {
                PortfolioMode::LongOnly => ResearchQpMode::LongOnly,
                PortfolioMode::MarketNeutral | PortfolioMode::Signed => {
                    ResearchQpMode::MarketNeutral
                }
            };

            let sol = solve_research_qp(&ResearchQpProblem {
                mode: qp_mode,
                alpha: &alpha_act,
                h_prev: &hp_act,
                lb: &lb_act,
                ub: &ub_act,
                covariance: cov_arg,
                risk_aversion: spec.risk_aversion,
                regularization_l2: spec.regularization_l2,
                turnover_l1: spec.turnover_l1,
                turnover_l2: spec.turnover_l2,
                max_turnover_1way: eff_max_to,
                min_pos_weight: eff_min_pos,
                target_sum: eff_target_sum_sub,
                gross_limit: eff_gross_limit_sub,
                group_ids: group_act.as_deref(),
                group_neutral: spec.group_neutral,
                max_group_weight: spec.max_group_weight,
                group_active_bound: None,
                styles: styles_act.as_deref(),
                n_styles,
                style_neutral: spec.style_neutral,
                style_bounds: ctx.style_bounds_vec.as_deref(),
                benchmark_weights: bench_act.as_deref(),
                active_risk: eff_active_risk,
                max_active_weight: spec.max_active_weight,
                max_off_benchmark_weight: None,
                max_ex_ante_te: None,
                enforce_target_sum,
                net_bounds: eff_net_bounds_sub,
                solver_tol: spec.solver_tol,
                solver_max_iter: spec.solver_max_iter,
            })
            .map_err(|e| LabError::Internal(format!("QP solve failed on {date_label}: {e}")))?;

            (sol.weights, sol.status, sol.max_constraint_residual)
        }
        ResearchOptSolver::Erc | ResearchOptSolver::RiskBudget => {
            return Err(LabError::Internal(
                "ERC/RiskBudget solver should have been dispatched before QP/KKT path".into(),
            ));
        }
    };

    let mut full = pinned_weights;
    for (&i, &w) in act_idx.iter().zip(&w_act) {
        if let Some(slot) = full.get_mut(i) {
            *slot = w;
        }
    }
    Ok(SingleDateSolveOutput {
        weights: full,
        status,
        max_residual: max_res,
        eligible_mask: elig,
    })
}

pub(super) fn compute_row_group_max(
    w: &[f64],
    t: usize,
    n: usize,
    ctx: &PreparedOptContext,
) -> f64 {
    let mut gsums: BTreeMap<i64, f64> = BTreeMap::new();
    if let Some(ref gs) = ctx.group_static {
        for (i, &wt) in w.iter().enumerate() {
            if wt.abs() > 1e-12 {
                *gsums.entry(gs[i]).or_insert(0.0) += wt;
            }
        }
    } else if let Some(ref gp) = ctx.group_plane {
        let off = t * n;
        for (i, &wt) in w.iter().enumerate() {
            if wt.abs() > 1e-12 {
                *gsums.entry(gp[off + i]).or_insert(0.0) += wt;
            }
        }
    }
    gsums.values().map(|v| v.abs()).fold(0.0_f64, f64::max)
}
