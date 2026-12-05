//! Type-isolated close-of-day live inference engine (`AF-058`, `AF-092`..`AF-095`, `AF-104`).
//!
//! Computes unlagged (`lag_sessions = 0`) bar-`as_of` signals and optional single-step
//! `T+1 Open` target weights strictly from data `<= as_of <= cutoff`, without ever
//! mutating or weakening `FactorValueRecord`'s `lag_sessions == 1` historical backtest
//! invariant.

use std::collections::BTreeMap;

use alfars_book::{
    KktSolveParams, ResearchQpCovariance, ResearchQpMode, ResearchQpProblem, solve_kkt_section,
    solve_research_qp, solve_risk_budget,
};
use alfars_core::time::{Date, Timestamp, TradingDate};
use alfars_strat::{
    FeatureTransformKind, ImputePolicy, OnlineExpertConfig, live_weights_as_of,
    predict_online_live_row, transform_and_impute_cs_row, transform_cs_row_in_place,
};
use serde::{Deserialize, Serialize};

use crate::error::LabError;
use crate::research_opt::{
    DisqualifiedPolicy, MaskedCovOutcome, ResearchCovModel, ResearchOptMode, ResearchOptSolver,
    ResearchOptSpec, RiskBudgetsSpec, compute_masked_covariance, count_finite_returns_in_window,
    expand_cov_to_dense, group_labels_row_from_ids, is_rebalance_day, pinned_disqualified_weight,
    remap_canonical_1d, resolve_group_risk_budgets, resolve_rebalance_anchor_from_dates,
    safe_clamp, transform_alpha,
};
use crate::t2_weights::format_ymd;

/// Refit scheduling policy for `AlfarsLab::predict_live(...)` (`AF-094`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LiveRefitMode {
    /// Pin refit dates to `fit_window[1] + 1 + k * cadence_days` matching `run_pipeline`.
    #[default]
    AnchoredCadence,
    /// Freeze training strictly to `fit_window` (`k = 0`, no periodic refits).
    FixedFitWindow,
    /// Refit on every call up to `as_of - effective_purge`.
    LatestExpanding,
}

impl LiveRefitMode {
    pub fn parse(name: &str) -> Result<Self, LabError> {
        match name {
            "anchored_cadence" => Ok(Self::AnchoredCadence),
            "fixed_fit_window" => Ok(Self::FixedFitWindow),
            "latest_expanding" => Ok(Self::LatestExpanding),
            other => Err(LabError::Internal(format!(
                "unknown refit_mode {other:?}; expected 'anchored_cadence', 'fixed_fit_window', or 'latest_expanding'"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::AnchoredCadence => "anchored_cadence",
            Self::FixedFitWindow => "fixed_fit_window",
            Self::LatestExpanding => "latest_expanding",
        }
    }
}

/// Handling policy for unrecognized symbols passed in `predict_live(current_weights=...)` (`AF-104`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UnknownInitialPolicy {
    /// Fail closed with an error listing unknown symbols (default for live safety).
    #[default]
    Error,
    /// Emit a warning and drop unknown symbols.
    Warn,
    /// Silently ignore unknown symbols.
    Ignore,
}

impl UnknownInitialPolicy {
    pub fn parse(name: &str) -> Result<Self, LabError> {
        match name {
            "error" => Ok(Self::Error),
            "warn" => Ok(Self::Warn),
            "ignore" => Ok(Self::Ignore),
            other => Err(LabError::Internal(format!(
                "unknown unknown_initial_policy {other:?}; expected 'error', 'warn', or 'ignore'"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Error => "error",
            Self::Warn => "warn",
            Self::Ignore => "ignore",
        }
    }
}

/// Single-step live optimizer outcome including cadence status (`AF-092`)
/// and date-`t` eligible asset mask (`AF-154`).
#[derive(Debug, Clone, PartialEq)]
pub struct LiveOptOutcome {
    pub weights: Vec<f64>,
    pub solver_status: String,
    pub is_rebalance_day: bool,
    pub eligible_mask: Vec<bool>,
}

/// Frozen result of `AlfarsLab::predict_live(...)`.
///
/// Tagged `lag_sessions = 0` and `for_execution_session = "next_open"` so it is
/// structurally incompatible with historical same-day `backtest` / `backtest_quantiles`
/// (which reject it with `LookaheadError`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LivePredictionResult {
    pub as_of_date: String,
    pub for_execution_session: String,
    pub lag_sessions: u8,
    pub symbols: Vec<String>,
    pub instruments: Vec<u64>,
    pub signal: Vec<f64>,
    pub target_weights: Option<Vec<f64>>,
    pub solver_status: Option<String>,
    pub is_rebalance_day: Option<bool>,
    pub ref_prices: Option<Vec<f64>>,
    pub universe_flags: BTreeMap<String, Vec<bool>>,
    pub max_weight_caps: Option<Vec<f64>>,
    pub factor_values: BTreeMap<String, Vec<f64>>,
    pub model_scores: BTreeMap<String, Vec<f64>>,
}

/// Apply cross-sectional feature transform (`cs_rank` / `cs_zscore` / `cs_rank_gauss` / `none`)
/// and missing-value imputation (`zero` / `median` / `drop`) to a single unlagged close-of-day row.
///
/// Delegates to the single unified `alfars_strat::transform_and_impute_cs_row` kernel (`AF-095`)
/// so `ddof = 1` and Van der Waerden `cs_rank_gauss` match `research_linear` bit-for-bit.
pub fn transform_live_feature_row(
    vals: &[f64],
    mask: Option<&[bool]>,
    transform: FeatureTransformKind,
    impute: ImputePolicy,
) -> Vec<f64> {
    transform_and_impute_cs_row(vals, mask, transform, impute)
}

/// Score a single unlagged bar-`as_of` cross-section using linear coefficients & intercept.
pub fn score_linear_live_row(
    raw_features: &[Vec<f64>],
    mask: Option<&[bool]>,
    coefficients: &[f64],
    intercept: f64,
    transform: FeatureTransformKind,
    impute: ImputePolicy,
    post_zscore: bool,
) -> Result<Vec<f64>, LabError> {
    let Some(first_feat) = raw_features.first() else {
        return Err(LabError::Internal(
            "predict_live linear scoring: feature count mismatch with coefficients".into(),
        ));
    };
    if raw_features.len() != coefficients.len() {
        return Err(LabError::Internal(
            "predict_live linear scoring: feature count mismatch with coefficients".into(),
        ));
    }
    let n = first_feat.len();
    let transformed: Vec<Vec<f64>> = raw_features
        .iter()
        .map(|f| transform_live_feature_row(f, mask, transform, impute))
        .collect();
    let mut out = vec![f64::NAN; n];
    for (i, out_slot) in out.iter_mut().enumerate().take(n) {
        if !mask.is_none_or(|m| m.get(i).copied().unwrap_or(false)) {
            continue;
        }
        let mut acc = intercept;
        let mut ok = true;
        for (tr_row, &coef) in transformed.iter().zip(coefficients) {
            let v = tr_row.get(i).copied().unwrap_or(f64::NAN);
            if !v.is_finite() {
                ok = false;
                break;
            }
            acc += v * coef;
        }
        if ok && acc.is_finite() {
            *out_slot = acc;
        }
    }
    if post_zscore {
        transform_cs_row_in_place(&mut out, FeatureTransformKind::CsZScore);
    }
    Ok(out)
}

/// Result of single-step causal online-expert live prediction (`AF-132`).
#[derive(Debug, Clone, PartialEq)]
pub struct LiveOnlineExpertOutcome {
    /// Combined cross-sectional score row for `as_of` (length `n_assets`).
    pub scores: Vec<f64>,
    /// Causal PIT expert weights active as of `as_of_idx` (length `n_experts`).
    pub weights: Vec<f64>,
    /// Effective number of experts `1 / sum_k(w_k^2)`.
    pub n_eff: f64,
    /// Number of realized PIT dates applied as updates.
    pub n_updates: usize,
}

/// Compute strictly causal PIT online-expert weights as of `as_of_idx` and score the
/// unlagged bar-`as_of` cross-section via `alfars_strat::live_weights_as_of` and
/// `alfars_strat::predict_online_live_row` (`AF-132`) for `predict_live` and
/// `run_pseudo_prod` parity.
#[allow(clippy::too_many_arguments)]
pub fn score_online_expert_live_row(
    hist_experts: &[&[f64]],
    hist_labels: &[f64],
    hist_mask: Option<&[bool]>,
    n_hist_dates: usize,
    n_assets: usize,
    start_idx: usize,
    as_of_idx: usize,
    live_expert_rows: &[&[f64]],
    live_mask: Option<&[bool]>,
    feature_transform: FeatureTransformKind,
    config: &OnlineExpertConfig,
) -> Result<LiveOnlineExpertOutcome, LabError> {
    if hist_experts.is_empty() || hist_experts.len() != live_expert_rows.len() {
        return Err(LabError::Internal(format!(
            "predict_live online_expert: expert count mismatch (hist={}, live={})",
            hist_experts.len(),
            live_expert_rows.len()
        )));
    }
    if n_assets == 0 || n_hist_dates == 0 {
        return Err(LabError::Internal(
            "predict_live online_expert: n_hist_dates and n_assets must be > 0".into(),
        ));
    }
    let expected_hist = n_hist_dates
        .checked_mul(n_assets)
        .ok_or_else(|| LabError::Internal("predict_live online_expert: shape overflow".into()))?;
    for (k, panel) in hist_experts.iter().enumerate() {
        if panel.len() != expected_hist {
            return Err(LabError::Internal(format!(
                "predict_live online_expert: hist_experts[{k}] length {} != expected {expected_hist}",
                panel.len()
            )));
        }
    }
    for (k, row) in live_expert_rows.iter().enumerate() {
        if row.len() != n_assets {
            return Err(LabError::Internal(format!(
                "predict_live online_expert: live_expert_rows[{k}] length {} != expected {n_assets}",
                row.len()
            )));
        }
    }
    if let Some(m) = hist_mask
        && m.len() != expected_hist
    {
        return Err(LabError::Internal(format!(
            "predict_live online_expert: hist_mask length {} != expected {expected_hist}",
            m.len()
        )));
    }
    if let Some(m) = live_mask
        && m.len() != n_assets
    {
        return Err(LabError::Internal(format!(
            "predict_live online_expert: live_mask length {} != expected {n_assets}",
            m.len()
        )));
    }

    let (weights, n_eff, n_updates, scores) = if feature_transform == FeatureTransformKind::None {
        let (w, ne, nu) = live_weights_as_of(
            hist_experts,
            hist_labels,
            hist_mask,
            n_hist_dates,
            n_assets,
            start_idx,
            as_of_idx,
            config,
        )
        .map_err(LabError::Strat)?;
        let sc = predict_online_live_row(live_expert_rows, &w, live_mask, config.post_zscore)
            .map_err(LabError::Strat)?;
        (w, ne, nu, sc)
    } else {
        let mut transformed_hist: Vec<Vec<f64>> = Vec::with_capacity(hist_experts.len());
        for panel in hist_experts {
            let mut buf = Vec::with_capacity(expected_hist);
            for (t, row) in panel.chunks_exact(n_assets).enumerate().take(n_hist_dates) {
                let off = t * n_assets;
                let row_mask = hist_mask.and_then(|m| m.get(off..off + n_assets));
                let tr = transform_and_impute_cs_row(
                    row,
                    row_mask,
                    feature_transform,
                    ImputePolicy::Drop,
                );
                buf.extend_from_slice(&tr);
            }
            transformed_hist.push(buf);
        }
        let hist_refs: Vec<&[f64]> = transformed_hist.iter().map(Vec::as_slice).collect();
        let (w, ne, nu) = live_weights_as_of(
            &hist_refs,
            hist_labels,
            hist_mask,
            n_hist_dates,
            n_assets,
            start_idx,
            as_of_idx,
            config,
        )
        .map_err(LabError::Strat)?;

        let transformed_live: Vec<Vec<f64>> = live_expert_rows
            .iter()
            .map(|row| {
                transform_and_impute_cs_row(row, live_mask, feature_transform, ImputePolicy::Drop)
            })
            .collect();
        let live_refs: Vec<&[f64]> = transformed_live.iter().map(Vec::as_slice).collect();
        let sc = predict_online_live_row(&live_refs, &w, live_mask, config.post_zscore)
            .map_err(LabError::Strat)?;
        (w, ne, nu, sc)
    };

    Ok(LiveOnlineExpertOutcome {
        scores,
        weights,
        n_eff,
        n_updates,
    })
}

/// Blend multiple unlagged bar-`as_of` signal vectors according to `BlendSpec` method (`AF-093`).
///
/// Uses the exact same cross-sectional transform kernel (`ddof = 1`, `CsRank`, `CsRankGauss`)
/// and renormalization missing-policy as `BlendSpec` / `preview_strat_ext`.
pub fn blend_live_rows(
    rows: &[Vec<f64>],
    method: &str,
    weights: Option<&[f64]>,
    mask: Option<&[bool]>,
) -> Result<Vec<f64>, LabError> {
    let Some(first_row) = rows.first() else {
        return Err(LabError::Internal(
            "predict_live requires at least one factor or model score".into(),
        ));
    };
    let n = first_row.len();
    let k = rows.len();
    let w_eff: Vec<f64> = match weights {
        Some(w) if w.len() == k => w.to_vec(),
        Some(w) => {
            return Err(LabError::Internal(format!(
                "predict_live blend weights length {} != number of signals ({k})",
                w.len()
            )));
        }
        None => vec![1.0 / (k as f64); k],
    };

    let transform = match method {
        "rank_average" | "rank_avg" => Some(FeatureTransformKind::CsRank),
        "zscore_average" | "zscore_avg" | "zscore_weighted" => Some(FeatureTransformKind::CsZScore),
        "rank_gauss_average" | "rank_gauss_avg" => Some(FeatureTransformKind::CsRankGauss),
        "weighted_sum" | "linear" | "equal_weight" | "average" => None,
        other => {
            return Err(LabError::Internal(format!(
                "predict_live: unsupported blend method {other:?}; expected 'equal_weight', 'rank_average', 'zscore_average', or 'rank_gauss_average'"
            )));
        }
    };

    let norm_rows: Vec<Vec<f64>> = match transform {
        Some(t) => rows
            .iter()
            .map(|r| transform_live_feature_row(r, mask, t, ImputePolicy::Drop))
            .collect(),
        None => rows
            .iter()
            .map(|r| {
                r.iter()
                    .enumerate()
                    .map(|(i, &v)| {
                        if mask.is_none_or(|m| m.get(i).copied().unwrap_or(false)) && v.is_finite()
                        {
                            v
                        } else {
                            f64::NAN
                        }
                    })
                    .collect()
            })
            .collect(),
    };

    let mut out = vec![f64::NAN; n];
    for (i, out_slot) in out.iter_mut().enumerate().take(n) {
        if !mask.is_none_or(|m| m.get(i).copied().unwrap_or(false)) {
            continue;
        }
        let mut num = 0.0;
        let mut den = 0.0;
        for (&w_j, r) in w_eff.iter().zip(&norm_rows) {
            let v = r.get(i).copied().unwrap_or(f64::NAN);
            if v.is_finite() {
                num += w_j * v;
                den += w_j.abs();
            }
        }
        if den > 1e-12 {
            *out_slot = if matches!(method, "weighted_sum" | "linear") {
                num
            } else {
                num / den
            };
        }
    }
    Ok(out)
}

/// Evaluate effective per-asset upper weight caps (incorporating dynamic `max_weight` and ADV cap).
pub fn compute_live_max_weight_caps(
    n: usize,
    max_w_row: Option<&[f64]>,
    adv_row: Option<&[f64]>,
    spec: &ResearchOptSpec,
) -> Vec<f64> {
    let mut caps = Vec::with_capacity(n);
    for i in 0..n {
        let max_w_i = max_w_row
            .and_then(|r| {
                let v = r.get(i).copied()?;
                (v.is_finite() && v >= 0.0).then_some(v)
            })
            .unwrap_or(spec.max_weight);
        let vol_ub = if let (Some(adv_r), Some(aum)) = (adv_row, spec.aum) {
            let adv_v = adv_r.get(i).copied().unwrap_or(f64::NAN);
            let adv_eff = if adv_v.is_finite() && adv_v > 0.0 {
                adv_v
            } else {
                500.0
            };
            max_w_i.min((spec.adv_cap_frac * adv_eff) / aum.max(1.0))
        } else {
            max_w_i
        };
        caps.push(vol_ub);
    }
    caps
}

/// Optional per-date live auxiliary rows for full parity with `research_opt`
/// (`AF-115`, `AF-127`, `AF-128`, `AF-129`, `AF-144`).
#[derive(Debug, Clone, Default)]
pub struct LiveOptExtras<'a> {
    /// Optional dynamic benchmark weights row for `as_of` (length `n_assets`).
    pub benchmark_row: Option<&'a [f64]>,
    /// Optional dynamic risk budgets row for `as_of` (length `n_assets`).
    pub risk_budgets_row: Option<&'a [f64]>,
    /// Optional asset symbols aligned with `signal_row` (used for `RiskBudgetsSpec::Map`
    /// and canonical symbol remapping of positional `benchmark_weights` / `risk_budgets`).
    pub symbols: Option<&'a [String]>,
    /// Optional row-major `(n_assets, n_styles)` style exposure matrix for `as_of`.
    pub styles_row_major: Option<&'a [f64]>,
    pub n_styles: usize,
    /// Optional per-style symmetric bounds (length `n_styles`).
    pub style_bounds: Option<&'a [f64]>,
}

/// Solve a single unlagged bar-`as_of` optimization step for `T+1 Open` target weights,
/// honoring `BookSpec.rebalance_every`, `rebalance_anchor`, NaN-preserving covariance
/// (`warmup_cov` parity), active risk / `equal_weight` benchmark, `Signed` mode, and
/// `ERC` / `RiskBudget` (`AF-092`, `AF-115`, `AF-127`, `AF-128`, `AF-129`, `AF-144`).
#[allow(clippy::too_many_arguments)]
pub fn solve_live_opt_step_with_extras(
    as_of_date: &str,
    dates: &[TradingDate],
    as_of_idx: usize,
    signal_row: &[f64],
    mask_row: Option<&[bool]>,
    max_w_row: Option<&[f64]>,
    min_w_row: Option<&[f64]>,
    adv_row: Option<&[f64]>,
    group_ids: Option<&[i64]>,
    target_sum_override: Option<f64>,
    gross_limit_override: Option<f64>,
    returns_history: Option<&[f64]>,
    spec: &ResearchOptSpec,
    current_weights: Option<&[f64]>,
    extras: &LiveOptExtras<'_>,
) -> Result<LiveOptOutcome, LabError> {
    spec.validate_inner(
        extras.benchmark_row.is_some(),
        target_sum_override.is_some(),
        extras.risk_budgets_row.is_some(),
        extras.n_styles > 0,
    )?;
    let n = signal_row.len();
    let h_prev: Vec<f64> = match current_weights {
        Some(w) if w.len() == n => w.to_vec(),
        Some(w) => {
            return Err(LabError::Internal(format!(
                "predict_live current_weights length {} != n_symbols ({n})",
                w.len()
            )));
        }
        None => vec![0.0_f64; n],
    };
    if let Some(br) = extras.benchmark_row
        && br.len() != n
    {
        return Err(LabError::Internal(format!(
            "predict_live benchmark_row length {} != n_symbols ({n})",
            br.len()
        )));
    }
    if let Some(rb) = extras.risk_budgets_row
        && rb.len() != n
    {
        return Err(LabError::Internal(format!(
            "predict_live risk_budgets_row length {} != n_symbols ({n})",
            rb.len()
        )));
    }
    if extras.n_styles > 0 {
        let expected_styles = n.checked_mul(extras.n_styles).ok_or_else(|| {
            LabError::Internal("predict_live styles matrix dimension overflow".into())
        })?;
        match extras.styles_row_major {
            Some(st) if st.len() == expected_styles => {}
            Some(st) => {
                return Err(LabError::Internal(format!(
                    "predict_live styles length {} != n_symbols*n_styles ({expected_styles})",
                    st.len()
                )));
            }
            None => {
                return Err(LabError::Internal(
                    "predict_live styles_row_major missing when n_styles > 0".into(),
                ));
            }
        }
    }

    let vol_ubs = compute_live_max_weight_caps(n, max_w_row, adv_row, spec);
    let anchor_idx = if spec.rebalance_every <= 1 {
        None
    } else {
        resolve_rebalance_anchor_from_dates(dates, spec).or(Some(0))
    };
    // Target execution session is `next_open` immediately following `as_of_idx`.
    let exec_idx = as_of_idx.saturating_add(1);
    let is_reb = is_rebalance_day(exec_idx, anchor_idx, spec);
    let has_holdings = h_prev.iter().any(|w| w.abs() > 1e-9);

    if !is_reb && has_holdings {
        let mut out = h_prev;
        let mut changed = false;
        for (i, (out_slot, &vol_ub)) in out.iter_mut().zip(&vol_ubs).enumerate().take(n) {
            if out_slot.abs() <= 1e-12 {
                continue;
            }
            let mask_ok = mask_row.is_none_or(|m| m.get(i).copied().unwrap_or(false));
            let hard_cap_zero = vol_ub <= 1e-12;
            let force_exit_mask =
                !mask_ok && spec.disqualified_policy == DisqualifiedPolicy::ForceExit;
            if hard_cap_zero || force_exit_mask {
                *out_slot = 0.0;
                changed = true;
            }
        }
        return Ok(LiveOptOutcome {
            weights: out,
            solver_status: if changed {
                "hard_exit_off_cadence".to_string()
            } else {
                "hold_off_cadence".to_string()
            },
            is_rebalance_day: false,
            eligible_mask: vec![false; n],
        });
    }

    let mut elig = vec![false; n];
    let mut any_elig = false;
    for (i, (e_slot, &sig_i)) in elig.iter_mut().zip(signal_row).enumerate().take(n) {
        let m_ok = mask_row.is_none_or(|m| m.get(i).copied().unwrap_or(false));
        if m_ok && sig_i.is_finite() {
            *e_slot = true;
            any_elig = true;
        }
    }
    if !any_elig {
        return Ok(LiveOptOutcome {
            weights: h_prev,
            solver_status: "no_eligible".to_string(),
            is_rebalance_day: is_reb,
            eligible_mask: elig,
        });
    }

    // AF-115 / AF-144: NaN-preserving covariance eligibility check.
    // NEVER silently fall back to `ResearchQpCovariance::None` when returns history is
    // missing or insufficient; emit `"warmup_cov"` consistently with `research_opt.rs`.
    let eff_min_obs = spec.cov_min_obs.max(2);
    let (cov_win_start, cov_win_end, obs_counts): (usize, usize, Option<Vec<usize>>) =
        if spec.covariance != ResearchCovModel::None {
            let Some(rets) = returns_history else {
                return Ok(LiveOptOutcome {
                    weights: h_prev,
                    solver_status: "warmup_cov".to_string(),
                    is_rebalance_day: is_reb,
                    eligible_mask: elig,
                });
            };
            let n_hist = rets.len().checked_div(n).unwrap_or(0);
            let win_end = (as_of_idx + 1).min(n_hist);
            let win_start = win_end.saturating_sub(spec.cov_lookback);
            let counts = count_finite_returns_in_window(rets, n, win_start, win_end);
            for (e, &cnt) in elig.iter_mut().zip(&counts) {
                if cnt < eff_min_obs {
                    *e = false;
                }
            }
            if !elig.iter().any(|&e| e) {
                return Ok(LiveOptOutcome {
                    weights: h_prev,
                    solver_status: "warmup_cov".to_string(),
                    is_rebalance_day: is_reb,
                    eligible_mask: elig,
                });
            }
            (win_start, win_end, Some(counts))
        } else {
            (0, 0, None)
        };

    let default_min_w = spec.min_weight.unwrap_or(match spec.mode {
        ResearchOptMode::LongOnly => 0.0,
        ResearchOptMode::MarketNeutral | ResearchOptMode::Signed => -spec.max_weight,
    });

    let min_w_for = |i: usize| -> f64 {
        min_w_row
            .and_then(|r| r.get(i).copied().filter(|v| v.is_finite()))
            .unwrap_or(default_min_w)
    };

    let target_sum_base = target_sum_override.unwrap_or_else(|| spec.effective_target_sum());
    let eff_gross_limit = gross_limit_override.or(spec.gross_limit);
    let cur_invested: f64 = h_prev.iter().sum();
    let (eff_target_sum, mut eff_max_to, eff_min_pos) =
        if spec.mode == ResearchOptMode::LongOnly && spec.ramp_daily_deploy < target_sum_base {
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

    // AF-127: ERC / Risk Budgeting live solver path (exact parity with `research_opt.rs`).
    if matches!(
        spec.solver,
        ResearchOptSolver::Erc | ResearchOptSolver::RiskBudget
    ) {
        let mut pinned_weights = vec![0.0_f64; n];
        let mut pinned_sum = 0.0_f64;
        let mut elig_idx = Vec::new();
        for (i, (((&is_elig, &hp_i), &ub_i), pin_slot)) in elig
            .iter()
            .zip(&h_prev)
            .zip(&vol_ubs)
            .zip(&mut pinned_weights)
            .enumerate()
            .take(n)
        {
            if is_elig {
                elig_idx.push(i);
            } else if hp_i.abs() > 1e-9 {
                let w_pin = pinned_disqualified_weight(
                    spec.mode,
                    spec.disqualified_policy,
                    hp_i,
                    min_w_for(i),
                    ub_i,
                    true,
                    true,
                );
                *pin_slot = w_pin;
                pinned_sum += w_pin;
            }
        }
        let n_elig = elig_idx.len();
        if n_elig == 0 {
            return Ok(LiveOptOutcome {
                weights: pinned_weights,
                solver_status: "empty".to_string(),
                is_rebalance_day: is_reb,
                eligible_mask: elig,
            });
        }
        let Some(rets) = returns_history else {
            return Ok(LiveOptOutcome {
                weights: h_prev,
                solver_status: "warmup_cov".to_string(),
                is_rebalance_day: is_reb,
                eligible_mask: elig,
            });
        };
        let cov_out = compute_masked_covariance(
            spec.covariance,
            rets,
            n,
            cov_win_start,
            cov_win_end,
            &elig_idx,
            eff_min_obs,
            spec.cov_halflife,
            spec.cov_diag_shrink,
        )?;
        let cov_dense = match expand_cov_to_dense(cov_out, n_elig) {
            Ok(d) => d,
            Err(_) => {
                return Ok(LiveOptOutcome {
                    weights: h_prev,
                    solver_status: "warmup_cov".to_string(),
                    is_rebalance_day: is_reb,
                    eligible_mask: elig,
                });
            }
        };
        let budgets: Vec<f64> = if spec.solver == ResearchOptSolver::Erc {
            vec![1.0 / (n_elig as f64); n_elig]
        } else if let Some(row) = extras.risk_budgets_row {
            elig_idx
                .iter()
                .map(|&i| row.get(i).copied().unwrap_or(0.0))
                .collect()
        } else {
            match &spec.risk_budgets {
                Some(RiskBudgetsSpec::Vector(v)) => {
                    if v.len() != n {
                        return Err(LabError::Internal(format!(
                            "predict_live risk_budgets length {} != n_symbols ({n})",
                            v.len()
                        )));
                    }
                    let aligned = match extras.symbols {
                        Some(syms) => remap_canonical_1d(v, syms),
                        None => v.clone(),
                    };
                    elig_idx
                        .iter()
                        .map(|&i| aligned.get(i).copied().unwrap_or(0.0))
                        .collect()
                }
                Some(RiskBudgetsSpec::Map(map)) => {
                    let syms = extras.symbols.ok_or_else(|| {
                        LabError::Internal(
                            "predict_live RiskBudgetsSpec::Map requires extras.symbols".into(),
                        )
                    })?;
                    if syms.len() != n {
                        return Err(LabError::Internal(format!(
                            "predict_live extras.symbols length {} != n_symbols ({n})",
                            syms.len()
                        )));
                    }
                    elig_idx
                        .iter()
                        .map(|&i| syms.get(i).and_then(|s| map.get(s)).copied().unwrap_or(0.0))
                        .collect()
                }
                Some(rb @ (RiskBudgetsSpec::EqualGroup | RiskBudgetsSpec::GroupMap(_))) => {
                    let owned_gids: Vec<i64>;
                    let gids_slice: &[i64] = if let Some(g) = group_ids {
                        if g.len() != n {
                            return Err(LabError::Internal(format!(
                                "predict_live group_ids length {} != n_symbols ({n})",
                                g.len()
                            )));
                        }
                        g
                    } else if let (Some(gm), Some(syms)) = (&spec.group_map, extras.symbols) {
                        if syms.len() != n {
                            return Err(LabError::Internal(format!(
                                "predict_live extras.symbols length {} != n_symbols ({n})",
                                syms.len()
                            )));
                        }
                        owned_gids = syms.iter().map(|s| *gm.get(s).unwrap_or(&-1)).collect();
                        owned_gids.as_slice()
                    } else {
                        return Err(LabError::Internal(
                            "predict_live risk_budgets='equal_group' / group_risk_budgets requires group_ids"
                                .into(),
                        ));
                    };
                    let labels_row = group_labels_row_from_ids(
                        gids_slice,
                        spec.group_labels.as_ref(),
                        spec.group_map.as_ref(),
                    );
                    resolve_group_risk_budgets(rb, &elig_idx, &labels_row)?
                }
                Some(RiskBudgetsSpec::Field(_)) => {
                    return Err(LabError::Internal(
                        "predict_live RiskBudgetsSpec::Field requires extras.risk_budgets_row"
                            .into(),
                    ));
                }
                Some(RiskBudgetsSpec::Equal) | None => vec![1.0 / (n_elig as f64); n_elig],
            }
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
                "predict_live {} solve failed on {as_of_date}: {e}",
                spec.solver.as_str()
            ))
        })?;
        let mut full = pinned_weights;
        for (&i, &w) in elig_idx.iter().zip(&sol.weights) {
            if let Some(slot) = full.get_mut(i) {
                *slot = w;
            }
        }
        return Ok(LiveOptOutcome {
            weights: full,
            solver_status: if sol.converged {
                "solved".to_string()
            } else {
                "almost_solved".to_string()
            },
            is_rebalance_day: is_reb,
            eligible_mask: elig,
        });
    }

    let mut pinned_weights = vec![0.0_f64; n];
    let mut pinned_sum = 0.0_f64;
    let mut pinned_gross = 0.0_f64;
    let mut pinned_l1_delta = 0.0_f64;
    let mut act_idx = Vec::new();
    for (i, (((&is_elig, &hp_i), &ub_i), pin_slot)) in elig
        .iter()
        .zip(&h_prev)
        .zip(&vol_ubs)
        .zip(&mut pinned_weights)
        .enumerate()
        .take(n)
    {
        if is_elig {
            act_idx.push(i);
        } else if hp_i.abs() > 1e-9 {
            let has_cov_obs = obs_counts
                .as_ref()
                .is_none_or(|counts| counts.get(i).copied().unwrap_or(0) >= eff_min_obs);
            if has_cov_obs {
                act_idx.push(i);
            } else {
                let w_pin = pinned_disqualified_weight(
                    spec.mode,
                    spec.disqualified_policy,
                    hp_i,
                    min_w_for(i),
                    ub_i,
                    true,
                    true,
                );
                *pin_slot = w_pin;
                pinned_sum += w_pin;
                pinned_gross += w_pin.abs();
                pinned_l1_delta += (w_pin - hp_i).abs();
            }
        }
    }
    if act_idx.is_empty() {
        return Ok(LiveOptOutcome {
            weights: pinned_weights,
            solver_status: "empty".to_string(),
            is_rebalance_day: is_reb,
            eligible_mask: elig,
        });
    }
    let alpha_full = transform_alpha(signal_row, &elig, spec.alpha_transform);

    let m = act_idx.len();
    let mut alpha_act = Vec::with_capacity(m);
    let mut hp_act = Vec::with_capacity(m);
    let mut lb_act = Vec::with_capacity(m);
    let mut ub_act = Vec::with_capacity(m);

    for &i in &act_idx {
        let hp = h_prev.get(i).copied().unwrap_or(0.0);
        let vol_ub = vol_ubs.get(i).copied().unwrap_or(0.0);
        let min_w_i = min_w_for(i);
        let is_elig = elig.get(i).copied().unwrap_or(false);
        let (lo, hi) = match spec.mode {
            ResearchOptMode::LongOnly => {
                if !is_elig {
                    match spec.disqualified_policy {
                        DisqualifiedPolicy::ForceExit => (0.0, 0.0),
                        DisqualifiedPolicy::Hold => {
                            if vol_ub <= 1e-12 {
                                (0.0, 0.0)
                            } else {
                                let hi_i = hp.min(vol_ub).max(0.0);
                                let lo_i = min_w_i.max(0.0).min(hi_i);
                                (lo_i, hi_i)
                            }
                        }
                    }
                } else {
                    let lo_i = min_w_i.max(0.0);
                    let hi_i = vol_ub.max(lo_i);
                    (lo_i, hi_i)
                }
            }
            ResearchOptMode::MarketNeutral | ResearchOptMode::Signed => {
                if is_elig {
                    (min_w_i, vol_ub)
                } else {
                    match spec.disqualified_policy {
                        DisqualifiedPolicy::ForceExit => (0.0, 0.0),
                        DisqualifiedPolicy::Hold => {
                            let clamped = safe_clamp(hp, min_w_i, vol_ub);
                            if clamped >= 0.0 {
                                (0.0_f64.max(min_w_i).min(clamped), clamped)
                            } else {
                                (clamped, 0.0_f64.min(vol_ub).max(clamped))
                            }
                        }
                    }
                }
            }
        };
        alpha_act.push(alpha_full.get(i).copied().unwrap_or(0.0));
        hp_act.push(hp);
        lb_act.push(lo);
        ub_act.push(hi);
    }

    let group_act: Option<Vec<i64>> = group_ids.map(|g| {
        act_idx
            .iter()
            .map(|&i| g.get(i).copied().unwrap_or(0))
            .collect()
    });
    let enforce_target_sum = match spec.mode {
        ResearchOptMode::LongOnly | ResearchOptMode::MarketNeutral => true,
        ResearchOptMode::Signed => spec.has_explicit_target_sum() || target_sum_override.is_some(),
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

    // Match `research_opt.rs` cold-start & unavoidable box-clamp turnover relaxation.
    if spec.mode == ResearchOptMode::LongOnly && cur_invested <= 1e-9 && eff_target_sum > 1e-9 {
        eff_max_to = None;
    } else if let Some(cap) = eff_max_to {
        let mut l1_clamp = 0.0_f64;
        let mut sum_clamped = 0.0_f64;
        for ((&hp_k, &lb_k), &ub_k) in hp_act.iter().zip(&lb_act).zip(&ub_act) {
            let clamped = safe_clamp(hp_k, lb_k, ub_k);
            l1_clamp += (clamped - hp_k).abs();
            sum_clamped += clamped;
        }
        let net_shift = if enforce_target_sum {
            (eff_target_sum_sub - sum_clamped).abs()
        } else if let Some((lo, hi)) = eff_net_bounds_sub {
            if sum_clamped < lo {
                lo - sum_clamped
            } else if sum_clamped > hi {
                sum_clamped - hi
            } else {
                0.0
            }
        } else {
            0.0
        };
        let min_feasible_to = 0.5 * (l1_clamp + net_shift);
        if min_feasible_to > cap {
            eff_max_to = Some(min_feasible_to + 1e-4);
        }
    }

    let (w_act, status) = match spec.solver {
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
            .map_err(|e| {
                LabError::Internal(format!(
                    "predict_live KKT solve failed on {as_of_date}: {e}"
                ))
            })?;
            (w, "solved".to_string())
        }
        ResearchOptSolver::Qp => {
            let (cov_diag, cov_dense) = match spec.covariance {
                ResearchCovModel::None => (None, None),
                ResearchCovModel::Diagonal
                | ResearchCovModel::LedoitWolf
                | ResearchCovModel::Sample
                | ResearchCovModel::Ewma => {
                    let Some(rets) = returns_history else {
                        return Ok(LiveOptOutcome {
                            weights: h_prev,
                            solver_status: "warmup_cov".to_string(),
                            is_rebalance_day: is_reb,
                            eligible_mask: elig,
                        });
                    };
                    match compute_masked_covariance(
                        spec.covariance,
                        rets,
                        n,
                        cov_win_start,
                        cov_win_end,
                        &act_idx,
                        eff_min_obs,
                        spec.cov_halflife,
                        spec.cov_diag_shrink,
                    )? {
                        MaskedCovOutcome::WarmupCov(_) => {
                            return Ok(LiveOptOutcome {
                                weights: h_prev,
                                solver_status: "warmup_cov".to_string(),
                                is_rebalance_day: is_reb,
                                eligible_mask: elig,
                            });
                        }
                        MaskedCovOutcome::Diagonal(vars) => (Some(vars), None),
                        MaskedCovOutcome::Dense(sigma) => (None, Some(sigma)),
                    }
                }
            };
            let cov_arg = if let Some(ref d) = cov_dense {
                ResearchQpCovariance::Dense(d.as_slice())
            } else if let Some(ref v) = cov_diag {
                ResearchQpCovariance::Diagonal(v.as_slice())
            } else {
                ResearchQpCovariance::None
            };

            let n_styles = extras.n_styles;
            let styles_act: Option<Vec<f64>> = if n_styles > 0
                && let Some(st) = extras.styles_row_major
            {
                let mut mat = Vec::with_capacity(m * n_styles);
                for &i in &act_idx {
                    let off = i * n_styles;
                    for k in 0..n_styles {
                        let v = st.get(off + k).copied().unwrap_or(0.0);
                        mat.push(if v.is_finite() { v } else { 0.0 });
                    }
                }
                Some(mat)
            } else {
                None
            };

            // AF-128 parity: wire dynamic benchmark row, "equal_weight" sentinel, or static
            // benchmark_weights identically to `research_opt.rs`.
            let bench_act: Option<Vec<f64>> = if let Some(br) = extras.benchmark_row {
                Some(
                    act_idx
                        .iter()
                        .map(|&i| {
                            let v = br.get(i).copied().unwrap_or(0.0);
                            if v.is_finite() { v } else { 0.0 }
                        })
                        .collect(),
                )
            } else if spec.is_equal_weight_benchmark() {
                let n_elig = act_idx
                    .iter()
                    .filter(|&&i| elig.get(i).copied().unwrap_or(false))
                    .count();
                let w_ew = if n_elig > 0 {
                    1.0 / (n_elig as f64)
                } else {
                    0.0
                };
                Some(
                    act_idx
                        .iter()
                        .map(|&i| {
                            if elig.get(i).copied().unwrap_or(false) {
                                w_ew
                            } else {
                                0.0
                            }
                        })
                        .collect(),
                )
            } else if let Some(ref bw) = spec.benchmark_weights {
                if bw.len() != n {
                    return Err(LabError::Internal(format!(
                        "predict_live benchmark_weights length {} != n_symbols ({n})",
                        bw.len()
                    )));
                }
                let aligned_bw = match extras.symbols {
                    Some(syms) => remap_canonical_1d(bw, syms),
                    None => bw.clone(),
                };
                Some(
                    act_idx
                        .iter()
                        .map(|&i| {
                            let v = aligned_bw.get(i).copied().unwrap_or(0.0);
                            if v.is_finite() { v } else { 0.0 }
                        })
                        .collect(),
                )
            } else {
                None
            };
            let eff_active_risk = spec.active_risk.unwrap_or(bench_act.is_some());

            let qp_mode = match spec.mode {
                ResearchOptMode::LongOnly => ResearchQpMode::LongOnly,
                ResearchOptMode::MarketNeutral | ResearchOptMode::Signed => {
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
                styles: styles_act.as_deref(),
                n_styles,
                style_neutral: spec.style_neutral,
                style_bounds: extras.style_bounds,
                benchmark_weights: bench_act.as_deref(),
                active_risk: eff_active_risk,
                max_active_weight: spec.max_active_weight,
                enforce_target_sum,
                net_bounds: eff_net_bounds_sub,
                solver_tol: spec.solver_tol,
                solver_max_iter: spec.solver_max_iter,
            })
            .map_err(|e| {
                LabError::Internal(format!("predict_live QP solve failed on {as_of_date}: {e}"))
            })?;
            (sol.weights, sol.status)
        }
        ResearchOptSolver::Erc | ResearchOptSolver::RiskBudget => {
            return Err(LabError::Internal(
                "predict_live ERC/RiskBudget solver should have been dispatched before QP/KKT path"
                    .into(),
            ));
        }
    };

    let mut full = pinned_weights;
    for (&i, &w) in act_idx.iter().zip(&w_act) {
        if let Some(slot) = full.get_mut(i) {
            *slot = w;
        }
    }
    Ok(LiveOptOutcome {
        weights: full,
        solver_status: status,
        is_rebalance_day: is_reb,
        eligible_mask: elig,
    })
}

/// Solve a single unlagged bar-`as_of` optimization step for `T+1 Open` target weights,
/// honoring `BookSpec.rebalance_every` & `rebalance_anchor` (`AF-092`).
#[allow(clippy::too_many_arguments)]
pub fn solve_live_opt_step_with_cadence(
    as_of_date: &str,
    dates: &[TradingDate],
    as_of_idx: usize,
    signal_row: &[f64],
    mask_row: Option<&[bool]>,
    max_w_row: Option<&[f64]>,
    min_w_row: Option<&[f64]>,
    adv_row: Option<&[f64]>,
    group_ids: Option<&[i64]>,
    target_sum_override: Option<f64>,
    gross_limit_override: Option<f64>,
    returns_history: Option<&[f64]>,
    spec: &ResearchOptSpec,
    current_weights: Option<&[f64]>,
) -> Result<LiveOptOutcome, LabError> {
    solve_live_opt_step_with_extras(
        as_of_date,
        dates,
        as_of_idx,
        signal_row,
        mask_row,
        max_w_row,
        min_w_row,
        adv_row,
        group_ids,
        target_sum_override,
        gross_limit_override,
        returns_history,
        spec,
        current_weights,
        &LiveOptExtras::default(),
    )
}

/// Backward-compatible wrapper around [`solve_live_opt_step_with_cadence`] without cadence dates.
#[allow(clippy::too_many_arguments)]
pub fn solve_live_opt_step(
    as_of_date: &str,
    signal_row: &[f64],
    mask_row: Option<&[bool]>,
    max_w_row: Option<&[f64]>,
    min_w_row: Option<&[f64]>,
    adv_row: Option<&[f64]>,
    group_ids: Option<&[i64]>,
    target_sum_override: Option<f64>,
    gross_limit_override: Option<f64>,
    spec: &ResearchOptSpec,
    current_weights: Option<&[f64]>,
) -> Result<Vec<f64>, LabError> {
    let mut single_spec = spec.clone();
    single_spec.rebalance_every = 1;
    let outcome = solve_live_opt_step_with_cadence(
        as_of_date,
        &[],
        0,
        signal_row,
        mask_row,
        max_w_row,
        min_w_row,
        adv_row,
        group_ids,
        target_sum_override,
        gross_limit_override,
        None,
        &single_spec,
        current_weights,
    )?;
    Ok(outcome.weights)
}

/// Resolve and validate `as_of` date index against `dates` and `cutoff` (`as_of <= cutoff`).
pub fn resolve_live_as_of_index(
    dates: &[TradingDate],
    as_of: Option<Date>,
    cutoff: Option<Timestamp>,
) -> Result<(usize, String), LabError> {
    if dates.is_empty() {
        return Err(LabError::Internal(
            "predict_live: panel has no dates".into(),
        ));
    }
    let cutoff_date = cutoff.map(|ts| {
        let days = ts.micros().saturating_sub(1) / 86_400_000_000;
        Date::from_days(days as u32)
    });
    let idx = match as_of {
        Some(target) => {
            if let Some(c) = cutoff_date
                && target > c
            {
                return Err(LabError::Lookahead {
                    detail: format!(
                        "predict_live as_of={} exceeds lab cutoff={}",
                        format_ymd(target),
                        format_ymd(c)
                    ),
                });
            }
            dates
                .iter()
                .rposition(|d| *d <= TradingDate::from(target))
                .ok_or_else(|| {
                    LabError::Internal(format!(
                        "predict_live: no trading session <= as_of={}",
                        format_ymd(target)
                    ))
                })?
        }
        None => {
            if let Some(c) = cutoff_date {
                dates
                    .iter()
                    .rposition(|d| *d <= TradingDate::from(c))
                    .ok_or_else(|| {
                        LabError::Internal(format!(
                            "predict_live: no trading session <= cutoff={}",
                            format_ymd(c)
                        ))
                    })?
            } else {
                dates.len() - 1
            }
        }
    };
    let as_of_date = dates.get(idx).ok_or_else(|| {
        LabError::Internal("predict_live: resolved as_of index out of bounds".into())
    })?;
    let as_of_civil = Date::try_from(*as_of_date)
        .map_err(|e| LabError::Internal(format!("predict_live: invalid as_of_date: {e}")))?;
    let as_of_str = format_ymd(as_of_civil);
    Ok((idx, as_of_str))
}

/// Canonicalize a `LivePredictionResult` to deterministic lexicographical `symbols` order.
pub fn canonicalize_live_prediction(mut res: LivePredictionResult) -> LivePredictionResult {
    let n = res.symbols.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| res.symbols.get(a).cmp(&res.symbols.get(b)));
    if order.iter().enumerate().all(|(i, &p)| i == p) {
        return res;
    }
    res.symbols = order
        .iter()
        .filter_map(|&i| res.symbols.get(i).cloned())
        .collect();
    res.instruments = order
        .iter()
        .filter_map(|&i| res.instruments.get(i).copied())
        .collect();
    res.signal = order
        .iter()
        .filter_map(|&i| res.signal.get(i).copied())
        .collect();
    if let Some(tw) = res.target_weights {
        res.target_weights = Some(order.iter().filter_map(|&i| tw.get(i).copied()).collect());
    }
    if let Some(rp) = res.ref_prices {
        res.ref_prices = Some(order.iter().filter_map(|&i| rp.get(i).copied()).collect());
    }
    if let Some(caps) = res.max_weight_caps {
        res.max_weight_caps = Some(order.iter().filter_map(|&i| caps.get(i).copied()).collect());
    }
    for flags in res.universe_flags.values_mut() {
        *flags = order
            .iter()
            .filter_map(|&i| flags.get(i).copied())
            .collect();
    }
    for vals in res.factor_values.values_mut() {
        *vals = order.iter().filter_map(|&i| vals.get(i).copied()).collect();
    }
    for vals in res.model_scores.values_mut() {
        *vals = order.iter().filter_map(|&i| vals.get(i).copied()).collect();
    }
    res
}
