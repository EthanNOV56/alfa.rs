//! Private complete-owner evaluation in bounded scalar slices. No slice is a
//! published factor or a Data panel, and no projected PanelVersion is minted.
use std::cell::Cell;
use std::collections::HashMap;

use ndarray::Array2;

use super::{
    EvalCtx, EvalEngine, FactorValue, PreparedEvalRequest, ensure_composed_scalar_missing_reasons,
    ensure_daily_leaves, evaluation_children, positive_window,
};
use crate::ast::Expr;
use crate::checked::CheckedExpr;
use crate::error::FactorError;
use crate::operator::{ConstructionDomain, OperatorRegistry, OperatorSyntax};

#[derive(Clone, Copy, Debug, Default)]
struct Support {
    lookback: usize,
    recursive: bool,
    cross_section: bool,
}

fn unsupported(detail: impl Into<String>) -> FactorError {
    FactorError::ContractViolation {
        detail: format!("scalar partition: {}", detail.into()),
    }
}

// This is a closed dispatch table for the actual kernels, checked against the
// registered construction descriptors. Unknown/new operators are not guessed
// from a prefix. Let traversal follows the evaluator's demanded body edges.
fn supports(
    expression: &CheckedExpr,
    registry: &OperatorRegistry,
) -> Result<HashMap<usize, Support>, FactorError> {
    expression.require_executable(registry)?;
    ensure_daily_leaves(expression.normalized())?;
    let platform = OperatorRegistry::platform();
    let mut result = HashMap::<usize, Support>::new();
    let mut pending = vec![(expression.normalized(), false)];
    while let Some((node, exiting)) = pending.pop() {
        let key = node as *const Expr as usize;
        if result.contains_key(&key) {
            continue;
        }
        if !exiting {
            pending.push((node, true));
            pending.extend(evaluation_children(node).rev().map(|child| (child, false)));
            continue;
        }
        let mut support = Support::default();
        for child in evaluation_children(node) {
            let child = result
                .get(&(child as *const Expr as usize))
                .copied()
                .ok_or_else(|| unsupported("missing child support entry"))?;
            support.lookback = support.lookback.max(child.lookback);
            support.recursive |= child.recursive;
            support.cross_section |= child.cross_section;
        }
        let operator = match node {
            Expr::Literal(_) | Expr::Column(_) | Expr::Let { .. } | Expr::Conditional { .. } => {
                None
            }
            Expr::Unary { op, .. } => Some((op.as_str(), OperatorSyntax::Unary)),
            Expr::Binary { op, .. } => Some((op.as_str(), OperatorSyntax::Binary)),
            Expr::Call { name, .. } => Some((name.as_str(), OperatorSyntax::Call)),
            _ => return Err(unsupported("only daily scalar carriers are supported")),
        };
        if let Some((name, syntax)) = operator {
            let descriptor = registry
                .descriptor(name)
                .ok_or_else(|| unsupported(format!("missing descriptor for {name}")))?;
            if Some(descriptor) != platform.descriptor(name) || descriptor.syntax() != syntax {
                return Err(unsupported(format!(
                    "unrecognized kernel descriptor for {name}"
                )));
            }
            let extra = match name {
                "sma" | "ema" | "ffill" | "ts_ema_var" | "ts_ewm_mean" | "cumsum" | "ts_streak"
                | "ts_cumprod" | "ts_cummax" | "ts_cummin" | "ts_expanding_mean"
                | "ts_expanding_std" | "ts_ema_dynamic" | "ts_ewm_var" | "ts_ewm_std"
                | "ts_ewm_cov" | "ts_ewm_beta" | "ts_ewm_alpha" | "ts_ewm_resid"
                | "volume_clock_vpin" | "resample_calendar" => {
                    support.recursive = true;
                    0
                }
                "returns" => {
                    let Expr::Call { args, .. } = node else {
                        return Err(unsupported("returns requires Call syntax"));
                    };
                    if args.len() > 1 {
                        positive_window(args, 1, name)?
                    } else {
                        1
                    }
                }
                "ts_rsquare" => {
                    let Expr::Call { args, .. } = node else {
                        return Err(unsupported("window kernel requires Call syntax"));
                    };
                    let position = if args.len() >= 3 { 2 } else { 1 };
                    positive_window(args, position, name)? - 1
                }
                "ts_mean"
                | "ts_sum"
                | "ts_count"
                | "ts_std"
                | "ts_max"
                | "ts_min"
                | "ts_rank"
                | "ts_product"
                | "ts_delay"
                | "ts_delta"
                | "ts_decay_linear"
                | "ts_wma"
                | "ts_mad"
                | "ts_argmax"
                | "ts_argmin"
                | "ts_correlation"
                | "ts_cov"
                | "ts_ols_slope"
                | "ts_ols_intercept"
                | "ts_regbeta"
                | "ts_skew"
                | "ts_kurt"
                | "ts_mass_sum"
                | "ts_mass_selected"
                | "ts_quantile"
                | "ts_median"
                | "ts_slope"
                | "ts_resi"
                | "ts_regresi"
                | "ts_regresi2"
                | "ts_regresi3"
                | "ts_regbeta2"
                | "ts_regbeta3"
                | "ts_var"
                | "ts_zscore"
                | "ts_rankcorr"
                | "ts_cond_mean"
                | "ts_cond_sum"
                | "ts_cond_std"
                | "ts_cond_count"
                | "ts_cond_max"
                | "ts_cond_min"
                | "ts_topk_mean"
                | "ts_multi_ols_beta"
                | "ts_multi_ols_resid"
                | "ts_multi_ols_rsquare"
                | "ts_multi_wls_beta"
                | "ts_multi_wls_resid"
                | "ts_multi_wls_rsquare"
                | "ts_poly_coef"
                | "ts_poly_resid"
                | "ts_poly_rsquare"
                | "ts_poly_ols"
                | "ts_arma_resi"
                | "ts_hill"
                | "ts_gpd_gamma"
                | "ts_es"
                | "ts_mdd"
                | "ts_mdd_dur"
                | "ekop_pin_mle" => {
                    let Expr::Call { args, .. } = node else {
                        return Err(unsupported("window kernel requires Call syntax"));
                    };
                    let position = descriptor
                        .arguments()
                        .iter()
                        .position(|arg| {
                            matches!(arg.name(), "w" | "window")
                                && arg.domain() == ConstructionDomain::PositiveWindowLiteral
                        })
                        .ok_or_else(|| unsupported(format!("no static window for {name}")))?;
                    let width = positive_window(args, position, name)?;
                    if matches!(name, "ts_delay" | "ts_delta") {
                        width
                    } else {
                        width - 1
                    }
                }
                "cs_mean_abs_tscorr" | "cs_topk_corr_mean" | "cs_topk_corr_csad" => {
                    let Expr::Call { args, .. } = node else {
                        return Err(unsupported("window kernel requires Call syntax"));
                    };
                    support.cross_section = true;
                    positive_window(args, 1, name)? - 1
                }
                "cs_ols_slope"
                | "cs_ols_intercept"
                | "cs_ols_fitted"
                | "cs_ols_residual"
                | "cs_rank"
                | "cs_rank_pct"
                | "cs_rank_min_percentile"
                | "cs_rank_gauss"
                | "cs_count"
                | "cs_rank_desc"
                | "cs_rank_band"
                | "cs_top_k"
                | "cs_scale"
                | "cs_zscore"
                | "cs_winsor"
                | "cs_winsorize_q"
                | "cs_winsorize_mad"
                | "cs_winsorize_sigma"
                | "cs_demean"
                | "cs_neutralize"
                | "cs_mean"
                | "cs_sum"
                | "cs_max"
                | "cs_min"
                | "cs_median"
                | "cs_std"
                | "cs_wmean"
                | "cs_cap_neu"
                | "cs_quantile"
                | "cs_qbucket"
                | "cs_regresi"
                | "cs_regresi_min"
                | "cs_regresi_w"
                | "cs_regresi2"
                | "cs_regresi3"
                | "cs_regresi4"
                | "cs_regbeta3_1"
                | "cs_regbeta3_2"
                | "cs_regbeta3_3"
                | "cs_regbetas"
                | "cs_ind_cap_neu"
                | "cs_peer_wmean"
                | "group_zscore"
                | "group_pct"
                | "group_median"
                | "group_mean"
                | "group_sum"
                | "group_std"
                | "group_count"
                | "group_rank"
                | "group_rank_desc"
                | "group_demean"
                | "group_neutralize"
                | "crowd_contrast" => {
                    support.cross_section = true;
                    0
                }
                "neg"
                | "abs"
                | "sign"
                | "log"
                | "log10"
                | "exp"
                | "sqrt"
                | "not"
                | "normal_cdf"
                | "norm_cdf"
                | "norm_pdf"
                | "isnan"
                | "isfinite"
                | "add"
                | "sub"
                | "mul"
                | "div"
                | "pow"
                | "min"
                | "max"
                | "gt"
                | "ge"
                | "lt"
                | "le"
                | "eq"
                | "ne"
                | "ne_safe"
                | "eq3"
                | "ne3"
                | "gt3"
                | "ge3"
                | "lt3"
                | "le3"
                | "and"
                | "or"
                | "fma"
                | "power"
                | "quesval"
                | "quesval2"
                | "where"
                | "fill_nan"
                | "coalesce"
                | "clip"
                | "signed_power"
                | "cal_trading_days_between"
                | "eq_str"
                | "in_str"
                | "startswith"
                | "endswith"
                | "contains_str"
                | "str_slice"
                | "interp_curve"
                | "bs_implied_vol"
                | "bond_ytm"
                | "cashflow_irr"
                | "tf_binomial_cb"
                | "bs_call"
                | "bs_put"
                | "bs_delta"
                | "bs_gamma"
                | "bs_vega"
                | "bs_theta"
                | "black76_iv"
                | "bachelier_iv"
                | "merton_dd"
                | "t_cdf"
                | "norm_inv" => 0,
                _ => return Err(unsupported(format!("no partition rule for {name}"))),
            };
            support.lookback = support
                .lookback
                .checked_add(extra)
                .ok_or_else(|| unsupported("lookback overflow"))?;
        }
        result.insert(key, support);
    }
    Ok(result)
}

#[derive(Clone, Debug)]
pub struct ScalarPartition {
    canonical: String,
    overlap: usize,
    all_history: bool,
    date_block: usize,
    asset_block: usize,
}

impl ScalarPartition {
    pub fn new(
        expression: &CheckedExpr,
        registry: &OperatorRegistry,
        minimum_observations: u64,
        all_available_history: bool,
    ) -> Result<Self, FactorError> {
        let map = supports(expression, registry)?;
        let root = map
            .get(&(expression.normalized() as *const Expr as usize))
            .copied()
            .ok_or_else(|| unsupported("missing root support entry"))?;
        let all_history = all_available_history || root.recursive;
        if all_history && root.cross_section {
            return Err(FactorError::ResourceLimit {
                detail: "recursive cross-sectional expression requires whole evaluation".into(),
            });
        }
        let source_lookback = usize::try_from(minimum_observations.saturating_sub(1))
            .map_err(|_| unsupported("source warmup exceeds usize"))?;
        Ok(Self {
            canonical: expression.canonical().into(),
            overlap: root.lookback.max(source_lookback),
            all_history,
            date_block: 128,
            asset_block: 64,
        })
    }

    pub fn peak_shape(&self, rows: usize, columns: usize) -> (usize, usize) {
        if self.all_history {
            (rows, columns.min(self.asset_block))
        } else {
            (
                rows.min(self.date_block.saturating_add(self.overlap)),
                columns,
            )
        }
    }

    #[cfg(test)]
    pub(super) fn with_blocks(mut self, dates: usize, assets: usize) -> Self {
        assert!(dates > 0 && assets > 0);
        self.date_block = dates;
        self.asset_block = assets;
        self
    }
}

impl EvalEngine {
    pub fn evaluate_partitioned(
        &self,
        request: &PreparedEvalRequest,
        partition: &ScalarPartition,
    ) -> Result<FactorValue, FactorError> {
        if request.window.is_some() || request.expression.canonical() != partition.canonical {
            return Err(unsupported("partition does not bind this complete request"));
        }
        // Recompute pointer-indexed support after the request has reached its
        // final address: moving CheckedExpr moves its root, unlike Arc children.
        let support = supports(&request.expression, &self.registry)?;
        let history = support
            .iter()
            .map(|(key, support)| (*key, support.lookback))
            .collect::<HashMap<_, _>>();
        let full = self.bind(request)?;
        if !full.vector_fields.is_empty() || full.neighbor.is_some() {
            return Err(unsupported("non-scalar input carrier"));
        }
        self.entry_hygiene(&full)?;
        ensure_composed_scalar_missing_reasons(request.expression.normalized(), full.scalar_panel)?;
        let rows = full.rows.len();
        let columns = full.instruments.len();
        let mut complete = Array2::from_elem((rows, columns), f64::NAN);
        let (date_step, asset_step) = if partition.all_history {
            (rows.max(1), partition.asset_block)
        } else {
            (partition.date_block, columns.max(1))
        };
        // Whole evaluation is node-major. Keep the earliest genuine failing
        // worklist node across slices, not whichever slice happens to run first.
        let mut failure: Option<((usize, u8, usize, usize), FactorError)> = None;
        for first in (0..rows).step_by(date_step) {
            let end = first.saturating_add(date_step).min(rows);
            let start = first.saturating_sub(partition.overlap);
            for column in (0..columns).step_by(asset_step) {
                let column_end = column.saturating_add(asset_step).min(columns);
                let progress = Cell::new(0);
                let ctx = EvalCtx {
                    rows: full.rows.get(start..end).unwrap_or_default().to_vec(),
                    instruments: full
                        .instruments
                        .get(column..column_end)
                        .unwrap_or_default()
                        .to_vec(),
                    scalar_panel: full.scalar_panel,
                    vector_fields: HashMap::new(),
                    neighbor: None,
                    participation: full.participation,
                    participation_mask: full.participation_mask.clone(),
                    participation_min_count: full.participation_min_count,
                    full_n_instr: full.full_n_instr,
                    row_offset: start,
                    column_offset: column,
                    partition_history: Some(&history),
                    progress: Some(&progress),
                    calendar_days: full.calendar_days.clone(),
                    expression: full.expression,
                    derived_labels: std::cell::RefCell::new(ahash::AHashMap::new()),
                };
                match self.eval_panel(request.expression.normalized(), &ctx) {
                    Ok(matrix) => {
                        for row in first..end {
                            for asset in column..column_end {
                                if let (Some(dst), Some(&src)) = (
                                    complete.get_mut((row, asset)),
                                    matrix.get((row - start, asset - column)),
                                ) {
                                    *dst = src;
                                }
                            }
                        }
                    }
                    Err(error) => {
                        // CS support validation precedes output hygiene over
                        // the entire node, even when its row is in a later block.
                        let phase = u8::from(matches!(error, FactorError::Numerical { .. }));
                        let key = (progress.get(), phase, first, column);
                        if failure.as_ref().is_none_or(|(prior, _)| key < *prior) {
                            failure = Some((key, error));
                        }
                    }
                }
            }
        }
        if let Some((_, error)) = failure {
            return Err(error);
        }
        self.build_factor_value(request, &full, complete)
    }
}
