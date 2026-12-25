//! Checked expression types, structural stats, warmup requirements, and node-support propagation.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use alfars_core::ids::FieldName;
use alfars_core::time::Frequency;

use crate::ast::{Expr, FactorKey, ValueType};
use crate::error::FactorError;
use crate::operator::{
    ConstructionDomain, OperatorCapability, OperatorId, OperatorRegistry, OperatorSyntax,
    OperatorVersion,
};

use super::normalize::{
    ParameterLiteral, contract, evaluate_parameter_literal, is_ts_rsquare_bivariate, node_ptr,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExprStructuralStats {
    pub(super) unique_nodes: usize,
    pub(super) child_edges: usize,
    pub(super) maximum_depth: usize,
}

impl ExprStructuralStats {
    pub fn unique_nodes(&self) -> usize {
        self.unique_nodes
    }

    pub fn child_edges(&self) -> usize {
        self.child_edges
    }

    pub fn maximum_depth(&self) -> usize {
        self.maximum_depth
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OperatorConstructionClosureEntry {
    pub(super) operator: OperatorId,
    pub(super) operator_version: OperatorVersion,
    pub(super) construction_schema_version: u16,
    pub(super) construction_fingerprint: String,
}

impl OperatorConstructionClosureEntry {
    pub fn operator(&self) -> &OperatorId {
        &self.operator
    }

    pub fn operator_version(&self) -> OperatorVersion {
        self.operator_version
    }

    pub fn construction_schema_version(&self) -> u16 {
        self.construction_schema_version
    }

    pub fn construction_fingerprint(&self) -> &str {
        &self.construction_fingerprint
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WarmupRequirements {
    /// Minimum observations required for the first non-warmup output row (>= 1).
    pub minimum_observations: u64,
    /// True iff any demanded operator has unbounded recursive history dependence
    /// (e.g. `sma`, `ema`, `ffill`, `cumsum`, `ts_ewm_*`, `volume_clock_vpin`, `resample_calendar`).
    pub all_available_history: bool,
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct NodeSupport {
    pub(crate) lookback: usize,
    pub(crate) recursive: bool,
    pub(crate) cross_section: bool,
}

#[derive(Debug, Clone)]
pub struct CheckedExpr {
    pub(super) normalized: Expr,
    pub(super) canonical: String,
    pub(super) key: FactorKey,
    pub(super) root_type: ValueType,
    pub(super) root_frequency: Frequency,
    pub(super) structural: ExprStructuralStats,
    pub(super) referenced_fields: Vec<FieldName>,
    pub(super) operator_construction_closure: Vec<OperatorConstructionClosureEntry>,
    pub(super) string_literals: BTreeMap<i64, Arc<str>>,
}

impl PartialEq for CheckedExpr {
    fn eq(&self, other: &Self) -> bool {
        self.normalized == other.normalized
            && self.canonical == other.canonical
            && self.key == other.key
            && self.root_type == other.root_type
            && self.root_frequency == other.root_frequency
            && self.structural == other.structural
            && self.referenced_fields == other.referenced_fields
            && self.operator_construction_closure == other.operator_construction_closure
    }
}

impl CheckedExpr {
    pub fn canonical(&self) -> &str {
        &self.canonical
    }

    pub fn key(&self) -> &FactorKey {
        &self.key
    }

    pub fn root_type(&self) -> ValueType {
        self.root_type
    }

    pub fn root_frequency(&self) -> Frequency {
        self.root_frequency
    }

    pub fn structural(&self) -> ExprStructuralStats {
        self.structural
    }

    pub fn referenced_fields(&self) -> &[FieldName] {
        &self.referenced_fields
    }

    pub fn operator_construction_closure(&self) -> &[OperatorConstructionClosureEntry] {
        &self.operator_construction_closure
    }

    pub fn normalized(&self) -> &Expr {
        &self.normalized
    }

    pub fn into_normalized(self) -> Expr {
        self.normalized
    }

    pub(crate) fn string_literal(&self, hash: i64) -> Option<&str> {
        self.string_literals.get(&hash).map(Arc::as_ref)
    }

    pub(crate) fn string_literals(&self) -> &BTreeMap<i64, Arc<str>> {
        &self.string_literals
    }

    pub(crate) fn with_string_literals(mut self, literals: BTreeMap<i64, Arc<str>>) -> Self {
        self.string_literals = literals;
        self
    }

    pub fn exact_matches_registry(&self, registry: &OperatorRegistry) -> Result<(), FactorError> {
        for entry in &self.operator_construction_closure {
            let descriptor = registry.descriptor(&entry.operator.0).ok_or_else(|| {
                FactorError::UnknownOperator {
                    name: entry.operator.0.clone(),
                }
            })?;
            if descriptor.contract().version != entry.operator_version
                || descriptor.construction_schema_version() != entry.construction_schema_version
                || descriptor.construction_fingerprint() != entry.construction_fingerprint
            {
                return Err(contract(format!(
                    "operator '{}' construction closure does not match registry snapshot",
                    entry.operator.0
                )));
            }
        }
        Ok(())
    }

    pub fn require_executable(&self, registry: &OperatorRegistry) -> Result<(), FactorError> {
        self.exact_matches_registry(registry)?;
        for entry in &self.operator_construction_closure {
            let descriptor = registry.descriptor(&entry.operator.0).ok_or_else(|| {
                FactorError::UnknownOperator {
                    name: entry.operator.0.clone(),
                }
            })?;
            if let OperatorCapability::DeclaredOnly { detail } = descriptor.capability() {
                return Err(contract((*detail).to_string()));
            }
        }
        Ok(())
    }

    /// Compute exact registry-driven warmup requirements over all demanded DAG nodes.
    /// Fails closed if `self` does not match `registry` or contains an unrecognized
    /// executable descriptor or non-static window parameter.
    pub fn warmup_requirements(
        &self,
        registry: &OperatorRegistry,
    ) -> Result<WarmupRequirements, FactorError> {
        let supports = compute_node_supports(self, registry, false, "warmup")?;
        let root = supports
            .get(&node_ptr(self.normalized()))
            .copied()
            .ok_or_else(|| contract("warmup: missing root support entry"))?;
        let lookback_u64 =
            u64::try_from(root.lookback).map_err(|_| FactorError::ResourceLimit {
                detail: "warmup lookback exceeds u64".to_string(),
            })?;
        let minimum_observations =
            lookback_u64
                .checked_add(1)
                .ok_or_else(|| FactorError::ResourceLimit {
                    detail: "warmup observation count overflow".to_string(),
                })?;
        Ok(WarmupRequirements {
            minimum_observations,
            all_available_history: root.recursive,
        })
    }
}

fn support_children(node: &Expr, scalar_only: bool) -> Vec<&Expr> {
    match node {
        Expr::Let { body, .. } => vec![body.as_ref()],
        Expr::Align { .. } | Expr::GroupBy { .. } if scalar_only => Vec::new(),
        _ => (0..node.child_count())
            .filter_map(|idx| node.child_at(idx).map(Arc::as_ref))
            .collect(),
    }
}

fn positive_window_literal(
    args: &[Arc<Expr>],
    index: usize,
    operator: &str,
) -> Result<usize, FactorError> {
    let value = args.get(index).map(Arc::as_ref).ok_or_else(|| {
        contract(format!(
            "operator '{operator}' requires window argument {}",
            index + 1
        ))
    })?;
    let literal = evaluate_parameter_literal(value).ok_or_else(|| {
        contract(format!(
            "operator '{operator}' window must be a finite integer literal >= 1"
        ))
    })?;
    match literal {
        ParameterLiteral::Integer(v) => {
            usize::try_from(v).ok().filter(|&w| w >= 1).ok_or_else(|| {
                contract(format!(
                    "operator '{operator}' window must be an integer >= 1, got {v}"
                ))
            })
        }
        other => other.as_positive_window().ok_or_else(|| {
            contract(format!(
                "operator '{operator}' window must be a finite integer literal >= 1"
            ))
        }),
    }
}

/// Authoritative closed-table operator support classifier shared by
/// `CheckedExpr::warmup_requirements` and `eval::partition::ScalarPartition`.
///
/// Unknown/new operators are never guessed from a prefix; `Let` traversal follows
/// only demanded body edges matching evaluator semantics.
pub(crate) fn compute_node_supports(
    expression: &CheckedExpr,
    registry: &OperatorRegistry,
    scalar_only: bool,
    context: &str,
) -> Result<HashMap<usize, NodeSupport>, FactorError> {
    let err = |detail: String| contract(format!("{context}: {detail}"));
    expression.require_executable(registry)?;
    let platform = OperatorRegistry::platform();
    let mut result = HashMap::<usize, NodeSupport>::new();
    let mut pending = vec![(expression.normalized(), false)];
    while let Some((node, exiting)) = pending.pop() {
        let key = node_ptr(node);
        if result.contains_key(&key) {
            continue;
        }
        if !exiting {
            pending.push((node, true));
            for child in support_children(node, scalar_only).into_iter().rev() {
                pending.push((child, false));
            }
            continue;
        }
        let mut support = NodeSupport::default();
        for child in support_children(node, scalar_only) {
            let child = result
                .get(&node_ptr(child))
                .copied()
                .ok_or_else(|| err("missing child support entry".into()))?;
            support.lookback = support.lookback.max(child.lookback);
            support.recursive |= child.recursive;
            support.cross_section |= child.cross_section;
        }
        let operator = match node {
            Expr::Literal(_) | Expr::Column(_) | Expr::Let { .. } | Expr::Conditional { .. } => {
                None
            }
            Expr::VectorInput(_)
            | Expr::VectorReduce { .. }
            | Expr::VectorIndex { .. }
            | Expr::Align { .. }
            | Expr::GroupBy { .. }
                if !scalar_only =>
            {
                None
            }
            Expr::Unary { op, .. } => Some((op.as_str(), OperatorSyntax::Unary)),
            Expr::Binary { op, .. } => Some((op.as_str(), OperatorSyntax::Binary)),
            Expr::Call { name, .. } => Some((name.as_str(), OperatorSyntax::Call)),
            _ => return Err(err("only daily scalar carriers are supported".into())),
        };
        if let Some((name, syntax)) = operator {
            let descriptor = registry
                .descriptor(name)
                .ok_or_else(|| err(format!("missing descriptor for {name}")))?;
            if Some(descriptor) != platform.descriptor(name) || descriptor.syntax() != syntax {
                return Err(err(format!("unrecognized kernel descriptor for {name}")));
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
                        return Err(err("returns requires Call syntax".into()));
                    };
                    if args.len() > 1 {
                        positive_window_literal(args, 1, name)?
                    } else {
                        1
                    }
                }
                "ts_rsquare" => {
                    let Expr::Call { args, .. } = node else {
                        return Err(err("window kernel requires Call syntax".into()));
                    };
                    let position = if is_ts_rsquare_bivariate(args) { 2 } else { 1 };
                    positive_window_literal(args, position, name)? - 1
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
                | "ts_decay_exp"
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
                        return Err(err("window kernel requires Call syntax".into()));
                    };
                    let position = descriptor
                        .arguments()
                        .iter()
                        .position(|arg| {
                            matches!(arg.name(), "w" | "window")
                                && arg.domain() == ConstructionDomain::PositiveWindowLiteral
                        })
                        .ok_or_else(|| err(format!("no static window for {name}")))?;
                    let width = positive_window_literal(args, position, name)?;
                    if matches!(name, "ts_delay" | "ts_delta") {
                        width
                    } else {
                        width - 1
                    }
                }
                "cs_mean_abs_tscorr" | "cs_topk_corr_mean" | "cs_topk_corr_csad" => {
                    let Expr::Call { args, .. } = node else {
                        return Err(err("window kernel requires Call syntax".into()));
                    };
                    support.cross_section = true;
                    positive_window_literal(args, 1, name)? - 1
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
                | "cs_orth"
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
                _ => return Err(err(format!("no support rule for {name}"))),
            };
            support.lookback =
                support
                    .lookback
                    .checked_add(extra)
                    .ok_or_else(|| FactorError::ResourceLimit {
                        detail: format!("{context}: lookback overflow"),
                    })?;
        }
        result.insert(key, support);
    }
    Ok(result)
}
