//! Registry-bound expression construction (CR-100 / expr I-49..I-51).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use alfars_core::ids::FieldName;
use alfars_core::time::Frequency;

use super::ast::{
    Expr, FactorKey, GroupKeyDecl, Literal, MAX_PROGRAM_DEPTH, MAX_PROGRAM_EDGES,
    MAX_PROGRAM_NODES, ValueType, is_reserved_binding_name, parse_freq, vec_reduce_name,
};
use super::error::{FactorError, sha256_hex};
use super::operator::{
    ConstructionArgRole, ConstructionDomain, OperatorCapability, OperatorDescriptor, OperatorId,
    OperatorRegistry, OperatorSyntax, OperatorVersion,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExprStructuralStats {
    unique_nodes: usize,
    child_edges: usize,
    maximum_depth: usize,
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
    operator: OperatorId,
    operator_version: OperatorVersion,
    construction_schema_version: u16,
    construction_fingerprint: String,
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
    normalized: Expr,
    canonical: String,
    key: FactorKey,
    root_type: ValueType,
    root_frequency: Frequency,
    structural: ExprStructuralStats,
    referenced_fields: Vec<FieldName>,
    operator_construction_closure: Vec<OperatorConstructionClosureEntry>,
    string_literals: BTreeMap<i64, Arc<str>>,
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
                    let position = if args.len() >= 3 { 2 } else { 1 };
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

impl OperatorRegistry {
    pub fn check_expr(&self, raw: Expr) -> Result<CheckedExpr, FactorError> {
        check_expression(raw, self)
    }
}

#[derive(Debug, Clone, Copy)]
struct NodeMeta {
    dtype: ValueType,
    frequency: Frequency,
    /// CR-201: literals and all-neutral subtrees do not decide a grid.
    neutral: bool,
}

fn collect_let_names(root: &Expr) -> HashSet<&str> {
    let mut names = HashSet::new();
    let mut stack = vec![root];
    let mut seen = HashSet::new();
    while let Some(node) = stack.pop() {
        if !seen.insert(node_ptr(node)) {
            continue;
        }
        if let Expr::Let { name, .. } = node {
            names.insert(name.as_str());
        }
        for index in (0..node.child_count()).rev() {
            if let Some(child) = node.child_at(index) {
                stack.push(child);
            }
        }
    }
    names
}

fn check_expression(raw: Expr, registry: &OperatorRegistry) -> Result<CheckedExpr, FactorError> {
    enum Frame<'a> {
        Enter(&'a Expr, usize),
        Exit(&'a Expr),
        Activate(usize),
        Deactivate(usize),
        ActivateBindingName(&'a str),
        DeactivateBindingName(&'a str),
    }

    let let_names = collect_let_names(&raw);
    let mut frames = vec![Frame::Enter(&raw, 1)];
    let mut active_path = HashSet::new();
    let mut completed = HashSet::new();
    let mut active_binding_counts = HashMap::<usize, usize>::new();
    let mut active_binding_names = HashMap::<&str, usize>::new();
    let mut subtree_field_basenames = HashMap::<usize, BTreeSet<&str>>::new();
    let mut metadata = HashMap::<usize, NodeMeta>::new();
    let mut stats = ExprStructuralStats {
        unique_nodes: 0,
        child_edges: 0,
        maximum_depth: 0,
    };
    let mut referenced_fields = HashMap::<String, FieldName>::new();
    let mut descriptors = HashMap::<String, OperatorConstructionClosureEntry>::new();

    while let Some(frame) = frames.pop() {
        match frame {
            Frame::Activate(pointer) => {
                *active_binding_counts.entry(pointer).or_insert(0) += 1;
            }
            Frame::Deactivate(pointer) => {
                let count = active_binding_counts
                    .get_mut(&pointer)
                    .ok_or_else(|| resource("missing active Let binding owner"))?;
                *count -= 1;
                if *count == 0 {
                    active_binding_counts.remove(&pointer);
                }
            }
            Frame::ActivateBindingName(name) => {
                *active_binding_names.entry(name).or_insert(0) += 1;
            }
            Frame::DeactivateBindingName(name) => {
                let count = active_binding_names
                    .get_mut(name)
                    .ok_or_else(|| resource("missing active Let binding name"))?;
                *count -= 1;
                if *count == 0 {
                    active_binding_names.remove(name);
                }
            }
            Frame::Enter(node, depth) => {
                match node {
                    Expr::Column(field) | Expr::VectorInput(field) => {
                        let (_, basename, _) =
                            validate_field(field, matches!(node, Expr::Column(_)))?;
                        if active_binding_names.contains_key(basename.as_str()) {
                            return Err(parse(format!(
                                "binding name '{basename}' collides with a data field"
                            )));
                        }
                    }
                    Expr::GroupBy { keys, .. } => {
                        for key in keys {
                            if let GroupKeyDecl::Field(field) = key {
                                let (_, basename, _) = validate_field(&field.0, true)?;
                                if active_binding_names.contains_key(basename.as_str()) {
                                    return Err(parse(format!(
                                        "binding name '{basename}' collides with a data field"
                                    )));
                                }
                            }
                        }
                    }
                    _ => {}
                }
                let pointer = node_ptr(node);
                if active_path.contains(&pointer) {
                    return Err(resource("expression graph contains a cycle"));
                }
                if completed.contains(&pointer) {
                    if !active_binding_counts.contains_key(&pointer) {
                        return Err(resource(
                            "shared expression allocation has no active Let owner",
                        ));
                    }
                    if let Some(basenames) = subtree_field_basenames.get(&pointer) {
                        for &basename in basenames {
                            if active_binding_names.contains_key(basename) {
                                return Err(parse(format!(
                                    "binding name '{basename}' collides with a data field"
                                )));
                            }
                        }
                    }
                    stats.maximum_depth = stats.maximum_depth.max(depth);
                    if depth > MAX_PROGRAM_DEPTH {
                        return Err(resource("expression structural depth exceeds 10000"));
                    }
                    continue;
                }
                stats.unique_nodes = stats
                    .unique_nodes
                    .checked_add(1)
                    .ok_or_else(|| resource("expression node counter overflow"))?;
                if stats.unique_nodes > MAX_PROGRAM_NODES {
                    return Err(resource("expression unique-node limit exceeds 10000"));
                }
                stats.maximum_depth = stats.maximum_depth.max(depth);
                if depth > MAX_PROGRAM_DEPTH {
                    return Err(resource("expression structural depth exceeds 10000"));
                }
                stats.child_edges = stats
                    .child_edges
                    .checked_add(node.child_count())
                    .ok_or_else(|| resource("expression edge counter overflow"))?;
                if stats.child_edges > MAX_PROGRAM_EDGES {
                    return Err(resource("expression child-edge limit exceeds 40000"));
                }
                active_path.insert(pointer);
                frames.push(Frame::Exit(node));
                if let Expr::Let {
                    name,
                    binding,
                    body,
                } = node
                {
                    let next_depth = depth
                        .checked_add(1)
                        .ok_or_else(|| resource("expression depth counter overflow"))?;
                    frames.push(Frame::DeactivateBindingName(name));
                    frames.push(Frame::Deactivate(node_ptr(binding)));
                    frames.push(Frame::Enter(body, next_depth));
                    frames.push(Frame::Activate(node_ptr(binding)));
                    frames.push(Frame::Enter(binding, next_depth));
                    frames.push(Frame::ActivateBindingName(name));
                } else {
                    let next_depth = depth
                        .checked_add(1)
                        .ok_or_else(|| resource("expression depth counter overflow"))?;
                    node.for_each_child_rev(|child| {
                        frames.push(Frame::Enter(child, next_depth));
                    });
                }
            }
            Frame::Exit(node) => {
                let meta = validate_node(
                    node,
                    registry,
                    &metadata,
                    &mut referenced_fields,
                    &mut descriptors,
                )?;
                let pointer = node_ptr(node);
                if !let_names.is_empty() {
                    let mut basenames: BTreeSet<&str> = BTreeSet::new();
                    for index in 0..node.child_count() {
                        if let Some(child) = node.child_at(index)
                            && let Some(child_basenames) =
                                subtree_field_basenames.get(&node_ptr(child))
                        {
                            basenames.extend(child_basenames.iter().copied());
                        }
                    }
                    match node {
                        Expr::Column(field) => {
                            let (_, basename) = super::ast::split_field(field);
                            if let_names.contains(basename) {
                                basenames.insert(basename);
                            }
                        }
                        Expr::VectorInput(field) => {
                            if let_names.contains(field.as_str()) {
                                basenames.insert(field.as_str());
                            }
                        }
                        Expr::GroupBy { keys, .. } => {
                            for key in keys {
                                if let GroupKeyDecl::Field(field) = key {
                                    let (_, basename) = super::ast::split_field(&field.0);
                                    if let_names.contains(basename) {
                                        basenames.insert(basename);
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                    if !basenames.is_empty() {
                        subtree_field_basenames.insert(pointer, basenames);
                    }
                }
                metadata.insert(pointer, meta);
                active_path.remove(&pointer);
                completed.insert(pointer);
            }
        }
    }

    expand_descriptor_closure(registry, &mut referenced_fields, &mut descriptors)?;

    let root = metadata
        .get(&node_ptr(&raw))
        .copied()
        .ok_or_else(|| resource("checked construction did not produce root metadata"))?;
    if root.dtype != ValueType::Scalar {
        return Err(contract(
            "top-level expression must be Scalar (scalar termination)",
        ));
    }
    let canonical = raw.canonical_for_version("expr-canonical-v2")?;
    let key = FactorKey(sha256_hex(canonical.as_bytes()));
    let mut referenced_fields = referenced_fields.into_values().collect::<Vec<_>>();
    referenced_fields.sort_by(|left, right| left.0.cmp(&right.0));
    let mut operator_construction_closure = descriptors.into_values().collect::<Vec<_>>();
    operator_construction_closure.sort_by(|left, right| left.operator.0.cmp(&right.operator.0));

    Ok(CheckedExpr {
        normalized: raw,
        canonical,
        key,
        root_type: root.dtype,
        root_frequency: root.frequency,
        structural: stats,
        referenced_fields,
        operator_construction_closure,
        string_literals: BTreeMap::new(),
    })
}

fn expand_descriptor_closure(
    registry: &OperatorRegistry,
    referenced_fields: &mut HashMap<String, FieldName>,
    descriptors: &mut HashMap<String, OperatorConstructionClosureEntry>,
) -> Result<(), FactorError> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum VisitState {
        Active,
        Complete,
    }
    enum Frame {
        Enter(String),
        Exit(String),
    }

    let mut roots = descriptors.keys().cloned().collect::<Vec<_>>();
    roots.sort();
    let mut frames = roots
        .into_iter()
        .rev()
        .map(Frame::Enter)
        .collect::<Vec<_>>();
    let mut states = HashMap::<String, VisitState>::new();

    while let Some(frame) = frames.pop() {
        match frame {
            Frame::Exit(operator) => {
                states.insert(operator, VisitState::Complete);
            }
            Frame::Enter(operator) => {
                match states.get(&operator) {
                    Some(VisitState::Complete) => continue,
                    Some(VisitState::Active) => {
                        return Err(contract(format!(
                            "operator construction dependencies contain a cycle at '{operator}'"
                        )));
                    }
                    None => {}
                }
                let descriptor =
                    registry
                        .descriptor(&operator)
                        .ok_or_else(|| FactorError::UnknownOperator {
                            name: operator.clone(),
                        })?;
                if descriptor.contract().id.0 != operator {
                    return Err(contract(format!(
                        "operator dependency '{operator}' must use canonical id '{}'",
                        descriptor.contract().id.0
                    )));
                }
                insert_descriptor(descriptor, descriptors);
                states.insert(operator.clone(), VisitState::Active);
                frames.push(Frame::Exit(operator.clone()));

                let mut dependency_targets = HashMap::<String, String>::new();
                let mut operator_dependencies = Vec::new();
                for dependency in &descriptor.contract().dependencies {
                    if dependency.reference.trim().is_empty() {
                        return Err(contract(format!(
                            "operator '{operator}' dependency reference must be nonempty"
                        )));
                    }
                    let (target, next_operator) = match &dependency.kind {
                        super::operator::OperatorDepKind::Field(field) => {
                            let (_, _, canonical) = validate_field(&field.0, true)?;
                            referenced_fields
                                .entry(canonical.clone())
                                .or_insert_with(|| FieldName(canonical.clone()));
                            (format!("field:{canonical}"), None)
                        }
                        super::operator::OperatorDepKind::Operator(target) => {
                            let canonical = registry.descriptor(&target.0).ok_or_else(|| {
                                FactorError::UnknownOperator {
                                    name: target.0.clone(),
                                }
                            })?;
                            if canonical.contract().id != *target {
                                return Err(contract(format!(
                                    "operator dependency '{}' must use canonical id '{}'",
                                    target.0,
                                    canonical.contract().id.0
                                )));
                            }
                            (format!("operator:{}", target.0), Some(target.0.clone()))
                        }
                    };
                    if let Some(previous) =
                        dependency_targets.insert(target.clone(), dependency.reference.clone())
                    {
                        let kind = if previous == dependency.reference {
                            "duplicate"
                        } else {
                            "conflicting"
                        };
                        return Err(contract(format!(
                            "operator '{operator}' has {kind} dependency rows for '{target}'"
                        )));
                    }
                    if let Some(next_operator) = next_operator {
                        operator_dependencies.push(next_operator);
                    }
                }
                operator_dependencies.sort();
                for dependency in operator_dependencies.into_iter().rev() {
                    frames.push(Frame::Enter(dependency));
                }
            }
        }
    }
    Ok(())
}

fn validate_node(
    node: &Expr,
    registry: &OperatorRegistry,
    metadata: &HashMap<usize, NodeMeta>,
    referenced_fields: &mut HashMap<String, FieldName>,
    descriptors: &mut HashMap<String, OperatorConstructionClosureEntry>,
) -> Result<NodeMeta, FactorError> {
    let child = |index: usize| -> Result<NodeMeta, FactorError> {
        let child_node = node
            .child_at(index)
            .ok_or_else(|| contract("validated node child index out of bounds"))?;
        metadata
            .get(&node_ptr(child_node))
            .copied()
            .ok_or_else(|| contract("postorder validation missing child metadata"))
    };
    let meta = match node {
        Expr::Literal(Literal::Float(value)) if !value.is_finite() => {
            return Err(FactorError::Numerical {
                detail: "non-finite literal".to_string(),
            });
        }
        Expr::Literal(_) => NodeMeta {
            dtype: ValueType::Scalar,
            frequency: Frequency::D1,
            neutral: true,
        },
        Expr::Column(field) => {
            let (frequency, _basename, canonical) = validate_field(field, true)?;
            referenced_fields
                .entry(canonical.clone())
                .or_insert_with(|| FieldName(canonical));
            NodeMeta {
                dtype: ValueType::Scalar,
                frequency,
                neutral: false,
            }
        }
        Expr::VectorInput(field) => {
            let (_, _basename, canonical) = validate_field(field, false)?;
            referenced_fields
                .entry(canonical.clone())
                .or_insert_with(|| FieldName(canonical));
            NodeMeta {
                dtype: ValueType::Vector,
                frequency: Frequency::D1,
                neutral: false,
            }
        }
        Expr::VectorReduce { expr: _, op } => {
            let operator = vec_reduce_name(*op);
            let descriptor = require_descriptor(registry, operator, descriptors)?;
            require_syntax(descriptor, OperatorSyntax::VectorReduce)?;
            let arg0 = child(0)?;
            if arg0.dtype != ValueType::Vector {
                return Err(contract(format!(
                    "operator '{operator}' requires a Vector input, got Scalar"
                )));
            }
            NodeMeta {
                dtype: descriptor.output().dtype,
                frequency: arg0.frequency,
                neutral: arg0.neutral,
            }
        }
        Expr::VectorIndex { .. } => {
            let descriptor = require_descriptor(registry, "vec_index", descriptors)?;
            require_syntax(descriptor, OperatorSyntax::VectorIndex)?;
            let arg0 = child(0)?;
            if arg0.dtype != ValueType::Vector {
                return Err(contract(
                    "operator 'vec_index' requires a Vector input, got Scalar",
                ));
            }
            NodeMeta {
                dtype: descriptor.output().dtype,
                frequency: arg0.frequency,
                neutral: arg0.neutral,
            }
        }
        Expr::Binary { op, .. } => {
            let descriptor = require_canonical_descriptor(registry, op, descriptors)?;
            require_syntax(descriptor, OperatorSyntax::Binary)?;
            if descriptor.arguments().len() != 2 {
                return Err(contract(format!(
                    "binary operator '{op}' must have arity 2"
                )));
            }
            let lhs = child(0)?;
            let rhs = child(1)?;
            if lhs.dtype != rhs.dtype {
                return Err(contract(format!(
                    "binary operator '{op}' received mixed value types"
                )));
            }
            let (frequency, neutral) =
                merge_frequency((lhs.frequency, lhs.neutral), (rhs.frequency, rhs.neutral))?;
            NodeMeta {
                dtype: if lhs.dtype == ValueType::Vector {
                    ValueType::Vector
                } else {
                    descriptor.output().dtype
                },
                frequency,
                neutral,
            }
        }
        Expr::Unary { op, .. } => {
            let descriptor = require_canonical_descriptor(registry, op, descriptors)?;
            require_syntax(descriptor, OperatorSyntax::Unary)?;
            if descriptor.arguments().len() != 1 {
                return Err(contract(format!("unary operator '{op}' must have arity 1")));
            }
            let arg0 = child(0)?;
            NodeMeta {
                dtype: if arg0.dtype == ValueType::Vector {
                    ValueType::Vector
                } else {
                    descriptor.output().dtype
                },
                frequency: arg0.frequency,
                neutral: arg0.neutral,
            }
        }
        Expr::Call { name, args } => {
            let descriptor = require_canonical_descriptor(registry, name, descriptors)?;
            require_syntax(descriptor, OperatorSyntax::Call)?;
            if name == "ts_rsquare" && (args.len() == 3 || args.len() == 4) {
                for index in 0..2 {
                    let arg_meta = child(index)?;
                    if arg_meta.dtype != ValueType::Scalar {
                        return Err(contract(format!(
                            "call 'ts_rsquare' arg {} value type {:?} != schema Scalar",
                            index + 1,
                            arg_meta.dtype
                        )));
                    }
                }
                for (index, param_name) in [(2usize, "w"), (3usize, "min_samples")] {
                    if let Some(argument) = args.get(index) {
                        if evaluate_parameter_literal(argument).is_none() {
                            return Err(contract(format!(
                                "call 'ts_rsquare' parameter arg {} must be a literal",
                                index + 1
                            )));
                        }
                        validate_parameter(
                            name,
                            param_name,
                            ConstructionDomain::PositiveWindowLiteral,
                            argument,
                        )?;
                    }
                }
            } else {
                let variadic_scalar = matches!(
                    name.as_str(),
                    "cs_regresi"
                        | "cs_regresi_min"
                        | "cs_neutralize"
                        | "coalesce"
                        | "in_str"
                        | "interp_curve"
                        | "cashflow_irr"
                        | "ts_multi_ols_beta"
                        | "ts_multi_ols_resid"
                        | "ts_multi_ols_rsquare"
                        | "ts_multi_wls_beta"
                        | "ts_multi_wls_resid"
                        | "ts_multi_wls_rsquare"
                        | "cs_regbetas"
                );
                let required = descriptor
                    .arguments()
                    .iter()
                    .filter(|argument| !argument.optional())
                    .count();
                if args.len() < required
                    || (!variadic_scalar && args.len() > descriptor.arguments().len())
                {
                    if name == "cs_zscore" {
                        return Err(contract(
                            "operator 'cs_zscore' expects exactly 1 argument after CR-100 optional-n removal",
                        ));
                    }
                    if name == "cs_cap_neu" {
                        return Err(contract(
                            "operator 'cs_cap_neu' expects exactly 2 arguments after CR-100 optional-n removal",
                        ));
                    }
                    return Err(contract(format!(
                        "call '{name}' arity {} outside [{required}, {}]",
                        args.len(),
                        descriptor.arguments().len()
                    )));
                }
                for (index, argument) in args.iter().enumerate() {
                    let specification = descriptor
                        .arguments()
                        .get(index)
                        .or_else(|| descriptor.arguments().last())
                        .ok_or_else(|| {
                            contract(format!("variadic call '{name}' missing argument schema"))
                        })?;
                    if specification.role() == ConstructionArgRole::Parameter {
                        if evaluate_parameter_literal(argument).is_none() {
                            return Err(contract(format!(
                                "call '{name}' parameter arg {} must be a literal",
                                index + 1
                            )));
                        }
                        validate_parameter(
                            name,
                            specification.name(),
                            specification.domain(),
                            argument,
                        )?;
                    } else {
                        let arg_meta = child(index)?;
                        if arg_meta.dtype != specification.dtype() {
                            return Err(contract(format!(
                                "call '{name}' arg {} value type {:?} != schema {:?}",
                                index + 1,
                                arg_meta.dtype,
                                specification.dtype()
                            )));
                        }
                    }
                }
                validate_cross_parameters(name, args)?;
            }
            let mut frequency = (Frequency::D1, true);
            for index in 0..args.len() {
                let arg_meta = child(index)?;
                frequency = merge_frequency(frequency, (arg_meta.frequency, arg_meta.neutral))?;
            }
            NodeMeta {
                dtype: descriptor.output().dtype,
                frequency: frequency.0,
                neutral: frequency.1,
            }
        }
        Expr::Let {
            name,
            binding: _,
            body: _,
        } => {
            validate_identifier(name).map_err(parse)?;
            if is_reserved_binding_name(name) {
                return Err(parse(format!("binding name '{name}' is reserved")));
            }
            child(1)?
        }
        Expr::Align { rule, target, .. } => {
            // CR-201: `align` is the declared Q1→D1 boundary. It may consume a
            // pure-Q1 subtree, but a mixed subtree already failed at its own
            // node; the boundary does not exempt descendants.
            let arg0 = child(0)?;
            let from = arg0.frequency;
            alfars_core::time::check_frequency(from, *target, *rule)
                .map_err(|_| FactorError::FrequencyGuardrail { from, to: *target })?;
            NodeMeta {
                dtype: arg0.dtype,
                frequency: *target,
                neutral: false,
            }
        }
        Expr::GroupBy { keys, .. } => {
            if keys.is_empty() {
                return Err(contract("group_by requires at least one key"));
            }
            let mut seen = HashSet::new();
            for key in keys {
                let encoded = match key {
                    GroupKeyDecl::Field(field) => {
                        let (_, _basename, canonical) = validate_field(&field.0, true)?;
                        referenced_fields
                            .entry(canonical.clone())
                            .or_insert_with(|| FieldName(canonical.clone()));
                        format!("field:{canonical}")
                    }
                    GroupKeyDecl::Frequency(frequency) => format!("frequency:{frequency:?}"),
                };
                if !seen.insert(encoded) {
                    return Err(contract("group_by keys must be unique"));
                }
            }
            child(0)?
        }
        Expr::Conditional { .. } => {
            let cond = child(0)?;
            let then_meta = child(1)?;
            let else_meta = child(2)?;
            if cond.dtype != ValueType::Scalar {
                return Err(contract("conditional condition must be Scalar"));
            }
            if then_meta.dtype != else_meta.dtype {
                return Err(contract("conditional branches must share a value type"));
            }
            let mut frequency = (Frequency::D1, true);
            for branch in [cond, then_meta, else_meta] {
                frequency = merge_frequency(frequency, (branch.frequency, branch.neutral))?;
            }
            NodeMeta {
                dtype: then_meta.dtype,
                frequency: frequency.0,
                neutral: frequency.1,
            }
        }
    };
    Ok(meta)
}

fn require_canonical_descriptor<'a>(
    registry: &'a OperatorRegistry,
    name: &str,
    closure: &mut HashMap<String, OperatorConstructionClosureEntry>,
) -> Result<&'a OperatorDescriptor, FactorError> {
    let descriptor = registry
        .descriptor(name)
        .ok_or_else(|| FactorError::UnknownOperator {
            name: name.to_string(),
        })?;
    if descriptor.contract().id.0 != name {
        return Err(contract(format!(
            "raw expression operator '{name}' must use canonical id '{}'",
            descriptor.contract().id.0
        )));
    }
    insert_descriptor(descriptor, closure);
    Ok(descriptor)
}

fn require_descriptor<'a>(
    registry: &'a OperatorRegistry,
    name: &str,
    closure: &mut HashMap<String, OperatorConstructionClosureEntry>,
) -> Result<&'a OperatorDescriptor, FactorError> {
    let descriptor = registry
        .descriptor(name)
        .ok_or_else(|| FactorError::UnknownOperator {
            name: name.to_string(),
        })?;
    insert_descriptor(descriptor, closure);
    Ok(descriptor)
}

fn insert_descriptor(
    descriptor: &OperatorDescriptor,
    closure: &mut HashMap<String, OperatorConstructionClosureEntry>,
) {
    let contract = descriptor.contract();
    closure
        .entry(contract.id.0.clone())
        .or_insert_with(|| OperatorConstructionClosureEntry {
            operator: contract.id.clone(),
            operator_version: contract.version,
            construction_schema_version: descriptor.construction_schema_version(),
            construction_fingerprint: descriptor.construction_fingerprint().to_string(),
        });
}

fn require_syntax(
    descriptor: &OperatorDescriptor,
    actual: OperatorSyntax,
) -> Result<(), FactorError> {
    if descriptor.syntax() != actual {
        return Err(contract(format!(
            "operator '{}' requires {:?} syntax, not {:?}",
            descriptor.contract().id.0,
            descriptor.syntax(),
            actual
        )));
    }
    Ok(())
}

fn validate_cross_parameters(operator: &str, args: &[Arc<Expr>]) -> Result<(), FactorError> {
    let usize_at = |idx: usize| -> Option<usize> {
        args.get(idx)
            .and_then(|a| evaluate_parameter_literal(a.as_ref()))
            .and_then(ParameterLiteral::as_nonnegative_usize)
    };
    match operator {
        "ts_topk_mean" => {
            if let (Some(w), Some(k)) = (usize_at(1), usize_at(2))
                && (k == 0 || k > w)
            {
                return Err(contract(format!(
                    "operator 'ts_topk_mean' requires 1 <= k <= w, got k={k}, w={w}"
                )));
            }
        }
        "cs_qbucket" => {
            if let Some(k) = usize_at(1)
                && k < 2
            {
                return Err(contract(format!(
                    "operator 'cs_qbucket' requires integer k >= 2, got {k}"
                )));
            }
        }
        "cs_rank_band" => {
            if let (Some(lo), Some(hi)) = (usize_at(1), usize_at(2))
                && (lo == 0 || lo > hi)
            {
                return Err(contract(format!(
                    "operator 'cs_rank_band' requires 1 <= lo <= hi, got lo={lo}, hi={hi}"
                )));
            }
        }
        "ts_poly_coef" => {
            if let (Some(degree), Some(coef_idx)) = (usize_at(2), usize_at(3)) {
                if degree > 12 {
                    return Err(contract(format!(
                        "operator 'ts_poly_coef' degree must be <= 12, got {degree}"
                    )));
                }
                if coef_idx > degree {
                    return Err(contract(format!(
                        "operator 'ts_poly_coef' coef_idx {coef_idx} exceeds degree {degree}"
                    )));
                }
            }
        }
        "ts_poly_resid" | "ts_poly_rsquare" | "ts_poly_ols" => {
            if let Some(degree) = usize_at(2)
                && degree > 12
            {
                return Err(contract(format!(
                    "operator '{operator}' degree must be <= 12, got {degree}"
                )));
            }
        }
        "ts_multi_ols_beta" => {
            if let (Some(coef_idx), Some(add_intercept)) = (usize_at(2), usize_at(4)) {
                let k = args.len().saturating_sub(5);
                let p = k + usize::from(add_intercept != 0);
                if coef_idx >= p {
                    return Err(contract(format!(
                        "operator 'ts_multi_ols_beta' coef_idx {coef_idx} out of bounds for p={p} parameters"
                    )));
                }
            }
        }
        "ts_multi_wls_beta" => {
            if let (Some(coef_idx), Some(add_intercept)) = (usize_at(3), usize_at(5)) {
                let k = args.len().saturating_sub(6);
                let p = k + usize::from(add_intercept != 0);
                if coef_idx >= p {
                    return Err(contract(format!(
                        "operator 'ts_multi_wls_beta' coef_idx {coef_idx} out of bounds for p={p} parameters"
                    )));
                }
            }
        }
        "cs_regbetas" => {
            if let (Some(coef_idx), Some(add_intercept)) = (usize_at(1), usize_at(3)) {
                let k = args.len().saturating_sub(4);
                let p = k + usize::from(add_intercept != 0);
                if coef_idx >= p {
                    return Err(contract(format!(
                        "operator 'cs_regbetas' coef_idx {coef_idx} out of bounds for p={p} parameters"
                    )));
                }
            }
        }
        "cashflow_irr" => {
            if args.len() < 3 || args.len().is_multiple_of(2) {
                return Err(contract(format!(
                    "operator 'cashflow_irr' requires odd arity >= 3 (dirty_price followed by (cf_k, t_k) pairs), got {}",
                    args.len()
                )));
            }
        }
        "ts_arma_resi" => {
            let p = usize_at(2).unwrap_or(1);
            let q = usize_at(3).unwrap_or(0);
            if p + q == 0 {
                return Err(contract(
                    "operator 'ts_arma_resi' requires p + q >= 1, got p=0, q=0",
                ));
            }
            if p > 12 || q > 12 {
                return Err(contract(format!(
                    "operator 'ts_arma_resi' requires p <= 12 and q <= 12, got p={p}, q={q}"
                )));
            }
        }
        "crowd_contrast" => {
            if let Some(n_buckets) = usize_at(2)
                && n_buckets < 2
            {
                return Err(contract(format!(
                    "operator 'crowd_contrast' requires integer n_buckets >= 2, got {n_buckets}"
                )));
            }
        }
        _ => {}
    }
    Ok(())
}

fn validate_parameter(
    operator: &str,
    name: &str,
    domain: ConstructionDomain,
    expression: &Expr,
) -> Result<(), FactorError> {
    let literal = evaluate_parameter_literal(expression)
        .ok_or_else(|| contract("numeric parameter must be an Integer or Float literal"))?;
    match domain {
        ConstructionDomain::Any => {
            if matches!(
                operator,
                "eq_str" | "in_str" | "startswith" | "endswith" | "contains_str"
            ) && literal.as_exact_i64().is_none()
            {
                return Err(contract(format!(
                    "operator '{operator}' parameter '{name}' must be an exact integer or string literal"
                )));
            }
            if operator == "resample_calendar" && name == "freq" {
                let valid = literal
                    .as_exact_i64()
                    .and_then(crate::ast::decode_calendar_freq)
                    .is_some();
                if !valid {
                    return Err(contract(
                        "operator 'resample_calendar' parameter 'freq' must be one of \"1W\", \"1M\", or \"1Q\"",
                    ));
                }
            }
            if operator == "resample_calendar" && name == "agg" {
                let valid = literal
                    .as_exact_i64()
                    .and_then(crate::ast::decode_calendar_agg)
                    .is_some();
                if !valid {
                    return Err(contract(
                        "operator 'resample_calendar' parameter 'agg' must be one of \"last\", \"first\", \"sum\", \"mean\", \"std\", \"max\", \"min\", or \"prod\"",
                    ));
                }
            }
            Ok(())
        }
        ConstructionDomain::NormalizedFiniteF64 => {
            let value = literal.as_f64();
            if name == "halflife" {
                if value.is_finite() && value > 0.0 {
                    Ok(())
                } else {
                    Err(contract(format!(
                        "operator '{operator}' parameter 'halflife' must be finite and > 0, got {value}"
                    )))
                }
            } else if value.is_finite() {
                Ok(())
            } else {
                Err(FactorError::Numerical {
                    detail: format!("operator '{operator}' parameter '{name}' is non-finite"),
                })
            }
        }
        ConstructionDomain::PositiveWindowLiteral => match literal {
            ParameterLiteral::Integer(value) => {
                usize::try_from(value).map_err(|_| {
                    contract(format!(
                        "operator '{operator}' window must be an integer >= 1, got {value}"
                    ))
                })?;
                if value < 1 {
                    return Err(contract(format!(
                        "operator '{operator}' window must be an integer >= 1, got {value}"
                    )));
                }
                Ok(())
            }
            other if other.as_positive_window().is_some() => Ok(()),
            _ => Err(contract(format!(
                "operator '{operator}' window must be a finite integer literal >= 1"
            ))),
        },
        ConstructionDomain::NonnegativeFiniteParameter => {
            if matches!(
                name,
                "ddof"
                    | "clamp"
                    | "bias"
                    | "largest"
                    | "add_intercept"
                    | "log_cap"
                    | "exclude_self"
                    | "symmetric_eps"
            ) {
                match literal.as_exact_i64() {
                    Some(0 | 1) => Ok(()),
                    _ => Err(contract(format!(
                        "operator '{operator}' parameter '{name}' must be 0 or 1"
                    ))),
                }
            } else if operator == "str_slice"
                || matches!(name, "coef_idx" | "degree" | "lag_periods")
                || (operator == "ts_arma_resi" && matches!(name, "p" | "q"))
            {
                if literal.as_nonnegative_usize().is_some() {
                    Ok(())
                } else {
                    Err(contract(format!(
                        "operator '{operator}' parameter '{name}' must be a nonnegative exact integer"
                    )))
                }
            } else {
                let value = literal.as_exact_f64().ok_or_else(|| {
                    contract(format!(
                        "operator '{operator}' parameter '{name}' must be a nonnegative finite number"
                    ))
                })?;
                if value.is_finite() && value >= 0.0 {
                    Ok(())
                } else {
                    Err(contract(format!(
                        "operator '{operator}' parameter must be >= 0, got {value}"
                    )))
                }
            }
        }
        ConstructionDomain::ClosedUnitInterval => {
            let value = literal.as_f64();
            if value.is_finite() && (0.0..=1.0).contains(&value) {
                Ok(())
            } else {
                Err(contract(format!(
                    "operator '{operator}' quantile must be in [0,1], got {value}"
                )))
            }
        }
        ConstructionDomain::PositiveUnitInterval => {
            let value = literal.as_f64();
            if matches!(operator, "ts_hill" | "ts_gpd_gamma" | "ts_es") {
                if value.is_finite() && value > 0.0 && value < 1.0 {
                    Ok(())
                } else {
                    Err(contract(format!(
                        "operator '{operator}' parameter '{name}' must be strictly in (0,1), got {value}"
                    )))
                }
            } else if value.is_finite() && value > 0.0 && value <= 1.0 {
                Ok(())
            } else {
                Err(contract(format!(
                    "operator '{operator}' parameter '{name}' must be in (0,1], got {value}"
                )))
            }
        }
        ConstructionDomain::NonEmptyIdentifier => Err(contract(format!(
            "operator '{operator}' parameter '{name}' requires an identifier"
        ))),
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum ParameterLiteral {
    Integer(i64),
    Float(f64),
}

impl ParameterLiteral {
    pub(crate) fn as_f64(self) -> f64 {
        match self {
            Self::Integer(value) => value as f64,
            Self::Float(value) => value,
        }
    }

    pub(crate) fn as_exact_f64(self) -> Option<f64> {
        match self {
            Self::Integer(value) if value.unsigned_abs() <= (1_u64 << 53) => Some(value as f64),
            Self::Integer(_) => None,
            Self::Float(value) => Some(value),
        }
    }

    pub(crate) fn as_exact_i64(self) -> Option<i64> {
        match self {
            Self::Integer(value) => Some(value),
            Self::Float(value)
                if value.is_finite()
                    && value.fract() == 0.0
                    && value.abs() <= (1u64 << 53) as f64 =>
            {
                Some(value as i64)
            }
            Self::Float(_) => None,
        }
    }

    pub(crate) fn as_nonnegative_usize(self) -> Option<usize> {
        match self {
            Self::Integer(value) => usize::try_from(value).ok(),
            Self::Float(value)
                if value.is_finite()
                    && value >= 0.0
                    && value.fract() == 0.0
                    && value <= (1u64 << 53) as f64
                    && value <= usize::MAX as f64 =>
            {
                Some(value as usize)
            }
            Self::Float(_) => None,
        }
    }

    pub(crate) fn as_positive_window(self) -> Option<usize> {
        self.as_nonnegative_usize().filter(|value| *value >= 1)
    }
}

pub(crate) fn evaluate_parameter_literal(expression: &Expr) -> Option<ParameterLiteral> {
    enum Task<'a> {
        Visit(&'a Expr),
        FinishUnary(&'a Expr, &'a str),
        FinishBinary(&'a Expr, &'a str),
    }

    let mut tasks = vec![Task::Visit(expression)];
    let mut values = Vec::new();
    let mut cache: HashMap<*const Expr, ParameterLiteral> = HashMap::new();
    while let Some(task) = tasks.pop() {
        match task {
            Task::Visit(node) => {
                let ptr = std::ptr::from_ref(node);
                if let Some(&cached) = cache.get(&ptr) {
                    values.push(cached);
                    continue;
                }
                match node {
                    Expr::Literal(Literal::Integer(value)) => {
                        let literal = ParameterLiteral::Integer(*value);
                        cache.insert(ptr, literal);
                        values.push(literal);
                    }
                    Expr::Literal(Literal::Float(value)) => {
                        let literal = ParameterLiteral::Float(*value);
                        cache.insert(ptr, literal);
                        values.push(literal);
                    }
                    Expr::Unary { op, expr } if op == "neg" => {
                        tasks.push(Task::FinishUnary(node, op));
                        tasks.push(Task::Visit(expr));
                    }
                    Expr::Binary { left, op, right }
                        if matches!(op.as_str(), "add" | "sub" | "mul" | "div" | "pow") =>
                    {
                        tasks.push(Task::FinishBinary(node, op));
                        tasks.push(Task::Visit(right));
                        tasks.push(Task::Visit(left));
                    }
                    _ => return None,
                }
            }
            Task::FinishUnary(node, "neg") => {
                let value = values.pop()?;
                let result = match value {
                    ParameterLiteral::Integer(value) => {
                        ParameterLiteral::Integer(value.checked_neg()?)
                    }
                    ParameterLiteral::Float(value) => ParameterLiteral::Float(-value),
                };
                cache.insert(std::ptr::from_ref(node), result);
                values.push(result);
            }
            Task::FinishBinary(node, op) => {
                let right = values.pop()?;
                let left = values.pop()?;
                let combined = match (op, left, right) {
                    ("add", ParameterLiteral::Integer(left), ParameterLiteral::Integer(right)) => {
                        ParameterLiteral::Integer(left.checked_add(right)?)
                    }
                    ("sub", ParameterLiteral::Integer(left), ParameterLiteral::Integer(right)) => {
                        ParameterLiteral::Integer(left.checked_sub(right)?)
                    }
                    ("mul", ParameterLiteral::Integer(left), ParameterLiteral::Integer(right)) => {
                        ParameterLiteral::Integer(left.checked_mul(right)?)
                    }
                    ("add", left, right) => ParameterLiteral::Float(left.as_f64() + right.as_f64()),
                    ("sub", left, right) => ParameterLiteral::Float(left.as_f64() - right.as_f64()),
                    ("mul", left, right) => ParameterLiteral::Float(left.as_f64() * right.as_f64()),
                    ("div", left, right) => ParameterLiteral::Float(left.as_f64() / right.as_f64()),
                    ("pow", left, right) => ParameterLiteral::Float(crate::ast::power_f64(
                        left.as_f64(),
                        right.as_f64(),
                    )),
                    _ => return None,
                };
                cache.insert(std::ptr::from_ref(node), combined);
                values.push(combined);
            }
            _ => return None,
        }
    }
    (values.len() == 1)
        .then(|| values.first().copied())
        .flatten()
}

fn validate_field(
    value: &str,
    allow_frequency: bool,
) -> Result<(Frequency, String, String), FactorError> {
    let (frequency, basename, canonical) = if let Some((prefix, name)) = value.split_once(':') {
        if !allow_frequency || name.contains(':') {
            return Err(parse(format!("invalid field name '{value}'")));
        }
        let frequency = parse_freq(prefix)
            .ok_or_else(|| parse(format!("unknown frequency prefix '{prefix}'")))?;
        (
            frequency,
            name,
            format!("{}:{name}", super::ast::freq_str(frequency)),
        )
    } else if allow_frequency {
        (Frequency::D1, value, format!("1d:{value}"))
    } else {
        (Frequency::D1, value, value.to_string())
    };
    validate_identifier(basename).map_err(parse)?;
    Ok((frequency, basename.to_string(), canonical))
}

fn validate_identifier(value: &str) -> Result<(), String> {
    let mut characters = value.chars();
    let Some(first) = characters.next() else {
        return Err("identifier must be nonempty".to_string());
    };
    if !(first.is_ascii_alphabetic() || first == '_')
        || characters.any(|character| !(character.is_ascii_alphanumeric() || character == '_'))
    {
        return Err(format!("invalid identifier '{value}'"));
    }
    Ok(())
}

fn finer(left: Frequency, right: Frequency) -> Frequency {
    if frequency_rank(left) <= frequency_rank(right) {
        left
    } else {
        right
    }
}

fn frequency_rank(frequency: Frequency) -> u8 {
    match frequency {
        Frequency::M1 => 0,
        Frequency::M5 => 1,
        Frequency::M15 => 2,
        Frequency::M30 => 3,
        Frequency::H1 => 4,
        Frequency::H8 => 5,
        Frequency::D1 => 6,
        Frequency::W1 => 7,
        Frequency::MN1 => 8,
        Frequency::Q1 => 9,
    }
}

/// CR-201 §3.8 checked-frequency merge for a unary/binary/call/conditional
/// node. Literal-only (neutral) operands never decide the grid; a node with
/// non-neutral Q1 and non-neutral D1 operands fails closed. Non-Q1/non-D1
/// pairs keep the existing finer-family rule.
fn merge_frequency(
    left: (Frequency, bool),
    right: (Frequency, bool),
) -> Result<(Frequency, bool), FactorError> {
    match (left, right) {
        ((_, true), (_, true)) => Ok((Frequency::D1, true)),
        ((_, true), (frequency, false)) | ((frequency, false), (_, true)) => Ok((frequency, false)),
        ((left, false), (right, false)) if left == right => Ok((left, false)),
        ((left, false), (right, false)) if left == Frequency::Q1 || right == Frequency::Q1 => {
            let (from, to) = if left == Frequency::Q1 {
                (left, right)
            } else {
                (right, left)
            };
            Err(FactorError::FrequencyGuardrail { from, to })
        }
        ((left, false), (right, false)) => Ok((finer(left, right), false)),
    }
}

fn node_ptr(node: &Expr) -> usize {
    std::ptr::from_ref(node) as usize
}

fn contract(detail: impl Into<String>) -> FactorError {
    FactorError::ContractViolation {
        detail: detail.into(),
    }
}

fn parse(source: impl Into<String>) -> FactorError {
    FactorError::Parse {
        source: source.into(),
    }
}

fn resource(detail: impl Into<String>) -> FactorError {
    FactorError::ResourceLimit {
        detail: detail.into(),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::super::operator::{
        AllMissing, ArgSpec, BoundarySemantics, DomainSemantics, EmptyInput, NegativeValue,
        OperatorContract, OperatorDep, OperatorDepKind, OutputSpec, RankSemantics, RankStability,
        TieRule, ValueDomain, WindowFill, ZeroDivision,
    };
    use super::*;

    fn registry() -> OperatorRegistry {
        OperatorRegistry::platform()
    }

    fn column(name: &str) -> Arc<Expr> {
        Arc::new(Expr::Column(name.to_string()))
    }

    fn integer(value: i64) -> Arc<Expr> {
        Arc::new(Expr::Literal(Literal::Integer(value)))
    }

    fn assert_rejected(raw: Expr) {
        assert!(registry().check_expr(raw).is_err());
    }

    fn custom_contract(name: &str, dependencies: Vec<OperatorDep>) -> OperatorContract {
        OperatorContract {
            id: OperatorId::from_name_for_tests(name),
            aliases: Vec::new(),
            input_schema: vec![ArgSpec {
                name: "x".to_string(),
                dtype: ValueType::Scalar,
                is_parameter: false,
                optional: false,
            }],
            output_schema: OutputSpec {
                dtype: ValueType::Scalar,
                value_domain: ValueDomain::Numeric,
            },
            version: OperatorVersion::for_tests(1),
            dependencies,
            boundary: BoundarySemantics {
                window_fill: WindowFill::NaN,
                empty_input: EmptyInput::NaN,
                all_missing: AllMissing::NaN,
            },
            domain: DomainSemantics {
                zero_division: ZeroDivision::NaN,
                negative_value: NegativeValue::Allow,
            },
            rank_semantics: RankSemantics {
                tie_rule: TieRule::Average,
                rank_stability: RankStability::Stable,
            },
        }
    }

    #[test]
    fn expr_checked_construction_counterexamples() {
        let operators = registry();
        let checked = super::super::parser::parse_checked_expression(
            "ts_mean(1d:close, 5) + abs(1d:open)",
            &operators,
        )
        .expect("valid expression checks");
        assert_eq!(checked.root_type(), ValueType::Scalar);
        assert_eq!(checked.root_frequency(), Frequency::D1);
        assert_eq!(checked.referenced_fields().len(), 2);
        assert_eq!(checked.operator_construction_closure().len(), 3);

        // An operator may exist in the language without being executable.
        // Capability rejection is deliberately later than construction and
        // earlier than input binding.
        let declared = operators
            .check_expr(Expr::Call {
                name: "event_agg".to_string(),
                args: vec![column("close"), integer(5), integer(1), integer(1)],
            })
            .expect("declared-only expressions remain language-valid");
        assert_eq!(
            declared.require_executable(&operators),
            Err(FactorError::ContractViolation {
                detail: "operator 'event_agg' is declared-only: use DataSpec EventAggJoin for PIT event aggregations".to_string(),
            })
        );

        // Wrong raw variants and non-canonical raw spellings never survive
        // registry-bound construction.
        assert_rejected(Expr::Binary {
            left: column("close"),
            op: "ts_mean".to_string(),
            right: integer(5),
        });
        assert_rejected(Expr::Unary {
            op: "returns".to_string(),
            expr: column("close"),
        });
        assert_rejected(Expr::Binary {
            left: column("close"),
            op: "+".to_string(),
            right: column("open"),
        });

        // A Let owner dominates only its body. Reusing the same allocation
        // in a later sibling is an out-of-scope DAG edge, even though the
        // pointed-to node is structurally a valid column.
        let shared = column("close");
        assert!(matches!(
            operators.check_expr(Expr::Binary {
                left: Arc::new(Expr::Let {
                    name: "owned".to_string(),
                    binding: Arc::clone(&shared),
                    body: Arc::clone(&shared),
                }),
                op: "add".to_string(),
                right: shared,
            }),
            Err(FactorError::ResourceLimit { ref detail })
                if detail.contains("no active Let owner")
        ));

        // Type, identifier, grouping, literal, and parameter errors are all
        // construction errors, not evaluator discoveries.
        assert_rejected(Expr::Binary {
            left: column("close"),
            op: "add".to_string(),
            right: Arc::new(Expr::VectorInput("ohlc4".to_string())),
        });
        assert_rejected(Expr::Column("2d:close".to_string()));
        assert_rejected(Expr::Let {
            name: "bad-name".to_string(),
            binding: column("close"),
            body: column("close"),
        });
        assert_rejected(Expr::GroupBy {
            expr: column("close"),
            keys: Vec::new(),
        });
        assert_rejected(Expr::Literal(Literal::Float(f64::INFINITY)));
        assert_rejected(Expr::Call {
            name: "ts_mean".to_string(),
            args: vec![column("close"), integer(0)],
        });
        assert_rejected(Expr::Call {
            name: "ts_quantile".to_string(),
            args: vec![
                column("close"),
                integer(5),
                Arc::new(Expr::Literal(Literal::Float(1.1))),
            ],
        });

        // CR-100 removes the undefined optional n forms from current
        // construction while historical codecs retain replay ownership.
        assert_rejected(Expr::Call {
            name: "cs_zscore".to_string(),
            args: vec![column("close"), integer(5)],
        });
        assert_rejected(Expr::Call {
            name: "cs_cap_neu".to_string(),
            args: vec![column("close"), column("total_mv"), integer(5)],
        });
    }

    #[test]
    fn expr_checked_let_names_follow_lexical_scope() {
        let operators = registry();
        let inner_binding = integer(2);
        let shadowed = Expr::Let {
            name: "x".to_string(),
            binding: integer(1),
            body: Arc::new(Expr::Let {
                name: "x".to_string(),
                binding: Arc::clone(&inner_binding),
                body: inner_binding,
            }),
        };
        operators
            .check_expr(shadowed)
            .expect("an inner Let may shadow an outer binding");

        let sibling = |value| {
            let binding = integer(value);
            Arc::new(Expr::Let {
                name: "local".to_string(),
                binding: Arc::clone(&binding),
                body: binding,
            })
        };
        operators
            .check_expr(Expr::Binary {
                left: sibling(1),
                op: "add".to_string(),
                right: sibling(2),
            })
            .expect("same-named bindings in disjoint branches do not share a scope");

        let colliding_field = Arc::new(Expr::Column("1d:close".to_string()));
        assert!(matches!(
            operators.check_expr(Expr::Let {
                name: "close".to_string(),
                binding: Arc::clone(&colliding_field),
                body: colliding_field,
            }),
            Err(FactorError::Parse { ref source }) if source.contains("collides with a data field")
        ));
    }

    #[test]
    fn expr_checked_construction_closure_is_transitive_and_fail_closed() {
        let field_dependency = OperatorDep {
            kind: OperatorDepKind::Field(FieldName("1d:open".to_string())),
            reference: "operator-input".to_string(),
        };
        let leaf_dependency = OperatorDep {
            kind: OperatorDepKind::Operator(OperatorId::from_name_for_tests("leaf")),
            reference: "kernel".to_string(),
        };
        let mut operators = OperatorRegistry::empty_for_tests();
        operators
            .register(custom_contract("leaf", vec![field_dependency.clone()]))
            .expect("leaf descriptor");
        operators
            .register(custom_contract("parent", vec![leaf_dependency.clone()]))
            .expect("parent descriptor");
        let checked = operators
            .check_expr(Expr::Call {
                name: "parent".to_string(),
                args: vec![integer(1)],
            })
            .expect("transitive descriptor closure");
        let closure = checked
            .operator_construction_closure()
            .iter()
            .map(|entry| entry.operator().0.as_str())
            .collect::<Vec<_>>();
        assert_eq!(closure, vec!["leaf", "parent"]);
        assert_eq!(
            checked
                .referenced_fields()
                .iter()
                .map(|field| field.0.as_str())
                .collect::<Vec<_>>(),
            vec!["1d:open"]
        );

        let mut missing = OperatorRegistry::empty_for_tests();
        missing
            .register(custom_contract("parent", vec![leaf_dependency.clone()]))
            .expect("forward dependency is checked at construction");
        assert!(matches!(
            missing.check_expr(Expr::Call {
                name: "parent".to_string(),
                args: vec![integer(1)],
            }),
            Err(FactorError::UnknownOperator { ref name }) if name == "leaf"
        ));

        let mut cyclic = OperatorRegistry::empty_for_tests();
        cyclic
            .register(custom_contract(
                "left",
                vec![OperatorDep {
                    kind: OperatorDepKind::Operator(OperatorId::from_name_for_tests("right")),
                    reference: "kernel".to_string(),
                }],
            ))
            .expect("forward dependency");
        cyclic
            .register(custom_contract(
                "right",
                vec![OperatorDep {
                    kind: OperatorDepKind::Operator(OperatorId::from_name_for_tests("left")),
                    reference: "kernel".to_string(),
                }],
            ))
            .expect("cycle is checked only when referenced");
        assert!(matches!(
            cyclic.check_expr(Expr::Call {
                name: "left".to_string(),
                args: vec![integer(1)],
            }),
            Err(FactorError::ContractViolation { ref detail }) if detail.contains("cycle")
        ));

        let mut duplicate = OperatorRegistry::empty_for_tests();
        duplicate
            .register(custom_contract(
                "duplicate",
                vec![field_dependency.clone(), field_dependency],
            ))
            .expect("duplicate dependency is checked when referenced");
        assert!(matches!(
            duplicate.check_expr(Expr::Call {
                name: "duplicate".to_string(),
                args: vec![integer(1)],
            }),
            Err(FactorError::ContractViolation { ref detail })
                if detail.contains("duplicate dependency rows")
        ));

        let mut conflicting = OperatorRegistry::empty_for_tests();
        conflicting
            .register(custom_contract(
                "conflicting",
                vec![
                    OperatorDep {
                        kind: OperatorDepKind::Field(FieldName("1d:open".to_string())),
                        reference: "first-owner".to_string(),
                    },
                    OperatorDep {
                        kind: OperatorDepKind::Field(FieldName("1d:open".to_string())),
                        reference: "second-owner".to_string(),
                    },
                ],
            ))
            .expect("conflicting dependency is checked when referenced");
        assert!(matches!(
            conflicting.check_expr(Expr::Call {
                name: "conflicting".to_string(),
                args: vec![integer(1)],
            }),
            Err(FactorError::ContractViolation { ref detail })
                if detail.contains("conflicting dependency rows")
        ));
    }

    #[test]
    fn cr201_q1_checked_frequency_propagation() {
        let operators = registry();
        let checked = super::super::parser::parse_checked_expression(
            "abs(ts_delay(1q:equity_parent_q, 4)) + 1e-12",
            &operators,
        )
        .expect("pure-Q1 expression checks");
        assert_eq!(checked.root_frequency(), Frequency::Q1);
        assert_eq!(checked.root_type(), ValueType::Scalar);

        let mixed = super::super::parser::parse_checked_expression(
            "1q:equity_parent_q + 1d:close",
            &operators,
        );
        assert!(matches!(
            mixed,
            Err(FactorError::FrequencyGuardrail {
                from: Frequency::Q1,
                to: Frequency::D1,
            })
        ));

        let aligned = super::super::parser::parse_checked_expression(
            "align(1q:equity_parent_q, asof_prev_quarter_v1, 1d)",
            &operators,
        )
        .expect("declared Q1 to D1 alignment checks");
        assert_eq!(aligned.root_frequency(), Frequency::D1);

        for target in ["1w", "1mn"] {
            let expression = format!("align(1q:equity_parent_q, asof_prev_quarter_v1, {target})");
            assert!(matches!(
                super::super::parser::parse_checked_expression(&expression, &operators),
                Err(FactorError::FrequencyGuardrail {
                    from: Frequency::Q1,
                    to: Frequency::W1 | Frequency::MN1,
                })
            ));
        }

        assert!(matches!(
            super::super::parser::parse_checked_expression(
                "align(1q:equity_parent_q, asof_prev_quarter_v1, 1q)",
                &operators,
            ),
            Err(FactorError::FrequencyGuardrail {
                from: Frequency::Q1,
                to: Frequency::Q1,
            })
        ));

        for unsupported in ["align(1d:close, asof_prev_quarter_v1, 1y)", "1y:close"] {
            assert!(matches!(
                super::super::parser::parse_checked_expression(unsupported, &operators),
                Err(FactorError::Parse { .. })
            ));
        }
    }
}
