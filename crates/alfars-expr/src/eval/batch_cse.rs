//! Cross-factor structural CSE DAG evaluator and memory-bounded parallel scheduler (Wave 6A).
//!
//! Structurally deduplicates identical AST subtrees across an entire batch of
//! `PreparedEvalRequest`s sharing one bound `Panel`, executes `entry_hygiene` and
//! participation-mask construction ONCE, keeps literals (`Const(f64)`) and full-panel
//! columns (`Borrowed(ArrayView2)`) zero-copy, frees intermediate matrices eagerly as
//! soon as their last consumer completes, and schedules ready DAG nodes in depth/LJF
//! priority order with inner-kernel Rayon suppressed to eliminate nested oversubscription.
#![allow(
    clippy::needless_range_loop,
    reason = "index-heavy DAG interning, consumer refcount, and scheduler loops"
)]

use std::cmp::Ordering as CmpOrdering;
use std::collections::{BTreeMap, BinaryHeap, HashMap};
use std::sync::{Arc, Mutex, RwLock, mpsc};

use ahash::AHashMap;
use alfars_contracts::market::missing::MissingReason;
use alfars_core::ids::FieldName;
use alfars_data::Panel;
use ndarray::{Array2, ArrayView2};

use crate::ast::{Expr, Literal, ValueType, split_field};
use crate::error::FactorError;
use crate::kernels::disable_inner_parallelism;

use super::factor_value::{
    FactorValue, ensure_leaf_frequencies, first_non_generic_missing_reason, operator_output_hygiene,
};
use super::ops_panel::PanelOpOutput;
use super::types::{
    EvalCtx, EvalEngine, EvalResult, ExprInput, PreparedEvalRequest, ScalarArg,
    StringLiteralLookup, ensure_constructible_leaves, mask_nonmembers, materialize_const,
};

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum DagKey {
    LitBool(bool),
    LitInt(i64),
    LitFloat(u64),
    LitNull,
    Column(String),
    Unary(String, usize),
    Binary(String, usize, usize),
    Call(String, Vec<usize>),
    Conditional(usize, usize, usize),
}

enum DagOp {
    Literal(f64),
    Column(String),
    Unary {
        op: String,
        child: usize,
    },
    Binary {
        op: String,
        left: usize,
        right: usize,
    },
    Call {
        name: String,
        args: Vec<Arc<Expr>>,
        child_ids: Vec<usize>,
    },
    Conditional {
        cond: usize,
        then_id: usize,
        else_id: usize,
    },
}

struct DagNode {
    op: DagOp,
    /// Deduplicated child node indices (matching parent edge & consumer refcount).
    unique_children: Vec<usize>,
    /// Unique parent node indices waiting on this node.
    parents: Vec<usize>,
    depth: usize,
    est_cost: u32,
    crit_cost: u32,
    /// Requests whose terminal node is this DAG node: `(req_idx, negated_outer_sign)`.
    roots: Vec<(usize, bool)>,
    used_as_terminal: bool,
}

#[derive(Clone)]
enum DagValue<'a> {
    Const(f64),
    Borrowed(ArrayView2<'a, f64>),
    Owned(Arc<Array2<f64>>),
}

impl<'a> DagValue<'a> {
    #[inline]
    fn to_scalar_arg(&self) -> ScalarArg<'a> {
        match self {
            Self::Const(v) => ScalarArg::Const(*v),
            Self::Borrowed(v) => ScalarArg::Borrowed(*v),
            Self::Owned(a) => ScalarArg::Owned(Arc::clone(a)),
        }
    }

    fn has_inf(&self) -> bool {
        match self {
            Self::Const(v) => v.is_infinite(),
            Self::Borrowed(v) => v.iter().any(|x| x.is_infinite()),
            Self::Owned(a) => a.iter().any(|x| x.is_infinite()),
        }
    }

    fn into_owned_matrix(self, n_rows: usize, n_instr: usize) -> Result<Array2<f64>, FactorError> {
        match self {
            Self::Const(c) => materialize_const(c, n_rows, n_instr),
            Self::Borrowed(v) => Ok(v.to_owned()),
            Self::Owned(arc) => Ok(Arc::try_unwrap(arc).unwrap_or_else(|a| (*a).clone())),
        }
    }
}

#[derive(Clone)]
enum NodeSlot<'a> {
    Empty,
    Ready {
        value: DagValue<'a>,
        has_any_inf: bool,
    },
    Failed(FactorError),
}

#[derive(Clone, Copy, Eq, PartialEq)]
struct ReadyItem {
    depth: usize,
    crit_cost: u32,
    node_id: usize,
}

impl Ord for ReadyItem {
    fn cmp(&self, other: &Self) -> CmpOrdering {
        self.depth
            .cmp(&other.depth)
            .then_with(|| self.crit_cost.cmp(&other.crit_cost))
            .then_with(|| other.node_id.cmp(&self.node_id))
    }
}

impl PartialOrd for ReadyItem {
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
        Some(self.cmp(other))
    }
}

struct SchedulerState<'a> {
    slots: Vec<NodeSlot<'a>>,
    remaining_deps: Vec<usize>,
    remaining_consumers: Vec<usize>,
    ready: BinaryHeap<ReadyItem>,
    active_workers: usize,
}

fn estimate_op_cost(op: &DagOp) -> u32 {
    match op {
        DagOp::Literal(_) | DagOp::Column(_) => 0,
        DagOp::Unary { .. } | DagOp::Binary { .. } | DagOp::Conditional { .. } => 5,
        DagOp::Call { name, .. } => match name.as_str() {
            "ts_regresi" | "ts_regresi2" | "ts_regresi3" | "ts_regbeta2" | "ts_regbeta3" => 200,
            "ts_correlation" | "ts_cov" | "ts_regbeta" | "ts_slope" | "ts_resi" | "ts_rsquare"
            | "ts_ols_slope" | "ts_ols_intercept" | "sma" | "ema" | "ts_ema_var" => 80,
            "ts_decay_linear" | "ts_wma" | "ts_decay_exp" | "ts_std" | "ts_quantile"
            | "ts_median" | "ts_rank" | "ts_product" | "ts_max" | "ts_min" | "ts_argmax"
            | "ts_argmin" | "ts_skew" | "ts_kurt" | "group_neutralize" | "group_demean"
            | "group_mean" | "group_std" | "group_rank" | "cs_zscore" | "cs_rank_pct"
            | "cs_rank" | "cs_rank_gauss" => 40,
            "ts_sum" | "ts_mean" | "ts_cond_count" | "ts_cond_sum" | "ts_cond_mean" => 20,
            _ => 15,
        },
    }
}

struct CseDag {
    nodes: Vec<DagNode>,
    intern: AHashMap<DagKey, usize>,
}

impl CseDag {
    fn new() -> Self {
        Self {
            nodes: Vec::new(),
            intern: AHashMap::new(),
        }
    }

    /// Intern an expression subtree into the shared CSE DAG.
    /// Returns `None` if the expression contains non-scalar-panel nodes (`Vector*`/`Align`/`GroupBy`).
    fn intern_expr(&mut self, root: &Expr) -> Option<usize> {
        enum Frame<'e> {
            Enter(&'e Expr),
            Exit(&'e Expr),
        }

        let mut local_ids: AHashMap<*const Expr, usize> = AHashMap::new();
        let mut stack = vec![Frame::Enter(root)];
        while let Some(frame) = stack.pop() {
            match frame {
                Frame::Enter(node) => {
                    let ptr = node as *const Expr;
                    if local_ids.contains_key(&ptr) {
                        continue;
                    }
                    match node {
                        Expr::VectorInput(_)
                        | Expr::VectorReduce { .. }
                        | Expr::VectorIndex { .. }
                        | Expr::Align { .. }
                        | Expr::GroupBy { .. } => return None,
                        Expr::Let { body, .. } => {
                            stack.push(Frame::Exit(node));
                            stack.push(Frame::Enter(body.as_ref()));
                        }
                        Expr::Literal(_) | Expr::Column(_) => {
                            stack.push(Frame::Exit(node));
                        }
                        Expr::Unary { expr, .. } => {
                            stack.push(Frame::Exit(node));
                            stack.push(Frame::Enter(expr.as_ref()));
                        }
                        Expr::Binary { left, right, .. } => {
                            stack.push(Frame::Exit(node));
                            stack.push(Frame::Enter(right.as_ref()));
                            stack.push(Frame::Enter(left.as_ref()));
                        }
                        Expr::Call { args, .. } => {
                            stack.push(Frame::Exit(node));
                            for arg in args.iter().rev() {
                                stack.push(Frame::Enter(arg.as_ref()));
                            }
                        }
                        Expr::Conditional {
                            condition,
                            then_expr,
                            else_expr,
                        } => {
                            stack.push(Frame::Exit(node));
                            stack.push(Frame::Enter(else_expr.as_ref()));
                            stack.push(Frame::Enter(then_expr.as_ref()));
                            stack.push(Frame::Enter(condition.as_ref()));
                        }
                    }
                }
                Frame::Exit(node) => {
                    let ptr = node as *const Expr;
                    if local_ids.contains_key(&ptr) {
                        continue;
                    }
                    let id = match node {
                        Expr::Let { body, .. } => {
                            *local_ids.get(&(body.as_ref() as *const Expr))?
                        }
                        Expr::Literal(lit) => {
                            let (key, val) = match *lit {
                                Literal::Boolean(b) => {
                                    (DagKey::LitBool(b), if b { 1.0 } else { 0.0 })
                                }
                                Literal::Integer(v) => (DagKey::LitInt(v), v as f64),
                                Literal::Float(v) => (DagKey::LitFloat(v.to_bits()), v),
                                Literal::Null => (DagKey::LitNull, f64::NAN),
                            };
                            self.intern_node(key, DagOp::Literal(val), Vec::new())
                        }
                        Expr::Column(field) => {
                            let key = DagKey::Column(field.clone());
                            self.intern_node(key, DagOp::Column(field.clone()), Vec::new())
                        }
                        Expr::Unary { op, expr } => {
                            let child = *local_ids.get(&(expr.as_ref() as *const Expr))?;
                            let key = DagKey::Unary(op.clone(), child);
                            self.intern_node(
                                key,
                                DagOp::Unary {
                                    op: op.clone(),
                                    child,
                                },
                                vec![child],
                            )
                        }
                        Expr::Binary { left, op, right } => {
                            let l = *local_ids.get(&(left.as_ref() as *const Expr))?;
                            let r = *local_ids.get(&(right.as_ref() as *const Expr))?;
                            let key = DagKey::Binary(op.clone(), l, r);
                            let children = if l == r { vec![l] } else { vec![l, r] };
                            self.intern_node(
                                key,
                                DagOp::Binary {
                                    op: op.clone(),
                                    left: l,
                                    right: r,
                                },
                                children,
                            )
                        }
                        Expr::Call { name, args } => {
                            let mut child_ids = Vec::with_capacity(args.len());
                            for arg in args {
                                child_ids.push(*local_ids.get(&(arg.as_ref() as *const Expr))?);
                            }
                            let mut unique_children = child_ids.clone();
                            unique_children.sort_unstable();
                            unique_children.dedup();
                            let key = DagKey::Call(name.clone(), child_ids.clone());
                            self.intern_node(
                                key,
                                DagOp::Call {
                                    name: name.clone(),
                                    args: args.clone(),
                                    child_ids,
                                },
                                unique_children,
                            )
                        }
                        Expr::Conditional {
                            condition,
                            then_expr,
                            else_expr,
                        } => {
                            let c = *local_ids.get(&(condition.as_ref() as *const Expr))?;
                            let t = *local_ids.get(&(then_expr.as_ref() as *const Expr))?;
                            let e = *local_ids.get(&(else_expr.as_ref() as *const Expr))?;
                            let key = DagKey::Conditional(c, t, e);
                            let mut unique_children = vec![c, t, e];
                            unique_children.sort_unstable();
                            unique_children.dedup();
                            self.intern_node(
                                key,
                                DagOp::Conditional {
                                    cond: c,
                                    then_id: t,
                                    else_id: e,
                                },
                                unique_children,
                            )
                        }
                        Expr::VectorInput(_)
                        | Expr::VectorReduce { .. }
                        | Expr::VectorIndex { .. }
                        | Expr::Align { .. }
                        | Expr::GroupBy { .. } => return None,
                    };
                    local_ids.insert(ptr, id);
                }
            }
        }
        local_ids.get(&(root as *const Expr)).copied()
    }

    fn intern_node(&mut self, key: DagKey, op: DagOp, unique_children: Vec<usize>) -> usize {
        if let Some(&existing) = self.intern.get(&key) {
            return existing;
        }
        let id = self.nodes.len();
        let depth = unique_children
            .iter()
            .map(|&c| self.nodes[c].depth + 1)
            .max()
            .unwrap_or(0);
        let est_cost = estimate_op_cost(&op);
        for &child in &unique_children {
            self.nodes[child].parents.push(id);
        }
        self.nodes.push(DagNode {
            op,
            unique_children,
            parents: Vec::new(),
            depth,
            est_cost,
            crit_cost: est_cost,
            roots: Vec::new(),
            used_as_terminal: false,
        });
        self.intern.insert(key, id);
        id
    }

    fn compute_critical_paths(&mut self) {
        // Nodes are already in valid topological order (children always have smaller ids than parents).
        for id in (0..self.nodes.len()).rev() {
            let max_parent = self.nodes[id]
                .parents
                .iter()
                .map(|&p| self.nodes[p].crit_cost)
                .max()
                .unwrap_or(0);
            self.nodes[id].crit_cost = self.nodes[id].est_cost.saturating_add(max_parent);
        }
    }
}

fn batch_compatible(requests: &[PreparedEvalRequest]) -> Option<&Panel> {
    let first = requests.first()?;
    if first.window.is_some() || first.inputs.len() != 1 {
        return None;
    }
    let ExprInput::Panel(first_panel) = &first.inputs[0] else {
        return None;
    };
    let panel_ptr = std::ptr::from_ref(first_panel.as_ref());
    for req in requests.iter().skip(1) {
        if req.window.is_some()
            || req.inputs.len() != 1
            || req.market != first.market
            || req.calendar_days != first.calendar_days
            || req.participation != first.participation
            || req.dense_participation != first.dense_participation
        {
            return None;
        }
        let ExprInput::Panel(p) = &req.inputs[0] else {
            return None;
        };
        if !std::ptr::eq(std::ptr::from_ref(p.as_ref()), panel_ptr) {
            return None;
        }
    }
    Some(first_panel.as_ref())
}

fn check_composed_missing_fast(
    expr: &Expr,
    non_generic: &AHashMap<String, (usize, MissingReason)>,
) -> Result<(), FactorError> {
    if non_generic.is_empty() || matches!(expr, Expr::Column(_)) {
        return Ok(());
    }
    let mut stack = vec![expr];
    let mut visited = ahash::AHashSet::new();
    while let Some(node) = stack.pop() {
        if !visited.insert(node as *const Expr) {
            continue;
        }
        if let Expr::Column(field) = node {
            let (_, name) = split_field(field);
            if let Some((offset, reason)) = non_generic.get(name) {
                return Err(FactorError::ContractViolation {
                    detail: format!(
                        "scalar field '{name}' has MissingReason::{reason:?} at offset {offset}; composed scalar expressions have no reason-preserving output carrier"
                    ),
                });
            }
        }
        if let Expr::Let { body, .. } = node {
            stack.push(body.as_ref());
        } else {
            node.for_each_child_rev(|child| stack.push(child.as_ref()));
        }
    }
    Ok(())
}

fn strip_terminal_sign(mut expr: &Expr) -> (&Expr, bool) {
    let mut negated = false;
    loop {
        match expr {
            Expr::Let { body, .. } => expr = body.as_ref(),
            Expr::Unary { op, expr: inner } if op == "neg" => {
                negated = !negated;
                expr = inner.as_ref();
            }
            _ => return (expr, negated),
        }
    }
}

fn finalize_root_matrix(
    raw: DagValue<'_>,
    has_any_inf: bool,
    negated: bool,
    ctx: &EvalCtx<'_>,
) -> Result<Array2<f64>, FactorError> {
    let n_rows = ctx.rows.len();
    let n_instr = ctx.instruments.len();
    if !ctx.has_participation() {
        if has_any_inf {
            return Err(FactorError::Numerical {
                detail: "inf produced by operator kernel".to_string(),
            });
        }
        let mut mat = raw.into_owned_matrix(n_rows, n_instr)?;
        if negated {
            for v in &mut mat {
                *v = -*v;
            }
        }
        return Ok(mat);
    }
    let mut mat = raw.into_owned_matrix(n_rows, n_instr)?;
    mask_nonmembers(&mut mat, ctx);
    if has_any_inf {
        operator_output_hygiene(mat.iter().copied())?;
    }
    if negated {
        for v in &mut mat {
            *v = -*v;
        }
    }
    Ok(mat)
}

impl EvalEngine {
    /// Core cross-factor structural CSE DAG execution engine.
    ///
    /// Executes all batch-compatible scalar panel requests in a single deduplicated DAG,
    /// calling `map_root(req_idx, request, ctx, Result<Array2<f64>, FactorError>)` on
    /// worker threads as each root finishes, and delivering results to `consume(req_idx, T)`
    /// in deterministic `0..requests.len()` order.
    fn run_batch_cse_core<T, E, F, C>(
        &self,
        requests: &[PreparedEvalRequest],
        max_threads: Option<usize>,
        map_root: F,
        mut consume: C,
    ) -> Result<(), E>
    where
        T: Send,
        E: Send,
        F: Fn(
                usize,
                &PreparedEvalRequest,
                Option<&EvalCtx<'_>>,
                Result<Array2<f64>, FactorError>,
            ) -> Result<T, E>
            + Sync,
        C: FnMut(usize, T) -> Result<(), E>,
    {
        let total_reqs = requests.len();
        if total_reqs == 0 {
            return Ok(());
        }

        let Some(scalar_panel) = batch_compatible(requests) else {
            let _guard = (max_threads == Some(1)).then(disable_inner_parallelism);
            for (idx, req) in requests.iter().enumerate() {
                let res = self.eval_single_matrix_checked(req);
                let mapped = map_root(idx, req, None, res)?;
                consume(idx, mapped)?;
            }
            return Ok(());
        };

        let first = &requests[0];
        let panel_market = scalar_panel.version().calendar().market();
        if first.market != panel_market {
            let err = FactorError::ContractViolation {
                detail: format!(
                    "EvalRequest market {:?} does not match bound PanelVersion calendar market {:?}",
                    first.market, panel_market
                ),
            };
            for (idx, req) in requests.iter().enumerate() {
                let mapped = map_root(idx, req, None, Err(err.clone()))?;
                consume(idx, mapped)?;
            }
            return Ok(());
        }

        // Build shared EvalCtx ONCE (participation dense mask + merged string literals).
        let mut merged_strings: AHashMap<i64, Arc<str>> = AHashMap::new();
        for req in requests {
            for (&h, s) in req.expression.string_literals() {
                merged_strings.entry(h).or_insert_with(|| Arc::clone(s));
            }
        }

        let rows = scalar_panel.dates().to_vec();
        let instruments = scalar_panel.instruments().to_vec();
        let (participation_mask, participation_min_count) =
            match build_shared_participation_mask(first, &rows, &instruments) {
                Ok(pair) => pair,
                Err(err) => {
                    for (idx, req) in requests.iter().enumerate() {
                        let mapped = map_root(idx, req, None, Err(err.clone()))?;
                        consume(idx, mapped)?;
                    }
                    return Ok(());
                }
            };

        let full_n_instr = instruments.len();
        let ctx = EvalCtx {
            rows,
            instruments,
            scalar_panel,
            vector_fields: HashMap::new(),
            neighbor: None,
            participation: first.participation.as_ref(),
            participation_mask,
            participation_min_count,
            full_n_instr,
            row_offset: 0,
            column_offset: 0,
            partition_history: None,
            progress: None,
            calendar_days: first.calendar_days.clone(),
            string_literals: StringLiteralLookup::Batch(&merged_strings),
            derived_labels: RwLock::new(AHashMap::new()),
        };

        // Run entry_hygiene ONCE across the shared panel.
        let hygiene_err = Self::entry_hygiene(&ctx).err();

        // Pre-scan missing reasons ONCE across all panel fields.
        let mut non_generic_missing: AHashMap<String, (usize, MissingReason)> = AHashMap::new();
        if hygiene_err.is_none() {
            for field in scalar_panel.fields() {
                if let Ok(reasons) = scalar_panel.field_missing(field)
                    && let Some((offset, reason)) = first_non_generic_missing_reason(reasons)
                {
                    non_generic_missing
                        .insert(field.as_str().to_string(), (offset, reason.clone()));
                }
            }
        }

        let panel_freq = scalar_panel.version().frequency();
        let has_part = ctx.has_participation();
        let mut dag = CseDag::new();
        let mut pre_outcomes: Vec<Option<Result<Array2<f64>, FactorError>>> =
            (0..total_reqs).map(|_| None).collect();
        let mut fallback_indices: Vec<usize> = Vec::new();
        let mut dag_root_count = 0usize;

        for (idx, req) in requests.iter().enumerate() {
            if let Err(err) = req
                .expression
                .require_executable(&self.registry)
                .and_then(|()| ensure_constructible_leaves(&req.expression))
                .and_then(|()| ensure_leaf_frequencies(req.expression.normalized(), panel_freq))
                .and_then(|()| {
                    for requirement in &req.required_inputs {
                        match requirement.dtype() {
                            ValueType::Scalar => {
                                let (_, name) = split_field(requirement.field().as_str());
                                if name == "symbol" {
                                    continue;
                                }
                                scalar_panel
                                    .field_values(&FieldName::new(name))
                                    .map_err(|_| FactorError::Lookup {
                                        kind: crate::error::ReferenceKind::Contract,
                                        key: format!("scalar field '{name}' not in inputs"),
                                    })?;
                            }
                            ValueType::Vector => {
                                return Err(FactorError::Lookup {
                                    kind: crate::error::ReferenceKind::Contract,
                                    key: format!(
                                        "vector field '{}' not in inputs",
                                        requirement.field().as_str()
                                    ),
                                });
                            }
                        }
                    }
                    Ok(())
                })
                .and_then(|()| match &hygiene_err {
                    Some(e) => Err(e.clone()),
                    None => Ok(()),
                })
                .and_then(|()| {
                    check_composed_missing_fast(req.expression.normalized(), &non_generic_missing)
                })
            {
                pre_outcomes[idx] = Some(Err(err));
                continue;
            }

            let (target_expr, negated) = if has_part {
                strip_terminal_sign(req.expression.normalized())
            } else {
                (req.expression.normalized(), false)
            };
            if let Some(root_id) = dag.intern_expr(target_expr) {
                dag.nodes[root_id].roots.push((idx, negated));
                dag.nodes[root_id].used_as_terminal = true;
                dag_root_count += 1;
            } else {
                fallback_indices.push(idx);
            }
        }

        // Handle any non-scalar fallback expressions serially before DAG dispatch.
        for idx in fallback_indices {
            pre_outcomes[idx] = Some(self.eval_single_matrix_checked(&requests[idx]));
        }

        if dag_root_count == 0 {
            for (idx, outcome) in pre_outcomes.into_iter().enumerate() {
                let res = outcome.unwrap_or_else(|| {
                    Err(FactorError::ContractViolation {
                        detail: "missing batch outcome".into(),
                    })
                });
                let mapped = map_root(idx, &requests[idx], Some(&ctx), res)?;
                consume(idx, mapped)?;
            }
            return Ok(());
        }

        dag.compute_critical_paths();
        let n_nodes = dag.nodes.len();
        let mut slots: Vec<NodeSlot<'_>> = (0..n_nodes).map(|_| NodeSlot::Empty).collect();
        let mut remaining_deps: Vec<usize> =
            dag.nodes.iter().map(|n| n.unique_children.len()).collect();
        let mut remaining_consumers: Vec<usize> = dag
            .nodes
            .iter()
            .map(|n| n.parents.len() + n.roots.len())
            .collect();
        let mut ready: BinaryHeap<ReadyItem> = BinaryHeap::new();

        // Pre-populate zero-cost leaves (Literal constants and Borrowed columns).
        let mut pre_leaf_roots: Vec<(usize, Result<Array2<f64>, FactorError>)> = Vec::new();
        for id in 0..n_nodes {
            if !dag.nodes[id].unique_children.is_empty() {
                continue;
            }
            let leaf_res: Result<(DagValue<'_>, bool), FactorError> = match &dag.nodes[id].op {
                DagOp::Literal(v) => Ok((DagValue::Const(*v), v.is_infinite())),
                DagOp::Column(field) => match Self::eval_column_leaf(field, &ctx) {
                    Ok(EvalResult::Borrowed(v)) => Ok((DagValue::Borrowed(v), false)),
                    Ok(EvalResult::Scalar(a)) => Ok((DagValue::Owned(a), false)),
                    Ok(EvalResult::Const(v)) => Ok((DagValue::Const(v), v.is_infinite())),
                    Ok(EvalResult::Vector(_)) => Err(FactorError::ContractViolation {
                        detail: "vector column in scalar batch CSE".into(),
                    }),
                    Err(e) => Err(e),
                },
                _ => {
                    ready.push(ReadyItem {
                        depth: dag.nodes[id].depth,
                        crit_cost: dag.nodes[id].crit_cost,
                        node_id: id,
                    });
                    continue;
                }
            };
            match leaf_res {
                Ok((val, has_inf)) => {
                    if !dag.nodes[id].roots.is_empty() {
                        for &(req_idx, negated) in &dag.nodes[id].roots {
                            remaining_consumers[id] -= 1;
                            let root_mat =
                                finalize_root_matrix(val.clone(), has_inf, negated, &ctx);
                            pre_leaf_roots.push((req_idx, root_mat));
                        }
                    }
                    if remaining_consumers[id] > 0 {
                        slots[id] = NodeSlot::Ready {
                            value: val,
                            has_any_inf: has_inf,
                        };
                    }
                    for &p in &dag.nodes[id].parents {
                        remaining_deps[p] -= 1;
                        if remaining_deps[p] == 0 {
                            ready.push(ReadyItem {
                                depth: dag.nodes[p].depth,
                                crit_cost: dag.nodes[p].crit_cost,
                                node_id: p,
                            });
                        }
                    }
                }
                Err(err) => {
                    for &(req_idx, _) in &dag.nodes[id].roots {
                        remaining_consumers[id] -= 1;
                        pre_leaf_roots.push((req_idx, Err(err.clone())));
                    }
                    if remaining_consumers[id] > 0 {
                        slots[id] = NodeSlot::Failed(err);
                    }
                    for &p in &dag.nodes[id].parents {
                        remaining_deps[p] -= 1;
                        if remaining_deps[p] == 0 {
                            ready.push(ReadyItem {
                                depth: dag.nodes[p].depth,
                                crit_cost: dag.nodes[p].crit_cost,
                                node_id: p,
                            });
                        }
                    }
                }
            }
        }
        for (req_idx, res) in pre_leaf_roots {
            pre_outcomes[req_idx] = Some(res);
        }

        let eff_workers = max_threads
            .unwrap_or_else(rayon::current_num_threads)
            .max(1);

        // Single-threaded execution path (max_threads == Some(1), tiny DAG, or single
        // isolated expression where inner kernel Rayon parallelism wins over DAG parallelism).
        let single_expr_inner_par = total_reqs == 1
            && dag.nodes.len() <= 16
            && eff_workers == rayon::current_num_threads()
            && eff_workers > 1;
        if eff_workers == 1 || ready.is_empty() || single_expr_inner_par {
            let _guard = (eff_workers == 1).then(disable_inner_parallelism);
            let mut state = SchedulerState {
                slots,
                remaining_deps,
                remaining_consumers,
                ready,
                active_workers: 1,
            };
            let mut ready_results: Vec<Option<Result<Array2<f64>, FactorError>>> = pre_outcomes;
            while let Some(item) = state.ready.pop() {
                let node_id = item.node_id;
                let outcome = self.eval_dag_node(node_id, &dag.nodes[node_id], &state.slots, &ctx);
                let mut raw_roots = Vec::new();
                finish_dag_node(node_id, outcome, &dag, &mut state, &mut raw_roots);
                for (req_idx, raw_res) in raw_roots {
                    let mat_res = raw_res.and_then(|(val, has_inf, negated)| {
                        finalize_root_matrix(val, has_inf, negated, &ctx)
                    });
                    ready_results[req_idx] = Some(mat_res);
                }
            }
            for (idx, res_opt) in ready_results.into_iter().enumerate() {
                let res = res_opt.unwrap_or_else(|| {
                    Err(FactorError::ContractViolation {
                        detail: "DAG root produced no result".into(),
                    })
                });
                let mapped = map_root(idx, &requests[idx], Some(&ctx), res)?;
                consume(idx, mapped)?;
            }
            return Ok(());
        }

        // Parallel DAG scheduler: non-blocking work-stealing over Rayon with ordered consumption.
        let state = Mutex::new(SchedulerState {
            slots,
            remaining_deps,
            remaining_consumers,
            ready,
            active_workers: 0,
        });
        let (tx, rx) = mpsc::channel::<(usize, Result<T, E>)>();
        let mut buffered: BTreeMap<usize, Result<T, E>> = BTreeMap::new();
        let mut next_consume = 0usize;
        for (idx, opt) in pre_outcomes.into_iter().enumerate() {
            if let Some(res) = opt {
                buffered.insert(idx, map_root(idx, &requests[idx], Some(&ctx), res));
            }
        }
        while let Some(entry) = buffered.remove(&next_consume) {
            consume(next_consume, entry?)?;
            next_consume += 1;
        }

        let consume_stream = |rx: mpsc::Receiver<(usize, Result<T, E>)>,
                              buffered: &mut BTreeMap<usize, Result<T, E>>,
                              next_consume: &mut usize,
                              consume: &mut C|
         -> Result<(), E> {
            let mut first_err: Option<E> = None;
            while *next_consume < total_reqs {
                if let Some(entry) = buffered.remove(next_consume) {
                    if first_err.is_none() {
                        match entry {
                            Ok(val) => {
                                if let Err(e) = consume(*next_consume, val) {
                                    first_err = Some(e);
                                }
                            }
                            Err(e) => first_err = Some(e),
                        }
                    }
                    *next_consume += 1;
                    continue;
                }
                let Ok((idx, entry)) = rx.recv() else {
                    break;
                };
                buffered.insert(idx, entry);
            }
            if let Some(e) = first_err {
                Err(e)
            } else {
                Ok(())
            }
        };

        if eff_workers == rayon::current_num_threads() {
            if rayon::current_thread_index().is_none() {
                rayon::in_place_scope(|scope| {
                    spawn_cse_workers(
                        self,
                        &dag,
                        &state,
                        &ctx,
                        requests,
                        &map_root,
                        tx.clone(),
                        eff_workers,
                        scope,
                    );
                    drop(tx);
                    consume_stream(rx, &mut buffered, &mut next_consume, &mut consume)
                })
            } else {
                rayon::scope(|scope| {
                    spawn_cse_workers(
                        self,
                        &dag,
                        &state,
                        &ctx,
                        requests,
                        &map_root,
                        tx.clone(),
                        eff_workers,
                        scope,
                    );
                });
                drop(tx);
                consume_stream(rx, &mut buffered, &mut next_consume, &mut consume)
            }
        } else if let Ok(pool) = rayon::ThreadPoolBuilder::new()
            .num_threads(eff_workers)
            .build()
        {
            pool.in_place_scope(|scope| {
                spawn_cse_workers(
                    self,
                    &dag,
                    &state,
                    &ctx,
                    requests,
                    &map_root,
                    tx.clone(),
                    eff_workers,
                    scope,
                );
                drop(tx);
                consume_stream(rx, &mut buffered, &mut next_consume, &mut consume)
            })
        } else {
            rayon::scope(|scope| {
                spawn_cse_workers(
                    self,
                    &dag,
                    &state,
                    &ctx,
                    requests,
                    &map_root,
                    tx.clone(),
                    eff_workers,
                    scope,
                );
            });
            drop(tx);
            consume_stream(rx, &mut buffered, &mut next_consume, &mut consume)
        }
    }

    fn eval_single_matrix_checked(
        &self,
        request: &PreparedEvalRequest,
    ) -> Result<Array2<f64>, FactorError> {
        request.expression.require_executable(&self.registry)?;
        ensure_constructible_leaves(&request.expression)?;
        if request.window.is_some() {
            return Err(FactorError::ContractViolation {
                detail: "EvalRequest.window requires a Data-owned projected PanelVersion; provide a windowed Panel with window=None until that projection exists"
                    .to_string(),
            });
        }
        let ctx = Self::bind(request)?;
        Self::entry_hygiene(&ctx)?;
        super::factor_value::ensure_composed_scalar_missing_reasons(
            request.expression.normalized(),
            ctx.scalar_panel,
        )?;
        let mut matrix = self.eval_panel(request.expression.normalized(), &ctx)?;
        if ctx.has_participation() {
            mask_nonmembers(&mut matrix, &ctx);
        }
        Ok(matrix)
    }

    fn eval_dag_node<'a>(
        &self,
        _node_id: usize,
        node: &DagNode,
        slots: &[NodeSlot<'a>],
        ctx: &EvalCtx<'a>,
    ) -> Result<(DagValue<'a>, bool), FactorError> {
        let inputs = snapshot_node_inputs(node, slots);
        self.eval_dag_node_from_inputs(node, inputs, ctx)
    }

    fn eval_dag_node_from_inputs<'a>(
        &self,
        node: &DagNode,
        inputs: Result<Vec<ScalarArg<'a>>, FactorError>,
        ctx: &EvalCtx<'a>,
    ) -> Result<(DagValue<'a>, bool), FactorError> {
        let args = inputs?;
        let n_rows = ctx.rows.len();
        let n_instr = ctx.instruments.len();
        // When `has_participation() && node.used_as_terminal`, defer Inf rejection so terminal
        // roots mask non-members before checking hygiene while non-terminal parents still reject Inf.
        let defer_hygiene = ctx.has_participation() && node.used_as_terminal;
        let out = match &node.op {
            DagOp::Literal(v) => PanelOpOutput::Const(*v),
            DagOp::Column(field) => match Self::eval_column_leaf(field, ctx)? {
                EvalResult::Borrowed(v) => return Ok((DagValue::Borrowed(v), false)),
                EvalResult::Scalar(a) => return Ok((DagValue::Owned(a), false)),
                EvalResult::Const(v) => return Ok((DagValue::Const(v), v.is_infinite())),
                EvalResult::Vector(_) => {
                    return Err(FactorError::ContractViolation {
                        detail: "vector column in scalar batch CSE".into(),
                    });
                }
            },
            DagOp::Unary { op, .. } => self.eval_scalar_unary(&args[0], op, defer_hygiene, 0)?,
            DagOp::Binary { op, .. } => {
                self.eval_scalar_binary(&args[0], &args[1], op, defer_hygiene, 0)?
            }
            DagOp::Call {
                name,
                args: ast_args,
                ..
            } => Self::eval_call_scalar(name, ast_args, &args, ctx, defer_hygiene, 0)?,
            DagOp::Conditional { .. } => {
                Self::eval_scalar_conditional(&args[0], &args[1], &args[2], n_rows, n_instr)?
            }
        };
        let dag_val = match out {
            PanelOpOutput::Const(c) => DagValue::Const(c),
            PanelOpOutput::Panel(mat) => DagValue::Owned(Arc::new(mat)),
        };
        let has_any_inf = if defer_hygiene {
            dag_val.has_inf()
        } else {
            false
        };
        Ok((dag_val, has_any_inf))
    }

    /// Evaluate a batch of scalar `PreparedEvalRequest`s sharing one `Panel` via
    /// cross-factor structural CSE DAG deduplication, returning flat row-major `Vec<f64>`s.
    pub fn evaluate_raw_batch_cse(
        &self,
        requests: &[PreparedEvalRequest],
        max_threads: Option<usize>,
    ) -> Vec<Result<Vec<f64>, FactorError>> {
        let mut results: Vec<Result<Vec<f64>, FactorError>> = Vec::with_capacity(requests.len());
        let _: Result<(), std::convert::Infallible> = self.run_batch_cse_core(
            requests,
            max_threads,
            |_idx, _req, _ctx, mat_res| {
                Ok(mat_res.map(|mat| {
                    let (raw, offset) = mat.into_raw_vec_and_offset();
                    debug_assert_eq!(offset, Some(0));
                    raw
                }))
            },
            |_idx, res| {
                results.push(res);
                Ok(())
            },
        );
        results
    }

    /// Evaluate a batch of `PreparedEvalRequest`s via cross-factor structural CSE DAG,
    /// building each `FactorValue` and running `map_root` in parallel on workers while
    /// invoking `consume` in deterministic `0..requests.len()` order on the calling thread.
    pub fn evaluate_batch_cse_stream<T, E, F, C>(
        &self,
        requests: &[PreparedEvalRequest],
        max_threads: Option<usize>,
        map_root: F,
        consume: C,
    ) -> Result<(), E>
    where
        T: Send,
        E: Send,
        F: Fn(usize, Result<FactorValue, FactorError>) -> Result<T, E> + Sync,
        C: FnMut(usize, T) -> Result<(), E>,
    {
        self.run_batch_cse_core(
            requests,
            max_threads,
            |idx, req, ctx_opt, mat_res| {
                let fv_res = mat_res.and_then(|mat| {
                    if let Some(ctx) = ctx_opt {
                        Self::build_factor_value(req, ctx, mat)
                    } else {
                        let local_ctx = Self::bind(req)?;
                        Self::build_factor_value(req, &local_ctx, mat)
                    }
                });
                map_root(idx, fv_res)
            },
            consume,
        )
    }
}

fn snapshot_node_inputs<'a>(
    node: &DagNode,
    slots: &[NodeSlot<'a>],
) -> Result<Vec<ScalarArg<'a>>, FactorError> {
    let get_arg = |child_id: usize| -> Result<ScalarArg<'a>, FactorError> {
        match &slots[child_id] {
            NodeSlot::Ready {
                value,
                has_any_inf: false,
            } => Ok(value.to_scalar_arg()),
            NodeSlot::Ready {
                has_any_inf: true, ..
            } => Err(FactorError::Numerical {
                detail: "inf produced by operator kernel".to_string(),
            }),
            NodeSlot::Failed(err) => Err(err.clone()),
            NodeSlot::Empty => Err(FactorError::ContractViolation {
                detail: "DAG child slot empty before parent execution".into(),
            }),
        }
    };
    match &node.op {
        DagOp::Literal(_) | DagOp::Column(_) => Ok(Vec::new()),
        DagOp::Unary { child, .. } => Ok(vec![get_arg(*child)?]),
        DagOp::Binary { left, right, .. } => Ok(vec![get_arg(*left)?, get_arg(*right)?]),
        DagOp::Call { child_ids, .. } => child_ids.iter().map(|&c| get_arg(c)).collect(),
        DagOp::Conditional {
            cond,
            then_id,
            else_id,
        } => Ok(vec![
            get_arg(*cond)?,
            get_arg(*then_id)?,
            get_arg(*else_id)?,
        ]),
    }
}

type RawRootItem<'a> = (usize, Result<(DagValue<'a>, bool, bool), FactorError>);

fn finish_dag_node<'a>(
    node_id: usize,
    outcome: Result<(DagValue<'a>, bool), FactorError>,
    dag: &CseDag,
    state: &mut SchedulerState<'a>,
    completed_roots: &mut Vec<RawRootItem<'a>>,
) {
    let mut dummy_drop = Vec::new();
    finish_dag_node_with_drop(
        node_id,
        outcome,
        dag,
        state,
        completed_roots,
        &mut dummy_drop,
    );
}

fn finish_dag_node_with_drop<'a>(
    node_id: usize,
    outcome: Result<(DagValue<'a>, bool), FactorError>,
    dag: &CseDag,
    state: &mut SchedulerState<'a>,
    completed_roots: &mut Vec<RawRootItem<'a>>,
    to_drop: &mut Vec<NodeSlot<'a>>,
) {
    let node = &dag.nodes[node_id];
    // Decrement child consumer counts and collect dead intermediates for lock-free drop.
    for &child in &node.unique_children {
        state.remaining_consumers[child] -= 1;
        if state.remaining_consumers[child] == 0 {
            let dead = std::mem::replace(&mut state.slots[child], NodeSlot::Empty);
            if matches!(
                dead,
                NodeSlot::Ready {
                    value: DagValue::Owned(_),
                    ..
                }
            ) {
                to_drop.push(dead);
            }
        }
    }

    match outcome {
        Ok((val, has_any_inf)) => {
            let n_roots = node.roots.len();
            let has_parents = !node.parents.is_empty();
            if n_roots > 0 {
                if !has_parents {
                    state.remaining_consumers[node_id] = 0;
                    let mut val_opt = Some(val);
                    for (ri, &(req_idx, negated)) in node.roots.iter().enumerate() {
                        let v_for_root = if ri + 1 == n_roots {
                            val_opt.take().unwrap_or(DagValue::Const(f64::NAN))
                        } else {
                            val_opt
                                .as_ref()
                                .cloned()
                                .unwrap_or(DagValue::Const(f64::NAN))
                        };
                        completed_roots.push((req_idx, Ok((v_for_root, has_any_inf, negated))));
                    }
                } else {
                    for &(req_idx, negated) in &node.roots {
                        state.remaining_consumers[node_id] -= 1;
                        completed_roots.push((req_idx, Ok((val.clone(), has_any_inf, negated))));
                    }
                    if state.remaining_consumers[node_id] > 0 {
                        state.slots[node_id] = NodeSlot::Ready {
                            value: val,
                            has_any_inf,
                        };
                    }
                }
            } else if state.remaining_consumers[node_id] > 0 {
                state.slots[node_id] = NodeSlot::Ready {
                    value: val,
                    has_any_inf,
                };
            }
        }
        Err(err) => {
            for &(req_idx, _) in &node.roots {
                state.remaining_consumers[node_id] -= 1;
                completed_roots.push((req_idx, Err(err.clone())));
            }
            if state.remaining_consumers[node_id] > 0 {
                state.slots[node_id] = NodeSlot::Failed(err);
            }
        }
    }

    for &parent in &node.parents {
        state.remaining_deps[parent] -= 1;
        if state.remaining_deps[parent] == 0 {
            state.ready.push(ReadyItem {
                depth: dag.nodes[parent].depth,
                crit_cost: dag.nodes[parent].crit_cost,
                node_id: parent,
            });
        }
    }
}

type SharedParticipationMask = (Option<Arc<Vec<u8>>>, usize);

fn build_shared_participation_mask(
    request: &PreparedEvalRequest,
    rows: &[alfars_core::time::TradingDate],
    instruments: &[alfars_core::ids::InstrumentId],
) -> Result<SharedParticipationMask, FactorError> {
    if let Some(mask) = &request.participation
        && mask.members.len() != rows.len()
    {
        return Err(FactorError::ContractViolation {
            detail: format!(
                "participation mask has {} rows, the panel has {}",
                mask.members.len(),
                rows.len()
            ),
        });
    }
    if let Some((bits, min_count, fp)) = &request.dense_participation {
        if fp.trim().is_empty() {
            return Err(FactorError::ContractViolation {
                detail: "participation mask fingerprint must be non-empty".to_string(),
            });
        }
        if *min_count > instruments.len() {
            return Err(FactorError::ContractViolation {
                detail: format!(
                    "participation floor {} exceeds panel instrument count {}",
                    min_count,
                    instruments.len()
                ),
            });
        }
        let expected = rows.len() * instruments.len();
        if bits.len() != expected {
            return Err(FactorError::ContractViolation {
                detail: format!(
                    "dense participation mask length {} does not match panel cells {}",
                    bits.len(),
                    expected
                ),
            });
        }
        return Ok((Some(Arc::clone(bits)), *min_count));
    }
    if let Some(mask) = &request.participation {
        if mask.fingerprint.trim().is_empty() {
            return Err(FactorError::ContractViolation {
                detail: "participation mask fingerprint must be non-empty".to_string(),
            });
        }
        if mask.min_count > instruments.len() {
            return Err(FactorError::ContractViolation {
                detail: format!(
                    "participation floor {} exceeds panel instrument count {}",
                    mask.min_count,
                    instruments.len()
                ),
            });
        }
        let n_rows_full = rows.len();
        let n_instr_full = instruments.len();
        let mut inst_to_col: AHashMap<alfars_core::ids::InstrumentId, usize> =
            AHashMap::with_capacity(n_instr_full);
        for (c, &inst) in instruments.iter().enumerate() {
            inst_to_col.insert(inst, c);
        }
        let mut dense = vec![0u8; n_rows_full * n_instr_full];
        for (row, members) in mask.members.iter().enumerate() {
            let row_off = row * n_instr_full;
            for inst in members {
                let Some(&col) = inst_to_col.get(inst) else {
                    return Err(FactorError::ContractViolation {
                        detail: format!(
                            "participation row {row} contains off-axis instrument {inst:?}"
                        ),
                    });
                };
                dense[row_off + col] = 1;
            }
        }
        return Ok((Some(Arc::new(dense)), mask.min_count));
    }
    Ok((None, 0))
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal DAG worker launcher passing borrowed batch evaluation context"
)]
fn spawn_cse_workers<'s, 'a, T, E, F>(
    engine: &'s EvalEngine,
    dag: &'s CseDag,
    state: &'s Mutex<SchedulerState<'a>>,
    ctx: &'s EvalCtx<'a>,
    requests: &'s [PreparedEvalRequest],
    map_root: &'s F,
    tx: mpsc::Sender<(usize, Result<T, E>)>,
    max_workers: usize,
    scope: &rayon::Scope<'s>,
) where
    'a: 's,
    T: Send + 's,
    E: Send + 's,
    F: Fn(
            usize,
            &PreparedEvalRequest,
            Option<&EvalCtx<'_>>,
            Result<Array2<f64>, FactorError>,
        ) -> Result<T, E>
        + Sync
        + 's,
{
    let to_spawn = {
        let Ok(mut guard) = state.lock() else {
            return;
        };
        let avail = guard.ready.len();
        let cap = max_workers.saturating_sub(guard.active_workers);
        let n = avail.min(cap);
        guard.active_workers += n;
        n
    };
    for _ in 0..to_spawn {
        let worker_tx = tx.clone();
        scope.spawn(move |s| {
            cse_worker_loop(
                engine,
                dag,
                state,
                ctx,
                requests,
                map_root,
                worker_tx,
                max_workers,
                s,
            );
        });
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal DAG worker loop passing borrowed batch evaluation context"
)]
fn cse_worker_loop<'s, 'a, T, E, F>(
    engine: &'s EvalEngine,
    dag: &'s CseDag,
    state: &'s Mutex<SchedulerState<'a>>,
    ctx: &'s EvalCtx<'a>,
    requests: &'s [PreparedEvalRequest],
    map_root: &'s F,
    tx: mpsc::Sender<(usize, Result<T, E>)>,
    max_workers: usize,
    scope: &rayon::Scope<'s>,
) where
    'a: 's,
    T: Send + 's,
    E: Send + 's,
    F: Fn(
            usize,
            &PreparedEvalRequest,
            Option<&EvalCtx<'_>>,
            Result<Array2<f64>, FactorError>,
        ) -> Result<T, E>
        + Sync
        + 's,
{
    let _inner_guard = disable_inner_parallelism();
    loop {
        let popped = {
            let Ok(mut guard) = state.lock() else {
                return;
            };
            if let Some(item) = guard.ready.pop() {
                let inputs = snapshot_node_inputs(&dag.nodes[item.node_id], &guard.slots);
                Some((item.node_id, inputs))
            } else {
                guard.active_workers = guard.active_workers.saturating_sub(1);
                None
            }
        };
        let Some((node_id, inputs)) = popped else {
            return;
        };
        let outcome = engine.eval_dag_node_from_inputs(&dag.nodes[node_id], inputs, ctx);
        let mut raw_roots: Vec<RawRootItem<'a>> = Vec::new();
        let mut to_drop: Vec<NodeSlot<'a>> = Vec::new();
        let to_spawn = {
            let Ok(mut guard) = state.lock() else {
                return;
            };
            finish_dag_node_with_drop(
                node_id,
                outcome,
                dag,
                &mut guard,
                &mut raw_roots,
                &mut to_drop,
            );
            let extra_ready = if raw_roots.is_empty() {
                guard.ready.len().saturating_sub(1)
            } else {
                guard.ready.len()
            };
            let cap = max_workers.saturating_sub(guard.active_workers);
            let n = extra_ready.min(cap);
            guard.active_workers += n;
            n
        };
        drop(to_drop);
        for _ in 0..to_spawn {
            let worker_tx = tx.clone();
            scope.spawn(move |s| {
                cse_worker_loop(
                    engine,
                    dag,
                    state,
                    ctx,
                    requests,
                    map_root,
                    worker_tx,
                    max_workers,
                    s,
                );
            });
        }
        for (req_idx, raw_res) in raw_roots {
            let mat_res = raw_res.and_then(|(val, has_inf, negated)| {
                finalize_root_matrix(val, has_inf, negated, ctx)
            });
            let mapped = map_root(req_idx, &requests[req_idx], Some(ctx), mat_res);
            let _ = tx.send((req_idx, mapped));
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use alfars_contracts::domain_ids::expr::FactorId;
    use alfars_contracts::market::MissingReason;
    use alfars_core::ids::{DataVersion, InstrumentId, SchemaVersion, SourceId, StorageHandle};
    use alfars_core::time::{
        CalendarDay, CalendarFacts, CalendarKind, CalendarVersion, Date, Frequency, Timestamp,
        TradingDate,
    };
    use alfars_data::{
        AssetClass, BoundCalendar, CaliberDecl, DatasetDescriptor, DatasetRegistry, DisclosureDecl,
        FieldName, Panel, PanelCore, PanelInputLineage, PanelPriceBasis, PanelVersion, PitRule,
    };

    use super::super::types::{ExprInput, Participation};
    use super::*;
    use crate::operator::OperatorRegistry;

    fn synthetic_panel(rows: usize, instruments_count: usize) -> Panel {
        let sorted_fields = ["close", "high", "low", "open", "volume"];
        let dates: Vec<TradingDate> = (0..rows)
            .map(|r| TradingDate::from_days(19_800 + r as u64))
            .collect();
        let instruments: Vec<InstrumentId> = (1..=instruments_count)
            .map(|i| InstrumentId::new(i as u64))
            .collect();
        let field_names: Vec<FieldName> =
            sorted_fields.iter().map(|n| FieldName::new(*n)).collect();
        let mut values = Vec::with_capacity(sorted_fields.len() * rows * instruments_count);
        for &field in &sorted_fields {
            for t in 0..rows {
                for i in 0..instruments_count {
                    let base =
                        10.0 + (i as f64) * 0.7 + ((t as f64) * 0.13 + (i as f64) * 0.37).sin();
                    let o = base * (1.0 + 0.01 * ((t + i) as f64).cos());
                    let v = match field {
                        "close" if t == 7 && i == 2 => f64::NAN,
                        "close" => base,
                        "open" => o,
                        "high" => base.max(o) + 0.4,
                        "low" => base.min(o) - 0.35,
                        "volume" => 1000.0 + ((t * 17 + i * 31) % 500) as f64,
                        _ => f64::NAN,
                    };
                    values.push(v);
                }
            }
        }
        let missing = values
            .iter()
            .map(|v| v.is_nan().then_some(MissingReason::Missing))
            .collect();
        let core = PanelCore::try_new(
            sorted_fields.len(),
            dates,
            instruments.clone(),
            values,
            missing,
        )
        .expect("core");
        let mut registry = DatasetRegistry::new();
        let mut lineages = Vec::with_capacity(instruments_count);
        for (offset, instrument) in instruments.iter().enumerate() {
            let descriptor = DatasetDescriptor {
                name: format!("batch-cse-synthetic-{}", offset + 1),
                market: "CN".to_string(),
                asset_class: AssetClass::Equity,
                contract: alfars_data::testkit::tick_contract(),
                caliber: CaliberDecl {
                    entries: Vec::new(),
                },
                disclosure: DisclosureDecl {
                    ready_by: "18:00".to_string(),
                    pit_rule: PitRule::EarliestKnowable,
                },
                frequency: Frequency::D1,
                source: SourceId(1),
                storage: StorageHandle::new(1),
            };
            let dataset = registry.register(descriptor).expect("dataset");
            lineages.push(PanelInputLineage::new(
                *instrument,
                field_names.clone(),
                DataVersion {
                    dataset,
                    schema: SchemaVersion { major: 1, minor: 0 },
                    fingerprint: format!("batch-cse-ver-{}", offset + 1),
                    created_at: Timestamp::from_micros(1),
                    supersedes: None,
                },
            ));
        }
        let civil_date = Date::from_civil(2024, 6, 12).expect("date");
        let session = |hour, minute| {
            Timestamp::from_civil_utc(2024, 6, 12, hour, minute, 0, 0).expect("session")
        };
        let calendar = BoundCalendar::try_new(
            "batch-cse-cal".to_string(),
            Arc::new(CalendarFacts {
                kind: CalendarKind::Trading,
                version: CalendarVersion::Official,
                market: "CN".to_string(),
                days: vec![CalendarDay {
                    date: civil_date,
                    sessions: vec![
                        (session(1, 30), session(3, 30)),
                        (session(5, 0), session(7, 0)),
                    ],
                    tags: Vec::new(),
                }],
                published_at: Timestamp::from_micros(1),
            }),
        )
        .expect("calendar");
        let version = PanelVersion::try_new(
            &registry,
            field_names,
            lineages,
            Timestamp::from_micros(2),
            calendar.lineage().clone(),
            None,
            PanelPriceBasis::Raw,
            &core,
        )
        .expect("version");
        Panel::try_new(core, Vec::new(), version).expect("panel")
    }

    fn assert_bits_eq(lhs: &[f64], rhs: &[f64], label: &str) {
        assert_eq!(lhs.len(), rhs.len(), "{label}: length mismatch");
        for (i, (&a, &b)) in lhs.iter().zip(rhs.iter()).enumerate() {
            if a.is_nan() && b.is_nan() {
                continue;
            }
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{label}: cell {i} mismatch lhs={a:?} rhs={b:?}"
            );
        }
    }

    #[test]
    fn batch_cse_raw_matches_single_eval_bitwise_and_isolates_errors() {
        let registry = OperatorRegistry::platform();
        let engine = EvalEngine::new(&registry);
        let panel = synthetic_panel(40, 12);
        let sources = [
            "returns(close)",
            "ts_corr(close, volume, 2)",
            "ts_corr(close, volume, 5)",
            "ts_decay_linear(close < open, 10)",
            "sma(close, 8, 2)",
            "ema(close, 10)",
            "cs_zscore(returns(close))",
            "ts_regresi(close, volume, 6)",
            "ts_regbeta(close, volume, 6)",
            "ts_cond_sum(1.0, close > open, 7)",
            "ts_cond_mean(volume, close > open, 7)",
            "ts_rank(returns(close), 8)",
            "returns(close)",
            "close",
            "1.5",
            "where(close > open, returns(close), -1.0 * returns(close))",
            "missing_col + close",
        ];
        let mut reqs = Vec::with_capacity(sources.len());
        for (idx, src) in sources.iter().enumerate() {
            let checked = crate::parse_checked_program(src, &registry).expect("checked");
            let req = PreparedEvalRequest::new(
                FactorId::new(1000 + idx as u64),
                checked,
                vec![ExprInput::panel(panel.clone())],
                "CN".into(),
                None,
                None,
                &registry,
            )
            .expect("prepare");
            reqs.push(req);
        }

        let expected: Vec<Result<Vec<f64>, FactorError>> =
            reqs.iter().map(|r| engine.evaluate_raw_matrix(r)).collect();
        let serial = engine.evaluate_raw_batch_cse(&reqs, Some(1));
        let parallel = engine.evaluate_raw_batch_cse(&reqs, Some(4));

        for idx in 0..reqs.len() {
            match (&expected[idx], &serial[idx], &parallel[idx]) {
                (Ok(e), Ok(s), Ok(p)) => {
                    assert_bits_eq(e, s, &format!("serial[{idx}] {}", sources[idx]));
                    assert_bits_eq(e, p, &format!("parallel[{idx}] {}", sources[idx]));
                }
                (Err(_), Err(_), Err(_)) => {}
                other => panic!("outcome mismatch at {idx} ({}): {other:?}", sources[idx]),
            }
        }
        assert!(expected.last().is_some_and(Result::is_err));
    }

    #[test]
    fn batch_cse_stream_respects_participation_and_terminal_hygiene() {
        let registry = OperatorRegistry::platform();
        let engine = EvalEngine::new(&registry);
        let panel = synthetic_panel(16, 6);
        let instruments = panel.instruments().to_vec();
        let n_rows = panel.dates().len();
        let members: Vec<BTreeSet<alfars_core::ids::InstrumentId>> = (0..n_rows)
            .map(|_| instruments[1..].iter().copied().collect())
            .collect();
        let mask = Participation {
            members,
            min_count: 0,
            fingerprint: "test-mask-fp".into(),
        };
        let exprs = [
            // Instrument 0 has close around 10.0 (< 10.65), instruments 1.. have close >= 10.7:
            // division by zero occurs ONLY on non-member instrument 0 and must be masked cleanly.
            "1.0 / where(close < 10.65, 0.0, close)",
            "-1.0 * (1.0 / where(close < 10.65, 0.0, close))",
            "-1.0 * cs_zscore(returns(close))",
            "cs_rank_pct(close)",
            "ts_mean(close, 5)",
        ];
        let mut reqs = Vec::new();
        for (idx, src) in exprs.iter().enumerate() {
            let checked = crate::parse_checked_program(src, &registry).expect("checked");
            let req = PreparedEvalRequest::new(
                FactorId::new(2000 + idx as u64),
                checked,
                vec![ExprInput::panel(panel.clone())],
                "CN".into(),
                None,
                Some(mask.clone()),
                &registry,
            )
            .expect("prepare");
            reqs.push(req);
        }

        let mut streamed: Vec<(usize, Result<FactorValue, FactorError>)> = Vec::new();
        let res: Result<(), std::convert::Infallible> = engine.evaluate_batch_cse_stream(
            &reqs,
            Some(4),
            |_idx, fv_res| Ok(fv_res),
            |idx, fv_res| {
                streamed.push((idx, fv_res));
                Ok(())
            },
        );
        res.expect("stream ok");
        assert_eq!(streamed.len(), reqs.len());
        for (idx, (emitted_idx, fv_res)) in streamed.into_iter().enumerate() {
            assert_eq!(emitted_idx, idx, "stream order must be deterministic");
            let expected = engine.evaluate_batch(&reqs[idx]).expect("single batch");
            let actual = fv_res.expect("streamed batch");
            assert_bits_eq(expected.values(), actual.values(), exprs[idx]);
            assert_eq!(expected.missing(), actual.missing(), "missing mask parity");
        }
    }
}
