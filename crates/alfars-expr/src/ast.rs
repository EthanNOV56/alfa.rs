//! Declarative factor-language AST and structural contract methods.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::{Arc, OnceLock};

use alfars_core::ids::{FieldName, stable_category_hash_i64};
use alfars_core::time::{Frequency, ResampleRule};

use super::error::{FactorError, sha256_hex};

pub const MAX_PROGRAM_NODES: usize = 10_000;
pub const MAX_PROGRAM_EDGES: usize = 40_000;
pub const MAX_PROGRAM_DEPTH: usize = 10_000;

// ---------------------------------------------------------------------------
// Value types
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ValueType {
    Scalar,
    Vector,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VecReduceOp {
    Std,
    Mean,
    Sum,
    Min,
    Max,
    Count,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GroupKeyDecl {
    Field(FieldName),
    Frequency(Frequency),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Literal {
    Boolean(bool),
    Integer(i64),
    Float(f64),
    Null,
}

// ---------------------------------------------------------------------------
// AST
// ---------------------------------------------------------------------------

pub enum Expr {
    Literal(Literal),
    /// Scalar data-field reference with frequency prefix (`1d:close`); the
    /// parser guarantees a prefix (missing prefix defaults to `D1`).
    Column(String),
    /// Vector-channel field reference (V1).
    VectorInput(String),
    VectorReduce {
        expr: Arc<Expr>,
        op: VecReduceOp,
    },
    VectorIndex {
        expr: Arc<Expr>,
        index: usize,
    },
    Binary {
        left: Arc<Expr>,
        op: String,
        right: Arc<Expr>,
    },
    Unary {
        op: String,
        expr: Arc<Expr>,
    },
    Call {
        name: String,
        args: Vec<Arc<Expr>>,
    },
    Let {
        name: String,
        binding: Arc<Expr>,
        body: Arc<Expr>,
    },
    Align {
        expr: Arc<Expr>,
        rule: ResampleRule,
        target: Frequency,
    },
    GroupBy {
        expr: Arc<Expr>,
        keys: Vec<GroupKeyDecl>,
    },
    Conditional {
        condition: Arc<Expr>,
        then_expr: Arc<Expr>,
        else_expr: Arc<Expr>,
    },
}

/// Result of the common I-48 structural-admission walk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StructuralStats {
    pub unique_nodes: usize,
    pub edges: usize,
    pub max_depth: usize,
}

/// Semantic identity key: `hex(SHA-256(canonical))` (cr-l2-005 A-02).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct FactorKey(pub String);

// ---------------------------------------------------------------------------
// Frequency prefix vocabulary (language surface; cr-l2-005 §0)
// ---------------------------------------------------------------------------

pub fn freq_str(f: Frequency) -> &'static str {
    match f {
        Frequency::M1 => "1m",
        Frequency::M5 => "5m",
        Frequency::M15 => "15m",
        Frequency::M30 => "30m",
        Frequency::H1 => "1h",
        Frequency::H8 => "8h",
        Frequency::D1 => "1d",
        Frequency::W1 => "1w",
        Frequency::MN1 => "1mn",
        Frequency::Q1 => "1q",
    }
}

pub fn parse_freq(s: &str) -> Option<Frequency> {
    alfars_core::ids::parse_freq(s)
}

pub(crate) fn is_reserved_binding_name(name: &str) -> bool {
    matches!(
        name,
        "align"
            | "group_by"
            | "vec"
            | "if"
            | "not"
            | "true"
            | "false"
            | "null"
            | "nan"
            | "NaN"
            | "in_universe"
            | "vec_std"
            | "vec_mean"
            | "vec_sum"
            | "vec_min"
            | "vec_max"
            | "vec_count"
            | "vec_index"
    )
}

fn freq_rank(f: Frequency) -> u8 {
    match f {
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

pub fn rule_str(r: ResampleRule) -> &'static str {
    match r {
        ResampleRule::DownFirst => "down_first",
        ResampleRule::DownLast => "down_last",
        ResampleRule::DownMean => "down_mean",
        ResampleRule::DownSum => "down_sum",
        ResampleRule::UpForwardFill => "up_ffill",
        ResampleRule::UpForbidden => "up_forbidden",
        ResampleRule::AsofPrevQuarterV1 => "asof_prev_quarter_v1",
    }
}

pub fn parse_rule(s: &str) -> Option<ResampleRule> {
    match s {
        "down_first" => Some(ResampleRule::DownFirst),
        "down_last" => Some(ResampleRule::DownLast),
        "down_mean" => Some(ResampleRule::DownMean),
        "down_sum" => Some(ResampleRule::DownSum),
        "up_ffill" => Some(ResampleRule::UpForwardFill),
        "up_forbidden" => Some(ResampleRule::UpForbidden),
        "asof_prev_quarter_v1" => Some(ResampleRule::AsofPrevQuarterV1),
        _ => None,
    }
}

pub fn vec_reduce_name(op: VecReduceOp) -> &'static str {
    match op {
        VecReduceOp::Std => "vec_std",
        VecReduceOp::Mean => "vec_mean",
        VecReduceOp::Sum => "vec_sum",
        VecReduceOp::Min => "vec_min",
        VecReduceOp::Max => "vec_max",
        VecReduceOp::Count => "vec_count",
    }
}

pub use alfars_core::ids::split_field;

pub fn field_to_string(f: &FieldName) -> String {
    f.0.clone()
}

// ---------------------------------------------------------------------------
// Canonical / key
// ---------------------------------------------------------------------------

impl Expr {
    /// Number of recursive child slots in canonical traversal order.
    pub fn child_count(&self) -> usize {
        match self {
            Expr::Literal(_) | Expr::Column(_) | Expr::VectorInput(_) => 0,
            Expr::VectorReduce { .. }
            | Expr::VectorIndex { .. }
            | Expr::Unary { .. }
            | Expr::Align { .. }
            | Expr::GroupBy { .. } => 1,
            Expr::Binary { .. } | Expr::Let { .. } => 2,
            Expr::Call { args, .. } => args.len(),
            Expr::Conditional { .. } => 3,
        }
    }

    /// Borrow one recursive child slot in canonical traversal order.
    pub fn child_at(&self, index: usize) -> Option<&Arc<Expr>> {
        match self {
            Expr::VectorReduce { expr, .. }
            | Expr::VectorIndex { expr, .. }
            | Expr::Unary { expr, .. }
            | Expr::Align { expr, .. }
            | Expr::GroupBy { expr, .. } => (index == 0).then_some(expr),
            Expr::Binary { left, right, .. } => [left, right].get(index).copied(),
            Expr::Call { args, .. } => args.get(index),
            Expr::Let { binding, body, .. } => [binding, body].get(index).copied(),
            Expr::Conditional {
                condition,
                then_expr,
                else_expr,
            } => [condition, then_expr, else_expr].get(index).copied(),
            Expr::Literal(_) | Expr::Column(_) | Expr::VectorInput(_) => None,
        }
    }

    pub(crate) fn for_each_child<'a>(&'a self, mut visit: impl FnMut(&'a Arc<Expr>)) {
        match self {
            Expr::Literal(_) | Expr::Column(_) | Expr::VectorInput(_) => {}
            Expr::VectorReduce { expr, .. }
            | Expr::VectorIndex { expr, .. }
            | Expr::Unary { expr, .. }
            | Expr::Align { expr, .. }
            | Expr::GroupBy { expr, .. } => visit(expr),
            Expr::Binary { left, right, .. } => {
                visit(left);
                visit(right);
            }
            Expr::Call { args, .. } => {
                for arg in args {
                    visit(arg);
                }
            }
            Expr::Let { binding, body, .. } => {
                visit(binding);
                visit(body);
            }
            Expr::Conditional {
                condition,
                then_expr,
                else_expr,
            } => {
                visit(condition);
                visit(then_expr);
                visit(else_expr);
            }
        }
    }

    pub(crate) fn for_each_child_rev<'a>(&'a self, mut visit: impl FnMut(&'a Arc<Expr>)) {
        match self {
            Expr::Literal(_) | Expr::Column(_) | Expr::VectorInput(_) => {}
            Expr::VectorReduce { expr, .. }
            | Expr::VectorIndex { expr, .. }
            | Expr::Unary { expr, .. }
            | Expr::Align { expr, .. }
            | Expr::GroupBy { expr, .. } => visit(expr),
            Expr::Binary { left, right, .. } => {
                visit(right);
                visit(left);
            }
            Expr::Call { args, .. } => {
                for arg in args.iter().rev() {
                    visit(arg);
                }
            }
            Expr::Let { binding, body, .. } => {
                visit(body);
                visit(binding);
            }
            Expr::Conditional {
                condition,
                then_expr,
                else_expr,
            } => {
                visit(else_expr);
                visit(then_expr);
                visit(condition);
            }
        }
    }

    /// Common iterative admission for parser, programmatic, and wire trees.
    pub fn admit(&self) -> Result<StructuralStats, FactorError> {
        enum Frame<'a> {
            Enter(&'a Expr, usize),
            Exit(usize),
            Activate(usize),
            Deactivate(usize),
        }

        let mut frames = vec![Frame::Enter(self, 1)];
        let mut active_path = HashSet::new();
        let mut completed = HashSet::new();
        let mut active_bindings = Vec::new();
        let mut active_binding_counts = HashMap::new();
        let mut stats = StructuralStats {
            unique_nodes: 0,
            edges: 0,
            max_depth: 0,
        };

        while let Some(frame) = frames.pop() {
            match frame {
                Frame::Activate(ptr) => {
                    active_bindings.push(ptr);
                    *active_binding_counts.entry(ptr).or_insert(0usize) += 1;
                }
                Frame::Deactivate(ptr) => {
                    if active_bindings.pop() != Some(ptr) {
                        return Err(resource_error("malformed Let binding scope"));
                    }
                    let count = active_binding_counts
                        .get_mut(&ptr)
                        .ok_or_else(|| resource_error("missing active Let binding owner"))?;
                    *count -= 1;
                    if *count == 0 {
                        active_binding_counts.remove(&ptr);
                    }
                }
                Frame::Exit(ptr) => {
                    active_path.remove(&ptr);
                    completed.insert(ptr);
                }
                Frame::Enter(node, depth) => {
                    let ptr = node_ptr(node);
                    if active_path.contains(&ptr) {
                        return Err(resource_error("expression graph contains a cycle"));
                    }
                    if completed.contains(&ptr) {
                        if !active_binding_counts.contains_key(&ptr) {
                            return Err(resource_error(
                                "shared expression allocation has no active Let owner",
                            ));
                        }
                        stats.max_depth = stats.max_depth.max(depth);
                        if depth > MAX_PROGRAM_DEPTH {
                            return Err(resource_error(
                                "expression structural depth exceeds 10000",
                            ));
                        }
                        continue;
                    }

                    stats.unique_nodes = stats
                        .unique_nodes
                        .checked_add(1)
                        .ok_or_else(|| resource_error("expression node counter overflow"))?;
                    if stats.unique_nodes > MAX_PROGRAM_NODES {
                        return Err(resource_error("expression unique-node limit exceeds 10000"));
                    }
                    stats.max_depth = stats.max_depth.max(depth);
                    if depth > MAX_PROGRAM_DEPTH {
                        return Err(resource_error("expression structural depth exceeds 10000"));
                    }
                    let child_count = node.child_count();
                    stats.edges = stats
                        .edges
                        .checked_add(child_count)
                        .ok_or_else(|| resource_error("expression edge counter overflow"))?;
                    if stats.edges > MAX_PROGRAM_EDGES {
                        return Err(resource_error("expression child-edge limit exceeds 40000"));
                    }

                    active_path.insert(ptr);
                    frames.push(Frame::Exit(ptr));
                    if let Expr::Let { binding, body, .. } = node {
                        let binding_ptr = node_ptr(binding);
                        frames.push(Frame::Deactivate(binding_ptr));
                        frames.push(Frame::Enter(body, checked_depth(depth)?));
                        frames.push(Frame::Activate(binding_ptr));
                        frames.push(Frame::Enter(binding, checked_depth(depth)?));
                    } else if child_count > 0 {
                        let next_depth = checked_depth(depth)?;
                        node.for_each_child_rev(|child| {
                            frames.push(Frame::Enter(child, next_depth));
                        });
                    }
                }
            }
        }
        Ok(stats)
    }

    pub fn canonical(&self) -> String {
        canonical_iterative(self, true)
    }

    /// Version-selected canonicalization. V1 exists only for historical replay.
    pub fn canonical_for_version(&self, version: &str) -> Result<String, FactorError> {
        let emit_refs = match version {
            "expr-canonical-v1" => false,
            "expr-canonical-v2" => true,
            _ => {
                return Err(FactorError::ContractViolation {
                    detail: format!("unknown expression canonicalization version '{version}'"),
                });
            }
        };
        Ok(canonical_iterative(self, emit_refs))
    }

    /// Render an admitted `Expr` into parseable DSL source syntax using an
    /// iterative explicit worklist (zero recursion, stack-safe up to
    /// `MAX_PROGRAM_DEPTH`).
    pub fn render_source(&self) -> String {
        render_source_iterative(self)
    }

    pub fn key(&self) -> FactorKey {
        FactorKey(sha256_hex(self.canonical().as_bytes()))
    }

    pub fn output_freq(&self) -> Frequency {
        let mut values: HashMap<usize, (Frequency, bool)> = HashMap::new();
        for node in postorder_nodes(self) {
            let value = match node {
                Expr::Literal(_) => (Frequency::D1, true),
                Expr::VectorInput(_) => (Frequency::D1, false),
                Expr::Column(field) => (split_field(field).0.unwrap_or(Frequency::D1), false),
                Expr::VectorReduce { expr, .. }
                | Expr::VectorIndex { expr, .. }
                | Expr::Unary { expr, .. }
                | Expr::GroupBy { expr, .. } => values
                    .get(&node_ptr(expr))
                    .copied()
                    .unwrap_or((Frequency::D1, true)),
                Expr::Binary { left, right, .. } => merge_output_freq(
                    values
                        .get(&node_ptr(left))
                        .copied()
                        .unwrap_or((Frequency::D1, true)),
                    values
                        .get(&node_ptr(right))
                        .copied()
                        .unwrap_or((Frequency::D1, true)),
                ),
                Expr::Call { args, .. } => args.iter().fold((Frequency::D1, true), |acc, arg| {
                    merge_output_freq(
                        acc,
                        values
                            .get(&node_ptr(arg))
                            .copied()
                            .unwrap_or((Frequency::D1, true)),
                    )
                }),
                Expr::Let { body, .. } => values
                    .get(&node_ptr(body))
                    .copied()
                    .unwrap_or((Frequency::D1, true)),
                Expr::Align { target, .. } => (*target, false),
                Expr::Conditional {
                    condition,
                    then_expr,
                    else_expr,
                } => merge_output_freq(
                    merge_output_freq(
                        values
                            .get(&node_ptr(condition))
                            .copied()
                            .unwrap_or((Frequency::D1, true)),
                        values
                            .get(&node_ptr(then_expr))
                            .copied()
                            .unwrap_or((Frequency::D1, true)),
                    ),
                    values
                        .get(&node_ptr(else_expr))
                        .copied()
                        .unwrap_or((Frequency::D1, true)),
                ),
            };
            values.insert(node_ptr(node), value);
        }
        values
            .get(&node_ptr(self))
            .map_or(Frequency::D1, |&(freq, _)| freq)
    }

    pub fn value_type(&self) -> ValueType {
        value_types(self)
            .get(&node_ptr(self))
            .copied()
            .unwrap_or(ValueType::Scalar)
    }

    pub(crate) fn operator_names(&self) -> Vec<String> {
        let mut names = Vec::new();
        for node in preorder_nodes(self) {
            match node {
                Expr::VectorReduce { op, .. } => {
                    push_unique(&mut names, vec_reduce_name(*op).to_string())
                }
                Expr::VectorIndex { .. } => push_unique(&mut names, "vec_index".to_string()),
                Expr::Binary { op, .. } | Expr::Unary { op, .. } => {
                    push_unique(&mut names, op.clone())
                }
                Expr::Call { name, .. } => push_unique(&mut names, name.clone()),
                _ => {}
            }
        }
        names
    }

    pub fn inputs(&self) -> Vec<FieldName> {
        let mut seen = Vec::new();
        let mut out = Vec::new();
        for node in preorder_nodes(self) {
            match node {
                Expr::Column(field) => push_field(&mut seen, &mut out, FieldName(field.clone())),
                Expr::VectorInput(name) => push_field(&mut seen, &mut out, FieldName(name.clone())),
                Expr::GroupBy { keys, .. } => {
                    for key in keys {
                        if let GroupKeyDecl::Field(field) = key {
                            push_field(&mut seen, &mut out, field.clone());
                        }
                    }
                }
                _ => {}
            }
        }
        out
    }

    pub fn require_scalar_top(&self) -> Result<(), FactorError> {
        if self.value_type() != ValueType::Scalar {
            return Err(FactorError::ContractViolation {
                detail: "top-level expression must be Scalar (scalar termination)".to_string(),
            });
        }
        Ok(())
    }
}

impl Clone for Expr {
    fn clone(&self) -> Self {
        match self {
            Expr::Literal(value) => Expr::Literal(*value),
            Expr::Column(field) => Expr::Column(field.clone()),
            Expr::VectorInput(field) => Expr::VectorInput(field.clone()),
            Expr::VectorReduce { expr, op } => Expr::VectorReduce {
                expr: Arc::clone(expr),
                op: *op,
            },
            Expr::VectorIndex { expr, index } => Expr::VectorIndex {
                expr: Arc::clone(expr),
                index: *index,
            },
            Expr::Binary { left, op, right } => Expr::Binary {
                left: Arc::clone(left),
                op: op.clone(),
                right: Arc::clone(right),
            },
            Expr::Unary { op, expr } => Expr::Unary {
                op: op.clone(),
                expr: Arc::clone(expr),
            },
            Expr::Call { name, args } => Expr::Call {
                name: name.clone(),
                args: args.iter().map(Arc::clone).collect(),
            },
            Expr::Let {
                name,
                binding,
                body,
            } => Expr::Let {
                name: name.clone(),
                binding: Arc::clone(binding),
                body: Arc::clone(body),
            },
            Expr::Align { expr, rule, target } => Expr::Align {
                expr: Arc::clone(expr),
                rule: *rule,
                target: *target,
            },
            Expr::GroupBy { expr, keys } => Expr::GroupBy {
                expr: Arc::clone(expr),
                keys: keys.clone(),
            },
            Expr::Conditional {
                condition,
                then_expr,
                else_expr,
            } => Expr::Conditional {
                condition: Arc::clone(condition),
                then_expr: Arc::clone(then_expr),
                else_expr: Arc::clone(else_expr),
            },
        }
    }
}

impl PartialEq for Expr {
    fn eq(&self, other: &Self) -> bool {
        let mut work = vec![(self, other)];
        let mut seen = HashSet::new();
        while let Some((left, right)) = work.pop() {
            let pair = (node_ptr(left), node_ptr(right));
            if !seen.insert(pair) {
                continue;
            }
            match (left, right) {
                (Expr::Literal(a), Expr::Literal(b)) => {
                    if a != b {
                        return false;
                    }
                }
                (Expr::Column(a), Expr::Column(b))
                | (Expr::VectorInput(a), Expr::VectorInput(b)) => {
                    if a != b {
                        return false;
                    }
                }
                (
                    Expr::VectorReduce { expr: ae, op: ao },
                    Expr::VectorReduce { expr: be, op: bo },
                ) => {
                    if ao != bo {
                        return false;
                    }
                    work.push((ae.as_ref(), be.as_ref()));
                }
                (
                    Expr::VectorIndex {
                        expr: ae,
                        index: ai,
                    },
                    Expr::VectorIndex {
                        expr: be,
                        index: bi,
                    },
                ) => {
                    if ai != bi {
                        return false;
                    }
                    work.push((ae.as_ref(), be.as_ref()));
                }
                (
                    Expr::Binary {
                        left: al,
                        op: ao,
                        right: ar,
                    },
                    Expr::Binary {
                        left: bl,
                        op: bo,
                        right: br,
                    },
                ) => {
                    if ao != bo {
                        return false;
                    }
                    work.push((ar.as_ref(), br.as_ref()));
                    work.push((al.as_ref(), bl.as_ref()));
                }
                (Expr::Unary { op: ao, expr: ae }, Expr::Unary { op: bo, expr: be }) => {
                    if ao != bo {
                        return false;
                    }
                    work.push((ae.as_ref(), be.as_ref()));
                }
                (Expr::Call { name: an, args: aa }, Expr::Call { name: bn, args: ba }) => {
                    if an != bn || aa.len() != ba.len() {
                        return false;
                    }
                    for (ac, bc) in aa.iter().zip(ba.iter()).rev() {
                        work.push((ac.as_ref(), bc.as_ref()));
                    }
                }
                (
                    Expr::Let {
                        name: an,
                        binding: ab,
                        body: ad,
                    },
                    Expr::Let {
                        name: bn,
                        binding: bb,
                        body: bd,
                    },
                ) => {
                    if an != bn {
                        return false;
                    }
                    work.push((ad.as_ref(), bd.as_ref()));
                    work.push((ab.as_ref(), bb.as_ref()));
                }
                (
                    Expr::Align {
                        expr: ae,
                        rule: ar,
                        target: at,
                    },
                    Expr::Align {
                        expr: be,
                        rule: br,
                        target: bt,
                    },
                ) => {
                    if ar != br || at != bt {
                        return false;
                    }
                    work.push((ae.as_ref(), be.as_ref()));
                }
                (Expr::GroupBy { expr: ae, keys: ak }, Expr::GroupBy { expr: be, keys: bk }) => {
                    if ak != bk {
                        return false;
                    }
                    work.push((ae.as_ref(), be.as_ref()));
                }
                (
                    Expr::Conditional {
                        condition: ac,
                        then_expr: at,
                        else_expr: ae,
                    },
                    Expr::Conditional {
                        condition: bc,
                        then_expr: bt,
                        else_expr: be,
                    },
                ) => {
                    work.push((ae.as_ref(), be.as_ref()));
                    work.push((at.as_ref(), bt.as_ref()));
                    work.push((ac.as_ref(), bc.as_ref()));
                }
                (
                    Expr::Literal(_)
                    | Expr::Column(_)
                    | Expr::VectorInput(_)
                    | Expr::VectorReduce { .. }
                    | Expr::VectorIndex { .. }
                    | Expr::Binary { .. }
                    | Expr::Unary { .. }
                    | Expr::Call { .. }
                    | Expr::Let { .. }
                    | Expr::Align { .. }
                    | Expr::GroupBy { .. }
                    | Expr::Conditional { .. },
                    _,
                ) => return false,
            }
        }
        true
    }
}

impl fmt::Debug for Expr {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_tuple("Expr")
            .field(&self.canonical())
            .finish()
    }
}

impl Drop for Expr {
    fn drop(&mut self) {
        let mut work = Vec::new();
        detach_children(self, &mut work);
        while let Some(child) = work.pop() {
            if let Some(mut node) = Arc::into_inner(child) {
                detach_children(&mut node, &mut work);
            }
        }
    }
}

fn leaf_sentinel() -> Arc<Expr> {
    static LEAF: OnceLock<Arc<Expr>> = OnceLock::new();
    Arc::clone(LEAF.get_or_init(|| Arc::new(Expr::Literal(Literal::Null))))
}

fn take_arc(slot: &mut Arc<Expr>) -> Arc<Expr> {
    std::mem::replace(slot, leaf_sentinel())
}

fn detach_children(node: &mut Expr, out: &mut Vec<Arc<Expr>>) {
    match node {
        Expr::Literal(_) | Expr::Column(_) | Expr::VectorInput(_) => {}
        Expr::VectorReduce { expr, .. }
        | Expr::VectorIndex { expr, .. }
        | Expr::Unary { expr, .. }
        | Expr::Align { expr, .. }
        | Expr::GroupBy { expr, .. } => out.push(take_arc(expr)),
        Expr::Binary { left, right, .. }
        | Expr::Let {
            binding: left,
            body: right,
            ..
        } => {
            out.push(take_arc(left));
            out.push(take_arc(right));
        }
        Expr::Call { args, .. } => out.extend(std::mem::take(args)),
        Expr::Conditional {
            condition,
            then_expr,
            else_expr,
        } => {
            out.push(take_arc(condition));
            out.push(take_arc(then_expr));
            out.push(take_arc(else_expr));
        }
    }
}

fn node_ptr(node: &Expr) -> usize {
    std::ptr::from_ref(node) as usize
}

fn checked_depth(depth: usize) -> Result<usize, FactorError> {
    depth
        .checked_add(1)
        .ok_or_else(|| resource_error("expression depth counter overflow"))
}

fn resource_error(detail: &str) -> FactorError {
    FactorError::ResourceLimit {
        detail: detail.to_string(),
    }
}

fn preorder_nodes(root: &Expr) -> Vec<&Expr> {
    let mut out = Vec::new();
    let mut stack = vec![root];
    let mut seen = HashSet::new();
    while let Some(node) = stack.pop() {
        if !seen.insert(node_ptr(node)) {
            continue;
        }
        out.push(node);
        node.for_each_child_rev(|child| stack.push(child));
    }
    out
}

fn postorder_nodes(root: &Expr) -> Vec<&Expr> {
    let mut out = Vec::new();
    let mut stack = vec![(root, false)];
    let mut seen = HashSet::new();
    while let Some((node, exit)) = stack.pop() {
        if exit {
            out.push(node);
            continue;
        }
        if !seen.insert(node_ptr(node)) {
            continue;
        }
        stack.push((node, true));
        node.for_each_child_rev(|child| stack.push((child, false)));
    }
    out
}

fn value_types(root: &Expr) -> HashMap<usize, ValueType> {
    let mut values = HashMap::new();
    for node in postorder_nodes(root) {
        let value = match node {
            Expr::Literal(_) | Expr::Column(_) => ValueType::Scalar,
            Expr::VectorInput(_) => ValueType::Vector,
            Expr::VectorReduce { .. } | Expr::VectorIndex { .. } | Expr::Call { .. } => {
                ValueType::Scalar
            }
            Expr::Binary { left, right, .. } => {
                if values.get(&node_ptr(left)).copied() == Some(ValueType::Scalar)
                    && values.get(&node_ptr(right)).copied() == Some(ValueType::Scalar)
                {
                    ValueType::Scalar
                } else {
                    ValueType::Vector
                }
            }
            Expr::Unary { expr, .. } | Expr::Align { expr, .. } | Expr::GroupBy { expr, .. } => {
                values
                    .get(&node_ptr(expr))
                    .copied()
                    .unwrap_or(ValueType::Scalar)
            }
            Expr::Let { body, .. } => values
                .get(&node_ptr(body))
                .copied()
                .unwrap_or(ValueType::Scalar),
            Expr::Conditional {
                then_expr,
                else_expr,
                ..
            } => {
                let then_type = values
                    .get(&node_ptr(then_expr))
                    .copied()
                    .unwrap_or(ValueType::Scalar);
                if Some(then_type) == values.get(&node_ptr(else_expr)).copied() {
                    then_type
                } else {
                    ValueType::Vector
                }
            }
        };
        values.insert(node_ptr(node), value);
    }
    values
}

#[derive(Clone)]
struct CanonRope(Arc<CanonRopeNode>);

enum CanonRopeNode {
    Text(String),
    Parts(Vec<CanonRope>),
}

impl Drop for CanonRope {
    fn drop(&mut self) {
        fn sentinel() -> Arc<CanonRopeNode> {
            static LEAF: OnceLock<Arc<CanonRopeNode>> = OnceLock::new();
            Arc::clone(LEAF.get_or_init(|| Arc::new(CanonRopeNode::Text(String::new()))))
        }

        let mut work = vec![std::mem::replace(&mut self.0, sentinel())];
        while let Some(node) = work.pop() {
            if let Some(mut node) = Arc::into_inner(node)
                && let CanonRopeNode::Parts(parts) = &mut node
            {
                for mut part in std::mem::take(parts) {
                    work.push(std::mem::replace(&mut part.0, sentinel()));
                }
            }
        }
    }
}

impl CanonRope {
    fn text(text: impl Into<String>) -> Self {
        Self(Arc::new(CanonRopeNode::Text(text.into())))
    }

    fn parts(parts: Vec<Self>) -> Self {
        Self(Arc::new(CanonRopeNode::Parts(parts)))
    }

    fn flatten(&self) -> String {
        let mut output = String::new();
        let mut stack = vec![self];
        while let Some(rope) = stack.pop() {
            match rope.0.as_ref() {
                CanonRopeNode::Text(text) => output.push_str(text),
                CanonRopeNode::Parts(parts) => {
                    for part in parts.iter().rev() {
                        stack.push(part);
                    }
                }
            }
        }
        output
    }
}

struct RopeBytes<'a> {
    stack: Vec<&'a CanonRope>,
    current: Option<(&'a [u8], usize)>,
}

impl<'a> RopeBytes<'a> {
    fn new(rope: &'a CanonRope) -> Self {
        Self {
            stack: vec![rope],
            current: None,
        }
    }
}

impl Iterator for RopeBytes<'_> {
    type Item = u8;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if let Some((bytes, index)) = &mut self.current {
                if let Some(&byte) = bytes.get(*index) {
                    *index += 1;
                    return Some(byte);
                }
                self.current = None;
            }
            let rope = self.stack.pop()?;
            match rope.0.as_ref() {
                CanonRopeNode::Text(text) => self.current = Some((text.as_bytes(), 0)),
                CanonRopeNode::Parts(parts) => {
                    for part in parts.iter().rev() {
                        self.stack.push(part);
                    }
                }
            }
        }
    }
}

fn rope_le(left: &CanonRope, right: &CanonRope) -> bool {
    RopeBytes::new(left).cmp(RopeBytes::new(right)).is_le()
}

fn canonical_iterative(root: &Expr, emit_refs: bool) -> String {
    enum Frame<'a> {
        Enter(&'a Expr),
        Finish(&'a Expr),
        FinishLet(&'a Expr, usize),
        Activate(usize, usize),
        Deactivate(usize),
    }

    let mut frames = vec![Frame::Enter(root)];
    let mut results = Vec::new();
    let mut cache: HashMap<usize, CanonRope> = HashMap::new();
    let mut active_bindings = Vec::new();
    let mut active_slots: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut next_slot = 0usize;

    while let Some(frame) = frames.pop() {
        match frame {
            Frame::Activate(ptr, slot) => {
                active_bindings.push((ptr, slot));
                active_slots.entry(ptr).or_default().push(slot);
            }
            Frame::Deactivate(ptr) => {
                let _ = active_bindings.pop();
                if let Some(slots) = active_slots.get_mut(&ptr) {
                    slots.pop();
                    if slots.is_empty() {
                        active_slots.remove(&ptr);
                    }
                }
            }
            Frame::Enter(node) => {
                let ptr = node_ptr(node);
                if emit_refs
                    && let Some(slot) = active_slots.get(&ptr).and_then(|slots| slots.last())
                {
                    results.push(CanonRope::text(format!("ref(%{slot})")));
                    continue;
                }
                if let Some(result) = cache.get(&ptr) {
                    results.push(result.clone());
                    continue;
                }
                if let Expr::Let { binding, body, .. } = node {
                    next_slot = next_slot.saturating_add(1);
                    let slot = next_slot;
                    let binding_ptr = node_ptr(binding);
                    frames.push(Frame::FinishLet(node, slot));
                    frames.push(Frame::Deactivate(binding_ptr));
                    frames.push(Frame::Enter(body));
                    frames.push(Frame::Activate(binding_ptr, slot));
                    frames.push(Frame::Enter(binding));
                } else {
                    frames.push(Frame::Finish(node));
                    node.for_each_child_rev(|child| frames.push(Frame::Enter(child)));
                }
            }
            Frame::FinishLet(node, slot) => {
                let body = results.pop().unwrap_or_else(|| CanonRope::text(""));
                let binding = results.pop().unwrap_or_else(|| CanonRope::text(""));
                let rope = wrap_canon_rope(
                    "let".to_string(),
                    vec![CanonRope::text(format!("%{slot}")), binding, body],
                );
                cache.insert(node_ptr(node), rope.clone());
                results.push(rope);
            }
            Frame::Finish(node) => {
                let child_count = node.child_count();
                let split_at = results.len().saturating_sub(child_count);
                let children = results.split_off(split_at);
                let rope = canonical_node(node, children, emit_refs);
                cache.insert(node_ptr(node), rope.clone());
                results.push(rope);
            }
        }
    }
    results
        .pop()
        .map_or_else(String::new, |root| root.flatten())
}

fn wrap_canon_rope(head: String, children: Vec<CanonRope>) -> CanonRope {
    let mut parts = vec![CanonRope::text(head), CanonRope::text("(")];
    for (index, child) in children.into_iter().enumerate() {
        if index != 0 {
            parts.push(CanonRope::text(","));
        }
        parts.push(child);
    }
    parts.push(CanonRope::text(")"));
    CanonRope::parts(parts)
}

fn canonical_node(node: &Expr, mut children: Vec<CanonRope>, emit_refs: bool) -> CanonRope {
    let take_first = |items: &mut Vec<CanonRope>| {
        if items.is_empty() {
            CanonRope::text("")
        } else {
            items.remove(0)
        }
    };

    match node {
        Expr::Literal(Literal::Boolean(value)) => CanonRope::text(format!("lit({value})")),
        Expr::Literal(Literal::Integer(value)) if value.unsigned_abs() > (1u64 << 53) => {
            CanonRope::text(format!("lit_int({value})"))
        }
        Expr::Literal(Literal::Integer(value)) => {
            CanonRope::text(format!("lit({})", *value as f64))
        }
        Expr::Literal(Literal::Float(value)) => {
            CanonRope::text(format!("lit({})", if *value == 0.0 { 0.0 } else { *value }))
        }
        Expr::Literal(Literal::Null) => CanonRope::text("lit(null)"),
        Expr::Column(field) => {
            let (prefix, name) = split_field(field);
            CanonRope::text(match prefix {
                Some(frequency) => format!("col({}:{name})", freq_str(frequency)),
                None if emit_refs => format!("col(1d:{name})"),
                None => format!("col({name})"),
            })
        }
        Expr::VectorInput(name) => CanonRope::text(format!("vec({name})")),
        Expr::VectorReduce { op, .. } => wrap_canon_rope(
            "vec_reduce".to_string(),
            vec![
                CanonRope::text(vec_reduce_name(*op)),
                take_first(&mut children),
            ],
        ),
        Expr::VectorIndex { index, .. } => wrap_canon_rope(
            "vec_index".to_string(),
            vec![
                take_first(&mut children),
                CanonRope::text(index.to_string()),
            ],
        ),
        Expr::Binary { op, .. } => {
            if (op == "add" || op == "mul")
                && let [left, right] = children.as_slice()
                && !rope_le(left, right)
            {
                children.swap(0, 1);
            }
            wrap_canon_rope(op.clone(), children)
        }
        Expr::Unary { op, .. } => wrap_canon_rope(op.clone(), children),
        Expr::Call { name, .. } => {
            if is_binary_name(name)
                && (name == "add" || name == "mul")
                && let [left, right] = children.as_slice()
                && !rope_le(left, right)
            {
                children.swap(0, 1);
            }
            wrap_canon_rope(name.clone(), children)
        }
        Expr::Let { .. } => {
            let binding = take_first(&mut children);
            let body = take_first(&mut children);
            wrap_canon_rope(
                "let".to_string(),
                vec![CanonRope::text("%0"), binding, body],
            )
        }
        Expr::Align { rule, target, .. } => wrap_canon_rope(
            "align".to_string(),
            vec![
                CanonRope::text(rule_str(*rule)),
                CanonRope::text(freq_str(*target)),
                take_first(&mut children),
            ],
        ),
        Expr::GroupBy { keys, .. } => {
            let key_text = keys
                .iter()
                .map(|key| match key {
                    GroupKeyDecl::Field(field) => {
                        let (prefix, name) = split_field(&field.0);
                        match prefix {
                            Some(frequency) => format!("{}:{name}", freq_str(frequency)),
                            None if emit_refs => format!("1d:{name}"),
                            None => name.to_string(),
                        }
                    }
                    GroupKeyDecl::Frequency(frequency) => freq_str(*frequency).to_string(),
                })
                .collect::<Vec<_>>()
                .join(",");
            wrap_canon_rope(
                "group_by".to_string(),
                vec![
                    CanonRope::text(format!("[{key_text}]")),
                    take_first(&mut children),
                ],
            )
        }
        Expr::Conditional { .. } => wrap_canon_rope("cond".to_string(), children),
    }
}

fn render_source_iterative(root: &Expr) -> String {
    enum Frame<'a> {
        Enter(&'a Expr),
        Finish(&'a Expr),
        Activate(usize, &'a str),
        Deactivate(usize),
    }

    let mut frames = vec![Frame::Enter(root)];
    let mut results: Vec<CanonRope> = Vec::new();
    let mut active_names: HashMap<usize, Vec<&str>> = HashMap::new();

    while let Some(frame) = frames.pop() {
        match frame {
            Frame::Activate(ptr, name) => {
                active_names.entry(ptr).or_default().push(name);
            }
            Frame::Deactivate(ptr) => {
                if let Some(names) = active_names.get_mut(&ptr) {
                    names.pop();
                    if names.is_empty() {
                        active_names.remove(&ptr);
                    }
                }
            }
            Frame::Enter(node) => {
                let ptr = node_ptr(node);
                if let Some(&bound_name) = active_names.get(&ptr).and_then(|names| names.last()) {
                    results.push(CanonRope::text(bound_name));
                    continue;
                }
                if let Expr::Let {
                    name,
                    binding,
                    body,
                } = node
                {
                    let binding_ptr = node_ptr(binding);
                    frames.push(Frame::Finish(node));
                    frames.push(Frame::Deactivate(binding_ptr));
                    frames.push(Frame::Enter(body));
                    frames.push(Frame::Activate(binding_ptr, name.as_str()));
                    frames.push(Frame::Enter(binding));
                } else {
                    frames.push(Frame::Finish(node));
                    node.for_each_child_rev(|child| frames.push(Frame::Enter(child)));
                }
            }
            Frame::Finish(node) => {
                let child_count = node.child_count();
                let start = results.len().saturating_sub(child_count);
                let children = results.split_off(start);
                results.push(render_source_node(node, children));
            }
        }
    }

    results.pop().map(|rope| rope.flatten()).unwrap_or_default()
}

fn render_comma_separated(items: impl IntoIterator<Item = CanonRope>) -> Vec<CanonRope> {
    let mut parts = Vec::new();
    for (idx, item) in items.into_iter().enumerate() {
        if idx != 0 {
            parts.push(CanonRope::text(", "));
        }
        parts.push(item);
    }
    parts
}

fn render_call_rope(head: impl Into<String>, args: Vec<CanonRope>) -> CanonRope {
    let mut parts = Vec::with_capacity(args.len().saturating_mul(2) + 3);
    parts.push(CanonRope::text(head));
    parts.push(CanonRope::text("("));
    parts.extend(render_comma_separated(args));
    parts.push(CanonRope::text(")"));
    CanonRope::parts(parts)
}

fn render_bracketed_multi_reg(
    name: &str,
    mut children: Vec<CanonRope>,
    trailing_count: usize,
) -> CanonRope {
    let regressors_start = 1 + trailing_count;
    if children.len() <= regressors_start {
        return render_call_rope(name, children);
    }
    let regressors = children.split_off(regressors_start);
    let mut iter = children.into_iter();
    let Some(y) = iter.next() else {
        return render_call_rope(name, Vec::new());
    };
    let trailing: Vec<CanonRope> = iter.collect();
    let mut bracket = Vec::with_capacity(regressors.len().saturating_mul(2) + 2);
    bracket.push(CanonRope::text("["));
    bracket.extend(render_comma_separated(regressors));
    bracket.push(CanonRope::text("]"));
    let mut ordered = Vec::with_capacity(2 + trailing.len());
    ordered.push(y);
    ordered.push(CanonRope::parts(bracket));
    ordered.extend(trailing);
    render_call_rope(name, ordered)
}

fn render_source_node(node: &Expr, children: Vec<CanonRope>) -> CanonRope {
    match node {
        Expr::Literal(Literal::Boolean(b)) => CanonRope::text(if *b { "true" } else { "false" }),
        Expr::Literal(Literal::Integer(i)) => {
            if *i == i64::MIN {
                CanonRope::text("sub(-9223372036854775807, 1)")
            } else {
                CanonRope::text(i.to_string())
            }
        }
        Expr::Literal(Literal::Float(f)) => {
            if *f == 0.0 {
                CanonRope::text("0.0")
            } else if f.is_finite() {
                let s = f.to_string();
                if s.contains('.') || s.contains('e') || s.contains('E') {
                    CanonRope::text(s)
                } else {
                    CanonRope::text(format!("{s}.0"))
                }
            } else {
                CanonRope::text("null")
            }
        }
        Expr::Literal(Literal::Null) => CanonRope::text("null"),
        Expr::Column(field) => CanonRope::text(field.clone()),
        Expr::VectorInput(name) => CanonRope::text(format!("vec({name})")),
        Expr::VectorReduce { op, .. } => render_call_rope(vec_reduce_name(*op), children),
        Expr::VectorIndex { index, .. } => {
            let mut args = children;
            args.push(CanonRope::text(index.to_string()));
            render_call_rope("vec_index", args)
        }
        Expr::Unary { op, .. } => render_call_rope(op.clone(), children),
        Expr::Binary { op, .. } => render_call_rope(op.clone(), children),
        Expr::Call { name, .. } => match name.as_str() {
            "ts_multi_ols_beta" => render_bracketed_multi_reg(name, children, 4),
            "ts_multi_ols_resid" | "ts_multi_ols_rsquare" | "cs_regbetas" => {
                render_bracketed_multi_reg(name, children, 3)
            }
            "ts_multi_wls_beta" => render_bracketed_multi_reg(name, children, 5),
            "ts_multi_wls_resid" | "ts_multi_wls_rsquare" => {
                render_bracketed_multi_reg(name, children, 4)
            }
            _ => render_call_rope(name.clone(), children),
        },
        Expr::Let { name, .. } => {
            let mut iter = children.into_iter();
            let binding = iter.next().unwrap_or_else(|| CanonRope::text("null"));
            let body = iter.next().unwrap_or_else(|| CanonRope::text("null"));
            CanonRope::parts(vec![
                CanonRope::text(name.clone()),
                CanonRope::text(" = "),
                binding,
                CanonRope::text("; "),
                body,
            ])
        }
        Expr::Align { rule, target, .. } => {
            let mut args = children;
            args.push(CanonRope::text(rule_str(*rule)));
            args.push(CanonRope::text(freq_str(*target)));
            render_call_rope("align", args)
        }
        Expr::GroupBy { keys, .. } => {
            let mut args = children;
            for key in keys {
                match key {
                    GroupKeyDecl::Field(field) => args.push(CanonRope::text(field.0.clone())),
                    GroupKeyDecl::Frequency(freq) => args.push(CanonRope::text(freq_str(*freq))),
                }
            }
            render_call_rope("group_by", args)
        }
        Expr::Conditional { .. } => render_call_rope("if", children),
    }
}

fn push_unique(seen: &mut Vec<String>, s: String) {
    if !seen.contains(&s) {
        seen.push(s);
    }
}

fn push_field(seen: &mut Vec<String>, out: &mut Vec<FieldName>, f: FieldName) {
    if !seen.contains(&f.0) {
        seen.push(f.0.clone());
        out.push(f);
    }
}

fn finer(a: Frequency, b: Frequency) -> Frequency {
    if freq_rank(a) <= freq_rank(b) { a } else { b }
}

fn merge_output_freq(left: (Frequency, bool), right: (Frequency, bool)) -> (Frequency, bool) {
    match (left, right) {
        ((_, true), (_, true)) => (Frequency::D1, true),
        ((_, true), (freq, false)) | ((freq, false), (_, true)) => (freq, false),
        ((a, false), (b, false)) => (finer(a, b), false),
    }
}

fn is_binary_name(name: &str) -> bool {
    matches!(
        name,
        "add"
            | "sub"
            | "mul"
            | "div"
            | "pow"
            | "gt"
            | "ge"
            | "lt"
            | "le"
            | "eq"
            | "ne"
            | "and"
            | "or"
    )
}

// ---------------------------------------------------------------------------
// Pure AST/parameter literal helpers (shared by `checked`, `kernels`, `eval`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CalendarFreq {
    W1,
    M1,
    Q1,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CalendarAgg {
    Last,
    First,
    Sum,
    Mean,
    Std,
    Max,
    Min,
    Prod,
}

/// Decode string-literal category hash for `resample_calendar` frequency (`"1W"`, `"1M"`, `"1Q"`).
pub(crate) fn decode_calendar_freq(hash: i64) -> Option<CalendarFreq> {
    if hash == stable_category_hash_i64("1W") {
        Some(CalendarFreq::W1)
    } else if hash == stable_category_hash_i64("1M") {
        Some(CalendarFreq::M1)
    } else if hash == stable_category_hash_i64("1Q") {
        Some(CalendarFreq::Q1)
    } else {
        None
    }
}

/// Decode string-literal category hash for `resample_calendar` aggregation.
pub(crate) fn decode_calendar_agg(hash: i64) -> Option<CalendarAgg> {
    if hash == stable_category_hash_i64("last") {
        Some(CalendarAgg::Last)
    } else if hash == stable_category_hash_i64("first") {
        Some(CalendarAgg::First)
    } else if hash == stable_category_hash_i64("sum") {
        Some(CalendarAgg::Sum)
    } else if hash == stable_category_hash_i64("mean") {
        Some(CalendarAgg::Mean)
    } else if hash == stable_category_hash_i64("std") {
        Some(CalendarAgg::Std)
    } else if hash == stable_category_hash_i64("max") {
        Some(CalendarAgg::Max)
    } else if hash == stable_category_hash_i64("min") {
        Some(CalendarAgg::Min)
    } else if hash == stable_category_hash_i64("prod") {
        Some(CalendarAgg::Prod)
    } else {
        None
    }
}

/// Exact scalar power semantics shared by compile-time parameter folding and runtime `pow`.
#[inline]
pub(crate) fn power_f64(base: f64, exponent: f64) -> f64 {
    if exponent == 0.5 && base.is_finite() && base >= 0.0 {
        if base == 0.0 { 0.0 } else { base.sqrt() }
    } else {
        base.powf(exponent)
    }
}
