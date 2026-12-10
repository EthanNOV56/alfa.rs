//! Evaluation engine (L2-P2; cr-l2-007 A-09/A-15).
#![allow(
    clippy::needless_range_loop,
    reason = "index-heavy multi-panel row/column evaluation loops"
)]

//!
//! Daily batch evaluation consumes one data `Panel`; scalar columns are
//! resolved through that panel's canonical field read surface.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::io::Write as _;
use std::sync::Arc;

use alfars_contracts::domain_ids::expr::FactorId;
use alfars_contracts::market::missing::MissingReason;
use alfars_core::codec::canonical_json::Sha256Sink;
use alfars_core::ids::{FieldName, InstrumentId, Sha256Hex, stable_category_hash_i64};
use alfars_core::time::{DateRange, Frequency, TradingDate};
use alfars_data::{
    EventView, NeighborView, Panel, PanelCore, PanelVersion, QualityMark, VectorSlice,
};
use chrono::Datelike;
use ndarray::{Array2, ArrayView2};

use crate::ast::{
    Expr, Literal, ValueType, decode_calendar_agg, decode_calendar_freq, split_field,
};
use crate::checked::{CheckedExpr, OperatorConstructionClosureEntry};
use crate::error::{FactorError, FactorVersion, RevisionReason};
use crate::kernels::calendar;
use crate::kernels::cs;
use crate::kernels::ewm;
use crate::kernels::group as group_stats;
use crate::kernels::microstructure;
use crate::kernels::peer_graph;
use crate::kernels::pricing;
use crate::kernels::regression_cs;
use crate::kernels::tail_econ;
use crate::kernels::ts as kernels;
use crate::numerics::qr as ols_qr;
use crate::numerics::regression as regression_exact;
use crate::operator::OperatorRegistry;

mod partition;
pub use partition::ScalarPartition;

#[derive(Debug, Clone, PartialEq)]
pub enum ExprInput {
    Panel(Box<Panel>),
    Vector(VectorSlice),
    Neighbor(NeighborView),
    Event(EventView),
}

impl ExprInput {
    pub fn panel(panel: Panel) -> Self {
        Self::Panel(Box::new(panel))
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct CheckedInputRequirement {
    field: FieldName,
    frequency: Frequency,
    dtype: ValueType,
}

impl CheckedInputRequirement {
    pub fn field(&self) -> &FieldName {
        &self.field
    }

    pub fn frequency(&self) -> Frequency {
        self.frequency
    }

    pub fn dtype(&self) -> ValueType {
        self.dtype
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct PreparedEvalRequest {
    factor_id: FactorId,
    expression: CheckedExpr,
    inputs: Arc<[ExprInput]>,
    market: String,
    window: Option<DateRange>,
    participation: Option<Participation>,
    /// Optional pre-materialized dense `(n_rows * n_instr)` byte participation mask
    /// `(bits, min_count, fingerprint)` avoiding `BTreeSet` round-trips in cascading
    /// universe chains (AF-035).
    dense_participation: Option<(Arc<Vec<u8>>, usize, String)>,
    /// Optional sorted exchange trading-calendar epoch days injected by L3 `alfars-lab`
    /// for `cal_trading_days_between` (AF-066). When `None`, falls back to the panel's
    /// sorted trading date axis.
    pub calendar_days: Option<Arc<[i32]>>,
    required_inputs: Vec<CheckedInputRequirement>,
    executable_operator_closure: Vec<OperatorConstructionClosureEntry>,
}

impl PreparedEvalRequest {
    pub fn new(
        factor_id: FactorId,
        expression: CheckedExpr,
        inputs: Vec<ExprInput>,
        market: String,
        window: Option<DateRange>,
        participation: Option<Participation>,
        registry: &OperatorRegistry,
    ) -> Result<Self, FactorError> {
        Self::new_shared(
            factor_id,
            expression,
            inputs.into(),
            market,
            window,
            participation,
            registry,
        )
    }

    /// Reuse immutable input carriers without cloning their owned panels.
    /// Capability checks retain the same ordering as the owning constructor.
    pub fn new_shared(
        factor_id: FactorId,
        expression: CheckedExpr,
        inputs: Arc<[ExprInput]>,
        market: String,
        window: Option<DateRange>,
        participation: Option<Participation>,
        registry: &OperatorRegistry,
    ) -> Result<Self, FactorError> {
        // Capability and closure checks intentionally precede even enumerating
        // the opaque input carrier vector (expr I-50).
        expression.require_executable(registry)?;
        require_structural_evaluation_capability(&expression)?;
        ensure_constructible_leaves(&expression)?;
        if window.is_some() {
            return Err(FactorError::ContractViolation {
                detail: "EvalRequest.window requires a Data-owned projected PanelVersion; provide a windowed Panel with window=None until that projection exists"
                    .to_string(),
            });
        }
        let required_inputs = checked_input_requirements(&expression)?;
        validate_prepared_vector_indices(&expression, &inputs)?;
        let executable_operator_closure = expression.operator_construction_closure().to_vec();
        Ok(Self {
            factor_id,
            expression,
            inputs,
            market,
            window,
            participation,
            dense_participation: None,
            calendar_days: None,
            required_inputs,
            executable_operator_closure,
        })
    }

    /// Attach an explicit sorted exchange trading calendar (epoch days) for
    /// `cal_trading_days_between` evaluation (AF-066).
    pub fn with_calendar_days(mut self, calendar_days: Option<Arc<[i32]>>) -> Self {
        self.calendar_days = calendar_days;
        self
    }

    /// Reuse immutable input carriers with a pre-built dense `(n_rows * n_instr)`
    /// membership byte mask, avoiding `BTreeSet` round-trips in cascading universe evaluation.
    pub fn new_shared_with_dense_mask(
        factor_id: FactorId,
        expression: CheckedExpr,
        inputs: Arc<[ExprInput]>,
        market: String,
        window: Option<DateRange>,
        dense_mask: Option<(Arc<Vec<u8>>, usize, String)>,
        registry: &OperatorRegistry,
    ) -> Result<Self, FactorError> {
        let mut req = Self::new_shared(
            factor_id, expression, inputs, market, window, None, registry,
        )?;
        req.dense_participation = dense_mask;
        Ok(req)
    }

    pub fn expression(&self) -> &CheckedExpr {
        &self.expression
    }

    pub fn required_inputs(&self) -> &[CheckedInputRequirement] {
        &self.required_inputs
    }

    pub fn executable_operator_closure(&self) -> &[OperatorConstructionClosureEntry] {
        &self.executable_operator_closure
    }
}

/// cr-064: the evaluation-side participation mask. `members` is aligned to
/// the eval rows (one set of panel instrument ids per row); `min_count`
/// is the run-level floor — a row whose valid-member count falls below it
/// is a hard Err (never an unstable statistic); `fingerprint` identifies
/// the mask in the factor's deterministic fingerprint.
#[derive(Debug, Clone, PartialEq)]
pub struct Participation {
    pub members: Vec<std::collections::BTreeSet<InstrumentId>>,
    pub min_count: usize,
    pub fingerprint: String,
}

/// Vector values: rows × instruments × dim.
type VecPanel = Vec<Vec<Vec<f64>>>;

fn checked_input_requirements(
    expression: &CheckedExpr,
) -> Result<Vec<CheckedInputRequirement>, FactorError> {
    let mut stack = vec![expression.normalized()];
    let mut seen_nodes = HashSet::new();
    let mut requirements = HashMap::<(String, ValueType), CheckedInputRequirement>::new();
    while let Some(node) = stack.pop() {
        let pointer = std::ptr::from_ref(node) as usize;
        if !seen_nodes.insert(pointer) {
            continue;
        }
        match node {
            Expr::Column(field) => {
                let (frequency, _) = split_field(field);
                requirements
                    .entry((field.clone(), ValueType::Scalar))
                    .or_insert(CheckedInputRequirement {
                        field: FieldName(field.clone()),
                        frequency: frequency.unwrap_or(Frequency::D1),
                        dtype: ValueType::Scalar,
                    });
            }
            Expr::VectorInput(field) => {
                requirements
                    .entry((field.clone(), ValueType::Vector))
                    .or_insert(CheckedInputRequirement {
                        field: FieldName(field.clone()),
                        frequency: Frequency::D1,
                        dtype: ValueType::Vector,
                    });
            }
            Expr::GroupBy { keys, .. } => {
                for key in keys {
                    if let super::ast::GroupKeyDecl::Field(field) = key {
                        let (frequency, _) = split_field(&field.0);
                        requirements
                            .entry((field.0.clone(), ValueType::Scalar))
                            .or_insert(CheckedInputRequirement {
                                field: field.clone(),
                                frequency: frequency.unwrap_or(Frequency::D1),
                                dtype: ValueType::Scalar,
                            });
                    }
                }
            }
            Expr::Let { body, .. } => {
                stack.push(body);
                continue;
            }
            _ => {}
        }
        node.for_each_child_rev(|child| stack.push(child));
    }
    let mut requirements = requirements.into_values().collect::<Vec<_>>();
    requirements.sort_by(|left, right| {
        left.field
            .0
            .cmp(&right.field.0)
            .then_with(|| format!("{:?}", left.dtype).cmp(&format!("{:?}", right.dtype)))
    });
    Ok(requirements)
}

fn validate_prepared_vector_indices(
    expression: &CheckedExpr,
    inputs: &[ExprInput],
) -> Result<(), FactorError> {
    let mut dimensions = HashMap::<String, usize>::new();
    let mut vector_slice_index = 0usize;
    for input in inputs {
        let ExprInput::Vector(slice) = input else {
            continue;
        };
        let slice_index = vector_slice_index;
        vector_slice_index += 1;
        for field in &slice.columns {
            match dimensions.get(field.name.as_str()) {
                Some(expected) if *expected != field.dim => {
                    return Err(FactorError::ContractViolation {
                        detail: format!(
                            "vector field '{}' declared dimension {} in slice {slice_index}, expected {} across all instrument slices",
                            field.name.as_str(),
                            field.dim,
                            expected
                        ),
                    });
                }
                Some(_) => {}
                None => {
                    dimensions.insert(field.name.0.clone(), field.dim);
                }
            }
        }
    }

    let mut stack = vec![expression.normalized()];
    let mut seen = HashSet::new();
    while let Some(node) = stack.pop() {
        let pointer = std::ptr::from_ref(node) as usize;
        if !seen.insert(pointer) {
            continue;
        }
        if let Expr::VectorIndex { expr, index } = node {
            let mut subtree = vec![expr.as_ref()];
            let mut subtree_seen = HashSet::new();
            while let Some(candidate) = subtree.pop() {
                let candidate_pointer = std::ptr::from_ref(candidate) as usize;
                if !subtree_seen.insert(candidate_pointer) {
                    continue;
                }
                if let Expr::VectorInput(field) = candidate
                    && dimensions
                        .get(field)
                        .is_some_and(|dimension| *index >= *dimension)
                {
                    return Err(FactorError::ContractViolation {
                        detail: format!("vec_index out of bounds: {index}"),
                    });
                }
                candidate.for_each_child(|child| subtree.push(child));
            }
        }
        node.for_each_child(|child| stack.push(child));
    }
    Ok(())
}

#[derive(Clone)]
enum EvalResult {
    Scalar(Arc<Array2<f64>>),
    Vector(Arc<VecPanel>),
}

/// Evaluation edges, in the existing deterministic demand order. A Let owns
/// its binding but demands it only through references reached from its body.
fn evaluation_children(node: &Expr) -> impl DoubleEndedIterator<Item = &Expr> {
    let count = match node {
        Expr::Let { .. } => 1,
        Expr::Align { .. } | Expr::GroupBy { .. } => 0,
        _ => node.child_count(),
    };
    (0..count).filter_map(move |index| match node {
        Expr::Let { body, .. } => Some(body.as_ref()),
        _ => node.child_at(index).map(Arc::as_ref),
    })
}

fn remaining_consumers(expr: &Expr) -> Result<HashMap<*const Expr, usize>, FactorError> {
    let mut remaining = HashMap::new();
    let mut seen = HashSet::new();
    let mut pending = vec![expr];
    while let Some(node) = pending.pop() {
        if !seen.insert(node as *const Expr) {
            continue;
        }
        for child in evaluation_children(node) {
            let count = remaining.entry(child as *const Expr).or_insert(0usize);
            *count = count
                .checked_add(1)
                .ok_or_else(|| FactorError::ResourceLimit {
                    detail: "expression consumer count overflow".into(),
                })?;
            pending.push(child);
        }
    }
    Ok(remaining)
}

/// Axis-free cache cardinality in the evaluator's demand order. Count aliases
/// and the newly inserted result before releasing its children conservatively.
/// This excludes inputs, kernel workspaces and result ownership; it is not the
/// whole-request memory estimate governed by DEBT-013.
pub fn scalar_cache_slots(expression: &CheckedExpr) -> Result<usize, FactorError> {
    let expr = expression.normalized();
    let mut remaining = remaining_consumers(expr)?;
    let mut pending = vec![(expr, false)];
    let mut cached = HashSet::new();
    let mut peak = 0;
    while let Some((node, exiting)) = pending.pop() {
        let key = node as *const Expr;
        if !exiting {
            if cached.contains(&key) {
                continue;
            }
            match node {
                Expr::Literal(_)
                | Expr::Column(_)
                | Expr::Binary { .. }
                | Expr::Unary { .. }
                | Expr::Call { .. }
                | Expr::Let { .. }
                | Expr::Conditional { .. } => {}
                Expr::VectorInput(_)
                | Expr::VectorReduce { .. }
                | Expr::VectorIndex { .. }
                | Expr::Align { .. }
                | Expr::GroupBy { .. } => {
                    return Err(FactorError::ContractViolation {
                        detail: "scalar cache-slot bound requires supported scalar carriers".into(),
                    });
                }
            }
            pending.push((node, true));
            pending.extend(evaluation_children(node).rev().map(|child| (child, false)));
            continue;
        }
        if !cached.insert(key) {
            return Err(FactorError::ContractViolation {
                detail: "scalar cache-slot identity inconsistency".into(),
            });
        }
        peak = peak.max(cached.len());
        for child in evaluation_children(node) {
            let key = child as *const Expr;
            let count = remaining
                .get_mut(&key)
                .ok_or_else(|| FactorError::ContractViolation {
                    detail: "scalar cache-slot consumer identity inconsistency".into(),
                })?;
            *count = count
                .checked_sub(1)
                .ok_or_else(|| FactorError::ContractViolation {
                    detail: "scalar cache-slot consumer count underflow".into(),
                })?;
            if *count == 0 && !cached.remove(&key) {
                return Err(FactorError::ContractViolation {
                    detail: "scalar cache-slot consumed result is absent".into(),
                });
            }
        }
    }
    Ok(peak)
}

pub struct EvalEngine {
    registry: OperatorRegistry,
}

struct EvalCtx<'a> {
    rows: Vec<TradingDate>,
    instruments: Vec<InstrumentId>,
    scalar_panel: &'a Panel,
    vector_fields: HashMap<String, Vec<&'a VectorSlice>>,
    neighbor: Option<&'a NeighborView>,
    /// cr-064: per-row participation (None = all instruments participate).
    participation: Option<&'a Participation>,
    /// Dense `(full_rows * full_n_instr)` membership byte mask prebuilt once in `bind`
    /// so hot CS/output loops index O(1) instead of `BTreeSet::contains`.
    participation_mask: Option<Arc<Vec<u8>>>,
    participation_min_count: usize,
    full_n_instr: usize,
    row_offset: usize,
    column_offset: usize,
    partition_history: Option<&'a HashMap<usize, usize>>,
    progress: Option<&'a std::cell::Cell<usize>>,
    /// Optional sorted exchange trading calendar epoch days (AF-066).
    pub(crate) calendar_days: Option<Arc<[i32]>>,
    expression: &'a CheckedExpr,
    /// Evaluation-local derived string labels (from `str_slice` and synthetic `symbol`).
    derived_labels: std::cell::RefCell<ahash::AHashMap<i64, Arc<str>>>,
}

impl EvalCtx<'_> {
    fn lookup_label(&self, hash: i64) -> Option<Arc<str>> {
        if let Some(label) = self.derived_labels.borrow().get(&hash) {
            return Some(Arc::clone(label));
        }
        if let Some(literal) = self.expression.string_literal(hash) {
            return Some(Arc::from(literal));
        }
        self.scalar_panel.lookup_category_label(hash)
    }

    fn record_derived_label(&self, hash: i64, label: Arc<str>) {
        self.derived_labels
            .borrow_mut()
            .entry(hash)
            .or_insert(label);
    }
    #[inline(always)]
    fn has_participation(&self) -> bool {
        self.participation_mask.is_some() || self.participation.is_some()
    }

    #[inline(always)]
    fn min_participation_count(&self) -> usize {
        self.participation_min_count
    }

    #[inline(always)]
    fn is_member(&self, r: usize, c: usize) -> bool {
        if let Some(ref bits) = self.participation_mask {
            bits[(self.row_offset + r) * self.full_n_instr + self.column_offset + c] != 0
        } else if let Some(mask) = self.participation {
            mask.members[self.row_offset + r].contains(&self.instruments[c])
        } else {
            true
        }
    }

    fn valid_from(&self, node: &Expr) -> usize {
        if self.row_offset == 0 {
            0
        } else {
            self.partition_history
                .map_or(0, |history| history[&(node as *const Expr as usize)])
                .min(self.rows.len())
        }
    }
}

fn mask_nonmembers(panel: &mut Array2<f64>, ctx: &EvalCtx<'_>) {
    if ctx.has_participation() {
        for r in 0..ctx.rows.len() {
            for i in 0..ctx.instruments.len() {
                if !ctx.is_member(r, i)
                    && let Some(slot) = panel.get_mut((r, i))
                {
                    *slot = f64::NAN;
                }
            }
        }
    }
}

fn arg_view<'a, T: std::borrow::Borrow<Array2<f64>>>(
    panels: &'a [T],
    index: usize,
    op: &str,
) -> Result<ndarray::ArrayView2<'a, f64>, FactorError> {
    panels
        .get(index)
        .map(|p| p.borrow().view())
        .ok_or_else(|| FactorError::ContractViolation {
            detail: format!("operator '{op}' missing argument at position {index}"),
        })
}

fn write_panel_col(panel: &mut Array2<f64>, col_idx: usize, values: &[f64]) {
    for (dst, &src) in panel.column_mut(col_idx).iter_mut().zip(values.iter()) {
        *dst = src;
    }
}

fn write_panel_row(panel: &mut Array2<f64>, row_idx: usize, values: &[f64]) {
    for (dst, &src) in panel.row_mut(row_idx).iter_mut().zip(values.iter()) {
        *dst = src;
    }
}

impl EvalEngine {
    pub fn new(registry: &OperatorRegistry) -> Self {
        Self {
            registry: registry.clone(),
        }
    }

    /// Static memory estimate (DEBT-013): Σ unique nodes × rows × instruments
    /// × 8B + rolling-window scratch (max window × 8B per series).
    // DEBT-013: authentic peak-RSS calibration and Lab admission remain pending.
    pub fn estimate_memory(&self, request: &PreparedEvalRequest) -> Result<usize, FactorError> {
        request.expression.exact_matches_registry(&self.registry)?;
        let stats = request.expression.structural();
        let ctx = Self::bind(request)?;
        let rows = ctx.rows.len().max(1);
        let instruments = ctx.instruments.len().max(1);
        let max_window = max_ts_window(request.expression.normalized()).unwrap_or(1);
        // `eval_expression_with_cache::<true>` drops each intermediate tensor as
        // soon as `remaining_consumers` reaches 0. Use the exact peak live cache
        // slot count (+1 transient kernel buffer, capped at `unique_nodes` so
        // tiny graphs remain exact) instead of summing all AST nodes.
        let live_slots = scalar_cache_slots(&request.expression)
            .map(|peak| {
                peak.max(1)
                    .saturating_add(1)
                    .min(stats.unique_nodes().max(1))
            })
            .unwrap_or_else(|_| stats.unique_nodes().max(1));
        let node_outputs = live_slots
            .checked_mul(rows)
            .and_then(|value| value.checked_mul(instruments))
            .and_then(|value| value.checked_mul(std::mem::size_of::<f64>()))
            .ok_or_else(memory_estimate_overflow)?;
        let rolling = max_window
            .checked_mul(instruments)
            .and_then(|value| value.checked_mul(std::mem::size_of::<f64>()))
            .ok_or_else(memory_estimate_overflow)?;
        node_outputs
            .checked_add(rolling)
            .ok_or_else(memory_estimate_overflow)
    }

    /// I-14 engine-entry hygiene: reject Inf in input columns.
    fn entry_hygiene(ctx: &EvalCtx) -> Result<(), FactorError> {
        for field in ctx.scalar_panel.fields() {
            let values = ctx
                .scalar_panel
                .field_values(field)
                .map_err(data_contract_error)?;
            if values.iter().any(|value| value.is_infinite()) {
                return Err(FactorError::Numerical {
                    detail: "inf in engine input panel".to_string(),
                });
            }
        }
        for slices in ctx.vector_fields.values() {
            for s in slices {
                for f in &s.columns {
                    if f.values.iter().flatten().any(|v| v.is_infinite()) {
                        return Err(FactorError::Numerical {
                            detail: "inf in engine input vector column".to_string(),
                        });
                    }
                }
            }
        }
        Ok(())
    }

    pub fn evaluate_batch(
        &self,
        request: &PreparedEvalRequest,
    ) -> Result<FactorValue, FactorError> {
        request.expression.require_executable(&self.registry)?;
        ensure_constructible_leaves(&request.expression)?;
        if request.window.is_some() {
            // DEBT-098: only Data can mint a projected PanelVersion whose
            // fingerprint and output axes remain mutually consistent.
            return Err(FactorError::ContractViolation {
                detail: "EvalRequest.window requires a Data-owned projected PanelVersion; provide a windowed Panel with window=None until that projection exists"
                    .to_string(),
            });
        }
        let ctx = Self::bind(request)?;
        Self::entry_hygiene(&ctx)?;
        ensure_composed_scalar_missing_reasons(request.expression.normalized(), ctx.scalar_panel)?;
        let matrix = self.eval_panel(request.expression.normalized(), &ctx)?;
        Self::build_factor_value(request, &ctx, matrix)
    }

    /// Evaluate directly into a flat row-major `(n_rows * n_instr)` `Vec<f64>` with
    /// full hygiene and participation masking, skipping `PanelCore`/`FactorValue` wrapper copies.
    pub fn evaluate_raw_matrix(
        &self,
        request: &PreparedEvalRequest,
    ) -> Result<Vec<f64>, FactorError> {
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
        ensure_composed_scalar_missing_reasons(request.expression.normalized(), ctx.scalar_panel)?;
        let mut matrix = self.eval_panel(request.expression.normalized(), &ctx)?;
        if ctx.has_participation() {
            for r in 0..ctx.rows.len() {
                for c in 0..ctx.instruments.len() {
                    if !ctx.is_member(r, c) {
                        matrix[[r, c]] = f64::NAN;
                    }
                }
            }
        }
        let (raw, offset) = matrix.into_raw_vec_and_offset();
        debug_assert_eq!(offset, Some(0));
        Ok(raw)
    }

    // ------------------------------------------------------------------
    // Binding
    // ------------------------------------------------------------------

    fn bind<'a>(request: &'a PreparedEvalRequest) -> Result<EvalCtx<'a>, FactorError> {
        let mut data_panel = None;
        let mut vector_fields: HashMap<String, Vec<&VectorSlice>> = HashMap::new();
        let mut neighbor = None;
        for input in request.inputs.iter() {
            match input {
                ExprInput::Panel(panel) => {
                    if data_panel.replace(panel.as_ref()).is_some() {
                        return Err(FactorError::ContractViolation {
                            detail: "EvalRequest accepts exactly one scalar Panel".to_string(),
                        });
                    }
                }
                ExprInput::Vector(s) => {
                    let mut names = std::collections::HashSet::new();
                    for f in &s.columns {
                        if !names.insert(f.name.as_str()) {
                            return Err(FactorError::ContractViolation {
                                detail: format!(
                                    "vector slice contains duplicate field '{}'",
                                    f.name.as_str()
                                ),
                            });
                        }
                        if f.dim == 0
                            || f.values.len() != s.rows.len()
                            || f.missing.len() != s.rows.len()
                            || f.values.iter().any(|row| row.len() != f.dim)
                        {
                            return Err(FactorError::ContractViolation {
                                detail: format!(
                                    "vector field '{}' shape does not match rows/dim",
                                    f.name.as_str()
                                ),
                            });
                        }
                        vector_fields.entry(f.name.0.clone()).or_default().push(s);
                    }
                }
                ExprInput::Neighbor(view) => {
                    if neighbor.replace(view).is_some() {
                        return Err(FactorError::ContractViolation {
                            detail: "EvalRequest accepts at most one NeighborView".to_string(),
                        });
                    }
                }
                ExprInput::Event(_) => {} // event_agg seam pending (cr-l2-007 A-13)
            }
        }
        let scalar_panel = data_panel.ok_or_else(|| FactorError::ContractViolation {
            detail: "EvalRequest requires exactly one scalar data Panel".to_string(),
        })?;
        let panel_market = scalar_panel.version().calendar().market();
        if request.market != panel_market {
            return Err(FactorError::ContractViolation {
                detail: format!(
                    "EvalRequest market {:?} does not match bound PanelVersion calendar market {:?}",
                    request.market, panel_market
                ),
            });
        }
        // CR-201: the panel-bound leaf gate is authoritative. Construction
        // admits a pure-Q1 expression on Q1 semantics, but only a panel of the
        // same frequency may bind its leaves; every other leaf/panel mix is a
        // guardrail (no silent reinterpretation, no finer-frequency fallback).
        ensure_leaf_frequencies(
            request.expression.normalized(),
            scalar_panel.version().frequency(),
        )?;
        let rows = scalar_panel.dates().to_vec();
        let instruments = scalar_panel.instruments().to_vec();
        if let Some(view) = neighbor {
            validate_neighbor_view(view, &instruments)?;
        }

        for (name, slices) in &vector_fields {
            if slices.len() != instruments.len() {
                return Err(FactorError::ContractViolation {
                    detail: format!(
                        "vector field '{name}' slice count {} != instrument count {}",
                        slices.len(),
                        instruments.len()
                    ),
                });
            }
            if slices.iter().any(|slice| slice.rows != rows) {
                return Err(FactorError::ContractViolation {
                    detail: format!("vector field '{name}' date axis differs from scalar Panel"),
                });
            }
            let mut declared_dim = None;
            for (slice_index, slice) in slices.iter().enumerate() {
                let field = slice
                    .columns
                    .iter()
                    .find(|field| field.name.as_str() == name)
                    .ok_or_else(|| FactorError::ContractViolation {
                        detail: format!(
                            "vector field '{name}' is absent from its bound slice {slice_index}"
                        ),
                    })?;
                match declared_dim {
                    None => declared_dim = Some(field.dim),
                    Some(expected) if field.dim != expected => {
                        return Err(FactorError::ContractViolation {
                            detail: format!(
                                "vector field '{name}' declared dimension {} in slice {slice_index}, expected {expected} across all instrument slices",
                                field.dim
                            ),
                        });
                    }
                    Some(_) => {}
                }
                if let Some((row, reason)) = field
                    .missing
                    .iter()
                    .enumerate()
                    .find_map(|(row, reason)| reason.as_ref().map(|reason| (row, reason)))
                {
                    // DEBT-101: VecPanel has no reason-preserving carrier.
                    return Err(FactorError::ContractViolation {
                        detail: format!(
                            "vector field '{name}' has MissingReason::{reason:?} at slice {slice_index}, row {row}; vector evaluation has no reason-preserving output carrier"
                        ),
                    });
                }
            }
        }

        // The checked expression already carries its exact input closure.
        // Prove that closure against the bound carriers before entry hygiene
        // or any numerical work so a missing leaf cannot be discovered only
        // when the evaluator happens to reach that node.
        for requirement in &request.required_inputs {
            match requirement.dtype {
                ValueType::Scalar => {
                    let (_, name) = split_field(requirement.field.as_str());
                    if name == "symbol" {
                        continue;
                    }
                    scalar_panel
                        .field_values(&FieldName::new(name))
                        .map_err(|_| FactorError::Lookup {
                            kind: super::error::ReferenceKind::Contract,
                            key: format!("scalar field '{name}' not in inputs"),
                        })?;
                }
                ValueType::Vector => {
                    let name = requirement.field.as_str();
                    if !vector_fields.contains_key(name) {
                        return Err(FactorError::Lookup {
                            kind: super::error::ReferenceKind::Contract,
                            key: format!("vector field '{name}' not in inputs"),
                        });
                    }
                }
            }
        }
        // cr-064: the participation mask must align with the eval rows.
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
        let (participation_mask, participation_min_count) = if let Some((bits, min_count, fp)) =
            &request.dense_participation
        {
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
            (Some(Arc::clone(bits)), *min_count)
        } else if let Some(mask) = &request.participation {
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
            let mut inst_to_col: ahash::AHashMap<InstrumentId, usize> =
                ahash::AHashMap::with_capacity(n_instr_full);
            for (c, &inst) in instruments.iter().enumerate() {
                inst_to_col.insert(inst, c);
            }
            let mut dense = vec![0u8; n_rows_full * n_instr_full];
            if n_instr_full > 0 && n_rows_full >= 16 && n_rows_full * n_instr_full >= 50_000 {
                use rayon::prelude::*;
                dense
                        .par_chunks_mut(n_instr_full)
                        .enumerate()
                        .try_for_each(|(row, row_bits)| {
                            for inst in &mask.members[row] {
                                let Some(&col) = inst_to_col.get(inst) else {
                                    return Err(FactorError::ContractViolation {
                                        detail: format!(
                                            "participation row {row} contains off-axis instrument {inst:?}"
                                        ),
                                    });
                                };
                                row_bits[col] = 1;
                            }
                            Ok(())
                        })?;
            } else {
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
            }
            (Some(Arc::new(dense)), mask.min_count)
        } else {
            (None, 0)
        };
        let full_n_instr = instruments.len();
        Ok(EvalCtx {
            rows,
            instruments,
            scalar_panel,
            vector_fields,
            neighbor,
            participation: request.participation.as_ref(),
            participation_mask,
            participation_min_count,
            full_n_instr,
            row_offset: 0,
            column_offset: 0,
            partition_history: None,
            progress: None,
            calendar_days: request.calendar_days.clone(),
            expression: &request.expression,
            derived_labels: std::cell::RefCell::new(ahash::AHashMap::new()),
        })
    }

    // ------------------------------------------------------------------
    // Tree evaluation (flat-backed ndarray = dates × instruments)
    // ------------------------------------------------------------------

    fn eval_panel(&self, expr: &Expr, ctx: &EvalCtx) -> Result<Array2<f64>, FactorError> {
        match self.eval_expression(expr, ctx)? {
            EvalResult::Scalar(panel) => {
                Ok(Arc::try_unwrap(panel).unwrap_or_else(|panel| (*panel).clone()))
            }
            EvalResult::Vector(_) => Err(FactorError::ContractViolation {
                detail: "bare vector expression cannot be a scalar factor output".to_string(),
            }),
        }
    }

    /// Explicit-worklist, request-local DAG evaluator. The cache key is the
    /// admitted allocation identity, so a demanded Let binding is computed at
    /// its first body reference and reused; an unused binding is never entered.
    fn eval_expression(&self, expr: &Expr, ctx: &EvalCtx) -> Result<EvalResult, FactorError> {
        self.eval_expression_with_cache::<true>(expr, ctx, |_, _| {})
    }

    // The retained-cache instantiation exists only in tests as the prior
    // allocation-lifetime regression anchor. Kernel order is shared verbatim.
    fn eval_expression_with_cache<const RELEASE: bool>(
        &self,
        expr: &Expr,
        ctx: &EvalCtx,
        mut observe: impl FnMut(&Expr, &HashMap<*const Expr, EvalResult>),
    ) -> Result<EvalResult, FactorError> {
        enum Frame<'a> {
            Enter(&'a Expr),
            Exit(&'a Expr),
        }

        let mut remaining = if RELEASE {
            remaining_consumers(expr)?
        } else {
            HashMap::new()
        };
        let mut stack = vec![Frame::Enter(expr)];
        let mut cache: HashMap<*const Expr, EvalResult> = HashMap::new();
        // Let bodies and native output signs preserve the terminal support.
        // Stop before any other consumer so its dependencies remain strict.
        let mut terminal = expr;
        loop {
            terminal = match terminal {
                Expr::Let { body, .. } => body.as_ref(),
                Expr::Unary { op, expr } if op == "neg" => expr.as_ref(),
                _ => break,
            };
        }
        while let Some(frame) = stack.pop() {
            match frame {
                Frame::Enter(node) => {
                    let key = node as *const Expr;
                    if cache.contains_key(&key) {
                        continue;
                    }
                    stack.push(Frame::Exit(node));
                    for child in evaluation_children(node).rev() {
                        stack.push(Frame::Enter(child));
                    }
                }
                Frame::Exit(node) => {
                    if let Some(progress) = ctx.progress {
                        progress.set(progress.get() + 1);
                    }
                    let is_terminal = std::ptr::eq(node, terminal);
                    let mut result = self.eval_node(node, ctx, &cache, is_terminal)?;
                    let valid_from = ctx.valid_from(node);
                    if valid_from > 0
                        && let EvalResult::Scalar(panel) = &mut result
                    {
                        // Incomplete overlap is scratch, never an observation.
                        // Clear it before a parent with finite-input assumptions.
                        // Let aliases already point to the cleared body result.
                        if !matches!(node, Expr::Let { .. }) {
                            Arc::make_mut(panel)
                                .slice_axis_mut(
                                    ndarray::Axis(0),
                                    ndarray::Slice::from(0..valid_from),
                                )
                                .fill(f64::NAN);
                        }
                    }
                    if is_terminal && let EvalResult::Scalar(panel) = &mut result {
                        // A scalar producer owns a fresh output until cache
                        // insertion; no consumer can observe an infinity.
                        let panel =
                            Arc::get_mut(panel).ok_or_else(|| FactorError::ContractViolation {
                                detail:
                                    "terminal scalar result was shared before numerical hygiene"
                                        .into(),
                            })?;
                        mask_nonmembers(panel, ctx);
                        operator_output_hygiene(panel.iter().copied())?;
                    }
                    if cache.insert(node as *const Expr, result).is_some() {
                        return Err(FactorError::ContractViolation {
                            detail: "expression result-cache identity inconsistency".to_string(),
                        });
                    }
                    observe(node, &cache);
                    if RELEASE {
                        for child in evaluation_children(node) {
                            let key = child as *const Expr;
                            let count = remaining.get_mut(&key).ok_or_else(|| {
                                FactorError::ContractViolation {
                                    detail: "expression consumer identity inconsistency".into(),
                                }
                            })?;
                            *count = count.checked_sub(1).ok_or_else(|| {
                                FactorError::ContractViolation {
                                    detail: "expression consumer count underflow".into(),
                                }
                            })?;
                            if *count == 0 && cache.remove(&key).is_none() {
                                return Err(FactorError::ContractViolation {
                                    detail: "expression consumed result is absent".into(),
                                });
                            }
                        }
                    }
                }
            }
        }

        let root =
            cache
                .remove(&(expr as *const Expr))
                .ok_or_else(|| FactorError::ContractViolation {
                    detail: "expression evaluator produced no root result".to_string(),
                })?;
        // Release cached aliases before returning, allowing the root carrier
        // to be unwrapped without a duplicate result-panel allocation.
        cache.clear();
        Ok(root)
    }

    fn eval_node(
        &self,
        expr: &Expr,
        ctx: &EvalCtx,
        cache: &HashMap<*const Expr, EvalResult>,
        is_terminal: bool,
    ) -> Result<EvalResult, FactorError> {
        let n_rows = ctx.rows.len();
        let n_instr = ctx.instruments.len();
        let valid_from = ctx.valid_from(expr);
        let scalar = |child: &Expr| cached_scalar(cache, child);
        let vector = |child: &Expr| cached_vector(cache, child);
        let fill_const = |val: f64| -> Result<EvalResult, FactorError> {
            let total = n_rows * n_instr;
            let mut data = vec![0.0_f64; total];
            if val != 0.0 || val.is_sign_negative() {
                if total >= 131_072 {
                    use rayon::prelude::*;
                    data.par_chunks_mut(65_536).for_each(|c| c.fill(val));
                } else {
                    data.fill(val);
                }
            }
            let panel = Array2::from_shape_vec((n_rows, n_instr), data).map_err(|error| {
                FactorError::ContractViolation {
                    detail: format!("literal panel shape mismatch: {error}"),
                }
            })?;
            Ok(EvalResult::Scalar(Arc::new(panel)))
        };
        match expr {
            Expr::Literal(Literal::Boolean(value)) => fill_const(if *value { 1.0 } else { 0.0 }),
            Expr::Literal(Literal::Integer(value)) => fill_const(*value as f64),
            Expr::Literal(Literal::Float(value)) => fill_const(*value),
            Expr::Literal(Literal::Null) => fill_const(f64::NAN),
            Expr::Column(field) => {
                let (_, name) = super::ast::split_field(field);
                if name == "symbol"
                    && ctx
                        .scalar_panel
                        .field_values(&FieldName::new(name))
                        .is_err()
                {
                    let mut row_vals = Vec::with_capacity(n_instr);
                    for &inst in &ctx.instruments {
                        let v = ctx
                            .scalar_panel
                            .lookup_instrument_symbol(inst)
                            .map(|s| {
                                let h = stable_category_hash_i64(&s);
                                ctx.record_derived_label(h, s);
                                h as f64
                            })
                            .unwrap_or(f64::NAN);
                        row_vals.push(v);
                    }
                    let total = n_rows * n_instr;
                    let mut data = vec![0.0_f64; total];
                    if n_instr > 0 {
                        if total >= 131_072 {
                            use rayon::prelude::*;
                            data.par_chunks_mut(n_instr)
                                .for_each(|row| row.copy_from_slice(&row_vals));
                        } else {
                            for row in data.chunks_mut(n_instr) {
                                row.copy_from_slice(&row_vals);
                            }
                        }
                    }
                    let panel =
                        Array2::from_shape_vec((n_rows, n_instr), data).map_err(|error| {
                            FactorError::ContractViolation {
                                detail: format!("symbol pseudo-field shape mismatch: {error}"),
                            }
                        })?;
                    return Ok(EvalResult::Scalar(Arc::new(panel)));
                }
                let values = ctx
                    .scalar_panel
                    .field_values(&FieldName::new(name))
                    .map_err(|_| FactorError::Lookup {
                        kind: super::error::ReferenceKind::Contract,
                        key: format!("scalar field '{name}' not in inputs"),
                    })?;
                let width = ctx.scalar_panel.instruments().len();
                let selected = if ctx.column_offset == 0 && n_instr == width {
                    let src = &values[ctx.row_offset * width..(ctx.row_offset + n_rows) * width];
                    if src.len() >= 131_072 {
                        use rayon::prelude::*;
                        let mut dst = vec![0.0_f64; src.len()];
                        dst.par_chunks_mut(65_536)
                            .zip(src.par_chunks(65_536))
                            .for_each(|(d, s)| d.copy_from_slice(s));
                        dst
                    } else {
                        src.to_vec()
                    }
                } else {
                    (ctx.row_offset..ctx.row_offset + n_rows)
                        .flat_map(|row| {
                            let start = row * width + ctx.column_offset;
                            values[start..start + n_instr].iter().copied()
                        })
                        .collect()
                };
                let panel =
                    Array2::from_shape_vec((n_rows, n_instr), selected).map_err(|error| {
                        FactorError::ContractViolation {
                            detail: format!("scalar field '{name}' shape mismatch: {error}"),
                        }
                    })?;
                Ok(EvalResult::Scalar(Arc::new(panel)))
            }
            Expr::VectorInput(name) => {
                let slices = ctx
                    .vector_fields
                    .get(name)
                    .ok_or_else(|| FactorError::Lookup {
                        kind: super::error::ReferenceKind::Contract,
                        key: format!("vector field '{name}' not in inputs"),
                    })?;
                let mut out = vec![vec![Vec::new(); n_instr]; n_rows];
                for (instrument, slice) in slices.iter().enumerate() {
                    for field in &slice.columns {
                        if field.name.0 == *name {
                            for (row, values) in field.values.iter().enumerate() {
                                out[row][instrument] = if field.missing[row].is_some() {
                                    vec![f64::NAN; field.dim]
                                } else {
                                    values.clone()
                                };
                            }
                        }
                    }
                }
                Ok(EvalResult::Vector(Arc::new(out)))
            }
            Expr::VectorReduce { expr, op } => {
                let values = vector(expr)?;
                let mut panel = Array2::from_elem((n_rows, n_instr), f64::NAN);
                for row in 0..n_rows {
                    for instrument in 0..n_instr {
                        panel[[row, instrument]] =
                            kernels::vec_reduce(&values[row][instrument], *op);
                    }
                }
                Self::hygiene(&panel, is_terminal, valid_from)?;
                Ok(EvalResult::Scalar(Arc::new(panel)))
            }
            Expr::VectorIndex { expr, index } => {
                let values = vector(expr)?;
                let mut panel = Array2::from_elem((n_rows, n_instr), f64::NAN);
                for row in 0..n_rows {
                    for instrument in 0..n_instr {
                        panel[[row, instrument]] =
                            kernels::vec_index(&values[row][instrument], *index)
                                .map_err(|detail| FactorError::ContractViolation { detail })?;
                    }
                }
                Self::hygiene(&panel, is_terminal, valid_from)?;
                Ok(EvalResult::Scalar(Arc::new(panel)))
            }
            Expr::Binary { left, op, right } => {
                match (cached_result(cache, left)?, cached_result(cache, right)?) {
                    (EvalResult::Scalar(left), EvalResult::Scalar(right)) => {
                        let out = kernels::elementwise_binary(left.view(), right.view(), op)
                            .map_err(|detail| operator_kernel_error(&self.registry, op, detail))?;
                        Self::hygiene(&out, is_terminal, valid_from)?;
                        Ok(EvalResult::Scalar(Arc::new(out)))
                    }
                    (EvalResult::Vector(left), EvalResult::Vector(right)) => {
                        let out = vector_binary(&left, &right, op, &self.registry)?;
                        Self::hygiene_vec(&out)?;
                        Ok(EvalResult::Vector(Arc::new(out)))
                    }
                    _ => Err(FactorError::ContractViolation {
                        detail: "binary expression mixes scalar and vector channels".to_string(),
                    }),
                }
            }
            Expr::Unary { op, expr } => match cached_result(cache, expr)? {
                EvalResult::Scalar(value) => {
                    let out = kernels::elementwise_unary(value.view(), op)
                        .map_err(|detail| operator_kernel_error(&self.registry, op, detail))?;
                    Self::hygiene(&out, is_terminal, valid_from)?;
                    Ok(EvalResult::Scalar(Arc::new(out)))
                }
                EvalResult::Vector(value) => {
                    let out = vector_unary(&value, op, &self.registry)?;
                    Self::hygiene_vec(&out)?;
                    Ok(EvalResult::Vector(Arc::new(out)))
                }
            },
            Expr::Call { name, args } => {
                let panels = args
                    .iter()
                    .map(|arg| scalar(arg))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(EvalResult::Scalar(Arc::new(Self::eval_call(
                    name,
                    args,
                    &panels,
                    ctx,
                    is_terminal,
                    valid_from,
                )?)))
            }
            Expr::Let { body, .. } => cached_result(cache, body),
            Expr::Align { .. } => Err(FactorError::ContractViolation {
                detail: "Align evaluation requires S1 CalendarSemantics (lane1); seam pending"
                    .to_string(),
            }),
            Expr::GroupBy { .. } => Err(FactorError::ContractViolation {
                detail: "GroupBy evaluation requires data grouping adapter; seam pending"
                    .to_string(),
            }),
            Expr::Conditional {
                condition,
                then_expr,
                else_expr,
            } => {
                let condition = scalar(condition)?;
                match (
                    cached_result(cache, then_expr)?,
                    cached_result(cache, else_expr)?,
                ) {
                    (EvalResult::Scalar(then_value), EvalResult::Scalar(else_value)) => {
                        let out = if let (Some(sc), Some(st), Some(se)) = (
                            condition.as_slice(),
                            then_value.as_slice(),
                            else_value.as_slice(),
                        ) {
                            let len = sc.len();
                            let mut buf = vec![0.0_f64; len];
                            for idx in 0..len {
                                buf[idx] = if sc[idx] != 0.0 { st[idx] } else { se[idx] };
                            }
                            Array2::from_shape_vec((n_rows, n_instr), buf).map_err(|err| {
                                FactorError::ContractViolation {
                                    detail: format!("conditional output shape error: {err}"),
                                }
                            })?
                        } else {
                            let mut out = Array2::from_elem((n_rows, n_instr), f64::NAN);
                            for row in 0..n_rows {
                                for instrument in 0..n_instr {
                                    out[[row, instrument]] = if condition[[row, instrument]] != 0.0
                                    {
                                        then_value[[row, instrument]]
                                    } else {
                                        else_value[[row, instrument]]
                                    };
                                }
                            }
                            out
                        };
                        Ok(EvalResult::Scalar(Arc::new(out)))
                    }
                    (EvalResult::Vector(then_value), EvalResult::Vector(else_value)) => {
                        let out = vector_conditional(condition.view(), &then_value, &else_value)?;
                        Self::hygiene_vec(&out)?;
                        Ok(EvalResult::Vector(Arc::new(out)))
                    }
                    _ => Err(FactorError::ContractViolation {
                        detail: "conditional branches mix scalar and vector channels".to_string(),
                    }),
                }
            }
        }
    }

    fn eval_call(
        name: &str,
        args: &[Arc<Expr>],
        arg_panels: &[Arc<Array2<f64>>],
        ctx: &EvalCtx,
        is_terminal: bool,
        valid_from: usize,
    ) -> Result<Array2<f64>, FactorError> {
        let n_rows = ctx.rows.len();
        let n_instr = ctx.instruments.len();
        if name == "cs_zscore" && args.len() == 2 {
            return Err(FactorError::ContractViolation {
                detail: "cs_zscore optional parameter n has no frozen numeric semantics; omit it"
                    .to_string(),
            });
        }
        if name == "cs_cap_neu" && args.len() == 3 {
            return Err(FactorError::ContractViolation {
                detail: "cs_cap_neu optional parameter n has no frozen numeric semantics; omit it"
                    .to_string(),
            });
        }
        // Fast-path dispatch BEFORE allocating a fallback `(n_rows, n_instr)` matrix
        // so elementwise and row-major rolling kernels avoid a wasted 127MB mmap/page-fault.
        let fast_result: Option<Array2<f64>> = match name {
            "neg" | "abs" | "sign" | "log" | "log10" | "exp" | "sqrt" | "not" | "normal_cdf"
            | "norm_cdf" | "norm_pdf" | "isnan" | "isfinite" => Some(
                kernels::elementwise_unary(arg_panels[0].view(), name)
                    .map_err(|msg| FactorError::UnknownOperator { name: msg })?,
            ),
            "add" | "sub" | "mul" | "div" | "pow" | "min" | "max" | "gt" | "ge" | "lt" | "le"
            | "eq" | "ne" | "and" | "or" => Some(
                kernels::elementwise_binary(arg_panels[0].view(), arg_panels[1].view(), name)
                    .map_err(|msg| FactorError::UnknownOperator { name: msg })?,
            ),
            "power" => Some(
                kernels::elementwise_binary(arg_panels[0].view(), arg_panels[1].view(), "pow")
                    .map_err(|msg| FactorError::UnknownOperator { name: msg })?,
            ),
            "fma" => Some(
                kernels::elementwise_fma(
                    arg_panels[0].view(),
                    arg_panels[1].view(),
                    arg_panels[2].view(),
                )
                .map_err(|detail| FactorError::ContractViolation { detail })?,
            ),
            "bs_implied_vol" => {
                if !(5..=7).contains(&arg_panels.len()) {
                    return Err(FactorError::ContractViolation {
                        detail: format!(
                            "bs_implied_vol expects 5 to 7 arguments, got {}",
                            arg_panels.len()
                        ),
                    });
                }
                Some(
                    pricing::elementwise_bs_implied_vol(
                        arg_panels[0].view(),
                        arg_panels[1].view(),
                        arg_panels[2].view(),
                        arg_panels[3].view(),
                        arg_panels[4].view(),
                        arg_panels.get(5).map(|p| p.view()),
                        arg_panels.get(6).map(|p| p.view()),
                    )
                    .map_err(|detail| FactorError::ContractViolation { detail })?,
                )
            }
            "bond_ytm" => {
                if !(3..=6).contains(&arg_panels.len()) {
                    return Err(FactorError::ContractViolation {
                        detail: format!(
                            "bond_ytm expects 3 to 6 arguments, got {}",
                            arg_panels.len()
                        ),
                    });
                }
                Some(
                    pricing::elementwise_bond_ytm_with_inclusive(
                        arg_view(arg_panels, 0, name)?,
                        arg_view(arg_panels, 1, name)?,
                        arg_view(arg_panels, 2, name)?,
                        arg_panels.get(3).map(|p| p.view()),
                        arg_panels.get(4).map(|p| p.view()),
                        arg_panels.get(5).map(|p| p.view()),
                    )
                    .map_err(|detail| FactorError::ContractViolation { detail })?,
                )
            }
            "cashflow_irr" => {
                if arg_panels.len() < 3 || arg_panels.len().is_multiple_of(2) {
                    return Err(FactorError::ContractViolation {
                        detail: format!(
                            "cashflow_irr expects odd arity >= 3, got {}",
                            arg_panels.len()
                        ),
                    });
                }
                let (price_panel, rest_panels) =
                    arg_panels
                        .split_first()
                        .ok_or_else(|| FactorError::ContractViolation {
                            detail: "cashflow_irr missing price argument".to_string(),
                        })?;
                let pair_views: Vec<_> = rest_panels.iter().map(|p| p.view()).collect();
                Some(
                    pricing::elementwise_cashflow_irr(price_panel.view(), &pair_views)
                        .map_err(|detail| FactorError::ContractViolation { detail })?,
                )
            }
            "tf_binomial_cb" => {
                let views: Vec<_> = arg_panels.iter().map(|p| p.view()).collect();
                Some(
                    pricing::elementwise_tf_binomial_cb(&views)
                        .map_err(|detail| FactorError::ContractViolation { detail })?,
                )
            }
            "bs_call" | "bs_put" | "bs_delta" | "bs_gamma" | "bs_vega" | "bs_theta" => {
                if !(5..=6).contains(&arg_panels.len()) {
                    return Err(FactorError::ContractViolation {
                        detail: format!(
                            "{name} expects 5 to 6 arguments, got {}",
                            arg_panels.len()
                        ),
                    });
                }
                Some(
                    pricing::elementwise_bs_metric(
                        name,
                        arg_view(arg_panels, 0, name)?,
                        arg_view(arg_panels, 1, name)?,
                        arg_view(arg_panels, 2, name)?,
                        arg_view(arg_panels, 3, name)?,
                        arg_view(arg_panels, 4, name)?,
                        arg_panels.get(5).map(|p| p.view()),
                    )
                    .map_err(|detail| FactorError::ContractViolation { detail })?,
                )
            }
            "black76_iv" => {
                if !(6..=8).contains(&arg_panels.len()) {
                    return Err(FactorError::ContractViolation {
                        detail: format!(
                            "black76_iv expects 6 to 8 arguments, got {}",
                            arg_panels.len()
                        ),
                    });
                }
                Some(
                    pricing::elementwise_black76_iv(
                        arg_view(arg_panels, 0, name)?,
                        arg_view(arg_panels, 1, name)?,
                        arg_view(arg_panels, 2, name)?,
                        arg_view(arg_panels, 3, name)?,
                        arg_view(arg_panels, 4, name)?,
                        arg_view(arg_panels, 5, name)?,
                        arg_panels.get(6).map(|p| p.view()),
                        arg_panels.get(7).map(|p| p.view()),
                    )
                    .map_err(|detail| FactorError::ContractViolation { detail })?,
                )
            }
            "bachelier_iv" => {
                if arg_panels.len() != 6 {
                    return Err(FactorError::ContractViolation {
                        detail: format!(
                            "bachelier_iv expects 6 arguments, got {}",
                            arg_panels.len()
                        ),
                    });
                }
                Some(
                    pricing::elementwise_bachelier_iv(
                        arg_view(arg_panels, 0, name)?,
                        arg_view(arg_panels, 1, name)?,
                        arg_view(arg_panels, 2, name)?,
                        arg_view(arg_panels, 3, name)?,
                        arg_view(arg_panels, 4, name)?,
                        arg_view(arg_panels, 5, name)?,
                    )
                    .map_err(|detail| FactorError::ContractViolation { detail })?,
                )
            }
            "merton_dd" => {
                if !(4..=5).contains(&arg_panels.len()) {
                    return Err(FactorError::ContractViolation {
                        detail: format!(
                            "merton_dd expects 4 to 5 arguments, got {}",
                            arg_panels.len()
                        ),
                    });
                }
                Some(
                    pricing::elementwise_merton_dd(
                        arg_view(arg_panels, 0, name)?,
                        arg_view(arg_panels, 1, name)?,
                        arg_view(arg_panels, 2, name)?,
                        arg_view(arg_panels, 3, name)?,
                        arg_panels.get(4).map(|p| p.view()),
                    )
                    .map_err(|detail| FactorError::ContractViolation { detail })?,
                )
            }
            "t_cdf" => Some(
                pricing::elementwise_t_cdf(
                    arg_view(arg_panels, 0, name)?,
                    arg_view(arg_panels, 1, name)?,
                )
                .map_err(|detail| FactorError::ContractViolation { detail })?,
            ),
            "norm_inv" => Some(
                pricing::elementwise_norm_inv(arg_view(arg_panels, 0, name)?)
                    .map_err(|detail| FactorError::ContractViolation { detail })?,
            ),
            "returns" if args.len() == 1 => {
                Some(kernels::panel_returns(arg_view(arg_panels, 0, name)?))
            }
            "clip" => Some(
                kernels::elementwise_clip(
                    arg_view(arg_panels, 0, name)?,
                    arg_view(arg_panels, 1, name)?,
                    arg_view(arg_panels, 2, name)?,
                )
                .map_err(|detail| FactorError::ContractViolation { detail })?,
            ),
            "signed_power" => Some(
                kernels::elementwise_signed_power(
                    arg_view(arg_panels, 0, name)?,
                    arg_view(arg_panels, 1, name)?,
                )
                .map_err(|detail| FactorError::ContractViolation { detail })?,
            ),
            "ne_safe" | "eq3" | "ne3" | "gt3" | "ge3" | "lt3" | "le3" => Some(
                kernels::elementwise_cmp_safe(
                    arg_view(arg_panels, 0, name)?,
                    arg_view(arg_panels, 1, name)?,
                    name,
                )
                .map_err(|msg| FactorError::UnknownOperator { name: msg })?,
            ),
            "cal_trading_days_between" => {
                let mut cal: Vec<i32> = if let Some(days) = &ctx.calendar_days {
                    days.to_vec()
                } else {
                    ctx.scalar_panel
                        .dates()
                        .iter()
                        .map(|d| d.days() as i32)
                        .collect()
                };
                cal.sort_unstable();
                cal.dedup();
                let start_p = arg_view(arg_panels, 0, name)?;
                let end_p = arg_view(arg_panels, 1, name)?;
                let mut out = Array2::from_elem((n_rows, n_instr), f64::NAN);
                ndarray::Zip::from(&mut out)
                    .and(&start_p)
                    .and(&end_p)
                    .for_each(|dst, &sf, &ef| {
                        let (Some(s), Some(e)) = (decode_cal_date_f64(sf), decode_cal_date_f64(ef))
                        else {
                            return;
                        };
                        *dst = if s == e {
                            0.0
                        } else if e > s {
                            let idx_e = cal.partition_point(|&d| d <= e);
                            let idx_s = cal.partition_point(|&d| d <= s);
                            (idx_e - idx_s) as f64
                        } else {
                            let idx_s = cal.partition_point(|&d| d <= s);
                            let idx_e = cal.partition_point(|&d| d <= e);
                            -((idx_s - idx_e) as f64)
                        };
                    });
                Some(out)
            }
            "cs_mean_abs_tscorr" | "cs_topk_corr_mean" | "cs_topk_corr_csad" => {
                let w = positive_window(args, 1, name)?;
                let (kind, min_samples) = match name {
                    "cs_mean_abs_tscorr" => {
                        let mp = if args.len() > 2 {
                            positive_window(args, 2, name)?
                        } else {
                            2
                        };
                        (peer_graph::CorrGraphKind::MeanAbsCorr, mp)
                    }
                    "cs_topk_corr_mean" => {
                        let k = positive_window(args, 2, name)?;
                        let mp = if args.len() > 3 {
                            positive_window(args, 3, name)?
                        } else {
                            2
                        };
                        (peer_graph::CorrGraphKind::TopKMean { k }, mp)
                    }
                    _ => {
                        let k = positive_window(args, 2, name)?;
                        let mp = if args.len() > 3 {
                            positive_window(args, 3, name)?
                        } else {
                            2
                        };
                        (peer_graph::CorrGraphKind::TopKCsad { k }, mp)
                    }
                };
                let ret_view = arg_view(arg_panels, 0, name)?;
                let active_mask = if ctx.has_participation() {
                    let min_count = ctx.min_participation_count();
                    let mut mask = vec![0u8; n_rows * n_instr];
                    for (r, mask_row) in mask.chunks_exact_mut(n_instr).enumerate() {
                        let mut valid = 0usize;
                        for (c, m_slot) in mask_row.iter_mut().enumerate() {
                            if ctx.is_member(r, c) {
                                *m_slot = 1;
                                if ret_view.get((r, c)).copied().is_some_and(f64::is_finite) {
                                    valid += 1;
                                }
                            }
                        }
                        if min_count > 0 && r >= valid_from && valid < min_count {
                            return Err(FactorError::ContractViolation {
                                detail: format!(
                                    "participation floor: row {} has {valid} valid members, min {}",
                                    ctx.row_offset + r,
                                    min_count
                                ),
                            });
                        }
                    }
                    Some(mask)
                } else {
                    None
                };
                Some(peer_graph::panel_corr_graph(
                    ret_view,
                    w,
                    min_samples,
                    kind,
                    active_mask.as_deref(),
                ))
            }
            "ts_mean" | "ts_sum" | "ts_std" | "ts_max" | "ts_min" | "ts_argmax" | "ts_argmin"
            | "ts_delay" | "ts_delta" | "ts_count" | "ts_decay_linear" | "ts_wma" => {
                let (x, w) = (
                    arg_view(arg_panels, 0, name)?,
                    positive_window(args, 1, name)?,
                );
                let min_samples = if args.len() > 2 {
                    Some(positive_window(args, 2, name)?)
                } else {
                    None
                };
                let mut out = match name {
                    "ts_mean" => kernels::panel_ts_total(x, w, true),
                    "ts_sum" => kernels::panel_ts_total(x, w, false),
                    "ts_std" => kernels::panel_ts_std(x, w),
                    "ts_max" => kernels::panel_ts_min_max(x, w, true),
                    "ts_min" => kernels::panel_ts_min_max(x, w, false),
                    "ts_argmax" => kernels::panel_ts_argmax_argmin(x, w, true),
                    "ts_argmin" => kernels::panel_ts_argmax_argmin(x, w, false),
                    "ts_delay" => kernels::panel_ts_delay(x, w),
                    "ts_delta" => kernels::panel_ts_delta(x, w),
                    "ts_count" => kernels::panel_ts_count(x, w),
                    _ => kernels::panel_ts_decay_linear(x, w),
                };
                if let Some(mp) = min_samples {
                    kernels::apply_min_samples_unary(&mut out, x, w, mp);
                }
                Some(out)
            }
            "ts_median" => {
                let (x, w) = (
                    arg_view(arg_panels, 0, name)?,
                    positive_window(args, 1, name)?,
                );
                let min_samples = if args.len() > 2 {
                    Some(positive_window(args, 2, name)?)
                } else {
                    None
                };
                let mut out = kernels::panel_ts_quantile(x, w, 0.5);
                if let Some(mp) = min_samples {
                    kernels::apply_min_samples_unary(&mut out, x, w, mp);
                }
                Some(out)
            }
            "ts_quantile" => {
                let (x, w, q) = (
                    arg_view(arg_panels, 0, name)?,
                    positive_window(args, 1, name)?,
                    quantile_parameter(args, 2, name)?,
                );
                let min_samples = if args.len() > 3 {
                    Some(positive_window(args, 3, name)?)
                } else {
                    None
                };
                let mut out = kernels::panel_ts_quantile(x, w, q);
                if let Some(mp) = min_samples {
                    kernels::apply_min_samples_unary(&mut out, x, w, mp);
                }
                Some(out)
            }
            "ts_skew" | "ts_kurt" => {
                let x = arg_view(arg_panels, 0, name)?;
                let window = positive_window(args, 1, name)?;
                let min_samples = if args.len() > 2 {
                    positive_window(args, 2, name)?
                } else if name == "ts_skew" {
                    3
                } else {
                    4
                };
                Some(kernels::panel_ts_skew_kurt(
                    x,
                    window,
                    min_samples,
                    name == "ts_kurt",
                ))
            }
            "ts_correlation" | "ts_cov" => {
                let (x, y, w) = (
                    arg_view(arg_panels, 0, name)?,
                    arg_view(arg_panels, 1, name)?,
                    positive_window(args, 2, name)?,
                );
                let min_samples = if args.len() > 3 {
                    Some(positive_window(args, 3, name)?)
                } else {
                    None
                };
                let mut out = kernels::panel_ts_bivariate(x, y, w, name == "ts_correlation");
                if let Some(mp) = min_samples {
                    kernels::apply_min_samples_bivariate(&mut out, x, y, w, mp);
                }
                Some(out)
            }
            "ts_slope" | "ts_rsquare" | "ts_resi" if args.len() == 2 => {
                let (x, w) = (
                    arg_view(arg_panels, 0, name)?,
                    positive_window(args, 1, name)?,
                );
                let kind = match name {
                    "ts_slope" => kernels::TsRegKind::Slope,
                    "ts_rsquare" => kernels::TsRegKind::Rsquare,
                    _ => kernels::TsRegKind::Resi,
                };
                Some(kernels::panel_ts_regression(x, w, kind))
            }
            "startswith" | "endswith" | "contains_str"
                if n_rows > 0
                    && matches!(
                        args.first().map(|a| a.as_ref()),
                        Some(Expr::Column(field)) if split_field(field).1 == "symbol"
                    ) =>
            {
                let pat_val = arg_panels[1].view()[[0, 0]];
                let pat_hash = pat_val.round() as i64;
                if let Some(pat) = ctx.lookup_label(pat_hash) {
                    let x = arg_panels[0].view();
                    let mut row0 = vec![0.0_f64; n_instr];
                    for i in 0..n_instr {
                        let v = x[[0, i]];
                        if v.is_finite() {
                            let h = v.round() as i64;
                            if let Some(label) = ctx.lookup_label(h) {
                                let ok = match name {
                                    "startswith" => label.starts_with(pat.as_ref()),
                                    "endswith" => label.ends_with(pat.as_ref()),
                                    _ => label.contains(pat.as_ref()),
                                };
                                if ok {
                                    row0[i] = 1.0;
                                }
                            }
                        }
                    }
                    let total = n_rows * n_instr;
                    let mut data = vec![0.0_f64; total];
                    if n_instr > 0 {
                        if total >= 131_072 {
                            use rayon::prelude::*;
                            data.par_chunks_mut(n_instr)
                                .for_each(|row| row.copy_from_slice(&row0));
                        } else {
                            for row in data.chunks_mut(n_instr) {
                                row.copy_from_slice(&row0);
                            }
                        }
                    }
                    Array2::from_shape_vec((n_rows, n_instr), data).ok()
                } else {
                    None
                }
            }
            _ => None,
        };
        if let Some(panel) = fast_result {
            Self::hygiene(&panel, is_terminal, valid_from)?;
            return Ok(panel);
        }
        let mut panel = Array2::from_elem((n_rows, n_instr), f64::NAN);
        // cr-064 (I-31): shared participation pre-mask — non-members
        // leave every cross-sectional statistic (NaN before the kernel,
        // NotInUniverse at output); the floor is per-row over valid
        // members, fail-closed. Shared by every cs_* branch.
        let mask_args = |panels: &[ndarray::ArrayView2<'_, f64>],
                         ctx: &EvalCtx<'_>|
         -> Result<Vec<ndarray::Array2<f64>>, FactorError> {
            let mut owned: Vec<ndarray::Array2<f64>> =
                panels.iter().map(|p| p.to_owned()).collect();
            if ctx.has_participation() {
                let min_count = ctx.min_participation_count();
                for r in 0..ctx.rows.len() {
                    for i in 0..ctx.instruments.len() {
                        if !ctx.is_member(r, i) {
                            for mat in &mut owned {
                                mat[[r, i]] = f64::NAN;
                            }
                        }
                    }
                }
                if min_count > 0 {
                    for r in 0..ctx.rows.len() {
                        let valid = (0..ctx.instruments.len())
                            .filter(|&i| ctx.is_member(r, i) && owned[0][[r, i]].is_finite())
                            .count();
                        if r >= valid_from && valid < min_count {
                            return Err(FactorError::ContractViolation {
                                detail: format!(
                                    "participation floor: row {} has {valid} valid members, min {}",
                                    ctx.row_offset + r,
                                    min_count
                                ),
                            });
                        }
                    }
                }
            }
            Ok(owned)
        };

        match name {
            // --- ts family ---
            "ts_mad" => {
                let (x, w) = (arg_panels[0].view(), positive_window(args, 1, name)?);
                let min_samples = if args.len() > 2 {
                    Some(positive_window(args, 2, name)?)
                } else {
                    None
                };
                for i in 0..n_instr {
                    let col = x.column(i).to_vec();
                    let out = if let Some(mp) = min_samples {
                        kernels::ts_mad_min_samples(&col, w, mp)
                    } else {
                        kernels::ts_mad(&col, w)
                    };
                    for r in 0..n_rows {
                        panel[[r, i]] = out[r];
                    }
                }
            }
            "ts_rank" | "ts_product" => {
                let (x, w) = (arg_panels[0].view(), positive_window(args, 1, name)?);
                let min_samples = if args.len() > 2 {
                    Some(positive_window(args, 2, name)?)
                } else {
                    None
                };
                for i in 0..n_instr {
                    let col = x.column(i).to_vec();
                    let out = if name == "ts_rank" {
                        kernels::ts_rank(&col, w)
                    } else {
                        kernels::ts_product(&col, w)
                    };
                    for r in 0..n_rows {
                        panel[[r, i]] = out[r];
                    }
                }
                if let Some(mp) = min_samples {
                    kernels::apply_min_samples_unary(&mut panel, x, w, mp);
                }
            }
            "ts_regbeta" => {
                let window = positive_window(args, 2, name)?;
                let min_samples = if args.len() > 3 {
                    positive_window(args, 3, name)?
                } else {
                    2
                };
                for instrument in 0..n_instr {
                    let response = arg_panels[0].column(instrument).to_vec();
                    let predictor = arg_panels[1].column(instrument).to_vec();
                    let output = kernels::ts_regbeta(&response, &predictor, window, min_samples);
                    for row in 0..n_rows {
                        panel[[row, instrument]] = output[row];
                    }
                }
            }
            "ema" => {
                let x = arg_panels[0].view();
                let span = positive_window(args, 1, name)?;
                let min_samples = if args.len() > 2 {
                    positive_window(args, 2, name)?
                } else {
                    1
                };
                for i in 0..n_instr {
                    let col = x.column(i).to_vec();
                    let out = kernels::ema(&col, span, min_samples);
                    for r in 0..n_rows {
                        panel[[r, i]] = out[r];
                    }
                }
            }
            "ffill" => {
                let x = arg_panels[0].view();
                let limit = if args.len() > 1 {
                    Some(positive_window(args, 1, name)?)
                } else {
                    None
                };
                for i in 0..n_instr {
                    let col = x.column(i).to_vec();
                    let out = kernels::ffill(&col, limit);
                    for r in 0..n_rows {
                        panel[[r, i]] = out[r];
                    }
                }
            }
            "ts_ols_slope" | "ts_ols_intercept" => {
                let window = positive_window(args, 2, name)?;
                for instrument in 0..n_instr {
                    let response = arg_panels[0].column(instrument).to_vec();
                    let predictor = arg_panels[1].column(instrument).to_vec();
                    let output = if name == "ts_ols_slope" {
                        kernels::ts_ols_slope(&response, &predictor, window)?
                    } else {
                        kernels::ts_ols_intercept(&response, &predictor, window)?
                    };
                    for row in 0..n_rows {
                        panel[[row, instrument]] = output[row];
                    }
                }
            }
            "ts_regresi" | "ts_regresi2" | "ts_regresi3" | "ts_regbeta2" | "ts_regbeta3" => {
                // CR-202 L1: the window is not always argument 2; the schema
                // order is y, x1..xk, w. Single-X `ts_regbeta` is a
                // definition-layer desugar to `ts_ols_slope` and has no row.
                let window = positive_window(args, ts_window_argument_index(name), name)?;
                if name == "ts_regresi" && args.len() > 3 {
                    let min_samples = positive_window(args, 3, name)?.max(2);
                    for instrument in 0..n_instr {
                        let response = arg_panels[0].column(instrument).to_vec();
                        let predictor = arg_panels[1].column(instrument).to_vec();
                        let output = kernels::ts_regresi_min_samples(
                            &response,
                            &predictor,
                            window,
                            min_samples,
                        );
                        for row in 0..n_rows {
                            panel[[row, instrument]] = output[row];
                        }
                    }
                } else {
                    let regressors = match name {
                        "ts_regresi" => 1,
                        "ts_regresi2" | "ts_regbeta2" => 2,
                        _ => 3,
                    };
                    for instrument in 0..n_instr {
                        let response = arg_panels[0].column(instrument).to_vec();
                        let predictors = (1..=regressors)
                            .map(|index| arg_panels[index].column(instrument).to_vec())
                            .collect::<Vec<_>>();
                        let predictor_views =
                            predictors.iter().map(Vec::as_slice).collect::<Vec<_>>();
                        let output = match name {
                            "ts_regresi" | "ts_regresi2" | "ts_regresi3" => {
                                regression_exact::ts_regresi(&response, &predictor_views, window)?
                            }
                            _ => regression_exact::ts_regbeta_last(
                                &response,
                                &predictor_views,
                                window,
                            )?,
                        };
                        for row in 0..n_rows {
                            panel[[row, instrument]] = output[row];
                        }
                    }
                }
            }
            "group_zscore" | "group_pct" | "group_median" => {
                // CR-202 L2: grouped cross-sectional statistics. The key is an
                // ordinary Value operand, so participation masks it like any
                // other operand.
                let masked = mask_args(&[arg_panels[0].view(), arg_panels[1].view()], ctx)?;
                let x = masked[0].view();
                let key = masked[1].view();
                if ctx.has_participation() && ctx.min_participation_count() > 0 {
                    let min_count = ctx.min_participation_count();
                    for r in 0..n_rows {
                        let valid = (0..n_instr)
                            .filter(|&i| {
                                ctx.is_member(r, i)
                                    && x[[r, i]].is_finite()
                                    && key[[r, i]].is_finite()
                            })
                            .count();
                        if r >= valid_from && valid < min_count {
                            return Err(FactorError::ContractViolation {
                                detail: format!(
                                    "participation floor: row {} has {valid} valid members, min {}",
                                    ctx.row_offset + r,
                                    min_count
                                ),
                            });
                        }
                    }
                }
                for r in 0..n_rows {
                    let x_row = x.row(r).to_vec();
                    let key_row = key.row(r).to_vec();
                    let output = match name {
                        "group_zscore" => group_stats::group_zscore(&x_row, &key_row)?,
                        "group_pct" => group_stats::group_pct(&x_row, &key_row)?,
                        _ => group_stats::group_median(&x_row, &key_row)?,
                    };
                    for instrument in 0..n_instr {
                        panel[[r, instrument]] = output[instrument];
                    }
                }
                mask_nonmembers(&mut panel, ctx);
            }
            "cs_regresi" | "cs_regresi_min" | "cs_neutralize" => {
                let (min_obs, cov_start) = if name == "cs_regresi_min" {
                    (Some(positive_window(args, 1, name)?), 2usize)
                } else {
                    (None, 1usize)
                };
                let mut views = vec![arg_panels[0].view()];
                for p in &arg_panels[cov_start..] {
                    views.push(p.view());
                }
                let masked = mask_args(&views, ctx)?;
                let response = masked[0].view();
                let predictors: Vec<_> = masked[1..].iter().map(|m| m.view()).collect();
                if ctx.has_participation() && ctx.min_participation_count() > 0 {
                    let min_count = ctx.min_participation_count();
                    for r in 0..n_rows {
                        let valid = (0..n_instr)
                            .filter(|&i| {
                                ctx.is_member(r, i)
                                    && response[[r, i]].is_finite()
                                    && predictors.iter().all(|p| p[[r, i]].is_finite())
                            })
                            .count();
                        if r >= valid_from && valid < min_count {
                            return Err(FactorError::ContractViolation {
                                detail: format!(
                                    "participation floor: row {} has {valid} valid members, min {}",
                                    ctx.row_offset + r,
                                    min_count
                                ),
                            });
                        }
                    }
                }
                for r in 0..n_rows {
                    let response_row = response.row(r).to_vec();
                    let predictor_rows: Vec<Vec<f64>> =
                        predictors.iter().map(|p| p.row(r).to_vec()).collect();
                    let predictor_views: Vec<&[f64]> =
                        predictor_rows.iter().map(Vec::as_slice).collect();
                    let output = if name == "cs_neutralize" {
                        cs::cs_neutralize_f64(&response_row, &predictor_views)
                    } else {
                        cs::cs_regresi_f64(&response_row, &predictor_views, min_obs)
                    };
                    for instrument in 0..n_instr {
                        panel[[r, instrument]] = output[instrument];
                    }
                }
                mask_nonmembers(&mut panel, ctx);
            }
            "cs_regresi_w" | "cs_regresi2" | "cs_regresi3" | "cs_regresi4" => {
                // CR-202 L4: exact with-intercept residual. `_w` is the
                // univariate weighted form; the numbered forms carry k = the
                // suffix regressors and an optional trailing group key.
                let regressors = match name {
                    "cs_regresi_w" => 1,
                    "cs_regresi2" => 2,
                    "cs_regresi3" => 3,
                    _ => 4,
                };
                let weights = (name == "cs_regresi_w").then(|| arg_panels[2].view());
                let group = (name != "cs_regresi_w" && arg_panels.len() > regressors + 1)
                    .then(|| arg_panels[regressors + 1].view());
                let mut views = vec![arg_panels[0].view()];
                views.extend((1..=regressors).map(|index| arg_panels[index].view()));
                if let Some(weights) = weights {
                    views.push(weights);
                }
                if let Some(group) = group {
                    views.push(group);
                }
                let masked = mask_args(&views, ctx)?;
                let response = masked[0].view();
                let predictors = (0..regressors)
                    .map(|index| masked[1 + index].view())
                    .collect::<Vec<_>>();
                let weight_panel = weights.map(|_| masked[1 + regressors].view());
                let group_offset = 1 + regressors + usize::from(weights.is_some());
                let group_panel = group.map(|_| masked[group_offset].view());
                if ctx.has_participation() && ctx.min_participation_count() > 0 {
                    let min_count = ctx.min_participation_count();
                    for r in 0..n_rows {
                        let valid = (0..n_instr)
                            .filter(|&i| {
                                ctx.is_member(r, i)
                                    && response[[r, i]].is_finite()
                                    && predictors
                                        .iter()
                                        .all(|predictor| predictor[[r, i]].is_finite())
                                    && weight_panel.is_none_or(|weights| {
                                        weights[[r, i]].is_finite() && weights[[r, i]] > 0.0
                                    })
                                    && group_panel.is_none_or(|group| !group[[r, i]].is_nan())
                            })
                            .count();
                        if r >= valid_from && valid < min_count {
                            return Err(FactorError::ContractViolation {
                                detail: format!(
                                    "participation floor: row {} has {valid} valid members, min {}",
                                    ctx.row_offset + r,
                                    min_count
                                ),
                            });
                        }
                    }
                }
                for r in 0..n_rows {
                    let response_row = response.row(r).to_vec();
                    let predictor_rows = predictors
                        .iter()
                        .map(|predictor| predictor.row(r).to_vec())
                        .collect::<Vec<_>>();
                    let predictor_views =
                        predictor_rows.iter().map(Vec::as_slice).collect::<Vec<_>>();
                    let weight_row = weight_panel.map(|weights| weights.row(r).to_vec());
                    let group_row = group_panel.map(|group| group.row(r).to_vec());
                    let output = regression_cs::cs_residual(
                        &response_row,
                        &predictor_views,
                        weight_row.as_deref(),
                        group_row.as_deref(),
                    )?;
                    for instrument in 0..n_instr {
                        panel[[r, instrument]] = output[instrument];
                    }
                }
                mask_nonmembers(&mut panel, ctx);
            }
            "cs_regbeta3_1" | "cs_regbeta3_2" | "cs_regbeta3_3" => {
                // CR-202 L4: through-origin slope broadcast to group members.
                let coefficient = match name {
                    "cs_regbeta3_1" => 0,
                    "cs_regbeta3_2" => 1,
                    _ => 2,
                };
                let group = (arg_panels.len() > 4).then(|| arg_panels[4].view());
                let mut views = vec![
                    arg_panels[0].view(),
                    arg_panels[1].view(),
                    arg_panels[2].view(),
                    arg_panels[3].view(),
                ];
                if let Some(group) = group {
                    views.push(group);
                }
                let masked = mask_args(&views, ctx)?;
                let response = masked[0].view();
                let predictors = [masked[1].view(), masked[2].view(), masked[3].view()];
                let group_panel = group.map(|_| masked[4].view());
                if ctx.has_participation() && ctx.min_participation_count() > 0 {
                    let min_count = ctx.min_participation_count();
                    for r in 0..n_rows {
                        let valid = (0..n_instr)
                            .filter(|&i| {
                                ctx.is_member(r, i)
                                    && response[[r, i]].is_finite()
                                    && predictors
                                        .iter()
                                        .all(|predictor| predictor[[r, i]].is_finite())
                                    && group_panel.is_none_or(|group| !group[[r, i]].is_nan())
                            })
                            .count();
                        if r >= valid_from && valid < min_count {
                            return Err(FactorError::ContractViolation {
                                detail: format!(
                                    "participation floor: row {} has {valid} valid members, min {}",
                                    ctx.row_offset + r,
                                    min_count
                                ),
                            });
                        }
                    }
                }
                for r in 0..n_rows {
                    let response_row = response.row(r).to_vec();
                    let predictor_rows = predictors
                        .iter()
                        .map(|predictor| predictor.row(r).to_vec())
                        .collect::<Vec<_>>();
                    let predictor_views =
                        predictor_rows.iter().map(Vec::as_slice).collect::<Vec<_>>();
                    let group_row = group_panel.map(|group| group.row(r).to_vec());
                    let output = regression_cs::cs_through_origin_coefficient(
                        &response_row,
                        &predictor_views,
                        group_row.as_deref(),
                        coefficient,
                    )?;
                    for instrument in 0..n_instr {
                        panel[[r, instrument]] = output[instrument];
                    }
                }
                mask_nonmembers(&mut panel, ctx);
            }
            "ts_mass_sum" | "ts_mass_selected" => {
                let offset = usize::from(name == "ts_mass_sum");
                let window = positive_window(args, offset + 2, name)?;
                let numerator = positive_window(args, offset + 3, name)?;
                let denominator = positive_window(args, offset + 4, name)?;
                for instrument in 0..n_instr {
                    let score = arg_panels[offset].column(instrument).to_vec();
                    let mass = arg_panels[offset + 1].column(instrument).to_vec();
                    let payload = (offset == 1).then(|| arg_panels[0].column(instrument).to_vec());
                    let output = kernels::ts_mass_selection(
                        &score,
                        &mass,
                        payload.as_deref(),
                        window,
                        numerator,
                        denominator,
                    );
                    for row in 0..n_rows {
                        panel[[row, instrument]] = output[row];
                    }
                }
            }
            "ts_rsquare" if args.len() >= 3 => {
                let w = positive_window(args, 2, name)?;
                let min_samples = if args.len() > 3 {
                    positive_window(args, 3, name)?.max(2)
                } else {
                    2
                };
                for i in 0..n_instr {
                    let y_col = arg_panels[0].column(i).to_vec();
                    let x_col = arg_panels[1].column(i).to_vec();
                    let out = kernels::ts_rsquare_bivariate(&y_col, &x_col, w, min_samples);
                    for r in 0..n_rows {
                        panel[[r, i]] = out[r];
                    }
                }
            }
            "ts_slope" if args.len() > 2 => {
                let w = positive_window(args, 1, name)?;
                let min_samples = positive_window(args, 2, name)?.max(2);
                for i in 0..n_instr {
                    let col = arg_panels[0].column(i).to_vec();
                    let out = kernels::ts_slope_min_samples(&col, w, min_samples);
                    for r in 0..n_rows {
                        panel[[r, i]] = out[r];
                    }
                }
            }
            "sma" => {
                let (x, w) = (arg_panels[0].view(), positive_window(args, 1, name)?);
                let m = if arg_panels.len() > 2 {
                    finite_parameter(args, 2, name)?
                } else {
                    1.0
                };
                let min_samples = if args.len() > 3 {
                    positive_window(args, 3, name)?
                } else {
                    1
                };
                let alpha = m / w as f64;
                for i in 0..n_instr {
                    let col = x.column(i).to_vec();
                    let out = kernels::sma_with_min_samples(&col, w, alpha, min_samples);
                    for r in 0..n_rows {
                        panel[[r, i]] = out[r];
                    }
                }
            }
            "ts_ema_var" => {
                let x = arg_panels[0].view();
                let alpha = finite_parameter(args, 1, name)?;
                if !(0.0..=1.0).contains(&alpha) {
                    return Err(FactorError::ContractViolation {
                        detail: format!("operator '{name}' alpha must be in [0,1], got {alpha}"),
                    });
                }
                for i in 0..n_instr {
                    let col = x.column(i).to_vec();
                    let out = kernels::sma(&col, 1, alpha);
                    for r in 0..n_rows {
                        panel[[r, i]] = out[r];
                    }
                }
            }
            "ts_ewm_mean" => {
                let x = arg_panels[0].view();
                let alpha = finite_parameter(args, 1, name)?;
                for i in 0..n_instr {
                    let out = kernels::source_ewm_mean(&x.column(i).to_vec(), alpha)?;
                    for r in 0..n_rows {
                        panel[[r, i]] = out[r];
                    }
                }
            }
            "cumsum" => {
                let x = arg_panels[0].view();
                for i in 0..n_instr {
                    let col = x.column(i).to_vec();
                    let out = kernels::cumulative_sum(&col);
                    for r in 0..n_rows {
                        panel[[r, i]] = out[r];
                    }
                }
            }
            // --- cs family ---
            "cs_ols_slope" | "cs_ols_intercept" | "cs_ols_fitted" | "cs_ols_residual" => {
                let selected = match name {
                    "cs_ols_slope" => cs::CsOlsOutput::Slope,
                    "cs_ols_intercept" => cs::CsOlsOutput::Intercept,
                    "cs_ols_fitted" => cs::CsOlsOutput::Fitted,
                    _ => cs::CsOlsOutput::Residual,
                };
                for r in 0..n_rows {
                    let y_row = arg_panels[0].row(r);
                    let x_row = arg_panels[1].row(r);
                    let mut y = y_row
                        .as_slice()
                        .map_or_else(|| Cow::Owned(y_row.to_vec()), Cow::Borrowed);
                    let mut x = x_row
                        .as_slice()
                        .map_or_else(|| Cow::Owned(x_row.to_vec()), Cow::Borrowed);
                    if ctx.has_participation() {
                        let min_count = ctx.min_participation_count();
                        let y = y.to_mut();
                        let x = x.to_mut();
                        for i in 0..ctx.instruments.len() {
                            if !ctx.is_member(r, i) {
                                y[i] = f64::NAN;
                                x[i] = f64::NAN;
                            }
                        }
                        // Unlike older CS branches, support is jointly finite pairs.
                        let valid = y
                            .iter()
                            .zip(x.iter())
                            .filter(|(y, x)| y.is_finite() && x.is_finite())
                            .count();
                        if r >= valid_from && valid < min_count {
                            return Err(FactorError::ContractViolation {
                                detail: format!(
                                    "participation floor: row {} has {valid} valid members, min {}",
                                    ctx.row_offset + r,
                                    min_count
                                ),
                            });
                        }
                    }
                    for (i, value) in cs::cs_paired_ols(&y, &x, selected)?.into_iter().enumerate() {
                        panel[[r, i]] = value;
                    }
                }
                mask_nonmembers(&mut panel, ctx);
            }
            "cs_rank"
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
            | "cs_mean"
            | "cs_sum"
            | "cs_max"
            | "cs_min"
            | "cs_median" => {
                // cr-064 (expr I-31): cross-sectional operators compute
                // over the day's member set only — non-members are NaN'd
                // before the kernel (they join no statistic) and stay NaN
                // after (NotInUniverse at output); the run-level floor is
                // per-row over VALID members, fail-closed.
                let mut x_owned = arg_panels[0].view().to_owned();
                if ctx.has_participation() {
                    let min_count = ctx.min_participation_count();
                    if let (Some(x_slice), Some(bits)) =
                        (x_owned.as_slice_mut(), ctx.participation_mask.as_deref())
                        && ctx.column_offset == 0
                        && n_instr == ctx.full_n_instr
                    {
                        let base = ctx.row_offset * n_instr;
                        let mask_slice = &bits[base..base + n_rows * n_instr];
                        for (val, &m) in x_slice.iter_mut().zip(mask_slice.iter()) {
                            if m == 0 {
                                *val = f64::NAN;
                            }
                        }
                    } else {
                        for r in 0..n_rows {
                            for i in 0..n_instr {
                                if !ctx.is_member(r, i) {
                                    x_owned[[r, i]] = f64::NAN;
                                }
                            }
                        }
                    }
                    if min_count > 0 {
                        for r in 0..n_rows {
                            let valid = (0..n_instr)
                                .filter(|&i| ctx.is_member(r, i) && x_owned[[r, i]].is_finite())
                                .count();
                            if r >= valid_from && valid < min_count {
                                return Err(FactorError::ContractViolation {
                                    detail: format!(
                                        "participation floor: row {} has {valid} valid members, min {}",
                                        ctx.row_offset + r,
                                        min_count
                                    ),
                                });
                            }
                        }
                    }
                }
                let x = x_owned.view();
                panel = match name {
                    "cs_rank" => cs::panel_cs_rank(x),
                    "cs_rank_pct" => cs::panel_cs_rank_pct(x),
                    "cs_rank_min_percentile" => cs::panel_cs_rank_min_percentile(x),
                    "cs_rank_gauss" => cs::panel_cs_rank_gauss(x),
                    "cs_count" => cs::panel_cs_count(x),
                    "cs_rank_desc" => cs::panel_cs_rank_desc(x),
                    "cs_rank_band" => {
                        let lo = positive_window(args, 1, name)?;
                        let hi = positive_window(args, 2, name)?;
                        if lo > hi {
                            return Err(FactorError::ContractViolation {
                                detail: format!(
                                    "operator 'cs_rank_band' requires 1 <= lo <= hi, got lo={lo}, hi={hi}"
                                ),
                            });
                        }
                        cs::panel_cs_rank_band(x, lo, hi)
                    }
                    "cs_top_k" => {
                        let k = positive_window(args, 1, name)?;
                        cs::panel_cs_top_k(x, k)
                    }
                    "cs_scale" => cs::panel_cs_scale(x),
                    "cs_zscore" => cs::panel_cs_zscore(x),
                    "cs_demean" => cs::panel_cs_demean(x),
                    "cs_winsor" | "cs_winsorize_sigma" => {
                        let n_sigma = if arg_panels.len() > 1 {
                            nonnegative_parameter(args, 1, name)?
                        } else {
                            3.0
                        };
                        cs::panel_cs_winsor(x, n_sigma)
                    }
                    "cs_winsorize_mad" => {
                        let k = if arg_panels.len() > 1 {
                            nonnegative_parameter(args, 1, name)?
                        } else {
                            5.0
                        };
                        cs::panel_cs_winsorize_mad(x, k)
                    }
                    "cs_winsorize_q" => {
                        let lo = nonnegative_parameter(args, 1, name)?;
                        let hi = nonnegative_parameter(args, 2, name)?;
                        if !(0.0..=1.0).contains(&lo) || !(0.0..=1.0).contains(&hi) || lo >= hi {
                            return Err(FactorError::ContractViolation {
                                detail: format!(
                                    "cs_winsorize_q bounds must satisfy 0 <= lo < hi <= 1 (got lo={lo}, hi={hi})"
                                ),
                            });
                        }
                        cs::panel_cs_winsorize_q(x, lo, hi)
                    }
                    "cs_mean" => cs::panel_cs_aggregate(x, cs::CsAgg::Mean),
                    "cs_sum" => cs::panel_cs_aggregate(x, cs::CsAgg::Sum),
                    "cs_max" => cs::panel_cs_aggregate(x, cs::CsAgg::Max),
                    "cs_min" => cs::panel_cs_aggregate(x, cs::CsAgg::Min),
                    _ => cs::panel_cs_aggregate(x, cs::CsAgg::Median),
                };
                // Scalar aggregates broadcast across participating members,
                // including members whose own input is missing. They must not
                // reintroduce values for non-members before an enclosing node
                // (for example ts_delay) consumes this intermediate.
                if matches!(
                    name,
                    "cs_mean" | "cs_sum" | "cs_max" | "cs_min" | "cs_median"
                ) {
                    mask_nonmembers(&mut panel, ctx);
                }
            }
            "cs_cap_neu" => {
                let masked = mask_args(&[arg_panels[0].view(), arg_panels[1].view()], ctx)?;
                panel = cs::panel_cs_cap_neu(masked[0].view(), masked[1].view());
                mask_nonmembers(&mut panel, ctx);
            }
            "cs_quantile" => {
                let masked = mask_args(&[arg_panels[0].view()], ctx)?;
                let q = quantile_parameter(args, 1, name)?;
                panel = cs::panel_cs_aggregate(masked[0].view(), cs::CsAgg::Quantile(q));
                mask_nonmembers(&mut panel, ctx);
            }
            "cs_neighbor_agg" => {
                let masked = mask_args(&[arg_panels[0].view()], ctx)?;
                // V1 consumes the weights carried by NeighborView; an absent
                // weight has the frozen equal-weight value 1.0.
                let neighbor = ctx.neighbor.ok_or_else(|| FactorError::ContractViolation {
                    detail: "cs_neighbor_agg requires ExprInput::Neighbor".to_string(),
                })?;
                ensure_neighbor_visibility_owned(neighbor)?;
                let mut weights = Vec::new();
                for i in 0..n_instr {
                    if let Some((_, entries)) = neighbor
                        .entries
                        .iter()
                        .find(|(id, _)| *id == ctx.instruments[i])
                    {
                        for e in entries {
                            if let Some(j) = ctx.instruments.iter().position(|id| *id == e.peer) {
                                weights.push((i, j, e.weight.unwrap_or(1.0)));
                            }
                        }
                    }
                }
                panel = cs::panel_cs_neighbor_agg_weights(masked[0].view(), &weights);
                mask_nonmembers(&mut panel, ctx);
            }
            // --- elem ---
            "returns" => {
                let x = arg_panels[0].view();
                let k = if args.len() > 1 {
                    positive_window(args, 1, name)?
                } else {
                    1
                };
                if k == 1 {
                    panel = kernels::panel_returns(x);
                } else {
                    for i in 0..n_instr {
                        let col = x.column(i).to_vec();
                        let out = kernels::returns_lag(&col, k);
                        for r in 0..n_rows {
                            panel[[r, i]] = out[r];
                        }
                    }
                }
            }
            // --- v0.9.0 group_* / cs_* / ts_* / ewm / multi-OLS / poly-OLS ---
            "group_mean" | "group_sum" | "group_std" | "group_count" | "group_rank"
            | "group_rank_desc" | "group_demean" | "group_neutralize" => {
                let ddof = if name == "group_std" && args.len() > 2 {
                    nonnegative_usize_parameter(args, 2, name)?
                } else {
                    1
                };
                let masked = mask_args(&[arg_panels[0].view(), arg_panels[1].view()], ctx)?;
                let x = masked[0].view();
                let key = masked[1].view();
                if ctx.has_participation() && ctx.min_participation_count() > 0 {
                    let min_count = ctx.min_participation_count();
                    for r in 0..n_rows {
                        let valid = (0..n_instr)
                            .filter(|&i| {
                                ctx.is_member(r, i)
                                    && key[[r, i]].is_finite()
                                    && (name == "group_count" || x[[r, i]].is_finite())
                            })
                            .count();
                        if r >= valid_from && valid < min_count {
                            return Err(FactorError::ContractViolation {
                                detail: format!(
                                    "participation floor: row {} has {valid} valid members, min {}",
                                    ctx.row_offset + r,
                                    min_count
                                ),
                            });
                        }
                    }
                }
                for r in 0..n_rows {
                    let x_row = x.row(r).to_vec();
                    let key_row = key.row(r).to_vec();
                    let output = match name {
                        "group_mean" => group_stats::group_mean(&x_row, &key_row),
                        "group_sum" => group_stats::group_sum(&x_row, &key_row),
                        "group_std" => group_stats::group_std(&x_row, &key_row, ddof),
                        "group_count" => group_stats::group_count(&x_row, &key_row),
                        "group_rank" => group_stats::group_rank(&x_row, &key_row, false),
                        "group_rank_desc" => group_stats::group_rank(&x_row, &key_row, true),
                        _ => group_stats::group_demean(&x_row, &key_row),
                    };
                    for instrument in 0..n_instr {
                        panel[[r, instrument]] = output[instrument];
                    }
                }
                mask_nonmembers(&mut panel, ctx);
            }
            "cs_std" => {
                let ddof = if args.len() > 1 {
                    nonnegative_usize_parameter(args, 1, name)?
                } else {
                    1
                };
                let masked = mask_args(&[arg_view(arg_panels, 0, name)?], ctx)?;
                let x = arg_view(&masked, 0, name)?;
                panel = cs::panel_cs_std(x, ddof);
                mask_nonmembers(&mut panel, ctx);
            }
            "cs_wmean" => {
                let masked = mask_args(
                    &[
                        arg_view(arg_panels, 0, name)?,
                        arg_view(arg_panels, 1, name)?,
                    ],
                    ctx,
                )?;
                let x = arg_view(&masked, 0, name)?;
                let w = arg_view(&masked, 1, name)?;
                if ctx.has_participation() && ctx.min_participation_count() > 0 {
                    let min_count = ctx.min_participation_count();
                    for r in 0..n_rows {
                        let valid = (0..n_instr)
                            .filter(|&i| {
                                ctx.is_member(r, i)
                                    && x.get((r, i)).copied().is_some_and(f64::is_finite)
                                    && w.get((r, i))
                                        .copied()
                                        .is_some_and(|wv| wv.is_finite() && wv > 0.0)
                            })
                            .count();
                        if r >= valid_from && valid < min_count {
                            return Err(FactorError::ContractViolation {
                                detail: format!(
                                    "participation floor: row {} has {valid} valid members, min {}",
                                    ctx.row_offset + r,
                                    min_count
                                ),
                            });
                        }
                    }
                }
                panel = cs::panel_cs_wmean(x, w);
                mask_nonmembers(&mut panel, ctx);
            }
            "cs_qbucket" => {
                let k = positive_window(args, 1, name)?;
                let masked = mask_args(&[arg_view(arg_panels, 0, name)?], ctx)?;
                let x = arg_view(&masked, 0, name)?;
                panel = cs::panel_cs_qbucket(x, k);
                mask_nonmembers(&mut panel, ctx);
            }
            "cs_regbetas" => {
                let coef_idx = nonnegative_usize_parameter(args, 1, name)?;
                let min_obs = positive_window(args, 2, name)?;
                let add_intercept = nonnegative_usize_parameter(args, 3, name)? != 0;
                let mut views = vec![arg_view(arg_panels, 0, name)?];
                for p in arg_panels.get(4..).unwrap_or_default() {
                    views.push(p.view());
                }
                let masked = mask_args(&views, ctx)?;
                let (resp_panel, pred_panels) =
                    masked
                        .split_first()
                        .ok_or_else(|| FactorError::ContractViolation {
                            detail: "cs_regbetas missing response panel".to_string(),
                        })?;
                let response = resp_panel.view();
                let predictors: Vec<_> = pred_panels.iter().map(|p| p.view()).collect();
                if ctx.has_participation() && ctx.min_participation_count() > 0 {
                    let min_count = ctx.min_participation_count();
                    for r in 0..n_rows {
                        let valid = (0..n_instr)
                            .filter(|&i| {
                                ctx.is_member(r, i)
                                    && response.get((r, i)).copied().is_some_and(f64::is_finite)
                                    && predictors
                                        .iter()
                                        .all(|p| p.get((r, i)).copied().is_some_and(f64::is_finite))
                            })
                            .count();
                        if r >= valid_from && valid < min_count {
                            return Err(FactorError::ContractViolation {
                                detail: format!(
                                    "participation floor: row {} has {valid} valid members, min {}",
                                    ctx.row_offset + r,
                                    min_count
                                ),
                            });
                        }
                    }
                }
                for r in 0..n_rows {
                    let y_row = response.row(r).to_vec();
                    let x_rows: Vec<Vec<f64>> =
                        predictors.iter().map(|p| p.row(r).to_vec()).collect();
                    let x_views: Vec<&[f64]> = x_rows.iter().map(Vec::as_slice).collect();
                    let out =
                        ols_qr::cs_regbetas_row(&y_row, &x_views, coef_idx, min_obs, add_intercept);
                    write_panel_row(&mut panel, r, &out);
                }
                mask_nonmembers(&mut panel, ctx);
            }
            "cs_ind_cap_neu" => {
                let log_cap = if args.len() > 3 {
                    nonnegative_usize_parameter(args, 3, name)? != 0
                } else {
                    true
                };
                let min_obs = if args.len() > 4 {
                    positive_window(args, 4, name)?
                } else {
                    30
                };
                let masked = mask_args(
                    &[
                        arg_view(arg_panels, 0, name)?,
                        arg_view(arg_panels, 1, name)?,
                        arg_view(arg_panels, 2, name)?,
                    ],
                    ctx,
                )?;
                let y = arg_view(&masked, 0, name)?;
                let cap = arg_view(&masked, 1, name)?;
                let ind = arg_view(&masked, 2, name)?;
                if ctx.has_participation() && ctx.min_participation_count() > 0 {
                    let min_count = ctx.min_participation_count();
                    for r in 0..n_rows {
                        let valid = (0..n_instr)
                            .filter(|&i| {
                                ctx.is_member(r, i)
                                    && y.get((r, i)).copied().is_some_and(f64::is_finite)
                                    && cap
                                        .get((r, i))
                                        .copied()
                                        .is_some_and(|cv| cv.is_finite() && (!log_cap || cv > 0.0))
                                    && ind.get((r, i)).copied().is_some_and(f64::is_finite)
                            })
                            .count();
                        if r >= valid_from && valid < min_count {
                            return Err(FactorError::ContractViolation {
                                detail: format!(
                                    "participation floor: row {} has {valid} valid members, min {}",
                                    ctx.row_offset + r,
                                    min_count
                                ),
                            });
                        }
                    }
                }
                for r in 0..n_rows {
                    let y_row = y.row(r).to_vec();
                    let cap_row = cap.row(r).to_vec();
                    let ind_row = ind.row(r).to_vec();
                    let out =
                        ols_qr::cs_ind_cap_neu_row(&y_row, &cap_row, &ind_row, log_cap, min_obs);
                    write_panel_row(&mut panel, r, &out);
                }
                mask_nonmembers(&mut panel, ctx);
            }
            "cs_peer_wmean" => {
                let exclude_self = if args.len() > 3 {
                    nonnegative_usize_parameter(args, 3, name)? != 0
                } else {
                    true
                };
                let has_w = arg_panels.len() > 2;
                let mut views = vec![
                    arg_view(arg_panels, 0, name)?,
                    arg_view(arg_panels, 1, name)?,
                ];
                if has_w {
                    views.push(arg_view(arg_panels, 2, name)?);
                }
                let masked = mask_args(&views, ctx)?;
                let val = arg_view(&masked, 0, name)?;
                let grp = arg_view(&masked, 1, name)?;
                let w_panel = has_w.then(|| masked.get(2).map(|p| p.view())).flatten();
                for r in 0..n_rows {
                    let val_row = val.row(r).to_vec();
                    let grp_row = grp.row(r).to_vec();
                    let w_row = w_panel.map(|wp| wp.row(r).to_vec());
                    let out = peer_graph::cs_peer_wmean_row(
                        &val_row,
                        &grp_row,
                        w_row.as_deref(),
                        exclude_self,
                    );
                    write_panel_row(&mut panel, r, &out);
                }
                mask_nonmembers(&mut panel, ctx);
            }
            "ts_var" | "ts_zscore" => {
                let x = arg_view(arg_panels, 0, name)?;
                let w = positive_window(args, 1, name)?;
                let min_samples = if args.len() > 2 {
                    positive_window(args, 2, name)?
                } else {
                    2
                };
                for i in 0..n_instr {
                    let col = x.column(i).to_vec();
                    let out = if name == "ts_var" {
                        kernels::ts_var(&col, w, min_samples)
                    } else {
                        kernels::ts_zscore(&col, w, min_samples)
                    };
                    write_panel_col(&mut panel, i, &out);
                }
            }
            "ts_rankcorr" => {
                let y = arg_view(arg_panels, 0, name)?;
                let x = arg_view(arg_panels, 1, name)?;
                let w = positive_window(args, 2, name)?;
                let min_samples = if args.len() > 3 {
                    positive_window(args, 3, name)?
                } else {
                    2
                };
                for i in 0..n_instr {
                    let cy = y.column(i).to_vec();
                    let cx = x.column(i).to_vec();
                    let out = kernels::ts_rankcorr(&cy, &cx, w, min_samples);
                    write_panel_col(&mut panel, i, &out);
                }
            }
            "ts_streak" => {
                let c = arg_view(arg_panels, 0, name)?;
                for i in 0..n_instr {
                    let col = c.column(i).to_vec();
                    let out = kernels::ts_streak(&col);
                    write_panel_col(&mut panel, i, &out);
                }
            }
            "ts_cond_mean" | "ts_cond_sum" | "ts_cond_std" | "ts_cond_count" | "ts_cond_max"
            | "ts_cond_min" => {
                let val = arg_view(arg_panels, 0, name)?;
                let cond = arg_view(arg_panels, 1, name)?;
                let w = positive_window(args, 2, name)?;
                let min_samples = if args.len() > 3 {
                    Some(positive_window(args, 3, name)?)
                } else {
                    None
                };
                let kind = match name {
                    "ts_cond_mean" => kernels::CondAggKind::Mean,
                    "ts_cond_sum" => kernels::CondAggKind::Sum,
                    "ts_cond_std" => kernels::CondAggKind::Std,
                    "ts_cond_count" => kernels::CondAggKind::Count,
                    "ts_cond_max" => kernels::CondAggKind::Max,
                    _ => kernels::CondAggKind::Min,
                };
                for i in 0..n_instr {
                    let cv = val.column(i).to_vec();
                    let cc = cond.column(i).to_vec();
                    let out = kernels::ts_cond_agg(&cv, &cc, w, kind, min_samples);
                    write_panel_col(&mut panel, i, &out);
                }
            }
            "ts_topk_mean" => {
                let x = arg_view(arg_panels, 0, name)?;
                let w = positive_window(args, 1, name)?;
                let k = positive_window(args, 2, name)?;
                let largest = if args.len() > 3 {
                    nonnegative_usize_parameter(args, 3, name)? != 0
                } else {
                    true
                };
                let min_samples = if args.len() > 4 {
                    Some(positive_window(args, 4, name)?)
                } else {
                    None
                };
                for i in 0..n_instr {
                    let col = x.column(i).to_vec();
                    let out = kernels::ts_topk_mean(&col, w, k, largest, min_samples);
                    write_panel_col(&mut panel, i, &out);
                }
            }
            "ts_cumprod" | "ts_cummax" | "ts_cummin" => {
                let x = arg_view(arg_panels, 0, name)?;
                for i in 0..n_instr {
                    let col = x.column(i).to_vec();
                    let out = match name {
                        "ts_cumprod" => kernels::ts_cumprod(&col),
                        "ts_cummax" => kernels::ts_cummax(&col),
                        _ => kernels::ts_cummin(&col),
                    };
                    write_panel_col(&mut panel, i, &out);
                }
            }
            "ts_expanding_mean" | "ts_expanding_std" => {
                let x = arg_view(arg_panels, 0, name)?;
                let min_samples = if args.len() > 1 {
                    positive_window(args, 1, name)?
                } else if name == "ts_expanding_mean" {
                    1
                } else {
                    2
                };
                for i in 0..n_instr {
                    let col = x.column(i).to_vec();
                    let out = if name == "ts_expanding_mean" {
                        kernels::ts_expanding_mean(&col, min_samples)
                    } else {
                        kernels::ts_expanding_std(&col, min_samples)
                    };
                    write_panel_col(&mut panel, i, &out);
                }
            }
            "ts_ema_dynamic" => {
                let x = arg_view(arg_panels, 0, name)?;
                let alpha = arg_view(arg_panels, 1, name)?;
                let clamp = if args.len() > 2 {
                    nonnegative_usize_parameter(args, 2, name)? != 0
                } else {
                    true
                };
                let min_samples = if args.len() > 3 {
                    positive_window(args, 3, name)?
                } else {
                    1
                };
                for i in 0..n_instr {
                    let cx = x.column(i).to_vec();
                    let ca = alpha.column(i).to_vec();
                    let out = ewm::ts_ema_dynamic(&cx, &ca, clamp, min_samples);
                    write_panel_col(&mut panel, i, &out);
                }
            }
            "ts_ewm_var" | "ts_ewm_std" => {
                let x = arg_view(arg_panels, 0, name)?;
                let halflife = finite_parameter(args, 1, name)?;
                let min_samples = if args.len() > 2 {
                    positive_window(args, 2, name)?
                } else {
                    2
                };
                let bias = if args.len() > 3 {
                    nonnegative_usize_parameter(args, 3, name)? != 0
                } else {
                    false
                };
                let take_sqrt = name == "ts_ewm_std";
                for i in 0..n_instr {
                    let col = x.column(i).to_vec();
                    let out = ewm::ts_ewm_var_or_std(&col, halflife, min_samples, bias, take_sqrt);
                    write_panel_col(&mut panel, i, &out);
                }
            }
            "ts_ewm_cov" => {
                let y = arg_view(arg_panels, 0, name)?;
                let x = arg_view(arg_panels, 1, name)?;
                let halflife = finite_parameter(args, 2, name)?;
                let min_samples = if args.len() > 3 {
                    positive_window(args, 3, name)?
                } else {
                    2
                };
                let bias = if args.len() > 4 {
                    nonnegative_usize_parameter(args, 4, name)? != 0
                } else {
                    false
                };
                for i in 0..n_instr {
                    let cy = y.column(i).to_vec();
                    let cx = x.column(i).to_vec();
                    let out = ewm::ts_ewm_cov(&cy, &cx, halflife, min_samples, bias);
                    write_panel_col(&mut panel, i, &out);
                }
            }
            "ts_ewm_beta" | "ts_ewm_alpha" | "ts_ewm_resid" => {
                let y = arg_view(arg_panels, 0, name)?;
                let x = arg_view(arg_panels, 1, name)?;
                let halflife = finite_parameter(args, 2, name)?;
                let min_samples = if args.len() > 3 {
                    positive_window(args, 3, name)?
                } else {
                    3
                };
                let out_kind = match name {
                    "ts_ewm_beta" => ewm::EwmWlsOutput::Beta,
                    "ts_ewm_alpha" => ewm::EwmWlsOutput::Alpha,
                    _ => ewm::EwmWlsOutput::Resid,
                };
                for i in 0..n_instr {
                    let cy = y.column(i).to_vec();
                    let cx = x.column(i).to_vec();
                    let out = ewm::ts_ewm_wls(&cy, &cx, halflife, min_samples, out_kind);
                    write_panel_col(&mut panel, i, &out);
                }
            }
            "ts_multi_ols_beta"
            | "ts_multi_ols_resid"
            | "ts_multi_ols_rsquare"
            | "ts_multi_wls_beta"
            | "ts_multi_wls_resid"
            | "ts_multi_wls_rsquare" => {
                let weighted = name.starts_with("ts_multi_wls_");
                let is_beta = name.ends_with("_beta");
                let w_pos = if weighted { 2 } else { 1 };
                let w = positive_window(args, w_pos, name)?;
                let (output, min_pos, ai_pos, x_start) = if is_beta {
                    let coef_idx = nonnegative_usize_parameter(args, w_pos + 1, name)?;
                    (
                        ols_qr::MultiOlsOutput::Beta(coef_idx),
                        w_pos + 2,
                        w_pos + 3,
                        w_pos + 4,
                    )
                } else {
                    let kind = if name.ends_with("_resid") {
                        ols_qr::MultiOlsOutput::Resid
                    } else {
                        ols_qr::MultiOlsOutput::Rsquare
                    };
                    (kind, w_pos + 1, w_pos + 2, w_pos + 3)
                };
                let min_samples = positive_window(args, min_pos, name)?;
                let add_intercept = nonnegative_usize_parameter(args, ai_pos, name)? != 0;
                let y_panel = arg_view(arg_panels, 0, name)?;
                let w_panel = if weighted {
                    Some(arg_view(arg_panels, 1, name)?)
                } else {
                    None
                };
                let x_panels = arg_panels.get(x_start..).unwrap_or_default();
                for i in 0..n_instr {
                    let cy = y_panel.column(i).to_vec();
                    let cw = w_panel.map(|wp| wp.column(i).to_vec());
                    let cxs: Vec<Vec<f64>> =
                        x_panels.iter().map(|p| p.column(i).to_vec()).collect();
                    let x_views: Vec<&[f64]> = cxs.iter().map(Vec::as_slice).collect();
                    let out = ols_qr::ts_multi_ols(
                        &cy,
                        &x_views,
                        cw.as_deref(),
                        w,
                        min_samples,
                        add_intercept,
                        output,
                    );
                    write_panel_col(&mut panel, i, &out);
                }
            }
            "ts_poly_coef" | "ts_poly_resid" | "ts_poly_rsquare" | "ts_poly_ols" => {
                let y = arg_view(arg_panels, 0, name)?;
                let w = positive_window(args, 1, name)?;
                let degree = nonnegative_usize_parameter(args, 2, name)?;
                let (output, mp_idx) = if name == "ts_poly_coef" {
                    let coef_idx = nonnegative_usize_parameter(args, 3, name)?;
                    (ols_qr::PolyOlsOutput::Coef(coef_idx), 4usize)
                } else {
                    let kind = match name {
                        "ts_poly_resid" => ols_qr::PolyOlsOutput::Resid,
                        "ts_poly_rsquare" => ols_qr::PolyOlsOutput::Rsquare,
                        _ => ols_qr::PolyOlsOutput::Fitted,
                    };
                    (kind, 3usize)
                };
                let min_samples = if args.len() > mp_idx {
                    positive_window(args, mp_idx, name)?
                } else {
                    degree + 2
                };
                for i in 0..n_instr {
                    let cy = y.column(i).to_vec();
                    let out = ols_qr::ts_poly_ols(&cy, w, degree, min_samples, output);
                    write_panel_col(&mut panel, i, &out);
                }
            }
            "ts_arma_resi" => {
                let x = arg_view(arg_panels, 0, name)?;
                let w = positive_window(args, 1, name)?;
                let p = if args.len() > 2 {
                    nonnegative_usize_parameter(args, 2, name)?
                } else {
                    1
                };
                let q = if args.len() > 3 {
                    nonnegative_usize_parameter(args, 3, name)?
                } else {
                    0
                };
                let min_samples = if args.len() > 4 {
                    positive_window(args, 4, name)?
                } else {
                    w
                };
                for i in 0..n_instr {
                    let col = x.column(i).to_vec();
                    let out = tail_econ::ts_arma_resi(&col, w, p, q, min_samples);
                    write_panel_col(&mut panel, i, &out);
                }
            }
            "ts_hill" | "ts_gpd_gamma" => {
                let x = arg_view(arg_panels, 0, name)?;
                let w = positive_window(args, 1, name)?;
                let tail_frac = finite_parameter(args, 2, name)?;
                let min_samples = if args.len() > 3 {
                    positive_window(args, 3, name)?
                } else {
                    w
                };
                for i in 0..n_instr {
                    let col = x.column(i).to_vec();
                    let out = if name == "ts_hill" {
                        tail_econ::ts_hill(&col, w, tail_frac, min_samples)
                    } else {
                        tail_econ::ts_gpd_gamma(&col, w, tail_frac, min_samples)
                    };
                    write_panel_col(&mut panel, i, &out);
                }
            }
            "ts_es" => {
                let x = arg_view(arg_panels, 0, name)?;
                let w = positive_window(args, 1, name)?;
                let alpha = finite_parameter(args, 2, name)?;
                let min_samples = if args.len() > 3 {
                    positive_window(args, 3, name)?
                } else {
                    w
                };
                for i in 0..n_instr {
                    let col = x.column(i).to_vec();
                    let out = tail_econ::ts_es(&col, w, alpha, min_samples);
                    write_panel_col(&mut panel, i, &out);
                }
            }
            "ts_mdd" | "ts_mdd_dur" => {
                let x = arg_view(arg_panels, 0, name)?;
                let w = positive_window(args, 1, name)?;
                let min_samples = if args.len() > 2 {
                    positive_window(args, 2, name)?
                } else {
                    w
                };
                for i in 0..n_instr {
                    let col = x.column(i).to_vec();
                    let out = if name == "ts_mdd" {
                        tail_econ::ts_mdd(&col, w, min_samples)
                    } else {
                        tail_econ::ts_mdd_dur(&col, w, min_samples)
                    };
                    write_panel_col(&mut panel, i, &out);
                }
            }
            "crowd_contrast" => {
                let n_buckets = if args.len() > 2 {
                    Some(positive_window(args, 2, name)?)
                } else {
                    None
                };
                let masked = mask_args(
                    &[
                        arg_view(arg_panels, 0, name)?,
                        arg_view(arg_panels, 1, name)?,
                    ],
                    ctx,
                )?;
                let x = arg_view(&masked, 0, name)?;
                let b = arg_view(&masked, 1, name)?;
                if ctx.has_participation() && ctx.min_participation_count() > 0 {
                    let min_count = ctx.min_participation_count();
                    for r in 0..n_rows {
                        let valid = (0..n_instr)
                            .filter(|&i| {
                                ctx.is_member(r, i)
                                    && x.get((r, i)).copied().is_some_and(f64::is_finite)
                                    && b.get((r, i)).copied().is_some_and(f64::is_finite)
                            })
                            .count();
                        if r >= valid_from && valid < min_count {
                            return Err(FactorError::ContractViolation {
                                detail: format!(
                                    "participation floor: row {} has {valid} valid members, min {}",
                                    ctx.row_offset + r,
                                    min_count
                                ),
                            });
                        }
                    }
                }
                for r in 0..n_rows {
                    let x_row = x.row(r).to_vec();
                    let b_row = b.row(r).to_vec();
                    let out = microstructure::crowd_contrast_row(&x_row, &b_row, n_buckets);
                    write_panel_row(&mut panel, r, &out);
                }
                mask_nonmembers(&mut panel, ctx);
            }
            "volume_clock_vpin" => {
                let price = arg_view(arg_panels, 0, name)?;
                let volume = arg_view(arg_panels, 1, name)?;
                let n_buckets = if args.len() > 2 {
                    positive_window(args, 2, name)?
                } else {
                    50
                };
                let window_buckets = if args.len() > 3 {
                    positive_window(args, 3, name)?
                } else {
                    n_buckets
                };
                let min_buckets = if args.len() > 4 {
                    positive_window(args, 4, name)?
                } else {
                    window_buckets
                };
                let bucket_size = if args.len() > 5 {
                    Some(finite_parameter(args, 5, name)?)
                } else {
                    None
                };
                for i in 0..n_instr {
                    let cp = price.column(i).to_vec();
                    let cv = volume.column(i).to_vec();
                    let out = microstructure::volume_clock_vpin_series(
                        &cp,
                        &cv,
                        n_buckets,
                        window_buckets,
                        min_buckets,
                        bucket_size,
                    );
                    write_panel_col(&mut panel, i, &out);
                }
            }
            "ekop_pin_mle" => {
                let buy = arg_view(arg_panels, 0, name)?;
                let sell = arg_view(arg_panels, 1, name)?;
                let window = positive_window(args, 2, name)?;
                let min_samples = if args.len() > 3 {
                    positive_window(args, 3, name)?
                } else {
                    window
                };
                let max_iter = if args.len() > 4 {
                    positive_window(args, 4, name)?
                } else {
                    60
                };
                let symmetric_eps = if args.len() > 5 {
                    nonnegative_usize_parameter(args, 5, name)? != 0
                } else {
                    false
                };
                for i in 0..n_instr {
                    let cb = buy.column(i).to_vec();
                    let cs = sell.column(i).to_vec();
                    let out = microstructure::ekop_pin_mle_series(
                        &cb,
                        &cs,
                        window,
                        min_samples,
                        max_iter,
                        symmetric_eps,
                    );
                    write_panel_col(&mut panel, i, &out);
                }
            }
            "resample_calendar" => {
                let x = arg_view(arg_panels, 0, name)?;
                let freq_hash = integer_parameter(args, 1, name)?;
                let agg_hash = integer_parameter(args, 2, name)?;
                let lag_periods = if args.len() > 3 {
                    nonnegative_usize_parameter(args, 3, name)?
                } else {
                    0
                };
                let freq = decode_calendar_freq(freq_hash).ok_or_else(
                    || FactorError::ContractViolation {
                        detail: "operator 'resample_calendar' parameter 'freq' must be one of \"1W\", \"1M\", or \"1Q\"".to_string(),
                    },
                )?;
                let agg = decode_calendar_agg(agg_hash).ok_or_else(
                    || FactorError::ContractViolation {
                        detail: "operator 'resample_calendar' parameter 'agg' must be one of \"last\", \"first\", \"sum\", \"mean\", \"std\", \"max\", \"min\", or \"prod\"".to_string(),
                    },
                )?;
                let period_keys = calendar::calendar_period_keys(&ctx.rows, freq)
                    .map_err(|detail| FactorError::ContractViolation { detail })?;
                for i in 0..n_instr {
                    let col = x.column(i).to_vec();
                    let out =
                        calendar::resample_calendar_series(&col, &period_keys, agg, lag_periods);
                    write_panel_col(&mut panel, i, &out);
                }
            }
            "quesval" | "quesval2" => {
                let (a, b, c, d) = (
                    arg_view(arg_panels, 0, name)?,
                    arg_view(arg_panels, 1, name)?,
                    arg_view(arg_panels, 2, name)?,
                    arg_view(arg_panels, 3, name)?,
                );
                for i in 0..n_instr {
                    let c0 = a.column(i).to_vec();
                    let c1 = b.column(i).to_vec();
                    let c2 = c.column(i).to_vec();
                    let c3 = d.column(i).to_vec();
                    let out = if name == "quesval" {
                        kernels::quesval(&c0, &c1, &c2, &c3)
                    } else {
                        kernels::quesval2(&c0, &c1, &c2, &c3)
                    };
                    write_panel_col(&mut panel, i, &out);
                }
            }
            "event_agg" => {
                return Err(FactorError::ContractViolation {
                    detail: "operator 'event_agg' is declared-only: use DataSpec EventAggJoin for PIT event aggregations".to_string(),
                });
            }
            "where" => {
                let cond = arg_view(arg_panels, 0, name)?;
                let a = arg_view(arg_panels, 1, name)?;
                let b = arg_view(arg_panels, 2, name)?;
                ndarray::Zip::from(&mut panel)
                    .and(&cond)
                    .and(&a)
                    .and(&b)
                    .for_each(|dst, &cv, &av, &bv| {
                        *dst = if cv.is_finite() && cv != 0.0 { av } else { bv };
                    });
            }
            "fill_nan" => {
                let x = arg_view(arg_panels, 0, name)?;
                let fb = arg_view(arg_panels, 1, name)?;
                ndarray::Zip::from(&mut panel)
                    .and(&x)
                    .and(&fb)
                    .for_each(|dst, &v, &f| {
                        *dst = if v.is_finite() { v } else { f };
                    });
            }
            "coalesce" => {
                for ((r, i), dst) in panel.indexed_iter_mut() {
                    let mut chosen = f64::NAN;
                    for ap in arg_panels {
                        if let Some(&v) = ap.get((r, i))
                            && v.is_finite()
                        {
                            chosen = v;
                            break;
                        }
                    }
                    *dst = chosen;
                }
            }
            "eq_str" => {
                let target_hash = integer_parameter(args, 1, name)?;
                let x = arg_view(arg_panels, 0, name)?;
                ndarray::Zip::from(&mut panel).and(&x).for_each(|dst, &v| {
                    *dst = if v.is_finite() && (v.round() as i64) == target_hash {
                        1.0
                    } else {
                        0.0
                    };
                });
            }
            "in_str" => {
                let mut targets = Vec::with_capacity(args.len().saturating_sub(1));
                for idx in 1..args.len() {
                    targets.push(integer_parameter(args, idx, name)?);
                }
                let x = arg_view(arg_panels, 0, name)?;
                ndarray::Zip::from(&mut panel).and(&x).for_each(|dst, &v| {
                    *dst = if v.is_finite() && targets.contains(&(v.round() as i64)) {
                        1.0
                    } else {
                        0.0
                    };
                });
            }
            "startswith" | "endswith" | "contains_str" => {
                let pat_hash = integer_parameter(args, 1, name)?;
                let pat =
                    ctx.lookup_label(pat_hash)
                        .ok_or_else(|| FactorError::ContractViolation {
                            detail: format!(
                                "operator '{name}' string literal pattern is not interned"
                            ),
                        })?;
                let x = arg_view(arg_panels, 0, name)?;
                let is_symbol_col = matches!(
                    args.first().map(Arc::as_ref),
                    Some(Expr::Column(field)) if split_field(field).1 == "symbol"
                );
                if is_symbol_col && n_rows > 0 {
                    // `symbol` is constant down every column: evaluate once per instrument and broadcast!
                    let mut row0 = vec![0.0_f64; n_instr];
                    for (slot, &v) in row0.iter_mut().zip(x.row(0).iter()) {
                        if v.is_finite() {
                            let h = v.round() as i64;
                            if let Some(label) = ctx.lookup_label(h) {
                                let ok = match name {
                                    "startswith" => label.starts_with(pat.as_ref()),
                                    "endswith" => label.ends_with(pat.as_ref()),
                                    _ => label.contains(pat.as_ref()),
                                };
                                if ok {
                                    *slot = 1.0;
                                }
                            }
                        }
                    }
                    if let Some(dst) = panel.as_slice_mut() {
                        for row_dst in dst.chunks_exact_mut(n_instr) {
                            row_dst.copy_from_slice(&row0);
                        }
                    } else {
                        for r in 0..n_rows {
                            write_panel_row(&mut panel, r, &row0);
                        }
                    }
                } else {
                    let mut memo: ahash::AHashMap<i64, f64> = ahash::AHashMap::new();
                    ndarray::Zip::from(&mut panel).and(&x).for_each(|dst, &v| {
                        if !v.is_finite() {
                            *dst = 0.0;
                            return;
                        }
                        let h = v.round() as i64;
                        let matched = *memo.entry(h).or_insert_with(|| match ctx.lookup_label(h) {
                            Some(label) => {
                                let ok = match name {
                                    "startswith" => label.starts_with(pat.as_ref()),
                                    "endswith" => label.ends_with(pat.as_ref()),
                                    _ => label.contains(pat.as_ref()),
                                };
                                if ok { 1.0 } else { 0.0 }
                            }
                            None => 0.0,
                        });
                        *dst = matched;
                    });
                }
            }
            "str_slice" => {
                let start = nonnegative_usize_parameter(args, 1, name)?;
                let len = nonnegative_usize_parameter(args, 2, name)?;
                let x = arg_view(arg_panels, 0, name)?;
                let mut memo: HashMap<i64, f64> = HashMap::new();
                ndarray::Zip::from(&mut panel).and(&x).for_each(|dst, &v| {
                    if !v.is_finite() {
                        *dst = f64::NAN;
                        return;
                    }
                    let h = v.round() as i64;
                    let out_v = *memo.entry(h).or_insert_with(|| match ctx.lookup_label(h) {
                        Some(label) => {
                            let sliced: String = label.chars().skip(start).take(len).collect();
                            let out_h = stable_category_hash_i64(&sliced);
                            ctx.record_derived_label(out_h, Arc::from(sliced));
                            out_h as f64
                        }
                        None => f64::NAN,
                    });
                    *dst = out_v;
                });
            }
            "interp_curve" => {
                let rest = arg_panels.len().saturating_sub(1);
                if rest < 2 {
                    return Err(FactorError::ContractViolation {
                        detail: "interp_curve requires at least one (knot, y) pair".to_string(),
                    });
                }
                let has_fallback = rest % 2 == 1;
                let n_pairs = rest / 2;
                let x = arg_view(arg_panels, 0, name)?;
                let fallback_panel = if has_fallback {
                    arg_panels.last().map(|p| p.view())
                } else {
                    None
                };
                let pair_panels = arg_panels.get(1..(1 + 2 * n_pairs)).unwrap_or_default();
                let mut pts: Vec<(f64, f64)> = Vec::with_capacity(n_pairs);
                for ((r, i), dst) in panel.indexed_iter_mut() {
                    let xv = x.get((r, i)).copied().unwrap_or(f64::NAN);
                    let fb = fallback_panel
                        .and_then(|p| p.get((r, i)).copied())
                        .unwrap_or(f64::NAN);
                    if !xv.is_finite() {
                        *dst = fb;
                        continue;
                    }
                    pts.clear();
                    for [kp, yp] in pair_panels.as_chunks::<2>().0 {
                        let kv = kp.get((r, i)).copied().unwrap_or(f64::NAN);
                        let yv = yp.get((r, i)).copied().unwrap_or(f64::NAN);
                        if kv.is_finite() && yv.is_finite() {
                            pts.push((kv, yv));
                        }
                    }
                    if pts.is_empty() {
                        *dst = fb;
                        continue;
                    }
                    pts.sort_by(|a, b| a.0.total_cmp(&b.0));
                    let first_pt = pts.first().copied().unwrap_or((f64::NAN, f64::NAN));
                    let last_pt = pts.last().copied().unwrap_or((f64::NAN, f64::NAN));
                    let out_v = if xv <= first_pt.0 {
                        first_pt.1
                    } else if xv >= last_pt.0 {
                        last_pt.1
                    } else {
                        let mut interp = last_pt.1;
                        for w in pts.windows(2) {
                            if let [(k0, y0), (k1, y1)] = *w
                                && xv <= k1
                            {
                                interp = if (k1 - k0).abs() == 0.0 {
                                    y0
                                } else {
                                    y0 + (xv - k0) / (k1 - k0) * (y1 - y0)
                                };
                                break;
                            }
                        }
                        interp
                    };
                    *dst = out_v;
                }
            }
            other => {
                return Err(FactorError::ContractViolation {
                    detail: format!(
                        "registered operator '{other}' has no executable kernel in EvalEngine"
                    ),
                });
            }
        }
        Self::hygiene(&panel, is_terminal, valid_from)?;
        Ok(panel)
    }

    fn hygiene(
        panel: &Array2<f64>,
        is_terminal: bool,
        valid_from: usize,
    ) -> Result<(), FactorError> {
        // The worklist scopes and checks a terminal scalar before caching it.
        // Every intermediate is checked here before any parent can consume it.
        if is_terminal {
            Ok(())
        } else if let Some(slice) = panel.as_slice() {
            let start = (valid_from * panel.ncols()).min(slice.len());
            let tail = &slice[start..];
            if tail.len() >= 131_072 {
                use rayon::prelude::*;
                if tail
                    .par_chunks(65_536)
                    .any(|chunk| chunk.iter().any(|v| v.is_infinite()))
                {
                    return Err(FactorError::Numerical {
                        detail: "inf produced by operator kernel".to_string(),
                    });
                }
                Ok(())
            } else {
                operator_output_hygiene(tail.iter().copied())
            }
        } else {
            operator_output_hygiene(panel.iter().skip(valid_from * panel.ncols()).copied())
        }
    }

    fn hygiene_vec(panel: &VecPanel) -> Result<(), FactorError> {
        operator_output_hygiene(panel.iter().flatten().flatten().copied())
    }

    fn build_factor_value(
        request: &PreparedEvalRequest,
        ctx: &EvalCtx<'_>,
        mut matrix: Array2<f64>,
    ) -> Result<FactorValue, FactorError> {
        // cr-066 output-stage member scoping (three-stage design ③: the
        // composition truncation happens AFTER computation): the published
        // panel is scoped to each day's members — non-member cells become
        // NaN + NotInUniverse even when a pure-ts expression left them
        // finite, so downstream weight construction never holds
        // non-members. Inputs stayed full-history (mask-timing: ts
        // lookbacks are never trimmed; the late entrant's pre-entry data
        // fed its ts windows).
        if ctx.has_participation() {
            for r in 0..ctx.rows.len() {
                for c in 0..ctx.instruments.len() {
                    if !ctx.is_member(r, c) {
                        matrix[[r, c]] = f64::NAN;
                    }
                }
            }
        }
        let direct_missing = match request.expression.normalized() {
            Expr::Column(field) => {
                let (_, name) = super::ast::split_field(field);
                Some(
                    ctx.scalar_panel
                        .field_missing(&FieldName::new(name))
                        .map_err(data_contract_error)?,
                )
            }
            _ => None,
        };
        // cr-064: masked-out cells carry NotInUniverse — never a generic
        // Missing (the row exists; the instrument is outside the day's
        // PIT participation set).
        let n_instr = ctx.instruments.len();
        let values: Vec<f64> = matrix.iter().copied().collect();
        let has_part = ctx.has_participation();
        let missing = values
            .iter()
            .enumerate()
            .map(|(offset, value)| {
                if !value.is_nan() {
                    return None;
                }
                if has_part {
                    let row = offset / n_instr;
                    let col = offset % n_instr;
                    if !ctx.is_member(row, col) {
                        return Some(MissingReason::NotInUniverse);
                    }
                }
                Some(
                    direct_missing
                        .and_then(|reasons| reasons[offset].clone())
                        .unwrap_or(MissingReason::Missing),
                )
            })
            .collect();
        let panel = PanelCore::try_new(
            1,
            ctx.rows.clone(),
            ctx.instruments.clone(),
            values,
            missing,
        )
        .map_err(data_contract_error)?;
        let input_version = ctx.scalar_panel.version().clone();
        let marks = ctx.scalar_panel.marks().to_vec();
        let value = FactorValue::try_new(
            request.factor_id.clone(),
            request.expression.normalized().clone(),
            request.market.clone(),
            FactorVersion {
                seq: 1,
                reason: RevisionReason::Initial,
                supersedes: None,
            },
            panel,
            input_version,
            marks,
            request
                .participation
                .as_ref()
                .map(|mask| mask.fingerprint.clone()),
        )?;
        Ok(value)
    }
}

pub fn operator_output_hygiene(values: impl IntoIterator<Item = f64>) -> Result<(), FactorError> {
    if values.into_iter().any(f64::is_infinite) {
        return Err(FactorError::Numerical {
            detail: "inf produced by operator kernel".to_string(),
        });
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq)]
pub struct FactorValue {
    pub id: FactorId,
    pub expression: Expr,
    pub market: String,
    pub version: FactorVersion,
    panel: PanelCore,
    pub input_version: PanelVersion,
    pub instance_fingerprint: String,
    pub marks: Vec<QualityMark>,
    /// cr-064 (I-46): the participation-mask fingerprint riding the value
    /// into the record's deterministic fingerprint (same mask ⇒ same
    /// fingerprint; mask drift is detectable).
    pub mask_fingerprint: Option<String>,
}

impl FactorValue {
    #[allow(
        clippy::too_many_arguments,
        reason = "public FactorValue constructor preserves explicit provenance arguments"
    )]
    pub fn try_new(
        id: FactorId,
        expression: Expr,
        market: String,
        version: FactorVersion,
        panel: PanelCore,
        input_version: PanelVersion,
        marks: Vec<QualityMark>,
        // cr-064 (I-46): the participation-mask fingerprint participates in
        // the deterministic instance fingerprint (mask drift changes it).
        mask_fingerprint: Option<String>,
    ) -> Result<Self, FactorError> {
        if panel.shape().0 != 1 {
            return Err(FactorError::ContractViolation {
                detail: format!(
                    "FactorValue requires one PanelCore channel, got {}",
                    panel.shape().0
                ),
            });
        }
        if panel.dates().is_empty() || panel.instruments().is_empty() {
            return Err(FactorError::ContractViolation {
                detail: "FactorValue requires non-empty date and instrument axes".to_string(),
            });
        }
        let instance_fingerprint = apply_mask_fingerprint(
            factor_instance_fingerprint(
                &id,
                &expression,
                &market,
                &version,
                &input_version,
                &panel,
            )?,
            mask_fingerprint.as_deref(),
        )?;
        Ok(Self {
            id,
            expression,
            market,
            version,
            panel,
            input_version,
            mask_fingerprint,
            instance_fingerprint,
            marks,
        })
    }

    pub fn dates(&self) -> &[TradingDate] {
        self.panel.dates()
    }

    /// Rebind this `FactorValue` to a per-expression projected `PanelVersion`
    /// and recompute `instance_fingerprint` identically to `FactorValue::try_new`
    /// so cohort batching does not alter factor provenance or fingerprints (F2).
    pub fn rebind_projected_input_version(
        &mut self,
        input_version: PanelVersion,
    ) -> Result<(), FactorError> {
        let instance_fingerprint = apply_mask_fingerprint(
            factor_instance_fingerprint(
                &self.id,
                &self.expression,
                &self.market,
                &self.version,
                &input_version,
                &self.panel,
            )?,
            self.mask_fingerprint.as_deref(),
        )?;
        self.input_version = input_version;
        self.instance_fingerprint = instance_fingerprint;
        Ok(())
    }

    pub fn instruments(&self) -> &[InstrumentId] {
        self.panel.instruments()
    }

    pub fn values(&self) -> &[f64] {
        self.panel.channel_values(0).unwrap_or(&[])
    }

    /// cr-064: the participation-mask fingerprint riding this value.
    pub fn mask_fingerprint(&self) -> Option<String> {
        self.mask_fingerprint.clone()
    }

    pub fn missing(&self) -> &[Option<MissingReason>] {
        self.panel.channel_missing(0).unwrap_or(&[])
    }

    pub fn panel(&self) -> &PanelCore {
        &self.panel
    }

    pub fn input_version(&self) -> &PanelVersion {
        &self.input_version
    }

    pub fn instance_fingerprint(&self) -> &str {
        &self.instance_fingerprint
    }

    pub fn with_panel(
        &self,
        panel: PanelCore,
        marks: Vec<QualityMark>,
    ) -> Result<Self, FactorError> {
        Self::try_new(
            self.id.clone(),
            self.expression.clone(),
            self.market.clone(),
            self.version.clone(),
            panel,
            self.input_version.clone(),
            marks,
            self.mask_fingerprint.clone(),
        )
    }

    #[cfg(test)]
    pub fn replace_cell_for_test(
        &mut self,
        offset: usize,
        value: Option<f64>,
    ) -> Result<(), FactorError> {
        if offset >= self.values().len() {
            return Err(FactorError::ContractViolation {
                detail: format!("FactorValue test cell {offset} out of bounds"),
            });
        }
        let mut values = self.values().to_vec();
        let mut missing = self.missing().to_vec();
        match value {
            Some(value) if value.is_finite() => {
                values[offset] = value;
                missing[offset] = None;
            }
            Some(_) => {
                return Err(FactorError::Numerical {
                    detail: "FactorValue test replacement must be finite or missing".to_string(),
                });
            }
            None => {
                values[offset] = f64::NAN;
                missing[offset] = Some(MissingReason::Missing);
            }
        }
        let panel = PanelCore::try_new(
            1,
            self.dates().to_vec(),
            self.instruments().to_vec(),
            values,
            missing,
        )
        .map_err(data_contract_error)?;
        *self = self.with_panel(panel, self.marks.clone())?;
        Ok(())
    }

    /// Publish a new immutable version (B61): old version object is never
    /// mutated; `Initial` is only valid for the first version (A-19.1).
    pub fn publish(&self, reason: RevisionReason) -> Result<Self, FactorError> {
        let next_seq =
            self.version
                .seq
                .checked_add(1)
                .ok_or_else(|| FactorError::ResourceLimit {
                    detail: "factor version sequence overflow".to_string(),
                })?;
        if reason == RevisionReason::Initial && self.version.seq > 1 {
            return Err(FactorError::VersionConflict {
                have: self.version.clone(),
                want: FactorVersion {
                    seq: next_seq,
                    reason,
                    supersedes: Some(Box::new(self.version.clone())),
                },
            });
        }
        Self::try_new(
            self.id.clone(),
            self.expression.clone(),
            self.market.clone(),
            FactorVersion {
                seq: next_seq,
                reason,
                supersedes: Some(Box::new(self.version.clone())),
            },
            self.panel.clone(),
            self.input_version.clone(),
            self.marks.clone(),
            self.mask_fingerprint.clone(),
        )
    }

    pub fn version(&self) -> &FactorVersion {
        &self.version
    }
}

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

fn memory_estimate_overflow() -> FactorError {
    FactorError::ResourceLimit {
        detail: "DEBT-013 memory estimate overflow".to_string(),
    }
}

fn cached_result(
    cache: &HashMap<*const Expr, EvalResult>,
    expr: &Expr,
) -> Result<EvalResult, FactorError> {
    cache
        .get(&(expr as *const Expr))
        .cloned()
        .ok_or_else(|| FactorError::ContractViolation {
            detail: "expression evaluator child result is absent".to_string(),
        })
}

fn cached_scalar(
    cache: &HashMap<*const Expr, EvalResult>,
    expr: &Expr,
) -> Result<Arc<Array2<f64>>, FactorError> {
    match cached_result(cache, expr)? {
        EvalResult::Scalar(value) => Ok(value),
        EvalResult::Vector(_) => Err(FactorError::ContractViolation {
            detail: "scalar channel received a vector expression".to_string(),
        }),
    }
}

fn cached_vector(
    cache: &HashMap<*const Expr, EvalResult>,
    expr: &Expr,
) -> Result<Arc<VecPanel>, FactorError> {
    match cached_result(cache, expr)? {
        EvalResult::Vector(value) => Ok(value),
        EvalResult::Scalar(_) => Err(FactorError::ContractViolation {
            detail: "vector channel received a scalar expression".to_string(),
        }),
    }
}

/// Schema position of the required `w` argument.
///
/// The pre-expansion windowed `ts_*` families keep their window at position 1,
/// except the mass-selection rows: position 3 for `ts_mass_sum` (it takes the
/// payload `x` first) and position 2 for `ts_mass_selected`. CR-202 rolling
/// rows put their response/regressor data arguments first, so `w` is at 2-4.
fn ts_window_argument_index(name: &str) -> usize {
    match name {
        "ts_regresi"
        | "ts_rankcorr"
        | "ts_cond_mean"
        | "ts_cond_sum"
        | "ts_cond_std"
        | "ts_cond_count"
        | "ts_cond_max"
        | "ts_cond_min"
        | "ts_multi_wls_beta"
        | "ts_multi_wls_resid"
        | "ts_multi_wls_rsquare"
        | "ekop_pin_mle" => 2,
        "ts_regresi2" | "ts_regbeta2" => 3,
        "ts_regresi3" | "ts_regbeta3" => 4,
        // CR-202 fix: mass-selection `w` is not argument 1.
        "ts_mass_selected" => 2,
        "ts_mass_sum" => 3,
        _ => 1,
    }
}

fn integer_parameter(args: &[Arc<Expr>], index: usize, operator: &str) -> Result<i64, FactorError> {
    let value = args
        .get(index)
        .map(Arc::as_ref)
        .ok_or_else(|| FactorError::ContractViolation {
            detail: format!(
                "operator '{operator}' requires literal argument {}",
                index + 1
            ),
        })?;
    super::checked::evaluate_parameter_literal(value)
        .and_then(super::checked::ParameterLiteral::as_exact_i64)
        .ok_or_else(|| FactorError::ContractViolation {
            detail: format!(
                "operator '{operator}' argument {} must be a string or exact integer literal",
                index + 1
            ),
        })
}

fn nonnegative_usize_parameter(
    args: &[Arc<Expr>],
    index: usize,
    operator: &str,
) -> Result<usize, FactorError> {
    let value = args
        .get(index)
        .map(Arc::as_ref)
        .ok_or_else(|| FactorError::ContractViolation {
            detail: format!(
                "operator '{operator}' requires literal argument {}",
                index + 1
            ),
        })?;
    super::checked::evaluate_parameter_literal(value)
        .and_then(super::checked::ParameterLiteral::as_nonnegative_usize)
        .ok_or_else(|| FactorError::ContractViolation {
            detail: format!(
                "operator '{operator}' argument {} must be a nonnegative exact integer",
                index + 1
            ),
        })
}

fn positive_window(args: &[Arc<Expr>], index: usize, operator: &str) -> Result<usize, FactorError> {
    let value = args
        .get(index)
        .map(Arc::as_ref)
        .ok_or_else(|| FactorError::ContractViolation {
            detail: format!(
                "operator '{operator}' requires window argument {}",
                index + 1
            ),
        })?;
    let literal = super::checked::evaluate_parameter_literal(value).ok_or_else(|| {
        FactorError::ContractViolation {
            detail: format!("operator '{operator}' window must be a finite integer literal >= 1"),
        }
    })?;
    match literal {
        super::checked::ParameterLiteral::Integer(value) => usize::try_from(value)
            .ok()
            .filter(|value| *value >= 1)
            .ok_or_else(|| FactorError::ContractViolation {
                detail: format!(
                    "operator '{operator}' window must be an integer >= 1, got {value}"
                ),
            }),
        other => other
            .as_positive_window()
            .ok_or_else(|| FactorError::ContractViolation {
                detail: format!(
                    "operator '{operator}' window must be a finite integer literal >= 1"
                ),
            }),
    }
}

fn finite_parameter(args: &[Arc<Expr>], index: usize, operator: &str) -> Result<f64, FactorError> {
    let expression =
        args.get(index)
            .map(Arc::as_ref)
            .ok_or_else(|| FactorError::ContractViolation {
                detail: format!(
                    "operator '{operator}' argument {} must be a finite numeric literal",
                    index + 1
                ),
            })?;
    let value =
        numeric_parameter_value(expression).ok_or_else(|| FactorError::ContractViolation {
            detail: format!(
                "operator '{operator}' argument {} must be a finite numeric literal",
                index + 1
            ),
        })?;
    if !value.is_finite() {
        return Err(FactorError::ContractViolation {
            detail: format!(
                "operator '{operator}' argument {} must be finite, got {value}",
                index + 1
            ),
        });
    }
    Ok(value)
}

fn numeric_parameter_value(expression: &Expr) -> Option<f64> {
    super::checked::evaluate_parameter_literal(expression)
        .map(super::checked::ParameterLiteral::as_f64)
}

fn quantile_parameter(
    args: &[Arc<Expr>],
    index: usize,
    operator: &str,
) -> Result<f64, FactorError> {
    let value = finite_parameter(args, index, operator)?;
    if !(0.0..=1.0).contains(&value) {
        return Err(FactorError::ContractViolation {
            detail: format!("operator '{operator}' quantile must be in [0,1], got {value}"),
        });
    }
    Ok(value)
}

fn nonnegative_parameter(
    args: &[Arc<Expr>],
    index: usize,
    operator: &str,
) -> Result<f64, FactorError> {
    let value = finite_parameter(args, index, operator)?;
    if value < 0.0 {
        return Err(FactorError::ContractViolation {
            detail: format!("operator '{operator}' parameter must be >= 0, got {value}"),
        });
    }
    Ok(value)
}

/// Unix epoch (`1970-01-01`) in proleptic Gregorian CE days (matching `alfars_core::time`).
const CAL_EPOCH_CE_DAYS: i32 = 719_163;

/// Decode a numeric calendar date operand (`f64`) into epoch days since `1970-01-01` (AF-082).
///
/// Accepts either:
/// - Gregorian `YYYYMMDD` integers in `19000101..=29991231` (validated as real civil dates), or
/// - `Date32` epoch days in `-719162..=2932896` (`0001-01-01..=9999-12-31`).
///
/// Rejects non-finite values, non-integers (deviation `> 1e-6`), invalid civil dates
/// (e.g. `20220230`), and out-of-range numbers (`None` -> `NaN`).
fn decode_cal_date_f64(v: f64) -> Option<i32> {
    if !v.is_finite() || v.abs() > 30_000_000.0 {
        return None;
    }
    let rounded = v.round();
    if (v - rounded).abs() > 1e-6 {
        return None;
    }
    let iv = rounded as i64;
    if (19_000_101..=29_991_231).contains(&iv) {
        let year = (iv / 10_000) as i32;
        let month = ((iv / 100) % 100) as u32;
        let day = (iv % 100) as u32;
        let nd = chrono::NaiveDate::from_ymd_opt(year, month, day)?;
        Some(nd.num_days_from_ce() - CAL_EPOCH_CE_DAYS)
    } else if (-719_162..=2_932_896).contains(&iv) {
        Some(iv as i32)
    } else {
        None
    }
}

fn ensure_daily_leaves(expr: &Expr) -> Result<(), FactorError> {
    let mut stack = vec![expr];
    let mut visited = HashSet::new();
    while let Some(node) = stack.pop() {
        if !visited.insert(node as *const Expr) {
            continue;
        }
        match node {
            Expr::Column(field) => {
                if let (Some(from), _) = super::ast::split_field(field)
                    && from != Frequency::D1
                {
                    return Err(FactorError::FrequencyGuardrail {
                        from,
                        to: Frequency::D1,
                    });
                }
            }
            Expr::VectorReduce { expr, .. }
            | Expr::VectorIndex { expr, .. }
            | Expr::Unary { expr, .. }
            | Expr::Align { expr, .. }
            | Expr::GroupBy { expr, .. } => stack.push(expr),
            Expr::Binary { left, right, .. } => {
                stack.push(right);
                stack.push(left);
            }
            Expr::Call { args, .. } => {
                stack.extend(args.iter().rev().map(Arc::as_ref));
            }
            // A Let definition is demand-driven. If its allocation is
            // referenced, the body edge reaches that exact Arc; otherwise
            // prechecks must not inspect or fail on an unused definition.
            Expr::Let { body, .. } => stack.push(body),
            Expr::Conditional {
                condition,
                then_expr,
                else_expr,
            } => {
                stack.push(else_expr);
                stack.push(then_expr);
                stack.push(condition);
            }
            Expr::Literal(_) | Expr::VectorInput(_) => {}
        }
    }
    Ok(())
}

/// CR-201 §3.3: construction-time leaf gate. A pure-Q1 checked expression
/// carries only Q1 non-neutral leaves, so it is admissible before a panel is
/// bound; the authoritative panel-bound check is `ensure_leaf_frequencies`
/// inside `bind`. Every other expression keeps the pre-CR-201 D1-only
/// construction gate (mixed Q1→1d stays a declared `align` seam, and other
/// frequency families remain rejected here exactly as before).
fn ensure_constructible_leaves(expression: &CheckedExpr) -> Result<(), FactorError> {
    if expression.root_frequency() == Frequency::Q1 {
        return Ok(());
    }
    ensure_daily_leaves(expression.normalized())
}

/// CR-201 §3.3/§3.8: every data leaf must use the bound panel's exact
/// frequency. A `1q` leaf is allowed only on a Q1 panel and a `1d` leaf (or a
/// bare field, whose checked frequency is D1) only on a D1 panel; any other
/// leaf/panel pair is an explicit `FrequencyGuardrail`, never a silent
/// reinterpretation or a finer-frequency fallback.
fn ensure_leaf_frequencies(expr: &Expr, panel: Frequency) -> Result<(), FactorError> {
    let mut stack = vec![expr];
    let mut visited = HashSet::new();
    while let Some(node) = stack.pop() {
        if !visited.insert(node as *const Expr) {
            continue;
        }
        match node {
            Expr::Column(field) => {
                let (from, _) = split_field(field);
                let from = from.unwrap_or(Frequency::D1);
                if from != panel {
                    return Err(FactorError::FrequencyGuardrail { from, to: panel });
                }
            }
            Expr::VectorInput(_) => {
                // Vector carriers are declared D1 by `checked_input_requirements`.
                if panel != Frequency::D1 {
                    return Err(FactorError::FrequencyGuardrail {
                        from: Frequency::D1,
                        to: panel,
                    });
                }
            }
            Expr::VectorReduce { expr, .. } => stack.push(expr),
            Expr::VectorIndex { expr, .. } => stack.push(expr),
            Expr::Unary { expr, .. } => stack.push(expr),
            Expr::Align { expr, .. } => stack.push(expr),
            Expr::GroupBy { expr, keys } => {
                for key in keys {
                    match key {
                        super::ast::GroupKeyDecl::Field(field) => {
                            let (from, _) = split_field(field.as_str());
                            let from = from.unwrap_or(Frequency::D1);
                            if from != panel {
                                return Err(FactorError::FrequencyGuardrail { from, to: panel });
                            }
                        }
                        super::ast::GroupKeyDecl::Frequency(from) if *from != panel => {
                            return Err(FactorError::FrequencyGuardrail {
                                from: *from,
                                to: panel,
                            });
                        }
                        super::ast::GroupKeyDecl::Frequency(_) => {}
                    }
                }
                stack.push(expr);
            }
            Expr::Binary { left, right, .. } => {
                stack.push(right);
                stack.push(left);
            }
            Expr::Call { args, .. } => {
                stack.extend(args.iter().rev().map(Arc::as_ref));
            }
            Expr::Let { body, .. } => stack.push(body),
            Expr::Conditional {
                condition,
                then_expr,
                else_expr,
            } => {
                stack.push(else_expr);
                stack.push(then_expr);
                stack.push(condition);
            }
            Expr::Literal(_) => {}
        }
    }
    Ok(())
}

fn require_structural_evaluation_capability(expression: &CheckedExpr) -> Result<(), FactorError> {
    let mut stack = vec![expression.normalized()];
    let mut visited = HashSet::new();
    while let Some(node) = stack.pop() {
        if !visited.insert(node as *const Expr) {
            continue;
        }
        match node {
            Expr::Align { .. } => {
                return Err(FactorError::ContractViolation {
                    detail: "Align evaluation requires S1 CalendarSemantics (lane1); seam pending"
                        .to_string(),
                });
            }
            Expr::GroupBy { .. } => {
                return Err(FactorError::ContractViolation {
                    detail: "GroupBy evaluation requires data grouping adapter; seam pending"
                        .to_string(),
                });
            }
            // Match the demand-driven evaluator: an unused binding has no
            // executable edge, while a referenced binding is reached through
            // the body's shared Arc.
            Expr::Let { body, .. } => stack.push(body),
            _ => {
                node.for_each_child_rev(|child| stack.push(child));
            }
        }
    }
    Ok(())
}

/// Scalar outputs currently carry one missing reason per cell, but the frozen
/// expression contract does not define precedence when an operator composes a
/// source-specific reason with another operand or rolling window. Preserve
/// direct-column reasons exactly and fail closed before every composed scalar
/// evaluation that would otherwise collapse such a reason into a generic NaN.
fn ensure_composed_scalar_missing_reasons(expr: &Expr, panel: &Panel) -> Result<(), FactorError> {
    // DEBT-100: composed source-reason precedence is not frozen; reject
    // before the numeric-only evaluator can degrade it to generic Missing.
    if matches!(expr, Expr::Column(_)) {
        return Ok(());
    }

    let mut fields = std::collections::BTreeSet::new();
    collect_referenced_scalar_fields(expr, &mut fields);
    for name in fields {
        if name == "symbol" && panel.field_missing(&FieldName::new(&name)).is_err() {
            continue;
        }
        let reasons =
            panel
                .field_missing(&FieldName::new(&name))
                .map_err(|_| FactorError::Lookup {
                    kind: super::error::ReferenceKind::Contract,
                    key: format!("scalar field '{name}' not in inputs"),
                })?;
        if let Some((offset, reason)) = first_non_generic_missing_reason(reasons) {
            return Err(FactorError::ContractViolation {
                detail: format!(
                    "composed scalar expression references field '{name}' with MissingReason::{reason:?} at cell {offset}; missing-reason composition precedence is not frozen"
                ),
            });
        }
    }
    Ok(())
}

fn collect_referenced_scalar_fields(expr: &Expr, fields: &mut std::collections::BTreeSet<String>) {
    let mut stack = vec![expr];
    let mut visited = HashSet::new();
    while let Some(node) = stack.pop() {
        if !visited.insert(node as *const Expr) {
            continue;
        }
        match node {
            Expr::Column(field) => {
                let (_, name) = super::ast::split_field(field);
                fields.insert(name.to_string());
            }
            Expr::VectorReduce { expr, .. }
            | Expr::VectorIndex { expr, .. }
            | Expr::Unary { expr, .. }
            | Expr::Align { expr, .. } => stack.push(expr),
            Expr::GroupBy { expr, keys } => {
                stack.push(expr);
                for key in keys {
                    if let super::ast::GroupKeyDecl::Field(field) = key {
                        fields.insert(field.as_str().to_string());
                    }
                }
            }
            Expr::Binary { left, right, .. } => {
                stack.push(right);
                stack.push(left);
            }
            Expr::Call { args, .. } => {
                stack.extend(args.iter().rev().map(Arc::as_ref));
            }
            Expr::Let { body, .. } => stack.push(body),
            Expr::Conditional {
                condition,
                then_expr,
                else_expr,
            } => {
                stack.push(else_expr);
                stack.push(then_expr);
                stack.push(condition);
            }
            Expr::Literal(_) | Expr::VectorInput(_) => {}
        }
    }
}

fn validate_neighbor_view(
    view: &NeighborView,
    instruments: &[InstrumentId],
) -> Result<(), FactorError> {
    let instrument_set = instruments.iter().copied().collect::<HashSet<_>>();
    let mut owners = HashSet::new();
    for (owner, entries) in &view.entries {
        if !owners.insert(*owner) {
            return Err(FactorError::ContractViolation {
                detail: format!("NeighborView contains duplicate source owner {owner:?}"),
            });
        }
        if !instrument_set.contains(owner) {
            return Err(FactorError::ContractViolation {
                detail: format!("NeighborView source owner {owner:?} is not in the scalar Panel"),
            });
        }
        let mut peers = HashSet::new();
        for entry in entries {
            if !peers.insert(entry.peer) {
                return Err(FactorError::ContractViolation {
                    detail: format!(
                        "NeighborView source owner {owner:?} contains duplicate peer {:?}",
                        entry.peer
                    ),
                });
            }
            if !instrument_set.contains(&entry.peer) {
                return Err(FactorError::ContractViolation {
                    detail: format!(
                        "NeighborView peer {:?} for source owner {owner:?} is not in the scalar Panel",
                        entry.peer
                    ),
                });
            }
            if entry.weight.is_some_and(|weight| !weight.is_finite()) {
                return Err(FactorError::Numerical {
                    detail: format!(
                        "NeighborView peer {:?} for source owner {owner:?} has a non-finite weight",
                        entry.peer
                    ),
                });
            }
        }
    }
    Ok(())
}

fn ensure_neighbor_visibility_owned(view: &NeighborView) -> Result<(), FactorError> {
    Err(FactorError::ContractViolation {
        detail: format!(
            "cs_neighbor_agg cannot evaluate NeighborView at {:?} with data version {:?}: DEBT-060 visibility/time ownership is not frozen",
            view.at, view.version
        ),
    })
}

fn first_non_generic_missing_reason(
    reasons: &[Option<MissingReason>],
) -> Option<(usize, &MissingReason)> {
    reasons
        .iter()
        .enumerate()
        .find_map(|(offset, reason)| match reason {
            Some(
                reason @ (MissingReason::NotTradable
                | MissingReason::Zero
                | MissingReason::NotInUniverse),
            ) => Some((offset, reason)),
            None | Some(MissingReason::Missing) => None,
        })
}

fn vector_binary(
    a: &VecPanel,
    b: &VecPanel,
    op: &str,
    registry: &OperatorRegistry,
) -> Result<VecPanel, FactorError> {
    if a.len() != b.len() {
        return Err(FactorError::ContractViolation {
            detail: format!("vector binary row mismatch: {} vs {}", a.len(), b.len()),
        });
    }
    let mut out = Vec::with_capacity(a.len());
    for (row, (a_row, b_row)) in a.iter().zip(b).enumerate() {
        if a_row.len() != b_row.len() {
            return Err(FactorError::ContractViolation {
                detail: format!(
                    "vector binary instrument mismatch at row {row}: {} vs {}",
                    a_row.len(),
                    b_row.len()
                ),
            });
        }
        let mut out_row = Vec::with_capacity(a_row.len());
        for (instrument, (a_values, b_values)) in a_row.iter().zip(b_row).enumerate() {
            if a_values.len() != b_values.len() {
                return Err(FactorError::ContractViolation {
                    detail: format!(
                        "vector binary dimension mismatch at row {row}, instrument {instrument}: {} vs {}",
                        a_values.len(),
                        b_values.len()
                    ),
                });
            }
            out_row.push(
                a_values
                    .iter()
                    .zip(b_values)
                    .map(|(x, y)| {
                        kernels::binary_value(*x, *y, op)
                            .map_err(|detail| operator_kernel_error(registry, op, detail))
                    })
                    .collect::<Result<Vec<_>, _>>()?,
            );
        }
        out.push(out_row);
    }
    Ok(out)
}

fn vector_unary(
    a: &VecPanel,
    op: &str,
    registry: &OperatorRegistry,
) -> Result<VecPanel, FactorError> {
    a.iter()
        .map(|row| {
            row.iter()
                .map(|values| {
                    values
                        .iter()
                        .map(|value| {
                            kernels::unary_value(*value, op)
                                .map_err(|detail| operator_kernel_error(registry, op, detail))
                        })
                        .collect()
                })
                .collect()
        })
        .collect()
}

fn operator_kernel_error(
    registry: &OperatorRegistry,
    operator: &str,
    unknown_detail: String,
) -> FactorError {
    if registry.resolve(operator).is_some() {
        FactorError::ContractViolation {
            detail: format!(
                "registered operator '{operator}' has no executable kernel in EvalEngine"
            ),
        }
    } else {
        FactorError::UnknownOperator {
            name: unknown_detail,
        }
    }
}

fn vector_conditional(
    condition: ArrayView2<'_, f64>,
    then_values: &VecPanel,
    else_values: &VecPanel,
) -> Result<VecPanel, FactorError> {
    let rows = then_values.len();
    if else_values.len() != rows || condition.nrows() != rows {
        return Err(FactorError::ContractViolation {
            detail: "vector conditional row shape mismatch".to_string(),
        });
    }
    let mut out = Vec::with_capacity(rows);
    for (row, (then_row, else_row)) in then_values.iter().zip(else_values).enumerate() {
        if then_row.len() != else_row.len() || condition.ncols() != then_row.len() {
            return Err(FactorError::ContractViolation {
                detail: format!("vector conditional instrument shape mismatch at row {row}"),
            });
        }
        let mut out_row = Vec::with_capacity(then_row.len());
        for (instrument, (then_vector, else_vector)) in then_row.iter().zip(else_row).enumerate() {
            if then_vector.len() != else_vector.len() {
                return Err(FactorError::ContractViolation {
                    detail: format!(
                        "vector conditional dimension mismatch at row {row}, instrument {instrument}"
                    ),
                });
            }
            out_row.push(if condition[[row, instrument]] != 0.0 {
                then_vector.clone()
            } else {
                else_vector.clone()
            });
        }
        out.push(out_row);
    }
    Ok(out)
}

fn data_contract_error(error: alfars_data::DataError) -> FactorError {
    FactorError::ContractViolation {
        detail: format!("data Panel contract rejected expression input: {error}"),
    }
}

fn hash_write_error(error: std::io::Error) -> FactorError {
    FactorError::ResourceLimit {
        detail: format!("fingerprint hash byte count overflow: {error}"),
    }
}

fn apply_mask_fingerprint(
    instance_fingerprint: String,
    mask_fingerprint: Option<&str>,
) -> Result<String, FactorError> {
    let Some(mask) = mask_fingerprint else {
        return Ok(instance_fingerprint);
    };
    let mut sink = Sha256Sink::new();
    sink.write_all(instance_fingerprint.as_bytes())
        .and_then(|()| sink.write_all(b"|mask:"))
        .and_then(|()| sink.write_all(mask.as_bytes()))
        .map_err(hash_write_error)?;
    let (_, digest) = sink.finish();
    Ok(format!(
        "mask:{}",
        Sha256Hex::<()>::from_bytes(digest).as_str()
    ))
}

fn hash_len_prefixed(hasher: &mut Sha256Sink, bytes: &[u8]) -> Result<(), FactorError> {
    hasher
        .write_all(&(bytes.len() as u64).to_be_bytes())
        .and_then(|()| hasher.write_all(bytes))
        .map_err(hash_write_error)
}

fn hash_factor_version(
    hasher: &mut Sha256Sink,
    version: &FactorVersion,
) -> Result<(), FactorError> {
    hasher
        .write_all(&(version.seq as u64).to_be_bytes())
        .map_err(hash_write_error)?;
    hasher
        .write_all(&[match version.reason {
            RevisionReason::Initial => 0,
            RevisionReason::ImplementationChange => 1,
            RevisionReason::UpstreamDataChange => 2,
            RevisionReason::ParameterChange => 3,
            RevisionReason::MarketReparameterized => 4,
        }])
        .map_err(hash_write_error)?;
    match &version.supersedes {
        Some(previous) => {
            hasher.write_all(&[1]).map_err(hash_write_error)?;
            hash_factor_version(hasher, previous)
        }
        None => hasher.write_all(&[0]).map_err(hash_write_error),
    }
}

#[inline]
fn splitmix64_fp(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn missing_reason_tag(m: Option<&MissingReason>) -> u64 {
    match m {
        None => 0,
        Some(MissingReason::Missing) => 1,
        Some(MissingReason::NotTradable) => 2,
        Some(MissingReason::Zero) => 3,
        Some(MissingReason::NotInUniverse) => 4,
    }
}

fn fast_panel_core_digest(panel: &PanelCore) -> [u8; 16] {
    let dates = panel.dates();
    let instruments = panel.instruments();
    let mut h1 = splitmix64_fp((dates.len() as u64).rotate_left(32) ^ (instruments.len() as u64));
    let mut h2 = splitmix64_fp(0x517c_c1b7_2722_0a95 ^ (dates.len() as u64));
    for d in dates {
        let v = d.days();
        h1 = splitmix64_fp(h1 ^ v);
        h2 = h2.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ v.rotate_left(11);
    }
    for inst in instruments {
        h1 = splitmix64_fp(h1 ^ inst.0);
        h2 = h2.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ inst.0.rotate_left(17);
    }
    if let (Ok(vals), Ok(miss)) = (panel.channel_values(0), panel.channel_missing(0)) {
        for (&v, m) in vals.iter().zip(miss.iter()) {
            let tag = missing_reason_tag(m.as_ref());
            let bits = if tag != 0 || !v.is_finite() {
                0x7ff8_0000_0000_0000_u64
            } else if v == 0.0 {
                0_u64
            } else {
                v.to_bits()
            };
            h1 = h1.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ bits ^ (tag << 56);
            h2 = h2.wrapping_add(bits.rotate_left(13) ^ (tag.wrapping_mul(0xbf58_476d_1ce4_e5b9)));
        }
    }
    let hi = splitmix64_fp(h1 ^ h2.rotate_left(23));
    let lo = splitmix64_fp(h2 ^ h1.rotate_left(41));
    let mut out = [0u8; 16];
    out[..8].copy_from_slice(&hi.to_le_bytes());
    out[8..].copy_from_slice(&lo.to_le_bytes());
    out
}

fn factor_instance_fingerprint(
    id: &FactorId,
    expression: &Expr,
    market: &str,
    version: &FactorVersion,
    input_version: &PanelVersion,
    panel: &PanelCore,
) -> Result<String, FactorError> {
    let panel_digest = fast_panel_core_digest(panel);
    let mut hasher = Sha256Sink::new();
    hash_len_prefixed(&mut hasher, b"factor-instance.v2")?;
    hasher
        .write_all(&id.as_u64().to_be_bytes())
        .map_err(hash_write_error)?;
    hash_len_prefixed(&mut hasher, expression.canonical().as_bytes())?;
    hash_len_prefixed(&mut hasher, market.as_bytes())?;
    hash_factor_version(&mut hasher, version)?;
    hash_len_prefixed(&mut hasher, input_version.fingerprint().as_bytes())?;
    hasher.write_all(&panel_digest).map_err(hash_write_error)?;
    let (_, digest) = hasher.finish();
    Ok(Sha256Hex::<()>::from_bytes(digest).into_inner())
}

fn max_ts_window(expr: &Expr) -> Option<usize> {
    let mut maximum = None;
    let mut stack = vec![expr];
    let mut visited = HashSet::new();
    while let Some(node) = stack.pop() {
        if !visited.insert(node as *const Expr) {
            continue;
        }
        match node {
            Expr::Call { name, args } => {
                let win_idx = if name == "ts_rsquare" && args.len() >= 3 {
                    2
                } else {
                    ts_window_argument_index(name)
                };
                if (name.starts_with("ts_")
                    || name == "sma"
                    || matches!(
                        name.as_str(),
                        "cs_mean_abs_tscorr"
                            | "cs_topk_corr_mean"
                            | "cs_topk_corr_csad"
                            | "ekop_pin_mle"
                    ))
                    && let Some(window) = args.get(win_idx).and_then(|value| {
                        match super::checked::evaluate_parameter_literal(value.as_ref())? {
                            super::checked::ParameterLiteral::Integer(value) => {
                                usize::try_from(value.max(1)).ok()
                            }
                            super::checked::ParameterLiteral::Float(value)
                                if value.is_finite() && value <= usize::MAX as f64 =>
                            {
                                Some(value.max(1.0) as usize)
                            }
                            _ => None,
                        }
                    })
                {
                    maximum = maximum.max(Some(window));
                }
                stack.extend(args.iter().rev().map(Arc::as_ref));
            }
            Expr::VectorReduce { expr, .. }
            | Expr::VectorIndex { expr, .. }
            | Expr::Unary { expr, .. }
            | Expr::Align { expr, .. }
            | Expr::GroupBy { expr, .. } => stack.push(expr),
            Expr::Binary { left, right, .. } => {
                stack.push(right);
                stack.push(left);
            }
            Expr::Let { body, .. } => stack.push(body),
            Expr::Conditional {
                condition,
                then_expr,
                else_expr,
            } => {
                stack.push(else_expr);
                stack.push(then_expr);
                stack.push(condition);
            }
            Expr::Literal(_) | Expr::Column(_) | Expr::VectorInput(_) => {}
        }
    }
    maximum
}

/// Applies the sole one-session factor lag to a single-channel factor panel.
///
/// The first date is unavailable. For `t >= 1`, row `t` carries strictly the
/// decision-day `t - 1` value AND membership (`raw.missing[t - 1]`), never
/// peeking at day-`t` EOD universe membership or intraday halts (CR-205).
/// Day-`t` tradability (`Normal`/`Suspended`/`LimitUp`/`LimitDown`/`Delisted`)
/// is enforced by the execution layer (`TradableState`). Downstream consumers
/// receive this panel and must not lag again.
pub fn lag_factor_panel_once(
    raw: &alfars_data::PanelWire,
) -> Result<alfars_data::PanelWire, FactorError> {
    let dates = raw.dates.len();
    let instruments = raw.instruments.len();
    let cells = dates
        .checked_mul(instruments)
        .ok_or_else(|| FactorError::ContractViolation {
            detail: "factor lag panel shape overflow".into(),
        })?;
    if raw.channel_count != 1
        || dates == 0
        || instruments == 0
        || raw.values.len() != cells
        || raw.missing.len() != cells
    {
        return Err(FactorError::ContractViolation {
            detail: "factor lag requires one non-empty, shape-valid channel".into(),
        });
    }
    let mut lagged = raw.clone();
    lagged.values.fill(None);
    lagged.missing.fill(Some(MissingReason::Missing));
    for i in 0..instruments {
        if matches!(raw.missing[i], Some(MissingReason::NotInUniverse)) {
            lagged.missing[i] = Some(MissingReason::NotInUniverse);
        }
    }
    for t in 1..dates {
        let source = (t - 1) * instruments;
        let target = t * instruments;
        for i in 0..instruments {
            let source_cell = source + i;
            let target_cell = target + i;
            lagged.values[target_cell] = raw.values[source_cell];
            lagged.missing[target_cell] = raw.missing[source_cell].clone();
        }
    }
    Ok(lagged)
}

#[cfg(test)]
mod evaluator_repair_tests {
    use std::io::{self, Write};
    use std::sync::OnceLock;

    use super::*;

    /// Explicit synthetic multi-product carrier replacing local lake oracle exports
    /// for offline partitioned-evaluation and CS-OLS postmask verification.
    struct SyntheticCarrierProduct {
        name: &'static str,
        panel: Panel,
        members: Vec<std::collections::BTreeSet<InstrumentId>>,
        fingerprint: String,
    }

    fn synthetic_ohlcv_panel(
        rows: usize,
        instruments_count: usize,
        fields: &[&str],
        values_fn: impl Fn(&str, usize, usize) -> f64,
    ) -> Panel {
        use alfars_core::ids::{DataVersion, SchemaVersion, SourceId, StorageHandle};
        use alfars_core::time::{
            CalendarDay, CalendarFacts, CalendarKind, CalendarVersion, Date, Timestamp,
        };
        use alfars_data::{
            AssetClass, BoundCalendar, CaliberDecl, DatasetDescriptor, DatasetRegistry,
            DisclosureDecl, PanelInputLineage, PanelPriceBasis, PitRule,
        };

        let mut sorted_fields: Vec<&str> = fields.to_vec();
        sorted_fields.sort_unstable();
        let dates: Vec<TradingDate> = (0..rows)
            .map(|r| TradingDate::from_days(19_800 + r as u64))
            .collect();
        let instruments: Vec<InstrumentId> = (1..=instruments_count)
            .map(|i| InstrumentId::new(i as u64))
            .collect();
        let field_names: Vec<FieldName> = sorted_fields
            .iter()
            .map(|name| FieldName::new(*name))
            .collect();
        let mut values = Vec::with_capacity(sorted_fields.len() * rows * instruments_count);
        for &field in &sorted_fields {
            for r in 0..rows {
                for c in 0..instruments_count {
                    values.push(values_fn(field, r, c));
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
        .expect("valid synthetic PanelCore");

        let mut registry = DatasetRegistry::new();
        let mut lineages = Vec::with_capacity(instruments_count);
        for (offset, instrument) in instruments.iter().enumerate() {
            let descriptor = DatasetDescriptor {
                name: format!("expr-eval-synthetic-{}", offset + 1),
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
            let dataset = registry
                .register(descriptor)
                .expect("register synthetic dataset");
            lineages.push(PanelInputLineage::new(
                *instrument,
                field_names.clone(),
                DataVersion {
                    dataset,
                    schema: SchemaVersion { major: 1, minor: 0 },
                    fingerprint: format!("expr-eval-synthetic-ver-{}", offset + 1),
                    created_at: Timestamp::from_micros(1),
                    supersedes: None,
                },
            ));
        }
        let civil_date = Date::from_civil(2024, 6, 12).expect("valid fixture date");
        let session = |hour, minute| {
            Timestamp::from_civil_utc(2024, 6, 12, hour, minute, 0, 0)
                .expect("valid CN session instant")
        };
        let calendar = BoundCalendar::try_new(
            "expr-eval-synthetic-calendar".to_string(),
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
        .expect("valid synthetic calendar");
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
        .expect("valid synthetic PanelVersion");
        Panel::try_new(core, Vec::new(), version).expect("valid synthetic Panel")
    }

    fn synthetic_partition_carriers() -> Vec<SyntheticCarrierProduct> {
        let rows = 24_usize;
        let ncols = 4_usize;
        let panel =
            synthetic_ohlcv_panel(rows, ncols, &["close", "open", "volume"], |field, r, c| {
                // Deterministic varied positive series with distinct row means and one NaN cell
                // in late rows so missing-handling and distinct-row-mean witnesses both fire.
                if r == 10 && c == 3 && field == "open" {
                    return f64::NAN;
                }
                let base = 10.0
                    + (c as f64) * 3.7
                    + (r as f64) * 0.43
                    + ((r * 7 + c * 5) % 11) as f64 * 0.19;
                match field {
                    "close" => base,
                    "open" => base * (0.985 + ((r + c) % 5) as f64 * 0.008),
                    "volume" => 10_000.0 + (r as f64) * 317.0 + (c as f64) * 1_913.0,
                    _ => unreachable!(),
                }
            });
        let instruments = panel.instruments().to_vec();
        let full_members: Vec<std::collections::BTreeSet<InstrumentId>> = (0..rows)
            .map(|_| instruments.iter().copied().collect())
            .collect();
        let partial_members: Vec<std::collections::BTreeSet<InstrumentId>> = (0..rows)
            .map(|r| {
                // Exclude one instrument per row (instrument 3 excluded on all rows >= 0)
                // so partial participation & non-member postmask checks exercise real non-members.
                instruments
                    .iter()
                    .enumerate()
                    .filter(|(c, _)| *c != 3 && !(r % 6 == 0 && *c == 2))
                    .map(|(_, id)| *id)
                    .collect()
            })
            .collect();
        vec![
            SyntheticCarrierProduct {
                name: "synthetic_full",
                panel: panel.clone(),
                members: full_members,
                fingerprint: "synthetic-partition-full-v1".to_string(),
            },
            SyntheticCarrierProduct {
                name: "synthetic_partial",
                panel,
                members: partial_members,
                fingerprint: "synthetic-partition-partial-v1".to_string(),
            },
        ]
    }

    #[test]
    fn research_partitioned_features_synthetic() {
        let products = synthetic_partition_carriers();
        let registry = OperatorRegistry::platform();
        let engine = EvalEngine::new(&registry);
        let expressions = [
            "1d:close",
            "a=ts_mean(1d:close,5);b=ts_delta(a,3);cs_rank(ts_sum(b,7))",
            "ts_mean(cs_rank(1d:close),5)",
            "cs_ols_residual(ts_delay(1d:close,2),1d:open)",
            "cs_cap_neu(ts_delta(1d:close,3),1d:volume)",
            "ts_correlation(1d:close,1d:volume,9)",
            "ts_cov(1d:close,1d:open,9)",
            "ts_ols_slope(1d:close,1d:open,9)",
            "ts_ols_intercept(1d:close,1d:open,9)",
            "ts_slope(1d:close,9)+ts_resi(1d:close,9)+ts_rsquare(1d:close,9)",
            "ts_decay_linear(1d:close,9)+ts_mad(1d:close,9)",
            "ts_argmax(1d:close,9)+ts_argmin(1d:close,9)+ts_rank(1d:close,9)",
            "ts_product(1d:close,3)+ts_std(1d:close,9)",
            "ts_quantile(1d:close,9,0.5)",
            "sma(1d:close,5,1)",
            "ts_ewm_mean(1d:close,0.2)",
            "ts_ema_var(1d:close,0.2)",
            "cumsum(returns(1d:close))",
            "if(gt(1d:close,1d:open),ts_max(1d:close,4),ts_min(1d:open,5))",
            "1d:close*1e308",
            "x=1d:close*1e308;cs_rank(x)",
            "cs_rank(1d:close*1e308)",
        ];
        let mut exact = 0;
        let mut rejected = 0;
        for product in &products {
            for source in expressions {
                let expression = crate::parse_checked_program(source, &registry).unwrap();
                let partition = ScalarPartition::new(&expression, &registry, 1, false)
                    .unwrap()
                    .with_blocks(7, 1);
                let request = PreparedEvalRequest::new(
                    FactorId::new(9_160),
                    expression,
                    vec![ExprInput::panel(product.panel.clone())],
                    "CN".into(),
                    None,
                    Some(Participation {
                        members: product.members.clone(),
                        min_count: 0,
                        fingerprint: product.fingerprint.clone(),
                    }),
                    &registry,
                )
                .unwrap();
                match (
                    engine.evaluate_batch(&request),
                    engine.evaluate_partitioned(&request, &partition),
                ) {
                    (Ok(whole), Ok(sliced)) => {
                        assert_eq!(whole.dates(), sliced.dates(), "{source}");
                        assert_eq!(whole.instruments(), sliced.instruments(), "{source}");
                        assert_eq!(whole.missing(), sliced.missing(), "{source}");
                        assert_eq!(whole.input_version(), sliced.input_version(), "{source}");
                        assert_eq!(
                            whole.instance_fingerprint(),
                            sliced.instance_fingerprint(),
                            "{source}"
                        );
                        assert!(
                            whole
                                .values()
                                .iter()
                                .zip(sliced.values())
                                .all(|(a, b)| a.to_bits() == b.to_bits()),
                            "{source}"
                        );
                        exact += 1;
                    }
                    (Err(whole), Err(sliced)) => {
                        assert_eq!(whole, sliced, "{source}");
                        rejected += 1;
                    }
                    (whole, sliced) => panic!("{source}: whole={whole:?} sliced={sliced:?}"),
                }
            }
            // Admissible floor, but no first-row delayed support: reach all
            // three CS kernel checks rather than failing the binding guard.
            for source in [
                "cs_rank(ts_delay(1d:close,3))",
                "cs_cap_neu(ts_delay(1d:close,3),1d:volume)",
                "cs_ols_slope(ts_delay(1d:close,3),1d:open)",
            ] {
                let expression = crate::parse_checked_program(source, &registry).unwrap();
                let partition = ScalarPartition::new(&expression, &registry, 1, false)
                    .unwrap()
                    .with_blocks(7, 1);
                let request = PreparedEvalRequest::new(
                    FactorId::new(9_161),
                    expression,
                    vec![ExprInput::panel(product.panel.clone())],
                    "CN".into(),
                    None,
                    Some(Participation {
                        members: product.members.clone(),
                        min_count: 1,
                        fingerprint: product.fingerprint.clone(),
                    }),
                    &registry,
                )
                .unwrap();
                assert_eq!(
                    engine.evaluate_batch(&request).unwrap_err(),
                    engine
                        .evaluate_partitioned(&request, &partition)
                        .unwrap_err()
                );
                rejected += 1;
            }
        }
        for source in ["sma(cs_rank(1d:close),5,1)", "cs_rank(cumsum(1d:close))"] {
            let expression = crate::parse_checked_program(source, &registry).unwrap();
            assert!(matches!(
                ScalarPartition::new(&expression, &registry, 1, false),
                Err(FactorError::ResourceLimit { .. })
            ));
        }
        assert!(exact > 20 && rejected >= 12);
    }

    #[test]
    fn research_partitioned_prefix_and_error_order_synthetic() {
        let products = synthetic_partition_carriers();
        let registry = OperatorRegistry::platform();
        let engine = EvalEngine::new(&registry);
        let mut prefix_witness = false;
        let mut order_witness = false;
        for product in &products {
            let request = |source: &str, floor| {
                PreparedEvalRequest::new(
                    FactorId::new(9_162),
                    crate::parse_checked_program(source, &registry).unwrap(),
                    vec![ExprInput::panel(product.panel.clone())],
                    "CN".into(),
                    None,
                    Some(Participation {
                        members: product.members.clone(),
                        min_count: floor,
                        fingerprint: product.fingerprint.clone(),
                    }),
                    &registry,
                )
                .unwrap()
            };
            let width = product.panel.instruments().len();
            let closes = product
                .panel
                .field_values(&FieldName::new("close"))
                .unwrap();
            // Seven-row output blocks, four-row transitive history: the second
            // block's artificial first row is genuine global row three.
            for &observed in &closes[3 * width..4 * width] {
                if !observed.is_finite() || prefix_witness {
                    continue;
                }
                let source =
                    format!("ts_ols_slope(log(abs(ts_sum(1d:close,3)-{observed:?})),1d:open,3)");
                let req = request(&source, 0);
                if let Ok(whole) = engine.evaluate_batch(&req) {
                    assert!((observed - observed).abs().ln().is_infinite());
                    let partition = ScalarPartition::new(&req.expression, &registry, 1, false)
                        .unwrap()
                        .with_blocks(7, 1);
                    let sliced = engine.evaluate_partitioned(&req, &partition).unwrap();
                    assert_eq!(whole.instance_fingerprint(), sliced.instance_fingerprint());
                    assert!(
                        whole
                            .values()
                            .iter()
                            .zip(sliced.values())
                            .all(|(a, b)| a.to_bits() == b.to_bits())
                    );
                    prefix_witness = true;
                }
            }
            let means = engine
                .evaluate_batch(&request("cs_mean(1d:close)", 0))
                .unwrap();
            for row in 14..means.dates().len() {
                if order_witness {
                    break;
                }
                let Some(observed) = means.values()[row * width..(row + 1) * width]
                    .iter()
                    .find(|v| v.is_finite())
                else {
                    continue;
                };
                if means.values()[..row * width]
                    .iter()
                    .any(|v| v.to_bits() == observed.to_bits())
                {
                    continue;
                }
                let source = format!(
                    "a=cs_rank(if(eq(cs_mean(1d:close),{observed:?}),1d:close/0,1d:close));b=exp(1d:close*1000);a+b"
                );
                let req = request(&source, 1);
                let whole = engine.evaluate_batch(&req).unwrap_err();
                if matches!(&whole, FactorError::ContractViolation { detail } if detail.contains(&format!("row {row} ")))
                {
                    let partition = ScalarPartition::new(&req.expression, &registry, 1, false)
                        .unwrap()
                        .with_blocks(7, 1);
                    assert_eq!(
                        whole,
                        engine.evaluate_partitioned(&req, &partition).unwrap_err()
                    );
                    order_witness = true;
                }
            }
        }
        assert!(
            prefix_witness,
            "need a successful synthetic whole evaluation with artificial-prefix overflow"
        );
        assert!(
            order_witness,
            "need a later-block CS failure before an earlier-block later-node overflow"
        );
    }

    #[test]
    fn expr_cs_paired_ols_postmasks_before_finalization() {
        let products = synthetic_partition_carriers();
        let product = products
            .iter()
            .find(|product| product.name == "synthetic_partial")
            .unwrap();
        let panel = &product.panel;
        let participation = Participation {
            members: product.members.clone(),
            min_count: 0,
            fingerprint: product.fingerprint.clone(),
        };
        let registry = OperatorRegistry::platform();
        let engine = EvalEngine::new(&registry);
        let mut checked = 0;
        for name in ["slope", "intercept", "fitted", "residual"] {
            let expression = crate::parse_checked_program(
                &format!("cs_ols_{name}(1d:close,1d:open)"),
                &registry,
            )
            .unwrap();
            let ctx = EvalCtx {
                rows: panel.dates().to_vec(),
                instruments: panel.instruments().to_vec(),
                scalar_panel: panel,
                vector_fields: HashMap::new(),
                neighbor: None,
                participation: Some(&participation),
                participation_mask: None,
                participation_min_count: participation.min_count,
                full_n_instr: panel.instruments().len(),
                row_offset: 0,
                column_offset: 0,
                partition_history: None,
                progress: None,
                calendar_days: None,
                expression: &expression,
                derived_labels: std::cell::RefCell::new(ahash::AHashMap::new()),
            };
            // Inspect the operator result before output finalization can conceal
            // a leaked broadcast value behind a final NotInUniverse marker.
            let matrix = engine.eval_panel(expression.normalized(), &ctx).unwrap();
            for (r, members) in product.members.iter().enumerate() {
                let has_fit = panel
                    .instruments()
                    .iter()
                    .enumerate()
                    .any(|(i, id)| members.contains(id) && matrix[[r, i]].is_finite());
                if !has_fit {
                    continue;
                }
                for (i, id) in panel.instruments().iter().enumerate() {
                    if !members.contains(id) {
                        assert!(
                            matrix[[r, i]].is_nan(),
                            "{name} leaked to nonmember at {r}/{i}"
                        );
                        checked += 1;
                    }
                }
            }
        }
        assert!(checked > 0);
    }

    fn prepared_request(
        expression: CheckedExpr,
        inputs: Vec<ExprInput>,
        registry: &OperatorRegistry,
    ) -> PreparedEvalRequest {
        PreparedEvalRequest::new(
            FactorId::new(9_001),
            expression,
            inputs,
            "CN".to_string(),
            None,
            None,
            registry,
        )
        .expect("valid prepared request")
    }

    fn synthetic_close_panel() -> Panel {
        static PANEL: OnceLock<Panel> = OnceLock::new();
        PANEL
            .get_or_init(|| {
                // Explicit synthetic 2-instrument × 3-session daily close panel.
                synthetic_ohlcv_panel(3, 2, &["close"], |_, r, c| {
                    let grid = [[10.25, 20.50], [10.40, 20.25], [10.15, 20.80]];
                    grid[r][c]
                })
            })
            .clone()
    }

    #[test]
    fn expr_terminal_membership_hygiene_synthetic() {
        terminal_membership_synthetic(false);
    }

    #[test]
    fn expr_terminal_sign_membership_synthetic() {
        terminal_membership_synthetic(true);
    }

    fn terminal_membership_synthetic(reverse: bool) {
        // Explicit synthetic 39-session × 2-instrument daily close panel:
        // - Instrument 1 (member on all sessions): close in [10, 20] -> finite under terminal expr.
        // - Instrument 2 (non-member on all sessions): close >= 100 -> overflows to +Inf under
        //   `base = if(gt(1d:close, 50), 1d:close, 1); base * 1e307`, verifying that terminal
        //   non-member masking clears non-member Inf before terminal hygiene while unmasked,
        //   participating, and intermediate overflows still fail closed with FactorError::Numerical.
        let panel = synthetic_ohlcv_panel(39, 2, &["close"], |_, r, c| {
            if c == 0 {
                10.0 + (r as f64) * 0.15
            } else {
                100.0 + (r as f64) * 0.5
            }
        });
        let member_id = panel.instruments()[0];
        let nonmember_id = panel.instruments()[1];
        let participation = Participation {
            members: (0..39)
                .map(|_| std::collections::BTreeSet::from([member_id]))
                .collect(),
            min_count: 0,
            fingerprint: "synthetic-terminal-membership-v1".to_string(),
        };
        let source = "base=if(gt(1d:close,50),1d:close,1);base*1e307";
        let operators = OperatorRegistry::platform();
        let engine = EvalEngine::new(&operators);
        let request = |source: &str, masked: bool| {
            let base = crate::parse_checked_program(source, &operators).unwrap();
            let expression = if reverse {
                operators
                    .check_expr(Expr::Unary {
                        op: "neg".into(),
                        expr: Arc::new(base.normalized().clone()),
                    })
                    .unwrap()
            } else {
                base
            };
            PreparedEvalRequest::new(
                FactorId::new(9_137),
                expression,
                vec![ExprInput::panel(panel.clone())],
                "CN".into(),
                None,
                masked.then(|| participation.clone()),
                &operators,
            )
            .unwrap()
        };
        let value = engine.evaluate_batch(&request(source, true)).unwrap();
        let width = panel.instruments().len();
        for (column, id) in panel.instruments().iter().enumerate() {
            let last = 38 * width + column;
            if *id == member_id {
                assert!(participation.members[38].contains(id));
                assert!(value.values()[last].is_finite());
            } else if *id == nonmember_id {
                assert!(!participation.members[38].contains(id));
                assert!(value.values()[last].is_nan());
                assert_eq!(value.missing()[last], Some(MissingReason::NotInUniverse));
            } else {
                unreachable!();
            }
        }
        assert!(matches!(
            engine.evaluate_batch(&request(source, false)),
            Err(FactorError::Numerical { .. })
        ));
        let (prefix, body) = source.rsplit_once(';').unwrap();
        let alias = format!("{prefix};terminal_a={body};terminal_b=terminal_a;terminal_b");
        let alias_value = engine.evaluate_batch(&request(&alias, true)).unwrap();
        assert_eq!(
            value
                .values()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            alias_value
                .values()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(value.missing(), alias_value.missing());
        if reverse {
            let positive_request = PreparedEvalRequest::new(
                FactorId::new(9_137),
                crate::parse_checked_program(source, &operators).unwrap(),
                vec![ExprInput::panel(panel.clone())],
                "CN".into(),
                None,
                Some(participation.clone()),
                &operators,
            )
            .unwrap();
            let positive = engine.evaluate_batch(&positive_request).unwrap();
            assert_eq!(value.missing(), positive.missing());
            for (actual, reference) in value.values().iter().zip(positive.values()) {
                if reference.is_nan() {
                    assert!(actual.is_nan());
                } else {
                    assert_eq!(actual.to_bits(), (-reference).to_bits());
                }
            }
            for nested in [
                format!("{prefix};neg(neg({body}))"),
                format!("{prefix};sign_a=neg({body});sign_b=-sign_a;sign_b"),
            ] {
                let actual = engine.evaluate_batch(&request(&nested, true)).unwrap();
                assert_eq!(value.missing(), actual.missing());
                for (expected, actual) in value.values().iter().zip(actual.values()) {
                    assert!(
                        (expected.is_nan() && actual.is_nan())
                            || expected.to_bits() == actual.to_bits()
                    );
                }
            }
            let zeros = engine
                .evaluate_batch(&request("1d:close-1d:close", true))
                .unwrap();
            assert!(zeros.values().iter().any(|v| v.is_finite()));
            assert!(
                zeros
                    .values()
                    .iter()
                    .filter(|v| v.is_finite())
                    .all(|v| v.to_bits() == (-0.0_f64).to_bits())
            );
        }
        for parent in [
            format!("({body})+0"),
            format!("ts_delay({body},1)"),
            format!("if(gt(1d:close,0),{body},1d:close)"),
        ] {
            assert!(
                matches!(
                    engine.evaluate_batch(&request(&format!("{prefix};{parent}"), true)),
                    Err(FactorError::Numerical { .. })
                ),
                "intermediate must remain strict: {parent}"
            );
        }
        for overflow_source in ["1d:close*1e308", "(1d:close+1)*1e308"] {
            assert!(matches!(
                engine.evaluate_batch(&request(overflow_source, true)),
                Err(FactorError::Numerical { .. })
            ));
        }
        let request = request(source, true);
        let ctx = EvalEngine::bind(&request).unwrap();
        let mut observed = 0;
        engine
            .eval_expression_with_cache::<true>(
                request.expression.normalized(),
                &ctx,
                |_, cache| {
                    for result in cache.values() {
                        if let EvalResult::Scalar(panel) = result {
                            assert!(panel.iter().all(|v| !v.is_infinite()));
                        }
                    }
                    observed += 1;
                },
            )
            .unwrap();
        assert!(observed > 0);
        let excluded = synthetic_ohlcv_panel(39, 1, &["close"], |_, r, _| 100.0 + (r as f64) * 0.5);
        let empty = Participation {
            members: vec![std::collections::BTreeSet::new(); 39],
            min_count: 0,
            fingerprint: "synthetic-terminal-empty-v1".to_string(),
        };
        let empty_expression = if reverse {
            "neg(1d:close*1e308)"
        } else {
            "1d:close*1e308"
        };
        let request = PreparedEvalRequest::new(
            FactorId::new(9_138),
            crate::parse_checked_program(empty_expression, &operators).unwrap(),
            vec![ExprInput::panel(excluded)],
            "CN".into(),
            None,
            Some(empty),
            &operators,
        )
        .unwrap();
        let empty_value = engine.evaluate_batch(&request).unwrap();
        assert!(empty_value.values().iter().all(|value| value.is_nan()));
        assert!(
            empty_value
                .missing()
                .iter()
                .all(|reason| *reason == Some(MissingReason::NotInUniverse))
        );
    }

    #[test]
    fn expr_scalar_cache_slots_largest_library_expression_synthetic() {
        let asset: serde_json::Value =
            serde_json::from_str(include_str!("../../../assets/factor_library/daily-v1.json"))
                .unwrap();
        let definition = asset["sources"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|source| source["definitions"].as_array().unwrap())
            .find(|definition| definition["name"] == "technical.imxd_60:root")
            .unwrap();
        let registry = OperatorRegistry::platform();
        let expression =
            crate::parse_checked_program(definition["expression"].as_str().unwrap(), &registry)
                .unwrap();
        let slots = scalar_cache_slots(&expression).unwrap();
        // Explicit synthetic 80-session × 2-instrument high/low panel (exceeds 60-day warmup).
        let panel = synthetic_ohlcv_panel(80, 2, &["high", "low"], |field, r, c| {
            let mid = 15.0 + (c as f64) * 5.0 + (r as f64) * 0.07 + ((r * 3 + c) % 7) as f64 * 0.15;
            if field == "high" {
                mid + 0.4
            } else {
                mid - 0.4
            }
        });
        let request = PreparedEvalRequest::new(
            FactorId::new(9_002),
            expression,
            vec![ExprInput::panel(panel)],
            "CN".into(),
            None,
            None,
            &registry,
        )
        .unwrap();
        let engine = EvalEngine::new(&registry);
        let ctx = EvalEngine::bind(&request).unwrap();
        let mut observed_slots = 0;
        let new = engine
            .eval_expression_with_cache::<true>(
                request.expression.normalized(),
                &ctx,
                |_, cache| {
                    observed_slots = observed_slots.max(cache.len());
                },
            )
            .unwrap();
        assert_eq!(slots, observed_slots);
        let old = engine
            .eval_expression_with_cache::<false>(request.expression.normalized(), &ctx, |_, _| {})
            .unwrap();
        let (EvalResult::Scalar(old), EvalResult::Scalar(new)) = (old, new) else {
            panic!("retained daily factor must be scalar");
        };
        assert!(
            new.iter().any(|value| value.is_finite()),
            "synthetic observations after warmup"
        );
        assert_eq!(new.mapv(f64::to_bits), old.mapv(f64::to_bits));
    }

    #[test]
    fn expr_cache_last_consumer_preserves_values_and_reduces_live_matrices() {
        let registry = OperatorRegistry::platform();
        let engine = EvalEngine::new(&registry);
        let panel = synthetic_close_panel();
        let deep = format!("{}1d:close{}", "neg(neg(".repeat(64), "))".repeat(64));
        let sources = [
            "a=ts_mean(1d:close,2); a+a",
            "a=ts_mean(1d:close,2); b=a+a; c=neg(b); c+a",
            "unused=1d:close*1e308; 1d:close",
            "a=ts_mean(1d:close,2); if(gt(a,0),a,neg(a))",
            "a=vec(left)+vec(right); vec_mean(a)+vec_std(a)",
            deep.as_str(),
            "(1d:close*1e308)+1d:close",
            "if(gt(1d:close,0),1d:close,1d:close*1e308)",
            "a=1d:close*1e308; abs(1d:close)+a",
            "a=1d:close*1e308; a+abs(1d:close)",
        ];
        for (case, source) in sources.iter().enumerate() {
            let expression = crate::parse_checked_program(source, &registry)
                .unwrap_or_else(|error| panic!("case {case}: {error:?}"));
            let mut inputs = vec![ExprInput::panel(panel.clone())];
            inputs.extend(synthetic_vector_inputs(&panel));
            let request = PreparedEvalRequest::new(
                FactorId::new(9_001),
                expression,
                inputs,
                "CN".into(),
                None,
                None,
                &registry,
            )
            .expect("admitted genuine-input request");
            let ctx = EvalEngine::bind(&request).expect("bind genuine Data inputs");
            let run = |release| {
                let mut dispatch = Vec::new();
                let mut trace = Vec::new();
                let mut peak_scalar_cache_bytes = 0;
                let mut peak_cache_slots = 0;
                let observe = |node: &Expr, cache: &HashMap<*const Expr, EvalResult>| {
                    peak_cache_slots = peak_cache_slots.max(cache.len());
                    dispatch.push(node as *const Expr);
                    trace.push(match node {
                        Expr::Column(_) => "column".to_string(),
                        Expr::Literal(_) => "literal".to_string(),
                        Expr::Unary { op, .. } | Expr::Binary { op, .. } => op.clone(),
                        Expr::Call { name, .. } => name.clone(),
                        Expr::Let { .. } => "let".to_string(),
                        Expr::Conditional { .. } => "conditional".to_string(),
                        _ => "structural".to_string(),
                    });
                    let mut allocations = HashSet::new();
                    let bytes = cache
                        .values()
                        .filter_map(|value| match value {
                            EvalResult::Scalar(matrix)
                                if allocations.insert(Arc::as_ptr(matrix)) =>
                            {
                                Some(matrix.len() * std::mem::size_of::<f64>())
                            }
                            _ => None,
                        })
                        .sum::<usize>();
                    peak_scalar_cache_bytes = peak_scalar_cache_bytes.max(bytes);
                };
                let result = if release {
                    engine.eval_expression_with_cache::<true>(
                        request.expression.normalized(),
                        &ctx,
                        observe,
                    )
                } else {
                    engine.eval_expression_with_cache::<false>(
                        request.expression.normalized(),
                        &ctx,
                        observe,
                    )
                };
                let value = result.and_then(|result| match result {
                    EvalResult::Scalar(matrix) => EvalEngine::build_factor_value(
                        &request,
                        &ctx,
                        Arc::try_unwrap(matrix).unwrap_or_else(|matrix| (*matrix).clone()),
                    ),
                    EvalResult::Vector(_) => panic!("test expressions have scalar roots"),
                });
                (
                    value,
                    dispatch,
                    trace,
                    peak_scalar_cache_bytes,
                    peak_cache_slots,
                )
            };
            let (old, old_dispatch, old_trace, old_peak, _) = run(false);
            let (new, new_dispatch, new_trace, new_peak, new_slots) = run(true);
            if case == 4 {
                assert!(scalar_cache_slots(&request.expression).is_err());
            } else {
                let slots = scalar_cache_slots(&request.expression).unwrap();
                if new.is_ok() {
                    assert_eq!(slots, new_slots, "case {case}: exact cache ownership");
                } else {
                    assert!(slots >= new_slots, "case {case}: failing prefix bound");
                }
                assert!(new_peak <= slots * panel.dates().len() * panel.instruments().len() * 8);
            }
            assert_eq!(new_dispatch, old_dispatch, "case {case}: dispatch order");
            assert_eq!(new_trace, old_trace);
            // Independent A-17 order anchors: these expected traces do not
            // derive their order from the shared traversal helper. Failure
            // stops before the failing log node's successful-exit callback.
            let expected: Option<&[&str]> = match case {
                0 => Some(&["column", "literal", "ts_mean", "add", "let"]),
                2 => Some(&["column", "let"]),
                6 | 9 => Some(&["column", "literal"]),
                8 => Some(&["column", "abs", "column", "literal"]),
                _ => None,
            };
            if let Some(expected) = expected {
                assert_eq!(new_trace, expected, "case {case}: frozen demand order");
            }
            assert_eq!(
                new_dispatch.iter().collect::<HashSet<_>>().len(),
                new_dispatch.len(),
                "case {case}: each demanded node is evaluated once"
            );
            match (old, new) {
                (Ok(old), Ok(new)) => {
                    assert!(case < 6, "expected numerical error in case {case}");
                    assert_eq!(
                        new.values().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        old.values().iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "case {case}: exact output bits"
                    );
                    assert_eq!(new.missing(), old.missing());
                    assert_eq!(new.dates(), old.dates());
                    assert_eq!(new.instruments(), old.instruments());
                    assert_eq!(new.input_version(), old.input_version());
                    assert_eq!(new.instance_fingerprint(), old.instance_fingerprint());
                }
                (Err(old), Err(new)) => {
                    assert!(case >= 6, "unexpected error in case {case}: {new:?}");
                    assert_eq!(format!("{new:?}"), format!("{old:?}"));
                }
                (old, new) => panic!("case {case}: policy mismatch: {old:?} vs {new:?}"),
            }
            if case == 5 {
                let plane_bytes =
                    panel.dates().len() * panel.instruments().len() * std::mem::size_of::<f64>();
                assert_eq!(old_peak, 129 * plane_bytes);
                assert_eq!(new_peak, 2 * plane_bytes);
                println!(
                    "genuine close double-negation chain: old scalar cache={old_peak} bytes, new={new_peak} bytes; excludes kernel/input/codec allocations"
                );
            }
        }
    }

    #[derive(Default)]
    struct WireWriteProbe {
        bytes: u64,
        largest_write: usize,
        digest: Sha256Sink,
    }

    impl Write for WireWriteProbe {
        fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
            self.bytes = self
                .bytes
                .checked_add(buffer.len() as u64)
                .ok_or_else(|| io::Error::other("test PanelWire length overflow"))?;
            self.largest_write = self.largest_write.max(buffer.len());
            self.digest.write_all(buffer)?;
            Ok(buffer.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn factor_panel_wire_stream_is_byte_exact_and_scalar_bounded() {
        let panel = synthetic_close_panel();
        let legacy =
            serde_json::to_vec(&panel.core().to_wire()).expect("legacy canonical PanelWire bytes");
        let mut probe = WireWriteProbe::default();
        panel
            .core()
            .write_canonical_wire(&mut probe)
            .expect("stream canonical PanelWire");
        assert_eq!(probe.bytes, legacy.len() as u64);
        assert_eq!(
            Sha256Hex::<()>::from_bytes(probe.digest.finish().1).into_inner(),
            crate::error::sha256_hex(&legacy)
        );
        assert!(
            probe.largest_write <= PanelCore::CANONICAL_WIRE_MAX_WRITE_BYTES,
            "canonical streaming emitted a dense buffered write of {} bytes",
            probe.largest_write
        );
    }

    #[test]
    fn factor_instance_streaming_fingerprint_matches_legacy_encoding() {
        let panel = synthetic_close_panel();
        let id = FactorId::new(9_001);
        let expression = Expr::Column("1d:close".to_string());
        let version = FactorVersion {
            seq: 1,
            reason: RevisionReason::Initial,
            supersedes: None,
        };
        let panel_digest = fast_panel_core_digest(panel.core());
        let mut manual = Sha256Sink::new();
        hash_len_prefixed(&mut manual, b"factor-instance.v2").unwrap();
        manual.write_all(&id.as_u64().to_be_bytes()).unwrap();
        hash_len_prefixed(&mut manual, expression.canonical().as_bytes()).unwrap();
        hash_len_prefixed(&mut manual, b"CN").unwrap();
        hash_factor_version(&mut manual, &version).unwrap();
        hash_len_prefixed(&mut manual, panel.version().fingerprint().as_bytes()).unwrap();
        manual.write_all(&panel_digest).unwrap();
        let expected = Sha256Hex::<()>::from_bytes(manual.finish().1).into_inner();
        let actual = factor_instance_fingerprint(
            &id,
            &expression,
            "CN",
            &version,
            panel.version(),
            panel.core(),
        )
        .expect("streaming factor fingerprint");
        assert_eq!(
            actual, expected,
            "streaming bytes differ from factor-instance.v2 encoding"
        );
    }

    #[test]
    fn factor_instance_fixed_synthetic_preimage_preserves_encoding() {
        // Explicit synthetic panel verifying exact preimage segment layout of factor-instance.v2.
        let panel = synthetic_close_panel();
        let panel_digest = fast_panel_core_digest(panel.core());
        let prefixed = |bytes: &[u8]| {
            let mut value = (bytes.len() as u64).to_be_bytes().to_vec();
            value.extend_from_slice(bytes);
            value
        };
        let segments = [
            prefixed(b"factor-instance.v2"),
            9001u64.to_be_bytes().to_vec(),
            prefixed(b"col(1d:close)"),
            prefixed(b"CN"),
            1u64.to_be_bytes().to_vec(),
            vec![0],
            vec![0],
            prefixed(panel.version().fingerprint().as_bytes()),
            panel_digest.to_vec(),
        ];
        let preimage = segments.concat();
        let expected = crate::error::sha256_hex(&preimage);
        let version = FactorVersion {
            seq: 1,
            reason: RevisionReason::Initial,
            supersedes: None,
        };
        let expression = Expr::Column("1d:close".to_string());
        assert_eq!(expression.canonical(), "col(1d:close)");
        let actual = factor_instance_fingerprint(
            &FactorId::new(9001),
            &expression,
            "CN",
            &version,
            panel.version(),
            panel.core(),
        )
        .unwrap();
        assert_eq!(actual, expected);
    }

    fn synthetic_vector_inputs(panel: &Panel) -> Vec<ExprInput> {
        let close = panel
            .field_values(&FieldName::new("close"))
            .expect("synthetic close field");
        let close_missing = panel
            .field_missing(&FieldName::new("close"))
            .expect("synthetic close missing plane");
        let row_count = panel.dates().len();
        let instrument_count = panel.instruments().len();
        let window = DateRange::new(
            alfars_core::time::Date::from_days(panel.dates()[0].days() as u32),
            alfars_core::time::Date::from_days(panel.dates()[row_count - 1].days() as u32),
        )
        .expect("ordered synthetic panel dates");

        panel
            .instruments()
            .iter()
            .enumerate()
            .map(|(instrument_offset, instrument)| {
                let version = panel
                    .version()
                    .inputs()
                    .iter()
                    .find(|input| input.instrument() == *instrument)
                    .expect("synthetic panel lineage covers every instrument")
                    .version()
                    .clone();
                let values = (0..row_count)
                    .map(|row| {
                        let value = close[row * instrument_count + instrument_offset];
                        vec![value, value]
                    })
                    .collect::<Vec<_>>();
                let missing = (0..row_count)
                    .map(|row| close_missing[row * instrument_count + instrument_offset].clone())
                    .collect::<Vec<_>>();
                ExprInput::Vector(VectorSlice {
                    dataset: version.dataset,
                    window,
                    rows: panel.dates().to_vec(),
                    columns: vec![
                        alfars_data::VectorField {
                            name: FieldName::new("left"),
                            dim: 2,
                            values: values.clone(),
                            missing: missing.clone(),
                        },
                        alfars_data::VectorField {
                            name: FieldName::new("right"),
                            dim: 2,
                            values,
                            missing,
                        },
                    ],
                    marks: Vec::new(),
                    version,
                })
            })
            .collect()
    }

    #[test]
    fn expr_preparation_rejects_unavailable_structural_capabilities_before_binding() {
        let registry = OperatorRegistry::platform();
        for (source, expected) in [
            (
                "align(1m:close, down_last, 1d)",
                "Align evaluation requires S1 CalendarSemantics (lane1); seam pending",
            ),
            (
                "group_by(1d:close, industry)",
                "GroupBy evaluation requires data grouping adapter; seam pending",
            ),
        ] {
            let expression = crate::parse_checked_expression(source, &registry)
                .expect("language-valid unavailable expression");
            assert!(matches!(
                PreparedEvalRequest::new(
                    FactorId::new(9_010),
                    expression,
                    Vec::new(),
                    "CN".to_string(),
                    None,
                    None,
                    &registry,
                ),
                Err(FactorError::ContractViolation { detail }) if detail == expected
            ));
        }

        let non_daily =
            crate::parse_checked_expression("1m:close", &registry).expect("valid language");
        assert!(matches!(
            PreparedEvalRequest::new(
                FactorId::new(9_011),
                non_daily,
                Vec::new(),
                "CN".to_string(),
                None,
                None,
                &registry,
            ),
            Err(FactorError::FrequencyGuardrail {
                from: Frequency::M1,
                to: Frequency::D1,
            })
        ));

        let projected =
            crate::parse_checked_expression("1d:close", &registry).expect("valid language");
        let day = alfars_core::time::Date::from_civil(2024, 6, 12).expect("valid date");
        assert!(matches!(
            PreparedEvalRequest::new(
                FactorId::new(9_012),
                projected,
                Vec::new(),
                "CN".to_string(),
                DateRange::new(day, day),
                None,
                &registry,
            ),
            Err(FactorError::ContractViolation { detail })
                if detail.contains("Data-owned projected PanelVersion")
        ));
    }

    #[test]
    fn expr_binding_proves_the_checked_input_closure_before_evaluation() {
        let registry = OperatorRegistry::platform();
        let engine = EvalEngine::new(&registry);
        let panel = synthetic_close_panel();

        let missing_scalar = crate::parse_checked_expression("1d:not_bound", &registry)
            .expect("language-valid scalar field reference");
        assert!(matches!(
            engine.evaluate_batch(&prepared_request(
                missing_scalar,
                vec![ExprInput::panel(panel.clone())],
                &registry,
            )),
            Err(FactorError::Lookup { key, .. })
                if key == "scalar field 'not_bound' not in inputs"
        ));

        let missing_vector = crate::parse_checked_expression("vec_mean(vec(not_bound))", &registry)
            .expect("language-valid vector field reference");
        assert!(matches!(
            engine.evaluate_batch(&prepared_request(
                missing_vector,
                vec![ExprInput::panel(panel)],
                &registry,
            )),
            Err(FactorError::Lookup { key, .. })
                if key == "vector field 'not_bound' not in inputs"
        ));
    }

    fn assert_malformed_vector_rejected(
        panel: &Panel,
        mutate: impl FnOnce(&mut alfars_data::VectorField),
    ) {
        let registry = OperatorRegistry::platform();
        let engine = EvalEngine::new(&registry);
        let expression = crate::parse_checked_expression("vec_mean(vec(left))", &registry)
            .expect("valid vector reduction");
        let mut vector_inputs = synthetic_vector_inputs(panel);
        let ExprInput::Vector(first_slice) = &mut vector_inputs[0] else {
            unreachable!("synthetic_vector_inputs produces Vector inputs")
        };
        let field = first_slice
            .columns
            .iter_mut()
            .find(|field| field.name.as_str() == "left")
            .expect("left vector field");
        mutate(field);
        let mut inputs = vec![ExprInput::panel(panel.clone())];
        inputs.extend(vector_inputs);
        match engine.evaluate_batch(&prepared_request(expression, inputs, &registry)) {
            Err(FactorError::ContractViolation { detail }) => {
                assert!(detail.contains("vector field 'left' shape"), "{detail}");
            }
            other => panic!("malformed VectorSlice must fail closed, got {other:?}"),
        }
    }

    #[test]
    fn participation_contract_rejects_off_axis_empty_identity_and_impossible_floor() {
        let registry = OperatorRegistry::platform();
        let engine = EvalEngine::new(&registry);
        let panel = synthetic_close_panel();
        let expression = crate::parse_checked_expression("cs_rank(1d:close)", &registry)
            .expect("valid cross-sectional expression");
        let members = (0..panel.dates().len())
            .map(|_| panel.instruments().iter().copied().collect())
            .collect::<Vec<std::collections::BTreeSet<_>>>();

        let mut off_axis = members.clone();
        off_axis[0].insert(InstrumentId::new(u64::MAX));
        for participation in [
            Participation {
                members: off_axis,
                min_count: 0,
                fingerprint: "synthetic-mask-negative-case".to_string(),
            },
            Participation {
                members: members.clone(),
                min_count: 0,
                fingerprint: String::new(),
            },
            Participation {
                members,
                min_count: panel.instruments().len() + 1,
                fingerprint: "synthetic-mask-negative-case".to_string(),
            },
        ] {
            let request = PreparedEvalRequest::new(
                FactorId::new(9_001),
                expression.clone(),
                vec![ExprInput::panel(panel.clone())],
                "CN".to_string(),
                None,
                Some(participation),
                &registry,
            )
            .expect("prepared participation request");
            let error = engine
                .evaluate_batch(&request)
                .expect_err("invalid participation contract must fail before evaluation");
            assert!(matches!(error, FactorError::ContractViolation { .. }));
        }
    }

    #[test]
    fn expr_literal_parameter_domains_are_fail_closed() {
        assert_eq!(
            positive_window(
                &[Arc::new(Expr::Literal(Literal::Integer(3)))],
                0,
                "ts_mean",
            )
            .expect("valid window"),
            3
        );
        for invalid in [
            Arc::new(Expr::Literal(Literal::Integer(0))),
            Arc::new(Expr::Literal(Literal::Integer(-1))),
            Arc::new(Expr::Literal(Literal::Float(1.5))),
            Arc::new(Expr::Literal(Literal::Float(f64::NAN))),
        ] {
            assert!(matches!(
                positive_window(&[invalid], 0, "ts_mean"),
                Err(FactorError::ContractViolation { .. })
            ));
        }
        assert!(matches!(
            quantile_parameter(
                &[Arc::new(Expr::Literal(Literal::Float(1.1)))],
                0,
                "ts_quantile",
            ),
            Err(FactorError::ContractViolation { .. })
        ));
        assert!(matches!(
            nonnegative_parameter(
                &[Arc::new(Expr::Literal(Literal::Float(-0.1)))],
                0,
                "cs_winsor",
            ),
            Err(FactorError::ContractViolation { .. })
        ));
        let ratio = Expr::Binary {
            left: Arc::new(Expr::Literal(Literal::Integer(2))),
            op: "div".to_string(),
            right: Arc::new(Expr::Literal(Literal::Integer(11))),
        };
        assert_eq!(numeric_parameter_value(&ratio), Some(2.0 / 11.0));
    }

    #[test]
    fn expr_non_daily_leaf_is_rejected_before_binding() {
        assert!(matches!(
            ensure_daily_leaves(&Expr::Column("1m:close".to_string())),
            Err(FactorError::FrequencyGuardrail {
                from: Frequency::M1,
                to: Frequency::D1
            })
        ));
        ensure_daily_leaves(&Expr::Column("1d:close".to_string()))
            .expect("daily leaf is supported");
    }

    #[test]
    fn q1_leaf_frequency_gate_binds_to_the_panel_frequency() {
        let operators = OperatorRegistry::platform();
        let q1 = crate::parse_checked_expression(
            "1q:total_assets / 1q:total_hldr_eqy_exc_min_int",
            &operators,
        )
        .expect("pure-Q1 expression checks");
        assert_eq!(q1.root_frequency(), Frequency::Q1);
        // CR-201 §3.3: construction admits a pure-Q1 checked expression and
        // keeps the pre-CR-201 D1 gate for every other expression.
        ensure_constructible_leaves(&q1).expect("pure-Q1 admitted at construction");
        ensure_leaf_frequencies(q1.normalized(), Frequency::Q1).expect("Q1 leaves bind a Q1 panel");
        assert!(matches!(
            ensure_leaf_frequencies(q1.normalized(), Frequency::D1),
            Err(FactorError::FrequencyGuardrail {
                from: Frequency::Q1,
                to: Frequency::D1
            })
        ));

        // A bare field carries D1 frequency: it binds D1 and is rejected on a
        // Q1 panel (never silently re-read as a Q1 field).
        let daily = crate::parse_checked_expression("close + 1e-12", &operators)
            .expect("bare-name D1 expression checks");
        assert_eq!(daily.root_frequency(), Frequency::D1);
        ensure_constructible_leaves(&daily).expect("D1 construction gate unchanged");
        ensure_leaf_frequencies(daily.normalized(), Frequency::D1)
            .expect("D1 leaves bind a D1 panel");
        assert!(matches!(
            ensure_leaf_frequencies(daily.normalized(), Frequency::Q1),
            Err(FactorError::FrequencyGuardrail {
                from: Frequency::D1,
                to: Frequency::Q1
            })
        ));

        // Other frequency families are guardrails on every panel, including a
        // hand-built mixed Q1/D1 tree the checked parser already rejects.
        let monthly = Expr::Column("1m:close".to_string());
        assert!(matches!(
            ensure_leaf_frequencies(&monthly, Frequency::Q1),
            Err(FactorError::FrequencyGuardrail {
                from: Frequency::M1,
                to: Frequency::Q1
            })
        ));
        assert!(matches!(
            ensure_daily_leaves(&monthly),
            Err(FactorError::FrequencyGuardrail {
                from: Frequency::M1,
                to: Frequency::D1
            })
        ));
        let mixed = Expr::Binary {
            left: Arc::new(Expr::Column("1q:total_assets".to_string())),
            op: "div".to_string(),
            right: Arc::new(Expr::Column("1d:close".to_string())),
        };
        assert!(matches!(
            ensure_leaf_frequencies(&mixed, Frequency::Q1),
            Err(FactorError::FrequencyGuardrail {
                from: Frequency::D1,
                to: Frequency::Q1
            })
        ));

        // A pure-Q1 literal-only operand does not decide the grid; the
        // expression below is still Q1 through its Q1 leaf (CR-201 §3.8).
        let with_literal = crate::parse_checked_expression(
            "abs(ts_delay(1q:total_assets, 4)) + 1e-12",
            &operators,
        )
        .expect("Q1 expression with a neutral literal checks");
        ensure_constructible_leaves(&with_literal).expect("Q1 construction admitted");
        ensure_leaf_frequencies(with_literal.normalized(), Frequency::Q1)
            .expect("neutral literal leaves the panel-bound gate satisfied");
    }

    #[test]
    fn expr_window_request_fails_before_binding_or_evaluation() {
        let registry = OperatorRegistry::platform();
        let date = alfars_core::time::Date::from_civil(2024, 6, 12).expect("valid date");
        let expression = crate::parse_checked_expression("1d:not_bound", &registry)
            .expect("valid scalar expression");

        match PreparedEvalRequest::new(
            FactorId::new(9_001),
            expression,
            Vec::new(),
            "CN".to_string(),
            DateRange::new(date, date),
            None,
            &registry,
        ) {
            Err(FactorError::ContractViolation { detail }) => {
                assert!(detail.contains("Data-owned projected PanelVersion"));
                assert!(!detail.contains("requires exactly one scalar data Panel"));
            }
            other => panic!("windowed evaluator request must fail closed, got {other:?}"),
        }
    }

    #[test]
    fn expr_malformed_vector_slice_shapes_are_typed_errors_without_panics() {
        let panel = synthetic_close_panel();

        assert_malformed_vector_rejected(&panel, |field| {
            field.values.pop();
        });
        assert_malformed_vector_rejected(&panel, |field| {
            field.values.push(field.values[0].clone());
        });
        assert_malformed_vector_rejected(&panel, |field| {
            field.missing.pop();
        });
        assert_malformed_vector_rejected(&panel, |field| {
            field.values[0].pop();
        });
    }

    #[test]
    fn expr_vector_field_dimension_must_match_across_instrument_slices() {
        let registry = OperatorRegistry::platform();
        let engine = EvalEngine::new(&registry);
        let expression = crate::parse_checked_expression("vec_mean(vec(left))", &registry)
            .expect("valid vector reduction");
        let panel = synthetic_close_panel();
        let mut vector_inputs = synthetic_vector_inputs(&panel);
        assert!(
            vector_inputs.len() >= 2,
            "synthetic fixture has two instruments"
        );
        let ExprInput::Vector(second_slice) = &mut vector_inputs[1] else {
            unreachable!("synthetic_vector_inputs produces Vector inputs")
        };
        let field = second_slice
            .columns
            .iter_mut()
            .find(|field| field.name.as_str() == "left")
            .expect("left vector field");
        field.dim += 1;
        for row in &mut field.values {
            row.push(row[0]);
        }

        let mut inputs = vec![ExprInput::panel(panel)];
        inputs.extend(vector_inputs);
        match PreparedEvalRequest::new(
            FactorId::new(9_001),
            expression,
            inputs,
            "CN".to_string(),
            None,
            None,
            &registry,
        )
        .and_then(|request| engine.evaluate_batch(&request))
        {
            Err(FactorError::ContractViolation { detail }) => {
                assert!(
                    detail.contains("vector field 'left' declared dimension 3 in slice 1"),
                    "{detail}"
                );
                assert!(
                    detail.contains("expected 2 across all instrument slices"),
                    "{detail}"
                );
            }
            other => panic!("cross-slice vector dim mismatch must fail closed, got {other:?}"),
        }
    }

    #[test]
    fn expr_vector_missing_reason_fails_before_lossy_numeric_evaluation() {
        let registry = OperatorRegistry::platform();
        let engine = EvalEngine::new(&registry);
        let expression = crate::parse_checked_expression("vec_mean(vec(left))", &registry)
            .expect("valid vector reduction");
        let panel = synthetic_close_panel();

        for reason in [MissingReason::NotTradable, MissingReason::NotInUniverse] {
            let mut vector_inputs = synthetic_vector_inputs(&panel);
            let ExprInput::Vector(first_slice) = &mut vector_inputs[0] else {
                unreachable!("synthetic_vector_inputs produces Vector inputs")
            };
            let field = first_slice
                .columns
                .iter_mut()
                .find(|field| field.name.as_str() == "left")
                .expect("left vector field");
            field.missing[0] = Some(reason.clone());

            let mut inputs = vec![ExprInput::panel(panel.clone())];
            inputs.extend(vector_inputs);
            match engine.evaluate_batch(&prepared_request(expression.clone(), inputs, &registry)) {
                Err(FactorError::ContractViolation { detail }) => {
                    assert!(
                        detail.contains(&format!("MissingReason::{reason:?}")),
                        "{detail}"
                    );
                    assert!(
                        detail.contains("no reason-preserving output carrier"),
                        "{detail}"
                    );
                }
                other => panic!(
                    "vector MissingReason must not degrade into generic NaN missing, got {other:?}"
                ),
            }
        }
    }

    #[test]
    fn expr_scalar_missing_reason_carrier_boundary_is_exact() {
        assert_eq!(
            first_non_generic_missing_reason(&[None, Some(MissingReason::Missing), None,]),
            None,
            "generic Missing remains executable"
        );

        for reason in [
            MissingReason::NotTradable,
            MissingReason::Zero,
            MissingReason::NotInUniverse,
        ] {
            let reasons = [None, Some(reason.clone())];
            let (offset, found) = first_non_generic_missing_reason(&reasons)
                .expect("source-specific reason must be detected");
            assert_eq!(offset, 1);
            assert_eq!(found, &reason);
        }
    }

    #[test]
    fn expr_scalar_missing_reason_check_visits_only_referenced_fields() {
        let expression = Expr::Binary {
            left: std::sync::Arc::new(Expr::Column("1d:close".to_string())),
            op: "add".to_string(),
            right: std::sync::Arc::new(Expr::Literal(Literal::Integer(1))),
        };
        let mut fields = std::collections::BTreeSet::new();
        collect_referenced_scalar_fields(&expression, &mut fields);

        assert_eq!(fields.into_iter().collect::<Vec<_>>(), vec!["close"]);
    }

    #[test]
    fn expr_request_market_must_match_panel_calendar_market() {
        let registry = OperatorRegistry::platform();
        let engine = EvalEngine::new(&registry);
        let panel = synthetic_close_panel();
        assert_eq!(panel.version().calendar().market(), "CN");
        let expression = crate::parse_checked_expression("1d:close", &registry)
            .expect("valid daily close expression");
        let request = PreparedEvalRequest::new(
            FactorId::new(9_001),
            expression,
            vec![ExprInput::panel(panel)],
            "US".to_string(),
            None,
            None,
            &registry,
        )
        .expect("prepared request constructs before market binding");

        match engine.evaluate_batch(&request) {
            Err(FactorError::ContractViolation { detail }) => {
                assert!(detail.contains("EvalRequest market \"US\""), "{detail}");
                assert!(
                    detail.contains("PanelVersion calendar market \"CN\""),
                    "{detail}"
                );
            }
            other => panic!("cross-market evaluator binding must fail closed, got {other:?}"),
        }
    }

    #[test]
    fn expr_vector_elementwise_call_and_infix_forms_evaluate_identically() {
        let registry = OperatorRegistry::platform();
        let engine = EvalEngine::new(&registry);
        let call =
            crate::parse_checked_expression("vec_mean(add(vec(left), vec(right)))", &registry)
                .expect("valid elementwise call form");
        let infix = crate::parse_checked_expression("vec_mean(vec(left) + vec(right))", &registry)
            .expect("valid elementwise infix form");
        assert_eq!(
            call.normalized(),
            infix.normalized(),
            "the parser must lower both spellings identically"
        );

        let panel = synthetic_close_panel();
        let mut inputs = vec![ExprInput::panel(panel.clone())];
        inputs.extend(synthetic_vector_inputs(&panel));
        let call_value = engine
            .evaluate_batch(&prepared_request(call, inputs.clone(), &registry))
            .expect("lowered vector call evaluates");
        let infix_value = engine
            .evaluate_batch(&prepared_request(infix, inputs, &registry))
            .expect("vector infix evaluates");
        assert_eq!(call_value.values(), infix_value.values());
        assert_eq!(call_value.missing(), infix_value.missing());
        assert!(call_value.values().iter().any(|value| value.is_finite()));
    }

    #[test]
    fn expr_registered_operator_without_kernel_is_contract_violation() {
        let mut registry = OperatorRegistry::platform();
        let mut custom_unary = registry
            .resolve("abs")
            .expect("platform abs contract")
            .clone();
        custom_unary.id =
            super::super::operator::OperatorId::from_name_for_tests("custom_eval_unary");
        custom_unary.aliases.clear();
        registry
            .register(custom_unary)
            .expect("valid custom unary contract");
        let mut custom_binary = registry
            .resolve("add")
            .expect("platform add contract")
            .clone();
        custom_binary.id =
            super::super::operator::OperatorId::from_name_for_tests("custom_eval_binary");
        custom_binary.aliases.clear();
        registry
            .register(custom_binary)
            .expect("valid custom binary contract");
        let panel = synthetic_close_panel();
        let registered = [
            Expr::Call {
                name: "custom_eval_unary".to_string(),
                args: vec![Arc::new(Expr::Column("1d:close".to_string()))],
            },
            Expr::Call {
                name: "custom_eval_binary".to_string(),
                args: vec![
                    Arc::new(Expr::Column("1d:close".to_string())),
                    Arc::new(Expr::Literal(Literal::Integer(1))),
                ],
            },
        ];
        for expression in registered {
            let operator = match &expression {
                Expr::Call { name, .. } => name.clone(),
                _ => unreachable!("custom registrations use call syntax"),
            };
            let checked = registry
                .check_expr(expression)
                .expect("custom declared operator checks structurally");
            match PreparedEvalRequest::new(
                FactorId::new(9_001),
                checked,
                vec![ExprInput::panel(panel.clone())],
                "CN".to_string(),
                None,
                None,
                &registry,
            ) {
                Err(FactorError::ContractViolation { detail }) => {
                    assert_eq!(
                        detail,
                        format!(
                            "operator '{operator}' is declared-only: external custom operators have no platform executable-kernel token"
                        )
                    );
                }
                other => panic!("registered-but-unimplemented operator got {other:?}"),
            }
        }

        for expression in [
            Expr::Unary {
                op: "unknown_eval_unary".to_string(),
                expr: Arc::new(Expr::Column("1d:close".to_string())),
            },
            Expr::Binary {
                left: Arc::new(Expr::Column("1d:close".to_string())),
                op: "unknown_eval_binary".to_string(),
                right: Arc::new(Expr::Literal(Literal::Integer(1))),
            },
        ] {
            assert!(matches!(
                registry.check_expr(expression),
                Err(FactorError::UnknownOperator { .. })
            ));
        }
    }

    #[test]
    fn expr_neighbor_input_hygiene_and_visibility_fail_closed() {
        let registry = OperatorRegistry::platform();
        let panel = synthetic_close_panel();
        let instruments = panel.instruments().to_vec();
        assert!(instruments.len() >= 2);
        let version = panel
            .version()
            .inputs()
            .first()
            .expect("synthetic panel has input lineage")
            .version()
            .clone();
        let at = panel.version().as_of();
        let view = |entries| NeighborView {
            at,
            entries,
            version: version.clone(),
        };
        let entry = |peer, weight| alfars_data::NeighborEntry { peer, weight };
        let valid = view(vec![
            (instruments[0], vec![entry(instruments[1], Some(1.0))]),
            (instruments[1], vec![entry(instruments[0], None)]),
        ]);
        assert!(matches!(
            validate_neighbor_view(&view(vec![
                (instruments[0], vec![entry(instruments[1], None)]),
                (instruments[0], vec![entry(instruments[1], None)]),
            ]), &instruments),
            Err(FactorError::ContractViolation { detail })
                if detail.contains("duplicate source owner")
        ));
        assert!(matches!(
            validate_neighbor_view(&view(vec![(
                instruments[0],
                vec![entry(instruments[1], None), entry(instruments[1], Some(2.0))],
            )]), &instruments),
            Err(FactorError::ContractViolation { detail }) if detail.contains("duplicate peer")
        ));
        assert!(matches!(
            validate_neighbor_view(&view(vec![(
                instruments[0],
                vec![entry(InstrumentId::new(u64::MAX), None)],
            )]), &instruments),
            Err(FactorError::ContractViolation { detail })
                if detail.contains("is not in the scalar Panel")
        ));
        assert!(matches!(
            validate_neighbor_view(&view(vec![(
                instruments[0],
                vec![entry(instruments[1], Some(f64::INFINITY))],
            )]), &instruments),
            Err(FactorError::Numerical { detail }) if detail.contains("non-finite weight")
        ));

        let expression =
            crate::parse_checked_expression("ts_mean(cs_neighbor_agg(1d:close), 2)", &registry)
                .expect("registered nested neighbor expression");
        let mut inputs = vec![ExprInput::panel(panel)];
        inputs.push(ExprInput::Neighbor(valid));
        assert!(matches!(
            PreparedEvalRequest::new(
                FactorId::new(9_001),
                expression,
                inputs,
                "CN".to_string(),
                None,
                None,
                &registry,
            ),
            Err(FactorError::ContractViolation { detail })
                if detail == "operator 'cs_neighbor_agg' is declared-only: DEBT-060 neighbor visibility/time ownership is not frozen"
        ));
    }

    #[test]
    fn expr_vector_recursive_numeric_helpers_check_shapes() {
        let registry = OperatorRegistry::platform();
        let a = vec![vec![vec![1.0, f64::NAN]]];
        let b = vec![vec![vec![2.0, 3.0]]];
        let added = vector_binary(&a, &b, "add", &registry).expect("same vector shape");
        assert_eq!(added[0][0][0], 3.0);
        assert!(added[0][0][1].is_nan());

        let negated = vector_unary(&added, "neg", &registry).expect("registered vector unary");
        assert_eq!(negated[0][0][0], -3.0);

        let condition = Array2::from_elem((1, 1), 0.0);
        let then_values = vec![vec![vec![1.0, 2.0]]];
        let else_values = vec![vec![vec![3.0, 4.0]]];
        let chosen = vector_conditional(condition.view(), &then_values, &else_values)
            .expect("same conditional branch shape");
        assert_eq!(chosen, vec![vec![vec![3.0, 4.0]]]);

        let short = vec![vec![vec![1.0]]];
        let long = vec![vec![vec![1.0, 2.0]]];
        assert!(matches!(
            vector_binary(&short, &long, "add", &registry),
            Err(FactorError::ContractViolation { .. })
        ));
    }

    #[test]
    fn cr202_eval_rolling_regression_dispatch_window_and_frequency() {
        let registry = OperatorRegistry::platform();
        let engine = EvalEngine::new(&registry);
        let panel = super::super::tests::regression_panel(vec![
            ("y", vec![vec![1.0, 2.0, 3.0, 4.0, 10.0, 7.0]]),
            ("x", vec![vec![2.0, 1.0, 4.0, 3.0, 5.0, 9.0]]),
        ]);
        for (source, window, golden) in [
            ("ts_regresi(1d:y,1d:x,5)", 5usize, "0xbff6a2e8ba2e8ba3"),
            ("ts_regresi(1d:y,1d:x,3)", 3, "0xbff1249249249249"),
        ] {
            let checked = crate::parse_checked_expression(source, &registry).unwrap();
            assert_eq!(checked.root_frequency(), Frequency::D1);
            assert_eq!(
                max_ts_window(checked.normalized()),
                Some(window),
                "{source} window position"
            );
            let partition = ScalarPartition::new(&checked, &registry, 1, false)
                .expect("rolling regression has a scalar partition rule")
                .with_blocks(2, 1);
            let request = PreparedEvalRequest::new(
                FactorId::new(9_501),
                checked,
                vec![ExprInput::panel(panel.clone())],
                "CN".into(),
                None,
                None,
                &registry,
            )
            .unwrap();
            let whole = engine.evaluate_batch(&request).unwrap();
            let expected = u64::from_str_radix(golden.trim_start_matches("0x"), 16).unwrap();
            assert_eq!(whole.values()[5].to_bits(), expected, "{source}");
            assert!(whole.values()[0].is_nan(), "{source}: startup Missing");
            assert_eq!(
                whole.values()[1].to_bits(),
                0.0f64.to_bits(),
                "{source}: 2-point exact fit"
            );
            let sliced = engine.evaluate_partitioned(&request, &partition).unwrap();
            assert_eq!(
                whole
                    .values()
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                sliced
                    .values()
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                "{source}: partitioned evaluation must match the batch"
            );
            assert_eq!(whole.missing(), sliced.missing());
        }
        // Frequency: a pure-Q1 rolling expression cannot bind to a daily Panel (CR-201).
        let q1 = crate::parse_checked_expression("ts_regresi(1q:y,1q:x,3)", &registry).unwrap();
        let q1_req = PreparedEvalRequest::new(
            FactorId::new(9_502),
            q1,
            vec![ExprInput::panel(panel)],
            "CN".into(),
            None,
            None,
            &registry,
        )
        .expect("pure-Q1 constructs before panel frequency binding");
        assert!(matches!(
            engine.evaluate_batch(&q1_req),
            Err(FactorError::FrequencyGuardrail {
                from: Frequency::Q1,
                to: Frequency::D1,
            })
        ));
    }

    #[test]
    fn cr202_eval_group_zscore_axis_participation_and_floor() {
        let registry = OperatorRegistry::platform();
        let engine = EvalEngine::new(&registry);
        let panel = super::super::tests::regression_panel(vec![
            ("key", vec![vec![1.0, 1.0], vec![1.0, 1.0], vec![1.0, 1.0]]),
            ("x", vec![vec![1.0, 1.0], vec![2.0, 2.0], vec![3.0, 3.0]]),
        ]);
        let checked =
            crate::parse_checked_expression("group_zscore(1d:x,1d:key)", &registry).unwrap();
        assert_eq!(checked.root_frequency(), Frequency::D1);
        let members = vec![
            [InstrumentId::new(1), InstrumentId::new(2)]
                .into_iter()
                .collect::<std::collections::BTreeSet<_>>(),
            [
                InstrumentId::new(1),
                InstrumentId::new(2),
                InstrumentId::new(3),
            ]
            .into_iter()
            .collect(),
        ];
        let participation = Participation {
            members: members.clone(),
            min_count: 2,
            fingerprint: "cr202-group".to_string(),
        };
        let partition = ScalarPartition::new(&checked, &registry, 1, false)
            .expect("group statistics have a scalar partition rule")
            .with_blocks(1, 1);
        let request = PreparedEvalRequest::new(
            FactorId::new(9_503),
            checked,
            vec![ExprInput::panel(panel)],
            "CN".into(),
            None,
            Some(participation),
            &registry,
        )
        .unwrap();
        let whole = engine.evaluate_batch(&request).unwrap();
        // Row 0: the third instrument is outside the participation set, so the
        // two-member group is z-scored with the sample std and the nonmember is
        // NotInUniverse. Row 1: the full three-member group gives -1/0/1.
        assert_eq!(whole.values()[0].to_bits(), 0xbfe6a09e667f3bcd);
        assert_eq!(whole.values()[1].to_bits(), 0x3fe6a09e667f3bcd);
        assert!(whole.values()[2].is_nan());
        assert_eq!(whole.values()[3].to_bits(), (-1.0f64).to_bits());
        assert_eq!(whole.values()[4].to_bits(), 0.0f64.to_bits());
        assert_eq!(whole.values()[5].to_bits(), 1.0f64.to_bits());
        assert_eq!(whole.missing()[2], Some(MissingReason::NotInUniverse));
        let sliced = engine.evaluate_partitioned(&request, &partition).unwrap();
        assert_eq!(
            whole
                .values()
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            sliced
                .values()
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
        // A floor above the day's valid member count fails closed.
        let checked =
            crate::parse_checked_expression("group_zscore(1d:x,1d:key)", &registry).unwrap();
        let floor = PreparedEvalRequest::new(
            FactorId::new(9_504),
            checked,
            vec![ExprInput::panel(super::super::tests::regression_panel(
                vec![
                    ("key", vec![vec![1.0, 1.0], vec![1.0, 1.0], vec![1.0, 1.0]]),
                    ("x", vec![vec![1.0, 1.0], vec![2.0, 2.0], vec![3.0, 3.0]]),
                ],
            ))],
            "CN".into(),
            None,
            Some(Participation {
                members,
                min_count: 3,
                fingerprint: "cr202-group-floor".to_string(),
            }),
            &registry,
        )
        .unwrap();
        assert!(matches!(
            engine.evaluate_batch(&floor),
            Err(FactorError::ContractViolation { detail })
                if detail.contains("participation floor")
        ));
    }

    #[test]
    fn cr202_eval_cs_regression_group_axis_and_participation() {
        let registry = OperatorRegistry::platform();
        let engine = EvalEngine::new(&registry);
        let y = [2.0, 1.0, 4.0, 3.0, 6.0, 5.0, 7.0, 3.0];
        let x1 = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let x2 = [2.0, 3.0, 1.0, 5.0, 4.0, 6.0, 3.0, 2.0];
        let grp = [1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0];
        let series = |values: &[f64]| values.iter().map(|value| vec![*value, *value]).collect();
        let panel = super::super::tests::regression_panel(vec![
            ("grp", series(&grp)),
            ("x1", series(&x1)),
            ("x2", series(&x2)),
            ("y", series(&y)),
        ]);
        let checked =
            crate::parse_checked_expression("cs_regresi2(1d:y,1d:x1,1d:x2,1d:grp)", &registry)
                .unwrap();
        assert_eq!(checked.root_frequency(), Frequency::D1);
        let participation = Participation {
            members: vec![
                (1..=6)
                    .map(InstrumentId::new)
                    .collect::<std::collections::BTreeSet<_>>(),
                (1..=8)
                    .map(InstrumentId::new)
                    .collect::<std::collections::BTreeSet<_>>(),
            ],
            min_count: 0,
            fingerprint: "cr202-cs".to_string(),
        };
        let partition = ScalarPartition::new(&checked, &registry, 1, false)
            .expect("cross-sectional regression has a scalar partition rule")
            .with_blocks(1, 1);
        let request = PreparedEvalRequest::new(
            FactorId::new(9_505),
            checked,
            vec![ExprInput::panel(panel)],
            "CN".into(),
            None,
            Some(participation),
            &registry,
        )
        .unwrap();
        let whole = engine.evaluate_batch(&request).unwrap();
        let group0 = [
            "0x3fe2492492492492",
            "0xbfeb6db6db6db6db",
            "0x0000000000000000",
            "0x3fd2492492492492",
        ];
        let group1 = [
            "0xbfe0572620ae4c41",
            "0xbfd0572620ae4c41",
            "0x4000572620ae4c41",
            "0xbff46cefa8d9df52",
        ];
        // Row 0: participation keeps instruments 1..=6; group 1 has four
        // jointly finite rows and fits, while the two-member group 2 cell is
        // below k+2 and stays Missing.
        for (index, expected) in group0.iter().enumerate() {
            let expected = u64::from_str_radix(expected.trim_start_matches("0x"), 16).unwrap();
            assert_eq!(whole.values()[index].to_bits(), expected);
        }
        assert!(
            whole.values()[4..8].iter().all(|value| value.is_nan()),
            "undersized group cells must be Missing"
        );
        // Row 1: all eight instruments participate and both groups fit.
        for (index, expected) in group0.iter().chain(group1.iter()).enumerate() {
            let expected = u64::from_str_radix(expected.trim_start_matches("0x"), 16).unwrap();
            assert_eq!(whole.values()[8 + index].to_bits(), expected);
        }
        let sliced = engine.evaluate_partitioned(&request, &partition).unwrap();
        assert_eq!(
            whole
                .values()
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            sliced
                .values()
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn cr202_max_ts_window_reads_schema_positions() {
        let registry = OperatorRegistry::platform();
        for (source, expected) in [
            ("ts_mass_selected(1d:score,1d:mass,7,1,2)", Some(7)),
            ("ts_mass_sum(1d:x,1d:score,1d:mass,9,1,2)", Some(9)),
            ("ts_regresi2(1d:y,1d:x1,1d:x2,5)", Some(5)),
            ("ts_regbeta3(1d:y,1d:x1,1d:x2,1d:x3,6)", Some(6)),
        ] {
            let expression = crate::parse_checked_program(source, &registry).unwrap();
            assert_eq!(max_ts_window(expression.normalized()), expected, "{source}");
        }
    }

    #[test]
    fn af145_cs_count_rank_desc_band_top_k_ties_nans_order_partition_truncation() {
        let registry = OperatorRegistry::platform();
        let engine = EvalEngine::new(&registry);

        // 3 rows x 5 instruments (column-major input for regression_panel)
        // Row 0: [100.0, 100.0, 90.0, NaN, 80.0]  -> count=4, desc=[1,1,3,NaN,4]
        // Row 1: [-0.0,  0.0,  NaN, NaN, 50.0]    -> count=3, desc=[2,2,NaN,NaN,1]
        // Row 2: [NaN,   NaN,  NaN, NaN, NaN]     -> all NaN
        let cols: Vec<Vec<f64>> = vec![
            vec![100.0, -0.0, f64::NAN],
            vec![100.0, 0.0, f64::NAN],
            vec![90.0, f64::NAN, f64::NAN],
            vec![f64::NAN, f64::NAN, f64::NAN],
            vec![80.0, 50.0, f64::NAN],
        ];
        let panel = super::super::tests::regression_panel(vec![("x", cols.clone())]);

        let eval_expr =
            |src: &str, p: &Panel, part: Option<Participation>| -> (Vec<f64>, Vec<f64>) {
                let checked = crate::parse_checked_expression(src, &registry).unwrap();
                let partition = ScalarPartition::new(&checked, &registry, 1, false)
                    .expect("AF-145 operator must have a scalar partition rule")
                    .with_blocks(1, 1);
                let req = PreparedEvalRequest::new(
                    FactorId::new(14_500),
                    checked,
                    vec![ExprInput::panel(p.clone())],
                    "CN".into(),
                    None,
                    part,
                    &registry,
                )
                .unwrap();
                let whole = engine.evaluate_batch(&req).unwrap();
                let sliced = engine.evaluate_partitioned(&req, &partition).unwrap();
                let w_bits: Vec<u64> = whole.values().iter().map(|v| v.to_bits()).collect();
                let s_bits: Vec<u64> = sliced.values().iter().map(|v| v.to_bits()).collect();
                assert_eq!(w_bits, s_bits, "partition parity failed for {src}");
                (whole.values().to_vec(), sliced.values().to_vec())
            };

        let assert_eq_nan = |actual: &[f64], expected: &[f64], label: &str| {
            assert_eq!(actual.len(), expected.len(), "{label} len");
            for (idx, (&a, &e)) in actual.iter().zip(expected).enumerate() {
                if e.is_nan() {
                    assert!(a.is_nan(), "{label}[{idx}] expected NaN, got {a}");
                } else {
                    assert_eq!(a.to_bits(), e.to_bits(), "{label}[{idx}]: {a} != {e}");
                }
            }
        };

        // 1. cs_count
        let (cnt, _) = eval_expr("cs_count(1d:x)", &panel, None);
        assert_eq_nan(
            &cnt,
            &[
                4.0,
                4.0,
                4.0,
                f64::NAN,
                4.0,
                3.0,
                3.0,
                f64::NAN,
                f64::NAN,
                3.0,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
            ],
            "cs_count",
        );

        // 2. cs_rank_desc (1-based descending competition rank; -0.0 ties +0.0)
        let (rk, _) = eval_expr("cs_rank_desc(1d:x)", &panel, None);
        assert_eq_nan(
            &rk,
            &[
                1.0,
                1.0,
                3.0,
                f64::NAN,
                4.0,
                2.0,
                2.0,
                f64::NAN,
                f64::NAN,
                1.0,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
            ],
            "cs_rank_desc",
        );

        // 3. cs_rank_band(x, 2, 3)
        let (band, _) = eval_expr("cs_rank_band(1d:x, 2, 3)", &panel, None);
        assert_eq_nan(
            &band,
            &[
                0.0,
                0.0,
                1.0,
                f64::NAN,
                0.0,
                1.0,
                1.0,
                f64::NAN,
                f64::NAN,
                0.0,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
            ],
            "cs_rank_band(2,3)",
        );

        // 4. cs_top_k(x, 2) == cs_rank_band(x, 1, 2)
        let (topk, _) = eval_expr("cs_top_k(1d:x, 2)", &panel, None);
        let (band12, _) = eval_expr("cs_rank_band(1d:x, 1, 2)", &panel, None);
        assert_eq_nan(
            &topk,
            &[
                1.0,
                1.0,
                0.0,
                f64::NAN,
                0.0,
                1.0,
                1.0,
                f64::NAN,
                f64::NAN,
                1.0,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
            ],
            "cs_top_k(2)",
        );
        assert_eq_nan(&topk, &band12, "cs_top_k vs cs_rank_band");

        // 5. Symbol-order invariance across a nontrivial permutation
        let perm = [4usize, 2, 0, 3, 1];
        let perm_cols: Vec<Vec<f64>> = perm.iter().map(|&idx| cols[idx].clone()).collect();
        let perm_panel = super::super::tests::regression_panel(vec![("x", perm_cols)]);
        for (src, orig) in [
            ("cs_count(1d:x)", &cnt),
            ("cs_rank_desc(1d:x)", &rk),
            ("cs_rank_band(1d:x, 2, 3)", &band),
            ("cs_top_k(1d:x, 2)", &topk),
        ] {
            let (p_vals, _) = eval_expr(src, &perm_panel, None);
            for r in 0..3 {
                for (new_i, &old_i) in perm.iter().enumerate() {
                    let a = p_vals[r * 5 + new_i];
                    let e = orig[r * 5 + old_i];
                    if e.is_nan() {
                        assert!(a.is_nan(), "{src} perm mismatch at ({r},{new_i})");
                    } else {
                        assert_eq!(
                            a.to_bits(),
                            e.to_bits(),
                            "{src} perm mismatch at ({r},{new_i})"
                        );
                    }
                }
            }
        }

        // 6. Cascading participation mask (exclude instrument 1 on row 0, exclude instrument 5 on row 1)
        let part = Participation {
            members: vec![
                [2u64, 3, 4, 5].into_iter().map(InstrumentId::new).collect(),
                [1u64, 2, 3, 4].into_iter().map(InstrumentId::new).collect(),
                [1u64, 2, 3, 4, 5]
                    .into_iter()
                    .map(InstrumentId::new)
                    .collect(),
            ],
            min_count: 0,
            fingerprint: "af145-mask".to_string(),
        };
        let (cnt_m, _) = eval_expr("cs_count(1d:x)", &panel, Some(part.clone()));
        assert_eq_nan(
            &cnt_m,
            &[
                f64::NAN,
                3.0,
                3.0,
                f64::NAN,
                3.0,
                2.0,
                2.0,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
            ],
            "cs_count masked",
        );
        let (rk_m, _) = eval_expr("cs_rank_desc(1d:x)", &panel, Some(part.clone()));
        assert_eq_nan(
            &rk_m,
            &[
                f64::NAN,
                1.0,
                2.0,
                f64::NAN,
                3.0,
                1.0,
                1.0,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
            ],
            "cs_rank_desc masked",
        );
        let (topk_m, _) = eval_expr("cs_top_k(1d:x, 2)", &panel, Some(part));
        assert_eq_nan(
            &topk_m,
            &[
                f64::NAN,
                1.0,
                1.0,
                f64::NAN,
                0.0,
                1.0,
                1.0,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
            ],
            "cs_top_k masked",
        );

        // 7. Truncation invariance (tol = 0.0): prefix of 2 rows matches full panel first 2 rows
        let trunc_cols: Vec<Vec<f64>> = cols.iter().map(|c| c[..2].to_vec()).collect();
        let trunc_panel = super::super::tests::regression_panel(vec![("x", trunc_cols)]);
        for (src, full) in [
            ("cs_count(1d:x)", &cnt),
            ("cs_rank_desc(1d:x)", &rk),
            ("cs_rank_band(1d:x, 2, 3)", &band),
            ("cs_top_k(1d:x, 2)", &topk),
        ] {
            let (t_vals, _) = eval_expr(src, &trunc_panel, None);
            assert_eq_nan(&t_vals, &full[..10], &format!("truncation {src}"));
        }

        // 8. Bitwise parity between contiguous row-major and strided column-major views
        let mat = Array2::from_shape_vec(
            (3, 5),
            vec![
                100.0,
                100.0,
                90.0,
                f64::NAN,
                80.0,
                -0.0,
                0.0,
                f64::NAN,
                f64::NAN,
                50.0,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
            ],
        )
        .unwrap();
        let mat_t = mat.t().as_standard_layout().to_owned();
        let strided = mat_t.t();
        assert!(strided.as_slice().is_none());
        let check_layout_parity = |contig: Array2<f64>, non_contig: Array2<f64>, label: &str| {
            for r in 0..3 {
                for i in 0..5 {
                    let a = contig[[r, i]];
                    let b = non_contig[[r, i]];
                    if a.is_nan() && b.is_nan() {
                        continue;
                    }
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "{label} contiguous vs strided at ({r},{i})"
                    );
                }
            }
        };
        check_layout_parity(
            cs::panel_cs_count(mat.view()),
            cs::panel_cs_count(strided),
            "cs_count",
        );
        check_layout_parity(
            cs::panel_cs_rank_desc(mat.view()),
            cs::panel_cs_rank_desc(strided),
            "cs_rank_desc",
        );
        check_layout_parity(
            cs::panel_cs_rank_band(mat.view(), 2, 3),
            cs::panel_cs_rank_band(strided, 2, 3),
            "cs_rank_band",
        );
        check_layout_parity(
            cs::panel_cs_top_k(mat.view(), 2),
            cs::panel_cs_top_k(strided, 2),
            "cs_top_k",
        );

        // 9. Scalar parameter validation
        assert!(crate::parse_checked_expression("cs_rank_band(1d:x, 0, 5)", &registry).is_err());
        assert!(crate::parse_checked_expression("cs_rank_band(1d:x, 5, 2)", &registry).is_err());
        assert!(crate::parse_checked_expression("cs_top_k(1d:x, 0)", &registry).is_err());
    }

    #[test]
    fn cr205_lag_factor_panel_once_does_not_peek_day_t_membership() {
        // Mathematical fixture (CR-205 #1): instrument 0 is in-universe at t=0
        // with value 1.5, then drops out of the universe at t=1 EOD
        // (`NotInUniverse`). Causal lag must carry (Some(1.5), None) into t=1
        // without overwriting it with day-1 EOD `NotInUniverse`.
        let raw = alfars_data::PanelWire {
            schema_version: "panel-wire.v1".to_string(),
            layout: "row-major".to_string(),
            channel_count: 1,
            dates: vec![
                TradingDate(20_000),
                TradingDate(20_001),
                TradingDate(20_002),
            ],
            instruments: vec![InstrumentId(1), InstrumentId(2)],
            values: vec![Some(1.5), Some(2.5), None, Some(3.0), Some(4.0), Some(5.0)],
            missing: vec![
                None,
                None,
                Some(MissingReason::NotInUniverse),
                None,
                None,
                None,
            ],
        };
        let lagged = lag_factor_panel_once(&raw).unwrap();
        assert_eq!(lagged.values[0], None);
        assert_eq!(lagged.values[1], None);
        assert_eq!(lagged.values[2], Some(1.5));
        assert_eq!(lagged.missing[2], None);
        assert_eq!(lagged.values[3], Some(2.5));
        assert_eq!(lagged.missing[3], None);
        assert_eq!(lagged.values[4], None);
        assert_eq!(lagged.missing[4], Some(MissingReason::NotInUniverse));
        assert_eq!(lagged.values[5], Some(3.0));
        assert_eq!(lagged.missing[5], None);
    }
}
