//! Evaluation input requests, participation masks, worklist cache types, and parameter decoders.
#![allow(
    clippy::needless_range_loop,
    reason = "index-heavy multi-panel participation and matrix copy loops"
)]

use std::collections::{HashMap, HashSet};
use std::sync::atomic::AtomicUsize;
use std::sync::{Arc, RwLock};

use alfars_contracts::domain_ids::expr::FactorId;
use alfars_core::ids::{FieldName, InstrumentId};
use alfars_core::time::{DateRange, Frequency, TradingDate};
use alfars_data::{EventView, NeighborView, Panel, VectorSlice};
use chrono::Datelike;
use ndarray::{Array2, ArrayView2};

use crate::ast::{Expr, ValueType, split_field};
use crate::checked::{CheckedExpr, OperatorConstructionClosureEntry};
use crate::error::FactorError;
use crate::operator::OperatorRegistry;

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
    pub(super) factor_id: FactorId,
    pub(super) expression: CheckedExpr,
    pub(super) inputs: Arc<[ExprInput]>,
    pub(super) market: String,
    pub(super) window: Option<DateRange>,
    pub(super) participation: Option<Participation>,
    /// Optional pre-materialized dense `(n_rows * n_instr)` byte participation mask
    /// `(bits, min_count, fingerprint)` avoiding `BTreeSet` round-trips in cascading
    /// universe chains (AF-035).
    pub(super) dense_participation: Option<(Arc<Vec<u8>>, usize, String)>,
    /// Optional sorted exchange trading-calendar epoch days injected by L3 `alfars-lab`
    /// for `cal_trading_days_between` (AF-066). When `None`, falls back to the panel's
    /// sorted trading date axis.
    pub calendar_days: Option<Arc<[i32]>>,
    pub(super) required_inputs: Vec<CheckedInputRequirement>,
    pub(super) executable_operator_closure: Vec<OperatorConstructionClosureEntry>,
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
pub(super) type VecPanel = Vec<Vec<Vec<f64>>>;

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
                    if let crate::ast::GroupKeyDecl::Field(field) = key {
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
pub(super) enum EvalResult<'a> {
    Const(f64),
    Borrowed(ArrayView2<'a, f64>),
    Scalar(Arc<Array2<f64>>),
    Vector(Arc<VecPanel>),
}

/// Zero-copy scalar argument carrier passed to operator kernels (`ops_panel`, `ops_ts`, `ops_cs`).
///
/// Parameter literals stay `Const(f64)` without allocating `(n_rows x n_instr)` matrices,
/// and full-panel input columns stay zero-copy `Borrowed(ArrayView2)`.
#[derive(Clone)]
pub(super) enum ScalarArg<'a> {
    Const(f64),
    Borrowed(ArrayView2<'a, f64>),
    Owned(Arc<Array2<f64>>),
}

impl<'a> ScalarArg<'a> {
    #[inline]
    pub(super) fn as_const(&self) -> Option<f64> {
        match self {
            Self::Const(v) => Some(*v),
            Self::Borrowed(_) | Self::Owned(_) => None,
        }
    }

    #[inline]
    pub(super) fn as_panel_view(&self) -> Option<ArrayView2<'_, f64>> {
        match self {
            Self::Const(_) => None,
            Self::Borrowed(v) => Some(*v),
            Self::Owned(a) => Some(a.view()),
        }
    }

    pub(super) fn as_panel(
        &self,
        n_rows: usize,
        n_instr: usize,
    ) -> Result<MaybeOwnedPanel<'_>, FactorError> {
        match self {
            Self::Borrowed(v) => Ok(MaybeOwnedPanel::Borrowed(*v)),
            Self::Owned(a) => Ok(MaybeOwnedPanel::Borrowed(a.view())),
            Self::Const(c) => Ok(MaybeOwnedPanel::Owned(materialize_const(
                *c, n_rows, n_instr,
            )?)),
        }
    }
}

pub(super) fn materialize_const(
    val: f64,
    n_rows: usize,
    n_instr: usize,
) -> Result<Array2<f64>, FactorError> {
    let total = n_rows * n_instr;
    let mut data = vec![0.0_f64; total];
    if val != 0.0 || val.is_sign_negative() {
        if total >= 131_072 && crate::kernels::allow_inner_parallelism() {
            use rayon::prelude::*;
            data.par_chunks_mut(65_536).for_each(|c| c.fill(val));
        } else {
            data.fill(val);
        }
    }
    Array2::from_shape_vec((n_rows, n_instr), data).map_err(|error| {
        FactorError::ContractViolation {
            detail: format!("literal panel shape mismatch: {error}"),
        }
    })
}

pub(super) fn arg_panel<'s, 'a>(
    panels: &'s [ScalarArg<'a>],
    index: usize,
    op: &str,
    n_rows: usize,
    n_instr: usize,
) -> Result<MaybeOwnedPanel<'s>, FactorError> {
    panels
        .get(index)
        .ok_or_else(|| FactorError::ContractViolation {
            detail: format!("operator '{op}' missing argument at position {index}"),
        })?
        .as_panel(n_rows, n_instr)
}

/// Evaluation edges, in the existing deterministic demand order. A Let owns
/// its binding but demands it only through references reached from its body.
pub(super) fn evaluation_children(node: &Expr) -> impl DoubleEndedIterator<Item = &Expr> {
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

pub(super) fn remaining_consumers(expr: &Expr) -> Result<HashMap<*const Expr, usize>, FactorError> {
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
    pub(super) registry: OperatorRegistry,
}

#[derive(Clone, Copy)]
pub(super) enum StringLiteralLookup<'a> {
    Single(&'a CheckedExpr),
    Batch(&'a ahash::AHashMap<i64, Arc<str>>),
}

impl StringLiteralLookup<'_> {
    #[inline]
    fn get(&self, hash: i64) -> Option<Arc<str>> {
        match self {
            Self::Single(expr) => expr.string_literal(hash).map(Arc::from),
            Self::Batch(map) => map.get(&hash).cloned(),
        }
    }
}

pub(super) struct EvalCtx<'a> {
    pub(super) rows: Vec<TradingDate>,
    pub(super) instruments: Vec<InstrumentId>,
    pub(super) scalar_panel: &'a Panel,
    pub(super) vector_fields: HashMap<String, Vec<&'a VectorSlice>>,
    pub(super) neighbor: Option<&'a NeighborView>,
    /// cr-064: per-row participation (None = all instruments participate).
    pub(super) participation: Option<&'a Participation>,
    /// Dense `(full_rows * full_n_instr)` membership byte mask prebuilt once in `bind`
    /// so hot CS/output loops index O(1) instead of `BTreeSet::contains`.
    pub(super) participation_mask: Option<Arc<Vec<u8>>>,
    pub(super) participation_min_count: usize,
    pub(super) full_n_instr: usize,
    pub(super) row_offset: usize,
    pub(super) column_offset: usize,
    pub(super) partition_history: Option<&'a HashMap<usize, usize>>,
    pub(super) progress: Option<&'a AtomicUsize>,
    /// Optional sorted exchange trading calendar epoch days (AF-066).
    pub(crate) calendar_days: Option<Arc<[i32]>>,
    pub(super) string_literals: StringLiteralLookup<'a>,
    /// Evaluation-local derived string labels (from `str_slice` and synthetic `symbol`).
    pub(super) derived_labels: RwLock<ahash::AHashMap<i64, Arc<str>>>,
}

impl EvalCtx<'_> {
    pub(super) fn lookup_label(&self, hash: i64) -> Option<Arc<str>> {
        if let Ok(guard) = self.derived_labels.read()
            && let Some(label) = guard.get(&hash)
        {
            return Some(Arc::clone(label));
        }
        if let Some(literal) = self.string_literals.get(hash) {
            return Some(literal);
        }
        self.scalar_panel.lookup_category_label(hash)
    }

    pub(super) fn record_derived_label(&self, hash: i64, label: Arc<str>) {
        if let Ok(mut guard) = self.derived_labels.write() {
            guard.entry(hash).or_insert(label);
        }
    }
    #[inline(always)]
    pub(super) fn has_participation(&self) -> bool {
        self.participation_mask.is_some() || self.participation.is_some()
    }

    #[inline(always)]
    pub(super) fn min_participation_count(&self) -> usize {
        self.participation_min_count
    }

    #[inline(always)]
    pub(super) fn is_member(&self, r: usize, c: usize) -> bool {
        if let Some(ref bits) = self.participation_mask {
            bits[(self.row_offset + r) * self.full_n_instr + self.column_offset + c] != 0
        } else if let Some(mask) = self.participation {
            mask.members[self.row_offset + r].contains(&self.instruments[c])
        } else {
            true
        }
    }

    pub(super) fn valid_from(&self, node: &Expr) -> usize {
        if self.row_offset == 0 {
            0
        } else {
            self.partition_history
                .map_or(0, |history| history[&(node as *const Expr as usize)])
                .min(self.rows.len())
        }
    }
}

pub(super) fn mask_nonmembers(panel: &mut Array2<f64>, ctx: &EvalCtx<'_>) {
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

pub(super) fn write_panel_col(panel: &mut Array2<f64>, col_idx: usize, values: &[f64]) {
    for (dst, &src) in panel.column_mut(col_idx).iter_mut().zip(values.iter()) {
        *dst = src;
    }
}

pub(super) fn write_panel_row(panel: &mut Array2<f64>, row_idx: usize, values: &[f64]) {
    for (dst, &src) in panel.row_mut(row_idx).iter_mut().zip(values.iter()) {
        *dst = src;
    }
}

pub(super) fn memory_estimate_overflow() -> FactorError {
    FactorError::ResourceLimit {
        detail: "DEBT-013 memory estimate overflow".to_string(),
    }
}

pub(super) fn cached_result<'a>(
    cache: &HashMap<*const Expr, EvalResult<'a>>,
    expr: &Expr,
) -> Result<EvalResult<'a>, FactorError> {
    cache
        .get(&(expr as *const Expr))
        .cloned()
        .ok_or_else(|| FactorError::ContractViolation {
            detail: "expression evaluator child result is absent".to_string(),
        })
}

pub(super) fn cached_scalar_arg<'a>(
    cache: &HashMap<*const Expr, EvalResult<'a>>,
    expr: &Expr,
) -> Result<ScalarArg<'a>, FactorError> {
    match cached_result(cache, expr)? {
        EvalResult::Const(v) => Ok(ScalarArg::Const(v)),
        EvalResult::Borrowed(v) => Ok(ScalarArg::Borrowed(v)),
        EvalResult::Scalar(value) => Ok(ScalarArg::Owned(value)),
        EvalResult::Vector(_) => Err(FactorError::ContractViolation {
            detail: "scalar channel received a vector expression".to_string(),
        }),
    }
}

pub(super) fn cached_vector<'a>(
    cache: &HashMap<*const Expr, EvalResult<'a>>,
    expr: &Expr,
) -> Result<Arc<VecPanel>, FactorError> {
    match cached_result(cache, expr)? {
        EvalResult::Vector(value) => Ok(value),
        EvalResult::Const(_) | EvalResult::Borrowed(_) | EvalResult::Scalar(_) => {
            Err(FactorError::ContractViolation {
                detail: "vector channel received a scalar expression".to_string(),
            })
        }
    }
}

/// Schema position of the required `w` argument.
///
/// The pre-expansion windowed `ts_*` families keep their window at position 1,
/// except the mass-selection rows: position 3 for `ts_mass_sum` (it takes the
/// payload `x` first) and position 2 for `ts_mass_selected`. CR-202 rolling
/// rows put their response/regressor data arguments first, so `w` is at 2-4.
pub(super) fn ts_window_argument_index(name: &str) -> usize {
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

pub(super) fn integer_parameter(
    args: &[Arc<Expr>],
    index: usize,
    operator: &str,
) -> Result<i64, FactorError> {
    let value = args
        .get(index)
        .map(Arc::as_ref)
        .ok_or_else(|| FactorError::ContractViolation {
            detail: format!(
                "operator '{operator}' requires literal argument {}",
                index + 1
            ),
        })?;
    crate::checked::evaluate_parameter_literal(value)
        .and_then(crate::checked::ParameterLiteral::as_exact_i64)
        .ok_or_else(|| FactorError::ContractViolation {
            detail: format!(
                "operator '{operator}' argument {} must be a string or exact integer literal",
                index + 1
            ),
        })
}

pub(super) fn nonnegative_usize_parameter(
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
    crate::checked::evaluate_parameter_literal(value)
        .and_then(crate::checked::ParameterLiteral::as_nonnegative_usize)
        .ok_or_else(|| FactorError::ContractViolation {
            detail: format!(
                "operator '{operator}' argument {} must be a nonnegative exact integer",
                index + 1
            ),
        })
}

pub(super) fn positive_window(
    args: &[Arc<Expr>],
    index: usize,
    operator: &str,
) -> Result<usize, FactorError> {
    let value = args
        .get(index)
        .map(Arc::as_ref)
        .ok_or_else(|| FactorError::ContractViolation {
            detail: format!(
                "operator '{operator}' requires window argument {}",
                index + 1
            ),
        })?;
    let literal = crate::checked::evaluate_parameter_literal(value).ok_or_else(|| {
        FactorError::ContractViolation {
            detail: format!("operator '{operator}' window must be a finite integer literal >= 1"),
        }
    })?;
    match literal {
        crate::checked::ParameterLiteral::Integer(value) => usize::try_from(value)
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

pub(super) fn finite_parameter(
    args: &[Arc<Expr>],
    index: usize,
    operator: &str,
) -> Result<f64, FactorError> {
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

pub(super) fn numeric_parameter_value(expression: &Expr) -> Option<f64> {
    crate::checked::evaluate_parameter_literal(expression)
        .map(crate::checked::ParameterLiteral::as_f64)
}

pub(super) fn quantile_parameter(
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

pub(super) fn nonnegative_parameter(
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
pub(super) fn decode_cal_date_f64(v: f64) -> Option<i32> {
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

pub(super) fn operator_kernel_error(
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

pub(super) fn data_contract_error(error: alfars_data::DataError) -> FactorError {
    FactorError::ContractViolation {
        detail: format!("data Panel contract rejected expression input: {error}"),
    }
}

pub(super) enum MaybeOwnedPanel<'a> {
    Borrowed(ArrayView2<'a, f64>),
    Owned(Array2<f64>),
}

impl MaybeOwnedPanel<'_> {
    #[inline]
    pub(super) fn view(&self) -> ArrayView2<'_, f64> {
        match self {
            Self::Borrowed(view) => *view,
            Self::Owned(arr) => arr.view(),
        }
    }
}

pub(super) fn masked_view<'a>(
    panels: &'a [MaybeOwnedPanel<'_>],
    index: usize,
    op: &str,
) -> Result<ArrayView2<'a, f64>, FactorError> {
    panels
        .get(index)
        .map(MaybeOwnedPanel::view)
        .ok_or_else(|| FactorError::ContractViolation {
            detail: format!("operator '{op}' missing argument at position {index}"),
        })
}

pub(super) fn mask_cs_args<'a>(
    panels: &[ArrayView2<'a, f64>],
    ctx: &EvalCtx<'_>,
    valid_from: usize,
) -> Result<Vec<MaybeOwnedPanel<'a>>, FactorError> {
    if !ctx.has_participation() {
        return Ok(panels
            .iter()
            .copied()
            .map(MaybeOwnedPanel::Borrowed)
            .collect());
    }
    let mut owned: Vec<Array2<f64>> = panels.iter().map(|p| p.to_owned()).collect();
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
    Ok(owned.into_iter().map(MaybeOwnedPanel::Owned).collect())
}

/// CR-201 §3.3: construction-time leaf gate. A pure-Q1 checked expression
/// carries only Q1 non-neutral leaves, so it is admissible before a panel is
/// bound; the authoritative panel-bound check is `ensure_leaf_frequencies`
/// inside `bind`. Every other expression keeps the pre-CR-201 D1-only
/// construction gate (mixed Q1→1d stays a declared `align` seam, and other
/// frequency families remain rejected here exactly as before).
pub(super) fn ensure_constructible_leaves(expression: &CheckedExpr) -> Result<(), FactorError> {
    if expression.root_frequency() == Frequency::Q1 {
        return Ok(());
    }
    ensure_daily_leaves(expression.normalized())
}

/// CR-201 §3.3/§3.8: every data leaf must use the bound panel's exact
/// frequency. A `1q` leaf is allowed only on a Q1 panel and a `1d` leaf (or a
/// bare field, whose checked frequency is D1) only on a D1 panel; any other
/// leaf/panel pair is an explicit `FrequencyGuardrail`, never a silent
pub(super) fn require_structural_evaluation_capability(
    expression: &CheckedExpr,
) -> Result<(), FactorError> {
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

pub(super) fn ensure_daily_leaves(expr: &Expr) -> Result<(), FactorError> {
    let mut stack = vec![expr];
    let mut visited = HashSet::new();
    while let Some(node) = stack.pop() {
        if !visited.insert(node as *const Expr) {
            continue;
        }
        match node {
            Expr::Column(field) => {
                if let (Some(from), _) = crate::ast::split_field(field)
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
