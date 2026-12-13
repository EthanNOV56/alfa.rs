//! Private complete-owner evaluation in bounded scalar slices. No slice is a
//! published factor or a Data panel, and no projected PanelVersion is minted.
use std::collections::HashMap;
use std::sync::RwLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use ndarray::Array2;

use super::factor_value::{FactorValue, ensure_composed_scalar_missing_reasons};
use super::types::{EvalCtx, EvalEngine, PreparedEvalRequest, ensure_daily_leaves};
use crate::ast::Expr;
use crate::checked::{CheckedExpr, NodeSupport, compute_node_supports};
use crate::error::FactorError;
use crate::operator::OperatorRegistry;

fn unsupported(detail: impl Into<String>) -> FactorError {
    FactorError::ContractViolation {
        detail: format!("scalar partition: {}", detail.into()),
    }
}

fn supports(
    expression: &CheckedExpr,
    registry: &OperatorRegistry,
) -> Result<HashMap<usize, NodeSupport>, FactorError> {
    expression.require_executable(registry)?;
    ensure_daily_leaves(expression.normalized())?;
    compute_node_supports(expression, registry, true, "scalar partition")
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
        let full = Self::bind(request)?;
        if !full.vector_fields.is_empty() || full.neighbor.is_some() {
            return Err(unsupported("non-scalar input carrier"));
        }
        Self::entry_hygiene(&full)?;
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
                let progress = AtomicUsize::new(0);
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
                    string_literals: full.string_literals,
                    derived_labels: RwLock::new(ahash::AHashMap::new()),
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
                        let key = (progress.load(Ordering::Relaxed), phase, first, column);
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
        Self::build_factor_value(request, &full, complete)
    }
}
