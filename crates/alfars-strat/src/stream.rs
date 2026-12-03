use crate::contract::{panel_from_factors, window_from_factors};
use crate::error::StratError;
use crate::method::SynthesisMethod;
use crate::model::contract::ModelPredictInput;
use crate::model::registry::ModelRegistry;
use crate::signal::SignalValues;
use crate::synthesis;
use crate::version::SynthesisParamVersion;
use alfars_expr::FactorValue;

pub trait FitAccumulator {
    fn accumulate(&mut self, chunk: &[FactorValue]) -> Result<(), StratError>;
    fn finalize(&mut self) -> Result<SignalValues, StratError>;
}

#[derive(Debug, Clone, PartialEq)]
pub enum L3Degradation {
    Full,
    ShrinkWindow { keep_days: usize },
    Downsample { stride: usize },
    Reject { reason: String },
}

/// L3 degradation ladder (algo A-17): Full -> ShrinkWindow (>=60d) ->
/// Downsample (stride<=20, >=20 rows) -> Reject.
pub fn plan_l3_fit(total_days: usize, bytes_per_day: usize, budget_bytes: usize) -> L3Degradation {
    if bytes_per_day == 0 {
        return L3Degradation::Full;
    }
    let needed = total_days.saturating_mul(bytes_per_day);
    if budget_bytes == 0 || needed <= budget_bytes {
        return L3Degradation::Full;
    }
    let budget_days = budget_bytes / bytes_per_day;
    if budget_days >= 60 {
        return L3Degradation::ShrinkWindow {
            keep_days: budget_days,
        };
    }
    let stride = total_days.div_ceil(budget_days.max(1)).max(2);
    if stride <= 20 && total_days / stride >= 20 {
        return L3Degradation::Downsample { stride };
    }
    L3Degradation::Reject {
        reason: format!(
            "L3 fit needs {} bytes over {} days, budget {} bytes",
            needed, total_days, budget_bytes
        ),
    }
}

/// Streaming combine: accumulates factor chunks (ascending date order,
/// constant factor count) and finalizes to a signal over the accumulated
/// rows (algo A-19: same synthesis semantics as batch combine).
///
/// Safety contract (cr-044 N-2, same pattern as MineEngine): for the model
/// track, `StratContract::stream` stores a raw pointer to the caller-owned
/// `ModelRegistry`; the accumulator must not outlive the registry. Tests and
/// lab assembly scope both in the same function/phase.
pub struct StreamCombiner {
    params: SynthesisParamVersion,
    method: SynthesisMethod,
    chunks: Vec<Vec<FactorValue>>,
    model_registry: Option<*const ModelRegistry>,
}

impl StreamCombiner {
    pub fn new(
        params: SynthesisParamVersion,
        method: SynthesisMethod,
        model_registry: Option<*const ModelRegistry>,
    ) -> Self {
        Self {
            params,
            method,
            chunks: Vec::new(),
            model_registry,
        }
    }
}

fn append_signal_chunk(
    accumulated: &mut Option<SignalValues>,
    chunk: SignalValues,
) -> Result<(), StratError> {
    let Some(previous) = accumulated.as_mut() else {
        *accumulated = Some(chunk);
        return Ok(());
    };
    if previous.instruments != chunk.instruments {
        return Err(StratError::FitInput {
            detail: "signal instrument axis changed between chunks".into(),
        });
    }
    if previous
        .rows
        .last()
        .zip(chunk.rows.first())
        .is_some_and(|(left, right)| left >= right)
    {
        return Err(StratError::FitInput {
            detail: "signal chunk dates are not strictly increasing".into(),
        });
    }
    previous.rows.extend(chunk.rows);
    previous.values.extend(chunk.values);
    previous.missing.extend(chunk.missing);
    Ok(())
}

impl FitAccumulator for StreamCombiner {
    fn accumulate(&mut self, chunk: &[FactorValue]) -> Result<(), StratError> {
        synthesis::validate_factors(chunk)?;
        if let Some(previous) = self.chunks.last() {
            if chunk.len() != previous.len() {
                return Err(StratError::FitInput {
                    detail: "factor count changed between chunks".into(),
                });
            }
            for (left, right) in previous.iter().zip(chunk) {
                if left.id != right.id
                    || left.expression != right.expression
                    || left.market != right.market
                    || left.version != right.version
                {
                    return Err(StratError::FitInput {
                        detail: "factor identity changed between chunks".into(),
                    });
                }
                if left.instruments() != right.instruments() {
                    return Err(StratError::FitInput {
                        detail: "instrument axis changed between chunks".into(),
                    });
                }
                if left
                    .dates()
                    .last()
                    .zip(right.dates().first())
                    .is_some_and(|(earlier, later)| earlier >= later)
                {
                    return Err(StratError::FitInput {
                        detail: "factor chunk dates are not strictly increasing".into(),
                    });
                }
            }
        }
        self.chunks.push(chunk.to_vec());
        Ok(())
    }

    /// Model track finalizes through the registry predict channel (cr-042
    /// N-2 / cr-044): the accumulated panel is predicted with the same
    /// `ModelContract::predict` path as batch `combine`, so stream == batch
    /// (I-10) and feedforward models are bitwise identical.
    fn finalize(&mut self) -> Result<SignalValues, StratError> {
        let chunks = std::mem::take(&mut self.chunks);
        if chunks.is_empty() {
            return Err(StratError::FitInput {
                detail: "stream has no factor chunks".into(),
            });
        }
        let mut output = None;
        match &self.method {
            SynthesisMethod::Model(model_id) => {
                let ptr = self.model_registry.ok_or_else(|| StratError::Model {
                    detail: "model streaming registry missing (safety contract violated)".into(),
                })?;
                // SAFETY: DEBT-UNSAFE — `ptr` points to the owning registry
                // guaranteed to outlive this `StreamCombiner` session.
                #[allow(unsafe_code)]
                let registry = unsafe { &*ptr };
                let version = match &self.params {
                    SynthesisParamVersion::ModelVersion(v) => v.clone(),
                    _ => {
                        return Err(StratError::ContractViolation {
                            detail: "model params required for model track".into(),
                        });
                    }
                };
                if version.model != *model_id {
                    return Err(StratError::ContractViolation {
                        detail: "model version does not match contract model".into(),
                    });
                }
                let contract = registry.resolve(model_id)?;
                for factors in chunks {
                    let input = ModelPredictInput {
                        features: panel_from_factors(&factors)?,
                        window: window_from_factors(&factors)?,
                    };
                    append_signal_chunk(&mut output, contract.predict(&input, &version)?)?;
                }
            }
            SynthesisMethod::Builtin(_) => {
                for factors in chunks {
                    append_signal_chunk(
                        &mut output,
                        synthesis::combine_factors(&self.params, &factors, &self.method)?,
                    )?;
                }
            }
        }
        output.ok_or_else(|| StratError::FitInput {
            detail: "stream produced no signal chunks".into(),
        })
    }
}
