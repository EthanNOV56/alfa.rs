//! CS pipeline declaration DTOs (retained for Stage 1b quarantine in `legacy::registry`).

use alfars_contracts::market::missing::MissingReason;
use alfars_core::ids::FieldName;

use super::error::FactorError;

#[derive(Debug, Clone, PartialEq)]
pub struct CsPipelineDecl {
    pub winsorize: Option<WinsorDecl>,
    pub standardize: Option<StdDecl>,
    pub neutralize: Option<NeutralizeDecl>,
    pub missing: MissingHandlingDecl,
    pub statistics_window: StatsWindow,
}

impl CsPipelineDecl {
    pub(crate) fn validate(&self) -> Result<(), FactorError> {
        if self.statistics_window.length < 1 {
            return Err(FactorError::ContractViolation {
                detail: "statistics_window.length must be >= 1".to_string(),
            });
        }
        if !matches!(self.statistics_window.kind, StatsWindowKind::Rolling)
            || self.statistics_window.length != 1
        {
            return Err(FactorError::ContractViolation {
                detail: "CS statistics_window is executable only for Rolling length=1; multi-row Rolling/Expanding estimation semantics are not frozen and must not be ignored"
                    .to_string(),
            });
        }
        if let Some(w) = &self.winsorize {
            let (lower, upper) = w.bounds;
            if !lower.is_finite() || !upper.is_finite() || lower > upper {
                return Err(FactorError::ContractViolation {
                    detail: "winsor output bounds must be finite and ordered".to_string(),
                });
            }
            match w.method {
                WinsorMethod::Sigma(n) if !n.is_finite() || n < 0.0 => {
                    return Err(FactorError::ContractViolation {
                        detail: "winsor sigma must be finite and >= 0".to_string(),
                    });
                }
                WinsorMethod::Quantile(lo, hi)
                    if !lo.is_finite()
                        || !hi.is_finite()
                        || !(0.0..=1.0).contains(&lo)
                        || !(0.0..=1.0).contains(&hi)
                        || lo > hi =>
                {
                    return Err(FactorError::ContractViolation {
                        detail: "winsor quantile bounds must satisfy 0 <= lo <= hi <= 1"
                            .to_string(),
                    });
                }
                WinsorMethod::Sigma(_) | WinsorMethod::Quantile(_, _) => {}
            }
            return Err(FactorError::ContractViolation {
                detail: "CsPipeline WinsorDecl.bounds has no frozen numeric application; use the registered cs_winsor operator or obtain a reviewed contract before pipeline winsorization"
                    .to_string(),
            });
        }
        if self
            .missing
            .mapping
            .iter()
            .any(|(_, action)| !matches!(action, MissingAction::Leave))
        {
            return Err(FactorError::ContractViolation {
                detail: "CS missing-value repair/mark actions require authoritative QualityMark source/time provenance"
                    .to_string(),
            });
        }
        if let Some(n) = &self.neutralize {
            if n.factors.is_empty() {
                return Err(FactorError::ContractViolation {
                    detail: "neutralize requires at least one factor".to_string(),
                });
            }
            if n.factors
                .iter()
                .any(|factor| factor.field.as_str().is_empty())
            {
                return Err(FactorError::ContractViolation {
                    detail: "neutralize factor fields must be non-empty".to_string(),
                });
            }
            return Err(FactorError::ContractViolation {
                detail:
                    "neutralize requires external factor columns (seam pending; cr-l2-007 A-14)"
                        .to_string(),
            });
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct WinsorDecl {
    pub method: WinsorMethod,
    pub bounds: (f64, f64),
}

#[derive(Debug, Clone, PartialEq)]
pub enum WinsorMethod {
    Sigma(f64),
    Quantile(f64, f64),
}

#[derive(Debug, Clone, PartialEq)]
pub struct StdDecl {
    pub method: StdMethod,
}

#[derive(Debug, Clone, PartialEq)]
pub enum StdMethod {
    ZScore,
    Rank,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NeutralizeDecl {
    pub factors: Vec<NeutralizeFactor>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NeutralizeFactor {
    pub field: FieldName,
    pub version: Option<alfars_core::ids::DataVersion>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MissingHandlingDecl {
    pub mapping: Vec<(MissingReason, MissingAction)>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum MissingAction {
    Leave,
    FillForward,
    Zero,
    Mark,
}

#[derive(Debug, Clone, PartialEq)]
pub struct StatsWindow {
    pub kind: StatsWindowKind,
    pub length: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub enum StatsWindowKind {
    Rolling,
    Expanding,
}
