//! CS pipeline (L2-P2; cr-l2-007 A-14).
#![allow(clippy::needless_range_loop)] // index-heavy matrix kernels

use alfars_contracts::market::missing::MissingReason;
use alfars_core::time::TradingDate;
use alfars_data::PanelCore;
use ndarray::Array2;

use super::error::FactorError;
use super::eval::FactorValue;
use super::kernels;

#[derive(Debug, Clone, PartialEq)]
pub struct CsPipelineDecl {
    pub winsorize: Option<WinsorDecl>,
    pub standardize: Option<StdDecl>,
    pub neutralize: Option<NeutralizeDecl>,
    pub missing: MissingHandlingDecl,
    pub statistics_window: StatsWindow,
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
    pub field: alfars_data::FieldName,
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

pub struct CsCtx {
    pub estimation_as_of: TradingDate,
}

pub struct CsPipeline {
    _private: (),
}

impl CsPipeline {
    #[allow(clippy::new_without_default)] // constructor contract §2 has no Default; skeleton-compliant
    pub fn new() -> Self {
        Self { _private: () }
    }

    pub fn apply(
        &self,
        decl: &CsPipelineDecl,
        values: &FactorValue,
        ctx: &CsCtx,
    ) -> Result<FactorValue, FactorError> {
        self.validate(decl)?;
        let n_rows = values.dates().len();
        let n_instr = values.instruments().len();
        // Row-major matrix; NaN = missing.
        let mut panel = Array2::from_shape_vec((n_rows, n_instr), values.values().to_vec())
            .map_err(|error| FactorError::ContractViolation {
                detail: format!("FactorValue panel shape rejected by CS: {error}"),
            })?;
        // I-13: statistics only use rows ≤ estimation_as_of; later rows are
        // left unchanged (no estimation).
        let cutoff = ctx.estimation_as_of.0;
        let stats_rows: Vec<usize> = (0..n_rows)
            .filter(|r| values.dates()[*r].0 <= cutoff)
            .collect();

        // 1) missing handling.
        for &r in &stats_rows {
            for i in 0..n_instr {
                let idx = r * n_instr + i;
                let reason = values.missing()[idx].clone();
                let action = decl
                    .missing
                    .mapping
                    .iter()
                    .find(|(m, _)| Some(m) == reason.as_ref())
                    .map(|(_, a)| a)
                    .unwrap_or(&MissingAction::Leave);
                match action {
                    MissingAction::Leave => {}
                    MissingAction::FillForward => {
                        return Err(FactorError::ContractViolation {
                            detail: "CS FillForward requires authoritative QualityMark source/time provenance; the current CsCtx cannot carry it"
                                .to_string(),
                        });
                    }
                    MissingAction::Zero => {
                        return Err(FactorError::ContractViolation {
                            detail: "CS Zero repair requires authoritative QualityMark source/time provenance; the current CsCtx cannot carry it"
                                .to_string(),
                        });
                    }
                    MissingAction::Mark => {
                        return Err(FactorError::ContractViolation {
                            detail: "CS Mark requires authoritative QualityMark source/time provenance; the current CsCtx cannot carry it"
                                .to_string(),
                        });
                    }
                }
            }
        }

        // 2) winsorize / 3) standardize per row cross-section (only stats rows).
        if let Some(w) = &decl.winsorize {
            let transposed = transpose(&panel);
            let out = match w.method {
                WinsorMethod::Sigma(n) => kernels::cs_winsor(&transposed, n),
                WinsorMethod::Quantile(lo, hi) => {
                    let mut out = transposed.clone();
                    for i in 0..n_instr {
                        for r in 0..n_rows {
                            if !stats_rows.contains(&r) {
                                continue;
                            }
                            let col: Vec<f64> = transposed.iter().map(|c| c[r]).collect();
                            let ql = kernels::nanquantile(&col, lo);
                            let qh = kernels::nanquantile(&col, hi);
                            let v = out[i][r];
                            if !v.is_nan() {
                                out[i][r] = v.clamp(ql, qh);
                            }
                        }
                    }
                    out
                }
            };
            for (i, col) in out.into_iter().enumerate() {
                for r in 0..n_rows {
                    if stats_rows.contains(&r) {
                        panel[[r, i]] = col[r];
                    }
                }
            }
        }
        if let Some(sd) = &decl.standardize {
            let transposed = transpose(&panel);
            let out = match sd.method {
                StdMethod::ZScore => kernels::cs_zscore(&transposed),
                StdMethod::Rank => kernels::cs_rank(&transposed),
            };
            for (i, col) in out.into_iter().enumerate() {
                for r in 0..n_rows {
                    if stats_rows.contains(&r) {
                        panel[[r, i]] = col[r];
                    }
                }
            }
        }
        // Rebuild the one-channel core; MissingReason remains authoritative.
        let mut out_values = Vec::with_capacity(n_rows * n_instr);
        let mut out_missing = Vec::with_capacity(n_rows * n_instr);
        for r in 0..n_rows {
            for i in 0..n_instr {
                let idx = r * n_instr + i;
                let v = panel[[r, i]];
                if v.is_infinite() {
                    return Err(FactorError::Numerical {
                        detail: "inf produced by CS pipeline".to_string(),
                    });
                }
                out_values.push(v);
                out_missing.push(if v.is_nan() {
                    values.missing()[idx]
                        .clone()
                        .or(Some(MissingReason::Missing))
                } else {
                    None
                });
            }
        }
        let core = PanelCore::try_new(
            1,
            values.dates().to_vec(),
            values.instruments().to_vec(),
            out_values,
            out_missing,
        )
        .map_err(|error| FactorError::ContractViolation {
            detail: format!("CS output violates PanelCore: {error}"),
        })?;
        values.with_panel(core, values.marks.clone())
    }

    pub fn validate(&self, decl: &CsPipelineDecl) -> Result<(), FactorError> {
        if decl.statistics_window.length < 1 {
            return Err(FactorError::ContractViolation {
                detail: "statistics_window.length must be >= 1".to_string(),
            });
        }
        if !matches!(decl.statistics_window.kind, StatsWindowKind::Rolling)
            || decl.statistics_window.length != 1
        {
            // DEBT-099: the frozen declaration names multi-row windows but
            // does not define how cross-sectional statistics consume them.
            return Err(FactorError::ContractViolation {
                detail: "CS statistics_window is executable only for Rolling length=1; multi-row Rolling/Expanding estimation semantics are not frozen and must not be ignored"
                    .to_string(),
            });
        }
        if let Some(w) = &decl.winsorize {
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
            // DEBT-099: `bounds` is fingerprinted but has no frozen numeric
            // role distinct from the Sigma/Quantile method parameters.
            return Err(FactorError::ContractViolation {
                detail: "CsPipeline WinsorDecl.bounds has no frozen numeric application; use the registered cs_winsor operator or obtain a reviewed contract before pipeline winsorization"
                    .to_string(),
            });
        }
        if decl
            .missing
            .mapping
            .iter()
            .any(|(_, action)| !matches!(action, MissingAction::Leave))
        {
            // DEBT-099: CsCtx has no authoritative source/time channel for
            // the mandatory QualityMark emitted by a repair.
            return Err(FactorError::ContractViolation {
                detail: "CS missing-value repair/mark actions require authoritative QualityMark source/time provenance"
                    .to_string(),
            });
        }
        if let Some(n) = &decl.neutralize {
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
            // FactorValue does not carry the external neutralization columns.
            // Reject the declared-but-unbound step during validation, before
            // missing handling or any numerical transformation can run.
            return Err(FactorError::ContractViolation {
                detail:
                    "neutralize requires external factor columns (seam pending; cr-l2-007 A-14)"
                        .to_string(),
            });
        }
        Ok(())
    }
}

fn transpose(panel: &Array2<f64>) -> Vec<Vec<f64>> {
    let (n_rows, n_instr) = panel.dim();
    (0..n_instr)
        .map(|i| (0..n_rows).map(|r| panel[[r, i]]).collect::<Vec<f64>>())
        .collect()
}
