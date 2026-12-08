//! Product versioning and golden baseline (L2-P3 skeleton; shapes per
//! expr-surface appendix A).
use super::error::FactorError;
use super::eval::FactorValue;

#[derive(Debug, Clone, PartialEq)]
pub struct FactorVersion {
    pub seq: usize,
    pub reason: RevisionReason,
    pub supersedes: Option<Box<FactorVersion>>,
}
impl FactorVersion {
    #[cfg(test)]
    pub fn new(seq: usize, reason: RevisionReason) -> Self {
        Self {
            seq,
            reason,
            supersedes: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum RevisionReason {
    Initial,
    ImplementationChange,
    UpstreamDataChange,
    ParameterChange,
    MarketReparameterized,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GoldenDiffReport {
    pub matched: bool,
    pub max_delta: f64,
    pub violations: Vec<GoldenViolation>,
    pub tolerance: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GoldenViolation {
    pub at: alfars_core::time::TradingDate,
    pub instrument: alfars_core::ids::InstrumentId,
    pub delta: f64,
}

pub struct GoldenBaseline {
    tolerance: f64,
    snapshot: Option<BaselineSnapshot>,
}

#[derive(Clone)]
struct BaselineSnapshot {
    rows: Vec<alfars_core::time::TradingDate>,
    instruments: Vec<alfars_core::ids::InstrumentId>,
    values: Vec<f64>,
    missing: Vec<Option<alfars_contracts::market::missing::MissingReason>>,
}

impl GoldenBaseline {
    /// No default tolerance: must be passed explicitly (B33, B4 fingerprint).
    pub fn new(tolerance: f64) -> Self {
        Self {
            tolerance,
            snapshot: None,
        }
    }

    pub fn register(&mut self, values: &FactorValue) -> Result<(), FactorError> {
        if !self.tolerance.is_finite() || self.tolerance < 0.0 {
            return Err(FactorError::ContractViolation {
                detail: "golden baseline tolerance must be finite and non-negative".to_string(),
            });
        }
        // New baseline = the last published batch (B33); old snapshot is
        // replaced, never mutated in place across versions (caller keeps the
        // old FactorValue if needed).
        self.snapshot = Some(BaselineSnapshot {
            rows: values.dates().to_vec(),
            instruments: values.instruments().to_vec(),
            values: values.values().to_vec(),
            missing: values.missing().to_vec(),
        });
        Ok(())
    }

    pub fn diff(&self, values: &FactorValue) -> GoldenDiffReport {
        if !self.tolerance.is_finite() || self.tolerance < 0.0 {
            return GoldenDiffReport {
                matched: false,
                max_delta: f64::INFINITY,
                violations: Vec::new(),
                tolerance: self.tolerance,
            };
        }
        let Some(base) = &self.snapshot else {
            return GoldenDiffReport {
                matched: false,
                max_delta: f64::INFINITY,
                violations: Vec::new(),
                tolerance: self.tolerance,
            };
        };
        if base.rows != values.dates()
            || base.instruments != values.instruments()
            || base.values.len() != values.values().len()
        {
            return GoldenDiffReport {
                matched: false,
                max_delta: f64::INFINITY,
                violations: Vec::new(),
                tolerance: self.tolerance,
            };
        }
        let mut max_delta = 0.0f64;
        let mut violations = Vec::new();
        for r in 0..values.dates().len() {
            for i in 0..values.instruments().len() {
                let idx = r * values.instruments().len() + i;
                let delta = match (&base.missing[idx], &values.missing()[idx]) {
                    (None, None) => (base.values[idx] - values.values()[idx]).abs(),
                    (Some(left), Some(right)) if left == right => 0.0,
                    _ => f64::INFINITY,
                };
                max_delta = max_delta.max(delta);
                if delta > self.tolerance && violations.len() < 1000 {
                    violations.push(GoldenViolation {
                        at: values.dates()[r],
                        instrument: values.instruments()[i],
                        delta,
                    });
                }
            }
        }
        GoldenDiffReport {
            matched: max_delta <= self.tolerance,
            max_delta,
            violations,
            tolerance: self.tolerance,
        }
    }
}
