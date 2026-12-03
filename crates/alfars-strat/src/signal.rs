use crate::error::StratError;
use alfars_core::temporal::{Timestamp, TradingDate};
use alfars_data::{InstrumentId, MissingReason};

#[derive(Debug, Clone, PartialEq)]
pub struct SignalCtx {
    pub at: Timestamp,
}

impl SignalCtx {
    pub fn new(at: Timestamp) -> Self {
        Self { at }
    }
}

/// Synthesis output: row-major values + per-cell missing reason (G11).
/// Alignment invariant (L3-P1 finalization): NaN => reason must be present;
/// a finite value MAY carry a provenance reason after resolve_missing
/// (e.g. Flat = 0.0 with original reason), so the check is one-way.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SignalValues {
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    pub rows: Vec<TradingDate>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    pub instruments: Vec<InstrumentId>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    pub values: Vec<f64>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    pub missing: Vec<Option<MissingReason>>,
}

impl SignalValues {
    pub fn new(
        rows: Vec<TradingDate>,
        instruments: Vec<InstrumentId>,
        values: Vec<f64>,
        missing: Vec<Option<MissingReason>>,
    ) -> Result<Self, StratError> {
        let expect =
            rows.len()
                .checked_mul(instruments.len())
                .ok_or_else(|| StratError::Internal {
                    detail: "SignalValues shape overflow".into(),
                })?;
        if values.len() != expect || missing.len() != expect {
            return Err(StratError::Internal {
                detail: format!(
                    "SignalValues shape mismatch: rows={} assets={} cells={}",
                    rows.len(),
                    instruments.len(),
                    values.len()
                ),
            });
        }
        for (v, m) in values.iter().zip(missing.iter()) {
            if v.is_nan() && m.is_none() {
                return Err(StratError::Internal {
                    detail: "SignalValues bare NaN without reason".into(),
                });
            }
        }
        Ok(Self {
            rows,
            instruments,
            values,
            missing,
        })
    }

    #[allow(dead_code)] // DEBT-040: strat seam/contract surface (DEBT-049 or global-seam CR)
    pub fn cell(&self, t: usize, a: usize) -> (f64, Option<MissingReason>) {
        let i = t * self.instruments.len() + a;
        (self.values[i], self.missing[i].clone())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum InfoSet {
    All,
    Event {
        trigger: String,
    },
    Composite {
        factors: Vec<String>,
        events: Vec<String>,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct SignalHealth {
    pub last_evaluated_at: Option<Timestamp>,
    pub missing_ratio: f64,
}

#[allow(dead_code)] // DEBT-040: strat seam/contract surface (DEBT-049 or global-seam CR)
impl SignalHealth {
    pub fn new(last_evaluated_at: Option<Timestamp>, missing_ratio: f64) -> Self {
        Self {
            last_evaluated_at,
            missing_ratio,
        }
    }
}

pub trait Signal {
    fn evaluate(&self, ctx: &SignalCtx) -> Result<SignalValues, StratError>;
    fn info_set(&self) -> InfoSet;
    fn health(&self) -> SignalHealth;
    /// Signal-side version (cr-042 A-14): enters the Book fingerprint; a
    /// missing/empty version is rejected at optimize time.
    fn version(&self) -> String;
}
