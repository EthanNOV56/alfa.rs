//! Alpha and signal handoff contracts (unidirectional dependency on `market::missing`).

pub mod signal {
    //! Shared L0 signal contract DTOs (`SignalCtx`, `SignalValues`, `InfoSet`, `SignalHealth`,
    //! `SignalError`, `Signal`, `SignalMapping`, `MappingShape`, `SignConvention`,
    //! `SignalArtifactRef`) sunk from `alfars-strat` so downstream crates like `alfars-book`
    //! consume signals without depending on `alfars-strat` or `arborsum-gbdt`.

    use std::fmt;

    use serde::{Deserialize, Serialize};

    use crate::market::missing::{MatrixError, MissingReason};
    use alfars_core::ids::InstrumentId;
    use alfars_core::time::{Timestamp, TradingDate};

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub enum SignalError {
        ShapeOverflow { detail: String },
        ShapeMismatch { detail: String },
        BareNaN { detail: String },
        Evaluation { detail: String },
        Internal { detail: String },
    }

    impl fmt::Display for SignalError {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            match self {
                Self::ShapeOverflow { detail }
                | Self::ShapeMismatch { detail }
                | Self::BareNaN { detail }
                | Self::Evaluation { detail }
                | Self::Internal { detail } => f.write_str(detail),
            }
        }
    }

    impl std::error::Error for SignalError {}

    impl From<MatrixError> for SignalError {
        fn from(error: MatrixError) -> Self {
            match error {
                MatrixError::ShapeOverflow { .. } => Self::ShapeOverflow {
                    detail: error.to_string(),
                },
                MatrixError::ShapeMismatch { .. } => Self::ShapeMismatch {
                    detail: error.to_string(),
                },
                MatrixError::BareNaN { .. } => Self::BareNaN {
                    detail: error.to_string(),
                },
            }
        }
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct SignalCtx {
        pub at: Timestamp,
    }

    impl SignalCtx {
        #[must_use]
        pub const fn new(at: Timestamp) -> Self {
            Self { at }
        }
    }

    /// Synthesis output: row-major values + per-cell missing reason (G11).
    /// Alignment invariant (L3-P1 finalization): NaN => reason must be present;
    /// a finite value MAY carry a provenance reason after resolve_missing
    /// (e.g. Flat = 0.0 with original reason), so the check is one-way.
    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    pub struct SignalValues {
        pub rows: Vec<TradingDate>,
        pub instruments: Vec<InstrumentId>,
        pub values: Vec<f64>,
        pub missing: Vec<Option<MissingReason>>,
    }

    impl SignalValues {
        pub fn new(
            rows: Vec<TradingDate>,
            instruments: Vec<InstrumentId>,
            values: Vec<f64>,
            missing: Vec<Option<MissingReason>>,
        ) -> Result<Self, SignalError> {
            let expect = rows.len().checked_mul(instruments.len()).ok_or_else(|| {
                SignalError::ShapeOverflow {
                    detail: "SignalValues shape overflow".into(),
                }
            })?;
            if values.len() != expect || missing.len() != expect {
                return Err(SignalError::ShapeMismatch {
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
                    return Err(SignalError::BareNaN {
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

        #[must_use]
        pub fn cell(&self, t: usize, a: usize) -> (f64, Option<MissingReason>) {
            let i = t * self.instruments.len() + a;
            (self.values[i], self.missing[i].clone())
        }
    }

    /// Borrowed view of a validated signal owner artifact so downstream crates
    /// (e.g. `alfars-book`) can exact-join fingerprint + values without depending on
    /// `alfars-strat::StratRecord`.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct SignalArtifactRef<'a> {
        pub deterministic_fingerprint: &'a str,
        pub signal: &'a SignalValues,
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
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

    impl SignalHealth {
        #[must_use]
        pub const fn new(last_evaluated_at: Option<Timestamp>, missing_ratio: f64) -> Self {
            Self {
                last_evaluated_at,
                missing_ratio,
            }
        }
    }

    pub trait Signal {
        fn evaluate(&self, ctx: &SignalCtx) -> Result<SignalValues, SignalError>;
        fn info_set(&self) -> InfoSet;
        fn health(&self) -> SignalHealth;
        /// Signal-side version (cr-042 A-14): enters the Book fingerprint; a
        /// missing/empty version is rejected at optimize time.
        fn version(&self) -> String;
    }

    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    pub enum MappingShape {
        Linear {
            slope: f64,
            intercept: f64,
        },
        QuantileBuckets {
            breaks: Vec<f64>,
            positions: Vec<f64>,
        },
        SignAndSize {
            long: f64,
            short: f64,
        },
        /// Cross-sectional fractional rank in [0,1] per date (ties broken by
        /// stable asset order).
        Rank,
        /// Cross-sectional z-score (mean/std) per date; zero std -> 0.
        ZScore,
        /// Box-Cox power transform on positive domain: (v^λ − 1)/λ, λ=0 -> ln(v);
        /// non-positive input -> 0.
        BoxCox {
            lambda: f64,
        },
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
    pub enum SignConvention {
        AsIs,
        FlipFitted,
    }

    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    pub struct SignalMapping {
        pub shape: MappingShape,
        pub clip: Option<(f64, f64)>,
        pub sign: SignConvention,
    }

    impl SignalMapping {
        #[must_use]
        pub const fn new(
            shape: MappingShape,
            clip: Option<(f64, f64)>,
            sign: SignConvention,
        ) -> Self {
            Self { shape, clip, sign }
        }
    }
}

pub use signal::{
    InfoSet, MappingShape, SignConvention, Signal, SignalArtifactRef, SignalCtx, SignalError,
    SignalHealth, SignalMapping, SignalValues,
};
