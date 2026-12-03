//! Canonical L0 aligned matrix contract (ADR-006): `MissingReason`, `MatrixRole`,
//! `TimeAxis`, and `AlignedMatrix` with zero-copy `SignalValues` conversions.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::contracts::signal::SignalValues;
use crate::ids::InstrumentId;
use crate::temporal::{Timestamp, TradingDate};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum MissingReason {
    Missing,
    NotTradable,
    Zero,
    /// cr-064: not a member of the per-day PIT universe — the cell's row
    /// exists and the value may be computed for time-series steps, but the
    /// instrument is outside the day's cross-section participation set.
    NotInUniverse,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MatrixRole {
    Factor,
    Alpha,
    Weight,
    Holding,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum TimeAxis {
    Daily(#[serde(deserialize_with = "crate::resource::deserialize_vec")] Vec<TradingDate>),
    Intraday(#[serde(deserialize_with = "crate::resource::deserialize_vec")] Vec<Timestamp>),
}

impl TimeAxis {
    pub fn len(&self) -> usize {
        match self {
            Self::Daily(dates) => dates.len(),
            Self::Intraday(ts) => ts.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn as_daily(&self) -> Option<&[TradingDate]> {
        match self {
            Self::Daily(dates) => Some(dates.as_slice()),
            Self::Intraday(_) => None,
        }
    }

    pub fn as_intraday(&self) -> Option<&[Timestamp]> {
        match self {
            Self::Daily(_) => None,
            Self::Intraday(ts) => Some(ts.as_slice()),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MatrixError {
    ShapeOverflow {
        rows: usize,
        assets: usize,
    },
    ShapeMismatch {
        rows: usize,
        assets: usize,
        values_len: usize,
        missing_len: usize,
    },
    BareNaN {
        index: usize,
    },
    IncompatibleAxis {
        expected: &'static str,
        found: &'static str,
    },
}

impl fmt::Display for MatrixError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ShapeOverflow { rows, assets } => {
                write!(
                    f,
                    "AlignedMatrix shape overflow: rows={rows} assets={assets}"
                )
            }
            Self::ShapeMismatch {
                rows,
                assets,
                values_len,
                missing_len,
            } => write!(
                f,
                "AlignedMatrix shape mismatch: rows={rows} assets={assets} values={values_len} missing={missing_len}"
            ),
            Self::BareNaN { index } => {
                write!(
                    f,
                    "AlignedMatrix bare NaN without MissingReason at index {index}"
                )
            }
            Self::IncompatibleAxis { expected, found } => {
                write!(
                    f,
                    "AlignedMatrix axis mismatch: expected {expected}, found {found}"
                )
            }
        }
    }
}

impl std::error::Error for MatrixError {}

fn checked_cell_count(rows: usize, assets: usize) -> Result<usize, MatrixError> {
    rows.checked_mul(assets)
        .ok_or(MatrixError::ShapeOverflow { rows, assets })
}

/// Canonical row-major aligned matrix over `(TimeAxis, InstrumentId)` with explicit
/// per-cell missingness provenance.
///
/// Alignment invariant: `v.is_nan() => missing[i].is_some()`. A finite value MAY
/// retain a provenance `MissingReason` after missingness resolution (e.g., `Flat = 0.0`
/// preserving original `NotTradable`), so the invariant is strictly one-way.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AlignedMatrix {
    pub role: MatrixRole,
    pub axis: TimeAxis,
    #[serde(deserialize_with = "crate::resource::deserialize_vec")]
    pub instruments: Vec<InstrumentId>,
    #[serde(deserialize_with = "crate::resource::deserialize_vec")]
    pub values: Vec<f64>,
    #[serde(deserialize_with = "crate::resource::deserialize_vec")]
    pub missing: Vec<Option<MissingReason>>,
}

impl AlignedMatrix {
    pub fn new(
        role: MatrixRole,
        axis: TimeAxis,
        instruments: Vec<InstrumentId>,
        values: Vec<f64>,
        missing: Vec<Option<MissingReason>>,
    ) -> Result<Self, MatrixError> {
        let rows = axis.len();
        let assets = instruments.len();
        let expect = checked_cell_count(rows, assets)?;
        if values.len() != expect || missing.len() != expect {
            return Err(MatrixError::ShapeMismatch {
                rows,
                assets,
                values_len: values.len(),
                missing_len: missing.len(),
            });
        }
        for (index, (v, m)) in values.iter().zip(missing.iter()).enumerate() {
            if v.is_nan() && m.is_none() {
                return Err(MatrixError::BareNaN { index });
            }
        }
        Ok(Self {
            role,
            axis,
            instruments,
            values,
            missing,
        })
    }

    pub fn cell(&self, t: usize, a: usize) -> (f64, Option<MissingReason>) {
        let i = t * self.instruments.len() + a;
        (self.values[i], self.missing[i].clone())
    }

    pub fn with_role(mut self, role: MatrixRole) -> Self {
        self.role = role;
        self
    }

    pub fn n_rows(&self) -> usize {
        self.axis.len()
    }

    pub fn n_instruments(&self) -> usize {
        self.instruments.len()
    }
}

impl From<SignalValues> for AlignedMatrix {
    fn from(signal: SignalValues) -> Self {
        Self {
            role: MatrixRole::Alpha,
            axis: TimeAxis::Daily(signal.rows),
            instruments: signal.instruments,
            values: signal.values,
            missing: signal.missing,
        }
    }
}

impl TryFrom<AlignedMatrix> for SignalValues {
    type Error = MatrixError;

    fn try_from(matrix: AlignedMatrix) -> Result<Self, Self::Error> {
        let rows = match matrix.axis {
            TimeAxis::Daily(dates) => dates,
            TimeAxis::Intraday(_) => {
                return Err(MatrixError::IncompatibleAxis {
                    expected: "Daily",
                    found: "Intraday",
                });
            }
        };
        Ok(Self {
            rows,
            instruments: matrix.instruments,
            values: matrix.values,
            missing: matrix.missing,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{
        AlignedMatrix, MatrixError, MatrixRole, MissingReason, TimeAxis, checked_cell_count,
    };
    use crate::contracts::signal::SignalValues;
    use crate::ids::InstrumentId;
    use crate::temporal::{Timestamp, TradingDate};

    #[test]
    fn time_axis_helpers_cover_daily_and_intraday() {
        let empty = TimeAxis::Daily(Vec::new());
        assert!(empty.is_empty());
        assert_eq!(empty.len(), 0);
        assert_eq!(empty.as_daily(), Some(&[][..]));
        assert_eq!(empty.as_intraday(), None);

        let daily = TimeAxis::Daily(vec![TradingDate(1), TradingDate(2)]);
        assert!(!daily.is_empty());
        assert_eq!(daily.len(), 2);
        assert_eq!(
            daily.as_daily(),
            Some(&[TradingDate(1), TradingDate(2)][..])
        );
        assert_eq!(daily.as_intraday(), None);

        let intra = TimeAxis::Intraday(vec![Timestamp::from_u64(100)]);
        assert!(!intra.is_empty());
        assert_eq!(intra.len(), 1);
        assert_eq!(intra.as_daily(), None);
        assert_eq!(intra.as_intraday(), Some(&[Timestamp::from_u64(100)][..]));
    }

    #[test]
    fn aligned_matrix_validates_shape_overflow_and_lengths() {
        assert_eq!(
            checked_cell_count(usize::MAX, 2),
            Err(MatrixError::ShapeOverflow {
                rows: usize::MAX,
                assets: 2,
            })
        );

        let err = AlignedMatrix::new(
            MatrixRole::Factor,
            TimeAxis::Daily(vec![TradingDate(1), TradingDate(2)]),
            vec![InstrumentId::new(1), InstrumentId::new(2)],
            vec![1.0, 2.0, 3.0],
            vec![None, None, None, None],
        )
        .unwrap_err();
        assert_eq!(
            err,
            MatrixError::ShapeMismatch {
                rows: 2,
                assets: 2,
                values_len: 3,
                missing_len: 4,
            }
        );

        let err = AlignedMatrix::new(
            MatrixRole::Weight,
            TimeAxis::Daily(vec![TradingDate(1)]),
            vec![InstrumentId::new(1), InstrumentId::new(2)],
            vec![0.5, 0.5],
            vec![None],
        )
        .unwrap_err();
        assert_eq!(
            err,
            MatrixError::ShapeMismatch {
                rows: 1,
                assets: 2,
                values_len: 2,
                missing_len: 1,
            }
        );
    }

    #[test]
    fn aligned_matrix_enforces_one_way_nan_invariant() {
        let err = AlignedMatrix::new(
            MatrixRole::Alpha,
            TimeAxis::Daily(vec![TradingDate(1)]),
            vec![InstrumentId::new(1), InstrumentId::new(2)],
            vec![1.0, f64::NAN],
            vec![None, None],
        )
        .unwrap_err();
        assert_eq!(err, MatrixError::BareNaN { index: 1 });

        // Explained NaN + finite value carrying provenance reason are both valid.
        let m = AlignedMatrix::new(
            MatrixRole::Alpha,
            TimeAxis::Daily(vec![TradingDate(1)]),
            vec![InstrumentId::new(1), InstrumentId::new(2)],
            vec![0.0, f64::NAN],
            vec![
                Some(MissingReason::NotTradable),
                Some(MissingReason::Missing),
            ],
        )
        .expect("one-way invariant allows finite with provenance and explained NaN");
        let (v0, m0) = m.cell(0, 0);
        assert_eq!(v0, 0.0);
        assert_eq!(m0, Some(MissingReason::NotTradable));
        let (v1, m1) = m.cell(0, 1);
        assert!(v1.is_nan());
        assert_eq!(m1, Some(MissingReason::Missing));
    }

    #[test]
    fn signal_values_zero_copy_roundtrip_and_with_role() {
        let sv = SignalValues::new(
            vec![TradingDate(10), TradingDate(11)],
            vec![InstrumentId::new(1), InstrumentId::new(2)],
            vec![0.1, 0.2, 0.3, 0.4],
            vec![None, None, None, Some(MissingReason::Zero)],
        )
        .expect("valid signal values");
        let orig_ptr = sv.values.as_ptr();

        let mat = AlignedMatrix::from(sv);
        assert_eq!(mat.role, MatrixRole::Alpha);
        assert_eq!(mat.values.as_ptr(), orig_ptr);
        assert_eq!(mat.n_rows(), 2);
        assert_eq!(mat.n_instruments(), 2);
        assert_eq!(mat.cell(1, 0), (0.3, None));

        let weighted = mat.with_role(MatrixRole::Weight);
        assert_eq!(weighted.role, MatrixRole::Weight);
        assert_eq!(weighted.values.as_ptr(), orig_ptr);

        let back = SignalValues::try_from(weighted).expect("daily axis converts back");
        assert_eq!(back.values.as_ptr(), orig_ptr);
        assert_eq!(back.rows, vec![TradingDate(10), TradingDate(11)]);
    }

    #[test]
    fn try_from_intraday_aligned_matrix_for_signal_values_fails() {
        let mat = AlignedMatrix::new(
            MatrixRole::Holding,
            TimeAxis::Intraday(vec![Timestamp::from_u64(42)]),
            vec![InstrumentId::new(1)],
            vec![100.0],
            vec![None],
        )
        .expect("valid intraday matrix");

        let err = SignalValues::try_from(mat).unwrap_err();
        assert_eq!(
            err,
            MatrixError::IncompatibleAxis {
                expected: "Daily",
                found: "Intraday",
            }
        );
    }

    #[test]
    fn aligned_matrix_serde_roundtrip() {
        let mat = AlignedMatrix::new(
            MatrixRole::Factor,
            TimeAxis::Daily(vec![TradingDate(5)]),
            vec![InstrumentId::new(7), InstrumentId::new(8)],
            vec![1.25, -0.5],
            vec![None, Some(MissingReason::NotInUniverse)],
        )
        .expect("valid matrix");
        let json = serde_json::to_string(&mat).expect("serialize");
        let decoded: AlignedMatrix = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(decoded, mat);
    }
}
