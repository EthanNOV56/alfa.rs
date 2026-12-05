//! Canonical L0b missingness provenance and matrix shape error leaf contract (ADR-007).
//!
//! Kept strictly independent of `alpha::signal` so `alpha::signal -> market::missing`
//! and `market::data_views -> market::missing` form an acyclic DAG.

#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap,
        missing_debug_implementations,
        clippy::derive_partial_eq_without_eq,
        clippy::trivially_copy_pass_by_ref,
        clippy::must_use_candidate,
        clippy::missing_const_for_fn,
    )
)]

use std::fmt;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MissingReason {
    Missing,
    NotTradable,
    Zero,
    /// cr-064: not a member of the per-day PIT universe — the cell's row
    /// exists and the value may be computed for time-series steps, but the
    /// instrument is outside the day's cross-section participation set.
    NotInUniverse,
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
}

impl fmt::Display for MatrixError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ShapeOverflow { rows, assets } => {
                write!(f, "matrix shape overflow: rows={rows} assets={assets}")
            }
            Self::ShapeMismatch {
                rows,
                assets,
                values_len,
                missing_len,
            } => write!(
                f,
                "matrix shape mismatch: rows={rows} assets={assets} values={values_len} missing={missing_len}"
            ),
            Self::BareNaN { index } => {
                write!(f, "matrix bare NaN without MissingReason at index {index}")
            }
        }
    }
}

impl std::error::Error for MatrixError {}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::{MatrixError, MissingReason};

    #[test]
    fn missing_reason_serde_roundtrip_and_hash_exact() {
        let all = [
            MissingReason::Missing,
            MissingReason::NotTradable,
            MissingReason::Zero,
            MissingReason::NotInUniverse,
        ];
        let set: HashSet<MissingReason> = all.iter().cloned().collect();
        assert_eq!(set.len(), 4);

        for reason in all {
            let json = serde_json::to_string(&reason).expect("serialize MissingReason");
            let decoded: MissingReason =
                serde_json::from_str(&json).expect("deserialize MissingReason");
            assert_eq!(decoded, reason);
        }
    }

    #[test]
    fn matrix_error_display_variants_are_human_readable() {
        let overflow = MatrixError::ShapeOverflow {
            rows: usize::MAX,
            assets: 2,
        };
        assert!(overflow.to_string().contains("shape overflow"));

        let mismatch = MatrixError::ShapeMismatch {
            rows: 2,
            assets: 3,
            values_len: 5,
            missing_len: 6,
        };
        assert!(mismatch.to_string().contains("shape mismatch"));
        assert!(mismatch.to_string().contains("values=5"));

        let nan = MatrixError::BareNaN { index: 7 };
        assert!(nan.to_string().contains("index 7"));

        let err_ref: &dyn std::error::Error = &nan;
        assert!(err_ref.source().is_none());
    }
}
