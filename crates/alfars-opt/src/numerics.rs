//! Numerics declaration surface (L3-P3, cr-l3-008 A-02).

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SolverDecl {
    pub tolerance: f64,
    pub max_iterations: usize,
    pub covariance_treatment: CovTreatment,
    pub regularization: Regularization,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CovTreatment {
    Shared,
    Shrinkage { intensity: f64 },
    Window { lookback: usize },
    PseudoInverse { floor: f64 },
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Regularization {
    pub l1: f64,
    pub l2: f64,
}

/// Tolerance for tiny floating-point box-bound inversions (`lb[i] > ub[i]` by `<= 1e-12`).
/// Genuine inversions exceeding this tolerance return a structured `FeasibilityError`.
pub(crate) const BOX_BOUND_TOL: f64 = 1e-12;

/// Panic-free floating-point clamp (AF-091).
///
/// Never panics on inverted bounds (`lo > hi`, e.g. `~1e-16` floating-point rounding drift)
/// or `NaN` inputs:
/// - When `lo <= hi` and finite `val`, behaves identically to `f64::clamp`.
/// - When `lo > hi`, collapses the inverted interval to `lo` (`hi.max(lo)`).
/// - When `val` is `NaN`, returns `lo` (or `hi` if `lo` is `NaN`, or `val` if both are `NaN`).
#[inline]
pub(crate) fn safe_clamp(val: f64, lo: f64, hi: f64) -> f64 {
    if lo.is_nan() && hi.is_nan() {
        return val;
    }
    if lo.is_nan() {
        return if val.is_nan() { hi } else { val.min(hi) };
    }
    if hi.is_nan() {
        return if val.is_nan() { lo } else { val.max(lo) };
    }
    if lo >= hi {
        return lo;
    }
    if val.is_nan() {
        return lo;
    }
    if val < lo {
        lo
    } else if val > hi {
        hi
    } else {
        val
    }
}
