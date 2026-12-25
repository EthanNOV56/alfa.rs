//! Pure rolling, cross-sectional, group, EWM, microstructure, peer-graph,
//! tail-econometrics, calendar-resample, and pricing operator kernels (ADR-010).
//!
//! Strict DAG invariants:
//! - Depends only on `{error, numerics, ast}` + L0 `alfars-core`/`alfars-finmath`.
//! - Zero `alfars-data` imports (`kernels ⊥ {operator, checked, parser, eval, legacy}`).
//! - Internal kernel submodules default to `pub(crate)`; only caller-backed APIs
//!   in `kernels::cs` are exported publicly.

use std::borrow::Cow;
use std::cell::Cell;

use ndarray::ArrayView2;

pub mod cs;
pub mod lob_ofi;

pub(crate) mod calendar;
pub(crate) mod ewm;
pub(crate) mod group;
pub(crate) mod microstructure;
pub(crate) mod peer_graph;
pub(crate) mod pricing;
pub(crate) mod regression_cs;
pub(crate) mod tail_econ;
pub(crate) mod ts;

thread_local! {
    static INNER_PAR_DEPTH: Cell<usize> = const { Cell::new(0) };
}

/// RAII guard suppressing inner-kernel Rayon fan-out while executing inside an
/// outer batch worker or explicit single-thread evaluation (Wave 6A).
pub(crate) struct InnerParGuard;

impl Drop for InnerParGuard {
    fn drop(&mut self) {
        INNER_PAR_DEPTH.with(|depth| depth.set(depth.get().saturating_sub(1)));
    }
}

#[inline]
pub(crate) fn disable_inner_parallelism() -> InnerParGuard {
    INNER_PAR_DEPTH.with(|depth| depth.set(depth.get().saturating_add(1)));
    InnerParGuard
}

#[inline]
pub(crate) fn allow_inner_parallelism() -> bool {
    INNER_PAR_DEPTH.with(|depth| depth.get() == 0)
}

/// Borrow a contiguous row-major slice of `x`, or materialize one in standard
/// logical row-major order when `x` has non-standard strides.
#[inline]
pub(crate) fn contiguous_row_major<'a>(x: ArrayView2<'a, f64>) -> Cow<'a, [f64]> {
    if let Some(slice) = x.to_slice() {
        Cow::Borrowed(slice)
    } else {
        Cow::Owned(x.iter().copied().collect())
    }
}
