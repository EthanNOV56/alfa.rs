//! Pure rolling, cross-sectional, group, EWM, microstructure, peer-graph,
//! tail-econometrics, calendar-resample, and pricing operator kernels (ADR-010).
//!
//! Strict DAG invariants:
//! - Depends only on `{error, numerics, ast}` + L0 `alfars-core`/`alfars-finmath`.
//! - Zero `alfars-data` imports (`kernels ⊥ {operator, checked, parser, eval, legacy}`).
//! - Internal kernel submodules default to `pub(crate)`; only caller-backed APIs
//!   in `kernels::cs` (and Stage 1b transitional test/strat shims retired in Stage 2)
//!   are exported publicly.

pub mod cs;

pub(crate) mod calendar;
pub(crate) mod ewm;
pub(crate) mod fast_rolling;
pub(crate) mod group;
pub(crate) mod microstructure;
pub(crate) mod peer_graph;
pub(crate) mod regression_cs;
pub(crate) mod tail_econ;
pub(crate) mod ts;

// Stage 1b transitional explicit re-exports (retired/internalized in ADR-010 Stage 2).
pub use ts::{
    cs_regresi_f64, elementwise_bond_ytm, elementwise_bs_implied_vol, ema, ffill, norm_ppf,
    ts_kurt, ts_regbeta, ts_skew, unary_value,
};
