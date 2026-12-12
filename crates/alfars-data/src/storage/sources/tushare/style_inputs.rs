//! Bounded Tushare daily style-input acquisition and rank-membership budget helpers (L1).
//!
//! Thin facade over [`types`] and [`loader`].

mod loader;
mod types;

pub(crate) use super::universe::types::ranked_members_budget;
pub(crate) use loader::{AcquiredStyleInputs, materialize_style_inputs};
pub(crate) use types::acquire_style_coverage;
