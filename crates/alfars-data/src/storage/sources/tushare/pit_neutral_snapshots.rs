//! Data-owned inputs for the CR-083 neutral portfolio path (L1).
//!
//! Thin facade over [`types`] and [`loader`].

mod loader;
pub(super) mod types;

pub use loader::DailyReturnSnapshot;
pub use types::{
    BenchmarkUniverseSnapshot, BenchmarkWeightSnapshot, IndustryMembershipSnapshot,
    PitSourceIdentity,
};
