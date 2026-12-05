//! Read-only Data View contract traits (ADR-006 Wave 2).
//!
//! Pure math L2 crates (`alfars-risk`, `alfars-book`, `alfars-portfolio`) consume
//! sealed `alfars-data` snapshots solely through these object-safe read-only views,
//! keeping L2 decoupled from `alfars-data`/`datafusion` while preserving
//! `alfars-data`'s private-field owner sealing and cryptographic fingerprints.

use std::borrow::Cow;
use std::fmt;

use crate::market::missing::MissingReason;
use alfars_core::ids::InstrumentId;
use alfars_core::time::{Timestamp, TradingDate};

/// Error surfaced by a read-only Data View boundary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DataViewError {
    pub detail: String,
}

impl DataViewError {
    pub fn new(detail: impl Into<String>) -> Self {
        Self {
            detail: detail.into(),
        }
    }
}

impl fmt::Display for DataViewError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.detail)
    }
}

impl std::error::Error for DataViewError {}

/// Read-only contract view over a sealed daily return snapshot (`DailyReturnSnapshot`).
pub trait DailyReturnView {
    fn rebalance_at(&self) -> Timestamp;
    fn asset_keys(&self) -> &[u64];
    fn dates(&self) -> &[TradingDate];
    fn values(&self) -> &[f64];
    fn lookback_sessions(&self) -> usize;
    fn minimum_observations(&self) -> usize;
    fn fingerprint(&self) -> &str;
    fn parent_fingerprint(&self) -> Option<&str>;
    fn validate_owner(&self) -> Result<(), DataViewError>;
    fn logical_owner_bytes(&self) -> Result<usize, DataViewError>;
}

/// Read-only contract view over a sealed industry membership snapshot (`IndustryMembershipSnapshot`).
pub trait IndustryMembershipView {
    fn as_of(&self) -> TradingDate;
    fn asset_keys(&self) -> &[u64];
    fn industries(&self) -> &[String];
    fn fingerprint(&self) -> &str;
    fn logical_owner_bytes(&self) -> Result<usize, DataViewError>;
    fn project_assets(
        &self,
        keys: &[u64],
    ) -> Result<Box<dyn IndustryMembershipView>, DataViewError>;
}

/// Read-only contract view over a sealed benchmark weight snapshot (`BenchmarkWeightSnapshot`).
pub trait BenchmarkWeightView {
    fn asset_keys(&self) -> &[u64];
    fn unit_weights(&self) -> &[f64];
    fn trade_date(&self) -> TradingDate;
    fn fingerprint(&self) -> &str;
    fn logical_owner_bytes(&self) -> Result<usize, DataViewError>;
}

/// Suspension-aware effective channel slice returned by `DailyStyleObservationsView`.
#[derive(Debug)]
pub struct EffectiveChannelView<'a> {
    pub values: Cow<'a, [f64]>,
    pub missing: Cow<'a, [Option<MissingReason>]>,
    pub derived: Vec<bool>,
}

/// Read-only contract view over sealed daily style observations (`DailyStyleObservations`).
pub trait DailyStyleObservationsView {
    fn at(&self) -> Timestamp;
    fn instruments(&self) -> &[InstrumentId];
    fn dates(&self) -> &[TradingDate];
    fn observation_cutoff(&self) -> Timestamp;
    fn symbols(&self) -> &[String];
    fn index_close(&self) -> &[f64];
    fn fingerprint(&self) -> &str;
    fn estimated_allocation_bytes(&self) -> usize;
    fn has_suspension_support(&self) -> bool;
    fn suspension_whole_day(&self) -> Option<&[bool]>;
    fn suspension_before_listing(&self) -> Option<&[bool]>;
    fn suspension_known(&self) -> Option<&[bool]>;
    fn field_values(&self, name: &str) -> Result<&[f64], DataViewError>;
    fn field_missing(&self, name: &str) -> Result<&[Option<MissingReason>], DataViewError>;
    fn effective_channel(&self, name: &str) -> Result<EffectiveChannelView<'_>, DataViewError>;
}

/// Read-only contract view over sealed daily style inputs (`DailyStyleInput`).
pub trait DailyStyleInputView {
    fn observations_view(&self) -> &dyn DailyStyleObservationsView;
    fn industries_view(&self) -> &dyn IndustryMembershipView;
    fn estimated_allocation_bytes(&self) -> usize;
}

/// Read-only contract view over a sealed dated E/B/H projection (`DailyStyleProjection`).
pub trait DailyStyleProjectionView {
    fn observations_view(&self) -> &dyn DailyStyleObservationsView;
    fn industries_view(&self) -> &dyn IndustryMembershipView;
    fn eligible_rows(&self) -> &[usize];
    fn held_rows(&self) -> &[usize];
    fn industry_rows(&self) -> &[usize];
    fn benchmark_weights(&self) -> &[f64];
    fn age_eligible(&self) -> &[bool];
    fn suspension_known(&self) -> &[bool];
    fn fingerprint(&self) -> &str;
    fn estimated_allocation_bytes(&self) -> usize;
}

/// Read-only contract view over a sealed termination notice snapshot (`TerminationNoticeSnapshot`).
pub trait TerminationNoticeView {
    fn estimated_allocation_bytes(&self) -> usize;
    fn validate(&self) -> Result<(), DataViewError>;
    fn blocks(&self, symbol: &str, decision_at: Timestamp) -> Result<bool, DataViewError>;
}
