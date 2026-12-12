//! CR-166: sealed dated E/B/H projection. No market observations enter from callers.
use super::*;
use crate::legacy::research::pit_neutral_snapshots::{
    BenchmarkUniverseSnapshot, DailyReturnSnapshot, IndustryMembershipSnapshot,
};

#[derive(Debug)]
pub struct DailyStyleProjection {
    pub(super) observations: DailyStyleObservations,
    pub(super) benchmark: BenchmarkUniverseSnapshot,
    pub(super) industries: IndustryMembershipSnapshot,
    pub(super) eligible_rows: Vec<usize>,
    pub(super) held_rows: Vec<usize>,
    pub(super) industry_rows: Vec<usize>,
    pub(super) benchmark_weights: Vec<f64>,
    pub(super) age_eligible: Vec<bool>,
    pub(super) fingerprint: String,
    pub(super) estimated_allocation_bytes: usize,
}

impl DailyStyleProjection {
    pub fn observations(&self) -> &DailyStyleObservations {
        &self.observations
    }
    pub fn benchmark_universe(&self) -> &BenchmarkUniverseSnapshot {
        &self.benchmark
    }
    pub fn industries(&self) -> &IndustryMembershipSnapshot {
        &self.industries
    }
    pub fn eligible_rows(&self) -> &[usize] {
        &self.eligible_rows
    }
    pub fn held_rows(&self) -> &[usize] {
        &self.held_rows
    }
    pub fn industry_rows(&self) -> &[usize] {
        &self.industry_rows
    }
    pub fn benchmark_weights(&self) -> &[f64] {
        &self.benchmark_weights
    }
    pub fn age_eligible(&self) -> &[bool] {
        &self.age_eligible
    }
    pub fn suspension_known(&self) -> &[bool] {
        &self
            .observations
            .suspension_support
            .as_ref()
            .expect("projection support")
            .known
    }
    pub fn fingerprint(&self) -> &str {
        &self.fingerprint
    }
    pub fn estimated_allocation_bytes(&self) -> usize {
        self.estimated_allocation_bytes
    }
    pub fn daily_returns_for_assets(
        &self,
        assets: &[u64],
        lookback: usize,
        minimum: usize,
        cap: usize,
    ) -> Result<DailyReturnSnapshot, DataError> {
        super::super::pit_neutral_snapshots::style_projection_returns(
            self, assets, lookback, minimum, cap,
        )
    }
}

impl alfars_contracts::market::data_views::DailyStyleProjectionView for DailyStyleProjection {
    fn observations_view(
        &self,
    ) -> &dyn alfars_contracts::market::data_views::DailyStyleObservationsView {
        self.observations()
    }

    fn industries_view(&self) -> &dyn alfars_contracts::market::data_views::IndustryMembershipView {
        self.industries()
    }

    fn eligible_rows(&self) -> &[usize] {
        self.eligible_rows()
    }

    fn held_rows(&self) -> &[usize] {
        self.held_rows()
    }

    fn industry_rows(&self) -> &[usize] {
        self.industry_rows()
    }

    fn benchmark_weights(&self) -> &[f64] {
        self.benchmark_weights()
    }

    fn age_eligible(&self) -> &[bool] {
        self.age_eligible()
    }

    fn suspension_known(&self) -> &[bool] {
        self.suspension_known()
    }

    fn fingerprint(&self) -> &str {
        self.fingerprint()
    }

    fn estimated_allocation_bytes(&self) -> usize {
        self.estimated_allocation_bytes()
    }
}
