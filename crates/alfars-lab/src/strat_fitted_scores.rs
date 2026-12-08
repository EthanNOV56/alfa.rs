//! Initial-fit diagnostics; only their sealed parent authorizes CR-167 replay.
use super::{LabError, buffer, resource};
use alfars_contracts::market::missing::MissingReason;
use alfars_core::time::TradingDate;

pub(super) const PREDICTION_ROWS: usize = 1024;

// Native values/masks and one simultaneous public projection: Rust optional
// strings plus <=13 ASCII bytes, Python Unicode (96-byte allowance), list
// references and ndarray storage. Row-list/axis headers are separate.
// Arbitrarily many caller-retained copies are outside the task grant, as
// with the existing public projections.
const CELL_BYTES: usize = 256;
const DATE_BYTES: usize = 128;

#[derive(Debug)]
pub(super) struct FittedScores {
    pub(super) dates: Vec<TradingDate>,
    pub(super) values: Vec<f64>,
    pub(super) missing: Vec<Option<MissingReason>>,
    pub(super) summary: serde_json::Value,
}

impl FittedScores {
    // Before returning to Python, only these native arrays and summary exist.
    // Keep allocation_bound below for the later public projection phase.
    pub(super) fn native_allocation_bound(days: usize, assets: usize) -> Result<usize, LabError> {
        days.checked_mul(assets)
            .and_then(|cells| {
                cells.checked_mul(size_of::<f64>() + size_of::<Option<MissingReason>>())
            })
            .and_then(|bytes| bytes.checked_add(days.checked_mul(size_of::<TradingDate>())?))
            .and_then(|bytes| bytes.checked_add(16 * 1024))
            .ok_or_else(|| resource("native fitted-score allocation overflow"))
    }

    pub(super) fn allocation_bound(
        days: usize,
        assets: usize,
        features: usize,
    ) -> Result<usize, LabError> {
        days.checked_mul(assets)
            .and_then(|cells| cells.checked_mul(CELL_BYTES))
            .and_then(|bytes| {
                days.checked_mul(DATE_BYTES)
                    .and_then(|n| bytes.checked_add(n))
            })
            .and_then(|bytes| {
                features
                    .checked_mul(PREDICTION_ROWS * 16)
                    .and_then(|n| bytes.checked_add(n))
            })
            .and_then(|bytes| bytes.checked_add(16 * 1024 * 1024))
            .ok_or_else(|| resource("fitted-score allocation overflow"))
    }

    /// Mask-aware allocation bound (`AF-124`): charges dense native buffers
    /// (`values` + `missing`) for all `days * assets` cells while scaling
    /// public projection overhead (`CELL_BYTES`) by actual `active_cells`,
    /// bounded above by `Self::allocation_bound(days, assets, features)`.
    pub(super) fn allocation_bound_masked(
        days: usize,
        assets: usize,
        active_cells: usize,
        features: usize,
    ) -> Result<usize, LabError> {
        let total_cells = days
            .checked_mul(assets)
            .ok_or_else(|| resource("fitted-score shape overflow"))?;
        let full = Self::allocation_bound(days, assets, features)?;
        if active_cells >= total_cells {
            return Ok(full);
        }
        let native_dense = total_cells
            .checked_mul(size_of::<f64>() + size_of::<Option<MissingReason>>())
            .ok_or_else(|| resource("fitted-score native allocation overflow"))?;
        let active_proj = active_cells
            .checked_mul(CELL_BYTES)
            .ok_or_else(|| resource("fitted-score active projection overflow"))?;
        let masked_total = native_dense
            .checked_add(active_proj)
            .and_then(|bytes| {
                days.checked_mul(DATE_BYTES)
                    .and_then(|n| bytes.checked_add(n))
            })
            .and_then(|bytes| {
                features
                    .checked_mul(PREDICTION_ROWS * 16)
                    .and_then(|n| bytes.checked_add(n))
            })
            .and_then(|bytes| bytes.checked_add(16 * 1024 * 1024))
            .ok_or_else(|| resource("fitted-score masked allocation overflow"))?;
        Ok(masked_total.min(full))
    }

    pub(super) fn new(
        dates: &[TradingDate],
        assets: usize,
        method: &str,
        origin: &str,
    ) -> Result<Self, LabError> {
        let cells = dates
            .len()
            .checked_mul(assets)
            .ok_or_else(|| resource("fitted-score shape overflow"))?;
        let mut values = buffer(cells)?;
        values.resize(cells, f64::NAN);
        let mut missing = buffer(cells)?;
        missing.resize(cells, Some(MissingReason::Missing));
        let mut rows = buffer(dates.len())?;
        rows.extend_from_slice(dates);
        Ok(Self {
            dates: rows,
            values,
            missing,
            summary: serde_json::json!({
                "kind": "fitted_in_sample", "method": method, "origin": origin,
                "fit_window": {"start": dates[0].days(), "end": dates[dates.len()-1].days()},
                "initial_window_index": 0, "lag_sessions": 1,
                "lineage": "parent result: same instruments, factor and Data identities, and initial model/IC window",
                "qualification": "Training-period diagnostic using the initial fitted model or weights and potentially full-fit feature selection; not OOS evidence, admission or standalone execution authority. The sealed parent may authorize retrospective research replay.",
                "source_qualification": if origin.starts_with("experimental_") {
                    "retrospective research under revised Alpha190 numerical policy following 2021 domain inspection; not an untouched holdout"
                } else { "unchanged parent research qualification" },
            }),
        })
    }

    // Only the private, never-exposed native research driver uses this bound.
    // Public replay continues to reserve the independently retained projections.
    #[cfg(test)]
    pub(super) fn native_retained_bytes(&self) -> Result<usize, LabError> {
        let planes = [
            (self.values.capacity(), size_of::<f64>()),
            (self.missing.capacity(), size_of::<Option<MissingReason>>()),
            (self.dates.capacity(), size_of::<TradingDate>()),
        ]
        .into_iter()
        .try_fold(0usize, |total, (capacity, size)| {
            capacity
                .checked_mul(size)
                .and_then(|bytes| total.checked_add(bytes))
                .ok_or_else(|| resource("native fitted retained planes overflow"))
        })?;
        alfars_core::codec::canonical_json::canonical_json_exact_len(&self.summary)
            .map_err(resource)?
            .checked_mul(8)
            .and_then(|bytes| bytes.checked_add(planes))
            .ok_or_else(|| resource("native fitted retained metadata overflow"))
    }

    pub(super) fn retained_bytes(&self) -> Result<usize, LabError> {
        let planes = self
            .values
            .capacity()
            .max(self.missing.capacity())
            .checked_mul(CELL_BYTES)
            .and_then(|bytes| {
                self.dates
                    .capacity()
                    .checked_mul(DATE_BYTES)
                    .and_then(|n| bytes.checked_add(n))
            })
            .ok_or_else(|| resource("fitted retained planes overflow"))?;
        let metadata = alfars_core::codec::canonical_json::canonical_json_exact_len(&self.summary)
            .map_err(resource)?;
        metadata
            .checked_mul(8)
            .and_then(|n| planes.checked_add(n))
            .ok_or_else(|| resource("fitted retained metadata overflow"))
    }
}
