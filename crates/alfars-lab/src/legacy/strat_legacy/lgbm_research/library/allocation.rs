//! A-33: charge owners that coexist, rather than summing successive phases.
use super::{FittedScores, LabError, PREDICTION_ROWS, resource};
use alfars_contracts::market::missing::MissingReason;
use alfars_data::legacy::research::factor_coverage::DailyFactorCoverage;
use alfars_diag::legacy::factor_evidence::LabelMissingReason;

#[derive(Debug, serde::Serialize)]
pub(crate) struct ResearchAllocation {
    pub preparation_retained: usize,
    pub labels: usize,
    pub training: usize,
    pub prediction: usize,
    pub projection: usize,
    pub maximum_training_rows: usize,
}

fn sum(values: &[usize]) -> Result<usize, LabError> {
    values.iter().try_fold(0usize, |total, value| {
        total
            .checked_add(*value)
            .ok_or_else(|| resource("phase allocation overflow"))
    })
}

fn product(count: usize, width: usize) -> Result<usize, LabError> {
    count
        .checked_mul(width)
        .ok_or_else(|| resource("phase allocation overflow"))
}

// Only the DailyFactorInputs research route: full caller/Data owners are
// charged separately. Label digests stream, and the two-channel native panel
// is released before evidence creation. Keep the full public projection below.
fn bounded_labels(coverage: &DailyFactorCoverage) -> Result<usize, LabError> {
    let cells = product(coverage.days.len(), coverage.symbols.len())?;
    let reason = size_of::<Option<MissingReason>>();
    let wire = size_of::<Option<f64>>() + reason;
    let native = size_of::<f64>() + reason;
    let label = size_of::<Option<f64>>() + size_of::<Option<LabelMissingReason>>();
    // Factor wire, two-field projection plus a field scratch, two source wire
    // fields, participation and evidence. Sum conservatively even where the
    // explicit release prevents their simultaneous lifetime.
    let cell_bytes = sum(&[wire, 3 * native, 2 * wire, size_of::<bool>(), label])?;
    sum(&[
        product(cells, cell_bytes.max(128))?,
        product(coverage.days.len(), 4096)?,
        product(coverage.symbols.len(), 8192)?,
        product(
            alfars_core::codec::canonical_json::canonical_json_exact_len(coverage)
                .map_err(resource)?,
            8,
        )?,
        8 * alfars_data::legacy::research::SNAPSHOT_OWNER_MAX_BYTES
            + 2 * alfars_data::legacy::research::SNAPSHOT_DECODE_BYTES,
        1024 * 1024,
    ])
}

#[derive(Debug, serde::Serialize)]
pub(crate) struct BenchmarkAllocation {
    pub preparation_retained: usize,
    pub labels: usize,
    pub finalization: usize,
    pub projection: usize,
}

impl BenchmarkAllocation {
    pub(crate) fn new(
        coverage: &DailyFactorCoverage,
        fit_days: usize,
        windows: usize,
        features: usize,
        acquisition_retained: usize,
    ) -> Result<Self, LabError> {
        let days = coverage.days.len();
        let assets = coverage.symbols.len();
        let cells = product(days, assets)?;
        let members = coverage
            .days
            .iter()
            .try_fold(0usize, |n, day| sum(&[n, day.members]))?;
        let reason = size_of::<Option<MissingReason>>();
        let signal = size_of::<f64>() + reason;
        let label = size_of::<Option<f64>>() + size_of::<Option<LabelMissingReason>>();
        // Window arrays and their simultaneous JSON copies retain the existing
        // per-feature envelope. Metadata also covers axes and row scratch.
        let common = sum(&[
            acquisition_retained,
            product(product(windows, features)?, 512)?,
            product(days, 128)?,
            product(assets, 2048)?,
        ])?;
        let preparation_retained = sum(&[
            common,
            product(
                cells,
                3 * size_of::<f64>() + size_of::<usize>() + reason + size_of::<bool>() + label,
            )?,
        ])?;
        let data = alfars_data::legacy::research::factor_inputs::daily_factor_input_allocation(
            days,
            assets,
            coverage.fields.len(),
            members,
            u64::MAX,
        )
        .map_err(resource)?;
        let labels = sum(&[
            preparation_retained,
            data.try_into().map_err(resource)?,
            bounded_labels(coverage)?,
        ])?;
        // Dropping Data does not drop any of the accumulators, masks or window
        // arrays. Both native fitted owners and OOS outputs coexist with them.
        let finalization = sum(&[
            preparation_retained,
            product(cells, 2 * signal)?,
            product(FittedScores::native_allocation_bound(fit_days, assets)?, 2)?,
        ])?;
        let projection = sum(&[
            common,
            product(cells, 256)?,
            product(FittedScores::allocation_bound(fit_days, assets, 0)?, 2)?,
        ])?;
        Ok(Self {
            preparation_retained,
            labels,
            finalization,
            projection,
        })
    }

    pub(crate) fn peak(&self) -> usize {
        self.labels.max(self.finalization).max(self.projection)
    }

    pub(crate) fn admit(&self, cap: usize) -> Result<(), LabError> {
        for (phase, bytes) in [
            ("benchmark labels", self.labels),
            ("benchmark finalization", self.finalization),
            ("benchmark projection", self.projection),
        ] {
            if bytes > cap {
                return Err(resource(format!(
                    "{phase} phase requires {bytes} bytes; cap {cap}"
                )));
            }
        }
        Ok(())
    }
}

impl ResearchAllocation {
    #[allow(
        clippy::too_many_arguments,
        reason = "Legacy LightGBM memory planner binds coverage, window, and model geometry explicitly"
    )]
    pub(crate) fn new(
        coverage: &DailyFactorCoverage,
        fit_start: usize,
        inference_start: usize,
        cadence: usize,
        features: usize,
        histogram_mb: usize,
        model_bytes: usize,
    ) -> Result<Self, LabError> {
        let days = coverage.days.len();
        let assets = coverage.symbols.len();
        if cadence == 0 || fit_start >= inference_start || inference_start >= days {
            return Err(resource("invalid phase planning windows"));
        }
        let cells = product(days, assets)?;
        let members = coverage.days.iter().try_fold(0usize, |total, day| {
            total
                .checked_add(day.members)
                .ok_or_else(|| resource("membership overflow"))
        })?;
        // Every later training interval contains the earlier one. Warm-up rows
        // and rows after the last refit never enter Dataset construction.
        let last_refit = inference_start + (days - inference_start - 1) / cadence * cadence;
        let maximum_training_rows =
            coverage.days[fit_start..last_refit]
                .iter()
                .try_fold(0usize, |total, day| {
                    total
                        .checked_add(day.members)
                        .ok_or_else(|| resource("training rows overflow"))
                })?;
        let native_training =
            alfars_strat::training_allocation(maximum_training_rows, features, histogram_mb)
                .ok_or_else(|| resource("native training dimension/allowance overflow"))?;
        let reason = size_of::<Option<MissingReason>>();
        let signal = size_of::<f64>() + reason;
        let label = size_of::<Option<f64>>() + size_of::<Option<LabelMissingReason>>();
        // Existing bounded source/declaration envelope, axis and lineage
        // copies, plus a measured allowance for extended coverage metadata.
        let common = sum(&[
            40 * 1024 * 1024,
            product(days, 128)?,
            product(assets, 2048)?,
            product(
                alfars_core::codec::canonical_json::canonical_json_exact_len(coverage)
                    .map_err(resource)?,
                8,
            )?,
        ])?;
        let membership = product(members, size_of::<usize>() + size_of::<bool>())?;
        // Hard/zero masks, rank sum/count and the retained label. One feature's
        // scratch and Data are added separately by the unchanged Expr guard.
        let preparation_retained = sum(&[
            common,
            membership,
            product(
                cells,
                reason + size_of::<bool>() + size_of::<f64>() + size_of::<usize>() + label,
            )?,
        ])?;
        let data = alfars_data::legacy::research::factor_inputs::daily_factor_input_allocation(
            days,
            assets,
            coverage.fields.len(),
            members,
            u64::MAX,
        )
        .map_err(resource)?;
        // This research call always supplies bounded DailyFactorInputs.
        let labels = sum(&[
            preparation_retained,
            data.try_into().map_err(resource)?,
            bounded_labels(coverage)?,
        ])?;
        let fitted_native =
            FittedScores::native_allocation_bound(inference_start - fit_start, assets)?;
        // Native fitting retains the baseline, hard masks and compact f64
        // member targets. Label evidence and OOS predictions live in held
        // private files; fitted and dense OOS scores are allocated afterward.
        // training_allocation includes each fit's row indices and f32 labels.
        let fit_retained = sum(&[
            common,
            membership,
            model_bytes,
            product(
                cells,
                reason + signal + size_of::<Option<LabelMissingReason>>(),
            )?,
            product(members, size_of::<f64>())?,
            2 * 64 * 1024,
        ])?;
        let training = sum(&[fit_retained, native_training])?;
        let window_prediction = sum(&[
            fit_retained,
            product(maximum_training_rows, size_of::<usize>() + size_of::<f32>())?,
            product(cadence.min(days), product(assets, size_of::<f64>())?)?,
            product(
                features,
                alfars_strat::FEATURE_BLOCK_ROWS * size_of::<f64>(),
            )?,
            product(features, PREDICTION_ROWS * 16)?,
            16 * 1024 * 1024,
        ])?;
        let final_prediction = sum(&[
            common,
            membership,
            model_bytes,
            fitted_native,
            // Exact-size restoration retains the original masks and identity.
            product(cells, reason + label + 2 * signal)?,
            product(features, PREDICTION_ROWS * 16)?,
            16 * 1024 * 1024,
        ])?;
        let spill_preparation = sum(&[
            common,
            membership,
            model_bytes,
            product(cells, reason + label + signal)?,
            product(members, size_of::<f64>())?,
            2 * 64 * 1024,
        ])?;
        let prediction = window_prediction
            .max(final_prediction)
            .max(spill_preparation);
        // Retain both existing public projection allowances. Neither public
        // result exists while native training or Data/Expr work is running.
        let projection = sum(&[
            common,
            model_bytes,
            product(cells, 256)?,
            FittedScores::allocation_bound(inference_start - fit_start, assets, features)?,
        ])?;
        Ok(Self {
            preparation_retained,
            labels,
            training,
            prediction,
            projection,
            maximum_training_rows,
        })
    }

    pub(crate) fn peak(&self) -> usize {
        self.labels
            .max(self.training)
            .max(self.prediction)
            .max(self.projection)
    }

    pub(crate) fn admit(&self, cap: usize) -> Result<(), LabError> {
        for (phase, bytes) in [
            ("labels", self.labels),
            ("training", self.training),
            ("prediction", self.prediction),
            ("projection", self.projection),
        ] {
            if bytes > cap {
                return Err(resource(format!(
                    "{phase} phase requires {bytes} bytes; cap {cap}"
                )));
            }
        }
        Ok(())
    }
}
