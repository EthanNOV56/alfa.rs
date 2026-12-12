//! CR-160 sampled Dataset bridge, matching the pinned safe wrapper's defaults.
//!
//! The unsafe boundary removes `8 * training_rows * features` resident raw bytes.
//! All buffers live through synchronous C calls; handles have single RAII owners.
#![allow(
    unsafe_code,
    reason = "LightGBM C-API FFI bridge with RAII Dataset and Training handles"
)]

use std::ffi::{CStr, CString};
use std::ptr;

use lightgbm3_sys as ffi;

use super::FeatureColumnSource;
use super::params::{LgbmTrainingDecl, native_lightgbm_parameters};
use crate::error::{StratError, StratStage};

/// Row block size used for bounded streaming prediction and dataset pushes.
pub const FEATURE_BLOCK_ROWS: usize = 4096;

fn invalid(detail: impl std::fmt::Display) -> StratError {
    StratError::Model {
        detail: format!("bounded native LightGBM: {detail}"),
    }
}

fn checked(code: i32) -> Result<(), StratError> {
    if code == 0 {
        return Ok(());
    }
    // SAFETY: `LGBM_GetLastError` returns either null or a valid NUL-terminated thread-local C string.
    let ptr = unsafe { ffi::LGBM_GetLastError() };
    if ptr.is_null() {
        return Err(invalid(format!(
            "LightGBM C API returned error code {code} with null error message"
        )));
    }
    // SAFETY: `ptr` is non-null, valid, and NUL-terminated for the duration of this borrow on the current thread.
    let error = unsafe { CStr::from_ptr(ptr) };
    Err(invalid(error.to_string_lossy()))
}

struct Dataset(ffi::DatasetHandle);
impl Drop for Dataset {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: this is the sole owner of a live Dataset handle.
            unsafe {
                ffi::LGBM_DatasetFree(self.0);
            }
        }
    }
}

struct Training<'a> {
    handle: ffi::BoosterHandle,
    dataset: &'a Dataset,
}
impl Drop for Training<'_> {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: sole owner; the borrowed Dataset necessarily outlives it.
            unsafe {
                ffi::LGBM_BoosterFree(self.handle);
            }
        }
    }
}

/// Empty parameters reproduce `Dataset::from_slice`, independently of Booster seed.
fn sample_indices(rows: i32) -> Result<Vec<i32>, StratError> {
    let mut count = 0;
    // SAFETY: valid terminated parameters and writable count; no ownership transfer.
    checked(unsafe { ffi::LGBM_GetSampleCount(rows, c"".as_ptr(), &mut count) })?;
    if count <= 0 || count > rows || count > 200_000 {
        return Err(invalid("unexpected default sample count"));
    }
    let mut result = vec![0_i32; count as usize];
    let mut actual = 0;
    // SAFETY: buffer has the exact capacity queried above and remains alive.
    checked(unsafe {
        ffi::LGBM_SampleIndices(rows, c"".as_ptr(), result.as_mut_ptr().cast(), &mut actual)
    })?;
    if actual != count
        || result.iter().any(|row| *row < 0 || *row >= rows)
        || result.windows(2).any(|pair| pair[0] >= pair[1])
    {
        return Err(invalid("native sample indices differ in shape or order"));
    }
    Ok(result)
}

fn dataset(
    columns: &dyn FeatureColumnSource,
    rows: &[usize],
    labels: &[f32],
    features: usize,
) -> Result<Dataset, StratError> {
    if features == 0 {
        return Err(invalid("feature count must be > 0"));
    }
    let total_rows = columns.rows();
    let nrows = i32::try_from(rows.len()).map_err(invalid)?;
    let width = i32::try_from(features).map_err(invalid)?;
    if nrows == 0
        || labels.len() != rows.len()
        || labels.iter().any(|v| !v.is_finite())
        || rows.last().is_some_and(|row| *row >= total_rows)
        || rows.windows(2).any(|pair| pair[0] >= pair[1])
    {
        return Err(invalid(
            "training row/label shape, order or values are invalid",
        ));
    }
    let samples = sample_indices(nrows)?;
    let sampled_rows: Vec<_> = samples.iter().map(|row| rows[*row as usize]).collect();
    let mut values = Vec::with_capacity(features);
    let mut indices = Vec::with_capacity(features);
    let mut counts = Vec::with_capacity(features);
    for feature in 0..features {
        let mut column_values = Vec::new();
        let mut column_indices = Vec::new();
        column_values
            .try_reserve_exact(samples.len())
            .map_err(invalid)?;
        column_indices
            .try_reserve_exact(samples.len())
            .map_err(invalid)?;
        let mut last_pos: Option<usize> = None;
        let mut gather_err: Option<&'static str> = None;
        columns.gather_column(feature, &sampled_rows, &mut |position, value| {
            if gather_err.is_some() {
                return;
            }
            if position >= samples.len() {
                gather_err = Some("gather_column yielded out-of-bounds sample position");
                return;
            }
            if last_pos.is_some_and(|prev| position <= prev) {
                gather_err =
                    Some("gather_column yielded duplicate or non-monotonic sample position");
                return;
            }
            last_pos = Some(position);
            // Official CreateFromMat uses sampled-row-relative sparse indices.
            if value.abs() > 1e-35 || value.is_nan() {
                if column_values.len() >= samples.len() {
                    gather_err = Some("gather_column exceeded sampled row capacity");
                    return;
                }
                column_values.push(value);
                column_indices.push(position as i32);
            }
        })?;
        if let Some(detail) = gather_err {
            return Err(invalid(detail));
        }
        counts.push(i32::try_from(column_values.len()).map_err(invalid)?);
        values.push(column_values);
        indices.push(column_indices);
    }
    let mut value_pointers: Vec<_> = values.iter_mut().map(|v| v.as_mut_ptr()).collect();
    let mut index_pointers: Vec<_> = indices.iter_mut().map(|v| v.as_mut_ptr()).collect();
    let mut output = Dataset(ptr::null_mut());
    // SAFETY: arrays have width entries, per-column lengths match counts, sample
    // indices are strictly monotonic and bounded by samples.len(); synchronous
    // construction copies into the owned Dataset with num_threads=1.
    checked(unsafe {
        ffi::LGBM_DatasetCreateFromSampledColumn(
            value_pointers.as_mut_ptr(),
            index_pointers.as_mut_ptr(),
            width,
            counts.as_ptr(),
            samples.len() as i32,
            nrows,
            i64::from(nrows),
            c"num_threads=1".as_ptr(),
            &mut output.0,
        )
    })?;
    if output.0.is_null() {
        return Err(invalid("Dataset construction returned null"));
    }
    drop((
        values,
        indices,
        value_pointers,
        index_pointers,
        counts,
        samples,
        sampled_rows,
    ));
    let mut pushed: i32 = 0;
    for rows_block in rows.chunks(FEATURE_BLOCK_ROWS) {
        let block = columns.read_rows(rows_block)?;
        let expected = rows_block
            .len()
            .checked_mul(features)
            .ok_or_else(|| invalid("feature block size overflow"))?;
        if block.len() != expected {
            return Err(invalid(format!(
                "read_rows returned {} cells, expected {} ({} rows x {} features)",
                block.len(),
                expected,
                rows_block.len(),
                features
            )));
        }
        let block_rows = i32::try_from(rows_block.len()).map_err(invalid)?;
        // SAFETY: contiguous FLOAT64 row-major block has verified block_rows*width cells;
        // disjoint consecutive pushes fill exactly the allocated Dataset rows.
        checked(unsafe {
            ffi::LGBM_DatasetPushRows(
                output.0,
                block.as_ptr().cast(),
                ffi::C_API_DTYPE_FLOAT64 as i32,
                block_rows,
                width,
                pushed,
            )
        })?;
        pushed = pushed
            .checked_add(block_rows)
            .ok_or_else(|| invalid("pushed row count overflow"))?;
    }
    if pushed != nrows {
        return Err(invalid("incomplete Dataset population"));
    }
    // SAFETY: labels are finite FLOAT32 and have exactly the Dataset row count.
    checked(unsafe {
        ffi::LGBM_DatasetSetField(
            output.0,
            c"label".as_ptr(),
            labels.as_ptr().cast(),
            nrows,
            ffi::C_API_DTYPE_FLOAT32 as i32,
        )
    })?;
    Ok(output)
}

fn train(
    declaration: &LgbmTrainingDecl,
    dataset: &Dataset,
    features: usize,
) -> Result<(Vec<u8>, Vec<f64>), StratError> {
    let parameters = native_lightgbm_parameters(declaration)?;
    let iterations = parameters["num_iterations"].as_i64().unwrap_or(100);
    let encoded = parameters
        .as_object()
        .ok_or_else(|| invalid("native LightGBM parameters must be a JSON object"))?
        .iter()
        .map(|(key, value)| format!("{key}={value}"))
        .collect::<Vec<_>>()
        .join(" ");
    let encoded = CString::new(encoded).map_err(invalid)?;
    let mut training = Training {
        handle: ptr::null_mut(),
        dataset,
    };
    // SAFETY: the borrowed Dataset stays alive; parameter string is terminated.
    checked(unsafe {
        ffi::LGBM_BoosterCreate(training.dataset.0, encoded.as_ptr(), &mut training.handle)
    })?;
    if training.handle.is_null() {
        return Err(invalid("training returned a null Booster"));
    }
    for _ in 1..=iterations {
        let mut finished = 0;
        // SAFETY: live exclusive Booster and writable completion flag.
        checked(unsafe { ffi::LGBM_BoosterUpdateOneIter(training.handle, &mut finished) })?;
        if finished != 0 {
            break;
        }
    }
    let mut length = 0;
    // SAFETY: the official size-query protocol writes only length for a zero buffer.
    checked(unsafe {
        ffi::LGBM_BoosterSaveModelToString(
            training.handle,
            0,
            -1,
            0,
            0,
            &mut length,
            ptr::null_mut(),
        )
    })?;
    let size = usize::try_from(length).map_err(invalid)?;
    if size == 0 {
        return Err(invalid("empty native model"));
    }
    if size - 1 > declaration.max_model_bytes_per_window {
        return Err(StratError::ResourceLimit {
            requested: (size - 1) as u64,
            limit: declaration.max_model_bytes_per_window as u64,
            stage: StratStage::ModelPersistence,
        });
    }
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(size).map_err(invalid)?;
    bytes.resize(size, 0);
    let mut actual = 0;
    // SAFETY: buffer size is the native query result including trailing NUL.
    checked(unsafe {
        ffi::LGBM_BoosterSaveModelToString(
            training.handle,
            0,
            -1,
            0,
            length,
            &mut actual,
            bytes.as_mut_ptr().cast(),
        )
    })?;
    if actual != length || bytes.last() != Some(&0) {
        return Err(invalid("native model length or terminator changed"));
    }
    bytes.pop();
    std::str::from_utf8(&bytes).map_err(invalid)?;
    if bytes.contains(&0) {
        return Err(invalid("embedded model terminator"));
    }
    let mut width = 0;
    // SAFETY: live owned Booster and writable feature-count output.
    checked(unsafe { ffi::LGBM_BoosterGetNumFeature(training.handle, &mut width) })?;
    if usize::try_from(width).ok() != Some(features) {
        return Err(invalid("trained model feature count mismatch"));
    }
    let mut importance = Vec::new();
    importance.try_reserve_exact(features).map_err(invalid)?;
    importance.resize(features, 0.0_f64);
    // SAFETY: exact-width writable f64 buffer; the live Booster owns the full
    // precision gains. Iteration 0 matches the pinned safe wrapper. Restoring
    // model text would round these gains, although predictions remain exact.
    checked(unsafe {
        ffi::LGBM_BoosterFeatureImportance(
            training.handle,
            0,
            ffi::C_API_FEATURE_IMPORTANCE_GAIN as i32,
            importance.as_mut_ptr(),
        )
    })?;
    if importance.iter().any(|value| !value.is_finite()) {
        return Err(invalid("trained model importance is nonfinite"));
    }
    Ok((bytes, importance))
}

/// Construct C-API dataset column-by-column from `FeatureColumnSource`, train the LightGBM
/// booster, serialize model text within `declaration.max_model_bytes_per_window`, extract gain
/// feature importances, and drop all native training handles before returning.
pub(super) fn train_columns_raw(
    declaration: &LgbmTrainingDecl,
    columns: &dyn FeatureColumnSource,
    rows: &[usize],
    labels: &[f32],
) -> Result<(Vec<u8>, Vec<f64>), StratError> {
    let features = columns.features();
    if features == 0 {
        return Err(invalid("feature count must be > 0"));
    }
    let dataset = dataset(columns, rows, labels, features)?;
    train(declaration, &dataset, features)
}

/// Logical owned bytes, excluding undocumented native allocator overhead (A-33).
/// Dataset bins use a conservative four bytes/cell. Learner vectors use 128/row.
pub fn training_allocation(rows: usize, features: usize, histogram_mb: usize) -> Option<usize> {
    if rows > i32::MAX as usize || features == 0 || features > i32::MAX as usize {
        return None;
    }
    let bins = rows.checked_mul(features)?.checked_mul(4)?;
    let sample = rows
        .min(200_000)
        .checked_mul(features)?
        .checked_mul(12)?
        .checked_add(features.checked_mul(80)?)?
        .checked_add(rows.min(200_000).checked_mul(12)?)?;
    let blocks = FEATURE_BLOCK_ROWS
        .checked_mul(features)?
        .checked_mul(8)?
        .checked_add(FEATURE_BLOCK_ROWS * 32 + 64 * 1024)?;
    let learner = rows
        .checked_mul(128)?
        .checked_add(histogram_mb.checked_mul(1024 * 1024)?)?;
    bins.checked_add(sample.max(blocks).max(learner))?
        .checked_add(rows.checked_mul(12)?)
        .and_then(|owned| owned.checked_add(features.checked_mul(8)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MemoryColumns {
        cols: Vec<Vec<f64>>,
        rows: usize,
    }

    impl FeatureColumnSource for MemoryColumns {
        fn features(&self) -> usize {
            self.cols.len()
        }

        fn rows(&self) -> usize {
            self.rows
        }

        fn validate(&self) -> Result<(), StratError> {
            Ok(())
        }

        fn gather_column(
            &self,
            feature: usize,
            rows: &[usize],
            consume: &mut dyn FnMut(usize, f64),
        ) -> Result<(), StratError> {
            let col = self
                .cols
                .get(feature)
                .ok_or_else(|| invalid("feature oob"))?;
            for (pos, &row) in rows.iter().enumerate() {
                let value = *col.get(row).ok_or_else(|| invalid("row oob"))?;
                consume(pos, value);
            }
            Ok(())
        }

        fn read_rows(&self, rows: &[usize]) -> Result<Vec<f64>, StratError> {
            let mut out = Vec::with_capacity(rows.len() * self.cols.len());
            for &row in rows {
                for col in &self.cols {
                    out.push(*col.get(row).ok_or_else(|| invalid("row oob"))?);
                }
            }
            Ok(out)
        }
    }

    #[test]
    fn native_ffi_error_raii_cleanup_and_allocation_bounds_offline() {
        let rows: Vec<usize> = (0..128).collect();
        let col0: Vec<f64> = (0..128).map(|i| i as f64 / 128.0).collect();
        let col1: Vec<f64> = (0..128).map(|i| (i % 7) as f64).collect();
        let labels: Vec<f32> = (0..128)
            .map(|i| (i as f32 / 128.0) + (i % 7) as f32 * 0.05)
            .collect();
        let cols = MemoryColumns {
            cols: vec![col0, col1],
            rows: 128,
        };
        let owned = dataset(&cols, &rows, &labels, cols.features()).unwrap();
        // SAFETY: valid finite labels and exact row count; invalid field name must fail cleanly.
        let code = unsafe {
            ffi::LGBM_DatasetSetField(
                owned.0,
                c"unsupported-field".as_ptr(),
                labels.as_ptr().cast(),
                labels.len() as i32,
                ffi::C_API_DTYPE_FLOAT32 as i32,
            )
        };
        assert!(checked(code).is_err());
        drop(owned);
        let successor = dataset(&cols, &rows, &labels, cols.features()).unwrap();
        drop(successor);

        let sample = sample_indices(128).unwrap();
        assert_eq!(sample.len(), 128);
        assert!(sample.windows(2).all(|pair| pair[0] < pair[1]));

        assert!(training_allocation(128, 2, 32).is_some());
        assert!(training_allocation(usize::MAX, 2, 32).is_none());
        assert!(training_allocation(128, 0, 32).is_none());
    }

    #[derive(Clone, Copy)]
    enum FaultyMode {
        ZeroFeatures,
        ShortReadRows,
        GatherOutOfBounds,
        GatherDuplicate,
        GatherNonMonotonic,
    }

    struct FaultyColumns {
        mode: FaultyMode,
        rows: usize,
    }

    impl FeatureColumnSource for FaultyColumns {
        fn features(&self) -> usize {
            match self.mode {
                FaultyMode::ZeroFeatures => 0,
                _ => 2,
            }
        }

        fn rows(&self) -> usize {
            self.rows
        }

        fn validate(&self) -> Result<(), StratError> {
            Ok(())
        }

        fn gather_column(
            &self,
            _feature: usize,
            rows: &[usize],
            consume: &mut dyn FnMut(usize, f64),
        ) -> Result<(), StratError> {
            match self.mode {
                FaultyMode::GatherOutOfBounds => {
                    consume(rows.len(), 1.0);
                }
                FaultyMode::GatherDuplicate => {
                    consume(0, 1.0);
                    consume(0, 2.0);
                }
                FaultyMode::GatherNonMonotonic => {
                    consume(2, 1.0);
                    consume(1, 2.0);
                }
                FaultyMode::ZeroFeatures | FaultyMode::ShortReadRows => {
                    for (pos, &row) in rows.iter().enumerate() {
                        consume(pos, row as f64 / self.rows as f64);
                    }
                }
            }
            Ok(())
        }

        fn read_rows(&self, rows: &[usize]) -> Result<Vec<f64>, StratError> {
            match self.mode {
                FaultyMode::ShortReadRows => Ok(vec![0.0; rows.len()]),
                _ => Ok(vec![0.0; rows.len() * self.features()]),
            }
        }
    }

    #[test]
    fn ffi_rejects_zero_features_short_read_rows_and_malformed_gather_positions() {
        let rows: Vec<usize> = (0..64).collect();
        let labels: Vec<f32> = (0..64).map(|i| i as f32 / 64.0).collect();

        for (mode, expected_substr) in [
            (FaultyMode::ZeroFeatures, "feature count must be > 0"),
            (FaultyMode::ShortReadRows, "read_rows returned"),
            (FaultyMode::GatherOutOfBounds, "out-of-bounds"),
            (FaultyMode::GatherDuplicate, "duplicate or non-monotonic"),
            (FaultyMode::GatherNonMonotonic, "duplicate or non-monotonic"),
        ] {
            let src = FaultyColumns { mode, rows: 64 };
            let err = dataset(&src, &rows, &labels, src.features())
                .err()
                .expect("malformed FeatureColumnSource must be rejected cleanly");
            assert!(
                err.to_string().contains(expected_substr),
                "expected error containing {expected_substr:?}, got {err}"
            );
        }
    }
}
