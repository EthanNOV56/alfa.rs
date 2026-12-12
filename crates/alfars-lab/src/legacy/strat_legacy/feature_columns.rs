//! CR-160 process-owned disk feature staging for L3 `alfars-lab` research runs.
//!
//! Relocated out of pure-compute L2 `alfars-strat` under ADR-011 Stage 1b; implements
//! `alfars_strat::lgbm::FeatureColumnSource` so L2 LightGBM C-API dataset assembly stays
//! 100% disk-I/O-free. These scratch files confer no restart authority.

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

use alfars_persistence::fs::scratch::ScratchDirectory;
use alfars_strat::lgbm::FeatureColumnSource;
use alfars_strat::{FEATURE_BLOCK_ROWS, StratError};

const IO_BYTES: usize = 64 * 1024;
const SCRATCH_PREFIX: &str = "research-columns-";

fn invalid(detail: impl std::fmt::Display) -> StratError {
    StratError::InvalidRequest {
        detail: format!("private feature staging: {detail}"),
    }
}

/// Handles, rather than paths supplied by a caller, authorize subsequent reads.
/// Files precede the directory so Windows closes every handle before removal.
pub(crate) struct FeatureColumns {
    columns: Vec<Option<File>>,
    orders: Vec<Option<(File, usize)>>,
    directory: ScratchDirectory,
    rows: usize,
    sealed: bool,
}

impl FeatureColumns {
    pub(crate) fn new(root: &Path, rows: usize, features: usize) -> Result<Self, StratError> {
        if rows == 0 || features == 0 || rows.checked_mul(8).is_none() {
            return Err(invalid("empty or overflowing dimensions"));
        }
        let directory = ScratchDirectory::new(root, SCRATCH_PREFIX).map_err(invalid)?;
        Ok(Self {
            columns: (0..features).map(|_| None).collect(),
            orders: (0..features).map(|_| None).collect(),
            directory,
            rows,
            sealed: false,
        })
    }

    pub(crate) fn features(&self) -> usize {
        self.columns.len()
    }

    /// Process-owned auxiliary staging shares the same guarded directory and
    /// lifetime as these columns; it never confers restart/import authority.
    pub(crate) fn scratch_file(&self) -> Result<File, StratError> {
        self.directory.anonymous_file().map_err(invalid)
    }

    pub(crate) fn write_column(
        &mut self,
        feature: usize,
        values: impl ExactSizeIterator<Item = f64>,
    ) -> Result<(), StratError> {
        if self.sealed
            || feature >= self.features()
            || self.columns[feature].is_some()
            || values.len() != self.rows
        {
            return Err(invalid("column shape or write ownership differs"));
        }
        let mut file = self.directory.anonymous_file().map_err(invalid)?;
        {
            let mut output = BufWriter::with_capacity(IO_BYTES, &mut file);
            for value in values {
                if value.is_infinite() {
                    return Err(invalid("infinite feature value"));
                }
                output.write_all(&value.to_le_bytes()).map_err(invalid)?;
            }
            output.flush().map_err(invalid)?;
        }
        if file.metadata().map_err(invalid)?.len() != (self.rows as u64) * 8 {
            return Err(invalid("incomplete column write"));
        }
        self.columns[feature] = Some(file);
        Ok(())
    }

    pub(crate) fn seal(&mut self) -> Result<(), StratError> {
        self.validate()?;
        if self.columns.iter().any(Option::is_none) {
            return Err(invalid("incomplete feature roster"));
        }
        self.sealed = true;
        Ok(())
    }

    fn reader(&self, feature: usize) -> Result<BufReader<&File>, StratError> {
        let file = self
            .columns
            .get(feature)
            .and_then(Option::as_ref)
            .ok_or_else(|| invalid("unwritten feature"))?;
        if !self.sealed || file.metadata().map_err(invalid)?.len() != (self.rows as u64) * 8 {
            return Err(invalid("unsealed or truncated feature"));
        }
        let mut reader = BufReader::with_capacity(IO_BYTES, file);
        reader.seek(SeekFrom::Start(0)).map_err(invalid)?;
        Ok(reader)
    }

    pub(crate) fn read_column(&self, feature: usize) -> Result<Vec<f64>, StratError> {
        self.validate()?;
        let mut reader = self.reader(feature)?;
        let mut values = Vec::new();
        values.try_reserve_exact(self.rows).map_err(invalid)?;
        for _ in 0..self.rows {
            let mut bytes = [0; 8];
            reader.read_exact(&mut bytes).map_err(invalid)?;
            values.push(f64::from_le_bytes(bytes));
        }
        Ok(values)
    }

    /// Gather one column in increasing row order without an intermediate matrix.
    fn gather_column_impl(
        &self,
        feature: usize,
        rows: &[usize],
        consume: &mut dyn FnMut(usize, f64),
    ) -> Result<(), StratError> {
        if rows.last().is_some_and(|row| *row >= self.rows)
            || rows.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err(invalid(
                "gather rows must be in bounds and strictly increasing",
            ));
        }
        let mut reader = self.reader(feature)?;
        let mut next = 0usize;
        for (offset, &row) in rows.iter().enumerate() {
            let skip = i64::try_from((row - next) * 8).map_err(invalid)?;
            reader.seek_relative(skip).map_err(invalid)?;
            let mut bytes = [0; 8];
            reader.read_exact(&mut bytes).map_err(invalid)?;
            consume(offset, f64::from_le_bytes(bytes));
            next = row + 1;
        }
        Ok(())
    }

    pub(crate) fn read_rows(&self, rows: &[usize]) -> Result<Vec<f64>, StratError> {
        if rows.is_empty() || rows.len() > FEATURE_BLOCK_ROWS {
            return Err(invalid("row block exceeds private reader limit"));
        }
        let size = rows
            .len()
            .checked_mul(self.features())
            .ok_or_else(|| invalid("block overflow"))?;
        let mut values = Vec::new();
        values.try_reserve_exact(size).map_err(invalid)?;
        values.resize(size, f64::NAN);
        let features = self.features();
        for feature in 0..features {
            self.gather_column_impl(feature, rows, &mut |row, value| {
                values[row * features + feature] = value;
            })?;
        }
        Ok(values)
    }

    pub(crate) fn write_order(&mut self, feature: usize, order: &[u32]) -> Result<(), StratError> {
        if !self.sealed
            || feature >= self.features()
            || self.orders[feature].is_some()
            || order.len() > self.rows
            || order.iter().any(|row| *row as usize >= self.rows)
        {
            return Err(invalid("sorted order shape or ownership differs"));
        }
        let mut file = self.directory.anonymous_file().map_err(invalid)?;
        {
            let mut writer = BufWriter::with_capacity(IO_BYTES, &mut file);
            for row in order {
                writer.write_all(&row.to_le_bytes()).map_err(invalid)?;
            }
            writer.flush().map_err(invalid)?;
        }
        self.orders[feature] = Some((file, order.len()));
        Ok(())
    }

    pub(crate) fn read_order(&self, feature: usize) -> Result<Vec<u32>, StratError> {
        self.validate()?;
        let (file, count) = self
            .orders
            .get(feature)
            .and_then(Option::as_ref)
            .ok_or_else(|| invalid("unwritten sorted order"))?;
        if file.metadata().map_err(invalid)?.len() != (*count as u64) * 4 {
            return Err(invalid("truncated sorted order"));
        }
        let mut reader = BufReader::with_capacity(IO_BYTES, file);
        reader.seek(SeekFrom::Start(0)).map_err(invalid)?;
        let mut result = Vec::new();
        result.try_reserve_exact(*count).map_err(invalid)?;
        for _ in 0..*count {
            let mut bytes = [0; 4];
            reader.read_exact(&mut bytes).map_err(invalid)?;
            result.push(u32::from_le_bytes(bytes));
        }
        Ok(result)
    }

    pub(crate) fn validate(&self) -> Result<(), StratError> {
        self.directory.validate().map_err(invalid)
    }
}

impl FeatureColumnSource for FeatureColumns {
    fn features(&self) -> usize {
        self.features()
    }

    fn rows(&self) -> usize {
        self.rows
    }

    fn validate(&self) -> Result<(), StratError> {
        self.validate()
    }

    fn gather_column(
        &self,
        feature: usize,
        rows: &[usize],
        consume: &mut dyn FnMut(usize, f64),
    ) -> Result<(), StratError> {
        self.gather_column_impl(feature, rows, consume)
    }

    fn read_rows(&self, rows: &[usize]) -> Result<Vec<f64>, StratError> {
        self.read_rows(rows)
    }
}

#[cfg(test)]
mod bounded_real_tests {
    //! Genuine Data witnesses for storage and native construction, not strategy returns.
    use std::collections::BTreeMap;
    use std::path::PathBuf;

    use super::*;
    use alfars_core::time::Date;
    use alfars_data::{FieldName, Master, SyncMode};
    use alfars_strat::{
        LgbmTrainingDecl, NATIVE_LGBM_PACKAGE_VERSION, ResearchLgbmParams, fit_native_columns,
        fit_predict_research, native_lightgbm_parameters, training_allocation,
    };

    fn evidence() -> PathBuf {
        PathBuf::from(std::env::var_os("ALFARS_TEST_BOUNDED_TRAINING_DIR").unwrap())
    }

    fn declaration() -> LgbmTrainingDecl {
        LgbmTrainingDecl {
            cadence_days: 6,
            parameters: BTreeMap::from(
                [
                    ("objective", "regression"),
                    ("metric", "l2"),
                    ("boosting_type", "gbdt"),
                    ("num_leaves", "7"),
                    ("max_depth", "3"),
                    ("learning_rate", "0.05"),
                    ("n_estimators", "8"),
                    ("min_data_in_leaf", "20"),
                    ("feature_fraction", "1.0"),
                    ("bagging_fraction", "1.0"),
                    ("bagging_freq", "0"),
                    ("lambda_l1", "0.0"),
                    ("lambda_l2", "0.0"),
                    ("max_bin", "255"),
                    ("deterministic", "true"),
                    ("force_col_wise", "true"),
                ]
                .map(|(key, value)| (key.into(), value.into())),
            ),
            seed: 17,
            num_threads: 1,
            histogram_pool_size_mb: 32,
            package_version: NATIVE_LGBM_PACKAGE_VERSION.into(),
            producer_code_hash: "bounded-real-witness".into(),
            max_model_bytes_per_window: 4 * 1024 * 1024,
            max_artifact_series_bytes: 32 * 1024 * 1024,
        }
    }

    #[test]
    #[ignore = "requires retained genuine CR-156 Data exports"]
    fn strat_disk_features_real() {
        let root = evidence();
        let source = PathBuf::from(std::env::var_os("ALFARS_TEST_FITTED_REFERENCE_DIR").unwrap());
        let meta: serde_json::Value =
            serde_json::from_slice(&std::fs::read(source.join("metadata.json")).unwrap()).unwrap();
        let bytes =
            std::fs::read(source.join(meta["features"][0]["values_file"].as_str().unwrap()))
                .unwrap();
        let values: Vec<_> = bytes
            .chunks_exact(8)
            .map(|v| f64::from_le_bytes(v.try_into().unwrap()))
            .collect();
        assert!(values.len() > FEATURE_BLOCK_ROWS && values.iter().any(|v| v.is_nan()));
        let mut columns = FeatureColumns::new(&root, values.len(), 1).unwrap();
        let owned_path = columns.directory.path().to_owned();
        assert!(columns.seal().is_err());
        assert!(
            columns
                .write_column(0, values[..values.len() - 1].iter().copied())
                .is_err()
        );
        columns.write_column(0, values.iter().copied()).unwrap();
        assert!(columns.read_column(0).is_err());
        columns.seal().unwrap();
        assert!(columns.write_column(0, values.iter().copied()).is_err());
        let mut peak_cells = 0;
        for start in (0..values.len()).step_by(FEATURE_BLOCK_ROWS) {
            let rows: Vec<_> = (start..(start + FEATURE_BLOCK_ROWS).min(values.len())).collect();
            let block = columns.read_rows(&rows).unwrap();
            peak_cells = peak_cells.max(block.len());
            assert!(
                block
                    .iter()
                    .zip(&values[start..])
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
        assert_eq!(peak_cells, FEATURE_BLOCK_ROWS);
        assert!(columns.read_rows(&[1, 0]).is_err());
        assert!(columns.read_rows(&[values.len()]).is_err());
        let sorted: Vec<_> = values
            .iter()
            .enumerate()
            .filter_map(|(i, v)| v.is_finite().then_some(i as u32))
            .collect();
        columns.write_order(0, &sorted).unwrap();
        assert_eq!(columns.read_order(0).unwrap(), sorted);
        columns.orders[0].as_ref().unwrap().0.set_len(1).unwrap();
        assert!(columns.read_order(0).is_err());
        columns.columns[0].as_ref().unwrap().set_len(1).unwrap();
        assert!(columns.read_rows(&[0]).is_err());
        drop(columns);
        assert!(!owned_path.exists());
        let sandbox = tempfile::tempdir_in(&root).unwrap();
        let owner_root = sandbox.path().join("owner");
        std::fs::create_dir(&owner_root).unwrap();
        let guarded =
            ScratchDirectory::new(&owner_root, SCRATCH_PREFIX).expect("create guarded scratch dir");
        let child = guarded.path().to_owned();
        let displaced = sandbox.path().join("displaced");
        #[cfg(windows)]
        {
            assert!(std::fs::rename(&child, &displaced).is_err());
            assert!(std::fs::rename(&owner_root, &displaced).is_err());
            guarded.validate().unwrap();
            drop(guarded);
            assert!(!child.exists());
        }
        #[cfg(unix)]
        {
            std::fs::rename(&child, &displaced).unwrap();
            std::fs::create_dir(&child).unwrap();
            std::fs::write(child.join("foreign-marker"), b"filesystem ownership marker").unwrap();
            assert!(guarded.validate().is_err());
            assert!(guarded.anonymous_file().is_err());
            drop(guarded);
            assert!(child.join("foreign-marker").is_file());
            assert!(displaced.is_dir());
            let guarded = ScratchDirectory::new(&owner_root, SCRATCH_PREFIX)
                .expect("create guarded scratch dir");
            let moved_root = sandbox.path().join("moved-owner");
            std::fs::rename(&owner_root, &moved_root).unwrap();
            std::fs::create_dir(&owner_root).unwrap();
            std::fs::write(
                owner_root.join("foreign-root"),
                b"filesystem ownership marker",
            )
            .unwrap();
            assert!(guarded.validate().is_err());
            drop(guarded);
            assert!(owner_root.join("foreign-root").is_file());
        }
        println!(
            "DISK_REAL rows={} peak_cells={peak_cells} exact_bits=true cleanup=true",
            values.len()
        );
    }

    #[test]
    #[ignore = "requires genuine TuShare lake; exercises more than 200000 distinct observed rows"]
    fn strat_block_training_real() {
        let root = evidence();
        let anchor = "strat_block_training_real";
        let lake = alfars_data::legacy::research::universe::UniverseLake::from_root(
            alfars_data::testkit::require_tushare_root(anchor),
        );
        let symbols = lake.axis().unwrap();
        let names: Vec<_> = symbols.iter().take(1000).map(String::as_str).collect();
        assert_eq!(names.len(), 1000);
        let mut fixture = alfars_data::testkit::tushare_daily_ohlc_symbols_window(
            anchor,
            Date::from_civil(2018, 1, 2).unwrap(),
            Date::from_civil(2019, 12, 31).unwrap(),
            &names,
        );
        let master = Master::new(&fixture.env.archive, &fixture.env.registry);
        let pool = fixture.env.pool(&master);
        fixture
            .env
            .feed
            .sync(
                &pool,
                &fixture.source,
                &fixture.table.1,
                SyncMode::FullBaseline,
                Some(fixture.window),
            )
            .unwrap();
        let fields = ["open", "high", "low", "close"].map(FieldName::new);
        let mut observations = Vec::new();
        for (date, instrument, values, missing) in pool.column_rows(&fixture.table.1) {
            let row: Vec<_> = fields
                .iter()
                .map(|name| {
                    if missing.iter().any(|(field, _)| field == name) {
                        return f64::NAN;
                    }
                    values
                        .iter()
                        .find_map(|(field, value)| (field == name).then_some(*value))
                        .unwrap_or(f64::NAN)
                })
                .collect();
            if row[3].is_finite() && row[..3].iter().any(|v| v.is_finite()) {
                observations.push((
                    date,
                    instrument.as_u64(),
                    [row[0], row[1], row[2]],
                    row[3] as f32,
                ));
            }
        }
        drop((pool, master, fixture));
        observations.sort_by_key(|row| (row.0, row.1));
        assert!(
            observations
                .windows(2)
                .all(|pair| (pair[0].0, pair[0].1) < (pair[1].0, pair[1].1))
        );
        assert!(observations.len() > 200_000);
        let mut columns = FeatureColumns::new(&root, observations.len(), 3).unwrap();
        for feature in 0..3 {
            columns
                .write_column(feature, observations.iter().map(|row| row.2[feature]))
                .unwrap();
        }
        columns.seal().unwrap();
        let x: Vec<_> = observations.iter().flat_map(|row| row.2).collect();
        let y: Vec<_> = observations.iter().map(|row| row.3).collect();
        let rows: Vec<_> = (0..y.len()).collect();
        let parameters = declaration();
        let allocated = training_allocation(y.len(), 3, 32).unwrap() + x.len() * 8 + y.len() * 128;
        assert!(allocated < 1024 * 1024 * 1024);
        assert!(training_allocation(usize::MAX, 3, 32).is_none());
        let bounded = fit_native_columns(&parameters, &columns, &rows, &y, 0..y.len()).unwrap();
        let mut dense_params = ResearchLgbmParams::defaults(8);
        dense_params.include_model_text = true;
        let dense = fit_predict_research(&dense_params, &x, &y, &x, None, 3).unwrap();
        let error = dense
            .predictions
            .iter()
            .zip(&bounded.predictions)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(error <= 1e-12, "prediction error {error}");
        assert_eq!(dense.feature_importance, bounded.feature_importance);
        assert_eq!(dense.model_text.as_bytes(), bounded.model_bytes.as_slice());
        let mut tiny = parameters.clone();
        tiny.max_model_bytes_per_window = 1;
        assert!(fit_native_columns(&tiny, &columns, &rows, &y, 0..1).is_err());
        assert!(fit_native_columns(&parameters, &columns, &rows[..2], &[y[0]], 0..1).is_err());
        for (name, data) in [
            (
                "training.f64",
                x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
            ),
            (
                "labels.f32",
                y.iter().flat_map(|v| v.to_le_bytes()).collect(),
            ),
            (
                "native-predictions.f64",
                bounded
                    .predictions
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect(),
            ),
        ] {
            std::fs::write(root.join(name), data).unwrap();
        }
        let summary = serde_json::json!({"rows": y.len(), "features": 3, "native_dense_max_abs_error": error,
            "logical_witness_bytes": allocated,
            "first_date": observations.first().unwrap().0.days(), "last_date": observations.last().unwrap().0.days(),
            "parameters": native_lightgbm_parameters(&parameters).unwrap(), "feature_importance": bounded.feature_importance,
            "qualification": "Authentic raw TuShare OHLC constructor witness only; close label is numerical test input, not a predictive strategy or return claim."});
        std::fs::write(
            root.join("native-summary.json"),
            serde_json::to_vec_pretty(&summary).unwrap(),
        )
        .unwrap();
        println!("BLOCK_TRAINING_REAL {summary}");
    }
}
