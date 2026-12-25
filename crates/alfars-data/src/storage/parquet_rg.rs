//! Standard Apache Parquet v2 RowGroup-per-key writer and Footer-pruning reader (L1).
//!
//! Strictly 100% standard Apache Parquet v2 (`PARQUET_2_0`):
//! - `BYTE_STREAM_SPLIT` encoding for `Float32`/`Float64` columns,
//! - `DELTA_BINARY_PACKED` encoding for integer/timestamp columns,
//! - `ZSTD` compression,
//! - One (or contiguous) RowGroup per partition key so Footer `ColumnChunkMetaData`
//!   statistics satisfy `min == max == key`, enabling `O(selected_keys)` reads with zero
//!   full-file scans.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow::array::{Array, Int32Array, Int64Array, StringArray};
use arrow::compute::filter_record_batch;
use arrow::datatypes::{DataType, SchemaRef};
use arrow::record_batch::RecordBatch;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::{ArrowWriter, ProjectionMask};
use parquet::basic::{Compression, Encoding, ZstdLevel};
use parquet::file::metadata::KeyValue;
use parquet::file::properties::{EnabledStatistics, WriterProperties, WriterVersion};
use parquet::file::statistics::Statistics;
use parquet::schema::types::ColumnPath;

use crate::DataError;
use crate::storage::fs_read::{TempFileGuard, create_exclusive_temp, open_regular_nofollow};

/// Writer configuration for standard Parquet v2 RowGroup-per-key files.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParquetRowGroupWriterConfig {
    pub key_column: String,
    pub zstd_level: i32,
    pub float_byte_stream_split: bool,
    pub int_delta_binary_packed: bool,
    pub write_batch_size: usize,
    pub key_value_metadata: Vec<(String, String)>,
}

impl Default for ParquetRowGroupWriterConfig {
    fn default() -> Self {
        Self {
            key_column: "symbol".to_string(),
            zstd_level: 3,
            float_byte_stream_split: true,
            int_delta_binary_packed: true,
            write_batch_size: 8_192,
            key_value_metadata: Vec::new(),
        }
    }
}

impl ParquetRowGroupWriterConfig {
    /// Build a validated [`ParquetRowGroupWriterConfig`] for a given partition key column.
    pub fn new(key_column: impl Into<String>) -> Self {
        Self {
            key_column: key_column.into(),
            ..Self::default()
        }
    }

    pub fn with_zstd_level(mut self, level: i32) -> Self {
        self.zstd_level = level;
        self
    }

    pub fn with_metadata(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.key_value_metadata.push((key.into(), value.into()));
        self
    }

    /// Build Parquet v2 [`WriterProperties`] tailored to `schema` column types.
    fn build_writer_properties(&self, schema: &SchemaRef) -> Result<WriterProperties, DataError> {
        let zstd_level = ZstdLevel::try_new(self.zstd_level).map_err(|e| DataError::Contract {
            detail: format!("invalid ZSTD level {}: {e}", self.zstd_level),
        })?;
        let mut builder = WriterProperties::builder()
            .set_writer_version(WriterVersion::PARQUET_2_0)
            .set_compression(Compression::ZSTD(zstd_level))
            .set_statistics_enabled(EnabledStatistics::Chunk)
            .set_write_batch_size(self.write_batch_size.max(64))
            // Large row-group byte cap ensures each `write_key_batch` flushes cleanly as one
            // dedicated RowGroup via explicit `ArrowWriter::flush()`.
            .set_max_row_group_bytes(Some(usize::MAX));

        if !self.key_value_metadata.is_empty() {
            let kvs: Vec<KeyValue> = self
                .key_value_metadata
                .iter()
                .map(|(k, v)| KeyValue::new(k.clone(), Some(v.clone())))
                .collect();
            builder = builder.set_key_value_metadata(Some(kvs));
        }

        for field in schema.fields() {
            let col_path = ColumnPath::from(field.name().as_str());
            match field.data_type() {
                DataType::Float32 | DataType::Float64 if self.float_byte_stream_split => {
                    builder = builder
                        .set_column_dictionary_enabled(col_path.clone(), false)
                        .set_column_encoding(col_path, Encoding::BYTE_STREAM_SPLIT);
                }
                DataType::Int32
                | DataType::Int64
                | DataType::UInt32
                | DataType::UInt64
                | DataType::Date32
                | DataType::Timestamp(_, _)
                    if self.int_delta_binary_packed =>
                {
                    builder = builder
                        .set_column_dictionary_enabled(col_path.clone(), false)
                        .set_column_encoding(col_path, Encoding::DELTA_BINARY_PACKED);
                }
                _ => {}
            }
        }
        Ok(builder.build())
    }
}

/// Summary statistics returned by [`KeyedParquetRowGroupWriter::finish`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParquetRowGroupWriteStats {
    pub path: PathBuf,
    pub row_groups: usize,
    pub total_rows: usize,
}

/// Atomic Parquet v2 writer emitting one RowGroup per partition key so Footer statistics satisfy
/// `min == max == key`. Writes to an `O_EXCL` temp file, calls `sync_all()`, and atomically
/// renames to the target path on [`Self::finish`].
pub struct KeyedParquetRowGroupWriter {
    writer: ArrowWriter<File>,
    guard: TempFileGuard,
    target_path: PathBuf,
    key_column: String,
    key_col_idx: usize,
    schema: SchemaRef,
    row_groups_written: usize,
    rows_written: usize,
}

impl KeyedParquetRowGroupWriter {
    /// Open a new atomic Parquet v2 RowGroup-per-key writer at `target_path`.
    pub fn try_new(
        target_path: impl AsRef<Path>,
        schema: SchemaRef,
        config: &ParquetRowGroupWriterConfig,
    ) -> Result<Self, DataError> {
        let target_path = target_path.as_ref().to_path_buf();
        if config.key_column.trim().is_empty() {
            return Err(DataError::Contract {
                detail: "ParquetRowGroupWriterConfig.key_column must be non-empty".into(),
            });
        }
        let key_col_idx = schema
            .index_of(&config.key_column)
            .map_err(|_| DataError::Contract {
                detail: format!(
                    "key_column {:?} not found in Parquet schema",
                    config.key_column
                ),
            })?;
        let key_dtype = schema.field(key_col_idx).data_type();
        if !matches!(key_dtype, DataType::Utf8 | DataType::LargeUtf8) {
            return Err(DataError::Contract {
                detail: format!(
                    "key_column {:?} must have Utf8/LargeUtf8 type (got {key_dtype:?})",
                    config.key_column
                ),
            });
        }

        let parent = match target_path.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
        std::fs::create_dir_all(parent).map_err(|e| DataError::Storage {
            stage: "parquet_rg".into(),
            reason: format!("failed to create directory {}: {e}", parent.display()),
        })?;
        let stem = target_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("keyed.parquet");
        let (file, guard) = create_exclusive_temp(parent, stem, "parquet_rg")?;
        let props = config.build_writer_properties(&schema)?;
        let writer = ArrowWriter::try_new(file, Arc::clone(&schema), Some(props)).map_err(|e| {
            DataError::Storage {
                stage: "parquet_rg".into(),
                reason: format!(
                    "failed to initialize Parquet v2 writer {}: {e}",
                    target_path.display()
                ),
            }
        })?;
        Ok(Self {
            writer,
            guard,
            target_path,
            key_column: config.key_column.clone(),
            key_col_idx,
            schema,
            row_groups_written: 0,
            rows_written: 0,
        })
    }

    /// Write all rows for a single partition `key` as one dedicated Parquet RowGroup.
    ///
    /// Strictly validates that every row in `key_column` is non-null and equals `key` so Footer
    /// `ColumnChunkMetaData` statistics satisfy `min == max == key`.
    pub fn write_key_batch(&mut self, key: &str, batch: &RecordBatch) -> Result<(), DataError> {
        if batch.num_rows() == 0 {
            return Ok(());
        }
        if batch.schema().fields().len() != self.schema.fields().len() {
            return Err(DataError::Contract {
                detail: format!(
                    "batch column count ({}) != writer schema ({})",
                    batch.schema().fields().len(),
                    self.schema.fields().len()
                ),
            });
        }
        let col = batch.column(self.key_col_idx);
        if let Some(arr) = col.as_any().downcast_ref::<StringArray>() {
            for r in 0..arr.len() {
                if arr.is_null(r) || arr.value(r) != key {
                    return Err(DataError::Contract {
                        detail: format!(
                            "RowGroup key homogeneity violated in column {:?} at row {r}: expected {key:?}",
                            self.key_column
                        ),
                    });
                }
            }
        } else if let Some(arr) = col
            .as_any()
            .downcast_ref::<arrow::array::LargeStringArray>()
        {
            for r in 0..arr.len() {
                if arr.is_null(r) || arr.value(r) != key {
                    return Err(DataError::Contract {
                        detail: format!(
                            "RowGroup key homogeneity violated in column {:?} at row {r}: expected {key:?}",
                            self.key_column
                        ),
                    });
                }
            }
        } else {
            return Err(DataError::Contract {
                detail: format!(
                    "key column {:?} in batch has unexpected Arrow type {:?}",
                    self.key_column,
                    col.data_type()
                ),
            });
        }

        self.writer.write(batch).map_err(|e| DataError::Storage {
            stage: "parquet_rg".into(),
            reason: format!("failed to write key {key:?} batch: {e}"),
        })?;
        self.writer.flush().map_err(|e| DataError::Storage {
            stage: "parquet_rg".into(),
            reason: format!("failed to flush RowGroup for key {key:?}: {e}"),
        })?;
        self.row_groups_written += 1;
        self.rows_written += batch.num_rows();
        Ok(())
    }

    /// Finalize the Parquet Footer, `sync_all()` the file, and atomically rename into place.
    pub fn finish(self) -> Result<ParquetRowGroupWriteStats, DataError> {
        let file = self.writer.into_inner().map_err(|e| DataError::Storage {
            stage: "parquet_rg".into(),
            reason: format!(
                "failed to finalize Parquet v2 footer {}: {e}",
                self.target_path.display()
            ),
        })?;
        file.sync_all().map_err(|e| DataError::Storage {
            stage: "parquet_rg".into(),
            reason: format!(
                "failed to fsync Parquet file {}: {e}",
                self.target_path.display()
            ),
        })?;
        drop(file);
        self.guard.persist(&self.target_path, "parquet_rg")?;
        Ok(ParquetRowGroupWriteStats {
            path: self.target_path,
            row_groups: self.row_groups_written,
            total_rows: self.rows_written,
        })
    }
}

/// Footer-only metadata summary for a single Parquet RowGroup's partition key statistics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParquetRowGroupKeyInfo {
    pub row_group_idx: usize,
    pub num_rows: usize,
    pub compressed_bytes: i64,
    pub min_key: Option<String>,
    pub max_key: Option<String>,
    pub is_exact_key: bool,
}

fn extract_stat_bounds(stats: &Statistics) -> (Option<String>, Option<String>) {
    match stats {
        Statistics::ByteArray(s) => {
            let min = s
                .min_bytes_opt()
                .and_then(|b| std::str::from_utf8(b).ok())
                .map(str::to_string);
            let max = s
                .max_bytes_opt()
                .and_then(|b| std::str::from_utf8(b).ok())
                .map(str::to_string);
            (min, max)
        }
        Statistics::Int32(s) => (
            s.min_opt().map(|v| v.to_string()),
            s.max_opt().map(|v| v.to_string()),
        ),
        Statistics::Int64(s) => (
            s.min_opt().map(|v| v.to_string()),
            s.max_opt().map(|v| v.to_string()),
        ),
        _ => (None, None),
    }
}

fn find_parquet_leaf_col_index(
    metadata: &parquet::file::metadata::ParquetMetaData,
    key_column: &str,
) -> Result<usize, DataError> {
    let descr = metadata.file_metadata().schema_descr();
    for (idx, col) in descr.columns().iter().enumerate() {
        if col.name() == key_column {
            return Ok(idx);
        }
    }
    Err(DataError::Contract {
        detail: format!("key_column {key_column:?} not found in Parquet footer schema"),
    })
}

/// Read ONLY the Parquet Footer of `path` (zero data pages touched) and return per-RowGroup
/// `(min_key, max_key, num_rows)` statistics for `key_column`.
pub fn inspect_parquet_row_group_keys(
    path: &Path,
    key_column: &str,
) -> Result<Vec<ParquetRowGroupKeyInfo>, DataError> {
    let file = open_regular_nofollow(path)?;
    let builder =
        ParquetRecordBatchReaderBuilder::try_new(file).map_err(|e| DataError::Storage {
            stage: "parquet_rg".into(),
            reason: format!("failed to read Parquet footer {}: {e}", path.display()),
        })?;
    let meta = builder.metadata();
    let col_idx = find_parquet_leaf_col_index(meta, key_column)?;
    let mut out = Vec::with_capacity(meta.num_row_groups());
    for rg_idx in 0..meta.num_row_groups() {
        let rg = meta.row_group(rg_idx);
        let col_chunk = rg.column(col_idx);
        let (min_key, max_key) = col_chunk
            .statistics()
            .map(extract_stat_bounds)
            .unwrap_or((None, None));
        let is_exact_key = min_key.is_some() && min_key == max_key;
        out.push(ParquetRowGroupKeyInfo {
            row_group_idx: rg_idx,
            num_rows: usize::try_from(rg.num_rows()).unwrap_or(0),
            compressed_bytes: rg.compressed_size(),
            min_key,
            max_key,
            is_exact_key,
        });
    }
    Ok(out)
}

/// Read Parquet file-level key-value metadata from the Footer without scanning data pages.
pub fn read_parquet_file_metadata_kv(path: &Path) -> Result<HashMap<String, String>, DataError> {
    let file = open_regular_nofollow(path)?;
    let builder =
        ParquetRecordBatchReaderBuilder::try_new(file).map_err(|e| DataError::Storage {
            stage: "parquet_rg".into(),
            reason: format!("failed to read Parquet footer {}: {e}", path.display()),
        })?;
    let mut map = HashMap::new();
    if let Some(kvs) = builder.metadata().file_metadata().key_value_metadata() {
        for kv in kvs {
            if let Some(ref val) = kv.value {
                map.insert(kv.key.clone(), val.clone());
            }
        }
    }
    Ok(map)
}

fn filter_batch_by_keys(
    batch: &RecordBatch,
    key_col_idx: usize,
    key_set: &HashSet<&str>,
) -> Result<RecordBatch, DataError> {
    let col = batch.column(key_col_idx);
    let mut mask = Vec::with_capacity(batch.num_rows());
    let mut all_keep = true;
    if let Some(arr) = col.as_any().downcast_ref::<StringArray>() {
        for r in 0..arr.len() {
            let keep = !arr.is_null(r) && key_set.contains(arr.value(r));
            if !keep {
                all_keep = false;
            }
            mask.push(keep);
        }
    } else if let Some(arr) = col
        .as_any()
        .downcast_ref::<arrow::array::LargeStringArray>()
    {
        for r in 0..arr.len() {
            let keep = !arr.is_null(r) && key_set.contains(arr.value(r));
            if !keep {
                all_keep = false;
            }
            mask.push(keep);
        }
    } else if let Some(arr) = col.as_any().downcast_ref::<Int64Array>() {
        for r in 0..arr.len() {
            let keep = !arr.is_null(r) && key_set.contains(arr.value(r).to_string().as_str());
            if !keep {
                all_keep = false;
            }
            mask.push(keep);
        }
    } else if let Some(arr) = col.as_any().downcast_ref::<Int32Array>() {
        for r in 0..arr.len() {
            let keep = !arr.is_null(r) && key_set.contains(arr.value(r).to_string().as_str());
            if !keep {
                all_keep = false;
            }
            mask.push(keep);
        }
    } else {
        return Err(DataError::Contract {
            detail: format!(
                "unsupported key column Arrow type {:?} during RowGroup filtering",
                col.data_type()
            ),
        });
    }
    if all_keep {
        return Ok(batch.clone());
    }
    let bool_arr = arrow::array::BooleanArray::from(mask);
    filter_record_batch(batch, &bool_arr).map_err(|e| DataError::Storage {
        stage: "parquet_rg".into(),
        reason: format!("failed to filter batch by key set: {e}"),
    })
}

/// Read only the Parquet RowGroups whose Footer `ColumnChunkMetaData` `[min_key, max_key]`
/// range intersects `keys` (with zero data-page IO for pruned RowGroups).
///
/// Supports optional column projection (`select_cols`). When a selected RowGroup is non-exact
/// (`min_key != max_key` or missing statistics), rows are filtered accurately in memory so
/// non-requested keys are never returned.
pub fn read_parquet_row_groups_by_keys(
    path: &Path,
    key_column: &str,
    keys: &[&str],
    select_cols: Option<&[&str]>,
) -> Result<Vec<RecordBatch>, DataError> {
    if keys.is_empty() {
        return Ok(Vec::new());
    }
    let file = open_regular_nofollow(path)?;
    let builder =
        ParquetRecordBatchReaderBuilder::try_new(file).map_err(|e| DataError::Storage {
            stage: "parquet_rg".into(),
            reason: format!("failed to read Parquet footer {}: {e}", path.display()),
        })?;
    let meta = builder.metadata();
    let parquet_key_col = find_parquet_leaf_col_index(meta, key_column)?;
    let key_set: HashSet<&str> = keys.iter().copied().collect();

    let mut selected_rgs: Vec<usize> = Vec::new();
    let mut needs_row_filter = false;
    for rg_idx in 0..meta.num_row_groups() {
        let rg = meta.row_group(rg_idx);
        let stats_opt = rg.column(parquet_key_col).statistics();
        let (min_opt, max_opt) = stats_opt.map(extract_stat_bounds).unwrap_or((None, None));
        match (min_opt.as_deref(), max_opt.as_deref()) {
            (Some(lo), Some(hi)) => {
                let intersects = if lo == hi {
                    key_set.contains(lo)
                } else {
                    keys.iter().any(|&k| k >= lo && k <= hi)
                };
                if intersects {
                    selected_rgs.push(rg_idx);
                    if lo != hi {
                        needs_row_filter = true;
                    }
                }
            }
            _ => {
                // Conservative fallback when a non-keyed file lacks statistics.
                selected_rgs.push(rg_idx);
                needs_row_filter = true;
            }
        }
    }

    if selected_rgs.is_empty() {
        return Ok(Vec::new());
    }

    let arrow_schema = builder.schema().clone();
    let parquet_schema = builder.parquet_schema().clone();

    let mut drop_key_after_filter = false;
    let reader = if let Some(wanted) = select_cols {
        if wanted.is_empty() {
            return Err(DataError::Contract {
                detail: "select_cols must be non-empty when specified".into(),
            });
        }
        let mut proj_roots: Vec<usize> = Vec::with_capacity(wanted.len() + 1);
        let mut has_key = false;
        for &col_name in wanted {
            let idx = arrow_schema
                .index_of(col_name)
                .map_err(|_| DataError::Contract {
                    detail: format!(
                        "requested column {col_name:?} not found in Parquet schema of {}",
                        path.display()
                    ),
                })?;
            if col_name == key_column {
                has_key = true;
            }
            if !proj_roots.contains(&idx) {
                proj_roots.push(idx);
            }
        }
        if needs_row_filter && !has_key {
            let key_idx = arrow_schema
                .index_of(key_column)
                .map_err(|_| DataError::Contract {
                    detail: format!(
                        "key_column {key_column:?} not found in Arrow schema of {}",
                        path.display()
                    ),
                })?;
            proj_roots.push(key_idx);
            drop_key_after_filter = true;
        }
        let mask = ProjectionMask::roots(&parquet_schema, proj_roots);
        builder
            .with_row_groups(selected_rgs)
            .with_projection(mask)
            .with_batch_size(65_536)
            .build()
    } else {
        builder
            .with_row_groups(selected_rgs)
            .with_batch_size(65_536)
            .build()
    }
    .map_err(|e| DataError::Storage {
        stage: "parquet_rg".into(),
        reason: format!(
            "failed to build RowGroup reader for {}: {e}",
            path.display()
        ),
    })?;

    let mut batches = Vec::new();
    for batch_res in reader {
        let mut batch = batch_res.map_err(|e| DataError::Storage {
            stage: "parquet_rg".into(),
            reason: format!("failed to read RowGroup batch from {}: {e}", path.display()),
        })?;
        if batch.num_rows() == 0 {
            continue;
        }
        if needs_row_filter {
            let batch_key_idx =
                batch
                    .schema()
                    .index_of(key_column)
                    .map_err(|_| DataError::Internal {
                        reason: format!("key_column {key_column:?} missing from projected batch"),
                    })?;
            batch = filter_batch_by_keys(&batch, batch_key_idx, &key_set)?;
            if batch.num_rows() == 0 {
                continue;
            }
            if drop_key_after_filter {
                let keep_indices: Vec<usize> = (0..batch.num_columns())
                    .filter(|&i| i != batch_key_idx)
                    .collect();
                batch = batch
                    .project(&keep_indices)
                    .map_err(|e| DataError::Storage {
                        stage: "parquet_rg".into(),
                        reason: format!("failed to drop temporary key column: {e}"),
                    })?;
            }
        }
        batches.push(batch);
    }
    Ok(batches)
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{Float64Array, UInt32Array};
    use arrow::datatypes::Field;

    fn make_symbol_batch(
        schema: &SchemaRef,
        symbol: &str,
        base_ts: u32,
        base_px: f64,
    ) -> RecordBatch {
        let n = 4usize;
        RecordBatch::try_new(
            Arc::clone(schema),
            vec![
                Arc::new(StringArray::from(vec![symbol; n])),
                Arc::new(UInt32Array::from(
                    (0..n)
                        .map(|i| base_ts + (i as u32) * 3_000)
                        .collect::<Vec<_>>(),
                )),
                Arc::new(Float64Array::from(
                    (0..n)
                        .map(|i| base_px + i as f64 * 0.05)
                        .collect::<Vec<_>>(),
                )),
            ],
        )
        .unwrap()
    }

    #[test]
    fn keyed_parquet_v2_roundtrip_encoding_and_footer_pruning() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("day_l2.parquet");
        let schema = Arc::new(arrow::datatypes::Schema::new(vec![
            Field::new("symbol", DataType::Utf8, false),
            Field::new("bar_ts_ms", DataType::UInt32, false),
            Field::new("mid", DataType::Float64, false),
        ]));

        let cfg = ParquetRowGroupWriterConfig::new("symbol")
            .with_zstd_level(3)
            .with_metadata("alfars.bar_interval_ms", "3000");
        let mut writer =
            KeyedParquetRowGroupWriter::try_new(&path, Arc::clone(&schema), &cfg).unwrap();
        for (sym, px) in [
            ("000001.SZ", 10.0),
            ("000002.SZ", 20.0),
            ("600000.SH", 30.0),
        ] {
            let b = make_symbol_batch(&schema, sym, 34_200_000, px);
            writer.write_key_batch(sym, &b).unwrap();
        }
        let stats = writer.finish().unwrap();
        assert_eq!(stats.row_groups, 3);
        assert_eq!(stats.total_rows, 12);

        // Verify Footer encodings (ZSTD, DELTA_BINARY_PACKED, BYTE_STREAM_SPLIT) and exact min==max keys.
        let file = File::open(&path).unwrap();
        let reader_builder = ParquetRecordBatchReaderBuilder::try_new(file).unwrap();
        let meta = reader_builder.metadata();
        assert_eq!(meta.num_row_groups(), 3);
        let rg0 = meta.row_group(0);
        assert!(matches!(rg0.column(1).compression(), Compression::ZSTD(_)));
        assert!(
            rg0.column(1)
                .encodings()
                .any(|e| e == Encoding::DELTA_BINARY_PACKED),
            "expected DELTA_BINARY_PACKED on UInt32 column, got {:?}",
            rg0.column(1).encodings().collect::<Vec<_>>()
        );
        assert!(
            rg0.column(2)
                .encodings()
                .any(|e| e == Encoding::BYTE_STREAM_SPLIT),
            "expected BYTE_STREAM_SPLIT on Float64 column, got {:?}",
            rg0.column(2).encodings().collect::<Vec<_>>()
        );

        let keys = inspect_parquet_row_group_keys(&path, "symbol").unwrap();
        assert_eq!(keys.len(), 3);
        assert!(keys.iter().all(|k| k.is_exact_key && k.num_rows == 4));
        assert_eq!(keys[0].min_key.as_deref(), Some("000001.SZ"));
        assert_eq!(keys[1].min_key.as_deref(), Some("000002.SZ"));
        assert_eq!(keys[2].min_key.as_deref(), Some("600000.SH"));

        // Pruned read of a single key + column projection
        let batches = read_parquet_row_groups_by_keys(
            &path,
            "symbol",
            &["000002.SZ"],
            Some(&["symbol", "mid"]),
        )
        .unwrap();
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].num_rows(), 4);
        assert_eq!(batches[0].num_columns(), 2);
        let mids = batches[0]
            .column(1)
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        assert!((mids.value(0) - 20.0).abs() < 1e-12);

        // Missing key prunes all RowGroups -> empty vec
        let empty = read_parquet_row_groups_by_keys(&path, "symbol", &["999999.ZZ"], None).unwrap();
        assert!(empty.is_empty());

        // Metadata round-trip
        let kv = read_parquet_file_metadata_kv(&path).unwrap();
        assert_eq!(
            kv.get("alfars.bar_interval_ms").map(String::as_str),
            Some("3000")
        );
    }

    #[test]
    fn keyed_writer_rejects_mixed_key_batch() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("bad.parquet");
        let schema = Arc::new(arrow::datatypes::Schema::new(vec![
            Field::new("symbol", DataType::Utf8, false),
            Field::new("mid", DataType::Float64, false),
        ]));
        let mut writer = KeyedParquetRowGroupWriter::try_new(
            &path,
            Arc::clone(&schema),
            &ParquetRowGroupWriterConfig::new("symbol"),
        )
        .unwrap();
        let mixed = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(StringArray::from(vec!["A", "B"])),
                Arc::new(Float64Array::from(vec![1.0, 2.0])),
            ],
        )
        .unwrap();
        assert!(writer.write_key_batch("A", &mixed).is_err());
    }
}
