//! Shared Arrow schemas, Parquet metadata validators, and orphan-snapshot streaming codec.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use alfars_persistence::PersistenceError;
use arrow::array::{Array, BinaryArray, StringArray, UInt16Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::{ParquetRecordBatchReader, ParquetRecordBatchReaderBuilder};
use parquet::file::metadata::KeyValue;
use parquet::file::properties::WriterProperties;

use crate::fs_adapter::{WarehouseFile, create_file, open_file};
use crate::types::{WAREHOUSE_FORMAT_VERSION, WarehouseOrphanSnapshotEntry, fs_error, integrity};

pub(crate) const ARTIFACT_PARQUET_SCHEMA: &str = "alfars.factor-warehouse.artifact-parquet-1";
pub(crate) const QUERY_INDEX_PARQUET_SCHEMA: &str = "alfars.factor-warehouse.query-index-parquet-1";
pub(crate) const BATCH_PARQUET_SCHEMA: &str = "alfars.factor-warehouse.batch-parquet-2";
pub(crate) const BATCH_COMMIT_PARQUET_SCHEMA: &str =
    "alfars.factor-warehouse.batch-commit-parquet-2";
pub(crate) const ORPHAN_SNAPSHOT_PARQUET_SCHEMA: &str =
    "alfars.factor-warehouse.orphan-snapshot-parquet-1";

fn orphan_snapshot_schema() -> Arc<Schema> {
    Arc::new(Schema::new_with_metadata(
        vec![
            Field::new("format_version", DataType::UInt16, false),
            Field::new("entry_kind", DataType::Utf8, false),
            Field::new("payload", DataType::Binary, false),
        ],
        schema_metadata(ORPHAN_SNAPSHOT_PARQUET_SCHEMA),
    ))
}

pub(crate) struct OrphanSnapshotWriter {
    writer: Option<ArrowWriter<WarehouseFile>>,
    entries: Vec<WarehouseOrphanSnapshotEntry>,
    capacity: usize,
}

impl OrphanSnapshotWriter {
    pub(crate) fn new(path: &Path, capacity: usize) -> Result<Self, PersistenceError> {
        let file = create_file(path).map_err(fs_error)?;
        let writer = ArrowWriter::try_new(
            file,
            orphan_snapshot_schema(),
            Some(parquet_writer_properties(ORPHAN_SNAPSHOT_PARQUET_SCHEMA)),
        )
        .map_err(|error| integrity(format!("orphan snapshot writer failed: {error}")))?;
        Ok(Self {
            writer: Some(writer),
            entries: Vec::with_capacity(capacity.max(1)),
            capacity: capacity.max(1),
        })
    }

    pub(crate) fn push(
        &mut self,
        entry: WarehouseOrphanSnapshotEntry,
    ) -> Result<(), PersistenceError> {
        self.entries.push(entry);
        if self.entries.len() == self.capacity {
            self.flush()?;
        }
        Ok(())
    }

    fn flush(&mut self) -> Result<(), PersistenceError> {
        if self.entries.is_empty() {
            return Ok(());
        }
        let mut kinds = Vec::with_capacity(self.entries.len());
        let mut payloads = Vec::with_capacity(self.entries.len());
        for entry in &self.entries {
            match entry {
                WarehouseOrphanSnapshotEntry::Object(value) => {
                    kinds.push("object");
                    payloads.push(serde_json::to_vec(value).map_err(|error| {
                        integrity(format!("orphan object encode failed: {error}"))
                    })?);
                }
                WarehouseOrphanSnapshotEntry::Batch(value) => {
                    kinds.push("batch");
                    payloads.push(serde_json::to_vec(value).map_err(|error| {
                        integrity(format!("orphan batch encode failed: {error}"))
                    })?);
                }
            }
        }
        let batch = RecordBatch::try_new(
            orphan_snapshot_schema(),
            vec![
                Arc::new(UInt16Array::from(vec![
                    WAREHOUSE_FORMAT_VERSION;
                    self.entries.len()
                ])),
                Arc::new(StringArray::from(kinds)),
                Arc::new(BinaryArray::from_iter_values(
                    payloads.iter().map(Vec::as_slice),
                )),
            ],
        )
        .map_err(|error| integrity(format!("orphan snapshot batch failed: {error}")))?;
        self.writer
            .as_mut()
            .ok_or_else(|| integrity("orphan snapshot writer is closed"))?
            .write(&batch)
            .map_err(|error| integrity(format!("orphan snapshot write failed: {error}")))?;
        self.entries.clear();
        Ok(())
    }

    pub(crate) fn finish(mut self) -> Result<(), PersistenceError> {
        self.flush()?;
        let mut writer = self
            .writer
            .take()
            .ok_or_else(|| integrity("orphan snapshot writer is closed"))?;
        writer
            .finish()
            .map_err(|error| integrity(format!("orphan snapshot close failed: {error}")))?;
        writer.inner().sync_all().map_err(fs_error)
    }
}

pub(crate) fn open_orphan_snapshot(
    path: &Path,
    max_query_rows: usize,
) -> Result<ParquetRecordBatchReader, PersistenceError> {
    let file = open_file(path).map_err(fs_error)?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|error| integrity(format!("orphan snapshot reader failed: {error}")))?;
    if builder.schema().as_ref() != orphan_snapshot_schema().as_ref() {
        return Err(integrity("orphan snapshot schema is not closed"));
    }
    builder
        .with_batch_size(max_query_rows.max(1))
        .build()
        .map_err(|error| integrity(format!("orphan snapshot reader build failed: {error}")))
}

pub(crate) fn decode_orphan_snapshot_batch(
    batch: &RecordBatch,
) -> Result<Vec<WarehouseOrphanSnapshotEntry>, PersistenceError> {
    if batch.schema().fields() != orphan_snapshot_schema().fields() || batch.num_columns() != 3 {
        return Err(integrity("orphan snapshot batch schema is invalid"));
    }
    let versions = batch
        .column(0)
        .as_any()
        .downcast_ref::<UInt16Array>()
        .ok_or_else(|| integrity("orphan snapshot version column is invalid"))?;
    let kinds = batch
        .column(1)
        .as_any()
        .downcast_ref::<StringArray>()
        .ok_or_else(|| integrity("orphan snapshot kind column is invalid"))?;
    let payloads = batch
        .column(2)
        .as_any()
        .downcast_ref::<BinaryArray>()
        .ok_or_else(|| integrity("orphan snapshot payload column is invalid"))?;
    let mut entries = Vec::with_capacity(batch.num_rows());
    for index in 0..batch.num_rows() {
        if versions.value(index) != WAREHOUSE_FORMAT_VERSION {
            return Err(integrity("orphan snapshot format version is unsupported"));
        }
        let entry = match kinds.value(index) {
            "object" => WarehouseOrphanSnapshotEntry::Object(
                serde_json::from_slice(payloads.value(index))
                    .map_err(|error| integrity(format!("orphan object decode failed: {error}")))?,
            ),
            "batch" => WarehouseOrphanSnapshotEntry::Batch(
                serde_json::from_slice(payloads.value(index))
                    .map_err(|error| integrity(format!("orphan batch decode failed: {error}")))?,
            ),
            _ => return Err(integrity("orphan snapshot entry kind is unknown")),
        };
        entries.push(entry);
    }
    Ok(entries)
}

pub(crate) fn artifact_schema() -> Arc<Schema> {
    let metadata = HashMap::from([
        (
            "alfars.schema".to_string(),
            ARTIFACT_PARQUET_SCHEMA.to_string(),
        ),
        (
            "alfars.format_version".to_string(),
            WAREHOUSE_FORMAT_VERSION.to_string(),
        ),
    ]);
    Arc::new(Schema::new_with_metadata(
        vec![
            Field::new("format_version", DataType::UInt16, false),
            Field::new("record_kind", DataType::Utf8, false),
            Field::new("artifact_id", DataType::Utf8, false),
            Field::new("artifact_kind", DataType::Utf8, false),
            Field::new("semantic_version", DataType::Utf8, false),
            Field::new("storage_format", DataType::Utf8, false),
            Field::new("source_fingerprint", DataType::Utf8, false),
            Field::new("total_uncompressed_bytes", DataType::UInt64, false),
            Field::new("complete_payload_sha256", DataType::Utf8, false),
            Field::new("attempted_at_micros", DataType::UInt64, false),
            Field::new("code_git_hash", DataType::Utf8, false),
            Field::new("chunk_index", DataType::UInt32, false),
            Field::new("chunk_count", DataType::UInt32, false),
            Field::new("chunk_uncompressed_bytes", DataType::UInt32, false),
            Field::new("ordered_chunk_hashes", DataType::Binary, false),
            Field::new("payload", DataType::Binary, false),
            Field::new("payload_sha256", DataType::Utf8, false),
        ],
        metadata,
    ))
}

pub(super) fn query_index_schema() -> Arc<Schema> {
    Arc::new(Schema::new_with_metadata(
        vec![
            Field::new("format_version", DataType::UInt16, false),
            Field::new("artifact_id", DataType::Utf8, false),
            Field::new("artifact_kind", DataType::Utf8, false),
            Field::new("semantic_version", DataType::Utf8, false),
            Field::new("storage_format", DataType::Utf8, false),
            Field::new("source_fingerprint", DataType::Utf8, false),
            Field::new("total_uncompressed_bytes", DataType::UInt64, false),
            Field::new("complete_payload_sha256", DataType::Utf8, false),
            Field::new("attempted_at_micros", DataType::UInt64, false),
            Field::new("code_git_hash", DataType::Utf8, false),
            Field::new("node_kind", DataType::UInt16, false),
            Field::new("level", DataType::UInt16, false),
            Field::new("subtree_entry_count", DataType::UInt64, false),
            Field::new("deterministic_fingerprint", DataType::Utf8, false),
            Field::new("row_kind", DataType::Utf8, false),
            Field::new("ordinal", DataType::UInt32, false),
            Field::new("key", DataType::Binary, true),
            Field::new("value", DataType::Binary, true),
            Field::new("child_id", DataType::Utf8, true),
        ],
        schema_metadata(QUERY_INDEX_PARQUET_SCHEMA),
    ))
}

fn schema_metadata(token: &str) -> HashMap<String, String> {
    HashMap::from([
        ("alfars.schema".to_string(), token.to_string()),
        (
            "alfars.format_version".to_string(),
            WAREHOUSE_FORMAT_VERSION.to_string(),
        ),
    ])
}

pub(super) fn batch_schema() -> Arc<Schema> {
    Arc::new(Schema::new_with_metadata(
        vec![
            Field::new("format_version", DataType::UInt16, false),
            Field::new("batch_id", DataType::Utf8, false),
            Field::new("trigger", DataType::UInt16, false),
            Field::new("batch_family_id", DataType::Utf8, false),
            Field::new("expected_prior_batch_id", DataType::Utf8, true),
            Field::new("expected_prior_head_fingerprint", DataType::Utf8, false),
            Field::new("semantic_batch_digest", DataType::Utf8, false),
            Field::new("namespace", DataType::Utf8, false),
            Field::new("entity_kind", DataType::UInt16, false),
            Field::new("entity_id", DataType::Utf8, false),
            Field::new("subject_id", DataType::Utf8, false),
            Field::new("row_family_id", DataType::Utf8, true),
            Field::new("cohort_id", DataType::Utf8, true),
            Field::new("event_sequence", DataType::UInt64, false),
            Field::new("semantic_version", DataType::Utf8, false),
            Field::new("payload", DataType::Binary, false),
            Field::new("payload_sha256", DataType::Utf8, false),
            Field::new("source_fingerprint", DataType::Utf8, false),
            Field::new("publication_id", DataType::Utf8, false),
            Field::new("ordinal", DataType::UInt32, false),
            Field::new("expected_row_count", DataType::UInt32, false),
            Field::new("batch_digest", DataType::Utf8, false),
            Field::new("submitted_at_micros", DataType::UInt64, false),
            Field::new("code_git_hash", DataType::Utf8, false),
        ],
        schema_metadata(BATCH_PARQUET_SCHEMA),
    ))
}

pub(super) fn batch_commit_schema() -> Arc<Schema> {
    Arc::new(Schema::new_with_metadata(
        vec![
            Field::new("format_version", DataType::UInt16, false),
            Field::new("batch_id", DataType::Utf8, false),
            Field::new("expected_semantic_row_count", DataType::UInt32, false),
            Field::new("expected_prior_batch_id", DataType::Utf8, true),
            Field::new("expected_prior_head_fingerprint", DataType::Utf8, false),
            Field::new("current_releases_root", DataType::Utf8, false),
            Field::new("decision_history_root", DataType::Utf8, false),
            Field::new("candidate_aliases_root", DataType::Utf8, false),
            Field::new("publication_order_root", DataType::Utf8, false),
            Field::new("entity_lookup_root", DataType::Utf8, false),
            Field::new("dependency_reverse_root", DataType::Utf8, false),
            Field::new("reachable_artifacts_root", DataType::Utf8, false),
            Field::new("query_roots_fingerprint", DataType::Utf8, false),
            Field::new("semantic_batch_digest", DataType::Utf8, false),
        ],
        schema_metadata(BATCH_COMMIT_PARQUET_SCHEMA),
    ))
}

pub(super) fn parquet_writer_properties(token: &str) -> WriterProperties {
    WriterProperties::builder()
        .set_key_value_metadata(Some(vec![
            KeyValue::new("alfars.schema".to_string(), token.to_string()),
            KeyValue::new(
                "alfars.format_version".to_string(),
                WAREHOUSE_FORMAT_VERSION.to_string(),
            ),
        ]))
        .build()
}

pub(super) fn parquet_schema_matches(actual: &Schema, expected: &Schema) -> bool {
    actual.fields().len() == expected.fields().len()
        && actual
            .fields()
            .iter()
            .zip(expected.fields())
            .all(|(actual, expected)| {
                actual.name() == expected.name()
                    && actual.data_type() == expected.data_type()
                    && actual.is_nullable() == expected.is_nullable()
            })
}

pub(super) fn validate_parquet_metadata(
    metadata: Option<&Vec<KeyValue>>,
    expected_schema: &str,
) -> Result<(), PersistenceError> {
    let metadata = metadata.ok_or_else(|| integrity("Parquet schema metadata is absent"))?;
    let value = |key: &str| {
        metadata
            .iter()
            .find(|entry| entry.key == key)
            .and_then(|entry| entry.value.as_deref())
    };
    if value("alfars.schema") != Some(expected_schema)
        || value("alfars.format_version") != Some("1")
    {
        return Err(integrity("Parquet schema metadata mismatch"));
    }
    Ok(())
}
