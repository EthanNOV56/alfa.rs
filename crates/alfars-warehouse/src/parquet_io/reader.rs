//! Synchronous Parquet readers and integrity validators for warehouse artifacts, query indexes, and batches.

use std::io::{self, Read, Write};
use std::path::Path;
use std::sync::Arc;

use alfars_contracts::domain_ids::warehouse::{
    WarehouseArtifactId, WarehouseBatchId, WarehouseForeignId,
};
use alfars_core::codec::canonical_json::Sha256Sink;
use alfars_persistence::PersistenceError;
use arrow::array::{
    Array, BinaryArray, BinaryViewArray, StringArray, StringViewArray, UInt16Array, UInt32Array,
    UInt64Array,
};
use arrow::datatypes::Schema;
use arrow::record_batch::RecordBatch;
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::{ParquetRecordBatchReader, ParquetRecordBatchReaderBuilder};

use crate::fs_adapter::open_file;
use crate::types::{
    ArtifactWriteContext, FamilyQueryIndexEntry, FamilyQueryIndexKind, FamilyQueryIndexNode,
    FamilyQueryIndexNodeEncoder, QUERY_INDEX_FANOUT, WAREHOUSE_FORMAT_VERSION,
    WarehouseArtifactManifest, WarehouseBatch, WarehouseBatchCommit, WarehouseBatchTrigger,
    WarehouseEntityKind, WarehouseQueryRoots, WarehouseRow, fs_error, hex_digest, integrity,
    refuse_ungranted_execution_artifact, sha256_digest, warehouse_id_error,
};

use super::orphan_snapshot::{
    ARTIFACT_PARQUET_SCHEMA, BATCH_COMMIT_PARQUET_SCHEMA, BATCH_PARQUET_SCHEMA,
    QUERY_INDEX_PARQUET_SCHEMA, artifact_schema, batch_commit_schema, batch_schema,
    parquet_schema_matches, query_index_schema, validate_parquet_metadata,
};

pub struct WarehouseArtifactReader {
    reader: ParquetRecordBatchReader,
    manifest: WarehouseArtifactManifest,
    first_writer: ArtifactWriteContext,
    next_chunk: u32,
    current: io::Cursor<Vec<u8>>,
    delivered: u64,
    complete: Sha256Sink,
    finished: bool,
}

impl WarehouseArtifactReader {
    pub fn first_writer_context(&self) -> &ArtifactWriteContext {
        &self.first_writer
    }

    pub(crate) fn manifest(&self) -> &WarehouseArtifactManifest {
        &self.manifest
    }
}

impl Read for WarehouseArtifactReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        loop {
            let read = self.current.read(buf)?;
            if read > 0 {
                return Ok(read);
            }
            if self.finished {
                return Ok(0);
            }
            let batch = match self.reader.next() {
                Some(batch) => batch.map_err(|error| io::Error::other(error.to_string()))?,
                None => {
                    self.finished = true;
                    if self.next_chunk
                        != u32::try_from(self.manifest.ordered_chunk_hashes.len())
                            .map_err(|_| io::Error::other("chunk count overflow"))?
                        || self.delivered != self.manifest.total_uncompressed_bytes
                        || hex_digest(std::mem::take(&mut self.complete).finish().1)
                            != self.manifest.complete_payload_sha256
                    {
                        return Err(io::Error::other("artifact reconstruction mismatch"));
                    }
                    return Ok(0);
                }
            };
            let row =
                decode_artifact_row(&batch).map_err(|error| io::Error::other(error.to_string()))?;
            if row.record_kind != "chunk"
                || row.artifact_id != self.manifest.id.as_str()
                || row.artifact_kind != self.manifest.artifact_kind
                || row.semantic_version != self.manifest.semantic_version
                || row.storage_format != self.manifest.storage_format
                || row.source_fingerprint != self.manifest.source_fingerprint
                || row.total_uncompressed_bytes != self.manifest.total_uncompressed_bytes
                || row.complete_payload_sha256 != self.manifest.complete_payload_sha256
                || row.first_writer != self.first_writer
                || row.chunk_index != self.next_chunk
                || row.chunk_count as usize != self.manifest.ordered_chunk_hashes.len()
                || row.chunk_uncompressed_bytes as usize != row.payload.len()
                || !row.ordered_chunk_hashes.is_empty()
                || self
                    .manifest
                    .ordered_chunk_hashes
                    .get(self.next_chunk as usize)
                    != Some(&row.payload_sha256)
            {
                return Err(io::Error::other("artifact chunk ordering mismatch"));
            }
            self.complete.write_all(&row.payload)?;
            self.delivered = self
                .delivered
                .checked_add(row.payload.len() as u64)
                .ok_or_else(|| io::Error::other("artifact length overflow"))?;
            self.current = io::Cursor::new(row.payload);
            self.next_chunk += 1;
        }
    }
}

#[derive(Debug)]
struct ArtifactParquetRow {
    record_kind: String,
    artifact_id: String,
    artifact_kind: String,
    semantic_version: String,
    storage_format: String,
    source_fingerprint: String,
    total_uncompressed_bytes: u64,
    complete_payload_sha256: String,
    first_writer: ArtifactWriteContext,
    chunk_index: u32,
    chunk_count: u32,
    chunk_uncompressed_bytes: u32,
    ordered_chunk_hashes: Vec<String>,
    payload: Vec<u8>,
    payload_sha256: String,
}

pub(crate) fn decode_query_index_storage(
    path: &Path,
    expected_id: &WarehouseArtifactId,
    max_artifact_bytes: u64,
) -> Result<
    (
        FamilyQueryIndexNode,
        ArtifactWriteContext,
        WarehouseArtifactManifest,
    ),
    PersistenceError,
> {
    let physical_bound = usize::try_from(max_artifact_bytes.checked_mul(2).ok_or_else(|| {
        PersistenceError::LimitExceeded("query-index byte bound overflow".into())
    })?)
    .map_err(|_| PersistenceError::LimitExceeded("query-index byte bound exceeds usize".into()))?;
    let batch = read_one_parquet_batch(
        path,
        query_index_schema(),
        QUERY_INDEX_PARQUET_SCHEMA,
        QUERY_INDEX_FANOUT + 1,
        physical_bound,
    )?;
    let strings = |column: usize| -> Result<&StringArray, PersistenceError> {
        batch
            .column(column)
            .as_any()
            .downcast_ref::<StringArray>()
            .ok_or_else(|| integrity("query-index string column type mismatch"))
    };
    let u16s = |column: usize| -> Result<&UInt16Array, PersistenceError> {
        batch
            .column(column)
            .as_any()
            .downcast_ref::<UInt16Array>()
            .ok_or_else(|| integrity("query-index u16 column type mismatch"))
    };
    let u32s = |column: usize| -> Result<&UInt32Array, PersistenceError> {
        batch
            .column(column)
            .as_any()
            .downcast_ref::<UInt32Array>()
            .ok_or_else(|| integrity("query-index u32 column type mismatch"))
    };
    let u64s = |column: usize| -> Result<&UInt64Array, PersistenceError> {
        batch
            .column(column)
            .as_any()
            .downcast_ref::<UInt64Array>()
            .ok_or_else(|| integrity("query-index u64 column type mismatch"))
    };
    let binary = |column: usize| -> Result<&BinaryArray, PersistenceError> {
        batch
            .column(column)
            .as_any()
            .downcast_ref::<BinaryArray>()
            .ok_or_else(|| integrity("query-index binary column type mismatch"))
    };
    if strings(14)?.value(0) != "header"
        || u32s(15)?.value(0) != u32::MAX
        || !binary(16)?.is_null(0)
        || !binary(17)?.is_null(0)
        || !strings(18)?.is_null(0)
    {
        return Err(integrity("query-index header row is noncanonical"));
    }
    let kind = FamilyQueryIndexKind::from_tag(u16s(10)?.value(0))?;
    let level = u16s(11)?.value(0);
    let subtree_entry_count = u64s(12)?.value(0);
    let deterministic_fingerprint = strings(13)?.value(0).to_string();
    let first_writer = ArtifactWriteContext {
        attempted_at_micros: u64s(8)?.value(0),
        code_git_hash: strings(9)?.value(0).to_string(),
    };
    first_writer.validate()?;
    for row in 0..batch.num_rows() {
        if u16s(0)?.value(row) != WAREHOUSE_FORMAT_VERSION
            || strings(1)?.value(row) != expected_id.as_str()
            || u16s(10)?.value(row) != kind.tag()
            || u16s(11)?.value(row) != level
            || u64s(12)?.value(row) != subtree_entry_count
            || strings(13)?.value(row) != deterministic_fingerprint
            || u64s(8)?.value(row) != first_writer.attempted_at_micros
            || strings(9)?.value(row) != first_writer.code_git_hash
        {
            return Err(integrity("query-index repeated owner columns diverge"));
        }
    }
    let mut keys = Vec::with_capacity(batch.num_rows().saturating_sub(1));
    let mut values = Vec::new();
    let mut children = Vec::new();
    for row in 1..batch.num_rows() {
        if u32s(15)?.value(row) != u32::try_from(row - 1).unwrap_or(u32::MAX) {
            return Err(integrity("query-index row ordinal is noncanonical"));
        }
        if level == 0 {
            if strings(14)?.value(row) != "leaf"
                || binary(16)?.is_null(row)
                || binary(17)?.is_null(row)
                || !strings(18)?.is_null(row)
            {
                return Err(integrity("query-index leaf row is noncanonical"));
            }
            keys.push(binary(16)?.value(row).to_vec());
            values.push(binary(17)?.value(row).to_vec());
        } else {
            if strings(14)?.value(row) != "child"
                || !binary(17)?.is_null(row)
                || strings(18)?.is_null(row)
                || (row == 1) != binary(16)?.is_null(row)
            {
                return Err(integrity("query-index child row is noncanonical"));
            }
            if row > 1 {
                keys.push(binary(16)?.value(row).to_vec());
            }
            children.push(
                WarehouseArtifactId::parse(strings(18)?.value(row).to_string())
                    .map_err(warehouse_id_error)?,
            );
        }
    }
    let node = if level == 0 {
        FamilyQueryIndexNode::leaf(kind, keys, values)?
    } else {
        FamilyQueryIndexNode::branch(kind, level, keys, children, subtree_entry_count)?
    };
    if node.deterministic_fingerprint != deterministic_fingerprint
        || node.subtree_entry_count != subtree_entry_count
    {
        return Err(PersistenceError::FingerprintMismatch);
    }
    let encoder = FamilyQueryIndexNodeEncoder::new(&node)?;
    let manifest = WarehouseArtifactManifest::plan(&encoder, max_artifact_bytes)?;
    if manifest.id != *expected_id
        || strings(2)?.value(0) != manifest.artifact_kind
        || strings(3)?.value(0) != manifest.semantic_version
        || strings(4)?.value(0) != manifest.storage_format
        || strings(5)?.value(0) != manifest.source_fingerprint
        || u64s(6)?.value(0) != manifest.total_uncompressed_bytes
        || strings(7)?.value(0) != manifest.complete_payload_sha256
    {
        return Err(PersistenceError::FingerprintMismatch);
    }
    Ok((node, first_writer, manifest))
}

pub(crate) fn read_query_index_storage(
    path: &Path,
    expected_manifest: &WarehouseArtifactManifest,
    expected_first_writer: Option<&ArtifactWriteContext>,
    max_artifact_bytes: u64,
) -> Result<(FamilyQueryIndexNode, ArtifactWriteContext), PersistenceError> {
    let (node, first_writer, manifest) =
        decode_query_index_storage(path, &expected_manifest.id, max_artifact_bytes)?;
    if manifest != *expected_manifest
        || expected_first_writer.is_some_and(|expected| expected != &first_writer)
    {
        return Err(PersistenceError::FingerprintMismatch);
    }
    Ok((node, first_writer))
}

fn decode_artifact_row(batch: &RecordBatch) -> Result<ArtifactParquetRow, PersistenceError> {
    if batch.num_rows() != 1
        || !parquet_schema_matches(batch.schema().as_ref(), artifact_schema().as_ref())
    {
        return Err(integrity(format!(
            "artifact Parquet schema/row count mismatch: rows={} actual={:?} expected={:?}",
            batch.num_rows(),
            batch.schema(),
            artifact_schema()
        )));
    }
    let version = batch
        .column(0)
        .as_any()
        .downcast_ref::<UInt16Array>()
        .ok_or_else(|| integrity("artifact format column type mismatch"))?
        .value(0);
    if version != WAREHOUSE_FORMAT_VERSION {
        return Err(integrity("unsupported artifact Parquet format"));
    }
    let string = |column: usize| -> Result<String, PersistenceError> {
        Ok(batch
            .column(column)
            .as_any()
            .downcast_ref::<StringArray>()
            .ok_or_else(|| integrity("artifact string column type mismatch"))?
            .value(0)
            .to_string())
    };
    let u32_value = |column: usize| -> Result<u32, PersistenceError> {
        Ok(batch
            .column(column)
            .as_any()
            .downcast_ref::<UInt32Array>()
            .ok_or_else(|| integrity("artifact u32 column type mismatch"))?
            .value(0))
    };
    let u64_value = |column: usize| -> Result<u64, PersistenceError> {
        Ok(batch
            .column(column)
            .as_any()
            .downcast_ref::<UInt64Array>()
            .ok_or_else(|| integrity("artifact u64 column type mismatch"))?
            .value(0))
    };
    let payload = batch
        .column(15)
        .as_any()
        .downcast_ref::<BinaryArray>()
        .ok_or_else(|| integrity("artifact payload column type mismatch"))?
        .value(0)
        .to_vec();
    let payload_sha256 = string(16)?;
    if payload_sha256 != hex_digest(sha256_digest(&payload)) {
        return Err(PersistenceError::FingerprintMismatch);
    }
    let ordered_chunk_hash_bytes = batch
        .column(14)
        .as_any()
        .downcast_ref::<BinaryArray>()
        .ok_or_else(|| integrity("artifact ordered-hash column mismatch"))?
        .value(0);
    let ordered_chunk_hashes = if ordered_chunk_hash_bytes.is_empty() {
        Vec::new()
    } else {
        std::str::from_utf8(ordered_chunk_hash_bytes)
            .map_err(|_| integrity("artifact ordered hashes are not UTF-8"))?
            .split('\n')
            .map(str::to_string)
            .collect::<Vec<_>>()
    };
    let first_writer = ArtifactWriteContext {
        attempted_at_micros: u64_value(9)?,
        code_git_hash: string(10)?,
    };
    first_writer.validate()?;
    let chunk_uncompressed_bytes = u32_value(13)?;
    if usize::try_from(chunk_uncompressed_bytes).ok() != Some(payload.len()) {
        return Err(integrity("artifact chunk length column mismatch"));
    }
    Ok(ArtifactParquetRow {
        record_kind: string(1)?,
        artifact_id: string(2)?,
        artifact_kind: string(3)?,
        semantic_version: string(4)?,
        storage_format: string(5)?,
        source_fingerprint: string(6)?,
        total_uncompressed_bytes: u64_value(7)?,
        complete_payload_sha256: string(8)?,
        first_writer,
        chunk_index: u32_value(11)?,
        chunk_count: u32_value(12)?,
        chunk_uncompressed_bytes,
        ordered_chunk_hashes,
        payload,
        payload_sha256,
    })
}

pub(crate) fn open_artifact_reader(
    path: &Path,
    expected_id: &WarehouseArtifactId,
) -> Result<WarehouseArtifactReader, PersistenceError> {
    let file = open_file(path).map_err(fs_error)?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|error| integrity(format!("artifact Parquet open failed: {error}")))?;
    validate_parquet_metadata(
        builder.metadata().file_metadata().key_value_metadata(),
        ARTIFACT_PARQUET_SCHEMA,
    )?;
    let mut reader = builder
        .with_batch_size(1)
        .build()
        .map_err(|error| integrity(format!("artifact Parquet reader failed: {error}")))?;
    let batch = reader
        .next()
        .ok_or_else(|| integrity("artifact Parquet has no manifest row"))?
        .map_err(|error| integrity(format!("artifact manifest read failed: {error}")))?;
    let row = decode_artifact_row(&batch)?;
    refuse_ungranted_execution_artifact(&row.artifact_kind)?;
    if row.record_kind != "manifest"
        || row.artifact_id != expected_id.as_str()
        || row.chunk_index != u32::MAX
        || !row.payload.is_empty()
    {
        return Err(integrity("artifact manifest row is noncanonical"));
    }
    let manifest = WarehouseArtifactManifest {
        format_version: WAREHOUSE_FORMAT_VERSION,
        id: WarehouseArtifactId::parse(row.artifact_id.clone()).map_err(warehouse_id_error)?,
        artifact_kind: row.artifact_kind,
        semantic_version: row.semantic_version,
        storage_format: row.storage_format,
        ordered_chunk_hashes: row.ordered_chunk_hashes,
        total_uncompressed_bytes: row.total_uncompressed_bytes,
        complete_payload_sha256: row.complete_payload_sha256,
        source_fingerprint: row.source_fingerprint,
    };
    manifest.validate()?;
    if manifest.id != *expected_id
        || row.chunk_count as usize != manifest.ordered_chunk_hashes.len()
    {
        return Err(PersistenceError::FingerprintMismatch);
    }
    Ok(WarehouseArtifactReader {
        reader,
        manifest,
        first_writer: row.first_writer,
        next_chunk: 0,
        current: io::Cursor::new(Vec::new()),
        delivered: 0,
        complete: Sha256Sink::new(),
        finished: false,
    })
}

pub(crate) fn validate_artifact_storage(
    path: &Path,
    expected_manifest: &WarehouseArtifactManifest,
    expected_first_writer: Option<&ArtifactWriteContext>,
) -> Result<ArtifactWriteContext, PersistenceError> {
    refuse_ungranted_execution_artifact(&expected_manifest.artifact_kind)?;
    let mut reader = open_artifact_reader(path, &expected_manifest.id)?;
    if reader.manifest != *expected_manifest
        || expected_first_writer.is_some_and(|expected| expected != &reader.first_writer)
    {
        return Err(PersistenceError::FingerprintMismatch);
    }
    let first_writer = reader.first_writer.clone();
    io::copy(&mut reader, &mut io::sink())
        .map_err(|error| integrity(format!("artifact storage replay failed: {error}")))?;
    Ok(first_writer)
}

fn read_one_parquet_batch(
    path: &Path,
    expected_schema: Arc<Schema>,
    token: &str,
    max_rows: usize,
    max_file_bytes: usize,
) -> Result<RecordBatch, PersistenceError> {
    if max_rows == 0 || max_file_bytes == 0 {
        return Err(PersistenceError::InvalidWarehouseConfig(
            "Parquet decode bounds must be positive".to_string(),
        ));
    }
    let file = open_file(path).map_err(fs_error)?;
    let file_bytes = file.metadata().map_err(fs_error)?.len();
    if file_bytes == 0
        || file_bytes
            > u64::try_from(max_file_bytes).map_err(|_| {
                PersistenceError::LimitExceeded("Parquet file-size bound overflow".into())
            })?
    {
        return Err(PersistenceError::LimitExceeded(
            "Parquet object exceeds its configured physical byte bound".into(),
        ));
    }
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|error| integrity(format!("warehouse Parquet open failed: {error}")))?;
    validate_parquet_metadata(
        builder.metadata().file_metadata().key_value_metadata(),
        token,
    )?;
    let row_count = usize::try_from(builder.metadata().file_metadata().num_rows())
        .map_err(|_| PersistenceError::LimitExceeded("Parquet row count overflow".into()))?;
    if row_count == 0 || row_count > max_rows {
        return Err(PersistenceError::LimitExceeded(
            "Parquet footer row count exceeds its configured decode bound".into(),
        ));
    }
    let mut reader = builder
        .with_batch_size(row_count)
        .build()
        .map_err(|error| integrity(format!("warehouse Parquet reader failed: {error}")))?;
    let batch = reader
        .next()
        .ok_or_else(|| integrity("warehouse Parquet object is empty"))?
        .map_err(|error| integrity(format!("warehouse Parquet read failed: {error}")))?;
    if reader.next().is_some()
        || batch.num_rows() != row_count
        || !parquet_schema_matches(batch.schema().as_ref(), expected_schema.as_ref())
    {
        return Err(integrity("warehouse Parquet schema/cardinality mismatch"));
    }
    Ok(batch)
}

pub(crate) fn read_batch_parquet(
    path: &Path,
    expected_id: &WarehouseBatchId,
    max_rows: usize,
    max_file_bytes: usize,
) -> Result<WarehouseBatch, PersistenceError> {
    let record = read_one_parquet_batch(
        path,
        batch_schema(),
        BATCH_PARQUET_SCHEMA,
        max_rows,
        max_file_bytes,
    )?;
    let strings = |column: usize| -> Result<&StringArray, PersistenceError> {
        record
            .column(column)
            .as_any()
            .downcast_ref::<StringArray>()
            .ok_or_else(|| integrity("batch string column type mismatch"))
    };
    let u16s = |column: usize| -> Result<&UInt16Array, PersistenceError> {
        record
            .column(column)
            .as_any()
            .downcast_ref::<UInt16Array>()
            .ok_or_else(|| integrity("batch u16 column type mismatch"))
    };
    let u32s = |column: usize| -> Result<&UInt32Array, PersistenceError> {
        record
            .column(column)
            .as_any()
            .downcast_ref::<UInt32Array>()
            .ok_or_else(|| integrity("batch u32 column type mismatch"))
    };
    let u64s = |column: usize| -> Result<&UInt64Array, PersistenceError> {
        record
            .column(column)
            .as_any()
            .downcast_ref::<UInt64Array>()
            .ok_or_else(|| integrity("batch u64 column type mismatch"))
    };
    let binaries = |column: usize| -> Result<&BinaryArray, PersistenceError> {
        record
            .column(column)
            .as_any()
            .downcast_ref::<BinaryArray>()
            .ok_or_else(|| integrity("batch binary column type mismatch"))
    };
    let optional = |column: usize, row: usize| -> Result<Option<String>, PersistenceError> {
        let values = strings(column)?;
        Ok((!values.is_null(row)).then(|| values.value(row).to_string()))
    };
    let trigger = WarehouseBatchTrigger::from_tag(u16s(2)?.value(0))?;
    let family_id =
        WarehouseForeignId::parse(strings(3)?.value(0).to_string()).map_err(warehouse_id_error)?;
    let expected_prior_namespace_head = optional(4, 0)?
        .map(WarehouseBatchId::parse)
        .transpose()
        .map_err(warehouse_id_error)?;
    let prior_fingerprint = strings(5)?.value(0).to_string();
    let semantic_batch_digest = strings(6)?.value(0).to_string();
    let mut rows = Vec::with_capacity(record.num_rows());
    for row in 0..record.num_rows() {
        if u16s(0)?.value(row) != WAREHOUSE_FORMAT_VERSION
            || strings(1)?.value(row) != expected_id.as_str()
            || u16s(2)?.value(row) != trigger.tag()
            || strings(3)?.value(row) != family_id.as_str()
            || optional(4, row)?
                != expected_prior_namespace_head
                    .as_ref()
                    .map(|id| id.as_str().to_string())
            || strings(5)?.value(row) != prior_fingerprint
            || strings(6)?.value(row) != semantic_batch_digest
        {
            return Err(PersistenceError::FingerprintMismatch);
        }
        rows.push(WarehouseRow {
            namespace: strings(7)?.value(row).to_string(),
            entity_kind: WarehouseEntityKind::from_tag(u16s(8)?.value(row))?,
            entity_id: strings(9)?.value(row).to_string(),
            subject_id: strings(10)?.value(row).to_string(),
            family_id: optional(11, row)?,
            cohort_id: optional(12, row)?,
            event_sequence: u64s(13)?.value(row),
            format_version: WAREHOUSE_FORMAT_VERSION,
            semantic_version: strings(14)?.value(row).to_string(),
            payload: binaries(15)?.value(row).to_vec(),
            payload_sha256: strings(16)?.value(row).to_string(),
            source_fingerprint: strings(17)?.value(row).to_string(),
            publication_id: strings(18)?.value(row).to_string(),
            ordinal: u32s(19)?.value(row),
            expected_row_count: u32s(20)?.value(row),
            batch_digest: strings(21)?.value(row).to_string(),
            submitted_at_micros: u64s(22)?.value(row),
            code_git_hash: strings(23)?.value(row).to_string(),
        });
    }
    let batch = WarehouseBatch {
        format_version: WAREHOUSE_FORMAT_VERSION,
        id: expected_id.clone(),
        trigger,
        family_id,
        expected_prior_namespace_head,
        expected_prior_namespace_head_fingerprint: prior_fingerprint,
        semantic_batch_digest,
        rows,
    };
    batch.validate()?;
    Ok(batch)
}

pub(crate) fn read_batch_commit_parquet(
    path: &Path,
    expected_id: &WarehouseBatchId,
    max_file_bytes: usize,
) -> Result<WarehouseBatchCommit, PersistenceError> {
    let record = read_one_parquet_batch(
        path,
        batch_commit_schema(),
        BATCH_COMMIT_PARQUET_SCHEMA,
        1,
        max_file_bytes,
    )?;
    if record.num_rows() != 1 {
        return Err(integrity("batch commit must contain exactly one row"));
    }
    let string = |column: usize| -> Result<&str, PersistenceError> {
        Ok(record
            .column(column)
            .as_any()
            .downcast_ref::<StringArray>()
            .ok_or_else(|| integrity("batch-commit string column type mismatch"))?
            .value(0))
    };
    let u16_value = |column: usize| -> Result<u16, PersistenceError> {
        Ok(record
            .column(column)
            .as_any()
            .downcast_ref::<UInt16Array>()
            .ok_or_else(|| integrity("batch-commit u16 column type mismatch"))?
            .value(0))
    };
    let u32_value = |column: usize| -> Result<u32, PersistenceError> {
        Ok(record
            .column(column)
            .as_any()
            .downcast_ref::<UInt32Array>()
            .ok_or_else(|| integrity("batch-commit u32 column type mismatch"))?
            .value(0))
    };
    let prior_column = record
        .column(3)
        .as_any()
        .downcast_ref::<StringArray>()
        .ok_or_else(|| integrity("batch-commit prior column type mismatch"))?;
    let prior = if prior_column.is_null(0) {
        None
    } else {
        Some(
            WarehouseBatchId::parse(prior_column.value(0).to_string())
                .map_err(warehouse_id_error)?,
        )
    };
    if u16_value(0)? != WAREHOUSE_FORMAT_VERSION || string(1)? != expected_id.as_str() {
        return Err(PersistenceError::FingerprintMismatch);
    }
    let query_roots = WarehouseQueryRoots {
        current_releases: WarehouseArtifactId::parse(string(5)?.to_string())
            .map_err(warehouse_id_error)?,
        decision_history: WarehouseArtifactId::parse(string(6)?.to_string())
            .map_err(warehouse_id_error)?,
        candidate_aliases: WarehouseArtifactId::parse(string(7)?.to_string())
            .map_err(warehouse_id_error)?,
        publication_order: WarehouseArtifactId::parse(string(8)?.to_string())
            .map_err(warehouse_id_error)?,
        entity_lookup: WarehouseArtifactId::parse(string(9)?.to_string())
            .map_err(warehouse_id_error)?,
        dependency_reverse: WarehouseArtifactId::parse(string(10)?.to_string())
            .map_err(warehouse_id_error)?,
        reachable_artifacts: WarehouseArtifactId::parse(string(11)?.to_string())
            .map_err(warehouse_id_error)?,
        deterministic_fingerprint: string(12)?.to_string(),
    };
    query_roots.validate()?;
    Ok(WarehouseBatchCommit {
        format_version: WAREHOUSE_FORMAT_VERSION,
        batch_id: expected_id.clone(),
        expected_semantic_row_count: u32_value(2)?,
        expected_prior_namespace_head: prior,
        expected_prior_namespace_head_fingerprint: string(4)?.to_string(),
        query_roots,
        semantic_batch_digest: string(13)?.to_string(),
    })
}

pub(crate) fn validate_explicit_parquet(path: &Path) -> Result<(), PersistenceError> {
    let file = open_file(path).map_err(fs_error)?;
    #[cfg(windows)]
    let path_guard = file.clone_reader().map_err(fs_error)?;
    let result = (|| {
        let builder = ParquetRecordBatchReaderBuilder::try_new(file)
            .map_err(|error| integrity(format!("explicit Parquet open failed: {error}")))?;
        let footer_rows = builder.metadata().file_metadata().num_rows();
        let expected_rows = usize::try_from(footer_rows)
            .map_err(|_| integrity("explicit committed Parquet row count is invalid"))?;
        if expected_rows == 0 {
            return Err(integrity("explicit committed Parquet path is empty"));
        }
        let reader = builder
            .build()
            .map_err(|error| integrity(format!("explicit Parquet reader build failed: {error}")))?;
        let mut total_rows = 0usize;
        for batch in reader {
            let batch = batch
                .map_err(|error| integrity(format!("explicit Parquet read failed: {error}")))?;
            total_rows = total_rows
                .checked_add(batch.num_rows())
                .ok_or_else(|| integrity("explicit Parquet row count overflow"))?;
        }
        if total_rows == 0 || total_rows != expected_rows {
            return Err(integrity(format!(
                "explicit Parquet materialized row count {total_rows} does not match footer count {expected_rows}"
            )));
        }
        Ok(())
    })();
    #[cfg(windows)]
    path_guard.sync_parent()?;
    result
}

pub(crate) fn read_query_leaf_entries(
    path: &Path,
    after: Option<&[u8]>,
    limit: usize,
) -> Result<Vec<FamilyQueryIndexEntry>, PersistenceError> {
    if limit == 0 {
        return Ok(Vec::new());
    }
    let file = open_file(path).map_err(fs_error)?;
    #[cfg(windows)]
    let path_guard = file.clone_reader().map_err(fs_error)?;
    let result = (|| {
        let builder = ParquetRecordBatchReaderBuilder::try_new(file)
            .map_err(|error| integrity(format!("Parquet query-index open failed: {error}")))?;
        let schema = builder.schema();
        let row_kind_idx = schema
            .index_of("row_kind")
            .map_err(|error| integrity(format!("Parquet query-index missing row_kind: {error}")))?;
        let key_idx = schema
            .index_of("key")
            .map_err(|error| integrity(format!("Parquet query-index missing key: {error}")))?;
        let value_idx = schema
            .index_of("value")
            .map_err(|error| integrity(format!("Parquet query-index missing value: {error}")))?;
        let mask =
            ProjectionMask::roots(builder.parquet_schema(), [row_kind_idx, key_idx, value_idx]);
        let reader = builder.with_projection(mask).build().map_err(|error| {
            integrity(format!("Parquet query-index reader build failed: {error}"))
        })?;

        fn string_value(array: &dyn Array, row: usize) -> Result<&str, PersistenceError> {
            if array.is_null(row) {
                return Err(integrity("Parquet query-index row_kind contains nulls"));
            }
            if let Some(array) = array.as_any().downcast_ref::<StringArray>() {
                return Ok(array.value(row));
            }
            if let Some(array) = array.as_any().downcast_ref::<StringViewArray>() {
                return Ok(array.value(row));
            }
            Err(integrity(format!(
                "Parquet query-index string type mismatch: {:?}",
                array.data_type()
            )))
        }
        fn binary_value(array: &dyn Array, row: usize) -> Result<Vec<u8>, PersistenceError> {
            if array.is_null(row) {
                return Err(integrity("Parquet query-index result contains nulls"));
            }
            if let Some(array) = array.as_any().downcast_ref::<BinaryArray>() {
                return Ok(array.value(row).to_vec());
            }
            if let Some(array) = array.as_any().downcast_ref::<BinaryViewArray>() {
                return Ok(array.value(row).to_vec());
            }
            Err(integrity(format!(
                "Parquet query-index binary type mismatch: {:?}",
                array.data_type()
            )))
        }

        let mut entries = Vec::new();
        for batch in reader {
            let batch = batch
                .map_err(|error| integrity(format!("Parquet query-index read failed: {error}")))?;
            if batch.num_columns() != 3 {
                return Err(integrity(
                    "Parquet query-index projected batch has unexpected column count",
                ));
            }
            let batch_schema = batch.schema();
            let rk_col = batch_schema.index_of("row_kind").map_err(|error| {
                integrity(format!(
                    "Parquet query-index projected row_kind missing: {error}"
                ))
            })?;
            let key_col = batch_schema.index_of("key").map_err(|error| {
                integrity(format!(
                    "Parquet query-index projected key missing: {error}"
                ))
            })?;
            let val_col = batch_schema.index_of("value").map_err(|error| {
                integrity(format!(
                    "Parquet query-index projected value missing: {error}"
                ))
            })?;
            let row_kinds = batch.column(rk_col);
            let keys = batch.column(key_col);
            let values = batch.column(val_col);
            for row in 0..batch.num_rows() {
                if string_value(row_kinds.as_ref(), row)? != "leaf" {
                    continue;
                }
                let key = binary_value(keys.as_ref(), row)?;
                let value = binary_value(values.as_ref(), row)?;
                if let Some(after_key) = after
                    && key.as_slice() <= after_key
                {
                    continue;
                }
                entries.push(FamilyQueryIndexEntry { key, value });
            }
        }
        entries.sort_by(|left, right| left.key.cmp(&right.key));
        entries.truncate(limit);
        if entries.len() > limit {
            return Err(integrity("Parquet query-index result exceeds its bound"));
        }
        Ok(entries)
    })();
    #[cfg(windows)]
    path_guard.sync_parent()?;
    result
}
