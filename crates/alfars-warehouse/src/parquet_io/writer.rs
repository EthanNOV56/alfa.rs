//! Synchronous Parquet writers for warehouse artifacts, query-index nodes, batches, and commits.

use std::path::Path;
use std::sync::Arc;

use alfars_contracts::domain_ids::warehouse::WarehouseBatchId;
use alfars_persistence::PersistenceError;
use arrow::array::{BinaryArray, StringArray, UInt16Array, UInt32Array, UInt64Array};
use arrow::datatypes::Schema;
use arrow::record_batch::RecordBatch;
use parquet::arrow::ArrowWriter;
use parquet::file::metadata::KeyValue;
use parquet::file::properties::WriterProperties;

use crate::fs_adapter::create_file;
use crate::types::{
    ArtifactWriteContext, CanonicalArtifactEncoder, FamilyQueryIndexNode, WAREHOUSE_FORMAT_VERSION,
    WarehouseArtifactManifest, WarehouseBatch, WarehouseBatchCommit, fs_error, hex_digest,
    integrity, refuse_ungranted_execution_artifact, sha256_digest,
};

use super::orphan_snapshot::{
    ARTIFACT_PARQUET_SCHEMA, BATCH_COMMIT_PARQUET_SCHEMA, BATCH_PARQUET_SCHEMA,
    QUERY_INDEX_PARQUET_SCHEMA, artifact_schema, batch_commit_schema, batch_schema,
    parquet_writer_properties, query_index_schema,
};

pub(crate) fn artifact_record_batch(
    manifest: &WarehouseArtifactManifest,
    first_writer: &ArtifactWriteContext,
    record_kind: &str,
    chunk_index: u32,
    payload: &[u8],
) -> Result<RecordBatch, PersistenceError> {
    first_writer.validate()?;
    let payload_sha256 = hex_digest(sha256_digest(payload));
    let chunk_count = u32::try_from(manifest.ordered_chunk_hashes.len())
        .map_err(|_| PersistenceError::LimitExceeded("artifact chunk count overflow".into()))?;
    let chunk_uncompressed_bytes = u32::try_from(payload.len())
        .map_err(|_| PersistenceError::LimitExceeded("artifact chunk length overflow".into()))?;
    let ordered_chunk_hashes = if record_kind == "manifest" {
        manifest.ordered_chunk_hashes.join("\n").into_bytes()
    } else {
        Vec::new()
    };
    RecordBatch::try_new(
        artifact_schema(),
        vec![
            Arc::new(UInt16Array::from(vec![WAREHOUSE_FORMAT_VERSION])),
            Arc::new(StringArray::from(vec![record_kind])),
            Arc::new(StringArray::from(vec![manifest.id.as_str()])),
            Arc::new(StringArray::from(vec![manifest.artifact_kind.as_str()])),
            Arc::new(StringArray::from(vec![manifest.semantic_version.as_str()])),
            Arc::new(StringArray::from(vec![manifest.storage_format.as_str()])),
            Arc::new(StringArray::from(vec![
                manifest.source_fingerprint.as_str(),
            ])),
            Arc::new(UInt64Array::from(vec![manifest.total_uncompressed_bytes])),
            Arc::new(StringArray::from(vec![
                manifest.complete_payload_sha256.as_str(),
            ])),
            Arc::new(UInt64Array::from(vec![first_writer.attempted_at_micros])),
            Arc::new(StringArray::from(vec![first_writer.code_git_hash.as_str()])),
            Arc::new(UInt32Array::from(vec![chunk_index])),
            Arc::new(UInt32Array::from(vec![chunk_count])),
            Arc::new(UInt32Array::from(vec![chunk_uncompressed_bytes])),
            Arc::new(BinaryArray::from(vec![ordered_chunk_hashes.as_slice()])),
            Arc::new(BinaryArray::from(vec![payload])),
            Arc::new(StringArray::from(vec![payload_sha256.as_str()])),
        ],
    )
    .map_err(|error| integrity(format!("artifact Arrow row failed: {error}")))
}

fn query_index_record_batch(
    manifest: &WarehouseArtifactManifest,
    node: &FamilyQueryIndexNode,
    first_writer: &ArtifactWriteContext,
) -> Result<RecordBatch, PersistenceError> {
    manifest.validate()?;
    node.validate()?;
    first_writer.validate()?;
    let item_count = if node.level == 0 {
        node.ordered_keys.len()
    } else {
        node.ordered_children.len()
    };
    let row_count = item_count + 1;
    let mut row_kinds = Vec::with_capacity(row_count);
    let mut ordinals = Vec::with_capacity(row_count);
    let mut keys = Vec::<Option<&[u8]>>::with_capacity(row_count);
    let mut values = Vec::<Option<&[u8]>>::with_capacity(row_count);
    let mut children = Vec::<Option<&str>>::with_capacity(row_count);
    row_kinds.push("header");
    ordinals.push(u32::MAX);
    keys.push(None);
    values.push(None);
    children.push(None);
    if node.level == 0 {
        for (ordinal, (key, value)) in node
            .ordered_keys
            .iter()
            .zip(&node.ordered_values)
            .enumerate()
        {
            row_kinds.push("leaf");
            ordinals.push(u32::try_from(ordinal).map_err(|_| {
                PersistenceError::LimitExceeded("query-index ordinal overflow".into())
            })?);
            keys.push(Some(key));
            values.push(Some(value));
            children.push(None);
        }
    } else {
        for (ordinal, child) in node.ordered_children.iter().enumerate() {
            row_kinds.push("child");
            ordinals.push(u32::try_from(ordinal).map_err(|_| {
                PersistenceError::LimitExceeded("query-index ordinal overflow".into())
            })?);
            keys.push(
                ordinal
                    .checked_sub(1)
                    .map(|index| node.ordered_keys[index].as_slice()),
            );
            values.push(None);
            children.push(Some(child.as_str()));
        }
    }
    RecordBatch::try_new(
        query_index_schema(),
        vec![
            Arc::new(UInt16Array::from(vec![WAREHOUSE_FORMAT_VERSION; row_count])),
            Arc::new(StringArray::from(repeat_text(
                manifest.id.as_str(),
                row_count,
            ))),
            Arc::new(StringArray::from(repeat_text(
                &manifest.artifact_kind,
                row_count,
            ))),
            Arc::new(StringArray::from(repeat_text(
                &manifest.semantic_version,
                row_count,
            ))),
            Arc::new(StringArray::from(repeat_text(
                &manifest.storage_format,
                row_count,
            ))),
            Arc::new(StringArray::from(repeat_text(
                &manifest.source_fingerprint,
                row_count,
            ))),
            Arc::new(UInt64Array::from(vec![
                manifest.total_uncompressed_bytes;
                row_count
            ])),
            Arc::new(StringArray::from(repeat_text(
                &manifest.complete_payload_sha256,
                row_count,
            ))),
            Arc::new(UInt64Array::from(vec![
                first_writer.attempted_at_micros;
                row_count
            ])),
            Arc::new(StringArray::from(repeat_text(
                &first_writer.code_git_hash,
                row_count,
            ))),
            Arc::new(UInt16Array::from(vec![node.kind.tag(); row_count])),
            Arc::new(UInt16Array::from(vec![node.level; row_count])),
            Arc::new(UInt64Array::from(vec![node.subtree_entry_count; row_count])),
            Arc::new(StringArray::from(repeat_text(
                &node.deterministic_fingerprint,
                row_count,
            ))),
            Arc::new(StringArray::from(row_kinds)),
            Arc::new(UInt32Array::from(ordinals)),
            Arc::new(BinaryArray::from(keys)),
            Arc::new(BinaryArray::from(values)),
            Arc::new(StringArray::from(children)),
        ],
    )
    .map_err(|error| integrity(format!("query-index Arrow rows failed: {error}")))
}

pub(crate) fn write_query_index_parquet(
    path: &Path,
    manifest: &WarehouseArtifactManifest,
    node: &FamilyQueryIndexNode,
    first_writer: &ArtifactWriteContext,
) -> Result<(), PersistenceError> {
    let batch = query_index_record_batch(manifest, node, first_writer)?;
    write_record_batch_parquet(
        path,
        query_index_schema(),
        QUERY_INDEX_PARQUET_SCHEMA,
        &batch,
    )
}

pub(crate) fn write_artifact_parquet(
    path: &Path,
    manifest: &WarehouseArtifactManifest,
    encoder: &dyn CanonicalArtifactEncoder,
    first_writer: &ArtifactWriteContext,
) -> Result<(), PersistenceError> {
    refuse_ungranted_execution_artifact(&manifest.artifact_kind)?;
    refuse_ungranted_execution_artifact(encoder.artifact_kind())?;
    manifest.validate()?;
    first_writer.validate()?;
    let file = create_file(path).map_err(fs_error)?;
    let properties = WriterProperties::builder()
        .set_compression(parquet::basic::Compression::ZSTD(
            parquet::basic::ZstdLevel::try_new(1).map_err(|error| {
                PersistenceError::Internal(format!("invalid ZSTD level: {error}"))
            })?,
        ))
        .set_key_value_metadata(Some(vec![
            KeyValue::new(
                "alfars.schema".to_string(),
                ARTIFACT_PARQUET_SCHEMA.to_string(),
            ),
            KeyValue::new(
                "alfars.format_version".to_string(),
                WAREHOUSE_FORMAT_VERSION.to_string(),
            ),
        ]))
        .build();
    let mut writer = ArrowWriter::try_new(file, artifact_schema(), Some(properties))
        .map_err(|error| integrity(format!("artifact Parquet writer failed: {error}")))?;
    writer
        .write(&artifact_record_batch(
            manifest,
            first_writer,
            "manifest",
            u32::MAX,
            &[],
        )?)
        .map_err(|error| integrity(format!("artifact manifest write failed: {error}")))?;
    let mut write_error = None;
    manifest.emit_second_pass(encoder, &mut |chunk| {
        if write_error.is_some() {
            return Err(integrity("artifact Parquet writer already failed"));
        }
        let batch = artifact_record_batch(
            manifest,
            first_writer,
            "chunk",
            chunk.chunk_index,
            &chunk.payload,
        )?;
        if let Err(error) = writer.write(&batch) {
            let error = integrity(format!("artifact chunk write failed: {error}"));
            write_error = Some(error.clone());
            return Err(error);
        }
        Ok(())
    })?;
    if let Some(error) = write_error {
        return Err(error);
    }
    writer
        .finish()
        .map_err(|error| integrity(format!("artifact Parquet close failed: {error}")))?;
    writer.inner().sync_all().map_err(fs_error)
}

pub(crate) fn write_record_batch_parquet(
    path: &Path,
    schema: Arc<Schema>,
    token: &str,
    batch: &RecordBatch,
) -> Result<(), PersistenceError> {
    let file = create_file(path).map_err(fs_error)?;
    let mut writer = ArrowWriter::try_new(file, schema, Some(parquet_writer_properties(token)))
        .map_err(|error| integrity(format!("warehouse Parquet writer failed: {error}")))?;
    writer
        .write(batch)
        .and_then(|_| writer.finish().map(|_| ()))
        .map_err(|error| integrity(format!("warehouse Parquet write failed: {error}")))?;
    writer.inner().sync_all().map_err(fs_error)
}

fn repeat_text(value: &str, count: usize) -> Vec<&str> {
    vec![value; count]
}

pub(crate) fn write_batch_parquet(
    path: &Path,
    batch: &WarehouseBatch,
) -> Result<(), PersistenceError> {
    batch.validate()?;
    let rows = &batch.rows;
    let count = rows.len();
    let prior = vec![
        batch
            .expected_prior_namespace_head
            .as_ref()
            .map(|id| id.as_str());
        count
    ];
    let row_family = rows
        .iter()
        .map(|row| row.family_id.as_deref())
        .collect::<Vec<_>>();
    let cohorts = rows
        .iter()
        .map(|row| row.cohort_id.as_deref())
        .collect::<Vec<_>>();
    let record = RecordBatch::try_new(
        batch_schema(),
        vec![
            Arc::new(UInt16Array::from(vec![WAREHOUSE_FORMAT_VERSION; count])),
            Arc::new(StringArray::from(repeat_text(batch.id.as_str(), count))),
            Arc::new(UInt16Array::from(vec![batch.trigger.tag(); count])),
            Arc::new(StringArray::from(repeat_text(
                batch.family_id.as_str(),
                count,
            ))),
            Arc::new(StringArray::from(prior)),
            Arc::new(StringArray::from(repeat_text(
                &batch.expected_prior_namespace_head_fingerprint,
                count,
            ))),
            Arc::new(StringArray::from(repeat_text(
                &batch.semantic_batch_digest,
                count,
            ))),
            Arc::new(StringArray::from(
                rows.iter()
                    .map(|row| row.namespace.as_str())
                    .collect::<Vec<_>>(),
            )),
            Arc::new(UInt16Array::from(
                rows.iter()
                    .map(|row| row.entity_kind.tag())
                    .collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(
                rows.iter()
                    .map(|row| row.entity_id.as_str())
                    .collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(
                rows.iter()
                    .map(|row| row.subject_id.as_str())
                    .collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(row_family)),
            Arc::new(StringArray::from(cohorts)),
            Arc::new(UInt64Array::from(
                rows.iter()
                    .map(|row| row.event_sequence)
                    .collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(
                rows.iter()
                    .map(|row| row.semantic_version.as_str())
                    .collect::<Vec<_>>(),
            )),
            Arc::new(BinaryArray::from_iter_values(
                rows.iter().map(|row| row.payload.as_slice()),
            )),
            Arc::new(StringArray::from(
                rows.iter()
                    .map(|row| row.payload_sha256.as_str())
                    .collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(
                rows.iter()
                    .map(|row| row.source_fingerprint.as_str())
                    .collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(
                rows.iter()
                    .map(|row| row.publication_id.as_str())
                    .collect::<Vec<_>>(),
            )),
            Arc::new(UInt32Array::from(
                rows.iter().map(|row| row.ordinal).collect::<Vec<_>>(),
            )),
            Arc::new(UInt32Array::from(
                rows.iter()
                    .map(|row| row.expected_row_count)
                    .collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(
                rows.iter()
                    .map(|row| row.batch_digest.as_str())
                    .collect::<Vec<_>>(),
            )),
            Arc::new(UInt64Array::from(
                rows.iter()
                    .map(|row| row.submitted_at_micros)
                    .collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(
                rows.iter()
                    .map(|row| row.code_git_hash.as_str())
                    .collect::<Vec<_>>(),
            )),
        ],
    )
    .map_err(|error| integrity(format!("batch Arrow rows failed: {error}")))?;
    write_record_batch_parquet(path, batch_schema(), BATCH_PARQUET_SCHEMA, &record)
}

pub(crate) fn write_batch_commit_parquet(
    path: &Path,
    batch_id: &WarehouseBatchId,
    commit: &WarehouseBatchCommit,
) -> Result<(), PersistenceError> {
    let prior = vec![
        commit
            .expected_prior_namespace_head
            .as_ref()
            .map(|id| id.as_str()),
    ];
    let record = RecordBatch::try_new(
        batch_commit_schema(),
        vec![
            Arc::new(UInt16Array::from(vec![commit.format_version])),
            Arc::new(StringArray::from(vec![batch_id.as_str()])),
            Arc::new(UInt32Array::from(vec![commit.expected_semantic_row_count])),
            Arc::new(StringArray::from(prior)),
            Arc::new(StringArray::from(vec![
                commit.expected_prior_namespace_head_fingerprint.as_str(),
            ])),
            Arc::new(StringArray::from(vec![
                commit.query_roots.current_releases.as_str(),
            ])),
            Arc::new(StringArray::from(vec![
                commit.query_roots.decision_history.as_str(),
            ])),
            Arc::new(StringArray::from(vec![
                commit.query_roots.candidate_aliases.as_str(),
            ])),
            Arc::new(StringArray::from(vec![
                commit.query_roots.publication_order.as_str(),
            ])),
            Arc::new(StringArray::from(vec![
                commit.query_roots.entity_lookup.as_str(),
            ])),
            Arc::new(StringArray::from(vec![
                commit.query_roots.dependency_reverse.as_str(),
            ])),
            Arc::new(StringArray::from(vec![
                commit.query_roots.reachable_artifacts.as_str(),
            ])),
            Arc::new(StringArray::from(vec![
                commit.query_roots.deterministic_fingerprint.as_str(),
            ])),
            Arc::new(StringArray::from(vec![
                commit.semantic_batch_digest.as_str(),
            ])),
        ],
    )
    .map_err(|error| integrity(format!("batch-commit Arrow row failed: {error}")))?;
    write_record_batch_parquet(
        path,
        batch_commit_schema(),
        BATCH_COMMIT_PARQUET_SCHEMA,
        &record,
    )
}
