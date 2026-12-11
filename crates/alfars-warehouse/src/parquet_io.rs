//! Synchronous Arrow/Parquet codecs for artifacts, query-index nodes, batches,
//! commits, orphan snapshots, and bounded execution readers (zero `tokio`, zero `sha2`).

use std::collections::HashMap;
use std::io::{self, BufReader, Read, Write};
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
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use parquet::arrow::arrow_reader::{ParquetRecordBatchReader, ParquetRecordBatchReaderBuilder};
use parquet::arrow::{ArrowWriter, ProjectionMask};
use parquet::file::metadata::KeyValue;
use parquet::file::properties::WriterProperties;
use parquet::file::serialized_reader::SerializedFileReader;

use crate::fs_adapter::{WarehouseFile, create_file, open_file};
use crate::types::{
    ARTIFACT_CHUNK_BYTES, ArtifactWriteContext, CanonicalArtifactEncoder, FamilyQueryIndexEntry,
    FamilyQueryIndexKind, FamilyQueryIndexNode, FamilyQueryIndexNodeEncoder, QUERY_INDEX_FANOUT,
    WAREHOUSE_FORMAT_VERSION, WarehouseArtifactManifest, WarehouseBatch, WarehouseBatchCommit,
    WarehouseBatchTrigger, WarehouseEntityKind, WarehouseOrphanSnapshotEntry, WarehouseQueryRoots,
    WarehouseRow, fs_error, hex_digest, integrity, refuse_ungranted_execution_artifact,
    sha256_digest, validate_nonempty_canonical, warehouse_id_error,
};

pub(crate) const ARTIFACT_PARQUET_SCHEMA: &str = "alfars.factor-warehouse.artifact-parquet-1";
pub(crate) const QUERY_INDEX_PARQUET_SCHEMA: &str = "alfars.factor-warehouse.query-index-parquet-1";
pub(crate) const BATCH_PARQUET_SCHEMA: &str = "alfars.factor-warehouse.batch-parquet-2";
pub(crate) const BATCH_COMMIT_PARQUET_SCHEMA: &str =
    "alfars.factor-warehouse.batch-commit-parquet-2";
pub(crate) const ORPHAN_SNAPSHOT_PARQUET_SCHEMA: &str =
    "alfars.factor-warehouse.orphan-snapshot-parquet-1";

pub(crate) enum WarehouseArtifactReaderSource {
    Generic(ParquetRecordBatchReader),
    Execution {
        reader: SerializedFileReader<BoundedChunkFile>,
        retained_decoder_heap: usize,
    },
}

pub struct WarehouseArtifactReader {
    reader: WarehouseArtifactReaderSource,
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

    pub(crate) fn into_first_writer_context(self) -> ArtifactWriteContext {
        self.first_writer
    }

    pub(crate) fn from_bounded_serialized(
        reader: SerializedFileReader<BoundedChunkFile>,
        retained_decoder_heap: usize,
        manifest: WarehouseArtifactManifest,
        first_writer: ArtifactWriteContext,
    ) -> Self {
        Self {
            reader: WarehouseArtifactReaderSource::Execution {
                reader,
                retained_decoder_heap,
            },
            manifest,
            first_writer,
            next_chunk: 0,
            current: io::Cursor::new(Vec::new()),
            delivered: 0,
            complete: Sha256Sink::new(),
            finished: false,
        }
    }

    pub(crate) fn execution_retained_decoder_heap(&self) -> Option<usize> {
        match &self.reader {
            WarehouseArtifactReaderSource::Execution {
                retained_decoder_heap,
                ..
            } => Some(*retained_decoder_heap),
            WarehouseArtifactReaderSource::Generic(_) => None,
        }
    }

    pub(crate) fn manifest(&self) -> &WarehouseArtifactManifest {
        &self.manifest
    }

    pub(crate) fn current_capacity(&self) -> usize {
        self.current.get_ref().capacity()
    }

    fn read_execution_chunk(&mut self, output: &mut [u8]) -> io::Result<usize> {
        let WarehouseArtifactReaderSource::Execution { reader, .. } = &self.reader else {
            return Err(io::Error::other("execution reader source mismatch"));
        };
        loop {
            drop(std::mem::take(self.current.get_mut()));
            self.current.set_position(0);
            if self.next_chunk as usize == self.manifest.ordered_chunk_hashes.len() {
                self.finished = true;
                if self.delivered != self.manifest.total_uncompressed_bytes
                    || !digest_matches_hex(
                        std::mem::take(&mut self.complete).finish().1,
                        &self.manifest.complete_payload_sha256,
                    )
                {
                    return Err(io::Error::other("execution reconstruction mismatch"));
                }
                return Ok(0);
            }
            let payload = read_bounded_artifact_group(
                reader,
                self.next_chunk as usize + 1,
                &self.manifest,
                &self.first_writer,
            )
            .map_err(|error| io::Error::other(error.to_string()))?;
            self.complete.write_all(&payload)?;
            self.delivered = self
                .delivered
                .checked_add(payload.len() as u64)
                .ok_or_else(|| io::Error::other("execution payload length overflow"))?;
            self.next_chunk = self
                .next_chunk
                .checked_add(1)
                .ok_or_else(|| io::Error::other("execution chunk count overflow"))?;
            self.current = io::Cursor::new(payload);
            let read = self.current.read(output)?;
            if read != 0 {
                return Ok(read);
            }
        }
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
            let WarehouseArtifactReaderSource::Generic(reader) = &mut self.reader else {
                return self.read_execution_chunk(buf);
            };
            let batch = match reader.next() {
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

pub(crate) fn digest_matches_hex(digest: [u8; 32], expected: &str) -> bool {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let expected = expected.as_bytes();
    expected.len() == 64
        && digest.iter().enumerate().all(|(index, byte)| {
            expected[2 * index] == HEX[usize::from(byte >> 4)]
                && expected[2 * index + 1] == HEX[usize::from(byte & 15)]
        })
}

pub(crate) fn bounded_fresh_vec<T>(count: usize) -> Result<Vec<T>, PersistenceError> {
    let mut values = Vec::new();
    values.try_reserve_exact(count).map_err(|_| {
        PersistenceError::LimitExceeded(
            "execution artifact exceeded its declared bounded allocation".into(),
        )
    })?;
    Ok(values)
}

pub(crate) struct BoundedChunkFile {
    pub(crate) file: WarehouseFile,
    pub(crate) maximum_span: usize,
    pub(crate) physical_length: u64,
}

impl BoundedChunkFile {
    fn clone_file(&self) -> io::Result<WarehouseFile> {
        #[cfg(windows)]
        {
            self.file.clone_reader()
        }
        #[cfg(not(windows))]
        {
            self.file.try_clone()
        }
    }

    fn checked_span(&self, start: u64, length: usize) -> parquet::errors::Result<()> {
        let length_u64 = u64::try_from(length).map_err(|_| {
            parquet::errors::ParquetError::General("execution read span overflow".into())
        })?;
        if length > self.maximum_span
            || start
                .checked_add(length_u64)
                .is_none_or(|end| end > self.physical_length)
        {
            return Err(parquet::errors::ParquetError::General(
                "execution read outside admitted span".into(),
            ));
        }
        Ok(())
    }
}

impl parquet::file::reader::Length for BoundedChunkFile {
    fn len(&self) -> u64 {
        self.physical_length
    }
}

impl parquet::file::reader::ChunkReader for BoundedChunkFile {
    type T = BufReader<io::Take<WarehouseFile>>;

    fn get_read(&self, start: u64) -> parquet::errors::Result<Self::T> {
        use std::io::{Seek, SeekFrom};
        self.checked_span(start, 0)?;
        let mut file = self.clone_file()?;
        file.seek(SeekFrom::Start(start))?;
        Ok(BufReader::with_capacity(
            8192,
            file.take((self.physical_length - start).min(45)),
        ))
    }

    fn get_bytes(&self, start: u64, length: usize) -> parquet::errors::Result<bytes::Bytes> {
        self.checked_span(start, length)?;
        let mut output = bounded_fresh_vec(length).map_err(|_| {
            parquet::errors::ParquetError::General("execution read reservation refused".into())
        })?;
        output.resize(length, 0);
        #[cfg(windows)]
        self.file.execution_read_exact_at(&mut output, start)?;
        #[cfg(unix)]
        std::os::unix::fs::FileExt::read_exact_at(&self.file, &mut output, start)?;
        #[cfg(not(any(windows, unix)))]
        return Err(parquet::errors::ParquetError::General(
            "execution native reads unavailable".into(),
        ));
        Ok(bytes::Bytes::from(output))
    }
}

fn bounded_profile_error() -> PersistenceError {
    PersistenceError::ResearchUnsupportedFormat(
        "artifact file is outside the admitted execution carrier profile".into(),
    )
}

fn bounded_limit() -> PersistenceError {
    PersistenceError::LimitExceeded(
        "execution artifact exceeded its declared bounded allocation".into(),
    )
}

pub(crate) fn bounded_physical_type(column: usize) -> i64 {
    match column {
        0 | 11 | 12 => 1,
        7 | 9 | 13 => 2,
        _ => 6,
    }
}

pub(crate) fn read_bounded_first_writer(
    reader: &dyn parquet::file::reader::FileReader,
) -> Result<ArtifactWriteContext, PersistenceError> {
    let group = reader
        .get_row_group(0)
        .map_err(|_| bounded_profile_error())?;
    let attempted_at_micros = read_bounded_integer_column(group.as_ref(), 9)?;
    let code_git_hash = visit_bounded_byte_column(group.as_ref(), 10, |bytes| {
        if bytes.is_empty() || bytes.len() > ARTIFACT_CHUNK_BYTES {
            return Err(bounded_profile_error());
        }
        let text = std::str::from_utf8(bytes).map_err(|_| bounded_profile_error())?;
        validate_nonempty_canonical(text, "execution first-writer code")?;
        let mut copy = bounded_fresh_vec(bytes.len())?;
        copy.extend_from_slice(bytes);
        String::from_utf8(copy).map_err(|_| bounded_profile_error())
    })?;
    let context = ArtifactWriteContext {
        attempted_at_micros,
        code_git_hash,
    };
    context.validate()?;
    Ok(context)
}

fn visit_bounded_byte_column<T>(
    group: &dyn parquet::file::reader::RowGroupReader,
    column: usize,
    visit: impl FnOnce(&[u8]) -> Result<T, PersistenceError>,
) -> Result<T, PersistenceError> {
    use parquet::column::reader::ColumnReader;
    let ColumnReader::ByteArrayColumnReader(mut reader) = group
        .get_column_reader(column)
        .map_err(|_| bounded_profile_error())?
    else {
        return Err(bounded_profile_error());
    };
    let mut values = bounded_fresh_vec(1)?;
    let counts = reader
        .read_records(1, None, None, &mut values)
        .map_err(|_| bounded_profile_error())?;
    if counts != (1, 1, 1) || values.len() != 1 {
        return Err(bounded_profile_error());
    }
    visit(values[0].data())
}

fn read_bounded_integer_column(
    group: &dyn parquet::file::reader::RowGroupReader,
    column: usize,
) -> Result<u64, PersistenceError> {
    use parquet::column::reader::ColumnReader;
    match group
        .get_column_reader(column)
        .map_err(|_| bounded_profile_error())?
    {
        ColumnReader::Int32ColumnReader(mut reader) => {
            let mut values = bounded_fresh_vec(1)?;
            let counts = reader
                .read_records(1, None, None, &mut values)
                .map_err(|_| bounded_profile_error())?;
            if counts != (1, 1, 1) || values.len() != 1 {
                return Err(bounded_profile_error());
            }
            Ok(u64::from(values[0] as u32))
        }
        ColumnReader::Int64ColumnReader(mut reader) => {
            let mut values = bounded_fresh_vec(1)?;
            let counts = reader
                .read_records(1, None, None, &mut values)
                .map_err(|_| bounded_profile_error())?;
            if counts != (1, 1, 1) || values.len() != 1 {
                return Err(bounded_profile_error());
            }
            Ok(values[0] as u64)
        }
        _ => Err(bounded_profile_error()),
    }
}

pub(crate) fn read_bounded_artifact_group(
    reader: &dyn parquet::file::reader::FileReader,
    group_index: usize,
    manifest: &WarehouseArtifactManifest,
    context: &ArtifactWriteContext,
) -> Result<Vec<u8>, PersistenceError> {
    const EMPTY_HASH: &[u8] = b"e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
    let chunks = manifest.ordered_chunk_hashes.len();
    if group_index > chunks {
        return Err(bounded_profile_error());
    }
    let length = usize::try_from(manifest.total_uncompressed_bytes).map_err(|_| bounded_limit())?;
    let payload_length = if group_index == 0 {
        0
    } else {
        let offset = (group_index - 1)
            .checked_mul(ARTIFACT_CHUNK_BYTES)
            .ok_or_else(bounded_limit)?;
        length.saturating_sub(offset).min(ARTIFACT_CHUNK_BYTES)
    };
    let group = reader
        .get_row_group(group_index)
        .map_err(|_| bounded_profile_error())?;
    let mut payload = Vec::new();
    for column in 0..17 {
        if matches!(bounded_physical_type(column), 1 | 2) {
            let expected = match column {
                0 => u64::from(WAREHOUSE_FORMAT_VERSION),
                7 => manifest.total_uncompressed_bytes,
                9 => context.attempted_at_micros,
                11 => {
                    if group_index == 0 {
                        u64::from(u32::MAX)
                    } else {
                        (group_index - 1) as u64
                    }
                }
                12 => chunks as u64,
                13 => payload_length as u64,
                _ => return Err(bounded_profile_error()),
            };
            if read_bounded_integer_column(group.as_ref(), column)? != expected {
                return Err(PersistenceError::FingerprintMismatch);
            }
        } else {
            visit_bounded_byte_column(group.as_ref(), column, |bytes| {
                let expected = match column {
                    1 => {
                        if group_index == 0 {
                            b"manifest".as_slice()
                        } else {
                            b"chunk".as_slice()
                        }
                    }
                    2 => manifest.id.as_str().as_bytes(),
                    3 => manifest.artifact_kind.as_bytes(),
                    4 => manifest.semantic_version.as_bytes(),
                    5 => manifest.storage_format.as_bytes(),
                    6 => manifest.source_fingerprint.as_bytes(),
                    8 => manifest.complete_payload_sha256.as_bytes(),
                    10 => context.code_git_hash.as_bytes(),
                    14 => {
                        if group_index == 0 {
                            let mut hashes = bytes.split(|byte| *byte == b'\n');
                            for hash in &manifest.ordered_chunk_hashes {
                                if hashes.next() != Some(hash.as_bytes()) {
                                    return Err(PersistenceError::FingerprintMismatch);
                                }
                            }
                            if hashes.next().is_some() {
                                return Err(PersistenceError::FingerprintMismatch);
                            }
                        } else if !bytes.is_empty() {
                            return Err(PersistenceError::FingerprintMismatch);
                        }
                        return Ok(());
                    }
                    15 => {
                        if bytes.len() != payload_length {
                            return Err(PersistenceError::FingerprintMismatch);
                        }
                        if group_index > 0
                            && !digest_matches_hex(
                                sha256_digest(bytes),
                                &manifest.ordered_chunk_hashes[group_index - 1],
                            )
                        {
                            return Err(PersistenceError::FingerprintMismatch);
                        }
                        payload = bounded_fresh_vec(bytes.len())?;
                        payload.extend_from_slice(bytes);
                        return Ok(());
                    }
                    16 => {
                        if group_index == 0 {
                            EMPTY_HASH
                        } else {
                            manifest.ordered_chunk_hashes[group_index - 1].as_bytes()
                        }
                    }
                    _ => return Err(bounded_profile_error()),
                };
                if bytes != expected {
                    return Err(PersistenceError::FingerprintMismatch);
                }
                Ok(())
            })?;
        }
    }
    Ok(payload)
}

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

fn query_index_schema() -> Arc<Schema> {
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
        reader: WarehouseArtifactReaderSource::Generic(reader),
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

fn schema_metadata(token: &str) -> HashMap<String, String> {
    HashMap::from([
        ("alfars.schema".to_string(), token.to_string()),
        (
            "alfars.format_version".to_string(),
            WAREHOUSE_FORMAT_VERSION.to_string(),
        ),
    ])
}

fn batch_schema() -> Arc<Schema> {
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

fn batch_commit_schema() -> Arc<Schema> {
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

fn parquet_writer_properties(token: &str) -> WriterProperties {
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

fn parquet_schema_matches(actual: &Schema, expected: &Schema) -> bool {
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

fn validate_parquet_metadata(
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
