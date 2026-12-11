//! Policy-quarantined CR-183a bounded-memory `execution_*` Parquet artifact
//! and checkpoint stack (`allowlist = ["alfars-lab"]`).
//!
//! Exposed strictly through [`LegacyExecutionStorageExt`] and
//! [`LegacyExecutionAllocationExt`] (zero inherent `impl <CoreType>` blocks).

use std::fs::File;
use std::io::{self, BufReader, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::Ordering;

use alfars_contracts::domain_ids::warehouse::{WarehouseArtifactId, WarehouseForeignId};
use alfars_core::codec::canonical_json::Sha256Sink;
use alfars_persistence::PersistenceError;
#[cfg(target_os = "linux")]
use alfars_persistence::fs::unix::{
    UnixLockMode, UnixOpenFlags, flock_fd, fstat_fd, fsync_fd, mkdirat_cstr,
    open_dir_nofollow_cstr, openat_cstr, renameat_noreplace_fd, scan_dir_raw_cstr,
    statat_nofollow_cstr, unix_stat_size_bytes, unix_statfs_size_bytes, unlinkat_cstr,
    validate_local_filesystem as validate_unix_local_filesystem,
};
#[cfg(windows)]
use alfars_persistence::fs::windows::{
    WindowsStableDirectory, execution_path_exists_nofollow, execution_remove_verified_file_optional,
};
use parquet::file::metadata::KeyValue;
use parquet::file::properties::WriterProperties;

use crate::checkpoint::{WarehouseCheckpoint, WarehouseCheckpointLease};
#[cfg(target_os = "linux")]
use crate::fs_adapter::unix::write_atomic_head_at_fd;
#[cfg(windows)]
use crate::fs_adapter::windows;
use crate::fs_adapter::{
    LOCAL_STORE_FORMAT, PreparedObject, WarehouseFile, cleanup_empty_staging_attempt, remove_file,
    try_acquire_local_writer_mutex,
};
use crate::parquet_io::{
    ARTIFACT_PARQUET_SCHEMA, BoundedChunkFile, WarehouseArtifactReader, open_artifact_reader,
    read_bounded_artifact_group, read_bounded_first_writer, validate_artifact_storage,
};
use crate::store::{FactorWarehouseStore, PreparedArtifact};
use crate::types::{
    ARTIFACT_CHUNK_BYTES, ARTIFACT_STORAGE_FORMAT, ArtifactWriteContext, Canonical,
    CanonicalArtifactEncoder, EXECUTION_ARTIFACT_KIND, WAREHOUSE_FORMAT_VERSION,
    WarehouseArtifactManifest, fs_error, integrity, is_query_index_artifact, path_text,
    sha256_digest, validate_sha256_hex, warehouse_id_error,
};

/// Extension trait isolating CR-183a bounded-memory execution storage operations
/// off core [`FactorWarehouseStore`] (zero inherent `impl FactorWarehouseStore` in `legacy/`).
pub trait LegacyExecutionStorageExt {
    fn plan_execution_artifact<'a>(
        &'a self,
        context: &'a ArtifactWriteContext,
        source_fingerprint: &'a str,
        additional_bytes: usize,
    ) -> Result<WarehouseExecutionArtifactPlan<'a>, PersistenceError>;

    #[allow(
        clippy::ptr_arg,
        reason = "CR-183a bounded-memory admission verifies Vec::capacity() against plan.encoded_capacity"
    )]
    fn put_execution_artifact(
        &self,
        plan: WarehouseExecutionArtifactPlan<'_>,
        encoder: &dyn CanonicalArtifactEncoder,
        encoded: &Vec<u8>,
    ) -> Result<PreparedArtifact, PersistenceError>;

    fn execution_checkpoint_lease(
        &self,
        key: &WarehouseForeignId,
        additional_bytes: usize,
    ) -> Result<WarehouseCheckpointLease, PersistenceError>;

    fn execution_checkpoint(
        &self,
        key: &WarehouseForeignId,
        additional_bytes: usize,
    ) -> Result<Option<WarehouseCheckpoint>, PersistenceError>;

    fn save_execution_checkpoint(
        &self,
        key: &WarehouseForeignId,
        expected_previous: Option<&str>,
        state: &PreparedArtifact,
        artifacts: &[PreparedArtifact],
        additional_bytes: usize,
    ) -> Result<WarehouseCheckpoint, PersistenceError>;

    fn open_execution_checkpoint_artifact(
        &self,
        checkpoint: &WarehouseCheckpoint,
        id: &WarehouseArtifactId,
        additional_bytes: usize,
    ) -> Result<WarehouseArtifactReader, PersistenceError>;
}

/// Extension trait isolating CR-183a heap-accounting queries off core warehouse handles
/// (obeys `legacy_forbid_inherent_impls` with zero inherent impls in `legacy/`).
pub trait LegacyExecutionAllocationExt {
    fn retained_allocation_bytes(&self) -> Result<usize, PersistenceError>;
}

#[cfg(test)]
thread_local! {
    static EXECUTION_FAIL_BEFORE_HEAD_REPLACEMENT: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

struct ExecutionCheckpointDirectory {
    path: PathBuf,
    #[cfg(target_os = "linux")]
    guards: Vec<std::os::fd::OwnedFd>,
    #[cfg(windows)]
    guard: WindowsStableDirectory,
}

const EXECUTION_ARTIFACT_VERSION: &str = "research-execution-prices.v1";
const EXECUTION_CREATED_BY: &str = "alfars-execution-carrier-v1";
const EXECUTION_COLUMN_NAMES: [&str; 17] = [
    "format_version",
    "record_kind",
    "artifact_id",
    "artifact_kind",
    "semantic_version",
    "storage_format",
    "source_fingerprint",
    "total_uncompressed_bytes",
    "complete_payload_sha256",
    "attempted_at_micros",
    "code_git_hash",
    "chunk_index",
    "chunk_count",
    "chunk_uncompressed_bytes",
    "ordered_chunk_hashes",
    "payload",
    "payload_sha256",
];

fn execution_limit() -> PersistenceError {
    PersistenceError::LimitExceeded(
        "execution artifact allocation or geometry exceeds admission".into(),
    )
}

fn execution_profile_error() -> PersistenceError {
    PersistenceError::ResearchUnsupportedFormat(
        "execution artifact requires the admitted UNCOMPRESSED V1/PLAIN physical profile".into(),
    )
}

fn execution_add(a: usize, b: usize) -> Result<usize, PersistenceError> {
    a.checked_add(b).ok_or_else(execution_limit)
}

fn execution_mul(a: usize, b: usize) -> Result<usize, PersistenceError> {
    a.checked_mul(b).ok_or_else(execution_limit)
}

fn execution_sum(values: &[usize]) -> Result<usize, PersistenceError> {
    values
        .iter()
        .try_fold(0, |sum, value| execution_add(sum, *value))
}

fn execution_require(condition: bool) -> Result<(), PersistenceError> {
    if condition {
        Ok(())
    } else {
        Err(execution_profile_error())
    }
}

fn execution_groups(length: usize) -> Result<usize, PersistenceError> {
    let chunks = length.div_ceil(ARTIFACT_CHUNK_BYTES).max(1);
    let groups = execution_add(chunks, 1)?;
    if groups > 32_768 {
        return Err(execution_limit());
    }
    Ok(groups)
}

fn execution_footer_bound(groups: usize) -> Result<usize, PersistenceError> {
    execution_add(1076, execution_mul(2444, groups)?)
}

fn execution_physical_bound(length: usize, code_bytes: usize) -> Result<usize, PersistenceError> {
    let groups = execution_groups(length)?;
    let chunks = groups - 1;
    execution_sum(&[
        12,
        length,
        execution_mul(65, chunks)? - 1,
        431,
        execution_mul(428, chunks)?,
        execution_mul(groups, code_bytes)?,
        execution_mul(765, groups)?,
        execution_footer_bound(groups)?,
    ])
}

fn execution_physical_type(column: usize) -> i64 {
    match column {
        0 | 11..=13 => 1,
        7 | 9 => 2,
        _ => 6,
    }
}

fn execution_integer_bits(column: usize) -> Option<u8> {
    match column {
        0 => Some(16),
        7 | 9 => Some(64),
        11..=13 => Some(32),
        _ => None,
    }
}

// A single fixed scratch owner is shared by footer and page visits. This parser
// never materializes a declared collection, byte array, Thrift object or footer.
struct ExecutionCompact<'a> {
    file: &'a mut WarehouseFile,
    position: u64,
    end: u64,
    cache_start: u64,
    cache_len: usize,
    cache: [u8; 4096],
}

impl ExecutionCompact<'_> {
    fn at(&mut self, position: u64, end: u64) -> Result<(), PersistenceError> {
        execution_require(position <= end)?;
        self.position = position;
        self.end = end;
        Ok(())
    }

    fn byte(&mut self) -> Result<u8, PersistenceError> {
        use std::io::{Seek, SeekFrom};
        execution_require(self.position < self.end)?;
        if self.position < self.cache_start
            || self.position - self.cache_start >= self.cache_len as u64
        {
            self.file
                .seek(SeekFrom::Start(self.position))
                .map_err(fs_error)?;
            let count = usize::try_from((self.end - self.position).min(4096))
                .map_err(|_| execution_limit())?;
            self.file
                .read_exact(&mut self.cache[..count])
                .map_err(fs_error)?;
            self.cache_start = self.position;
            self.cache_len = count;
        }
        let value = self.cache[(self.position - self.cache_start) as usize];
        self.position += 1;
        Ok(value)
    }

    fn exact(&mut self, expected: &[u8]) -> Result<(), PersistenceError> {
        for expected in expected {
            execution_require(self.byte()? == *expected)?;
        }
        Ok(())
    }

    fn unsigned(&mut self, bits: u32) -> Result<u64, PersistenceError> {
        let count = bits.div_ceil(7);
        let mut value = 0_u64;
        for index in 0..count {
            let byte = self.byte()?;
            let low = u64::from(byte & 127);
            let shift = index * 7;
            execution_require(shift < 64 && low <= (u64::MAX >> shift))?;
            value |= low << shift;
            if byte & 128 == 0 {
                execution_require(index == 0 || low != 0)?;
                execution_require(bits == 64 || value < (1_u64 << bits))?;
                return Ok(value);
            }
        }
        Err(execution_profile_error())
    }

    fn integer(&mut self, bits: u32) -> Result<i64, PersistenceError> {
        let value = self.unsigned(bits)?;
        Ok(((value >> 1) as i64) ^ -((value & 1) as i64))
    }

    fn number(&mut self, bits: u32, expected: i64) -> Result<(), PersistenceError> {
        execution_require(self.integer(bits)? == expected)
    }

    // The grammar fixes each field delta and type. Extended field IDs, reordered
    // fields and duplicates therefore have no successful decoding branch.
    fn field(&mut self, previous: u8, id: u8, kind: u8) -> Result<(), PersistenceError> {
        execution_require(id > previous && id - previous <= 15)?;
        execution_require(self.byte()? == ((id - previous) << 4) | kind)
    }

    fn stop(&mut self) -> Result<(), PersistenceError> {
        self.exact(&[0])
    }

    fn list(&mut self, kind: u8, length: usize) -> Result<(), PersistenceError> {
        let header = self.byte()?;
        execution_require(header & 15 == kind)?;
        let count = if header >> 4 == 15 {
            let count = usize::try_from(self.unsigned(32)?).map_err(|_| execution_limit())?;
            execution_require(count >= 15)?;
            count
        } else {
            usize::from(header >> 4)
        };
        execution_require(count == length)
    }

    fn text(&mut self, expected: &str) -> Result<(), PersistenceError> {
        execution_require(self.unsigned(32)? == expected.len() as u64)?;
        self.exact(expected.as_bytes())
    }

    fn schema(&mut self) -> Result<(), PersistenceError> {
        self.list(12, 18)?;
        self.field(0, 4, 8)?;
        self.text("schema")?;
        self.field(4, 5, 5)?;
        self.number(32, 17)?;
        self.stop()?;
        for (column, name) in EXECUTION_COLUMN_NAMES.iter().enumerate() {
            self.field(0, 1, 5)?;
            self.number(32, execution_physical_type(column))?;
            self.field(1, 3, 5)?;
            self.number(32, 0)?;
            self.field(3, 4, 8)?;
            self.text(name)?;
            if let Some(bits) = execution_integer_bits(column) {
                self.field(4, 6, 5)?;
                self.number(
                    32,
                    match bits {
                        16 => 12,
                        32 => 13,
                        _ => 14,
                    },
                )?;
                self.field(6, 10, 12)?;
                self.field(0, 10, 12)?;
                self.field(0, 1, 3)?;
                self.exact(&[bits])?;
                self.field(1, 2, 2)?; // compact boolean false is in the field header
                self.stop()?;
                self.stop()?;
            } else if !matches!(column, 14 | 15) {
                self.field(4, 6, 5)?;
                self.number(32, 0)?;
                self.field(6, 10, 12)?;
                self.field(0, 1, 12)?;
                self.stop()?;
                self.stop()?;
            }
            self.stop()?;
        }
        Ok(())
    }

    fn page(
        &mut self,
        offset: u64,
        span: u64,
        column: usize,
        group: usize,
        length: usize,
        code_bytes: &mut Option<usize>,
    ) -> Result<(), PersistenceError> {
        let footer_position = self.position;
        let footer_end = self.end;
        let end = offset.checked_add(span).ok_or_else(execution_limit)?;
        self.at(offset, end)?;
        self.field(0, 1, 5)?;
        self.number(32, 0)?; // DATA_PAGE
        self.field(1, 2, 5)?;
        let body = usize::try_from(self.integer(32)?).map_err(|_| execution_profile_error())?;
        self.field(2, 3, 5)?;
        self.number(32, body as i64)?;
        self.field(3, 5, 12)?;
        self.field(0, 1, 5)?;
        self.number(32, 1)?;
        self.field(1, 2, 5)?;
        self.number(32, 0)?; // PLAIN
        self.field(2, 3, 5)?;
        self.number(32, 3)?; // RLE levels, REQUIRED => no level bytes
        self.field(3, 4, 5)?;
        self.number(32, 3)?;
        self.stop()?;
        self.stop()?;
        execution_require(self.position - offset <= 45)?;
        execution_require(self.position.checked_add(body as u64) == Some(end))?;
        let expected = if execution_physical_type(column) == 1 {
            Some(4)
        } else if execution_physical_type(column) == 2 {
            Some(8)
        } else {
            None
        };
        if let Some(expected) = expected {
            execution_require(body == expected)?;
        } else {
            let mut prefix = [0_u8; 4];
            for byte in &mut prefix {
                *byte = self.byte()?;
            }
            let bytes = u32::from_le_bytes(prefix) as usize;
            execution_require(execution_add(bytes, 4)? == body)?;
            let chunks = execution_groups(length)? - 1;
            let expected = match column {
                1 => Some(if group == 0 { 8 } else { 5 }),
                2 | 6 | 8 | 16 => Some(64),
                3 => Some(31),
                4 => Some(28),
                5 => Some(32),
                14 => Some(if group == 0 {
                    execution_mul(65, chunks)? - 1
                } else {
                    0
                }),
                15 => Some(if group == 0 {
                    0
                } else {
                    length
                        .saturating_sub(execution_mul(group - 1, ARTIFACT_CHUNK_BYTES)?)
                        .min(ARTIFACT_CHUNK_BYTES)
                }),
                10 => None,
                _ => return Err(execution_profile_error()),
            };
            if let Some(expected) = expected {
                execution_require(bytes == expected)?;
            } else {
                execution_require(bytes > 0 && bytes <= ARTIFACT_CHUNK_BYTES)?;
                if let Some(expected) = *code_bytes {
                    execution_require(bytes == expected)?;
                } else {
                    *code_bytes = Some(bytes);
                }
            }
            // UTF-8 is checked without a decoded String or a whole text buffer.
            if !matches!(column, 14 | 15) {
                self.utf8(bytes)?;
            }
        }
        self.at(footer_position, footer_end)
    }

    fn utf8(&mut self, length: usize) -> Result<(), PersistenceError> {
        let mut remaining = 0;
        let mut low = 0x80;
        let mut high = 0xbf;
        for _ in 0..length {
            let byte = self.byte()?;
            if remaining != 0 {
                execution_require(byte >= low && byte <= high)?;
                remaining -= 1;
                low = 0x80;
                high = 0xbf;
            } else {
                match byte {
                    0..=0x7f => (),
                    0xc2..=0xdf => remaining = 1,
                    0xe0 => {
                        remaining = 2;
                        low = 0xa0;
                    }
                    0xe1..=0xec | 0xee..=0xef => remaining = 2,
                    0xed => {
                        remaining = 2;
                        high = 0x9f;
                    }
                    0xf0 => {
                        remaining = 3;
                        low = 0x90;
                    }
                    0xf1..=0xf3 => remaining = 3,
                    0xf4 => {
                        remaining = 3;
                        high = 0x8f;
                    }
                    _ => return Err(execution_profile_error()),
                }
            }
        }
        execution_require(remaining == 0)
    }

    fn column(
        &mut self,
        column: usize,
        group: usize,
        length: usize,
        physical_end: u64,
        next: &mut u64,
        code_bytes: &mut Option<usize>,
    ) -> Result<u64, PersistenceError> {
        self.field(0, 2, 6)?;
        self.number(64, 0)?;
        self.field(2, 3, 12)?;
        self.field(0, 1, 5)?;
        self.number(32, execution_physical_type(column))?;
        self.field(1, 2, 9)?;
        self.list(5, 2)?;
        self.number(32, 0)?;
        self.number(32, 3)?;
        self.field(2, 3, 9)?;
        self.list(8, 1)?;
        self.text(EXECUTION_COLUMN_NAMES[column])?;
        self.field(3, 4, 5)?;
        self.number(32, 0)?;
        self.field(4, 5, 6)?;
        self.number(64, 1)?;
        self.field(5, 6, 6)?;
        let span = u64::try_from(self.integer(64)?).map_err(|_| execution_profile_error())?;
        self.field(6, 7, 6)?;
        self.number(64, span as i64)?;
        self.field(7, 9, 6)?;
        let offset = u64::try_from(self.integer(64)?).map_err(|_| execution_profile_error())?;
        execution_require(offset == *next)?;
        let end = offset.checked_add(span).ok_or_else(execution_limit)?;
        execution_require(end <= physical_end)?;
        self.field(9, 13, 9)?;
        self.list(12, 1)?;
        self.field(0, 1, 5)?;
        self.number(32, 0)?;
        self.field(1, 2, 5)?;
        self.number(32, 0)?;
        self.field(2, 3, 5)?;
        self.number(32, 1)?;
        self.stop()?;
        self.stop()?;
        self.stop()?;
        self.page(offset, span, column, group, length, code_bytes)?;
        *next = end;
        Ok(span)
    }
}

// Called on the same immutable handle retained through decoder and consumer.
// Expected logical geometry is already admitted from the manifest; it is never
// obtained by trusting arbitrary footer counts or decoding a manifest row first.
fn preflight_execution_file(
    file: &mut WarehouseFile,
    length: usize,
    physical: u64,
) -> Result<(usize, usize), PersistenceError> {
    use std::io::{Seek, SeekFrom};
    let groups = execution_groups(length)?;
    execution_require(physical >= 12)?;
    execution_require(physical <= execution_physical_bound(length, ARTIFACT_CHUNK_BYTES)? as u64)?;
    file.seek(SeekFrom::Start(0)).map_err(fs_error)?;
    let mut magic = [0_u8; 4];
    file.read_exact(&mut magic).map_err(fs_error)?;
    execution_require(&magic == b"PAR1")?;
    file.seek(SeekFrom::Start(physical - 8)).map_err(fs_error)?;
    let mut trailer = [0_u8; 8];
    file.read_exact(&mut trailer).map_err(fs_error)?;
    execution_require(&trailer[4..] == b"PAR1")?;
    let footer = u32::from_le_bytes(
        trailer[..4]
            .try_into()
            .map_err(|_| execution_profile_error())?,
    ) as usize;
    execution_require(footer <= execution_footer_bound(groups)?)?;
    let start = physical
        .checked_sub(8 + footer as u64)
        .ok_or_else(execution_profile_error)?;
    execution_require(start >= 4)?;
    let mut reader = ExecutionCompact {
        file,
        position: start,
        end: physical - 8,
        cache_start: 0,
        cache_len: 0,
        cache: [0; 4096],
    };
    reader.field(0, 1, 5)?;
    reader.number(32, 1)?;
    reader.field(1, 2, 9)?;
    reader.schema()?;
    reader.field(2, 3, 6)?;
    reader.number(64, groups as i64)?;
    reader.field(3, 4, 9)?;
    reader.list(12, groups)?;
    let mut next = 4_u64;
    let mut code_bytes = None;
    for group in 0..groups {
        let first = next;
        reader.field(0, 1, 9)?;
        reader.list(12, 17)?;
        let mut total = 0_u64;
        for column in 0..17 {
            total = total
                .checked_add(reader.column(
                    column,
                    group,
                    length,
                    start,
                    &mut next,
                    &mut code_bytes,
                )?)
                .ok_or_else(execution_limit)?;
        }
        reader.field(1, 2, 6)?;
        reader.number(64, total as i64)?;
        reader.field(2, 3, 6)?;
        reader.number(64, 1)?;
        reader.field(3, 5, 6)?;
        reader.number(64, first as i64)?;
        reader.field(5, 6, 6)?;
        reader.number(64, total as i64)?;
        reader.field(6, 7, 4)?;
        reader.number(16, group as i64)?;
        reader.stop()?;
    }
    execution_require(next == start)?;
    reader.field(4, 5, 9)?;
    reader.list(12, 2)?;
    for (key, value) in [
        ("alfars.schema", ARTIFACT_PARQUET_SCHEMA),
        ("alfars.format_version", "1"),
    ] {
        reader.field(0, 1, 8)?;
        reader.text(key)?;
        reader.field(1, 2, 8)?;
        reader.text(value)?;
        reader.stop()?;
    }
    reader.field(5, 6, 8)?;
    reader.text(EXECUTION_CREATED_BY)?;
    match reader.byte()? {
        0 => (),
        0x19 => {
            reader.list(12, 17)?;
            for _ in 0..17 {
                reader.field(0, 1, 12)?;
                reader.stop()?;
                reader.stop()?;
            }
            reader.stop()?;
        }
        _ => return Err(execution_profile_error()),
    }
    execution_require(reader.position == reader.end)?;
    let code_bytes = code_bytes.ok_or_else(execution_profile_error)?;
    execution_require(physical <= execution_physical_bound(length, code_bytes)? as u64)?;
    Ok((footer, code_bytes))
}

fn execution_arc_overhead<T>() -> Result<usize, PersistenceError> {
    execution_add(
        execution_mul(2, std::mem::size_of::<usize>())?,
        std::mem::align_of::<T>() - 1,
    )
}

fn execution_manifest_heap(
    manifest: &WarehouseArtifactManifest,
) -> Result<usize, PersistenceError> {
    let mut bytes = execution_sum(&[
        manifest.id.heap_capacity(),
        manifest.artifact_kind.capacity(),
        manifest.semantic_version.capacity(),
        manifest.storage_format.capacity(),
        manifest.complete_payload_sha256.capacity(),
        manifest.source_fingerprint.capacity(),
        execution_mul(
            manifest.ordered_chunk_hashes.capacity(),
            std::mem::size_of::<String>(),
        )?,
    ])?;
    for hash in &manifest.ordered_chunk_hashes {
        bytes = execution_add(bytes, hash.capacity())?;
    }
    Ok(bytes)
}

impl LegacyExecutionAllocationExt for PreparedArtifact {
    fn retained_allocation_bytes(&self) -> Result<usize, PersistenceError> {
        let bytes = execution_sum(&[
            std::mem::size_of::<Self>(),
            self.canonical_root.capacity(),
            self.namespace.capacity(),
            self.attempt.capacity(),
            execution_manifest_heap(&self.manifest)?,
            self.first_writer.code_git_hash.capacity(),
            self.object.staged_path.capacity(),
            self.object.final_path.capacity(),
            self.object.file_sha256.capacity(),
            self.preparation_fingerprint.capacity(),
        ])?;
        #[cfg(windows)]
        let bytes = execution_add(bytes, self.object.binding.retained_heap_bytes()?)?;
        Ok(bytes)
    }
}

// Compare canonical lowercase digest text using a fixed output, with no String.

fn execution_digest_matches(digest: [u8; 32], expected: &str) -> bool {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut output = [0_u8; 64];
    for (index, byte) in digest.iter().enumerate() {
        output[2 * index] = HEX[usize::from(byte >> 4)];
        output[2 * index + 1] = HEX[usize::from(byte & 15)];
    }
    output.as_slice() == expected.as_bytes()
}

fn execution_arc<T>() -> Result<usize, PersistenceError> {
    execution_add(std::mem::size_of::<T>(), execution_arc_overhead::<T>()?)
}

fn execution_layout(fields: &[(usize, usize)]) -> Result<usize, PersistenceError> {
    let alignment = fields.iter().map(|field| field.1).max().unwrap_or(1);
    let fields_bytes = fields
        .iter()
        .try_fold(0, |sum, field| execution_add(sum, field.0))?;
    execution_add(fields_bytes, execution_mul(fields.len(), alignment - 1)?)
}

fn execution_layout_field<T>() -> (usize, usize) {
    (std::mem::size_of::<T>(), std::mem::align_of::<T>())
}

fn execution_schema_bound() -> Result<usize, PersistenceError> {
    use parquet::schema::types::{
        ColumnDescPtr, ColumnDescriptor, SchemaDescriptor, Type, TypePtr,
    };
    execution_sum(&[
        execution_mul(18, execution_arc::<Type>()?)?,
        execution_mul(17, execution_arc::<ColumnDescriptor>()?)?,
        execution_arc::<SchemaDescriptor>()?,
        execution_mul(17, std::mem::size_of::<TypePtr>())?,
        execution_mul(17, std::mem::size_of::<ColumnDescPtr>())?,
        execution_mul(17, std::mem::size_of::<usize>())?,
        execution_mul(68, std::mem::size_of::<String>())?,
        532,
        execution_mul(16, std::mem::size_of::<&str>())?,
    ])
}

fn execution_writer_bound(groups: usize) -> Result<usize, PersistenceError> {
    use parquet::basic::{ColumnOrder, Encoding};
    use parquet::bloom_filter::Sbbf;
    use parquet::file::metadata::{
        ColumnChunkMetaData, FileMetaData, PageEncodingStats, ParquetMetaData, RowGroupMetaData,
    };
    use parquet::file::page_index::{
        column_index::ColumnIndexMetaData, offset_index::OffsetIndexMetaData,
    };
    use parquet::file::properties::{BloomFilterPosition, WriterPropertiesBuilder};
    use parquet::file::writer::{
        SerializedColumnWriter, SerializedFileWriter, SerializedPageWriter,
        SerializedRowGroupWriter,
    };
    use std::mem::{MaybeUninit, size_of};
    let bit_writer = execution_layout(&[
        execution_layout_field::<Vec<u8>>(),
        execution_layout_field::<u64>(),
        execution_layout_field::<u8>(),
    ])?;
    let plain_encoder = execution_layout(&[
        execution_layout_field::<Vec<u8>>(),
        (bit_writer, std::mem::align_of::<usize>()),
        (0, 1),
    ])?;
    let encoding_leaf = execution_layout(&[
        execution_layout_field::<Option<std::ptr::NonNull<()>>>(),
        execution_layout_field::<MaybeUninit<u16>>(),
        execution_layout_field::<u16>(),
        execution_layout_field::<[MaybeUninit<Encoding>; 11]>(),
        execution_layout_field::<[MaybeUninit<()>; 11]>(),
    ])?;
    let column_callbacks = execution_add(
        execution_layout(&[execution_layout_field::<&mut ()>(); 7])?,
        size_of::<Box<dyn FnOnce()>>(),
    )?;
    let group_callback = execution_layout(&[
        execution_layout_field::<&mut ()>(),
        execution_layout_field::<&mut ()>(),
        execution_layout_field::<&mut ()>(),
        execution_layout_field::<&mut ()>(),
        execution_layout_field::<BloomFilterPosition>(),
    ])?;
    let properties = execution_sum(&[
        execution_arc::<WriterProperties>()?,
        size_of::<WriterPropertiesBuilder>(),
        25,
        2 * 27,
        4 * size_of::<KeyValue>(),
        2 * 77,
        17 * size_of::<ColumnOrder>(),
    ])?;
    // BW is the separately accepted pinned std default BufWriter allocation
    // inside Parquet TrackedWrite. Its inline header is already inside writer.
    let writer_fixed = execution_sum(&[
        size_of::<SerializedFileWriter<WarehouseFile>>(),
        size_of::<SerializedRowGroupWriter<'static, WarehouseFile>>(),
        size_of::<SerializedColumnWriter<'static>>(),
        size_of::<SerializedPageWriter<'static, WarehouseFile>>(),
        plain_encoder,
        encoding_leaf,
        4 * size_of::<PageEncodingStats>(),
        column_callbacks,
        group_callback,
        size_of::<ParquetMetaData>(),
        size_of::<FileMetaData>(),
        8192,
    ])?;
    let column = size_of::<ColumnChunkMetaData>();
    let encoding_stats = size_of::<PageEncodingStats>();
    let row_group = size_of::<RowGroupMetaData>();
    let outer = execution_mul(
        execution_mul(3, groups)?.max(4),
        execution_add(row_group, 3 * size_of::<Vec<()>>())?,
    )?;
    let metadata = execution_sum(&[
        outer,
        execution_mul(
            execution_mul(17, groups)?,
            execution_sum(&[
                column,
                encoding_stats,
                size_of::<Option<Sbbf>>(),
                size_of::<Option<ColumnIndexMetaData>>(),
                size_of::<Option<OffsetIndexMetaData>>(),
            ])?,
        )?,
        execution_mul(17, execution_add(column, encoding_stats)?)?,
        execution_arc::<RowGroupMetaData>()?,
    ])?;
    let page = execution_add(ARTIFACT_CHUNK_BYTES, 4)?;
    let shared = execution_sum(&[
        size_of::<*mut u8>(),
        size_of::<usize>(),
        size_of::<std::sync::atomic::AtomicUsize>(),
    ])?;
    let variable = execution_sum(&[
        ARTIFACT_CHUNK_BYTES.max(8),
        page.max(16),
        page.max(8),
        256,
        4,
        4,
        execution_mul(3, shared)?,
    ])?;
    execution_sum(&[
        execution_schema_bound()?,
        properties,
        writer_fixed,
        metadata,
        variable,
    ])
}

fn execution_reader_bound(groups: usize, footer: usize) -> Result<usize, PersistenceError> {
    use parquet::basic::{ColumnOrder, ConvertedType, LogicalType, Repetition, Type};
    use parquet::column::reader::ColumnReader;
    use parquet::data_type::ByteArray;
    use parquet::file::metadata::{
        ColumnChunkMetaData, PageEncodingStats, ParquetMetaData, RowGroupMetaData,
    };
    use parquet::file::properties::ReaderProperties;
    use parquet::file::serialized_reader::{
        SerializedFileReader, SerializedPageReader, SerializedRowGroupReader,
    };
    use parquet::schema::types::TypePtr;
    use std::mem::{align_of, size_of};
    let bit_reader = execution_layout(&[
        execution_layout_field::<bytes::Bytes>(),
        execution_layout_field::<u64>(),
        execution_layout_field::<usize>(),
        execution_layout_field::<usize>(),
    ])?;
    let bit_reader_option =
        execution_sum(&[bit_reader, size_of::<usize>(), align_of::<usize>() - 1])?;
    let plain_decoder = execution_layout(&[
        execution_layout_field::<usize>(),
        execution_layout_field::<usize>(),
        execution_layout_field::<i32>(),
        execution_layout_field::<Option<bytes::Bytes>>(),
        (bit_reader_option, align_of::<usize>()),
        (0, 1),
    ])?;
    let schema_element = execution_layout(&[
        execution_layout_field::<Option<Type>>(),
        execution_layout_field::<Option<i32>>(),
        execution_layout_field::<Option<Repetition>>(),
        execution_layout_field::<&str>(),
        execution_layout_field::<Option<i32>>(),
        execution_layout_field::<Option<ConvertedType>>(),
        execution_layout_field::<Option<i32>>(),
        execution_layout_field::<Option<i32>>(),
        execution_layout_field::<Option<i32>>(),
        execution_layout_field::<Option<LogicalType>>(),
    ])?;
    let shared = execution_sum(&[
        size_of::<*mut u8>(),
        size_of::<usize>(),
        size_of::<std::sync::atomic::AtomicUsize>(),
    ])?;
    let fixed = execution_sum(&[
        size_of::<SerializedFileReader<BoundedChunkFile>>(),
        execution_arc::<ParquetMetaData>()?,
        execution_arc::<BoundedChunkFile>()?,
        execution_arc::<ReaderProperties>()?,
        size_of::<SerializedRowGroupReader<'static, BoundedChunkFile>>(),
        size_of::<ColumnReader>(),
        size_of::<SerializedPageReader<BoundedChunkFile>>(),
        plain_decoder,
        size_of::<Vec<ByteArray>>(),
        size_of::<BufReader<io::Take<WarehouseFile>>>(),
        size_of::<ByteArray>().max(size_of::<i64>()),
        8192,
        32,
        shared,
    ])?;
    let metadata = execution_sum(&[
        execution_mul(groups, size_of::<RowGroupMetaData>())?,
        execution_mul(
            execution_mul(17, groups)?,
            execution_add(
                size_of::<ColumnChunkMetaData>(),
                size_of::<PageEncodingStats>(),
            )?,
        )?,
        17 * size_of::<ColumnOrder>(),
        2 * size_of::<KeyValue>(),
        27,
        77,
        execution_schema_bound()?,
    ])?;
    let footer_phase = execution_sum(&[
        footer,
        execution_mul(18, schema_element)?,
        size_of::<TypePtr>(),
    ])?;
    let page_phase = execution_sum(&[ARTIFACT_CHUNK_BYTES, 4, ARTIFACT_CHUNK_BYTES.max(8)])?;
    execution_sum(&[fixed, metadata, footer_phase.max(page_phase)])
}

fn execution_fresh_vec<T>(count: usize) -> Result<Vec<T>, PersistenceError> {
    execution_mul(count, std::mem::size_of::<T>())?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| execution_limit())?;
    if std::mem::size_of::<T>() != 0 && values.capacity() > count {
        return Err(execution_limit());
    }
    Ok(values)
}

fn execution_schema() -> Result<parquet::schema::types::TypePtr, PersistenceError> {
    use parquet::basic::{LogicalType, Repetition, Type as PhysicalType};
    use parquet::schema::types::Type;
    let mut fields = execution_fresh_vec(17)?;
    for (column, name) in EXECUTION_COLUMN_NAMES.iter().enumerate() {
        let physical = match execution_physical_type(column) {
            1 => PhysicalType::INT32,
            2 => PhysicalType::INT64,
            _ => PhysicalType::BYTE_ARRAY,
        };
        let logical = match execution_integer_bits(column) {
            Some(bits) => Some(LogicalType::Integer {
                bit_width: bits as i8,
                is_signed: false,
            }),
            None if !matches!(column, 14 | 15) => Some(LogicalType::String),
            None => None,
        };
        let field = Type::primitive_type_builder(name, physical)
            .with_repetition(Repetition::REQUIRED)
            .with_logical_type(logical)
            .build()
            .map_err(|_| execution_profile_error())?;
        fields.push(Arc::new(field));
    }
    Type::group_type_builder("schema")
        .with_fields(fields)
        .build()
        .map(Arc::new)
        .map_err(|_| execution_profile_error())
}

// This sink owns exactly the serial writer phase, with H separate from WV.
// Callers must also admit and retain the enclosing manifest/path/file graph.
fn write_execution_artifact_file(
    file: WarehouseFile,
    manifest: &WarehouseArtifactManifest,
    context: &ArtifactWriteContext,
    encoded: &[u8],
    additional_bytes: usize,
) -> Result<WarehouseFile, PersistenceError> {
    use parquet::basic::{Compression, Encoding};
    use parquet::data_type::{ByteArray, ByteArrayType, Int32Type, Int64Type};
    use parquet::file::properties::{EnabledStatistics, WriterVersion};
    use parquet::file::writer::SerializedFileWriter;
    let groups = execution_groups(encoded.len())?;
    let chunks = groups - 1;
    let hash_list_len = execution_mul(65, chunks)? - 1;
    let required = execution_add(execution_writer_bound(groups)?, hash_list_len)?;
    if required > additional_bytes {
        return Err(execution_limit());
    }
    if manifest.artifact_kind != EXECUTION_ARTIFACT_KIND
        || manifest.semantic_version != EXECUTION_ARTIFACT_VERSION
        || manifest.total_uncompressed_bytes != encoded.len() as u64
        || manifest.ordered_chunk_hashes.len() != chunks
        || !execution_digest_matches(sha256_digest(encoded), &manifest.complete_payload_sha256)
    {
        return Err(PersistenceError::FingerprintMismatch);
    }
    validate_sha256_hex(manifest.id.as_str(), "execution artifact id")?;
    validate_sha256_hex(&manifest.source_fingerprint, "execution artifact source")?;
    if manifest.format_version != WAREHOUSE_FORMAT_VERSION
        || manifest.storage_format != ARTIFACT_STORAGE_FORMAT
    {
        return Err(execution_profile_error());
    }
    let mut identity = Canonical::domain(b"alfars.warehouse-artifact\0");
    identity.string(&manifest.artifact_kind)?;
    identity.string(&manifest.semantic_version)?;
    identity.string(&manifest.source_fingerprint)?;
    identity.u64(manifest.total_uncompressed_bytes);
    identity.string(&manifest.complete_payload_sha256)?;
    if !execution_digest_matches(identity.finish(), manifest.id.as_str()) {
        return Err(PersistenceError::FingerprintMismatch);
    }
    context.validate()?;
    if context.code_git_hash.len() > ARTIFACT_CHUNK_BYTES {
        return Err(execution_profile_error());
    }
    // Validate the supplied manifest hashes against the exact caller-held E.
    // This also handles the canonical empty chunk without allocating a payload.
    for (index, expected_hash) in manifest.ordered_chunk_hashes.iter().enumerate() {
        let start = execution_mul(index, ARTIFACT_CHUNK_BYTES)?;
        let end = execution_add(start, ARTIFACT_CHUNK_BYTES)?.min(encoded.len());
        let payload = encoded.get(start..end).ok_or_else(execution_limit)?;
        if !execution_digest_matches(sha256_digest(payload), expected_hash) {
            return Err(PersistenceError::FingerprintMismatch);
        }
    }
    let mut hash_list = execution_fresh_vec(hash_list_len)?;
    for (index, hash) in manifest.ordered_chunk_hashes.iter().enumerate() {
        if index != 0 {
            hash_list.push(b'\n');
        }
        hash_list.extend_from_slice(hash.as_bytes());
    }
    let schema = execution_schema()?;
    let properties = WriterProperties::builder()
        .set_writer_version(WriterVersion::PARQUET_1_0)
        .set_created_by(EXECUTION_CREATED_BY.to_string())
        .set_compression(Compression::UNCOMPRESSED)
        .set_encoding(Encoding::PLAIN)
        .set_dictionary_enabled(false)
        .set_statistics_enabled(EnabledStatistics::None)
        .set_offset_index_disabled(true)
        .set_bloom_filter_enabled(false)
        .set_write_batch_size(1)
        .set_key_value_metadata(Some(vec![
            KeyValue::new(
                "alfars.schema".to_string(),
                ARTIFACT_PARQUET_SCHEMA.to_string(),
            ),
            KeyValue::new("alfars.format_version".to_string(), "1".to_string()),
        ]))
        .build();
    let mut writer = SerializedFileWriter::new(file, schema, Arc::new(properties))
        .map_err(|_| integrity("execution artifact writer construction failed"))?;
    const EMPTY_HASH: &[u8] = b"e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
    for group_index in 0..groups {
        let payload = if group_index == 0 {
            &[][..]
        } else {
            let start = execution_mul(group_index - 1, ARTIFACT_CHUNK_BYTES)?;
            let end = execution_add(start, ARTIFACT_CHUNK_BYTES)?.min(encoded.len());
            encoded.get(start..end).ok_or_else(execution_limit)?
        };
        let mut group = writer
            .next_row_group()
            .map_err(|_| integrity("execution artifact row-group construction failed"))?;
        for column_index in 0..17 {
            let mut column = group
                .next_column()
                .map_err(|_| integrity("execution artifact column construction failed"))?
                .ok_or_else(execution_profile_error)?;
            let written = match execution_physical_type(column_index) {
                1 => {
                    let value = match column_index {
                        0 => u32::from(WAREHOUSE_FORMAT_VERSION),
                        11 => {
                            if group_index == 0 {
                                u32::MAX
                            } else {
                                u32::try_from(group_index - 1).map_err(|_| execution_limit())?
                            }
                        }
                        12 => u32::try_from(chunks).map_err(|_| execution_limit())?,
                        13 => u32::try_from(payload.len()).map_err(|_| execution_limit())?,
                        _ => return Err(execution_profile_error()),
                    };
                    column
                        .typed::<Int32Type>()
                        .write_batch(&[value as i32], None, None)
                }
                2 => {
                    let value = if column_index == 7 {
                        manifest.total_uncompressed_bytes
                    } else {
                        context.attempted_at_micros
                    };
                    column
                        .typed::<Int64Type>()
                        .write_batch(&[value as i64], None, None)
                }
                _ => {
                    let source = match column_index {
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
                                hash_list.as_slice()
                            } else {
                                &[]
                            }
                        }
                        15 => payload,
                        16 => {
                            if group_index == 0 {
                                EMPTY_HASH
                            } else {
                                manifest.ordered_chunk_hashes[group_index - 1].as_bytes()
                            }
                        }
                        _ => return Err(execution_profile_error()),
                    };
                    let value = ByteArray::from(bytes::Bytes::copy_from_slice(source));
                    column
                        .typed::<ByteArrayType>()
                        .write_batch(&[value], None, None)
                }
            }
            .map_err(|_| integrity("execution artifact typed-column write failed"))?;
            if written != 1 {
                return Err(execution_profile_error());
            }
            column
                .close()
                .map_err(|_| integrity("execution artifact column close failed"))?;
        }
        // Do not retain the Arc returned by close beside the next group.
        drop(
            group
                .close()
                .map_err(|_| integrity("execution artifact row-group close failed"))?,
        );
    }
    writer
        .into_inner()
        .map_err(|_| integrity("execution artifact footer write failed"))
}

// Each callback finishes before its one column reader and page slice drop.

fn execution_hex_string(digest: [u8; 32]) -> Result<String, PersistenceError> {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut output = [0_u8; 64];
    for (index, byte) in digest.iter().enumerate() {
        output[2 * index] = HEX[usize::from(byte >> 4)];
        output[2 * index + 1] = HEX[usize::from(byte & 15)];
    }
    std::str::from_utf8(&output)
        .map(str::to_owned)
        .map_err(|_| execution_profile_error())
}

struct ExecutionEncoderEquality<'a> {
    bytes: &'a [u8],
    offset: usize,
    digest: Sha256Sink,
}

impl Write for ExecutionEncoderEquality<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let end = self
            .offset
            .checked_add(bytes.len())
            .ok_or_else(|| io::Error::other("execution encoder length overflow"))?;
        if self.bytes.get(self.offset..end) != Some(bytes) {
            return Err(io::Error::other(
                "execution encoder differs from held bytes",
            ));
        }
        self.digest.write_all(bytes)?;
        self.offset = end;
        Ok(bytes.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn execution_plan_manifest(
    encoder: &dyn CanonicalArtifactEncoder,
    encoded: &[u8],
) -> Result<WarehouseArtifactManifest, PersistenceError> {
    if encoder.artifact_kind() != EXECUTION_ARTIFACT_KIND
        || encoder.semantic_version() != EXECUTION_ARTIFACT_VERSION
    {
        return Err(execution_profile_error());
    }
    validate_sha256_hex(encoder.source_fingerprint(), "execution artifact source")?;
    let groups = execution_groups(encoded.len())?;
    let mut equality = ExecutionEncoderEquality {
        bytes: encoded,
        offset: 0,
        digest: Sha256Sink::new(),
    };
    encoder.encode_canonical(&mut equality)?;
    if equality.offset != encoded.len() {
        return Err(PersistenceError::FingerprintMismatch);
    }
    let complete = equality.digest.finish().1;
    if complete != sha256_digest(encoded) {
        return Err(PersistenceError::FingerprintMismatch);
    }
    let complete_payload_sha256 = execution_hex_string(complete)?;
    let mut canonical = Canonical::domain(b"alfars.warehouse-artifact\0");
    canonical.string(EXECUTION_ARTIFACT_KIND)?;
    canonical.string(EXECUTION_ARTIFACT_VERSION)?;
    canonical.string(encoder.source_fingerprint())?;
    canonical.u64(u64::try_from(encoded.len()).map_err(|_| execution_limit())?);
    canonical.string(&complete_payload_sha256)?;
    let id = WarehouseArtifactId::parse(execution_hex_string(canonical.finish())?)
        .map_err(warehouse_id_error)?;
    let mut ordered_chunk_hashes = Vec::new();
    ordered_chunk_hashes
        .try_reserve_exact(groups - 1)
        .map_err(|_| execution_limit())?;
    for index in 0..groups - 1 {
        let start = execution_mul(index, ARTIFACT_CHUNK_BYTES)?;
        let end = execution_add(start, ARTIFACT_CHUNK_BYTES)?.min(encoded.len());
        let chunk = encoded.get(start..end).ok_or_else(execution_limit)?;
        ordered_chunk_hashes.push(execution_hex_string(sha256_digest(chunk))?);
    }
    Ok(WarehouseArtifactManifest {
        format_version: WAREHOUSE_FORMAT_VERSION,
        id,
        artifact_kind: EXECUTION_ARTIFACT_KIND.to_owned(),
        semantic_version: EXECUTION_ARTIFACT_VERSION.to_owned(),
        storage_format: ARTIFACT_STORAGE_FORMAT.to_owned(),
        ordered_chunk_hashes,
        total_uncompressed_bytes: encoded.len() as u64,
        complete_payload_sha256,
        source_fingerprint: encoder.source_fingerprint().to_owned(),
    })
}

// The sealed token borrows its exact caller and carries no allocated owner.
// Its publication amount includes E; encoder scratch is a separate subphase.
pub struct WarehouseExecutionArtifactPlan<'a> {
    store: &'a FactorWarehouseStore,
    context: &'a ArtifactWriteContext,
    source_fingerprint: &'a str,
    storage_limit: u64,
    encoded_capacity: usize,
    operation_grant: usize,
    publication_metadata: usize,
    prepared_bound: usize,
}

impl WarehouseExecutionArtifactPlan<'_> {
    pub fn encoder_grant(&self) -> usize {
        // Construction checked this sum before the token was returned.
        self.encoded_capacity + 65_536
    }

    pub fn publication_grant(&self) -> usize {
        self.operation_grant
    }

    pub fn retained_allocation_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
    }
}

impl LegacyExecutionAllocationExt for WarehouseArtifactReader {
    fn retained_allocation_bytes(&self) -> Result<usize, PersistenceError> {
        let Some(retained_decoder_heap) = self.execution_retained_decoder_heap() else {
            return Err(PersistenceError::ResearchUnsupportedFormat(
                "retained allocation measurement requires admitted execution reader".into(),
            ));
        };
        execution_sum(&[
            std::mem::size_of::<Self>(),
            retained_decoder_heap,
            execution_manifest_heap(self.manifest())?,
            self.first_writer_context().code_git_hash.capacity(),
            self.current_capacity(),
        ])
    }
}

#[cfg(test)]
thread_local! {
    static EXECUTION_DECODER_ENTRIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(any(target_os = "linux", windows))]
fn open_execution_artifact_file(
    mut file: WarehouseFile,
    expected: &WarehouseArtifactManifest,
    additional_bytes: usize,
) -> Result<WarehouseArtifactReader, PersistenceError> {
    use parquet::file::metadata::ParquetMetaData;
    use parquet::file::properties::ReaderProperties;
    use parquet::file::reader::FileReader;
    use parquet::file::serialized_reader::SerializedFileReader;
    execution_validate_manifest(expected)?;
    if expected.artifact_kind != EXECUTION_ARTIFACT_KIND
        || expected.semantic_version != EXECUTION_ARTIFACT_VERSION
    {
        return Err(execution_profile_error());
    }
    let length =
        usize::try_from(expected.total_uncompressed_bytes).map_err(|_| execution_limit())?;
    let groups = execution_groups(length)?;
    let manifest = expected.clone();
    let physical_length = execution_native_file_length(&file)?;
    let phase = execution_sum(&[
        std::mem::size_of::<WarehouseArtifactReader>(),
        execution_manifest_heap(&manifest)?,
        4096,
        ARTIFACT_CHUNK_BYTES,
        execution_reader_bound(groups, execution_footer_bound(groups)?)?,
    ])?;
    if phase > additional_bytes {
        return Err(execution_limit());
    }
    let (footer, _) = preflight_execution_file(&mut file, length, physical_length)?;
    #[cfg(windows)]
    let parent_heap = file.retained_heap_bytes()?;
    #[cfg(not(windows))]
    let parent_heap = 0;
    let source = BoundedChunkFile {
        file,
        maximum_span: footer.max(execution_add(ARTIFACT_CHUNK_BYTES, 4)?),
        physical_length,
    };
    #[cfg(test)]
    EXECUTION_DECODER_ENTRIES.with(|count| count.set(count.get().saturating_add(1)));
    let reader = SerializedFileReader::new(source).map_err(|_| execution_profile_error())?;
    if reader.num_row_groups() != groups {
        return Err(execution_profile_error());
    }
    // memory_size counts this closed metadata graph once: row-group schema
    // and column descriptor shared edges are excluded by its HeapSize impls.
    // Type/descriptor/schema Arc targets have at most pointer alignment, so
    // their counted two-usize prefixes need no extra padding on this target.
    if std::mem::align_of::<parquet::schema::types::Type>() > std::mem::align_of::<usize>()
        || std::mem::align_of::<parquet::schema::types::ColumnDescriptor>()
            > std::mem::align_of::<usize>()
        || std::mem::align_of::<parquet::schema::types::SchemaDescriptor>()
            > std::mem::align_of::<usize>()
    {
        return Err(execution_profile_error());
    }
    let retained_decoder_heap = execution_sum(&[
        reader.metadata().memory_size(),
        execution_arc_overhead::<ParquetMetaData>()?,
        execution_arc::<BoundedChunkFile>()?,
        execution_arc::<ReaderProperties>()?,
        parent_heap,
    ])?;
    let first_writer = read_bounded_first_writer(&reader)?;
    drop(read_bounded_artifact_group(
        &reader,
        0,
        &manifest,
        &first_writer,
    )?);
    let output = WarehouseArtifactReader::from_bounded_serialized(
        reader,
        retained_decoder_heap,
        manifest,
        first_writer,
    );
    // The source parent was admitted by the caller before this helper. Only
    // the reader's new targets need to fit its additional subgrant here.
    if output
        .retained_allocation_bytes()?
        .checked_sub(parent_heap)
        .ok_or_else(execution_limit)?
        > additional_bytes
    {
        return Err(execution_limit());
    }
    Ok(output)
}

fn execution_validate_reader(
    mut reader: WarehouseArtifactReader,
    expected_context: Option<&ArtifactWriteContext>,
) -> Result<ArtifactWriteContext, PersistenceError> {
    if expected_context.is_some_and(|expected| expected != reader.first_writer_context()) {
        return Err(PersistenceError::FingerprintMismatch);
    }
    let mut scratch = [0_u8; 4096];
    while reader
        .read(&mut scratch)
        .map_err(|_| PersistenceError::FingerprintMismatch)?
        != 0
    {}
    // Move the context after the decoder, current payload and cloned manifest
    // have actually dropped. No transient context clone is created.
    Ok(reader.into_first_writer_context())
}

fn execution_validate_manifest(
    manifest: &WarehouseArtifactManifest,
) -> Result<(), PersistenceError> {
    if manifest.format_version != WAREHOUSE_FORMAT_VERSION
        || manifest.storage_format != ARTIFACT_STORAGE_FORMAT
    {
        return Err(integrity("unsupported checkpoint artifact manifest format"));
    }
    if manifest.ordered_chunk_hashes.is_empty() {
        return Err(integrity("invalid ordered artifact chunk hashes"));
    }
    for hash in &manifest.ordered_chunk_hashes {
        validate_sha256_hex(hash, "chunk hash")?;
    }
    validate_sha256_hex(&manifest.complete_payload_sha256, "complete payload hash")?;
    let chunks = manifest
        .total_uncompressed_bytes
        .div_ceil(ARTIFACT_CHUNK_BYTES as u64)
        .max(1);
    if u64::try_from(manifest.ordered_chunk_hashes.len()).ok() != Some(chunks) {
        return Err(integrity("artifact chunk count does not match byte length"));
    }
    let mut canonical = Canonical::domain(b"alfars.warehouse-artifact\0");
    canonical.string(&manifest.artifact_kind)?;
    canonical.string(&manifest.semantic_version)?;
    canonical.string(&manifest.source_fingerprint)?;
    canonical.u64(manifest.total_uncompressed_bytes);
    canonical.string(&manifest.complete_payload_sha256)?;
    if !execution_digest_matches(canonical.finish(), manifest.id.as_str()) {
        return Err(PersistenceError::FingerprintMismatch);
    }
    Ok(())
}

fn execution_checkpoint_digest(
    checkpoint: &WarehouseCheckpoint,
) -> Result<[u8; 32], PersistenceError> {
    let mut sink = alfars_core::codec::canonical_json::Sha256Sink::new();
    serde_json::to_writer(
        &mut sink,
        &(
            "alfars.warehouse-checkpoint.v1",
            checkpoint.format_version,
            &checkpoint.namespace,
            &checkpoint.key,
            checkpoint.revision,
            &checkpoint.previous_fingerprint,
            &checkpoint.state,
            &checkpoint.artifacts,
        ),
    )
    .map_err(|_| integrity("checkpoint fingerprint serialization failed"))?;
    Ok(sink.finish().1)
}

fn execution_validate_checkpoint(checkpoint: &WarehouseCheckpoint) -> Result<(), PersistenceError> {
    if checkpoint.format_version != 1
        || checkpoint.revision == 0
        || checkpoint.namespace.is_empty()
        || (checkpoint.revision == 1) != checkpoint.previous_fingerprint.is_none()
        || !execution_digest_matches(
            execution_checkpoint_digest(checkpoint)?,
            &checkpoint.deterministic_fingerprint,
        )
    {
        return Err(integrity(
            "invalid checkpoint version, revision or fingerprint",
        ));
    }
    if let Some(previous) = &checkpoint.previous_fingerprint {
        validate_sha256_hex(previous, "checkpoint predecessor")?;
    }
    execution_validate_manifest(&checkpoint.state)?;
    if is_query_index_artifact(&checkpoint.state.artifact_kind) {
        return Err(integrity("checkpoint state cannot be a query index"));
    }
    if checkpoint
        .artifacts
        .windows(2)
        .any(|pair| pair[0].id >= pair[1].id)
    {
        return Err(integrity("checkpoint artifact roster is not canonical"));
    }
    for manifest in &checkpoint.artifacts {
        execution_validate_manifest(manifest)?;
        if is_query_index_artifact(&manifest.artifact_kind) || manifest.id == checkpoint.state.id {
            return Err(integrity(
                "checkpoint has duplicate or query-index artifacts",
            ));
        }
    }
    Ok(())
}

struct ExecutionJsonEquality<'a> {
    expected: &'a [u8],
    offset: usize,
}

impl Write for ExecutionJsonEquality<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let end = self
            .offset
            .checked_add(bytes.len())
            .ok_or(io::ErrorKind::InvalidData)?;
        if self.expected.get(self.offset..end) != Some(bytes) {
            return Err(io::ErrorKind::InvalidData.into());
        }
        self.offset = end;
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn execution_decode_checkpoint(
    input: &[u8],
    max_bytes: usize,
) -> Result<WarehouseCheckpoint, PersistenceError> {
    if input.len() > max_bytes {
        return Err(execution_limit());
    }
    let checkpoint: WarehouseCheckpoint = alfars_core::codec::json::deserialize_json_bounded(
        input,
        alfars_core::codec::json::JsonLimits::new(max_bytes, 16),
    )
    .map_err(|error| match error {
        alfars_core::codec::json::JsonError::InputTooLarge { .. } => execution_limit(),
        _ => integrity("invalid bounded checkpoint JSON"),
    })?;
    execution_validate_checkpoint(&checkpoint)?;
    let mut equality = ExecutionJsonEquality {
        expected: input,
        offset: 0,
    };
    serde_json::to_writer(&mut equality, &checkpoint)
        .map_err(|_| PersistenceError::FingerprintMismatch)?;
    if equality.offset != input.len() {
        return Err(PersistenceError::FingerprintMismatch);
    }
    Ok(checkpoint)
}

impl LegacyExecutionAllocationExt for WarehouseCheckpointLease {
    fn retained_allocation_bytes(&self) -> Result<usize, PersistenceError> {
        let bytes = std::mem::size_of::<Self>();
        #[cfg(windows)]
        let bytes = match &self.file {
            Some(file) => execution_add(bytes, file.retained_heap_bytes()?)?,
            None => bytes,
        };
        Ok(bytes)
    }
}

impl LegacyExecutionAllocationExt for WarehouseCheckpoint {
    fn retained_allocation_bytes(&self) -> Result<usize, PersistenceError> {
        let mut bytes = execution_sum(&[
            std::mem::size_of::<Self>(),
            self.namespace.capacity(),
            self.key.heap_capacity(),
            self.previous_fingerprint
                .as_ref()
                .map_or(0, String::capacity),
            self.deterministic_fingerprint.capacity(),
            execution_manifest_heap(&self.state)?,
            execution_mul(
                self.artifacts.capacity(),
                std::mem::size_of::<WarehouseArtifactManifest>(),
            )?,
        ])?;
        for manifest in &self.artifacts {
            bytes = execution_add(bytes, execution_manifest_heap(manifest)?)?;
        }
        Ok(bytes)
    }
}

fn execution_checkpoint_successor(
    namespace: &str,
    key: &WarehouseForeignId,
    revision: u64,
    previous: Option<&str>,
    state: &PreparedArtifact,
    artifacts: &[PreparedArtifact],
) -> Result<WarehouseCheckpoint, PersistenceError> {
    let mut roster = Vec::new();
    roster
        .try_reserve_exact(artifacts.len())
        .map_err(|_| execution_limit())?;
    for artifact in artifacts {
        roster.push(artifact.manifest.clone());
    }
    roster.sort_unstable_by(|left, right| left.id.cmp(&right.id));
    let mut checkpoint = WarehouseCheckpoint {
        format_version: 1,
        namespace: namespace.to_owned(),
        key: key.clone(),
        revision,
        previous_fingerprint: previous.map(str::to_owned),
        state: state.manifest.clone(),
        artifacts: roster,
        deterministic_fingerprint: String::new(),
    };
    checkpoint.deterministic_fingerprint =
        execution_hex_string(execution_checkpoint_digest(&checkpoint)?)?;
    execution_validate_checkpoint(&checkpoint)?;
    Ok(checkpoint)
}

fn execution_checkpoint_output(
    checkpoint: &WarehouseCheckpoint,
    metadata_limit: usize,
) -> Result<Vec<u8>, PersistenceError> {
    alfars_core::codec::canonical_json::canonical_json_to_vec_bounded(checkpoint, metadata_limit)
        .map_err(|error| match error {
            alfars_core::codec::canonical_json::CanonicalJsonError::SizeLimit { .. }
            | alfars_core::codec::canonical_json::CanonicalJsonError::LengthOverflow => {
                execution_limit()
            }
            _ => integrity("checkpoint canonical write failed"),
        })
}

#[cfg(windows)]
impl ExecutionCheckpointDirectory {
    fn open_execution(
        store: &FactorWarehouseStore,
        namespace: &str,
        key: &WarehouseForeignId,
        create: bool,
    ) -> Result<Option<Self>, PersistenceError> {
        use alfars_persistence::fs::windows::WindowsStableDirectory;
        let namespace_name = {
            let mut canonical = Canonical::domain(b"alfars.namespace-head-key\0");
            canonical.string(namespace)?;
            execution_hex_string(canonical.finish())?
        };
        let path = execution_native_path(
            &store.inner.canonical_root,
            &["checkpoints", &namespace_name, key.as_str()],
        )?;
        let opened = if create {
            WindowsStableDirectory::create_all_execution(&path)
        } else {
            WindowsStableDirectory::open_execution(&path)
        }
        .map_err(windows::execution_directory_error);
        let guard = match opened {
            Ok(guard) => guard,
            Err(PersistenceError::NotFound) if !create => return Ok(None),
            Err(error) => return Err(error),
        };
        Ok(Some(Self { path, guard }))
    }

    fn read_head_execution(&self, limit: usize) -> Result<Option<Vec<u8>>, PersistenceError> {
        let path = execution_native_path(&self.path, &["head"])?;
        let Some(mut file) = execution_native_open_head_optional(&path)? else {
            return Ok(None);
        };
        let length =
            usize::try_from(execution_native_file_length(&file)?).map_err(|_| execution_limit())?;
        if length > limit {
            return Err(execution_limit());
        }
        let mut input = Vec::new();
        input
            .try_reserve_exact(length)
            .map_err(|_| execution_limit())?;
        input.resize(length, 0);
        file.read_exact(&mut input).map_err(fs_error)?;
        let mut trailing = [0_u8; 1];
        if file.read(&mut trailing).map_err(fs_error)? != 0 {
            return Err(PersistenceError::FingerprintMismatch);
        }
        self.guard
            .revalidate_execution()
            .map_err(windows::execution_directory_error)?;
        Ok(Some(input))
    }

    fn sync_execution(&self) -> Result<(), PersistenceError> {
        #[cfg(test)]
        if crate::fs_adapter::take_fail_next_checkpoint_directory_flush() {
            return Err(fs_error(io::Error::other(
                "injected checkpoint directory flush failure",
            )));
        }
        self.guard
            .sync_all_execution()
            .map_err(windows::execution_directory_error)?;
        for ancestor in self.path.ancestors().skip(1).take(3) {
            execution_native_sync_dir(ancestor)?;
        }
        Ok(())
    }
}

#[cfg(target_os = "linux")]
impl ExecutionCheckpointDirectory {
    fn open_execution(
        store: &FactorWarehouseStore,
        namespace: &str,
        key: &WarehouseForeignId,
        create: bool,
    ) -> Result<Option<Self>, PersistenceError> {
        let namespace_name = {
            let mut canonical = Canonical::domain(b"alfars.namespace-head-key\0");
            canonical.string(namespace)?;
            execution_hex_string(canonical.finish())?
        };
        let path = execution_native_path(
            &store.inner.canonical_root,
            &["checkpoints", &namespace_name, key.as_str()],
        )?;
        let Some(guards) = execution_linux_directory(&path, create)? else {
            return Ok(None);
        };
        Ok(Some(Self { path, guards }))
    }

    fn read_head_execution(&self, limit: usize) -> Result<Option<Vec<u8>>, PersistenceError> {
        let fd = match openat_cstr(
            self.guards.last().ok_or_else(execution_limit)?,
            c"head",
            UnixOpenFlags::RDONLY | UnixOpenFlags::NOFOLLOW | UnixOpenFlags::CLOEXEC,
            0,
        ) {
            Ok(fd) => fd,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(fs_error(error)),
        };
        let length =
            usize::try_from(execution_linux_regular_length(&fd)?).map_err(|_| execution_limit())?;
        if length > limit {
            return Err(execution_limit());
        }
        let mut file = File::from(fd);
        let mut input = Vec::new();
        input
            .try_reserve_exact(length)
            .map_err(|_| execution_limit())?;
        input.resize(length, 0);
        file.read_exact(&mut input).map_err(fs_error)?;
        let mut tail = [0_u8; 1];
        if file.read(&mut tail).map_err(fs_error)? != 0 {
            return Err(PersistenceError::FingerprintMismatch);
        }
        Ok(Some(input))
    }

    fn sync_execution(&self) -> Result<(), PersistenceError> {
        #[cfg(test)]
        if crate::fs_adapter::take_fail_next_checkpoint_directory_flush() {
            return Err(fs_error(io::Error::other(
                "injected checkpoint directory flush failure",
            )));
        }
        for guard in self.guards.iter().rev() {
            fsync_fd(guard).map_err(fs_error)?;
        }
        Ok(())
    }
}

fn execution_physical_digest(
    file: &mut WarehouseFile,
    length: u64,
) -> Result<(u64, [u8; 32]), PersistenceError> {
    use std::io::{Seek, SeekFrom};
    file.seek(SeekFrom::Start(0)).map_err(fs_error)?;
    let mut digest = Sha256Sink::new();
    let mut scratch = [0_u8; 4096];
    let mut read_length = 0_u64;
    loop {
        let count = file.read(&mut scratch).map_err(fs_error)?;
        if count == 0 {
            break;
        }
        read_length = read_length
            .checked_add(count as u64)
            .ok_or_else(execution_limit)?;
        if read_length > length {
            return Err(PersistenceError::FingerprintMismatch);
        }
        digest.write_all(&scratch[..count]).map_err(fs_error)?;
    }
    if read_length != length {
        return Err(PersistenceError::FingerprintMismatch);
    }
    Ok((length, digest.finish().1))
}

fn execution_attempt(
    id: &WarehouseArtifactId,
    context: &ArtifactWriteContext,
) -> Result<String, PersistenceError> {
    let mut canonical = Canonical::domain(b"alfars.warehouse-operational-attempt\0");
    canonical.string("artifact")?;
    canonical.string(id.as_str())?;
    canonical.u64(context.attempted_at_micros);
    canonical.string(&context.code_git_hash)?;
    let uuid = uuid::Uuid::new_v4();
    let mut text = [0_u8; 36];
    canonical.string(uuid.hyphenated().encode_lower(&mut text))?;
    execution_hex_string(canonical.finish())
}

fn execution_prepared_digest(
    root: &Path,
    namespace: &str,
    attempt: &str,
    manifest: &WarehouseArtifactManifest,
    first_writer: &ArtifactWriteContext,
    object: &PreparedObject,
) -> Result<[u8; 32], PersistenceError> {
    let mut canonical = Canonical::domain(b"alfars.prepared-artifact\0");
    canonical.string(path_text(root)?)?;
    canonical.string(namespace)?;
    canonical.string(attempt)?;
    canonical.string(manifest.id.as_str())?;
    canonical.string(&manifest.source_fingerprint)?;
    canonical.u64(first_writer.attempted_at_micros);
    canonical.string(&first_writer.code_git_hash)?;
    canonical.string(&object.file_sha256)?;
    canonical.u64(object.byte_len);
    canonical.string(path_text(&object.final_path)?)?;
    Ok(canonical.finish())
}

#[cfg(windows)]
use windows::{
    execution_create_dirs as execution_native_create_dirs,
    execution_create_file as execution_native_create_file,
    execution_file_length as execution_native_file_length,
    execution_file_owned as execution_native_file_owned,
    execution_open_checkpoint_head_optional as execution_native_open_head_optional,
    execution_open_file as execution_native_open_file,
    execution_open_file_optional as execution_native_open_file_optional,
    execution_open_lock as execution_native_open_lock, execution_path as execution_native_path,
    execution_promote_immutable as execution_native_promote_immutable,
    execution_sync_dir as execution_native_sync_dir,
    execution_write_checkpoint_head as execution_native_write_checkpoint_head,
};

#[cfg(target_os = "linux")]
use self::execution_linux_regular_length as execution_native_file_length;

#[cfg(windows)]
fn execution_native_path_bytes(root: &Path, suffix: &[&str]) -> Result<usize, PersistenceError> {
    Ok(windows::execution_path_shape(root, suffix)?.path_bytes)
}

#[cfg(windows)]
fn execution_native_sync_file(file: &WarehouseFile) -> Result<(), PersistenceError> {
    file.sync_all_execution()
}

#[cfg(target_os = "linux")]
fn execution_native_path_bytes(root: &Path, suffix: &[&str]) -> Result<usize, PersistenceError> {
    let text = path_text(root)?;
    if !root.is_absolute()
        || root
            .components()
            .any(|part| !matches!(part, Component::RootDir | Component::Normal(_)))
    {
        return Err(integrity(
            "execution root is not an absolute canonical path",
        ));
    }
    let mut bytes = text.len();
    for name in suffix {
        if name.is_empty() || name.contains(['/', '\0']) || matches!(*name, "." | "..") {
            return Err(integrity("invalid execution path component"));
        }
        bytes = execution_add(bytes, execution_add(usize::from(bytes > 1), name.len())?)?;
    }
    Ok(bytes)
}

#[cfg(target_os = "linux")]
fn execution_native_path(root: &Path, suffix: &[&str]) -> Result<PathBuf, PersistenceError> {
    let bytes = execution_native_path_bytes(root, suffix)?;
    let mut path = PathBuf::new();
    path.try_reserve_exact(bytes)
        .map_err(|_| execution_limit())?;
    path.push(root);
    for name in suffix {
        path.push(name);
    }
    Ok(path)
}

#[cfg(target_os = "linux")]
fn execution_linux_name(name: &std::ffi::OsStr) -> Result<Vec<u8>, PersistenceError> {
    use std::os::unix::ffi::OsStrExt;
    let bytes = name.as_bytes();
    if bytes.contains(&0) {
        return Err(integrity("NUL in execution path"));
    }
    let mut output = Vec::new();
    output
        .try_reserve_exact(execution_add(bytes.len(), 1)?)
        .map_err(|_| execution_limit())?;
    output.extend_from_slice(bytes);
    output.push(0);
    Ok(output)
}

#[cfg(target_os = "linux")]
fn execution_linux_directory(
    path: &Path,
    create: bool,
) -> Result<Option<Vec<std::os::fd::OwnedFd>>, PersistenceError> {
    execution_native_path_bytes(path, &[])?;
    let count = path.components().count();
    let mut guards = Vec::new();
    guards
        .try_reserve_exact(count)
        .map_err(|_| execution_limit())?;
    guards.push(open_dir_nofollow_cstr(c"/").map_err(fs_error)?);
    for component in path.components().skip(1) {
        let Component::Normal(name) = component else {
            return Err(integrity("noncanonical execution Linux ancestor"));
        };
        let native = execution_linux_name(name)?;
        let cname = std::ffi::CStr::from_bytes_with_nul(&native)
            .map_err(|_| integrity("invalid native execution name"))?;
        if create {
            match mkdirat_cstr(guards.last().ok_or_else(execution_limit)?, cname, 0o700) {
                Ok(()) => (),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => (),
                Err(error) => return Err(fs_error(error)),
            }
        }
        let next = openat_cstr(
            guards.last().ok_or_else(execution_limit)?,
            cname,
            UnixOpenFlags::DIR_NOFOLLOW,
            0,
        );
        match next {
            Ok(next) => guards.push(next),
            Err(error) if error.kind() == io::ErrorKind::NotFound && !create => return Ok(None),
            Err(error) => return Err(fs_error(error)),
        }
    }
    Ok(Some(guards))
}

#[cfg(target_os = "linux")]
fn execution_linux_open_file(
    path: &Path,
    flags: UnixOpenFlags,
) -> Result<Option<WarehouseFile>, PersistenceError> {
    let parent = path
        .parent()
        .ok_or_else(|| integrity("execution file has no parent"))?;
    let Some(guards) = execution_linux_directory(parent, false)? else {
        return Ok(None);
    };
    let native = execution_linux_name(
        path.file_name()
            .ok_or_else(|| integrity("execution file has no name"))?,
    )?;
    let name = std::ffi::CStr::from_bytes_with_nul(&native)
        .map_err(|_| integrity("invalid execution leaf"))?;
    let opened = openat_cstr(
        guards.last().ok_or_else(execution_limit)?,
        name,
        flags | UnixOpenFlags::NOFOLLOW | UnixOpenFlags::CLOEXEC,
        0o600,
    );
    let file = match opened {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(fs_error(error)),
    };
    execution_linux_regular_length(&file)?;
    Ok(Some(File::from(file)))
}

#[cfg(target_os = "linux")]
fn execution_native_open_file_optional(
    path: &Path,
) -> Result<Option<WarehouseFile>, PersistenceError> {
    execution_linux_open_file(path, UnixOpenFlags::RDONLY)
}
#[cfg(target_os = "linux")]
fn execution_native_open_file(path: &Path) -> Result<WarehouseFile, PersistenceError> {
    execution_native_open_file_optional(path)?.ok_or(PersistenceError::NotFound)
}
#[cfg(target_os = "linux")]
fn execution_native_create_file(path: &Path) -> Result<WarehouseFile, PersistenceError> {
    execution_linux_open_file(
        path,
        UnixOpenFlags::RDWR | UnixOpenFlags::CREATE | UnixOpenFlags::EXCL,
    )?
    .ok_or(PersistenceError::NotFound)
}
#[cfg(target_os = "linux")]
fn execution_native_open_lock(
    path: &Path,
    create: bool,
) -> Result<WarehouseFile, PersistenceError> {
    let flags = UnixOpenFlags::RDWR
        | if create {
            UnixOpenFlags::CREATE
        } else {
            UnixOpenFlags::EMPTY
        };
    execution_linux_open_file(path, flags)?.ok_or(PersistenceError::NotFound)
}
#[cfg(target_os = "linux")]
fn execution_native_sync_file(file: &WarehouseFile) -> Result<(), PersistenceError> {
    file.sync_all().map_err(fs_error)
}
#[cfg(target_os = "linux")]
fn execution_native_create_dirs(path: &Path) -> Result<(), PersistenceError> {
    let _guards = execution_linux_directory(path, true)?.ok_or(PersistenceError::NotFound)?;
    Ok(())
}
#[cfg(target_os = "linux")]
fn execution_native_sync_dir(path: &Path) -> Result<(), PersistenceError> {
    let guards = execution_linux_directory(path, false)?.ok_or(PersistenceError::NotFound)?;
    fsync_fd(guards.last().ok_or_else(execution_limit)?).map_err(fs_error)?;
    Ok(())
}

#[cfg(target_os = "linux")]
fn execution_linux_reconcile_temp(
    directory: &std::os::fd::OwnedFd,
    name: &std::ffi::CStr,
) -> Result<(), PersistenceError> {
    if !matches!(
        name.to_bytes(),
        b".publication-generation.tmp" | b".namespace-head.tmp" | b".head.tmp"
    ) {
        return Err(integrity("unknown reserved head temp name"));
    }
    let stat = match statat_nofollow_cstr(directory, name) {
        Ok(stat) => stat,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(fs_error(error)),
    };
    if (!stat.is_file && !stat.is_symlink) || (stat.is_file && stat.nlink != 1) {
        return Err(integrity("reserved head temp has a foreign shape"));
    }
    unlinkat_cstr(directory, name, false).map_err(fs_error)
}

#[cfg(target_os = "linux")]
fn execution_linux_write_head(
    directory: &Path,
    temporary: &str,
    target: &str,
    bytes: &[u8],
) -> Result<(), PersistenceError> {
    let guards = execution_linux_directory(directory, false)?.ok_or(PersistenceError::NotFound)?;
    let parent = guards.last().ok_or_else(execution_limit)?;
    write_atomic_head_at_fd(parent, temporary, target, bytes)
}

#[cfg(target_os = "linux")]
fn execution_native_write_checkpoint_head(
    directory: &Path,
    bytes: &[u8],
) -> Result<(), PersistenceError> {
    execution_linux_write_head(directory, ".head.tmp", "head", bytes)
}

#[cfg(target_os = "linux")]
fn execution_linux_matches_object(
    file: &mut File,
    object: &PreparedObject,
) -> Result<bool, PersistenceError> {
    let physical_length = execution_native_file_length(&*file)?;
    execution_physical_digest(file, physical_length).map(|(length, digest)| {
        length == object.byte_len && execution_digest_matches(digest, &object.file_sha256)
    })
}

#[cfg(target_os = "linux")]
fn execution_native_promote_immutable(object: &PreparedObject) -> Result<(), PersistenceError> {
    let final_parent = object
        .final_path
        .parent()
        .ok_or_else(|| integrity("final object has no parent"))?;
    let final_guards =
        execution_linux_directory(final_parent, true)?.ok_or(PersistenceError::NotFound)?;
    if let Some(mut file) = execution_native_open_file_optional(&object.final_path)? {
        if !execution_linux_matches_object(&mut file, object)? {
            return Err(PersistenceError::Collision(
                "content-addressed path contains different bytes".into(),
            ));
        }
        if object.staged_path != object.final_path {
            let _ = remove_file(&object.staged_path);
            cleanup_empty_staging_attempt(&object.staged_path);
        }
        return Ok(());
    }
    {
        let mut source = execution_native_open_file(&object.staged_path)?;
        if !execution_linux_matches_object(&mut source, object)? {
            return Err(PersistenceError::FingerprintMismatch);
        }
    }
    let source_parent = object
        .staged_path
        .parent()
        .ok_or_else(|| integrity("staged object has no parent"))?;
    let source_guards =
        execution_linux_directory(source_parent, false)?.ok_or(PersistenceError::NotFound)?;
    let source_os = object
        .staged_path
        .file_name()
        .ok_or_else(|| integrity("staged object has no name"))?;
    let target_os = object
        .final_path
        .file_name()
        .ok_or_else(|| integrity("final object has no name"))?;
    let source_name = execution_linux_name(source_os)?;
    let source_cstr = std::ffi::CStr::from_bytes_with_nul(&source_name)
        .map_err(|_| integrity("invalid staged object name"))?;
    let source_dir = source_guards.last().ok_or_else(execution_limit)?;
    let final_dir = final_guards.last().ok_or_else(execution_limit)?;
    match renameat_noreplace_fd(source_dir, source_os, final_dir, target_os) {
        Ok(()) => {
            let mut published = execution_native_open_file(&object.final_path)?;
            if !execution_linux_matches_object(&mut published, object)? {
                return Err(PersistenceError::FingerprintMismatch);
            }
            cleanup_empty_staging_attempt(&object.staged_path);
            Ok(())
        }
        Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
            let mut existing = execution_native_open_file(&object.final_path)?;
            if !execution_linux_matches_object(&mut existing, object)? {
                return Err(PersistenceError::Collision(
                    "content-addressed path contains different bytes".into(),
                ));
            }
            let _ = unlinkat_cstr(source_dir, source_cstr, false);
            cleanup_empty_staging_attempt(&object.staged_path);
            Ok(())
        }
        Err(error) => Err(fs_error(error)),
    }
}

#[cfg(target_os = "linux")]
const EXECUTION_LINUX_GENERATION_PREFIX: &[u8] = b"{\"format_version\":1,\"generation\":";
#[cfg(target_os = "linux")]
const EXECUTION_LINUX_GENERATION_HASH: &[u8] = b",\"deterministic_fingerprint\":\"";
#[cfg(target_os = "linux")]
const EXECUTION_LINUX_GENERATION_MAX: usize =
    EXECUTION_LINUX_GENERATION_PREFIX.len() + 20 + EXECUTION_LINUX_GENERATION_HASH.len() + 66;

#[cfg(target_os = "linux")]
fn execution_linux_generation_digest(generation: u64) -> [u8; 32] {
    let mut canonical = Canonical::domain(b"alfars.warehouse-publication-generation\0");
    canonical.u16(WAREHOUSE_FORMAT_VERSION);
    canonical.u64(generation);
    canonical.finish()
}

#[cfg(target_os = "linux")]
fn execution_linux_query_bound() -> Result<usize, PersistenceError> {
    execution_sum(&[
        execution_mul(2, unix_stat_size_bytes())?,
        execution_mul(2, unix_statfs_size_bytes())?,
        std::mem::size_of::<File>(),
        128,
    ])
}

#[cfg(target_os = "linux")]
fn execution_linux_regular_length(file: impl std::os::fd::AsFd) -> Result<u64, PersistenceError> {
    fstat_fd(file).map_err(fs_error).and_then(|stat| {
        if stat.nlink != 1 || !stat.is_file {
            return Err(integrity("execution object is not a unique regular file"));
        }
        u64::try_from(stat.size).map_err(|_| execution_limit())
    })
}

#[cfg(target_os = "linux")]
fn execution_linux_validate_heads(
    directory: &std::os::fd::OwnedFd,
) -> Result<(), PersistenceError> {
    scan_dir_raw_cstr(directory, fs_error, |native| {
        let name = native
            .to_str()
            .map_err(|_| integrity("heads entry name is not UTF-8"))?;
        let stat = statat_nofollow_cstr(directory, native).map_err(fs_error)?;
        if matches!(name, ".publication-generation.tmp" | ".namespace-head.tmp") {
            if stat.is_symlink {
                return Ok(());
            }
            if !stat.is_file || stat.nlink != 1 {
                return Err(integrity("reserved head temp has a foreign shape"));
            }
            return Ok(());
        }
        let official = name == "publication-generation.meta"
            || name
                .strip_suffix(".head")
                .is_some_and(|key| validate_sha256_hex(key, "namespace head key").is_ok());
        if !official || !stat.is_file || stat.nlink != 1 {
            return Err(integrity("heads directory contains a foreign entry"));
        }
        Ok(())
    })
}

#[cfg(any(target_os = "linux", windows))]
trait ExecutionStorePrivate {
    fn execution_artifact_path(
        &self,
        id: &WarehouseArtifactId,
        kind: &str,
    ) -> Result<PathBuf, PersistenceError>;
    fn execution_publication_metadata_bound(
        &self,
        capacity: usize,
    ) -> Result<(usize, usize), PersistenceError>;
    fn execution_publication_peak(
        &self,
        capacity: usize,
    ) -> Result<(usize, usize, usize), PersistenceError>;
    fn validate_execution_prepared(
        &self,
        artifact: &PreparedArtifact,
        additional_bytes: usize,
    ) -> Result<(), PersistenceError>;
    fn execution_read_publication_generation(&self) -> Result<u64, PersistenceError>;
    fn advance_execution_publication_generation(&self) -> Result<(), PersistenceError>;
    fn execution_verify_initialized(&self) -> Result<(), PersistenceError>;
    fn with_execution_writer_lock<T>(
        &self,
        operation: impl FnOnce() -> Result<T, PersistenceError>,
    ) -> Result<T, PersistenceError>;
    fn read_execution_checkpoint_at(
        &self,
        key: &WarehouseForeignId,
        max_bytes: usize,
    ) -> Result<Option<WarehouseCheckpoint>, PersistenceError>;
    fn sync_execution_checkpoint_ancestors(&self, path: &Path) -> Result<(), PersistenceError>;
    fn finish_execution_checkpoint_recovery(
        &self,
        checkpoint: &WarehouseCheckpoint,
        directory: &ExecutionCheckpointDirectory,
    ) -> Result<(), PersistenceError>;
}

#[cfg(windows)]
fn win_execution_reject_authority_marker(
    store: &FactorWarehouseStore,
) -> Result<(), PersistenceError> {
    let path = windows::execution_path(
        &store.inner.canonical_root,
        &["distributed-authority-binding-v1"],
    )?;
    if execution_path_exists_nofollow(&path).map_err(fs_error)? {
        return Err(PersistenceError::UnsupportedFilesystem(
            "Windows local warehouse cannot open a distributed authority root".into(),
        ));
    }
    Ok(())
}

#[cfg(windows)]
fn win_execution_validate_heads_directory_shape(
    store: &FactorWarehouseStore,
) -> Result<(), PersistenceError> {
    let path = windows::execution_path(&store.inner.canonical_root, &["heads"])?;
    let parent = WindowsStableDirectory::open_execution(&path)
        .map_err(windows::execution_directory_error)?;
    for entry in fs::read_dir(&path).map_err(fs_error)? {
        let entry = entry.map_err(fs_error)?;
        let name = entry
            .file_name()
            .into_string()
            .map_err(|_| integrity("non-Unicode head name"))?;
        let namespace_head = name
            .strip_suffix(".head")
            .is_some_and(alfars_core::ids::is_valid_sha256_hex);
        if !matches!(
            name.as_str(),
            "publication-generation.meta" | ".publication-generation.tmp" | ".namespace-head.tmp"
        ) && !namespace_head
        {
            return Err(integrity("heads directory contains a foreign entry"));
        }
        let member = windows::execution_path(&path, &[&name])?;
        let _file = windows::execution_open_checkpoint_head(&member)?;
    }
    parent
        .revalidate_execution()
        .map_err(windows::execution_directory_error)
}

#[cfg(any(target_os = "linux", windows))]
impl ExecutionStorePrivate for FactorWarehouseStore {
    fn execution_artifact_path(
        &self,
        id: &WarehouseArtifactId,
        kind: &str,
    ) -> Result<PathBuf, PersistenceError> {
        validate_sha256_hex(id.as_str(), "execution artifact path id")?;
        let directory = if is_query_index_artifact(kind) {
            "index"
        } else {
            "artifacts"
        };
        let components = ["objects", directory, &id.as_str()[..2], id.as_str()];
        let path_bytes = execution_native_path_bytes(&self.inner.canonical_root, &components)?;
        let length = execution_add(path_bytes, ".parquet".len())?;
        let mut path = PathBuf::new();
        path.try_reserve_exact(length)
            .map_err(|_| execution_limit())?;
        path.push(&self.inner.canonical_root);
        for component in components {
            path.push(component);
        }
        path.set_extension("parquet");
        Ok(path)
    }

    #[cfg(windows)]
    fn execution_publication_metadata_bound(
        &self,
        capacity: usize,
    ) -> Result<(usize, usize), PersistenceError> {
        // These constants describe only generated name lengths; they are not
        // data fixtures and are never written to the warehouse.
        const ID_SLOT: &str = "0000000000000000000000000000000000000000000000000000000000000000";
        const FILE_SLOT: &str =
            "0000000000000000000000000000000000000000000000000000000000000000.parquet";
        let root = &self.inner.canonical_root;
        let staged_parent = windows::execution_path_shape(root, &["staging", ID_SLOT])?;
        let final_parent = windows::execution_path_shape(root, &["objects", "artifacts", "00"])?;
        let staged =
            windows::execution_path_shape(root, &["staging", ID_SLOT, "artifact.parquet"])?;
        let final_path =
            windows::execution_path_shape(root, &["objects", "artifacts", "00", FILE_SLOT])?;
        let groups = execution_groups(capacity)?;
        let hashes = execution_mul(
            groups - 1,
            execution_add(std::mem::size_of::<String>(), 64)?,
        )?;
        let manifest_heap = execution_add(283, hashes)?;
        let manifest_owner = execution_add(
            std::mem::size_of::<WarehouseArtifactManifest>(),
            manifest_heap,
        )?;
        let parent_directory = staged_parent
            .directory_owned_bytes()
            .map_err(windows::execution_directory_error)?
            .max(
                final_parent
                    .directory_owned_bytes()
                    .map_err(windows::execution_directory_error)?,
            );
        let file = windows::execution_file_owned_bound(staged_parent)?
            .max(windows::execution_file_owned_bound(final_parent)?);
        let source_binding = windows::execution_binding_owned_bound(staged_parent)?
            .max(windows::execution_binding_owned_bound(final_parent)?)
            .checked_sub(std::mem::size_of::<windows::PreparedBinding>())
            .ok_or_else(execution_limit)?;
        let collision = execution_add(execution_arc_overhead::<WarehouseFile>()?, file)?;
        let prepared = execution_sum(&[
            std::mem::size_of::<PreparedArtifact>(),
            path_text(root)?.len(),
            self.inner.config.research_namespace.len(),
            64,
            manifest_heap,
            ARTIFACT_CHUNK_BYTES,
            staged.path_bytes,
            final_path.path_bytes,
            64,
            64,
            source_binding,
            collision,
        ])?;
        let path_header = std::mem::size_of::<PathBuf>();
        let current_path = staged_parent.path_bytes.max(final_parent.path_bytes);
        let paths = execution_sum(&[
            execution_mul(6, path_header)?,
            staged.path_bytes,
            final_path.path_bytes,
            staged_parent.path_bytes,
            current_path,
            staged.path_bytes,
            final_path.path_bytes,
        ])?;
        let rebound = staged_parent
            .rebound_bytes()
            .map_err(windows::execution_directory_error)?
            .max(
                final_parent
                    .rebound_bytes()
                    .map_err(windows::execution_directory_error)?,
            );
        let rename_prefix = execution_layout(&[
            execution_layout_field::<u32>(),
            execution_layout_field::<*mut core::ffi::c_void>(),
            execution_layout_field::<u32>(),
            execution_layout_field::<[u16; 1]>(),
        ])?;
        let native = execution_sum(&[
            staged
                .native_bytes()
                .map_err(windows::execution_directory_error)?,
            final_path
                .native_bytes()
                .map_err(windows::execution_directory_error)?,
            rename_prefix,
            execution_mul(2, execution_add(final_path.path_bytes, 1)?)?,
            execution_mul(
                2,
                alfars_persistence::fs::windows::windows_wide_string_size_bytes(),
            )?,
            execution_mul(2, execution_add(staged.path_bytes, 1)?)?,
            execution_mul(2, execution_add(final_path.path_bytes, 1)?)?,
        ])?;
        let metadata = execution_sum(&[
            std::mem::size_of::<WarehouseExecutionArtifactPlan<'_>>(),
            manifest_owner,
            prepared,
            execution_mul(65, groups - 1)?
                .checked_sub(1)
                .ok_or_else(execution_limit)?,
            paths,
            execution_mul(4, file)?,
            execution_mul(4, parent_directory)?,
            rebound,
            native,
            windows::execution_identity_scratch_bytes()?,
            execution_mul(6, std::mem::size_of::<Sha256Sink>())?,
            6 * 64,
            36,
        ])?;
        Ok((metadata, prepared))
    }

    #[cfg(target_os = "linux")]
    fn execution_publication_metadata_bound(
        &self,
        capacity: usize,
    ) -> Result<(usize, usize), PersistenceError> {
        use std::os::fd::OwnedFd;
        const ID_SLOT: &str = "0000000000000000000000000000000000000000000000000000000000000000";
        const FILE_SLOT: &str =
            "0000000000000000000000000000000000000000000000000000000000000000.parquet";
        let root = &self.inner.canonical_root;
        let staged_parent = execution_native_path_bytes(root, &["staging", ID_SLOT])?;
        let final_parent = execution_native_path_bytes(root, &["objects", "artifacts", "00"])?;
        let staged = execution_native_path_bytes(root, &["staging", ID_SLOT, "artifact.parquet"])?;
        let final_path =
            execution_native_path_bytes(root, &["objects", "artifacts", "00", FILE_SLOT])?;
        let depth = execution_add(root.components().count(), 3)?;
        let guards = execution_add(
            std::mem::size_of::<Vec<OwnedFd>>(),
            execution_mul(depth, std::mem::size_of::<OwnedFd>())?,
        )?;
        let largest_name = root
            .components()
            .map(|component| component.as_os_str().len())
            .max()
            .unwrap_or(1)
            .max(FILE_SLOT.len());
        let native_name = execution_add(
            std::mem::size_of::<Vec<u8>>(),
            execution_add(largest_name, 1)?,
        )?;
        let groups = execution_groups(capacity)?;
        let manifest_heap = execution_add(
            283,
            execution_mul(
                groups - 1,
                execution_add(std::mem::size_of::<String>(), 64)?,
            )?,
        )?;
        let prepared = execution_sum(&[
            std::mem::size_of::<PreparedArtifact>(),
            path_text(root)?.len(),
            self.inner.config.research_namespace.len(),
            64,
            manifest_heap,
            ARTIFACT_CHUNK_BYTES,
            staged,
            final_path,
            64,
            64,
        ])?;
        let paths = execution_sum(&[
            execution_mul(6, std::mem::size_of::<PathBuf>())?,
            staged,
            final_path,
            staged_parent,
            staged_parent.max(final_parent),
            staged,
            final_path,
        ])?;
        let metadata = execution_sum(&[
            std::mem::size_of::<WarehouseExecutionArtifactPlan<'_>>(),
            std::mem::size_of::<WarehouseArtifactManifest>(),
            manifest_heap,
            prepared,
            execution_mul(65, groups - 1)?
                .checked_sub(1)
                .ok_or_else(execution_limit)?,
            paths,
            execution_mul(4, std::mem::size_of::<File>())?,
            execution_mul(4, guards)?,
            guards,
            execution_mul(2, native_name)?,
            execution_mul(6, std::mem::size_of::<Sha256Sink>())?,
            6 * 64,
            36,
            execution_linux_query_bound()?,
        ])?;
        Ok((metadata, prepared))
    }

    fn execution_publication_peak(
        &self,
        capacity: usize,
    ) -> Result<(usize, usize, usize), PersistenceError> {
        let groups = execution_groups(capacity)?;
        let (metadata, prepared) = self.execution_publication_metadata_bound(capacity)?;
        let encode = execution_add(
            65_536,
            std::mem::size_of::<WarehouseExecutionArtifactPlan<'_>>(),
        )?;
        let writer = execution_add(metadata, execution_writer_bound(groups)?)?;
        let reader = execution_sum(&[
            metadata,
            4096,
            execution_reader_bound(groups, execution_footer_bound(groups)?)?,
        ])?;
        let phases = execution_add(capacity, encode.max(writer).max(reader).max(metadata))?;
        let lower = execution_sum(&[execution_mul(4, capacity)?, 65_536, prepared])?;
        Ok((phases.max(lower), metadata, prepared))
    }

    fn validate_execution_prepared(
        &self,
        artifact: &PreparedArtifact,
        additional_bytes: usize,
    ) -> Result<(), PersistenceError> {
        if artifact.canonical_root != self.inner.canonical_root
            || artifact.namespace != self.inner.config.research_namespace
            || !execution_digest_matches(
                execution_prepared_digest(
                    &artifact.canonical_root,
                    &artifact.namespace,
                    &artifact.attempt,
                    &artifact.manifest,
                    &artifact.first_writer,
                    &artifact.object,
                )?,
                &artifact.preparation_fingerprint,
            )
        {
            return Err(PersistenceError::FingerprintMismatch);
        }
        execution_validate_manifest(&artifact.manifest)?;
        artifact.first_writer.validate()?;
        let expected_path =
            self.execution_artifact_path(&artifact.manifest.id, &artifact.manifest.artifact_kind)?;
        if expected_path != artifact.object.final_path {
            return Err(PersistenceError::FingerprintMismatch);
        }
        let (mut strong, path) =
            match execution_native_open_file_optional(&artifact.object.staged_path)? {
                Some(file) => (file, &artifact.object.staged_path),
                None => (
                    execution_native_open_file(&artifact.object.final_path)?,
                    &artifact.object.final_path,
                ),
            };
        #[cfg(windows)]
        windows::execution_validate_binding(&artifact.object, path)?;
        let physical_length = execution_native_file_length(&strong)?;
        if artifact.manifest.artifact_kind == EXECUTION_ARTIFACT_KIND {
            let length = usize::try_from(artifact.manifest.total_uncompressed_bytes)
                .map_err(|_| execution_limit())?;
            preflight_execution_file(&mut strong, length, physical_length)?;
        }
        let (length, digest) = execution_physical_digest(&mut strong, physical_length)?;
        if length != artifact.object.byte_len
            || !execution_digest_matches(digest, &artifact.object.file_sha256)
        {
            return Err(PersistenceError::FingerprintMismatch);
        }
        if artifact.manifest.artifact_kind == EXECUTION_ARTIFACT_KIND {
            let reader =
                open_execution_artifact_file(strong, &artifact.manifest, additional_bytes)?;
            drop(execution_validate_reader(
                reader,
                Some(&artifact.first_writer),
            )?);
        } else {
            drop(validate_artifact_storage(
                path,
                &artifact.manifest,
                Some(&artifact.first_writer),
            )?);
            drop(strong);
        }
        Ok(())
    }

    #[cfg(target_os = "linux")]
    fn execution_read_publication_generation(&self) -> Result<u64, PersistenceError> {
        let path = execution_native_path(
            &self.inner.canonical_root,
            &["heads", "publication-generation.meta"],
        )?;
        let mut file = execution_native_open_file(&path)?;
        let length =
            usize::try_from(execution_native_file_length(&file)?).map_err(|_| execution_limit())?;
        if length > EXECUTION_LINUX_GENERATION_MAX
            || length > self.inner.config.max_batch_metadata_bytes
        {
            return Err(integrity("publication generation exceeds canonical bound"));
        }
        let mut bytes = [0_u8; EXECUTION_LINUX_GENERATION_MAX];
        file.read_exact(&mut bytes[..length]).map_err(fs_error)?;
        let body = bytes[..length]
            .strip_prefix(EXECUTION_LINUX_GENERATION_PREFIX)
            .ok_or_else(|| integrity("noncanonical publication generation"))?;
        let count = body.iter().take_while(|byte| byte.is_ascii_digit()).count();
        if count == 0 || count > 20 || (count > 1 && body[0] == b'0') {
            return Err(integrity("invalid publication generation number"));
        }
        let generation = body[..count].iter().try_fold(0_u64, |value, digit| {
            value
                .checked_mul(10)
                .and_then(|value| value.checked_add(u64::from(*digit - b'0')))
                .ok_or_else(|| integrity("publication generation overflow"))
        })?;
        let digest = body[count..]
            .strip_prefix(EXECUTION_LINUX_GENERATION_HASH)
            .and_then(|value| value.strip_suffix(b"\"}"))
            .and_then(|value| std::str::from_utf8(value).ok())
            .ok_or_else(|| integrity("noncanonical publication generation fingerprint"))?;
        if !execution_digest_matches(execution_linux_generation_digest(generation), digest) {
            return Err(PersistenceError::FingerprintMismatch);
        }
        Ok(generation)
    }

    #[cfg(target_os = "linux")]
    fn advance_execution_publication_generation(&self) -> Result<(), PersistenceError> {
        let next = self
            .execution_read_publication_generation()?
            .checked_add(1)
            .ok_or_else(execution_limit)?;
        let mut output = [0_u8; EXECUTION_LINUX_GENERATION_MAX];
        let mut digits = [0_u8; 20];
        let mut value = next;
        let mut begin = digits.len();
        loop {
            begin -= 1;
            digits[begin] = b'0' + (value % 10) as u8;
            value /= 10;
            if value == 0 {
                break;
            }
        }
        let mut position = 0;
        for slice in [
            EXECUTION_LINUX_GENERATION_PREFIX,
            &digits[begin..],
            EXECUTION_LINUX_GENERATION_HASH,
        ] {
            output[position..position + slice.len()].copy_from_slice(slice);
            position += slice.len();
        }
        const HEX: &[u8; 16] = b"0123456789abcdef";
        for byte in execution_linux_generation_digest(next) {
            output[position] = HEX[usize::from(byte >> 4)];
            output[position + 1] = HEX[usize::from(byte & 15)];
            position += 2;
        }
        output[position..position + 2].copy_from_slice(b"\"}");
        position += 2;
        if position > self.inner.config.max_batch_metadata_bytes {
            return Err(execution_limit());
        }
        let heads = execution_native_path(&self.inner.canonical_root, &["heads"])?;
        execution_linux_write_head(
            &heads,
            ".publication-generation.tmp",
            "publication-generation.meta",
            &output[..position],
        )
    }

    #[cfg(windows)]
    fn execution_read_publication_generation(&self) -> Result<u64, PersistenceError> {
        let path = windows::execution_path(
            &self.inner.canonical_root,
            &["heads", "publication-generation.meta"],
        )?;
        let file = windows::execution_open_checkpoint_head(&path)?;
        let length = usize::try_from(windows::execution_file_length(&file)?)
            .map_err(|_| execution_limit())?;
        if length > windows::EXECUTION_GENERATION_MAX
            || length > self.inner.config.max_batch_metadata_bytes
        {
            return Err(integrity("publication generation exceeds canonical bound"));
        }
        let mut bytes = [0u8; windows::EXECUTION_GENERATION_MAX];
        file.execution_read_exact_at(&mut bytes[..length], 0)
            .map_err(fs_error)?;
        let body = bytes[..length]
            .strip_prefix(windows::EXECUTION_GENERATION_PREFIX)
            .ok_or_else(|| integrity("noncanonical publication generation"))?;
        let count = body.iter().take_while(|byte| byte.is_ascii_digit()).count();
        if count == 0 || count > 20 || (count > 1 && body[0] == b'0') {
            return Err(integrity("invalid publication generation number"));
        }
        let generation = body[..count].iter().try_fold(0u64, |value, digit| {
            value
                .checked_mul(10)
                .and_then(|value| value.checked_add(u64::from(*digit - b'0')))
                .ok_or_else(|| integrity("publication generation overflow"))
        })?;
        let digest = body[count..]
            .strip_prefix(windows::EXECUTION_GENERATION_HASH)
            .and_then(|value| value.strip_suffix(b"\"}"))
            .ok_or_else(|| integrity("noncanonical publication generation fingerprint"))?;
        if !windows::execution_hex_matches(
            &windows::execution_generation_digest(generation),
            digest,
        ) {
            return Err(PersistenceError::FingerprintMismatch);
        }
        file.sync_parent_execution()?;
        Ok(generation)
    }

    #[cfg(windows)]
    fn advance_execution_publication_generation(&self) -> Result<(), PersistenceError> {
        let next = self
            .execution_read_publication_generation()?
            .checked_add(1)
            .ok_or_else(|| integrity("publication generation overflow"))?;
        let mut output = [0u8; windows::EXECUTION_GENERATION_MAX];
        let mut digits = [0u8; 20];
        let mut value = next;
        let mut begin = digits.len();
        loop {
            begin -= 1;
            digits[begin] = b'0' + (value % 10) as u8;
            value /= 10;
            if value == 0 {
                break;
            }
        }
        let mut position = 0;
        for slice in [
            windows::EXECUTION_GENERATION_PREFIX,
            &digits[begin..],
            windows::EXECUTION_GENERATION_HASH,
        ] {
            output[position..position + slice.len()].copy_from_slice(slice);
            position += slice.len();
        }
        const HEX: &[u8; 16] = b"0123456789abcdef";
        for byte in windows::execution_generation_digest(next) {
            output[position] = HEX[usize::from(byte >> 4)];
            output[position + 1] = HEX[usize::from(byte & 15)];
            position += 2;
        }
        output[position..position + 2].copy_from_slice(b"\"}");
        position += 2;
        if position > self.inner.config.max_batch_metadata_bytes {
            return Err(execution_limit());
        }
        let target = windows::execution_path(
            &self.inner.canonical_root,
            &["heads", "publication-generation.meta"],
        )?;
        windows::execution_write_head(&target, ".publication-generation.tmp", &output[..position])
    }

    #[cfg(target_os = "linux")]
    fn execution_verify_initialized(&self) -> Result<(), PersistenceError> {
        let root = execution_linux_directory(&self.inner.canonical_root, false)?
            .ok_or(PersistenceError::NotFound)?;
        validate_unix_local_filesystem(root.last().ok_or_else(execution_limit)?)?;
        {
            let path = execution_native_path(&self.inner.canonical_root, &["format"])?;
            let mut file = execution_native_open_file(&path)?;
            let length = usize::try_from(execution_native_file_length(&file)?)
                .map_err(|_| execution_limit())?;
            if length != LOCAL_STORE_FORMAT.len() || length > 128 {
                return Err(integrity("unknown local factor-warehouse format"));
            }
            let mut bytes = [0_u8; 128];
            file.read_exact(&mut bytes[..length]).map_err(fs_error)?;
            if &bytes[..length] != LOCAL_STORE_FORMAT.as_bytes() {
                return Err(integrity("unknown local factor-warehouse format"));
            }
        }
        for name in [
            "writer.lock",
            "maintenance.lock",
            "distributed-authority.lock",
        ] {
            let path = execution_native_path(&self.inner.canonical_root, &["locks", name])?;
            // Open strictly O_RDONLY | O_NOFOLLOW | O_CLOEXEC and verify unique regular file
            // without O_RDWR or write-side sync_all() so read-only mounts succeed.
            let _file = execution_native_open_file(&path)?;
        }
        self.execution_read_publication_generation()?;
        Ok(())
    }

    #[cfg(target_os = "linux")]
    fn with_execution_writer_lock<T>(
        &self,
        operation: impl FnOnce() -> Result<T, PersistenceError>,
    ) -> Result<T, PersistenceError> {
        let _process_guard = try_acquire_local_writer_mutex(self.inner.canonical_root.clone())?;
        let root = execution_linux_directory(&self.inner.canonical_root, false)?
            .ok_or(PersistenceError::NotFound)?;
        let authority_state = self
            .inner
            .coordinator_authority_state
            .load(Ordering::Acquire);
        if authority_state == 1 {
            return Err(PersistenceError::AuthorityBusy);
        }
        let authority = if authority_state == 2 {
            None
        } else {
            let path = execution_native_path(
                &self.inner.canonical_root,
                &["locks", "distributed-authority.lock"],
            )?;
            let file = execution_native_open_lock(&path, false)?;
            flock_fd(&file, UnixLockMode::SharedNonBlocking).map_err(|error| {
                if error.kind() == io::ErrorKind::WouldBlock {
                    PersistenceError::AuthorityBusy
                } else {
                    fs_error(error)
                }
            })?;
            Some((path, file))
        };
        let writer_path =
            execution_native_path(&self.inner.canonical_root, &["locks", "writer.lock"])?;
        let writer = execution_native_open_lock(&writer_path, true)?;
        writer.try_lock().map_err(|error| match error {
            std::fs::TryLockError::WouldBlock => PersistenceError::WriterBusy,
            std::fs::TryLockError::Error(error) => fs_error(error),
        })?;
        {
            let path = execution_native_path(&self.inner.canonical_root, &["heads"])?;
            let guards =
                execution_linux_directory(&path, false)?.ok_or(PersistenceError::NotFound)?;
            let directory = guards.last().ok_or_else(execution_limit)?;
            execution_linux_validate_heads(directory)?;
            for name in [c".publication-generation.tmp", c".namespace-head.tmp"] {
                execution_linux_reconcile_temp(directory, name)?;
            }
            fsync_fd(directory).map_err(fs_error)?;
        }
        let held = (root, authority, writer_path, writer);
        let result = operation();
        drop(held);
        result
    }

    #[cfg(windows)]
    fn execution_verify_initialized(&self) -> Result<(), PersistenceError> {
        let root = WindowsStableDirectory::open_execution(&self.inner.canonical_root)
            .map_err(windows::execution_directory_error)?;
        {
            let slot = self
                .inner
                .windows_root
                .lock()
                .map_err(|_| integrity("windows root mutex poisoned"))?;
            if let Some(expected) = slot.as_ref() {
                if expected.identity() != root.identity() {
                    return Err(PersistenceError::FingerprintMismatch);
                }
                expected
                    .revalidate_execution()
                    .map_err(windows::execution_directory_error)?;
            }
        }
        win_execution_reject_authority_marker(self)?;
        {
            let path = windows::execution_path(&self.inner.canonical_root, &["format"])?;
            let file = windows::execution_open_file(&path)?;
            let length = usize::try_from(windows::execution_file_length(&file)?)
                .map_err(|_| execution_limit())?;
            if length != LOCAL_STORE_FORMAT.len() || length > 128 {
                return Err(integrity("unknown local factor-warehouse format"));
            }
            let mut bytes = [0u8; 128];
            file.execution_read_exact_at(&mut bytes[..length], 0)
                .map_err(fs_error)?;
            if &bytes[..length] != LOCAL_STORE_FORMAT.as_bytes() {
                return Err(integrity("unknown local factor-warehouse format"));
            }
        }
        for name in [
            "writer.lock",
            "maintenance.lock",
            "distributed-authority.lock",
        ] {
            let path = windows::execution_path(&self.inner.canonical_root, &["locks", name])?;
            if self.mode().is_read_only() {
                let _file = windows::execution_open_checkpoint_head(&path)?;
            } else {
                let file = windows::execution_open_lock(&path, false)?;
                file.sync_parent_execution()?;
            }
        }
        self.execution_read_publication_generation()?;
        root.revalidate_execution()
            .map_err(windows::execution_directory_error)?;
        Ok(())
    }

    #[cfg(windows)]
    fn with_execution_writer_lock<T>(
        &self,
        operation: impl FnOnce() -> Result<T, PersistenceError>,
    ) -> Result<T, PersistenceError> {
        let root = WindowsStableDirectory::open_execution(&self.inner.canonical_root)
            .map_err(windows::execution_directory_error)?;
        {
            let cached = self
                .inner
                .windows_root
                .lock()
                .map_err(|_| integrity("windows root mutex poisoned"))?;
            if let Some(expected) = cached.as_ref() {
                if expected.identity() != root.identity() {
                    return Err(PersistenceError::FingerprintMismatch);
                }
                expected
                    .revalidate_execution()
                    .map_err(windows::execution_directory_error)?;
            }
        }
        let identity = root.identity();
        let key = PathBuf::from(format!(
            "{}:{}",
            identity.volume_serial, identity.file_index
        ));
        let _process_guard = try_acquire_local_writer_mutex(key)?;
        let authority_path = windows::execution_path(
            &self.inner.canonical_root,
            &["locks", "distributed-authority.lock"],
        )?;
        let authority = windows::execution_open_lock(&authority_path, false)?;
        authority
            .try_lock_shared()
            .map_err(|error| windows::lock_error(error, true))?;
        win_execution_reject_authority_marker(self)?;
        let writer_path =
            windows::execution_path(&self.inner.canonical_root, &["locks", "writer.lock"])?;
        let writer = windows::execution_open_lock(&writer_path, false)?;
        writer
            .try_lock()
            .map_err(|error| windows::lock_error(error, false))?;
        win_execution_validate_heads_directory_shape(self)?;
        for name in [".publication-generation.tmp", ".namespace-head.tmp"] {
            let temporary = windows::execution_path(&self.inner.canonical_root, &["heads", name])?;
            execution_remove_verified_file_optional(&temporary)
                .map_err(windows::execution_directory_error)?;
        }
        let result = operation();
        root.revalidate_execution()
            .map_err(windows::execution_directory_error)?;
        drop(writer);
        drop(authority);
        drop(root);
        result
    }

    fn read_execution_checkpoint_at(
        &self,
        key: &WarehouseForeignId,
        max_bytes: usize,
    ) -> Result<Option<WarehouseCheckpoint>, PersistenceError> {
        let Some(directory) = ExecutionCheckpointDirectory::open_execution(
            self,
            &self.inner.config.research_namespace,
            key,
            false,
        )?
        else {
            return Ok(None);
        };
        let head_limit = self.inner.config.max_batch_metadata_bytes.min(max_bytes);
        let Some(input) = directory.read_head_execution(head_limit)? else {
            return Ok(None);
        };
        let checkpoint = execution_decode_checkpoint(&input, head_limit)?;
        if checkpoint.namespace != self.inner.config.research_namespace || checkpoint.key != *key {
            return Err(PersistenceError::FingerprintMismatch);
        }
        drop(input);
        self.finish_execution_checkpoint_recovery(&checkpoint, &directory)?;
        if checkpoint.retained_allocation_bytes()? > max_bytes {
            return Err(execution_limit());
        }
        Ok(Some(checkpoint))
    }

    fn sync_execution_checkpoint_ancestors(&self, mut path: &Path) -> Result<(), PersistenceError> {
        if !path.starts_with(&self.inner.canonical_root) {
            return Err(integrity("checkpoint flush escapes warehouse"));
        }
        loop {
            execution_native_sync_dir(path)?;
            if path == self.inner.canonical_root {
                return Ok(());
            }
            path = path
                .parent()
                .ok_or_else(|| integrity("checkpoint ancestor missing"))?;
        }
    }

    fn finish_execution_checkpoint_recovery(
        &self,
        checkpoint: &WarehouseCheckpoint,
        directory: &ExecutionCheckpointDirectory,
    ) -> Result<(), PersistenceError> {
        let read_only = self.mode().is_read_only();
        for manifest in std::iter::once(&checkpoint.state).chain(&checkpoint.artifacts) {
            let path = self.execution_artifact_path(&manifest.id, &manifest.artifact_kind)?;
            let _file = execution_native_open_file(&path)?;
            if !read_only {
                self.sync_execution_checkpoint_ancestors(
                    path.parent()
                        .ok_or_else(|| integrity("artifact parent absent"))?,
                )?;
            }
        }
        if !read_only {
            directory.sync_execution()?;
        }
        Ok(())
    }
}

#[cfg(any(target_os = "linux", windows))]
impl LegacyExecutionStorageExt for FactorWarehouseStore {
    fn plan_execution_artifact<'a>(
        &'a self,
        context: &'a ArtifactWriteContext,
        source_fingerprint: &'a str,
        additional_bytes: usize,
    ) -> Result<WarehouseExecutionArtifactPlan<'a>, PersistenceError> {
        self.require_writable("plan_execution_artifact")?;
        context.validate()?;
        validate_sha256_hex(source_fingerprint, "execution plan source")?;
        if context.code_git_hash.len() > ARTIFACT_CHUNK_BYTES {
            return Err(execution_profile_error());
        }
        if additional_bytes == 0 {
            return Err(execution_limit());
        }
        self.execution_verify_initialized()?;
        let mut low = 0_usize;
        let mut high = usize::try_from(self.inner.config.max_artifact_bytes)
            .map_err(|_| execution_limit())?
            .min(execution_mul(32_767, ARTIFACT_CHUNK_BYTES)?);
        while low < high {
            let middle = execution_add(low, execution_add(high - low, 1)? / 2)?;
            let fits = self
                .execution_publication_peak(middle)
                .is_ok_and(|(peak, _, _)| peak <= additional_bytes);
            if fits {
                low = middle;
            } else {
                high = middle - 1;
            }
        }
        if low == 0 {
            return Err(execution_limit());
        }
        let (operation_grant, publication_metadata, prepared_bound) =
            self.execution_publication_peak(low)?;
        execution_add(low, 65_536)?;
        Ok(WarehouseExecutionArtifactPlan {
            store: self,
            context,
            source_fingerprint,
            storage_limit: self.inner.config.max_artifact_bytes,
            encoded_capacity: low,
            operation_grant,
            publication_metadata,
            prepared_bound,
        })
    }

    fn put_execution_artifact(
        &self,
        plan: WarehouseExecutionArtifactPlan<'_>,
        encoder: &dyn CanonicalArtifactEncoder,
        encoded: &Vec<u8>,
    ) -> Result<PreparedArtifact, PersistenceError> {
        self.require_writable("put_execution_artifact")?;
        if !std::ptr::eq(self, plan.store)
            || self.inner.config.max_artifact_bytes != plan.storage_limit
            || encoder.artifact_kind() != EXECUTION_ARTIFACT_KIND
            || encoder.semantic_version() != EXECUTION_ARTIFACT_VERSION
            || encoder.source_fingerprint() != plan.source_fingerprint
            || encoded.capacity() > plan.encoded_capacity
            || encoded.len() as u64 > plan.storage_limit
        {
            return Err(execution_limit());
        }
        let (required, metadata, prepared) =
            self.execution_publication_peak(plan.encoded_capacity)?;
        if required != plan.operation_grant
            || metadata != plan.publication_metadata
            || prepared != plan.prepared_bound
        {
            return Err(execution_limit());
        }
        let available = plan
            .operation_grant
            .checked_sub(encoded.capacity())
            .ok_or_else(execution_limit)?;
        self.execution_verify_initialized()?;
        let manifest = execution_plan_manifest(encoder, encoded)?;
        let final_path = self.execution_artifact_path(&manifest.id, &manifest.artifact_kind)?;
        let attempt = execution_attempt(&manifest.id, plan.context)?;
        let attempt_dir =
            execution_native_path(&self.inner.canonical_root, &["staging", &attempt])?;
        let staged_path = execution_native_path(&attempt_dir, &["artifact.parquet"])?;
        let (mut strong, staged) = match execution_native_open_file_optional(&final_path)? {
            Some(file) => (file, false),
            None => {
                execution_native_create_dirs(&attempt_dir)?;
                let write_res = (|| {
                    let file = execution_native_create_file(&staged_path)?;
                    let file = write_execution_artifact_file(
                        file,
                        &manifest,
                        plan.context,
                        encoded,
                        available,
                    )?;
                    execution_native_sync_file(&file)?;
                    drop(file);
                    execution_native_open_file(&staged_path)
                })();
                match write_res {
                    Ok(file) => (file, true),
                    Err(error) => {
                        let _ = remove_file(&staged_path);
                        cleanup_empty_staging_attempt(&staged_path);
                        return Err(error);
                    }
                }
            }
        };
        #[cfg(windows)]
        let actual_path = if staged { &staged_path } else { &final_path };
        let physical_length = execution_native_file_length(&strong)?;
        preflight_execution_file(&mut strong, encoded.len(), physical_length)?;
        let (byte_len, digest) = execution_physical_digest(&mut strong, physical_length)?;
        let file_sha256 = execution_hex_string(digest)?;
        #[cfg(windows)]
        let binding = windows::PreparedBinding::open_execution(actual_path, &strong)?;
        let reader = open_execution_artifact_file(strong, &manifest, available)?;
        let first_writer =
            execution_validate_reader(reader, if staged { Some(plan.context) } else { None })?;
        let object = PreparedObject {
            #[cfg(windows)]
            binding,
            staged_path,
            final_path,
            file_sha256,
            byte_len,
        };
        let preparation_fingerprint = execution_hex_string(execution_prepared_digest(
            &self.inner.canonical_root,
            &self.inner.config.research_namespace,
            &attempt,
            &manifest,
            &first_writer,
            &object,
        )?)?;
        let canonical_root = execution_native_path(&self.inner.canonical_root, &[])?;
        let namespace = self.inner.config.research_namespace.clone();
        let output = PreparedArtifact {
            canonical_root,
            namespace,
            attempt,
            manifest,
            first_writer,
            object,
            preparation_fingerprint,
        };
        drop(attempt_dir);
        if output.retained_allocation_bytes()? > prepared {
            return Err(execution_limit());
        }
        Ok(output)
    }

    fn execution_checkpoint_lease(
        &self,
        key: &WarehouseForeignId,
        additional_bytes: usize,
    ) -> Result<WarehouseCheckpointLease, PersistenceError> {
        self.require_writable("execution_checkpoint_lease")?;
        if additional_bytes < std::mem::size_of::<WarehouseCheckpointLease>() {
            return Err(execution_limit());
        }
        self.execution_verify_initialized()?;
        let directory = ExecutionCheckpointDirectory::open_execution(
            self,
            &self.inner.config.research_namespace,
            key,
            true,
        )?
        .ok_or(PersistenceError::NotFound)?;
        let path = execution_native_path(&directory.path, &["lease"])?;
        let file = execution_native_open_lock(&path, true)?;
        file.try_lock().map_err(|error| match error {
            std::fs::TryLockError::WouldBlock => PersistenceError::WriterBusy,
            std::fs::TryLockError::Error(error) => fs_error(error),
        })?;
        execution_native_sync_file(&file)?;
        directory.sync_execution()?;
        let lease = WarehouseCheckpointLease { file: Some(file) };
        if lease.retained_allocation_bytes()? > additional_bytes {
            return Err(execution_limit());
        }
        Ok(lease)
    }

    fn execution_checkpoint(
        &self,
        key: &WarehouseForeignId,
        additional_bytes: usize,
    ) -> Result<Option<WarehouseCheckpoint>, PersistenceError> {
        if additional_bytes < std::mem::size_of::<WarehouseCheckpoint>() {
            return Err(execution_limit());
        }
        self.execution_verify_initialized()?;
        self.read_execution_checkpoint_at(key, additional_bytes)
    }

    fn save_execution_checkpoint(
        &self,
        key: &WarehouseForeignId,
        expected_previous: Option<&str>,
        state: &PreparedArtifact,
        artifacts: &[PreparedArtifact],
        additional_bytes: usize,
    ) -> Result<WarehouseCheckpoint, PersistenceError> {
        self.require_writable("save_execution_checkpoint")?;
        if additional_bytes < std::mem::size_of::<WarehouseCheckpoint>() {
            return Err(execution_limit());
        }
        self.execution_verify_initialized()?;
        self.with_execution_writer_lock(|| {
            let previous = self.read_execution_checkpoint_at(key, additional_bytes)?;
            let is_successor = previous
                .as_ref()
                .is_some_and(|head| head.previous_fingerprint.as_deref() == expected_previous);
            if !is_successor
                && previous
                    .as_ref()
                    .map(|head| head.deterministic_fingerprint.as_str())
                    != expected_previous
            {
                return Err(PersistenceError::Conflict(
                    "checkpoint predecessor changed".into(),
                ));
            }
            let revision = previous
                .as_ref()
                .map_or(Some(1), |head| {
                    if is_successor {
                        Some(head.revision)
                    } else {
                        head.revision.checked_add(1)
                    }
                })
                .ok_or_else(execution_limit)?;
            let checkpoint = execution_checkpoint_successor(
                &self.inner.config.research_namespace,
                key,
                revision,
                expected_previous,
                state,
                artifacts,
            )?;
            if is_successor {
                if previous.as_ref() != Some(&checkpoint) {
                    return Err(PersistenceError::Conflict(
                        "checkpoint successor changed".into(),
                    ));
                }
                return Ok(checkpoint);
            }
            let bytes = execution_checkpoint_output(
                &checkpoint,
                self.inner
                    .config
                    .max_batch_metadata_bytes
                    .min(additional_bytes),
            )?;
            for artifact in std::iter::once(state).chain(artifacts) {
                self.validate_execution_prepared(artifact, additional_bytes)?;
            }
            self.advance_execution_publication_generation()?;
            let directory = ExecutionCheckpointDirectory::open_execution(
                self,
                &checkpoint.namespace,
                key,
                true,
            )?
            .ok_or(PersistenceError::NotFound)?;
            for artifact in std::iter::once(state).chain(artifacts) {
                execution_native_promote_immutable(&artifact.object)?;
                self.sync_execution_checkpoint_ancestors(
                    artifact
                        .object
                        .final_path
                        .parent()
                        .ok_or_else(|| integrity("checkpoint artifact parent missing"))?,
                )?;
            }
            #[cfg(test)]
            if EXECUTION_FAIL_BEFORE_HEAD_REPLACEMENT.with(|armed| armed.replace(false)) {
                return Err(fs_error(io::Error::other(
                    "injected failure before execution checkpoint head replacement",
                )));
            }
            execution_native_write_checkpoint_head(&directory.path, &bytes)?;
            directory.sync_execution()?;
            Ok(checkpoint)
        })
    }

    fn open_execution_checkpoint_artifact(
        &self,
        checkpoint: &WarehouseCheckpoint,
        id: &WarehouseArtifactId,
        additional_bytes: usize,
    ) -> Result<WarehouseArtifactReader, PersistenceError> {
        execution_validate_checkpoint(checkpoint)?;
        if checkpoint.namespace != self.inner.config.research_namespace {
            return Err(integrity("checkpoint belongs to another namespace"));
        }
        if additional_bytes == 0 {
            return Err(execution_limit());
        }
        self.execution_verify_initialized()?;
        let current = self
            .read_execution_checkpoint_at(&checkpoint.key, additional_bytes)?
            .ok_or(PersistenceError::NotFound)?;
        if current != *checkpoint {
            return Err(PersistenceError::Conflict(
                "checkpoint is no longer current".into(),
            ));
        }
        drop(current);
        let manifest = std::iter::once(&checkpoint.state)
            .chain(&checkpoint.artifacts)
            .find(|manifest| manifest.id == *id)
            .ok_or(PersistenceError::NotFound)?;
        if manifest.total_uncompressed_bytes > self.inner.config.max_artifact_bytes {
            return Err(execution_limit());
        }
        let path = self.execution_artifact_path(id, &manifest.artifact_kind)?;
        if manifest.artifact_kind != EXECUTION_ARTIFACT_KIND {
            validate_artifact_storage(&path, manifest, None)?;
            return open_artifact_reader(&path, id);
        }
        let file = execution_native_open_file(&path)?;
        open_execution_artifact_file(file, manifest, additional_bytes)
    }
}

#[cfg(not(any(target_os = "linux", windows)))]
impl LegacyExecutionStorageExt for FactorWarehouseStore {
    fn plan_execution_artifact<'a>(
        &'a self,
        _context: &'a ArtifactWriteContext,
        _source_fingerprint: &'a str,
        _additional_bytes: usize,
    ) -> Result<WarehouseExecutionArtifactPlan<'a>, PersistenceError> {
        self.require_writable("plan_execution_artifact")?;
        Err(PersistenceError::ResearchUnsupportedFilesystem(
            "execution warehouse artifact requires Linux or Windows".into(),
        ))
    }

    fn put_execution_artifact(
        &self,
        _plan: WarehouseExecutionArtifactPlan<'_>,
        _encoder: &dyn CanonicalArtifactEncoder,
        _encoded: &Vec<u8>,
    ) -> Result<PreparedArtifact, PersistenceError> {
        self.require_writable("put_execution_artifact")?;
        Err(PersistenceError::ResearchUnsupportedFilesystem(
            "execution warehouse artifact requires Linux or Windows".into(),
        ))
    }

    fn execution_checkpoint_lease(
        &self,
        _key: &WarehouseForeignId,
        _additional_bytes: usize,
    ) -> Result<WarehouseCheckpointLease, PersistenceError> {
        self.require_writable("execution_checkpoint_lease")?;
        Err(PersistenceError::ResearchUnsupportedFilesystem(
            "execution warehouse checkpoint requires Linux or Windows".into(),
        ))
    }

    fn execution_checkpoint(
        &self,
        _key: &WarehouseForeignId,
        _additional_bytes: usize,
    ) -> Result<Option<WarehouseCheckpoint>, PersistenceError> {
        Err(PersistenceError::ResearchUnsupportedFilesystem(
            "execution warehouse checkpoint requires Linux or Windows".into(),
        ))
    }

    fn save_execution_checkpoint(
        &self,
        _key: &WarehouseForeignId,
        _expected_previous: Option<&str>,
        _state: &PreparedArtifact,
        _artifacts: &[PreparedArtifact],
        _additional_bytes: usize,
    ) -> Result<WarehouseCheckpoint, PersistenceError> {
        self.require_writable("save_execution_checkpoint")?;
        Err(PersistenceError::ResearchUnsupportedFilesystem(
            "execution warehouse checkpoint requires Linux or Windows".into(),
        ))
    }

    fn open_execution_checkpoint_artifact(
        &self,
        _checkpoint: &WarehouseCheckpoint,
        _id: &WarehouseArtifactId,
        _additional_bytes: usize,
    ) -> Result<WarehouseArtifactReader, PersistenceError> {
        Err(PersistenceError::ResearchUnsupportedFilesystem(
            "execution warehouse checkpoint requires Linux or Windows".into(),
        ))
    }
}

#[cfg(test)]
#[cfg(any(target_os = "linux", windows))]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::fs::{self, OpenOptions};
    #[cfg(target_os = "linux")]
    use std::process::Command;

    use crate::store::test_config as config;
    use crate::types::hex_digest;

    // All four tests require an earned, independently reviewed genuine Data capture.
    // The launcher must bind this receipt and its provenance before releasing tests.
    // Operational temporary roots and negative byte corruptions are not market data.
    const EXECUTION_REAL_FIXTURE_LIMIT: usize = 128 * 1024 * 1024;
    const EXECUTION_REAL_FAMILY_GRANT: usize = 2 * 1024 * 1024 * 1024;
    const EXECUTION_REAL_HARNESS_RESERVE: usize = 64 * 1024 * 1024;

    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct ExecutionRealPin {
        path: PathBuf,
        sha256: String,
    }

    #[derive(Clone, Copy, serde::Deserialize)]
    #[serde(rename_all = "snake_case")]
    enum ExecutionCaptureOrigin {
        DataAttachment,
        N3Attachment,
        LabCheckpoint,
    }

    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct ExecutionRealEntry {
        role: String,
        captured_e: ExecutionRealPin,
        bytes: usize,
        source_fingerprint: String,
        capture_origin: ExecutionCaptureOrigin,
        upstream_first_writer: Option<ArtifactWriteContext>,
        // This actual new I53 attempt is distinct from capture provenance.
        // Keep the internal field name used by the existing publication probes.
        #[serde(rename = "publication_context")]
        first_writer: ArtifactWriteContext,
    }

    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct ExecutionRealReceipt {
        schema: String,
        status: String,
        independent_source_acceptance: ExecutionRealPin,
        capture_receipt: ExecutionRealPin,
        fixtures: Vec<ExecutionRealEntry>,
    }

    struct ExecutionRealFixture {
        entry: ExecutionRealEntry,
        bytes: Vec<u8>,
    }

    impl ExecutionRealFixture {
        fn operation_grant(&self, retained: usize) -> usize {
            EXECUTION_REAL_FAMILY_GRANT
                .checked_sub(EXECUTION_REAL_HARNESS_RESERVE)
                .and_then(|value| value.checked_sub(self.bytes.capacity()))
                .and_then(|value| value.checked_sub(retained))
                .expect("real fixture and retained owners exceed the serial test grant")
        }
    }

    // These finite input reads precede the measured Persistence operation. The
    // launcher verifies the tiny receipt shape and actual source/capture acceptance;
    // hashing a referenced review is not itself a financial acceptance decision.
    fn execution_real_read(pin: &ExecutionRealPin, limit: usize) -> Vec<u8> {
        let expected_sha256 = pin.sha256.to_ascii_lowercase();
        validate_sha256_hex(&expected_sha256, "real fixture pin").unwrap();
        assert!(pin.path.is_absolute());
        let mut file = File::open(&pin.path).expect("earned fixture file is absent");
        let length = usize::try_from(file.metadata().unwrap().len()).unwrap();
        assert!(length != 0 && length <= limit);
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(length).unwrap();
        assert!(bytes.capacity() <= limit);
        bytes.resize(length, 0);
        file.read_exact(&mut bytes).unwrap();
        assert_eq!(file.read(&mut [0_u8; 1]).unwrap(), 0);
        assert_eq!(file.metadata().unwrap().len(), length as u64);
        assert!(execution_digest_matches(
            sha256_digest(&bytes),
            &expected_sha256
        ));
        bytes
    }

    fn execution_real_fixture(role: &str) -> ExecutionRealFixture {
        let pin = ExecutionRealPin {
            path: std::env::var_os("ALFARS_TEST_EXECUTION_RECEIPT")
                .map(PathBuf::from)
                .expect("reviewed genuine capture receipt required"),
            sha256: std::env::var("ALFARS_TEST_EXECUTION_RECEIPT_SHA256")
                .expect("launcher-pinned receipt SHA256 required"),
        };
        let receipt_bytes = execution_real_read(&pin, 16 * 1024);
        let receipt: ExecutionRealReceipt = serde_json::from_slice(&receipt_bytes).unwrap();
        assert_eq!(receipt.schema, "execution-artifact-genuine-fixtures.v2");
        assert_eq!(
            receipt.status,
            "released_for_serial_execution_artifact_probes"
        );
        assert_eq!(receipt.fixtures.len(), 2);
        assert_eq!(
            receipt
                .fixtures
                .iter()
                .filter(|entry| entry.role == "small")
                .count(),
            1
        );
        assert_eq!(
            receipt
                .fixtures
                .iter()
                .filter(|entry| entry.role == "multi_chunk")
                .count(),
            1
        );
        drop(execution_real_read(
            &receipt.independent_source_acceptance,
            1024 * 1024,
        ));
        drop(execution_real_read(&receipt.capture_receipt, 1024 * 1024));
        let entry = receipt
            .fixtures
            .into_iter()
            .find(|entry| entry.role == role)
            .unwrap();
        validate_sha256_hex(&entry.source_fingerprint, "real Data source").unwrap();
        entry.first_writer.validate().unwrap();
        match (entry.capture_origin, entry.upstream_first_writer.as_ref()) {
            (ExecutionCaptureOrigin::LabCheckpoint, Some(upstream)) => {
                upstream.validate().unwrap();
                assert_ne!(
                    &entry.first_writer, upstream,
                    "new I53 attempt must not impersonate the upstream writer"
                );
            }
            (
                ExecutionCaptureOrigin::DataAttachment | ExecutionCaptureOrigin::N3Attachment,
                None,
            ) => {}
            _ => panic!("capture origin and upstream first-writer provenance differ"),
        }
        assert!(entry.bytes != 0 && entry.bytes <= EXECUTION_REAL_FIXTURE_LIMIT);
        let bytes = execution_real_read(&entry.captured_e, EXECUTION_REAL_FIXTURE_LIMIT);
        assert_eq!(bytes.len(), entry.bytes);
        if role == "small" {
            assert!(bytes.len() < ARTIFACT_CHUNK_BYTES);
        } else {
            assert!(bytes.len() > ARTIFACT_CHUNK_BYTES);
            assert_ne!(
                bytes.len() % ARTIFACT_CHUNK_BYTES,
                0,
                "fixture must include a genuine final remainder after full chunks"
            );
        }
        ExecutionRealFixture { entry, bytes }
    }

    struct ExecutionRealEncoder<'a> {
        fixture: &'a ExecutionRealFixture,
        calls: Cell<usize>,
    }

    impl CanonicalArtifactEncoder for ExecutionRealEncoder<'_> {
        fn artifact_kind(&self) -> &str {
            EXECUTION_ARTIFACT_KIND
        }
        fn semantic_version(&self) -> &str {
            EXECUTION_ARTIFACT_VERSION
        }
        fn source_fingerprint(&self) -> &str {
            &self.fixture.entry.source_fingerprint
        }
        fn encode_canonical(&self, sink: &mut dyn Write) -> Result<(), PersistenceError> {
            self.calls.set(self.calls.get().checked_add(1).unwrap());
            sink.write_all(&self.fixture.bytes).map_err(fs_error)
        }
    }

    fn execution_real_store(
        fixture: &ExecutionRealFixture,
        label: &str,
    ) -> (tempfile::TempDir, FactorWarehouseStore, WarehouseForeignId) {
        let directory = tempfile::tempdir().unwrap();
        let mut cfg = config(directory.path(), label);
        cfg.max_artifact_bytes = fixture.bytes.capacity().max(ARTIFACT_CHUNK_BYTES) as u64;
        let store = FactorWarehouseStore::open(&cfg).unwrap();
        store.initialize().unwrap();
        let key = WarehouseForeignId::parse(fixture.entry.source_fingerprint.clone()).unwrap();
        (directory, store, key)
    }

    // Test-only negative-fixture publication. Borrow payloads and admit the new
    // temporary owners before construction; the caller's retained owners and
    // unchanged harness reserve are already excluded from `grant`.
    fn execution_real_atomic_fixture(
        path: &Path,
        chunks: &[&[u8]],
        grant: usize,
    ) -> io::Result<()> {
        let parent = path.parent().ok_or(io::ErrorKind::InvalidInput)?;
        let target_len = path.as_os_str().len();
        let temporary_len = parent
            .as_os_str()
            .len()
            .checked_add(11)
            .ok_or(io::ErrorKind::InvalidInput)?;
        // tempfile 3.27 uses a ten-byte ASCII leaf. The strict byte limits also
        // bound UTF-16 units and keep std's absolute-path conversion below 248
        // units including NUL; rustix/std Linux conversions stay on their stacks.
        if !path.is_absolute()
            || !parent.is_absolute()
            || path.file_name().is_none()
            || target_len >= 247
            || temporary_len >= 247
            || path.as_os_str().as_encoded_bytes().contains(&0)
            || path.components().any(|component| {
                matches!(component, Component::Prefix(prefix) if prefix.kind().is_verbatim())
            })
            || chunks.is_empty()
            || chunks.len() > 2
        {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        let requested = (|| -> Result<usize, PersistenceError> {
            use std::mem::size_of;

            // Vec growth requests at most twice the final length here. Charge
            // old plus new through growth/shrink, and the temporary leaf owner.
            let path_capacity = execution_mul(2, temporary_len)?;
            let path_scratch = execution_add(10, execution_mul(2, path_capacity)?)?;
            // tempfile's PathError and std's io::Error::Custom are private;
            // their inspected fields use the existing padded-layout bound.
            let path_error = execution_layout(&[
                execution_layout_field::<PathBuf>(),
                execution_layout_field::<io::Error>(),
            ])?;
            let custom_error = execution_layout(&[
                execution_layout_field::<io::ErrorKind>(),
                execution_layout_field::<Box<dyn std::error::Error + Send + Sync>>(),
            ])?;
            let error_scratch = execution_sum(&[
                temporary_len,
                path_error,
                execution_mul(2, custom_error)?,
                size_of::<String>(),
                "too many temporary files exist".len(),
            ])?;
            #[cfg(windows)]
            let native_scratch = {
                let old_units = execution_mul(2, execution_add(temporary_len, 1)?)?;
                let new_units = execution_mul(2, execution_add(target_len, 1)?)?;
                execution_sum(&[
                    execution_mul(
                        execution_mul(2, size_of::<u16>())?,
                        execution_add(old_units, new_units)?,
                    )?,
                    // SECURITY_ATTRIBUTES, IO_STATUS_BLOCK, deletion flags.
                    execution_layout(&[
                        execution_layout_field::<u32>(),
                        execution_layout_field::<*mut core::ffi::c_void>(),
                        execution_layout_field::<i32>(),
                    ])?,
                    execution_layout(&[
                        execution_layout_field::<*mut core::ffi::c_void>(),
                        execution_layout_field::<usize>(),
                    ])?,
                    size_of::<u32>(),
                ])?
            };
            #[cfg(target_os = "linux")]
            let native_scratch = execution_add(
                execution_mul(2, size_of::<[u8; 256]>())?,
                size_of::<[u8; 384]>(),
            )?;
            let fixed = execution_sum(&[
                size_of::<tempfile::NamedTempFile>(),
                size_of::<tempfile::TempPath>(),
                size_of::<tempfile::PathPersistError>(),
                size_of::<tempfile::Builder<'_, '_>>(),
                size_of::<OpenOptions>(),
                size_of::<File>(),
                size_of::<PathBuf>(),
                size_of::<std::ffi::OsString>(),
                execution_mul(2, size_of::<Vec<u16>>())?,
                execution_mul(2, size_of::<io::Error>())?,
                size_of::<io::Result<()>>(),
                size_of::<std::path::Components<'_>>(),
                execution_mul(2, size_of::<&Path>())?,
                size_of::<&[&[u8]]>(),
                std::mem::size_of_val(chunks),
                size_of::<std::slice::Iter<'_, &[u8]>>(),
                // The already initialized tempfile RNG, reseed value, UTF-8 char.
                execution_mul(2, size_of::<u64>())?,
                size_of::<[u8; 4]>(),
            ])?;
            execution_sum(&[path_scratch, error_scratch, native_scratch, fixed])
        })()
        .map_err(|_| io::ErrorKind::OutOfMemory)?;
        if requested > grant {
            return Err(io::ErrorKind::OutOfMemory.into());
        }
        let mut temporary = tempfile::NamedTempFile::new_in(parent)?;
        let written = (|| -> io::Result<()> {
            for chunk in chunks {
                temporary.as_file_mut().write_all(chunk)?;
            }
            temporary.as_file().sync_all()
        })();
        // into_temp_path closes the File before replacement or explicit cleanup.
        let temporary = temporary.into_temp_path();
        if let Err(error) = written {
            temporary.close()?;
            return Err(error);
        }
        match temporary.persist(path) {
            Ok(()) => Ok(()),
            Err(error) => {
                let tempfile::PathPersistError { error, path } = error;
                path.close()?;
                Err(error)
            }
        }
    }

    fn execution_real_prepare(
        store: &FactorWarehouseStore,
        fixture: &ExecutionRealFixture,
        retained: usize,
    ) -> PreparedArtifact {
        let plan = store
            .plan_execution_artifact(
                &fixture.entry.first_writer,
                &fixture.entry.source_fingerprint,
                fixture.operation_grant(retained),
            )
            .unwrap();
        assert!(plan.encoder_grant() >= fixture.bytes.capacity() + 65_536);
        let encoder = ExecutionRealEncoder {
            fixture,
            calls: Cell::new(0),
        };
        let prepared = store
            .put_execution_artifact(plan, &encoder, &fixture.bytes)
            .unwrap();
        assert_eq!(encoder.calls.get(), 1);
        assert!(
            prepared.manifest().validate().is_err(),
            "generic route must remain closed"
        );
        prepared
    }

    fn execution_real_compare(mut reader: WarehouseArtifactReader, expected: &[u8]) {
        let mut offset = 0_usize;
        let mut scratch = [0_u8; 4096];
        loop {
            let count = reader.read(&mut scratch).unwrap();
            if count == 0 {
                break;
            }
            let end = offset.checked_add(count).unwrap();
            assert_eq!(&expected[offset..end], &scratch[..count]);
            offset = end;
        }
        assert_eq!(offset, expected.len());
        assert_eq!(reader.read(&mut scratch).unwrap(), 0);
    }

    fn execution_real_open_file(path: &Path) -> WarehouseFile {
        #[cfg(windows)]
        {
            windows::open_file(path).unwrap()
        }
        #[cfg(not(windows))]
        {
            File::open(path).unwrap()
        }
    }

    #[test]
    #[ignore = "requires an independently accepted genuine Data carrier capture and serial resource release"]
    fn execution_artifact_admission_real() {
        for role in ["small", "multi_chunk"] {
            let fixture = execution_real_fixture(role);
            let (_directory, store, _key) =
                execution_real_store(&fixture, "execution-real-admission");
            let encoder = ExecutionRealEncoder {
                fixture: &fixture,
                calls: Cell::new(0),
            };
            assert!(
                WarehouseArtifactManifest::plan(&encoder, store.inner.config.max_artifact_bytes)
                    .is_err()
            );
            assert_eq!(encoder.calls.get(), 0);
            assert!(store.execution_verify_initialized().is_ok());
            let exact = store
                .execution_publication_peak(fixture.bytes.capacity())
                .unwrap()
                .0;
            assert!(exact <= fixture.operation_grant(0));
            let plan = store
                .plan_execution_artifact(
                    &fixture.entry.first_writer,
                    &fixture.entry.source_fingerprint,
                    exact,
                )
                .unwrap();
            assert!(plan.encoded_capacity >= fixture.bytes.capacity());
            let _ = plan;
            match store.plan_execution_artifact(
                &fixture.entry.first_writer,
                &fixture.entry.source_fingerprint,
                exact - 1,
            ) {
                Err(PersistenceError::LimitExceeded(_)) => (),
                Ok(plan) => {
                    assert!(plan.encoded_capacity < fixture.bytes.capacity());
                    assert!(matches!(
                        store.put_execution_artifact(plan, &encoder, &fixture.bytes),
                        Err(PersistenceError::LimitExceeded(_))
                    ));
                }
                Err(error) => panic!("unexpected short-admission refusal: {error}"),
            }
            assert_eq!(encoder.calls.get(), 0);
            assert!(execution_groups(usize::MAX).is_err());
            assert!(execution_physical_bound(usize::MAX, usize::MAX).is_err());
            let (_other_dir, other, _other_key) =
                execution_real_store(&fixture, "execution-real-other");
            let crossed = store
                .plan_execution_artifact(
                    &fixture.entry.first_writer,
                    &fixture.entry.source_fingerprint,
                    exact,
                )
                .unwrap();
            assert!(
                other
                    .put_execution_artifact(crossed, &encoder, &fixture.bytes)
                    .is_err()
            );
            assert_eq!(encoder.calls.get(), 0);
            let exact_plan = store
                .plan_execution_artifact(
                    &fixture.entry.first_writer,
                    &fixture.entry.source_fingerprint,
                    exact,
                )
                .unwrap();
            let prepared = store
                .put_execution_artifact(exact_plan, &encoder, &fixture.bytes)
                .unwrap();
            assert_eq!(encoder.calls.get(), 1);
            assert!(
                prepared.manifest().validate().is_err(),
                "generic route must remain closed"
            );
            assert_eq!(
                prepared.manifest().total_uncompressed_bytes,
                fixture.bytes.len() as u64
            );
            assert_eq!(
                prepared.manifest().ordered_chunk_hashes.len(),
                fixture.bytes.len().div_ceil(ARTIFACT_CHUNK_BYTES)
            );
            for (bytes, hash) in fixture
                .bytes
                .chunks(ARTIFACT_CHUNK_BYTES)
                .zip(&prepared.manifest().ordered_chunk_hashes)
            {
                assert!(execution_digest_matches(sha256_digest(bytes), hash));
            }
            if role == "multi_chunk" {
                let limited_dir = tempfile::tempdir().unwrap();
                let mut cfg = config(limited_dir.path(), "execution-real-short-storage");
                cfg.max_artifact_bytes = (fixture.bytes.len() - 1) as u64;
                let limited = FactorWarehouseStore::open(&cfg).unwrap();
                limited.initialize().unwrap();
                let plan = limited
                    .plan_execution_artifact(
                        &fixture.entry.first_writer,
                        &fixture.entry.source_fingerprint,
                        fixture.operation_grant(prepared.retained_allocation_bytes().unwrap()),
                    )
                    .unwrap();
                let calls = encoder.calls.get();
                assert!(
                    limited
                        .put_execution_artifact(plan, &encoder, &fixture.bytes)
                        .is_err()
                );
                assert_eq!(encoder.calls.get(), calls);
            }
            drop(prepared);
            if role == "small" {
                execution_real_reuse_case(&fixture);
            }
        }
    }

    #[test]
    #[ignore = "requires an independently accepted genuine Data carrier capture and serial resource release"]
    fn execution_artifact_profile_rejections_real() {
        let fixture = execution_real_fixture("small");
        let (directory, store, _key) = execution_real_store(&fixture, "execution-real-profile");
        let prepared = execution_real_prepare(&store, &fixture, 0);
        let path = &prepared.object.staged_path;
        let physical_pin = ExecutionRealPin {
            path: path.clone(),
            sha256: prepared.object.file_sha256.clone(),
        };
        let mut physical = execution_real_read(&physical_pin, 32 * 1024 * 1024);
        let manifest = prepared.manifest().clone();
        let retained = prepared.retained_allocation_bytes().unwrap()
            + physical.capacity()
            + execution_manifest_heap(&manifest).unwrap()
            + std::mem::size_of::<WarehouseArtifactManifest>();
        let footer_len_at = physical.len() - 8;
        let footer_len = u32::from_le_bytes(
            physical[footer_len_at..footer_len_at + 4]
                .try_into()
                .unwrap(),
        ) as usize;
        let footer = footer_len_at.checked_sub(footer_len).unwrap();
        assert_eq!(&physical[footer..footer + 3], &[0x15, 0x02, 0x19]);
        let negative_path = directory.path().join("profile-negative.parquet");
        // Each case alters framing of the genuine profile and restores it before
        // the next case. No synthetic positive Parquet or substitute E is produced.
        let cases: &[(&str, usize, &[u8])] = &[
            ("leading magic", 0, b"X"),
            ("trailing magic", physical.len() - 1, b"X"),
            ("oversized footer", footer_len_at, &[0xff, 0xff, 0xff, 0x7f]),
            ("unknown first footer field", footer, &[0x25]),
            ("reordered first footer field", footer, &[0x35]),
            ("duplicate first footer field", footer + 2, &[0x05]),
            ("schema list type", footer + 3, &[0xfd]),
            (
                "oversized schema list",
                footer + 4,
                &[0xfe, 0xff, 0xff, 0xff, 0x0f],
            ),
            (
                "overflow version varint",
                footer + 1,
                &[0xff, 0xff, 0xff, 0xff, 0x7f],
            ),
            ("dictionary first page", 5, &[0x04]),
            ("overflow page body", 7, &[0xff, 0xff, 0xff, 0xff, 0x7f]),
        ];
        for (label, at, replacement) in cases {
            let end = at.checked_add(replacement.len()).unwrap();
            let mut original = [0_u8; 8];
            original[..replacement.len()].copy_from_slice(&physical[*at..end]);
            physical[*at..end].copy_from_slice(replacement);
            execution_real_atomic_fixture(
                &negative_path,
                &[&physical],
                fixture.operation_grant(retained),
            )
            .unwrap();
            EXECUTION_DECODER_ENTRIES.with(|count| count.set(0));
            assert!(
                open_execution_artifact_file(
                    execution_real_open_file(&negative_path),
                    &manifest,
                    fixture.operation_grant(retained)
                )
                .is_err(),
                "{label}"
            );
            assert_eq!(
                EXECUTION_DECODER_ENTRIES.with(Cell::get),
                0,
                "{label} entered generic decoder"
            );
            physical[*at..end].copy_from_slice(&original[..replacement.len()]);
        }
        for keep in [4, footer, physical.len() - 1] {
            execution_real_atomic_fixture(
                &negative_path,
                &[&physical[..keep]],
                fixture.operation_grant(retained),
            )
            .unwrap();
            EXECUTION_DECODER_ENTRIES.with(|count| count.set(0));
            assert!(
                open_execution_artifact_file(
                    execution_real_open_file(&negative_path),
                    &manifest,
                    fixture.operation_grant(retained)
                )
                .is_err()
            );
            assert_eq!(EXECUTION_DECODER_ENTRIES.with(Cell::get), 0);
        }
        execution_real_atomic_fixture(
            &negative_path,
            &[&physical, &[0]],
            fixture.operation_grant(retained),
        )
        .unwrap();
        EXECUTION_DECODER_ENTRIES.with(|count| count.set(0));
        assert!(
            open_execution_artifact_file(
                execution_real_open_file(&negative_path),
                &manifest,
                fixture.operation_grant(retained)
            )
            .is_err()
        );
        assert_eq!(EXECUTION_DECODER_ENTRIES.with(Cell::get), 0);
        // The unchanged genuine file must actually reach and survive the decoder.
        EXECUTION_DECODER_ENTRIES.with(|count| count.set(0));
        let reader = open_execution_artifact_file(
            execution_real_open_file(path),
            &manifest,
            fixture.operation_grant(retained),
        )
        .unwrap();
        assert_eq!(EXECUTION_DECODER_ENTRIES.with(Cell::get), 1);
        execution_real_compare(reader, &fixture.bytes);
        drop(physical);
        drop(manifest);
        execution_real_additional_profile_cases(&fixture, &prepared);
    }

    #[test]
    #[ignore = "requires an independently accepted genuine Data carrier capture and serial resource release"]
    fn execution_artifact_handle_lifetime_real() {
        let fixture = execution_real_fixture("multi_chunk");
        let (directory, store, key) = execution_real_store(&fixture, "execution-real-handle");
        let prepared = execution_real_prepare(&store, &fixture, 0);
        let checkpoint = store
            .save_execution_checkpoint(
                &key,
                None,
                &prepared,
                &[],
                fixture.operation_grant(prepared.retained_allocation_bytes().unwrap()),
            )
            .unwrap();
        let path = prepared.object.final_path.clone();
        let id = prepared.id().clone();
        drop(prepared); // Only the reader's immutable handle should exclude replacement.
        let reader = store
            .open_execution_checkpoint_artifact(
                &checkpoint,
                &id,
                fixture.operation_grant(checkpoint.retained_allocation_bytes().unwrap()),
            )
            .unwrap();
        assert!(reader.retained_allocation_bytes().unwrap() > 0);
        #[cfg(windows)]
        {
            assert!(OpenOptions::new().write(true).open(&path).is_err());
            assert!(fs::remove_file(&path).is_err());
            assert!(fs::rename(&path, directory.path().join("held-move.parquet")).is_err());
        }
        #[cfg(target_os = "linux")]
        {
            fs::remove_file(&path).unwrap();
            assert!(!path.exists());
        }
        execution_real_compare(reader, &fixture.bytes);
        #[cfg(windows)]
        {
            let moved = directory.path().join("after-reader-drop.parquet");
            fs::rename(&path, &moved).unwrap();
            fs::rename(moved, &path).unwrap();
        }
        #[cfg(target_os = "linux")]
        assert!(
            store
                .open_execution_checkpoint_artifact(
                    &checkpoint,
                    &id,
                    fixture.operation_grant(checkpoint.retained_allocation_bytes().unwrap())
                )
                .is_err()
        );
        drop(checkpoint);
        drop(id);
        drop(path);
        drop(store);
        directory.close().unwrap();
    }

    #[test]
    #[ignore = "requires an independently accepted genuine Data carrier capture and serial resource release"]
    fn execution_artifact_checkpoint_reopen_real() {
        let fixture = execution_real_fixture("small");
        let (_directory, store, key) = execution_real_store(&fixture, "execution-real-checkpoint");
        let absent = store
            .execution_checkpoint(&key, fixture.operation_grant(0))
            .unwrap();
        assert!(absent.is_none());
        assert!(matches!(
            store.execution_checkpoint_lease(&key, 0),
            Err(PersistenceError::LimitExceeded(_))
        ));
        assert!(matches!(
            store.execution_checkpoint(&key, 0),
            Err(PersistenceError::LimitExceeded(_))
        ));
        let lease = store
            .execution_checkpoint_lease(&key, fixture.operation_grant(0))
            .unwrap();
        let lease_bytes = lease.retained_allocation_bytes().unwrap();
        assert!(matches!(
            store.execution_checkpoint_lease(&key, fixture.operation_grant(lease_bytes)),
            Err(PersistenceError::WriterBusy)
        ));
        let prepared = execution_real_prepare(&store, &fixture, lease_bytes);
        let owner_bytes = lease_bytes + prepared.retained_allocation_bytes().unwrap();
        // A staged genuine object alone is not a checkpoint or executable resume.
        assert!(
            store
                .execution_checkpoint(&key, fixture.operation_grant(owner_bytes))
                .unwrap()
                .is_none()
        );
        let first = store
            .save_execution_checkpoint(
                &key,
                None,
                &prepared,
                &[],
                fixture.operation_grant(owner_bytes),
            )
            .unwrap();
        let first_bytes = first.retained_allocation_bytes().unwrap();
        let identical = store
            .save_execution_checkpoint(
                &key,
                None,
                &prepared,
                &[],
                fixture.operation_grant(owner_bytes + first_bytes),
            )
            .unwrap();
        assert_eq!(first, identical);
        drop(identical);
        let loaded = store
            .execution_checkpoint(&key, fixture.operation_grant(owner_bytes + first_bytes))
            .unwrap()
            .unwrap();
        assert_eq!(loaded, first);
        drop(loaded);
        EXECUTION_FAIL_BEFORE_HEAD_REPLACEMENT.with(|armed| armed.set(true));
        assert!(
            store
                .save_execution_checkpoint(
                    &key,
                    Some(&first.deterministic_fingerprint),
                    &prepared,
                    &[],
                    fixture.operation_grant(owner_bytes + first_bytes)
                )
                .is_err()
        );
        assert!(!EXECUTION_FAIL_BEFORE_HEAD_REPLACEMENT.with(Cell::get));
        let unchanged = store
            .execution_checkpoint(&key, fixture.operation_grant(owner_bytes + first_bytes))
            .unwrap()
            .unwrap();
        assert_eq!(unchanged, first);
        drop(unchanged);
        let second = store
            .save_execution_checkpoint(
                &key,
                Some(&first.deterministic_fingerprint),
                &prepared,
                &[],
                fixture.operation_grant(owner_bytes + first_bytes),
            )
            .unwrap();
        assert_eq!(second.revision, first.revision + 1);
        let retained = owner_bytes + first_bytes + second.retained_allocation_bytes().unwrap();
        assert!(
            store
                .open_execution_checkpoint_artifact(
                    &first,
                    prepared.id(),
                    fixture.operation_grant(retained)
                )
                .is_err()
        );
        let absent_id = WarehouseArtifactId::from_digest(sha256_digest(&fixture.bytes));
        assert_ne!(&absent_id, prepared.id());
        assert!(matches!(
            store.open_execution_checkpoint_artifact(
                &second,
                &absent_id,
                fixture.operation_grant(retained)
            ),
            Err(PersistenceError::NotFound)
        ));
        let reader = store
            .open_execution_checkpoint_artifact(
                &second,
                prepared.id(),
                fixture.operation_grant(retained),
            )
            .unwrap();
        execution_real_compare(reader, &fixture.bytes);
        drop(lease);
        let new_lease = store
            .execution_checkpoint_lease(&key, fixture.operation_grant(retained - lease_bytes))
            .unwrap();
        drop(new_lease);
        let uninitialized_dir = tempfile::tempdir().unwrap();
        let mut cfg = config(uninitialized_dir.path(), "execution-real-uninitialized");
        cfg.max_artifact_bytes = fixture.bytes.capacity().max(ARTIFACT_CHUNK_BYTES) as u64;
        let uninitialized = FactorWarehouseStore::open(&cfg).unwrap();
        assert!(
            uninitialized
                .execution_checkpoint_lease(&key, fixture.operation_grant(retained))
                .is_err()
        );
        assert!(
            uninitialized
                .execution_checkpoint(&key, fixture.operation_grant(retained))
                .is_err()
        );
        assert!(
            !uninitialized
                .inner
                .canonical_root
                .join("checkpoints")
                .exists()
        );
        drop(first);
        drop(second);
        drop(prepared);
        drop(store);
        drop(uninitialized);
        #[cfg(windows)]
        execution_real_postreplacement_recovery(&fixture);
        #[cfg(target_os = "linux")]
        execution_real_linux_native_gate(&fixture);
    }

    fn execution_real_unsigned(bytes: &[u8], cursor: &mut usize) -> u64 {
        let mut output = 0_u64;
        for index in 0..10 {
            let byte = bytes[*cursor];
            *cursor += 1;
            let low = u64::from(byte & 127);
            assert!(index != 9 || low <= 1);
            output |= low << (7 * index);
            if byte < 128 {
                return output;
            }
        }
        panic!("unchanged genuine footer contains an overflowing varint");
    }

    fn execution_real_patch_unsigned(
        bytes: &mut Vec<u8>,
        value_start: usize,
        value_end: usize,
        value: u64,
    ) {
        let original_footer_len =
            u32::from_le_bytes(bytes[bytes.len() - 8..bytes.len() - 4].try_into().unwrap())
                as usize;
        let mut encoded = [0_u8; 10];
        let mut remaining = value;
        let mut count = 0;
        loop {
            let low = (remaining & 127) as u8;
            remaining >>= 7;
            encoded[count] = low | if remaining == 0 { 0 } else { 128 };
            count += 1;
            if remaining == 0 {
                break;
            }
        }
        bytes.try_reserve_exact(10).unwrap();
        drop(bytes.splice(value_start..value_end, encoded[..count].iter().copied()));
        let updated = original_footer_len
            .checked_sub(value_end - value_start)
            .and_then(|length| length.checked_add(count))
            .unwrap();
        let end = bytes.len();
        bytes[end - 8..end - 4].copy_from_slice(&u32::try_from(updated).unwrap().to_le_bytes());
    }

    fn execution_real_corruption(
        fixture: &ExecutionRealFixture,
        manifest: &WarehouseArtifactManifest,
        physical: &[u8],
        retained: usize,
        label: &str,
        rejected_before_decoder: bool,
        mutate: impl FnOnce(&mut Vec<u8>),
    ) {
        let temporary = tempfile::tempdir().unwrap();
        let path = temporary.path().join("genuine-negative.parquet");
        let mut changed = Vec::new();
        changed.try_reserve_exact(physical.len() + 16).unwrap();
        changed.extend_from_slice(physical);
        mutate(&mut changed);
        let grant = fixture.operation_grant(execution_add(retained, changed.capacity()).unwrap());
        execution_real_atomic_fixture(&path, &[&changed], grant).unwrap();
        EXECUTION_DECODER_ENTRIES.with(|count| count.set(0));
        let result = open_execution_artifact_file(execution_real_open_file(&path), manifest, grant)
            .and_then(|reader| execution_validate_reader(reader, None));
        assert!(result.is_err(), "{label} was accepted");
        assert_eq!(
            EXECUTION_DECODER_ENTRIES.with(Cell::get),
            usize::from(!rejected_before_decoder),
            "{label} reached the wrong validation phase"
        );
    }

    fn execution_real_additional_profile_cases(
        fixture: &ExecutionRealFixture,
        prepared: &PreparedArtifact,
    ) {
        let physical = execution_real_read(
            &ExecutionRealPin {
                path: prepared.object.staged_path.clone(),
                sha256: prepared.object.file_sha256.clone(),
            },
            32 * 1024 * 1024,
        );
        let retained = prepared.retained_allocation_bytes().unwrap() + physical.capacity();
        let end = physical.len();
        let footer_len =
            u32::from_le_bytes(physical[end - 8..end - 4].try_into().unwrap()) as usize;
        let footer_start = end - 8 - footer_len;
        let name = b"format_version";
        let mut marker = vec![0x19, 0x18, name.len() as u8];
        marker.extend_from_slice(name);
        let column_name_at = footer_start
            + physical[footer_start..end - 8]
                .windows(marker.len())
                .position(|window| window == marker)
                .unwrap();
        let codec = column_name_at + marker.len() + 1;
        assert_eq!(&physical[codec - 1..codec + 4], &[0x15, 0, 0x16, 2, 0x16]);
        let mut cursor = codec + 4;
        let span_start = cursor;
        let span = execution_real_unsigned(&physical, &mut cursor);
        let span_end = cursor;
        assert_eq!(physical[cursor], 0x16);
        cursor += 1;
        assert_eq!(execution_real_unsigned(&physical, &mut cursor), span);
        assert_eq!(physical[cursor], 0x26);
        cursor += 1;
        let offset_start = cursor;
        assert_eq!(execution_real_unsigned(&physical, &mut cursor), 8); // Zigzag: byte offset4.
        let offset_end = cursor;
        execution_real_corruption(
            fixture,
            prepared.manifest(),
            &physical,
            retained,
            "compressed codec declaration",
            true,
            |bytes| bytes[codec] = 2,
        );
        execution_real_corruption(
            fixture,
            prepared.manifest(),
            &physical,
            retained,
            "oversized column count",
            true,
            |bytes| execution_real_patch_unsigned(bytes, codec + 2, codec + 3, u64::MAX),
        );
        execution_real_corruption(
            fixture,
            prepared.manifest(),
            &physical,
            retained,
            "unequal declared body sizes",
            true,
            |bytes| execution_real_patch_unsigned(bytes, span_start, span_end, span + 2),
        );
        for (label, offset) in [
            ("offset overlaps header", 3_u64),
            ("gap before first page", 5),
            ("offset reaches footer", footer_start as u64),
            ("offset overflow", i64::MAX as u64),
        ] {
            execution_real_corruption(
                fixture,
                prepared.manifest(),
                &physical,
                retained,
                label,
                true,
                |bytes| {
                    execution_real_patch_unsigned(
                        bytes,
                        offset_start,
                        offset_end,
                        offset.checked_mul(2).unwrap(),
                    )
                },
            );
        }
        execution_real_corruption(
            fixture,
            prepared.manifest(),
            &physical,
            retained,
            "unsupported footer encryption field",
            true,
            |bytes| bytes[end - 9] = 0x8c,
        );
        for (label, text) in [
            (
                "changed source fingerprint",
                prepared.manifest().source_fingerprint.as_bytes(),
            ),
            (
                "changed complete hash",
                prepared.manifest().complete_payload_sha256.as_bytes(),
            ),
        ] {
            let at = physical[..footer_start]
                .windows(text.len())
                .position(|window| window == text)
                .unwrap();
            execution_real_corruption(
                fixture,
                prepared.manifest(),
                &physical,
                retained,
                label,
                false,
                |bytes| bytes[at] = if bytes[at] == b'0' { b'1' } else { b'0' },
            );
        }
        let payload_at = physical[..footer_start]
            .windows(fixture.bytes.len())
            .position(|window| window == fixture.bytes)
            .unwrap();
        execution_real_corruption(
            fixture,
            prepared.manifest(),
            &physical,
            retained,
            "changed canonical content",
            false,
            |bytes| bytes[payload_at] ^= 1,
        );
        // A different created_by is valid Parquet metadata, but outside the closed
        // private profile. IDs and the genuine E remain unchanged. No Arrow/ZSTD
        // construction or fabricated positive market input is needed for collision.
        let creator = EXECUTION_CREATED_BY.as_bytes();
        let creator_at = footer_start
            + physical[footer_start..end - 8]
                .windows(creator.len())
                .position(|window| window == creator)
                .unwrap();
        execution_real_corruption(
            fixture,
            prepared.manifest(),
            &physical,
            retained,
            "same-ID nonprofile creator",
            true,
            |bytes| bytes[creator_at] ^= 1,
        );
        let (_collision_dir, collision, _key) =
            execution_real_store(fixture, "execution-real-profile-collision");
        let plan = collision
            .plan_execution_artifact(
                &fixture.entry.first_writer,
                &fixture.entry.source_fingerprint,
                fixture.operation_grant(retained),
            )
            .unwrap();
        let encoder = ExecutionRealEncoder {
            fixture,
            calls: Cell::new(0),
        };
        let collision_prepared = collision
            .put_execution_artifact(plan, &encoder, &fixture.bytes)
            .unwrap();
        let destination = collision_prepared.object.final_path.clone();
        drop(collision_prepared);
        fs::create_dir_all(destination.parent().unwrap()).unwrap();
        let mut changed = physical;
        changed[creator_at] ^= 1;
        execution_real_atomic_fixture(&destination, &[&changed], fixture.operation_grant(retained))
            .unwrap();
        let before_hash: [u8; 32] = sha256_digest(&changed);
        let plan = collision
            .plan_execution_artifact(
                &fixture.entry.first_writer,
                &fixture.entry.source_fingerprint,
                fixture.operation_grant(retained),
            )
            .unwrap();
        EXECUTION_DECODER_ENTRIES.with(|count| count.set(0));
        assert!(
            collision
                .put_execution_artifact(plan, &encoder, &fixture.bytes)
                .is_err()
        );
        assert_eq!(EXECUTION_DECODER_ENTRIES.with(Cell::get), 0);
        let unchanged = execution_real_read(
            &ExecutionRealPin {
                path: destination,
                sha256: hex_digest(before_hash),
            },
            32 * 1024 * 1024,
        );
        assert_eq!(unchanged, changed);
    }

    fn execution_real_reuse_case(fixture: &ExecutionRealFixture) {
        let (_directory, store, key) = execution_real_store(fixture, "execution-real-first-writer");
        let prepared = execution_real_prepare(&store, fixture, 0);
        let first_bytes = prepared.retained_allocation_bytes().unwrap();
        let head = store
            .save_execution_checkpoint(
                &key,
                None,
                &prepared,
                &[],
                fixture.operation_grant(first_bytes),
            )
            .unwrap();
        let mut later = fixture.entry.first_writer.clone();
        later.attempted_at_micros = later.attempted_at_micros.checked_add(1).unwrap();
        let plan = store
            .plan_execution_artifact(
                &later,
                &fixture.entry.source_fingerprint,
                fixture.operation_grant(first_bytes + head.retained_allocation_bytes().unwrap()),
            )
            .unwrap();
        let encoder = ExecutionRealEncoder {
            fixture,
            calls: Cell::new(0),
        };
        let reused = store
            .put_execution_artifact(plan, &encoder, &fixture.bytes)
            .unwrap();
        assert_eq!(reused.id(), prepared.id());
        assert_eq!(reused.first_writer, fixture.entry.first_writer);
        assert_eq!(reused.object.file_sha256, prepared.object.file_sha256);
        assert_eq!(reused.object.byte_len, prepared.object.byte_len);
    }

    #[cfg(windows)]
    fn execution_real_postreplacement_recovery(fixture: &ExecutionRealFixture) {
        let (_directory, store, key) = execution_real_store(fixture, "execution-real-recovery");
        let prepared = execution_real_prepare(&store, fixture, 0);
        let retained = prepared.retained_allocation_bytes().unwrap();
        windows::execution_fail_after_next_head_replacement();
        assert!(
            store
                .save_execution_checkpoint(
                    &key,
                    None,
                    &prepared,
                    &[],
                    fixture.operation_grant(retained)
                )
                .is_err()
        );
        // A visible head is recovered using the real native path after the injected
        // replacement boundary, without fabricating a completed original call.
        let recovered = store
            .execution_checkpoint(&key, fixture.operation_grant(retained))
            .unwrap()
            .expect("head replacement must have become visible before injected failure");
        assert_eq!(recovered.revision, 1);
        let reader = store
            .open_execution_checkpoint_artifact(
                &recovered,
                prepared.id(),
                fixture.operation_grant(retained + recovered.retained_allocation_bytes().unwrap()),
            )
            .unwrap();
        execution_real_compare(reader, &fixture.bytes);
        let identical = store
            .save_execution_checkpoint(
                &key,
                None,
                &prepared,
                &[],
                fixture.operation_grant(retained + recovered.retained_allocation_bytes().unwrap()),
            )
            .unwrap();
        assert_eq!(identical, recovered);
    }

    #[cfg(target_os = "linux")]
    fn execution_real_linux_native_gate(fixture: &ExecutionRealFixture) {
        use std::os::unix::fs::symlink;
        struct ProbeChild(std::process::Child);
        impl Drop for ProbeChild {
            fn drop(&mut self) {
                if !matches!(self.0.try_wait(), Ok(Some(_))) {
                    let _ = self.0.kill();
                    let _ = self.0.wait();
                }
            }
        }
        fn external_lock(path: &Path) -> std::process::ExitStatus {
            let mut child = ProbeChild(
                Command::new("flock")
                    .args(["-n", "-E", "73"])
                    .arg(path)
                    .arg("true")
                    .spawn()
                    .unwrap(),
            );
            child.0.wait().unwrap()
        }
        let (directory, store, _) = execution_real_store(fixture, "execution-real-native-gate");
        let other = FactorWarehouseStore::open(store.config()).unwrap();
        let _grant = fixture.operation_grant(0);
        let lock_path = store.root_join("locks/writer.lock");
        let alias_directory = tempfile::tempdir().unwrap();
        let alias_path = alias_directory.path().join("writer-alias");
        symlink(&lock_path, &alias_path).unwrap();
        store
            .with_execution_writer_lock(|| {
                assert!(matches!(
                    other.with_execution_writer_lock(|| Ok(())),
                    Err(PersistenceError::WriterBusy)
                ));
                assert!(matches!(
                    other.with_writer_lock(|| Ok(())),
                    Err(PersistenceError::WriterBusy)
                ));
                let alias = File::open(&alias_path).unwrap();
                assert!(matches!(
                    alias.try_lock(),
                    Err(std::fs::TryLockError::WouldBlock)
                ));
                let status = external_lock(&lock_path);
                assert_eq!(status.code(), Some(73));
                Ok(())
            })
            .unwrap();
        let alias = File::open(&alias_path).unwrap();
        alias.try_lock().unwrap();
        drop(alias);
        assert!(external_lock(&lock_path).success());
        other
            .with_writer_lock(|| {
                assert!(matches!(
                    store.with_execution_writer_lock(|| Ok(())),
                    Err(PersistenceError::WriterBusy)
                ));
                Ok(())
            })
            .unwrap();

        let authority_path = store.root_join("locks/distributed-authority.lock");
        let authority = File::open(&authority_path).unwrap();
        authority.try_lock().unwrap();
        assert!(matches!(
            store.with_execution_writer_lock(|| Ok(())),
            Err(PersistenceError::AuthorityBusy)
        ));
        store
            .inner
            .coordinator_authority_state
            .store(1, Ordering::Release);
        let result = store.with_execution_writer_lock(|| Ok(()));
        store
            .inner
            .coordinator_authority_state
            .store(0, Ordering::Release);
        assert!(matches!(result, Err(PersistenceError::AuthorityBusy)));
        store
            .inner
            .coordinator_authority_state
            .store(2, Ordering::Release);
        let result = store.with_execution_writer_lock(|| Ok(()));
        store
            .inner
            .coordinator_authority_state
            .store(0, Ordering::Release);
        result.unwrap();
        drop(authority);

        let generation_temp = store.root_join("heads/.publication-generation.tmp");
        let namespace_temp = store.root_join("heads/.namespace-head.tmp");
        let target = alias_directory.path().join("unchanged-target");
        File::create(&generation_temp).unwrap().sync_all().unwrap();
        File::create(&target).unwrap().sync_all().unwrap();
        symlink(&target, &namespace_temp).unwrap();
        store
            .with_execution_writer_lock(|| {
                assert_eq!(
                    fs::symlink_metadata(&generation_temp).unwrap_err().kind(),
                    io::ErrorKind::NotFound
                );
                assert_eq!(
                    fs::symlink_metadata(&namespace_temp).unwrap_err().kind(),
                    io::ErrorKind::NotFound
                );
                assert!(target.is_file());
                Ok(())
            })
            .unwrap();
        let foreign = store.root_join("heads/foreign-entry");
        File::create(&generation_temp).unwrap().sync_all().unwrap();
        File::create(&foreign).unwrap().sync_all().unwrap();
        let called = Cell::new(false);
        assert!(
            store
                .with_execution_writer_lock(|| {
                    called.set(true);
                    Ok(())
                })
                .is_err()
        );
        assert!(!called.get());
        assert!(foreign.is_file() && generation_temp.is_file());
        fs::remove_file(foreign).unwrap();
        fs::remove_file(generation_temp).unwrap();
        drop(other);
        drop(store);
        directory.close().unwrap();
        alias_directory.close().unwrap();
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn stage1b_execution_production_ro_rejects_mutations_and_reads_readonly_locks() {
        use std::os::unix::fs::PermissionsExt;

        let directory = tempfile::tempdir().unwrap();
        let cfg = config(directory.path(), "stage1b-exec-ro");
        let rw = FactorWarehouseStore::open_research_rw(&cfg).unwrap();
        rw.initialize().unwrap();
        let ro = FactorWarehouseStore::open_production_ro(&cfg).unwrap();

        let key = WarehouseForeignId::parse(hex_digest(sha256_digest(b"exec-ro-key"))).unwrap();
        let ctx = ArtifactWriteContext {
            attempted_at_micros: 42,
            code_git_hash: "stage1b-commit".into(),
        };
        let fp = hex_digest(sha256_digest(b"exec-ro-source"));

        // Defect #1: ProductionRo MUST fail closed with ReadOnlyViolation before checking bounds or touching disk.
        assert!(matches!(
            ro.plan_execution_artifact(&ctx, &fp, 0),
            Err(PersistenceError::ReadOnlyViolation(_))
        ));
        assert!(matches!(
            ro.execution_checkpoint_lease(&key, 0),
            Err(PersistenceError::ReadOnlyViolation(_))
        ));
        // Create a dummy PreparedArtifact via ordinary RW put_artifact so we can verify
        // `save_execution_checkpoint` also rejects ProductionRo unconditionally.
        struct DummyEnc;
        impl CanonicalArtifactEncoder for DummyEnc {
            fn artifact_kind(&self) -> &str {
                "owner-record"
            }
            fn semantic_version(&self) -> &str {
                "owner-record-1"
            }
            fn source_fingerprint(&self) -> &str {
                "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
            }
            fn encode_canonical(&self, sink: &mut dyn Write) -> Result<(), PersistenceError> {
                sink.write_all(b"dummy").map_err(fs_error)
            }
        }
        let dummy_prepared = rw.put_artifact(&DummyEnc, &ctx).unwrap();
        assert!(matches!(
            ro.save_execution_checkpoint(&key, None, &dummy_prepared, &[], 0),
            Err(PersistenceError::ReadOnlyViolation(_))
        ));

        // Defect #2: Chmod all lock files to 0o444 (read-only) and verify ProductionRo
        // `execution_verify_initialized` and `execution_checkpoint` succeed without O_RDWR or sync_all.
        let lock_paths = [
            directory.path().join("locks/writer.lock"),
            directory.path().join("locks/maintenance.lock"),
            directory.path().join("locks/distributed-authority.lock"),
        ];
        struct RestorePerms(Vec<PathBuf>);
        impl Drop for RestorePerms {
            fn drop(&mut self) {
                for p in &self.0 {
                    let _ = fs::set_permissions(p, fs::Permissions::from_mode(0o600));
                }
            }
        }
        let _restore = RestorePerms(lock_paths.to_vec());
        for p in &lock_paths {
            fs::set_permissions(p, fs::Permissions::from_mode(0o444)).unwrap();
        }
        ro.execution_verify_initialized().unwrap();
        assert!(
            ro.execution_checkpoint(&key, 1024 * 1024)
                .unwrap()
                .is_none()
        );
        drop(_restore);

        // Defect #6: Symmetric in-process writer mutex exclusion between ordinary and execution locks.
        let other = FactorWarehouseStore::open_research_rw(&cfg).unwrap();
        rw.with_writer_lock(|| {
            assert!(matches!(
                other.with_execution_writer_lock(|| Ok(())),
                Err(PersistenceError::WriterBusy)
            ));
            Ok(())
        })
        .unwrap();
        rw.with_execution_writer_lock(|| {
            assert!(matches!(
                other.with_writer_lock(|| Ok(())),
                Err(PersistenceError::WriterBusy)
            ));
            assert!(matches!(
                other.with_execution_writer_lock(|| Ok(())),
                Err(PersistenceError::WriterBusy)
            ));
            Ok(())
        })
        .unwrap();
    }
}

#[cfg(test)]
#[cfg(windows)]
mod windows_tests {
    use super::*;
    use crate::fs_adapter::open_lock;
    use crate::fs_adapter::windows::{
        PreparedBinding, execution_open_checkpoint_head_optional, execution_open_file,
    };
    use crate::store::test_config as config;
    use crate::types::WarehousePublicationGeneration;
    use std::fs::OpenOptions;
    use std::process::{Command, Stdio};
    use std::time::{Duration, Instant};

    #[test]
    fn execution_windows_initialized_owners_and_generation_match_existing_record() {
        // Production initialization supplies the real filesystem records. This
        // test constructs no financial payload and claims no compiler result.
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path().join("admitted warehouse λ");
        let store = FactorWarehouseStore::open(&config(&root, "execution-native-owners")).unwrap();
        assert!(matches!(
            store.execution_verify_initialized(),
            Err(PersistenceError::NotFound)
        ));
        assert!(!root.exists());
        store.initialize().unwrap();
        let before = store.read_publication_generation().unwrap();
        store.execution_verify_initialized().unwrap();
        store
            .with_writer_lock(|| store.advance_execution_publication_generation())
            .unwrap();
        let after = store.read_publication_generation().unwrap();
        assert_eq!(after.generation, before.generation + 1);
        assert_eq!(
            after,
            WarehousePublicationGeneration::new(after.generation).unwrap()
        );
        let fresh = FactorWarehouseStore::open(store.config()).unwrap();
        assert!(fresh.inner.windows_root.lock().unwrap().is_none());
        fresh.execution_verify_initialized().unwrap();
        assert!(fresh.inner.windows_root.lock().unwrap().is_none());
    }

    #[test]
    fn execution_windows_file_owner_and_same_handle_readback() {
        let directory = tempfile::tempdir().unwrap();
        let store =
            FactorWarehouseStore::open(&config(directory.path(), "execution-native-file")).unwrap();
        store.initialize().unwrap();
        let path = store.publication_generation_path();
        let genuine = fs::read(&path).unwrap();
        let file = execution_open_file(&path).unwrap();
        let mut actual = vec![0u8; genuine.len()];
        file.execution_read_exact_at(&mut actual, 0).unwrap();
        assert_eq!(actual, genuine);
        let binding = PreparedBinding::open_execution(&path, &file).unwrap();
        assert!(OpenOptions::new().write(true).open(&path).is_err());
        assert!(fs::rename(&path, path.with_extension("held")).is_err());
        drop(file);
        drop(binding);
        let absent_path = directory.path().join("heads").join("not-present.head");
        assert!(
            execution_open_checkpoint_head_optional(&absent_path)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn execution_windows_writer_contends_with_ordinary_and_alias_calls() {
        let directory = tempfile::tempdir().unwrap();
        let store =
            FactorWarehouseStore::open(&config(directory.path(), "execution-writer")).unwrap();
        store.initialize().unwrap();
        let alias_root = PathBuf::from(directory.path().to_string_lossy().to_uppercase());
        let alias = FactorWarehouseStore::open(&config(&alias_root, "execution-writer")).unwrap();
        store
            .with_writer_lock(|| {
                assert!(matches!(
                    alias.with_execution_writer_lock(|| Ok(())),
                    Err(PersistenceError::WriterBusy)
                ));
                Ok(())
            })
            .unwrap();
        let file = store
            .with_execution_writer_lock(|| {
                assert!(matches!(
                    alias.with_writer_lock(|| Ok(())),
                    Err(PersistenceError::WriterBusy)
                ));
                assert!(matches!(
                    alias.with_execution_writer_lock(|| Ok(())),
                    Err(PersistenceError::WriterBusy)
                ));
                execution_open_file(&store.publication_generation_path())
            })
            .unwrap();
        drop(file);
        alias.with_writer_lock(|| Ok(())).unwrap();
        let authority =
            open_lock(&store.root_join("locks/distributed-authority.lock"), false).unwrap();
        authority.try_lock().unwrap();
        assert!(matches!(
            store.with_execution_writer_lock(|| Ok(())),
            Err(PersistenceError::AuthorityBusy)
        ));
        drop(authority);
        store.with_execution_writer_lock(|| Ok(())).unwrap();
    }

    #[test]
    fn execution_windows_streaming_heads_preserves_validation_and_both_cleanups() {
        let directory = tempfile::tempdir().unwrap();
        let store = FactorWarehouseStore::open(&config(directory.path(), "execution-head-cleanup"))
            .unwrap();
        store.initialize().unwrap();
        let source = store.publication_generation_path();
        let first = store.root_join("heads/.publication-generation.tmp");
        let second = store.root_join("heads/.namespace-head.tmp");
        // Crash-temp and negative-name probes copy genuine initializer bytes.
        fs::copy(&source, &first).unwrap();
        fs::copy(&source, &second).unwrap();
        let foreign = store.root_join("heads/foreign-entry");
        fs::copy(&source, &foreign).unwrap();
        assert!(store.with_execution_writer_lock(|| Ok(())).is_err());
        assert!(first.exists() && second.exists());
        fs::remove_file(&foreign).unwrap();
        store.with_execution_writer_lock(|| Ok(())).unwrap();
        assert!(!first.exists() && !second.exists());
        fs::hard_link(&source, &second).unwrap();
        assert!(store.with_execution_writer_lock(|| Ok(())).is_err());
        assert!(second.exists());
        fs::remove_file(&second).unwrap();
        {
            use std::os::windows::ffi::OsStringExt;
            let non_unicode = store
                .root_join("heads")
                .join(std::ffi::OsString::from_wide(&[0xd800]));
            fs::copy(&source, &non_unicode).unwrap();
            assert!(store.with_execution_writer_lock(|| Ok(())).is_err());
            fs::remove_file(non_unicode).unwrap();
        }
        store.execution_verify_initialized().unwrap();
        let marker = store.root_join("distributed-authority-binding-v1");
        fs::copy(&source, &marker).unwrap();
        assert!(matches!(
            store.execution_verify_initialized(),
            Err(PersistenceError::UnsupportedFilesystem(_))
        ));
        fs::remove_file(&marker).unwrap();
        fs::create_dir(&marker).unwrap();
        assert!(matches!(
            store.execution_verify_initialized(),
            Err(PersistenceError::UnsupportedFilesystem(_))
        ));
        fs::remove_dir(&marker).unwrap();
    }

    #[test]
    fn execution_windows_native_gate_cross_process_drop_release() {
        use std::os::windows::process::CommandExt;
        const ROOT: &str = "ALFARS_EXECUTION_WINDOWS_GATE_ROOT";
        const TEST: &str = "legacy::execution_storage::windows_tests::execution_windows_native_gate_cross_process_drop_release";
        if let Some(root) = std::env::var_os(ROOT) {
            let root = PathBuf::from(root);
            let store =
                FactorWarehouseStore::open(&config(&root, "execution-process-gate")).unwrap();
            store.execution_verify_initialized().unwrap();
            store
                .with_execution_writer_lock(|| -> Result<(), PersistenceError> {
                    fs::copy(
                        store.publication_generation_path(),
                        root.join("child-ready"),
                    )
                    .map_err(fs_error)?;
                    loop {
                        std::thread::sleep(Duration::from_millis(100));
                    }
                })
                .unwrap();
            return;
        }
        let directory = tempfile::tempdir().unwrap();
        let store = FactorWarehouseStore::open(&config(directory.path(), "execution-process-gate"))
            .unwrap();
        store.initialize().unwrap();
        struct ChildGuard(Option<std::process::Child>);
        impl Drop for ChildGuard {
            fn drop(&mut self) {
                if let Some(child) = self.0.as_mut() {
                    drop(child.kill());
                    drop(child.wait());
                }
            }
        }
        let mut child = ChildGuard(Some(
            Command::new(std::env::current_exe().unwrap())
                .args([TEST, "--exact", "--test-threads=1"])
                .env(ROOT, directory.path())
                .stdout(Stdio::null())
                .stderr(Stdio::inherit())
                .creation_flags(0x0800_0000)
                .spawn()
                .unwrap(),
        ));
        let deadline = Instant::now() + Duration::from_secs(30);
        while !directory.path().join("child-ready").exists() {
            assert!(
                child.0.as_mut().unwrap().try_wait().unwrap().is_none(),
                "admitted child failed before lock acquisition"
            );
            if Instant::now() > deadline {
                panic!("admitted child did not acquire gate");
            }
            std::thread::sleep(Duration::from_millis(25));
        }
        assert!(matches!(
            store.with_writer_lock(|| Ok(())),
            Err(PersistenceError::WriterBusy)
        ));
        assert!(matches!(
            store.with_execution_writer_lock(|| Ok(())),
            Err(PersistenceError::WriterBusy)
        ));
        child.0.as_mut().unwrap().kill().unwrap();
        child.0.as_mut().unwrap().wait().unwrap();
        child.0 = None;
        let fresh = FactorWarehouseStore::open(store.config()).unwrap();
        assert!(fresh.inner.windows_root.lock().unwrap().is_none());
        fresh.with_execution_writer_lock(|| Ok(())).unwrap();
        fresh.with_writer_lock(|| Ok(())).unwrap();
    }
}
