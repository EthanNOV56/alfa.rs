//! Clean core PIT snapshot, fetch-lock, and bounded Parquet file-allocation
//! helpers for Tushare-lake readers (promoted from legacy in ADR-024 Stage 1).

use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result as AnyhowResult};
use arrow::record_batch::RecordBatch;
use chrono::{NaiveDateTime, TimeZone, Utc};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use sha2::{Digest, Sha256};

use super::{PitQuery, PitSnapshot};
use crate::DataError;

/// Configuration root path for Tushare PIT snapshot queries.
pub(crate) type PitSnapshotConfig = PathBuf;

fn pit_error(reason: impl Into<String>) -> DataError {
    DataError::Internal {
        reason: reason.into(),
    }
}

fn coverage_error(message: impl Into<String>) -> DataError {
    DataError::Contract {
        detail: format!("factor coverage: {}", message.into()),
    }
}

struct DigestWriter<'a>(&'a mut Sha256);

impl Write for DigestWriter<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0.update(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Format UTC microseconds as compact PIT cutoff (`YYYYMMDDTHHMMSSfffffffffZ`).
pub(crate) fn compact_cutoff(research_cutoff_micros: u64) -> Result<String, DataError> {
    let micros = i64::try_from(research_cutoff_micros)
        .map_err(|_| pit_error("account research cutoff is outside chrono range"))?;
    let instant = Utc
        .timestamp_micros(micros)
        .single()
        .ok_or_else(|| pit_error("account research cutoff is outside chrono range"))?;
    Ok(instant.format("%Y%m%dT%H%M%S%fZ").to_string())
}

/// Parse compact PIT `observed_at` timestamp (`YYYYMMDDTHHMMSSfffffffffZ`) into UTC microseconds.
pub(crate) fn observed_at_micros(observed_at: &str) -> Result<u64, DataError> {
    let parsed = NaiveDateTime::parse_from_str(observed_at, "%Y%m%dT%H%M%S%fZ")
        .map_err(|error| pit_error(format!("invalid PIT observed_at: {error}")))?;
    u64::try_from(parsed.and_utc().timestamp_micros())
        .map_err(|_| pit_error("PIT observed_at is before the supported epoch"))
}

/// Build the PIT snapshot configuration root from a Tushare lake root string.
pub(crate) fn pit_config(root: &str) -> PitSnapshotConfig {
    PathBuf::from(root)
}

fn pit_content_fingerprint(
    logical_path: &str,
    snapshot: &PitSnapshot,
) -> Result<String, DataError> {
    fn update_bytes(hash: &mut Sha256, bytes: &[u8]) -> Result<(), DataError> {
        hash.update(
            u64::try_from(bytes.len())
                .map_err(|_| pit_error("PIT fingerprint field exceeds u64"))?
                .to_be_bytes(),
        );
        hash.update(bytes);
        Ok(())
    }

    let mut hash = Sha256::new();
    hash.update(b"alfars-account-pit-source-v1\0");
    update_bytes(&mut hash, logical_path.as_bytes())?;
    update_bytes(&mut hash, snapshot.observed_at.as_bytes())?;
    hash.update([u8::from(snapshot.is_deleted)]);
    update_bytes(
        &mut hash,
        format!("{:?}", snapshot.batch.schema()).as_bytes(),
    )?;
    {
        let mut writer = arrow::ipc::writer::StreamWriter::try_new(
            DigestWriter(&mut hash),
            snapshot.batch.schema().as_ref(),
        )
        .map_err(|error| pit_error(format!("PIT schema encoding failed: {error}")))?;
        writer
            .write(&snapshot.batch)
            .and_then(|_| writer.finish())
            .map_err(|error| pit_error(format!("PIT content encoding failed: {error}")))?;
    }
    Ok(format!("{:x}", hash.finalize()))
}

/// Execute a required PIT query and return `(batch, (logical@observed_at, fingerprint), observed_micros)`.
pub(crate) fn required_pit_snapshot(
    query: PitQuery,
    root: &Path,
    logical_path: &str,
    allow_observed_empty: bool,
) -> Result<(RecordBatch, (String, String), u64), DataError> {
    let snapshot = query
        .run(root)
        .map_err(|error| pit_error(format!("PIT read {logical_path} failed: {error:#}")))?
        .ok_or_else(|| {
            pit_error(format!(
                "PIT source {logical_path} was not observed by cutoff"
            ))
        })?;
    if snapshot.is_deleted && !allow_observed_empty {
        return Err(pit_error(format!(
            "PIT source {logical_path} is deleted/empty at cutoff"
        )));
    }
    let fingerprint = pit_content_fingerprint(logical_path, &snapshot)?;
    let observed_micros = observed_at_micros(&snapshot.observed_at)?;
    let identity = (
        format!("{logical_path}@{}", snapshot.observed_at),
        fingerprint,
    );
    Ok((snapshot.batch, identity, observed_micros))
}

/// Execute a required full-table PIT query at `cutoff`.
pub(crate) fn full_pit_snapshot(
    table: &str,
    cutoff: &str,
    root: &Path,
) -> Result<(RecordBatch, (String, String), u64), DataError> {
    let logical = format!("{table}/{table}.parquet");
    let query = PitQuery::full(table, cutoff)
        .map_err(|error| pit_error(format!("PIT full query {table} rejected: {error:#}")))?;
    required_pit_snapshot(query, root, &logical, false)
}

/// Checked sum over workspace budget terms.
pub(crate) fn workspace_sum(parts: &[u64]) -> Result<u64, DataError> {
    parts
        .iter()
        .try_fold(0_u64, |sum, n| sum.checked_add(*n))
        .ok_or_else(|| coverage_error("coverage workspace overflow"))
}

/// Admit a minimum workspace requirement against a caller budget grant.
pub(crate) fn workspace_admit(phase: &str, minimum: u64, grant: u64) -> Result<(), DataError> {
    if minimum > grant {
        return Err(DataError::ResourceLimit {
            detail: format!(
                "coverage workspace phase={phase} minimum={minimum} grant={grant} shortfall={}",
                minimum - grant,
            ),
        });
    }
    Ok(())
}

/// Inspect Parquet footer metadata to derive `(row_count, conservative_allocation_bound)`.
pub(crate) fn file_allocation(path: &Path, role: &str, cap: u64) -> Result<(u64, u64), DataError> {
    if !path.is_file() {
        return Ok((0, 0));
    }
    let file = std::fs::File::open(path).map_err(|e| coverage_error(format!("{role}: {e}")))?;
    let reader = ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|e| coverage_error(format!("{role}: {e}")))?;
    let bytes = reader
        .metadata()
        .row_groups()
        .iter()
        .try_fold(0_u64, |sum, group| {
            u64::try_from(group.total_byte_size())
                .ok()
                .and_then(|n| sum.checked_add(n))
        })
        .ok_or_else(|| coverage_error("invalid parquet allocation size"))?;
    let rows = u64::try_from(reader.metadata().file_metadata().num_rows())
        .map_err(|_| coverage_error("negative parquet rows"))?;
    let bound = bytes
        .checked_mul(24)
        .and_then(|n| rows.checked_mul(4096).and_then(|r| n.checked_add(r)))
        .and_then(|n| n.checked_add(1024 * 1024))
        .ok_or_else(|| coverage_error("parquet allocation overflow"))?;
    if bound > cap {
        return Err(DataError::ResourceLimit {
            detail: format!("factor coverage {role} needs {bound} bytes; grant {cap}"),
        });
    }
    Ok((rows, bound))
}

/// Stream-hash the exact file bytes (including absent partitions) while checking its decode bound.
pub(crate) fn inspect_file(
    path: &Path,
    role: &str,
    digest: &mut Sha256,
    cap: u64,
) -> Result<u64, DataError> {
    digest.update((role.len() as u64).to_le_bytes());
    digest.update(role.as_bytes());
    if !path.is_file() {
        digest.update([0]);
        return Ok(0);
    }
    digest.update([1]);
    let (_, bound) = file_allocation(path, role, cap)?;
    let mut file = std::fs::File::open(path).map_err(|e| coverage_error(e.to_string()))?;
    digest.update(
        file.metadata()
            .map_err(|e| coverage_error(e.to_string()))?
            .len()
            .to_le_bytes(),
    );
    let mut buffer = [0_u8; 65536];
    loop {
        let n = file
            .read(&mut buffer)
            .map_err(|e| coverage_error(e.to_string()))?;
        if n == 0 {
            break;
        }
        digest.update(&buffer[..n]);
    }
    Ok(bound)
}

/// Non-blocking exclusive run lock (`_fetch.lock`) fencing concurrent Tushare lake reads
/// against mutating fetch/migration jobs.
pub struct FetchLock {
    file: std::fs::File,
    root: PathBuf,
}

impl FetchLock {
    pub fn retained_allocation_bytes(&self) -> AnyhowResult<usize> {
        std::mem::size_of::<Self>()
            .checked_add(self.root.capacity())
            .ok_or_else(|| anyhow::anyhow!("source lease retained allocation overflow"))
    }

    pub fn acquire(save_dir: &Path) -> AnyhowResult<FetchLock> {
        Self::acquire_file(save_dir, "_fetch.lock")
    }

    fn acquire_file(save_dir: &Path, name: &str) -> AnyhowResult<FetchLock> {
        std::fs::create_dir_all(save_dir)
            .with_context(|| format!("cannot create save dir {}", save_dir.display()))?;
        let path = save_dir.join(name);
        let file = std::fs::File::create(&path)
            .with_context(|| format!("cannot open lock file {}", path.display()))?;
        file.try_lock().map_err(|_| {
            anyhow::anyhow!(
                "another fetch/migrate process holds {}; exiting",
                path.display()
            )
        })?;
        let root = match std::fs::canonicalize(save_dir) {
            Ok(root) => root,
            Err(err) => {
                let _ = file.unlock();
                return Err(err.into());
            }
        };
        Ok(FetchLock { file, root })
    }

    pub fn ensure_root(&self, root: &Path) -> AnyhowResult<()> {
        anyhow::ensure!(
            std::fs::canonicalize(root)? == self.root,
            "source lease belongs to another root"
        );
        Ok(())
    }
}

impl Drop for FetchLock {
    fn drop(&mut self) {
        let _ = self.file.unlock();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fetch_lock_mutual_exclusion() {
        let dir = tempfile::tempdir().unwrap();
        let a = FetchLock::acquire(dir.path()).unwrap();
        let b = FetchLock::acquire(dir.path());
        assert!(b.is_err());
        a.ensure_root(dir.path()).unwrap();
        drop(a);
        assert!(FetchLock::acquire(dir.path()).is_ok());
    }
}
