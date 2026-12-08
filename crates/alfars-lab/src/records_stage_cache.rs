//! Fixed-size dense planes with the existing FactorValueRecord validation.
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use super::{DataError, DatasetRegistry, FactorValueRecord, record_error};
use alfars_contracts::market::missing::MissingReason;

const METADATA_LIMIT: u64 = 32 * 1024 * 1024;
const IO_BYTES: usize = 64 * 1024;

fn error(detail: impl std::fmt::Display) -> DataError {
    record_error(format!("research factor cache: {detail}"))
}

fn restore_allocation(
    metadata: u64,
    plane: u64,
    expected_cells: Option<usize>,
) -> Result<u64, DataError> {
    if metadata > METADATA_LIMIT || !plane.is_multiple_of(10) {
        return Err(error("metadata extent or plane geometry is invalid"));
    }
    let cells = plane / 10;
    if expected_cells.is_some_and(|expected| cells != expected as u64) {
        return Err(error("cached plane differs from current projected axes"));
    }
    metadata
        .checked_mul(64)
        .and_then(|n| n.checked_add(2 * IO_BYTES as u64))
        .and_then(|n| {
            cells
                .checked_mul(
                    4 * (size_of::<Option<f64>>() + size_of::<Option<MissingReason>>()) as u64,
                )
                .and_then(|dense| n.checked_add(dense))
        })
        .ok_or_else(|| error("restore allocation overflow"))
}

impl FactorValueRecord {
    pub(crate) fn stage_cache_allocation(
        path: &Path,
        expected_cells: Option<usize>,
    ) -> Result<u64, DataError> {
        let metadata = std::fs::metadata(path.join("metadata.json"))
            .map_err(error)?
            .len();
        let plane = std::fs::metadata(path.join("plane")).map_err(error)?.len();
        restore_allocation(metadata, plane, expected_cells)
    }

    pub(crate) fn write_stage_cache(&mut self, path: &Path) -> Result<(), DataError> {
        let mut output =
            BufWriter::with_capacity(IO_BYTES, File::create(path.join("plane")).map_err(error)?);
        for (value, reason) in self.panel.values.iter().zip(&self.panel.missing) {
            let code = match reason {
                None => 0,
                Some(MissingReason::Missing) => 1,
                Some(MissingReason::NotTradable) => 2,
                Some(MissingReason::Zero) => 3,
                Some(MissingReason::NotInUniverse) => 4,
            };
            output
                .write_all(&[u8::from(value.is_some()), code])
                .map_err(error)?;
            output
                .write_all(&value.unwrap_or(0.0).to_le_bytes())
                .map_err(error)?;
        }
        output.flush().map_err(error)?;
        output.get_ref().sync_all().map_err(error)?;
        drop(output);
        // Move planes out temporarily; serializing metadata never clones dense data.
        let values = std::mem::take(&mut self.panel.values);
        let missing = std::mem::take(&mut self.panel.missing);
        let result = (|| {
            let bytes = alfars_core::codec::canonical_json::canonical_json_exact_len(self)
                .map_err(error)?;
            if bytes as u64 > METADATA_LIMIT {
                return Err(error("metadata exceeds 32 MiB"));
            }
            let mut file = BufWriter::with_capacity(
                IO_BYTES,
                File::create(path.join("metadata.json")).map_err(error)?,
            );
            serde_json::to_writer(&mut file, self).map_err(error)?;
            file.flush().map_err(error)?;
            if file.get_ref().metadata().map_err(error)?.len() > METADATA_LIMIT {
                return Err(error("encoded metadata exceeds 32 MiB"));
            }
            file.get_ref().sync_all().map_err(error)
        })();
        self.panel.values = values;
        self.panel.missing = missing;
        result
    }

    pub(crate) fn read_stage_cache(
        path: &Path,
        registry: &DatasetRegistry,
        cap: u64,
    ) -> Result<Self, DataError> {
        let file = File::open(path.join("metadata.json")).map_err(error)?;
        let metadata_bytes = file.metadata().map_err(error)?.len();
        let plane_file = File::open(path.join("plane")).map_err(error)?;
        let encoded_plane_bytes = plane_file.metadata().map_err(error)?.len();
        // Recheck the same bound used for dispatch before metadata decoding.
        // The four dense owners include existing lineage-validation clones.
        if restore_allocation(metadata_bytes, encoded_plane_bytes, None)? > cap {
            return Err(error("restored factor exceeds worker grant"));
        }
        let mut record: Self =
            serde_json::from_reader(BufReader::with_capacity(IO_BYTES, file)).map_err(error)?;
        if !record.panel.values.is_empty() || !record.panel.missing.is_empty() {
            return Err(error("metadata contains dense planes"));
        }
        let cells = record
            .panel
            .dates
            .len()
            .checked_mul(record.panel.instruments.len())
            .ok_or_else(|| error("axis overflow"))?;
        let plane_bytes = (cells as u64)
            .checked_mul(10)
            .ok_or_else(|| error("plane overflow"))?;
        if encoded_plane_bytes != plane_bytes {
            return Err(error("incomplete or oversized plane"));
        }
        record
            .panel
            .values
            .try_reserve_exact(cells)
            .map_err(error)?;
        record
            .panel
            .missing
            .try_reserve_exact(cells)
            .map_err(error)?;
        let mut reader = BufReader::with_capacity(IO_BYTES, plane_file);
        for _ in 0..cells {
            let mut bytes = [0u8; 10];
            reader.read_exact(&mut bytes).map_err(error)?;
            let [val_tag, missing_tag, val_bytes @ ..] = bytes;
            let value = f64::from_le_bytes(val_bytes);
            record.panel.values.push(match val_tag {
                0 if value.to_bits() == 0 => None,
                1 if value.is_finite() => Some(value),
                _ => return Err(error("invalid optional value")),
            });
            record.panel.missing.push(match missing_tag {
                0 => None,
                1 => Some(MissingReason::Missing),
                2 => Some(MissingReason::NotTradable),
                3 => Some(MissingReason::Zero),
                4 => Some(MissingReason::NotInUniverse),
                _ => return Err(error("invalid missing reason")),
            });
        }
        // Preserves the original projected axes and exactly-one-lag provenance.
        record.validate_decoded(Some(registry), true)
    }
}
