//! Process-owned label/output staging; complete factor/fit caches stay separate.
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};

use super::{LabError, invalid, resource};
use crate::legacy::strat_legacy::feature_columns::FeatureColumns;
use alfars_diag::legacy::factor_evidence::FactorLabelEvidence;

const IO_BYTES: usize = 64 * 1024;

pub(super) struct LabelSpill {
    file: File,
    length: u64,
    cells: usize,
    label: FactorLabelEvidence,
}

impl LabelSpill {
    pub(super) fn new(
        columns: &FeatureColumns,
        mut label: FactorLabelEvidence,
    ) -> Result<Self, LabError> {
        let mut file = columns.scratch_file().map_err(LabError::Strat)?;
        {
            let mut writer = BufWriter::with_capacity(IO_BYTES, &mut file);
            // JSON loses Some(nonfinite) to null; retain every Option tag and
            // f64 bit pattern in this private process-owned representation.
            for value in &label.panel.values {
                writer
                    .write_all(&[u8::from(value.is_some())])
                    .map_err(resource)?;
                writer
                    .write_all(&value.unwrap_or(0.0).to_bits().to_le_bytes())
                    .map_err(resource)?;
            }
            writer.flush().map_err(resource)?;
        }
        let cells = label.panel.values.len();
        let length = cells
            .checked_mul(9)
            .ok_or_else(|| resource("label spill length overflow"))? as u64;
        if file.metadata().map_err(resource)?.len() != length {
            return Err(invalid("incomplete private label spill"));
        }
        drop(std::mem::take(&mut label.panel.values));
        Ok(Self {
            length,
            file,
            cells,
            label,
        })
    }

    // Called after all native fits, under the unchanged public projection
    // allowance. The exact-size allocation avoids decoder capacity growth.
    pub(super) fn restore(mut self) -> Result<FactorLabelEvidence, LabError> {
        if self.file.metadata().map_err(resource)?.len() != self.length {
            return Err(invalid("private label spill length changed"));
        }
        self.file.seek(SeekFrom::Start(0)).map_err(resource)?;
        let mut values = Vec::new();
        values.try_reserve_exact(self.cells).map_err(resource)?;
        let mut reader = BufReader::with_capacity(IO_BYTES, self.file.take(self.length));
        for _ in 0..self.cells {
            let mut bytes = [0u8; 9];
            reader.read_exact(&mut bytes).map_err(resource)?;
            let [tag, val_bytes @ ..] = bytes;
            let bits = u64::from_le_bytes(val_bytes);
            values.push(match tag {
                0 if bits == 0 => None,
                1 => Some(f64::from_bits(bits)),
                _ => return Err(invalid("invalid private label tag")),
            });
        }
        self.label.panel.values = values;
        self.label
            .validate()
            .map_err(|e| invalid(format!("private label spill: {e:?}")))?;
        Ok(self.label)
    }
}

pub(super) struct PredictionSpill {
    writer: BufWriter<File>,
    rows: usize,
}

impl PredictionSpill {
    pub(super) fn new(columns: &FeatureColumns) -> Result<Self, LabError> {
        Ok(Self {
            writer: BufWriter::with_capacity(
                IO_BYTES,
                columns.scratch_file().map_err(LabError::Strat)?,
            ),
            rows: 0,
        })
    }

    pub(super) fn append(&mut self, values: &[f64]) -> Result<(), LabError> {
        for value in values {
            if !value.is_finite() {
                return Err(invalid("nonfinite private prediction"));
            }
            self.writer
                .write_all(&value.to_le_bytes())
                .map_err(resource)?;
        }
        self.rows = self
            .rows
            .checked_add(values.len())
            .ok_or_else(|| resource("prediction spill overflow"))?;
        Ok(())
    }

    pub(super) fn read(
        mut self,
        expected_rows: usize,
        mut consume: impl FnMut(usize, f64),
    ) -> Result<(), LabError> {
        self.writer.flush().map_err(resource)?;
        let bytes = expected_rows
            .checked_mul(8)
            .ok_or_else(|| resource("prediction spill overflow"))?;
        if self.rows != expected_rows
            || self.writer.get_ref().metadata().map_err(resource)?.len() != bytes as u64
        {
            return Err(invalid("private prediction spill shape changed"));
        }
        self.writer.seek(SeekFrom::Start(0)).map_err(resource)?;
        let mut reader =
            BufReader::with_capacity(IO_BYTES, self.writer.into_inner().map_err(resource)?);
        for row in 0..expected_rows {
            let mut bytes = [0; 8];
            reader.read_exact(&mut bytes).map_err(resource)?;
            let value = f64::from_le_bytes(bytes);
            if !value.is_finite() {
                return Err(invalid("nonfinite private prediction spill"));
            }
            consume(row, value);
        }
        Ok(())
    }
}
