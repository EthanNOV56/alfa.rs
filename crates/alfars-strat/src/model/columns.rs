//! CR-160 process-owned feature staging. These files confer no restart authority.
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

use alfars_persistence::fs::scratch::ScratchDirectory;

use crate::StratError;

pub const FEATURE_BLOCK_ROWS: usize = 4096;
const IO_BYTES: usize = 64 * 1024;
const SCRATCH_PREFIX: &str = "research-columns-";

fn invalid(detail: impl std::fmt::Display) -> StratError {
    StratError::InvalidRequest {
        detail: format!("private feature staging: {detail}"),
    }
}

#[cfg(test)]
#[path = "bounded_real.rs"]
mod tests;

/// Handles, rather than paths supplied by a caller, authorize subsequent reads.
/// Files precede the directory so Windows closes every handle before removal.
pub struct FeatureColumns {
    columns: Vec<Option<File>>,
    orders: Vec<Option<(File, usize)>>,
    directory: ScratchDirectory,
    rows: usize,
    sealed: bool,
}

impl FeatureColumns {
    pub fn new(root: &Path, rows: usize, features: usize) -> Result<Self, StratError> {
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

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn features(&self) -> usize {
        self.columns.len()
    }

    /// Process-owned auxiliary staging shares the same guarded directory and
    /// lifetime as these columns; it never confers restart/import authority.
    pub fn scratch_file(&self) -> Result<File, StratError> {
        self.directory.anonymous_file().map_err(invalid)
    }

    pub fn write_column(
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

    pub fn seal(&mut self) -> Result<(), StratError> {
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

    pub fn read_column(&self, feature: usize) -> Result<Vec<f64>, StratError> {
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
    pub fn gather_column(
        &self,
        feature: usize,
        rows: &[usize],
        mut consume: impl FnMut(usize, f64),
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

    pub fn read_rows(&self, rows: &[usize]) -> Result<Vec<f64>, StratError> {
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
        for feature in 0..self.features() {
            self.gather_column(feature, rows, |row, value| {
                values[row * self.features() + feature] = value;
            })?;
        }
        Ok(values)
    }

    pub fn write_order(&mut self, feature: usize, order: &[u32]) -> Result<(), StratError> {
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

    pub fn read_order(&self, feature: usize) -> Result<Vec<u32>, StratError> {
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

    pub fn validate(&self) -> Result<(), StratError> {
        self.directory.validate().map_err(invalid)
    }
}
