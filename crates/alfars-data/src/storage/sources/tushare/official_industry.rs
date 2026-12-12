//! Original official Shenwan history; only absent primary memberships.
use std::collections::BTreeMap;
use std::io::Cursor;
use std::path::{Path, PathBuf};

use calamine::{Data, DataType, Reader, Xls};
use chrono::{Datelike, NaiveDateTime};

use super::pit_neutral_snapshots::types::PitSourceIdentity;
use super::universe::types::UniverseError;
use crate::Sha256Hasher;

const URL: &str = "https://www.swsresearch.com/swindex/pdf/SwClass2021/StockClassifyUse_stock.xls";
const MAX_BYTES: u64 = 8 * 1024 * 1024;
const MAX_OBSERVATIONS: usize = 1024;
const TIME_FORMAT: &str = "%Y%m%dT%H%M%S%fZ";

fn error(detail: impl std::fmt::Display) -> UniverseError {
    UniverseError::Coverage {
        detail: format!("official Shenwan history: {detail}"),
    }
}

#[derive(Debug)]
struct Entry {
    effective: i64,
    effective_timestamp: NaiveDateTime,
    industry: String,
    updated: NaiveDateTime,
    excel_row: usize,
}

pub(crate) struct OfficialHistory {
    records: BTreeMap<String, Vec<Entry>>,
    observed_at: String,
    content_fingerprint: String,
}

fn code(value: &Data) -> Result<String, UniverseError> {
    let text = match value {
        Data::String(value) => value.clone(),
        Data::Int(value) if *value >= 0 => value.to_string(),
        Data::Float(value) if value.is_finite() && *value >= 0.0 && value.fract() == 0.0 => {
            format!("{value:.0}")
        }
        _ => return Err(error("invalid security/industry code")),
    };
    if text.is_empty() || text.len() > 6 || !text.bytes().all(|c| c.is_ascii_digit()) {
        return Err(error(format!("invalid six-digit code {text:?}")));
    }
    Ok(format!("{text:0>6}"))
}

fn parse(bytes: &[u8], observed_at: String) -> Result<OfficialHistory, UniverseError> {
    if bytes.is_empty() || bytes.len() as u64 > MAX_BYTES {
        return Err(error("XLS exceeds the 8 MiB bound or is empty"));
    }
    let mut workbook = Xls::new(Cursor::new(bytes)).map_err(error)?;
    let sheet_name = workbook
        .sheet_names()
        .into_iter()
        .next()
        .ok_or_else(|| error("missing first worksheet"))?;
    let cells = workbook.worksheet_range(&sheet_name).map_err(error)?;
    if cells.start() != Some((0, 0))
        || cells.width() != 4
        || !(2..=100_001).contains(&cells.height())
    {
        return Err(error(
            "worksheet must have four columns and 1..100,000 records",
        ));
    }
    if !workbook
        .worksheet_formula(&sheet_name)
        .map_err(error)?
        .is_empty()
    {
        return Err(error("formulas are not supported in the source worksheet"));
    }
    let mut rows = cells.rows();
    let header = rows.next().ok_or_else(|| error("absent headers"))?;
    for (cell, expected) in header
        .iter()
        .zip(["股票代码", "计入日期", "行业代码", "更新日期"])
    {
        if cell.get_string() != Some(expected) {
            return Err(error("official worksheet headers differ"));
        }
    }
    let mut records: BTreeMap<String, Vec<Entry>> = BTreeMap::new();
    for (index, row) in rows.enumerate() {
        let entry_date = row[1]
            .get_datetime()
            .and_then(|d| d.as_datetime())
            .ok_or_else(|| error(format!("invalid effective date in row {}", index + 2)))?;
        let updated = row[3]
            .get_datetime()
            .and_then(|d| d.as_datetime())
            .ok_or_else(|| error(format!("invalid update date in row {}", index + 2)))?;
        let effective = i64::from(entry_date.year()) * 10_000
            + i64::from(entry_date.month()) * 100
            + i64::from(entry_date.day());
        records.entry(code(&row[0])?).or_default().push(Entry {
            effective,
            effective_timestamp: entry_date,
            industry: code(&row[2])?,
            updated,
            excel_row: index + 2,
        });
    }
    for entries in records.values_mut() {
        entries.sort_by_key(|row| (row.effective, row.excel_row));
        if entries.windows(2).any(|rows| {
            rows[0].effective == rows[1].effective && rows[0].industry != rows[1].industry
        }) {
            return Err(error("conflicting codes at a security/effective date"));
        }
    }
    Ok(OfficialHistory {
        records,
        observed_at,
        content_fingerprint: Sha256Hasher::digest_hex(bytes),
    })
}

fn observations(root: &Path) -> Result<Vec<(String, PathBuf)>, UniverseError> {
    let directory = root.join("reference/shenwan");
    if !directory.exists() {
        return Ok(Vec::new());
    }
    let mut observations = Vec::new();
    for entry in std::fs::read_dir(directory).map_err(error)? {
        let entry = entry.map_err(error)?;
        let path = entry.path();
        if path.extension().and_then(|v| v.to_str()) != Some("xls") {
            continue;
        }
        if !entry.file_type().map_err(error)?.is_file() {
            return Err(error("completed observation must be a regular file"));
        }
        let stamp = path
            .file_stem()
            .and_then(|v| v.to_str())
            .ok_or_else(|| error("invalid observation filename"))?
            .to_string();
        let parsed = NaiveDateTime::parse_from_str(&stamp, TIME_FORMAT).map_err(error)?;
        if parsed.format(TIME_FORMAT).to_string() != stamp {
            return Err(error("observation timestamp is not canonical"));
        }
        observations.push((stamp, path));
        if observations.len() > MAX_OBSERVATIONS {
            return Err(error("more than 1,024 completed source observations"));
        }
    }
    observations.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(observations)
}

impl OfficialHistory {
    pub(crate) fn load(root: &Path, cutoff: &str) -> Result<Self, UniverseError> {
        let (observed_at, path) = observations(root)?
            .into_iter()
            .rev()
            .find(|(stamp, _)| stamp.as_str() <= cutoff)
            .ok_or_else(|| error("no completed observation visible at the cutoff"))?;
        parse(
            &crate::storage::fs_read::read_regular_nofollow(&path, MAX_BYTES as usize)
                .map_err(error)?,
            observed_at,
        )
    }

    pub(crate) fn entry(
        &self,
        symbol: &str,
        day: i64,
    ) -> Result<(&str, PitSourceIdentity), UniverseError> {
        self.optional_entry(symbol, day)?
            .ok_or_else(|| error(format!("no prior official entry for {symbol}/{day}")))
    }

    pub(crate) fn optional_entry(
        &self,
        symbol: &str,
        day: i64,
    ) -> Result<Option<(&str, PitSourceIdentity)>, UniverseError> {
        let code = symbol
            .strip_suffix(".SH")
            .or_else(|| symbol.strip_suffix(".SZ"))
            .filter(|s| s.len() == 6 && s.bytes().all(|b| b.is_ascii_digit()))
            .ok_or_else(|| error("benchmark symbol must be six digits with .SH/.SZ"))?;
        let Some(records) = self.records.get(code) else {
            return Ok(None);
        };
        let end = records.partition_point(|row| row.effective <= day);
        let Some(row) = end.checked_sub(1).map(|index| &records[index]) else {
            return Ok(None);
        };
        let source = PitSourceIdentity::from_official_history(
            format!(
                "{URL}#row={};symbol={symbol};effective={};recorded_effective={};updated={}",
                row.excel_row, row.effective, row.effective_timestamp, row.updated
            ),
            self.observed_at.clone(),
            self.content_fingerprint.clone(),
        );
        Ok(Some((&row.industry, source)))
    }
}
