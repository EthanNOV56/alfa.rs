//! CR-145: original official Shenwan history; only absent primary memberships.
use std::collections::BTreeMap;
use std::io::{Cursor, Read, Write};
use std::path::{Path, PathBuf};

use calamine::{Data, DataType, Reader, Xls};
use chrono::{Datelike, NaiveDateTime, Utc};
use sha2::{Digest, Sha256};

use super::pit_neutral_snapshots::PitSourceIdentity;
use super::universe::UniverseError;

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

pub(super) struct OfficialHistory {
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
        content_fingerprint: format!("{:x}", Sha256::digest(bytes)),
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

fn read_bounded(reader: impl Read) -> Result<Vec<u8>, UniverseError> {
    let mut bytes = Vec::new();
    reader
        .take(MAX_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(error)?;
    if bytes.len() as u64 > MAX_BYTES {
        return Err(error("source exceeds 8 MiB"));
    }
    Ok(bytes)
}

pub(super) fn acquire(root: &Path) -> Result<PathBuf, UniverseError> {
    let previous = observations(root)?;
    if previous.len() >= MAX_OBSERVATIONS {
        return Err(error("source observation limit reached"));
    }
    let client = reqwest::blocking::Client::builder()
        .timeout(std::time::Duration::from_secs(60))
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .map_err(error)?;
    let response = client.get(URL).send().map_err(error)?;
    if !response.status().is_success() {
        return Err(error(format!("download HTTP {}", response.status())));
    }
    let bytes = read_bounded(response)?;
    let observed_at = Utc::now().format(TIME_FORMAT).to_string();
    if previous.last().is_some_and(|v| v.0 >= observed_at) {
        return Err(error("observation clock did not advance"));
    }
    parse(&bytes, observed_at.clone())?;
    let directory = root.join("reference/shenwan");
    std::fs::create_dir_all(&directory).map_err(error)?;
    let mut staging = tempfile::NamedTempFile::new_in(&directory).map_err(error)?;
    staging.write_all(&bytes).map_err(error)?;
    staging.as_file().sync_all().map_err(error)?;
    let destination = directory.join(format!("{observed_at}.xls"));
    staging.persist_noclobber(&destination).map_err(error)?;
    Ok(destination)
}

impl OfficialHistory {
    pub(super) fn load(root: &Path, cutoff: &str) -> Result<Self, UniverseError> {
        let (observed_at, path) = observations(root)?
            .into_iter()
            .rev()
            .find(|(stamp, _)| stamp.as_str() <= cutoff)
            .ok_or_else(|| error("no completed observation visible at the cutoff"))?;
        parse(
            &read_bounded(std::fs::File::open(path).map_err(error)?)?,
            observed_at,
        )
    }

    pub(super) fn entry(
        &self,
        symbol: &str,
        day: i64,
    ) -> Result<(&str, PitSourceIdentity), UniverseError> {
        self.optional_entry(symbol, day)?
            .ok_or_else(|| error(format!("no prior official entry for {symbol}/{day}")))
    }

    pub(super) fn optional_entry(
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "explicit real-source acquisition; requires official HTTPS access"]
    fn data_official_industry_acquire_real() {
        let root = crate::testkit::require_tushare_root("official history acquisition");
        let path = acquire(&root).expect("download genuine official history");
        eprintln!("OFFICIAL_SHENWAN_OBSERVATION={}", path.display());
    }

    #[test]
    fn data_official_industry_parser_real() {
        let root = crate::testkit::require_tushare_root("official history parser");
        let history = OfficialHistory::load(&root, "20261002T000000000000000Z").unwrap();
        assert_eq!(history.entry("688009.SH", 20201231).unwrap().0, "640501");
        assert_eq!(history.entry("603392.SH", 20210730).unwrap().0, "370504");
        assert_eq!(history.entry("603392.SH", 20220729).unwrap().0, "370303");
        assert!(history.entry("688009.SH", 20190707).is_err());
        assert!(history.entry("688009.UNKNOWN", 20201231).is_err());
        let mut output = csv::WriterBuilder::new()
            .delimiter(b'\t')
            .from_path("target/cr145-native-workbook.tsv")
            .unwrap();
        output
            .write_record([
                "symbol",
                "effective",
                "industry",
                "updated",
                "excel_row",
                "effective_timestamp",
            ])
            .unwrap();
        for (symbol, rows) in &history.records {
            for row in rows {
                output
                    .write_record([
                        symbol,
                        &row.effective.to_string(),
                        &row.industry,
                        &row.updated.to_string(),
                        &row.excel_row.to_string(),
                        &row.effective_timestamp.to_string(),
                    ])
                    .unwrap();
            }
        }
        output.flush().unwrap();
        let source = observations(&root).unwrap().pop().unwrap();
        let temporary = tempfile::tempdir().unwrap();
        let folder = temporary.path().join("reference/shenwan");
        std::fs::create_dir_all(&folder).unwrap();
        std::fs::copy(&source.1, folder.join(source.1.file_name().unwrap())).unwrap();
        let previous = (NaiveDateTime::parse_from_str(&source.0, TIME_FORMAT).unwrap()
            - chrono::Duration::nanoseconds(1))
        .format(TIME_FORMAT)
        .to_string();
        assert!(OfficialHistory::load(temporary.path(), &previous).is_err());
        assert!(OfficialHistory::load(temporary.path(), &source.0).is_ok());
        // Corrupt authentic bytes, rather than fabricate market rows.
        let real_bytes = read_bounded(std::fs::File::open(&source.1).unwrap()).unwrap();
        std::fs::write(
            folder.join(source.1.file_name().unwrap()),
            &real_bytes[..128],
        )
        .unwrap();
        assert!(OfficialHistory::load(temporary.path(), &source.0).is_err());
        assert!(parse(&[], source.0.clone()).is_err());
    }
}
