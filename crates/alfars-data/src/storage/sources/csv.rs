//! Read-only CSV file source adapter, streaming charset-decoded CSV reader helpers,
//! and raw-batch tick/quote event decoders (L1).

use std::io::{self, Read};
use std::path::Path;

use crate::schema::master::stable_instrument_id;
use crate::schema::types::*;
use alfars_core::time::{DateRange, Timestamp};

use super::parquet_layout::validate_file_layout;

const MAX_CSV_SOURCE_BYTES: usize = 512 * 1024 * 1024;
const STREAM_RAW_BUF_BYTES: usize = 64 * 1024;

/// Configuration for streaming charset-decoded CSV ingestion (L1 reusable helper).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedCsvConfig {
    /// Character encoding label understood by `encoding_rs` (e.g. `"utf-8"`, `"gb18030"`, `"gbk"`).
    pub charset: String,
    /// Single-byte field delimiter (default `b','`).
    pub delimiter: u8,
    /// Whether the first record is a header row.
    pub has_headers: bool,
    /// Allow variable column counts across rows.
    pub flexible: bool,
}

impl Default for DecodedCsvConfig {
    fn default() -> Self {
        Self {
            charset: "utf-8".to_string(),
            delimiter: b',',
            has_headers: true,
            flexible: true,
        }
    }
}

/// Resolve an `encoding_rs` charset label fail-closed.
pub fn resolve_encoding(charset: &str) -> Result<&'static encoding_rs::Encoding, DataError> {
    encoding_rs::Encoding::for_label(charset.trim().as_bytes()).ok_or_else(|| DataError::Contract {
        detail: format!("unsupported CSV charset label {charset:?}"),
    })
}

/// Constant-memory streaming `std::io::Read` adapter decoding an arbitrary `encoding_rs` charset
/// (e.g. `GB18030`, `GBK`, `UTF-8`, `Windows-1252`) into valid UTF-8, stripping any leading BOM.
pub struct CharsetDecodedReader<R: Read> {
    inner: R,
    decoder: encoding_rs::Decoder,
    raw_buf: Vec<u8>,
    raw_pos: usize,
    raw_len: usize,
    eof: bool,
    utf8_buf: Vec<u8>,
    utf8_pos: usize,
    utf8_len: usize,
    strip_bom: bool,
}

impl<R: Read> CharsetDecodedReader<R> {
    /// Create a streaming decoder for `charset` (e.g. `"gb18030"`, `"utf-8"`).
    pub fn new(reader: R, charset: &str) -> Result<Self, DataError> {
        let encoding = resolve_encoding(charset)?;
        Ok(Self::from_encoding(reader, encoding))
    }

    /// Create a streaming decoder from a resolved [`encoding_rs::Encoding`].
    fn from_encoding(reader: R, encoding: &'static encoding_rs::Encoding) -> Self {
        Self {
            inner: reader,
            decoder: encoding.new_decoder(),
            raw_buf: vec![0u8; STREAM_RAW_BUF_BYTES],
            raw_pos: 0,
            raw_len: 0,
            eof: false,
            utf8_buf: vec![0u8; STREAM_RAW_BUF_BYTES * 4],
            utf8_pos: 0,
            utf8_len: 0,
            strip_bom: true,
        }
    }

    fn refill_utf8(&mut self) -> io::Result<()> {
        self.utf8_pos = 0;
        self.utf8_len = 0;
        loop {
            if self.raw_pos >= self.raw_len && !self.eof {
                let n = self.inner.read(&mut self.raw_buf)?;
                self.raw_pos = 0;
                self.raw_len = n;
                if n == 0 {
                    self.eof = true;
                }
            }
            let src = &self.raw_buf[self.raw_pos..self.raw_len];
            let (_res, read, written, _had_errors) =
                self.decoder
                    .decode_to_utf8(src, &mut self.utf8_buf, self.eof);
            self.raw_pos += read;
            self.utf8_len = written;
            if self.strip_bom && self.utf8_len > 0 {
                self.strip_bom = false;
                if self.utf8_buf[..self.utf8_len].starts_with(&[0xEF, 0xBB, 0xBF]) {
                    self.utf8_pos = 3;
                }
            }
            if self.utf8_pos < self.utf8_len || (self.eof && read == 0 && written == 0) {
                return Ok(());
            }
        }
    }
}

impl<R: Read> Read for CharsetDecodedReader<R> {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if out.is_empty() {
            return Ok(0);
        }
        if self.utf8_pos >= self.utf8_len {
            self.refill_utf8()?;
            if self.utf8_pos >= self.utf8_len {
                return Ok(0);
            }
        }
        let avail = self.utf8_len - self.utf8_pos;
        let take = avail.min(out.len());
        out[..take].copy_from_slice(&self.utf8_buf[self.utf8_pos..self.utf8_pos + take]);
        self.utf8_pos += take;
        Ok(take)
    }
}

/// Stream a charset-decoded CSV stream row-by-row with zero full-file buffering and zero
/// `csv`-crate leakage to upper layers (`on_row` receives `(&[String] headers, &[&str] fields)`).
/// Returns the number of data rows processed.
pub fn stream_decoded_csv_reader<R, F>(
    reader: R,
    cfg: &DecodedCsvConfig,
    mut on_row: F,
) -> Result<usize, DataError>
where
    R: Read,
    F: FnMut(&[String], &[&str]) -> Result<(), DataError>,
{
    let decoded = CharsetDecodedReader::new(reader, &cfg.charset)?;
    let mut csv_rdr = csv::ReaderBuilder::new()
        .delimiter(cfg.delimiter)
        .has_headers(cfg.has_headers)
        .flexible(cfg.flexible)
        .from_reader(decoded);

    let headers: Vec<String> = if cfg.has_headers {
        csv_rdr
            .headers()
            .map_err(|e| DataError::Storage {
                stage: "csv_stream".into(),
                reason: format!("failed to read CSV headers: {e}"),
            })?
            .iter()
            .map(|h| h.trim().to_string())
            .collect()
    } else {
        Vec::new()
    };

    let mut record = csv::StringRecord::new();
    let mut count = 0usize;
    loop {
        let has_next = csv_rdr
            .read_record(&mut record)
            .map_err(|e| DataError::Storage {
                stage: "csv_stream".into(),
                reason: format!("failed to parse CSV record at row {count}: {e}"),
            })?;
        if !has_next {
            break;
        }
        let fields: Vec<&str> = record.iter().collect();
        on_row(&headers, &fields)?;
        count += 1;
    }
    Ok(count)
}

/// Stream a regular CSV file at `path` (opened with `O_NOFOLLOW | O_NONBLOCK`) through
/// [`stream_decoded_csv_reader`], decoding `cfg.charset` on the fly in constant memory.
pub fn stream_decoded_csv_file<F>(
    path: &Path,
    cfg: &DecodedCsvConfig,
    on_row: F,
) -> Result<usize, DataError>
where
    F: FnMut(&[String], &[&str]) -> Result<(), DataError>,
{
    let file = crate::storage::fs_read::open_regular_nofollow(path)?;
    stream_decoded_csv_reader(file, cfg, on_row)
}

pub struct CsvFileSource {
    id: SourceId,
    root: String,
    /// cr-057alpha batch 3: rename-increment schema map assembled by the
    /// TOML startup config (empty = no mapping, pre-config behavior).
    schema_map: SourceSchemaMap,
}

impl CsvFileSource {
    pub fn new(id: SourceId, root: impl Into<String>) -> Self {
        Self {
            id,
            root: root.into(),
            schema_map: SourceSchemaMap { entries: vec![] },
        }
    }

    /// Builder: the config-assembled schema map (rename increment +
    /// in-contract passthrough), reported through `capabilities`.
    pub fn with_schema_map(mut self, schema_map: SourceSchemaMap) -> Self {
        self.schema_map = schema_map;
        self
    }
}

impl DataSource for CsvFileSource {
    fn capabilities(&self) -> SourceCapabilities {
        SourceCapabilities {
            source: self.id,
            capabilities: vec![Capability::FileScan],
            schema_map: self.schema_map.clone(),
            derived_fields: vec![],
        }
    }

    fn validate(&self) -> Result<(), DataError> {
        // CSV is a file-based source: the same layout contract applies.
        validate_file_layout(&self.root, self.id)?;
        Ok(())
    }

    fn subscribe(&mut self, _list: &SubscriptionList) -> Result<FeedStream, DataError> {
        Err(DataError::UnsupportedCapability {
            source: self.id,
            capability: Capability::Stream,
        })
    }

    fn pull_batch(
        &mut self,
        _dataset: &DatasetHandle,
        window: Option<DateRange>,
        _cursor: Option<&SyncCursor>,
    ) -> Result<RawBatch, DataError> {
        let mut found: Option<(Timestamp, String)> = None;
        if let Ok(entries) = std::fs::read_dir(&self.root) {
            for day in entries.flatten() {
                if !day.path().is_dir() {
                    continue;
                }
                let date = day.file_name().to_string_lossy().to_string();
                if date.len() < 8 {
                    continue;
                }
                let date_ts = Timestamp::from_civil_utc(
                    date[0..4].parse().unwrap_or(0),
                    date[4..6].parse().unwrap_or(1),
                    date[6..8].parse().unwrap_or(1),
                    0,
                    0,
                    0,
                    0,
                )
                .unwrap_or(Timestamp::from_micros(0));
                if let Some(w) = &window {
                    let Ok(d) = date_ts.date_in(alfars_core::time::MarketTz::Utc) else {
                        continue;
                    };
                    if d < w.start() || d > w.end() {
                        continue;
                    }
                }
                if let Ok(symbols) = std::fs::read_dir(day.path()) {
                    for sym in symbols.flatten() {
                        let csv = sym.path().join("snapshots.csv");
                        if csv.exists() {
                            found = Some((date_ts, csv.to_string_lossy().to_string()));
                            break;
                        }
                    }
                }
                if found.is_some() {
                    break;
                }
            }
        }
        let (at, path) = found.ok_or_else(|| DataError::Transport {
            source: self.id,
            reason: "no csv file under root".to_string(),
        })?;
        let bytes = crate::storage::fs_read::read_regular_nofollow(
            std::path::Path::new(&path),
            MAX_CSV_SOURCE_BYTES,
        )
        .map_err(|e| match e {
            DataError::ResourceLimit { .. } => e,
            other => DataError::Transport {
                source: self.id,
                reason: other.to_string(),
            },
        })?;
        let (text, converted) = match std::str::from_utf8(&bytes) {
            Ok(t) => (t.to_string(), false),
            Err(_) => {
                let (decoded, _, _) = encoding_rs::GBK.decode(&bytes);
                (decoded.into_owned(), true)
            }
        };
        let mut rdr = csv::Reader::from_reader(text.as_bytes());
        let headers: Vec<String> = rdr
            .headers()
            .map_err(|e| DataError::Transport {
                source: self.id,
                reason: e.to_string(),
            })?
            .iter()
            .map(|h| h.to_string())
            .collect();
        let mut rows = Vec::new();
        for record in rdr.records() {
            let record = record.map_err(|e| DataError::Transport {
                source: self.id,
                reason: format!("csv record error (utf8/parse): {e}"),
            })?;
            let mut fields = Vec::new();
            for (i, v) in record.iter().enumerate() {
                if i < 4 || v.is_empty() {
                    continue;
                }
                let name = headers.get(i).cloned().unwrap_or_else(|| format!("col{i}"));
                fields.push((FieldName::new(name), v.to_string()));
            }
            rows.push(RawRow { fields });
        }
        Ok(RawBatch {
            source: self.id,
            rows: RawRows::Text(rows),
            received_at: at,
            encoding_applied: converted,
        })
    }

    fn cursor(&self, _dataset: &DatasetHandle) -> Result<Option<SyncCursor>, DataError> {
        Ok(None)
    }

    fn ack(&mut self, _dataset: &DatasetHandle, _cursor: &SyncCursor) -> Result<(), DataError> {
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// L1-5-D2: RawRows -> FeedEvent::Trade conversion (data-sources A-04).
// ---------------------------------------------------------------------------

pub fn raw_batch_to_trade_events(
    batch: &RawBatch,
    exchange_offset_micros: Option<i64>,
) -> Result<Vec<FeedEvent>, DataError> {
    let RawRows::Typed(rows) = &batch.rows else {
        return Err(DataError::Internal {
            reason: "trade conversion requires typed rows".to_string(),
        });
    };
    let pick = |needle: &str, row: &TypedRawRow| -> Result<(String, f64), DataError> {
        row.values
            .iter()
            .find(|(f, _)| f.as_str().to_lowercase().contains(needle))
            .and_then(|(f, v)| match v {
                TypedValue::Number(n) => Some((f.as_str().to_string(), *n)),
                TypedValue::Integer(i) => Some((f.as_str().to_string(), *i as f64)),
                _ => None,
            })
            .ok_or_else(|| DataError::UnknownReference {
                kind: ReferenceKind::Field,
                key: needle.to_string(),
            })
    };
    let pick_exact_text = |name: &str, row: &TypedRawRow| -> Option<String> {
        row.values
            .iter()
            .find(|(f, _)| f.as_str() == name)
            .and_then(|(_, v)| match v {
                TypedValue::Text(t) => Some(t.clone()),
                _ => None,
            })
    };
    let mut events = Vec::with_capacity(rows.len());
    for row in rows {
        // Event-kind discrimination (cr-051): a mixed batch carries quote
        // rows from the snapshots file — never convert them as trades.
        // Kind-less rows are legacy (cr-050) and process as trades.
        if pick_exact_text("event_kind", row).as_deref() == Some("quote") {
            continue;
        }
        let (_, price) = pick("price", row)?;
        let (_, volume) = pick("volume", row)?;
        let (_, time) = pick("time", row)?;
        // Instrument resolution (DEBT-037/038 G3): the partition `symbol`
        // column (path-derived) or an exact `code` column (daily-mixed
        // instrument column). `trade_code` is a cancel marker and must
        // never resolve the instrument; unresolvable = hard error.
        let code = pick_exact_text("symbol", row)
            .or_else(|| pick_exact_text("code", row))
            .ok_or_else(|| DataError::UnknownReference {
                kind: ReferenceKind::Field,
                key: "symbol/code (instrument)".to_string(),
            })?;
        // Time caliber (cr-050): epoch micros ~1e15 / epoch millis ~1e12 /
        // epoch seconds ~1e9 are self-contained true UTC; smaller values
        // are time-of-day in ms (tick `time_ms`) on the exchange-local
        // wall clock — combine with the partition date, then re-base to
        // true UTC by the declared market offset (A15; metadata channel =
        // market_utc_offset_micros). DEBT-057: night sessions / markets
        // whose sessions cross UTC midnight need the session table.
        let micros = if time >= 1e15 {
            time as u64
        } else if time >= 1e12 {
            (time * 1e3) as u64
        } else if time >= 1e9 {
            (time * 1e6) as u64
        } else {
            let (_, date) = pick("trade_date", row)?;
            let yyyymmdd = date as i64;
            let midnight = Timestamp::from_civil_utc(
                (yyyymmdd / 10000) as i32,
                ((yyyymmdd / 100) % 100) as u8,
                (yyyymmdd % 100) as u8,
                0,
                0,
                0,
                0,
            )
            .ok_or_else(|| DataError::Internal {
                reason: format!("unparseable trade_date {yyyymmdd}"),
            })?;
            let naive = midnight.micros() as i64 + (time * 1e3) as i64;
            (naive - exchange_offset_micros.unwrap_or(0)) as u64
        };
        events.push(FeedEvent::Trade {
            tick: TradeTick {
                instrument: stable_instrument_id(&code),
                price,
                volume,
                at: Timestamp::from_micros(micros),
                direction: DirectionCaliber(0),
                bust: false,
            },
            source: batch.source,
            mark: None,
        });
    }
    Ok(events)
}

/// cr-051: RawRows -> FeedEvent::Quote conversion (ten-level snapshots).
/// Input rows come pre-destructured by pull_batch (`bid_price_1..N` etc.
/// scalar Int64 fields — the split-reassemble channel, spec data-surface
/// §1.3). Zero price = empty level (real-data norm: tail padding, F-12) —
/// skipped; zero price with nonzero volume = still an empty level +
/// downgrade mark; negative price / broken prefix after skip = hard error.
/// Level order is validated after zero-skipping. Time/instrument calibers
/// mirror raw_batch_to_trade_events (N-18).
pub fn raw_batch_to_quote_events(
    batch: &RawBatch,
    exchange_offset_micros: Option<i64>,
) -> Result<Vec<FeedEvent>, DataError> {
    let RawRows::Typed(rows) = &batch.rows else {
        return Err(DataError::Internal {
            reason: "quote conversion requires typed rows".to_string(),
        });
    };
    let pick = |needle: &str, row: &TypedRawRow| -> Result<f64, DataError> {
        row.values
            .iter()
            .find(|(f, _)| f.as_str().to_lowercase().contains(needle))
            .and_then(|(_, v)| match v {
                TypedValue::Number(n) => Some(*n),
                TypedValue::Integer(i) => Some(*i as f64),
                _ => None,
            })
            .ok_or_else(|| DataError::UnknownReference {
                kind: ReferenceKind::Field,
                key: needle.to_string(),
            })
    };
    let exact_int = |name: &str, row: &TypedRawRow| -> Option<i64> {
        row.values
            .iter()
            .find(|(f, _)| f.as_str() == name)
            .and_then(|(_, v)| match v {
                TypedValue::Integer(i) => Some(*i),
                _ => None,
            })
    };
    let exact_text = |name: &str, row: &TypedRawRow| -> Option<String> {
        row.values
            .iter()
            .find(|(f, _)| f.as_str() == name)
            .and_then(|(_, v)| match v {
                TypedValue::Text(t) => Some(t.clone()),
                _ => None,
            })
    };
    // Reassemble one side: present prefix of the destructured list
    // columns (`{side}_prices_{i}` / `{side}_vols_{i}` — natural names =
    // source list column + level index); zero = empty level (skip, count
    // vol anomalies); negative = hard error; prefix must be gap-free
    // after skip.
    let reassemble =
        |side: &str, row: &TypedRawRow| -> Result<(Vec<(i64, i64)>, bool), DataError> {
            let mut levels = Vec::new();
            let mut vol_anomaly = false;
            let mut gap_at: Option<usize> = None;
            for i in 1..=10usize {
                let price = exact_int(&format!("{side}_prices_{i}"), row);
                let vol = exact_int(&format!("{side}_vols_{i}"), row);
                match (price, vol) {
                    (None, None) => {}
                    (Some(_), None) | (None, Some(_)) => {
                        return Err(DataError::UnknownReference {
                            kind: ReferenceKind::Field,
                            key: format!("{side}_prices/vols_{i} pair incomplete"),
                        });
                    }
                    (Some(p), Some(v)) => {
                        if p < 0 {
                            return Err(DataError::Internal {
                                reason: format!("negative {side} price {p} at level {i}"),
                            });
                        }
                        if p == 0 {
                            // Empty level (real-data tail padding, F-12);
                            // nonzero volume on an empty level = anomaly mark,
                            // never a hard error.
                            vol_anomaly |= v != 0;
                            continue;
                        }
                        if gap_at.is_some() {
                            return Err(DataError::Internal {
                                reason: format!("{side} levels gap after zero-skip at level {i}"),
                            });
                        }
                        levels.push((p, v));
                    }
                }
                if price.is_none() && vol.is_none() && gap_at.is_none() && !levels.is_empty() {
                    gap_at = Some(i);
                }
            }
            Ok((levels, vol_anomaly))
        };
    let mut events = Vec::new();
    for row in rows {
        if exact_text("event_kind", row).as_deref() != Some("quote") {
            continue;
        }
        let code = exact_text("symbol", row)
            .or_else(|| exact_text("code", row))
            .ok_or_else(|| DataError::UnknownReference {
                kind: ReferenceKind::Field,
                key: "symbol/code (instrument)".to_string(),
            })?;
        let time = pick("time", row)?;
        let micros = if time >= 1e15 {
            time as u64
        } else if time >= 1e12 {
            (time * 1e3) as u64
        } else if time >= 1e9 {
            (time * 1e6) as u64
        } else {
            let date = pick("trade_date", row)?;
            let yyyymmdd = date as i64;
            let midnight = Timestamp::from_civil_utc(
                (yyyymmdd / 10000) as i32,
                ((yyyymmdd / 100) % 100) as u8,
                (yyyymmdd % 100) as u8,
                0,
                0,
                0,
                0,
            )
            .ok_or_else(|| DataError::Internal {
                reason: format!("unparseable trade_date {yyyymmdd}"),
            })?;
            let naive = midnight.micros() as i64 + (time * 1e3) as i64;
            (naive - exchange_offset_micros.unwrap_or(0)) as u64
        };
        let (bids, bid_anomaly) = reassemble("bid", row)?;
        let (asks, ask_anomaly) = reassemble("ask", row)?;
        // Level order after zero-skip: bids strictly descending, asks
        // strictly ascending (equal adjacent prices = data anomaly).
        let ordered =
            bids.windows(2).all(|w| w[0].0 > w[1].0) && asks.windows(2).all(|w| w[0].0 < w[1].0);
        if !ordered {
            return Err(DataError::Internal {
                reason: "quote levels out of order after zero-skip".to_string(),
            });
        }
        let mark = (bid_anomaly || ask_anomaly).then(|| QualityMark {
            rule: "quote.zero_price_with_volume".to_string(),
            disposition: Disposition::Downgraded,
            missing: None,
            source: batch.source,
            at: Timestamp::from_micros(micros),
        });
        events.push(FeedEvent::Quote {
            snap: QuoteSnap {
                instrument: stable_instrument_id(&code),
                bids,
                asks,
                seq: None,
                prev_close: exact_int("prev_close", row),
                at: Timestamp::from_micros(micros),
            },
            source: batch.source,
            mark,
        });
    }
    Ok(events)
}
