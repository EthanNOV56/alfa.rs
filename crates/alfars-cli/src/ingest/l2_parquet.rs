//! Thin schema-driven L2 CSV -> standard Apache Parquet v2 RowGroup-per-key ingestion (L4).
//!
//! Strictly adheres to workspace architecture boundaries:
//! - Zero direct L2 (`alfars-expr`) dependencies: stores raw/resampled L2 bar state
//!   (`symbol`, `bar_ts_ms`, `session_id`, `mid`, `last`, `bid_p_1..L`, `bid_v_1..L`,
//!   `ask_p_1..L`, `ask_v_1..L`, `trade_vol`, `trade_notional`, `buy_vol`, `sell_vol`).
//!   OFI / MLOFI / TI factor math belongs strictly in L2 `alfars-expr::kernels::lob_ofi`.
//! - Zero vendor/exchange hardcoding in L0–L3: arbitrary charset, bar interval, session
//!   segments, and depth `L >= 1` are declared via TOML [`L2CsvIngestSchema`] (optional
//!   `--preset <name>` lives strictly in this L4 CLI module).
//! - Streams charset-decoded CSV through `alfars-data::storage::sources::csv` and writes
//!   atomic standard Parquet v2 RowGroup-per-key files (`PARQUET_2_0` + `BYTE_STREAM_SPLIT`
//!   + `DELTA_BINARY_PACKED` + `ZSTD`) via `alfars-data::storage::parquet_rg`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use alfars_contracts::{IntradayBarAxis, SessionSegment};
use alfars_data::panel::intraday_panel::{META_BAR_INTERVAL_MS, META_SESSION_SEGMENTS};
use alfars_data::storage::parquet_rg::{
    KeyedParquetRowGroupWriter, ParquetRowGroupWriterConfig, inspect_parquet_row_group_keys,
};
use alfars_data::storage::sources::csv::{DecodedCsvConfig, stream_decoded_csv_file};
use anyhow::{Context, Result, bail};
use arrow::array::{Float64Array, StringArray, UInt16Array, UInt32Array};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use arrow::record_batch::RecordBatch;
use serde::{Deserialize, Serialize};

fn default_charset() -> String {
    "utf-8".to_string()
}

fn default_delimiter() -> char {
    ','
}

fn default_price_scale() -> f64 {
    1.0
}

fn default_volume_scale() -> f64 {
    1.0
}

fn default_zstd_level() -> i32 {
    3
}

/// Timestamp parsing format for L2 CSV rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum L2TimestampFormat {
    /// Milliseconds since midnight (e.g. `34200000` for `09:30:00.000`).
    MillisSinceMidnight,
    /// Packed `HHMMSSmmm` integer (e.g. `93000000` or `145957000`).
    HhmmssMillis,
    /// Human-readable `"HH:MM:SS"`, `"HH:MM:SS.mmm"`, or `"YYYY-MM-DD HH:MM:SS(.mmm)"`.
    HmsString,
}

/// Declarative column mapping for snapshot CSV files.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct L2SnapshotColumnMap {
    pub time_col: String,
    #[serde(default)]
    pub symbol_col: Option<String>,
    #[serde(default)]
    pub last_col: Option<String>,
    #[serde(default)]
    pub trade_vol_col: Option<String>,
    #[serde(default)]
    pub trade_vol_is_cumulative: bool,
    #[serde(default)]
    pub trade_notional_col: Option<String>,
    #[serde(default)]
    pub trade_notional_is_cumulative: bool,
    pub bid_price_cols: Vec<String>,
    pub bid_vol_cols: Vec<String>,
    pub ask_price_cols: Vec<String>,
    pub ask_vol_cols: Vec<String>,
}

/// Optional declarative column mapping for trade/tick CSV files alongside snapshots.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct L2TradeColumnMap {
    pub time_col: String,
    pub price_col: String,
    pub qty_col: String,
    #[serde(default)]
    pub side_col: Option<String>,
    #[serde(default)]
    pub buy_values: Vec<String>,
    #[serde(default)]
    pub sell_values: Vec<String>,
}

/// Declarative TOML schema driving `alfars ingest-l2-parquet`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct L2CsvIngestSchema {
    #[serde(default = "default_charset")]
    pub charset: String,
    #[serde(default = "default_delimiter")]
    pub delimiter: char,
    pub bar_interval_ms: u32,
    pub segments: Vec<SessionSegment>,
    pub n_levels: usize,
    #[serde(default = "default_price_scale")]
    pub price_scale: f64,
    #[serde(default = "default_volume_scale")]
    pub volume_scale: f64,
    pub timestamp_format: L2TimestampFormat,
    /// Snapshot file name inside per-symbol subdirectories (e.g. `"snapshots.csv"`) or
    /// `"*.csv"` when flat `<symbol>.csv` files live directly under `input_dir`.
    pub snapshot_file_pattern: String,
    #[serde(default)]
    pub trade_file_pattern: Option<String>,
    pub snapshot_columns: L2SnapshotColumnMap,
    #[serde(default)]
    pub trade_columns: Option<L2TradeColumnMap>,
    #[serde(default = "default_zstd_level")]
    pub zstd_level: i32,
}

impl L2CsvIngestSchema {
    /// Load and validate an [`L2CsvIngestSchema`] from a TOML file on disk.
    pub fn from_toml_file(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read L2 ingest schema {}", path.display()))?;
        let schema: Self = toml::from_str(&raw)
            .with_context(|| format!("failed to parse TOML L2 ingest schema {}", path.display()))?;
        schema.validate()?;
        Ok(schema)
    }

    /// Validate schema consistency fail-closed and return its canonical [`IntradayBarAxis`].
    pub fn validate(&self) -> Result<IntradayBarAxis> {
        if !self.delimiter.is_ascii() {
            bail!("L2CsvIngestSchema.delimiter must be a single ASCII byte");
        }
        if self.n_levels == 0 {
            bail!("L2CsvIngestSchema.n_levels must be >= 1");
        }
        if !self.price_scale.is_finite() || self.price_scale <= 0.0 {
            bail!(
                "L2CsvIngestSchema.price_scale must be finite > 0 (got {})",
                self.price_scale
            );
        }
        if !self.volume_scale.is_finite() || self.volume_scale <= 0.0 {
            bail!(
                "L2CsvIngestSchema.volume_scale must be finite > 0 (got {})",
                self.volume_scale
            );
        }
        let sc = &self.snapshot_columns;
        if sc.time_col.trim().is_empty() {
            bail!("L2CsvIngestSchema.snapshot_columns.time_col must be non-empty");
        }
        if sc.bid_price_cols.len() != self.n_levels
            || sc.bid_vol_cols.len() != self.n_levels
            || sc.ask_price_cols.len() != self.n_levels
            || sc.ask_vol_cols.len() != self.n_levels
        {
            bail!(
                "L2CsvIngestSchema depth columns must all have length n_levels ({})",
                self.n_levels
            );
        }
        let axis = IntradayBarAxis::from_segments(self.bar_interval_ms, self.segments.clone())
            .map_err(|e| anyhow::anyhow!("invalid L2CsvIngestSchema axis: {e}"))?;
        Ok(axis)
    }
}

/// Optional CLI-only preset helper (strictly isolated to L4 `alfars-cli`).
pub fn builtin_preset_schema(name: &str) -> Result<L2CsvIngestSchema> {
    match name.trim().to_ascii_lowercase().as_str() {
        "generic_utf8_l5" => {
            let s0 = SessionSegment::new(0, 34_200_000, 41_400_000)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            let s1 = SessionSegment::new(1, 46_800_000, 54_000_000)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            Ok(L2CsvIngestSchema {
                charset: "utf-8".to_string(),
                delimiter: ',',
                bar_interval_ms: 3_000,
                segments: vec![s0, s1],
                n_levels: 5,
                price_scale: 1.0,
                volume_scale: 1.0,
                timestamp_format: L2TimestampFormat::MillisSinceMidnight,
                snapshot_file_pattern: "*.csv".to_string(),
                trade_file_pattern: None,
                snapshot_columns: L2SnapshotColumnMap {
                    time_col: "time_ms".to_string(),
                    symbol_col: None,
                    last_col: Some("last".to_string()),
                    trade_vol_col: Some("trade_vol".to_string()),
                    trade_vol_is_cumulative: false,
                    trade_notional_col: Some("trade_notional".to_string()),
                    trade_notional_is_cumulative: false,
                    bid_price_cols: (1..=5).map(|i| format!("bid_p_{i}")).collect(),
                    bid_vol_cols: (1..=5).map(|i| format!("bid_v_{i}")).collect(),
                    ask_price_cols: (1..=5).map(|i| format!("ask_p_{i}")).collect(),
                    ask_vol_cols: (1..=5).map(|i| format!("ask_v_{i}")).collect(),
                },
                trade_columns: None,
                zstd_level: 3,
            })
        }
        other => bail!(
            "unknown L2 ingest preset {other:?} (available: 'generic_utf8_l5'; or pass --schema PATH)"
        ),
    }
}

/// Summary returned by [`ingest_l2_dir_to_parquet`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct L2IngestReport {
    pub output_path: PathBuf,
    pub symbols_written: usize,
    pub rows_written: usize,
    pub skipped_existing: bool,
}

fn parse_timestamp_ms(raw: &str, fmt: L2TimestampFormat) -> Option<u32> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    match fmt {
        L2TimestampFormat::MillisSinceMidnight => {
            let v = trimmed.parse::<u64>().ok()?;
            (v < 86_400_000).then_some(v as u32)
        }
        L2TimestampFormat::HhmmssMillis => {
            let v = trimmed.parse::<u64>().ok()?;
            let ms = v % 1_000;
            let hms = v / 1_000;
            let s = hms % 100;
            let m = (hms / 100) % 100;
            let h = hms / 10_000;
            if h < 24 && m < 60 && s < 60 {
                Some(((h * 3600 + m * 60 + s) * 1_000 + ms) as u32)
            } else {
                None
            }
        }
        L2TimestampFormat::HmsString => {
            let time_part = trimmed
                .rsplit_once(' ')
                .or_else(|| trimmed.rsplit_once('T'))
                .map_or(trimmed, |(_, t)| t);
            let (hms, frac_ms) = match time_part.split_once('.') {
                Some((core, frac)) => {
                    let digits: String = frac.chars().take_while(|c| c.is_ascii_digit()).collect();
                    let ms = match digits.len() {
                        0 => 0u32,
                        1 => digits.parse::<u32>().ok()? * 100,
                        2 => digits.parse::<u32>().ok()? * 10,
                        _ => digits[..3].parse::<u32>().ok()?,
                    };
                    (core, ms)
                }
                None => (time_part, 0u32),
            };
            let mut parts = hms.split(':');
            let h = parts.next()?.parse::<u32>().ok()?;
            let m = parts.next()?.parse::<u32>().ok()?;
            let s = parts.next().unwrap_or("0").parse::<u32>().ok()?;
            if h < 24 && m < 60 && s < 60 {
                Some((h * 3600 + m * 60 + s) * 1_000 + frac_ms)
            } else {
                None
            }
        }
    }
}

fn parse_scaled_f64(raw: Option<&str>, scale: f64) -> f64 {
    raw.map(str::trim)
        .filter(|s| !s.is_empty())
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|v| v.is_finite())
        .map_or(0.0, |v| v * scale)
}

fn build_l2_parquet_schema(n_levels: usize, has_trade_sides: bool) -> SchemaRef {
    let mut fields = vec![
        Field::new("symbol", DataType::Utf8, false),
        Field::new("bar_ts_ms", DataType::UInt32, false),
        Field::new("session_id", DataType::UInt16, false),
        Field::new("mid", DataType::Float64, false),
        Field::new("last", DataType::Float64, false),
    ];
    for lv in 1..=n_levels {
        fields.push(Field::new(format!("bid_p_{lv}"), DataType::Float64, false));
        fields.push(Field::new(format!("bid_v_{lv}"), DataType::Float64, false));
        fields.push(Field::new(format!("ask_p_{lv}"), DataType::Float64, false));
        fields.push(Field::new(format!("ask_v_{lv}"), DataType::Float64, false));
    }
    fields.push(Field::new("trade_vol", DataType::Float64, false));
    fields.push(Field::new("trade_notional", DataType::Float64, false));
    if has_trade_sides {
        fields.push(Field::new("buy_vol", DataType::Float64, false));
        fields.push(Field::new("sell_vol", DataType::Float64, false));
    }
    Arc::new(Schema::new(fields))
}

/// Discover sorted `(symbol, snapshot_csv_path, optional_trade_csv_path)` inputs under `input_dir`.
fn discover_symbol_inputs(
    input_dir: &Path,
    schema: &L2CsvIngestSchema,
) -> Result<Vec<(String, PathBuf, Option<PathBuf>)>> {
    if !input_dir.is_dir() {
        bail!(
            "L2 ingest input directory does not exist: {}",
            input_dir.display()
        );
    }
    let mut out: Vec<(String, PathBuf, Option<PathBuf>)> = Vec::new();
    let flat_glob = schema.snapshot_file_pattern.trim() == "*.csv";

    for entry in std::fs::read_dir(input_dir)
        .with_context(|| format!("failed to list {}", input_dir.display()))?
    {
        let entry = entry?;
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().to_string();
        if name.starts_with('.') {
            continue;
        }
        if flat_glob {
            if path.is_file()
                && let Some(stem) = name
                    .strip_suffix(".csv")
                    .or_else(|| name.strip_suffix(".CSV"))
            {
                out.push((stem.to_string(), path, None));
            }
        } else if path.is_dir() {
            let snap_path = path.join(&schema.snapshot_file_pattern);
            if snap_path.is_file() {
                let trade_path = schema
                    .trade_file_pattern
                    .as_deref()
                    .map(|p| path.join(p))
                    .filter(|p| p.is_file());
                out.push((name, snap_path, trade_path));
            }
        }
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(out)
}

fn map_ts_to_bar(
    ts_ms: u32,
    axis: &IntradayBarAxis,
    seg_ranges: &[(u16, usize, usize)],
) -> Option<usize> {
    for (s_idx, seg) in axis.segments.iter().enumerate() {
        if seg.contains_ms(ts_ms) {
            let (_, bar_lo, bar_hi) = seg_ranges[s_idx];
            let n_s = bar_hi.saturating_sub(bar_lo);
            if n_s == 0 {
                return None;
            }
            let local = ((ts_ms.saturating_sub(seg.start_ms)) / axis.bar_interval_ms) as usize;
            return Some(bar_lo + local.min(n_s - 1));
        }
    }
    None
}

struct SymbolBarState {
    n_bars: usize,
    n_levels: usize,
    bid_p: Vec<f64>,
    bid_v: Vec<f64>,
    ask_p: Vec<f64>,
    ask_v: Vec<f64>,
    mid: Vec<f64>,
    last: Vec<f64>,
    trade_vol: Vec<f64>,
    trade_notional: Vec<f64>,
    buy_vol: Vec<f64>,
    sell_vol: Vec<f64>,
    populated: Vec<bool>,
}

impl SymbolBarState {
    fn new(n_bars: usize, n_levels: usize) -> Self {
        Self {
            n_bars,
            n_levels,
            bid_p: vec![0.0; n_bars * n_levels],
            bid_v: vec![0.0; n_bars * n_levels],
            ask_p: vec![0.0; n_bars * n_levels],
            ask_v: vec![0.0; n_bars * n_levels],
            mid: vec![0.0; n_bars],
            last: vec![0.0; n_bars],
            trade_vol: vec![0.0; n_bars],
            trade_notional: vec![0.0; n_bars],
            buy_vol: vec![0.0; n_bars],
            sell_vol: vec![0.0; n_bars],
            populated: vec![false; n_bars],
        }
    }

    /// Forward-fill then back-fill book state strictly within each session segment (never
    /// crossing lunch breaks or session boundaries). Flow volumes remain 0 on empty bars.
    fn fill_empty_bars_intra_session(&mut self, seg_ranges: &[(u16, usize, usize)]) {
        let l = self.n_levels;
        for &(_, lo, hi) in seg_ranges {
            let mut last_pop: Option<usize> = None;
            for b in lo..hi {
                if self.populated[b] {
                    last_pop = Some(b);
                } else if let Some(prev) = last_pop {
                    self.copy_book_state(prev, b, l);
                }
            }
            let mut next_pop: Option<usize> = None;
            for b in (lo..hi).rev() {
                if self.populated[b] {
                    next_pop = Some(b);
                } else if !self.populated[b]
                    && self.mid[b] == 0.0
                    && let Some(next) = next_pop
                {
                    self.copy_book_state(next, b, l);
                }
            }
        }
    }

    fn copy_book_state(&mut self, src: usize, dst: usize, l: usize) {
        self.mid[dst] = self.mid[src];
        self.last[dst] = self.last[src];
        for lv in 0..l {
            self.bid_p[dst * l + lv] = self.bid_p[src * l + lv];
            self.bid_v[dst * l + lv] = self.bid_v[src * l + lv];
            self.ask_p[dst * l + lv] = self.ask_p[src * l + lv];
            self.ask_v[dst * l + lv] = self.ask_v[src * l + lv];
        }
    }

    fn to_record_batch(
        &self,
        symbol: &str,
        axis: &IntradayBarAxis,
        schema: &SchemaRef,
        has_trade_sides: bool,
    ) -> Result<RecordBatch> {
        let n = self.n_bars;
        let l = self.n_levels;
        let mut arrays: Vec<Arc<dyn arrow::array::Array>> =
            Vec::with_capacity(schema.fields().len());
        arrays.push(Arc::new(StringArray::from(vec![symbol; n])));
        arrays.push(Arc::new(UInt32Array::from(axis.bar_ts_ms.clone())));
        arrays.push(Arc::new(UInt16Array::from(axis.session_ids.clone())));
        arrays.push(Arc::new(Float64Array::from(self.mid.clone())));
        arrays.push(Arc::new(Float64Array::from(self.last.clone())));
        for lv in 0..l {
            let bp: Vec<f64> = (0..n).map(|b| self.bid_p[b * l + lv]).collect();
            let bv: Vec<f64> = (0..n).map(|b| self.bid_v[b * l + lv]).collect();
            let ap: Vec<f64> = (0..n).map(|b| self.ask_p[b * l + lv]).collect();
            let av: Vec<f64> = (0..n).map(|b| self.ask_v[b * l + lv]).collect();
            arrays.push(Arc::new(Float64Array::from(bp)));
            arrays.push(Arc::new(Float64Array::from(bv)));
            arrays.push(Arc::new(Float64Array::from(ap)));
            arrays.push(Arc::new(Float64Array::from(av)));
        }
        arrays.push(Arc::new(Float64Array::from(self.trade_vol.clone())));
        arrays.push(Arc::new(Float64Array::from(self.trade_notional.clone())));
        if has_trade_sides {
            arrays.push(Arc::new(Float64Array::from(self.buy_vol.clone())));
            arrays.push(Arc::new(Float64Array::from(self.sell_vol.clone())));
        }
        RecordBatch::try_new(Arc::clone(schema), arrays)
            .context("failed to assemble L2 RecordBatch")
    }
}

fn build_symbol_bars(
    snap_path: &Path,
    trade_path: Option<&Path>,
    axis: &IntradayBarAxis,
    seg_ranges: &[(u16, usize, usize)],
    schema: &L2CsvIngestSchema,
) -> Result<SymbolBarState> {
    let csv_cfg = DecodedCsvConfig {
        charset: schema.charset.clone(),
        delimiter: schema.delimiter as u8,
        has_headers: true,
        flexible: true,
    };
    let sc = &schema.snapshot_columns;
    let l = schema.n_levels;
    let mut state = SymbolBarState::new(axis.n_bars(), l);

    let mut header_idx: Option<HashMap<String, usize>> = None;
    let mut prev_cum_vol: Option<f64> = None;
    let mut prev_cum_notional: Option<f64> = None;

    stream_decoded_csv_file(snap_path, &csv_cfg, |headers, fields| {
        let idx_map = header_idx.get_or_insert_with(|| {
            headers
                .iter()
                .enumerate()
                .map(|(i, h)| (h.clone(), i))
                .collect()
        });
        let get_col = |name: &str| -> Option<&str> {
            idx_map.get(name).and_then(|&i| fields.get(i).copied())
        };
        let Some(ts_ms) =
            get_col(&sc.time_col).and_then(|raw| parse_timestamp_ms(raw, schema.timestamp_format))
        else {
            return Ok(());
        };
        let Some(b) = map_ts_to_bar(ts_ms, axis, seg_ranges) else {
            return Ok(());
        };

        let row_off = b * l;
        for lv in 0..l {
            state.bid_p[row_off + lv] =
                parse_scaled_f64(get_col(&sc.bid_price_cols[lv]), schema.price_scale).max(0.0);
            state.bid_v[row_off + lv] =
                parse_scaled_f64(get_col(&sc.bid_vol_cols[lv]), schema.volume_scale).max(0.0);
            state.ask_p[row_off + lv] =
                parse_scaled_f64(get_col(&sc.ask_price_cols[lv]), schema.price_scale).max(0.0);
            state.ask_v[row_off + lv] =
                parse_scaled_f64(get_col(&sc.ask_vol_cols[lv]), schema.volume_scale).max(0.0);
        }
        let bp1 = state.bid_p[row_off];
        let ap1 = state.ask_p[row_off];
        let last_px = sc
            .last_col
            .as_deref()
            .map(|c| parse_scaled_f64(get_col(c), schema.price_scale).max(0.0))
            .unwrap_or(0.0);
        state.mid[b] = if bp1 > 0.0 && ap1 > 0.0 {
            0.5 * (bp1 + ap1)
        } else if last_px > 0.0 {
            last_px
        } else {
            bp1.max(ap1)
        };
        state.last[b] = if last_px > 0.0 { last_px } else { state.mid[b] };
        state.populated[b] = true;

        // Accumulate snapshot-level trade volume / notional if no separate trade CSV is supplied.
        if trade_path.is_none() {
            if let Some(ref vc) = sc.trade_vol_col {
                let v = parse_scaled_f64(get_col(vc), schema.volume_scale).max(0.0);
                if sc.trade_vol_is_cumulative {
                    let delta = prev_cum_vol.map_or(0.0, |p| (v - p).max(0.0));
                    prev_cum_vol = Some(v);
                    state.trade_vol[b] += delta;
                } else {
                    state.trade_vol[b] += v;
                }
            }
            if let Some(ref nc) = sc.trade_notional_col {
                let v = parse_scaled_f64(get_col(nc), 1.0).max(0.0);
                if sc.trade_notional_is_cumulative {
                    let delta = prev_cum_notional.map_or(0.0, |p| (v - p).max(0.0));
                    prev_cum_notional = Some(v);
                    state.trade_notional[b] += delta;
                } else {
                    state.trade_notional[b] += v;
                }
            }
        }
        Ok(())
    })
    .map_err(|e| anyhow::anyhow!("failed streaming snapshot CSV {}: {e}", snap_path.display()))?;

    // Optional separate trade CSV stream: filters strictly price > 0 && qty > 0 (drops SZSE cancels).
    if let (Some(tpath), Some(tc)) = (trade_path, schema.trade_columns.as_ref()) {
        let mut t_idx: Option<HashMap<String, usize>> = None;
        stream_decoded_csv_file(tpath, &csv_cfg, |headers, fields| {
            let idx_map = t_idx.get_or_insert_with(|| {
                headers
                    .iter()
                    .enumerate()
                    .map(|(i, h)| (h.clone(), i))
                    .collect()
            });
            let get_col = |name: &str| -> Option<&str> {
                idx_map.get(name).and_then(|&i| fields.get(i).copied())
            };
            let Some(ts_ms) = get_col(&tc.time_col)
                .and_then(|raw| parse_timestamp_ms(raw, schema.timestamp_format))
            else {
                return Ok(());
            };
            let Some(b) = map_ts_to_bar(ts_ms, axis, seg_ranges) else {
                return Ok(());
            };
            let price = parse_scaled_f64(get_col(&tc.price_col), schema.price_scale);
            let qty = parse_scaled_f64(get_col(&tc.qty_col), schema.volume_scale);
            if !(price.is_finite() && qty.is_finite() && price > 0.0 && qty > 0.0) {
                return Ok(());
            }
            state.trade_vol[b] += qty;
            state.trade_notional[b] += price * qty;
            if let Some(ref sc_name) = tc.side_col
                && let Some(raw_side) = get_col(sc_name).map(str::trim)
            {
                if tc.buy_values.iter().any(|v| v == raw_side) {
                    state.buy_vol[b] += qty;
                } else if tc.sell_values.iter().any(|v| v == raw_side) {
                    state.sell_vol[b] += qty;
                }
            }
            Ok(())
        })
        .map_err(|e| anyhow::anyhow!("failed streaming trade CSV {}: {e}", tpath.display()))?;
    }

    state.fill_empty_bars_intra_session(seg_ranges);
    Ok(state)
}

/// Ingest a directory of per-symbol L2 CSV files into a single standard Apache Parquet v2
/// RowGroup-per-key file (`PARQUET_2_0` + `BYTE_STREAM_SPLIT` + `DELTA_BINARY_PACKED` + `ZSTD`).
///
/// Writes atomically via `KeyedParquetRowGroupWriter`. When `resume == true` and
/// `output_parquet` already exists with a readable Parquet Footer, skips re-ingestion cleanly.
pub fn ingest_l2_dir_to_parquet(
    input_dir: &Path,
    output_parquet: &Path,
    schema: &L2CsvIngestSchema,
    resume: bool,
) -> Result<L2IngestReport> {
    let axis = schema.validate()?;
    if resume && output_parquet.is_file() {
        let existing = inspect_parquet_row_group_keys(output_parquet, "symbol").map_err(|e| {
            anyhow::anyhow!(
                "existing output {} failed Parquet footer check during --resume: {e}",
                output_parquet.display()
            )
        })?;
        let rows: usize = existing.iter().map(|rg| rg.num_rows).sum();
        return Ok(L2IngestReport {
            output_path: output_parquet.to_path_buf(),
            symbols_written: existing.len(),
            rows_written: rows,
            skipped_existing: true,
        });
    }

    let inputs = discover_symbol_inputs(input_dir, schema)?;
    if inputs.is_empty() {
        bail!(
            "no symbol CSV inputs matched pattern {:?} under {}",
            schema.snapshot_file_pattern,
            input_dir.display()
        );
    }

    let has_trade_sides = schema.trade_columns.is_some();
    let arrow_schema = build_l2_parquet_schema(schema.n_levels, has_trade_sides);
    let seg_json = serde_json::to_string(&axis.segments)?;
    let writer_cfg = ParquetRowGroupWriterConfig::new("symbol")
        .with_zstd_level(schema.zstd_level)
        .with_metadata(META_BAR_INTERVAL_MS, axis.bar_interval_ms.to_string())
        .with_metadata(META_SESSION_SEGMENTS, seg_json);

    let mut writer =
        KeyedParquetRowGroupWriter::try_new(output_parquet, Arc::clone(&arrow_schema), &writer_cfg)
            .map_err(|e| anyhow::anyhow!("failed to open Parquet v2 writer: {e}"))?;

    let seg_ranges = axis.session_ranges();
    for (symbol, snap_path, trade_path) in &inputs {
        let state =
            build_symbol_bars(snap_path, trade_path.as_deref(), &axis, &seg_ranges, schema)?;
        let batch = state.to_record_batch(symbol, &axis, &arrow_schema, has_trade_sides)?;
        writer
            .write_key_batch(symbol, &batch)
            .map_err(|e| anyhow::anyhow!("failed writing RowGroup for {symbol:?}: {e}"))?;
    }

    let stats = writer
        .finish()
        .map_err(|e| anyhow::anyhow!("failed finalizing Parquet v2 file: {e}"))?;
    Ok(L2IngestReport {
        output_path: stats.path,
        symbols_written: stats.row_groups,
        rows_written: stats.total_rows,
        skipped_existing: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use alfars_data::panel::intraday_panel::IntradayBarPanel;

    #[test]
    fn schema_driven_l2_csv_ingests_to_parquet_v2_and_roundtrips_into_intraday_panel() {
        let tmp = tempfile::tempdir().unwrap();
        let in_dir = tmp.path().join("raw_l2");
        let sym_a = in_dir.join("000001.SZ");
        let sym_b = in_dir.join("600000.SH");
        std::fs::create_dir_all(&sym_a).unwrap();
        std::fs::create_dir_all(&sym_b).unwrap();

        let snap_csv_a = "\
ts,last_px,bp1,bv1,ap1,av1,bp2,bv2,ap2,av2\n\
09:30:00.500,10.05,10.00,100,10.10,120,9.90,200,10.20,220\n\
09:30:06.100,10.15,10.10,150,10.20,130,10.00,250,10.30,240\n\
13:00:01.000,10.50,10.45,300,10.55,310,10.35,400,10.65,410\n";
        let trade_csv_a = "\
ts,px,qty,side\n\
09:30:00.800,10.10,50,B\n\
09:30:01.000,0.0,999,S\n\
09:30:06.200,10.10,30,S\n";
        std::fs::write(sym_a.join("snaps.csv"), snap_csv_a).unwrap();
        std::fs::write(sym_a.join("trades.csv"), trade_csv_a).unwrap();

        let snap_csv_b = "\
ts,last_px,bp1,bv1,ap1,av1,bp2,bv2,ap2,av2\n\
09:30:00.200,20.00,19.95,500,20.05,500,19.90,600,20.10,600\n\
13:00:02.000,20.20,20.15,520,20.25,520,20.10,620,20.30,620\n";
        std::fs::write(sym_b.join("snaps.csv"), snap_csv_b).unwrap();

        let schema_toml = r#"
charset = "utf-8"
delimiter = ","
bar_interval_ms = 3000
n_levels = 2
price_scale = 1.0
volume_scale = 1.0
timestamp_format = "hms_string"
snapshot_file_pattern = "snaps.csv"
trade_file_pattern = "trades.csv"

[[segments]]
session_id = 0
start_ms = 34200000
end_ms = 34209000

[[segments]]
session_id = 1
start_ms = 46800000
end_ms = 46806000

[snapshot_columns]
time_col = "ts"
last_col = "last_px"
bid_price_cols = ["bp1", "bp2"]
bid_vol_cols = ["bv1", "bv2"]
ask_price_cols = ["ap1", "ap2"]
ask_vol_cols = ["av1", "av2"]

[trade_columns]
time_col = "ts"
price_col = "px"
qty_col = "qty"
side_col = "side"
buy_values = ["B"]
sell_values = ["S"]
"#;
        let schema_path = tmp.path().join("l2_schema.toml");
        std::fs::write(&schema_path, schema_toml).unwrap();
        let schema = L2CsvIngestSchema::from_toml_file(&schema_path).unwrap();

        let out_pq = tmp.path().join("day.parquet");
        let report = ingest_l2_dir_to_parquet(&in_dir, &out_pq, &schema, false).unwrap();
        assert_eq!(report.symbols_written, 2);
        assert_eq!(report.rows_written, 10); // 2 symbols x 5 bars
        assert!(!report.skipped_existing);

        // Resume skips cleanly on existing valid output
        let report_resume = ingest_l2_dir_to_parquet(&in_dir, &out_pq, &schema, true).unwrap();
        assert!(report_resume.skipped_existing);
        assert_eq!(report_resume.symbols_written, 2);

        // Round-trip via L1 IntradayBarPanel with Footer RowGroup pruning
        let panel =
            IntradayBarPanel::from_parquet_rg(&out_pq, "symbol", Some(&["000001.SZ"]), None)
                .unwrap();
        assert_eq!(panel.n_symbols(), 1);
        assert_eq!(panel.n_bars(), 5);
        assert_eq!(panel.n_levels(), 2);
        let view = panel.symbol_view_by_name("000001.SZ").unwrap();
        view.validate().unwrap();
        // Bar 0: buy 50 (price == 0 cancel 999 dropped!)
        assert!((view.trade_vol[0] - 50.0).abs() < 1e-12);
        assert!((view.buy_vol.unwrap()[0] - 50.0).abs() < 1e-12);
        assert!((view.sell_vol.unwrap()[0]).abs() < 1e-12);
        // Bar 1 (empty in seg 0): ffilled mid from bar 0 = 10.05, trade_vol = 0
        assert!((view.mid[1] - 10.05).abs() < 1e-12);
        assert!((view.trade_vol[1]).abs() < 1e-12);
        // Bar 2: sell 30
        assert!((view.sell_vol.unwrap()[2] - 30.0).abs() < 1e-12);
        // Bar 3 (seg 1 start): mid = 10.50 (strict session separation)
        assert!((view.mid[3] - 10.50).abs() < 1e-12);
    }
}
