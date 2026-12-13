//! Durable `.data/akshare` Hive Parquet writer, incremental partition merger,
//! `_akshare_state.json` atomic committer, and `config.toml` renderer (L4).
//!
//! Reuses `alfars-cli`'s unified `_fetch.lock` swap fencing
//! (`crate::ingest::tushare::state::try_acquire_lake_swap_lock`) and
//! `alfars-persistence` atomic `0o600` file publication (`write_atomic_0600`).

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use alfars_data::storage::sources::AkShareProduct;
use alfars_data::storage::sources::tushare::hive::{
    checked_partition_file, full_product, pit_observed_at, read_parquet, validate_date_component,
};
use alfars_persistence::PersistenceError;
use alfars_persistence::atomic::{AtomicWriteOptions, write_bytes_atomic};
use alfars_persistence::fs::{read_regular_nofollow_bounded, sync_directory};
use anyhow::{Context, Result, bail};
use arrow::array::{Array, Float64Array, Int64Array, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use parquet::arrow::ArrowWriter;
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::ingest::akshare::client::DailyBar;
use crate::ingest::tushare::state::{try_acquire_lake_swap_lock, write_atomic_0600};

const MAX_STATE_BYTES: usize = 16 * 1024 * 1024;
const MAX_PARTITION_WRITE_WORKERS: usize = 8;

#[derive(Debug, Clone, Serialize, Deserialize)]
struct AkShareLakeState {
    version: u32,
    #[serde(default)]
    tables: BTreeMap<String, AkShareTableMeta>,
}

impl Default for AkShareLakeState {
    fn default() -> Self {
        Self {
            version: 1,
            tables: BTreeMap::new(),
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct AkShareTableMeta {
    #[serde(skip_serializing_if = "Option::is_none")]
    last_observed_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    min_date: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_date: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pending_run: Option<Value>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    symbols: BTreeMap<String, String>,
}

/// Summary returned after committing a batch of bars into the `.data/akshare` lake.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WriteSummary {
    pub table: String,
    pub rows_written: usize,
    pub partitions_updated: usize,
    pub symbols_updated: usize,
    pub min_date: Option<String>,
    pub max_date: Option<String>,
}

/// Atomic, RW-lock-fenced writer for the canonical `.data/akshare` Hive lake.
pub struct AkShareLakeWriter {
    root: PathBuf,
}

impl AkShareLakeWriter {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn state_path(&self) -> PathBuf {
        self.root.join("_akshare_state.json")
    }

    fn hive_dir(&self) -> PathBuf {
        self.root.join("hive")
    }

    fn load_state(&self) -> Result<AkShareLakeState> {
        let path = self.state_path();
        match read_regular_nofollow_bounded(&path, MAX_STATE_BYTES) {
            Ok(bytes) => {
                let state: AkShareLakeState = serde_json::from_slice(&bytes)
                    .with_context(|| format!("cannot parse AkShare state {}", path.display()))?;
                if state.version != 1 {
                    bail!(
                        "unsupported AkShare state version {} in {} (expected 1)",
                        state.version,
                        path.display()
                    );
                }
                Ok(state)
            }
            Err(PersistenceError::NotFound) => Ok(AkShareLakeState::default()),
            Err(err) => bail!("cannot read AkShare state {}: {err}", path.display()),
        }
    }

    fn save_state(&self, state: &AkShareLakeState) -> Result<()> {
        let mut bytes =
            serde_json::to_vec_pretty(state).context("AkShare state serialization failed")?;
        bytes.push(b'\n');
        write_atomic_0600(&self.state_path(), &bytes).with_context(|| {
            format!(
                "cannot commit AkShare state {}",
                self.state_path().display()
            )
        })
    }

    /// Incrementally merge `bars` into `hive/<product>_daily/trade_date=YYYYMMDD/YYYYMMDD.parquet`,
    /// update `hive/trade_cal/trade_cal.parquet`, and atomically commit `_akshare_state.json`
    /// under exclusive `_fetch.lock` fencing.
    pub fn write_daily_bars(
        &self,
        product: AkShareProduct,
        bars: &[DailyBar],
    ) -> Result<WriteSummary> {
        if product == AkShareProduct::Calendar {
            bail!("cannot write daily bars into AkShareProduct::Calendar");
        }
        let table = product.table_name();
        if bars.is_empty() {
            return Ok(WriteSummary {
                table: table.to_string(),
                rows_written: 0,
                partitions_updated: 0,
                symbols_updated: 0,
                min_date: None,
                max_date: None,
            });
        }

        let _swap_lock = try_acquire_lake_swap_lock(&self.root)?;
        let mut state = self.load_state()?;
        let started_at = pit_observed_at();
        let pending_marker = serde_json::json!({
            "started_at": started_at,
            "pid": std::process::id(),
        });

        // Mark pending_run durably before mutating any Parquet partition.
        state
            .tables
            .entry(table.to_string())
            .or_default()
            .pending_run = Some(pending_marker.clone());
        state
            .tables
            .entry("trade_cal".to_string())
            .or_default()
            .pending_run = Some(pending_marker);
        self.save_state(&state)?;

        let mut by_date: BTreeMap<String, Vec<&DailyBar>> = BTreeMap::new();
        let mut updated_symbols: BTreeMap<String, String> = BTreeMap::new();
        for bar in bars {
            validate_date_component("AkShare trade_date", &bar.trade_date)?;
            by_date.entry(bar.trade_date.clone()).or_default().push(bar);
            updated_symbols
                .entry(bar.ts_code.clone())
                .and_modify(|max_d| {
                    if bar.trade_date > *max_d {
                        *max_d = bar.trade_date.clone();
                    }
                })
                .or_insert_with(|| bar.trade_date.clone());
        }

        let hive = self.hive_dir();
        let table_dir = hive.join(table);
        std::fs::create_dir_all(&table_dir).with_context(|| {
            format!(
                "cannot create AkShare partition table dir {}",
                table_dir.display()
            )
        })?;

        // Validate all partition target paths up front before mutating any partition.
        let mut partition_tasks: Vec<(&str, PathBuf, &[&DailyBar])> =
            Vec::with_capacity(by_date.len());
        let mut total_rows = 0usize;
        let mut touched_dates = BTreeSet::new();
        for (date, day_bars) in &by_date {
            let part_path = checked_partition_file(&hive, table, "trade_date", date)?;
            total_rows += day_bars.len();
            touched_dates.insert(date.clone());
            partition_tasks.push((date.as_str(), part_path, day_bars.as_slice()));
        }

        let schema = daily_bar_schema();
        let props = WriterProperties::builder()
            .set_compression(Compression::SNAPPY)
            .build();

        // Parallelize per-date incremental merge + Parquet encoding + atomic temp-write/rename
        // across bounded workers, coalescing the table parent directory sync once per batch
        // under exclusive `_fetch.lock` + `pending_run` crash-safety fencing.
        let worker_count = std::thread::available_parallelism()
            .map_or(4, |n| n.get())
            .clamp(1, MAX_PARTITION_WRITE_WORKERS)
            .min(partition_tasks.len().max(1));
        if worker_count > 1 {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(worker_count)
                .build()
                .context("cannot build AkShare partition writer thread pool")?;
            pool.install(|| {
                partition_tasks
                    .par_iter()
                    .try_for_each(|(_, part_path, day_bars)| {
                        merge_and_write_daily_partition(part_path, day_bars, &schema, &props, false)
                    })
            })?;
        } else {
            for (_, part_path, day_bars) in &partition_tasks {
                merge_and_write_daily_partition(part_path, day_bars, &schema, &props, false)?;
            }
        }
        sync_directory(&table_dir).with_context(|| {
            format!(
                "cannot sync AkShare partition table directory {}",
                table_dir.display()
            )
        })?;

        // Update trade_cal unioning existing dates with all newly observed trading dates.
        let cal_path = full_product(&hive, "trade_cal")?;
        let mut cal_map: BTreeMap<String, i64> = if cal_path.is_file() {
            read_trade_cal(&cal_path)?
        } else {
            BTreeMap::new()
        };
        for date in &touched_dates {
            cal_map.insert(date.clone(), 1);
        }
        let cal_batch = build_trade_cal_batch(&cal_map)?;
        write_parquet_atomic(&cal_path, &cal_batch)?;

        let committed_at = pit_observed_at();
        let (table_min, table_max) = {
            let entry = state.tables.entry(table.to_string()).or_default();
            entry.pending_run = None;
            entry.last_observed_at = Some(committed_at.clone());
            let new_min = touched_dates.first().cloned();
            let new_max = touched_dates.last().cloned();
            entry.min_date = merge_min_date(entry.min_date.take(), new_min);
            entry.max_date = merge_max_date(entry.max_date.take(), new_max);
            for (sym, sym_max) in &updated_symbols {
                entry
                    .symbols
                    .entry(sym.clone())
                    .and_modify(|prev| {
                        if sym_max > prev {
                            *prev = sym_max.clone();
                        }
                    })
                    .or_insert_with(|| sym_max.clone());
            }
            (entry.min_date.clone(), entry.max_date.clone())
        };
        {
            let cal_entry = state.tables.entry("trade_cal".to_string()).or_default();
            cal_entry.pending_run = None;
            cal_entry.last_observed_at = Some(committed_at);
            cal_entry.min_date = cal_map.keys().next().cloned();
            cal_entry.max_date = cal_map.keys().next_back().cloned();
        }
        self.save_state(&state)?;

        Ok(WriteSummary {
            table: table.to_string(),
            rows_written: total_rows,
            partitions_updated: touched_dates.len(),
            symbols_updated: updated_symbols.len(),
            min_date: table_min,
            max_date: table_max,
        })
    }
}

/// Render a ready-to-run `version = 1` TOML config for pure-Rust
/// `alfars_data::from_config` / `AlfarsLab.from_config` backed by `kind = "akshare"`.
pub fn render_akshare_config_toml(
    root: &Path,
    product: AkShareProduct,
    symbols: &[String],
) -> Result<String> {
    if product == AkShareProduct::Calendar {
        bail!("render_akshare_config_toml requires a bar product (stock|etf|index)");
    }
    let product_str = match product {
        AkShareProduct::Stock => "stock",
        AkShareProduct::Etf => "etf",
        AkShareProduct::Index => "index",
        AkShareProduct::Calendar => "calendar",
    };
    let dataset_name = format!("{product_str}_1d");
    let source_name = format!("akshare_{product_str}");
    let root_escaped = escape_toml_basic_string(&root.to_string_lossy().replace('\\', "/"));

    let mut out = String::new();
    out.push_str("version = 1\n\n");
    out.push_str("[env]\nscope = \"research\"\n\n");
    if !symbols.is_empty() {
        out.push_str("[instrument]\nsymbols = [\n");
        for sym in symbols {
            out.push_str("    \"");
            out.push_str(&escape_toml_basic_string(sym));
            out.push_str("\",\n");
        }
        out.push_str("]\n\n");
    }
    out.push_str("[data]\ncalendar_source = \"akshare_cal\"\n\n");
    out.push_str(&format!("[data.routes]\n\"1d\" = \"{dataset_name}\"\n\n"));
    out.push_str(&format!(
        "[[data.market_inputs]]\nmarket = \"CN\"\nfrequency = \"1d\"\ndataset = \"{dataset_name}\"\n\n"
    ));
    out.push_str(&format!(
        "[[data.sources]]\nname = \"akshare_cal\"\nkind = \"akshare\"\ntransport = \"FileScan\"\nparams = {{ root = \"{root_escaped}\", product = \"calendar\" }}\n\n"
    ));
    out.push_str(&format!(
        "[[data.sources]]\nname = \"{source_name}\"\nkind = \"akshare\"\ntransport = \"FileScan\"\nparams = {{ root = \"{root_escaped}\", product = \"{product_str}\" }}\n"
    ));
    out.push_str(
        "rename = { ts_code = \"symbol\", trade_date = \"trade_date\", open = \"open\", high = \"high\", low = \"low\", close = \"close\", prev_close = \"prev_close\", volume = \"volume\", amount = \"amount\", adj_factor = \"adj_factor\", turnover_rate = \"turnover_rate\" }\n",
    );
    out.push_str("derive = [\"vwap\"]\n\n");
    out.push_str(&format!(
        "[[data.datasets]]\nname = \"{dataset_name}\"\nsource = \"{source_name}\"\nfrequency = \"1d\"\n"
    ));
    Ok(out)
}

/// Atomically write the rendered `config.toml` to `config_path`.
pub fn write_akshare_config_toml(
    config_path: &Path,
    root: &Path,
    product: AkShareProduct,
    symbols: &[String],
) -> Result<()> {
    let text = render_akshare_config_toml(root, product, symbols)?;
    write_atomic_0600(config_path, text.as_bytes())
        .with_context(|| format!("cannot write AkShare config {}", config_path.display()))
}

fn escape_toml_basic_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out
}

fn merge_min_date(prev: Option<String>, next: Option<String>) -> Option<String> {
    match (prev, next) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

fn merge_max_date(prev: Option<String>, next: Option<String>) -> Option<String> {
    match (prev, next) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

fn write_parquet_atomic_with_props(
    path: &Path,
    batch: &RecordBatch,
    props: &WriterProperties,
    sync_parent: bool,
) -> Result<()> {
    let mut buf = Vec::new();
    let mut writer = ArrowWriter::try_new(&mut buf, batch.schema(), Some(props.clone()))
        .with_context(|| format!("cannot initialize parquet encoder for {}", path.display()))?;
    writer
        .write(batch)
        .with_context(|| format!("parquet batch encode failed for {}", path.display()))?;
    writer
        .close()
        .with_context(|| format!("parquet close failed for {}", path.display()))?;
    let options = AtomicWriteOptions {
        create_parents: true,
        unix_mode: Some(0o600),
        sync_parent,
    };
    write_bytes_atomic(path, &buf, &options).map_err(|err| {
        anyhow::anyhow!(
            "cannot atomically publish parquet {}: {err}",
            path.display()
        )
    })
}

fn write_parquet_atomic(path: &Path, batch: &RecordBatch) -> Result<()> {
    let props = WriterProperties::builder()
        .set_compression(Compression::SNAPPY)
        .build();
    write_parquet_atomic_with_props(path, batch, &props, true)
}

fn merge_and_write_daily_partition(
    part_path: &Path,
    day_bars: &[&DailyBar],
    schema: &Arc<Schema>,
    props: &WriterProperties,
    sync_parent: bool,
) -> Result<()> {
    let mut merged: BTreeMap<String, DailyBar> = if part_path.is_file() {
        read_daily_partition(part_path)?
    } else {
        BTreeMap::new()
    };
    for bar in day_bars {
        merged.insert(bar.ts_code.clone(), (*bar).clone());
    }
    let batch = build_daily_batch_with_schema(&merged, Arc::clone(schema))?;
    write_parquet_atomic_with_props(part_path, &batch, props, sync_parent)
}

fn daily_bar_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("ts_code", DataType::Utf8, false),
        Field::new("trade_date", DataType::Utf8, false),
        Field::new("open", DataType::Float64, false),
        Field::new("high", DataType::Float64, false),
        Field::new("low", DataType::Float64, false),
        Field::new("close", DataType::Float64, false),
        Field::new("prev_close", DataType::Float64, false),
        Field::new("volume", DataType::Float64, false),
        Field::new("amount", DataType::Float64, true),
        Field::new("adj_factor", DataType::Float64, false),
        Field::new("turnover_rate", DataType::Float64, true),
    ]))
}

fn build_daily_batch_with_schema(
    merged: &BTreeMap<String, DailyBar>,
    schema: Arc<Schema>,
) -> Result<RecordBatch> {
    let n = merged.len();
    let mut codes = Vec::with_capacity(n);
    let mut dates = Vec::with_capacity(n);
    let mut opens = Vec::with_capacity(n);
    let mut highs = Vec::with_capacity(n);
    let mut lows = Vec::with_capacity(n);
    let mut closes = Vec::with_capacity(n);
    let mut prev_closes = Vec::with_capacity(n);
    let mut volumes = Vec::with_capacity(n);
    let mut amounts = Vec::with_capacity(n);
    let mut adj_factors = Vec::with_capacity(n);
    let mut turnover_rates = Vec::with_capacity(n);

    for bar in merged.values() {
        codes.push(bar.ts_code.as_str());
        dates.push(bar.trade_date.as_str());
        opens.push(bar.open);
        highs.push(bar.high);
        lows.push(bar.low);
        closes.push(bar.close);
        prev_closes.push(bar.prev_close);
        volumes.push(bar.volume);
        amounts.push(bar.amount);
        adj_factors.push(bar.adj_factor);
        turnover_rates.push(bar.turnover_rate);
    }

    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(StringArray::from(codes)),
            Arc::new(StringArray::from(dates)),
            Arc::new(Float64Array::from(opens)),
            Arc::new(Float64Array::from(highs)),
            Arc::new(Float64Array::from(lows)),
            Arc::new(Float64Array::from(closes)),
            Arc::new(Float64Array::from(prev_closes)),
            Arc::new(Float64Array::from(volumes)),
            Arc::new(Float64Array::from(amounts)),
            Arc::new(Float64Array::from(adj_factors)),
            Arc::new(Float64Array::from(turnover_rates)),
        ],
    )
    .context("failed to build AkShare daily RecordBatch")
}

fn read_daily_partition(path: &Path) -> Result<BTreeMap<String, DailyBar>> {
    let batch = read_parquet(path)?;
    let codes = batch
        .column_by_name("ts_code")
        .and_then(|c| c.as_any().downcast_ref::<StringArray>())
        .with_context(|| format!("existing partition {} missing Utf8 ts_code", path.display()))?;
    let dates = batch
        .column_by_name("trade_date")
        .and_then(|c| c.as_any().downcast_ref::<StringArray>())
        .with_context(|| {
            format!(
                "existing partition {} missing Utf8 trade_date",
                path.display()
            )
        })?;
    let f64_col = |name: &str| -> Result<&Float64Array> {
        batch
            .column_by_name(name)
            .and_then(|c| c.as_any().downcast_ref::<Float64Array>())
            .with_context(|| {
                format!(
                    "existing partition {} missing Float64 {name}",
                    path.display()
                )
            })
    };
    let opens = f64_col("open")?;
    let highs = f64_col("high")?;
    let lows = f64_col("low")?;
    let closes = f64_col("close")?;
    let prev_closes = f64_col("prev_close")?;
    let volumes = f64_col("volume")?;
    let amounts = f64_col("amount")?;
    let adj_factors = f64_col("adj_factor")?;
    let turnover_rates = f64_col("turnover_rate")?;

    let mut out = BTreeMap::new();
    for i in 0..batch.num_rows() {
        if codes.is_null(i) || dates.is_null(i) {
            continue;
        }
        let ts_code = codes.value(i).to_string();
        let amount = if amounts.is_null(i) {
            f64::NAN
        } else {
            amounts.value(i)
        };
        let turnover_rate = if turnover_rates.is_null(i) {
            f64::NAN
        } else {
            turnover_rates.value(i)
        };
        out.insert(
            ts_code.clone(),
            DailyBar {
                ts_code,
                trade_date: dates.value(i).to_string(),
                open: opens.value(i),
                high: highs.value(i),
                low: lows.value(i),
                close: closes.value(i),
                prev_close: prev_closes.value(i),
                volume: volumes.value(i),
                amount,
                adj_factor: adj_factors.value(i),
                turnover_rate,
            },
        );
    }
    Ok(out)
}

fn read_trade_cal(path: &Path) -> Result<BTreeMap<String, i64>> {
    let batch = read_parquet(path)?;
    let dates = batch
        .column_by_name("cal_date")
        .and_then(|c| c.as_any().downcast_ref::<StringArray>())
        .with_context(|| format!("trade_cal {} missing Utf8 cal_date", path.display()))?;
    let opens = batch
        .column_by_name("is_open")
        .and_then(|c| c.as_any().downcast_ref::<Int64Array>())
        .with_context(|| format!("trade_cal {} missing Int64 is_open", path.display()))?;
    let mut out = BTreeMap::new();
    for i in 0..batch.num_rows() {
        if !dates.is_null(i) && !opens.is_null(i) {
            out.insert(dates.value(i).to_string(), opens.value(i));
        }
    }
    Ok(out)
}

fn build_trade_cal_batch(cal: &BTreeMap<String, i64>) -> Result<RecordBatch> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("cal_date", DataType::Utf8, false),
        Field::new("is_open", DataType::Int64, false),
    ]));
    let dates: Vec<&str> = cal.keys().map(String::as_str).collect();
    let flags: Vec<i64> = cal.values().copied().collect();
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(StringArray::from(dates)),
            Arc::new(Int64Array::from(flags)),
        ],
    )
    .context("failed to build AkShare trade_cal RecordBatch")
}
