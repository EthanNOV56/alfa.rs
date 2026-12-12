//! Pure-Rust Tencent public daily kline HTTP client for `.data/akshare` ingest (L4).
//!
//! Fetches raw (`adj = ""`) and backward-adjusted (`adj = "hfq"`) daily bars from
//! Tencent's public kline endpoint (`/ifzqgtimg/appstock/app/newfqkline/get`),
//! chunks multi-year windows into `<= 500`-calendar-day slices, deduplicates by
//! `trade_date`, converts volumes/amounts/turnover once into canonical units, and
//! derives strictly causal `adj_factor = hfq_close / raw_close` (never `qfq`).

use std::collections::BTreeMap;
use std::io::Read;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use alfars_data::storage::sources::AkShareProduct;
use anyhow::{Context, Result, bail};
use chrono::{Days, NaiveDate};
use serde_json::Value;

/// Default Tencent public kline endpoint origin.
pub const DEFAULT_BASE_URL: &str = "https://proxy.finance.qq.com";

const MAX_RESPONSE_BYTES: usize = 32 * 1024 * 1024;
const CHUNK_CALENDAR_DAYS: u64 = 500;
const KLINE_LIMIT_PER_REQUEST: usize = 640;

/// Canonical daily OHLCV bar ready for `.data/akshare` Hive persistence.
///
/// Units are converted once at write time so `DataSpec` and `SourceKind::AkShare`
/// agree bit-for-bit:
/// - `open`, `high`, `low`, `close`, `prev_close`: raw nominal CNY
/// - `volume`: shares (STAR Market `688`/`689` = `1x`, all other CN stocks/ETFs/indices = `100x` hands)
/// - `amount`: CNY (Tencent 10k-CNY `万元` × `10_000.0`)
/// - `adj_factor`: strictly causal `hfq_close / raw_close` (`1.0` for indices)
/// - `turnover_rate`: decimal ratio `0..1` (percent × `0.01`, `f64::NAN` when unavailable)
#[derive(Debug, Clone, PartialEq)]
pub struct DailyBar {
    pub ts_code: String,
    pub trade_date: String,
    pub open: f64,
    pub high: f64,
    pub low: f64,
    pub close: f64,
    pub prev_close: f64,
    pub volume: f64,
    pub amount: f64,
    pub adj_factor: f64,
    pub turnover_rate: f64,
}

#[derive(Debug, Clone)]
struct RawKlineRow {
    open: f64,
    high: f64,
    low: f64,
    close: f64,
    volume: f64,
    amount: f64,
    turnover_rate: f64,
}

/// Normalize and validate a canonical CN `ts_code` (e.g. `600519.SH`, `000001.SZ`, `830799.BJ`).
pub fn normalize_ts_code(raw: &str) -> Result<String> {
    let trimmed = raw.trim().to_ascii_uppercase();
    let Some((digits, exchange)) = trimmed.split_once('.') else {
        bail!("invalid ts_code {raw:?}: expected 6-digit code with .SH/.SZ/.BJ suffix");
    };
    if digits.len() != 6 || !digits.bytes().all(|b| b.is_ascii_digit()) {
        bail!("invalid ts_code {raw:?}: symbol prefix must be 6 ASCII digits");
    }
    if !matches!(exchange, "SH" | "SZ" | "BJ") {
        bail!("invalid ts_code {raw:?}: exchange must be SH, SZ, or BJ");
    }
    Ok(format!("{digits}.{exchange}"))
}

/// Convert canonical `ts_code` (`600519.SH`) into Tencent market-prefixed code (`sh600519`).
pub fn ts_code_to_tx_code(ts_code: &str) -> Result<String> {
    let canonical = normalize_ts_code(ts_code)?;
    let (digits, exchange) = canonical
        .split_once('.')
        .context("normalized ts_code must contain exchange suffix")?;
    Ok(format!("{}{}", exchange.to_ascii_lowercase(), digits))
}

/// Tencent volume-to-shares multiplier: STAR Market (`sh688`/`sh689`) reports shares
/// directly (`1.0`); all other CN boards, ETFs, and indices report hands (`100.0`).
pub fn tx_volume_multiplier(tx_code: &str) -> f64 {
    if tx_code.starts_with("sh688") || tx_code.starts_with("sh689") {
        1.0
    } else {
        100.0
    }
}

/// Split an inclusive `[start, end]` (`YYYYMMDD`) window into contiguous slices of
/// at most 500 calendar days (~340 trading days, well below Tencent's 640-bar cap).
pub fn chunk_date_range(start: &str, end: &str) -> Result<Vec<(NaiveDate, NaiveDate)>> {
    let start_dt =
        parse_yyyymmdd(start).with_context(|| format!("invalid start date {start:?}"))?;
    let end_dt = parse_yyyymmdd(end).with_context(|| format!("invalid end date {end:?}"))?;
    if start_dt > end_dt {
        bail!("start date {start} must be <= end date {end}");
    }
    let mut chunks = Vec::new();
    let mut cursor = start_dt;
    while cursor <= end_dt {
        let span_end = cursor
            .checked_add_days(Days::new(CHUNK_CALENDAR_DAYS - 1))
            .unwrap_or(end_dt)
            .min(end_dt);
        chunks.push((cursor, span_end));
        let Some(next) = span_end.checked_add_days(Days::new(1)) else {
            break;
        };
        cursor = next;
    }
    Ok(chunks)
}

/// Hardened pure-Rust HTTP client for Tencent public kline JSON endpoints.
pub struct AkShareClient {
    http: reqwest::blocking::Client,
    base_url: String,
    throttle: Duration,
    retries: usize,
    max_response_bytes: usize,
    last_call: Mutex<Instant>,
}

impl AkShareClient {
    /// Construct a new hardened client (`redirect::Policy::none`, `10s` connect timeout,
    /// `30s` request timeout, `32 MiB` response body cap).
    pub fn new(throttle_ms: u64, retries: usize) -> Result<Self> {
        let http = reqwest::blocking::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .timeout(Duration::from_secs(30))
            .redirect(reqwest::redirect::Policy::none())
            .user_agent("alfars-fetch-akshare/0.5")
            .build()
            .context("failed to build AkShare HTTP client")?;
        Ok(Self {
            http,
            base_url: DEFAULT_BASE_URL.to_string(),
            throttle: Duration::from_millis(throttle_ms),
            retries: retries.max(1),
            max_response_bytes: MAX_RESPONSE_BYTES,
            last_call: Mutex::new(
                Instant::now()
                    .checked_sub(Duration::from_secs(3600))
                    .unwrap_or_else(Instant::now),
            ),
        })
    }

    /// Override the endpoint origin (e.g. `http://127.0.0.1:<port>` for loopback tests).
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = base_url.into();
        self
    }

    #[cfg(test)]
    pub(crate) fn with_max_response_bytes(mut self, limit: usize) -> Self {
        self.max_response_bytes = limit;
        self
    }

    fn enforce_throttle(&self) -> Result<()> {
        if self.throttle.is_zero() {
            return Ok(());
        }
        let sleep_for = {
            let mut guard = self
                .last_call
                .lock()
                .map_err(|_| anyhow::anyhow!("AkShare throttle mutex poisoned"))?;
            let now = Instant::now();
            let elapsed = now.saturating_duration_since(*guard);
            let wait = self.throttle.saturating_sub(elapsed);
            *guard = now + wait;
            wait
        };
        if !sleep_for.is_zero() {
            std::thread::sleep(sleep_for);
        }
        Ok(())
    }

    fn get_bounded(&self, url: &str) -> Result<String> {
        let mut last_err: Option<anyhow::Error> = None;
        for attempt in 0..self.retries {
            self.enforce_throttle()?;
            match self.http.get(url).send() {
                Ok(resp) => {
                    let status = resp.status();
                    if status.is_redirection() {
                        bail!("unexpected HTTP redirect {status} from {url}");
                    }
                    if status.is_server_error() {
                        last_err = Some(anyhow::anyhow!("HTTP {status} from {url}"));
                    } else if !status.is_success() {
                        bail!("HTTP {status} from {url}");
                    } else {
                        let cap = self.max_response_bytes;
                        let mut bytes = Vec::new();
                        resp.take((cap as u64).saturating_add(1))
                            .read_to_end(&mut bytes)
                            .with_context(|| format!("failed reading response body from {url}"))?;
                        if bytes.len() > cap {
                            bail!("response body from {url} exceeded {cap}-byte cap");
                        }
                        return String::from_utf8(bytes)
                            .with_context(|| format!("response body from {url} is not UTF-8"));
                    }
                }
                Err(error) => {
                    last_err = Some(anyhow::anyhow!("HTTP request failed for {url}: {error}"));
                }
            }
            if attempt + 1 < self.retries && !self.throttle.is_zero() {
                let shift = u32::try_from(attempt.min(5)).unwrap_or(5);
                let backoff = Duration::from_millis(200_u64.saturating_mul(1_u64 << shift));
                std::thread::sleep(backoff);
            }
        }
        Err(last_err.unwrap_or_else(|| anyhow::anyhow!("HTTP request failed for {url}")))
    }

    fn fetch_kline_series(
        &self,
        tx_code: &str,
        start: &str,
        end: &str,
        adj: &str,
    ) -> Result<BTreeMap<String, RawKlineRow>> {
        let chunks = chunk_date_range(start, end)?;
        let base = self.base_url.trim_end_matches('/');
        let vol_mult = tx_volume_multiplier(tx_code);
        let mut by_date = BTreeMap::new();

        for (chunk_start, chunk_end) in chunks {
            let beg = chunk_start.format("%Y-%m-%d");
            let fin = chunk_end.format("%Y-%m-%d");
            let url = format!(
                "{base}/ifzqgtimg/appstock/app/newfqkline/get?param={tx_code},day,{beg},{fin},{KLINE_LIMIT_PER_REQUEST},{adj}"
            );
            let body = self.get_bounded(&url)?;
            let parsed = parse_tencent_kline_json(&body, tx_code, adj, vol_mult)?;
            for (date_ymd, row) in parsed {
                if date_ymd.as_str() >= start && date_ymd.as_str() <= end {
                    by_date.insert(date_ymd, row);
                }
            }
        }
        Ok(by_date)
    }

    /// Fetch canonical daily bars for one symbol across `[start, end]` (`YYYYMMDD`).
    ///
    /// For `Stock` and `Etf`, fetches both raw (`adj = ""`) and backward-adjusted
    /// (`adj = "hfq"`) series to compute strictly causal `adj_factor = hfq_close / raw_close`.
    /// For `Index`, fetches raw bars only and sets `adj_factor = 1.0`.
    pub fn fetch_daily_bars(
        &self,
        ts_code: &str,
        product: AkShareProduct,
        start: &str,
        end: &str,
    ) -> Result<Vec<DailyBar>> {
        if product == AkShareProduct::Calendar {
            bail!("AkShareProduct::Calendar does not have daily OHLCV bars");
        }
        let canonical = normalize_ts_code(ts_code)?;
        let tx_code = ts_code_to_tx_code(&canonical)?;
        let raw_map = self.fetch_kline_series(&tx_code, start, end, "")?;
        if raw_map.is_empty() {
            return Ok(Vec::new());
        }
        let hfq_map = if product == AkShareProduct::Index {
            BTreeMap::new()
        } else {
            self.fetch_kline_series(&tx_code, start, end, "hfq")?
        };

        let mut bars = Vec::with_capacity(raw_map.len());
        let mut prev_close_opt: Option<f64> = None;
        let mut last_adj_factor = 1.0_f64;

        for (trade_date, raw) in raw_map {
            let prev_close = prev_close_opt.unwrap_or(raw.open);
            prev_close_opt = Some(raw.close);

            let adj_factor = if product == AkShareProduct::Index {
                1.0
            } else if let Some(hfq) = hfq_map.get(&trade_date)
                && raw.close > 0.0
                && hfq.close > 0.0
                && (hfq.close / raw.close).is_finite()
            {
                let ratio = hfq.close / raw.close;
                last_adj_factor = ratio;
                ratio
            } else {
                last_adj_factor
            };

            bars.push(DailyBar {
                ts_code: canonical.clone(),
                trade_date,
                open: raw.open,
                high: raw.high,
                low: raw.low,
                close: raw.close,
                prev_close,
                volume: raw.volume,
                amount: raw.amount,
                adj_factor,
                turnover_rate: raw.turnover_rate,
            });
        }
        Ok(bars)
    }
}

fn parse_tencent_kline_json(
    body: &str,
    tx_code: &str,
    adj: &str,
    vol_mult: f64,
) -> Result<Vec<(String, RawKlineRow)>> {
    let trimmed = body.trim();
    let json_slice = if trimmed.starts_with('{') {
        trimmed
    } else if let Some(idx) = trimmed.find("={") {
        &trimmed[idx + 1..]
    } else {
        bail!("unexpected Tencent kline payload (expected JSON object)");
    };

    let root: Value =
        serde_json::from_str(json_slice).context("Tencent kline JSON parse failed")?;
    if let Some(code) = root.get("code").and_then(Value::as_i64)
        && code != 0
    {
        let msg = root
            .get("msg")
            .and_then(Value::as_str)
            .unwrap_or("unknown error");
        bail!("Tencent kline API returned code={code}: {msg}");
    }
    let Some(symbol_node) = root
        .get("data")
        .and_then(|d| d.get(tx_code))
        .and_then(Value::as_object)
    else {
        return Ok(Vec::new());
    };
    let rows_val = if adj == "hfq" {
        symbol_node.get("hfqday").or_else(|| symbol_node.get("day"))
    } else {
        symbol_node.get("day")
    };
    let Some(rows) = rows_val.and_then(Value::as_array) else {
        return Ok(Vec::new());
    };

    let mut out = Vec::with_capacity(rows.len());
    for (idx, item) in rows.iter().enumerate() {
        let Some(tuple) = item.as_array() else {
            bail!("Tencent kline row {idx} for {tx_code} is not an array");
        };
        if tuple.len() < 6 {
            bail!(
                "Tencent kline row {idx} for {tx_code} has only {} fields (need >= 6)",
                tuple.len()
            );
        }
        let date_str = tuple[0]
            .as_str()
            .with_context(|| format!("Tencent kline row {idx} date is not a string"))?;
        let date_ymd = normalize_date_str(date_str)
            .with_context(|| format!("Tencent kline row {idx} invalid date {date_str:?}"))?;

        let open = parse_required_f64(&tuple[1], "open", tx_code, idx)?;
        let close = parse_required_f64(&tuple[2], "close", tx_code, idx)?;
        let high = parse_required_f64(&tuple[3], "high", tx_code, idx)?;
        let low = parse_required_f64(&tuple[4], "low", tx_code, idx)?;
        let raw_volume = parse_required_f64(&tuple[5], "volume", tx_code, idx)?;
        let volume = raw_volume * vol_mult;

        // Index 6 is Tencent's optional dividend/split JSON object (skip).
        // Index 7 is turnover rate in percent -> decimal ratio (NaN when absent).
        let turnover_rate = tuple
            .get(7)
            .and_then(parse_optional_f64)
            .map_or(f64::NAN, |pct| pct * 0.01);

        // Index 8 is amount in 10k-CNY (万元) -> CNY (NaN when absent and volume > 0).
        let amount = match tuple.get(8).and_then(parse_optional_f64) {
            Some(ten_k_cny) => ten_k_cny * 10_000.0,
            None if volume == 0.0 => 0.0,
            None => f64::NAN,
        };

        out.push((
            date_ymd,
            RawKlineRow {
                open,
                high,
                low,
                close,
                volume,
                amount,
                turnover_rate,
            },
        ));
    }
    Ok(out)
}

fn parse_required_f64(val: &Value, field: &str, tx_code: &str, row: usize) -> Result<f64> {
    parse_optional_f64(val).with_context(|| {
        format!("Tencent kline {tx_code} row {row} invalid numeric {field}: {val}")
    })
}

fn parse_optional_f64(val: &Value) -> Option<f64> {
    let parsed = match val {
        Value::Number(n) => n.as_f64()?,
        Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() || trimmed == "-" {
                return None;
            }
            trimmed.parse::<f64>().ok()?
        }
        _ => return None,
    };
    parsed.is_finite().then_some(parsed)
}

fn parse_yyyymmdd(text: &str) -> Result<NaiveDate> {
    if text.len() != 8 || !text.bytes().all(|b| b.is_ascii_digit()) {
        bail!("expected YYYYMMDD, got {text:?}");
    }
    NaiveDate::parse_from_str(text, "%Y%m%d")
        .with_context(|| format!("invalid calendar date {text:?}"))
}

fn normalize_date_str(text: &str) -> Result<String> {
    let s = text.trim();
    if s.len() == 10 && s.as_bytes()[4] == b'-' && s.as_bytes()[7] == b'-' {
        let parsed = NaiveDate::parse_from_str(s, "%Y-%m-%d")
            .with_context(|| format!("invalid YYYY-MM-DD date {s:?}"))?;
        return Ok(parsed.format("%Y%m%d").to_string());
    }
    if s.len() == 8 && s.bytes().all(|b| b.is_ascii_digit()) {
        let parsed = NaiveDate::parse_from_str(s, "%Y%m%d")
            .with_context(|| format!("invalid YYYYMMDD date {s:?}"))?;
        return Ok(parsed.format("%Y%m%d").to_string());
    }
    bail!("unsupported date format {s:?}")
}
