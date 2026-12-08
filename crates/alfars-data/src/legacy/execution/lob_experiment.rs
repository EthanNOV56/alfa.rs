//! Bounded, read-only access to the real CN L2 experiment corpus (CR-187).
//!
//! Original GBK member bytes supply the fingerprints. Decoding preserves code
//! strings exactly; the executor owns order/trade interpretation and book state.

use alfars_core::time::{Date, Timestamp};
use csv::StringRecord;
use encoding_rs::GBK;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

const STDERR_LIMIT: usize = 64 * 1024;
const TAR_TIMEOUT: Duration = Duration::from_secs(180);
const INVENTORY_PATH_LIMIT: usize = 1024;

#[derive(Debug, Clone, Copy)]
pub struct ReadLimits {
    pub max_member_bytes: usize,
    pub max_member_rows: usize,
    pub max_archive_members: usize,
}

impl Default for ReadLimits {
    fn default() -> Self {
        Self {
            max_member_bytes: 64 * 1024 * 1024,
            max_member_rows: 1_000_000,
            max_archive_members: 100_000,
        }
    }
}

impl ReadLimits {
    fn validate(self) -> Result<(), LobDataError> {
        if self.max_member_bytes == 0 || self.max_member_rows == 0 || self.max_archive_members == 0
        {
            return Err(LobDataError::new("all read limits must be positive"));
        }
        self.max_member_bytes
            .checked_add(1)
            .ok_or_else(|| LobDataError::new("member byte limit overflows"))?;
        self.max_archive_members
            .checked_mul(INVENTORY_PATH_LIMIT)
            .and_then(|n| n.checked_add(1))
            .ok_or_else(|| LobDataError::new("inventory byte limit overflows"))?;
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
pub enum LobVenue {
    Szse,
    Sse,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
pub enum MemberKind {
    Quote,
    Order,
    Trade,
    Queue,
}

impl MemberKind {
    fn filename(self) -> &'static str {
        match self {
            Self::Quote => "行情.csv",
            Self::Order => "逐笔委托.csv",
            Self::Trade => "逐笔成交.csv",
            Self::Queue => "委托队列.csv",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CaseSelection {
    pub date: Date,
    pub symbol: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct RowMeta {
    /// One-based data row, excluding the CSV header.
    pub row: u64,
    /// Milliseconds since local midnight in Asia/Shanghai.
    pub time_ms: u32,
    pub at: Timestamp,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct QuoteRow {
    pub meta: RowMeta,
    pub price: i64,
    /// Executed quantity during this quote interval (raw column 5).
    pub volume: u64,
    /// Cumulative execution count, excluding SZ cancellations (raw column 7).
    pub cumulative_trade_count: u64,
    /// Cumulative executed quantity (raw column 11).
    pub cumulative_volume: u64,
    pub previous_close: i64,
    pub bids: [(i64, u64); 10],
    pub asks: [(i64, u64); 10],
    pub trade_flag: String,
    pub side_code: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct OrderRow {
    pub meta: RowMeta,
    pub local_id: u64,
    pub exchange_id: u64,
    pub type_code: String,
    pub side_code: String,
    pub price: i64,
    pub quantity: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct TradeRow {
    pub meta: RowMeta,
    pub trade_id: u64,
    pub trade_code: String,
    pub order_code: String,
    pub side_code: String,
    pub price: i64,
    pub quantity: u64,
    pub ask_order_id: u64,
    pub bid_order_id: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct QueueRow {
    pub meta: RowMeta,
    pub direction_code: String,
    pub price: i64,
    pub reported_order_count: u64,
    pub detail_count: usize,
    pub quantities: Vec<u64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct MemberEvidence {
    pub kind: MemberKind,
    pub path: String,
    pub sha256: String,
    pub bytes: usize,
    pub rows: usize,
    pub codes: BTreeMap<String, BTreeMap<String, u64>>,
}

#[derive(Debug, Clone, Serialize)]
pub struct CorpusCase {
    pub selection: CaseSelection,
    pub venue: LobVenue,
    pub members: Vec<MemberEvidence>,
    pub quotes: Vec<QuoteRow>,
    pub orders: Option<Vec<OrderRow>>,
    pub trades: Vec<TradeRow>,
    pub queues: Option<Vec<QueueRow>>,
}

#[derive(Debug, Clone)]
pub struct ArchiveInventory {
    archive: PathBuf,
    date: Date,
    members: BTreeSet<String>,
}

impl ArchiveInventory {
    pub fn date(&self) -> Date {
        self.date
    }

    pub fn member_count(&self) -> usize {
        self.members.len()
    }
}

#[derive(Debug, Clone)]
pub struct LobDataError {
    pub member: Option<String>,
    pub row: Option<u64>,
    pub detail: String,
}

impl LobDataError {
    fn new(detail: impl Into<String>) -> Self {
        Self {
            member: None,
            row: None,
            detail: detail.into(),
        }
    }

    fn context(mut self, member: &str, row: Option<u64>) -> Self {
        self.member = Some(member.to_owned());
        self.row = row;
        self
    }
}

impl fmt::Display for LobDataError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(member) = &self.member {
            write!(f, "{member}")?;
            if let Some(row) = self.row {
                write!(f, " data row {row}")?;
            }
            write!(f, ": ")?;
        }
        f.write_str(&self.detail)
    }
}

impl std::error::Error for LobDataError {}

fn date_name(date: Date) -> Result<String, LobDataError> {
    // Compare before conversion: Date can be deserialized from an arbitrary u32.
    for (year, month, day, name) in [
        (2017, 1, 6, "20170106"),
        (2025, 12, 31, "20251231"),
        (2026, 7, 24, "20260724"),
    ] {
        if Date::from_civil(year, month, day) == Some(date) {
            return Ok(name.to_owned());
        }
    }
    Err(LobDataError::new(
        "date is outside the three reviewed corpus epochs",
    ))
}

fn venue(symbol: &str) -> Result<LobVenue, LobDataError> {
    if symbol.len() != 9 || !symbol.as_bytes()[..6].iter().all(u8::is_ascii_digit) {
        return Err(LobDataError::new(
            "symbol must be six ASCII digits followed by .SZ or .SH",
        ));
    }
    match &symbol[6..] {
        ".SZ" => Ok(LobVenue::Szse),
        ".SH" => Ok(LobVenue::Sse),
        _ => Err(LobDataError::new("unsupported symbol venue")),
    }
}

/// Capture both pipes concurrently; a bound or timeout kills and reaps tar.
/// No member is written to disk and no shell interprets member names.
fn capture_tar(args: &[&std::ffi::OsStr], output_limit: usize) -> Result<Vec<u8>, LobDataError> {
    let executable = if cfg!(windows) { "tar.exe" } else { "tar" };
    let mut child = Command::new(executable)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| LobDataError::new(format!("cannot start {executable}: {e}")))?;
    let stdout = child.stdout.take().expect("piped stdout");
    let stderr = child.stderr.take().expect("piped stderr");
    let deadline = Instant::now() + TAR_TIMEOUT;
    std::thread::scope(|scope| {
        let (sender, receiver) = mpsc::channel();
        let out_sender = sender.clone();
        scope.spawn(move || {
            let mut bytes = Vec::new();
            let result = stdout.take(output_limit as u64 + 1).read_to_end(&mut bytes);
            let _ = out_sender.send((true, result.map(|_| bytes)));
        });
        scope.spawn(move || {
            let mut bytes = Vec::new();
            let result = stderr.take(STDERR_LIMIT as u64 + 1).read_to_end(&mut bytes);
            let _ = sender.send((false, result.map(|_| bytes)));
        });
        let collected = (|| {
            let mut stdout_bytes = Vec::new();
            let mut stderr_bytes = Vec::new();
            for _ in 0..2 {
                let (is_stdout, result) = receiver
                    .recv_timeout(deadline.saturating_duration_since(Instant::now()))
                    .map_err(|e| LobDataError::new(format!("tar pipe timeout/disconnect: {e}")))?;
                let bytes = result.map_err(|e| LobDataError::new(format!("tar pipe read: {e}")))?;
                let limit = if is_stdout {
                    output_limit
                } else {
                    STDERR_LIMIT
                };
                if bytes.len() > limit {
                    return Err(LobDataError::new(format!(
                        "tar {} exceeds {limit} byte limit",
                        if is_stdout { "stdout" } else { "stderr" }
                    )));
                }
                if is_stdout {
                    stdout_bytes = bytes;
                } else {
                    stderr_bytes = bytes;
                }
            }
            loop {
                if let Some(status) = child
                    .try_wait()
                    .map_err(|e| LobDataError::new(format!("tar wait: {e}")))?
                {
                    if !status.success() {
                        return Err(LobDataError::new(format!(
                            "tar failed ({status}): {}",
                            String::from_utf8_lossy(&stderr_bytes)
                        )));
                    }
                    return Ok(stdout_bytes);
                }
                if Instant::now() >= deadline {
                    return Err(LobDataError::new("tar process timed out"));
                }
                std::thread::sleep(Duration::from_millis(10));
            }
        })();
        if collected.is_err() {
            let _ = child.kill();
            let _ = child.wait();
        }
        collected
    })
}

fn decode_gbk(bytes: &[u8]) -> Result<std::borrow::Cow<'_, str>, LobDataError> {
    GBK.decode_without_bom_handling_and_without_replacement(bytes)
        .ok_or_else(|| LobDataError::new("invalid GBK byte sequence"))
}

/// Inventory one completed archive once, without decompressing member payloads.
pub fn inventory_archive(
    data_root: &Path,
    date: Date,
    limits: ReadLimits,
) -> Result<ArchiveInventory, LobDataError> {
    limits.validate()?;
    let name = date_name(date)?;
    let archive = data_root.join(format!("{name}.7z"));
    if !archive.is_file() {
        return Err(LobDataError::new(format!(
            "completed archive is absent: {}",
            archive.display()
        )));
    }
    let bytes = capture_tar(
        &[std::ffi::OsStr::new("-tf"), archive.as_os_str()],
        limits.max_archive_members * INVENTORY_PATH_LIMIT,
    )?;
    // Windows libarchive uses the current ANSI code page for listing names.
    // Unix tar emits UTF-8; payload encoding remains strictly GBK on both.
    let listing = if cfg!(windows) {
        decode_gbk(&bytes)?
    } else {
        std::borrow::Cow::Borrowed(
            std::str::from_utf8(&bytes)
                .map_err(|e| LobDataError::new(format!("inventory UTF-8: {e}")))?,
        )
    };
    let mut members = BTreeSet::new();
    for (index, member) in listing.lines().enumerate() {
        if index >= limits.max_archive_members {
            return Err(LobDataError::new("archive inventory entry limit exceeded"));
        }
        if member.is_empty()
            || member.len() > INVENTORY_PATH_LIMIT
            || member.starts_with('/')
            || member.contains(['\\', '\0', ':'])
            || member.split('/').any(|part| part == ".." || part == ".")
            || !member.starts_with(&format!("{name}/"))
        {
            return Err(LobDataError::new(format!(
                "invalid inventory member: {member:?}"
            )));
        }
        if !members.insert(member.to_owned()) {
            return Err(LobDataError::new(format!(
                "duplicate archive member: {member}"
            )));
        }
    }
    if members.is_empty() {
        return Err(LobDataError::new("archive inventory is empty"));
    }
    Ok(ArchiveInventory {
        archive,
        date,
        members,
    })
}

fn headers(kind: MemberKind) -> Vec<String> {
    let fields = match kind {
        MemberKind::Quote => {
            let mut fields: Vec<String> = [
                "万得代码",
                "交易所代码",
                "自然日",
                "时间",
                "成交价",
                "成交量",
                "成交额",
                "成交笔数",
                "IOPV",
                "成交标志",
                "BS标志",
                "当日累计成交量",
                "当日成交额",
                "最高价",
                "最低价",
                "开盘价",
                "前收盘",
            ]
            .into_iter()
            .map(str::to_owned)
            .collect();
            for prefix in ["申卖价", "申卖量", "申买价", "申买量"] {
                fields.extend((1..=10).map(|level| format!("{prefix}{level}")));
            }
            fields.extend(
                [
                    "加权平均叫卖价",
                    "加权平均叫买价",
                    "叫卖总量",
                    "叫买总量",
                    "不加权指数",
                    "品种总数",
                    "上涨品种数",
                    "下跌品种数",
                    "持平品种数",
                    "",
                ]
                .into_iter()
                .map(str::to_owned),
            );
            return fields;
        }
        MemberKind::Order => vec![
            "万得代码",
            "交易所代码",
            "自然日",
            "时间",
            "委托编号",
            "交易所委托号",
            "委托类型",
            "委托代码",
            "委托价格",
            "委托数量",
            "",
        ],
        MemberKind::Trade => vec![
            "万得代码",
            "交易所代码",
            "自然日",
            "时间",
            "成交编号",
            "成交代码",
            "委托代码",
            "BS标志",
            "成交价格",
            "成交数量",
            "叫卖序号",
            "叫买序号",
            "",
        ],
        MemberKind::Queue => vec![
            "万得代码",
            "交易所代码",
            "自然日",
            "订单时间",
            "买卖方向",
            "成交价格",
            "订单数量",
            "明细个数",
            "订单明细",
            "",
        ],
    };
    fields.into_iter().map(str::to_owned).collect()
}

fn unsigned(value: &str, field: &str) -> Result<u64, LobDataError> {
    if value.is_empty() || !value.bytes().all(|b| b.is_ascii_digit()) {
        return Err(LobDataError::new(format!(
            "{field}: invalid unsigned integer {value:?}"
        )));
    }
    value
        .parse()
        .map_err(|e| LobDataError::new(format!("{field}: {e}")))
}

fn signed(value: &str, field: &str) -> Result<i64, LobDataError> {
    let digits = value.strip_prefix('-').unwrap_or(value);
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return Err(LobDataError::new(format!(
            "{field}: invalid integer {value:?}"
        )));
    }
    value
        .parse()
        .map_err(|e| LobDataError::new(format!("{field}: {e}")))
}

fn row_meta(
    record: &StringRecord,
    selection: &CaseSelection,
    date: &str,
    row: u64,
) -> Result<RowMeta, LobDataError> {
    if record[0] != selection.symbol || record[1] != selection.symbol[..6] || &record[2] != date {
        return Err(LobDataError::new(
            "row symbol, exchange symbol or natural date does not match selection",
        ));
    }
    let packed = unsigned(&record[3], "time")?;
    let millisecond = packed % 1000;
    let second = (packed / 1000) % 100;
    let minute = (packed / 100_000) % 100;
    let hour = packed / 10_000_000;
    if hour >= 24 || minute >= 60 || second >= 60 {
        return Err(LobDataError::new(format!("invalid HHMMSSmmm: {packed}")));
    }
    let time_ms = ((hour * 3600 + minute * 60 + second) * 1000 + millisecond) as u32;
    let midnight = chrono::NaiveDate::try_from(selection.date)
        .map_err(|err| LobDataError::new(format!("invalid selection date: {err}")))?
        .and_hms_opt(0, 0, 0)
        .ok_or_else(|| LobDataError::new("invalid midnight timestamp"))?
        .and_utc()
        .timestamp_micros();
    let utc = midnight
        .checked_add(i64::from(time_ms) * 1000)
        .and_then(|n| n.checked_sub(8 * 3_600_000_000))
        .and_then(|n| u64::try_from(n).ok())
        .ok_or_else(|| LobDataError::new("UTC timestamp overflow"))?;
    Ok(RowMeta {
        row,
        time_ms,
        at: Timestamp::from_micros(utc),
    })
}

fn record_code(evidence: &mut MemberEvidence, field: &str, code: &str) {
    *evidence
        .codes
        .entry(field.to_owned())
        .or_default()
        .entry(code.to_owned())
        .or_default() += 1;
}

fn parse_quote(record: &StringRecord, meta: RowMeta) -> Result<QuoteRow, LobDataError> {
    let mut asks = [(0, 0); 10];
    let mut bids = [(0, 0); 10];
    for i in 0..10 {
        asks[i] = (
            signed(&record[17 + i], "ask price")?,
            unsigned(&record[27 + i], "ask quantity")?,
        );
        bids[i] = (
            signed(&record[37 + i], "bid price")?,
            unsigned(&record[47 + i], "bid quantity")?,
        );
    }
    // Unused numeric columns are validated too; malformed evidence is not hidden.
    for index in [6, 8, 12, 13, 14, 15, 57, 58, 59, 60, 61, 62, 63, 64, 65] {
        signed(&record[index], "quote numeric metadata")?;
    }
    if !["", " ", "\0"].contains(&&record[9]) || !["", " ", "\0", "B", "S"].contains(&&record[10]) {
        return Err(LobDataError::new("unsupported quote metadata code"));
    }
    Ok(QuoteRow {
        meta,
        price: signed(&record[4], "trade price")?,
        volume: unsigned(&record[5], "trade volume")?,
        cumulative_trade_count: unsigned(&record[7], "cumulative trade count")?,
        cumulative_volume: unsigned(&record[11], "cumulative volume")?,
        previous_close: signed(&record[16], "previous close")?,
        bids,
        asks,
        trade_flag: record[9].to_owned(),
        side_code: record[10].to_owned(),
    })
}

fn parse_order(record: &StringRecord, meta: RowMeta) -> Result<OrderRow, LobDataError> {
    Ok(OrderRow {
        meta,
        local_id: unsigned(&record[4], "local order id")?,
        exchange_id: unsigned(&record[5], "exchange order id")?,
        type_code: record[6].to_owned(),
        side_code: record[7].to_owned(),
        price: signed(&record[8], "order price")?,
        quantity: unsigned(&record[9], "order quantity")?,
    })
}

fn parse_trade(record: &StringRecord, meta: RowMeta) -> Result<TradeRow, LobDataError> {
    Ok(TradeRow {
        meta,
        trade_id: unsigned(&record[4], "trade id")?,
        trade_code: record[5].to_owned(),
        order_code: record[6].to_owned(),
        side_code: record[7].to_owned(),
        price: signed(&record[8], "trade price")?,
        quantity: unsigned(&record[9], "trade quantity")?,
        ask_order_id: unsigned(&record[10], "ask order id")?,
        bid_order_id: unsigned(&record[11], "bid order id")?,
    })
}

fn parse_queue(record: &StringRecord, meta: RowMeta) -> Result<QueueRow, LobDataError> {
    let detail_count = usize::try_from(unsigned(&record[7], "queue detail count")?)
        .map_err(|e| LobDataError::new(format!("queue detail count: {e}")))?;
    if detail_count.checked_add(9) != Some(record.len()) {
        return Err(LobDataError::new("queue width does not match detail count"));
    }
    if !["65", "66"].contains(&&record[4]) {
        return Err(LobDataError::new("unsupported queue direction code"));
    }
    let quantities = record
        .iter()
        .skip(8)
        .take(detail_count)
        .map(|value| unsigned(value, "queue quantity"))
        .collect::<Result<_, _>>()?;
    Ok(QueueRow {
        meta,
        direction_code: record[4].to_owned(),
        price: signed(&record[5], "queue price")?,
        reported_order_count: unsigned(&record[6], "queue order count")?,
        detail_count,
        quantities,
    })
}

fn read_member(
    inventory: &ArchiveInventory,
    case: &mut CorpusCase,
    kind: MemberKind,
    path: &str,
    limits: ReadLimits,
) -> Result<(), LobDataError> {
    let result = (|| {
        let bytes = capture_tar(
            &[
                std::ffi::OsStr::new("-xOqf"),
                inventory.archive.as_os_str(),
                std::ffi::OsStr::new(path),
            ],
            limits.max_member_bytes,
        )?;
        let mut evidence = MemberEvidence {
            kind,
            path: path.to_owned(),
            sha256: format!("{:x}", Sha256::digest(&bytes)),
            bytes: bytes.len(),
            rows: 0,
            codes: BTreeMap::new(),
        };
        let decoded = decode_gbk(&bytes)?;
        let mut reader = csv::ReaderBuilder::new()
            .flexible(kind == MemberKind::Queue)
            .from_reader(decoded.as_bytes());
        let expected = headers(kind);
        let actual = reader
            .headers()
            .map_err(|e| LobDataError::new(format!("CSV header: {e}")))?;
        if !actual.iter().eq(expected.iter().map(String::as_str)) {
            return Err(LobDataError::new(format!(
                "header mismatch for {kind:?}: {actual:?}"
            )));
        }
        let date = date_name(case.selection.date)?;
        for (index, record) in reader.records().enumerate() {
            let row = index as u64 + 1;
            let parsed = (|| {
                if index >= limits.max_member_rows {
                    return Err(LobDataError::new("member row limit exceeded"));
                }
                let record = record.map_err(|e| LobDataError::new(format!("CSV record: {e}")))?;
                if record.len() < 9 || record.get(record.len() - 1) != Some("") {
                    return Err(LobDataError::new(
                        "invalid record width or missing empty trailing field",
                    ));
                }
                let meta = row_meta(&record, &case.selection, &date, row)?;
                match kind {
                    MemberKind::Quote => {
                        case.quotes.push(parse_quote(&record, meta)?);
                        record_code(&mut evidence, "成交标志", &record[9]);
                        record_code(&mut evidence, "BS标志", &record[10]);
                    }
                    MemberKind::Order => {
                        case.orders
                            .as_mut()
                            .expect("order member initialized")
                            .push(parse_order(&record, meta)?);
                        record_code(&mut evidence, "委托类型", &record[6]);
                        record_code(&mut evidence, "委托代码", &record[7]);
                    }
                    MemberKind::Trade => {
                        case.trades.push(parse_trade(&record, meta)?);
                        record_code(&mut evidence, "成交代码", &record[5]);
                        record_code(&mut evidence, "委托代码", &record[6]);
                        record_code(&mut evidence, "BS标志", &record[7]);
                    }
                    MemberKind::Queue => {
                        case.queues
                            .as_mut()
                            .expect("queue member initialized")
                            .push(parse_queue(&record, meta)?);
                        record_code(&mut evidence, "买卖方向", &record[4]);
                    }
                }
                Ok(())
            })();
            parsed.map_err(|e: LobDataError| e.context(path, Some(row)))?;
            evidence.rows += 1;
        }
        if evidence.rows == 0 {
            return Err(LobDataError::new("member contains no data rows"));
        }
        case.members.push(evidence);
        Ok(())
    })();
    result.map_err(|e: LobDataError| {
        if e.member.is_some() {
            e
        } else {
            e.context(path, None)
        }
    })
}

/// Read one instrument/date at a time. Only the documented 2017 SSE order
/// absence is admitted; absent queues are optional evidence in newer epochs.
pub fn read_case(
    inventory: &ArchiveInventory,
    selection: CaseSelection,
    limits: ReadLimits,
) -> Result<CorpusCase, LobDataError> {
    limits.validate()?;
    let date = date_name(selection.date)?;
    if inventory.date != selection.date {
        return Err(LobDataError::new(
            "selection date does not match archive inventory",
        ));
    }
    if inventory.member_count() > limits.max_archive_members {
        return Err(LobDataError::new(
            "archive inventory exceeds current entry limit",
        ));
    }
    let venue = venue(&selection.symbol)?;
    let mut case = CorpusCase {
        selection,
        venue,
        members: Vec::new(),
        quotes: Vec::new(),
        orders: None,
        trades: Vec::new(),
        queues: None,
    };
    for kind in [
        MemberKind::Quote,
        MemberKind::Order,
        MemberKind::Trade,
        MemberKind::Queue,
    ] {
        let path = format!("{date}/{}/{}", case.selection.symbol, kind.filename());
        if !inventory.members.contains(&path) {
            if kind == MemberKind::Queue
                || (kind == MemberKind::Order && date == "20170106" && venue == LobVenue::Sse)
            {
                continue;
            }
            return Err(LobDataError::new("required member is missing").context(&path, None));
        }
        match kind {
            MemberKind::Order => case.orders = Some(Vec::new()),
            MemberKind::Queue => case.queues = Some(Vec::new()),
            _ => {}
        }
        read_member(inventory, &mut case, kind, &path, limits)?;
    }
    Ok(case)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires the complete real archives via ALFARS_LOB_DATA_ROOT"]
    fn lob_experiment_real_corpus_decode() {
        let root = std::env::var_os("ALFARS_LOB_DATA_ROOT").expect(
            "set ALFARS_LOB_DATA_ROOT to the directory containing all three real .7z archives",
        );
        let limits = ReadLimits::default();
        for (year, month, day, expected) in [
            (
                2017,
                1,
                6,
                [
                    (4712, Some(23222), 18108, Some(8310)),
                    (4552, None, 10489, Some(8390)),
                ],
            ),
            (
                2025,
                12,
                31,
                [
                    (4806, Some(78039), 68336, None),
                    (4976, Some(63852), 49298, None),
                ],
            ),
            (
                2026,
                7,
                24,
                [
                    (4824, Some(122592), 114926, None),
                    (4906, Some(67401), 50647, None),
                ],
            ),
        ] {
            let date = Date::from_civil(year, month, day).unwrap();
            let inventory = inventory_archive(Path::new(&root), date, limits).unwrap();
            for (symbol, counts) in ["000001.SZ", "600000.SH"].into_iter().zip(expected) {
                let case = read_case(
                    &inventory,
                    CaseSelection {
                        date,
                        symbol: symbol.to_owned(),
                    },
                    limits,
                )
                .unwrap();
                assert_eq!(
                    (
                        case.quotes.len(),
                        case.orders.as_ref().map(Vec::len),
                        case.trades.len(),
                        case.queues.as_ref().map(Vec::len)
                    ),
                    counts
                );
                for member in &case.members {
                    assert_eq!(member.sha256.len(), 64);
                    for codes in member.codes.values() {
                        assert_eq!(codes.values().sum::<u64>(), member.rows as u64);
                    }
                }
                if year == 2017 && symbol == "000001.SZ" {
                    let quote = &case.quotes[65];
                    assert_eq!(
                        (
                            quote.meta.row,
                            quote.meta.time_ms,
                            quote.bids[0],
                            quote.asks[0]
                        ),
                        (66, 34_203_000, (91600, 206700), (91700, 106329))
                    );
                    assert_eq!(quote.meta.at.micros(), 1_483_666_203_000_000);
                    assert_eq!(
                        (
                            quote.volume,
                            quote.cumulative_trade_count,
                            quote.cumulative_volume
                        ),
                        (99_500, 145, 613_000)
                    );
                    let order = &case.orders.as_ref().unwrap()[2518];
                    assert_eq!(
                        (
                            order.meta.row,
                            order.meta.time_ms,
                            order.exchange_id,
                            order.quantity
                        ),
                        (2519, 34_200_020, 197885, 400)
                    );
                    assert_eq!(order.side_code, "S");
                    let hashes: BTreeMap<_, _> = case
                        .members
                        .iter()
                        .map(|m| (m.kind, m.sha256.as_str()))
                        .collect();
                    assert_eq!(
                        hashes[&MemberKind::Quote],
                        "0434d6d098858eee2ced8d70b1428a76f7dde20101d8b9dc303915e16cdf6a63"
                    );
                    assert_eq!(
                        hashes[&MemberKind::Order],
                        "fc4abcde4be24dbe59602bb8e13f913223f49ac80a4bd3aab89982b4547834c9"
                    );
                    assert_eq!(case.quotes[0].trade_flag.as_bytes(), &[0]);
                    assert_eq!(case.quotes[0].side_code.as_bytes(), b" ");
                    assert_eq!(case.trades[0].order_code.as_bytes(), b"0");
                }
                if year == 2025 && symbol == "600000.SH" {
                    let quote = &case.quotes[181];
                    assert_eq!(
                        (
                            quote.meta.row,
                            quote.meta.time_ms,
                            quote.volume,
                            quote.cumulative_trade_count,
                            quote.cumulative_volume
                        ),
                        (182, 34_201_000, 31_500, 149, 216_200)
                    );
                }
                if year == 2026 {
                    assert!(
                        case.quotes
                            .iter()
                            .all(|q| q.trade_flag.is_empty() && q.side_code.is_empty())
                    );
                }
                if symbol == "600000.SH" {
                    assert!(
                        case.trades
                            .iter()
                            .all(|t| t.trade_code == "\0" && t.order_code == "\0")
                    );
                }
            }
        }
    }
}
