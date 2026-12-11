//! Pure CN L2 corpus DTOs drained out of L1 `alfars-data` (ADR-015 Stage 1a).

use std::collections::BTreeMap;

use alfars_core::time::{Date, Timestamp};
use serde::Serialize;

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
    pub fn filename(self) -> &'static str {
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
