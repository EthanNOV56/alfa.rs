//! Cutoff-pruned in-memory intraday session index and book-event DTOs (ADR-015).
//!
//! Strictly zero Arrow, zero Parquet, zero `alfars-data`, and zero filesystem dependencies.

use std::collections::BTreeMap;

use chrono::{Datelike, NaiveDate};

use alfars_core::time::Date;

#[inline]
pub(super) fn naive_date_to_ymd_i32(d: NaiveDate) -> i32 {
    d.year() * 10_000 + (d.month() as i32) * 100 + (d.day() as i32)
}

#[inline]
pub(super) fn try_date_to_ymd_i32(date: Date) -> Option<i32> {
    NaiveDate::try_from(date).ok().map(naive_date_to_ymd_i32)
}

/// Intraday execution matching mode (`AF-108`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntradayMatchMode {
    /// Multi-level L1/L2 depth-book snapshot sweep matching.
    Snapshot,
    /// Full L2/L3 Market-By-Order (MBO) deterministic price-time FIFO queue replay.
    Lob,
}

/// Single price-quantity level on an order book snapshot.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PriceLevel {
    pub price: f64,
    pub qty: f64,
}

/// Canonical L1/L2 depth snapshot event within a trading session.
#[derive(Debug, Clone, PartialEq)]
pub struct SnapshotBookEvent {
    pub timestamp_us: i64,
    pub seq: usize,
    pub bids: Vec<PriceLevel>,
    pub asks: Vec<PriceLevel>,
    pub last_px: Option<f64>,
    pub limit_up: Option<f64>,
    pub limit_down: Option<f64>,
}

/// Order side in MBO / LOB replay.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BookSide {
    Buy,
    Sell,
}

/// Normalized MBO event kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MboEventType {
    Add,
    Cancel,
    Trade,
    Modify,
}

/// Canonical L2/L3 Market-By-Order event within a trading session.
#[derive(Debug, Clone, PartialEq)]
pub struct MboEvent {
    pub timestamp_us: i64,
    pub source_rank: u8,
    pub seq: usize,
    pub event_type: MboEventType,
    pub side: Option<BookSide>,
    pub price: f64,
    pub qty: f64,
    pub order_id: u64,
    pub bid_order_id: u64,
    pub ask_order_id: u64,
}

#[derive(Debug, Clone)]
enum MatchIndexPayload {
    Snapshot(BTreeMap<(i32, String), Vec<SnapshotBookEvent>>),
    Lob(BTreeMap<(i32, String), Vec<MboEvent>>),
}

/// Immutable, cutoff-pruned intraday matching index keyed by `(trade_date_ymd, symbol)`.
#[derive(Debug, Clone)]
pub struct IntradayMatchIndex {
    cutoff_ymd: i32,
    payload: MatchIndexPayload,
}

impl IntradayMatchIndex {
    /// Pure in-memory constructor for L1/L2 snapshot sessions.
    pub fn from_snapshot_sessions(
        cutoff_ymd: i32,
        sessions: BTreeMap<(i32, String), Vec<SnapshotBookEvent>>,
    ) -> Self {
        Self {
            cutoff_ymd,
            payload: MatchIndexPayload::Snapshot(sessions),
        }
    }

    /// Pure in-memory constructor for L2/L3 MBO sessions.
    pub fn from_mbo_sessions(
        cutoff_ymd: i32,
        sessions: BTreeMap<(i32, String), Vec<MboEvent>>,
    ) -> Self {
        Self {
            cutoff_ymd,
            payload: MatchIndexPayload::Lob(sessions),
        }
    }

    pub fn mode(&self) -> IntradayMatchMode {
        match &self.payload {
            MatchIndexPayload::Snapshot(_) => IntradayMatchMode::Snapshot,
            MatchIndexPayload::Lob(_) => IntradayMatchMode::Lob,
        }
    }

    pub fn cutoff_ymd(&self) -> i32 {
        self.cutoff_ymd
    }

    pub fn event_count(&self) -> usize {
        match &self.payload {
            MatchIndexPayload::Snapshot(m) => m.values().map(Vec::len).sum(),
            MatchIndexPayload::Lob(m) => m.values().map(Vec::len).sum(),
        }
    }

    pub fn has_session(&self, date: Date, symbol: &str) -> bool {
        let Some(ymd) = try_date_to_ymd_i32(date) else {
            return false;
        };
        let key = (ymd, symbol.to_string());
        match &self.payload {
            MatchIndexPayload::Snapshot(m) => m.contains_key(&key),
            MatchIndexPayload::Lob(m) => m.contains_key(&key),
        }
    }

    pub fn snapshot_events(&self, date: Date, symbol: &str) -> Option<&[SnapshotBookEvent]> {
        let key = (try_date_to_ymd_i32(date)?, symbol.to_string());
        match &self.payload {
            MatchIndexPayload::Snapshot(m) => m.get(&key).map(Vec::as_slice),
            MatchIndexPayload::Lob(_) => None,
        }
    }

    pub fn mbo_events(&self, date: Date, symbol: &str) -> Option<&[MboEvent]> {
        let key = (try_date_to_ymd_i32(date)?, symbol.to_string());
        match &self.payload {
            MatchIndexPayload::Lob(m) => m.get(&key).map(Vec::as_slice),
            MatchIndexPayload::Snapshot(_) => None,
        }
    }
}
