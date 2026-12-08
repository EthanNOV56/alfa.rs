//! LOB reconstruction from raw quote events (executor-surface §1.3; algo
//! matching-lob A-02 v3, cr-l4-016).
//! DEBT-029 (verified 2026-08-05): real tick data contains cancel records
//! (trades.trade_code 'C', 26.9%) and orders.order_id is unusable (single
//! value); cancels do not participate in matching and only affect book
//! degradation (ruling A). Snapshot-anchored ten-level books are the primary
//! source; crossed or empty snapshots are rejected by `snapshot_acceptable`
//! and `apply_snapshot` keeps the previous state (cr-l4-016 conservative
//! default, P7 F-1).

use alfars_core::ids::{InstrumentId, SourceId};
use alfars_core::time::Timestamp;
use alfars_data::{Disposition, QualityMark};

#[derive(Debug, Clone, PartialEq)]
pub struct OrderBookView {
    pub instrument: InstrumentId,
    pub at: Timestamp,
    pub bids: Vec<(f64, f64)>,
    pub asks: Vec<(f64, f64)>,
    pub seq: u64,
    pub mark: Option<QualityMark>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)] // DEBT-040: executor contract surface pending wiring (B5)
pub enum LobSide {
    Bid,
    Ask,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)] // DEBT-040: executor contract surface pending wiring (B5)
pub enum LobEventKind {
    Quote,
    Trade,
    Cancel,
}

#[derive(Debug, Clone)]
#[allow(dead_code)] // DEBT-040: executor contract surface pending wiring (B5)
pub struct RawQuote {
    pub kind: LobEventKind,
    pub instrument: InstrumentId,
    pub side: LobSide,
    pub price: f64,
    pub qty: f64,
    pub seq: u64,
}

/// Rebuild a book from raw quote events; a sequence gap or a cancel record
/// reports degradation so the caller can set the quality mark (I-06, ruling A).
/// Trades consume the displayed level (clamped); cancels never mutate the
/// book (no reliable order pairing) and only flag degradation.
#[allow(dead_code)] // DEBT-040: executor contract surface pending wiring (B5)
pub fn rebuild(events: &[RawQuote]) -> (OrderBookView, bool) {
    let mut bids: Vec<(f64, f64)> = Vec::new();
    let mut asks: Vec<(f64, f64)> = Vec::new();
    let mut last_seq: Option<u64> = None;
    let mut gap = false;
    let mut cancel_seen = false;
    let mut quote_seen = false;
    let mut seq = 0u64;
    let mut instrument = InstrumentId(0);
    let at = Timestamp(0);
    for e in events {
        instrument = e.instrument;
        seq = e.seq;
        if let Some(prev) = last_seq {
            gap |= e.seq > prev + 1;
        }
        last_seq = Some(e.seq);
        match e.kind {
            LobEventKind::Cancel => {
                cancel_seen = true;
            }
            LobEventKind::Quote => {
                quote_seen = true;
                match e.side {
                    LobSide::Bid => bids.push((e.price, e.qty)),
                    LobSide::Ask => asks.push((e.price, e.qty)),
                }
            }
            LobEventKind::Trade => {
                // Consume the displayed level at the print price (clamped);
                // hidden volume beyond it is untracked.
                let consume = |levels: &mut Vec<(f64, f64)>| {
                    if let Some((_, q)) = levels
                        .iter_mut()
                        .find(|(p, _)| (*p - e.price).abs() < 1e-12)
                    {
                        *q -= e.qty.min(*q);
                    }
                };
                match e.side {
                    LobSide::Bid => consume(&mut asks),
                    LobSide::Ask => consume(&mut bids),
                }
            }
        }
    }
    bids.retain(|(_, q)| *q > 1e-12);
    asks.retain(|(_, q)| *q > 1e-12);
    bids.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    asks.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let degraded = gap || cancel_seen || !quote_seen; // F-2: no Quote input degrades (v3 A-02)
    let mark = if degraded {
        Some(QualityMark {
            rule: "lob-rebuild".into(),
            disposition: Disposition::Downgraded,
            missing: None,
            source: SourceId(0),
            at,
        })
    } else {
        None
    };
    (
        OrderBookView {
            instrument,
            at,
            bids,
            asks,
            seq,
            mark,
        },
        degraded,
    )
}

/// Whether a snapshot is acceptable: valid levels on both sides and not
/// crossed (best_bid < best_ask). Auction/transition snapshots can be empty
/// or crossed; rejecting them keeps the previous state (v3 A-02, P7 F-1).
#[allow(dead_code)] // DEBT-040: executor contract surface pending wiring (B5)
pub fn snapshot_acceptable(bids: &[(f64, f64)], asks: &[(f64, f64)]) -> bool {
    let best_bid = bids
        .iter()
        .filter(|(p, q)| *p > 0.0 && *q > 1e-12)
        .map(|(p, _)| *p)
        .max_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let best_ask = asks
        .iter()
        .filter(|(p, q)| *p > 0.0 && *q > 1e-12)
        .map(|(p, _)| *p)
        .min_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    match (best_bid, best_ask) {
        (Some(bb), Some(ba)) => bb < ba,
        _ => false,
    }
}

/// Apply a snapshot, keeping the previous state when it is empty or crossed.
/// Returns `true` when applied.
#[allow(dead_code)] // DEBT-040: executor contract surface pending wiring (B5)
pub fn apply_snapshot(current: &mut OrderBookView, incoming: OrderBookView) -> bool {
    if snapshot_acceptable(&incoming.bids, &incoming.asks) {
        *current = incoming;
        true
    } else {
        false
    }
}

#[cfg(test)]
mod lane4_tests {
    use super::*;

    fn quote(side: LobSide, price: f64, qty: f64, seq: u64) -> RawQuote {
        RawQuote {
            kind: LobEventKind::Quote,
            instrument: InstrumentId(0),
            side,
            price,
            qty,
            seq,
        }
    }

    #[test]
    fn lob_rebuilt_from_raw_quote_events() {
        let events = vec![
            quote(LobSide::Bid, 9.9, 100.0, 1),
            quote(LobSide::Ask, 10.1, 200.0, 2),
            quote(LobSide::Bid, 9.8, 50.0, 4),
        ];
        let (view, gap) = rebuild(&events);
        assert!(gap, "seq jump 2 -> 4 must be flagged");
        assert!(view.mark.is_some(), "gap must degrade the mark");
        assert_eq!(view.bids[0], (9.9, 100.0));
        assert_eq!(view.asks[0], (10.1, 200.0));
        assert_eq!(view.seq, 4);
    }

    #[test]
    fn lob_seq_gap_degrades_mark() {
        let events = vec![
            quote(LobSide::Bid, 9.9, 100.0, 1),
            quote(LobSide::Ask, 10.1, 200.0, 2),
        ];
        let (view, degraded) = rebuild(&events);
        assert!(!degraded, "contiguous quotes are clean");
        assert!(view.mark.is_none());
        let gapped = vec![
            quote(LobSide::Bid, 9.9, 100.0, 1),
            quote(LobSide::Ask, 10.1, 200.0, 9),
        ];
        let (view2, d2) = rebuild(&gapped);
        assert!(d2);
        assert!(view2.mark.is_some(), "seq gap must degrade the mark");
    }

    #[test]
    fn lob_cancel_flags_degradation_not_matching() {
        // Cancel records (DEBT-029 ruling A) never mutate the book; they only
        // flag degradation.
        let events = vec![
            quote(LobSide::Bid, 9.9, 100.0, 1),
            RawQuote {
                kind: LobEventKind::Cancel,
                instrument: InstrumentId(0),
                side: LobSide::Bid,
                price: 9.9,
                qty: 40.0,
                seq: 2,
            },
            quote(LobSide::Ask, 10.1, 200.0, 3),
        ];
        let (view, degraded) = rebuild(&events);
        assert!(degraded, "cancel must flag degradation");
        assert_eq!(
            view.bids[0],
            (9.9, 100.0),
            "cancel must not remove the level"
        );
        assert!(view.mark.is_some());
    }

    #[test]
    fn lob_trade_consumes_displayed_level_clamped() {
        let events = vec![
            quote(LobSide::Ask, 10.1, 200.0, 1),
            RawQuote {
                kind: LobEventKind::Trade,
                instrument: InstrumentId(0),
                side: LobSide::Bid,
                price: 10.1,
                qty: 80.0,
                seq: 2,
            },
        ];
        let (view, _) = rebuild(&events);
        assert_eq!(view.asks[0], (10.1, 120.0), "trade consumes displayed qty");
        let big = vec![
            quote(LobSide::Ask, 10.1, 200.0, 1),
            RawQuote {
                kind: LobEventKind::Trade,
                instrument: InstrumentId(0),
                side: LobSide::Bid,
                price: 10.1,
                qty: 999.0,
                seq: 2,
            },
        ];
        let (view2, _) = rebuild(&big);
        assert!(view2.asks.is_empty(), "clamped at displayed quantity");
    }

    #[test]
    fn lob_empty_or_no_quote_degrades_mark() {
        // v3 A-02 (F-2): no Quote event at all -> empty book + degraded mark.
        let (view, degraded) = rebuild(&[]);
        assert!(degraded, "empty input must degrade");
        assert!(view.mark.is_some());
        let trade_only = vec![RawQuote {
            kind: LobEventKind::Trade,
            instrument: InstrumentId(0),
            side: LobSide::Bid,
            price: 10.1,
            qty: 5.0,
            seq: 1,
        }];
        let (view2, d2) = rebuild(&trade_only);
        assert!(d2, "trade-only stream has no Quote -> degrade");
        assert!(view2.mark.is_some());
        assert!(view2.asks.is_empty() && view2.bids.is_empty());
    }

    #[test]
    fn lob_snapshot_crossed_rejected_keeps_previous() {
        // v3 A-02 (F-1): crossed/empty snapshots are rejected and the
        // previous state is kept.
        let mut current = OrderBookView {
            instrument: InstrumentId(0),
            at: Timestamp(0),
            bids: vec![(9.9, 100.0)],
            asks: vec![(10.1, 200.0)],
            seq: 1,
            mark: None,
        };
        let crossed = OrderBookView {
            instrument: InstrumentId(0),
            at: Timestamp(2),
            bids: vec![(10.2, 100.0)],
            asks: vec![(10.1, 200.0)],
            seq: 2,
            mark: None,
        };
        assert!(!snapshot_acceptable(&crossed.bids, &crossed.asks));
        assert!(!apply_snapshot(&mut current, crossed));
        assert_eq!(current.seq, 1, "previous state kept after crossed snapshot");
        assert_eq!(current.bids[0], (9.9, 100.0));
        let empty = OrderBookView {
            instrument: InstrumentId(0),
            at: Timestamp(3),
            bids: vec![],
            asks: vec![],
            seq: 3,
            mark: None,
        };
        assert!(!apply_snapshot(&mut current, empty));
        assert_eq!(current.seq, 1, "previous state kept after empty snapshot");
        let good = OrderBookView {
            instrument: InstrumentId(0),
            at: Timestamp(4),
            bids: vec![(9.8, 50.0)],
            asks: vec![(10.2, 300.0)],
            seq: 4,
            mark: None,
        };
        assert!(apply_snapshot(&mut current, good));
        assert_eq!(current.seq, 4, "acceptable snapshot applied");
    }
}
