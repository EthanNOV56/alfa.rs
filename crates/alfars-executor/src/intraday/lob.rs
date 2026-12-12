//! Intraday L1/L2 depth-snapshot matching and deterministic L2/L3 FIFO `LimitOrderBook`.

use std::collections::{BTreeMap, HashMap, VecDeque};

use alfars_core::time::Date;

use super::index::{
    BookSide, IntradayMatchIndex, IntradayMatchMode, MboEvent, MboEventType, SnapshotBookEvent,
};
use super::types::{
    EPS, MAX_VWAP_SLICES, OUR_ORDER_ID, OrderFillResult, PRICE_TICK_SCALE, PRICE_TOL,
    compute_bps_breakdown, trim_buy_fills_to_cash_and_lot, trim_fills_to_lot,
};

fn snapshot_arrival_mid_and_touch(snap: &SnapshotBookEvent, side: BookSide) -> Option<(f64, f64)> {
    let best_bid = snap.bids.first().map(|l| l.price);
    let best_ask = snap.asks.first().map(|l| l.price);
    let mid = match (best_bid, best_ask) {
        (Some(b), Some(a)) => 0.5 * (b + a),
        (Some(b), None) => b,
        (None, Some(a)) => a,
        (None, None) => return None,
    };
    let touch = match side {
        BookSide::Buy => best_ask.unwrap_or(mid),
        BookSide::Sell => best_bid.unwrap_or(mid),
    };
    Some((mid, touch))
}

fn select_snapshot_indices(usable_len: usize, exec_field: &str) -> Vec<usize> {
    if usable_len == 0 {
        return Vec::new();
    }
    match exec_field.trim().to_ascii_lowercase().as_str() {
        "open" => vec![0],
        "close" => vec![usable_len.saturating_sub(1)],
        _ => {
            if usable_len == 1 {
                return vec![0];
            }
            let n_slices = usable_len.min(MAX_VWAP_SLICES);
            let mut indices = Vec::with_capacity(n_slices);
            let last = usable_len.saturating_sub(1);
            let denom = n_slices.saturating_sub(1).max(1);
            for k in 0..n_slices {
                let idx = (k.saturating_mul(last)) / denom;
                if indices.last().copied() != Some(idx) {
                    indices.push(idx);
                }
            }
            indices
        }
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "Internal snapshot order matcher threads book slice, cash, fee, multiplier, and lot constraints directly"
)]
pub(super) fn execute_snapshot_order(
    events: &[SnapshotBookEvent],
    side: BookSide,
    order_qty: f64,
    exec_field: &str,
    avail_cash: f64,
    buy_comm_rate: f64,
    buy_extra_rate: f64,
    min_commission: f64,
    contract_mult: f64,
    lot_size: Option<f64>,
) -> OrderFillResult {
    if order_qty <= EPS {
        return OrderFillResult::unfilled();
    }
    let usable: Vec<&SnapshotBookEvent> = events
        .iter()
        .filter(|e| !e.bids.is_empty() || !e.asks.is_empty())
        .collect();
    if usable.is_empty() {
        return OrderFillResult::unfilled();
    }

    let selected_idxs = select_snapshot_indices(usable.len(), exec_field);
    let Some(&first_idx) = selected_idxs.first() else {
        return OrderFillResult::unfilled();
    };
    let Some(&arrival_snap) = usable.get(first_idx) else {
        return OrderFillResult::unfilled();
    };
    let Some((arrival_mid, arrival_touch)) = snapshot_arrival_mid_and_touch(arrival_snap, side)
    else {
        return OrderFillResult::unfilled();
    };

    let n_slices = selected_idxs.len().max(1);
    let base_slice_qty = order_qty / (n_slices as f64);
    let mut carry_qty = 0.0_f64;
    let mut rem_cash = if side == BookSide::Buy {
        if avail_cash.is_finite() {
            avail_cash.max(0.0)
        } else {
            f64::INFINITY
        }
    } else {
        f64::INFINITY
    };
    let unit_mult = contract_mult.max(EPS);
    let fee_mult = 1.0 + (buy_comm_rate + buy_extra_rate).max(0.0);
    let mut segments: Vec<(f64, f64)> = Vec::new();
    let mut total_assigned = 0.0_f64;

    for (s_pos, &u_idx) in selected_idxs.iter().enumerate() {
        let Some(&snap) = usable.get(u_idx) else {
            continue;
        };
        let this_alloc = if s_pos + 1 == n_slices {
            (order_qty - total_assigned).max(0.0)
        } else {
            base_slice_qty
        };
        total_assigned += this_alloc;
        let mut target_slice = this_alloc + carry_qty;
        if target_slice <= EPS {
            continue;
        }

        match side {
            BookSide::Buy => {
                for lvl in &snap.asks {
                    if target_slice <= EPS || rem_cash <= EPS {
                        break;
                    }
                    if let Some(lu) = snap.limit_up
                        && lvl.price > lu + PRICE_TOL
                    {
                        continue;
                    }
                    let unit_cash = lvl.price * unit_mult * fee_mult;
                    let max_aff = if rem_cash.is_finite() {
                        (rem_cash / unit_cash).max(0.0)
                    } else {
                        f64::INFINITY
                    };
                    let take = target_slice.min(lvl.qty).min(max_aff);
                    if take <= EPS {
                        if max_aff <= EPS {
                            break;
                        }
                        continue;
                    }
                    segments.push((lvl.price, take));
                    target_slice -= take;
                    if rem_cash.is_finite() {
                        rem_cash = (rem_cash - take * unit_cash).max(0.0);
                    }
                }
            }
            BookSide::Sell => {
                for lvl in &snap.bids {
                    if target_slice <= EPS {
                        break;
                    }
                    if let Some(ld) = snap.limit_down
                        && lvl.price < ld - PRICE_TOL
                    {
                        continue;
                    }
                    let take = target_slice.min(lvl.qty);
                    if take <= EPS {
                        continue;
                    }
                    segments.push((lvl.price, take));
                    target_slice -= take;
                }
            }
        }
        carry_qty = target_slice.max(0.0);
    }

    let (filled_qty, raw_notional) = match side {
        BookSide::Buy => trim_buy_fills_to_cash_and_lot(
            &mut segments,
            lot_size,
            unit_mult,
            avail_cash,
            buy_comm_rate,
            buy_extra_rate,
            min_commission,
        ),
        BookSide::Sell => trim_fills_to_lot(&mut segments, lot_size),
    };
    if filled_qty <= EPS {
        return OrderFillResult::unfilled();
    }
    let fill_vwap = raw_notional / filled_qty;
    let filled_notional = raw_notional * unit_mult;
    let (spread_bps, impact_bps, total_bps) =
        compute_bps_breakdown(side, arrival_mid, arrival_touch, fill_vwap);
    OrderFillResult {
        filled_qty,
        filled_notional,
        spread_bps,
        impact_bps,
        total_bps,
    }
}

// ---------------------------------------------------------------------------
// Deterministic Price-Time FIFO Limit Order Book (LOB / MBO Replay)
// ---------------------------------------------------------------------------

#[inline]
fn price_to_ticks(price: f64) -> i64 {
    (price * PRICE_TICK_SCALE).round() as i64
}

#[inline]
fn ticks_to_price(ticks: i64) -> f64 {
    (ticks as f64) / PRICE_TICK_SCALE
}

#[derive(Debug, Clone, Copy)]
struct RestingOrder {
    order_id: u64,
    qty: f64,
    is_ours: bool,
}

#[derive(Debug, Clone, Copy)]
struct OrderLoc {
    side: BookSide,
    price_ticks: i64,
}

#[derive(Debug, Clone, Copy)]
struct OurRestingState {
    side: BookSide,
    price_ticks: i64,
    remaining_qty: f64,
}

#[derive(Default)]
struct LimitOrderBook {
    bids: BTreeMap<i64, VecDeque<RestingOrder>>,
    asks: BTreeMap<i64, VecDeque<RestingOrder>>,
    order_index: HashMap<u64, OrderLoc>,
    our_resting: Option<OurRestingState>,
}

impl LimitOrderBook {
    fn side_map(&self, side: BookSide) -> &BTreeMap<i64, VecDeque<RestingOrder>> {
        match side {
            BookSide::Buy => &self.bids,
            BookSide::Sell => &self.asks,
        }
    }

    fn side_map_mut(&mut self, side: BookSide) -> &mut BTreeMap<i64, VecDeque<RestingOrder>> {
        match side {
            BookSide::Buy => &mut self.bids,
            BookSide::Sell => &mut self.asks,
        }
    }

    fn best_bid_ticks(&self) -> Option<i64> {
        self.bids
            .iter()
            .rev()
            .find(|(_, q)| q.iter().any(|o| !o.is_ours && o.qty > EPS))
            .map(|(&p, _)| p)
    }

    fn best_ask_ticks(&self) -> Option<i64> {
        self.asks
            .iter()
            .find(|(_, q)| q.iter().any(|o| !o.is_ours && o.qty > EPS))
            .map(|(&p, _)| p)
    }

    fn has_any_market_depth(&self) -> bool {
        self.best_bid_ticks().is_some() || self.best_ask_ticks().is_some()
    }

    fn arrival_mid_and_touch(&self, side: BookSide) -> Option<(f64, f64)> {
        let bb = self.best_bid_ticks().map(ticks_to_price);
        let ba = self.best_ask_ticks().map(ticks_to_price);
        let mid = match (bb, ba) {
            (Some(b), Some(a)) => 0.5 * (b + a),
            (Some(b), None) => b,
            (None, Some(a)) => a,
            (None, None) => return None,
        };
        let touch = match side {
            BookSide::Buy => match ba {
                Some(a) if a >= mid => a,
                Some(_) | None => mid,
            },
            BookSide::Sell => match bb {
                Some(b) if b <= mid => b,
                Some(_) | None => mid,
            },
        };
        Some((mid, touch))
    }

    fn apply_add(&mut self, side: BookSide, price: f64, qty: f64, order_id: u64) {
        if !price.is_finite() || price <= 0.0 || !qty.is_finite() || qty <= EPS {
            return;
        }
        let ticks = price_to_ticks(price);
        if ticks <= 0 {
            return;
        }
        // If duplicate order_id exists, remove stale entry first.
        if order_id != 0 && order_id != OUR_ORDER_ID && self.order_index.contains_key(&order_id) {
            self.remove_order_by_id(order_id);
        }
        self.side_map_mut(side)
            .entry(ticks)
            .or_default()
            .push_back(RestingOrder {
                order_id,
                qty,
                is_ours: false,
            });
        if order_id != 0 && order_id != OUR_ORDER_ID {
            self.order_index.insert(
                order_id,
                OrderLoc {
                    side,
                    price_ticks: ticks,
                },
            );
        }
    }

    fn remove_order_by_id(&mut self, order_id: u64) -> Option<(OrderLoc, f64)> {
        let loc = self.order_index.remove(&order_id)?;
        let mut removed_qty = 0.0;
        let remove_level = if let Some(q) = self.side_map_mut(loc.side).get_mut(&loc.price_ticks) {
            if let Some(pos) = q.iter().position(|o| !o.is_ours && o.order_id == order_id)
                && let Some(removed) = q.remove(pos)
            {
                removed_qty = removed.qty;
            }
            q.is_empty()
        } else {
            false
        };
        if remove_level {
            self.side_map_mut(loc.side).remove(&loc.price_ticks);
        }
        Some((loc, removed_qty))
    }

    fn reduce_order_by_id(&mut self, order_id: u64, cancel_qty: f64) -> f64 {
        if order_id == 0 || order_id == OUR_ORDER_ID {
            return 0.0;
        }
        let Some(&loc) = self.order_index.get(&order_id) else {
            return 0.0;
        };
        let mut reduced = 0.0;
        let mut fully_removed = false;
        let remove_level = if let Some(q) = self.side_map_mut(loc.side).get_mut(&loc.price_ticks) {
            if let Some(pos) = q.iter().position(|o| !o.is_ours && o.order_id == order_id)
                && let Some(order) = q.get_mut(pos)
            {
                if cancel_qty <= EPS || cancel_qty + EPS >= order.qty {
                    reduced = order.qty;
                    q.remove(pos);
                    fully_removed = true;
                } else {
                    order.qty -= cancel_qty;
                    reduced = cancel_qty;
                }
            }
            q.is_empty()
        } else {
            false
        };
        if fully_removed {
            self.order_index.remove(&order_id);
        }
        if remove_level {
            self.side_map_mut(loc.side).remove(&loc.price_ticks);
        }
        reduced
    }

    fn apply_cancel(&mut self, ev: &MboEvent) {
        if ev.order_id != 0 {
            let _ = self.reduce_order_by_id(ev.order_id, ev.qty);
            return;
        }
        if let Some(side) = ev.side
            && ev.price.is_finite()
            && ev.price > 0.0
        {
            let ticks = price_to_ticks(ev.price);
            let mut rem = if ev.qty > EPS { ev.qty } else { f64::INFINITY };
            let mut removed_ids: Vec<u64> = Vec::new();
            let remove_level = if let Some(q) = self.side_map_mut(side).get_mut(&ticks) {
                let mut idx = 0usize;
                while idx < q.len() && rem > EPS {
                    let is_ours = q.get(idx).is_some_and(|o| o.is_ours);
                    if is_ours {
                        idx += 1;
                        continue;
                    }
                    let o_qty = q.get(idx).map(|o| o.qty).unwrap_or(0.0);
                    if o_qty <= rem + EPS {
                        if let Some(removed) = q.remove(idx) {
                            rem -= removed.qty;
                            if removed.order_id != 0 {
                                removed_ids.push(removed.order_id);
                            }
                        }
                    } else if let Some(order) = q.get_mut(idx) {
                        order.qty -= rem;
                        rem = 0.0;
                    }
                }
                q.is_empty()
            } else {
                false
            };
            for oid in removed_ids {
                self.order_index.remove(&oid);
            }
            if remove_level {
                self.side_map_mut(side).remove(&ticks);
            }
        }
    }

    fn apply_modify(&mut self, ev: &MboEvent) {
        if ev.order_id == 0 || ev.order_id == OUR_ORDER_ID {
            return;
        }
        if !ev.qty.is_finite() || ev.qty <= EPS {
            let _ = self.remove_order_by_id(ev.order_id);
            return;
        }
        let Some(&loc) = self.order_index.get(&ev.order_id) else {
            if let Some(side) = ev.side {
                self.apply_add(side, ev.price, ev.qty, ev.order_id);
            }
            return;
        };
        let new_ticks = if ev.price.is_finite() && ev.price > 0.0 {
            price_to_ticks(ev.price)
        } else {
            loc.price_ticks
        };
        let new_side = ev.side.unwrap_or(loc.side);

        // Preserve queue priority ONLY when side and price are unchanged and qty decreases.
        if new_side == loc.side && new_ticks == loc.price_ticks {
            let mut preserve_ok = false;
            if let Some(q) = self.side_map_mut(loc.side).get_mut(&loc.price_ticks)
                && let Some(order) = q
                    .iter_mut()
                    .find(|o| !o.is_ours && o.order_id == ev.order_id)
                && ev.qty <= order.qty + EPS
            {
                order.qty = ev.qty;
                preserve_ok = true;
            }
            if preserve_ok {
                return;
            }
        }

        // Otherwise remove and re-append at back of target level (loses queue priority).
        let _ = self.remove_order_by_id(ev.order_id);
        self.apply_add(new_side, ticks_to_price(new_ticks), ev.qty, ev.order_id);
    }

    /// Aggressively sweep opposite resting book levels (never touching `is_ours`).
    fn sweep_opposite(
        &mut self,
        side: BookSide,
        qty: f64,
        rem_cash: &mut f64,
        fee_mult: f64,
        segments: &mut Vec<(f64, f64)>,
    ) -> f64 {
        let mut remaining = qty;
        let opp_side = match side {
            BookSide::Buy => BookSide::Sell,
            BookSide::Sell => BookSide::Buy,
        };
        let price_keys: Vec<i64> = match opp_side {
            BookSide::Sell => self.asks.keys().copied().collect(),
            BookSide::Buy => self.bids.keys().rev().copied().collect(),
        };
        let mut empty_levels: Vec<i64> = Vec::new();
        let mut removed_ids: Vec<u64> = Vec::new();

        for ticks in price_keys {
            if remaining <= EPS || (side == BookSide::Buy && *rem_cash <= EPS) {
                break;
            }
            let lvl_px = ticks_to_price(ticks);
            if lvl_px <= EPS {
                continue;
            }
            if let Some(q) = self.side_map_mut(opp_side).get_mut(&ticks) {
                let mut idx = 0usize;
                while idx < q.len() && remaining > EPS {
                    let is_ours = q.get(idx).is_some_and(|o| o.is_ours);
                    if is_ours {
                        idx += 1;
                        continue;
                    }
                    let max_aff = if side == BookSide::Buy && rem_cash.is_finite() {
                        (*rem_cash / (lvl_px * fee_mult)).max(0.0)
                    } else {
                        f64::INFINITY
                    };
                    if side == BookSide::Buy && max_aff <= EPS {
                        break;
                    }
                    let o_qty = q.get(idx).map(|o| o.qty).unwrap_or(0.0);
                    let take = remaining.min(o_qty).min(max_aff);
                    if take <= EPS {
                        break;
                    }
                    segments.push((lvl_px, take));
                    remaining -= take;
                    if side == BookSide::Buy && rem_cash.is_finite() {
                        *rem_cash = (*rem_cash - take * lvl_px * fee_mult).max(0.0);
                    }
                    if o_qty <= take + EPS {
                        if let Some(removed) = q.remove(idx)
                            && removed.order_id != 0
                        {
                            removed_ids.push(removed.order_id);
                        }
                    } else if let Some(order) = q.get_mut(idx) {
                        order.qty -= take;
                        idx += 1;
                    }
                }
                if q.is_empty() {
                    empty_levels.push(ticks);
                }
            }
        }
        for oid in removed_ids {
            self.order_index.remove(&oid);
        }
        for ticks in empty_levels {
            self.side_map_mut(opp_side).remove(&ticks);
        }
        (qty - remaining).max(0.0)
    }

    fn place_our_passive(&mut self, side: BookSide, price_ticks: i64, qty: f64) {
        if qty <= EPS || price_ticks <= 0 {
            return;
        }
        self.side_map_mut(side)
            .entry(price_ticks)
            .or_default()
            .push_back(RestingOrder {
                order_id: OUR_ORDER_ID,
                qty,
                is_ours: true,
            });
        self.our_resting = Some(OurRestingState {
            side,
            price_ticks,
            remaining_qty: qty,
        });
    }

    fn record_our_passive_fill(
        &mut self,
        fill_qty: f64,
        rem_cash: &mut f64,
        fee_mult: f64,
        segments: &mut Vec<(f64, f64)>,
    ) {
        let Some(our) = self.our_resting else {
            return;
        };
        let px = ticks_to_price(our.price_ticks);
        if px <= EPS || fill_qty <= EPS {
            return;
        }
        let max_aff = if our.side == BookSide::Buy && rem_cash.is_finite() {
            (*rem_cash / (px * fee_mult)).max(0.0)
        } else {
            f64::INFINITY
        };
        let actual_fill = fill_qty.min(our.remaining_qty).min(max_aff);
        if actual_fill <= EPS {
            return;
        }
        segments.push((px, actual_fill));
        if our.side == BookSide::Buy && rem_cash.is_finite() {
            *rem_cash = (*rem_cash - actual_fill * px * fee_mult).max(0.0);
        }
        let new_rem = (our.remaining_qty - actual_fill).max(0.0);
        let remove_level = if let Some(q) = self.side_map_mut(our.side).get_mut(&our.price_ticks) {
            if let Some(pos) = q.iter().position(|o| o.is_ours) {
                if new_rem <= EPS {
                    q.remove(pos);
                } else if let Some(slot) = q.get_mut(pos) {
                    slot.qty = new_rem;
                }
            }
            q.is_empty()
        } else {
            false
        };
        if remove_level {
            self.side_map_mut(our.side).remove(&our.price_ticks);
        }
        if new_rem <= EPS {
            self.our_resting = None;
        } else {
            self.our_resting = Some(OurRestingState {
                side: our.side,
                price_ticks: our.price_ticks,
                remaining_qty: new_rem,
            });
        }
    }

    fn apply_trade(
        &mut self,
        ev: &MboEvent,
        rem_cash: &mut f64,
        fee_mult: f64,
        segments: &mut Vec<(f64, f64)>,
    ) {
        if !ev.qty.is_finite() || ev.qty <= EPS {
            return;
        }
        let trade_ticks = if ev.price.is_finite() && ev.price > 0.0 {
            price_to_ticks(ev.price)
        } else {
            0
        };
        let mut handled_bid_oid = false;
        let mut handled_ask_oid = false;
        let mut handled_anon_level = false;

        if let Some(our) = self.our_resting {
            let traded_through = match our.side {
                BookSide::Buy => trade_ticks > 0 && trade_ticks < our.price_ticks,
                BookSide::Sell => trade_ticks > our.price_ticks,
            };
            if traded_through {
                self.record_our_passive_fill(ev.qty, rem_cash, fee_mult, segments);
            } else if trade_ticks == our.price_ticks {
                let passive_oid = match our.side {
                    BookSide::Buy => ev.bid_order_id,
                    BookSide::Sell => ev.ask_order_id,
                };
                let passive_oid_rests_at_our_level = passive_oid != 0
                    && self.order_index.get(&passive_oid).is_some_and(|loc| {
                        loc.side == our.side && loc.price_ticks == our.price_ticks
                    });
                let hits_our_passive_side = match our.side {
                    BookSide::Buy => {
                        ev.side == Some(BookSide::Sell)
                            || passive_oid_rests_at_our_level
                            || (ev.side.is_none()
                                && (passive_oid != 0
                                    || self.best_bid_ticks().is_none_or(|b| b <= our.price_ticks)))
                    }
                    BookSide::Sell => {
                        ev.side == Some(BookSide::Buy)
                            || passive_oid_rests_at_our_level
                            || (ev.side.is_none()
                                && (passive_oid != 0
                                    || self.best_ask_ticks().is_none_or(|a| a >= our.price_ticks)))
                    }
                };
                if hits_our_passive_side {
                    let (our_pos_opt, queue_ahead, target_pos_opt) =
                        match self.side_map(our.side).get(&our.price_ticks) {
                            Some(q) => {
                                let our_pos = q.iter().position(|o| o.is_ours);
                                let ahead: f64 = match our_pos {
                                    Some(p) => {
                                        q.iter().take(p).filter(|o| !o.is_ours).map(|o| o.qty).sum()
                                    }
                                    None => 0.0,
                                };
                                let t_pos = if passive_oid != 0 {
                                    q.iter()
                                        .position(|o| !o.is_ours && o.order_id == passive_oid)
                                } else {
                                    None
                                };
                                (our_pos, ahead, t_pos)
                            }
                            None => (None, 0.0, None),
                        };

                    if let Some(our_pos) = our_pos_opt {
                        match target_pos_opt {
                            Some(t_pos) if t_pos < our_pos => {
                                // Trade consumed a resting order strictly ahead of us.
                                let consumed = self.reduce_order_by_id(passive_oid, ev.qty);
                                if our.side == BookSide::Buy {
                                    handled_bid_oid = true;
                                } else {
                                    handled_ask_oid = true;
                                }
                                let spillover = (ev.qty - consumed).max(0.0);
                                if spillover > EPS && queue_ahead - consumed <= EPS {
                                    self.record_our_passive_fill(
                                        spillover, rem_cash, fee_mult, segments,
                                    );
                                }
                            }
                            Some(_) => {
                                // Trade matched an order behind us in historical data; fill us if
                                // we are at the front of the queue (`queue_ahead == 0`).
                                let _ = self.reduce_order_by_id(passive_oid, ev.qty);
                                if our.side == BookSide::Buy {
                                    handled_bid_oid = true;
                                } else {
                                    handled_ask_oid = true;
                                }
                                if queue_ahead <= EPS {
                                    self.record_our_passive_fill(
                                        ev.qty, rem_cash, fee_mult, segments,
                                    );
                                }
                            }
                            None => {
                                // Anonymous trade or pre-session order ID: consume front-to-back
                                // through `queue_ahead`, then fill our resting order.
                                let mut rem_trade = ev.qty;
                                let mut removed_ids: Vec<u64> = Vec::new();
                                if let Some(q) =
                                    self.side_map_mut(our.side).get_mut(&our.price_ticks)
                                {
                                    while rem_trade > EPS {
                                        let front_is_ours = q.front().is_some_and(|o| o.is_ours);
                                        if front_is_ours || q.is_empty() {
                                            break;
                                        }
                                        let front_qty = q.front().map(|o| o.qty).unwrap_or(0.0);
                                        if front_qty <= rem_trade + EPS {
                                            if let Some(removed) = q.pop_front() {
                                                rem_trade -= removed.qty;
                                                if removed.order_id != 0 {
                                                    removed_ids.push(removed.order_id);
                                                }
                                            }
                                        } else if let Some(front) = q.front_mut() {
                                            front.qty -= rem_trade;
                                            rem_trade = 0.0;
                                        }
                                    }
                                }
                                for oid in removed_ids {
                                    self.order_index.remove(&oid);
                                }
                                if rem_trade > EPS {
                                    self.record_our_passive_fill(
                                        rem_trade, rem_cash, fee_mult, segments,
                                    );
                                }
                                handled_anon_level = true;
                            }
                        }
                    }
                }
            }
        }

        // Keep historical market book synchronized for all referenced resting IDs.
        if ev.bid_order_id != 0 && !handled_bid_oid {
            let _ = self.reduce_order_by_id(ev.bid_order_id, ev.qty);
        }
        if ev.ask_order_id != 0 && !handled_ask_oid {
            let _ = self.reduce_order_by_id(ev.ask_order_id, ev.qty);
        }
        if ev.bid_order_id == 0 && ev.ask_order_id == 0 && !handled_anon_level && trade_ticks > 0 {
            let passive_side = match ev.side {
                Some(BookSide::Buy) => Some(BookSide::Sell),
                Some(BookSide::Sell) => Some(BookSide::Buy),
                None => None,
            };
            if let Some(p_side) = passive_side {
                let mut rem = ev.qty;
                let mut removed_ids: Vec<u64> = Vec::new();
                let remove_level = if let Some(q) = self.side_map_mut(p_side).get_mut(&trade_ticks)
                {
                    let mut idx = 0usize;
                    while idx < q.len() && rem > EPS {
                        if q.get(idx).is_some_and(|o| o.is_ours) {
                            idx += 1;
                            continue;
                        }
                        let o_qty = q.get(idx).map(|o| o.qty).unwrap_or(0.0);
                        if o_qty <= rem + EPS {
                            if let Some(removed) = q.remove(idx) {
                                rem -= removed.qty;
                                if removed.order_id != 0 {
                                    removed_ids.push(removed.order_id);
                                }
                            }
                        } else if let Some(order) = q.get_mut(idx) {
                            order.qty -= rem;
                            rem = 0.0;
                        }
                    }
                    q.is_empty()
                } else {
                    false
                };
                for oid in removed_ids {
                    self.order_index.remove(&oid);
                }
                if remove_level {
                    self.side_map_mut(p_side).remove(&trade_ticks);
                }
            }
        }
    }

    fn apply_event(
        &mut self,
        ev: &MboEvent,
        rem_cash: &mut f64,
        fee_mult: f64,
        segments: &mut Vec<(f64, f64)>,
    ) {
        match ev.event_type {
            MboEventType::Add => {
                if let Some(side) = ev.side {
                    self.apply_add(side, ev.price, ev.qty, ev.order_id);
                }
            }
            MboEventType::Cancel => self.apply_cancel(ev),
            MboEventType::Modify => self.apply_modify(ev),
            MboEventType::Trade => self.apply_trade(ev, rem_cash, fee_mult, segments),
        }
    }
}

fn find_lob_opening_inject_idx(events: &[MboEvent]) -> usize {
    let has_bids = events.iter().any(|e| {
        e.event_type == MboEventType::Add && e.side == Some(BookSide::Buy) && e.price > 0.0
    });
    let has_asks = events.iter().any(|e| {
        e.event_type == MboEventType::Add && e.side == Some(BookSide::Sell) && e.price > 0.0
    });
    let expect_two_sided = has_bids && has_asks;

    let mut seen_bid = false;
    let mut seen_ask = false;
    let mut seen_any = false;

    for (idx, ev) in events.iter().enumerate() {
        let ready = if expect_two_sided {
            seen_bid && seen_ask
        } else {
            seen_any
        };
        if ev.event_type != MboEventType::Add && ready {
            return idx;
        }
        if ev.event_type == MboEventType::Trade && seen_any {
            return idx;
        }
        if ev.event_type == MboEventType::Add && ev.price > 0.0 && ev.qty > EPS {
            seen_any = true;
            if ev.side == Some(BookSide::Buy) {
                seen_bid = true;
            } else if ev.side == Some(BookSide::Sell) {
                seen_ask = true;
            }
        }
    }
    events.len()
}

fn lob_reference_price(events: &[MboEvent]) -> Option<f64> {
    let inject_idx = find_lob_opening_inject_idx(events);
    let mut book = LimitOrderBook::default();
    let mut dummy_cash = f64::INFINITY;
    let mut dummy_segs = Vec::new();
    for ev in events.iter().take(inject_idx) {
        book.apply_event(ev, &mut dummy_cash, 1.0, &mut dummy_segs);
    }
    if let Some((mid, _)) = book.arrival_mid_and_touch(BookSide::Buy) {
        return Some(mid);
    }
    events
        .iter()
        .find(|e| e.price.is_finite() && e.price > 0.0)
        .map(|e| e.price)
}

#[allow(
    clippy::too_many_arguments,
    reason = "Internal LOB order matcher threads MBO stream, cash, fee, multiplier, and lot parameters directly"
)]
pub(super) fn execute_lob_order(
    events: &[MboEvent],
    side: BookSide,
    order_qty: f64,
    exec_field: &str,
    avail_cash: f64,
    buy_comm_rate: f64,
    buy_extra_rate: f64,
    min_commission: f64,
    contract_mult: f64,
    lot_size: Option<f64>,
) -> OrderFillResult {
    if events.is_empty() || order_qty <= EPS {
        return OrderFillResult::unfilled();
    }
    let open_idx = find_lob_opening_inject_idx(events);
    let field_lower = exec_field.trim().to_ascii_lowercase();
    let inject_idx = match field_lower.as_str() {
        "close" => open_idx.max((events.len().saturating_mul(9)) / 10),
        _ => open_idx,
    };
    let passive_first = field_lower == "vwap";

    let mut book = LimitOrderBook::default();
    let mut rem_cash = if side == BookSide::Buy {
        if avail_cash.is_finite() {
            avail_cash.max(0.0)
        } else {
            f64::INFINITY
        }
    } else {
        f64::INFINITY
    };
    let unit_mult = contract_mult.max(EPS);
    let cash_price_scale = unit_mult * (1.0 + (buy_comm_rate + buy_extra_rate).max(0.0));
    let mut segments: Vec<(f64, f64)> = Vec::new();

    // Replay pre-injection MBO events to construct the causal book state.
    for ev in events.iter().take(inject_idx) {
        book.apply_event(ev, &mut rem_cash, cash_price_scale, &mut segments);
    }

    if !book.has_any_market_depth() {
        // Advance until first valid resting order forms if pre-injection events cleared the book.
        let mut cursor = inject_idx;
        while cursor < events.len() && !book.has_any_market_depth() {
            if let Some(ev) = events.get(cursor) {
                book.apply_event(ev, &mut rem_cash, cash_price_scale, &mut segments);
            }
            cursor += 1;
        }
        return finish_lob_after_injection(
            &mut book,
            events,
            cursor,
            side,
            order_qty,
            passive_first,
            &mut rem_cash,
            avail_cash,
            buy_comm_rate,
            buy_extra_rate,
            min_commission,
            unit_mult,
            cash_price_scale,
            lot_size,
            &mut segments,
        );
    }

    finish_lob_after_injection(
        &mut book,
        events,
        inject_idx,
        side,
        order_qty,
        passive_first,
        &mut rem_cash,
        avail_cash,
        buy_comm_rate,
        buy_extra_rate,
        min_commission,
        unit_mult,
        cash_price_scale,
        lot_size,
        &mut segments,
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "Internal LOB post-injection continuation threads mutable book, event stream, cash, fee, and segment accumulators"
)]
fn finish_lob_after_injection(
    book: &mut LimitOrderBook,
    events: &[MboEvent],
    inject_idx: usize,
    side: BookSide,
    order_qty: f64,
    passive_first: bool,
    rem_cash: &mut f64,
    avail_cash: f64,
    buy_comm_rate: f64,
    buy_extra_rate: f64,
    min_commission: f64,
    unit_mult: f64,
    cash_price_scale: f64,
    lot_size: Option<f64>,
    segments: &mut Vec<(f64, f64)>,
) -> OrderFillResult {
    let Some((arrival_mid, arrival_touch)) = book.arrival_mid_and_touch(side) else {
        return OrderFillResult::unfilled();
    };

    let mut remaining = order_qty;
    let own_touch_ticks = match side {
        BookSide::Buy => book.best_bid_ticks(),
        BookSide::Sell => book.best_ask_ticks(),
    };
    let opp_touch_ticks = match side {
        BookSide::Buy => book.best_ask_ticks(),
        BookSide::Sell => book.best_bid_ticks(),
    };

    if passive_first {
        // Passive-first FIFO queue replay at own-side touch (or aggressive if own side is empty).
        if let Some(rest_ticks) = own_touch_ticks {
            book.place_our_passive(side, rest_ticks, remaining);
        } else if opp_touch_ticks.is_some() {
            let filled = book.sweep_opposite(side, remaining, rem_cash, cash_price_scale, segments);
            let leftover = (remaining - filled).max(0.0);
            if leftover > EPS {
                let rest_ticks = opp_touch_ticks.unwrap_or_else(|| price_to_ticks(arrival_mid));
                book.place_our_passive(side, rest_ticks, leftover);
            }
        }
    } else {
        // Aggressive crossing sweeps opposite levels immediately; any unfilled remainder rests
        // passively at touch behind existing queue ahead.
        if opp_touch_ticks.is_some() {
            let filled = book.sweep_opposite(side, remaining, rem_cash, cash_price_scale, segments);
            remaining = (remaining - filled).max(0.0);
        }
        if remaining > EPS {
            let rest_ticks = own_touch_ticks
                .or(opp_touch_ticks)
                .unwrap_or_else(|| price_to_ticks(arrival_mid));
            book.place_our_passive(side, rest_ticks, remaining);
        }
    }

    // Replay remaining session events through session close.
    for ev in events.iter().skip(inject_idx) {
        if book.our_resting.is_none() {
            break;
        }
        book.apply_event(ev, rem_cash, cash_price_scale, segments);
    }

    let (filled_qty, raw_notional) = match side {
        BookSide::Buy => trim_buy_fills_to_cash_and_lot(
            segments,
            lot_size,
            unit_mult,
            avail_cash,
            buy_comm_rate,
            buy_extra_rate,
            min_commission,
        ),
        BookSide::Sell => trim_fills_to_lot(segments, lot_size),
    };
    if filled_qty <= EPS {
        return OrderFillResult::unfilled();
    }
    let fill_vwap = raw_notional / filled_qty;
    let filled_notional = raw_notional * unit_mult;
    let (spread_bps, impact_bps, total_bps) =
        compute_bps_breakdown(side, arrival_mid, arrival_touch, fill_vwap);
    OrderFillResult {
        filled_qty,
        filled_notional,
        spread_bps,
        impact_bps,
        total_bps,
    }
}

// ---------------------------------------------------------------------------
// Public Rebalance Step Entrypoints
// ---------------------------------------------------------------------------

pub(super) fn session_ref_price(
    index: &IntradayMatchIndex,
    exec_date: Date,
    symbol: &str,
    exec_field: &str,
    fallback_px: f64,
) -> (bool, Option<f64>) {
    if index.has_session(exec_date, symbol) {
        match index.mode() {
            IntradayMatchMode::Snapshot => {
                if let Some(evts) = index.snapshot_events(exec_date, symbol) {
                    let usable: Vec<&SnapshotBookEvent> = evts
                        .iter()
                        .filter(|e| !e.bids.is_empty() || !e.asks.is_empty())
                        .collect();
                    let idxs = select_snapshot_indices(usable.len(), exec_field);
                    let mid_opt = idxs
                        .first()
                        .and_then(|&idx| usable.get(idx))
                        .and_then(|snap| snapshot_arrival_mid_and_touch(snap, BookSide::Buy))
                        .map(|(mid, _)| mid);
                    if let Some(mid) = mid_opt
                        && mid.is_finite()
                        && mid > EPS
                    {
                        return (true, Some(mid));
                    }
                }
            }
            IntradayMatchMode::Lob => {
                if let Some(evts) = index.mbo_events(exec_date, symbol)
                    && !evts.is_empty()
                    && let Some(mid) = lob_reference_price(evts)
                    && mid.is_finite()
                    && mid > EPS
                {
                    return (true, Some(mid));
                }
            }
        }
    }
    let fb = (fallback_px.is_finite() && fallback_px > EPS).then_some(fallback_px);
    (false, fb)
}
