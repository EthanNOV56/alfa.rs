//! Algo execution and rebalance axis (executor-surface §1.2; algo algo-schedule
//! v3, cr-l4-017). Child-order splitting (TWAP/VWAP/Participation/CloseAuction/
//! Transfer), deviation dispositions and TTL/chase semantics are implemented on
//! the internal face; the pub `advance` contract stays unchanged (market
//! volume / fills injection via `advance_with`, DEBT-047 for event wiring).

use crate::error::ExecError;
use crate::matching::DeadlinePolicy;
use crate::order::{Order, OrderId, OrderSide};
use crate::{Fill, FillStatus};
use alfars_core::time::{Duration, Timestamp};
use std::collections::{HashMap, VecDeque};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AlgoKind {
    TWAP,
    VWAP,
    Participation,
    CloseAuction,
    Transfer,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Urgency {
    Low,
    Normal,
    High,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviationPolicy {
    FollowSchedule,
    Stretch,
    Abort,
    Replan,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ScheduleToken {
    pub weekday: String,
    pub time: String,
}

impl ScheduleToken {
    /// Three-token syntax is frozen: `every <Weekday> <HH:MM>` (I-16).
    pub fn new(weekday: String, time: String) -> Result<Self, ExecError> {
        let spec = format!("every {weekday} {time}");
        let tokens: Vec<&str> = spec.split_whitespace().collect();
        if tokens.len() != 3 || tokens[0] != "every" {
            return Err(ExecError::InvalidTarget);
        }
        let parts: Vec<&str> = time.split(':').collect();
        if parts.len() != 2 {
            return Err(ExecError::InvalidTarget);
        }
        let h: u32 = parts[0].parse().map_err(|_| ExecError::InvalidTarget)?;
        let m: u32 = parts[1].parse().map_err(|_| ExecError::InvalidTarget)?;
        if h > 23 || m > 59 {
            return Err(ExecError::InvalidTarget);
        }
        Ok(Self { weekday, time })
    }

    pub fn minutes(&self) -> Option<u32> {
        let parts: Vec<&str> = self.time.split(':').collect();
        let h: u32 = parts.first()?.parse().ok()?;
        let m: u32 = parts.get(1)?.parse().ok()?;
        Some(h * 60 + m)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ScheduleDecl {
    pub session_hours_only: bool,
    pub tokens: Vec<ScheduleToken>,
    pub split_preserves_order_and_index: bool,
}

impl ScheduleDecl {
    pub fn new(tokens: Vec<ScheduleToken>) -> Self {
        Self {
            session_hours_only: true,
            tokens,
            split_preserves_order_and_index: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct AlgoSpec {
    pub kind: AlgoKind,
    pub urgency: Urgency,
    pub schedule: ScheduleDecl,
    pub price_limit: Option<f64>,
    pub ttl: Option<Duration>,
    pub deviation_policy: DeviationPolicy,
    pub close_auction_participation: Option<f64>,
    // P8 initial-layer finalized fields (cr-l4-017 A-09; the spec revision list follows the P8 acceptance record):
    pub slice_count: Option<usize>, // None = schedule token count (exactly 1 slice per token period)
    pub deviation_threshold: Option<f64>, // None = 0.2
    pub chase_offset_bps: Option<f64>, // None = 0 (no price chasing)
    pub vwap_profile: Option<Vec<f64>>, // None or Σ=0 -> TWAP degradation
    pub participation_ratio: Option<f64>, // Participation per-step max_ratio; None = 0.1 (legacy default, regression lower bound)
}

impl AlgoSpec {
    /// Defaults declared by cr-l4-017 A-09.
    pub fn effective_slice_count(&self) -> usize {
        self.slice_count
            .unwrap_or(self.schedule.tokens.len().max(1))
    }

    pub fn effective_deviation_threshold(&self) -> f64 {
        self.deviation_threshold.unwrap_or(0.2)
    }

    pub fn effective_chase_offset_bps(&self) -> f64 {
        self.chase_offset_bps.unwrap_or(0.0)
    }

    pub fn effective_close_participation(&self) -> f64 {
        self.close_auction_participation.unwrap_or(1.0)
    }

    pub fn effective_participation_ratio(&self) -> f64 {
        self.participation_ratio.unwrap_or(0.1)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct OrderIntent {
    pub instrument: alfars_core::ids::InstrumentId,
    pub qty: f64,
    pub limit_price: Option<f64>,
    pub at: Timestamp,
    pub urgency: Urgency,
}

#[derive(Debug, Clone, PartialEq)]
pub struct OrderFlowPlan {
    pub parent: OrderId,
    pub children: Vec<OrderIntent>,
    pub schedule: ScheduleDecl,
    pub deviation_policy: DeviationPolicy,
    pub ttl: Option<Duration>,
}

#[derive(Debug, Clone, PartialEq)]
enum DeviationDisposition {
    Follow,
    Stretch(Vec<OrderIntent>),
    Abort,
    Replan,
}

#[derive(Debug, Clone)]
struct RuntimeState {
    spec: AlgoSpec,
    children: VecDeque<OrderIntent>,
    next_index: usize,
    filled: f64,
    chase_count: usize,
    side: OrderSide,
    instrument: alfars_core::ids::InstrumentId,
    terminated: bool,
    replan_required: bool,
}

pub struct AlgoRuntime {
    deadline: DeadlinePolicy,
    states: HashMap<OrderId, RuntimeState>,
}

impl AlgoRuntime {
    pub fn new() -> Self {
        Self::new_with_deadline(DeadlinePolicy::Carry)
    }

    /// TTL disposition source = `MatchingDecl.deadline_policy` (cr-l4-017
    /// A-06); injected on the internal face until ExecSession wiring.
    pub fn new_with_deadline(policy: DeadlinePolicy) -> Self {
        Self {
            deadline: policy,
            states: HashMap::new(),
        }
    }

    pub fn start(&mut self, parent: &Order, spec: &AlgoSpec) -> Result<OrderFlowPlan, ExecError> {
        if spec.kind == AlgoKind::Transfer {
            return Err(ExecError::InvalidTarget);
        }
        self.start_inner(parent, spec, None)
    }

    /// Internal face: Transfer legs (sell-then-buy, cr-l4-017 A-04) are
    /// supplied here; pub `start` rejects Transfer until leg wiring lands
    /// (DEBT-047).
    #[allow(dead_code)] // DEBT-040: executor contract surface pending wiring (B5)
    pub fn start_with_legs(
        &mut self,
        parent: &Order,
        spec: &AlgoSpec,
        legs: Vec<(OrderSide, f64)>,
    ) -> Result<OrderFlowPlan, ExecError> {
        self.start_inner(parent, spec, Some(legs))
    }

    fn start_inner(
        &mut self,
        parent: &Order,
        spec: &AlgoSpec,
        legs: Option<Vec<(OrderSide, f64)>>,
    ) -> Result<OrderFlowPlan, ExecError> {
        if spec.schedule.tokens.is_empty() && spec.kind != AlgoKind::CloseAuction {
            return Err(ExecError::InvalidTarget);
        }
        if spec.kind == AlgoKind::Participation {
            // Participation children are emitted per market-volume step in
            // `advance_with`; the plan records the parent quantity.
        }
        let children = build_children(parent, spec, legs);
        let plan = OrderFlowPlan {
            parent: parent.id,
            children: children.clone(),
            schedule: spec.schedule.clone(),
            deviation_policy: spec.deviation_policy,
            ttl: spec.ttl,
        };
        self.states.insert(
            parent.id,
            RuntimeState {
                spec: spec.clone(),
                children: children.into(),
                next_index: 0,
                filled: 0.0,
                chase_count: 0,
                side: parent.side,
                instrument: parent.instrument,
                terminated: false,
                replan_required: false,
            },
        );
        Ok(plan)
    }

    pub fn advance(
        &mut self,
        plan: &OrderFlowPlan,
        at: Timestamp,
    ) -> Result<Vec<OrderIntent>, ExecError> {
        self.advance_with(plan, at, &[], None)
    }

    /// Internal face: inject fills (actual cumulative fills for deviation
    /// tracking) and the current market volume (Participation steps) /
    /// quote (chase). Event-driven wiring lands with DEBT-047.
    pub fn advance_with(
        &mut self,
        plan: &OrderFlowPlan,
        at: Timestamp,
        fills: &[Fill],
        market: Option<(f64, Option<f64>)>,
    ) -> Result<Vec<OrderIntent>, ExecError> {
        let Some(state) = self.states.get_mut(&plan.parent) else {
            return Err(ExecError::UnknownOrder);
        };
        if state.terminated {
            return Ok(Vec::new());
        }
        if state.replan_required {
            return Err(ExecError::Internal("replan required: call start".into()));
        }
        state.filled += fills
            .iter()
            .filter(|f| matches!(f.status, FillStatus::Filled | FillStatus::Partial { .. }))
            .map(|f| f.filled_qty.abs())
            .sum::<f64>();

        let mut out: Vec<OrderIntent> = Vec::new();
        // Participation: emit one step per market-volume update.
        if state.spec.kind == AlgoKind::Participation {
            if let Some((volume, _)) = market {
                let ratio = state.spec.effective_participation_ratio();
                let parent_qty = plan.children.first().map(|c| c.qty).unwrap_or(0.0);
                let remaining = parent_qty - state.filled;
                let step = remaining.min(volume * ratio);
                if step > 1e-12 {
                    let instrument = plan
                        .children
                        .first()
                        .map(|c| c.instrument)
                        .unwrap_or(state.instrument);
                    out.push(OrderIntent {
                        instrument,
                        qty: step,
                        limit_price: state.spec.price_limit,
                        at,
                        urgency: state.spec.urgency,
                    });
                    state.filled += step;
                }
            }
            return Ok(out);
        }

        // Deadline/TTL: drop expired children per the injected policy.
        if let Some(ttl) = plan.ttl {
            let mut kept = VecDeque::new();
            while let Some(front) = state.children.pop_front() {
                if at.0 >= front.at.0 + ttl.0 {
                    match self.deadline {
                        DeadlinePolicy::Cancel | DeadlinePolicy::Expire => {}
                        DeadlinePolicy::Carry => kept.push_back(front),
                        DeadlinePolicy::Downgrade => {
                            // F-5: downgrade semantics on the intent face:
                            // the expired child is kept but drops to market
                            // (limit price removed), not a silent carry.
                            let mut degraded = front;
                            degraded.limit_price = None;
                            kept.push_back(degraded);
                        }
                    }
                } else {
                    kept.push_back(front);
                }
            }
            state.children = kept;
        }

        // Chase: adjust upcoming limit prices when a quote is provided.
        if let (Some(quote), Some(limit)) = (market.and_then(|(_, q)| q), state.spec.price_limit) {
            let offset_bps = state.spec.effective_chase_offset_bps();
            if offset_bps > 0.0 && state.chase_count < 1 {
                let dev_bps = (quote - limit).abs() / limit.abs().max(1e-12) * 10_000.0;
                if dev_bps > offset_bps {
                    let offset = limit * offset_bps / 10_000.0;
                    let new_limit = match state.side {
                        OrderSide::Buy => limit + offset,
                        OrderSide::Sell => limit - offset,
                    };
                    for intent in state.children.iter_mut() {
                        intent.limit_price = Some(new_limit);
                    }
                    state.chase_count += 1;
                }
            }
        }

        // Deviation disposition is evaluated before emitting (plan curve vs
        // cumulative fills); Abort/Replan stop emission, Stretch replaces
        // the remaining children.
        if state.next_index > 0 {
            let disposition = evaluate_deviation(&state.spec, state.filled, plan, state.next_index);
            match disposition {
                DeviationDisposition::Follow => {}
                DeviationDisposition::Stretch(new_children) => {
                    state.children = new_children.into();
                }
                DeviationDisposition::Abort => {
                    state.terminated = true;
                    state.children.clear();
                }
                DeviationDisposition::Replan => {
                    state.replan_required = true;
                    state.children.clear();
                }
            }
        }
        if state.replan_required {
            return Err(ExecError::Internal("replan required: call start".into()));
        }

        // Emit due children.
        while let Some(intent) = state.children.pop_front() {
            if intent.at.0 > at.0 {
                state.children.push_front(intent);
                break;
            }
            out.push(intent);
        }
        state.next_index += out.len();
        Ok(out)
    }

    pub fn complete(&mut self, plan: &OrderFlowPlan) -> Result<(), ExecError> {
        self.states
            .remove(&plan.parent)
            .ok_or(ExecError::UnknownOrder)?;
        Ok(())
    }
}

impl Default for AlgoRuntime {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// splitting kernels (cr-l4-017 A-04/A-07/A-08)
// ---------------------------------------------------------------------------

/// TWAP: equal slices, remainder distributed in arrival order; zero-qty
/// slices produce no child (A-04/F-1-r2).
pub fn twap_split(qty: f64, slices: usize) -> Vec<f64> {
    if slices == 0 || qty <= 1e-12 {
        return Vec::new();
    }
    let base = (qty / slices as f64).floor();
    let rem = (qty - base * slices as f64).round() as usize;
    let mut out = Vec::with_capacity(slices);
    for i in 0..slices {
        let q = base + if i < rem { 1.0 } else { 0.0 };
        if q > 1e-12 {
            out.push(q);
        }
    }
    out
}

/// VWAP: proportional to the profile; remainder only among positive-weight
/// slices in arrival order; zero-weight slices produce no child. A profile
/// that is missing or sums to zero degrades to TWAP (cr-l4-017 A-04/F-1-r2).
pub fn vwap_split(qty: f64, profile: &[f64]) -> Vec<f64> {
    let total: f64 = profile.iter().sum();
    if total <= 1e-12 {
        return twap_split(qty, profile.len().max(1));
    }
    let weights: Vec<f64> = profile.iter().map(|w| w / total).collect();
    let mut allocs: Vec<f64> = weights.iter().map(|w| (qty * w).floor()).collect();
    let mut remainder = (qty - allocs.iter().sum::<f64>()).round() as i64;
    for (i, a) in allocs.iter_mut().enumerate() {
        if remainder <= 0 {
            break;
        }
        if weights[i] > 1e-12 {
            *a += 1.0;
            remainder -= 1;
        }
    }
    allocs.into_iter().filter(|q| *q > 1e-12).collect()
}

/// Stretch: remaining target redistributed over remaining slices with the
/// same floor + arrival-order remainder rule.
pub fn stretch_split(remaining_qty: f64, remaining_slices: usize) -> Vec<f64> {
    twap_split(remaining_qty, remaining_slices)
}

/// Deviation ratio: |filled - planned| / planned (planned > 0).
pub fn deviation_ratio(filled: f64, planned: f64) -> f64 {
    if planned <= 1e-12 {
        0.0
    } else {
        (filled - planned).abs() / planned
    }
}

/// Follow/Stretch/Abort/Replan per threshold (cr-l4-017 A-05).
fn evaluate_deviation(
    spec: &AlgoSpec,
    filled: f64,
    plan: &OrderFlowPlan,
    next_index: usize,
) -> DeviationDisposition {
    let planned_so_far: f64 = plan.children.iter().take(next_index).map(|c| c.qty).sum();
    let threshold = spec.effective_deviation_threshold();
    let dev = deviation_ratio(filled, planned_so_far);
    if dev <= threshold || planned_so_far <= 1e-12 {
        return DeviationDisposition::Follow;
    }
    match spec.deviation_policy {
        DeviationPolicy::FollowSchedule => DeviationDisposition::Follow,
        DeviationPolicy::Stretch => {
            // Remaining un-emitted target = plan total - already sent
            // (in-flight counts as occupied on the research face).
            let planned_sent: f64 = plan.children.iter().take(next_index).map(|c| c.qty).sum();
            let remaining_qty = plan.children.iter().map(|c| c.qty).sum::<f64>() - planned_sent;
            let remaining_slices = plan.children.len().saturating_sub(next_index).max(1);
            let template = plan.children.first().cloned().unwrap_or(OrderIntent {
                instrument: alfars_core::ids::InstrumentId(0),
                qty: 0.0,
                limit_price: None,
                at: Timestamp(0),
                urgency: Urgency::Normal,
            });
            let stretched = stretch_split(remaining_qty.max(0.0), remaining_slices)
                .into_iter()
                .enumerate()
                .map(|(i, q)| OrderIntent {
                    instrument: template.instrument,
                    qty: q,
                    limit_price: template.limit_price,
                    at: Timestamp((next_index + i) as u64),
                    urgency: template.urgency,
                })
                .collect();
            DeviationDisposition::Stretch(stretched)
        }
        DeviationPolicy::Abort => DeviationDisposition::Abort,
        DeviationPolicy::Replan => DeviationDisposition::Replan,
    }
}

#[allow(dead_code)] // DEBT-040: executor contract surface pending wiring (B5)
fn build_children(
    parent: &Order,
    spec: &AlgoSpec,
    legs: Option<Vec<(OrderSide, f64)>>,
) -> Vec<OrderIntent> {
    let mut children = Vec::new();
    let qty = parent.qty;
    let urgency = spec.urgency;
    let instrument = parent.instrument;
    let limit_price = spec.price_limit;
    match spec.kind {
        AlgoKind::TWAP => {
            let slices = spec.effective_slice_count();
            for (i, q) in twap_split(qty, slices).into_iter().enumerate() {
                children.push(OrderIntent {
                    instrument,
                    qty: q,
                    limit_price,
                    at: Timestamp(i as u64),
                    urgency,
                });
            }
        }
        AlgoKind::VWAP => {
            let profile = spec.vwap_profile.clone().unwrap_or_default();
            let slices = spec
                .slice_count
                .unwrap_or(profile.len().max(spec.schedule.tokens.len().max(1)));
            let qs = if profile.is_empty() || profile.iter().sum::<f64>() <= 1e-12 {
                twap_split(qty, slices)
            } else {
                vwap_split(qty, &profile)
            };
            for (i, q) in qs.into_iter().enumerate() {
                children.push(OrderIntent {
                    instrument,
                    qty: q,
                    limit_price,
                    at: Timestamp(i as u64),
                    urgency,
                });
            }
        }
        AlgoKind::Participation => {
            // Children are emitted step-wise from market volume; the plan
            // records the parent quantity on the first child position.
            children.push(OrderIntent {
                instrument,
                qty,
                limit_price,
                at: Timestamp(0),
                urgency,
            });
        }
        AlgoKind::CloseAuction => {
            let ratio = spec.effective_close_participation();
            let q = (qty * ratio).max(0.0);
            if q > 1e-12 {
                // F-4/G-3: the sentinel timestamp is unreachable with research
                // ordinal times; emission follows the close-auction session
                // point once temporal wiring lands (DEBT-047).
                children.push(OrderIntent {
                    instrument,
                    qty: q,
                    limit_price,
                    at: Timestamp(u64::MAX / 2),
                    urgency,
                });
            }
        }
        AlgoKind::Transfer => {
            // Default order: sell legs first, then buy legs (cr-l4-017 A-04);
            // leg data is injected on the internal face (DEBT-047 wiring).
            let legs = legs.unwrap_or_default();
            for (side, leg_qty) in legs {
                let at = if side == OrderSide::Sell {
                    Timestamp(0)
                } else {
                    Timestamp(1)
                };
                children.push(OrderIntent {
                    instrument,
                    qty: leg_qty,
                    limit_price,
                    at,
                    urgency,
                });
            }
        }
    }
    children
}

/// Rebalance points must stay inside session hours (I-14).
#[allow(dead_code)] // DEBT-040: executor contract surface pending wiring (B5)
pub fn points_inside_sessions(
    tokens: &[ScheduleToken],
    sessions: &[(u32, u32)],
) -> Vec<ScheduleToken> {
    tokens
        .iter()
        .filter(|t| {
            t.minutes()
                .map(|m| sessions.iter().any(|(s, e)| m >= *s && m <= *e))
                .unwrap_or(false)
        })
        .cloned()
        .collect()
}

/// Split preserves order and index; the two parts do not overlap (I-15).
#[allow(dead_code)] // DEBT-040: executor contract surface pending wiring (B5)
pub fn split_preserving(points: Vec<u64>, cutoff: u64) -> (Vec<u64>, Vec<u64>) {
    let research: Vec<u64> = points.iter().copied().filter(|p| *p < cutoff).collect();
    let prod: Vec<u64> = points.iter().copied().filter(|p| *p >= cutoff).collect();
    (research, prod)
}

#[cfg(test)]
mod lane4_tests {
    use super::*;
    use crate::DecisionId;
    use crate::order::{OrderSide, PositionBasis, PositionEffect, TimeInForce};

    fn token(time: &str) -> ScheduleToken {
        ScheduleToken::new("Monday".into(), time.into()).unwrap()
    }

    fn spec(kind: AlgoKind) -> AlgoSpec {
        AlgoSpec {
            kind,
            urgency: Urgency::Normal,
            schedule: ScheduleDecl::new(vec![token("09:30"), token("10:30"), token("11:30")]),
            price_limit: Some(10.0),
            ttl: None,
            deviation_policy: DeviationPolicy::FollowSchedule,
            close_auction_participation: None,
            slice_count: None,
            deviation_threshold: None,
            chase_offset_bps: None,
            vwap_profile: None,
            participation_ratio: None,
        }
    }

    fn parent_sell(qty: f64) -> Order {
        let mut o = parent(qty);
        o.side = OrderSide::Sell;
        o
    }

    fn parent(qty: f64) -> Order {
        Order::new(crate::order::OrderInit {
            id: OrderId(1),
            account: crate::account::AccountId(1),
            instrument: alfars_core::ids::InstrumentId(7),
            side: OrderSide::Buy,
            effect: PositionEffect::Open,
            position_basis: Some(PositionBasis::Auto),
            qty,
            order_type: crate::order::OrderType::Market,
            time_in_force: TimeInForce::Day,
            delivery_month_rule: None,
            expiry_rule: None,
            overnight_disposition: crate::order::OvernightDisposition::Carry,
            approval: None,
            leg_group: None,
            decision_id: DecisionId(1),
        })
    }

    fn run(s: AlgoSpec) -> AlgoRuntime {
        AlgoRuntime::new_with_deadline(DeadlinePolicy::Cancel)
    }

    #[test]
    fn schedule_three_token_syntax_frozen() {
        assert!(ScheduleToken::new("Monday".into(), "09:30".into()).is_ok());
        assert!(ScheduleToken::new("Mon".into(), "09:30".into()).is_ok());
        assert_eq!(
            ScheduleToken::new("Monday".into(), "09:30:00".into()),
            Err(ExecError::InvalidTarget)
        );
        assert_eq!(
            ScheduleToken::new("every Monday 09:30".into(), "x".into()),
            Err(ExecError::InvalidTarget)
        );
        assert_eq!(
            ScheduleToken::new("Monday".into(), "25:00".into()),
            Err(ExecError::InvalidTarget)
        );
    }

    #[test]
    fn rebalance_points_stay_inside_sessions() {
        let inside = ScheduleToken::new("Monday".into(), "09:30".into()).unwrap();
        let outside = ScheduleToken::new("Monday".into(), "12:00".into()).unwrap();
        let kept = points_inside_sessions(&[inside, outside], &[(9 * 60 + 15, 11 * 60 + 30)]);
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].time, "09:30");
    }

    #[test]
    fn rebalance_split_preserves_order_and_index() {
        let points = vec![1, 3, 5, 7, 9];
        let (r, p) = split_preserving(points, 6);
        assert_eq!(r, vec![1, 3, 5]);
        assert_eq!(p, vec![7, 9]);
        assert!(r.iter().all(|x| *x < 6) && p.iter().all(|x| *x >= 6));
    }

    #[test]
    fn algo_twap_split_conserved_and_ordered() {
        let qs = twap_split(10.0, 3);
        assert_eq!(qs, vec![4.0, 3.0, 3.0]);
        assert_eq!(qs.iter().sum::<f64>(), 10.0);
        // Zero-qty slices produce no child (F-1-r2).
        let small = twap_split(2.0, 5);
        assert_eq!(small, vec![1.0, 1.0]);
        assert_eq!(small.iter().sum::<f64>(), 2.0);
        // Start: children carry the split and conservation holds.
        let mut rt = run(spec(AlgoKind::TWAP));
        let plan = rt.start(&parent(10.0), &spec(AlgoKind::TWAP)).unwrap();
        assert_eq!(plan.children.len(), 3);
        assert_eq!(plan.children.iter().map(|c| c.qty).sum::<f64>(), 10.0);
    }

    #[test]
    fn algo_vwap_profile_proportional() {
        let qs = vwap_split(18.0, &[10.0, 20.0, 30.0]);
        assert_eq!(qs, vec![3.0, 6.0, 9.0]);
        assert_eq!(qs.iter().sum::<f64>(), 18.0);
        // Zero-weight slice: no child; remainder only among positive slices.
        let z = vwap_split(7.0, &[0.0, 1.0, 0.0, 1.0]);
        assert_eq!(z, vec![4.0, 3.0]);
        assert_eq!(z.iter().sum::<f64>(), 7.0);
        // All-zero profile degrades to TWAP.
        let all_zero = vwap_split(7.0, &[0.0, 0.0]);
        assert_eq!(all_zero, vec![4.0, 3.0]);
        // Spec path: profile supplied -> proportional children.
        let mut s = spec(AlgoKind::VWAP);
        s.vwap_profile = Some(vec![10.0, 20.0, 30.0]);
        let mut rt = run(s.clone());
        let plan = rt.start(&parent(18.0), &s).unwrap();
        let qs2: Vec<f64> = plan.children.iter().map(|c| c.qty).collect();
        assert_eq!(qs2, vec![3.0, 6.0, 9.0]);
    }

    #[test]
    fn algo_deviation_threshold_dispositions() {
        let mut s = spec(AlgoKind::TWAP);
        s.deviation_threshold = Some(0.2);
        // Under threshold -> Follow (no correction).
        let mut rt = run(s.clone());
        let plan = rt.start(&parent(10.0), &s).unwrap();
        let due = rt.advance(&plan, Timestamp(0)).unwrap();
        assert_eq!(due.len(), 1, "first slice emitted at t=0");
        // A large deviation with FollowSchedule -> continues uncorrected.
        let mut rt2 = run(s.clone());
        let plan2 = rt2.start(&parent(10.0), &s).unwrap();
        let _ = rt2.advance(&plan2, Timestamp(0)).unwrap();
        let next = rt2.advance_with(&plan2, Timestamp(1), &[], None).unwrap();
        assert_eq!(next.len(), 1, "follow continues with the next slice");
        // Abort: deviation over threshold terminates the plan.
        let mut s3 = spec(AlgoKind::TWAP);
        s3.deviation_policy = DeviationPolicy::Abort;
        s3.deviation_threshold = Some(0.0);
        let mut rt3 = run(s3.clone());
        let plan3 = rt3.start(&parent(10.0), &s3).unwrap();
        let _ = rt3.advance(&plan3, Timestamp(0)).unwrap();
        let after = rt3.advance_with(&plan3, Timestamp(1), &[], None).unwrap();
        assert!(after.is_empty(), "abort stops subsequent children");
        // Replan: requires a new start.
        let mut s4 = spec(AlgoKind::TWAP);
        s4.deviation_policy = DeviationPolicy::Replan;
        s4.deviation_threshold = Some(0.0);
        let mut rt4 = run(s4.clone());
        let plan4 = rt4.start(&parent(10.0), &s4).unwrap();
        let _ = rt4.advance(&plan4, Timestamp(0)).unwrap();
        assert!(rt4.advance_with(&plan4, Timestamp(1), &[], None).is_err());
        // Stretch: deviation over threshold redistributes the remaining
        // target over remaining slices (floor + arrival-order remainder).
        let mut s5 = spec(AlgoKind::TWAP);
        s5.deviation_policy = DeviationPolicy::Stretch;
        s5.deviation_threshold = Some(0.0);
        let mut rt5 = run(s5.clone());
        let plan5 = rt5.start(&parent(10.0), &s5).unwrap();
        let _ = rt5.advance(&plan5, Timestamp(0)).unwrap();
        let stretched = rt5.advance_with(&plan5, Timestamp(1), &[], None).unwrap();
        assert_eq!(stretched.len(), 1);
        assert_eq!(
            stretched[0].qty, 3.0,
            "un-emitted 6 redistributed over 2 slices"
        );
        let last = rt5.advance(&plan5, Timestamp(2)).unwrap();
        assert_eq!(last.len(), 1);
        assert_eq!(last[0].qty, 3.0);
        assert_eq!(
            4.0 + stretched[0].qty + last[0].qty,
            10.0,
            "all emitted slices conserve the parent qty"
        );
    }

    #[test]
    fn algo_ttl_deadline_disposition() {
        // TTL expired -> dropped by the injected Cancel policy (A-06).
        let mut s = spec(AlgoKind::TWAP);
        s.ttl = Some(Duration::from_micros(1));
        let mut rt = run(s.clone());
        let plan = rt.start(&parent(10.0), &s).unwrap();
        let due = rt.advance(&plan, Timestamp(0)).unwrap();
        assert_eq!(due.len(), 1);
        let later = rt.advance(&plan, Timestamp(5)).unwrap();
        assert!(later.is_empty(), "expired children are dropped");
        // Downgrade: the expired child is kept but drops to market (F-5).
        let mut s2 = spec(AlgoKind::TWAP);
        s2.ttl = Some(Duration::from_micros(1));
        let mut rt2 = AlgoRuntime::new_with_deadline(DeadlinePolicy::Downgrade);
        let plan2 = rt2.start(&parent(10.0), &s2).unwrap();
        let _ = rt2.advance(&plan2, Timestamp(0)).unwrap();
        let downgraded = rt2.advance(&plan2, Timestamp(5)).unwrap();
        assert_eq!(downgraded.len(), 2, "downgrade keeps expired children");
        assert!(
            downgraded.iter().all(|c| c.limit_price.is_none()),
            "downgrade drops limits to market, not a silent carry"
        );
    }

    #[test]
    fn algo_chase_offset_explicit() {
        // chase_offset_bps = 0 -> no chase (default).
        let mut s = spec(AlgoKind::TWAP);
        s.chase_offset_bps = Some(0.0);
        let mut rt = run(s.clone());
        let plan = rt.start(&parent(10.0), &s).unwrap();
        let _ = rt
            .advance_with(&plan, Timestamp(0), &[], Some((0.0, Some(10.05))))
            .unwrap();
        let next = rt
            .advance_with(&plan, Timestamp(1), &[], Some((0.0, Some(10.05))))
            .unwrap();
        assert_eq!(next[0].limit_price, Some(10.0), "no chase at offset 0");
        // offset 50 bps -> buy limit chases up once: 10.0 * (1 + 50/10000).
        let mut s2 = spec(AlgoKind::TWAP);
        s2.chase_offset_bps = Some(50.0);
        let mut rt2 = run(s2.clone());
        let plan2 = rt2.start(&parent(10.0), &s2).unwrap();
        let _ = rt2
            .advance_with(&plan2, Timestamp(0), &[], Some((0.0, Some(10.06))))
            .unwrap();
        let next2 = rt2
            .advance_with(&plan2, Timestamp(1), &[], Some((0.0, Some(10.06))))
            .unwrap();
        assert!(
            (next2[0].limit_price.unwrap() - 10.05).abs() < 1e-12,
            "buy chases up by 50bps once (10.0 x 1.005 = 10.05)"
        );
        // At most once: a further advance must not chase again.
        let next3 = rt2
            .advance_with(&plan2, Timestamp(2), &[], Some((0.0, Some(10.2))))
            .unwrap();
        assert!(
            (next3[0].limit_price.unwrap() - 10.05).abs() < 1e-12,
            "chase happens at most once per parent"
        );
        // Sell side: quote below the limit chases down (10.0 - 0.05 = 9.95).
        let mut s3 = spec(AlgoKind::TWAP);
        s3.chase_offset_bps = Some(50.0);
        let mut rt3 = run(s3.clone());
        let plan3 = rt3.start(&parent_sell(10.0), &s3).unwrap();
        let _ = rt3
            .advance_with(&plan3, Timestamp(0), &[], Some((0.0, Some(9.94))))
            .unwrap();
        let next_sell = rt3
            .advance_with(&plan3, Timestamp(1), &[], Some((0.0, Some(9.94))))
            .unwrap();
        assert!(
            (next_sell[0].limit_price.unwrap() - 9.95).abs() < 1e-12,
            "sell chases down by 50bps once"
        );
    }

    #[test]
    fn algo_transfer_sell_then_buy_order() {
        let s = spec(AlgoKind::Transfer);
        let mut rt = run(s.clone());
        // Pub start rejects Transfer until leg wiring (DEBT-047).
        assert_eq!(rt.start(&parent(10.0), &s), Err(ExecError::InvalidTarget));
        // Internal face: sell legs first, then buy legs.
        let legs = vec![(OrderSide::Sell, 6.0), (OrderSide::Buy, 6.0)];
        let plan = rt.start_with_legs(&parent(12.0), &s, legs).unwrap();
        assert_eq!(plan.children.len(), 2);
        assert_eq!(plan.children[0].at, Timestamp(0), "sell leg first");
        assert_eq!(plan.children[1].at, Timestamp(1), "buy leg second");
        assert_eq!(plan.children.iter().map(|c| c.qty).sum::<f64>(), 12.0);
    }

    #[test]
    fn algo_participation_step_uses_market_volume() {
        let mut s = spec(AlgoKind::Participation);
        s.participation_ratio = Some(0.1);
        let mut rt = run(s.clone());
        let plan = rt.start(&parent(100.0), &s).unwrap();
        // No market volume -> no step.
        let none = rt.advance(&plan, Timestamp(0)).unwrap();
        assert!(none.is_empty());
        // Market volume 500 -> step = min(100, 500*0.1) = 50.
        let step = rt
            .advance_with(&plan, Timestamp(1), &[], Some((500.0, None)))
            .unwrap();
        assert_eq!(step.len(), 1);
        assert_eq!(step[0].qty, 50.0);
        assert_eq!(
            step[0].instrument,
            alfars_core::ids::InstrumentId(7),
            "instrument from plan, not a placeholder"
        );
        // Remaining decays: next step min(50, 500*0.1) = 50.
        let step2 = rt
            .advance_with(&plan, Timestamp(2), &[], Some((500.0, None)))
            .unwrap();
        assert_eq!(step2[0].qty, 50.0);
    }
}
