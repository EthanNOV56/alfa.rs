//! Opt-in, assumption-labelled CN L2 audit; see algo:lob-experiment A-01..A-06.
//! Native reconstruction never borrows liquidity from the independent snapshots.

use crate::order::OrderSide;
use crate::portfolio_t4::PortfolioLevelBook;
use alfars_core::time::{Date, Timestamp};
use alfars_data::legacy::execution::lob_experiment::{
    CaseSelection, CorpusCase, LobVenue, OrderRow, QuoteRow, TradeRow,
};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

pub const PROFILE_ID: &str = "cn-l2-assumptions-v2";
pub const COMMAND_SELECTION: &str = "Evenly spaced eligible source-row ordinals, including first and last; floor(i*(N-1)/(K-1)); budget one selects first; all source timestamps, sides and quantities unchanged";

#[derive(Debug, Clone, Copy)]
pub struct ExperimentLimits {
    pub examples_per_category: usize,
    pub command_budget: usize,
    pub max_prefix_comparisons: u64,
}

impl Default for ExperimentLimits {
    fn default() -> Self {
        Self {
            examples_per_category: 32,
            command_budget: 256,
            max_prefix_comparisons: 2_000_000,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ExperimentError(pub String);
impl fmt::Display for ExperimentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for ExperimentError {}
type Result<T> = std::result::Result<T, ExperimentError>;
pub(super) fn error(message: impl Into<String>) -> ExperimentError {
    ExperimentError(message.into())
}
pub(super) fn plus(a: u64, b: u64) -> Result<u64> {
    a.checked_add(b)
        .ok_or_else(|| error("quantity/count overflow"))
}
pub(super) fn signed_plus(a: i64, b: i64) -> Result<i64> {
    a.checked_add(b)
        .ok_or_else(|| error("signed quantity overflow"))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ReconstructionAvailability {
    Available,
    Unavailable,
    NotApplicable,
}

#[derive(Debug, Clone, Serialize)]
pub struct CaseReport {
    pub profile_id: &'static str,
    pub selection: CaseSelection,
    pub availability: ReconstructionAvailability,
    pub invariants_ok: bool,
    pub reconstruction_consistent: bool,
    pub variants: Vec<ReconstructionReport>,
    pub timing: TimingDiagnostics,
    pub matching: MatchingReport,
}

#[derive(Debug, Clone, Serialize)]
pub struct FindingExample {
    pub stream: &'static str,
    pub row: u64,
    pub time_ms: u32,
    pub order_id: u64,
    pub requested_quantity: u64,
    pub applied_quantity: u64,
    pub detail: String,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct FindingSummary {
    pub count: u64,
    pub unapplied_quantity: u64,
    pub examples: Vec<FindingExample>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SnapshotDifference {
    pub quote_row: u64,
    pub time_ms: u32,
    pub native_bids: Vec<(i64, u64)>,
    pub native_asks: Vec<(i64, u64)>,
    pub quote_bids: Vec<(i64, u64)>,
    pub quote_asks: Vec<(i64, u64)>,
}

#[derive(Debug, Clone, Serialize)]
pub struct DerivedPrice {
    pub order_row: u64,
    pub order_id: u64,
    pub time_ms: u32,
    pub raw_price_ticks: i64,
    pub price_ticks: Option<i64>,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct AddLocation {
    pub row: u64,
    pub time_ms: u32,
}

#[derive(Debug, Clone, Serialize)]
pub struct MissingAddExample {
    pub source: FindingExample,
    pub add: Option<AddLocation>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct MissingAddGroup {
    pub occurrences: u64,
    pub unapplied_quantity: u64,
    pub distinct_ids: u64,
    pub examples: Vec<MissingAddExample>,
}

#[derive(Debug, Clone, Serialize)]
pub struct MissingAddCoverage {
    pub availability: ReconstructionAvailability,
    pub executions: BTreeMap<String, MissingAddGroup>,
    pub cancellations: BTreeMap<String, MissingAddGroup>,
    pub absent_distinct_ids_union: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CalibrationStatus {
    Calibrated,
    InvalidMetadata,
    EmptyIntersection,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct OffsetInterval {
    pub lower_inclusive: u32,
    pub upper_exclusive: u32,
}

#[derive(Debug, Clone, Serialize)]
pub struct CounterMetadataExample {
    pub quote_row: u64,
    pub cumulative_trade_count: u64,
    pub cumulative_volume: u64,
    pub expected_prefix_volume: Option<u64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SourceEndpoint {
    pub stream: &'static str,
    pub row: u64,
    pub time_ms: u32,
    pub identifier: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct LogicalPrefix {
    pub processed_order_rows: u64,
    pub processed_trade_rows: u64,
    pub previous: Option<SourceEndpoint>,
    pub next: Option<SourceEndpoint>,
}

#[derive(Debug, Clone, Serialize)]
pub struct PrefixCertificate {
    pub quote_row: u64,
    pub cumulative_trade_count: u64,
    pub cumulative_volume: u64,
    pub matching_prefixes: u64,
    pub first: Option<LogicalPrefix>,
    pub last: Option<LogicalPrefix>,
}

#[derive(Debug, Clone, Serialize)]
pub struct FixedOffsetDiagnostics {
    pub calibration: CalibrationStatus,
    pub feasible_offset_ms: Option<OffsetInterval>,
    pub selected_offset_ms: Option<u32>,
    pub availability: ReconstructionAvailability,
    pub eligible_quotes: u64,
    pub invalid_depth_quotes: u64,
    pub compared_quotes: u64,
    pub exact_depth_quotes: u64,
    pub exact_counter_quotes: u64,
    pub exact_joint_quotes: u64,
    pub consistent: bool,
    pub first_differences: Vec<SnapshotDifference>,
}

#[derive(Debug, Clone, Serialize)]
pub struct PrefixDiagnostics {
    pub availability: ReconstructionAvailability,
    pub eligible_quotes: u64,
    pub invalid_depth_quotes: u64,
    pub invalid_counter_quotes: u64,
    pub compared_quotes: u64,
    pub compatible_quotes: u64,
    pub ambiguous_quotes: u64,
    pub unmatched_quotes: u64,
    pub candidate_comparisons: u64,
    pub comparison_limit: u64,
    pub all_compatible: bool,
    pub compatible_certificates: Vec<PrefixCertificate>,
    pub ambiguous_certificates: Vec<PrefixCertificate>,
    pub unmatched_certificates: Vec<PrefixCertificate>,
}

#[derive(Debug, Clone, Serialize)]
pub struct TimingDiagnostics {
    pub counter_quotes: u64,
    pub valid_counter_quotes: u64,
    pub invalid_counter_quotes: u64,
    pub invalid_counter_examples: Vec<CounterMetadataExample>,
    pub fixed_offset: FixedOffsetDiagnostics,
    pub prefix: PrefixDiagnostics,
}

#[derive(Debug, Clone, Serialize)]
pub struct ReconstructionReport {
    pub variant: &'static str,
    pub availability: ReconstructionAvailability,
    pub invariants_ok: bool,
    pub reconstruction_consistent: bool,
    pub order_rows: u64,
    pub trade_rows: u64,
    pub processed_order_rows: u64,
    pub processed_trade_rows: u64,
    pub unique_orders: u64,
    pub added_quantity: u64,
    pub executed_quantity: u64,
    pub cancelled_quantity: u64,
    pub remaining_quantity: u64,
    pub unpriced_remaining_quantity: u64,
    pub cross_file_tie_groups: u64,
    pub numeric_ordering_conflicts: u64,
    pub dependency_deferrals: u64,
    pub dependency_order_advances: u64,
    pub eligible_quotes: u64,
    pub compared_quotes: u64,
    pub exact_quotes: u64,
    pub invalid_quotes: u64,
    pub ambiguous_quote_boundaries: u64,
    pub absolute_top_ten_quantity_difference: u64,
    pub consistency_violations: u64,
    pub diagnostic_phase: Option<String>,
    pub derived_prices: Vec<DerivedPrice>,
    pub own_best_orders: u64,
    pub missing_add_coverage: MissingAddCoverage,
    pub findings: BTreeMap<String, FindingSummary>,
    pub first_differences: Vec<SnapshotDifference>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct TargetCommand {
    pub idempotency_key: String,
    pub at: Timestamp,
    pub target: i64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TargetDisposition {
    Filled,
    Superseded,
    SessionEnded,
}

#[derive(Debug, Clone, Serialize)]
pub struct TargetOutcome {
    pub command: TargetCommand,
    pub requested_delta: i64,
    pub filled_quantity: i64,
    pub residual_quantity: i64,
    pub disposition: TargetDisposition,
}

#[derive(Debug, Clone, Serialize)]
pub struct MatchingFill {
    pub idempotency_key: String,
    pub quote_row: u64,
    pub at: Timestamp,
    pub price_ticks: i64,
    pub signed_quantity: i64,
    pub signed_notional_ticks: i128,
    pub visible_level_before: u64,
    pub visible_level_after: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct MatchingReport {
    pub command_basis: &'static str,
    pub invariants_ok: bool,
    pub submitted_commands: u64,
    pub duplicate_commands: u64,
    pub eligible_quotes: u64,
    pub valid_quotes: u64,
    pub invalid_quotes: u64,
    pub duplicate_quotes: u64,
    pub carried_quote_boundaries: u64,
    pub signed_position: i64,
    pub signed_notional_ticks: i128,
    pub signed_terminal_residual: i64,
    pub signed_superseded_residual: i64,
    pub outcomes: Vec<TargetOutcome>,
    pub fills: Vec<MatchingFill>,
}

fn limits_valid(limits: ExperimentLimits) -> Result<()> {
    if limits.examples_per_category == 0
        || limits.command_budget == 0
        || limits.max_prefix_comparisons == 0
    {
        return Err(error("example and command limits must be positive"));
    }
    Ok(())
}

fn is_sz(case: &CorpusCase) -> bool {
    matches!(case.venue, LobVenue::Szse)
}
fn old_sh(case: &CorpusCase) -> bool {
    !is_sz(case) && case.selection.date == Date::from_civil(2017, 1, 6).expect("fixed valid date")
}
pub(super) fn continuous(case: &CorpusCase, ms: u32) -> bool {
    (34_200_000..41_400_000).contains(&ms)
        || (46_800_000..if old_sh(case) { 54_000_000 } else { 53_820_000 }).contains(&ms)
}
fn auction(case: &CorpusCase, ms: u32) -> bool {
    (33_900_000..34_200_000).contains(&ms)
        || (!old_sh(case) && (54_000_000..54_060_000).contains(&ms))
}
fn side(code: &str) -> Result<OrderSide> {
    match code {
        "B" => Ok(OrderSide::Buy),
        "S" => Ok(OrderSide::Sell),
        _ => Err(error(format!("unknown side {code:?}"))),
    }
}
fn metadata(code: &str) -> bool {
    matches!(code, "" | " " | "\0")
}

pub(super) fn validate_case(case: &CorpusCase) -> Result<()> {
    if ![(2017, 1, 6), (2025, 12, 31), (2026, 7, 24)]
        .iter()
        .any(|&(y, m, d)| Some(case.selection.date) == Date::from_civil(y, m, d))
    {
        return Err(error(
            "date is outside the three reviewed experiment epochs",
        ));
    }
    if case.quotes.is_empty() {
        return Err(error("empty quote selection"));
    }
    for times in [
        case.quotes
            .iter()
            .map(|r| r.meta.time_ms)
            .collect::<Vec<_>>(),
        case.trades.iter().map(|r| r.meta.time_ms).collect(),
        case.orders.as_ref().map_or_else(Vec::new, |rows| {
            rows.iter().map(|r| r.meta.time_ms).collect()
        }),
    ] {
        if times.windows(2).any(|w| w[0] > w[1]) {
            return Err(error(
                "source file timestamps regress; source order cannot be preserved",
            ));
        }
    }
    if let Some(orders) = &case.orders {
        for row in orders {
            if is_sz(case) {
                if !matches!(row.type_code.as_str(), "0" | "1" | "U") {
                    return Err(error(format!(
                        "unknown SZ order type {:?} at row {}",
                        row.type_code, row.meta.row
                    )));
                }
                side(&row.side_code)?;
            } else if row.type_code == "S" {
                if !matches!(row.side_code.as_str(), "I" | "O" | "J" | "C") {
                    return Err(error(format!("unknown SH status {:?}", row.side_code)));
                }
            } else {
                if !matches!(row.type_code.as_str(), "A" | "D") {
                    return Err(error(format!("unknown SH order type {:?}", row.type_code)));
                }
                side(&row.side_code)?;
            }
        }
    }
    for row in &case.trades {
        if is_sz(case) {
            if !matches!(row.trade_code.as_str(), "0" | "C") {
                return Err(error(format!("unknown SZ trade code {:?}", row.trade_code)));
            }
            if row.order_code != "0" && !metadata(&row.order_code) {
                return Err(error(format!(
                    "unknown SZ ancillary order code {:?}",
                    row.order_code
                )));
            }
            if row.trade_code == "C" {
                if !metadata(&row.side_code) {
                    return Err(error("SZ cancellation has specified/unknown BS code"));
                }
                if (row.ask_order_id == 0) == (row.bid_order_id == 0) {
                    return Err(error("SZ cancel must reference exactly one order"));
                }
            } else {
                side(&row.side_code)?;
            }
        } else {
            if !metadata(&row.trade_code) || !metadata(&row.order_code) {
                return Err(error("unknown SH trade record code"));
            }
            side(&row.side_code)?;
        }
        if row.quantity == 0 || (!(is_sz(case) && row.trade_code == "C") && row.price <= 0) {
            return Err(error("nonpositive execution price or event quantity"));
        }
    }
    Ok(())
}

type Depth = (Vec<(i64, u64)>, Vec<(i64, u64)>);
fn unpad(levels: &[(i64, u64); 10]) -> Result<Vec<(i64, u64)>> {
    let mut output = Vec::new();
    let mut padding = false;
    for &(price, quantity) in levels {
        if (price, quantity) == (0, 0) {
            padding = true;
        } else if padding || price <= 0 || quantity == 0 {
            return Err(error("invalid depth padding or nonpositive level"));
        } else {
            output.push((price, quantity));
        }
    }
    Ok(output)
}
pub(super) fn quote_depth(quote: &QuoteRow) -> Result<Depth> {
    let bids = unpad(&quote.bids)?;
    let asks = unpad(&quote.asks)?;
    let mut validator = PortfolioLevelBook::new(20).map_err(|e| error(e.to_string()))?;
    validator
        .replace_depth10(&bids, &asks, quote.previous_close)
        .map_err(|e| error(e.to_string()))?;
    Ok((bids, asks))
}

pub fn run_case(case: &CorpusCase) -> Result<CaseReport> {
    run_case_with_limits(case, ExperimentLimits::default())
}
pub fn run_case_with_limits(case: &CorpusCase, limits: ExperimentLimits) -> Result<CaseReport> {
    limits_valid(limits)?;
    validate_case(case)?;
    let mut audit = PrefixAudit::new(case, limits)?;
    let mut variants =
        vec![reconstruct(case, Variant::Default, limits, 0, Some(&mut audit))?.report];
    for variant in [
        Variant::OrdersFirst,
        Variant::TradesFirst,
        Variant::CancelRemaining,
    ] {
        variants.push(reconstruct(case, variant, limits, 0, None)?.report);
    }
    if let Some(offset) = audit.report.fixed_offset.selected_offset_ms {
        let replay = reconstruct(case, Variant::Default, limits, offset, None)?;
        let fixed = &mut audit.report.fixed_offset;
        fixed.eligible_quotes = replay.report.eligible_quotes;
        fixed.invalid_depth_quotes = replay.report.invalid_quotes;
        fixed.compared_quotes = replay.report.compared_quotes;
        fixed.exact_depth_quotes = replay.report.exact_quotes;
        fixed.exact_counter_quotes = replay.exact_counter_quotes;
        fixed.exact_joint_quotes = replay.exact_joint_quotes;
        fixed.consistent =
            fixed.compared_quotes > 0 && fixed.exact_joint_quotes == fixed.compared_quotes;
        fixed.first_differences = replay.report.first_differences;
    }
    let timing = audit.finish(case)?;
    let commands = diagnostic_commands(case, limits.command_budget)?;
    let mut matching = run_matching(case, &commands, limits)?;
    matching.command_basis = "diagnostic absolute targets derived from genuine source orders; no cash account, fees, T+1 or returns";
    Ok(CaseReport {
        profile_id: PROFILE_ID,
        selection: case.selection.clone(),
        availability: variants[0].availability,
        invariants_ok: variants.iter().all(|r| r.invariants_ok) && matching.invariants_ok,
        reconstruction_consistent: variants[0].reconstruction_consistent,
        variants,
        timing,
        matching,
    })
}

pub fn diagnostic_commands(case: &CorpusCase, budget: usize) -> Result<Vec<TargetCommand>> {
    if budget == 0 {
        return Err(error("command budget must be positive"));
    }
    let eligible = case
        .orders
        .iter()
        .flatten()
        .filter(|r| {
            continuous(case, r.meta.time_ms)
                && r.price > 0
                && r.quantity > 0
                && matches!(r.type_code.as_str(), "0" | "A")
        })
        .collect::<Vec<_>>();
    let count = budget.min(eligible.len());
    (0..count)
        .map(|i| {
            let index = if count <= 1 {
                0
            } else {
                i.checked_mul(eligible.len() - 1)
                    .ok_or_else(|| error("command selection index overflow"))?
                    / (count - 1)
            };
            let r = eligible[index];
            let quantity = i64::try_from(r.quantity)
                .map_err(|_| error("target quantity exceeds signed integer range"))?;
            Ok(TargetCommand {
                idempotency_key: format!("source-order-{}-{}", r.meta.row, r.exchange_id),
                at: r.meta.at,
                target: if side(&r.side_code)? == OrderSide::Buy {
                    quantity
                } else {
                    -quantity
                },
            })
        })
        .collect()
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Variant {
    Default,
    OrdersFirst,
    TradesFirst,
    CancelRemaining,
}
impl Variant {
    fn name(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::OrdersFirst => "orders_first",
            Self::TradesFirst => "trades_first",
            Self::CancelRemaining => "sh_cancel_post_remaining",
        }
    }
}
struct NativeOrder {
    side: OrderSide,
    price: Option<i64>,
    is_limit: bool,
    added: u64,
    executions: u64,
    cancellations: u64,
    remaining: u64,
    source_row: u64,
}
pub(super) struct NativeState {
    orders: BTreeMap<u64, NativeOrder>,
    bids: BTreeMap<i64, u64>,
    asks: BTreeMap<i64, u64>,
    pub(super) report: ReconstructionReport,
    pub(super) unpriced_remaining: u64,
    pub(super) unapplied_quantity: u64,
    pub(super) observed_unpriced_own_best: bool,
    example_cap: usize,
    first_adds: BTreeMap<u64, AddLocation>,
    missing_ids: BTreeMap<(bool, &'static str), BTreeSet<u64>>,
}
impl NativeState {
    pub(super) fn new(case: &CorpusCase, variant: Variant, cap: usize) -> Self {
        let availability = if variant == Variant::CancelRemaining && is_sz(case) {
            ReconstructionAvailability::NotApplicable
        } else if case.orders.is_none() {
            ReconstructionAvailability::Unavailable
        } else {
            ReconstructionAvailability::Available
        };
        let mut first_adds = BTreeMap::new();
        for row in case
            .orders
            .iter()
            .flatten()
            .filter(|row| is_sz(case) || row.type_code == "A")
        {
            first_adds.entry(row.exchange_id).or_insert(AddLocation {
                row: row.meta.row,
                time_ms: row.meta.time_ms,
            });
        }
        Self {
            orders: BTreeMap::new(),
            bids: BTreeMap::new(),
            asks: BTreeMap::new(),
            unpriced_remaining: 0,
            unapplied_quantity: 0,
            observed_unpriced_own_best: false,
            example_cap: cap,
            first_adds,
            missing_ids: BTreeMap::new(),
            report: ReconstructionReport {
                variant: variant.name(),
                availability,
                invariants_ok: true,
                reconstruction_consistent: false,
                order_rows: case.orders.as_ref().map_or(0, |r| r.len() as u64),
                trade_rows: case.trades.len() as u64,
                processed_order_rows: 0,
                processed_trade_rows: 0,
                unique_orders: 0,
                added_quantity: 0,
                executed_quantity: 0,
                cancelled_quantity: 0,
                remaining_quantity: 0,
                unpriced_remaining_quantity: 0,
                cross_file_tie_groups: 0,
                numeric_ordering_conflicts: 0,
                dependency_deferrals: 0,
                dependency_order_advances: 0,
                eligible_quotes: 0,
                compared_quotes: 0,
                exact_quotes: 0,
                invalid_quotes: 0,
                ambiguous_quote_boundaries: 0,
                absolute_top_ten_quantity_difference: 0,
                consistency_violations: 0,
                diagnostic_phase: None,
                derived_prices: Vec::new(),
                own_best_orders: 0,
                missing_add_coverage: MissingAddCoverage {
                    availability,
                    executions: BTreeMap::new(),
                    cancellations: BTreeMap::new(),
                    absent_distinct_ids_union: 0,
                },
                findings: BTreeMap::new(),
                first_differences: Vec::new(),
            },
        }
    }
    fn record_missing(&mut self, cancel: bool, example: &FindingExample) -> Result<()> {
        let add = self.first_adds.get(&example.order_id).copied();
        let class = match add {
            None => "absent_from_member",
            Some(add) if add.time_ms > example.time_ms => "later_timestamp",
            Some(add)
                if add.time_ms == example.time_ms && add.row > self.report.processed_order_rows =>
            {
                "later_same_timestamp"
            }
            Some(_) => "earlier_unavailable",
        };
        let groups = if cancel {
            &mut self.report.missing_add_coverage.cancellations
        } else {
            &mut self.report.missing_add_coverage.executions
        };
        let group = groups.entry(class.into()).or_default();
        group.occurrences = plus(group.occurrences, 1)?;
        group.unapplied_quantity = plus(group.unapplied_quantity, example.requested_quantity)?;
        let ids = self.missing_ids.entry((cancel, class)).or_default();
        ids.insert(example.order_id);
        group.distinct_ids = ids.len() as u64;
        if group.examples.len() < self.example_cap {
            group.examples.push(MissingAddExample {
                source: example.clone(),
                add,
            });
        }
        Ok(())
    }
    fn finding(&mut self, name: &str, example: FindingExample, violation: bool) -> Result<()> {
        let unapplied = example
            .requested_quantity
            .checked_sub(example.applied_quantity)
            .ok_or_else(|| error("finding applied quantity exceeds requested"))?;
        let f = self.report.findings.entry(name.into()).or_default();
        f.count = plus(f.count, 1)?;
        f.unapplied_quantity = plus(f.unapplied_quantity, unapplied)?;
        if f.examples.len() < self.example_cap {
            f.examples.push(example);
        }
        if violation {
            self.report.consistency_violations = plus(self.report.consistency_violations, 1)?;
            self.unapplied_quantity = plus(self.unapplied_quantity, unapplied)?;
        }
        Ok(())
    }
    fn level(&mut self, side: OrderSide, price: i64, quantity: u64, add: bool) -> Result<()> {
        let levels = if side == OrderSide::Buy {
            &mut self.bids
        } else {
            &mut self.asks
        };
        let old = levels.get(&price).copied().unwrap_or(0);
        let next = if add {
            plus(old, quantity)?
        } else {
            old.checked_sub(quantity)
                .ok_or_else(|| error("negative native displayed depth"))?
        };
        if next == 0 {
            levels.remove(&price);
        } else {
            levels.insert(price, next);
        }
        Ok(())
    }
    fn add(&mut self, row: &OrderRow, sz: bool) -> Result<()> {
        let mut example = order_example(row);
        if let Some(previous) = self.orders.get(&row.exchange_id) {
            example.detail = format!("first add retained from row {}", previous.source_row);
            return self.finding("duplicate_add", example, true);
        }
        if row.exchange_id == 0 || row.quantity == 0 {
            return self.finding("invalid_add", example, true);
        }
        let side = side(&row.side_code)?;
        let price = if sz && row.type_code == "1" {
            None
        } else if sz && row.type_code == "U" {
            let derived = if side == OrderSide::Buy {
                self.bids.keys().next_back().copied()
            } else {
                self.asks.keys().next().copied()
            };
            self.report.own_best_orders = plus(self.report.own_best_orders, 1)?;
            self.report.derived_prices.push(DerivedPrice {
                order_row: row.meta.row,
                order_id: row.exchange_id,
                time_ms: row.meta.time_ms,
                raw_price_ticks: row.price,
                price_ticks: derived,
            });
            if let Some(price) = derived {
                example.detail = format!("own-best derived price_ticks={price}");
                example.requested_quantity = 0;
                self.finding("derived_own_best_price", example.clone(), false)?;
            } else {
                self.observed_unpriced_own_best = true;
            }
            derived
        } else if row.price > 0 {
            Some(row.price)
        } else {
            return self.finding("invalid_add_price", example, true);
        };
        if price.is_none() {
            example.detail = if row.type_code == "1" {
                "market order has no resting price"
            } else {
                "own-best has no observed same-side best"
            }
            .into();
            example.requested_quantity = 0;
            self.finding("unpriced_order", example, false)?;
        }
        if let Some(price) = price {
            self.level(side, price, row.quantity, true)?;
        } else {
            self.unpriced_remaining = plus(self.unpriced_remaining, row.quantity)?;
        }
        self.orders.insert(
            row.exchange_id,
            NativeOrder {
                side,
                price,
                is_limit: matches!(row.type_code.as_str(), "0" | "A"),
                added: row.quantity,
                executions: 0,
                cancellations: 0,
                remaining: row.quantity,
                source_row: row.meta.row,
            },
        );
        Ok(())
    }
    fn consume(
        &mut self,
        id: u64,
        expected_side: OrderSide,
        price: Option<i64>,
        quantity: u64,
        cancel: bool,
        mut example: FindingExample,
    ) -> Result<()> {
        example.order_id = id;
        example.requested_quantity = quantity;
        let Some(order) = self.orders.get(&id) else {
            self.record_missing(cancel, &example)?;
            return self.finding(
                if cancel {
                    "missing_cancel_add"
                } else {
                    "missing_execution_add"
                },
                example,
                true,
            );
        };
        if order.side != expected_side {
            return self.finding("side_conflict", example, true);
        }
        if price.is_some() && order.price.is_some() && price != order.price {
            return self.finding("price_conflict", example, true);
        }
        let applied = quantity.min(order.remaining);
        let resting_price = order.price;
        if let Some(price) = resting_price {
            self.level(expected_side, price, applied, false)?;
        } else {
            self.unpriced_remaining = self
                .unpriced_remaining
                .checked_sub(applied)
                .ok_or_else(|| error("negative native unpriced quantity"))?;
        }
        let order = self.orders.get_mut(&id).expect("checked order exists");
        order.remaining -= applied;
        if cancel {
            order.cancellations = plus(order.cancellations, applied)?;
        } else {
            order.executions = plus(order.executions, applied)?;
        }
        if applied < quantity {
            example.applied_quantity = applied;
            self.finding("over_consumption", example, true)?;
        }
        Ok(())
    }
    fn order(&mut self, row: &OrderRow, case: &CorpusCase, variant: Variant) -> Result<()> {
        self.report.processed_order_rows = plus(self.report.processed_order_rows, 1)?;
        if is_sz(case) || row.type_code == "A" {
            return self.add(row, is_sz(case));
        }
        if row.type_code == "S" {
            self.report.diagnostic_phase = Some(
                match row.side_code.as_str() {
                    "I" => "initialization_pre_open",
                    "O" => "opening_auction_complete",
                    "J" => "closing_auction_entry",
                    "C" => "closed",
                    _ => unreachable!("validated status"),
                }
                .into(),
            );
            return Ok(());
        }
        let quantity = if variant == Variant::CancelRemaining {
            match self.orders.get(&row.exchange_id) {
                Some(order) => match order.remaining.checked_sub(row.quantity) {
                    Some(q) => q,
                    None => {
                        return self.finding(
                            "cancel_remainder_exceeds_order",
                            order_example(row),
                            true,
                        );
                    }
                },
                None => {
                    self.record_missing(true, &order_example(row))?;
                    return self.finding("missing_cancel_add", order_example(row), true);
                }
            }
        } else {
            row.quantity
        };
        self.consume(
            row.exchange_id,
            side(&row.side_code)?,
            None,
            quantity,
            true,
            order_example(row),
        )
    }
    fn trade(&mut self, row: &TradeRow, case: &CorpusCase) -> Result<()> {
        self.report.processed_trade_rows = plus(self.report.processed_trade_rows, 1)?;
        if is_sz(case) && row.trade_code == "C" {
            let (id, side) = if row.ask_order_id != 0 {
                (row.ask_order_id, OrderSide::Sell)
            } else {
                (row.bid_order_id, OrderSide::Buy)
            };
            return self.consume(id, side, None, row.quantity, true, trade_example(row));
        }
        if !continuous(case, row.meta.time_ms) && !auction(case, row.meta.time_ms) {
            return self.finding("unsupported_trade_time", trade_example(row), true);
        }
        if is_sz(case) || auction(case, row.meta.time_ms) {
            let passive = if continuous(case, row.meta.time_ms) {
                Some(if side(&row.side_code)? == OrderSide::Buy {
                    row.ask_order_id
                } else {
                    row.bid_order_id
                })
            } else {
                None
            };
            for (id, side) in [
                (row.ask_order_id, OrderSide::Sell),
                (row.bid_order_id, OrderSide::Buy),
            ] {
                let price = if passive == Some(id)
                    && self.orders.get(&id).is_some_and(|order| order.is_limit)
                {
                    Some(row.price)
                } else {
                    None
                };
                self.consume(id, side, price, row.quantity, false, trade_example(row))?;
            }
        } else {
            let (passive, passive_side, aggressive) = if side(&row.side_code)? == OrderSide::Buy {
                (row.ask_order_id, OrderSide::Sell, row.bid_order_id)
            } else {
                (row.bid_order_id, OrderSide::Buy, row.ask_order_id)
            };
            if !self.orders.contains_key(&aggressive) {
                let mut example = trade_example(row);
                example.order_id = aggressive;
                example.requested_quantity = 0;
                self.finding("expected_absent_sh_aggressor", example, false)?;
            }
            self.consume(
                passive,
                passive_side,
                Some(row.price),
                row.quantity,
                false,
                trade_example(row),
            )?;
        }
        Ok(())
    }
    pub(super) fn compare(&mut self, quote: &QuoteRow, ambiguous: bool) -> Result<()> {
        self.report.eligible_quotes = plus(self.report.eligible_quotes, 1)?;
        let Ok((bids, asks)) = quote_depth(quote) else {
            self.report.invalid_quotes = plus(self.report.invalid_quotes, 1)?;
            return Ok(());
        };
        self.report.compared_quotes = plus(self.report.compared_quotes, 1)?;
        if ambiguous {
            self.report.ambiguous_quote_boundaries =
                plus(self.report.ambiguous_quote_boundaries, 1)?;
        }
        let (native_bids, native_asks) = self.depth();
        if bids == native_bids && asks == native_asks {
            self.report.exact_quotes = plus(self.report.exact_quotes, 1)?;
        } else {
            for (expected, actual) in [(&bids, &native_bids), (&asks, &native_asks)] {
                let mut difference = BTreeMap::<i64, (u64, u64)>::new();
                for &(p, q) in expected {
                    difference.entry(p).or_default().0 = q;
                }
                for &(p, q) in actual {
                    difference.entry(p).or_default().1 = q;
                }
                for (a, b) in difference.values() {
                    self.report.absolute_top_ten_quantity_difference = plus(
                        self.report.absolute_top_ten_quantity_difference,
                        a.abs_diff(*b),
                    )?;
                }
            }
            if self.report.first_differences.len() < self.example_cap {
                self.report.first_differences.push(SnapshotDifference {
                    quote_row: quote.meta.row,
                    time_ms: quote.meta.time_ms,
                    native_bids,
                    native_asks,
                    quote_bids: bids,
                    quote_asks: asks,
                });
            }
        }
        Ok(())
    }
    pub(super) fn depth(&self) -> Depth {
        (
            self.bids
                .iter()
                .rev()
                .take(10)
                .map(|(&p, &q)| (p, q))
                .collect(),
            self.asks.iter().take(10).map(|(&p, &q)| (p, q)).collect(),
        )
    }
    pub(super) fn finish(mut self) -> Result<ReconstructionReport> {
        self.report.missing_add_coverage.absent_distinct_ids_union = self
            .missing_ids
            .iter()
            .filter(|((_, class), _)| *class == "absent_from_member")
            .flat_map(|(_, ids)| ids.iter().copied())
            .collect::<BTreeSet<_>>()
            .len() as u64;
        self.report.unique_orders = self.orders.len() as u64;
        for order in self.orders.values() {
            self.report.invariants_ok &= order.added
                == plus(
                    plus(order.executions, order.cancellations)?,
                    order.remaining,
                )?;
            self.report.added_quantity = plus(self.report.added_quantity, order.added)?;
            self.report.executed_quantity = plus(self.report.executed_quantity, order.executions)?;
            self.report.cancelled_quantity =
                plus(self.report.cancelled_quantity, order.cancellations)?;
            self.report.remaining_quantity = plus(self.report.remaining_quantity, order.remaining)?;
            if order.price.is_none() {
                self.report.unpriced_remaining_quantity =
                    plus(self.report.unpriced_remaining_quantity, order.remaining)?;
            }
        }
        let displayed = self
            .bids
            .values()
            .chain(self.asks.values())
            .try_fold(0u64, |sum, &q| plus(sum, q))?;
        self.report.invariants_ok &= plus(displayed, self.report.unpriced_remaining_quantity)?
            == self.report.remaining_quantity;
        self.report.invariants_ok &=
            self.unpriced_remaining == self.report.unpriced_remaining_quantity;
        self.report.invariants_ok &= self.report.processed_order_rows == self.report.order_rows
            && self.report.processed_trade_rows == self.report.trade_rows;
        self.report.reconstruction_consistent = self.report.invariants_ok
            && self.report.compared_quotes > 0
            && self.report.exact_quotes == self.report.compared_quotes
            && self.report.consistency_violations == 0;
        Ok(self.report)
    }
}

fn order_example(row: &OrderRow) -> FindingExample {
    FindingExample {
        stream: "order",
        row: row.meta.row,
        time_ms: row.meta.time_ms,
        order_id: row.exchange_id,
        requested_quantity: row.quantity,
        applied_quantity: 0,
        detail: String::new(),
    }
}
fn trade_example(row: &TradeRow) -> FindingExample {
    FindingExample {
        stream: "trade",
        row: row.meta.row,
        time_ms: row.meta.time_ms,
        order_id: 0,
        requested_quantity: row.quantity,
        applied_quantity: 0,
        detail: String::new(),
    }
}

#[derive(Clone, Copy)]
pub(super) struct EventHead {
    order: bool,
    dependency: bool,
}

#[derive(Default)]
pub(super) struct NativeReplayCursor {
    orders: usize,
    trades: usize,
    pub(super) execution_count: u64,
    pub(super) execution_volume: u64,
    pub(super) previous: Option<SourceEndpoint>,
    last_deferred_trade: Option<usize>,
    ties: BTreeSet<u32>,
    last_numeric: Option<(u32, u64)>,
}

impl NativeReplayCursor {
    pub(super) fn new(case: &CorpusCase, state: &mut NativeState) -> Self {
        if state.report.availability != ReconstructionAvailability::Available {
            return Self::default();
        }
        let order_times = case
            .orders
            .iter()
            .flatten()
            .map(|r| r.meta.time_ms)
            .collect::<BTreeSet<_>>();
        let trade_times = case
            .trades
            .iter()
            .map(|r| r.meta.time_ms)
            .collect::<BTreeSet<_>>();
        let ties = order_times
            .intersection(&trade_times)
            .copied()
            .collect::<BTreeSet<_>>();
        state.report.cross_file_tie_groups = ties.len() as u64;
        Self {
            ties,
            ..Self::default()
        }
    }
    pub(super) fn is_tie(&self, time_ms: u32) -> bool {
        self.ties.contains(&time_ms)
    }
    pub(super) fn head(
        &self,
        case: &CorpusCase,
        state: &NativeState,
        variant: Variant,
    ) -> Option<EventHead> {
        let order = case.orders.as_ref().and_then(|rows| rows.get(self.orders));
        let trade = case.trades.get(self.trades);
        let mut dependency = false;
        let take_order = match (order, trade) {
            (Some(o), Some(t)) if o.meta.time_ms == t.meta.time_ms => match variant {
                Variant::OrdersFirst => true,
                Variant::TradesFirst => false,
                _ if is_sz(case) => o.exchange_id <= t.trade_id,
                _ => {
                    let required = if auction(case, t.meta.time_ms) {
                        [t.ask_order_id, t.bid_order_id]
                    } else if continuous(case, t.meta.time_ms) {
                        if t.side_code == "B" {
                            [t.ask_order_id, 0]
                        } else {
                            [t.bid_order_id, 0]
                        }
                    } else {
                        [0, 0]
                    };
                    dependency = required.iter().any(|id| {
                        *id != 0
                            && !state.orders.contains_key(id)
                            && state.first_adds.get(id).is_some_and(|add| {
                                add.time_ms == t.meta.time_ms && add.row >= o.meta.row
                            })
                    });
                    dependency
                }
            },
            (Some(o), Some(t)) => o.meta.time_ms < t.meta.time_ms,
            (Some(_), None) => true,
            (None, Some(_)) => false,
            (None, None) => return None,
        };
        Some(EventHead {
            order: take_order,
            dependency,
        })
    }
    pub(super) fn at(&self, case: &CorpusCase, head: EventHead) -> Timestamp {
        if head.order {
            case.orders.as_ref().expect("available orders")[self.orders]
                .meta
                .at
        } else {
            case.trades[self.trades].meta.at
        }
    }
    pub(super) fn endpoint(&self, case: &CorpusCase, head: EventHead) -> SourceEndpoint {
        if head.order {
            let row = &case.orders.as_ref().expect("available orders")[self.orders];
            SourceEndpoint {
                stream: "order",
                row: row.meta.row,
                time_ms: row.meta.time_ms,
                identifier: row.exchange_id,
            }
        } else {
            let row = &case.trades[self.trades];
            SourceEndpoint {
                stream: "trade",
                row: row.meta.row,
                time_ms: row.meta.time_ms,
                identifier: row.trade_id,
            }
        }
    }
    fn prefix(&self, next: Option<SourceEndpoint>) -> LogicalPrefix {
        LogicalPrefix {
            processed_order_rows: self.orders as u64,
            processed_trade_rows: self.trades as u64,
            previous: self.previous.clone(),
            next,
        }
    }
    pub(super) fn advance(
        &mut self,
        case: &CorpusCase,
        state: &mut NativeState,
        variant: Variant,
        head: EventHead,
    ) -> Result<()> {
        let endpoint = self.endpoint(case, head);
        if is_sz(case) && variant == Variant::Default && self.is_tie(endpoint.time_ms) {
            if self
                .last_numeric
                .is_some_and(|(ms, id)| ms == endpoint.time_ms && id >= endpoint.identifier)
            {
                state.report.numeric_ordering_conflicts =
                    plus(state.report.numeric_ordering_conflicts, 1)?;
                let mut example = if head.order {
                    order_example(&case.orders.as_ref().expect("available orders")[self.orders])
                } else {
                    trade_example(&case.trades[self.trades])
                };
                example.requested_quantity = 0;
                example.detail =
                    "numeric tie ordering conflicts with preserved per-file order or shares an ID"
                        .into();
                state.finding("numeric_ordering_conflict", example, true)?;
            }
            self.last_numeric = Some((endpoint.time_ms, endpoint.identifier));
        }
        self.previous = Some(endpoint);
        if head.dependency {
            state.report.dependency_order_advances =
                plus(state.report.dependency_order_advances, 1)?;
            if self.last_deferred_trade != Some(self.trades) {
                state.report.dependency_deferrals = plus(state.report.dependency_deferrals, 1)?;
                self.last_deferred_trade = Some(self.trades);
            }
        }
        if head.order {
            state.order(
                &case.orders.as_ref().expect("available orders")[self.orders],
                case,
                variant,
            )?;
            self.orders += 1;
        } else {
            let row = &case.trades[self.trades];
            // Raw counters describe source executions, even when consumption fails.
            if !(is_sz(case) && row.trade_code == "C") {
                self.execution_count = plus(self.execution_count, 1)?;
                self.execution_volume = plus(self.execution_volume, row.quantity)?;
            }
            state.trade(row, case)?;
            self.trades += 1;
        }
        Ok(())
    }
}

struct ReplayResult {
    report: ReconstructionReport,
    exact_counter_quotes: u64,
    exact_joint_quotes: u64,
}

fn reconstruct(
    case: &CorpusCase,
    variant: Variant,
    limits: ExperimentLimits,
    offset_ms: u32,
    mut audit: Option<&mut PrefixAudit>,
) -> Result<ReplayResult> {
    let mut state = NativeState::new(case, variant, limits.examples_per_category);
    if state.report.availability != ReconstructionAvailability::Available {
        return Ok(ReplayResult {
            report: state.report,
            exact_counter_quotes: 0,
            exact_joint_quotes: 0,
        });
    }
    let mut cursor = NativeReplayCursor::new(case, &mut state);
    let mut qi = 0;
    let (mut exact_counter_quotes, mut exact_joint_quotes) = (0, 0);
    loop {
        let head = cursor.head(case, &state, variant);
        let next = head.map(|h| cursor.endpoint(case, h));
        // This visit occurs once per source head pair, never once per quote.
        if let Some(audit) = audit.as_deref_mut() {
            audit.observe(case, &state, &cursor, next.clone())?;
        }
        while let Some(quote) = case.quotes.get(qi) {
            let boundary = quote
                .meta
                .time_ms
                .checked_add(offset_ms)
                .ok_or_else(|| error("shifted quote boundary overflow"))?;
            if next.as_ref().is_some_and(|e| e.time_ms <= boundary) {
                break;
            }
            if continuous(case, quote.meta.time_ms) {
                let (before, exact_before) =
                    (state.report.compared_quotes, state.report.exact_quotes);
                state.compare(quote, cursor.is_tie(boundary))?;
                if state.report.compared_quotes > before
                    && cursor.execution_count == quote.cumulative_trade_count
                    && cursor.execution_volume == quote.cumulative_volume
                {
                    exact_counter_quotes = plus(exact_counter_quotes, 1)?;
                    if state.report.exact_quotes > exact_before {
                        exact_joint_quotes = plus(exact_joint_quotes, 1)?;
                    }
                }
            }
            qi += 1;
        }
        let Some(head) = head else {
            break;
        };
        cursor.advance(case, &mut state, variant, head)?;
    }
    Ok(ReplayResult {
        report: state.finish()?,
        exact_counter_quotes,
        exact_joint_quotes,
    })
}

struct IndexedQuote {
    index: usize,
    depth: Depth,
}

#[derive(Default)]
struct PrefixMatches {
    count: u64,
    first: Option<LogicalPrefix>,
    last: Option<LogicalPrefix>,
}

struct PrefixAudit {
    report: TimingDiagnostics,
    by_count: BTreeMap<u64, Vec<IndexedQuote>>,
    matches: Vec<PrefixMatches>,
    example_cap: usize,
}

#[derive(Default)]
struct ExecutionPrefix {
    volume: Option<u64>,
    last_time: Option<u32>,
    next_time: Option<u32>,
}

impl PrefixAudit {
    fn new(case: &CorpusCase, limits: ExperimentLimits) -> Result<Self> {
        let availability = if case.orders.is_some() {
            ReconstructionAvailability::Available
        } else {
            ReconstructionAvailability::Unavailable
        };
        // Retain only the execution prefixes requested by genuine quote counters.
        let mut execution_prefixes = BTreeMap::<u64, ExecutionPrefix>::new();
        for quote in &case.quotes {
            execution_prefixes
                .entry(quote.cumulative_trade_count)
                .or_default();
        }
        let (mut count, mut volume, mut last_time) = (0u64, 0u64, None);
        for row in case
            .trades
            .iter()
            .filter(|row| !(is_sz(case) && row.trade_code == "C"))
        {
            if let Some(prefix) = execution_prefixes.get_mut(&count) {
                *prefix = ExecutionPrefix {
                    volume: Some(volume),
                    last_time,
                    next_time: Some(row.meta.time_ms),
                };
            }
            count = plus(count, 1)?;
            volume = plus(volume, row.quantity)?;
            last_time = Some(row.meta.time_ms);
        }
        if let Some(prefix) = execution_prefixes.get_mut(&count) {
            *prefix = ExecutionPrefix {
                volume: Some(volume),
                last_time,
                next_time: None,
            };
        }
        let mut report = TimingDiagnostics {
            counter_quotes: case.quotes.len() as u64,
            valid_counter_quotes: 0,
            invalid_counter_quotes: 0,
            invalid_counter_examples: Vec::new(),
            fixed_offset: FixedOffsetDiagnostics {
                calibration: CalibrationStatus::EmptyIntersection,
                feasible_offset_ms: None,
                selected_offset_ms: None,
                availability,
                eligible_quotes: 0,
                invalid_depth_quotes: 0,
                compared_quotes: 0,
                exact_depth_quotes: 0,
                exact_counter_quotes: 0,
                exact_joint_quotes: 0,
                consistent: false,
                first_differences: Vec::new(),
            },
            prefix: PrefixDiagnostics {
                availability,
                eligible_quotes: 0,
                invalid_depth_quotes: 0,
                invalid_counter_quotes: 0,
                compared_quotes: 0,
                compatible_quotes: 0,
                ambiguous_quotes: 0,
                unmatched_quotes: 0,
                candidate_comparisons: 0,
                comparison_limit: limits.max_prefix_comparisons,
                all_compatible: false,
                compatible_certificates: Vec::new(),
                ambiguous_certificates: Vec::new(),
                unmatched_certificates: Vec::new(),
            },
        };
        let (mut lower, mut upper) = (0i64, 1000i64);
        let mut by_count = BTreeMap::<u64, Vec<IndexedQuote>>::new();
        for (index, quote) in case.quotes.iter().enumerate() {
            quote
                .meta
                .time_ms
                .checked_add(1000)
                .ok_or_else(|| error("quote labeled-second endpoint overflow"))?;
            let prefix = execution_prefixes
                .get(&quote.cumulative_trade_count)
                .expect("all genuine quote counters were indexed");
            let expected = prefix.volume;
            let valid = expected == Some(quote.cumulative_volume);
            if valid {
                report.valid_counter_quotes = plus(report.valid_counter_quotes, 1)?;
                if let Some(last) = prefix.last_time {
                    lower = lower.max(i64::from(last) - i64::from(quote.meta.time_ms));
                }
                if let Some(next) = prefix.next_time {
                    upper = upper.min(i64::from(next) - i64::from(quote.meta.time_ms));
                }
            } else {
                report.invalid_counter_quotes = plus(report.invalid_counter_quotes, 1)?;
                if report.invalid_counter_examples.len() < limits.examples_per_category {
                    report
                        .invalid_counter_examples
                        .push(CounterMetadataExample {
                            quote_row: quote.meta.row,
                            cumulative_trade_count: quote.cumulative_trade_count,
                            cumulative_volume: quote.cumulative_volume,
                            expected_prefix_volume: expected,
                        });
                }
            }
            if continuous(case, quote.meta.time_ms) {
                report.prefix.eligible_quotes = plus(report.prefix.eligible_quotes, 1)?;
                if !valid {
                    report.prefix.invalid_counter_quotes =
                        plus(report.prefix.invalid_counter_quotes, 1)?;
                }
                match quote_depth(quote) {
                    Err(_) => {
                        report.prefix.invalid_depth_quotes =
                            plus(report.prefix.invalid_depth_quotes, 1)?
                    }
                    Ok(depth) if valid && availability == ReconstructionAvailability::Available => {
                        by_count
                            .entry(quote.cumulative_trade_count)
                            .or_default()
                            .push(IndexedQuote { index, depth });
                        report.prefix.compared_quotes = plus(report.prefix.compared_quotes, 1)?;
                    }
                    Ok(_) => {}
                }
            }
        }
        report.fixed_offset.calibration = if report.invalid_counter_quotes > 0 {
            CalibrationStatus::InvalidMetadata
        } else if lower < upper {
            CalibrationStatus::Calibrated
        } else {
            CalibrationStatus::EmptyIntersection
        };
        if report.fixed_offset.calibration == CalibrationStatus::Calibrated {
            let lower =
                u32::try_from(lower).map_err(|_| error("calibrated lower endpoint outside u32"))?;
            let upper =
                u32::try_from(upper).map_err(|_| error("calibrated upper endpoint outside u32"))?;
            report.fixed_offset.feasible_offset_ms = Some(OffsetInterval {
                lower_inclusive: lower,
                upper_exclusive: upper,
            });
            report.fixed_offset.selected_offset_ms = Some(lower);
        }
        Ok(Self {
            report,
            by_count,
            matches: (0..case.quotes.len())
                .map(|_| PrefixMatches::default())
                .collect(),
            example_cap: limits.examples_per_category,
        })
    }
    fn observe(
        &mut self,
        case: &CorpusCase,
        state: &NativeState,
        cursor: &NativeReplayCursor,
        next: Option<SourceEndpoint>,
    ) -> Result<()> {
        let Some(quotes) = self.by_count.get(&cursor.execution_count) else {
            return Ok(());
        };
        let lower = cursor.previous.as_ref().map_or(0, |previous| {
            quotes.partition_point(|entry| {
                case.quotes[entry.index].meta.time_ms.saturating_add(1000) <= previous.time_ms
            })
        });
        let upper = next.as_ref().map_or(quotes.len(), |next| {
            quotes.partition_point(|entry| case.quotes[entry.index].meta.time_ms <= next.time_ms)
        });
        if lower >= upper {
            return Ok(());
        }
        let depth = state.depth();
        for entry in &quotes[lower..upper] {
            if self.report.prefix.candidate_comparisons >= self.report.prefix.comparison_limit {
                return Err(error("native quote/prefix comparison budget exhausted"));
            }
            self.report.prefix.candidate_comparisons =
                plus(self.report.prefix.candidate_comparisons, 1)?;
            let quote = &case.quotes[entry.index];
            if cursor.execution_volume == quote.cumulative_volume && depth == entry.depth {
                let matches = &mut self.matches[entry.index];
                matches.count = plus(matches.count, 1)?;
                let prefix = cursor.prefix(next.clone());
                if matches.first.is_none() {
                    matches.first = Some(prefix.clone());
                }
                matches.last = Some(prefix);
            }
        }
        Ok(())
    }
    fn finish(mut self, case: &CorpusCase) -> Result<TimingDiagnostics> {
        for entry in self.by_count.values().flatten() {
            let matches = &self.matches[entry.index];
            let prefix = &mut self.report.prefix;
            if matches.count > 0 {
                prefix.compatible_quotes = plus(prefix.compatible_quotes, 1)?;
            } else {
                prefix.unmatched_quotes = plus(prefix.unmatched_quotes, 1)?;
            }
            if matches.count > 1 {
                prefix.ambiguous_quotes = plus(prefix.ambiguous_quotes, 1)?;
            }
            let destination = if matches.count == 0 {
                &mut prefix.unmatched_certificates
            } else if matches.count > 1 {
                &mut prefix.ambiguous_certificates
            } else {
                &mut prefix.compatible_certificates
            };
            if destination.len() < self.example_cap {
                let quote = &case.quotes[entry.index];
                destination.push(PrefixCertificate {
                    quote_row: quote.meta.row,
                    cumulative_trade_count: quote.cumulative_trade_count,
                    cumulative_volume: quote.cumulative_volume,
                    matching_prefixes: matches.count,
                    first: matches.first.clone(),
                    last: matches.last.clone(),
                });
            }
        }
        self.report.prefix.all_compatible = self.report.prefix.compared_quotes > 0
            && self.report.prefix.compatible_quotes == self.report.prefix.compared_quotes;
        Ok(self.report)
    }
}

pub fn run_matching(
    case: &CorpusCase,
    commands: &[TargetCommand],
    limits: ExperimentLimits,
) -> Result<MatchingReport> {
    limits_valid(limits)?;
    validate_case(case)?;
    if commands.len() > limits.command_budget {
        return Err(error("command input exceeds explicit budget"));
    }
    let max_source_rows = [
        case.quotes.len(),
        case.orders.as_ref().map_or(0, Vec::len),
        case.trades.len(),
        case.queues.as_ref().map_or(0, Vec::len),
    ]
    .into_iter()
    .try_fold(0usize, |sum, rows| {
        sum.checked_add(rows)
            .ok_or_else(|| error("source row bound overflow"))
    })?;
    let max_fills = case
        .quotes
        .len()
        .checked_add(commands.len())
        .and_then(|bound| bound.checked_mul(20))
        .ok_or_else(|| error("matching fill bound overflow"))?;
    let mut engine = crate::lob_engine::SnapshotMatchEngine::try_new_diagnostic(
        case,
        crate::lob_engine::EngineLimits {
            max_source_rows,
            command_budget: limits.command_budget,
            examples_per_category: limits.examples_per_category,
            max_fills,
        },
    )?;
    // All commands are admitted before any replay mutation, retaining the
    // legacy whole-input rejection boundary and stable equal-time order.
    for command in commands {
        engine.try_submit(command.clone())?;
    }
    engine.try_finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use alfars_data::legacy::execution::lob_experiment::{
        ReadLimits, inventory_archive, read_case,
    };
    use std::path::PathBuf;

    fn real_case(year: i32, month: u8, day: u8, symbol: &str) -> CorpusCase {
        let root = PathBuf::from(
            std::env::var_os("ALFARS_LOB_DATA_ROOT")
                .expect("set ALFARS_LOB_DATA_ROOT to the authentic stock_l2 archive directory"),
        );
        let date = Date::from_civil(year, month, day).expect("reviewed corpus date");
        let inventory = inventory_archive(&root, date, ReadLimits::default())
            .expect("read real archive inventory");
        read_case(
            &inventory,
            CaseSelection {
                date,
                symbol: symbol.into(),
            },
            ReadLimits::default(),
        )
        .expect("decode real selected members")
    }

    #[test]
    #[ignore = "requires authentic archives and ALFARS_LOB_DATA_ROOT; run explicitly"]
    fn lob_reconstruction_v2_real_causal_anchors() {
        let golden: serde_json::Value = serde_json::from_str(include_str!(
            "../../tests/golden/lob_reconstruction_v2.json"
        ))
        .unwrap();
        let baseline_path = std::env::var("ALFARS_LOB_ASSUMPTIONS_JSON")
            .expect("set ALFARS_LOB_ASSUMPTIONS_JSON to run real causal anchors");
        let baseline: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(baseline_path).unwrap()).unwrap();
        for expected in golden["cases"].as_array().unwrap() {
            let date = expected["date"].as_str().unwrap();
            let symbol = expected["symbol"].as_str().unwrap();
            let case = real_case(
                date[..4].parse().unwrap(),
                date[4..6].parse().unwrap(),
                date[6..].parse().unwrap(),
                symbol,
            );
            let old = baseline["cases"]
                .as_array()
                .unwrap()
                .iter()
                .find(|old| old["date"] == date && old["symbol"] == symbol)
                .unwrap();
            assert_eq!(
                serde_json::to_value(&case.members).unwrap(),
                old["members"],
                "unchanged authentic member identities {date} {symbol}"
            );
            let report = run_case(&case).unwrap();
            assert!(report.invariants_ok);
            assert_eq!(report.profile_id, golden["profile_id"].as_str().unwrap());
            assert_eq!(
                serde_json::to_value(&report.matching).unwrap(),
                old["outcome"]["matching"],
                "all matching facts remain identical {date} {symbol}"
            );
            let native = &report.variants[0];
            let available = expected["available"].as_bool().unwrap();
            assert_eq!(
                native.availability == ReconstructionAvailability::Available,
                available
            );
            assert_eq!(
                native.exact_quotes,
                expected["literal_exact"].as_u64().unwrap()
            );
            assert_eq!(
                native.compared_quotes,
                expected["compared"].as_u64().unwrap()
            );
            let timing = &report.timing;
            assert_eq!(timing.invalid_counter_quotes, 0);
            assert_eq!(timing.valid_counter_quotes, case.quotes.len() as u64);
            if let Some(interval) = expected["offset_interval_ms"].as_array() {
                let lower = u32::try_from(interval[0].as_u64().unwrap()).unwrap();
                let upper = u32::try_from(interval[1].as_u64().unwrap()).unwrap();
                assert_eq!(
                    timing.fixed_offset.feasible_offset_ms,
                    Some(OffsetInterval {
                        lower_inclusive: lower,
                        upper_exclusive: upper
                    })
                );
                assert_eq!(timing.fixed_offset.selected_offset_ms, Some(lower));
                assert_eq!(
                    timing.fixed_offset.exact_counter_quotes,
                    native.compared_quotes
                );
            } else if symbol.ends_with("SH") && available {
                assert_eq!(
                    timing.fixed_offset.calibration,
                    CalibrationStatus::EmptyIntersection
                );
            }
            assert_eq!(
                timing.fixed_offset.exact_depth_quotes,
                expected["fixed_exact"].as_u64().unwrap()
            );
            if let Some(compatible) = expected["prefix_compatible"].as_u64() {
                assert_eq!(timing.prefix.compatible_quotes, compatible);
            }
            assert_eq!(
                timing.prefix.compatible_quotes + timing.prefix.unmatched_quotes,
                timing.prefix.compared_quotes
            );
            assert!(timing.prefix.ambiguous_quotes <= timing.prefix.compatible_quotes);
            assert!(timing.prefix.candidate_comparisons <= timing.prefix.comparison_limit);
            assert_eq!(timing.prefix.availability, native.availability);
            let coverage = &native.missing_add_coverage;
            assert_eq!(
                coverage
                    .executions
                    .get("absent_from_member")
                    .map_or(0, |group| group.occurrences),
                expected["absent_execution_occurrences"].as_u64().unwrap()
            );
            assert_eq!(
                coverage
                    .cancellations
                    .get("absent_from_member")
                    .map_or(0, |group| group.occurrences),
                expected["absent_cancel_occurrences"].as_u64().unwrap()
            );
            assert_eq!(
                coverage.absent_distinct_ids_union,
                expected["absent_distinct_union"].as_u64().unwrap()
            );
            assert_eq!(coverage.availability, native.availability);
            if available {
                assert!(!coverage.executions.contains_key("later_same_timestamp"));
            }
            for anchor in golden["own_best"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|anchor| anchor["date"] == date && anchor["symbol"] == symbol)
            {
                let row = anchor["order_row"].as_u64().unwrap();
                let id = anchor["order_id"].as_u64().unwrap();
                let derived = native
                    .derived_prices
                    .iter()
                    .find(|derived| derived.order_row == row)
                    .unwrap();
                assert_eq!(derived.order_id, id);
                assert_eq!(
                    derived.raw_price_ticks,
                    anchor["raw_price_ticks"].as_i64().unwrap()
                );
                assert_eq!(derived.price_ticks, anchor["derived_price_ticks"].as_i64());
                let mut quantity = 0u64;
                for trade_row in anchor["execution_rows"].as_array().unwrap() {
                    let trade = case
                        .trades
                        .iter()
                        .find(|trade| Some(trade.meta.row) == trade_row.as_u64())
                        .unwrap();
                    assert!(trade.ask_order_id == id || trade.bid_order_id == id);
                    assert_eq!(Some(trade.price), derived.price_ticks);
                    quantity = quantity.checked_add(trade.quantity).unwrap();
                }
                assert_eq!(quantity, anchor["executed_quantity"].as_u64().unwrap());
            }
            assert_eq!(native.derived_prices.len() as u64, native.own_best_orders);
            if date == "20251231" && symbol == "600000.SH" {
                assert!(native.dependency_deferrals > 0);
                assert!(
                    report.variants[2]
                        .missing_add_coverage
                        .executions
                        .contains_key("later_same_timestamp")
                );
                let anchor = &golden["sh_same_timestamp_dependency"];
                let order = case
                    .orders
                    .as_ref()
                    .unwrap()
                    .iter()
                    .find(|row| Some(row.meta.row) == anchor["order_row"].as_u64())
                    .unwrap();
                let trade = case
                    .trades
                    .iter()
                    .find(|row| Some(row.meta.row) == anchor["trade_row"].as_u64())
                    .unwrap();
                assert_eq!(order.meta.time_ms, trade.meta.time_ms);
                assert_eq!(order.exchange_id, trade.ask_order_id);
                assert_eq!(order.quantity, 500);
                assert_eq!(trade.quantity, 200);
                let quote = case.quotes.iter().find(|row| row.meta.row == 182).unwrap();
                assert_eq!(
                    (quote.cumulative_trade_count, quote.cumulative_volume),
                    (149, 216200)
                );
                assert!(case.trades[148].meta.time_ms > quote.meta.time_ms);
            }
            // Full replay determinism includes head-pair certificates and coverage sets.
            assert_eq!(
                serde_json::to_vec(&report).unwrap(),
                serde_json::to_vec(&run_case(&case).unwrap()).unwrap()
            );
        }
    }

    #[test]
    #[ignore = "requires authentic archives and ALFARS_LOB_DATA_ROOT; run explicitly"]
    fn lob_reconstruction_v2_real_bounds_and_counter_rejection() {
        let case = real_case(2017, 1, 6, "000001.SZ");
        let error = run_case_with_limits(
            &case,
            ExperimentLimits {
                max_prefix_comparisons: 1,
                ..ExperimentLimits::default()
            },
        )
        .unwrap_err();
        assert!(error.0.contains("comparison budget exhausted"));
        // An authentic trade-file prefix cannot substantiate full-day counters.
        // No source row's fields are fabricated or changed.
        let mut truncated = case.clone();
        truncated.trades.truncate(1);
        let audit = PrefixAudit::new(&truncated, ExperimentLimits::default()).unwrap();
        assert_eq!(
            audit.report.fixed_offset.calibration,
            CalibrationStatus::InvalidMetadata
        );
        assert!(audit.report.invalid_counter_quotes > 0);
        assert_eq!(audit.report.fixed_offset.selected_offset_ms, None);
        assert!(!audit.report.prefix.all_compatible);
        // Counter calibration depends on genuine trade prefixes and quote
        // counters, independently of whether a native order product is present.
        let mut absent_orders = case;
        absent_orders.orders = None;
        let absent = run_case(&absent_orders).unwrap();
        assert_eq!(absent.timing.fixed_offset.selected_offset_ms, Some(10));
        assert_eq!(
            absent.timing.fixed_offset.availability,
            ReconstructionAvailability::Unavailable
        );
        assert_eq!(absent.timing.prefix.compared_quotes, 0);
        assert!(!absent.timing.prefix.all_compatible);
    }

    #[test]
    #[ignore = "requires authentic archives and ALFARS_LOB_DATA_ROOT; run explicitly"]
    fn lob_experiment_real_reconstruction_audit() {
        for (y, m, d, sz_orders, sz_trades, sh_orders, sh_trades) in [
            (2017, 1, 6, 23222, 18108, None, 10489),
            (2025, 12, 31, 78039, 68336, Some(63852), 49298),
            (2026, 7, 24, 122592, 114926, Some(67401), 50647),
        ] {
            for (symbol, orders, trades) in [
                ("000001.SZ", Some(sz_orders), sz_trades),
                ("600000.SH", sh_orders, sh_trades),
            ] {
                let case = real_case(y, m, d, symbol);
                assert_eq!(case.orders.as_ref().map(Vec::len), orders);
                assert_eq!(case.trades.len(), trades);
                let report = run_case(&case).expect("real replay");
                assert!(report.invariants_ok);
                assert_eq!(
                    report.availability,
                    if orders.is_some() {
                        ReconstructionAvailability::Available
                    } else {
                        ReconstructionAvailability::Unavailable
                    }
                );
                assert_eq!(
                    serde_json::to_vec(&report).unwrap(),
                    serde_json::to_vec(&run_case(&case).unwrap()).unwrap()
                );
                for variant in report
                    .variants
                    .iter()
                    .filter(|r| r.availability == ReconstructionAvailability::Available)
                {
                    assert_eq!(variant.processed_order_rows, variant.order_rows);
                    assert_eq!(variant.processed_trade_rows, variant.trade_rows);
                    assert_eq!(
                        variant.added_quantity,
                        variant.executed_quantity
                            + variant.cancelled_quantity
                            + variant.remaining_quantity
                    );
                    assert!(variant.compared_quotes > 0);
                }
            }
        }
    }

    #[test]
    #[ignore = "requires authentic archives and ALFARS_LOB_DATA_ROOT; run explicitly"]
    fn lob_experiment_real_matching_conservation() {
        let case = real_case(2017, 1, 6, "000001.SZ");
        let golden: serde_json::Value = serde_json::from_str(include_str!(
            "../../../tests/golden/lob_assumptions_v1.json"
        ))
        .unwrap();
        for field in ["quote_member_sha256", "order_member_sha256"] {
            assert!(
                case.members
                    .iter()
                    .any(|member| Some(member.sha256.as_str()) == golden[field].as_str()),
                "fixed source fingerprint {field}"
            );
        }
        let row = case
            .orders
            .as_ref()
            .unwrap()
            .iter()
            .find(|row| row.meta.row == 2519)
            .expect("fixed genuine order row");
        assert_eq!(
            (row.exchange_id, row.quantity, row.side_code.as_str()),
            (197885, 400, "S")
        );
        let command = TargetCommand {
            idempotency_key: "golden-source-row-2519".into(),
            at: row.meta.at,
            target: -400,
        };
        let report = run_matching(
            &case,
            std::slice::from_ref(&command),
            ExperimentLimits::default(),
        )
        .unwrap();
        assert!(report.invariants_ok);
        assert_eq!(report.fills.len(), 1);
        let fill = &report.fills[0];
        assert!(fill.at > command.at);
        assert_eq!(fill.quote_row, golden["quote_data_row"].as_u64().unwrap());
        assert_eq!(fill.price_ticks, golden["price_ticks"].as_i64().unwrap());
        assert_eq!(
            fill.signed_quantity,
            golden["signed_quantity"].as_i64().unwrap()
        );
        assert_eq!(
            fill.visible_level_after,
            golden["best_bid_remaining"].as_u64().unwrap()
        );
        assert_eq!(
            report.signed_position,
            golden["signed_position"].as_i64().unwrap()
        );
        assert_eq!(
            report.signed_notional_ticks,
            i128::from(golden["signed_notional_ticks"].as_i64().unwrap())
        );
        assert_eq!(report.outcomes[0].residual_quantity, 0);
        let repeated = run_matching(
            &case,
            &[command.clone(), command.clone()],
            ExperimentLimits::default(),
        )
        .unwrap();
        assert_eq!(repeated.duplicate_commands, 1);
        assert_eq!(
            serde_json::to_vec(&report.fills).unwrap(),
            serde_json::to_vec(&repeated.fills).unwrap()
        );
        let mut conflict = diagnostic_commands(&case, 2).unwrap().pop().unwrap();
        conflict.idempotency_key = command.idempotency_key.clone();
        assert!(run_matching(&case, &[command, conflict], ExperimentLimits::default()).is_err());
        let commands = diagnostic_commands(&case, 256).unwrap();
        let lifecycle = run_matching(&case, &commands, ExperimentLimits::default()).unwrap();
        assert!(lifecycle.invariants_ok);
        assert!(lifecycle.fills.iter().any(|f| f.signed_quantity > 0));
        assert!(lifecycle.fills.iter().any(|f| f.signed_quantity < 0));
        assert_eq!(
            serde_json::to_vec(&lifecycle).unwrap(),
            serde_json::to_vec(
                &run_matching(&case, &commands, ExperimentLimits::default()).unwrap()
            )
            .unwrap()
        );
        let empty = run_matching(&case, &[], ExperimentLimits::default()).unwrap();
        assert_eq!(empty.signed_position, 0);

        // A genuine quote prefix closes before either genuine command can fill.
        // This tests lifecycle controls without inventing a market observation.
        let mut prefix = case.clone();
        prefix.quotes.retain(|quote| quote.meta.at < commands[0].at);
        let unfinished =
            run_matching(&prefix, &commands[..2], ExperimentLimits::default()).unwrap();
        assert!(unfinished.fills.is_empty());
        assert_eq!(
            unfinished.outcomes[0].disposition,
            TargetDisposition::Superseded
        );
        assert_eq!(
            unfinished.outcomes[1].disposition,
            TargetDisposition::SessionEnded
        );
        assert_eq!(unfinished.signed_superseded_residual, commands[0].target);
        assert_eq!(unfinished.signed_terminal_residual, commands[1].target);
    }

    #[test]
    #[ignore = "requires authentic archives and ALFARS_LOB_DATA_ROOT; run explicitly"]
    fn lob_experiment_real_multi_quote_carry() {
        let case = real_case(2025, 12, 31, "600000.SH");
        let golden: serde_json::Value = serde_json::from_str(include_str!(
            "../../../tests/golden/lob_assumptions_v1.json"
        ))
        .unwrap();
        let golden = &golden["carry"];
        for field in ["quote_member_sha256", "order_member_sha256"] {
            assert!(
                case.members
                    .iter()
                    .any(|member| Some(member.sha256.as_str()) == golden[field].as_str())
            );
        }
        let orders = case.orders.as_ref().unwrap();
        let buy = orders.iter().find(|row| row.meta.row == 5390).unwrap();
        let sell = orders.iter().find(|row| row.meta.row == 8358).unwrap();
        assert_eq!(
            (
                buy.exchange_id,
                buy.quantity,
                buy.side_code.as_str(),
                buy.meta.time_ms
            ),
            (993681, 200000, "B", 34_276_310)
        );
        assert_eq!(
            (
                sell.exchange_id,
                sell.quantity,
                sell.side_code.as_str(),
                sell.meta.time_ms
            ),
            (2393796, 462500, "S", 34_670_260)
        );
        let commands = [
            TargetCommand {
                idempotency_key: "carry-source-order-5390".into(),
                at: buy.meta.at,
                target: i64::try_from(buy.quantity).unwrap(),
            },
            TargetCommand {
                idempotency_key: "carry-source-order-8358".into(),
                at: sell.meta.at,
                target: -i64::try_from(sell.quantity).unwrap(),
            },
        ];
        let report = run_matching(&case, &commands, ExperimentLimits::default()).unwrap();
        assert!(report.invariants_ok);
        assert_eq!(
            report.signed_position,
            golden["signed_position"].as_i64().unwrap()
        );
        assert_eq!(
            report.signed_notional_ticks,
            i128::from(golden["signed_notional_ticks"].as_i64().unwrap())
        );
        assert_eq!(
            report.outcomes[1].requested_delta,
            golden["sell_requested_delta"].as_i64().unwrap()
        );
        assert_eq!(report.outcomes[1].residual_quantity, 0);
        assert_eq!(report.carried_quote_boundaries, 1);
        assert_eq!(
            report
                .fills
                .iter()
                .filter(|fill| fill.quote_row == 339)
                .map(|fill| fill.signed_quantity)
                .sum::<i64>(),
            -629000
        );
        let last = report.fills.last().unwrap();
        assert_eq!(
            (
                last.quote_row,
                last.price_ticks,
                last.signed_quantity,
                last.visible_level_before,
                last.visible_level_after
            ),
            (340, 122200, -33500, 37300, 3800)
        );
        assert!(
            report
                .fills
                .iter()
                .filter(|fill| fill.signed_quantity > 0)
                .all(|fill| fill.quote_row == 208)
        );

        // Re-deliver the unchanged genuine source quote: this is a duplicate
        // transport event, never a fabricated price/quantity observation.
        let mut redelivered = case.clone();
        let index = redelivered
            .quotes
            .iter()
            .position(|quote| quote.meta.row == 339)
            .unwrap();
        redelivered
            .quotes
            .insert(index + 1, redelivered.quotes[index].clone());
        let duplicate = run_matching(&redelivered, &commands, ExperimentLimits::default()).unwrap();
        assert_eq!(duplicate.duplicate_quotes, report.duplicate_quotes + 1);
        assert_eq!(
            serde_json::to_vec(&duplicate.fills).unwrap(),
            serde_json::to_vec(&report.fills).unwrap()
        );

        // Close the authentic quote prefix after the first partial sweep.
        let mut prefix = case.clone();
        prefix.quotes.retain(|quote| quote.meta.row <= 339);
        let unfinished = run_matching(&prefix, &commands, ExperimentLimits::default()).unwrap();
        assert_eq!(unfinished.signed_position, -429000);
        assert_eq!(unfinished.signed_terminal_residual, -33500);
        assert_eq!(unfinished.signed_superseded_residual, 0);
        assert_eq!(
            unfinished.outcomes[1].disposition,
            TargetDisposition::SessionEnded
        );
    }
}
