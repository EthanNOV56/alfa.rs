//! Stateful, finite-source CN L2 engines; see algo:lob-experiment A-07..A-09.
//!
//! Public constructors accept full Data-owned selections. Observed depth is
//! always accompanied by quality; these engines confer no production admission.

use super::corpus::{CaseSelection, CorpusCase, LobVenue, MemberEvidence, MemberKind, RowMeta};
use super::native::{
    ExperimentError, PROFILE_ID, SourceEndpoint, TargetCommand, error, validate_case,
};
use alfars_core::time::Timestamp;
use serde::Serialize;
use std::collections::BTreeSet;

mod matching;
mod replay;

pub use matching::SnapshotMatchEngine;
pub use replay::OrderBookReplay;

pub type EngineError = ExperimentError;

#[derive(Debug, Clone, Copy, Serialize)]
pub struct EngineLimits {
    pub max_source_rows: usize,
    pub command_budget: usize,
    pub examples_per_category: usize,
    pub max_fills: usize,
}

impl Default for EngineLimits {
    fn default() -> Self {
        Self {
            max_source_rows: 4_000_000,
            command_budget: 256,
            examples_per_category: 32,
            max_fills: 1_000_000,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AssumptionBasis {
    Documented,
    Inferred,
    Provisional,
}

#[derive(Debug, Clone, Serialize)]
pub struct EngineAssumption {
    pub name: &'static str,
    pub basis: AssumptionBasis,
    pub rule: &'static str,
}

#[derive(Debug, Clone, Serialize)]
pub struct EngineAssumptions {
    pub profile_id: &'static str,
    pub price_unit: &'static str,
    pub quantity_unit: &'static str,
    pub time_basis: &'static str,
    pub source_sequence_available: bool,
    pub receipt_time_available: bool,
    pub provider_confirmed: bool,
    pub rules: Vec<EngineAssumption>,
}

#[derive(Debug, Clone, Serialize)]
pub struct EngineProvenance {
    pub selection: CaseSelection,
    pub venue: LobVenue,
    pub members: Vec<MemberEvidence>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ReconstructionStatus {
    Unavailable,
    Unverified,
    KnownIncomplete,
}

#[derive(Debug, Clone, Serialize)]
pub struct ReconstructionQuality {
    pub status: ReconstructionStatus,
    pub processed_order_rows: u64,
    pub processed_trade_rows: u64,
    pub observed_violations: u64,
    /// Order-reference deficits; two failed sides of an execution count twice.
    pub unapplied_quantity: u64,
    pub unpriced_remaining_quantity: u64,
    pub compared_snapshots: u64,
    pub exact_snapshots: u64,
    /// Selected frontier exhaustion, never a completeness certification.
    pub source_exhausted: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct ReconstructedBook {
    pub at: Option<Timestamp>,
    pub last_event: Option<SourceEndpoint>,
    pub profile_id: &'static str,
    pub selection: CaseSelection,
    pub bids: Vec<(i64, u64)>,
    pub asks: Vec<(i64, u64)>,
    pub cumulative_trade_count: u64,
    pub cumulative_volume: u64,
    pub quality: ReconstructionQuality,
}

#[derive(Debug, Clone, Serialize)]
pub struct MatchingView {
    pub at: Option<Timestamp>,
    pub profile_id: &'static str,
    pub selection: CaseSelection,
    pub liquidity_basis: &'static str,
    pub signed_position: i64,
    pub signed_notional_ticks: i128,
    pub active_target: Option<TargetCommand>,
    pub residual_quantity: Option<i64>,
    pub processed_quote_rows: u64,
    pub eligible_quotes: u64,
    pub valid_quotes: u64,
    pub invalid_quotes: u64,
    pub duplicate_quotes: u64,
    pub submitted_commands: u64,
    pub duplicate_commands: u64,
    pub fill_count: usize,
}

pub(super) fn assumptions() -> EngineAssumptions {
    use AssumptionBasis::{Documented, Inferred, Provisional};
    let rules = [
        ("sz_order_codes", Documented, "0=limit, 1=market, U=own-best; retained documented corpus definitions"),
        ("sz_trade_codes", Documented, "0=execution, C=cancellation; cancellation names exactly one side"),
        ("queue_direction", Documented, "65=ask, 66=bid; queue rows are provenance and never matching liquidity"),
        ("sz_own_best", Inferred, "Every U takes the observed same-side best at arrival, regardless of raw positive or zero price; absence stays unpriced"),
        ("sse_event_codes", Inferred, "A=add, D=cancel, S=status, consistent with published event taxonomy; provider mapping remains unconfirmed"),
        ("sse_resting_remainder", Inferred, "Continuous A quantity is resting remainder; continuous executions consume only the passive order; auctions consume both references"),
        ("sse_cancel_quantity", Inferred, "D quantity is cancellation quantity, not post-cancel remaining quantity"),
        ("sse_status_codes", Provisional, "S/I=initialization or pre-open, S/O=opening-auction completion, S/J=closing-auction entry, S/C=close; diagnostic only, no reset or liquidity"),
        ("sse_blank_trade_codes", Provisional, "Blank, space or NUL record codes with positive execution price and quantity are executions; raw encodings remain distinct"),
        ("ancillary_metadata", Provisional, "Quote flags and SZ ancillary order code 0 are metadata with no book mutation; blank, space and NUL are retained separately"),
        ("event_ordering", Inferred, "Preserve each file order; SZ numeric tie ordering and SH same-time passive-add dependencies follow the v2 profile; no future-time liquidity"),
        ("snapshot_visibility", Inferred, "Use original quote timestamps and displayed integer depth; inferred clock offsets and native depth never supply matching liquidity"),
        ("source_quality", Provisional, "No source sequence or receipt timestamp is available; zero observed defects and exact snapshots cannot certify exchange completeness"),
    ].into_iter().map(|(name, basis, rule)| EngineAssumption { name, basis, rule }).collect();
    EngineAssumptions {
        profile_id: PROFILE_ID,
        price_unit: "integer 1e-4 CNY",
        quantity_unit: "integer shares",
        time_basis: "UTC derived from original Asia/Shanghai labels (UTC+08:00)",
        source_sequence_available: false,
        receipt_time_available: false,
        provider_confirmed: false,
        rules,
    }
}

pub(super) fn source_watermark(case: &CorpusCase) -> Result<Timestamp, EngineError> {
    case.quotes
        .iter()
        .map(|r| r.meta.at)
        .chain(case.orders.iter().flatten().map(|r| r.meta.at))
        .chain(case.trades.iter().map(|r| r.meta.at))
        .max()
        .ok_or_else(|| error("admission requires a nonempty quote product"))
}

pub(super) fn admit(
    case: &CorpusCase,
    limits: EngineLimits,
) -> Result<EngineProvenance, EngineError> {
    validate_admission(case, limits, true)
}

pub(super) fn admit_diagnostic(
    case: &CorpusCase,
    limits: EngineLimits,
) -> Result<EngineProvenance, EngineError> {
    validate_admission(case, limits, false)
}

fn validate_admission(
    case: &CorpusCase,
    limits: EngineLimits,
    full: bool,
) -> Result<EngineProvenance, EngineError> {
    if [
        limits.max_source_rows,
        limits.command_budget,
        limits.examples_per_category,
        limits.max_fills,
    ]
    .contains(&0)
    {
        return Err(error("all core engine limits must be positive"));
    }
    let counts = [
        case.quotes.len(),
        case.orders.as_ref().map_or(0, Vec::len),
        case.trades.len(),
        case.queues.as_ref().map_or(0, Vec::len),
    ];
    let rows = counts.into_iter().try_fold(0usize, |sum, n| {
        sum.checked_add(n)
            .ok_or_else(|| error("source row count overflow"))
    })?;
    if rows > limits.max_source_rows {
        return Err(error("selected source rows exceed the core engine limit"));
    }
    validate_case(case)?;
    let symbol = case.selection.symbol.as_bytes();
    let suffix = match case.venue {
        LobVenue::Szse => b".SZ",
        LobVenue::Sse => b".SH",
    };
    if symbol.len() != 9 || !symbol[..6].iter().all(u8::is_ascii_digit) || &symbol[6..] != suffix {
        return Err(error("selection symbol and venue disagree"));
    }
    let date = chrono::NaiveDate::try_from(case.selection.date)
        .map_err(|e| error(format!("selection date out of range: {e}")))?;
    let midnight = date
        .and_hms_opt(0, 0, 0)
        .ok_or_else(|| error("validated date midnight unavailable"))?
        .and_utc()
        .timestamp_micros();
    let local_midnight = u64::try_from(
        midnight
            .checked_sub(8 * 3_600_000_000)
            .ok_or_else(|| error("local midnight overflow"))?,
    )
    .map_err(|_| error("local midnight precedes timestamp epoch"))?;
    let date_text = date.format("%Y%m%d").to_string();
    if full && case.orders.is_none() && !(date_text == "20170106" && case.venue == LobVenue::Sse) {
        return Err(error(
            "order product absent outside the reviewed 2017 SSE case",
        ));
    }
    let products = [
        (MemberKind::Quote, Some(counts[0]), "行情.csv"),
        (
            MemberKind::Order,
            case.orders.as_ref().map(Vec::len),
            "逐笔委托.csv",
        ),
        (MemberKind::Trade, Some(counts[2]), "逐笔成交.csv"),
        (
            MemberKind::Queue,
            case.queues.as_ref().map(Vec::len),
            "委托队列.csv",
        ),
    ];
    let mut kinds = BTreeSet::new();
    for member in &case.members {
        if !kinds.insert(member.kind) {
            return Err(error("duplicate source member kind"));
        }
        let (count, filename) = match member.kind {
            MemberKind::Quote => (Some(counts[0]), "行情.csv"),
            MemberKind::Order => (case.orders.as_ref().map(Vec::len), "逐笔委托.csv"),
            MemberKind::Trade => (Some(counts[2]), "逐笔成交.csv"),
            MemberKind::Queue => (case.queues.as_ref().map(Vec::len), "委托队列.csv"),
        };
        let expected_path = format!("{date_text}/{}/{filename}", case.selection.symbol);
        if member.path != expected_path
            || member.bytes == 0
            || member.sha256.len() != 64
            || !member
                .sha256
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        {
            return Err(error("invalid original member provenance shape"));
        }
        if full && count != Some(member.rows) {
            return Err(error(
                "member evidence and retained product row counts disagree",
            ));
        }
        if member.codes.is_empty()
            || member.codes.values().any(|codes| {
                codes.values().try_fold(0u64, |sum, n| sum.checked_add(*n))
                    != u64::try_from(member.rows).ok()
            })
        {
            return Err(error("original member code inventory counts disagree"));
        }
    }
    for (kind, count, _) in products {
        if (full && count.is_some() != kinds.contains(&kind))
            || (count.is_some() && !kinds.contains(&kind))
        {
            return Err(error("source member evidence missing or unrelated"));
        }
    }
    let check_rows = |kind, metas: Vec<&RowMeta>| -> Result<(), EngineError> {
        let member_rows = case
            .members
            .iter()
            .find(|m| m.kind == kind)
            .map_or(0, |m| m.rows);
        let mut previous = None;
        for (index, meta) in metas.into_iter().enumerate() {
            let expected_at = local_midnight
                .checked_add(u64::from(meta.time_ms) * 1000)
                .ok_or_else(|| error("row timestamp overflow"))?;
            if meta.time_ms >= 86_400_000
                || meta.at.micros() != expected_at
                || meta.row == 0
                || meta.row > member_rows as u64
                || (full && meta.row != index as u64 + 1)
            {
                return Err(error(
                    "row identity or UTC/local timestamp coherence failed",
                ));
            }
            // Queue delivery is provenance only. The genuine 2017 SSE queue
            // product is not chronological and never enters the replay cursor.
            if kind != MemberKind::Queue && previous.is_some_and(|at| meta.at < at) {
                return Err(error("source timestamps regress"));
            }
            previous = Some(meta.at);
        }
        Ok(())
    };
    check_rows(
        MemberKind::Quote,
        case.quotes.iter().map(|r| &r.meta).collect(),
    )?;
    check_rows(
        MemberKind::Order,
        case.orders.iter().flatten().map(|r| &r.meta).collect(),
    )?;
    check_rows(
        MemberKind::Trade,
        case.trades.iter().map(|r| &r.meta).collect(),
    )?;
    check_rows(
        MemberKind::Queue,
        case.queues.iter().flatten().map(|r| &r.meta).collect(),
    )?;
    for quote in &case.quotes {
        if !matches!(quote.trade_flag.as_str(), "" | " " | "\0")
            || !matches!(quote.side_code.as_str(), "" | " " | "\0" | "B" | "S")
        {
            return Err(error("unknown quote metadata code"));
        }
    }
    for queue in case.queues.iter().flatten() {
        if !matches!(queue.direction_code.as_str(), "65" | "66")
            || queue.detail_count != queue.quantities.len()
        {
            return Err(error(
                "unknown queue direction or inconsistent detail count",
            ));
        }
    }
    Ok(EngineProvenance {
        selection: case.selection.clone(),
        venue: case.venue,
        members: case.members.clone(),
    })
}
