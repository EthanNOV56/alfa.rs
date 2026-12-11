//! Offline in-memory unit tests for `alfars-portfolio` Stage 1 core & `legacy::t4` delegation.
//!
//! NOTE: All fixtures in this module are synthetic in-memory contract fixtures (zero `std::fs`).

use std::collections::BTreeMap;

use alfars_contracts::domain_ids::opt::OptRunId;
use alfars_contracts::governance::risk_exec_facts::AccountId;
use alfars_contracts::legacy::exec_decls::{
    AuctionDecl, BarPathDecl, BlockBasketDecl, CrossBookDecl, DeadlinePolicy, ExecutionBenchmark,
    LimitMoveDecl, MatchMode, MatchingDecl, MatchingLocalTimeOfDay as LocalTimeOfDay,
    OrderExecutionModel, ParticipationDecl, QueueingDecl, ReopeningDecl, SessionDecl, SizingPolicy,
    TriggerSemanticsDecl, ZeroSharePolicy,
};
use alfars_contracts::trading::account_snapshot::{PositionTier, TieredAccountSnapshot};
use alfars_core::ids::InstrumentId;
use alfars_core::time::{Date, DateRange, MarketTz, Timestamp};

use crate::blend::{
    LONG_ONLY_ZERO_TOL, SleeveAllocation, SleeveBlendConfig, SleeveBookSlice, blend_sleeves,
    project_long_only_weights,
};
use crate::deadzone::{DeadzoneSummary, FULL_EXIT_WEIGHT_EPS, apply_weight_deadzone_into};
use crate::error::PortfolioError;
use crate::legacy::t4::{
    PortfolioAllocationDecl, PortfolioBookBinding, PortfolioBookBindingInit,
    PortfolioBookReconstructionDecl, PortfolioCostDecl, PortfolioMarkPolicy,
    PortfolioMarketDataDecl, PortfolioReconstructionSegmentDecl, PortfolioRunLimits,
    PortfolioRunRequest, PortfolioSizingSourceDecl, PortfolioSleeveInput, PortfolioT4Decl,
    PortfolioTargetId, PortfolioTargetPositionRecord, ResolvedPortfolioBook, T4PortfolioError,
    build_portfolio_target, project_long_only_weights as t4_project_long_only_weights,
};
use crate::planning::{
    OrderIntentInput, PortfolioRebalanceConfig, PortfolioRebalanceOutput, build_rebalance_plan,
    compute_parent_target_deltas, plan_integer_parent_intents, plan_order_intent,
    plan_portfolio_rebalance, plan_rebalance_from_snapshot, weights_to_target_positions,
};
use crate::rounding::{
    LotRoundingPolicy, floor_integer_lots, floor_quantity, max_lots_for_cap, round_order_qty,
    round_target_shares, round_to_board_lot,
};
use crate::semantics::{PositionSemantics, PriceTiming, SemanticsKind};
use crate::target::{OrderSide, RebalancePlan, SettlementTiming, TargetPosition};
use crate::valuation::{mark_to_market_into, resolve_mark_price, strict_marked_nav};

fn hash(byte: u8) -> String {
    format!("{byte:02x}").repeat(32)
}

fn at_utc(date: Date, secs_of_day: u64) -> Timestamp {
    Timestamp::from_micros(u64::from(date.days()) * 86_400_000_000 + secs_of_day * 1_000_000)
}

fn semantics_shares() -> PositionSemantics {
    PositionSemantics {
        kind: SemanticsKind::Shares,
        price_timing: PriceTiming::PrevClose,
    }
}

fn share_target(id: u64, qty: f64, price: f64) -> TargetPosition {
    TargetPosition::new(
        InstrumentId::new(id),
        qty,
        semantics_shares(),
        Timestamp::from_micros(100),
        qty * price,
    )
}

fn snapshot_with(
    cash_available: f64,
    cash_reserved: f64,
    tiers: Vec<PositionTier>,
) -> TieredAccountSnapshot {
    let positions = tiers.into_iter().map(|t| (t.instrument, t)).collect();
    TieredAccountSnapshot::new(
        AccountId(1),
        Timestamp::from_micros(100),
        cash_available,
        cash_reserved,
        positions,
        cash_available + cash_reserved,
        1,
    )
    .unwrap()
}

// ---------------------------------------------------------------------------
// Core `error`, `semantics`, `target`
// ---------------------------------------------------------------------------

#[test]
fn error_display_and_legacy_from_bridge_cover_all_variants() {
    let cases = vec![
        (
            PortfolioError::InvalidInput {
                detail: "bad".into(),
            },
            "invalid portfolio input: bad",
            T4PortfolioError::InvalidRequest {
                detail: "bad".into(),
            },
        ),
        (
            PortfolioError::DuplicateInstrument {
                instrument: InstrumentId::new(7),
            },
            "duplicate instrument in portfolio input: 7",
            T4PortfolioError::MergeConflict {
                instrument: InstrumentId::new(7),
            },
        ),
        (
            PortfolioError::ScheduleMismatch {
                detail: "skew".into(),
            },
            "portfolio schedule mismatch: skew",
            T4PortfolioError::SourceMismatch {
                detail: "skew".into(),
            },
        ),
        (
            PortfolioError::PriceUnavailable {
                reason: "none".into(),
            },
            "price unavailable: none",
            T4PortfolioError::PriceUnavailable {
                reason: "none".into(),
            },
        ),
        (
            PortfolioError::BudgetMismatch {
                detail: "short".into(),
            },
            "portfolio budget mismatch: short",
            T4PortfolioError::BudgetMismatch {
                detail: "short".into(),
            },
        ),
        (
            PortfolioError::ResourceLimit {
                detail: "cap".into(),
            },
            "portfolio resource limit exceeded: cap",
            T4PortfolioError::ResourceLimit {
                detail: "cap".into(),
            },
        ),
        (
            PortfolioError::Internal {
                reason: "bug".into(),
            },
            "internal portfolio error: bug",
            T4PortfolioError::Internal {
                reason: "bug".into(),
            },
        ),
    ];

    for (err, expected_msg, expected_t4) in cases {
        assert_eq!(err.to_string(), expected_msg);
        assert_eq!(T4PortfolioError::from(err), expected_t4);
    }
}

#[test]
fn semantics_copy_and_target_plan_constructors() {
    let sem = semantics_shares();
    let sem_copy = sem;
    assert_eq!(sem, sem_copy);
    assert_eq!(sem.kind, SemanticsKind::Shares);
    assert_eq!(sem.price_timing, PriceTiming::PrevClose);

    assert!(matches!(
        RebalancePlan::new(Vec::new()),
        Err(PortfolioError::InvalidInput { .. })
    ));

    let pos = share_target(42, 100.0, 12.5);
    assert_eq!(*pos.instrument(), InstrumentId::new(42));
    assert_eq!(pos.quantity(), 100.0);

    let plan = RebalancePlan::new(vec![pos.clone()]).unwrap();
    assert_eq!(plan.targets(), &[pos]);
    assert!(plan.sequence.is_empty());
    assert!(plan.cash_chain.is_empty());
}

// ---------------------------------------------------------------------------
// Core `blend`
// ---------------------------------------------------------------------------

#[test]
fn project_long_only_weights_enforces_bridge_and_negative_mass_bounds() {
    let clamped = project_long_only_weights(&[-1e-13, -0.0, 0.4, 0.6]).unwrap();
    assert_eq!(clamped, vec![0.0, 0.0, 0.4, 0.6]);
    assert!(!clamped[0].is_sign_negative());
    assert!(!clamped[1].is_sign_negative());

    // Exact boundary -LONG_ONLY_ZERO_TOL is accepted if aggregate negative mass <= tol.
    let at_boundary = project_long_only_weights(&[-LONG_ONLY_ZERO_TOL, 1.0]).unwrap();
    assert_eq!(at_boundary, vec![0.0, 1.0]);

    // Aggregate negative mass exceeding 1e-12 across multiple small entries must fail.
    let many_tiny = vec![-3e-13, -3e-13, -3e-13, -3e-13, 1.0];
    assert!(matches!(
        project_long_only_weights(&many_tiny),
        Err(PortfolioError::InvalidInput { .. })
    ));

    // Reject empty, NaN, inf, genuine short, and non-unit sums (never silently renormalize).
    for bad in [
        vec![],
        vec![f64::NAN, 1.0],
        vec![f64::INFINITY, 0.0],
        vec![-1e-9, 0.4, 0.6],
        vec![0.4, 0.5],
        vec![0.6, 0.5],
    ] {
        assert!(matches!(
            project_long_only_weights(&bad),
            Err(PortfolioError::InvalidInput { .. })
        ));
    }
}

#[test]
fn blend_sleeves_non_utc_market_tz_window_and_carry_forward_cursors() {
    // 2025-01-01 23:00 UTC is 2025-01-02 07:00 Asia/Shanghai (+08:00),
    // and 2025-01-02 18:00 UTC is 2025-01-03 02:00 Asia/Shanghai (+08:00).
    let d1 = Date::from_civil(2025, 1, 1).unwrap();
    let d2 = Date::from_civil(2025, 1, 2).unwrap();
    let d3 = Date::from_civil(2025, 1, 3).unwrap();
    let t0 = at_utc(d1, 23 * 3600); // UTC: Jan 1, Asia/Shanghai: Jan 2
    let t1 = at_utc(d2, 18 * 3600); // UTC: Jan 2, Asia/Shanghai: Jan 3
    let t2 = at_utc(d3, 10 * 3600); // UTC: Jan 3, Asia/Shanghai: Jan 3

    let i1 = InstrumentId::new(10);
    let i2 = InstrumentId::new(20);
    let i3 = InstrumentId::new(30);

    let sleeve_a = [
        SleeveBookSlice {
            rebalance_at: t0,
            instruments: &[i1, i2],
            weights: &[0.6, 0.4],
        },
        SleeveBookSlice {
            rebalance_at: t1,
            instruments: &[i1, i2],
            weights: &[0.2, 0.8],
        },
    ];
    let sleeve_b = [
        SleeveBookSlice {
            rebalance_at: t0,
            instruments: &[i2, i3],
            weights: &[0.5, 0.5],
        },
        SleeveBookSlice {
            rebalance_at: t2,
            instruments: &[i1, i3],
            weights: &[0.5, 0.5],
        },
    ];

    // Window [Jan 3, Jan 3] in Asia/Shanghai captures BOTH t1 (Jan 3 02:00 CST) and t2 (Jan 3 18:00 CST),
    // while carrying forward sleeve_b[0] (from pre-window t0) onto t1!
    let cst_cfg = SleeveBlendConfig {
        allocation: SleeveAllocation::Fixed(vec![0.25, 0.75]),
        market_tz: MarketTz::AsiaShanghai,
        window: Some(DateRange::new(d3, d3).unwrap()),
        max_rebalance_dates: None,
        max_assets: None,
        max_target_cells: None,
    };
    let cst_out = blend_sleeves(&[&sleeve_a, &sleeve_b], &cst_cfg).unwrap();
    assert_eq!(cst_out.dates, vec![t1, t2]);
    assert_eq!(cst_out.instruments, vec![i1, i2, i3]);
    assert_eq!(cst_out.active_book_indices, vec![1, 0, 1, 1]);
    // At t1: 0.25*[0.2, 0.8, 0.0] + 0.75*[0.0, 0.5, 0.5] = [0.05, 0.575, 0.375]
    // At t2: 0.25*[0.2, 0.8, 0.0] + 0.75*[0.5, 0.0, 0.5] = [0.425, 0.20, 0.375]
    assert_eq!(cst_out.weights, vec![0.05, 0.575, 0.375, 0.425, 0.2, 0.375]);

    // Same window [Jan 3, Jan 3] in New York fixed offset (-05:00) captures ONLY t2 (Jan 3 05:00 EST),
    // proving market-agnostic timezone semantics (zero hardcoded CN/UTC).
    let ny_cfg = SleeveBlendConfig {
        allocation: SleeveAllocation::Equal,
        market_tz: MarketTz::FixedOffsetMinutes(-300),
        window: Some(DateRange::new(d3, d3).unwrap()),
        max_rebalance_dates: None,
        max_assets: None,
        max_target_cells: None,
    };
    let ny_out = blend_sleeves(&[&sleeve_a, &sleeve_b], &ny_cfg).unwrap();
    assert_eq!(ny_out.dates, vec![t2]);
    assert_eq!(ny_out.active_book_indices, vec![1, 1]);
    assert_eq!(ny_out.allocation_weights, vec![0.5, 0.5]);
    assert_eq!(ny_out.weights, vec![0.35, 0.4, 0.25]);
}

#[test]
fn blend_sleeves_equal_three_sleeves_conserves_unit_sum_and_enforces_errors() {
    let t0 = Timestamp::from_micros(86_400_000_000);
    let i1 = InstrumentId::new(1);
    let i2 = InstrumentId::new(2);
    let s1 = [SleeveBookSlice {
        rebalance_at: t0,
        instruments: &[i1, i2],
        weights: &[1.0, 0.0],
    }];
    let s2 = [SleeveBookSlice {
        rebalance_at: t0,
        instruments: &[i1, i2],
        weights: &[0.0, 1.0],
    }];
    let s3 = [SleeveBookSlice {
        rebalance_at: t0,
        instruments: &[i1, i2],
        weights: &[0.5, 0.5],
    }];
    let cfg = SleeveBlendConfig {
        allocation: SleeveAllocation::Equal,
        market_tz: MarketTz::Utc,
        window: None,
        max_rebalance_dates: Some(4),
        max_assets: Some(4),
        max_target_cells: Some(16),
    };
    let out = blend_sleeves(&[&s1, &s2, &s3], &cfg).unwrap();
    let alloc_sum: f64 = out.allocation_weights.iter().fold(0.0, |a, &b| a + b);
    assert!((alloc_sum - 1.0).abs() <= LONG_ONLY_ZERO_TOL);
    let row_sum: f64 = out.weights.iter().fold(0.0, |a, &b| a + b);
    assert!((row_sum - 1.0).abs() <= LONG_ONLY_ZERO_TOL);

    // Duplicate instrument -> DuplicateInstrument.
    let dup = [SleeveBookSlice {
        rebalance_at: t0,
        instruments: &[i1, i1],
        weights: &[0.5, 0.5],
    }];
    assert_eq!(
        blend_sleeves(&[&dup], &cfg),
        Err(PortfolioError::DuplicateInstrument { instrument: i1 })
    );

    // Mismatched first rebalance instant -> ScheduleMismatch.
    let later = [SleeveBookSlice {
        rebalance_at: Timestamp::from_micros(2 * 86_400_000_000),
        instruments: &[i1],
        weights: &[1.0],
    }];
    assert!(matches!(
        blend_sleeves(&[&s1, &later], &cfg),
        Err(PortfolioError::ScheduleMismatch { .. })
    ));

    // Exceeding configured cap -> ResourceLimit.
    let tight = SleeveBlendConfig {
        max_assets: Some(1),
        ..cfg
    };
    assert!(matches!(
        blend_sleeves(&[&s1], &tight),
        Err(PortfolioError::ResourceLimit { .. })
    ));
}

// ---------------------------------------------------------------------------
// Core `planning` (snapshot delta + T+1 cap + cash_available)
// ---------------------------------------------------------------------------

#[test]
fn planning_pending_netting_t1_cap_and_cash_available_contract() {
    let i1 = InstrumentId::new(1);
    let i2 = InstrumentId::new(2);
    let i3 = InstrumentId::new(3);
    // i1: settled=500, unlocked=200, pending_sell=50 -> effective=450, remaining_sellable=150
    // i2: settled=400, unlocked=400 -> effective=400
    // i3: settled=0, pending_buy=100 -> effective=100
    let snap = snapshot_with(
        1_000.0,
        50_000.0, // reserved cash must NEVER be spent
        vec![
            PositionTier::new(i1, 500.0, 200.0, 0.0, 50.0).unwrap(),
            PositionTier::new(i2, 400.0, 400.0, 0.0, 0.0).unwrap(),
            PositionTier::new(i3, 0.0, 0.0, 100.0, 0.0).unwrap(),
        ],
    );
    let targets = vec![
        share_target(1, 100.0, 20.0), // raw -350, T+1 capped to -150 -> proceeds 3_000
        share_target(2, 0.0, 0.0),    // raw -400 @ 10 -> proceeds 4_000
        share_target(3, 500.0, 20.0), // raw +400 @ 20 -> outlay 8_000 == 1_000 + 7_000
    ];
    let prices = BTreeMap::from([(i1, 20.0), (i2, 10.0), (i3, 20.0)]);

    let (deltas, plan) =
        plan_rebalance_from_snapshot(&targets, &snap, Some(&prices), true).unwrap();
    assert_eq!(deltas.len(), 3);
    assert!(deltas[0].sell_capped_by_t1);
    assert_eq!(deltas[0].executable_delta, -150.0);
    assert_eq!(deltas[1].executable_delta, -400.0);
    assert_eq!(deltas[2].executable_delta, 400.0);

    // Sells emitted before buys, cash chain sums proceeds.
    assert_eq!(plan.sequence.len(), 3);
    assert_eq!(plan.sequence[0].side, OrderSide::Sell);
    assert_eq!(plan.sequence[1].side, OrderSide::Sell);
    assert_eq!(plan.sequence[2].side, OrderSide::Buy);
    assert_eq!(plan.cash_chain.len(), 1);
    assert_eq!(plan.cash_chain[0].amount, 7_000.0);
    assert_eq!(plan.cash_chain[0].available_at, SettlementTiming::T0);

    // Without price map, zero-target liquidation fails fail-closed with PriceUnavailable.
    assert!(matches!(
        compute_parent_target_deltas(&[share_target(2, 0.0, 0.0)], &snap, None, true),
        Err(PortfolioError::PriceUnavailable { .. })
    ));

    // Duplicate target instrument fails with DuplicateInstrument.
    assert_eq!(
        compute_parent_target_deltas(
            &[share_target(1, 100.0, 20.0), share_target(1, 200.0, 20.0)],
            &snap,
            Some(&prices),
            true
        ),
        Err(PortfolioError::DuplicateInstrument { instrument: i1 })
    );

    // Over-budget buy fails with BudgetMismatch (ignores reserved cash).
    let over = vec![
        share_target(1, 100.0, 20.0),
        share_target(2, 0.0, 0.0),
        share_target(3, 501.0, 20.0),
    ];
    assert!(matches!(
        plan_rebalance_from_snapshot(&over, &snap, Some(&prices), true),
        Err(PortfolioError::BudgetMismatch { .. })
    ));

    // Sells always precede buys even when a buy has a lower InstrumentId.
    let mixed = vec![
        share_target(1, 50.0, 10.0),   // buy +50 (inst 1)
        share_target(2, -100.0, 10.0), // sell -100 (inst 2)
    ];
    let built = build_rebalance_plan(&mixed, 0.0).unwrap();
    assert_eq!(built.sequence[0].side, OrderSide::Sell);
    assert_eq!(built.sequence[0].instrument, i2);
    assert_eq!(built.sequence[1].side, OrderSide::Buy);
    assert_eq!(built.sequence[1].instrument, i1);
}

// ---------------------------------------------------------------------------
// Quarantined `legacy::t4` delegation parity
// ---------------------------------------------------------------------------

fn t4_matching() -> MatchingDecl {
    MatchingDecl {
        mode: MatchMode::TickLob,
        participation: ParticipationDecl::Clamp { max_ratio: 0.1 },
        limit_move: LimitMoveDecl::Enabled,
        auction_inclusion: AuctionDecl::Exclude,
        reopening_assumption: ReopeningDecl::ContinuousFromFirstTrade,
        zero_share_policy: ZeroSharePolicy::RoundToBoardLot,
        trigger_semantics: TriggerSemanticsDecl {
            trigger_separate_from_fill: true,
        },
        deadline_policy: DeadlinePolicy::Carry,
        queueing: QueueingDecl::Fifo,
        cross_book: CrossBookDecl::SelfCrossGuard,
        bar_path: BarPathDecl::BarClose,
        block_basket: BlockBasketDecl::Exclude,
        sessions: SessionDecl {
            market: "CN".into(),
            continuous: vec![
                (
                    LocalTimeOfDay::from_hms(9, 30, 0),
                    LocalTimeOfDay::from_hms(11, 30, 0),
                ),
                (
                    LocalTimeOfDay::from_hms(13, 0, 0),
                    LocalTimeOfDay::from_hms(15, 0, 0),
                ),
            ],
        },
    }
}

fn t4_request(
    sleeves: Vec<PortfolioSleeveInput>,
    allocation: PortfolioAllocationDecl,
    start: Date,
    end: Date,
) -> PortfolioRunRequest {
    PortfolioRunRequest::new(
        sleeves,
        allocation,
        DateRange::new(start, end).unwrap(),
        Timestamp::from_micros((u64::from(end.days()) + 1) * 86_400_000_000 - 1),
        PortfolioMarketDataDecl::new(
            "cn-daily".into(),
            "cn-tick".into(),
            "cn-rules".into(),
            vec![
                PortfolioReconstructionSegmentDecl::new(
                    DateRange::new(start, end).unwrap(),
                    PortfolioBookReconstructionDecl::DepthSnapshot10,
                )
                .unwrap(),
            ],
        )
        .unwrap(),
        PortfolioT4Decl::historical_cn_v1(
            t4_matching(),
            OrderExecutionModel {
                benchmark: ExecutionBenchmark::CanonicalDailyVwap,
                sizing: SizingPolicy::FixedAtDecision,
            },
            PortfolioSizingSourceDecl::PreviousSessionCloseV1,
            PortfolioMarkPolicy::LastTradeOrObservedAuctionThenPreviousCloseV1,
            PortfolioCostDecl::new(0.0003, 5.0, 0.0, 0.0005).unwrap(),
            1_000_000.0,
        )
        .unwrap(),
        PortfolioRunLimits {
            max_sleeves: 4,
            max_input_books: 16,
            max_rebalance_dates: 16,
            max_assets: 16,
            max_target_cells: 256,
            max_reconstruction_segments: 4,
            max_market_events: 10_000,
            max_event_chunks: 100,
            max_events_per_chunk: 100,
            max_book_levels: 100,
            max_reconciliation_snapshots: 100,
            max_mark_sessions: 16,
            max_mark_cells: 256,
            max_release_schedule_cells: 160_000,
            max_orders: 10_000,
            max_fills: 10_000,
            max_dependency_edges: 1_000,
            max_artifact_bytes: 1_000_000,
            max_task_allocation_bytes: 16_000_000,
        },
    )
    .unwrap()
}

fn t4_binding(
    sleeve: u32,
    name: &str,
    book: u32,
    run: &OptRunId,
    rebalance_at: Timestamp,
    research_cutoff: Timestamp,
) -> PortfolioBookBinding {
    PortfolioBookBinding::from_committed(PortfolioBookBindingInit {
        sleeve_ordinal: sleeve,
        sleeve_name: name.into(),
        sleeve_book_ordinal: book,
        opt_run_id: run.clone(),
        rebalance_at,
        book_id: hash(20 + sleeve as u8),
        weight_artifact_id: hash(30 + book as u8),
        strat_run_id: hash(40 + sleeve as u8),
        opt_source_commitment: hash(50 + book as u8),
        research_cutoff_micros: research_cutoff.micros(),
        research_scope_id: hash(60),
        market: "CN".into(),
        calendar_fingerprint: hash(61),
        return_dataset_name: "cn-daily".into(),
        source_name: "tushare".into(),
        source_configuration_fingerprint: hash(62),
    })
}

#[test]
fn legacy_t4_delegates_to_core_blend_with_bit_exact_parity() {
    assert_eq!(
        t4_project_long_only_weights(&[-1e-13, 0.4, 0.6]).unwrap(),
        project_long_only_weights(&[-1e-13, 0.4, 0.6]).unwrap()
    );
    assert!(t4_project_long_only_weights(&[-1e-9, 0.4, 0.6]).is_err());

    let d1 = Date::from_civil(2025, 1, 2).unwrap();
    let d2 = Date::from_civil(2025, 1, 3).unwrap();
    let d3 = Date::from_civil(2025, 1, 6).unwrap();
    let t1 = at_utc(d1, 34_200);
    let t2 = at_utc(d2, 34_200);
    let t3 = at_utc(d3, 34_200);

    let a1 = OptRunId::parse(&hash(1)).unwrap();
    let a2 = OptRunId::parse(&hash(2)).unwrap();
    let b1 = OptRunId::parse(&hash(3)).unwrap();
    let b2 = OptRunId::parse(&hash(4)).unwrap();

    let fixed_request = t4_request(
        vec![
            PortfolioSleeveInput::new("alpha".into(), vec![a1.clone(), a2.clone()]).unwrap(),
            PortfolioSleeveInput::new("beta".into(), vec![b1.clone(), b2.clone()]).unwrap(),
        ],
        PortfolioAllocationDecl::Fixed {
            weights: vec![0.25, 0.75],
        },
        d1,
        d3,
    );
    let cutoff = fixed_request.research_cutoff();
    let books = vec![
        vec![
            ResolvedPortfolioBook::new(
                t4_binding(0, "alpha", 0, &a1, t1, cutoff),
                vec![InstrumentId::new(1), InstrumentId::new(2)],
                vec![0.6, 0.4],
            ),
            ResolvedPortfolioBook::new(
                t4_binding(0, "alpha", 1, &a2, t2, cutoff),
                vec![InstrumentId::new(1), InstrumentId::new(2)],
                vec![0.2, 0.8],
            ),
        ],
        vec![
            ResolvedPortfolioBook::new(
                t4_binding(1, "beta", 0, &b1, t1, cutoff),
                vec![InstrumentId::new(2), InstrumentId::new(3)],
                vec![0.5, 0.5],
            ),
            ResolvedPortfolioBook::new(
                t4_binding(1, "beta", 1, &b2, t3, cutoff),
                vec![InstrumentId::new(1), InstrumentId::new(3)],
                vec![0.5, 0.5],
            ),
        ],
    ];
    let target = build_portfolio_target(&fixed_request, &books).unwrap();
    target.validate_owner().unwrap();

    // Cross-check bit-exact parity against core `blend_sleeves`.
    let sa: Vec<SleeveBookSlice<'_>> = books[0]
        .iter()
        .map(|b| SleeveBookSlice {
            rebalance_at: b.binding.rebalance_at(),
            instruments: &b.instruments,
            weights: &b.weights,
        })
        .collect();
    let sb: Vec<SleeveBookSlice<'_>> = books[1]
        .iter()
        .map(|b| SleeveBookSlice {
            rebalance_at: b.binding.rebalance_at(),
            instruments: &b.instruments,
            weights: &b.weights,
        })
        .collect();
    let core_out = blend_sleeves(
        &[&sa, &sb],
        &SleeveBlendConfig {
            allocation: SleeveAllocation::Fixed(vec![0.25, 0.75]),
            market_tz: MarketTz::Utc,
            window: Some(DateRange::new(d1, d3).unwrap()),
            max_rebalance_dates: Some(16),
            max_assets: Some(16),
            max_target_cells: Some(256),
        },
    )
    .unwrap();

    assert_eq!(target.dates(), core_out.dates.as_slice());
    assert_eq!(target.instruments(), core_out.instruments.as_slice());
    assert_eq!(target.weights(), core_out.weights.as_slice());
    assert_eq!(
        target.active_opt_runs(1).unwrap(),
        &[a2.clone(), b1.clone()]
    );
    assert_eq!(
        target.active_opt_runs(2).unwrap(),
        &[a2.clone(), b2.clone()]
    );
    assert_eq!(target.id().as_str(), target.deterministic_fingerprint());

    let equal_request = t4_request(
        vec![
            PortfolioSleeveInput::new("alpha".into(), vec![a1.clone(), a2.clone()]).unwrap(),
            PortfolioSleeveInput::new("beta".into(), vec![b1, b2]).unwrap(),
        ],
        PortfolioAllocationDecl::Equal,
        d1,
        d3,
    );
    let equal_target = build_portfolio_target(&equal_request, &books).unwrap();
    assert_eq!(&equal_target.weights()[..3], &[0.3, 0.45, 0.25]);

    let one_sleeve_request = t4_request(
        vec![PortfolioSleeveInput::new("alpha".into(), vec![a1, a2]).unwrap()],
        PortfolioAllocationDecl::Equal,
        d1,
        d3,
    );
    let one_sleeve_target =
        build_portfolio_target(&one_sleeve_request, &[books[0].clone()]).unwrap();
    assert_eq!(one_sleeve_target.input_binding_count(), 2);
    assert_eq!(&one_sleeve_target.weights()[..2], &[0.6, 0.4]);
}

#[test]
fn legacy_t4_target_position_record_projection_exact() {
    let position = PortfolioTargetPositionRecord::new(
        PortfolioTargetId::from_digest("11".repeat(32)),
        Timestamp::from_micros(86_400_000_000),
        "22".repeat(32),
        InstrumentId::new(600_000),
        300,
        12_345,
        1_000,
    )
    .unwrap();
    position.validate_owner().unwrap();
    assert_eq!(position.plan_quantity(), 300.0);
    assert_eq!(position.value_cny(), 3_703.5);
}

// ---------------------------------------------------------------------------
// Core `valuation` (Stage 2)
// ---------------------------------------------------------------------------

#[test]
fn valuation_mark_to_market_into_handles_fallbacks_multipliers_shorts_and_bankruptcy() {
    assert_eq!(resolve_mark_price(12.5, 10.0), 12.5);
    assert_eq!(resolve_mark_price(f64::NAN, 10.0), 10.0);
    assert_eq!(resolve_mark_price(-1.0, 0.0), 0.0);

    // Long-only with primary price, fallback price, unpriced holding, dust position, and multipliers.
    let shares = [100.0, 50.0, 20.0, 1e-13];
    let prices = [10.0, f64::NAN, f64::NAN, 5.0];
    let fallback = [9.0, 20.0, 0.0, 5.0];
    let mults = [1.0, 10.0, 1.0, 1.0];
    let mut vals = [0.0; 4];
    let mut weights = [0.0; 4];
    let summary = mark_to_market_into(
        9_000.0,
        &shares,
        &prices,
        Some(&fallback),
        Some(&mults),
        false,
        &mut vals,
        &mut weights,
    )
    .unwrap();
    // Asset 0: 100 * 10 * 1 = 1_000; Asset 1: 50 * 20 * 10 = 10_000; Asset 2 unpriced; Asset 3 dust.
    assert_eq!(summary.holdings_value, 11_000.0);
    assert_eq!(summary.nav, 20_000.0);
    assert_eq!(summary.active_holdings, 2);
    assert!((summary.cash_ratio - 0.45).abs() <= 1e-15);
    assert_eq!(vals, [1_000.0, 10_000.0, 0.0, 0.0]);
    assert!((weights[0] - 0.05).abs() <= 1e-15);
    assert!((weights[1] - 0.50).abs() <= 1e-15);
    assert_eq!(weights[2], 0.0);
    assert_eq!(weights[3], 0.0);
    let partition: f64 = summary.cash_ratio + weights.iter().sum::<f64>();
    assert!((partition - 1.0).abs() <= 1e-15);

    // Signed short positions preserve signed values/weights and exact equity partition.
    let short_shares = [10.0, -5.0];
    let short_px = [100.0, 80.0];
    let short_mults = [1.0, 300.0];
    let mut s_vals = [0.0; 2];
    let mut s_w = [0.0; 2];
    let s_sum = mark_to_market_into(
        150_000.0,
        &short_shares,
        &short_px,
        None,
        Some(&short_mults),
        true,
        &mut s_vals,
        &mut s_w,
    )
    .unwrap();
    assert_eq!(s_vals, [1_000.0, -120_000.0]);
    assert_eq!(s_sum.holdings_value, -119_000.0);
    assert_eq!(s_sum.nav, 31_000.0);
    assert_eq!(s_sum.active_holdings, 2);
    assert!((s_sum.cash_ratio + s_w[0] + s_w[1] - 1.0).abs() <= 1e-15);

    // Bankruptcy (nav <= 0) returns raw negative NAV while zeroing weights and cash_ratio.
    let mut b_vals = [99.0; 1];
    let mut b_w = [99.0; 1];
    let b_sum = mark_to_market_into(
        500.0,
        &[-10.0],
        &[100.0],
        None,
        None,
        true,
        &mut b_vals,
        &mut b_w,
    )
    .unwrap();
    assert_eq!(b_sum.nav, -500.0);
    assert_eq!(b_sum.cash_ratio, 0.0);
    assert_eq!(b_w, [0.0]);

    // Validation failures.
    assert!(matches!(
        mark_to_market_into(
            f64::NAN,
            &[1.0],
            &[10.0],
            None,
            None,
            false,
            &mut b_vals,
            &mut b_w
        ),
        Err(PortfolioError::InvalidInput { .. })
    ));
    assert!(matches!(
        mark_to_market_into(
            100.0,
            &[f64::INFINITY],
            &[10.0],
            None,
            None,
            false,
            &mut b_vals,
            &mut b_w
        ),
        Err(PortfolioError::InvalidInput { .. })
    ));
    assert!(matches!(
        mark_to_market_into(
            100.0,
            &[1.0],
            &[10.0],
            None,
            Some(&[0.0]),
            false,
            &mut b_vals,
            &mut b_w
        ),
        Err(PortfolioError::InvalidInput { .. })
    ));
    assert!(matches!(
        mark_to_market_into(
            100.0,
            &[1.0, 2.0],
            &[10.0],
            None,
            None,
            false,
            &mut b_vals,
            &mut b_w
        ),
        Err(PortfolioError::InvalidInput { .. })
    ));
}

#[test]
fn valuation_strict_marked_nav_enforces_fail_closed_invariants() {
    assert_eq!(strict_marked_nav(50_000.0, &[], &[]).unwrap(), 50_000.0);
    assert_eq!(
        strict_marked_nav(1_000.0, &[100.0, 200.0], &[12.5, 8.25]).unwrap(),
        1_000.0 + 1_250.0 + 1_650.0
    );

    assert!(matches!(
        strict_marked_nav(1_000.0, &[100.0], &[0.0]),
        Err(PortfolioError::PriceUnavailable { .. })
    ));
    assert!(matches!(
        strict_marked_nav(1_000.0, &[100.0], &[f64::NAN]),
        Err(PortfolioError::PriceUnavailable { .. })
    ));
    assert!(matches!(
        strict_marked_nav(0.0, &[], &[]),
        Err(PortfolioError::InvalidInput { .. })
    ));
    assert!(matches!(
        strict_marked_nav(1_000.0, &[100.0], &[10.0, 20.0]),
        Err(PortfolioError::InvalidInput { .. })
    ));
    assert!(matches!(
        strict_marked_nav(f64::NAN, &[100.0], &[10.0]),
        Err(PortfolioError::InvalidInput { .. })
    ));
}

// ---------------------------------------------------------------------------
// Core `deadzone` (Stage 2)
// ---------------------------------------------------------------------------

#[test]
fn deadzone_full_exit_bypass_zero_ulp_retention_and_threshold_unification() {
    let nav = 100_000.333_333_333_3;
    // Choose values where `cur_w * nav` has 1-ULP round-trip drift relative to `cur_val`.
    let cur_vals = [12_345.678_901_234_56, 300.0, 200.0, 5_000.0, 1_500.0];
    let cur_weights: Vec<f64> = cur_vals.iter().map(|v| v / nav).collect();
    // Asset 0: tiny change within deadzone -> suppressed with bit-exact `cur_vals[0]`
    // Asset 1: incumbent weight 0.003 < min_trade_delta (0.01), target 0.0 -> mandatory full exit!
    // Asset 2: incumbent weight 0.002 < 0.01, target 5e-10 (in (1e-12, 1e-9)) -> unified 1e-12
    //          threshold suppresses it rather than forcing exit!
    // Asset 3: NaN target -> sanitized to 0.0 -> mandatory full exit!
    // Asset 4: unpriced (exec_price = NaN) -> held at exact cur_vals[4], not counted as suppressed.
    let targets = [cur_weights[0] + 0.004, 0.0, 5e-10, f64::NAN, 0.25];
    let exec_px = [10.0, 10.0, 10.0, 10.0, f64::NAN];
    let mut out = [0.0; 5];

    let summary = apply_weight_deadzone_into(
        nav,
        &cur_vals,
        &cur_weights,
        &targets,
        0.01,
        false,
        Some(&exec_px),
        &mut out,
    )
    .unwrap();

    assert_eq!(
        summary,
        DeadzoneSummary {
            any_trade: true,
            suppressed_count: 2, // asset 0 and asset 2
            full_exit_count: 2,  // asset 1 and asset 3 (NaN -> 0.0)
        }
    );
    // Exact bit-for-bit retention (0-ULP drift) on held/suppressed entries.
    assert_eq!(out[0].to_bits(), cur_vals[0].to_bits());
    assert_eq!(out[1], 0.0);
    assert_eq!(out[2].to_bits(), cur_vals[2].to_bits());
    assert_eq!(out[3], 0.0);
    assert_eq!(out[4].to_bits(), cur_vals[4].to_bits());

    // Zero-trade fixed point + signed short full-exit bypass.
    let mut out_short = [0.0; 2];
    let short_sum = apply_weight_deadzone_into(
        10_000.0,
        &[-50.0, 4_000.0],
        &[-0.005, 0.40],
        &[0.0, 0.40 + 0.5 * FULL_EXIT_WEIGHT_EPS],
        0.02,
        true,
        None,
        &mut out_short,
    )
    .unwrap();
    assert_eq!(
        short_sum,
        DeadzoneSummary {
            any_trade: true,
            suppressed_count: 0,
            full_exit_count: 1,
        }
    );
    assert_eq!(out_short[0], 0.0);
    assert_eq!(out_short[1].to_bits(), 4_000.0_f64.to_bits());

    // Zero deadzone (`min_trade_delta == 0.0`) holds noise <= 1e-12 and trades > 1e-12.
    let mut out_zero = [0.0; 2];
    let zero_sum = apply_weight_deadzone_into(
        10_000.0,
        &[2_000.0, 3_000.0],
        &[0.2, 0.3],
        &[0.2 + 0.5 * FULL_EXIT_WEIGHT_EPS, 0.3],
        0.0,
        false,
        None,
        &mut out_zero,
    )
    .unwrap();
    assert_eq!(
        zero_sum,
        DeadzoneSummary {
            any_trade: false,
            suppressed_count: 0,
            full_exit_count: 0,
        }
    );
    assert_eq!(out_zero, [2_000.0, 3_000.0]);

    // Reject negative nav, negative deadzone, and length mismatch.
    assert!(matches!(
        apply_weight_deadzone_into(-1.0, &[0.0], &[0.0], &[0.0], 0.0, false, None, &mut [0.0]),
        Err(PortfolioError::InvalidInput { .. })
    ));
    assert!(matches!(
        apply_weight_deadzone_into(
            100.0,
            &[0.0],
            &[0.0],
            &[0.0],
            -0.01,
            false,
            None,
            &mut [0.0]
        ),
        Err(PortfolioError::InvalidInput { .. })
    ));
    assert!(matches!(
        apply_weight_deadzone_into(
            100.0,
            &[0.0, 0.0],
            &[0.0],
            &[0.0],
            0.0,
            false,
            None,
            &mut [0.0]
        ),
        Err(PortfolioError::InvalidInput { .. })
    ));
}

// ---------------------------------------------------------------------------
// Core `rounding` (Stage 2)
// ---------------------------------------------------------------------------

#[test]
fn rounding_max_lots_for_cap_handles_exact_multiples_and_overshoot_guard() {
    // Unbounded cases.
    assert_eq!(max_lots_for_cap(0.0, 10.0, 100.0, None), None);
    assert_eq!(
        max_lots_for_cap(0.0, 10.0, 100.0, Some(f64::INFINITY)),
        None
    );

    // Exact decimal/binary boundaries (`0.3 * 100`, `10.1 * 100`, `100.0 * 10.0`) must not drop a lot.
    assert_eq!(
        max_lots_for_cap(0.0, 0.3, 100.0, Some(0.03 * 100_000.0)),
        Some(100.0)
    );
    assert_eq!(
        max_lots_for_cap(100.0, 10.1, 100.0, Some(3_030.0)),
        Some(2.0)
    );
    assert_eq!(
        max_lots_for_cap(100.0, 10.0, 100.0, Some(10_000.0)),
        Some(9.0)
    );

    // Post-floor overshoot guard: tight cap below 1 lot on tiny lot notional must not breach cap + 1e-9.
    assert_eq!(
        max_lots_for_cap(0.0, 1e-9, 1.0, Some(1.5e-9)),
        Some(2.0) // 2.0 * 1e-9 = 2.0e-9 <= 1.5e-9 + 1e-9 = 2.5e-9
    );
    assert_eq!(
        max_lots_for_cap(0.0, 1e-9, 1.0, Some(0.4e-9)),
        Some(1.0) // 1.0 * 1e-9 <= 1.4e-9, whereas 2.0e-9 > 1.4e-9 -> decremented cleanly
    );

    // Fail-closed cases: NaN, -inf, already above cap, invalid price/lot.
    assert_eq!(
        max_lots_for_cap(0.0, 10.0, 100.0, Some(f64::NAN)),
        Some(0.0)
    );
    assert_eq!(
        max_lots_for_cap(0.0, 10.0, 100.0, Some(f64::NEG_INFINITY)),
        Some(0.0)
    );
    assert_eq!(
        max_lots_for_cap(500.0, 10.0, 100.0, Some(4_000.0)),
        Some(0.0)
    );
    assert_eq!(max_lots_for_cap(0.0, 0.0, 100.0, Some(1_000.0)), Some(0.0));
    assert_eq!(max_lots_for_cap(0.0, 10.0, 0.0, Some(1_000.0)), Some(0.0));
}

#[test]
fn rounding_order_target_min_increment_integer_and_board_lot_rules() {
    assert_eq!(LotRoundingPolicy::default(), LotRoundingPolicy::Floor);

    // `round_order_qty`: Floor vs Nearest (half-away-from-zero) vs GreedyTopup + odd-lot full exit.
    assert_eq!(
        round_order_qty(250.0, Some(100.0), LotRoundingPolicy::Floor, 500.0, false),
        200.0
    );
    assert_eq!(
        round_order_qty(250.0, Some(100.0), LotRoundingPolicy::Nearest, 500.0, false),
        300.0
    );
    assert_eq!(
        round_order_qty(
            250.0,
            Some(100.0),
            LotRoundingPolicy::GreedyTopup,
            500.0,
            false
        ),
        200.0
    );
    // Clamped to exact lot ceiling even when Nearest wants to round up.
    assert_eq!(
        round_order_qty(290.0, Some(100.0), LotRoundingPolicy::Nearest, 290.0, false),
        200.0
    );
    // Odd-lot full exit bypasses lot quantization cleanly.
    assert_eq!(
        round_order_qty(137.0, Some(100.0), LotRoundingPolicy::Floor, 137.0, true),
        137.0
    );
    // Continuous mode and NaN panic safety.
    assert_eq!(
        round_order_qty(137.5, None, LotRoundingPolicy::Floor, 200.0, false),
        137.5
    );
    assert_eq!(
        round_order_qty(
            f64::NAN,
            Some(100.0),
            LotRoundingPolicy::Floor,
            f64::NAN,
            false
        ),
        0.0
    );

    // `round_target_shares`: signed truncation toward zero vs half-away-from-zero nearest.
    assert_eq!(
        round_target_shares(2_500.0, 10.0, Some(100.0), LotRoundingPolicy::Floor),
        200.0
    );
    assert_eq!(
        round_target_shares(-2_500.0, 10.0, Some(100.0), LotRoundingPolicy::Floor),
        -200.0
    );
    assert_eq!(
        round_target_shares(2_500.0, 10.0, Some(100.0), LotRoundingPolicy::Nearest),
        300.0
    );
    assert_eq!(
        round_target_shares(-2_500.0, 10.0, Some(100.0), LotRoundingPolicy::Nearest),
        -300.0
    );
    let neg_zero_check = round_target_shares(-300.0, 10.0, Some(100.0), LotRoundingPolicy::Floor);
    assert_eq!(neg_zero_check, 0.0);
    assert!(!neg_zero_check.is_sign_negative());

    // `floor_quantity`: STAR Market (200 / 1) vs Main Board (100 / 100).
    assert_eq!(floor_quantity(199.0, 200.0, 1.0), 0.0);
    assert_eq!(floor_quantity(199.999_999_999_999_97, 200.0, 1.0), 200.0);
    assert_eq!(floor_quantity(237.9, 200.0, 1.0), 237.0);
    assert_eq!(floor_quantity(99.0, 100.0, 100.0), 0.0);
    assert_eq!(floor_quantity(299.0, 100.0, 100.0), 200.0);
    assert_eq!(floor_quantity(200.0, 100.0, 0.0), 0.0);
    assert_eq!(floor_quantity(f64::NAN, 100.0, 100.0), 0.0);

    // `floor_integer_lots`.
    assert_eq!(floor_integer_lots(257, 100).unwrap(), 200);
    assert_eq!(floor_integer_lots(257, 1).unwrap(), 257);
    assert_eq!(floor_integer_lots(99, 100).unwrap(), 0);
    assert!(matches!(
        floor_integer_lots(200, 0),
        Err(PortfolioError::InvalidInput { .. })
    ));

    // `round_to_board_lot`: side-aware Buy floor vs Sell ceil.
    assert_eq!(round_to_board_lot(150.0, 100.0, OrderSide::Buy), 100.0);
    assert_eq!(round_to_board_lot(150.0, 100.0, OrderSide::Sell), 200.0);
    assert_eq!(round_to_board_lot(200.0, 100.0, OrderSide::Buy), 200.0);
    assert_eq!(round_to_board_lot(200.0, 100.0, OrderSide::Sell), 200.0);
    assert_eq!(round_to_board_lot(150.0, 0.0, OrderSide::Buy), 150.0);
}

// ---------------------------------------------------------------------------
// Core `planning` (Stage 2)
// ---------------------------------------------------------------------------

#[test]
fn planning_order_intent_covers_long_only_odd_lot_exit_caps_and_shorts() {
    // 1. Long-only odd-lot full liquidation bypasses 100-share lot size.
    let exit = plan_order_intent(&OrderIntentInput {
        reference_price: 10.0,
        contract_multiplier: 1.0,
        current_shares: 137.0,
        target_value: 0.0,
        cap_value: None,
        can_buy: true,
        can_sell: true,
        allow_short: false,
        lot_size: Some(100.0),
        lot_rounding: LotRoundingPolicy::Floor,
        min_trade_notional: 1e-9,
    })
    .unwrap()
    .unwrap();
    assert_eq!(exit.side, OrderSide::Sell);
    assert_eq!(exit.quantity, 137.0);
    assert!(exit.is_full_close);

    // 2. Long-only buy with cap_value clipping & Nearest lot rounding.
    let capped_buy = plan_order_intent(&OrderIntentInput {
        reference_price: 10.0,
        contract_multiplier: 1.0,
        current_shares: 100.0,
        target_value: 5_000.0,
        cap_value: Some(3_400.0),
        can_buy: true,
        can_sell: true,
        allow_short: false,
        lot_size: Some(100.0),
        lot_rounding: LotRoundingPolicy::Nearest,
        min_trade_notional: 1e-9,
    })
    .unwrap()
    .unwrap();
    assert_eq!(capped_buy.side, OrderSide::Buy);
    // Max additional buy value is 2400 -> 240 shares -> capped at 2 lots (200 shares) so total <= 3400.
    assert_eq!(capped_buy.quantity, 200.0);
    assert_eq!(capped_buy.effective_target_value, 3_400.0);
    assert!(!capped_buy.is_full_close);

    // 3. Tradability blocks trade cleanly (`Ok(None)`).
    let blocked = plan_order_intent(&OrderIntentInput {
        reference_price: 10.0,
        contract_multiplier: 1.0,
        current_shares: 0.0,
        target_value: 5_000.0,
        cap_value: None,
        can_buy: false,
        can_sell: true,
        allow_short: false,
        lot_size: Some(100.0),
        lot_rounding: LotRoundingPolicy::Floor,
        min_trade_notional: 1e-9,
    })
    .unwrap();
    assert!(blocked.is_none());

    // 4. Signed short full cover with futures contract multiplier.
    let cover = plan_order_intent(&OrderIntentInput {
        reference_price: 4_000.0,
        contract_multiplier: 300.0,
        current_shares: -2.0,
        target_value: 0.0,
        cap_value: None,
        can_buy: true,
        can_sell: true,
        allow_short: true,
        lot_size: Some(1.0),
        lot_rounding: LotRoundingPolicy::Floor,
        min_trade_notional: 1e-9,
    })
    .unwrap()
    .unwrap();
    assert_eq!(cover.side, OrderSide::Buy);
    assert_eq!(cover.quantity, 2.0);
    assert!(cover.is_full_close);
    assert_eq!(cover.current_value, -2_400_000.0);

    // 5. Validation errors.
    assert!(matches!(
        plan_order_intent(&OrderIntentInput {
            reference_price: 10.0,
            contract_multiplier: 0.0,
            current_shares: 0.0,
            target_value: 1_000.0,
            cap_value: None,
            can_buy: true,
            can_sell: true,
            allow_short: false,
            lot_size: None,
            lot_rounding: LotRoundingPolicy::Floor,
            min_trade_notional: 0.0,
        }),
        Err(PortfolioError::InvalidInput { .. })
    ));
    assert!(matches!(
        plan_order_intent(&OrderIntentInput {
            reference_price: 10.0,
            contract_multiplier: 1.0,
            current_shares: 0.0,
            target_value: 1_000.0,
            cap_value: Some(f64::NAN),
            can_buy: true,
            can_sell: true,
            allow_short: false,
            lot_size: None,
            lot_rounding: LotRoundingPolicy::Floor,
            min_trade_notional: 0.0,
        }),
        Err(PortfolioError::InvalidInput { .. })
    ));
}

#[test]
fn planning_integer_parent_intents_and_weights_to_target_positions() {
    let i1 = InstrumentId::new(100);
    let i2 = InstrumentId::new(200);
    let i3 = InstrumentId::new(300);

    // i1: held 0 -> target 0.5 * 100_000 / 25.0 = 2_000 (Buy 2_000)
    // i2: held 137 -> target 0.0 (Sell 137, odd_lot_full_exit = true)
    // i3: held 500 -> target 0.25 * 100_000 / 100.0 = 250 -> floor to 200 (Sell 300, not full exit)
    let plan = plan_integer_parent_intents(
        100_000.0,
        &[i1, i2, i3],
        &[0.5, 0.0, 0.25],
        &[0, 137, 500],
        &[25.0, 10.0, 100.0],
        &[100, 100, 100],
        &[true, true, true],
    )
    .unwrap();
    assert_eq!(plan.desired_quantities, vec![2_000, 0, 200]);
    assert_eq!(plan.intents.len(), 3);
    // Sells first, ascending InstrumentId, then buys.
    assert_eq!(plan.intents[0].instrument, i2);
    assert_eq!(plan.intents[0].side, OrderSide::Sell);
    assert_eq!(plan.intents[0].quantity, 137);
    assert!(plan.intents[0].odd_lot_full_exit);

    assert_eq!(plan.intents[1].instrument, i3);
    assert_eq!(plan.intents[1].side, OrderSide::Sell);
    assert_eq!(plan.intents[1].quantity, 300);
    assert!(!plan.intents[1].odd_lot_full_exit);

    assert_eq!(plan.intents[2].instrument, i1);
    assert_eq!(plan.intents[2].side, OrderSide::Buy);
    assert_eq!(plan.intents[2].quantity, 2_000);
    assert!(!plan.intents[2].odd_lot_full_exit);

    // Error paths for `plan_integer_parent_intents`.
    assert!(matches!(
        plan_integer_parent_intents(0.0, &[i1], &[1.0], &[0], &[10.0], &[100], &[false]),
        Err(PortfolioError::InvalidInput { .. })
    ));
    assert!(matches!(
        plan_integer_parent_intents(10_000.0, &[i1], &[-0.1], &[0], &[10.0], &[100], &[false]),
        Err(PortfolioError::InvalidInput { .. })
    ));
    assert!(matches!(
        plan_integer_parent_intents(10_000.0, &[i1], &[0.5], &[0], &[0.0], &[100], &[false]),
        Err(PortfolioError::PriceUnavailable { .. })
    ));
    assert!(matches!(
        plan_integer_parent_intents(10_000.0, &[i1], &[0.5], &[0], &[10.0], &[0], &[false]),
        Err(PortfolioError::InvalidInput { .. })
    ));

    // `weights_to_target_positions`: Weight vs Amount semantics preservation.
    let at = Timestamp::from_micros(86_400_000_000);
    let weight_targets = weights_to_target_positions(
        &[i1, i2],
        &[0.6, 0.4],
        &[20.0, 40.0],
        100_000.0,
        at,
        PositionSemantics {
            kind: SemanticsKind::Weight,
            price_timing: PriceTiming::PrevClose,
        },
    )
    .unwrap();
    assert_eq!(weight_targets[0].quantity(), 3_000.0);
    assert_eq!(weight_targets[0].value, 0.6); // Preserves `research.rs:1253` contract
    assert_eq!(weight_targets[1].quantity(), 1_000.0);
    assert_eq!(weight_targets[1].value, 0.4);

    let amount_targets = weights_to_target_positions(
        &[i1, i2],
        &[0.6, 0.4],
        &[20.0, 40.0],
        100_000.0,
        at,
        PositionSemantics {
            kind: SemanticsKind::Amount,
            price_timing: PriceTiming::Latest,
        },
    )
    .unwrap();
    assert_eq!(amount_targets[0].quantity(), 3_000.0);
    assert_eq!(amount_targets[0].value, 60_000.0); // Preserves `lib.rs::refresh` contract
    assert_eq!(amount_targets[1].quantity(), 1_000.0);
    assert_eq!(amount_targets[1].value, 40_000.0);

    assert!(matches!(
        weights_to_target_positions(&[], &[], &[], 100_000.0, at, semantics_shares()),
        Err(PortfolioError::InvalidInput { .. })
    ));
    assert!(matches!(
        weights_to_target_positions(&[i1], &[0.5], &[0.0], 100_000.0, at, semantics_shares()),
        Err(PortfolioError::PriceUnavailable { .. })
    ));
}

// ---------------------------------------------------------------------------
// End-to-End Dense Rebalance Pipeline (`plan_portfolio_rebalance`, Stage 3)
// ---------------------------------------------------------------------------

#[test]
fn planning_portfolio_rebalance_composes_mtm_deadzone_caps_odd_lot_and_sells_first() {
    // 5 assets, NAV = 100_000:
    // 0: buy from 0 -> target 0.30 (30_000), capped at 15_000 -> price 10.0, lot 100 -> Buy 1500
    // 1: odd-lot full exit 137 shares at price 10.0 (cur_w = 0.0137 < deadzone 0.03), target 0.0 -> Sell 137 (full close)
    // 2: suppressed within deadzone (cur_val = 20_000, cur_w = 0.20, target_w = 0.21, dz = 0.03) -> Hold even if exec_price differs
    // 3: suspended in valuation (NaN -> fallback 25.0 for MTM, 200 shares = 5_000), no exec price -> Hold
    // 4: partial trim 500 shares at price 100.0 (cur_val = 50_000, cur_w = 0.50) -> target 0.20 (20_000) -> Sell 300
    let cash = 23_630.0;
    let shares = [0.0, 137.0, 2_000.0, 200.0, 500.0];
    let target_weights = [0.30, 0.0, 0.21, 0.15, 0.20];
    let val_prices = [10.0, 10.0, 10.0, f64::NAN, 100.0];
    let exec_prices = [10.0, 10.0, 11.0, f64::NAN, 100.0];
    let fallback_prices = [10.0, 10.0, 10.0, 25.0, 100.0];
    let max_values = [
        15_000.0,
        f64::INFINITY,
        f64::INFINITY,
        f64::INFINITY,
        f64::INFINITY,
    ];

    let cfg = PortfolioRebalanceConfig {
        min_trade_delta: 0.03,
        lot_size: Some(100.0),
        lot_rounding: LotRoundingPolicy::Floor,
        min_trade_notional: 0.0,
        allow_short: false,
        allow_odd_lot_full_exit: true,
    };
    let out: PortfolioRebalanceOutput = plan_portfolio_rebalance(
        cash,
        &shares,
        &target_weights,
        &val_prices,
        Some(&exec_prices),
        Some(&fallback_prices),
        None,
        Some(&max_values),
        None,
        None,
        &cfg,
    )
    .unwrap();

    assert_eq!(out.valuation.nav, 100_000.0);
    assert_eq!(out.valuation.holdings_value, 76_370.0);
    assert_eq!(out.valuation.active_holdings, 4);
    assert!((out.valuation.cash_ratio - 0.2363).abs() <= 1e-12);
    assert_eq!(
        out.deadzone,
        DeadzoneSummary {
            any_trade: true,
            suppressed_count: 1, // asset 2
            full_exit_count: 1,  // asset 1
        }
    );
    // Suppressed asset 2 and suspended asset 3 retain exact position_values.
    assert_eq!(
        out.target_values[2].to_bits(),
        out.position_values[2].to_bits()
    );
    assert_eq!(
        out.target_values[3].to_bits(),
        out.position_values[3].to_bits()
    );

    // Deterministic ordering: sells before buys, ascending asset_index within each side.
    assert_eq!(out.intents.len(), 3);
    assert_eq!(out.intents[0].asset_index, 1);
    assert_eq!(out.intents[0].side, OrderSide::Sell);
    assert_eq!(out.intents[0].quantity, 137.0);
    assert!(out.intents[0].is_full_close);

    assert_eq!(out.intents[1].asset_index, 4);
    assert_eq!(out.intents[1].side, OrderSide::Sell);
    assert_eq!(out.intents[1].quantity, 300.0);
    assert!(!out.intents[1].is_full_close);

    assert_eq!(out.intents[2].asset_index, 0);
    assert_eq!(out.intents[2].side, OrderSide::Buy);
    assert_eq!(out.intents[2].quantity, 1_500.0);
    assert_eq!(out.intents[2].effective_target_value, 15_000.0);
    assert!(!out.intents[2].is_full_close);

    // Disabling odd-lot full exit floors asset 1's sell to 100 shares (not a full close).
    let no_odd_cfg = PortfolioRebalanceConfig {
        allow_odd_lot_full_exit: false,
        ..cfg
    };
    let out_no_odd = plan_portfolio_rebalance(
        cash,
        &shares,
        &target_weights,
        &val_prices,
        Some(&exec_prices),
        Some(&fallback_prices),
        None,
        Some(&max_values),
        None,
        None,
        &no_odd_cfg,
    )
    .unwrap();
    assert_eq!(out_no_odd.intents[0].asset_index, 1);
    assert_eq!(out_no_odd.intents[0].quantity, 100.0);
    assert!(!out_no_odd.intents[0].is_full_close);

    // Insolvent account (negative NAV under shorting) returns empty intents safely.
    let bankrupt = plan_portfolio_rebalance(
        500.0,
        &[-10.0],
        &[0.5],
        &[100.0],
        None,
        None,
        None,
        None,
        None,
        None,
        &PortfolioRebalanceConfig {
            min_trade_delta: 0.0,
            lot_size: None,
            lot_rounding: LotRoundingPolicy::Floor,
            min_trade_notional: 0.0,
            allow_short: true,
            allow_odd_lot_full_exit: true,
        },
    )
    .unwrap();
    assert_eq!(bankrupt.valuation.nav, -500.0);
    assert!(!bankrupt.deadzone.any_trade);
    assert!(bankrupt.intents.is_empty());

    // Fail-closed validation on invalid lot_size, NaN cap, and slice mismatches.
    assert!(matches!(
        plan_portfolio_rebalance(
            1_000.0,
            &[0.0],
            &[0.5],
            &[10.0],
            None,
            None,
            None,
            None,
            None,
            None,
            &PortfolioRebalanceConfig {
                lot_size: Some(0.0),
                ..cfg
            },
        ),
        Err(PortfolioError::InvalidInput { .. })
    ));
    assert!(matches!(
        plan_portfolio_rebalance(
            1_000.0,
            &[0.0],
            &[0.5],
            &[10.0],
            None,
            None,
            None,
            Some(&[f64::NAN]),
            None,
            None,
            &cfg,
        ),
        Err(PortfolioError::InvalidInput { .. })
    ));
    assert!(matches!(
        plan_portfolio_rebalance(
            1_000.0,
            &[0.0, 0.0],
            &[0.5],
            &[10.0, 10.0],
            None,
            None,
            None,
            None,
            None,
            None,
            &cfg,
        ),
        Err(PortfolioError::InvalidInput { .. })
    ));
}
