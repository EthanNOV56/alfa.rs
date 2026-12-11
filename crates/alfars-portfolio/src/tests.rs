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
    build_rebalance_plan, compute_parent_target_deltas, plan_rebalance_from_snapshot,
};
use crate::semantics::{PositionSemantics, PriceTiming, SemanticsKind};
use crate::target::{OrderSide, RebalancePlan, SettlementTiming, TargetPosition};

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
