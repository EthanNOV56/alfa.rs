//! L3-P4 locked tests (I-01..I-10, I-07 deferred) + golden GP-1..GP-6.

use std::sync::Arc;

use crate::*;
use alfars_book::{Book, BookSource, NumericalQualityMarkers, SolveStatus};
use alfars_contracts::market::prices::PriceView;
use alfars_core::ids::{DataVersion, DatasetHandle, InstrumentId, SchemaVersion};
use alfars_core::time::{
    CalendarFacts, CalendarKind, CalendarSemantics, CalendarSet, CalendarVersion, Timestamp,
    TradingDate,
};

fn book(weights: &[f64]) -> Book {
    let dates = vec![TradingDate::from_days(0)];
    let assets: Vec<InstrumentId> = (1..=weights.len() as u64).map(InstrumentId::new).collect();
    let markers = vec![NumericalQualityMarkers {
        condition_number: None,
        solve_status: SolveStatus::Converged,
        constraint_violations: vec![],
    }];
    Book::metadata(
        dates,
        assets,
        markers,
        Vec::new(),
        BookSource::Optimized,
        String::new(),
        "test-v1",
    )
    .unwrap()
}

fn price_view() -> PriceView {
    PriceView {
        instruments: vec![InstrumentId::new(1), InstrumentId::new(2)],
        dates: vec![TradingDate::from_days(0)],
        prices: vec![10.0, 20.0],
        data_version: DataVersion {
            dataset: DatasetHandle(0),
            schema: SchemaVersion { major: 1, minor: 0 },
            fingerprint: "pv".into(),
            created_at: Timestamp::from_micros(0),
            supersedes: None,
        },
    }
}

fn calendar() -> CalendarSemantics {
    let mut set = CalendarSet::new();
    set.insert(Arc::new(CalendarFacts {
        kind: CalendarKind::Trading,
        version: CalendarVersion::Official,
        market: "CN".to_string(),
        days: vec![],
        published_at: Timestamp::from_micros(0),
    }))
    .unwrap();
    CalendarSemantics::new(&set).unwrap()
}

fn at() -> Timestamp {
    Timestamp::from_micros(0)
}

fn weight_semantics() -> PositionSemantics {
    PositionSemantics::new(SemanticsKind::Weight, PriceTiming::PrevClose)
}

fn target(instrument: u64, quantity: f64) -> TargetPosition {
    TargetPosition::new(
        InstrumentId::new(instrument),
        quantity,
        weight_semantics(),
        at(),
        quantity,
    )
}

// ---------------------------------------------------------------------------
// I-01 / GP-4: conservation at rounding
// ---------------------------------------------------------------------------

#[test]
fn lane3_conservation_holds_at_rounding() {
    let budget =
        CapitalBudget::new(1.0, vec![("x".into(), 1.0)], AttributionCaliber::ProRata).unwrap();
    let targets = vec![target(1, 0.6), target(2, 0.4)];
    let rule = AllocationRule::new(
        AllocationRounding::LotFloor,
        RemainderRule::LargestRemainder,
    );
    let rounded = round_targets(&targets, &rule).unwrap();
    assert_conservation(&rounded, &budget).unwrap();
    let sum: f64 = rounded.iter().map(|t| t.quantity()).sum();
    assert!((sum - 1.0).abs() <= 1e-8);
}

// ---------------------------------------------------------------------------
// I-02: conservation gate before exit
// ---------------------------------------------------------------------------

#[test]
fn lane3_target_positions_conservation_checked_before_exit() {
    let budget =
        CapitalBudget::new(1.0, vec![("x".into(), 1.0)], AttributionCaliber::ProRata).unwrap();
    let targets = vec![target(1, 0.3), target(2, 0.2)];
    assert!(matches!(
        assert_conservation(&targets, &budget),
        Err(PortfolioError::ConservationViolated { .. })
    ));
}

// ---------------------------------------------------------------------------
// I-03 / GP-1: alignment consumes temporal only
// ---------------------------------------------------------------------------

#[test]
fn lane3_alignment_consumes_temporal_only() {
    let b1 = book(&[0.6, 0.4, 0.0]);
    let b2 = book(&[0.0, 0.2, 0.8]);
    let cal = calendar();
    let ts = at();
    let basis = align_basis(&[b1.clone(), b2.clone()], &cal, &ts).unwrap();
    let aligned = align_books(
        &[b1, b2],
        &[vec![vec![0.6, 0.4, 0.0]], vec![vec![0.0, 0.2, 0.8]]],
        &basis,
        &cal,
    )
    .unwrap();
    assert_eq!(basis.symbols.len(), 3);
    assert_eq!(aligned.len(), 2);
    assert_eq!(aligned[0].positions.len(), 3);
    // Structural: no self-produced price/time signatures in the module.
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut hits = Vec::new();
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().map(|e| e == "rs").unwrap_or(false)
            && path.file_name().map(|n| n != "tests.rs").unwrap_or(false)
        {
            let text = std::fs::read_to_string(&path).unwrap();
            for (i, line) in text.lines().enumerate() {
                if line.contains("fn prev_close")
                    || line.contains("fn latest_price")
                    || line.contains("fn fill_price")
                {
                    hits.push(format!("{}:{}", path.display(), i + 1));
                }
            }
        }
    }
    assert!(hits.is_empty(), "self-produced price fns: {hits:?}");
}

// ---------------------------------------------------------------------------
// I-04 / GP-3: deterministic allocation & remainder
// ---------------------------------------------------------------------------

#[test]
fn lane3_allocation_deterministic_across_backtest_live() {
    let budget = CapitalBudget::new(
        100.0,
        vec![("a".into(), 60.0), ("b".into(), 40.0)],
        AttributionCaliber::ProRata,
    )
    .unwrap();
    let net = vec![NetInstruction {
        instrument: InstrumentId::new(1),
        net_quantity: 50.0,
        contributors: vec!["a".into(), "b".into()],
        structure: vec![("a".into(), 30.0), ("b".into(), 20.0)],
        mode: MergeMode::Net,
    }];
    let rule = AllocationRule::new(
        AllocationRounding::LotFloor,
        RemainderRule::LargestRemainder,
    );
    let t1 = allocate_capital(&net, &budget, &rule).unwrap();
    let t2 = allocate_capital(&net, &budget, &rule).unwrap();
    assert_eq!(t1, t2);
    let r1 = round_targets(&t1, &rule).unwrap();
    let r2 = round_targets(&t2, &rule).unwrap();
    assert_eq!(r1, r2);
}

// ---------------------------------------------------------------------------
// I-05 / GP-5: dead zone keeps filtered deviations
// ---------------------------------------------------------------------------

#[test]
fn lane5_round_targets_value_no_double_add() {
    // cr-045: value and quantity bump together exactly once (regression for
    // the alloc.rs double-add defect).
    let targets = vec![target(1, 0.6), target(2, 0.4)];
    let rule = AllocationRule::new(
        AllocationRounding::LotFloor,
        RemainderRule::LargestRemainder,
    );
    let rounded = round_targets(&targets, &rule).unwrap();
    for t in &rounded {
        assert!(
            (t.value - t.quantity()).abs() < 1e-12,
            "value {} must equal quantity {}",
            t.value,
            t.quantity()
        );
    }
    let sum: f64 = rounded.iter().map(|t| t.quantity()).sum();
    assert!((sum - 1.0).abs() < 1e-12, "conservation sum {sum}");
}

#[test]
fn lane3_filtered_deviation_kept_as_unadjusted_decl() {
    let targets = vec![target(1, 0.1), target(2, 0.5)];
    let current = vec![(InstrumentId::new(1), 0.08), (InstrumentId::new(2), 0.1)];
    let rule = DeadZoneRule::new(Some(0.05), None);
    let (kept, decls) = filter_deadzone(&targets, &current, &rule, &price_view()).unwrap();
    assert_eq!(kept.len(), 1);
    assert_eq!(*kept[0].instrument(), InstrumentId::new(2));
    assert_eq!(decls.len(), 1);
    assert_eq!(decls[0].instrument, InstrumentId::new(1));
    assert!((decls[0].deviation - 0.02).abs() < 1e-12);
}

// ---------------------------------------------------------------------------
// I-06 / GP-2: netting deterministic + explicit no-merge
// ---------------------------------------------------------------------------

#[test]
fn lane3_netting_deterministic_and_explicit_no_merge() {
    let b1 = book(&[0.6, 0.4]);
    let b2 = book(&[0.2, 0.8]);
    let cal = calendar();
    let ts = at();
    let basis = align_basis(&[b1.clone(), b2.clone()], &cal, &ts).unwrap();
    let aligned = align_books(
        &[b1, b2],
        &[vec![vec![0.6, 0.4]], vec![vec![0.2, 0.8]]],
        &basis,
        &cal,
    )
    .unwrap();
    let net_rule = MergeRule::new(
        MergeMode::Net,
        vec!["book0".into(), "book1".into()],
        ConflictAction::PriorityWins,
    );
    let net = merge_net(&aligned, &net_rule).unwrap();
    let again = merge_net(&aligned, &net_rule).unwrap();
    assert_eq!(net, again);
    assert!(net.iter().all(|n| n.mode == MergeMode::Net));
    let no_merge = MergeRule::new(MergeMode::ExplicitNoMerge, vec![], ConflictAction::Reject);
    let rows = merge_net(&aligned, &no_merge).unwrap();
    assert_eq!(rows.len(), 4);
    assert!(rows.iter().all(|n| n.mode == MergeMode::ExplicitNoMerge));
}

// ---------------------------------------------------------------------------
// I-08: data flow one-way (structural)
// ---------------------------------------------------------------------------

#[test]
fn lane3_data_flow_one_way_consumer_previous_layer() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut hits = Vec::new();
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().map(|e| e == "rs").unwrap_or(false)
            && path.file_name().map(|n| n != "tests.rs").unwrap_or(false)
        {
            let text = std::fs::read_to_string(&path).unwrap();
            for (i, line) in text.lines().enumerate() {
                if line.contains("static mut") || line.contains("thread_local") {
                    hits.push(format!("{}:{}", path.display(), i + 1));
                }
            }
        }
    }
    assert!(hits.is_empty(), "global state in portfolio: {hits:?}");
}

// ---------------------------------------------------------------------------
// I-09: view carries no measurement (structural)
// ---------------------------------------------------------------------------

#[test]
fn lane3_view_carries_no_measurement() {
    let view_src = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/view.rs"),
    )
    .unwrap();
    for token in ["Drift", "Exposure", "Correlation"] {
        assert!(
            !view_src.contains(token),
            "measurement type {token} in view"
        );
    }
    let net = vec![NetInstruction {
        instrument: InstrumentId::new(1),
        net_quantity: 0.5,
        contributors: vec!["a".into()],
        structure: vec![("a".into(), 0.5)],
        mode: MergeMode::Net,
    }];
    let view = aggregate(&net, at());
    assert_eq!(view.net_positions(), &[(InstrumentId::new(1), 0.5)]);
    assert_eq!(view.structure(), &[("a".to_string(), 0.5)]);
}

// ---------------------------------------------------------------------------
// I-10: no net-limit adjudication (structural)
// ---------------------------------------------------------------------------

#[test]
fn lane3_net_limit_adjudication_not_in_portfolio() {
    let merge_src = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/merge.rs"),
    )
    .unwrap();
    assert!(!merge_src.contains("net_limit"));
    assert!(!merge_src.contains("limit_check"));
}

// ---------------------------------------------------------------------------
// GP-6: rebalance plan sell-first + cash chain
// ---------------------------------------------------------------------------

#[test]
fn lane3_go6_rebalance_plan_and_cash_chain() {
    let targets = vec![target(2, 0.3), target(1, -0.2), target(3, 0.4)];
    let plan = plan_rebalance(&targets, 0.5).unwrap();
    // Sells come before buys; sequence sorted by instrument id.
    assert_eq!(plan.sequence[0].side, OrderSide::Sell);
    assert_eq!(plan.sequence[0].instrument, InstrumentId::new(1));
    assert!(
        plan.sequence
            .iter()
            .skip(1)
            .all(|s| s.side == OrderSide::Buy)
    );
    assert_eq!(plan.cash_chain.len(), 1);
    assert_eq!(plan.cash_chain[0].amount, 0.2);
    let settlement = vec![
        ("1".into(), SettlementTiming::T1),
        ("2".into(), SettlementTiming::T0),
        ("3".into(), SettlementTiming::T0),
    ];
    let chained = chain_cash(&plan, &settlement).unwrap();
    assert_eq!(chained.cash_chain.len(), 3);
    assert_eq!(chained.cash_chain[0].available_at, SettlementTiming::T1);
}

// ---------------------------------------------------------------------------
// DEBT-051 internal price seam
// ---------------------------------------------------------------------------

#[test]
fn lane4_price_view_normalize() {
    // cr-042: Amount semantics converts q/price via the PriceView supply;
    // the old seam's total_value multiplier retired with the temp helper.
    let b1 = book(&[0.5, 0.5]);
    let cal = calendar();
    let ts = at();
    let basis = align_basis(&[b1.clone()], &cal, &ts).unwrap();
    let aligned = align_books(&[b1], &[vec![vec![0.5, 0.5]]], &basis, &cal).unwrap();
    let sem = PositionSemantics::new(SemanticsKind::Amount, PriceTiming::PrevClose);
    let converted = super::semantics::normalize_positions(&aligned, &sem, &price_view()).unwrap();
    // weight 0.5 / 10 = 0.05; 0.5 / 20 = 0.025.
    assert!((converted[0].positions[0].1 - 0.05).abs() < 1e-12);
    assert!((converted[0].positions[1].1 - 0.025).abs() < 1e-12);
    // Missing instrument price -> explicit PriceUnavailable (no silent path).
    let mut pv = price_view();
    pv.instruments[0] = InstrumentId::new(99);
    assert!(matches!(
        super::semantics::normalize_positions(&aligned, &sem, &pv),
        Err(PortfolioError::PriceUnavailable { .. })
    ));
}

#[test]
fn lane4_price_required_not_silent() {
    // cr-042 portfolio I-12: missing price -> explicit error, no silent path.
    let b1 = book(&[0.5, 0.5]);
    let cal = calendar();
    let ts = at();
    let basis = align_basis(&[b1.clone()], &cal, &ts).unwrap();
    let aligned = align_books(&[b1], &[vec![vec![0.5, 0.5]]], &basis, &cal).unwrap();
    let sem = PositionSemantics::new(SemanticsKind::Amount, PriceTiming::PrevClose);
    let mut pv = price_view();
    pv.instruments = vec![InstrumentId::new(99)];
    assert!(matches!(
        super::semantics::normalize_positions(&aligned, &sem, &pv),
        Err(PortfolioError::PriceUnavailable { .. })
    ));
}
