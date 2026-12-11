//! Cross-crate integration tests for ADR-006 Wave 5 contracts:
//! 1. `alfars-data` `ShareExchangeSnapshot` -> L0 `CorporateActionEvent` ->
//!    `alfars-executor::validate_corporate_action_visibility` & `ShareExchangeResolution` bridges
//! 2. `alfars-executor` `Account::to_tiered_snapshot` (T+1 lots + in-flight orders + frozen cash) ->
//!    `alfars-portfolio::plan_rebalance_from_snapshot` (`ParentTargetDelta` netting & T+1 sell cap)
//! 3. `alfars-data` `MarketFeed` + `FeedStream::drain_admitted` + `SessionClock::session_window`
//!    with `PseudoProdCtx` & `FieldArrival` semantics.
//!
//! NOTE: All fixtures in this test file are **synthetic contract fixtures** constructed
//! in temporary directories or in memory to verify mathematical and PIT invariants offline.

use std::collections::BTreeMap;

use alfars_contracts::governance::risk_exec_facts::{
    LockStatus, LotSource, OrderInit, OrderStatus, OrderType, OvernightDisposition, PositionEffect,
    PositionLot, TimeInForce,
};
use alfars_contracts::market::corporate_actions::{
    CorporateActionEvent, CorporateActionKind, ShareExchangeTerms,
};
use alfars_core::ids::{DatasetHandle, InstrumentId, SourceId};
use alfars_core::time::{
    Date, DateRange, FieldArrival, PseudoProdCtx, ResearchCtx, ResearchCutoff, Timestamp,
    TradingDate, VisibilityCtx,
};
use alfars_data::legacy::research::LegacyResearchEnvExt;
use alfars_data::panel::dataspec::SessionClock;
use alfars_data::{
    Auction, Bar, DatasetRegistry, DirectionCaliber, Feed, FeedEvent, FeedEventKind, FeedStream,
    Gateway, MarketFeed, TradePhase, TradeTick, assemble, load_config,
};
use alfars_executor::legacy::serial_matrix::{
    ShareExchangeResolution, validate_corporate_action_visibility,
};
use alfars_executor::{Account, AccountId, DecisionId, ExecError, Order, OrderId, OrderSide};
use alfars_portfolio::{
    PortfolioError, PositionSemantics, PriceTiming, SemanticsKind, TargetPosition,
    plan_rebalance_from_snapshot,
};

fn build_synthetic_v2_share_exchange_snapshot() -> (
    tempfile::TempDir,
    alfars_data::legacy::research::ShareExchangeSnapshot,
) {
    let dir = tempfile::tempdir().expect("tempdir");
    // Synthetic staged V2 event with two revisions:
    // rev 0 announced 20240501 (visible_from 2024-05-01 16:00 UTC = 2024-05-02 00:00 CST),
    // rev 1 adds availability date on 20240506 (visible_from 2024-05-06 16:00 UTC).
    let csv = concat!(
        "event_id,predecessor,successor,ratio_mantissa,ratio_scale,ratio_denominator,",
        "announced_on,conversion_after_close,rights_from,available_from,",
        "availability_announced_on,availability_is_scheduled,source_urls,availability_source_urls\n",
        "synth_merge_2024,000562.SZ,000166.SZ,1500,3,,20240501,20240508,,20240510,",
        "20240506,false,\"[\"\"https://example.org/merge-rev0.pdf\"\"]\",",
        "\"[\"\"https://example.org/merge-rev1.pdf\"\"]\"\n"
    );
    std::fs::write(dir.path().join("events.csv"), csv).expect("write synthetic csv");

    let toml_cfg = r#"
version = 1

[env]
scope = "research"

[data]
[[data.rule_catalogs]]
name = "synthetic_wave5_exchange_v2"
root = "."
format = "alfars-cn-share-exchange-v2"
relative_path = "events.csv"
"#;
    let cfg_path = dir.path().join("catalog.toml");
    std::fs::write(&cfg_path, toml_cfg).expect("write catalog toml");

    let env = assemble(&load_config(&cfg_path).expect("load config")).expect("assemble env");
    let run_cutoff = Timestamp::from_civil_utc(2024, 6, 1, 0, 0, 0, 0).expect("run cutoff");
    let ctx = VisibilityCtx::Research(ResearchCtx::new(ResearchCutoff::Instant(run_cutoff), 1));
    let snapshot = env
        .share_exchange_snapshot("synthetic_wave5_exchange_v2", &ctx, 2 * 1024 * 1024)
        .expect("share exchange snapshot");
    (dir, snapshot)
}

#[test]
fn wave5_corporate_action_end_to_end_pit_visibility() {
    let (_guard, snapshot) = build_synthetic_v2_share_exchange_snapshot();

    // All retained revisions (rev 0 + rev 1) project into L0 CorporateActionEvent records.
    let all_events = snapshot.corporate_action_events();
    assert_eq!(all_events.len(), 2);
    assert_eq!(all_events[0].revision, 0);
    assert_eq!(all_events[0].available_from, None);
    assert_eq!(all_events[1].revision, 1);
    assert_eq!(all_events[1].supersedes_revision, Some(0));
    assert_eq!(
        all_events[1].available_from,
        Some(Date::from_civil(2024, 5, 10).unwrap())
    );

    // Before rev 0 publication (2024-05-01 16:00 UTC), nothing is visible.
    let before_rev0 = Timestamp::from_civil_utc(2024, 5, 1, 15, 59, 59, 0).unwrap();
    assert!(
        snapshot
            .corporate_action_events_at(before_rev0)
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        validate_corporate_action_visibility(&all_events[0], before_rev0),
        Err(ExecError::CutoffViolation)
    );

    // Between rev 0 and rev 1, only rev 0 is visible; rev 1 fails closed with CutoffViolation.
    let between_revs = Timestamp::from_civil_utc(2024, 5, 3, 7, 0, 0, 0).unwrap();
    let visible_mid = snapshot.corporate_action_events_at(between_revs).unwrap();
    assert_eq!(visible_mid.len(), 1);
    assert_eq!(visible_mid[0].revision, 0);
    validate_corporate_action_visibility(&visible_mid[0], between_revs).unwrap();
    assert_eq!(
        validate_corporate_action_visibility(&all_events[1], between_revs),
        Err(ExecError::CutoffViolation)
    );

    // After rev 1 publication (2024-05-06 16:00 UTC), latest visible revision is rev 1.
    let after_rev1 = Timestamp::from_civil_utc(2024, 5, 7, 7, 0, 0, 0).unwrap();
    let visible_late = snapshot.corporate_action_events_at(after_rev1).unwrap();
    assert_eq!(visible_late.len(), 1);
    assert_eq!(visible_late[0].revision, 1);
    validate_corporate_action_visibility(&visible_late[0], after_rev1).unwrap();

    // Roundtrip ShareExchangeTerms <-> CorporateActionEvent & ShareExchangeResolution bridge.
    let rev0_terms = ShareExchangeTerms::try_from(&all_events[0]).unwrap();
    let rev1_terms = ShareExchangeTerms::try_from(&all_events[1]).unwrap();
    let resolution = ShareExchangeResolution {
        terms: rev0_terms.clone(),
        release_terms: Some(rev1_terms.clone()),
        predecessor: 0,
        successor: 1,
        conversion_row: 3,
        predecessor_quantity: 1000.0,
        predecessor_scale: 1.0,
        raw_entitlement: 1500.0,
        release_row: Some(5),
        successor_quantity: Some(1500.0),
        successor_scale: Some(1.0),
    };
    let recog_ev: CorporateActionEvent = resolution.to_corporate_action_event();
    let release_ev = resolution.release_corporate_action_event().unwrap();
    assert_eq!(recog_ev.as_share_exchange(), Some(&rev0_terms));
    assert_eq!(release_ev.as_share_exchange(), Some(&rev1_terms));
    assert!(matches!(
        release_ev.kind,
        CorporateActionKind::ShareExchange(_)
    ));
}

#[test]
fn wave5_executor_account_to_tiered_snapshot_and_portfolio_rebalance_loop() {
    let acct_id = AccountId(42);
    let inst_a = InstrumentId::new(1001);
    let inst_b = InstrumentId::new(1002);
    let inst_c = InstrumentId::new(1003);

    let today = Date::from_civil(2024, 5, 6).unwrap();
    let tomorrow = Date::from_civil(2024, 5, 7).unwrap();
    let as_of = Timestamp::from_civil_utc(2024, 5, 6, 2, 0, 0, 0).unwrap(); // 10:00 CST

    let account = Account::new(acct_id);
    account.seed_cash(50_000.0);
    {
        let mut st = account.state.lock().unwrap();
        st.at = as_of;
        st.version = 3;
        // 10_000 frozen cash -> only 40_000 cash_available!
        st.cash.frozen_cash = 10_000.0;
        // inst_a: 500 settled = 200 settled today (sellable) + 300 bought today (T+1 settles tomorrow)
        // inst_b: 400 settled & unlocked today (sellable)
        st.positions.net_positions = vec![(inst_a, 500.0), (inst_b, 400.0)];
        st.positions.lots = vec![
            PositionLot {
                lot_id: 1,
                instrument: inst_a,
                qty: 200.0,
                avg_cost: 20.0,
                opened_at: Timestamp::from_civil_utc(2024, 5, 3, 2, 0, 0, 0).unwrap(),
                settle_date: Some(today),
                lock_status: LockStatus::Unlocked,
                source: LotSource::Trade,
            },
            PositionLot {
                lot_id: 2,
                instrument: inst_a,
                qty: 300.0,
                avg_cost: 20.5,
                opened_at: as_of,
                settle_date: Some(tomorrow),
                lock_status: LockStatus::Unlocked,
                source: LotSource::Trade,
            },
            PositionLot {
                lot_id: 3,
                instrument: inst_b,
                qty: 400.0,
                avg_cost: 10.0,
                opened_at: Timestamp::from_civil_utc(2024, 5, 3, 2, 0, 0, 0).unwrap(),
                settle_date: Some(today),
                lock_status: LockStatus::Unlocked,
                source: LotSource::Trade,
            },
        ];
    }

    // Active in-flight orders:
    // - Pending sell of 50 on inst_a => remaining_sellable_qty = 200 - 50 = 150, effective = 450
    // - Pending buy of 100 on inst_c => effective = 100
    // - Filled order on inst_b => ignored
    let make_order = |id, inst, side, qty, status| {
        let mut o = Order::new(OrderInit {
            id: OrderId(id),
            account: acct_id,
            instrument: inst,
            side,
            effect: PositionEffect::Open,
            position_basis: None,
            qty,
            order_type: OrderType::Limit,
            time_in_force: TimeInForce::Day,
            delivery_month_rule: None,
            expiry_rule: None,
            overnight_disposition: OvernightDisposition::Cancel,
            approval: None,
            leg_group: None,
            decision_id: DecisionId(7),
        });
        o.status = status;
        o
    };
    let in_flight = vec![
        make_order(1, inst_a, OrderSide::Sell, 50.0, OrderStatus::Submitted),
        make_order(
            2,
            inst_c,
            OrderSide::Buy,
            100.0,
            OrderStatus::PartiallyFilled,
        ),
        make_order(3, inst_b, OrderSide::Sell, 999.0, OrderStatus::Filled),
    ];

    // Cross-crate bridge: executor Account -> L0 TieredAccountSnapshot -> portfolio planner
    let tiered = account.to_tiered_snapshot(as_of, &in_flight).unwrap();
    assert_eq!(tiered.cash_available, 40_000.0);
    assert_eq!(tiered.cash_reserved, 10_000.0);
    assert_eq!(tiered.remaining_sellable_qty(inst_a), 150.0);
    assert_eq!(tiered.net_effective_qty(inst_a), 450.0);
    assert_eq!(tiered.net_effective_qty(inst_c), 100.0);

    // Also verify zero-in-flight convenience wrapper.
    let flat_snap = account.to_account_snapshot(as_of).unwrap();
    assert_eq!(flat_snap.remaining_sellable_qty(inst_a), 200.0);
    assert_eq!(flat_snap.net_effective_qty(inst_c), 0.0);

    let sem = PositionSemantics {
        kind: SemanticsKind::Shares,
        price_timing: PriceTiming::PrevClose,
    };
    let targets = vec![
        // Want to reduce inst_a from effective 450 -> 100 (raw -350), T+1 caps to -150!
        TargetPosition::new(inst_a, 100.0, sem.clone(), as_of, 100.0 * 20.0),
        // Liquidate inst_b completely to 0 (needs price map!).
        TargetPosition::new(inst_b, 0.0, sem.clone(), as_of, 0.0),
        // Buy inst_c from effective 100 -> 500 (delta = +400 @ 50 = 20_000 <= cash_available + proceeds).
        TargetPosition::new(inst_c, 500.0, sem, as_of, 500.0 * 50.0),
    ];
    let prices = BTreeMap::from([(inst_a, 20.0), (inst_b, 10.0), (inst_c, 50.0)]);

    let (deltas, plan) =
        plan_rebalance_from_snapshot(&targets, &tiered, Some(&prices), true).unwrap();
    assert_eq!(deltas.len(), 3);

    // inst_a capped by T+1
    assert_eq!(deltas[0].instrument, inst_a);
    assert_eq!(deltas[0].raw_delta, -350.0);
    assert_eq!(deltas[0].executable_delta, -150.0);
    assert!(deltas[0].sell_capped_by_t1);
    assert_eq!(deltas[0].estimated_notional, -3000.0);

    // inst_b full liquidation to 0
    assert_eq!(deltas[1].instrument, inst_b);
    assert_eq!(deltas[1].executable_delta, -400.0);
    assert!(!deltas[1].sell_capped_by_t1);
    assert_eq!(deltas[1].estimated_notional, -4000.0);

    // inst_c pending-buy netted (+400 instead of +500)
    assert_eq!(deltas[2].instrument, inst_c);
    assert_eq!(deltas[2].effective_qty, 100.0);
    assert_eq!(deltas[2].executable_delta, 400.0);
    assert_eq!(deltas[2].estimated_notional, 20_000.0);

    assert_eq!(plan.sequence.len(), 3);
    assert_eq!(plan.sequence[0].side, OrderSide::Sell);
    assert_eq!(plan.sequence[0].quantity, 150.0);
    assert_eq!(plan.sequence[1].side, OrderSide::Sell);
    assert_eq!(plan.sequence[1].quantity, 400.0);
    assert_eq!(plan.sequence[2].side, OrderSide::Buy);
    assert_eq!(plan.sequence[2].quantity, 400.0);
    // Sell proceeds = 3_000 + 4_000 = 7_000
    assert_eq!(plan.cash_chain[0].amount, 7000.0);

    // Attempting to spend frozen cash (cash_reserved = 10_000) must fail with BudgetMismatch.
    let over_budget = vec![TargetPosition::new(
        inst_c,
        1000.0,
        PositionSemantics {
            kind: SemanticsKind::Shares,
            price_timing: PriceTiming::PrevClose,
        },
        as_of,
        1000.0 * 50.0, // delta 900 * 50 = 45_000 > cash_available 40_000
    )];
    assert!(matches!(
        plan_rebalance_from_snapshot(&over_budget, &tiered, Some(&prices), true),
        Err(PortfolioError::BudgetMismatch { .. })
    ));
}

#[test]
fn wave5_market_feed_drain_admitted_and_field_arrival_session_gating() {
    let day = Date::from_civil(2024, 5, 6).unwrap();
    let td = TradingDate::from_days(day.days() as u64);
    let inst = InstrumentId::new(1);
    let src = SourceId(1);
    let ds = DatasetHandle::new(1);

    let feed = Feed::new(&DatasetRegistry::new(), &Gateway::new())
        .with_session_clock(SessionClock::CnEquity);
    let port: &dyn MarketFeed = &feed;
    let clock = port.session_clock().expect("session clock attached");
    let session = clock.session_window(day).expect("CN equity session window");
    assert_eq!(
        session.open(),
        Timestamp::from_civil_utc(2024, 5, 6, 1, 30, 0, 0).unwrap()
    );
    assert_eq!(
        session.close(),
        Timestamp::from_civil_utc(2024, 5, 6, 7, 0, 0, 0).unwrap()
    );

    // Build chronological synthetic feed events spanning PreOpen -> Intraday -> PostClose.
    let t_auction = Timestamp::from_civil_utc(2024, 5, 6, 1, 25, 0, 0).unwrap(); // 09:25 CST
    let t_trade = Timestamp::from_civil_utc(2024, 5, 6, 2, 0, 0, 0).unwrap(); // 10:00 CST
    let t_after = Timestamp::from_civil_utc(2024, 5, 6, 7, 5, 0, 0).unwrap(); // 15:05 CST

    let ev_auction = FeedEvent::Auction {
        auction: Auction {
            instrument: inst,
            indicative_price: 10.0,
            matched_volume: 1000.0,
            unmatched_volume: 0.0,
            at: t_auction,
        },
        source: src,
        mark: None,
    };
    let ev_trade = FeedEvent::Trade {
        tick: TradeTick {
            instrument: inst,
            price: 10.2,
            volume: 500.0,
            at: t_trade,
            direction: DirectionCaliber(1),
            bust: false,
        },
        source: src,
        mark: None,
    };
    let ev_post_bar = FeedEvent::Bar {
        bar: Bar {
            instrument: inst,
            open: 10.0,
            high: 10.5,
            low: 9.9,
            close: 10.4,
            volume: 10_000.0,
            amount: 102_000.0,
            open_at: session.open(),
            close_at: t_after,
            components: vec![TradePhase::Continuous, TradePhase::AfterHours],
            closed: true,
            mark: None,
        },
        source: src,
        mark: None,
    };

    assert_eq!(ev_auction.kind(), FeedEventKind::Auction);
    assert_eq!(ev_auction.field_arrival(), FieldArrival::PreOpen);
    assert_eq!(ev_trade.kind(), FeedEventKind::Trade);
    assert_eq!(ev_trade.field_arrival(), FieldArrival::Intraday);
    assert_eq!(ev_post_bar.kind(), FeedEventKind::Bar);
    assert_eq!(ev_post_bar.field_arrival(), FieldArrival::PostClose);

    // Push into Feed.events and replay through the MarketFeed trait under Prod to get a full stream,
    // then progressively drain it with a monotonically advancing PseudoProdCtx watermark.
    {
        let mut events = feed.events.write().unwrap();
        events.push((ds, ev_auction.clone()));
        events.push((ds, ev_trade.clone()));
        events.push((ds, ev_post_bar.clone()));
    }
    let window = DateRange::new(day, day).unwrap();
    let stream: FeedStream = port
        .replay(
            &VisibilityCtx::Prod(alfars_core::time::ProdCtx),
            &ds,
            window,
        )
        .unwrap();
    assert_eq!(stream.len(), 3);
    assert!(!stream.is_empty());

    // Step 1: watermark at 09:26 CST (01:26 UTC) -> only PreOpen auction admitted!
    let mut pp =
        PseudoProdCtx::starting_at(Timestamp::from_civil_utc(2024, 5, 6, 1, 26, 0, 0).unwrap());
    let ctx1 = VisibilityCtx::PseudoProd(pp);
    let batch1 = stream.drain_admitted(&ctx1);
    assert_eq!(batch1, vec![ev_auction.clone()]);
    assert_eq!(stream.len(), 2);
    assert!(ctx1.admits_field_in_session(
        td,
        ev_auction.field_arrival(),
        session,
        Some(ev_auction.timestamp()),
    ));
    assert!(!ctx1.admits_field_in_session(
        td,
        ev_trade.field_arrival(),
        session,
        Some(ev_trade.timestamp()),
    ));
    assert!(!ctx1.admits_field_in_session(td, FieldArrival::PostClose, session, None));

    // Step 2: advance watermark to 10:30 CST (02:30 UTC) -> Intraday trade admitted, PostClose still queued!
    pp.advance(Timestamp::from_civil_utc(2024, 5, 6, 2, 30, 0, 0).unwrap())
        .unwrap();
    let ctx2 = VisibilityCtx::PseudoProd(pp);
    let batch2 = stream.drain_admitted(&ctx2);
    assert_eq!(batch2, vec![ev_trade.clone()]);
    assert_eq!(stream.len(), 1);
    assert!(ctx2.admits_field_in_session(
        td,
        ev_trade.field_arrival(),
        session,
        Some(ev_trade.timestamp()),
    ));
    assert!(!ctx2.admits_field_in_session(
        td,
        ev_post_bar.field_arrival(),
        session,
        Some(ev_post_bar.timestamp()),
    ));

    // Step 3: advance watermark to 15:10 CST (07:10 UTC) -> PostClose bar admitted, stream empty!
    pp.advance(Timestamp::from_civil_utc(2024, 5, 6, 7, 10, 0, 0).unwrap())
        .unwrap();
    let ctx3 = VisibilityCtx::PseudoProd(pp);
    let batch3 = stream.drain_admitted(&ctx3);
    assert_eq!(batch3, vec![ev_post_bar.clone()]);
    assert!(stream.is_empty());
    assert!(ctx3.admits_field_in_session(
        td,
        ev_post_bar.field_arrival(),
        session,
        Some(ev_post_bar.timestamp()),
    ));
}

#[test]
fn wave5_session_clock_windows_all_variants() {
    let d = Date::from_civil(2024, 5, 6).unwrap();

    let eq = SessionClock::CnEquity.session_window(d).unwrap();
    assert_eq!(
        eq.open(),
        Timestamp::from_civil_utc(2024, 5, 6, 1, 30, 0, 0).unwrap()
    );
    assert_eq!(
        eq.close(),
        Timestamp::from_civil_utc(2024, 5, 6, 7, 0, 0, 0).unwrap()
    );

    let fut = SessionClock::CnFutures.session_window(d).unwrap();
    assert_eq!(
        fut.open(),
        Timestamp::from_civil_utc(2024, 5, 5, 12, 0, 0, 0).unwrap()
    );
    assert_eq!(
        fut.close(),
        Timestamp::from_civil_utc(2024, 5, 6, 7, 0, 0, 0).unwrap()
    );

    let utc = SessionClock::Utc24x7.session_window(d).unwrap();
    assert_eq!(
        utc.open(),
        Timestamp::from_civil_utc(2024, 5, 6, 0, 0, 0, 0).unwrap()
    );
    assert_eq!(
        utc.close(),
        Timestamp::from_civil_utc(2024, 5, 6, 23, 59, 59, 999_999).unwrap()
    );

    let custom = SessionClock::Custom {
        sessions: vec![(20 * 3600, 23 * 3600 + 59 * 60), (0, 2 * 3600)],
        night_rollover_sec: Some(20 * 3600),
    }
    .session_window(d)
    .unwrap();
    assert_eq!(
        custom.open(),
        Timestamp::from_civil_utc(2024, 5, 5, 20, 0, 0, 0).unwrap()
    );
    assert_eq!(
        custom.close(),
        Timestamp::from_civil_utc(2024, 5, 6, 2, 0, 0, 0).unwrap()
    );

    let empty = SessionClock::Custom {
        sessions: vec![],
        night_rollover_sec: None,
    };
    assert!(empty.session_window(d).is_none());
}
