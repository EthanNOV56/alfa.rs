//! Clean offline synthetic pure-Rust L0 -> L1 -> L2 -> L3 end-to-end integration test.
//!
//! Exercises strictly clean core APIs through the `alfars::*` workspace facade with zero
//! legacy imports and zero external disk fixtures. All market prices and signals below are
//! explicitly synthetic deterministic fixtures for architectural and numerical-determinism
//! verification (not live market evidence).

use alfars::audit::{AuditEngine, AuditQuery, SignerHandle};
use alfars::book::{SignalAllocation, SignalMatrixView, signal_to_weights};
use alfars::contracts::domain_ids::audit::ArchiveId;
use alfars::contracts::market::missing::MissingReason;
use alfars::core::codec::canonical_json::canonical_json_to_vec;
use alfars::core::ids::{InstrumentId, StorageHandle};
use alfars::core::time::{Date, DateRange, Frequency, FrozenClock, Timestamp, TradingDate};
use alfars::diag::{TRADING_DAYS_PER_YEAR, compute_backtest_report};
use alfars::executor::{NavMode, T1CostDecl, t1_nav_flat_core};
use alfars::expr::{OperatorRegistry, ValueType, parse_checked_expression};
use alfars::finmath::bs_call_scalar;
use alfars::lab::{
    AlfarsLab, ErrorDisposition, GateKind, GateRequest, IncidentProtocol, ReleasePlan, RollbackPlan,
};
use alfars::persistence::{Checkpoint, CheckpointStore, PersistenceStore};
use alfars::portfolio::{LotRoundingPolicy, OrderIntentInput, plan_order_intent};
use alfars::risk::{MaskedCovarianceEstimate, MaskedCovarianceMethod, estimate_masked_covariance};

#[derive(Debug, PartialEq)]
struct SyntheticPipelineRun {
    option_price: f64,
    cov_diag: Vec<f64>,
    weights: Vec<f64>,
    planned_qty: f64,
    nav: Vec<f64>,
    ret: Vec<f64>,
    sharpe: f64,
    max_drawdown: f64,
    canonical_digest_len: usize,
    audit_events: usize,
}

fn run_synthetic_l0_to_l3_pipeline() -> SyntheticPipelineRun {
    // -----------------------------------------------------------------------
    // L0: Core time/ids/codec, Contracts, Standalone Finmath (synthetic inputs)
    // -----------------------------------------------------------------------
    let dates: Vec<TradingDate> = (0_u32..8)
        .map(|offset| {
            let civil = Date::from_civil(2024, 1, 2 + offset as u8).expect("valid synthetic date");
            TradingDate::from_days(u64::from(civil.days()))
        })
        .collect();
    let window = DateRange::new(
        Date::from_civil(2024, 1, 2).expect("window start"),
        Date::from_civil(2024, 1, 9).expect("window end"),
    )
    .expect("valid date range");
    let instruments = [
        InstrumentId::new(101),
        InstrumentId::new(102),
        InstrumentId::new(103),
    ];
    assert_eq!(instruments.len(), 3);
    let _contract_missing = MissingReason::NotInUniverse;

    let option_price = bs_call_scalar(100.0, 100.0, 0.5, 0.20, 0.03, 0.0);
    assert!(option_price.is_finite() && option_price > 5.0 && option_price < 10.0);

    // -----------------------------------------------------------------------
    // L1: In-memory Persistence checkpoint roundtrip
    // -----------------------------------------------------------------------
    let store = PersistenceStore::new(StorageHandle::new(1), "synthetic-e2e".into());
    let ck_store = CheckpointStore::new(&store);
    let ck_key = Checkpoint::new("synthetic.e2e.v1");
    let canonical_dates = canonical_json_to_vec(&dates).expect("canonical json dates");
    ck_store
        .save(&ck_key, &canonical_dates)
        .expect("checkpoint save");
    let reloaded = ck_store.load(&ck_key).expect("checkpoint load");
    assert_eq!(reloaded, canonical_dates);

    // -----------------------------------------------------------------------
    // L2: Expr -> Risk -> Book -> Portfolio -> Executor -> Diag (synthetic)
    // -----------------------------------------------------------------------
    let registry = OperatorRegistry::platform();
    let checked = parse_checked_expression("ts_mean(1d:close, 5) / 1d:close - 1.0", &registry)
        .expect("synthetic expression checks");
    assert_eq!(checked.root_frequency(), Frequency::D1);
    assert_eq!(checked.root_type(), ValueType::Scalar);

    // Synthetic 8-day x 3-asset close prices & daily returns
    let n_dates = dates.len();
    let n_assets = 3_usize;
    let closes: Vec<f64> = vec![
        10.0, 20.0, 30.0, // t=0
        10.2, 19.8, 30.3, // t=1
        10.5, 20.1, 30.0, // t=2
        10.4, 20.5, 30.6, // t=3
        10.9, 20.4, 31.2, // t=4
        11.1, 20.9, 31.0, // t=5
        11.4, 21.0, 31.8, // t=6
        11.6, 21.5, 32.1, // t=7
    ];
    let mut returns = vec![0.0_f64; n_dates * n_assets];
    for t in 1..n_dates {
        for i in 0..n_assets {
            let prev = closes[(t - 1) * n_assets + i];
            let cur = closes[t * n_assets + i];
            returns[t * n_assets + i] = cur / prev - 1.0;
        }
    }

    let cov_est = estimate_masked_covariance(
        MaskedCovarianceMethod::LedoitWolf,
        &returns,
        n_assets,
        1..n_dates,
        &[0, 1, 2],
        4,
    )
    .expect("masked Ledoit-Wolf covariance");
    let cov_diag = match cov_est {
        MaskedCovarianceEstimate::Dense(mat) => {
            assert_eq!(mat.len(), n_assets * n_assets);
            (0..n_assets)
                .map(|i| mat[i * n_assets + i])
                .collect::<Vec<_>>()
        }
        other => panic!("expected Dense covariance, got {other:?}"),
    };
    assert!(cov_diag.iter().all(|v| v.is_finite() && *v > 0.0));

    // Synthetic cross-sectional alpha signal -> 1-session-lagged Top-2 equal-weight book
    let signals: Vec<f64> = vec![
        0.9, 0.2, 0.5, // t=0
        0.8, 0.3, 0.6, // t=1
        0.4, 0.9, 0.7, // t=2
        0.5, 0.8, 0.2, // t=3
        0.9, 0.4, 0.7, // t=4
        0.7, 0.6, 0.9, // t=5
        0.8, 0.5, 0.9, // t=6
        0.6, 0.9, 0.4, // t=7
    ];
    let valid_mask = vec![true; n_dates * n_assets];
    let symbols = vec![
        "SYN001".to_string(),
        "SYN002".to_string(),
        "SYN003".to_string(),
    ];
    let signal_view = SignalMatrixView {
        dates: &dates,
        values: &signals,
        valid_mask: &valid_mask,
        symbols: &symbols,
    };
    let alloc = SignalAllocation {
        top_k: Some(2),
        top_hold: None,
        rebalance_every: 1,
        warmup: 1,
        min_score: None,
        fallback: None,
    };
    let book_weights =
        signal_to_weights(&signal_view, &alloc, Some((&closes, &closes))).expect("book weights");
    assert_eq!(book_weights.weights.len(), n_dates * n_assets);
    // Warmup row 0 is strictly 0.0 (1-session execution lag)
    assert!(book_weights.weights[..n_assets].iter().all(|&w| w == 0.0));

    // Portfolio parent order intent on day 1 for asset 0
    let target_weight = book_weights.weights[n_assets];
    let intent = plan_order_intent(&OrderIntentInput {
        reference_price: closes[n_assets],
        contract_multiplier: 1.0,
        current_shares: 0.0,
        target_value: target_weight * 100_000.0,
        cap_value: None,
        can_buy: true,
        can_sell: true,
        allow_short: false,
        lot_size: Some(100.0),
        lot_rounding: LotRoundingPolicy::Floor,
        min_trade_notional: 100.0,
    })
    .expect("plan order intent")
    .expect("non-empty buy intent");
    assert!(intent.quantity > 0.0 && (intent.quantity % 100.0).abs() < 1e-12);

    // Executor T+1 flat NAV kernel
    let cost = T1CostDecl {
        buy_fee: 0.0002,
        sell_fee: 0.0007,
        buy_slippage: 0.0005,
        sell_slippage: 0.0005,
    };
    let t1 = t1_nav_flat_core(
        &book_weights.weights,
        &closes,
        &closes,
        n_dates,
        n_assets,
        &cost,
        1_000_000.0,
        NavMode::Compound,
        None,
        None,
    )
    .expect("t1 nav flat core");
    assert_eq!(t1.nav.len(), n_dates + 1);
    assert_eq!(t1.ret.len(), n_dates);
    assert!(t1.nav.iter().all(|v| v.is_finite() && *v > 0.0));

    // Diag ex-post backtest report
    let weight_rows: Vec<Vec<f64>> = book_weights
        .weights
        .chunks(n_assets)
        .map(|row| row.to_vec())
        .collect();
    let report = compute_backtest_report(
        &t1.nav[1..],
        &t1.ret,
        &weight_rows,
        TRADING_DAYS_PER_YEAR,
        false,
        &dates,
    );
    assert_eq!(report.dates.len(), n_dates);
    assert!(report.sharpe_ratio.is_finite());
    assert!(report.max_drawdown.is_finite());

    // -----------------------------------------------------------------------
    // L3: AuditEngine + AlfarsLab operational governance lifecycle
    // -----------------------------------------------------------------------
    let clock = Box::new(FrozenClock::new(Timestamp::from_micros(
        1_704_153_600_000_000,
    )));
    let audit = AuditEngine::new(clock.as_ref(), SignerHandle::new(), StorageHandle::new(1));
    let mut lab = AlfarsLab::new(clock, store, audit);

    let wd = lab.watchdog();
    assert!(wd.self_ok, "fresh in-memory lab watchdog must pass");

    let gate = lab.gate(&GateRequest {
        kind: GateKind::PreFlight,
        inputs: vec!["synthetic-e2e".into()],
    });
    assert!(!gate.checks.is_empty());

    let deployed = lab
        .deploy(&ReleasePlan {
            release_id: "rel-synth-01".into(),
            version: "0.5.0-synth".into(),
            config_version: "cfg-1".into(),
            target: "shadow".into(),
            shadow: true,
            takeover_steps: Vec::new(),
            window,
            rollback: RollbackPlan {
                trigger: "manual".into(),
                steps: vec!["halt".into()],
                compatibility: "v1".into(),
            },
            approval: None,
        })
        .expect("deploy synthetic release");
    assert_eq!(deployed.release_id, "rel-synth-01");

    let rolled = lab
        .rollback("rel-synth-01")
        .expect("rollback synthetic release");
    assert_eq!(rolled.version, "rollback");

    let archive_id = lab
        .incident(&IncidentProtocol {
            protocol_id: "inc-synth-01".into(),
            trigger: "synthetic-drill".into(),
            disposition: ErrorDisposition::Degrade,
            steps: vec!["log".into()],
            audit_id: ArchiveId::new(0),
        })
        .expect("record synthetic incident");
    assert!(archive_id.as_u64() > 0);

    let telemetry = lab.telemetry(lab.clock_now());
    assert!(telemetry.len() >= 2, "deploy + rollback emit telemetry");
    let audit_result = lab.audit_engine().query(&AuditQuery::default());
    assert!(audit_result.total >= 3);

    SyntheticPipelineRun {
        option_price,
        cov_diag,
        weights: book_weights.weights,
        planned_qty: intent.quantity,
        nav: t1.nav,
        ret: t1.ret,
        sharpe: report.sharpe_ratio,
        max_drawdown: report.max_drawdown,
        canonical_digest_len: canonical_dates.len(),
        audit_events: audit_result.total,
    }
}

#[test]
fn e2e_synthetic_l0_to_l3_facade_pipeline_is_bit_deterministic() {
    let run1 = run_synthetic_l0_to_l3_pipeline();
    let run2 = run_synthetic_l0_to_l3_pipeline();
    assert_eq!(
        run1, run2,
        "double-run over identical synthetic fixtures must be bit-identical"
    );
}
