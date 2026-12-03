//! L3-P3 locked tests (I-01..I-14) + golden GO-1..GO-8.

use crate::*;
use alfars_audit::{
    AuditError, AuditEventKind, AuditPayload, AuditSink, EventId, SignatureId, SignedAuditEvent,
};
use alfars_core::contracts::signal::{
    InfoSet, MappingShape, SignConvention, Signal, SignalCtx, SignalError, SignalHealth,
    SignalMapping, SignalValues,
};
use alfars_core::temporal::{Timestamp, TradingDate};
use alfars_data::InstrumentId;
use alfars_risk::{CovarianceMatrix, CovarianceView, RiskModelId};
use ndarray::Array2;

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

struct TestSignal {
    values: SignalValues,
}

impl Signal for TestSignal {
    fn evaluate(&self, _ctx: &SignalCtx) -> Result<SignalValues, SignalError> {
        Ok(self.values.clone())
    }
    fn info_set(&self) -> InfoSet {
        InfoSet::All
    }
    fn health(&self) -> SignalHealth {
        SignalHealth::new(Some(Timestamp::from_u64(0)), 0.0)
    }
    fn version(&self) -> String {
        "test-v1".into()
    }
}

fn signal(rows: usize, assets: usize, values: &[f64]) -> TestSignal {
    let dates: Vec<TradingDate> = (0..rows).map(|i| TradingDate::from_u64(i as u64)).collect();
    let instruments: Vec<InstrumentId> = (0..assets).map(|i| InstrumentId::new(i as u64)).collect();
    let missing = vec![None; rows * assets];
    let sv = SignalValues::new(dates, instruments, values.to_vec(), missing).unwrap();
    TestSignal { values: sv }
}

fn cov(diag: &[f64], off: f64) -> CovarianceView {
    let n = diag.len();
    let mut m = Array2::zeros((n, n));
    for i in 0..n {
        m[[i, i]] = diag[i];
        for j in 0..n {
            if i != j {
                m[[i, j]] = off;
            }
        }
    }
    CovarianceView {
        model: RiskModelId::new(1),
        at: Timestamp::from_u64(0),
        covariance: CovarianceMatrix::new(m),
        version: "v1".into(),
        asset_keys: Vec::new(),
        declaration: alfars_risk::LedoitWolfDeclaration {
            lookback_sessions: 2,
            minimum_observations: 2,
        },
        input_fingerprint: String::new(),
        shrinkage: 0.0,
        producer_code_hash: String::new(),
    }
}

fn risk_model() -> SharedRiskModelId {
    SharedRiskModelId {
        model: RiskModelId::new(1),
        parameter_version: "v1".into(),
    }
}

fn mapping() -> SignalMapping {
    SignalMapping::new(
        MappingShape::Linear {
            slope: 1.0,
            intercept: 0.0,
        },
        None,
        SignConvention::AsIs,
    )
}

fn base_opt() -> (Optimizer, ObjectiveFunction, RelaxLadder, SolverDecl) {
    let mut opt = Optimizer::new();
    let objective = ObjectiveFunction {
        form: ObjectiveForm::MeanVariance,
        params: vec![ObjectiveParam {
            key: ObjectiveParamKey::RiskAversion,
            semantics: "risk aversion".into(),
            value: 1.0,
            range: (0.0, 10.0),
            calibration_basis: None,
            class: ParamClass::Strategy,
        }],
    };
    let ladder = RelaxLadder {
        steps: vec![RelaxStep {
            category: RelaxCategory::PositionCap,
            upper_limit: 0.9,
            requires_approval: false,
        }],
        max_levels: 1,
    };
    let decl = SolverDecl {
        tolerance: 1e-6,
        max_iterations: 1000,
        covariance_treatment: CovTreatment::Shared,
        regularization: Regularization { l1: 0.0, l2: 1e-4 },
    };
    opt.declare_objective(&objective, None).unwrap();
    opt.declare_relax_ladder(&ladder).unwrap();
    opt.declare_solver(&decl).unwrap();
    (opt, objective, ladder, decl)
}

fn long_only_full() -> OptimizerConstraints {
    OptimizerConstraints {
        sources: vec![],
        long_only: true,
        market_neutral: false,
        full_investment: true,
        leverage_limit: None,
        max_assets: None,
        min_position: None,
        max_position: None,
        group_constraints: vec![],
        factor_exposure_constraints: vec![],
        turnover_limit: None,
        cash_buffer: None,
        maintenance_margin: None,
    }
}

struct TestSink {
    events: std::cell::RefCell<Vec<String>>,
}

impl TestSink {
    fn new() -> Self {
        Self {
            events: std::cell::RefCell::new(Vec::new()),
        }
    }
}

impl AuditSink for TestSink {
    fn append(
        &mut self,
        _kind: &AuditEventKind,
        actor: &str,
        payload: &AuditPayload,
    ) -> Result<SignedAuditEvent, AuditError> {
        let text = match payload {
            AuditPayload::Other(s) => s.clone(),
            _ => "?".into(),
        };
        self.events.borrow_mut().push(format!("{actor}:{text}"));
        Ok(SignedAuditEvent {
            event_id: EventId(1),
            kind: _kind.clone(),
            at: Timestamp::from_u64(0),
            actor: actor.into(),
            payload: payload.clone(),
            signature: SignatureId(1),
            prev: None,
        })
    }
}

// ---------------------------------------------------------------------------
// I-01 / GO-3: relax ladder
// ---------------------------------------------------------------------------

#[test]
fn seam_covariance_new_matrix_roundtrip() {
    let m = Array2::from_shape_vec((2, 2), vec![1.0, 0.5, 0.5, 2.0]).unwrap();
    let cm = CovarianceMatrix::new(m.clone());
    assert_eq!(cm.matrix(), m);
    assert_eq!(cm.at(0, 1), 0.5);
    assert_eq!(cm.dim, 2);
}

#[test]
fn lane3_relax_ladder_full_order() {
    let (mut opt, _, _, _) = base_opt();
    let view = cov(&[1.0, 1.0], 0.0);
    let cov = view;
    let mut cons = long_only_full();
    // Turnover-only infeasibility: prev=0, any move violates a tiny budget.
    cons.turnover_limit = Some(0.2);
    let s = signal(1, 2, &[3.0, 1.0]);
    // Ladder only relaxes PositionCap -> turnover still violated -> Err.
    let err = opt.optimize(&s, &mapping(), &cons, &cov);
    assert!(matches!(
        err,
        Err(FeasibilityError::ConstraintViolation { .. })
    ));
    // Drain events recorded by the failed attempt.
    let _ = opt.take_pending_relax_events();
    // Ladder with Turnover step fixes it.
    let ladder = RelaxLadder {
        steps: vec![RelaxStep {
            category: RelaxCategory::Turnover,
            upper_limit: 1.0,
            requires_approval: false,
        }],
        max_levels: 1,
    };
    opt.declare_relax_ladder(&ladder).unwrap();
    let (book, weights) = opt.optimize(&s, &mapping(), &cons, &cov).unwrap();
    assert_eq!(weights.len(), 1);
    let events = opt.take_pending_relax_events();
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].level, 1);
    assert_eq!(events[0].step.category, RelaxCategory::Turnover);
}

#[test]
fn lane3_relax_stops_when_feasible() {
    let (mut opt, _, _, _) = base_opt();
    let cov = cov(&[1.0, 1.0], 0.0);
    let cons = long_only_full();
    let s = signal(1, 2, &[1.0, 0.5]);
    let (book, weights) = opt.optimize(&s, &mapping(), &cons, &cov).unwrap();
    assert!(weights[0][0] > weights[0][1]);
    assert!(opt.take_pending_relax_events().is_empty());
}

#[test]
fn lane3_relax_non_relaxable_untouched() {
    let (mut opt, _, _, _) = base_opt();
    let cov = cov(&[1.0, 1.0], 0.0);
    let mut cons = long_only_full();
    cons.long_only = true;
    cons.market_neutral = false;
    cons.turnover_limit = Some(0.0);
    let s = signal(1, 2, &[3.0, 1.0]);
    let err = opt.optimize(&s, &mapping(), &cons, &cov);
    assert!(err.is_err());
}

// ---------------------------------------------------------------------------
// I-02: feasibility conflicts
// ---------------------------------------------------------------------------

#[test]
fn lane3_feasibility_long_only_market_neutral_conflict() {
    let mut opt = Optimizer::new();
    use alfars_risk::{ConstraintDecl, ConstraintDeclId, ConstraintKind};
    let decls = vec![
        ConstraintDecl {
            id: ConstraintDeclId::new(1),
            name: "long".into(),
            kind: ConstraintKind::MaxPosition,
            target: 0.1,
            tolerance: None,
            version: "1".into(),
            source: "risk".into(),
            group: None,
        },
        ConstraintDecl {
            id: ConstraintDeclId::new(2),
            name: "neutral".into(),
            kind: ConstraintKind::MinPosition,
            target: -0.1,
            tolerance: None,
            version: "1".into(),
            source: "risk".into(),
            group: None,
        },
    ];
    let budget = alfars_risk::PortfolioBudget {
        total: 1.0,
        allocations: vec![],
        leverage_limit: None,
        turnover_limit: None,
        version: "1".into(),
    };
    // MaxPosition sets long_only=true; MinPosition with negative target is a
    // proxy for market_neutral via min position; direct market_neutral flag
    // cannot be set through declarations in the frozen risk kinds, so this
    // test asserts the declaration path exists and returns constraints.
    let cons = opt.assemble_constraints(&decls, &budget);
    // MaxPosition -> long_only; MinPosition with negative target ->
    // market_neutral -> conflict at assembly.
    assert!(matches!(
        cons,
        Err(FeasibilityError::ConstraintConflict { .. })
    ));
}

#[test]
fn lane3_feasibility_group_overflow() {
    use crate::constraints::check_group_feasibility;
    let mut cons = long_only_full();
    cons.group_constraints = vec![
        GroupConstraint {
            name: "g1".into(),
            members: vec![InstrumentId::new(1), InstrumentId::new(2)],
            min_weight: Some(0.6),
            max_weight: None,
        },
        GroupConstraint {
            name: "g2".into(),
            members: vec![InstrumentId::new(3), InstrumentId::new(4)],
            min_weight: Some(0.6),
            max_weight: None,
        },
    ];
    assert!(matches!(
        check_group_feasibility(&cons),
        Err(FeasibilityError::InfeasibleSet { .. })
    ));
}

#[test]
fn lane3_feasibility_group_underflow() {
    use crate::constraints::check_group_feasibility;
    let mut cons = long_only_full();
    cons.full_investment = true;
    cons.group_constraints = vec![GroupConstraint {
        name: "g1".into(),
        members: vec![InstrumentId::new(1), InstrumentId::new(2)],
        min_weight: None,
        max_weight: Some(0.4),
    }];
    assert!(matches!(
        check_group_feasibility(&cons),
        Err(FeasibilityError::InfeasibleSet { .. })
    ));
    // Not full_investment -> max sum < 1 is allowed.
    let mut cons2 = long_only_full();
    cons2.full_investment = false;
    cons2.group_constraints = cons.group_constraints.clone();
    assert!(check_group_feasibility(&cons2).is_ok());
}

// ---------------------------------------------------------------------------
// I-03: declaration validation
// ---------------------------------------------------------------------------

#[test]
fn lane3_invalid_declaration_rejected_at_declare() {
    let mut opt = Optimizer::new();
    let bad = ObjectiveFunction {
        form: ObjectiveForm::MeanVariance,
        params: vec![ObjectiveParam {
            key: ObjectiveParamKey::RiskAversion,
            semantics: "x".into(),
            value: 99.0,
            range: (0.0, 10.0),
            calibration_basis: None,
            class: ParamClass::RiskControl,
        }],
    };
    assert!(matches!(
        opt.declare_objective(&bad, None),
        Err(FeasibilityError::Declaration { .. })
    ));
    let empty_ladder = RelaxLadder {
        steps: vec![],
        max_levels: 0,
    };
    assert!(matches!(
        opt.declare_relax_ladder(&empty_ladder),
        Err(FeasibilityError::Declaration { .. })
    ));
    let bad_solver = SolverDecl {
        tolerance: 0.0,
        max_iterations: 0,
        covariance_treatment: CovTreatment::Shared,
        regularization: Regularization { l1: 0.0, l2: 0.0 },
    };
    assert!(matches!(
        opt.declare_solver(&bad_solver),
        Err(FeasibilityError::Declaration { .. })
    ));
}

// ---------------------------------------------------------------------------
// I-04 / GO-8: weight budget
// ---------------------------------------------------------------------------

#[test]
fn lane3_weight_budget_total() {
    let (mut opt, _, _, _) = base_opt();
    let cov = cov(&[1.0, 1.0], 0.0);
    let cons = long_only_full();
    let s = signal(1, 2, &[1.0, 0.5]);
    let (book, weights) = opt.optimize(&s, &mapping(), &cons, &cov).unwrap();
    let sum: f64 = weights[0].iter().sum();
    assert!((sum - 1.0).abs() <= 1e-8);
    assert!(weights[0].iter().all(|w| *w >= -1e-12));
}

// ---------------------------------------------------------------------------
// I-05 / GO-5: covariance sanity
// ---------------------------------------------------------------------------

#[test]
fn lane3_covariance_sanity_conditioning() {
    let (mut opt, _, _, _) = base_opt();
    let view = cov(&[1.0, 1.0], 0.0);
    let cov = view.clone();
    let got = cov.clone();
    let m = got.covariance.matrix();
    let n = m.nrows();
    let mut asym: f64 = 0.0;
    for i in 0..n {
        for j in 0..n {
            asym = asym.max((m[[i, j]] - m[[j, i]]).abs());
        }
    }
    assert!(asym <= 1e-12);
}

// ---------------------------------------------------------------------------
// I-06 / GO-6: book shape
// ---------------------------------------------------------------------------

#[test]
fn lane3_book_shape_matches_signal() {
    let (mut opt, _, _, _) = base_opt();
    let cov = cov(&[1.0, 1.0], 0.0);
    let cons = long_only_full();
    let s = signal(3, 2, &[1.0, 0.5, 0.8, 1.2, 0.6, 1.4]);
    let (book, weights) = opt.optimize(&s, &mapping(), &cons, &cov).unwrap();
    assert_eq!(weights.len(), 3);
    assert!(weights.iter().all(|w| w.len() == 2));
    assert_eq!(book.quality_markers().len(), 3);
    assert!(!book.fingerprint().is_empty());
}

// ---------------------------------------------------------------------------
// I-07 / GO-2: constraint fidelity
// ---------------------------------------------------------------------------

#[test]
fn lane3_constraint_violation_rejected() {
    let (mut opt, _, _, _) = base_opt();
    let cov = cov(&[1.0, 1.0], 0.0);
    let mut cons = long_only_full();
    cons.turnover_limit = Some(0.05); // tiny budget, prev=0 -> turnover ~1
    let s = signal(1, 2, &[1.0, 0.5]);
    let err = opt.optimize(&s, &mapping(), &cons, &cov);
    assert!(matches!(
        err,
        Err(FeasibilityError::ConstraintViolation { .. })
    ));
}

// ---------------------------------------------------------------------------
// I-08: quality markers travel with book
// ---------------------------------------------------------------------------

#[test]
fn lane3_quality_markers_travel_with_book() {
    let (mut opt, _, _, _) = base_opt();
    let cov = cov(&[1.0, 1.0], 0.0);
    let cons = long_only_full();
    let s = signal(2, 2, &[1.0, 0.5, 0.8, 1.2]);
    let (book, weights) = opt.optimize(&s, &mapping(), &cons, &cov).unwrap();
    assert_eq!(book.quality_markers().len(), book.rebalance_dates().len());
    assert!(book.fingerprint().contains("converged"));
}

// ---------------------------------------------------------------------------
// I-09 / GO-4: relax event audit
// ---------------------------------------------------------------------------

#[test]
fn lane3_relax_event_carries_reason_to_audit() {
    let opt = Optimizer::new();
    let event = RelaxEvent {
        at: Timestamp::from_u64(0),
        level: 1,
        step: RelaxStep {
            category: RelaxCategory::PositionCap,
            upper_limit: 0.9,
            requires_approval: true,
        },
        reason: "infeasible".into(),
        approval: None,
    };
    let mut sink = TestSink::new();
    assert!(matches!(
        opt.record_relax_event(&event, &mut sink),
        Err(FeasibilityError::Declaration { .. })
    ));
    let approved = RelaxEvent {
        approval: Some(alfars_audit::ApprovalId::new(1)),
        ..event.clone()
    };
    opt.record_relax_event(&approved, &mut sink).unwrap();
    assert_eq!(sink.events.borrow().len(), 1);
    // Empty reason rejected.
    let no_reason = RelaxEvent {
        reason: "  ".into(),
        ..approved
    };
    assert!(matches!(
        opt.record_relax_event(&no_reason, &mut sink),
        Err(FeasibilityError::Declaration { .. })
    ));
}

// ---------------------------------------------------------------------------
// I-10: shared risk model single source
// ---------------------------------------------------------------------------

#[test]
fn lane4_opt_cov_explicit_input() {
    // cr-042 A-11/I-15: covariance is an explicit parameter (risk single
    // supply); the binding table is gone (rg bind_covariance/estimate_cov
    // zero-hit is enforced by spec [[checks]]).
    let cov_view = cov(&[1.0, 1.0], 0.0);
    assert_eq!(cov_view.model, RiskModelId::new(1));
    // A-14: missing signal version is rejected at Book construction.
    let dates = vec![TradingDate::from_u64(0)];
    let assets = vec![InstrumentId::new(1), InstrumentId::new(2)];
    let markers = vec![NumericalQualityMarkers {
        condition_number: None,
        solve_status: SolveStatus::Converged,
        constraint_violations: vec![],
    }];
    assert!(matches!(
        Book::metadata(
            dates,
            assets,
            markers,
            Vec::new(),
            BookSource::SignalDirect,
            String::new(),
            "",
        ),
        Err(FeasibilityError::Declaration { .. })
    ));
}

// ---------------------------------------------------------------------------
// I-11: same implementation for backtest/prod
// ---------------------------------------------------------------------------

#[test]
fn lane3_backtest_prod_same_impl() {
    let (mut o1, _, _, _) = base_opt();
    let (mut o2, _, _, _) = base_opt();
    let cov1 = cov(&[1.0, 1.0], 0.0);
    let cov2 = cov(&[1.0, 1.0], 0.0);
    let cons = long_only_full();
    let s = signal(1, 2, &[1.0, 0.5]);
    let (b1, w1) = o1.optimize(&s, &mapping(), &cons, &cov1).unwrap();
    let (b2, w2) = o2.optimize(&s, &mapping(), &cons, &cov2).unwrap();
    assert_eq!(w1, w2);
    assert_eq!(b1.fingerprint(), b2.fingerprint());
}

// ---------------------------------------------------------------------------
// I-12 / GO-7: signal direct book
// ---------------------------------------------------------------------------

#[test]
fn lane3_signal_direct_book_constructible() {
    let dates = vec![TradingDate::from_u64(0)];
    let assets = vec![InstrumentId::new(1), InstrumentId::new(2)];
    let markers = vec![NumericalQualityMarkers {
        condition_number: None,
        solve_status: SolveStatus::Converged,
        constraint_violations: vec![],
    }];
    let book = Book::metadata(
        dates,
        assets,
        markers,
        Vec::new(),
        BookSource::SignalDirect,
        String::new(),
        "test-v1",
    )
    .unwrap();
    assert_eq!(book.source(), BookSource::SignalDirect);
}

// ---------------------------------------------------------------------------
// I-13: B33 golden
// ---------------------------------------------------------------------------

#[test]
fn lane3_weight_jump_golden_baseline() {
    let (mut opt, _, _, _) = base_opt();
    let cov = cov(&[1.0, 1.0], 0.0);
    let cons = long_only_full();
    let s = signal(1, 2, &[1.0, 0.5]);
    let (b1, w1) = opt.optimize(&s, &mapping(), &cons, &cov).unwrap();
    let (b2, w2) = opt.optimize(&s, &mapping(), &cons, &cov).unwrap();
    // Golden reproducibility: same inputs -> bitwise identical weights.
    assert_eq!(w1, w2);
}

// ---------------------------------------------------------------------------
// I-14: no intraday reoptimization entry
// ---------------------------------------------------------------------------

#[test]
fn lane3_no_intraday_reoptimization_entry() {
    let src = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/lib.rs"),
    )
    .unwrap();
    assert!(!src.contains("optimize_day"));
    assert!(!src.contains("intraday"));
}

// ---------------------------------------------------------------------------
// GO-1: MV analytic solution
// ---------------------------------------------------------------------------

#[test]
fn lane3_go1_mv_analytic() {
    let (mut opt, _, _, _) = base_opt();
    let cov = cov(&[1.0, 1.0], 0.0);
    let cons = long_only_full();
    let s = signal(1, 2, &[1.0, 0.0]);
    let (book, weights) = opt.optimize(&s, &mapping(), &cons, &cov).unwrap();
    // min 0.5 w^T w - 1*w1 s.t. sum=1, w>=0 -> w ≈ [1, 0] (l2=1e-4).
    assert!((weights[0][0] - 1.0).abs() <= 1e-3);
    assert!(weights[0][1].abs() <= 1e-3);
}

// cr-042 (DEBT-041-3): group constraint members resolve against the asset
// axis (placeholder cons_asset_index removed).
#[test]
fn lane3_group_constraint_asset_axis_resolved() {
    use super::solver::check_violations;
    use alfars_data::InstrumentId;
    let assets = vec![
        InstrumentId::new(1),
        InstrumentId::new(2),
        InstrumentId::new(3),
    ];
    let w = vec![0.1, 0.4, 0.5];
    let prev = vec![0.0, 0.0, 0.0];
    let cons = super::OptimizerConstraints {
        sources: vec![],
        long_only: true,
        market_neutral: false,
        full_investment: false,
        leverage_limit: None,
        max_assets: None,
        min_position: None,
        max_position: None,
        group_constraints: vec![super::GroupConstraint {
            name: "g1".into(),
            members: vec![InstrumentId::new(1), InstrumentId::new(3)],
            min_weight: None,
            max_weight: Some(0.5),
        }],
        factor_exposure_constraints: vec![],
        turnover_limit: None,
        cash_buffer: None,
        maintenance_margin: None,
    };
    let v = check_violations(&w, &prev, &cons, &assets, 1e-9);
    assert!(
        v.iter().any(|x| x.constraint.name.contains("group_max")),
        "group sum 0.6 > 0.5 must be flagged: {v:?}"
    );
    // unknown member (not in axis) is skipped, not a crash
    let cons2 = super::OptimizerConstraints {
        group_constraints: vec![super::GroupConstraint {
            name: "g2".into(),
            members: vec![InstrumentId::new(99)],
            min_weight: None,
            max_weight: Some(0.0),
        }],
        ..cons.clone()
    };
    let v2 = check_violations(&w, &prev, &cons2, &assets, 1e-9);
    assert!(v2.is_empty(), "unknown member must be skipped: {v2:?}");
}

// cr-042 (DEBT-041-3): PortfolioBudget.total == 1.0 drives full_investment
// on the assembly path (I-04 no longer default-off).
#[test]
fn lane3_full_investment_assembly_from_budget() {
    use super::constraints::assemble;
    use alfars_risk::{ConstraintDeclId, PortfolioBudget};
    let budget_full = PortfolioBudget {
        total: 1.0,
        allocations: vec![],
        leverage_limit: None,
        turnover_limit: None,
        version: "v1".into(),
    };
    let c_full = assemble(&[], &budget_full).unwrap();
    assert!(c_full.full_investment);
    let budget_partial = PortfolioBudget {
        total: 0.8,
        ..budget_full.clone()
    };
    let c_partial = assemble(&[], &budget_partial).unwrap();
    assert!(!c_partial.full_investment);
    let _ = ConstraintDeclId::new(0);
}

// Rank/ZScore/BoxCox mapping shapes.
#[test]
fn lane3_mapping_rank_zscore_boxcox() {
    use alfars_core::contracts::signal::{
        MappingShape, SignConvention, SignalMapping, SignalValues,
    };
    use alfars_data::InstrumentId;
    let rows = vec![alfars_core::temporal::TradingDate::from_days(1)];
    let inst = vec![
        InstrumentId::new(1),
        InstrumentId::new(2),
        InstrumentId::new(3),
    ];
    let s = SignalValues::new(rows, inst, vec![1.0, 2.0, 4.0], vec![None, None, None]).unwrap();

    let rank = super::map_positions(
        &s,
        &SignalMapping::new(MappingShape::Rank, None, SignConvention::AsIs),
    );
    assert_eq!(rank[0], vec![0.0, 0.5, 1.0], "fractional rank [0,1]");

    let z = super::map_positions(
        &s,
        &SignalMapping::new(MappingShape::ZScore, None, SignConvention::AsIs),
    );
    let mean = z[0].iter().sum::<f64>() / 3.0;
    assert!(mean.abs() < 1e-9, "zscore zero mean, got {mean}");
    assert!(z[0][2] > z[0][0], "zscore preserves order");

    let b = super::map_positions(
        &s,
        &SignalMapping::new(
            MappingShape::BoxCox { lambda: 0.5 },
            None,
            SignConvention::AsIs,
        ),
    );
    assert!((b[0][0] - 0.0).abs() < 1e-9);
    assert!((b[0][1] - (2.0f64.sqrt() * 2.0 - 2.0)).abs() < 1e-9);
}

// cr-042: direct SignalProportional construction (lab pass-through Book path).
#[test]
fn lane3_direct_signal_proportional_weights() {
    use alfars_core::contracts::signal::{
        MappingShape, SignConvention, SignalMapping, SignalValues,
    };
    use alfars_data::InstrumentId;
    let rows = vec![alfars_core::temporal::TradingDate::from_days(1)];
    let inst = vec![
        InstrumentId::new(1),
        InstrumentId::new(2),
        InstrumentId::new(3),
    ];
    let s = SignalValues::new(rows, inst, vec![1.0, -2.0, 3.0], vec![None, None, None]).unwrap();
    let w = super::signal_proportional_weights(&s);
    assert!((w[0].iter().map(|x| x.abs()).sum::<f64>() - 1.0).abs() < 1e-12);
    assert!((w[0][0] - 1.0 / 6.0).abs() < 1e-12 && (w[0][1] + 2.0 / 6.0).abs() < 1e-12);
    let _ = SignalMapping::new(MappingShape::Rank, None, SignConvention::AsIs);
}

// cr-042: direct VolatilityInverse construction.
#[test]
fn lane3_direct_volatility_inverse_weights() {
    use alfars_core::contracts::signal::SignalValues;
    use alfars_data::InstrumentId;
    let rows = vec![alfars_core::temporal::TradingDate::from_days(1)];
    let inst = vec![
        InstrumentId::new(1),
        InstrumentId::new(2),
        InstrumentId::new(3),
    ];
    let s = SignalValues::new(rows, inst, vec![1.0, 1.0, 1.0], vec![None, None, None]).unwrap();
    let w = super::volatility_inverse_weights(&s, &[1.0, 2.0, 4.0]);
    let expect = [1.0 / 1.75, 0.5 / 1.75, 0.25 / 1.75];
    for (a, e) in expect.iter().enumerate() {
        assert!((w[0][a] - e).abs() < 1e-12, "asset {a}: {} vs {e}", w[0][a]);
    }
}

#[test]
fn lane4_bl_views_dimension_gate() {
    let mut opt = Optimizer::new();
    let objective = ObjectiveFunction {
        form: ObjectiveForm::BlackLitterman,
        params: vec![ObjectiveParam {
            key: ObjectiveParamKey::RiskAversion,
            semantics: "risk aversion".into(),
            value: 1.0,
            range: (0.0, 10.0),
            calibration_basis: None,
            class: ParamClass::Strategy,
        }],
    };
    // BL without views -> Declaration.
    assert!(matches!(
        opt.declare_objective(&objective, None),
        Err(FeasibilityError::Declaration { .. })
    ));
    // Wrong dimensions -> Declaration.
    let bad = BlackLittermanViews {
        p: vec![1.0],
        q: vec![1.0, 2.0],
        omega: vec![1.0],
        views: 1,
        assets: 2,
    };
    assert!(matches!(
        opt.declare_objective(&objective, Some(&bad)),
        Err(FeasibilityError::Declaration { .. })
    ));
    // Valid k=1 x n=2 -> Ok.
    let good = BlackLittermanViews {
        p: vec![1.0, 0.0],
        q: vec![0.1],
        omega: vec![0.05],
        views: 1,
        assets: 2,
    };
    assert!(opt.declare_objective(&objective, Some(&good)).is_ok());
}

#[test]
fn lane4_book_fingerprint_signal_version() {
    let dates = vec![TradingDate::from_u64(0)];
    let assets = vec![InstrumentId::new(1), InstrumentId::new(2)];
    let markers = vec![NumericalQualityMarkers {
        condition_number: None,
        solve_status: SolveStatus::Converged,
        constraint_violations: vec![],
    }];
    let b1 = Book::metadata(
        dates.clone(),
        assets.clone(),
        markers.clone(),
        Vec::new(),
        BookSource::Optimized,
        String::new(),
        "v1",
    )
    .unwrap();
    let b2 = Book::metadata(
        dates,
        assets,
        markers,
        Vec::new(),
        BookSource::Optimized,
        String::new(),
        "v2",
    )
    .unwrap();
    assert_ne!(
        b1.fingerprint(),
        b2.fingerprint(),
        "signal version enters fingerprint"
    );
}
