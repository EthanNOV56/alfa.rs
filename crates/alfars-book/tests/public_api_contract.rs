//! External consumer contract test for `alfars-book` (ADR-013 Stage 1b).
//!
//! Exercises the public crate surface strictly with L0 (`alfars-core`, `alfars-contracts`)
//! and L2 Depth-0 (`alfars-risk`) synthetic views — zero L1 (`alfars-data`), zero `alfars-expr`,
//! zero `serde_json`, zero disk I/O.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::io::Write as _;

use alfars_book::legacy::neutral_qp::{
    ChinaStyleExposureDimension, ChinaStyleExposureSet, NeutralConstraintDeclaration,
    NeutralObjectiveDeclaration, NeutralOptInput, NeutralityInputs, OptResourceUsage,
    OptRunRequest, derive_weight_artifact_id, optimize_neutral, preflight_neutral_resource_plan,
};
use alfars_book::legacy::optimizer::{
    ConstraintDecl, ConstraintKind, CovTreatment, ObjectiveForm, ObjectiveFunction, ObjectiveParam,
    ObjectiveParamKey, Optimizer, ParamClass, PortfolioBudget, Regularization, RelaxLadder,
    SolverDecl, assemble,
};
use alfars_book::{
    AlphaTransform, AssetBoxInputs, Book, BookId, BookSource, ClarabelSolverDeclaration,
    ConstraintDeclId, DisqualifiedPolicy, FeasibilityError, GroupRiskBudgetSpec, HeuristicWeights,
    KktSolveParams, LongOnlyControls, NumericalQualityMarkers, PortfolioMode, PreparedSection,
    ProjectedLongOnlyControlInput, RebalanceHysteresisInput, RelaxCategory, RelaxStep,
    ResearchQpCovariance, ResearchQpMode, ResearchQpProblem, SectionPrepInput, SignalAllocation,
    SignalMatrixView, SolveStatus, adjust_turnover_cap_for_feasibility,
    apply_off_rebalance_hard_exits, drift_weights_causal, effective_max_weights,
    group_labels_row_from_ids, min_feasible_turnover, pinned_disqualified_weight, prepare_section,
    resolve_group_risk_budgets, should_rebalance_hysteresis, signal_to_weights, solve_kkt_section,
    solve_l1_capped_simplex, solve_projected_long_only_controls, solve_research_qp,
    solve_risk_budget, tie_break_hash, transform_alpha,
};
use alfars_contracts::alpha::signal::{
    InfoSet, MappingShape, SignConvention, Signal, SignalArtifactRef, SignalCtx, SignalError,
    SignalHealth, SignalMapping, SignalValues,
};
use alfars_contracts::domain_ids::expr::FactorReleaseId;
use alfars_contracts::domain_ids::opt::WeightArtifactId;
use alfars_contracts::market::data_views::{
    BenchmarkWeightView, DailyReturnView, DailyStyleObservationsView, DailyStyleProjectionView,
    DataViewError, EffectiveChannelView, IndustryMembershipView, TerminationNoticeView,
};
use alfars_contracts::market::missing::MissingReason;
use alfars_core::codec::canonical_json::Sha256Sink;
use alfars_core::ids::{InstrumentId, Sha256Hex};
use alfars_core::time::{MarketTz, Timestamp, TradingDate};
use alfars_risk::{
    CovarianceMatrix, CovarianceView, DailyStyleDeclaration, ExposurePreprocessDeclaration,
    LedoitWolfDeclaration, RiskModelId, StyleDescriptorKind, StyleExposureInput, StyleModelPreset,
    compact_ledoit_wolf_from_view, projected_daily_styles, risk_contributions, style_exposures,
};

const CAP: usize = 64 * 1024 * 1024;

fn sha256_tag(tag: &str) -> String {
    let mut sink = Sha256Sink::new();
    sink.write_all(tag.as_bytes()).expect("sha256 sink write");
    Sha256Hex::<()>::from_bytes(sink.finish().1).into_inner()
}

struct ContractBenchmark {
    trade_date: TradingDate,
    asset_keys: Vec<u64>,
    unit_weights: Vec<f64>,
    fp: String,
}

impl BenchmarkWeightView for ContractBenchmark {
    fn asset_keys(&self) -> &[u64] {
        &self.asset_keys
    }
    fn unit_weights(&self) -> &[f64] {
        &self.unit_weights
    }
    fn trade_date(&self) -> TradingDate {
        self.trade_date
    }
    fn fingerprint(&self) -> &str {
        &self.fp
    }
    fn logical_owner_bytes(&self) -> Result<usize, DataViewError> {
        Ok(self.asset_keys.len() * 16 + 128)
    }
}

struct ContractIndustries {
    as_of: TradingDate,
    asset_keys: Vec<u64>,
    industries: Vec<String>,
    fp: String,
}

impl IndustryMembershipView for ContractIndustries {
    fn as_of(&self) -> TradingDate {
        self.as_of
    }
    fn asset_keys(&self) -> &[u64] {
        &self.asset_keys
    }
    fn industries(&self) -> &[String] {
        &self.industries
    }
    fn fingerprint(&self) -> &str {
        &self.fp
    }
    fn logical_owner_bytes(&self) -> Result<usize, DataViewError> {
        Ok(self.asset_keys.len() * 24 + 128)
    }
    fn project_assets(
        &self,
        keys: &[u64],
    ) -> Result<Box<dyn IndustryMembershipView>, DataViewError> {
        let mut projected = Vec::with_capacity(keys.len());
        for &k in keys {
            let idx = self
                .asset_keys
                .binary_search(&k)
                .map_err(|_| DataViewError::new("missing asset key"))?;
            projected.push(self.industries[idx].clone());
        }
        Ok(Box::new(Self {
            as_of: self.as_of,
            asset_keys: keys.to_vec(),
            industries: projected,
            fp: sha256_tag("contract-book-ind-proj"),
        }))
    }
}

struct ContractReturns {
    at: Timestamp,
    asset_keys: Vec<u64>,
    dates: Vec<TradingDate>,
    values: Vec<f64>,
    lookback: usize,
    min_obs: usize,
    fp: String,
    parent_fp: Option<String>,
}

impl DailyReturnView for ContractReturns {
    fn rebalance_at(&self) -> Timestamp {
        self.at
    }
    fn asset_keys(&self) -> &[u64] {
        &self.asset_keys
    }
    fn dates(&self) -> &[TradingDate] {
        &self.dates
    }
    fn values(&self) -> &[f64] {
        &self.values
    }
    fn lookback_sessions(&self) -> usize {
        self.lookback
    }
    fn minimum_observations(&self) -> usize {
        self.min_obs
    }
    fn fingerprint(&self) -> &str {
        &self.fp
    }
    fn parent_fingerprint(&self) -> Option<&str> {
        self.parent_fp.as_deref()
    }
    fn validate_owner(&self) -> Result<(), DataViewError> {
        Ok(())
    }
    fn logical_owner_bytes(&self) -> Result<usize, DataViewError> {
        Ok(self.values.len() * 8 + self.asset_keys.len() * 8 + 256)
    }
}

struct ContractObservations {
    at: Timestamp,
    instruments: Vec<InstrumentId>,
    symbols: Vec<String>,
    dates: Vec<TradingDate>,
    index_close: Vec<f64>,
    fields: BTreeMap<String, (Vec<f64>, Vec<Option<MissingReason>>)>,
    whole_day: Vec<bool>,
    before_listing: Vec<bool>,
    known: Vec<bool>,
    fp: String,
}

impl DailyStyleObservationsView for ContractObservations {
    fn at(&self) -> Timestamp {
        self.at
    }
    fn instruments(&self) -> &[InstrumentId] {
        &self.instruments
    }
    fn dates(&self) -> &[TradingDate] {
        &self.dates
    }
    fn observation_cutoff(&self) -> Timestamp {
        self.at
    }
    fn symbols(&self) -> &[String] {
        &self.symbols
    }
    fn index_close(&self) -> &[f64] {
        &self.index_close
    }
    fn fingerprint(&self) -> &str {
        &self.fp
    }
    fn estimated_allocation_bytes(&self) -> usize {
        self.dates.len() * self.instruments.len() * 64 + 4096
    }
    fn has_suspension_support(&self) -> bool {
        true
    }
    fn suspension_whole_day(&self) -> Option<&[bool]> {
        Some(&self.whole_day)
    }
    fn suspension_before_listing(&self) -> Option<&[bool]> {
        Some(&self.before_listing)
    }
    fn suspension_known(&self) -> Option<&[bool]> {
        Some(&self.known)
    }
    fn field_values(&self, name: &str) -> Result<&[f64], DataViewError> {
        self.fields
            .get(name)
            .map(|(v, _)| v.as_slice())
            .ok_or_else(|| DataViewError::new(name))
    }
    fn field_missing(&self, name: &str) -> Result<&[Option<MissingReason>], DataViewError> {
        self.fields
            .get(name)
            .map(|(_, m)| m.as_slice())
            .ok_or_else(|| DataViewError::new(name))
    }
    fn effective_channel(&self, name: &str) -> Result<EffectiveChannelView<'_>, DataViewError> {
        let (v, m) = self
            .fields
            .get(name)
            .ok_or_else(|| DataViewError::new(name))?;
        Ok(EffectiveChannelView {
            values: Cow::Borrowed(v.as_slice()),
            missing: Cow::Borrowed(m.as_slice()),
            derived: vec![false; v.len()],
        })
    }
}

struct ContractProjection {
    obs: ContractObservations,
    ind: ContractIndustries,
    eligible_rows: Vec<usize>,
    industry_rows: Vec<usize>,
    benchmark_weights: Vec<f64>,
    age_eligible: Vec<bool>,
    suspension_known: Vec<bool>,
    fp: String,
}

impl DailyStyleProjectionView for ContractProjection {
    fn observations_view(&self) -> &dyn DailyStyleObservationsView {
        &self.obs
    }
    fn industries_view(&self) -> &dyn IndustryMembershipView {
        &self.ind
    }
    fn eligible_rows(&self) -> &[usize] {
        &self.eligible_rows
    }
    fn held_rows(&self) -> &[usize] {
        &[]
    }
    fn industry_rows(&self) -> &[usize] {
        &self.industry_rows
    }
    fn benchmark_weights(&self) -> &[f64] {
        &self.benchmark_weights
    }
    fn age_eligible(&self) -> &[bool] {
        &self.age_eligible
    }
    fn suspension_known(&self) -> &[bool] {
        &self.suspension_known
    }
    fn fingerprint(&self) -> &str {
        &self.fp
    }
    fn estimated_allocation_bytes(&self) -> usize {
        self.obs.estimated_allocation_bytes() + 2048
    }
}

struct NoOpTerminationNotices;

impl TerminationNoticeView for NoOpTerminationNotices {
    fn estimated_allocation_bytes(&self) -> usize {
        256
    }
    fn validate(&self) -> Result<(), DataViewError> {
        Ok(())
    }
    fn blocks(&self, _symbol: &str, _decision_at: Timestamp) -> Result<bool, DataViewError> {
        Ok(false)
    }
}

#[test]
fn kkt_qp_and_erc_public_api_contract() {
    let alpha = [0.25, 0.15, -0.05, 0.35, 0.10, -0.10];
    let h_prev = [0.20, 0.20, 0.15, 0.15, 0.15, 0.15];
    let lb = [0.0; 6];
    let ub = [0.35; 6];
    let groups = [1, 1, 1, 2, 2, 2];

    let kkt_simplex = solve_l1_capped_simplex(&alpha, &h_prev, &lb, &ub, 6.0, 0.05, 1.0).unwrap();
    assert!((kkt_simplex.iter().sum::<f64>() - 1.0).abs() <= 1e-10);

    let kkt_params = KktSolveParams {
        gamma: 6.0,
        lam_tc: 0.05,
        max_group_weight: Some(0.60),
        max_turnover_1way: Some(0.25),
        min_pos_weight: 0.02,
        target_sum: 1.0,
    };
    let kkt_sec = solve_kkt_section(&alpha, &h_prev, &lb, &ub, Some(&groups), &kkt_params).unwrap();
    assert!((kkt_sec.iter().sum::<f64>() - 1.0).abs() <= 1e-8);
    assert!(kkt_sec.iter().all(|&w| w == 0.0 || w >= 0.02 - 1e-9));

    // Research QP with `covariance = None` matches exact `solve_l1_capped_simplex`.
    let qp_none = solve_research_qp(&ResearchQpProblem {
        mode: ResearchQpMode::LongOnly,
        alpha: &alpha,
        h_prev: &h_prev,
        lb: &lb,
        ub: &ub,
        covariance: ResearchQpCovariance::None,
        risk_aversion: 0.0,
        regularization_l2: 6.0,
        turnover_l1: 0.05,
        turnover_l2: 0.0,
        max_turnover_1way: None,
        min_pos_weight: 0.0,
        target_sum: 1.0,
        gross_limit: None,
        group_ids: None,
        group_neutral: false,
        max_group_weight: None,
        styles: None,
        n_styles: 0,
        style_neutral: false,
        style_bounds: None,
        benchmark_weights: None,
        active_risk: false,
        max_active_weight: None,
        enforce_target_sum: true,
        net_bounds: None,
        solver_tol: 1e-9,
        solver_max_iter: 400,
    })
    .unwrap();
    assert_eq!(qp_none.status, "solved");
    for (a, b) in qp_none.weights.iter().zip(&kkt_simplex) {
        assert!((a - b).abs() <= 1e-6);
    }

    // Research QP with dense covariance & group cap.
    let cov = [
        0.04, 0.008, 0.004, 0.002, 0.002, 0.001, //
        0.008, 0.05, 0.006, 0.003, 0.002, 0.001, //
        0.004, 0.006, 0.03, 0.002, 0.002, 0.001, //
        0.002, 0.003, 0.002, 0.06, 0.009, 0.005, //
        0.002, 0.002, 0.002, 0.009, 0.04, 0.004, //
        0.001, 0.001, 0.001, 0.005, 0.004, 0.05,
    ];
    let qp_dense = solve_research_qp(&ResearchQpProblem {
        mode: ResearchQpMode::LongOnly,
        alpha: &alpha,
        h_prev: &h_prev,
        lb: &lb,
        ub: &ub,
        covariance: ResearchQpCovariance::Dense(&cov),
        risk_aversion: 2.0,
        regularization_l2: 0.1,
        turnover_l1: 0.01,
        turnover_l2: 0.05,
        max_turnover_1way: Some(0.40),
        min_pos_weight: 0.0,
        target_sum: 1.0,
        gross_limit: None,
        group_ids: Some(&groups),
        group_neutral: false,
        max_group_weight: Some(0.60),
        styles: None,
        n_styles: 0,
        style_neutral: false,
        style_bounds: None,
        benchmark_weights: None,
        active_risk: false,
        max_active_weight: None,
        enforce_target_sum: true,
        net_bounds: None,
        solver_tol: 1e-8,
        solver_max_iter: 400,
    })
    .unwrap();
    assert_eq!(qp_dense.status, "solved");
    assert!(qp_dense.max_constraint_residual <= 1e-7);

    // ERC / Risk Budgeting contract + independent `alfars_risk::risk_contributions` check.
    let budgets = [0.25, 0.20, 0.15, 0.15, 0.15, 0.10];
    let erc = solve_risk_budget(&cov, 6, &budgets, 1.0, 1e-10, 100).unwrap();
    assert!(erc.converged);
    assert!(erc.max_budget_error <= 1e-10);
    let rc_check = risk_contributions(&cov, &erc.weights).unwrap();
    for (rc, b) in rc_check.iter().zip(&budgets) {
        assert!((rc - b).abs() <= 1e-9);
    }
}

#[test]
fn dynamic_k_projected_controls_and_market_tz_contract() {
    let at = Timestamp::from_civil_utc(2025, 4, 2, 18, 0, 0, 0).unwrap();
    let (h, t, n) = (25usize, 15usize, 18usize);

    for (tz, descriptors) in [
        (
            MarketTz::Utc,
            vec![StyleDescriptorKind::Size, StyleDescriptorKind::BookToPrice],
        ),
        (
            MarketTz::AsiaShanghai,
            StyleModelPreset::AsiaBarra7.declaration().descriptors,
        ),
    ] {
        let as_of = at.trading_date_in(tz).unwrap();
        let dates: Vec<TradingDate> = (0..h)
            .map(|d| TradingDate::from_days(as_of.days() - h as u64 + d as u64))
            .collect();
        let mut state = 0x5EED_C047_u64;
        let mut next_u = || -> f64 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
        };
        let mut idx_level = 4000.0;
        let mut index_close = Vec::with_capacity(h);
        for _ in 0..h {
            idx_level *= 1.0 + next_u() * 0.02;
            index_close.push(idx_level);
        }
        let cells = h * n;
        let mut close = vec![0.0; cells];
        let mut cap = vec![0.0; cells];
        let mut turnover = vec![0.0; cells];
        let mut pb = vec![0.0; cells];
        let mut px: Vec<f64> = (0..n).map(|i| 15.0 + i as f64).collect();
        for row in 0..h {
            let mkt = if row == 0 {
                0.0
            } else {
                index_close[row] / index_close[row - 1] - 1.0
            };
            for (i, price) in px.iter_mut().enumerate() {
                if row > 0 {
                    let r =
                        ((0.5 + 0.08 * (i % 6) as f64) * mkt + next_u() * 0.03).clamp(-0.08, 0.08);
                    *price *= 1.0 + r;
                }
                let x = i as f64 / (n - 1) as f64;
                let idx = row * n + i;
                close[idx] = *price;
                cap[idx] =
                    (18.5 + 5.0 * x + (x - 0.5).powi(3)).exp() * (*price / (15.0 + i as f64));
                turnover[idx] = (0.4 + 0.3 * ((i * 5) % n) as f64 + next_u() * 0.1).max(0.05);
                pb[idx] = 0.8 + 0.4 * ((i * 3) % n) as f64 + next_u() * 0.12;
            }
        }
        let mut fields = BTreeMap::new();
        fields.insert("close".into(), (close.clone(), vec![None; cells]));
        fields.insert("total_mv".into(), (cap, vec![None; cells]));
        fields.insert("turnover_rate".into(), (turnover, vec![None; cells]));
        fields.insert("pb".into(), (pb, vec![None; cells]));

        let instruments: Vec<InstrumentId> =
            (1..=n as u64).map(|k| InstrumentId::new(k * 10)).collect();
        let asset_keys: Vec<u64> = instruments.iter().map(|id| id.as_u64()).collect();
        let obs = ContractObservations {
            at,
            instruments,
            symbols: (0..n).map(|i| format!("PUB{i:03}")).collect(),
            dates: dates.clone(),
            index_close,
            fields,
            whole_day: vec![false; cells],
            before_listing: vec![false; cells],
            known: vec![true; cells],
            fp: sha256_tag("pub-ctrl-obs"),
        };
        let ind = ContractIndustries {
            as_of,
            asset_keys: asset_keys.clone(),
            industries: (0..n).map(|i| format!("SEC_{}", i % 3)).collect(),
            fp: sha256_tag("pub-ctrl-ind"),
        };
        let proj_fp = sha256_tag(&format!("pub-ctrl-proj-{}", descriptors.len()));
        let projection = ContractProjection {
            obs,
            ind,
            eligible_rows: (0..n).collect(),
            industry_rows: (0..n).collect(),
            benchmark_weights: vec![1.0 / (n as f64); n],
            age_eligible: vec![true; n],
            suspension_known: vec![true; n],
            fp: proj_fp.clone(),
        };
        let expected_k = descriptors.len();
        let decl = DailyStyleDeclaration {
            descriptors,
            market_tz: tz,
            beta_lookback_sessions: 15,
            beta_minimum_observations: 8,
            momentum_lookback_sessions: 12,
            momentum_skip_sessions: 2,
            liquidity_sessions: 5,
            verified_suspensions: true,
            ..DailyStyleDeclaration::asia_barra7()
        };
        let styles = projected_daily_styles(&projection, &decl, CAP).unwrap();
        let cov_rows = styles.covariance_rows(&projection).unwrap();
        let cov_keys: Vec<u64> = cov_rows.iter().map(|&i| asset_keys[i]).collect();
        let mut ret_values = Vec::with_capacity(t * cov_rows.len());
        for r in 0..t {
            let d = h - t + r;
            for &row in &cov_rows {
                ret_values.push(close[d * n + row] / close[(d - 1) * n + row] - 1.0);
            }
        }
        let returns = ContractReturns {
            at,
            asset_keys: cov_keys,
            dates: dates[h - t..h].to_vec(),
            values: ret_values,
            lookback: t,
            min_obs: t,
            fp: sha256_tag(&format!("pub-ctrl-ret-{expected_k}")),
            parent_fp: Some(proj_fp),
        };
        let lw_decl = LedoitWolfDeclaration {
            lookback_sessions: t,
            minimum_observations: t,
        };
        let cov = compact_ledoit_wolf_from_view(&lw_decl, &returns, at, CAP).unwrap();
        let controls = LongOnlyControls {
            max_position: 0.25,
            one_way_turnover_limit: 0.30,
            industry_active_bound: 0.05,
            style_active_bound: 0.20,
            risk_aversion: 2.0,
            position_tracking_penalty: 1.0,
            turnover_penalty: 0.01,
            solver: ClarabelSolverDeclaration {
                tolerance: 1e-8,
                max_iterations: 500,
            },
        };
        let target_positions = vec![1.0 / (n as f64); n];
        let notices = NoOpTerminationNotices;
        let out = solve_projected_long_only_controls(&ProjectedLongOnlyControlInput {
            termination_notices: Some(&notices),
            projection: &projection,
            styles: &styles,
            covariance_source: &returns,
            covariance: &cov,
            target_positions: &target_positions,
            previous_weights: None,
            controls: &controls,
            max_task_allocation_bytes: CAP,
        })
        .unwrap();
        assert_eq!(out.style_active.len(), expected_k);
        assert!(out.max_constraint_violation <= controls.solver.tolerance);
    }
}

#[test]
fn book_verified_metadata_explicit_market_tz_contract() {
    let id = BookId(7);
    assert_eq!(id.0, 7);
    let cdecl_id = ConstraintDeclId::new(11);
    assert_eq!(cdecl_id.0, 11);

    let at = Timestamp::from_civil_utc(2025, 4, 2, 18, 0, 0, 0).unwrap();
    let markers = NumericalQualityMarkers {
        condition_number: None,
        solve_status: SolveStatus::Converged,
        constraint_violations: Vec::new(),
    };
    let weight_id = WeightArtifactId::from_digest([0x22; 32]);
    let book = Book::verified_metadata(
        at,
        vec![InstrumentId::new(1), InstrumentId::new(2)],
        markers.clone(),
        &weight_id,
        &sha256_tag("pub-sig"),
        MarketTz::Utc,
    )
    .unwrap();
    book.validate_verified_metadata(MarketTz::Utc).unwrap();
    assert!(matches!(
        book.validate_verified_metadata(MarketTz::AsiaShanghai),
        Err(FeasibilityError::Declaration { .. })
    ));
    assert_eq!(book.source(), BookSource::Optimized);
    assert_eq!(book.weights_artifact(), weight_id.as_str());
    assert_eq!(book.neutral_rebalance_at(), Some(at));
}

#[test]
fn legacy_optimizer_and_neutral_qp_smoke_contract() {
    let at = Timestamp::from_civil_utc(2025, 4, 2, 7, 0, 0, 0).unwrap();
    let day = at.trading_date_in(MarketTz::AsiaShanghai).unwrap();

    // 1. Legacy stateful Optimizer smoke contract.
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
    let solver_decl = SolverDecl {
        tolerance: 1e-6,
        max_iterations: 500,
        covariance_treatment: CovTreatment::Shared,
        regularization: Regularization { l1: 0.0, l2: 1e-4 },
    };
    opt.declare_objective(&objective).unwrap();
    opt.declare_relax_ladder(&ladder).unwrap();
    opt.declare_solver(&solver_decl).unwrap();

    let budget = PortfolioBudget {
        total: 1.0,
        allocations: Vec::new(),
        leverage_limit: None,
        turnover_limit: None,
        version: "v1".into(),
    };
    let decls = vec![ConstraintDecl {
        id: ConstraintDeclId::new(1),
        name: "max_pos".into(),
        kind: ConstraintKind::MaxPosition,
        target: 0.5,
        tolerance: Some(1e-6),
        version: "v1".into(),
        source: "contract".into(),
        group: None,
    }];
    let assembled = assemble(&decls, &budget).unwrap();
    let insts = vec![
        InstrumentId::new(1),
        InstrumentId::new(2),
        InstrumentId::new(3),
    ];
    struct ContractSignal {
        values: SignalValues,
    }
    impl Signal for ContractSignal {
        fn evaluate(&self, _ctx: &SignalCtx) -> Result<SignalValues, SignalError> {
            Ok(self.values.clone())
        }
        fn info_set(&self) -> InfoSet {
            InfoSet::All
        }
        fn health(&self) -> SignalHealth {
            SignalHealth::new(Some(Timestamp::from_micros(0)), 0.0)
        }
        fn version(&self) -> String {
            "contract-v1".into()
        }
    }
    let sig_vals =
        SignalValues::new(vec![day], insts, vec![0.10, 0.05, 0.01], vec![None; 3]).unwrap();
    let leg_signal = ContractSignal { values: sig_vals };
    let cov3 = CovarianceView {
        model: RiskModelId::new(1),
        at,
        covariance: CovarianceMatrix::try_new(
            3,
            vec![0.04, 0.005, 0.002, 0.005, 0.05, 0.003, 0.002, 0.003, 0.03],
        )
        .unwrap(),
        version: sha256_tag("leg-opt-cov"),
        asset_keys: vec![1, 2, 3],
        declaration: LedoitWolfDeclaration {
            lookback_sessions: 20,
            minimum_observations: 10,
        },
        input_fingerprint: sha256_tag("leg-opt-ret"),
        shrinkage: 0.0,
        producer_code_hash: sha256_tag("leg-opt-prod"),
    };
    let mapping = SignalMapping::new(
        MappingShape::Linear {
            slope: 1.0,
            intercept: 0.0,
        },
        None,
        SignConvention::AsIs,
    );
    let (leg_book, leg_weights) = opt
        .optimize(&leg_signal, &mapping, &assembled, &cov3)
        .unwrap();
    assert_eq!(leg_book.assets().len(), 3);
    assert_eq!(leg_weights.len(), 1);
    assert!((leg_weights[0].iter().sum::<f64>() - 1.0).abs() <= 1e-6);

    // 2. Legacy CR-083 Neutral QP smoke contract.
    let keys = vec![10, 20, 30, 40, 50, 60];
    let n = keys.len();
    let industries = ContractIndustries {
        as_of: day,
        asset_keys: keys.clone(),
        industries: vec![
            "FIN".into(),
            "FIN".into(),
            "FIN".into(),
            "TECH".into(),
            "TECH".into(),
            "TECH".into(),
        ],
        fp: sha256_tag("pub-nqp-ind"),
    };
    let benchmark = ContractBenchmark {
        trade_date: day,
        asset_keys: keys.clone(),
        unit_weights: vec![0.20, 0.15, 0.15, 0.20, 0.15, 0.15],
        fp: sha256_tag("pub-nqp-bm"),
    };
    let style_input = StyleExposureInput::from_owner_values(
        day,
        keys.clone(),
        vec!["size".into()],
        vec![1.0, 2.0, 3.0, 1.5, 2.5, 3.5],
        vec![true; n],
        vec![sha256_tag("pub-nqp-sty")],
        vec![ExposurePreprocessDeclaration {
            winsorize_quantile: None,
            standardize: true,
        }],
    )
    .unwrap();
    let styles = style_exposures(style_input, at, MarketTz::AsiaShanghai).unwrap();
    let mut cov_data = vec![0.0; n * n];
    for i in 0..n {
        cov_data[i * n + i] = 0.04 + 0.005 * i as f64;
    }
    let cov6 = CovarianceView {
        model: RiskModelId::new(83),
        at,
        covariance: CovarianceMatrix::try_new(n, cov_data).unwrap(),
        version: sha256_tag("pub-nqp-cov"),
        asset_keys: keys.clone(),
        declaration: LedoitWolfDeclaration {
            lookback_sessions: 20,
            minimum_observations: 10,
        },
        input_fingerprint: sha256_tag("pub-nqp-ret"),
        shrinkage: 0.0,
        producer_code_hash: sha256_tag("pub-nqp-prod"),
    };
    let strat_fp = sha256_tag("pub-nqp-strat");
    let request = OptRunRequest {
        strat_fingerprint: strat_fp.clone(),
        rebalance_at: at,
        previous_run: None,
        universe_name: "contract-6".into(),
        return_dataset_name: "stock_1d".into(),
        style_set: ChinaStyleExposureSet {
            dimensions: vec![ChinaStyleExposureDimension {
                name: "size".into(),
                release_id: FactorReleaseId::parse(sha256_tag("pub-nqp-rel")).unwrap(),
                preprocess: ExposurePreprocessDeclaration {
                    winsorize_quantile: None,
                    standardize: true,
                },
            }],
        },
        covariance: LedoitWolfDeclaration {
            lookback_sessions: 20,
            minimum_observations: 10,
        },
        objective: NeutralObjectiveDeclaration {
            risk_aversion: 1.0,
            turnover_l2: 0.0,
            regularization_l2: 1e-4,
        },
        solver: ClarabelSolverDeclaration {
            tolerance: 1e-8,
            max_iterations: 500,
        },
        constraints: NeutralConstraintDeclaration {
            max_position: Some(0.40),
            industry_neutral: true,
            style_neutral: true,
        },
        max_task_allocation_bytes: CAP,
    };
    let signal6 = SignalValues::new(
        vec![day],
        keys.iter().copied().map(InstrumentId::new).collect(),
        vec![0.08, -0.02, -0.06, 0.05, 0.01, -0.06],
        vec![None; n],
    )
    .unwrap();
    let nqp_in = NeutralOptInput::from_signal_ref(
        &request,
        SignalArtifactRef {
            deterministic_fingerprint: &strat_fp,
            signal: &signal6,
        },
        &signal6,
    )
    .unwrap();
    let plan = preflight_neutral_resource_plan(
        &request,
        n,
        2,
        32,
        OptResourceUsage {
            sessions: 15,
            source_owner_bytes: 2048,
        },
    )
    .unwrap();
    let out = optimize_neutral(
        &nqp_in,
        None,
        &cov6,
        &NeutralityInputs {
            industries: &industries,
            benchmark: &benchmark,
            styles: &styles,
        },
        &plan,
    )
    .unwrap();
    assert_eq!(out.evidence().status(), "solved");
    assert!((out.weights().iter().sum::<f64>() - 1.0).abs() <= 1e-8);
    let derived = derive_weight_artifact_id(
        out.problem().problem_fingerprint(),
        out.asset_keys(),
        out.weights(),
    )
    .unwrap();
    assert_eq!(derived.as_str(), out.evidence().weight_content_id());
}

#[test]
fn prep_heuristic_and_erc_group_budgets_public_api_contract() {
    // 1. Hierarchical group risk budgets -> solve_risk_budget end-to-end.
    let gids = [1, 1, 2, -1];
    let labels = group_labels_row_from_ids(&gids, None, None);
    let gmap = BTreeMap::from([("1.0".to_string(), 0.6), ("2".to_string(), 0.4)]);
    let act_idx = [0, 1, 2, 3];
    let budgets =
        resolve_group_risk_budgets(GroupRiskBudgetSpec::GroupMap(&gmap), &act_idx, &labels)
            .unwrap();
    assert!((budgets[0] - 0.3).abs() <= 1e-12);
    assert!((budgets[1] - 0.3).abs() <= 1e-12);
    assert!((budgets[2] - 0.4).abs() <= 1e-12);
    assert_eq!(budgets[3], 0.0);

    let cov4 = [
        0.04, 0.01, 0.002, 0.0, //
        0.01, 0.05, 0.002, 0.0, //
        0.002, 0.002, 0.02, 0.0, //
        0.0, 0.0, 0.0, 0.03,
    ];
    let rb_sol = solve_risk_budget(&cov4, 4, &budgets, 1.0, 1e-10, 100).unwrap();
    assert!(rb_sol.converged);
    assert_eq!(rb_sol.weights[3], 0.0);
    assert!((rb_sol.risk_contributions[0] + rb_sol.risk_contributions[1] - 0.6).abs() <= 1e-8);
    assert!((rb_sol.risk_contributions[2] - 0.4).abs() <= 1e-8);

    // 2. Pre-solve prep pipeline -> KKT solver + drift/hard-exit/hysteresis.
    assert_eq!(
        PortfolioMode::parse("long_only").unwrap(),
        PortfolioMode::LongOnly
    );
    assert_eq!(AlphaTransform::parse("rank").unwrap(), AlphaTransform::Rank);
    assert_eq!(
        DisqualifiedPolicy::parse("hold").unwrap(),
        DisqualifiedPolicy::Hold
    );

    let raw_sig = [0.2, 0.8, 0.5, 0.1];
    let elig = [true, true, true, false];
    let alpha = transform_alpha(&raw_sig, &elig, AlphaTransform::Rank);
    let max_w = effective_max_weights(
        4,
        0.50,
        None,
        Some(&[800_000.0, 800_000.0, 800_000.0, 200_000.0]),
        Some(1_000_000.0),
        0.5,
    );
    let pin_check = pinned_disqualified_weight(
        PortfolioMode::LongOnly,
        DisqualifiedPolicy::Hold,
        AssetBoxInputs {
            h_prev: 0.20,
            min_weight: 0.0,
            max_weight: max_w[3],
            can_buy: true,
            can_sell: true,
        },
    );
    assert!((pin_check - 0.10).abs() <= 1e-12);

    let PreparedSection {
        act_idx,
        alpha_act,
        hp_act,
        lb_act,
        ub_act,
        pinned_weights,
        pinned_sum,
        ..
    } = prepare_section(&SectionPrepInput {
        mode: PortfolioMode::LongOnly,
        disqualified_policy: DisqualifiedPolicy::Hold,
        alpha: &alpha,
        eligible: &elig,
        h_prev: &[0.30, 0.30, 0.20, 0.20],
        min_weights: &[0.0; 4],
        max_weights: &max_w,
        can_buy: None,
        can_sell: None,
        obs_counts: Some(&[30, 30, 30, 5]),
        min_cov_obs: 20,
        eligible_only_active: false,
    })
    .unwrap();
    assert_eq!(act_idx, vec![0, 1, 2]);
    assert!((pinned_weights[3] - 0.10).abs() <= 1e-12);

    let min_to = min_feasible_turnover(&hp_act, &lb_act, &ub_act, Some(1.0 - pinned_sum), None);
    let eff_cap =
        adjust_turnover_cap_for_feasibility(PortfolioMode::LongOnly, 1.0, 1.0, Some(0.05), min_to);
    let w_act = solve_kkt_section(
        &alpha_act,
        &hp_act,
        &lb_act,
        &ub_act,
        None,
        &KktSolveParams {
            gamma: 5.0,
            lam_tc: 0.01,
            max_group_weight: None,
            max_turnover_1way: eff_cap,
            min_pos_weight: 0.0,
            target_sum: 1.0 - pinned_sum,
        },
    )
    .unwrap();
    assert!((w_act.iter().sum::<f64>() + pinned_sum - 1.0).abs() <= 1e-8);

    let drifted = drift_weights_causal(&[0.5, 0.5], Some(&[0.10, -0.10]), PortfolioMode::LongOnly);
    assert!((drifted.iter().sum::<f64>() - 1.0).abs() <= 1e-12);
    let (exited, changed) = apply_off_rebalance_hard_exits(
        &drifted,
        &[0.5, 0.0],
        None,
        DisqualifiedPolicy::ForceExit,
        None,
    );
    assert!(changed);
    assert_eq!(exited[1], 0.0);
    assert!(should_rebalance_hysteresis(&RebalanceHysteresisInput {
        candidate_weights: &[0.7, 0.3],
        reference_weights: &[0.5, 0.5],
        has_rebalanced: true,
        prev_eligible: &[true, true],
        cur_eligible: &[true, true],
        drift_band: Some(0.10),
        max_hold_days: None,
        days_since_rebalance: 1,
    }));

    // 3. Heuristic single-book allocator contract.
    let dates = vec![
        TradingDate::from_days(20_100),
        TradingDate::from_days(20_101),
        TradingDate::from_days(20_102),
    ];
    let symbols = vec!["A".to_string(), "B".to_string(), "C".to_string()];
    assert_eq!(tie_break_hash(20_101, "A"), tie_break_hash(20_101, "A"));
    let HeuristicWeights {
        weights,
        skip_rebalance,
    } = signal_to_weights(
        &SignalMatrixView {
            dates: &dates,
            values: &[0.0, 0.0, 0.0, 1.0, 3.0, 2.0, 2.5, 1.0, 3.0],
            valid_mask: &[true; 9],
            symbols: &symbols,
        },
        &SignalAllocation {
            top_k: Some(1),
            top_hold: Some(2),
            rebalance_every: 1,
            warmup: 1,
            min_score: None,
            fallback: None,
        },
        None,
    )
    .unwrap();
    assert_eq!(skip_rebalance, vec![false, false, false]);
    assert_eq!(&weights[0..3], &[0.0, 0.0, 0.0]);
    assert_eq!(&weights[3..6], &[0.0, 1.0, 0.0]);
    assert_eq!(&weights[6..9], &[0.0, 0.0, 1.0]);
}
