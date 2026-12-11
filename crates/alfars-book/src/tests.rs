//! Hermetic, deterministic offline synthetic L0 `data_views` unit-test suite for `alfars-book`
//! (ADR-013 Stage 1b).
//!
//! Zero disk I/O, zero `std::fs`, zero `Command::new`, zero `alfars-data`, zero `alfars-expr`,
//! zero `serde_json`. Exercises `controls` (dynamic $K \in \{1, 3, 7\}$, non-China `MarketTz`,
//! pinning/termination/zero-turnover carry, compact vs. dense covariance consistency, `amd`
//! fill-bound `ResourceLimit` enforcement), `legacy::neutral_qp`, `numerics`, and `book`.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::io::Write as _;

use alfars_contracts::alpha::signal::{SignalArtifactRef, SignalValues};
use alfars_contracts::domain_ids::expr::FactorReleaseId;
use alfars_contracts::domain_ids::opt::{OptRunId, WeightArtifactId};
use alfars_contracts::market::data_views::{
    BenchmarkWeightView, DailyReturnView, DailyStyleInputView, DailyStyleObservationsView,
    DailyStyleProjectionView, DataViewError, EffectiveChannelView, IndustryMembershipView,
    TerminationNoticeView,
};
use alfars_contracts::market::missing::MissingReason;
use alfars_core::codec::canonical_json::{Sha256Sink, canonical_json_to_vec};
use alfars_core::codec::json::{JsonLimits, deserialize_json_bounded};
use alfars_core::ids::{InstrumentId, Sha256Hex};
use alfars_core::time::{MarketTz, Timestamp, TradingDate};
use alfars_risk::{
    CompactCovarianceView, CovarianceMatrix, CovarianceView, DailyStyleDeclaration,
    DailyStyleReport, ExposurePreprocessDeclaration, LedoitWolfDeclaration, RiskModelId,
    StyleDescriptorKind, StyleExposureInput, StyleModelPreset, compact_ledoit_wolf_from_view,
    daily_styles, ledoit_wolf_from_view, portfolio_variance, projected_daily_styles,
    style_exposures,
};

use crate::book::{Book, BookSource, NumericalQualityMarkers, SolveStatus};
use crate::controls::{
    LongOnlyControls, ProjectedLongOnlyControlInput, solve_projected_long_only_controls,
};
use crate::error::FeasibilityError;
use crate::legacy::neutral_qp::{
    ChinaStyleExposureDimension, ChinaStyleExposureSet, NeutralConstraintDeclaration,
    NeutralObjectiveDeclaration, NeutralOptInput, NeutralityInputs, OptResourceUsage,
    OptRunRequest, derive_weight_artifact_id, optimize_neutral, preflight_neutral_resource_plan,
};
use crate::numerics::{clean_numerical_zero_weights, project_box_simplex, safe_clamp};
use crate::qp::ClarabelSolverDeclaration;

const TEST_CAP: usize = 64 * 1024 * 1024;

fn synthetic_sha256(tag: &str) -> String {
    let mut sink = Sha256Sink::new();
    sink.write_all(tag.as_bytes()).unwrap();
    Sha256Hex::<()>::from_bytes(sink.finish().1).into_inner()
}

struct SplitMixLcg(u64);

impl SplitMixLcg {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_unit(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
    }
}

// ---------------------------------------------------------------------------
// Synthetic in-memory L0 `data_views` test doubles
// ---------------------------------------------------------------------------

struct SyntheticBenchmarkView {
    trade_date: TradingDate,
    asset_keys: Vec<u64>,
    unit_weights: Vec<f64>,
    fingerprint: String,
}

impl BenchmarkWeightView for SyntheticBenchmarkView {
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
        &self.fingerprint
    }

    fn logical_owner_bytes(&self) -> Result<usize, DataViewError> {
        Ok(self.asset_keys.len() * 16 + 256)
    }
}

#[derive(Clone)]
struct SyntheticIndustryView {
    as_of: TradingDate,
    asset_keys: Vec<u64>,
    industries: Vec<String>,
    fingerprint: String,
}

impl IndustryMembershipView for SyntheticIndustryView {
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
        &self.fingerprint
    }

    fn logical_owner_bytes(&self) -> Result<usize, DataViewError> {
        Ok(self.asset_keys.len() * 24 + 256)
    }

    fn project_assets(
        &self,
        keys: &[u64],
    ) -> Result<Box<dyn IndustryMembershipView>, DataViewError> {
        let mut projected = Vec::with_capacity(keys.len());
        for &key in keys {
            let idx = self
                .asset_keys
                .binary_search(&key)
                .map_err(|_| DataViewError::new("synthetic industry missing asset key"))?;
            projected.push(self.industries[idx].clone());
        }
        Ok(Box::new(Self {
            as_of: self.as_of,
            asset_keys: keys.to_vec(),
            industries: projected,
            fingerprint: synthetic_sha256("book-synthetic-ind-projected"),
        }))
    }
}

struct SyntheticReturnView {
    rebalance_at: Timestamp,
    asset_keys: Vec<u64>,
    dates: Vec<TradingDate>,
    values: Vec<f64>,
    lookback_sessions: usize,
    minimum_observations: usize,
    fingerprint: String,
    parent_fingerprint: Option<String>,
}

impl DailyReturnView for SyntheticReturnView {
    fn rebalance_at(&self) -> Timestamp {
        self.rebalance_at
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
        self.lookback_sessions
    }

    fn minimum_observations(&self) -> usize {
        self.minimum_observations
    }

    fn fingerprint(&self) -> &str {
        &self.fingerprint
    }

    fn parent_fingerprint(&self) -> Option<&str> {
        self.parent_fingerprint.as_deref()
    }

    fn validate_owner(&self) -> Result<(), DataViewError> {
        Ok(())
    }

    fn logical_owner_bytes(&self) -> Result<usize, DataViewError> {
        Ok(self.values.len() * 8 + self.asset_keys.len() * 8 + self.dates.len() * 8 + 512)
    }
}

#[derive(Clone)]
struct SyntheticObservationsView {
    at: Timestamp,
    instruments: Vec<InstrumentId>,
    symbols: Vec<String>,
    dates: Vec<TradingDate>,
    index_close: Vec<f64>,
    fields: BTreeMap<String, (Vec<f64>, Vec<Option<MissingReason>>)>,
    has_suspensions: bool,
    whole_day: Option<Vec<bool>>,
    before_listing: Option<Vec<bool>>,
    known: Option<Vec<bool>>,
    fingerprint: String,
}

impl DailyStyleObservationsView for SyntheticObservationsView {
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
        &self.fingerprint
    }

    fn estimated_allocation_bytes(&self) -> usize {
        self.dates.len() * self.instruments.len() * 64 + 4096
    }

    fn has_suspension_support(&self) -> bool {
        self.has_suspensions
    }

    fn suspension_whole_day(&self) -> Option<&[bool]> {
        self.whole_day.as_deref()
    }

    fn suspension_before_listing(&self) -> Option<&[bool]> {
        self.before_listing.as_deref()
    }

    fn suspension_known(&self) -> Option<&[bool]> {
        self.known.as_deref()
    }

    fn field_values(&self, name: &str) -> Result<&[f64], DataViewError> {
        self.fields
            .get(name)
            .map(|(v, _)| v.as_slice())
            .ok_or_else(|| DataViewError::new(format!("missing field {name}")))
    }

    fn field_missing(&self, name: &str) -> Result<&[Option<MissingReason>], DataViewError> {
        self.fields
            .get(name)
            .map(|(_, m)| m.as_slice())
            .ok_or_else(|| DataViewError::new(format!("missing field {name}")))
    }

    fn effective_channel(&self, name: &str) -> Result<EffectiveChannelView<'_>, DataViewError> {
        let (v, m) = self
            .fields
            .get(name)
            .ok_or_else(|| DataViewError::new(format!("missing field {name}")))?;
        let derived = if self.has_suspensions {
            vec![false; v.len()]
        } else {
            Vec::new()
        };
        Ok(EffectiveChannelView {
            values: Cow::Borrowed(v.as_slice()),
            missing: Cow::Borrowed(m.as_slice()),
            derived,
        })
    }
}

struct SyntheticStyleInputView {
    obs: SyntheticObservationsView,
    ind: SyntheticIndustryView,
}

impl DailyStyleInputView for SyntheticStyleInputView {
    fn observations_view(&self) -> &dyn DailyStyleObservationsView {
        &self.obs
    }

    fn industries_view(&self) -> &dyn IndustryMembershipView {
        &self.ind
    }

    fn estimated_allocation_bytes(&self) -> usize {
        self.obs.estimated_allocation_bytes() + self.ind.logical_owner_bytes().unwrap_or(0)
    }
}

struct SyntheticProjectionView {
    obs: SyntheticObservationsView,
    ind: SyntheticIndustryView,
    eligible_rows: Vec<usize>,
    held_rows: Vec<usize>,
    industry_rows: Vec<usize>,
    benchmark_weights: Vec<f64>,
    age_eligible: Vec<bool>,
    suspension_known: Vec<bool>,
    fingerprint: String,
}

impl DailyStyleProjectionView for SyntheticProjectionView {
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
        &self.held_rows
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
        &self.fingerprint
    }

    fn estimated_allocation_bytes(&self) -> usize {
        self.obs.estimated_allocation_bytes() + 2048
    }
}

struct SyntheticTerminationView {
    blocked: BTreeMap<String, Timestamp>,
    valid: bool,
}

impl TerminationNoticeView for SyntheticTerminationView {
    fn estimated_allocation_bytes(&self) -> usize {
        self.blocked.len() * 64 + 256
    }

    fn validate(&self) -> Result<(), DataViewError> {
        if self.valid {
            Ok(())
        } else {
            Err(DataViewError::new("synthetic termination view invalid"))
        }
    }

    fn blocks(&self, symbol: &str, decision_at: Timestamp) -> Result<bool, DataViewError> {
        self.validate()?;
        Ok(self
            .blocked
            .get(symbol)
            .is_some_and(|effective_at| decision_at >= *effective_at))
    }
}

// ---------------------------------------------------------------------------
// Synthetic Projected Controls Fixture Builder
// ---------------------------------------------------------------------------

struct ControlFixtureConfig {
    n: usize,
    history_sessions: usize,
    return_sessions: usize,
    at: Timestamp,
    market_tz: MarketTz,
    industry_as_of_override: Option<TradingDate>,
    descriptors: Vec<StyleDescriptorKind>,
    missing_pb_rows: Vec<usize>,
    age_ineligible_rows: Vec<usize>,
    held_weights: Option<Vec<f64>>,
    benchmark_override: Option<Vec<f64>>,
}

struct BuiltControlFixture {
    style_input: SyntheticStyleInputView,
    projection: SyntheticProjectionView,
    styles: DailyStyleReport,
    returns: SyntheticReturnView,
    compact_cov: CompactCovarianceView,
    dense_cov: CovarianceView,
    target_positions: Vec<f64>,
    previous_weights: Option<Vec<f64>>,
    declaration: DailyStyleDeclaration,
}

fn default_controls() -> LongOnlyControls {
    LongOnlyControls {
        max_position: 0.25,
        one_way_turnover_limit: 0.35,
        industry_active_bound: 0.05,
        style_active_bound: 0.20,
        risk_aversion: 2.0,
        position_tracking_penalty: 1.0,
        turnover_penalty: 0.01,
        solver: ClarabelSolverDeclaration {
            tolerance: 1e-8,
            max_iterations: 500,
        },
    }
}

fn build_control_fixture(cfg: ControlFixtureConfig) -> BuiltControlFixture {
    let as_of = cfg
        .industry_as_of_override
        .unwrap_or_else(|| cfg.at.trading_date_in(cfg.market_tz).unwrap());
    let obs_as_of = cfg.at.trading_date_in(cfg.market_tz).unwrap();
    let h = cfg.history_sessions;
    let n = cfg.n;
    let dates: Vec<TradingDate> = (0..h)
        .map(|d| TradingDate::from_days(obs_as_of.days() - h as u64 + d as u64))
        .collect();

    let mut rng = SplitMixLcg::new(0xB00C_51A6_E1B0_0001);
    let mut idx_level = 3800.0;
    let mut index_close = Vec::with_capacity(h);
    for _ in 0..h {
        idx_level *= 1.0 + rng.next_unit() * 0.02;
        index_close.push(idx_level);
    }

    let cells = h * n;
    let mut close = vec![0.0; cells];
    let mut cap = vec![0.0; cells];
    let mut turnover = vec![0.0; cells];
    let mut pb = vec![0.0; cells];
    let mut pb_missing = vec![None; cells];
    let mut prices: Vec<f64> = (0..n).map(|i| 12.0 + 1.5 * i as f64).collect();

    for t in 0..h {
        let mkt = if t == 0 {
            0.0
        } else {
            index_close[t] / index_close[t - 1] - 1.0
        };
        for (i, price) in prices.iter_mut().enumerate() {
            if t > 0 {
                let beta = 0.55 + 0.09 * (i % 6) as f64;
                let r = (beta * mkt + rng.next_unit() * 0.035).clamp(-0.08, 0.08);
                *price *= 1.0 + r;
            }
            let x = i as f64 / (n.saturating_sub(1).max(1)) as f64;
            let idx = t * n + i;
            close[idx] = *price;
            cap[idx] =
                (18.0 + 5.0 * x + (x - 0.5).powi(3)).exp() * (*price / (12.0 + 1.5 * i as f64));
            turnover[idx] = (0.35 + 0.30 * ((i * 5) % n) as f64 + rng.next_unit() * 0.1).max(0.05);
            pb[idx] = 0.75 + 0.35 * ((i * 3) % n) as f64 + rng.next_unit() * 0.12;
        }
    }
    for &row in &cfg.missing_pb_rows {
        let last_idx = (h - 1) * n + row;
        pb[last_idx] = f64::NAN;
        pb_missing[last_idx] = Some(MissingReason::Missing);
    }

    let mut fields = BTreeMap::new();
    fields.insert("close".into(), (close.clone(), vec![None; cells]));
    fields.insert("total_mv".into(), (cap, vec![None; cells]));
    fields.insert("turnover_rate".into(), (turnover, vec![None; cells]));
    fields.insert("pb".into(), (pb, pb_missing));

    let instruments: Vec<InstrumentId> =
        (1..=n as u64).map(|k| InstrumentId::new(k * 10)).collect();
    let asset_keys: Vec<u64> = instruments.iter().map(|id| id.as_u64()).collect();
    let symbols: Vec<String> = (0..n).map(|i| format!("SYN{i:03}")).collect();

    let obs = SyntheticObservationsView {
        at: cfg.at,
        instruments,
        symbols,
        dates: dates.clone(),
        index_close,
        fields,
        has_suspensions: true,
        whole_day: Some(vec![false; cells]),
        before_listing: Some(vec![false; cells]),
        known: Some(vec![true; cells]),
        fingerprint: synthetic_sha256("book-ctrl-obs"),
    };
    let ind = SyntheticIndustryView {
        as_of,
        asset_keys: asset_keys.clone(),
        industries: (0..n)
            .map(|i| match i % 3 {
                0 => "FIN".to_string(),
                1 => "IND".to_string(),
                _ => "TECH".to_string(),
            })
            .collect(),
        fingerprint: synthetic_sha256("book-ctrl-ind"),
    };

    let style_input = SyntheticStyleInputView {
        obs: obs.clone(),
        ind: ind.clone(),
    };

    let benchmark_weights = cfg
        .benchmark_override
        .unwrap_or_else(|| vec![1.0 / (n as f64); n]);
    let held_rows: Vec<usize> = cfg
        .held_weights
        .as_ref()
        .map(|h_w| {
            h_w.iter()
                .enumerate()
                .filter_map(|(i, &w)| (w != 0.0).then_some(i))
                .collect()
        })
        .unwrap_or_default();
    let mut age_eligible = vec![true; n];
    for &row in &cfg.age_ineligible_rows {
        age_eligible[row] = false;
    }

    let proj_fp = synthetic_sha256(&format!(
        "book-ctrl-proj-{}-{}-{}",
        cfg.descriptors.len(),
        obs_as_of.days(),
        as_of.days()
    ));
    let projection = SyntheticProjectionView {
        obs,
        ind,
        eligible_rows: (0..n).collect(),
        held_rows,
        industry_rows: (0..n).collect(),
        benchmark_weights: benchmark_weights.clone(),
        age_eligible,
        suspension_known: vec![true; n],
        fingerprint: proj_fp.clone(),
    };

    let declaration = DailyStyleDeclaration {
        descriptors: cfg.descriptors,
        market_tz: cfg.market_tz,
        beta_lookback_sessions: 15,
        beta_minimum_observations: 8,
        momentum_lookback_sessions: 12,
        momentum_skip_sessions: 2,
        liquidity_sessions: 5,
        verified_suspensions: true,
        ..DailyStyleDeclaration::asia_barra7()
    };
    let styles = projected_daily_styles(&projection, &declaration, TEST_CAP).unwrap();
    let cov_rows = styles.covariance_rows(&projection).unwrap();
    let cov_keys: Vec<u64> = cov_rows.iter().map(|&i| asset_keys[i]).collect();

    let t = cfg.return_sessions;
    assert!(t < h, "return_sessions must be < history_sessions");
    let ret_dates = dates[h - t..h].to_vec();
    let nc = cov_rows.len();
    let mut ret_values = Vec::with_capacity(t * nc);
    for r in 0..t {
        let day_idx = h - t + r;
        for &asset_row in &cov_rows {
            let p_now = close[day_idx * n + asset_row];
            let p_prev = close[(day_idx - 1) * n + asset_row];
            ret_values.push(p_now / p_prev - 1.0);
        }
    }

    let returns = SyntheticReturnView {
        rebalance_at: cfg.at,
        asset_keys: cov_keys,
        dates: ret_dates,
        values: ret_values,
        lookback_sessions: t,
        minimum_observations: t,
        fingerprint: synthetic_sha256(&format!("book-ctrl-ret-{proj_fp}")),
        parent_fingerprint: Some(proj_fp),
    };
    let lw_decl = LedoitWolfDeclaration {
        lookback_sessions: t,
        minimum_observations: t,
    };
    let compact_cov = compact_ledoit_wolf_from_view(&lw_decl, &returns, cfg.at, TEST_CAP).unwrap();
    let dense_cov = ledoit_wolf_from_view(&lw_decl, &returns, cfg.at).unwrap();

    // Build deterministic synthetic target positions centered around benchmark tilts.
    let mut target_positions = Vec::with_capacity(n);
    for (i, &b) in benchmark_weights.iter().enumerate() {
        let tilt = 0.012 * (((i % 5) as f64) - 2.0);
        target_positions.push((b + tilt).max(0.0));
    }
    let sum_p: f64 = target_positions.iter().sum();
    if sum_p > 0.0 {
        for v in &mut target_positions {
            *v /= sum_p;
        }
    }

    BuiltControlFixture {
        style_input,
        projection,
        styles,
        returns,
        compact_cov,
        dense_cov,
        target_positions,
        previous_weights: cfg.held_weights,
        declaration,
    }
}

// ---------------------------------------------------------------------------
// 1. Controls Tests: Dynamic K, MarketTz, Pinning, Compact Cov, AMD Fill Bound
// ---------------------------------------------------------------------------

#[test]
fn controls_dynamic_k_1_3_and_7_style_factors() {
    let at = Timestamp::from_civil_utc(2025, 4, 2, 7, 0, 0, 0).unwrap();
    let controls = default_controls();

    let slates: Vec<(usize, Vec<StyleDescriptorKind>)> = vec![
        (1, vec![StyleDescriptorKind::Size]),
        (
            3,
            vec![
                StyleDescriptorKind::Momentum,
                StyleDescriptorKind::Beta,
                StyleDescriptorKind::BookToPrice,
            ],
        ),
        (7, StyleModelPreset::AsiaBarra7.declaration().descriptors),
    ];

    for (expected_k, descriptors) in slates {
        let fx = build_control_fixture(ControlFixtureConfig {
            n: 18,
            history_sessions: 25,
            return_sessions: 15,
            at,
            market_tz: MarketTz::AsiaShanghai,
            industry_as_of_override: None,
            descriptors,
            missing_pb_rows: Vec::new(),
            age_ineligible_rows: Vec::new(),
            held_weights: None,
            benchmark_override: None,
        });

        // Also confirm DailyStyleInputView double works directly with `alfars_risk::daily_styles`.
        let standalone_styles = daily_styles(&fx.style_input, &fx.declaration, TEST_CAP).unwrap();
        assert_eq!(standalone_styles.style_names().len(), expected_k);

        let input = ProjectedLongOnlyControlInput {
            termination_notices: None,
            projection: &fx.projection,
            styles: &fx.styles,
            covariance_source: &fx.returns,
            covariance: &fx.compact_cov,
            target_positions: &fx.target_positions,
            previous_weights: None,
            controls: &controls,
            max_task_allocation_bytes: TEST_CAP,
        };
        let out = solve_projected_long_only_controls(&input).unwrap();
        assert_eq!(out.weights.len(), 18);
        assert_eq!(out.style_active.len(), expected_k);
        assert_eq!(out.industry_active.len(), 3);
        assert_eq!(out.one_way_turnover, None);
        assert!(out.iterations > 0);
        assert!(out.allocation_bytes <= TEST_CAP);
        assert!(out.max_constraint_violation <= controls.solver.tolerance);
        assert!((out.weights.iter().sum::<f64>() - 1.0).abs() <= controls.solver.tolerance);
        for &w in &out.weights {
            assert!(w >= 0.0 && w <= controls.max_position + controls.solver.tolerance);
        }
        for (_, ind_active) in &out.industry_active {
            assert!(ind_active.abs() <= controls.industry_active_bound + controls.solver.tolerance);
        }
        for ((name, sty_active), expected_name) in
            out.style_active.iter().zip(fx.styles.style_names())
        {
            assert_eq!(name, expected_name);
            assert!(sty_active.abs() <= controls.style_active_bound + controls.solver.tolerance);
        }
    }
}

#[test]
fn controls_non_china_market_tz_utc_and_tokyo_alignment_and_mismatch() {
    // 2025-04-02 18:00:00 UTC -> 2025-04-02 in UTC, 2025-04-03 in UTC+9 (FixedOffsetMinutes(540)).
    let at = Timestamp::from_civil_utc(2025, 4, 2, 18, 0, 0, 0).unwrap();
    let utc_day = at.trading_date_in(MarketTz::Utc).unwrap();
    let tokyo_tz = MarketTz::FixedOffsetMinutes(540);
    let tokyo_day = at.trading_date_in(tokyo_tz).unwrap();
    assert_eq!(tokyo_day.days(), utc_day.days() + 1);

    let controls = default_controls();

    for tz in [MarketTz::Utc, tokyo_tz] {
        let fx = build_control_fixture(ControlFixtureConfig {
            n: 18,
            history_sessions: 25,
            return_sessions: 15,
            at,
            market_tz: tz,
            industry_as_of_override: None,
            descriptors: vec![
                StyleDescriptorKind::Size,
                StyleDescriptorKind::Beta,
                StyleDescriptorKind::BookToPrice,
            ],
            missing_pb_rows: Vec::new(),
            age_ineligible_rows: Vec::new(),
            held_weights: None,
            benchmark_override: None,
        });
        let input = ProjectedLongOnlyControlInput {
            termination_notices: None,
            projection: &fx.projection,
            styles: &fx.styles,
            covariance_source: &fx.returns,
            covariance: &fx.compact_cov,
            target_positions: &fx.target_positions,
            previous_weights: None,
            controls: &controls,
            max_task_allocation_bytes: TEST_CAP,
        };
        let out = solve_projected_long_only_controls(&input).unwrap();
        assert_eq!(out.style_active.len(), 3);
        assert!(out.max_constraint_violation <= controls.solver.tolerance);
    }

    // Passing UTC civil date when styles.declaration().market_tz is UTC+9 must fail closed!
    let mismatched = build_control_fixture(ControlFixtureConfig {
        n: 18,
        history_sessions: 25,
        return_sessions: 15,
        at,
        market_tz: tokyo_tz,
        industry_as_of_override: Some(utc_day),
        descriptors: vec![StyleDescriptorKind::Size],
        missing_pb_rows: Vec::new(),
        age_ineligible_rows: Vec::new(),
        held_weights: None,
        benchmark_override: None,
    });
    let bad_input = ProjectedLongOnlyControlInput {
        termination_notices: None,
        projection: &mismatched.projection,
        styles: &mismatched.styles,
        covariance_source: &mismatched.returns,
        covariance: &mismatched.compact_cov,
        target_positions: &mismatched.target_positions,
        previous_weights: None,
        controls: &controls,
        max_task_allocation_bytes: TEST_CAP,
    };
    assert!(matches!(
        solve_projected_long_only_controls(&bad_input),
        Err(FeasibilityError::Declaration { .. })
    ));
}

#[test]
fn controls_pinning_termination_forced_exit_incomplete_benchmark_and_zero_turnover_carry() {
    let at = Timestamp::from_civil_utc(2025, 4, 2, 7, 0, 0, 0).unwrap();
    let n = 18;
    // Construct benchmark with exact weights: small weight on asset 0 (terminated), 0 on asset 1
    // (age-ineligible), explicit benchmark pin 0.04 on asset 2 (missing BookToPrice style).
    let mut benchmark = vec![0.0; n];
    benchmark[0] = 0.02;
    benchmark[1] = 0.0;
    benchmark[2] = 0.04;
    let rem = (1.0 - 0.06) / 15.0;
    for w in &mut benchmark[3..n] {
        *w = rem;
    }

    // Previous carried book holds asset 0 (0.04 -> must forced-exit to 0.0 on termination notice),
    // asset 2 (0.04 -> pinned to benchmark), and remaining weight spread across 3..n.
    let mut prev = vec![0.0; n];
    prev[0] = 0.04;
    prev[2] = 0.04;
    let rem_prev = (1.0 - 0.08) / 15.0;
    for w in &mut prev[3..n] {
        *w = rem_prev;
    }

    let fx = build_control_fixture(ControlFixtureConfig {
        n,
        history_sessions: 25,
        return_sessions: 15,
        at,
        market_tz: MarketTz::Utc,
        industry_as_of_override: None,
        descriptors: vec![StyleDescriptorKind::Size, StyleDescriptorKind::BookToPrice],
        missing_pb_rows: vec![2],
        age_ineligible_rows: vec![1],
        held_weights: Some(prev.clone()),
        benchmark_override: Some(benchmark.clone()),
    });

    let mut blocked = BTreeMap::new();
    blocked.insert("SYN000".to_string(), at);
    let notices = SyntheticTerminationView {
        blocked,
        valid: true,
    };

    let controls = LongOnlyControls {
        industry_active_bound: 0.08,
        style_active_bound: 0.25,
        one_way_turnover_limit: 0.30,
        ..default_controls()
    };
    let input = ProjectedLongOnlyControlInput {
        termination_notices: Some(&notices),
        projection: &fx.projection,
        styles: &fx.styles,
        covariance_source: &fx.returns,
        covariance: &fx.compact_cov,
        target_positions: &fx.target_positions,
        previous_weights: fx.previous_weights.as_deref(),
        controls: &controls,
        max_task_allocation_bytes: TEST_CAP,
    };
    let out = solve_projected_long_only_controls(&input).unwrap();
    // Terminated asset 0 forced exit to exact +0.0.
    assert_eq!(out.weights[0].to_bits(), 0.0_f64.to_bits());
    // Age-ineligible asset 1 pinned to exact +0.0.
    assert_eq!(out.weights[1].to_bits(), 0.0_f64.to_bits());
    // Incomplete-style asset 2 pinned bit-exactly to benchmark weight 0.04.
    assert_eq!(out.weights[2].to_bits(), benchmark[2].to_bits());
    assert!(out.one_way_turnover.unwrap() <= controls.one_way_turnover_limit + 1e-8);
    assert!(out.max_constraint_violation <= controls.solver.tolerance);

    // Tight turnover cap smaller than mandatory forced exit of 0.04 fails closed as InfeasibleSet.
    let tight_to = LongOnlyControls {
        one_way_turnover_limit: 0.01,
        ..controls.clone()
    };
    let tight_input = ProjectedLongOnlyControlInput {
        controls: &tight_to,
        ..input
    };
    assert!(matches!(
        solve_projected_long_only_controls(&tight_input),
        Err(FeasibilityError::InfeasibleSet { .. })
    ));

    // Invalid TerminationNoticeView fails closed as Declaration.
    let bad_notices = SyntheticTerminationView {
        blocked: BTreeMap::new(),
        valid: false,
    };
    let bad_notice_input = ProjectedLongOnlyControlInput {
        termination_notices: Some(&bad_notices),
        ..input
    };
    assert!(matches!(
        solve_projected_long_only_controls(&bad_notice_input),
        Err(FeasibilityError::Declaration { .. })
    ));

    // Zero one-way turnover limit pins all assets to previous_weights (`w_i == w_i^prev`) with 0 Clarabel iters.
    // Use exact dyadic weights (16 * 0.0625 == 1.0 bit-for-bit) so carried cash residual is exact 0.0.
    let mut carry_bench = vec![0.0; n];
    for w in &mut carry_bench[2..n] {
        *w = 0.0625;
    }
    let carry_fx = build_control_fixture(ControlFixtureConfig {
        n,
        history_sessions: 25,
        return_sessions: 15,
        at,
        market_tz: MarketTz::Utc,
        industry_as_of_override: None,
        descriptors: vec![StyleDescriptorKind::Size, StyleDescriptorKind::BookToPrice],
        missing_pb_rows: vec![2],
        age_ineligible_rows: vec![0, 1],
        held_weights: Some(carry_bench.clone()),
        benchmark_override: Some(carry_bench.clone()),
    });
    let zero_to_controls = LongOnlyControls {
        one_way_turnover_limit: 0.0,
        ..controls
    };
    let zero_to_input = ProjectedLongOnlyControlInput {
        termination_notices: None,
        projection: &carry_fx.projection,
        styles: &carry_fx.styles,
        covariance_source: &carry_fx.returns,
        covariance: &carry_fx.compact_cov,
        target_positions: &carry_fx.target_positions,
        previous_weights: carry_fx.previous_weights.as_deref(),
        controls: &zero_to_controls,
        max_task_allocation_bytes: TEST_CAP,
    };
    let carried = solve_projected_long_only_controls(&zero_to_input).unwrap();
    assert_eq!(carried.iterations, 0);
    assert_eq!(carried.weights, carry_bench);
    assert_eq!(carried.one_way_turnover, Some(0.0));
}

#[test]
fn controls_low_rank_compact_covariance_quadratic_consistency() {
    let at = Timestamp::from_civil_utc(2025, 4, 2, 7, 0, 0, 0).unwrap();
    let n = 18;
    let prev = vec![1.0 / (n as f64); n];
    let fx = build_control_fixture(ControlFixtureConfig {
        n,
        history_sessions: 25,
        return_sessions: 15,
        at,
        market_tz: MarketTz::AsiaShanghai,
        industry_as_of_override: None,
        descriptors: vec![
            StyleDescriptorKind::Size,
            StyleDescriptorKind::Beta,
            StyleDescriptorKind::Liquidity,
        ],
        missing_pb_rows: Vec::new(),
        age_ineligible_rows: Vec::new(),
        held_weights: Some(prev.clone()),
        benchmark_override: None,
    });
    let controls = default_controls();
    let input = ProjectedLongOnlyControlInput {
        termination_notices: None,
        projection: &fx.projection,
        styles: &fx.styles,
        covariance_source: &fx.returns,
        covariance: &fx.compact_cov,
        target_positions: &fx.target_positions,
        previous_weights: fx.previous_weights.as_deref(),
        controls: &controls,
        max_task_allocation_bytes: TEST_CAP,
    };
    let out = solve_projected_long_only_controls(&input).unwrap();
    let cov_rows = fx.styles.covariance_rows(&fx.projection).unwrap();
    let active_c: Vec<f64> = cov_rows
        .iter()
        .map(|&i| out.weights[i] - fx.projection.benchmark_weights()[i])
        .collect();

    let compact_var = fx.compact_cov.quadratic(&active_c).unwrap();
    let dense_var = portfolio_variance(fx.dense_cov.covariance.as_slice(), &active_c).unwrap();
    assert!(
        (compact_var - dense_var).abs() <= 1e-12,
        "compact_var={compact_var}, dense_var={dense_var}"
    );

    let tracking_term: f64 = out
        .weights
        .iter()
        .zip(&fx.target_positions)
        .map(|(w, p)| (w - p).powi(2))
        .sum();
    let l1_trades: f64 = out
        .weights
        .iter()
        .zip(&prev)
        .map(|(w, h)| (w - h).abs())
        .sum();
    let expected_objective = 0.5 * controls.risk_aversion * dense_var
        + 0.5 * controls.position_tracking_penalty * tracking_term
        + controls.turnover_penalty * l1_trades;
    assert!(
        (out.objective - expected_objective).abs() <= 1e-11,
        "out.objective={}, expected={expected_objective}",
        out.objective
    );
}

#[test]
fn controls_amd_fill_bound_preflight_and_resource_limit_enforcement() {
    let at = Timestamp::from_civil_utc(2025, 4, 2, 7, 0, 0, 0).unwrap();
    let fx = build_control_fixture(ControlFixtureConfig {
        n: 18,
        history_sessions: 25,
        return_sessions: 15,
        at,
        market_tz: MarketTz::Utc,
        industry_as_of_override: None,
        descriptors: vec![
            StyleDescriptorKind::Size,
            StyleDescriptorKind::Beta,
            StyleDescriptorKind::BookToPrice,
        ],
        missing_pb_rows: Vec::new(),
        age_ineligible_rows: Vec::new(),
        held_weights: None,
        benchmark_override: None,
    });
    let controls = default_controls();

    // Baseline solve establishes exact admitted AMD factorization memory bound.
    let base_input = ProjectedLongOnlyControlInput {
        termination_notices: None,
        projection: &fx.projection,
        styles: &fx.styles,
        covariance_source: &fx.returns,
        covariance: &fx.compact_cov,
        target_positions: &fx.target_positions,
        previous_weights: None,
        controls: &controls,
        max_task_allocation_bytes: TEST_CAP,
    };
    let base_out = solve_projected_long_only_controls(&base_input).unwrap();
    assert!(base_out.allocation_bytes > 1024);

    // 1) Tiny budget triggers owner admission ResourceLimit before constructing matrices.
    let tiny_input = ProjectedLongOnlyControlInput {
        max_task_allocation_bytes: 1024,
        ..base_input
    };
    match solve_projected_long_only_controls(&tiny_input) {
        Err(FeasibilityError::ResourceLimit {
            requested,
            limit,
            stage,
        }) => {
            assert_eq!(limit, 1024);
            assert!(requested > limit);
            assert!(stage.contains("owners"));
        }
        other => panic!("expected owner ResourceLimit, got {other:?}"),
    }

    // 2) Exact budget - 1 passes owner admission and triggers AMD/QDLDL fill-bound ResourceLimit.
    let tight_limit = base_out.allocation_bytes - 1;
    let tight_input = ProjectedLongOnlyControlInput {
        max_task_allocation_bytes: tight_limit,
        ..base_input
    };
    match solve_projected_long_only_controls(&tight_input) {
        Err(FeasibilityError::ResourceLimit {
            requested,
            limit,
            stage,
        }) => {
            assert_eq!(limit, tight_limit);
            assert_eq!(requested, base_out.allocation_bytes);
            assert!(stage.contains("AMD/QDLDL"));
        }
        other => panic!("expected AMD/QDLDL fill-bound ResourceLimit, got {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// 2. Legacy Neutral QP Offline Tests
// ---------------------------------------------------------------------------

#[test]
fn legacy_neutral_qp_offline_neutrality_determinism_and_resource_limits() {
    let at = Timestamp::from_civil_utc(2025, 4, 2, 7, 0, 0, 0).unwrap();
    let day = at.trading_date_in(MarketTz::AsiaShanghai).unwrap();
    let asset_keys = vec![101, 102, 103, 104, 105, 106, 107, 108];
    let n = asset_keys.len();

    let industries = SyntheticIndustryView {
        as_of: day,
        asset_keys: asset_keys.clone(),
        industries: vec![
            "FIN".into(),
            "FIN".into(),
            "FIN".into(),
            "FIN".into(),
            "TECH".into(),
            "TECH".into(),
            "TECH".into(),
            "TECH".into(),
        ],
        fingerprint: synthetic_sha256("nqp-ind"),
    };
    let benchmark = SyntheticBenchmarkView {
        trade_date: day,
        asset_keys: asset_keys.clone(),
        unit_weights: vec![0.15, 0.12, 0.13, 0.10, 0.14, 0.12, 0.14, 0.10],
        fingerprint: synthetic_sha256("nqp-bm"),
    };
    let style_input = StyleExposureInput::from_owner_values(
        day,
        asset_keys.clone(),
        vec!["size".into(), "value".into()],
        vec![
            1.0, 0.4, 2.0, 1.2, 3.0, 0.8, 4.0, 1.8, 1.5, 0.5, 2.5, 1.5, 3.5, 0.9, 4.5, 2.1,
        ],
        vec![true; n * 2],
        vec![synthetic_sha256("nqp-sty-1"), synthetic_sha256("nqp-sty-2")],
        vec![
            ExposurePreprocessDeclaration {
                winsorize_quantile: None,
                standardize: true,
            },
            ExposurePreprocessDeclaration {
                winsorize_quantile: None,
                standardize: true,
            },
        ],
    )
    .unwrap();
    let styles = style_exposures(style_input, at, MarketTz::AsiaShanghai).unwrap();

    // Correlated PD covariance matrix.
    let mut cov_data = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            cov_data[i * n + j] = if i == j {
                0.04 + 0.004 * i as f64
            } else {
                0.006 * if (i < 4) == (j < 4) { 1.0 } else { 0.3 }
            };
        }
    }
    let covariance = CovarianceView {
        model: RiskModelId::new(83),
        at,
        covariance: CovarianceMatrix::try_new(n, cov_data).unwrap(),
        version: synthetic_sha256("nqp-cov"),
        asset_keys: asset_keys.clone(),
        declaration: LedoitWolfDeclaration {
            lookback_sessions: 30,
            minimum_observations: 15,
        },
        input_fingerprint: synthetic_sha256("nqp-ret"),
        shrinkage: 0.1,
        producer_code_hash: synthetic_sha256("nqp-risk-prod"),
    };

    let strat_fp = synthetic_sha256("nqp-strat");
    let prev_run = OptRunId::from_digest([0x33; 32]);
    let request = OptRunRequest {
        strat_fingerprint: strat_fp.clone(),
        rebalance_at: at,
        previous_run: Some(prev_run),
        universe_name: "synthetic-8".into(),
        return_dataset_name: "stock_1d".into(),
        style_set: ChinaStyleExposureSet {
            dimensions: vec![
                ChinaStyleExposureDimension {
                    name: "size".into(),
                    release_id: FactorReleaseId::parse(synthetic_sha256("rel-size")).unwrap(),
                    preprocess: ExposurePreprocessDeclaration {
                        winsorize_quantile: None,
                        standardize: true,
                    },
                },
                ChinaStyleExposureDimension {
                    name: "value".into(),
                    release_id: FactorReleaseId::parse(synthetic_sha256("rel-value")).unwrap(),
                    preprocess: ExposurePreprocessDeclaration {
                        winsorize_quantile: None,
                        standardize: true,
                    },
                },
            ],
        },
        covariance: LedoitWolfDeclaration {
            lookback_sessions: 30,
            minimum_observations: 15,
        },
        objective: NeutralObjectiveDeclaration {
            risk_aversion: 1.5,
            turnover_l2: 0.25,
            regularization_l2: 1e-4,
        },
        solver: ClarabelSolverDeclaration {
            tolerance: 1e-8,
            max_iterations: 500,
        },
        constraints: NeutralConstraintDeclaration {
            max_position: Some(0.30),
            industry_neutral: true,
            style_neutral: true,
        },
        max_task_allocation_bytes: TEST_CAP,
    };

    let instruments: Vec<InstrumentId> =
        asset_keys.iter().copied().map(InstrumentId::new).collect();
    let signal = SignalValues::new(
        vec![day],
        instruments.clone(),
        vec![0.09, -0.03, 0.04, -0.05, 0.07, -0.02, 0.03, -0.06],
        vec![None; n],
    )
    .unwrap();
    let input = NeutralOptInput::from_signal_ref(
        &request,
        SignalArtifactRef {
            deterministic_fingerprint: &strat_fp,
            signal: &signal,
        },
        &signal,
    )
    .unwrap();

    let plan = preflight_neutral_resource_plan(
        &request,
        n,
        2,
        64,
        OptResourceUsage {
            sessions: 20,
            source_owner_bytes: 2048,
        },
    )
    .unwrap();
    let neutrality = NeutralityInputs {
        industries: &industries,
        benchmark: &benchmark,
        styles: &styles,
    };
    let prev_weights = benchmark.unit_weights.clone();

    let out1 =
        optimize_neutral(&input, Some(&prev_weights), &covariance, &neutrality, &plan).unwrap();
    let out2 =
        optimize_neutral(&input, Some(&prev_weights), &covariance, &neutrality, &plan).unwrap();

    // Determinism & weight-artifact identity.
    assert_eq!(out1.weights(), out2.weights());
    assert_eq!(
        out1.problem().problem_fingerprint(),
        out2.problem().problem_fingerprint()
    );
    assert_eq!(
        out1.evidence().deterministic_fingerprint(),
        out2.evidence().deterministic_fingerprint()
    );
    assert_eq!(out1.evidence().status(), "solved");
    let derived = derive_weight_artifact_id(
        out1.problem().problem_fingerprint(),
        out1.asset_keys(),
        out1.weights(),
    )
    .unwrap();
    assert_eq!(derived.as_str(), out1.evidence().weight_content_id());

    // Exact weight sum, box bounds, industry neutrality, and 2-style neutrality.
    let w = out1.weights();
    assert!((w.iter().sum::<f64>() - 1.0).abs() <= 1e-8);
    assert!(w.iter().all(|wi| (-1e-8..=0.30 + 1e-8).contains(wi)));
    let fin_active: f64 = (0..4).map(|i| w[i] - benchmark.unit_weights[i]).sum();
    let tech_active: f64 = (4..8).map(|i| w[i] - benchmark.unit_weights[i]).sum();
    assert!(fin_active.abs() <= 1e-8);
    assert!(tech_active.abs() <= 1e-8);
    for s in 0..2 {
        let sty_active: f64 = (0..n)
            .map(|i| (w[i] - benchmark.unit_weights[i]) * styles.values()[i * 2 + s])
            .sum();
        assert!(sty_active.abs() <= 1e-8, "style {s} residual={sty_active}");
    }

    // Fail-closed ResourceLimit checks: tiny byte budget, dimension cap, and plan mismatch.
    let mut tiny_req = request.clone();
    tiny_req.max_task_allocation_bytes = 512;
    assert!(matches!(
        preflight_neutral_resource_plan(
            &tiny_req,
            n,
            2,
            64,
            OptResourceUsage {
                sessions: 20,
                source_owner_bytes: 2048,
            },
        ),
        Err(FeasibilityError::ResourceLimit { .. })
    ));
    assert!(matches!(
        preflight_neutral_resource_plan(
            &request,
            5_001,
            2,
            64,
            OptResourceUsage {
                sessions: 20,
                source_owner_bytes: 2048,
            },
        ),
        Err(FeasibilityError::ResourceLimit { .. })
    ));
    let wrong_group_plan = preflight_neutral_resource_plan(
        &request,
        n,
        3,
        64,
        OptResourceUsage {
            sessions: 20,
            source_owner_bytes: 2048,
        },
    )
    .unwrap();
    assert!(matches!(
        optimize_neutral(
            &input,
            Some(&prev_weights),
            &covariance,
            &neutrality,
            &wrong_group_plan,
        ),
        Err(FeasibilityError::ResourceLimit { .. })
    ));
}

// ---------------------------------------------------------------------------
// 3. Numerics Tests: safe_clamp, project_box_simplex, clean_numerical_zero_weights
// ---------------------------------------------------------------------------

#[test]
fn numerics_safe_clamp_and_project_box_simplex_edge_cases() {
    // safe_clamp: normal, inverted bounds, one-sided infinities, and NaN cases.
    assert_eq!(safe_clamp(0.5, 0.0, 1.0), 0.5);
    assert_eq!(safe_clamp(-0.5, 0.0, 1.0), 0.0);
    assert_eq!(safe_clamp(1.5, 0.0, 1.0), 1.0);
    assert_eq!(safe_clamp(0.5, 0.8, 0.2), 0.8);
    assert_eq!(safe_clamp(f64::NAN, 0.2, 0.8), 0.2);
    assert_eq!(safe_clamp(f64::NAN, f64::NAN, 0.8), 0.8);
    assert!(safe_clamp(f64::NAN, f64::NAN, f64::NAN).is_nan());
    assert_eq!(safe_clamp(-10.0, f64::NEG_INFINITY, 0.5), -10.0);
    assert_eq!(safe_clamp(10.0, f64::NEG_INFINITY, 0.5), 0.5);
    assert_eq!(safe_clamp(-10.0, 0.2, f64::INFINITY), 0.2);
    assert_eq!(safe_clamp(10.0, 0.2, f64::INFINITY), 10.0);

    // project_box_simplex: empty no-op.
    let mut empty: Vec<f64> = Vec::new();
    project_box_simplex(&mut empty, &[], &[], 1.0);
    assert!(empty.is_empty());

    // Finite heterogeneous boxes with KKT stationarity check on interior coordinates.
    let orig = vec![0.65, 0.45, 0.20, 0.05];
    let mut w = orig.clone();
    let lb = [0.05, 0.10, 0.0, 0.05];
    let ub = [0.40, 0.50, 0.30, 0.20];
    project_box_simplex(&mut w, &lb, &ub, 1.0);
    assert!((w.iter().sum::<f64>() - 1.0).abs() <= 1e-12);
    let mut interior_shifts = Vec::new();
    for i in 0..w.len() {
        assert!(w[i] >= lb[i] - 1e-12 && w[i] <= ub[i] + 1e-12);
        if w[i] > lb[i] + 1e-9 && w[i] < ub[i] - 1e-9 {
            interior_shifts.push(orig[i] - w[i]);
        }
    }
    assert!(interior_shifts.len() >= 2);
    for shift in &interior_shifts[1..] {
        assert!((shift - interior_shifts[0]).abs() <= 1e-11);
    }

    // Half-infinite upper-only box (-inf, 0.4] with target_sum = 0.0.
    let mut w_hi = vec![0.8, 0.5, 0.2];
    project_box_simplex(&mut w_hi, &[f64::NEG_INFINITY; 3], &[0.4; 3], 0.0);
    assert!((w_hi.iter().sum::<f64>() - 0.0).abs() <= 1e-12);
    assert!(w_hi.iter().all(|&x| x <= 0.4 + 1e-12));

    // Infeasible target below sum(lb) or above sum(ub) clamps cleanly to boundary.
    let mut w_low = vec![0.5, 0.5];
    project_box_simplex(&mut w_low, &[0.3, 0.4], &[0.8, 0.8], 0.2);
    assert_eq!(w_low, vec![0.3, 0.4]);

    let mut w_high = vec![0.1, 0.1];
    project_box_simplex(&mut w_high, &[0.0, 0.0], &[0.2, 0.3], 1.0);
    assert_eq!(w_high, vec![0.2, 0.3]);

    // Non-finite target_sum falls back to coordinate-wise safe_clamp without panic.
    let mut w_nf = vec![-0.5, 0.25, 2.0];
    project_box_simplex(&mut w_nf, &[0.0, 0.0, 0.0], &[1.0, 1.0, 1.0], f64::NAN);
    assert_eq!(w_nf, vec![0.0, 0.25, 1.0]);
    assert!(!w_nf[0].is_sign_negative());
}

#[test]
fn numerics_clean_numerical_zero_weights_pass_and_fail_closed_boundaries() {
    // Pass: tiny negative solver dust within min(tol, 1e-12) snaps to +0.0.
    let mut pass = vec![0.6, -4e-13, -0.0, 0.4 + 4e-13];
    let (count, mass) = clean_numerical_zero_weights(&mut pass, 1e-8).unwrap();
    assert_eq!(count, 1);
    assert!((mass - 4e-13).abs() <= 1e-24);
    assert_eq!(pass[1], 0.0);
    assert!(!pass[1].is_sign_negative());
    assert!(!pass[2].is_sign_negative());

    // Fail-closed: tolerance looser than 1e-12 still capped at 1e-12; no mutation on error.
    let orig_cap = vec![0.5, -2e-12, 0.5 + 2e-12];
    let mut w_cap = orig_cap.clone();
    assert!(matches!(
        clean_numerical_zero_weights(&mut w_cap, 1e-6),
        Err(FeasibilityError::InfeasibleSet { .. })
    ));
    assert_eq!(w_cap, orig_cap);

    // Fail-closed: tolerance stricter than 1e-12 (1e-14) rejects 5e-14 without mutation.
    let orig_strict = vec![0.5, -5e-14, 0.5 + 5e-14];
    let mut w_strict = orig_strict.clone();
    assert!(matches!(
        clean_numerical_zero_weights(&mut w_strict, 1e-14),
        Err(FeasibilityError::InfeasibleSet { .. })
    ));
    assert_eq!(w_strict, orig_strict);

    // Fail-closed: non-finite -inf negative mass rejected without mutation.
    let orig_inf = vec![0.5, f64::NEG_INFINITY];
    let mut w_inf = orig_inf.clone();
    assert!(matches!(
        clean_numerical_zero_weights(&mut w_inf, 1e-8),
        Err(FeasibilityError::InfeasibleSet { .. })
    ));
    assert_eq!(w_inf, orig_inf);
}

// ---------------------------------------------------------------------------
// 4. Book Tests: Explicit MarketTz, Tamper Detection, Deterministic L0a Hash
// ---------------------------------------------------------------------------

#[test]
fn book_verified_metadata_explicit_market_tz_tamper_and_canonical_hash() {
    // Rollover instant: 2025-04-02 18:00:00 UTC -> 2025-04-02 in UTC, 2025-04-03 in Asia/Shanghai.
    let at = Timestamp::from_civil_utc(2025, 4, 2, 18, 0, 0, 0).unwrap();
    let utc_day = at.trading_date_in(MarketTz::Utc).unwrap();
    let sh_day = at.trading_date_in(MarketTz::AsiaShanghai).unwrap();
    assert_eq!(sh_day.days(), utc_day.days() + 1);

    let markers = NumericalQualityMarkers {
        condition_number: Some(12.5),
        solve_status: SolveStatus::Converged,
        constraint_violations: Vec::new(),
    };
    let weight_id = WeightArtifactId::from_digest([0x5a; 32]);
    let sig_fp = synthetic_sha256("book-signal-v1");
    let assets = vec![InstrumentId::new(10), InstrumentId::new(20)];

    let book_utc = Book::verified_metadata(
        at,
        assets.clone(),
        markers.clone(),
        &weight_id,
        &sig_fp,
        MarketTz::Utc,
    )
    .unwrap();
    let book_utc_repeat = Book::verified_metadata(
        at,
        assets.clone(),
        markers.clone(),
        &weight_id,
        &sig_fp,
        MarketTz::Utc,
    )
    .unwrap();
    let book_sh = Book::verified_metadata(
        at,
        assets.clone(),
        markers.clone(),
        &weight_id,
        &sig_fp,
        MarketTz::AsiaShanghai,
    )
    .unwrap();

    // Deterministic L0a canonical hashing & explicit timezone date projection.
    assert_eq!(book_utc.fingerprint(), book_utc_repeat.fingerprint());
    assert_eq!(book_utc.fingerprint().len(), 64);
    assert_eq!(book_utc.rebalance_dates(), &[utc_day]);
    assert_eq!(book_sh.rebalance_dates(), &[sh_day]);

    // Validating with the matching MarketTz succeeds; mismatched MarketTz fails closed.
    book_utc.validate_verified_metadata(MarketTz::Utc).unwrap();
    book_sh
        .validate_verified_metadata(MarketTz::AsiaShanghai)
        .unwrap();
    assert!(matches!(
        book_utc.validate_verified_metadata(MarketTz::AsiaShanghai),
        Err(FeasibilityError::Declaration { .. })
    ));
    assert!(matches!(
        book_sh.validate_verified_metadata(MarketTz::Utc),
        Err(FeasibilityError::Declaration { .. })
    ));

    // Mutating payload inputs changes the L0a canonical fingerprint.
    let other_sig_book = Book::verified_metadata(
        at,
        assets.clone(),
        markers.clone(),
        &weight_id,
        &synthetic_sha256("book-signal-v2"),
        MarketTz::Utc,
    )
    .unwrap();
    assert_ne!(book_utc.fingerprint(), other_sig_book.fingerprint());

    // Tamper detection via canonical JSON round-trip (zero serde_json dependency).
    let raw_json = String::from_utf8(canonical_json_to_vec(&book_utc).unwrap()).unwrap();
    let limits = JsonLimits::new(64 * 1024, JsonLimits::DEFAULT_MAX_DEPTH);
    let clean_roundtrip: Book = deserialize_json_bounded(raw_json.as_bytes(), limits).unwrap();
    clean_roundtrip
        .validate_verified_metadata(MarketTz::Utc)
        .unwrap();

    // Tamper 1: mutate signal fingerprint without updating book fingerprint.
    let tampered_sig_json = raw_json.replace(&sig_fp, &synthetic_sha256("tampered-signal"));
    assert_ne!(tampered_sig_json, raw_json);
    let tampered_sig: Book =
        deserialize_json_bounded(tampered_sig_json.as_bytes(), limits).unwrap();
    assert!(matches!(
        tampered_sig.validate_verified_metadata(MarketTz::Utc),
        Err(FeasibilityError::Declaration { .. })
    ));

    // Tamper 2: mutate source from "optimized" to "signal_direct".
    let tampered_src_json = raw_json.replace("\"optimized\"", "\"signal_direct\"");
    assert_ne!(tampered_src_json, raw_json);
    let tampered_src: Book =
        deserialize_json_bounded(tampered_src_json.as_bytes(), limits).unwrap();
    assert!(matches!(
        tampered_src.validate_verified_metadata(MarketTz::Utc),
        Err(FeasibilityError::Declaration { .. })
    ));

    // General Book::metadata lacks verified neutral metadata and fails closed.
    let general_book = Book::metadata(
        vec![utc_day],
        assets,
        vec![markers],
        Vec::new(),
        BookSource::Optimized,
        weight_id.as_str().to_string(),
        "sig-v1",
    )
    .unwrap();
    assert!(matches!(
        general_book.validate_verified_metadata(MarketTz::Utc),
        Err(FeasibilityError::Declaration { .. })
    ));
}
