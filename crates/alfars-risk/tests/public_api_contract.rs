//! External consumer contract test for `alfars-risk` (ADR-012 Stage 1b).
//!
//! Exercises the public crate surface strictly with L0 (`alfars-core`, `alfars-contracts`)
//! synthetic views — zero L1 (`alfars-data`), zero `serde_json`, zero disk I/O.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::io::Write as _;
use std::sync::Arc;

use alfars_contracts::market::data_views::{
    DailyReturnView, DailyStyleInputView, DailyStyleObservationsView, DailyStyleProjectionView,
    DataViewError, EffectiveChannelView, IndustryMembershipView,
};
use alfars_contracts::market::missing::MissingReason;
use alfars_core::codec::canonical_json::Sha256Sink;
use alfars_core::ids::{InstrumentId, Sha256Hex};
use alfars_core::time::{MarketTz, Timestamp, TradingDate};
use alfars_risk::legacy::book_compat::{
    ConstraintDecl, ConstraintDeclId, ConstraintKind, Exposure, GroupDecl, PortfolioBudget,
    RiskAssessment,
};
use alfars_risk::{
    CovarianceMatrix, CovarianceRef, DailyStyleDeclaration, ExposurePreprocessDeclaration,
    LedoitWolfDeclaration, MaskedCovarianceEstimate, MaskedCovarianceMethod, RiskModelId,
    StyleDescriptorKind, StyleExposureInput, StyleModelPreset, compact_ledoit_wolf_from_view,
    compact_lw_workspace_bytes, condition_number, count_finite_returns_in_window, daily_styles,
    daily_styles_from_observations, dense_lw_workspace_bytes, diagonal_variance_masked,
    effective_rank_eigen, estimate_masked_covariance, ewma_covariance_pairwise_psd,
    expand_to_dense, ledoit_wolf_from_view, ledoit_wolf_pairwise_psd, marginal_risk_contribution,
    portfolio_variance, portfolio_vol, project_psd_in_place, projected_daily_styles,
    projected_pure_style_portfolios, pure_style_portfolios, pure_style_portfolios_with_pins,
    risk_contributions, sample_covariance_complete_case, shrink_off_diagonal, style_exposures,
};

const CAP: usize = 64 * 1024 * 1024;

fn sha256_tag(tag: &str) -> String {
    let mut sink = Sha256Sink::new();
    sink.write_all(tag.as_bytes()).expect("sha256 sink write");
    Sha256Hex::<()>::from_bytes(sink.finish().1).into_inner()
}

struct ContractReturns {
    at: Timestamp,
    asset_keys: Vec<u64>,
    dates: Vec<TradingDate>,
    values: Vec<f64>,
    lookback: usize,
    min_obs: usize,
    fp: String,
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
        None
    }
    fn validate_owner(&self) -> Result<(), DataViewError> {
        Ok(())
    }
    fn logical_owner_bytes(&self) -> Result<usize, DataViewError> {
        Ok(self.values.len() * 8 + self.asset_keys.len() * 8 + 256)
    }
}

#[derive(Clone)]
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
        Ok(self.asset_keys.len() * 16 + 128)
    }
    fn project_assets(
        &self,
        keys: &[u64],
    ) -> Result<Box<dyn IndustryMembershipView>, DataViewError> {
        let mut projected = Vec::with_capacity(keys.len());
        for &k in keys {
            let pos = self
                .asset_keys
                .binary_search(&k)
                .map_err(|_| DataViewError::new("missing key"))?;
            projected.push(self.industries[pos].clone());
        }
        Ok(Box::new(Self {
            as_of: self.as_of,
            asset_keys: keys.to_vec(),
            industries: projected,
            fp: sha256_tag("contract-ind-proj"),
        }))
    }
}

#[derive(Clone)]
struct ContractObservations {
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

struct ContractStyleInput {
    obs: ContractObservations,
    ind: ContractIndustries,
}

impl DailyStyleInputView for ContractStyleInput {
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
        self.obs.estimated_allocation_bytes() + 1024
    }
}

fn build_contract_style_input(
    h: usize,
    n: usize,
    tz: MarketTz,
    at: Timestamp,
    has_suspensions: bool,
) -> ContractStyleInput {
    let as_of = at.trading_date_in(tz).expect("valid market_tz");
    let dates: Vec<TradingDate> = (0..h)
        .map(|d| TradingDate::from_days(as_of.days() - h as u64 + d as u64))
        .collect();
    let mut state = 0xC047_8AC7_u64;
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
    for t in 0..h {
        let mkt = if t == 0 {
            0.0
        } else {
            index_close[t] / index_close[t - 1] - 1.0
        };
        for (i, price) in px.iter_mut().enumerate() {
            if t > 0 {
                let r = ((0.5 + 0.08 * (i % 7) as f64) * mkt + next_u() * 0.03).clamp(-0.08, 0.08);
                *price *= 1.0 + r;
            }
            let x = i as f64 / (n - 1) as f64;
            let idx = t * n + i;
            close[idx] = *price;
            cap[idx] = (18.5 + 5.5 * x + (x - 0.5).powi(3)).exp() * (*price / (15.0 + i as f64));
            turnover[idx] = (0.4 + 0.35 * ((i * 5) % n) as f64 + next_u() * 0.1).max(0.05);
            pb[idx] = 0.8 + 0.4 * ((i * 3) % n) as f64 + next_u() * 0.15;
        }
    }
    let mut fields = BTreeMap::new();
    fields.insert("close".into(), (close, vec![None; cells]));
    fields.insert("total_mv".into(), (cap, vec![None; cells]));
    fields.insert("turnover_rate".into(), (turnover, vec![None; cells]));
    fields.insert("pb".into(), (pb, vec![None; cells]));
    let instruments: Vec<InstrumentId> =
        (1..=n as u64).map(|k| InstrumentId::new(k * 10)).collect();
    let asset_keys: Vec<u64> = instruments.iter().map(|id| id.as_u64()).collect();
    let obs = ContractObservations {
        at,
        instruments,
        symbols: (0..n).map(|i| format!("CON{i:03}")).collect(),
        dates,
        index_close,
        fields,
        has_suspensions,
        whole_day: has_suspensions.then(|| vec![false; cells]),
        before_listing: has_suspensions.then(|| vec![false; cells]),
        known: has_suspensions.then(|| vec![true; cells]),
        fp: sha256_tag("contract-style-obs"),
    };
    let ind = ContractIndustries {
        as_of,
        asset_keys,
        industries: (0..n).map(|i| format!("SECTOR_{}", i % 3)).collect(),
        fp: sha256_tag("contract-style-ind"),
    };
    ContractStyleInput { obs, ind }
}

#[test]
fn covariance_public_api_contract() {
    let as_of = Timestamp::from_civil_utc(2025, 4, 1, 1, 0, 0, 0).unwrap();
    let (t, n) = (30, 4);
    let mut state = 0x1234_5678_u64;
    let mut values = Vec::with_capacity(t * n);
    for _ in 0..t {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let factor = (((state >> 11) as f64) / ((1u64 << 53) as f64) - 0.5) * 0.03;
        for j in 0..n {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let idio = (((state >> 11) as f64) / ((1u64 << 53) as f64) - 0.5) * 0.02;
            values.push((0.6 + 0.1 * j as f64) * factor + idio);
        }
    }
    let view = ContractReturns {
        at: as_of,
        asset_keys: vec![1, 2, 3, 4],
        dates: (0..t)
            .map(|d| TradingDate::from_days(20_000 + d as u64))
            .collect(),
        values: values.clone(),
        lookback: t,
        min_obs: 10,
        fp: sha256_tag("contract-returns"),
    };
    let decl = LedoitWolfDeclaration {
        lookback_sessions: t,
        minimum_observations: 10,
    };
    decl.validate().unwrap();

    let dense = ledoit_wolf_from_view(&decl, &view, as_of).unwrap();
    let compact = compact_ledoit_wolf_from_view(&decl, &view, as_of, CAP).unwrap();
    dense.validate_owner().unwrap();
    compact.validate_owner().unwrap();

    let w = [0.4, -0.2, 0.5, 0.3];
    let ref_dense = CovarianceRef::Dense(&dense);
    let ref_compact = CovarianceRef::Compact(&compact);
    assert_eq!(ref_dense.asset_keys(), ref_compact.asset_keys());
    assert_eq!(ref_dense.at(), ref_compact.at());
    ref_dense.validate_owner().unwrap();
    ref_compact.validate_owner().unwrap();
    let dense_q = ref_dense.quadratic(&w).unwrap();
    let compact_q = ref_compact.quadratic(&w).unwrap();
    assert!((compact_q - dense_q).abs() <= 1e-12);

    // Risk-owned workspace sizing helpers.
    assert!(dense_lw_workspace_bytes(n, t).unwrap() > 0);
    assert!(compact_lw_workspace_bytes(n, t).unwrap() > 0);
    assert!(dense_lw_workspace_bytes(usize::MAX, t).is_err());
    assert!(compact_lw_workspace_bytes(usize::MAX, t).is_err());

    let mat = CovarianceMatrix::try_new(2, vec![1.0, 0.2, 0.2, 2.0]).unwrap();
    assert_eq!(mat.get(0, 1), Some(0.2));
    assert_eq!(mat.as_slice().len(), 4);

    // Slice covariance estimators & masked window dispatch.
    let diag = diagonal_variance_masked(&values, t, n, 10).unwrap();
    let pw = ledoit_wolf_pairwise_psd(&values, t, n, 10).unwrap();
    let sample = sample_covariance_complete_case(&values, t, n, 10).unwrap();
    let ewma = ewma_covariance_pairwise_psd(&values, t, n, 10, 15.0, 0.1).unwrap();
    assert_eq!(diag.len(), n);
    assert_eq!(pw.len(), n * n);
    assert_eq!(sample.len(), n * n);
    assert_eq!(ewma.len(), n * n);

    let counts = count_finite_returns_in_window(&values, n, 0..t);
    assert_eq!(counts, vec![t; n]);
    let masked_diag = estimate_masked_covariance(
        MaskedCovarianceMethod::Diagonal,
        &values,
        n,
        0..t,
        &[0, 2],
        10,
    )
    .unwrap();
    assert!(matches!(masked_diag, MaskedCovarianceEstimate::Diagonal(_)));
    assert_eq!(expand_to_dense(masked_diag, 2).unwrap().len(), 4);
    let masked_ewma = estimate_masked_covariance(
        MaskedCovarianceMethod::Ewma {
            halflife: 15.0,
            diag_shrink: 0.1,
        },
        &values,
        n,
        0..t,
        &[0, 1, 2, 3],
        10,
    )
    .unwrap();
    assert_eq!(expand_to_dense(masked_ewma, n).unwrap(), ewma);
}

#[test]
fn spectral_and_attribution_public_api_contract() {
    let mut indef = vec![1.0, 1.0, -1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0];
    project_psd_in_place(&mut indef, 3, 1e-4, 0.0).unwrap();
    let kappa = condition_number(&indef, 3).unwrap().unwrap();
    assert!(kappa >= 1.0 && kappa.is_finite());

    let mut shrunk = indef.clone();
    shrink_off_diagonal(&mut shrunk, 3, 0.5).unwrap();
    assert_eq!(shrunk[0], indef[0]);
    assert!((shrunk[1] - 0.5 * indef[1]).abs() <= 1e-15);

    let eye3 = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    assert!((effective_rank_eigen(&eye3, 3).unwrap() - 3.0).abs() <= 1e-12);

    let w = [0.5, 0.3, 0.2];
    let var = portfolio_variance(&indef, &w).unwrap();
    let vol = portfolio_vol(&indef, &w).unwrap();
    let mrc = marginal_risk_contribution(&indef, &w).unwrap();
    let rc = risk_contributions(&indef, &w).unwrap();
    assert!((vol * vol - var).abs() <= 1e-13);
    assert!((rc.iter().sum::<f64>() - 1.0).abs() <= 1e-13);
    let euler: f64 = w.iter().zip(&mrc).map(|(wi, mi)| wi * mi).sum();
    assert!((euler - vol).abs() <= 1e-13);
}

#[test]
fn configurable_styles_and_dynamic_k_pure_portfolios_contract() {
    let at = Timestamp::from_civil_utc(2025, 4, 2, 1, 0, 0, 0).unwrap();
    assert_eq!(
        DailyStyleDeclaration::asia_barra7(),
        StyleModelPreset::AsiaBarra7.declaration()
    );

    let input = build_contract_style_input(25, 20, MarketTz::AsiaShanghai, at, false);
    let asia_decl = DailyStyleDeclaration {
        beta_lookback_sessions: 15,
        beta_minimum_observations: 8,
        momentum_lookback_sessions: 12,
        momentum_skip_sessions: 2,
        liquidity_sessions: 5,
        ..DailyStyleDeclaration::asia_barra7()
    };
    let report7 = daily_styles(&input, &asia_decl, CAP).unwrap();
    let from_obs = daily_styles_from_observations(&input.obs, &asia_decl, CAP).unwrap();
    assert_eq!(report7.fingerprint(), from_obs.fingerprint());
    let pure7 = pure_style_portfolios(&input, &asia_decl, CAP).unwrap();
    let pinned7 = pure_style_portfolios_with_pins(&input, &asia_decl, CAP).unwrap();
    assert_eq!(pure7.weights(), pinned7.weights());
    assert!(pure7.max_exposure_error() <= 1e-9);

    // Custom K = 3 subset with UTC timezone and non-Size uniform OLS pure portfolios.
    let utc_input = build_contract_style_input(25, 20, MarketTz::Utc, at, false);
    let custom_decl = DailyStyleDeclaration {
        descriptors: vec![
            StyleDescriptorKind::Momentum,
            StyleDescriptorKind::Beta,
            StyleDescriptorKind::BookToPrice,
        ],
        market_tz: MarketTz::Utc,
        ..asia_decl.clone()
    };
    let pure3 = pure_style_portfolios(&utc_input, &custom_decl, CAP).unwrap();
    assert_eq!(
        pure3.styles().style_names(),
        &["momentum", "beta", "book_to_price"]
    );
    assert_eq!(pure3.style_exposures().len(), 9);
    assert!(pure3.max_exposure_error() <= 1e-9);

    // Projected styles + projected pure portfolios.
    let susp_input = build_contract_style_input(25, 20, MarketTz::AsiaShanghai, at, true);
    let proj = ContractProjection {
        obs: susp_input.obs,
        ind: susp_input.ind,
        eligible_rows: (0..16).collect(),
        industry_rows: (0..20).collect(),
        benchmark_weights: vec![0.05; 20],
        age_eligible: vec![true; 20],
        suspension_known: vec![true; 20],
        fp: sha256_tag("contract-proj"),
    };
    let proj_decl = DailyStyleDeclaration {
        verified_suspensions: true,
        descriptors: vec![StyleDescriptorKind::Size, StyleDescriptorKind::BookToPrice],
        ..asia_decl
    };
    let proj_styles = Arc::new(projected_daily_styles(&proj, &proj_decl, CAP).unwrap());
    let proj_pure = projected_pure_style_portfolios(&proj, proj_styles, CAP).unwrap();
    assert_eq!(proj_pure.style_exposures().len(), 4);
    assert!(proj_pure.max_exposure_error() <= 1e-9);

    // Standalone style_exposures preprocessing contract.
    let exp_in = StyleExposureInput::from_owner_values(
        at.trading_date_in(MarketTz::Utc).unwrap(),
        vec![1, 2, 3, 4],
        vec!["alpha_style".into()],
        vec![1.0, 2.0, 3.0, 4.0],
        vec![true; 4],
        vec![sha256_tag("alpha-fp")],
        vec![ExposurePreprocessDeclaration {
            winsorize_quantile: Some(0.1),
            standardize: true,
        }],
    )
    .unwrap();
    let exp_view = style_exposures(exp_in, at, MarketTz::Utc).unwrap();
    assert_eq!(exp_view.values().len(), 4);
}

#[test]
fn legacy_book_compat_dto_compile_contract() {
    let at = Timestamp::from_civil_utc(2025, 4, 2, 1, 0, 0, 0).unwrap();
    let decl = ConstraintDecl {
        id: ConstraintDeclId::new(1),
        name: "max_pos".into(),
        kind: ConstraintKind::MaxPosition,
        target: 0.05,
        tolerance: Some(0.001),
        version: "v1".into(),
        source: "contract".into(),
        group: Some(GroupDecl {
            members: vec![InstrumentId::new(10)],
            min_weight: Some(0.0),
            max_weight: Some(0.05),
        }),
    };
    let budget = PortfolioBudget {
        total: 1.0,
        allocations: vec![("eq".into(), 1.0)],
        leverage_limit: Some(1.0),
        turnover_limit: Some(0.2),
        version: "v1".into(),
    };
    let exposure = Exposure {
        model: RiskModelId::new(42),
        dimension: "size".into(),
        value: 0.0,
        at,
    };
    let assessment = RiskAssessment {
        at,
        model: RiskModelId::new(42),
        total_risk: 0.15,
        systematic_risk: 0.12,
        specific_risk: 0.09,
        exposures: vec![exposure],
        factor_contributions: vec![("size".into(), 0.01)],
        r_squared: 0.64,
    };
    assert_eq!(decl.id, ConstraintDeclId::new(1));
    assert_eq!(budget.total, 1.0);
    assert_eq!(assessment.exposures.len(), 1);
}
