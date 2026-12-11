//! Deterministic, hermetic in-memory L0 `data_views` test doubles for offline unit tests.
//!
//! Zero disk I/O, zero `alfars-data`, zero external subprocesses, zero `serde_json`.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::io::Write as _;

use alfars_contracts::market::data_views::{
    DailyReturnView, DailyStyleInputView, DailyStyleObservationsView, DailyStyleProjectionView,
    DataViewError, EffectiveChannelView, IndustryMembershipView,
};
use alfars_contracts::market::missing::MissingReason;
use alfars_core::codec::canonical_json::Sha256Sink;
use alfars_core::ids::{InstrumentId, Sha256Hex};
use alfars_core::time::{MarketTz, Timestamp, TradingDate};

pub(crate) const TEST_CAP: usize = 64 * 1024 * 1024;

pub(crate) fn synthetic_sha256(tag: &str) -> String {
    let mut sink = Sha256Sink::new();
    sink.write_all(tag.as_bytes()).unwrap();
    Sha256Hex::<()>::from_bytes(sink.finish().1).into_inner()
}

/// Deterministic LCG returning uniform values in `[-0.5, 0.5)`.
pub(crate) struct SplitMixLcg(u64);

impl SplitMixLcg {
    pub(crate) fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub(crate) fn next_unit(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
    }
}

pub(crate) fn synthetic_dates(start_days: u64, count: usize) -> Vec<TradingDate> {
    (0..count)
        .map(|offset| TradingDate::from_days(start_days + offset as u64))
        .collect()
}

pub(crate) struct SyntheticReturnView {
    pub(crate) rebalance_at: Timestamp,
    pub(crate) asset_keys: Vec<u64>,
    pub(crate) dates: Vec<TradingDate>,
    pub(crate) values: Vec<f64>,
    pub(crate) lookback_sessions: usize,
    pub(crate) minimum_observations: usize,
    pub(crate) fingerprint: String,
    pub(crate) valid_owner: bool,
}

impl SyntheticReturnView {
    pub(crate) fn new(
        rebalance_at: Timestamp,
        asset_keys: Vec<u64>,
        dates: Vec<TradingDate>,
        values: Vec<f64>,
        lookback_sessions: usize,
        minimum_observations: usize,
        tag: &str,
    ) -> Self {
        Self {
            rebalance_at,
            asset_keys,
            dates,
            values,
            lookback_sessions,
            minimum_observations,
            fingerprint: synthetic_sha256(tag),
            valid_owner: true,
        }
    }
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
        None
    }

    fn validate_owner(&self) -> Result<(), DataViewError> {
        if self.valid_owner {
            Ok(())
        } else {
            Err(DataViewError::new("synthetic return owner invalidated"))
        }
    }

    fn logical_owner_bytes(&self) -> Result<usize, DataViewError> {
        Ok(self.values.len() * 8 + self.asset_keys.len() * 8 + 256)
    }
}

pub(crate) fn synthetic_return_panel(
    t: usize,
    n: usize,
    rebalance_at: Timestamp,
    seed: u64,
) -> SyntheticReturnView {
    let mut rng = SplitMixLcg::new(seed);
    let mut values = Vec::with_capacity(t * n);
    for _ in 0..t {
        let market = rng.next_unit() * 0.03;
        let sector = rng.next_unit() * 0.02;
        for j in 0..n {
            let beta_m = 0.5 + 0.15 * (j as f64);
            let beta_s = if j % 2 == 0 { 0.4 } else { -0.3 };
            let idio = rng.next_unit() * 0.025;
            values.push(beta_m * market + beta_s * sector + idio);
        }
    }
    let asset_keys: Vec<u64> = (1..=n as u64).map(|k| k * 100).collect();
    let dates = synthetic_dates(19_000, t);
    SyntheticReturnView::new(
        rebalance_at,
        asset_keys,
        dates,
        values,
        t,
        t.clamp(2, 20),
        &format!("synthetic-returns-{t}x{n}-{seed}"),
    )
}

#[derive(Clone)]
pub(crate) struct SyntheticIndustries {
    pub(crate) as_of: TradingDate,
    pub(crate) asset_keys: Vec<u64>,
    pub(crate) industries: Vec<String>,
    pub(crate) fingerprint: String,
}

impl IndustryMembershipView for SyntheticIndustries {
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
        let str_bytes: usize = self.industries.iter().map(String::len).sum();
        Ok(self.asset_keys.len() * 8 + str_bytes + 128)
    }

    fn project_assets(
        &self,
        keys: &[u64],
    ) -> Result<Box<dyn IndustryMembershipView>, DataViewError> {
        let mut projected = Vec::with_capacity(keys.len());
        for &key in keys {
            let pos = self
                .asset_keys
                .binary_search(&key)
                .map_err(|_| DataViewError::new(format!("missing asset key {key}")))?;
            projected.push(self.industries[pos].clone());
        }
        Ok(Box::new(Self {
            as_of: self.as_of,
            asset_keys: keys.to_vec(),
            industries: projected,
            fingerprint: synthetic_sha256(&format!("{}-proj-{}", self.fingerprint, keys.len())),
        }))
    }
}

#[derive(Clone)]
pub(crate) struct SyntheticStyleObservations {
    pub(crate) at: Timestamp,
    pub(crate) observation_cutoff: Timestamp,
    pub(crate) instruments: Vec<InstrumentId>,
    pub(crate) symbols: Vec<String>,
    pub(crate) dates: Vec<TradingDate>,
    pub(crate) index_close: Vec<f64>,
    pub(crate) fields: BTreeMap<String, (Vec<f64>, Vec<Option<MissingReason>>)>,
    pub(crate) has_suspension_support: bool,
    pub(crate) whole_day: Option<Vec<bool>>,
    pub(crate) before_listing: Option<Vec<bool>>,
    pub(crate) known: Option<Vec<bool>>,
    pub(crate) fingerprint: String,
    pub(crate) estimated_allocation_bytes: usize,
}

impl SyntheticStyleObservations {
    pub(crate) fn set_cell(
        &mut self,
        field: &str,
        t: usize,
        asset: usize,
        value: f64,
        missing: Option<MissingReason>,
    ) {
        let n = self.instruments.len();
        let (values, miss) = self.fields.get_mut(field).unwrap();
        values[t * n + asset] = value;
        miss[t * n + asset] = missing;
    }

    pub(crate) fn remove_field(&mut self, field: &str) {
        self.fields.remove(field);
    }
}

impl DailyStyleObservationsView for SyntheticStyleObservations {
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
        self.observation_cutoff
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
        self.estimated_allocation_bytes
    }

    fn has_suspension_support(&self) -> bool {
        self.has_suspension_support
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
            .ok_or_else(|| DataViewError::new(format!("missing synthetic field {name}")))
    }

    fn field_missing(&self, name: &str) -> Result<&[Option<MissingReason>], DataViewError> {
        self.fields
            .get(name)
            .map(|(_, m)| m.as_slice())
            .ok_or_else(|| DataViewError::new(format!("missing synthetic field {name}")))
    }

    fn effective_channel(&self, name: &str) -> Result<EffectiveChannelView<'_>, DataViewError> {
        let (values, missing) = self
            .fields
            .get(name)
            .ok_or_else(|| DataViewError::new(format!("missing synthetic field {name}")))?;
        if !self.has_suspension_support {
            return Ok(EffectiveChannelView {
                values: Cow::Borrowed(values.as_slice()),
                missing: Cow::Borrowed(missing.as_slice()),
                derived: Vec::new(),
            });
        }
        let n = self.instruments.len();
        let h = self.dates.len();
        let whole_day = self
            .whole_day
            .as_deref()
            .ok_or_else(|| DataViewError::new("missing whole_day support"))?;
        let before_listing = self
            .before_listing
            .as_deref()
            .ok_or_else(|| DataViewError::new("missing before_listing support"))?;
        let known = self
            .known
            .as_deref()
            .ok_or_else(|| DataViewError::new("missing known support"))?;

        let mut eff_values = values.clone();
        let mut eff_missing = missing.clone();
        let mut derived = vec![false; h * n];
        for i in 0..n {
            let mut previous: Option<f64> = None;
            for t in 0..h {
                let idx = t * n + i;
                if before_listing[idx] {
                    previous = None;
                } else if missing[idx].is_none() {
                    previous = Some(values[idx]);
                } else if known[idx] && whole_day[idx] {
                    if name == "turnover_rate" {
                        eff_values[idx] = 0.0;
                        eff_missing[idx] = None;
                        derived[idx] = true;
                    } else if let Some(prev) = previous {
                        eff_values[idx] = prev;
                        eff_missing[idx] = None;
                        derived[idx] = true;
                    }
                } else {
                    previous = None;
                }
            }
        }
        Ok(EffectiveChannelView {
            values: Cow::Owned(eff_values),
            missing: Cow::Owned(eff_missing),
            derived,
        })
    }
}

#[derive(Clone)]
pub(crate) struct SyntheticStyleInput {
    pub(crate) observations: SyntheticStyleObservations,
    pub(crate) industries: SyntheticIndustries,
}

impl DailyStyleInputView for SyntheticStyleInput {
    fn observations_view(&self) -> &dyn DailyStyleObservationsView {
        &self.observations
    }

    fn industries_view(&self) -> &dyn IndustryMembershipView {
        &self.industries
    }

    fn estimated_allocation_bytes(&self) -> usize {
        self.observations.estimated_allocation_bytes
            + self.industries.logical_owner_bytes().unwrap_or(0)
    }
}

#[derive(Clone)]
pub(crate) struct SyntheticStyleProjection {
    pub(crate) observations: SyntheticStyleObservations,
    pub(crate) industries: SyntheticIndustries,
    pub(crate) eligible_rows: Vec<usize>,
    pub(crate) held_rows: Vec<usize>,
    pub(crate) industry_rows: Vec<usize>,
    pub(crate) benchmark_weights: Vec<f64>,
    pub(crate) age_eligible: Vec<bool>,
    pub(crate) suspension_known: Vec<bool>,
    pub(crate) fingerprint: String,
    pub(crate) extra_bytes: usize,
}

impl DailyStyleProjectionView for SyntheticStyleProjection {
    fn observations_view(&self) -> &dyn DailyStyleObservationsView {
        &self.observations
    }

    fn industries_view(&self) -> &dyn IndustryMembershipView {
        &self.industries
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
        self.observations.estimated_allocation_bytes + self.extra_bytes
    }
}

/// Build a well-conditioned, non-collinear synthetic style panel covering all 7 descriptors.
pub(crate) fn synthetic_style_input(
    h: usize,
    n: usize,
    n_industries: usize,
    market_tz: MarketTz,
    at: Timestamp,
    verified_suspensions: bool,
    seed: u64,
) -> SyntheticStyleInput {
    let mut rng = SplitMixLcg::new(seed);
    let as_of = at.trading_date_in(market_tz).unwrap();
    let end_days = as_of.days();
    let start_days = end_days.saturating_sub(h as u64);
    let dates = synthetic_dates(start_days, h);

    let mut index_close = Vec::with_capacity(h);
    let mut idx_level = 3000.0_f64;
    for _ in 0..h {
        let r = rng.next_unit() * 0.025 + 0.0003;
        idx_level *= 1.0 + r;
        index_close.push(idx_level);
    }

    let cells = h * n;
    let mut close = vec![0.0_f64; cells];
    let mut total_mv = vec![0.0_f64; cells];
    let mut turnover_rate = vec![0.0_f64; cells];
    let mut pb = vec![0.0_f64; cells];

    let mut prices: Vec<f64> = (0..n).map(|i| 10.0 + (i as f64) * 1.3).collect();
    let betas: Vec<f64> = (0..n)
        .map(|i| 0.4 + 1.4 * ((i % 11) as f64) / 10.0 + rng.next_unit() * 0.25)
        .collect();
    let drifts: Vec<f64> = (0..n)
        .map(|i| -0.0012 + 0.0028 * (((i * 7) % n) as f64) / (n.max(1) as f64))
        .collect();
    let vols: Vec<f64> = (0..n)
        .map(|i| 0.008 + 0.025 * (((i * 5) % n) as f64) / (n.max(1) as f64))
        .collect();
    let base_caps: Vec<f64> = (0..n)
        .map(|i| {
            // Wide nonlinear spread in log market cap ensures Size & NonlinearSize are well-conditioned.
            let x = (i as f64) / (n.saturating_sub(1).max(1) as f64);
            (18.0 + 6.5 * x + 1.2 * (x - 0.5).powi(3) + rng.next_unit() * 0.5).exp()
        })
        .collect();
    let base_turnovers: Vec<f64> = (0..n)
        .map(|i| 0.3 + 4.5 * (((i * 13) % n) as f64) / (n.max(1) as f64))
        .collect();
    let base_pbs: Vec<f64> = (0..n)
        .map(|i| 0.6 + 6.0 * (((i * 17) % n) as f64) / (n.max(1) as f64) + rng.next_unit() * 0.2)
        .collect();

    for t in 0..h {
        let mkt_ret = if t == 0 {
            0.0
        } else {
            index_close[t] / index_close[t - 1] - 1.0
        };
        for i in 0..n {
            if t > 0 {
                let stock_ret =
                    (drifts[i] + betas[i] * mkt_ret + vols[i] * rng.next_unit()).clamp(-0.09, 0.09);
                prices[i] *= 1.0 + stock_ret;
            }
            let idx = t * n + i;
            close[idx] = prices[i];
            total_mv[idx] = base_caps[i] * (prices[i] / (10.0 + (i as f64) * 1.3));
            turnover_rate[idx] = (base_turnovers[i] * (1.0 + 0.4 * rng.next_unit())).max(0.05);
            pb[idx] = base_pbs[i] * (0.9 + 0.2 * rng.next_unit());
        }
    }

    let mut fields = BTreeMap::new();
    fields.insert("close".into(), (close, vec![None; cells]));
    fields.insert("total_mv".into(), (total_mv, vec![None; cells]));
    fields.insert("turnover_rate".into(), (turnover_rate, vec![None; cells]));
    fields.insert("pb".into(), (pb, vec![None; cells]));

    let instruments: Vec<InstrumentId> =
        (1..=n as u64).map(|k| InstrumentId::new(k * 10)).collect();
    let asset_keys: Vec<u64> = instruments.iter().map(|id| id.as_u64()).collect();
    let symbols: Vec<String> = (0..n).map(|i| format!("SYN{i:04}")).collect();
    let industries: Vec<String> = (0..n)
        .map(|i| format!("IND_{:02}", i % n_industries.max(1)))
        .collect();

    let observations = SyntheticStyleObservations {
        at,
        observation_cutoff: at,
        instruments,
        symbols,
        dates,
        index_close,
        fields,
        has_suspension_support: verified_suspensions,
        whole_day: verified_suspensions.then(|| vec![false; cells]),
        before_listing: verified_suspensions.then(|| vec![false; cells]),
        known: verified_suspensions.then(|| vec![true; cells]),
        fingerprint: synthetic_sha256(&format!(
            "syn-obs-{h}x{n}-{verified_suspensions}-{seed}-{}",
            at.micros()
        )),
        estimated_allocation_bytes: cells * 64 + n * 256 + 4096,
    };
    let industries = SyntheticIndustries {
        as_of,
        asset_keys,
        industries,
        fingerprint: synthetic_sha256(&format!(
            "syn-ind-{n}-{n_industries}-{seed}-{}",
            as_of.days()
        )),
    };
    SyntheticStyleInput {
        observations,
        industries,
    }
}
