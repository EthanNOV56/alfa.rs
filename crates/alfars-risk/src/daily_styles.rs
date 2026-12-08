//! Seven source-explicit daily descriptors; semantics are Risk A-07.
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::{
    ExposurePreprocessDeclaration, RiskError, RiskService, StyleExposureInput, StyleExposureView,
};
use alfars_contracts::market::data_views::{
    DailyStyleInputView, DailyStyleObservationsView, DailyStyleProjectionView,
};
use alfars_contracts::market::missing::MissingReason;
use alfars_core::time::{Timestamp, TradingDate};

const NAMES: [&str; 7] = [
    "size",
    "nonlinear_size",
    "beta",
    "momentum",
    "residual_volatility",
    "liquidity",
    "book_to_price",
];

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DailyStyleDeclaration {
    pub beta_lookback_sessions: usize,
    pub beta_minimum_observations: usize,
    pub momentum_lookback_sessions: usize,
    pub momentum_skip_sessions: usize,
    pub liquidity_sessions: usize,
    pub winsorize_quantile: Option<f64>,
    #[serde(default)]
    pub verified_suspensions: bool,
    #[serde(default)]
    pub suspension_warmup_sessions: usize,
    #[serde(default)]
    pub estimate_ipo_momentum: bool,
    #[serde(default)]
    pub clip_suspended_zero_liquidity: bool,
}

impl Default for DailyStyleDeclaration {
    fn default() -> Self {
        Self {
            beta_lookback_sessions: 252,
            beta_minimum_observations: 50,
            momentum_lookback_sessions: 252,
            momentum_skip_sessions: 21,
            liquidity_sessions: 21,
            winsorize_quantile: Some(0.01),
            verified_suspensions: false,
            suspension_warmup_sessions: 0,
            estimate_ipo_momentum: false,
            clip_suspended_zero_liquidity: false,
        }
    }
}

impl DailyStyleDeclaration {
    pub fn history_sessions(&self) -> Result<usize, RiskError> {
        if self.beta_minimum_observations < 3
            || self.beta_lookback_sessions < self.beta_minimum_observations
            || self.beta_lookback_sessions > 1250
            || self.momentum_lookback_sessions <= self.momentum_skip_sessions
            || self.momentum_lookback_sessions > 1250
            || !(1..=1250).contains(&self.liquidity_sessions)
            || self.suspension_warmup_sessions > 252
            || (self.suspension_warmup_sessions > 0 && !self.verified_suspensions)
            || (self.estimate_ipo_momentum && !self.verified_suspensions)
            || (self.clip_suspended_zero_liquidity
                && (!self.verified_suspensions || self.winsorize_quantile.is_none()))
            || self
                .winsorize_quantile
                .is_some_and(|q| !q.is_finite() || !(0.0..0.5).contains(&q))
        {
            return Err(invalid(
                "invalid lookback, suspension warm-up, minimum observations or winsorization quantile",
            ));
        }
        Ok((self.beta_lookback_sessions + 1)
            .max(self.momentum_lookback_sessions + 1)
            .max(self.liquidity_sessions)
            + self.suspension_warmup_sessions)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum DailyStyleMissingReason {
    SourceMissing,
    InsufficientHistory,
    UndefinedArithmetic,
    ConstantCrossSection,
}
use DailyStyleMissingReason::*;
#[cfg(test)]
#[path = "projected_daily_tests.rs"]
mod projected_tests;

#[derive(Debug, Clone, Serialize)]
struct StyleTransform {
    lower: Option<f64>,
    upper: Option<f64>,
    mean: f64,
    std: f64,
}
#[derive(Debug, Clone, Serialize)]
struct NonlinearTransform {
    mean: f64,
    std: f64,
    mx: f64,
    my: f64,
    slope: f64,
}

#[derive(Debug)]
pub struct DailyStyleReport {
    at: Timestamp,
    observation_end: TradingDate,
    observation_cutoff: Timestamp,
    asset_keys: Vec<u64>,
    symbols: Vec<String>,
    style_names: Vec<String>,
    raw_values: Vec<Option<f64>>,
    values: Vec<Option<f64>>,
    missing_reasons: Vec<Option<DailyStyleMissingReason>>,
    observation_counts: Vec<usize>,
    suspension_derived_counts: Vec<usize>,
    market_estimated_return_counts: Vec<usize>,
    liquidity_clipped: Vec<bool>,
    declaration: DailyStyleDeclaration,
    input_fingerprint: String,
    fingerprint: String,
    estimated_allocation_bytes: usize,
    normalization_asset_keys: Vec<u64>,
    transforms: Vec<Option<StyleTransform>>,
    nonlinear_transform: Option<NonlinearTransform>,
}

impl DailyStyleReport {
    /// Common S basis, independent of the method-specific A/H projection.
    pub fn normalization_basis_fingerprint(&self) -> Result<String, RiskError> {
        let mut hash = Sha256::new();
        hash.update(b"alfars.daily-style-normalization-basis.v1\0");
        hash.update(
            serde_json::to_vec(&(
                self.at,
                self.observation_end,
                self.observation_cutoff,
                &self.declaration,
                &self.normalization_asset_keys,
                &self.transforms,
                &self.nonlinear_transform,
            ))
            .map_err(|e| invalid(e.to_string()))?,
        );
        Ok(format!("{:x}", hash.finalize()))
    }

    pub fn normalization_asset_keys(&self) -> &[u64] {
        &self.normalization_asset_keys
    }

    pub fn covariance_rows(
        &self,
        input: &dyn DailyStyleProjectionView,
    ) -> Result<Vec<usize>, RiskError> {
        let obs = input.observations_view();
        if self.input_fingerprint != input.fingerprint()
            || self.at != obs.at()
            || self
                .asset_keys
                .iter()
                .copied()
                .ne(obs.instruments().iter().map(|id| id.as_u64()))
        {
            return Err(invalid("projected style parent differs"));
        }
        let mut complete = Vec::new();
        for i in 0..self.asset_keys.len() {
            let mut available = true;
            for (k, name) in NAMES.iter().enumerate() {
                match (self.values[i * 7 + k], self.missing_reasons[i * 7 + k]) {
                    (Some(v), None) if v.is_finite() => {}
                    (None, Some(SourceMissing | InsufficientHistory)) => available = false,
                    _ => {
                        return Err(invalid(format!(
                            "undefined projected style {} {} {:?}",
                            self.symbols[i],
                            name,
                            self.missing_reasons[i * 7 + k]
                        )));
                    }
                }
            }
            if available && input.industry_rows().binary_search(&i).is_ok() {
                complete.push(i);
            }
        }
        Ok(complete)
    }

    pub(super) fn project_rows(&self, rows: &[usize]) -> Result<Self, RiskError> {
        if rows.is_empty()
            || !rows.windows(2).all(|w| w[0] < w[1])
            || rows.last().is_some_and(|i| *i >= self.asset_keys.len())
        {
            return Err(invalid("invalid complete style subset"));
        }
        fn matrix<T: Clone>(values: &[T], rows: &[usize]) -> Vec<T> {
            rows.iter()
                .flat_map(|i| values[i * 7..i * 7 + 7].iter().cloned())
                .collect()
        }
        let mut hash = Sha256::new();
        hash.update(b"alfars.projected-style-subset.v1\0");
        hash.update(self.fingerprint.as_bytes());
        for &row in rows {
            hash.update(self.asset_keys[row].to_le_bytes());
        }
        Ok(Self {
            at: self.at,
            observation_end: self.observation_end,
            observation_cutoff: self.observation_cutoff,
            asset_keys: rows.iter().map(|&i| self.asset_keys[i]).collect(),
            symbols: rows.iter().map(|&i| self.symbols[i].clone()).collect(),
            style_names: self.style_names.clone(),
            raw_values: matrix(&self.raw_values, rows),
            values: matrix(&self.values, rows),
            missing_reasons: matrix(&self.missing_reasons, rows),
            observation_counts: matrix(&self.observation_counts, rows),
            suspension_derived_counts: matrix(&self.suspension_derived_counts, rows),
            market_estimated_return_counts: matrix(&self.market_estimated_return_counts, rows),
            liquidity_clipped: rows.iter().map(|&i| self.liquidity_clipped[i]).collect(),
            declaration: self.declaration.clone(),
            input_fingerprint: self.input_fingerprint.clone(),
            fingerprint: format!("{:x}", hash.finalize()),
            estimated_allocation_bytes: self.estimated_allocation_bytes,
            normalization_asset_keys: self.normalization_asset_keys.clone(),
            transforms: self.transforms.clone(),
            nonlinear_transform: self.nonlinear_transform.clone(),
        })
    }

    pub fn at(&self) -> Timestamp {
        self.at
    }
    pub fn observation_end(&self) -> TradingDate {
        self.observation_end
    }
    pub fn asset_keys(&self) -> &[u64] {
        &self.asset_keys
    }
    pub fn symbols(&self) -> &[String] {
        &self.symbols
    }
    pub fn style_names(&self) -> &[String] {
        &self.style_names
    }
    pub fn raw_values(&self) -> &[Option<f64>] {
        &self.raw_values
    }
    pub fn values(&self) -> &[Option<f64>] {
        &self.values
    }
    pub fn missing_reasons(&self) -> &[Option<DailyStyleMissingReason>] {
        &self.missing_reasons
    }
    pub fn observation_counts(&self) -> &[usize] {
        &self.observation_counts
    }
    pub fn suspension_derived_counts(&self) -> &[usize] {
        &self.suspension_derived_counts
    }
    pub fn market_estimated_return_counts(&self) -> &[usize] {
        &self.market_estimated_return_counts
    }
    pub fn liquidity_clipped(&self) -> &[bool] {
        &self.liquidity_clipped
    }
    pub fn declaration(&self) -> &DailyStyleDeclaration {
        &self.declaration
    }
    pub fn input_fingerprint(&self) -> &str {
        &self.input_fingerprint
    }
    pub fn fingerprint(&self) -> &str {
        &self.fingerprint
    }
    pub fn estimated_allocation_bytes(&self) -> usize {
        self.estimated_allocation_bytes
    }

    pub fn complete_exposures(&self) -> Result<StyleExposureView, RiskError> {
        self.exposures_for_rows(&(0..self.asset_keys.len()).collect::<Vec<_>>())
    }

    pub fn exposures_for_rows(&self, rows: &[usize]) -> Result<StyleExposureView, RiskError> {
        let values = self.values();
        let values = rows
            .iter()
            .flat_map(|&i| values[i * 7..i * 7 + 7].iter().copied())
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| invalid("incomplete daily styles cannot become Opt exposures"))?;
        let input = StyleExposureInput::from_owner_values(
            self.at
                .trading_date_in(alfars_core::time::MarketTz::AsiaShanghai)
                .map_err(|e| invalid(e.to_string()))?,
            rows.iter().map(|&i| self.asset_keys[i]).collect(),
            self.style_names.clone(),
            values,
            vec![true; rows.len() * 7],
            vec![self.fingerprint.clone(); 7],
            vec![
                ExposurePreprocessDeclaration {
                    winsorize_quantile: None,
                    standardize: false
                };
                7
            ],
        )?;
        RiskService::new().style_exposures(input, self.at)
    }
}

fn invalid(message: impl Into<String>) -> RiskError {
    RiskError::InvalidInput(format!("daily styles: {}", message.into()))
}

fn finite(value: f64) -> Result<f64, DailyStyleMissingReason> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(UndefinedArithmetic)
    }
}

fn mean_std(values: &[f64]) -> Option<(f64, f64)> {
    if values.len() < 2 {
        return None;
    }
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let std =
        (values.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (values.len() - 1) as f64).sqrt();
    (mean.is_finite() && std.is_finite() && std > 0.0).then_some((mean, std))
}

fn observed_pairs(
    values: &[f64],
    missing: &[Option<MissingReason>],
    n: usize,
    h: usize,
    asset: usize,
    start: usize,
) -> usize {
    (start + 1..h)
        .filter(|&t| {
            [(t - 1) * n + asset, t * n + asset]
                .iter()
                .all(|&j| missing[j].is_none() && values[j].is_finite() && values[j] > 0.0)
        })
        .count()
}

// A-16 estimates the descriptor only. The observed close channel is never filled.
fn ipo_momentum(
    input: &dyn DailyStyleObservationsView,
    close: &[f64],
    missing: &[Option<MissingReason>],
    before: &[bool],
    asset: usize,
    a: usize,
    b: usize,
) -> Result<(f64, usize), DailyStyleMissingReason> {
    let n = input.symbols().len();
    let seed = (a + 1..=b).find(|&t| !before[t * n + asset]);
    let end = seed.unwrap_or(b);
    let index = input.index_close();
    if [index[a], index[end]]
        .iter()
        .any(|v| !v.is_finite() || *v <= 0.0)
    {
        return Err(UndefinedArithmetic);
    }
    let market = (index[end] / index[a]).ln();
    let stock = if let Some(s) = seed {
        let (first, last) = (s * n + asset, b * n + asset);
        if missing[first].is_some() || missing[last].is_some() {
            return Err(SourceMissing);
        }
        if [close[first], close[last]]
            .iter()
            .any(|v| !v.is_finite() || *v <= 0.0)
        {
            return Err(UndefinedArithmetic);
        }
        (close[last] / close[first]).ln()
    } else {
        0.0
    };
    finite(market + stock).map(|value| (value, end - a))
}

impl RiskService {
    pub fn projected_daily_styles(
        &self,
        input: &dyn DailyStyleProjectionView,
        declaration: &DailyStyleDeclaration,
        max_task_allocation_bytes: usize,
    ) -> Result<DailyStyleReport, RiskError> {
        if !declaration.verified_suspensions {
            return Err(invalid(
                "projected styles require verified_suspensions=true",
            ));
        }
        let obs = input.observations_view();
        let extra = input
            .estimated_allocation_bytes()
            .checked_sub(obs.estimated_allocation_bytes())
            .ok_or_else(|| invalid("projection owner accounting differs"))?;
        let grant = max_task_allocation_bytes
            .checked_sub(extra)
            .ok_or_else(|| invalid("projection metadata exceeds cap"))?;
        let mut report =
            self.daily_styles_impl(obs, declaration, grant, Some(input.eligible_rows()))?;
        report.estimated_allocation_bytes = report
            .estimated_allocation_bytes
            .checked_add(extra)
            .filter(|v| *v <= max_task_allocation_bytes)
            .ok_or_else(|| invalid("projected result exceeds cap"))?;
        report.input_fingerprint = input.fingerprint().into();
        let mut hash = Sha256::new();
        hash.update(b"alfars.projected-daily-styles.v1\0");
        hash.update(input.fingerprint().as_bytes());
        hash.update(report.fingerprint.as_bytes());
        hash.update(
            serde_json::to_vec(&(
                &report.normalization_asset_keys,
                &report.transforms,
                &report.nonlinear_transform,
            ))
            .map_err(|e| invalid(e.to_string()))?,
        );
        report.fingerprint = format!("{:x}", hash.finalize());
        Ok(report)
    }

    pub fn daily_styles(
        &self,
        input: &dyn DailyStyleInputView,
        declaration: &DailyStyleDeclaration,
        max_task_allocation_bytes: usize,
    ) -> Result<DailyStyleReport, RiskError> {
        self.daily_styles_from_observations(
            input.observations_view(),
            declaration,
            max_task_allocation_bytes,
        )
    }

    pub fn daily_styles_from_observations(
        &self,
        input: &dyn DailyStyleObservationsView,
        declaration: &DailyStyleDeclaration,
        max_task_allocation_bytes: usize,
    ) -> Result<DailyStyleReport, RiskError> {
        self.daily_styles_impl(input, declaration, max_task_allocation_bytes, None)
    }

    fn daily_styles_impl(
        &self,
        input: &dyn DailyStyleObservationsView,
        declaration: &DailyStyleDeclaration,
        max_task_allocation_bytes: usize,
        normalization: Option<&[usize]>,
    ) -> Result<DailyStyleReport, RiskError> {
        declaration.history_sessions()?;
        if declaration.verified_suspensions != input.has_suspension_support() {
            return Err(invalid("suspension declaration differs from Data support"));
        }
        let instruments = input.instruments();
        let dates = input.dates();
        let n = instruments.len();
        let h = dates.len();
        if n == 0
            || (normalization.is_none() && n > 5000)
            || !(2..=1251 + declaration.suspension_warmup_sessions).contains(&h)
        {
            return Err(invalid("invalid input dimensions"));
        }
        let population;
        let population = match normalization {
            Some(rows) => {
                if rows.is_empty()
                    || !rows.windows(2).all(|w| w[0] < w[1])
                    || rows.last().is_some_and(|i| *i >= n)
                {
                    return Err(invalid("invalid normalized population"));
                }
                rows
            }
            None => {
                population = (0..n).collect::<Vec<_>>();
                &population
            }
        };
        // Charged together: borrowed Data owner, result, hashing serialization,
        // per-asset regression scratch and per-column standardization scratch.
        let scratch = n
            .checked_mul(7 * (128 + std::mem::size_of::<usize>() + 5) + 1154)
            .and_then(|v| v.checked_add(h.checked_mul(64)?))
            .and_then(|v| v.checked_add(16384))
            .and_then(|v| {
                if declaration.verified_suspensions {
                    v.checked_add(n.checked_mul(h)?.checked_mul(
                        4 * (std::mem::size_of::<f64>()
                            + std::mem::size_of::<Option<MissingReason>>()
                            + 1),
                    )?)
                } else {
                    Some(v)
                }
            })
            .ok_or_else(|| invalid("allocation size overflow"))?;
        let estimated_allocation_bytes = input
            .estimated_allocation_bytes()
            .checked_add(scratch)
            .ok_or_else(|| invalid("allocation size overflow"))?;
        if estimated_allocation_bytes > max_task_allocation_bytes {
            return Err(invalid("input, result and scratch exceed allocation cap"));
        }
        let close_channel = input
            .effective_channel("close")
            .map_err(|e| invalid(e.to_string()))?;
        let cap_channel = input
            .effective_channel("total_mv")
            .map_err(|e| invalid(e.to_string()))?;
        let turnover_channel = input
            .effective_channel("turnover_rate")
            .map_err(|e| invalid(e.to_string()))?;
        let pb_channel = input
            .effective_channel("pb")
            .map_err(|e| invalid(e.to_string()))?;
        let raw_close = input
            .field_values("close")
            .map_err(|e| invalid(e.to_string()))?;
        let raw_close_missing = input
            .field_missing("close")
            .map_err(|e| invalid(e.to_string()))?;
        let (close, close_missing) = (&close_channel.values, &close_channel.missing);
        let (cap, cap_missing) = (&cap_channel.values, &cap_channel.missing);
        let (turnover, turnover_missing) = (&turnover_channel.values, &turnover_channel.missing);
        let (pb, pb_missing) = (&pb_channel.values, &pb_channel.missing);
        let index = input.index_close();
        if index.len() != h {
            return Err(invalid("index calendar differs"));
        }
        let mut raw = vec![None; n * 7];
        let mut reasons = vec![None; n * 7];
        let mut counts = vec![0; n * 7];
        let mut market_estimated_return_counts = vec![0; n * 7];
        let mut zero_liquidity = vec![false; n];
        let mut liquidity_clipped = vec![false; n];
        for i in 0..n {
            let last = (h - 1) * n + i;
            let mut put =
                |style: usize, result: Result<f64, DailyStyleMissingReason>, count: usize| {
                    counts[i * 7 + style] = count;
                    match result {
                        Ok(v) => raw[i * 7 + style] = Some(v),
                        Err(r) => reasons[i * 7 + style] = Some(r),
                    }
                };
            let size = if cap_missing[last].is_some() {
                Err(SourceMissing)
            } else if cap[last] <= 0.0 {
                Err(UndefinedArithmetic)
            } else {
                finite(cap[last].ln())
            };
            put(0, size, usize::from(cap_missing[last].is_none()));
            let value = if pb_missing[last].is_some() {
                Err(SourceMissing)
            } else if !pb[last].is_finite() || pb[last] == 0.0 {
                Err(UndefinedArithmetic)
            } else {
                finite(1.0 / pb[last])
            };
            put(6, value, usize::from(pb_missing[last].is_none()));

            let endpoint = |offset: usize| (h - 1).checked_sub(offset).map(|t| t * n + i);
            let earlier = endpoint(declaration.momentum_lookback_sessions);
            let later = endpoint(declaration.momentum_skip_sessions);
            let count = [earlier, later]
                .into_iter()
                .flatten()
                .filter(|&j| close_missing[j].is_none())
                .count();
            let before_listing = input.suspension_before_listing();
            let momentum = match (earlier, later, before_listing) {
                (Some(a), Some(b), Some(before))
                    if declaration.estimate_ipo_momentum && before[a] =>
                {
                    ipo_momentum(input, close, close_missing, before, i, a / n, b / n).map(
                        |(value, intervals)| {
                            market_estimated_return_counts[i * 7 + 3] = intervals;
                            value
                        },
                    )
                }
                (Some(a), Some(b), Some(before)) if before[a] || before[b] => {
                    Err(InsufficientHistory)
                }
                (Some(a), Some(b), _)
                    if close_missing[a].is_some() || close_missing[b].is_some() =>
                {
                    Err(SourceMissing)
                }
                (Some(a), Some(b), _) if close[a] <= 0.0 || close[b] <= 0.0 => {
                    Err(UndefinedArithmetic)
                }
                (Some(a), Some(b), _) => finite((close[b] / close[a]).ln()),
                _ => Err(InsufficientHistory),
            };
            put(3, momentum, count);

            let start = h.saturating_sub(declaration.liquidity_sessions);
            let observed = (start..h)
                .filter(|&t| turnover_missing[t * n + i].is_none())
                .count();
            let liquidity = if h < declaration.liquidity_sessions {
                Err(InsufficientHistory)
            } else if observed < declaration.liquidity_sessions {
                Err(SourceMissing)
            } else if (start..h)
                .any(|t| !turnover[t * n + i].is_finite() || turnover[t * n + i] < 0.0)
            {
                Err(UndefinedArithmetic)
            } else {
                zero_liquidity[i] = declaration.clip_suspended_zero_liquidity
                    && (start..h).all(|t| turnover[t * n + i] == 0.0)
                    && input
                        .suspension_whole_day()
                        .zip(input.suspension_before_listing())
                        .is_some_and(|(whole_day, before_listing)| {
                            whole_day[last] && (start..h).all(|t| !before_listing[t * n + i])
                        });
                finite(
                    ((start..h).map(|t| turnover[t * n + i]).sum::<f64>() / observed as f64).ln(),
                )
            };
            put(5, liquidity, observed);

            let start = h.saturating_sub(declaration.beta_lookback_sessions + 1);
            let mut pairs = Vec::with_capacity(h - start - 1);
            let invalid_price = (start..h).any(|t| {
                close_missing[t * n + i].is_none()
                    && (!close[t * n + i].is_finite() || close[t * n + i] <= 0.0)
            });
            for t in start + 1..h {
                let (a, b) = ((t - 1) * n + i, t * n + i);
                if close_missing[a].is_none()
                    && close_missing[b].is_none()
                    && close[a].is_finite()
                    && close[b].is_finite()
                    && close[a] > 0.0
                    && close[b] > 0.0
                {
                    pairs.push((index[t] / index[t - 1] - 1.0, close[b] / close[a] - 1.0));
                }
            }
            let regression = if h <= declaration.beta_lookback_sessions {
                Err(InsufficientHistory)
            } else if invalid_price {
                Err(UndefinedArithmetic)
            } else if observed_pairs(raw_close, raw_close_missing, n, h, i, start)
                < declaration.beta_minimum_observations
            {
                Err(InsufficientHistory)
            } else {
                let m = pairs.len() as f64;
                let mx = pairs.iter().map(|p| p.0).sum::<f64>() / m;
                let my = pairs.iter().map(|p| p.1).sum::<f64>() / m;
                let xx = pairs.iter().map(|p| (p.0 - mx).powi(2)).sum::<f64>();
                let xy = pairs.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum::<f64>();
                let beta = xy / xx;
                let residual = (pairs
                    .iter()
                    .map(|p| (p.1 - my - beta * (p.0 - mx)).powi(2))
                    .sum::<f64>()
                    / (m - 2.0))
                    .sqrt();
                if xx <= 0.0 || !beta.is_finite() || !residual.is_finite() {
                    Err(UndefinedArithmetic)
                } else {
                    Ok((beta, residual))
                }
            };
            put(2, regression.map(|p| p.0), pairs.len());
            put(4, regression.map(|p| p.1), pairs.len());
        }

        let peer_sizes: Vec<(usize, f64)> = population
            .iter()
            .copied()
            .filter_map(|i| raw[i * 7].map(|size| (i, size)))
            .collect();
        let targets: Vec<(usize, f64)> = (0..n)
            .filter_map(|i| raw[i * 7].map(|size| (i, size)))
            .collect();
        let sizes: Vec<f64> = peer_sizes.iter().map(|&(_, size)| size).collect();
        let nonlinear = if peer_sizes.len() < 3 {
            Err(InsufficientHistory)
        } else if let Some((mean, std)) = mean_std(&sizes) {
            let z: Vec<_> = sizes.iter().map(|x| (x - mean) / std).collect();
            let weights: Vec<_> = peer_sizes
                .iter()
                .map(|&(i, _)| cap[(h - 1) * n + i].sqrt())
                .collect();
            let sum = weights.iter().sum::<f64>();
            let mx = z.iter().zip(&weights).map(|(z, w)| z * w).sum::<f64>() / sum;
            let my = z
                .iter()
                .zip(&weights)
                .map(|(z, w)| z.powi(3) * w)
                .sum::<f64>()
                / sum;
            let xx = z
                .iter()
                .zip(&weights)
                .map(|(z, w)| w * (z - mx).powi(2))
                .sum::<f64>();
            let slope = z
                .iter()
                .zip(&weights)
                .map(|(z, w)| w * (z - mx) * (z.powi(3) - my))
                .sum::<f64>()
                / xx;
            let residuals: Vec<_> = z
                .iter()
                .map(|z| z.powi(3) - my - slope * (z - mx))
                .collect();
            if xx <= 0.0 || residuals.iter().any(|v| !v.is_finite()) {
                Err(UndefinedArithmetic)
            } else {
                Ok(NonlinearTransform {
                    mean,
                    std,
                    mx,
                    my,
                    slope,
                })
            }
        } else {
            Err(UndefinedArithmetic)
        };
        for i in 0..n {
            counts[i * 7 + 1] = counts[i * 7];
            reasons[i * 7 + 1] = reasons[i * 7];
        }
        let nonlinear_transform = nonlinear.as_ref().ok().cloned();
        match nonlinear {
            Ok(fit) => {
                for &(i, size) in &targets {
                    let z = (size - fit.mean) / fit.std;
                    match finite(z.powi(3) - fit.my - fit.slope * (z - fit.mx)) {
                        Ok(v) => raw[i * 7 + 1] = Some(v),
                        Err(reason) => reasons[i * 7 + 1] = Some(reason),
                    }
                }
            }
            Err(reason) => {
                for &(i, _) in &targets {
                    reasons[i * 7 + 1] = Some(reason);
                }
            }
        }
        let mut values = raw.clone();
        let mut transforms = Vec::with_capacity(7);
        for k in 0..7 {
            let mut column: Vec<_> = population
                .iter()
                .copied()
                .filter_map(|i| raw[i * 7 + k])
                .collect();
            let mut bounds = None;
            if let Some(q) = declaration
                .winsorize_quantile
                .filter(|_| !column.is_empty())
            {
                let mut ordered = column.clone();
                ordered.sort_by(f64::total_cmp);
                let last = ordered.len() - 1;
                let lo = ordered[(q * last as f64).floor() as usize];
                let hi = ordered[((1.0 - q) * last as f64).ceil() as usize];
                column.iter_mut().for_each(|v| *v = v.clamp(lo, hi));
                bounds = Some((lo, hi));
            }
            if let Some((mean, std)) = mean_std(&column) {
                for i in 0..n {
                    if let Some(raw) = raw[i * 7 + k] {
                        let v = bounds.map_or(raw, |(lo, hi)| raw.clamp(lo, hi));
                        match finite((v - mean) / std) {
                            Ok(value) => values[i * 7 + k] = Some(value),
                            Err(reason) => {
                                values[i * 7 + k] = None;
                                reasons[i * 7 + k] = Some(reason);
                            }
                        }
                    }
                }
                if k == 5
                    && let Some((lower, _)) = bounds
                    && let Ok(exposure) = finite((lower - mean) / std)
                {
                    for i in 0..n {
                        if zero_liquidity[i] {
                            values[i * 7 + k] = Some(exposure);
                            reasons[i * 7 + k] = None;
                            liquidity_clipped[i] = true;
                        }
                    }
                }
                transforms.push(Some(StyleTransform {
                    lower: bounds.map(|v| v.0),
                    upper: bounds.map(|v| v.1),
                    mean,
                    std,
                }));
            } else {
                for i in 0..n {
                    if raw[i * 7 + k].is_some() {
                        values[i * 7 + k] = None;
                        reasons[i * 7 + k] = Some(ConstantCrossSection);
                    }
                }
                transforms.push(None);
            }
        }
        let mut suspension_derived_counts = vec![0; n * 7];
        if declaration.verified_suspensions {
            let cm = raw_close_missing;
            let tm = input
                .field_missing("turnover_rate")
                .map_err(|e| invalid(e.to_string()))?;
            let cap_m = input
                .field_missing("total_mv")
                .map_err(|e| invalid(e.to_string()))?;
            let pb_m = input
                .field_missing("pb")
                .map_err(|e| invalid(e.to_string()))?;
            for i in 0..n {
                let last = (h - 1) * n + i;
                for (style, orig_missing, derived) in [
                    (0, cap_m, &cap_channel.derived),
                    (1, cap_m, &cap_channel.derived),
                    (6, pb_m, &pb_channel.derived),
                ] {
                    counts[i * 7 + style] = usize::from(orig_missing[last].is_none());
                    suspension_derived_counts[i * 7 + style] = usize::from(derived[last]);
                }
                let endpoints = [
                    declaration.momentum_lookback_sessions,
                    declaration.momentum_skip_sessions,
                ]
                .into_iter()
                .filter_map(|offset| (h - 1).checked_sub(offset).map(|t| t * n + i))
                .collect::<Vec<_>>();
                counts[i * 7 + 3] = endpoints.iter().filter(|&&j| cm[j].is_none()).count();
                suspension_derived_counts[i * 7 + 3] = endpoints
                    .iter()
                    .filter(|&&j| close_channel.derived[j])
                    .count();
                let start = h.saturating_sub(declaration.liquidity_sessions);
                counts[i * 7 + 5] = (start..h).filter(|&t| tm[t * n + i].is_none()).count();
                suspension_derived_counts[i * 7 + 5] = (start..h)
                    .filter(|&t| turnover_channel.derived[t * n + i])
                    .count();
                let start = h.saturating_sub(declaration.beta_lookback_sessions + 1);
                for style in [2, 4] {
                    counts[i * 7 + style] =
                        observed_pairs(raw_close, raw_close_missing, n, h, i, start);
                    suspension_derived_counts[i * 7 + style] = (start..h)
                        .filter(|&t| close_channel.derived[t * n + i])
                        .count();
                }
            }
        }
        let mut hash = Sha256::new();
        hash.update(b"alfars.daily-styles.v2\0");
        hash.update(input.fingerprint().as_bytes());
        hash.update(
            serde_json::to_vec(&(
                declaration,
                &raw,
                &values,
                &reasons,
                &counts,
                &suspension_derived_counts,
                &market_estimated_return_counts,
                &liquidity_clipped,
            ))
            .map_err(|e| invalid(e.to_string()))?,
        );
        let observation_end = *dates
            .last()
            .ok_or_else(|| invalid("observation panel has no dates"))?;
        Ok(DailyStyleReport {
            at: input.at(),
            observation_end,
            observation_cutoff: input.observation_cutoff(),
            asset_keys: instruments.iter().map(|id| id.as_u64()).collect(),
            symbols: input.symbols().to_vec(),
            style_names: NAMES.map(String::from).into(),
            raw_values: raw,
            values,
            missing_reasons: reasons,
            observation_counts: counts,
            suspension_derived_counts,
            market_estimated_return_counts,
            liquidity_clipped,
            declaration: declaration.clone(),
            input_fingerprint: input.fingerprint().into(),
            fingerprint: format!("{:x}", hash.finalize()),
            estimated_allocation_bytes,
            normalization_asset_keys: population
                .iter()
                .map(|&i| instruments[i].as_u64())
                .collect(),
            transforms,
            nonlinear_transform,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alfars_data::FieldName;
    use alfars_data::legacy::research::daily_styles::effective_channel;
    use alfars_data::legacy::research::daily_styles::tests::{CAP, real_input, suspension_input};
    use alfars_data::legacy::research::{DailyStyleInput, DailyStyleObservations};
    use std::io::Write;
    use std::process::{Command, Stdio};

    #[test]
    fn risk_daily_styles_real_reference() {
        assert_reference(real_input(), &DailyStyleDeclaration::default(), None);
    }

    #[test]
    fn risk_daily_styles_suspension_reference() {
        let input = suspension_input();
        let declaration = DailyStyleDeclaration {
            verified_suspensions: true,
            ..DailyStyleDeclaration::default()
        };
        assert_reference(
            input,
            &declaration,
            Some("target/cr146-style-reference.json"),
        );
        let report = RiskService::new()
            .daily_styles(input, &declaration, CAP)
            .unwrap();
        for symbol in ["600930.SH", "001391.SZ"] {
            let i = report.symbols().iter().position(|s| s == symbol).unwrap();
            assert_eq!(
                report.missing_reasons()[i * 7 + 3],
                Some(InsufficientHistory)
            );
        }
        for symbol in ["601059.SH", "601995.SH", "688012.SH", "002049.SZ"] {
            let i = report.symbols().iter().position(|s| s == symbol).unwrap();
            assert!(report.suspension_derived_counts()[i * 7 + 5] > 0);
            println!(
                "{symbol}: missing={:?}, derived={:?}",
                &report.missing_reasons()[i * 7..i * 7 + 7],
                &report.suspension_derived_counts()[i * 7..i * 7 + 7]
            );
        }
        assert!(report.complete_exposures().is_err());
        assert!(
            RiskService::new()
                .daily_styles(input, &declaration, 1)
                .is_err()
        );
        assert!(
            RiskService::new()
                .daily_styles(real_input(), &declaration, CAP)
                .is_err()
        );
        // The real strict history contains ordinary missing cells. Without
        // suspension authority the effective view is exactly the source.
        let strict = real_input();
        let effective = effective_channel(strict.observations(), "close").unwrap();
        assert!(effective.derived.is_empty());
        assert_eq!(
            effective.missing.as_ref(),
            strict
                .panel()
                .field_missing(&FieldName::new("close"))
                .unwrap()
        );
    }

    fn assert_reference(
        input: &DailyStyleInput,
        declaration: &DailyStyleDeclaration,
        export: Option<&str>,
    ) {
        assert_observations_reference(input.observations(), declaration, export, None);
    }

    fn assert_observations_reference(
        input: &DailyStyleObservations,
        declaration: &DailyStyleDeclaration,
        export: Option<&str>,
        rank_source: Option<serde_json::Value>,
    ) {
        let report = RiskService::new()
            .daily_styles_from_observations(input, declaration, CAP)
            .unwrap();
        let fields: std::collections::BTreeMap<_,_> = input.panel().fields().iter().map(|f| {
            (f.as_str(), serde_json::json!({"values":input.panel().field_values(f).unwrap(),
                "missing":input.panel().field_missing(f).unwrap().iter().map(Option::is_some).collect::<Vec<_>>()}))
        }).collect();
        let mut request = serde_json::json!({"fields":fields,"index":input.index_close(),
            "dates":input.panel().dates(), "symbols":input.symbols(),"asset_keys":report.asset_keys(),
            "declaration":report.declaration(),"raw":report.raw_values(),"values":report.values(),
            "reasons":report.missing_reasons(),"counts":report.observation_counts(), "derived_counts":report.suspension_derived_counts(),
            "estimated_counts":report.market_estimated_return_counts()});
        if let Some(support) = input.suspension_support() {
            request["whole_day"] = serde_json::json!(support.whole_day);
            request["before_listing"] = serde_json::json!(support.before_listing);
        }
        if let Some(source) = rank_source {
            request["rank_source"] = source;
        }
        if let Some(path) = export {
            std::fs::write(path, serde_json::to_vec(&request).unwrap()).unwrap();
        }
        let mut child = Command::new(std::env::var("PYO3_PYTHON").expect("repository Python"))
            .arg("tests/oracles/daily_styles_reference.py")
            .env("OMP_NUM_THREADS", "1")
            .env("OPENBLAS_NUM_THREADS", "1")
            .env("MKL_NUM_THREADS", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child
            .stdin
            .take()
            .unwrap()
            .write_all(&serde_json::to_vec(&request).unwrap())
            .unwrap();
        let out = child.wait_with_output().unwrap();
        assert!(
            out.status.success(),
            "SciPy oracle: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        println!("{}", String::from_utf8_lossy(&out.stdout));
        if report.values().iter().all(Option::is_some) {
            let projected = report.complete_exposures().unwrap();
            assert_eq!(
                projected.values(),
                report
                    .values()
                    .iter()
                    .map(|v| v.unwrap())
                    .collect::<Vec<_>>()
            );
        } else {
            assert!(report.complete_exposures().is_err());
        }
    }

    #[test]
    fn risk_ranked_daily_styles_real_reference() {
        use alfars_core::time::{ResearchCtx, ResearchCutoff, VisibilityCtx};
        use alfars_data::Master;
        let directory = ".artifacts/verification/ranked-style-observations";
        std::fs::create_dir_all(directory).unwrap();
        for (y, m, d, verified) in [(2010, 1, 4, false), (2025, 12, 31, true)] {
            let _guard = alfars_data::legacy::research::factor_coverage::tests::REAL_LAKE
                .lock()
                .unwrap();
            let (mut env, universe) =
                alfars_data::legacy::research::daily_styles::tests::ranked_fixture();
            let pool = env.pool(&Master::new(&env.archive, &env.registry));
            let declaration = DailyStyleDeclaration {
                verified_suspensions: verified,
                ..Default::default()
            };
            let at = Timestamp::from_civil_utc(y, m, d, 1, 0, 0, 0).unwrap();
            let visibility = VisibilityCtx::Research(ResearchCtx::new(
                ResearchCutoff::at(Timestamp::from_civil_utc(2026, 10, 2, 0, 0, 0, 0).unwrap()),
                0,
            ));
            let input = {
                let history = env
                    .daily_style_history(
                        &pool,
                        &visibility,
                        &universe,
                        &[at],
                        declaration.history_sessions().unwrap(),
                        verified,
                        CAP,
                    )
                    .unwrap();
                history
                    .observations(0, CAP - history.retained_budget())
                    .unwrap()
            };
            assert_eq!(input.symbols().len(), if y == 2010 { 1601 } else { 4000 });
            let source = alfars_data::legacy::research::daily_styles::tests::rank_source(
                &env,
                input.panel().dates().last().unwrap().date(),
            );
            assert_observations_reference(
                &input,
                &declaration,
                Some(&format!("{directory}/ranked-{y}-{m:02}-{d:02}.json")),
                Some(source),
            );
        }
    }

    #[test]
    fn risk_daily_styles_suspension_warmup_reference() {
        use alfars_core::time::{ResearchCtx, ResearchCutoff, VisibilityCtx};
        use alfars_data::Master;

        let cases = [
            ((2020, 1, 2), "600482.SH", 0, 3, Some(SourceMissing)),
            ((2020, 1, 2), "600482.SH", 1, 3, Some(SourceMissing)),
            ((2020, 1, 2), "600482.SH", 5, 3, None),
            ((2020, 3, 5), "000333.SZ", 1, 3, None),
            ((2022, 6, 30), "000792.SZ", 5, 3, Some(SourceMissing)),
            ((2020, 4, 23), "600816.SH", 5, 5, Some(UndefinedArithmetic)),
            ((2025, 12, 31), "600930.SH", 5, 3, Some(InsufficientHistory)),
        ];
        let directory = ".artifacts/verification/style-suspension-warmup";
        std::fs::create_dir_all(directory).unwrap();
        for ((year, month, day), symbol, warmup, style, reason) in cases {
            let _guard = alfars_data::legacy::research::factor_coverage::tests::REAL_LAKE
                .lock()
                .unwrap();
            let (mut env, universe, _) =
                alfars_data::legacy::research::factor_coverage::tests::configured_fixture();
            let master = Master::new(&env.archive, &env.registry);
            let pool = env.pool(&master);
            let declaration = DailyStyleDeclaration {
                verified_suspensions: true,
                suspension_warmup_sessions: warmup,
                ..Default::default()
            };
            let at = Timestamp::from_civil_utc(year, month, day, 1, 0, 0, 0).unwrap();
            let visibility = VisibilityCtx::Research(ResearchCtx::new(
                ResearchCutoff::at(Timestamp::from_civil_utc(2026, 10, 4, 1, 39, 27, 0).unwrap()),
                0,
            ));
            let input = env
                .daily_style_input(
                    &pool,
                    &visibility,
                    &universe,
                    at,
                    declaration.history_sessions().unwrap(),
                    true,
                    CAP,
                )
                .unwrap();
            let report = RiskService::new()
                .daily_styles(&input, &declaration, CAP)
                .unwrap();
            let i = report.symbols().iter().position(|s| s == symbol).unwrap();
            assert_eq!(
                report.missing_reasons()[i * 7 + style],
                reason,
                "{at:?} {symbol}"
            );
            if reason.is_none() {
                assert!(report.suspension_derived_counts()[i * 7 + style] > 0);
            }
            let path = format!("{directory}/native-{year}-{month:02}-{day:02}-w{warmup}.json");
            assert_reference(&input, &declaration, Some(&path));
        }
    }

    #[test]
    fn risk_ipo_momentum_market_real_reference() {
        use alfars_core::time::{ResearchCtx, ResearchCutoff, VisibilityCtx};
        use alfars_data::Master;
        let _guard = alfars_data::legacy::research::factor_coverage::tests::REAL_LAKE
            .lock()
            .unwrap();
        let directory = ".artifacts/verification/ipo-momentum-market";
        std::fs::create_dir_all(directory).unwrap();
        let declaration = DailyStyleDeclaration {
            verified_suspensions: true,
            suspension_warmup_sessions: 5,
            estimate_ipo_momentum: true,
            ..Default::default()
        };
        let unsupported = DailyStyleDeclaration {
            verified_suspensions: false,
            suspension_warmup_sessions: 0,
            ..declaration.clone()
        };
        assert!(unsupported.history_sessions().is_err());
        for (year, month, day, estimated) in [(2020, 1, 2, 8), (2025, 12, 31, 2)] {
            let (mut env, universe, _) =
                alfars_data::legacy::research::factor_coverage::tests::configured_fixture();
            let pool = env.pool(&Master::new(&env.archive, &env.registry));
            let at = Timestamp::from_civil_utc(year, month, day, 1, 0, 0, 0).unwrap();
            let visibility = VisibilityCtx::Research(ResearchCtx::new(
                ResearchCutoff::at(Timestamp::from_civil_utc(2026, 10, 4, 1, 39, 27, 0).unwrap()),
                0,
            ));
            let input = env
                .daily_style_input(
                    &pool,
                    &visibility,
                    &universe,
                    at,
                    declaration.history_sessions().unwrap(),
                    true,
                    CAP,
                )
                .unwrap();
            let risk = RiskService::new();
            let off = DailyStyleDeclaration {
                estimate_ipo_momentum: false,
                ..declaration.clone()
            };
            let before = risk.daily_styles(&input, &off, CAP).unwrap();
            let after = risk.daily_styles(&input, &declaration, CAP).unwrap();
            let again = risk.daily_styles(&input, &declaration, CAP).unwrap();
            assert_eq!(after.asset_keys().len(), 300);
            assert_eq!(after.fingerprint(), again.fingerprint());
            assert_eq!(after.values(), again.values());
            assert_eq!(before.input_fingerprint(), after.input_fingerprint());
            assert_ne!(before.fingerprint(), after.fingerprint());
            assert_eq!(before.observation_counts(), after.observation_counts());
            assert_eq!(
                before.suspension_derived_counts(),
                after.suspension_derived_counts()
            );
            assert!(
                before
                    .market_estimated_return_counts()
                    .iter()
                    .all(|&x| x == 0)
            );
            assert_eq!(
                after
                    .market_estimated_return_counts()
                    .iter()
                    .filter(|&&x| x > 0)
                    .count(),
                estimated
            );
            assert!(after.values().iter().all(Option::is_some));
            for j in 0..after.raw_values().len() {
                if after.market_estimated_return_counts()[j] == 0 {
                    assert_eq!(before.raw_values()[j], after.raw_values()[j]);
                } else {
                    assert_eq!(j % 7, 3);
                    assert_eq!(before.missing_reasons()[j], Some(InsufficientHistory));
                    assert!(after.raw_values()[j].is_some());
                }
            }
            assert!(
                risk.daily_styles(&input, &declaration, after.estimated_allocation_bytes() - 1)
                    .is_err()
            );
            let path = format!("{directory}/native-{year}-{month:02}-{day:02}.json");
            assert_reference(&input, &declaration, Some(&path));
            assert_reference(&input, &off, Some(&format!("{directory}/off-{year}.json")));
            if year == 2025 {
                let observations = input.observations();
                let n = observations.symbols().len();
                let h = observations.panel().dates().len();
                let i = observations
                    .symbols()
                    .iter()
                    .position(|s| s == "600930.SH")
                    .unwrap();
                let support = observations.suspension_support().unwrap();
                let s = (0..h)
                    .find(|&t| !support.before_listing[t * n + i])
                    .unwrap();
                for (label, b) in [("listing-endpoint", s), ("pre-listing-endpoint", s - 1)] {
                    let edge = DailyStyleDeclaration {
                        momentum_skip_sessions: h - 1 - b,
                        ..declaration.clone()
                    };
                    let report = risk.daily_styles(&input, &edge, CAP).unwrap();
                    assert_eq!(
                        report.market_estimated_return_counts()[i * 7 + 3],
                        b - (h - 1 - edge.momentum_lookback_sessions)
                    );
                    assert_reference(&input, &edge, Some(&format!("{directory}/{label}.json")));
                }
            } else {
                // No suspension context: this authentic post-listing gap must
                // remain a source gap even while IPO estimation is enabled.
                let no_context = DailyStyleDeclaration {
                    suspension_warmup_sessions: 0,
                    ..declaration.clone()
                };
                let gap_input = env
                    .daily_style_input(
                        &pool,
                        &visibility,
                        &universe,
                        at,
                        no_context.history_sessions().unwrap(),
                        true,
                        CAP,
                    )
                    .unwrap();
                let gap = risk.daily_styles(&gap_input, &no_context, CAP).unwrap();
                let i = gap.symbols().iter().position(|s| s == "600482.SH").unwrap();
                assert_eq!(gap.missing_reasons()[i * 7 + 3], Some(SourceMissing));
                assert_eq!(gap.market_estimated_return_counts()[i * 7 + 3], 0);
                assert_reference(
                    &gap_input,
                    &no_context,
                    Some(&format!("{directory}/post-listing-gap.json")),
                );
            }
        }
    }

    #[test]
    fn risk_daily_styles_missing_and_bounds() {
        let input = real_input();
        let risk = RiskService::new();
        let default = DailyStyleDeclaration::default();
        let mut legacy = serde_json::to_value(&default).unwrap();
        legacy
            .as_object_mut()
            .unwrap()
            .remove("suspension_warmup_sessions");
        assert_eq!(
            serde_json::from_value::<DailyStyleDeclaration>(legacy).unwrap(),
            default
        );
        for (warmup, support) in [(1, false), (253, true)] {
            assert!(
                DailyStyleDeclaration {
                    suspension_warmup_sessions: warmup,
                    verified_suspensions: support,
                    ..default.clone()
                }
                .history_sessions()
                .is_err()
            );
        }
        assert!(risk.daily_styles(input, &default, 1).is_err());
        let invalid = DailyStyleDeclaration {
            liquidity_sessions: 1251,
            ..default.clone()
        };
        assert!(invalid.history_sessions().is_err());
        let extended = DailyStyleDeclaration {
            beta_lookback_sessions: 1250,
            beta_minimum_observations: 1250,
            momentum_lookback_sessions: 1250,
            liquidity_sessions: 1250,
            ..default.clone()
        };
        assert_eq!(extended.history_sessions().unwrap(), 1251);
        let maximum = DailyStyleDeclaration {
            verified_suspensions: true,
            suspension_warmup_sessions: 252,
            ..extended.clone()
        };
        assert_eq!(maximum.history_sessions().unwrap(), 1503);
        let short = risk.daily_styles(input, &extended, CAP).unwrap();
        for row in short.missing_reasons().chunks_exact(7) {
            for k in [2, 3, 4, 5] {
                assert_eq!(row[k], Some(InsufficientHistory));
            }
        }
        assert!(short.complete_exposures().is_err());
        let a = risk.daily_styles(input, &default, CAP).unwrap();
        let b = risk.daily_styles(input, &default, CAP).unwrap();
        assert_eq!(a.fingerprint(), b.fingerprint());
        assert_eq!(a.values(), b.values());
        assert_ne!(a.fingerprint(), short.fingerprint());
        for i in 0..a.values().len() {
            assert_eq!(a.values()[i].is_none(), a.missing_reasons()[i].is_some());
        }
    }
}
