//! Configurable cross-sectional daily style descriptor engine & `AsiaBarra7` preset (ADR-012).

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use alfars_contracts::market::data_views::{
    DailyStyleInputView, DailyStyleObservationsView, DailyStyleProjectionView,
};
use alfars_contracts::market::missing::MissingReason;
use alfars_core::codec::canonical_json::Sha256Sink;
use alfars_core::time::{MarketTz, Timestamp, TradingDate};

use super::preprocess::{
    CrossSectionTransform, ExposurePreprocessDeclaration, StyleExposureInput, StyleExposureView,
    fit_winsorize_and_standardize, mean_std_ddof1, style_exposures,
};
use super::{finish_hex, hash_bytes, hash_canonical_json};
use crate::error::RiskError;

/// Supported cross-sectional daily risk style descriptors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StyleDescriptorKind {
    Size,
    NonlinearSize,
    Beta,
    Momentum,
    ResidualVolatility,
    Liquidity,
    BookToPrice,
}

impl StyleDescriptorKind {
    /// Canonical lowercase `snake_case` name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Size => "size",
            Self::NonlinearSize => "nonlinear_size",
            Self::Beta => "beta",
            Self::Momentum => "momentum",
            Self::ResidualVolatility => "residual_volatility",
            Self::Liquidity => "liquidity",
            Self::BookToPrice => "book_to_price",
        }
    }

    /// Case-insensitive trimmed parse of canonical `snake_case` descriptor names.
    pub fn parse(raw: &str) -> Result<Self, RiskError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "size" => Ok(Self::Size),
            "nonlinear_size" => Ok(Self::NonlinearSize),
            "beta" => Ok(Self::Beta),
            "momentum" => Ok(Self::Momentum),
            "residual_volatility" => Ok(Self::ResidualVolatility),
            "liquidity" => Ok(Self::Liquidity),
            "book_to_price" => Ok(Self::BookToPrice),
            _ => Err(invalid(format!("unknown style descriptor {raw:?}"))),
        }
    }
}

/// Built-in market-specific style-model presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StyleModelPreset {
    /// Standard 7-factor A-share Barra slate anchored to `MarketTz::AsiaShanghai`.
    AsiaBarra7,
}

impl StyleModelPreset {
    /// Ordered descriptor slate for this preset.
    pub fn descriptors(self) -> Vec<StyleDescriptorKind> {
        match self {
            Self::AsiaBarra7 => vec![
                StyleDescriptorKind::Size,
                StyleDescriptorKind::NonlinearSize,
                StyleDescriptorKind::Beta,
                StyleDescriptorKind::Momentum,
                StyleDescriptorKind::ResidualVolatility,
                StyleDescriptorKind::Liquidity,
                StyleDescriptorKind::BookToPrice,
            ],
        }
    }

    /// Market timezone used for session-close civil-date projection.
    pub const fn market_tz(self) -> MarketTz {
        match self {
            Self::AsiaBarra7 => MarketTz::AsiaShanghai,
        }
    }

    /// Full default [`DailyStyleDeclaration`] for this preset.
    pub fn declaration(self) -> DailyStyleDeclaration {
        match self {
            Self::AsiaBarra7 => DailyStyleDeclaration {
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
                descriptors: self.descriptors(),
                market_tz: self.market_tz(),
            },
        }
    }
}

fn default_descriptors() -> Vec<StyleDescriptorKind> {
    StyleModelPreset::AsiaBarra7.descriptors()
}

const fn default_market_tz() -> MarketTz {
    StyleModelPreset::AsiaBarra7.market_tz()
}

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
    #[serde(default = "default_descriptors")]
    pub descriptors: Vec<StyleDescriptorKind>,
    #[serde(default = "default_market_tz")]
    pub market_tz: MarketTz,
}

impl Default for DailyStyleDeclaration {
    fn default() -> Self {
        Self::asia_barra7()
    }
}

impl DailyStyleDeclaration {
    /// Explicit built-in 7-factor A-share Barra preset.
    pub fn asia_barra7() -> Self {
        StyleModelPreset::AsiaBarra7.declaration()
    }

    /// Validate all descriptor, timezone, lookback, suspension, and winsorization invariants.
    pub fn validate(&self) -> Result<(), RiskError> {
        if self.descriptors.is_empty() {
            return Err(invalid("descriptors must be non-empty"));
        }
        let mut seen = BTreeSet::new();
        for &descriptor in &self.descriptors {
            if !seen.insert(descriptor) {
                return Err(invalid(format!(
                    "duplicate descriptor {:?}",
                    descriptor.as_str()
                )));
            }
        }
        if seen.contains(&StyleDescriptorKind::NonlinearSize)
            && !seen.contains(&StyleDescriptorKind::Size)
        {
            return Err(invalid(
                "nonlinear_size descriptor requires size descriptor",
            ));
        }
        self.market_tz
            .offset_seconds()
            .map_err(|err| invalid(err.to_string()))?;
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
        Ok(())
    }

    /// Validate the declaration and return the minimum required panel history sessions
    /// across active `descriptors` plus `suspension_warmup_sessions`.
    pub fn history_sessions(&self) -> Result<usize, RiskError> {
        self.validate()?;
        let required = self
            .descriptors
            .iter()
            .map(|descriptor| match descriptor {
                StyleDescriptorKind::Beta | StyleDescriptorKind::ResidualVolatility => {
                    self.beta_lookback_sessions + 1
                }
                StyleDescriptorKind::Momentum => self.momentum_lookback_sessions + 1,
                StyleDescriptorKind::Liquidity => self.liquidity_sessions,
                StyleDescriptorKind::Size
                | StyleDescriptorKind::NonlinearSize
                | StyleDescriptorKind::BookToPrice => 1,
            })
            .max()
            .unwrap_or(1);
        Ok(required + self.suspension_warmup_sessions)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum DailyStyleMissingReason {
    SourceMissing,
    InsufficientHistory,
    UndefinedArithmetic,
    ConstantCrossSection,
}
use DailyStyleMissingReason::{
    ConstantCrossSection, InsufficientHistory, SourceMissing, UndefinedArithmetic,
};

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
    transforms: Vec<Option<CrossSectionTransform>>,
    nonlinear_transform: Option<NonlinearTransform>,
}

impl DailyStyleReport {
    /// Common S basis, independent of the method-specific A/H projection.
    pub fn normalization_basis_fingerprint(&self) -> Result<String, RiskError> {
        let mut sink = Sha256Sink::new();
        hash_bytes(&mut sink, b"alfars.daily-style-normalization-basis.v1\0")?;
        hash_canonical_json(
            &mut sink,
            &(
                self.at,
                self.observation_end,
                self.observation_cutoff,
                &self.declaration,
                &self.normalization_asset_keys,
                &self.transforms,
                &self.nonlinear_transform,
            ),
            "daily styles",
        )?;
        Ok(finish_hex(sink))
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
        let k = self.style_names.len();
        let mut complete = Vec::new();
        for i in 0..self.asset_keys.len() {
            let mut available = true;
            for (col, name) in self.style_names.iter().enumerate() {
                let cell = i * k + col;
                match (self.values[cell], self.missing_reasons[cell]) {
                    (Some(v), None) if v.is_finite() => {}
                    (None, Some(SourceMissing | InsufficientHistory)) => available = false,
                    _ => {
                        return Err(invalid(format!(
                            "undefined projected style {} {} {:?}",
                            self.symbols[i], name, self.missing_reasons[cell]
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

    pub(crate) fn project_rows(&self, rows: &[usize]) -> Result<Self, RiskError> {
        if rows.is_empty()
            || !rows.windows(2).all(|w| w[0] < w[1])
            || rows.last().is_some_and(|i| *i >= self.asset_keys.len())
        {
            return Err(invalid("invalid complete style subset"));
        }
        let k = self.style_names.len();
        fn matrix<T: Clone>(values: &[T], rows: &[usize], k: usize) -> Vec<T> {
            rows.iter()
                .flat_map(|i| values[i * k..i * k + k].iter().cloned())
                .collect()
        }
        let mut sink = Sha256Sink::new();
        hash_bytes(&mut sink, b"alfars.projected-style-subset.v1\0")?;
        hash_bytes(&mut sink, self.fingerprint.as_bytes())?;
        for &row in rows {
            hash_bytes(&mut sink, &self.asset_keys[row].to_le_bytes())?;
        }
        Ok(Self {
            at: self.at,
            observation_end: self.observation_end,
            observation_cutoff: self.observation_cutoff,
            asset_keys: rows.iter().map(|&i| self.asset_keys[i]).collect(),
            symbols: rows.iter().map(|&i| self.symbols[i].clone()).collect(),
            style_names: self.style_names.clone(),
            raw_values: matrix(&self.raw_values, rows, k),
            values: matrix(&self.values, rows, k),
            missing_reasons: matrix(&self.missing_reasons, rows, k),
            observation_counts: matrix(&self.observation_counts, rows, k),
            suspension_derived_counts: matrix(&self.suspension_derived_counts, rows, k),
            market_estimated_return_counts: matrix(&self.market_estimated_return_counts, rows, k),
            liquidity_clipped: rows.iter().map(|&i| self.liquidity_clipped[i]).collect(),
            declaration: self.declaration.clone(),
            input_fingerprint: self.input_fingerprint.clone(),
            fingerprint: finish_hex(sink),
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

    pub(crate) fn exposures_for_rows(
        &self,
        rows: &[usize],
    ) -> Result<StyleExposureView, RiskError> {
        let k = self.style_names.len();
        let values = self.values();
        let values = rows
            .iter()
            .flat_map(|&i| values[i * k..i * k + k].iter().copied())
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| invalid("incomplete daily styles cannot become Opt exposures"))?;
        let market_tz = self.declaration.market_tz;
        let input = StyleExposureInput::from_owner_values(
            self.at
                .trading_date_in(market_tz)
                .map_err(|e| invalid(e.to_string()))?,
            rows.iter().map(|&i| self.asset_keys[i]).collect(),
            self.style_names.clone(),
            values,
            vec![true; rows.len() * k],
            vec![self.fingerprint.clone(); k],
            vec![
                ExposurePreprocessDeclaration {
                    winsorize_quantile: None,
                    standardize: false,
                };
                k
            ],
        )?;
        style_exposures(input, self.at, market_tz)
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

/// Stateless projected daily styles normalized on `input.eligible_rows()`.
pub fn projected_daily_styles(
    input: &dyn DailyStyleProjectionView,
    declaration: &DailyStyleDeclaration,
    max_task_allocation_bytes: usize,
) -> Result<DailyStyleReport, RiskError> {
    declaration.validate()?;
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
    let mut report = daily_styles_impl(obs, declaration, grant, Some(input.eligible_rows()))?;
    report.estimated_allocation_bytes = report
        .estimated_allocation_bytes
        .checked_add(extra)
        .filter(|v| *v <= max_task_allocation_bytes)
        .ok_or_else(|| invalid("projected result exceeds cap"))?;
    report.input_fingerprint = input.fingerprint().into();
    let mut sink = Sha256Sink::new();
    hash_bytes(&mut sink, b"alfars.projected-daily-styles.v1\0")?;
    hash_bytes(&mut sink, input.fingerprint().as_bytes())?;
    hash_bytes(&mut sink, report.fingerprint.as_bytes())?;
    hash_canonical_json(
        &mut sink,
        &(
            &report.normalization_asset_keys,
            &report.transforms,
            &report.nonlinear_transform,
        ),
        "daily styles",
    )?;
    report.fingerprint = finish_hex(sink);
    Ok(report)
}

/// Stateless daily style computation from a `DailyStyleInputView`.
pub fn daily_styles(
    input: &dyn DailyStyleInputView,
    declaration: &DailyStyleDeclaration,
    max_task_allocation_bytes: usize,
) -> Result<DailyStyleReport, RiskError> {
    declaration.validate()?;
    daily_styles_from_observations(
        input.observations_view(),
        declaration,
        max_task_allocation_bytes,
    )
}

/// Stateless daily style computation from a `DailyStyleObservationsView`.
pub fn daily_styles_from_observations(
    input: &dyn DailyStyleObservationsView,
    declaration: &DailyStyleDeclaration,
    max_task_allocation_bytes: usize,
) -> Result<DailyStyleReport, RiskError> {
    declaration.validate()?;
    daily_styles_impl(input, declaration, max_task_allocation_bytes, None)
}

fn daily_styles_impl(
    input: &dyn DailyStyleObservationsView,
    declaration: &DailyStyleDeclaration,
    max_task_allocation_bytes: usize,
    normalization: Option<&[usize]>,
) -> Result<DailyStyleReport, RiskError> {
    declaration.validate()?;
    if declaration.verified_suspensions != input.has_suspension_support() {
        return Err(invalid("suspension declaration differs from Data support"));
    }
    let col_of = |kind: StyleDescriptorKind| -> Option<usize> {
        declaration.descriptors.iter().position(|&d| d == kind)
    };
    let k = declaration.descriptors.len();
    let size_col = col_of(StyleDescriptorKind::Size);
    let nlsize_col = col_of(StyleDescriptorKind::NonlinearSize);
    let beta_col = col_of(StyleDescriptorKind::Beta);
    let mom_col = col_of(StyleDescriptorKind::Momentum);
    let resvol_col = col_of(StyleDescriptorKind::ResidualVolatility);
    let liq_col = col_of(StyleDescriptorKind::Liquidity);
    let bp_col = col_of(StyleDescriptorKind::BookToPrice);

    let needs_close = beta_col.is_some() || resvol_col.is_some() || mom_col.is_some();
    let needs_cap = size_col.is_some() || nlsize_col.is_some();
    let needs_turnover = liq_col.is_some();
    let needs_pb = bp_col.is_some();
    let needs_index = beta_col.is_some()
        || resvol_col.is_some()
        || (mom_col.is_some() && declaration.estimate_ipo_momentum);
    let needs_multi_day = beta_col.is_some()
        || resvol_col.is_some()
        || mom_col.is_some()
        || (liq_col.is_some() && declaration.liquidity_sessions > 1);
    let min_h = if needs_multi_day { 2 } else { 1 };

    let instruments = input.instruments();
    let dates = input.dates();
    let n = instruments.len();
    let h = dates.len();
    if n == 0
        || (normalization.is_none() && n > 5000)
        || !(min_h..=1251 + declaration.suspension_warmup_sessions).contains(&h)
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
    let active_channels = usize::from(needs_close)
        + usize::from(needs_cap)
        + usize::from(needs_turnover)
        + usize::from(needs_pb);
    // Charged together: borrowed Data owner, result, hashing serialization,
    // per-asset regression scratch and per-column standardization scratch.
    let per_asset_bytes = k
        .checked_mul(128 + std::mem::size_of::<usize>() + 5)
        .and_then(|v| v.checked_add(1154))
        .ok_or_else(|| invalid("allocation size overflow"))?;
    let scratch = n
        .checked_mul(per_asset_bytes)
        .and_then(|v| v.checked_add(h.checked_mul(64)?))
        .and_then(|v| v.checked_add(16384))
        .and_then(|v| {
            if declaration.verified_suspensions {
                v.checked_add(n.checked_mul(h)?.checked_mul(
                    active_channels
                        * (std::mem::size_of::<f64>()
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

    let close_channel = if needs_close {
        Some(
            input
                .effective_channel("close")
                .map_err(|e| invalid(e.to_string()))?,
        )
    } else {
        None
    };
    let cap_channel = if needs_cap {
        Some(
            input
                .effective_channel("total_mv")
                .map_err(|e| invalid(e.to_string()))?,
        )
    } else {
        None
    };
    let turnover_channel = if needs_turnover {
        Some(
            input
                .effective_channel("turnover_rate")
                .map_err(|e| invalid(e.to_string()))?,
        )
    } else {
        None
    };
    let pb_channel = if needs_pb {
        Some(
            input
                .effective_channel("pb")
                .map_err(|e| invalid(e.to_string()))?,
        )
    } else {
        None
    };
    let raw_close = if beta_col.is_some() || resvol_col.is_some() {
        Some(
            input
                .field_values("close")
                .map_err(|e| invalid(e.to_string()))?,
        )
    } else {
        None
    };
    let raw_close_missing = if beta_col.is_some()
        || resvol_col.is_some()
        || (declaration.verified_suspensions && mom_col.is_some())
    {
        Some(
            input
                .field_missing("close")
                .map_err(|e| invalid(e.to_string()))?,
        )
    } else {
        None
    };
    let index = input.index_close();
    if needs_index && index.len() != h {
        return Err(invalid("index calendar differs"));
    }

    let mut raw = vec![None; n * k];
    let mut reasons = vec![None; n * k];
    let mut counts = vec![0; n * k];
    let mut market_estimated_return_counts = vec![0; n * k];
    let mut zero_liquidity = vec![false; n];
    let mut liquidity_clipped = vec![false; n];
    for i in 0..n {
        let last = (h - 1) * n + i;
        let mut put = |style: usize, result: Result<f64, DailyStyleMissingReason>, count: usize| {
            counts[i * k + style] = count;
            match result {
                Ok(v) => raw[i * k + style] = Some(v),
                Err(r) => reasons[i * k + style] = Some(r),
            }
        };

        if let (Some(col), Some(cap_ch)) = (size_col, cap_channel.as_ref()) {
            let (cap, cap_missing) = (&cap_ch.values, &cap_ch.missing);
            let size = if cap_missing[last].is_some() {
                Err(SourceMissing)
            } else if cap[last] <= 0.0 {
                Err(UndefinedArithmetic)
            } else {
                finite(cap[last].ln())
            };
            put(col, size, usize::from(cap_missing[last].is_none()));
        }

        if let (Some(col), Some(pb_ch)) = (bp_col, pb_channel.as_ref()) {
            let (pb, pb_missing) = (&pb_ch.values, &pb_ch.missing);
            let value = if pb_missing[last].is_some() {
                Err(SourceMissing)
            } else if !pb[last].is_finite() || pb[last] == 0.0 {
                Err(UndefinedArithmetic)
            } else {
                finite(1.0 / pb[last])
            };
            put(col, value, usize::from(pb_missing[last].is_none()));
        }

        if let (Some(col), Some(close_ch)) = (mom_col, close_channel.as_ref()) {
            let (close, close_missing) = (&close_ch.values, &close_ch.missing);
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
                            market_estimated_return_counts[i * k + col] = intervals;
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
            put(col, momentum, count);
        }

        if let (Some(col), Some(turnover_ch)) = (liq_col, turnover_channel.as_ref()) {
            let (turnover, turnover_missing) = (&turnover_ch.values, &turnover_ch.missing);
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
            put(col, liquidity, observed);
        }

        if (beta_col.is_some() || resvol_col.is_some())
            && let (Some(close_ch), Some(raw_c), Some(raw_cm)) =
                (close_channel.as_ref(), raw_close, raw_close_missing)
        {
            let (close, close_missing) = (&close_ch.values, &close_ch.missing);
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
            } else if observed_pairs(raw_c, raw_cm, n, h, i, start)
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
            if let Some(col) = beta_col {
                put(col, regression.map(|p| p.0), pairs.len());
            }
            if let Some(col) = resvol_col {
                put(col, regression.map(|p| p.1), pairs.len());
            }
        }
    }

    // NonlinearSize always evaluates after Size regardless of declared column order.
    let nonlinear_transform = if let (Some(nl_col), Some(s_col), Some(cap_ch)) =
        (nlsize_col, size_col, cap_channel.as_ref())
    {
        let cap = &cap_ch.values;
        let peer_sizes: Vec<(usize, f64)> = population
            .iter()
            .copied()
            .filter_map(|i| raw[i * k + s_col].map(|size| (i, size)))
            .collect();
        let targets: Vec<(usize, f64)> = (0..n)
            .filter_map(|i| raw[i * k + s_col].map(|size| (i, size)))
            .collect();
        let sizes: Vec<f64> = peer_sizes.iter().map(|&(_, size)| size).collect();
        let nonlinear = if peer_sizes.len() < 3 {
            Err(InsufficientHistory)
        } else if let Some((mean, std)) = mean_std_ddof1(&sizes) {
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
            counts[i * k + nl_col] = counts[i * k + s_col];
            reasons[i * k + nl_col] = reasons[i * k + s_col];
        }
        let fit_opt = nonlinear.as_ref().ok().cloned();
        match nonlinear {
            Ok(fit) => {
                for &(i, size) in &targets {
                    let z = (size - fit.mean) / fit.std;
                    match finite(z.powi(3) - fit.my - fit.slope * (z - fit.mx)) {
                        Ok(v) => raw[i * k + nl_col] = Some(v),
                        Err(reason) => reasons[i * k + nl_col] = Some(reason),
                    }
                }
            }
            Err(reason) => {
                for &(i, _) in &targets {
                    reasons[i * k + nl_col] = Some(reason);
                }
            }
        }
        fit_opt
    } else {
        None
    };

    let mut values = raw.clone();
    let mut transforms = Vec::with_capacity(k);
    for col in 0..k {
        let column: Vec<_> = population
            .iter()
            .copied()
            .filter_map(|i| raw[i * k + col])
            .collect();
        if let Some(transform) =
            fit_winsorize_and_standardize(&column, declaration.winsorize_quantile)
        {
            for i in 0..n {
                if let Some(raw_val) = raw[i * k + col] {
                    let v = match (transform.lower, transform.upper) {
                        (Some(lo), Some(hi)) => raw_val.clamp(lo, hi),
                        _ => raw_val,
                    };
                    match finite((v - transform.mean) / transform.std) {
                        Ok(value) => values[i * k + col] = Some(value),
                        Err(reason) => {
                            values[i * k + col] = None;
                            reasons[i * k + col] = Some(reason);
                        }
                    }
                }
            }
            if liq_col == Some(col)
                && let Some(lower) = transform.lower
                && let Ok(exposure) = finite((lower - transform.mean) / transform.std)
            {
                for i in 0..n {
                    if zero_liquidity[i] {
                        values[i * k + col] = Some(exposure);
                        reasons[i * k + col] = None;
                        liquidity_clipped[i] = true;
                    }
                }
            }
            transforms.push(Some(transform));
        } else {
            for i in 0..n {
                if raw[i * k + col].is_some() {
                    values[i * k + col] = None;
                    reasons[i * k + col] = Some(ConstantCrossSection);
                }
            }
            transforms.push(None);
        }
    }

    let mut suspension_derived_counts = vec![0; n * k];
    if declaration.verified_suspensions {
        let tm = if needs_turnover {
            Some(
                input
                    .field_missing("turnover_rate")
                    .map_err(|e| invalid(e.to_string()))?,
            )
        } else {
            None
        };
        let cap_m = if needs_cap {
            Some(
                input
                    .field_missing("total_mv")
                    .map_err(|e| invalid(e.to_string()))?,
            )
        } else {
            None
        };
        let pb_m = if needs_pb {
            Some(
                input
                    .field_missing("pb")
                    .map_err(|e| invalid(e.to_string()))?,
            )
        } else {
            None
        };
        for i in 0..n {
            let last = (h - 1) * n + i;
            if let (Some(orig), Some(ch)) = (cap_m, cap_channel.as_ref()) {
                for col in [size_col, nlsize_col].into_iter().flatten() {
                    counts[i * k + col] = usize::from(orig[last].is_none());
                    suspension_derived_counts[i * k + col] = usize::from(ch.derived[last]);
                }
            }
            if let (Some(col), Some(orig), Some(ch)) = (bp_col, pb_m, pb_channel.as_ref()) {
                counts[i * k + col] = usize::from(orig[last].is_none());
                suspension_derived_counts[i * k + col] = usize::from(ch.derived[last]);
            }
            if let (Some(col), Some(cm), Some(ch)) =
                (mom_col, raw_close_missing, close_channel.as_ref())
            {
                let endpoints = [
                    declaration.momentum_lookback_sessions,
                    declaration.momentum_skip_sessions,
                ]
                .into_iter()
                .filter_map(|offset| (h - 1).checked_sub(offset).map(|t| t * n + i))
                .collect::<Vec<_>>();
                counts[i * k + col] = endpoints.iter().filter(|&&j| cm[j].is_none()).count();
                suspension_derived_counts[i * k + col] =
                    endpoints.iter().filter(|&&j| ch.derived[j]).count();
            }
            if let (Some(col), Some(orig), Some(ch)) = (liq_col, tm, turnover_channel.as_ref()) {
                let start = h.saturating_sub(declaration.liquidity_sessions);
                counts[i * k + col] = (start..h).filter(|&t| orig[t * n + i].is_none()).count();
                suspension_derived_counts[i * k + col] =
                    (start..h).filter(|&t| ch.derived[t * n + i]).count();
            }
            if let (Some(raw_c), Some(raw_cm), Some(ch)) =
                (raw_close, raw_close_missing, close_channel.as_ref())
            {
                let start = h.saturating_sub(declaration.beta_lookback_sessions + 1);
                let raw_pairs = observed_pairs(raw_c, raw_cm, n, h, i, start);
                let derived = (start..h).filter(|&t| ch.derived[t * n + i]).count();
                for col in [beta_col, resvol_col].into_iter().flatten() {
                    counts[i * k + col] = raw_pairs;
                    suspension_derived_counts[i * k + col] = derived;
                }
            }
        }
    }

    let mut sink = Sha256Sink::new();
    hash_bytes(&mut sink, b"alfars.daily-styles.v2\0")?;
    hash_bytes(&mut sink, input.fingerprint().as_bytes())?;
    hash_canonical_json(
        &mut sink,
        &(
            declaration,
            &raw,
            &values,
            &reasons,
            &counts,
            &suspension_derived_counts,
            &market_estimated_return_counts,
            &liquidity_clipped,
        ),
        "daily styles",
    )?;
    let observation_end = *dates
        .last()
        .ok_or_else(|| invalid("observation panel has no dates"))?;
    Ok(DailyStyleReport {
        at: input.at(),
        observation_end,
        observation_cutoff: input.observation_cutoff(),
        asset_keys: instruments.iter().map(|id| id.as_u64()).collect(),
        symbols: input.symbols().to_vec(),
        style_names: declaration
            .descriptors
            .iter()
            .map(|d| d.as_str().to_owned())
            .collect(),
        raw_values: raw,
        values,
        missing_reasons: reasons,
        observation_counts: counts,
        suspension_derived_counts,
        market_estimated_return_counts,
        liquidity_clipped,
        declaration: declaration.clone(),
        input_fingerprint: input.fingerprint().into(),
        fingerprint: finish_hex(sink),
        estimated_allocation_bytes,
        normalization_asset_keys: population
            .iter()
            .map(|&i| instruments[i].as_u64())
            .collect(),
        transforms,
        nonlinear_transform,
    })
}

#[cfg(test)]
mod tests {
    use alfars_core::codec::canonical_json::canonical_json_to_vec;
    use alfars_core::codec::json::{JsonLimits, deserialize_json_bounded};

    use super::*;
    use crate::tests::{
        SyntheticStyleProjection, TEST_CAP, synthetic_sha256, synthetic_style_input,
    };

    fn test_at() -> Timestamp {
        Timestamp::from_civil_utc(2025, 1, 15, 1, 0, 0, 0).unwrap()
    }

    fn small_decl() -> DailyStyleDeclaration {
        DailyStyleDeclaration {
            beta_lookback_sessions: 20,
            beta_minimum_observations: 10,
            momentum_lookback_sessions: 15,
            momentum_skip_sessions: 2,
            liquidity_sessions: 5,
            ..DailyStyleDeclaration::asia_barra7()
        }
    }

    #[test]
    fn style_descriptor_kind_parse_roundtrips_and_rejects_unknown() {
        for kind in StyleModelPreset::AsiaBarra7.descriptors() {
            assert_eq!(StyleDescriptorKind::parse(kind.as_str()), Ok(kind));
            assert_eq!(
                StyleDescriptorKind::parse(&format!("  {}  ", kind.as_str().to_ascii_uppercase())),
                Ok(kind)
            );
        }
        for unknown in ["", "   ", "unknown", "volatility", "market_cap"] {
            assert!(
                matches!(
                    StyleDescriptorKind::parse(unknown),
                    Err(RiskError::InvalidInput(_))
                ),
                "expected InvalidInput for {unknown:?}"
            );
        }
    }

    #[test]
    fn declaration_preset_validation_history_sessions_and_serde_defaults() {
        let default = DailyStyleDeclaration::default();
        assert_eq!(default, DailyStyleDeclaration::asia_barra7());
        assert_eq!(
            default.descriptors,
            StyleModelPreset::AsiaBarra7.descriptors()
        );
        assert_eq!(default.market_tz, MarketTz::AsiaShanghai);
        assert_eq!(default.history_sessions().unwrap(), 253);

        // Single-date subset requires only 1 + warmup sessions.
        let single_date = DailyStyleDeclaration {
            descriptors: vec![StyleDescriptorKind::Size, StyleDescriptorKind::BookToPrice],
            ..default.clone()
        };
        assert_eq!(single_date.history_sessions().unwrap(), 1);
        let single_with_warmup = DailyStyleDeclaration {
            verified_suspensions: true,
            suspension_warmup_sessions: 5,
            ..single_date.clone()
        };
        assert_eq!(single_with_warmup.history_sessions().unwrap(), 6);

        // Descriptor-set validation failures.
        assert!(
            DailyStyleDeclaration {
                descriptors: vec![],
                ..default.clone()
            }
            .validate()
            .is_err()
        );
        assert!(
            DailyStyleDeclaration {
                descriptors: vec![StyleDescriptorKind::Size, StyleDescriptorKind::Size],
                ..default.clone()
            }
            .validate()
            .is_err()
        );
        assert!(
            DailyStyleDeclaration {
                descriptors: vec![
                    StyleDescriptorKind::NonlinearSize,
                    StyleDescriptorKind::Beta
                ],
                ..default.clone()
            }
            .validate()
            .is_err()
        );
        // Reversed [NonlinearSize, Size] is valid.
        assert!(
            DailyStyleDeclaration {
                descriptors: vec![
                    StyleDescriptorKind::NonlinearSize,
                    StyleDescriptorKind::Size,
                ],
                ..default.clone()
            }
            .validate()
            .is_ok()
        );

        // Invalid timezone offsets fail closed.
        for bad_offset in [-1440, 1440, 2000] {
            assert!(
                DailyStyleDeclaration {
                    market_tz: MarketTz::FixedOffsetMinutes(bad_offset),
                    ..default.clone()
                }
                .validate()
                .is_err()
            );
        }

        // Lookback, warmup, IPO, zero-liquidity, and winsorization bounds.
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
        assert!(
            DailyStyleDeclaration {
                liquidity_sessions: 1251,
                ..default.clone()
            }
            .history_sessions()
            .is_err()
        );
        assert!(
            DailyStyleDeclaration {
                estimate_ipo_momentum: true,
                verified_suspensions: false,
                ..default.clone()
            }
            .validate()
            .is_err()
        );
        assert!(
            DailyStyleDeclaration {
                clip_suspended_zero_liquidity: true,
                verified_suspensions: true,
                winsorize_quantile: None,
                ..default.clone()
            }
            .validate()
            .is_err()
        );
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
            ..extended
        };
        assert_eq!(maximum.history_sessions().unwrap(), 1503);

        // Legacy JSON missing new #[serde(default)] fields deserializes to AsiaBarra7 defaults
        // using L0a alfars_core::codec::json (zero serde_json dep).
        let legacy_json = br#"{
            "beta_lookback_sessions": 252,
            "beta_minimum_observations": 50,
            "momentum_lookback_sessions": 252,
            "momentum_skip_sessions": 21,
            "liquidity_sessions": 21,
            "winsorize_quantile": 0.01
        }"#;
        let limits = JsonLimits::new(16 * 1024, 16);
        let decoded: DailyStyleDeclaration = deserialize_json_bounded(legacy_json, limits).unwrap();
        assert_eq!(decoded, default);

        // Custom subset + MarketTz round-trip through canonical_json + bounded json parser.
        let custom = DailyStyleDeclaration {
            descriptors: vec![
                StyleDescriptorKind::BookToPrice,
                StyleDescriptorKind::NonlinearSize,
                StyleDescriptorKind::Size,
            ],
            market_tz: MarketTz::FixedOffsetMinutes(-300),
            ..small_decl()
        };
        let bytes = canonical_json_to_vec(&custom).unwrap();
        let roundtrip: DailyStyleDeclaration = deserialize_json_bounded(&bytes, limits).unwrap();
        assert_eq!(roundtrip, custom);

        // Unknown fields are rejected by #[serde(deny_unknown_fields)].
        let unknown_json = br#"{
            "beta_lookback_sessions": 252,
            "beta_minimum_observations": 50,
            "momentum_lookback_sessions": 252,
            "momentum_skip_sessions": 21,
            "liquidity_sessions": 21,
            "winsorize_quantile": 0.01,
            "bogus": true
        }"#;
        assert!(deserialize_json_bounded::<DailyStyleDeclaration>(unknown_json, limits).is_err());
    }

    #[test]
    fn asia_barra7_end_to_end_synthetic_formulas_and_determinism() {
        let decl = small_decl();
        let input = synthetic_style_input(25, 16, 4, MarketTz::AsiaShanghai, test_at(), false, 42);
        let report = daily_styles(&input, &decl, TEST_CAP).unwrap();
        let repeated = daily_styles(&input, &decl, TEST_CAP).unwrap();

        assert_eq!(report.fingerprint(), repeated.fingerprint());
        assert_eq!(report.values(), repeated.values());
        assert_eq!(
            report.style_names(),
            &[
                "size",
                "nonlinear_size",
                "beta",
                "momentum",
                "residual_volatility",
                "liquidity",
                "book_to_price",
            ]
        );
        assert_eq!(report.values().len(), 16 * 7);
        assert!(
            report
                .values()
                .iter()
                .all(|v| v.is_some_and(f64::is_finite))
        );
        assert!(report.missing_reasons().iter().all(Option::is_none));

        // Spot-check exact raw formulas on asset 0.
        let obs = &input.observations;
        let h = obs.dates.len();
        let n = obs.instruments.len();
        let last = (h - 1) * n;
        let expected_size = obs.field_values("total_mv").unwrap()[last].ln();
        let expected_bp = 1.0 / obs.field_values("pb").unwrap()[last];
        let close = obs.field_values("close").unwrap();
        let a = (h - 1 - decl.momentum_lookback_sessions) * n;
        let b = (h - 1 - decl.momentum_skip_sessions) * n;
        let expected_mom = (close[b] / close[a]).ln();
        let turnover = obs.field_values("turnover_rate").unwrap();
        let expected_liq = ((h - decl.liquidity_sessions..h)
            .map(|t| turnover[t * n])
            .sum::<f64>()
            / decl.liquidity_sessions as f64)
            .ln();

        assert!((report.raw_values()[0].unwrap() - expected_size).abs() < 1e-13);
        assert!((report.raw_values()[3].unwrap() - expected_mom).abs() < 1e-13);
        assert!((report.raw_values()[5].unwrap() - expected_liq).abs() < 1e-13);
        assert!((report.raw_values()[6].unwrap() - expected_bp).abs() < 1e-13);

        // Complete exposures match report values and respect allocation caps.
        let exposures = report.complete_exposures().unwrap();
        assert_eq!(exposures.names(), report.style_names());
        assert_eq!(
            exposures.values(),
            &report
                .values()
                .iter()
                .map(|v| v.unwrap())
                .collect::<Vec<_>>()
        );
        assert!(daily_styles(&input, &decl, 1).is_err());

        // Short history produces InsufficientHistory on multi-day descriptors while keeping Size/BP.
        let long_decl = DailyStyleDeclaration {
            beta_lookback_sessions: 100,
            beta_minimum_observations: 50,
            momentum_lookback_sessions: 100,
            liquidity_sessions: 50,
            ..decl
        };
        let short = daily_styles(&input, &long_decl, TEST_CAP).unwrap();
        for row in short.missing_reasons().as_chunks::<7>().0 {
            assert_eq!(row[0], None);
            assert_eq!(row[1], None);
            assert_eq!(row[6], None);
            for &col in &[2, 3, 4, 5] {
                assert_eq!(row[col], Some(InsufficientHistory));
            }
        }
        assert!(short.complete_exposures().is_err());
        assert_ne!(report.fingerprint(), short.fingerprint());
    }

    #[test]
    fn configurable_subsets_reversed_nonlinear_size_and_single_date_panels() {
        let base_decl = small_decl();
        let full_input =
            synthetic_style_input(25, 14, 3, MarketTz::AsiaShanghai, test_at(), false, 77);
        let full_report = daily_styles(&full_input, &base_decl, TEST_CAP).unwrap();

        // Reversed ordering [NonlinearSize, Size] computes Size first and outputs in declared order.
        let reversed_decl = DailyStyleDeclaration {
            descriptors: vec![
                StyleDescriptorKind::NonlinearSize,
                StyleDescriptorKind::Size,
            ],
            ..base_decl.clone()
        };
        let rev_report = daily_styles(&full_input, &reversed_decl, TEST_CAP).unwrap();
        assert_eq!(rev_report.style_names(), &["nonlinear_size", "size"]);
        assert_eq!(rev_report.values().len(), 14 * 2);
        for i in 0..14 {
            assert_eq!(
                rev_report.raw_values()[i * 2],
                full_report.raw_values()[i * 7 + 1]
            );
            assert_eq!(
                rev_report.raw_values()[i * 2 + 1],
                full_report.raw_values()[i * 7]
            );
            assert_eq!(rev_report.values()[i * 2], full_report.values()[i * 7 + 1]);
            assert_eq!(rev_report.values()[i * 2 + 1], full_report.values()[i * 7]);
        }

        // K = 3 non-Size subset [BookToPrice, Momentum, Beta].
        let non_size_decl = DailyStyleDeclaration {
            descriptors: vec![
                StyleDescriptorKind::BookToPrice,
                StyleDescriptorKind::Momentum,
                StyleDescriptorKind::Beta,
            ],
            ..base_decl.clone()
        };
        let sub3 = daily_styles(&full_input, &non_size_decl, TEST_CAP).unwrap();
        assert_eq!(sub3.style_names(), &["book_to_price", "momentum", "beta"]);
        assert_eq!(sub3.values().len(), 14 * 3);
        for i in 0..14 {
            assert_eq!(sub3.values()[i * 3], full_report.values()[i * 7 + 6]);
            assert_eq!(sub3.values()[i * 3 + 1], full_report.values()[i * 7 + 3]);
            assert_eq!(sub3.values()[i * 3 + 2], full_report.values()[i * 7 + 2]);
        }

        // K = 1 single-date panel (h == 1) without close/turnover/index channels!
        let mut single_input =
            synthetic_style_input(1, 10, 2, MarketTz::Utc, test_at(), false, 101);
        single_input.observations.remove_field("close");
        single_input.observations.remove_field("turnover_rate");
        single_input.observations.index_close.clear();
        let single_decl = DailyStyleDeclaration {
            descriptors: vec![StyleDescriptorKind::BookToPrice],
            market_tz: MarketTz::Utc,
            ..base_decl.clone()
        };
        let sub1 = daily_styles(&single_input, &single_decl, TEST_CAP).unwrap();
        assert_eq!(sub1.style_names(), &["book_to_price"]);
        assert_eq!(sub1.values().len(), 10);
        assert!(sub1.complete_exposures().is_ok());

        // Single-date [Liquidity] with liquidity_sessions == 1 succeeds on h == 1,
        // while liquidity_sessions == 2 rejects h == 1.
        let liq1_input = synthetic_style_input(1, 10, 2, MarketTz::Utc, test_at(), false, 102);
        let liq1_decl = DailyStyleDeclaration {
            descriptors: vec![StyleDescriptorKind::Liquidity],
            liquidity_sessions: 1,
            market_tz: MarketTz::Utc,
            ..base_decl.clone()
        };
        assert!(daily_styles(&liq1_input, &liq1_decl, TEST_CAP).is_ok());
        let liq2_decl = DailyStyleDeclaration {
            liquidity_sessions: 2,
            ..liq1_decl
        };
        assert!(daily_styles(&liq1_input, &liq2_decl, TEST_CAP).is_err());
    }

    #[test]
    fn configurable_market_tz_anchors_exposure_dates_across_rollover() {
        // 2025-01-02T20:00:00Z => 2025-01-02 in UTC and UTC-5, 2025-01-03 in Asia/Shanghai.
        let rollover_at = Timestamp::from_civil_utc(2025, 1, 2, 20, 0, 0, 0).unwrap();
        for tz in [
            MarketTz::Utc,
            MarketTz::AsiaShanghai,
            MarketTz::FixedOffsetMinutes(-300),
        ] {
            let decl = DailyStyleDeclaration {
                descriptors: vec![StyleDescriptorKind::Size, StyleDescriptorKind::BookToPrice],
                market_tz: tz,
                ..small_decl()
            };
            let input = synthetic_style_input(1, 8, 2, tz, rollover_at, false, 55);
            let report = daily_styles(&input, &decl, TEST_CAP).unwrap();
            let exposures = report.complete_exposures().unwrap();
            assert_eq!(exposures.at(), rollover_at.trading_date_in(tz).unwrap());
        }
        assert_ne!(
            rollover_at.trading_date_in(MarketTz::Utc).unwrap(),
            rollover_at.trading_date_in(MarketTz::AsiaShanghai).unwrap()
        );
    }

    #[test]
    fn projected_daily_styles_common_normalization_basis_invariant_to_carried_holdings() {
        let decl = DailyStyleDeclaration {
            verified_suspensions: true,
            descriptors: vec![
                StyleDescriptorKind::Size,
                StyleDescriptorKind::NonlinearSize,
                StyleDescriptorKind::BookToPrice,
            ],
            ..small_decl()
        };
        let at1 = test_at();
        let base1 = synthetic_style_input(5, 12, 3, MarketTz::AsiaShanghai, at1, true, 303);
        let eligible_rows = vec![0, 1, 2, 3, 4, 5, 6, 7];
        let proj_empty = SyntheticStyleProjection {
            observations: base1.observations.clone(),
            industries: base1.industries.clone(),
            eligible_rows: eligible_rows.clone(),
            held_rows: vec![],
            industry_rows: (0..12).collect(),
            benchmark_weights: vec![1.0 / 12.0; 12],
            age_eligible: vec![true; 12],
            suspension_known: vec![true; 12],
            fingerprint: synthetic_sha256("proj-empty-h"),
            extra_bytes: 1024,
        };
        let proj_carried = SyntheticStyleProjection {
            held_rows: vec![9, 10],
            fingerprint: synthetic_sha256("proj-carried-h"),
            ..proj_empty.clone()
        };

        let a = projected_daily_styles(&proj_empty, &decl, TEST_CAP).unwrap();
        let b = projected_daily_styles(&proj_carried, &decl, TEST_CAP).unwrap();
        assert_eq!(a.normalization_asset_keys(), b.normalization_asset_keys());
        assert_eq!(
            a.normalization_basis_fingerprint().unwrap(),
            b.normalization_basis_fingerprint().unwrap()
        );
        assert_ne!(a.fingerprint(), b.fingerprint());

        // Different date produces distinct normalization basis fingerprint.
        let at2 = Timestamp::from_civil_utc(2025, 1, 16, 1, 0, 0, 0).unwrap();
        let base2 = synthetic_style_input(5, 12, 3, MarketTz::AsiaShanghai, at2, true, 304);
        let proj_later = SyntheticStyleProjection {
            observations: base2.observations,
            industries: base2.industries,
            fingerprint: synthetic_sha256("proj-later"),
            ..proj_empty.clone()
        };
        let later = projected_daily_styles(&proj_later, &decl, TEST_CAP).unwrap();
        assert_ne!(
            a.normalization_basis_fingerprint().unwrap(),
            later.normalization_basis_fingerprint().unwrap()
        );

        // Full eligible_rows matches ordinary daily_styles_from_observations values bit-for-bit.
        let proj_all = SyntheticStyleProjection {
            eligible_rows: (0..12).collect(),
            fingerprint: synthetic_sha256("proj-all"),
            ..proj_empty.clone()
        };
        let ordinary =
            daily_styles_from_observations(&base1.observations, &decl, TEST_CAP).unwrap();
        let projected_all = projected_daily_styles(&proj_all, &decl, TEST_CAP).unwrap();
        assert_eq!(ordinary.raw_values(), projected_all.raw_values());
        assert_eq!(ordinary.values(), projected_all.values());
        assert_eq!(ordinary.missing_reasons(), projected_all.missing_reasons());

        // covariance_rows and project_rows work with dynamic K = 3.
        let cov_rows = a.covariance_rows(&proj_empty).unwrap();
        assert_eq!(cov_rows, (0..12).collect::<Vec<_>>());
        let subset = a.project_rows(&[0, 3, 7]).unwrap();
        assert_eq!(subset.values().len(), 3 * 3);
        assert_eq!(
            subset.normalization_basis_fingerprint().unwrap(),
            a.normalization_basis_fingerprint().unwrap()
        );

        // verified_suspensions=false fails closed on projected_daily_styles.
        let bad_decl = DailyStyleDeclaration {
            verified_suspensions: false,
            ..decl
        };
        assert!(projected_daily_styles(&proj_empty, &bad_decl, TEST_CAP).is_err());
    }

    #[test]
    fn suspensions_ipo_momentum_and_zero_liquidity_clip_dynamic_column() {
        // Put Liquidity at col 0 and Momentum at col 1 (non-default indices!) to prove
        // zero-liquidity clip and IPO momentum never rely on hardcoded column 5 / 3.
        let decl = DailyStyleDeclaration {
            verified_suspensions: true,
            suspension_warmup_sessions: 2,
            estimate_ipo_momentum: true,
            clip_suspended_zero_liquidity: true,
            descriptors: vec![
                StyleDescriptorKind::Liquidity,
                StyleDescriptorKind::Momentum,
                StyleDescriptorKind::Size,
            ],
            ..small_decl()
        };
        let h = 22;
        let n = 12;
        let mut input =
            synthetic_style_input(h, n, 3, MarketTz::AsiaShanghai, test_at(), true, 909);

        // Asset 0: whole-day suspended for the entire liquidity window (last 5 sessions) -> zero liquidity.
        let liq_start = h - decl.liquidity_sessions;
        for t in liq_start..h {
            input.observations.whole_day.as_mut().unwrap()[t * n] = true;
            input.observations.set_cell(
                "turnover_rate",
                t,
                0,
                f64::NAN,
                Some(MissingReason::Missing),
            );
            input
                .observations
                .set_cell("total_mv", t, 0, f64::NAN, Some(MissingReason::Missing));
        }

        // Asset 1: IPO listing midway through momentum window (pre-listing for t < 12).
        let mom_a = h - 1 - decl.momentum_lookback_sessions;
        let listing_t = mom_a + 5;
        for t in 0..listing_t {
            input.observations.before_listing.as_mut().unwrap()[t * n + 1] = true;
            input
                .observations
                .set_cell("close", t, 1, f64::NAN, Some(MissingReason::Missing));
        }

        // Asset 2: genuine unverified post-listing gap at mom_a -> must remain SourceMissing.
        input
            .observations
            .set_cell("close", mom_a, 2, f64::NAN, Some(MissingReason::Missing));

        let off = DailyStyleDeclaration {
            estimate_ipo_momentum: false,
            clip_suspended_zero_liquidity: false,
            ..decl.clone()
        };
        let before = daily_styles(&input, &off, TEST_CAP).unwrap();
        let after = daily_styles(&input, &decl, TEST_CAP).unwrap();

        // Asset 0 Liquidity (col 0): raw stays None, before=UndefinedArithmetic, after clipped to finite lower bound.
        assert_eq!(before.raw_values()[0], None);
        assert_eq!(after.raw_values()[0], None);
        assert_eq!(before.missing_reasons()[0], Some(UndefinedArithmetic));
        assert_eq!(after.missing_reasons()[0], None);
        assert!(after.values()[0].unwrap().is_finite());
        assert!(after.liquidity_clipped()[0]);
        assert!(!before.liquidity_clipped()[0]);
        // Asset 0 Size (col 2) was carried forward from pre-suspension total_mv.
        assert_eq!(after.suspension_derived_counts()[2], 1);
        assert_eq!(after.observation_counts()[2], 0);
        // Asset 0 Liquidity (col 0) had all 5 days suspension-derived.
        assert_eq!(
            after.suspension_derived_counts()[0],
            decl.liquidity_sessions
        );
        // Non-suspended peer liquidity exposures must be unaffected by the clipped asset.
        for i in 1..n {
            assert_eq!(before.values()[i * 3], after.values()[i * 3]);
            assert!(!after.liquidity_clipped()[i]);
        }

        // Asset 1 Momentum (col 1): before=InsufficientHistory, after=estimated via IPO market proxy.
        let asset1_mom = 3 + 1;
        assert_eq!(
            before.missing_reasons()[asset1_mom],
            Some(InsufficientHistory)
        );
        assert_eq!(after.missing_reasons()[asset1_mom], None);
        assert!(after.raw_values()[asset1_mom].unwrap().is_finite());
        assert_eq!(
            after.market_estimated_return_counts()[asset1_mom],
            listing_t - mom_a
        );
        assert_eq!(before.market_estimated_return_counts()[asset1_mom], 0);

        // Asset 2 Momentum (col 1): post-listing gap stays SourceMissing even with IPO estimation enabled.
        assert_eq!(after.missing_reasons()[2 * 3 + 1], Some(SourceMissing));
        assert_eq!(after.market_estimated_return_counts()[2 * 3 + 1], 0);
    }
}
