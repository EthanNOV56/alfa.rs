//! Research mode (executor-surface §1.7; algo research-cv).

use crate::account::{Account, AccountId};
use crate::cost::CostConfig;
use crate::matching::{MatchingDecl, ParticipationDecl};
use crate::serial_matrix::{
    OrderExecutionModel, RebalanceSchedule, TradableState, TradingConstraints, serial_matrix_t2,
};
use crate::{ExecError, Fill, IdempotencyKey, MarketBar, execute_targets_against_bars};
use alfars_contracts::domain_ids::strat_risk::SamplingSemantics;
use alfars_core::ids::InstrumentId;
use alfars_core::time::{DateRange, ResearchCutoff, Timestamp, TradingDate};
use alfars_data::{
    AdjustmentAnchor, ColumnSlice, FeedStream, FieldName, Panel, PanelCore, PanelPriceBasis,
    PanelVersion,
};
use alfars_expr::legacy::qcut::{FactorWeightMatrix, FactorWeightSubject};
use alfars_portfolio::{RebalancePlan, TargetPosition};
use std::collections::{BTreeMap, HashMap};

#[derive(Debug, Clone, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct Checkpoint {
    _private: (),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum BarComputeForm {
    MatrixScreen,
    Faithful,
    /// cr-069 (E-10): SerialMatrix T2 serial-matrix tier; dispatches to
    /// `ResearchMode::run_serial_matrix`. Closed vocabulary — variant
    /// addition via CR (executor-surface.md:180).
    SerialMatrix,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CapitalShortfallPolicy {
    Reduce,
    Skip,
    Reject,
}

#[derive(Debug, Clone, PartialEq)]
pub enum DeterminismDecl {
    Deterministic,
    Seeded { seed: u64 },
    Stochastic { seed: u64, n_runs: usize },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FutureFunctionDecl {
    Error,
    Warn,
    Off,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RegimeSegment {
    pub name: String,
    pub range: DateRange,
    pub rules: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ForwardFillPolicy {
    Fill,
    Halt,
    Explicit,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MarketPairingDecl {
    pub base_calendar: String,
    pub forward_fill: ForwardFillPolicy,
}

#[derive(Debug, Clone, PartialEq)]
pub struct UncertaintyDecl {
    pub seeds: Vec<u64>,
    pub distributions: Vec<String>,
    pub summary: String,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ResearchConfig {
    pub matching: MatchingDecl,
    pub cost: CostConfig,
    pub capital: f64,
    pub range: DateRange,
    pub sampling: SamplingSemantics,
    pub checkpoint: Option<Checkpoint>,
    pub bar_form: BarComputeForm,
}

impl ResearchConfig {
    pub fn raw() -> Self {
        Self {
            matching: MatchingDecl::default_bar(),
            cost: CostConfig::default(),
            capital: 1_000_000.0,
            range: DateRange::new(
                alfars_core::time::Date::from_days(1),
                alfars_core::time::Date::from_days(2),
            )
            .expect("constant DateRange(1..=2) is valid"), // policy: allow-expect
            sampling: SamplingSemantics::FixedPointLatest,
            checkpoint: None,
            bar_form: BarComputeForm::MatrixScreen,
        }
    }
}

pub enum MarketInput {
    Bar(FeedStream),
    Slice(ColumnSlice),
    Tick(FeedStream),
}

/// T1 matrix market input. Canonical inputs retain the data Panel and bind
/// executor roles to validated canonical fields without copying its core.
#[derive(Debug, Clone, PartialEq)]
pub struct MatrixMarketInput {
    panel: Panel,
    valuation_field: FieldName,
    execution_field: FieldName,
    participation_notional_field: FieldName,
}

impl MatrixMarketInput {
    pub fn try_from_panel(panel: Panel) -> Result<Self, ExecError> {
        if panel.dates().is_empty() || panel.instruments().is_empty() {
            return Err(ExecError::Internal(
                "MatrixMarketInput requires non-empty Panel axes".into(),
            ));
        }
        if panel.version().price_basis()
            != (PanelPriceBasis::BackwardAdjusted {
                anchor: AdjustmentAnchor::FirstValid,
            })
        {
            return Err(ExecError::Internal(
                "MatrixMarketInput requires BackwardAdjusted(FirstValid) price basis".into(),
            ));
        }
        for instrument in panel.instruments() {
            let adjustment_authorities = panel
                .version()
                .inputs()
                .iter()
                .filter(|input| {
                    input.instrument() == *instrument
                        && input
                            .fields()
                            .iter()
                            .any(|field| field.as_str() == "adj_factor")
                })
                .count();
            if adjustment_authorities != 1 {
                return Err(ExecError::Internal(format!(
                    "MatrixMarketInput instrument {:?} requires exactly one adj_factor lineage authority",
                    instrument
                )));
            }
        }
        let close = panel
            .fields()
            .iter()
            .find(|field| field.as_str() == "close")
            .cloned();
        let vwap = panel
            .fields()
            .iter()
            .find(|field| field.as_str() == "vwap")
            .cloned();
        let amount = panel
            .fields()
            .iter()
            .find(|field| field.as_str() == "amount")
            .cloned();
        if close.is_none() || vwap.is_none() || amount.is_none() || panel.fields().len() != 3 {
            return Err(ExecError::Internal(
                "MatrixMarketInput fields must be exactly close, vwap, and amount".into(),
            ));
        }
        let valuation_field = close.expect("checked above");
        let execution_field = vwap.expect("checked above");
        let participation_notional_field = amount.expect("checked above");
        validate_market_channel(&panel, &valuation_field, "close", true)?;
        validate_market_channel(&panel, &execution_field, "vwap", true)?;
        validate_market_channel(&panel, &participation_notional_field, "amount", true)?;
        Ok(Self {
            panel,
            valuation_field,
            execution_field,
            participation_notional_field,
        })
    }

    pub fn dates(&self) -> &[TradingDate] {
        self.panel.dates()
    }

    pub fn instruments(&self) -> &[InstrumentId] {
        self.panel.instruments()
    }

    pub fn close(&self) -> &[f64] {
        self.panel
            .field_values(&self.valuation_field)
            .expect("MatrixMarketInput constructor binds close")
    }

    pub fn exec_price(&self) -> &[f64] {
        self.panel
            .field_values(&self.execution_field)
            .expect("MatrixMarketInput constructor binds vwap")
    }

    pub fn participation_notional(&self) -> &[f64] {
        self.panel
            .field_values(&self.participation_notional_field)
            .expect("MatrixMarketInput constructor binds amount")
    }

    pub fn version(&self) -> &PanelVersion {
        self.panel.version()
    }

    pub fn validate_factor_input_version(
        &self,
        factor_input: &PanelVersion,
    ) -> Result<(), ExecError> {
        let market_version = self.version();
        for market_input in market_version.inputs() {
            for factor_source in factor_input.inputs() {
                if market_input.version().dataset == factor_source.version().dataset
                    && market_input.version().fingerprint != factor_source.version().fingerprint
                {
                    return Err(ExecError::Internal(format!(
                        "market/factor dataset {:?} fingerprint mismatch: {} vs {}",
                        market_input.version().dataset,
                        market_input.version().fingerprint,
                        factor_source.version().fingerprint
                    )));
                }
            }
        }
        Ok(())
    }

    pub fn canonical_roles(&self) -> (&FieldName, &FieldName, &FieldName) {
        (
            &self.valuation_field,
            &self.execution_field,
            &self.participation_notional_field,
        )
    }

    pub fn panel(&self) -> &Panel {
        &self.panel
    }
}

fn validate_market_channel(
    panel: &Panel,
    field: &FieldName,
    role: &str,
    positive: bool,
) -> Result<(), ExecError> {
    let values = panel
        .field_values(field)
        .map_err(|error| ExecError::Internal(format!("{role} field unavailable: {error}")))?;
    let missing = panel.field_missing(field).map_err(|error| {
        ExecError::Internal(format!("{role} missing plane unavailable: {error}"))
    })?;
    // cr-064 (I-47 note): NotInUniverse cells are the participation mask —
    // the instrument column is excluded from that day's legs downstream,
    // NOT a policy violation. cr-068 (E-2): missing cells of ANY reason now
    // pass construction — the load-bearing price checks moved to the T1
    // kernel's per-day per-asset point of use (freeze = trade-required ×
    // price-unavailable; a touched cell outside the freeze judgment stays
    // an explicit Err). Present (non-missing) cells keep the panel-wide
    // validity check below, so every case that errored here before cr-068
    // and is not a freeze case still errors at construction.
    for (value, reason) in values.iter().zip(missing.iter()) {
        if reason.is_some() {
            continue;
        }
        let valid = value.is_finite() && (!positive || *value > 0.0) && (positive || *value >= 0.0);
        if !valid {
            return Err(ExecError::Internal(format!(
                "MatrixMarketInput {role} contains invalid value {value}"
            )));
        }
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WeightProvenance {
    FactorInstance(String),
}

impl WeightProvenance {
    pub fn fingerprint(&self) -> &str {
        let Self::FactorInstance(fingerprint) = self;
        fingerprint
    }
}

/// T1 execution weights backed by exactly one domain-neutral PanelCore
/// channel. The owning wrapper supplies weight semantics and provenance.
#[derive(Debug, Clone, PartialEq)]
pub struct WeightMatrix {
    panel: PanelCore,
    provenance: WeightProvenance,
}

impl WeightMatrix {
    pub fn try_from_factor_instance(
        panel: PanelCore,
        fingerprint: String,
    ) -> Result<Self, ExecError> {
        Self::try_new(panel, WeightProvenance::FactorInstance(fingerprint))
    }

    fn try_new(panel: PanelCore, provenance: WeightProvenance) -> Result<Self, ExecError> {
        if panel.shape().0 != 1 || panel.dates().is_empty() || panel.instruments().is_empty() {
            return Err(ExecError::Internal(
                "WeightMatrix requires one channel and non-empty axes".into(),
            ));
        }
        if provenance.fingerprint().is_empty() {
            return Err(ExecError::Internal(
                "WeightMatrix provenance fingerprint must be non-empty".into(),
            ));
        }
        let missing = panel
            .channel_missing(0)
            .map_err(|error| ExecError::Internal(format!("WeightMatrix missing plane: {error}")))?;
        if missing.iter().any(Option::is_some) {
            return Err(ExecError::Internal(
                "WeightMatrix must not contain missing values".into(),
            ));
        }
        let values = panel
            .channel_values(0)
            .map_err(|error| ExecError::Internal(format!("WeightMatrix values: {error}")))?;
        if values.iter().any(|value| !value.is_finite()) {
            return Err(ExecError::Internal(
                "WeightMatrix values must be finite".into(),
            ));
        }
        Ok(Self { panel, provenance })
    }

    pub fn dates(&self) -> &[TradingDate] {
        self.panel.dates()
    }

    pub fn instruments(&self) -> &[InstrumentId] {
        self.panel.instruments()
    }

    pub fn weights(&self) -> &[f64] {
        self.panel
            .channel_values(0)
            .expect("WeightMatrix constructor enforces one channel")
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct LayerWeightSet {
    layers: Vec<WeightMatrix>,
    long_short: WeightMatrix,
    provenance: WeightProvenance,
}

impl LayerWeightSet {
    pub fn try_from_factor_weight_matrices(
        layers: &[FactorWeightMatrix],
        long_short: &FactorWeightMatrix,
    ) -> Result<Self, ExecError> {
        if long_short.subject != FactorWeightSubject::LongShort {
            return Err(ExecError::Internal(
                "T1 long-short input must use the LongShort subject".into(),
            ));
        }
        long_short
            .validate_integrity()
            .map_err(|error| ExecError::Internal(format!("T1 long-short carrier: {error:?}")))?;
        let factor_instance = long_short.factor_fingerprint.clone();
        let make_weight = |matrix: &FactorWeightMatrix| -> Result<WeightMatrix, ExecError> {
            matrix.validate_integrity().map_err(|error| {
                ExecError::Internal(format!("T1 factor-weight carrier: {error:?}"))
            })?;
            if matrix.dates != long_short.dates
                || matrix.instruments != long_short.instruments
                || matrix.factor_fingerprint != factor_instance
                || matrix.qcut_label_fingerprint != long_short.qcut_label_fingerprint
            {
                return Err(ExecError::Internal(
                    "T1 factor-weight family identity/axes mismatch".into(),
                ));
            }
            WeightMatrix::try_from_factor_instance(
                matrix.to_panel_core().map_err(|error| {
                    ExecError::Internal(format!("T1 factor-weight panel: {error:?}"))
                })?,
                factor_instance.clone(),
            )
        };
        let layers = layers
            .iter()
            .enumerate()
            .map(|(bin, matrix)| {
                if matrix.subject != (FactorWeightSubject::Layer { bin: bin as u32 }) {
                    return Err(ExecError::Internal(format!(
                        "T1 layer {bin} has the wrong FactorWeightSubject"
                    )));
                }
                make_weight(matrix)
            })
            .collect::<Result<Vec<_>, _>>()?;
        Self::try_new(layers, make_weight(long_short)?)
    }

    pub fn try_new(layers: Vec<WeightMatrix>, long_short: WeightMatrix) -> Result<Self, ExecError> {
        if layers.is_empty() {
            return Err(ExecError::Internal(
                "LayerWeightSet requires at least one layer".into(),
            ));
        }
        let provenance = long_short.provenance.clone();
        for (index, layer) in layers.iter().enumerate() {
            if layer.dates() != long_short.dates()
                || layer.instruments() != long_short.instruments()
            {
                return Err(ExecError::Internal(format!(
                    "LayerWeightSet layer {index} axes differ from long_short"
                )));
            }
            if layer.provenance != provenance {
                return Err(ExecError::Internal(format!(
                    "LayerWeightSet layer {index} provenance differs from family provenance"
                )));
            }
            reject_empty_weight_rows(layer, &format!("layer {index}"))?;
        }
        reject_empty_weight_rows(&long_short, "long_short")?;
        Ok(Self {
            layers,
            long_short,
            provenance,
        })
    }

    pub fn layers(&self) -> &[WeightMatrix] {
        &self.layers
    }

    pub fn long_short(&self) -> &WeightMatrix {
        &self.long_short
    }

    pub fn provenance(&self) -> &WeightProvenance {
        &self.provenance
    }
}

fn reject_empty_weight_rows(matrix: &WeightMatrix, role: &str) -> Result<(), ExecError> {
    let instruments = matrix.instruments().len();
    for (date, row) in matrix.weights().chunks_exact(instruments).enumerate() {
        if date > 0 && row.iter().all(|weight| weight.abs() < f64::EPSILON) {
            return Err(ExecError::Internal(format!(
                "empty layer/single-layer cross-section in {role} at t={date}"
            )));
        }
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq)]
pub struct DateSeries {
    dates: Vec<TradingDate>,
    values: Vec<f64>,
}

impl DateSeries {
    pub fn try_new(dates: Vec<TradingDate>, values: Vec<f64>) -> Result<Self, ExecError> {
        if dates.len() != values.len() || !dates.windows(2).all(|pair| pair[0] < pair[1]) {
            return Err(ExecError::Internal(
                "DateSeries requires aligned values and strictly increasing dates".into(),
            ));
        }
        Ok(Self { dates, values })
    }

    pub fn dates(&self) -> &[TradingDate] {
        &self.dates
    }

    pub fn values(&self) -> &[f64] {
        &self.values
    }

    pub fn len(&self) -> usize {
        self.values.len()
    }

    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }
}

/// Per-layer T1 result (cr-058 v6): `bin` = the bucket index (vec order =
/// bin ascending; bin 0 = lowest factor-value layer, algo A-01 v6).
#[derive(Debug, Clone)]
pub struct LayerResult {
    pub bin: usize,
    pub nav: DateSeries,
    pub returns: DateSeries,
    pub report: BacktestReport,
}

/// Single NAV/returns/report projection for a long-short leg (cr-058 v9):
/// proportional-return compounding, negative NAV not clamped.
#[derive(Debug, Clone)]
pub struct LegResult {
    pub nav: DateSeries,
    pub returns: DateSeries,
    pub report: BacktestReport,
}

/// Long-short family result (cr-058 v6/v9): composite net-zero series plus
/// the two strategy legs (long leg = top end, short leg = bottom end).
/// `spread` = NAV_end − capital (N-18). Legs are derived from W_ls inside
/// the executor (lab/binding never pass them); the linear decomposition
/// invariant `ret_ls[t] == ret_long_leg[t] + ret_short_leg[t]` holds
/// bitwise (golden 1e-12).
#[derive(Debug, Clone)]
pub struct LongShortResult {
    pub nav: DateSeries,
    pub returns: DateSeries,
    pub report: BacktestReport,
    pub spread: f64,
    pub long_leg: LegResult,
    pub short_leg: LegResult,
}

/// Layered + long-short T1 outcome (cr-058 v6): what `run_matrix` produces
/// for a `LayerWeightSet`.
#[derive(Debug, Clone)]
pub struct MatrixScreenOutcome {
    pub layers: Vec<LayerResult>,
    pub long_short: LongShortResult,
    pub diagnostics: Option<MatrixScreenDiagnostics>,
}

/// T1 NAV synthesis mode (executor-surface §1.7, cr-058): explicit
/// declaration, never inferred from `W`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NavMode {
    Compound,
    Additive,
}

/// T1 bilateral cost declaration (cr-058 v5): proportional rates on traded
/// notional, buy/sell separated (sell side carries the stamp-duty-shaped
/// structure). Defaults = alpha.py fee/slippage family (non-zero; a zero
/// cost screen requires ALL four rates explicitly 0).
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct T1CostDecl {
    pub buy_fee: f64,
    pub sell_fee: f64,
    pub buy_slippage: f64,
    pub sell_slippage: f64,
}

impl T1CostDecl {
    pub fn defaults() -> Self {
        Self {
            buy_fee: 0.0005,
            sell_fee: 0.0015,
            buy_slippage: 0.001,
            sell_slippage: 0.001,
        }
    }
}

/// T1 diagnostic metadata (cr-058 A-14): statistic-only, never filters or
/// alters the algorithm. Participation = |ΔW| × capital / raw amount,
/// flagged when it exceeds `participation_cap` (cr-058 v6 parameter). Each
/// hit names the matrix it came from (layer index / long-short / legs).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct DiagnosticHit {
    pub matrix: String,
    pub t: usize,
    pub participation: f64,
}

#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct MatrixScreenDiagnostics {
    #[serde(default)]
    pub violations: Vec<DiagnosticHit>,
    /// Suspension-freeze events (cr-068 E-2④/I-51), one per maximal frozen
    /// span per matrix; structured so consumers can enumerate
    /// (instrument, start, end, days) directly from the record.
    #[serde(default)]
    pub freeze_events: Vec<FreezeEvent>,
}

/// One suspension-freeze span (cr-068 E-2, algo factor-test A-06): the
/// maximal run of consecutive days on which the freeze judgment (trade
/// required × exec price unavailable) held for one instrument in one weight
/// matrix. `end = None` marks an unclosed freeze — the position stayed
/// frozen through the window end (A-06 boundary case). Resume day =
/// `end + 1` (normal trading, incl. out-of-bucket sells), so freeze and
/// resume are both recoverable from this record.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct FreezeEvent {
    pub matrix: String,
    pub instrument: InstrumentId,
    pub start: TradingDate,
    pub end: Option<TradingDate>,
    pub days: usize,
}

#[derive(Debug, Clone)]
pub struct ResearchResult {
    pub nav: Vec<(TradingDate, f64)>,
    pub returns: Vec<f64>,
    pub fills: Vec<Fill>,
    pub report: BacktestReport,
    pub checkpoint: Option<Checkpoint>,
    /// cr-058: T1 diagnostic metadata (volume participation flags).
    pub diagnostics: Option<MatrixScreenDiagnostics>,
    /// cr-069 (E-10 output carrier, cr-069-accept item 7): T2 sidecar
    /// account-level daily PnL per unit booksize — authoritative under the
    /// ΣW waiver / ε-floor (I-60). `None` for all non-T2 producers.
    pub pnl: Option<Vec<f64>>,
    /// cr-069 (E-10 output carrier): T2 double-sided daily turnover
    /// series. `None` for all non-T2 producers.
    pub turnover: Option<Vec<f64>>,
}

// cr-068: PartialEq added — diag's ScreenSection (I-20 bitwise passthrough
// lock) embeds the report inside PartialEq report structs.
pub use alfars_contracts::legacy::exec_decls::BacktestReport;

pub struct ResearchMode {
    _private: (),
}

// ---------------------------------------------------------------------------
// MatrixScreen T1 kernel (algo research-cv v6 / A-01, cr-058): two-leg
// decomposition (holding + trading) with same-period cost charging. The old
// lagged-cost kernel is retired (cost timing conflicted with A-01).
// ---------------------------------------------------------------------------

/// T1 kernel output: NAV series (length n+1, nav[0] = capital) and the daily
/// return series (length n).
pub struct T1Nav {
    pub nav: Vec<f64>,
    pub ret: Vec<f64>,
    /// cr-068 (E-2): freeze spans observed during the recurrence, in
    /// (instrument-index, day-index) coordinates; `run_matrix` maps them to
    /// the diagnostics record. Empty for kernels that never froze.
    pub freeze_events: Vec<T1FreezeEvent>,
}

/// Kernel-internal freeze span (cr-068 E-2): axis indices, mapped to
/// `FreezeEvent` (InstrumentId/TradingDate) by `run_matrix`.
/// `end = None` = frozen through the window end (unclosed).
#[derive(Debug, Clone, PartialEq)]
pub struct T1FreezeEvent {
    pub instrument: usize,
    pub start: usize,
    pub end: Option<usize>,
    pub days: usize,
}

#[allow(clippy::too_many_arguments)]
// kernel context = the full algorithm input set (weights/close/exec/cost/capital/nav_mode + slice continuation state); a struct would obscure the A-01 signature mapping
/// T1 two-leg NAV recurrence (algo research-cv A-01):
/// holding leg = W[t−1] × (close[t]/close[t−1] − 1),
/// trading leg = ΔW[t] × (close[t]/exec_price[t] − 1),
/// cost = Σ_i [ΔW⁺×(buy_fee+buy_slippage) + ΔW⁻×(sell_fee+sell_slippage)]
/// (bilateral four rates, cr-058 v5) charged in the same period.
/// `nav_mode = Compound`: nav[t+1] = nav[t] × (1 + ret[t]);
/// `nav_mode = Additive`: nav[t+1] = capital × (1 + Σ_{s≤t} ret[s]) (report
/// scale only; wealth is proportional, capital ≡ 1 convention).
pub fn t1_nav(
    weights: &[Vec<f64>],
    closes: &[Vec<f64>],
    exec_prices: &[Vec<f64>],
    cost: &T1CostDecl,
    capital: f64,
    nav_mode: NavMode,
    prev_weights: Option<&[f64]>,
    prev_closes: Option<&[f64]>,
) -> T1Nav {
    let n = weights.len();
    let n_assets = weights.first().map(|w| w.len()).unwrap_or(0);
    let mut ret = vec![0.0; n];
    let mut nav = vec![capital; n + 1];
    let mut cum_ret = 0.0;
    for t in 0..n {
        let w = &weights[t];
        let dw: Vec<f64> = if t == 0 {
            match prev_weights {
                Some(prev) => w.iter().zip(prev.iter()).map(|(a, b)| a - b).collect(),
                None => w.clone(),
            }
        } else {
            w.iter()
                .zip(weights[t - 1].iter())
                .map(|(a, b)| a - b)
                .collect()
        };
        let mut r = 0.0;
        for i in 0..n_assets {
            let holding = if t == 0 {
                prev_weights.map(|p| p[i]).unwrap_or(0.0)
            } else {
                weights[t - 1][i]
            };
            let close_ret = if t == 0 {
                match prev_closes {
                    Some(prev) => closes[t][i] / prev[i] - 1.0,
                    None => 0.0,
                }
            } else {
                closes[t][i] / closes[t - 1][i] - 1.0
            };
            // cr-064 (I-47): an absent instrument (participation-masked —
            // zero weight and zero delta) contributes nothing and touches
            // no price, even when its price cell is mask-NaN.
            if holding == 0.0 && dw[i] == 0.0 {
                continue;
            }
            r += holding * close_ret;
            r += dw[i] * (closes[t][i] / exec_prices[t][i] - 1.0);
            // Bilateral cost (cr-058 v5): buys pay buy_fee+buy_slippage,
            // sells pay sell_fee+sell_slippage, on traded notional.
            let buy_rate = cost.buy_fee + cost.buy_slippage;
            let sell_rate = cost.sell_fee + cost.sell_slippage;
            r -= dw[i].max(0.0) * buy_rate + (-dw[i]).max(0.0) * sell_rate;
        }
        ret[t] = r;
        match nav_mode {
            NavMode::Compound => nav[t + 1] = nav[t] * (1.0 + r),
            NavMode::Additive => {
                cum_ret += r;
                nav[t + 1] = capital * (1.0 + cum_ret);
            }
        }
    }
    T1Nav {
        nav,
        ret,
        freeze_events: Vec::new(),
    }
}

/// Fallible MatrixScreen kernel (cr-068 E-2/I-51): identical recurrence to
/// `t1_nav` on fully-valid panels, plus the suspension-freeze caliber
/// (algo factor-test A-06). Freeze judgment per (t, i): a trade is required
/// (target ≠ effective held weight) AND the exec price is unavailable
/// (missing/masked ⇒ NaN, non-finite, or non-positive) ⇒ ΔW := 0 — no
/// trade, no cost, and the held leg accrues 0 that day (price frozen at
/// the last valid close; nothing is fabricated). A buy-in failure (positive
/// target under the judgment) leaves the instrument at weight 0 and the
/// shortfall in cash (E-3: zero return, zero cost). On the first day with a
/// valid exec price the instrument trades to that day's normal target; the
/// resume-day holding return uses the LAST VALID close as denominator, so
/// the suspension gap is realized from real prices only. Any other
/// invalid-price form at a touched cell (held position with an invalid
/// close outside a freeze, a trade with valid exec but invalid close)
/// stays an explicit Err — fail-closed is preserved (E-2⑤).
///
/// Benchmark verdict: the full-plane single-core SIMD
/// form of this kernel was implemented, measured, and REJECTED — at
/// 4000 assets × 250 days × 10 bins (Intel Core Ultra 9 285H, single
/// thread) the plane form ran 121–171 ms vs 51 ms for this serial kernel
/// (the kernel is memory-bound: state-plane materialization traffic
/// outweighs SIMD lane gains). The serial form below is kept; the plane
/// form is preserved with the full measurement write-up as a bench-local
/// reference in `benches/executor_matrix_screen.rs`.
#[allow(clippy::too_many_arguments)]
// kernel context = the full algorithm input set (weights/close/exec/cost/capital/nav_mode + slice continuation state); a struct would obscure the A-01 signature mapping
fn t1_nav_flat(
    weights: &[f64],
    closes: &[f64],
    exec_prices: &[f64],
    n: usize,
    n_assets: usize,
    cost: &T1CostDecl,
    capital: f64,
    nav_mode: NavMode,
    prev_weights: Option<&[f64]>,
    prev_closes: Option<&[f64]>,
) -> Result<T1Nav, ExecError> {
    let mut ret = vec![0.0; n];
    let mut nav = vec![capital; n + 1];
    let mut cum_ret = 0.0;
    // Effective held weight per asset: a frozen day forces ΔW := 0, so the
    // position stays at its last achieved weight rather than the declared
    // one. Identical to the declared W[t−1] whenever nothing froze.
    let mut effective: Vec<f64> = match prev_weights {
        Some(prev) => prev.to_vec(),
        None => vec![0.0; n_assets],
    };
    // Last valid close per asset — the resume-day return denominator
    // (A-06). Equals closes[t−1] on an uninterrupted valid run, so the
    // freeze-free path is bitwise identical to the pre-cr-068 kernel.
    let mut last_close: Vec<Option<f64>> = match prev_closes {
        Some(prev) => prev
            .iter()
            .map(|value| (value.is_finite() && *value > 0.0).then_some(*value))
            .collect(),
        None => vec![None; n_assets],
    };
    let mut freeze_start: Vec<Option<usize>> = vec![None; n_assets];
    let mut freeze_events = Vec::new();
    let buy_rate = cost.buy_fee + cost.buy_slippage;
    let sell_rate = cost.sell_fee + cost.sell_slippage;
    for t in 0..n {
        let row_start = t * n_assets;
        let row_end = row_start + n_assets;
        let row = &weights[row_start..row_end];
        let mut r = 0.0;
        for i in 0..n_assets {
            let offset = row_start + i;
            let target = row[i];
            let holding = effective[i];
            let dw = target - holding;
            let exec = exec_prices[offset];
            let exec_ok = exec.is_finite() && exec > 0.0;
            if dw != 0.0 && !exec_ok {
                // Freeze judgment (A-06): ΔW := 0, no cost, held leg 0;
                // position and last valid close stay untouched. First-day
                // suspension lands here with holding == 0 (buy-in failure —
                // no position is ever opened).
                if freeze_start[i].is_none() {
                    freeze_start[i] = Some(t);
                }
                continue;
            }
            // Any non-frozen day closes an open freeze span; the span's
            // resume day is this day (end + 1).
            if let Some(start) = freeze_start[i].take() {
                freeze_events.push(T1FreezeEvent {
                    instrument: i,
                    start,
                    end: Some(t - 1),
                    days: t - start,
                });
            }
            let close = closes[offset];
            let close_ok = close.is_finite() && close > 0.0;
            if holding != 0.0 {
                // Touched by the holding leg outside the freeze judgment:
                // the valuation price must be valid (fail-closed, E-2⑤).
                if !close_ok {
                    return Err(ExecError::Internal(format!(
                        "t1 kernel: close must be finite positive when held (t={t}, i={i}, got {close})"
                    )));
                }
                // No last valid close (slice continuation without previous
                // closes): no baseline, zero contribution — the pre-cr-068
                // semantics.
                if let Some(denominator) = last_close[i] {
                    r += holding * (close / denominator - 1.0);
                }
            }
            if dw != 0.0 {
                // Trading leg: exec is valid here (the cell is not frozen);
                // the close must be valid too (fail-closed, E-2⑤).
                if !close_ok {
                    return Err(ExecError::Internal(format!(
                        "t1 kernel: close must be finite positive when traded (t={t}, i={i}, got {close})"
                    )));
                }
                r += dw * (close / exec - 1.0);
                // Bilateral cost (cr-058 v5): buys pay buy_fee+buy_slippage,
                // sells pay sell_fee+sell_slippage, on traded notional.
                r -= dw.max(0.0) * buy_rate + (-dw).max(0.0) * sell_rate;
            }
            if close_ok {
                last_close[i] = Some(close);
            }
            effective[i] = target;
        }
        ret[t] = r;
        match nav_mode {
            NavMode::Compound => nav[t + 1] = nav[t] * (1.0 + r),
            NavMode::Additive => {
                cum_ret += r;
                nav[t + 1] = capital * (1.0 + cum_ret);
            }
        }
    }
    for (i, start) in freeze_start.iter().enumerate() {
        if let Some(start) = start {
            // Frozen through the window end: unclosed event (A-06 boundary).
            freeze_events.push(T1FreezeEvent {
                instrument: i,
                start: *start,
                end: None,
                days: n - start,
            });
        }
    }
    Ok(T1Nav {
        nav,
        ret,
        freeze_events,
    })
}

/// Criterion bench hook (B12 stage 4, cr-068): exposes the MatrixScreen T1
/// kernel to `benches/executor_matrix_screen.rs` without widening the
/// algorithm surface. Not part of the public contract; no slice-continuation
/// state (bench measures the full-window kernel only).
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
// kernel context = the full algorithm input set (weights/close/exec/cost/capital/nav_mode + slice continuation state); a struct would obscure the A-01 signature mapping
pub fn t1_nav_flat_bench(
    weights: &[f64],
    closes: &[f64],
    exec_prices: &[f64],
    n: usize,
    n_assets: usize,
    cost: &T1CostDecl,
    nav_mode: NavMode,
) -> (Vec<f64>, Vec<f64>, usize) {
    let out = t1_nav_flat(
        weights,
        closes,
        exec_prices,
        n,
        n_assets,
        cost,
        1.0,
        nav_mode,
        None,
        None,
    )
    .expect("bench fixture must satisfy the kernel's fail-closed forms");
    (out.nav, out.ret, out.freeze_events.len())
}

/// BacktestReport metrics from a NAV series and the weight schedule
/// (algo research-cv v5 A-10; cr-058 v6: `dates` filled — W-3 fix, the
/// report axis is no longer empty).
pub fn compute_report(
    nav: &[f64],
    returns: &[f64],
    weights: &[Vec<f64>],
    ppy: f64,
    arithmetic_annualize: bool,
    dates: &[TradingDate],
) -> BacktestReport {
    let n = returns.len();
    if n == 0 {
        return BacktestReport {
            dates: vec![],
            annualized_return: 0.0,
            sharpe_ratio: 0.0,
            max_drawdown: 0.0,
            turnover: 0.0,
            weight_turnover: 0.0,
            win_rate: 0.0,
            calmar_ratio: 0.0,
            periods_per_year: ppy,
        };
    }
    // Annualized return dispatch by nav_mode (cr-058 A-10):
    // Compound = geometric from the NAV ratio (clamp retired; a non-positive
    // ratio is mathematically NaN and reported as such, never silently 0);
    // Additive = arithmetic mean × ppy.
    let annualized = if arithmetic_annualize {
        let mean = returns.iter().sum::<f64>() / n as f64;
        mean * ppy
    } else {
        let ratio = nav[n] / nav[0];
        ratio.powf(ppy / n as f64) - 1.0
    };
    // Sharpe: mean/std * sqrt(ppy), population variance, rf = 0.
    let mean = returns.iter().sum::<f64>() / n as f64;
    let var = returns.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n as f64;
    let sd = var.sqrt();
    let sharpe = if sd < 1e-12 {
        0.0
    } else {
        mean / sd * ppy.sqrt()
    };
    // Max drawdown: monotonic peak.
    let mut peak = nav[0];
    let mut max_dd: f64 = 0.0;
    for v in nav {
        if *v > peak {
            peak = *v;
        }
        if peak > 0.0 {
            max_dd = max_dd.max((peak - *v) / peak);
        }
    }
    // Single-sided average daily turnover: sum |dw| / 2 / n.
    let mut turn_sum = 0.0;
    for (t, w) in weights.iter().enumerate() {
        if t == 0 {
            turn_sum += w.iter().map(|x| x.abs()).sum::<f64>();
        } else {
            let prev = &weights[t - 1];
            for i in 0..w.len().min(prev.len()) {
                turn_sum += (w[i] - prev[i]).abs();
            }
        }
    }
    let turnover = turn_sum / 2.0 / n as f64;
    let wins = returns.iter().filter(|r| **r > 0.0).count();
    // `turnover` on this kernel face is the weight turnover (single-sided,
    // average daily); notional/amount-caliber turnover uses the fill path
    // of the research replay (cr-044).
    let calmar = if max_dd > 1e-12 {
        annualized / max_dd
    } else {
        0.0
    };
    BacktestReport {
        dates: dates.to_vec(),
        annualized_return: annualized,
        sharpe_ratio: sharpe,
        max_drawdown: max_dd,
        turnover,
        weight_turnover: turnover,
        win_rate: wins as f64 / n as f64,
        calmar_ratio: calmar,
        periods_per_year: ppy,
    }
}

fn compute_report_flat(
    nav: &[f64],
    returns: &[f64],
    weights: &[f64],
    n_assets: usize,
    ppy: f64,
    arithmetic_annualize: bool,
    dates: &[TradingDate],
) -> BacktestReport {
    let n = returns.len();
    if n == 0 {
        return BacktestReport {
            dates: vec![],
            annualized_return: 0.0,
            sharpe_ratio: 0.0,
            max_drawdown: 0.0,
            turnover: 0.0,
            weight_turnover: 0.0,
            win_rate: 0.0,
            calmar_ratio: 0.0,
            periods_per_year: ppy,
        };
    }
    let annualized = if arithmetic_annualize {
        let mean = returns.iter().sum::<f64>() / n as f64;
        mean * ppy
    } else {
        let ratio = nav[n] / nav[0];
        ratio.powf(ppy / n as f64) - 1.0
    };
    let mean = returns.iter().sum::<f64>() / n as f64;
    let var = returns
        .iter()
        .map(|value| (value - mean) * (value - mean))
        .sum::<f64>()
        / n as f64;
    let sd = var.sqrt();
    let sharpe = if sd < 1e-12 {
        0.0
    } else {
        mean / sd * ppy.sqrt()
    };
    let mut peak = nav[0];
    let mut max_dd: f64 = 0.0;
    for value in nav {
        if *value > peak {
            peak = *value;
        }
        if peak > 0.0 {
            max_dd = max_dd.max((peak - *value) / peak);
        }
    }
    let mut turn_sum = 0.0;
    for t in 0..n {
        let start = t * n_assets;
        for i in 0..n_assets {
            let weight = weights[start + i];
            turn_sum += if t == 0 {
                weight.abs()
            } else {
                (weight - weights[start + i - n_assets]).abs()
            };
        }
    }
    let turnover = turn_sum / 2.0 / n as f64;
    let wins = returns.iter().filter(|value| **value > 0.0).count();
    let calmar = if max_dd > 1e-12 {
        annualized / max_dd
    } else {
        0.0
    };
    BacktestReport {
        dates: dates.to_vec(),
        annualized_return: annualized,
        sharpe_ratio: sharpe,
        max_drawdown: max_dd,
        turnover,
        weight_turnover: turnover,
        win_rate: wins as f64 / n as f64,
        calmar_ratio: calmar,
        periods_per_year: ppy,
    }
}

impl ResearchMode {
    pub fn new() -> Self {
        Self { _private: () }
    }

    /// Research replay (cr-044, DEBT-045): consumes the frozen
    /// `ResearchConfig`/`MarketInput`/`RebalancePlan` and runs the shared
    /// fill/cost kernel. `MatrixScreen` produces the NAV/weight schedule
    /// with no fills; `Faithful` produces fills from the bar slice plus
    /// mark-to-market NAV. Single-instrument bar slices are the T5 scope
    /// (e2e window = 1 instrument × ~1 year); multi-instrument slices fail
    /// explicitly rather than approximate.
    pub fn run(
        &self,
        config: &ResearchConfig,
        market: &MarketInput,
        targets: &[RebalancePlan],
    ) -> Result<ResearchResult, ExecError> {
        let bars = match market {
            MarketInput::Slice(slice) => slice_bars(slice)?,
            MarketInput::Tick(stream) => tick_stream_bars(stream)?,
            MarketInput::Bar(_) => {
                return Err(ExecError::Internal(
                    "MarketInput::Bar real-venue wiring pending (DEBT-047)".into(),
                ));
            }
        };
        let rows = bars.rows;
        let closes = bars.closes;
        let returns = bars.returns;
        if rows.is_empty() || closes.len() != rows.len() || returns.len() != rows.len() {
            return Err(ExecError::InvalidTarget);
        }
        let volumes = match bars.volumes {
            Some(v) => v,
            None if matches!(config.matching.participation, ParticipationDecl::Unlimited) => {
                vec![f64::MAX; rows.len()]
            }
            None => {
                return Err(ExecError::Internal(
                    "volume column required when participation clamp is declared".into(),
                ));
            }
        };
        let mut instruments: Vec<InstrumentId> = Vec::new();
        for plan in targets {
            for t in plan.targets() {
                if !instruments.contains(t.instrument()) {
                    instruments.push(*t.instrument());
                }
            }
        }
        if instruments.len() != 1 {
            return Err(ExecError::Internal(format!(
                "T5 research replay supports one instrument per run, got {}",
                instruments.len()
            )));
        }
        let instrument = instruments[0];
        let mut by_date: BTreeMap<TradingDate, Vec<TargetPosition>> = BTreeMap::new();
        for plan in targets {
            let at = plan.targets().first().ok_or(ExecError::InvalidTarget)?.at;
            let td = at
                .trading_date_in(alfars_core::time::MarketTz::Utc)
                .map_err(|_| ExecError::InvalidTarget)?;
            by_date
                .entry(td)
                .or_default()
                .extend(plan.targets().iter().cloned());
        }
        let faithful = matches!(config.bar_form, BarComputeForm::Faithful);
        // config.range bounds the research timeline (declared window).
        let r_start = u64::from(config.range.start().days());
        let r_end = u64::from(config.range.end().days());
        let mut rows_f = Vec::with_capacity(rows.len());
        let mut closes_f = Vec::with_capacity(rows.len());
        let mut returns_f = Vec::with_capacity(rows.len());
        let mut volumes_f = Vec::with_capacity(rows.len());
        for ((d, c), (r, v)) in rows
            .iter()
            .zip(closes.iter())
            .zip(returns.iter().zip(volumes.iter()))
        {
            if d.days() >= r_start && d.days() <= r_end {
                rows_f.push(*d);
                closes_f.push(*c);
                returns_f.push(*r);
                volumes_f.push(*v);
            }
        }
        if rows_f.is_empty() {
            return Err(ExecError::InvalidTarget);
        }
        let mut account = Account::new(AccountId(0));
        account.seed_cash(config.capital);
        let mut fills = Vec::new();
        let mut nav = Vec::with_capacity(rows_f.len() + 1);
        nav.push(config.capital);
        let mut weights: Vec<Vec<f64>> = Vec::with_capacity(rows_f.len());
        let mut counter = 0usize;
        // MatrixScreen uses the declared weight schedule (lagged convention,
        // algo research-cv v5); Faithful executes fills through the shared
        // kernel and marks positions to market.
        let mut period_weights: Vec<Vec<f64>> = Vec::with_capacity(rows_f.len());
        let mut prev_weights: Vec<f64> = vec![0.0; instruments.len()];
        for (i, d) in rows_f.iter().enumerate() {
            let at = Timestamp::from_micros(d.days() * 86_400_000_000);
            let price = closes_f[i];
            let volume = volumes_f[i];
            if let Some(tgt) = by_date.get(d) {
                if faithful {
                    let bars = HashMap::from([(instrument, MarketBar { price, volume })]);
                    let report = execute_targets_against_bars(
                        &config.matching,
                        &config.cost,
                        &mut account,
                        tgt,
                        &bars,
                        at,
                        IdempotencyKey::new(format!("research-replay-{counter}")),
                    )?;
                    counter += 1;
                    fills.extend(report.fills);
                } else {
                    prev_weights = tgt.iter().map(|t| t.value).collect();
                }
            }
            if faithful {
                let snapshot = account.snapshot();
                let pos = snapshot
                    .positions
                    .net_positions
                    .iter()
                    .find(|(i, _)| *i == instrument)
                    .map(|(_, q)| *q)
                    .unwrap_or(0.0);
                let nav_now = snapshot.cash.cash + pos * price;
                nav.push(nav_now);
                weights.push(vec![if config.capital > 0.0 {
                    pos * price / config.capital
                } else {
                    0.0
                }]);
            } else {
                period_weights.push(prev_weights.clone());
            }
        }
        let checkpoint = config.checkpoint.clone();
        if !faithful {
            // MatrixScreen never produces fills (I-36); NAV from the T1
            // kernel (cr-058 A-01). Legacy BacktestRun matrix path =
            // exec_price ≡ close degeneracy (algebraic self-check; the
            // factor-level T1 entry is `run_matrix`).
            let closes_matrix: Vec<Vec<f64>> = closes_f.iter().map(|c| vec![*c]).collect();
            let kernel = t1_nav(
                &period_weights,
                &closes_matrix,
                &closes_matrix,
                &T1CostDecl::defaults(),
                config.capital,
                NavMode::Compound,
                None,
                None,
            );
            let report = compute_report(
                &kernel.nav,
                &kernel.ret,
                &period_weights,
                POINTS_PER_YEAR as f64,
                false,
                &rows_f,
            );
            let nav_series = rows_f
                .iter()
                .copied()
                .zip(kernel.nav.iter().skip(1).copied())
                .collect();
            return Ok(ResearchResult {
                nav: nav_series,
                returns: kernel.ret,
                fills: vec![],
                report,
                checkpoint,
                diagnostics: None,
                pnl: None,
                turnover: None,
            });
        }
        let returns_series: Vec<f64> = nav.windows(2).map(|w| w[1] / w[0] - 1.0).collect();
        let report = compute_report(
            &nav,
            &returns_series,
            &weights,
            POINTS_PER_YEAR as f64,
            false,
            &rows_f,
        );
        let nav_series = rows_f
            .iter()
            .copied()
            .zip(nav.iter().skip(1).copied())
            .collect();
        Ok(ResearchResult {
            nav: nav_series,
            returns: returns_series,
            fills,
            report,
            checkpoint,
            diagnostics: None,
            pnl: None,
            turnover: None,
        })
    }

    /// T1 matrix factor-level backtest (executor-surface §1.7, cr-058 v6):
    /// dense dates × instruments price matrices + a layered/long-short
    /// weight family → per-layer NAV/report + long-short NAV with legs.
    /// No fills, no account (I-36 prefilter). Empty layers / single-layer
    /// cross-sections are a construction-time Err upstream; the defensive
    /// re-check here guards the JSON direct path (station contract bypasses
    /// the binding) with the same semantics.
    #[allow(clippy::too_many_arguments)]
    // kernel context = the full T1 input set (config/market/weights/cost/nav_mode/cap); a struct would obscure the I-43 signature mapping
    pub fn run_matrix(
        &self,
        config: &ResearchConfig,
        market: &MatrixMarketInput,
        weights: &LayerWeightSet,
        cost: &T1CostDecl,
        nav_mode: NavMode,
        participation_cap: f64,
    ) -> Result<MatrixScreenOutcome, ExecError> {
        if !matches!(config.bar_form, BarComputeForm::MatrixScreen) {
            return Err(ExecError::Internal(
                "run_matrix requires config.bar_form = MatrixScreen".into(),
            ));
        }
        if !matches!(
            weights.provenance(),
            WeightProvenance::FactorInstance(fingerprint) if !fingerprint.is_empty()
        ) {
            return Err(ExecError::Internal(
                "run_matrix requires FactorInstance weight provenance".into(),
            ));
        }
        let n = market.dates().len();
        let n_assets = market.instruments().len();
        if n == 0 || n_assets == 0 {
            return Err(ExecError::Internal(
                "run_matrix: empty market axes (dates/instruments)".into(),
            ));
        }
        if weights.layers().is_empty() {
            return Err(ExecError::Internal(
                "run_matrix: LayerWeightSet must carry at least one layer".into(),
            ));
        }
        if !participation_cap.is_finite() || participation_cap <= 0.0 {
            return Err(ExecError::Internal(format!(
                "run_matrix: participation_cap must be finite positive (got {participation_cap})"
            )));
        }
        for (name, v) in [
            ("buy_fee", cost.buy_fee),
            ("sell_fee", cost.sell_fee),
            ("buy_slippage", cost.buy_slippage),
            ("sell_slippage", cost.sell_slippage),
        ] {
            if !v.is_finite() || v < 0.0 {
                return Err(ExecError::Internal(format!(
                    "run_matrix: {name} must be finite non-negative (got {v})"
                )));
            }
        }
        // cr-068 (E-1/E-2): the pre-cr-068 panel-wide close/exec positivity
        // scan is retired — masked/suspended cells (NaN) are now legal input.
        // Present-cell invalid values still fail at MatrixMarketInput
        // construction; missing-cell prices are checked by the kernel at the
        // per-day per-asset point of use (freeze judgment or explicit Err).
        if !config.capital.is_finite() || config.capital <= 0.0 {
            return Err(ExecError::Internal(
                "run_matrix: capital must be > 0".into(),
            ));
        }
        // Defensive empty-layer re-check (cr-058 v6): execution row 0 is the
        // required exact-zero upstream-lag row. Any later all-zero row still
        // means empty-layer evidence and fails closed.
        for (idx, matrix) in std::iter::once(weights.long_short())
            .chain(weights.layers().iter())
            .enumerate()
        {
            for (t, row) in matrix.weights().chunks_exact(n_assets).enumerate() {
                if t > 0 && row.iter().all(|w| w.abs() < f64::EPSILON) {
                    let which = if idx == 0 {
                        "long_short".to_string()
                    } else {
                        format!("layer {}", idx - 1)
                    };
                    return Err(ExecError::Internal(format!(
                        "run_matrix: empty layer/single-layer cross-section in {which} at t={t} \
                         (defensive check — construction-time Err semantics, cr-058 v6)"
                    )));
                }
            }
        }
        // Axis + shape checks for every matrix (order-sensitive, I-43).
        for (idx, matrix) in std::iter::once(weights.long_short())
            .chain(weights.layers().iter())
            .enumerate()
        {
            let which = if idx == 0 {
                "long_short".to_string()
            } else {
                format!("layer {}", idx - 1)
            };
            if matrix.dates() != market.dates() || matrix.instruments() != market.instruments() {
                return Err(ExecError::Internal(format!(
                    "run_matrix: {which} axes must match market axes (order-sensitive)"
                )));
            }
            if matrix.weights().len() != n * n_assets {
                return Err(ExecError::Internal(format!(
                    "run_matrix: {which} must be n_dates × n_instruments"
                )));
            }
            for (t, row) in matrix.weights().chunks_exact(n_assets).enumerate() {
                for (i, w) in row.iter().enumerate() {
                    if !w.is_finite() {
                        return Err(ExecError::Internal(format!(
                            "run_matrix: {which} W must be finite (t={t}, i={i}, got {w})"
                        )));
                    }
                }
            }
        }
        // Per-layer validation (I-44: Compound W ≥ 0 and 0 ≤ ΣW ≤ 1) and
        // long-short net-zero check (|ΣW| ≤ 1e-12 tolerance for 1/3×3 sums).
        // cr-068 (E-3): both checks bind the DECLARED weights, which freeze
        // never rewrites. The effective post-freeze row deviates from the
        // declared row by exactly the frozen ΔW, so the freeze-day forms
        // Σ(non-cash W) ≤ 1 + Σ|freeze shortfall| and
        // |ΣW_ls| ≤ Σ|freeze shortfall| hold by construction — the declared
        // exemption needs no separate check, and the shortfall earns 0 and
        // pays 0 (cash) inside the kernel.
        if matches!(nav_mode, NavMode::Compound) {
            for (idx, layer) in weights.layers().iter().enumerate() {
                for (t, row) in layer.weights().chunks_exact(n_assets).enumerate() {
                    let mut sum = 0.0;
                    for (i, w) in row.iter().enumerate() {
                        if *w < 0.0 {
                            return Err(ExecError::Internal(format!(
                                "run_matrix: Compound requires layer {idx} W ≥ 0 (t={t}, i={i}, got {w})"
                            )));
                        }
                        sum += w;
                    }
                    if !(0.0..=1.0).contains(&sum) {
                        return Err(ExecError::Internal(format!(
                            "run_matrix: Compound requires layer {idx} 0 ≤ ΣW ≤ 1 (t={t}, got {sum})"
                        )));
                    }
                }
            }
        }
        for (t, row) in weights
            .long_short()
            .weights()
            .chunks_exact(n_assets)
            .enumerate()
        {
            let sum: f64 = row.iter().sum();
            if sum.abs() > 1e-12 {
                return Err(ExecError::Internal(format!(
                    "run_matrix: long_short must be net zero (t={t}, ΣW={sum})"
                )));
            }
        }
        // Layers: each runs the existing kernel with the user nav_mode.
        // cr-068 (E-2④): freeze spans surface in the screen diagnostics,
        // tagged with the matrix they came from (same convention as the
        // participation violations below).
        let mut freeze_events = Vec::new();
        let mut collect_freezes = |tag: &str, kernel: &T1Nav| {
            freeze_events.extend(kernel.freeze_events.iter().map(|event| FreezeEvent {
                matrix: tag.to_string(),
                instrument: market.instruments()[event.instrument],
                start: market.dates()[event.start],
                end: event.end.map(|day| market.dates()[day]),
                days: event.days,
            }));
        };
        let mut layers = Vec::with_capacity(weights.layers().len());
        for (bin, layer) in weights.layers().iter().enumerate() {
            let k = t1_nav_flat(
                layer.weights(),
                market.close(),
                market.exec_price(),
                n,
                n_assets,
                cost,
                config.capital,
                nav_mode,
                None,
                None,
            )?;
            collect_freezes(&format!("layer:{bin}"), &k);
            let report = compute_report_flat(
                &k.nav,
                &k.ret,
                layer.weights(),
                n_assets,
                POINTS_PER_YEAR as f64,
                matches!(nav_mode, NavMode::Additive),
                market.dates(),
            );
            layers.push(LayerResult {
                bin,
                nav: DateSeries::try_new(
                    market.dates().to_vec(),
                    k.nav.iter().skip(1).copied().collect(),
                )?,
                returns: DateSeries::try_new(market.dates().to_vec(), k.ret)?,
                report,
            });
        }
        // Long-short family (cr-058 v6/v9): composite + two legs, all in
        // proportional-return compounding (negative NAV never clamped).
        // Legs derive inside the executor: W_ll = max(W_ls, 0),
        // W_sl = min(W_ls, 0). The linear decomposition invariant
        // ret_ls[t] == ret_ll[t] + ret_sl[t] holds bitwise (t1_nav is linear
        // in ΔW and the split cost terms are sign-disjoint).
        let w_ls = weights.long_short().weights();
        let w_ll: Vec<f64> = w_ls.iter().map(|weight| weight.max(0.0)).collect();
        let w_sl: Vec<f64> = w_ls.iter().map(|weight| weight.min(0.0)).collect();
        let k_ls = t1_nav_flat(
            w_ls,
            market.close(),
            market.exec_price(),
            n,
            n_assets,
            cost,
            config.capital,
            NavMode::Additive,
            None,
            None,
        )?;
        collect_freezes("long_short", &k_ls);
        let k_ll = t1_nav_flat(
            &w_ll,
            market.close(),
            market.exec_price(),
            n,
            n_assets,
            cost,
            config.capital,
            NavMode::Additive,
            None,
            None,
        )?;
        collect_freezes("long_leg", &k_ll);
        let k_sl = t1_nav_flat(
            &w_sl,
            market.close(),
            market.exec_price(),
            n,
            n_assets,
            cost,
            config.capital,
            NavMode::Additive,
            None,
            None,
        )?;
        collect_freezes("short_leg", &k_sl);
        let nav_series = |k: &T1Nav| -> Result<DateSeries, ExecError> {
            DateSeries::try_new(
                market.dates().to_vec(),
                k.nav.iter().skip(1).copied().collect(),
            )
        };
        let return_series = |k: &T1Nav| -> Result<DateSeries, ExecError> {
            DateSeries::try_new(market.dates().to_vec(), k.ret.clone())
        };
        let leg_report = |k: &T1Nav, w: &[f64]| -> BacktestReport {
            compute_report_flat(
                &k.nav,
                &k.ret,
                w,
                n_assets,
                POINTS_PER_YEAR as f64,
                true,
                market.dates(),
            )
        };
        let long_short = LongShortResult {
            nav: nav_series(&k_ls)?,
            returns: return_series(&k_ls)?,
            report: leg_report(&k_ls, w_ls),
            spread: k_ls.nav.last().copied().unwrap_or(config.capital) - config.capital,
            long_leg: LegResult {
                nav: nav_series(&k_ll)?,
                returns: return_series(&k_ll)?,
                report: leg_report(&k_ll, &w_ll),
            },
            short_leg: LegResult {
                nav: nav_series(&k_sl)?,
                returns: return_series(&k_sl)?,
                report: leg_report(&k_sl, &w_sl),
            },
        };
        // Diagnostic-only participation (cr-060 A-07):
        // |ΔW| × capital / raw amount. It never alters the NAV kernel.
        let amount = market.participation_notional();
        let mut violations = Vec::new();
        let mut check = |tag: &str, matrix: &[f64]| {
            let mut prev = vec![0.0f64; n_assets];
            for (t, row) in matrix.chunks_exact(n_assets).enumerate() {
                for (i, weight) in row.iter().enumerate() {
                    let dw = (weight - prev[i]).abs();
                    let offset = t * n_assets + i;
                    let participation = dw * config.capital / amount[offset];
                    if participation > participation_cap {
                        violations.push(DiagnosticHit {
                            matrix: tag.to_string(),
                            t,
                            participation,
                        });
                    }
                }
                prev.clone_from_slice(row);
            }
        };
        for (bin, layer) in weights.layers().iter().enumerate() {
            check(&format!("layer:{bin}"), layer.weights());
        }
        check("long_short", w_ls);
        check("long_leg", &w_ll);
        check("short_leg", &w_sl);
        let diagnostics = Some(MatrixScreenDiagnostics {
            violations,
            freeze_events,
        });
        Ok(MatrixScreenOutcome {
            layers,
            long_short,
            diagnostics,
        })
    }

    /// T2 SerialMatrix entry (cr-069 E-10, design spec R3;
    /// DEBT-085 implementation-finalized signature): the separate
    /// T2-shaped verb — `run_matrix` keeps its T1 caliber untouched.
    /// Stage-1 (B13 2b-1) shape: flat row-major panel roles plus an
    /// explicit date axis (the E-1 Panel carriers land with the assembly
    /// wiring), and `schedule`/`warmup_days`/`epsilon`/`sigma_w_waiver`
    /// are explicit parameters (ResearchConfig field placement is a draft — the
    /// code `ResearchConfig` carries no warmup field); cr-069a adds the
    /// R3-b carrier `same_day_execution_declared` (default semantics
    /// false — the upstream-lagged contract gates day 0; the v11
    /// exception "weights formed only from pre-open data" lifts the
    /// day-0 bar). The kernel output
    /// wraps into `ResearchResult` with `pnl`/`turnover` = `Some`
    /// (cr-069-accept item 7), NAV synthesized compound from `ret` at the
    /// report stage (I-67: no account semantics), fills empty, report via
    /// the `run_matrix` `compute_report_flat` path (A-15 single-sided /2/n
    /// weight caliber on the declared W).
    #[allow(clippy::too_many_arguments)]
    // entry context = the full E-10 input set (config + date axis + E-1 roles + cost/execution/constraints/schedule/warmup/ε + ΣW waiver + same-day declaration); a struct would obscure the E-10 signature mapping
    pub fn run_serial_matrix(
        &self,
        config: &ResearchConfig,
        dates: &[TradingDate],
        w: &[f64],
        close: &[f64],
        sizing_price: Option<&[f64]>,
        execution_price: &[f64],
        tradable_state: &[TradableState],
        n_assets: usize,
        cost: &T1CostDecl,
        execution: &OrderExecutionModel,
        trading_constraints: &TradingConstraints,
        schedule: &RebalanceSchedule,
        warmup_days: usize,
        epsilon: f64,
        sigma_w_waiver: bool,
        same_day_execution_declared: bool,
    ) -> Result<ResearchResult, ExecError> {
        if !matches!(config.bar_form, BarComputeForm::SerialMatrix) {
            return Err(ExecError::Internal(
                "run_serial_matrix requires config.bar_form = SerialMatrix".into(),
            ));
        }
        // E-3 fail-closed: the constraints declaration is a required input
        // and is consumed here — PinAndRedistribute is the single policy,
        // so the presence of the value IS the declaration (nothing to
        // dispatch; undeclared does not compile).
        let _constraints = *trading_constraints;
        let n = dates.len();
        if w.len() != n * n_assets {
            return Err(ExecError::Internal(
                "run_serial_matrix: W must be dates × n_assets".into(),
            ));
        }
        let out = serial_matrix_t2(
            w,
            close,
            sizing_price,
            execution_price,
            tradable_state,
            n,
            n_assets,
            cost,
            execution,
            schedule,
            warmup_days,
            epsilon,
            sigma_w_waiver,
            same_day_execution_declared,
        )?;
        // NAV is synthesized from returns at the report stage (I-67);
        // compound per the A-16 output clause.
        let mut nav = vec![config.capital; n + 1];
        for (t, r) in out.ret.iter().enumerate() {
            nav[t + 1] = nav[t] * (1.0 + r);
        }
        let report = compute_report_flat(
            &nav,
            &out.ret,
            w,
            n_assets,
            POINTS_PER_YEAR as f64,
            false,
            dates,
        );
        let nav_series = dates
            .iter()
            .copied()
            .zip(nav.iter().skip(1).copied())
            .collect();
        Ok(ResearchResult {
            nav: nav_series,
            returns: out.ret,
            fills: vec![],
            report,
            checkpoint: config.checkpoint.clone(),
            diagnostics: None,
            pnl: Some(out.pnl),
            turnover: Some(out.turnover),
        })
    }
}

/// Extract the bar face from a `MarketInput::Slice` (cr-044): rows, close,
/// return and optional volume columns. Missing columns are explicit errors;
/// no synthetic prices are ever generated.
/// Extracted bar face: rows, close prices, returns and optional volumes.
struct SliceBars {
    rows: Vec<TradingDate>,
    closes: Vec<f64>,
    returns: Vec<f64>,
    volumes: Option<Vec<f64>>,
}

/// Tick-stream → daily bars aggregation (cr-051 §1.7): time-bucket =
/// trading date from the print's true-UTC `at` (cr-050 rebased events
/// keep CN ticks on their trade date); prints only — quotes do not
/// contribute (declared). Prices normalize from raw ticks to CNY at this
/// single boundary (I-42); returns are close-to-close.
fn tick_stream_bars(stream: &FeedStream) -> Result<SliceBars, ExecError> {
    #[derive(Default)]
    struct DayBar {
        close: f64,
        volume: f64,
    }
    let mut days: BTreeMap<TradingDate, DayBar> = BTreeMap::new();
    while let Some(ev) = stream.pop() {
        let alfars_data::FeedEvent::Trade { tick, .. } = ev else {
            continue;
        };
        let price = tick.price / crate::matching::TICK_SCALE as f64;
        let td = tick
            .at
            .trading_date_in(alfars_core::time::MarketTz::Utc)
            .map_err(|_| ExecError::InvalidTarget)?;
        let bar = days.entry(td).or_default();
        bar.close = price;
        bar.volume += tick.volume;
    }
    if days.is_empty() {
        return Err(ExecError::InvalidTarget);
    }
    let rows: Vec<TradingDate> = days.keys().copied().collect();
    let closes: Vec<f64> = rows.iter().map(|d| days[d].close).collect();
    let mut returns = vec![0.0; rows.len()];
    for i in 1..rows.len() {
        returns[i] = closes[i] / closes[i - 1] - 1.0;
    }
    let volumes = Some(rows.iter().map(|d| days[d].volume).collect());
    Ok(SliceBars {
        rows,
        closes,
        returns,
        volumes,
    })
}

fn slice_bars(slice: &ColumnSlice) -> Result<SliceBars, ExecError> {
    if slice.rows.is_empty() {
        return Err(ExecError::InvalidTarget);
    }
    let close = slice
        .columns
        .iter()
        .find(|(name, _)| name.0 == "close" || name.0 == "1d:close")
        .ok_or_else(|| ExecError::Internal("market slice requires a close column".into()))?;
    let ret = slice
        .columns
        .iter()
        .find(|(name, _)| name.0 == "return" || name.0 == "1d:return");
    let vol = slice
        .columns
        .iter()
        .find(|(name, _)| name.0 == "volume" || name.0 == "1d:volume");
    let closes = close.1.clone();
    let returns = ret
        .map(|(_, v)| v.clone())
        .unwrap_or_else(|| vec![0.0; slice.rows.len()]);
    if closes.len() != slice.rows.len() || returns.len() != slice.rows.len() {
        return Err(ExecError::Internal(
            "close/return column length must equal rows".into(),
        ));
    }
    let volumes = vol.map(|(_, v)| v.clone());
    if let Some(v) = &volumes
        && v.len() != slice.rows.len()
    {
        return Err(ExecError::Internal(
            "volume column length must equal rows".into(),
        ));
    }
    Ok(SliceBars {
        rows: slice.rows.clone(),
        closes,
        returns,
        volumes,
    })
}

impl Default for ResearchMode {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct FoldSpec {
    pub train_start: TradingDate,
    pub train_end: TradingDate,
    pub valid_start: TradingDate,
    pub valid_end: TradingDate,
}

#[derive(Debug, Clone)]
pub struct FoldResult {
    pub spec: FoldSpec,
    pub train_sharpe: f64,
    pub valid_sharpe: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CVReport {
    _private: (),
}

#[derive(Debug, Clone, PartialEq)]
pub enum CvScheme {
    RollingWindow {
        train_years: usize,
        valid_years: usize,
        step_years: usize,
        min_train_years: usize,
    },
    ExpandingWindow {
        min_train_years: usize,
        valid_years: usize,
        step_years: usize,
    },
    SingleSplit,
}

const POINTS_PER_YEAR: usize = 252;

impl CvScheme {
    /// Fold construction: each `*_years` unit maps to 252 trading points
    /// (initial-layer convention; `periods_per_year` authority is temporal).
    pub fn folds(&self, research_dates: &[TradingDate]) -> Vec<FoldSpec> {
        let n = research_dates.len();
        match self {
            CvScheme::RollingWindow {
                train_years,
                valid_years,
                step_years,
                min_train_years,
            } => {
                let train = train_years * POINTS_PER_YEAR;
                let valid = valid_years * POINTS_PER_YEAR;
                let step = (*step_years * POINTS_PER_YEAR).max(1);
                let min_train = min_train_years * POINTS_PER_YEAR;
                let mut out = Vec::new();
                let mut start = 0usize;
                while start + train + valid <= n {
                    if train >= min_train {
                        out.push(FoldSpec {
                            train_start: research_dates[start],
                            train_end: research_dates[start + train - 1],
                            valid_start: research_dates[start + train],
                            valid_end: research_dates[start + train + valid - 1],
                        });
                    }
                    start += step;
                }
                out
            }
            CvScheme::ExpandingWindow {
                min_train_years,
                valid_years,
                step_years,
            } => {
                let valid = valid_years * POINTS_PER_YEAR;
                let step = (*step_years * POINTS_PER_YEAR).max(1);
                let min_train = min_train_years * POINTS_PER_YEAR;
                let mut out = Vec::new();
                let mut train_end = min_train;
                while train_end + valid <= n {
                    out.push(FoldSpec {
                        train_start: research_dates[0],
                        train_end: research_dates[train_end - 1],
                        valid_start: research_dates[train_end],
                        valid_end: research_dates[train_end + valid - 1],
                    });
                    train_end += step;
                }
                out
            }
            CvScheme::SingleSplit => {
                if n < 2 {
                    Vec::new()
                } else {
                    vec![FoldSpec {
                        train_start: research_dates[0],
                        train_end: research_dates[n / 2 - 1],
                        valid_start: research_dates[n / 2],
                        valid_end: research_dates[n - 1],
                    }]
                }
            }
        }
    }
}

fn cutoff_covers(cutoff: &ResearchCutoff, td: TradingDate) -> bool {
    // cr-053: day-granularity cutoff judgment has a single semantic home.
    cutoff.admits_research_date(td)
}

#[allow(dead_code)] // DEBT-040: executor contract surface pending wiring (B5)
pub fn run_cv(
    scheme: &CvScheme,
    research_dates: &[TradingDate],
    prod_dates: &[TradingDate],
    cutoff: &ResearchCutoff,
    mut eval: impl FnMut(&FoldSpec) -> Result<FoldResult, ExecError>,
) -> Result<CVReport, ExecError> {
    let folds = scheme.folds(research_dates);
    let mut results = Vec::new();
    for fold in &folds {
        // I-17: hard leakage gate before any evaluation.
        if !cutoff_covers(cutoff, fold.valid_end) {
            return Err(ExecError::CutoffViolation);
        }
        results.push(eval(fold)?);
    }
    let _ = results;
    if prod_dates.is_empty() {
        return Err(ExecError::InvalidTarget);
    }
    // Prod segment is evaluated exactly once (I-17).
    let prod_spec = FoldSpec {
        train_start: prod_dates[0],
        train_end: prod_dates[prod_dates.len() - 1],
        valid_start: prod_dates[0],
        valid_end: prod_dates[prod_dates.len() - 1],
    };
    let _ = eval(&prod_spec)?;
    Ok(CVReport { _private: () })
}

/// MatrixScreen never produces fills (I-36).
#[allow(dead_code)] // DEBT-040: executor contract surface pending wiring (B5)
pub fn screen_forms_no_fills(form: &BarComputeForm) -> bool {
    matches!(form, BarComputeForm::MatrixScreen)
}

/// Warmup dates are excluded from tradeable research points (I-31).
#[allow(dead_code)] // DEBT-040: executor contract surface pending wiring (B5)
pub fn warmup_filter(dates: &[TradingDate], warmup: Option<&DateRange>) -> Vec<TradingDate> {
    match warmup {
        None => dates.to_vec(),
        Some(range) => dates
            .iter()
            .copied()
            .filter(|d| {
                d.0 < u64::from(range.start().days()) || d.0 > u64::from(range.end().days())
            })
            .collect(),
    }
}

#[cfg(test)]
mod lane4_tests {
    use super::*;
    use crate::error::ExecError;
    use alfars_contracts::market::missing::MissingReason;
    use alfars_core::ids::{DataVersion, SchemaVersion, SourceId, StorageHandle};
    use alfars_core::time::{CalendarDay, CalendarFacts, CalendarKind, CalendarVersion};
    use alfars_core::time::{Date, Frequency, Timestamp};
    use alfars_data::{
        AssetClass, BoundCalendar, CaliberDecl, DatasetDescriptor, DatasetRegistry, DisclosureDecl,
        PanelInput, PanelInputLineage, PanelSpec, PitRule, SyncMode,
    };

    const REGRESSION_FACTOR_INSTANCE: &str = "research-regression-factor-instance-v1";

    fn test_factor_panel_weights(
        panel: &PanelCore,
        bins: usize,
        anchor: &str,
    ) -> (Vec<PanelCore>, PanelCore) {
        let (_, rows, instruments) = panel.shape();
        let values = panel.channel_values(0).expect("factor values");
        let missing = panel.channel_missing(0).expect("factor missing");
        let mut labels_per_day = Vec::with_capacity(rows);
        let mut formation = Vec::with_capacity(rows);
        for t in 0..rows {
            let start = t * instruments;
            let day: Vec<Option<f64>> = (0..instruments)
                .map(|i| missing[start + i].is_none().then_some(values[start + i]))
                .collect();
            let labels = alfars_expr::kernels::cs::cs_qcut(&day, bins)
                .unwrap_or_else(|error| panic!("{anchor}: cs_qcut failed: {error:?}"));
            let mut occupied = vec![false; bins];
            for label in labels.iter().flatten() {
                occupied[*label as usize] = true;
            }
            formation.push(occupied.iter().all(|present| *present));
            labels_per_day.push(labels);
        }
        let make_core = |flat: Vec<f64>| {
            PanelCore::try_new(
                1,
                panel.dates().to_vec(),
                panel.instruments().to_vec(),
                flat.clone(),
                vec![None::<MissingReason>; flat.len()],
            )
            .expect("weight PanelCore")
        };
        let mut layers = Vec::with_capacity(bins);
        for bin in 0..bins {
            let mut flat = Vec::with_capacity(rows * instruments);
            for (r, labels) in labels_per_day.iter().enumerate() {
                if !formation[r] {
                    flat.extend(std::iter::repeat_n(0.0, instruments));
                    continue;
                }
                let members: Vec<usize> = labels
                    .iter()
                    .enumerate()
                    .filter_map(|(i, l)| (*l == Some(bin as u64)).then_some(i))
                    .collect();
                let mut row = vec![0.0; instruments];
                let w = 1.0 / members.len() as f64;
                for idx in members {
                    row[idx] = w;
                }
                flat.extend(row);
            }
            layers.push(make_core(flat));
        }
        let top = (bins - 1) as u64;
        let mut ls_flat = Vec::with_capacity(rows * instruments);
        for (r, labels) in labels_per_day.iter().enumerate() {
            if !formation[r] {
                ls_flat.extend(std::iter::repeat_n(0.0, instruments));
                continue;
            }
            let mut row = vec![0.0; instruments];
            let top_idx: Vec<usize> = labels
                .iter()
                .enumerate()
                .filter_map(|(i, l)| (*l == Some(top)).then_some(i))
                .collect();
            let bot_idx: Vec<usize> = labels
                .iter()
                .enumerate()
                .filter_map(|(i, l)| (*l == Some(0)).then_some(i))
                .collect();
            for idx in &top_idx {
                row[*idx] = 1.0 / top_idx.len() as f64;
            }
            for idx in &bot_idx {
                row[*idx] = -1.0 / bot_idx.len() as f64;
            }
            ls_flat.extend(row);
        }
        (layers, make_core(ls_flat))
    }

    struct RealResearchFixture {
        raw_factor: Panel,
        market: MatrixMarketInput,
        weights: LayerWeightSet,
        config: ResearchConfig,
        cost: T1CostDecl,
    }

    fn real_research_fixture(anchor: &str) -> RealResearchFixture {
        let alfars_data::testkit::TushareDailyFixture {
            mut env,
            source,
            table,
            factor_table: _,
            symbols,
            window,
            calendar,
            as_of,
        } = alfars_data::testkit::tushare_daily_two_symbols_three_days(anchor);
        let master = alfars_data::Master::new(&env.archive, &env.registry);
        let pool = env.pool(&master);
        {
            let (name, dataset) = &table;
            env.feed
                .sync(
                    &pool,
                    &source,
                    dataset,
                    SyncMode::FullBaseline,
                    Some(window),
                )
                .unwrap_or_else(|error| panic!("{anchor}: sync {name:?} failed: {error:?}"));
        }
        // cr-064: one mixed market table — every fixture symbol reads it
        // through its own rows (stable ids).
        let instruments_and_datasets = symbols
            .iter()
            .map(|symbol| {
                (
                    alfars_data::storage::sources::stable_instrument_id(symbol),
                    table.1,
                )
            })
            .collect::<Vec<_>>();
        let make_inputs = |fields: &[&str]| {
            instruments_and_datasets
                .iter()
                .map(|(instrument, dataset)| {
                    PanelInput::new(
                        *dataset,
                        *instrument,
                        fields.iter().map(|field| FieldName::new(*field)).collect(),
                    )
                })
                .collect::<Vec<_>>()
        };
        let make_spec = |inputs, outputs: &[&str], price_basis| {
            PanelSpec::try_new(
                &env.registry,
                &env.symbol_ids,
                "CN".to_string(),
                inputs,
                outputs.iter().map(|field| FieldName::new(*field)).collect(),
                window,
                as_of,
                Frequency::D1,
                None,
                alfars_data::Usage::Research,
                price_basis,
            )
            .unwrap_or_else(|error| panic!("{anchor}: PanelSpec failed: {error:?}"))
        };
        let ctx = alfars_core::time::VisibilityCtx::Research(alfars_core::time::ResearchCtx::new(
            alfars_core::time::ResearchCutoff::Instant(Timestamp::from_micros(
                as_of
                    .micros()
                    .checked_add(1)
                    .expect("real fixture as_of admits a successor instant"),
            )),
            0,
        ));
        let raw_factor = pool
            .panel(
                &ctx,
                &calendar,
                &make_spec(make_inputs(&["close"]), &["close"], PanelPriceBasis::Raw),
            )
            .unwrap_or_else(|error| panic!("{anchor}: raw factor Panel failed: {error:?}"));
        let market_panel = pool
            .panel(
                &ctx,
                &calendar,
                &make_spec(
                    make_inputs(&["close", "vwap", "amount", "adj_factor"]),
                    &["close", "vwap", "amount"],
                    PanelPriceBasis::BackwardAdjusted {
                        anchor: AdjustmentAnchor::FirstValid,
                    },
                ),
            )
            .unwrap_or_else(|error| panic!("{anchor}: market Panel failed: {error:?}"));
        // Executor consumes the already-lagged FactorRun contract.  This
        // lower-owner fixture cannot depend on Lab, so it constructs that
        // input shape once before invoking the same-date qcut adapter.
        let mut lagged_factor = raw_factor.core().to_wire();
        let source_factor = lagged_factor.clone();
        let instruments = lagged_factor.instruments.len();
        lagged_factor.values.fill(None);
        lagged_factor.missing.fill(Some(MissingReason::Missing));
        for t in 1..lagged_factor.dates.len() {
            let source = (t - 1) * instruments;
            let target = t * instruments;
            lagged_factor.values[target..target + instruments]
                .clone_from_slice(&source_factor.values[source..source + instruments]);
            lagged_factor.missing[target..target + instruments]
                .clone_from_slice(&source_factor.missing[source..source + instruments]);
        }
        let lagged_factor = lagged_factor
            .try_into_core()
            .expect("FactorRun-shaped lagged factor fixture");
        let (layer_panels, ls_panel) = test_factor_panel_weights(&lagged_factor, 2, anchor);
        let fingerprint = format!("{anchor}-factor-instance");
        let layers = layer_panels
            .into_iter()
            .map(|panel| {
                WeightMatrix::try_from_factor_instance(panel, fingerprint.clone())
                    .expect("real layer weight")
            })
            .collect();
        let long_short = WeightMatrix::try_from_factor_instance(ls_panel, fingerprint)
            .expect("real long-short weight");
        let weights = LayerWeightSet::try_new(layers, long_short).expect("real weight family");
        let market = MatrixMarketInput::try_from_panel(market_panel).expect("real matrix market");
        market
            .validate_factor_input_version(raw_factor.version())
            .expect("real factor/market versions are compatible");
        RealResearchFixture {
            raw_factor,
            market,
            weights,
            config: ResearchConfig {
                bar_form: BarComputeForm::MatrixScreen,
                capital: 1_000_000.0,
                range: window,
                ..ResearchConfig::raw()
            },
            cost: T1CostDecl {
                buy_fee: 0.0,
                sell_fee: 0.0,
                buy_slippage: 0.0,
                sell_slippage: 0.0,
            },
        }
    }

    #[test]
    fn research_panel_axis_and_provenance_contract() {
        let fixture = real_research_fixture("research_panel_axis_and_provenance_contract");
        assert_eq!(fixture.market.dates(), fixture.weights.long_short().dates());
        assert_eq!(
            fixture.market.instruments(),
            fixture.weights.long_short().instruments()
        );
        assert_eq!(
            fixture.weights.provenance().fingerprint(),
            "research_panel_axis_and_provenance_contract-factor-instance"
        );
        assert!(MatrixMarketInput::try_from_panel(fixture.raw_factor.clone()).is_err());
        let foreign = WeightMatrix::try_from_factor_instance(
            fixture.weights.layers()[0].panel.clone(),
            "different-factor-instance".to_string(),
        )
        .expect("foreign weight is individually valid");
        assert!(
            LayerWeightSet::try_new(vec![foreign], fixture.weights.long_short().clone()).is_err()
        );
    }

    #[test]
    fn matrix_participation_amount_basis_real_data() {
        let fixture = real_research_fixture("matrix_participation_amount_basis_real_data");
        let outcome = ResearchMode::new()
            .run_matrix(
                &fixture.config,
                &fixture.market,
                &fixture.weights,
                &fixture.cost,
                NavMode::Compound,
                1e-12,
            )
            .expect("real matrix run");
        let hit = outcome
            .diagnostics
            .as_ref()
            .expect("diagnostics")
            .violations
            .iter()
            .find(|hit| hit.matrix == "layer:0" && hit.t == 1)
            .expect("tiny cap flags first executable layer trade after upstream lag");
        let layer = fixture.weights.layers()[0].weights();
        let instruments = fixture.market.instruments().len();
        let expected = layer
            .iter()
            .skip(instruments)
            .take(instruments)
            .zip(
                fixture
                    .market
                    .participation_notional()
                    .iter()
                    .skip(instruments),
            )
            .find_map(|(weight, amount)| {
                (weight.abs() > f64::EPSILON)
                    .then_some(weight.abs() * fixture.config.capital / amount)
            })
            .expect("layer has one member");
        assert_eq!(hit.participation.to_bits(), expected.to_bits());
        let unrestricted = ResearchMode::new()
            .run_matrix(
                &fixture.config,
                &fixture.market,
                &fixture.weights,
                &fixture.cost,
                NavMode::Compound,
                f64::MAX,
            )
            .expect("diagnostic cap does not affect run");
        for (left, right) in outcome.layers.iter().zip(&unrestricted.layers) {
            assert_eq!(left.nav.values(), right.nav.values());
            assert_eq!(left.returns.values(), right.returns.values());
        }
    }

    fn nested_rows(values: &[f64], instruments: usize) -> Vec<Vec<f64>> {
        values
            .chunks_exact(instruments)
            .map(<[f64]>::to_vec)
            .collect()
    }

    fn assert_report_bits(left: &BacktestReport, right: &BacktestReport) {
        assert_eq!(
            left.annualized_return.to_bits(),
            right.annualized_return.to_bits()
        );
        assert_eq!(left.sharpe_ratio.to_bits(), right.sharpe_ratio.to_bits());
        assert_eq!(left.max_drawdown.to_bits(), right.max_drawdown.to_bits());
        assert_eq!(left.turnover.to_bits(), right.turnover.to_bits());
        assert_eq!(
            left.weight_turnover.to_bits(),
            right.weight_turnover.to_bits()
        );
        assert_eq!(left.win_rate.to_bits(), right.win_rate.to_bits());
        assert_eq!(left.calmar_ratio.to_bits(), right.calmar_ratio.to_bits());
        assert_eq!(
            left.periods_per_year.to_bits(),
            right.periods_per_year.to_bits()
        );
    }

    fn assert_kernel_parity(
        weights: &[f64],
        market: &MatrixMarketInput,
        cost: &T1CostDecl,
        capital: f64,
        nav_mode: NavMode,
        result_nav: &DateSeries,
        result_returns: &DateSeries,
        result_report: &BacktestReport,
    ) {
        let instruments = market.instruments().len();
        let nested_weights = nested_rows(weights, instruments);
        let baseline = t1_nav(
            &nested_weights,
            &nested_rows(market.close(), instruments),
            &nested_rows(market.exec_price(), instruments),
            cost,
            capital,
            nav_mode,
            None,
            None,
        );
        assert_eq!(
            result_nav
                .values()
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            baseline
                .nav
                .iter()
                .skip(1)
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
        );
        assert_eq!(
            result_returns
                .values()
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            baseline
                .ret
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
        );
        let baseline_report = compute_report(
            &baseline.nav,
            &baseline.ret,
            &nested_weights,
            POINTS_PER_YEAR as f64,
            matches!(nav_mode, NavMode::Additive),
            market.dates(),
        );
        assert_report_bits(result_report, &baseline_report);
    }

    #[test]
    fn research_panel_migration_nav_real_data() {
        let fixture = real_research_fixture("research_panel_migration_nav_real_data");
        let outcome = ResearchMode::new()
            .run_matrix(
                &fixture.config,
                &fixture.market,
                &fixture.weights,
                &fixture.cost,
                NavMode::Compound,
                0.05,
            )
            .expect("real matrix run");
        for (layer, result) in fixture.weights.layers().iter().zip(&outcome.layers) {
            assert_kernel_parity(
                layer.weights(),
                &fixture.market,
                &fixture.cost,
                fixture.config.capital,
                NavMode::Compound,
                &result.nav,
                &result.returns,
                &result.report,
            );
        }
        let long_short = fixture.weights.long_short().weights();
        assert_kernel_parity(
            long_short,
            &fixture.market,
            &fixture.cost,
            fixture.config.capital,
            NavMode::Additive,
            &outcome.long_short.nav,
            &outcome.long_short.returns,
            &outcome.long_short.report,
        );
        let long = long_short
            .iter()
            .map(|weight| weight.max(0.0))
            .collect::<Vec<_>>();
        assert_kernel_parity(
            &long,
            &fixture.market,
            &fixture.cost,
            fixture.config.capital,
            NavMode::Additive,
            &outcome.long_short.long_leg.nav,
            &outcome.long_short.long_leg.returns,
            &outcome.long_short.long_leg.report,
        );
        let short = long_short
            .iter()
            .map(|weight| weight.min(0.0))
            .collect::<Vec<_>>();
        assert_kernel_parity(
            &short,
            &fixture.market,
            &fixture.cost,
            fixture.config.capital,
            NavMode::Additive,
            &outcome.long_short.short_leg.nav,
            &outcome.long_short.short_leg.returns,
            &outcome.long_short.short_leg.report,
        );
    }

    #[test]
    fn research_date_series_axis() {
        let fixture = real_research_fixture("research_date_series_axis");
        let outcome = ResearchMode::new()
            .run_matrix(
                &fixture.config,
                &fixture.market,
                &fixture.weights,
                &fixture.cost,
                NavMode::Compound,
                0.05,
            )
            .expect("real matrix run");
        assert_eq!(outcome.layers[0].nav.dates(), fixture.market.dates());
        assert_eq!(outcome.layers[0].returns.dates(), fixture.market.dates());
        assert!(DateSeries::try_new(fixture.market.dates().to_vec(), vec![1.0]).is_err());
        let mut duplicate = fixture.market.dates().to_vec();
        duplicate[1] = duplicate[0];
        assert!(DateSeries::try_new(duplicate, vec![1.0; fixture.market.dates().len()]).is_err());
    }

    fn dates(n: usize) -> Vec<TradingDate> {
        (0..n as u64).map(TradingDate).collect()
    }

    fn flatten(rows: Vec<Vec<f64>>) -> Vec<f64> {
        rows.into_iter().flatten().collect()
    }

    /// Canonical-panel migration of the existing hand-authored executor unit
    /// fixture. It remains an internal regression/lower-bound anchor only;
    /// v5g correctness anchors consume the real Tushare testkit fixture.
    fn try_regression_market(
        dates: &[TradingDate],
        instruments: &[InstrumentId],
        close: Vec<Vec<f64>>,
        exec_price: Vec<Vec<f64>>,
        amount: Vec<Vec<f64>>,
    ) -> Result<MatrixMarketInput, ExecError> {
        let cells = dates.len() * instruments.len();
        try_regression_market_masked(
            dates,
            instruments,
            close,
            exec_price,
            amount,
            vec![None; cells],
            vec![None; cells],
            vec![None; cells],
        )
    }

    /// cr-068: masked variant of the regression market fixture — the three
    /// missing planes are flat dates×instruments (row-major) per channel;
    /// values at missing cells must be NaN (PanelCore invariant), matching
    /// the data layer's materialization.
    #[allow(clippy::too_many_arguments)]
    fn try_regression_market_masked(
        dates: &[TradingDate],
        instruments: &[InstrumentId],
        close: Vec<Vec<f64>>,
        exec_price: Vec<Vec<f64>>,
        amount: Vec<Vec<f64>>,
        close_missing: Vec<Option<MissingReason>>,
        exec_missing: Vec<Option<MissingReason>>,
        amount_missing: Vec<Option<MissingReason>>,
    ) -> Result<MatrixMarketInput, ExecError> {
        let panel = try_regression_panel(
            dates,
            instruments,
            close,
            exec_price,
            amount,
            close_missing,
            exec_missing,
            amount_missing,
        )?;
        MatrixMarketInput::try_from_panel(panel)
    }

    #[allow(clippy::too_many_arguments)]
    fn try_regression_panel(
        dates: &[TradingDate],
        instruments: &[InstrumentId],
        close: Vec<Vec<f64>>,
        exec_price: Vec<Vec<f64>>,
        amount: Vec<Vec<f64>>,
        close_missing: Vec<Option<MissingReason>>,
        exec_missing: Vec<Option<MissingReason>>,
        amount_missing: Vec<Option<MissingReason>>,
    ) -> Result<Panel, ExecError> {
        let mut values = flatten(amount);
        values.extend(flatten(close));
        values.extend(flatten(exec_price));
        let mut missing = amount_missing;
        missing.extend(close_missing);
        missing.extend(exec_missing);
        let core = PanelCore::try_new(3, dates.to_vec(), instruments.to_vec(), values, missing)
            .map_err(|error| {
                ExecError::Internal(format!("regression market fixture: {error:?}"))
            })?;

        let output_fields = ["amount", "close", "vwap"]
            .into_iter()
            .map(FieldName::new)
            .collect::<Vec<_>>();
        let lineage_fields = ["adj_factor", "amount", "close", "vwap"]
            .into_iter()
            .map(FieldName::new)
            .collect::<Vec<_>>();
        let mut registry = DatasetRegistry::new();
        let mut lineages = Vec::with_capacity(instruments.len());
        for (offset, instrument) in instruments.iter().enumerate() {
            let dataset = registry
                .register(DatasetDescriptor {
                    name: format!("executor-regression-{}", offset + 1),
                    market: "CN".to_string(),
                    asset_class: AssetClass::Equity,
                    contract: alfars_data::testkit::tick_contract(),
                    caliber: CaliberDecl {
                        entries: Vec::new(),
                    },
                    disclosure: DisclosureDecl {
                        ready_by: "18:00".to_string(),
                        pit_rule: PitRule::EarliestKnowable,
                    },
                    frequency: Frequency::D1,
                    source: SourceId(1),
                    storage: StorageHandle::new(1),
                })
                .map_err(|error| ExecError::Internal(format!("fixture registry: {error:?}")))?;
            lineages.push(PanelInputLineage::new(
                *instrument,
                lineage_fields.clone(),
                DataVersion {
                    dataset,
                    schema: SchemaVersion { major: 1, minor: 0 },
                    fingerprint: format!("executor-regression-version-{}", offset + 1),
                    created_at: Timestamp::from_micros(1),
                    supersedes: None,
                },
            ));
        }
        let calendar_date = Date::from_civil(2024, 6, 12).expect("valid regression date");
        let session = |hour, minute| {
            Timestamp::from_civil_utc(2024, 6, 12, hour, minute, 0, 0)
                .expect("valid CN session instant")
        };
        let calendar = BoundCalendar::try_new(
            "executor-regression-calendar".to_string(),
            std::sync::Arc::new(CalendarFacts {
                kind: CalendarKind::Trading,
                version: CalendarVersion::Official,
                market: "CN".to_string(),
                days: vec![CalendarDay {
                    date: calendar_date,
                    sessions: vec![
                        (session(1, 30), session(3, 30)),
                        (session(5, 0), session(7, 0)),
                    ],
                    tags: Vec::new(),
                }],
                published_at: Timestamp::from_micros(1),
            }),
        )
        .map_err(|error| ExecError::Internal(format!("fixture calendar: {error:?}")))?;
        let version = PanelVersion::try_new(
            &registry,
            output_fields,
            lineages,
            Timestamp::from_micros(2),
            calendar.lineage().clone(),
            None,
            PanelPriceBasis::BackwardAdjusted {
                anchor: AdjustmentAnchor::FirstValid,
            },
            &core,
        )
        .map_err(|error| ExecError::Internal(format!("fixture panel version: {error:?}")))?;
        let panel = Panel::try_new(core, Vec::new(), version)
            .map_err(|error| ExecError::Internal(format!("fixture panel: {error:?}")))?;
        Ok(panel)
    }

    fn regression_market(
        dates: &[TradingDate],
        instruments: &[InstrumentId],
        close: Vec<Vec<f64>>,
        exec_price: Vec<Vec<f64>>,
        amount: Vec<Vec<f64>>,
    ) -> MatrixMarketInput {
        try_regression_market(dates, instruments, close, exec_price, amount)
            .expect("valid canonical regression market fixture")
    }

    fn try_regression_weights(
        dates: &[TradingDate],
        instruments: &[InstrumentId],
        weights: Vec<Vec<f64>>,
    ) -> Result<WeightMatrix, ExecError> {
        let values = flatten(weights);
        let core = PanelCore::try_new(
            1,
            dates.to_vec(),
            instruments.to_vec(),
            values.clone(),
            vec![None; values.len()],
        )
        .map_err(|error| ExecError::Internal(format!("regression weight fixture: {error:?}")))?;
        WeightMatrix::try_from_factor_instance(core, REGRESSION_FACTOR_INSTANCE.to_string())
    }

    fn regression_weights(
        dates: &[TradingDate],
        instruments: &[InstrumentId],
        weights: Vec<Vec<f64>>,
    ) -> WeightMatrix {
        try_regression_weights(dates, instruments, weights)
            .expect("valid canonical regression weight fixture")
    }

    fn regression_amount(dates: &[TradingDate], instruments: &[InstrumentId]) -> Vec<Vec<f64>> {
        vec![vec![1_000_000.0; instruments.len()]; dates.len()]
    }

    fn run_family(
        config: &ResearchConfig,
        market: &MatrixMarketInput,
        weights: &LayerWeightSet,
        cost: &T1CostDecl,
        nav: NavMode,
        participation_cap: f64,
    ) -> Result<MatrixScreenOutcome, ExecError> {
        ResearchMode::new().run_matrix(config, market, weights, cost, nav, participation_cap)
    }

    #[test]
    fn cv_leakage_hard_gate() {
        let d = dates(600);
        let scheme = CvScheme::RollingWindow {
            train_years: 1,
            valid_years: 1,
            step_years: 1,
            min_train_years: 1,
        };
        let cutoff = ResearchCutoff::Date(TradingDate(300));
        let mut evaluated = 0usize;
        let res = run_cv(&scheme, &d, &d, &cutoff, |_| {
            evaluated += 1;
            Ok(FoldResult {
                spec: FoldSpec {
                    train_start: TradingDate(0),
                    train_end: TradingDate(0),
                    valid_start: TradingDate(0),
                    valid_end: TradingDate(0),
                },
                train_sharpe: 0.0,
                valid_sharpe: 0.0,
            })
        });
        assert_eq!(res, Err(ExecError::CutoffViolation));
        assert_eq!(
            evaluated, 0,
            "leakage fold must be rejected before evaluation"
        );
    }

    #[test]
    fn cv_leakage_hard_gate_instant_cutoff() {
        // cr-053: an Instant cutoff must gate folds too (unit-mix fix).
        // Cutoff at day-301 00:00 admits td <= 300 only; the first rolling
        // fold already ends at day 503 -> violation before any evaluation.
        let d = dates(600);
        let scheme = CvScheme::RollingWindow {
            train_years: 1,
            valid_years: 1,
            step_years: 1,
            min_train_years: 1,
        };
        let cutoff = ResearchCutoff::at(Timestamp(301 * 86_400_000_000));
        let mut evaluated = 0usize;
        let res = run_cv(&scheme, &d, &d, &cutoff, |_| {
            evaluated += 1;
            Ok(FoldResult {
                spec: FoldSpec {
                    train_start: TradingDate(0),
                    train_end: TradingDate(0),
                    valid_start: TradingDate(0),
                    valid_end: TradingDate(0),
                },
                train_sharpe: 0.0,
                valid_sharpe: 0.0,
            })
        });
        assert_eq!(res, Err(ExecError::CutoffViolation));
        assert_eq!(
            evaluated, 0,
            "Instant-cutoff leakage fold must be rejected before evaluation"
        );
    }

    #[test]
    fn cv_prod_evaluated_once() {
        let d = dates(600);
        let scheme = CvScheme::SingleSplit;
        let cutoff = ResearchCutoff::Date(TradingDate(u64::MAX));
        let mut prod_calls = 0usize;
        run_cv(&scheme, &d, &d, &cutoff, |f| {
            if f.train_start == f.valid_start {
                prod_calls += 1;
            }
            Ok(FoldResult {
                spec: f.clone(),
                train_sharpe: 1.0,
                valid_sharpe: 1.0,
            })
        })
        .unwrap();
        assert_eq!(prod_calls, 1);
    }

    #[test]
    fn research_screen_explicit_and_not_faithful() {
        let raw = ResearchConfig::raw();
        assert_eq!(raw.bar_form, BarComputeForm::MatrixScreen);
        assert!(screen_forms_no_fills(&BarComputeForm::MatrixScreen));
        assert!(!screen_forms_no_fills(&BarComputeForm::Faithful));
    }

    #[test]
    fn research_determinism_reproducible() {
        let d = dates(600);
        let scheme = CvScheme::RollingWindow {
            train_years: 1,
            valid_years: 1,
            step_years: 1,
            min_train_years: 1,
        };
        let a = scheme.folds(&d);
        let b = scheme.folds(&d);
        assert_eq!(a, b, "same input must reproduce identical folds");
    }

    #[test]
    fn research_slice_equals_whole_bitwise() {
        // I-22 real semantics + cr-058 nav_mode split: Compound slicing
        // concatenates to the whole-run NAV bitwise; Additive wealth adds.
        let (weights, close, exec, cost) = msm_inputs();
        let whole_c = t1_nav(
            &weights,
            &close,
            &exec,
            &cost,
            1.0,
            NavMode::Compound,
            None,
            None,
        );
        let first = t1_nav(
            &weights[..2],
            &close[..2],
            &exec[..2],
            &cost,
            1.0,
            NavMode::Compound,
            None,
            None,
        );
        let second = t1_nav(
            &weights[2..],
            &close[2..],
            &exec[2..],
            &cost,
            first.nav[first.nav.len() - 1],
            NavMode::Compound,
            Some(&weights[1]),
            Some(&close[1]),
        );
        let joined: Vec<f64> = first.nav[..first.nav.len() - 1]
            .iter()
            .chain(second.nav.iter())
            .copied()
            .collect();
        assert_eq!(
            joined, whole_c.nav,
            "sliced Compound NAV series equals the whole series bitwise"
        );
        // Additive (A-05): wealth is proportional (capital ≡ 1 convention);
        // slice continuation adds local wealth to the previous slice's
        // proportional end state. Compare in proportional units.
        let whole_a = t1_nav(
            &weights,
            &close,
            &exec,
            &cost,
            10.0,
            NavMode::Additive,
            None,
            None,
        );
        let first_a = t1_nav(
            &weights[..2],
            &close[..2],
            &exec[..2],
            &cost,
            10.0,
            NavMode::Additive,
            None,
            None,
        );
        let second_a = t1_nav(
            &weights[2..],
            &close[2..],
            &exec[2..],
            &cost,
            1.0,
            NavMode::Additive,
            Some(&weights[1]),
            Some(&close[1]),
        );
        let first_prop: Vec<f64> = first_a.nav.iter().map(|v| v / 10.0).collect();
        let second_prop: Vec<f64> = second_a.nav.iter().copied().collect();
        let shift = first_prop[first_prop.len() - 1] - 1.0;
        let second_adj: Vec<f64> = second_prop.iter().map(|v| v + shift).collect();
        let joined_prop: Vec<f64> = first_prop[..first_prop.len() - 1]
            .iter()
            .chain(second_adj.iter())
            .copied()
            .collect();
        let whole_prop: Vec<f64> = whole_a.nav.iter().map(|v| v / 10.0).collect();
        // Float reassociation: Additive continuation is value-equal within
        // 1e-12 (I-22 bitwise promise holds for the Compound NAV multiply
        // path above; Additive wealth adds in proportional units).
        assert_eq!(joined_prop.len(), whole_prop.len());
        for (a, b) in joined_prop.iter().zip(whole_prop.iter()) {
            assert!(
                (a - b).abs() < 1e-12,
                "sliced Additive wealth equals the whole series: {a} vs {b}"
            );
        }
    }

    #[test]
    fn research_slice_equals_whole_bitwise_matrix() {
        // Dedicated MatrixScreen slicing case (cr-l4-019 golden 3 + cr-058):
        // contiguous non-overlapping date blocks with a cross-boundary
        // weight read (W[a-1] from the global input).
        let (weights, close, exec, cost) = msm_inputs();
        let whole = t1_nav(
            &weights,
            &close,
            &exec,
            &cost,
            100.0,
            NavMode::Compound,
            None,
            None,
        );
        let a = t1_nav(
            &weights[..1],
            &close[..1],
            &exec[..1],
            &cost,
            100.0,
            NavMode::Compound,
            None,
            None,
        );
        let b = t1_nav(
            &weights[1..],
            &close[1..],
            &exec[1..],
            &cost,
            a.nav[1],
            NavMode::Compound,
            Some(&weights[0]),
            Some(&close[0]),
        );
        assert_eq!(a.nav[0], 100.0);
        assert_eq!(b.nav[0], a.nav[1]);
        assert_eq!(
            b.nav[1], whole.nav[2],
            "cross-boundary delta reads W[a-1] globally"
        );
        assert_eq!(b.nav[2], whole.nav[3]);
    }

    fn msm_inputs() -> (Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<Vec<f64>>, T1CostDecl) {
        // 2 assets × 4 days: weights / close / exec (vwap) / bilateral cost
        // decl (buy_fee 0.001, sell_fee 0.0015, slippage 0).
        let weights = vec![
            vec![0.5, 0.5],
            vec![0.4, 0.6],
            vec![0.6, 0.4],
            vec![0.5, 0.5],
        ];
        let close = vec![
            vec![10.0, 20.0],
            vec![10.2, 19.8],
            vec![10.1, 20.4],
            vec![10.4, 20.0],
        ];
        let exec = vec![
            vec![10.1, 20.1],
            vec![10.15, 19.85],
            vec![10.05, 20.2],
            vec![10.3, 20.1],
        ];
        let cost = T1CostDecl {
            buy_fee: 0.001,
            sell_fee: 0.0015,
            buy_slippage: 0.0,
            sell_slippage: 0.0,
        };
        (weights, close, exec, cost)
    }

    #[test]
    fn research_matrix_screen_t1_two_leg_formula() {
        // Hand-checked two-leg formula (cr-058 I-43): holding leg from
        // W[t-1] × close-to-close; trading leg from ΔW × close/exec - 1;
        // cost charged in the same period.
        let (weights, close, exec, cost) = msm_inputs();
        let k = t1_nav(
            &weights,
            &close,
            &exec,
            &cost,
            1.0,
            NavMode::Compound,
            None,
            None,
        );
        // t=0: holding = 0; trading = 0.5*(10.2/10.1-1) + 0.5*(19.8/20.1-1);
        // cost = (0.5+0.5)*0.001.
        let t0 = 0.5 * (10.0 / 10.1 - 1.0) + 0.5 * (20.0 / 20.1 - 1.0) - 0.001;
        assert!((k.ret[0] - t0).abs() < 1e-9, "t0 ret {}", k.ret[0]);
        // t=1: holding = [0.5,0.5]; dw = [-0.1, 0.1].
        let holding1 = 0.5 * (10.2 / 10.0 - 1.0) + 0.5 * (19.8 / 20.0 - 1.0);
        let trading1 = -0.1 * (10.2 / 10.15 - 1.0) + 0.1 * (19.8 / 19.85 - 1.0);
        // Bilateral cost: sell 0.1×(0.0015) + buy 0.1×(0.001) = 0.00025.
        let t1 = holding1 + trading1 - 0.00025;
        assert!((k.ret[1] - t1).abs() < 1e-9, "t1 ret {}", k.ret[1]);
        assert!((k.nav[1] - (1.0 + t0)).abs() < 1e-12);
        assert!((k.nav[2] - (1.0 + t0) * (1.0 + t1)).abs() < 1e-12);
        // exec ≠ close on day 0 → trading leg nonzero (vwap standard path).
        assert!(k.ret[0].abs() > 1e-12);
    }

    #[test]
    fn research_matrix_screen_cost_same_period() {
        // Cost must be charged in the trade period (cr-058 I-43): the old
        // kernel lagged the previous rebalance cost by one period.
        let (weights, close, _exec, cost) = msm_inputs();
        // Degenerate exec ≡ close: trading leg is zero, ret = holding - cost.
        let k = t1_nav(
            &weights,
            &close,
            &close,
            &cost,
            1.0,
            NavMode::Compound,
            None,
            None,
        );
        let holding1 = 0.5 * (10.2 / 10.0 - 1.0) + 0.5 * (19.8 / 20.0 - 1.0);
        // Bilateral cost: sell 0.1×0.0015 + buy 0.1×0.001 = 0.00025.
        let expected1 = holding1 - 0.00025;
        assert!(
            (k.ret[1] - expected1).abs() < 1e-12,
            "cost charged in trade period, got {} want {}",
            k.ret[1],
            expected1
        );
        let holding2 = 0.4 * (10.1 / 10.2 - 1.0) + 0.6 * (20.4 / 19.8 - 1.0);
        // Bilateral cost: sell 0.2×0.0015 + buy 0.2×0.001 = 0.0005.
        let expected2 = holding2 - 0.0005;
        assert!((k.ret[2] - expected2).abs() < 1e-12, "period-2 cost timing");
    }

    #[test]
    fn research_matrix_screen_cost_bilateral_sides() {
        // cr-058 v5: buys pay buy_fee+buy_slippage, sells pay
        // sell_fee+sell_slippage, on traded notional; the sell-heavy side
        // (stamp-duty-shaped) is more expensive at the same gross.
        let weights = vec![vec![0.2, -0.3]];
        let close = vec![vec![10.0, 20.0]];
        let cost = T1CostDecl {
            buy_fee: 0.0005,
            sell_fee: 0.0015,
            buy_slippage: 0.001,
            sell_slippage: 0.001,
        };
        let k = t1_nav(
            &weights,
            &close,
            &close,
            &cost,
            1.0,
            NavMode::Compound,
            None,
            None,
        );
        // exec=close → trading leg 0; cost = 0.2×0.0015 + 0.3×0.0025.
        assert!(
            (k.ret[0] + 0.00105).abs() < 1e-12,
            "bilateral cost {}, want -0.00105",
            k.ret[0]
        );
        // Same gross (0.5) all-buy costs 0.00075 < 0.00105 (asymmetry).
        let all_buy = vec![vec![0.5, 0.0]];
        let kb = t1_nav(
            &all_buy,
            &close,
            &close,
            &cost,
            1.0,
            NavMode::Compound,
            None,
            None,
        );
        assert!((kb.ret[0] + 0.00075).abs() < 1e-12);
        assert!(kb.ret[0] > k.ret[0], "sell-heavy side costs more");
        // All-zero rates = explicit zero-cost degeneracy.
        let zero = T1CostDecl {
            buy_fee: 0.0,
            sell_fee: 0.0,
            buy_slippage: 0.0,
            sell_slippage: 0.0,
        };
        let kz = t1_nav(
            &weights,
            &close,
            &close,
            &zero,
            1.0,
            NavMode::Compound,
            None,
            None,
        );
        assert!(kz.ret[0].abs() < 1e-12);
    }

    #[test]
    fn research_matrix_screen_price_basis_research() {
        // cr-058 I-43 price basis: cross-day holding leg is basis-sensitive
        // (raw close has a fake ex-dividend drop); same-day close/exec ratio
        // is basis-invariant. Fully adjusted series must remove the fake drop.
        let weights = vec![vec![1.0], vec![1.0], vec![1.0]];
        let raw = vec![vec![10.0], vec![9.0], vec![9.2]];
        let adjusted = vec![vec![10.0], vec![10.0], vec![10.2]];
        let cost = T1CostDecl {
            buy_fee: 0.0,
            sell_fee: 0.0,
            buy_slippage: 0.0,
            sell_slippage: 0.0,
        };
        let k_raw = t1_nav(
            &weights,
            &raw,
            &raw,
            &cost,
            1.0,
            NavMode::Compound,
            None,
            None,
        );
        let k_adj = t1_nav(
            &weights,
            &adjusted,
            &adjusted,
            &cost,
            1.0,
            NavMode::Compound,
            None,
            None,
        );
        assert!(
            (k_raw.ret[1] + 0.1).abs() < 1e-12,
            "raw close has a fake ex-day drop"
        );
        assert!(
            k_adj.ret[1].abs() < 1e-12,
            "adjusted close removes the fake drop"
        );
        // Same-day ratio invariance: scale day-1 close and exec by the same
        // factor → trading leg unchanged (basis-invariant), while the
        // cross-day holding leg changes (basis matters).
        let w2 = vec![vec![1.0], vec![0.5], vec![0.5]];
        let base_close = vec![vec![10.0], vec![18.0], vec![9.2]];
        let base_exec = vec![vec![10.0], vec![18.2], vec![9.2]];
        let scaled_close = vec![vec![10.0], vec![36.0], vec![9.2]];
        let scaled_exec = vec![vec![10.0], vec![36.4], vec![9.2]];
        let k_base = t1_nav(
            &w2,
            &base_close,
            &base_exec,
            &cost,
            1.0,
            NavMode::Compound,
            None,
            None,
        );
        let k_scaled = t1_nav(
            &w2,
            &scaled_close,
            &scaled_exec,
            &cost,
            1.0,
            NavMode::Compound,
            None,
            None,
        );
        let trading_base = k_base.ret[1] - (18.0 / 10.0 - 1.0);
        let trading_scaled = k_scaled.ret[1] - (36.0 / 10.0 - 1.0);
        assert!(
            (trading_base - trading_scaled).abs() < 1e-12,
            "same-day ratio cancels the basis factor"
        );
        assert!(
            (trading_base - (-0.5) * (18.0 / 18.2 - 1.0)).abs() < 1e-12,
            "trading leg = ΔW × (close/exec − 1)"
        );
    }

    #[test]
    fn research_matrix_screen_nav_mode_validation() {
        // cr-058 I-44: Compound assembly requires W ≥ 0 and 0 ≤ ΣW ≤ 1;
        // Additive accepts net-zero/biased long-short and never clamps.
        let (weights, close, exec, cost) = msm_inputs();
        let dates: Vec<TradingDate> = (1..=4).map(TradingDate::from_days).collect();
        let instruments = vec![InstrumentId::new(1), InstrumentId::new(2)];
        let market = regression_market(
            &dates,
            &instruments,
            close.clone(),
            exec.clone(),
            regression_amount(&dates, &instruments),
        );
        let config = ResearchConfig {
            bar_form: BarComputeForm::MatrixScreen,
            ..ResearchConfig::raw()
        };
        let wm = |w: Vec<Vec<f64>>| regression_weights(&dates, &instruments, w);
        let long_short = || wm(vec![vec![0.5, -0.5]; dates.len()]);
        // Valid Compound (ΣW = 1 per day).
        let valid = LayerWeightSet::try_new(vec![wm(weights.clone())], long_short()).unwrap();
        run_family(&config, &market, &valid, &cost, NavMode::Compound, 0.05)
            .expect("valid compound");
        // Negative weight rejected.
        let mut neg = weights.clone();
        neg[0][0] = -0.1;
        let negative = LayerWeightSet::try_new(vec![wm(neg)], long_short()).unwrap();
        assert!(run_family(&config, &market, &negative, &cost, NavMode::Compound, 0.05).is_err());
        // ΣW > 1 rejected.
        let mut lev = weights.clone();
        lev[0] = vec![0.8, 0.8];
        let leveraged = LayerWeightSet::try_new(vec![wm(lev)], long_short()).unwrap();
        assert!(run_family(&config, &market, &leveraged, &cost, NavMode::Compound, 0.05).is_err());
        // Additive accepts net-zero long-short and compounds additively.
        let ls = vec![
            vec![1.0, -1.0],
            vec![1.0, -1.0],
            vec![1.0, -1.0],
            vec![1.0, -1.0],
        ];
        let ls_market = regression_market(
            &dates,
            &instruments,
            close.clone(),
            close.clone(),
            regression_amount(&dates, &instruments),
        );
        let additive = LayerWeightSet::try_new(vec![wm(weights)], wm(ls)).unwrap();
        let k = run_family(
            &config,
            &ls_market,
            &additive,
            &cost,
            NavMode::Additive,
            0.05,
        )
        .expect("additive long-short");
        let mut cum = 0.0;
        for (t, r) in k.long_short.returns.values().iter().enumerate() {
            cum += r;
            assert!(
                (k.long_short.nav.values()[t] - config.capital * (1.0 + cum)).abs() < 1e-12,
                "additive nav = capital × (1 + Σret)"
            );
        }
    }

    #[test]
    fn research_matrix_screen_exec_price_standard() {
        // cr-058 I-45/A-13: vwap ≠ close exercises the trading leg (standard
        // ingestion caliber); exec ≡ close is the zero-dependency degeneracy
        // (algebraic self-check, not a correctness anchor).
        let (weights, close, exec, cost) = msm_inputs();
        let dates: Vec<TradingDate> = (1..=4).map(TradingDate::from_days).collect();
        let instruments = vec![InstrumentId::new(1), InstrumentId::new(2)];
        let config = ResearchConfig {
            bar_form: BarComputeForm::MatrixScreen,
            ..ResearchConfig::raw()
        };
        let market_vwap = regression_market(
            &dates,
            &instruments,
            close.clone(),
            exec.clone(),
            regression_amount(&dates, &instruments),
        );
        let family = LayerWeightSet::try_new(
            vec![regression_weights(&dates, &instruments, weights.clone())],
            regression_weights(&dates, &instruments, vec![vec![0.5, -0.5]; dates.len()]),
        )
        .unwrap();
        let r_vwap = run_family(
            &config,
            &market_vwap,
            &family,
            &cost,
            NavMode::Compound,
            0.05,
        )
        .expect("vwap run");
        let market_close = regression_market(
            &dates,
            &instruments,
            close.clone(),
            close,
            regression_amount(&dates, &instruments),
        );
        let r_close = run_family(
            &config,
            &market_close,
            &family,
            &cost,
            NavMode::Compound,
            0.05,
        )
        .expect("degenerate run");
        let t0 = 0.5 * (10.0 / 10.1 - 1.0) + 0.5 * (20.0 / 20.1 - 1.0) - 0.001;
        assert!(
            (r_vwap.layers[0].returns.values()[0] - t0).abs() < 1e-9,
            "vwap trading leg exercised"
        );
        assert!(
            (r_close.layers[0].returns.values()[0].abs() - 0.001).abs() < 1e-12,
            "exec=close degeneracy: trading leg zero, cost only"
        );
        // bar_form must be MatrixScreen.
        let bad = ResearchConfig {
            bar_form: BarComputeForm::Faithful,
            ..ResearchConfig::raw()
        };
        assert!(run_family(&bad, &market_vwap, &family, &cost, NavMode::Compound, 0.05).is_err());
    }

    fn screen_config() -> ResearchConfig {
        ResearchConfig {
            bar_form: BarComputeForm::MatrixScreen,
            capital: 1.0,
            ..ResearchConfig::raw()
        }
    }

    fn zero_cost() -> T1CostDecl {
        T1CostDecl {
            buy_fee: 0.0,
            sell_fee: 0.0,
            buy_slippage: 0.0,
            sell_slippage: 0.0,
        }
    }

    #[test]
    fn research_matrix_screen_layers_equity() {
        // cr-058 v6: per-layer equal-weight NAV hand-check. 3 dates × 2
        // assets, bins = 2 → layer0 = asset 1 (low value), layer1 = asset 2.
        let dates: Vec<TradingDate> = (1..=3).map(TradingDate::from_days).collect();
        let instruments = vec![InstrumentId::new(1), InstrumentId::new(2)];
        let close = vec![vec![10.0, 20.0], vec![10.1, 19.9], vec![10.2, 20.0]];
        let market = regression_market(
            &dates,
            &instruments,
            close.clone(),
            close,
            regression_amount(&dates, &instruments),
        );
        let layers = vec![
            regression_weights(&dates, &instruments, vec![vec![1.0, 0.0]; 3]),
            regression_weights(&dates, &instruments, vec![vec![0.0, 1.0]; 3]),
        ];
        let ls = regression_weights(&dates, &instruments, vec![vec![0.5, -0.5]; 3]);
        let family = LayerWeightSet::try_new(layers, ls).expect("valid canonical weight family");
        let out = run_family(
            &screen_config(),
            &market,
            &family,
            &zero_cost(),
            NavMode::Compound,
            0.05,
        )
        .expect("layered run");
        assert_eq!(out.layers.len(), 2);
        // layer0 = asset1: ret = [0, 10.1/10−1, 10.2/10.1−1].
        assert!((out.layers[0].returns.values()[0]).abs() < 1e-12);
        assert!((out.layers[0].returns.values()[1] - (10.1 / 10.0 - 1.0)).abs() < 1e-12);
        assert!((out.layers[0].returns.values()[2] - (10.2 / 10.1 - 1.0)).abs() < 1e-12);
        // layer1 = asset2.
        assert!((out.layers[1].returns.values()[1] - (19.9 / 20.0 - 1.0)).abs() < 1e-12);
        assert!((out.layers[1].returns.values()[2] - (20.0 / 19.9 - 1.0)).abs() < 1e-12);
        // Per-layer report dates are filled (W-3 fix).
        assert_eq!(out.layers[0].report.dates.len(), 3);
    }

    #[test]
    fn research_matrix_screen_long_short_net_zero() {
        // cr-058 v6: net-zero long-short, proportional-return compounding,
        // negative NAV never clamped. Crash day makes ret ≤ −1.
        let dates: Vec<TradingDate> = (1..=2).map(TradingDate::from_days).collect();
        let instruments = vec![InstrumentId::new(1), InstrumentId::new(2)];
        let close = vec![vec![10.0, 20.0], vec![0.5, 20.0]];
        let market = regression_market(
            &dates,
            &instruments,
            close.clone(),
            close,
            regression_amount(&dates, &instruments),
        );
        let layers = vec![regression_weights(
            &dates,
            &instruments,
            vec![vec![0.5, 0.5]; 2],
        )];
        let ls = regression_weights(&dates, &instruments, vec![vec![1.5, -1.5]; 2]);
        let family = LayerWeightSet::try_new(layers, ls).expect("valid canonical weight family");
        let out = run_family(
            &screen_config(),
            &market,
            &family,
            &zero_cost(),
            NavMode::Additive,
            0.05,
        )
        .expect("long-short run");
        let k = &out.long_short;
        // Day1 ret = 1.5×(0.5/10−1) + (−1.5)×(20/20−1) = −1.425.
        assert!((k.returns.values()[1] + 1.425).abs() < 1e-12);
        assert!(
            k.nav.values()[1] < 0.0,
            "proportional NAV is not clamped (got {})",
            k.nav.values()[1]
        );
        assert!(
            (k.spread - (k.nav.values()[1] - 1.0)).abs() < 1e-12,
            "spread = NAV_end − capital"
        );
    }

    #[test]
    fn research_matrix_screen_empty_layer_err() {
        // cr-058 v6 defensive re-check: an all-zero layer row (empty layer
        // evidence via the JSON direct path) is an explicit Err naming the
        // matrix and date.
        let dates: Vec<TradingDate> = (1..=2).map(TradingDate::from_days).collect();
        let instruments = vec![InstrumentId::new(1), InstrumentId::new(2)];
        let close = vec![vec![10.0, 20.0], vec![10.1, 20.1]];
        let market = regression_market(
            &dates,
            &instruments,
            close.clone(),
            close,
            regression_amount(&dates, &instruments),
        );
        let bad_layer = regression_weights(&dates, &instruments, vec![vec![0.0, 0.0]; 2]);
        let ls = regression_weights(&dates, &instruments, vec![vec![0.5, -0.5]; 2]);
        let err = LayerWeightSet::try_new(vec![bad_layer], ls)
            .and_then(|family| {
                run_family(
                    &screen_config(),
                    &market,
                    &family,
                    &zero_cost(),
                    NavMode::Compound,
                    0.05,
                )
            })
            .unwrap_err();
        assert!(format!("{err:?}").contains("empty layer"), "got {err:?}");
    }

    #[test]
    fn research_matrix_screen_accepts_exact_zero_upstream_lag_row() {
        let dates: Vec<TradingDate> = (1..=2).map(TradingDate::from_days).collect();
        let instruments = vec![InstrumentId::new(1), InstrumentId::new(2)];
        let close = vec![vec![10.0, 20.0], vec![10.1, 20.1]];
        let market = regression_market(
            &dates,
            &instruments,
            close.clone(),
            close,
            regression_amount(&dates, &instruments),
        );
        let low = regression_weights(&dates, &instruments, vec![vec![0.0, 0.0], vec![1.0, 0.0]]);
        let high = regression_weights(&dates, &instruments, vec![vec![0.0, 0.0], vec![0.0, 1.0]]);
        let long_short =
            regression_weights(&dates, &instruments, vec![vec![0.0, 0.0], vec![-1.0, 1.0]]);
        let family = LayerWeightSet::try_new(vec![low, high], long_short).unwrap();
        let outcome = run_family(
            &screen_config(),
            &market,
            &family,
            &zero_cost(),
            NavMode::Compound,
            0.05,
        )
        .expect("row 0 is the declared one-session no-execution row");
        assert_eq!(outcome.layers[0].returns.values()[0].to_bits(), 0);
        assert_eq!(outcome.layers[1].returns.values()[0].to_bits(), 0);
        assert_eq!(outcome.long_short.returns.values()[0].to_bits(), 0);
    }

    #[test]
    fn research_matrix_screen_single_layer_err() {
        // cr-058 v6: top==bottom single-layer cross-section — long_short
        // matrix is all-zero → explicit Err (defensive re-check).
        let dates: Vec<TradingDate> = (1..=2).map(TradingDate::from_days).collect();
        let instruments = vec![InstrumentId::new(1), InstrumentId::new(2)];
        let close = vec![vec![10.0, 20.0], vec![10.1, 20.1]];
        let market = regression_market(
            &dates,
            &instruments,
            close.clone(),
            close,
            regression_amount(&dates, &instruments),
        );
        let layers = vec![regression_weights(
            &dates,
            &instruments,
            vec![vec![0.5, 0.5]; 2],
        )];
        let ls = regression_weights(&dates, &instruments, vec![vec![0.0, 0.0]; 2]);
        assert!(
            LayerWeightSet::try_new(layers, ls)
                .and_then(|family| {
                    run_family(
                        &screen_config(),
                        &market,
                        &family,
                        &zero_cost(),
                        NavMode::Compound,
                        0.05,
                    )
                })
                .is_err()
        );
    }

    #[test]
    fn research_matrix_screen_cap_diagnostic_only() {
        // cr-058 v6: participation_cap changes the diagnostics only — NAV
        // and returns stay bitwise identical.
        let (weights, close, exec, cost) = msm_inputs();
        let dates: Vec<TradingDate> = (1..=4).map(TradingDate::from_days).collect();
        let instruments = vec![InstrumentId::new(1), InstrumentId::new(2)];
        let mut amount = regression_amount(&dates, &instruments);
        amount[1][0] = 0.1;
        amount[1][1] = 0.1;
        let market = regression_market(&dates, &instruments, close, exec, amount);
        let layers = vec![regression_weights(&dates, &instruments, weights.clone())];
        let ls = regression_weights(&dates, &instruments, vec![vec![0.5, -0.5]; 4]);
        let family = LayerWeightSet::try_new(layers, ls).expect("valid canonical weight family");
        let tight = run_family(
            &screen_config(),
            &market,
            &family,
            &cost,
            NavMode::Compound,
            0.01,
        )
        .expect("tight cap");
        let loose = run_family(
            &screen_config(),
            &market,
            &family,
            &cost,
            NavMode::Compound,
            1.0,
        )
        .expect("loose cap");
        assert_eq!(tight.long_short.nav, loose.long_short.nav);
        assert_eq!(tight.long_short.returns, loose.long_short.returns);
        let d_tight = tight.diagnostics.as_ref().expect("tight diagnostics");
        let d_loose = loose.diagnostics.as_ref().expect("loose diagnostics");
        assert!(d_tight.violations.len() > d_loose.violations.len());
    }

    #[test]
    fn research_matrix_screen_long_short_leg_decomposition() {
        // cr-058 v9: ret_ls[t] == ret_long_leg[t] + ret_short_leg[t] bitwise
        // (linear decomposition invariant), incl. a sign-flipping rebalance
        // day; legs run proportional-return compounding.
        let dates: Vec<TradingDate> = (1..=4).map(TradingDate::from_days).collect();
        let instruments = vec![InstrumentId::new(1), InstrumentId::new(2)];
        let close = vec![
            vec![10.0, 20.0],
            vec![10.2, 19.8],
            vec![10.1, 20.4],
            vec![10.4, 20.0],
        ];
        let market = regression_market(
            &dates,
            &instruments,
            close.clone(),
            close,
            regression_amount(&dates, &instruments),
        );
        let layers = vec![regression_weights(
            &dates,
            &instruments,
            vec![vec![0.5, 0.5]; 4],
        )];
        // Flip the long side day 2 → day 3 to exercise both ΔW signs.
        let ls_w = vec![
            vec![0.5, -0.5],
            vec![0.5, -0.5],
            vec![-0.5, 0.5],
            vec![-0.5, 0.5],
        ];
        let ls = regression_weights(&dates, &instruments, ls_w);
        let family = LayerWeightSet::try_new(layers, ls).expect("valid canonical weight family");
        let out = run_family(
            &screen_config(),
            &market,
            &family,
            &zero_cost(),
            NavMode::Compound,
            0.05,
        )
        .expect("legs run");
        let k = &out.long_short;
        for t in 0..4 {
            let sum = k.long_leg.returns.values()[t] + k.short_leg.returns.values()[t];
            assert!(
                (k.returns.values()[t] - sum).abs() < 1e-12,
                "t={t}: composite {} != long {} + short {}",
                k.returns.values()[t],
                k.long_leg.returns.values()[t],
                k.short_leg.returns.values()[t]
            );
        }
        // Legs are proportional-return NAVs.
        let mut cum = 0.0;
        for (t, r) in k.long_leg.returns.values().iter().enumerate() {
            cum += r;
            assert!(
                (k.long_leg.nav.values()[t] - (1.0 + cum)).abs() < 1e-12,
                "long leg nav = capital × (1 + Σret)"
            );
        }
    }

    #[test]
    fn research_matrix_screen_missing_policy() {
        // cr-058 I-46: W missing / non-finite close/exec / shape mismatch =
        // explicit Err; no silent NaN/Inf propagation.
        let (weights, close, exec, cost) = msm_inputs();
        let dates: Vec<TradingDate> = (1..=4).map(TradingDate::from_days).collect();
        let instruments = vec![InstrumentId::new(1), InstrumentId::new(2)];
        let config = ResearchConfig {
            bar_form: BarComputeForm::MatrixScreen,
            ..ResearchConfig::raw()
        };
        let mk = |close: Vec<Vec<f64>>, exec_price: Vec<Vec<f64>>| {
            try_regression_market(
                &dates,
                &instruments,
                close,
                exec_price,
                regression_amount(&dates, &instruments),
            )
        };
        let wm = |w: Vec<Vec<f64>>| try_regression_weights(&dates, &instruments, w);
        let run = |market: Result<MatrixMarketInput, ExecError>,
                   weights: Result<WeightMatrix, ExecError>,
                   nav_mode: NavMode| {
            market.and_then(|market| {
                weights.and_then(|layer| {
                    let long_short = regression_weights(
                        &dates,
                        &instruments,
                        vec![vec![0.5, -0.5]; dates.len()],
                    );
                    let family = LayerWeightSet::try_new(vec![layer], long_short)?;
                    run_family(&config, &market, &family, &cost, nav_mode, 0.05)
                })
            })
        };
        // Empty weight matrix.
        assert!(
            run(
                mk(close.clone(), exec.clone()),
                wm(vec![]),
                NavMode::Compound
            )
            .is_err()
        );
        // NaN close.
        let mut bad_close = close.clone();
        bad_close[1][0] = f64::NAN;
        assert!(
            run(
                mk(bad_close, exec.clone()),
                wm(weights.clone()),
                NavMode::Compound
            )
            .is_err()
        );
        // Non-positive exec.
        let mut bad_exec = exec.clone();
        bad_exec[0][1] = 0.0;
        assert!(
            run(
                mk(close.clone(), bad_exec),
                wm(weights.clone()),
                NavMode::Compound
            )
            .is_err()
        );
        // Negative cost rate rejected.
        let bad_cost = T1CostDecl {
            buy_fee: -0.001,
            sell_fee: 0.0015,
            buy_slippage: 0.0,
            sell_slippage: 0.0,
        };
        assert!(
            run_family(
                &config,
                &mk(close.clone(), exec.clone()).expect("valid canonical market fixture"),
                &LayerWeightSet::try_new(
                    vec![wm(weights.clone()).expect("valid canonical weight fixture")],
                    regression_weights(&dates, &instruments, vec![vec![0.5, -0.5]; dates.len()],),
                )
                .expect("valid canonical weight family"),
                &bad_cost,
                NavMode::Compound,
                0.05,
            )
            .is_err()
        );
        // W missing (NaN) rejected by Compound validation.
        let mut bad_w = weights.clone();
        bad_w[0][0] = f64::NAN;
        assert!(
            run(
                mk(close.clone(), exec.clone()),
                wm(bad_w),
                NavMode::Compound
            )
            .is_err()
        );
        // I-46: W NaN must be rejected in Additive mode too (F-3).
        let mut bad_w_add = weights.clone();
        bad_w_add[0][0] = f64::NAN;
        assert!(run(mk(close, exec), wm(bad_w_add), NavMode::Additive).is_err());
    }

    #[test]
    fn matrix_screen_market_mask_matches_factor_mask() {
        // cr-068 (I-50/E-1): after the scheduler overlay, the market panel's
        // NotInUniverse cell set equals the factor panel's mask cell set —
        // same day, same instrument, on every market channel. Only
        // NotInUniverse mask cells overlay; every other cell is untouched.
        let dates: Vec<TradingDate> = (1..=3).map(TradingDate::from_days).collect();
        let instruments = vec![InstrumentId::new(1), InstrumentId::new(2)];
        let cells = dates.len() * instruments.len();
        let close = vec![vec![10.0, 20.0]; 3];
        let amount = regression_amount(&dates, &instruments);
        let build_panel = || {
            try_regression_panel(
                &dates,
                &instruments,
                close.clone(),
                close.clone(),
                amount.clone(),
                vec![None; cells],
                vec![None; cells],
                vec![None; cells],
            )
            .expect("valid regression panel fixture")
        };
        // Factor mask plane: NotInUniverse at (t=1, i=1) and (t=2, i=0);
        // NotTradable at (t=0, i=1) — a data-driven reason that must NOT
        // overlay onto the market panel.
        let mut mask = vec![None; cells];
        mask[1 * instruments.len() + 1] = Some(MissingReason::NotInUniverse);
        mask[2 * instruments.len()] = Some(MissingReason::NotInUniverse);
        mask[1] = Some(MissingReason::NotTradable);
        let mut panel = build_panel();
        panel
            .overlay_participation_mask(&mask)
            .expect("mask overlay");
        for field in ["close", "vwap", "amount"] {
            let missing = panel
                .field_missing(&FieldName::new(field))
                .expect("missing plane");
            let values = panel.field_values(&FieldName::new(field)).expect("values");
            for (cell, reason) in mask.iter().enumerate() {
                if matches!(reason, Some(MissingReason::NotInUniverse)) {
                    assert_eq!(
                        missing[cell],
                        Some(MissingReason::NotInUniverse),
                        "{field} cell {cell}: mask cell must carry NotInUniverse"
                    );
                    assert!(
                        values[cell].is_nan(),
                        "{field} cell {cell}: masked cell must carry a NaN value"
                    );
                } else {
                    assert_eq!(
                        missing[cell], None,
                        "{field} cell {cell}: unmasked cell must stay untouched"
                    );
                    assert!(
                        values[cell].is_finite(),
                        "{field} cell {cell}: unmasked value must stay intact"
                    );
                }
            }
        }
        // The masked panel still constructs a valid market input (cr-064:
        // NotInUniverse is the participation mask, not a policy violation).
        MatrixMarketInput::try_from_panel(panel).expect("masked market constructs");
        // A plane of the wrong length is an explicit Err.
        let mut bad = build_panel();
        assert!(
            bad.overlay_participation_mask(&vec![None; cells + 1])
                .is_err(),
            "mask plane length mismatch must error"
        );
    }

    #[test]
    fn matrix_screen_suspension_freeze_resume_handcalc() {
        // cr-068 (I-51, algo factor-test A-06 golden): 3 instruments × 5
        // days. B is held in layer 0, suspends on day 3 (t=2: close/vwap/
        // amount missing), resumes on day 4 with a price gap (21 → 25), and
        // is out of bucket on day 5 (sold). Every expected value below is
        // composed in the kernel's exact operation order (holding leg, then
        // trading leg, then bilateral cost, per asset in axis order), so
        // the comparison is bitwise.
        let dates: Vec<TradingDate> = (1..=5).map(TradingDate::from_days).collect();
        let instruments = vec![
            InstrumentId::new(1),
            InstrumentId::new(2),
            InstrumentId::new(3),
        ];
        let cells = dates.len() * instruments.len();
        let close = vec![
            vec![10.0, 20.0, 30.0],
            vec![10.0, 21.0, 30.0],
            vec![10.0, f64::NAN, 30.0],
            vec![10.0, 25.0, 30.0],
            vec![10.0, 24.0, 33.0],
        ];
        let exec = close.clone();
        let mut amount = regression_amount(&dates, &instruments);
        amount[2][1] = f64::NAN;
        let mut close_missing = vec![None; cells];
        let mut exec_missing = vec![None; cells];
        let mut amount_missing = vec![None; cells];
        close_missing[2 * 3 + 1] = Some(MissingReason::NotTradable);
        exec_missing[2 * 3 + 1] = Some(MissingReason::NotTradable);
        amount_missing[2 * 3 + 1] = Some(MissingReason::NotTradable);
        let market = try_regression_market_masked(
            &dates,
            &instruments,
            close,
            exec,
            amount,
            close_missing,
            exec_missing,
            amount_missing,
        )
        .expect("suspension market constructs (cr-068 validation rework)");
        // B: in bucket days 1-2, suspended target 0 on day 3, back in bucket
        // day 4, out of bucket day 5. A stays at 0.5; C enters on day 5.
        let layer = vec![
            vec![0.5, 0.5, 0.0],
            vec![0.5, 0.5, 0.0],
            vec![0.5, 0.0, 0.0],
            vec![0.5, 0.5, 0.0],
            vec![0.5, 0.0, 0.5],
        ];
        let long_short = vec![vec![0.5, 0.0, -0.5]; 5];
        let family = LayerWeightSet::try_new(
            vec![regression_weights(&dates, &instruments, layer)],
            regression_weights(&dates, &instruments, long_short),
        )
        .expect("valid weight family");
        // buy rate = 0.001, sell rate = 0.0015 (slippages 0).
        let cost = T1CostDecl {
            buy_fee: 0.001,
            sell_fee: 0.0015,
            buy_slippage: 0.0,
            sell_slippage: 0.0,
        };
        let buy_rate = cost.buy_fee + cost.buy_slippage;
        let sell_rate = cost.sell_fee + cost.sell_slippage;
        let out = run_family(
            &screen_config(),
            &market,
            &family,
            &cost,
            NavMode::Compound,
            0.05,
        )
        .expect("freeze/resume run completes");
        // Day 1: buy A and B at 0.5 each; exec ≡ close ⇒ trading legs 0.
        let mut r0 = 0.0;
        r0 += 0.5 * (10.0 / 10.0 - 1.0);
        r0 -= 0.5f64.max(0.0) * buy_rate + (-0.5f64).max(0.0) * sell_rate;
        r0 += 0.5 * (20.0 / 20.0 - 1.0);
        r0 -= 0.5f64.max(0.0) * buy_rate + (-0.5f64).max(0.0) * sell_rate;
        // Day 2: B accrues 21/20 − 1.
        let mut r1 = 0.0;
        r1 += 0.5 * (10.0 / 10.0 - 1.0);
        r1 += 0.5 * (21.0 / 20.0 - 1.0);
        // Day 3: B's target drops to 0 but the exec price is missing ⇒
        // freeze (ΔW := 0, no cost, contribution 0). Only A's zero move.
        let mut r2 = 0.0;
        r2 += 0.5 * (10.0 / 10.0 - 1.0);
        // Day 4: resume — B is back in bucket (ΔW = 0, no trade, no cost);
        // the gap return uses the LAST VALID close (21) as denominator.
        let mut r3 = 0.0;
        r3 += 0.5 * (10.0 / 10.0 - 1.0);
        r3 += 0.5 * (25.0 / 21.0 - 1.0);
        // Day 5: B out of bucket ⇒ sold at the day-5 price; C bought.
        let mut r4 = 0.0;
        r4 += 0.5 * (10.0 / 10.0 - 1.0);
        r4 += 0.5 * (24.0 / 25.0 - 1.0);
        r4 += -0.5 * (24.0 / 24.0 - 1.0);
        r4 -= (-0.5f64).max(0.0) * buy_rate + (0.5f64).max(0.0) * sell_rate;
        r4 += 0.5 * (33.0 / 33.0 - 1.0);
        r4 -= 0.5f64.max(0.0) * buy_rate + (-0.5f64).max(0.0) * sell_rate;
        let expected_ret = [r0, r1, r2, r3, r4];
        assert_eq!(
            out.layers[0].returns.values(),
            &expected_ret,
            "layer 0 daily returns must equal the hand-calculated freeze series bitwise"
        );
        let mut expected_nav = vec![1.0];
        for r in expected_ret {
            let next = expected_nav.last().unwrap() * (1.0 + r);
            expected_nav.push(next);
        }
        assert_eq!(
            out.layers[0].nav.values(),
            &expected_nav[1..],
            "layer 0 NAV must compound the hand-calculated series bitwise"
        );
        // Freeze event: B frozen on day 3 only, closed by the day-4 resume.
        let diagnostics = out.diagnostics.expect("diagnostics present");
        assert_eq!(
            diagnostics.freeze_events,
            vec![FreezeEvent {
                matrix: "layer:0".to_string(),
                instrument: InstrumentId::new(2),
                start: dates[2],
                end: Some(dates[2]),
                days: 1,
            }],
            "one closed freeze event for B on day 3"
        );
        assert!(diagnostics.violations.is_empty());
        // Long-short family never touches B: A long, C short, clean prices.
        let mut l0 = 0.0;
        l0 += 0.5 * (10.0 / 10.0 - 1.0);
        l0 -= 0.5f64.max(0.0) * buy_rate + (-0.5f64).max(0.0) * sell_rate;
        l0 += -0.5 * (30.0 / 30.0 - 1.0);
        l0 -= (-0.5f64).max(0.0) * buy_rate + (0.5f64).max(0.0) * sell_rate;
        let l4 = -0.5 * (33.0 / 30.0 - 1.0);
        let expected_ls = [l0, 0.0, 0.0, 0.0, l4];
        assert_eq!(out.long_short.returns.values(), &expected_ls);
        // Linear decomposition keeps holding bitwise under the new kernel.
        for t in 0..5 {
            let ll = out.long_short.long_leg.returns.values()[t];
            let sl = out.long_short.short_leg.returns.values()[t];
            assert_eq!(ll + sl, expected_ls[t], "leg decomposition at t={t}");
        }
        let mut cum = 0.0;
        for (t, r) in expected_ls.iter().enumerate() {
            cum += r;
            assert_eq!(out.long_short.nav.values()[t], 1.0 * (1.0 + cum));
        }
    }

    #[test]
    fn matrix_screen_freeze_residual_is_cash() {
        // cr-068 (I-52/E-3 + A-06 boundary cases): freeze shortfall = cash
        // (zero return, zero cost); the freeze judgment keys on the EXEC
        // price; first-day suspension ⇒ no position; frozen through the
        // window end ⇒ unclosed event; resume on the last day settles at
        // the last-day price; non-freeze failure forms stay explicit Err.
        let cost = T1CostDecl {
            buy_fee: 0.001,
            sell_fee: 0.0015,
            buy_slippage: 0.0,
            sell_slippage: 0.0,
        };
        let buy_rate = cost.buy_fee + cost.buy_slippage;
        let sell_rate = cost.sell_fee + cost.sell_slippage;
        // --- Scenario 1: buy-in failure with VALID closes but a missing
        // exec price on every day. B never opens; its +10%/day close series
        // never enters the returns; no cost is charged for it; the freeze
        // runs through the window end (unclosed event).
        let dates: Vec<TradingDate> = (1..=3).map(TradingDate::from_days).collect();
        let instruments = vec![InstrumentId::new(1), InstrumentId::new(2)];
        let cells = dates.len() * instruments.len();
        let close = vec![vec![10.0, 20.0], vec![11.0, 22.0], vec![12.1, 24.2]];
        let exec = vec![
            vec![10.0, f64::NAN],
            vec![11.0, f64::NAN],
            vec![12.1, f64::NAN],
        ];
        let mut amount = regression_amount(&dates, &instruments);
        for row in amount.iter_mut() {
            row[1] = f64::NAN;
        }
        let mut exec_missing = vec![None; cells];
        let mut amount_missing = vec![None; cells];
        for t in 0..3 {
            exec_missing[t * 2 + 1] = Some(MissingReason::NotTradable);
            amount_missing[t * 2 + 1] = Some(MissingReason::NotTradable);
        }
        let market = try_regression_market_masked(
            &dates,
            &instruments,
            close,
            exec,
            amount,
            vec![None; cells],
            exec_missing,
            amount_missing,
        )
        .expect("exec-missing market constructs");
        let family = LayerWeightSet::try_new(
            vec![regression_weights(
                &dates,
                &instruments,
                vec![vec![0.5, 0.5]; 3],
            )],
            regression_weights(&dates, &instruments, vec![vec![0.5, -0.5]; 3]),
        )
        .expect("valid weight family");
        let out = run_family(
            &screen_config(),
            &market,
            &family,
            &cost,
            NavMode::Compound,
            0.05,
        )
        .expect("buy-in failure run completes");
        // Cash residual: the portfolio behaves as A at 0.5 plus 0.5 cash —
        // B's +10%/day contributes nothing and pays nothing.
        let mut r0 = 0.0;
        r0 += 0.5 * (10.0 / 10.0 - 1.0);
        r0 -= 0.5f64.max(0.0) * buy_rate + (-0.5f64).max(0.0) * sell_rate;
        let expected_ret = [r0, 0.5 * (11.0 / 10.0 - 1.0), 0.5 * (12.1 / 11.0 - 1.0)];
        assert_eq!(
            out.layers[0].returns.values(),
            &expected_ret,
            "frozen buy-in shortfall earns 0 and costs 0 (cash)"
        );
        // Unclosed freeze events: layer 0, the composite long-short, and
        // the short leg (B's −0.5) each freeze B from day 1 to the end.
        let unclosed = |matrix: &str| FreezeEvent {
            matrix: matrix.to_string(),
            instrument: InstrumentId::new(2),
            start: dates[0],
            end: None,
            days: 3,
        };
        assert_eq!(
            out.diagnostics.expect("diagnostics present").freeze_events,
            vec![
                unclosed("layer:0"),
                unclosed("long_short"),
                unclosed("short_leg"),
            ],
            "first-day suspension through the window end = unclosed events"
        );
        // The short leg (only B, frozen) is flat zero for the whole window.
        assert_eq!(out.long_short.short_leg.returns.values(), &[0.0, 0.0, 0.0]);
        // --- Scenario 2: resume on the LAST day settles at the last-day
        // price. B bought on day 1, suspended on day 2 (target 0 ⇒ frozen
        // sell), resumed and out of bucket on day 3 ⇒ sold at the day-3
        // price with the gap return from the last valid close (20 → 26).
        let instruments3 = vec![
            InstrumentId::new(1),
            InstrumentId::new(2),
            InstrumentId::new(3),
        ];
        let cells3 = dates.len() * instruments3.len();
        let close2 = vec![
            vec![10.0, 20.0, 30.0],
            vec![10.0, f64::NAN, 30.0],
            vec![10.0, 26.0, 30.0],
        ];
        let exec2 = close2.clone();
        let mut amount2 = regression_amount(&dates, &instruments3);
        amount2[1][1] = f64::NAN;
        let mut close_missing2 = vec![None; cells3];
        let mut exec_missing2 = vec![None; cells3];
        let mut amount_missing2 = vec![None; cells3];
        close_missing2[1 * 3 + 1] = Some(MissingReason::NotTradable);
        exec_missing2[1 * 3 + 1] = Some(MissingReason::NotTradable);
        amount_missing2[1 * 3 + 1] = Some(MissingReason::NotTradable);
        let market2 = try_regression_market_masked(
            &dates,
            &instruments3,
            close2,
            exec2,
            amount2,
            close_missing2,
            exec_missing2,
            amount_missing2,
        )
        .expect("last-day-resume market constructs");
        // B leaves the bucket on day 2 and stays out; ls leaves B flat
        // (A long, C short) so only layer 0 exercises the freeze.
        let family2 = LayerWeightSet::try_new(
            vec![regression_weights(
                &dates,
                &instruments3,
                vec![
                    vec![0.5, 0.5, 0.0],
                    vec![0.5, 0.0, 0.0],
                    vec![0.5, 0.0, 0.0],
                ],
            )],
            regression_weights(&dates, &instruments3, vec![vec![0.5, 0.0, -0.5]; 3]),
        )
        .expect("valid weight family");
        let out2 = run_family(
            &screen_config(),
            &market2,
            &family2,
            &cost,
            NavMode::Compound,
            0.05,
        )
        .expect("last-day resume run completes");
        let mut s0 = 0.0;
        s0 += 0.5 * (10.0 / 10.0 - 1.0);
        s0 -= 0.5f64.max(0.0) * buy_rate + (-0.5f64).max(0.0) * sell_rate;
        s0 += 0.5 * (20.0 / 20.0 - 1.0);
        s0 -= 0.5f64.max(0.0) * buy_rate + (-0.5f64).max(0.0) * sell_rate;
        // Day 2: frozen sell — no trade, no cost, no return.
        let s1 = 0.5 * (10.0 / 10.0 - 1.0);
        // Day 3 (last day): gap return 26/20 − 1 on the held 0.5, then the
        // out-of-bucket sell settles at the day-3 price with sell cost.
        let mut s2 = 0.0;
        s2 += 0.5 * (10.0 / 10.0 - 1.0);
        s2 += 0.5 * (26.0 / 20.0 - 1.0);
        s2 += -0.5 * (26.0 / 26.0 - 1.0);
        s2 -= (-0.5f64).max(0.0) * buy_rate + (0.5f64).max(0.0) * sell_rate;
        assert_eq!(out2.layers[0].returns.values(), &[s0, s1, s2]);
        assert_eq!(
            out2.diagnostics.expect("diagnostics present").freeze_events,
            vec![FreezeEvent {
                matrix: "layer:0".to_string(),
                instrument: InstrumentId::new(2),
                start: dates[1],
                end: Some(dates[1]),
                days: 1,
            }],
            "resume on the last day closes the event and settles at the last-day price"
        );
        // --- Scenario 3: non-freeze failure forms stay explicit Err.
        // (a) trade required × exec valid × close missing: not a freeze
        // case (the freeze judgment keys on the EXEC price) — the trading
        // leg touches the invalid close and fails closed.
        let bad_close_market = try_regression_market_masked(
            &dates,
            &instruments,
            vec![vec![10.0, f64::NAN], vec![10.0, 22.0], vec![10.0, 24.2]],
            vec![vec![10.0, 20.0], vec![10.0, 22.0], vec![10.0, 24.2]],
            regression_amount(&dates, &instruments),
            {
                let mut missing = vec![None; cells];
                missing[1] = Some(MissingReason::NotTradable);
                missing
            },
            vec![None; cells],
            vec![None; cells],
        )
        .expect("close-missing market constructs (validation defers to the kernel)");
        let err = run_family(
            &screen_config(),
            &bad_close_market,
            &family,
            &cost,
            NavMode::Compound,
            0.05,
        )
        .expect_err("trade-required cell with invalid close must error");
        assert!(
            format!("{err:?}").contains("close must be finite positive"),
            "got {err:?}"
        );
        // (b) held position with a missing close and NO trade required:
        // outside the freeze judgment (|ΔW| = 0) ⇒ explicit Err.
        let held_market = try_regression_market_masked(
            &dates,
            &instruments,
            vec![vec![10.0, 20.0], vec![10.0, f64::NAN], vec![10.0, 24.2]],
            vec![vec![10.0, 20.0], vec![10.0, 22.0], vec![10.0, 24.2]],
            regression_amount(&dates, &instruments),
            {
                let mut missing = vec![None; cells];
                missing[1 * 2 + 1] = Some(MissingReason::NotTradable);
                missing
            },
            vec![None; cells],
            vec![None; cells],
        )
        .expect("held-missing-close market constructs");
        let err = run_family(
            &screen_config(),
            &held_market,
            &family,
            &cost,
            NavMode::Compound,
            0.05,
        )
        .expect_err("held position with invalid close must error");
        assert!(
            format!("{err:?}").contains("close must be finite positive"),
            "got {err:?}"
        );
        // (c) a present (non-missing) invalid price still fails at market
        // construction — the pre-cr-068 fail-closed behavior is unchanged.
        let mut bad_exec = vec![vec![10.0, 20.0]; 3];
        bad_exec[0][1] = 0.0;
        assert!(
            try_regression_market(
                &dates,
                &instruments,
                vec![vec![10.0, 20.0]; 3],
                bad_exec,
                regression_amount(&dates, &instruments),
            )
            .is_err(),
            "present-cell invalid exec price must stay a construction-time Err"
        );
    }

    #[test]
    fn research_matrix_screen_additive_negative_nav() {
        // cr-058 I-44: Additive wealth ≤ 0 is reported, never clamped.
        // W = [1.5, -0.5] (net long, ΣW = 1) with a day-1 crash to close 0.5:
        // ret = 1.5×(0.5/10−1) + (−0.5)×(20/20−1) = −1.425 ≤ −1 → nav < 0.
        let weights = vec![vec![1.5, -1.5], vec![1.5, -1.5]];
        let close = vec![vec![10.0, 20.0], vec![0.5, 20.0]];
        let cost = T1CostDecl {
            buy_fee: 0.0,
            sell_fee: 0.0,
            buy_slippage: 0.0,
            sell_slippage: 0.0,
        };
        let dates: Vec<TradingDate> = (1..=2).map(TradingDate::from_days).collect();
        let instruments = vec![InstrumentId::new(1), InstrumentId::new(2)];
        let config = ResearchConfig {
            bar_form: BarComputeForm::MatrixScreen,
            ..ResearchConfig::raw()
        };
        let market = regression_market(
            &dates,
            &instruments,
            close.clone(),
            close,
            regression_amount(&dates, &instruments),
        );
        let family = LayerWeightSet::try_new(
            vec![regression_weights(
                &dates,
                &instruments,
                vec![vec![0.5, 0.5]; dates.len()],
            )],
            regression_weights(&dates, &instruments, weights),
        )
        .expect("valid canonical weight family");
        let k = run_family(&config, &market, &family, &cost, NavMode::Additive, 0.05)
            .expect("additive crash run");
        assert!((k.long_short.returns.values()[1] + 1.425).abs() < 1e-12);
        assert!(
            k.long_short.nav.values()[1] < 0.0,
            "additive wealth ≤ 0 is not clamped (got {})",
            k.long_short.nav.values()[1]
        );
    }

    #[test]
    fn research_matrix_screen_amount_diagnostics() {
        // cr-060 v5g: participation = |ΔW| × capital / raw amount. This old
        // hand-authored case is an internal regression lower-bound only.
        let (weights, close, exec, cost) = msm_inputs();
        let dates: Vec<TradingDate> = (1..=4).map(TradingDate::from_days).collect();
        let instruments = vec![InstrumentId::new(1), InstrumentId::new(2)];
        let config = ResearchConfig {
            bar_form: BarComputeForm::MatrixScreen,
            capital: 1.0,
            ..ResearchConfig::raw()
        };
        let base = regression_market(
            &dates,
            &instruments,
            close.clone(),
            exec.clone(),
            regression_amount(&dates, &instruments),
        );
        let family = LayerWeightSet::try_new(
            vec![regression_weights(&dates, &instruments, weights)],
            regression_weights(&dates, &instruments, vec![vec![0.5, -0.5]; dates.len()]),
        )
        .expect("valid canonical weight family");
        let r0 = run_family(&config, &base, &family, &cost, NavMode::Compound, 0.05).unwrap();
        let mut amount = regression_amount(&dates, &instruments);
        amount[1][0] = 0.1;
        amount[1][1] = 0.1;
        let with_amount = regression_market(&dates, &instruments, close, exec, amount);
        let r1 = run_family(
            &config,
            &with_amount,
            &family,
            &cost,
            NavMode::Compound,
            0.05,
        )
        .unwrap();
        let diag = r1.diagnostics.as_ref().expect("amount diagnostics");
        let expected = vec![(1usize, 0.1 / 0.1), (1, 0.1 / 0.1)];
        assert_eq!(diag.violations.len(), expected.len());
        for (hit, (et, ep)) in diag.violations.iter().zip(expected.iter()) {
            assert_eq!(hit.t, *et);
            assert_eq!(hit.matrix, "layer:0");
            assert!(
                (hit.participation - ep).abs() < 1e-9,
                "participation {} vs {ep}",
                hit.participation
            );
        }
        assert_eq!(
            r1.long_short.returns, r0.long_short.returns,
            "diagnostics never alter the NAV"
        );
    }

    #[test]
    fn research_matrix_screen_turnover_double_sided() {
        // cr-058 A-15: algorithm layer produces double-sided Σ|ΔW| (full
        // rebalance = 2); report layer aligns to A-10 single-sided /2.
        let weights = vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![1.0, 0.0]];
        let close = vec![vec![10.0, 20.0], vec![10.1, 19.9], vec![10.2, 20.0]];
        let cost = T1CostDecl {
            buy_fee: 0.0,
            sell_fee: 0.0,
            buy_slippage: 0.0,
            sell_slippage: 0.0,
        };
        let k = t1_nav(
            &weights,
            &close,
            &close,
            &cost,
            1.0,
            NavMode::Compound,
            None,
            None,
        );
        // Daily double-sided turnover: day0 = 1, day1 = 2, day2 = 2.
        let daily: Vec<f64> = (0..3)
            .map(|t| {
                let prev = if t == 0 {
                    vec![0.0, 0.0]
                } else {
                    weights[t - 1].clone()
                };
                weights[t]
                    .iter()
                    .zip(prev.iter())
                    .map(|(a, b)| (a - b).abs())
                    .sum()
            })
            .collect();
        assert_eq!(daily, vec![1.0, 2.0, 2.0]);
        let report = compute_report(&k.nav, &k.ret, &weights, 252.0, false, &[]);
        assert!(
            (report.turnover - (1.0 + 2.0 + 2.0) / 2.0 / 3.0).abs() < 1e-12,
            "single-sided average = double-sided / 2 / n"
        );
        assert_eq!(report.weight_turnover, report.turnover);
    }

    #[test]
    fn research_backtest_metrics_definitions() {
        // Hand-checked metrics on a simple NAV series.
        let nav = vec![1.0, 1.05, 0.95, 1.0];
        let returns = vec![0.05, -0.09523809523809523, 0.05263157894736841];
        let weights = vec![vec![0.5, 0.5], vec![0.5, 0.5], vec![0.5, 0.5]];
        let ppy = 252.0;
        let report = compute_report(&nav, &returns, &weights, ppy, false, &[]);
        // Turnover: first period |0.5|+|0.5|=1, later deltas 0 -> 1/2/3.
        assert!((report.turnover - 1.0 / 6.0).abs() < 1e-12);
        assert_eq!(
            report.weight_turnover, report.turnover,
            "kernel-face turnover is weight turnover"
        );
        assert_eq!(report.periods_per_year, ppy);
        // Calmar: annualized 0 / mdd -> 0.
        assert_eq!(report.calmar_ratio, 0.0);
        // A positive annualized case: calmar = ann / |mdd|.
        let up_returns = vec![0.1, -0.09090909090909091, 0.1];
        let up = compute_report(
            &vec![1.0, 1.1, 1.0, 1.1],
            &up_returns,
            &weights,
            252.0,
            false,
            &[],
        );
        assert!(up.calmar_ratio > 0.0, "positive ann / positive dd");
        let flat = compute_report(&vec![1.0, 1.0, 1.0], &[0.0, 0.0], &weights, ppy, false, &[]);
        assert_eq!(flat.calmar_ratio, 0.0, "dd=0 -> calmar 0");
        // Win rate: returns [0.05, -0.095238..., 0.052631...] -> 2 wins.
        assert!((report.win_rate - 2.0 / 3.0).abs() < 1e-12);
        // Max drawdown: peak 1.05 -> 0.95 trough = 0.095238.
        assert!((report.max_drawdown - (0.10 / 1.05)).abs() < 1e-12);
        // Annualized: (1.0)^(252/3) - 1 = 0.
        assert!(report.annualized_return.abs() < 1e-12);
        // Additive annualization (cr-058 A-10): arithmetic mean × ppy.
        let ar = compute_report(
            &vec![1.0, 1.01, 1.04],
            &[0.01, 0.03],
            &weights,
            ppy,
            true,
            &[],
        );
        assert!((ar.annualized_return - 0.02 * ppy).abs() < 1e-12);
        // Zero boundaries.
        let empty = compute_report(&[1.0], &[], &[], ppy, false, &[]);
        assert_eq!(empty.annualized_return, 0.0);
        let flat = compute_report(&[1.0, 1.0, 1.0], &[0.0, 0.0], &weights, ppy, false, &[]);
        assert_eq!(flat.sharpe_ratio, 0.0);
        assert_eq!(flat.max_drawdown, 0.0);
    }

    #[test]
    fn research_warmup_not_counted_as_pnl() {
        let d = dates(600);
        let range = DateRange {
            start: alfars_core::time::Date(100),
            end: alfars_core::time::Date(200),
        };
        let kept = warmup_filter(&d, Some(&range));
        assert!(kept.iter().all(|x| x.0 < 100 || x.0 > 200));
        assert_eq!(kept.len(), 499); // 0..99 + 201..599
    }
}
