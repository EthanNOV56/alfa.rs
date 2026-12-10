//! Date-serial T2 matrix execution kernel.
//!
//! Blocking against tradable states (suspension freeze, limit-up/down lockup,
//! delisting) makes actual holdings deviate from target weights across days, so
//! positions are maintained serially day by day while intra-day reductions use
//! a fixed asset summation order for bitwise determinism. Continuous shares
//! (lot/cash accounting lives in `account_matrix.rs`); emits `ret`/`pnl`/`turnover`.

use sha2::{Digest, Sha256};

use crate::error::ExecError;
use crate::research::T1CostDecl;
use alfars_contracts::domain_ids::expr::FactorDirection;
use alfars_core::ids::InstrumentId;
use alfars_core::time::{DateRange, TradingDate};
use alfars_data::legacy::research::{
    CalendarAnnualization, DailyShareScale, DailyTradableState, MarketTradableState,
    ParticipationState, ShareExchangeSnapshot, StablePanelVersion, StablePriceBasis,
    VersionedPanelInput,
};
use alfars_expr::legacy::qcut::{
    FactorFormationPolicy, FactorWeightMatrix, FactorWeightSubject, QcutLabelId, QcutLabels,
};

#[path = "controlled_session.rs"]
mod controlled_session;
use controlled_session::ControlledCarry;
pub use controlled_session::{
    ControlledChunkBudget, ControlledChunkInput, ControlledMatrixSession,
};

#[path = "controlled_exchange.rs"]
mod controlled_exchange;
use controlled_exchange::ControlledExchangeRuntime;

#[path = "share_exchange.rs"]
mod share_exchange;
pub use share_exchange::allocation_required as share_exchange_allocation_required;
#[cfg(test)]
pub use share_exchange::hongyuan_carry_fixture;
pub use share_exchange::{
    PendingShareExchangeMark, ShareExchangeKernelInputs, ShareExchangeKernelOutput,
    ShareExchangeMarkKind, ShareExchangeResolution, serial_matrix_signed_factor_share_exchange,
    validate_corporate_action_visibility,
};

#[path = "share_exchange_result.rs"]
mod share_exchange_result;
pub use share_exchange_result::{ShareExchangeEvidence, ShareExchangePriceObservation};

#[cfg(test)]
#[path = "share_exchange_result_tests.rs"]
mod share_exchange_result_tests;

/// ε denominator floor (design spec (cr-071-accept)): absolute
/// threshold in booksize ≡ 1 units; on `open_asset < ε` days `ret` is
/// zeroed, the sidecar `pnl` is authoritative, and `turnover` shares the
/// floor (I-60). The value lives in code, not in frozen text.
pub const DEFAULT_EPSILON: f64 = 1e-8;

/// ΣW = 1 assembly tolerance (design spec (cr-071-accept)):
/// relative 1e-6 against the target 1 (E-8/I-65).
pub const SIGMA_W_REL_TOL: f64 = 1e-6;

/// `MatrixCostDecl` is NOT a new type — an alias of the landed `T1CostDecl`
/// (design spec (cr-071-accept), E-7): proportional rates on
/// executed notional, bilateral, additively merged, always ≥ 0, deducted
/// from PnL in the rebalance period.
pub type MatrixCostDecl = T1CostDecl;

/// Closed cost identity for the standardized single-factor backtest.  The
/// general `MatrixCostDecl` remains available to internal stress/strategy
/// callers; only this token is accepted by the strict FactorBacktest route.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum FactorCostProfile {
    AlphaBaseline,
}

impl FactorCostProfile {
    pub fn resolve(self) -> MatrixCostDecl {
        match self {
            Self::AlphaBaseline => MatrixCostDecl {
                buy_fee: 0.0005,
                sell_fee: 0.0015,
                buy_slippage: 0.001,
                sell_slippage: 0.001,
            },
        }
    }
}

pub use alfars_contracts::legacy::exec_decls::{
    ExecutionBenchmark, OrderExecutionModel, SerialLocalTimeOfDay as LocalTimeOfDay, SizingPolicy,
};

/// T2 trading-constraints declaration (cr-071 E-3): the strat declaration
/// face for tradable/limit/suspend handling, first introduced and effective
/// at T2. The blocking post-processing is the SINGLE policy
/// `PinAndRedistribute` (tiers v12 convergence): the `BlockedPolicy` enum
/// and the leaked `Hold` vocabulary of drafts v8–v11 are retired, so there
/// is exactly one policy and NO policy enum — the presence of this type in
/// a declaration IS the declaration of PinAndRedistribute. Undeclared =
/// configuration error, fail-closed (there is no `Option` and no default).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum BlockingPolicy {
    PinAndRedistribute,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum DelistingPolicy {
    FailClosedLivePosition,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct TradingConstraints {
    pub blocking: BlockingPolicy,
    pub delisting: DelistingPolicy,
}

impl TradingConstraints {
    pub const fn strict_factor() -> Self {
        Self {
            blocking: BlockingPolicy::PinAndRedistribute,
            delisting: DelistingPolicy::FailClosedLivePosition,
        }
    }
}

/// Discrete tradable state supplied directly by the data layer (E-4/I-53):
/// missing = Err, never filled, never defaults to `Normal`. The executor
/// is FORBIDDEN from any price-equality comparison against limit prices
/// — `LimitUp`/`LimitDown` are judged by the data layer at
/// execution-event-synchronous prices. States serve execution determination
/// only (W was decided at T−1), never decision lookahead (E-12/I-63).
/// Phase One carries `Delisted` only as a fail-closed terminal state: exact
/// zero position and target may continue as zero; any live position or
/// nonzero target errors. Settlement remains deferred under DEBT-084.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum TradableState {
    Normal,
    Suspended,
    LimitUp,
    LimitDown,
    OutsideParticipation,
    Delisted,
}

/// Weight-matrix reading declaration (E-5), shared by T2/T3:
/// - `Daily` (default): every row is a rebalance day, INCLUDING day 0;
///   repeated rows = daily full rebalance to target including drift-return
///   trades with costs charged (a deliberate alignment with the T1
///   weight-space approximation).
/// - `Sparse { threshold }`: intermittent holding — act only on days where
///   the weight row changes or the estimated one-sided turnover
///   `est[t] = Σ_i |W[t][i] − holding_w[t][i]| / 2 ≥ threshold` (holdings
///   re-marked at sizing_price, algo:research-cv#A-16; design spec
///   2026-08-19 (cr-071-accept)); the first day has no previous row and
///   always executes. Positions drift naturally between action days.
///   Enabling `Sparse` must be declared (tiers §2).
#[derive(Debug, Clone, Copy, PartialEq, Default, serde::Serialize, serde::Deserialize)]
pub enum RebalanceSchedule {
    #[default]
    Daily,
    Sparse {
        threshold: f64,
    },
}

/// T2 kernel output (I-67): three series of length n. `ret` = daily return
/// per unit invested market value; `pnl` = account-level daily PnL per unit
/// booksize (authoritative under the ΣW waiver / ε-floor, E-8/I-60);
/// `turnover` = double-sided daily turnover (full turnover = 2, I-58).
#[derive(Debug, Clone, PartialEq)]
pub struct SerialMatrixOutput {
    pub ret: Vec<f64>,
    pub pnl: Vec<f64>,
    pub turnover: Vec<f64>,
}

/// Crate-internal single-pass gross+net companion output for long-only T2
/// quantile backtests (CR-206 `D-4`): `net` is bit-identical to
/// `serial_matrix_t2_with_cost_schedule`, while `gross_ret`/`gross_pnl` are
/// bit-identical to a zero-cost `serial_matrix_t2_with_cost_schedule` run.
#[derive(Debug, Clone, PartialEq)]
pub struct SerialMatrixGrossNetOutput {
    pub net: SerialMatrixOutput,
    pub gross_ret: Vec<f64>,
    pub gross_pnl: Vec<f64>,
}

/// Strict signed-factor execution-row state (CR-072a E-3/E-5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum NoExecutionReason {
    UpstreamLag,
    FormationWarmup,
}

/// Formation state is carried by the execution-weight artifact; the
/// executor validates it and never infers warmup from numeric weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum WeightRowState {
    NoExecution(NoExecutionReason),
    Active,
}

/// Fixed-capital additive return caliber for the strict factor route.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct FixedBooksizeAdditive {
    pub booksize: f64,
}

/// Minimal lossless numeric carrier owned by the strict kernel. Versioned
/// axes and provenance are added by the public `SerialFactorResult`
/// envelope; this core is deliberately independent of Lab/Data records.
#[derive(Debug, Clone, PartialEq)]
pub struct SignedFactorKernelOutput {
    pub normalized_wealth: Vec<f64>,
    pub returns: Vec<f64>,
    pub holding_pnl: Vec<f64>,
    pub trade_pnl: Vec<f64>,
    pub gross_pnl: Vec<f64>,
    pub commission: Vec<f64>,
    pub slippage: Vec<f64>,
    pub net_pnl: Vec<f64>,
    pub executed_turnover: Vec<f64>,
    pub executed_delta: Vec<f64>,
    pub ending_position: Vec<f64>,
    pub target_exposure: Vec<f64>,
    pub realized_exposure: Vec<f64>,
    pub unexecuted_target_residual_exposure: Vec<f64>,
}

#[derive(Debug, Clone)]
pub struct SerialMarketInputs {
    pub close: VersionedPanelInput,
    pub execution_price: VersionedPanelInput,
    pub sizing_price: VersionedPanelInput,
    pub raw_amount: VersionedPanelInput,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ParticipationCaliber {
    ResearchAdjustedNotionalOverRawCnyAmount,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum SerialExposureDecl {
    SignedFactor {
        caliber: FixedBooksizeAdditive,
        participation_caliber: ParticipationCaliber,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum FactorLag {
    OneSession,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SignedFactorWeightProvenance {
    pub factor_instance: String,
    pub factor_value_version_seq: usize,
    pub factor_value_panel_fingerprint: String,
    pub factor_input_panel_version: StablePanelVersion,
    pub direction: FactorDirection,
    pub qcut_label_ref: QcutLabelId,
    pub signed_panel_fingerprint: String,
    pub lag: FactorLag,
    pub formation_policy: FactorFormationPolicy,
    pub row_state_fingerprint: String,
    pub execution_weight_axes_fingerprint: String,
    pub execution_weight_payload_fingerprint: String,
    pub weight_rule_version: String,
    pub payload_fingerprint: String,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorWeightExecution {
    pub schema_version: String,
    pub provenance: SignedFactorWeightProvenance,
    pub row_states: Vec<WeightRowState>,
    pub payload_fingerprint: String,
}

impl FactorWeightExecution {
    pub fn computed_payload_fingerprint(&self) -> Result<String, ExecError> {
        exec_hash(&(
            self.schema_version.as_str(),
            &self.provenance,
            &self.row_states,
        ))
    }

    pub fn validate_integrity(&self) -> Result<(), ExecError> {
        if self.schema_version != "factor-weight-execution.v1"
            || self.computed_payload_fingerprint()? != self.payload_fingerprint
        {
            return Err(ExecError::Internal(
                "factor weight execution integrity mismatch".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SerialInputVersions {
    pub close: StablePanelVersion,
    pub execution_price: StablePanelVersion,
    pub sizing_price: StablePanelVersion,
    pub signed_weights: SignedFactorWeightProvenance,
    pub raw_amount: StablePanelVersion,
    pub state_payload_fingerprint: String,
    pub fingerprint: String,
}

impl SerialInputVersions {
    pub fn computed_fingerprint(&self) -> Result<String, ExecError> {
        exec_hash(&(
            &self.close,
            &self.execution_price,
            &self.sizing_price,
            &self.signed_weights,
            &self.raw_amount,
            self.state_payload_fingerprint.as_str(),
        ))
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MeasurementMask {
    pub dates: Vec<TradingDate>,
    pub measured: Vec<bool>,
    pub exclusion: Vec<Option<NoExecutionReason>>,
    pub payload_fingerprint: String,
}

impl MeasurementMask {
    pub fn computed_payload_fingerprint(&self) -> Result<String, ExecError> {
        exec_hash(&(
            "measurement-mask.v1",
            self.dates.as_slice(),
            &self.measured,
            &self.exclusion,
        ))
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExecutedDelta {
    pub dates: Vec<TradingDate>,
    pub instruments: Vec<InstrumentId>,
    pub quantities: Vec<f64>,
    pub execution_prices: Vec<Option<f64>>,
    pub payload_fingerprint: String,
}

impl ExecutedDelta {
    pub fn computed_payload_fingerprint(&self) -> Result<String, ExecError> {
        exec_hash(&(
            &self.dates,
            &self.instruments,
            &self.quantities,
            &self.execution_prices,
        ))
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PositionAdjustment {
    pub dates: Vec<TradingDate>,
    pub instruments: Vec<InstrumentId>,
    pub quantities: Vec<f64>,
    pub payload_fingerprint: String,
}

impl PositionAdjustment {
    pub fn computed_payload_fingerprint(&self) -> Result<String, ExecError> {
        exec_hash(&(&self.dates, &self.instruments, &self.quantities))
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PositionTrace {
    pub dates: Vec<TradingDate>,
    pub instruments: Vec<InstrumentId>,
    pub quantities: Vec<f64>,
    pub payload_fingerprint: String,
}

impl PositionTrace {
    pub fn computed_payload_fingerprint(&self) -> Result<String, ExecError> {
        exec_hash(&(&self.dates, &self.instruments, &self.quantities))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum AdditiveNotApplicableReason {
    EmptyMeasuredRange,
    InsufficientMeasuredObservations,
    ZeroAnnualizedVolatility,
    CompoundMetricUndefinedForFixedBooksizeAdditive,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum AdditiveMetric {
    Measured {
        value: f64,
        observation_count: usize,
    },
    NotApplicable {
        reason: AdditiveNotApplicableReason,
    },
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdditiveBacktestReport {
    pub schema_version: String,
    pub first_measured_date: Option<TradingDate>,
    pub last_measured_date: Option<TradingDate>,
    pub measurement_fingerprint: String,
    pub periods_per_year: f64,
    pub cumulative_return: AdditiveMetric,
    pub annualized_arithmetic_return: AdditiveMetric,
    pub annualized_volatility: AdditiveMetric,
    pub zero_rate_sharpe: AdditiveMetric,
    pub annualized_downside_deviation: AdditiveMetric,
    pub maximum_additive_drawdown: AdditiveMetric,
    pub mean_executed_turnover: AdditiveMetric,
    pub positive_return_ratio: AdditiveMetric,
    pub compound_cagr: AdditiveMetric,
    pub calmar_ratio: AdditiveMetric,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ValuationMarkKind {
    CurrentReal,
    SuspendedLastReal,
    PendingTerminalLastReal,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ValuationMarks {
    pub dates: Vec<TradingDate>,
    pub instruments: Vec<InstrumentId>,
    pub prices: Vec<Option<f64>>,
    pub kinds: Vec<Option<ValuationMarkKind>>,
    pub source_dates: Vec<Option<TradingDate>>,
    pub panel_version_fingerprints: Vec<Option<String>>,
    pub adjustment_lineage_fingerprints: Vec<Option<String>>,
    pub payload_fingerprint: String,
}

impl ValuationMarks {
    pub fn computed_payload_fingerprint(&self) -> Result<String, ExecError> {
        exec_hash(&(
            &self.dates,
            &self.instruments,
            &self.prices,
            &self.kinds,
            &self.source_dates,
            &self.panel_version_fingerprints,
            &self.adjustment_lineage_fingerprints,
        ))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExposureValuationEvidence {
    pub current_real_count: usize,
    pub suspended_last_real_count: usize,
    pub pending_terminal_last_real_count: usize,
    pub valuation_mark_fingerprint: String,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExposureFrame {
    pub long: f64,
    pub short: f64,
    pub gross: f64,
    pub net: f64,
    pub valuation: ExposureValuationEvidence,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ParticipationUnavailableReason {
    MissingRawAmount,
    NonPositiveRawAmount,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ParticipationUnavailableCell {
    pub instrument: InstrumentId,
    pub reason: ParticipationUnavailableReason,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ParticipationFrame {
    pub date: TradingDate,
    pub caliber: ParticipationCaliber,
    pub maximum: Option<f64>,
    pub notional_weighted_mean: Option<f64>,
    pub count_over_cap: usize,
    pub unavailable_denominators: Vec<ParticipationUnavailableCell>,
    pub capacity_booksize: f64,
    pub cap: f64,
    pub execution_price_panel_fingerprint: String,
    pub raw_amount_panel_fingerprint: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum SerialBlockReason {
    Suspended,
    LimitUpBuyOrCover,
    LimitDownSellOrShort,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SerialBlockEvent {
    pub date: TradingDate,
    pub instrument: InstrumentId,
    pub requested_delta: f64,
    pub executed_delta: f64,
    pub reason: SerialBlockReason,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum DenominatorFlag {
    FixedBooksizeValidated,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum DelistingResolutionKind {
    ExecutedMandatoryExit {
        prior_position: f64,
        liquidation_delta: f64,
        raw_execution_price: f64,
        research_execution_price: f64,
        adjustment_lineage_fingerprint: String,
    },
    TerminalRecovery {
        prior_position: f64,
        terminal_position_adjustment: f64,
        last_real_mark_date: TradingDate,
        last_real_mark_price: f64,
        raw_recovery_value_per_share: f64,
        research_recovery_value_per_share: f64,
        adjustment_lineage_fingerprint: String,
        currency: alfars_data::legacy::research::CurrencyCode,
    },
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DelistingResolution {
    pub date: TradingDate,
    pub instrument: InstrumentId,
    pub evidence_fingerprint: String,
    pub kind: DelistingResolutionKind,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SerialFactorResult {
    pub schema_version: String,
    pub semantics_version: String,
    pub caliber: FixedBooksizeAdditive,
    pub participation_caliber: ParticipationCaliber,
    pub dates: Vec<TradingDate>,
    pub instruments: Vec<InstrumentId>,
    pub measurement: MeasurementMask,
    pub annualization: CalendarAnnualization,
    pub input_versions: SerialInputVersions,
    pub qcut_label_ref: QcutLabelId,
    pub execution_declaration_fingerprint: String,
    pub max_task_allocation_bytes: u64,
    pub normalized_wealth: Vec<f64>,
    pub returns: Vec<f64>,
    pub holding_pnl: Vec<f64>,
    pub trade_pnl: Vec<f64>,
    pub terminal_pnl: Vec<f64>,
    pub gross_pnl: Vec<f64>,
    pub commission: Vec<f64>,
    pub slippage: Vec<f64>,
    pub net_pnl: Vec<f64>,
    pub executed_turnover: Vec<f64>,
    pub executed_delta: ExecutedDelta,
    pub terminal_position_adjustment: PositionAdjustment,
    pub ending_position: PositionTrace,
    pub valuation_marks: ValuationMarks,
    pub target_exposure: Vec<ExposureFrame>,
    pub realized_exposure: Vec<ExposureFrame>,
    pub unexecuted_target_residual_exposure: Vec<ExposureFrame>,
    pub participation: Vec<ParticipationFrame>,
    pub block_events: Vec<SerialBlockEvent>,
    pub delisting_resolutions: Vec<DelistingResolution>,
    pub denominator_flag: DenominatorFlag,
    pub performance: AdditiveBacktestReport,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub share_exchange: Option<ShareExchangeEvidence>,
    pub payload_fingerprint: String,
}

impl SerialFactorResult {
    pub fn computed_payload_fingerprint(&self) -> Result<String, ExecError> {
        struct Borrowed<'a>(&'a SerialFactorResult);
        impl serde::Serialize for Borrowed<'_> {
            fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                use serde::ser::SerializeStruct;
                let mut fields = serializer.serialize_struct(
                    "SerialFactorResult",
                    35 + usize::from(self.0.share_exchange.is_some()),
                )?;
                fields.serialize_field("schema_version", &self.0.schema_version)?;
                fields.serialize_field("semantics_version", &self.0.semantics_version)?;
                fields.serialize_field("caliber", &self.0.caliber)?;
                fields.serialize_field("participation_caliber", &self.0.participation_caliber)?;
                fields.serialize_field("dates", &self.0.dates)?;
                fields.serialize_field("instruments", &self.0.instruments)?;
                fields.serialize_field("measurement", &self.0.measurement)?;
                fields.serialize_field("annualization", &self.0.annualization)?;
                fields.serialize_field("input_versions", &self.0.input_versions)?;
                fields.serialize_field("qcut_label_ref", &self.0.qcut_label_ref)?;
                fields.serialize_field(
                    "execution_declaration_fingerprint",
                    &self.0.execution_declaration_fingerprint,
                )?;
                fields.serialize_field(
                    "max_task_allocation_bytes",
                    &self.0.max_task_allocation_bytes,
                )?;
                fields.serialize_field("normalized_wealth", &self.0.normalized_wealth)?;
                fields.serialize_field("returns", &self.0.returns)?;
                fields.serialize_field("holding_pnl", &self.0.holding_pnl)?;
                fields.serialize_field("trade_pnl", &self.0.trade_pnl)?;
                fields.serialize_field("terminal_pnl", &self.0.terminal_pnl)?;
                fields.serialize_field("gross_pnl", &self.0.gross_pnl)?;
                fields.serialize_field("commission", &self.0.commission)?;
                fields.serialize_field("slippage", &self.0.slippage)?;
                fields.serialize_field("net_pnl", &self.0.net_pnl)?;
                fields.serialize_field("executed_turnover", &self.0.executed_turnover)?;
                fields.serialize_field("executed_delta", &self.0.executed_delta)?;
                fields.serialize_field(
                    "terminal_position_adjustment",
                    &self.0.terminal_position_adjustment,
                )?;
                fields.serialize_field("ending_position", &self.0.ending_position)?;
                fields.serialize_field("valuation_marks", &self.0.valuation_marks)?;
                fields.serialize_field("target_exposure", &self.0.target_exposure)?;
                fields.serialize_field("realized_exposure", &self.0.realized_exposure)?;
                fields.serialize_field(
                    "unexecuted_target_residual_exposure",
                    &self.0.unexecuted_target_residual_exposure,
                )?;
                fields.serialize_field("participation", &self.0.participation)?;
                fields.serialize_field("block_events", &self.0.block_events)?;
                fields.serialize_field("delisting_resolutions", &self.0.delisting_resolutions)?;
                fields.serialize_field("denominator_flag", &self.0.denominator_flag)?;
                fields.serialize_field("performance", &self.0.performance)?;
                if let Some(evidence) = &self.0.share_exchange {
                    fields.serialize_field("share_exchange", evidence)?;
                }
                fields.serialize_field("payload_fingerprint", "")?;
                fields.end()
            }
        }
        exec_hash(&Borrowed(self))
    }

    /// Recompute every Executor-owned integrity carrier used by the compact
    /// Diag handoff.  This validates stored arithmetic identities but does
    /// not rerun matching from target weights.
    pub fn validate_integrity(&self) -> Result<(), ExecError> {
        self.annualization.validate_integrity().map_err(|error| {
            ExecError::Internal(format!("serial factor annualization integrity: {error:?}"))
        })?;
        let d = self.dates.len();
        let n = self.instruments.len();
        let cells = d
            .checked_mul(n)
            .ok_or_else(|| ExecError::Internal("serial result D*N overflow".into()))?;
        let date_series = [
            self.normalized_wealth.len(),
            self.returns.len(),
            self.holding_pnl.len(),
            self.trade_pnl.len(),
            self.terminal_pnl.len(),
            self.gross_pnl.len(),
            self.commission.len(),
            self.slippage.len(),
            self.net_pnl.len(),
            self.executed_turnover.len(),
            self.target_exposure.len(),
            self.realized_exposure.len(),
            self.unexecuted_target_residual_exposure.len(),
            self.participation.len(),
        ];
        let expected_schema = if self
            .share_exchange
            .as_ref()
            .is_some_and(|e| e.source.schema_version() == 2)
        {
            (
                "serial-factor-result.v3",
                "serial-signed-factor-share-exchange.v2",
            )
        } else if self.share_exchange.is_some() {
            (
                "serial-factor-result.v2",
                "serial-signed-factor-share-exchange.v1",
            )
        } else {
            ("serial-factor-result.v1", "serial-signed-factor.v1")
        };
        if self.schema_version != expected_schema.0
            || self.semantics_version != expected_schema.1
            || d == 0
            || n == 0
            || date_series.iter().any(|len| *len != d)
            || self.measurement.dates != self.dates
            || self.measurement.measured.len() != d
            || self.measurement.exclusion.len() != d
            || self.executed_delta.dates != self.dates
            || self.executed_delta.instruments != self.instruments
            || self.executed_delta.quantities.len() != cells
            || self.executed_delta.execution_prices.len() != cells
            || self.terminal_position_adjustment.dates != self.dates
            || self.terminal_position_adjustment.instruments != self.instruments
            || self.terminal_position_adjustment.quantities.len() != cells
            || self.ending_position.dates != self.dates
            || self.ending_position.instruments != self.instruments
            || self.ending_position.quantities.len() != cells
            || self.valuation_marks.dates != self.dates
            || self.valuation_marks.instruments != self.instruments
            || self.valuation_marks.prices.len() != cells
            || self.valuation_marks.kinds.len() != cells
            || self.valuation_marks.source_dates.len() != cells
            || self.valuation_marks.panel_version_fingerprints.len() != cells
            || self.valuation_marks.adjustment_lineage_fingerprints.len() != cells
            || self.execution_declaration_fingerprint.is_empty()
            || self.max_task_allocation_bytes == 0
        {
            return Err(ExecError::Internal(
                "serial factor result shape/declaration mismatch".into(),
            ));
        }
        if (self.share_exchange.is_none()
            && (self.terminal_pnl.iter().any(|value| *value != 0.0)
                || self
                    .terminal_position_adjustment
                    .quantities
                    .iter()
                    .any(|value| *value != 0.0)))
            || !self.delisting_resolutions.is_empty()
        {
            return Err(ExecError::Internal(
                "serial factor fixed-unavailable terminal carriers must remain zero/empty".into(),
            ));
        }
        let measurement = self.measurement.computed_payload_fingerprint()?;
        let input_versions = self.input_versions.computed_fingerprint()?;
        let executed_delta = self.executed_delta.computed_payload_fingerprint()?;
        let position_adjustment = self
            .terminal_position_adjustment
            .computed_payload_fingerprint()?;
        let ending_position = self.ending_position.computed_payload_fingerprint()?;
        let valuation = self.valuation_marks.computed_payload_fingerprint()?;
        if measurement != self.measurement.payload_fingerprint
            || input_versions != self.input_versions.fingerprint
            || executed_delta != self.executed_delta.payload_fingerprint
            || position_adjustment != self.terminal_position_adjustment.payload_fingerprint
            || ending_position != self.ending_position.payload_fingerprint
            || valuation != self.valuation_marks.payload_fingerprint
        {
            return Err(ExecError::Internal(
                "serial factor nested fingerprint mismatch".into(),
            ));
        }
        if let Some(evidence) = &self.share_exchange {
            evidence.validate(self)?;
        }
        let validate_frame = |frame: &ExposureFrame| -> Result<(), ExecError> {
            if !frame.long.is_finite()
                || !frame.short.is_finite()
                || !frame.gross.is_finite()
                || !frame.net.is_finite()
                || frame.long < 0.0
                || frame.short < 0.0
                || (frame.long + frame.short).to_bits() != frame.gross.to_bits()
                || (frame.long - frame.short).to_bits() != frame.net.to_bits()
                || frame.valuation.valuation_mark_fingerprint.is_empty()
            {
                return Err(ExecError::Internal(
                    "serial factor exposure frame is not self-consistent".into(),
                ));
            }
            Ok(())
        };
        for t in 0..d {
            let start = t * n;
            let end = start + n;
            let mut current_real_count = 0;
            let mut suspended_count = 0;
            let mut pending_count = 0;
            for i in 0..n {
                let cell = start + i;
                let delta = self.executed_delta.quantities[cell];
                let adjustment = self.terminal_position_adjustment.quantities[cell];
                let ending = self.ending_position.quantities[cell];
                if !delta.is_finite() || !adjustment.is_finite() || !ending.is_finite() {
                    return Err(ExecError::Internal(
                        "serial factor execution/position trace contains non-finite value".into(),
                    ));
                }
                match (delta == 0.0, self.executed_delta.execution_prices[cell]) {
                    (true, None) => {}
                    (false, Some(price)) if price.is_finite() && price > 0.0 => {}
                    _ => {
                        return Err(ExecError::Internal(
                            "serial factor executed price must exist iff delta is nonzero".into(),
                        ));
                    }
                }
                let previous = if t == 0 {
                    0.0
                } else {
                    self.ending_position.quantities[cell - n]
                };
                if self.share_exchange.is_none()
                    && (previous + delta + adjustment).to_bits() != ending.to_bits()
                {
                    return Err(ExecError::Internal(
                        "serial factor ending position does not reconcile with deltas".into(),
                    ));
                }
                let valuation = (
                    self.valuation_marks.prices[cell],
                    self.valuation_marks.kinds[cell],
                    self.valuation_marks.source_dates[cell],
                    self.valuation_marks.panel_version_fingerprints[cell].as_deref(),
                    self.valuation_marks.adjustment_lineage_fingerprints[cell].as_deref(),
                );
                if ending == 0.0 {
                    if valuation != (None, None, None, None, None) {
                        return Err(ExecError::Internal(
                            "serial factor zero position must not carry a valuation mark".into(),
                        ));
                    }
                } else {
                    let (Some(price), Some(kind), Some(source_date), Some(panel), Some(adjustment)) =
                        valuation
                    else {
                        return Err(ExecError::Internal(
                            "serial factor nonzero position requires a complete valuation mark"
                                .into(),
                        ));
                    };
                    if !price.is_finite()
                        || price <= 0.0
                        || source_date > self.dates[t]
                        || panel != self.input_versions.close.fingerprint
                        || adjustment != self.input_versions.close.fingerprint
                    {
                        return Err(ExecError::Internal(
                            "serial factor valuation mark lineage/value is invalid".into(),
                        ));
                    }
                    match kind {
                        ValuationMarkKind::CurrentReal => {
                            if source_date != self.dates[t] {
                                return Err(ExecError::Internal(
                                    "current-real valuation must use the current date".into(),
                                ));
                            }
                            current_real_count += 1;
                        }
                        ValuationMarkKind::SuspendedLastReal => suspended_count += 1,
                        ValuationMarkKind::PendingTerminalLastReal => pending_count += 1,
                    }
                }
            }
            let valuation_mark_fingerprint = exec_hash(&(
                self.dates[t],
                &self.valuation_marks.prices[start..end],
                &self.valuation_marks.kinds[start..end],
                &self.valuation_marks.source_dates[start..end],
            ))?;
            let expected_valuation = ExposureValuationEvidence {
                current_real_count,
                suspended_last_real_count: suspended_count,
                pending_terminal_last_real_count: pending_count,
                valuation_mark_fingerprint,
            };
            for frame in [
                &self.target_exposure[t],
                &self.realized_exposure[t],
                &self.unexecuted_target_residual_exposure[t],
            ] {
                validate_frame(frame)?;
                if frame.valuation != expected_valuation {
                    return Err(ExecError::Internal(
                        "serial factor exposure valuation does not match position marks".into(),
                    ));
                }
            }
            let participation = &self.participation[t];
            if participation.date != self.dates[t]
                || participation.caliber != self.participation_caliber
                || !participation.capacity_booksize.is_finite()
                || participation.capacity_booksize <= 0.0
                || !participation.cap.is_finite()
                || participation.cap <= 0.0
                || participation.execution_price_panel_fingerprint
                    != self.input_versions.execution_price.fingerprint
                || participation.raw_amount_panel_fingerprint
                    != self.input_versions.raw_amount.fingerprint
                || participation.count_over_cap > n
                || participation
                    .maximum
                    .is_some_and(|value| !value.is_finite() || value < 0.0)
                || participation
                    .notional_weighted_mean
                    .is_some_and(|value| !value.is_finite() || value < 0.0)
                || participation.maximum.is_some() != participation.notional_weighted_mean.is_some()
            {
                return Err(ExecError::Internal(
                    "serial factor participation frame is invalid".into(),
                ));
            }
            for (index, unavailable) in participation.unavailable_denominators.iter().enumerate() {
                if !self.instruments.contains(&unavailable.instrument)
                    || participation.unavailable_denominators[..index]
                        .iter()
                        .any(|prior| prior.instrument == unavailable.instrument)
                {
                    return Err(ExecError::Internal(
                        "serial factor participation unavailable cells are invalid".into(),
                    ));
                }
            }
        }
        for (index, event) in self.block_events.iter().enumerate() {
            if !event.requested_delta.is_finite()
                || !event.executed_delta.is_finite()
                || event.requested_delta == event.executed_delta
                || self.block_events[..index]
                    .iter()
                    .any(|prior| prior.date == event.date && prior.instrument == event.instrument)
            {
                return Err(ExecError::Internal(
                    "serial factor block event is invalid or duplicated".into(),
                ));
            }
            let t = self
                .dates
                .iter()
                .position(|date| *date == event.date)
                .ok_or_else(|| ExecError::Internal("block-event date is off-axis".into()))?;
            let i = self
                .instruments
                .iter()
                .position(|instrument| *instrument == event.instrument)
                .ok_or_else(|| ExecError::Internal("block-event instrument is off-axis".into()))?;
            let actual = self.executed_delta.quantities[t * n + i];
            let direction_valid = match event.reason {
                SerialBlockReason::Suspended => true,
                SerialBlockReason::LimitUpBuyOrCover => event.requested_delta > actual,
                SerialBlockReason::LimitDownSellOrShort => event.requested_delta < actual,
            };
            if actual.to_bits() != event.executed_delta.to_bits() || !direction_valid {
                return Err(ExecError::Internal(
                    "serial factor block event does not reconcile with execution trace".into(),
                ));
            }
        }
        // Mirror the kernel's declared arithmetic order exactly: the
        // additive accumulator starts at zero and normalized wealth is
        // formed as `1 + cumulative_return` after each period.  Repeatedly
        // adding returns to an accumulator initialized at one can differ by
        // an ulp and is not the owner recurrence.
        let mut cumulative_return = 0.0;
        for t in 0..d {
            let gross = self.holding_pnl[t] + self.trade_pnl[t] + self.terminal_pnl[t];
            let net = gross - self.commission[t] - self.slippage[t];
            let ret = net / self.caliber.booksize;
            cumulative_return += ret;
            let wealth = 1.0 + cumulative_return;
            if gross.to_bits() != self.gross_pnl[t].to_bits()
                || net.to_bits() != self.net_pnl[t].to_bits()
                || ret.to_bits() != self.returns[t].to_bits()
                || wealth.to_bits() != self.normalized_wealth[t].to_bits()
            {
                return Err(ExecError::Internal(
                    "serial factor PnL/return recurrence mismatch".into(),
                ));
            }
        }
        let performance = summarize_additive_indices(
            &self.dates,
            &self.measurement.measured,
            &self.returns,
            &self.executed_turnover,
            &self.annualization,
            |_| true,
        )?;
        if performance != self.performance
            || self.computed_payload_fingerprint()? != self.payload_fingerprint
        {
            return Err(ExecError::Internal(
                "serial factor performance/payload fingerprint mismatch".into(),
            ));
        }
        Ok(())
    }
}

/// Executor-owned identity of every declaration that can change strict
/// FactorBacktest economics.  Lab calls this helper only to verify the join;
/// it does not repeat cost or PnL arithmetic.
#[allow(clippy::too_many_arguments)]
pub fn factor_execution_declaration_fingerprint(
    profile: FactorCostProfile,
    execution: &OrderExecutionModel,
    constraints: &TradingConstraints,
    schedule: &RebalanceSchedule,
    exposure: &SerialExposureDecl,
    capacity_booksize: f64,
    participation_cap: f64,
) -> Result<String, ExecError> {
    let costs = profile.resolve();
    exec_hash(&(
        "factor-execution-declaration.v1",
        profile,
        costs,
        execution,
        constraints,
        schedule,
        exposure,
        capacity_booksize,
        participation_cap,
    ))
}

/// Strict signed-factor numeric kernel. This specializes the landed B13
/// serial state machine; it does not create a second date-parallel engine.
/// Active rows are exactly two unit sleeves (+1/-1), capital is the fixed
/// `booksize`, return/turnover never use rolling equity, and wealth is
/// additive. Terminal evidence and versioned public carriers are validated
/// by the outer strict entry; this core covers ordinary/limit/suspension
/// recurrence and is reusable by that entry.
#[allow(clippy::too_many_arguments)]
pub fn serial_matrix_signed_factor(
    w: &[f64],
    row_states: &[WeightRowState],
    close: &[f64],
    execution_price: &[f64],
    tradable_state: &[TradableState],
    n: usize,
    n_assets: usize,
    cost: &MatrixCostDecl,
    caliber: FixedBooksizeAdditive,
) -> Result<SignedFactorKernelOutput, ExecError> {
    serial_matrix_signed_factor_impl(
        w,
        row_states,
        close,
        execution_price,
        tradable_state,
        n,
        n_assets,
        cost,
        None,
        &RebalanceSchedule::Daily,
        caliber,
        None,
        false,
    )
}

/// Explicit-weights research route: a held position on a Delisted cell is
/// written off to zero at its last real mark (no cash, no fill, no fees).
/// Strict T2 retains FailClosedLivePosition.
#[allow(clippy::too_many_arguments)]
pub fn serial_matrix_signed_factor_writeoff(
    w: &[f64],
    row_states: &[WeightRowState],
    close: &[f64],
    execution_price: &[f64],
    tradable_state: &[TradableState],
    n: usize,
    n_assets: usize,
    cost: &MatrixCostDecl,
    caliber: FixedBooksizeAdditive,
) -> Result<SignedFactorKernelOutput, ExecError> {
    serial_matrix_signed_factor_impl(
        w,
        row_states,
        close,
        execution_price,
        tradable_state,
        n,
        n_assets,
        cost,
        None,
        &RebalanceSchedule::Daily,
        caliber,
        None,
        true,
    )
}

/// Explicit-weights signed factor route with an optional per-day PIT cost schedule.
#[allow(clippy::too_many_arguments)]
pub fn serial_matrix_signed_factor_writeoff_with_cost_schedule(
    w: &[f64],
    row_states: &[WeightRowState],
    close: &[f64],
    execution_price: &[f64],
    tradable_state: &[TradableState],
    n: usize,
    n_assets: usize,
    cost: &MatrixCostDecl,
    daily_costs: Option<&[MatrixCostDecl]>,
    caliber: FixedBooksizeAdditive,
) -> Result<SignedFactorKernelOutput, ExecError> {
    serial_matrix_signed_factor_impl(
        w,
        row_states,
        close,
        execution_price,
        tradable_state,
        n,
        n_assets,
        cost,
        daily_costs,
        &RebalanceSchedule::Daily,
        caliber,
        None,
        true,
    )
}

/// Explicit-weights signed factor route with an optional per-day PIT cost schedule
/// and an explicit `RebalanceSchedule` (`Daily` or `Sparse { threshold }`).
#[allow(clippy::too_many_arguments)]
pub fn serial_matrix_signed_factor_writeoff_with_schedule(
    w: &[f64],
    row_states: &[WeightRowState],
    close: &[f64],
    execution_price: &[f64],
    tradable_state: &[TradableState],
    n: usize,
    n_assets: usize,
    cost: &MatrixCostDecl,
    daily_costs: Option<&[MatrixCostDecl]>,
    schedule: &RebalanceSchedule,
    caliber: FixedBooksizeAdditive,
) -> Result<SignedFactorKernelOutput, ExecError> {
    serial_matrix_signed_factor_core(
        w,
        row_states,
        close,
        execution_price,
        tradable_state,
        n,
        n_assets,
        cost,
        daily_costs,
        schedule,
        caliber,
        None,
        true,
        true,
        None,
    )
}

/// Explicit-weights strict signed factor route with optional per-day PIT cost schedule,
/// `RebalanceSchedule`, and `skip_rebalance` cadence mask (AF-118).
#[allow(clippy::too_many_arguments)]
pub fn serial_matrix_signed_factor_writeoff_with_schedule_and_skip(
    w: &[f64],
    row_states: &[WeightRowState],
    close: &[f64],
    execution_price: &[f64],
    tradable_state: &[TradableState],
    n: usize,
    n_assets: usize,
    cost: &MatrixCostDecl,
    daily_costs: Option<&[MatrixCostDecl]>,
    schedule: &RebalanceSchedule,
    caliber: FixedBooksizeAdditive,
    skip_rebalance: Option<&[bool]>,
) -> Result<SignedFactorKernelOutput, ExecError> {
    serial_matrix_signed_factor_core(
        w,
        row_states,
        close,
        execution_price,
        tradable_state,
        n,
        n_assets,
        cost,
        daily_costs,
        schedule,
        caliber,
        None,
        true,
        true,
        skip_rebalance,
    )
}

/// Generalized signed T2 write-off kernel (AF-114/AF-118/AF-121/AF-123).
///
/// Unlike strict `+1/-1` factor execution, does not require `+1.0/-1.0` sleeves:
/// supports arbitrary finite gross/net weights (e.g. `[+0.5, -0.5]`, `[+0.6, -0.4]`,
/// directional `[+1.0]` / `[-1.0]`), interior flat rows (`0.0` liquidating existing
/// positions), all-zero windows (returning 0 return, 0 turnover, constant wealth `1.0`),
/// and an optional `skip_rebalance` cadence mask (`true` = hold existing positions with
/// 0.0 turnover and 0.0 transaction cost).
#[allow(clippy::too_many_arguments)]
pub fn serial_matrix_signed_general_writeoff(
    w: &[f64],
    row_states: &[WeightRowState],
    close: &[f64],
    execution_price: &[f64],
    tradable_state: &[TradableState],
    n: usize,
    n_assets: usize,
    cost: &MatrixCostDecl,
    daily_costs: Option<&[MatrixCostDecl]>,
    schedule: &RebalanceSchedule,
    caliber: FixedBooksizeAdditive,
    skip_rebalance: Option<&[bool]>,
) -> Result<SignedFactorKernelOutput, ExecError> {
    serial_matrix_signed_factor_core(
        w,
        row_states,
        close,
        execution_price,
        tradable_state,
        n,
        n_assets,
        cost,
        daily_costs,
        schedule,
        caliber,
        None,
        true,
        false,
        skip_rebalance,
    )
}

#[allow(clippy::too_many_arguments)]
fn validate_signed_factor_inputs(
    w: &[f64],
    row_states: &[WeightRowState],
    close: &[f64],
    execution_price: &[f64],
    tradable_state: &[TradableState],
    n: usize,
    n_assets: usize,
    cost: &MatrixCostDecl,
    caliber: FixedBooksizeAdditive,
) -> Result<usize, ExecError> {
    validate_signed_factor_inputs_with_mode(
        w,
        row_states,
        close,
        execution_price,
        tradable_state,
        n,
        n_assets,
        cost,
        caliber,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn validate_signed_factor_inputs_with_mode(
    w: &[f64],
    row_states: &[WeightRowState],
    close: &[f64],
    execution_price: &[f64],
    tradable_state: &[TradableState],
    n: usize,
    n_assets: usize,
    cost: &MatrixCostDecl,
    caliber: FixedBooksizeAdditive,
    strict_sleeves: bool,
) -> Result<usize, ExecError> {
    if n == 0 || n_assets == 0 {
        return Err(ExecError::Internal(
            "serial_matrix signed factor: empty axes".into(),
        ));
    }
    let cells = n
        .checked_mul(n_assets)
        .ok_or_else(|| ExecError::Internal("serial_matrix signed factor: D*N overflow".into()))?;
    for (role, len) in [
        ("weights", w.len()),
        ("close", close.len()),
        ("execution_price", execution_price.len()),
        ("tradable_state", tradable_state.len()),
    ] {
        if len != cells {
            return Err(ExecError::Internal(format!(
                "serial_matrix signed factor: {role} has {len} cells, expected {cells}"
            )));
        }
    }
    if row_states.len() != n {
        return Err(ExecError::Internal(format!(
            "serial_matrix signed factor: row_states has {} rows, expected {n}",
            row_states.len()
        )));
    }
    let booksize = caliber.booksize;
    if !booksize.is_finite() || booksize <= 0.0 {
        return Err(ExecError::Internal(format!(
            "serial_matrix signed factor: booksize must be finite positive (got {booksize})"
        )));
    }
    for (name, value) in [
        ("buy_fee", cost.buy_fee),
        ("sell_fee", cost.sell_fee),
        ("buy_slippage", cost.buy_slippage),
        ("sell_slippage", cost.sell_slippage),
    ] {
        if !value.is_finite() || value < 0.0 {
            return Err(ExecError::Internal(format!(
                "serial_matrix signed factor: {name} must be finite non-negative (got {value})"
            )));
        }
    }

    if !strict_sleeves {
        for (t, row) in w.chunks_exact(n_assets).enumerate() {
            for (i, value) in row.iter().enumerate() {
                if !value.is_finite() {
                    return Err(ExecError::Internal(format!(
                        "serial_matrix signed general: weight must be finite (t={t}, i={i})"
                    )));
                }
            }
        }
        return Ok(cells);
    }

    if row_states[0] != WeightRowState::NoExecution(NoExecutionReason::UpstreamLag) {
        return Err(ExecError::Internal(
            "serial_matrix signed factor: row 0 must be UpstreamLag".into(),
        ));
    }
    let mut active_seen = false;
    for (t, (row, state)) in w.chunks_exact(n_assets).zip(row_states.iter()).enumerate() {
        match state {
            WeightRowState::NoExecution(reason) => {
                if active_seen {
                    return Err(ExecError::Internal(format!(
                        "serial_matrix signed factor: non-active row after first Active (t={t}, reason={reason:?})"
                    )));
                }
                if row.iter().any(|value| *value != 0.0) {
                    return Err(ExecError::Internal(format!(
                        "serial_matrix signed factor: no-execution row must be exact zero (t={t})"
                    )));
                }
            }
            WeightRowState::Active => {
                active_seen = true;
                let mut positive = 0.0;
                let mut negative = 0.0;
                for (i, value) in row.iter().enumerate() {
                    if !value.is_finite() {
                        return Err(ExecError::Internal(format!(
                            "serial_matrix signed factor: weight must be finite (t={t}, i={i})"
                        )));
                    }
                    if *value > 0.0 {
                        positive += value;
                    } else if *value < 0.0 {
                        negative += value;
                    }
                }
                if (positive - 1.0).abs() > SIGMA_W_REL_TOL
                    || (negative + 1.0).abs() > SIGMA_W_REL_TOL
                {
                    return Err(ExecError::Internal(format!(
                        "serial_matrix signed factor: active row requires +1/-1 sleeves within 1e-6 (t={t}, positive={positive}, negative={negative})"
                    )));
                }
            }
        }
    }
    if !active_seen {
        return Err(ExecError::Internal(
            "serial_matrix signed factor: at least one Active row is required".into(),
        ));
    }

    Ok(cells)
}

#[allow(clippy::too_many_arguments)]
fn serial_matrix_signed_factor_impl(
    w: &[f64],
    row_states: &[WeightRowState],
    close: &[f64],
    execution_price: &[f64],
    tradable_state: &[TradableState],
    n: usize,
    n_assets: usize,
    cost: &MatrixCostDecl,
    daily_costs: Option<&[MatrixCostDecl]>,
    schedule: &RebalanceSchedule,
    caliber: FixedBooksizeAdditive,
    exchanges: Option<&mut share_exchange::ShareExchangeState<'_>>,
    writeoff_delisted: bool,
) -> Result<SignedFactorKernelOutput, ExecError> {
    serial_matrix_signed_factor_core(
        w,
        row_states,
        close,
        execution_price,
        tradable_state,
        n,
        n_assets,
        cost,
        daily_costs,
        schedule,
        caliber,
        exchanges,
        writeoff_delisted,
        true,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn serial_matrix_signed_factor_core(
    w: &[f64],
    row_states: &[WeightRowState],
    close: &[f64],
    execution_price: &[f64],
    tradable_state: &[TradableState],
    n: usize,
    n_assets: usize,
    cost: &MatrixCostDecl,
    daily_costs: Option<&[MatrixCostDecl]>,
    schedule: &RebalanceSchedule,
    caliber: FixedBooksizeAdditive,
    mut exchanges: Option<&mut share_exchange::ShareExchangeState<'_>>,
    writeoff_delisted: bool,
    strict_sleeves: bool,
    skip_rebalance: Option<&[bool]>,
) -> Result<SignedFactorKernelOutput, ExecError> {
    if let RebalanceSchedule::Sparse { threshold } = schedule
        && (!threshold.is_finite() || *threshold < 0.0)
    {
        return Err(ExecError::Internal(format!(
            "serial_matrix signed factor: sparse threshold must be finite non-negative (got {threshold})"
        )));
    }
    if let Some(skip) = skip_rebalance
        && skip.len() != n
    {
        return Err(ExecError::Internal(format!(
            "serial_matrix signed factor: skip_rebalance has {} rows, expected {n}",
            skip.len()
        )));
    }
    let cells = validate_signed_factor_inputs_with_mode(
        w,
        row_states,
        close,
        execution_price,
        tradable_state,
        n,
        n_assets,
        cost,
        caliber,
        strict_sleeves,
    )?;
    if let Some(schedule) = daily_costs {
        if schedule.len() != n {
            return Err(ExecError::Internal(format!(
                "serial_matrix signed factor: daily_costs has {} rows, expected {n}",
                schedule.len()
            )));
        }
        for (t, day_cost) in schedule.iter().enumerate() {
            for (name, value) in [
                ("buy_fee", day_cost.buy_fee),
                ("sell_fee", day_cost.sell_fee),
                ("buy_slippage", day_cost.buy_slippage),
                ("sell_slippage", day_cost.sell_slippage),
            ] {
                if !value.is_finite() || value < 0.0 {
                    return Err(ExecError::Internal(format!(
                        "serial_matrix signed factor: daily_costs[{t}].{name} must be finite non-negative (got {value})"
                    )));
                }
            }
        }
    }
    let booksize = caliber.booksize;
    let mut normalized_wealth = exec_filled(n, 1.0, "normalized wealth")?;
    let mut returns = exec_filled(n, 0.0, "returns")?;
    let mut holding_pnl = exec_filled(n, 0.0, "holding PnL")?;
    let mut trade_pnl = exec_filled(n, 0.0, "trade PnL")?;
    let mut gross_pnl = exec_filled(n, 0.0, "gross PnL")?;
    let mut commission = exec_filled(n, 0.0, "commission")?;
    let mut slippage = exec_filled(n, 0.0, "slippage")?;
    let mut net_pnl = exec_filled(n, 0.0, "net PnL")?;
    let mut executed_turnover = exec_filled(n, 0.0, "executed turnover")?;
    let mut executed_delta = exec_filled(cells, 0.0, "executed delta")?;
    let mut ending_position = exec_filled(cells, 0.0, "ending position")?;
    let mut target_exposure = exec_filled(cells, 0.0, "target exposure")?;
    let mut realized_exposure = exec_filled(cells, 0.0, "realized exposure")?;
    let mut residual_exposure = exec_filled(cells, 0.0, "residual exposure")?;
    let mut position = exec_filled(n_assets, 0.0, "position state")?;
    let mut last_real_mark = exec_filled(n_assets, None::<f64>, "last-real marks")?;
    let mut requested_target = exec_filled(n_assets, 0.0, "requested target")?;
    let mut target = exec_filled(n_assets, 0.0, "target state")?;
    let mut blocked = exec_filled(n_assets, false, "blocked state")?;
    let mut cumulative_return = 0.0;
    let mut prev_active_seen = false;

    for t in 0..n {
        let offset = t * n_assets;
        let w_row = &w[offset..offset + n_assets];
        let close_row = &close[offset..offset + n_assets];
        let execution_row = &execution_price[offset..offset + n_assets];
        let state_row = &tradable_state[offset..offset + n_assets];
        let active = row_states[t] == WeightRowState::Active;

        if let Some(events) = exchanges.as_deref_mut() {
            events.start_row(t, &mut position, &mut last_real_mark)?;
            let (long, short) = events.pinned_exposure(booksize)?;
            events.pending_exposure_before_trading[t] = [long, short];
        }

        for i in 0..n_assets {
            requested_target[i] = position[i];
            target[i] = position[i];
            blocked[i] = false;
            if exchanges.as_ref().is_some_and(|events| events.converted(i)) {
                requested_target[i] = 0.0;
                target[i] = 0.0;
                blocked[i] = true;
                continue;
            }
            let current_real = matches!(
                state_row[i],
                TradableState::Normal | TradableState::LimitUp | TradableState::LimitDown
            );
            if current_real {
                if !close_row[i].is_finite() || close_row[i] <= 0.0 {
                    return Err(ExecError::Internal(format!(
                        "serial_matrix signed factor: current close must be finite positive (t={t}, i={i})"
                    )));
                }
                if !execution_row[i].is_finite() || execution_row[i] <= 0.0 {
                    return Err(ExecError::Internal(format!(
                        "serial_matrix signed factor: execution price must be finite positive (t={t}, i={i})"
                    )));
                }
            } else if matches!(state_row[i], TradableState::Suspended)
                && position[i] != 0.0
                && last_real_mark[i].is_none()
            {
                return Err(ExecError::Internal(format!(
                    "serial_matrix signed factor: suspended holding has no prior real mark (t={t}, i={i})"
                )));
            } else if matches!(
                state_row[i],
                TradableState::OutsideParticipation | TradableState::Delisted
            ) && (position[i] != 0.0 || w_row[i] != 0.0)
            {
                let writeoff = writeoff_delisted
                    && matches!(state_row[i], TradableState::Delisted)
                    && w_row[i] == 0.0
                    && position[i] != 0.0
                    && last_real_mark[i].is_some();
                if !writeoff {
                    return Err(ExecError::Internal(format!(
                        "serial_matrix signed factor: inactive/terminal cell requires exact-zero position and target (t={t}, i={i}, state={:?}, position={}, target_weight={})",
                        state_row[i], position[i], w_row[i]
                    )));
                }
            }
        }

        let skip_today = skip_rebalance.is_some_and(|s| s[t]);
        let act = if !active || skip_today {
            false
        } else {
            let should_act = match schedule {
                RebalanceSchedule::Daily => true,
                RebalanceSchedule::Sparse { threshold } => {
                    if !prev_active_seen {
                        true
                    } else {
                        let prev_w_row = &w[offset - n_assets..offset];
                        let mut row_changed = false;
                        let mut est = 0.0;
                        for i in 0..n_assets {
                            if w_row[i] != prev_w_row[i] {
                                row_changed = true;
                            }
                            let mark = match state_row[i] {
                                TradableState::Suspended | TradableState::Delisted => {
                                    last_real_mark[i].unwrap_or(0.0)
                                }
                                TradableState::OutsideParticipation => 0.0,
                                _ => execution_row[i],
                            };
                            let holding_w = position[i] * mark / booksize;
                            est += (w_row[i] - holding_w).abs();
                        }
                        row_changed || est / 2.0 >= *threshold
                    }
                }
            };
            prev_active_seen = true;
            should_act
        };

        if act {
            for i in 0..n_assets {
                if exchanges.as_ref().is_some_and(|events| events.converted(i)) {
                    continue;
                }
                if matches!(state_row[i], TradableState::Suspended) {
                    requested_target[i] = position[i];
                    blocked[i] = true;
                    continue;
                }
                if matches!(
                    state_row[i],
                    TradableState::OutsideParticipation | TradableState::Delisted
                ) {
                    requested_target[i] = 0.0;
                    blocked[i] = true;
                    continue;
                }
                requested_target[i] = booksize * w_row[i] / execution_row[i];
                let raw_delta = requested_target[i] - position[i];
                blocked[i] = (matches!(state_row[i], TradableState::LimitUp) && raw_delta > 0.0)
                    || (matches!(state_row[i], TradableState::LimitDown) && raw_delta < 0.0);
            }

            let mut pinned_long = 0.0;
            let mut pinned_short = 0.0;
            if let Some(events) = exchanges.as_ref() {
                (pinned_long, pinned_short) = events.pinned_exposure(booksize)?;
            }
            let mut unblocked_long_target = 0.0;
            let mut unblocked_short_target = 0.0;
            let mut target_long_budget = 0.0;
            let mut target_short_budget = 0.0;
            for i in 0..n_assets {
                if w_row[i] > 0.0 {
                    target_long_budget += w_row[i];
                } else if w_row[i] < 0.0 {
                    target_short_budget += -w_row[i];
                }
                let mark = if matches!(
                    state_row[i],
                    TradableState::Suspended | TradableState::Delisted
                ) {
                    // Delisted rows have no tradable execution price; their
                    // pinned/reported mark must be the last real observation,
                    // matching the write-off accounting below.
                    last_real_mark[i].unwrap_or(0.0)
                } else {
                    execution_row[i]
                };
                if blocked[i] {
                    // A Delisted holding is written off at the end of this
                    // row; it must not consume either sleeve's pinned budget
                    // (its execution price is NaN, and last-real marking it
                    // would still shrink the same-direction sleeve).
                    let exposure =
                        if position[i] == 0.0 || matches!(state_row[i], TradableState::Delisted) {
                            0.0
                        } else {
                            position[i] * mark / booksize
                        };
                    if exposure > 0.0 {
                        pinned_long += exposure;
                    } else {
                        pinned_short += -exposure;
                    }
                } else if w_row[i] > 0.0 {
                    unblocked_long_target += w_row[i];
                } else if w_row[i] < 0.0 {
                    unblocked_short_target += -w_row[i];
                }
            }
            let (long_budget, short_budget) = if strict_sleeves {
                (1.0, 1.0)
            } else {
                (target_long_budget, target_short_budget)
            };
            let remaining_long = (long_budget - pinned_long).max(0.0);
            let remaining_short = (short_budget - pinned_short).max(0.0);
            let long_scale = if unblocked_long_target > 0.0 {
                remaining_long / unblocked_long_target
            } else {
                0.0
            };
            let short_scale = if unblocked_short_target > 0.0 {
                remaining_short / unblocked_short_target
            } else {
                0.0
            };
            for i in 0..n_assets {
                if blocked[i] {
                    target[i] = position[i];
                } else if w_row[i] > 0.0 {
                    target[i] = booksize * w_row[i] * long_scale / execution_row[i];
                } else if w_row[i] < 0.0 {
                    target[i] = booksize * w_row[i] * short_scale / execution_row[i];
                } else {
                    target[i] = 0.0;
                }
            }
        }

        for i in 0..n_assets {
            if exchanges.as_ref().is_some_and(|events| events.converted(i)) {
                // Source-backed terminalization cannot trade or reopen.
                continue;
            }
            if writeoff_delisted && matches!(state_row[i], TradableState::Delisted) {
                // Financial write-off: the delisted holding is marked to zero
                // at its last real price. No cash proceeds, no fill, no fees.
                if position[i] != 0.0 {
                    let mark = last_real_mark[i].ok_or_else(|| {
                        ExecError::Internal(format!(
                            "serial_matrix signed factor: delisted holding has no last real mark (t={t}, i={i})"
                        ))
                    })?;
                    holding_pnl[t] -= position[i] * mark;
                    position[i] = 0.0;
                }
                executed_delta[offset + i] = 0.0;
                ending_position[offset + i] = 0.0;
                target_exposure[offset + i] = 0.0;
                realized_exposure[offset + i] = 0.0;
                residual_exposure[offset + i] = 0.0;
                continue;
            }
            let mut delta = if act { target[i] - position[i] } else { 0.0 };
            match state_row[i] {
                TradableState::Suspended => delta = 0.0,
                TradableState::LimitUp if delta > 0.0 => delta = 0.0,
                TradableState::LimitDown if delta < 0.0 => delta = 0.0,
                _ => {}
            }
            executed_delta[offset + i] = delta;
            let day_cost = daily_costs.map_or(cost, |schedule| &schedule[t]);
            if delta > 0.0 {
                let notional = delta * execution_row[i];
                commission[t] += notional * day_cost.buy_fee;
                slippage[t] += notional * day_cost.buy_slippage;
            } else if delta < 0.0 {
                let notional = -delta * execution_row[i];
                commission[t] += notional * day_cost.sell_fee;
                slippage[t] += notional * day_cost.sell_slippage;
            }
            if matches!(
                state_row[i],
                TradableState::Normal | TradableState::LimitUp | TradableState::LimitDown
            ) {
                if position[i] != 0.0
                    && let Some(previous) = last_real_mark[i]
                {
                    holding_pnl[t] += position[i] * (close_row[i] - previous);
                }
                trade_pnl[t] += delta * (close_row[i] - execution_row[i]);
                if delta != 0.0 {
                    executed_turnover[t] += (delta * execution_row[i]).abs() / booksize;
                }
                last_real_mark[i] = Some(close_row[i]);
            }
            position[i] += delta;
            ending_position[offset + i] = position[i];

            let effective_mark = match state_row[i] {
                TradableState::Suspended => last_real_mark[i].unwrap_or(0.0),
                TradableState::OutsideParticipation | TradableState::Delisted => 0.0,
                _ => execution_row[i],
            };
            let requested_exposure = if act {
                requested_target[i] * effective_mark / booksize
            } else {
                position[i] * effective_mark / booksize
            };
            let actual_exposure = position[i] * effective_mark / booksize;
            target_exposure[offset + i] = requested_exposure;
            realized_exposure[offset + i] = actual_exposure;
            residual_exposure[offset + i] = requested_exposure - actual_exposure;
        }
        if let Some(events) = exchanges.as_deref_mut() {
            events.end_row(t, &mut position, &last_real_mark)?;
            for i in 0..n_assets {
                ending_position[offset + i] = position[i];
                if events.converted(i) {
                    realized_exposure[offset + i] = 0.0;
                    residual_exposure[offset + i] = target_exposure[offset + i];
                }
            }
        }
        gross_pnl[t] = holding_pnl[t] + trade_pnl[t];
        if let Some(events) = exchanges.as_ref() {
            gross_pnl[t] += events.terminal_pnl[t];
        }
        net_pnl[t] = gross_pnl[t] - commission[t] - slippage[t];
        returns[t] = net_pnl[t] / booksize;
        cumulative_return += returns[t];
        normalized_wealth[t] = 1.0 + cumulative_return;
        if exchanges.is_some()
            && [
                holding_pnl[t],
                trade_pnl[t],
                gross_pnl[t],
                commission[t],
                slippage[t],
                net_pnl[t],
                returns[t],
                normalized_wealth[t],
                executed_turnover[t],
            ]
            .iter()
            .any(|value| !value.is_finite())
        {
            return Err(ExecError::Internal(format!(
                "share exchange: non-finite row arithmetic at {t}"
            )));
        }
    }

    Ok(SignedFactorKernelOutput {
        normalized_wealth,
        returns,
        holding_pnl,
        trade_pnl,
        gross_pnl,
        commission,
        slippage,
        net_pnl,
        executed_turnover,
        executed_delta,
        ending_position,
        target_exposure,
        realized_exposure,
        unexecuted_target_residual_exposure: residual_exposure,
    })
}

fn exec_hash<T: serde::Serialize>(value: &T) -> Result<String, ExecError> {
    struct Writer(Sha256);
    impl std::io::Write for Writer {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.update(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut writer = Writer(Sha256::new());
    serde_json::to_writer(&mut writer, value)
        .map_err(|error| ExecError::Internal(format!("serial factor serialization: {error}")))?;
    Ok(format!("{:x}", writer.0.finalize()))
}

fn exec_vec<T>(capacity: usize, name: &str) -> Result<Vec<T>, ExecError> {
    let mut values = Vec::new();
    values.try_reserve_exact(capacity).map_err(|_| {
        ExecError::ResourceLimit(format!("{name} allocation failed for {capacity} items"))
    })?;
    Ok(values)
}

fn exec_filled<T: Clone>(length: usize, value: T, name: &str) -> Result<Vec<T>, ExecError> {
    let mut values = exec_vec(length, name)?;
    values.resize(length, value);
    Ok(values)
}

fn panel_values<'a>(
    role: &str,
    input: &'a VersionedPanelInput,
    dates: &[TradingDate],
    instruments: &[InstrumentId],
) -> Result<&'a [f64], ExecError> {
    if input.core.dates() != dates || input.core.instruments() != instruments {
        return Err(ExecError::Internal(format!(
            "serial factor {role} runtime axes do not match signed weights"
        )));
    }
    if input.version.dates != dates || input.version.instruments != instruments {
        return Err(ExecError::Internal(format!(
            "serial factor {role} version axes do not match runtime axes"
        )));
    }
    if input.version.schema_version != "panel-version.v1"
        || input.version.frequency_code != "1d"
        || input.version.market != "CN"
    {
        return Err(ExecError::Internal(format!(
            "serial factor {role} has unsupported panel version"
        )));
    }
    input
        .core
        .channel_values(0)
        .map_err(|error| ExecError::Internal(format!("serial factor {role}: {error}")))
}

fn ensure_adjusted(role: &str, version: &StablePanelVersion) -> Result<(), ExecError> {
    if !matches!(
        version.price_basis,
        StablePriceBasis::BackwardAdjusted { ref anchor } if anchor == "first_valid"
    ) {
        return Err(ExecError::Internal(format!(
            "serial factor {role} must be BackwardAdjusted(FirstValid)"
        )));
    }
    Ok(())
}

fn aggregate_exposure(
    values: &[f64],
    start: usize,
    end: usize,
    valuation: ExposureValuationEvidence,
) -> Result<ExposureFrame, ExecError> {
    let mut long = 0.0;
    let mut short = 0.0;
    for (offset, value) in values[start..end].iter().enumerate() {
        if !value.is_finite() {
            return Err(ExecError::Internal(format!(
                "serial factor exposure contains non-finite value at {}",
                start + offset
            )));
        }
        if *value >= 0.0 {
            long += value;
        } else {
            short += -*value;
        }
    }
    Ok(ExposureFrame {
        long,
        short,
        gross: long + short,
        net: long - short,
        valuation,
    })
}

fn metric(value: f64, observation_count: usize) -> AdditiveMetric {
    AdditiveMetric::Measured {
        value,
        observation_count,
    }
}

fn not_applicable(reason: AdditiveNotApplicableReason) -> AdditiveMetric {
    AdditiveMetric::NotApplicable { reason }
}

fn summarize_additive_indices(
    dates: &[TradingDate],
    measured: &[bool],
    returns: &[f64],
    turnover: &[f64],
    annualization: &CalendarAnnualization,
    eligible: impl Fn(usize) -> bool,
) -> Result<AdditiveBacktestReport, ExecError> {
    if dates.len() != measured.len()
        || dates.len() != returns.len()
        || dates.len() != turnover.len()
    {
        return Err(ExecError::Internal(
            "additive summary input axes are inconsistent".into(),
        ));
    }
    if annualization.schema_version != "calendar-annualization.v1"
        || annualization.frequency_code != "1d"
        || !annualization.periods_per_year.is_finite()
        || annualization.periods_per_year <= 0.0
    {
        return Err(ExecError::Internal(
            "additive summary annualization declaration is invalid".into(),
        ));
    }
    let selected = (0..dates.len())
        .filter(|index| measured[*index] && eligible(*index))
        .collect::<Vec<_>>();
    let measurement_fingerprint = exec_hash(&(
        "additive-measurement.v1",
        dates,
        measured,
        &selected,
        annualization.payload_fingerprint.as_str(),
    ))?;
    let n = selected.len();
    let compound_na = not_applicable(
        AdditiveNotApplicableReason::CompoundMetricUndefinedForFixedBooksizeAdditive,
    );
    if n == 0 {
        let empty = not_applicable(AdditiveNotApplicableReason::EmptyMeasuredRange);
        return Ok(AdditiveBacktestReport {
            schema_version: "additive-backtest-report.v1".into(),
            first_measured_date: None,
            last_measured_date: None,
            measurement_fingerprint,
            periods_per_year: annualization.periods_per_year,
            cumulative_return: empty.clone(),
            annualized_arithmetic_return: empty.clone(),
            annualized_volatility: empty.clone(),
            zero_rate_sharpe: empty.clone(),
            annualized_downside_deviation: empty.clone(),
            maximum_additive_drawdown: empty.clone(),
            mean_executed_turnover: empty.clone(),
            positive_return_ratio: empty,
            compound_cagr: compound_na.clone(),
            calmar_ratio: compound_na,
        });
    }
    let p = annualization.periods_per_year;
    let sum = selected.iter().map(|index| returns[*index]).sum::<f64>();
    let mean = sum / n as f64;
    let downside = (selected
        .iter()
        .map(|index| returns[*index].min(0.0).powi(2))
        .sum::<f64>()
        / n as f64)
        .sqrt()
        * p.sqrt();
    let mean_turnover = selected.iter().map(|index| turnover[*index]).sum::<f64>() / n as f64;
    let positive_ratio = selected
        .iter()
        .filter(|index| returns[**index] > 0.0)
        .count() as f64
        / n as f64;
    let mut wealth: f64 = 1.0;
    let mut peak: f64 = 1.0;
    let mut max_drawdown: f64 = 0.0;
    for index in &selected {
        wealth += returns[*index];
        peak = peak.max(wealth);
        max_drawdown = max_drawdown.max(peak - wealth);
    }
    let (volatility, sharpe) = if n < 2 {
        let na = not_applicable(AdditiveNotApplicableReason::InsufficientMeasuredObservations);
        (na.clone(), na)
    } else {
        let variance = selected
            .iter()
            .map(|index| (returns[*index] - mean).powi(2))
            .sum::<f64>()
            / (n - 1) as f64;
        let annualized_volatility = variance.sqrt() * p.sqrt();
        let vol_metric = metric(annualized_volatility, n);
        let sharpe_metric = if annualized_volatility == 0.0 {
            not_applicable(AdditiveNotApplicableReason::ZeroAnnualizedVolatility)
        } else {
            metric(mean * p / annualized_volatility, n)
        };
        (vol_metric, sharpe_metric)
    };
    Ok(AdditiveBacktestReport {
        schema_version: "additive-backtest-report.v1".into(),
        first_measured_date: selected.first().map(|index| dates[*index]),
        last_measured_date: selected.last().map(|index| dates[*index]),
        measurement_fingerprint,
        periods_per_year: p,
        cumulative_return: metric(sum, n),
        annualized_arithmetic_return: metric(mean * p, n),
        annualized_volatility: volatility,
        zero_rate_sharpe: sharpe,
        annualized_downside_deviation: metric(downside, n),
        maximum_additive_drawdown: metric(max_drawdown, n),
        mean_executed_turnover: metric(mean_turnover, n),
        positive_return_ratio: metric(positive_ratio, n),
        compound_cagr: compound_na.clone(),
        calmar_ratio: compound_na,
    })
}

#[allow(clippy::too_many_arguments)]
fn summarize_participation_frame(
    date: TradingDate,
    instruments: &[InstrumentId],
    executed_delta: &[f64],
    execution_price: &[f64],
    raw_amount: &[f64],
    participation_caliber: ParticipationCaliber,
    capacity_booksize: f64,
    return_booksize: f64,
    participation_cap: f64,
    execution_price_panel_fingerprint: &str,
    raw_amount_panel_fingerprint: &str,
) -> Result<ParticipationFrame, ExecError> {
    if executed_delta.len() != instruments.len()
        || execution_price.len() != instruments.len()
        || raw_amount.len() != instruments.len()
        || !capacity_booksize.is_finite()
        || capacity_booksize <= 0.0
        || !return_booksize.is_finite()
        || return_booksize <= 0.0
        || !participation_cap.is_finite()
        || participation_cap <= 0.0
    {
        return Err(ExecError::Internal(
            "participation frame shape/declaration mismatch".into(),
        ));
    }
    let mut maximum: Option<f64> = None;
    let mut weighted_numerator = 0.0;
    let mut total_notional = 0.0;
    let mut count_over_cap = 0;
    let mut unavailable_denominators = Vec::new();
    for (((instrument, delta), price), amount) in instruments
        .iter()
        .copied()
        .zip(executed_delta.iter().copied())
        .zip(execution_price.iter().copied())
        .zip(raw_amount.iter().copied())
    {
        if delta == 0.0 {
            continue;
        }
        if !amount.is_finite() {
            unavailable_denominators.push(ParticipationUnavailableCell {
                instrument,
                reason: ParticipationUnavailableReason::MissingRawAmount,
            });
            continue;
        }
        if amount <= 0.0 {
            unavailable_denominators.push(ParticipationUnavailableCell {
                instrument,
                reason: ParticipationUnavailableReason::NonPositiveRawAmount,
            });
            continue;
        }
        if !price.is_finite() || price <= 0.0 || !delta.is_finite() {
            return Err(ExecError::Internal(
                "participation frame traded price/delta is invalid".into(),
            ));
        }
        let notional = (delta * price).abs() * (capacity_booksize / return_booksize);
        let ratio = notional / amount;
        maximum = Some(maximum.map_or(ratio, |current| current.max(ratio)));
        weighted_numerator += notional * ratio;
        total_notional += notional;
        if ratio > participation_cap {
            count_over_cap += 1;
        }
    }
    Ok(ParticipationFrame {
        date,
        caliber: participation_caliber,
        maximum,
        notional_weighted_mean: (total_notional > 0.0)
            .then_some(weighted_numerator / total_notional),
        count_over_cap,
        unavailable_denominators,
        capacity_booksize,
        cap: participation_cap,
        execution_price_panel_fingerprint: execution_price_panel_fingerprint.into(),
        raw_amount_panel_fingerprint: raw_amount_panel_fingerprint.into(),
    })
}

/// Strict CPU T2 factor route. The accepted B13 serial recurrence is reused;
/// this wrapper supplies the versioned, signed-factor and evidence contract.
#[allow(clippy::too_many_arguments)]
pub fn run_serial_matrix(
    market: &SerialMarketInputs,
    weights: &FactorWeightMatrix,
    weight_execution: &FactorWeightExecution,
    qcut_labels: &QcutLabels,
    tradable: &DailyTradableState,
    annualization: &CalendarAnnualization,
    execution: &OrderExecutionModel,
    constraints: &TradingConstraints,
    schedule: &RebalanceSchedule,
    cost_profile: FactorCostProfile,
    exposure: &SerialExposureDecl,
    capacity_booksize: f64,
    participation_cap: f64,
    allocation_budget_bytes: u64,
) -> Result<SerialFactorResult, ExecError> {
    run_serial_matrix_impl(
        market,
        weights,
        weight_execution,
        qcut_labels,
        tradable,
        annualization,
        execution,
        constraints,
        schedule,
        cost_profile,
        exposure,
        capacity_booksize,
        participation_cap,
        allocation_budget_bytes,
        None,
    )
}

/// Explicit whole-run T2 conversion route. T1 and the v1 entry are unchanged.
#[allow(clippy::too_many_arguments)]
pub fn run_serial_matrix_share_exchange(
    market: &SerialMarketInputs,
    weights: &FactorWeightMatrix,
    weight_execution: &FactorWeightExecution,
    qcut_labels: &QcutLabels,
    tradable: &DailyTradableState,
    annualization: &CalendarAnnualization,
    execution: &OrderExecutionModel,
    constraints: &TradingConstraints,
    schedule: &RebalanceSchedule,
    cost_profile: FactorCostProfile,
    exposure: &SerialExposureDecl,
    capacity_booksize: f64,
    participation_cap: f64,
    allocation_budget_bytes: u64,
    source: &ShareExchangeSnapshot,
    scales: &DailyShareScale,
) -> Result<SerialFactorResult, ExecError> {
    run_serial_matrix_impl(
        market,
        weights,
        weight_execution,
        qcut_labels,
        tradable,
        annualization,
        execution,
        constraints,
        schedule,
        cost_profile,
        exposure,
        capacity_booksize,
        participation_cap,
        allocation_budget_bytes,
        Some((source, scales)),
    )
}

#[allow(clippy::too_many_arguments)]
fn run_serial_matrix_impl(
    market: &SerialMarketInputs,
    weights: &FactorWeightMatrix,
    weight_execution: &FactorWeightExecution,
    qcut_labels: &QcutLabels,
    tradable: &DailyTradableState,
    annualization: &CalendarAnnualization,
    execution: &OrderExecutionModel,
    constraints: &TradingConstraints,
    schedule: &RebalanceSchedule,
    cost_profile: FactorCostProfile,
    exposure: &SerialExposureDecl,
    capacity_booksize: f64,
    participation_cap: f64,
    allocation_budget_bytes: u64,
    exchange: Option<(&ShareExchangeSnapshot, &DailyShareScale)>,
) -> Result<SerialFactorResult, ExecError> {
    if allocation_budget_bytes == 0 {
        return Err(ExecError::ResourceLimit(
            "serial factor allocation_budget_bytes must be positive".into(),
        ));
    }
    if *execution
        != (OrderExecutionModel {
            benchmark: ExecutionBenchmark::CanonicalDailyVwap,
            sizing: SizingPolicy::ContinuousSizing,
        })
        || *constraints != TradingConstraints::strict_factor()
        || *schedule != RebalanceSchedule::Daily
    {
        return Err(ExecError::Internal(
            "serial factor V1 requires canonical daily VWAP, continuous sizing, strict constraints, and Daily schedule".into(),
        ));
    }
    execution.validate()?;
    let (caliber, participation_caliber) = match exposure {
        SerialExposureDecl::SignedFactor {
            caliber,
            participation_caliber,
        } => (*caliber, *participation_caliber),
    };
    if !capacity_booksize.is_finite()
        || capacity_booksize <= 0.0
        || !participation_cap.is_finite()
        || participation_cap <= 0.0
    {
        return Err(ExecError::Internal(
            "serial factor capacity booksize and participation cap must be finite positive".into(),
        ));
    }
    weights
        .validate_integrity()
        .map_err(|error| ExecError::Internal(format!("factor weight matrix invalid: {error:?}")))?;
    if weights.subject != FactorWeightSubject::LongShort
        || weights.payload_fingerprint != weight_execution.provenance.signed_panel_fingerprint
        || weights.factor_fingerprint != weight_execution.provenance.factor_instance
        || weights.qcut_label_fingerprint
            != weight_execution
                .provenance
                .qcut_label_ref
                .payload_fingerprint
    {
        return Err(ExecError::Internal(
            "serial factor weight carrier/provenance mismatch".into(),
        ));
    }
    let costs = cost_profile.resolve();
    let execution_declaration_fingerprint = factor_execution_declaration_fingerprint(
        cost_profile,
        execution,
        constraints,
        schedule,
        exposure,
        capacity_booksize,
        participation_cap,
    )?;
    weight_execution.validate_integrity()?;
    if weight_execution.provenance.lag != FactorLag::OneSession
        || weight_execution.provenance.formation_policy
            != FactorFormationPolicy::LeadingUnavailablePrefixThenFail
        || weight_execution.provenance.weight_rule_version
            != "signed-top-bottom-from-lagged-factor.v1"
    {
        return Err(ExecError::Internal(
            "unsupported signed-factor weight declaration".into(),
        ));
    }
    let expected_qcut_ref = qcut_labels.as_id();
    if weight_execution.provenance.qcut_label_ref != expected_qcut_ref
        || weight_execution.provenance.direction != qcut_labels.direction
        || weight_execution.provenance.factor_instance != qcut_labels.factor_instance
        || weight_execution.provenance.factor_value_version_seq
            != qcut_labels.factor_value_version_seq
        || weight_execution.provenance.factor_value_panel_fingerprint
            != qcut_labels.factor_value_panel_fingerprint
        || weight_execution.provenance.factor_input_panel_version
            != qcut_labels.factor_input_panel_version
    {
        return Err(ExecError::Internal(
            "signed weights do not match the supplied qcut/factor provenance".into(),
        ));
    }
    let dates = weights.dates.as_slice();
    let instruments = weights.instruments.as_slice();
    let cells = dates
        .len()
        .checked_mul(instruments.len())
        .ok_or_else(|| ExecError::Internal("serial factor D*N overflow".into()))?;
    let required_bytes = cells
        .checked_mul(std::mem::size_of::<f64>() * 20)
        .and_then(|value| value.checked_add(dates.len() * 4096))
        .ok_or_else(|| ExecError::Internal("serial factor allocation-size overflow".into()))?;
    let required_bytes = if let Some((source, scales)) = exchange {
        share_exchange_result::required_bytes(
            required_bytes,
            dates.len(),
            instruments.len(),
            source,
            scales,
        )?
    } else {
        required_bytes
    };
    if required_bytes as u64 > allocation_budget_bytes {
        return Err(ExecError::ResourceLimit(format!(
            "serial factor estimated output {required_bytes} exceeds allocation budget {allocation_budget_bytes}"
        )));
    }
    if weights.weights.len() != cells || weight_execution.row_states.len() != dates.len() {
        return Err(ExecError::Internal(
            "signed-factor weight axes/shape mismatch".into(),
        ));
    }
    if tradable.dates != dates || tradable.instruments != instruments {
        return Err(ExecError::Internal(
            "daily tradable-state axes do not match signed weights".into(),
        ));
    }
    tradable
        .validate_axes()
        .map_err(|error| ExecError::Internal(format!("daily tradable-state: {error}")))?;
    if annualization.calendar != market.close.version.calendar
        || annualization.frequency_code != market.close.version.frequency_code
    {
        return Err(ExecError::Internal(
            "annualization calendar/frequency does not match market inputs".into(),
        ));
    }
    let close = panel_values("close", &market.close, dates, instruments)?;
    let execution_price = panel_values(
        "execution_price",
        &market.execution_price,
        dates,
        instruments,
    )?;
    let sizing_price = panel_values("sizing_price", &market.sizing_price, dates, instruments)?;
    let raw_amount = panel_values("raw_amount", &market.raw_amount, dates, instruments)?;
    ensure_adjusted("close", &market.close.version)?;
    ensure_adjusted("execution_price", &market.execution_price.version)?;
    ensure_adjusted("sizing_price", &market.sizing_price.version)?;
    if !matches!(market.raw_amount.version.price_basis, StablePriceBasis::Raw) {
        return Err(ExecError::Internal(
            "serial factor raw_amount must retain Raw price basis".into(),
        ));
    }
    if market.close.version.calendar != market.execution_price.version.calendar {
        return Err(ExecError::Internal(
            "serial factor close/execution calendars are incompatible".into(),
        ));
    }
    if market.close.version.calendar != market.sizing_price.version.calendar {
        return Err(ExecError::Internal(
            "serial factor close/sizing calendars are incompatible".into(),
        ));
    }
    if market.close.version.calendar != market.raw_amount.version.calendar {
        return Err(ExecError::Internal(
            "serial factor close/raw-amount calendars are incompatible".into(),
        ));
    }
    if market.execution_price.version.fingerprint != market.sizing_price.version.fingerprint {
        return Err(ExecError::Internal(
            "serial factor canonical VWAP execution/sizing version fingerprints differ".into(),
        ));
    }
    let execution_missing = market
        .execution_price
        .core
        .channel_missing(0)
        .map_err(|error| ExecError::Internal(format!("serial factor execution_price: {error}")))?;
    let sizing_missing = market
        .sizing_price
        .core
        .channel_missing(0)
        .map_err(|error| ExecError::Internal(format!("serial factor sizing_price: {error}")))?;
    let values_differ = execution_price.len() != sizing_price.len()
        || execution_price
            .iter()
            .zip(sizing_price)
            .any(|(execution, sizing)| execution.to_bits() != sizing.to_bits());
    if values_differ || execution_missing != sizing_missing {
        return Err(ExecError::Internal(
            "serial factor canonical VWAP execution/sizing payloads differ".into(),
        ));
    }
    if let Some((source, scales)) = exchange {
        share_exchange_result::validate_inputs(source, scales, market, dates, instruments)?;
    }
    let mut states = exec_vec(cells, "tradable-state projection")?;
    for cell in &tradable.cells {
        let state = match (cell.market, cell.participation) {
            (None, ParticipationState::OutsideParticipation) => TradableState::OutsideParticipation,
            (Some(MarketTradableState::Normal), _) => TradableState::Normal,
            (Some(MarketTradableState::Suspended), _) => TradableState::Suspended,
            (Some(MarketTradableState::LimitUp), _) => TradableState::LimitUp,
            (Some(MarketTradableState::LimitDown), _) => TradableState::LimitDown,
            (Some(MarketTradableState::Delisted), _) => TradableState::Delisted,
            (None, ParticipationState::InUniverse) => {
                return Err(ExecError::Internal(
                    "daily tradable-state market/participation pair is invalid".into(),
                ));
            }
        };
        states.push(state);
    }
    let (kernel, share_exchange, mut terminal_adjustment, terminal_pnl) =
        if let Some((source, scales)) = exchange {
            let mut projection = exec_vec(cells, "share-scale projection")?;
            for t in 0..dates.len() {
                for i in 0..instruments.len() {
                    projection.push(scales.scale(t, i).unwrap_or(f64::NAN));
                }
            }
            let output = serial_matrix_signed_factor_share_exchange(
                &weights.weights,
                &weight_execution.row_states,
                close,
                execution_price,
                &states,
                dates.len(),
                instruments.len(),
                &costs,
                caliber,
                &ShareExchangeKernelInputs {
                    dates,
                    symbols: scales.symbols(),
                    source,
                    share_scales: &projection,
                    allocation_budget_bytes,
                },
            )?;
            let evidence =
                ShareExchangeEvidence::from_output(source, scales, close, &states, &output)?;
            (
                output.ordinary,
                Some(evidence),
                output.position_adjustment,
                output.terminal_pnl,
            )
        } else {
            let kernel = serial_matrix_signed_factor(
                &weights.weights,
                &weight_execution.row_states,
                close,
                execution_price,
                &states,
                dates.len(),
                instruments.len(),
                &costs,
                caliber,
            )?;
            (
                kernel,
                None,
                exec_filled(cells, 0.0, "terminal adjustments")?,
                exec_filled(dates.len(), 0.0, "terminal PnL")?,
            )
        };
    let mut measured = exec_vec(dates.len(), "measurement mask")?;
    let mut exclusion = exec_vec(dates.len(), "measurement exclusions")?;
    for state in &weight_execution.row_states {
        measured.push(*state == WeightRowState::Active);
        exclusion.push(match state {
            WeightRowState::Active => None,
            WeightRowState::NoExecution(reason) => Some(*reason),
        });
    }
    let measurement_fingerprint =
        exec_hash(&("measurement-mask.v1", dates, &measured, &exclusion))?;
    let measurement = MeasurementMask {
        dates: dates.to_vec(),
        measured,
        exclusion,
        payload_fingerprint: measurement_fingerprint,
    };

    let mut execution_prices = exec_vec(cells, "execution price trace")?;
    let mut valuation_prices = exec_vec(cells, "valuation prices")?;
    let mut valuation_kinds = exec_vec(cells, "valuation kinds")?;
    let mut valuation_source_dates = exec_vec(cells, "valuation source dates")?;
    let mut valuation_panel_versions = exec_vec(cells, "valuation panel versions")?;
    let mut valuation_adjustments = exec_vec(cells, "valuation adjustments")?;
    let mut last_real_date = exec_filled(instruments.len(), None, "last-real dates")?;
    let mut last_real_price = exec_filled(instruments.len(), None, "last-real prices")?;
    let mut target_exposure = exec_vec(dates.len(), "target exposure frames")?;
    let mut realized_exposure = exec_vec(dates.len(), "realized exposure frames")?;
    let mut residual_exposure = exec_vec(dates.len(), "residual exposure frames")?;
    let mut participation = exec_vec(dates.len(), "participation frames")?;
    let mut block_events = exec_vec(cells, "block events")?;
    let mut release_order = share_exchange
        .as_ref()
        .map(|e| (0..e.resolutions.len()).collect::<Vec<_>>())
        .unwrap_or_default();
    if let Some(evidence) = &share_exchange {
        release_order.sort_by_key(|event| evidence.resolutions[*event].predecessor);
    }
    for (t, date) in dates.iter().copied().enumerate() {
        let start = t * instruments.len();
        let end = start + instruments.len();
        let mut current_real_count = 0;
        let mut suspended_count = 0;
        let mut pending_count = 0;
        for i in 0..instruments.len() {
            let cell = start + i;
            let position = kernel.ending_position[cell];
            execution_prices
                .push((kernel.executed_delta[cell] != 0.0).then_some(execution_price[cell]));
            let current_real = matches!(
                states[cell],
                TradableState::Normal | TradableState::LimitUp | TradableState::LimitDown
            );
            if current_real {
                last_real_date[i] = Some(date);
                last_real_price[i] = Some(close[cell]);
            }
            if position == 0.0 {
                valuation_prices.push(None);
                valuation_kinds.push(None);
                valuation_source_dates.push(None);
                valuation_panel_versions.push(None);
                valuation_adjustments.push(None);
            } else if matches!(states[cell], TradableState::Suspended) {
                suspended_count += 1;
                valuation_prices.push(last_real_price[i]);
                valuation_kinds.push(Some(ValuationMarkKind::SuspendedLastReal));
                valuation_source_dates.push(last_real_date[i]);
                valuation_panel_versions.push(Some(market.close.version.fingerprint.clone()));
                valuation_adjustments.push(Some(market.close.version.fingerprint.clone()));
            } else if matches!(states[cell], TradableState::Delisted) {
                pending_count += 1;
                valuation_prices.push(last_real_price[i]);
                valuation_kinds.push(Some(ValuationMarkKind::PendingTerminalLastReal));
                valuation_source_dates.push(last_real_date[i]);
                valuation_panel_versions.push(Some(market.close.version.fingerprint.clone()));
                valuation_adjustments.push(Some(market.close.version.fingerprint.clone()));
            } else {
                current_real_count += 1;
                valuation_prices.push(Some(close[cell]));
                valuation_kinds.push(Some(ValuationMarkKind::CurrentReal));
                valuation_source_dates.push(Some(date));
                valuation_panel_versions.push(Some(market.close.version.fingerprint.clone()));
                valuation_adjustments.push(Some(market.close.version.fingerprint.clone()));
            }
            let mut previous = if t == 0 {
                0.0
            } else {
                kernel.ending_position[cell - instruments.len()]
            };
            if let Some(evidence) = &share_exchange {
                for event in &release_order {
                    let r = &evidence.resolutions[*event];
                    if r.release_row == Some(t) && r.successor == i {
                        previous += r.successor_quantity.expect("kernel release quantity");
                    }
                }
            }
            let requested = if weight_execution.row_states[t] != WeightRowState::Active
                || share_exchange.as_ref().is_some_and(|e| {
                    e.resolutions
                        .iter()
                        .any(|r| r.predecessor == i && r.conversion_row < t)
                })
                || matches!(
                    states[cell],
                    TradableState::OutsideParticipation | TradableState::Delisted
                )
                || (matches!(states[cell], TradableState::Suspended)
                    && last_real_price[i].is_none()
                    && previous == 0.0
                    && position == 0.0
                    && kernel.executed_delta[cell] == 0.0)
            {
                0.0
            } else {
                if matches!(states[cell], TradableState::Suspended) && weights.weights[cell] == 0.0
                {
                    -previous
                } else {
                    let requested_price = if matches!(states[cell], TradableState::Suspended) {
                        last_real_price[i].ok_or_else(|| {
                            ExecError::Internal(format!(
                                "serial factor suspended target has no prior real mark (t={t}, i={i})"
                            ))
                        })?
                    } else {
                        execution_price[cell]
                    };
                    caliber.booksize * weights.weights[cell] / requested_price - previous
                }
            };
            if requested != kernel.executed_delta[cell] {
                let reason = match states[cell] {
                    TradableState::Suspended => Some(SerialBlockReason::Suspended),
                    TradableState::LimitUp if requested > 0.0 => {
                        Some(SerialBlockReason::LimitUpBuyOrCover)
                    }
                    TradableState::LimitDown if requested < 0.0 => {
                        Some(SerialBlockReason::LimitDownSellOrShort)
                    }
                    _ => None,
                };
                if let Some(reason) = reason {
                    block_events.push(SerialBlockEvent {
                        date,
                        instrument: instruments[i],
                        requested_delta: requested,
                        executed_delta: kernel.executed_delta[cell],
                        reason,
                    });
                }
            }
        }
        let valuation_mark_fingerprint = exec_hash(&(
            date,
            &valuation_prices[start..end],
            &valuation_kinds[start..end],
            &valuation_source_dates[start..end],
        ))?;
        let valuation = ExposureValuationEvidence {
            current_real_count,
            suspended_last_real_count: suspended_count,
            pending_terminal_last_real_count: pending_count,
            valuation_mark_fingerprint,
        };
        target_exposure.push(aggregate_exposure(
            &kernel.target_exposure,
            start,
            end,
            valuation.clone(),
        )?);
        realized_exposure.push(aggregate_exposure(
            &kernel.realized_exposure,
            start,
            end,
            valuation.clone(),
        )?);
        residual_exposure.push(aggregate_exposure(
            &kernel.unexecuted_target_residual_exposure,
            start,
            end,
            valuation,
        )?);

        participation.push(summarize_participation_frame(
            date,
            instruments,
            &kernel.executed_delta[start..end],
            &execution_price[start..end],
            &raw_amount[start..end],
            participation_caliber,
            capacity_booksize,
            caliber.booksize,
            participation_cap,
            &market.execution_price.version.fingerprint,
            &market.raw_amount.version.fingerprint,
        )?);
    }
    let valuation_marks = ValuationMarks {
        dates: dates.to_vec(),
        instruments: instruments.to_vec(),
        prices: valuation_prices,
        kinds: valuation_kinds,
        source_dates: valuation_source_dates,
        panel_version_fingerprints: valuation_panel_versions,
        adjustment_lineage_fingerprints: valuation_adjustments,
        payload_fingerprint: String::new(),
    };
    let mut valuation_marks = valuation_marks;
    valuation_marks.payload_fingerprint = valuation_marks.computed_payload_fingerprint()?;
    let mut executed_delta = ExecutedDelta {
        dates: dates.to_vec(),
        instruments: instruments.to_vec(),
        quantities: kernel.executed_delta.clone(),
        execution_prices,
        payload_fingerprint: String::new(),
    };
    executed_delta.payload_fingerprint = executed_delta.computed_payload_fingerprint()?;
    let mut terminal_position_adjustment = PositionAdjustment {
        dates: dates.to_vec(),
        instruments: instruments.to_vec(),
        quantities: std::mem::take(&mut terminal_adjustment),
        payload_fingerprint: String::new(),
    };
    terminal_position_adjustment.payload_fingerprint = exec_hash(&(
        &terminal_position_adjustment.dates,
        &terminal_position_adjustment.instruments,
        &terminal_position_adjustment.quantities,
    ))?;
    let mut ending_position = PositionTrace {
        dates: dates.to_vec(),
        instruments: instruments.to_vec(),
        quantities: kernel.ending_position.clone(),
        payload_fingerprint: String::new(),
    };
    ending_position.payload_fingerprint = ending_position.computed_payload_fingerprint()?;
    let input_versions_fingerprint = exec_hash(&(
        &market.close.version,
        &market.execution_price.version,
        &market.sizing_price.version,
        &weight_execution.provenance,
        &market.raw_amount.version,
        tradable.payload_fingerprint.as_str(),
    ))?;
    let input_versions = SerialInputVersions {
        close: market.close.version.clone(),
        execution_price: market.execution_price.version.clone(),
        sizing_price: market.sizing_price.version.clone(),
        signed_weights: weight_execution.provenance.clone(),
        raw_amount: market.raw_amount.version.clone(),
        state_payload_fingerprint: tradable.payload_fingerprint.clone(),
        fingerprint: input_versions_fingerprint,
    };
    let performance = summarize_additive_indices(
        dates,
        &measurement.measured,
        &kernel.returns,
        &kernel.executed_turnover,
        annualization,
        |_| true,
    )?;
    let mut result = SerialFactorResult {
        schema_version: if share_exchange
            .as_ref()
            .is_some_and(|e| e.source.schema_version() == 2)
        {
            "serial-factor-result.v3"
        } else if share_exchange.is_some() {
            "serial-factor-result.v2"
        } else {
            "serial-factor-result.v1"
        }
        .into(),
        semantics_version: if share_exchange
            .as_ref()
            .is_some_and(|e| e.source.schema_version() == 2)
        {
            "serial-signed-factor-share-exchange.v2"
        } else if share_exchange.is_some() {
            "serial-signed-factor-share-exchange.v1"
        } else {
            "serial-signed-factor.v1"
        }
        .into(),
        caliber,
        participation_caliber,
        dates: dates.to_vec(),
        instruments: instruments.to_vec(),
        measurement,
        annualization: annualization.clone(),
        input_versions,
        qcut_label_ref: expected_qcut_ref,
        execution_declaration_fingerprint,
        max_task_allocation_bytes: allocation_budget_bytes,
        normalized_wealth: kernel.normalized_wealth,
        returns: kernel.returns,
        holding_pnl: kernel.holding_pnl,
        trade_pnl: kernel.trade_pnl,
        terminal_pnl,
        gross_pnl: kernel.gross_pnl,
        commission: kernel.commission,
        slippage: kernel.slippage,
        net_pnl: kernel.net_pnl,
        executed_turnover: kernel.executed_turnover,
        executed_delta,
        terminal_position_adjustment,
        ending_position,
        valuation_marks,
        target_exposure,
        realized_exposure,
        unexecuted_target_residual_exposure: residual_exposure,
        participation,
        block_events,
        delisting_resolutions: Vec::new(),
        denominator_flag: DenominatorFlag::FixedBooksizeValidated,
        performance,
        share_exchange,
        payload_fingerprint: String::new(),
    };
    result.payload_fingerprint = exec_hash(&result)?;
    Ok(result)
}

pub fn summarize_additive_range(
    result: &SerialFactorResult,
    range: DateRange,
) -> Result<AdditiveBacktestReport, ExecError> {
    let first = result
        .dates
        .iter()
        .position(|date| *date == TradingDate::from(range.start()))
        .ok_or_else(|| ExecError::Internal("additive range start is not on axis".into()))?;
    let last = result
        .dates
        .iter()
        .position(|date| *date == TradingDate::from(range.end()))
        .ok_or_else(|| ExecError::Internal("additive range end is not on axis".into()))?;
    if first > last {
        return Err(ExecError::Internal(
            "additive range is not a contiguous forward interval".into(),
        ));
    }
    summarize_additive_indices(
        &result.dates,
        &result.measurement.measured,
        &result.returns,
        &result.executed_turnover,
        &result.annualization,
        |index| (first..=last).contains(&index),
    )
}

/// SerialMatrix T2 kernel (algo:research-cv#A-16 flow, verbatim semantics):
/// schedule gate → sizing with blocking sets → PinAndRedistribute → final
/// blocking re-check (zeroes only) → no-exec gate → cost legs → two-leg
/// PnL → `ret = pnl / open_asset` → turnover → position/equity
/// mark-to-market update. Under the default upstream-lagged W contract,
/// panel day 0 carries no target and never executes: effective
/// no-execution days `eff_warmup = max(1, warmup_days)` (cr-071a, Ethan
/// ruling 2026-08-19 — SUPERSEDES cr-071 R4); the v11 same-day-execution
/// declaration (`same_day_execution_declared`, R3-b carrier: upstream
/// explicitly declares "weights formed only from pre-open data") lifts the
/// day-0 bar, leaving `eff_warmup = warmup_days`. A nonzero W row inside
/// the effective no-exec span = assembly Err (R3-c, exact-0.0 comparison —
/// upstream must zero explicitly). Booksize ≡ 1 canonical (I-61).
///
/// Inputs ride the cr-060 flat row-major carrier discipline (E-1): `w`,
/// `close`, `sizing_price`, `execution_price` are `n × n_assets` row-major
/// `f64` slices with exact-equal axes (single market / single calendar,
/// I-47 discipline); `tradable_state` is the discrete state matrix.
/// `sizing_price` is required under `FixedAtDecision` and ignored under
/// `ContinuousSizing` (sizing = realized benchmark). Prices follow the
/// single f64-NaN gap policy: gaps are forward-filled at input construction
/// from the last available close (temporary suspension only; no history =
/// Err); present-but-invalid (non-finite or non-positive) values = Err.
/// `W` missing (NaN) = Err; `W[i] < 0` = Err (long-only, E-8); `ΣW[t] = 1`
/// within relative 1e-6 per active day unless `sigma_w_waiver` is declared
/// (no-exec rows are exactly zero per R3-c, so the ΣW check binds active
/// days only). Under a declared waiver the sizing budget anchor is the
/// constant booksize (`equity_sizing := booksize`, step 1b; the undeployed
/// fraction is cash semantics — cr-071a, design spec ).
#[allow(clippy::too_many_arguments)]
// kernel context = the full A-16 input set (E-1 roles + cost/execution/schedule/warmup/ε + ΣW waiver + same-day declaration); a struct would obscure the A-16 signature mapping
pub fn serial_matrix_t2(
    w: &[f64],
    close: &[f64],
    sizing_price: Option<&[f64]>,
    execution_price: &[f64],
    tradable_state: &[TradableState],
    n: usize,
    n_assets: usize,
    cost: &MatrixCostDecl,
    execution: &OrderExecutionModel,
    schedule: &RebalanceSchedule,
    warmup_days: usize,
    epsilon: f64,
    sigma_w_waiver: bool,
    same_day_execution_declared: bool,
) -> Result<SerialMatrixOutput, ExecError> {
    // Canonical booksize ≡ 1 (tiers §2 Tier-2 weight unit, I-61).
    serial_matrix_t2_scaled(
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
        1.0,
    )
}

type ControlledDecision<'a> = dyn FnMut(usize, &[f64]) -> Result<Vec<f64>, ExecError> + 'a;

#[derive(Debug, Default, serde::Serialize)]
pub struct ControlledMatrixTrace {
    pub targets: Vec<f64>,
    pub previous_weights: Vec<f64>,
    pub positions: Vec<f64>,
    pub deltas: Vec<f64>,
    pub opening_value: Vec<f64>,
    pub buy_notional: Vec<f64>,
    pub sell_notional: Vec<f64>,
    pub gross_pnl: Vec<f64>,
}

impl ControlledMatrixTrace {
    pub fn with_capacity(dates: usize, assets: usize) -> Self {
        Self {
            targets: Vec::with_capacity(dates * assets),
            previous_weights: Vec::with_capacity(dates * assets),
            positions: Vec::with_capacity(dates * assets),
            deltas: Vec::with_capacity(dates * assets),
            opening_value: Vec::with_capacity(dates),
            buy_notional: Vec::with_capacity(dates),
            sell_notional: Vec::with_capacity(dates),
            gross_pnl: Vec::with_capacity(dates),
        }
    }

    pub fn append_chunk(&mut self, other: &Self, skip: usize, assets: usize) {
        self.targets
            .extend_from_slice(&other.targets[skip * assets..]);
        self.previous_weights
            .extend_from_slice(&other.previous_weights[skip * assets..]);
        self.positions
            .extend_from_slice(&other.positions[skip * assets..]);
        self.deltas
            .extend_from_slice(&other.deltas[skip * assets..]);
        self.opening_value
            .extend_from_slice(&other.opening_value[skip..]);
        self.buy_notional
            .extend_from_slice(&other.buy_notional[skip..]);
        self.sell_notional
            .extend_from_slice(&other.sell_notional[skip..]);
        self.gross_pnl.extend_from_slice(&other.gross_pnl[skip..]);
    }
}

// The original uninterrupted entry is retained solely as the regression anchor.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub fn serial_matrix_controlled(
    close: &[f64],
    execution_price: &[f64],
    tradable_state: &[TradableState],
    n: usize,
    n_assets: usize,
    cost: &MatrixCostDecl,
    decision: &mut ControlledDecision<'_>,
) -> Result<(SerialMatrixOutput, ControlledMatrixTrace), ExecError> {
    if n < 3 {
        return Err(ExecError::Internal(
            "controlled execution needs three dates".into(),
        ));
    }
    controlled_matrix_core(
        close,
        execution_price,
        tradable_state,
        n,
        n_assets,
        cost,
        decision,
        None,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn controlled_matrix_core(
    close: &[f64],
    execution_price: &[f64],
    tradable_state: &[TradableState],
    n: usize,
    n_assets: usize,
    cost: &MatrixCostDecl,
    decision: &mut ControlledDecision<'_>,
    carry: Option<&mut ControlledCarry>,
    events: Option<&mut ControlledExchangeRuntime<'_>>,
) -> Result<(SerialMatrixOutput, ControlledMatrixTrace), ExecError> {
    let cells = n
        .checked_mul(n_assets)
        .ok_or_else(|| ExecError::Internal("controlled axes overflow".into()))?;
    if n < 2
        || n_assets < 2
        || close.len() != cells
        || execution_price.len() != cells
        || tradable_state.len() != cells
        || (events.is_none()
            && (close
                .iter()
                .chain(execution_price)
                .any(|v| !v.is_finite() || *v <= 0.0)
                || tradable_state.iter().any(|v| {
                    !matches!(
                        v,
                        TradableState::Normal
                            | TradableState::Suspended
                            | TradableState::LimitUp
                            | TradableState::LimitDown
                    )
                })))
    {
        return Err(ExecError::Internal(
            "controlled execution requires complete qualified prices and states".into(),
        ));
    }
    let mut sizing = Vec::with_capacity(cells);
    sizing.extend_from_slice(&close[..n_assets]);
    sizing.extend_from_slice(&close[..cells - n_assets]);
    let weights = vec![0.0; cells];
    let execution = OrderExecutionModel {
        sizing: SizingPolicy::FixedAtDecision,
        benchmark: ExecutionBenchmark::CanonicalDailyVwap,
    };
    let mut trace = ControlledMatrixTrace::with_capacity(n, n_assets);
    let out = serial_matrix_t2_core(
        &weights,
        close,
        Some(&sizing),
        execution_price,
        tradable_state,
        n,
        n_assets,
        cost,
        None,
        &execution,
        &RebalanceSchedule::Daily,
        1,
        DEFAULT_EPSILON,
        false,
        false,
        1.0,
        Some(decision),
        Some(&mut trace),
        carry,
        events,
        None,
        None,
    )?;
    Ok((out, trace))
}

/// Long-only T2 kernel with an optional per-day PIT cost schedule.
#[allow(clippy::too_many_arguments)]
pub fn serial_matrix_t2_with_cost_schedule(
    w: &[f64],
    close: &[f64],
    sizing_price: Option<&[f64]>,
    execution_price: &[f64],
    tradable_state: &[TradableState],
    n: usize,
    n_assets: usize,
    cost: &MatrixCostDecl,
    daily_costs: Option<&[MatrixCostDecl]>,
    execution: &OrderExecutionModel,
    schedule: &RebalanceSchedule,
    warmup_days: usize,
    epsilon: f64,
    sigma_w_waiver: bool,
    same_day_execution_declared: bool,
) -> Result<SerialMatrixOutput, ExecError> {
    serial_matrix_t2_core(
        w,
        close,
        sizing_price,
        execution_price,
        tradable_state,
        n,
        n_assets,
        cost,
        daily_costs,
        execution,
        schedule,
        warmup_days,
        epsilon,
        sigma_w_waiver,
        same_day_execution_declared,
        1.0,
        None,
        None,
        None,
        None,
        None,
        None,
    )
}

/// Long-only T2 kernel with optional per-day PIT cost schedule and `skip_rebalance` mask (AF-118).
#[allow(clippy::too_many_arguments)]
pub fn serial_matrix_t2_with_cost_schedule_and_skip(
    w: &[f64],
    close: &[f64],
    sizing_price: Option<&[f64]>,
    execution_price: &[f64],
    tradable_state: &[TradableState],
    n: usize,
    n_assets: usize,
    cost: &MatrixCostDecl,
    daily_costs: Option<&[MatrixCostDecl]>,
    execution: &OrderExecutionModel,
    schedule: &RebalanceSchedule,
    warmup_days: usize,
    epsilon: f64,
    sigma_w_waiver: bool,
    same_day_execution_declared: bool,
    skip_rebalance: Option<&[bool]>,
) -> Result<SerialMatrixOutput, ExecError> {
    serial_matrix_t2_core(
        w,
        close,
        sizing_price,
        execution_price,
        tradable_state,
        n,
        n_assets,
        cost,
        daily_costs,
        execution,
        schedule,
        warmup_days,
        epsilon,
        sigma_w_waiver,
        same_day_execution_declared,
        1.0,
        None,
        None,
        None,
        None,
        None,
        skip_rebalance,
    )
}

/// Single-pass long-only T2 kernel emitting exact gross and net series
/// simultaneously (CR-206 `D-4`, `pub` internal seam).
#[allow(clippy::too_many_arguments)]
pub fn serial_matrix_t2_with_cost_schedule_gross(
    w: &[f64],
    close: &[f64],
    sizing_price: Option<&[f64]>,
    execution_price: &[f64],
    tradable_state: &[TradableState],
    n: usize,
    n_assets: usize,
    cost: &MatrixCostDecl,
    daily_costs: Option<&[MatrixCostDecl]>,
    execution: &OrderExecutionModel,
    schedule: &RebalanceSchedule,
    warmup_days: usize,
    epsilon: f64,
    sigma_w_waiver: bool,
    same_day_execution_declared: bool,
) -> Result<SerialMatrixGrossNetOutput, ExecError> {
    serial_matrix_t2_with_cost_schedule_gross_and_skip(
        w,
        close,
        sizing_price,
        execution_price,
        tradable_state,
        n,
        n_assets,
        cost,
        daily_costs,
        execution,
        schedule,
        warmup_days,
        epsilon,
        sigma_w_waiver,
        same_day_execution_declared,
        None,
    )
}

/// Single-pass long-only T2 kernel emitting exact gross and net series simultaneously,
/// with optional `skip_rebalance` cadence mask (AF-118).
#[allow(clippy::too_many_arguments)]
pub fn serial_matrix_t2_with_cost_schedule_gross_and_skip(
    w: &[f64],
    close: &[f64],
    sizing_price: Option<&[f64]>,
    execution_price: &[f64],
    tradable_state: &[TradableState],
    n: usize,
    n_assets: usize,
    cost: &MatrixCostDecl,
    daily_costs: Option<&[MatrixCostDecl]>,
    execution: &OrderExecutionModel,
    schedule: &RebalanceSchedule,
    warmup_days: usize,
    epsilon: f64,
    sigma_w_waiver: bool,
    same_day_execution_declared: bool,
    skip_rebalance: Option<&[bool]>,
) -> Result<SerialMatrixGrossNetOutput, ExecError> {
    let mut gross_ret = vec![0.0; n];
    let mut gross_pnl = vec![0.0; n];
    let net = serial_matrix_t2_core(
        w,
        close,
        sizing_price,
        execution_price,
        tradable_state,
        n,
        n_assets,
        cost,
        daily_costs,
        execution,
        schedule,
        warmup_days,
        epsilon,
        sigma_w_waiver,
        same_day_execution_declared,
        1.0,
        None,
        None,
        None,
        None,
        Some((&mut gross_ret, &mut gross_pnl)),
        skip_rebalance,
    )?;
    Ok(SerialMatrixGrossNetOutput {
        net,
        gross_ret,
        gross_pnl,
    })
}

/// Inner kernel with an explicit booksize. The public surface fixes
/// booksize ≡ 1 (I-61 canonical); the scaled form exists solely to
/// demonstrate the booksize-invariance identity in the golden tests (the
/// same proportional `W` at booksize `2^k` scales every position/PNL/equity
/// value exactly, leaving `ret`/`turnover` bitwise identical).
#[allow(clippy::too_many_arguments)]
// kernel context = the full A-16 input set + the I-61 booksize knob; see serial_matrix_t2
fn serial_matrix_t2_scaled(
    w: &[f64],
    close: &[f64],
    sizing_price: Option<&[f64]>,
    execution_price: &[f64],
    tradable_state: &[TradableState],
    n: usize,
    n_assets: usize,
    cost: &MatrixCostDecl,
    execution: &OrderExecutionModel,
    schedule: &RebalanceSchedule,
    warmup_days: usize,
    epsilon: f64,
    sigma_w_waiver: bool,
    same_day_execution_declared: bool,
    booksize: f64,
) -> Result<SerialMatrixOutput, ExecError> {
    serial_matrix_t2_core(
        w,
        close,
        sizing_price,
        execution_price,
        tradable_state,
        n,
        n_assets,
        cost,
        None,
        execution,
        schedule,
        warmup_days,
        epsilon,
        sigma_w_waiver,
        same_day_execution_declared,
        booksize,
        None,
        None,
        None,
        None,
        None,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn serial_matrix_t2_core(
    w: &[f64],
    close: &[f64],
    sizing_price: Option<&[f64]>,
    execution_price: &[f64],
    tradable_state: &[TradableState],
    n: usize,
    n_assets: usize,
    cost: &MatrixCostDecl,
    daily_costs: Option<&[MatrixCostDecl]>,
    execution: &OrderExecutionModel,
    schedule: &RebalanceSchedule,
    warmup_days: usize,
    epsilon: f64,
    sigma_w_waiver: bool,
    same_day_execution_declared: bool,
    booksize: f64,
    mut decision: Option<&mut ControlledDecision<'_>>,
    mut trace: Option<&mut ControlledMatrixTrace>,
    mut carry: Option<&mut ControlledCarry>,
    mut events: Option<&mut ControlledExchangeRuntime<'_>>,
    mut gross_out: Option<(&mut Vec<f64>, &mut Vec<f64>)>,
    skip_rebalance: Option<&[bool]>,
) -> Result<SerialMatrixOutput, ExecError> {
    // ------------------------------------------------------------------
    // Construction-time validation (E-9/E-12 fail-closed; NO runtime
    // silent degradation).
    // ------------------------------------------------------------------
    if n == 0 || n_assets == 0 {
        return Err(ExecError::Internal(
            "serial_matrix: empty axes (dates/instruments)".into(),
        ));
    }
    if let Some(skip) = skip_rebalance
        && skip.len() != n
    {
        return Err(ExecError::Internal(format!(
            "serial_matrix: skip_rebalance has {} rows, expected {n}",
            skip.len()
        )));
    }
    let cells = n * n_assets;
    for (role, slice) in [
        ("W", w),
        ("close", close),
        ("execution_price", execution_price),
    ] {
        if slice.len() != cells {
            return Err(ExecError::Internal(format!(
                "serial_matrix: {role} must be n_dates × n_instruments (got {} cells, want {cells})",
                slice.len()
            )));
        }
    }
    if tradable_state.len() != cells {
        // Missing tradable state = Err (E-4/I-53): never filled, never
        // defaults to Normal.
        return Err(ExecError::Internal(format!(
            "serial_matrix: tradable_state must be n_dates × n_instruments (got {} cells, want {cells})",
            tradable_state.len()
        )));
    }
    execution.validate()?;
    let continuous = matches!(execution.sizing, SizingPolicy::ContinuousSizing);
    let sizing_price = match (continuous, sizing_price) {
        (false, Some(s)) => {
            if s.len() != cells {
                return Err(ExecError::Internal(format!(
                    "serial_matrix: sizing_price must be n_dates × n_instruments (got {} cells, want {cells})",
                    s.len()
                )));
            }
            Some(s)
        }
        (false, None) => {
            // Required role missing (E-1): default = prev_close is a
            // DATA-LAYER derivation; the executor consumes the explicit
            // matrix and never derives it.
            return Err(ExecError::Internal(
                "serial_matrix: sizing_price is required under FixedAtDecision (E-1)".into(),
            ));
        }
        // Ignored under ContinuousSizing (E-1); validated for axis shape
        // only when supplied.
        (true, Some(s)) => {
            if s.len() != cells {
                return Err(ExecError::Internal(format!(
                    "serial_matrix: sizing_price must be n_dates × n_instruments (got {} cells, want {cells})",
                    s.len()
                )));
            }
            Some(s)
        }
        (true, None) => None,
    };
    if let RebalanceSchedule::Sparse { threshold } = schedule
        && (!threshold.is_finite() || *threshold < 0.0)
    {
        return Err(ExecError::Internal(format!(
            "serial_matrix: Sparse threshold must be finite non-negative (got {threshold})"
        )));
    }
    if !epsilon.is_finite() || epsilon <= 0.0 {
        return Err(ExecError::Internal(format!(
            "serial_matrix: epsilon must be finite positive (got {epsilon})"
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
                "serial_matrix: {name} must be finite non-negative (got {v})"
            )));
        }
    }
    if let Some(day_schedule) = daily_costs {
        if day_schedule.len() != n {
            return Err(ExecError::Internal(format!(
                "serial_matrix: daily_costs has {} rows, expected {n}",
                day_schedule.len()
            )));
        }
        for (t, day_cost) in day_schedule.iter().enumerate() {
            for (name, v) in [
                ("buy_fee", day_cost.buy_fee),
                ("sell_fee", day_cost.sell_fee),
                ("buy_slippage", day_cost.buy_slippage),
                ("sell_slippage", day_cost.sell_slippage),
            ] {
                if !v.is_finite() || v < 0.0 {
                    return Err(ExecError::Internal(format!(
                        "serial_matrix: daily_costs[{t}].{name} must be finite non-negative (got {v})"
                    )));
                }
            }
        }
    }
    // cr-071a day-0/warmup gate (design spec — supersedes
    // cr-071 R4): under the default upstream-lagged W contract, panel day 0
    // carries no target and never executes — effective no-execution days
    // eff_warmup = max(1, warmup_days) (R3-a). The v11 same-day-execution
    // declaration ("weights formed only from pre-open data", R3-b) lifts
    // the day-0 bar: eff_warmup = warmup_days.
    let eff_warmup = if same_day_execution_declared {
        warmup_days
    } else {
        warmup_days.max(1)
    };
    // W: missing (NaN) = Err, never filled; long-only W[i] ≥ 0 (E-8);
    // ΣW[t] = 1 within relative 1e-6 per ACTIVE day unless the declared
    // waiver (E-8/I-65; time-varying ΣW = self-carried timing exposure).
    // R3-c (cr-071a, design spec ): a nonzero W row inside the
    // effective no-exec span = assembly Err — exact-0.0 comparison, no
    // tolerance (the fingerprint of an unlagged/lookahead-shaped upstream
    // panel; upstream must zero explicitly). Composition: no-exec rows are
    // exactly zero by R3-c, so the ΣW = 1 check binds active days only.
    for (t, row) in w
        .chunks_exact(n_assets)
        .enumerate()
        .filter(|_| decision.is_none())
    {
        let mut sum = 0.0;
        let mut nonzero = 0usize;
        for (i, v) in row.iter().enumerate() {
            if v.is_nan() {
                return Err(ExecError::Internal(format!(
                    "serial_matrix: W missing = Err, never filled (t={t}, i={i})"
                )));
            }
            if !v.is_finite() || *v < 0.0 {
                return Err(ExecError::Internal(format!(
                    "serial_matrix: W must be finite non-negative under long-only (t={t}, i={i}, got {v})"
                )));
            }
            if *v != 0.0 {
                nonzero += 1;
            }
            sum += v;
        }
        if t < eff_warmup {
            if nonzero > 0 {
                return Err(ExecError::Internal(format!(
                    "serial_matrix: nonzero W row inside the no-execution span (t={t}, {nonzero} nonzero cells; exact-0.0 required — unlagged/lookahead-shaped upstream panel, cr-071a R3-c)"
                )));
            }
        } else if !sigma_w_waiver
            && !skip_rebalance.is_some_and(|s| s[t])
            && (sum - 1.0).abs() > SIGMA_W_REL_TOL
        {
            return Err(ExecError::Internal(format!(
                "serial_matrix: ΣW[t] = 1 required within relative 1e-6 (t={t}, ΣW={sum}); a time-varying ΣW requires the declared waiver (E-8)"
            )));
        }
    }
    // Price gaps (temporary suspension only) are forward-filled at input
    // construction from the last available close; no history = Err
    // (E-12/I-66).
    let close_f = if events.is_some() {
        close.to_vec()
    } else {
        forward_fill(close, close, n, n_assets, "close")?
    };
    let exec_f = if events.is_some() {
        execution_price.to_vec()
    } else {
        forward_fill(execution_price, close, n, n_assets, "execution_price")?
    };
    // Sizing frame: the explicit (filled) sizing price under
    // FixedAtDecision; the realized benchmark under ContinuousSizing (E-2).
    let sizing_f = match sizing_price {
        Some(s) if !continuous => {
            if events.is_some() {
                s.to_vec()
            } else {
                forward_fill(s, close, n, n_assets, "sizing_price")?
            }
        }
        _ => exec_f.clone(),
    };

    // ------------------------------------------------------------------
    // A-16 serial day loop (dates serial, intra-day vectorized, fixed
    // asset summation order).
    // ------------------------------------------------------------------
    let mut ret = vec![0.0; n];
    let mut pnl = vec![0.0; n];
    let mut turnover = vec![0.0; n];
    // position[t−1]; position[−1] ≡ 0 and equity[−1] = 0 (R4).
    let mut position = carry
        .as_ref()
        .map_or_else(|| vec![0.0; n_assets], |s| s.positions.clone());
    let mut equity_prev = carry.as_ref().map_or(0.0, |s| s.equity);
    let mut delta = vec![0.0; n_assets];
    let mut holding_w = vec![0.0; n_assets];
    let mut blocked = vec![false; n_assets];
    for t in 0..n {
        let row = t * n_assets;
        let static_row = &w[row..row + n_assets];
        let s_row = &sizing_f[row..row + n_assets];
        let x_row = &exec_f[row..row + n_assets];
        let c_row = &close_f[row..row + n_assets];
        let st_row = &tradable_state[row..row + n_assets];

        if let Some(event) = events.as_deref_mut() {
            event.begin(t, &mut position, c_row, st_row)?;
        }
        let s_row = events
            .as_ref()
            .map_or(s_row, |event| event.reference.as_slice());

        // Step-1b budget frame (reference price = sizing_price; suspended/
        // blocked holdings valued at the filled price = last available
        // close). The same frame feeds the Sparse estimator (A-16 step 0).
        let mut equity_sizing = 0.0;
        for i in 0..n_assets {
            if let Some(event) = events.as_ref() {
                let free = position[i] - event.locked_quantity[i];
                if free != 0.0 {
                    if !s_row[i].is_finite() || s_row[i] <= 0.0 {
                        return Err(ExecError::Internal(
                            "controlled holding lacks prior sizing mark".into(),
                        ));
                    }
                    equity_sizing += free * s_row[i];
                }
                equity_sizing += event.locked_value[i] + event.pending_value[i];
            } else {
                equity_sizing += position[i] * s_row[i];
            }
        }
        if equity_sizing == 0.0 {
            // No-holding fallback = capital ≡ booksize (the first active
            // day hits this).
            equity_sizing = booksize;
        }
        if sigma_w_waiver {
            // cr-071a waiver sizing anchor (design spec ):
            // under a declared ΣW waiver the budget anchor is the CONSTANT
            // booksize — the undeployed fraction is cash semantics and
            // must not compound into the anchor (geometric de-investment
            // was never a design). No-waiver path byte-identical.
            equity_sizing = booksize;
        }
        for i in 0..n_assets {
            holding_w[i] = if let Some(event) = events.as_ref() {
                let free = position[i] - event.locked_quantity[i];
                let value = if free == 0.0 { 0.0 } else { free * s_row[i] };
                (value + event.locked_value[i] + event.pending_value[i]) / equity_sizing
            } else {
                position[i] * s_row[i] / equity_sizing
            };
        }

        let dynamic_row;
        let w_row = if let Some(callback) = decision.as_deref_mut() {
            if t >= eff_warmup {
                dynamic_row = callback(t, &holding_w)?;
                if dynamic_row.len() != n_assets
                    || dynamic_row.iter().any(|v| !v.is_finite() || *v < 0.0)
                    || (dynamic_row.iter().sum::<f64>() - 1.0).abs() > SIGMA_W_REL_TOL
                {
                    return Err(ExecError::Internal("invalid controlled target row".into()));
                }
                &dynamic_row
            } else {
                static_row
            }
        } else {
            static_row
        };
        if let Some(event) = events.as_ref() {
            for (i, &weight) in w_row.iter().enumerate() {
                event.target_allowed(i, weight)?;
            }
        }
        if let Some(audit) = trace.as_deref_mut() {
            audit.targets.extend_from_slice(w_row);
            audit.previous_weights.extend_from_slice(&holding_w);
        }

        // Step 0: schedule gate. Non-action days: delta ≡ 0, positions
        // drift naturally (steps 1–3 skipped; the two-leg PnL still runs).
        let skip_today = skip_rebalance.is_some_and(|s| s[t]);
        let act = if skip_today {
            false
        } else {
            match schedule {
                RebalanceSchedule::Daily => true,
                RebalanceSchedule::Sparse { threshold } => {
                    if t == 0 {
                        // First day: no previous row, always executes.
                        true
                    } else {
                        let prev_row = &w[row - n_assets..row];
                        let mut row_changed = false;
                        let mut est = 0.0;
                        for i in 0..n_assets {
                            if w_row[i] != prev_row[i] {
                                row_changed = true;
                            }
                            est += (w_row[i] - holding_w[i]).abs();
                        }
                        row_changed || est / 2.0 >= *threshold
                    }
                }
            }
        };

        for d in delta.iter_mut() {
            *d = 0.0;
        }
        if act {
            // Step 1a: raw intent and blocking sets (direction judged from
            // the RAW intent against current compounded `equity_sizing`,
            // matching Step 1b's target sizing budget — CR-205).
            for i in 0..n_assets {
                let raw_budget = equity_sizing;
                let raw_delta = if let Some(event) = events.as_ref() {
                    let free = position[i] - event.locked_quantity[i];
                    let free_w = (w_row[i]
                        - (event.locked_value[i] + event.pending_value[i]) / equity_sizing)
                        .max(0.0);
                    if (free != 0.0 || free_w != 0.0) && (!s_row[i].is_finite() || s_row[i] <= 0.0)
                    {
                        return Err(ExecError::Internal(
                            "controlled target lacks prior sizing observation".into(),
                        ));
                    }
                    if st_row[i] == TradableState::Suspended || (free == 0.0 && free_w == 0.0) {
                        0.0
                    } else {
                        if matches!(
                            st_row[i],
                            TradableState::Delisted | TradableState::OutsideParticipation
                        ) {
                            return Err(ExecError::Internal(
                                "controlled target/holding has unavailable market state".into(),
                            ));
                        }
                        free_w * raw_budget / s_row[i] - free
                    }
                } else {
                    w_row[i] * raw_budget / s_row[i] - position[i]
                };
                blocked[i] = matches!(st_row[i], TradableState::Suspended)
                    || (matches!(st_row[i], TradableState::LimitUp) && raw_delta > 0.0)
                    || (matches!(st_row[i], TradableState::LimitDown) && raw_delta < 0.0);
            }
            // Step 1b: PinAndRedistribute (single policy, E-3): blocked
            // names pinned at holding occupying budget h_b; the tradable
            // set pro-rata scaled to fill ΣW − h_b; total exposure = ΣW.
            let mut h_b = 0.0;
            let mut sum_w_all = 0.0;
            let mut sum_w_tradable = 0.0;
            for i in 0..n_assets {
                sum_w_all += w_row[i];
                if let Some(event) = events.as_ref() {
                    let lock_w = (event.locked_value[i] + event.pending_value[i]) / equity_sizing;
                    h_b += lock_w;
                    if blocked[i] {
                        h_b += holding_w[i] - lock_w;
                    } else {
                        sum_w_tradable += (w_row[i] - lock_w).max(0.0);
                    }
                } else if blocked[i] {
                    h_b += holding_w[i];
                } else {
                    sum_w_tradable += w_row[i];
                }
            }
            if sigma_w_waiver && sum_w_all == 0.0 {
                // Explicit all-zero target row under allow_cash=True (`sigma_w_waiver`):
                // liquidate every sellable holding to 100% cash while keeping blocked
                // (Suspended / LimitDown) names pinned at their current holdings (AF-020).
                for i in 0..n_assets {
                    if blocked[i] {
                        continue;
                    }
                    if let Some(event) = events.as_ref() {
                        let free = position[i] - event.locked_quantity[i];
                        if free != 0.0 {
                            delta[i] = -free;
                        }
                    } else if position[i] != 0.0 {
                        delta[i] = -position[i];
                    }
                }
            } else {
                let scale = (sum_w_all - h_b) / sum_w_tradable;
                if sum_w_tradable != 0.0 && scale > 0.0 {
                    for i in 0..n_assets {
                        if blocked[i] {
                            // Pinned at holding (delta ≡ 0 by construction).
                            continue;
                        }
                        if let Some(event) = events.as_ref() {
                            let free = position[i] - event.locked_quantity[i];
                            let free_w = (w_row[i]
                                - (event.locked_value[i] + event.pending_value[i]) / equity_sizing)
                                .max(0.0);
                            if free == 0.0 && free_w == 0.0 {
                                continue;
                            }
                            delta[i] = free_w * scale * equity_sizing / s_row[i] - free;
                        } else {
                            let target_shares = w_row[i] * scale * equity_sizing / s_row[i];
                            delta[i] = target_shares - position[i];
                        }
                    }
                }
            }
            // else: Σ_tradable W = 0 or scale ≤ 0 ⇒ tradable names also
            // pinned at holding, no trading that day (I-55); target = 0
            // disguised liquidation is forbidden (tiers v10).
            //
            // Step 2: final blocking re-check ONCE (tiers v10 direction-flip
            // guard): zeroes only, never a second redistribution (I-56);
            // idempotent on the pinned blocked names.
            for i in 0..n_assets {
                match st_row[i] {
                    TradableState::Suspended => delta[i] = 0.0,
                    TradableState::LimitUp if delta[i] > 0.0 => delta[i] = 0.0,
                    TradableState::LimitDown if delta[i] < 0.0 => delta[i] = 0.0,
                    _ => {}
                }
            }
            // No-exec gate (cr-071a: t < eff_warmup covers day 0 under the
            // default lagged contract + any declared warmup): no signals/
            // fills (A-07/I-59); position stays ≡ 0 and the segment's
            // (zero) returns are excluded from report metrics.
            if t < eff_warmup {
                for d in delta.iter_mut() {
                    *d = 0.0;
                }
            }
        }

        // Step 3: cost legs — bilateral four rates on executed notional,
        // additive, always ≥ 0, deducted in the trade's own period (I-57).
        let mut buy_notional = 0.0;
        let mut sell_notional = 0.0;
        for i in 0..n_assets {
            if events.is_some() && delta[i] != 0.0 && (!x_row[i].is_finite() || x_row[i] <= 0.0) {
                return Err(ExecError::Internal(
                    "controlled fill lacks execution observation".into(),
                ));
            }
            if delta[i] > 0.0 {
                buy_notional += delta[i] * x_row[i];
            } else if delta[i] < 0.0 {
                sell_notional += -delta[i] * x_row[i];
            }
        }
        let day_cost = daily_costs.map_or(cost, |day_schedule| &day_schedule[t]);
        let day_buy_rate = day_cost.buy_fee + day_cost.buy_slippage;
        let day_sell_rate = day_cost.sell_fee + day_cost.sell_slippage;
        let buy_cost = buy_notional * day_buy_rate;
        let sell_cost = sell_notional * day_sell_rate;

        // Step 4: two-leg PnL. The day-0 holding leg is identically 0 and
        // never touches close[−1] (cr-071a: day 0 is a gated no-op under
        // the default contract). Costs are always-positive
        // deductions: a fee on a losing trade increases the loss.
        let mut holding_pnl = 0.0;
        if t > 0 {
            let c_prev = &close_f[row - n_assets..row];
            for i in 0..n_assets {
                if let Some(event) = events.as_ref() {
                    let free = position[i] - event.locked_quantity[i];
                    if free != 0.0 {
                        holding_pnl += free
                            * (event.closing_price(i, c_row[i], st_row[i])? - event.reference[i]);
                    }
                } else {
                    holding_pnl += position[i] * (c_row[i] - c_prev[i]);
                }
            }
        }
        let mut trade_pnl = 0.0;
        for i in 0..n_assets {
            if let Some(event) = events.as_ref() {
                if delta[i] != 0.0 {
                    trade_pnl +=
                        delta[i] * (event.closing_price(i, c_row[i], st_row[i])? - x_row[i]);
                }
            } else {
                trade_pnl += delta[i] * (c_row[i] - x_row[i]);
            }
        }
        pnl[t] = holding_pnl + trade_pnl - buy_cost - sell_cost;

        // Step 5: daily return, cash-error caliber (I-60): open_asset =
        // equity[t−1], holdings market value only (no cash, no accumulated
        // PnL); zero position ⇒ open_asset = capital ≡ booksize (first
        // active day included). ΣW-waiver ε-floor: open_asset < ε ⇒ ret
        // zeroed with the sidecar pnl authoritative; turnover shares the
        // floor.
        let zero_position = position.iter().all(|p| *p == 0.0)
            && events
                .as_ref()
                .is_none_or(|event| event.pending_value.iter().all(|p| *p == 0.0));
        let open_asset = if zero_position { booksize } else { equity_prev };
        if open_asset < epsilon {
            ret[t] = 0.0;
            turnover[t] = 0.0;
        } else {
            ret[t] = pnl[t] / open_asset;
            // Step 6: turnover, double-sided (full turnover = 2, I-58);
            // redistribution trades are real trades and count as usual.
            let mut traded = 0.0;
            for i in 0..n_assets {
                if events.is_none() || delta[i] != 0.0 {
                    traded += (delta[i] * x_row[i]).abs();
                }
            }
            turnover[t] = traded / open_asset;
        }

        // Step 7: serial position recurrence (I-62) and mark-to-market;
        // equity = holdings market value only, pnl never re-injected
        // (cash-error).
        let mut equity = 0.0;
        for i in 0..n_assets {
            position[i] += delta[i];
        }
        if let Some(event) = events.as_deref_mut() {
            event.end(t, &mut position, c_row, st_row)?;
        }
        for i in 0..n_assets {
            if let Some(event) = events.as_ref() {
                let free = position[i] - event.locked_quantity[i];
                if free != 0.0 {
                    equity += free * event.closing_price(i, c_row[i], st_row[i])?;
                }
                equity += event.locked_value[i] + event.pending_value[i];
            } else {
                equity += position[i] * c_row[i];
            }
        }
        let event_pnl = events.as_ref().map_or(0.0, |event| event.event_pnl);
        let gross_pnl_t = if event_pnl == 0.0 {
            holding_pnl + trade_pnl
        } else {
            holding_pnl + trade_pnl + event_pnl
        };
        if event_pnl != 0.0 {
            pnl[t] = gross_pnl_t - buy_cost - sell_cost;
            if open_asset >= epsilon {
                ret[t] = pnl[t] / open_asset;
            }
        }
        if let Some((gross_ret_buf, gross_pnl_buf)) = gross_out.as_mut() {
            // Exact bitwise identity with zero-cost `pnl[t] = gross_pnl_t - 0.0 - 0.0`.
            let g_pnl = gross_pnl_t - 0.0 - 0.0;
            gross_pnl_buf[t] = g_pnl;
            gross_ret_buf[t] = if open_asset < epsilon {
                0.0
            } else {
                g_pnl / open_asset
            };
        }
        if let Some(audit) = trace.as_deref_mut() {
            if position.iter().any(|v| !v.is_finite() || *v < 0.0)
                || !equity.is_finite()
                || !pnl[t].is_finite()
                || !ret[t].is_finite()
                || !turnover[t].is_finite()
            {
                return Err(ExecError::Internal(
                    "invalid controlled execution accounting".into(),
                ));
            }
            audit.positions.extend_from_slice(&position);
            audit.deltas.extend_from_slice(&delta);
            audit.opening_value.push(open_asset);
            audit.buy_notional.push(buy_notional);
            audit.sell_notional.push(sell_notional);
            audit.gross_pnl.push(gross_pnl_t);
        }
        equity_prev = equity;
    }
    if let Some(state) = carry.as_mut() {
        state.positions = position;
        state.equity = equity_prev;
    }
    Ok(SerialMatrixOutput { ret, pnl, turnover })
}

/// Price forward-fill at input construction (E-12 / tiers §2 缺失价格政策,
/// single f64-NaN gap policy): a NaN gap in `raw` is filled from the last
/// available CLOSE for that instrument (most recent valid close at or
/// before t — temporary suspension / corporate-action gaps only; delisting
/// is out of scope, DEBT-084). A gap with no prior valid close = Err. A
/// present (non-NaN) value that is non-finite or non-positive is invalid
/// input = Err, never filled. Suspended names are blocked to `delta ≡ 0`
/// by the kernel, so their filled prices enter only `equity_sizing` and
/// mark-to-market, never a trade (I-66).
fn forward_fill(
    raw: &[f64],
    close_raw: &[f64],
    n: usize,
    n_assets: usize,
    role: &str,
) -> Result<Vec<f64>, ExecError> {
    let mut out = vec![0.0; n * n_assets];
    for i in 0..n_assets {
        let mut last_close: Option<f64> = None;
        for t in 0..n {
            let o = t * n_assets + i;
            let c = close_raw[o];
            if c.is_nan() {
                // Close gap: the fill source stays at the previous valid close.
            } else if c.is_finite() && c > 0.0 {
                last_close = Some(c);
            } else {
                return Err(ExecError::Internal(format!(
                    "serial_matrix: close must be finite positive when present (t={t}, i={i}, got {c})"
                )));
            }
            let v = raw[o];
            if v.is_nan() {
                out[o] = last_close.ok_or_else(|| {
                    ExecError::Internal(format!(
                        "serial_matrix: {role} gap with no historical close to fill (t={t}, i={i})"
                    ))
                })?;
            } else if v.is_finite() && v > 0.0 {
                out[o] = v;
            } else {
                return Err(ExecError::Internal(format!(
                    "serial_matrix: {role} must be finite positive when present (t={t}, i={i}, got {v})"
                )));
            }
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// cr-071 T2 golden family (B13 2b, stages 1–2): the landed §7 [[checks]] ids.
// Handcalc style mirrors the kernel's fixed summation order, so non-ratio
// values assert exact f64 equality; ratios (ret / turnover-over-open_asset)
// assert 1e-12 relative.
// ---------------------------------------------------------------------------
#[cfg(test)]
mod tests {
    use super::*;
    use crate::research::{
        BarComputeForm, NavMode, ResearchConfig, ResearchMode, t1_nav_flat_bench,
    };
    use alfars_core::time::TradingDate;

    fn zero_cost() -> MatrixCostDecl {
        MatrixCostDecl {
            buy_fee: 0.0,
            sell_fee: 0.0,
            buy_slippage: 0.0,
            sell_slippage: 0.0,
        }
    }

    fn all_normal(cells: usize) -> Vec<TradableState> {
        vec![TradableState::Normal; cells]
    }

    fn signed_rows(n: usize) -> Vec<WeightRowState> {
        let mut rows = vec![WeightRowState::Active; n];
        rows[0] = WeightRowState::NoExecution(NoExecutionReason::UpstreamLag);
        rows
    }

    #[test]
    fn serial_matrix_public_declaration_shapes_compile() {
        let model = OrderExecutionModel {
            benchmark: ExecutionBenchmark::CanonicalDailyVwap,
            sizing: SizingPolicy::ContinuousSizing,
        };
        let constraints = TradingConstraints::strict_factor();
        let exposure = SerialExposureDecl::SignedFactor {
            caliber: FixedBooksizeAdditive { booksize: 1.0 },
            participation_caliber: ParticipationCaliber::ResearchAdjustedNotionalOverRawCnyAmount,
        };
        assert!(model.validate().is_ok());
        assert_eq!(constraints.blocking, BlockingPolicy::PinAndRedistribute);
        assert!(matches!(exposure, SerialExposureDecl::SignedFactor { .. }));
    }

    #[test]
    fn serial_matrix_public_signature_shape_compiles() {
        type StrictSerialSignature = fn(
            &SerialMarketInputs,
            &FactorWeightMatrix,
            &FactorWeightExecution,
            &QcutLabels,
            &DailyTradableState,
            &CalendarAnnualization,
            &OrderExecutionModel,
            &TradingConstraints,
            &RebalanceSchedule,
            FactorCostProfile,
            &SerialExposureDecl,
            f64,
            f64,
            u64,
        ) -> Result<SerialFactorResult, ExecError>;
        let entry: StrictSerialSignature = run_serial_matrix;
        let _ = entry;
    }

    #[test]
    fn serial_matrix_serialized_wire_roundtrip_shapes() {
        let declarations = (
            FactorCostProfile::AlphaBaseline,
            OrderExecutionModel {
                benchmark: ExecutionBenchmark::CanonicalDailyVwap,
                sizing: SizingPolicy::ContinuousSizing,
            },
            TradingConstraints::strict_factor(),
            RebalanceSchedule::Daily,
            SerialExposureDecl::SignedFactor {
                caliber: FixedBooksizeAdditive { booksize: 1.0 },
                participation_caliber:
                    ParticipationCaliber::ResearchAdjustedNotionalOverRawCnyAmount,
            },
            FactorLag::OneSession,
        );
        let bytes = serde_json::to_vec(&declarations).expect("strict declarations serialize");
        let decoded: (
            FactorCostProfile,
            OrderExecutionModel,
            TradingConstraints,
            RebalanceSchedule,
            SerialExposureDecl,
            FactorLag,
        ) = serde_json::from_slice(&bytes).expect("strict declarations deserialize");
        assert_eq!(decoded, declarations);
    }

    #[test]
    fn serial_matrix_no_duplicate_model_or_warmup_surface() {
        let model = OrderExecutionModel {
            benchmark: ExecutionBenchmark::CanonicalDailyVwap,
            sizing: SizingPolicy::ContinuousSizing,
        };
        assert!(model.validate().is_ok());
        let rows = [
            WeightRowState::NoExecution(NoExecutionReason::UpstreamLag),
            WeightRowState::NoExecution(NoExecutionReason::FormationWarmup),
            WeightRowState::Active,
        ];
        assert_eq!(
            rows[0],
            WeightRowState::NoExecution(NoExecutionReason::UpstreamLag)
        );
        assert_eq!(
            rows[1],
            WeightRowState::NoExecution(NoExecutionReason::FormationWarmup)
        );
    }

    #[test]
    fn serial_matrix_signed_factor_profile_validation() {
        let rows = signed_rows(2);
        let close = vec![10.0, 20.0, 10.0, 20.0];
        let state = all_normal(4);
        let accepted = serial_matrix_signed_factor(
            &[0.0, 0.0, 1.0, -1.0],
            &rows,
            &close,
            &close,
            &state,
            2,
            2,
            &zero_cost(),
            FixedBooksizeAdditive { booksize: 1.0 },
        );
        assert!(accepted.is_ok());

        let half_scaled = serial_matrix_signed_factor(
            &[0.0, 0.0, 0.5, -0.5],
            &rows,
            &close,
            &close,
            &state,
            2,
            2,
            &zero_cost(),
            FixedBooksizeAdditive { booksize: 1.0 },
        )
        .expect_err("gross-one input must not be silently normalized");
        assert!(format!("{half_scaled:?}").contains("+1/-1 sleeves"));
    }

    #[test]
    fn serial_matrix_leading_formation_warmup_only() {
        let rows = [
            WeightRowState::NoExecution(NoExecutionReason::UpstreamLag),
            WeightRowState::NoExecution(NoExecutionReason::FormationWarmup),
            WeightRowState::Active,
        ];
        let weights = [0.0, 0.0, 0.0, 0.0, 1.0, -1.0];
        let prices = [10.0; 6];
        let output = serial_matrix_signed_factor(
            &weights,
            &rows,
            &prices,
            &prices,
            &all_normal(6),
            3,
            2,
            &zero_cost(),
            FixedBooksizeAdditive { booksize: 1.0 },
        )
        .expect("leading formation prefix is legal");
        assert_eq!(&output.executed_delta[..4], &[0.0; 4]);

        let invalid_rows = [
            WeightRowState::NoExecution(NoExecutionReason::UpstreamLag),
            WeightRowState::Active,
            WeightRowState::NoExecution(NoExecutionReason::FormationWarmup),
        ];
        let invalid_weights = [0.0, 0.0, 1.0, -1.0, 0.0, 0.0];
        let error = serial_matrix_signed_factor(
            &invalid_weights,
            &invalid_rows,
            &prices,
            &prices,
            &all_normal(6),
            3,
            2,
            &zero_cost(),
            FixedBooksizeAdditive { booksize: 1.0 },
        )
        .expect_err("formation unavailability after Active must fail");
        assert!(format!("{error:?}").contains("after first Active"));
    }

    #[test]
    fn serial_matrix_signed_fixed_booksize_additive_handcalc() {
        let cost = MatrixCostDecl {
            buy_fee: 0.001,
            sell_fee: 0.002,
            buy_slippage: 0.0,
            sell_slippage: 0.0,
        };
        let output = serial_matrix_signed_factor(
            &[0.0, 0.0, 1.0, -1.0, 1.0, -1.0],
            &signed_rows(3),
            &[10.0, 20.0, 11.0, 18.0, 12.0, 15.0],
            &[10.0, 20.0, 10.0, 20.0, 10.0, 20.0],
            &all_normal(6),
            3,
            2,
            &cost,
            FixedBooksizeAdditive { booksize: 1.0 },
        )
        .unwrap();
        assert_eq!(output.executed_delta[2], 0.1);
        assert_eq!(output.executed_delta[3], -0.05);
        assert!((output.gross_pnl[1] - 0.2).abs() < 1e-12);
        assert!((output.net_pnl[1] - 0.197).abs() < 1e-12);
        assert!((output.returns[1] - 0.197).abs() < 1e-12);
        assert!((output.returns[2] - 0.25).abs() < 1e-12);
        assert!((output.normalized_wealth[2] - 1.447).abs() < 1e-12);
        assert!((output.normalized_wealth[2] - 1.197 * 1.25).abs() > 1e-3);
    }

    #[test]
    fn serial_matrix_signed_pin_and_redistribute_separate_sleeves_handcalc() {
        let output = serial_matrix_signed_factor(
            &[0.0, 0.0, 0.0, 0.0, 0.5, 0.5, -0.5, -0.5],
            &signed_rows(2),
            &[10.0; 8],
            &[10.0; 8],
            &[
                TradableState::Normal,
                TradableState::Normal,
                TradableState::Normal,
                TradableState::Normal,
                TradableState::LimitUp,
                TradableState::Normal,
                TradableState::LimitDown,
                TradableState::Normal,
            ],
            2,
            4,
            &zero_cost(),
            FixedBooksizeAdditive { booksize: 1.0 },
        )
        .unwrap();
        assert_eq!(&output.ending_position[4..8], &[0.0, 0.1, 0.0, -0.1]);
        assert_eq!(output.executed_turnover[1], 2.0);
    }

    #[test]
    fn serial_matrix_signed_final_recheck_no_recursive_redistribution() {
        let output = serial_matrix_signed_factor(
            &[0.0, 0.0, 0.0, 0.0, 0.5, 0.5, -0.5, -0.5],
            &signed_rows(2),
            &[10.0; 8],
            &[10.0; 8],
            &[
                TradableState::Normal,
                TradableState::Normal,
                TradableState::Normal,
                TradableState::Normal,
                TradableState::LimitUp,
                TradableState::Normal,
                TradableState::LimitDown,
                TradableState::Normal,
            ],
            2,
            4,
            &zero_cost(),
            FixedBooksizeAdditive { booksize: 1.0 },
        )
        .expect("one-pass signed redistribution");
        assert_eq!(&output.executed_delta[4..8], &[0.0, 0.1, 0.0, -0.1]);
        assert_eq!(&output.ending_position[4..8], &[0.0, 0.1, 0.0, -0.1]);
    }

    #[test]
    fn serial_matrix_signed_pin_and_redistribute_infeasible_sleeve() {
        let weights = [
            0.0, 0.0, 0.0, 0.0, // lag
            0.5, 0.5, -0.5, -0.5, // establish both sleeves
            0.5, 0.5, -0.5, -0.5, // first long gaps above its sleeve
        ];
        let mut prices = vec![10.0; 12];
        prices[8] = 30.0;
        let mut state = all_normal(12);
        state[8] = TradableState::LimitDown;
        let output = serial_matrix_signed_factor(
            &weights,
            &signed_rows(3),
            &prices,
            &prices,
            &state,
            3,
            4,
            &zero_cost(),
            FixedBooksizeAdditive { booksize: 1.0 },
        )
        .expect("over-budget pinned sleeve is retained without cross-sleeve borrowing");
        assert_eq!(output.ending_position[8], 0.05);
        assert_eq!(output.ending_position[9], 0.0);
        assert_eq!(output.ending_position[10], -0.05);
        assert_eq!(output.ending_position[11], -0.05);
        assert!((output.realized_exposure[8] - 1.5).abs() < 1.0e-12);
        assert_eq!(output.realized_exposure[9], 0.0);
    }

    #[test]
    fn serial_matrix_signed_limit_direction_table() {
        let output = serial_matrix_signed_factor(
            &[0.0, 0.0, 1.0, -1.0],
            &signed_rows(2),
            &[10.0; 4],
            &[10.0; 4],
            &[
                TradableState::Normal,
                TradableState::Normal,
                TradableState::Normal,
                TradableState::LimitDown,
            ],
            2,
            2,
            &zero_cost(),
            FixedBooksizeAdditive { booksize: 1.0 },
        )
        .unwrap();
        assert_eq!(output.ending_position[2], 0.1);
        assert_eq!(output.ending_position[3], 0.0);
    }

    #[test]
    fn serial_matrix_signed_suspension_pins_both_sides() {
        let output = serial_matrix_signed_factor(
            &[0.0, 0.0, 1.0, -1.0, 1.0, -1.0],
            &signed_rows(3),
            &[10.0, 10.0, 10.0, 10.0, f64::NAN, f64::NAN],
            &[10.0, 10.0, 10.0, 10.0, f64::NAN, f64::NAN],
            &[
                TradableState::Normal,
                TradableState::Normal,
                TradableState::Normal,
                TradableState::Normal,
                TradableState::Suspended,
                TradableState::Suspended,
            ],
            3,
            2,
            &zero_cost(),
            FixedBooksizeAdditive { booksize: 1.0 },
        )
        .expect("both signed sleeves remain pinned");
        assert_eq!(&output.executed_delta[4..6], &[0.0, 0.0]);
        assert_eq!(&output.ending_position[4..6], &[0.1, -0.1]);
    }

    #[test]
    fn serial_matrix_outside_participation_zero_only() {
        let accepted = serial_matrix_signed_factor(
            &[0.0, 0.0, 1.0, -1.0, 0.0, 0.0],
            &[
                WeightRowState::NoExecution(NoExecutionReason::UpstreamLag),
                WeightRowState::Active,
                WeightRowState::Active,
            ],
            &[10.0; 6],
            &[10.0; 6],
            &[
                TradableState::Normal,
                TradableState::Normal,
                TradableState::Normal,
                TradableState::Normal,
                TradableState::OutsideParticipation,
                TradableState::OutsideParticipation,
            ],
            3,
            2,
            &zero_cost(),
            FixedBooksizeAdditive { booksize: 1.0 },
        );
        assert!(
            accepted.is_err(),
            "a live holding cannot disappear outside participation"
        );

        let untouched = serial_matrix_signed_factor(
            &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 1.0, -1.0],
            &signed_rows(3),
            &[10.0; 12],
            &[10.0; 12],
            &[
                TradableState::OutsideParticipation,
                TradableState::OutsideParticipation,
                TradableState::Normal,
                TradableState::Normal,
                TradableState::Normal,
                TradableState::Normal,
                TradableState::Normal,
                TradableState::Normal,
                TradableState::Normal,
                TradableState::Normal,
                TradableState::Normal,
                TradableState::Normal,
            ],
            3,
            4,
            &zero_cost(),
            FixedBooksizeAdditive { booksize: 1.0 },
        );
        assert!(
            untouched.is_ok(),
            "outside cells are legal only at exact zero/zero"
        );
    }

    #[test]
    fn serial_matrix_signed_cost_and_pnl_handcalc() {
        let cost = MatrixCostDecl {
            buy_fee: 0.01,
            sell_fee: 0.02,
            buy_slippage: 0.03,
            sell_slippage: 0.04,
        };
        let output = serial_matrix_signed_factor(
            &[0.0, 0.0, 1.0, -1.0],
            &signed_rows(2),
            &[10.0, 20.0, 11.0, 18.0],
            &[10.0, 20.0, 10.0, 20.0],
            &all_normal(4),
            2,
            2,
            &cost,
            FixedBooksizeAdditive { booksize: 1.0 },
        )
        .expect("signed cost/PnL handcalc");
        assert_eq!(output.holding_pnl[1], 0.0);
        assert!((output.trade_pnl[1] - 0.2).abs() < 1.0e-12);
        assert!((output.commission[1] - 0.03).abs() < 1.0e-12);
        assert!((output.slippage[1] - 0.07).abs() < 1.0e-12);
        assert!((output.net_pnl[1] - 0.1).abs() < 1.0e-12);
    }

    #[test]
    fn serial_matrix_signed_cross_zero_leg_decomposition() {
        let output = serial_matrix_signed_factor(
            &[0.0, 0.0, 1.0, -1.0, -1.0, 1.0],
            &signed_rows(3),
            &[10.0; 6],
            &[10.0; 6],
            &all_normal(6),
            3,
            2,
            &zero_cost(),
            FixedBooksizeAdditive { booksize: 1.0 },
        )
        .expect("cross-zero rebalance");
        assert_eq!(&output.executed_delta[4..6], &[-0.2, 0.2]);
        assert_eq!(&output.ending_position[4..6], &[-0.1, 0.1]);
        assert_eq!(output.executed_turnover[2], 4.0);
    }

    #[test]
    fn serial_matrix_delisting_evidence_fail_closed() {
        let nonzero_target = serial_matrix_signed_factor(
            &[0.0, 0.0, 1.0, -1.0],
            &signed_rows(2),
            &[10.0; 4],
            &[10.0; 4],
            &[
                TradableState::Normal,
                TradableState::Normal,
                TradableState::Delisted,
                TradableState::Normal,
            ],
            2,
            2,
            &zero_cost(),
            FixedBooksizeAdditive { booksize: 1.0 },
        )
        .expect_err("a target on Delisted without terminal evidence must fail");
        assert!(format!("{nonzero_target:?}").contains("inactive/terminal"));

        let live_position = serial_matrix_signed_factor(
            &[0.0, 0.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 0.0, -1.0, 1.0, 0.0],
            &[
                WeightRowState::NoExecution(NoExecutionReason::UpstreamLag),
                WeightRowState::Active,
                WeightRowState::Active,
            ],
            &[10.0; 12],
            &[10.0; 12],
            &[
                TradableState::Normal,
                TradableState::Normal,
                TradableState::Normal,
                TradableState::Normal,
                TradableState::Normal,
                TradableState::Normal,
                TradableState::Normal,
                TradableState::Normal,
                TradableState::Delisted,
                TradableState::Normal,
                TradableState::Normal,
                TradableState::Normal,
            ],
            3,
            4,
            &zero_cost(),
            FixedBooksizeAdditive { booksize: 1.0 },
        )
        .expect_err("a live position on Delisted must fail before redistribution");
        assert!(format!("{live_position:?}").contains("position=0.1"));

        let zero_terminal = serial_matrix_signed_factor(
            &[0.0, 0.0, 0.0, 1.0, -1.0, 0.0],
            &signed_rows(2),
            &[10.0; 6],
            &[10.0; 6],
            &[
                TradableState::Normal,
                TradableState::Normal,
                TradableState::Normal,
                TradableState::Normal,
                TradableState::Normal,
                TradableState::Delisted,
            ],
            2,
            3,
            &zero_cost(),
            FixedBooksizeAdditive { booksize: 1.0 },
        )
        .expect("exact-zero position and target may terminalize as zero");
        assert_eq!(zero_terminal.executed_delta[5], 0.0);
        assert_eq!(zero_terminal.ending_position[5], 0.0);
        assert_eq!(zero_terminal.target_exposure[5], 0.0);
        assert_eq!(zero_terminal.realized_exposure[5], 0.0);
        assert_eq!(zero_terminal.unexecuted_target_residual_exposure[5], 0.0);
    }

    #[test]
    fn serial_matrix_writeoff_preserves_pinned_short_sleeve() {
        let w = [
            0.0, 0.0, 0.0, // upstream lag
            1.0, 0.0, -1.0, // t1: long A0, short A2
            0.0, 1.0, -1.0, // t2: A0 delisted/zero target; long A1, short A2
        ];
        let rows = [
            WeightRowState::NoExecution(NoExecutionReason::UpstreamLag),
            WeightRowState::Active,
            WeightRowState::Active,
        ];
        let close = [10.0, 10.0, 10.0, 10.0, 10.0, 10.0, f64::NAN, 10.0, 10.0];
        let exec = close;
        let states = [
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Delisted,
            TradableState::Normal,
            TradableState::Normal,
        ];
        let out = serial_matrix_signed_factor_writeoff(
            &w,
            &rows,
            &close,
            &exec,
            &states,
            3,
            3,
            &zero_cost(),
            FixedBooksizeAdditive { booksize: 1.0 },
        )
        .expect("write-off with a pinned short sleeve");
        assert_eq!(out.returns[2], -1.0);
        assert_eq!(out.executed_delta[6], 0.0);
        assert_eq!(out.ending_position[6], 0.0);
        assert_eq!(out.target_exposure[6], 0.0);
        assert_eq!(out.ending_position[8], -0.1);
        assert_eq!(out.executed_turnover[2], 1.0);
        assert!(out.returns.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn serial_matrix_writeoff_preserves_pinned_long_sleeve_short_delist() {
        let w = [
            0.0, 0.0, 0.0, -1.0, 1.0, 0.0, // t1: short A0, long A1
            0.0, 1.0, -1.0, // t2: A0 delisted; long A1, short A2
        ];
        let rows = [
            WeightRowState::NoExecution(NoExecutionReason::UpstreamLag),
            WeightRowState::Active,
            WeightRowState::Active,
        ];
        let close = [10.0, 10.0, 10.0, 10.0, 10.0, 10.0, f64::NAN, 10.0, 10.0];
        let exec = close;
        let states = [
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Delisted,
            TradableState::Normal,
            TradableState::Normal,
        ];
        let out = serial_matrix_signed_factor_writeoff(
            &w,
            &rows,
            &close,
            &exec,
            &states,
            3,
            3,
            &zero_cost(),
            FixedBooksizeAdditive { booksize: 1.0 },
        )
        .expect("short write-off with a pinned long sleeve");
        assert_eq!(out.returns[2], 1.0);
        assert_eq!(out.executed_delta[6], 0.0);
        assert_eq!(out.ending_position[6], 0.0);
        assert_eq!(out.ending_position[7], 0.1);
        assert_eq!(out.ending_position[8], -0.1);
        assert_eq!(out.executed_turnover[2], 1.0);
        assert!(out.returns.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn serial_matrix_optional_terminal_roles_ordinary_path() {
        let output = serial_matrix_signed_factor(
            &[0.0, 0.0, 1.0, -1.0],
            &signed_rows(2),
            &[10.0; 4],
            &[10.0; 4],
            &all_normal(4),
            2,
            2,
            &zero_cost(),
            FixedBooksizeAdditive { booksize: 1.0 },
        );
        assert!(
            output.is_ok(),
            "ordinary runs do not fabricate terminal evidence"
        );
    }

    #[test]
    fn serial_matrix_signed_suspension_valuation_handcalc() {
        let output = serial_matrix_signed_factor(
            &[0.0, 0.0, 1.0, -1.0, 1.0, -1.0],
            &signed_rows(3),
            &[10.0, 10.0, 10.0, 10.0, f64::NAN, 10.0],
            &[10.0, 10.0, 10.0, 10.0, f64::NAN, 10.0],
            &[
                TradableState::Normal,
                TradableState::Normal,
                TradableState::Normal,
                TradableState::Normal,
                TradableState::Suspended,
                TradableState::Normal,
            ],
            3,
            2,
            &zero_cost(),
            FixedBooksizeAdditive { booksize: 1.0 },
        )
        .expect("last-real suspension valuation");
        assert_eq!(output.holding_pnl[2], 0.0);
        assert_eq!(output.realized_exposure[4], 1.0);
    }

    #[test]
    fn serial_matrix_suspend_resume_gap_once_handcalc() {
        let output = serial_matrix_signed_factor(
            &[0.0, 0.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0],
            &signed_rows(4),
            &[10.0, 10.0, 10.0, 10.0, f64::NAN, 10.0, 12.0, 10.0],
            &[10.0, 10.0, 10.0, 10.0, f64::NAN, 10.0, 12.0, 10.0],
            &[
                TradableState::Normal,
                TradableState::Normal,
                TradableState::Normal,
                TradableState::Normal,
                TradableState::Suspended,
                TradableState::Normal,
                TradableState::Normal,
                TradableState::Normal,
            ],
            4,
            2,
            &zero_cost(),
            FixedBooksizeAdditive { booksize: 1.0 },
        )
        .expect("one resumption gap");
        assert_eq!(output.holding_pnl[2], 0.0);
        assert!((output.holding_pnl[3] - 0.2).abs() < 1.0e-12);
        assert!((output.holding_pnl.iter().sum::<f64>() - 0.2).abs() < 1.0e-12);
    }

    #[test]
    fn serial_matrix_signed_proportional_cost_scale_invariance() {
        let run = |booksize| {
            serial_matrix_signed_factor(
                &[0.0, 0.0, 1.0, -1.0],
                &signed_rows(2),
                &[10.0, 20.0, 11.0, 18.0],
                &[10.0, 20.0, 10.0, 20.0],
                &all_normal(4),
                2,
                2,
                &MatrixCostDecl {
                    buy_fee: 0.001,
                    sell_fee: 0.002,
                    buy_slippage: 0.003,
                    sell_slippage: 0.004,
                },
                FixedBooksizeAdditive { booksize },
            )
            .unwrap()
        };
        let one = run(1.0);
        let ten = run(10.0);
        assert_eq!(one.returns, ten.returns);
        assert_eq!(one.executed_turnover, ten.executed_turnover);
        for (left, right) in one.net_pnl.iter().zip(&ten.net_pnl) {
            assert!((right - left * 10.0).abs() < 1e-12);
        }
    }

    #[test]
    fn serial_matrix_signed_participation_handcalc() {
        let frame = summarize_participation_frame(
            TradingDate::from_days(1),
            &[InstrumentId::new(1), InstrumentId::new(2)],
            &[2.0, -1.0],
            &[10.0, 20.0],
            &[100.0, 200.0],
            ParticipationCaliber::ResearchAdjustedNotionalOverRawCnyAmount,
            2.0,
            1.0,
            0.15,
            "exec",
            "amount",
        )
        .expect("participation hand calculation");
        // Both adjusted notionals are 40; ratios are 0.4 and 0.2.
        assert_eq!(frame.maximum.map(f64::to_bits), Some(0.4_f64.to_bits()));
        assert_eq!(
            frame.notional_weighted_mean.map(f64::to_bits),
            Some(0.3_f64.to_bits())
        );
        assert_eq!(frame.count_over_cap, 2);
        assert!(frame.unavailable_denominators.is_empty());
    }

    #[test]
    fn serial_matrix_adjusted_participation_dimension_handcalc() {
        let one = summarize_participation_frame(
            TradingDate::from_days(1),
            &[InstrumentId::new(1)],
            &[1.0],
            &[25.0],
            &[1_000.0],
            ParticipationCaliber::ResearchAdjustedNotionalOverRawCnyAmount,
            4_000_000.0,
            1_000_000.0,
            0.2,
            "exec",
            "amount",
        )
        .expect("dimensioned participation");
        // |1 * 25| * (4m / 1m) / 1000 = 0.1.
        assert_eq!(one.maximum.map(f64::to_bits), Some(0.1_f64.to_bits()));
        assert_eq!(one.capacity_booksize.to_bits(), 4_000_000.0_f64.to_bits());
    }

    #[test]
    fn serial_matrix_participation_unavailable_reason_typed() {
        let frame = summarize_participation_frame(
            TradingDate::from_days(1),
            &[InstrumentId::new(1), InstrumentId::new(2)],
            &[1.0, -1.0],
            &[10.0, 10.0],
            &[f64::NAN, 0.0],
            ParticipationCaliber::ResearchAdjustedNotionalOverRawCnyAmount,
            1.0,
            1.0,
            0.1,
            "exec",
            "amount",
        )
        .expect("typed unavailable denominators");
        assert_eq!(frame.maximum, None);
        assert_eq!(frame.notional_weighted_mean, None);
        assert_eq!(
            frame
                .unavailable_denominators
                .iter()
                .map(|cell| cell.reason)
                .collect::<Vec<_>>(),
            vec![
                ParticipationUnavailableReason::MissingRawAmount,
                ParticipationUnavailableReason::NonPositiveRawAmount,
            ]
        );
    }

    fn open_fixed() -> OrderExecutionModel {
        OrderExecutionModel {
            benchmark: ExecutionBenchmark::Open,
            sizing: SizingPolicy::FixedAtDecision,
        }
    }

    fn close_fixed() -> OrderExecutionModel {
        OrderExecutionModel {
            benchmark: ExecutionBenchmark::Close,
            sizing: SizingPolicy::FixedAtDecision,
        }
    }

    fn vwap_continuous() -> OrderExecutionModel {
        OrderExecutionModel {
            benchmark: ExecutionBenchmark::Vwap {
                start: LocalTimeOfDay(0.0),
                end: LocalTimeOfDay(1.0),
            },
            sizing: SizingPolicy::ContinuousSizing,
        }
    }

    #[allow(clippy::too_many_arguments)]
    // test driver = the kernel argument list with the stage-1 common defaults (Daily schedule, default lagged contract)
    fn run(
        w: &[f64],
        close: &[f64],
        sizing: Option<&[f64]>,
        exec: &[f64],
        states: &[TradableState],
        n: usize,
        n_assets: usize,
        cost: &MatrixCostDecl,
        execution: &OrderExecutionModel,
        warmup_days: usize,
        epsilon: f64,
        waiver: bool,
    ) -> Result<SerialMatrixOutput, ExecError> {
        serial_matrix_t2(
            w,
            close,
            sizing,
            exec,
            states,
            n,
            n_assets,
            cost,
            execution,
            &RebalanceSchedule::Daily,
            warmup_days,
            epsilon,
            waiver,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    // test driver = the kernel argument list with an explicit same-day-execution flag (cr-071a R3-b carrier cases)
    fn run_sd(
        w: &[f64],
        close: &[f64],
        sizing: Option<&[f64]>,
        exec: &[f64],
        states: &[TradableState],
        n: usize,
        n_assets: usize,
        cost: &MatrixCostDecl,
        execution: &OrderExecutionModel,
        warmup_days: usize,
        epsilon: f64,
        waiver: bool,
        same_day: bool,
    ) -> Result<SerialMatrixOutput, ExecError> {
        serial_matrix_t2(
            w,
            close,
            sizing,
            exec,
            states,
            n,
            n_assets,
            cost,
            execution,
            &RebalanceSchedule::Daily,
            warmup_days,
            epsilon,
            waiver,
            same_day,
        )
    }

    /// Ratio assertion: 1e-12 relative (exact when the expectation is 0).
    fn assert_ratio(actual: f64, expected: f64) {
        let tol = 1e-12 * expected.abs();
        assert!(
            (actual - expected).abs() <= tol,
            "actual {actual} != expected {expected} (rel tol {tol})"
        );
    }

    #[test]
    fn serial_matrix_day_zero_no_execution_handcalc() {
        // cr-071a (design spec — SUPERSEDES cr-071 R4): under
        // the default upstream-lagged W contract, panel day 0 carries NO
        // target and never executes ("day 0 no exec cause no target at
        // all"); the day-0 iteration is a gated no-op — no trades,
        // position ≡ 0, all three outputs exactly 0 (the zero row is
        // excluded from report metrics per A-07/I-59). The first ACTIVE
        // day opens from the zero position with the open_asset = capital
        // ≡ 1 fallback (I-60) and the trade leg builds the initial
        // position (aligned with T1's first-day trading leg on a lagged
        // panel, R3-d).
        //
        // (a) default contract: 2 assets × 3 days, Open + FixedAtDecision,
        // zero cost. W = [[0, 0], [0.5, 0.5], [0.5, 0.5]];
        // sizing = [[10, 20]] × 3; close = [[10, 20], [10, 20], [11, 22]];
        // exec(open) = [[9.5, 19], [9.5, 19], [10.5, 21]].
        let w = [0.0, 0.0, 0.5, 0.5, 0.5, 0.5];
        let close = [10.0, 20.0, 10.0, 20.0, 11.0, 22.0];
        let sizing = [10.0, 20.0, 10.0, 20.0, 10.0, 20.0];
        let exec = [9.5, 19.0, 9.5, 19.0, 10.5, 21.0];
        let states = all_normal(6);
        let out = run(
            &w,
            &close,
            Some(&sizing),
            &exec,
            &states,
            3,
            2,
            &zero_cost(),
            &open_fixed(),
            0,
            DEFAULT_EPSILON,
            false,
        )
        .unwrap();
        // Day 0 (no-exec): no trades, position ≡ 0, all outputs exactly 0.
        assert_eq!(out.pnl[0], 0.0);
        assert_eq!(out.ret[0], 0.0);
        assert_eq!(out.turnover[0], 0.0);
        // Day 1 (first ACTIVE day): equity_sizing = 0 → 1 (no-holding
        // fallback); scale = 1; delta = [0.5/10, 0.5/20] = [0.05, 0.025];
        // holding leg = 0 (position ≡ 0 touches no price difference);
        // trade leg = 0.05×(10−9.5) + 0.025×(20−19) = 0.05.
        let d0: f64 = 0.5 * 1.0 * 1.0 / 10.0;
        let d1: f64 = 0.5 * 1.0 * 1.0 / 20.0;
        let pnl1 = d0 * (10.0 - 9.5) + d1 * (20.0 - 19.0);
        assert_eq!(out.pnl[1], pnl1);
        // open_asset[1] = 1 (fallback): ret[1] = pnl / 1 = 0.05.
        assert_ratio(out.ret[1], pnl1 / 1.0);
        // turnover[1] = (0.05×9.5 + 0.025×19) / 1 = 0.95.
        assert_eq!(out.turnover[1], (d0 * 9.5).abs() + (d1 * 19.0).abs());
        // Day 2: sizing unchanged ⇒ target ≡ position ⇒ delta = 0;
        // holding leg = 0.05×(11−10) + 0.025×(22−20) = 0.1;
        // denominator = equity[1] = 0.05×10 + 0.025×20 = 1.0.
        let equity1 = d0 * 10.0 + d1 * 20.0;
        let pnl2 = d0 * (11.0 - 10.0) + d1 * (22.0 - 20.0);
        assert_eq!(out.pnl[2], pnl2);
        assert_ratio(out.ret[2], pnl2 / equity1);
        assert_eq!(out.turnover[2], 0.0);

        // (b) R3-b carrier: the v11 same-day-execution declaration
        // ("weights formed only from pre-open data") lifts the day-0 bar —
        // with `same_day_execution_declared` and warmup = 0, day 0 MAY
        // execute (the target exists by declaration). Same fixture minus
        // the gated row: day 0 builds the position exactly like the old
        // day-0-opening semantics.
        let w_b = [0.5, 0.5, 0.5, 0.5];
        let close_b = [10.0, 20.0, 11.0, 22.0];
        let sizing_b = [10.0, 20.0, 10.0, 20.0];
        let exec_b = [9.5, 19.0, 10.5, 21.0];
        let states_b = all_normal(4);
        let out_b = run_sd(
            &w_b,
            &close_b,
            Some(&sizing_b),
            &exec_b,
            &states_b,
            2,
            2,
            &zero_cost(),
            &open_fixed(),
            0,
            DEFAULT_EPSILON,
            false,
            true,
        )
        .unwrap();
        // Day 0 executes: delta = [0.05, 0.025]; trade leg = 0.05;
        // turnover = 0.95 over the fallback 1.
        let pnl0_b = d0 * (10.0 - 9.5) + d1 * (20.0 - 19.0);
        assert_eq!(out_b.pnl[0], pnl0_b);
        assert_eq!(out_b.turnover[0], (d0 * 9.5).abs() + (d1 * 19.0).abs());
        // Day 1: delta = 0; holding leg = 0.1 over equity[0] = 1.0.
        let pnl1_b = d0 * (11.0 - 10.0) + d1 * (22.0 - 20.0);
        assert_eq!(out_b.pnl[1], pnl1_b);
        assert_ratio(out_b.ret[1], pnl1_b / equity1);
    }

    #[test]
    fn serial_matrix_first_active_day_denominator_fallback() {
        // I-60/E-6: the open_asset = capital ≡ 1 fallback fires whenever
        // position[t−1] ≡ 0 — on the no-exec days (day 0 always, plus any
        // declared warmup, cr-071a) and on the FIRST ACTIVE day — never
        // afterwards (denominator = equity[t−1]).
        //
        // 2 assets × 4 days, Close + FixedAtDecision (exec = close),
        // warmup = 2 days ⇒ eff_warmup = max(1, 2) = 2 (days 0–1 gated,
        // W rows exactly 0 per R3-c). W = [[0, 0], [0, 0], [0.5, 0.5],
        // [0.5, 0.5]]; sizing = [[8, 16], [8, 16], [8, 16], [12, 24]];
        // close = [[8, 16], [9.6, 19.2], [9.6, 19.2], [12.8, 25.6]].
        let w = [0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 0.5];
        let close = [8.0, 16.0, 9.6, 19.2, 9.6, 19.2, 12.8, 25.6];
        let sizing = [8.0, 16.0, 8.0, 16.0, 8.0, 16.0, 12.0, 24.0];
        let states = all_normal(8);
        let out = run(
            &w,
            &close,
            Some(&sizing),
            &close,
            &states,
            4,
            2,
            &zero_cost(),
            &close_fixed(),
            2,
            DEFAULT_EPSILON,
            false,
        )
        .unwrap();
        // Days 0–1 (t < eff_warmup): delta ≡ 0, position ≡ 0 → all
        // outputs exactly 0.
        for t in 0..2 {
            assert_eq!(out.pnl[t], 0.0);
            assert_eq!(out.ret[t], 0.0);
            assert_eq!(out.turnover[t], 0.0);
        }
        // Day 2 (first active day): position[1] ≡ 0 ⇒ open_asset = 1.
        // Buys [0.5/8, 0.5/16] = [0.0625, 0.03125] at exec = close ⇒
        // trade leg 0 ⇒ pnl = 0 ⇒ ret = 0; turnover = 0.0625×9.6 +
        // 0.03125×19.2 = 1.2 over the fallback denominator 1.
        let d0: f64 = 0.5 * 1.0 * 1.0 / 8.0;
        let d1: f64 = 0.5 * 1.0 * 1.0 / 16.0;
        assert_eq!(out.pnl[2], 0.0);
        assert_eq!(out.ret[2], 0.0);
        assert_eq!(out.turnover[2], (d0 * 9.6).abs() + (d1 * 19.2).abs());
        // Day 3: sizing [12, 24] keeps target ≡ position (equity_sizing =
        // 0.0625×12 + 0.03125×24 = 1.5; target = [0.5×1.5/12, 0.5×1.5/24]
        // = [0.0625, 0.03125]) ⇒ delta = 0. Holding leg = 0.0625×(12.8−9.6)
        // + 0.03125×(25.6−19.2) = 0.4. The denominator is equity[2] =
        // 0.0625×9.6 + 0.03125×19.2 = 1.2 — NOT the fallback 1, proving
        // the fallback binds only before the first active position exists.
        let equity2 = d0 * 9.6 + d1 * 19.2;
        assert!(equity2 != 1.0, "fixture must distinguish the frames");
        let pnl3 = d0 * (12.8 - 9.6) + d1 * (25.6 - 19.2);
        assert_eq!(out.pnl[3], pnl3);
        assert_ratio(out.ret[3], pnl3 / equity2);
        assert_eq!(out.turnover[3], 0.0);
    }

    /// Shared fixture for the Open/Close/Twap goldens and the
    /// booksize-invariance case (cr-071a: day 0 is a gated no-exec row with
    /// W[0] = 0; the active panel starts day 1): W = [[0, 0], [0.5, 0.5],
    /// [0.4, 0.6], [0.5, 0.5]]; sizing = [[10, 20]] × 4; close = [[10, 20],
    /// [10, 20], [11, 19], [12, 21]]. Sizing is held constant so every
    /// active day's scale = 1 and targets are clean share numbers.
    fn three_day_inputs() -> ([f64; 8], [f64; 8], [f64; 8]) {
        let w = [0.0, 0.0, 0.5, 0.5, 0.4, 0.6, 0.5, 0.5];
        let sizing = [10.0, 20.0, 10.0, 20.0, 10.0, 20.0, 10.0, 20.0];
        let close = [10.0, 20.0, 10.0, 20.0, 11.0, 19.0, 12.0, 21.0];
        (w, sizing, close)
    }

    #[test]
    fn serial_matrix_benchmark_open_handcalc() {
        // Open benchmark (pre-market MOO): execution at the open auction
        // price ≠ close → the trade leg is nonzero on rebalance days.
        // exec(open) = [[9.8, 20.2], [9.8, 20.2], [10.9, 19.1], [11.9, 20.9]]
        // (day-0 row inert: the gate keeps day 0 trade-free).
        let (w, sizing, close) = three_day_inputs();
        let exec = [9.8, 20.2, 9.8, 20.2, 10.9, 19.1, 11.9, 20.9];
        let states = all_normal(8);
        let out = run(
            &w,
            &close,
            Some(&sizing),
            &exec,
            &states,
            4,
            2,
            &zero_cost(),
            &open_fixed(),
            0,
            DEFAULT_EPSILON,
            false,
        )
        .unwrap();
        // Day 0 (no-exec): all outputs exactly 0.
        assert_eq!(out.pnl[0], 0.0);
        assert_eq!(out.ret[0], 0.0);
        assert_eq!(out.turnover[0], 0.0);
        // Day 1 (first active): delta = [0.05, 0.025];
        // trade leg = 0.05×(10−9.8) + 0.025×(20−20.2) = 0.005.
        let d0: f64 = 0.5 * 1.0 * 1.0 / 10.0;
        let d1: f64 = 0.5 * 1.0 * 1.0 / 20.0;
        let pnl1 = d0 * (10.0 - 9.8) + d1 * (20.0 - 20.2);
        assert_eq!(out.pnl[1], pnl1);
        assert_ratio(out.ret[1], pnl1 / 1.0);
        assert_eq!(out.turnover[1], (d0 * 9.8).abs() + (d1 * 20.2).abs());
        let equity1 = d0 * 10.0 + d1 * 20.0;
        // Day 2: target = [0.04, 0.03] → delta = [−0.01, +0.005];
        // holding = 0.05×(11−10) + 0.025×(19−20) = 0.025;
        // trade = (−0.01)×(11−10.9) + 0.005×(19−19.1) = −0.0015;
        // pnl = 0.0235 over equity[1] = 1.0.
        let eq_s2 = d0 * 10.0 + d1 * 20.0;
        let ts_a = 0.4 * 1.0 * eq_s2 / 10.0;
        let ts_b = 0.6 * 1.0 * eq_s2 / 20.0;
        let dd_a = ts_a - d0;
        let dd_b = ts_b - d1;
        let holding2 = d0 * (11.0 - 10.0) + d1 * (19.0 - 20.0);
        let trade2 = dd_a * (11.0 - 10.9) + dd_b * (19.0 - 19.1);
        let pnl2 = holding2 + trade2;
        assert_eq!(out.pnl[2], pnl2);
        assert_ratio(out.ret[2], pnl2 / equity1);
        assert_eq!(out.turnover[2], (dd_a * 10.9).abs() + (dd_b * 19.1).abs());
        let equity2 = ts_a * 11.0 + ts_b * 19.0;
        // Day 3: target = [0.05, 0.025] → delta = [+0.01, −0.005];
        // holding = 0.04×(12−11) + 0.03×(21−19) = 0.10;
        // trade = 0.01×(12−11.9) + (−0.005)×(21−20.9) = 0.0005;
        // pnl = 0.1005 over equity[2] = 1.01.
        let eq_s3 = ts_a * 10.0 + ts_b * 20.0;
        let ts2_a = 0.5 * 1.0 * eq_s3 / 10.0;
        let ts2_b = 0.5 * 1.0 * eq_s3 / 20.0;
        let dd2_a = ts2_a - ts_a;
        let dd2_b = ts2_b - ts_b;
        let holding3 = ts_a * (12.0 - 11.0) + ts_b * (21.0 - 19.0);
        let trade3 = dd2_a * (12.0 - 11.9) + dd2_b * (21.0 - 20.9);
        let pnl3 = holding3 + trade3;
        assert_eq!(out.pnl[3], pnl3);
        assert_ratio(out.ret[3], pnl3 / equity2);
        assert_eq!(
            out.turnover[3],
            ((dd2_a * 11.9).abs() + (dd2_b * 20.9).abs()) / equity2
        );
    }

    #[test]
    fn serial_matrix_benchmark_close_handcalc() {
        // Close benchmark (pre-market MOC): execution at the close itself
        // ⇒ the trade leg is IDENTICALLY 0 every day (close − exec = 0);
        // PnL = holding leg only; turnover is still charged on close
        // notional.
        let (w, sizing, close) = three_day_inputs();
        let states = all_normal(8);
        let out = run(
            &w,
            &close,
            Some(&sizing),
            &close,
            &states,
            4,
            2,
            &zero_cost(),
            &close_fixed(),
            0,
            DEFAULT_EPSILON,
            false,
        )
        .unwrap();
        let d0: f64 = 0.5 * 1.0 * 1.0 / 10.0;
        let d1: f64 = 0.5 * 1.0 * 1.0 / 20.0;
        // Day 0 (no-exec): all zero. Day 1 (first active): buy
        // [0.05, 0.025] at close ⇒ pnl = 0; turnover = 1.0.
        assert_eq!(out.pnl[0], 0.0);
        assert_eq!(out.pnl[1], 0.0);
        assert_eq!(out.ret[1], 0.0);
        assert_eq!(out.turnover[1], (d0 * 10.0).abs() + (d1 * 20.0).abs());
        let equity1 = d0 * 10.0 + d1 * 20.0;
        // Day 2: delta = [−0.01, +0.005]; pnl = holding = 0.025;
        // turnover = 0.01×11 + 0.005×19 = 0.205.
        let eq_s2 = d0 * 10.0 + d1 * 20.0;
        let ts_a = 0.4 * 1.0 * eq_s2 / 10.0;
        let ts_b = 0.6 * 1.0 * eq_s2 / 20.0;
        let dd_a = ts_a - d0;
        let dd_b = ts_b - d1;
        let pnl2 = d0 * (11.0 - 10.0) + d1 * (19.0 - 20.0);
        assert_eq!(out.pnl[2], pnl2);
        assert_ratio(out.ret[2], pnl2 / equity1);
        assert_eq!(out.turnover[2], (dd_a * 11.0).abs() + (dd_b * 19.0).abs());
        // Day 3: delta = [+0.01, −0.005]; pnl = holding = 0.10 over
        // equity[2] = 1.01; turnover = 0.01×12 + 0.005×21 = 0.225.
        let equity2 = ts_a * 11.0 + ts_b * 19.0;
        let eq_s3 = ts_a * 10.0 + ts_b * 20.0;
        let ts2_a = 0.5 * 1.0 * eq_s3 / 10.0;
        let ts2_b = 0.5 * 1.0 * eq_s3 / 20.0;
        let dd2_a = ts2_a - ts_a;
        let dd2_b = ts2_b - ts_b;
        let pnl3 = ts_a * (12.0 - 11.0) + ts_b * (21.0 - 19.0);
        assert_eq!(out.pnl[3], pnl3);
        assert_ratio(out.ret[3], pnl3 / equity2);
        assert_eq!(
            out.turnover[3],
            ((dd2_a * 12.0).abs() + (dd2_b * 21.0).abs()) / equity2
        );
    }

    #[test]
    fn serial_matrix_benchmark_vwap_handcalc() {
        // Vwap window benchmark + ContinuousSizing (the alpha.py-isomorphic
        // combination, A-16): sizing_price = realized benchmark, so the
        // budget frame is the VWAP frame, not the close frame. Constant W
        // with an execution-price ratio that keeps holding_w ≡ W ⇒ the
        // normalization is the identity and delta ≡ 0 after the first
        // active day.
        //
        // W = [[0, 0], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5]];
        // exec(vwap) = [[10, 20], [10, 20], [10.5, 21], [11, 22]]
        // (day-1 vwap = close ⇒ day-1 trade leg 0);
        // close = [[10, 20], [10, 20], [11, 19], [12, 21]].
        let w = [0.0, 0.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5];
        let exec = [10.0, 20.0, 10.0, 20.0, 10.5, 21.0, 11.0, 22.0];
        let close = [10.0, 20.0, 10.0, 20.0, 11.0, 19.0, 12.0, 21.0];
        let states = all_normal(8);
        let out = run(
            &w,
            &close,
            None,
            &exec,
            &states,
            4,
            2,
            &zero_cost(),
            &vwap_continuous(),
            0,
            DEFAULT_EPSILON,
            false,
        )
        .unwrap();
        // Day 0 (no-exec): all zero. Day 1 (first active): shares =
        // W/vwap = [0.05, 0.025]; trade leg = 0; turnover = 1.0;
        // equity[1] = 1.0.
        let d0: f64 = 0.5 * 1.0 * 1.0 / 10.0;
        let d1: f64 = 0.5 * 1.0 * 1.0 / 20.0;
        assert_eq!(out.pnl[0], 0.0);
        assert_eq!(out.pnl[1], 0.0);
        assert_eq!(out.ret[1], 0.0);
        assert_eq!(out.turnover[1], (d0 * 10.0).abs() + (d1 * 20.0).abs());
        let equity1 = d0 * 10.0 + d1 * 20.0;
        // Day 2: equity_sizing (VWAP frame) = 0.05×10.5 + 0.025×21 = 1.05
        // ≠ equity[1] (close frame) = 1.0 — the ContinuousSizing signature.
        // holding_w = [0.5, 0.5] ≡ W ⇒ target ≡ position ⇒ delta = 0.
        // holding leg = 0.05×(11−10) + 0.025×(19−20) = 0.025.
        let pnl2 = d0 * (11.0 - 10.0) + d1 * (19.0 - 20.0);
        assert_eq!(out.pnl[2], pnl2);
        assert_ratio(out.ret[2], pnl2 / equity1);
        assert_eq!(out.turnover[2], 0.0);
        // Day 3: holding leg = 0.05×(12−11) + 0.025×(21−19) = 0.10 over
        // equity[2] = 0.05×11 + 0.025×19 = 1.025.
        let equity2 = d0 * 11.0 + d1 * 19.0;
        let pnl3 = d0 * (12.0 - 11.0) + d1 * (21.0 - 19.0);
        assert_eq!(out.pnl[3], pnl3);
        assert_ratio(out.ret[3], pnl3 / equity2);
        assert_eq!(out.turnover[3], 0.0);
    }

    #[test]
    fn serial_matrix_benchmark_twap_handcalc() {
        // Twap window benchmark + FixedAtDecision: execution at the
        // precomputed TWAP window price ≠ close → nonzero trade legs.
        // exec(twap) = [[9.9, 20.1], [9.9, 20.1], [10.8, 19.2], [12.2, 20.8]].
        let (w, sizing, close) = three_day_inputs();
        let exec = [9.9, 20.1, 9.9, 20.1, 10.8, 19.2, 12.2, 20.8];
        let states = all_normal(8);
        let execution = OrderExecutionModel {
            benchmark: ExecutionBenchmark::Twap {
                start: LocalTimeOfDay(0.25),
                end: LocalTimeOfDay(0.75),
            },
            sizing: SizingPolicy::FixedAtDecision,
        };
        let out = run(
            &w,
            &close,
            Some(&sizing),
            &exec,
            &states,
            4,
            2,
            &zero_cost(),
            &execution,
            0,
            DEFAULT_EPSILON,
            false,
        )
        .unwrap();
        let d0: f64 = 0.5 * 1.0 * 1.0 / 10.0;
        let d1: f64 = 0.5 * 1.0 * 1.0 / 20.0;
        // Day 0 (no-exec): all zero. Day 1 (first active): trade leg =
        // 0.05×(10−9.9) + 0.025×(20−20.1) = 0.0025;
        // turnover = 0.05×9.9 + 0.025×20.1 = 0.9975.
        assert_eq!(out.pnl[0], 0.0);
        let pnl1 = d0 * (10.0 - 9.9) + d1 * (20.0 - 20.1);
        assert_eq!(out.pnl[1], pnl1);
        assert_ratio(out.ret[1], pnl1 / 1.0);
        assert_eq!(out.turnover[1], (d0 * 9.9).abs() + (d1 * 20.1).abs());
        let equity1 = d0 * 10.0 + d1 * 20.0;
        // Day 2: delta = [−0.01, +0.005]; holding = 0.025;
        // trade = (−0.01)×(11−10.8) + 0.005×(19−19.2) = −0.003;
        // pnl = 0.022; turnover = 0.01×10.8 + 0.005×19.2 = 0.204.
        let eq_s2 = d0 * 10.0 + d1 * 20.0;
        let ts_a = 0.4 * 1.0 * eq_s2 / 10.0;
        let ts_b = 0.6 * 1.0 * eq_s2 / 20.0;
        let dd_a = ts_a - d0;
        let dd_b = ts_b - d1;
        let holding2 = d0 * (11.0 - 10.0) + d1 * (19.0 - 20.0);
        let trade2 = dd_a * (11.0 - 10.8) + dd_b * (19.0 - 19.2);
        let pnl2 = holding2 + trade2;
        assert_eq!(out.pnl[2], pnl2);
        assert_ratio(out.ret[2], pnl2 / equity1);
        assert_eq!(out.turnover[2], (dd_a * 10.8).abs() + (dd_b * 19.2).abs());
        // Day 3: delta = [+0.01, −0.005]; holding = 0.10;
        // trade = 0.01×(12−12.2) + (−0.005)×(21−20.8) = −0.003;
        // pnl = 0.097 over equity[2] = 1.01;
        // turnover = 0.01×12.2 + 0.005×20.8 = 0.226.
        let equity2 = ts_a * 11.0 + ts_b * 19.0;
        let eq_s3 = ts_a * 10.0 + ts_b * 20.0;
        let ts2_a = 0.5 * 1.0 * eq_s3 / 10.0;
        let ts2_b = 0.5 * 1.0 * eq_s3 / 20.0;
        let dd2_a = ts2_a - ts_a;
        let dd2_b = ts2_b - ts_b;
        let holding3 = ts_a * (12.0 - 11.0) + ts_b * (21.0 - 19.0);
        let trade3 = dd2_a * (12.0 - 12.2) + dd2_b * (21.0 - 20.8);
        let pnl3 = holding3 + trade3;
        assert_eq!(out.pnl[3], pnl3);
        assert_ratio(out.ret[3], pnl3 / equity2);
        assert_eq!(
            out.turnover[3],
            ((dd2_a * 12.2).abs() + (dd2_b * 20.8).abs()) / equity2
        );
    }

    #[test]
    fn serial_matrix_fixed_at_decision_handcalc() {
        // FixedAtDecision: shares are fixed at the decision-time price
        // (here a constant explicit sizing matrix), so sizing/execution
        // market-value drift stays in the position and never enters any
        // account (cash-error). 2 assets × 3 days, Open benchmark.
        // W = [[0, 0], [0.25, 0.75], [0.25, 0.75]]; sizing = [[10, 20]] × 3;
        // exec(open) = [[12, 18], [12, 18], [11.5, 18.5]];
        // close = [[12, 18], [12, 18], [11, 19]].
        let w = [0.0, 0.0, 0.25, 0.75, 0.25, 0.75];
        let sizing = [10.0, 20.0, 10.0, 20.0, 10.0, 20.0];
        let exec = [12.0, 18.0, 12.0, 18.0, 11.5, 18.5];
        let close = [12.0, 18.0, 12.0, 18.0, 11.0, 19.0];
        let states = all_normal(6);
        let out = run(
            &w,
            &close,
            Some(&sizing),
            &exec,
            &states,
            3,
            2,
            &zero_cost(),
            &open_fixed(),
            0,
            DEFAULT_EPSILON,
            false,
        )
        .unwrap();
        // Day 1 (first active): shares = [0.25/10, 0.75/20] =
        // [0.025, 0.0375] (sizing price, NOT the execution price);
        // exec = close ⇒ trade leg 0; pnl = 0;
        // turnover = 0.025×12 + 0.0375×18 = 0.975.
        let d0: f64 = 0.25 * 1.0 * 1.0 / 10.0;
        let d1: f64 = 0.75 * 1.0 * 1.0 / 20.0;
        assert_eq!(out.pnl[0], 0.0);
        assert_eq!(out.pnl[1], 0.0);
        assert_eq!(out.ret[1], 0.0);
        assert_eq!(out.turnover[1], (d0 * 12.0).abs() + (d1 * 18.0).abs());
        // equity[1] = 0.975 < 1: the 0.025 residual "cash" from the
        // sizing/exec drift is tracked nowhere (cash-error, I-67).
        let equity1 = d0 * 12.0 + d1 * 18.0;
        assert!(equity1 < 1.0, "fixture must show the drift residual");
        // Day 2: equity_sizing = 0.025×10 + 0.0375×20 = 1.0 ⇒ target ≡
        // position ⇒ delta = 0; holding leg = 0.025×(11−12) +
        // 0.0375×(19−18) = 0.0125; denominator = equity[1] = 0.975.
        let pnl2 = d0 * (11.0 - 12.0) + d1 * (19.0 - 18.0);
        assert_eq!(out.pnl[2], pnl2);
        assert_ratio(out.ret[2], pnl2 / equity1);
        assert_eq!(out.turnover[2], 0.0);
    }

    #[test]
    fn serial_matrix_continuous_sizing_handcalc() {
        // ContinuousSizing: sizing_price = realized benchmark (VWAP), so
        // day-end shares = target_notional / realized vwap and the budget
        // frame is the execution frame. 2 assets × 3 days, full-day Vwap.
        // W = [[0, 0], [0.5, 0.5], [0.4, 0.6]];
        // exec(vwap) = [[10, 20], [10, 20], [11, 19]];
        // close = [[10.5, 19.5], [10.5, 19.5], [11.2, 18.8]].
        let w = [0.0, 0.0, 0.5, 0.5, 0.4, 0.6];
        let exec = [10.0, 20.0, 10.0, 20.0, 11.0, 19.0];
        let close = [10.5, 19.5, 10.5, 19.5, 11.2, 18.8];
        let states = all_normal(6);
        let out = run(
            &w,
            &close,
            None,
            &exec,
            &states,
            3,
            2,
            &zero_cost(),
            &vwap_continuous(),
            0,
            DEFAULT_EPSILON,
            false,
        )
        .unwrap();
        // Day 1 (first active): shares = [0.5/10, 0.5/20] = [0.05, 0.025];
        // trade leg = 0.05×(10.5−10) + 0.025×(19.5−20) = 0.0125;
        // turnover = 1.0; equity[1] = 0.05×10.5 + 0.025×19.5 = 1.0125.
        let d0: f64 = 0.5 * 1.0 * 1.0 / 10.0;
        let d1: f64 = 0.5 * 1.0 * 1.0 / 20.0;
        let pnl1 = d0 * (10.5 - 10.0) + d1 * (19.5 - 20.0);
        assert_eq!(out.pnl[1], pnl1);
        assert_ratio(out.ret[1], pnl1 / 1.0);
        assert_eq!(out.turnover[1], (d0 * 10.0).abs() + (d1 * 20.0).abs());
        let equity1 = d0 * 10.5 + d1 * 19.5;
        // Day 2: equity_sizing (exec frame) = 0.05×11 + 0.025×19 = 1.025;
        // target = [0.4×1.025/11, 0.6×1.025/19]; delta rebalances to it.
        // holding leg = 0.05×(11.2−10.5) + 0.025×(18.8−19.5) = 0.0175;
        // trade leg = delta_A×0.2 + delta_B×(−0.2); denominator 1.0125.
        let eq_s2 = d0 * 11.0 + d1 * 19.0;
        let ts_a = 0.4 * 1.0 * eq_s2 / 11.0;
        let ts_b = 0.6 * 1.0 * eq_s2 / 19.0;
        let dd_a = ts_a - d0;
        let dd_b = ts_b - d1;
        let holding2 = d0 * (11.2 - 10.5) + d1 * (18.8 - 19.5);
        let trade2 = dd_a * (11.2 - 11.0) + dd_b * (18.8 - 19.0);
        let pnl2 = holding2 + trade2;
        assert_eq!(out.pnl[2], pnl2);
        assert_ratio(out.ret[2], pnl2 / equity1);
        assert_eq!(
            out.turnover[2],
            ((dd_a * 11.0).abs() + (dd_b * 19.0).abs()) / equity1
        );
    }

    #[test]
    fn serial_matrix_cost_legs_bilateral_handcalc() {
        // I-57: bilateral four rates on executed notional, per-side
        // itemized, always ≥ 0, same-period. Includes the sign case: a fee
        // on a LOSING trade increases the loss (costs are positive
        // deductions, never signed with the trade).
        //
        // cost = buy_fee 0.001 + buy_slippage 0.0005 (buy rate 0.0015),
        //        sell_fee 0.002 + sell_slippage 0.001 (sell rate 0.003).
        // W = [[0, 0], [0.5, 0.5], [0.3, 0.7]]; sizing = [[10, 20]] × 3;
        // exec(open) = [[10, 20], [10, 20], [12, 18]];
        // close = [[9.5, 21], [9.5, 21], [11, 19]].
        let w = [0.0, 0.0, 0.5, 0.5, 0.3, 0.7];
        let sizing = [10.0, 20.0, 10.0, 20.0, 10.0, 20.0];
        let exec = [10.0, 20.0, 10.0, 20.0, 12.0, 18.0];
        let close = [9.5, 21.0, 9.5, 21.0, 11.0, 19.0];
        let cost = MatrixCostDecl {
            buy_fee: 0.001,
            sell_fee: 0.002,
            buy_slippage: 0.0005,
            sell_slippage: 0.001,
        };
        let states = all_normal(6);
        let out = run(
            &w,
            &close,
            Some(&sizing),
            &exec,
            &states,
            3,
            2,
            &cost,
            &open_fixed(),
            0,
            DEFAULT_EPSILON,
            false,
        )
        .unwrap();
        let buy_rate = 0.001 + 0.0005;
        let sell_rate = 0.002 + 0.001;
        let d0: f64 = 0.5 * 1.0 * 1.0 / 10.0;
        let d1: f64 = 0.5 * 1.0 * 1.0 / 20.0;
        // Day 1 (first active, buy side only): buy_notional = 0.05×10 +
        // 0.025×20 = 1.0, buy_cost = 1.0 × 0.0015 = 0.0015; trade leg =
        // 0.05×(9.5−10) + 0.025×(21−20) = 0; pnl = 0 − 0.0015 = −0.0015.
        let trade1 = d0 * (9.5 - 10.0) + d1 * (21.0 - 20.0);
        let buy_notional1 = d0 * 10.0 + d1 * 20.0;
        let pnl1 = trade1 - buy_notional1 * buy_rate;
        assert_eq!(out.pnl[0], 0.0);
        assert_eq!(out.pnl[1], pnl1);
        assert_ratio(out.ret[1], pnl1 / 1.0);
        // Sign case: asset A's trade loses 0.05×(9.5−10) = −0.025 and its
        // fee 0.05×10×0.0015 = 0.00075 is a positive deduction — the fee
        // deepens the loss instead of shrinking with it.
        let loss_a = d0 * (9.5 - 10.0);
        let fee_a = d0 * 10.0 * buy_rate;
        assert!(loss_a < 0.0 && fee_a > 0.0);
        assert!(loss_a - fee_a < loss_a, "fee increases the loss");
        // Day 2: delta = [−0.02, +0.01] (sell A, buy B) at exec [12, 18]:
        // sell_notional = 0.02×12 = 0.24 → sell_cost = 0.24×0.003 = 0.00072;
        // buy_notional = 0.01×18 = 0.18 → buy_cost = 0.18×0.0015 = 0.00027;
        // holding = 0.05×(11−9.5) + 0.025×(19−21) = 0.025;
        // trade = (−0.02)×(11−12) + 0.01×(19−18) = 0.03;
        // pnl = 0.025 + 0.03 − 0.00027 − 0.00072 = 0.05401;
        // turnover = 0.24 + 0.18 = 0.42 over equity[1] = 1.0.
        let eq_s2 = d0 * 10.0 + d1 * 20.0;
        let ts_a = 0.3 * 1.0 * eq_s2 / 10.0;
        let ts_b = 0.7 * 1.0 * eq_s2 / 20.0;
        let dd_a = ts_a - d0;
        let dd_b = ts_b - d1;
        let holding2 = d0 * (11.0 - 9.5) + d1 * (19.0 - 21.0);
        let trade2 = dd_a * (11.0 - 12.0) + dd_b * (19.0 - 18.0);
        let buy_cost2 = dd_b * 18.0 * buy_rate;
        let sell_cost2 = (-dd_a) * 12.0 * sell_rate;
        let pnl2 = holding2 + trade2 - buy_cost2 - sell_cost2;
        assert_eq!(out.pnl[2], pnl2);
        let equity1 = d0 * 9.5 + d1 * 21.0;
        assert_ratio(out.ret[2], pnl2 / equity1);
        assert_eq!(out.turnover[2], (dd_a * 12.0).abs() + (dd_b * 18.0).abs());
    }

    #[test]
    fn serial_matrix_cost_same_period() {
        // I-57: the cost of a rebalance is charged in the trade's OWN
        // period — never lagged, never bled into later days. Full swing
        // A→B on day 2 (turnover = 2 boundary, cross-ref I-58).
        //
        // cost = buy 0.001 / sell 0.002 (no slippage); exec = close
        // = [[10, 20]] × 4; W = [[0, 0], [1, 0], [0, 1], [0, 1]].
        let w = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0];
        let close = [10.0, 20.0, 10.0, 20.0, 10.0, 20.0, 10.0, 20.0];
        let sizing = [10.0, 20.0, 10.0, 20.0, 10.0, 20.0, 10.0, 20.0];
        let cost = MatrixCostDecl {
            buy_fee: 0.001,
            sell_fee: 0.002,
            buy_slippage: 0.0,
            sell_slippage: 0.0,
        };
        let states = all_normal(8);
        let out = run(
            &w,
            &close,
            Some(&sizing),
            &close,
            &states,
            4,
            2,
            &cost,
            &close_fixed(),
            0,
            DEFAULT_EPSILON,
            false,
        )
        .unwrap();
        // Day 1 (first active): buy 1/10 of A; cost = 1.0×0.001 charged
        // ON day 1.
        let d0: f64 = 1.0 * 1.0 * 1.0 / 10.0;
        let pnl1 = -(d0 * 10.0 * 0.001);
        assert_eq!(out.pnl[0], 0.0);
        assert_eq!(out.pnl[1], pnl1);
        assert_ratio(out.ret[1], pnl1 / 1.0);
        // Day 2: sell A (1.0 notional × 0.002) + buy B (1.0 notional ×
        // 0.001), both charged ON day 2: pnl = −0.003; constant prices ⇒
        // both legs 0; turnover = (1.0 + 1.0) / 1.0 = 2 (full turnover).
        let dd_a = 0.0 - d0;
        let dd_b = 1.0 * 1.0 * (d0 * 10.0) / 20.0 - 0.0;
        let pnl2 = 0.0 - dd_b * 20.0 * 0.001 - (-dd_a) * 10.0 * 0.002;
        assert_eq!(out.pnl[2], pnl2);
        let equity1 = d0 * 10.0 + 0.0 * 20.0;
        assert_ratio(out.ret[2], pnl2 / equity1);
        assert_eq!(
            out.turnover[2],
            ((dd_a * 10.0).abs() + (dd_b * 20.0).abs()) / equity1
        );
        // Day 3: no trade, no cost bleed — exactly 0.
        assert_eq!(out.pnl[3], 0.0);
        assert_eq!(out.ret[3], 0.0);
        assert_eq!(out.turnover[3], 0.0);
    }

    #[test]
    fn serial_matrix_sigma_w_assembly_check() {
        // I-65/E-8: ΣW[t] = 1 within relative 1e-6 per ACTIVE day (value
        // in code), checked per day at construction. cr-071a composition:
        // no-exec rows (t < eff_warmup) are exactly zero per R3-c, so the
        // ΣW check binds active days only — the fixtures below all carry
        // the zero day-0 row and pass it.
        let close = [10.0, 20.0, 10.0, 20.0, 10.0, 20.0];
        let sizing = [10.0, 20.0, 10.0, 20.0, 10.0, 20.0];
        let states = all_normal(6);
        // (a) ΣW = 1 + 5e-7 within tolerance on the active rows → accepted.
        let w_ok = [0.0, 0.0, 0.5, 0.5000005, 0.5, 0.5];
        let out = run(
            &w_ok,
            &close,
            Some(&sizing),
            &close,
            &states,
            3,
            2,
            &zero_cost(),
            &close_fixed(),
            0,
            DEFAULT_EPSILON,
            false,
        )
        .unwrap();
        assert_eq!(out.ret.len(), 3);
        // (b) ΣW = 1 + 2e-6 outside tolerance on an active row → assembly Err.
        let w_bad = [0.0, 0.0, 0.5, 0.500002, 0.5, 0.5];
        assert!(
            run(
                &w_bad,
                &close,
                Some(&sizing),
                &close,
                &states,
                3,
                2,
                &zero_cost(),
                &close_fixed(),
                0,
                DEFAULT_EPSILON,
                false,
            )
            .is_err()
        );
        // (c) the check binds EVERY active day: a later-day violation rejects.
        let w_bad_day3 = [0.0, 0.0, 0.5, 0.5, 0.4, 0.400003];
        assert!(
            run(
                &w_bad_day3,
                &close,
                Some(&sizing),
                &close,
                &states,
                3,
                2,
                &zero_cost(),
                &close_fixed(),
                0,
                DEFAULT_EPSILON,
                false,
            )
            .is_err()
        );
    }

    #[test]
    fn serial_matrix_sigma_w_time_varying_reject() {
        // I-65/E-8: time-varying ΣW across ACTIVE days (self-carried
        // timing exposure) is an assembly rejection UNLESS the declared
        // waiver. (cr-071a: the no-exec day-0 row is exactly zero and not
        // part of the comparison.)
        let close = [10.0, 20.0, 10.0, 20.0, 11.0, 19.0];
        let sizing = [10.0, 20.0, 10.0, 20.0, 10.0, 20.0];
        let states = all_normal(6);
        let w = [0.0, 0.0, 0.6, 0.4, 0.3, 0.2]; // active ΣW: 1.0 → 0.5
        let args = (&close, Some(&sizing[..]), &close[..], &states[..]);
        assert!(
            run(
                &w,
                args.0,
                args.1,
                args.2,
                args.3,
                3,
                2,
                &zero_cost(),
                &close_fixed(),
                0,
                DEFAULT_EPSILON,
                false,
            )
            .is_err(),
            "undeclared time-varying ΣW must reject"
        );
        let out = run(
            &w,
            args.0,
            args.1,
            args.2,
            args.3,
            3,
            2,
            &zero_cost(),
            &close_fixed(),
            0,
            DEFAULT_EPSILON,
            true,
        )
        .unwrap();
        assert_eq!(out.ret.len(), 3);
        assert_eq!(out.pnl.len(), 3);
        assert_eq!(out.turnover.len(), 3);
    }

    #[test]
    fn serial_matrix_sigma_w_waiver_ret_pnl() {
        // I-65/E-8 declared waiver with the cr-071a BOOKSIZE ANCHOR (Ethan
        // ruling 2026-08-19, option A): under a declared waiver the step-1b
        // budget anchor is the constant booksize ≡ 1 — the undeployed
        // fraction is cash semantics and does NOT compound into the anchor
        // (the cr-071 geometric de-investment was surfaced by this golden
        // and superseded by cr-071a). ret reflects only the invested part —
        // a 50% position up 10% gives ret = 10% — while the sidecar pnl
        // shows the timing contribution per unit booksize (= 5%).
        //
        // 1 asset × 3 days, waiver declared, ΣW = 0.5 on the active rows;
        // exec = close = [10, 10, 11]; sizing = [10, 10, 10].
        let w = [0.0, 0.5, 0.5];
        let close = [10.0, 10.0, 11.0];
        let sizing = [10.0, 10.0, 10.0];
        let states = all_normal(3);
        let out = run(
            &w,
            &close,
            Some(&sizing),
            &close,
            &states,
            3,
            1,
            &zero_cost(),
            &close_fixed(),
            0,
            DEFAULT_EPSILON,
            true,
        )
        .unwrap();
        // Day 1 (first active): invest 50% of booksize: 0.5×1/10 = 0.05
        // shares; equity = 0.5. trade leg 0 (exec = close); turnover 0.5.
        let d0: f64 = 0.5 * 1.0 * 1.0 / 10.0;
        assert_eq!(out.pnl[0], 0.0);
        assert_eq!(out.pnl[1], 0.0);
        assert_eq!(out.ret[1], 0.0);
        assert_eq!(out.turnover[1], (d0 * 10.0).abs() / 1.0);
        // Day 2: the ANCHOR holds — equity_sizing := 1 (constant booksize,
        // NOT the holdings value 0.5) ⇒ holding_w = 0.05×10/1 = 0.5 ≡ W ⇒
        // target ≡ position ⇒ delta = 0: the position HOLDS ≈0.5 notional,
        // drifting with prices (no daily halving). holding leg =
        // 0.05×(11−10) = 0.05; open_asset = equity[1] = 0.5 ⇒
        // ret = 0.05 / 0.5 = 10% (invested part only); pnl = 0.05 = 5%
        // of booksize ≡ 1 (the timing contribution, visible ONLY here);
        // turnover = 0 (no rebalance trade under the anchor).
        let pnl2 = d0 * (11.0 - 10.0);
        assert_eq!(out.pnl[2], pnl2);
        let equity1 = d0 * 10.0;
        assert_ratio(out.ret[2], pnl2 / equity1);
        assert_ratio(out.ret[2], 0.1);
        assert_eq!(out.turnover[2], 0.0);
    }

    #[test]
    fn serial_matrix_sigma_w_waiver_denominator_floor() {
        // I-60/E-8 ε-floor (design spec (cr-071-accept),
        // default 1e-8 in code): on open_asset < ε days ret is zeroed and
        // the sidecar pnl is authoritative; turnover shares the floor.
        // Under the cr-071a booksize anchor the tiny position is held
        // constant (target ≡ position ⇒ delta = 0 even before the floor).
        //
        // 1 asset × 3 days, waiver declared, ΣW = 1e-9 on the active rows;
        // exec = close = [10, 10, 11]; sizing = [10, 10, 10].
        let w = [0.0, 1e-9, 1e-9];
        let close = [10.0, 10.0, 11.0];
        let sizing = [10.0, 10.0, 10.0];
        let states = all_normal(3);
        let out = run(
            &w,
            &close,
            Some(&sizing),
            &close,
            &states,
            3,
            1,
            &zero_cost(),
            &close_fixed(),
            0,
            DEFAULT_EPSILON,
            true,
        )
        .unwrap();
        // Day 1 (first active): position[0] ≡ 0 ⇒ open_asset = 1 ≥ ε, no
        // floor: buy 1e-9×1/10 = 1e-10 shares; turnover = 1e-9 over 1.
        let d0: f64 = 1e-9 * 1.0 * 1.0 / 10.0;
        assert_eq!(out.pnl[0], 0.0);
        assert_eq!(out.pnl[1], 0.0);
        assert_eq!(out.ret[1], 0.0);
        assert_eq!(out.turnover[1], (d0 * 10.0).abs() / 1.0);
        // Day 2: open_asset = equity[1] = 1e-9 < ε = 1e-8 ⇒ FLOOR:
        // ret = 0 and turnover = 0, while pnl stays authoritative:
        // holding leg = 1e-10×(11−10) = 1e-10 ≠ 0.
        let equity1 = d0 * 10.0;
        assert!(equity1 < DEFAULT_EPSILON, "fixture must hit the floor");
        assert_eq!(out.ret[2], 0.0);
        assert_eq!(out.turnover[2], 0.0);
        let pnl2 = d0 * (11.0 - 10.0);
        assert_eq!(out.pnl[2], pnl2);
        assert!(out.pnl[2] != 0.0, "pnl is the authoritative series");
    }

    #[test]
    fn serial_matrix_sigma_w_waiver_all_zero_liquidates_daily_and_sparse() {
        // AF-020: under allow_cash=True (`sigma_w_waiver=true`), an explicit
        // all-zero target row must liquidate sellable holdings to 100% cash
        // under both Daily and Sparse schedules while respecting sell locks.
        let w = [
            0.0, 0.0, // t=0 lag row
            1.0, 0.0, // t=1 enter 100% asset 0
            0.0, 0.0, // t=2 explicit 100% cash liquidation
            0.0, 0.0, // t=3 remain in cash while price jumps +10%
        ];
        let close = [100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 110.0, 110.0];
        let states = all_normal(8);
        let vwap_model = OrderExecutionModel {
            benchmark: ExecutionBenchmark::CanonicalDailyVwap,
            sizing: SizingPolicy::ContinuousSizing,
        };
        for schedule in [
            RebalanceSchedule::Daily,
            RebalanceSchedule::Sparse { threshold: 1.0 },
        ] {
            let out = serial_matrix_t2(
                &w,
                &close,
                None,
                &close,
                &states,
                4,
                2,
                &zero_cost(),
                &vwap_model,
                &schedule,
                1,
                1e-12,
                true,
                false,
            )
            .unwrap();
            assert!((out.turnover[1] - 1.0).abs() < 1e-12);
            assert!((out.turnover[2] - 1.0).abs() < 1e-12);
            assert!((out.turnover[3] - 0.0).abs() < 1e-12);
            assert!((out.pnl[3] - 0.0).abs() < 1e-12);
        }

        // LimitDown on day 2 blocks selling asset 0 so it stays pinned through day 2.
        let mut locked_states = all_normal(8);
        locked_states[4] = TradableState::LimitDown;
        let out_locked = serial_matrix_t2(
            &w,
            &close,
            None,
            &close,
            &locked_states,
            4,
            2,
            &zero_cost(),
            &vwap_model,
            &RebalanceSchedule::Daily,
            1,
            1e-12,
            true,
            false,
        )
        .unwrap();
        assert!((out_locked.turnover[2] - 0.0).abs() < 1e-12);
        // Day 3 unlocks and liquidates at 110.0
        assert!((out_locked.turnover[3] - 1.1).abs() < 1e-12);
    }

    #[test]
    fn serial_matrix_illegal_execution_model_reject() {
        // I-64/E-12: illegal OrderExecutionModel combinations reject at
        // construction — no runtime silent degradation. The Open/Close
        // "realized-price sizing" prohibition binds in its executor form:
        // ContinuousSizing sets sizing_price = realized benchmark, so
        // Open/Close + ContinuousSizing IS sizing at the benchmark's own
        // realized price.
        // (cr-071a: the W fixture carries the zero day-0 row per R3-c.)
        let w = [0.0, 1.0];
        let close = [10.0, 10.0];
        let sizing = [10.0, 10.0];
        let states = all_normal(2);
        let try_model = |execution: OrderExecutionModel, sizing: Option<&[f64]>| {
            run(
                &w,
                &close,
                sizing,
                &close,
                &states,
                2,
                1,
                &zero_cost(),
                &execution,
                0,
                DEFAULT_EPSILON,
                false,
            )
        };
        let model = |benchmark, sizing_policy| OrderExecutionModel {
            benchmark,
            sizing: sizing_policy,
        };
        // Open/Close + ContinuousSizing — always rejected.
        assert!(
            try_model(
                model(ExecutionBenchmark::Open, SizingPolicy::ContinuousSizing),
                None
            )
            .is_err()
        );
        assert!(
            try_model(
                model(ExecutionBenchmark::Close, SizingPolicy::ContinuousSizing),
                None
            )
            .is_err()
        );
        // Vwap/Twap start ≥ end — rejected (both sizing policies).
        let bad_windows = [
            ExecutionBenchmark::Vwap {
                start: LocalTimeOfDay(0.5),
                end: LocalTimeOfDay(0.5),
            },
            ExecutionBenchmark::Vwap {
                start: LocalTimeOfDay(0.75),
                end: LocalTimeOfDay(0.25),
            },
            ExecutionBenchmark::Twap {
                start: LocalTimeOfDay(1.0),
                end: LocalTimeOfDay(0.0),
            },
        ];
        for benchmark in bad_windows {
            assert!(
                try_model(
                    model(benchmark, SizingPolicy::FixedAtDecision),
                    Some(&sizing)
                )
                .is_err()
            );
            assert!(try_model(model(benchmark, SizingPolicy::ContinuousSizing), None).is_err());
        }
        // Legal combinations pass.
        let ok_models = [
            (
                model(ExecutionBenchmark::Open, SizingPolicy::FixedAtDecision),
                Some(&sizing[..]),
            ),
            (
                model(ExecutionBenchmark::Close, SizingPolicy::FixedAtDecision),
                Some(&sizing[..]),
            ),
            (
                model(
                    ExecutionBenchmark::Vwap {
                        start: LocalTimeOfDay(0.0),
                        end: LocalTimeOfDay(1.0),
                    },
                    SizingPolicy::ContinuousSizing,
                ),
                None,
            ),
            (
                model(
                    ExecutionBenchmark::Twap {
                        start: LocalTimeOfDay(0.25),
                        end: LocalTimeOfDay(0.75),
                    },
                    SizingPolicy::FixedAtDecision,
                ),
                Some(&sizing[..]),
            ),
        ];
        for (execution, sizing) in ok_models {
            assert!(try_model(execution, sizing).is_ok());
        }
    }

    #[test]
    fn serial_matrix_missing_declarations_fail_closed() {
        // I-64/E-12: missing declarations fail closed at construction.
        // (TradingConstraints presence is type-enforced at
        // `ResearchMode::run_serial_matrix` — a unit struct with no
        // Option/default, so "undeclared" does not compile; E-3.)
        // (cr-071a: the W fixtures carry the zero day-0 row per R3-c.)
        let close = [10.0, 20.0, 10.0, 20.0, 11.0, 19.0];
        let sizing = [10.0, 20.0, 10.0, 20.0, 10.0, 20.0];
        let states = all_normal(6);
        let w_ok = [0.0, 0.0, 0.5, 0.5, 0.5, 0.5];
        let base = |w: &[f64], sizing: Option<&[f64]>| {
            run(
                w,
                &close,
                sizing,
                &close,
                &states,
                3,
                2,
                &zero_cost(),
                &close_fixed(),
                0,
                DEFAULT_EPSILON,
                false,
            )
        };
        // Missing sizing_price under FixedAtDecision (E-1 required role).
        assert!(base(&w_ok, None).is_err());
        // W missing (NaN) = Err, never filled (E-12).
        let w_nan = [0.0, 0.0, 0.5, f64::NAN, 0.5, 0.5];
        assert!(base(&w_nan, Some(&sizing)).is_err());
        // W[i] < 0 under long-only (E-8; ΣW = 1 holds, isolating the rule).
        let w_negative = [0.0, 0.0, 1.1, -0.1, 0.5, 0.5];
        assert!(base(&w_negative, Some(&sizing)).is_err());
        // Undeclared time-varying ΣW across active days (E-8).
        let w_timing = [0.0, 0.0, 0.6, 0.4, 0.3, 0.2];
        assert!(base(&w_timing, Some(&sizing)).is_err());
        // Axis lengths must be exact-equal (single market/calendar, A-16).
        assert!(
            run(
                &w_ok,
                &close[..2],
                Some(&sizing),
                &close,
                &states,
                3,
                2,
                &zero_cost(),
                &close_fixed(),
                0,
                DEFAULT_EPSILON,
                false,
            )
            .is_err()
        );
        // Empty axes reject.
        assert!(
            run(
                &[],
                &[],
                None,
                &[],
                &[],
                0,
                0,
                &zero_cost(),
                &close_fixed(),
                0,
                DEFAULT_EPSILON,
                false,
            )
            .is_err()
        );
        // The valid declaration passes.
        assert!(base(&w_ok, Some(&sizing)).is_ok());
    }

    #[test]
    fn serial_matrix_cash_error_caliber_handcalc() {
        // I-67 cash-error caliber: no cash, no fills, no account — the
        // FixedAtDecision sizing/execution market-value drift never enters
        // an account, the residual cash never joins the return
        // denominator, and the three-segment PnL (holding + trade − cost)
        // is bitwise vs handcalc daily returns.
        //
        // 2 assets × 4 days, Open + FixedAtDecision, zero cost.
        // W = [[0, 0], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5]];
        // sizing = [[10, 20]] × 4;
        // exec(open) = [[9.5, 20.5], [9.5, 20.5], [10.5, 19.5], [11, 22]];
        // close = [[10, 20], [10, 20], [11, 19], [12, 21]].
        let w = [0.0, 0.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5];
        let sizing = [10.0, 20.0, 10.0, 20.0, 10.0, 20.0, 10.0, 20.0];
        let exec = [9.5, 20.5, 9.5, 20.5, 10.5, 19.5, 11.0, 22.0];
        let close = [10.0, 20.0, 10.0, 20.0, 11.0, 19.0, 12.0, 21.0];
        let states = all_normal(8);
        let out = run(
            &w,
            &close,
            Some(&sizing),
            &exec,
            &states,
            4,
            2,
            &zero_cost(),
            &open_fixed(),
            0,
            DEFAULT_EPSILON,
            false,
        )
        .unwrap();
        // Day 1 (first active): spend = 0.05×9.5 + 0.025×20.5 = 0.9875 of
        // the 1.0 booksize — the 0.0125 residual cash exists in NO account
        // and in NO later denominator. Trade leg = 0.05×(10−9.5) +
        // 0.025×(20−20.5) = 0.0125 (three segments: holding 0 + trade − 0).
        let d0: f64 = 0.5 * 1.0 * 1.0 / 10.0;
        let d1: f64 = 0.5 * 1.0 * 1.0 / 20.0;
        let pnl1 = d0 * (10.0 - 9.5) + d1 * (20.0 - 20.5);
        assert_eq!(out.pnl[0], 0.0);
        assert_eq!(out.pnl[1], pnl1);
        assert_ratio(out.ret[1], pnl1 / 1.0);
        assert_eq!(out.turnover[1], (d0 * 9.5).abs() + (d1 * 20.5).abs());
        // equity[1] = 1.0 (holdings only; the residual cash is absent).
        let equity1 = d0 * 10.0 + d1 * 20.0;
        // Day 2: delta = 0 (constant sizing) ⇒ pnl = holding leg =
        // 0.05×(11−10) + 0.025×(19−20) = 0.025; denominator = equity[1]
        // = 1.0 — NOT 1.0 + residual cash, NOT a compounded NAV.
        let pnl2 = d0 * (11.0 - 10.0) + d1 * (19.0 - 20.0);
        assert_eq!(out.pnl[2], pnl2);
        assert_ratio(out.ret[2], pnl2 / equity1);
        assert_eq!(out.turnover[2], 0.0);
        // Day 3: holding leg = 0.05×(12−11) + 0.025×(21−19) = 0.10;
        // denominator = equity[2] = 1.025 (holdings mark-to-market only).
        let equity2 = d0 * 11.0 + d1 * 19.0;
        let pnl3 = d0 * (12.0 - 11.0) + d1 * (21.0 - 19.0);
        assert_eq!(out.pnl[3], pnl3);
        assert_ratio(out.ret[3], pnl3 / equity2);
        assert_eq!(out.turnover[3], 0.0);
    }

    #[test]
    fn serial_matrix_booksize_invariance_bitwise() {
        // I-61: the same proportional W at booksize 1 vs booksize
        // BOOKSIZE = 4 (= 2², exact f64 scaling) yields a bitwise-identical
        // daily ret (and turnover) series; pnl scales by exactly the
        // booksize factor. Canonical booksize ≡ 1.
        let (w, sizing, close) = three_day_inputs();
        let exec = [9.8, 20.2, 9.8, 20.2, 10.9, 19.1, 11.9, 20.9];
        let states = all_normal(8);
        let out1 = run(
            &w,
            &close,
            Some(&sizing),
            &exec,
            &states,
            4,
            2,
            &zero_cost(),
            &open_fixed(),
            0,
            DEFAULT_EPSILON,
            false,
        )
        .unwrap();
        let out4 = serial_matrix_t2_scaled(
            &w,
            &close,
            Some(&sizing),
            &exec,
            &states,
            4,
            2,
            &zero_cost(),
            &open_fixed(),
            &RebalanceSchedule::Daily,
            0,
            DEFAULT_EPSILON,
            false,
            false,
            4.0,
        )
        .unwrap();
        assert_eq!(out1.ret, out4.ret, "ret series bitwise identical");
        assert_eq!(out1.turnover, out4.turnover, "turnover bitwise identical");
        for t in 0..out1.pnl.len() {
            assert_eq!(out4.pnl[t], 4.0 * out1.pnl[t], "pnl scales exactly");
        }
    }

    #[test]
    fn run_serial_matrix_wraps_research_result() {
        // E-10 wrapper (stage-1 wiring; not a locked golden id): bar_form
        // gate, pnl/turnover carrier = Some, compound NAV synthesis from
        // ret at the report stage, empty fills. cr-071a: the fixture
        // carries the zero day-0 row (R3-c) and the R3-b same-day carrier
        // defaults to false.
        let w = [0.0, 0.0, 0.5, 0.5, 0.5, 0.5];
        let close = [10.0, 20.0, 10.0, 20.0, 11.0, 22.0];
        let sizing = [10.0, 20.0, 10.0, 20.0, 10.0, 20.0];
        let exec = [9.5, 19.0, 9.5, 19.0, 10.5, 21.0];
        let states = all_normal(6);
        let dates = vec![
            TradingDate::from_days(1),
            TradingDate::from_days(2),
            TradingDate::from_days(3),
        ];
        let mut config = ResearchConfig::raw();
        config.capital = 1.0;
        let mode = ResearchMode::new();
        let call = |config: &ResearchConfig| {
            mode.run_serial_matrix(
                config,
                &dates,
                &w,
                &close,
                Some(&sizing),
                &exec,
                &states,
                2,
                &zero_cost(),
                &open_fixed(),
                &TradingConstraints::strict_factor(),
                &RebalanceSchedule::Daily,
                0,
                DEFAULT_EPSILON,
                false,
                false,
            )
        };
        // Gate: any non-SerialMatrix bar_form rejects.
        config.bar_form = BarComputeForm::MatrixScreen;
        assert!(call(&config).is_err());
        config.bar_form = BarComputeForm::SerialMatrix;
        let result = call(&config).unwrap();
        let kernel = run(
            &w,
            &close,
            Some(&sizing),
            &exec,
            &states,
            3,
            2,
            &zero_cost(),
            &open_fixed(),
            0,
            DEFAULT_EPSILON,
            false,
        )
        .unwrap();
        // Carrier (cr-071-accept item 7): T2 always Some, equal to the
        // kernel series; returns = kernel ret.
        assert_eq!(result.pnl.as_deref(), Some(&kernel.pnl[..]));
        assert_eq!(result.turnover.as_deref(), Some(&kernel.turnover[..]));
        assert_eq!(result.returns, kernel.ret);
        // NAV synthesized compound from ret: nav[t] = nav[t−1]×(1+ret[t]);
        // the no-exec day-0 row leaves NAV flat (ret[0] = 0).
        let nav0 = 1.0 * (1.0 + kernel.ret[0]);
        let nav1 = nav0 * (1.0 + kernel.ret[1]);
        let nav2 = nav1 * (1.0 + kernel.ret[2]);
        assert_eq!(nav0, 1.0, "NAV flat on the no-exec day");
        assert_eq!(
            result.nav,
            vec![(dates[0], nav0), (dates[1], nav1), (dates[2], nav2)]
        );
        // No fills, no account (I-67); report axis = the declared dates.
        assert!(result.fills.is_empty());
        assert_eq!(result.report.dates, dates);
        // Report turnover keeps the A-15 single-sided /2/n weight caliber
        // on the declared W: (|0|+|0| + |0.5|+|0.5| + 0) / 2 / 3 = 1/6.
        assert_eq!(result.report.turnover, 1.0 / 2.0 / 3.0);
    }

    // -----------------------------------------------------------------------
    // Stage 2 (B13 2b): the remaining locked ids — PinAndRedistribute
    // family, limit/missing families, schedule, boundary/turnover, and the
    // seam/anchor goldens; cr-071a rework (day-0 no-exec rows per R3-c,
    // waiver booksize anchor). Same handcalc discipline as stage 1.
    // -----------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    // test driver = the kernel argument list with an explicit schedule (Sparse goldens; default lagged contract)
    fn run_sched(
        w: &[f64],
        close: &[f64],
        sizing: Option<&[f64]>,
        exec: &[f64],
        states: &[TradableState],
        n: usize,
        n_assets: usize,
        cost: &MatrixCostDecl,
        execution: &OrderExecutionModel,
        schedule: &RebalanceSchedule,
        warmup_days: usize,
        epsilon: f64,
        waiver: bool,
    ) -> Result<SerialMatrixOutput, ExecError> {
        serial_matrix_t2(
            w,
            close,
            sizing,
            exec,
            states,
            n,
            n_assets,
            cost,
            execution,
            schedule,
            warmup_days,
            epsilon,
            waiver,
            false,
        )
    }

    #[test]
    fn serial_matrix_pin_and_redistribute_handcalc() {
        // I-54/E-3: blocked names pinned at holding occupying budget h_b;
        // the tradable set is pro-rata scaled to fill ΣW − h_b; total
        // exposure = ΣW = 1; the redistribution trades are real trades and
        // count into turnover and cost.
        //
        // 3 assets × 3 days, Open + FixedAtDecision, buy rate 0.001 / sell
        // rate 0.002. Day 1 (first active): W = [0.4, 0.3, 0.3], sizing =
        // [10, 20, 25], exec = [9.5, 19, 24], close = [10, 20, 25].
        // Day 2: A Suspended; W = [0.2, 0.5, 0.3]; sizing constant;
        // exec = [10.5, 20.5, 25.5]; close = [11, 21, 26].
        let w = [0.0, 0.0, 0.0, 0.4, 0.3, 0.3, 0.2, 0.5, 0.3];
        let sizing = [10.0, 20.0, 25.0, 10.0, 20.0, 25.0, 10.0, 20.0, 25.0];
        let exec = [9.5, 19.0, 24.0, 9.5, 19.0, 24.0, 10.5, 20.5, 25.5];
        let close = [10.0, 20.0, 25.0, 10.0, 20.0, 25.0, 11.0, 21.0, 26.0];
        let states = [
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Suspended,
            TradableState::Normal,
            TradableState::Normal,
        ];
        let cost = MatrixCostDecl {
            buy_fee: 0.001,
            sell_fee: 0.002,
            buy_slippage: 0.0,
            sell_slippage: 0.0,
        };
        let out = run(
            &w,
            &close,
            Some(&sizing),
            &exec,
            &states,
            3,
            3,
            &cost,
            &open_fixed(),
            0,
            DEFAULT_EPSILON,
            false,
        )
        .unwrap();
        // Day 1 (first active): delta = [0.04, 0.015, 0.012];
        // trade leg = 0.04×0.5 + 0.015×1 + 0.012×1 = 0.047;
        // buy_notional = 0.04×9.5 + 0.015×19 + 0.012×24 = 0.953;
        // pnl = 0.047 − 0.953×0.001 = 0.046047; turnover = 0.953.
        let d0: f64 = 0.4 * 1.0 * 1.0 / 10.0;
        let d1: f64 = 0.3 * 1.0 * 1.0 / 20.0;
        let d2: f64 = 0.3 * 1.0 * 1.0 / 25.0;
        let trade1 = d0 * (10.0 - 9.5) + d1 * (20.0 - 19.0) + d2 * (25.0 - 24.0);
        let buy_n1 = d0 * 9.5 + d1 * 19.0 + d2 * 24.0;
        let pnl1 = trade1 - buy_n1 * 0.001;
        assert_eq!(out.pnl[0], 0.0);
        assert_eq!(out.pnl[1], pnl1);
        assert_ratio(out.ret[1], pnl1 / 1.0);
        assert_eq!(
            out.turnover[1],
            (d0 * 9.5).abs() + (d1 * 19.0).abs() + (d2 * 24.0).abs()
        );
        let equity1 = d0 * 10.0 + d1 * 20.0 + d2 * 25.0;
        // Day 2: equity_sizing = 1.0; holding_w = [0.4, 0.3, 0.3].
        // raw intent = [−0.02, +0.01, 0]; A Suspended ⇒ blocked (direction
        // irrelevant). h_b = 0.4; Σ_tradable W = 0.8;
        // scale = (1 − 0.4) / 0.8 = 0.75.
        // targets: B = 0.5×0.75×1/20 = 0.01875, C = 0.3×0.75×1/25 = 0.009;
        // delta = [0 (pinned), +0.00375, −0.003].
        let eq_s2 = d0 * 10.0 + d1 * 20.0 + d2 * 25.0;
        let h_b = d0 * 10.0 / eq_s2;
        let scale = (1.0 - h_b) / 0.8;
        let ts_b = 0.5 * scale * eq_s2 / 20.0;
        let ts_c = 0.3 * scale * eq_s2 / 25.0;
        let dd_b = ts_b - d1;
        let dd_c = ts_c - d2;
        assert!(dd_b > 0.0 && dd_c < 0.0, "redistribution trades both ways");
        // Exposure identity: post-trade sizing-frame exposure = ΣW = 1
        // (pinned holding 0.4 + scaled tradable 0.375 + 0.225; the real-
        // valued identity holds by the scale construction, the f64 sum
        // carries 1ulp reduction noise).
        let exposure = d0 * 10.0 + ts_b * 20.0 + ts_c * 25.0;
        assert_ratio(exposure, 1.0);
        // holding = 0.04 + 0.015 + 0.012 = 0.067;
        // trade = 0.00375×0.5 + (−0.003)×0.5 = 0.000375;
        // buy_notional = 0.076875 → cost 0.000076875;
        // sell_notional = 0.0765 → cost 0.000153;
        // pnl = 0.067145125; turnover = 0.153375 over equity[1] = 1.0.
        let holding2 = d0 * (11.0 - 10.0) + d1 * (21.0 - 20.0) + d2 * (26.0 - 25.0);
        let trade2 = dd_b * (21.0 - 20.5) + dd_c * (26.0 - 25.5);
        let buy_n2 = dd_b * 20.5;
        let sell_n2 = (-dd_c) * 25.5;
        let pnl2 = holding2 + trade2 - buy_n2 * 0.001 - sell_n2 * 0.002;
        assert_eq!(out.pnl[2], pnl2);
        assert_ratio(out.ret[2], pnl2 / equity1);
        assert_eq!(
            out.turnover[2],
            ((dd_b * 20.5).abs() + (dd_c * 25.5).abs()) / equity1
        );
    }

    #[test]
    fn serial_matrix_pin_all_on_nonpositive_scale() {
        // I-55: Σ_tradable W = 0 or scale ≤ 0 ⇒ tradable names ALSO pinned
        // at holding, no trading that day; target = 0 disguised liquidation
        // is forbidden (tiers v10).
        //
        // (a) Σ_tradable W = 0: 2 assets × 4 days, Open + FixedAtDecision,
        // zero cost. Day 2: A Suspended, W = [1, 0] ⇒ the tradable set's W
        // sums to 0 — B's raw sell intent (−0.025) is NOT executed.
        // W = [[0, 0], [0.5, 0.5], [1, 0], [0.5, 0.5]];
        // sizing = [[10, 20]] × 4;
        // exec = [[9.5, 19], [9.5, 19], [10.5, 20.5], [11.5, 21.5]];
        // close = [[10, 20], [10, 20], [11, 21], [12, 22]].
        let w = [0.0, 0.0, 0.5, 0.5, 1.0, 0.0, 0.5, 0.5];
        let sizing = [10.0, 20.0, 10.0, 20.0, 10.0, 20.0, 10.0, 20.0];
        let exec = [9.5, 19.0, 9.5, 19.0, 10.5, 20.5, 11.5, 21.5];
        let close = [10.0, 20.0, 10.0, 20.0, 11.0, 21.0, 12.0, 22.0];
        let states = [
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Suspended,
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Normal,
        ];
        let out = run(
            &w,
            &close,
            Some(&sizing),
            &exec,
            &states,
            4,
            2,
            &zero_cost(),
            &open_fixed(),
            0,
            DEFAULT_EPSILON,
            false,
        )
        .unwrap();
        let d0: f64 = 0.5 * 1.0 * 1.0 / 10.0;
        let d1: f64 = 0.5 * 1.0 * 1.0 / 20.0;
        // Day 1 (first active): trade leg = 0.05; turnover = 0.95;
        // equity[1] = 1.0.
        let pnl1 = d0 * (10.0 - 9.5) + d1 * (20.0 - 19.0);
        assert_eq!(out.pnl[0], 0.0);
        assert_eq!(out.pnl[1], pnl1);
        assert_eq!(out.turnover[1], (d0 * 9.5).abs() + (d1 * 19.0).abs());
        // Day 2: h_b = 0.5, Σ_tradable W = 0 ⇒ pin-all guard fires (the
        // gate operand itself: (1 − 0.5) / 0 is never used).
        let sum_tradable_a = 0.0_f64;
        assert_eq!(sum_tradable_a, 0.0, "Σ_tradable W = 0 case");
        assert_eq!(out.pnl[2], d0 * (11.0 - 10.0) + d1 * (21.0 - 20.0));
        assert_eq!(out.turnover[2], 0.0);
        // Day 3: position INTACT (no disguised liquidation on day 2):
        // targets ≡ position ⇒ delta = 0, turnover = 0, and the holding leg
        // keeps accruing on the original [0.05, 0.025] position.
        let equity2 = d0 * 11.0 + d1 * 21.0;
        let pnl3 = d0 * (12.0 - 11.0) + d1 * (22.0 - 21.0);
        assert_eq!(out.pnl[3], pnl3);
        assert_ratio(out.ret[3], pnl3 / equity2);
        assert_eq!(out.turnover[3], 0.0);

        // (b) scale < 0 under the cr-071a BOOKSIZE ANCHOR: with the waiver
        // declared, the budget anchor is the constant booksize ≡ 1, so
        // holding_w is the absolute sizing-frame notional — a blocked
        // holding can exceed the declared ΣW. 2 assets × 4 days, waiver.
        // Day 1: W = [0.5, 0.5] (ΣW = 1) buys [0.05, 0.025] at sizing
        // [10, 20]. Day 2: A Suspended; A's sizing price jumps to 30 ⇒
        // holding_w = [0.05×30/1, 0.025×20/1] = [1.5, 0.5]; W = [0.1, 0.1]
        // (ΣW = 0.2) ⇒ h_b = 1.5 > ΣW ⇒ scale = (0.2 − 1.5)/0.1 = −13 < 0
        // ⇒ pin-all: B's raw sell intent is NOT executed.
        // W = [[0, 0], [0.5, 0.5], [0.1, 0.1], [0.5, 0.5]];
        // sizing = [[10, 20], [10, 20], [30, 20], [30, 20]];
        // close = [[10, 20], [10, 20], [30, 20], [31, 21]];
        // exec = [[9.5, 19], [9.5, 19], [29, 19.5], [30.5, 20.5]].
        let w_b = [0.0, 0.0, 0.5, 0.5, 0.1, 0.1, 0.5, 0.5];
        let sizing_b = [10.0, 20.0, 10.0, 20.0, 30.0, 20.0, 30.0, 20.0];
        let close_b = [10.0, 20.0, 10.0, 20.0, 30.0, 20.0, 31.0, 21.0];
        let exec_b = [9.5, 19.0, 9.5, 19.0, 29.0, 19.5, 30.5, 20.5];
        let states_b = [
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Suspended,
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Normal,
        ];
        let out_b = run(
            &w_b,
            &close_b,
            Some(&sizing_b),
            &exec_b,
            &states_b,
            4,
            2,
            &zero_cost(),
            &open_fixed(),
            0,
            DEFAULT_EPSILON,
            true,
        )
        .unwrap();
        // Day 1 identical to (a) (anchor = fallback = 1): equity[1] = 1.0.
        assert_eq!(out_b.pnl[1], pnl1);
        // Day 2: the gate operand scale = (0.2 − 1.5) / 0.1 = −13 < 0 ⇒
        // pin-all: pnl = holding only = 0.05×20 = 1.0; turnover = 0;
        // ret = 1.0 / equity[1] = 1.0.
        let h_b2 = d0 * 30.0 / 1.0;
        let scale_b = (0.2 - h_b2) / 0.1;
        assert!(scale_b < 0.0, "scale < 0 case (h_b = 1.5 > ΣW = 0.2)");
        assert_eq!(out_b.pnl[2], d0 * (30.0 - 10.0) + d1 * (20.0 - 20.0));
        assert_eq!(out_b.turnover[2], 0.0);
        let equity1_b = d0 * 10.0 + d1 * 20.0;
        assert_ratio(out_b.ret[2], out_b.pnl[2] / equity1_b);
        // Day 3 (all Normal, ΣW = 1 under the waiver): the anchor holds —
        // equity_sizing = 1 ⇒ targets = [0.5×1/30, 0.5×1/20] =
        // [1/60, 0.025]; delta = [−0.033…, 0]; holding = 0.075;
        // trade = (−0.033…)×0.5; equity[2] = 2.0.
        let ts_a = 0.5 * 1.0 * 1.0 / 30.0;
        let ts_b = 0.5 * 1.0 * 1.0 / 20.0;
        let dd_a = ts_a - d0;
        let dd_b = ts_b - d1;
        let holding3 = d0 * (31.0 - 30.0) + d1 * (21.0 - 20.0);
        let trade3 = dd_a * (31.0 - 30.5) + dd_b * (21.0 - 20.5);
        let pnl3_b = holding3 + trade3;
        assert_eq!(out_b.pnl[3], pnl3_b);
        let equity2_b = d0 * 30.0 + d1 * 20.0;
        assert_ratio(out_b.ret[3], pnl3_b / equity2_b);
        assert_eq!(
            out_b.turnover[3],
            ((dd_a * 30.5).abs() + (dd_b * 20.5).abs()) / equity2_b
        );
    }

    #[test]
    fn serial_matrix_final_recheck_direction_flip() {
        // I-56 (review counterexample): upward drift, a LimitUp
        // name's raw micro-SELL intent is flipped into a BUY by the
        // redistribution scale; the final blocking re-check must intercept
        // it to 0 — zeroes only, NEVER a second redistribution.
        //
        // 3 assets × 3 days, Open + FixedAtDecision, zero cost.
        // Day 1 (first active): W = [0.34, 0.33, 0.33] at sizing
        // [10, 20, 25] ⇒ position = [0.034, 0.0165, 0.0132], equity = 1.0.
        // Day 2: W = [0.1, 0.8, 0.1], states = [Normal, LimitUp, LimitUp];
        // exec = [10.5, 20.5, 25.5]; close = [11, 21, 26].
        let w = [0.0, 0.0, 0.0, 0.34, 0.33, 0.33, 0.1, 0.8, 0.1];
        let sizing = [10.0, 20.0, 25.0, 10.0, 20.0, 25.0, 10.0, 20.0, 25.0];
        let exec = [9.5, 19.0, 24.0, 9.5, 19.0, 24.0, 10.5, 20.5, 25.5];
        let close = [10.0, 20.0, 25.0, 10.0, 20.0, 25.0, 11.0, 21.0, 26.0];
        let states = [
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Normal,
            TradableState::LimitUp,
            TradableState::LimitUp,
        ];
        let out = run(
            &w,
            &close,
            Some(&sizing),
            &exec,
            &states,
            3,
            3,
            &zero_cost(),
            &open_fixed(),
            0,
            DEFAULT_EPSILON,
            false,
        )
        .unwrap();
        let d0: f64 = 0.34 * 1.0 * 1.0 / 10.0;
        let d1: f64 = 0.33 * 1.0 * 1.0 / 20.0;
        let d2: f64 = 0.33 * 1.0 * 1.0 / 25.0;
        // Day 1: trade leg = 0.034×0.5 + 0.0165×1 + 0.0132×1 = 0.0467;
        // turnover = 0.9533; equity[1] = 1.0.
        let trade1 = d0 * (10.0 - 9.5) + d1 * (20.0 - 19.0) + d2 * (25.0 - 24.0);
        assert_eq!(out.pnl[0], 0.0);
        assert_eq!(out.pnl[1], trade1);
        assert_eq!(
            out.turnover[1],
            (d0 * 9.5).abs() + (d1 * 19.0).abs() + (d2 * 24.0).abs()
        );
        let equity1 = d0 * 10.0 + d1 * 20.0 + d2 * 25.0;
        // Day 2: equity_sizing = 1.0; raw intent =
        // [−0.024, +0.0235, −0.0092]: B LimitUp with raw BUY ⇒ blocked;
        // C LimitUp with raw micro-SELL ⇒ tradable in step 1a.
        let raw_c = 0.1 / 25.0 - d2;
        assert!(raw_c < 0.0, "raw intent is a micro-sell");
        // h_b = 0.33; Σ_tradable W = 0.2; scale = 0.67 / 0.2 = 3.35.
        // targets: A = 0.1×3.35×1/10 = 0.0335; C = 0.1×3.35×1/25 = 0.0134.
        // delta_C = 0.0134 − 0.0132 = +0.0002 — the scale FLIPPED C's sell
        // into a buy; the final re-check zeroes it (LimitUp blocks buys).
        let eq_s2 = d0 * 10.0 + d1 * 20.0 + d2 * 25.0;
        let h_b = d1 * 20.0 / eq_s2;
        let scale = (1.0 - h_b) / 0.2;
        let ts_a = 0.1 * scale * eq_s2 / 10.0;
        let dd_a = ts_a - d0;
        let flipped_c = 0.1 * scale * eq_s2 / 25.0 - d2;
        assert!(flipped_c > 0.0, "redistribution flipped the direction");
        // Only A's sell 0.0005 @ 10.5 executes; C's flipped buy is
        // intercepted. NO second redistribution: A's delta is NOT rescaled
        // to absorb the intercepted 0.0002×25 = 0.005 of budget — the exact
        // turnover pins every delta of the day.
        let holding2 = d0 * (11.0 - 10.0) + d1 * (21.0 - 20.0) + d2 * (26.0 - 25.0);
        let trade2 = dd_a * (11.0 - 10.5);
        let pnl2 = holding2 + trade2;
        assert_eq!(out.pnl[2], pnl2);
        assert_ratio(out.ret[2], pnl2 / equity1);
        assert_eq!(out.turnover[2], (dd_a * 10.5).abs() / equity1);
        // A second redistribution would have rescaled A's delta to absorb
        // the intercepted 0.0002×25 = 0.005 of budget; turnover would
        // differ at ~1e-3, far above the float noise.
        assert_ratio(out.turnover[2], 0.00525);
    }

    #[test]
    fn serial_matrix_all_normal_identity() {
        // All-Normal identity (tiers §4 注): with an all-Normal state
        // matrix the blocked set is empty, so sum_w_all == sum_w_tradable
        // bitwise (same accumulation order) ⇒ scale ≡ 1.0 exactly and
        // PinAndRedistribute is the identity operation.
        //
        // (a) Open + FixedAtDecision, 2 × 3: the recursion reduces to plain
        // sizing. W = [[0, 0], [0.5, 0.5], [0.4, 0.6]];
        // sizing = [[10, 20]] × 3;
        // exec = [[9.8, 20.2], [9.8, 20.2], [10.9, 19.1]];
        // close = [[10, 20], [10, 20], [11, 19]].
        let w = [0.0, 0.0, 0.5, 0.5, 0.4, 0.6];
        let sizing = [10.0, 20.0, 10.0, 20.0, 10.0, 20.0];
        let exec = [9.8, 20.2, 9.8, 20.2, 10.9, 19.1];
        let close = [10.0, 20.0, 10.0, 20.0, 11.0, 19.0];
        let states = all_normal(6);
        let out = run(
            &w,
            &close,
            Some(&sizing),
            &exec,
            &states,
            3,
            2,
            &zero_cost(),
            &open_fixed(),
            0,
            DEFAULT_EPSILON,
            false,
        )
        .unwrap();
        // Day 1 (first active): delta = [0.05, 0.025]; trade leg = 0.005;
        // turnover 0.995.
        let d0: f64 = 0.5 * 1.0 * 1.0 / 10.0;
        let d1: f64 = 0.5 * 1.0 * 1.0 / 20.0;
        let pnl1 = d0 * (10.0 - 9.8) + d1 * (20.0 - 20.2);
        assert_eq!(out.pnl[0], 0.0);
        assert_eq!(out.pnl[1], pnl1);
        assert_eq!(out.turnover[1], (d0 * 9.8).abs() + (d1 * 20.2).abs());
        let equity1 = d0 * 10.0 + d1 * 20.0;
        // Day 2 (identity normalization): targets = W×equity_sizing/sizing
        // EXACTLY (no redistribution distortion) = [0.04, 0.03];
        // delta = [−0.01, +0.005]; holding = 0.025; trade = −0.0015.
        let eq_s2 = d0 * 10.0 + d1 * 20.0;
        let ts_a = 0.4 * 1.0 * eq_s2 / 10.0;
        let ts_b = 0.6 * 1.0 * eq_s2 / 20.0;
        let dd_a = ts_a - d0;
        let dd_b = ts_b - d1;
        let holding2 = d0 * (11.0 - 10.0) + d1 * (19.0 - 20.0);
        let trade2 = dd_a * (11.0 - 10.9) + dd_b * (19.0 - 19.1);
        let pnl2 = holding2 + trade2;
        assert_eq!(out.pnl[2], pnl2);
        assert_ratio(out.ret[2], pnl2 / equity1);
        assert_eq!(out.turnover[2], (dd_a * 10.9).abs() + (dd_b * 19.1).abs());

        // (b) Vwap full-day + ContinuousSizing — the alpha.py-isomorphic
        // combination (A-12 standing note): first-active-day shares =
        // W / vwap EXACTLY (the `weight / vwap` identity).
        // W = [[0, 0], [0.3, 0.7], [0.3, 0.7]];
        // exec(vwap) = [[8, 25], [8, 25], [8.5, 24]];
        // close = [[8.2, 24.8], [8.2, 24.8], [8.8, 23.5]].
        let w2 = [0.0, 0.0, 0.3, 0.7, 0.3, 0.7];
        let exec2 = [8.0, 25.0, 8.0, 25.0, 8.5, 24.0];
        let close2 = [8.2, 24.8, 8.2, 24.8, 8.8, 23.5];
        let states2 = all_normal(6);
        let out2 = run(
            &w2,
            &close2,
            None,
            &exec2,
            &states2,
            3,
            2,
            &zero_cost(),
            &vwap_continuous(),
            0,
            DEFAULT_EPSILON,
            false,
        )
        .unwrap();
        // Day 1 (first active): shares = [0.3/8, 0.7/25] = [0.0375, 0.028];
        // trade leg = 0.0375×0.2 + 0.028×(−0.2) = 0.0019; turnover = 1.0;
        // equity[1] = 1.0019.
        let e0: f64 = 0.3 * 1.0 * 1.0 / 8.0;
        let e1: f64 = 0.7 * 1.0 * 1.0 / 25.0;
        let pnl1_b = e0 * (8.2 - 8.0) + e1 * (24.8 - 25.0);
        assert_eq!(out2.pnl[1], pnl1_b);
        assert_eq!(out2.turnover[1], (e0 * 8.0).abs() + (e1 * 25.0).abs());
        let equity1_b = e0 * 8.2 + e1 * 24.8;
        // Day 2: equity_sizing (vwap frame) = 0.31875 + 0.672 = 0.99075;
        // targets = [0.3×0.99075/8.5, 0.7×0.99075/24];
        // holding = 0.0225 − 0.0364 = −0.0139.
        let eq_s2_b = e0 * 8.5 + e1 * 24.0;
        let ts_a_b = 0.3 * 1.0 * eq_s2_b / 8.5;
        let ts_b_b = 0.7 * 1.0 * eq_s2_b / 24.0;
        let dd_a_b = ts_a_b - e0;
        let dd_b_b = ts_b_b - e1;
        let holding2_b = e0 * (8.8 - 8.2) + e1 * (23.5 - 24.8);
        let trade2_b = dd_a_b * (8.8 - 8.5) + dd_b_b * (23.5 - 24.0);
        let pnl2_b = holding2_b + trade2_b;
        assert_eq!(out2.pnl[2], pnl2_b);
        assert_ratio(out2.ret[2], pnl2_b / equity1_b);
        assert_eq!(
            out2.turnover[2],
            ((dd_a_b * 8.5).abs() + (dd_b_b * 24.0).abs()) / equity1_b
        );
    }

    #[test]
    fn serial_matrix_limit_blocking_open_benchmark() {
        // I-53/E-4: the executor consumes the data layer's discrete states
        // (Open benchmark ⇒ opening-seal judgment, open equals the limit at the
        // data layer). LimitUp seals BUYS only; LimitDown seals SELLS only.
        //
        // (a) LimitUp seals a buy; redistribution fills the tradable set.
        // 3 assets × 3 days, Open + FixedAtDecision, zero cost.
        // Day 1 (first active): W = [0.2, 0.4, 0.4] at sizing [10, 20, 25]
        // ⇒ position = [0.02, 0.02, 0.016], equity = 1.0.
        // Day 2: W = [0.5, 0.3, 0.2], states = [LimitUp, Normal, Normal];
        // exec = [10.5, 20.5, 25.5]; close = [11, 21, 26].
        let w = [0.0, 0.0, 0.0, 0.2, 0.4, 0.4, 0.5, 0.3, 0.2];
        let sizing = [10.0, 20.0, 25.0, 10.0, 20.0, 25.0, 10.0, 20.0, 25.0];
        let exec = [9.5, 19.0, 24.0, 9.5, 19.0, 24.0, 10.5, 20.5, 25.5];
        let close = [10.0, 20.0, 25.0, 10.0, 20.0, 25.0, 11.0, 21.0, 26.0];
        let states = [
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Normal,
            TradableState::LimitUp,
            TradableState::Normal,
            TradableState::Normal,
        ];
        let out = run(
            &w,
            &close,
            Some(&sizing),
            &exec,
            &states,
            3,
            3,
            &zero_cost(),
            &open_fixed(),
            0,
            DEFAULT_EPSILON,
            false,
        )
        .unwrap();
        let d0: f64 = 0.2 * 1.0 * 1.0 / 10.0;
        let d1: f64 = 0.4 * 1.0 * 1.0 / 20.0;
        let d2: f64 = 0.4 * 1.0 * 1.0 / 25.0;
        // Day 1: trade leg = 0.046; turnover = 0.954; equity[1] = 1.0.
        let trade1 = d0 * (10.0 - 9.5) + d1 * (20.0 - 19.0) + d2 * (25.0 - 24.0);
        assert_eq!(out.pnl[0], 0.0);
        assert_eq!(out.pnl[1], trade1);
        assert_eq!(
            out.turnover[1],
            (d0 * 9.5).abs() + (d1 * 19.0).abs() + (d2 * 24.0).abs()
        );
        let equity1 = d0 * 10.0 + d1 * 20.0 + d2 * 25.0;
        // Day 2: raw intent = [+0.03, −0.005, −0.008]; A LimitUp with raw
        // BUY ⇒ blocked (pinned at holding 0.02). h_b = 0.2;
        // Σ_tradable W = 0.5; scale = 0.8 / 0.5 = 1.6.
        // targets: B = 0.3×1.6×1/20 = 0.024, C = 0.2×1.6×1/25 = 0.0128;
        // delta = [0, +0.004, −0.0032].
        let eq_s2 = d0 * 10.0 + d1 * 20.0 + d2 * 25.0;
        let h_b = d0 * 10.0 / eq_s2;
        let scale = (1.0 - h_b) / 0.5;
        let ts_b = 0.3 * scale * eq_s2 / 20.0;
        let ts_c = 0.2 * scale * eq_s2 / 25.0;
        let dd_b = ts_b - d1;
        let dd_c = ts_c - d2;
        // buy = 0.004×20.5 = 0.082; sell = 0.0032×25.5 = 0.0816;
        // holding = 0.056; trade = 0.0004; pnl = 0.0564; turnover = 0.1636.
        let holding2 = d0 * (11.0 - 10.0) + d1 * (21.0 - 20.0) + d2 * (26.0 - 25.0);
        let trade2 = dd_b * (21.0 - 20.5) + dd_c * (26.0 - 25.5);
        let pnl2 = holding2 + trade2;
        assert_eq!(out.pnl[2], pnl2);
        assert_ratio(out.ret[2], pnl2 / equity1);
        assert_eq!(
            out.turnover[2],
            ((dd_b * 20.5).abs() + (dd_c * 25.5).abs()) / equity1
        );

        // (b) Direction selectivity: LimitUp does NOT seal a sell, LimitDown
        // does NOT seal a buy. Same fixture, day-2 states =
        // [LimitUp, LimitDown, Normal], W = [0.1, 0.5, 0.4]:
        // raw = [−0.01 (allowed), +0.005 (allowed), 0] ⇒ NO blocking;
        // scale = 1; targets = [0.01, 0.025, 0.016]; delta = [−0.01, +0.005, 0].
        let w_b = [0.0, 0.0, 0.0, 0.2, 0.4, 0.4, 0.1, 0.5, 0.4];
        let states_b = [
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Normal,
            TradableState::LimitUp,
            TradableState::LimitDown,
            TradableState::Normal,
        ];
        let out_b = run(
            &w_b,
            &close,
            Some(&sizing),
            &exec,
            &states_b,
            3,
            3,
            &zero_cost(),
            &open_fixed(),
            0,
            DEFAULT_EPSILON,
            false,
        )
        .unwrap();
        let ts_a_b = 0.1 * 1.0 * eq_s2 / 10.0;
        let ts_b_b = 0.5 * 1.0 * eq_s2 / 20.0;
        let dd_a_b = ts_a_b - d0;
        let dd_b_b = ts_b_b - d1;
        // holding = 0.056; trade = −0.01×0.5 + 0.005×0.5 = −0.0025;
        // pnl = 0.0535; turnover = 0.01×10.5 + 0.005×20.5 = 0.2075.
        let trade2_b = dd_a_b * (11.0 - 10.5) + dd_b_b * (21.0 - 20.5);
        let pnl2_b = holding2 + trade2_b;
        assert_eq!(out_b.pnl[2], pnl2_b);
        assert_eq!(
            out_b.turnover[2],
            ((dd_a_b * 10.5).abs() + (dd_b_b * 20.5).abs()) / equity1
        );
    }

    #[test]
    fn serial_matrix_limit_blocking_close_benchmark() {
        // I-53/E-4: Close benchmark (pre-market MOC) ⇒ the data layer
        // judges a tail seal when close equals the limit; the executor consumes the
        // discrete state identically. Execution at the close ⇒ the trade
        // leg is identically 0; turnover is still charged on close
        // notional.
        //
        // 3 assets × 3 days, Close + FixedAtDecision (exec = close),
        // zero cost. Day 1 (first active): W = [0.2, 0.4, 0.4] at sizing
        // [10, 20, 25] ⇒ position = [0.02, 0.02, 0.016], equity = 1.0.
        // Day 2: W = [0.4, 0.2, 0.4], states = [Normal, LimitDown, Normal];
        // close = [11, 21, 26].
        let w = [0.0, 0.0, 0.0, 0.2, 0.4, 0.4, 0.4, 0.2, 0.4];
        let sizing = [10.0, 20.0, 25.0, 10.0, 20.0, 25.0, 10.0, 20.0, 25.0];
        let close = [10.0, 20.0, 25.0, 10.0, 20.0, 25.0, 11.0, 21.0, 26.0];
        let states = [
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Normal,
            TradableState::LimitDown,
            TradableState::Normal,
        ];
        let out = run(
            &w,
            &close,
            Some(&sizing),
            &close,
            &states,
            3,
            3,
            &zero_cost(),
            &close_fixed(),
            0,
            DEFAULT_EPSILON,
            false,
        )
        .unwrap();
        let d0: f64 = 0.2 * 1.0 * 1.0 / 10.0;
        let d1: f64 = 0.4 * 1.0 * 1.0 / 20.0;
        let d2: f64 = 0.4 * 1.0 * 1.0 / 25.0;
        // Day 1: exec = close ⇒ pnl = 0; turnover = 1.0; equity[1] = 1.0.
        assert_eq!(out.pnl[0], 0.0);
        assert_eq!(out.pnl[1], 0.0);
        assert_eq!(
            out.turnover[1],
            (d0 * 10.0).abs() + (d1 * 20.0).abs() + (d2 * 25.0).abs()
        );
        let equity1 = d0 * 10.0 + d1 * 20.0 + d2 * 25.0;
        // Day 2: raw intent = [+0.02, −0.01, 0]; B LimitDown with raw SELL
        // ⇒ blocked (pinned at holding 0.02). h_b = 0.4;
        // Σ_tradable W = 0.8; scale = 0.6 / 0.8 = 0.75.
        // targets: A = 0.4×0.75×1/10 = 0.03, C = 0.4×0.75×1/25 = 0.012;
        // delta = [+0.01, 0, −0.004]; trade leg = 0 (exec = close).
        let eq_s2 = d0 * 10.0 + d1 * 20.0 + d2 * 25.0;
        let h_b = d1 * 20.0 / eq_s2;
        let scale = (1.0 - h_b) / 0.8;
        let ts_a = 0.4 * scale * eq_s2 / 10.0;
        let ts_c = 0.4 * scale * eq_s2 / 25.0;
        let dd_a = ts_a - d0;
        let dd_c = ts_c - d2;
        // pnl = holding = 0.02 + 0.02 + 0.016 = 0.056;
        // turnover = 0.01×11 + 0.004×26 = 0.214 over equity[1] = 1.0.
        let holding2 = d0 * (11.0 - 10.0) + d1 * (21.0 - 20.0) + d2 * (26.0 - 25.0);
        assert_eq!(out.pnl[2], holding2);
        assert_ratio(out.ret[2], holding2 / equity1);
        assert_eq!(
            out.turnover[2],
            ((dd_a * 11.0).abs() + (dd_c * 26.0).abs()) / equity1
        );
    }

    #[test]
    fn serial_matrix_intraday_touch_no_block() {
        // I-63/E-4: an intraday high touching the limit while open differs is
        // NOT a blocking state — the data layer supplies `Normal` for the
        // day (limit judgment is execution-event-synchronous). The executor
        // never sees high/limit series and performs NO price-equality
        // comparison (the §7 lint row is the shape-level companion): with a
        // `Normal` state the trade executes, full stop.
        //
        // Data-layer context for the fixture (not executor inputs): day 2
        // asset A trades up to high = 11.0 == the day's limit price, but
        // the opening auction printed 10.5 ≠ limit ⇒ the data layer marks
        // the day `Normal`.
        //
        // 2 assets × 3 days, Open + FixedAtDecision, zero cost.
        // Day 1 (first active): W = [0.5, 0.5] at sizing [10, 20] ⇒
        // position [0.05, 0.025], equity = 1.0. Day 2: W = [0.6, 0.4], all
        // Normal; exec = [10.5, 20.5]; close = [11, 21].
        let w = [0.0, 0.0, 0.5, 0.5, 0.6, 0.4];
        let sizing = [10.0, 20.0, 10.0, 20.0, 10.0, 20.0];
        let exec = [9.5, 19.0, 9.5, 19.0, 10.5, 20.5];
        let close = [10.0, 20.0, 10.0, 20.0, 11.0, 21.0];
        let states = all_normal(6);
        let out = run(
            &w,
            &close,
            Some(&sizing),
            &exec,
            &states,
            3,
            2,
            &zero_cost(),
            &open_fixed(),
            0,
            DEFAULT_EPSILON,
            false,
        )
        .unwrap();
        let d0: f64 = 0.5 * 1.0 * 1.0 / 10.0;
        let d1: f64 = 0.5 * 1.0 * 1.0 / 20.0;
        // Day 2 (no block despite the intraday touch): scale = 1;
        // targets = [0.06, 0.02]; delta = [+0.01, −0.005];
        // buy = 0.105, sell = 0.1025; holding = 0.075; trade = 0.0025;
        // pnl = 0.0775; turnover = 0.2075 — the trades EXECUTE.
        let eq_s2 = d0 * 10.0 + d1 * 20.0;
        let ts_a = 0.6 * 1.0 * eq_s2 / 10.0;
        let ts_b = 0.4 * 1.0 * eq_s2 / 20.0;
        let dd_a = ts_a - d0;
        let dd_b = ts_b - d1;
        let holding2 = d0 * (11.0 - 10.0) + d1 * (21.0 - 20.0);
        let trade2 = dd_a * (11.0 - 10.5) + dd_b * (21.0 - 20.5);
        let pnl2 = holding2 + trade2;
        assert_eq!(out.pnl[0], 0.0);
        assert_eq!(out.pnl[2], pnl2);
        let equity1 = d0 * 10.0 + d1 * 20.0;
        assert_ratio(out.ret[2], pnl2 / equity1);
        assert_eq!(
            out.turnover[2],
            ((dd_a * 10.5).abs() + (dd_b * 20.5).abs()) / equity1
        );
        assert!(out.turnover[2] > 0.0, "intraday touch must not block");
    }

    #[test]
    fn serial_matrix_close_limit_blocking_open_exec_reject() {
        // I-63/E-12: closing at the limit used to block a same-day
        // Open/Vwap/Twap execution is a future function, rejected at
        // assembly. Under the v12 discrete-state contract the executor
        // enforces this BY CONSTRUCTION: no limit/high/low price channel
        // exists on the input face (the §7 lint row is the shape-level
        // companion), so a close-synchronous judgment can never reach an
        // Open-benchmark execution; the assembly rejection of such a state
        // product belongs to the data layer (E-4 provenance). This golden
        // pins the behavioral half:
        //
        // (a) A tail-seal-SHAPED close (close[2] = 11.0 = the data layer's
        // limit price) with a `Normal` state does NOT retro-block the
        // same-day Open execution — the trades execute in full.
        // (b) The SAME prices with the data layer's open-synchronous
        // `LimitUp` state (the opening auction itself sealed) blocks the
        // buy — blocking comes ONLY from the discrete state, never from
        // prices.
        //
        // 2 assets × 3 days, Open + FixedAtDecision, zero cost.
        // Day 1 (first active): W = [0.5, 0.5] at sizing [10, 20] ⇒
        // position [0.05, 0.025], equity = 1.0. Day 2: W = [0.7, 0.3];
        // exec(open) = [10.5, 20.5]; close = [11, 21].
        let w = [0.0, 0.0, 0.5, 0.5, 0.7, 0.3];
        let sizing = [10.0, 20.0, 10.0, 20.0, 10.0, 20.0];
        let exec = [9.5, 19.0, 9.5, 19.0, 10.5, 20.5];
        let close = [10.0, 20.0, 10.0, 20.0, 11.0, 21.0];
        let states = all_normal(6);
        let out = run(
            &w,
            &close,
            Some(&sizing),
            &exec,
            &states,
            3,
            2,
            &zero_cost(),
            &open_fixed(),
            0,
            DEFAULT_EPSILON,
            false,
        )
        .unwrap();
        let d0: f64 = 0.5 * 1.0 * 1.0 / 10.0;
        let d1: f64 = 0.5 * 1.0 * 1.0 / 20.0;
        // (a) all Normal: delta = [+0.02, −0.01]; buy = 0.21, sell = 0.205;
        // holding = 0.075; trade = 0.005; pnl = 0.08; turnover = 0.415.
        let eq_s2 = d0 * 10.0 + d1 * 20.0;
        let ts_a = 0.7 * 1.0 * eq_s2 / 10.0;
        let ts_b = 0.3 * 1.0 * eq_s2 / 20.0;
        let dd_a = ts_a - d0;
        let dd_b = ts_b - d1;
        let holding2 = d0 * (11.0 - 10.0) + d1 * (21.0 - 20.0);
        let trade2 = dd_a * (11.0 - 10.5) + dd_b * (21.0 - 20.5);
        let pnl2 = holding2 + trade2;
        assert_eq!(out.pnl[0], 0.0);
        assert_eq!(out.pnl[2], pnl2);
        let equity1 = d0 * 10.0 + d1 * 20.0;
        assert_eq!(
            out.turnover[2],
            ((dd_a * 10.5).abs() + (dd_b * 20.5).abs()) / equity1
        );
        assert!(
            out.turnover[2] > 0.0,
            "tail-seal-shaped close must not retro-block"
        );

        // (b) same prices, day-2 W = [0.75, 0.25] with states =
        // [LimitUp, Normal] (the data layer judged the OPENING auction
        // sealed): A's raw buy +0.025 is blocked; with 2 assets the
        // complement-budget identity pins B (target ≡ position, scale =
        // 0.5/0.25 = 2 exact) ⇒ delta ≡ 0; turnover = 0; pnl = holding.
        let w_b = [0.0, 0.0, 0.5, 0.5, 0.75, 0.25];
        let states_b = [
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Normal,
            TradableState::LimitUp,
            TradableState::Normal,
        ];
        let out_b = run(
            &w_b,
            &close,
            Some(&sizing),
            &exec,
            &states_b,
            3,
            2,
            &zero_cost(),
            &open_fixed(),
            0,
            DEFAULT_EPSILON,
            false,
        )
        .unwrap();
        assert_eq!(out_b.pnl[2], holding2);
        assert_eq!(out_b.turnover[2], 0.0);
    }

    #[test]
    fn serial_matrix_suspension_ffill_handcalc() {
        // I-66/E-12 (tiers §9 停牌填充 golden): suspended-day missing
        // prices forward-fill from the last available CLOSE — no Err;
        // `equity_sizing`/mark-to-market value suspended holdings at the
        // fill; the blocked delta ≡ 0 keeps filled prices out of every
        // trade. Multi-day suspension; missing since listing day = Err.
        //
        // (a) FixedAtDecision, 2 assets × 5 days; B suspended days 2–3
        // (all its prices NaN), resumes day 4. W = [[0, 0]] ++ [[0.5, 0.5]] × 4;
        // sizing = [[10, 20], [10, 20], [10, NaN], [10, NaN], [13, 22]];
        // close = [[10, 20], [10, 20], [11, NaN], [12, NaN], [13, 22]];
        // exec = [[9.5, 19], [9.5, 19], [10.5, NaN], [11.5, NaN], [12.5, 21.5]].
        let w = [0.0, 0.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5];
        let sizing = [
            10.0,
            20.0,
            10.0,
            20.0,
            10.0,
            f64::NAN,
            10.0,
            f64::NAN,
            13.0,
            22.0,
        ];
        let close = [
            10.0,
            20.0,
            10.0,
            20.0,
            11.0,
            f64::NAN,
            12.0,
            f64::NAN,
            13.0,
            22.0,
        ];
        let exec = [
            9.5,
            19.0,
            9.5,
            19.0,
            10.5,
            f64::NAN,
            11.5,
            f64::NAN,
            12.5,
            21.5,
        ];
        let states = [
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Suspended,
            TradableState::Normal,
            TradableState::Suspended,
            TradableState::Normal,
            TradableState::Normal,
        ];
        let out = run(
            &w,
            &close,
            Some(&sizing),
            &exec,
            &states,
            5,
            2,
            &zero_cost(),
            &open_fixed(),
            0,
            DEFAULT_EPSILON,
            false,
        )
        .unwrap();
        // Day 1 (first active): delta = [0.05, 0.025]; trade leg = 0.05;
        // turnover = 0.95; equity[1] = 1.0.
        let d0: f64 = 0.5 * 1.0 * 1.0 / 10.0;
        let d1: f64 = 0.5 * 1.0 * 1.0 / 20.0;
        let pnl1 = d0 * (10.0 - 9.5) + d1 * (20.0 - 19.0);
        assert_eq!(out.pnl[0], 0.0);
        assert_eq!(out.pnl[1], pnl1);
        assert_eq!(out.turnover[1], (d0 * 9.5).abs() + (d1 * 19.0).abs());
        // Day 2: fills close_f = [11, 20], sizing_f = [10, 20],
        // exec_f = [10.5, 20]. equity_sizing = 1.0; B blocked (pinned);
        // A's target ≡ position ⇒ delta ≡ 0. holding leg = 0.05×1 +
        // 0.025×(20−20) = 0.05 — the suspended name contributes 0 at the
        // FILL (last close), and turnover = 0 keeps the fill out of trades.
        assert_eq!(out.pnl[2], d0 * (11.0 - 10.0));
        assert_eq!(out.turnover[2], 0.0);
        let equity1 = d0 * 10.0 + d1 * 20.0;
        assert_ratio(out.ret[2], out.pnl[2] / equity1);
        // Day 3 (multi-day suspension): fills close_f = [12, 20],
        // sizing_f = [10, 20], exec_f = [11.5, 20]; delta ≡ 0 again;
        // holding leg = 0.05×1 = 0.05 over equity[2] = 1.05.
        assert_eq!(out.pnl[3], d0 * (12.0 - 11.0));
        assert_eq!(out.turnover[3], 0.0);
        let equity2 = d0 * 11.0 + d1 * 20.0;
        assert_ratio(out.ret[3], out.pnl[3] / equity2);
        // Day 4 (resumption): sizing = close = [13, 22]; equity_sizing =
        // 0.05×13 + 0.025×22 = 1.2; targets = [0.6/13, 0.6/22];
        // delta = [−0.003846…, +0.002273…] — the resumption-day swing-back
        // is a genuine feature (E-3), charged turnover as usual.
        // holding = 0.05×1 + 0.025×2 = 0.1; equity[3] = 1.1.
        let eq_s4 = d0 * 13.0 + d1 * 22.0;
        let ts_a = 0.5 * 1.0 * eq_s4 / 13.0;
        let ts_b = 0.5 * 1.0 * eq_s4 / 22.0;
        let dd_a = ts_a - d0;
        let dd_b = ts_b - d1;
        let holding4 = d0 * (13.0 - 12.0) + d1 * (22.0 - 20.0);
        let trade4 = dd_a * (13.0 - 12.5) + dd_b * (22.0 - 21.5);
        let pnl4 = holding4 + trade4;
        assert_eq!(out.pnl[4], pnl4);
        let equity3 = d0 * 12.0 + d1 * 20.0;
        assert_ratio(out.ret[4], pnl4 / equity3);
        assert_eq!(
            out.turnover[4],
            ((dd_a * 12.5).abs() + (dd_b * 21.5).abs()) / equity3
        );

        // (b) ContinuousSizing path: the budget frame is the EXECUTION
        // frame, and the suspended holding is valued in it at the FILL =
        // last available close (19.5 = day-1 close — NOT the last exec 20,
        // NOT an Err). 2 assets × 3 days, Vwap + ContinuousSizing.
        // W = [[0, 0], [0.5, 0.5], [0.5, 0.5]];
        // exec = [[10, 20], [10, 20], [11, NaN]];
        // close = [[10.5, 19.5], [10.5, 19.5], [11, NaN]].
        let w_b = [0.0, 0.0, 0.5, 0.5, 0.5, 0.5];
        let exec_b = [10.0, 20.0, 10.0, 20.0, 11.0, f64::NAN];
        let close_b = [10.5, 19.5, 10.5, 19.5, 11.0, f64::NAN];
        let states_b = [
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Suspended,
        ];
        let out_b = run(
            &w_b,
            &close_b,
            None,
            &exec_b,
            &states_b,
            3,
            2,
            &zero_cost(),
            &vwap_continuous(),
            0,
            DEFAULT_EPSILON,
            false,
        )
        .unwrap();
        // Day 1 (first active): shares = [0.05, 0.025]; trade leg = 0.0125;
        // turnover = 1.0; equity[1] = 1.0125.
        let e0: f64 = 0.5 * 1.0 * 1.0 / 10.0;
        let e1: f64 = 0.5 * 1.0 * 1.0 / 20.0;
        let pnl1_b = e0 * (10.5 - 10.0) + e1 * (19.5 - 20.0);
        assert_eq!(out_b.pnl[1], pnl1_b);
        let equity1_b = e0 * 10.5 + e1 * 19.5;
        // Day 2: fills exec_f = close_f = [11, 19.5].
        // equity_sizing (exec frame) = 0.05×11 + 0.025×19.5 = 1.0375 —
        // the suspended holding enters the budget at the FILL.
        // h_b = 0.4875/1.0375; scale = (1 − h_b)/0.5; A's target mirrors
        // the kernel op-for-op. holding leg = 0.05×0.5 + 0.025×(19.5−19.5)
        // = 0.025; trade leg = delta_A × (11 − 11) = 0.
        let eq_s2_b = e0 * 11.0 + e1 * 19.5;
        let h_b1 = e1 * 19.5 / eq_s2_b;
        let scale_b = (1.0 - h_b1) / 0.5;
        let ts_a_b = 0.5 * scale_b * eq_s2_b / 11.0;
        let dd_a_b = ts_a_b - e0;
        let holding2_b = e0 * (11.0 - 10.5) + e1 * (19.5 - 19.5);
        let trade2_b = dd_a_b * (11.0 - 11.0);
        let pnl2_b = holding2_b + trade2_b;
        assert_eq!(out_b.pnl[2], pnl2_b);
        assert_eq!(out_b.pnl[2], 0.025);
        assert_eq!(out_b.turnover[2], (dd_a_b * 11.0).abs() / equity1_b);

        // (c) Missing since listing day = Err: B has no prior valid close
        // at its first gap — the fill policy has nothing to fill FROM.
        // (cr-071a: the W fixture carries the zero day-0 row, so the R3-c
        // check passes and the price-fill Err is the one that fires.)
        let w_c = [0.0, 0.0, 0.5, 0.5];
        let close_c = [10.0, f64::NAN, 11.0, 20.0];
        let sizing_c = [10.0, f64::NAN, 11.0, 20.0];
        let exec_c = [10.0, f64::NAN, 11.0, 20.0];
        let states_c = all_normal(4);
        let err = run(
            &w_c,
            &close_c,
            Some(&sizing_c),
            &exec_c,
            &states_c,
            2,
            2,
            &zero_cost(),
            &open_fixed(),
            0,
            DEFAULT_EPSILON,
            false,
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("no historical close to fill"),
            "missing since listing day must error: {err}"
        );
    }

    #[test]
    fn serial_matrix_delisting_policy_no_fill() {
        // Legacy B13 coverage: a history-less price series still fails
        // before any fill. The strict signed-factor terminal behavior is
        // pinned separately by `serial_matrix_delisting_evidence_fail_closed`.
        //
        // (1) The strict factor route now carries explicit inactive and
        // terminal states; keep the match exhaustive so additions remain a
        // compile-time contract change.
        for state in [
            TradableState::Normal,
            TradableState::Suspended,
            TradableState::LimitUp,
            TradableState::LimitDown,
            TradableState::OutsideParticipation,
            TradableState::Delisted,
        ] {
            match state {
                TradableState::Normal
                | TradableState::Suspended
                | TradableState::LimitUp
                | TradableState::LimitDown
                | TradableState::OutsideParticipation
                | TradableState::Delisted => {}
            }
        }
        // (2) A name with NO in-window history at all (the
        // delisted-before-window shape) is never filled: the single
        // f64-NaN gap policy fills only from a PRIOR valid close, so a
        // history-less name errors fail-closed instead of being filled.
        // (cr-071a: the W fixture carries the zero day-0 row, so the R3-c
        // check passes and the price-fill Err is the one that fires.)
        let w = [0.0, 0.0, 0.5, 0.5];
        let close = [10.0, f64::NAN, 11.0, f64::NAN];
        let sizing = [10.0, f64::NAN, 11.0, f64::NAN];
        let states = all_normal(4);
        let err = run(
            &w,
            &close,
            Some(&sizing),
            &close,
            &states,
            2,
            2,
            &zero_cost(),
            &close_fixed(),
            0,
            DEFAULT_EPSILON,
            false,
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("no historical close to fill"),
            "delisted-before-window must error, never fill: {err}"
        );
        // This legacy entry accepts no explicit terminal-state carrier; it
        // must not be cited as the strict FactorBacktest terminal contract.
    }

    #[test]
    fn serial_matrix_rebalance_daily_drift_handcalc() {
        // E-5 `Daily`: repeated W rows produce
        // DAILY drift-return trades with costs charged — the position is
        // rebalanced back to W every active day as prices drift the holding
        // weights away from target.
        //
        // 2 assets × 4 days, Vwap + ContinuousSizing, buy rate 0.001 /
        // sell rate 0.002. W = [[0, 0]] ++ [[0.5, 0.5]] × 3;
        // exec(vwap) = [[10, 20], [10, 20], [11, 19], [12, 21]];
        // close = [[10.5, 19.5], [10.5, 19.5], [11.5, 18.5], [12.5, 21.5]].
        let w = [0.0, 0.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5];
        let exec = [10.0, 20.0, 10.0, 20.0, 11.0, 19.0, 12.0, 21.0];
        let close = [10.5, 19.5, 10.5, 19.5, 11.5, 18.5, 12.5, 21.5];
        let cost = MatrixCostDecl {
            buy_fee: 0.001,
            sell_fee: 0.002,
            buy_slippage: 0.0,
            sell_slippage: 0.0,
        };
        let states = all_normal(8);
        let out = run(
            &w,
            &close,
            None,
            &exec,
            &states,
            4,
            2,
            &cost,
            &vwap_continuous(),
            0,
            DEFAULT_EPSILON,
            false,
        )
        .unwrap();
        // Day 1 (first active): delta = [0.05, 0.025]; trade leg = 0.0125;
        // buy_notional = 1.0 → cost 0.001; pnl = 0.0115; turnover = 1.0;
        // equity[1] = 1.0125.
        let d0: f64 = 0.5 * 1.0 * 1.0 / 10.0;
        let d1: f64 = 0.5 * 1.0 * 1.0 / 20.0;
        let trade1 = d0 * (10.5 - 10.0) + d1 * (19.5 - 20.0);
        let buy_n1 = d0 * 10.0 + d1 * 20.0;
        let pnl1 = trade1 - buy_n1 * 0.001;
        assert_eq!(out.pnl[0], 0.0);
        assert_eq!(out.pnl[1], pnl1);
        assert_eq!(out.turnover[1], (d0 * 10.0).abs() + (d1 * 20.0).abs());
        let equity1 = d0 * 10.5 + d1 * 19.5;
        // Day 2 (SAME W row): equity_sizing = 0.55 + 0.475 = 1.025 ≠
        // equity[1] (drift in the vwap frame) ⇒ targets =
        // [0.5×1.025/11, 0.5×1.025/19] ≠ position ⇒ DRIFT-RETURN TRADES:
        // sell A 0.00341 (the winner), buy B 0.00197 (the loser), costs
        // charged on both sides TODAY.
        let eq_s2 = d0 * 11.0 + d1 * 19.0;
        let ts_a = 0.5 * 1.0 * eq_s2 / 11.0;
        let ts_b = 0.5 * 1.0 * eq_s2 / 19.0;
        let dd_a = ts_a - d0;
        let dd_b = ts_b - d1;
        assert!(
            dd_a < 0.0 && dd_b > 0.0,
            "repeated W rows still trade daily"
        );
        let holding2 = d0 * (11.5 - 10.5) + d1 * (18.5 - 19.5);
        let trade2 = dd_a * (11.5 - 11.0) + dd_b * (18.5 - 19.0);
        let sell_n2 = (-dd_a) * 11.0;
        let buy_n2 = dd_b * 19.0;
        let pnl2 = holding2 + trade2 - buy_n2 * 0.001 - sell_n2 * 0.002;
        assert_eq!(out.pnl[2], pnl2);
        assert_ratio(out.ret[2], pnl2 / equity1);
        assert_eq!(
            out.turnover[2],
            ((dd_a * 11.0).abs() + (dd_b * 19.0).abs()) / equity1
        );
        assert!(buy_n2 * 0.001 > 0.0 && sell_n2 * 0.002 > 0.0, "costs daily");
        // Day 3: drift trades again from the day-2 position.
        // holding = ts_a×1 + ts_b×3; equity[2] = ts_a×11.5 + ts_b×18.5.
        let equity2 = ts_a * 11.5 + ts_b * 18.5;
        let eq_s3 = ts_a * 12.0 + ts_b * 21.0;
        let ts2_a = 0.5 * 1.0 * eq_s3 / 12.0;
        let ts2_b = 0.5 * 1.0 * eq_s3 / 21.0;
        let dd2_a = ts2_a - ts_a;
        let dd2_b = ts2_b - ts_b;
        assert!(dd2_a > 0.0 && dd2_b < 0.0, "drift return reverses sign");
        let holding3 = ts_a * (12.5 - 11.5) + ts_b * (21.5 - 18.5);
        let trade3 = dd2_a * (12.5 - 12.0) + dd2_b * (21.5 - 21.0);
        let buy_n3 = dd2_a * 12.0;
        let sell_n3 = (-dd2_b) * 21.0;
        let pnl3 = holding3 + trade3 - buy_n3 * 0.001 - sell_n3 * 0.002;
        assert_eq!(out.pnl[3], pnl3);
        assert_ratio(out.ret[3], pnl3 / equity2);
        assert_eq!(
            out.turnover[3],
            ((dd2_a * 12.0).abs() + (dd2_b * 21.0).abs()) / equity2
        );
    }

    #[test]
    fn serial_matrix_rebalance_sparse_handcalc() {
        // E-5 `Sparse { threshold }`: intermittent holding — act only on
        // days where the W row changes (exact f64 !=) or the estimated
        // one-sided turnover est = Σ_i |W[i] − holding_w[i]| / 2 ≥
        // threshold (holdings re-marked at sizing_price, A-16). Non-action
        // days: delta ≡ 0, positions drift naturally; turnover/cost
        // difference vs `Daily` attributed.
        //
        // (a) est-gated days: same-shape fixture as the Daily golden,
        // 2 assets × 5 days, threshold 0.04, buy 0.001 / sell 0.002.
        // W = [[0, 0]] ++ [[0.5, 0.5]] × 4 (the active rows never change ⇒
        // the est term gates); exec = [[10, 20], [10, 20], [11, 19],
        // [12, 18], [13, 17]];
        // close = [[10.5, 19.5], [10.5, 19.5], [11.5, 18.5], [12.5, 17.5],
        // [13.5, 16.5]].
        let w = [0.0, 0.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5];
        let exec = [10.0, 20.0, 10.0, 20.0, 11.0, 19.0, 12.0, 18.0, 13.0, 17.0];
        let close = [10.5, 19.5, 10.5, 19.5, 11.5, 18.5, 12.5, 17.5, 13.5, 16.5];
        let cost = MatrixCostDecl {
            buy_fee: 0.001,
            sell_fee: 0.002,
            buy_slippage: 0.0,
            sell_slippage: 0.0,
        };
        let states = all_normal(10);
        let sparse = run_sched(
            &w,
            &close,
            None,
            &exec,
            &states,
            5,
            2,
            &cost,
            &vwap_continuous(),
            &RebalanceSchedule::Sparse { threshold: 0.04 },
            0,
            DEFAULT_EPSILON,
            false,
        )
        .unwrap();
        let daily = run_sched(
            &w,
            &close,
            None,
            &exec,
            &states,
            5,
            2,
            &cost,
            &vwap_continuous(),
            &RebalanceSchedule::Daily,
            0,
            DEFAULT_EPSILON,
            false,
        )
        .unwrap();
        // Day 1 (first active; the row changed from the zero day-0 row ⇒
        // acts): delta = [0.05, 0.025]; cost = 0.001; pnl = 0.0115;
        // turnover = 1.0; equity[1] = 1.0125.
        let d0: f64 = 0.5 * 1.0 * 1.0 / 10.0;
        let d1: f64 = 0.5 * 1.0 * 1.0 / 20.0;
        let trade1 = d0 * (10.5 - 10.0) + d1 * (19.5 - 20.0);
        let buy_n1 = d0 * 10.0 + d1 * 20.0;
        let pnl1 = trade1 - buy_n1 * 0.001;
        assert_eq!(sparse.pnl[0], 0.0);
        assert_eq!(sparse.pnl[1], pnl1);
        assert_eq!(sparse.turnover[1], (d0 * 10.0).abs() + (d1 * 20.0).abs());
        let equity1 = d0 * 10.5 + d1 * 19.5;
        // Day 2: holding_w = [0.55, 0.475] / 1.025 ⇒
        // est = (|0.5 − 0.5366| + |0.5 − 0.4634|) / 2 ≈ 0.0366 < 0.04 ⇒
        // NO ACTION: delta ≡ 0, turnover = 0, and pnl = holding leg only =
        // 0.05×1 + 0.025×(−1) = 0.025 — NO drift trade, NO cost.
        let eq_s2 = d0 * 11.0 + d1 * 19.0;
        let hw0 = d0 * 11.0 / eq_s2;
        let hw1 = d1 * 19.0 / eq_s2;
        let est2 = ((0.5 - hw0).abs() + (0.5 - hw1).abs()) / 2.0;
        assert!(est2 < 0.04, "day-2 est below threshold");
        assert_eq!(sparse.turnover[2], 0.0);
        assert_eq!(sparse.pnl[2], d0 * (11.5 - 10.5) + d1 * (18.5 - 19.5));
        // Attribution vs Daily: the SAME day under Daily rebalances
        // (targets ≠ position), paying turnover 0.075/1.0125 and cost
        // 0.0001125 — the Sparse saving is exactly the skipped drift trade.
        let d_ts_a = 0.5 * 1.0 * eq_s2 / 11.0;
        let d_ts_b = 0.5 * 1.0 * eq_s2 / 19.0;
        let d_dd_a = d_ts_a - d0;
        let d_dd_b = d_ts_b - d1;
        let d_sell_n2 = (-d_dd_a) * 11.0;
        let d_buy_n2 = d_dd_b * 19.0;
        assert_eq!(
            daily.turnover[2],
            ((d_dd_a * 11.0).abs() + (d_dd_b * 19.0).abs()) / equity1
        );
        let d_trade2 = d_dd_a * (11.5 - 11.0) + d_dd_b * (18.5 - 19.0);
        let d_pnl2 = sparse.pnl[2] + d_trade2 - d_buy_n2 * 0.001 - d_sell_n2 * 0.002;
        assert_eq!(daily.pnl[2], d_pnl2);
        // Day 3: equity_sizing = 0.6 + 0.45 = 1.05; holding_w =
        // [0.5714, 0.4286] ⇒ est ≈ 0.0714 ≥ 0.04 ⇒ ACT from the SKIPPED
        // day-2 position (serial state, I-62): targets =
        // [0.5×1.05/12, 0.5×1.05/18] = [0.04375, 0.0291667];
        // delta = [−0.00625, +0.0041667]; holding = 0.025;
        // trade = −0.0052083; costs on 0.075/0.075 notional;
        // equity[2] = 1.0375.
        let equity2 = d0 * 11.5 + d1 * 18.5;
        let eq_s3 = d0 * 12.0 + d1 * 18.0;
        let hw3_0 = d0 * 12.0 / eq_s3;
        let hw3_1 = d1 * 18.0 / eq_s3;
        let est3 = ((0.5 - hw3_0).abs() + (0.5 - hw3_1).abs()) / 2.0;
        assert!(est3 >= 0.04, "day-3 est crosses threshold");
        let ts_a = 0.5 * 1.0 * eq_s3 / 12.0;
        let ts_b = 0.5 * 1.0 * eq_s3 / 18.0;
        let dd_a = ts_a - d0;
        let dd_b = ts_b - d1;
        let holding3 = d0 * (12.5 - 11.5) + d1 * (17.5 - 18.5);
        let trade3 = dd_a * (12.5 - 12.0) + dd_b * (17.5 - 18.0);
        let sell_n3 = (-dd_a) * 12.0;
        let buy_n3 = dd_b * 18.0;
        let pnl3 = holding3 + trade3 - buy_n3 * 0.001 - sell_n3 * 0.002;
        assert_eq!(sparse.pnl[3], pnl3);
        assert_ratio(sparse.ret[3], pnl3 / equity2);
        assert_eq!(
            sparse.turnover[3],
            ((dd_a * 12.0).abs() + (dd_b * 18.0).abs()) / equity2
        );
        // Day 4: holding_w = [0.5342, 0.4658] ⇒ est ≈ 0.0342 < 0.04 ⇒ no
        // action; holding leg on the day-3 position; turnover = 0.
        let pos_a = d0 + dd_a;
        let pos_b = d1 + dd_b;
        let eq_s4 = pos_a * 13.0 + pos_b * 17.0;
        let hw4_0 = pos_a * 13.0 / eq_s4;
        let hw4_1 = pos_b * 17.0 / eq_s4;
        let est4 = ((0.5 - hw4_0).abs() + (0.5 - hw4_1).abs()) / 2.0;
        assert!(est4 < 0.04, "day-4 est below threshold");
        assert_eq!(sparse.turnover[4], 0.0);
        assert_eq!(sparse.pnl[4], pos_a * (13.5 - 12.5) + pos_b * (16.5 - 17.5));
        // Cumulative attribution: Sparse skipped two drift-rebalance days.
        let sparse_total: f64 = sparse.turnover.iter().sum();
        let daily_total: f64 = daily.turnover.iter().sum();
        assert!(
            sparse_total < daily_total,
            "sparse turnover {sparse_total} < daily {daily_total}"
        );

        // (b) Row-change trigger: a changed W row acts REGARDLESS of est
        // (exact f64 != on any cell). 2 × 3, threshold 0.9 (est ≈ 0.037
        // would never gate open). W = [[0, 0], [0.5, 0.5], [0.6, 0.4]];
        // exec = [[10, 20], [10, 20], [11, 19]];
        // close = [[10.5, 19.5], [10.5, 19.5], [11.5, 18.5]].
        let w_b = [0.0, 0.0, 0.5, 0.5, 0.6, 0.4];
        let exec_b = [10.0, 20.0, 10.0, 20.0, 11.0, 19.0];
        let close_b = [10.5, 19.5, 10.5, 19.5, 11.5, 18.5];
        let states_b = all_normal(6);
        let out_b = run_sched(
            &w_b,
            &close_b,
            None,
            &exec_b,
            &states_b,
            3,
            2,
            &zero_cost(),
            &vwap_continuous(),
            &RebalanceSchedule::Sparse { threshold: 0.9 },
            0,
            DEFAULT_EPSILON,
            false,
        )
        .unwrap();
        assert!(0.6_f64 != 0.5_f64, "row change = exact f64 !=");
        // Day 2: row changed ⇒ act. equity_sizing = 1.025;
        // targets = [0.6×1.025/11, 0.4×1.025/19];
        // delta = [+0.00591, −0.00342]; holding = 0.025.
        let eq_s2_b = d0 * 11.0 + d1 * 19.0;
        let ts_a_b = 0.6 * 1.0 * eq_s2_b / 11.0;
        let ts_b_b = 0.4 * 1.0 * eq_s2_b / 19.0;
        let dd_a_b = ts_a_b - d0;
        let dd_b_b = ts_b_b - d1;
        let holding2_b = d0 * (11.5 - 10.5) + d1 * (18.5 - 19.5);
        let trade2_b = dd_a_b * (11.5 - 11.0) + dd_b_b * (18.5 - 19.0);
        let pnl2_b = holding2_b + trade2_b;
        assert_eq!(out_b.pnl[2], pnl2_b);
        assert_eq!(
            out_b.turnover[2],
            ((dd_a_b * 11.0).abs() + (dd_b_b * 19.0).abs()) / equity1
        );
        assert!(out_b.turnover[2] > 0.0, "row change forces the action");
    }

    #[test]
    fn serial_matrix_warmup_zero_excluded() {
        // I-59/A-07 + cr-071a: t < eff_warmup ⇒ delta ≡ 0, position ≡ 0,
        // and the three output series are exactly 0 over the no-exec
        // segment (the zero rows carry no signal, no fills, no cost).
        // eff_warmup = max(1, warmup_days) under the default lagged
        // contract — day 0 is gated even with warmup = 0, and a declared
        // warmup extends the span (W rows inside are exactly 0 per R3-c).
        //
        // 2 assets × 3 days, Open + FixedAtDecision, zero cost,
        // warmup = 2 days. W = [[0, 0], [0, 0], [0.5, 0.5]];
        // sizing = [[10, 20]] × 3;
        // exec = [[9.5, 19], [10.5, 20.5], [11.5, 21.5]];
        // close = [[10, 20], [11, 21], [12, 22]].
        let w = [0.0, 0.0, 0.0, 0.0, 0.5, 0.5];
        let sizing = [10.0, 20.0, 10.0, 20.0, 10.0, 20.0];
        let exec = [9.5, 19.0, 10.5, 20.5, 11.5, 21.5];
        let close = [10.0, 20.0, 11.0, 21.0, 12.0, 22.0];
        let states = all_normal(6);
        let out = run(
            &w,
            &close,
            Some(&sizing),
            &exec,
            &states,
            3,
            2,
            &zero_cost(),
            &open_fixed(),
            2,
            DEFAULT_EPSILON,
            false,
        )
        .unwrap();
        // Days 0–1 (no-exec span): despite moving prices, all three series
        // are EXACTLY 0 — no signals, no fills, no cost, and the (zero)
        // rows carry no return into the report stage.
        for t in 0..2 {
            assert_eq!(out.pnl[t], 0.0);
            assert_eq!(out.ret[t], 0.0);
            assert_eq!(out.turnover[t], 0.0);
        }
        // Day 2 (first active day): position still ≡ 0 ⇒ the opening
        // semantics apply: equity_sizing fallback 1, open_asset fallback 1.
        // delta = [0.05, 0.025];
        // trade leg = 0.05×0.5 + 0.025×0.5 = 0.0375;
        // turnover = 0.575 + 0.5375 = 1.1125.
        let d0: f64 = 0.5 * 1.0 * 1.0 / 10.0;
        let d1: f64 = 0.5 * 1.0 * 1.0 / 20.0;
        let pnl2 = d0 * (12.0 - 11.5) + d1 * (22.0 - 21.5);
        assert_eq!(out.pnl[2], pnl2);
        assert_ratio(out.ret[2], pnl2 / 1.0);
        assert_eq!(out.turnover[2], (d0 * 11.5).abs() + (d1 * 21.5).abs());

        // Wrapper: the NAV synthesized at the report stage is FLAT over
        // the no-exec rows (ret = 0 rows), and the no-exec rows' returns
        // are exactly 0 in the result carrier.
        let dates = vec![
            TradingDate::from_days(1),
            TradingDate::from_days(2),
            TradingDate::from_days(3),
        ];
        let mut config = ResearchConfig::raw();
        config.capital = 1.0;
        config.bar_form = BarComputeForm::SerialMatrix;
        let result = ResearchMode::new()
            .run_serial_matrix(
                &config,
                &dates,
                &w,
                &close,
                Some(&sizing),
                &exec,
                &states,
                2,
                &zero_cost(),
                &open_fixed(),
                &TradingConstraints::strict_factor(),
                &RebalanceSchedule::Daily,
                2,
                DEFAULT_EPSILON,
                false,
                false,
            )
            .unwrap();
        assert_eq!(result.returns[0], 0.0);
        assert_eq!(result.returns[1], 0.0);
        assert_eq!(result.nav[0].1, 1.0, "NAV flat through the no-exec span");
        assert_eq!(result.nav[1].1, 1.0, "NAV flat through the no-exec span");
        assert_eq!(result.nav[2].1, 1.0 * (1.0 + out.ret[2]));
        // NOTE (DEBT-087 field placement, surfaced in the batch report):
        // I-59's second clause — the warmup segment EXCLUDED from report
        // metrics — is not wired at the wrapper: the report currently
        // consumes the full declared axis (the no-exec rows contribute
        // exactly-zero returns). Final exclusion wiring lands with the
        // ResearchConfig warmup field (E-6 初拟); the kernel half pinned
        // here (zeroes + position ≡ 0) is the load-bearing behavior.
        assert_eq!(result.report.dates, dates);
    }

    #[test]
    fn serial_matrix_mark_to_market_handcalc() {
        // I-62/A-16 step 7: the serial recurrence position[t] =
        // position[t−1] + delta[t] and the daily mark-to-market equity[t]
        // = Σ position[t] × close[t] — holdings market value ONLY; pnl is
        // never re-injected (cash-error), and the next day's return
        // denominator is the previous mark-to-market equity.
        //
        // 2 assets × 4 days, Open + FixedAtDecision, zero cost.
        // W = [[0, 0], [0.5, 0.5], [0.6, 0.4], [0.3, 0.7]];
        // sizing = [[10, 20]] × 4;
        // exec = [[9.8, 20.2], [9.8, 20.2], [10.9, 19.1], [11.9, 20.9]];
        // close = [[10, 20], [10, 20], [11, 19], [12, 21]].
        let w = [0.0, 0.0, 0.5, 0.5, 0.6, 0.4, 0.3, 0.7];
        let sizing = [10.0, 20.0, 10.0, 20.0, 10.0, 20.0, 10.0, 20.0];
        let exec = [9.8, 20.2, 9.8, 20.2, 10.9, 19.1, 11.9, 20.9];
        let close = [10.0, 20.0, 10.0, 20.0, 11.0, 19.0, 12.0, 21.0];
        let states = all_normal(8);
        let out = run(
            &w,
            &close,
            Some(&sizing),
            &exec,
            &states,
            4,
            2,
            &zero_cost(),
            &open_fixed(),
            0,
            DEFAULT_EPSILON,
            false,
        )
        .unwrap();
        // Position/equity table (handcalc; day 0 gated, position ≡ 0):
        //   day 1: position [0.05, 0.025]  → equity[1] = 1.0
        //   day 2: delta [+0.01, −0.005]   → position [0.06, 0.02]
        //          → equity[2] = 0.06×11 + 0.02×19 = 1.04
        //   day 3: delta [−0.03, +0.015]   → position [0.03, 0.035]
        //          → equity[3] = 0.03×12 + 0.035×21 = 1.095
        let d0: f64 = 0.5 * 1.0 * 1.0 / 10.0;
        let d1: f64 = 0.5 * 1.0 * 1.0 / 20.0;
        // Day 1: trade leg = 0.005; turnover = 0.995; equity[1] = 1.0.
        let pnl1 = d0 * (10.0 - 9.8) + d1 * (20.0 - 20.2);
        assert_eq!(out.pnl[0], 0.0);
        assert_eq!(out.pnl[1], pnl1);
        assert_eq!(out.turnover[1], (d0 * 9.8).abs() + (d1 * 20.2).abs());
        let equity1 = d0 * 10.0 + d1 * 20.0;
        // Day 2: holding = 0.05×1 + 0.025×(−1) = 0.025;
        // trade = 0.01×0.1 + (−0.005)×(−0.1) = 0.0015; pnl = 0.0265;
        // turnover = 0.2045 over equity[1] = 1.0.
        let ts_a = 0.6 * 1.0 * (d0 * 10.0 + d1 * 20.0) / 10.0;
        let ts_b = 0.4 * 1.0 * (d0 * 10.0 + d1 * 20.0) / 20.0;
        let dd_a = ts_a - d0;
        let dd_b = ts_b - d1;
        let holding2 = d0 * (11.0 - 10.0) + d1 * (19.0 - 20.0);
        let trade2 = dd_a * (11.0 - 10.9) + dd_b * (19.0 - 19.1);
        let pnl2 = holding2 + trade2;
        assert_eq!(out.pnl[2], pnl2);
        assert_ratio(out.ret[2], pnl2 / equity1);
        assert_eq!(
            out.turnover[2],
            ((dd_a * 10.9).abs() + (dd_b * 19.1).abs()) / equity1
        );
        // Day 3: holding = 0.06×1 + 0.02×2 = 0.1;
        // trade = (−0.03)×0.1 + 0.015×0.1 = −0.0015; pnl = 0.0985.
        // The denominator is the MARK-TO-MARKET equity[2] = 1.04 — NOT
        // equity[2] + accumulated pnl (1.04 + 0.0315), NOT a compounded
        // NAV: pnl is never re-injected.
        let equity2 = ts_a * 11.0 + ts_b * 19.0;
        assert!(
            equity2 != equity1 + pnl1 + pnl2,
            "mark-to-market ≠ pnl reinjection"
        );
        let eq_s3 = ts_a * 10.0 + ts_b * 20.0;
        let ts2_a = 0.3 * 1.0 * eq_s3 / 10.0;
        let ts2_b = 0.7 * 1.0 * eq_s3 / 20.0;
        let dd2_a = ts2_a - ts_a;
        let dd2_b = ts2_b - ts_b;
        let holding3 = ts_a * (12.0 - 11.0) + ts_b * (21.0 - 19.0);
        let trade3 = dd2_a * (12.0 - 11.9) + dd2_b * (21.0 - 20.9);
        let pnl3 = holding3 + trade3;
        assert_eq!(out.pnl[3], pnl3);
        assert_ratio(out.ret[3], pnl3 / equity2);
        assert_eq!(
            out.turnover[3],
            ((dd2_a * 11.9).abs() + (dd2_b * 20.9).abs()) / equity2
        );
    }

    #[test]
    fn serial_matrix_turnover_full_double_sided() {
        // I-58: turnover = Σ |delta × execution_price| / open_asset,
        // DOUBLE-sided — a full portfolio swing (sell everything, buy the
        // full budget elsewhere) hits the boundary turnover = 2 exactly.
        //
        // 2 assets × 3 days, Close + FixedAtDecision (exec = close),
        // zero cost. W = [[0, 0], [1, 0], [0, 1]];
        // sizing = close = [[10, 20]] × 3.
        let w = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
        let close = [10.0, 20.0, 10.0, 20.0, 10.0, 20.0];
        let sizing = [10.0, 20.0, 10.0, 20.0, 10.0, 20.0];
        let states = all_normal(6);
        let out = run(
            &w,
            &close,
            Some(&sizing),
            &close,
            &states,
            3,
            2,
            &zero_cost(),
            &close_fixed(),
            0,
            DEFAULT_EPSILON,
            false,
        )
        .unwrap();
        // Day 1 (first active): buy-in 0.1 of A (notional 1.0 over the
        // fallback 1): turnover = 1 (one-sided by construction — nothing
        // to sell yet).
        let d0: f64 = 1.0 * 1.0 * 1.0 / 10.0;
        assert_eq!(out.turnover[0], 0.0);
        assert_eq!(out.turnover[1], (d0 * 10.0).abs() / 1.0);
        // Day 2: full swing A→B: sell 0.1 A (notional 1.0) + buy 0.05 B
        // (notional 1.0) over equity[1] = 1.0 ⇒ turnover = 2 EXACTLY —
        // the double-sided boundary.
        let dd_a = 0.0 - d0;
        let dd_b = 1.0 * 1.0 * (d0 * 10.0) / 20.0;
        let equity1 = d0 * 10.0;
        assert_eq!(
            out.turnover[2],
            ((dd_a * 10.0).abs() + (dd_b * 20.0).abs()) / equity1
        );
        assert_eq!(out.turnover[2], 2.0, "full turnover = 2 boundary");
        // Constant prices ⇒ both legs zero; pnl = 0 on the active days.
        assert_eq!(out.pnl[1], 0.0);
        assert_eq!(out.pnl[2], 0.0);
    }

    #[test]
    fn serial_matrix_turnover_partial_handcalc() {
        // I-58 partial rebalance: the kernel series is double-sided
        // Σ|delta×exec| / open_asset; the report layer keeps the A-15
        // single-sided /2/n WEIGHT caliber on the declared W (the two
        // calibers are aligned by declaration, not conflated).
        //
        // 2 assets × 3 days, Close + FixedAtDecision (exec = close),
        // zero cost. W = [[0, 0], [0.5, 0.5], [0.6, 0.4]];
        // sizing = close = [[10, 20]] × 3.
        let w = [0.0, 0.0, 0.5, 0.5, 0.6, 0.4];
        let close = [10.0, 20.0, 10.0, 20.0, 10.0, 20.0];
        let sizing = [10.0, 20.0, 10.0, 20.0, 10.0, 20.0];
        let states = all_normal(6);
        let out = run(
            &w,
            &close,
            Some(&sizing),
            &close,
            &states,
            3,
            2,
            &zero_cost(),
            &close_fixed(),
            0,
            DEFAULT_EPSILON,
            false,
        )
        .unwrap();
        // Day 1 (first active): buy-in, turnover = 1.0. Day 2: delta =
        // [+0.01, −0.005]; turnover = (0.01×10 + 0.005×20) / 1.0 = 0.2 —
        // double-sided (the single-sided reading of the same rebalance is
        // 0.1).
        let d0: f64 = 0.5 * 1.0 * 1.0 / 10.0;
        let d1: f64 = 0.5 * 1.0 * 1.0 / 20.0;
        assert_eq!(out.turnover[0], 0.0);
        assert_eq!(out.turnover[1], (d0 * 10.0).abs() + (d1 * 20.0).abs());
        let dd_a = 0.6 * 1.0 * (d0 * 10.0 + d1 * 20.0) / 10.0 - d0;
        let dd_b = 0.4 * 1.0 * (d0 * 10.0 + d1 * 20.0) / 20.0 - d1;
        let equity1 = d0 * 10.0 + d1 * 20.0;
        assert_eq!(
            out.turnover[2],
            ((dd_a * 10.0).abs() + (dd_b * 20.0).abs()) / equity1
        );
        assert_ratio(out.turnover[2], 0.2);
        // Report layer (A-15): Σ|ΔW| / 2 / n over the DECLARED W —
        // (|0|+|0| + |0.5|+|0.5| + |0.1|+|−0.1|) / 2 / 3 = 0.2.
        let dates = vec![
            TradingDate::from_days(1),
            TradingDate::from_days(2),
            TradingDate::from_days(3),
        ];
        let mut config = ResearchConfig::raw();
        config.capital = 1.0;
        config.bar_form = BarComputeForm::SerialMatrix;
        let result = ResearchMode::new()
            .run_serial_matrix(
                &config,
                &dates,
                &w,
                &close,
                Some(&sizing),
                &close,
                &states,
                2,
                &zero_cost(),
                &close_fixed(),
                &TradingConstraints::strict_factor(),
                &RebalanceSchedule::Daily,
                0,
                DEFAULT_EPSILON,
                false,
                false,
            )
            .unwrap();
        assert_eq!(result.turnover.as_deref(), Some(&out.turnover[..]));
        assert_ratio(result.report.turnover, 0.2);
    }

    #[test]
    fn serial_matrix_t1_t2_seam_degenerate() {
        // A-12 (cr-071 增补) seam degenerate anchor: zero cost + zero
        // filter (all Normal; the panel is all-valid-exec so the cr-068
        // E-2 freeze never triggers) + exec ≡ vwap ⇒ T1 and T2 outputs
        // must CONVERGE; the residual is attributed to the two registered
        // approximation items — the drift factor (close/sizing_price
        // mark-to-market drift retained in `position`) and the weight-space
        // approximation (T1's daily implicit costless drift rebalancing).
        //
        // cr-071a day-0 note (supersedes cr-071 R4): day 0 is a no-op on
        // the T2 side; on a well-formed lagged panel W[0] = 0 the T1
        // side's day-0 trading leg is also zero, so the seam holds from
        // day 0 inclusive under that condition (R3-d). The first ACTIVE
        // day (day 1 here) is the opening leg on both sides.
        //
        // Derivation (documented bound; NOT a bitwise assertion):
        // let g[t][i] = close[t][i]/close[t−1][i] − 1,
        //     a[t][i] = close[t][i]/vwap[t][i] − 1,
        //     b[t][i] = vwap[t][i]/close[t−1][i] − 1 = (g−a)/(1+a),
        //     h[t][i] = position[t−1][i]×close[t−1][i]/equity[t−1]
        //             = W[t−1][i]×u[i]/ΣW[t−1]u  (u = 1+a[t−1])
        // — T2's actual held weight (drift retained); T1 assumes h ≡
        // W[t−1] every morning (implicit costless drift rebalancing).
        // With S = Σh(1+b), zero cost, and ΣW = 1, exact algebra gives
        //
        //   ret_T2[t] − ret_T1[t]
        //     = Σ_i (h[i]−W[t−1][i])(g[i]−a[i])        [channel 1:
        //       weight-space approximation × daily moves]
        //     + (Σ_i h[i]b[i])(Σ_i W[t][i]a[i]) − Σ_i h[i]b[i]a[i]
        //                                             [channel 2:
        //       drift factor in the sizing frame]
        //
        // Both channels are SECOND-ORDER products of the close/vwap
        // dispersion with daily moves (they vanish when a ≡ 0 — the
        // exec ≡ close algebraic self-check — and when u is
        // cross-sectionally constant). Since h and W are non-negative and
        // sum to 1: Σ|h−W| ≤ 2, |b| ≤ max|g−a|/(1−max|a|), so
        //
        //   |residual[t]| ≤ 2 M[t] / (1 − A[t]),
        //   M[t] = max_i |g[i]−a[i]|, A[t] = max_i |a[i]|.
        //
        // The test asserts (i) day-0 agreement (both exactly 0 under the
        // lagged panel) and first-active-day opening-leg agreement, (ii)
        // the exact algebraic attribution to 1e-12, (iii) the a-priori
        // bound, (iv) a non-vacuous residual (the fixture exercises both
        // channels), and (v) NAV-end convergence under first-order
        // propagation of the daily residuals.
        //
        // 2 assets × 5 days. W = [[0, 0], [0.5, 0.5], [0.4, 0.6],
        // [0.6, 0.4], [0.5, 0.5]]; close = [[10, 20], [10, 20], [11, 19],
        // [10.5, 20.5], [11.5, 19.5]]; vwap = [[9.8, 20.2], [9.8, 20.2],
        // [10.9, 19.1], [10.4, 20.4], [11.4, 19.6]].
        let w = [0.0, 0.0, 0.5, 0.5, 0.4, 0.6, 0.6, 0.4, 0.5, 0.5];
        let close = [10.0, 20.0, 10.0, 20.0, 11.0, 19.0, 10.5, 20.5, 11.5, 19.5];
        let vwap = [9.8, 20.2, 9.8, 20.2, 10.9, 19.1, 10.4, 20.4, 11.4, 19.6];
        let n = 5;
        let n_assets = 2;
        let states = all_normal(10);
        let t2 = run(
            &w,
            &close,
            None,
            &vwap,
            &states,
            n,
            n_assets,
            &zero_cost(),
            &vwap_continuous(),
            0,
            DEFAULT_EPSILON,
            false,
        )
        .unwrap();
        let (nav_t1, ret_t1, freezes) = t1_nav_flat_bench(
            &w,
            &close,
            &vwap,
            n,
            n_assets,
            &zero_cost(),
            NavMode::Compound,
        );
        assert_eq!(freezes, 0, "all-valid-exec panel: no suspension freeze");
        // (i) Day 0 (cr-071a): T2 gated (ret = 0 exactly); T1's day-0
        // trading leg is zero on the lagged panel (W[0] = 0 ⇒ every cell
        // skipped) — the seam holds from day 0 inclusive.
        assert_eq!(t2.ret[0], 0.0);
        assert_ratio(t2.ret[0], ret_t1[0]);
        // Day 1 (first active): T2's trade leg builds the initial position
        // exactly like T1's first-active-day trading leg (ΔW = W[1] − 0) —
        // same real value, only float op order differs.
        assert_ratio(t2.ret[1], ret_t1[1]);
        // Independent T2 position replay (mirrors the kernel's op order)
        // for the attribution terms; scale ≡ 1.0 with an empty blocked set.
        let mut pos = [0.0f64; 2];
        let mut equity_prev = 0.0f64;
        let mut nav_t2 = 1.0f64;
        let mut nav_upper = 1.0f64;
        let mut resid_l1 = 0.0f64;
        let mut max_resid = 0.0f64;
        for t in 0..n {
            let wr = &w[t * 2..t * 2 + 2];
            let xr = &vwap[t * 2..t * 2 + 2];
            let cr = &close[t * 2..t * 2 + 2];
            if t >= 2 {
                let c_prev = &close[(t - 1) * 2..(t - 1) * 2 + 2];
                let w_prev = &w[(t - 1) * 2..(t - 1) * 2 + 2];
                let e = equity_prev;
                let h = [pos[0] * c_prev[0] / e, pos[1] * c_prev[1] / e];
                let g = [cr[0] / c_prev[0] - 1.0, cr[1] / c_prev[1] - 1.0];
                let a = [cr[0] / xr[0] - 1.0, cr[1] / xr[1] - 1.0];
                let b = [xr[0] / c_prev[0] - 1.0, xr[1] / c_prev[1] - 1.0];
                let channel1 =
                    (h[0] - w_prev[0]) * (g[0] - a[0]) + (h[1] - w_prev[1]) * (g[1] - a[1]);
                let shb = h[0] * b[0] + h[1] * b[1];
                let swa = wr[0] * a[0] + wr[1] * a[1];
                let shba = h[0] * b[0] * a[0] + h[1] * b[1] * a[1];
                let attribution = channel1 + shb * swa - shba;
                let residual = t2.ret[t] - ret_t1[t];
                // (ii) the residual IS the two registered channels.
                assert!(
                    (residual - attribution).abs() <= 1e-12,
                    "day {t}: residual {residual} != attribution {attribution}"
                );
                // (iii) the a-priori second-order bound.
                let m = (g[0] - a[0]).abs().max((g[1] - a[1]).abs());
                let amax = a[0].abs().max(a[1].abs());
                let bound = 2.0 * m / (1.0 - amax);
                assert!(
                    residual.abs() <= bound,
                    "day {t}: residual {residual} exceeds bound {bound}"
                );
                resid_l1 += residual.abs();
                max_resid = max_resid.max(residual.abs());
            }
            // Mirror the kernel's sizing/update (all Normal ⇒ scale = 1);
            // day 0 is gated (position stays ≡ 0, equity ≡ 0).
            if t > 0 {
                let mut equity_sizing = pos[0] * xr[0] + pos[1] * xr[1];
                if equity_sizing == 0.0 {
                    equity_sizing = 1.0;
                }
                let target = [
                    wr[0] * 1.0 * equity_sizing / xr[0],
                    wr[1] * 1.0 * equity_sizing / xr[1],
                ];
                pos[0] += target[0] - pos[0];
                pos[1] += target[1] - pos[1];
                equity_prev = pos[0] * cr[0] + pos[1] * cr[1];
            }
            nav_t2 *= 1.0 + t2.ret[t];
            nav_upper *= 1.0 + ret_t1[t].abs();
        }
        // (iv) non-vacuous: the fixture's close/vwap dispersion exercises
        // both channels at second order (~1e-4..1e-3 per active day).
        assert!(max_resid > 1e-6, "residual must be exercised: {max_resid}");
        // (v) NAV-end convergence: first-order propagation of the daily
        // residuals through compounding.
        let nav_diff = (nav_t2 - nav_t1[n]).abs();
        assert!(
            nav_diff <= resid_l1 * nav_upper,
            "nav end divergence {nav_diff} exceeds residual propagation {}",
            resid_l1 * nav_upper
        );
    }

    #[test]
    fn serial_matrix_slice_equals_whole_replay() {
        // I-62 (extends A-05): SerialMatrix carries position state — a
        // slice is the whole run ONLY under global replay (or a
        // checkpoint, DEBT-032/persistence-surface). cr-071a sharpens the
        // negative half: a naive cold-start slice of a well-formed lagged
        // panel is not even CONSTRUCTIBLE under the default contract (its
        // first row is a nonzero W row inside the slice's own no-exec
        // span ⇒ R3-c assembly Err); forcing it through the same-day
        // declaration runs, but diverges (state-carrying).
        //
        // 2 assets × 4 days, Open + FixedAtDecision, zero cost.
        // W = [[0, 0], [0.5, 0.5], [0.6, 0.4], [0.4, 0.6]];
        // sizing = [[10, 20]] × 4;
        // exec = [[9.5, 19], [9.5, 19], [10.5, 20.5], [11.5, 21.5]];
        // close = [[10, 20], [10, 20], [11, 21], [12, 22]].
        let w = [0.0, 0.0, 0.5, 0.5, 0.6, 0.4, 0.4, 0.6];
        let sizing = [10.0, 20.0, 10.0, 20.0, 10.0, 20.0, 10.0, 20.0];
        let exec = [9.5, 19.0, 9.5, 19.0, 10.5, 20.5, 11.5, 21.5];
        let close = [10.0, 20.0, 10.0, 20.0, 11.0, 21.0, 12.0, 22.0];
        let states = all_normal(8);
        let whole = run(
            &w,
            &close,
            Some(&sizing),
            &exec,
            &states,
            4,
            2,
            &zero_cost(),
            &open_fixed(),
            0,
            DEFAULT_EPSILON,
            false,
        )
        .unwrap();
        // Global replay: the kernel is causal (day t reads only inputs
        // ≤ t), so any PREFIX run reproduces the whole run's prefix
        // BITWISE — replay-from-origin is the slicing rule.
        let prefix = run(
            &w[..4],
            &close[..4],
            Some(&sizing[..4]),
            &exec[..4],
            &states[..4],
            2,
            2,
            &zero_cost(),
            &open_fixed(),
            0,
            DEFAULT_EPSILON,
            false,
        )
        .unwrap();
        assert_eq!(prefix.ret, whole.ret[..2], "prefix ret bitwise");
        assert_eq!(prefix.pnl, whole.pnl[..2], "prefix pnl bitwise");
        assert_eq!(
            prefix.turnover,
            whole.turnover[..2],
            "prefix turnover bitwise"
        );
        // Naive cold-start slice (days 2..4 fed as a standalone window)
        // under the DEFAULT contract: its day 0 is the nonzero row
        // [0.6, 0.4] inside the slice's own no-exec span ⇒ R3-c Err.
        let naive_err = run(
            &w[4..],
            &close[4..],
            Some(&sizing[4..]),
            &exec[4..],
            &states[4..],
            2,
            2,
            &zero_cost(),
            &open_fixed(),
            0,
            DEFAULT_EPSILON,
            false,
        )
        .unwrap_err();
        assert!(
            naive_err.to_string().contains("no-execution span"),
            "naive slice of a lagged panel fails closed (R3-c): {naive_err}"
        );
        // Forcing the slice through the same-day declaration (R3-b lifts
        // the bar) runs, but day 0 of the slice becomes a NEW opening day
        // — position ≡ 0, fallback denominators, and W[2] executes IN FULL
        // (a complete buy-in) instead of the delta from the accumulated
        // position.
        let naive = run_sd(
            &w[4..],
            &close[4..],
            Some(&sizing[4..]),
            &exec[4..],
            &states[4..],
            2,
            2,
            &zero_cost(),
            &open_fixed(),
            0,
            DEFAULT_EPSILON,
            false,
            true,
        )
        .unwrap();
        // Whole day 2: delta = [+0.01, −0.005] from position [0.05, 0.025]
        // ⇒ turnover 0.2075; pnl = 0.0775.
        let d0: f64 = 0.5 * 1.0 * 1.0 / 10.0;
        let d1: f64 = 0.5 * 1.0 * 1.0 / 20.0;
        let dd_a = 0.6 * 1.0 * (d0 * 10.0 + d1 * 20.0) / 10.0 - d0;
        let dd_b = 0.4 * 1.0 * (d0 * 10.0 + d1 * 20.0) / 20.0 - d1;
        let equity1 = d0 * 10.0 + d1 * 20.0;
        assert_eq!(
            whole.turnover[2],
            ((dd_a * 10.5).abs() + (dd_b * 20.5).abs()) / equity1
        );
        // Slice day 0 (= global day 2, forced same-day): full buy-in
        // [0.06, 0.02] ⇒ turnover = 0.06×10.5 + 0.02×20.5 = 1.04 over the
        // fallback 1.
        let nd_a: f64 = 0.6 * 1.0 * 1.0 / 10.0;
        let nd_b: f64 = 0.4 * 1.0 * 1.0 / 20.0;
        assert_eq!(naive.turnover[0], (nd_a * 10.5).abs() + (nd_b * 20.5).abs());
        // The slice diverges from the whole run's tail on its first day:
        // different trades, different pnl, different turnover.
        assert_ne!(naive.pnl[0], whole.pnl[2]);
        assert_ne!(naive.turnover[0], whole.turnover[2]);
        assert_ne!(naive.ret[0], whole.ret[2]);
    }

    #[test]
    fn serial_matrix_gross_net_double_run() {
        // A-12 (cr-071 增补) gross/net double-run invariant: the same
        // engine with cost rates zeroed produces the gross series; gross −
        // net = total friction cost; ANY single day with cost < 0 = engine
        // bug (mechanical assertion); higher rates ⇒ cumulative NAV
        // non-increasing (cost monotonicity).
        //
        // Cost never feeds back into sizing/positions (cash-error: no
        // account), so the three runs share bitwise-identical position
        // paths and turnover; the pnl difference is exactly the day's cost
        // legs. The no-exec day 0 (cr-071a) carries no trades, so its cost
        // is exactly 0.
        //
        // 2 assets × 4 days, Vwap + ContinuousSizing.
        // W = [[0, 0]] ++ [[0.5, 0.5]] × 3;
        // exec = [[10, 20], [10, 20], [11, 19], [12, 21]];
        // close = [[10.5, 19.5], [10.5, 19.5], [11.5, 18.5], [12.5, 21.5]].
        let w = [0.0, 0.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5];
        let exec = [10.0, 20.0, 10.0, 20.0, 11.0, 19.0, 12.0, 21.0];
        let close = [10.5, 19.5, 10.5, 19.5, 11.5, 18.5, 12.5, 21.5];
        let states = all_normal(8);
        let net1_cost = MatrixCostDecl::defaults(); // buy 0.0015 / sell 0.0025
        let net2_cost = MatrixCostDecl {
            buy_fee: net1_cost.buy_fee * 2.0,
            sell_fee: net1_cost.sell_fee * 2.0,
            buy_slippage: net1_cost.buy_slippage * 2.0,
            sell_slippage: net1_cost.sell_slippage * 2.0,
        };
        let run_with = |cost: &MatrixCostDecl| {
            run(
                &w,
                &close,
                None,
                &exec,
                &states,
                4,
                2,
                cost,
                &vwap_continuous(),
                0,
                DEFAULT_EPSILON,
                false,
            )
            .unwrap()
        };
        let gross = run_with(&zero_cost());
        let net1 = run_with(&net1_cost);
        let net2 = run_with(&net2_cost);
        // Identical position paths ⇒ bitwise-identical turnover.
        assert_eq!(gross.turnover, net1.turnover);
        assert_eq!(gross.turnover, net2.turnover);
        // Handcalc cost legs (defaults rates 0.0015/0.0025):
        // day 0: no trades (no-exec) → 0;
        // day 1 (first active): buy 1.0 notional → 0.0015;
        // day 2: sell 0.0375 + buy 0.0375 → 0.00015;
        // day 3: buy 0.003678229… + sell 0.003688231… (mirrored below).
        let d0: f64 = 0.5 * 1.0 * 1.0 / 10.0;
        let d1: f64 = 0.5 * 1.0 * 1.0 / 20.0;
        let buy_n1 = d0 * 10.0 + d1 * 20.0;
        let eq_s2 = d0 * 11.0 + d1 * 19.0;
        let ts_a = 0.5 * 1.0 * eq_s2 / 11.0;
        let ts_b = 0.5 * 1.0 * eq_s2 / 19.0;
        let sell_n2 = (d0 - ts_a) * 11.0;
        let buy_n2 = (ts_b - d1) * 19.0;
        let eq_s3 = ts_a * 12.0 + ts_b * 21.0;
        let ts2_a = 0.5 * 1.0 * eq_s3 / 12.0;
        let ts2_b = 0.5 * 1.0 * eq_s3 / 21.0;
        let buy_n3 = (ts2_a - ts_a) * 12.0;
        let sell_n3 = (ts_b - ts2_b) * 21.0;
        let buy_rate = net1_cost.buy_fee + net1_cost.buy_slippage;
        let sell_rate = net1_cost.sell_fee + net1_cost.sell_slippage;
        let expected_cost = [
            0.0,
            buy_n1 * buy_rate,
            buy_n2 * buy_rate + sell_n2 * sell_rate,
            buy_n3 * buy_rate + sell_n3 * sell_rate,
        ];
        let nav = |out: &SerialMatrixOutput| {
            let mut nav = vec![1.0f64];
            for r in &out.ret {
                nav.push(nav.last().unwrap() * (1.0 + r));
            }
            nav
        };
        let (nav_gross, nav_net1, nav_net2) = (nav(&gross), nav(&net1), nav(&net2));
        for t in 0..4 {
            let cost_t = gross.pnl[t] - net1.pnl[t];
            // Mechanical invariant: any single day with cost < 0 = engine bug.
            assert!(cost_t >= 0.0, "day {t}: cost {cost_t} < 0 = engine bug");
            assert_ratio(cost_t, expected_cost[t]);
            if t > 0 {
                assert!(cost_t > 0.0, "day {t}: trades exist, cost must be positive");
                // Per-day return ordering (identical open_asset denominators).
                assert!(net1.ret[t] <= gross.ret[t]);
            }
            // Cost monotonicity: cumulative NAV non-increasing in rates.
            assert!(nav_gross[t + 1] >= nav_net1[t + 1]);
            assert!(nav_net1[t + 1] >= nav_net2[t + 1]);
        }
        assert!(nav_gross[4] > nav_net1[4]);
        assert!(nav_net1[4] > nav_net2[4]);
    }

    #[test]
    fn serial_matrix_nonzero_warmup_weights_reject() {
        // R3-c (cr-071a, design spec ): a nonzero W row inside
        // the effective no-exec span = assembly Err — exact-0.0 comparison,
        // no tolerance (the fingerprint of an unlagged/lookahead-shaped
        // upstream panel; upstream must zero explicitly); a nonzero row ON
        // the first active day executes.
        //
        // 2 assets × 3 days, Close + FixedAtDecision (exec = close), zero
        // cost. close = [[10, 20], [10, 20], [11, 21]]; sizing = [[10, 20]] × 3.
        let close = [10.0, 20.0, 10.0, 20.0, 11.0, 21.0];
        let sizing = [10.0, 20.0, 10.0, 20.0, 10.0, 20.0];
        let states = all_normal(6);
        // (a) default contract, warmup_days = 0 ⇒ the day-0 bar stands:
        // W[0] nonzero ⇒ Err naming the day and the nonzero count.
        let w_bad0 = [0.5, 0.5, 0.5, 0.5, 0.5, 0.5];
        let err = run(
            &w_bad0,
            &close,
            Some(&sizing),
            &close,
            &states,
            3,
            2,
            &zero_cost(),
            &close_fixed(),
            0,
            DEFAULT_EPSILON,
            false,
        )
        .unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("t=0") && msg.contains("2 nonzero"),
            "names the day and the nonzero count: {msg}"
        );
        // (b) declared warmup = 2: a nonzero row on day 1 (inside the
        // span) ⇒ Err at t=1 (one nonzero cell).
        let w_bad1 = [0.0, 0.0, 0.0, 0.5, 0.5, 0.5];
        let err = run(
            &w_bad1,
            &close,
            Some(&sizing),
            &close,
            &states,
            3,
            2,
            &zero_cost(),
            &close_fixed(),
            2,
            DEFAULT_EPSILON,
            false,
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("t=1"),
            "names the violating day: {err}"
        );
        // (c) exact-0.0 comparison — no tolerance: a denormal 1e-320 cell
        // inside the span still rejects.
        let w_tiny = [1e-320, 0.0, 0.5, 0.5, 0.5, 0.5];
        assert!(
            run(
                &w_tiny,
                &close,
                Some(&sizing),
                &close,
                &states,
                3,
                2,
                &zero_cost(),
                &close_fixed(),
                0,
                DEFAULT_EPSILON,
                false,
            )
            .is_err(),
            "no tolerance: denormal cells reject"
        );
        // (d) a nonzero row ON the first active day (t == eff_warmup)
        // executes normally: warmup = 2, W[2] = [0.5, 0.5] buys
        // [0.05, 0.025] at exec = close ⇒ trade leg 0;
        // turnover = 0.05×11 + 0.025×21 = 1.075 over the fallback 1.
        let w_ok = [0.0, 0.0, 0.0, 0.0, 0.5, 0.5];
        let out = run(
            &w_ok,
            &close,
            Some(&sizing),
            &close,
            &states,
            3,
            2,
            &zero_cost(),
            &close_fixed(),
            2,
            DEFAULT_EPSILON,
            false,
        )
        .unwrap();
        assert_eq!(out.pnl[0], 0.0);
        assert_eq!(out.pnl[1], 0.0);
        let d0: f64 = 0.5 * 1.0 * 1.0 / 10.0;
        let d1: f64 = 0.5 * 1.0 * 1.0 / 20.0;
        assert_eq!(out.pnl[2], 0.0);
        assert_eq!(out.turnover[2], (d0 * 11.0).abs() + (d1 * 21.0).abs());
    }

    #[test]
    fn cr205_step1a_limit_blocking_uses_compounded_equity_sizing() {
        // Mathematical fixture (CR-205 #9): on day 0 buy 50%/50% at price 10.
        // On day 1 both assets double to 20 -> equity_sizing becomes 2.0,
        // holding position = [0.05, 0.05] shares.
        // On day 2, target weights become [0.7, 0.3] while asset 0 is LimitUp.
        // True buy intent is 0.7 * 2.0 / 20 - 0.05 = +0.02 > 0 (must be BLOCKED).
        // Under the old bug (`raw_budget = 1.0`), raw_delta was
        // 0.7 * 1.0 / 20 - 0.05 = -0.015 < 0, which failed to block the LimitUp buy!
        let close = [10.0, 10.0, 20.0, 20.0, 20.0, 20.0];
        let sizing = [10.0, 10.0, 10.0, 10.0, 20.0, 20.0];
        let exec = [10.0, 10.0, 20.0, 20.0, 20.0, 20.0];
        let w = [0.0, 0.0, 0.5, 0.5, 0.7, 0.3];
        let states = [
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Normal,
            TradableState::LimitUp,
            TradableState::Normal,
        ];
        let out = serial_matrix_t2_with_cost_schedule(
            &w,
            &close,
            Some(&sizing),
            &exec,
            &states,
            3,
            2,
            &zero_cost(),
            None,
            &OrderExecutionModel {
                sizing: SizingPolicy::FixedAtDecision,
                benchmark: ExecutionBenchmark::CanonicalDailyVwap,
            },
            &RebalanceSchedule::Daily,
            1,
            DEFAULT_EPSILON,
            false,
            false,
        )
        .unwrap();
        // Because asset 0 is LimitUp and pinned at 0.5 weight (0.05 shares),
        // asset 1 stays at 0.5 weight (0.05 shares) too -> zero trade on day 2!
        assert!(
            out.turnover[2].abs() < 1e-12,
            "LimitUp buy on compounded equity_sizing=2.0 must be blocked (turnover={})",
            out.turnover[2]
        );
    }

    #[test]
    fn cr206_serial_matrix_gross_matches_zero_cost_double_run_bitwise() {
        let n = 6;
        let n_assets = 3;
        let close = [
            10.0, 20.0, 15.0, // t=0
            10.5, 19.2, 15.6, // t=1
            11.0, 18.8, 16.2, // t=2
            10.7, 19.5, 15.9, // t=3
            11.3, 20.1, 16.5, // t=4
            11.1, 19.7, 17.0, // t=5
        ];
        let exec = [
            10.0, 20.0, 15.0, // t=0
            10.2, 19.5, 15.3, // t=1
            10.8, 19.0, 16.0, // t=2
            10.9, 19.1, 16.1, // t=3
            11.0, 19.9, 16.2, // t=4
            11.2, 19.8, 16.8, // t=5
        ];
        let sizing = [
            10.0, 20.0, 15.0, // t=0
            10.0, 20.0, 15.0, // t=1
            10.5, 19.2, 15.6, // t=2
            11.0, 18.8, 16.2, // t=3
            10.7, 19.5, 15.9, // t=4
            11.3, 20.1, 16.5, // t=5
        ];
        let w = [
            0.0, 0.0, 0.0, // t=0 lag
            0.5, 0.3, 0.2, // t=1
            0.2, 0.6, 0.2, // t=2
            0.7, 0.1, 0.2, // t=3
            0.3, 0.3, 0.4, // t=4
            0.1, 0.2, 0.7, // t=5
        ];
        let states = [
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Normal,
            TradableState::LimitUp,
            TradableState::Normal,
            TradableState::Suspended,
            TradableState::Normal,
            TradableState::LimitDown,
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Normal,
            TradableState::Normal,
        ];
        let const_cost = MatrixCostDecl {
            buy_fee: 0.0003,
            sell_fee: 0.0013,
            buy_slippage: 0.0010,
            sell_slippage: 0.0012,
        };
        let pit_schedule: Vec<MatrixCostDecl> = (0..n)
            .map(|t| MatrixCostDecl {
                buy_fee: 0.0001 + 0.00005 * (t as f64),
                sell_fee: 0.0006 + 0.0001 * ((n - t) as f64),
                buy_slippage: 0.001,
                sell_slippage: 0.001,
            })
            .collect();

        let models = [
            (
                OrderExecutionModel {
                    sizing: SizingPolicy::ContinuousSizing,
                    benchmark: ExecutionBenchmark::CanonicalDailyVwap,
                },
                None,
            ),
            (
                OrderExecutionModel {
                    sizing: SizingPolicy::FixedAtDecision,
                    benchmark: ExecutionBenchmark::Open,
                },
                Some(sizing.as_slice()),
            ),
            (
                OrderExecutionModel {
                    sizing: SizingPolicy::FixedAtDecision,
                    benchmark: ExecutionBenchmark::Close,
                },
                Some(sizing.as_slice()),
            ),
        ];
        let schedules = [
            RebalanceSchedule::Daily,
            RebalanceSchedule::Sparse { threshold: 0.15 },
        ];
        let cost_cases: Vec<(MatrixCostDecl, Option<&[MatrixCostDecl]>)> = vec![
            (zero_cost(), None),
            (const_cost, None),
            (const_cost, Some(pit_schedule.as_slice())),
        ];

        for (model, sizing_opt) in &models {
            for sched in &schedules {
                let zero_ref = serial_matrix_t2_with_cost_schedule(
                    &w,
                    &close,
                    *sizing_opt,
                    &exec,
                    &states,
                    n,
                    n_assets,
                    &zero_cost(),
                    None,
                    model,
                    sched,
                    1,
                    DEFAULT_EPSILON,
                    false,
                    false,
                )
                .unwrap();

                for (cost, day_sched) in &cost_cases {
                    let net_ref = serial_matrix_t2_with_cost_schedule(
                        &w,
                        &close,
                        *sizing_opt,
                        &exec,
                        &states,
                        n,
                        n_assets,
                        cost,
                        *day_sched,
                        model,
                        sched,
                        1,
                        DEFAULT_EPSILON,
                        false,
                        false,
                    )
                    .unwrap();
                    let both = serial_matrix_t2_with_cost_schedule_gross(
                        &w,
                        &close,
                        *sizing_opt,
                        &exec,
                        &states,
                        n,
                        n_assets,
                        cost,
                        *day_sched,
                        model,
                        sched,
                        1,
                        DEFAULT_EPSILON,
                        false,
                        false,
                    )
                    .unwrap();

                    for t in 0..n {
                        assert_eq!(both.net.ret[t].to_bits(), net_ref.ret[t].to_bits());
                        assert_eq!(both.net.pnl[t].to_bits(), net_ref.pnl[t].to_bits());
                        assert_eq!(
                            both.net.turnover[t].to_bits(),
                            net_ref.turnover[t].to_bits()
                        );
                        assert_eq!(both.gross_ret[t].to_bits(), zero_ref.ret[t].to_bits());
                        assert_eq!(both.gross_pnl[t].to_bits(), zero_ref.pnl[t].to_bits());
                        assert!(both.net.ret[t] <= both.gross_ret[t]);
                        assert!(both.net.pnl[t] <= both.gross_pnl[t]);
                    }
                    if day_sched.is_none()
                        && cost.buy_fee == 0.0
                        && cost.sell_fee == 0.0
                        && cost.buy_slippage == 0.0
                        && cost.sell_slippage == 0.0
                    {
                        for t in 0..n {
                            assert_eq!(both.net.ret[t].to_bits(), both.gross_ret[t].to_bits());
                            assert_eq!(both.net.pnl[t].to_bits(), both.gross_pnl[t].to_bits());
                        }
                    }
                }
            }
        }
    }
}
