//! Lab record types for T3 screening / strategy assembly (cr-042).
//! Tags are a lab-owned concept (not part of FactorContract); Screen queries
//! (ScreenConfig -> FactorSet) run through the FactorRegister task.

use std::collections::HashMap;

use alfars_contracts::alpha::signal::{MappingShape, SignalMapping};
use alfars_contracts::domain_ids::expr::FactorDirection;
use alfars_contracts::domain_ids::strat_risk::SamplingSemantics;
use alfars_core::ids::{DataVersion, InstrumentId, SchemaVersion};
use alfars_core::time::{CalendarKind, CalendarVersion};
use alfars_core::time::{Date, DateRange, Frequency, Timestamp, TradingDate};
use alfars_data::{
    AdjustmentAnchor, DataError, DatasetRegistry, FieldName, PanelCalendarLineage,
    PanelInputLineage, PanelPriceBasis, PanelVersion, PanelWire, PoolSnapshotVersion,
};
use alfars_executor::legacy::serial_matrix::{
    AdditiveBacktestReport, ExecutionBenchmark, ExecutorFormationPolicy, ExecutorQcutLabelId,
    ExecutorQcutProvenanceView, ExecutorQcutRankMethod, ExecutorQcutRule, ExecutorWeightMatrixView,
    ExecutorWeightSubject, FactorLag, FactorWeightExecution, FixedBooksizeAdditive,
    NoExecutionReason, OrderExecutionModel, ParticipationCaliber, SerialExposureDecl,
    SerialFactorResult, SignedFactorWeightProvenance, SizingPolicy, TradingConstraints,
    WeightRowState, factor_execution_declaration_fingerprint, summarize_additive_range,
};
use alfars_executor::{BacktestReport, FactorCostProfile, RebalanceSchedule};
use alfars_expr::eval::FactorValue;
use alfars_expr::legacy::factor_warehouse::FactorRevisionChain;
use alfars_expr::legacy::qcut::{
    FactorFormationPolicy, FactorWeightMatrix, FactorWeightSubject, QcutFormationState, QcutLabels,
};
use alfars_expr::legacy::registry::FactorRegistry;
use alfars_strat::legacy::factor_warehouse::{MissingAction, MissingHandling, SynthesisMethod};

/// One historical revision in a flat DataVersion predecessor chain.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NamedDataRevision {
    pub schema_major: u32,
    pub schema_minor: u32,
    pub fingerprint: String,
    pub created_at_micros: u64,
}

/// Stable, name-addressed DataVersion projection used by panel-version.v1.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NamedDataVersion {
    pub dataset: String,
    pub schema_major: u32,
    pub schema_minor: u32,
    pub fingerprint: String,
    pub created_at_micros: u64,
    /// Immediate predecessor first, oldest last.
    pub predecessors: Vec<NamedDataRevision>,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NamedPanelInputLineage {
    pub instrument: u64,
    pub fields: Vec<String>,
    pub version: NamedDataVersion,
}

/// Pool membership identity is deliberately distinct from dataset identity.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum StableUniverseVersion {
    Published { version: NamedDataVersion },
    ExplicitContract { fingerprint: String },
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StableCalendarLineage {
    pub source: String,
    pub market: String,
    pub kind: String,
    pub version: String,
    pub published_at_micros: u64,
    pub rule_schema: String,
    pub content_fingerprint: String,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum StablePriceBasis {
    Raw,
    BackwardAdjusted { anchor: String },
}

/// Complete data-panel identity carrier. Axes stay in the associated
/// PanelWire and are supplied when the fingerprint is validated.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StablePanelVersion {
    pub schema_version: String,
    pub fields: Vec<String>,
    pub inputs: Vec<NamedPanelInputLineage>,
    pub as_of_micros: u64,
    pub calendar: StableCalendarLineage,
    pub universe: Option<StableUniverseVersion>,
    pub price_basis: StablePriceBasis,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_panel_code_history"
    )]
    pub security_code_history: Option<alfars_data::legacy::research::SecurityCodeHistorySnapshot>,
    pub fingerprint: String,
}

fn deserialize_panel_code_history<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<alfars_data::legacy::research::SecurityCodeHistorySnapshot>, D::Error> {
    <alfars_data::legacy::research::SecurityCodeHistorySnapshot as serde::Deserialize>::deserialize(
        deserializer,
    )
    .map(Some)
}

fn record_error(reason: impl Into<String>) -> DataError {
    DataError::Internal {
        reason: reason.into(),
    }
}

fn canonical_positive_factor_id(value: &str) -> bool {
    !value.is_empty()
        && value.bytes().all(|byte| byte.is_ascii_digit())
        && value.as_bytes().first() != Some(&b'0')
        && value
            .parse::<u64>()
            .ok()
            .is_some_and(|parsed| parsed > 0 && parsed.to_string() == value)
}

fn record_hash<T: serde::Serialize>(value: &T) -> Result<String, DataError> {
    let mut sink = alfars_core::codec::canonical_json::Sha256Sink::new();
    serde_json::to_writer(&mut sink, value)
        .map_err(|error| record_error(format!("record hash serialization failed: {error}")))?;
    let (_, digest) = sink.finish();
    Ok(digest.iter().map(|byte| format!("{byte:02x}")).collect())
}

#[inline]
fn splitmix64_panel(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn missing_tag(m: Option<&alfars_contracts::market::missing::MissingReason>) -> u64 {
    match m {
        None => 0,
        Some(alfars_contracts::market::missing::MissingReason::Missing) => 1,
        Some(alfars_contracts::market::missing::MissingReason::NotTradable) => 2,
        Some(alfars_contracts::market::missing::MissingReason::Zero) => 3,
        Some(alfars_contracts::market::missing::MissingReason::NotInUniverse) => 4,
    }
}

/// Fast, deterministic, zero-JSON 128-bit binary digest over a `PanelWire`
/// (axes + raw f64 bits + missing tags), avoiding multi-megabyte `serde_json`
/// float-to-ASCII formatting on every factor wrap.
pub fn fast_panel_wire_digest(panel: &PanelWire) -> String {
    let mut h1 = splitmix64_panel(
        (panel.channel_count as u64)
            ^ (panel.dates.len() as u64).rotate_left(16)
            ^ (panel.instruments.len() as u64).rotate_left(36),
    );
    let mut h2 = splitmix64_panel(0x517c_c1b7_2722_0a95 ^ (panel.values.len() as u64));
    for &b in panel.schema_version.as_bytes() {
        h1 = splitmix64_panel(h1 ^ u64::from(b));
    }
    for &b in panel.layout.as_bytes() {
        h2 = splitmix64_panel(h2 ^ u64::from(b));
    }
    for d in &panel.dates {
        let v = d.days();
        h1 = splitmix64_panel(h1 ^ v);
        h2 = h2.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ v.rotate_left(11);
    }
    for inst in &panel.instruments {
        h1 = splitmix64_panel(h1 ^ inst.0);
        h2 = h2.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ inst.0.rotate_left(17);
    }
    for (val, miss) in panel.values.iter().zip(panel.missing.iter()) {
        let tag = missing_tag(miss.as_ref());
        let bits = match val {
            Some(v) if v.is_finite() => {
                if *v == 0.0 {
                    0_u64
                } else {
                    v.to_bits()
                }
            }
            _ => 0x7ff8_0000_0000_0000_u64,
        };
        let present = u64::from(val.is_some());
        h1 = h1.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ bits ^ (tag << 56) ^ (present << 62);
        h2 = h2.wrapping_add(
            bits.rotate_left(13) ^ (tag.wrapping_mul(0xbf58_476d_1ce4_e5b9)) ^ present,
        );
    }
    let hi = splitmix64_panel(h1 ^ h2.rotate_left(23));
    let lo = splitmix64_panel(h2 ^ h1.rotate_left(41));
    format!("pw128:{hi:016x}{lo:016x}")
}

fn lag_panel_core_to_wire(panel: &alfars_data::PanelCore) -> Result<PanelWire, DataError> {
    let dates = panel.dates();
    let instruments = panel.instruments();
    let n_dates = dates.len();
    let n_inst = instruments.len();
    let cells = n_dates
        .checked_mul(n_inst)
        .ok_or_else(|| record_error("factor lag panel shape overflow"))?;
    let src_vals = panel
        .channel_values(0)
        .map_err(|e| record_error(format!("factor lag channel values: {e:?}")))?;
    let src_miss = panel
        .channel_missing(0)
        .map_err(|e| record_error(format!("factor lag channel missing: {e:?}")))?;
    if n_dates == 0 || n_inst == 0 || src_vals.len() != cells || src_miss.len() != cells {
        return Err(record_error(
            "factor lag requires one non-empty, shape-valid channel",
        ));
    }
    let mut values = Vec::with_capacity(cells);
    let mut missing = Vec::with_capacity(cells);
    // Row 0: blanked by 1-session lag, preserving NotInUniverse mask cells.
    for m in &src_miss[..n_inst] {
        values.push(None);
        if matches!(
            m,
            Some(alfars_contracts::market::missing::MissingReason::NotInUniverse)
        ) {
            missing.push(Some(
                alfars_contracts::market::missing::MissingReason::NotInUniverse,
            ));
        } else {
            missing.push(Some(
                alfars_contracts::market::missing::MissingReason::Missing,
            ));
        }
    }
    // Rows 1..T: shifted directly from rows 0..T-1 in one contiguous pass.
    let copy_len = cells - n_inst;
    for (&v, m) in src_vals[..copy_len].iter().zip(&src_miss[..copy_len]) {
        if m.is_none() && v.is_finite() {
            values.push(Some(v));
            missing.push(None);
        } else {
            values.push(None);
            missing.push(m.clone().or(Some(
                alfars_contracts::market::missing::MissingReason::Missing,
            )));
        }
    }
    Ok(PanelWire {
        schema_version: "panel.v1".to_string(),
        layout: "channel_date_instrument_c".to_string(),
        channel_count: 1,
        dates: dates.to_vec(),
        instruments: instruments.to_vec(),
        values,
        missing,
    })
}

pub(crate) fn to_executor_qcut_label_id(
    id: &alfars_expr::legacy::qcut::QcutLabelId,
) -> ExecutorQcutLabelId {
    ExecutorQcutLabelId {
        carrier_schema_version: id.carrier_schema_version.clone(),
        rule: ExecutorQcutRule {
            bins: id.rule.bins,
            rank_method: match id.rule.rank_method {
                alfars_expr::legacy::qcut::QcutRankMethod::AverageRankAlpha => {
                    ExecutorQcutRankMethod::AverageRankAlpha
                }
            },
            rule_version: id.rule.rule_version.clone(),
        },
        payload_fingerprint: id.payload_fingerprint.clone(),
    }
}

pub(crate) fn to_executor_formation_policy(
    policy: FactorFormationPolicy,
) -> ExecutorFormationPolicy {
    match policy {
        FactorFormationPolicy::LeadingUnavailablePrefixThenFail => {
            ExecutorFormationPolicy::LeadingUnavailablePrefixThenFail
        }
    }
}

pub(crate) fn to_executor_weight_view(
    matrix: &FactorWeightMatrix,
) -> Result<ExecutorWeightMatrixView<'_>, crate::error::LabError> {
    matrix.validate_integrity().map_err(|error| {
        crate::error::LabError::Internal(format!("factor weight matrix invalid: {error:?}"))
    })?;
    Ok(ExecutorWeightMatrixView {
        dates: &matrix.dates,
        instruments: &matrix.instruments,
        weights: &matrix.weights,
        subject: match matrix.subject {
            FactorWeightSubject::Layer { bin } => ExecutorWeightSubject::Layer { bin },
            FactorWeightSubject::LongShort => ExecutorWeightSubject::LongShort,
        },
        factor_fingerprint: &matrix.factor_fingerprint,
        qcut_label_fingerprint: &matrix.qcut_label_fingerprint,
        payload_fingerprint: &matrix.payload_fingerprint,
    })
}

pub(crate) fn to_executor_qcut_provenance<'a>(
    labels: &'a QcutLabels,
    qcut_label_ref: &'a ExecutorQcutLabelId,
) -> Result<ExecutorQcutProvenanceView<'a>, crate::error::LabError> {
    labels.validate_integrity().map_err(|error| {
        crate::error::LabError::Internal(format!("qcut labels invalid: {error:?}"))
    })?;
    Ok(ExecutorQcutProvenanceView {
        qcut_label_ref,
        direction: labels.direction,
        factor_instance: &labels.factor_instance,
        factor_value_version_seq: labels.factor_value_version_seq,
        factor_value_panel_fingerprint: &labels.factor_value_panel_fingerprint,
        factor_input_panel_version: &labels.factor_input_panel_version,
    })
}

pub fn assemble_factor_weight_execution(
    factor: &FactorValueRecord,
    labels: &QcutLabels,
    signed: &FactorWeightMatrix,
) -> Result<FactorWeightExecution, DataError> {
    if labels.dates != factor.panel.dates
        || labels.instruments != factor.panel.instruments
        || signed.dates != labels.dates
        || signed.instruments != labels.instruments
        || signed.subject != FactorWeightSubject::LongShort
        || signed.factor_fingerprint != labels.factor_instance
        || signed.qcut_label_fingerprint != labels.payload_fingerprint
        || labels.factor_instance != factor.deterministic_fingerprint
        || labels.factor_value_version_seq != factor.version_seq
        || labels.factor_input_panel_version != factor.stable_input_version
    {
        return Err(record_error(
            "signed-factor assembly inputs have inconsistent identity or axes",
        ));
    }
    let dates = labels.dates.as_slice();
    let instruments = labels.instruments.as_slice();
    let cells = dates
        .len()
        .checked_mul(instruments.len())
        .ok_or_else(|| record_error("signed-factor execution axes overflow"))?;
    if signed.weights.len() != cells || labels.formation.len() != dates.len() {
        return Err(record_error("signed-factor assembly shape mismatch"));
    }
    if factor.lag_sessions != 1 {
        return Err(record_error(
            "signed-factor assembly requires the Expr-owned one-session lag",
        ));
    }
    let mut row_states = Vec::with_capacity(dates.len());
    for (t, formation) in labels.formation.iter().enumerate().take(dates.len()) {
        if t == 0 {
            if signed.weights[..instruments.len()]
                .iter()
                .any(|weight| weight.to_bits() != 0)
            {
                return Err(record_error(
                    "Expr upstream-lag row must have exact-zero weights",
                ));
            }
            row_states.push(WeightRowState::NoExecution(NoExecutionReason::UpstreamLag));
            continue;
        }
        match formation {
            QcutFormationState::UnavailableFormation => row_states.push(
                WeightRowState::NoExecution(NoExecutionReason::FormationWarmup),
            ),
            QcutFormationState::Available => row_states.push(WeightRowState::Active),
        }
    }
    if !row_states.contains(&WeightRowState::Active) {
        return Err(record_error(
            "one-session lag produced no active execution row",
        ));
    }
    let row_state_fingerprint = record_hash(&row_states)?;
    let execution_weight_axes_fingerprint = record_hash(&(dates, instruments))?;
    let execution_weight_payload_fingerprint = record_hash(&signed.weights)?;
    let qcut_label_ref = to_executor_qcut_label_id(&labels.as_id());
    let mut provenance = SignedFactorWeightProvenance {
        factor_instance: labels.factor_instance.clone(),
        factor_value_version_seq: labels.factor_value_version_seq,
        factor_value_panel_fingerprint: labels.factor_value_panel_fingerprint.clone(),
        factor_input_panel_version: labels.factor_input_panel_version.clone(),
        direction: labels.direction,
        qcut_label_ref,
        signed_panel_fingerprint: signed.payload_fingerprint.clone(),
        lag: FactorLag::OneSession,
        formation_policy: to_executor_formation_policy(labels.formation_policy),
        row_state_fingerprint,
        execution_weight_axes_fingerprint,
        execution_weight_payload_fingerprint,
        weight_rule_version: "signed-top-bottom-from-lagged-factor.v1".into(),
        payload_fingerprint: String::new(),
    };
    provenance.payload_fingerprint = record_hash(&(
        provenance.factor_instance.as_str(),
        provenance.factor_value_version_seq,
        provenance.factor_value_panel_fingerprint.as_str(),
        &provenance.factor_input_panel_version,
        provenance.direction,
        &provenance.qcut_label_ref,
        provenance.signed_panel_fingerprint.as_str(),
        provenance.lag,
        provenance.formation_policy,
        provenance.row_state_fingerprint.as_str(),
        provenance.execution_weight_axes_fingerprint.as_str(),
        provenance.execution_weight_payload_fingerprint.as_str(),
        provenance.weight_rule_version.as_str(),
    ))?;
    let mut out = FactorWeightExecution {
        schema_version: "factor-weight-execution.v1".into(),
        provenance,
        row_states,
        payload_fingerprint: String::new(),
    };
    out.payload_fingerprint = record_hash(&(
        out.schema_version.as_str(),
        &out.provenance,
        &out.row_states,
    ))?;
    Ok(out)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum FactorBacktestEngine {
    CpuSerialT2,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorDateRange {
    pub start: TradingDate,
    pub end: TradingDate,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EconomicResultRange {
    pub start: TradingDate,
    pub end: TradingDate,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChronologicalFold {
    pub train: FactorDateRange,
    pub validation: FactorDateRange,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChronologicalEvaluationPlan {
    pub folds: Vec<ChronologicalFold>,
    pub final_holdout: FactorDateRange,
}

impl ChronologicalEvaluationPlan {
    /// Past observations may recur in expanding training sets. Evaluation
    /// observations are disjoint, and no training set reaches its validation.
    pub fn is_ordered(&self) -> bool {
        !self.folds.is_empty()
            && self.final_holdout.start <= self.final_holdout.end
            && self.folds.iter().all(|fold| {
                fold.train.start <= fold.train.end
                    && fold.validation.start <= fold.validation.end
                    && fold.train.end < fold.validation.start
                    && fold.validation.end < self.final_holdout.start
            })
            && self.folds.windows(2).all(|pair| {
                pair[0].validation.end < pair[1].validation.start
                    && pair[0].train.end <= pair[1].train.end
            })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum FactorResearchPriceCoordinate {
    BackwardAdjustedFirstValid,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorBacktestSpec {
    pub schema_version: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub share_exchange: Option<alfars_data::legacy::research::ShareExchangeSnapshot>,
    pub expected_factor_id: String,
    pub expected_base_factor_key: String,
    pub expected_market: String,
    pub expected_direction: FactorDirection,
    pub bins: usize,
    pub engine: FactorBacktestEngine,
    pub exposure: SerialExposureDecl,
    pub lag: FactorLag,
    pub order_execution_model: OrderExecutionModel,
    pub trading_constraints: TradingConstraints,
    pub schedule: RebalanceSchedule,
    pub formation_policy: FactorFormationPolicy,
    pub price_coordinate: FactorResearchPriceCoordinate,
    pub cost_profile: FactorCostProfile,
    pub capacity_booksize: f64,
    pub participation_cap: f64,
    pub max_task_allocation_bytes: u64,
    pub evaluation_plan: ChronologicalEvaluationPlan,
}

impl FactorBacktestSpec {
    pub fn validate(&self) -> Result<FixedBooksizeAdditive, DataError> {
        if self.schema_version
            != if self
                .share_exchange
                .as_ref()
                .is_some_and(|s| s.schema_version() == 2)
            {
                "factor-backtest-spec.v3"
            } else if self.share_exchange.is_some() {
                "factor-backtest-spec.v2"
            } else {
                "factor-backtest-spec.v1"
            }
            || !canonical_positive_factor_id(&self.expected_factor_id)
            || self.expected_base_factor_key.is_empty()
            || self.expected_market != "CN"
            || self.bins < 2
            || self.engine != FactorBacktestEngine::CpuSerialT2
            || self.lag != FactorLag::OneSession
            || self.order_execution_model.benchmark != ExecutionBenchmark::CanonicalDailyVwap
            || self.order_execution_model.sizing != SizingPolicy::ContinuousSizing
            || self.schedule != RebalanceSchedule::Daily
            || self.formation_policy != FactorFormationPolicy::LeadingUnavailablePrefixThenFail
            || self.price_coordinate != FactorResearchPriceCoordinate::BackwardAdjustedFirstValid
            || self.trading_constraints != TradingConstraints::strict_factor()
            || self.max_task_allocation_bytes == 0
            || !self.evaluation_plan.is_ordered()
        {
            return Err(record_error("invalid strict factor-backtest declaration"));
        }
        if let Some(source) = &self.share_exchange {
            source.validate_integrity()?;
        }
        let SerialExposureDecl::SignedFactor {
            caliber,
            participation_caliber,
        } = self.exposure;
        if participation_caliber != ParticipationCaliber::ResearchAdjustedNotionalOverRawCnyAmount
            || !caliber.booksize.is_finite()
            || caliber.booksize <= 0.0
            || !self.capacity_booksize.is_finite()
            || self.capacity_booksize <= 0.0
            || !self.participation_cap.is_finite()
            || self.participation_cap <= 0.0
        {
            return Err(record_error(
                "factor-backtest exposure/capacity declaration is invalid",
            ));
        }
        if self.cost_profile != FactorCostProfile::AlphaBaseline {
            return Err(record_error("unsupported strict factor cost profile"));
        }
        Ok(caliber)
    }

    /// Fingerprint the fixed testing methodology shared by one statistical
    /// cohort. Candidate-local call identity (factor id/key/direction) is
    /// validated separately by `FactorBacktestRecord` and deliberately does
    /// not split an otherwise common multiple-testing declaration.
    pub fn test_declaration_fingerprint(&self) -> Result<String, DataError> {
        self.validate()?;
        #[derive(serde::Serialize)]
        struct FixedTestDeclaration<'a> {
            schema_version: &'a str,
            #[serde(skip_serializing_if = "Option::is_none")]
            share_exchange: &'a Option<alfars_data::legacy::research::ShareExchangeSnapshot>,
            expected_market: &'a str,
            bins: usize,
            engine: FactorBacktestEngine,
            exposure: &'a SerialExposureDecl,
            lag: FactorLag,
            order_execution_model: OrderExecutionModel,
            trading_constraints: TradingConstraints,
            schedule: RebalanceSchedule,
            formation_policy: FactorFormationPolicy,
            price_coordinate: FactorResearchPriceCoordinate,
            cost_profile: FactorCostProfile,
            capacity_booksize: f64,
            participation_cap: f64,
            max_task_allocation_bytes: u64,
            evaluation_plan: &'a ChronologicalEvaluationPlan,
        }
        record_hash(&FixedTestDeclaration {
            schema_version: &self.schema_version,
            share_exchange: &self.share_exchange,
            expected_market: &self.expected_market,
            bins: self.bins,
            engine: self.engine,
            exposure: &self.exposure,
            lag: self.lag,
            order_execution_model: self.order_execution_model,
            trading_constraints: self.trading_constraints,
            schedule: self.schedule,
            formation_policy: self.formation_policy,
            price_coordinate: self.price_coordinate,
            cost_profile: self.cost_profile,
            capacity_booksize: self.capacity_booksize,
            participation_cap: self.participation_cap,
            max_task_allocation_bytes: self.max_task_allocation_bytes,
            evaluation_plan: &self.evaluation_plan,
        })
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RangeEvidence {
    pub factor_range: FactorDateRange,
    pub economic_range: EconomicResultRange,
    pub first_series_index: usize,
    pub last_series_index: usize,
    pub economic: AdditiveBacktestReport,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChronologicalFoldRecord {
    pub train: RangeEvidence,
    pub validation: RangeEvidence,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum CrossRunReuseRecord {
    NotEvaluatedWarehouseLedger,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChronologicalEvaluationRecord {
    pub folds: Vec<ChronologicalFoldRecord>,
    pub final_holdout: RangeEvidence,
    pub within_run_non_overlap: bool,
    pub cross_run_reuse: CrossRunReuseRecord,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum FactorAllocationStage {
    QcutLabels,
    SignedTopBottomWeights,
    ClosePanel,
    ExecutionPanel,
    SizingPanel,
    RawAmountPanel,
    PositionReturnPanel,
    DailyTradableState,
    SerialMatrix,
    ShareExchangeInputs,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorAllocationBudget {
    pub ordinal: usize,
    pub stage: FactorAllocationStage,
    pub retained_before_bytes: u64,
    pub requested_capacity_bytes: u64,
    pub live_after_bytes: u64,
    pub allocation_budget_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorBacktestResourcePlan {
    pub dates: usize,
    pub label_dates: usize,
    pub instruments: usize,
    pub existing_peak_bytes: u64,
    pub new_peak_bytes: u64,
    pub planned_peak_bytes: u64,
    pub allocations: Vec<FactorAllocationBudget>,
    pub max_task_allocation_bytes: u64,
    pub accounting_version: String,
}

impl FactorBacktestResourcePlan {
    fn validate(&self, dates: usize, instruments: usize) -> Result<(), DataError> {
        let mut expected_stages = vec![
            FactorAllocationStage::QcutLabels,
            FactorAllocationStage::SignedTopBottomWeights,
            FactorAllocationStage::ClosePanel,
            FactorAllocationStage::ExecutionPanel,
            FactorAllocationStage::SizingPanel,
            FactorAllocationStage::RawAmountPanel,
            FactorAllocationStage::PositionReturnPanel,
            FactorAllocationStage::DailyTradableState,
            FactorAllocationStage::SerialMatrix,
        ];
        if self.accounting_version == "factor-backtest-memory.v2" {
            expected_stages.push(FactorAllocationStage::ShareExchangeInputs);
        }
        if !matches!(
            self.accounting_version.as_str(),
            "factor-backtest-memory.v1" | "factor-backtest-memory.v2"
        ) || self.dates != dates
            || self.label_dates != dates
            || self.instruments != instruments
            || self.max_task_allocation_bytes == 0
            || self.allocations.len() != expected_stages.len()
        {
            return Err(record_error("factor backtest resource plan shape mismatch"));
        }
        let mut retained = self.existing_peak_bytes;
        for (ordinal, (allocation, stage)) in
            self.allocations.iter().zip(expected_stages).enumerate()
        {
            let live_after = retained
                .checked_add(allocation.requested_capacity_bytes)
                .ok_or_else(|| record_error("factor backtest resource plan overflow"))?;
            if allocation.ordinal != ordinal
                || allocation.stage != stage
                || allocation.retained_before_bytes != retained
                || allocation.requested_capacity_bytes == 0
                || allocation.allocation_budget_bytes != allocation.requested_capacity_bytes
                || allocation.live_after_bytes != live_after
            {
                return Err(record_error("factor backtest resource allocation mismatch"));
            }
            retained = live_after;
        }
        if self.planned_peak_bytes != retained
            || self.new_peak_bytes
                != retained
                    .checked_sub(self.existing_peak_bytes)
                    .ok_or_else(|| record_error("factor backtest resource peak underflow"))?
            || retained > self.max_task_allocation_bytes
        {
            return Err(record_error("factor backtest resource peak mismatch"));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorBacktestRecord {
    pub format_version: u16,
    pub semantics_version: String,
    pub factor_id: String,
    pub factor_key: String,
    pub factor_instance: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stable_release_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stable_evaluation_id: Option<String>,
    pub expression: String,
    pub direction: FactorDirection,
    pub market: String,
    pub universe: String,
    pub dates: Vec<TradingDate>,
    pub instruments: Vec<InstrumentId>,
    pub factor_version_seq: usize,
    pub factor_input_version: alfars_data::legacy::research::StablePanelVersion,
    pub mask_fingerprint: Option<String>,
    pub cutoff_fingerprint: String,
    pub generation: u64,
    pub code_git_hash: String,
    pub config: FactorBacktestSpec,
    pub test_declaration_fingerprint: String,
    pub return_caliber: FixedBooksizeAdditive,
    pub qcut_labels: QcutLabels,
    pub long_short_weights: FactorWeightMatrix,
    pub weight_execution: FactorWeightExecution,
    pub state: alfars_data::legacy::research::DailyTradableState,
    pub result: SerialFactorResult,
    pub evaluation: ChronologicalEvaluationRecord,
    pub resource_plan: FactorBacktestResourcePlan,
    pub deterministic_fingerprint: String,
}

/// The original hash byte stream, without cloning the dense execution owners.
struct FactorBacktestFingerprint<'a>(&'a FactorBacktestRecord);

impl serde::Serialize for FactorBacktestFingerprint<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let mut fields = serializer.serialize_struct(
            "FactorBacktestRecord",
            28 + usize::from(self.0.stable_release_id.is_some())
                + usize::from(self.0.stable_evaluation_id.is_some()),
        )?;
        fields.serialize_field("format_version", &self.0.format_version)?;
        fields.serialize_field("semantics_version", &self.0.semantics_version)?;
        fields.serialize_field("factor_id", &self.0.factor_id)?;
        fields.serialize_field("factor_key", &self.0.factor_key)?;
        fields.serialize_field("factor_instance", &self.0.factor_instance)?;
        if let Some(value) = &self.0.stable_release_id {
            fields.serialize_field("stable_release_id", value)?;
        }
        if let Some(value) = &self.0.stable_evaluation_id {
            fields.serialize_field("stable_evaluation_id", value)?;
        }
        fields.serialize_field("expression", &self.0.expression)?;
        fields.serialize_field("direction", &self.0.direction)?;
        fields.serialize_field("market", &self.0.market)?;
        fields.serialize_field("universe", &self.0.universe)?;
        fields.serialize_field("dates", &self.0.dates)?;
        fields.serialize_field("instruments", &self.0.instruments)?;
        fields.serialize_field("factor_version_seq", &self.0.factor_version_seq)?;
        fields.serialize_field("factor_input_version", &self.0.factor_input_version)?;
        fields.serialize_field("mask_fingerprint", &self.0.mask_fingerprint)?;
        fields.serialize_field("cutoff_fingerprint", &self.0.cutoff_fingerprint)?;
        fields.serialize_field("generation", &self.0.generation)?;
        fields.serialize_field("code_git_hash", &self.0.code_git_hash)?;
        fields.serialize_field("config", &self.0.config)?;
        fields.serialize_field(
            "test_declaration_fingerprint",
            &self.0.test_declaration_fingerprint,
        )?;
        fields.serialize_field("return_caliber", &self.0.return_caliber)?;
        fields.serialize_field("qcut_labels", &self.0.qcut_labels)?;
        fields.serialize_field("long_short_weights", &self.0.long_short_weights)?;
        fields.serialize_field("weight_execution", &self.0.weight_execution)?;
        fields.serialize_field("state", &self.0.state)?;
        fields.serialize_field("result", &self.0.result)?;
        fields.serialize_field("evaluation", &self.0.evaluation)?;
        fields.serialize_field("resource_plan", &self.0.resource_plan)?;
        fields.serialize_field("deterministic_fingerprint", "")?;
        fields.end()
    }
}

impl FactorBacktestRecord {
    pub fn computed_fingerprint(&self) -> Result<String, DataError> {
        record_hash(&FactorBacktestFingerprint(self))
    }

    #[cfg(test)]
    pub fn assert_legacy_fingerprint_equivalence(&self) {
        let mut legacy = self.clone();
        legacy.deterministic_fingerprint.clear();
        assert_eq!(
            serde_json::to_vec(&FactorBacktestFingerprint(self)).unwrap(),
            serde_json::to_vec(&legacy).unwrap(),
        );
        assert_eq!(
            self.computed_fingerprint().unwrap(),
            record_hash(&legacy).unwrap()
        );
    }

    pub fn encode(&self) -> Result<String, DataError> {
        self.verify_owner_integrity()?;
        serde_json::to_string(self)
            .map_err(|error| record_error(format!("factor backtest encode failed: {error}")))
    }

    pub fn decode(json: &str) -> Result<Self, DataError> {
        let record: Self = serde_json::from_str(json).map_err(|error| {
            let column = error.column().saturating_sub(1).min(json.len());
            let prefix = &json[..column];
            let nearest_key = prefix
                .rfind("\":")
                .and_then(|end| {
                    prefix[..end]
                        .rfind('"')
                        .map(|start| &prefix[start + 1..end])
                })
                .unwrap_or("<unknown>");
            record_error(format!(
                "factor backtest decode failed near field {nearest_key:?}: {error}"
            ))
        })?;
        record.verify_owner_integrity()?;
        Ok(record)
    }

    pub fn verify_owner_integrity(&self) -> Result<(), DataError> {
        let caliber = self.config.validate()?;
        let test_declaration_fingerprint = self.config.test_declaration_fingerprint()?;
        let stable_binding_valid = match (&self.stable_release_id, &self.stable_evaluation_id) {
            (None, None) => true,
            (Some(release), Some(evaluation)) => {
                alfars_contracts::domain_ids::expr::FactorReleaseId::parse(release.clone()).is_ok()
                    && alfars_contracts::domain_ids::expr::FactorEvaluationId::parse(
                        evaluation.clone(),
                    )
                    .is_ok()
            }
            _ => false,
        };
        let source_matches = match (&self.config.share_exchange, &self.result.share_exchange) {
            (None, None) => {
                self.format_version == 1
                    && self.semantics_version == "serial-signed-factor.v1"
                    && self.resource_plan.accounting_version == "factor-backtest-memory.v1"
            }
            (Some(source), Some(evidence)) => {
                u32::from(self.format_version) == source.schema_version() + 1
                    && self.semantics_version
                        == if source.schema_version() == 2 {
                            "serial-signed-factor-share-exchange.v2"
                        } else {
                            "serial-signed-factor-share-exchange.v1"
                        }
                    && self.resource_plan.accounting_version == "factor-backtest-memory.v2"
                    && source == &evidence.source
            }
            _ => false,
        };
        if !source_matches
            || self.semantics_version != self.result.semantics_version
            || !stable_binding_valid
            || !canonical_positive_factor_id(&self.factor_id)
            || self.factor_id != self.config.expected_factor_id
            || self.factor_key != self.config.expected_base_factor_key
            || self.market != self.config.expected_market
            || self.direction != self.config.expected_direction
            || self.test_declaration_fingerprint != test_declaration_fingerprint
            || self.return_caliber != caliber
            || self.dates != self.qcut_labels.dates
            || self.dates != self.long_short_weights.dates
            || self.dates != self.state.dates
            || self.dates != self.result.dates
            || self.instruments != self.qcut_labels.instruments
            || self.instruments != self.long_short_weights.instruments
            || self.instruments != self.state.instruments
            || self.instruments != self.result.instruments
            || to_executor_qcut_label_id(&self.qcut_labels.as_id())
                != self.weight_execution.provenance.qcut_label_ref
            || to_executor_qcut_label_id(&self.qcut_labels.as_id()) != self.result.qcut_label_ref
            || self.long_short_weights.subject != FactorWeightSubject::LongShort
            || self.long_short_weights.factor_fingerprint != self.factor_instance
            || self.long_short_weights.qcut_label_fingerprint
                != self.qcut_labels.payload_fingerprint
            || self.long_short_weights.payload_fingerprint
                != self.weight_execution.provenance.signed_panel_fingerprint
            || self.qcut_labels.factor_instance != self.factor_instance
            || self.qcut_labels.factor_value_version_seq != self.factor_version_seq
            || self.qcut_labels.factor_input_panel_version != self.factor_input_version
            || self.result.input_versions.signed_weights != self.weight_execution.provenance
            || self.result.input_versions.state_payload_fingerprint
                != self.state.payload_fingerprint
            || self.deterministic_fingerprint.is_empty()
        {
            return Err(record_error(
                "factor backtest record identity/shape mismatch",
            ));
        }
        self.qcut_labels
            .validate_integrity()
            .map_err(|error| record_error(format!("qcut owner integrity: {error:?}")))?;
        self.long_short_weights
            .validate_integrity()
            .map_err(|error| record_error(format!("weight owner integrity: {error:?}")))?;
        self.validate_weight_execution()?;
        self.state.validate_axes()?;
        self.result
            .validate_integrity()
            .map_err(|error| record_error(format!("serial result integrity: {error:?}")))?;
        let expected_measured = self
            .weight_execution
            .row_states
            .iter()
            .map(|state| *state == WeightRowState::Active)
            .collect::<Vec<_>>();
        let expected_exclusion = self
            .weight_execution
            .row_states
            .iter()
            .map(|state| match state {
                WeightRowState::Active => None,
                WeightRowState::NoExecution(reason) => Some(*reason),
            })
            .collect::<Vec<_>>();
        if self.result.measurement.measured != expected_measured
            || self.result.measurement.exclusion != expected_exclusion
        {
            return Err(record_error(
                "factor backtest measurement/weight-row-state join mismatch",
            ));
        }
        for version in [
            &self.result.input_versions.close,
            &self.result.input_versions.execution_price,
            &self.result.input_versions.sizing_price,
            &self.result.input_versions.raw_amount,
        ] {
            if version.dates != self.dates || version.instruments != self.instruments {
                return Err(record_error(
                    "factor backtest result input-version axes mismatch",
                ));
            }
        }
        if self.result.input_versions.close.calendar != self.result.annualization.calendar {
            return Err(record_error(
                "factor backtest annualization/close calendar join mismatch",
            ));
        }
        self.resource_plan
            .validate(self.dates.len(), self.instruments.len())?;
        if self.config.max_task_allocation_bytes != self.resource_plan.max_task_allocation_bytes {
            return Err(record_error("factor backtest full task-cap join mismatch"));
        }
        let serial_budget = self
            .resource_plan
            .allocations
            .iter()
            .find(|row| row.stage == FactorAllocationStage::SerialMatrix)
            .ok_or_else(|| record_error("factor backtest SerialMatrix budget row missing"))?;
        if self.result.max_task_allocation_bytes != serial_budget.allocation_budget_bytes {
            return Err(record_error(
                "factor backtest serial result/sub-budget join mismatch",
            ));
        }
        if self.config.bins != self.qcut_labels.rule.bins
            || self.config.expected_direction != self.qcut_labels.direction
            || to_executor_formation_policy(self.config.formation_policy)
                != self.weight_execution.provenance.formation_policy
            || self.config.lag != FactorLag::OneSession
            || self.result.caliber != self.return_caliber
            || self.result.participation_caliber
                != ParticipationCaliber::ResearchAdjustedNotionalOverRawCnyAmount
            || self.result.participation.iter().any(|frame| {
                frame.capacity_booksize.to_bits() != self.config.capacity_booksize.to_bits()
                    || frame.cap.to_bits() != self.config.participation_cap.to_bits()
                    || frame.caliber != self.result.participation_caliber
            })
        {
            return Err(record_error(
                "factor backtest config/result financial declaration mismatch",
            ));
        }
        let execution_fingerprint = factor_execution_declaration_fingerprint(
            self.config.cost_profile,
            &self.config.order_execution_model,
            &self.config.trading_constraints,
            &self.config.schedule,
            &self.config.exposure,
            self.config.capacity_booksize,
            self.config.participation_cap,
        )
        .map_err(|error| record_error(format!("execution declaration: {error:?}")))?;
        if execution_fingerprint != self.result.execution_declaration_fingerprint {
            return Err(record_error(
                "factor backtest execution-declaration fingerprint mismatch",
            ));
        }
        self.validate_chronology()?;
        if self.computed_fingerprint()? != self.deterministic_fingerprint {
            return Err(record_error("factor backtest record fingerprint mismatch"));
        }
        Ok(())
    }

    fn validate_weight_execution(&self) -> Result<(), DataError> {
        let execution = &self.weight_execution;
        let provenance = &execution.provenance;
        let row_state_fingerprint = record_hash(&execution.row_states)?;
        let axes_fingerprint = record_hash(&(
            self.long_short_weights.dates.as_slice(),
            self.long_short_weights.instruments.as_slice(),
        ))?;
        let weight_fingerprint = record_hash(&self.long_short_weights.weights)?;
        let provenance_fingerprint = record_hash(&(
            provenance.factor_instance.as_str(),
            provenance.factor_value_version_seq,
            provenance.factor_value_panel_fingerprint.as_str(),
            &provenance.factor_input_panel_version,
            provenance.direction,
            &provenance.qcut_label_ref,
            provenance.signed_panel_fingerprint.as_str(),
            provenance.lag,
            provenance.formation_policy,
            provenance.row_state_fingerprint.as_str(),
            provenance.execution_weight_axes_fingerprint.as_str(),
            provenance.execution_weight_payload_fingerprint.as_str(),
            provenance.weight_rule_version.as_str(),
        ))?;
        let payload_fingerprint = record_hash(&(
            execution.schema_version.as_str(),
            provenance,
            &execution.row_states,
        ))?;
        if execution.schema_version != "factor-weight-execution.v1"
            || execution.row_states.len() != self.dates.len()
            || provenance.factor_instance != self.factor_instance
            || provenance.factor_value_version_seq != self.factor_version_seq
            || provenance.factor_value_panel_fingerprint
                != self.qcut_labels.factor_value_panel_fingerprint
            || provenance.factor_input_panel_version != self.factor_input_version
            || provenance.direction != self.direction
            || provenance.qcut_label_ref != to_executor_qcut_label_id(&self.qcut_labels.as_id())
            || provenance.lag != FactorLag::OneSession
            || row_state_fingerprint != provenance.row_state_fingerprint
            || axes_fingerprint != provenance.execution_weight_axes_fingerprint
            || weight_fingerprint != provenance.execution_weight_payload_fingerprint
            || provenance_fingerprint != provenance.payload_fingerprint
            || payload_fingerprint != execution.payload_fingerprint
        {
            return Err(record_error("signed-factor weight integrity mismatch"));
        }
        Ok(())
    }

    fn validate_chronology(&self) -> Result<(), DataError> {
        let realized = ChronologicalEvaluationPlan {
            folds: self
                .evaluation
                .folds
                .iter()
                .map(|fold| ChronologicalFold {
                    train: fold.train.factor_range.clone(),
                    validation: fold.validation.factor_range.clone(),
                })
                .collect(),
            final_holdout: self.evaluation.final_holdout.factor_range.clone(),
        };
        let mut ranges = self
            .evaluation
            .folds
            .iter()
            .flat_map(|fold| [&fold.train, &fold.validation])
            .collect::<Vec<_>>();
        ranges.push(&self.evaluation.final_holdout);
        if realized != self.config.evaluation_plan
            || !realized.is_ordered()
            || !self.evaluation.within_run_non_overlap
        {
            return Err(record_error(
                "factor chronology is unordered or differs from its declaration",
            ));
        }
        for range in &ranges {
            let first = self
                .dates
                .iter()
                .position(|date| *date == range.factor_range.start)
                .ok_or_else(|| record_error("chronology factor start is off-axis"))?;
            let last = self
                .dates
                .iter()
                .position(|date| *date == range.factor_range.end)
                .ok_or_else(|| record_error("chronology factor end is off-axis"))?;
            if range.first_series_index != first
                || range.last_series_index != last
                || range.last_series_index >= self.dates.len()
                || range.economic_range.start != self.dates[range.first_series_index]
                || range.economic_range.end != self.dates[range.last_series_index]
            {
                return Err(record_error("chronology coordinate mapping mismatch"));
            }
            let date_range = DateRange::new(
                Date::from_days(range.economic_range.start.days() as u32),
                Date::from_days(range.economic_range.end.days() as u32),
            )
            .ok_or_else(|| record_error("chronology economic range invalid"))?;
            let regenerated = summarize_additive_range(&self.result, date_range)
                .map_err(|error| record_error(format!("chronology summary: {error:?}")))?;
            if regenerated != range.economic {
                return Err(record_error("chronology economic summary mismatch"));
            }
        }
        Ok(())
    }
}

impl alfars_diag::legacy::factor_evidence::BacktestEvidence for FactorBacktestRecord {
    fn verify_owner_integrity(&self) -> Result<(), alfars_diag::DiagError> {
        FactorBacktestRecord::verify_owner_integrity(self)
            .map_err(|_| alfars_diag::DiagError::InvalidInput)
    }

    fn factor_id(&self) -> alfars_contracts::domain_ids::expr::FactorId {
        let value = self
            .factor_id
            .parse::<u64>()
            .ok()
            .and_then(alfars_contracts::domain_ids::expr::FactorId::from_persisted);
        value.expect("validated FactorBacktestRecord has canonical nonzero factor_id")
    }

    fn factor_key(&self) -> &str {
        &self.factor_key
    }

    fn factor_instance(&self) -> &str {
        &self.factor_instance
    }

    fn expression(&self) -> &str {
        &self.expression
    }

    fn direction(&self) -> FactorDirection {
        self.direction
    }

    fn market(&self) -> &str {
        &self.market
    }

    fn universe(&self) -> &str {
        &self.universe
    }

    fn test_declaration_fingerprint(&self) -> &str {
        &self.test_declaration_fingerprint
    }

    fn backtest_fingerprint(&self) -> &str {
        &self.deterministic_fingerprint
    }

    fn long_short_weight_fingerprint(&self) -> &str {
        &self.long_short_weights.payload_fingerprint
    }

    fn qcut_labels(&self) -> alfars_diag::legacy::factor_evidence::QcutLabelsView<'_> {
        alfars_diag::legacy::factor_evidence::QcutLabelsView {
            dates: &self.qcut_labels.dates,
            instruments: &self.qcut_labels.instruments,
            labels: &self.qcut_labels.labels,
            bins: self.qcut_labels.rule.bins,
            payload_fingerprint: &self.qcut_labels.payload_fingerprint,
        }
    }

    fn state(&self) -> &alfars_data::legacy::research::DailyTradableState {
        &self.state
    }

    fn result(&self) -> &SerialFactorResult {
        &self.result
    }

    fn chronology(&self) -> alfars_diag::legacy::factor_evidence::ChronologyEvidence<'_> {
        fn range(
            value: &RangeEvidence,
        ) -> alfars_diag::legacy::factor_evidence::ChronologyRange<'_> {
            alfars_diag::legacy::factor_evidence::ChronologyRange {
                factor_start: value.factor_range.start,
                factor_end: value.factor_range.end,
                economic_start: value.economic_range.start,
                economic_end: value.economic_range.end,
                first_series_index: value.first_series_index,
                last_series_index: value.last_series_index,
                performance: &value.economic,
            }
        }
        alfars_diag::legacy::factor_evidence::ChronologyEvidence {
            folds: self
                .evaluation
                .folds
                .iter()
                .map(
                    |fold| alfars_diag::legacy::factor_evidence::ChronologyFold {
                        train: range(&fold.train),
                        validation: range(&fold.validation),
                    },
                )
                .collect(),
            final_holdout: range(&self.evaluation.final_holdout),
            within_run_non_overlap: self.evaluation.within_run_non_overlap,
        }
    }
}

impl NamedDataVersion {
    fn from_version(version: &DataVersion, registry: &DatasetRegistry) -> Result<Self, DataError> {
        let metadata = registry.panel_metadata(&version.dataset)?;
        let mut predecessors = Vec::new();
        let mut cursor = version.supersedes.as_deref();
        while let Some(predecessor) = cursor {
            if predecessor.dataset != version.dataset {
                return Err(record_error(
                    "DataVersion predecessor chain crosses dataset identity",
                ));
            }
            predecessors.push(NamedDataRevision {
                schema_major: predecessor.schema.major,
                schema_minor: predecessor.schema.minor,
                fingerprint: predecessor.fingerprint.clone(),
                created_at_micros: predecessor.created_at.micros(),
            });
            cursor = predecessor.supersedes.as_deref();
        }
        Ok(Self {
            dataset: metadata.name.to_string(),
            schema_major: version.schema.major,
            schema_minor: version.schema.minor,
            fingerprint: version.fingerprint.clone(),
            created_at_micros: version.created_at.micros(),
            predecessors,
        })
    }

    fn try_into_version(&self, registry: &DatasetRegistry) -> Result<DataVersion, DataError> {
        if self.dataset.is_empty() || self.fingerprint.is_empty() {
            return Err(record_error(
                "named data version requires non-empty dataset and fingerprint",
            ));
        }
        let dataset = registry.resolve(&self.dataset)?;
        let mut newer_created_at = self.created_at_micros;
        for predecessor in &self.predecessors {
            if predecessor.fingerprint.is_empty() {
                return Err(record_error(
                    "named data predecessor fingerprint must be non-empty",
                ));
            }
            if predecessor.created_at_micros > newer_created_at {
                return Err(record_error(
                    "named data predecessors must run from immediate predecessor to oldest",
                ));
            }
            newer_created_at = predecessor.created_at_micros;
        }

        let mut supersedes = None;
        for predecessor in self.predecessors.iter().rev() {
            supersedes = Some(Box::new(DataVersion {
                dataset,
                schema: SchemaVersion {
                    major: predecessor.schema_major,
                    minor: predecessor.schema_minor,
                },
                fingerprint: predecessor.fingerprint.clone(),
                created_at: Timestamp::from_micros(predecessor.created_at_micros),
                supersedes,
            }));
        }
        Ok(DataVersion {
            dataset,
            schema: SchemaVersion {
                major: self.schema_major,
                minor: self.schema_minor,
            },
            fingerprint: self.fingerprint.clone(),
            created_at: Timestamp::from_micros(self.created_at_micros),
            supersedes,
        })
    }
}

impl StableCalendarLineage {
    fn from_lineage(lineage: &PanelCalendarLineage) -> Self {
        Self {
            source: lineage.source().to_string(),
            market: lineage.market().to_string(),
            kind: match lineage.kind() {
                CalendarKind::Trading => "trading",
                CalendarKind::Publication => "publication",
                CalendarKind::ConnectChannel => "connect_channel",
            }
            .to_string(),
            version: match lineage.version() {
                CalendarVersion::Official => "official",
                CalendarVersion::Forecast => "forecast",
            }
            .to_string(),
            published_at_micros: lineage.published_at().micros(),
            rule_schema: lineage.rule_schema().to_string(),
            content_fingerprint: lineage.content_fingerprint().to_string(),
        }
    }

    fn try_into_lineage(&self) -> Result<PanelCalendarLineage, DataError> {
        if self.source.is_empty()
            || self.market.is_empty()
            || self.rule_schema.is_empty()
            || self.content_fingerprint.is_empty()
        {
            return Err(record_error(
                "panel calendar lineage fields must be non-empty",
            ));
        }
        if self.kind != "trading" {
            return Err(record_error("panel calendar lineage kind must be trading"));
        }
        let version = match self.version.as_str() {
            "official" => CalendarVersion::Official,
            "forecast" => CalendarVersion::Forecast,
            other => {
                return Err(record_error(format!(
                    "unsupported panel calendar version {other:?}",
                )));
            }
        };
        Ok(PanelCalendarLineage {
            source: self.source.clone(),
            market: self.market.clone(),
            kind: CalendarKind::Trading,
            version,
            published_at: Timestamp::from_micros(self.published_at_micros),
            rule_schema: self.rule_schema.clone(),
            content_fingerprint: self.content_fingerprint.clone(),
        })
    }
}

impl StablePriceBasis {
    fn from_basis(basis: PanelPriceBasis) -> Self {
        match basis {
            PanelPriceBasis::Raw => Self::Raw,
            PanelPriceBasis::BackwardAdjusted {
                anchor: AdjustmentAnchor::FirstValid,
            } => Self::BackwardAdjusted {
                anchor: "first_valid".to_string(),
            },
            PanelPriceBasis::BackwardAdjusted {
                anchor: AdjustmentAnchor::Cumulative,
            } => Self::BackwardAdjusted {
                anchor: "cumulative".to_string(),
            },
        }
    }

    fn try_into_basis(&self) -> Result<PanelPriceBasis, DataError> {
        match self {
            Self::Raw => Ok(PanelPriceBasis::Raw),
            Self::BackwardAdjusted { anchor } if anchor == "first_valid" => {
                Ok(PanelPriceBasis::BackwardAdjusted {
                    anchor: AdjustmentAnchor::FirstValid,
                })
            }
            Self::BackwardAdjusted { anchor } if anchor == "cumulative" => {
                Ok(PanelPriceBasis::BackwardAdjusted {
                    anchor: AdjustmentAnchor::Cumulative,
                })
            }
            Self::BackwardAdjusted { anchor } => Err(record_error(format!(
                "unsupported backward-adjustment anchor {anchor:?}",
            ))),
        }
    }
}

impl StablePanelVersion {
    fn validate_code_history(&self) -> Result<(), DataError> {
        match (&self.security_code_history, self.schema_version.as_str()) {
            (None, "panel-version.v1") => Ok(()),
            (Some(context), "panel-version.v2") => {
                context.validate()?;
                if context.source_name() != self.calendar.source
                    || context.run_cutoff_micros() != self.as_of_micros
                {
                    return Err(record_error(
                        "panel version code-history context/source/cutoff mismatch",
                    ));
                }
                Ok(())
            }
            _ => Err(record_error(
                "panel version schema/code-history context mismatch",
            )),
        }
    }

    pub fn from_version(
        version: &PanelVersion,
        registry: &DatasetRegistry,
    ) -> Result<Self, DataError> {
        let mut inputs = version
            .inputs()
            .iter()
            .map(|input| {
                Ok(NamedPanelInputLineage {
                    instrument: input.instrument().as_u64(),
                    fields: input
                        .fields()
                        .iter()
                        .map(|field| field.as_str().to_string())
                        .collect(),
                    version: NamedDataVersion::from_version(input.version(), registry)?,
                })
            })
            .collect::<Result<Vec<_>, DataError>>()?;
        inputs.sort_by(|left, right| {
            (
                left.instrument,
                left.version.dataset.as_str(),
                left.fields.as_slice(),
                left.version.schema_major,
                left.version.schema_minor,
                left.version.fingerprint.as_str(),
                left.version.created_at_micros,
            )
                .cmp(&(
                    right.instrument,
                    right.version.dataset.as_str(),
                    right.fields.as_slice(),
                    right.version.schema_major,
                    right.version.schema_minor,
                    right.version.fingerprint.as_str(),
                    right.version.created_at_micros,
                ))
        });
        let universe = match version.universe() {
            None => None,
            Some(PoolSnapshotVersion::Published(input)) => Some(StableUniverseVersion::Published {
                version: NamedDataVersion::from_version(input, registry)?,
            }),
            Some(PoolSnapshotVersion::ExplicitContract { fingerprint }) => {
                Some(StableUniverseVersion::ExplicitContract {
                    fingerprint: fingerprint.clone(),
                })
            }
        };
        Ok(Self {
            schema_version: if version.security_code_history().is_some() {
                "panel-version.v2"
            } else {
                "panel-version.v1"
            }
            .into(),
            fields: version
                .fields()
                .iter()
                .map(|field| field.as_str().to_string())
                .collect(),
            inputs,
            as_of_micros: version.as_of().micros(),
            calendar: StableCalendarLineage::from_lineage(version.calendar()),
            universe,
            price_basis: StablePriceBasis::from_basis(version.price_basis()),
            security_code_history: version.security_code_history().cloned(),
            fingerprint: version.fingerprint().to_string(),
        })
    }

    pub fn try_into_version(
        &self,
        panel: &PanelWire,
        registry: &DatasetRegistry,
    ) -> Result<PanelVersion, DataError> {
        self.try_into_version_inner(panel, registry, true)
    }

    pub fn try_into_version_for_axes(
        &self,
        panel: &PanelWire,
        registry: &DatasetRegistry,
    ) -> Result<PanelVersion, DataError> {
        self.try_into_version_inner(panel, registry, false)
    }

    fn try_into_version_inner(
        &self,
        panel: &PanelWire,
        registry: &DatasetRegistry,
        require_matching_channels: bool,
    ) -> Result<PanelVersion, DataError> {
        self.validate_code_history()?;
        if self.fingerprint.is_empty() {
            return Err(record_error("panel version fingerprint must be non-empty"));
        }
        if !self
            .fields
            .windows(2)
            .all(|pair| pair[0].as_str() < pair[1].as_str())
        {
            return Err(record_error(
                "panel version fields must be strictly sorted and unique",
            ));
        }
        if self.inputs.is_empty()
            || !self.inputs.windows(2).all(|pair| {
                (
                    pair[0].instrument,
                    pair[0].version.dataset.as_str(),
                    pair[0].fields.as_slice(),
                    pair[0].version.schema_major,
                    pair[0].version.schema_minor,
                    pair[0].version.fingerprint.as_str(),
                    pair[0].version.created_at_micros,
                ) < (
                    pair[1].instrument,
                    pair[1].version.dataset.as_str(),
                    pair[1].fields.as_slice(),
                    pair[1].version.schema_major,
                    pair[1].version.schema_minor,
                    pair[1].version.fingerprint.as_str(),
                    pair[1].version.created_at_micros,
                )
            })
        {
            return Err(record_error(
                "panel version inputs must be strictly sorted and unique",
            ));
        }
        let fields: Vec<FieldName> = self
            .fields
            .iter()
            .map(|field| FieldName::new(field.clone()))
            .collect();
        let inputs = self
            .inputs
            .iter()
            .map(|input| {
                let fields = input
                    .fields
                    .iter()
                    .map(|field| FieldName::new(field.clone()))
                    .collect();
                Ok(PanelInputLineage::new(
                    InstrumentId::new(input.instrument),
                    fields,
                    input.version.try_into_version(registry)?,
                ))
            })
            .collect::<Result<Vec<_>, DataError>>()?;
        let universe = match &self.universe {
            None => None,
            Some(StableUniverseVersion::Published { version }) => Some(
                PoolSnapshotVersion::Published(version.try_into_version(registry)?),
            ),
            Some(StableUniverseVersion::ExplicitContract { fingerprint })
                if !fingerprint.is_empty() =>
            {
                Some(PoolSnapshotVersion::ExplicitContract {
                    fingerprint: fingerprint.clone(),
                })
            }
            Some(StableUniverseVersion::ExplicitContract { .. }) => {
                return Err(record_error(
                    "explicit pool contract fingerprint must be non-empty",
                ));
            }
        };
        if require_matching_channels && fields.len() != panel.channel_count {
            return Err(record_error("panel version fields/channel mismatch"));
        }
        let version = PanelVersion::try_new_for_axes_with_code_history(
            registry,
            fields,
            inputs,
            Timestamp::from_micros(self.as_of_micros),
            self.calendar.try_into_lineage()?,
            universe,
            self.price_basis.try_into_basis()?,
            &panel.dates,
            &panel.instruments,
            self.security_code_history.clone(),
        )?;
        if version.fingerprint() != self.fingerprint {
            return Err(record_error(format!(
                "panel version fingerprint mismatch: declared {}, recomputed {}",
                self.fingerprint,
                version.fingerprint()
            )));
        }
        // Retain the existing complete wire validation, after custody checks.
        panel.clone().try_into_core()?;
        Ok(version)
    }
}
/// Tag -> factor index store (lab-owned; tags are a lab concept, not part of
/// FactorContract). Screen queries filter `FactorRegistry::list()` by these.
#[derive(Debug, Clone, Default)]
pub struct FactorTagStore {
    tags: HashMap<u64, Vec<String>>,
}

impl FactorTagStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, id: u64, tags: Vec<String>) {
        self.tags.insert(id, tags);
    }

    /// All required tags must be present (subset semantics; no tag match is
    /// only reachable via the explicit empty-required screen).
    pub fn matches(&self, id: u64, required: &[String]) -> bool {
        required
            .iter()
            .all(|t| self.tags.get(&id).map(|v| v.contains(t)).unwrap_or(false))
    }
}

/// Screen query result (lib-surface `FactorSet` projection; artifact
/// `factorset:<json>`).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct FactorSet {
    pub factor_ids: Vec<u64>,
    pub tags: Vec<String>,
    pub at: u64,
}

impl FactorSet {
    pub fn screen(
        registry: &FactorRegistry,
        tags: &FactorTagStore,
        required: &[String],
        at: u64,
    ) -> Self {
        let factor_ids = registry
            .list()
            .into_iter()
            .filter(|f| tags.matches(f.as_u64(), required))
            .map(|f| f.as_u64())
            .collect();
        Self {
            factor_ids,
            tags: required.to_vec(),
            at,
        }
    }
}

/// Strategy declaration record (SynthesizeConfig -> StratRun ->
/// result(Strat)); declaration only — fitting/combine run at T4/T5.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct LegacyStratRecord {
    pub fingerprint: String,
    pub release_ids: Vec<alfars_contracts::domain_ids::expr::FactorReleaseId>,
    pub method: SynthesisMethod,
    pub mapping: SignalMapping,
    pub sampling: SamplingSemantics,
    pub missing: MissingHandling,
    pub at: u64,
}

/// Book artifact record (cr-042): fingerprint + weights/dates/assets summary
/// for the lab result chain.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct BookRecord {
    pub fingerprint: String,
    pub rebalance_dates: Vec<u64>,
    pub assets: Vec<u64>,
    pub source: String,
    pub weights_artifact: String,
    pub format_version: String,
}

/// Portfolio assembly record (cr-042 A-09): single-book identity — the
/// portfolio references the book fingerprint plus a snapshot hash; no
/// numeric copy.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PortfolioRecord {
    pub book_fingerprint: String,
    pub snapshot_hash: String,
    pub format_version: String,
    pub at: u64,
}

/// DataSync station artifact record (cr-057beta §B/§F): the sync receipt
/// surface — dataset + published version identity + quality-mark rules,
/// mirroring the `sync:<receipt json>` artifact the station emits
/// (scheduler `run_data_sync`).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SyncReport {
    pub dataset: String,
    pub fingerprint: String,
    pub schema: String,
    pub created_at_micros: u64,
    pub supersedes: Option<String>,
    pub marks: Vec<String>,
}

/// T3 declared defaults for sampling/missing (cr-042): FixedPointLatest +
/// {Carry on not-tradable, Flat on missing/zero}. Execution semantics land
/// with T4 BookRun / T5 executor; declaration is explicit here so the record
/// is audit-visible rather than hidden defaults.
pub fn default_sampling() -> SamplingSemantics {
    SamplingSemantics::FixedPointLatest
}

pub fn default_missing() -> MissingHandling {
    MissingHandling::new(
        MissingAction::Carry,
        MissingAction::Flat,
        MissingAction::Flat,
    )
}

#[allow(dead_code)]
fn _shape_reference() -> Option<MappingShape> {
    None
}

/// Validated FactorRun artifact. Values and input identity are carried by the
/// only supported panel.v1 + panel-version.v1 bundle.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorValueProvenance {
    pub revision: FactorRevisionChain,
    pub quality_marks: Vec<alfars_data::QualityMark>,
    pub deterministic_fingerprint: String,
}

impl FactorValueProvenance {
    fn from_value(value: &FactorValue) -> Result<Self, DataError> {
        let revision = FactorRevisionChain::from_version(&value.version)
            .map_err(|error| record_error(format!("factor revision chain invalid: {error:?}")))?;
        let quality_marks = value.marks.clone();
        let deterministic_fingerprint = record_hash(&(&revision, &quality_marks))?;
        Ok(Self {
            revision,
            quality_marks,
            deterministic_fingerprint,
        })
    }

    pub fn validate(&self) -> Result<(), DataError> {
        self.revision
            .validate()
            .map_err(|error| record_error(format!("factor revision chain invalid: {error:?}")))?;
        if record_hash(&(&self.revision, &self.quality_marks))? != self.deterministic_fingerprint {
            return Err(record_error("factor value provenance fingerprint mismatch"));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorValueRecord {
    format_version: u16,
    id: u64,
    market: String,
    panel: PanelWire,
    input_version: StablePanelVersion,
    stable_input_version: alfars_data::legacy::research::StablePanelVersion,
    version_seq: usize,
    provenance: FactorValueProvenance,
    direction: String,
    expression: String,
    normalization: String,
    lag_sessions: u8,
    raw_factor_fingerprint: String,
    /// Stable release/evaluation binding present for warehouse-eligible runs.
    /// Legacy Phase One runs remain readable but cannot enter the warehouse.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    stable_release_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    stable_evaluation_id: Option<String>,
    /// cr-064 (I-46): the participation-mask fingerprint (absent = no
    /// mask; participates in the deterministic fingerprint payload).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    mask_fingerprint: Option<String>,
    deterministic_fingerprint: String,
}

impl FactorValueRecord {
    /// cr-066: read-back of the participation-mask fingerprint (None = the
    /// run carried no mask).
    pub fn mask_fingerprint(&self) -> Option<String> {
        self.mask_fingerprint.clone()
    }

    /// cr-068 (E-1): the factor panel wire, exposed for the MatrixScreen
    /// weight bundle — the scheduler overlays this panel's participation
    /// mask (the NotInUniverse cells of its missing plane) onto the market
    /// panel, reusing the FactorRun materialization instead of recomputing
    /// a universe mask.
    pub fn panel_wire(&self) -> &PanelWire {
        &self.panel
    }

    /// Conservative heap memory estimate for a live `FactorValueRecord`
    /// (cell planes + axes + input lineage), used for cumulative budget
    /// admission across buffered `eval_many` results (F4).
    pub fn estimated_heap_bytes(&self) -> u64 {
        let cells = self.panel.values.capacity().max(self.panel.values.len()) as u64;
        let cell_bytes = cells.saturating_mul(
            (std::mem::size_of::<Option<f64>>()
                + std::mem::size_of::<Option<alfars_contracts::market::missing::MissingReason>>())
                as u64,
        );
        let axes_bytes = (self.panel.dates.capacity() as u64)
            .saturating_mul(std::mem::size_of::<TradingDate>() as u64)
            .saturating_add(
                (self.panel.instruments.capacity() as u64)
                    .saturating_mul(std::mem::size_of::<InstrumentId>() as u64),
            );
        // Each NamedPanelInputLineage entry carries dataset/fingerprint/fields strings (~512 B)
        // in both `input_version` and `stable_input_version`.
        let lineage_entries =
            (self.input_version.inputs.len() + self.stable_input_version.inputs.len()) as u64;
        let lineage_bytes = lineage_entries.saturating_mul(512);
        cell_bytes
            .saturating_add(axes_bytes)
            .saturating_add(lineage_bytes)
    }

    /// Clone metadata & axes for disk-cache header serialization without cloning
    /// the dense `values` / `missing` cell planes.
    pub fn clone_metadata_without_cells(&self) -> Self {
        let mut meta = Self {
            format_version: self.format_version,
            id: self.id,
            market: self.market.clone(),
            panel: PanelWire {
                schema_version: self.panel.schema_version.clone(),
                layout: self.panel.layout.clone(),
                channel_count: self.panel.channel_count,
                dates: self.panel.dates.clone(),
                instruments: self.panel.instruments.clone(),
                values: Vec::new(),
                missing: Vec::new(),
            },
            input_version: self.input_version.clone(),
            stable_input_version: self.stable_input_version.clone(),
            version_seq: self.version_seq,
            provenance: self.provenance.clone(),
            direction: self.direction.clone(),
            expression: self.expression.clone(),
            normalization: self.normalization.clone(),
            lag_sessions: self.lag_sessions,
            raw_factor_fingerprint: self.raw_factor_fingerprint.clone(),
            stable_release_id: self.stable_release_id.clone(),
            stable_evaluation_id: self.stable_evaluation_id.clone(),
            mask_fingerprint: self.mask_fingerprint.clone(),
            deterministic_fingerprint: self.deterministic_fingerprint.clone(),
        };
        meta.panel.values.shrink_to_fit();
        meta.panel.missing.shrink_to_fit();
        meta
    }

    /// Reattach decoded cell planes to a cache-loaded metadata record and verify
    /// structural invariants before returning.
    pub fn attach_cached_cells(
        mut self,
        values: Vec<Option<f64>>,
        missing: Vec<Option<alfars_contracts::market::missing::MissingReason>>,
    ) -> Result<Self, DataError> {
        let expected_cells = self
            .panel
            .dates
            .len()
            .checked_mul(self.panel.instruments.len())
            .ok_or_else(|| record_error("cached factor panel axis overflow"))?;
        if self.panel.channel_count != 1 {
            return Err(record_error(format!(
                "cached factor panel requires 1 channel, got {}",
                self.panel.channel_count
            )));
        }
        if values.len() != expected_cells || missing.len() != expected_cells {
            return Err(record_error(format!(
                "cached factor panel cell count mismatch: values={}, missing={}, expected={expected_cells}",
                values.len(),
                missing.len()
            )));
        }
        let format_ok = match (self.format_version, self.lag_sessions) {
            (2, 1) => self.stable_input_version.frequency_code == "1d",
            (3, 0) => self.stable_input_version.frequency_code == "1q",
            _ => false,
        };
        if !format_ok
            || self.raw_factor_fingerprint.is_empty()
            || self.deterministic_fingerprint.is_empty()
        {
            return Err(record_error(
                "cached factor record failed format/fingerprint structural validation",
            ));
        }
        self.panel.values = values;
        self.panel.missing = missing;
        Ok(self)
    }

    fn compute_deterministic_fingerprint(&self) -> Result<String, DataError> {
        let panel_digest = fast_panel_wire_digest(&self.panel);
        record_hash(&(
            ("fvr.v2", self.format_version),
            self.id,
            self.market.as_str(),
            panel_digest.as_str(),
            &self.input_version,
            &self.stable_input_version,
            self.version_seq,
            &self.provenance,
            self.direction.as_str(),
            self.expression.as_str(),
            self.normalization.as_str(),
            self.lag_sessions,
            self.raw_factor_fingerprint.as_str(),
            &self.stable_release_id,
            &self.stable_evaluation_id,
            &self.mask_fingerprint,
        ))
    }

    fn compute_legacy_json_fingerprint(&self) -> Result<String, DataError> {
        record_hash(&(
            self.format_version,
            self.id,
            self.market.as_str(),
            &self.panel,
            &self.input_version,
            &self.stable_input_version,
            self.version_seq,
            &self.provenance,
            self.direction.as_str(),
            self.expression.as_str(),
            self.normalization.as_str(),
            self.lag_sessions,
            self.raw_factor_fingerprint.as_str(),
            &self.stable_release_id,
            &self.stable_evaluation_id,
            &self.mask_fingerprint,
        ))
    }

    /// Build a post-processed research copy of this `FactorValueRecord` with
    /// identical `(dates, instruments, lag_sessions)` and preserved `NotInUniverse`
    /// participation mask, recomputing `deterministic_fingerprint`.
    pub fn with_postprocessed_panel(
        &self,
        values: Vec<Option<f64>>,
        missing: Vec<Option<alfars_contracts::market::missing::MissingReason>>,
        normalization: String,
    ) -> Result<Self, DataError> {
        let cells = self.panel.values.len();
        if values.len() != cells || missing.len() != cells {
            return Err(record_error(
                "postprocessed factor panel length does not match source factor",
            ));
        }
        let mut record = self.clone();
        record.panel.values = values;
        record.panel.missing = missing;
        record.normalization = if record.normalization.is_empty() || record.normalization == "none"
        {
            normalization
        } else {
            format!("{} -> {normalization}", record.normalization)
        };
        record.stable_release_id = None;
        record.stable_evaluation_id = None;
        record.deterministic_fingerprint = record.compute_deterministic_fingerprint()?;
        Ok(record)
    }

    pub fn from_value(
        value: &FactorValue,
        stable_input_version: alfars_data::legacy::research::StablePanelVersion,
        registry: &DatasetRegistry,
        direction: String,
        expression: String,
        normalization: String,
        stable_binding: Option<(
            &alfars_contracts::domain_ids::expr::FactorReleaseId,
            &alfars_contracts::domain_ids::expr::FactorEvaluationId,
        )>,
    ) -> Result<Self, DataError> {
        // CR-201 §3.5: the "one Expr-owned lag" is a *session* lag. On the Q1
        // report-period axis one row is a quarter, so a Q1 record keeps the
        // raw panel (format 3, lag 0) instead of shifting a quarter and
        // blanking the last row. D1 stays format 2 / lag 1 byte-for-byte,
        // constructed in a single pass directly from `PanelCore` without
        // allocating an intermediate unlagged `PanelWire`.
        let (panel, format_version, lag_sessions) = match value.input_version().frequency() {
            Frequency::D1 => (lag_panel_core_to_wire(value.panel())?, 2, 1),
            Frequency::Q1 => (value.panel().to_wire(), 3, 0),
            other => {
                return Err(record_error(format!(
                    "FactorRun record does not support {other:?} panels"
                )));
            }
        };
        let input_version = StablePanelVersion::from_version(value.input_version(), registry)?;
        input_version.try_into_version_for_axes(&panel, registry)?;
        stable_input_version
            .validate_code_history()
            .map_err(|error| {
                record_error(format!(
                    "stable input-version code-history context: {error}"
                ))
            })?;
        if stable_input_version.security_code_history.as_ref()
            != value.input_version().security_code_history()
            || stable_input_version.fingerprint != value.input_version().fingerprint()
            || stable_input_version.dates != value.dates()
            || stable_input_version.instruments != value.instruments()
            || stable_input_version.market != value.market
            || stable_input_version.frequency_code
                != alfars_data::catalog_frequency_label(value.input_version().frequency())
        {
            return Err(record_error(
                "stable input-version wire does not match FactorValue",
            ));
        }
        let raw_factor_fingerprint = value.instance_fingerprint().to_string();
        let provenance = FactorValueProvenance::from_value(value)?;
        let mut record = Self {
            format_version,
            id: value.id.as_u64(),
            market: value.market.clone(),
            panel,
            input_version,
            stable_input_version,
            version_seq: value.version.seq,
            provenance,
            direction,
            expression,
            normalization,
            lag_sessions,
            raw_factor_fingerprint,
            stable_release_id: stable_binding.map(|(release, _)| release.as_str().to_string()),
            stable_evaluation_id: stable_binding
                .map(|(_, evaluation)| evaluation.as_str().to_string()),
            mask_fingerprint: value.mask_fingerprint(),
            deterministic_fingerprint: String::new(),
        };
        record.deterministic_fingerprint = record.compute_deterministic_fingerprint()?;
        Ok(record)
    }

    /// Construct a D1 `FactorValueRecord` from a caller-computed numeric matrix
    /// (e.g. iterative Black-Scholes implied volatility `CB-103`), strictly
    /// enforcing the `lag_sessions == 1` anti-lookahead contract.
    ///
    /// When `apply_lag == true` (default for raw `t`-aligned inputs), row `t`
    /// shifts to `t + 1` and row `0` becomes `UpstreamLag` (`None`).
    /// When `apply_lag == false` (`already_lagged == true`), row `0` MUST be
    /// all non-finite/NaN (fail-closed anti-lookahead guard).
    #[allow(clippy::too_many_arguments)]
    pub fn from_custom_matrix(
        dates: Vec<TradingDate>,
        instruments: Vec<InstrumentId>,
        raw_values: &[f64],
        name: String,
        direction: String,
        market: String,
        apply_lag: bool,
        as_of: Timestamp,
        calendar: &PanelCalendarLineage,
    ) -> Result<Self, DataError> {
        let n_dates = dates.len();
        let n_assets = instruments.len();
        if n_dates < 2 || n_assets == 0 {
            return Err(record_error(
                "from_custom_matrix requires >= 2 dates and >= 1 instrument",
            ));
        }
        let cells = n_dates
            .checked_mul(n_assets)
            .ok_or_else(|| record_error("from_custom_matrix shape overflow"))?;
        if raw_values.len() != cells {
            return Err(record_error(format!(
                "from_custom_matrix values length {} != dates({}) * instruments({})",
                raw_values.len(),
                n_dates,
                n_assets
            )));
        }
        if !matches!(direction.as_str(), "long" | "reverse") {
            return Err(record_error(format!(
                "from_custom_matrix direction must be \"long\"|\"reverse\" (got {direction:?})"
            )));
        }
        let sign = if direction == "reverse" { -1.0 } else { 1.0 };
        let mut values: Vec<Option<f64>> = vec![None; cells];
        let mut missing: Vec<Option<alfars_contracts::market::missing::MissingReason>> =
            vec![None; cells];
        if apply_lag {
            missing[..n_assets].fill(Some(
                alfars_contracts::market::missing::MissingReason::Missing,
            ));
            for t in 1..n_dates {
                let src_off = (t - 1) * n_assets;
                let dst_off = t * n_assets;
                for c in 0..n_assets {
                    let v = raw_values[src_off + c];
                    if v.is_finite() {
                        values[dst_off + c] = Some(sign * v);
                    } else {
                        missing[dst_off + c] =
                            Some(alfars_contracts::market::missing::MissingReason::Missing);
                    }
                }
            }
        } else {
            // Fail-closed guard: an already-lagged D1 factor must have row 0 empty.
            if raw_values[..n_assets].iter().any(|v| v.is_finite()) {
                return Err(record_error(
                    "from_custom_matrix with already_lagged=True requires row 0 to be all NaN \
                     (lag_sessions == 1 anti-lookahead guard)",
                ));
            }
            missing[..n_assets].fill(Some(
                alfars_contracts::market::missing::MissingReason::Missing,
            ));
            for idx in n_assets..cells {
                let v = raw_values[idx];
                if v.is_finite() {
                    values[idx] = Some(sign * v);
                } else {
                    missing[idx] = Some(alfars_contracts::market::missing::MissingReason::Missing);
                }
            }
        }
        let panel = PanelWire {
            schema_version: "panel.v1".to_string(),
            layout: "channel_date_instrument_row_major".to_string(),
            channel_count: 1,
            dates: dates.clone(),
            instruments: instruments.clone(),
            values,
            missing,
        };
        let panel_fp = record_hash(&(fast_panel_wire_digest(&panel), &name, as_of.micros()))?;
        let stable_cal = StableCalendarLineage::from_lineage(calendar);
        let input_version = StablePanelVersion {
            schema_version: "panel-version.v1".to_string(),
            fields: vec![name.clone()],
            inputs: Vec::new(),
            as_of_micros: as_of.micros(),
            calendar: stable_cal,
            universe: None,
            price_basis: StablePriceBasis::Raw,
            security_code_history: None,
            fingerprint: panel_fp.clone(),
        };
        let stable_input_version = alfars_data::legacy::research::StablePanelVersion {
            schema_version: "stable-panel-version.v1".to_string(),
            market: market.clone(),
            frequency_code: "1d".to_string(),
            fields: vec![name.clone()],
            dates,
            instruments,
            inputs: Vec::new(),
            as_of_micros: as_of.micros(),
            calendar: alfars_data::legacy::research::StableCalendarVersion {
                source_name: calendar.source().to_string(),
                market: calendar.market().to_string(),
                calendar_kind: match calendar.kind() {
                    CalendarKind::Trading => "trading",
                    CalendarKind::Publication => "publication",
                    CalendarKind::ConnectChannel => "connect_channel",
                }
                .to_string(),
                version_code: match calendar.version() {
                    CalendarVersion::Official => "official",
                    CalendarVersion::Forecast => "forecast",
                }
                .to_string(),
                published_at_micros: calendar.published_at().micros(),
                rule_schema: calendar.rule_schema().to_string(),
                content_fingerprint: calendar.content_fingerprint().to_string(),
            },
            universe: None,
            participation_fingerprint: None,
            price_basis: alfars_data::legacy::research::StablePriceBasis::Raw,
            security_code_history: None,
            methodology_version: None,
            fingerprint: panel_fp.clone(),
        };
        let revision = FactorRevisionChain::from_version(&alfars_expr::error::FactorVersion {
            seq: 1,
            reason: alfars_expr::error::RevisionReason::Initial,
            supersedes: None,
        })
        .map_err(|error| record_error(format!("custom factor revision chain: {error:?}")))?;
        let provenance_fp = record_hash(&(&revision, &Vec::<alfars_data::QualityMark>::new()))?;
        let provenance = FactorValueProvenance {
            revision,
            quality_marks: Vec::new(),
            deterministic_fingerprint: provenance_fp,
        };
        let mut record = Self {
            format_version: 2,
            id: 0,
            market,
            panel,
            input_version,
            stable_input_version,
            version_seq: 1,
            provenance,
            direction,
            expression: format!("custom:{name}"),
            normalization: if sign < 0.0 {
                "neg(custom)".to_string()
            } else {
                String::new()
            },
            lag_sessions: 1,
            raw_factor_fingerprint: panel_fp,
            stable_release_id: None,
            stable_evaluation_id: None,
            mask_fingerprint: None,
            deterministic_fingerprint: String::new(),
        };
        record.deterministic_fingerprint = record.compute_deterministic_fingerprint()?;
        Ok(record)
    }

    /// Construct a `lag_sessions == 1` `FactorValueRecord` from an already-lagged
    /// synthesis signal (`StratPreview`, `StratLgbmResearch`, `StratLinearResearch`),
    /// preserving `MissingReason` (including `NotInUniverse`) and Lab `as_of` / calendar provenance.
    #[allow(clippy::too_many_arguments)]
    pub fn from_signal_values(
        dates: Vec<TradingDate>,
        instruments: Vec<InstrumentId>,
        raw_values: &[f64],
        raw_missing: &[Option<alfars_contracts::market::missing::MissingReason>],
        name: String,
        market: String,
        as_of_micros: u64,
        calendar: StableCalendarLineage,
        stable_calendar: alfars_data::legacy::research::StableCalendarVersion,
    ) -> Result<Self, DataError> {
        let n_dates = dates.len();
        let n_assets = instruments.len();
        let cells = n_dates
            .checked_mul(n_assets)
            .ok_or_else(|| record_error("from_signal_values shape overflow"))?;
        if cells == 0 || raw_values.len() != cells || raw_missing.len() != cells {
            return Err(record_error("from_signal_values shape mismatch"));
        }
        let mut values = Vec::with_capacity(cells);
        let mut missing = Vec::with_capacity(cells);
        for (&v, m) in raw_values.iter().zip(raw_missing.iter()) {
            if m.is_none() && v.is_finite() {
                values.push(Some(v));
                missing.push(None);
            } else {
                values.push(None);
                missing.push(m.clone().or(Some(
                    alfars_contracts::market::missing::MissingReason::Missing,
                )));
            }
        }
        let panel = PanelWire {
            schema_version: "panel.v1".to_string(),
            layout: "channel_date_instrument_row_major".to_string(),
            channel_count: 1,
            dates: dates.clone(),
            instruments: instruments.clone(),
            values,
            missing,
        };
        let panel_fp = record_hash(&(fast_panel_wire_digest(&panel), &name, as_of_micros))?;
        let input_version = StablePanelVersion {
            schema_version: "panel-version.v1".to_string(),
            fields: vec![name.clone()],
            inputs: Vec::new(),
            as_of_micros,
            calendar,
            universe: None,
            price_basis: StablePriceBasis::Raw,
            security_code_history: None,
            fingerprint: panel_fp.clone(),
        };
        let stable_input_version = alfars_data::legacy::research::StablePanelVersion {
            schema_version: "stable-panel-version.v1".to_string(),
            market: market.clone(),
            frequency_code: "1d".to_string(),
            fields: vec![name.clone()],
            dates,
            instruments,
            inputs: Vec::new(),
            as_of_micros,
            calendar: stable_calendar,
            universe: None,
            participation_fingerprint: None,
            price_basis: alfars_data::legacy::research::StablePriceBasis::Raw,
            security_code_history: None,
            methodology_version: None,
            fingerprint: panel_fp.clone(),
        };
        let revision = FactorRevisionChain::from_version(&alfars_expr::error::FactorVersion {
            seq: 1,
            reason: alfars_expr::error::RevisionReason::Initial,
            supersedes: None,
        })
        .map_err(|error| record_error(format!("signal factor revision chain: {error:?}")))?;
        let provenance_fp = record_hash(&(&revision, &Vec::<alfars_data::QualityMark>::new()))?;
        let provenance = FactorValueProvenance {
            revision,
            quality_marks: Vec::new(),
            deterministic_fingerprint: provenance_fp,
        };
        let mut record = Self {
            format_version: 2,
            id: 0,
            market,
            panel,
            input_version,
            stable_input_version,
            version_seq: 1,
            provenance,
            direction: "long".to_string(),
            expression: format!("strat:{name}"),
            normalization: String::new(),
            lag_sessions: 1,
            raw_factor_fingerprint: panel_fp,
            stable_release_id: None,
            stable_evaluation_id: None,
            mask_fingerprint: None,
            deterministic_fingerprint: String::new(),
        };
        record.deterministic_fingerprint = record.compute_deterministic_fingerprint()?;
        Ok(record)
    }

    pub fn decode(json: &str, registry: Option<&DatasetRegistry>) -> Result<Self, DataError> {
        Self::decode_inner(json, registry, true)
    }

    pub fn decode_committed(json: &str) -> Result<Self, DataError> {
        Self::decode_inner(json, None, false)
    }

    fn decode_inner(
        json: &str,
        registry: Option<&DatasetRegistry>,
        require_registry: bool,
    ) -> Result<Self, DataError> {
        let record: Self = serde_json::from_str(json).map_err(|error| {
            record_error(format!(
                "factor value record must be panel.v1 + panel-version.v1: {error}"
            ))
        })?;
        record.validate_decoded(registry, require_registry)
    }

    fn validate_decoded(
        self,
        registry: Option<&DatasetRegistry>,
        require_registry: bool,
    ) -> Result<Self, DataError> {
        let record = self;
        let cells = record
            .panel
            .dates
            .len()
            .checked_mul(record.panel.instruments.len())
            .ok_or_else(|| record_error("factor value panel shape overflow"))?;
        if record.panel.channel_count != 1
            || record.panel.dates.is_empty()
            || record.panel.instruments.is_empty()
            || record.panel.values.len() != cells
            || record.panel.missing.len() != cells
        {
            return Err(record_error(format!(
                "factor value panel must be non-empty, shape-valid and have one channel, got {}",
                record.panel.channel_count
            )));
        }
        // CR-201 §3.3/§3.5: format 2/lag 1 stays the exact D1 contract; Q1
        // records are format 3/lag 0 and are accepted only when the stable
        // wire itself says so. A relabelled or reinterpreted record fails
        // closed here (D1-only downstream consumers then reject it too).
        let format_is_admitted = match (record.format_version, record.lag_sessions) {
            (2, 1) => record.stable_input_version.frequency_code == "1d",
            (3, 0) => record.stable_input_version.frequency_code == "1q",
            _ => false,
        };
        if !format_is_admitted || record.raw_factor_fingerprint.is_empty() {
            return Err(record_error(
                "FactorRun artifact requires format 2/lag 1 for \"1d\" panels or format 3/lag 0 \
                 for \"1q\" panels; recompute older records",
            ));
        }
        match (&record.stable_release_id, &record.stable_evaluation_id) {
            (None, None) => {}
            (Some(release), Some(evaluation))
                if alfars_contracts::domain_ids::expr::FactorReleaseId::parse(release.clone())
                    .is_ok()
                    && alfars_contracts::domain_ids::expr::FactorEvaluationId::parse(
                        evaluation.clone(),
                    )
                    .is_ok() => {}
            _ => {
                return Err(record_error(
                    "FactorRun stable release/evaluation binding is malformed",
                ));
            }
        }
        record.provenance.validate()?;
        if record.provenance.revision.entries.is_empty()
            || record
                .provenance
                .revision
                .entries
                .last()
                .map(|entry| entry.sequence)
                != u64::try_from(record.version_seq).ok()
        {
            return Err(record_error(
                "FactorRun revision chain must terminate at version_seq",
            ));
        }
        if let Some(registry) = registry {
            record
                .input_version
                .try_into_version_for_axes(&record.panel, registry)?;
        } else if require_registry {
            return Err(record_error(
                "panel.v1 factor artifact requires its DatasetRegistry",
            ));
        } else if record.input_version.fingerprint.is_empty()
            || record.input_version.inputs.is_empty()
            || record.input_version.calendar.source.is_empty()
        {
            return Err(record_error(
                "committed factor value has incomplete stable input lineage",
            ));
        }
        record.input_version.validate_code_history()?;
        record.stable_input_version.validate_code_history()?;
        if record.stable_input_version.security_code_history
            != record.input_version.security_code_history
            || record.stable_input_version.dates != record.panel.dates
            || record.stable_input_version.instruments != record.panel.instruments
            || record.stable_input_version.fingerprint != record.input_version.fingerprint
        {
            return Err(record_error(
                "factor stable panel version does not match panel.v1 artifact",
            ));
        }
        let expected_fingerprint = record.compute_deterministic_fingerprint()?;
        if expected_fingerprint != record.deterministic_fingerprint
            && record.compute_legacy_json_fingerprint()? != record.deterministic_fingerprint
        {
            return Err(record_error(
                "FactorRun lagged artifact fingerprint mismatch",
            ));
        }
        Ok(record)
    }

    pub fn id(&self) -> u64 {
        self.id
    }

    pub fn market(&self) -> &str {
        &self.market
    }

    pub fn stable_release_id(&self) -> Option<&str> {
        self.stable_release_id.as_deref()
    }

    pub fn stable_evaluation_id(&self) -> Option<&str> {
        self.stable_evaluation_id.as_deref()
    }

    pub fn dates(&self) -> &[TradingDate] {
        &self.panel.dates
    }

    pub fn instruments(&self) -> &[InstrumentId] {
        &self.panel.instruments
    }

    pub fn values(&self) -> &[Option<f64>] {
        &self.panel.values
    }

    pub fn missing(&self) -> Vec<Option<String>> {
        self.panel
            .missing
            .iter()
            .map(|reason| reason.as_ref().map(|reason| format!("{reason:?}")))
            .collect()
    }

    pub fn version_seq(&self) -> usize {
        self.version_seq
    }

    pub fn revision_chain(&self) -> &FactorRevisionChain {
        &self.provenance.revision
    }

    pub fn quality_marks(&self) -> &[alfars_data::QualityMark] {
        &self.provenance.quality_marks
    }

    pub fn provenance(&self) -> &FactorValueProvenance {
        &self.provenance
    }

    pub fn direction(&self) -> &str {
        &self.direction
    }

    pub fn expression(&self) -> &str {
        &self.expression
    }

    pub fn normalization(&self) -> &str {
        &self.normalization
    }

    pub fn lag_sessions(&self) -> u8 {
        self.lag_sessions
    }

    /// CR-201: the input panel frequency label carried by the stable wire
    /// (`"1d"` | `"1q"`), visible on the public factor artifact.
    pub fn frequency_code(&self) -> &str {
        self.stable_input_version.frequency_code.as_str()
    }

    pub fn raw_factor_fingerprint(&self) -> &str {
        &self.raw_factor_fingerprint
    }

    pub fn deterministic_fingerprint(&self) -> &str {
        &self.deterministic_fingerprint
    }

    pub fn panel(&self) -> &PanelWire {
        &self.panel
    }

    pub fn input_version(&self) -> &StablePanelVersion {
        &self.input_version
    }

    pub fn stable_input_version(&self) -> &alfars_data::legacy::research::StablePanelVersion {
        &self.stable_input_version
    }

    pub fn datasets(&self) -> Vec<String> {
        let mut datasets: Vec<String> = self
            .input_version
            .inputs
            .iter()
            .map(|input| input.version.dataset.clone())
            .collect();
        datasets.sort();
        datasets.dedup();
        datasets
    }

    pub fn data_versions(&self) -> HashMap<String, String> {
        self.input_version
            .inputs
            .iter()
            .map(|input| {
                (
                    input.version.dataset.clone(),
                    input.version.fingerprint.clone(),
                )
            })
            .collect()
    }
}

#[path = "records_stage_cache.rs"]
mod stage_cache;
/// BacktestReport lab projection (cr-044): `BacktestReport` authoritative
/// definition stays in executor-surface; this record is the lab-run copy.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct BacktestReportRecord {
    pub dates: Vec<u64>,
    pub annualized_return: f64,
    pub sharpe_ratio: f64,
    pub max_drawdown: f64,
    pub turnover: f64,
    pub weight_turnover: f64,
    pub win_rate: f64,
    pub calmar_ratio: f64,
    pub periods_per_year: f64,
}

impl BacktestReportRecord {
    pub fn from_report(r: &BacktestReport) -> Self {
        Self {
            dates: r.dates.iter().map(|d| d.days()).collect(),
            annualized_return: r.annualized_return,
            sharpe_ratio: r.sharpe_ratio,
            max_drawdown: r.max_drawdown,
            turnover: r.turnover,
            weight_turnover: r.weight_turnover,
            win_rate: r.win_rate,
            calmar_ratio: r.calmar_ratio,
            periods_per_year: r.periods_per_year,
        }
    }
}

/// BacktestRun lab record (cr-044, lab I-27): opaque run projection of
/// `ResearchMode::run`; `deterministic_fingerprint` is the replay hash and
/// does not collide with the frozen `BacktestReport` type.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct BacktestRunRecord {
    pub book_fingerprint: String,
    pub nav: Vec<(TradingDate, f64)>,
    pub returns: Vec<f64>,
    pub fills_count: usize,
    pub report: BacktestReportRecord,
    pub deterministic_fingerprint: String,
    pub at: u64,
    pub data_version: String,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WeightProvenanceWire {
    pub schema_version: String,
    pub factor_instance: String,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MarketRoleBindings {
    pub valuation: String,
    pub execution: String,
    pub participation_notional: String,
    pub price_basis: String,
}

/// MatrixScreenRun V1 record. Every matrix and its complete data identity are
/// required; there is no single-matrix compatibility projection.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MatrixScreenRecord {
    pub layers: Vec<LayerScreenRecord>,
    pub long_short: LongShortRecord,
    pub diagnostics: Option<alfars_executor::legacy::research::MatrixScreenDiagnostics>,
    pub deterministic_fingerprint: String,
    pub at: u64,
    pub weight_provenance: WeightProvenanceWire,
    pub factor_input_version: StablePanelVersion,
    pub market_input_version: StablePanelVersion,
    pub market_roles: MarketRoleBindings,
    pub layer_weight_matrices: Vec<FactorWeightMatrix>,
    pub long_short_weight_matrix: FactorWeightMatrix,
    pub long_short_weight_fingerprint: String,
    pub market_panel: PanelWire,
    pub nav_mode: String,
    pub buy_fee: f64,
    pub sell_fee: f64,
    pub buy_slippage: f64,
    pub sell_slippage: f64,
    pub participation_cap: f64,
    pub instruments: Vec<String>,
}

impl MatrixScreenRecord {
    pub fn computed_fingerprint(&self) -> Result<String, DataError> {
        let mut unhashed = self.clone();
        unhashed.deterministic_fingerprint.clear();
        let payload = serde_json::to_string(&unhashed)
            .map_err(|error| record_error(format!("matrix screen hash failed: {error}")))?;
        Ok(alfars_mine::source::simple_hash(&payload).to_string())
    }

    pub fn decode(json: &str, registry: Option<&DatasetRegistry>) -> Result<Self, DataError> {
        let record: Self = serde_json::from_str(json).map_err(|error| {
            record_error(format!(
                "matrix screen record must use the canonical V1 bundle: {error}"
            ))
        })?;
        let registry = registry
            .ok_or_else(|| record_error("matrix screen V1 requires its DatasetRegistry"))?;
        if record.deterministic_fingerprint.is_empty() {
            return Err(record_error(
                "matrix screen deterministic fingerprint must be non-empty",
            ));
        }
        if record.weight_provenance.schema_version != "factor-instance.v1"
            || record.weight_provenance.factor_instance.is_empty()
        {
            return Err(record_error("matrix screen weight provenance is invalid"));
        }
        if record.layer_weight_matrices.is_empty()
            || record.layers.len() != record.layer_weight_matrices.len()
            || record.long_short_weight_fingerprint.is_empty()
        {
            return Err(record_error(
                "matrix screen requires matching non-empty layer results and weight panels",
            ));
        }
        record
            .long_short_weight_matrix
            .validate_integrity()
            .map_err(|error| record_error(format!("matrix long-short integrity: {error:?}")))?;
        if record.long_short_weight_matrix.subject != FactorWeightSubject::LongShort
            || record.long_short_weight_matrix.payload_fingerprint
                != record.long_short_weight_fingerprint
            || record.long_short_weight_matrix.factor_fingerprint
                != record.weight_provenance.factor_instance
        {
            return Err(record_error(
                "matrix screen long-short carrier identity mismatch",
            ));
        }
        for (bin, layer) in record.layer_weight_matrices.iter().enumerate() {
            layer.validate_integrity().map_err(|error| {
                record_error(format!("matrix layer {bin} integrity: {error:?}"))
            })?;
            if layer.subject != (FactorWeightSubject::Layer { bin: bin as u32 })
                || layer.dates != record.long_short_weight_matrix.dates
                || layer.instruments != record.long_short_weight_matrix.instruments
                || layer.factor_fingerprint != record.long_short_weight_matrix.factor_fingerprint
                || layer.qcut_label_fingerprint
                    != record.long_short_weight_matrix.qcut_label_fingerprint
            {
                return Err(record_error(
                    "matrix screen weight matrices must share exact identity and axes",
                ));
            }
        }
        let long_short_panel = record
            .long_short_weight_matrix
            .to_panel_core()
            .map_err(|error| record_error(format!("matrix long-short panel: {error:?}")))?
            .to_wire();
        record
            .factor_input_version
            .try_into_version_for_axes(&long_short_panel, registry)?;

        let market_core = record.market_panel.clone().try_into_core()?;
        if market_core.shape().0 != 3
            || record.market_panel.dates != record.long_short_weight_matrix.dates
            || record.market_panel.instruments != record.long_short_weight_matrix.instruments
        {
            return Err(record_error(
                "matrix screen market panel must have close/vwap/amount channels and exact weight axes",
            ));
        }
        record
            .market_input_version
            .try_into_version(&record.market_panel, registry)?;
        if record.market_roles.valuation != "close"
            || record.market_roles.execution != "vwap"
            || record.market_roles.participation_notional != "amount"
            || record.market_roles.price_basis != "research_backward_first_valid"
            || record.market_input_version.fields.len() != 3
            || !["close", "vwap", "amount"].iter().all(|field| {
                record
                    .market_input_version
                    .fields
                    .iter()
                    .any(|candidate| candidate == field)
            })
            || record.market_input_version.price_basis
                != (StablePriceBasis::BackwardAdjusted {
                    anchor: "first_valid".to_string(),
                })
        {
            return Err(record_error(
                "matrix screen market roles or price basis do not match close/vwap/raw amount",
            ));
        }
        for instrument in &record.market_panel.instruments {
            let authorities = record
                .market_input_version
                .inputs
                .iter()
                .filter(|input| {
                    input.instrument == instrument.as_u64()
                        && input.fields.iter().any(|field| field == "adj_factor")
                })
                .count();
            if authorities != 1 {
                return Err(record_error(format!(
                    "market instrument {:?} requires exactly one adj_factor lineage authority",
                    instrument
                )));
            }
        }
        for market_input in &record.market_input_version.inputs {
            for factor_input in &record.factor_input_version.inputs {
                if market_input.version.dataset == factor_input.version.dataset
                    && market_input.version.fingerprint != factor_input.version.fingerprint
                {
                    return Err(record_error(format!(
                        "factor/market shared dataset {:?} has conflicting fingerprints",
                        market_input.version.dataset
                    )));
                }
            }
        }
        if record.computed_fingerprint()? != record.deterministic_fingerprint {
            return Err(record_error("matrix screen content fingerprint mismatch"));
        }
        Ok(record)
    }
}

impl alfars_diag::legacy::factor_evidence::PrefilterEvidence for MatrixScreenRecord {
    fn verify_owner_integrity(&self) -> Result<(), alfars_diag::DiagError> {
        if self
            .computed_fingerprint()
            .map_err(|_| alfars_diag::DiagError::InvalidInput)?
            != self.deterministic_fingerprint
        {
            return Err(alfars_diag::DiagError::InvalidInput);
        }
        Ok(())
    }

    fn prefilter_fingerprint(&self) -> &str {
        &self.deterministic_fingerprint
    }

    fn factor_instance(&self) -> &str {
        &self.weight_provenance.factor_instance
    }

    fn qcut_label_fingerprint(&self) -> &str {
        &self.long_short_weight_matrix.qcut_label_fingerprint
    }

    fn long_short_weight_fingerprint(&self) -> &str {
        &self.long_short_weight_fingerprint
    }

    fn dates(&self) -> &[TradingDate] {
        &self.long_short_weight_matrix.dates
    }

    fn instruments(&self) -> &[InstrumentId] {
        &self.long_short_weight_matrix.instruments
    }
}
/// Per-layer T1 screen record (cr-058 v6): bin ascending, bin 0 = lowest
/// factor-value layer.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct LayerScreenRecord {
    pub bin: usize,
    pub nav: Vec<(TradingDate, f64)>,
    pub returns: Vec<f64>,
    pub report: BacktestReportRecord,
}

/// Single long-short leg projection (cr-058 v9): proportional-return
/// compounding, negative NAV not clamped.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct LegScreenRecord {
    pub nav: Vec<(TradingDate, f64)>,
    pub returns: Vec<f64>,
    pub report: BacktestReportRecord,
}

/// Long-short family record (cr-058 v6/v9): composite + two legs. `spread` =
/// NAV_end − capital (N-18). `direction` = factor instance direction
/// projection (source: FactorValueRecord.direction). Legs and direction are
/// deterministic derivations — NOT fingerprint inputs (unlike
/// `participation_cap`, a user input).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct LongShortRecord {
    pub nav: Vec<(TradingDate, f64)>,
    pub returns: Vec<f64>,
    pub report: BacktestReportRecord,
    pub spread: f64,
    pub long_leg: LegScreenRecord,
    pub short_leg: LegScreenRecord,
    pub direction: String,
}

/// Reconciliation-run projection (cr-045 lab I-31; single-source type — cr-046 lib bindings reuse it directly).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ExpectedFill {
    pub instrument: u64,
    pub qty: f64,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ExecutionReconcileReport {
    pub plan_id: String,
    pub expected: Vec<ExpectedFill>,
    pub fills: Vec<alfars_executor::Fill>,
    pub expected_qty: f64,
    pub actual_qty: f64,
    pub fill_rate: f64,
    pub slippage_bps: f64,
    pub deviation: f64,
    pub format_version: String,
    pub at: u64,
}

/// Plan artifact storage JSON (cr-045; format_version + data_version + reference price travel with the plan).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct StoredTarget {
    pub instrument: u64,
    pub quantity: f64,
    pub at: u64,
    pub value: f64,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum StoredPlanSource {
    #[default]
    Legacy,
    PortfolioT4 {
        portfolio_run_id: alfars_portfolio::legacy::t4::PortfolioRunId,
        target_id: alfars_portfolio::legacy::t4::PortfolioTargetId,
        target_fingerprint: String,
        date_binding_fingerprint: String,
    },
}

impl StoredPlanSource {
    fn is_legacy(&self) -> bool {
        matches!(self, Self::Legacy)
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct StoredPlanJson {
    pub plan_id: String,
    pub format_version: String,
    #[serde(default, skip_serializing_if = "StoredPlanSource::is_legacy")]
    pub source: StoredPlanSource,
    pub data_version: String,
    pub targets: Vec<StoredTarget>,
    pub at: u64,
}

impl StoredPlanJson {
    pub fn validate_source_version(&self) -> Result<(), String> {
        if self.plan_id.is_empty() || self.data_version.is_empty() || self.targets.is_empty() {
            return Err("plan identity, data version, and targets must be present".into());
        }
        match (&self.format_version[..], &self.source) {
            ("v1", StoredPlanSource::Legacy) => Ok(()),
            (
                "v2",
                StoredPlanSource::PortfolioT4 {
                    portfolio_run_id,
                    target_id,
                    target_fingerprint,
                    date_binding_fingerprint,
                },
            ) => {
                let target_rows_valid = self.targets.iter().all(|target| {
                    target.at == self.at
                        && target.quantity.is_finite()
                        && target.quantity >= 0.0
                        && target.value.is_finite()
                        && target.value >= 0.0
                });
                let target_axis_valid = self
                    .targets
                    .windows(2)
                    .all(|pair| pair[0].instrument < pair[1].instrument);
                if !stored_plan_sha256(portfolio_run_id.as_str())
                    || !stored_plan_sha256(target_id.as_str())
                    || !stored_plan_sha256(target_fingerprint)
                    || !stored_plan_sha256(date_binding_fingerprint)
                    || !target_rows_valid
                    || !target_axis_valid
                {
                    return Err("Portfolio T4 plan source or target projection is invalid".into());
                }
                Ok(())
            }
            (version, _) => Err(format!(
                "plan format/source combination is unsupported: {version}"
            )),
        }
    }
}

fn stored_plan_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

#[cfg(test)]
mod stored_plan_tests {
    use super::{StoredPlanJson, StoredPlanSource, StoredTarget};
    use alfars_portfolio::legacy::t4::{PortfolioRunId, PortfolioTargetId};

    #[test]
    fn portfolio_t4_refresh_legacy_plan_decode_exact() {
        let legacy = r#"{"plan_id":"plan-7","format_version":"v1","data_version":"data-1","targets":[{"instrument":1,"quantity":100.0,"at":86400000000,"value":1000.0}],"at":86400000000}"#;
        let decoded: StoredPlanJson = serde_json::from_str(legacy).unwrap();
        assert_eq!(decoded.source, StoredPlanSource::Legacy);
        decoded.validate_source_version().unwrap();
        assert_eq!(serde_json::to_string(&decoded).unwrap(), legacy);
    }

    #[test]
    fn portfolio_t4_refresh_plan_source_roundtrip_exact() {
        let stored = StoredPlanJson {
            plan_id: "plan-8".into(),
            format_version: "v2".into(),
            source: StoredPlanSource::PortfolioT4 {
                portfolio_run_id: PortfolioRunId::from_digest("11".repeat(32)),
                target_id: PortfolioTargetId::from_digest("22".repeat(32)),
                target_fingerprint: "33".repeat(32),
                date_binding_fingerprint: "44".repeat(32),
            },
            data_version: "data-2".into(),
            targets: vec![StoredTarget {
                instrument: 600_000,
                quantity: 300.0,
                at: 86_400_000_000,
                value: 3_703.5,
            }],
            at: 86_400_000_000,
        };
        stored.validate_source_version().unwrap();
        let encoded = serde_json::to_vec(&stored).unwrap();
        assert_eq!(
            serde_json::from_slice::<StoredPlanJson>(&encoded).unwrap(),
            stored
        );
    }
}

#[cfg(test)]
mod q1_record_tests {
    use super::*;
    use alfars_core::ids::{SchemaVersion, SourceId, StorageHandle};
    use alfars_core::time::{CalendarKind, CalendarVersion};
    use alfars_data::{
        AssetClass, CaliberDecl, CanonicalFieldCatalog, DatasetDescriptor, DisclosureDecl,
        PanelCalendarLineage, PanelCore, PanelInputLineage, PanelPriceBasis, PanelVersion, PitRule,
    };

    /// CR-201 P2 §3.5: a Q1 panel produces a format-3 / lag-0 factor value
    /// record that keeps the raw report-period rows (no quarter shift, no
    /// blanked last row), decodes with `frequency_code="1q"`, and fails
    /// closed when relabelled. The panel is a labelled synthetic Q1 carrier
    /// (not market evidence): the record projection is what this test binds.
    #[test]
    fn q1_factor_value_record_is_format_three_and_lag_zero() {
        const OUTPUT_FIELDS: [&str; 2] = ["total_assets", "total_hldr_eqy_exc_min_int"];
        let catalog = CanonicalFieldCatalog::seed();
        let mut registry = DatasetRegistry::new();
        let contract_fields = [
            "symbol",
            "end_date",
            "announced_on",
            "visible_date",
            "report_type",
            "comp_type",
            "total_assets",
            "total_hldr_eqy_exc_min_int",
        ]
        .into_iter()
        .map(|field| {
            catalog
                .lookup("1q", field)
                .unwrap_or_else(|| panic!("1q:{field} is registered"))
                .clone()
        })
        .collect();
        let dataset = registry
            .register(DatasetDescriptor {
                name: "q1_record_fixture".to_string(),
                market: "CN".to_string(),
                asset_class: AssetClass::Equity,
                contract: alfars_data::default_contract(contract_fields),
                caliber: CaliberDecl {
                    entries: Vec::new(),
                },
                disclosure: DisclosureDecl {
                    ready_by: "18:00".to_string(),
                    pit_rule: PitRule::DisclosureChain,
                },
                frequency: Frequency::Q1,
                source: SourceId(7),
                storage: StorageHandle::new(1),
            })
            .expect("Q1 fixture dataset registers");
        let dates = [
            Date::from_civil(2024, 3, 31).expect("2024-03-31"),
            Date::from_civil(2024, 6, 30).expect("2024-06-30"),
        ]
        .map(|date| TradingDate::from_days(u64::from(date.days())));
        let instruments = [alfars_data::storage::sources::stable_instrument_id(
            "600000.SH",
        )];
        let input_version = DataVersion {
            dataset,
            schema: SchemaVersion { major: 1, minor: 0 },
            fingerprint: "q1-record-fixture-v1".to_string(),
            created_at: Timestamp::from_civil_utc(2024, 7, 1, 0, 0, 0, 0)
                .expect("fixture version instant"),
            supersedes: None,
        };
        let calendar = PanelCalendarLineage {
            source: "fixture_trade_cal".to_string(),
            market: "CN".to_string(),
            kind: CalendarKind::Trading,
            version: CalendarVersion::Official,
            published_at: Timestamp::from_civil_utc(2024, 1, 1, 0, 0, 0, 0)
                .expect("fixture calendar instant"),
            rule_schema: "cn_equity_sessions.v1".to_string(),
            content_fingerprint: "q1-record-fixture-calendar".to_string(),
        };
        let output_fields: Vec<FieldName> = OUTPUT_FIELDS
            .iter()
            .map(|field| FieldName::new(*field))
            .collect();
        let version = PanelVersion::try_new_for_axes(
            &registry,
            output_fields.clone(),
            vec![PanelInputLineage::new(
                instruments[0],
                output_fields,
                input_version,
            )],
            Timestamp::from_civil_utc(2024, 7, 5, 0, 0, 0, 0).expect("fixture as_of"),
            calendar,
            None,
            PanelPriceBasis::Raw,
            &dates,
            &instruments,
        )
        .expect("synthetic Q1 PanelVersion");
        assert_eq!(version.frequency(), Frequency::Q1);

        let core = PanelCore::try_new(
            1,
            dates.to_vec(),
            instruments.to_vec(),
            vec![2.0, 3.0],
            vec![None, None],
        )
        .expect("one-channel Q1 factor core");
        let operators = alfars_expr::OperatorRegistry::platform();
        let checked = alfars_expr::parse_checked_program(
            "1q:total_assets / 1q:total_hldr_eqy_exc_min_int",
            &operators,
        )
        .expect("pure-Q1 expression checks");
        let value = FactorValue::try_new(
            alfars_contracts::domain_ids::expr::FactorId::new(1),
            checked.into_normalized(),
            "CN".to_string(),
            alfars_expr::FactorVersion {
                seq: 1,
                reason: alfars_expr::RevisionReason::Initial,
                supersedes: None,
            },
            core,
            version.clone(),
            Vec::new(),
            None,
        )
        .expect("Q1 FactorValue");
        let wire = alfars_data::legacy::research::StablePanelVersion::from_runtime(
            &version,
            &dates,
            &instruments,
            &registry,
            "1q",
            None,
            None,
        )
        .expect("Q1 stable panel version");

        let record = FactorValueRecord::from_value(
            &value,
            wire,
            &registry,
            "long".to_string(),
            "1q:total_assets / 1q:total_hldr_eqy_exc_min_int".to_string(),
            String::new(),
            None,
        )
        .expect("Q1 factor record");
        assert_eq!(record.lag_sessions(), 0);
        assert_eq!(record.frequency_code(), "1q");
        assert_eq!(record.dates(), dates.as_slice());
        assert_eq!(
            record.values(),
            &[Some(2.0), Some(3.0)],
            "the raw Q1 panel rows are kept (no lag shift, no blanked last row)"
        );
        let json = serde_json::to_string(&record).expect("Q1 record json");
        let wire_json: serde_json::Value = serde_json::from_str(&json).expect("record value");
        assert_eq!(wire_json["format_version"], 3);
        assert_eq!(wire_json["lag_sessions"], 0);
        let decoded = FactorValueRecord::decode(&json, Some(&registry))
            .expect("format-3/lag-0 Q1 record decodes");
        assert_eq!(decoded.frequency_code(), "1q");
        assert_eq!(decoded.values(), record.values());

        // Fail closed: a Q1-shaped record relabelled as daily, or a relabelled
        // format/lag pair, must never be reinterpreted as a D1 artifact.
        let mut relabelled = wire_json.clone();
        relabelled["stable_input_version"]["frequency_code"] = serde_json::json!("1d");
        assert!(FactorValueRecord::decode(&relabelled.to_string(), Some(&registry)).is_err());
        let mut lagged = wire_json.clone();
        lagged["lag_sessions"] = serde_json::json!(1);
        assert!(FactorValueRecord::decode(&lagged.to_string(), Some(&registry)).is_err());
        let mut wrong_format = wire_json;
        wrong_format["format_version"] = serde_json::json!(2);
        assert!(FactorValueRecord::decode(&wrong_format.to_string(), Some(&registry)).is_err());
    }
}

impl alfars_warehouse::W2FactorValueView for FactorValueRecord {
    fn stable_release_id(&self) -> Option<&str> {
        FactorValueRecord::stable_release_id(self)
    }
    fn deterministic_fingerprint(&self) -> &str {
        FactorValueRecord::deterministic_fingerprint(self)
    }
    fn stable_input_version(&self) -> &alfars_data::legacy::research::StablePanelVersion {
        FactorValueRecord::stable_input_version(self)
    }
    fn lag_sessions(&self) -> u8 {
        FactorValueRecord::lag_sessions(self)
    }
    fn panel_wire(&self) -> &alfars_data::PanelWire {
        FactorValueRecord::panel_wire(self)
    }
    fn mask_fingerprint(&self) -> Option<String> {
        FactorValueRecord::mask_fingerprint(self)
    }
    fn date_count(&self) -> usize {
        FactorValueRecord::dates(self).len()
    }
    fn instrument_count(&self) -> usize {
        FactorValueRecord::instruments(self).len()
    }
    fn value_cell_count(&self) -> usize {
        FactorValueRecord::values(self).len()
    }
}

impl alfars_warehouse::W2BacktestDeclarationView for FactorBacktestSpec {
    fn validate_declaration(&self) -> Result<(), alfars_diag::DiagError> {
        self.validate()
            .map(|_| ())
            .map_err(|_| alfars_diag::DiagError::InvalidInput)
    }
    fn final_holdout(
        &self,
    ) -> (
        alfars_core::time::TradingDate,
        alfars_core::time::TradingDate,
    ) {
        (
            self.evaluation_plan.final_holdout.start,
            self.evaluation_plan.final_holdout.end,
        )
    }
    fn test_declaration_fingerprint_str(&self) -> Result<String, alfars_diag::DiagError> {
        self.test_declaration_fingerprint()
            .map_err(|_| alfars_diag::DiagError::InvalidInput)
    }
}
