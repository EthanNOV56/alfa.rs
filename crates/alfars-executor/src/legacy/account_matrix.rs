//! T3 serialized daily account/bar execution.
//!
//! The kernel consumes immutable Data owners and committed Opt Books.  It is
//! deliberately a daily aggregate execution model: one fill record is one
//! instrument/date aggregate, not an exchange order or child-order roster.

use std::io::{self, Write};

use serde::{Deserialize, Serialize};

use alfars_contracts::domain_ids::opt::OptRunId;
use alfars_core::codec::canonical_json::Sha256Sink;
use alfars_core::ids::{InstrumentId, Sha256Hex};
use alfars_core::time::{DateRange, Timestamp, TradingDate};
use alfars_data::legacy::execution::{
    AccountExecutionRule, AccountMarketSnapshot, AccountRuleSnapshot,
};

use crate::tradability::TradableState;
use crate::{BacktestReport, ExecError};

struct AccountDigestTag;

const REQUEST_CODEC: &str = "alfars-account-backtest-request-v1";
const RESULT_CODEC: &str = "alfars-account-backtest-v1";

struct JsonLength(usize);

impl Write for JsonLength {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0 = self
            .0
            .checked_add(bytes.len())
            .ok_or_else(|| io::Error::other("account JSON length overflow"))?;
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn json_len<T: Serialize + ?Sized>(value: &T) -> Result<usize, ExecError> {
    let mut length = JsonLength(0);
    serde_json::to_writer(&mut length, value)
        .map_err(|error| ExecError::ResourceLimit(format!("account JSON sizing: {error}")))?;
    Ok(length.0)
}

fn hash_payload<T: Serialize + ?Sized>(domain: &str, value: &T) -> Result<String, ExecError> {
    let payload_len = json_len(value)?;
    let mut sink = Sha256Sink::new();
    let map_io = |error: io::Error| ExecError::ResourceLimit(format!("account hashing: {error}"));
    sink.write_all(domain.as_bytes()).map_err(map_io)?;
    sink.write_all(&[0]).map_err(map_io)?;
    sink.write_all(
        &u64::try_from(payload_len)
            .map_err(|_| ExecError::ResourceLimit("account payload length exceeds u64".into()))?
            .to_be_bytes(),
    )
    .map_err(map_io)?;
    serde_json::to_writer(&mut sink, value)
        .map_err(|error| ExecError::Internal(format!("account identity encoding: {error}")))?;
    let (_, digest) = sink.finish();
    Ok(Sha256Hex::<AccountDigestTag>::from_bytes(digest).into_inner())
}

fn is_hash(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn valid_nonnegative(value: f64) -> bool {
    value.is_finite() && value >= 0.0 && value.to_bits() != (-0.0_f64).to_bits()
}

fn invalid(reason: impl Into<String>) -> ExecError {
    ExecError::Internal(reason.into())
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct AccountBacktestId(String);

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct AccountPreparationId(String);

impl AccountBacktestId {
    pub fn parse(value: &str) -> Result<Self, ExecError> {
        Self::parse_owned(value.to_string())
    }

    pub fn parse_owned(value: String) -> Result<Self, ExecError> {
        if !is_hash(&value) {
            return Err(ExecError::UnsupportedFormat(
                "AccountBacktestId must be 64 lowercase hexadecimal characters".into(),
            ));
        }
        Ok(Self(value))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl AccountPreparationId {
    pub fn derive<T: Serialize>(value: &T) -> Result<Self, ExecError> {
        hash_payload("alfars-account-preparation-v1", value).map(Self)
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AccountBarBenchmark {
    CanonicalDailyVwap,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum AccountImpactDecl {
    FlatBps {
        adverse_bps: f64,
    },
    SquareRoot {
        half_spread_bps: f64,
        kappa: f64,
        volatility_ewma_span: usize,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AccountCostDecl {
    pub commission_rate: f64,
    pub minimum_commission: f64,
    pub fixed_fee_per_execution_event: f64,
    pub sell_stamp_rate: f64,
    pub impact: AccountImpactDecl,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AccountExecutionDecl {
    pub benchmark: AccountBarBenchmark,
    pub cost: AccountCostDecl,
    pub minimum_rebalance_notional: f64,
    pub maximum_participation: f64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AccountDataAuthorityDecl {
    pub market_dataset: String,
    pub rule_catalog: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AccountBacktestRequest {
    pub ordered_opt_runs: Vec<OptRunId>,
    pub window: DateRange,
    pub research_cutoff: Timestamp,
    pub data: AccountDataAuthorityDecl,
    pub initial_cash: f64,
    pub execution: AccountExecutionDecl,
    pub max_dates: usize,
    pub max_assets: usize,
    pub max_cells: usize,
    pub max_fills: usize,
    pub max_artifact_bytes: usize,
    pub max_task_allocation_bytes: usize,
}

impl AccountBacktestRequest {
    pub fn validate(&self) -> Result<(), ExecError> {
        let window_end_micros = u64::from(self.window.end().days())
            .checked_add(1)
            .and_then(|days| days.checked_mul(86_400_000_000))
            .and_then(|next_day| next_day.checked_sub(1))
            .ok_or_else(|| invalid("account window end overflows Timestamp"))?;
        let has_duplicate = self.ordered_opt_runs.iter().enumerate().any(|(index, id)| {
            self.ordered_opt_runs[..index]
                .iter()
                .any(|prior| prior == id)
        });
        if self.ordered_opt_runs.is_empty()
            || has_duplicate
            || self.window.start() > self.window.end()
            || self.research_cutoff.micros() < window_end_micros
            || !self.initial_cash.is_finite()
            || self.initial_cash <= 0.0
            || self.data.market_dataset.trim().is_empty()
            || self.data.rule_catalog.trim().is_empty()
            || !valid_nonnegative(self.execution.minimum_rebalance_notional)
            || !self.execution.maximum_participation.is_finite()
            || !(0.0 < self.execution.maximum_participation
                && self.execution.maximum_participation <= 1.0)
            || [
                self.execution.cost.commission_rate,
                self.execution.cost.minimum_commission,
                self.execution.cost.fixed_fee_per_execution_event,
                self.execution.cost.sell_stamp_rate,
            ]
            .into_iter()
            .any(|value| !valid_nonnegative(value))
            || [
                self.max_dates,
                self.max_assets,
                self.max_cells,
                self.max_fills,
                self.max_artifact_bytes,
                self.max_task_allocation_bytes,
            ]
            .contains(&0)
        {
            return Err(invalid("invalid AccountBacktestRequest declaration"));
        }
        match self.execution.cost.impact {
            AccountImpactDecl::FlatBps { adverse_bps } => {
                if !valid_nonnegative(adverse_bps) {
                    return Err(ExecError::InvalidCost("invalid flat impact".into()));
                }
            }
            AccountImpactDecl::SquareRoot {
                half_spread_bps,
                kappa,
                volatility_ewma_span,
            } => {
                if !valid_nonnegative(half_spread_bps)
                    || !valid_nonnegative(kappa)
                    || volatility_ewma_span == 0
                {
                    return Err(ExecError::InvalidCost(
                        "invalid square-root impact declaration".into(),
                    ));
                }
            }
        }
        let declared_cells = self
            .max_dates
            .checked_mul(self.max_assets)
            .ok_or_else(|| ExecError::ResourceLimit("declared D*N overflows usize".into()))?;
        if declared_cells < self.max_cells {
            return Err(ExecError::ResourceLimit(
                "max_cells exceeds max_dates*max_assets".into(),
            ));
        }
        Ok(())
    }

    pub fn fingerprint(&self) -> Result<String, ExecError> {
        self.validate()?;
        hash_payload(REQUEST_CODEC, self)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AccountResidualReason {
    MinimumRebalance,
    BelowMinimumOrder,
    ParticipationCapacity,
    InsufficientCash,
    ResaleLocked,
    Suspended,
    LimitUpBuyOrCover,
    LimitDownSellOrShort,
    MissingOrInvalidBar,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(
    tag = "kind",
    content = "value",
    rename_all = "snake_case",
    deny_unknown_fields
)]
pub enum AccountResidualDisposition {
    RetryAt(TradingDate),
    ReplacedAt {
        replacement_date: TradingDate,
        replacement_opt_run: OptRunId,
        replacement_requested_quantity: f64,
    },
    Ending,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AccountResidualEvent {
    pub date: TradingDate,
    pub instrument: InstrumentId,
    pub requested_quantity: f64,
    pub filled_quantity: f64,
    pub residual_quantity: f64,
    pub reason: AccountResidualReason,
    pub disposition: AccountResidualDisposition,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AccountValuationMarkKind {
    CurrentReal,
    SuspendedLastReal,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AccountValuationMark {
    pub instrument: InstrumentId,
    pub quantity: f64,
    pub price: f64,
    pub source_date: TradingDate,
    pub kind: AccountValuationMarkKind,
    pub market_fingerprint: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AccountFillRecord {
    pub date: TradingDate,
    pub instrument: InstrumentId,
    pub requested_quantity: f64,
    pub filled_quantity: f64,
    pub benchmark_price: f64,
    pub fill_price: f64,
    pub participation: f64,
    pub commission: f64,
    pub stamp_tax: f64,
    pub fixed_fee: f64,
    pub impact_cost: f64,
    pub total_cost: f64,
    pub split_residual_quantity: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AccountDailySnapshot {
    pub date: TradingDate,
    pub cash: f64,
    pub position_market_value: f64,
    pub nav: f64,
    pub daily_return: f64,
    pub positions: Vec<(InstrumentId, f64)>,
    pub available_positions: Vec<(InstrumentId, f64)>,
    pub valuation_marks: Vec<AccountValuationMark>,
    pub deterministic_fingerprint: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AccountBacktestResourcePlan {
    pub dates: usize,
    pub warmup_dates: usize,
    pub assets: usize,
    pub books: usize,
    pub requested_cells: usize,
    pub warmup_cells: usize,
    pub fill_capacity: usize,
    pub residual_capacity: usize,
    pub dependency_edge_capacity: usize,
    pub request_owner_bytes: usize,
    pub market_owner_bytes: usize,
    pub rule_owner_bytes: usize,
    pub result_owner_bytes: usize,
    pub largest_encoding_scratch_bytes: usize,
    pub peak_live_bytes: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AccountBacktestDependencyKind {
    Request,
    Market,
    Rules,
    OptRun,
    Book,
    WeightArtifact,
    Producer,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AccountBacktestDependencyEdge {
    pub ordinal: u32,
    pub kind: AccountBacktestDependencyKind,
    pub from_commitment: String,
    pub to_id: String,
    pub to_codec: String,
    pub to_fingerprint: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AccountBacktestRecord {
    id: AccountBacktestId,
    semantic_commitment: String,
    request_fingerprint: String,
    request: AccountBacktestRequest,
    ordered_opt_runs: Vec<OptRunId>,
    ordered_book_fingerprints: Vec<String>,
    market_fingerprint: String,
    rule_fingerprint: String,
    fills: Vec<AccountFillRecord>,
    daily: Vec<AccountDailySnapshot>,
    residuals: Vec<AccountResidualEvent>,
    report: BacktestReport,
    resource_plan: AccountBacktestResourcePlan,
    dependency_edges: Vec<AccountBacktestDependencyEdge>,
    producer_code_hash: String,
}

impl AccountBacktestRecord {
    pub fn id(&self) -> &AccountBacktestId {
        &self.id
    }
    pub fn semantic_commitment(&self) -> &str {
        &self.semantic_commitment
    }
    pub fn request_fingerprint(&self) -> &str {
        &self.request_fingerprint
    }
    pub fn request(&self) -> &AccountBacktestRequest {
        &self.request
    }
    pub fn ordered_opt_runs(&self) -> &[OptRunId] {
        &self.ordered_opt_runs
    }
    pub fn ordered_book_fingerprints(&self) -> &[String] {
        &self.ordered_book_fingerprints
    }
    pub fn market_fingerprint(&self) -> &str {
        &self.market_fingerprint
    }
    pub fn rule_fingerprint(&self) -> &str {
        &self.rule_fingerprint
    }
    pub fn fills(&self) -> &[AccountFillRecord] {
        &self.fills
    }
    pub fn daily(&self) -> &[AccountDailySnapshot] {
        &self.daily
    }
    pub fn residuals(&self) -> &[AccountResidualEvent] {
        &self.residuals
    }
    pub fn report(&self) -> &BacktestReport {
        &self.report
    }
    pub fn resource_plan(&self) -> &AccountBacktestResourcePlan {
        &self.resource_plan
    }
    pub fn dependency_edges(&self) -> &[AccountBacktestDependencyEdge] {
        &self.dependency_edges
    }
    pub fn producer_code_hash(&self) -> &str {
        &self.producer_code_hash
    }

    pub fn codec() -> &'static str {
        RESULT_CODEC
    }

    pub fn validate_owner(&self) -> Result<(), ExecError> {
        self.request.validate()?;
        if self.request_fingerprint != self.request.fingerprint()?
            || self.ordered_opt_runs != self.request.ordered_opt_runs
            || self.ordered_book_fingerprints.len() != self.ordered_opt_runs.len()
            || self.market_fingerprint.len() != 64
            || self.rule_fingerprint.len() != 64
            || self.producer_code_hash.len() != 64
            || !is_hash(&self.semantic_commitment)
            || self
                .dependency_edges
                .iter()
                .any(|edge| edge.from_commitment != self.semantic_commitment)
        {
            return Err(ExecError::OwnerMismatch(
                "account backtest owner fields do not exact-join".into(),
            ));
        }
        let expected = derive_record_id(self)?;
        if expected != self.id {
            return Err(ExecError::OwnerMismatch(
                "account backtest id does not match complete owner".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AccountMatrixBook {
    pub opt_run_id: OptRunId,
    pub book_fingerprint: String,
    pub weight_artifact_id: String,
    pub research_scope_id: String,
    pub calendar_fingerprint: String,
    pub return_dataset_name: String,
    pub research_cutoff_micros: u64,
    pub source_name: String,
    pub source_configuration_fingerprint: String,
    pub opt_replay_phase_bytes: usize,
    pub date: TradingDate,
    pub instruments: Vec<InstrumentId>,
    pub weights: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
struct SemanticRecord<'a> {
    request_fingerprint: &'a str,
    request: &'a AccountBacktestRequest,
    ordered_opt_runs: &'a [OptRunId],
    ordered_book_fingerprints: &'a [String],
    market_fingerprint: &'a str,
    rule_fingerprint: &'a str,
    fills: &'a [AccountFillRecord],
    daily: &'a [AccountDailySnapshot],
    residuals: &'a [AccountResidualEvent],
    report: &'a BacktestReport,
    resource_plan: &'a AccountBacktestResourcePlan,
    producer_code_hash: &'a str,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
struct UnsignedRecord<'a> {
    semantic_commitment: &'a str,
    semantic: SemanticRecord<'a>,
    dependency_edges: &'a [AccountBacktestDependencyEdge],
}

fn semantic_view(record: &AccountBacktestRecord) -> SemanticRecord<'_> {
    SemanticRecord {
        request_fingerprint: &record.request_fingerprint,
        request: &record.request,
        ordered_opt_runs: &record.ordered_opt_runs,
        ordered_book_fingerprints: &record.ordered_book_fingerprints,
        market_fingerprint: &record.market_fingerprint,
        rule_fingerprint: &record.rule_fingerprint,
        fills: &record.fills,
        daily: &record.daily,
        residuals: &record.residuals,
        report: &record.report,
        resource_plan: &record.resource_plan,
        producer_code_hash: &record.producer_code_hash,
    }
}

fn derive_record_id(record: &AccountBacktestRecord) -> Result<AccountBacktestId, ExecError> {
    hash_payload(
        RESULT_CODEC,
        &UnsignedRecord {
            semantic_commitment: &record.semantic_commitment,
            semantic: semantic_view(record),
            dependency_edges: &record.dependency_edges,
        },
    )
    .map(AccountBacktestId)
}

fn producer_code_hash() -> String {
    let mut sink = Sha256Sink::new();
    let _ = sink.write_all(b"alfars.account-matrix-producer\0");
    let _ = sink.write_all(env!("CARGO_PKG_VERSION").as_bytes());
    let _ = sink.write_all(alfars_core::provenance::git_hash().as_bytes());
    let (_, digest) = sink.finish();
    Sha256Hex::<AccountDigestTag>::from_bytes(digest).into_inner()
}

fn logical_bytes<T: Serialize + ?Sized>(value: &T) -> Result<usize, ExecError> {
    alfars_core::codec::canonical_json::canonical_json_exact_len(value)
        .map_err(|_| ExecError::ResourceLimit("T3 logical carrier sizing overflow".into()))
}

fn checked_add(left: usize, right: usize, label: &str) -> Result<usize, ExecError> {
    left.checked_add(right)
        .ok_or_else(|| ExecError::ResourceLimit(format!("T3 {label} byte sum overflow")))
}

fn checked_mul(count: usize, unit: usize, label: &str) -> Result<usize, ExecError> {
    count
        .checked_mul(unit)
        .ok_or_else(|| ExecError::ResourceLimit(format!("T3 {label} byte product overflow")))
}

fn reserved_vec<T>(capacity: usize, label: &str) -> Result<Vec<T>, ExecError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(capacity)
        .map_err(|_| ExecError::ResourceLimit(format!("T3 {label} reservation failed")))?;
    Ok(values)
}

fn filled_vec<T: Clone>(capacity: usize, value: T, label: &str) -> Result<Vec<T>, ExecError> {
    let mut values = reserved_vec(capacity, label)?;
    values.resize(capacity, value);
    Ok(values)
}

fn fixed_hash() -> String {
    "0".repeat(64)
}

fn planned_result_live_bytes(
    request: &AccountBacktestRequest,
    market: &AccountMarketSnapshot,
    books: &[AccountMatrixBook],
    plan: &AccountBacktestResourcePlan,
) -> Result<usize, ExecError> {
    let hash = fixed_hash();
    let date = market.dates[0];
    let instrument = market.instruments[0];
    let fill = AccountFillRecord {
        date,
        instrument,
        requested_quantity: 0.0,
        filled_quantity: 0.0,
        benchmark_price: 0.0,
        fill_price: 0.0,
        participation: 0.0,
        commission: 0.0,
        stamp_tax: 0.0,
        fixed_fee: 0.0,
        impact_cost: 0.0,
        total_cost: 0.0,
        split_residual_quantity: 0.0,
    };
    let residual = AccountResidualEvent {
        date,
        instrument,
        requested_quantity: 0.0,
        filled_quantity: 0.0,
        residual_quantity: 0.0,
        reason: AccountResidualReason::ParticipationCapacity,
        disposition: AccountResidualDisposition::ReplacedAt {
            replacement_date: date,
            replacement_opt_run: books[0].opt_run_id.clone(),
            replacement_requested_quantity: 0.0,
        },
    };
    let mark = AccountValuationMark {
        instrument,
        quantity: 0.0,
        price: 0.0,
        source_date: date,
        kind: AccountValuationMarkKind::SuspendedLastReal,
        market_fingerprint: hash.clone(),
    };
    let daily = AccountDailySnapshot {
        date,
        cash: 0.0,
        position_market_value: 0.0,
        nav: 0.0,
        daily_return: 0.0,
        positions: Vec::new(),
        available_positions: Vec::new(),
        valuation_marks: Vec::new(),
        deterministic_fingerprint: hash.clone(),
    };
    let report = BacktestReport {
        dates: Vec::new(),
        annualized_return: 0.0,
        sharpe_ratio: 0.0,
        max_drawdown: 0.0,
        turnover: 0.0,
        weight_turnover: 0.0,
        win_rate: 0.0,
        calmar_ratio: 0.0,
        periods_per_year: 0.0,
    };
    let edge = AccountBacktestDependencyEdge {
        ordinal: 0,
        kind: AccountBacktestDependencyKind::WeightArtifact,
        from_commitment: hash.clone(),
        to_id: hash.clone(),
        to_codec: "alfars-account-backtest-request-v1".into(),
        to_fingerprint: hash.clone(),
    };
    let empty_plan = AccountBacktestResourcePlan {
        dates: 0,
        warmup_dates: 0,
        assets: 0,
        books: 0,
        requested_cells: 0,
        warmup_cells: 0,
        fill_capacity: 0,
        residual_capacity: 0,
        dependency_edge_capacity: 0,
        request_owner_bytes: 0,
        market_owner_bytes: 0,
        rule_owner_bytes: 0,
        result_owner_bytes: 0,
        largest_encoding_scratch_bytes: 0,
        peak_live_bytes: 0,
    };
    let base = AccountBacktestRecord {
        id: AccountBacktestId(hash.clone()),
        semantic_commitment: hash.clone(),
        request_fingerprint: hash.clone(),
        request: request.clone(),
        ordered_opt_runs: Vec::new(),
        ordered_book_fingerprints: Vec::new(),
        market_fingerprint: hash.clone(),
        rule_fingerprint: hash.clone(),
        fills: Vec::new(),
        daily: Vec::new(),
        residuals: Vec::new(),
        report,
        resource_plan: empty_plan,
        dependency_edges: Vec::new(),
        producer_code_hash: hash,
    };
    let tuple = logical_bytes(&(instrument, 0.0_f64))?;
    let daily_element = checked_add(
        logical_bytes(&daily)?,
        checked_add(
            checked_mul(plan.assets, tuple, "daily positions")?,
            checked_add(
                checked_mul(plan.assets, tuple, "daily available positions")?,
                checked_mul(plan.assets, logical_bytes(&mark)?, "daily marks")?,
                "daily nested vectors",
            )?,
            "daily nested vectors",
        )?,
        "daily element",
    )?;
    let mut total = logical_bytes(&base)?;
    total = checked_add(
        total,
        checked_mul(
            plan.books,
            logical_bytes(&books[0].opt_run_id)?,
            "ordered runs",
        )?,
        "result ordered runs",
    )?;
    total = checked_add(
        total,
        checked_mul(
            plan.books,
            logical_bytes(&fixed_hash())?,
            "Book fingerprints",
        )?,
        "result Book fingerprints",
    )?;
    total = checked_add(
        total,
        checked_mul(plan.fill_capacity, logical_bytes(&fill)?, "fills")?,
        "result fills",
    )?;
    total = checked_add(
        total,
        checked_mul(
            plan.residual_capacity,
            logical_bytes(&residual)?,
            "residuals",
        )?,
        "result residuals",
    )?;
    total = checked_add(
        total,
        checked_mul(plan.dates, daily_element, "daily owners")?,
        "result daily owners",
    )?;
    total = checked_add(
        total,
        checked_mul(plan.dates, logical_bytes(&date)?, "report dates")?,
        "result report dates",
    )?;
    checked_add(
        total,
        checked_mul(
            plan.dependency_edge_capacity,
            logical_bytes(&edge)?,
            "dependency edges",
        )?,
        "result dependency edges",
    )
}

fn planned_runtime_state_bytes(
    market: &AccountMarketSnapshot,
    plan: &AccountBacktestResourcePlan,
) -> Result<usize, ExecError> {
    let date = market.dates[0];
    let instrument = market.instruments[0];
    let f64_bytes = logical_bytes(&0.0_f64)?;
    let last_real_bytes = logical_bytes(&Some((date, 0.0_f64)))?;
    let pending = PendingResidual {
        event: AccountResidualEvent {
            date,
            instrument,
            requested_quantity: 0.0,
            filled_quantity: 0.0,
            residual_quantity: 0.0,
            reason: AccountResidualReason::ParticipationCapacity,
            disposition: AccountResidualDisposition::Ending,
        },
    };
    let option_pending_bytes = logical_bytes(&Some(pending.event))?;
    let ewma_bytes = std::mem::size_of::<EwmaState>();
    let reason_bytes = logical_bytes(&Some(AccountResidualReason::ParticipationCapacity))?;
    let mark = AccountValuationMark {
        instrument,
        quantity: 0.0,
        price: 0.0,
        source_date: date,
        kind: AccountValuationMarkKind::CurrentReal,
        market_fingerprint: fixed_hash(),
    };
    // Persistent vectors: positions, available, targets, last-real, pending,
    // EWMA.  Date scratch: opening marks, requested, proposed, buy quantities,
    // reasons, valuation marks and the two daily position projections.
    let per_asset = [
        f64_bytes,
        f64_bytes,
        f64_bytes,
        last_real_bytes,
        option_pending_bytes,
        ewma_bytes,
        f64_bytes,
        f64_bytes,
        f64_bytes,
        f64_bytes,
        reason_bytes,
        logical_bytes(&mark)?,
        logical_bytes(&(instrument, 0.0_f64))?,
        logical_bytes(&(instrument, 0.0_f64))?,
    ]
    .into_iter()
    .try_fold(0usize, |sum, value| {
        checked_add(sum, value, "per-asset state")
    })?;
    let vector_headers = checked_mul(14, std::mem::size_of::<Vec<()>>(), "state Vec headers")?;
    checked_add(
        vector_headers,
        checked_mul(plan.assets, per_asset, "runtime per-asset state")?,
        "runtime state",
    )
}

pub fn preflight_account_matrix_dimensions(
    request: &AccountBacktestRequest,
    dates: usize,
    warmup_dates: usize,
    instruments: &[InstrumentId],
    books: &[AccountMatrixBook],
) -> Result<(), ExecError> {
    request.validate()?;
    let assets = instruments.len();
    let cells = checked_mul(dates, assets, "pre-Data D*N")?;
    let warmup_cells = checked_mul(warmup_dates, assets, "pre-Data W*N")?;
    if dates == 0
        || assets == 0
        || dates > request.max_dates
        || assets > request.max_assets
        || cells > request.max_cells
        || cells > request.max_fills
        || books.len() != request.ordered_opt_runs.len()
    {
        return Err(ExecError::ResourceLimit(
            "T3 pre-Data dimensions exceed the declared cap".into(),
        ));
    }
    let market_cell_bytes = checked_add(
        checked_mul(6, std::mem::size_of::<Option<f64>>(), "market channels")?,
        std::mem::size_of::<TradableState>(),
        "market cell bytes",
    )?;
    let fixed_floor = [
        logical_bytes(request)?,
        logical_bytes(books)?,
        logical_bytes(instruments)?,
        checked_mul(cells, market_cell_bytes, "market D*N floor")?,
        checked_mul(
            warmup_cells,
            3 * std::mem::size_of::<Option<f64>>(),
            "market W*N floor",
        )?,
        checked_mul(
            assets,
            2 * std::mem::size_of::<Option<f64>>(),
            "market predecessor floor",
        )?,
        checked_mul(cells, std::mem::size_of::<u32>(), "rule D*N floor")?,
    ]
    .into_iter()
    .try_fold(0usize, |total, value| {
        checked_add(total, value, "pre-Data live-byte floor")
    })?;
    if fixed_floor > request.max_task_allocation_bytes {
        return Err(ExecError::ResourceLimit(
            "T3 pre-Data live-byte floor exceeds the task cap".into(),
        ));
    }
    Ok(())
}

pub fn plan_account_matrix(
    request: &AccountBacktestRequest,
    market: &AccountMarketSnapshot,
    rules: &AccountRuleSnapshot,
    books: &[AccountMatrixBook],
) -> Result<AccountBacktestResourcePlan, ExecError> {
    request.validate()?;
    market
        .validate_owner()
        .map_err(|error| invalid(format!("market owner: {error:?}")))?;
    rules
        .validate_owner()
        .map_err(|error| invalid(format!("rule owner: {error:?}")))?;
    if market.dates != rules.dates || market.instruments != rules.instruments {
        return Err(ExecError::OwnerMismatch(
            "market and rule owner axes differ".into(),
        ));
    }
    if books.is_empty()
        || !books.windows(2).all(|pair| pair[0].date < pair[1].date)
        || books.iter().any(|book| {
            book.book_fingerprint.len() != 64
                || book.weight_artifact_id.len() != 64
                || book.research_scope_id.len() != 64
                || book.calendar_fingerprint != market.calendar_fingerprint
                || book.research_scope_id != books[0].research_scope_id
                || book.return_dataset_name != market.market_dataset
                || book.research_cutoff_micros != market.research_cutoff_micros
                || book.source_name != market.source_name
                || book.source_configuration_fingerprint != market.source_configuration_fingerprint
                || book.opt_replay_phase_bytes == 0
                || book.instruments.len() != book.weights.len()
                || book.instruments.is_empty()
                || !book.instruments.windows(2).all(|pair| pair[0] < pair[1])
                || book
                    .weights
                    .iter()
                    .any(|weight| !weight.is_finite() || *weight < 0.0)
        })
    {
        return Err(ExecError::OwnerMismatch(
            "T3 Book owners do not exact-join one scope/calendar or canonical weights".into(),
        ));
    }
    let dates = market.dates.len();
    let assets = market.instruments.len();
    let requested_cells = dates
        .checked_mul(assets)
        .ok_or_else(|| ExecError::ResourceLimit("T3 D*N overflow".into()))?;
    let warmup_cells = market
        .warmup_dates
        .len()
        .checked_mul(assets)
        .ok_or_else(|| ExecError::ResourceLimit("T3 W*N overflow".into()))?;
    if dates > request.max_dates
        || assets > request.max_assets
        || requested_cells > request.max_cells
        || requested_cells > request.max_fills
        || books.len() != request.ordered_opt_runs.len()
    {
        return Err(ExecError::ResourceLimit(
            "T3 dimensions exceed the declared cap".into(),
        ));
    }
    let request_owner_bytes = logical_bytes(request)?;
    let market_owner_bytes = logical_bytes(market)?;
    let rule_owner_bytes = logical_bytes(rules)?;
    let fill_capacity = requested_cells;
    let residual_capacity = requested_cells
        .checked_mul(2)
        .ok_or_else(|| ExecError::ResourceLimit("T3 residual bound overflow".into()))?;
    let dependency_edge_capacity = 4usize
        .checked_add(
            books
                .len()
                .checked_mul(3)
                .ok_or_else(|| ExecError::ResourceLimit("T3 edge bound overflow".into()))?,
        )
        .ok_or_else(|| ExecError::ResourceLimit("T3 edge bound overflow".into()))?;
    let provisional = AccountBacktestResourcePlan {
        dates,
        warmup_dates: market.warmup_dates.len(),
        assets,
        books: books.len(),
        requested_cells,
        warmup_cells,
        fill_capacity,
        residual_capacity,
        dependency_edge_capacity,
        request_owner_bytes,
        market_owner_bytes,
        rule_owner_bytes,
        result_owner_bytes: 0,
        largest_encoding_scratch_bytes: 0,
        peak_live_bytes: 0,
    };
    let result_live_bytes = planned_result_live_bytes(request, market, books, &provisional)?;
    let book_roster_header = std::mem::size_of::<Vec<AccountMatrixBook>>();
    let restart_fixed_sources = [
        result_live_bytes,
        request_owner_bytes,
        market_owner_bytes,
        rule_owner_bytes,
        book_roster_header,
    ]
    .into_iter()
    .try_fold(0usize, |total, value| {
        checked_add(total, value, "Opt restart retained owners")
    })?;
    let mut prior_book_bytes = book_roster_header;
    let mut preparation_opt_peak = 0usize;
    let mut restart_opt_peak = 0usize;
    for book in books {
        let replay_with_prefix = checked_add(
            prior_book_bytes,
            book.opt_replay_phase_bytes,
            "Opt replay retained Book prefix",
        )?;
        preparation_opt_peak = preparation_opt_peak.max(checked_add(
            request_owner_bytes,
            replay_with_prefix,
            "Opt preparation replay peak",
        )?);
        restart_opt_peak = restart_opt_peak.max(checked_add(
            restart_fixed_sources,
            replay_with_prefix,
            "Opt restart replay peak",
        )?);
        prior_book_bytes = checked_add(
            prior_book_bytes,
            logical_bytes(book)?,
            "Opt replay Book prefix",
        )?;
    }
    let opt_replay_peak_bytes = preparation_opt_peak.max(restart_opt_peak);
    // JSON escaping is at most six bytes per UTF-8 source byte and finite f64
    // text is at most three times its eight-byte logical cell.  Six times the
    // complete logical owner plus fixed envelope headroom is therefore a
    // closed upper bound for the only materialized owner payload.
    let result_owner_bytes = checked_add(
        checked_mul(result_live_bytes, 6, "result JSON upper bound")?,
        512,
        "result JSON envelope",
    )?;
    let request_encoding = checked_add(json_len(request)?, 128, "request envelope")?;
    let market_encoding = checked_add(json_len(market)?, 128, "market envelope")?;
    let rule_encoding = checked_add(json_len(rules)?, 128, "rule envelope")?;
    let largest_encoding_scratch_bytes = request_encoding
        .max(market_encoding)
        .max(rule_encoding)
        .max(result_owner_bytes);
    let decoded_phase = |retained: usize, encoded: usize, inline: usize, label: &'static str| {
        let decoded_bound = checked_add(
            checked_mul(encoded, 16, label)?,
            inline,
            "decoded owner inline bytes",
        )?;
        checked_add(
            checked_add(retained, encoded, "checkpoint copy phase")?,
            checked_mul(decoded_bound, 2, "decode admission plus owner")?,
            "bounded checkpoint decode phase",
        )
    };
    let record_decode_peak = decoded_phase(
        0,
        result_owner_bytes,
        std::mem::size_of::<AccountBacktestRecord>(),
        "result decode bound",
    )?;
    let request_decode_peak = decoded_phase(
        result_live_bytes,
        request_encoding,
        std::mem::size_of::<AccountBacktestRequest>(),
        "request decode bound",
    )?;
    let market_decode_peak = decoded_phase(
        checked_add(
            result_live_bytes,
            request_owner_bytes,
            "restart record/request",
        )?,
        market_encoding,
        std::mem::size_of::<AccountMarketSnapshot>(),
        "market decode bound",
    )?;
    let rule_decode_peak = decoded_phase(
        checked_add(
            checked_add(
                result_live_bytes,
                request_owner_bytes,
                "restart record/request",
            )?,
            market_owner_bytes,
            "restart record/request/market",
        )?,
        rule_encoding,
        std::mem::size_of::<AccountRuleSnapshot>(),
        "rule decode bound",
    )?;
    let restart_owner_decode_peak = record_decode_peak
        .max(request_decode_peak)
        .max(market_decode_peak)
        .max(rule_decode_peak);
    // The sealed preparation stays live through execution/persistence.  Its
    // two derived identifiers are fixed SHA-256 hex strings and the resource
    // plan is an inline carrier.  Include that control state here rather than
    // treating it as cost-free orchestration metadata.
    let prepared_control_bytes = checked_add(
        checked_mul(
            2,
            checked_add(std::mem::size_of::<String>(), 64, "prepared id bytes")?,
            "prepared id pair",
        )?,
        std::mem::size_of::<AccountBacktestResourcePlan>(),
        "prepared resource-plan carrier",
    )?;
    let source_live_bytes = [
        request_owner_bytes,
        market_owner_bytes,
        rule_owner_bytes,
        logical_bytes(books)?,
        prepared_control_bytes,
    ]
    .into_iter()
    .try_fold(0usize, |sum, value| {
        checked_add(sum, value, "source owners")
    })?;
    let state_bytes = planned_runtime_state_bytes(market, &provisional)?;
    let runtime_output_bytes = result_live_bytes;
    let execution_peak = checked_add(
        checked_add(source_live_bytes, state_bytes, "execution source/state")?,
        runtime_output_bytes,
        "execution retained outputs",
    )?;
    let persistence_peak = checked_add(
        checked_add(
            source_live_bytes,
            result_live_bytes,
            "persistence source/result",
        )?,
        largest_encoding_scratch_bytes,
        "persistence encoding overlap",
    )?;
    let restart_peak = checked_add(
        checked_add(
            checked_add(source_live_bytes, state_bytes, "restart source/state")?,
            result_live_bytes,
            "restart loaded owner",
        )?,
        result_live_bytes,
        "restart recomputed owner",
    )?;
    let peak_live_bytes = execution_peak
        .max(persistence_peak)
        .max(restart_peak)
        .max(restart_owner_decode_peak)
        .max(opt_replay_peak_bytes);
    if request_encoding > request.max_artifact_bytes
        || market_encoding > request.max_artifact_bytes
        || rule_encoding > request.max_artifact_bytes
        || result_owner_bytes > request.max_artifact_bytes
        || peak_live_bytes > request.max_task_allocation_bytes
    {
        return Err(ExecError::ResourceLimit(
            "T3 owner or live-byte cap exceeded before execution".into(),
        ));
    }
    Ok(AccountBacktestResourcePlan {
        dates,
        warmup_dates: market.warmup_dates.len(),
        assets,
        books: books.len(),
        requested_cells,
        warmup_cells,
        fill_capacity,
        residual_capacity,
        dependency_edge_capacity,
        request_owner_bytes,
        market_owner_bytes,
        rule_owner_bytes,
        result_owner_bytes,
        largest_encoding_scratch_bytes,
        peak_live_bytes,
    })
}

#[derive(Clone, Copy, Default)]
struct EwmaState {
    mean: f64,
    variance: f64,
    count: usize,
}

impl EwmaState {
    fn update(&mut self, value: f64, alpha: f64) {
        let delta = value - self.mean;
        self.mean += alpha * delta;
        self.variance = (1.0 - alpha) * (self.variance + alpha * delta * delta);
        self.count += 1;
    }

    fn sigma(self) -> Result<f64, ExecError> {
        if self.count < 2 || !self.variance.is_finite() || self.variance < 0.0 {
            return Err(ExecError::InvalidCost(
                "square-root impact requires two finite strictly-prior returns".into(),
            ));
        }
        Ok(self.variance.sqrt())
    }
}

#[derive(Clone)]
struct Quote {
    fill_price: f64,
    commission: f64,
    stamp_tax: f64,
    fixed_fee: f64,
    impact_cost: f64,
    total_cost: f64,
    cash_delta: f64,
}

fn cost_quote(
    request: &AccountBacktestRequest,
    quantity: f64,
    vwap: f64,
    amount: f64,
    ewma: EwmaState,
) -> Result<Quote, ExecError> {
    if quantity == 0.0 {
        return Ok(Quote {
            fill_price: vwap,
            commission: 0.0,
            stamp_tax: 0.0,
            fixed_fee: 0.0,
            impact_cost: 0.0,
            total_cost: 0.0,
            cash_delta: 0.0,
        });
    }
    if !quantity.is_finite()
        || !vwap.is_finite()
        || vwap <= 0.0
        || !amount.is_finite()
        || amount <= 0.0
    {
        return Err(ExecError::InvalidCost("invalid T3 quote input".into()));
    }
    let benchmark_notional = quantity.abs() * vwap;
    let participation = benchmark_notional / amount;
    let impact_rate = match request.execution.cost.impact {
        AccountImpactDecl::FlatBps { adverse_bps } => adverse_bps / 10_000.0,
        AccountImpactDecl::SquareRoot {
            half_spread_bps,
            kappa,
            ..
        } => half_spread_bps / 10_000.0 + kappa * ewma.sigma()? * participation.sqrt(),
    };
    if !impact_rate.is_finite() || !(0.0..1.0).contains(&impact_rate) {
        return Err(ExecError::InvalidCost(
            "T3 adverse impact is outside [0,1)".into(),
        ));
    }
    let side = if quantity > 0.0 { 1.0 } else { -1.0 };
    let fill_price = vwap * (1.0 + side * impact_rate);
    let executed_notional = quantity.abs() * fill_price;
    let commission = request
        .execution
        .cost
        .minimum_commission
        .max(request.execution.cost.commission_rate * executed_notional);
    let fixed_fee = request.execution.cost.fixed_fee_per_execution_event;
    let stamp_tax = if quantity < 0.0 {
        request.execution.cost.sell_stamp_rate * executed_notional
    } else {
        0.0
    };
    let impact_cost = quantity.abs() * (fill_price - vwap).abs();
    let total_cost = commission + fixed_fee + stamp_tax + impact_cost;
    let cash_delta = if quantity > 0.0 {
        -(quantity * fill_price + commission + fixed_fee)
    } else {
        quantity.abs() * fill_price - commission - fixed_fee - stamp_tax
    };
    if [
        fill_price,
        executed_notional,
        commission,
        fixed_fee,
        stamp_tax,
        impact_cost,
        total_cost,
        cash_delta,
    ]
    .into_iter()
    .any(|value| !value.is_finite())
        || fill_price <= 0.0
        || [commission, fixed_fee, stamp_tax, impact_cost, total_cost]
            .into_iter()
            .any(|value| value < 0.0)
    {
        return Err(ExecError::InvalidCost("nonfinite T3 quote result".into()));
    }
    Ok(Quote {
        fill_price,
        commission,
        stamp_tax,
        fixed_fee,
        impact_cost,
        total_cost,
        cash_delta,
    })
}

fn daily_report(
    daily: &[AccountDailySnapshot],
    fills: &[AccountFillRecord],
) -> Result<BacktestReport, ExecError> {
    let mut returns = reserved_vec(daily.len(), "report returns")?;
    returns.extend(daily.iter().map(|row| row.daily_return));
    let periods_per_year = 252.0;
    let total = daily
        .last()
        .zip(daily.first())
        .map(|(last, first)| last.nav / first.nav * (1.0 + first.daily_return))
        .unwrap_or(1.0);
    let annualized_return = if returns.is_empty() || total <= 0.0 {
        0.0
    } else {
        total.powf(periods_per_year / returns.len() as f64) - 1.0
    };
    let mean = if returns.is_empty() {
        0.0
    } else {
        returns.iter().sum::<f64>() / returns.len() as f64
    };
    let variance = if returns.len() < 2 {
        0.0
    } else {
        returns.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / (returns.len() - 1) as f64
    };
    let sharpe_ratio = if variance > 0.0 {
        mean / variance.sqrt() * periods_per_year.sqrt()
    } else {
        0.0
    };
    let mut peak = 0.0_f64;
    let mut max_drawdown = 0.0_f64;
    for row in daily {
        peak = peak.max(row.nav);
        if peak > 0.0 {
            max_drawdown = max_drawdown.max(1.0 - row.nav / peak);
        }
    }
    let turnover = fills
        .iter()
        .map(|fill| fill.filled_quantity.abs() * fill.fill_price)
        .sum::<f64>();
    let mut report_dates = reserved_vec(daily.len(), "report dates")?;
    report_dates.extend(daily.iter().map(|row| row.date));
    Ok(BacktestReport {
        dates: report_dates,
        annualized_return,
        sharpe_ratio,
        max_drawdown,
        turnover,
        weight_turnover: 0.0,
        win_rate: if returns.is_empty() {
            0.0
        } else {
            returns.iter().filter(|r| **r > 0.0).count() as f64 / returns.len() as f64
        },
        calmar_ratio: if max_drawdown > 0.0 {
            annualized_return / max_drawdown
        } else {
            0.0
        },
        periods_per_year,
    })
}

fn cell_value(values: &[Option<f64>], cell: usize) -> Option<f64> {
    values.get(cell).copied().flatten()
}

fn execution_rule_at(
    rules: &AccountRuleSnapshot,
    date: TradingDate,
    instrument: InstrumentId,
) -> Result<&AccountExecutionRule, ExecError> {
    let date_index = rules.dates.binary_search(&date).map_err(|_| {
        invalid("rule lookup: account rule query date is absent from the frozen owner")
    })?;
    let asset_index = rules.instruments.binary_search(&instrument).map_err(|_| {
        invalid("rule lookup: account rule query instrument is absent from the frozen owner")
    })?;
    rules
        .rule_at(date_index, asset_index)
        .map_err(|error| invalid(format!("rule lookup: {error:?}")))
}

fn state_at(market: &AccountMarketSnapshot, cell: usize) -> TradableState {
    market.tradable_state[cell]
}

fn same_present_f64(left: Option<f64>, right: Option<f64>) -> bool {
    matches!((left, right), (Some(left), Some(right)) if left.to_bits() == right.to_bits())
}

#[derive(Clone)]
struct PendingResidual {
    event: AccountResidualEvent,
}

#[allow(
    clippy::too_many_arguments,
    reason = "quarantined T3 account-matrix execution entrypoint preserves existing L3/PyO3 signature"
)]
pub fn run_account_matrix(
    request: &AccountBacktestRequest,
    market: &AccountMarketSnapshot,
    rules: &AccountRuleSnapshot,
    books: &[AccountMatrixBook],
    resource_plan: AccountBacktestResourcePlan,
) -> Result<AccountBacktestRecord, ExecError> {
    let planned = plan_account_matrix(request, market, rules, books)?;
    if planned != resource_plan {
        return Err(ExecError::OwnerMismatch("T3 resource plan changed".into()));
    }
    if books.len() != request.ordered_opt_runs.len()
        || !books
            .iter()
            .zip(&request.ordered_opt_runs)
            .all(|(book, expected)| &book.opt_run_id == expected)
        || !books.windows(2).all(|pair| pair[0].date < pair[1].date)
    {
        return Err(ExecError::OwnerMismatch(
            "ordered Opt Book roster mismatch".into(),
        ));
    }
    for book in books {
        if book.instruments.len() != book.weights.len()
            || !book.instruments.windows(2).all(|pair| pair[0] < pair[1])
            || book
                .weights
                .iter()
                .any(|weight| !weight.is_finite() || *weight < 0.0)
            || (book.weights.iter().sum::<f64>() - 1.0).abs() > 1e-12
            || book.book_fingerprint.trim().is_empty()
            || book.weight_artifact_id.trim().is_empty()
        {
            return Err(ExecError::OwnerMismatch(
                "invalid committed Opt Book".into(),
            ));
        }
    }

    let dates = &market.dates;
    let assets = &market.instruments;
    let n = assets.len();
    let mut fills = reserved_vec(resource_plan.fill_capacity, "fill")?;
    let mut residuals = reserved_vec(resource_plan.residual_capacity, "residual")?;
    let mut daily = reserved_vec(resource_plan.dates, "daily")?;
    let mut positions = filled_vec(n, 0.0, "position")?;
    let mut available = filled_vec(n, 0.0, "available-position")?;
    let mut targets = filled_vec(n, 0.0, "target")?;
    let mut cash = request.initial_cash;
    let mut prior_close_nav = request.initial_cash;
    let mut last_real = filled_vec(n, None::<(TradingDate, f64)>, "last-real mark")?;
    let mut pending = filled_vec(n, None::<PendingResidual>, "pending residual")?;
    let mut active_book: Option<&AccountMatrixBook> = None;
    let mut book_cursor = 0usize;
    let alpha = match request.execution.cost.impact {
        AccountImpactDecl::SquareRoot {
            volatility_ewma_span,
            ..
        } => 2.0 / (volatility_ewma_span as f64 + 1.0),
        AccountImpactDecl::FlatBps { .. } => 0.0,
    };
    let mut ewma = filled_vec(n, EwmaState::default(), "EWMA state")?;
    if alpha > 0.0 {
        for w in 0..market.warmup_dates.len() {
            for (asset, state) in ewma.iter_mut().enumerate() {
                let cell = w * n + asset;
                if let (Some(close), Some(previous)) = (
                    cell_value(&market.warmup_close, cell),
                    cell_value(&market.warmup_previous_close, cell),
                ) {
                    state.update(close / previous - 1.0, alpha);
                }
            }
        }
    }

    for (date_index, date) in dates.iter().copied().enumerate() {
        available.clone_from(&positions);
        let next_book = books.get(book_cursor).filter(|book| book.date == date);

        for asset in 0..n {
            let newly_targeted = next_book.is_some_and(|book| {
                book.instruments
                    .binary_search(&assets[asset])
                    .ok()
                    .is_some_and(|index| book.weights[index] > 0.0)
            });
            let cell = date_index * n + asset;
            let state = state_at(market, cell);
            if newly_targeted
                && matches!(
                    state,
                    TradableState::OutsideParticipation | TradableState::Delisted
                )
            {
                return Err(invalid(
                    "new Opt target is outside participation or already delisted",
                ));
            }
            let prior_factor = if date_index == 0 {
                if market.warmup_dates.is_empty() {
                    market.predecessor_adjustment_factor[asset]
                } else {
                    let prior = (market.warmup_dates.len() - 1) * n + asset;
                    market.warmup_adjustment_factor[prior]
                }
            } else {
                let prior = (date_index - 1) * n + asset;
                cell_value(&market.adjustment_factor, prior)
            };
            let lineage_changed =
                !same_present_f64(prior_factor, cell_value(&market.adjustment_factor, cell));
            if lineage_changed
                && (positions[asset] != 0.0
                    || targets[asset] != 0.0
                    || pending[asset].is_some()
                    || newly_targeted)
            {
                return Err(invalid(
                    "affected account state requires the deferred corporate-action owner",
                ));
            }
        }

        let mut opening_marks = filled_vec(n, 0.0, "opening mark")?;
        for asset in 0..n {
            let cell = date_index * n + asset;
            let state = state_at(market, cell);
            let newly_targeted = next_book.is_some_and(|book| {
                book.instruments
                    .binary_search(&assets[asset])
                    .ok()
                    .is_some_and(|index| book.weights[index] > 0.0)
            });
            let needs_opening_price = positions[asset] != 0.0
                || targets[asset] != 0.0
                || pending[asset].is_some()
                || newly_targeted;
            opening_marks[asset] = match state {
                _ if !needs_opening_price => 0.0,
                TradableState::Suspended if positions[asset] == 0.0 => {
                    cell_value(&market.previous_close, cell).ok_or_else(|| {
                        invalid("suspended new target lacks its predecessor close")
                    })?
                }
                TradableState::Suspended => last_real[asset]
                    .map(|(_, price)| price)
                    .ok_or_else(|| invalid("suspended holding has no prior real mark"))?,
                TradableState::Normal | TradableState::LimitUp | TradableState::LimitDown => {
                    cell_value(&market.previous_close, cell)
                        .ok_or_else(|| invalid("held/target cell lacks previous close"))?
                }
                TradableState::Delisted | TradableState::OutsideParticipation => {
                    if positions[asset] != 0.0 || targets[asset] != 0.0 || pending[asset].is_some()
                    {
                        return Err(invalid("outside/delisted nonzero account state"));
                    }
                    0.0
                }
            };
        }
        let opening_nav = cash
            + positions
                .iter()
                .zip(&opening_marks)
                .map(|(q, p)| q * p)
                .sum::<f64>();
        if !opening_nav.is_finite() || opening_nav <= 0.0 {
            return Err(invalid("nonpositive opening account NAV"));
        }

        if let Some(book) = next_book {
            let mut mapped = filled_vec(n, 0.0, "Book-to-account projection")?;
            for (instrument, weight) in book.instruments.iter().zip(&book.weights) {
                let index = assets.binary_search(instrument).map_err(|_| {
                    ExecError::OwnerMismatch("Book asset absent from account union axis".into())
                })?;
                mapped[index] = *weight;
            }
            for asset in 0..n {
                let rule = execution_rule_at(rules, date, assets[asset])?;
                let raw = if opening_marks[asset] > 0.0 {
                    mapped[asset] * opening_nav / opening_marks[asset]
                } else {
                    0.0
                };
                targets[asset] = alfars_portfolio::floor_quantity(
                    raw,
                    rule.minimum_order_quantity(),
                    rule.order_quantity_increment(),
                );
            }
            active_book = Some(book);
            book_cursor += 1;
        }

        for asset in 0..n {
            if let Some(previous) = pending[asset].take() {
                let mut event = previous.event;
                event.disposition = if let Some(book) = next_book {
                    AccountResidualDisposition::ReplacedAt {
                        replacement_date: date,
                        replacement_opt_run: book.opt_run_id.clone(),
                        replacement_requested_quantity: targets[asset] - positions[asset],
                    }
                } else {
                    AccountResidualDisposition::RetryAt(date)
                };
                residuals.push(event);
            }
        }

        let mut requested = reserved_vec(n, "requested quantity")?;
        requested.extend(
            targets
                .iter()
                .zip(&positions)
                .map(|(target, position)| target - position),
        );
        let mut proposed = filled_vec(n, 0.0, "proposed quantity")?;
        let mut reasons = filled_vec(n, None::<AccountResidualReason>, "residual reason")?;
        for asset in 0..n {
            let delta = requested[asset];
            if delta.abs() <= 1e-12 {
                requested[asset] = 0.0;
                continue;
            }
            let cell = date_index * n + asset;
            let state = state_at(market, cell);
            let vwap = cell_value(&market.vwap, cell);
            let amount = cell_value(&market.raw_amount_cny, cell);
            let rule = execution_rule_at(rules, date, assets[asset])?;
            let state_reason = match state {
                TradableState::Suspended => Some(AccountResidualReason::Suspended),
                TradableState::LimitUp if delta > 0.0 => {
                    Some(AccountResidualReason::LimitUpBuyOrCover)
                }
                TradableState::LimitDown if delta < 0.0 => {
                    Some(AccountResidualReason::LimitDownSellOrShort)
                }
                TradableState::Delisted | TradableState::OutsideParticipation => {
                    return Err(invalid(
                        "required trade is outside participation or delisted",
                    ));
                }
                _ => None,
            };
            if let Some(reason) = state_reason {
                reasons[asset] = Some(reason);
                continue;
            }
            let (Some(vwap), Some(amount)) = (vwap, amount) else {
                reasons[asset] = Some(AccountResidualReason::MissingOrInvalidBar);
                continue;
            };
            if delta.abs() * vwap < request.execution.minimum_rebalance_notional {
                reasons[asset] = Some(AccountResidualReason::MinimumRebalance);
                continue;
            }
            let minimum = rule.minimum_order_quantity();
            let full_exit = delta < 0.0
                && targets[asset] == 0.0
                && delta.abs() == positions[asset]
                && delta.abs() < minimum
                && rule.odd_lot_sell_only_full_exit();
            if delta.abs() < minimum && !full_exit {
                reasons[asset] = Some(AccountResidualReason::BelowMinimumOrder);
                continue;
            }
            let cap_raw = request.execution.maximum_participation * amount / vwap;
            let cap = alfars_portfolio::floor_quantity(
                cap_raw,
                rule.minimum_order_quantity(),
                rule.order_quantity_increment(),
            );
            let mut quantity = if full_exit && delta.abs() <= cap_raw + 1e-12 {
                delta
            } else {
                delta.signum()
                    * alfars_portfolio::floor_quantity(
                        delta.abs().min(cap),
                        rule.minimum_order_quantity(),
                        rule.order_quantity_increment(),
                    )
            };
            if delta < 0.0 && quantity.abs() > available[asset] {
                quantity = -alfars_portfolio::floor_quantity(
                    available[asset],
                    rule.minimum_order_quantity(),
                    rule.order_quantity_increment(),
                );
                reasons[asset] = Some(AccountResidualReason::ResaleLocked);
            }
            if reasons[asset].is_none() && (quantity == 0.0 || quantity.abs() + 1e-12 < delta.abs())
            {
                reasons[asset] = Some(AccountResidualReason::ParticipationCapacity);
            }
            proposed[asset] = quantity;
        }

        for asset in 0..n {
            if proposed[asset] >= 0.0 {
                continue;
            }
            let cell = date_index * n + asset;
            let vwap = cell_value(&market.vwap, cell).ok_or_else(|| invalid("sell lacks VWAP"))?;
            let amount = cell_value(&market.raw_amount_cny, cell)
                .ok_or_else(|| invalid("sell lacks amount"))?;
            let quote = cost_quote(request, proposed[asset], vwap, amount, ewma[asset])?;
            cash += quote.cash_delta;
            positions[asset] += proposed[asset];
            available[asset] += proposed[asset];
            append_fill(
                &mut fills,
                date,
                assets[asset],
                requested[asset],
                proposed[asset],
                (vwap, amount),
                &quote,
            );
        }

        let mut buy_quantities = reserved_vec(n, "buy quantity")?;
        buy_quantities.extend_from_slice(&proposed);
        let full_need = (0..n)
            .filter(|asset| buy_quantities[*asset] > 0.0)
            .try_fold(0.0, |need, asset| {
                let cell = date_index * n + asset;
                let vwap =
                    cell_value(&market.vwap, cell).ok_or_else(|| invalid("buy lacks VWAP"))?;
                let amount = cell_value(&market.raw_amount_cny, cell)
                    .ok_or_else(|| invalid("buy lacks amount"))?;
                let quote = cost_quote(request, buy_quantities[asset], vwap, amount, ewma[asset])?;
                Ok::<_, ExecError>(need - quote.cash_delta)
            })?;
        if full_need > cash + 1e-12 {
            let scale = (cash / full_need).clamp(0.0, 1.0);
            for asset in 0..n {
                if buy_quantities[asset] > 0.0 {
                    let rule = execution_rule_at(rules, date, assets[asset])?;
                    let scaled = alfars_portfolio::floor_quantity(
                        buy_quantities[asset] * scale,
                        rule.minimum_order_quantity(),
                        rule.order_quantity_increment(),
                    );
                    if scaled + 1e-12 < buy_quantities[asset] {
                        reasons[asset].get_or_insert(AccountResidualReason::InsufficientCash);
                    }
                    buy_quantities[asset] = scaled;
                }
            }
        }
        loop {
            let need = (0..n)
                .filter(|asset| buy_quantities[*asset] > 0.0)
                .try_fold(0.0, |need, asset| {
                    let cell = date_index * n + asset;
                    let vwap =
                        cell_value(&market.vwap, cell).ok_or_else(|| invalid("buy lacks VWAP"))?;
                    let amount = cell_value(&market.raw_amount_cny, cell)
                        .ok_or_else(|| invalid("buy lacks amount"))?;
                    let quote =
                        cost_quote(request, buy_quantities[asset], vwap, amount, ewma[asset])?;
                    Ok::<_, ExecError>(need - quote.cash_delta)
                })?;
            if need <= cash + 1e-12 {
                break;
            }
            let Some(asset) = (0..n).rev().find(|asset| buy_quantities[*asset] > 0.0) else {
                break;
            };
            let rule = execution_rule_at(rules, date, assets[asset])?;
            let reduced = buy_quantities[asset] - rule.order_quantity_increment();
            buy_quantities[asset] = if reduced + 1e-12 < rule.minimum_order_quantity() {
                0.0
            } else {
                reduced
            };
            reasons[asset].get_or_insert(AccountResidualReason::InsufficientCash);
        }
        for asset in 0..n {
            if buy_quantities[asset] <= 0.0 {
                continue;
            }
            let cell = date_index * n + asset;
            let vwap = cell_value(&market.vwap, cell).ok_or_else(|| invalid("buy lacks VWAP"))?;
            let amount = cell_value(&market.raw_amount_cny, cell)
                .ok_or_else(|| invalid("buy lacks amount"))?;
            let quote = cost_quote(request, buy_quantities[asset], vwap, amount, ewma[asset])?;
            cash += quote.cash_delta;
            positions[asset] += buy_quantities[asset];
            append_fill(
                &mut fills,
                date,
                assets[asset],
                requested[asset],
                buy_quantities[asset],
                (vwap, amount),
                &quote,
            );
        }

        for asset in 0..n {
            let filled = if proposed[asset] < 0.0 {
                proposed[asset]
            } else {
                buy_quantities[asset].max(0.0)
            };
            let remainder = requested[asset] - filled;
            if remainder.abs() > 1e-12 {
                pending[asset] = Some(PendingResidual {
                    event: AccountResidualEvent {
                        date,
                        instrument: assets[asset],
                        requested_quantity: requested[asset],
                        filled_quantity: filled,
                        residual_quantity: remainder,
                        reason: reasons[asset]
                            .unwrap_or(AccountResidualReason::ParticipationCapacity),
                        disposition: AccountResidualDisposition::Ending,
                    },
                });
            }
        }

        if cash < -1e-12
            || positions.iter().any(|q| *q < -1e-12)
            || available.iter().any(|q| *q < -1e-12)
        {
            return Err(invalid("T3 cash/position reconciliation became negative"));
        }
        if cash < 0.0 {
            cash = 0.0;
        }
        for q in positions.iter_mut().chain(available.iter_mut()) {
            if *q < 0.0 {
                *q = 0.0;
            }
        }

        let mut marks = reserved_vec(n, "valuation mark")?;
        let mut position_market_value = 0.0;
        for asset in 0..n {
            let cell = date_index * n + asset;
            let state = state_at(market, cell);
            let (source_date, price, kind) = match state {
                TradableState::Suspended if positions[asset] == 0.0 => {
                    (date, 0.0, AccountValuationMarkKind::CurrentReal)
                }
                TradableState::Suspended => {
                    let (source_date, price) = last_real[asset]
                        .ok_or_else(|| invalid("suspended close lacks last-real mark"))?;
                    (
                        source_date,
                        price,
                        AccountValuationMarkKind::SuspendedLastReal,
                    )
                }
                TradableState::Normal | TradableState::LimitUp | TradableState::LimitDown => {
                    if positions[asset] == 0.0 {
                        if let Some(price) = cell_value(&market.close, cell) {
                            last_real[asset] = Some((date, price));
                            (date, price, AccountValuationMarkKind::CurrentReal)
                        } else {
                            (date, 0.0, AccountValuationMarkKind::CurrentReal)
                        }
                    } else {
                        let price = cell_value(&market.close, cell)
                            .ok_or_else(|| invalid("held current-real close is absent"))?;
                        last_real[asset] = Some((date, price));
                        (date, price, AccountValuationMarkKind::CurrentReal)
                    }
                }
                TradableState::Delisted | TradableState::OutsideParticipation => {
                    (date, 0.0, AccountValuationMarkKind::CurrentReal)
                }
            };
            position_market_value += positions[asset] * price;
            marks.push(AccountValuationMark {
                instrument: assets[asset],
                quantity: positions[asset],
                price,
                source_date,
                kind,
                market_fingerprint: market.fingerprint().to_string(),
            });
        }
        let nav = cash + position_market_value;
        let daily_return = nav / prior_close_nav - 1.0;
        if !nav.is_finite() || nav <= 0.0 || !daily_return.is_finite() {
            return Err(invalid("invalid closing account NAV"));
        }
        let mut position_projection = reserved_vec(n, "daily position projection")?;
        position_projection.extend(assets.iter().copied().zip(positions.iter().copied()));
        let mut available_projection = reserved_vec(n, "daily available projection")?;
        available_projection.extend(assets.iter().copied().zip(available.iter().copied()));
        let mut snapshot = AccountDailySnapshot {
            date,
            cash,
            position_market_value,
            nav,
            daily_return,
            positions: position_projection,
            available_positions: available_projection,
            valuation_marks: marks,
            deterministic_fingerprint: String::new(),
        };
        snapshot.deterministic_fingerprint = hash_payload("alfars-account-daily-v1", &snapshot)?;
        daily.push(snapshot);
        prior_close_nav = nav;
        if alpha > 0.0 {
            for (asset, state) in ewma.iter_mut().enumerate() {
                let cell = date_index * n + asset;
                if let (Some(close), Some(previous)) = (
                    cell_value(&market.close, cell),
                    cell_value(&market.previous_close, cell),
                ) {
                    state.update(close / previous - 1.0, alpha);
                }
            }
        }
    }
    for event in pending.into_iter().flatten() {
        residuals.push(event.event);
    }
    if book_cursor != books.len() || active_book.is_none() {
        return Err(ExecError::OwnerMismatch(
            "not every ordered Book was executed".into(),
        ));
    }

    let report = daily_report(&daily, &fills)?;
    let request_fingerprint = request.fingerprint()?;
    let mut ordered_opt_runs = reserved_vec(books.len(), "ordered OptRun ids")?;
    ordered_opt_runs.extend(books.iter().map(|book| book.opt_run_id.clone()));
    let mut ordered_book_fingerprints = reserved_vec(books.len(), "ordered Book fingerprints")?;
    ordered_book_fingerprints.extend(books.iter().map(|book| book.book_fingerprint.clone()));
    let producer_code_hash = producer_code_hash();
    let semantic = SemanticRecord {
        request_fingerprint: &request_fingerprint,
        request,
        ordered_opt_runs: &ordered_opt_runs,
        ordered_book_fingerprints: &ordered_book_fingerprints,
        market_fingerprint: market.fingerprint(),
        rule_fingerprint: rules.fingerprint(),
        fills: &fills,
        daily: &daily,
        residuals: &residuals,
        report: &report,
        resource_plan: &resource_plan,
        producer_code_hash: &producer_code_hash,
    };
    let semantic_commitment = hash_payload("alfars-account-backtest-semantic-v1", &semantic)?;
    let mut dependency_edges =
        reserved_vec(resource_plan.dependency_edge_capacity, "dependency edge")?;
    let mut add_edge = |kind, to_id: String, to_codec: String, to_fingerprint: String| {
        dependency_edges.push(AccountBacktestDependencyEdge {
            ordinal: dependency_edges.len() as u32,
            kind,
            from_commitment: semantic_commitment.clone(),
            to_id,
            to_codec,
            to_fingerprint,
        });
    };
    add_edge(
        AccountBacktestDependencyKind::Request,
        request_fingerprint.clone(),
        REQUEST_CODEC.into(),
        request_fingerprint.clone(),
    );
    add_edge(
        AccountBacktestDependencyKind::Market,
        market.fingerprint().into(),
        AccountMarketSnapshot::codec().into(),
        market.fingerprint().into(),
    );
    add_edge(
        AccountBacktestDependencyKind::Rules,
        rules.fingerprint().into(),
        AccountRuleSnapshot::codec().into(),
        rules.fingerprint().into(),
    );
    for book in books {
        add_edge(
            AccountBacktestDependencyKind::OptRun,
            book.opt_run_id.as_str().into(),
            "alfars-opt-run-v1".into(),
            book.opt_run_id.as_str().into(),
        );
        add_edge(
            AccountBacktestDependencyKind::Book,
            book.book_fingerprint.clone(),
            "alfars-opt-book-v1".into(),
            book.book_fingerprint.clone(),
        );
        add_edge(
            AccountBacktestDependencyKind::WeightArtifact,
            book.weight_artifact_id.clone(),
            "alfars-opt-weight-v1".into(),
            book.weight_artifact_id.clone(),
        );
    }
    add_edge(
        AccountBacktestDependencyKind::Producer,
        producer_code_hash.clone(),
        "alfars-build-provenance-v1".into(),
        producer_code_hash.clone(),
    );
    let mut record = AccountBacktestRecord {
        id: AccountBacktestId(String::new()),
        semantic_commitment,
        request_fingerprint,
        request: request.clone(),
        ordered_opt_runs,
        ordered_book_fingerprints,
        market_fingerprint: market.fingerprint().into(),
        rule_fingerprint: rules.fingerprint().into(),
        fills,
        daily,
        residuals,
        report,
        resource_plan,
        dependency_edges,
        producer_code_hash,
    };
    record.id = derive_record_id(&record)?;
    record.validate_owner()?;
    let encoded_owner_bytes = checked_add(json_len(&record)?, 128, "result envelope")?;
    if encoded_owner_bytes > record.resource_plan.result_owner_bytes
        || encoded_owner_bytes > record.resource_plan.largest_encoding_scratch_bytes
        || encoded_owner_bytes > record.request.max_artifact_bytes
    {
        return Err(ExecError::ResourceLimit(
            "T3 result owner exceeds its pre-execution encoding reservation".into(),
        ));
    }
    Ok(record)
}

fn append_fill(
    fills: &mut Vec<AccountFillRecord>,
    date: TradingDate,
    instrument: InstrumentId,
    requested: f64,
    filled: f64,
    bar: (f64, f64),
    quote: &Quote,
) {
    let (vwap, amount) = bar;
    fills.push(AccountFillRecord {
        date,
        instrument,
        requested_quantity: requested,
        filled_quantity: filled,
        benchmark_price: vwap,
        fill_price: quote.fill_price,
        participation: filled.abs() * vwap / amount,
        commission: quote.commission,
        stamp_tax: quote.stamp_tax,
        fixed_fee: quote.fixed_fee,
        impact_cost: quote.impact_cost,
        total_cost: quote.total_cost,
        split_residual_quantity: requested - filled,
    });
}

#[cfg(test)]
pub(crate) use tests::synthetic_account_test_owners;

#[cfg(test)]
mod tests {
    use super::*;
    use alfars_core::time::Date;

    pub(crate) fn synthetic_account_test_owners(
        warmup_span: usize,
    ) -> (AccountMarketSnapshot, AccountRuleSnapshot) {
        use alfars_data::legacy::execution::{
            AccountExecutionRule, SaleProceedsBuyingPower, SecurityResaleAvailability,
        };
        use alfars_data::legacy::research::{
            SourceRevision, SourceVersion, StableCalendarVersion, StablePanelInputVersion,
            StablePanelVersion, StablePriceBasis,
        };

        let d = |y, m, day| TradingDate::from(Date::from_civil(y, m, day).expect("valid date"));
        let predecessor_date = d(2026, 7, 28);
        let all_warmup = [d(2026, 7, 29), d(2026, 7, 30), d(2026, 7, 31)];
        let warmup_dates = all_warmup[all_warmup.len().saturating_sub(warmup_span)..].to_vec();
        let dates = vec![d(2026, 8, 3), d(2026, 8, 4), d(2026, 8, 5)];
        let instruments = vec![InstrumentId::new(1001), InstrumentId::new(1002)];
        let cutoff = Timestamp::from_civil_utc(2026, 8, 27, 23, 59, 59, 999_999)
            .expect("valid cutoff")
            .micros();
        let hex = |ch: &str| ch.repeat(64);

        let full_warmup_close = [
            Some(10.2),
            Some(19.8),
            Some(10.0),
            Some(20.4),
            Some(10.5),
            Some(20.0),
        ];
        let full_warmup_prev = [
            Some(10.0),
            Some(20.0),
            Some(10.2),
            Some(19.8),
            Some(10.0),
            Some(20.4),
        ];
        let skip_cells = (all_warmup.len().saturating_sub(warmup_span)) * 2;
        let warmup_close = full_warmup_close[skip_cells..].to_vec();
        let warmup_previous_close = full_warmup_prev[skip_cells..].to_vec();
        let warmup_adjustment_factor = vec![Some(1.0); warmup_close.len()];
        let predecessor_close = if warmup_dates.is_empty() {
            vec![Some(10.5), Some(20.0)]
        } else if skip_cells == 0 {
            vec![Some(10.0), Some(20.0)]
        } else {
            vec![
                full_warmup_close[skip_cells - 2],
                full_warmup_close[skip_cells - 1],
            ]
        };

        let vwap = vec![
            Some(10.625),
            Some(20.25),
            Some(10.875),
            Some(20.25),
            Some(11.125),
            Some(20.25),
        ];
        let vol = vec![
            Some(10_000_000.0),
            Some(8_000_000.0),
            Some(10_000_000.0),
            Some(8_000_000.0),
            Some(10_000_000.0),
            Some(8_000_000.0),
        ];
        let amount: Vec<Option<f64>> = vwap
            .iter()
            .zip(&vol)
            .map(|(p, v)| p.zip(*v).map(|(a, b)| a * b))
            .collect();

        let make_input = |inst: InstrumentId| StablePanelInputVersion {
            instrument: inst,
            fields: vec![
                "adj_factor".into(),
                "amount".into(),
                "close".into(),
                "pre_close".into(),
                "vol".into(),
            ],
            source: SourceVersion {
                role: "stock_1d".into(),
                current: SourceRevision {
                    dataset_key: "stock_1d".into(),
                    sequence: 0,
                    predecessor_fingerprint: None,
                    source_schema_major: 1,
                    source_schema_minor: 0,
                    created_at_micros: 1,
                    content_fingerprint: hex("4"),
                },
                predecessors: Vec::new(),
                lineage_fingerprint: hex("5"),
            },
        };
        let panel_version = StablePanelVersion {
            schema_version: "panel-version.v1".into(),
            market: "CN".into(),
            frequency_code: "1d".into(),
            fields: vec!["close".into()],
            dates: dates.clone(),
            instruments: instruments.clone(),
            inputs: instruments.iter().copied().map(make_input).collect(),
            as_of_micros: cutoff,
            calendar: StableCalendarVersion {
                source_name: "synthetic-cn-cal".into(),
                market: "CN".into(),
                calendar_kind: "trading".into(),
                version_code: "official".into(),
                published_at_micros: 1,
                rule_schema: "calendar.v1".into(),
                content_fingerprint: hex("3"),
            },
            universe: None,
            participation_fingerprint: None,
            price_basis: StablePriceBasis::Raw,
            security_code_history: None,
            methodology_version: Some("account-market.v2".into()),
            fingerprint: hex("7"),
        };

        let mut market = AccountMarketSnapshot {
            source_name: "synthetic-stock-1d".into(),
            market_dataset: "stock_1d".into(),
            source_configuration_fingerprint: hex("1"),
            source_product_fingerprints: vec![("stock_1d".into(), hex("2"))],
            research_cutoff_micros: cutoff,
            calendar_fingerprint: hex("3"),
            predecessor_date,
            predecessor_close,
            predecessor_adjustment_factor: vec![Some(1.0), Some(1.0)],
            warmup_dates,
            warmup_close,
            warmup_previous_close,
            warmup_adjustment_factor,
            dates: dates.clone(),
            instruments: instruments.clone(),
            close: vec![
                Some(10.8),
                Some(20.5),
                Some(11.0),
                Some(20.0),
                Some(11.2),
                Some(20.4),
            ],
            previous_close: vec![
                Some(10.5),
                Some(20.0),
                Some(10.8),
                Some(20.5),
                Some(11.0),
                Some(20.0),
            ],
            vwap,
            raw_amount_cny: amount,
            raw_volume_shares: vol,
            adjustment_factor: vec![Some(1.0); 6],
            tradable_state: vec![TradableState::Normal; 6],
            panel_versions: vec![panel_version],
            state_fingerprint: String::new(),
            deterministic_fingerprint: String::new(),
        };
        market.state_fingerprint = market
            .computed_state_fingerprint()
            .expect("synthetic state fingerprint");
        market.deterministic_fingerprint = market
            .computed_fingerprint()
            .expect("synthetic market fingerprint");
        market.validate_owner().expect("synthetic market validates");

        let doc_url = "https://example.invalid/cn-cash-equity-v1".to_string();
        let doc_sha = hex("a");
        let rule = AccountExecutionRule {
            venue: "SZSE".into(),
            security_type: "equity".into(),
            board: "Main".into(),
            minimum_order_quantity: 100,
            order_quantity_increment: 100,
            odd_lot_sell_only_full_exit: true,
            security_resale_availability: SecurityResaleAvailability::NextTradingSession,
            sale_proceeds_buying_power: SaleProceedsBuyingPower::SameSession,
            effective_from: dates[0],
            effective_to: None,
            published_at_micros: 1,
            source_url: doc_url.clone(),
            source_sha256: doc_sha.clone(),
        };
        let mut rules = AccountRuleSnapshot {
            rule_catalog: "cn_cash_equity_v1".into(),
            catalog_format: "alfars-account-rule-catalog-v1".into(),
            catalog_configuration_fingerprint: hex("8"),
            catalog_content_fingerprint: hex("9"),
            research_cutoff_micros: cutoff,
            dates,
            instruments,
            rules: vec![rule],
            cell_rule_indices: vec![0; 6],
            source_documents: vec![(doc_url, doc_sha, "synthetic/cn_cash_equity_v1.toml".into())],
            deterministic_fingerprint: String::new(),
        };
        rules.deterministic_fingerprint = rules
            .computed_fingerprint()
            .expect("synthetic rule fingerprint");
        rules.validate_owner().expect("synthetic rules validate");

        (market, rules)
    }

    fn request_and_books(
        square_root: bool,
        two_books: bool,
        participation: f64,
    ) -> (
        AccountBacktestRequest,
        AccountMarketSnapshot,
        AccountRuleSnapshot,
        Vec<AccountMatrixBook>,
    ) {
        let (market, rules) = synthetic_account_test_owners(3);
        let research_cutoff = Timestamp::from_civil_utc(2026, 8, 27, 23, 59, 59, 999_999)
            .expect("valid research cutoff");
        let first_id = OptRunId::parse(&"1".repeat(64)).expect("valid first Opt id");
        let second_id = OptRunId::parse(&"2".repeat(64)).expect("valid second Opt id");
        let mut books = vec![AccountMatrixBook {
            opt_run_id: first_id.clone(),
            book_fingerprint: "a".repeat(64),
            weight_artifact_id: "b".repeat(64),
            research_scope_id: "c".repeat(64),
            calendar_fingerprint: market.calendar_fingerprint.clone(),
            return_dataset_name: market.market_dataset.clone(),
            research_cutoff_micros: market.research_cutoff_micros,
            source_name: market.source_name.clone(),
            source_configuration_fingerprint: market.source_configuration_fingerprint.clone(),
            opt_replay_phase_bytes: 4096,
            date: market.dates[0],
            instruments: market.instruments.clone(),
            weights: vec![0.5, 0.5],
        }];
        if two_books {
            books[0].weights = vec![1.0, 0.0];
            books.push(AccountMatrixBook {
                opt_run_id: second_id.clone(),
                book_fingerprint: "c".repeat(64),
                weight_artifact_id: "d".repeat(64),
                research_scope_id: "c".repeat(64),
                calendar_fingerprint: market.calendar_fingerprint.clone(),
                return_dataset_name: market.market_dataset.clone(),
                research_cutoff_micros: market.research_cutoff_micros,
                source_name: market.source_name.clone(),
                source_configuration_fingerprint: market.source_configuration_fingerprint.clone(),
                opt_replay_phase_bytes: 4096,
                date: market.dates[1],
                instruments: market.instruments.clone(),
                weights: vec![0.0, 1.0],
            });
        }
        let ordered_opt_runs = if two_books {
            vec![first_id, second_id]
        } else {
            vec![first_id]
        };
        let request = AccountBacktestRequest {
            ordered_opt_runs,
            window: DateRange::new(
                Date::try_from(market.dates[0]).expect("valid start date"),
                Date::try_from(market.dates[2]).expect("valid end date"),
            )
            .expect("ordered synthetic window"),
            research_cutoff,
            data: AccountDataAuthorityDecl {
                market_dataset: "stock_1d".into(),
                rule_catalog: "cn_cash_equity_v1".into(),
            },
            initial_cash: 1_000_000.0,
            execution: AccountExecutionDecl {
                benchmark: AccountBarBenchmark::CanonicalDailyVwap,
                cost: AccountCostDecl {
                    commission_rate: 0.0003,
                    minimum_commission: 5.0,
                    fixed_fee_per_execution_event: 0.0,
                    sell_stamp_rate: 0.0005,
                    impact: if square_root {
                        AccountImpactDecl::SquareRoot {
                            half_spread_bps: 1.0,
                            kappa: 0.1,
                            volatility_ewma_span: 3,
                        }
                    } else {
                        AccountImpactDecl::FlatBps { adverse_bps: 2.0 }
                    },
                },
                minimum_rebalance_notional: 0.0,
                maximum_participation: participation,
            },
            max_dates: 16,
            max_assets: 16,
            max_cells: 256,
            max_fills: 256,
            max_artifact_bytes: 16 * 1024 * 1024,
            max_task_allocation_bytes: 64 * 1024 * 1024,
        };
        (request, market, rules, books)
    }

    fn real_record(
        square_root: bool,
        two_books: bool,
        participation: f64,
    ) -> AccountBacktestRecord {
        let (request, market, rules, books) =
            request_and_books(square_root, two_books, participation);
        let plan = plan_account_matrix(&request, &market, &rules, &books).expect("resource plan");
        run_account_matrix(&request, &market, &rules, &books, plan).expect("real account execution")
    }

    #[test]
    fn account_backtest_direct_v1_codec_unchanged() {
        let record = real_record(false, true, 0.1);
        assert_eq!(AccountBacktestRecord::codec(), "alfars-account-backtest-v1");

        let encoded = serde_json::to_vec(&record).expect("encode B21 v1 owner");
        let mut sink = Sha256Sink::new();
        sink.write_all(&encoded).unwrap();
        let encoded_sha256 =
            Sha256Hex::<AccountDigestTag>::from_bytes(sink.finish().1).into_inner();
        let repeated = serde_json::to_vec(&real_record(false, true, 0.1))
            .expect("encode repeated B21 v1 owner");
        let mut sink2 = Sha256Sink::new();
        sink2.write_all(&repeated).unwrap();
        let repeated_sha256 =
            Sha256Hex::<AccountDigestTag>::from_bytes(sink2.finish().1).into_inner();
        assert_eq!(encoded_sha256, repeated_sha256);

        let reopened: AccountBacktestRecord =
            serde_json::from_slice(&encoded).expect("decode B21 v1 owner");
        reopened
            .validate_owner()
            .expect("reopened B21 v1 owner validates");
        assert_eq!(reopened.id(), record.id());
    }

    fn reseal_market(mut market: AccountMarketSnapshot) -> AccountMarketSnapshot {
        market.state_fingerprint = market
            .computed_state_fingerprint()
            .expect("recompute changed state fingerprint");
        market.deterministic_fingerprint.clear();
        market.deterministic_fingerprint = market
            .computed_fingerprint()
            .expect("recompute changed market owner");
        market.validate_owner().expect("changed market validates");
        market
    }

    fn reseal_rules(mut rules: AccountRuleSnapshot) -> AccountRuleSnapshot {
        rules.source_documents.retain(|(url, digest, _)| {
            rules
                .rules
                .iter()
                .any(|rule| &rule.source_url == url && &rule.source_sha256 == digest)
        });
        rules.deterministic_fingerprint.clear();
        rules.deterministic_fingerprint = rules
            .computed_fingerprint()
            .expect("recompute changed rule owner");
        rules.validate_owner().expect("changed rules validate");
        rules
    }

    fn unit_price_parts(
        two_books: bool,
    ) -> (
        AccountBacktestRequest,
        AccountMarketSnapshot,
        AccountRuleSnapshot,
        Vec<AccountMatrixBook>,
    ) {
        let (mut request, mut market, mut rules, books) = request_and_books(false, two_books, 1.0);
        request.initial_cash = 1_000.0;
        request.execution.cost = AccountCostDecl {
            commission_rate: 0.0,
            minimum_commission: 0.0,
            fixed_fee_per_execution_event: 0.0,
            sell_stamp_rate: 0.0,
            impact: AccountImpactDecl::FlatBps { adverse_bps: 0.0 },
        };
        for values in [
            &mut market.predecessor_close,
            &mut market.predecessor_adjustment_factor,
            &mut market.close,
            &mut market.previous_close,
            &mut market.vwap,
            &mut market.adjustment_factor,
            &mut market.warmup_close,
            &mut market.warmup_previous_close,
            &mut market.warmup_adjustment_factor,
        ] {
            values.fill(Some(1.0));
        }
        market.raw_amount_cny.fill(Some(1_000_000.0));
        market.raw_volume_shares.fill(Some(1_000_000.0));
        market.tradable_state.fill(TradableState::Normal);
        for rule in &mut rules.rules {
            rule.minimum_order_quantity = 1;
            rule.order_quantity_increment = 1;
            rule.odd_lot_sell_only_full_exit = true;
        }
        (request, reseal_market(market), reseal_rules(rules), books)
    }

    fn star_odd_lot_parts(
        partial_reduction: bool,
    ) -> (
        AccountBacktestRequest,
        AccountMarketSnapshot,
        AccountRuleSnapshot,
        Vec<AccountMatrixBook>,
    ) {
        let (request, market, mut rules, mut books) = unit_price_parts(true);
        books[0].weights = if partial_reduction {
            vec![0.5005, 0.4995]
        } else {
            vec![0.1995, 0.8005]
        };
        books[1].weights = if partial_reduction {
            vec![0.4995, 0.5005]
        } else {
            vec![0.0, 1.0]
        };
        let mut first_day = rules.rules[0].clone();
        first_day.minimum_order_quantity = 1;
        first_day.order_quantity_increment = 1;
        first_day.effective_from = market.dates[0];
        first_day.effective_to = None;
        let mut star = first_day.clone();
        star.board = "STAR".into();
        star.minimum_order_quantity = 200;
        star.order_quantity_increment = 1;
        rules.rules = vec![first_day, star];
        rules.cell_rule_indices.fill(0);
        for date in 1..market.dates.len() {
            rules.cell_rule_indices[date * market.instruments.len()] = 1;
        }
        (request, market, reseal_rules(rules), books)
    }

    fn execute_parts(
        request: AccountBacktestRequest,
        market: AccountMarketSnapshot,
        rules: AccountRuleSnapshot,
        books: Vec<AccountMatrixBook>,
    ) -> Result<AccountBacktestRecord, ExecError> {
        let plan = plan_account_matrix(&request, &market, &rules, &books)?;
        run_account_matrix(&request, &market, &rules, &books, plan)
    }

    #[test]
    fn account_matrix_current_nav_lot_cash_handcalc() {
        let (request, market, rules, books) = unit_price_parts(false);
        let record = execute_parts(request, market, rules, books).expect("unit-price account");
        assert_eq!(record.daily().len(), 3);
        assert_eq!(record.fills().len(), 2);
        assert_eq!(record.fills()[0].filled_quantity, 500.0);
        assert_eq!(record.fills()[1].filled_quantity, 500.0);
        assert_eq!(record.daily()[0].cash.to_bits(), 0.0_f64.to_bits());
        assert_eq!(record.daily()[0].position_market_value, 1_000.0);
        assert_eq!(record.daily()[0].nav, 1_000.0);
        assert_eq!(record.daily()[0].daily_return.to_bits(), 0.0_f64.to_bits());
        assert!(record.fills().iter().all(|fill| {
            fill.fill_price == 1.0 && fill.total_cost == 0.0 && fill.impact_cost == 0.0
        }));

        let (request, mut market, rules, books) = unit_price_parts(true);
        let n = market.instruments.len();
        market.close[0] = Some(2.0);
        market.previous_close[n] = Some(2.0);
        market.close[n] = Some(2.0);
        market.vwap[n] = Some(2.0);
        market.raw_amount_cny[n] = Some(2_000_000.0);
        market.raw_volume_shares[n] = Some(1_000_000.0);
        market.previous_close[2 * n] = Some(2.0);
        let current_nav = execute_parts(request, reseal_market(market), rules, books)
            .expect("second Book sizes from the marked current NAV");
        assert_eq!(current_nav.daily()[0].nav, 2_000.0);
        let second_date = current_nav.daily()[1].date;
        let second_fills = current_nav
            .fills()
            .iter()
            .filter(|fill| fill.date == second_date)
            .collect::<Vec<_>>();
        assert!(
            second_fills
                .iter()
                .any(|fill| fill.filled_quantity == -1_000.0)
        );
        assert!(
            second_fills
                .iter()
                .any(|fill| fill.filled_quantity == 2_000.0)
        );
        assert_eq!(current_nav.daily()[1].nav, 2_000.0);

        let (mut request, mut market, rules, mut books) = unit_price_parts(false);
        request.initial_cash = 10.0;
        request.execution.maximum_participation = 0.5;
        request.execution.cost.minimum_commission = 20.0;
        books[0].weights = vec![1.0, 0.0];
        market.raw_amount_cny[0] = Some(10.0);
        market.raw_volume_shares[0] = Some(10.0);
        market.vwap[0] = Some(1.0);
        let first_cause = execute_parts(request, reseal_market(market), rules, books)
            .expect("participation and cash can bind the same buy");
        assert!(first_cause.residuals().iter().any(|event| {
            event.date == first_cause.daily()[0].date
                && event.reason == AccountResidualReason::ParticipationCapacity
                && event.filled_quantity == 0.0
        }));
    }

    #[test]
    fn account_matrix_split_order_multi_day_exact() {
        let record = real_record(false, false, 0.000_001);
        assert!(!record.residuals().is_empty());
        assert!(
            record
                .residuals()
                .iter()
                .all(|event| event.residual_quantity.abs() > 0.0)
        );
        for event in record.residuals() {
            assert_eq!(
                (event.filled_quantity + event.residual_quantity).to_bits(),
                event.requested_quantity.to_bits(),
            );
            if let AccountResidualDisposition::RetryAt(successor) = &event.disposition {
                assert!(*successor > event.date);
            }
        }
        assert!(
            record
                .residuals()
                .iter()
                .any(|event| matches!(event.disposition, AccountResidualDisposition::RetryAt(_)))
        );
        assert!(
            record
                .residuals()
                .iter()
                .any(|event| matches!(event.disposition, AccountResidualDisposition::Ending))
        );

        let replaced = real_record(false, true, 0.000_001);
        assert!(replaced.residuals().iter().any(|event| matches!(
            event.disposition,
            AccountResidualDisposition::ReplacedAt { .. }
        )));
        for event in replaced.residuals() {
            if let AccountResidualDisposition::ReplacedAt {
                replacement_date,
                replacement_opt_run,
                replacement_requested_quantity,
            } = &event.disposition
            {
                assert!(*replacement_date > event.date);
                assert_eq!(replacement_opt_run, &replaced.ordered_opt_runs()[1]);
                assert!(replacement_requested_quantity.is_finite());
            }
        }
    }

    #[test]
    fn account_matrix_square_root_impact_decimal_synthetic() {
        let (request, market, rules, books) = request_and_books(true, false, 0.01);
        let source = market.clone();
        let record = execute_parts(request.clone(), market, rules, books)
            .expect("synthetic square-root account execution");
        let fill = record.fills().first().expect("square-root fill");
        let asset = source
            .instruments
            .binary_search(&fill.instrument)
            .expect("fill asset");
        let warmup_returns = (0..source.warmup_dates.len())
            .filter_map(|date| {
                let cell = date * source.instruments.len() + asset;
                source.warmup_close[cell]
                    .zip(source.warmup_previous_close[cell])
                    .map(|(close, previous)| close / previous - 1.0)
            })
            .collect::<Vec<_>>();
        let AccountImpactDecl::SquareRoot {
            half_spread_bps,
            kappa,
            volatility_ewma_span,
        } = request.execution.cost.impact
        else {
            unreachable!("square-root fixture")
        };
        // Independent closed-form square-root impact oracle verification.
        let alpha = 2.0 / (volatility_ewma_span as f64 + 1.0);
        let mut mean = 0.0;
        let mut variance = 0.0;
        for (idx, r) in warmup_returns.iter().enumerate() {
            if idx == 0 {
                mean = alpha * *r;
                variance = (1.0 - alpha) * alpha * *r * *r;
            } else {
                let delta = *r - mean;
                mean += alpha * delta;
                variance = (1.0 - alpha) * (variance + alpha * delta * delta);
            }
        }
        let sigma = variance.sqrt();
        assert!(sigma > 0.0, "warmup volatility must be positive");
        let impact_fraction = (half_spread_bps * 1e-4) + kappa * sigma * fill.participation.sqrt();
        let expected_fill_price = fill.benchmark_price * (1.0 + impact_fraction);
        let expected_notional = fill.filled_quantity.abs() * expected_fill_price;
        let expected_commission = (expected_notional * request.execution.cost.commission_rate)
            .max(request.execution.cost.minimum_commission);
        let expected_stamp = 0.0; // buy fill
        let expected_impact =
            fill.filled_quantity.abs() * (expected_fill_price - fill.benchmark_price);
        let expected_total = expected_commission
            + expected_stamp
            + request.execution.cost.fixed_fee_per_execution_event
            + expected_impact;
        assert!((fill.fill_price - expected_fill_price).abs() < 1e-12);
        assert!((fill.commission - expected_commission).abs() < 1e-10);
        assert_eq!(fill.stamp_tax, expected_stamp);
        assert!((fill.impact_cost - expected_impact).abs() < 1e-10);
        assert!((fill.total_cost - expected_total).abs() < 1e-10);
    }

    #[test]
    fn account_matrix_vectorbt_flat_cost_synthetic() {
        let (mut request, market, rules, books) = request_and_books(false, false, 1.0);
        request.execution.cost.minimum_commission = 0.0;
        request.execution.cost.fixed_fee_per_execution_event = 0.0;
        request.execution.cost.sell_stamp_rate = 0.0;
        let record = execute_parts(request.clone(), market, rules, books)
            .expect("synthetic flat-cost account execution");
        let instruments = record.daily()[0]
            .positions
            .iter()
            .map(|(instrument, _)| instrument.as_u64())
            .collect::<Vec<_>>();
        // Independent cash + share ledger replay verifying exact NAV conservation across all days.
        let mut cash = request.initial_cash;
        let mut shares = vec![0.0; instruments.len()];
        for day in record.daily() {
            for fill in record.fills().iter().filter(|f| f.date == day.date) {
                let asset = instruments
                    .binary_search(&fill.instrument.as_u64())
                    .expect("fill instrument on account axis");
                shares[asset] += fill.filled_quantity;
                cash -= fill.filled_quantity * fill.fill_price
                    + fill.commission
                    + fill.stamp_tax
                    + fill.fixed_fee;
            }
            let pos_val: f64 = shares
                .iter()
                .zip(&day.valuation_marks)
                .map(|(q, mark)| q * mark.price)
                .sum();
            let expected_nav = cash + pos_val;
            assert!((day.cash - cash).abs() < 1e-9);
            assert!((day.position_market_value - pos_val).abs() < 1e-9);
            assert!((day.nav - expected_nav).abs() < 1e-9);
        }
    }

    #[test]
    fn account_matrix_t1_availability_and_sell_before_buy() {
        let record = real_record(false, true, 0.1);
        let second = record.daily()[1].date;
        let second_fills = record
            .fills()
            .iter()
            .filter(|fill| fill.date == second)
            .collect::<Vec<_>>();
        let first_buy = second_fills
            .iter()
            .position(|fill| fill.filled_quantity > 0.0)
            .unwrap_or(second_fills.len());
        assert!(
            second_fills[..first_buy]
                .iter()
                .all(|fill| fill.filled_quantity < 0.0)
        );
        assert!(second_fills.iter().any(|fill| fill.filled_quantity < 0.0));

        let (_, _, rules, _) = request_and_books(false, false, 1.0);
        let mut star = rules.rules[0].clone();
        star.minimum_order_quantity = 200;
        star.order_quantity_increment = 1;
        assert_eq!(
            alfars_portfolio::floor_quantity(
                199.0,
                star.minimum_order_quantity(),
                star.order_quantity_increment()
            ),
            0.0
        );
        assert_eq!(
            alfars_portfolio::floor_quantity(
                200.0,
                star.minimum_order_quantity(),
                star.order_quantity_increment()
            ),
            200.0
        );
    }

    #[test]
    fn account_matrix_market_states_and_last_real_marks_exact() {
        let (request, mut market, rules, books) = request_and_books(false, true, 1.0);
        let n = market.instruments.len();
        market.tradable_state[n] = TradableState::Suspended;
        let suspended = execute_parts(request, reseal_market(market), rules, books)
            .expect("suspension then resumption");
        assert!(suspended.residuals().iter().any(|event| {
            event.date == suspended.daily()[1].date
                && event.reason == AccountResidualReason::Suspended
        }));
        let suspended_mark = &suspended.daily()[1].valuation_marks[0];
        assert_eq!(
            suspended_mark.kind,
            AccountValuationMarkKind::SuspendedLastReal
        );
        assert_eq!(suspended_mark.source_date, suspended.daily()[0].date);
        let resumed_mark = &suspended.daily()[2].valuation_marks[0];
        assert_eq!(resumed_mark.kind, AccountValuationMarkKind::CurrentReal);
        assert_eq!(resumed_mark.source_date, suspended.daily()[2].date);

        let (request, mut market, rules, books) = request_and_books(false, true, 1.0);
        market.tradable_state[n] = TradableState::LimitUp;
        let limit_up_sell = execute_parts(request, reseal_market(market), rules, books)
            .expect("LimitUp permits sells");
        assert!(limit_up_sell.fills().iter().any(|fill| {
            fill.date == limit_up_sell.daily()[1].date && fill.filled_quantity < 0.0
        }));

        let (request, mut market, rules, books) = request_and_books(false, false, 1.0);
        market.tradable_state[0] = TradableState::LimitUp;
        let limit_up_buy = execute_parts(request, reseal_market(market), rules, books)
            .expect("LimitUp buy becomes a typed residual");
        assert!(
            limit_up_buy
                .residuals()
                .iter()
                .any(|event| event.reason == AccountResidualReason::LimitUpBuyOrCover)
        );

        let (request, mut market, rules, books) = request_and_books(false, false, 1.0);
        market.tradable_state[0] = TradableState::LimitDown;
        let limit_down_buy = execute_parts(request, reseal_market(market), rules, books)
            .expect("LimitDown permits buys");
        assert!(
            limit_down_buy
                .fills()
                .iter()
                .any(|fill| fill.filled_quantity > 0.0)
        );

        let (request, mut market, rules, books) = request_and_books(false, true, 1.0);
        market.tradable_state[n] = TradableState::LimitDown;
        let limit_down_sell = execute_parts(request, reseal_market(market), rules, books)
            .expect("LimitDown sell becomes a typed residual");
        assert!(
            limit_down_sell
                .residuals()
                .iter()
                .any(|event| event.reason == AccountResidualReason::LimitDownSellOrShort)
        );

        for terminal in [TradableState::OutsideParticipation, TradableState::Delisted] {
            let (request, mut market, rules, books) = request_and_books(false, false, 1.0);
            market.tradable_state[0] = terminal;
            let result = execute_parts(request, reseal_market(market), rules, books);
            assert!(result.is_err(), "new target in terminal state must reject");
        }

        let (request, mut market, rules, mut books) = request_and_books(false, false, 1.0);
        books[0].weights = vec![1.0, 0.0];
        market.tradable_state[1] = TradableState::Suspended;
        market.close[1] = None;
        market.previous_close[1] = None;
        market.vwap[1] = None;
        market.raw_amount_cny[1] = None;
        market.raw_volume_shares[1] = None;
        execute_parts(request, reseal_market(market), rules, books)
            .expect("an unheld untargeted suspended union name needs no last-real mark");

        let (request, mut market, rules, books) = request_and_books(false, false, 1.0);
        market.tradable_state[0] = TradableState::Suspended;
        let first_suspended = execute_parts(request, reseal_market(market), rules, books)
            .expect("first-date suspended target becomes a typed residual");
        assert!(first_suspended.residuals().iter().any(|event| {
            event.date == first_suspended.daily()[0].date
                && event.reason == AccountResidualReason::Suspended
                && event.filled_quantity == 0.0
        }));
    }

    #[test]
    fn account_matrix_odd_lot_cap_always_wins() {
        let (request, market, rules, books) = star_odd_lot_parts(false);
        let full_exit = execute_parts(request, market, rules, books)
            .expect("199-share STAR full exit is the sole odd-lot exception");
        assert!(full_exit.fills().iter().any(|fill| {
            fill.date == full_exit.daily()[1].date && fill.filled_quantity == -199.0
        }));

        let (request, market, rules, books) = star_odd_lot_parts(true);
        let partial = execute_parts(request, market, rules, books)
            .expect("one-share non-full-exit reduction becomes a residual");
        assert!(
            !partial.fills().iter().any(|fill| {
                fill.date == partial.daily()[1].date && fill.filled_quantity == -1.0
            })
        );
        assert!(
            partial.residuals().iter().any(|event| {
                event.date == partial.daily()[1].date
                    && event.requested_quantity == -1.0
                    && event.reason == AccountResidualReason::BelowMinimumOrder
            }),
            "partial residuals: {:#?}",
            partial.residuals()
        );

        let (mut request, market, rules, books) = star_odd_lot_parts(false);
        let cell = market.instruments.len();
        let amount = market.raw_amount_cny[cell].expect("exit-day amount");
        let vwap = market.vwap[cell].expect("exit-day VWAP");
        request.execution.maximum_participation = (198.0 * vwap / amount).min(1.0);
        let capped = execute_parts(request, market, rules, books)
            .expect("the participation cap wins over the odd-lot full-exit exception");
        assert!(
            !capped.fills().iter().any(|fill| {
                fill.date == capped.daily()[1].date && fill.filled_quantity == -199.0
            })
        );
        assert!(capped.residuals().iter().any(|event| {
            event.date == capped.daily()[1].date
                && event.reason == AccountResidualReason::ParticipationCapacity
        }));
    }

    #[test]
    fn account_matrix_ewma_prior_recurrence_and_impact_boundary() {
        let record = real_record(true, false, 0.01);
        assert!(
            record
                .fills()
                .iter()
                .all(|fill| fill.fill_price.is_finite())
        );
        let mut state = EwmaState::default();
        state.update(0.01, 0.5);
        assert_eq!(state.mean, 0.005);
        assert_eq!(state.variance, 0.000_025);
        let prior_mean = state.mean;
        let prior_variance = state.variance;
        let delta = -0.02 - prior_mean;
        let expected_mean = prior_mean + 0.5 * delta;
        let expected_variance = 0.5 * (prior_variance + 0.5 * delta * delta);
        state.update(-0.02, 0.5);
        assert_eq!(state.mean.to_bits(), expected_mean.to_bits());
        assert_eq!(state.variance.to_bits(), expected_variance.to_bits());
        assert_eq!(
            state.sigma().expect("two-point EWMA").to_bits(),
            expected_variance.sqrt().to_bits()
        );
        assert!(
            EwmaState {
                mean: 0.0,
                variance: -f64::MIN_POSITIVE,
                count: 2,
            }
            .sigma()
            .is_err()
        );
        assert_eq!(
            EwmaState {
                mean: 0.0,
                variance: 0.0,
                count: 2,
            }
            .sigma()
            .expect("zero volatility"),
            0.0
        );

        let (mut request, _, _, _) = request_and_books(false, false, 1.0);
        request.execution.cost = AccountCostDecl {
            commission_rate: 0.0,
            minimum_commission: 0.0,
            fixed_fee_per_execution_event: 0.0,
            sell_stamp_rate: 0.0,
            impact: AccountImpactDecl::FlatBps {
                adverse_bps: 9_999.999_999_999_998,
            },
        };
        let inside = cost_quote(&request, 1.0, 1.0, 10.0, EwmaState::default())
            .expect("impact immediately below one");
        assert!(inside.fill_price > 1.0 && inside.fill_price < 2.0);
        request.execution.cost.impact = AccountImpactDecl::FlatBps {
            adverse_bps: 10_000.0,
        };
        assert!(cost_quote(&request, 1.0, 1.0, 10.0, EwmaState::default()).is_err());
    }

    #[test]
    fn account_matrix_corporate_action_terminal_fail_closed() {
        let (mut ca_request, mut ca_market, mut ca_rules, mut ca_books) =
            request_and_books(false, false, 1.0);
        // Synthetic single-date changed-lineage fixture: asset 0 has a 2x adjustment-factor
        // split between predecessor and date 0 while asset 1 is unchanged.
        ca_market.warmup_dates.clear();
        ca_market.warmup_close.clear();
        ca_market.warmup_previous_close.clear();
        ca_market.warmup_adjustment_factor.clear();
        ca_market.dates.truncate(1);
        ca_market.panel_versions[0].dates.truncate(1);
        ca_market.close.truncate(2);
        ca_market.previous_close.truncate(2);
        ca_market.vwap.truncate(2);
        ca_market.raw_amount_cny.truncate(2);
        ca_market.raw_volume_shares.truncate(2);
        ca_market.adjustment_factor.truncate(2);
        ca_market.tradable_state.truncate(2);
        ca_market.predecessor_close = ca_market.previous_close.clone();
        ca_market.predecessor_adjustment_factor = vec![Some(1.0), Some(1.0)];
        ca_market.adjustment_factor = vec![Some(2.0), Some(1.0)];
        let ca_market = reseal_market(ca_market);
        ca_rules.dates.truncate(1);
        ca_rules.cell_rule_indices.truncate(2);
        let ca_rules = reseal_rules(ca_rules);

        let ca_date = ca_market.dates[0];
        let ca_civil = Date::try_from(ca_date).expect("valid ca date");
        ca_request.window = DateRange::new(ca_civil, ca_civil).expect("single ca date");
        ca_books[0].date = ca_date;

        ca_books[0].weights = vec![1.0, 0.0];
        assert!(
            execute_parts(
                ca_request.clone(),
                ca_market.clone(),
                ca_rules.clone(),
                ca_books.clone(),
            )
            .is_err(),
            "a changed-lineage targeted asset must fail closed"
        );

        ca_books[0].weights = vec![0.0, 1.0];
        execute_parts(ca_request, ca_market, ca_rules, ca_books)
            .expect("a changed-lineage zero-state union name must not abort the account");

        let (request, mut market, rules, books) = request_and_books(false, false, 1.0);
        market.warmup_dates.clear();
        market.warmup_close.clear();
        market.warmup_previous_close.clear();
        market.warmup_adjustment_factor.clear();
        for asset in 0..market.instruments.len() {
            market.predecessor_close[asset] = market.previous_close[asset];
            market.predecessor_adjustment_factor[asset] = market.adjustment_factor[asset];
        }
        market.predecessor_adjustment_factor[0] =
            market.predecessor_adjustment_factor[0].map(|factor| factor * 2.0);
        assert!(
            execute_parts(request, reseal_market(market), rules, books).is_err(),
            "a date-zero targeted name with changed predecessor lineage must fail closed"
        );

        let (request, mut market, rules, books) = request_and_books(false, true, 1.0);
        market.warmup_dates.clear();
        market.warmup_close.clear();
        market.warmup_previous_close.clear();
        market.warmup_adjustment_factor.clear();
        for asset in 0..market.instruments.len() {
            market.predecessor_close[asset] = market.previous_close[asset];
            market.predecessor_adjustment_factor[asset] = market.adjustment_factor[asset];
        }
        market.predecessor_adjustment_factor[1] =
            market.predecessor_adjustment_factor[1].map(|factor| factor * 2.0);
        execute_parts(request, reseal_market(market), rules, books)
            .expect("an unaffected date-zero union name must not abort the account");

        let (request, mut market, rules, books) = request_and_books(false, false, 1.0);
        let n = market.instruments.len();
        market.adjustment_factor[n] = market.adjustment_factor[n].map(|factor| factor * 2.0);
        assert!(
            execute_parts(request, reseal_market(market), rules, books).is_err(),
            "a held position with changed adjustment lineage must fail closed"
        );

        let (request, mut market, rules, books) = request_and_books(false, false, 1.0);
        market.tradable_state[n] = TradableState::Delisted;
        assert!(
            execute_parts(request, reseal_market(market), rules, books).is_err(),
            "a held position cannot silently cross a terminal state"
        );
    }

    #[test]
    fn account_matrix_resource_cap_and_cap_minus_one() {
        let (mut request, market, rules, books) = request_and_books(false, false, 0.1);
        let initial = plan_account_matrix(&request, &market, &rules, &books).expect("initial plan");
        request.max_task_allocation_bytes = initial.peak_live_bytes;
        let converged =
            plan_account_matrix(&request, &market, &rules, &books).expect("converged cap plan");
        request.max_task_allocation_bytes = converged.peak_live_bytes;
        let plan = plan_account_matrix(&request, &market, &rules, &books).expect("exact-cap plan");
        assert_eq!(plan.peak_live_bytes, request.max_task_allocation_bytes);
        let record = run_account_matrix(&request, &market, &rules, &books, plan.clone())
            .expect("all T3 stages execute at the exact logical cap");
        assert!(
            checked_add(
                json_len(&record).expect("result length"),
                128,
                "result envelope"
            )
            .expect("result envelope size")
                <= plan.result_owner_bytes
        );
        request.max_task_allocation_bytes = plan.peak_live_bytes - 1;
        assert!(plan_account_matrix(&request, &market, &rules, &books).is_err());

        let mut foreign_scope = books.clone();
        foreign_scope[0].research_scope_id = "foreign-scope".into();
        assert!(matches!(
            plan_account_matrix(&request, &market, &rules, &foreign_scope),
            Err(ExecError::OwnerMismatch(_))
        ));
        let mut foreign_calendar = books;
        foreign_calendar[0].calendar_fingerprint = "e".repeat(64);
        assert!(matches!(
            plan_account_matrix(&request, &market, &rules, &foreign_calendar),
            Err(ExecError::OwnerMismatch(_))
        ));
    }

    #[test]
    fn account_matrix_t2_zero_cost_degeneration() {
        let (mut request, market, rules, books) = request_and_books(false, false, 0.1);
        request.execution.cost = AccountCostDecl {
            commission_rate: 0.0,
            minimum_commission: 0.0,
            fixed_fee_per_execution_event: 0.0,
            sell_stamp_rate: 0.0,
            impact: AccountImpactDecl::FlatBps { adverse_bps: 0.0 },
        };
        let plan = plan_account_matrix(&request, &market, &rules, &books).expect("zero-cost plan");
        let record = run_account_matrix(&request, &market, &rules, &books, plan)
            .expect("zero-cost account execution");
        assert!(record.fills().iter().all(|fill| {
            fill.fill_price.to_bits() == fill.benchmark_price.to_bits()
                && fill.total_cost.to_bits() == 0.0f64.to_bits()
        }));
    }

    #[test]
    fn account_matrix_owner_restart_tamper_and_correction() {
        let record = real_record(false, false, 0.1);
        let bytes = serde_json::to_vec(&record).expect("record encode");
        let reopened: AccountBacktestRecord =
            serde_json::from_slice(&bytes).expect("record reopen");
        reopened.validate_owner().expect("reopened owner validates");
        assert_eq!(record.id(), reopened.id());

        let mut changed_fill = record.clone();
        changed_fill.fills[0].fill_price =
            f64::from_bits(changed_fill.fills[0].fill_price.to_bits() + 1);
        assert!(changed_fill.validate_owner().is_err());

        let mut changed_daily = record.clone();
        changed_daily.daily[0].cash = f64::from_bits(changed_daily.daily[0].cash.to_bits() + 1);
        assert!(changed_daily.validate_owner().is_err());

        for ordinal in 0..record.dependency_edges.len() {
            let mut changed_edge = record.clone();
            changed_edge.dependency_edges[ordinal].to_id = fixed_hash();
            changed_edge.dependency_edges[ordinal]
                .to_id
                .replace_range(0..1, "f");
            assert!(
                changed_edge.validate_owner().is_err(),
                "dependency edge class {:?} must be owner-bound",
                record.dependency_edges[ordinal].kind
            );
        }
        let mut extra_edge = record.clone();
        extra_edge
            .dependency_edges
            .push(record.dependency_edges[0].clone());
        assert!(extra_edge.validate_owner().is_err());

        let (source_request, source_market, source_rules, mut source_books) =
            request_and_books(false, false, 0.1);
        source_books[0].return_dataset_name = "foreign_daily".into();
        assert!(matches!(
            plan_account_matrix(
                &source_request,
                &source_market,
                &source_rules,
                &source_books,
            ),
            Err(ExecError::OwnerMismatch(_))
        ));
        let (request, market, rules, mut books) = request_and_books(false, false, 0.1);
        books[0].research_cutoff_micros -= 1;
        assert!(matches!(
            plan_account_matrix(&request, &market, &rules, &books),
            Err(ExecError::OwnerMismatch(_))
        ));
        let (request, market, rules, mut books) = request_and_books(false, false, 0.1);
        books[0].source_name = "same-dataset-foreign-source".into();
        assert!(matches!(
            plan_account_matrix(&request, &market, &rules, &books),
            Err(ExecError::OwnerMismatch(_))
        ));
        let (request, market, rules, mut books) = request_and_books(false, false, 0.1);
        books[0].source_configuration_fingerprint = "f".repeat(64);
        assert!(matches!(
            plan_account_matrix(&request, &market, &rules, &books),
            Err(ExecError::OwnerMismatch(_))
        ));

        let (request, market, mut rules, books) = request_and_books(false, false, 0.1);
        let mut hostile_authority = rules.clone();
        hostile_authority.rules[0]
            .source_url
            .push_str("?unregistered=1");
        hostile_authority.deterministic_fingerprint.clear();
        hostile_authority.deterministic_fingerprint = hostile_authority
            .computed_fingerprint()
            .expect("hostile rule identity");
        assert!(hostile_authority.validate_owner().is_err());
        rules.rules[0].minimum_order_quantity += 1;
        let corrected = execute_parts(request, market, reseal_rules(rules), books)
            .expect("corrected immutable rule owner creates a successor run");
        assert_ne!(record.rule_fingerprint(), corrected.rule_fingerprint());
        assert_ne!(record.id(), corrected.id());
        record.validate_owner().expect("old run remains immutable");
    }

    #[test]
    fn account_matrix_multi_account_isolation() {
        let first = real_record(false, false, 0.1);
        let identical = real_record(false, false, 0.1);
        assert_eq!(first.id(), identical.id());
        let (mut request, market, rules, books) = request_and_books(false, false, 0.1);
        request.initial_cash = 2_000_000.0;
        let second =
            execute_parts(request, market, rules, books).expect("independent account request");
        assert_ne!(first.id(), second.id());
        assert_ne!(first.request_fingerprint(), second.request_fingerprint());
    }
}
