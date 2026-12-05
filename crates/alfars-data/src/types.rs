use alfars_core::time::{
    CalendarSemantics, Date, DateRange, Duration, FieldArrival, Frequency, Timestamp, TradingDate,
    VisibilityCtx,
};
use std::collections::{BTreeMap, VecDeque};
use std::fmt;
use std::sync::{Arc, Mutex};

// ---------------------------------------------------------------------------
// §1.2 identifiers and master-data types
// ---------------------------------------------------------------------------

pub use alfars_core::ids::{InstrumentId, SourceId};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct IssuerId(pub u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VarietyId(pub u64);

#[derive(Debug, Clone, PartialEq)]
pub struct SourceCode {
    pub source: SourceId,
    pub code: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AliasEntry {
    pub code: SourceCode,
    pub name: String,
    pub valid_from: Timestamp,
    pub valid_to: Option<Timestamp>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct IdentityChain {
    pub current: InstrumentId,
    pub aliases: Vec<AliasEntry>,
    pub issuer: IssuerId,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ParamValue {
    Number(f64),
    Text(String),
    Flag(bool),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ParamKey(pub u64);

#[derive(Debug, Clone, PartialEq)]
pub struct TimeVaryingParam {
    pub key: ParamKey,
    pub value: ParamValue,
    pub effective_at: Timestamp,
    pub version: DataVersion,
}

#[derive(Debug, Clone, PartialEq)]
pub enum BoardKind {
    Main,
    STAR,
    ChiNext,
    BSE,
    Future(VarietyId),
    Option(VarietyId),
    Bond,
    ConvertibleBond,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LimitRule {
    pub base_pct: f64,
    pub expansion: Option<ExpansionRule>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ExpansionRule {
    pub trigger: String,
    pub steps: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum SettlementCycle {
    T0,
    T1,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RuleSet {
    pub board: BoardKind,
    pub limit_rule: LimitRule,
    pub settlement: SettlementCycle,
    pub lot_size: u32,
    pub cancel_windows: Vec<(Timestamp, Timestamp)>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Permission {
    Full,
    Restricted,
    Forbidden,
}

#[derive(Debug, Clone, PartialEq)]
pub enum QualificationKind {
    MarginPool,
    Shortable,
    Northbound,
    Southbound,
    BlockTrade,
    AfterHours,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Qualification {
    pub kind: QualificationKind,
    pub effective_from: Timestamp,
    pub effective_to: Option<Timestamp>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TradabilityView {
    pub permission: Permission,
    pub qualifications: Vec<Qualification>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum TargetKind {
    AdjustmentFactor,
    CorporateAction,
    TradingParam,
    RuleSet,
    Other,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CorrectionTarget {
    pub kind: TargetKind,
    pub instrument: Option<InstrumentId>,
    pub key: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CorrectionRequest {
    pub target: CorrectionTarget,
    pub old_value: String,
    pub new_value: String,
    pub reason: String,
    pub evidence: String,
    pub applicant: String,
}

#[derive(Debug, Clone, PartialEq)]
pub enum CorrectionStage {
    Submitted,
    UnderReview,
    Approved,
    Applied(DataVersion),
    Rejected,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CorrectionTicket {
    pub id: String,
    pub stage: CorrectionStage,
}

#[derive(Debug, Clone, PartialEq)]
pub enum DayPriceKind {
    Settlement,
    Close,
    Mid,
}

#[derive(Debug, Clone, PartialEq)]
pub enum LimitBenchmark {
    PrevClose,
    ExReference,
    PrevSettlement,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PriceBasisDecl {
    pub day_price: DayPriceKind,
    pub limit_benchmark: LimitBenchmark,
}

#[derive(Debug, Clone, PartialEq)]
pub enum StitchRule {
    Plain,
    GapShift,
    RatioScale,
}

#[derive(Debug, Clone, PartialEq)]
pub enum SwitchRule {
    VolumeLead,
    OpenInterestLead,
    FixedLead,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ContinuousRule {
    pub stitch: StitchRule,
    pub switch: SwitchRule,
}

#[derive(Debug, Clone, PartialEq)]
pub struct OptionContractEntry {
    pub instrument: InstrumentId,
    pub strike: f64,
    pub expiry: Date,
    pub listed_on: Date,
    pub delisted_on: Option<Date>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct OptionChainSnap {
    pub underlying: InstrumentId,
    pub as_of: Date,
    pub contracts: Vec<OptionContractEntry>,
    pub version: DataVersion,
}

#[derive(Debug, Clone, PartialEq)]
pub enum SpreadKind {
    Spread,
    Basis,
}

#[derive(Debug, Clone, PartialEq)]
pub enum LegSelector {
    FrontMonth,
    BackMonth,
    Month(u8),
    Spot(InstrumentId),
    Fixed(InstrumentId),
}

#[derive(Debug, Clone, PartialEq)]
pub enum RollRule {
    IndependentRoll,
    SynchronizedRoll,
}

#[derive(Debug, Clone, PartialEq)]
pub enum SignConvention {
    Leg1MinusLeg2,
    Leg2MinusLeg1,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SpreadDecl {
    pub kind: SpreadKind,
    pub legs: (LegSelector, LegSelector),
    pub roll: RollRule,
    pub sign: SignConvention,
    pub unit: String,
    pub rule_version: DataVersion,
}

#[derive(Debug, Clone, PartialEq)]
pub enum TaxonomyScheme {
    SW,
    CITIC,
    Exchange,
    Custom(String),
}

#[derive(Debug, Clone, PartialEq)]
pub struct IndustryTaxonomy {
    pub scheme: TaxonomyScheme,
    pub version: DataVersion,
    pub effective_from: Date,
    pub effective_to: Option<Date>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum BenchmarkReturnKind {
    PriceIndex,
    TotalReturn,
}

#[derive(Debug, Clone, PartialEq)]
pub enum WeightingKind {
    FreeFloatCap,
    TotalCap,
    Equal,
    Other(String),
}

#[derive(Debug, Clone, PartialEq)]
pub struct MethodologyVersion {
    pub version: DataVersion,
    pub effective_from: Date,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BenchmarkDecl {
    pub return_kind: BenchmarkReturnKind,
    pub weighting: WeightingKind,
    pub rebalance: Frequency,
    pub methodology: MethodologyVersion,
    pub tradable: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct IndexConstituentEvent {
    pub index: InstrumentId,
    pub announced_at: Timestamp,
    pub effective: Date,
    pub adds: Vec<(InstrumentId, f64)>,
    pub removes: Vec<InstrumentId>,
    pub weight_updates: Vec<(InstrumentId, f64)>,
}

// ---------------------------------------------------------------------------
// §1.3 feed types
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum LimitSide {
    Up,
    Down,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum StatusKind {
    Normal,
    Suspended,
    LimitLocked { side: LimitSide },
    Delisting,
    ResumeAuction,
    QuotaUpdate { remaining: f64 },
    LimitOrderBook { seal_volume: f64, seal_amount: f64 },
    BoardOpened,
    LimitExpansion { pct: f64 },
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct TradingStatusEvent {
    pub instrument: Option<InstrumentId>,
    pub kind: StatusKind,
    pub at: Timestamp,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct DirectionCaliber(pub u64);

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct TradeTick {
    pub instrument: InstrumentId,
    pub price: f64,
    pub volume: f64,
    pub at: Timestamp,
    pub direction: DirectionCaliber,
    pub bust: bool,
}

/// Ten-level quote snapshot: bids/asks are
/// (price_ticks, volume_shares) integer pairs — new-vocabulary fields keep
/// the fixed-point caliber at the type level (scale rides the contract,
/// e.g. `1e-4 CNY`); bids price-descending, asks price-ascending.
/// `seq` = None when the source carries no sequence column (matching-lob
/// A-02 conservative-default path; sequence semantics are never fabricated).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct QuoteSnap {
    pub instrument: InstrumentId,
    pub bids: Vec<(i64, i64)>,
    pub asks: Vec<(i64, i64)>,
    pub seq: Option<u64>,
    /// Previous close in raw ticks (from the snapshot scalar column) —
    /// the price fact the limit-move gate consumes (A-03).
    pub prev_close: Option<i64>,
    pub at: Timestamp,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum TradePhase {
    Continuous,
    OpenAuction,
    CloseAuction,
    AfterHours,
    Block,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Bar {
    pub instrument: InstrumentId,
    pub open: f64,
    pub high: f64,
    pub low: f64,
    pub close: f64,
    pub volume: f64,
    pub amount: f64,
    pub open_at: Timestamp,
    pub close_at: Timestamp,
    pub components: Vec<TradePhase>,
    pub closed: bool,
    pub mark: Option<QualityMark>,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Auction {
    pub instrument: InstrumentId,
    pub indicative_price: f64,
    pub matched_volume: f64,
    pub unmatched_volume: f64,
    pub at: Timestamp,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct TradeCorrection {
    pub original_seq: u64,
    pub revised: Option<TradeTick>,
    pub at: Timestamp,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum FeedEvent {
    Bar {
        bar: Bar,
        source: SourceId,
        mark: Option<QualityMark>,
    },
    Trade {
        tick: TradeTick,
        source: SourceId,
        mark: Option<QualityMark>,
    },
    Quote {
        snap: QuoteSnap,
        source: SourceId,
        mark: Option<QualityMark>,
    },
    Status {
        event: TradingStatusEvent,
        source: SourceId,
        mark: Option<QualityMark>,
    },
    Auction {
        auction: Auction,
        source: SourceId,
        mark: Option<QualityMark>,
    },
    Correction {
        correction: TradeCorrection,
        source: SourceId,
        mark: Option<QualityMark>,
    },
}

impl FeedEvent {
    pub fn kind(&self) -> FeedEventKind {
        match self {
            Self::Bar { .. } => FeedEventKind::Bar,
            Self::Trade { .. } => FeedEventKind::Trade,
            Self::Quote { .. } => FeedEventKind::Quote,
            Self::Status { .. } => FeedEventKind::Status,
            Self::Auction { .. } => FeedEventKind::Auction,
            Self::Correction { .. } => FeedEventKind::Correction,
        }
    }

    pub fn timestamp(&self) -> Timestamp {
        match self {
            Self::Bar { bar, .. } => bar.close_at,
            Self::Trade { tick, .. } => tick.at,
            Self::Quote { snap, .. } => snap.at,
            Self::Status { event, .. } => event.at,
            Self::Auction { auction, .. } => auction.at,
            Self::Correction { correction, .. } => correction.at,
        }
    }

    pub fn field_arrival(&self) -> FieldArrival {
        match self {
            Self::Bar { bar, .. } => {
                if bar.components.contains(&TradePhase::AfterHours)
                    || (bar.closed && bar.components.contains(&TradePhase::CloseAuction))
                {
                    FieldArrival::PostClose
                } else if bar.components.len() == 1 && bar.components[0] == TradePhase::OpenAuction
                {
                    FieldArrival::PreOpen
                } else {
                    FieldArrival::Intraday
                }
            }
            Self::Trade { .. } | Self::Quote { .. } | Self::Status { .. } => FieldArrival::Intraday,
            Self::Auction { .. } => FieldArrival::PreOpen,
            Self::Correction { .. } => FieldArrival::PostClose,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct SubscriptionList {
    pub entries: Vec<InstrumentId>,
    pub version: DataVersion,
}

#[derive(Debug, Clone, PartialEq)]
pub enum SubState {
    Active,
    Failed { reason: String },
    Unsubscribed,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SubscriptionState {
    pub instrument: InstrumentId,
    pub state: SubState,
    pub at: Timestamp,
}

#[derive(Debug, Clone)]
pub struct FeedStream {
    inner: Arc<Mutex<VecDeque<FeedEvent>>>,
}

impl FeedStream {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(VecDeque::new())),
        }
    }

    #[allow(dead_code)] // DEBT-040: data contract surface pending wiring (B5, DEBT-032/034/035 family)
    pub fn push(&self, event: FeedEvent) {
        if let Ok(mut q) = self.inner.lock() {
            q.push_back(event);
        }
    }

    #[allow(dead_code)] // DEBT-040: data contract surface pending wiring (B5, DEBT-032/034/035 family)
    pub fn pop(&self) -> Option<FeedEvent> {
        self.inner.lock().ok()?.pop_front()
    }

    /// cr-051: watermark consumption (executor tick face) — inspect the
    /// front event without consuming it; events beyond the consumer's
    /// watermark stay queued for the next batch.
    #[allow(dead_code)] // DEBT-040: data contract surface pending wiring (B5, DEBT-032/034/035 family)
    pub fn peek(&self) -> Option<FeedEvent> {
        self.inner.lock().ok()?.front().cloned()
    }

    #[allow(dead_code)] // DEBT-040: data contract surface pending wiring (B5, DEBT-032/034/035 family)
    pub fn len(&self) -> usize {
        self.inner.lock().map(|q| q.len()).unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Pop all contiguous head events admitted by `ctx`, leaving any future
    /// event (and everything behind it) queued for later watermark advances.
    pub fn drain_admitted(&self, ctx: &VisibilityCtx) -> Vec<FeedEvent> {
        let Ok(mut q) = self.inner.lock() else {
            return Vec::new();
        };
        let mut admitted = Vec::new();
        while let Some(front) = q.front() {
            if ctx.admits(front.timestamp()) {
                if let Some(ev) = q.pop_front() {
                    admitted.push(ev);
                }
            } else {
                break;
            }
        }
        admitted
    }
}

impl Default for FeedStream {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ManualRow {
    pub fields: Vec<(FieldName, String)>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ManualBatch {
    pub rows: Vec<ManualRow>,
    pub importer: String,
    pub imported_at: Timestamp,
    pub schema: DataContract,
}

#[derive(Debug, Clone, PartialEq)]
pub struct IngestReceipt {
    pub version: DataVersion,
    pub marks: Vec<QualityMark>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct InputView {
    pub as_of: Timestamp,
    pub tolerance: Option<Duration>,
    pub lagging: Vec<InstrumentId>,
    pub mark: Option<QualityMark>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Capability {
    Stream,
    BatchPull,
    FileScan,
    ManualEntry,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SourceCapabilities {
    pub source: SourceId,
    pub capabilities: Vec<Capability>,
    pub schema_map: SourceSchemaMap,
    /// Canonical fields derived by the shared ingest pipeline after schema
    /// mapping. Configuration validates this closed vocabulary.
    pub derived_fields: Vec<FieldName>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum CursorPosition {
    Offset(u64),
    KeyWatermark(String),
    TimeWatermark(Timestamp),
}

#[derive(Debug, Clone, PartialEq)]
pub struct SyncCursor {
    pub source: SourceId,
    pub dataset: DatasetHandle,
    pub position: CursorPosition,
    pub updated_at: Timestamp,
}

#[derive(Debug, Clone, PartialEq)]
pub enum SyncMode {
    FullBaseline,
    Incremental,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SyncReceipt {
    pub receipt: IngestReceipt,
    pub cursor: SyncCursor,
}

// cr-057beta §B: `Send` supertrait — the lab retains the assembled env
// (Feed included) behind the PyO3 `Mutex<AlfarsLab>`, and a pyclass must be
// Send; all source implementations (csv/parquet/clickhouse + test fixtures)
// are Send. Verb signatures are unchanged from the spec draft (placement
// finalized at implementation time).
/// Column-oriented batch returned by fast columnar file sources (e.g. single-file
/// `1d_panel` Parquet) to bypass per-row `TypedRawRow`/`CleanRow` pivoting while
/// enforcing the same contract, supply-filter, and missing-value invariants.
#[derive(Debug, Clone)]
pub struct ColumnarBatch {
    pub dates: Vec<Date>,
    pub instruments: Vec<InstrumentId>,
    /// Canonical field name + dense `f64` values (`f64::NAN` marks missing cells).
    pub columns: Vec<(FieldName, Vec<f64>)>,
    pub received_at: Timestamp,
}

pub trait DataSource: Send {
    fn capabilities(&self) -> SourceCapabilities;
    fn subscribe(&mut self, list: &SubscriptionList) -> Result<FeedStream, DataError>;
    fn pull_batch(
        &mut self,
        dataset: &DatasetHandle,
        window: Option<DateRange>,
        cursor: Option<&SyncCursor>,
    ) -> Result<RawBatch, DataError>;
    /// Optional column-projected, bounded-parallel batch pull.
    ///
    /// When `projected_canonical_fields` is `Some(fields)`, sources that support
    /// projection may skip loading unrelated vendor tables/columns (e.g., skipping
    /// `daily_basic` when only price/adj columns are requested). `max_threads`
    /// bounds per-partition decode parallelism (deterministic sorted output order).
    fn pull_batch_projected(
        &mut self,
        dataset: &DatasetHandle,
        window: Option<DateRange>,
        cursor: Option<&SyncCursor>,
        _projected_canonical_fields: Option<&[String]>,
        _max_threads: usize,
    ) -> Result<RawBatch, DataError> {
        self.pull_batch(dataset, window, cursor)
    }
    fn cursor(&self, dataset: &DatasetHandle) -> Result<Option<SyncCursor>, DataError>;
    fn ack(&mut self, dataset: &DatasetHandle, cursor: &SyncCursor) -> Result<(), DataError>;
    /// True when this source reads a single flat panel file (e.g. `layout = "1d_panel"`),
    /// where date-chunking would repeatedly re-open and re-scan the entire file.
    fn is_single_file_panel(&self) -> bool {
        false
    }
    /// Optional direct columnar scan for single-file `1d_panel` sources.
    /// Returns `Ok(None)` when the source does not support columnar fast path
    /// (caller falls back to the row-based `pull_batch_projected` path).
    #[allow(clippy::too_many_arguments)]
    fn pull_columnar_projected(
        &mut self,
        _dataset: &DatasetHandle,
        _window: Option<DateRange>,
        _projected_canonical_fields: Option<&[String]>,
        _contract: &DataContract,
        _supply: Option<&std::collections::HashSet<String>>,
    ) -> Result<Option<ColumnarBatch>, DataError> {
        Ok(None)
    }
    /// True if this source retains an intact string column addressable by `col_name`
    /// (canonical or physical) for exact string lookup (AF-130).
    fn has_string_column(&self, _col_name: &str) -> bool {
        false
    }
    /// Names of string columns retained by this source for exact string lookup (AF-130).
    fn string_column_names(&self) -> Vec<String> {
        Vec::new()
    }
    /// Look up exact original string values for `(date, symbol)` pairs in row-major order
    /// (`dates.len() * codes.len()`), returning `None` for missing/null cells (AF-130).
    fn string_column_panel(
        &self,
        col_name: &str,
        _dates: &[chrono::NaiveDate],
        _codes: &[String],
    ) -> Result<Vec<Option<String>>, DataError> {
        Err(DataError::UnknownReference {
            kind: ReferenceKind::Field,
            key: format!("{col_name} (string column lookup unsupported by source)"),
        })
    }
    /// Register-time validation (cr-050): every source declares its
    /// validation explicitly — file-based sources validate the layout
    /// contract (fail-fast at `Feed::register_source`); non-file sources
    /// declare `Ok(())` with a reason in the implementation. No default:
    /// an unvalidated source must not pass silently.
    fn validate(&self) -> Result<(), DataError>;
}

// ---------------------------------------------------------------------------
// §1.4 contracts and quality marks
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct FieldName(pub String);

impl FieldName {
    #[allow(dead_code)] // DEBT-040: data contract surface pending wiring (B5, DEBT-032/034/035 family)
    pub fn new(name: impl Into<String>) -> Self {
        Self(name.into())
    }

    /// Parse `[freq_prefix:]field`; unknown frequency prefix is a hard error
    /// (`DataError::UnsupportedFrequency`, I-18 / data-contract-registry A-01).
    #[allow(dead_code)] // DEBT-040: data contract surface pending wiring (B5, DEBT-032/034/035 family)
    pub fn try_new(name: &str) -> Result<Self, DataError> {
        const PREFIXES: &[&str] = &[
            "1m", "5m", "15m", "30m", "1h", "8h", "1d", "1w", "1mn", "1q",
        ];
        if let Some((prefix, _field)) = name.split_once(':')
            && !PREFIXES.contains(&prefix)
        {
            return Err(DataError::UnsupportedFrequency {
                reference: prefix.to_string(),
            });
        }
        Ok(Self(name.to_string()))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Heap bytes retained by the owned field-name string (header counted by
    /// the containing cell). Used only by resource accounting.
    pub fn allocated_bytes(&self) -> u64 {
        self.0.capacity() as u64
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum FieldDType {
    Price,
    Volume,
    Amount,
    Ratio,
    Count,
    Text,
    Enum(Vec<String>),
}

#[derive(Debug, Clone, PartialEq)]
pub struct ValueRange {
    pub min: Option<f64>,
    pub max: Option<f64>,
    pub max_violation_rate: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FieldSpec {
    pub name: FieldName,
    pub dtype: FieldDType,
    pub unit: String,
    pub range: Option<ValueRange>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ZoneBasis {
    ExchangeLocal,
    Utc,
}

#[derive(Debug, Clone, PartialEq)]
pub enum BarEndpoint {
    Open,
    Close,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Precision {
    Second,
    Milli,
    Micro,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TimestampSemantics {
    pub zone: ZoneBasis,
    pub bar_endpoint: BarEndpoint,
    pub precision: Precision,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MissingDecl {
    pub three_state: bool,
    pub max_consecutive_missing: usize,
    pub min_coverage: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Monotonicity {
    Strict,
    NonDecreasing,
}

#[derive(Debug, Clone, PartialEq)]
pub enum CrossRule {
    HighGeLow,
    VolumeImpliesPrice,
    AdjRatioBound { max: f64 },
    Reconciliation { rule: String },
    Temporal { monotonic: Monotonicity },
}

#[derive(Debug, Clone, PartialEq)]
pub struct BarCompositionRule {
    pub default_components: Vec<TradePhase>,
    pub allow_auction: bool,
    pub allow_after_hours: bool,
    pub block_isolated: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub enum FrequencySource {
    Direct,
    Aggregated { from: Frequency },
}

#[derive(Debug, Clone, PartialEq)]
pub struct CoverageDecl {
    pub start: Option<Date>,
    pub end: Option<Date>,
    pub gaps: Vec<DateRange>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum RoundMethod {
    HalfUp,
    Truncate,
    TickRound,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RoundingRule {
    pub method: RoundMethod,
    pub digits: u8,
}

#[derive(Debug, Clone, PartialEq)]
pub enum SupplyStatus {
    Active,
    Deprecated { since: Timestamp },
    Discontinued { since: Timestamp },
}

#[derive(Debug, Clone, PartialEq)]
pub struct DataContract {
    pub fields: Vec<FieldSpec>,
    pub timestamp: TimestampSemantics,
    pub missing: MissingDecl,
    pub cross_rules: Vec<CrossRule>,
    pub bar_composition: BarCompositionRule,
    pub frequency_source: FrequencySource,
    pub coverage: CoverageDecl,
    pub rounding: RoundingRule,
    pub supply: SupplyStatus,
    pub price_basis: PriceBasisDecl,
}

pub use alfars_contracts::market::missing::MissingReason;

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Disposition {
    Pass,
    Repaired,
    Rejected,
    Downgraded,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct QualityMark {
    pub rule: String,
    pub disposition: Disposition,
    pub missing: Option<MissingReason>,
    pub source: SourceId,
    pub at: Timestamp,
}

#[derive(Debug, Clone, PartialEq)]
pub enum RawRows {
    Text(Vec<RawRow>),
    Typed(Vec<TypedRawRow>),
}

#[derive(Debug, Clone, PartialEq)]
pub struct RawRow {
    pub fields: Vec<(FieldName, String)>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TypedRawRow {
    pub values: Vec<(FieldName, TypedValue)>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum TypedValue {
    Number(f64),
    Integer(i64),
    Text(String),
    Flag(bool),
    Time(Timestamp),
    Day(Date),
}

#[derive(Debug, Clone, PartialEq)]
pub struct RawBatch {
    pub source: SourceId,
    pub rows: RawRows,
    pub received_at: Timestamp,
    pub encoding_applied: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SourceSchemaMap {
    pub entries: Vec<SchemaMapEntry>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SchemaMapEntry {
    pub source_column: String,
    pub field: FieldName,
    pub dtype: FieldDType,
    pub unit_from: Option<String>,
    pub tz_from: Option<ZoneBasis>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum CleanRows {
    Numeric(Vec<CleanRow>),
    Typed(Vec<TypedCleanRow>),
}

#[derive(Debug, Clone, PartialEq)]
pub struct CleanRow {
    pub instrument: InstrumentId,
    pub fields: Vec<(FieldName, f64)>,
    pub missing: Option<MissingReason>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TypedCleanRow {
    pub instrument: Option<InstrumentId>,
    pub values: Vec<(FieldName, TypedValue)>,
    pub missing: Option<MissingReason>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CleanBatch {
    pub raw_version: DataVersion,
    pub rows: CleanRows,
    pub marks: Vec<QualityMark>,
    pub verdict: Disposition,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GateOutcome {
    pub verdict: Disposition,
    pub batch: Option<CleanBatch>,
    pub marks: Vec<QualityMark>,
    pub control: Vec<ControlSignal>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ControlSignal {
    BlockPublish,
    SwitchToBackup { source: SourceId },
    Alert { level: AlertLevel },
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AlertLevel {
    Info,
    Warn,
    Critical,
}

// ---------------------------------------------------------------------------
// §1.5 calendar data types (re-exported from alfars-core::temporal)
// ---------------------------------------------------------------------------

pub use alfars_core::time::{
    CalendarChange, CalendarDay, CalendarFacts, CalendarKind, CalendarVersion, DayTag,
};

// ---------------------------------------------------------------------------
// §1.6 adjustment types
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Usage {
    Research,
    Execution,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AdjustmentAnchor {
    FirstValid,
    /// CR-202: unanchored cumulative backward adjustment (`raw * adj_factor`,
    /// `volume / adj_factor`); window-start invariant and strictly PIT.
    Cumulative,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PanelPriceBasis {
    Raw,
    BackwardAdjusted { anchor: AdjustmentAnchor },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CorporateActionEventId(pub u64);

/// cr-057 (spec §1.6): a single-day adjustment factor point. `date` = the
/// ex-event day; `knowable_at` = the announcement/disclosure instant (the
/// event day is not the knowable day — the ex-day announcement precedes the
/// ex day). Supply-side producer duty (same PIT model as §1.7): the writer
/// must provide a semantically correct `knowable_at`; the query side does no
/// content validation — the merge tie Err is the backstop.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FactorPoint {
    pub date: Date,
    pub factor: f64,
    pub knowable_at: Timestamp,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AdjustmentSeries {
    pub instrument: InstrumentId,
    pub usage: Usage,
    pub factors: Vec<FactorPoint>,
    pub version: DataVersion,
    pub last_event: CorporateActionEventId,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ActionKind {
    Dividend,
    Split,
    RightsIssue,
    ShareChange,
    OptionTermAdjust,
    Delisting,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ActionPhase {
    Proposal,
    Review,
    Implementation,
    Cancelled,
    Amended,
    Postponed,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DisclosureEvent {
    pub instrument: InstrumentId,
    pub action: ActionKind,
    pub phase: ActionPhase,
    pub terms: String,
    pub disclosed_at: Timestamp,
    pub effective: Option<Date>,
}

// ---------------------------------------------------------------------------
// §1.7 PIT types
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum FactEntity {
    Instrument(InstrumentId),
    Issuer(IssuerId),
    Macro(String),
}

#[derive(Debug, Clone, PartialEq)]
pub enum DisclosureStage {
    Forecast,
    Express,
    Final,
    Initial,
    Revised,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ChainVersion {
    pub stage: DisclosureStage,
    pub revision: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Qualifier {
    Consolidated,
    ParentOnly,
    Standard(String),
    AuditOpinion(String),
    CaliberAdjusted,
    OriginalDisclosure,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FactPayload {
    pub fields: Vec<(FieldName, f64)>,
    pub qualifiers: Vec<Qualifier>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DatedFact {
    pub dataset: DatasetHandle,
    pub entity: FactEntity,
    pub fact_date: Date,
    pub knowable_at: Timestamp,
    pub chain_version: ChainVersion,
    pub payload: FactPayload,
}

// ---------------------------------------------------------------------------
// §1.8 archive/version/dataset types
// ---------------------------------------------------------------------------

pub use alfars_core::ids::{DataVersion, DatasetHandle, SchemaVersion, StorageHandle};

/// The serde form is the lowercase vocabulary (cr-057alpha §C:
/// `[[instrument.symbols]].asset_class` = "AssetClass lowercase serde form" —
/// the rename rule is pinned here, implementation-time finalization).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AssetClass {
    Equity,
    Future,
    Bond,
    Option,
    Fund,
    Macro,
    Alternative,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CaliberDecl {
    pub entries: Vec<(String, String)>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum PitRule {
    EarliestKnowable,
    DisclosureChain,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DisclosureDecl {
    pub ready_by: String,
    pub pit_rule: PitRule,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DatasetDescriptor {
    pub name: String,
    pub market: String,
    pub asset_class: AssetClass,
    pub contract: DataContract,
    pub caliber: CaliberDecl,
    pub disclosure: DisclosureDecl,
    pub frequency: Frequency,
    pub source: SourceId,
    pub storage: StorageHandle,
}

#[derive(Debug, Clone, PartialEq)]
pub enum SupplyChangeKind {
    FieldDiscontinued { field: FieldName },
    FieldAdded { field: FieldName },
    InstrumentDiscontinued { instrument: InstrumentId },
    FrequencyChanged,
    SourceCaliberChanged,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SupplyChange {
    pub dataset: DatasetHandle,
    pub kind: SupplyChangeKind,
    pub at: Timestamp,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LineageStep {
    pub stage: String,
    pub input: Option<DataVersion>,
    pub output: DataVersion,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Lineage {
    pub steps: Vec<LineageStep>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SourceProfile {
    pub source: SourceId,
    pub semantics: Vec<(String, String)>,
    pub error_rate: f64,
    pub latency_ms_p50: f64,
    pub missing_rate: f64,
    pub last_reviewed: Timestamp,
}

// ---------------------------------------------------------------------------
// §1.9 pool/L0 types
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub enum PoolBase {
    AllListed,
    Index {
        index: InstrumentId,
        version: DataVersion,
    },
    Explicit(Vec<InstrumentId>),
}

#[derive(Debug, Clone, PartialEq)]
pub struct PoolContract {
    pub base: PoolBase,
    pub include_delisted: bool,
    pub permission_floor: Permission,
    /// cr-066 (M-7, I-46 lineage level): the per-day participation mask
    /// fingerprint riding the contract so PanelVersion fingerprints
    /// distinguish same-union / different-mask universes (exclude=["st"]
    /// vs exclude=[] share the union but never the mask). None on every
    /// pre-cr-066 contract (fingerprint byte stream unchanged).
    pub mask_fingerprint: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum PoolSnapshotVersion {
    Published(DataVersion),
    ExplicitContract { fingerprint: String },
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PoolMembershipKey(pub String);

#[derive(Debug, Clone, PartialEq)]
pub struct PoolSnapshot {
    pub taken_at: Timestamp,
    pub members: Vec<InstrumentId>,
    pub contract: PoolContract,
    pub version: PoolSnapshotVersion,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ColumnSlice {
    pub dataset: DatasetHandle,
    pub window: DateRange,
    pub rows: Vec<TradingDate>,
    pub columns: Vec<(FieldName, Vec<f64>)>,
    // cr-057alpha §A-bis: field-level missing — aligned per column with
    // `columns`, row-aligned within each column; row-level reasons
    // (suspension / non-trading day) repeat across columns.
    pub missing: Vec<(FieldName, Vec<Option<MissingReason>>)>,
    pub marks: Vec<QualityMark>,
    pub version: DataVersion,
}

// ---------------------------------------------------------------------------
// §1.11 DataError
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub enum ReferenceKind {
    Dataset,
    Instrument,
    Field,
    Version,
    Calendar,
}

#[derive(Debug, Clone, PartialEq)]
pub enum DataError {
    Transport {
        source: SourceId,
        reason: String,
    },
    UnknownReference {
        kind: ReferenceKind,
        key: String,
    },
    UnsupportedFrequency {
        reference: String,
    },
    UnsupportedCapability {
        source: SourceId,
        capability: Capability,
    },
    /// File-based source layout not supported (cr-050 §1.3 layout contract;
    /// raised at register time, fail-fast — no scan/guess fallback).
    UnsupportedLayout {
        source: SourceId,
        layout: String,
    },
    Storage {
        stage: String,
        reason: String,
    },
    PriceUnavailable {
        reason: String,
    },
    /// cr-055: query point beyond the visibility ctx's upper bound
    /// (fail-closed, no silent clamp).
    VisibilityBreach {
        reason: String,
    },
    PriceVersionMismatch {
        expected: DataVersion,
        actual: DataVersion,
    },
    /// cr-057alpha: composite dataset queried before any stitch
    /// materialization — explicit Err, never a panic (I-44).
    Unmaterialized {
        dataset: String,
    },
    /// cr-057alpha: a member's current version diverges from the
    /// materialized inputs — stale composite slices never leave the query
    /// face (I-44).
    StaleComposite {
        dataset: String,
        member: String,
    },
    /// cr-060: no membership publication exists at or before the requested
    /// point for this exact PoolContract key.
    SnapshotUnavailable {
        at: Timestamp,
        contract_key: String,
    },
    /// cr-060: a published data/calendar/universe revision is newer than
    /// the Panel query point and therefore cannot be attributed to it.
    VersionNotVisible {
        reference: String,
        created_at: Timestamp,
        as_of: Timestamp,
    },
    ResourceLimit {
        detail: String,
    },
    Contract {
        detail: String,
    },
    Internal {
        reason: String,
    },
}

impl fmt::Display for DataError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for DataError {}

// ---------------------------------------------------------------------------
// §1.12 vector/relation/panel/event view types
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub struct VectorField {
    pub name: FieldName,
    pub dim: usize,
    pub values: Vec<Vec<f64>>,
    pub missing: Vec<Option<MissingReason>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct VectorSlice {
    pub dataset: DatasetHandle,
    pub window: DateRange,
    pub rows: Vec<TradingDate>,
    pub columns: Vec<VectorField>,
    pub marks: Vec<QualityMark>,
    pub version: DataVersion,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RelationSpec {
    pub dataset: DatasetHandle,
    pub key: FieldName,
    pub peer: FieldName,
    pub weight: Option<FieldName>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NeighborEntry {
    pub peer: InstrumentId,
    pub weight: Option<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NeighborView {
    pub at: Timestamp,
    pub entries: Vec<(InstrumentId, Vec<NeighborEntry>)>,
    pub version: DataVersion,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PanelInput {
    pub dataset: DatasetHandle,
    pub instrument: InstrumentId,
    pub fields: Vec<FieldName>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PanelSpec {
    pub market: String,
    pub inputs: Vec<PanelInput>,
    pub output_fields: Vec<FieldName>,
    pub window: DateRange,
    pub as_of: Timestamp,
    pub frequency: Frequency,
    pub universe: Option<PoolContract>,
    pub usage: Usage,
    pub price_basis: PanelPriceBasis,
}

#[derive(Debug, Clone)]
pub struct PanelCore {
    pub channel_count: usize,
    pub dates: Vec<TradingDate>,
    pub instruments: Vec<InstrumentId>,
    pub values: Vec<f64>,
    pub missing: Vec<Option<MissingReason>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PanelCalendarLineage {
    pub source: String,
    pub market: String,
    pub kind: CalendarKind,
    pub version: CalendarVersion,
    pub published_at: Timestamp,
    pub rule_schema: String,
    pub content_fingerprint: String,
}

/// Calendar semantics and the exact vendor observation that produced them
/// are intentionally inseparable at the Panel boundary.
pub struct BoundCalendar {
    pub semantics: CalendarSemantics,
    pub lineage: PanelCalendarLineage,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PanelInputLineage {
    pub instrument: InstrumentId,
    pub fields: Vec<FieldName>,
    pub version: DataVersion,
}

/// CR-201 Q1: the audit trail of one cutoff-time PIT projection. It records
/// the decision day the version selector used, the two v1 policy constants
/// the Q1 fingerprint suffix also commits, the per-instrument staleness the
/// panel must never hide (an old report is recorded, never truncated), and
/// the exact panel-file version the projection read. The audit is derived
/// from the cutoff plus the selected rows, so it is deliberately NOT hashed:
/// stable replay re-derives it and the fingerprint reproduces.
#[derive(Debug, Clone, PartialEq)]
pub struct Q1PanelAudit {
    pub cutoff_day: TradingDate,
    pub visibility_policy: String,
    pub restatement_policy: String,
    pub last_report_age_days: BTreeMap<InstrumentId, u32>,
    pub last_report_periods: BTreeMap<InstrumentId, TradingDate>,
    pub source_version: DataVersion,
}

impl Q1PanelAudit {
    /// The last admitted trading day the `visible_date` gate compared against.
    pub fn cutoff_day(&self) -> TradingDate {
        self.cutoff_day
    }

    pub fn visibility_policy(&self) -> &str {
        &self.visibility_policy
    }

    pub fn restatement_policy(&self) -> &str {
        &self.restatement_policy
    }

    /// Decision day minus the instrument's latest visible report period, in
    /// civil days. Instruments with no admitted report are absent (unknown,
    /// not zero).
    pub fn last_report_age_days(&self) -> &BTreeMap<InstrumentId, u32> {
        &self.last_report_age_days
    }

    /// The latest visible report-period label per instrument. It may precede
    /// the panel window start for a stale reporter (the panel is then
    /// all-missing for that instrument; the age is still recorded).
    pub fn last_report_periods(&self) -> &BTreeMap<InstrumentId, TradingDate> {
        &self.last_report_periods
    }

    pub fn source_version(&self) -> &DataVersion {
        &self.source_version
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct PanelVersion {
    pub fields: Vec<FieldName>,
    pub inputs: Vec<PanelInputLineage>,
    pub as_of: Timestamp,
    pub calendar: PanelCalendarLineage,
    pub universe: Option<PoolSnapshotVersion>,
    pub price_basis: PanelPriceBasis,
    pub frequency: Frequency,
    pub q1: Option<Q1PanelAudit>,
    pub security_code_history: Option<super::SecurityCodeHistorySnapshot>,
    pub fingerprint: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Panel {
    pub core: PanelCore,
    pub marks: Vec<QualityMark>,
    pub version: PanelVersion,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PanelWire {
    pub schema_version: String,
    pub layout: String,
    pub channel_count: usize,
    pub dates: Vec<TradingDate>,
    pub instruments: Vec<InstrumentId>,
    pub values: Vec<Option<f64>>,
    pub missing: Vec<Option<MissingReason>>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum EventFilter {
    ByType(FeedEventKind),
    All,
}

#[derive(Debug, Clone, PartialEq)]
pub enum FeedEventKind {
    Bar,
    Trade,
    Quote,
    Status,
    Auction,
    Correction,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EventView {
    pub dataset: DatasetHandle,
    pub at: Timestamp,
    pub window: Duration,
    pub filter: Option<EventFilter>,
    pub events: Vec<(InstrumentId, Vec<FeedEvent>)>,
    pub version: DataVersion,
}
