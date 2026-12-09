//! Shared Risk intervention & Executor fact DTOs referenced by `AuditPayload` (DEBT-081).

use serde::{Deserialize, Serialize};

use crate::domain_ids::audit::{ApprovalId, ArchiveId};
use crate::trading::exec::{Fill, OrderId, OrderSide, RejectReason};
use alfars_core::ids::InstrumentId;
use alfars_core::time::{Date, Timestamp};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum RiskDecision {
    Pass,
    Block { reason: String },
    Modify { instruction: String },
    Stop,
    Adjust { param: String },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum InterventionMode {
    Intraday,
    PostClose,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InterventionTrigger {
    pub name: String,
    pub threshold: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InterventionPlan {
    pub mode: InterventionMode,
    pub triggers: Vec<InterventionTrigger>,
    pub actions: Vec<RiskDecision>,
    pub approval: Option<ApprovalId>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InterventionRecord {
    pub plan: InterventionPlan,
    pub at: Timestamp,
    pub executed: Vec<RiskDecision>,
    pub archive_id: Option<ArchiveId>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AccountId(pub u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DecisionId(pub u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct OrderVersion(pub u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PositionEffect {
    Open,
    Close,
    Cover,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OrderType {
    Market,
    Limit,
    Stop,
    StopLimit,
    FOK,
    FAK,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TimeInForce {
    Day,
    GTC,
    GTD,
    IOC,
    FOK,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OrderStatus {
    PendingSubmit,
    Submitted,
    PartiallyFilled,
    Filled,
    Cancelled,
    Rejected,
    Expired,
    PendingCancel,
    PendingReplace,
    Suspended,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PositionBasis {
    Today,
    Yesterday,
    Auto,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum DeliveryMonthRule {
    FrontMonth,
    NearestExpiry,
    Explicit { month: String },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExpiryRule {
    AutoRoll,
    ExpireAtClose,
    Manual,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OvernightDisposition {
    Carry,
    Cancel,
    MarkForReview,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TriggerCondition {
    Above,
    Below,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum TriggerType {
    Market,
    Limit { price: f64 },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TriggerSpec {
    pub condition: TriggerCondition,
    pub trigger_price: f64,
    pub trigger_type: TriggerType,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LegGroup {
    pub group_id: OrderId,
    pub legs: Vec<OrderId>,
    pub atomic: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum LockStatus {
    Unlocked,
    Locked {
        reason: String,
        until: Option<Timestamp>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LotSource {
    Trade,
    CorporateAction,
    Transfer,
    Exercise,
    Manual,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OrderDisposition {
    Carry,
    Cancel,
    Downgrade,
    Expire,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Order {
    pub id: OrderId,
    pub account: AccountId,
    pub instrument: InstrumentId,
    pub side: OrderSide,
    pub effect: PositionEffect,
    pub position_basis: Option<PositionBasis>,
    pub qty: f64,
    pub order_type: OrderType,
    pub time_in_force: TimeInForce,
    pub limit_price: Option<f64>,
    pub trigger: Option<TriggerSpec>,
    pub delivery_month_rule: Option<DeliveryMonthRule>,
    pub expiry_rule: Option<ExpiryRule>,
    pub overnight_disposition: OvernightDisposition,
    pub approval: Option<ApprovalId>,
    pub leg_group: Option<OrderId>,
    pub status: OrderStatus,
    pub version: OrderVersion,
    pub parent: Option<OrderId>,
    pub decision_id: DecisionId,
    pub created_at: Timestamp,
    pub updated_at: Timestamp,
}

/// Initialization parameters for constructing a pending [`Order`].
#[derive(Debug, Clone, PartialEq)]
pub struct OrderInit {
    pub id: OrderId,
    pub account: AccountId,
    pub instrument: InstrumentId,
    pub side: OrderSide,
    pub effect: PositionEffect,
    pub position_basis: Option<PositionBasis>,
    pub qty: f64,
    pub order_type: OrderType,
    pub time_in_force: TimeInForce,
    pub delivery_month_rule: Option<DeliveryMonthRule>,
    pub expiry_rule: Option<ExpiryRule>,
    pub overnight_disposition: OvernightDisposition,
    pub approval: Option<ApprovalId>,
    pub leg_group: Option<OrderId>,
    pub decision_id: DecisionId,
}

impl Order {
    #[must_use]
    pub fn new(init: OrderInit) -> Self {
        Self {
            id: init.id,
            account: init.account,
            instrument: init.instrument,
            side: init.side,
            effect: init.effect,
            position_basis: init.position_basis,
            qty: init.qty,
            order_type: init.order_type,
            time_in_force: init.time_in_force,
            limit_price: None,
            trigger: None,
            delivery_month_rule: init.delivery_month_rule,
            expiry_rule: init.expiry_rule,
            overnight_disposition: init.overnight_disposition,
            approval: init.approval,
            leg_group: init.leg_group,
            status: OrderStatus::PendingSubmit,
            version: OrderVersion(0),
            parent: None,
            decision_id: init.decision_id,
            created_at: Timestamp(0),
            updated_at: Timestamp(0),
        }
    }

    #[must_use]
    pub fn signed_qty(&self) -> f64 {
        match self.side {
            OrderSide::Buy => self.qty,
            OrderSide::Sell => -self.qty,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CashBook {
    pub account: AccountId,
    pub cash: f64,
    pub frozen_cash: f64,
    pub settlement_in: f64,
    pub settlement_out: f64,
    pub at: Timestamp,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PositionLot {
    pub lot_id: u64,
    pub instrument: InstrumentId,
    pub qty: f64,
    pub avg_cost: f64,
    pub opened_at: Timestamp,
    pub settle_date: Option<Date>,
    pub lock_status: LockStatus,
    pub source: LotSource,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PositionBook {
    pub account: AccountId,
    pub lots: Vec<PositionLot>,
    pub net_positions: Vec<(InstrumentId, f64)>,
    pub at: Timestamp,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AccountState {
    pub account: AccountId,
    pub cash: CashBook,
    pub positions: PositionBook,
    pub nav: f64,
    pub margin_used: f64,
    pub at: Timestamp,
    pub version: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AccountSnapshot {
    pub account: AccountId,
    pub at: Timestamp,
    pub cash: CashBook,
    pub positions: PositionBook,
    pub nav: f64,
    pub version: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Severity {
    Info,
    Warning,
    Critical,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReconcileDiff {
    pub instrument: Option<InstrumentId>,
    pub field: String,
    pub expected: f64,
    pub actual: f64,
    pub delta: f64,
    pub severity: Severity,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExternalOperation {
    pub kind: String,
    pub instrument: Option<InstrumentId>,
    pub qty: f64,
    pub at: Timestamp,
    pub source: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReconcileResult {
    pub diffs: Vec<ReconcileDiff>,
    pub external_ops: Vec<ExternalOperation>,
    pub resolved: PositionBook,
    pub at: Timestamp,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ExecFactPayload {
    Order(Order),
    Fill(Fill),
    Reject(RejectReason),
    Account(AccountSnapshot),
    Reconcile(ReconcileResult),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExecFactKind {
    OrderSubmitted,
    OrderUpdated,
    Fill,
    Reject,
    AccountChanged,
    Reconcile,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExecFact {
    pub kind: ExecFactKind,
    pub at: Timestamp,
    pub payload: ExecFactPayload,
    pub signature_id: Option<String>,
}
