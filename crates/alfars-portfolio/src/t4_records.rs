//! Durable T4 order, fill, account, resource, and root result carriers.

use super::{
    PortfolioExecutionId, PortfolioFillId, PortfolioMarketReplayId, PortfolioOrderId,
    PortfolioPreparationId, PortfolioPriceSnapshotId, PortfolioRuleSnapshotId, PortfolioRunId,
    PortfolioRunRequest, PortfolioTargetId, PortfolioTargetSnapshot, Side,
};
use crate::PortfolioError;
use alfars_core::contracts::exec_decls::{BacktestReport, OrderExecutionModel};
use alfars_core::ids::InstrumentId;
use alfars_core::temporal::{Timestamp, TradingDate};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum PortfolioOrderDisposition {
    Pending,
    Filled,
    PartiallyFilled {
        remaining: u64,
    },
    Canceled {
        reason: PortfolioCancelReason,
    },
    Expired,
    Replaced {
        successor_order_id: PortfolioOrderId,
    },
    Rejected {
        reason: PortfolioRejectReason,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PortfolioCancelReason {
    Deadline,
    SupersededByTarget,
    CorporateActionLineage,
    TerminalStatus,
    SessionEnd,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PortfolioRejectReason {
    MissingSizingPrice,
    MissingMark,
    StatusBlocked,
    PriceLimit,
    BelowMinimumOrder,
    InvalidOrderIncrement,
    InsufficientCash,
    InsufficientAvailablePosition,
    SelfCross,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PortfolioOrderRecord {
    order_id: PortfolioOrderId,
    target_id: PortfolioTargetId,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    date_binding_fingerprint: String,
    parent_ordinal: u32,
    child_ordinal: u32,
    instrument: InstrumentId,
    side: Side,
    requested_quantity: u64,
    released_quantity: u64,
    submitted_at: Timestamp,
    deadline_at: Timestamp,
    disposition: PortfolioOrderDisposition,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    deterministic_fingerprint: String,
}

#[derive(Serialize)]
struct PortfolioOrderIdentity<'a> {
    preparation_id: &'a PortfolioPreparationId,
    target_id: &'a PortfolioTargetId,
    date_binding_fingerprint: &'a str,
    parent_ordinal: u32,
    child_ordinal: u32,
    instrument: InstrumentId,
    side: Side,
    requested_quantity: u64,
    submitted_at: Timestamp,
    deadline_at: Timestamp,
    execution_model: OrderExecutionModel,
}

#[derive(Serialize)]
struct UnsignedPortfolioOrder<'a> {
    order_id: &'a PortfolioOrderId,
    target_id: &'a PortfolioTargetId,
    date_binding_fingerprint: &'a str,
    parent_ordinal: u32,
    child_ordinal: u32,
    instrument: InstrumentId,
    side: Side,
    requested_quantity: u64,
    released_quantity: u64,
    submitted_at: Timestamp,
    deadline_at: Timestamp,
    disposition: &'a PortfolioOrderDisposition,
}

impl PortfolioOrderRecord {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        preparation_id: &PortfolioPreparationId,
        execution_model: OrderExecutionModel,
        target_id: PortfolioTargetId,
        date_binding_fingerprint: String,
        parent_ordinal: u32,
        child_ordinal: u32,
        instrument: InstrumentId,
        side: Side,
        requested_quantity: u64,
        released_quantity: u64,
        submitted_at: Timestamp,
        deadline_at: Timestamp,
        disposition: PortfolioOrderDisposition,
    ) -> Result<Self, PortfolioError> {
        let mut owner = Self {
            order_id: PortfolioOrderId::from_digest("0".repeat(64)),
            target_id,
            date_binding_fingerprint,
            parent_ordinal,
            child_ordinal,
            instrument,
            side,
            requested_quantity,
            released_quantity,
            submitted_at,
            deadline_at,
            disposition,
            deterministic_fingerprint: "0".repeat(64),
        };
        owner.validate_shape()?;
        owner.order_id = PortfolioOrderId::from_digest(
            owner.computed_identity(preparation_id, execution_model)?,
        );
        owner.deterministic_fingerprint = owner.computed_fingerprint()?;
        Ok(owner)
    }

    pub fn order_id(&self) -> &PortfolioOrderId {
        &self.order_id
    }
    pub fn target_id(&self) -> &PortfolioTargetId {
        &self.target_id
    }
    pub fn date_binding_fingerprint(&self) -> &str {
        &self.date_binding_fingerprint
    }
    pub fn parent_ordinal(&self) -> u32 {
        self.parent_ordinal
    }
    pub fn child_ordinal(&self) -> u32 {
        self.child_ordinal
    }
    pub fn instrument(&self) -> InstrumentId {
        self.instrument
    }
    pub fn side(&self) -> Side {
        self.side
    }
    pub fn requested_quantity(&self) -> u64 {
        self.requested_quantity
    }
    pub fn released_quantity(&self) -> u64 {
        self.released_quantity
    }
    pub fn submitted_at(&self) -> Timestamp {
        self.submitted_at
    }
    pub fn deadline_at(&self) -> Timestamp {
        self.deadline_at
    }
    pub fn disposition(&self) -> &PortfolioOrderDisposition {
        &self.disposition
    }
    pub fn deterministic_fingerprint(&self) -> &str {
        &self.deterministic_fingerprint
    }

    pub fn terminal_residual(&self, filled_quantity: u64) -> Result<u64, PortfolioError> {
        self.requested_quantity
            .checked_sub(filled_quantity)
            .ok_or_else(|| PortfolioError::OwnerConflict {
                detail: "Portfolio order fills exceed requested quantity".into(),
            })
    }

    pub fn validate_owner(&self) -> Result<(), PortfolioError> {
        self.validate_shape()?;
        let fingerprint = self.computed_fingerprint()?;
        if !is_sha256(self.order_id.as_str()) || self.deterministic_fingerprint != fingerprint {
            return Err(PortfolioError::OwnerConflict {
                detail: "Portfolio order identity differs from its payload".into(),
            });
        }
        Ok(())
    }

    pub fn validate_identity(
        &self,
        preparation_id: &PortfolioPreparationId,
        execution_model: OrderExecutionModel,
    ) -> Result<(), PortfolioError> {
        self.validate_owner()?;
        if self.order_id.as_str() != self.computed_identity(preparation_id, execution_model)? {
            return Err(PortfolioError::OwnerConflict {
                detail: "Portfolio order id differs from its immutable submission identity".into(),
            });
        }
        Ok(())
    }

    fn validate_shape(&self) -> Result<(), PortfolioError> {
        let valid_successor = match &self.disposition {
            PortfolioOrderDisposition::Replaced { successor_order_id } => {
                is_sha256(successor_order_id.as_str()) && successor_order_id != &self.order_id
            }
            _ => true,
        };
        if !is_sha256(self.target_id.as_str())
            || !is_sha256(&self.date_binding_fingerprint)
            || self.requested_quantity == 0
            || self.released_quantity > self.requested_quantity
            || self.submitted_at > self.deadline_at
            || !valid_successor
        {
            return Err(PortfolioError::OwnerConflict {
                detail: "Portfolio order shape is invalid".into(),
            });
        }
        Ok(())
    }

    fn validate_disposition(&self, filled_quantity: u64) -> Result<(), PortfolioError> {
        if filled_quantity > self.released_quantity {
            return Err(PortfolioError::OwnerConflict {
                detail: "Portfolio order fills exceed released quantity".into(),
            });
        }
        let remaining = self.terminal_residual(filled_quantity)?;
        let valid = match &self.disposition {
            PortfolioOrderDisposition::Pending => filled_quantity == 0 && remaining > 0,
            PortfolioOrderDisposition::Filled => remaining == 0,
            PortfolioOrderDisposition::PartiallyFilled {
                remaining: recorded,
            } => filled_quantity > 0 && remaining > 0 && *recorded == remaining,
            PortfolioOrderDisposition::Canceled { .. }
            | PortfolioOrderDisposition::Expired
            | PortfolioOrderDisposition::Replaced { .. } => remaining > 0,
            PortfolioOrderDisposition::Rejected { .. } => filled_quantity == 0,
        };
        if !valid {
            return Err(PortfolioError::OwnerConflict {
                detail: "Portfolio order disposition disagrees with fills and terminal residual"
                    .into(),
            });
        }
        Ok(())
    }

    fn computed_identity(
        &self,
        preparation_id: &PortfolioPreparationId,
        execution_model: OrderExecutionModel,
    ) -> Result<String, PortfolioError> {
        portfolio_owner_fingerprint(
            b"alfars.portfolio.order\0",
            &PortfolioOrderIdentity {
                preparation_id,
                target_id: &self.target_id,
                date_binding_fingerprint: &self.date_binding_fingerprint,
                parent_ordinal: self.parent_ordinal,
                child_ordinal: self.child_ordinal,
                instrument: self.instrument,
                side: self.side,
                requested_quantity: self.requested_quantity,
                submitted_at: self.submitted_at,
                deadline_at: self.deadline_at,
                execution_model,
            },
        )
    }

    fn computed_fingerprint(&self) -> Result<String, PortfolioError> {
        portfolio_owner_fingerprint(
            b"alfars.portfolio.order\0",
            &UnsignedPortfolioOrder {
                order_id: &self.order_id,
                target_id: &self.target_id,
                date_binding_fingerprint: &self.date_binding_fingerprint,
                parent_ordinal: self.parent_ordinal,
                child_ordinal: self.child_ordinal,
                instrument: self.instrument,
                side: self.side,
                requested_quantity: self.requested_quantity,
                released_quantity: self.released_quantity,
                submitted_at: self.submitted_at,
                deadline_at: self.deadline_at,
                disposition: &self.disposition,
            },
        )
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PortfolioFillRecord {
    fill_id: PortfolioFillId,
    order_id: PortfolioOrderId,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    event_fingerprint: String,
    instrument: InstrumentId,
    side: Side,
    quantity: u64,
    price_ticks: i64,
    fee_cny: f64,
    at: Timestamp,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    deterministic_fingerprint: String,
}

#[derive(Serialize)]
struct PortfolioFillIdentity<'a> {
    order_id: &'a PortfolioOrderId,
    event_fingerprint: &'a str,
    level_ordinal: u32,
    fill_ordinal: u32,
    quantity: u64,
    price_ticks: i64,
    fee_cny_bits: u64,
    at: Timestamp,
}

#[derive(Serialize)]
struct UnsignedPortfolioFill<'a> {
    fill_id: &'a PortfolioFillId,
    order_id: &'a PortfolioOrderId,
    event_fingerprint: &'a str,
    instrument: InstrumentId,
    side: Side,
    quantity: u64,
    price_ticks: i64,
    fee_cny_bits: u64,
    at: Timestamp,
}

impl PortfolioFillRecord {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        order_id: PortfolioOrderId,
        event_fingerprint: String,
        level_ordinal: u32,
        fill_ordinal: u32,
        instrument: InstrumentId,
        side: Side,
        quantity: u64,
        price_ticks: i64,
        fee_cny: f64,
        at: Timestamp,
    ) -> Result<Self, PortfolioError> {
        let mut owner = Self {
            fill_id: PortfolioFillId::from_digest("0".repeat(64)),
            order_id,
            event_fingerprint,
            instrument,
            side,
            quantity,
            price_ticks,
            fee_cny,
            at,
            deterministic_fingerprint: "0".repeat(64),
        };
        owner.validate_shape()?;
        owner.fill_id =
            PortfolioFillId::from_digest(owner.computed_identity(level_ordinal, fill_ordinal)?);
        owner.deterministic_fingerprint = owner.computed_fingerprint()?;
        owner.validate_identity(level_ordinal, fill_ordinal)?;
        Ok(owner)
    }

    pub fn fill_id(&self) -> &PortfolioFillId {
        &self.fill_id
    }
    pub fn order_id(&self) -> &PortfolioOrderId {
        &self.order_id
    }
    pub fn event_fingerprint(&self) -> &str {
        &self.event_fingerprint
    }
    pub fn instrument(&self) -> InstrumentId {
        self.instrument
    }
    pub fn side(&self) -> Side {
        self.side
    }
    pub fn quantity(&self) -> u64 {
        self.quantity
    }
    pub fn price_ticks(&self) -> i64 {
        self.price_ticks
    }
    pub fn fee_cny(&self) -> f64 {
        self.fee_cny
    }
    pub fn at(&self) -> Timestamp {
        self.at
    }
    pub fn deterministic_fingerprint(&self) -> &str {
        &self.deterministic_fingerprint
    }
    pub fn validate_owner(&self) -> Result<(), PortfolioError> {
        self.validate_shape()?;
        let fingerprint = self.computed_fingerprint()?;
        if !is_sha256(self.fill_id.as_str()) || self.deterministic_fingerprint != fingerprint {
            return Err(PortfolioError::OwnerConflict {
                detail: "Portfolio fill identity differs from its payload".into(),
            });
        }
        Ok(())
    }

    pub fn validate_identity(
        &self,
        level_ordinal: u32,
        fill_ordinal: u32,
    ) -> Result<(), PortfolioError> {
        self.validate_owner()?;
        if self.fill_id.as_str() != self.computed_identity(level_ordinal, fill_ordinal)? {
            return Err(PortfolioError::OwnerConflict {
                detail: "Portfolio fill id differs from its immutable event/level ordinal".into(),
            });
        }
        Ok(())
    }

    fn validate_shape(&self) -> Result<(), PortfolioError> {
        if !is_sha256(self.order_id.as_str())
            || !is_sha256(&self.event_fingerprint)
            || self.quantity == 0
            || self.price_ticks <= 0
            || !self.fee_cny.is_finite()
            || self.fee_cny < 0.0
        {
            return Err(PortfolioError::OwnerConflict {
                detail: "Portfolio fill shape is invalid".into(),
            });
        }
        Ok(())
    }

    fn computed_fingerprint(&self) -> Result<String, PortfolioError> {
        portfolio_owner_fingerprint(
            b"alfars.portfolio.fill\0",
            &UnsignedPortfolioFill {
                fill_id: &self.fill_id,
                order_id: &self.order_id,
                event_fingerprint: &self.event_fingerprint,
                instrument: self.instrument,
                side: self.side,
                quantity: self.quantity,
                price_ticks: self.price_ticks,
                fee_cny_bits: self.fee_cny.to_bits(),
                at: self.at,
            },
        )
    }

    fn computed_identity(
        &self,
        level_ordinal: u32,
        fill_ordinal: u32,
    ) -> Result<String, PortfolioError> {
        portfolio_owner_fingerprint(
            b"alfars.portfolio.fill\0",
            &PortfolioFillIdentity {
                order_id: &self.order_id,
                event_fingerprint: &self.event_fingerprint,
                level_ordinal,
                fill_ordinal,
                quantity: self.quantity,
                price_ticks: self.price_ticks,
                fee_cny_bits: self.fee_cny.to_bits(),
                at: self.at,
            },
        )
    }
}

/// Exact plan-form projection captured when T4 activates one immutable target row.
///
/// The executor owns this arithmetic because target shares depend on target-time
/// NAV, sizing prices, quantity increments, and positions. Lab may later copy an
/// exact row into a durable rebalance plan without recomputing any of it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PortfolioTargetPositionRecord {
    target_id: PortfolioTargetId,
    at: Timestamp,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    date_binding_fingerprint: String,
    instrument: InstrumentId,
    quantity: u64,
    plan_quantity: f64,
    sizing_price_ticks: i64,
    price_scale: i64,
    value_cny: f64,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    deterministic_fingerprint: String,
}

#[derive(Serialize)]
struct UnsignedPortfolioTargetPosition<'a> {
    target_id: &'a PortfolioTargetId,
    at: Timestamp,
    date_binding_fingerprint: &'a str,
    instrument: InstrumentId,
    quantity: u64,
    plan_quantity_bits: u64,
    sizing_price_ticks: i64,
    price_scale: i64,
    value_cny_bits: u64,
}

impl PortfolioTargetPositionRecord {
    pub fn new(
        target_id: PortfolioTargetId,
        at: Timestamp,
        date_binding_fingerprint: String,
        instrument: InstrumentId,
        quantity: u64,
        sizing_price_ticks: i64,
        price_scale: i64,
    ) -> Result<Self, PortfolioError> {
        let plan_quantity = quantity as f64;
        let value_cny = plan_quantity * sizing_price_ticks as f64 / price_scale as f64;
        let mut owner = Self {
            target_id,
            at,
            date_binding_fingerprint,
            instrument,
            quantity,
            plan_quantity,
            sizing_price_ticks,
            price_scale,
            value_cny,
            deterministic_fingerprint: "0".repeat(64),
        };
        owner.validate_shape()?;
        owner.deterministic_fingerprint = owner.computed_fingerprint()?;
        Ok(owner)
    }

    pub fn target_id(&self) -> &PortfolioTargetId {
        &self.target_id
    }

    pub fn at(&self) -> Timestamp {
        self.at
    }

    pub fn date_binding_fingerprint(&self) -> &str {
        &self.date_binding_fingerprint
    }

    pub fn instrument(&self) -> InstrumentId {
        self.instrument
    }

    pub fn plan_quantity(&self) -> f64 {
        self.plan_quantity
    }

    pub fn value_cny(&self) -> f64 {
        self.value_cny
    }

    pub fn validate_owner(&self) -> Result<(), PortfolioError> {
        self.validate_shape()?;
        if self.deterministic_fingerprint != self.computed_fingerprint()? {
            return Err(PortfolioError::OwnerConflict {
                detail: "Portfolio target-position identity differs from its payload".into(),
            });
        }
        Ok(())
    }

    fn validate_shape(&self) -> Result<(), PortfolioError> {
        let expected_quantity = self.quantity as f64;
        let expected_value =
            expected_quantity * self.sizing_price_ticks as f64 / self.price_scale as f64;
        if !is_sha256(self.target_id.as_str())
            || !is_sha256(&self.date_binding_fingerprint)
            || self.sizing_price_ticks <= 0
            || self.price_scale <= 0
            || !self.plan_quantity.is_finite()
            || self.plan_quantity < 0.0
            || self.plan_quantity.to_bits() != expected_quantity.to_bits()
            || !u64_is_exact_f64(self.quantity)
            || !self.value_cny.is_finite()
            || self.value_cny < 0.0
            || self.value_cny.to_bits() != expected_value.to_bits()
        {
            return Err(PortfolioError::OwnerConflict {
                detail: "Portfolio target-position projection is invalid".into(),
            });
        }
        Ok(())
    }

    fn computed_fingerprint(&self) -> Result<String, PortfolioError> {
        portfolio_owner_fingerprint(
            b"alfars.portfolio.target-position\0",
            &UnsignedPortfolioTargetPosition {
                target_id: &self.target_id,
                at: self.at,
                date_binding_fingerprint: &self.date_binding_fingerprint,
                instrument: self.instrument,
                quantity: self.quantity,
                plan_quantity_bits: self.plan_quantity.to_bits(),
                sizing_price_ticks: self.sizing_price_ticks,
                price_scale: self.price_scale,
                value_cny_bits: self.value_cny.to_bits(),
            },
        )
    }
}

fn u64_is_exact_f64(value: u64) -> bool {
    let significant_bits = u64::BITS - value.leading_zeros();
    significant_bits <= f64::MANTISSA_DIGITS
        || value.trailing_zeros() >= significant_bits - f64::MANTISSA_DIGITS
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PortfolioDailySnapshot {
    date: TradingDate,
    cash_cny: f64,
    nav_cny: f64,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    positions: Vec<(InstrumentId, u64)>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    available_positions: Vec<(InstrumentId, u64)>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    pending_order_ids: Vec<PortfolioOrderId>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    deterministic_fingerprint: String,
}

#[derive(Serialize)]
struct UnsignedPortfolioDaily<'a> {
    date: TradingDate,
    cash_cny_bits: u64,
    nav_cny_bits: u64,
    positions: &'a [(InstrumentId, u64)],
    available_positions: &'a [(InstrumentId, u64)],
    pending_order_ids: &'a [PortfolioOrderId],
}

impl PortfolioDailySnapshot {
    pub fn new(
        date: TradingDate,
        cash_cny: f64,
        nav_cny: f64,
        positions: Vec<(InstrumentId, u64)>,
        available_positions: Vec<(InstrumentId, u64)>,
        pending_order_ids: Vec<PortfolioOrderId>,
    ) -> Result<Self, PortfolioError> {
        let mut owner = Self {
            date,
            cash_cny,
            nav_cny,
            positions,
            available_positions,
            pending_order_ids,
            deterministic_fingerprint: "0".repeat(64),
        };
        owner.validate_shape()?;
        owner.deterministic_fingerprint = owner.computed_fingerprint()?;
        Ok(owner)
    }

    pub fn date(&self) -> TradingDate {
        self.date
    }
    pub fn cash_cny(&self) -> f64 {
        self.cash_cny
    }
    pub fn nav_cny(&self) -> f64 {
        self.nav_cny
    }
    pub fn positions(&self) -> &[(InstrumentId, u64)] {
        &self.positions
    }
    pub fn available_positions(&self) -> &[(InstrumentId, u64)] {
        &self.available_positions
    }
    pub fn pending_order_ids(&self) -> &[PortfolioOrderId] {
        &self.pending_order_ids
    }
    pub fn deterministic_fingerprint(&self) -> &str {
        &self.deterministic_fingerprint
    }

    pub fn validate_owner(&self) -> Result<(), PortfolioError> {
        self.validate_shape()?;
        if self.deterministic_fingerprint != self.computed_fingerprint()? {
            return Err(PortfolioError::OwnerConflict {
                detail: "Portfolio daily identity differs from its payload".into(),
            });
        }
        Ok(())
    }

    fn validate_shape(&self) -> Result<(), PortfolioError> {
        let sorted_positions = self.positions.windows(2).all(|pair| pair[0].0 < pair[1].0);
        let sorted_available = self
            .available_positions
            .windows(2)
            .all(|pair| pair[0].0 < pair[1].0);
        let unique_pending = self
            .pending_order_ids
            .windows(2)
            .all(|pair| pair[0].as_str() < pair[1].as_str());
        let availability_valid = self
            .available_positions
            .iter()
            .all(|(instrument, available)| {
                self.positions
                    .binary_search_by_key(instrument, |(held, _)| *held)
                    .ok()
                    .is_some_and(|index| *available <= self.positions[index].1)
            });
        if !self.cash_cny.is_finite()
            || !self.nav_cny.is_finite()
            || self.cash_cny < -1e-12
            || self.nav_cny <= 0.0
            || !sorted_positions
            || !sorted_available
            || !unique_pending
            || !availability_valid
        {
            return Err(PortfolioError::OwnerConflict {
                detail: "Portfolio daily account shape is invalid".into(),
            });
        }
        Ok(())
    }

    fn computed_fingerprint(&self) -> Result<String, PortfolioError> {
        portfolio_owner_fingerprint(
            b"alfars.portfolio.daily\0",
            &UnsignedPortfolioDaily {
                date: self.date,
                cash_cny_bits: self.cash_cny.to_bits(),
                nav_cny_bits: self.nav_cny.to_bits(),
                positions: &self.positions,
                available_positions: &self.available_positions,
                pending_order_ids: &self.pending_order_ids,
            },
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PortfolioLotRecord {
    instrument: InstrumentId,
    acquired_on: TradingDate,
    available_on: TradingDate,
    quantity: u64,
    source_fill_id: PortfolioFillId,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    deterministic_fingerprint: String,
}

#[derive(Serialize)]
struct UnsignedPortfolioLot<'a> {
    instrument: InstrumentId,
    acquired_on: TradingDate,
    available_on: TradingDate,
    quantity: u64,
    source_fill_id: &'a PortfolioFillId,
}

impl PortfolioLotRecord {
    pub fn new(
        instrument: InstrumentId,
        acquired_on: TradingDate,
        available_on: TradingDate,
        quantity: u64,
        source_fill_id: PortfolioFillId,
    ) -> Result<Self, PortfolioError> {
        if quantity == 0 || available_on < acquired_on {
            return Err(PortfolioError::OwnerConflict {
                detail: "Portfolio acquisition lot shape is invalid".into(),
            });
        }
        let mut owner = Self {
            instrument,
            acquired_on,
            available_on,
            quantity,
            source_fill_id,
            deterministic_fingerprint: "0".repeat(64),
        };
        owner.deterministic_fingerprint = owner.computed_fingerprint()?;
        Ok(owner)
    }

    pub fn validate_owner(&self) -> Result<(), PortfolioError> {
        if self.quantity == 0
            || self.available_on < self.acquired_on
            || self.deterministic_fingerprint != self.computed_fingerprint()?
        {
            return Err(PortfolioError::OwnerConflict {
                detail: "Portfolio acquisition lot identity is invalid".into(),
            });
        }
        Ok(())
    }

    fn computed_fingerprint(&self) -> Result<String, PortfolioError> {
        portfolio_owner_fingerprint(
            b"alfars.portfolio.lot\0",
            &UnsignedPortfolioLot {
                instrument: self.instrument,
                acquired_on: self.acquired_on,
                available_on: self.available_on,
                quantity: self.quantity,
                source_fill_id: &self.source_fill_id,
            },
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PortfolioResourcePlan {
    sleeves: usize,
    input_books: usize,
    rebalance_dates: usize,
    assets: usize,
    target_cells: usize,
    reconstruction_segments: usize,
    market_events: usize,
    event_chunks: usize,
    book_levels: usize,
    reconciliation_snapshots: usize,
    sizing_price_cells: usize,
    mark_sessions: usize,
    mark_price_cells: usize,
    release_schedule_cells: usize,
    orders: usize,
    fills: usize,
    dependency_edges: usize,
    largest_encoded_checkpoint_bytes: usize,
    largest_decoded_checkpoint_bytes: usize,
    opt_replay_peak_bytes: usize,
    target_peak_bytes: usize,
    data_capture_peak_bytes: usize,
    execution_peak_bytes: usize,
    restart_peak_bytes: usize,
    retained_result_bytes: usize,
    encoder_scratch_bytes: usize,
    peak_live_bytes: usize,
    max_task_allocation_bytes: usize,
}

macro_rules! resource_getters {
    ($($field:ident),+ $(,)?) => {
        impl PortfolioResourcePlan {
            $(pub fn $field(&self) -> usize { self.$field })+
        }
    };
}

resource_getters!(
    sleeves,
    input_books,
    rebalance_dates,
    assets,
    target_cells,
    reconstruction_segments,
    market_events,
    event_chunks,
    book_levels,
    reconciliation_snapshots,
    sizing_price_cells,
    mark_sessions,
    mark_price_cells,
    release_schedule_cells,
    orders,
    fills,
    dependency_edges,
    largest_encoded_checkpoint_bytes,
    largest_decoded_checkpoint_bytes,
    opt_replay_peak_bytes,
    target_peak_bytes,
    data_capture_peak_bytes,
    execution_peak_bytes,
    restart_peak_bytes,
    retained_result_bytes,
    encoder_scratch_bytes,
    peak_live_bytes,
    max_task_allocation_bytes,
);

#[derive(Debug, Clone, Copy)]
pub struct PortfolioResourceInputs {
    pub sleeves: usize,
    pub input_books: usize,
    pub rebalance_dates: usize,
    pub assets: usize,
    pub target_cells: usize,
    pub reconstruction_segments: usize,
    pub market_events: usize,
    pub event_chunks: usize,
    pub book_levels: usize,
    pub reconciliation_snapshots: usize,
    pub sizing_price_cells: usize,
    pub mark_sessions: usize,
    pub mark_price_cells: usize,
    pub release_schedule_cells: usize,
    pub orders: usize,
    pub fills: usize,
    pub dependency_edges: usize,
    pub largest_encoded_checkpoint_bytes: usize,
    pub largest_decoded_checkpoint_bytes: usize,
    pub opt_replay_peak_bytes: usize,
    pub target_peak_bytes: usize,
    pub data_capture_peak_bytes: usize,
    pub execution_peak_bytes: usize,
    pub restart_peak_bytes: usize,
    pub retained_result_bytes: usize,
    pub encoder_scratch_bytes: usize,
    pub max_task_allocation_bytes: usize,
}

impl PortfolioResourcePlan {
    pub fn from_inputs(inputs: PortfolioResourceInputs) -> Result<Self, PortfolioError> {
        let peak_live_bytes = [
            inputs.opt_replay_peak_bytes,
            inputs.target_peak_bytes,
            inputs.data_capture_peak_bytes,
            inputs.execution_peak_bytes,
            inputs.restart_peak_bytes,
            inputs.retained_result_bytes,
        ]
        .into_iter()
        .max()
        .unwrap_or(0)
        .checked_add(inputs.encoder_scratch_bytes)
        .ok_or_else(|| PortfolioError::ResourceLimit {
            detail: "Portfolio peak-live resource arithmetic overflow".into(),
        })?;
        if peak_live_bytes > inputs.max_task_allocation_bytes {
            return Err(PortfolioError::ResourceLimit {
                detail: format!(
                    "Portfolio requires {peak_live_bytes} live bytes, cap is {}",
                    inputs.max_task_allocation_bytes
                ),
            });
        }
        Ok(Self {
            sleeves: inputs.sleeves,
            input_books: inputs.input_books,
            rebalance_dates: inputs.rebalance_dates,
            assets: inputs.assets,
            target_cells: inputs.target_cells,
            reconstruction_segments: inputs.reconstruction_segments,
            market_events: inputs.market_events,
            event_chunks: inputs.event_chunks,
            book_levels: inputs.book_levels,
            reconciliation_snapshots: inputs.reconciliation_snapshots,
            sizing_price_cells: inputs.sizing_price_cells,
            mark_sessions: inputs.mark_sessions,
            mark_price_cells: inputs.mark_price_cells,
            release_schedule_cells: inputs.release_schedule_cells,
            orders: inputs.orders,
            fills: inputs.fills,
            dependency_edges: inputs.dependency_edges,
            largest_encoded_checkpoint_bytes: inputs.largest_encoded_checkpoint_bytes,
            largest_decoded_checkpoint_bytes: inputs.largest_decoded_checkpoint_bytes,
            opt_replay_peak_bytes: inputs.opt_replay_peak_bytes,
            target_peak_bytes: inputs.target_peak_bytes,
            data_capture_peak_bytes: inputs.data_capture_peak_bytes,
            execution_peak_bytes: inputs.execution_peak_bytes,
            restart_peak_bytes: inputs.restart_peak_bytes,
            retained_result_bytes: inputs.retained_result_bytes,
            encoder_scratch_bytes: inputs.encoder_scratch_bytes,
            peak_live_bytes,
            max_task_allocation_bytes: inputs.max_task_allocation_bytes,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PortfolioPreparationRecord {
    id: PortfolioPreparationId,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    request_fingerprint: String,
    target_id: PortfolioTargetId,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    target_fingerprint: String,
    market_replay_id: PortfolioMarketReplayId,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    market_replay_fingerprint: String,
    price_snapshot_id: PortfolioPriceSnapshotId,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    price_snapshot_fingerprint: String,
    rule_snapshot_id: PortfolioRuleSnapshotId,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    rule_snapshot_fingerprint: String,
    resource_plan: PortfolioResourcePlan,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    input_binding_fingerprints: Vec<String>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    producer_code_hash: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    deterministic_fingerprint: String,
}

#[derive(Serialize)]
struct UnsignedPortfolioPreparation<'a> {
    request_fingerprint: &'a str,
    target_id: &'a PortfolioTargetId,
    target_fingerprint: &'a str,
    market_replay_id: &'a PortfolioMarketReplayId,
    market_replay_fingerprint: &'a str,
    price_snapshot_id: &'a PortfolioPriceSnapshotId,
    price_snapshot_fingerprint: &'a str,
    rule_snapshot_id: &'a PortfolioRuleSnapshotId,
    rule_snapshot_fingerprint: &'a str,
    resource_plan: &'a PortfolioResourcePlan,
    input_binding_fingerprints: &'a [String],
    producer_code_hash: &'a str,
}

impl PortfolioPreparationRecord {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        request_fingerprint: String,
        target_id: PortfolioTargetId,
        target_fingerprint: String,
        market_replay_id: PortfolioMarketReplayId,
        market_replay_fingerprint: String,
        price_snapshot_id: PortfolioPriceSnapshotId,
        price_snapshot_fingerprint: String,
        rule_snapshot_id: PortfolioRuleSnapshotId,
        rule_snapshot_fingerprint: String,
        resource_plan: PortfolioResourcePlan,
        input_binding_fingerprints: Vec<String>,
    ) -> Result<Self, PortfolioError> {
        let producer_code_hash = portfolio_owner_fingerprint(
            b"alfars.portfolio.producer\0",
            &(
                env!("CARGO_PKG_VERSION"),
                alfars_core::build_info::git_hash(),
                "portfolio-t4-preparation-v1",
            ),
        )?;
        let mut owner = Self {
            id: PortfolioPreparationId::from_digest("0".repeat(64)),
            request_fingerprint,
            target_id,
            target_fingerprint,
            market_replay_id,
            market_replay_fingerprint,
            price_snapshot_id,
            price_snapshot_fingerprint,
            rule_snapshot_id,
            rule_snapshot_fingerprint,
            resource_plan,
            input_binding_fingerprints,
            producer_code_hash,
            deterministic_fingerprint: "0".repeat(64),
        };
        owner.validate_shape()?;
        let fingerprint = owner.computed_fingerprint()?;
        owner.id = PortfolioPreparationId::from_digest(fingerprint.clone());
        owner.deterministic_fingerprint = fingerprint;
        Ok(owner)
    }

    pub fn id(&self) -> &PortfolioPreparationId {
        &self.id
    }
    pub fn request_fingerprint(&self) -> &str {
        &self.request_fingerprint
    }
    pub fn target_id(&self) -> &PortfolioTargetId {
        &self.target_id
    }
    pub fn target_fingerprint(&self) -> &str {
        &self.target_fingerprint
    }
    pub fn market_replay_id(&self) -> &PortfolioMarketReplayId {
        &self.market_replay_id
    }
    pub fn market_replay_fingerprint(&self) -> &str {
        &self.market_replay_fingerprint
    }
    pub fn price_snapshot_id(&self) -> &PortfolioPriceSnapshotId {
        &self.price_snapshot_id
    }
    pub fn price_snapshot_fingerprint(&self) -> &str {
        &self.price_snapshot_fingerprint
    }
    pub fn rule_snapshot_id(&self) -> &PortfolioRuleSnapshotId {
        &self.rule_snapshot_id
    }
    pub fn rule_snapshot_fingerprint(&self) -> &str {
        &self.rule_snapshot_fingerprint
    }
    pub fn resource_plan(&self) -> &PortfolioResourcePlan {
        &self.resource_plan
    }
    pub fn input_binding_fingerprints(&self) -> &[String] {
        &self.input_binding_fingerprints
    }

    pub fn validate_owner(&self) -> Result<(), PortfolioError> {
        self.validate_shape()?;
        let fingerprint = self.computed_fingerprint()?;
        if self.id.as_str() != fingerprint || self.deterministic_fingerprint != fingerprint {
            return Err(PortfolioError::OwnerConflict {
                detail: "Portfolio preparation identity differs from its payload".into(),
            });
        }
        Ok(())
    }

    fn validate_shape(&self) -> Result<(), PortfolioError> {
        if self.request_fingerprint.len() != 64
            || self.target_fingerprint.len() != 64
            || self.market_replay_fingerprint.len() != 64
            || self.price_snapshot_fingerprint.len() != 64
            || self.rule_snapshot_fingerprint.len() != 64
            || self.producer_code_hash.len() != 64
            || self.input_binding_fingerprints.is_empty()
            || self
                .input_binding_fingerprints
                .iter()
                .any(|fingerprint| fingerprint.len() != 64)
        {
            return Err(PortfolioError::OwnerConflict {
                detail: "Portfolio preparation owner shape is invalid".into(),
            });
        }
        Ok(())
    }

    fn computed_fingerprint(&self) -> Result<String, PortfolioError> {
        portfolio_owner_fingerprint(
            b"alfars.portfolio.preparation\0",
            &UnsignedPortfolioPreparation {
                request_fingerprint: &self.request_fingerprint,
                target_id: &self.target_id,
                target_fingerprint: &self.target_fingerprint,
                market_replay_id: &self.market_replay_id,
                market_replay_fingerprint: &self.market_replay_fingerprint,
                price_snapshot_id: &self.price_snapshot_id,
                price_snapshot_fingerprint: &self.price_snapshot_fingerprint,
                rule_snapshot_id: &self.rule_snapshot_id,
                rule_snapshot_fingerprint: &self.rule_snapshot_fingerprint,
                resource_plan: &self.resource_plan,
                input_binding_fingerprints: &self.input_binding_fingerprints,
                producer_code_hash: &self.producer_code_hash,
            },
        )
    }
}

#[derive(Debug)]
pub struct PreparedPortfolioRun {
    preparation: PortfolioPreparationRecord,
    capability: PreparedPortfolioCapability,
}

#[derive(Debug)]
struct PreparedPortfolioCapability {
    preparation_id: PortfolioPreparationId,
    preparation_fingerprint: String,
}

impl PreparedPortfolioRun {
    pub fn new(preparation: PortfolioPreparationRecord) -> Self {
        let capability = PreparedPortfolioCapability {
            preparation_id: preparation.id.clone(),
            preparation_fingerprint: preparation.deterministic_fingerprint.clone(),
        };
        Self {
            preparation,
            capability,
        }
    }

    pub fn preparation_id(&self) -> &PortfolioPreparationId {
        self.preparation.id()
    }
    pub fn resource_plan(&self) -> &PortfolioResourcePlan {
        self.preparation.resource_plan()
    }

    pub fn into_preparation(self) -> Result<PortfolioPreparationRecord, PortfolioError> {
        if self.capability.preparation_id != self.preparation.id
            || self.capability.preparation_fingerprint != self.preparation.deterministic_fingerprint
        {
            return Err(PortfolioError::OwnerConflict {
                detail: "Portfolio preparation capability does not match its owner".into(),
            });
        }
        self.preparation.validate_owner()?;
        Ok(self.preparation)
    }
}

fn portfolio_owner_fingerprint<T: Serialize>(
    domain: &[u8],
    value: &T,
) -> Result<String, PortfolioError> {
    let payload = alfars_core::owner_wire::canonical_owner_wire(value).map_err(|error| {
        PortfolioError::Internal {
            reason: format!("Portfolio owner canonical encoding failed: {error:?}"),
        }
    })?;
    let mut hash = Sha256::new();
    hash.update(domain);
    hash.update((payload.len() as u64).to_be_bytes());
    hash.update(payload);
    Ok(format!("{:x}", hash.finalize()))
}

fn is_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PortfolioDependencyRole {
    Request,
    Target,
    MarketReplay,
    MarketChunk,
    PriceSnapshot,
    RuleSnapshot,
    InputOptRun,
    InputStratRun,
    Execution,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PortfolioDependencyEdge {
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    from_commitment: String,
    ordinal: u32,
    role: PortfolioDependencyRole,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    to_kind: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    to_id: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    to_fingerprint: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    deterministic_fingerprint: String,
}

#[derive(Serialize)]
struct UnsignedPortfolioDependencyEdge<'a> {
    from_commitment: &'a str,
    ordinal: u32,
    role: PortfolioDependencyRole,
    to_kind: &'a str,
    to_id: &'a str,
    to_fingerprint: &'a str,
}

impl PortfolioDependencyEdge {
    pub fn new(
        from_commitment: String,
        ordinal: u32,
        role: PortfolioDependencyRole,
        to_kind: String,
        to_id: String,
        to_fingerprint: String,
    ) -> Result<Self, PortfolioError> {
        let mut owner = Self {
            from_commitment,
            ordinal,
            role,
            to_kind,
            to_id,
            to_fingerprint,
            deterministic_fingerprint: "0".repeat(64),
        };
        owner.validate_shape()?;
        owner.deterministic_fingerprint = owner.computed_fingerprint()?;
        Ok(owner)
    }

    pub fn from_commitment(&self) -> &str {
        &self.from_commitment
    }
    pub fn ordinal(&self) -> u32 {
        self.ordinal
    }
    pub fn role(&self) -> PortfolioDependencyRole {
        self.role
    }
    pub fn to_kind(&self) -> &str {
        &self.to_kind
    }
    pub fn to_id(&self) -> &str {
        &self.to_id
    }
    pub fn to_fingerprint(&self) -> &str {
        &self.to_fingerprint
    }
    pub fn deterministic_fingerprint(&self) -> &str {
        &self.deterministic_fingerprint
    }

    pub fn validate_owner(&self) -> Result<(), PortfolioError> {
        self.validate_shape()?;
        if self.deterministic_fingerprint != self.computed_fingerprint()? {
            return Err(PortfolioError::OwnerConflict {
                detail: "Portfolio dependency-edge identity differs from its payload".into(),
            });
        }
        Ok(())
    }

    fn validate_shape(&self) -> Result<(), PortfolioError> {
        if !is_sha256(&self.from_commitment)
            || self.to_kind.is_empty()
            || self.to_kind.contains('\0')
            || !is_sha256(&self.to_id)
            || !is_sha256(&self.to_fingerprint)
        {
            return Err(PortfolioError::OwnerConflict {
                detail: "Portfolio dependency-edge shape is invalid".into(),
            });
        }
        Ok(())
    }

    fn computed_fingerprint(&self) -> Result<String, PortfolioError> {
        portfolio_owner_fingerprint(
            b"alfars.portfolio.dependency-edge\0",
            &UnsignedPortfolioDependencyEdge {
                from_commitment: &self.from_commitment,
                ordinal: self.ordinal,
                role: self.role,
                to_kind: &self.to_kind,
                to_id: &self.to_id,
                to_fingerprint: &self.to_fingerprint,
            },
        )
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PortfolioExecutionRecord {
    id: PortfolioExecutionId,
    preparation_id: PortfolioPreparationId,
    target_id: PortfolioTargetId,
    market_replay_id: PortfolioMarketReplayId,
    price_snapshot_id: PortfolioPriceSnapshotId,
    rule_snapshot_id: PortfolioRuleSnapshotId,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    target_positions: Vec<PortfolioTargetPositionRecord>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    orders: Vec<PortfolioOrderRecord>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    fills: Vec<PortfolioFillRecord>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    terminal_lots: Vec<PortfolioLotRecord>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    daily: Vec<PortfolioDailySnapshot>,
    terminal_cash_cny: f64,
    terminal_nav_cny: f64,
    report: BacktestReport,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    producer_code_hash: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    deterministic_fingerprint: String,
}

#[derive(Serialize)]
struct UnsignedPortfolioExecution<'a> {
    preparation_id: &'a PortfolioPreparationId,
    target_id: &'a PortfolioTargetId,
    market_replay_id: &'a PortfolioMarketReplayId,
    price_snapshot_id: &'a PortfolioPriceSnapshotId,
    rule_snapshot_id: &'a PortfolioRuleSnapshotId,
    target_positions: &'a [PortfolioTargetPositionRecord],
    orders: &'a [PortfolioOrderRecord],
    fills: &'a [PortfolioFillRecord],
    terminal_lots: &'a [PortfolioLotRecord],
    daily: &'a [PortfolioDailySnapshot],
    terminal_cash_cny_bits: u64,
    terminal_nav_cny_bits: u64,
    report: &'a BacktestReport,
    producer_code_hash: &'a str,
}

impl PortfolioExecutionRecord {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        preparation_id: PortfolioPreparationId,
        target_id: PortfolioTargetId,
        market_replay_id: PortfolioMarketReplayId,
        price_snapshot_id: PortfolioPriceSnapshotId,
        rule_snapshot_id: PortfolioRuleSnapshotId,
        target_positions: Vec<PortfolioTargetPositionRecord>,
        orders: Vec<PortfolioOrderRecord>,
        fills: Vec<PortfolioFillRecord>,
        terminal_lots: Vec<PortfolioLotRecord>,
        daily: Vec<PortfolioDailySnapshot>,
        terminal_cash_cny: f64,
        terminal_nav_cny: f64,
        report: BacktestReport,
    ) -> Result<Self, PortfolioError> {
        let producer_code_hash = portfolio_owner_fingerprint(
            b"alfars.portfolio.producer\0",
            &(
                env!("CARGO_PKG_VERSION"),
                alfars_core::build_info::git_hash(),
                "portfolio-t4-execution-v1",
            ),
        )?;
        let mut owner = Self {
            id: PortfolioExecutionId::from_digest("0".repeat(64)),
            preparation_id,
            target_id,
            market_replay_id,
            price_snapshot_id,
            rule_snapshot_id,
            target_positions,
            orders,
            fills,
            terminal_lots,
            daily,
            terminal_cash_cny,
            terminal_nav_cny,
            report,
            producer_code_hash,
            deterministic_fingerprint: "0".repeat(64),
        };
        owner.validate_shape()?;
        let fingerprint = owner.computed_fingerprint()?;
        owner.id = PortfolioExecutionId::from_digest(fingerprint.clone());
        owner.deterministic_fingerprint = fingerprint;
        Ok(owner)
    }

    pub fn id(&self) -> &PortfolioExecutionId {
        &self.id
    }
    pub fn preparation_id(&self) -> &PortfolioPreparationId {
        &self.preparation_id
    }
    pub fn target_id(&self) -> &PortfolioTargetId {
        &self.target_id
    }
    pub fn market_replay_id(&self) -> &PortfolioMarketReplayId {
        &self.market_replay_id
    }
    pub fn price_snapshot_id(&self) -> &PortfolioPriceSnapshotId {
        &self.price_snapshot_id
    }
    pub fn rule_snapshot_id(&self) -> &PortfolioRuleSnapshotId {
        &self.rule_snapshot_id
    }
    pub fn target_positions(&self) -> &[PortfolioTargetPositionRecord] {
        &self.target_positions
    }
    pub fn orders(&self) -> &[PortfolioOrderRecord] {
        &self.orders
    }
    pub fn fills(&self) -> &[PortfolioFillRecord] {
        &self.fills
    }
    pub fn daily(&self) -> &[PortfolioDailySnapshot] {
        &self.daily
    }
    pub fn terminal_cash_cny(&self) -> f64 {
        self.terminal_cash_cny
    }
    pub fn terminal_nav_cny(&self) -> f64 {
        self.terminal_nav_cny
    }
    pub fn report(&self) -> &BacktestReport {
        &self.report
    }
    pub fn producer_code_hash(&self) -> &str {
        &self.producer_code_hash
    }
    pub fn deterministic_fingerprint(&self) -> &str {
        &self.deterministic_fingerprint
    }

    pub fn order(&self, order_id: &PortfolioOrderId) -> Option<&PortfolioOrderRecord> {
        self.orders
            .iter()
            .find(|order| order.order_id() == order_id)
    }

    pub fn filled_quantity(&self, order_id: &PortfolioOrderId) -> Result<u64, PortfolioError> {
        if self.order(order_id).is_none() {
            return Err(PortfolioError::MissingOwner {
                id: order_id.as_str().into(),
            });
        }
        self.fills
            .iter()
            .filter(|fill| fill.order_id() == order_id)
            .try_fold(0_u64, |sum, fill| {
                sum.checked_add(fill.quantity())
                    .ok_or_else(|| PortfolioError::ResourceLimit {
                        detail: "Portfolio per-order fill quantity overflow".into(),
                    })
            })
    }

    pub fn terminal_residual(&self, order_id: &PortfolioOrderId) -> Result<u64, PortfolioError> {
        let order = self
            .order(order_id)
            .ok_or_else(|| PortfolioError::MissingOwner {
                id: order_id.as_str().into(),
            })?;
        order.terminal_residual(self.filled_quantity(order_id)?)
    }

    pub fn validate_owner(&self) -> Result<(), PortfolioError> {
        self.validate_shape()?;
        let fingerprint = self.computed_fingerprint()?;
        if self.id.as_str() != fingerprint || self.deterministic_fingerprint != fingerprint {
            return Err(PortfolioError::OwnerConflict {
                detail: "Portfolio execution identity differs from its payload".into(),
            });
        }
        Ok(())
    }

    pub fn validate_for_request(
        &self,
        request: &PortfolioRunRequest,
    ) -> Result<(), PortfolioError> {
        self.validate_owner()?;
        request.validate()?;
        if self.target_positions.len() > request.max_target_cells()
            || self.orders.len() > request.max_orders()
            || self.fills.len() > request.max_fills()
        {
            return Err(PortfolioError::ResourceLimit {
                detail: "Portfolio execution exceeds request target/order/fill caps".into(),
            });
        }
        for order in &self.orders {
            order.validate_identity(
                &self.preparation_id,
                request.execution().order_execution_model(),
            )?;
        }
        Ok(())
    }

    fn validate_shape(&self) -> Result<(), PortfolioError> {
        let target_positions_sorted = self.target_positions.windows(2).all(|pair| {
            (pair[0].at(), pair[0].instrument()) < (pair[1].at(), pair[1].instrument())
        });
        if !self.terminal_cash_cny.is_finite()
            || !self.terminal_nav_cny.is_finite()
            || self.terminal_cash_cny < -1e-12
            || self.terminal_nav_cny <= 0.0
            || !is_sha256(&self.producer_code_hash)
            || self.target_positions.is_empty()
            || !target_positions_sorted
            || self.target_positions.iter().any(|position| {
                position.target_id() != &self.target_id || position.validate_owner().is_err()
            })
            || self.daily.is_empty()
            || !self
                .daily
                .windows(2)
                .all(|pair| pair[0].date() < pair[1].date())
        {
            return Err(PortfolioError::OwnerConflict {
                detail: "Portfolio execution owner shape is invalid".into(),
            });
        }
        for order in &self.orders {
            order.validate_owner()?;
        }
        for fill in &self.fills {
            fill.validate_owner()?;
        }
        for lot in &self.terminal_lots {
            lot.validate_owner()?;
        }
        for daily in &self.daily {
            daily.validate_owner()?;
        }
        let mut orders = BTreeMap::new();
        for order in &self.orders {
            if order.target_id() != &self.target_id
                || orders.insert(order.order_id().as_str(), order).is_some()
            {
                return Err(PortfolioError::OwnerConflict {
                    detail: "Portfolio execution contains a duplicate or foreign order".into(),
                });
            }
        }
        let mut fill_ids = BTreeSet::new();
        let mut filled = BTreeMap::<&str, u64>::new();
        for fill in &self.fills {
            if !fill_ids.insert(fill.fill_id().as_str()) {
                return Err(PortfolioError::OwnerConflict {
                    detail: "Portfolio execution contains a duplicate fill".into(),
                });
            }
            let order = orders.get(fill.order_id().as_str()).ok_or_else(|| {
                PortfolioError::OwnerConflict {
                    detail: "Portfolio fill references an absent order".into(),
                }
            })?;
            if fill.instrument() != order.instrument()
                || fill.side() != order.side()
                || fill.at() < order.submitted_at()
                || fill.at() > order.deadline_at()
            {
                return Err(PortfolioError::OwnerConflict {
                    detail: "Portfolio fill disagrees with its order".into(),
                });
            }
            let quantity = filled.entry(fill.order_id().as_str()).or_default();
            *quantity = quantity.checked_add(fill.quantity()).ok_or_else(|| {
                PortfolioError::ResourceLimit {
                    detail: "Portfolio per-order fill quantity overflow".into(),
                }
            })?;
        }
        for order in &self.orders {
            let filled_quantity = filled.get(order.order_id().as_str()).copied().unwrap_or(0);
            order.validate_disposition(filled_quantity)?;
        }

        let last = self.daily.last().expect("validated nonempty daily");
        if last.cash_cny().to_bits() != self.terminal_cash_cny.to_bits()
            || last.nav_cny().to_bits() != self.terminal_nav_cny.to_bits()
            || self.report.dates != self.daily.iter().map(|row| row.date()).collect::<Vec<_>>()
            || [
                self.report.annualized_return,
                self.report.sharpe_ratio,
                self.report.max_drawdown,
                self.report.turnover,
                self.report.weight_turnover,
                self.report.win_rate,
                self.report.calmar_ratio,
                self.report.periods_per_year,
            ]
            .iter()
            .any(|value| !value.is_finite())
        {
            return Err(PortfolioError::OwnerConflict {
                detail: "Portfolio execution terminal account/report does not recompute".into(),
            });
        }
        let mut terminal_positions = BTreeMap::<InstrumentId, u64>::new();
        let mut lot_ids = BTreeSet::new();
        for lot in &self.terminal_lots {
            if !lot_ids.insert(lot.deterministic_fingerprint.as_str()) {
                return Err(PortfolioError::OwnerConflict {
                    detail: "Portfolio terminal lot roster contains a duplicate".into(),
                });
            }
            let quantity = terminal_positions.entry(lot.instrument).or_default();
            *quantity = quantity.checked_add(lot.quantity).ok_or_else(|| {
                PortfolioError::ResourceLimit {
                    detail: "Portfolio terminal position overflow".into(),
                }
            })?;
        }
        let terminal_positions = terminal_positions.into_iter().collect::<Vec<_>>();
        if terminal_positions != last.positions() {
            return Err(PortfolioError::OwnerConflict {
                detail: "Portfolio terminal lots differ from the final daily positions".into(),
            });
        }
        Ok(())
    }

    fn computed_fingerprint(&self) -> Result<String, PortfolioError> {
        portfolio_owner_fingerprint(
            b"alfars.portfolio.execution\0",
            &UnsignedPortfolioExecution {
                preparation_id: &self.preparation_id,
                target_id: &self.target_id,
                market_replay_id: &self.market_replay_id,
                price_snapshot_id: &self.price_snapshot_id,
                rule_snapshot_id: &self.rule_snapshot_id,
                target_positions: &self.target_positions,
                orders: &self.orders,
                fills: &self.fills,
                terminal_lots: &self.terminal_lots,
                daily: &self.daily,
                terminal_cash_cny_bits: self.terminal_cash_cny.to_bits(),
                terminal_nav_cny_bits: self.terminal_nav_cny.to_bits(),
                report: &self.report,
                producer_code_hash: &self.producer_code_hash,
            },
        )
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PortfolioRunRecord {
    id: PortfolioRunId,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    semantic_commitment: String,
    preparation_id: PortfolioPreparationId,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    request_fingerprint: String,
    request: PortfolioRunRequest,
    target_id: PortfolioTargetId,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    target_fingerprint: String,
    market_replay_id: PortfolioMarketReplayId,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    market_replay_fingerprint: String,
    price_snapshot_id: PortfolioPriceSnapshotId,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    price_snapshot_fingerprint: String,
    rule_snapshot_id: PortfolioRuleSnapshotId,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    rule_snapshot_fingerprint: String,
    execution_id: PortfolioExecutionId,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    execution_fingerprint: String,
    resource_plan: PortfolioResourcePlan,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    dependency_edges: Vec<PortfolioDependencyEdge>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    producer_code_hash: String,
    #[serde(skip, default)]
    resolved_target: Option<PortfolioTargetSnapshot>,
    #[serde(skip, default)]
    resolved_execution: Option<PortfolioExecutionRecord>,
}

impl PartialEq for PortfolioRunRecord {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}

impl Eq for PortfolioRunRecord {}

#[derive(Serialize)]
struct PortfolioSemanticCommitment<'a> {
    preparation_id: &'a PortfolioPreparationId,
    request_fingerprint: &'a str,
    request: &'a PortfolioRunRequest,
    target_id: &'a PortfolioTargetId,
    target_fingerprint: &'a str,
    market_replay_id: &'a PortfolioMarketReplayId,
    market_replay_fingerprint: &'a str,
    price_snapshot_id: &'a PortfolioPriceSnapshotId,
    price_snapshot_fingerprint: &'a str,
    rule_snapshot_id: &'a PortfolioRuleSnapshotId,
    rule_snapshot_fingerprint: &'a str,
    execution_id: &'a PortfolioExecutionId,
    execution_fingerprint: &'a str,
    resource_plan: &'a PortfolioResourcePlan,
    producer_code_hash: &'a str,
}

#[derive(Serialize)]
struct UnsignedPortfolioRun<'a> {
    semantic_commitment: &'a str,
    preparation_id: &'a PortfolioPreparationId,
    request_fingerprint: &'a str,
    request: &'a PortfolioRunRequest,
    target_id: &'a PortfolioTargetId,
    target_fingerprint: &'a str,
    market_replay_id: &'a PortfolioMarketReplayId,
    market_replay_fingerprint: &'a str,
    price_snapshot_id: &'a PortfolioPriceSnapshotId,
    price_snapshot_fingerprint: &'a str,
    rule_snapshot_id: &'a PortfolioRuleSnapshotId,
    rule_snapshot_fingerprint: &'a str,
    execution_id: &'a PortfolioExecutionId,
    execution_fingerprint: &'a str,
    resource_plan: &'a PortfolioResourcePlan,
    dependency_edges: &'a [PortfolioDependencyEdge],
    producer_code_hash: &'a str,
}

impl PortfolioRunRecord {
    pub fn semantic_commitment_for(
        preparation: &PortfolioPreparationRecord,
        request: &PortfolioRunRequest,
        target: &PortfolioTargetSnapshot,
        execution: &PortfolioExecutionRecord,
    ) -> Result<String, PortfolioError> {
        Self::validate_construction_join(preparation, request, target, execution)?;
        let request_fingerprint = request.deterministic_fingerprint()?;
        let producer_code_hash = portfolio_run_producer_code_hash()?;
        portfolio_owner_fingerprint(
            b"alfars.portfolio.semantic-commitment\0",
            &PortfolioSemanticCommitment {
                preparation_id: preparation.id(),
                request_fingerprint: &request_fingerprint,
                request,
                target_id: target.id(),
                target_fingerprint: target.deterministic_fingerprint(),
                market_replay_id: preparation.market_replay_id(),
                market_replay_fingerprint: preparation.market_replay_fingerprint(),
                price_snapshot_id: preparation.price_snapshot_id(),
                price_snapshot_fingerprint: preparation.price_snapshot_fingerprint(),
                rule_snapshot_id: preparation.rule_snapshot_id(),
                rule_snapshot_fingerprint: preparation.rule_snapshot_fingerprint(),
                execution_id: execution.id(),
                execution_fingerprint: execution.deterministic_fingerprint(),
                resource_plan: preparation.resource_plan(),
                producer_code_hash: &producer_code_hash,
            },
        )
    }

    pub fn new(
        preparation: &PortfolioPreparationRecord,
        request: PortfolioRunRequest,
        target: PortfolioTargetSnapshot,
        execution: PortfolioExecutionRecord,
        dependency_edges: Vec<PortfolioDependencyEdge>,
    ) -> Result<Self, PortfolioError> {
        let semantic_commitment =
            Self::semantic_commitment_for(preparation, &request, &target, &execution)?;
        let request_fingerprint = request.deterministic_fingerprint()?;
        let producer_code_hash = portfolio_run_producer_code_hash()?;
        let mut owner = Self {
            id: PortfolioRunId::from_digest("0".repeat(64)),
            semantic_commitment,
            preparation_id: preparation.id().clone(),
            request_fingerprint,
            request,
            target_id: target.id().clone(),
            target_fingerprint: target.deterministic_fingerprint().into(),
            market_replay_id: preparation.market_replay_id().clone(),
            market_replay_fingerprint: preparation.market_replay_fingerprint().into(),
            price_snapshot_id: preparation.price_snapshot_id().clone(),
            price_snapshot_fingerprint: preparation.price_snapshot_fingerprint().into(),
            rule_snapshot_id: preparation.rule_snapshot_id().clone(),
            rule_snapshot_fingerprint: preparation.rule_snapshot_fingerprint().into(),
            execution_id: execution.id().clone(),
            execution_fingerprint: execution.deterministic_fingerprint().into(),
            resource_plan: preparation.resource_plan().clone(),
            dependency_edges,
            producer_code_hash,
            resolved_target: Some(target),
            resolved_execution: Some(execution),
        };
        owner.id = PortfolioRunId::from_digest(owner.computed_run_fingerprint()?);
        owner.validate_owner()?;
        Ok(owner)
    }

    pub fn id(&self) -> &PortfolioRunId {
        &self.id
    }
    pub fn semantic_commitment(&self) -> &str {
        &self.semantic_commitment
    }
    pub fn preparation_id(&self) -> &PortfolioPreparationId {
        &self.preparation_id
    }
    pub fn request_fingerprint(&self) -> &str {
        &self.request_fingerprint
    }
    pub fn request(&self) -> &PortfolioRunRequest {
        &self.request
    }
    pub fn target_id(&self) -> &PortfolioTargetId {
        &self.target_id
    }
    pub fn target_fingerprint(&self) -> &str {
        &self.target_fingerprint
    }
    pub fn market_replay_id(&self) -> &PortfolioMarketReplayId {
        &self.market_replay_id
    }
    pub fn market_replay_fingerprint(&self) -> &str {
        &self.market_replay_fingerprint
    }
    pub fn price_snapshot_id(&self) -> &PortfolioPriceSnapshotId {
        &self.price_snapshot_id
    }
    pub fn price_snapshot_fingerprint(&self) -> &str {
        &self.price_snapshot_fingerprint
    }
    pub fn rule_snapshot_id(&self) -> &PortfolioRuleSnapshotId {
        &self.rule_snapshot_id
    }
    pub fn rule_snapshot_fingerprint(&self) -> &str {
        &self.rule_snapshot_fingerprint
    }
    pub fn execution_id(&self) -> &PortfolioExecutionId {
        &self.execution_id
    }
    pub fn execution_fingerprint(&self) -> &str {
        &self.execution_fingerprint
    }
    pub fn resource_plan(&self) -> &PortfolioResourcePlan {
        &self.resource_plan
    }
    pub fn dependency_edges(&self) -> &[PortfolioDependencyEdge] {
        &self.dependency_edges
    }
    pub fn producer_code_hash(&self) -> &str {
        &self.producer_code_hash
    }
    pub fn target(&self) -> Option<&PortfolioTargetSnapshot> {
        self.resolved_target.as_ref()
    }
    pub fn execution(&self) -> Option<&PortfolioExecutionRecord> {
        self.resolved_execution.as_ref()
    }
    pub fn dates(&self) -> Option<&[Timestamp]> {
        self.target().map(PortfolioTargetSnapshot::dates)
    }
    pub fn assets(&self) -> Option<&[InstrumentId]> {
        self.target().map(PortfolioTargetSnapshot::instruments)
    }
    pub fn target_weights(&self) -> Option<&[f64]> {
        self.target().map(PortfolioTargetSnapshot::weights)
    }
    pub fn orders(&self) -> Option<&[PortfolioOrderRecord]> {
        self.execution().map(PortfolioExecutionRecord::orders)
    }
    pub fn fills(&self) -> Option<&[PortfolioFillRecord]> {
        self.execution().map(PortfolioExecutionRecord::fills)
    }
    pub fn daily(&self) -> Option<&[PortfolioDailySnapshot]> {
        self.execution().map(PortfolioExecutionRecord::daily)
    }
    pub fn report(&self) -> Option<&BacktestReport> {
        self.execution().map(PortfolioExecutionRecord::report)
    }

    pub fn validate_owner(&self) -> Result<(), PortfolioError> {
        self.request.validate()?;
        if !is_sha256(self.id.as_str())
            || !is_sha256(&self.semantic_commitment)
            || !is_sha256(self.preparation_id.as_str())
            || !is_sha256(&self.request_fingerprint)
            || !is_sha256(self.target_id.as_str())
            || !is_sha256(&self.target_fingerprint)
            || !is_sha256(self.market_replay_id.as_str())
            || !is_sha256(&self.market_replay_fingerprint)
            || !is_sha256(self.price_snapshot_id.as_str())
            || !is_sha256(&self.price_snapshot_fingerprint)
            || !is_sha256(self.rule_snapshot_id.as_str())
            || !is_sha256(&self.rule_snapshot_fingerprint)
            || !is_sha256(self.execution_id.as_str())
            || !is_sha256(&self.execution_fingerprint)
            || !is_sha256(&self.producer_code_hash)
            || self.request_fingerprint != self.request.deterministic_fingerprint()?
        {
            return Err(PortfolioError::OwnerConflict {
                detail: "Portfolio run owner shape or request join is invalid".into(),
            });
        }
        if self.semantic_commitment != self.computed_semantic_commitment()? {
            return Err(PortfolioError::OwnerConflict {
                detail: "Portfolio run semantic commitment differs from its inputs".into(),
            });
        }
        self.validate_edge_roster()?;
        match (&self.resolved_target, &self.resolved_execution) {
            (Some(target), Some(execution)) => self.validate_resolved_join(target, execution)?,
            (None, None) => {}
            _ => {
                return Err(PortfolioError::OwnerConflict {
                    detail: "Portfolio run has only one of its target/execution results attached"
                        .into(),
                });
            }
        }
        if self.id.as_str() != self.computed_run_fingerprint()? {
            return Err(PortfolioError::OwnerConflict {
                detail: "Portfolio run id differs from its complete unsigned owner".into(),
            });
        }
        Ok(())
    }

    fn validate_construction_join(
        preparation: &PortfolioPreparationRecord,
        request: &PortfolioRunRequest,
        target: &PortfolioTargetSnapshot,
        execution: &PortfolioExecutionRecord,
    ) -> Result<(), PortfolioError> {
        preparation.validate_owner()?;
        request.validate()?;
        target.validate_owner()?;
        execution.validate_for_request(request)?;
        let request_fingerprint = request.deterministic_fingerprint()?;
        if preparation.request_fingerprint() != request_fingerprint
            || target.request_fingerprint() != request_fingerprint
            || preparation.target_id() != target.id()
            || preparation.target_fingerprint() != target.deterministic_fingerprint()
            || preparation.input_binding_fingerprints() != target.input_binding_fingerprints()?
            || execution.preparation_id() != preparation.id()
            || execution.target_id() != target.id()
            || execution.market_replay_id() != preparation.market_replay_id()
            || execution.price_snapshot_id() != preparation.price_snapshot_id()
            || execution.rule_snapshot_id() != preparation.rule_snapshot_id()
        {
            return Err(PortfolioError::OwnerConflict {
                detail: "Portfolio preparation/request/target/execution owners do not exact-join"
                    .into(),
            });
        }
        Ok(())
    }

    fn validate_resolved_join(
        &self,
        target: &PortfolioTargetSnapshot,
        execution: &PortfolioExecutionRecord,
    ) -> Result<(), PortfolioError> {
        target.validate_owner()?;
        execution.validate_for_request(&self.request)?;
        if target.id() != &self.target_id
            || target.deterministic_fingerprint() != self.target_fingerprint
            || target.request_fingerprint() != self.request_fingerprint
            || execution.id() != &self.execution_id
            || execution.deterministic_fingerprint() != self.execution_fingerprint
            || execution.preparation_id() != &self.preparation_id
            || execution.target_id() != &self.target_id
            || execution.market_replay_id() != &self.market_replay_id
            || execution.price_snapshot_id() != &self.price_snapshot_id
            || execution.rule_snapshot_id() != &self.rule_snapshot_id
        {
            return Err(PortfolioError::OwnerConflict {
                detail: "Portfolio run metadata differs from its attached target/execution".into(),
            });
        }
        Ok(())
    }

    fn validate_edge_roster(&self) -> Result<(), PortfolioError> {
        if self.dependency_edges.len() != self.resource_plan.dependency_edges()
            || self.dependency_edges.len() > self.request.max_dependency_edges()
            || self.resource_plan.event_chunks() == 0
            || self.resource_plan.input_books() == 0
        {
            return Err(PortfolioError::OwnerConflict {
                detail: "Portfolio dependency-edge count differs from its resource plan".into(),
            });
        }
        for (index, edge) in self.dependency_edges.iter().enumerate() {
            edge.validate_owner()?;
            let ordinal = u32::try_from(index).map_err(|_| PortfolioError::ResourceLimit {
                detail: "Portfolio dependency-edge ordinal exceeds u32".into(),
            })?;
            if edge.ordinal() != ordinal || edge.from_commitment() != self.semantic_commitment {
                return Err(PortfolioError::OwnerConflict {
                    detail: "Portfolio dependency-edge source or ordinal is invalid".into(),
                });
            }
            if self.dependency_edges[..index]
                .iter()
                .any(|prior| prior.role() == edge.role() && prior.to_id() == edge.to_id())
            {
                return Err(PortfolioError::OwnerConflict {
                    detail: "Portfolio dependency-edge roster contains a duplicate endpoint".into(),
                });
            }
        }

        let mut cursor = 0usize;
        self.expect_edge(
            cursor,
            PortfolioDependencyRole::Request,
            &self.request_fingerprint,
            &self.request_fingerprint,
        )?;
        cursor += 1;
        self.expect_edge(
            cursor,
            PortfolioDependencyRole::Target,
            self.target_id.as_str(),
            &self.target_fingerprint,
        )?;
        cursor += 1;
        self.expect_edge(
            cursor,
            PortfolioDependencyRole::MarketReplay,
            self.market_replay_id.as_str(),
            &self.market_replay_fingerprint,
        )?;
        cursor += 1;
        for _ in 0..self.resource_plan.event_chunks() {
            let edge = self.expect_role(cursor, PortfolioDependencyRole::MarketChunk)?;
            if edge.to_id() != edge.to_fingerprint() {
                return Err(PortfolioError::OwnerConflict {
                    detail: "Portfolio market-chunk edge id/fingerprint do not exact-join".into(),
                });
            }
            cursor += 1;
        }
        self.expect_edge(
            cursor,
            PortfolioDependencyRole::PriceSnapshot,
            self.price_snapshot_id.as_str(),
            &self.price_snapshot_fingerprint,
        )?;
        cursor += 1;
        self.expect_edge(
            cursor,
            PortfolioDependencyRole::RuleSnapshot,
            self.rule_snapshot_id.as_str(),
            &self.rule_snapshot_fingerprint,
        )?;
        cursor += 1;

        let mut expected_opt_runs = self
            .request
            .sleeves()
            .iter()
            .flat_map(|sleeve| sleeve.ordered_opt_runs());
        for _ in 0..self.resource_plan.input_books() {
            let expected =
                expected_opt_runs
                    .next()
                    .ok_or_else(|| PortfolioError::OwnerConflict {
                        detail: "Portfolio resource plan has more Books than the request".into(),
                    })?;
            self.expect_edge(
                cursor,
                PortfolioDependencyRole::InputOptRun,
                expected.as_str(),
                expected.as_str(),
            )?;
            cursor += 1;
        }
        if expected_opt_runs.next().is_some() {
            return Err(PortfolioError::OwnerConflict {
                detail: "Portfolio resource plan has fewer Books than the request".into(),
            });
        }

        let execution_index = self.dependency_edges.len().checked_sub(1).ok_or_else(|| {
            PortfolioError::OwnerConflict {
                detail: "Portfolio dependency-edge roster is empty".into(),
            }
        })?;
        if cursor >= execution_index || execution_index - cursor > self.resource_plan.input_books()
        {
            return Err(PortfolioError::OwnerConflict {
                detail: "Portfolio InputStratRun edge count is invalid".into(),
            });
        }
        while cursor < execution_index {
            let edge = self.expect_role(cursor, PortfolioDependencyRole::InputStratRun)?;
            if edge.to_id() != edge.to_fingerprint() {
                return Err(PortfolioError::OwnerConflict {
                    detail: "Portfolio Strat-run edge id/fingerprint do not exact-join".into(),
                });
            }
            cursor += 1;
        }
        self.expect_edge(
            cursor,
            PortfolioDependencyRole::Execution,
            self.execution_id.as_str(),
            &self.execution_fingerprint,
        )?;

        if let Some(target) = &self.resolved_target {
            let strat_start =
                3 + self.resource_plan.event_chunks() + 2 + self.resource_plan.input_books();
            let mut expected_index = strat_start;
            for (binding_index, binding) in target.input_bindings().iter().enumerate() {
                if target.input_bindings()[..binding_index]
                    .iter()
                    .any(|prior| prior.strat_run_id() == binding.strat_run_id())
                {
                    continue;
                }
                self.expect_edge(
                    expected_index,
                    PortfolioDependencyRole::InputStratRun,
                    binding.strat_run_id(),
                    binding.strat_run_id(),
                )?;
                expected_index += 1;
            }
            if expected_index != execution_index {
                return Err(PortfolioError::OwnerConflict {
                    detail: "Portfolio Strat-run edges differ from first-occurrence binding order"
                        .into(),
                });
            }
        }
        Ok(())
    }

    fn expect_role(
        &self,
        index: usize,
        role: PortfolioDependencyRole,
    ) -> Result<&PortfolioDependencyEdge, PortfolioError> {
        let edge =
            self.dependency_edges
                .get(index)
                .ok_or_else(|| PortfolioError::OwnerConflict {
                    detail: "Portfolio dependency-edge roster is truncated".into(),
                })?;
        if edge.role() != role {
            return Err(PortfolioError::OwnerConflict {
                detail: "Portfolio dependency-edge role order is invalid".into(),
            });
        }
        Ok(edge)
    }

    fn expect_edge(
        &self,
        index: usize,
        role: PortfolioDependencyRole,
        to_id: &str,
        to_fingerprint: &str,
    ) -> Result<(), PortfolioError> {
        let edge = self.expect_role(index, role)?;
        if edge.to_id() != to_id || edge.to_fingerprint() != to_fingerprint {
            return Err(PortfolioError::OwnerConflict {
                detail: "Portfolio dependency-edge endpoint does not exact-join its owner".into(),
            });
        }
        Ok(())
    }

    fn computed_semantic_commitment(&self) -> Result<String, PortfolioError> {
        portfolio_owner_fingerprint(
            b"alfars.portfolio.semantic-commitment\0",
            &PortfolioSemanticCommitment {
                preparation_id: &self.preparation_id,
                request_fingerprint: &self.request_fingerprint,
                request: &self.request,
                target_id: &self.target_id,
                target_fingerprint: &self.target_fingerprint,
                market_replay_id: &self.market_replay_id,
                market_replay_fingerprint: &self.market_replay_fingerprint,
                price_snapshot_id: &self.price_snapshot_id,
                price_snapshot_fingerprint: &self.price_snapshot_fingerprint,
                rule_snapshot_id: &self.rule_snapshot_id,
                rule_snapshot_fingerprint: &self.rule_snapshot_fingerprint,
                execution_id: &self.execution_id,
                execution_fingerprint: &self.execution_fingerprint,
                resource_plan: &self.resource_plan,
                producer_code_hash: &self.producer_code_hash,
            },
        )
    }

    fn computed_run_fingerprint(&self) -> Result<String, PortfolioError> {
        portfolio_owner_fingerprint(
            b"alfars.portfolio.run\0",
            &UnsignedPortfolioRun {
                semantic_commitment: &self.semantic_commitment,
                preparation_id: &self.preparation_id,
                request_fingerprint: &self.request_fingerprint,
                request: &self.request,
                target_id: &self.target_id,
                target_fingerprint: &self.target_fingerprint,
                market_replay_id: &self.market_replay_id,
                market_replay_fingerprint: &self.market_replay_fingerprint,
                price_snapshot_id: &self.price_snapshot_id,
                price_snapshot_fingerprint: &self.price_snapshot_fingerprint,
                rule_snapshot_id: &self.rule_snapshot_id,
                rule_snapshot_fingerprint: &self.rule_snapshot_fingerprint,
                execution_id: &self.execution_id,
                execution_fingerprint: &self.execution_fingerprint,
                resource_plan: &self.resource_plan,
                dependency_edges: &self.dependency_edges,
                producer_code_hash: &self.producer_code_hash,
            },
        )
    }
}

fn portfolio_run_producer_code_hash() -> Result<String, PortfolioError> {
    portfolio_owner_fingerprint(
        b"alfars.portfolio.producer\0",
        &(
            env!("CARGO_PKG_VERSION"),
            alfars_core::build_info::git_hash(),
            "portfolio-t4-run-v1",
        ),
    )
}

#[cfg(test)]
mod target_position_tests {
    use super::PortfolioTargetPositionRecord;
    use crate::PortfolioTargetId;
    use alfars_core::ids::InstrumentId;
    use alfars_core::temporal::Timestamp;

    #[test]
    fn portfolio_t4_target_position_plan_projection_exact() {
        let position = PortfolioTargetPositionRecord::new(
            PortfolioTargetId::from_digest("11".repeat(32)),
            Timestamp::from_micros(86_400_000_000),
            "22".repeat(32),
            InstrumentId::new(600_000),
            300,
            12_345,
            1_000,
        )
        .unwrap();
        position.validate_owner().unwrap();
        assert_eq!(position.quantity, 300);
        assert_eq!(position.plan_quantity(), 300.0);
        assert_eq!(position.value_cny(), 3_703.5);
    }
}
