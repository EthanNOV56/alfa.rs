//! Venue adapter seam (executor-surface §1.3; algo reconcile-facts A-05).

use crate::Fill;
use crate::error::ExecError;
use crate::order::{CancelReplaceRequest, Order, OrderId, OrderStatus, OrderVersion};
use alfars_core::temporal::Timestamp;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VenueCapability {
    MarketOrder,
    LimitOrder,
    Fok,
    Fak,
    CancelReplace,
    AlgoOrder,
}

#[derive(Debug, Clone, PartialEq)]
pub struct VenueContract {
    pub name: String,
    pub version: String,
    pub capabilities: Vec<VenueCapability>,
    pub session: VenueSession,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VenueSession {
    Connecting,
    Ready,
    Failover,
    Disconnected,
    Closing,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VenueOrderId(pub u64);

#[derive(Debug, Clone, PartialEq)]
pub struct VenueOrderUpdate {
    pub order: OrderId,
    pub venue_order_id: VenueOrderId,
    pub status: OrderStatus,
    pub fills: Vec<Fill>,
    pub at: Timestamp,
    pub seq: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct VenuePreflightProbe {
    pub probe_id: String,
    pub ok: bool,
    pub checked_at: Timestamp,
    pub details: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct VenueReportStream {
    _private: (),
}

pub trait VenueAdapter {
    fn submit(&mut self, order: &Order) -> Result<VenueOrderId, ExecError>;
    fn cancel(&mut self, order: &OrderId, version: OrderVersion) -> Result<(), ExecError>;
    fn replace(&mut self, req: &CancelReplaceRequest) -> Result<VenueOrderId, ExecError>;
    fn poll(&mut self) -> Vec<VenueOrderUpdate>;
    fn preflight(&self) -> VenuePreflightProbe;
    fn contract(&self) -> VenueContract;
    fn session(&self) -> VenueSession;
}
