//! L3 Depth-0 Governance & Audit Plane (`alfars-audit`, ADR-017).
//!
//! Strictly acyclic, 100% legacy-free 9-module Rust 2024 governance & audit plane:
//! - Pure leaves (`0` internal deps): `error`, `exchange`
//! - Core DAG: `event` → `error`; `wal_log` → `event`; `state` → `{error, event, wal_log}`;
//!   `query` → `{event, state}`; `engine` → `{error, event, state, query, wal_log}`;
//!   `factor_decision` → `error`; `recon` → `error`

#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        unreachable_pub,
        unused_crate_dependencies,
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::print_stdout,
        clippy::print_stderr,
        clippy::unused_self,
        clippy::allow_attributes_without_reason,
    )
)]

pub mod engine;
pub mod error;
pub mod event;
pub mod exchange;
pub mod factor_decision;
pub mod query;
pub mod recon;
pub mod state;
pub mod wal_log;

pub use engine::{AuditEngine, AuditSinkHandle};
pub use error::AuditError;
pub use event::{
    AuditEventKind, AuditPayload, AuditSink, EventId, SignatureId, SignedAuditEvent, SignerHandle,
};
pub use exchange::{ExchangeAuditEntry, ExchangeKind};
pub use factor_decision::{
    FactorCurrentState, FactorDecisionEvent, FactorDecisionInput, FactorDecisionKind,
    FamilyDecisionEvent, FamilyDecisionInput, FamilyDecisionKind, replay_factor_decisions,
    replay_family_decisions,
};
pub use query::{AuditQuery, AuditResult};
pub use recon::{ExecutionReconcileReport, ExpectedFill, PlanTargetRef, reconcile_plan_fills};
pub use state::{RetentionKind, RetentionPolicy};
pub use wal_log::{
    AUDIT_WAL_FORMAT_VERSION, AuditWalConfig, AuditWalError, AuditWalLog, AuditWalRecord,
    DEFAULT_AUDIT_MAX_FILE_BYTES, DEFAULT_AUDIT_MAX_FRAME_BYTES, DEFAULT_AUDIT_MAX_JSON_DEPTH,
};
