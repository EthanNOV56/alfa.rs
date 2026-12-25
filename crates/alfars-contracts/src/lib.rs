//! L0b financial domain contracts crate for `alfa.rs` (ADR-007 Stage 2b).
//!
//! Owns pure cross-layer domain DTOs, strongly typed cross-domain IDs,
//! object-safe read-only data-view traits, invariant validators, and
//! deterministic content fingerprints so all L1–L4 crates remain strictly
//! acyclic and isolated from heavy dependencies.
//!
//! Depends strictly on L0a `alfars-core` (zero L1–L4 deps, zero business
//! algorithms, zero `build.rs`, `#![forbid(unsafe_code)]`).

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
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap,
        missing_debug_implementations,
        clippy::derive_partial_eq_without_eq,
        clippy::trivially_copy_pass_by_ref,
        clippy::must_use_candidate,
        clippy::missing_const_for_fn,
    )
)]

pub mod alpha;
pub mod domain_ids;
pub mod governance;
pub mod market;
pub mod trading;

pub use alpha::signal::{
    InfoSet, MappingShape, SignConvention, Signal, SignalArtifactRef, SignalCtx, SignalError,
    SignalHealth, SignalMapping, SignalValues,
};
pub use governance::artifact_closure::{
    ARTIFACT_CLOSURE_FORMAT_VERSION, ArtifactClosure, ArtifactClosureId, ArtifactClosureIdInputs,
    ArtifactClosureInput, ArtifactKind, ClosureError, PromotionBinding, PromotionReceipt,
    WarehouseMode,
};
pub use governance::decision_facts::{
    BreakerVerdictFact, DecisionFact, RelaxCategory, RelaxDecisionFact, RiskInterventionFact,
};
pub use market::corporate_actions::{
    CorporateActionError, CorporateActionEvent, CorporateActionKind, ShareExchangeTerms,
};
pub use market::data_views::{
    BenchmarkWeightView, DailyReturnView, DailyStyleInputView, DailyStyleObservationsView,
    DailyStyleProjectionView, DataViewError, EffectiveChannelView, IndustryMembershipView,
    TerminationNoticeView,
};
pub use market::intraday::{
    IntradayBarAxis, IntradayContractError, L2BarTensorView, SessionSegment,
};
pub use market::missing::{MatrixError, MissingReason};
pub use market::prices::PriceView;
pub use trading::account_snapshot::{AccountSnapshotError, PositionTier, TieredAccountSnapshot};
