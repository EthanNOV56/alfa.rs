//! Market domain contracts: missingness ontology, prices, corporate actions,
//! and object-safe read-only data-view traits.

pub mod corporate_actions;
pub mod data_views;
pub mod intraday;
pub mod missing;
pub mod prices;

pub use corporate_actions::{
    CorporateActionError, CorporateActionEvent, CorporateActionKind, ShareExchangeTerms,
};
pub use data_views::{
    BenchmarkWeightView, DailyReturnView, DailyStyleInputView, DailyStyleObservationsView,
    DailyStyleProjectionView, DataViewError, EffectiveChannelView, IndustryMembershipView,
    TerminationNoticeView,
};
pub use intraday::{IntradayBarAxis, IntradayContractError, L2BarTensorView, SessionSegment};
pub use missing::{MatrixError, MissingReason};
pub use prices::PriceView;
