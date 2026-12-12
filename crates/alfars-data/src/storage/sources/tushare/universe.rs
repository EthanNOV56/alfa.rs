//! PIT universe organ — closed-vocabulary dynamic-universe membership over the Tushare lake (L1).
//!
//! Thin facade over [`types`], [`resolve`], and [`lake`].

mod lake;
mod resolve;
pub(super) mod types;

pub(crate) use lake::UniverseEnvImpl;
pub use types::{
    BASE_ALIASES, EXCLUDE_VOCAB, ListingSource, RankBase, ResolvedUniverseSelection,
    ShenwanIndustryPanel, ShenwanLevel, UniverseDefinition, UniverseError, UniverseLake, cell_f64,
    cell_str, date_to_ymd, exclude_is_valid, parse_prev_close_lt, parse_rank_base, read_batch,
    shanghai_trading_date, visibility_cutoff,
};
