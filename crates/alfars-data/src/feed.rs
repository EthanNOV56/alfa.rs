//! Domain 4: Unified batch/streaming market feeds (`stream`), compact columnar
//! in-memory working pool (`pool`), and version-bound price query surface (`prices`).

pub mod pool;
pub mod prices;
pub mod stream;

pub use crate::schema::types::{event_timestamp, pool_contract_fingerprint};
pub use pool::{Pool, ResolvedExplicitUniverseSelection};
pub use prices::DataPool;
pub use stream::{Feed, MarketFeed};
