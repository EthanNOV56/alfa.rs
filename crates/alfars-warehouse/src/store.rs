//! Core content-addressed research artifact registry store (`FactorWarehouseStore`),
//! snapshot view (`FactorWarehouseView`), cluster-agnostic exclusive authority lease
//! (`WarehouseAuthorityLease`), prepared staging handles, and orphan audit sessions.
//!
//! Strictly acyclic (`→ {types, fs_adapter, parquet_io, query_index}`), zero `legacy::*`
//! imports, zero `parking_lot`, zero `sha2`.

mod lifecycle;
mod orphan_audit;
mod read;
mod write;

pub use lifecycle::{
    FactorWarehouseStore, FactorWarehouseView, PreparedArtifact, PreparedWarehouseBatch,
    WarehouseAuthorityLease, WarehouseOrphanAuditSession,
};

#[cfg(test)]
#[cfg(any(target_os = "linux", windows))]
pub(crate) use orphan_audit::{test_config, test_context};
