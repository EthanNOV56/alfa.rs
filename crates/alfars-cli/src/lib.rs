#![forbid(unsafe_code)]
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::panic))]

//! Internal library modules shared by `alfars-cli` binaries.
//!
//! Per ADR-008 and ADR-022, write-side external data acquisition (vendor HTTP
//! fetchers, rate-limiters, raw `.json.lz4` archival, Hive migration) and
//! distributed cluster CLI runners live in L4 `alfars-cli`.

pub mod cluster;
pub mod ingest;
