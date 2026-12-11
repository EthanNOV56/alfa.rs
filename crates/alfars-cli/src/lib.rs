#![forbid(unsafe_code)]
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::panic))]

//! Internal library modules shared by `alfars-cli` binaries.
//!
//! Per ADR-008, write-side external data acquisition (vendor HTTP fetchers,
//! rate-limiters, raw `.json.lz4` archival, Hive migration) lives in L4
//! `alfars-cli` rather than L1 `alfars-data`.

pub mod ingest;
pub mod lob_archive;
