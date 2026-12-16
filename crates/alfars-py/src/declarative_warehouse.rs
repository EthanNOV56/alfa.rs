//! PyO3 surface for declarative, asset-agnostic FactorWarehouse (`AF-107`, `AF-111`, `AF-112`, `AF-113`).

mod candidate;
mod client;
mod records;
mod reports;

pub(crate) use candidate::{
    PyFactorCandidate, PyFactorReservation, PyFactorWarehouseConfig, UNBOUND_WAREHOUSE_MSG,
    alias_record_to_py_candidate, extract_declarative_candidate, map_warehouse_err,
    parse_opt_iso_date, resolve_store_dir_arg,
};
pub(crate) use client::{PyFactorBoardServer, PyFactorWarehouse};
pub(crate) use records::PyDeclarativeFactorRecord;
pub(crate) use reports::{
    PyDeclarativeFactorBatchReport, PyDeclarativeFactorHistory, PyDeclarativeFactorPage,
    parse_freshness_filter, parse_lifecycle_filter, parse_opt_role, resolve_default_freshness,
};
