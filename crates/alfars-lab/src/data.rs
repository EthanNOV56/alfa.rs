//! Declarative data plane: `DataSpec` assembly, ephemeral in-memory expression
//! projection, `LabDataEnv`, panel lineage, `FactorValueRecord`, and panel
//! assembly (`ADR-020`).

pub mod data_env;
pub mod dataspec;
pub mod ephemeral_eval;
pub mod factor_record;
pub mod panel_assembly;
pub mod panel_lineage;

pub use data_env::{
    FactorDataRefs, FactorPoolInput, FactorUniverseMask, FactorUniverseSelection, LabDataEnv,
    PoolRef, date_to_ymd_i64, format_ymd, materialize_dataset_columns_on_demand, parse_date,
    parse_universe_filter, sync_dataset, sync_dataset_projected,
};
pub(crate) use data_env::{
    OnboardingPanelProvider, bound_calendar_epoch_days, data_resource_error, research_panel_query,
    research_share_exchange_query,
};
pub use dataspec::{
    DirectLabOptions, MaterializedDataSpec, SidecarJoinInput, cutoff_date_to_timestamp,
    materialize_data_spec,
};
pub use ephemeral_eval::{EphemeralEvalResult, EphemeralUniverseSpec};
pub use factor_record::{FactorValueProvenance, FactorValueRecord};
pub use panel_assembly::{FactorPanelAssembly, FactorPanelInputs, assemble_factor_panel};
pub(crate) use panel_assembly::{factor_direction_expression, resolve_factor_panel_inputs_key};
pub use panel_lineage::{
    FactorPanelLineage, FactorRevisionChainWire, FactorRevisionEntryWire, NamedDataRevision,
    NamedDataVersion, NamedPanelInputLineage, StableCalendarLineage, StablePanelVersion,
    StablePriceBasis, StableUniverseVersion, fast_panel_wire_digest,
};
pub(crate) use panel_lineage::{MarketRolePanel, factor_market_role};
