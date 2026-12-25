//! Domain 3: Declarative columnar assembly (`dataspec`), multi-table & cross-frequency
//! PIT alignment (`align`), canonical aligned `(T × N)` panels (`core`), and
//! Rayon-parallel ephemeral dense panel construction (`dense`).

pub mod align;
pub mod core;
pub mod dataspec;
pub mod dense;
pub mod intraday_panel;

pub use core::{
    PANEL_CALENDAR_RULE_SCHEMA, PANEL_LAYOUT, PANEL_WIRE_MAX_SCALAR_WRITE_BYTES, PANEL_WIRE_SCHEMA,
    cn_equity_sessions, is_cumulative_adjusted_field, is_cumulative_adjusted_price_field,
    is_cumulative_adjusted_volume_field, raw_escape_hatch_physical_field,
    required_physical_input_fields,
};
pub use dense::{EphemeralChannel, EphemeralPanelBuild, build_ephemeral_panel};
pub use intraday_panel::{
    IntradayBarPanel, IntradayBarPanelBuffers, META_BAR_INTERVAL_MS, META_SESSION_SEGMENTS,
};
