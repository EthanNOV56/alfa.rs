//! Pure cross-sectional numeric kernels (ADR-010; zero `alfars-data` coupling).
//!
//! Houses:
//! - Public caller-backed stateless cross-sectional row preprocessing kernels
//!   (`sorted_quantile`, `winsorize_row_in_place`, `standardize_row_in_place`,
//!   `FwlRowBasis`) and the authoritative exact `u128` 0-based quantile binning
//!   engine (`cs_qcut`).
//! - Crate-internal (`pub(crate)`) unified row-major DSL cross-sectional panel
//!   and row kernels (collapsing all 7 baseline `kernels` vs `fast_rolling` CS
//!   duplicates and eliminating `Vec<Vec<f64>>` full-panel transposes).

mod group_agg;
mod neutralize;
mod transform;

pub use group_agg::cs_qcut;
pub(crate) use group_agg::{
    CsAgg, panel_cs_aggregate, panel_cs_neighbor_agg_weights, panel_cs_qbucket, panel_cs_std,
    panel_cs_wmean,
};
pub use neutralize::FwlRowBasis;
pub(crate) use neutralize::{
    CsOlsOutput, cs_neutralize_f64, cs_orth_f64, cs_paired_ols, cs_regresi_f64, panel_cs_cap_neu,
};
pub use transform::{
    CsStandardizeMode, CsWinsorizeMode, MAD_NORMAL_SCALE, sorted_quantile,
    standardize_row_in_place, standardize_row_in_place_with_scratch, winsorize_row_in_place,
};
pub(crate) use transform::{
    panel_cs_count, panel_cs_demean, panel_cs_rank, panel_cs_rank_band, panel_cs_rank_desc,
    panel_cs_rank_gauss, panel_cs_rank_min_percentile, panel_cs_rank_pct, panel_cs_scale,
    panel_cs_top_k, panel_cs_winsor, panel_cs_winsorize_mad, panel_cs_winsorize_q, panel_cs_zscore,
};
