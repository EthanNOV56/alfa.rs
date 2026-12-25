//! Pure-Rust declarative `Pipeline` execution runtime, hoisted live inference,
//! chronological pseudo-production replay, and physical truncation auditing
//! (`ADR-020`).

mod audit;
mod batch;
mod execute;
mod helpers;
mod live;
mod parity;
mod pseudo_prod;
mod pseudo_types;
mod roles_exec;
mod types;

pub use batch::{
    ParityAuditOptions, ParityAuditOutcome, PipelineBatchEntry, PipelineBatchOptions,
    PipelineBatchOutcome,
};
pub use execute::{PipelineRunner, pipeline_signal_opt_fingerprint};
pub use helpers::{
    DetailedMatrixCompare, DetailedUniverseCompare, ExternalFactorPanel, FunnelRow,
    LGBM_MONOTONE_KEY, LgbmOptionsParams, PipelineBookConfig, RawMatrix, SYNTHETIC_ZERO_ALPHA_EXPR,
    SYNTHETIC_ZERO_ALPHA_KEY, TruncationViolation, align_external_factor_matrix,
    default_fee_for_schedule, default_online_expert_pipeline_spec, effective_pipeline_factors,
    eval_lagged_factors_batch, eval_universe_mask_raw, extract_lgbm_spec_monotone,
    factor_record_from_matrix, is_alpha_free_risk_solver, lgbm_spec_to_options_params,
    naive_date_to_temporal, naive_window_to_date_range, parse_execution, parse_explicit_sizing,
    parse_fee_schedule, parse_limit_rule, parse_lot_rounding, parse_mode, parse_slippage_model,
    parse_tier, register_pipeline_universes, resolve_canonical_model_features,
    validate_lgbm_spec_monotone_af109, validate_online_expert_spec,
};
pub use live::{
    HoistedLiveContext, HoistedLiveStepOutput, align_raw_batch_matrix,
    build_hoisted_live_context_pure, canonicalize_bool_vec_by_symbols,
    evaluate_live_step_from_hoisted, extract_lagged_plane_row_at,
    resolve_rebalance_anchor_idx_live,
};
pub use parity::{
    compare_aligned_matrices_detailed, compare_callback_matrices_strict,
    compare_universe_matrices_detailed, update_per_key_max,
};
pub use pseudo_prod::run_pseudo_prod_pure;
pub use pseudo_types::{
    PSEUDO_PROD_CACHE_CAPACITY, PseudoProdCacheContext, PseudoProdCacheKey, PseudoProdOutcome,
    PseudoProdParityDayRow, PseudoProdParityReport, PseudoProdRequest, PseudoProdSummaryData,
    PseudoProdTargetCacheEntry, RoutingTableInput, extract_routing_symbol_panel,
    pseudo_prod_cache_get, pseudo_prod_cache_put, resolve_table_string_column,
    resolve_table_symbol_column,
};
pub use types::{
    PipelineLiveOptions, PipelineModelOutput, PipelineRunOptions, PipelineRunOutcome,
    PipelineSignalOutput, TruncationAuditOutcome, TruncationTableAuditOptions,
    filter_table_by_date_bounds,
};
