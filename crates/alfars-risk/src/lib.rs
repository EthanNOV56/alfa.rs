//! L2 pure-compute ex-ante risk modeling plane (`alfars-risk`, ADR-012).
//!
//! Stateless ex-ante covariance estimation, symmetric spectral conditioning, ex-ante portfolio
//! risk attribution, PCA / causal rolling PCA residual projection, and configurable
//! cross-sectional style-factor modeling. Strictly acyclic Rust 2024 layout
//! (`error` <- `{spectral, attribution, pca, styles}`; `{error, spectral}` <- `cov`),
//! `#![forbid(unsafe_code)]`, 7/7 strict lint ratchet, zero L1 dependencies, and 100% legacy-free.

#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        unreachable_pub,
        unused_crate_dependencies,
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::print_stdout,
        clippy::print_stderr,
        clippy::unused_self,
        clippy::allow_attributes_without_reason,
    )
)]

pub mod attribution;
pub mod cov;
pub mod error;
pub mod factor_model;
pub mod pca;
pub mod spectral;
pub mod styles;

pub use attribution::{
    marginal_risk_contribution, portfolio_variance, portfolio_vol, risk_contributions,
};
pub use cov::{
    CompactCovarianceView, CovarianceMatrix, CovarianceRef, CovarianceView, LedoitWolfDeclaration,
    LowRankCovariance, MaskedCovarianceEstimate, MaskedCovarianceMethod, RiskModelId,
    compact_ledoit_wolf_from_view, compact_lw_workspace_bytes, count_finite_returns_in_window,
    dense_lw_workspace_bytes, diagonal_variance_masked, estimate_masked_covariance,
    estimate_masked_covariance_factorized, ewma_covariance_pairwise_psd, expand_to_dense,
    ledoit_wolf_from_view, ledoit_wolf_pairwise_psd, sample_covariance_complete_case,
};
pub use error::RiskError;
pub use factor_model::{
    StructuralFactorRiskConfig, StructuralFactorRiskEstimate, estimate_structural_factor_risk,
};
pub use pca::{PcaConfig, PcaFit, RollingPcaResiduals, fit_pca_top_k, rolling_pca_residuals};
pub use spectral::{
    condition_number, effective_rank_eigen, project_psd_in_place, shrink_off_diagonal,
};
pub use styles::{
    DailyStyleDeclaration, DailyStyleMissingReason, DailyStyleReport,
    ExposurePreprocessDeclaration, PureStylePortfolioReport, StyleDescriptorKind,
    StyleExposureInput, StyleExposureView, StyleModelPreset, daily_styles,
    daily_styles_from_observations, projected_daily_styles, projected_pure_style_portfolios,
    pure_style_portfolios, pure_style_portfolios_with_pins, style_exposures,
};

#[cfg(test)]
mod tests;
