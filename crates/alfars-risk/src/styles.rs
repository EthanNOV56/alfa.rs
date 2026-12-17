//! Cross-sectional style-factor modeling domain (`styles::{preprocess, descriptors, pure_portfolios}`; ADR-012).
//!
//! Strictly orthogonal to `cov` (`styles _|_ cov`); depends only on `crate::error::RiskError`,
//! L0 `alfars-core`/`alfars-contracts`, `so-linalg`, and `serde`.

use std::io::Write as _;

use alfars_core::codec::canonical_json::{Sha256Sink, canonical_json_to_vec};
use alfars_core::ids::Sha256Hex;

use crate::error::RiskError;

pub mod descriptors;
pub mod preprocess;
pub mod pure_portfolios;

pub use descriptors::{
    DailyStyleDeclaration, DailyStyleMissingReason, DailyStyleReport, StyleDescriptorKind,
    StyleModelPreset, daily_styles, daily_styles_from_observations, projected_daily_styles,
};
pub use preprocess::{
    ExposurePreprocessDeclaration, StyleExposureInput, StyleExposureView, style_exposures,
};
pub use pure_portfolios::{
    PureStylePortfolioReport, projected_pure_style_portfolios, pure_style_portfolios,
    pure_style_portfolios_with_pins,
};

fn hash_bytes(sink: &mut Sha256Sink, bytes: &[u8]) -> Result<(), RiskError> {
    sink.write_all(bytes)
        .map_err(|err| RiskError::ComputationFailed(format!("SHA-256 stream error: {err}")))
}

fn hash_str(sink: &mut Sha256Sink, value: &str) -> Result<(), RiskError> {
    hash_bytes(sink, &(value.len() as u64).to_be_bytes())?;
    hash_bytes(sink, value.as_bytes())
}

fn hash_canonical_json<T: serde::Serialize + ?Sized>(
    sink: &mut Sha256Sink,
    value: &T,
    error_prefix: &str,
) -> Result<(), RiskError> {
    let bytes = canonical_json_to_vec(value)
        .map_err(|err| RiskError::InvalidInput(format!("{error_prefix}: {err}")))?;
    hash_bytes(sink, &bytes)
}

fn finish_hex(sink: Sha256Sink) -> String {
    Sha256Hex::<()>::from_bytes(sink.finish().1).into_inner()
}
