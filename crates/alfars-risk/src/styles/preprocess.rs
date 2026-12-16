//! Unified cross-sectional winsorization, standardization, and sealed style exposure views.

use alfars_core::codec::canonical_json::Sha256Sink;
use alfars_core::time::{MarketTz, Timestamp, TradingDate};

use super::{finish_hex, hash_bytes, hash_str};
use crate::error::RiskError;

const STYLE_INPUT_DOMAIN: &[u8] = b"alfars.opt-style-input\0";
const STYLE_VIEW_DOMAIN: &[u8] = b"alfars.opt-style-view\0";

/// Exact serializable per-column winsorization & z-score parameters
/// (preserves exact field order of baseline `StyleTransform` for bit-exact fingerprints).
#[derive(Debug, Clone, serde::Serialize)]
pub(crate) struct CrossSectionTransform {
    pub lower: Option<f64>,
    pub upper: Option<f64>,
    pub mean: f64,
    pub std: f64,
}

/// Compute order-statistic winsorization bounds `(ordered[floor(q*(m-1))], ordered[ceil((1-q)*(m-1))])`
/// over finite values using `f64::total_cmp`. Returns `None` if `values` is empty.
pub(crate) fn winsorize_bounds(values: &[f64], quantile: f64) -> Option<(f64, f64)> {
    if values.is_empty() {
        return None;
    }
    let mut ordered = values.to_vec();
    ordered.sort_by(f64::total_cmp);
    let last = ordered.len() - 1;
    let lower = ((quantile * last as f64).floor() as usize).min(last);
    let upper = (((1.0 - quantile) * last as f64).ceil() as usize).min(last);
    Some((ordered[lower], ordered[upper]))
}

/// Compute sample mean and `ddof = 1` sample standard deviation over finite values.
/// Returns `None` if `values.len() < 2`, either moment is non-finite, or `std <= 0.0`.
pub(crate) fn mean_std_ddof1(values: &[f64]) -> Option<(f64, f64)> {
    if values.len() < 2 {
        return None;
    }
    let mean = so_stats::mean(values).ok()?;
    let std = so_stats::std_dev(values, 1).ok()?;
    (mean.is_finite() && std.is_finite() && std > 0.0).then_some((mean, std))
}

/// Fit optional quantile winsorization bounds and `ddof = 1` z-score parameters on a population slice.
pub(crate) fn fit_winsorize_and_standardize(
    population_values: &[f64],
    winsorize_quantile: Option<f64>,
) -> Option<CrossSectionTransform> {
    let mut column = population_values.to_vec();
    let bounds = winsorize_quantile
        .filter(|_| !column.is_empty())
        .and_then(|q| winsorize_bounds(&column, q));
    if let Some((lo, hi)) = bounds {
        for value in &mut column {
            *value = value.clamp(lo, hi);
        }
    }
    let (mean, std) = mean_std_ddof1(&column)?;
    Some(CrossSectionTransform {
        lower: bounds.map(|b| b.0),
        upper: bounds.map(|b| b.1),
        mean,
        std,
    })
}

/// Apply optional quantile winsorization and optional `ddof = 1` standardization in place
/// over an active slice.
pub(crate) fn winsorize_and_standardize_in_place(
    values: &mut [f64],
    winsorize_quantile: Option<f64>,
    standardize: bool,
) -> Result<(), RiskError> {
    if let Some(quantile) = winsorize_quantile
        && let Some((low, high)) = winsorize_bounds(values, quantile)
    {
        for value in values.iter_mut() {
            *value = value.clamp(low, high);
        }
    }
    if standardize {
        if values.len() < 2 {
            return Err(RiskError::InvalidInput(
                "style needs at least two cells to standardize".into(),
            ));
        }
        let (mean, std) = mean_std_ddof1(values).ok_or_else(|| {
            RiskError::InvalidInput("style has nonpositive sample standard deviation".into())
        })?;
        for value in values.iter_mut() {
            *value = (*value - mean) / std;
        }
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExposurePreprocessDeclaration {
    pub winsorize_quantile: Option<f64>,
    pub standardize: bool,
}

impl ExposurePreprocessDeclaration {
    /// Reject non-finite `winsorize_quantile` or values outside the strictly open interval `(0.0, 0.5)`.
    pub fn validate(&self) -> Result<(), RiskError> {
        if self
            .winsorize_quantile
            .is_some_and(|quantile| !quantile.is_finite() || quantile <= 0.0 || quantile >= 0.5)
        {
            return Err(RiskError::InvalidInput(
                "winsorize_quantile must lie in (0, 0.5)".into(),
            ));
        }
        Ok(())
    }
}

/// Crate-private construction prevents callers from injecting a style matrix
/// without the exact Expr owner fingerprints that produced it.
#[derive(Debug, Clone, PartialEq)]
pub struct StyleExposureInput {
    at: TradingDate,
    asset_keys: Vec<u64>,
    names: Vec<String>,
    row_major_values: Vec<f64>,
    participation: Vec<bool>,
    source_fingerprints: Vec<String>,
    preprocessing: Vec<ExposurePreprocessDeclaration>,
    fingerprint: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct StyleExposureView {
    at: TradingDate,
    asset_keys: Vec<u64>,
    names: Vec<String>,
    row_major_values: Vec<f64>,
    preprocessing: Vec<ExposurePreprocessDeclaration>,
    source_fingerprints: Vec<String>,
    fingerprint: String,
}

impl StyleExposureInput {
    pub fn from_owner_values(
        at: TradingDate,
        asset_keys: Vec<u64>,
        names: Vec<String>,
        row_major_values: Vec<f64>,
        participation: Vec<bool>,
        source_fingerprints: Vec<String>,
        preprocessing: Vec<ExposurePreprocessDeclaration>,
    ) -> Result<Self, RiskError> {
        let cells = asset_keys
            .len()
            .checked_mul(names.len())
            .ok_or_else(|| RiskError::InvalidInput("style matrix shape overflow".into()))?;
        if asset_keys.is_empty()
            || names.is_empty()
            || row_major_values.len() != cells
            || participation.len() != cells
            || source_fingerprints.len() != names.len()
            || preprocessing.len() != names.len()
        {
            return Err(RiskError::InvalidInput(
                "style owner axes/value/mask/provenance shapes differ".into(),
            ));
        }
        if !asset_keys.windows(2).all(|pair| pair[0] < pair[1]) {
            return Err(RiskError::InvalidInput(
                "style asset keys must be strictly increasing".into(),
            ));
        }
        let mut seen = std::collections::BTreeSet::new();
        for name in &names {
            if name.trim().is_empty() || !seen.insert(name.as_str()) {
                return Err(RiskError::InvalidInput(
                    "style names must be nonempty and duplicate-free in declaration order".into(),
                ));
            }
        }
        if source_fingerprints
            .iter()
            .any(|value| value.len() != 64 || !value.bytes().all(|byte| byte.is_ascii_hexdigit()))
        {
            return Err(RiskError::InvalidInput(
                "style source fingerprints must be 64 hex characters".into(),
            ));
        }
        if participation.iter().any(|active| !*active) {
            return Err(RiskError::InvalidInput(
                "closed neutral style profile requires every exact-axis cell active".into(),
            ));
        }
        for (value, active) in row_major_values.iter().zip(&participation) {
            if *active && !value.is_finite() {
                return Err(RiskError::InvalidInput(
                    "active style cell is missing or nonfinite".into(),
                ));
            }
        }
        for declaration in &preprocessing {
            declaration.validate()?;
        }
        let mut sink = Sha256Sink::new();
        hash_bytes(&mut sink, STYLE_INPUT_DOMAIN)?;
        hash_bytes(&mut sink, &at.days().to_be_bytes())?;
        for asset in &asset_keys {
            hash_bytes(&mut sink, &asset.to_be_bytes())?;
        }
        for name in &names {
            hash_str(&mut sink, name)?;
        }
        for value in &row_major_values {
            hash_bytes(&mut sink, &value.to_bits().to_be_bytes())?;
        }
        for active in &participation {
            hash_bytes(&mut sink, &[u8::from(*active)])?;
        }
        for source in &source_fingerprints {
            hash_str(&mut sink, source)?;
        }
        for declaration in &preprocessing {
            hash_bytes(
                &mut sink,
                &declaration
                    .winsorize_quantile
                    .map(f64::to_bits)
                    .unwrap_or(u64::MAX)
                    .to_be_bytes(),
            )?;
            hash_bytes(&mut sink, &[u8::from(declaration.standardize)])?;
        }
        Ok(Self {
            at,
            asset_keys,
            names,
            row_major_values,
            participation,
            source_fingerprints,
            preprocessing,
            fingerprint: finish_hex(sink),
        })
    }
}

impl StyleExposureView {
    pub fn at(&self) -> TradingDate {
        self.at
    }

    pub fn asset_keys(&self) -> &[u64] {
        &self.asset_keys
    }

    pub fn names(&self) -> &[String] {
        &self.names
    }

    pub fn values(&self) -> &[f64] {
        &self.row_major_values
    }

    pub fn preprocessing(&self) -> &[ExposurePreprocessDeclaration] {
        &self.preprocessing
    }

    pub fn source_fingerprints(&self) -> &[String] {
        &self.source_fingerprints
    }

    pub fn fingerprint(&self) -> &str {
        &self.fingerprint
    }
}

/// Preprocess a sealed `StyleExposureInput` at `at` (projected to civil date via `market_tz`).
pub fn style_exposures(
    input: StyleExposureInput,
    at: Timestamp,
    market_tz: MarketTz,
) -> Result<StyleExposureView, RiskError> {
    let requested_day = at
        .trading_date_in(market_tz)
        .map_err(|error| RiskError::InvalidInput(error.to_string()))?;
    if input.at != requested_day {
        return Err(RiskError::InvalidInput(
            "style input date differs from requested Risk timestamp".into(),
        ));
    }
    let n = input.asset_keys.len();
    let k = input.names.len();
    let mut output = input.row_major_values.clone();
    for dimension in 0..k {
        let active_indices: Vec<usize> = (0..n)
            .filter(|asset| input.participation[asset * k + dimension])
            .collect();
        if active_indices.is_empty() {
            return Err(RiskError::InvalidInput(format!(
                "style {:?} has no active cells",
                input.names[dimension]
            )));
        }
        let declaration = &input.preprocessing[dimension];
        let mut column: Vec<f64> = active_indices
            .iter()
            .map(|asset| output[asset * k + dimension])
            .collect();
        winsorize_and_standardize_in_place(
            &mut column,
            declaration.winsorize_quantile,
            declaration.standardize,
        )
        .map_err(|err| {
            RiskError::InvalidInput(format!("style {:?}: {err}", input.names[dimension]))
        })?;
        for (&asset, value) in active_indices.iter().zip(column) {
            output[asset * k + dimension] = value;
        }
    }
    let mut sink = Sha256Sink::new();
    hash_bytes(&mut sink, STYLE_VIEW_DOMAIN)?;
    hash_str(&mut sink, &input.fingerprint)?;
    for value in &output {
        hash_bytes(&mut sink, &value.to_bits().to_be_bytes())?;
    }
    Ok(StyleExposureView {
        at: input.at,
        asset_keys: input.asset_keys,
        names: input.names,
        row_major_values: output,
        preprocessing: input.preprocessing,
        source_fingerprints: input.source_fingerprints,
        fingerprint: finish_hex(sink),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::synthetic_sha256;

    #[test]
    fn exposure_preprocess_validation_and_cs_kernel_offline() {
        assert!(
            ExposurePreprocessDeclaration {
                winsorize_quantile: Some(0.01),
                standardize: true,
            }
            .validate()
            .is_ok()
        );
        assert!(
            ExposurePreprocessDeclaration {
                winsorize_quantile: Some(0.0),
                standardize: true,
            }
            .validate()
            .is_err()
        );
        assert!(
            ExposurePreprocessDeclaration {
                winsorize_quantile: Some(0.5),
                standardize: true,
            }
            .validate()
            .is_err()
        );
        assert!(
            ExposurePreprocessDeclaration {
                winsorize_quantile: Some(f64::NAN),
                standardize: true,
            }
            .validate()
            .is_err()
        );

        // Discrete lower/higher order-statistic quantile bounds on 5 values (last = 4):
        // q = 0.25 => floor(1.0) = 1 (val 1.0), ceil(3.0) = 3 (val 3.0).
        let sample = vec![-100.0, 1.0, 2.0, 3.0, 100.0];
        assert_eq!(winsorize_bounds(&sample, 0.25), Some((1.0, 3.0)));
        assert_eq!(winsorize_bounds(&[], 0.25), None);

        let mut col = sample.clone();
        winsorize_and_standardize_in_place(&mut col, Some(0.25), true).unwrap();
        let mean = col.iter().sum::<f64>() / col.len() as f64;
        let var = col.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (col.len() - 1) as f64;
        assert!(mean.abs() < 1e-12);
        assert!((var - 1.0).abs() < 1e-12);
        // Clamped endpoints must match inner winsorized peers identically.
        assert!((col[0] - col[1]).abs() < 1e-14);
        assert!((col[4] - col[3]).abs() < 1e-14);

        // Constant cross-section fails when standardize=true and succeeds when standardize=false.
        let mut constant = vec![5.0, 5.0, 5.0, 5.0];
        assert!(winsorize_and_standardize_in_place(&mut constant, None, true).is_err());
        assert!(winsorize_and_standardize_in_place(&mut constant, None, false).is_ok());
        assert!(fit_winsorize_and_standardize(&constant, Some(0.1)).is_none());

        // Direct mean_std_ddof1 edge cases & analytical parity.
        assert_eq!(mean_std_ddof1(&[]), None);
        assert_eq!(mean_std_ddof1(&[1.0]), None);
        assert_eq!(mean_std_ddof1(&[3.0, 3.0, 3.0]), None);
        assert_eq!(mean_std_ddof1(&[1.0, f64::NAN, 3.0]), None);
        assert_eq!(mean_std_ddof1(&[1.0, f64::INFINITY, 3.0]), None);
        let (m, s) = mean_std_ddof1(&[1.0, 2.0, 3.0, 4.0]).unwrap();
        assert!((m - 2.5).abs() <= 1e-15);
        assert!((s - (5.0_f64 / 3.0).sqrt()).abs() <= 1e-15);
    }

    #[test]
    fn style_exposures_offline_market_tz_and_owner_validation() {
        // 2025-01-02T20:00:00Z => 2025-01-02 in UTC and UTC-5, 2025-01-03 in Asia/Shanghai.
        let at = Timestamp::from_civil_utc(2025, 1, 2, 20, 0, 0, 0).unwrap();
        let keys = vec![10, 20, 30, 40, 50];
        let values = vec![-50.0, 1.0, 2.0, 3.0, 50.0];
        let src_fp = synthetic_sha256("expr-style-source");
        let decl = ExposurePreprocessDeclaration {
            winsorize_quantile: Some(0.25),
            standardize: true,
        };

        for tz in [
            MarketTz::AsiaShanghai,
            MarketTz::Utc,
            MarketTz::FixedOffsetMinutes(-300),
        ] {
            let day = at.trading_date_in(tz).unwrap();
            let input = StyleExposureInput::from_owner_values(
                day,
                keys.clone(),
                vec!["expr_style".into()],
                values.clone(),
                vec![true; keys.len()],
                vec![src_fp.clone()],
                vec![decl.clone()],
            )
            .unwrap();
            let view = style_exposures(input, at, tz).unwrap();
            assert_eq!(view.at(), day);
            assert_eq!(view.asset_keys(), &keys);
            assert_eq!(view.names(), &["expr_style"]);
            assert_eq!(view.source_fingerprints(), &[src_fp.as_str()]);
            assert_eq!(view.preprocessing(), std::slice::from_ref(&decl));
            assert_eq!(view.fingerprint().len(), 64);
            let mean: f64 = view.values().iter().sum::<f64>() / keys.len() as f64;
            let var: f64 = view
                .values()
                .iter()
                .map(|v| (v - mean).powi(2))
                .sum::<f64>()
                / (keys.len() - 1) as f64;
            assert!(mean.abs() < 1e-12);
            assert!((var - 1.0).abs() < 1e-12);
        }

        // Date mismatch between input day (UTC) and requested timezone (AsiaShanghai) fails closed.
        let utc_day = at.trading_date_in(MarketTz::Utc).unwrap();
        let mismatch_input = StyleExposureInput::from_owner_values(
            utc_day,
            keys.clone(),
            vec!["expr_style".into()],
            values.clone(),
            vec![true; keys.len()],
            vec![src_fp.clone()],
            vec![decl.clone()],
        )
        .unwrap();
        assert!(style_exposures(mismatch_input, at, MarketTz::AsiaShanghai).is_err());

        // Constant cross-section rejects when standardize=true.
        let constant_input = StyleExposureInput::from_owner_values(
            utc_day,
            keys.clone(),
            vec!["flat".into()],
            vec![2.0; keys.len()],
            vec![true; keys.len()],
            vec![src_fp.clone()],
            vec![decl.clone()],
        )
        .unwrap();
        assert!(style_exposures(constant_input, at, MarketTz::Utc).is_err());

        // Active NaN, false participation mask, unsorted keys, and bad hex fingerprint reject.
        assert!(
            StyleExposureInput::from_owner_values(
                utc_day,
                keys.clone(),
                vec!["expr_style".into()],
                vec![f64::NAN; keys.len()],
                vec![true; keys.len()],
                vec![src_fp.clone()],
                vec![decl.clone()],
            )
            .is_err()
        );
        assert!(
            StyleExposureInput::from_owner_values(
                utc_day,
                keys.clone(),
                vec!["expr_style".into()],
                values.clone(),
                vec![false; keys.len()],
                vec![src_fp.clone()],
                vec![decl.clone()],
            )
            .is_err()
        );
        assert!(
            StyleExposureInput::from_owner_values(
                utc_day,
                vec![20, 10, 30, 40, 50],
                vec!["expr_style".into()],
                values.clone(),
                vec![true; keys.len()],
                vec![src_fp],
                vec![decl.clone()],
            )
            .is_err()
        );
        assert!(
            StyleExposureInput::from_owner_values(
                utc_day,
                keys,
                vec!["expr_style".into()],
                values,
                vec![true; 5],
                vec!["not-64-hex".into()],
                vec![decl],
            )
            .is_err()
        );
    }
}
