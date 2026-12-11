//! Dynamic K-factor WLS-SVD unit-exposure pure-style diagnostic portfolios (ADR-012).
//! These are diagnostic factor-mimicking portfolios, not trading Books.

use std::collections::BTreeSet;
use std::sync::Arc;

use nalgebra::DMatrix;

use alfars_contracts::market::data_views::{
    DailyStyleInputView, DailyStyleProjectionView, IndustryMembershipView,
};
use alfars_core::codec::canonical_json::Sha256Sink;

use super::descriptors::{
    DailyStyleDeclaration, DailyStyleMissingReason, DailyStyleReport, StyleDescriptorKind,
    daily_styles,
};
use super::preprocess::StyleExposureView;
use super::{finish_hex, hash_bytes, hash_canonical_json};
use crate::error::RiskError;

const RANK_CUTOFF: f64 = 1e-12;
const EXPOSURE_TOLERANCE: f64 = 1e-9;

#[derive(Debug)]
pub struct PureStylePortfolioReport {
    styles: Arc<DailyStyleReport>,
    industries: Vec<String>,
    industry_names: Vec<String>,
    regression_weights: Vec<f64>,
    weights: Vec<f64>,
    style_exposures: Vec<f64>,
    industry_exposures: Vec<f64>,
    net_weights: Vec<f64>,
    gross_weights: Vec<f64>,
    singular_values: Vec<f64>,
    max_exposure_error: f64,
    fingerprint: String,
    estimated_allocation_bytes: usize,
    supported_rows: Vec<usize>,
    industry_fingerprint: String,
}

impl PureStylePortfolioReport {
    pub fn supported_rows(&self) -> &[usize] {
        &self.supported_rows
    }
    pub fn supported_exposures(&self) -> Result<StyleExposureView, RiskError> {
        self.styles.exposures_for_rows(&self.supported_rows)
    }
    pub fn industry_fingerprint(&self) -> &str {
        &self.industry_fingerprint
    }
    pub fn styles(&self) -> &DailyStyleReport {
        &self.styles
    }
    pub fn styles_owner(&self) -> Arc<DailyStyleReport> {
        Arc::clone(&self.styles)
    }
    pub fn industries(&self) -> &[String] {
        &self.industries
    }
    pub fn industry_names(&self) -> &[String] {
        &self.industry_names
    }
    pub fn regression_weights(&self) -> &[f64] {
        &self.regression_weights
    }
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }
    pub fn style_exposures(&self) -> &[f64] {
        &self.style_exposures
    }
    pub fn industry_exposures(&self) -> &[f64] {
        &self.industry_exposures
    }
    pub fn net_weights(&self) -> &[f64] {
        &self.net_weights
    }
    pub fn gross_weights(&self) -> &[f64] {
        &self.gross_weights
    }
    pub fn singular_values(&self) -> &[f64] {
        &self.singular_values
    }
    pub fn max_exposure_error(&self) -> f64 {
        self.max_exposure_error
    }
    pub fn fingerprint(&self) -> &str {
        &self.fingerprint
    }
    pub fn estimated_allocation_bytes(&self) -> usize {
        self.estimated_allocation_bytes
    }
}

fn invalid(detail: impl Into<String>) -> RiskError {
    RiskError::InvalidInput(format!("pure style portfolios: {}", detail.into()))
}

fn supported_rows(styles: &DailyStyleReport, allow_pins: bool) -> Result<Vec<usize>, RiskError> {
    let k = styles.style_names().len();
    if k == 0 {
        return Err(invalid("style report has zero descriptors"));
    }
    let mut rows = Vec::with_capacity(styles.asset_keys().len());
    for i in 0..styles.asset_keys().len() {
        let mut complete = true;
        for col in 0..k {
            let cell = i * k + col;
            match (styles.values()[cell], styles.missing_reasons()[cell]) {
                (Some(v), None) if v.is_finite() => {}
                (
                    None,
                    Some(
                        DailyStyleMissingReason::SourceMissing
                        | DailyStyleMissingReason::InsufficientHistory,
                    ),
                ) if allow_pins => {
                    complete = false;
                }
                _ => {
                    return Err(invalid(format!(
                        "incomplete styles: {} {} {:?}",
                        styles.symbols()[i],
                        styles.style_names()[col],
                        styles.missing_reasons()[cell]
                    )));
                }
            }
        }
        if complete {
            rows.push(i);
        }
    }
    Ok(rows)
}

fn solve_weights(x: &DMatrix<f64>, q: &[f64], k: usize) -> Result<(Vec<f64>, Vec<f64>), RiskError> {
    let (n, p) = x.shape();
    if k == 0 || p < k || n < p || q.len() != n {
        return Err(invalid(
            "insufficient assets for the full industry/style basis",
        ));
    }
    if x.iter().any(|v| !v.is_finite()) || q.iter().any(|v| !v.is_finite() || *v <= 0.0) {
        return Err(invalid("nonfinite basis or nonpositive regression weight"));
    }
    let b = DMatrix::from_fn(n, p, |i, j| q[i].sqrt() * x[(i, j)]);
    let svd = b
        .try_svd(true, true, 1e-14, 100_000)
        .ok_or_else(|| invalid("SVD did not converge"))?;
    let singular_values = svd.singular_values.as_slice().to_vec();
    let largest = singular_values[0];
    if !largest.is_finite()
        || largest <= 0.0
        || singular_values
            .iter()
            .any(|s| !s.is_finite() || *s <= RANK_CUTOFF * largest)
    {
        return Err(invalid("rank-deficient industry/style basis"));
    }
    let u = svd.u.ok_or_else(|| invalid("SVD lacks left vectors"))?;
    let vt = svd.v_t.ok_or_else(|| invalid("SVD lacks right vectors"))?;
    let mut weights = vec![0.0; n * k];
    for i in 0..n {
        for col in 0..k {
            weights[i * k + col] = q[i].sqrt()
                * (0..p)
                    .map(|j| u[(i, j)] * vt[(j, p - k + col)] / singular_values[j])
                    .sum::<f64>();
        }
    }
    if weights.iter().any(|w| !w.is_finite()) {
        return Err(invalid("nonfinite holdings"));
    }
    Ok((weights, singular_values))
}

/// Projected pure-style portfolios computed on the complete eligible intersection of a
/// precomputed `DailyStyleReport`.
pub fn projected_pure_style_portfolios(
    input: &dyn DailyStyleProjectionView,
    styles: Arc<DailyStyleReport>,
    cap: usize,
) -> Result<PureStylePortfolioReport, RiskError> {
    if styles.estimated_allocation_bytes() > cap {
        return Err(invalid("projected pure parent exceeds cap"));
    }
    let k = styles.style_names().len();
    if k == 0 {
        return Err(invalid("style report has zero descriptors"));
    }
    let complete = styles.covariance_rows(input)?;
    let rows: Vec<_> = input
        .eligible_rows()
        .iter()
        .copied()
        .filter(|i| complete.binary_search(i).is_ok())
        .collect();
    if rows.is_empty() {
        return Err(invalid("empty projected pure support"));
    }
    let n = rows.len();
    let p = input
        .industries_view()
        .industries()
        .iter()
        .collect::<BTreeSet<_>>()
        .len()
        .checked_add(k)
        .ok_or_else(|| invalid("pure basis size overflow"))?;
    let workspace = n
        .checked_mul(p)
        .and_then(|v| v.checked_add(p.checked_mul(p)?))
        .and_then(|v| v.checked_add(n.checked_mul(k)?))
        .and_then(|v| v.checked_mul(256))
        .and_then(|v| v.checked_add(n.checked_mul(4096)?))
        .and_then(|v| v.checked_add(65536))
        .ok_or_else(|| invalid("projected pure allocation overflow"))?;
    styles
        .estimated_allocation_bytes()
        .checked_add(workspace)
        .filter(|v| *v <= cap)
        .ok_or_else(|| invalid("projected pure workspace exceeds cap"))?;
    let compact = styles.project_rows(&rows)?;
    let membership = input
        .industries_view()
        .project_assets(compact.asset_keys())
        .map_err(|e| invalid(e.to_string()))?;
    build_pure(compact, membership.as_ref(), workspace, false)
}

/// Strict pure-style portfolios requiring complete finite styles for all assets.
pub fn pure_style_portfolios(
    input: &dyn DailyStyleInputView,
    declaration: &DailyStyleDeclaration,
    max_task_allocation_bytes: usize,
) -> Result<PureStylePortfolioReport, RiskError> {
    pure_style_portfolios_impl(input, declaration, max_task_allocation_bytes, false)
}

/// Pure-style portfolios allowing benchmark-pinned exclusion of
/// `SourceMissing | InsufficientHistory` rows.
pub fn pure_style_portfolios_with_pins(
    input: &dyn DailyStyleInputView,
    declaration: &DailyStyleDeclaration,
    max_task_allocation_bytes: usize,
) -> Result<PureStylePortfolioReport, RiskError> {
    pure_style_portfolios_impl(input, declaration, max_task_allocation_bytes, true)
}

fn pure_style_portfolios_impl(
    input: &dyn DailyStyleInputView,
    declaration: &DailyStyleDeclaration,
    max_task_allocation_bytes: usize,
    allow_pins: bool,
) -> Result<PureStylePortfolioReport, RiskError> {
    declaration.validate()?;
    let k = declaration.descriptors.len();
    let membership = input.industries_view();
    let n = input.observations_view().instruments().len();
    if !(1..=5000).contains(&n) || membership.industries().len() != n {
        return Err(invalid("invalid input dimensions"));
    }
    // The estimate covers metadata before copying codes and then all
    // coexisting matrices, thin SVD scratch, results and inspection copies.
    let metadata = membership
        .industries()
        .iter()
        .try_fold(0usize, |bytes, s| bytes.checked_add(s.len()))
        .and_then(|bytes| bytes.checked_mul(4))
        .and_then(|bytes| bytes.checked_add(n * 1024 + 16384))
        .ok_or_else(|| invalid("allocation size overflow"))?;
    if input
        .estimated_allocation_bytes()
        .checked_add(metadata)
        .is_none_or(|v| v > max_task_allocation_bytes)
    {
        return Err(invalid("industry metadata exceeds allocation cap"));
    }
    let names: Vec<String> = membership
        .industries()
        .iter()
        .cloned()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let p = names
        .len()
        .checked_add(k)
        .ok_or_else(|| invalid("pure basis size overflow"))?;
    if p > n {
        return Err(invalid(
            "insufficient assets for the full industry/style basis",
        ));
    }
    let workspace = n
        .checked_mul(p)
        .and_then(|v| v.checked_add(p.checked_mul(p)?))
        .and_then(|v| v.checked_add(n.checked_mul(k)?))
        .and_then(|v| v.checked_mul(256))
        .and_then(|v| v.checked_add(metadata))
        .ok_or_else(|| invalid("allocation size overflow"))?;
    let grant = max_task_allocation_bytes
        .checked_sub(workspace)
        .ok_or_else(|| invalid("matrix workspace exceeds allocation cap"))?;
    let styles = daily_styles(input, declaration, grant)?;
    build_pure(styles, membership, workspace, allow_pins)
}

fn build_pure(
    styles: DailyStyleReport,
    membership: &dyn IndustryMembershipView,
    workspace: usize,
    allow_pins: bool,
) -> Result<PureStylePortfolioReport, RiskError> {
    let n = styles.asset_keys().len();
    let k = styles.style_names().len();
    if k == 0 || styles.declaration().descriptors.len() != k {
        return Err(invalid("style report descriptor count mismatch"));
    }
    let names: Vec<_> = membership
        .industries()
        .iter()
        .cloned()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let day = styles
        .at()
        .trading_date_in(styles.declaration().market_tz)
        .map_err(|e| invalid(e.to_string()))?;
    if membership.asset_keys() != styles.asset_keys() || membership.as_of() != day {
        return Err(invalid("industry/style date or asset axis differs"));
    }
    let supported_rows = supported_rows(&styles, allow_pins)?;
    if supported_rows.is_empty() {
        return Err(invalid(
            "insufficient assets for the full industry/style basis",
        ));
    }
    let represented: Vec<_> = supported_rows
        .iter()
        .map(|&i| membership.industries()[i].clone())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let p = represented
        .len()
        .checked_add(k)
        .ok_or_else(|| invalid("pure basis size overflow"))?;
    let mut x = DMatrix::zeros(supported_rows.len(), p);
    for (row, &i) in supported_rows.iter().enumerate() {
        let industry = represented
            .binary_search(&membership.industries()[i])
            .map_err(|_| invalid("industry code absent from exact basis"))?;
        x[(row, industry)] = 1.0;
        for col in 0..k {
            x[(row, represented.len() + col)] = styles.values()[i * k + col]
                .ok_or_else(|| invalid("supported row missing style exposure"))?;
        }
    }
    let size_col = styles
        .declaration()
        .descriptors
        .iter()
        .position(|&descriptor| descriptor == StyleDescriptorKind::Size);
    let q: Vec<f64> = if let Some(size_col) = size_col {
        // Raw size is log capitalization, before winsorization/standardization.
        let mut raw_sizes = Vec::with_capacity(supported_rows.len());
        let mut max_log_cap = f64::NEG_INFINITY;
        for &i in &supported_rows {
            let raw_size = styles.raw_values()[i * k + size_col]
                .ok_or_else(|| invalid("supported row missing raw size"))?;
            if !raw_size.is_finite() {
                return Err(invalid("supported row has nonfinite raw size"));
            }
            max_log_cap = max_log_cap.max(raw_size);
            raw_sizes.push(raw_size);
        }
        let mut weights: Vec<_> = raw_sizes
            .into_iter()
            .map(|raw_size| (0.5 * (raw_size - max_log_cap)).exp())
            .collect();
        let total: f64 = weights.iter().sum();
        if !total.is_finite() || total <= 0.0 {
            return Err(invalid("nonpositive total regression weight"));
        }
        for v in &mut weights {
            *v /= total;
        }
        weights
    } else {
        // Uniform OLS regression weights when Size is absent from the configured descriptor slate.
        let uniform = 1.0 / supported_rows.len() as f64;
        vec![uniform; supported_rows.len()]
    };
    let (weights, singular_values) = solve_weights(&x, &q, k)?;
    let mut achieved = vec![0.0; p * k];
    let mut net = vec![0.0; k];
    let mut gross = vec![0.0; k];
    for i in 0..supported_rows.len() {
        for col in 0..k {
            let weight = weights[i * k + col];
            net[col] += weight;
            gross[col] += weight.abs();
            for j in 0..p {
                achieved[j * k + col] += x[(i, j)] * weight;
            }
        }
    }
    let mut max_error: f64 = 0.0;
    for j in 0..p {
        for col in 0..k {
            let target = if j == p - k + col { 1.0 } else { 0.0 };
            max_error = max_error.max((achieved[j * k + col] - target).abs());
        }
    }
    for v in &net {
        max_error = max_error.max(v.abs());
    }
    if achieved
        .iter()
        .chain(&net)
        .chain(&gross)
        .any(|v| !v.is_finite())
        || max_error > EXPOSURE_TOLERANCE
    {
        return Err(invalid(format!(
            "exposure residual {max_error} exceeds tolerance"
        )));
    }
    let style_exposures = achieved.split_off(represented.len() * k);
    let mut industry_exposures = vec![0.0; names.len() * k];
    for (row, name) in represented.iter().enumerate() {
        let full = names.binary_search(name).map_err(|_| {
            RiskError::ComputationFailed(
                "pure style portfolios: represented industry absent from full axis".into(),
            )
        })?;
        industry_exposures[full * k..full * k + k].copy_from_slice(&achieved[row * k..row * k + k]);
    }
    let mut full_weights = vec![0.0; n * k];
    let mut full_q = vec![0.0; n];
    for (row, &i) in supported_rows.iter().enumerate() {
        full_weights[i * k..i * k + k].copy_from_slice(&weights[row * k..row * k + k]);
        full_q[i] = q[row];
    }
    let weights = full_weights;
    let q = full_q;
    let achieved = industry_exposures;
    let estimated_allocation_bytes = styles.estimated_allocation_bytes() + workspace;
    let mut sink = Sha256Sink::new();
    hash_bytes(&mut sink, b"alfars.pure-style-portfolios.v1\0")?;
    hash_bytes(
        &mut sink,
        alfars_core::provenance::source_build_id().as_bytes(),
    )?;
    hash_bytes(&mut sink, styles.fingerprint().as_bytes())?;
    hash_bytes(&mut sink, membership.fingerprint().as_bytes())?;
    if allow_pins {
        hash_bytes(&mut sink, b"benchmark-pins-source-or-history-v1\0")?;
        for &row in &supported_rows {
            hash_bytes(&mut sink, &(row as u64).to_be_bytes())?;
        }
    }
    hash_canonical_json(
        &mut sink,
        &(
            &names,
            &q,
            &weights,
            &style_exposures,
            &achieved,
            &net,
            &gross,
            &singular_values,
            max_error,
        ),
        "pure style portfolios",
    )?;
    Ok(PureStylePortfolioReport {
        styles: Arc::new(styles),
        industries: membership.industries().to_vec(),
        industry_names: names,
        regression_weights: q,
        weights,
        style_exposures,
        industry_exposures: achieved,
        net_weights: net,
        gross_weights: gross,
        singular_values,
        max_exposure_error: max_error,
        fingerprint: finish_hex(sink),
        estimated_allocation_bytes,
        supported_rows,
        industry_fingerprint: membership.fingerprint().to_owned(),
    })
}

#[cfg(test)]
mod tests {
    use alfars_contracts::market::missing::MissingReason;
    use alfars_core::time::{MarketTz, Timestamp};

    use super::*;
    use crate::styles::descriptors::projected_daily_styles;
    use crate::tests::{
        SyntheticStyleProjection, TEST_CAP, synthetic_sha256, synthetic_style_input,
    };

    fn test_at() -> Timestamp {
        Timestamp::from_civil_utc(2025, 2, 10, 1, 0, 0, 0).unwrap()
    }

    fn small_decl() -> DailyStyleDeclaration {
        DailyStyleDeclaration {
            beta_lookback_sessions: 20,
            beta_minimum_observations: 10,
            momentum_lookback_sessions: 15,
            momentum_skip_sessions: 2,
            liquidity_sessions: 5,
            ..DailyStyleDeclaration::asia_barra7()
        }
    }

    fn assert_unit_style_and_industry_neutral(report: &PureStylePortfolioReport, k: usize) {
        assert_eq!(report.styles().style_names().len(), k);
        assert_eq!(report.style_exposures().len(), k * k);
        assert_eq!(
            report.industry_exposures().len(),
            report.industry_names().len() * k
        );
        assert_eq!(report.net_weights().len(), k);
        assert_eq!(report.gross_weights().len(), k);
        assert!(report.max_exposure_error() <= EXPOSURE_TOLERANCE);

        for r in 0..k {
            for c in 0..k {
                let target = if r == c { 1.0 } else { 0.0 };
                assert!(
                    (report.style_exposures()[r * k + c] - target).abs() <= EXPOSURE_TOLERANCE,
                    "style exposure ({r},{c}) = {}, expected {target}",
                    report.style_exposures()[r * k + c]
                );
            }
            assert!(report.net_weights()[r].abs() <= EXPOSURE_TOLERANCE);
            assert!(report.gross_weights()[r] > 0.0);
        }
        for &ind_exp in report.industry_exposures() {
            assert!(ind_exp.abs() <= EXPOSURE_TOLERANCE);
        }
    }

    #[test]
    fn dynamic_k_wls_svd_pure_portfolios_for_k7_k4_and_non_size_k2_uniform_ols() {
        let input = synthetic_style_input(25, 24, 4, MarketTz::AsiaShanghai, test_at(), false, 123);

        // K = 7 (AsiaBarra7, root-cap WLS with Size at col 0).
        let decl7 = small_decl();
        let report7 = pure_style_portfolios(&input, &decl7, TEST_CAP).unwrap();
        let repeated7 = pure_style_portfolios(&input, &decl7, TEST_CAP).unwrap();
        assert_eq!(report7.fingerprint(), repeated7.fingerprint());
        assert_eq!(report7.weights(), repeated7.weights());
        assert_unit_style_and_industry_neutral(&report7, 7);
        assert!(
            pure_style_portfolios(&input, &decl7, report7.estimated_allocation_bytes() - 1)
                .is_err()
        );
        // Verify root-cap weights sum to 1 and are strictly non-uniform.
        let q7_sum: f64 = report7.regression_weights().iter().sum();
        assert!((q7_sum - 1.0).abs() < 1e-13);
        let q7_min = report7
            .regression_weights()
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let q7_max = report7
            .regression_weights()
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(q7_max > q7_min * 1.5);

        // K = 4 with Size at non-zero index (col 2) and NonlinearSize at col 3.
        let decl4 = DailyStyleDeclaration {
            descriptors: vec![
                StyleDescriptorKind::BookToPrice,
                StyleDescriptorKind::Momentum,
                StyleDescriptorKind::Size,
                StyleDescriptorKind::NonlinearSize,
            ],
            ..decl7.clone()
        };
        let report4 = pure_style_portfolios(&input, &decl4, TEST_CAP).unwrap();
        assert_unit_style_and_industry_neutral(&report4, 4);
        // Root-cap weights must match AsiaBarra7 weights since the same 24 assets are supported.
        for (a, b) in report4
            .regression_weights()
            .iter()
            .zip(report7.regression_weights())
        {
            assert!((a - b).abs() < 1e-14);
        }

        // K = 2 non-Size subset -> uniform OLS fallback q_r = 1 / n_sup.
        let decl2 = DailyStyleDeclaration {
            descriptors: vec![
                StyleDescriptorKind::Momentum,
                StyleDescriptorKind::BookToPrice,
            ],
            ..decl7
        };
        let report2 = pure_style_portfolios(&input, &decl2, TEST_CAP).unwrap();
        assert_unit_style_and_industry_neutral(&report2, 2);
        let expected_q = 1.0 / 24.0;
        for &qr in report2.regression_weights() {
            assert!((qr - expected_q).abs() < 1e-15);
        }

        // Rank-deficient basis (collinear style column) is rejected cleanly.
        let n = report4.styles().asset_keys().len();
        let m = report4.industry_names().len();
        let mut x = DMatrix::from_fn(n, m + 4, |i, col| {
            if col < m {
                if report4.industries()[i] == report4.industry_names()[col] {
                    1.0
                } else {
                    0.0
                }
            } else {
                report4.styles().values()[i * 4 + (col - m)].unwrap()
            }
        });
        x.set_column(m + 1, &x.column(m).into_owned());
        let err = solve_weights(&x, report4.regression_weights(), 4)
            .unwrap_err()
            .to_string();
        assert!(err.contains("rank-deficient"), "{err}");
    }

    #[test]
    fn pure_style_portfolios_respects_custom_market_tz_and_date_mismatch() {
        let rollover_at = Timestamp::from_civil_utc(2025, 2, 10, 20, 0, 0, 0).unwrap();
        let utc_decl = DailyStyleDeclaration {
            descriptors: vec![StyleDescriptorKind::Size, StyleDescriptorKind::BookToPrice],
            market_tz: MarketTz::Utc,
            ..small_decl()
        };
        let utc_input = synthetic_style_input(1, 16, 3, MarketTz::Utc, rollover_at, false, 404);
        let report = pure_style_portfolios(&utc_input, &utc_decl, TEST_CAP).unwrap();
        assert_unit_style_and_industry_neutral(&report, 2);
        assert_eq!(
            report.supported_exposures().unwrap().at(),
            rollover_at.trading_date_in(MarketTz::Utc).unwrap()
        );

        // Passing an AsiaShanghai declaration against UTC-dated industry membership fails closed.
        let shanghai_decl = DailyStyleDeclaration {
            market_tz: MarketTz::AsiaShanghai,
            ..utc_decl
        };
        assert!(pure_style_portfolios(&utc_input, &shanghai_decl, TEST_CAP).is_err());
    }

    #[test]
    fn pure_style_portfolios_with_pins_handles_missing_unrepresented_industry_and_undefined_error()
    {
        let decl = DailyStyleDeclaration {
            descriptors: vec![
                StyleDescriptorKind::Size,
                StyleDescriptorKind::Momentum,
                StyleDescriptorKind::BookToPrice,
            ],
            ..small_decl()
        };
        let complete_input =
            synthetic_style_input(25, 18, 3, MarketTz::AsiaShanghai, test_at(), false, 505);
        let strict = pure_style_portfolios(&complete_input, &decl, TEST_CAP).unwrap();
        let pinned_complete =
            pure_style_portfolios_with_pins(&complete_input, &decl, TEST_CAP).unwrap();
        assert_eq!(strict.weights(), pinned_complete.weights());
        assert_eq!(
            strict.supported_exposures().unwrap(),
            pinned_complete.supported_exposures().unwrap()
        );
        assert_ne!(strict.fingerprint(), pinned_complete.fingerprint());

        // Pin asset 0 via SourceMissing on pb, and assign asset 0 its own unique industry so
        // its industry becomes unrepresented among supported rows.
        let mut missing_input = complete_input.clone();
        let last_t = missing_input.observations.dates.len() - 1;
        missing_input.observations.set_cell(
            "pb",
            last_t,
            0,
            f64::NAN,
            Some(MissingReason::Missing),
        );
        missing_input.industries.industries[0] = "IND_SOLO".into();

        // Strict pure_style_portfolios fails closed on SourceMissing.
        let strict_err = pure_style_portfolios(&missing_input, &decl, TEST_CAP)
            .unwrap_err()
            .to_string();
        assert!(strict_err.contains("incomplete styles"), "{strict_err}");
        assert!(strict_err.contains("SourceMissing"), "{strict_err}");

        // Pinned variant excludes asset 0, assigns 0 weight/q, and zeroes IND_SOLO exposure.
        let pinned = pure_style_portfolios_with_pins(&missing_input, &decl, TEST_CAP).unwrap();
        assert_eq!(pinned.supported_rows().len(), 17);
        assert!(!pinned.supported_rows().contains(&0));
        assert_eq!(&pinned.weights()[0..3], &[0.0; 3]);
        assert_eq!(pinned.regression_weights()[0], 0.0);
        assert_unit_style_and_industry_neutral(&pinned, 3);
        let solo_idx = pinned
            .industry_names()
            .binary_search(&"IND_SOLO".to_string())
            .unwrap();
        assert_eq!(
            &pinned.industry_exposures()[solo_idx * 3..solo_idx * 3 + 3],
            &[0.0; 3]
        );

        // UndefinedArithmetic (pb == 0.0) MUST still fail closed even with allow_pins == true.
        let mut bad_arith = complete_input;
        bad_arith.observations.set_cell("pb", last_t, 1, 0.0, None);
        let arith_err = pure_style_portfolios_with_pins(&bad_arith, &decl, TEST_CAP)
            .unwrap_err()
            .to_string();
        assert!(arith_err.contains("UndefinedArithmetic"), "{arith_err}");
    }

    #[test]
    fn projected_pure_style_portfolios_dynamic_k_intersection() {
        let decl = DailyStyleDeclaration {
            verified_suspensions: true,
            descriptors: vec![
                StyleDescriptorKind::Size,
                StyleDescriptorKind::NonlinearSize,
                StyleDescriptorKind::BookToPrice,
            ],
            ..small_decl()
        };
        let mut base =
            synthetic_style_input(5, 20, 3, MarketTz::AsiaShanghai, test_at(), true, 606);
        let last_t = base.observations.dates.len() - 1;
        // Asset 19 is missing pb (excluded from covariance_rows); assets 16..19 are held-only (outside eligible_rows).
        base.observations
            .set_cell("pb", last_t, 19, f64::NAN, Some(MissingReason::Missing));
        let proj = SyntheticStyleProjection {
            observations: base.observations,
            industries: base.industries,
            eligible_rows: (0..16).collect(),
            held_rows: vec![16, 17, 18],
            industry_rows: (0..20).collect(),
            benchmark_weights: vec![1.0 / 20.0; 20],
            age_eligible: vec![true; 20],
            suspension_known: vec![true; 20],
            fingerprint: synthetic_sha256("proj-pure-k3"),
            extra_bytes: 1024,
        };
        let styles = Arc::new(projected_daily_styles(&proj, &decl, TEST_CAP).unwrap());
        let cov_rows = styles.covariance_rows(&proj).unwrap();
        assert_eq!(cov_rows, (0..19).collect::<Vec<_>>());

        let pure = projected_pure_style_portfolios(&proj, Arc::clone(&styles), TEST_CAP).unwrap();
        assert_eq!(pure.styles().asset_keys().len(), 16);
        assert_eq!(
            pure.styles().normalization_asset_keys(),
            styles.normalization_asset_keys()
        );
        assert_unit_style_and_industry_neutral(&pure, 3);
        assert!(projected_pure_style_portfolios(&proj, styles, 1).is_err());
    }
}
