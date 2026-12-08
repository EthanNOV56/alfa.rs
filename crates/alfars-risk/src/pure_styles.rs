//! Unit-exposure diagnostic holdings; Risk A-11. These are not trading Books.
use std::collections::BTreeSet;
use std::sync::Arc;

use nalgebra::DMatrix;
use sha2::{Digest, Sha256};

use super::{
    DailyStyleDeclaration, DailyStyleMissingReason, DailyStyleReport, RiskError, RiskService,
    StyleExposureView,
};
use alfars_contracts::market::data_views::{
    DailyStyleInputView, DailyStyleProjectionView, IndustryMembershipView,
};

const K: usize = 7;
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
    let mut rows = Vec::with_capacity(styles.asset_keys().len());
    for i in 0..styles.asset_keys().len() {
        let mut complete = true;
        for k in 0..K {
            let cell = i * K + k;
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
                        styles.style_names()[k],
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

fn solve_weights(x: &DMatrix<f64>, q: &[f64]) -> Result<(Vec<f64>, Vec<f64>), RiskError> {
    let (n, p) = x.shape();
    if p < K || n < p || q.len() != n {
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
    let mut weights = vec![0.0; n * K];
    for i in 0..n {
        for k in 0..K {
            weights[i * K + k] = q[i].sqrt()
                * (0..p)
                    .map(|j| u[(i, j)] * vt[(j, p - K + k)] / singular_values[j])
                    .sum::<f64>();
        }
    }
    if weights.iter().any(|w| !w.is_finite()) {
        return Err(invalid("nonfinite holdings"));
    }
    Ok((weights, singular_values))
}

impl RiskService {
    pub fn projected_pure_style_portfolios(
        &self,
        input: &dyn DailyStyleProjectionView,
        styles: Arc<DailyStyleReport>,
        cap: usize,
    ) -> Result<PureStylePortfolioReport, RiskError> {
        if styles.estimated_allocation_bytes() > cap {
            return Err(invalid("projected pure parent exceeds cap"));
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
            .checked_add(K)
            .ok_or_else(|| invalid("pure basis size overflow"))?;
        let workspace = n
            .checked_mul(p)
            .and_then(|v| v.checked_add(p.checked_mul(p)?))
            .and_then(|v| v.checked_add(n.checked_mul(K)?))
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
        Self::build_pure(compact, membership.as_ref(), workspace, false)
    }

    pub fn pure_style_portfolios(
        &self,
        input: &dyn DailyStyleInputView,
        declaration: &DailyStyleDeclaration,
        max_task_allocation_bytes: usize,
    ) -> Result<PureStylePortfolioReport, RiskError> {
        self.pure_style_portfolios_impl(input, declaration, max_task_allocation_bytes, false)
    }

    pub fn pure_style_portfolios_with_pins(
        &self,
        input: &dyn DailyStyleInputView,
        declaration: &DailyStyleDeclaration,
        max_task_allocation_bytes: usize,
    ) -> Result<PureStylePortfolioReport, RiskError> {
        self.pure_style_portfolios_impl(input, declaration, max_task_allocation_bytes, true)
    }

    fn pure_style_portfolios_impl(
        &self,
        input: &dyn DailyStyleInputView,
        declaration: &DailyStyleDeclaration,
        max_task_allocation_bytes: usize,
        allow_pins: bool,
    ) -> Result<PureStylePortfolioReport, RiskError> {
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
        let p = names.len() + K;
        if p > n {
            return Err(invalid(
                "insufficient assets for the full industry/style basis",
            ));
        }
        let workspace = n
            .checked_mul(p)
            .and_then(|v| v.checked_add(p * p))
            .and_then(|v| v.checked_add(n * K))
            .and_then(|v| v.checked_mul(256))
            .and_then(|v| v.checked_add(metadata))
            .ok_or_else(|| invalid("allocation size overflow"))?;
        let grant = max_task_allocation_bytes
            .checked_sub(workspace)
            .ok_or_else(|| invalid("matrix workspace exceeds allocation cap"))?;
        let styles = self.daily_styles(input, declaration, grant)?;
        Self::build_pure(styles, membership, workspace, allow_pins)
    }

    fn build_pure(
        styles: DailyStyleReport,
        membership: &dyn IndustryMembershipView,
        workspace: usize,
        allow_pins: bool,
    ) -> Result<PureStylePortfolioReport, RiskError> {
        let n = styles.asset_keys().len();
        let names: Vec<_> = membership
            .industries()
            .iter()
            .cloned()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let day = styles
            .at()
            .trading_date_in(alfars_core::time::MarketTz::AsiaShanghai)
            .map_err(|e| invalid(e.to_string()))?;
        if membership.asset_keys() != styles.asset_keys() || membership.as_of() != day {
            return Err(invalid("industry/style date or asset axis differs"));
        }
        let supported_rows = supported_rows(&styles, allow_pins)?;
        let represented: Vec<_> = supported_rows
            .iter()
            .map(|&i| membership.industries()[i].clone())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let p = represented.len() + K;
        let mut x = DMatrix::zeros(supported_rows.len(), p);
        for (row, &i) in supported_rows.iter().enumerate() {
            let industry = represented
                .binary_search(&membership.industries()[i])
                .map_err(|_| invalid("industry code absent from exact basis"))?;
            x[(row, industry)] = 1.0;
            for k in 0..K {
                x[(row, represented.len() + k)] = styles.values()[i * K + k]
                    .ok_or_else(|| invalid("supported row missing style exposure"))?;
            }
        }
        // Raw size is log capitalization, before winsorization/standardization.
        let mut raw_sizes = Vec::with_capacity(supported_rows.len());
        let mut max_log_cap = f64::NEG_INFINITY;
        for &i in &supported_rows {
            let raw_size = styles.raw_values()[i * K]
                .ok_or_else(|| invalid("supported row missing raw size"))?;
            max_log_cap = max_log_cap.max(raw_size);
            raw_sizes.push(raw_size);
        }
        let mut q: Vec<_> = raw_sizes
            .into_iter()
            .map(|raw_size| (0.5 * (raw_size - max_log_cap)).exp())
            .collect();
        let total: f64 = q.iter().sum();
        for v in &mut q {
            *v /= total;
        }
        let (weights, singular_values) = solve_weights(&x, &q)?;
        let mut achieved = vec![0.0; p * K];
        let mut net = vec![0.0; K];
        let mut gross = vec![0.0; K];
        for i in 0..supported_rows.len() {
            for k in 0..K {
                let weight = weights[i * K + k];
                net[k] += weight;
                gross[k] += weight.abs();
                for j in 0..p {
                    achieved[j * K + k] += x[(i, j)] * weight;
                }
            }
        }
        let mut max_error: f64 = 0.0;
        for j in 0..p {
            for k in 0..K {
                let target = if j == p - K + k { 1.0 } else { 0.0 };
                max_error = max_error.max((achieved[j * K + k] - target).abs());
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
        let style_exposures = achieved.split_off(represented.len() * K);
        let mut industry_exposures = vec![0.0; names.len() * K];
        for (row, name) in represented.iter().enumerate() {
            let full = names
                .binary_search(name)
                .expect("represented industry belongs to full axis");
            industry_exposures[full * K..full * K + K]
                .copy_from_slice(&achieved[row * K..row * K + K]);
        }
        let mut full_weights = vec![0.0; n * K];
        let mut full_q = vec![0.0; n];
        for (row, &i) in supported_rows.iter().enumerate() {
            full_weights[i * K..i * K + K].copy_from_slice(&weights[row * K..row * K + K]);
            full_q[i] = q[row];
        }
        let weights = full_weights;
        let q = full_q;
        let achieved = industry_exposures;
        let estimated_allocation_bytes = styles.estimated_allocation_bytes() + workspace;
        let mut hash = Sha256::new();
        hash.update(b"alfars.pure-style-portfolios.v1\0");
        hash.update(alfars_core::provenance::source_build_id().as_bytes());
        hash.update(styles.fingerprint().as_bytes());
        hash.update(membership.fingerprint().as_bytes());
        if allow_pins {
            hash.update(b"benchmark-pins-source-or-history-v1\0");
            for &row in &supported_rows {
                hash.update((row as u64).to_be_bytes());
            }
        }
        hash.update(
            serde_json::to_vec(&(
                &names,
                &q,
                &weights,
                &style_exposures,
                &achieved,
                &net,
                &gross,
                &singular_values,
                max_error,
            ))
            .map_err(|e| invalid(e.to_string()))?,
        );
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
            fingerprint: format!("{:x}", hash.finalize()),
            estimated_allocation_bytes,
            supported_rows,
            industry_fingerprint: membership.fingerprint().to_owned(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alfars_data::legacy::research::daily_styles::tests::{CAP, real_input, suspension_input};
    use std::io::Write;
    use std::process::{Command, Stdio};

    #[test]
    fn risk_pure_style_portfolios_real_reference() {
        let input = real_input();
        let risk = RiskService::new();
        let declaration = DailyStyleDeclaration::default();
        let report = risk
            .pure_style_portfolios(input, &declaration, CAP)
            .unwrap();
        let repeated = risk
            .pure_style_portfolios(input, &declaration, CAP)
            .unwrap();
        assert_eq!(report.fingerprint(), repeated.fingerprint());
        assert_eq!(report.weights(), repeated.weights());
        assert!(report.max_exposure_error() <= EXPOSURE_TOLERANCE);
        assert!(
            risk.pure_style_portfolios(
                input,
                &declaration,
                report.estimated_allocation_bytes() - 1
            )
            .is_err()
        );
        let request = serde_json::json!({
            "at":report.styles().at(), "observation_end":report.styles().observation_end(),
            "source":report.styles().input_fingerprint(), "fingerprint":report.fingerprint(),
            "asset_keys":report.styles().asset_keys(), "symbols":report.styles().symbols(),
            "style_names":report.styles().style_names(), "z":report.styles().values(),
            "raw":report.styles().raw_values(), "industry":report.industries(),
            "industry_names":report.industry_names(), "q":report.regression_weights(),
            "weights":report.weights(), "style_exposures":report.style_exposures(),
            "industry_exposures":report.industry_exposures(), "net":report.net_weights(),
            "gross":report.gross_weights(), "singular_values":report.singular_values(),
            "max_exposure_error":report.max_exposure_error(),
        });
        let folder = std::path::Path::new(".artifacts/verification/pure-style-portfolios");
        std::fs::create_dir_all(folder).unwrap();
        let bytes = serde_json::to_vec(&request).unwrap();
        std::fs::write(folder.join("real-reference.json"), &bytes).unwrap();
        let mut child = Command::new(std::env::var("PYO3_PYTHON").expect("repository Python"))
            .arg("tests/oracles/pure_style_portfolios_reference.py")
            .env("OMP_NUM_THREADS", "1")
            .env("OPENBLAS_NUM_THREADS", "1")
            .env("MKL_NUM_THREADS", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child.stdin.take().unwrap().write_all(&bytes).unwrap();
        let output = child.wait_with_output().unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        println!("{}", String::from_utf8_lossy(&output.stdout));

        // Fault injection duplicates a real exposure column, not market data.
        let n = report.styles().asset_keys().len();
        let j = report.industry_names().len();
        let mut x = DMatrix::from_fn(n, j + K, |i, k| {
            if k < j {
                if report.industries()[i] == report.industry_names()[k] {
                    1.0
                } else {
                    0.0
                }
            } else {
                report.styles().values()[i * K + k - j].unwrap()
            }
        });
        x.set_column(j + 1, &x.column(j).into_owned());
        assert!(
            solve_weights(&x, report.regression_weights())
                .unwrap_err()
                .to_string()
                .contains("rank-deficient")
        );
    }

    #[test]
    fn risk_pure_style_portfolios_incomplete_real() {
        let declaration = DailyStyleDeclaration {
            verified_suspensions: true,
            ..Default::default()
        };
        let error = RiskService::new()
            .pure_style_portfolios(suspension_input(), &declaration, CAP)
            .unwrap_err();
        assert!(error.to_string().contains("incomplete styles"), "{error}");
        assert!(error.to_string().contains("InsufficientHistory"), "{error}");
        println!("Expected genuine incomplete input rejection: {error}");
    }

    #[test]
    fn risk_pinned_style_portfolios_real_reference() {
        let risk = RiskService::new();
        let declaration = DailyStyleDeclaration {
            verified_suspensions: true,
            ..Default::default()
        };
        let report = risk
            .pure_style_portfolios_with_pins(suspension_input(), &declaration, CAP)
            .unwrap();
        let n = report.styles().asset_keys().len();
        assert!(report.supported_rows().len() < n);
        assert!(report.styles().complete_exposures().is_err());
        let exposure = report.supported_exposures().unwrap();
        for (row, &i) in report.supported_rows().iter().enumerate() {
            assert_eq!(exposure.asset_keys()[row], report.styles().asset_keys()[i]);
            for k in 0..7 {
                assert_eq!(
                    Some(exposure.values()[row * 7 + k]),
                    report.styles().values()[i * 7 + k]
                );
            }
        }
        let repeated = risk
            .pure_style_portfolios_with_pins(suspension_input(), &declaration, CAP)
            .unwrap();
        assert_eq!(report.fingerprint(), repeated.fingerprint());
        assert!(
            risk.pure_style_portfolios_with_pins(
                suspension_input(),
                &declaration,
                report.estimated_allocation_bytes() - 1
            )
            .is_err()
        );
        let complete = risk
            .pure_style_portfolios(real_input(), &DailyStyleDeclaration::default(), CAP)
            .unwrap();
        let complete_pins = risk
            .pure_style_portfolios_with_pins(real_input(), &DailyStyleDeclaration::default(), CAP)
            .unwrap();
        assert_eq!(complete.weights(), complete_pins.weights());
        assert_eq!(
            complete.supported_exposures().unwrap(),
            complete_pins.supported_exposures().unwrap()
        );
        assert_ne!(complete.fingerprint(), complete_pins.fingerprint());
        let request = serde_json::json!({
            "kind":"pure", "at":report.styles().at(), "observation_end":report.styles().observation_end(),
            "source":report.styles().input_fingerprint(), "fingerprint":report.fingerprint(),
            "industry_fingerprint":report.industry_fingerprint(), "supported":report.supported_rows(),
            "asset_keys":report.styles().asset_keys(), "symbols":report.styles().symbols(),
            "z":report.styles().values(), "raw":report.styles().raw_values(),
            "missing_reasons":report.styles().missing_reasons(), "industry":report.industries(),
            "industry_names":report.industry_names(), "q":report.regression_weights(),
            "weights":report.weights(), "style_exposures":report.style_exposures(),
            "industry_exposures":report.industry_exposures(), "net":report.net_weights(), "gross":report.gross_weights(),
        });
        crate::pure_styles::pinning_reference(&request, "pure");
    }

    #[test]
    fn risk_pinned_style_portfolios_source_and_arithmetic_real() {
        use alfars_core::time::{ResearchCtx, ResearchCutoff, Timestamp, VisibilityCtx};
        use alfars_data::Master;
        for (month, day, warmup, symbol, accepts) in
            [(1, 2, 0, "600482.SH", true), (4, 23, 5, "600816.SH", false)]
        {
            let _guard = alfars_data::legacy::research::factor_coverage::tests::REAL_LAKE
                .lock()
                .unwrap();
            let (mut env, universe, _) =
                alfars_data::legacy::research::factor_coverage::tests::configured_fixture();
            let pool = env.pool(&Master::new(&env.archive, &env.registry));
            let visibility = VisibilityCtx::Research(ResearchCtx::new(
                ResearchCutoff::at(Timestamp::from_civil_utc(2026, 10, 2, 0, 0, 0, 0).unwrap()),
                0,
            ));
            let declaration = DailyStyleDeclaration {
                verified_suspensions: true,
                suspension_warmup_sessions: warmup,
                ..Default::default()
            };
            let input = env
                .daily_style_input(
                    &pool,
                    &visibility,
                    &universe,
                    Timestamp::from_civil_utc(2020, month, day, 1, 0, 0, 0).unwrap(),
                    declaration.history_sessions().unwrap(),
                    true,
                    CAP,
                )
                .unwrap();
            let result =
                RiskService::new().pure_style_portfolios_with_pins(&input, &declaration, CAP);
            if accepts {
                let report = result.unwrap();
                let i = report
                    .styles()
                    .symbols()
                    .iter()
                    .position(|s| s == symbol)
                    .unwrap();
                assert_eq!(
                    report.styles().missing_reasons()[i * 7 + 3],
                    Some(DailyStyleMissingReason::SourceMissing)
                );
                assert!(!report.supported_rows().contains(&i));
                assert_eq!(&report.weights()[i * 7..i * 7 + 7], &[0.0; 7]);
                println!(
                    "2020-{month:02}-{day:02}: {symbol} SourceMissing pinned; {} supported rows",
                    report.supported_rows().len()
                );
            } else {
                let message = result.unwrap_err().to_string();
                assert!(
                    message.contains(symbol) && message.contains("UndefinedArithmetic"),
                    "{message}"
                );
                println!("2020-{month:02}-{day:02}: {message}");
            }
        }
    }
}

#[cfg(test)]
pub fn pinning_reference(request: &serde_json::Value, name: &str) {
    use std::io::Write;
    use std::process::{Command, Stdio};
    let folder = std::path::Path::new(".artifacts/verification/style-benchmark-pinning");
    std::fs::create_dir_all(folder).unwrap();
    let bytes = serde_json::to_vec(request).unwrap();
    std::fs::write(folder.join(format!("{name}-inputs.json")), &bytes).unwrap();
    let mut child = Command::new(std::env::var("PYO3_PYTHON").unwrap())
        .arg("tests/oracles/benchmark_pinning_reference.py")
        .env("OMP_NUM_THREADS", "1")
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("MKL_NUM_THREADS", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(&bytes).unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    std::fs::write(
        folder.join(format!("{name}-reference.json")),
        &output.stdout,
    )
    .unwrap();
    println!("{name}: {}", String::from_utf8_lossy(&output.stdout));
}
