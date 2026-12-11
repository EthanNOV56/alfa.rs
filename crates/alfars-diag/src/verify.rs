//! Pure-slice optimization neutrality & strategy benchmark verification (ADR-016).
//!
//! Replaces legacy `DiagEngine::opt_cmp` and `DiagEngine::strat_benchmark_compare`
//! with borrowed slice inputs, eliminating `alfars-book`, `alfars-strat`, and `sha2`
//! from `alfars-diag` completely.

use std::collections::BTreeMap;
use std::io::Write as _;

use serde::{Deserialize, Serialize};

use alfars_contracts::alpha::signal::SignalValues;
pub use alfars_contracts::domain_ids::diag::OptCmpReport;
use alfars_contracts::domain_ids::expr::FactorResearchScopeId;
use alfars_core::codec::canonical_json::Sha256Sink;
use alfars_core::ids::{InstrumentId, Sha256Hex};
use alfars_core::time::{DateRange, TradingDate};

use crate::error::DiagError;
use crate::stats::{average_ranks, pearson_corr};

/// Borrowed pure-slice inputs for independent ex-post portfolio constraint verification.
///
/// Replaces `alfars_book::legacy::neutral_qp::{OptSolveEvidence, NeutralityInputs}` so
/// `alfars-diag` carries zero `alfars-book` dependency.
#[derive(Debug, Clone, Copy)]
pub struct OptNeutralityInput<'a> {
    /// Solved portfolio weights (length `n_assets >= 1`, all finite).
    pub weights: &'a [f64],
    /// Benchmark unit weights aligned to `weights` (length `n_assets`, all finite).
    pub benchmark_weights: &'a [f64],
    /// Industry labels aligned to `weights` (length `n_assets`).
    pub industries: &'a [String],
    /// Row-major `n_assets * n_styles` style exposure matrix (all finite).
    pub style_values: &'a [f64],
    /// Number of style exposure columns (`k >= 0`).
    pub n_styles: usize,
    /// Solver termination status string (must equal `"solved"`).
    pub solve_status: &'a str,
    /// Canonical SHA-256 hex digest of the solve evidence artifact.
    pub solve_evidence_fingerprint: &'a str,
    /// Canonical SHA-256 hex digest of the weight artifact.
    pub weight_artifact_fingerprint: &'a str,
    /// Positive finite residual tolerance.
    pub tolerance: f64,
    /// Optional per-asset upper weight cap in `(0.0, 1.0]` (defaults to `1.0`).
    pub max_position: Option<f64>,
}

/// Independently verify portfolio weight sum, long-only/box bounds, industry neutrality,
/// and style neutrality residuals against `input.tolerance` and seal an [`OptCmpReport`].
pub fn verify_opt_neutrality(input: &OptNeutralityInput<'_>) -> Result<OptCmpReport, DiagError> {
    let n = input.weights.len();
    let k = input.n_styles;
    let Some(expected_style_cells) = n.checked_mul(k) else {
        return Err(DiagError::InvalidParameter(
            "Opt comparison owner shapes/tolerance are invalid".into(),
        ));
    };
    if n == 0
        || input.weights.iter().any(|weight| !weight.is_finite())
        || input.benchmark_weights.len() != n
        || input
            .benchmark_weights
            .iter()
            .any(|weight| !weight.is_finite())
        || input.industries.len() != n
        || input.style_values.len() != expected_style_cells
        || input.style_values.iter().any(|value| !value.is_finite())
        || !input.tolerance.is_finite()
        || input.tolerance <= 0.0
    {
        return Err(DiagError::InvalidParameter(
            "Opt comparison owner shapes/tolerance are invalid".into(),
        ));
    }

    let upper = input.max_position.unwrap_or(1.0);
    if !upper.is_finite() || upper <= 0.0 || upper > 1.0 {
        return Err(DiagError::InvalidParameter(
            "Opt comparison maximum position is invalid".into(),
        ));
    }

    let weight_sum_residual = (input.weights.iter().sum::<f64>() - 1.0).abs();
    let max_bound_residual = input
        .weights
        .iter()
        .map(|weight| (-*weight).max(*weight - upper).max(0.0))
        .fold(0.0, f64::max);

    let mut groups: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (asset, industry) in input.industries.iter().enumerate() {
        groups.entry(industry.as_str()).or_default().push(asset);
    }
    let max_industry_residual = groups
        .values()
        .map(|assets| {
            assets
                .iter()
                .map(|&asset| input.weights[asset] - input.benchmark_weights[asset])
                .sum::<f64>()
                .abs()
        })
        .fold(0.0, f64::max);

    let max_style_residual = (0..k)
        .map(|style| {
            (0..n)
                .map(|asset| {
                    (input.weights[asset] - input.benchmark_weights[asset])
                        * input.style_values[asset * k + style]
                })
                .sum::<f64>()
                .abs()
        })
        .fold(0.0, f64::max);

    if input.solve_status != "solved"
        || [
            weight_sum_residual,
            max_industry_residual,
            max_style_residual,
            max_bound_residual,
        ]
        .into_iter()
        .any(|residual| !residual.is_finite() || residual > input.tolerance)
    {
        return Err(DiagError::InvalidParameter(
            "Opt comparison independently rejects status or constraint residuals".into(),
        ));
    }

    let mut report = OptCmpReport {
        solve_evidence_fingerprint: input.solve_evidence_fingerprint.to_string(),
        weight_artifact_fingerprint: input.weight_artifact_fingerprint.to_string(),
        status: input.solve_status.to_string(),
        weight_sum_residual,
        max_industry_residual,
        max_style_residual,
        max_bound_residual,
        tolerance: input.tolerance,
        deterministic_fingerprint: String::new(),
    };
    report.deterministic_fingerprint = report.computed_fingerprint();
    Ok(report)
}

fn domain_digest<T: Serialize>(domain: &[u8], value: &T) -> Result<String, DiagError> {
    let bytes = serde_json::to_vec(value).map_err(|_| DiagError::InvalidInput)?;
    let mut sink = Sha256Sink::new();
    sink.write_all(domain).map_err(|_| DiagError::Internal)?;
    sink.write_all(&(bytes.len() as u64).to_be_bytes())
        .map_err(|_| DiagError::Internal)?;
    sink.write_all(&bytes).map_err(|_| DiagError::Internal)?;
    let (_, hash) = sink.finish();
    Ok(Sha256Hex::<()>::from_bytes(hash).into_inner())
}

/// Dated cross-sectional Rank IC score for one strategy or built-in benchmark.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StratBenchmarkScore {
    pub method: String,
    pub signal_fingerprint: String,
    pub dated_rank_ic: Vec<(TradingDate, Option<f64>)>,
    pub measured_dates: u64,
    pub mean_rank_ic: Option<f64>,
    pub deterministic_fingerprint: String,
}

impl StratBenchmarkScore {
    fn derive(
        method: &str,
        signal: &SignalValues,
        label_dates: &[TradingDate],
        label_instruments: &[InstrumentId],
        label_values: &[Option<f64>],
        minimum_pairs: usize,
    ) -> Result<Self, DiagError> {
        if signal.instruments != label_instruments {
            return Err(DiagError::InvalidInput);
        }
        let n_inst = signal.instruments.len();
        let expected_signal_cells = signal
            .rows
            .len()
            .checked_mul(n_inst)
            .ok_or(DiagError::InvalidInput)?;
        if signal.values.len() != expected_signal_cells
            || signal.missing.len() != expected_signal_cells
        {
            return Err(DiagError::InvalidInput);
        }

        let signal_fingerprint = domain_digest(b"alfars.strat-signal\0", signal)?;
        let mut dated_rank_ic = Vec::new();
        dated_rank_ic
            .try_reserve_exact(signal.rows.len())
            .map_err(|_| DiagError::ResourceLimit)?;

        for (row, date) in signal.rows.iter().enumerate() {
            let label_row = label_dates
                .binary_search(date)
                .map_err(|_| DiagError::InvalidInput)?;
            let mut left = Vec::new();
            let mut right = Vec::new();
            for instrument in 0..n_inst {
                let signal_cell = row * n_inst + instrument;
                let label_cell = label_row * n_inst + instrument;
                let signal_value = signal.values[signal_cell];
                if signal.missing[signal_cell].is_none()
                    && signal_value.is_finite()
                    && let Some(label_value) = label_values[label_cell]
                    && label_value.is_finite()
                {
                    left.push(signal_value);
                    right.push(label_value);
                }
            }
            let value = if left.len() >= minimum_pairs {
                let left_ranks = average_ranks(&left);
                let right_ranks = average_ranks(&right);
                pearson_corr(&left_ranks, &right_ranks)
            } else {
                None
            };
            dated_rank_ic.push((*date, value));
        }

        let measured: Vec<f64> = dated_rank_ic
            .iter()
            .filter_map(|(_, value)| *value)
            .collect();
        let mean_rank_ic =
            (!measured.is_empty()).then(|| measured.iter().sum::<f64>() / measured.len() as f64);
        let mut score = Self {
            method: method.to_string(),
            signal_fingerprint,
            dated_rank_ic,
            measured_dates: measured.len() as u64,
            mean_rank_ic,
            deterministic_fingerprint: String::new(),
        };
        score.deterministic_fingerprint = domain_digest(
            b"alfars.strat-benchmark-score\0",
            &(
                &score.method,
                &score.signal_fingerprint,
                &score.dated_rank_ic,
                score.measured_dates,
                score.mean_rank_ic,
            ),
        )?;
        Ok(score)
    }
}

/// Cryptographically sealed CR-082 strategy benchmark comparison report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StratBenchmarkComparison {
    pub format_version: u16,
    pub preparation_id: String,
    pub research_scope_id: FactorResearchScopeId,
    pub inference_window: DateRange,
    pub dates: Vec<TradingDate>,
    pub instruments: Vec<InstrumentId>,
    pub common_label_fingerprint: String,
    pub subject: StratBenchmarkScore,
    pub equal_weight: StratBenchmarkScore,
    pub ic_weighted: StratBenchmarkScore,
    pub inverse_volatility: StratBenchmarkScore,
    pub seed: Option<u64>,
    pub package_version: Option<String>,
    pub deterministic_fingerprint: String,
}

impl StratBenchmarkComparison {
    /// Recompute and verify `format_version == 1` and `deterministic_fingerprint`.
    pub fn validate(&self) -> Result<(), DiagError> {
        let expected = domain_digest(
            b"alfars.strat-benchmark-comparison\0",
            &(
                self.format_version,
                &self.preparation_id,
                &self.research_scope_id,
                self.inference_window,
                &self.dates,
                &self.instruments,
                &self.common_label_fingerprint,
                &self.subject,
                &self.equal_weight,
                &self.ic_weighted,
                &self.inverse_volatility,
                self.seed,
                &self.package_version,
            ),
        )?;
        if self.format_version != 1 || expected != self.deterministic_fingerprint {
            return Err(DiagError::InvalidInput);
        }
        Ok(())
    }
}

/// Borrowed pure-slice inputs for CR-082 strategy benchmark Rank IC comparison.
///
/// Replaces `StratBenchmarkComparisonInput<'a>` (`alfars_strat::legacy::factor_warehouse::*`)
/// so `alfars-diag` carries zero `alfars-strat` dependency.
#[derive(Debug, Clone, Copy)]
pub struct StratBenchmarkInput<'a> {
    pub preparation_id: &'a str,
    pub research_scope_id: &'a FactorResearchScopeId,
    pub inference_window: DateRange,
    pub preparation_common_label_fingerprint: &'a str,
    pub common_label_fingerprint: &'a str,
    pub label_dates: &'a [TradingDate],
    pub label_instruments: &'a [InstrumentId],
    /// Row-major `label_dates.len() * label_instruments.len()` forward return labels.
    pub label_values: &'a [Option<f64>],
    pub subject: &'a SignalValues,
    pub equal_weight: &'a SignalValues,
    pub ic_weighted: &'a SignalValues,
    pub inverse_volatility: &'a SignalValues,
    pub minimum_pairs_per_date: usize,
    pub model_build: Option<(u64, &'a str)>,
}

/// Evaluate dated cross-sectional Rank IC of `subject` and three built-in benchmarks
/// (`equal_weight`, `ic_weighted`, `inverse_volatility`) against a common label panel
/// and seal a cryptographically fingerprinted [`StratBenchmarkComparison`].
pub fn compare_strat_benchmarks(
    input: &StratBenchmarkInput<'_>,
) -> Result<StratBenchmarkComparison, DiagError> {
    if input.preparation_common_label_fingerprint != input.common_label_fingerprint
        || input.minimum_pairs_per_date < 2
        || input.label_dates.windows(2).any(|w| w[0] >= w[1])
    {
        return Err(DiagError::InvalidInput);
    }
    let expected_label_cells = input
        .label_dates
        .len()
        .checked_mul(input.label_instruments.len())
        .ok_or(DiagError::InvalidInput)?;
    if input.label_values.len() != expected_label_cells {
        return Err(DiagError::InvalidInput);
    }

    let subject = StratBenchmarkScore::derive(
        "subject",
        input.subject,
        input.label_dates,
        input.label_instruments,
        input.label_values,
        input.minimum_pairs_per_date,
    )?;
    let equal_weight = StratBenchmarkScore::derive(
        "equal_weight",
        input.equal_weight,
        input.label_dates,
        input.label_instruments,
        input.label_values,
        input.minimum_pairs_per_date,
    )?;
    let ic_weighted = StratBenchmarkScore::derive(
        "ic_weighted",
        input.ic_weighted,
        input.label_dates,
        input.label_instruments,
        input.label_values,
        input.minimum_pairs_per_date,
    )?;
    let inverse_volatility = StratBenchmarkScore::derive(
        "inverse_volatility",
        input.inverse_volatility,
        input.label_dates,
        input.label_instruments,
        input.label_values,
        input.minimum_pairs_per_date,
    )?;

    let (seed, package_version) = input
        .model_build
        .map(|(seed, package)| (Some(seed), Some(package.to_string())))
        .unwrap_or((None, None));
    let mut comparison = StratBenchmarkComparison {
        format_version: 1,
        preparation_id: input.preparation_id.to_string(),
        research_scope_id: input.research_scope_id.clone(),
        inference_window: input.inference_window,
        dates: input.subject.rows.clone(),
        instruments: input.subject.instruments.clone(),
        common_label_fingerprint: input.common_label_fingerprint.to_string(),
        subject,
        equal_weight,
        ic_weighted,
        inverse_volatility,
        seed,
        package_version,
        deterministic_fingerprint: String::new(),
    };
    comparison.deterministic_fingerprint = domain_digest(
        b"alfars.strat-benchmark-comparison\0",
        &(
            comparison.format_version,
            &comparison.preparation_id,
            &comparison.research_scope_id,
            comparison.inference_window,
            &comparison.dates,
            &comparison.instruments,
            &comparison.common_label_fingerprint,
            &comparison.subject,
            &comparison.equal_weight,
            &comparison.ic_weighted,
            &comparison.inverse_volatility,
            comparison.seed,
            &comparison.package_version,
        ),
    )?;
    comparison.validate()?;
    Ok(comparison)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alfars_contracts::market::missing::MissingReason;
    use alfars_core::time::Date;

    #[test]
    fn verify_opt_neutrality_checks_residuals_bounds_and_seals_fingerprint() {
        let industries = vec!["TECH".to_string(), "TECH".to_string(), "FIN".to_string()];
        let styles = [1.0, -1.0, 0.0];
        let solve_fp = "a".repeat(64);
        let weight_fp = "b".repeat(64);
        let input = OptNeutralityInput {
            weights: &[0.25, 0.25, 0.50],
            benchmark_weights: &[0.25, 0.25, 0.50],
            industries: &industries,
            style_values: &styles,
            n_styles: 1,
            solve_status: "solved",
            solve_evidence_fingerprint: &solve_fp,
            weight_artifact_fingerprint: &weight_fp,
            tolerance: 1e-8,
            max_position: Some(0.6),
        };
        let report = verify_opt_neutrality(&input).expect("exact neutral weights pass");
        assert_eq!(report.status, "solved");
        assert_eq!(report.weight_sum_residual, 0.0);
        assert_eq!(report.max_industry_residual, 0.0);
        assert_eq!(report.max_style_residual, 0.0);
        assert_eq!(report.max_bound_residual, 0.0);
        assert_eq!(
            report.deterministic_fingerprint,
            report.computed_fingerprint()
        );

        let bad_status = OptNeutralityInput {
            solve_status: "infeasible",
            ..input
        };
        assert!(matches!(
            verify_opt_neutrality(&bad_status),
            Err(DiagError::InvalidParameter(_))
        ));

        let bad_cap = OptNeutralityInput {
            max_position: Some(0.4),
            ..input
        };
        assert!(matches!(
            verify_opt_neutrality(&bad_cap),
            Err(DiagError::InvalidParameter(_))
        ));
    }

    #[test]
    fn strat_benchmark_score_bounded_json_roundtrip() {
        let score = StratBenchmarkScore {
            method: "subject".into(),
            signal_fingerprint: "a".repeat(64),
            dated_rank_ic: vec![(TradingDate::from_days(1), Some(0.5))],
            measured_dates: 1,
            mean_rank_ic: Some(0.5),
            deterministic_fingerprint: "b".repeat(64),
        };
        let bytes = serde_json::to_vec(&score).expect("benchmark score wire");
        let decoded: StratBenchmarkScore = alfars_core::codec::json::deserialize_json_bounded(
            &bytes,
            alfars_core::codec::json::JsonLimits::new(bytes.len(), 16),
        )
        .expect("bounded benchmark score");
        assert_eq!(decoded, score);
        assert!(
            alfars_core::codec::json::deserialize_json_bounded::<StratBenchmarkScore>(
                &bytes,
                alfars_core::codec::json::JsonLimits::new(bytes.len() - 1, 16),
            )
            .is_err()
        );
    }

    #[test]
    fn compare_strat_benchmarks_computes_exact_rank_ic_and_handles_signed_zero() {
        let dates = vec![TradingDate::from_days(10), TradingDate::from_days(11)];
        let instruments = vec![InstrumentId(1), InstrumentId(2), InstrumentId(3)];
        let subject = SignalValues::new(
            dates.clone(),
            instruments.clone(),
            vec![1.0, 2.0, 3.0, 3.0, 2.0, 1.0],
            vec![None::<MissingReason>; 6],
        )
        .unwrap();
        // Signed zeros (-0.0 vs +0.0) must tie identically under core `average_ranks`.
        let signed_zero_sig = SignalValues::new(
            dates.clone(),
            instruments.clone(),
            vec![-0.0, 0.0, 1.0, 1.0, -0.0, 0.0],
            vec![None::<MissingReason>; 6],
        )
        .unwrap();
        let label_values = vec![
            Some(10.0),
            Some(20.0),
            Some(30.0),
            Some(10.0),
            Some(20.0),
            Some(30.0),
        ];
        let scope = FactorResearchScopeId::from_digest(b"CN:HS300:1d:close");
        let fp = "f".repeat(64);
        let prep_id = "e".repeat(64);
        let comparison = compare_strat_benchmarks(&StratBenchmarkInput {
            preparation_id: &prep_id,
            research_scope_id: &scope,
            inference_window: DateRange::new(Date::from_days(10), Date::from_days(11))
                .expect("valid range"),
            preparation_common_label_fingerprint: &fp,
            common_label_fingerprint: &fp,
            label_dates: &dates,
            label_instruments: &instruments,
            label_values: &label_values,
            subject: &subject,
            equal_weight: &signed_zero_sig,
            ic_weighted: &subject,
            inverse_volatility: &subject,
            minimum_pairs_per_date: 3,
            model_build: Some((42, "0.5.0")),
        })
        .expect("benchmark comparison");

        assert_eq!(comparison.subject.dated_rank_ic[0].1, Some(1.0));
        assert_eq!(comparison.subject.dated_rank_ic[1].1, Some(-1.0));
        assert_eq!(comparison.subject.mean_rank_ic, Some(0.0));
        assert_eq!(comparison.subject.measured_dates, 2);
        // Day 0 of signed_zero_sig has ranks [1.5, 1.5, 3.0] vs [1.0, 2.0, 3.0] -> sqrt(3)/2.
        let expected_tie_ic = 3.0_f64.sqrt() / 2.0;
        let actual_tie_ic = comparison.equal_weight.dated_rank_ic[0].1.unwrap();
        assert!((actual_tie_ic - expected_tie_ic).abs() < 1e-14);
        comparison.validate().expect("valid fingerprint");
    }
}
