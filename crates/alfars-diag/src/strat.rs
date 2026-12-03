//! CR-082 evidence-only Strat benchmark comparison.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use alfars_core::temporal::{DateRange, TradingDate};
use alfars_data::InstrumentId;
use alfars_expr::FactorResearchScopeId;
use alfars_strat::{SignalValues, StratBenchmarkDecl, StratCommonLabel, StratInputSnapshot};

use super::{DiagEngine, DiagError};

fn digest<T: Serialize>(domain: &[u8], value: &T) -> Result<String, DiagError> {
    let bytes = serde_json::to_vec(value).map_err(|_| DiagError::InvalidInput)?;
    let mut hasher = Sha256::new();
    hasher.update(domain);
    hasher.update((bytes.len() as u64).to_be_bytes());
    hasher.update(bytes);
    Ok(format!("{:x}", hasher.finalize()))
}

fn average_ranks(values: &[(usize, f64)]) -> Vec<(usize, f64)> {
    let mut sorted = values.to_vec();
    sorted.sort_by(|left, right| {
        left.1
            .total_cmp(&right.1)
            .then_with(|| left.0.cmp(&right.0))
    });
    let mut ranked = Vec::with_capacity(sorted.len());
    let mut start = 0_usize;
    while start < sorted.len() {
        let mut end = start + 1;
        while end < sorted.len() && sorted[end].1.to_bits() == sorted[start].1.to_bits() {
            end += 1;
        }
        let rank = (start + end - 1) as f64 / 2.0;
        ranked.extend(sorted[start..end].iter().map(|(index, _)| (*index, rank)));
        start = end;
    }
    ranked.sort_by_key(|(index, _)| *index);
    ranked
}

fn pearson(left: &[f64], right: &[f64]) -> Option<f64> {
    if left.len() < 2 || left.len() != right.len() {
        return None;
    }
    let mean_left = left.iter().sum::<f64>() / left.len() as f64;
    let mean_right = right.iter().sum::<f64>() / right.len() as f64;
    let mut covariance = 0.0;
    let mut variance_left = 0.0;
    let mut variance_right = 0.0;
    for (left, right) in left.iter().zip(right) {
        let centered_left = left - mean_left;
        let centered_right = right - mean_right;
        covariance += centered_left * centered_right;
        variance_left += centered_left * centered_left;
        variance_right += centered_right * centered_right;
    }
    if variance_left <= 0.0 || variance_right <= 0.0 {
        return None;
    }
    let value = covariance / (variance_left * variance_right).sqrt();
    value.is_finite().then_some(value)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StratBenchmarkScore {
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub method: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub signal_fingerprint: String,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    pub dated_rank_ic: Vec<(TradingDate, Option<f64>)>,
    pub measured_dates: u64,
    pub mean_rank_ic: Option<f64>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub deterministic_fingerprint: String,
}

impl StratBenchmarkScore {
    fn derive(
        method: &str,
        signal: &SignalValues,
        label: &StratCommonLabel,
        minimum_pairs: usize,
    ) -> Result<Self, DiagError> {
        if signal.instruments != label.instruments {
            return Err(DiagError::InvalidInput);
        }
        let signal_fingerprint = digest(b"alfars.strat-signal\0", signal)?;
        let mut dated_rank_ic = Vec::new();
        dated_rank_ic
            .try_reserve_exact(signal.rows.len())
            .map_err(|_| DiagError::ResourceLimit)?;
        for (row, date) in signal.rows.iter().enumerate() {
            let label_row = label
                .dates
                .binary_search(date)
                .map_err(|_| DiagError::InvalidInput)?;
            let mut left = Vec::new();
            let mut right = Vec::new();
            for instrument in 0..signal.instruments.len() {
                let signal_cell = row * signal.instruments.len() + instrument;
                let label_cell = label_row * label.instruments.len() + instrument;
                let signal_value = signal.values[signal_cell];
                if signal.missing[signal_cell].is_none()
                    && signal_value.is_finite()
                    && let Some(label_value) = label.values[label_cell]
                    && label_value.is_finite()
                {
                    left.push((instrument, signal_value));
                    right.push((instrument, label_value));
                }
            }
            let value = if left.len() >= minimum_pairs {
                let left = average_ranks(&left)
                    .into_iter()
                    .map(|(_, rank)| rank)
                    .collect::<Vec<_>>();
                let right = average_ranks(&right)
                    .into_iter()
                    .map(|(_, rank)| rank)
                    .collect::<Vec<_>>();
                pearson(&left, &right)
            } else {
                None
            };
            dated_rank_ic.push((*date, value));
        }
        let measured = dated_rank_ic
            .iter()
            .filter_map(|(_, value)| *value)
            .collect::<Vec<_>>();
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
        score.deterministic_fingerprint = digest(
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

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StratBenchmarkComparison {
    pub format_version: u16,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub preparation_id: String,
    pub research_scope_id: FactorResearchScopeId,
    pub inference_window: DateRange,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    pub dates: Vec<TradingDate>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_vec")]
    pub instruments: Vec<InstrumentId>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub common_label_fingerprint: String,
    pub subject: StratBenchmarkScore,
    pub equal_weight: StratBenchmarkScore,
    pub ic_weighted: StratBenchmarkScore,
    pub inverse_volatility: StratBenchmarkScore,
    pub seed: Option<u64>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_option_string")]
    pub package_version: Option<String>,
    #[serde(deserialize_with = "alfars_core::resource::deserialize_string")]
    pub deterministic_fingerprint: String,
}

impl StratBenchmarkComparison {
    pub fn validate(&self) -> Result<(), DiagError> {
        let expected = digest(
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

pub struct StratBenchmarkComparisonInput<'a> {
    pub preparation: &'a StratInputSnapshot,
    pub common_label: &'a StratCommonLabel,
    pub subject: &'a SignalValues,
    pub equal_weight: &'a SignalValues,
    pub ic_weighted: &'a SignalValues,
    pub inverse_volatility: &'a SignalValues,
    pub declaration: &'a StratBenchmarkDecl,
    pub model_build: Option<(u64, &'a str)>,
}

impl DiagEngine {
    pub fn strat_benchmark_compare(
        &self,
        input: &StratBenchmarkComparisonInput<'_>,
    ) -> Result<StratBenchmarkComparison, DiagError> {
        input
            .preparation
            .validate()
            .map_err(|_| DiagError::InvalidInput)?;
        input
            .common_label
            .validate()
            .map_err(|_| DiagError::InvalidInput)?;
        input
            .declaration
            .validate()
            .map_err(|_| DiagError::InvalidInput)?;
        if input.preparation.common_label_fingerprint
            != input.common_label.deterministic_fingerprint
        {
            return Err(DiagError::InvalidInput);
        }
        let subject = StratBenchmarkScore::derive(
            "subject",
            input.subject,
            input.common_label,
            input.declaration.minimum_pairs_per_date,
        )?;
        let equal_weight = StratBenchmarkScore::derive(
            "equal_weight",
            input.equal_weight,
            input.common_label,
            input.declaration.minimum_pairs_per_date,
        )?;
        let ic_weighted = StratBenchmarkScore::derive(
            "ic_weighted",
            input.ic_weighted,
            input.common_label,
            input.declaration.minimum_pairs_per_date,
        )?;
        let inverse_volatility = StratBenchmarkScore::derive(
            "inverse_volatility",
            input.inverse_volatility,
            input.common_label,
            input.declaration.minimum_pairs_per_date,
        )?;
        let (seed, package_version) = input
            .model_build
            .map(|(seed, package)| (Some(seed), Some(package.to_string())))
            .unwrap_or((None, None));
        let mut comparison = StratBenchmarkComparison {
            format_version: 1,
            preparation_id: input.preparation.deterministic_fingerprint.clone(),
            research_scope_id: input.preparation.research_scope_id.clone(),
            inference_window: input.preparation.request.inference_window,
            dates: input.subject.rows.clone(),
            instruments: input.subject.instruments.clone(),
            common_label_fingerprint: input.common_label.deterministic_fingerprint.clone(),
            subject,
            equal_weight,
            ic_weighted,
            inverse_volatility,
            seed,
            package_version,
            deterministic_fingerprint: String::new(),
        };
        comparison.deterministic_fingerprint = digest(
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use alfars_data::{MissingReason, StableCalendarVersion, StablePanelVersion, StablePriceBasis};

    #[test]
    fn strat_benchmark_score_final_vec_reservation_is_fallible() {
        let score = StratBenchmarkScore {
            method: "subject".into(),
            signal_fingerprint: "a".repeat(64),
            dated_rank_ic: vec![(TradingDate::from_days(1), Some(0.5))],
            measured_dates: 1,
            mean_rank_ic: Some(0.5),
            deterministic_fingerprint: "b".repeat(64),
        };
        let bytes = serde_json::to_vec(&score).expect("benchmark score wire");
        alfars_core::resource::fail_next_owner_reservation_for_test();
        let error = serde_json::from_slice::<StratBenchmarkScore>(&bytes)
            .expect_err("injected benchmark carrier reservation must reject");
        assert!(error.to_string().contains("resource limit:"));
    }

    #[test]
    fn strat_diag_benchmark_rank_ic_external_recompute() {
        let dates = vec![TradingDate::from_days(10), TradingDate::from_days(11)];
        let instruments = vec![InstrumentId(1), InstrumentId(2), InstrumentId(3)];
        let signal = SignalValues::new(
            dates.clone(),
            instruments.clone(),
            vec![1.0, 2.0, 3.0, 3.0, 2.0, 1.0],
            vec![None::<MissingReason>; 6],
        )
        .unwrap();
        let label = StratCommonLabel {
            format_version: 1,
            ordered_binding_fingerprints: vec!["1".repeat(64), "2".repeat(64)],
            label_panel_version: StablePanelVersion {
                security_code_history: None,
                schema_version: "panel-version.v1".into(),
                market: "CN".into(),
                frequency_code: "1d".into(),
                fields: vec!["close".into(), "prev_close".into()],
                dates: dates.clone(),
                instruments: instruments.clone(),
                inputs: Vec::new(),
                as_of_micros: 0,
                calendar: StableCalendarVersion {
                    source_name: "published-cn-calendar".into(),
                    market: "CN".into(),
                    calendar_kind: "trading".into(),
                    version_code: "official".into(),
                    published_at_micros: 0,
                    rule_schema: "sse".into(),
                    content_fingerprint: "c".repeat(64),
                },
                universe: None,
                participation_fingerprint: None,
                price_basis: StablePriceBasis::Raw,
                methodology_version: None,
                fingerprint: "d".repeat(64),
            },
            dates,
            instruments,
            values: vec![
                Some(10.0),
                Some(20.0),
                Some(30.0),
                Some(10.0),
                Some(20.0),
                Some(30.0),
            ],
            missing: vec![None; 6],
            deterministic_fingerprint: "f".repeat(64),
        };

        // The hand calculation is Spearman(+1, -1), hence mean zero.
        let score = StratBenchmarkScore::derive("subject", &signal, &label, 3).unwrap();
        assert_eq!(score.dated_rank_ic[0].1, Some(1.0));
        assert_eq!(score.dated_rank_ic[1].1, Some(-1.0));
        assert_eq!(score.mean_rank_ic, Some(0.0));
        assert_eq!(score.measured_dates, 2);
    }
}
