//! Stateless research signal preview (`StratPreview`) over zero-legacy core
//! `FactorValueRecord` panels (`CR-122` / `ADR-020` Stage 1a-ii).

use std::collections::{HashMap, HashSet};
use std::mem::size_of;

use alfars_contracts::alpha::signal::SignalValues;
use alfars_contracts::market::missing::MissingReason;
use alfars_core::ids::InstrumentId;
use alfars_core::time::TradingDate;
use alfars_strat::{
    FactorPanelView, MissingPolicy, PreviewMethod, StratError, preview, preview_ext,
};
use rayon::prelude::*;

use crate::data::{
    FactorValueRecord, NamedPanelInputLineage, StableCalendarLineage, research_panel_query,
};
use crate::error::LabError;
use crate::session::AlfarsLab;

/// An inspection result. Deliberately has no serialization or production owner id.
#[derive(Debug)]
pub struct StratPreview {
    pub method: String,
    pub factor_fingerprints: Vec<String>,
    pub input_version_fingerprints: Vec<String>,
    pub signal: SignalValues,
    pub lag_sessions: u8,
    pub estimated_allocation_bytes: usize,
    pub market: String,
    pub as_of_micros: u64,
    pub calendar: StableCalendarLineage,
}

impl StratPreview {
    /// Convert this preview signal into a `lag_sessions == 1` `FactorValueRecord`
    /// carrying the exact `NotInUniverse` mask and Lab `as_of`/calendar provenance.
    pub fn to_factor_record(&self, name: Option<&str>) -> Result<FactorValueRecord, LabError> {
        let label = name.unwrap_or(&self.method).to_string();
        FactorValueRecord::from_signal_values(
            self.signal.rows.clone(),
            self.signal.instruments.clone(),
            &self.signal.values,
            &self.signal.missing,
            label,
            self.market.clone(),
            self.as_of_micros,
            self.calendar.clone(),
        )
        .map_err(|e| invalid(&format!("StratPreview.to_factor failed: {e}")))
    }
}

fn is_synthetic_factor(factor: &FactorValueRecord) -> bool {
    factor.input_version().inputs.is_empty()
        && (factor.expression().starts_with("custom:") || factor.expression().starts_with("strat:"))
}

fn invalid(detail: &str) -> LabError {
    LabError::Strat(StratError::InvalidRequest {
        detail: detail.into(),
    })
}

fn resource(error: impl std::fmt::Display) -> LabError {
    LabError::ResourceLimit {
        detail: format!("Strat preview: {error}"),
    }
}

/// Preview a stateless multi-factor combination (`factors.len() >= 2`).
pub fn preview_strat_ext(
    lab: &AlfarsLab,
    factors: &[&FactorValueRecord],
    method: PreviewMethod,
    weights: Option<&[f64]>,
    mask: Option<&[bool]>,
    missing_policy: MissingPolicy,
    max_task_allocation_bytes: usize,
) -> Result<StratPreview, LabError> {
    preview_strat_ext_inner(
        lab,
        factors,
        method,
        weights,
        mask,
        missing_policy,
        max_task_allocation_bytes,
        2,
    )
}

/// Internal research baseline helper allowing `factors.len() >= 1` (`AF-137`)
/// while preserving full cutoff, axis, lag, lineage, duplicate, and budget checks.
#[allow(
    clippy::too_many_arguments,
    reason = "stateless preview helper carries weights, mask, policy, and budget bounds"
)]
pub(crate) fn preview_strat_ext_allow_single(
    lab: &AlfarsLab,
    factors: &[&FactorValueRecord],
    method: PreviewMethod,
    weights: Option<&[f64]>,
    mask: Option<&[bool]>,
    missing_policy: MissingPolicy,
    max_task_allocation_bytes: usize,
) -> Result<StratPreview, LabError> {
    preview_strat_ext_inner(
        lab,
        factors,
        method,
        weights,
        mask,
        missing_policy,
        max_task_allocation_bytes,
        1,
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "stateless preview implementation carries all validation and budget bounds"
)]
fn preview_strat_ext_inner(
    lab: &AlfarsLab,
    factors: &[&FactorValueRecord],
    method: PreviewMethod,
    weights: Option<&[f64]>,
    mask: Option<&[bool]>,
    missing_policy: MissingPolicy,
    max_task_allocation_bytes: usize,
    min_factors: usize,
) -> Result<StratPreview, LabError> {
    let name = method.as_str();
    if factors.len() < min_factors {
        if min_factors >= 2 {
            return Err(invalid("preview requires at least two distinct factors"));
        }
        return Err(invalid("research synthesis requires at least one factor"));
    }
    if let Some(error) = lab.epoch_load_error() {
        return Err(LabError::Lookahead {
            detail: format!("preview cannot load research epoch: {error}"),
        });
    }
    let first = factors[0];
    let version = first.input_version();
    let context = lab.research_ctx().ok_or_else(|| LabError::Lookahead {
        detail: "preview requires a research cutoff".into(),
    })?;
    let (as_of, _) = research_panel_query(context)?;
    if as_of.micros() != version.as_of_micros {
        return Err(LabError::Lookahead {
            detail: "preview requires the FactorRun as-of cutoff in the current Lab".into(),
        });
    }
    let dates = first.dates().len();
    let assets = first.instruments().len();
    let cells = dates
        .checked_mul(assets)
        .ok_or_else(|| resource("shape overflow"))?;
    if dates == 0 || assets == 0 {
        return Err(invalid("preview requires nonempty axes"));
    }
    let mut lineage_count = 0usize;
    let mut metadata_bytes = name.len();
    let ref_non_synthetic = factors.iter().copied().find(|f| !is_synthetic_factor(f));
    let mut seen_defs: HashSet<(&str, &str, &str)> = HashSet::with_capacity(factors.len());
    for factor in factors {
        let input = factor.input_version();
        if factor.dates() != first.dates() || factor.instruments() != first.instruments() {
            return Err(invalid("preview factor date/instrument axes differ"));
        }
        if factor.market() != first.market()
            || factor.lag_sessions() != 1
            || input.as_of_micros != version.as_of_micros
            || input.calendar != version.calendar
        {
            return Err(invalid(
                "preview factor market/lag/as-of/calendar/universe/price basis differ",
            ));
        }
        if !is_synthetic_factor(factor)
            && let Some(ref_f) = ref_non_synthetic
        {
            let ref_v = ref_f.input_version();
            if input.universe != ref_v.universe || input.price_basis != ref_v.price_basis {
                return Err(invalid(
                    "preview factor market/lag/as-of/calendar/universe/price basis differ",
                ));
            }
        }
        if !seen_defs.insert((
            factor.expression(),
            factor.direction(),
            factor.normalization(),
        )) {
            return Err(invalid("preview contains a duplicate factor definition"));
        }
        let panel = factor.panel();
        if panel.channel_count != 1 || panel.values.len() != cells || panel.missing.len() != cells {
            return Err(invalid("preview factor panel shape is invalid"));
        }
        lineage_count = lineage_count
            .checked_add(input.inputs.len())
            .ok_or_else(|| resource("lineage size overflow"))?;
        metadata_bytes = metadata_bytes
            .checked_add(factor.deterministic_fingerprint().len())
            .and_then(|n| n.checked_add(factor.stable_input_version().fingerprint.len()))
            .ok_or_else(|| resource("metadata size overflow"))?;
    }
    let has_invalid_pair = |factor: &&FactorValueRecord| {
        let panel = factor.panel();
        panel
            .values
            .iter()
            .zip(&panel.missing)
            .any(|(value, reason)| match value {
                Some(value) => !value.is_finite() || reason.is_some(),
                None => reason.is_none(),
            })
    };
    let invalid_pair = if factors.len() >= 4 && cells.saturating_mul(factors.len()) >= 32_768 {
        factors.par_iter().any(has_invalid_pair)
    } else {
        factors.iter().any(has_invalid_pair)
    };
    if invalid_pair {
        return Err(invalid("preview factor value/missing pair is invalid"));
    }

    let row_cells = factors
        .len()
        .checked_mul(assets)
        .ok_or_else(|| resource("row overflow"))?;
    let inline = size_of::<StratPreview>() + 4 * size_of::<Vec<usize>>();
    let mut estimate = inline;
    for (count, width) in [
        (dates, size_of::<TradingDate>()),
        (assets, size_of::<InstrumentId>()),
        (cells, size_of::<f64>() + size_of::<Option<MissingReason>>()),
        (row_cells, size_of::<f64>()),
        (
            if matches!(method, PreviewMethod::RankAverage) {
                assets
            } else {
                0
            },
            size_of::<(usize, f64)>(),
        ),
        (
            factors.len(),
            size_of::<FactorPanelView<'_>>() + 2 * size_of::<String>(),
        ),
        (lineage_count, size_of::<&NamedPanelInputLineage>()),
        (metadata_bytes, 1),
    ] {
        estimate = count
            .checked_mul(width)
            .and_then(|n| estimate.checked_add(n))
            .ok_or_else(|| resource("allocation estimate overflow"))?;
    }
    if max_task_allocation_bytes == 0 || estimate > max_task_allocation_bytes {
        return Err(resource(format!(
            "requires {estimate} bytes, cap is {max_task_allocation_bytes}"
        )));
    }
    let mut seen_versions: HashMap<(u64, &str), &NamedPanelInputLineage> =
        HashMap::with_capacity(assets);
    let mut needs_full_lineage_check = false;
    'fast_lineage: for factor in factors {
        for entry in &factor.input_version().inputs {
            let key = (entry.instrument, entry.version.dataset.as_str());
            if let Some(prev) = seen_versions.get(&key) {
                if entry.version != prev.version {
                    needs_full_lineage_check = true;
                    break 'fast_lineage;
                }
            } else {
                seen_versions.insert(key, entry);
            }
        }
    }
    if needs_full_lineage_check {
        let mut lineage = Vec::with_capacity(lineage_count);
        for factor in factors {
            lineage.extend(factor.input_version().inputs.iter());
        }
        if lineage.len() >= 10_000 {
            lineage.par_sort_unstable_by(|a, b| {
                (a.instrument, &a.version.dataset).cmp(&(b.instrument, &b.version.dataset))
            });
        } else {
            lineage.sort_unstable_by(|a, b| {
                (a.instrument, &a.version.dataset).cmp(&(b.instrument, &b.version.dataset))
            });
        }
        if lineage.windows(2).any(|pair| {
            if pair[0].instrument != pair[1].instrument
                || pair[0].version.dataset != pair[1].version.dataset
                || pair[0].version == pair[1].version
            {
                return false;
            }
            if pair[0].version.schema_major != pair[1].version.schema_major
                || pair[0].version.schema_minor != pair[1].version.schema_minor
            {
                return true;
            }
            let in_session_projection = lab.data_env().is_some_and(|env| {
                env.pool.versions_compatible_under_projection(
                    &pair[0].version.dataset,
                    &pair[0].version.fingerprint,
                    &pair[1].version.fingerprint,
                )
            });
            let distinct_field_projection = pair[0].fields != pair[1].fields;
            !(in_session_projection || distinct_field_projection)
        }) {
            return Err(invalid("preview shared Data input versions differ"));
        }
    }
    let mut panels = Vec::with_capacity(factors.len());
    panels.extend(factors.iter().map(|factor| {
        let panel = factor.panel();
        FactorPanelView {
            dates: &panel.dates,
            instruments: &panel.instruments,
            values: &panel.values,
            missing: &panel.missing,
        }
    }));
    let signal =
        if weights.is_none() && mask.is_none() && missing_policy == MissingPolicy::Renormalize {
            preview(method, &panels, max_task_allocation_bytes)
        } else {
            preview_ext(
                method,
                &panels,
                weights,
                mask,
                missing_policy,
                max_task_allocation_bytes,
            )
        }
        .map_err(LabError::Strat)?;
    let mut factor_fingerprints = Vec::with_capacity(factors.len());
    let mut input_version_fingerprints = Vec::with_capacity(factors.len());
    for factor in factors {
        factor_fingerprints.push(factor.deterministic_fingerprint().to_owned());
        input_version_fingerprints.push(factor.stable_input_version().fingerprint.clone());
    }
    Ok(StratPreview {
        method: name.to_owned(),
        factor_fingerprints,
        input_version_fingerprints,
        signal,
        lag_sessions: 1,
        estimated_allocation_bytes: estimate,
        market: first.market().to_string(),
        as_of_micros: version.as_of_micros,
        calendar: version.calendar.clone(),
    })
}
