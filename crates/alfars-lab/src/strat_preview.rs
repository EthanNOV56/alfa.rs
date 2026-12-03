//! CR-122: stateless research products, separate from durable Strat owners.

use std::mem::size_of;

use super::records::{FactorValueRecord, NamedPanelInputLineage, StableCalendarLineage};
use super::{AlfarsLab, LabError};
use alfars_core::resource::{AllocationLedger, copy_string, reserve_vec_exact};
use alfars_core::temporal::TradingDate;
use alfars_data::{InstrumentId, MissingReason, PanelWire, StableCalendarVersion};
use alfars_strat::{
    BuiltinMethod, MissingPolicy, PreviewMethod, SignalValues, StratContract, StratError,
};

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
    pub stable_calendar: StableCalendarVersion,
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
            self.stable_calendar.clone(),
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

impl AlfarsLab {
    pub fn preview_strat(
        &self,
        factors: &[&FactorValueRecord],
        method: BuiltinMethod,
        max_task_allocation_bytes: usize,
    ) -> Result<StratPreview, LabError> {
        let preview_method = match method {
            BuiltinMethod::EqualWeight => PreviewMethod::EqualWeight,
            BuiltinMethod::RankAverage => PreviewMethod::RankAverage,
            _ => {
                return Err(invalid(
                    "preview method must be equal_weight or rank_average",
                ));
            }
        };
        self.preview_strat_ext(
            factors,
            preview_method,
            None,
            None,
            MissingPolicy::Renormalize,
            max_task_allocation_bytes,
        )
    }

    pub fn preview_strat_ext(
        &self,
        factors: &[&FactorValueRecord],
        method: PreviewMethod,
        weights: Option<&[f64]>,
        mask: Option<&[bool]>,
        missing_policy: MissingPolicy,
        max_task_allocation_bytes: usize,
    ) -> Result<StratPreview, LabError> {
        self.preview_strat_ext_inner(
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
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn preview_strat_ext_allow_single(
        &self,
        factors: &[&FactorValueRecord],
        method: PreviewMethod,
        weights: Option<&[f64]>,
        mask: Option<&[bool]>,
        missing_policy: MissingPolicy,
        max_task_allocation_bytes: usize,
    ) -> Result<StratPreview, LabError> {
        self.preview_strat_ext_inner(
            factors,
            method,
            weights,
            mask,
            missing_policy,
            max_task_allocation_bytes,
            1,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn preview_strat_ext_inner(
        &self,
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
        if let Some(error) = &self.epoch_load_error {
            return Err(LabError::Lookahead {
                detail: format!("preview cannot load research epoch: {error}"),
            });
        }
        let first = factors[0];
        let version = first.input_version();
        let context = self.research_ctx().ok_or_else(|| LabError::Lookahead {
            detail: "preview requires a research cutoff".into(),
        })?;
        let (as_of, _) = super::scheduler::research_panel_query(context)?;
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
        for (index, factor) in factors.iter().enumerate() {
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
            if factors[..index].iter().any(|other| {
                (
                    factor.expression(),
                    factor.direction(),
                    factor.normalization(),
                ) == (other.expression(), other.direction(), other.normalization())
            }) {
                return Err(invalid("preview contains a duplicate factor definition"));
            }
            let panel = factor.panel();
            if panel.channel_count != 1
                || panel.values.len() != cells
                || panel.missing.len() != cells
            {
                return Err(invalid("preview factor panel shape is invalid"));
            }
            if panel
                .values
                .iter()
                .zip(&panel.missing)
                .any(|(value, reason)| match value {
                    Some(value) => !value.is_finite() || reason.is_some(),
                    None => reason.is_none(),
                })
            {
                return Err(invalid("preview factor value/missing pair is invalid"));
            }
            lineage_count = lineage_count
                .checked_add(input.inputs.len())
                .ok_or_else(|| resource("lineage size overflow"))?;
            metadata_bytes = metadata_bytes
                .checked_add(factor.deterministic_fingerprint().len())
                .and_then(|n| n.checked_add(factor.stable_input_version().fingerprint.len()))
                .ok_or_else(|| resource("metadata size overflow"))?;
        }

        // Count inline carriers and all simultaneously resident additional buffers.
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
                size_of::<&PanelWire>() + 2 * size_of::<String>(),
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
        let mut ledger = AllocationLedger::new(max_task_allocation_bytes);
        ledger
            .charge_capacity("preview carriers", inline)
            .map_err(resource)?;
        let mut lineage = Vec::new();
        reserve_vec_exact(&mut ledger, &mut lineage, lineage_count, "preview lineage")
            .map_err(resource)?;
        for factor in factors {
            lineage.extend(factor.input_version().inputs.iter());
        }
        lineage.sort_unstable_by(|a, b| {
            (a.instrument, &a.version.dataset).cmp(&(b.instrument, &b.version.dataset))
        });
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
            let in_session_projection = self.data_env.as_ref().is_some_and(|env| {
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
        let mut panels = Vec::new();
        reserve_vec_exact(&mut ledger, &mut panels, factors.len(), "preview panels")
            .map_err(resource)?;
        panels.extend(factors.iter().map(|factor| factor.panel()));
        let signal =
            StratContract::preview_ext(method, &panels, weights, mask, missing_policy, &mut ledger)
                .map_err(LabError::Strat)?;
        let mut factor_fingerprints = Vec::new();
        let mut input_version_fingerprints = Vec::new();
        reserve_vec_exact(
            &mut ledger,
            &mut factor_fingerprints,
            factors.len(),
            "preview fingerprints",
        )
        .map_err(resource)?;
        reserve_vec_exact(
            &mut ledger,
            &mut input_version_fingerprints,
            factors.len(),
            "preview versions",
        )
        .map_err(resource)?;
        for factor in factors {
            factor_fingerprints.push(
                copy_string(
                    &mut ledger,
                    factor.deterministic_fingerprint(),
                    "preview fingerprint",
                )
                .map_err(resource)?,
            );
            input_version_fingerprints.push(
                copy_string(
                    &mut ledger,
                    &factor.stable_input_version().fingerprint,
                    "preview version",
                )
                .map_err(resource)?,
            );
        }
        Ok(StratPreview {
            method: copy_string(&mut ledger, name, "preview method").map_err(resource)?,
            factor_fingerprints,
            input_version_fingerprints,
            signal,
            lag_sessions: 1,
            estimated_allocation_bytes: estimate,
            market: first.market().to_string(),
            as_of_micros: version.as_of_micros,
            calendar: version.calendar.clone(),
            stable_calendar: first.stable_input_version().calendar.clone(),
        })
    }
}
