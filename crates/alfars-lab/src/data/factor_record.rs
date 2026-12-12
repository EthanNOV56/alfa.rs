//! Core `FactorValueProvenance` and `FactorValueRecord` wire carriers and
//! validation/rehydration methods.

use std::collections::HashMap;

use alfars_contracts::market::missing::MissingReason;
use alfars_core::ids::InstrumentId;
use alfars_core::time::{Frequency, Timestamp, TradingDate};
use alfars_data::{DataError, DatasetRegistry, PanelCalendarLineage, PanelWire, QualityMark};
use alfars_expr::error::{FactorVersion, RevisionReason};
use alfars_expr::eval::FactorValue;

use super::panel_lineage::{
    FactorCalendarVersion, FactorPanelLineage, FactorPanelPriceBasis, FactorRevisionChainWire,
    StableCalendarLineage, StablePanelVersion, StablePriceBasis, fast_panel_wire_digest,
    lag_panel_core_to_wire, record_error, record_hash,
};

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorValueProvenance {
    pub revision: FactorRevisionChainWire,
    pub quality_marks: Vec<QualityMark>,
    pub deterministic_fingerprint: String,
}

impl FactorValueProvenance {
    fn from_value(value: &FactorValue) -> Result<Self, DataError> {
        let revision = FactorRevisionChainWire::from_version(&value.version)?;
        let quality_marks = value.marks.clone();
        let deterministic_fingerprint = record_hash(&(&revision, &quality_marks))?;
        Ok(Self {
            revision,
            quality_marks,
            deterministic_fingerprint,
        })
    }

    pub fn validate(&self) -> Result<(), DataError> {
        self.revision.validate()?;
        if record_hash(&(&self.revision, &self.quality_marks))? != self.deterministic_fingerprint {
            return Err(record_error("factor value provenance fingerprint mismatch"));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorValueRecord {
    format_version: u16,
    id: u64,
    market: String,
    panel: PanelWire,
    input_version: StablePanelVersion,
    stable_input_version: FactorPanelLineage,
    version_seq: usize,
    provenance: FactorValueProvenance,
    direction: String,
    expression: String,
    normalization: String,
    lag_sessions: u8,
    raw_factor_fingerprint: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    stable_release_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    stable_evaluation_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    mask_fingerprint: Option<String>,
    deterministic_fingerprint: String,
}

impl FactorValueRecord {
    pub fn mask_fingerprint(&self) -> Option<String> {
        self.mask_fingerprint.clone()
    }

    pub fn panel_wire(&self) -> &PanelWire {
        &self.panel
    }

    pub(crate) fn panel_wire_mut(&mut self) -> &mut PanelWire {
        &mut self.panel
    }

    pub fn estimated_heap_bytes(&self) -> u64 {
        let cells = self.panel.values.capacity().max(self.panel.values.len()) as u64;
        let cell_bytes = cells.saturating_mul(
            (std::mem::size_of::<Option<f64>>() + std::mem::size_of::<Option<MissingReason>>())
                as u64,
        );
        let axes_bytes = (self.panel.dates.capacity() as u64)
            .saturating_mul(std::mem::size_of::<TradingDate>() as u64)
            .saturating_add(
                (self.panel.instruments.capacity() as u64)
                    .saturating_mul(std::mem::size_of::<InstrumentId>() as u64),
            );
        let lineage_entries =
            (self.input_version.inputs.len() + self.stable_input_version.inputs.len()) as u64;
        let lineage_bytes = lineage_entries.saturating_mul(512);
        cell_bytes
            .saturating_add(axes_bytes)
            .saturating_add(lineage_bytes)
    }

    pub fn clone_metadata_without_cells(&self) -> Self {
        let mut meta = Self {
            format_version: self.format_version,
            id: self.id,
            market: self.market.clone(),
            panel: PanelWire {
                schema_version: self.panel.schema_version.clone(),
                layout: self.panel.layout.clone(),
                channel_count: self.panel.channel_count,
                dates: self.panel.dates.clone(),
                instruments: self.panel.instruments.clone(),
                values: Vec::new(),
                missing: Vec::new(),
            },
            input_version: self.input_version.clone(),
            stable_input_version: self.stable_input_version.clone(),
            version_seq: self.version_seq,
            provenance: self.provenance.clone(),
            direction: self.direction.clone(),
            expression: self.expression.clone(),
            normalization: self.normalization.clone(),
            lag_sessions: self.lag_sessions,
            raw_factor_fingerprint: self.raw_factor_fingerprint.clone(),
            stable_release_id: self.stable_release_id.clone(),
            stable_evaluation_id: self.stable_evaluation_id.clone(),
            mask_fingerprint: self.mask_fingerprint.clone(),
            deterministic_fingerprint: self.deterministic_fingerprint.clone(),
        };
        meta.panel.values.shrink_to_fit();
        meta.panel.missing.shrink_to_fit();
        meta
    }

    pub fn attach_cached_cells(
        mut self,
        values: Vec<Option<f64>>,
        missing: Vec<Option<MissingReason>>,
    ) -> Result<Self, DataError> {
        let expected_cells = self
            .panel
            .dates
            .len()
            .checked_mul(self.panel.instruments.len())
            .ok_or_else(|| record_error("cached factor panel axis overflow"))?;
        if self.panel.channel_count != 1 {
            return Err(record_error(format!(
                "cached factor panel requires 1 channel, got {}",
                self.panel.channel_count
            )));
        }
        if values.len() != expected_cells || missing.len() != expected_cells {
            return Err(record_error(format!(
                "cached factor panel cell count mismatch: values={}, missing={}, expected={expected_cells}",
                values.len(),
                missing.len()
            )));
        }
        let format_ok = match (self.format_version, self.lag_sessions) {
            (2, 1) => self.stable_input_version.frequency_code == "1d",
            (3, 0) => self.stable_input_version.frequency_code == "1q",
            _ => false,
        };
        if !format_ok
            || self.raw_factor_fingerprint.is_empty()
            || self.deterministic_fingerprint.is_empty()
        {
            return Err(record_error(
                "cached factor record failed format/fingerprint structural validation",
            ));
        }
        self.panel.values = values;
        self.panel.missing = missing;
        Ok(self)
    }

    fn compute_deterministic_fingerprint(&self) -> Result<String, DataError> {
        let panel_digest = fast_panel_wire_digest(&self.panel);
        record_hash(&(
            ("fvr.v2", self.format_version),
            self.id,
            self.market.as_str(),
            panel_digest.as_str(),
            &self.input_version,
            &self.stable_input_version,
            self.version_seq,
            &self.provenance,
            self.direction.as_str(),
            self.expression.as_str(),
            self.normalization.as_str(),
            self.lag_sessions,
            self.raw_factor_fingerprint.as_str(),
            &self.stable_release_id,
            &self.stable_evaluation_id,
            &self.mask_fingerprint,
        ))
    }

    fn compute_legacy_json_fingerprint(&self) -> Result<String, DataError> {
        record_hash(&(
            self.format_version,
            self.id,
            self.market.as_str(),
            &self.panel,
            &self.input_version,
            &self.stable_input_version,
            self.version_seq,
            &self.provenance,
            self.direction.as_str(),
            self.expression.as_str(),
            self.normalization.as_str(),
            self.lag_sessions,
            self.raw_factor_fingerprint.as_str(),
            &self.stable_release_id,
            &self.stable_evaluation_id,
            &self.mask_fingerprint,
        ))
    }

    pub fn with_postprocessed_panel(
        &self,
        values: Vec<Option<f64>>,
        missing: Vec<Option<MissingReason>>,
        normalization: String,
    ) -> Result<Self, DataError> {
        let cells = self.panel.values.len();
        if values.len() != cells || missing.len() != cells {
            return Err(record_error(
                "postprocessed factor panel length does not match source factor",
            ));
        }
        let mut record = self.clone();
        record.panel.values = values;
        record.panel.missing = missing;
        record.normalization = if record.normalization.is_empty() || record.normalization == "none"
        {
            normalization
        } else {
            format!("{} -> {normalization}", record.normalization)
        };
        record.stable_release_id = None;
        record.stable_evaluation_id = None;
        record.deterministic_fingerprint = record.compute_deterministic_fingerprint()?;
        Ok(record)
    }

    pub fn from_value(
        value: &FactorValue,
        stable_input_version: FactorPanelLineage,
        registry: &DatasetRegistry,
        direction: String,
        expression: String,
        normalization: String,
        stable_binding: Option<(
            &alfars_contracts::domain_ids::expr::FactorReleaseId,
            &alfars_contracts::domain_ids::expr::FactorEvaluationId,
        )>,
    ) -> Result<Self, DataError> {
        let (panel, format_version, lag_sessions) = match value.input_version().frequency() {
            Frequency::D1 => (lag_panel_core_to_wire(value.panel())?, 2, 1),
            Frequency::Q1 => (value.panel().to_wire(), 3, 0),
            other => {
                return Err(record_error(format!(
                    "FactorRun record does not support {other:?} panels"
                )));
            }
        };
        let input_version = StablePanelVersion::from_version(value.input_version(), registry)?;
        input_version.try_into_version_for_axes(&panel, registry)?;
        stable_input_version
            .validate_code_history()
            .map_err(|error| {
                record_error(format!(
                    "stable input-version code-history context: {error}"
                ))
            })?;
        let expected_code_history = match value.input_version().security_code_history() {
            Some(snap) => Some(serde_json::to_value(snap).map_err(|e| {
                record_error(format!("security_code_history serialization failed: {e}"))
            })?),
            None => None,
        };
        if stable_input_version.security_code_history != expected_code_history
            || stable_input_version.fingerprint != value.input_version().fingerprint()
            || stable_input_version.dates != value.dates()
            || stable_input_version.instruments != value.instruments()
            || stable_input_version.market != value.market
            || stable_input_version.frequency_code
                != alfars_data::catalog_frequency_label(value.input_version().frequency())
        {
            return Err(record_error(
                "stable input-version wire does not match FactorValue",
            ));
        }
        let raw_factor_fingerprint = value.instance_fingerprint().to_string();
        let provenance = FactorValueProvenance::from_value(value)?;
        let mut record = Self {
            format_version,
            id: value.id.as_u64(),
            market: value.market.clone(),
            panel,
            input_version,
            stable_input_version,
            version_seq: value.version.seq,
            provenance,
            direction,
            expression,
            normalization,
            lag_sessions,
            raw_factor_fingerprint,
            stable_release_id: stable_binding.map(|(release, _)| release.as_str().to_string()),
            stable_evaluation_id: stable_binding
                .map(|(_, evaluation)| evaluation.as_str().to_string()),
            mask_fingerprint: value.mask_fingerprint(),
            deterministic_fingerprint: String::new(),
        };
        record.deterministic_fingerprint = record.compute_deterministic_fingerprint()?;
        Ok(record)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "custom-matrix constructor enforces axis, lag, direction, market, and calendar lineage"
    )]
    pub fn from_custom_matrix(
        dates: Vec<TradingDate>,
        instruments: Vec<InstrumentId>,
        raw_values: &[f64],
        name: String,
        direction: String,
        market: String,
        apply_lag: bool,
        as_of: Timestamp,
        calendar: &PanelCalendarLineage,
    ) -> Result<Self, DataError> {
        let n_dates = dates.len();
        let n_assets = instruments.len();
        if n_dates < 2 || n_assets == 0 {
            return Err(record_error(
                "from_custom_matrix requires >= 2 dates and >= 1 instrument",
            ));
        }
        let cells = n_dates
            .checked_mul(n_assets)
            .ok_or_else(|| record_error("from_custom_matrix shape overflow"))?;
        if raw_values.len() != cells {
            return Err(record_error(format!(
                "from_custom_matrix values length {} != dates({}) * instruments({})",
                raw_values.len(),
                n_dates,
                n_assets
            )));
        }
        if !matches!(direction.as_str(), "long" | "reverse") {
            return Err(record_error(format!(
                "from_custom_matrix direction must be \"long\"|\"reverse\" (got {direction:?})"
            )));
        }
        let sign = if direction == "reverse" { -1.0 } else { 1.0 };
        let mut values: Vec<Option<f64>> = vec![None; cells];
        let mut missing: Vec<Option<MissingReason>> = vec![None; cells];
        if apply_lag {
            missing[..n_assets].fill(Some(MissingReason::Missing));
            for t in 1..n_dates {
                let src_off = (t - 1) * n_assets;
                let dst_off = t * n_assets;
                for c in 0..n_assets {
                    let v = raw_values[src_off + c];
                    if v.is_finite() {
                        values[dst_off + c] = Some(sign * v);
                    } else {
                        missing[dst_off + c] = Some(MissingReason::Missing);
                    }
                }
            }
        } else {
            if raw_values[..n_assets].iter().any(|v| v.is_finite()) {
                return Err(record_error(
                    "from_custom_matrix with already_lagged=True requires row 0 to be all NaN \
                     (lag_sessions == 1 anti-lookahead guard)",
                ));
            }
            missing[..n_assets].fill(Some(MissingReason::Missing));
            for idx in n_assets..cells {
                let v = raw_values[idx];
                if v.is_finite() {
                    values[idx] = Some(sign * v);
                } else {
                    missing[idx] = Some(MissingReason::Missing);
                }
            }
        }
        let panel = PanelWire {
            schema_version: "panel.v1".to_string(),
            layout: "channel_date_instrument_row_major".to_string(),
            channel_count: 1,
            dates: dates.clone(),
            instruments: instruments.clone(),
            values,
            missing,
        };
        let panel_fp = record_hash(&(fast_panel_wire_digest(&panel), &name, as_of.micros()))?;
        let stable_cal = StableCalendarLineage::from_lineage(calendar);
        let input_version = StablePanelVersion {
            schema_version: "panel-version.v1".to_string(),
            fields: vec![name.clone()],
            inputs: Vec::new(),
            as_of_micros: as_of.micros(),
            calendar: stable_cal,
            universe: None,
            price_basis: StablePriceBasis::Raw,
            security_code_history: None,
            fingerprint: panel_fp.clone(),
        };
        let stable_input_version = FactorPanelLineage {
            schema_version: "stable-panel-version.v1".to_string(),
            market: market.clone(),
            frequency_code: "1d".to_string(),
            fields: vec![name.clone()],
            dates,
            instruments,
            inputs: Vec::new(),
            as_of_micros: as_of.micros(),
            calendar: FactorCalendarVersion::from_lineage(calendar),
            universe: None,
            participation_fingerprint: None,
            price_basis: FactorPanelPriceBasis::Raw,
            security_code_history: None,
            methodology_version: None,
            fingerprint: panel_fp.clone(),
        };
        let revision = FactorRevisionChainWire::from_version(&FactorVersion {
            seq: 1,
            reason: RevisionReason::Initial,
            supersedes: None,
        })?;
        let provenance_fp = record_hash(&(&revision, &Vec::<QualityMark>::new()))?;
        let provenance = FactorValueProvenance {
            revision,
            quality_marks: Vec::new(),
            deterministic_fingerprint: provenance_fp,
        };
        let mut record = Self {
            format_version: 2,
            id: 0,
            market,
            panel,
            input_version,
            stable_input_version,
            version_seq: 1,
            provenance,
            direction,
            expression: format!("custom:{name}"),
            normalization: if sign < 0.0 {
                "neg(custom)".to_string()
            } else {
                String::new()
            },
            lag_sessions: 1,
            raw_factor_fingerprint: panel_fp,
            stable_release_id: None,
            stable_evaluation_id: None,
            mask_fingerprint: None,
            deterministic_fingerprint: String::new(),
        };
        record.deterministic_fingerprint = record.compute_deterministic_fingerprint()?;
        Ok(record)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "signal-to-factor projection carries axes, values, missing mask, and calendar lineage"
    )]
    pub fn from_signal_values(
        dates: Vec<TradingDate>,
        instruments: Vec<InstrumentId>,
        raw_values: &[f64],
        raw_missing: &[Option<MissingReason>],
        name: String,
        market: String,
        as_of_micros: u64,
        calendar: StableCalendarLineage,
    ) -> Result<Self, DataError> {
        let n_dates = dates.len();
        let n_assets = instruments.len();
        let cells = n_dates
            .checked_mul(n_assets)
            .ok_or_else(|| record_error("from_signal_values shape overflow"))?;
        if cells == 0 || raw_values.len() != cells || raw_missing.len() != cells {
            return Err(record_error("from_signal_values shape mismatch"));
        }
        let mut values = Vec::with_capacity(cells);
        let mut missing = Vec::with_capacity(cells);
        for (&v, m) in raw_values.iter().zip(raw_missing.iter()) {
            if m.is_none() && v.is_finite() {
                values.push(Some(v));
                missing.push(None);
            } else {
                values.push(None);
                missing.push(m.clone().or(Some(MissingReason::Missing)));
            }
        }
        let panel = PanelWire {
            schema_version: "panel.v1".to_string(),
            layout: "channel_date_instrument_row_major".to_string(),
            channel_count: 1,
            dates: dates.clone(),
            instruments: instruments.clone(),
            values,
            missing,
        };
        let panel_fp = record_hash(&(fast_panel_wire_digest(&panel), &name, as_of_micros))?;
        let stable_calendar = FactorCalendarVersion::from_stable_calendar(&calendar);
        let input_version = StablePanelVersion {
            schema_version: "panel-version.v1".to_string(),
            fields: vec![name.clone()],
            inputs: Vec::new(),
            as_of_micros,
            calendar,
            universe: None,
            price_basis: StablePriceBasis::Raw,
            security_code_history: None,
            fingerprint: panel_fp.clone(),
        };
        let stable_input_version = FactorPanelLineage {
            schema_version: "stable-panel-version.v1".to_string(),
            market: market.clone(),
            frequency_code: "1d".to_string(),
            fields: vec![name.clone()],
            dates,
            instruments,
            inputs: Vec::new(),
            as_of_micros,
            calendar: stable_calendar,
            universe: None,
            participation_fingerprint: None,
            price_basis: FactorPanelPriceBasis::Raw,
            security_code_history: None,
            methodology_version: None,
            fingerprint: panel_fp.clone(),
        };
        let revision = FactorRevisionChainWire::from_version(&FactorVersion {
            seq: 1,
            reason: RevisionReason::Initial,
            supersedes: None,
        })?;
        let provenance_fp = record_hash(&(&revision, &Vec::<QualityMark>::new()))?;
        let provenance = FactorValueProvenance {
            revision,
            quality_marks: Vec::new(),
            deterministic_fingerprint: provenance_fp,
        };
        let mut record = Self {
            format_version: 2,
            id: 0,
            market,
            panel,
            input_version,
            stable_input_version,
            version_seq: 1,
            provenance,
            direction: "long".to_string(),
            expression: format!("strat:{name}"),
            normalization: String::new(),
            lag_sessions: 1,
            raw_factor_fingerprint: panel_fp,
            stable_release_id: None,
            stable_evaluation_id: None,
            mask_fingerprint: None,
            deterministic_fingerprint: String::new(),
        };
        record.deterministic_fingerprint = record.compute_deterministic_fingerprint()?;
        Ok(record)
    }

    pub fn decode(json: &str, registry: Option<&DatasetRegistry>) -> Result<Self, DataError> {
        Self::decode_inner(json, registry, true)
    }

    pub fn decode_committed(json: &str) -> Result<Self, DataError> {
        Self::decode_inner(json, None, false)
    }

    fn decode_inner(
        json: &str,
        registry: Option<&DatasetRegistry>,
        require_registry: bool,
    ) -> Result<Self, DataError> {
        let record: Self = serde_json::from_str(json).map_err(|error| {
            record_error(format!(
                "factor value record must be panel.v1 + panel-version.v1: {error}"
            ))
        })?;
        record.validate_decoded(registry, require_registry)
    }

    fn validate_decoded(
        self,
        registry: Option<&DatasetRegistry>,
        require_registry: bool,
    ) -> Result<Self, DataError> {
        let record = self;
        let cells = record
            .panel
            .dates
            .len()
            .checked_mul(record.panel.instruments.len())
            .ok_or_else(|| record_error("factor value panel shape overflow"))?;
        if record.panel.channel_count != 1
            || record.panel.dates.is_empty()
            || record.panel.instruments.is_empty()
            || record.panel.values.len() != cells
            || record.panel.missing.len() != cells
        {
            return Err(record_error(format!(
                "factor value panel must be non-empty, shape-valid and have one channel, got {}",
                record.panel.channel_count
            )));
        }
        let format_is_admitted = match (record.format_version, record.lag_sessions) {
            (2, 1) => record.stable_input_version.frequency_code == "1d",
            (3, 0) => record.stable_input_version.frequency_code == "1q",
            _ => false,
        };
        if !format_is_admitted || record.raw_factor_fingerprint.is_empty() {
            return Err(record_error(
                "FactorRun artifact requires format 2/lag 1 for \"1d\" panels or format 3/lag 0 \
                 for \"1q\" panels; recompute older records",
            ));
        }
        match (&record.stable_release_id, &record.stable_evaluation_id) {
            (None, None) => {}
            (Some(release), Some(evaluation))
                if alfars_contracts::domain_ids::expr::FactorReleaseId::parse(release.clone())
                    .is_ok()
                    && alfars_contracts::domain_ids::expr::FactorEvaluationId::parse(
                        evaluation.clone(),
                    )
                    .is_ok() => {}
            _ => {
                return Err(record_error(
                    "FactorRun stable release/evaluation binding is malformed",
                ));
            }
        }
        record.provenance.validate()?;
        if record.provenance.revision.entries.is_empty()
            || record
                .provenance
                .revision
                .entries
                .last()
                .map(|entry| entry.sequence)
                != u64::try_from(record.version_seq).ok()
        {
            return Err(record_error(
                "FactorRun revision chain must terminate at version_seq",
            ));
        }
        if let Some(registry) = registry {
            record
                .input_version
                .try_into_version_for_axes(&record.panel, registry)?;
        } else if require_registry {
            return Err(record_error(
                "panel.v1 factor artifact requires its DatasetRegistry",
            ));
        } else if record.input_version.fingerprint.is_empty()
            || record.input_version.inputs.is_empty()
            || record.input_version.calendar.source.is_empty()
        {
            return Err(record_error(
                "committed factor value has incomplete stable input lineage",
            ));
        }
        record.input_version.validate_code_history()?;
        record.stable_input_version.validate_code_history()?;
        if record.stable_input_version.security_code_history
            != record.input_version.security_code_history
            || record.stable_input_version.dates != record.panel.dates
            || record.stable_input_version.instruments != record.panel.instruments
            || record.stable_input_version.fingerprint != record.input_version.fingerprint
        {
            return Err(record_error(
                "factor stable panel version does not match panel.v1 artifact",
            ));
        }
        let expected_fingerprint = record.compute_deterministic_fingerprint()?;
        if expected_fingerprint != record.deterministic_fingerprint
            && record.compute_legacy_json_fingerprint()? != record.deterministic_fingerprint
        {
            return Err(record_error(
                "FactorRun lagged artifact fingerprint mismatch",
            ));
        }
        Ok(record)
    }

    pub(crate) fn validate_decoded_stage_cache(
        self,
        registry: &DatasetRegistry,
    ) -> Result<Self, DataError> {
        self.validate_decoded(Some(registry), true)
    }

    pub fn id(&self) -> u64 {
        self.id
    }

    pub fn market(&self) -> &str {
        &self.market
    }

    pub fn stable_release_id(&self) -> Option<&str> {
        self.stable_release_id.as_deref()
    }

    pub fn stable_evaluation_id(&self) -> Option<&str> {
        self.stable_evaluation_id.as_deref()
    }

    pub fn dates(&self) -> &[TradingDate] {
        &self.panel.dates
    }

    pub fn instruments(&self) -> &[InstrumentId] {
        &self.panel.instruments
    }

    pub fn values(&self) -> &[Option<f64>] {
        &self.panel.values
    }

    pub fn missing(&self) -> Vec<Option<String>> {
        self.panel
            .missing
            .iter()
            .map(|reason| reason.as_ref().map(|reason| format!("{reason:?}")))
            .collect()
    }

    pub fn version_seq(&self) -> usize {
        self.version_seq
    }

    pub fn revision_chain(&self) -> &FactorRevisionChainWire {
        &self.provenance.revision
    }

    pub fn quality_marks(&self) -> &[QualityMark] {
        &self.provenance.quality_marks
    }

    pub fn provenance(&self) -> &FactorValueProvenance {
        &self.provenance
    }

    pub fn direction(&self) -> &str {
        &self.direction
    }

    pub fn expression(&self) -> &str {
        &self.expression
    }

    pub fn normalization(&self) -> &str {
        &self.normalization
    }

    pub fn lag_sessions(&self) -> u8 {
        self.lag_sessions
    }

    pub fn frequency_code(&self) -> &str {
        self.stable_input_version.frequency_code.as_str()
    }

    pub fn raw_factor_fingerprint(&self) -> &str {
        &self.raw_factor_fingerprint
    }

    pub fn deterministic_fingerprint(&self) -> &str {
        &self.deterministic_fingerprint
    }

    pub fn panel(&self) -> &PanelWire {
        &self.panel
    }

    pub fn input_version(&self) -> &StablePanelVersion {
        &self.input_version
    }

    pub fn stable_input_version(&self) -> &FactorPanelLineage {
        &self.stable_input_version
    }

    pub fn datasets(&self) -> Vec<String> {
        let mut datasets: Vec<String> = self
            .input_version
            .inputs
            .iter()
            .map(|input| input.version.dataset.clone())
            .collect();
        datasets.sort();
        datasets.dedup();
        datasets
    }

    pub fn data_versions(&self) -> HashMap<String, String> {
        self.input_version
            .inputs
            .iter()
            .map(|input| {
                (
                    input.version.dataset.clone(),
                    input.version.fingerprint.clone(),
                )
            })
            .collect()
    }
}
