//! Deterministic `PanelVersion` fingerprinting, `Panel` assembly, and `PanelSpec` validation (L1).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use alfars_core::time::{DateRange, Frequency, Timestamp, TradingDate};

use crate::Sha256Hasher;
use crate::schema::canonical::catalog_frequency_label;
use crate::schema::master::PANEL_CALENDAR_RULE_SCHEMA;
use crate::schema::registry::DatasetRegistry;
use crate::schema::types::{
    AdjustmentAnchor, CalendarKind, CalendarVersion, DataError, DataVersion, DatasetHandle,
    FieldName, InstrumentId, MissingReason, Panel, PanelCalendarLineage, PanelCore, PanelInput,
    PanelInputLineage, PanelPriceBasis, PanelSpec, PanelVersion, PoolContract, PoolSnapshotVersion,
    Q1PanelAudit, QualityMark, ReferenceKind, Usage,
};

use super::types::{
    PANEL_LAYOUT, digest_hex, hash_len_prefixed, panel_error, raw_escape_hatch_physical_field,
    required_physical_input_fields,
};

const PANEL_VERSION_SCHEMA: &str = "panel-version.v1";

fn push_len_prefixed(bytes: &mut Vec<u8>, value: &[u8]) {
    bytes.extend_from_slice(&(value.len() as u64).to_be_bytes());
    bytes.extend_from_slice(value);
}

fn validate_data_version(
    version: &DataVersion,
    as_of: Timestamp,
    reference: &str,
) -> Result<(), DataError> {
    if version.dataset.0 == 0 || version.fingerprint.is_empty() {
        return Err(panel_error(format!(
            "{reference} must not use a placeholder DataVersion"
        )));
    }
    // cr-064 (as_of ruling, corrected 2026-08-18): the relaxation covers
    // the WHOLE pre-lake past, informational inputs included — a freshly
    // loaded historical lake is usable at any past as_of (content is
    // day-capped by the panel window; the publication instant is not
    // knowledge for reloaded history). Strictness is PROSPECTIVE: the
    // per-observed_at layer records revisions from the lake era on, and
    // as-of reads (E1) will resolve against it.
    let _ = (version.created_at, as_of);
    let dataset = version.dataset;
    let mut newer = version;
    while let Some(older) = newer.supersedes.as_deref() {
        if older.dataset != dataset {
            return Err(panel_error(format!(
                "{reference} predecessor crosses dataset {:?} -> {:?}",
                dataset, older.dataset
            )));
        }
        if older.dataset.0 == 0 || older.fingerprint.is_empty() {
            return Err(panel_error(format!(
                "{reference} predecessor must not be a placeholder"
            )));
        }
        if older.created_at > newer.created_at {
            return Err(panel_error(format!(
                "{reference} predecessor created_at increases toward history"
            )));
        }
        newer = older;
    }
    Ok(())
}

fn push_data_version(bytes: &mut Vec<u8>, dataset_name: &str, version: &DataVersion) {
    push_len_prefixed(bytes, dataset_name.as_bytes());
    bytes.extend_from_slice(&version.schema.major.to_be_bytes());
    bytes.extend_from_slice(&version.schema.minor.to_be_bytes());
    push_len_prefixed(bytes, version.fingerprint.as_bytes());
    bytes.extend_from_slice(&version.created_at.micros().to_be_bytes());
    let mut predecessors = Vec::new();
    let mut cursor = version.supersedes.as_deref();
    while let Some(predecessor) = cursor {
        predecessors.push(predecessor);
        cursor = predecessor.supersedes.as_deref();
    }
    bytes.extend_from_slice(&(predecessors.len() as u64).to_be_bytes());
    for predecessor in predecessors {
        bytes.extend_from_slice(&predecessor.schema.major.to_be_bytes());
        bytes.extend_from_slice(&predecessor.schema.minor.to_be_bytes());
        push_len_prefixed(bytes, predecessor.fingerprint.as_bytes());
        bytes.extend_from_slice(&predecessor.created_at.micros().to_be_bytes());
    }
}

fn hash_data_version(hasher: &mut Sha256Hasher, dataset_name: &str, version: &DataVersion) {
    let mut bytes = Vec::new();
    push_data_version(&mut bytes, dataset_name, version);
    hash_len_prefixed(hasher, &bytes);
}

fn lineage_sort_bytes(
    registry: &DatasetRegistry,
    lineage: &PanelInputLineage,
) -> Result<Vec<u8>, DataError> {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&lineage.instrument.as_u64().to_be_bytes());
    let dataset_name = registry.panel_metadata(&lineage.version.dataset)?.name;
    push_len_prefixed(&mut bytes, dataset_name.as_bytes());
    bytes.extend_from_slice(&(lineage.fields.len() as u64).to_be_bytes());
    for field in &lineage.fields {
        push_len_prefixed(&mut bytes, field.as_str().as_bytes());
    }
    push_data_version(&mut bytes, dataset_name, &lineage.version);
    Ok(bytes)
}

impl PanelInputLineage {
    pub fn new(instrument: InstrumentId, fields: Vec<FieldName>, version: DataVersion) -> Self {
        Self {
            instrument,
            fields,
            version,
        }
    }

    pub fn instrument(&self) -> InstrumentId {
        self.instrument
    }

    pub fn fields(&self) -> &[FieldName] {
        &self.fields
    }

    pub fn version(&self) -> &DataVersion {
        &self.version
    }
}

impl PanelVersion {
    // The version identity is validated atomically from its full semantic
    // bundle; setters would admit partial or fingerprint-inconsistent states.
    #[allow(
        clippy::too_many_arguments,
        reason = "public PanelVersion::try_new constructor mirrors explicit lineage contract fields"
    )]
    pub fn try_new(
        registry: &DatasetRegistry,
        fields: Vec<FieldName>,
        inputs: Vec<PanelInputLineage>,
        as_of: Timestamp,
        calendar: PanelCalendarLineage,
        universe: Option<PoolSnapshotVersion>,
        price_basis: PanelPriceBasis,
        core: &PanelCore,
    ) -> Result<Self, DataError> {
        if fields.len() != core.channel_count {
            return Err(panel_error(format!(
                "PanelVersion fields/channel mismatch: {} vs {}",
                fields.len(),
                core.channel_count
            )));
        }
        Self::try_new_for_axes(
            registry,
            fields,
            inputs,
            as_of,
            calendar,
            universe,
            price_basis,
            &core.dates,
            &core.instruments,
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "public PanelVersion::try_new_for_axes constructor mirrors explicit lineage axes"
    )]
    pub fn try_new_for_axes(
        registry: &DatasetRegistry,
        fields: Vec<FieldName>,
        inputs: Vec<PanelInputLineage>,
        as_of: Timestamp,
        calendar: PanelCalendarLineage,
        universe: Option<PoolSnapshotVersion>,
        price_basis: PanelPriceBasis,
        dates: &[TradingDate],
        instruments: &[InstrumentId],
    ) -> Result<Self, DataError> {
        Self::try_new_for_axes_with_code_history(
            registry,
            fields,
            inputs,
            as_of,
            calendar,
            universe,
            price_basis,
            dates,
            instruments,
            None,
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "public PanelVersion::try_new_for_axes_with_code_history preserves explicit code-history lineage"
    )]
    pub fn try_new_for_axes_with_code_history(
        registry: &DatasetRegistry,
        fields: Vec<FieldName>,
        mut inputs: Vec<PanelInputLineage>,
        as_of: Timestamp,
        calendar: PanelCalendarLineage,
        universe: Option<PoolSnapshotVersion>,
        price_basis: PanelPriceBasis,
        dates: &[TradingDate],
        instruments: &[InstrumentId],
        security_code_history: Option<
            crate::storage::sources::tushare::security_code_history::SecurityCodeHistorySnapshot,
        >,
    ) -> Result<Self, DataError> {
        if let Some(context) = &security_code_history {
            context.validate()?;
            if inputs.is_empty()
                || context.source_name() != calendar.source
                || context.run_cutoff_micros() != as_of.micros()
                || context.profiles().iter().any(|profile| {
                    instruments.contains(&crate::storage::sources::stable_instrument_id(
                        profile.previous_symbol(),
                    ))
                })
            {
                return Err(panel_error(
                    "PanelVersion code-history context/source/cutoff/axis mismatch",
                ));
            }
        }
        // Registry restrictions come from the assembled source owner. A digest
        // supplied by a caller is not an alternative source admission path.
        for dataset in
            inputs
                .iter()
                .map(|input| &input.version.dataset)
                .chain(universe.iter().filter_map(|version| match version {
                    PoolSnapshotVersion::Published(version) => Some(&version.dataset),
                    PoolSnapshotVersion::ExplicitContract { .. } => None,
                }))
        {
            if let Some(descriptor) = registry.find(dataset) {
                if registry
                    .research_only_sources()
                    .contains(&descriptor.source)
                    != security_code_history.is_some()
                {
                    return Err(panel_error(
                        "PanelVersion code-history context differs from source classification",
                    ));
                }
            } else if let Some(composite) = registry.composite(dataset) {
                if security_code_history.is_some() {
                    return Err(panel_error(
                        "PanelVersion code-history composite lineage is unsupported",
                    ));
                }
                for field in &composite.decl.fields {
                    let descriptor = registry.find(&field.from).ok_or_else(|| {
                        panel_error("PanelVersion composite physical input is absent")
                    })?;
                    if registry
                        .research_only_sources()
                        .contains(&descriptor.source)
                    {
                        return Err(panel_error(
                            "PanelVersion lacks restricted composite context",
                        ));
                    }
                }
            } else {
                return Err(panel_error("PanelVersion input dataset is absent"));
            }
        }
        if !dates.windows(2).all(|pair| pair[0] < pair[1])
            || !instruments.windows(2).all(|pair| pair[0] < pair[1])
        {
            return Err(panel_error(
                "PanelVersion axes must be strictly increasing and unique",
            ));
        }
        if !fields
            .windows(2)
            .all(|pair| pair[0].as_str() < pair[1].as_str())
        {
            return Err(panel_error(
                "PanelVersion fields must be strictly increasing and unique",
            ));
        }
        if inputs.is_empty() && !instruments.is_empty() {
            return Err(panel_error("PanelVersion requires at least one data input"));
        }
        if calendar.source.is_empty()
            || calendar.market != "CN"
            || calendar.kind != CalendarKind::Trading
            || calendar.rule_schema != PANEL_CALENDAR_RULE_SCHEMA
            || calendar.content_fingerprint.is_empty()
        {
            return Err(panel_error("PanelVersion calendar lineage is invalid"));
        }
        // cr-064 (B10 as_of fix): the calendar is a PRE-ANNOUNCED schedule
        // fact, not a revised market observation — it is day-capped, not
        // publication-gated: the research window end ≤ as_of trading day
        // (checked above) already keeps future days out of the panel, so a
        // calendar published after as_of leaks nothing (a 2026 trade_cal
        // saying 2011-01-07 was open is schedule knowledge, not information).
        // Informational inputs (prices, index membership, universes) keep
        // their full publication gates below. Declared edge: same-day
        // special-closure revisions ride the calendar content fingerprint
        // in lineage (auditable, accepted).

        let output_names: BTreeSet<&str> = fields.iter().map(FieldName::as_str).collect();
        let mut input_names = BTreeSet::new();
        let mut authorities = HashSet::new();
        let mut dataset_fingerprints: HashMap<DatasetHandle, String> = HashMap::new();
        // CR-201: the version identity carries the panel frequency, derived
        // from the input datasets (one panel = one frequency; D1 when there
        // are no inputs). Mixed-frequency lineage is rejected rather than
        // silently labelled by the first input.
        let mut frequency: Option<Frequency> = None;
        for (index, input) in inputs.iter().enumerate() {
            if input.fields.is_empty()
                || !input
                    .fields
                    .windows(2)
                    .all(|pair| pair[0].as_str() < pair[1].as_str())
            {
                return Err(panel_error(format!(
                    "PanelInputLineage {index} fields must be non-empty, strictly increasing and unique"
                )));
            }
            if !instruments.is_empty() && instruments.binary_search(&input.instrument).is_err() {
                return Err(panel_error(format!(
                    "PanelInputLineage instrument {:?} is not on the Panel axis",
                    input.instrument
                )));
            }
            validate_data_version(&input.version, as_of, &format!("Panel input {index}"))?;
            let metadata = registry.panel_metadata(&input.version.dataset)?;
            match frequency {
                None => frequency = Some(metadata.frequency),
                Some(existing) if existing != metadata.frequency => {
                    return Err(panel_error(
                        "PanelVersion inputs mix frequencies; one panel has one frequency",
                    ));
                }
                Some(_) => {}
            }
            if let Some(existing) = dataset_fingerprints
                .insert(input.version.dataset, input.version.fingerprint.clone())
                && existing != input.version.fingerprint
            {
                return Err(panel_error(format!(
                    "dataset {:?} contributed multiple fingerprints to one PanelVersion",
                    input.version.dataset
                )));
            }
            for field in &input.fields {
                input_names.insert(field.as_str());
                if !authorities.insert((input.instrument, field.clone())) {
                    return Err(panel_error(format!(
                        "duplicate Panel lineage authority for instrument {:?}, field {:?}",
                        input.instrument,
                        field.as_str()
                    )));
                }
            }
        }
        if !matches!(
            price_basis,
            PanelPriceBasis::BackwardAdjusted {
                anchor: AdjustmentAnchor::Cumulative,
            }
        ) {
            for field in &fields {
                if raw_escape_hatch_physical_field(field.as_str()).is_some() {
                    return Err(panel_error(format!(
                        "nominal escape-hatch field {:?} requires BackwardAdjusted(Cumulative) price basis",
                        field.as_str()
                    )));
                }
            }
        }
        let expected_physical = required_physical_input_fields(&fields, price_basis);
        let expected_physical_names: BTreeSet<&str> =
            expected_physical.iter().map(FieldName::as_str).collect();
        for instrument in instruments {
            for field in &expected_physical {
                if !authorities.contains(&(*instrument, field.clone())) {
                    return Err(panel_error(format!(
                        "Panel required physical field {:?} has no lineage for instrument {:?}",
                        field.as_str(),
                        instrument
                    )));
                }
            }
        }
        match price_basis {
            _ if instruments.is_empty() => {}
            PanelPriceBasis::Raw if input_names != output_names => {
                return Err(panel_error(
                    "Raw Panel output fields must equal the input lineage field union",
                ));
            }
            PanelPriceBasis::BackwardAdjusted {
                anchor: AdjustmentAnchor::FirstValid,
            } => {
                let mut expected = output_names.clone();
                expected.insert("adj_factor");
                if input_names != expected || output_names.contains("adj_factor") {
                    return Err(panel_error(
                        "BackwardAdjusted Panel inputs must equal output fields plus adj_factor",
                    ));
                }
                for instrument in instruments {
                    if !authorities.contains(&(*instrument, FieldName::new("adj_factor"))) {
                        return Err(panel_error(format!(
                            "BackwardAdjusted Panel has no adj_factor lineage for instrument {:?}",
                            instrument
                        )));
                    }
                }
            }
            PanelPriceBasis::BackwardAdjusted {
                anchor: AdjustmentAnchor::Cumulative,
            } if input_names != expected_physical_names => {
                return Err(panel_error(
                    "Cumulative BackwardAdjusted Panel inputs must equal required physical fields",
                ));
            }
            _ => {}
        }
        let mut keyed_inputs = inputs
            .drain(..)
            .map(|input| lineage_sort_bytes(registry, &input).map(|key| (key, input)))
            .collect::<Result<Vec<_>, _>>()?;
        keyed_inputs.sort_by(|left, right| left.0.cmp(&right.0));
        inputs = keyed_inputs.into_iter().map(|(_, input)| input).collect();

        match &universe {
            Some(PoolSnapshotVersion::Published(version)) => {
                validate_data_version(version, as_of, "published pool snapshot")?;
                registry.panel_metadata(&version.dataset)?;
            }
            Some(PoolSnapshotVersion::ExplicitContract { fingerprint })
                if fingerprint.is_empty() =>
            {
                return Err(panel_error(
                    "explicit pool contract fingerprint must be non-empty",
                ));
            }
            _ => {}
        }

        let mut hasher = Sha256Hasher::new();
        hash_len_prefixed(&mut hasher, PANEL_VERSION_SCHEMA.as_bytes());
        hash_len_prefixed(&mut hasher, PANEL_LAYOUT.as_bytes());
        // CR-201: the Q1-only suffix commits the panel frequency and the v1
        // visibility/restatement policies. The guard is the frequency value
        // itself, so every D1 PanelVersion keeps the exact pre-CR-201 byte
        // stream (and fingerprint).
        let frequency = frequency.unwrap_or(Frequency::D1);
        if frequency != Frequency::D1 {
            hash_len_prefixed(&mut hasher, b"panel-frequency.v1");
            hash_len_prefixed(&mut hasher, catalog_frequency_label(frequency).as_bytes());
            hash_len_prefixed(&mut hasher, b"visible_row_only_v1");
            hash_len_prefixed(&mut hasher, b"latest_visible_v1");
        }
        hasher.update(as_of.micros().to_be_bytes());
        hash_len_prefixed(&mut hasher, calendar.source.as_bytes());
        hash_len_prefixed(&mut hasher, calendar.market.as_bytes());
        hasher.update([match calendar.kind {
            CalendarKind::Trading => 0,
            CalendarKind::Publication => 1,
            CalendarKind::ConnectChannel => 2,
        }]);
        hasher.update([match calendar.version {
            CalendarVersion::Forecast => 0,
            CalendarVersion::Official => 1,
        }]);
        hasher.update(calendar.published_at.micros().to_be_bytes());
        hash_len_prefixed(&mut hasher, calendar.rule_schema.as_bytes());
        hash_len_prefixed(&mut hasher, calendar.content_fingerprint.as_bytes());
        match price_basis {
            PanelPriceBasis::Raw => hasher.update([0]),
            PanelPriceBasis::BackwardAdjusted {
                anchor: AdjustmentAnchor::FirstValid,
            } => hasher.update([1, 0]),
            PanelPriceBasis::BackwardAdjusted {
                anchor: AdjustmentAnchor::Cumulative,
            } => hasher.update([1, 1]),
        }
        hasher.update((fields.len() as u64).to_be_bytes());
        for field in &fields {
            hash_len_prefixed(&mut hasher, field.as_str().as_bytes());
        }
        hasher.update((dates.len() as u64).to_be_bytes());
        for date in dates {
            hasher.update(date.days().to_be_bytes());
        }
        hasher.update((instruments.len() as u64).to_be_bytes());
        for instrument in instruments {
            hasher.update(instrument.as_u64().to_be_bytes());
        }
        hasher.update((inputs.len() as u64).to_be_bytes());
        for input in &inputs {
            hasher.update(input.instrument.as_u64().to_be_bytes());
            hasher.update((input.fields.len() as u64).to_be_bytes());
            for field in &input.fields {
                hash_len_prefixed(&mut hasher, field.as_str().as_bytes());
            }
            let dataset_name = registry.panel_metadata(&input.version.dataset)?.name;
            hash_data_version(&mut hasher, dataset_name, &input.version);
        }
        match &universe {
            None => hasher.update([0]),
            Some(PoolSnapshotVersion::Published(version)) => {
                hasher.update([1]);
                let dataset_name = registry.panel_metadata(&version.dataset)?.name;
                hash_data_version(&mut hasher, dataset_name, version);
            }
            Some(PoolSnapshotVersion::ExplicitContract { fingerprint }) => {
                hasher.update([2]);
                hash_len_prefixed(&mut hasher, fingerprint.as_bytes());
            }
        }
        crate::storage::sources::tushare::security_code_history::hash_context(
            &mut hasher,
            "panel-version-code-history.v1",
            security_code_history.as_ref(),
        )?;
        let fingerprint = digest_hex(hasher);
        Ok(Self {
            fields,
            inputs,
            as_of,
            calendar,
            universe,
            price_basis,
            frequency,
            q1: None,
            security_code_history,
            fingerprint,
        })
    }

    pub fn fields(&self) -> &[FieldName] {
        &self.fields
    }

    pub fn inputs(&self) -> &[PanelInputLineage] {
        &self.inputs
    }

    pub fn as_of(&self) -> Timestamp {
        self.as_of
    }

    pub fn calendar(&self) -> &PanelCalendarLineage {
        &self.calendar
    }

    pub fn universe(&self) -> Option<&PoolSnapshotVersion> {
        self.universe.as_ref()
    }

    pub fn price_basis(&self) -> PanelPriceBasis {
        self.price_basis
    }

    /// CR-201: the frequency this version was derived from (D1 for every
    /// pre-CR-201 constructor path; Q1 only through a Q1 panel assembly).
    pub fn frequency(&self) -> Frequency {
        self.frequency
    }

    /// CR-201 Q1: the cutoff-time PIT audit, `None` for D1 panels.
    pub fn q1_audit(&self) -> Option<&Q1PanelAudit> {
        self.q1.as_ref()
    }

    /// CR-201 Q1: attach the audit after the (audit-independent) fingerprint
    /// is fixed. Only a Q1 version may carry it, and the audit's source
    /// version must be one of this version's input lineages — a mismatched
    /// audit would mislabel the projection's provenance.
    pub fn set_q1_audit(&mut self, audit: Q1PanelAudit) -> Result<(), DataError> {
        if self.frequency != Frequency::Q1 {
            return Err(panel_error("a Q1 panel audit requires a Q1 PanelVersion"));
        }
        if audit.visibility_policy.is_empty()
            || audit.restatement_policy.is_empty()
            || audit.source_version.fingerprint.is_empty()
            || audit.source_version.dataset.0 == 0
        {
            return Err(panel_error("Q1 panel audit is incomplete"));
        }
        if !self.inputs.iter().any(|input| {
            input.version.dataset == audit.source_version.dataset
                && input.version.fingerprint == audit.source_version.fingerprint
        }) {
            return Err(panel_error(
                "Q1 panel audit source version is not an input lineage",
            ));
        }
        self.q1 = Some(audit);
        Ok(())
    }

    pub fn fingerprint(&self) -> &str {
        &self.fingerprint
    }

    pub fn security_code_history(
        &self,
    ) -> Option<&crate::storage::sources::tushare::security_code_history::SecurityCodeHistorySnapshot>
    {
        self.security_code_history.as_ref()
    }

    /// Project a shared cohort `PanelVersion` down to the exact `fields` and
    /// physical input lineages required by a single expression so single-factor
    /// `eval` and batched `eval_many` produce identical `PanelVersion`s and
    /// `FactorValueRecord::deterministic_fingerprint`s (F2 cohort invariance).
    pub fn project_for_fields(
        &self,
        requested_fields: &[FieldName],
        dates: &[TradingDate],
        instruments: &[InstrumentId],
        registry: &DatasetRegistry,
    ) -> Result<Self, DataError> {
        let mut norm_fields: Vec<FieldName> = requested_fields
            .iter()
            .map(|f| {
                let (_, name) = alfars_core::ids::split_field(f.as_str());
                FieldName::new(name)
            })
            .collect();
        norm_fields.sort_by(|a, b| a.as_str().cmp(b.as_str()));
        norm_fields.dedup_by(|a, b| a.as_str() == b.as_str());

        let expected_physical: BTreeSet<String> =
            required_physical_input_fields(&norm_fields, self.price_basis)
                .into_iter()
                .map(|f| f.as_str().to_string())
                .collect();

        let mut projected_inputs: Vec<PanelInputLineage> = Vec::with_capacity(self.inputs.len());
        for input in &self.inputs {
            let kept: Vec<FieldName> = input
                .fields
                .iter()
                .filter(|f| expected_physical.contains(f.as_str()))
                .cloned()
                .collect();
            if !kept.is_empty() {
                projected_inputs.push(PanelInputLineage {
                    instrument: input.instrument,
                    fields: kept,
                    version: input.version.clone(),
                });
            }
        }
        let mut projected = Self::try_new_for_axes_with_code_history(
            registry,
            norm_fields,
            projected_inputs,
            self.as_of,
            self.calendar.clone(),
            self.universe.clone(),
            self.price_basis,
            dates,
            instruments,
            self.security_code_history.clone(),
        )?;
        if let Some(q1) = self.q1.clone() {
            projected.set_q1_audit(q1)?;
        }
        Ok(projected)
    }
}

impl Panel {
    pub fn try_new(
        core: PanelCore,
        marks: Vec<QualityMark>,
        version: PanelVersion,
    ) -> Result<Self, DataError> {
        if version.fields.len() != core.channel_count {
            return Err(panel_error(format!(
                "Panel fields/channel mismatch: {} vs {}",
                version.fields.len(),
                core.channel_count
            )));
        }
        Ok(Self {
            core,
            marks,
            version,
        })
    }

    /// Construct an in-memory ephemeral `Panel` directly from sorted fields and a
    /// validated `PanelCore`, bypassing temporary Parquet/Pool round-trips for
    /// declarative `ForeignAsset` evaluation.
    pub fn try_new_ephemeral(
        core: PanelCore,
        fields: Vec<FieldName>,
        market: &str,
        price_basis: PanelPriceBasis,
    ) -> Result<Self, DataError> {
        if fields.len() != core.channel_count {
            return Err(panel_error(format!(
                "ephemeral Panel fields/channel mismatch: {} vs {}",
                fields.len(),
                core.channel_count
            )));
        }
        for pair in fields.windows(2) {
            if pair[0].as_str() >= pair[1].as_str() {
                return Err(panel_error(
                    "ephemeral Panel fields must be strictly increasing and unique",
                ));
            }
        }
        let mut hasher = Sha256Hasher::new();
        hash_len_prefixed(&mut hasher, b"ephemeral-panel.v1");
        hash_len_prefixed(&mut hasher, market.as_bytes());
        hasher.update((fields.len() as u64).to_be_bytes());
        for f in &fields {
            hash_len_prefixed(&mut hasher, f.as_str().as_bytes());
        }
        hasher.update((core.dates.len() as u64).to_be_bytes());
        for d in &core.dates {
            hasher.update(d.days().to_be_bytes());
        }
        hasher.update((core.instruments.len() as u64).to_be_bytes());
        for inst in &core.instruments {
            hasher.update(inst.as_u64().to_be_bytes());
        }
        let fingerprint = digest_hex(hasher);
        let as_of = core
            .dates
            .last()
            .map(|d| Timestamp::from_micros(d.days().saturating_mul(86_400_000_000)))
            .unwrap_or_else(|| Timestamp::from_micros(0));
        let calendar = PanelCalendarLineage {
            source: "ephemeral".to_string(),
            market: market.to_string(),
            kind: CalendarKind::Trading,
            version: CalendarVersion::Official,
            published_at: as_of,
            rule_schema: "ephemeral.v1".to_string(),
            content_fingerprint: fingerprint.clone(),
        };
        let version = PanelVersion {
            fields,
            inputs: Vec::new(),
            as_of,
            calendar,
            universe: None,
            price_basis,
            frequency: Frequency::D1,
            q1: None,
            security_code_history: None,
            fingerprint,
        };
        Ok(Self {
            core,
            marks: Vec::new(),
            version,
        })
    }

    pub fn fields(&self) -> &[FieldName] {
        &self.version.fields
    }

    pub fn field_values(&self, field: &FieldName) -> Result<&[f64], DataError> {
        let channel = self.field_channel(field)?;
        self.core.channel_values(channel)
    }

    pub fn field_missing(&self, field: &FieldName) -> Result<&[Option<MissingReason>], DataError> {
        let channel = self.field_channel(field)?;
        self.core.channel_missing(channel)
    }

    /// Resolve a 52-bit category hash emitted during L1 data ingestion back to
    /// its canonical UTF-8 label, if present in the L1 label table.
    pub fn lookup_category_label(&self, hash: i64) -> Option<Arc<str>> {
        crate::storage::sources::lookup_category_label(hash)
    }

    /// Resolve a panel `InstrumentId` back to its canonical symbol string, if known.
    pub fn lookup_instrument_symbol(&self, id: InstrumentId) -> Option<Arc<str>> {
        crate::storage::sources::lookup_instrument_symbol(id)
    }

    /// cr-068 (E-1/I-50): overlay the factor panel's participation mask onto
    /// this market panel. Every cell carrying `NotInUniverse` in `mask` (one
    /// dates×instruments row-major plane, the same materialization the
    /// FactorRun injection produces) becomes a `NotInUniverse` cell — NaN
    /// value — on EVERY channel; all other cells stay untouched. Applied
    /// after panel assembly by the MatrixScreen scheduler; a universe=None
    /// FactorRun ships no mask and no overlay happens (byte-identical).
    pub fn overlay_participation_mask(
        &mut self,
        mask: &[Option<MissingReason>],
    ) -> Result<(), DataError> {
        let cells = self.core.dates.len() * self.core.instruments.len();
        if mask.len() != cells {
            return Err(panel_error(format!(
                "participation mask plane length mismatch: expected {cells}, got {}",
                mask.len()
            )));
        }
        for (cell, reason) in mask.iter().enumerate() {
            if !matches!(reason, Some(MissingReason::NotInUniverse)) {
                continue;
            }
            for channel in 0..self.core.channel_count {
                let offset = channel * cells + cell;
                self.core.values[offset] = f64::NAN;
                self.core.missing[offset] = Some(MissingReason::NotInUniverse);
            }
        }
        Ok(())
    }

    /// Insert one or more derived in-memory channels (such as resolved inline
    /// `UniverseSpec` boolean masks) into this `Panel`, preserving strictly
    /// sorted `version.fields` order and updating `version.fingerprint`.
    pub fn insert_derived_channels(
        &mut self,
        mut channels: Vec<(FieldName, Vec<f64>)>,
    ) -> Result<(), DataError> {
        if channels.is_empty() {
            return Ok(());
        }
        let cells = self.core.dates.len() * self.core.instruments.len();
        channels.sort_by(|a, b| a.0.as_str().cmp(b.0.as_str()));
        for pair in channels.windows(2) {
            if let [a, b] = pair
                && a.0.as_str() == b.0.as_str()
            {
                return Err(panel_error(format!(
                    "duplicate derived channel {:?}",
                    a.0.as_str()
                )));
            }
        }
        for (field, vals) in &channels {
            if vals.len() != cells {
                return Err(panel_error(format!(
                    "derived channel {:?} length {} != panel cells {}",
                    field.as_str(),
                    vals.len(),
                    cells
                )));
            }
            if self
                .version
                .fields
                .binary_search_by(|existing| existing.as_str().cmp(field.as_str()))
                .is_ok()
            {
                return Err(panel_error(format!(
                    "derived channel {:?} collides with an existing Panel field",
                    field.as_str()
                )));
            }
        }

        let old_count = self.core.channel_count;
        let new_count = old_count + channels.len();
        let mut merged_fields: Vec<FieldName> = Vec::with_capacity(new_count);
        let mut merged_values: Vec<f64> = Vec::with_capacity(new_count * cells);
        let mut merged_missing: Vec<Option<MissingReason>> = Vec::with_capacity(new_count * cells);

        let mut i = 0usize;
        let mut j = 0usize;
        while i < old_count || j < channels.len() {
            match (self.version.fields.get(i), channels.get(j)) {
                (Some(old_f), Some((new_f, _))) if old_f.as_str() < new_f.as_str() => {
                    let start = i * cells;
                    let end = start + cells;
                    let val_slice = self
                        .core
                        .values
                        .get(start..end)
                        .ok_or_else(|| panel_error("panel channel values out of bounds"))?;
                    let miss_slice = self
                        .core
                        .missing
                        .get(start..end)
                        .ok_or_else(|| panel_error("panel channel missing out of bounds"))?;
                    merged_fields.push(old_f.clone());
                    merged_values.extend_from_slice(val_slice);
                    merged_missing.extend_from_slice(miss_slice);
                    i += 1;
                }
                (Some(old_f), None) => {
                    let start = i * cells;
                    let end = start + cells;
                    let val_slice = self
                        .core
                        .values
                        .get(start..end)
                        .ok_or_else(|| panel_error("panel channel values out of bounds"))?;
                    let miss_slice = self
                        .core
                        .missing
                        .get(start..end)
                        .ok_or_else(|| panel_error("panel channel missing out of bounds"))?;
                    merged_fields.push(old_f.clone());
                    merged_values.extend_from_slice(val_slice);
                    merged_missing.extend_from_slice(miss_slice);
                    i += 1;
                }
                (_, Some((field, vals))) => {
                    merged_fields.push(field.clone());
                    merged_values.extend_from_slice(vals);
                    merged_missing.extend(vals.iter().map(|v| {
                        if v.is_nan() {
                            Some(MissingReason::Missing)
                        } else {
                            None
                        }
                    }));
                    j += 1;
                }
                (None, None) => break,
            }
        }

        let mut hasher = Sha256Hasher::new();
        hash_len_prefixed(&mut hasher, b"panel-derived-channels.v1");
        hash_len_prefixed(&mut hasher, self.version.fingerprint.as_bytes());
        hasher.update((channels.len() as u64).to_be_bytes());
        for (field, vals) in &channels {
            hash_len_prefixed(&mut hasher, field.as_str().as_bytes());
            for &v in vals {
                let bits = if v.is_nan() {
                    f64::NAN.to_bits()
                } else if v == 0.0 {
                    0.0_f64.to_bits()
                } else {
                    v.to_bits()
                };
                hasher.update(bits.to_le_bytes());
            }
        }

        self.core.channel_count = new_count;
        self.core.values = merged_values;
        self.core.missing = merged_missing;
        self.version.fields = merged_fields;
        self.version.fingerprint = digest_hex(hasher);
        Ok(())
    }

    pub fn dates(&self) -> &[TradingDate] {
        self.core.dates()
    }

    pub fn instruments(&self) -> &[InstrumentId] {
        self.core.instruments()
    }

    pub fn marks(&self) -> &[QualityMark] {
        &self.marks
    }

    pub fn core(&self) -> &PanelCore {
        &self.core
    }

    pub fn version(&self) -> &PanelVersion {
        &self.version
    }

    fn field_channel(&self, field: &FieldName) -> Result<usize, DataError> {
        self.version
            .fields
            .binary_search_by(|candidate| candidate.as_str().cmp(field.as_str()))
            .map_err(|_| DataError::UnknownReference {
                kind: ReferenceKind::Field,
                key: field.as_str().to_string(),
            })
    }
}

impl PanelInput {
    pub fn new(dataset: DatasetHandle, instrument: InstrumentId, fields: Vec<FieldName>) -> Self {
        Self {
            dataset,
            instrument,
            fields,
        }
    }

    pub fn dataset(&self) -> DatasetHandle {
        self.dataset
    }

    pub fn instrument(&self) -> InstrumentId {
        self.instrument
    }

    pub fn fields(&self) -> &[FieldName] {
        &self.fields
    }
}

impl PanelSpec {
    // PanelSpec is an immutable, validated query contract. Keeping the full
    // request at one boundary prevents partially validated specs.
    #[allow(
        clippy::too_many_arguments,
        reason = "public PanelSpec::try_new validates all orthogonal panel specification fields together"
    )]
    pub fn try_new(
        registry: &DatasetRegistry,
        symbol_ids: &BTreeMap<u64, String>,
        market: String,
        mut inputs: Vec<PanelInput>,
        mut output_fields: Vec<FieldName>,
        window: DateRange,
        as_of: Timestamp,
        frequency: Frequency,
        universe: Option<PoolContract>,
        usage: Usage,
        price_basis: PanelPriceBasis,
    ) -> Result<Self, DataError> {
        if market != "CN" {
            return Err(panel_error(format!(
                "PanelSpec market must be \"CN\"; {:?} is not an alias",
                market
            )));
        }
        match frequency {
            Frequency::D1 => {}
            // CR-201 §3.2: the Q1 panel is a research PIT projection with a
            // raw-stock-field contract only. Execution and adjusted-price
            // consumers stay D1; admitting them here would silently hand a
            // report-period axis to a daily-shaped consumer.
            Frequency::Q1 if usage == Usage::Research && price_basis == PanelPriceBasis::Raw => {}
            Frequency::Q1 => {
                return Err(panel_error("Q1 panel is research/raw only"));
            }
            other => {
                return Err(DataError::UnsupportedFrequency {
                    reference: format!("{other:?}"),
                });
            }
        }
        if inputs.is_empty() {
            return Err(panel_error("PanelSpec requires at least one input"));
        }
        if output_fields.is_empty() {
            return Err(panel_error("PanelSpec requires output fields"));
        }
        output_fields.sort_by(|left, right| left.as_str().cmp(right.as_str()));
        if !output_fields
            .windows(2)
            .all(|pair| pair[0].as_str() < pair[1].as_str())
        {
            return Err(panel_error(
                "PanelSpec output fields must be unique canonical names",
            ));
        }
        if usage == Usage::Execution && price_basis != PanelPriceBasis::Raw {
            return Err(panel_error(
                "Execution PanelSpec only accepts raw price basis",
            ));
        }
        let label = catalog_frequency_label(frequency);
        for field in &output_fields {
            if field.as_str().contains(':') {
                return Err(panel_error(format!(
                    "PanelSpec output field {:?} must be an unprefixed canonical name",
                    field.as_str()
                )));
            }
            if registry.catalog().lookup(label, field.as_str()).is_none() {
                return Err(DataError::UnknownReference {
                    kind: ReferenceKind::Field,
                    key: format!("{label}:{} (canonical catalog miss)", field.as_str()),
                });
            }
            if raw_escape_hatch_physical_field(field.as_str()).is_some()
                && !matches!(
                    price_basis,
                    PanelPriceBasis::BackwardAdjusted {
                        anchor: AdjustmentAnchor::Cumulative,
                    }
                )
            {
                return Err(panel_error(format!(
                    "nominal escape-hatch field {:?} requires BackwardAdjusted(Cumulative) price basis",
                    field.as_str()
                )));
            }
        }
        if matches!(
            price_basis,
            PanelPriceBasis::BackwardAdjusted {
                anchor: AdjustmentAnchor::FirstValid
            }
        ) {
            for field in &output_fields {
                if matches!(field.as_str(), "open" | "high" | "low" | "prev_close") {
                    return Err(panel_error(format!(
                        "BackwardAdjusted Panel does not support output field {:?}",
                        field.as_str()
                    )));
                }
                if field.as_str() == "adj_factor" {
                    return Err(panel_error(
                        "adj_factor is an internal BackwardAdjusted dependency, not an output field",
                    ));
                }
            }
        }
        let mut authorities: HashSet<(InstrumentId, FieldName)> = HashSet::new();
        let mut input_fields: BTreeMap<InstrumentId, BTreeSet<String>> = BTreeMap::new();
        for input in &mut inputs {
            if input.fields.is_empty() {
                return Err(panel_error(format!(
                    "PanelInput for {:?} has no fields",
                    input.dataset
                )));
            }
            let metadata = registry.panel_metadata(&input.dataset)?;
            if metadata.market != market {
                return Err(panel_error(format!(
                    "dataset {:?} market {:?} does not match PanelSpec market {:?}",
                    input.dataset, metadata.market, market
                )));
            }
            if metadata.frequency != frequency {
                return Err(panel_error(format!(
                    "dataset {:?} frequency {:?} does not match PanelSpec frequency {:?}",
                    input.dataset, metadata.frequency, frequency
                )));
            }
            // cr-064: the panel axis instrument must belong to the declared
            // symbol supply (stable ids); dataset-level binding is retired.
            if !symbol_ids.contains_key(&input.instrument.as_u64()) {
                return Err(DataError::UnknownReference {
                    kind: ReferenceKind::Instrument,
                    key: format!("{:?}", input.instrument),
                });
            }

            let mut seen_fields: HashSet<&str> = HashSet::new();
            for field in &input.fields {
                if field.as_str().contains(':') {
                    return Err(panel_error(format!(
                        "PanelInput field {:?} must be an unprefixed canonical name",
                        field.as_str()
                    )));
                }
                if !seen_fields.insert(field.as_str()) {
                    return Err(panel_error(format!(
                        "PanelInput dataset {:?} repeats field {:?}",
                        input.dataset,
                        field.as_str()
                    )));
                }
                let contract_spec = metadata
                    .contract
                    .fields
                    .iter()
                    .find(|spec| spec.name == *field)
                    .ok_or_else(|| DataError::UnknownReference {
                        kind: ReferenceKind::Field,
                        key: format!("{} on {:?}", field.as_str(), input.dataset),
                    })?;
                let canonical = registry
                    .catalog()
                    .lookup(label, field.as_str())
                    .ok_or_else(|| DataError::UnknownReference {
                        kind: ReferenceKind::Field,
                        key: format!("{label}:{} (canonical catalog miss)", field.as_str()),
                    })?;
                if contract_spec.dtype != canonical.dtype
                    || contract_spec.unit != canonical.unit
                    || contract_spec.range != canonical.range
                {
                    return Err(panel_error(format!(
                        "dataset {:?} field {:?} differs from the canonical catalog",
                        input.dataset,
                        field.as_str()
                    )));
                }
                if !authorities.insert((input.instrument, field.clone())) {
                    return Err(panel_error(format!(
                        "duplicate Panel authority for instrument {:?}, field {:?}",
                        input.instrument,
                        field.as_str()
                    )));
                }
                input_fields
                    .entry(input.instrument)
                    .or_default()
                    .insert(field.as_str().to_string());
            }
            input
                .fields
                .sort_by(|left, right| left.as_str().cmp(right.as_str()));
        }
        let expected: BTreeSet<String> =
            required_physical_input_fields(&output_fields, price_basis)
                .into_iter()
                .map(|field| field.as_str().to_string())
                .collect();
        for (instrument, actual) in &input_fields {
            if actual != &expected {
                return Err(panel_error(format!(
                    "PanelSpec input fields for instrument {:?} must equal {:?}, got {:?}",
                    instrument, expected, actual
                )));
            }
        }
        let mut keyed_inputs: Vec<((u64, String), PanelInput)> = Vec::with_capacity(inputs.len());
        for input in inputs {
            let name = registry.panel_metadata(&input.dataset)?.name.to_string();
            keyed_inputs.push(((input.instrument.as_u64(), name), input));
        }
        keyed_inputs.sort_by(|left, right| left.0.cmp(&right.0));
        let inputs: Vec<PanelInput> = keyed_inputs.into_iter().map(|(_, input)| input).collect();
        Ok(Self {
            market,
            inputs,
            output_fields,
            window,
            as_of,
            frequency,
            universe,
            usage,
            price_basis,
        })
    }
}
