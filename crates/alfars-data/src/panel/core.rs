use crate::Sha256Hasher;
use crate::schema::canonical::catalog_frequency_label;
pub use crate::schema::master::{PANEL_CALENDAR_RULE_SCHEMA, cn_equity_sessions};
use crate::schema::registry::DatasetRegistry;
use crate::schema::types::*;
use alfars_core::time::{
    CalendarSemantics, CalendarSet, DateRange, Frequency, Timestamp, TradingDate,
};
use serde::Serialize;
use serde::ser::{SerializeSeq, Serializer};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::io::{self, Write};
use std::sync::Arc;

pub const PANEL_LAYOUT: &str = "channel_date_instrument_c";
pub const PANEL_WIRE_SCHEMA: &str = "panel.v1";
pub const PANEL_WIRE_MAX_SCALAR_WRITE_BYTES: usize = 64;
const PANEL_VERSION_SCHEMA: &str = "panel-version.v1";
const PANEL_CALENDAR_CONTENT_SCHEMA: &str = "tushare_trade_cal_projection.v1";

fn panel_error(reason: impl Into<String>) -> DataError {
    DataError::Internal {
        reason: reason.into(),
    }
}

/// CR-202: Underlying physical raw column name for an explicit `raw_*`
/// nominal escape-hatch field, or `None` for ordinary canonical fields.
pub fn raw_escape_hatch_physical_field(field: &str) -> Option<&'static str> {
    match field {
        "raw_open" => Some("open"),
        "raw_high" => Some("high"),
        "raw_low" => Some("low"),
        "raw_close" => Some("close"),
        "raw_prev_close" => Some("prev_close"),
        "raw_vwap" => Some("vwap"),
        "raw_volume" => Some("volume"),
        _ => None,
    }
}

/// CR-202 (Q1=A): Price fields scaled by `* adj_factor(t)` under
/// `PanelPriceBasis::BackwardAdjusted { anchor: AdjustmentAnchor::Cumulative }`.
pub fn is_cumulative_adjusted_price_field(field: &str) -> bool {
    matches!(
        field,
        "open" | "high" | "low" | "close" | "prev_close" | "vwap"
    )
}

/// CR-202 (Q2=A): Volume field scaled by `/ adj_factor(t)` under
/// `PanelPriceBasis::BackwardAdjusted { anchor: AdjustmentAnchor::Cumulative }`.
pub fn is_cumulative_adjusted_volume_field(field: &str) -> bool {
    field == "volume"
}

pub fn is_cumulative_adjusted_field(field: &str) -> bool {
    is_cumulative_adjusted_price_field(field) || is_cumulative_adjusted_volume_field(field)
}

/// CR-202: Physical input column union required to materialize `output_fields`
/// under `price_basis`.
pub fn required_physical_input_fields(
    output_fields: &[FieldName],
    price_basis: PanelPriceBasis,
) -> Vec<FieldName> {
    let mut needed: BTreeSet<String> = BTreeSet::new();
    match price_basis {
        PanelPriceBasis::Raw => {
            for field in output_fields {
                needed.insert(field.as_str().to_string());
            }
        }
        PanelPriceBasis::BackwardAdjusted {
            anchor: AdjustmentAnchor::FirstValid,
        } => {
            for field in output_fields {
                needed.insert(field.as_str().to_string());
            }
            needed.insert("adj_factor".to_string());
        }
        PanelPriceBasis::BackwardAdjusted {
            anchor: AdjustmentAnchor::Cumulative,
        } => {
            let mut needs_adj = false;
            for field in output_fields {
                if let Some(physical) = raw_escape_hatch_physical_field(field.as_str()) {
                    needed.insert(physical.to_string());
                } else {
                    if is_cumulative_adjusted_field(field.as_str()) {
                        needs_adj = true;
                    }
                    needed.insert(field.as_str().to_string());
                }
            }
            if needs_adj {
                needed.insert("adj_factor".to_string());
            }
        }
    }
    needed.into_iter().map(FieldName::new).collect()
}

fn strictly_increasing<T: PartialOrd>(axis: &[T]) -> bool {
    axis.windows(2).all(|pair| pair[0] < pair[1])
}

fn digest_hex(hasher: Sha256Hasher) -> String {
    hasher.finalize_hex()
}

fn calendar_content_fingerprint(days: &[CalendarDay]) -> Result<String, DataError> {
    if days.is_empty() {
        return Err(panel_error("BoundCalendar requires calendar days"));
    }
    if !days.windows(2).all(|pair| pair[0].date < pair[1].date) {
        return Err(panel_error(
            "BoundCalendar dates must be strictly increasing and unique",
        ));
    }
    let mut hasher = Sha256Hasher::new();
    hash_len_prefixed(&mut hasher, PANEL_CALENDAR_CONTENT_SCHEMA.as_bytes());
    hasher.update((days.len() as u64).to_be_bytes());
    for day in days {
        hasher.update(day.date.days().to_be_bytes());
        hasher.update([u8::from(!day.sessions.is_empty())]);
    }
    Ok(digest_hex(hasher))
}

impl BoundCalendar {
    pub fn try_new(source: String, facts: Arc<CalendarFacts>) -> Result<Self, DataError> {
        if source.is_empty() {
            return Err(panel_error("BoundCalendar source must be non-empty"));
        }
        if facts.market != "CN" {
            return Err(panel_error(format!(
                "BoundCalendar market must be \"CN\", got {:?}",
                facts.market
            )));
        }
        if facts.kind != CalendarKind::Trading {
            return Err(panel_error(format!(
                "BoundCalendar requires Trading facts, got {:?}",
                facts.kind
            )));
        }
        if facts.published_at.micros() == 0 {
            return Err(panel_error(
                "BoundCalendar published_at must come from a real observation",
            ));
        }
        for day in &facts.days {
            if !day.sessions.is_empty() && day.sessions != cn_equity_sessions(day.date)? {
                return Err(panel_error(format!(
                    "calendar day {:?} does not match {PANEL_CALENDAR_RULE_SCHEMA}",
                    day.date
                )));
            }
        }
        let content_fingerprint = calendar_content_fingerprint(&facts.days)?;
        let lineage = PanelCalendarLineage {
            source,
            market: facts.market.clone(),
            kind: facts.kind,
            version: facts.version,
            published_at: facts.published_at,
            rule_schema: PANEL_CALENDAR_RULE_SCHEMA.to_string(),
            content_fingerprint,
        };
        let mut set = CalendarSet::new();
        set.insert(facts)
            .map_err(|error| panel_error(format!("cannot insert BoundCalendar facts: {error}")))?;
        let semantics = CalendarSemantics::new(&set).map_err(|error| {
            panel_error(format!("cannot construct BoundCalendar semantics: {error}"))
        })?;
        if semantics.market() != lineage.market {
            return Err(panel_error(
                "BoundCalendar semantics and lineage market disagree",
            ));
        }
        Ok(Self { semantics, lineage })
    }

    pub fn semantics(&self) -> &CalendarSemantics {
        &self.semantics
    }

    pub fn lineage(&self) -> &PanelCalendarLineage {
        &self.lineage
    }
}

impl PanelCalendarLineage {
    pub fn source(&self) -> &str {
        &self.source
    }

    pub fn market(&self) -> &str {
        &self.market
    }

    pub fn kind(&self) -> &CalendarKind {
        &self.kind
    }

    pub fn version(&self) -> CalendarVersion {
        self.version
    }

    pub fn published_at(&self) -> Timestamp {
        self.published_at
    }

    pub fn rule_schema(&self) -> &str {
        &self.rule_schema
    }

    pub fn content_fingerprint(&self) -> &str {
        &self.content_fingerprint
    }
}

impl PanelCore {
    pub fn try_new(
        channel_count: usize,
        dates: Vec<TradingDate>,
        instruments: Vec<InstrumentId>,
        values: Vec<f64>,
        missing: Vec<Option<MissingReason>>,
    ) -> Result<Self, DataError> {
        if channel_count == 0 {
            return Err(panel_error("PanelCore requires at least one channel"));
        }
        if !strictly_increasing(&dates) {
            return Err(panel_error(
                "PanelCore dates must be strictly increasing and unique",
            ));
        }
        if !strictly_increasing(&instruments) {
            return Err(panel_error(
                "PanelCore instruments must be strictly increasing and unique",
            ));
        }
        let expected = channel_count
            .checked_mul(dates.len())
            .and_then(|n| n.checked_mul(instruments.len()))
            .ok_or_else(|| panel_error("PanelCore shape product overflow"))?;
        if values.len() != expected || missing.len() != expected {
            return Err(panel_error(format!(
                "PanelCore plane length mismatch: expected {expected}, values {}, missing {}",
                values.len(),
                missing.len()
            )));
        }
        if expected >= 500_000 {
            use rayon::prelude::*;
            let bad = values
                .par_chunks(65_536)
                .zip(missing.par_chunks(65_536))
                .enumerate()
                .find_map_first(|(chunk_idx, (vc, mc))| {
                    for (j, (value, reason)) in vc.iter().zip(mc.iter()).enumerate() {
                        let offset = chunk_idx * 65_536 + j;
                        match reason {
                            None if !value.is_finite() => {
                                return Some(format!(
                                    "PanelCore present value at offset {offset} is not finite"
                                ));
                            }
                            Some(_) if !value.is_nan() => {
                                return Some(format!(
                                    "PanelCore missing value at offset {offset} must use a NaN placeholder"
                                ));
                            }
                            _ => {}
                        }
                    }
                    None
                });
            if let Some(msg) = bad {
                return Err(panel_error(msg));
            }
        } else {
            for (offset, (value, reason)) in values.iter().zip(&missing).enumerate() {
                match reason {
                    None if !value.is_finite() => {
                        return Err(panel_error(format!(
                            "PanelCore present value at offset {offset} is not finite"
                        )));
                    }
                    Some(_) if !value.is_nan() => {
                        return Err(panel_error(format!(
                            "PanelCore missing value at offset {offset} must use a NaN placeholder"
                        )));
                    }
                    _ => {}
                }
            }
        }
        Ok(Self {
            channel_count,
            dates,
            instruments,
            values,
            missing,
        })
    }

    pub fn shape(&self) -> (usize, usize, usize) {
        (self.channel_count, self.dates.len(), self.instruments.len())
    }

    pub fn dates(&self) -> &[TradingDate] {
        &self.dates
    }

    pub fn instruments(&self) -> &[InstrumentId] {
        &self.instruments
    }

    pub fn channel_values(&self, channel: usize) -> Result<&[f64], DataError> {
        let cells = self
            .dates
            .len()
            .checked_mul(self.instruments.len())
            .ok_or_else(|| panel_error("PanelCore channel size overflow"))?;
        if channel >= self.channel_count {
            return Err(panel_error(format!(
                "PanelCore channel {channel} out of bounds for {} channels",
                self.channel_count
            )));
        }
        let start = channel
            .checked_mul(cells)
            .ok_or_else(|| panel_error("PanelCore channel offset overflow"))?;
        Ok(&self.values[start..start + cells])
    }

    pub fn channel_missing(&self, channel: usize) -> Result<&[Option<MissingReason>], DataError> {
        let cells = self
            .dates
            .len()
            .checked_mul(self.instruments.len())
            .ok_or_else(|| panel_error("PanelCore channel size overflow"))?;
        if channel >= self.channel_count {
            return Err(panel_error(format!(
                "PanelCore channel {channel} out of bounds for {} channels",
                self.channel_count
            )));
        }
        let start = channel
            .checked_mul(cells)
            .ok_or_else(|| panel_error("PanelCore channel offset overflow"))?;
        Ok(&self.missing[start..start + cells])
    }

    pub fn to_wire(&self) -> PanelWire {
        PanelWire::from_core(self)
    }
}

impl PartialEq for PanelCore {
    fn eq(&self, other: &Self) -> bool {
        if self.channel_count != other.channel_count
            || self.dates != other.dates
            || self.instruments != other.instruments
            || self.missing != other.missing
            || self.values.len() != other.values.len()
        {
            return false;
        }
        self.values
            .iter()
            .zip(&other.values)
            .zip(&self.missing)
            .all(|((left, right), reason)| reason.is_some() || left.to_bits() == right.to_bits())
    }
}

impl PanelWire {
    pub fn from_core(core: &PanelCore) -> Self {
        let values = core
            .values
            .iter()
            .zip(&core.missing)
            .map(|(value, reason)| reason.is_none().then_some(*value))
            .collect();
        Self {
            schema_version: PANEL_WIRE_SCHEMA.to_string(),
            layout: PANEL_LAYOUT.to_string(),
            channel_count: core.channel_count,
            dates: core.dates.clone(),
            instruments: core.instruments.clone(),
            values,
            missing: core.missing.clone(),
        }
    }

    pub fn try_into_core(self) -> Result<PanelCore, DataError> {
        if self.schema_version != PANEL_WIRE_SCHEMA {
            return Err(panel_error(format!(
                "unsupported panel schema {:?}",
                self.schema_version
            )));
        }
        if self.layout != PANEL_LAYOUT {
            return Err(panel_error(format!(
                "unsupported panel layout {:?}",
                self.layout
            )));
        }
        if self.values.len() != self.missing.len() {
            return Err(panel_error(format!(
                "PanelWire value/missing length mismatch: {} vs {}",
                self.values.len(),
                self.missing.len()
            )));
        }
        let mut values = Vec::new();
        values
            .try_reserve_exact(self.values.len())
            .map_err(|e| panel_error(format!("PanelWire allocation failed: {e}")))?;
        for (offset, (value, reason)) in self.values.into_iter().zip(&self.missing).enumerate() {
            match (value, reason) {
                (Some(value), None) if value.is_finite() => values.push(value),
                (None, Some(_)) => values.push(f64::NAN),
                _ => {
                    return Err(panel_error(format!(
                        "PanelWire value/missing mismatch at offset {offset}"
                    )));
                }
            }
        }
        PanelCore::try_new(
            self.channel_count,
            self.dates,
            self.instruments,
            values,
            self.missing,
        )
    }
}

/// Borrowed view of the `PanelWire.values` JSON sequence.
///
/// This intentionally serializes one scalar at a time.  Factor identity can
/// therefore count and hash the canonical wire without first cloning a
/// `PanelWire` or allocating the complete JSON document.
struct PanelWireValues<'a> {
    values: &'a [f64],
    missing: &'a [Option<MissingReason>],
}

impl Serialize for PanelWireValues<'_> {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut sequence = serializer.serialize_seq(Some(self.values.len()))?;
        for (value, reason) in self.values.iter().zip(self.missing) {
            if reason.is_none() {
                sequence.serialize_element(&Some(*value))?;
            } else {
                sequence.serialize_element(&Option::<f64>::None)?;
            }
        }
        sequence.end()
    }
}

#[derive(Serialize)]
struct BorrowedPanelWire<'a> {
    schema_version: &'static str,
    layout: &'static str,
    channel_count: usize,
    dates: &'a [TradingDate],
    instruments: &'a [InstrumentId],
    values: PanelWireValues<'a>,
    missing: &'a [Option<MissingReason>],
}

struct BoundedPanelWireWriter<W> {
    inner: W,
}

impl<W: Write> Write for BoundedPanelWireWriter<W> {
    fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
        if buffer.len() > PANEL_WIRE_MAX_SCALAR_WRITE_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "canonical PanelWire serializer exceeded its scalar write bound",
            ));
        }
        self.inner.write(buffer)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

impl PanelCore {
    pub const CANONICAL_WIRE_MAX_WRITE_BYTES: usize = PANEL_WIRE_MAX_SCALAR_WRITE_BYTES;

    /// Additional logical scratch for the shared borrowed writer path.
    /// Existing serializer allowances and physical-frame qualifications remain.
    pub fn canonical_wire_shared_scratch_bytes() -> Option<usize> {
        use std::mem::size_of;

        size_of::<&mut dyn Write>()
            .checked_mul(3)?
            .checked_add(size_of::<serde_json::Serializer<&mut dyn Write>>())?
            .checked_add(size_of::<&PanelCore>())?
            .checked_add(size_of::<&mut &mut dyn Write>())?
            .checked_add(size_of::<&[u8]>())?
            .checked_add(size_of::<io::Result<usize>>())?
            .checked_add(size_of::<serde_json::Result<()>>().checked_mul(2)?)
    }

    /// Stream the exact canonical `PanelWire` JSON representation.
    ///
    /// `PanelCore::try_new` establishes every value/missing invariant.  The
    /// borrowed serializer preserves the `PanelWire` field order and scalar
    /// encoding while avoiding all dense intermediate ownership.
    pub fn write_canonical_wire(&self, writer: impl Write) -> Result<(), DataError> {
        let mut writer = BoundedPanelWireWriter { inner: writer };
        let result = self.write_canonical_wire_shared(&mut writer);
        // Preserve the consumed writer's drop before formatting any error.
        drop(writer);
        result.map_err(|error| panel_error(format!("PanelWire serialization failed: {error}")))
    }

    #[inline(never)]
    fn write_canonical_wire_shared(&self, writer: &mut dyn Write) -> serde_json::Result<()> {
        let borrowed = BorrowedPanelWire {
            schema_version: PANEL_WIRE_SCHEMA,
            layout: PANEL_LAYOUT,
            channel_count: self.channel_count,
            dates: &self.dates,
            instruments: &self.instruments,
            values: PanelWireValues {
                values: &self.values,
                missing: &self.missing,
            },
            missing: &self.missing,
        };
        serde_json::to_writer(writer, &borrowed)
    }
}

fn hash_len_prefixed(hasher: &mut Sha256Hasher, bytes: &[u8]) {
    hasher.update((bytes.len() as u64).to_be_bytes());
    hasher.update(bytes);
}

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        AssembledDataEnv, DatasetHandle, Master, Permission, Pool, PoolBase, SourceId, SyncMode,
    };
    use alfars_core::time::{Date, ProdCtx, VisibilityCtx};
    use std::sync::Arc;

    struct RealPanelFixture {
        env: AssembledDataEnv,
        pool: Pool,
        source: SourceId,
        table: (String, DatasetHandle),
        symbols: Vec<String>,
        window: DateRange,
        calendar: Arc<BoundCalendar>,
        as_of: Timestamp,
    }

    fn real_panel_fixture(anchor: &str) -> RealPanelFixture {
        panel_fixture_from_source(
            anchor,
            crate::testkit::tushare_daily_two_symbols_three_days(anchor).unwrap(),
        )
    }

    fn panel_fixture_from_source(
        anchor: &str,
        source_fixture: crate::testkit::TushareDailyFixture,
    ) -> RealPanelFixture {
        let crate::testkit::TushareDailyFixture {
            mut env,
            source,
            table,
            factor_table: _,
            symbols,
            window,
            calendar,
            as_of,
        } = source_fixture;
        let master = Master::new(&env.archive, &env.registry);
        let pool = env.pool(&master);
        {
            let (name, dataset) = &table;
            env.feed
                .sync(
                    &pool,
                    &source,
                    dataset,
                    SyncMode::FullBaseline,
                    Some(window),
                )
                .unwrap_or_else(|error| panic!("{anchor}: sync {name:?} failed: {error:?}"));
        }
        RealPanelFixture {
            env,
            pool,
            source,
            table,
            symbols,
            window,
            calendar,
            as_of,
        }
    }

    /// cr-064: the fixture axis — declaration-order symbols over the one
    /// mixed market table.
    fn instrument_at(fixture: &RealPanelFixture, index: usize) -> InstrumentId {
        crate::storage::sources::stable_instrument_id(&fixture.symbols[index])
    }

    fn panel_inputs(
        fixture: &RealPanelFixture,
        fields: &[FieldName],
        reverse: bool,
    ) -> Vec<PanelInput> {
        let mut inputs = fixture
            .symbols
            .iter()
            .enumerate()
            .map(|(index, _symbol)| {
                PanelInput::new(
                    fixture.table.1,
                    instrument_at(fixture, index),
                    fields.to_vec(),
                )
            })
            .collect::<Vec<_>>();
        if reverse {
            inputs.reverse();
        }
        inputs
    }

    fn make_panel(
        fixture: &RealPanelFixture,
        output_fields: &[&str],
        price_basis: PanelPriceBasis,
        universe: Option<PoolContract>,
        as_of: Timestamp,
        reverse_inputs: bool,
    ) -> Panel {
        let output_fields = output_fields
            .iter()
            .copied()
            .map(FieldName::new)
            .collect::<Vec<_>>();
        let input_fields = required_physical_input_fields(&output_fields, price_basis);
        let spec = PanelSpec::try_new(
            &fixture.env.registry,
            &fixture.env.symbol_ids,
            "CN".to_string(),
            panel_inputs(fixture, &input_fields, reverse_inputs),
            output_fields,
            fixture.window,
            as_of,
            Frequency::D1,
            universe,
            Usage::Research,
            price_basis,
        )
        .expect("real PanelSpec must pass the registry and symbol gates");
        fixture
            .pool
            .panel(
                &VisibilityCtx::Prod(ProdCtx),
                fixture.calendar.as_ref(),
                &spec,
            )
            .expect("real Pool::panel must assemble")
    }

    fn synthetic_panel_fixture() -> RealPanelFixture {
        use crate::schema::types::{CleanBatch, CleanRow, CleanRows};
        use crate::{Archive, Feed, Gateway, Store};
        use alfars_core::time::{CalendarDay, CalendarFacts, CalendarKind, CalendarVersion};

        let mut registry = DatasetRegistry::new();
        let catalog = registry.catalog().clone();
        let fields: Vec<FieldSpec> = [
            "symbol",
            "trade_date",
            "open",
            "high",
            "low",
            "close",
            "vwap",
            "volume",
            "amount",
            "adj_factor",
        ]
        .into_iter()
        .map(|name| catalog.lookup("1d", name).unwrap().clone())
        .collect();
        let source = SourceId(1);
        let dataset = registry
            .register(DatasetDescriptor {
                name: "synthetic_daily".to_string(),
                market: "CN".to_string(),
                asset_class: AssetClass::Equity,
                contract: crate::storage::config::default_contract(fields),
                caliber: CaliberDecl { entries: vec![] },
                disclosure: DisclosureDecl {
                    ready_by: "18:00".to_string(),
                    pit_rule: PitRule::EarliestKnowable,
                },
                frequency: Frequency::D1,
                source,
                storage: StorageHandle::new(1),
            })
            .unwrap();
        let store = Store::with_fingerprint_enabled(true);
        let archive = Arc::new(Archive::new(&store));
        let feed = Feed::new(&registry, &Gateway::new());
        let mut env = AssembledDataEnv::legacy_test_parts(registry, feed, archive);
        let symbols = vec!["000001.SZ".to_string(), "000002.SZ".to_string()];
        env.symbol_ids = symbols
            .iter()
            .map(|s| {
                (
                    crate::storage::sources::stable_instrument_id(s).as_u64(),
                    s.clone(),
                )
            })
            .collect();
        let days = [
            Date::from_civil(2024, 6, 12).unwrap(),
            Date::from_civil(2024, 6, 13).unwrap(),
            Date::from_civil(2024, 6, 14).unwrap(),
        ];
        let as_of = Timestamp::from_civil_utc(2024, 6, 14, 15, 0, 0, 0).unwrap();
        let cal_days = days
            .iter()
            .map(|&d| CalendarDay {
                date: d,
                sessions: crate::panel::cn_equity_sessions(d).unwrap(),
                tags: Vec::new(),
            })
            .collect();
        let calendar = Arc::new(
            BoundCalendar::try_new(
                "synthetic_cal".to_string(),
                Arc::new(CalendarFacts {
                    kind: CalendarKind::Trading,
                    version: CalendarVersion::Official,
                    market: "CN".to_string(),
                    days: cal_days,
                    published_at: as_of,
                }),
            )
            .unwrap(),
        );
        env.bound_calendar = Some(calendar.clone());
        let master = Master::new(&env.archive, &env.registry);
        let pool = env.pool(&master);
        let mut clean_rows = Vec::new();
        for (di, &day) in days.iter().enumerate() {
            for (si, sym) in symbols.iter().enumerate() {
                let id = crate::storage::sources::stable_instrument_id(sym);
                let base = 10.0 + (si as f64) * 5.0 + (di as f64);
                let row_fields = vec![
                    (FieldName::new("open"), base),
                    (FieldName::new("high"), base + 0.5),
                    (FieldName::new("low"), base - 0.5),
                    (FieldName::new("close"), base + 0.2),
                    (FieldName::new("vwap"), base + 0.1),
                    (FieldName::new("volume"), 1_000.0),
                    (FieldName::new("amount"), (base + 0.1) * 1_000.0),
                    (FieldName::new("adj_factor"), 1.0 + (di as f64) * 0.05),
                ];
                pool.insert_row(dataset, day, id, row_fields.clone(), vec![])
                    .unwrap();
                clean_rows.push(CleanRow {
                    instrument: id,
                    fields: row_fields,
                    missing: None,
                });
            }
        }
        env.archive
            .append(CleanBatch {
                raw_version: DataVersion::new(dataset, "", as_of),
                rows: CleanRows::Numeric(clean_rows),
                marks: Vec::new(),
                verdict: Disposition::Pass,
            })
            .unwrap();
        RealPanelFixture {
            env,
            pool,
            source,
            table: ("synthetic_daily".to_string(), dataset),
            symbols,
            window: DateRange::new(days[0], days[2]).unwrap(),
            calendar,
            as_of,
        }
    }

    #[test]
    fn panel_core_layout_and_axis_validation() {
        let fixture = synthetic_panel_fixture();
        let panel = make_panel(
            &fixture,
            &["close", "vwap", "amount"],
            PanelPriceBasis::Raw,
            None,
            fixture.as_of,
            false,
        );
        assert_eq!(panel.core.shape(), (3, 3, 2));
        assert_eq!(
            panel.field_values(&FieldName::new("close")).unwrap(),
            panel.core.channel_values(1).unwrap()
        );

        let mut reversed_dates = panel.core.dates.clone();
        reversed_dates.reverse();
        assert!(
            PanelCore::try_new(
                panel.core.channel_count,
                reversed_dates,
                panel.core.instruments.clone(),
                panel.core.values.clone(),
                panel.core.missing.clone(),
            )
            .is_err()
        );
    }

    #[test]
    fn panel_domain_semantics_do_not_extend_canonical_catalog() {
        let catalog = crate::schema::canonical::CanonicalFieldCatalog::seed();
        for derived in ["factor_value", "weight", "exec_price"] {
            assert!(catalog.lookup("1d", derived).is_none());
        }
    }

    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn panel_missing_and_version_roundtrip_real_data() {
        let fixture = real_panel_fixture("panel_missing_and_version_roundtrip_real_data");
        let panel = make_panel(
            &fixture,
            &["close", "vwap", "amount"],
            PanelPriceBasis::Raw,
            None,
            fixture.as_of,
            false,
        );
        let wire = panel.core.to_wire();
        let roundtrip = wire.try_into_core().expect("real Panel wire must decode");
        assert_eq!(roundtrip, panel.core);
        assert!(panel.core.missing.iter().all(Option::is_none));
        assert_eq!(panel.version.as_of(), fixture.as_of);
        assert_eq!(panel.version.calendar(), fixture.calendar.lineage());
    }

    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn panel_lineage_mapping_and_fingerprint_real_data() {
        let mut fixture = real_panel_fixture("panel_lineage_mapping_and_fingerprint_real_data");
        let first = make_panel(
            &fixture,
            &["close"],
            PanelPriceBasis::Raw,
            None,
            fixture.as_of,
            false,
        );
        let reordered = make_panel(
            &fixture,
            &["close"],
            PanelPriceBasis::Raw,
            None,
            fixture.as_of,
            true,
        );
        assert_eq!(first.version.fingerprint(), reordered.version.fingerprint());

        for index in 0..fixture.symbols.len() {
            let instrument = instrument_at(&fixture, index);
            let archived = fixture
                .env
                .archive
                .try_current_version(&fixture.table.1)
                .expect("real dataset has a current DataVersion");
            let lineage = first
                .version
                .inputs()
                .iter()
                .find(|input| input.instrument() == instrument)
                .expect("real instrument has PanelInputLineage");
            assert_eq!(lineage.fields(), &[FieldName::new("close")]);
            assert_eq!(lineage.version(), &archived);
        }

        let later_as_of = Timestamp::from_micros(fixture.as_of.micros() + 1);
        let later = make_panel(
            &fixture,
            &["close"],
            PanelPriceBasis::Raw,
            None,
            later_as_of,
            false,
        );
        assert_ne!(first.version.fingerprint(), later.version.fingerprint());

        {
            let (name, dataset) = &fixture.table;
            fixture
                .env
                .feed
                .sync(
                    &fixture.pool,
                    &fixture.source,
                    dataset,
                    SyncMode::FullBaseline,
                    Some(fixture.window),
                )
                .unwrap_or_else(|error| panic!("real revision sync {name:?} failed: {error:?}"));
        }
        let revised = make_panel(
            &fixture,
            &["close"],
            PanelPriceBasis::Raw,
            None,
            fixture.as_of,
            false,
        );
        assert_ne!(first.version.fingerprint(), revised.version.fingerprint());
        assert!(
            revised
                .version
                .inputs()
                .iter()
                .all(|input| input.version().supersedes.is_some())
        );
    }

    #[test]
    fn panel_spec_registry_and_market_gate() {
        let fixture = synthetic_panel_fixture();
        let fields = vec![FieldName::new("close")];
        let error = PanelSpec::try_new(
            &fixture.env.registry,
            &fixture.env.symbol_ids,
            "A".to_string(),
            panel_inputs(&fixture, &fields, false),
            fields,
            fixture.window,
            fixture.as_of,
            Frequency::D1,
            None,
            Usage::Research,
            PanelPriceBasis::Raw,
        )
        .unwrap_err();
        let error = format!("{error:?}");
        assert!(error.contains("PanelSpec market") && error.contains("not an alias"));
    }

    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn panel_window_and_universe_real_data() {
        let fixture = real_panel_fixture("panel_window_and_universe_real_data");
        let selected = instrument_at(&fixture, 1);
        let contract = PoolContract {
            base: PoolBase::Explicit(vec![selected]),
            include_delisted: true,
            permission_floor: Permission::Full,
            mask_fingerprint: None,
        };
        let panel = make_panel(
            &fixture,
            &["close"],
            PanelPriceBasis::Raw,
            Some(contract.clone()),
            fixture.as_of,
            false,
        );
        assert_eq!(panel.dates().len(), 3);
        assert_eq!(panel.instruments(), &[selected]);
        assert!(matches!(
            panel.version.universe(),
            Some(PoolSnapshotVersion::ExplicitContract { .. })
        ));

        // Both neighboring authentic observations remain in the archive.
        // Prod admits every date, so only spec.window can exclude them.
        let middle = panel.dates()[1];
        let middle_date = Date::try_from(middle).unwrap();
        let fields = vec![FieldName::new("close")];
        let spec = PanelSpec::try_new(
            &fixture.env.registry,
            &fixture.env.symbol_ids,
            "CN".to_string(),
            panel_inputs(&fixture, &fields, false),
            fields,
            DateRange::new(middle_date, middle_date).unwrap(),
            fixture.as_of,
            Frequency::D1,
            Some(contract),
            Usage::Research,
            PanelPriceBasis::Raw,
        )
        .unwrap();
        let narrow = fixture
            .pool
            .panel(&VisibilityCtx::Prod(ProdCtx), &fixture.calendar, &spec)
            .expect("real middle-session Panel");
        assert_eq!(narrow.dates(), &[middle]);
        assert_eq!(narrow.instruments(), &[selected]);
        assert_eq!(
            narrow.field_values(&FieldName::new("close")).unwrap()[0].to_bits(),
            panel.field_values(&FieldName::new("close")).unwrap()[1].to_bits()
        );
        assert_eq!(
            narrow.field_missing(&FieldName::new("close")).unwrap(),
            &panel.field_missing(&FieldName::new("close")).unwrap()[1..2]
        );
        assert_eq!(narrow.version.universe(), panel.version.universe());
        assert_ne!(narrow.version.fingerprint(), panel.version.fingerprint());
    }

    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn panel_snapshot_as_of_version_gate_real_data() {
        let fixture = real_panel_fixture("panel_snapshot_as_of_version_gate_real_data");
        let version = fixture
            .env
            .archive
            .try_current_version(&fixture.table.1)
            .expect("real dataset has a current DataVersion");
        let before_version = Timestamp::from_micros(version.created_at.micros() - 1);
        let contract = PoolContract {
            base: PoolBase::AllListed,
            include_delisted: true,
            permission_floor: Permission::Full,
            mask_fingerprint: None,
        };
        let mut members = (0..fixture.symbols.len())
            .map(|index| instrument_at(&fixture, index))
            .collect::<Vec<_>>();
        members.sort_by_key(|id| id.as_u64());
        fixture
            .pool
            .publish_snapshot(&contract, before_version, members, version)
            .expect("real-version membership publication must be accepted");
        // cr-064 (as_of ruling, corrected): the pre-lake past relaxes the
        // informational publication gate — the snapshot taken at
        // before_version is now READABLE at that instant (the timeline
        // lookup still honors taken_at ordering; only the gate is gone).
        let snapshot = fixture
            .pool
            .snapshot(&VisibilityCtx::Prod(ProdCtx), before_version, &contract)
            .expect("pre-lake relaxation: the informational gate is open");
        assert_eq!(snapshot.members.len(), fixture.symbols.len());
    }

    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn snapshot_contract_isolation_latest_at_or_before_real_data() {
        let fixture =
            real_panel_fixture("snapshot_contract_isolation_latest_at_or_before_real_data");
        let version = fixture
            .env
            .archive
            .try_current_version(&fixture.table.1)
            .expect("real dataset has a current DataVersion");
        let mut instruments = (0..fixture.symbols.len())
            .map(|index| instrument_at(&fixture, index))
            .collect::<Vec<_>>();
        instruments.sort_by_key(|id| id.as_u64());
        let full = PoolContract {
            base: PoolBase::AllListed,
            include_delisted: true,
            permission_floor: Permission::Full,
            mask_fingerprint: None,
        };
        let restricted = PoolContract {
            base: PoolBase::AllListed,
            include_delisted: true,
            permission_floor: Permission::Restricted,
            mask_fingerprint: None,
        };
        let first_at = fixture.as_of;
        let second_at = Timestamp::from_micros(fixture.as_of.micros() + 1);
        fixture
            .pool
            .publish_snapshot(&full, first_at, instruments[..1].to_vec(), version.clone())
            .unwrap();
        fixture
            .pool
            .publish_snapshot(&full, second_at, instruments.clone(), version.clone())
            .unwrap();
        fixture
            .pool
            .publish_snapshot(&restricted, first_at, instruments[1..].to_vec(), version)
            .unwrap();
        assert_eq!(
            fixture
                .pool
                .snapshot(&VisibilityCtx::Prod(ProdCtx), first_at, &full)
                .unwrap()
                .members,
            instruments[..1]
        );
        assert_eq!(
            fixture
                .pool
                .snapshot(&VisibilityCtx::Prod(ProdCtx), second_at, &full)
                .unwrap()
                .members,
            instruments
        );
        assert_eq!(
            fixture
                .pool
                .snapshot(&VisibilityCtx::Prod(ProdCtx), first_at, &restricted)
                .unwrap()
                .members,
            instruments[1..]
        );
    }

    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn panel_latest_index_snapshot_real_data() {
        use crate::storage::sources::tushare::hive::{
            checkpoint_logical_path, latest_pit_observed_at, pit_version_file, read_parquet,
        };
        use crate::storage::sources::tushare::universe::{cell_f64, cell_str};

        let anchor = "panel_latest_index_snapshot_real_data";
        let day = Date::from_civil(2025, 5, 30).unwrap();
        let mut source_fixture = crate::testkit::tushare_daily_symbols_window(
            anchor,
            day,
            day,
            Some(1),
            &["001391.SZ", "002007.SZ"],
        )
        .unwrap();
        // Membership versions belong to their own registered dataset, never
        // to the price bars used below. All rows remain authentic provider rows.
        let mut descriptor = source_fixture
            .env
            .registry
            .descriptor(&source_fixture.table.1)
            .unwrap()
            .clone();
        descriptor.name = "hs300_index_weight".into();
        descriptor.contract.fields = [
            ("index_code", FieldDType::Text, "1"),
            ("con_code", FieldDType::Text, "1"),
            ("trade_date", FieldDType::Count, "YYYYMMDD"),
            ("weight", FieldDType::Ratio, "%"),
        ]
        .into_iter()
        .map(|(name, dtype, unit)| FieldSpec {
            name: FieldName::new(name),
            dtype,
            unit: unit.into(),
            range: None,
        })
        .collect();
        let membership_dataset = source_fixture.env.registry.register(descriptor).unwrap();
        let fixture = panel_fixture_from_source(anchor, source_fixture);
        let root = crate::testkit::require_tushare_root(anchor).unwrap();
        let logical = checkpoint_logical_path("000300.SH").unwrap();
        let observed = latest_pit_observed_at(&root.join("pit"), "index_weight", &logical)
            .unwrap()
            .expect("real index-weight PIT observation");
        let source_path =
            pit_version_file(&root.join("pit"), "index_weight", &logical, &observed).unwrap();
        let batch = read_parquet(&source_path).unwrap();
        println!("index-weight source schema: {:?}", batch.schema());
        let dates = arrow::compute::cast(
            batch.column_by_name("trade_date").unwrap(),
            &arrow::datatypes::DataType::Int64,
        )
        .unwrap();
        let dates = dates
            .as_any()
            .downcast_ref::<arrow::array::Int64Array>()
            .unwrap();
        let observed_at = Timestamp::from_micros(
            chrono::NaiveDateTime::parse_from_str(&observed, "%Y%m%dT%H%M%S%fZ")
                .unwrap()
                .and_utc()
                .timestamp_micros()
                .try_into()
                .unwrap(),
        );
        let mut snapshots = Vec::new();
        for date in [20250530_i64, 20250630] {
            let mut rows = Vec::new();
            let mut members = Vec::new();
            for row in 0..batch.num_rows() {
                if cell_str(&batch, "index_code", row).as_deref() != Some("000300.SH")
                    || dates.value(row) != date
                {
                    continue;
                }
                let symbol = cell_str(&batch, "con_code", row).unwrap();
                let id = crate::storage::sources::stable_instrument_id(&symbol);
                let weight = cell_f64(&batch, "weight", row).unwrap();
                assert!(weight.is_finite() && weight >= 0.0);
                members.push(id);
                rows.push(TypedCleanRow {
                    instrument: Some(id),
                    values: vec![
                        (
                            FieldName::new("index_code"),
                            TypedValue::Text("000300.SH".into()),
                        ),
                        (FieldName::new("con_code"), TypedValue::Text(symbol)),
                        (FieldName::new("trade_date"), TypedValue::Integer(date)),
                        (FieldName::new("weight"), TypedValue::Number(weight)),
                    ],
                    missing: None,
                });
            }
            members.sort();
            assert_eq!(
                members.len(),
                300,
                "genuine CSI month-end observation {date}"
            );
            assert!(members.windows(2).all(|pair| pair[0] < pair[1]));
            let version = fixture
                .env
                .archive
                .append(CleanBatch {
                    // Archive computes the output identity from these exact
                    // provider rows. This is not a file-byte identity claim.
                    raw_version: DataVersion::new(membership_dataset, "", observed_at),
                    rows: CleanRows::Typed(rows),
                    marks: vec![QualityMark {
                        rule: "test-real-index-weight-projection".into(),
                        disposition: Disposition::Pass,
                        missing: None,
                        source: fixture.source,
                        at: observed_at,
                    }],
                    verdict: Disposition::Pass,
                })
                .unwrap();
            assert_eq!(version.dataset, membership_dataset);
            assert_eq!(version.created_at, observed_at);
            assert!(!version.fingerprint.is_empty());
            assert_ne!(version.fingerprint, "placeholder");
            snapshots.push((members, version));
        }
        assert_ne!(snapshots[0].1.fingerprint, snapshots[1].1.fingerprint);
        // Daily snapshot query points are 16:00 Asia/Shanghai (08:00 UTC),
        // not the source's original intraday publication timestamps.
        let first_at = Timestamp::from_civil_utc(2025, 5, 30, 8, 0, 0, 0).unwrap();
        let later_at = Timestamp::from_civil_utc(2025, 6, 30, 8, 0, 0, 0).unwrap();
        let contract = PoolContract {
            base: PoolBase::Index {
                index: crate::storage::sources::stable_instrument_id("000300.SH"),
                version: snapshots[0].1.clone(),
            },
            include_delisted: true,
            permission_floor: Permission::Full,
            mask_fingerprint: None,
        };
        for (at, (members, version)) in [first_at, later_at].into_iter().zip(&snapshots) {
            fixture
                .pool
                .publish_snapshot(&contract, at, members.clone(), version.clone())
                .unwrap();
        }
        let fields = vec![FieldName::new("close")];
        let spec = PanelSpec::try_new(
            &fixture.env.registry,
            &fixture.env.symbol_ids,
            "CN".into(),
            panel_inputs(&fixture, &fields, false),
            fields,
            fixture.window,
            Timestamp::from_micros(first_at.micros() - 1),
            Frequency::D1,
            Some(contract.clone()),
            Usage::Research,
            PanelPriceBasis::Raw,
        )
        .unwrap();
        assert!(matches!(
            fixture
                .pool
                .panel(&VisibilityCtx::Prod(ProdCtx), &fixture.calendar, &spec),
            Err(DataError::SnapshotUnavailable { .. })
        ));
        let raw = make_panel(
            &fixture,
            &["close"],
            PanelPriceBasis::Raw,
            None,
            fixture.as_of,
            false,
        );
        let mut versions = Vec::new();
        for (at, snapshot, expected_symbol) in [
            (
                Timestamp::from_civil_utc(2025, 6, 12, 8, 0, 0, 0).unwrap(),
                &snapshots[0],
                "002007.SZ",
            ),
            (later_at, &snapshots[1], "001391.SZ"),
        ] {
            let expected = crate::storage::sources::stable_instrument_id(expected_symbol);
            assert!(snapshot.0.contains(&expected));
            let panel = make_panel(
                &fixture,
                &["close"],
                PanelPriceBasis::Raw,
                Some(contract.clone()),
                at,
                false,
            );
            assert_eq!(panel.dates(), raw.dates());
            assert_eq!(panel.instruments(), &[expected]);
            assert_eq!(
                panel.version.universe(),
                Some(&PoolSnapshotVersion::Published(snapshot.1.clone()))
            );
            let column = raw
                .instruments()
                .iter()
                .position(|id| *id == expected)
                .unwrap();
            assert_eq!(
                panel.field_values(&FieldName::new("close")).unwrap()[0].to_bits(),
                raw.field_values(&FieldName::new("close")).unwrap()[column].to_bits()
            );
            assert_eq!(
                panel.field_missing(&FieldName::new("close")).unwrap()[0],
                raw.field_missing(&FieldName::new("close")).unwrap()[column]
            );
            assert!(panel.field_missing(&FieldName::new("close")).unwrap()[0].is_none());
            versions.push(panel.version.fingerprint().to_string());
        }
        assert_ne!(versions[0], versions[1]);
    }

    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn panel_price_basis_version_and_value_real_data() {
        let fixture = real_panel_fixture("panel_price_basis_version_and_value_real_data");
        let raw = make_panel(
            &fixture,
            &["close", "vwap", "amount"],
            PanelPriceBasis::Raw,
            None,
            fixture.as_of,
            false,
        );
        let adjusted = make_panel(
            &fixture,
            &["close", "vwap", "amount"],
            PanelPriceBasis::BackwardAdjusted {
                anchor: AdjustmentAnchor::FirstValid,
            },
            None,
            fixture.as_of,
            false,
        );
        assert_ne!(raw.version.fingerprint(), adjusted.version.fingerprint());
        assert_eq!(
            adjusted.version.price_basis(),
            PanelPriceBasis::BackwardAdjusted {
                anchor: AdjustmentAnchor::FirstValid,
            }
        );
        assert!(adjusted.version.inputs().iter().all(|input| {
            input
                .fields()
                .iter()
                .any(|field| field.as_str() == "adj_factor")
        }));

        let ctx = VisibilityCtx::Prod(ProdCtx);
        let adj_field = [FieldName::new("adj_factor")];
        // cr-064: stable instrument ids do not follow declaration order —
        // key the factor series by instrument id instead of position.
        let factors_by_id: std::collections::BTreeMap<
            crate::schema::types::InstrumentId,
            Vec<f64>,
        > = fixture
            .symbols
            .iter()
            .map(|symbol| {
                let id = crate::storage::sources::stable_instrument_id(symbol);
                let series = fixture
                    .pool
                    .slice(&ctx, &fixture.table.1, id, fixture.window, &adj_field)
                    .expect("real adj_factor slice")
                    .columns[0]
                    .1
                    .clone();
                (id, series)
            })
            .collect();
        for field in ["close", "vwap"] {
            let raw_values = raw.field_values(&FieldName::new(field)).unwrap();
            let adjusted_values = adjusted.field_values(&FieldName::new(field)).unwrap();
            for date in 0..raw.dates().len() {
                for instrument in 0..raw.instruments().len() {
                    let offset = date * raw.instruments().len() + instrument;
                    let series = &factors_by_id[&raw.instruments()[instrument]];
                    let expected = raw_values[offset] * series[date] / series[0];
                    assert_eq!(adjusted_values[offset].to_bits(), expected.to_bits());
                }
            }
        }
        assert_eq!(
            raw.field_values(&FieldName::new("amount"))
                .unwrap()
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            adjusted
                .field_values(&FieldName::new("amount"))
                .unwrap()
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn panel_version_d1_fingerprint_is_pinned() {
        // CR-201 §3.4: the Q1 frequency suffix must never move a D1 panel
        // fingerprint. The fixture below is fully synthetic and deterministic
        // (no lake, no clock): every byte of the pre-CR-201 hash stream is
        // fixed. The expected digest was computed independently over that
        // stream (sorted axes, dataset name, version fingerprint/created_at,
        // calendar lineage, raw basis, no universe, no code-history context)
        // and is pinned here as the D1 no-drift anchor.
        const EXPECTED: &str = "a80f26a92a659a78341f48f37219d8e20b24936965573ad46fd9643a9394cae3";
        let mut registry = DatasetRegistry::new();
        let catalog = registry.catalog().clone();
        let fields = vec![
            catalog.lookup("1d", "symbol").unwrap().clone(),
            catalog.lookup("1d", "trade_date").unwrap().clone(),
            catalog.lookup("1d", "close").unwrap().clone(),
        ];
        let dataset = registry
            .register(DatasetDescriptor {
                name: "cr201_d1_fingerprint_fixture".to_string(),
                market: "CN".to_string(),
                asset_class: AssetClass::Equity,
                contract: crate::storage::config::default_contract(fields),
                caliber: CaliberDecl { entries: vec![] },
                disclosure: DisclosureDecl {
                    ready_by: "18:00".to_string(),
                    pit_rule: PitRule::EarliestKnowable,
                },
                frequency: Frequency::D1,
                source: SourceId(1),
                storage: StorageHandle::new(1),
            })
            .unwrap();
        let instrument = crate::storage::sources::stable_instrument_id("cr201-d1-fixture");
        let as_of = Timestamp::from_micros(1_700_000_000_000_000);
        let version = DataVersion::new(
            dataset,
            "d1-fixture-version-v1",
            Timestamp::from_micros(1_700_000_000_000_000),
        );
        let dates = [
            TradingDate::from_days(19_724),
            TradingDate::from_days(19_725),
        ];
        let inputs = vec![PanelInputLineage::new(
            instrument,
            vec![FieldName::new("close")],
            version,
        )];
        let calendar = PanelCalendarLineage {
            source: "fixture_trade_cal".to_string(),
            market: "CN".to_string(),
            kind: CalendarKind::Trading,
            version: CalendarVersion::Official,
            published_at: Timestamp::from_micros(1_699_000_000_000_000),
            rule_schema: PANEL_CALENDAR_RULE_SCHEMA.to_string(),
            content_fingerprint: "fixture-calendar-v1".to_string(),
        };
        let built = PanelVersion::try_new_for_axes_with_code_history(
            &registry,
            vec![FieldName::new("close")],
            inputs,
            as_of,
            calendar,
            None,
            PanelPriceBasis::Raw,
            &dates,
            &[instrument],
            None,
        )
        .unwrap();
        assert_eq!(built.frequency(), Frequency::D1);
        assert!(built.q1_audit().is_none());
        assert_eq!(
            built.fingerprint(),
            EXPECTED,
            "D1 PanelVersion fingerprint must stay byte-identical to pre-CR-201"
        );
    }

    #[test]
    #[ignore = "requires local Tushare lake or live ClickHouse server"]
    fn panel_cumulative_adjusted_and_raw_fields_real_data() {
        let fixture = real_panel_fixture("panel_cumulative_adjusted_and_raw_fields_real_data");
        let raw = make_panel(
            &fixture,
            &["open", "close", "vwap", "volume", "amount"],
            PanelPriceBasis::Raw,
            None,
            fixture.as_of,
            false,
        );
        let first_valid = make_panel(
            &fixture,
            &["close", "vwap", "amount"],
            PanelPriceBasis::BackwardAdjusted {
                anchor: AdjustmentAnchor::FirstValid,
            },
            None,
            fixture.as_of,
            false,
        );
        let cumulative = make_panel(
            &fixture,
            &[
                "open",
                "close",
                "vwap",
                "volume",
                "raw_open",
                "raw_close",
                "raw_vwap",
                "raw_volume",
                "amount",
                "adj_factor",
            ],
            PanelPriceBasis::BackwardAdjusted {
                anchor: AdjustmentAnchor::Cumulative,
            },
            None,
            fixture.as_of,
            false,
        );
        assert_ne!(raw.version.fingerprint(), cumulative.version.fingerprint());
        assert_ne!(
            first_valid.version.fingerprint(),
            cumulative.version.fingerprint()
        );
        let adj = cumulative
            .field_values(&FieldName::new("adj_factor"))
            .unwrap();
        for (adj_name, raw_name) in [
            ("open", "raw_open"),
            ("close", "raw_close"),
            ("vwap", "raw_vwap"),
        ] {
            let raw_slice = raw.field_values(&FieldName::new(adj_name)).unwrap();
            let cum_raw_slice = cumulative.field_values(&FieldName::new(raw_name)).unwrap();
            let cum_adj_slice = cumulative.field_values(&FieldName::new(adj_name)).unwrap();
            for offset in 0..raw_slice.len() {
                assert_eq!(cum_raw_slice[offset].to_bits(), raw_slice[offset].to_bits());
                assert_eq!(
                    cum_adj_slice[offset].to_bits(),
                    (raw_slice[offset] * adj[offset]).to_bits()
                );
            }
        }
        let raw_vol = raw.field_values(&FieldName::new("volume")).unwrap();
        let cum_raw_vol = cumulative
            .field_values(&FieldName::new("raw_volume"))
            .unwrap();
        let cum_vol = cumulative.field_values(&FieldName::new("volume")).unwrap();
        for offset in 0..raw_vol.len() {
            assert_eq!(cum_raw_vol[offset].to_bits(), raw_vol[offset].to_bits());
            assert_eq!(
                cum_vol[offset].to_bits(),
                (raw_vol[offset] / adj[offset]).to_bits()
            );
        }
    }

    #[test]
    fn panel_cumulative_rejects_invalid_adj_and_illegal_raw_basis() {
        let fixture = synthetic_panel_fixture();
        let raw_close = vec![FieldName::new("raw_close")];
        // `raw_*` fields are forbidden under `Raw`, `FirstValid`, and `Execution`.
        for (usage, basis) in [
            (Usage::Research, PanelPriceBasis::Raw),
            (
                Usage::Research,
                PanelPriceBasis::BackwardAdjusted {
                    anchor: AdjustmentAnchor::FirstValid,
                },
            ),
            (
                Usage::Execution,
                PanelPriceBasis::BackwardAdjusted {
                    anchor: AdjustmentAnchor::Cumulative,
                },
            ),
        ] {
            let inputs = panel_inputs(&fixture, &[FieldName::new("close")], false);
            assert!(
                PanelSpec::try_new(
                    &fixture.env.registry,
                    &fixture.env.symbol_ids,
                    "CN".to_string(),
                    inputs,
                    raw_close.clone(),
                    fixture.window,
                    fixture.as_of,
                    Frequency::D1,
                    None,
                    usage,
                    basis,
                )
                .is_err()
            );
        }
    }
}
