//! Wire-identical core panel/source/calendar lineage records, stable panel
//! versioning, revision chains, and market role panel loading.

use alfars_contracts::market::missing::MissingReason;
use alfars_core::ids::{DataVersion, InstrumentId, SchemaVersion};
use alfars_core::time::{
    CalendarKind, CalendarVersion, Date, DateRange, Frequency, ResearchCtx, Timestamp, TradingDate,
};
use alfars_data::{
    AdjustmentAnchor, BoundCalendar, DataError, DatasetRegistry, FieldName, PanelCalendarLineage,
    PanelCore, PanelInput, PanelInputLineage, PanelPriceBasis, PanelSpec, PanelVersion, PanelWire,
    PoolSnapshotVersion,
};
use alfars_expr::error::{FactorVersion, RevisionReason};

use super::data_env::{LabDataEnv, data_resource_error, research_panel_query};
use crate::Sha256Hasher;
use crate::error::LabError;

/// Core market-role panel returned by `factor_market_role` without exposing
/// `VersionedPanelInput` in core signatures.
#[derive(Debug, Clone)]
pub(crate) struct MarketRolePanel {
    pub(crate) core: PanelCore,
    pub(crate) version: FactorPanelLineage,
}

#[allow(
    clippy::too_many_arguments,
    reason = "market-role panel assembler threads env, calendar, context, axes, field, basis, and budget"
)]
pub(crate) fn factor_market_role(
    env: &mut LabDataEnv,
    calendar: &BoundCalendar,
    research_ctx: ResearchCtx,
    dates: &[TradingDate],
    instruments: &[InstrumentId],
    field: &str,
    basis: PanelPriceBasis,
    participation_fingerprint: Option<String>,
    methodology_version: &str,
    allocation_budget_bytes: u64,
) -> Result<MarketRolePanel, LabError> {
    let first = dates
        .first()
        .ok_or_else(|| LabError::Internal("factor backtest date axis is empty".into()))?;
    let last = dates
        .last()
        .ok_or_else(|| LabError::Internal("factor backtest date axis is empty".into()))?;
    let window = DateRange::new(
        Date::from_days(first.days() as u32),
        Date::from_days(last.days() as u32),
    )
    .ok_or_else(|| LabError::Internal("factor backtest market window invalid".into()))?;
    let dataset_name = env
        .env
        .market_input("CN", Frequency::D1)
        .map(|binding| binding.dataset().to_string())
        .or_else(|_| {
            env.env.routes.get("1d").cloned().ok_or_else(|| {
                LabError::Internal(
                    "market dataset binding missing (declare [[data.market_inputs]] or [data.routes] \"1d\")".into(),
                )
            })
        })?;
    let dataset = env.env.registry.resolve(&dataset_name).map_err(|error| {
        LabError::Internal(format!("factor backtest market dataset invalid: {error:?}"))
    })?;
    let mut fields = vec![FieldName::new(field)];
    if matches!(basis, PanelPriceBasis::BackwardAdjusted { .. }) {
        fields.push(FieldName::new("adj_factor"));
    }
    let panel_inputs = instruments
        .iter()
        .map(|instrument| PanelInput::new(dataset, *instrument, fields.clone()))
        .collect::<Vec<_>>();
    let (as_of, ctx) = research_panel_query(research_ctx)?;
    let spec = PanelSpec::try_new(
        &env.env.registry,
        &env.env.symbol_ids,
        "CN".into(),
        panel_inputs,
        vec![FieldName::new(field)],
        window,
        as_of,
        Frequency::D1,
        None,
        alfars_data::Usage::Research,
        basis,
    )
    .map_err(|error| LabError::Internal(format!("factor {field} panel spec invalid: {error:?}")))?;
    let panel = env
        .factor_panel(&ctx, calendar, &spec, Some(allocation_budget_bytes))
        .map_err(|mut error| {
            if let DataError::PriceUnavailable { reason } = &mut error {
                for id in instruments {
                    if let Some(sym) = env.env.symbol_ids.get(&id.as_u64()) {
                        let needle = format!("InstrumentId({})", id.as_u64());
                        if reason.contains(&needle) {
                            *reason = reason.replace(&needle, &format!("{sym} ({needle})"));
                        }
                    }
                }
            }
            data_resource_error(&format!("factor {field} panel assembly failed"), error)
        })?;
    if panel.dates() != dates || panel.instruments() != instruments {
        return Err(LabError::Internal(format!(
            "factor {field} panel axes do not match FactorRun"
        )));
    }
    let version = FactorPanelLineage::from_runtime(
        panel.version(),
        panel.dates(),
        panel.instruments(),
        &env.env.registry,
        "1d",
        participation_fingerprint,
        Some(methodology_version.into()),
    )
    .map_err(|error| {
        LabError::Internal(format!("factor {field} stable version failed: {error:?}"))
    })?;
    Ok(MarketRolePanel {
        core: panel.core().clone(),
        version,
    })
}

// ---------------------------------------------------------------------------
// Wire-Identical Core Lineage & `FactorValueRecord` (Zero Quarantined Imports)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NamedDataRevision {
    pub schema_major: u32,
    pub schema_minor: u32,
    pub fingerprint: String,
    pub created_at_micros: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NamedDataVersion {
    pub dataset: String,
    pub schema_major: u32,
    pub schema_minor: u32,
    pub fingerprint: String,
    pub created_at_micros: u64,
    pub predecessors: Vec<NamedDataRevision>,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NamedPanelInputLineage {
    pub instrument: u64,
    pub fields: Vec<String>,
    pub version: NamedDataVersion,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum StableUniverseVersion {
    Published { version: NamedDataVersion },
    ExplicitContract { fingerprint: String },
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StableCalendarLineage {
    pub source: String,
    pub market: String,
    pub kind: String,
    pub version: String,
    pub published_at_micros: u64,
    pub rule_schema: String,
    pub content_fingerprint: String,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum StablePriceBasis {
    Raw,
    BackwardAdjusted { anchor: String },
}

fn deserialize_present_json_object<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<serde_json::Value>, D::Error> {
    let val = <serde_json::Value as serde::Deserialize>::deserialize(deserializer)?;
    if val.is_null() {
        return Err(serde::de::Error::custom(
            "security_code_history must not be null when present",
        ));
    }
    Ok(Some(val))
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StablePanelVersion {
    pub schema_version: String,
    pub fields: Vec<String>,
    pub inputs: Vec<NamedPanelInputLineage>,
    pub as_of_micros: u64,
    pub calendar: StableCalendarLineage,
    pub universe: Option<StableUniverseVersion>,
    pub price_basis: StablePriceBasis,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_present_json_object"
    )]
    pub security_code_history: Option<serde_json::Value>,
    pub fingerprint: String,
}

/// Wire-identical mirror of `SourceRevision` for `FactorPanelLineage`.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct FactorSourceRevision {
    pub(crate) dataset_key: String,
    pub(crate) sequence: u64,
    #[serde(default)]
    pub(crate) predecessor_fingerprint: Option<String>,
    pub(crate) source_schema_major: u32,
    pub(crate) source_schema_minor: u32,
    pub(crate) created_at_micros: u64,
    pub(crate) content_fingerprint: String,
}

/// Wire-identical mirror of `SourceVersion` for `FactorPanelLineage`.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct FactorSourceVersion {
    pub(crate) role: String,
    pub(crate) current: FactorSourceRevision,
    pub(crate) predecessors: Vec<FactorSourceRevision>,
    pub(crate) lineage_fingerprint: String,
}

impl FactorSourceVersion {
    pub(crate) fn from_runtime(
        role: impl Into<String>,
        version: &DataVersion,
        registry: &DatasetRegistry,
    ) -> Result<Self, DataError> {
        let role = role.into();
        if role.trim().is_empty() {
            return Err(record_error("source role must be non-empty"));
        }
        let dataset_key = registry.panel_metadata(&version.dataset)?.name.to_string();
        let mut chain = Vec::new();
        let mut cursor = Some(version);
        while let Some(item) = cursor {
            if item.dataset != version.dataset {
                return Err(record_error("source predecessor chain crosses dataset"));
            }
            chain.push(item);
            cursor = item.supersedes.as_deref();
        }
        chain.reverse();
        let mut revisions: Vec<FactorSourceRevision> = Vec::with_capacity(chain.len());
        for (sequence, item) in chain.into_iter().enumerate() {
            revisions.push(FactorSourceRevision {
                dataset_key: dataset_key.clone(),
                sequence: sequence as u64,
                predecessor_fingerprint: sequence
                    .checked_sub(1)
                    .map(|previous| revisions[previous].content_fingerprint.clone()),
                source_schema_major: item.schema.major,
                source_schema_minor: item.schema.minor,
                created_at_micros: item.created_at.micros(),
                content_fingerprint: item.fingerprint.clone(),
            });
        }
        let current = revisions
            .pop()
            .ok_or_else(|| record_error("source version chain is empty"))?;
        let predecessors = revisions.into_iter().rev().collect::<Vec<_>>();
        let mut wire = Self {
            role,
            current,
            predecessors,
            lineage_fingerprint: String::new(),
        };
        wire.lineage_fingerprint =
            record_hash(&(wire.role.as_str(), &wire.current, &wire.predecessors))?;
        Ok(wire)
    }
}

/// Wire-identical mirror of `StableCalendarVersion`.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct FactorCalendarVersion {
    pub(crate) source_name: String,
    pub(crate) market: String,
    pub(crate) calendar_kind: String,
    pub(crate) version_code: String,
    pub(crate) published_at_micros: u64,
    pub(crate) rule_schema: String,
    pub(crate) content_fingerprint: String,
}

impl FactorCalendarVersion {
    pub(crate) fn from_lineage(lineage: &PanelCalendarLineage) -> Self {
        Self {
            source_name: lineage.source().to_string(),
            market: lineage.market().to_string(),
            calendar_kind: match lineage.kind() {
                CalendarKind::Trading => "trading",
                CalendarKind::Publication => "publication",
                CalendarKind::ConnectChannel => "connect_channel",
            }
            .to_string(),
            version_code: match lineage.version() {
                CalendarVersion::Official => "official",
                CalendarVersion::Forecast => "forecast",
            }
            .to_string(),
            published_at_micros: lineage.published_at().micros(),
            rule_schema: lineage.rule_schema().to_string(),
            content_fingerprint: lineage.content_fingerprint().to_string(),
        }
    }

    pub(crate) fn from_stable_calendar(cal: &StableCalendarLineage) -> Self {
        Self {
            source_name: cal.source.clone(),
            market: cal.market.clone(),
            calendar_kind: cal.kind.clone(),
            version_code: cal.version.clone(),
            published_at_micros: cal.published_at_micros,
            rule_schema: cal.rule_schema.clone(),
            content_fingerprint: cal.content_fingerprint.clone(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub(crate) enum FactorUniverseVersion {
    Published { source: FactorSourceVersion },
    ExplicitContract { contract_fingerprint: String },
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub(crate) enum FactorPanelPriceBasis {
    Raw,
    BackwardAdjusted { anchor: String },
    UnitlessFactor,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct FactorPanelInputVersion {
    pub(crate) instrument: InstrumentId,
    pub(crate) fields: Vec<String>,
    pub(crate) source: FactorSourceVersion,
}

/// Core wire-identical canonical panel lineage carrier decoupling core
/// `FactorValueRecord` from quarantined `StablePanelVersion`
/// while preserving byte-exact JSON serialization and deterministic fingerprints.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorPanelLineage {
    pub schema_version: String,
    pub market: String,
    pub frequency_code: String,
    pub fields: Vec<String>,
    pub dates: Vec<TradingDate>,
    pub instruments: Vec<InstrumentId>,
    pub(crate) inputs: Vec<FactorPanelInputVersion>,
    pub as_of_micros: u64,
    pub(crate) calendar: FactorCalendarVersion,
    pub(crate) universe: Option<FactorUniverseVersion>,
    #[serde(default)]
    pub participation_fingerprint: Option<String>,
    pub(crate) price_basis: FactorPanelPriceBasis,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_present_json_object"
    )]
    pub security_code_history: Option<serde_json::Value>,
    #[serde(default)]
    pub methodology_version: Option<String>,
    pub fingerprint: String,
}

impl FactorPanelLineage {
    pub fn validate_code_history(&self) -> Result<(), DataError> {
        match (&self.security_code_history, self.schema_version.as_str()) {
            (None, "panel-version.v1" | "stable-panel-version.v1") => Ok(()),
            (Some(context), "panel-version.v2") => {
                let source_ok = context
                    .get("source_name")
                    .and_then(serde_json::Value::as_str)
                    == Some(self.calendar.source_name.as_str());
                let cutoff_ok = context
                    .get("run_cutoff_micros")
                    .and_then(serde_json::Value::as_u64)
                    == Some(self.as_of_micros);
                if !source_ok || !cutoff_ok {
                    return Err(record_error(
                        "stable panel code-history context/source/cutoff/axis mismatch",
                    ));
                }
                Ok(())
            }
            _ => Err(record_error(
                "stable panel schema/code-history context mismatch",
            )),
        }
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors runtime panel version construction arguments exactly"
    )]
    pub fn from_runtime(
        version: &PanelVersion,
        dates: &[TradingDate],
        instruments: &[InstrumentId],
        registry: &DatasetRegistry,
        frequency_code: &str,
        participation_fingerprint: Option<String>,
        methodology_version: Option<String>,
    ) -> Result<Self, DataError> {
        if frequency_code != alfars_data::catalog_frequency_label(version.frequency()) {
            return Err(record_error(
                "strict panel wire frequency_code does not match the panel frequency",
            ));
        }
        let mut inputs = version
            .inputs()
            .iter()
            .map(|input| {
                let fields = input
                    .fields()
                    .iter()
                    .map(|field| field.as_str().to_string())
                    .collect::<Vec<_>>();
                Ok(FactorPanelInputVersion {
                    instrument: input.instrument(),
                    source: FactorSourceVersion::from_runtime(
                        fields.join("+"),
                        input.version(),
                        registry,
                    )?,
                    fields,
                })
            })
            .collect::<Result<Vec<_>, DataError>>()?;
        inputs.sort_by(|left, right| {
            (left.instrument, left.fields.as_slice())
                .cmp(&(right.instrument, right.fields.as_slice()))
        });
        let universe = match version.universe() {
            None => None,
            Some(PoolSnapshotVersion::Published(source)) => {
                Some(FactorUniverseVersion::Published {
                    source: FactorSourceVersion::from_runtime(
                        "universe_membership",
                        source,
                        registry,
                    )?,
                })
            }
            Some(PoolSnapshotVersion::ExplicitContract { fingerprint }) => {
                Some(FactorUniverseVersion::ExplicitContract {
                    contract_fingerprint: fingerprint.clone(),
                })
            }
        };
        let price_basis = match version.price_basis() {
            PanelPriceBasis::Raw => FactorPanelPriceBasis::Raw,
            PanelPriceBasis::BackwardAdjusted {
                anchor: AdjustmentAnchor::FirstValid,
            } => FactorPanelPriceBasis::BackwardAdjusted {
                anchor: "first_valid".into(),
            },
            PanelPriceBasis::BackwardAdjusted {
                anchor: AdjustmentAnchor::Cumulative,
            } => FactorPanelPriceBasis::BackwardAdjusted {
                anchor: "cumulative".into(),
            },
        };
        let security_code_history = match version.security_code_history() {
            Some(snap) => Some(serde_json::to_value(snap).map_err(|e| {
                record_error(format!("security_code_history serialization failed: {e}"))
            })?),
            None => None,
        };
        Ok(Self {
            schema_version: if security_code_history.is_some() {
                "panel-version.v2"
            } else {
                "panel-version.v1"
            }
            .into(),
            market: version.calendar().market().to_string(),
            frequency_code: frequency_code.into(),
            fields: version
                .fields()
                .iter()
                .map(|field| field.as_str().to_string())
                .collect(),
            dates: dates.to_vec(),
            instruments: instruments.to_vec(),
            inputs,
            as_of_micros: version.as_of().micros(),
            calendar: FactorCalendarVersion::from_lineage(version.calendar()),
            universe,
            participation_fingerprint,
            price_basis,
            security_code_history,
            methodology_version,
            fingerprint: version.fingerprint().to_string(),
        })
    }
}

/// Wire-identical revision entry for `FactorValueProvenance`.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorRevisionEntryWire {
    pub sequence: u64,
    pub reason: RevisionReason,
}

/// Wire-identical revision chain for `FactorValueProvenance` (identical SHA-256
/// domain `b"alfars.factor-revision-chain\0"` and JSON layout).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorRevisionChainWire {
    pub entries: Vec<FactorRevisionEntryWire>,
    pub deterministic_fingerprint: String,
}

fn revision_reason_tag(reason: RevisionReason) -> u16 {
    match reason {
        RevisionReason::Initial => 1,
        RevisionReason::ImplementationChange => 2,
        RevisionReason::UpstreamDataChange => 3,
        RevisionReason::ParameterChange => 4,
        RevisionReason::MarketReparameterized => 5,
    }
}

impl FactorRevisionChainWire {
    pub(crate) fn from_version(version: &FactorVersion) -> Result<Self, DataError> {
        let mut reverse = Vec::new();
        let mut cursor = Some(version);
        while let Some(current) = cursor {
            reverse.push(FactorRevisionEntryWire {
                sequence: u64::try_from(current.seq)
                    .map_err(|_| record_error("factor revision sequence overflow"))?,
                reason: current.reason,
            });
            cursor = current.supersedes.as_deref();
        }
        reverse.reverse();
        Self::from_entries(reverse)
    }

    pub fn validate(&self) -> Result<(), DataError> {
        let recomputed = Self::from_entries(self.entries.clone())?;
        if self != &recomputed {
            return Err(record_error("factor revision chain fingerprint mismatch"));
        }
        Ok(())
    }

    fn from_entries(entries: Vec<FactorRevisionEntryWire>) -> Result<Self, DataError> {
        if entries.is_empty() {
            return Err(record_error("factor revision chain must be nonempty"));
        }
        for (index, entry) in entries.iter().enumerate() {
            let expected = u64::try_from(index + 1)
                .map_err(|_| record_error("factor revision sequence overflow"))?;
            if entry.sequence != expected {
                return Err(record_error("factor revision chain must be contiguous"));
            }
            if (expected == 1) != (entry.reason == RevisionReason::Initial) {
                return Err(record_error(
                    "only the first factor revision may use Initial reason",
                ));
            }
        }
        let mut buf = b"alfars.factor-revision-chain\0".to_vec();
        let len_u64 =
            u64::try_from(entries.len()).map_err(|_| record_error("revision len overflow"))?;
        buf.extend_from_slice(&len_u64.to_be_bytes());
        for entry in &entries {
            buf.extend_from_slice(&entry.sequence.to_be_bytes());
            buf.extend_from_slice(&revision_reason_tag(entry.reason).to_be_bytes());
        }
        let deterministic_fingerprint = Sha256Hasher::digest_hex(&buf);
        Ok(Self {
            entries,
            deterministic_fingerprint,
        })
    }
}

pub(super) fn record_error(reason: impl Into<String>) -> DataError {
    DataError::Internal {
        reason: reason.into(),
    }
}

pub(crate) fn record_hash<T: serde::Serialize>(value: &T) -> Result<String, DataError> {
    let mut sink = alfars_core::codec::canonical_json::Sha256Sink::new();
    serde_json::to_writer(&mut sink, value)
        .map_err(|error| record_error(format!("record hash serialization failed: {error}")))?;
    let (_, digest) = sink.finish();
    Ok(digest.iter().map(|byte| format!("{byte:02x}")).collect())
}

#[inline]
fn splitmix64_panel(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn missing_tag(m: Option<&MissingReason>) -> u64 {
    match m {
        None => 0,
        Some(MissingReason::Missing) => 1,
        Some(MissingReason::NotTradable) => 2,
        Some(MissingReason::Zero) => 3,
        Some(MissingReason::NotInUniverse) => 4,
    }
}

/// Fast, deterministic, zero-JSON 128-bit binary digest over a `PanelWire`.
pub fn fast_panel_wire_digest(panel: &PanelWire) -> String {
    let mut h1 = splitmix64_panel(
        (panel.channel_count as u64)
            ^ (panel.dates.len() as u64).rotate_left(16)
            ^ (panel.instruments.len() as u64).rotate_left(36),
    );
    let mut h2 = splitmix64_panel(0x517c_c1b7_2722_0a95 ^ (panel.values.len() as u64));
    for &b in panel.schema_version.as_bytes() {
        h1 = splitmix64_panel(h1 ^ u64::from(b));
    }
    for &b in panel.layout.as_bytes() {
        h2 = splitmix64_panel(h2 ^ u64::from(b));
    }
    for d in &panel.dates {
        let v = d.days();
        h1 = splitmix64_panel(h1 ^ v);
        h2 = h2.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ v.rotate_left(11);
    }
    for inst in &panel.instruments {
        h1 = splitmix64_panel(h1 ^ inst.0);
        h2 = h2.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ inst.0.rotate_left(17);
    }
    for (val, miss) in panel.values.iter().zip(panel.missing.iter()) {
        let tag = missing_tag(miss.as_ref());
        let bits = match val {
            Some(v) if v.is_finite() => {
                if *v == 0.0 {
                    0_u64
                } else {
                    v.to_bits()
                }
            }
            _ => 0x7ff8_0000_0000_0000_u64,
        };
        h1 = splitmix64_panel(h1 ^ bits ^ tag.rotate_left(56));
        h2 = splitmix64_panel(h2.rotate_left(7) ^ bits.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ tag);
    }
    let hi = splitmix64_panel(h1 ^ h2.rotate_left(29));
    let lo = splitmix64_panel(h2 ^ h1.rotate_left(13));
    format!("pw128:{hi:016x}{lo:016x}")
}

pub(super) fn lag_panel_core_to_wire(panel: &PanelCore) -> Result<PanelWire, DataError> {
    let dates = panel.dates();
    let instruments = panel.instruments();
    let n_dates = dates.len();
    let n_inst = instruments.len();
    let cells = n_dates
        .checked_mul(n_inst)
        .ok_or_else(|| record_error("factor lag panel shape overflow"))?;
    let src_vals = panel
        .channel_values(0)
        .map_err(|e| record_error(format!("factor lag channel values: {e:?}")))?;
    let src_miss = panel
        .channel_missing(0)
        .map_err(|e| record_error(format!("factor lag channel missing: {e:?}")))?;
    if n_dates == 0 || n_inst == 0 || src_vals.len() != cells || src_miss.len() != cells {
        return Err(record_error(
            "factor lag requires one non-empty, shape-valid channel",
        ));
    }
    let mut values = Vec::with_capacity(cells);
    let mut missing = Vec::with_capacity(cells);
    for m in &src_miss[..n_inst] {
        values.push(None);
        if matches!(m, Some(MissingReason::NotInUniverse)) {
            missing.push(Some(MissingReason::NotInUniverse));
        } else {
            missing.push(Some(MissingReason::Missing));
        }
    }
    let copy_len = cells - n_inst;
    for (&v, m) in src_vals[..copy_len].iter().zip(&src_miss[..copy_len]) {
        if m.is_none() && v.is_finite() {
            values.push(Some(v));
            missing.push(None);
        } else {
            values.push(None);
            missing.push(m.clone().or(Some(MissingReason::Missing)));
        }
    }
    Ok(PanelWire {
        schema_version: "panel.v1".to_string(),
        layout: "channel_date_instrument_c".to_string(),
        channel_count: 1,
        dates: dates.to_vec(),
        instruments: instruments.to_vec(),
        values,
        missing,
    })
}

impl NamedDataVersion {
    fn from_version(version: &DataVersion, registry: &DatasetRegistry) -> Result<Self, DataError> {
        let metadata = registry.panel_metadata(&version.dataset)?;
        let mut predecessors = Vec::new();
        let mut cursor = version.supersedes.as_deref();
        while let Some(predecessor) = cursor {
            if predecessor.dataset != version.dataset {
                return Err(record_error(
                    "DataVersion predecessor chain crosses dataset identity",
                ));
            }
            predecessors.push(NamedDataRevision {
                schema_major: predecessor.schema.major,
                schema_minor: predecessor.schema.minor,
                fingerprint: predecessor.fingerprint.clone(),
                created_at_micros: predecessor.created_at.micros(),
            });
            cursor = predecessor.supersedes.as_deref();
        }
        Ok(Self {
            dataset: metadata.name.to_string(),
            schema_major: version.schema.major,
            schema_minor: version.schema.minor,
            fingerprint: version.fingerprint.clone(),
            created_at_micros: version.created_at.micros(),
            predecessors,
        })
    }

    fn try_into_version(&self, registry: &DatasetRegistry) -> Result<DataVersion, DataError> {
        if self.dataset.is_empty() || self.fingerprint.is_empty() {
            return Err(record_error(
                "named data version requires non-empty dataset and fingerprint",
            ));
        }
        let dataset = registry.resolve(&self.dataset)?;
        let mut newer_created_at = self.created_at_micros;
        for predecessor in &self.predecessors {
            if predecessor.fingerprint.is_empty() {
                return Err(record_error(
                    "named data predecessor fingerprint must be non-empty",
                ));
            }
            if predecessor.created_at_micros > newer_created_at {
                return Err(record_error(
                    "named data predecessors must run from immediate predecessor to oldest",
                ));
            }
            newer_created_at = predecessor.created_at_micros;
        }
        let mut supersedes = None;
        for predecessor in self.predecessors.iter().rev() {
            supersedes = Some(Box::new(DataVersion {
                dataset,
                schema: SchemaVersion {
                    major: predecessor.schema_major,
                    minor: predecessor.schema_minor,
                },
                fingerprint: predecessor.fingerprint.clone(),
                created_at: Timestamp::from_micros(predecessor.created_at_micros),
                supersedes,
            }));
        }
        Ok(DataVersion {
            dataset,
            schema: SchemaVersion {
                major: self.schema_major,
                minor: self.schema_minor,
            },
            fingerprint: self.fingerprint.clone(),
            created_at: Timestamp::from_micros(self.created_at_micros),
            supersedes,
        })
    }
}

impl StableCalendarLineage {
    pub(crate) fn from_lineage(lineage: &PanelCalendarLineage) -> Self {
        Self {
            source: lineage.source().to_string(),
            market: lineage.market().to_string(),
            kind: match lineage.kind() {
                CalendarKind::Trading => "trading",
                CalendarKind::Publication => "publication",
                CalendarKind::ConnectChannel => "connect_channel",
            }
            .to_string(),
            version: match lineage.version() {
                CalendarVersion::Official => "official",
                CalendarVersion::Forecast => "forecast",
            }
            .to_string(),
            published_at_micros: lineage.published_at().micros(),
            rule_schema: lineage.rule_schema().to_string(),
            content_fingerprint: lineage.content_fingerprint().to_string(),
        }
    }

    fn try_into_lineage(&self) -> Result<PanelCalendarLineage, DataError> {
        if self.source.is_empty()
            || self.market.is_empty()
            || self.rule_schema.is_empty()
            || self.content_fingerprint.is_empty()
        {
            return Err(record_error(
                "panel calendar lineage fields must be non-empty",
            ));
        }
        if self.kind != "trading" {
            return Err(record_error("panel calendar lineage kind must be trading"));
        }
        let version = match self.version.as_str() {
            "official" => CalendarVersion::Official,
            "forecast" => CalendarVersion::Forecast,
            other => {
                return Err(record_error(format!(
                    "unsupported panel calendar version {other:?}",
                )));
            }
        };
        Ok(PanelCalendarLineage {
            source: self.source.clone(),
            market: self.market.clone(),
            kind: CalendarKind::Trading,
            version,
            published_at: Timestamp::from_micros(self.published_at_micros),
            rule_schema: self.rule_schema.clone(),
            content_fingerprint: self.content_fingerprint.clone(),
        })
    }
}

impl StablePriceBasis {
    fn from_basis(basis: PanelPriceBasis) -> Self {
        match basis {
            PanelPriceBasis::Raw => Self::Raw,
            PanelPriceBasis::BackwardAdjusted {
                anchor: AdjustmentAnchor::FirstValid,
            } => Self::BackwardAdjusted {
                anchor: "first_valid".to_string(),
            },
            PanelPriceBasis::BackwardAdjusted {
                anchor: AdjustmentAnchor::Cumulative,
            } => Self::BackwardAdjusted {
                anchor: "cumulative".to_string(),
            },
        }
    }

    fn try_into_basis(&self) -> Result<PanelPriceBasis, DataError> {
        match self {
            Self::Raw => Ok(PanelPriceBasis::Raw),
            Self::BackwardAdjusted { anchor } if anchor == "first_valid" => {
                Ok(PanelPriceBasis::BackwardAdjusted {
                    anchor: AdjustmentAnchor::FirstValid,
                })
            }
            Self::BackwardAdjusted { anchor } if anchor == "cumulative" => {
                Ok(PanelPriceBasis::BackwardAdjusted {
                    anchor: AdjustmentAnchor::Cumulative,
                })
            }
            Self::BackwardAdjusted { anchor } => Err(record_error(format!(
                "unsupported backward-adjustment anchor {anchor:?}",
            ))),
        }
    }
}

impl StablePanelVersion {
    pub(super) fn validate_code_history(&self) -> Result<(), DataError> {
        match (&self.security_code_history, self.schema_version.as_str()) {
            (None, "panel-version.v1") => Ok(()),
            (Some(context), "panel-version.v2") => {
                let source_ok = context
                    .get("source_name")
                    .and_then(serde_json::Value::as_str)
                    == Some(self.calendar.source.as_str());
                let cutoff_ok = context
                    .get("run_cutoff_micros")
                    .and_then(serde_json::Value::as_u64)
                    == Some(self.as_of_micros);
                if !source_ok || !cutoff_ok {
                    return Err(record_error(
                        "panel version code-history context/source/cutoff mismatch",
                    ));
                }
                Ok(())
            }
            _ => Err(record_error(
                "panel version schema/code-history context mismatch",
            )),
        }
    }

    pub fn from_version(
        version: &PanelVersion,
        registry: &DatasetRegistry,
    ) -> Result<Self, DataError> {
        let mut inputs = version
            .inputs()
            .iter()
            .map(|input| {
                Ok(NamedPanelInputLineage {
                    instrument: input.instrument().as_u64(),
                    fields: input
                        .fields()
                        .iter()
                        .map(|field| field.as_str().to_string())
                        .collect(),
                    version: NamedDataVersion::from_version(input.version(), registry)?,
                })
            })
            .collect::<Result<Vec<_>, DataError>>()?;
        inputs.sort_by(|left, right| {
            (
                left.instrument,
                left.version.dataset.as_str(),
                left.fields.as_slice(),
                left.version.schema_major,
                left.version.schema_minor,
                left.version.fingerprint.as_str(),
                left.version.created_at_micros,
            )
                .cmp(&(
                    right.instrument,
                    right.version.dataset.as_str(),
                    right.fields.as_slice(),
                    right.version.schema_major,
                    right.version.schema_minor,
                    right.version.fingerprint.as_str(),
                    right.version.created_at_micros,
                ))
        });
        let universe = match version.universe() {
            None => None,
            Some(PoolSnapshotVersion::Published(input)) => Some(StableUniverseVersion::Published {
                version: NamedDataVersion::from_version(input, registry)?,
            }),
            Some(PoolSnapshotVersion::ExplicitContract { fingerprint }) => {
                Some(StableUniverseVersion::ExplicitContract {
                    fingerprint: fingerprint.clone(),
                })
            }
        };
        let security_code_history = match version.security_code_history() {
            Some(snap) => Some(serde_json::to_value(snap).map_err(|e| {
                record_error(format!("security_code_history serialization failed: {e}"))
            })?),
            None => None,
        };
        Ok(Self {
            schema_version: if security_code_history.is_some() {
                "panel-version.v2"
            } else {
                "panel-version.v1"
            }
            .into(),
            fields: version
                .fields()
                .iter()
                .map(|field| field.as_str().to_string())
                .collect(),
            inputs,
            as_of_micros: version.as_of().micros(),
            calendar: StableCalendarLineage::from_lineage(version.calendar()),
            universe,
            price_basis: StablePriceBasis::from_basis(version.price_basis()),
            security_code_history,
            fingerprint: version.fingerprint().to_string(),
        })
    }

    pub fn try_into_version(
        &self,
        panel: &PanelWire,
        registry: &DatasetRegistry,
    ) -> Result<PanelVersion, DataError> {
        self.try_into_version_inner(panel, registry, true)
    }

    pub fn try_into_version_for_axes(
        &self,
        panel: &PanelWire,
        registry: &DatasetRegistry,
    ) -> Result<PanelVersion, DataError> {
        self.try_into_version_inner(panel, registry, false)
    }

    fn try_into_version_inner(
        &self,
        panel: &PanelWire,
        registry: &DatasetRegistry,
        require_matching_channels: bool,
    ) -> Result<PanelVersion, DataError> {
        self.validate_code_history()?;
        if self.fingerprint.is_empty() {
            return Err(record_error("panel version fingerprint must be non-empty"));
        }
        if !self
            .fields
            .windows(2)
            .all(|pair| pair[0].as_str() < pair[1].as_str())
        {
            return Err(record_error(
                "panel version fields must be strictly sorted and unique",
            ));
        }
        if self.inputs.is_empty()
            || !self.inputs.windows(2).all(|pair| {
                (
                    pair[0].instrument,
                    pair[0].version.dataset.as_str(),
                    pair[0].fields.as_slice(),
                    pair[0].version.schema_major,
                    pair[0].version.schema_minor,
                    pair[0].version.fingerprint.as_str(),
                    pair[0].version.created_at_micros,
                ) < (
                    pair[1].instrument,
                    pair[1].version.dataset.as_str(),
                    pair[1].fields.as_slice(),
                    pair[1].version.schema_major,
                    pair[1].version.schema_minor,
                    pair[1].version.fingerprint.as_str(),
                    pair[1].version.created_at_micros,
                )
            })
        {
            return Err(record_error(
                "panel version inputs must be strictly sorted and unique",
            ));
        }
        let fields: Vec<FieldName> = self
            .fields
            .iter()
            .map(|field| FieldName::new(field.clone()))
            .collect();
        let inputs = self
            .inputs
            .iter()
            .map(|input| {
                let fields = input
                    .fields
                    .iter()
                    .map(|field| FieldName::new(field.clone()))
                    .collect();
                Ok(PanelInputLineage::new(
                    InstrumentId::new(input.instrument),
                    fields,
                    input.version.try_into_version(registry)?,
                ))
            })
            .collect::<Result<Vec<_>, DataError>>()?;
        let universe = match &self.universe {
            None => None,
            Some(StableUniverseVersion::Published { version }) => Some(
                PoolSnapshotVersion::Published(version.try_into_version(registry)?),
            ),
            Some(StableUniverseVersion::ExplicitContract { fingerprint })
                if !fingerprint.is_empty() =>
            {
                Some(PoolSnapshotVersion::ExplicitContract {
                    fingerprint: fingerprint.clone(),
                })
            }
            Some(StableUniverseVersion::ExplicitContract { .. }) => {
                return Err(record_error(
                    "explicit pool contract fingerprint must be non-empty",
                ));
            }
        };
        if require_matching_channels && fields.len() != panel.channel_count {
            return Err(record_error("panel version fields/channel mismatch"));
        }
        let code_history = match &self.security_code_history {
            None => None,
            Some(val) => Some(serde_json::from_value(val.clone()).map_err(|e| {
                record_error(format!("invalid security_code_history payload: {e}"))
            })?),
        };
        let version = PanelVersion::try_new_for_axes_with_code_history(
            registry,
            fields,
            inputs,
            Timestamp::from_micros(self.as_of_micros),
            self.calendar.try_into_lineage()?,
            universe,
            self.price_basis.try_into_basis()?,
            &panel.dates,
            &panel.instruments,
            code_history,
        )?;
        if version.fingerprint() != self.fingerprint {
            return Err(record_error(format!(
                "panel version fingerprint mismatch: declared {}, recomputed {}",
                self.fingerprint,
                version.fingerprint()
            )));
        }
        panel.clone().try_into_core()?;
        Ok(version)
    }
}
