//! Stable Data-owned carriers for strict CPU factor backtests (CR-072a).
//!
//! These types deliberately contain no runtime dataset handles or temporal
//! strategy objects. They are the serialization boundary consumed by Expr,
//! Executor, Lab, and Diag without transferring semantic ownership.

use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;
use std::path::{Path, PathBuf};

use arrow::array::{Array, Float64Array, Int64Array, LargeStringArray, StringArray};
use arrow::record_batch::RecordBatch;
use chrono::Datelike;

use alfars_core::time::{Date, Frequency, TradingDate};

use super::LegacyResearchEnvExt;
use crate::storage::config::AssembledDataEnv;
use crate::storage::sources::tushare::hive::{partition_file, read_parquet};
use crate::{
    AdjustmentAnchor, BoundCalendar, CalendarKind, CalendarVersion, DataError, DataVersion,
    DatasetRegistry, FieldName, InstrumentId, Panel, PanelCalendarLineage, PanelCore,
    PanelInputLineage, PanelPriceBasis, PanelVersion, PanelWire, PoolSnapshotVersion,
    SchemaVersion,
};
use alfars_core::time::Timestamp;

fn state_error(reason: impl Into<String>) -> DataError {
    DataError::Internal {
        reason: reason.into(),
    }
}

fn state_resource(detail: impl Into<String>) -> DataError {
    DataError::ResourceLimit {
        detail: detail.into(),
    }
}

fn state_vec<T>(capacity: usize, name: &str) -> Result<Vec<T>, DataError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(capacity)
        .map_err(|_| state_resource(format!("{name} allocation failed for {capacity} items")))?;
    Ok(values)
}

/// Native state construction bound. The Data materializer additionally reserves
/// its metadata for public and borrowed-lease callers alike. Canonical hashing
/// borrows this owner instead of constructing a second native state.
pub fn daily_tradable_state_native_bound(
    raw_benchmark: &VersionedPanelInput,
) -> Result<usize, DataError> {
    let dates = raw_benchmark.core.dates();
    let instruments = raw_benchmark.core.instruments();
    let cells = dates
        .len()
        .checked_mul(instruments.len())
        .ok_or_else(|| state_resource("daily state shape overflow"))?;
    let required = cells
        .checked_mul(
            std::mem::size_of::<DailyTradableCell>()
                .checked_add(std::mem::size_of::<PublishedLimitCell>())
                .ok_or_else(|| state_error("daily tradable-state cell size overflow"))?,
        )
        .and_then(|value| {
            value.checked_add(
                dates
                    .len()
                    .checked_mul(std::mem::size_of::<DailyCutoff>())?,
            )
        })
        .and_then(|value| value.checked_add(std::mem::size_of::<ListingSnapshot>()))
        .and_then(|value| value.checked_add(raw_benchmark.version.calendar.source_name.len()))
        // The compact PIT observation and lowercase source digest have fixed sizes.
        .and_then(|value| value.checked_add(25 + 64))
        // Whole-day suspension keys and occupied/spare BTree slots.
        .and_then(|value| value.checked_add(instruments.len().checked_mul(256)?))
        // V5's owned dates/symbols and validation's temporary symbol set.
        .and_then(|value| value.checked_add(instruments.len().checked_mul(512)?))
        .and_then(|value| value.checked_add(4096))
        .ok_or_else(|| state_error("daily tradable-state allocation overflow"))?;
    Ok(required)
}

fn daily_state_owner_bound(raw_benchmark: &VersionedPanelInput) -> Result<usize, DataError> {
    let native = daily_tradable_state_native_bound(raw_benchmark)?;
    let metadata =
        alfars_core::codec::canonical_json::canonical_json_exact_len(&raw_benchmark.version)
            .map_err(|error| state_resource(error.to_string()))?
            .checked_mul(8)
            .and_then(|n| n.checked_add(raw_benchmark.core.dates().len().checked_mul(512)?))
            .and_then(|n| n.checked_add(raw_benchmark.core.instruments().len().checked_mul(2048)?))
            .and_then(|n| n.checked_add(1024 * 1024))
            .ok_or_else(|| state_resource("daily state metadata allocation overflow"))?;
    native
        .checked_add(metadata)
        .ok_or_else(|| state_resource("daily state owner allocation overflow"))
}

struct PayloadHashWriter(Sha256);
impl std::io::Write for PayloadHashWriter {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.update(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn payload_hash<T: serde::Serialize>(value: &T) -> Result<String, DataError> {
    let mut writer = PayloadHashWriter(Sha256::new());
    serde_json::to_writer(&mut writer, value)
        .map_err(|error| state_error(format!("stable wire serialization failed: {error}")))?;
    Ok(format!("{:x}", writer.0.finalize()))
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SourceRevision {
    pub dataset_key: String,
    pub sequence: u64,
    #[serde(default)]
    pub predecessor_fingerprint: Option<String>,
    pub source_schema_major: u32,
    pub source_schema_minor: u32,
    pub created_at_micros: u64,
    pub content_fingerprint: String,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SourceVersion {
    pub role: String,
    pub current: SourceRevision,
    pub predecessors: Vec<SourceRevision>,
    pub lineage_fingerprint: String,
}

impl SourceVersion {
    pub fn from_runtime(
        role: impl Into<String>,
        version: &DataVersion,
        registry: &DatasetRegistry,
    ) -> Result<Self, DataError> {
        let role = role.into();
        if role.trim().is_empty() {
            return Err(state_error("source role must be non-empty"));
        }
        let dataset_key = registry.panel_metadata(&version.dataset)?.name.to_string();
        let mut chain = Vec::new();
        let mut cursor = Some(version);
        while let Some(item) = cursor {
            if item.dataset != version.dataset {
                return Err(state_error("source predecessor chain crosses dataset"));
            }
            chain.push(item);
            cursor = item.supersedes.as_deref();
        }
        chain.reverse();
        let mut revisions: Vec<SourceRevision> = Vec::with_capacity(chain.len());
        for (sequence, item) in chain.into_iter().enumerate() {
            revisions.push(SourceRevision {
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
            .ok_or_else(|| state_error("source version chain is empty"))?;
        let predecessors = revisions.into_iter().rev().collect::<Vec<_>>();
        let mut wire = Self {
            role,
            current,
            predecessors,
            lineage_fingerprint: String::new(),
        };
        wire.lineage_fingerprint =
            payload_hash(&(wire.role.as_str(), &wire.current, &wire.predecessors))?;
        Ok(wire)
    }

    fn try_into_runtime(&self, registry: &DatasetRegistry) -> Result<DataVersion, DataError> {
        if self.role.trim().is_empty()
            || self.lineage_fingerprint
                != payload_hash(&(self.role.as_str(), &self.current, &self.predecessors))?
        {
            return Err(state_error("stable source version integrity mismatch"));
        }
        let dataset = registry.resolve(&self.current.dataset_key)?;
        let mut revisions = self.predecessors.iter().rev().collect::<Vec<_>>();
        revisions.push(&self.current);
        let mut previous: Option<DataVersion> = None;
        for (sequence, revision) in revisions.into_iter().enumerate() {
            if revision.dataset_key != self.current.dataset_key
                || revision.sequence != sequence as u64
                || revision.predecessor_fingerprint
                    != previous.as_ref().map(|value| value.fingerprint.clone())
            {
                return Err(state_error("stable source revision chain mismatch"));
            }
            previous = Some(DataVersion {
                dataset,
                schema: SchemaVersion {
                    major: revision.source_schema_major,
                    minor: revision.source_schema_minor,
                },
                fingerprint: revision.content_fingerprint.clone(),
                created_at: Timestamp::from_micros(revision.created_at_micros),
                supersedes: previous.map(Box::new),
            });
        }
        previous.ok_or_else(|| state_error("stable source revision chain is empty"))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StableCalendarVersion {
    pub source_name: String,
    pub market: String,
    pub calendar_kind: String,
    pub version_code: String,
    pub published_at_micros: u64,
    pub rule_schema: String,
    pub content_fingerprint: String,
}

impl StableCalendarVersion {
    pub fn from_bound(calendar: &BoundCalendar) -> Self {
        let lineage = calendar.lineage();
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

    pub fn from_panel(version: &PanelVersion) -> Self {
        let lineage = version.calendar();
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
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum StableUniverseVersion {
    Published { source: SourceVersion },
    ExplicitContract { contract_fingerprint: String },
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum StablePriceBasis {
    Raw,
    BackwardAdjusted { anchor: String },
    UnitlessFactor,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StablePanelInputVersion {
    pub instrument: InstrumentId,
    pub fields: Vec<String>,
    pub source: SourceVersion,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StablePanelVersion {
    pub schema_version: String,
    pub market: String,
    pub frequency_code: String,
    pub fields: Vec<String>,
    pub dates: Vec<TradingDate>,
    pub instruments: Vec<InstrumentId>,
    pub inputs: Vec<StablePanelInputVersion>,
    pub as_of_micros: u64,
    pub calendar: StableCalendarVersion,
    pub universe: Option<StableUniverseVersion>,
    #[serde(default)]
    pub participation_fingerprint: Option<String>,
    pub price_basis: StablePriceBasis,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "super::security_code_history::deserialize_present_snapshot"
    )]
    pub security_code_history: Option<super::SecurityCodeHistorySnapshot>,
    #[serde(default)]
    pub methodology_version: Option<String>,
    pub fingerprint: String,
}

impl StablePanelVersion {
    pub fn validate_code_history(&self) -> Result<(), DataError> {
        match (&self.security_code_history, self.schema_version.as_str()) {
            (None, "panel-version.v1") => Ok(()),
            (Some(context), "panel-version.v2") => {
                context.validate()?;
                if context.source_name() != self.calendar.source_name
                    || context.run_cutoff_micros() != self.as_of_micros
                    || context.profiles().iter().any(|profile| {
                        self.instruments
                            .contains(&crate::storage::sources::stable_instrument_id(
                                profile.previous_symbol(),
                            ))
                    })
                {
                    return Err(state_error(
                        "stable panel code-history context/source/cutoff/axis mismatch",
                    ));
                }
                Ok(())
            }
            _ => Err(state_error(
                "stable panel schema/code-history context mismatch",
            )),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_runtime(
        version: &PanelVersion,
        dates: &[TradingDate],
        instruments: &[InstrumentId],
        registry: &DatasetRegistry,
        frequency_code: &str,
        participation_fingerprint: Option<String>,
        methodology_version: Option<String>,
    ) -> Result<Self, DataError> {
        // CR-201: the wire frequency is the runtime panel's own frequency
        // label. D1 keeps its pre-CR-201 "1d" identity; Q1 is admitted only
        // through a Q1 panel version (never as a relabel of D1).
        if frequency_code != crate::schema::canonical::catalog_frequency_label(version.frequency())
        {
            return Err(state_error(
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
                Ok(StablePanelInputVersion {
                    instrument: input.instrument(),
                    source: SourceVersion::from_runtime(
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
                Some(StableUniverseVersion::Published {
                    source: SourceVersion::from_runtime("universe_membership", source, registry)?,
                })
            }
            Some(PoolSnapshotVersion::ExplicitContract { fingerprint }) => {
                Some(StableUniverseVersion::ExplicitContract {
                    contract_fingerprint: fingerprint.clone(),
                })
            }
        };
        let price_basis = match version.price_basis() {
            PanelPriceBasis::Raw => StablePriceBasis::Raw,
            PanelPriceBasis::BackwardAdjusted {
                anchor: AdjustmentAnchor::FirstValid,
            } => StablePriceBasis::BackwardAdjusted {
                anchor: "first_valid".into(),
            },
            PanelPriceBasis::BackwardAdjusted {
                anchor: AdjustmentAnchor::Cumulative,
            } => StablePriceBasis::BackwardAdjusted {
                anchor: "cumulative".into(),
            },
        };
        Ok(Self {
            schema_version: if version.security_code_history().is_some() {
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
            calendar: StableCalendarVersion::from_panel(version),
            universe,
            participation_fingerprint,
            price_basis,
            security_code_history: version.security_code_history().cloned(),
            methodology_version,
            fingerprint: version.fingerprint().to_string(),
        })
    }

    /// Rebuilds the runtime Data-owned panel from its closed stable owner.
    /// This is the Mine checkpoint replay path: no current Data resolution is
    /// consulted beyond mapping the persisted dataset key to its registered
    /// handle and verifying the complete version fingerprint.
    pub fn try_into_panel(
        &self,
        wire: &PanelWire,
        registry: &DatasetRegistry,
    ) -> Result<Panel, DataError> {
        if self.fields.len() != wire.channel_count {
            return Err(state_error("stable panel replay channel mismatch"));
        }
        let version = self.try_into_version_for_axes(&wire.dates, &wire.instruments, registry)?;
        let core = wire.clone().try_into_core()?;
        Panel::try_new(core, Vec::new(), version)
    }

    pub fn try_into_version_for_axes(
        &self,
        dates: &[TradingDate],
        instruments: &[InstrumentId],
        registry: &DatasetRegistry,
    ) -> Result<PanelVersion, DataError> {
        self.validate_code_history()?;
        if self.market != "CN"
            || !matches!(self.frequency_code.as_str(), "1d" | "1q")
            || self.fields.is_empty()
            || self.dates != dates
            || self.instruments != instruments
            || self.inputs.len() != instruments.len()
        {
            return Err(state_error("stable panel replay shape mismatch"));
        }
        let fields = self.fields.iter().map(FieldName::new).collect::<Vec<_>>();
        let inputs = self
            .inputs
            .iter()
            .map(|input| {
                Ok(PanelInputLineage::new(
                    input.instrument,
                    input.fields.iter().map(FieldName::new).collect(),
                    input.source.try_into_runtime(registry)?,
                ))
            })
            .collect::<Result<Vec<_>, DataError>>()?;
        let calendar = PanelCalendarLineage {
            source: self.calendar.source_name.clone(),
            market: self.calendar.market.clone(),
            kind: match self.calendar.calendar_kind.as_str() {
                "trading" => CalendarKind::Trading,
                "publication" => CalendarKind::Publication,
                "connect_channel" => CalendarKind::ConnectChannel,
                _ => return Err(state_error("unknown stable calendar kind")),
            },
            version: match self.calendar.version_code.as_str() {
                "official" => CalendarVersion::Official,
                "forecast" => CalendarVersion::Forecast,
                _ => return Err(state_error("unknown stable calendar version")),
            },
            published_at: Timestamp::from_micros(self.calendar.published_at_micros),
            rule_schema: self.calendar.rule_schema.clone(),
            content_fingerprint: self.calendar.content_fingerprint.clone(),
        };
        let universe = match &self.universe {
            None => None,
            Some(StableUniverseVersion::Published { source }) => Some(
                PoolSnapshotVersion::Published(source.try_into_runtime(registry)?),
            ),
            Some(StableUniverseVersion::ExplicitContract {
                contract_fingerprint,
            }) => Some(PoolSnapshotVersion::ExplicitContract {
                fingerprint: contract_fingerprint.clone(),
            }),
        };
        let price_basis = match &self.price_basis {
            StablePriceBasis::Raw => PanelPriceBasis::Raw,
            StablePriceBasis::BackwardAdjusted { anchor } if anchor == "first_valid" => {
                PanelPriceBasis::BackwardAdjusted {
                    anchor: AdjustmentAnchor::FirstValid,
                }
            }
            StablePriceBasis::BackwardAdjusted { anchor } if anchor == "cumulative" => {
                PanelPriceBasis::BackwardAdjusted {
                    anchor: AdjustmentAnchor::Cumulative,
                }
            }
            _ => return Err(state_error("unsupported stable panel price basis")),
        };
        let version = PanelVersion::try_new_for_axes_with_code_history(
            registry,
            fields,
            inputs,
            Timestamp::from_micros(self.as_of_micros),
            calendar,
            universe,
            price_basis,
            dates,
            instruments,
            self.security_code_history.clone(),
        )?;
        // CR-201: the rebuilt runtime version derives its own frequency from
        // the replayed input datasets; the stored label must be exactly that
        // frequency (the Q1 hash suffix then reproduces the fingerprint, and a
        // D1/Q1 relabel fails here before the fingerprint comparison).
        if self.frequency_code
            != crate::schema::canonical::catalog_frequency_label(version.frequency())
        {
            return Err(state_error(
                "stable panel replay frequency does not match the panel",
            ));
        }
        if version.fingerprint() != self.fingerprint {
            return Err(state_error("stable panel replay fingerprint mismatch"));
        }
        Ok(version)
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CalendarAnnualization {
    pub schema_version: String,
    pub frequency_code: String,
    pub periods_per_year: f64,
    pub calendar: StableCalendarVersion,
    pub payload_fingerprint: String,
}

impl CalendarAnnualization {
    pub fn computed_payload_fingerprint(&self) -> Result<String, DataError> {
        payload_hash(&(
            self.schema_version.as_str(),
            self.frequency_code.as_str(),
            self.periods_per_year.to_bits(),
            &self.calendar,
        ))
    }

    #[cfg(test)]
    pub fn legacy_payload_fingerprint_for_test(&self) -> Result<String, DataError> {
        let bytes = serde_json::to_vec(&(
            self.schema_version.as_str(),
            self.frequency_code.as_str(),
            self.periods_per_year.to_bits(),
            &self.calendar,
        ))
        .map_err(|error| state_error(format!("stable wire serialization failed: {error}")))?;
        Ok(format!("{:x}", Sha256::digest(bytes)))
    }

    pub fn validate_integrity(&self) -> Result<(), DataError> {
        if self.schema_version != "calendar-annualization.v1"
            || self.frequency_code != "1d"
            || !self.periods_per_year.is_finite()
            || self.periods_per_year <= 0.0
            || self.payload_fingerprint != self.computed_payload_fingerprint()?
        {
            return Err(state_error("calendar annualization integrity mismatch"));
        }
        Ok(())
    }
}

/// Quarantined research extension trait on [`BoundCalendar`] (ADR-008 Stage 3).
pub trait LegacyResearchBoundCalendarExt {
    fn annualization_wire(&self, frequency: &Frequency)
    -> Result<CalendarAnnualization, DataError>;
}

impl LegacyResearchBoundCalendarExt for BoundCalendar {
    fn annualization_wire(
        &self,
        frequency: &Frequency,
    ) -> Result<CalendarAnnualization, DataError> {
        let frequency_code = match frequency {
            Frequency::D1 => "1d",
            _ => return Err(state_error("strict annualization wire requires D1")),
        };
        let periods_per_year = self.semantics().periods_per_year(*frequency);
        if !periods_per_year.is_finite() || periods_per_year <= 0.0 {
            return Err(state_error(
                "calendar periods_per_year must be finite positive",
            ));
        }
        let calendar = StableCalendarVersion::from_bound(self);
        let mut wire = CalendarAnnualization {
            schema_version: "calendar-annualization.v1".into(),
            frequency_code: frequency_code.into(),
            periods_per_year,
            calendar,
            payload_fingerprint: String::new(),
        };
        wire.payload_fingerprint = wire.computed_payload_fingerprint()?;
        Ok(wire)
    }
}

#[derive(Debug, Clone)]
pub struct VersionedPanelInput {
    pub core: PanelCore,
    pub version: StablePanelVersion,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct DecimalPrice {
    pub mantissa: i64,
    pub scale: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct AdjustmentFactor {
    pub mantissa: i64,
    pub scale: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BackwardAdjustmentScale {
    pub basis_date: TradingDate,
    pub anchor: String,
    pub basis_factor: AdjustmentFactor,
    pub first_valid_factor: AdjustmentFactor,
    pub source: SourceVersion,
    pub payload_fingerprint: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum StateBenchmark {
    Open,
    Close,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum CnListedSecurityScope {
    SseSzseBseListedStock,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum MarketTradableState {
    Normal,
    Suspended,
    LimitUp,
    LimitDown,
    Delisted,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ParticipationState {
    InUniverse,
    OutsideParticipation,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct DailyTradableCell {
    pub market: Option<MarketTradableState>,
    pub participation: ParticipationState,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum PublishedLimitObservation {
    Published {
        up: PublishedLimitSide,
        down: PublishedLimitSide,
    },
    NotRequiredOutsideParticipation,
    NotRequiredDelisted {
        delist_date: Date,
    },
    NotRequiredSuspended,
}

#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum PublishedLimitSide {
    Bound { raw_price: f64 },
    SourceSentinel { raw_value: f64 },
}

impl PublishedLimitSide {
    fn from_source(value: f64) -> Result<Self, DataError> {
        if !value.is_finite() || value < 0.0 || value.to_bits() == (-0.0_f64).to_bits() {
            return Err(state_error(
                "published limit side must be finite, non-negative, and not negative zero",
            ));
        }
        if value.to_bits() == 0.0_f64.to_bits() {
            Ok(Self::SourceSentinel { raw_value: 0.0 })
        } else {
            Ok(Self::Bound { raw_price: value })
        }
    }

    fn validate(self) -> Result<(), DataError> {
        match self {
            Self::Bound { raw_price } if raw_price.is_finite() && raw_price > 0.0 => Ok(()),
            Self::SourceSentinel { raw_value } if raw_value.to_bits() == 0.0_f64.to_bits() => {
                Ok(())
            }
            _ => Err(state_error("published limit side tag/value mismatch")),
        }
    }

    fn bound(self) -> Option<f64> {
        match self {
            Self::Bound { raw_price } => Some(raw_price),
            Self::SourceSentinel { .. } => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PublishedLimitCell {
    pub date: TradingDate,
    pub instrument: InstrumentId,
    pub observation: PublishedLimitObservation,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PublishedLimitSourceCaliber {
    ReconstructedHistoryAtRunCutoff,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PublishedLimitSnapshot {
    pub source_name: String,
    pub source_configuration_fingerprint: String,
    pub product: String,
    pub source_schema_major: u32,
    pub source_schema_minor: u32,
    pub run_cutoff_micros: u64,
    pub content_fingerprint: String,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ListingSnapshot {
    pub source_name: String,
    pub observed_at: String,
    pub run_cutoff_micros: u64,
    pub content_fingerprint: String,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HistoricalListingDate {
    pub instrument: InstrumentId,
    pub symbol: String,
    pub listing_date: Date,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HistoricalListingSnapshot {
    pub source_name: String,
    pub product: String,
    pub run_cutoff_micros: u64,
    pub latest_observation_micros: u64,
    pub content_fingerprint: String,
    pub dates: Vec<HistoricalListingDate>,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DailyCutoff {
    pub date: TradingDate,
    pub cutoff_micros: u64,
    pub calendar_fingerprint: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum TerminalEvidenceUnavailableReason {
    NotRegisteredForRun,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum CurrencyCode {
    Cny,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum TerminalEvidenceSource {
    Registered {
        source: SourceVersion,
    },
    Unavailable {
        reason: TerminalEvidenceUnavailableReason,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum DelistingEvidenceKind {
    PitLastTradableMandatoryExit {
        decision_date: TradingDate,
        exit_date: TradingDate,
        decision_cutoff_micros: u64,
        execution_observed_at_micros: u64,
        raw_execution_price: DecimalPrice,
        execution_source: SourceVersion,
        adjustment: BackwardAdjustmentScale,
    },
    SourcedTerminalRecovery {
        first_delisted_date: TradingDate,
        source_effective_date: TradingDate,
        settlement_date: TradingDate,
        settlement_cutoff_micros: u64,
        recovery_value_per_share: DecimalPrice,
        currency: CurrencyCode,
        adjustment: BackwardAdjustmentScale,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DelistingEvidence {
    pub instrument: InstrumentId,
    pub available_at_micros: u64,
    pub source: SourceVersion,
    pub evidence_fingerprint: String,
    pub kind: DelistingEvidenceKind,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DailyTradableState {
    pub schema_version: String,
    pub state_rule_version: String,
    pub market: String,
    pub security_scope: CnListedSecurityScope,
    pub frequency_code: String,
    pub dates: Vec<TradingDate>,
    pub instruments: Vec<InstrumentId>,
    pub decision_cutoffs: Vec<DailyCutoff>,
    pub cells: Vec<DailyTradableCell>,
    pub limit_source: PublishedLimitSnapshot,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub listing_source: Option<ListingSnapshot>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub historical_listing_source: Option<HistoricalListingSnapshot>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "super::security_code_history::deserialize_present_snapshot"
    )]
    pub security_code_history: Option<super::SecurityCodeHistorySnapshot>,
    pub limit_source_caliber: PublishedLimitSourceCaliber,
    pub published_limits: Vec<PublishedLimitCell>,
    pub mandatory_exit_source: TerminalEvidenceSource,
    pub terminal_recovery_source: TerminalEvidenceSource,
    pub delisting_evidence: Vec<DelistingEvidence>,
    pub state_benchmark: StateBenchmark,
    pub input_version: StablePanelVersion,
    pub participation_fingerprint: String,
    pub payload_fingerprint: String,
}

// Keep the derived wire's field order and optional-field omissions exactly.
// Only the fingerprint is replaced; all potentially large owners are borrowed.
struct CanonicalDailyTradableState<'a>(&'a DailyTradableState);

impl serde::Serialize for CanonicalDailyTradableState<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;

        let state = self.0;
        let fields = 19
            + usize::from(state.listing_source.is_some())
            + usize::from(state.historical_listing_source.is_some())
            + usize::from(state.security_code_history.is_some());
        let mut wire = serializer.serialize_struct("DailyTradableState", fields)?;
        wire.serialize_field("schema_version", &state.schema_version)?;
        wire.serialize_field("state_rule_version", &state.state_rule_version)?;
        wire.serialize_field("market", &state.market)?;
        wire.serialize_field("security_scope", &state.security_scope)?;
        wire.serialize_field("frequency_code", &state.frequency_code)?;
        wire.serialize_field("dates", &state.dates)?;
        wire.serialize_field("instruments", &state.instruments)?;
        wire.serialize_field("decision_cutoffs", &state.decision_cutoffs)?;
        wire.serialize_field("cells", &state.cells)?;
        wire.serialize_field("limit_source", &state.limit_source)?;
        if let Some(source) = &state.listing_source {
            wire.serialize_field("listing_source", source)?;
        }
        if let Some(source) = &state.historical_listing_source {
            wire.serialize_field("historical_listing_source", source)?;
        }
        if let Some(source) = &state.security_code_history {
            wire.serialize_field("security_code_history", source)?;
        }
        wire.serialize_field("limit_source_caliber", &state.limit_source_caliber)?;
        wire.serialize_field("published_limits", &state.published_limits)?;
        wire.serialize_field("mandatory_exit_source", &state.mandatory_exit_source)?;
        wire.serialize_field("terminal_recovery_source", &state.terminal_recovery_source)?;
        wire.serialize_field("delisting_evidence", &state.delisting_evidence)?;
        wire.serialize_field("state_benchmark", &state.state_benchmark)?;
        wire.serialize_field("input_version", &state.input_version)?;
        wire.serialize_field(
            "participation_fingerprint",
            &state.participation_fingerprint,
        )?;
        wire.serialize_field("payload_fingerprint", "")?;
        wire.end()
    }
}

impl DailyTradableState {
    pub fn computed_payload_fingerprint(&self) -> Result<String, DataError> {
        payload_hash(&CanonicalDailyTradableState(self))
    }

    #[cfg(test)]
    pub fn legacy_payload_fingerprint_for_test(&self) -> Result<String, DataError> {
        let mut canonical = self.clone();
        canonical.payload_fingerprint.clear();
        let bytes = serde_json::to_vec(&canonical)
            .map_err(|error| state_error(format!("stable wire serialization failed: {error}")))?;
        Ok(format!("{:x}", Sha256::digest(bytes)))
    }

    pub fn validate_axes(&self) -> Result<(), DataError> {
        self.input_version.validate_code_history()?;
        if self.security_code_history != self.input_version.security_code_history {
            return Err(state_error(
                "daily state/input code-history context differs",
            ));
        }
        if self.schema_version != "daily-tradable-state.v1"
            || !matches!(
                self.state_rule_version.as_str(),
                "cn-listed-stock-state.v1"
                    | "cn-listed-stock-state.v2"
                    | "cn-listed-stock-state.v3"
                    | "cn-listed-stock-state.v4"
                    | "cn-listed-stock-state.v5"
                    | "cn-listed-stock-state.v6"
            )
            || self.market != "CN"
            || self.frequency_code != "1d"
        {
            return Err(state_error("unsupported daily tradable-state declaration"));
        }
        match (
            &self.security_code_history,
            self.state_rule_version.as_str(),
        ) {
            (Some(context), "cn-listed-stock-state.v6") => {
                context.validate()?;
                if context.source_name() != self.input_version.calendar.source_name
                    || context.run_cutoff_micros() != self.input_version.as_of_micros
                    || context.source_name() != self.limit_source.source_name
                    || context.run_cutoff_micros() != self.limit_source.run_cutoff_micros
                    || context.profiles().iter().any(|profile| {
                        self.instruments
                            .contains(&crate::storage::sources::stable_instrument_id(
                                profile.previous_symbol(),
                            ))
                    })
                {
                    return Err(state_error("daily state code-history context/axis differs"));
                }
            }
            (None, version) if version != "cn-listed-stock-state.v6" => {}
            _ => {
                return Err(state_error(
                    "code-history evidence does not match state rule",
                ));
            }
        }
        let cells = self
            .dates
            .len()
            .checked_mul(self.instruments.len())
            .ok_or_else(|| state_error("daily tradable-state D*N overflow"))?;
        if self.cells.len() != cells
            || self.published_limits.len() != cells
            || self.decision_cutoffs.len() != self.dates.len()
        {
            return Err(state_error("daily tradable-state axis/shape mismatch"));
        }
        if !self.dates.windows(2).all(|pair| pair[0] < pair[1])
            || !self.instruments.windows(2).all(|pair| pair[0] < pair[1])
        {
            return Err(state_error("daily tradable-state axes must be canonical"));
        }
        for cell in &self.cells {
            if cell.market.is_none()
                && cell.participation != ParticipationState::OutsideParticipation
            {
                return Err(state_error(
                    "missing market state is legal only outside participation",
                ));
            }
        }
        if self.limit_source.source_name.trim().is_empty()
            || self.limit_source.product != "stk_limit"
            || self.limit_source.content_fingerprint.trim().is_empty()
            || self.limit_source.run_cutoff_micros == 0
            || self.limit_source.source_configuration_fingerprint
                != source_configuration_fingerprint(
                    &self.limit_source.source_name,
                    self.limit_source.source_schema_major,
                    self.limit_source.source_schema_minor,
                )?
        {
            return Err(state_error("published-limit snapshot is invalid"));
        }
        match (&self.listing_source, self.state_rule_version.as_str()) {
            (
                Some(source),
                "cn-listed-stock-state.v3"
                | "cn-listed-stock-state.v4"
                | "cn-listed-stock-state.v5"
                | "cn-listed-stock-state.v6",
            ) => {
                let observed = crate::legacy::execution::account_market::observed_at_micros(
                    &source.observed_at,
                )?;
                let cutoff = crate::legacy::execution::account_market::compact_cutoff(
                    source.run_cutoff_micros,
                )?;
                if source.source_name != self.limit_source.source_name
                    || source.source_name != self.input_version.calendar.source_name
                    || source.run_cutoff_micros != self.input_version.as_of_micros
                    || source.run_cutoff_micros != self.limit_source.run_cutoff_micros
                    || source.observed_at.len() != 25
                    || observed == 0
                    || source.observed_at > cutoff
                    || source.content_fingerprint.len() != 64
                    || !source
                        .content_fingerprint
                        .bytes()
                        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
                {
                    return Err(state_error("PIT listing snapshot is invalid"));
                }
            }
            (None, "cn-listed-stock-state.v1" | "cn-listed-stock-state.v2") => {}
            _ => {
                return Err(state_error(
                    "listing snapshot does not match state rule version",
                ));
            }
        }
        match (
            &self.historical_listing_source,
            self.state_rule_version.as_str(),
        ) {
            (Some(source), "cn-listed-stock-state.v5" | "cn-listed-stock-state.v6") => {
                let observed = i64::try_from(source.latest_observation_micros)
                    .ok()
                    .and_then(chrono::DateTime::from_timestamp_micros)
                    .ok_or_else(|| state_error("historical listing observation is invalid"))?;
                if source.source_name != self.limit_source.source_name
                    || source.product != "bak_basic"
                    || source.run_cutoff_micros != self.input_version.as_of_micros
                    || source.latest_observation_micros == 0
                    || source.latest_observation_micros > source.run_cutoff_micros
                    || source.content_fingerprint.len() != 64
                    || !source
                        .content_fingerprint
                        .bytes()
                        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
                    || source.dates.is_empty()
                    || !source
                        .dates
                        .windows(2)
                        .all(|w| w[0].instrument < w[1].instrument)
                {
                    return Err(state_error("historical listing snapshot is invalid"));
                }
                let mut symbols = BTreeSet::new();
                for record in &source.dates {
                    let listed = chrono::NaiveDate::from_ymd_opt(1970, 1, 1)
                        .and_then(|epoch| {
                            epoch.checked_add_days(chrono::Days::new(
                                record.listing_date.days() as u64
                            ))
                        })
                        .ok_or_else(|| state_error("historical listing civil date is invalid"))?;
                    let column =
                        self.instruments
                            .binary_search(&record.instrument)
                            .map_err(|_| {
                                state_error("historical listing instrument is outside state axis")
                            })?;
                    if listed > observed.date_naive()
                        || record.symbol.len() != 9
                        || !record.symbol.as_bytes()[..6].iter().all(u8::is_ascii_digit)
                        || ![".SH", ".SZ", ".BJ"]
                            .iter()
                            .any(|suffix| record.symbol.ends_with(suffix))
                        || crate::storage::sources::stable_instrument_id(&record.symbol)
                            != record.instrument
                        || !symbols.insert(&record.symbol)
                    {
                        return Err(state_error(
                            "historical listing date/symbol binding is invalid",
                        ));
                    }
                    for (row, date) in self.dates.iter().enumerate() {
                        let index = row * self.instruments.len() + column;
                        let cell = &self.cells[index];
                        if cell.market == Some(MarketTradableState::Delisted)
                            || matches!(
                                self.published_limits[index].observation,
                                PublishedLimitObservation::NotRequiredDelisted { .. }
                            )
                            || (*date < TradingDate::from(record.listing_date)
                                && (cell.participation != ParticipationState::OutsideParticipation
                                    || cell.market.is_some()))
                        {
                            return Err(state_error(
                                "historical listing cannot establish terminal or pre-listing participation",
                            ));
                        }
                    }
                }
            }
            (None, version) if version != "cn-listed-stock-state.v5" => {}
            _ => {
                return Err(state_error(
                    "historical listing snapshot does not match state rule version",
                ));
            }
        }
        if !matches!(
            self.mandatory_exit_source,
            TerminalEvidenceSource::Unavailable {
                reason: TerminalEvidenceUnavailableReason::NotRegisteredForRun
            }
        ) || !matches!(
            self.terminal_recovery_source,
            TerminalEvidenceSource::Unavailable {
                reason: TerminalEvidenceUnavailableReason::NotRegisteredForRun
            }
        ) || !self.delisting_evidence.is_empty()
        {
            return Err(state_error(
                "Phase-One terminal sources must be fixed unavailable with empty evidence",
            ));
        }
        for (index, cell) in self.published_limits.iter().enumerate() {
            let expected_date = self.dates[index / self.instruments.len()];
            let expected_instrument = self.instruments[index % self.instruments.len()];
            if cell.date != expected_date || cell.instrument != expected_instrument {
                return Err(state_error(
                    "daily tradable-state published-limit cell axis mismatch",
                ));
            }
            match &cell.observation {
                PublishedLimitObservation::Published { up, down } => {
                    up.validate()?;
                    down.validate()?;
                    if let (Some(up), Some(down)) = (up.bound(), down.bound())
                        && down >= up
                    {
                        return Err(state_error("published positive bounds are unordered"));
                    }
                }
                PublishedLimitObservation::NotRequiredOutsideParticipation
                    if self.cells[index].participation
                        == ParticipationState::OutsideParticipation => {}
                PublishedLimitObservation::NotRequiredOutsideParticipation => {
                    return Err(state_error(
                        "missing published limits are legal only outside participation",
                    ));
                }
                PublishedLimitObservation::NotRequiredDelisted { delist_date } => {
                    let valid_date = chrono::NaiveDate::from_ymd_opt(1970, 1, 1)
                        .and_then(|epoch| {
                            epoch.checked_add_days(chrono::Days::new(delist_date.days() as u64))
                        })
                        .is_some();
                    if !matches!(
                        self.state_rule_version.as_str(),
                        "cn-listed-stock-state.v3"
                            | "cn-listed-stock-state.v4"
                            | "cn-listed-stock-state.v5"
                            | "cn-listed-stock-state.v6"
                    ) || self.cells[index].market != Some(MarketTradableState::Delisted)
                        || !valid_date
                        || TradingDate::from(*delist_date) > expected_date
                    {
                        return Err(state_error(
                            "terminal limit absence lacks effective Delisted state",
                        ));
                    }
                }
                PublishedLimitObservation::NotRequiredSuspended => {
                    if !matches!(
                        self.state_rule_version.as_str(),
                        "cn-listed-stock-state.v4"
                            | "cn-listed-stock-state.v5"
                            | "cn-listed-stock-state.v6"
                    ) || self.cells[index].market != Some(MarketTradableState::Suspended)
                    {
                        return Err(state_error(
                            "suspended limit absence requires V4 Suspended state",
                        ));
                    }
                }
            }
        }
        if self.computed_payload_fingerprint()? != self.payload_fingerprint {
            return Err(state_error("daily tradable-state fingerprint mismatch"));
        }
        Ok(())
    }
}

fn cell_str<'a>(batch: &'a RecordBatch, name: &str, row: usize) -> Option<&'a str> {
    let column = batch.column_by_name(name)?;
    if column.is_null(row) {
        return None;
    }
    if let Some(values) = column.as_any().downcast_ref::<StringArray>() {
        return Some(values.value(row));
    }
    column
        .as_any()
        .downcast_ref::<LargeStringArray>()
        .map(|values| values.value(row))
}

fn cell_f64(batch: &RecordBatch, name: &str, row: usize) -> Option<f64> {
    let column = batch.column_by_name(name)?;
    if column.is_null(row) {
        return None;
    }
    column
        .as_any()
        .downcast_ref::<Float64Array>()
        .map(|values| values.value(row))
}

fn cell_i64(batch: &RecordBatch, name: &str, row: usize) -> Option<i64> {
    let column = batch.column_by_name(name)?;
    if column.is_null(row) {
        return None;
    }
    column
        .as_any()
        .downcast_ref::<Int64Array>()
        .map(|values| values.value(row))
}

fn parquet(path: &std::path::Path, role: &str) -> Result<RecordBatch, DataError> {
    read_parquet(path).map_err(|error| {
        state_error(format!(
            "{role} parquet read failed at {}: {error}",
            path.display()
        ))
    })
}

fn update_file_hash(hasher: &mut Sha256, path: &Path, role: &str) -> Result<(), DataError> {
    hasher.update(role.as_bytes());
    if !path.exists() {
        return Err(state_error(format!(
            "required {role} partition is missing at {}",
            path.display()
        )));
    }
    let mut file = std::fs::File::open(path).map_err(|error| {
        state_error(format!(
            "cannot open {role} authority file {}: {error}",
            path.display()
        ))
    })?;
    let mut buffer = [0_u8; 64 * 1024];
    loop {
        let read = file.read(&mut buffer).map_err(|error| {
            state_error(format!(
                "cannot hash {role} authority file {}: {error}",
                path.display()
            ))
        })?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(())
}

fn source_configuration_fingerprint(
    source_name: &str,
    source_schema_major: u32,
    source_schema_minor: u32,
) -> Result<String, DataError> {
    payload_hash(&(
        "tushare-source-config.v1",
        source_name,
        "tushare",
        "stk_limit",
        source_schema_major,
        source_schema_minor,
    ))
}

fn published_limit_snapshot(
    root: &Path,
    source_name: &str,
    dates: &[TradingDate],
    run_cutoff_micros: u64,
) -> Result<PublishedLimitSnapshot, DataError> {
    const SOURCE_SCHEMA_MAJOR: u32 = 1;
    const SOURCE_SCHEMA_MINOR: u32 = 0;
    if source_name.trim().is_empty() || run_cutoff_micros == 0 {
        return Err(state_error(
            "published-limit snapshot requires source name and positive run cutoff",
        ));
    }
    let mut hasher = Sha256::new();
    hasher.update(b"published-limit-snapshot.v1");
    hasher.update(source_name.as_bytes());
    hasher.update(b"stk_limit");
    let hive = root.join("hive");
    for date in dates {
        let naive = alfars_core::time::Date::try_from(*date)
            .and_then(chrono::NaiveDate::try_from)
            .map_err(|e| state_error(e.to_string()))?;
        let ymd = format!("{:04}{:02}{:02}", naive.year(), naive.month(), naive.day());
        hasher.update(ymd.as_bytes());
        update_file_hash(
            &mut hasher,
            &partition_file(&hive, "stk_limit", "trade_date", &ymd),
            "stk_limit",
        )?;
    }
    Ok(PublishedLimitSnapshot {
        source_name: source_name.to_string(),
        source_configuration_fingerprint: source_configuration_fingerprint(
            source_name,
            SOURCE_SCHEMA_MAJOR,
            SOURCE_SCHEMA_MINOR,
        )?,
        product: "stk_limit".into(),
        source_schema_major: SOURCE_SCHEMA_MAJOR,
        source_schema_minor: SOURCE_SCHEMA_MINOR,
        run_cutoff_micros,
        content_fingerprint: format!("{:x}", hasher.finalize()),
    })
}

fn trading_day_micros(date: TradingDate, hour: u64, minute: u64) -> Result<u64, DataError> {
    const DAY_MICROS: u64 = 86_400_000_000;
    const HOUR_MICROS: u64 = 3_600_000_000;
    const MINUTE_MICROS: u64 = 60_000_000;
    date.days()
        .checked_mul(DAY_MICROS)
        .and_then(|base| base.checked_add(hour.checked_mul(HOUR_MICROS)?))
        .and_then(|base| base.checked_add(minute.checked_mul(MINUTE_MICROS)?))
        .ok_or_else(|| state_error("daily publication/cutoff timestamp overflow"))
}

fn published_observation(up: f64, down: f64) -> Result<PublishedLimitObservation, DataError> {
    let up = PublishedLimitSide::from_source(up)?;
    let down = PublishedLimitSide::from_source(down)?;
    if let (Some(up), Some(down)) = (up.bound(), down.bound())
        && down >= up
    {
        return Err(state_error("published positive bounds are unordered"));
    }
    Ok(PublishedLimitObservation::Published { up, down })
}

fn clock_seconds(value: &str) -> Result<u32, DataError> {
    let parts = value.split(':').collect::<Vec<_>>();
    if !(2..=3).contains(&parts.len()) {
        return Err(state_error(format!(
            "invalid suspend_timing clock {value:?}"
        )));
    }
    let hour = parts[0]
        .parse::<u32>()
        .map_err(|error| state_error(format!("invalid suspend hour {value:?}: {error}")))?;
    let minute = parts[1]
        .parse::<u32>()
        .map_err(|error| state_error(format!("invalid suspend minute {value:?}: {error}")))?;
    let second = if parts.len() == 3 {
        parts[2]
            .parse::<u32>()
            .map_err(|error| state_error(format!("invalid suspend second {value:?}: {error}")))?
    } else {
        0
    };
    if hour > 23 || minute > 59 || second > 59 {
        return Err(state_error(format!(
            "out-of-range suspend_timing clock {value:?}"
        )));
    }
    Ok(hour * 3_600 + minute * 60 + second)
}

fn timing_blocks_benchmark(
    timing: &str,
    state_benchmark: StateBenchmark,
) -> Result<bool, DataError> {
    const OPEN_BENCHMARK: u32 = 9 * 3_600 + 30 * 60;
    const CLOSE_BENCHMARK: u32 = 15 * 3_600;
    let benchmark = match state_benchmark {
        StateBenchmark::Open => OPEN_BENCHMARK,
        StateBenchmark::Close => CLOSE_BENCHMARK,
    };
    let mut blocked = false;
    for interval in timing.split(',') {
        let (start_raw, end_raw) = interval
            .split_once('-')
            .ok_or_else(|| state_error(format!("invalid suspend_timing interval {interval:?}")))?;
        let start = clock_seconds(start_raw)?;
        if end_raw.is_empty() {
            // CR-203: open-ended intraday suspension ("HH:MM-" / "HH:MM:SS-"),
            // e.g. 000078.SZ 20150320 "10:30:00-", 000979.SZ 20180828 "10:37-".
            // Covers [start, end-of-day] on the starting session.
            blocked |= start <= benchmark;
            continue;
        }
        let end = clock_seconds(end_raw)?;
        if start > end {
            // CR-203: overnight session-to-next-open suspension (e.g. 603056.SH
            // 20260109 "13:00-9:30"): starts at/before today's close (<= 15:00)
            // and ends at/before next trading day's open (<= 09:30). Covers
            // [start, end-of-day] on the starting session. Post-close reversals
            // (e.g. "15:30-09:30") and ambiguous intraday swaps (end > 09:30)
            // continue to fail closed.
            if start <= CLOSE_BENCHMARK && end <= OPEN_BENCHMARK {
                blocked |= start <= benchmark;
                continue;
            }
            return Err(state_error(format!(
                "reversed suspend_timing interval {interval:?}"
            )));
        }
        blocked |= start <= benchmark && benchmark <= end;
    }
    Ok(blocked)
}

pub(crate) fn suspension_row_blocks_benchmark(
    suspend_type: Option<&str>,
    timing: Option<&str>,
    code: &str,
    ymd: &str,
    state_benchmark: StateBenchmark,
) -> Result<bool, DataError> {
    match suspend_type {
        Some("S") => timing
            .map(|value| timing_blocks_benchmark(value, state_benchmark))
            .transpose()
            .map(|blocked| blocked.unwrap_or(true)),
        Some("R") if timing.is_none() => Ok(false),
        Some("R") => Err(state_error(format!(
            "timed resumption is ambiguous for {code} on {ymd}"
        ))),
        Some(other) => Err(state_error(format!(
            "unknown suspend_type {other:?} for {code} on {ymd}"
        ))),
        None => Err(state_error(format!(
            "missing suspend_type for {code} on {ymd}"
        ))),
    }
}

pub(super) fn suspension_sets(
    batch: &RecordBatch,
    symbols: &BTreeSet<String>,
    ymd: &str,
    state_benchmark: StateBenchmark,
) -> Result<(BTreeSet<String>, BTreeSet<String>), DataError> {
    let mut suspended = BTreeSet::new();
    let mut resumed = BTreeSet::new();
    for row in 0..batch.num_rows() {
        let Some(code) = cell_str(batch, "ts_code", row) else {
            continue;
        };
        if !symbols.contains(code) {
            continue;
        }
        let timing = cell_str(batch, "suspend_timing", row);
        let suspend_type = cell_str(batch, "suspend_type", row);
        if suspension_row_blocks_benchmark(suspend_type, timing, code, ymd, state_benchmark)? {
            suspended.insert(code.to_string());
        }
        if suspend_type == Some("R") {
            resumed.insert(code.to_string());
        }
    }
    Ok((suspended, resumed))
}

// Called after the shared S/R decoder has validated all selected source rows.
// Only an actual untimed S row establishes whole-day suspension; timed-only
// intervals cannot excuse an absent published price-limit observation.
pub(super) fn whole_day_suspensions(
    batch: &RecordBatch,
    symbols: &BTreeSet<String>,
) -> BTreeSet<String> {
    let Some(timing) = batch.column_by_name("suspend_timing").filter(|array| {
        matches!(
            array.data_type(),
            arrow::datatypes::DataType::Null
                | arrow::datatypes::DataType::Utf8
                | arrow::datatypes::DataType::LargeUtf8
        )
    }) else {
        return BTreeSet::new();
    };
    (0..batch.num_rows())
        .filter_map(|row| {
            let code = cell_str(batch, "ts_code", row)?;
            (symbols.contains(code)
                && cell_str(batch, "suspend_type", row) == Some("S")
                // Arrow's all-null layout has no physical validity bitmap.
                && (timing.data_type() == &arrow::datatypes::DataType::Null
                    || timing.is_null(row)))
            .then(|| code.to_string())
        })
        .collect()
}

fn published_limit_map(
    batch: &RecordBatch,
    symbols: &BTreeSet<String>,
    ymd: &str,
) -> Result<BTreeMap<String, PublishedLimitObservation>, DataError> {
    let mut limits = BTreeMap::new();
    for row in 0..batch.num_rows() {
        let Some(code) = cell_str(batch, "ts_code", row) else {
            return Err(state_error(format!(
                "stk_limit row {row} lacks ts_code on {ymd}"
            )));
        };
        if !symbols.contains(code) {
            continue;
        }
        let up = cell_f64(batch, "up_limit", row)
            .ok_or_else(|| state_error(format!("stk_limit lacks up_limit for {code} on {ymd}")))?;
        let down = cell_f64(batch, "down_limit", row).ok_or_else(|| {
            state_error(format!("stk_limit lacks down_limit for {code} on {ymd}"))
        })?;
        let observation = published_observation(up, down)?;
        if limits.insert(code.to_string(), observation).is_some() {
            return Err(state_error(format!(
                "duplicate stk_limit row for {code} on {ymd}"
            )));
        }
    }
    Ok(limits)
}

fn published_limit_for_cell(
    limits: &BTreeMap<String, PublishedLimitObservation>,
    symbol: &str,
    participation: ParticipationState,
    ymd: &str,
) -> Result<PublishedLimitObservation, DataError> {
    match limits.get(symbol) {
        Some(observation) => Ok(observation.clone()),
        None if participation == ParticipationState::OutsideParticipation => {
            Ok(PublishedLimitObservation::NotRequiredOutsideParticipation)
        }
        None => Err(state_error(format!(
            "stk_limit lacks authoritative row for {symbol} on {ymd}"
        ))),
    }
}

fn published_limit_with_listing(
    limits: &BTreeMap<String, PublishedLimitObservation>,
    symbol: &str,
    participation: ParticipationState,
    ymd: &str,
    listing: &BTreeMap<String, (i64, Option<i64>)>,
    whole_day_suspended: bool,
) -> Result<PublishedLimitObservation, DataError> {
    if !limits.contains_key(symbol)
        && let Some((_, Some(delisted))) = listing.get(symbol)
        && is_delisted_on(
            ymd.parse()
                .map_err(|error| state_error(format!("invalid trading date: {error}")))?,
            Some(*delisted),
        )
    {
        return Ok(PublishedLimitObservation::NotRequiredDelisted {
            delist_date: listing_civil_date(*delisted)?,
        });
    }
    if !limits.contains_key(symbol)
        && participation == ParticipationState::InUniverse
        && whole_day_suspended
    {
        return Ok(PublishedLimitObservation::NotRequiredSuspended);
    }
    published_limit_for_cell(limits, symbol, participation, ymd)
}

pub fn is_delisted_on(day: i64, delist_date: Option<i64>) -> bool {
    delist_date.is_some_and(|date| day >= date)
}

fn listing_civil_date(value: i64) -> Result<Date, DataError> {
    if !(19700101..=99991231).contains(&value) {
        return Err(state_error("listing date is outside supported civil range"));
    }
    Date::from_civil(
        (value / 10_000) as i32,
        ((value / 100) % 100) as u8,
        (value % 100) as u8,
    )
    .ok_or_else(|| state_error("invalid civil listing date"))
}

type ListingDates = BTreeMap<String, (i64, Option<i64>)>;

pub(super) struct ExecutionListings {
    pub dates: ListingDates,
    pub primary_identity: (String, String),
    pub historical: Option<HistoricalListingSnapshot>,
    pub retained_bytes: u64,
    pub peak_bytes: u64,
}

// The supplement is retained twice: entries in the complete listing map and
// records in its immutable source snapshot. The original workspace separately
// covers the missing-symbol set; the scan's found map is a construction owner.
pub(super) fn execution_listing_supplement_bytes<'a>(
    source_name: &str,
    symbols: impl Iterator<Item = &'a String>,
) -> Result<(u64, u64), DataError> {
    let mut retained = (std::mem::size_of::<HistoricalListingSnapshot>() as u64)
        .checked_add(source_name.len() as u64)
        .and_then(|v| v.checked_add("bak_basic".len() as u64 + 64))
        .ok_or_else(|| state_resource("historical listing snapshot overflow"))?;
    let mut found = 0_u64;
    for symbol in symbols {
        retained = retained
            .checked_add(512 + std::mem::size_of::<HistoricalListingDate>() as u64)
            .and_then(|v| v.checked_add((symbol.len() as u64).checked_mul(3)?))
            .ok_or_else(|| state_resource("historical listing supplement overflow"))?;
        found = found
            .checked_add(512)
            .ok_or_else(|| state_resource("historical listing found-map overflow"))?;
    }
    Ok((retained, found))
}

pub(super) fn execution_listing_workspace(
    root: &Path,
    primary_cutoff: &str,
    research_cutoff: Option<u64>,
    source_name: &str,
    symbols: &[String],
    cap: u64,
) -> Result<(u64, u64), DataError> {
    let sum = super::factor_coverage::workspace_sum;
    let workspace = sum(&[
        (symbols.len() as u64)
            .checked_mul(2048)
            .ok_or_else(|| state_resource("execution listing workspace overflow"))?,
        65536,
        (source_name.len() as u64)
            .checked_mul(4)
            .ok_or_else(|| state_resource("execution listing source overflow"))?,
    ])?;
    let footer_grant = cap
        .checked_sub(workspace)
        .ok_or_else(|| state_resource("execution listing planner workspace exceeds grant"))?;
    let logical = crate::storage::sources::tushare::hive::full_logical_path("stock_basic")
        .map_err(|e| state_error(e.to_string()))?;
    let (_, selected) = crate::storage::sources::tushare::hive::pit_file_as_of(
        &root.join("pit"),
        "stock_basic",
        &logical,
        primary_cutoff,
    )
    .map_err(|e| state_error(e.to_string()))?
    .ok_or_else(|| state_error("stock_basic not observed by execution cutoff"))?;
    let (_, primary) = super::factor_coverage::file_allocation(
        &selected,
        "execution listing primary PIT",
        footer_grant,
    )?;
    let (_, current) = super::factor_coverage::file_allocation(
        &crate::storage::sources::tushare::hive::full_product(&root.join("hive"), "stock_basic"),
        "execution listing current primary",
        footer_grant,
    )?;
    let mut peak = sum(&[workspace, primary, primary, current])?;
    super::factor_coverage::workspace_admit("execution_listing_primary_planning", peak, cap)?;
    // CodeHistoryV6 alone does not assert that a supplement exists. Reuse the
    // genuine primary reader and exactly the runtime missing predicate; an
    // unused backup product must not become a new source requirement.
    let (dates, _) = daily_listing_dates(root, primary_cutoff, primary, true)?;
    let primary_retained = sum(&[workspace, execution_listing_primary_bytes(&dates)?])?;
    let missing: BTreeSet<_> = symbols
        .iter()
        .filter(|s| !dates.contains_key(*s))
        .cloned()
        .collect();
    let mut retained = primary_retained;
    if let Some(cutoff) = research_cutoff.filter(|_| !missing.is_empty()) {
        let cutoff = crate::legacy::execution::account_market::compact_cutoff(cutoff)?;
        let (_, backup_peak) = super::backup_listings::listing_workspace(
            root,
            &cutoff,
            Some(missing.len()),
            cap.checked_sub(primary_retained)
                .ok_or_else(|| state_resource("execution listing planner owners exceed grant"))?
                as usize,
        )?;
        let (supplement, found) = execution_listing_supplement_bytes(source_name, missing.iter())?;
        retained = sum(&[primary_retained, supplement])?;
        peak = peak
            .max(sum(&[primary_retained, backup_peak])?)
            .max(sum(&[retained, found])?);
    }
    Ok((retained, peak))
}

fn execution_listing_primary_bytes(dates: &ListingDates) -> Result<u64, DataError> {
    dates
        .iter()
        .try_fold(256_u64, |sum, (symbol, _)| {
            sum.checked_add(512)?
                .checked_add((symbol.len() as u64).checked_mul(2)?)
        })
        .ok_or_else(|| state_resource("execution listing map overflow"))
}

/// CR-178: the primary cutoff may be its captured fetch observation in coverage;
/// a supplement additionally needs the independently retained research cutoff.
pub(super) fn execution_listing_dates(
    root: &Path,
    primary_cutoff: &str,
    research_cutoff: Option<u64>,
    source_name: &str,
    symbols: &BTreeSet<String>,
    cap: u64,
    require_current_match: bool,
    code_history: Option<&super::security_code_history::SecurityCodeHistory>,
) -> Result<ExecutionListings, DataError> {
    let workspace = (symbols.len() as u64)
        .checked_mul(2048)
        .and_then(|v| v.checked_add(65536))
        .and_then(|v| v.checked_add((source_name.len() as u64).checked_mul(4)?))
        .ok_or_else(|| state_resource("execution listing workspace overflow"))?;
    let grant = cap
        .checked_sub(workspace)
        .ok_or_else(|| state_resource("execution listing workspace exceeds grant"))?;
    let logical = crate::storage::sources::tushare::hive::full_logical_path("stock_basic")
        .map_err(|e| state_error(e.to_string()))?;
    let (_, selected) = crate::storage::sources::tushare::hive::pit_file_as_of(
        &root.join("pit"),
        "stock_basic",
        &logical,
        primary_cutoff,
    )
    .map_err(|e| state_error(e.to_string()))?
    .ok_or_else(|| state_error("stock_basic not observed by execution cutoff"))?;
    let mut staging_hash = Sha256::new();
    let primary_bound = super::factor_coverage::inspect_file(
        &selected,
        "execution listing primary PIT",
        &mut staging_hash,
        grant,
    )?;
    // Keep the decoder bound and a separate equally conservative row/map bound
    // live together; current-match equality additionally retains a second batch.
    let mut primary_peak = primary_bound
        .checked_mul(2)
        .ok_or_else(|| state_resource("execution primary listing bound overflow"))?;
    if require_current_match {
        primary_peak = primary_peak
            .checked_add(super::factor_coverage::inspect_file(
                &crate::storage::sources::tushare::hive::full_product(
                    &root.join("hive"),
                    "stock_basic",
                ),
                "execution listing current primary",
                &mut staging_hash,
                grant,
            )?)
            .ok_or_else(|| state_resource("execution primary pair bound overflow"))?;
    }
    if primary_peak > grant {
        return Err(state_resource(format!(
            "execution primary listing staging needs {primary_peak}; grant {grant}"
        )));
    }
    let (mut dates, primary_identity) =
        daily_listing_dates(root, primary_cutoff, primary_bound, require_current_match)?;
    if let Some(context) = code_history {
        context.validate_primary_listing_dates(&dates)?;
    }
    let primary_retained = execution_listing_primary_bytes(&dates)?;
    let mut retained = workspace
        .checked_add(primary_retained)
        .ok_or_else(|| state_resource("execution listing retained overflow"))?;
    if retained > cap {
        return Err(state_resource(
            "execution listing retained map exceeds grant",
        ));
    }
    let mut peak_bytes = workspace
        .checked_add(primary_peak)
        .ok_or_else(|| state_resource("execution listing peak overflow"))?;
    let missing: BTreeSet<_> = symbols
        .iter()
        .filter(|s| !dates.contains_key(*s))
        .cloned()
        .collect();
    let historical = if let Some(cutoff_micros) = research_cutoff.filter(|_| !missing.is_empty()) {
        let cutoff = crate::legacy::execution::account_market::compact_cutoff(cutoff_micros)?;
        let (supplement_bytes, found_bytes) =
            execution_listing_supplement_bytes(source_name, missing.iter())?;
        let construction = retained
            .checked_add(supplement_bytes)
            .and_then(|v| v.checked_add(found_bytes))
            .ok_or_else(|| state_resource("historical listing construction overflow"))?;
        if construction > cap {
            return Err(state_resource(format!(
                "historical listing construction needs {construction}; grant {cap}"
            )));
        }
        let available = usize::try_from(cap - retained)
            .map_err(|_| state_resource("historical listing grant exceeds usize"))?;
        let (found, content_fingerprint, backup_peak, latest_observation_micros) =
            super::backup_listings::scan_listing_dates(root, &cutoff, available, |s| {
                missing.contains(s)
            })?;
        if latest_observation_micros == 0 || latest_observation_micros > cutoff_micros {
            return Err(state_error(
                "historical listing observation exceeds research cutoff or is absent",
            ));
        }
        peak_bytes = peak_bytes.max(
            retained
                .checked_add(backup_peak as u64)
                .ok_or_else(|| state_resource("historical listing peak overflow"))?,
        );
        peak_bytes = peak_bytes.max(construction);
        let mut records = state_vec(missing.len(), "historical listing records")?;
        if records.capacity() > missing.len() {
            return Err(state_resource(
                "historical listing record capacity exceeds admission",
            ));
        }
        for symbol in missing {
            let listed = found.get(&symbol).copied().ok_or_else(|| {
                state_error(format!(
                    "stock_basic and bak_basic lack listing date for {symbol}"
                ))
            })?;
            records.push(HistoricalListingDate {
                instrument: crate::storage::sources::stable_instrument_id(&symbol),
                symbol: symbol.clone(),
                listing_date: listing_civil_date(listed)?,
            });
            dates.insert(symbol, (listed, None));
        }
        records.sort_unstable_by_key(|record| record.instrument);
        retained = retained
            .checked_add(supplement_bytes)
            .ok_or_else(|| state_resource("historical listing retained overflow"))?;
        Some(HistoricalListingSnapshot {
            source_name: source_name.to_owned(),
            product: "bak_basic".into(),
            run_cutoff_micros: cutoff_micros,
            latest_observation_micros,
            content_fingerprint,
            dates: records,
        })
    } else {
        None
    };
    Ok(ExecutionListings {
        dates,
        primary_identity,
        historical,
        retained_bytes: retained,
        peak_bytes,
    })
}

pub fn daily_listing_dates(
    root: &Path,
    cutoff: &str,
    allocation_budget_bytes: u64,
    require_current_match: bool,
) -> Result<(ListingDates, (String, String)), DataError> {
    let current_path =
        crate::storage::sources::tushare::hive::full_product(&root.join("hive"), "stock_basic");
    let root = root
        .to_str()
        .ok_or_else(|| state_error("source root is not UTF-8"))?;
    let (stock_basic, identity, observed) =
        crate::legacy::execution::account_market::full_pit_snapshot(
            "stock_basic",
            cutoff,
            &crate::legacy::execution::account_market::pit_config(root),
        )?;
    if observed > crate::legacy::execution::account_market::observed_at_micros(cutoff)? {
        return Err(state_error("listing observation is after cutoff"));
    }
    if require_current_match && parquet(&current_path, "stock_basic")? != stock_basic {
        return Err(state_error(
            "committed stock_basic PIT differs from current product; repair source publication",
        ));
    }
    let mut listing = BTreeMap::new();
    let mut retained_bytes = std::mem::size_of::<ListingDates>() as u64;
    for row in 0..stock_basic.num_rows() {
        let code = cell_str(&stock_basic, "ts_code", row)
            .ok_or_else(|| state_error("stock_basic row lacks ts_code"))?;
        let list_date = cell_i64(&stock_basic, "list_date", row)
            .ok_or_else(|| state_error(format!("stock_basic lacks listing date for {code}")))?;
        {
            listing_civil_date(list_date)?;
            let delist_date = cell_i64(&stock_basic, "delist_date", row);
            if delist_date.is_none()
                && stock_basic
                    .column_by_name("delist_date")
                    .is_some_and(|column| !column.is_null(row))
            {
                return Err(state_error(format!(
                    "invalid delisting date type for {code}"
                )));
            }
            if let Some(date) = delist_date {
                listing_civil_date(date)?;
                if date < list_date {
                    return Err(state_error(format!(
                        "delisting predates listing for {code}"
                    )));
                }
            }
            // Conservative allowance for occupied/spare BTree node slots and pointers.
            retained_bytes = retained_bytes
                .checked_add(256)
                .and_then(|value| value.checked_add(code.len() as u64))
                .ok_or_else(|| state_resource("listing staging allocation overflow"))?;
            if retained_bytes > allocation_budget_bytes {
                return Err(state_resource(
                    "listing staging exceeds its Data allocation grant",
                ));
            }
            if listing
                .insert(code.to_string(), (list_date, delist_date))
                .is_some()
            {
                return Err(state_error(format!(
                    "duplicate listing metadata for {code}"
                )));
            }
        }
    }
    Ok((listing, identity))
}

// One cell decoder for coverage and execution. Exterior instruments may still
// be held while liquidation is pending, so their market state is not skipped.
#[allow(clippy::too_many_arguments)]
fn market_state_for_cell(
    symbol: &str,
    ymd: &str,
    listing: &BTreeMap<String, (i64, Option<i64>)>,
    participation: ParticipationState,
    observation: &PublishedLimitObservation,
    suspended: &BTreeSet<String>,
    price: f64,
) -> Result<Option<MarketTradableState>, DataError> {
    let (list_date, delist_date) = listing
        .get(symbol)
        .ok_or_else(|| state_error(format!("stock_basic lacks listing row for {symbol}")))?;
    let numeric_day = ymd
        .parse::<i64>()
        .map_err(|error| state_error(format!("invalid trading date {ymd}: {error}")))?;
    if numeric_day < *list_date {
        if participation == ParticipationState::InUniverse {
            return Err(state_error(format!(
                "in-universe cell predates listing for {symbol} on {ymd}"
            )));
        }
        return Ok(None);
    }
    if is_delisted_on(numeric_day, *delist_date) {
        return Ok(Some(MarketTradableState::Delisted));
    }
    if suspended.contains(symbol) {
        return Ok(Some(MarketTradableState::Suspended));
    }
    if !price.is_finite() || price <= 0.0 {
        return if participation == ParticipationState::OutsideParticipation {
            Ok(None)
        } else {
            Err(state_error(format!(
                "raw state benchmark missing/invalid for {symbol} on {ymd}"
            )))
        };
    }
    let PublishedLimitObservation::Published { up, down } = observation else {
        // CR-199: the NotRequired* observations exist to say this cell needs no
        // limit. Outside participation that is the whole story: no tradable
        // state, no error. A universe member still fails closed, because the
        // per-day universe guarantees it is older than the listing window.
        if participation == ParticipationState::OutsideParticipation {
            return Ok(None);
        }
        return Err(state_error(format!(
            "participating cell lacks published limits for {symbol} on {ymd}"
        )));
    };
    Ok(Some(
        if up
            .bound()
            .is_some_and(|bound| price.to_bits() == bound.to_bits())
        {
            MarketTradableState::LimitUp
        } else if down
            .bound()
            .is_some_and(|bound| price.to_bits() == bound.to_bits())
        {
            MarketTradableState::LimitDown
        } else {
            MarketTradableState::Normal
        },
    ))
}

/// Published limits use each admitted issuer's source-supplier rule.
pub(super) fn execution_source_symbols<'a>(
    symbols: &'a BTreeSet<String>,
    ymd: &str,
    context: Option<&super::security_code_history::SecurityCodeHistory>,
) -> Result<std::borrow::Cow<'a, BTreeSet<String>>, DataError> {
    let Some(context) = context else {
        return Ok(std::borrow::Cow::Borrowed(symbols));
    };
    let naive =
        chrono::NaiveDate::parse_from_str(ymd, "%Y%m%d").map_err(|e| state_error(e.to_string()))?;
    let date =
        alfars_core::time::Date::from_civil(naive.year(), naive.month() as u8, naive.day() as u8)
            .ok_or_else(|| state_error("invalid execution source date"))?;
    if symbols
        .iter()
        .any(|symbol| context.canonical_symbol(symbol) != symbol)
    {
        return Err(state_error(
            "execution axis contains a previous security code",
        ));
    }
    Ok(std::borrow::Cow::Owned(
        symbols
            .iter()
            .map(|symbol| context.limit_symbol(symbol, date).to_owned())
            .collect(),
    ))
}

/// Suspension history uses canonical source codes on every original date.
pub(super) fn suspension_source_symbols<'a>(
    symbols: &'a BTreeSet<String>,
    context: Option<&super::security_code_history::SecurityCodeHistory>,
) -> Result<&'a BTreeSet<String>, DataError> {
    if context.is_some_and(|context| {
        symbols
            .iter()
            .any(|symbol| !context.suspension_symbol_is_selected(symbol))
    }) {
        return Err(state_error(
            "suspension axis contains a previous security code",
        ));
    }
    Ok(symbols)
}

pub(super) fn canonical_execution_set(
    selected: BTreeSet<String>,
    context: Option<&super::security_code_history::SecurityCodeHistory>,
) -> BTreeSet<String> {
    match context {
        None => selected,
        Some(context) => selected
            .into_iter()
            .map(|symbol| context.canonical_symbol(&symbol).to_owned())
            .collect(),
    }
}

fn canonical_execution_map<T>(
    selected: BTreeMap<String, T>,
    context: Option<&super::security_code_history::SecurityCodeHistory>,
) -> Result<BTreeMap<String, T>, DataError> {
    let Some(context) = context else {
        return Ok(selected);
    };
    let mut result = BTreeMap::new();
    for (symbol, value) in selected {
        if result
            .insert(context.canonical_symbol(&symbol).to_owned(), value)
            .is_some()
        {
            return Err(state_error("duplicate canonical execution source row"));
        }
    }
    Ok(result)
}

fn resolved_published_limit_map(
    limits: &RecordBatch,
    symbols: &BTreeSet<String>,
    ymd: &str,
    code_history: Option<&super::security_code_history::SecurityCodeHistory>,
    code_change_catalog: Option<&crate::CodeChangeCatalog>,
) -> Result<BTreeMap<String, PublishedLimitObservation>, DataError> {
    if code_history.is_some() {
        let source_symbols = execution_source_symbols(symbols, ymd, code_history)?;
        return canonical_execution_map(
            published_limit_map(limits, &source_symbols, ymd)?,
            code_history,
        );
    }
    if let Some(catalog) = code_change_catalog {
        let numeric_day = ymd
            .parse::<i64>()
            .map_err(|error| state_error(format!("invalid trading date {ymd}: {error}")))?;
        let query_symbols = catalog.limit_query_symbols(symbols, numeric_day)?;
        let raw = published_limit_map(limits, &query_symbols, ymd)?;
        return catalog.resolve_limit_map(raw, symbols, numeric_day, ymd);
    }
    published_limit_map(limits, symbols, ymd)
}

pub fn inspect_daily_execution_coverage(
    root: &Path,
    ymd: &str,
    members: &BTreeSet<String>,
    symbols: &BTreeSet<String>,
    open_prices: &BTreeMap<String, f64>,
    listing: &BTreeMap<String, (i64, Option<i64>)>,
    code_history: Option<&super::security_code_history::SecurityCodeHistory>,
) -> Result<(), DataError> {
    let hive = root.join("hive");
    let suspended = parquet(
        &partition_file(&hive, "suspend_d", "trade_date", ymd),
        "suspend_d",
    )?;
    let limits = parquet(
        &partition_file(&hive, "stk_limit", "trade_date", ymd),
        "stk_limit",
    )?;
    let suspension_symbols = suspension_source_symbols(symbols, code_history)?;
    let suspended_at_open = canonical_execution_set(
        suspension_sets(&suspended, suspension_symbols, ymd, StateBenchmark::Open)?.0,
        code_history,
    );
    let whole_day = canonical_execution_set(
        whole_day_suspensions(&suspended, suspension_symbols),
        code_history,
    );
    let limits = resolved_published_limit_map(&limits, symbols, ymd, code_history, None)?;
    for symbol in symbols {
        let participation = if members.contains(symbol) {
            ParticipationState::InUniverse
        } else {
            ParticipationState::OutsideParticipation
        };
        let observation = published_limit_with_listing(
            &limits,
            symbol,
            participation,
            ymd,
            listing,
            whole_day.contains(symbol) && suspended_at_open.contains(symbol),
        )?;
        market_state_for_cell(
            symbol,
            ymd,
            listing,
            participation,
            &observation,
            &suspended_at_open,
            open_prices.get(symbol).copied().unwrap_or(f64::NAN),
        )?;
    }
    Ok(())
}

pub(super) trait FactorStateEnvImpl {
    fn validate_state_panel_custody(
        &self,
        raw: &VersionedPanelInput,
        cap: u64,
    ) -> Result<(), DataError>;

    fn strict_tushare_root_impl(&self, source_name: &str) -> Result<PathBuf, DataError>;

    fn daily_state_listing_allocation_impl(
        &self,
        version: &StablePanelVersion,
    ) -> Result<u64, DataError>;

    fn daily_tradable_state_impl(
        &self,
        raw_benchmark: &VersionedPanelInput,
        participation: &[ParticipationState],
        state_benchmark: StateBenchmark,
        allocation_budget_bytes: u64,
    ) -> Result<DailyTradableState, DataError>;

    fn daily_tradable_state_under_lease_impl(
        &self,
        raw_benchmark: &VersionedPanelInput,
        participation: &[ParticipationState],
        state_benchmark: StateBenchmark,
        allocation_budget_bytes: u64,
        lease: &crate::legacy::research::lake_lock::FetchLock,
    ) -> Result<DailyTradableState, DataError>;
}

impl FactorStateEnvImpl for AssembledDataEnv {
    fn validate_state_panel_custody(
        &self,
        raw: &VersionedPanelInput,
        cap: u64,
    ) -> Result<(), DataError> {
        let source = &raw.version.calendar.source_name;
        // Existing version clone allowance covers reconstruction, sorted
        // lineage keys and native temporaries. Three extra snapshots cover
        // query comparison, state publication and source revalidation.
        let context_bytes = self.code_history_budget(source, 3, cap)?;
        let required = (daily_state_owner_bound(raw)? as u64)
            .checked_add(context_bytes)
            .ok_or_else(|| state_resource("state custody allocation overflow"))?;
        if required > cap {
            return Err(state_resource(format!(
                "state custody requires {required} bytes; grant {cap}"
            )));
        }
        raw.version.validate_code_history()?;
        if self.code_history_snapshot(
            source,
            Some(Timestamp::from_micros(raw.version.as_of_micros)),
        )? != raw.version.security_code_history
        {
            return Err(state_error(
                "daily state/input code-history context differs",
            ));
        }
        raw.version.try_into_version_for_axes(
            raw.core.dates(),
            raw.core.instruments(),
            &self.registry,
        )?;
        Ok(())
    }

    fn strict_tushare_root_impl(&self, source_name: &str) -> Result<PathBuf, DataError> {
        self.tushare_roots
            .get(source_name)
            .map(PathBuf::from)
            .ok_or_else(|| {
                state_error(format!(
                    "benchmark calendar source {source_name:?} is not one registered Tushare source"
                ))
            })
    }

    /// Planning bound for the fixed `stock_basic` PIT listing stage that
    /// `daily_tradable_state` must fund on top of its state-custody owners.
    /// It is data-derived (the same `file_allocation` recipe and symbol
    /// workspace the runtime uses) and independent of the trading window, so
    /// a D×N-only plan can never underfund it at wide universes. Returns 0 for
    /// non-daily panels (the state stage is daily-only).
    fn daily_state_listing_allocation_impl(
        &self,
        version: &StablePanelVersion,
    ) -> Result<u64, DataError> {
        if version.frequency_code != "1d" {
            return Ok(0);
        }
        let source_name = version.calendar.source_name.as_str();
        let root = self.strict_tushare_root(source_name)?;
        let cutoff =
            crate::legacy::execution::account_market::compact_cutoff(version.as_of_micros)?;
        let symbols = version
            .instruments
            .iter()
            .map(|instrument| {
                self.symbol_ids
                    .get(&instrument.as_u64())
                    .cloned()
                    .ok_or_else(|| {
                        state_error(format!(
                            "daily tradable-state listing bound instrument {:?} has no symbol binding",
                            instrument
                        ))
                    })
            })
            .collect::<Result<BTreeSet<_>, DataError>>()?;
        let code_history = self.security_code_history(source_name).map(AsRef::as_ref);
        let resolved = execution_listing_dates(
            &root,
            &cutoff,
            Some(version.as_of_micros),
            source_name,
            &symbols,
            u64::MAX,
            false,
            code_history,
        )?;
        Ok(resolved.peak_bytes)
    }

    /// Materialize the CN daily tradability state from the real Tushare
    /// lake. Timed suspensions cover the declared Open/Close benchmark
    /// inclusively; timed resumptions remain ambiguous and reject.
    fn daily_tradable_state_impl(
        &self,
        raw_benchmark: &VersionedPanelInput,
        participation: &[ParticipationState],
        state_benchmark: StateBenchmark,
        allocation_budget_bytes: u64,
    ) -> Result<DailyTradableState, DataError> {
        if allocation_budget_bytes == 0 {
            return Err(state_resource(
                "daily_tradable_state allocation budget must be positive",
            ));
        }
        self.validate_state_panel_custody(raw_benchmark, allocation_budget_bytes)?;
        let root = self.strict_tushare_root(&raw_benchmark.version.calendar.source_name)?;
        let lease = crate::legacy::research::lake_lock::FetchLock::acquire(&root)
            .map_err(|e| state_error(format!("daily state source is busy: {e}")))?;
        self.daily_tradable_state_under_lease(
            raw_benchmark,
            participation,
            state_benchmark,
            allocation_budget_bytes,
            &lease,
        )
    }

    fn daily_tradable_state_under_lease_impl(
        &self,
        raw_benchmark: &VersionedPanelInput,
        participation: &[ParticipationState],
        state_benchmark: StateBenchmark,
        allocation_budget_bytes: u64,
        lease: &crate::legacy::research::lake_lock::FetchLock,
    ) -> Result<DailyTradableState, DataError> {
        self.validate_state_panel_custody(raw_benchmark, allocation_budget_bytes)?;
        if allocation_budget_bytes == 0 {
            return Err(state_resource(
                "daily_tradable_state allocation budget must be positive",
            ));
        }
        if !matches!(raw_benchmark.version.price_basis, StablePriceBasis::Raw) {
            return Err(state_error(
                "daily tradable-state benchmark must have Raw price basis",
            ));
        }
        let dates = raw_benchmark.core.dates();
        let instruments = raw_benchmark.core.instruments();
        let cells = dates
            .len()
            .checked_mul(instruments.len())
            .ok_or_else(|| state_error("daily tradable-state D*N overflow"))?;
        if participation.len() != cells {
            return Err(state_error(
                "daily tradable-state participation shape mismatch",
            ));
        }
        // Retain native output, metadata and context allowances for public and
        // already-leased callers alike; canonical hashing borrows the output.
        let source_name = raw_benchmark.version.calendar.source_name.as_str();
        let context_budget = self.code_history_budget(source_name, 3, allocation_budget_bytes)?;
        let required = daily_state_owner_bound(raw_benchmark)?
            .checked_add(context_budget as usize)
            .ok_or_else(|| state_resource("state code-history allocation overflow"))?;
        if required as u64 > allocation_budget_bytes {
            return Err(state_resource(format!(
                "daily tradable-state requires {required} bytes, allocation budget is {allocation_budget_bytes}"
            )));
        }
        let prices = raw_benchmark.core.channel_values(0)?;
        let security_code_history = self.code_history_snapshot(
            source_name,
            Some(Timestamp::from_micros(raw_benchmark.version.as_of_micros)),
        )?;
        raw_benchmark.version.validate_code_history()?;
        if security_code_history != raw_benchmark.version.security_code_history {
            return Err(state_error(
                "daily state/input code-history context differs",
            ));
        }
        let code_history = self.security_code_history(source_name).map(AsRef::as_ref);
        let code_change_catalog = self.code_change_catalog(source_name).map(AsRef::as_ref);
        let root = self.strict_tushare_root(source_name)?;
        lease
            .ensure_root(&root)
            .map_err(|e| state_error(e.to_string()))?;
        let hive = root.join("hive");
        let limit_source = published_limit_snapshot(
            &root,
            source_name,
            dates,
            raw_benchmark.version.as_of_micros,
        )?;
        let cutoff = crate::legacy::execution::account_market::compact_cutoff(
            raw_benchmark.version.as_of_micros,
        )?;
        let symbols = instruments
            .iter()
            .map(|instrument| {
                self.symbol_ids
                    .get(&instrument.as_u64())
                    .cloned()
                    .ok_or_else(|| {
                        state_error(format!(
                            "daily tradable-state instrument {:?} has no symbol binding",
                            instrument
                        ))
                    })
            })
            .collect::<Result<Vec<_>, DataError>>()?;
        let symbol_set = symbols.iter().cloned().collect::<BTreeSet<_>>();
        let resolved = execution_listing_dates(
            &root,
            &cutoff,
            Some(raw_benchmark.version.as_of_micros),
            source_name,
            &symbol_set,
            allocation_budget_bytes - required as u64,
            false,
            code_history,
        )?;
        let source_grant = allocation_budget_bytes
            .checked_sub(required as u64)
            .and_then(|n| n.checked_sub(resolved.retained_bytes))
            .ok_or_else(|| state_resource("daily state listing owners exceed source grant"))?;
        let listing_source = ListingSnapshot {
            source_name: source_name.to_string(),
            observed_at: resolved
                .primary_identity
                .0
                .strip_prefix("stock_basic/stock_basic.parquet@")
                .ok_or_else(|| state_error("unexpected listing product identity"))?
                .to_string(),
            run_cutoff_micros: raw_benchmark.version.as_of_micros,
            content_fingerprint: resolved.primary_identity.1,
        };
        let listing = resolved.dates;
        let historical_listing_source = resolved.historical;
        let mut output = state_vec(cells, "daily tradable-state cells")?;
        let mut published_limits = state_vec(cells, "published limit cells")?;
        let mut cutoffs = state_vec(dates.len(), "daily state cutoffs")?;
        for (t, date) in dates.iter().enumerate() {
            let publication_micros = trading_day_micros(*date, 8, 40)?;
            let decision_cutoff_micros = trading_day_micros(*date, 9, 30)?;
            if publication_micros >= decision_cutoff_micros
                || publication_micros > limit_source.run_cutoff_micros
            {
                return Err(state_error(format!(
                    "stk_limit publication is not visible by the decision/run cutoff on {:?}",
                    date
                )));
            }
            let naive = alfars_core::time::Date::try_from(*date)
                .and_then(chrono::NaiveDate::try_from)
                .map_err(|e| state_error(e.to_string()))?;
            let ymd =
                (naive.year() as i64 * 10_000 + naive.month() as i64 * 100 + naive.day() as i64)
                    .to_string();
            let suspend_path = partition_file(&hive, "suspend_d", "trade_date", &ymd);
            let limit_path = partition_file(&hive, "stk_limit", "trade_date", &ymd);
            if !suspend_path.exists() || !limit_path.exists() {
                return Err(state_error(format!(
                    "daily state partition missing for {ymd}: suspend={} limit={}",
                    suspend_path.exists(),
                    limit_path.exists()
                )));
            }
            let mut daily_hash = Sha256::new();
            let suspended_bound = super::factor_coverage::inspect_file(
                &suspend_path,
                "state suspend_d",
                &mut daily_hash,
                source_grant,
            )?;
            let limit_grant = source_grant
                .checked_sub(suspended_bound)
                .ok_or_else(|| state_resource("suspension decoder exceeds state grant"))?;
            super::factor_coverage::inspect_file(
                &limit_path,
                "state stk_limit",
                &mut daily_hash,
                limit_grant,
            )?;
            let suspend = parquet(&suspend_path, "suspend_d")?;
            let limits = parquet(&limit_path, "stk_limit")?;
            let suspension_symbols = suspension_source_symbols(&symbol_set, code_history)?;
            let suspended = canonical_execution_set(
                suspension_sets(&suspend, suspension_symbols, &ymd, state_benchmark)?.0,
                code_history,
            );
            let whole_day = canonical_execution_set(
                whole_day_suspensions(&suspend, suspension_symbols),
                code_history,
            );
            let limit_by_symbol = resolved_published_limit_map(
                &limits,
                &symbol_set,
                &ymd,
                code_history,
                code_change_catalog,
            )?;
            for (i, symbol) in symbols.iter().enumerate() {
                let cell = t * instruments.len() + i;
                let participation_state = participation[cell];
                let observation = published_limit_with_listing(
                    &limit_by_symbol,
                    symbol,
                    participation_state,
                    &ymd,
                    &listing,
                    whole_day.contains(symbol) && suspended.contains(symbol),
                )?;
                let market = market_state_for_cell(
                    symbol,
                    &ymd,
                    &listing,
                    participation_state,
                    &observation,
                    &suspended,
                    prices[cell],
                )?;
                published_limits.push(PublishedLimitCell {
                    date: *date,
                    instrument: instruments[i],
                    observation,
                });
                output.push(DailyTradableCell {
                    market,
                    participation: participation_state,
                });
            }
            cutoffs.push(DailyCutoff {
                date: *date,
                cutoff_micros: decision_cutoff_micros,
                calendar_fingerprint: raw_benchmark.version.calendar.content_fingerprint.clone(),
            });
        }
        drop(listing);
        if historical_listing_source.is_some() || code_history.is_some() {
            let reopened = execution_listing_dates(
                &root,
                &cutoff,
                Some(raw_benchmark.version.as_of_micros),
                source_name,
                &symbol_set,
                allocation_budget_bytes - required as u64,
                false,
                code_history,
            )?;
            if reopened.historical != historical_listing_source
                || reopened.primary_identity.1 != listing_source.content_fingerprint
                || reopened.primary_identity.0
                    != format!(
                        "stock_basic/stock_basic.parquet@{}",
                        listing_source.observed_at
                    )
            {
                return Err(state_error(
                    "execution listing evidence changed during state materialization",
                ));
            }
        }
        if let Some(context) = code_history {
            context.validate_sources()?;
        }
        let mut wire = DailyTradableState {
            schema_version: "daily-tradable-state.v1".into(),
            state_rule_version: if security_code_history.is_some() {
                "cn-listed-stock-state.v6"
            } else if historical_listing_source.is_some() {
                "cn-listed-stock-state.v5"
            } else {
                "cn-listed-stock-state.v4"
            }
            .into(),
            market: "CN".into(),
            security_scope: CnListedSecurityScope::SseSzseBseListedStock,
            frequency_code: "1d".into(),
            dates: dates.to_vec(),
            instruments: instruments.to_vec(),
            decision_cutoffs: cutoffs,
            cells: output,
            limit_source,
            listing_source: Some(listing_source),
            historical_listing_source,
            security_code_history,
            limit_source_caliber: PublishedLimitSourceCaliber::ReconstructedHistoryAtRunCutoff,
            published_limits,
            mandatory_exit_source: TerminalEvidenceSource::Unavailable {
                reason: TerminalEvidenceUnavailableReason::NotRegisteredForRun,
            },
            terminal_recovery_source: TerminalEvidenceSource::Unavailable {
                reason: TerminalEvidenceUnavailableReason::NotRegisteredForRun,
            },
            delisting_evidence: Vec::new(),
            state_benchmark,
            input_version: raw_benchmark.version.clone(),
            participation_fingerprint: raw_benchmark
                .version
                .participation_fingerprint
                .clone()
                .unwrap_or_else(|| "full-axis".into()),
            payload_fingerprint: String::new(),
        };
        wire.payload_fingerprint = wire.computed_payload_fingerprint()?;
        wire.validate_axes()?;
        Ok(wire)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FieldName, Master, PanelInput, PanelPriceBasis, PanelSpec, Pool, SyncMode, Usage};
    use alfars_core::time::{Frequency, ProdCtx, VisibilityCtx};
    use serde::de::DeserializeOwned;

    struct RealStateFixture {
        env: AssembledDataEnv,
        pool: Pool,
        input: VersionedPanelInput,
        participation: Vec<ParticipationState>,
    }

    fn real_state_fixture(anchor: &str) -> RealStateFixture {
        real_state_from_daily_fixture(
            anchor,
            crate::testkit::tushare_daily_two_symbols_three_days(anchor),
        )
    }

    fn real_state_from_daily_fixture(
        anchor: &str,
        daily: crate::testkit::TushareDailyFixture,
    ) -> RealStateFixture {
        let crate::testkit::TushareDailyFixture {
            mut env,
            source,
            table,
            factor_table: _,
            symbols,
            window,
            calendar,
            as_of,
        } = daily;
        let (input, pool) = {
            let master = Master::new(&env.archive, &env.registry);
            let pool = env.pool(&master);
            env.feed
                .sync(
                    &pool,
                    &source,
                    &table.1,
                    SyncMode::FullBaseline,
                    Some(window),
                )
                .unwrap_or_else(|error| panic!("{anchor}: real Tushare sync failed: {error:?}"));
            let output_fields = vec![FieldName::new("open")];
            let inputs = symbols
                .iter()
                .map(|symbol| {
                    PanelInput::new(
                        table.1,
                        crate::storage::sources::stable_instrument_id(symbol),
                        output_fields.clone(),
                    )
                })
                .collect::<Vec<_>>();
            let spec = PanelSpec::try_new(
                &env.registry,
                &env.symbol_ids,
                "CN".into(),
                inputs,
                output_fields,
                window,
                as_of,
                Frequency::D1,
                None,
                Usage::Research,
                PanelPriceBasis::Raw,
            )
            .expect("real state PanelSpec");
            let panel = pool
                .panel(&VisibilityCtx::Prod(ProdCtx), calendar.as_ref(), &spec)
                .expect("real state raw-open panel");
            let version = StablePanelVersion::from_runtime(
                panel.version(),
                panel.dates(),
                panel.instruments(),
                &env.registry,
                "1d",
                Some("real-state-participation.v1".into()),
                Some("raw-state-benchmark.v1".into()),
            )
            .expect("stable real panel version");
            (
                VersionedPanelInput {
                    core: panel.core().clone(),
                    version,
                },
                pool,
            )
        };
        let participation = vec![
            ParticipationState::InUniverse;
            input.core.dates().len() * input.core.instruments().len()
        ];
        RealStateFixture {
            env,
            pool,
            input,
            participation,
        }
    }

    fn materialize(fixture: &RealStateFixture) -> DailyTradableState {
        fixture
            .env
            .daily_tradable_state(
                &fixture.input,
                &fixture.participation,
                StateBenchmark::Open,
                128 * 1024 * 1024,
            )
            .expect("real daily state")
    }

    fn canonical_state_parity(state: &DailyTradableState) {
        // The previous implementation is retained only as a small genuine-wire
        // regression reference, never in production resource accounting.
        let mut previous = state.clone();
        previous.payload_fingerprint.clear();
        let expected = serde_json::to_vec(&previous).unwrap();
        assert_eq!(
            serde_json::to_vec(&CanonicalDailyTradableState(state)).unwrap(),
            expected
        );
        assert_eq!(
            state.computed_payload_fingerprint().unwrap(),
            format!("{:x}", Sha256::digest(&expected))
        );
    }

    fn genuine_state_suffix(fixture: &RealStateFixture, first: usize) -> VersionedPanelInput {
        let original = &fixture.input;
        let dates = original.core.dates();
        assert!(first > 0 && first < dates.len());
        let fields = vec![FieldName::new("open")];
        let inputs = original
            .version
            .inputs
            .iter()
            .map(|input| {
                PanelInput::new(
                    fixture
                        .env
                        .registry
                        .resolve(&input.source.current.dataset_key)
                        .unwrap(),
                    input.instrument,
                    fields.clone(),
                )
            })
            .collect();
        let spec = PanelSpec::try_new(
            &fixture.env.registry,
            &fixture.env.symbol_ids,
            "CN".into(),
            inputs,
            fields,
            alfars_core::time::DateRange::new(
                Date::try_from(dates[first]).unwrap(),
                Date::try_from(*dates.last().unwrap()).unwrap(),
            )
            .unwrap(),
            Timestamp::from_micros(original.version.as_of_micros),
            Frequency::D1,
            None,
            Usage::Research,
            PanelPriceBasis::Raw,
        )
        .unwrap();
        let calendar = fixture.env.bound_calendar().unwrap();
        // Archive lineage does not retain the Pool's row buffers. Reuse the
        // already synchronized Pool as well as its genuine archive revision.
        let panel = fixture
            .pool
            .panel(&VisibilityCtx::Prod(ProdCtx), calendar.as_ref(), &spec)
            .unwrap();
        assert_eq!(panel.dates(), &dates[first..]);
        assert_eq!(panel.instruments(), original.core.instruments());
        let offset = first
            .checked_mul(original.core.instruments().len())
            .unwrap();
        assert_eq!(
            panel.core().channel_values(0).unwrap().len(),
            original.core.channel_values(0).unwrap()[offset..].len()
        );
        for (actual, expected) in panel
            .core()
            .channel_values(0)
            .unwrap()
            .iter()
            .zip(&original.core.channel_values(0).unwrap()[offset..])
        {
            assert_eq!(actual.to_bits(), expected.to_bits());
        }
        assert_eq!(
            panel.core().channel_missing(0).unwrap(),
            &original.core.channel_missing(0).unwrap()[offset..]
        );
        let version = StablePanelVersion::from_runtime(
            panel.version(),
            panel.dates(),
            panel.instruments(),
            &fixture.env.registry,
            "1d",
            original.version.participation_fingerprint.clone(),
            original.version.methodology_version.clone(),
        )
        .unwrap();
        assert_eq!(version.inputs, original.version.inputs);
        assert_eq!(version.calendar, original.version.calendar);
        assert_eq!(version.as_of_micros, original.version.as_of_micros);
        assert_eq!(
            version.security_code_history,
            original.version.security_code_history
        );
        assert_ne!(version.fingerprint, original.version.fingerprint);
        VersionedPanelInput {
            core: panel.core().clone(),
            version,
        }
    }

    fn historical_state_fixture(anchor: &str) -> RealStateFixture {
        historical_state_fixture_on_days(
            anchor,
            [
                Date::from_civil(2011, 1, 4).unwrap(),
                Date::from_civil(2011, 1, 5).unwrap(),
                Date::from_civil(2011, 1, 6).unwrap(),
            ],
        )
    }

    fn historical_state_fixture_on_days(anchor: &str, dates: [Date; 3]) -> RealStateFixture {
        let mut daily = crate::testkit::tushare_daily_historical_symbols_window(
            anchor,
            dates[0],
            dates[2],
            Some(dates.len()),
            &["000001.SZ", "000022.SZ", "000043.SZ", "300114.SZ"],
        );
        // The explicit research cutoff admits the retained October observations;
        // the calendar's earlier fetch time is not the research cutoff.
        daily.as_of = Timestamp::from_civil_utc(2026, 10, 4, 3, 22, 30, 0).unwrap();
        let fixture = real_state_from_daily_fixture(anchor, daily);
        assert_eq!(
            fixture
                .input
                .core
                .dates()
                .iter()
                .map(|date| Date::try_from(*date).unwrap())
                .collect::<Vec<_>>(),
            dates,
            "{anchor}: bound panel dates must match the fixed genuine source window"
        );
        fixture
    }

    #[test]
    fn daily_state_historical_listing_real() {
        let fixture = historical_state_fixture("daily_state_historical_listing_real");
        let state = materialize(&fixture);
        let suffix_input = genuine_state_suffix(&fixture, 1);
        assert_eq!(state.state_rule_version, "cn-listed-stock-state.v5");
        let requested: BTreeSet<_> = ["000001.SZ", "000022.SZ", "000043.SZ", "300114.SZ"]
            .into_iter()
            .map(crate::storage::sources::stable_instrument_id)
            .collect();
        assert_eq!(
            state.instruments.iter().copied().collect::<BTreeSet<_>>(),
            requested
        );
        assert_eq!(state.dates.len(), 3);
        let supplement = state.historical_listing_source.as_ref().unwrap();
        let expected = BTreeMap::from([
            ("000022.SZ", Date::from_civil(1993, 5, 5).unwrap()),
            ("000043.SZ", Date::from_civil(1994, 9, 28).unwrap()),
            ("300114.SZ", Date::from_civil(2010, 8, 27).unwrap()),
        ]);
        assert_eq!(supplement.dates.len(), expected.len());
        for record in &supplement.dates {
            assert_eq!(record.listing_date, expected[record.symbol.as_str()]);
        }
        let root = fixture
            .env
            .strict_tushare_root(&supplement.source_name)
            .unwrap();
        let symbols: BTreeSet<_> = fixture.env.symbol_ids.values().cloned().collect();
        let cutoff = crate::legacy::execution::account_market::compact_cutoff(
            fixture.input.version.as_of_micros,
        )
        .unwrap();
        let primary = daily_listing_dates(&root, &cutoff, 8 * 1024 * 1024, false).unwrap();
        for symbol in expected.keys() {
            assert!(!primary.0.contains_key(*symbol));
        }
        let coverage_resolution = execution_listing_dates(
            &root,
            &state.listing_source.as_ref().unwrap().observed_at,
            Some(fixture.input.version.as_of_micros),
            &supplement.source_name,
            &symbols,
            256 * 1024 * 1024,
            true,
            None,
        )
        .unwrap();
        assert_eq!(coverage_resolution.historical.as_ref(), Some(supplement));
        assert_eq!(
            coverage_resolution.dates["000001.SZ"],
            primary.0["000001.SZ"]
        );
        assert!(coverage_resolution.peak_bytes <= 256 * 1024 * 1024);
        let prices = fixture.input.core.channel_values(0).unwrap();
        let m = state.instruments.len();
        for (row, date) in state.dates.iter().enumerate() {
            let ymd = Date::try_from(*date)
                .and_then(chrono::NaiveDate::try_from)
                .unwrap()
                .format("%Y%m%d")
                .to_string();
            let members = symbols.clone();
            let opens = state
                .instruments
                .iter()
                .enumerate()
                .map(|(i, id)| {
                    (
                        fixture.env.symbol_ids[&id.as_u64()].clone(),
                        prices[row * m + i],
                    )
                })
                .collect();
            inspect_daily_execution_coverage(
                &root,
                &ymd,
                &members,
                &symbols,
                &opens,
                &coverage_resolution.dates,
                None,
            )
            .unwrap();
        }
        let lease = crate::legacy::research::lake_lock::FetchLock::acquire(&root).unwrap();
        assert!(
            fixture
                .env
                .daily_tradable_state(
                    &fixture.input,
                    &fixture.participation,
                    StateBenchmark::Open,
                    256 * 1024 * 1024
                )
                .is_err(),
            "public entry must acquire its source lease"
        );
        let state_resolution = execution_listing_dates(
            &root,
            &cutoff,
            Some(fixture.input.version.as_of_micros),
            &supplement.source_name,
            &symbols,
            256 * 1024 * 1024,
            false,
            None,
        )
        .unwrap();
        let mut daily_peak = 0;
        for day in &state.dates {
            let ymd = Date::try_from(*day)
                .and_then(chrono::NaiveDate::try_from)
                .unwrap()
                .format("%Y%m%d")
                .to_string();
            let mut hash = Sha256::new();
            let mut pair = 0;
            for table in ["suspend_d", "stk_limit"] {
                pair += super::super::factor_coverage::inspect_file(
                    &partition_file(&root.join("hive"), table, "trade_date", &ymd),
                    table,
                    &mut hash,
                    256 * 1024 * 1024,
                )
                .unwrap();
            }
            daily_peak = daily_peak.max(pair);
        }
        let exact = daily_state_owner_bound(&fixture.input).unwrap() as u64
            + state_resolution
                .peak_bytes
                .max(state_resolution.retained_bytes + daily_peak);
        let borrowed = fixture
            .env
            .daily_tradable_state_under_lease(
                &fixture.input,
                &fixture.participation,
                StateBenchmark::Open,
                exact,
                &lease,
            )
            .unwrap();
        assert_eq!(
            borrowed, state,
            "public and borrowed-lease paths must be exact"
        );
        let suffix_grant = daily_state_owner_bound(&suffix_input).unwrap() as u64
            + state_resolution
                .peak_bytes
                .max(state_resolution.retained_bytes + daily_peak);
        let suffix = fixture
            .env
            .daily_tradable_state_under_lease(
                &suffix_input,
                &fixture.participation[m..],
                StateBenchmark::Open,
                suffix_grant,
                &lease,
            )
            .unwrap();
        assert_eq!(suffix.dates, state.dates[1..]);
        assert_eq!(suffix.instruments, state.instruments);
        assert_eq!(suffix.decision_cutoffs, state.decision_cutoffs[1..]);
        assert_eq!(suffix.cells, state.cells[m..]);
        assert_eq!(suffix.published_limits, state.published_limits[m..]);
        assert_eq!(suffix.listing_source, state.listing_source);
        assert_eq!(
            suffix.historical_listing_source,
            state.historical_listing_source
        );
        assert_eq!(suffix.security_code_history, state.security_code_history);
        assert_eq!(
            suffix.limit_source.source_name,
            state.limit_source.source_name
        );
        assert_eq!(
            suffix.limit_source.source_configuration_fingerprint,
            state.limit_source.source_configuration_fingerprint
        );
        assert_eq!(
            suffix.limit_source.run_cutoff_micros,
            state.limit_source.run_cutoff_micros
        );
        assert_eq!(suffix.limit_source.product, state.limit_source.product);
        assert_eq!(
            suffix.limit_source.source_schema_major,
            state.limit_source.source_schema_major
        );
        assert_eq!(
            suffix.limit_source.source_schema_minor,
            state.limit_source.source_schema_minor
        );
        assert_eq!(suffix.limit_source_caliber, state.limit_source_caliber);
        assert_eq!(suffix.input_version, suffix_input.version);
        assert_ne!(suffix.payload_fingerprint, state.payload_fingerprint);
        canonical_state_parity(&state);
        canonical_state_parity(&suffix);
        assert!(
            daily_state_owner_bound(&suffix_input).unwrap()
                < daily_state_owner_bound(&fixture.input).unwrap()
        );
        assert!(
            matches!(
                fixture.env.daily_tradable_state_under_lease(
                    &fixture.input,
                    &fixture.participation,
                    StateBenchmark::Open,
                    exact - 1,
                    &lease
                ),
                Err(DataError::ResourceLimit { .. })
            ),
            "one byte below actual genuine admission boundary must reject"
        );
        let wrong_root = tempfile::tempdir().unwrap();
        let wrong_lease =
            crate::legacy::research::lake_lock::FetchLock::acquire(wrong_root.path()).unwrap();
        assert!(
            fixture
                .env
                .daily_tradable_state_under_lease(
                    &fixture.input,
                    &fixture.participation,
                    StateBenchmark::Open,
                    exact,
                    &wrong_lease
                )
                .is_err()
        );
        if let Some(output) = std::env::var_os("ALFARS_TEST_HISTORICAL_LISTING_DIR") {
            let output = PathBuf::from(output);
            std::fs::create_dir_all(&output).unwrap();
            std::fs::write(
                output.join("state.json"),
                serde_json::to_vec_pretty(&state).unwrap(),
            )
            .unwrap();
            std::fs::write(
                output.join("raw-open.json"),
                serde_json::to_vec(&prices).unwrap(),
            )
            .unwrap();
            std::fs::write(
                output.join("symbols.json"),
                serde_json::to_vec(&fixture.env.symbol_ids).unwrap(),
            )
            .unwrap();
            std::fs::write(output.join("allocation.json"), serde_json::to_vec_pretty(&serde_json::json!({
                "exact_bytes":exact, "one_byte_short_rejected":true,
                "source_peak":state_resolution.peak_bytes,"listing_retained":state_resolution.retained_bytes,
                "daily_pair_peak":daily_peak,"owner_bound":daily_state_owner_bound(&fixture.input).unwrap()
            })).unwrap()).unwrap();
        }
    }

    #[test]
    fn daily_state_historical_listing_wire_real() {
        let fixture = historical_state_fixture("daily_state_historical_listing_wire_real");
        let state = materialize(&fixture);
        canonical_state_parity(&state);
        let bytes = serde_json::to_vec(&state).unwrap();
        let reopened: DailyTradableState = serde_json::from_slice(&bytes).unwrap();
        reopened.validate_axes().unwrap();
        assert_eq!(serde_json::to_vec(&reopened).unwrap(), bytes);
        for version in 1..=4 {
            let mut wrong = state.clone();
            wrong.state_rule_version = format!("cn-listed-stock-state.v{version}");
            if version < 3 {
                wrong.listing_source = None;
            }
            wrong.payload_fingerprint = wrong.computed_payload_fingerprint().unwrap();
            assert!(
                wrong.validate_axes().is_err(),
                "old version accepted historical evidence"
            );
        }
        let mut unknown = serde_json::to_value(&state).unwrap();
        unknown["historical_listing_source"]["delist_date"] = serde_json::json!(20190101);
        assert!(serde_json::from_value::<DailyTradableState>(unknown).is_err());
        let old_fixture = real_state_fixture("historical_listing_primary_lower_bound");
        let old = materialize(&old_fixture);
        canonical_state_parity(&old);
        assert_eq!(old.state_rule_version, "cn-listed-stock-state.v4");
        assert!(old.historical_listing_source.is_none());
        assert!(
            !serde_json::to_string(&old)
                .unwrap()
                .contains("historical_listing_source")
        );
        // The historical genuine v6 carrier retains its original v1 history
        // rule and must be rejected by the current strict snapshot validator.
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(
            ".artifacts/verification/security-code-history/consumers-round2/consumers-artifacts/state.json",
        );
        let mut bytes = Vec::new();
        std::fs::File::open(path)
            .expect("historical genuine v6 state carrier is required")
            .take(1024 * 1024 + 1)
            .read_to_end(&mut bytes)
            .unwrap();
        assert!(bytes.len() <= 1024 * 1024);
        let historical: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(historical["state_rule_version"], "cn-listed-stock-state.v6");
        assert_eq!(
            historical["security_code_history"]["rule_version"],
            "tushare-security-code-history.v1"
        );
        assert!(serde_json::from_slice::<DailyTradableState>(&bytes).is_err());

        // The separately acquired genuine current carrier is mandatory. Its
        // stored identities are validated unchanged before canonical parity.
        let path = std::env::var_os("ALFARS_TEST_CURRENT_V6_STATE")
            .expect("ALFARS_TEST_CURRENT_V6_STATE must name the genuine current v6 carrier");
        bytes.clear();
        std::fs::File::open(PathBuf::from(path))
            .expect("genuine current v6 state carrier is required")
            .take(1024 * 1024 + 1)
            .read_to_end(&mut bytes)
            .unwrap();
        assert!(bytes.len() <= 1024 * 1024);
        let v6: DailyTradableState = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v6.state_rule_version, "cn-listed-stock-state.v6");
        assert_eq!(
            v6.security_code_history
                .as_ref()
                .unwrap()
                .profile_for_canonical("001914.SZ")
                .unwrap()
                .rule_version(),
            "tushare-security-code-history.v2"
        );
        v6.validate_axes().unwrap();
        canonical_state_parity(&v6);
        assert_eq!(
            v6.computed_payload_fingerprint().unwrap(),
            v6.payload_fingerprint
        );
    }

    #[test]
    fn daily_state_historical_listing_rejections_real() {
        // Genuine archived listing evidence cannot replace an absent raw price.
        // Retain the original failed window as a production rejection anchor.
        {
            let missing = historical_state_fixture_on_days(
                "daily_state_historical_listing_missing_price_real",
                [
                    Date::from_civil(2018, 1, 2).unwrap(),
                    Date::from_civil(2018, 1, 3).unwrap(),
                    Date::from_civil(2018, 1, 4).unwrap(),
                ],
            );
            let error = match missing.env.daily_tradable_state(
                &missing.input,
                &missing.participation,
                StateBenchmark::Open,
                128 * 1024 * 1024,
            ) {
                Err(DataError::Internal { reason }) => reason,
                other => panic!("expected genuine missing-price rejection, got {other:?}"),
            };
            assert_eq!(
                error,
                "raw state benchmark missing/invalid for 000022.SZ on 20180102"
            );
            if let Some(output) = std::env::var_os("ALFARS_TEST_HISTORICAL_LISTING_DIR") {
                let output = PathBuf::from(output);
                std::fs::create_dir_all(&output).unwrap();
                let dates = missing
                    .input
                    .core
                    .dates()
                    .iter()
                    .map(|date| Date::try_from(*date).unwrap().days())
                    .collect::<Vec<_>>();
                std::fs::write(
                    output.join("missing-price-rejection.json"),
                    serde_json::to_vec_pretty(&serde_json::json!({
                        "dates": dates, "symbol": "000022.SZ", "error": error
                    }))
                    .unwrap(),
                )
                .unwrap();
            }
        }
        let fixture = historical_state_fixture("daily_state_historical_listing_rejections_real");
        let state = materialize(&fixture);
        for mutation in 0..10 {
            let mut bad = state.clone();
            let evidence = bad.historical_listing_source.as_mut().unwrap();
            let instrument = evidence.dates[0].instrument;
            match mutation {
                0 => evidence.dates.push(evidence.dates[0].clone()),
                1 => evidence.run_cutoff_micros += 1,
                2 => evidence.latest_observation_micros = evidence.run_cutoff_micros + 1,
                3 => evidence.source_name.push_str("_different"),
                4 => {
                    evidence.dates[0].instrument =
                        crate::storage::sources::stable_instrument_id("000001.SZ")
                }
                5 => evidence.dates[0].listing_date = Date::from_civil(2027, 1, 1).unwrap(),
                6 => evidence.dates.clear(),
                7 => evidence.product = "daily".into(),
                8 | 9 => {
                    let index = bad.instruments.binary_search(&instrument).unwrap();
                    bad.cells[index].market = Some(MarketTradableState::Delisted);
                    if mutation == 9 {
                        bad.published_limits[index].observation =
                            PublishedLimitObservation::NotRequiredDelisted {
                                delist_date: Date::try_from(bad.dates[0]).unwrap(),
                            };
                    }
                }
                _ => unreachable!(),
            }
            bad.payload_fingerprint = bad.computed_payload_fingerprint().unwrap();
            assert!(
                bad.validate_axes().is_err(),
                "mutation {mutation} accepted after rehash"
            );
        }
        // Structural corruption of genuine wire metadata, not alternative
        // authoritative listing facts or fabricated market observations.
        let record_index = state
            .historical_listing_source
            .as_ref()
            .unwrap()
            .dates
            .iter()
            .position(|record| {
                let column = state.instruments.binary_search(&record.instrument).unwrap();
                state.cells[column].participation == ParticipationState::InUniverse
                    && state.cells[column].market.is_some()
            })
            .expect("genuine historical first-row participation witness");
        let mut before = state.clone();
        before.historical_listing_source.as_mut().unwrap().dates[record_index].listing_date =
            Date::try_from(state.dates[1]).unwrap();
        before.payload_fingerprint = before.computed_payload_fingerprint().unwrap();
        assert!(
            matches!(before.validate_axes(), Err(DataError::Internal { reason })
            if reason == "historical listing cannot establish terminal or pre-listing participation")
        );
        let mut equal = state.clone();
        equal.historical_listing_source.as_mut().unwrap().dates[record_index].listing_date =
            Date::try_from(state.dates[0]).unwrap();
        equal.payload_fingerprint = equal.computed_payload_fingerprint().unwrap();
        equal
            .validate_axes()
            .expect("structural listing-day equality uses strict before comparison");
        let mut invalid = state.clone();
        invalid.historical_listing_source.as_mut().unwrap().dates[record_index].listing_date =
            Date::from_days(u32::MAX);
        invalid.payload_fingerprint = invalid.computed_payload_fingerprint().unwrap();
        assert!(
            matches!(invalid.validate_axes(), Err(DataError::Internal { reason })
            if reason == "historical listing civil date is invalid")
        );
        let root = fixture
            .env
            .strict_tushare_root(&state.limit_source.source_name)
            .unwrap();
        let requested = ["000022.SZ".to_owned()].into();
        let primary_cutoff = &state.listing_source.as_ref().unwrap().observed_at;
        assert!(matches!(
            execution_listing_dates(
                &root,
                primary_cutoff,
                Some(fixture.input.version.as_of_micros),
                &state.limit_source.source_name,
                &requested,
                1,
                false,
                None,
            ),
            Err(DataError::ResourceLimit { .. })
        ));
        let legacy = execution_listing_dates(
            &root,
            primary_cutoff,
            None,
            &state.limit_source.source_name,
            &requested,
            128 * 1024 * 1024,
            false,
            None,
        )
        .unwrap();
        assert!(legacy.historical.is_none());
        assert!(!legacy.dates.contains_key("000022.SZ"));
        let before_archive =
            crate::legacy::execution::account_market::observed_at_micros(primary_cutoff).unwrap();
        assert!(
            execution_listing_dates(
                &root,
                primary_cutoff,
                Some(before_archive),
                &state.limit_source.source_name,
                &requested,
                128 * 1024 * 1024,
                false,
                None,
            )
            .is_err()
        );
    }

    #[test]
    fn data_streamed_state_hash_matches_genuine_wire() {
        let fixture = real_state_fixture("data_streamed_state_hash_matches_genuine_wire");
        let mut state = materialize(&fixture);
        canonical_state_parity(&state);
        let expected = state.payload_fingerprint.clone();
        state.payload_fingerprint.clear();
        assert_eq!(
            expected,
            format!("{:x}", Sha256::digest(serde_json::to_vec(&state).unwrap()))
        );
        assert_eq!(payload_hash(&state).unwrap(), expected);
        for input in &fixture.input.version.inputs {
            assert_eq!(
                payload_hash(&input.source).unwrap(),
                format!(
                    "{:x}",
                    Sha256::digest(serde_json::to_vec(&input.source).unwrap())
                )
            );
        }
    }

    fn assert_wire<T: serde::Serialize + DeserializeOwned + Clone>() {}

    #[test]
    fn data_stable_wire_public_shape_compiles() {
        assert_wire::<StablePanelVersion>();
        assert_wire::<CalendarAnnualization>();
        assert_wire::<DailyTradableState>();
        assert_wire::<PublishedLimitSnapshot>();
    }

    #[test]
    fn data_persisted_wire_excludes_runtime_carriers() {
        let fixture = real_state_fixture("data_persisted_wire_excludes_runtime_carriers");
        let encoded = serde_json::to_string(&materialize(&fixture)).expect("state encode");
        for forbidden in [
            ["Dataset", "Handle"].concat(),
            ["Data", "Version"].concat(),
            ["Panel", "Version"].concat(),
            ["Frequency", "::"].concat(),
        ] {
            assert!(
                !encoded.contains(&forbidden),
                "runtime carrier leaked: {forbidden}"
            );
        }
    }

    #[test]
    fn daily_state_public_signature_shape_compiles() {
        let call: fn(
            &AssembledDataEnv,
            &VersionedPanelInput,
            &[ParticipationState],
            StateBenchmark,
            u64,
        ) -> Result<DailyTradableState, DataError> = AssembledDataEnv::daily_tradable_state;
        let _ = call;
    }

    #[test]
    fn daily_state_source_axis_and_dependency_real_data() {
        let fixture = real_state_fixture("daily_state_source_axis_and_dependency_real_data");
        let state = materialize(&fixture);
        assert_eq!(state.dates, fixture.input.core.dates());
        assert_eq!(state.instruments, fixture.input.core.instruments());
        assert_eq!(
            state.cells.len(),
            state.dates.len() * state.instruments.len()
        );
        assert_eq!(state.input_version, fixture.input.version);
        assert_eq!(
            state.limit_source.source_name,
            state.input_version.calendar.source_name
        );
    }

    #[test]
    fn daily_state_wire_stable_lineage_roundtrip_real_data() {
        let fixture = real_state_fixture("daily_state_wire_stable_lineage_roundtrip_real_data");
        let state = materialize(&fixture);
        let encoded = serde_json::to_string(&state).expect("state encode");
        let decoded: DailyTradableState = serde_json::from_str(&encoded).expect("state decode");
        assert_eq!(decoded, state);
        decoded.validate_axes().expect("decoded state validates");
    }

    #[test]
    fn panel_version_wire_calendar_universe_lower_bound_real_data() {
        let fixture =
            real_state_fixture("panel_version_wire_calendar_universe_lower_bound_real_data");
        let version = &fixture.input.version;
        assert_eq!(version.schema_version, "panel-version.v1");
        assert_eq!(version.calendar.source_name, "tushare_daily");
        assert_eq!(version.calendar.market, "CN");
        assert_eq!(
            version.participation_fingerprint.as_deref(),
            Some("real-state-participation.v1")
        );
        let value = serde_json::to_value(version).expect("panel version value");
        assert!(
            value.get("universe").is_some(),
            "stable wire retains universe lineage slot"
        );
    }

    #[test]
    fn suspend_resume_timing_real_data() {
        let fixture = real_state_fixture("suspend_resume_timing_real_data");
        let root = fixture
            .env
            .strict_tushare_root("tushare_daily")
            .expect("registered source root");
        let hive = root.join("hive");
        let suspended_batch = parquet(
            &partition_file(&hive, "suspend_d", "trade_date", "20220406"),
            "suspend_d",
        )
        .expect("real suspension partition");
        let suspended_symbols = ["000065.SZ".to_string()].into_iter().collect();
        let (suspended, resumed) = suspension_sets(
            &suspended_batch,
            &suspended_symbols,
            "20220406",
            StateBenchmark::Open,
        )
        .expect("real suspension decode");
        assert!(suspended.contains("000065.SZ"));
        assert!(resumed.is_empty());

        let resumed_batch = parquet(
            &partition_file(&hive, "suspend_d", "trade_date", "20130812"),
            "suspend_d",
        )
        .expect("real resumption partition");
        let resumed_symbols = ["000719.SZ".to_string()].into_iter().collect();
        let (suspended, resumed) = suspension_sets(
            &resumed_batch,
            &resumed_symbols,
            "20130812",
            StateBenchmark::Open,
        )
        .expect("real resumption decode");
        assert!(suspended.is_empty());
        assert!(resumed.contains("000719.SZ"));

        let intraday_batch = parquet(
            &partition_file(&hive, "suspend_d", "trade_date", "20230615"),
            "suspend_d",
        )
        .expect("real intraday suspension partition");
        let intraday_symbols = ["688065.SH".to_string()].into_iter().collect();
        let (open_suspended, _) = suspension_sets(
            &intraday_batch,
            &intraday_symbols,
            "20230615",
            StateBenchmark::Open,
        )
        .expect("real intraday open decode");
        let (close_suspended, _) = suspension_sets(
            &intraday_batch,
            &intraday_symbols,
            "20230615",
            StateBenchmark::Close,
        )
        .expect("real intraday close decode");
        assert!(open_suspended.is_empty());
        assert!(close_suspended.contains("688065.SH"));
        // A genuine timed halt at Close cannot excuse a missing price-limit
        // observation. Remove only the copied real limit entry for this probe.
        assert!(whole_day_suspensions(&intraday_batch, &intraday_symbols).is_empty());
        let real_limits = parquet(
            &partition_file(&hive, "stk_limit", "trade_date", "20230615"),
            "stk_limit",
        )
        .unwrap();
        let mut limits = published_limit_map(&real_limits, &intraday_symbols, "20230615").unwrap();
        assert!(limits.remove("688065.SH").is_some());
        let cutoff = crate::legacy::execution::account_market::compact_cutoff(
            fixture.input.version.as_of_micros,
        )
        .unwrap();
        let (listing, _) = daily_listing_dates(&root, &cutoff, 8 * 1024 * 1024, false).unwrap();
        assert!(
            published_limit_with_listing(
                &limits,
                "688065.SH",
                ParticipationState::InUniverse,
                "20230615",
                &listing,
                whole_day_suspensions(&intraday_batch, &intraday_symbols).contains("688065.SH")
                    && close_suspended.contains("688065.SH"),
            )
            .is_err()
        );

        let actual_full_day = parquet(
            &partition_file(&hive, "suspend_d", "trade_date", "20140425"),
            "suspend_d",
        )
        .unwrap();
        let full_day_symbols = BTreeSet::from(["000061.SZ".to_owned()]);
        assert!(whole_day_suspensions(&actual_full_day, &full_day_symbols).contains("000061.SZ"));
        let timing_column = actual_full_day.schema().index_of("suspend_timing").unwrap();
        let missing_column = actual_full_day
            .project(
                &(0..actual_full_day.num_columns())
                    .filter(|i| *i != timing_column)
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        assert!(whole_day_suspensions(&missing_column, &full_day_symbols).is_empty());

        // Authentic early partitions can infer the Null type when every
        // provider timing is null. This is distinct from an absent column.
        let null_timing = parquet(
            &partition_file(&hive, "suspend_d", "trade_date", "20110503"),
            "suspend_d",
        )
        .unwrap();
        assert_eq!(
            null_timing
                .column_by_name("suspend_timing")
                .unwrap()
                .data_type(),
            &arrow::datatypes::DataType::Null
        );
        let null_symbols = BTreeSet::from(["000059.SZ".to_owned()]);
        assert_eq!(
            whole_day_suspensions(&null_timing, &null_symbols),
            null_symbols
        );
        let null_limits = published_limit_map(
            &parquet(
                &partition_file(&hive, "stk_limit", "trade_date", "20110503"),
                "stk_limit",
            )
            .unwrap(),
            &null_symbols,
            "20110503",
        )
        .unwrap();
        assert!(!null_limits.contains_key("000059.SZ"));
        for benchmark in [StateBenchmark::Open, StateBenchmark::Close] {
            let (suspended, _) =
                suspension_sets(&null_timing, &null_symbols, "20110503", benchmark).unwrap();
            assert!(suspended.contains("000059.SZ"));
            assert_eq!(
                published_limit_with_listing(
                    &null_limits,
                    "000059.SZ",
                    ParticipationState::InUniverse,
                    "20110503",
                    &listing,
                    true,
                )
                .unwrap(),
                PublishedLimitObservation::NotRequiredSuspended
            );
        }

        let resumed_with_halt_batch = parquet(
            &partition_file(&hive, "suspend_d", "trade_date", "20240605"),
            "suspend_d",
        )
        .expect("real resumed-with-halt partition");
        let resumed_with_halt_symbols = ["600647.SH".to_string()].into_iter().collect();
        let (suspended, resumed) = suspension_sets(
            &resumed_with_halt_batch,
            &resumed_with_halt_symbols,
            "20240605",
            StateBenchmark::Open,
        )
        .expect("real resumed-with-halt decode");
        assert!(suspended.contains("600647.SH"));
        assert!(resumed.contains("600647.SH"));

        // GAC announcement 2026-049 confirms suspension on this date:
        // https://static.cninfo.com.cn/finalpage/2026-09-15/1225564444.PDF
        let coexist_batch = parquet(
            &partition_file(&hive, "suspend_d", "trade_date", "20260915"),
            "suspend_d",
        )
        .expect("authentic null S/R partition");
        let coexist_symbols = BTreeSet::from(["601238.SH".to_string()]);
        let coexist_rows = (0..coexist_batch.num_rows())
            .filter(|row| cell_str(&coexist_batch, "ts_code", *row) == Some("601238.SH"))
            .collect::<Vec<_>>();
        assert_eq!(coexist_rows.len(), 2);
        assert!(
            coexist_rows
                .iter()
                .all(|row| { cell_str(&coexist_batch, "suspend_timing", *row).is_none() })
        );
        assert_eq!(
            coexist_rows
                .iter()
                .map(|row| cell_str(&coexist_batch, "suspend_type", *row).unwrap())
                .collect::<BTreeSet<_>>(),
            BTreeSet::from(["R", "S"])
        );
        for benchmark in [StateBenchmark::Open, StateBenchmark::Close] {
            let decoded = suspension_sets(&coexist_batch, &coexist_symbols, "20260915", benchmark)
                .expect("issuer-backed same-day S/R decode");
            assert_eq!(decoded, (coexist_symbols.clone(), coexist_symbols.clone()));
            // Reorder and repeat only genuine observations; no invented rows.
            let indices = arrow::array::UInt32Array::from(
                coexist_rows
                    .iter()
                    .rev()
                    .chain(coexist_rows.iter())
                    .map(|row| u32::try_from(*row).unwrap())
                    .collect::<Vec<_>>(),
            );
            let repeated = arrow::compute::take_record_batch(&coexist_batch, &indices)
                .expect("permute authentic suspension rows");
            assert_eq!(
                suspension_sets(&repeated, &coexist_symbols, "20260915", benchmark)
                    .expect("order and repetition invariant"),
                decoded
            );
        }
        for (batch, symbols, date) in [
            (&suspended_batch, &suspended_symbols, "20220406"),
            (&resumed_batch, &resumed_symbols, "20130812"),
            (&intraday_batch, &intraday_symbols, "20230615"),
            (
                &resumed_with_halt_batch,
                &resumed_with_halt_symbols,
                "20240605",
            ),
            (&coexist_batch, &coexist_symbols, "20260915"),
        ] {
            let (expected, _) = suspension_sets(batch, symbols, date, StateBenchmark::Close)
                .expect("factor Close state");
            let account = crate::legacy::execution::account_market::suspended_symbols_at_close(
                batch,
                &symbols.iter().cloned().collect::<Vec<_>>(),
                date,
            )
            .expect("account Close state");
            assert_eq!(account, expected.into_iter().collect::<Vec<_>>());
        }

        // Parser protocol checks are not fabricated market observations.
        for (timing, open, close) in [
            ("09:30-15:00", true, true),
            ("09:30-10:00", true, false),
            ("15:01-15:30", false, false),
            ("09:30:00-09:30:00,15:00-15:00", true, true),
        ] {
            for (benchmark, expected) in
                [(StateBenchmark::Open, open), (StateBenchmark::Close, close)]
            {
                assert_eq!(
                    timing_blocks_benchmark(timing, benchmark).unwrap(),
                    expected
                );
                assert!(
                    !suspension_row_blocks_benchmark(
                        Some("R"),
                        None,
                        "601238.SH",
                        "20260915",
                        benchmark
                    )
                    .unwrap()
                );
                assert!(
                    suspension_row_blocks_benchmark(
                        Some("R"),
                        Some(timing),
                        "601238.SH",
                        "20260915",
                        benchmark
                    )
                    .is_err()
                );
            }
        }
        for malformed in [
            "",
            "15:30-09:30",
            "09:30-15:00,invalid",
            "09:30-15:00,24:00-25:00",
        ] {
            for benchmark in [StateBenchmark::Open, StateBenchmark::Close] {
                assert!(timing_blocks_benchmark(malformed, benchmark).is_err());
            }
        }
        for suspend_type in [None, Some("unknown")] {
            assert!(
                suspension_row_blocks_benchmark(
                    suspend_type,
                    None,
                    "601238.SH",
                    "20260915",
                    StateBenchmark::Open
                )
                .is_err()
            );
        }
    }

    #[test]
    fn terminal_evidence_role_unavailable_fingerprinted_real_data() {
        let fixture =
            real_state_fixture("terminal_evidence_role_unavailable_fingerprinted_real_data");
        let state = materialize(&fixture);
        assert!(matches!(
            state.mandatory_exit_source,
            TerminalEvidenceSource::Unavailable {
                reason: TerminalEvidenceUnavailableReason::NotRegisteredForRun
            }
        ));
        assert!(matches!(
            state.terminal_recovery_source,
            TerminalEvidenceSource::Unavailable {
                reason: TerminalEvidenceUnavailableReason::NotRegisteredForRun
            }
        ));
        assert!(state.delisting_evidence.is_empty());
        assert_eq!(
            state.payload_fingerprint,
            state.computed_payload_fingerprint().unwrap()
        );
    }

    #[test]
    fn limit_state_published_values_real_data() {
        let fixture = real_state_fixture("limit_state_published_values_real_data");
        let state = materialize(&fixture);
        let root = fixture.env.strict_tushare_root("tushare_daily").unwrap();
        let hive = root.join("hive");
        let first_date = Date::try_from(state.dates[0])
            .and_then(chrono::NaiveDate::try_from)
            .unwrap();
        let ymd = format!(
            "{:04}{:02}{:02}",
            first_date.year(),
            first_date.month(),
            first_date.day()
        );
        let batch = parquet(
            &partition_file(&hive, "stk_limit", "trade_date", &ymd),
            "stk_limit",
        )
        .expect("real limit partition");
        let symbols = state
            .instruments
            .iter()
            .map(|instrument| fixture.env.symbol_ids[&instrument.as_u64()].clone())
            .collect::<BTreeSet<_>>();
        let source = published_limit_map(&batch, &symbols, &ymd).expect("real published map");
        for (index, instrument) in state.instruments.iter().enumerate() {
            let symbol = &fixture.env.symbol_ids[&instrument.as_u64()];
            assert_eq!(&state.published_limits[index].observation, &source[symbol]);
        }

        let sentinel_batch = parquet(
            &partition_file(&hive, "stk_limit", "trade_date", "20211115"),
            "stk_limit",
        )
        .expect("real sentinel partition");
        let sentinel_symbols = ["920932.BJ".to_string()].into_iter().collect();
        let sentinel = published_limit_map(&sentinel_batch, &sentinel_symbols, "20211115")
            .expect("real sentinel row");
        assert!(matches!(
            sentinel["920932.BJ"],
            PublishedLimitObservation::Published {
                up: PublishedLimitSide::Bound { raw_price },
                down: PublishedLimitSide::SourceSentinel { raw_value: 0.0 }
            } if raw_price.to_bits() == 99_999.99_f64.to_bits()
        ));
    }

    #[test]
    fn limit_state_has_no_st_or_rule_dependency() {
        let fixture = real_state_fixture("limit_state_has_no_st_or_rule_dependency");
        let encoded = serde_json::to_string(&materialize(&fixture)).expect("state encode");
        for forbidden in [
            ["name", "change"].concat(),
            ["venue", "_rule"].concat(),
            ["st", "_status"].concat(),
            ["tick", "_size"].concat(),
        ] {
            assert!(
                !encoded.contains(&forbidden),
                "forbidden reconstruction leaked: {forbidden}"
            );
        }
    }

    #[test]
    fn limit_source_missing_in_universe_reject_real_data() {
        let fixture = real_state_fixture("limit_source_missing_in_universe_reject_real_data");
        let state = materialize(&fixture);
        let root = fixture.env.strict_tushare_root("tushare_daily").unwrap();
        let first_date = Date::try_from(state.dates[0])
            .and_then(chrono::NaiveDate::try_from)
            .unwrap();
        let ymd = format!(
            "{:04}{:02}{:02}",
            first_date.year(),
            first_date.month(),
            first_date.day()
        );
        let batch = parquet(
            &partition_file(&root.join("hive"), "stk_limit", "trade_date", &ymd),
            "stk_limit",
        )
        .expect("real limit partition");
        let symbol = fixture.env.symbol_ids[&state.instruments[0].as_u64()].clone();
        let symbols = [symbol.clone()].into_iter().collect();
        let mut limits = published_limit_map(&batch, &symbols, &ymd).expect("real source row");
        assert!(
            limits.remove(&symbol).is_some(),
            "real row removed for negative probe"
        );
        let original =
            published_limit_for_cell(&limits, &symbol, ParticipationState::InUniverse, &ymd)
                .unwrap_err();
        let cutoff = crate::legacy::execution::account_market::compact_cutoff(
            state.input_version.as_of_micros,
        )
        .unwrap();
        let (listing, _) = daily_listing_dates(&root, &cutoff, 8 * 1024 * 1024, false).unwrap();
        let contextual = published_limit_with_listing(
            &limits,
            &symbol,
            ParticipationState::InUniverse,
            &ymd,
            &listing,
            false,
        )
        .unwrap_err();
        assert_eq!(format!("{contextual:?}"), format!("{original:?}"));
    }

    #[test]
    fn limit_state_registered_source_visibility_real_data() {
        let fixture = real_state_fixture("limit_state_registered_source_visibility_real_data");
        let state = materialize(&fixture);
        assert_eq!(
            state.limit_source.source_name,
            state.input_version.calendar.source_name
        );
        assert!(
            fixture
                .env
                .tushare_roots
                .contains_key(&state.limit_source.source_name)
        );
        assert_eq!(
            state.limit_source.source_configuration_fingerprint,
            source_configuration_fingerprint(
                &state.limit_source.source_name,
                state.limit_source.source_schema_major,
                state.limit_source.source_schema_minor,
            )
            .unwrap()
        );
        assert!(
            state
                .decision_cutoffs
                .iter()
                .all(|cutoff| cutoff.cutoff_micros <= state.limit_source.run_cutoff_micros)
        );
    }

    #[test]
    fn daily_state_listing_pit_correction_real_data() {
        use crate::storage::sources::tushare::hive;
        let root =
            crate::testkit::require_tushare_root("daily_state_listing_pit_correction_real_data");
        let old_cutoff = "20260820T000000000000000Z";
        let new_cutoff = "20260921T000000000000000Z";
        let cap = 8 * 1024 * 1024;
        let (old_dates, old_identity) = daily_listing_dates(&root, old_cutoff, cap, false).unwrap();
        let (new_dates, new_identity) = daily_listing_dates(&root, new_cutoff, cap, false).unwrap();
        assert!(matches!(
            daily_listing_dates(&root, old_cutoff, 1, false),
            Err(DataError::ResourceLimit { .. })
        ));
        assert_ne!(
            old_identity, new_identity,
            "two genuine retained stock-master observations"
        );
        assert_eq!(old_dates.len(), 5886);
        assert_eq!(new_dates.len(), 5904);
        let logical = hive::full_logical_path("stock_basic").unwrap();
        let isolated = tempfile::tempdir().unwrap();
        let mut versions = Vec::new();
        for identity in [&old_identity, &new_identity] {
            let observed = identity
                .0
                .strip_prefix("stock_basic/stock_basic.parquet@")
                .unwrap();
            let source =
                hive::pit_version_file(&root.join("pit"), "stock_basic", &logical, observed)
                    .unwrap();
            let target = hive::pit_version_file(
                &isolated.path().join("pit"),
                "stock_basic",
                &logical,
                observed,
            )
            .unwrap();
            std::fs::create_dir_all(target.parent().unwrap()).unwrap();
            std::fs::copy(&source, target).unwrap();
            versions.push(source);
        }
        let current = hive::full_product(&isolated.path().join("hive"), "stock_basic");
        std::fs::create_dir_all(current.parent().unwrap()).unwrap();
        std::fs::copy(&versions[0], &current).unwrap();
        assert_eq!(
            daily_listing_dates(isolated.path(), old_cutoff, cap, true).unwrap(),
            (old_dates.clone(), old_identity.clone())
        );
        let held = ListingSnapshot {
            source_name: "tushare_daily".into(),
            observed_at: old_identity
                .0
                .strip_prefix("stock_basic/stock_basic.parquet@")
                .unwrap()
                .to_string(),
            run_cutoff_micros: crate::legacy::execution::account_market::observed_at_micros(
                old_cutoff,
            )
            .unwrap(),
            content_fingerprint: old_identity.1.clone(),
        };
        let recorded = serde_json::to_vec(&held).unwrap();
        std::fs::copy(&versions[1], &current).unwrap();
        assert_eq!(
            daily_listing_dates(isolated.path(), old_cutoff, cap, false).unwrap(),
            (old_dates, old_identity)
        );
        assert_eq!(
            daily_listing_dates(isolated.path(), new_cutoff, cap, true).unwrap(),
            (new_dates, new_identity)
        );
        let reopened: ListingSnapshot = serde_json::from_slice(&recorded).unwrap();
        assert!(
            daily_listing_dates(isolated.path(), old_cutoff, cap, true).is_err(),
            "coverage rejects mismatched current publication"
        );
        assert_eq!(reopened, held);
        assert_eq!(serde_json::to_vec(&reopened).unwrap(), recorded);
        let absent = tempfile::tempdir().unwrap();
        let hive_only = hive::full_product(&absent.path().join("hive"), "stock_basic");
        std::fs::create_dir_all(hive_only.parent().unwrap()).unwrap();
        std::fs::copy(&versions[1], hive_only).unwrap();
        assert!(
            daily_listing_dates(absent.path(), new_cutoff, cap, false).is_err(),
            "no current-Hive fallback"
        );
        assert!(listing_civil_date(20250230).is_err());
        assert!(listing_civil_date(-1).is_err());
    }

    #[test]
    fn daily_state_wire_v1_roundtrip_and_tamper_real_data() {
        let fixture = real_state_fixture("daily_state_wire_v1_roundtrip_and_tamper_real_data");
        let state = materialize(&fixture);
        let encoded = serde_json::to_string(&state).expect("state encode");
        let decoded: DailyTradableState = serde_json::from_str(&encoded).expect("state decode");
        decoded.validate_axes().expect("untampered state validates");
        assert_eq!(decoded.schema_version, "daily-tradable-state.v1");
        assert_eq!(decoded.state_rule_version, "cn-listed-stock-state.v4");
        let mut v3 = decoded.clone();
        v3.state_rule_version = "cn-listed-stock-state.v3".into();
        v3.payload_fingerprint = v3.computed_payload_fingerprint().unwrap();
        v3.validate_axes().unwrap();
        canonical_state_parity(&v3);
        let v3_bytes = serde_json::to_vec(&v3).unwrap();
        let reopened_v3: DailyTradableState = serde_json::from_slice(&v3_bytes).unwrap();
        reopened_v3.validate_axes().unwrap();
        assert_eq!(serde_json::to_vec(&reopened_v3).unwrap(), v3_bytes);
        let mut prior = decoded.clone();
        prior.state_rule_version = "cn-listed-stock-state.v1".into();
        assert!(
            prior.validate_axes().is_err(),
            "version tampering changes identity"
        );
        // This unchanged real-data fixture was accepted under the V1 rule.
        // Reconstruct its prior envelope without altering any observation.
        prior.listing_source = None;
        prior.payload_fingerprint = prior.computed_payload_fingerprint().unwrap();
        prior
            .validate_axes()
            .expect("intact recorded V1 remains valid");
        canonical_state_parity(&prior);
        assert_ne!(prior.payload_fingerprint, decoded.payload_fingerprint);
        let prior_bytes = serde_json::to_vec(&prior).unwrap();
        let reopened: DailyTradableState = serde_json::from_slice(&prior_bytes).unwrap();
        reopened
            .validate_axes()
            .expect("reopen historical V1 owner");
        assert_eq!(reopened, prior);
        assert_eq!(serde_json::to_vec(&reopened).unwrap(), prior_bytes);
        assert!(
            !String::from_utf8(prior_bytes)
                .unwrap()
                .contains("listing_source")
        );
        prior.state_rule_version = "cn-listed-stock-state.v2".into();
        prior.payload_fingerprint = prior.computed_payload_fingerprint().unwrap();
        prior.validate_axes().unwrap();
        canonical_state_parity(&prior);
        let v2_bytes = serde_json::to_vec(&prior).unwrap();
        let v2: DailyTradableState = serde_json::from_slice(&v2_bytes).unwrap();
        v2.validate_axes().unwrap();
        assert_eq!(serde_json::to_vec(&v2).unwrap(), v2_bytes);
        let mut old_with_listing = v2.clone();
        old_with_listing.listing_source = decoded.listing_source.clone();
        old_with_listing.payload_fingerprint =
            old_with_listing.computed_payload_fingerprint().unwrap();
        assert!(old_with_listing.validate_axes().is_err());
        let mut unsupported = prior;
        unsupported.state_rule_version = "cn-listed-stock-state.unknown".into();
        unsupported.payload_fingerprint = unsupported.computed_payload_fingerprint().unwrap();
        assert!(
            unsupported.validate_axes().is_err(),
            "unknown rules reject even with a matching hash"
        );
        let mut tampered = decoded;
        tampered.limit_source.content_fingerprint.push('0');
        assert!(tampered.validate_axes().is_err());
    }

    #[test]
    fn daily_state_evidence_membership_tamper_real_data() {
        let fixture = real_state_fixture("daily_state_evidence_membership_tamper_real_data");
        let mut state = materialize(&fixture);
        state.published_limits[0].observation =
            PublishedLimitObservation::NotRequiredOutsideParticipation;
        state.payload_fingerprint = state.computed_payload_fingerprint().unwrap();
        assert!(state.validate_axes().is_err());
    }

    #[test]
    fn daily_state_preacceptance_layout_rejects_old_draft() {
        let fixture = real_state_fixture("daily_state_preacceptance_layout_rejects_old_draft");
        let state = materialize(&fixture);
        let mut value = serde_json::to_value(state).expect("state value");
        value
            .as_object_mut()
            .expect("state object")
            .insert("venue_rules".into(), serde_json::json!([]));
        assert!(serde_json::from_value::<DailyTradableState>(value).is_err());
    }

    #[test]
    fn daily_state_allocation_budget_preflight() {
        let fixture = real_state_fixture("daily_state_allocation_budget_preflight");
        assert!(
            fixture
                .env
                .daily_tradable_state(
                    &fixture.input,
                    &fixture.participation,
                    StateBenchmark::Open,
                    1,
                )
                .is_err()
        );
    }

    #[test]
    fn daily_state_listing_allocation_is_the_fixed_stock_basic_bound_real() {
        // The daily tradable-state stage must fund the stock_basic PIT decoder
        // in addition to its D*N state custody. That decoder bound is a
        // file-derived constant (~36 MB on the configured lake), so a plan
        // that only sees D*N can never fund it at any universe size.
        let fixture = real_state_fixture(
            "daily_state_listing_allocation_is_the_fixed_stock_basic_bound_real",
        );
        let version = &fixture.input.version;
        let bound = fixture
            .env
            .daily_state_listing_allocation(version)
            .expect("stock_basic listing bound");
        // It is a fixed file bound, not a D*N term: above the retired 16 MiB
        // reservation (which the real lake cannot fund) and finite.
        assert!(
            bound > 20 * 1024 * 1024 && bound < 128 * 1024 * 1024,
            "stock_basic listing bound must be the fixed ~36 MB file bound, got {bound}"
        );
        // Exactly the runtime `execution_listing_dates` recipe (same cutoff,
        // symbols and code-history context) at an unbounded planning cap.
        let source_name = version.calendar.source_name.as_str();
        let root = fixture
            .env
            .strict_tushare_root(source_name)
            .expect("calendar source root");
        let cutoff = crate::legacy::execution::account_market::compact_cutoff(version.as_of_micros)
            .expect("compact cutoff");
        let symbols = version
            .instruments
            .iter()
            .map(|instrument| fixture.env.symbol_ids[&instrument.as_u64()].clone())
            .collect::<BTreeSet<_>>();
        let direct = execution_listing_dates(
            &root,
            &cutoff,
            Some(version.as_of_micros),
            source_name,
            &symbols,
            u64::MAX,
            false,
            fixture
                .env
                .security_code_history(source_name)
                .map(AsRef::as_ref),
        )
        .expect("direct execution listing resolution");
        assert_eq!(
            bound, direct.peak_bytes,
            "the planning bound must be the runtime listing peak"
        );
        // Independently of the universe/window, the D*N-only base plan is
        // below the fixed bound; funding must add the whole bound.
        let base_state = (300_u64 * 323 * 64)
            .checked_add(300 * 1024)
            .and_then(|value| value.checked_add(16 * 1024 * 1024))
            .expect("base state bound");
        assert!(
            base_state < bound,
            "the old D*N+16 MiB reservation ({base_state}) underfunds the fixed listing bound ({bound})"
        );
    }
}

#[cfg(test)]
mod outside_participation_limit_tests {
    use std::collections::{BTreeMap, BTreeSet};

    use super::{
        MarketTradableState, ParticipationState, PublishedLimitObservation, PublishedLimitSide,
        market_state_for_cell,
    };

    fn listing() -> BTreeMap<String, (i64, Option<i64>)> {
        BTreeMap::from([("688033.SH".to_string(), (20190722, None))])
    }

    fn published() -> PublishedLimitObservation {
        PublishedLimitObservation::Published {
            up: PublishedLimitSide::Bound { raw_price: 56.0 },
            down: PublishedLimitSide::Bound { raw_price: 28.3 },
        }
    }

    #[test]
    fn outside_participation_without_a_limit_has_no_state() {
        let state = market_state_for_cell(
            "688033.SH",
            "20190722",
            &listing(),
            ParticipationState::OutsideParticipation,
            &PublishedLimitObservation::NotRequiredOutsideParticipation,
            &BTreeSet::new(),
            40.08,
        )
        .expect("outside participation must not abort");
        assert_eq!(state, None);
    }

    #[test]
    fn outside_participation_with_a_published_limit_keeps_its_state() {
        let state = market_state_for_cell(
            "688033.SH",
            "20190722",
            &listing(),
            ParticipationState::OutsideParticipation,
            &published(),
            &BTreeSet::new(),
            40.08,
        )
        .expect("published limits keep the existing state");
        assert_eq!(state, Some(MarketTradableState::Normal));
    }

    #[test]
    fn in_universe_without_a_limit_still_fails_closed() {
        let error = market_state_for_cell(
            "688033.SH",
            "20190722",
            &listing(),
            ParticipationState::InUniverse,
            &PublishedLimitObservation::NotRequiredOutsideParticipation,
            &BTreeSet::new(),
            40.08,
        )
        .expect_err("a universe member without a limit is a data defect");
        assert!(format!("{error:?}").contains("lacks published limits"));
    }

    #[test]
    fn in_universe_with_a_published_limit_still_gets_its_state() {
        let state = market_state_for_cell(
            "688033.SH",
            "20190722",
            &listing(),
            ParticipationState::InUniverse,
            &published(),
            &BTreeSet::new(),
            40.08,
        )
        .expect("a published limit yields the existing state");
        assert_eq!(state, Some(MarketTradableState::Normal));
    }
}

#[cfg(test)]
mod cr_203_generalized_state_tests {
    use super::*;
    use crate::{FieldName, Master, PanelInput, PanelPriceBasis, PanelSpec, SyncMode, Usage};
    use alfars_core::time::{DateRange, Frequency, ProdCtx, VisibilityCtx};

    #[test]
    fn suspend_timing_open_ended_and_overnight_generalized_real_data() {
        // Parser protocol checks for CR-203 open-ended and overnight-to-next-open intervals.
        for (timing, open, close) in [
            ("09:30-", true, true),
            ("09:30:00-", true, true),
            ("10:30:00-", false, true),
            ("10:37-", false, true),
            ("15:00-", false, true),
            ("15:01-", false, false),
            ("13:00-9:30", false, true),
            ("13:00-09:30", false, true),
            ("10:00-09:30", false, true),
            ("15:00-09:00", false, true),
            ("09:30-09:40,13:00-9:30", true, true),
        ] {
            assert_eq!(
                timing_blocks_benchmark(timing, StateBenchmark::Open).unwrap(),
                open,
                "open for {timing}"
            );
            assert_eq!(
                timing_blocks_benchmark(timing, StateBenchmark::Close).unwrap(),
                close,
                "close for {timing}"
            );
        }

        // Fail-closed controls: post-close reversals, ambiguous intraday swaps (end > 09:30),
        // missing start, trailing malformed intervals after a covering interval.
        for rejected in [
            "",
            "-09:30",
            "-",
            "15:30-09:30",
            "15:01-09:30",
            "10:00-09:45",
            "14:00-13:00",
            "09:30-10:00,15:30-09:30",
            "09:30-10:00,10:00-09:45",
            "09:30-10:00,",
        ] {
            for benchmark in [StateBenchmark::Open, StateBenchmark::Close] {
                assert!(
                    timing_blocks_benchmark(rejected, benchmark).is_err(),
                    "expected error for {rejected:?} at {benchmark:?}"
                );
            }
        }

        // Real TuShare hive partitions for all 3 non-standard rows across 2014..2026.
        let root = crate::testkit::require_tushare_root(
            "suspend_timing_open_ended_and_overnight_generalized_real_data",
        );
        let hive = root.join("hive");
        for (ymd, symbol) in [
            ("20150320", "000078.SZ"),
            ("20180828", "000979.SZ"),
            ("20260109", "603056.SH"),
        ] {
            let batch = parquet(
                &partition_file(&hive, "suspend_d", "trade_date", ymd),
                "suspend_d",
            )
            .unwrap();
            let symbols = BTreeSet::from([symbol.to_owned()]);
            let (open_susp, _) =
                suspension_sets(&batch, &symbols, ymd, StateBenchmark::Open).unwrap();
            let (close_susp, _) =
                suspension_sets(&batch, &symbols, ymd, StateBenchmark::Close).unwrap();
            assert!(
                !open_susp.contains(symbol),
                "{symbol} on {ymd} traded at open and must not block Open"
            );
            assert!(
                close_susp.contains(symbol),
                "{symbol} on {ymd} halted intraday through close and must block Close"
            );
        }
    }

    fn tushare_state_env(
        root: &Path,
        symbols: &[&str],
        catalog_param: Option<&str>,
    ) -> AssembledDataEnv {
        let extra = catalog_param
            .map(|value| format!(", code_change_catalog = '{value}'"))
            .unwrap_or_default();
        let sym_list = symbols
            .iter()
            .map(|s| format!("'{s}'"))
            .collect::<Vec<_>>()
            .join(", ");
        let sym_blocks = format!("[instrument]\nsymbols = [{sym_list}]\n");
        let toml_text = format!(
            r#"version = 1
[env]
scope = "research"

[data]
calendar_source = "tushare_daily"

[data.routes]
"1d" = "stock_daily"

[[data.sources]]
name = "tushare_daily"
kind = "tushare"
transport = "FileScan"
params = {{ root = '{}'{} }}

[data.sources.rename]
ts_code = "symbol"
trade_date = "trade_date"
open = "open"
high = "high"
low = "low"
close = "close"
pre_close = "prev_close"
vol = "volume"
amount = "amount"
adj_factor = "adj_factor"

[[data.datasets]]
name = "stock_daily"
source = "tushare_daily"
frequency = "1d"

{sym_blocks}
"#,
            root.display(),
            extra
        );
        let config = crate::parse_config(&toml_text).expect("parse config");
        crate::assemble(&config).expect("assemble env")
    }

    fn run_real_state(
        root: &Path,
        symbol: &str,
        start: (i32, u8, u8),
        end: (i32, u8, u8),
        catalog_param: Option<&str>,
    ) -> Result<DailyTradableState, DataError> {
        let mut env = tushare_state_env(root, &[symbol], catalog_param);
        let source = env.sources[0].1;
        let dataset = env.datasets[0].1;
        let calendar = env.bound_calendar().expect("bound calendar");
        let window = DateRange::new(
            Date::from_civil(start.0, start.1, start.2).unwrap(),
            Date::from_civil(end.0, end.1, end.2).unwrap(),
        )
        .unwrap();
        let as_of = Timestamp::from_micros(
            chrono::DateTime::parse_from_rfc3339("2026-11-23T00:00:00Z")
                .unwrap()
                .timestamp_micros() as u64,
        );
        let master = Master::new(&env.archive, &env.registry);
        let pool = env.pool(&master);
        env.feed
            .sync(
                &pool,
                &source,
                &dataset,
                SyncMode::FullBaseline,
                Some(window),
            )
            .expect("sync real tushare");
        let id = crate::storage::sources::stable_instrument_id(symbol);
        let output_fields = vec![FieldName::new("open")];
        let spec = PanelSpec::try_new(
            &env.registry,
            &env.symbol_ids,
            "CN".into(),
            vec![PanelInput::new(dataset, id, output_fields.clone())],
            output_fields,
            window,
            as_of,
            Frequency::D1,
            None,
            Usage::Research,
            PanelPriceBasis::Raw,
        )
        .expect("spec");
        let panel = pool
            .panel_bounded(
                &VisibilityCtx::Prod(ProdCtx),
                calendar.as_ref(),
                &spec,
                64 * 1024 * 1024,
            )
            .expect("panel_bounded must remain allowed with code_change_catalog");
        let version = StablePanelVersion::from_runtime(
            panel.version(),
            panel.dates(),
            panel.instruments(),
            &env.registry,
            "1d",
            Some("cr203-participation.v1".into()),
            Some("cr203-raw-open.v1".into()),
        )
        .expect("stable version");
        let input = VersionedPanelInput {
            core: panel.core().clone(),
            version,
        };
        let participation = vec![
            ParticipationState::InUniverse;
            input.core.dates().len() * input.core.instruments().len()
        ];
        env.daily_tradable_state(
            &input,
            &participation,
            StateBenchmark::Open,
            128 * 1024 * 1024,
        )
    }

    #[test]
    fn daily_state_code_change_catalog_real_data() {
        let root =
            crate::testkit::require_tushare_root("daily_state_code_change_catalog_real_data");

        // 1. Unconfigured source remains strictly fail-closed for 001914.SZ on 2014-07-01.
        let unconfigured =
            run_real_state(&root, "001914.SZ", (2014, 7, 1), (2014, 7, 1), None).unwrap_err();
        assert!(
            format!("{unconfigured:?}")
                .contains("stk_limit lacks authoritative row for 001914.SZ on 20140701"),
            "unexpected error: {unconfigured:?}"
        );

        // 2. With builtin cn_ashare_v1, 001914.SZ resolves 000043.SZ limits on 2014-07-01
        //    and transitions cleanly across its 2019-12-16 effective date.
        let s2014 = run_real_state(
            &root,
            "001914.SZ",
            (2014, 7, 1),
            (2014, 7, 1),
            Some("cn_ashare_v1"),
        )
        .expect("001914.SZ on 20140701 via cn_ashare_v1");
        assert_eq!(s2014.cells[0].market, Some(MarketTradableState::Normal));
        assert_eq!(
            s2014.published_limits[0].observation,
            PublishedLimitObservation::Published {
                up: PublishedLimitSide::Bound { raw_price: 5.3 },
                down: PublishedLimitSide::Bound { raw_price: 4.34 },
            }
        );

        let s2019 = run_real_state(
            &root,
            "001914.SZ",
            (2019, 12, 13),
            (2019, 12, 16),
            Some("cn_ashare_v1"),
        )
        .expect("001914.SZ across 2019-12-16 boundary");
        assert_eq!(s2019.dates.len(), 2);
        assert_eq!(
            s2019.published_limits[0].observation,
            PublishedLimitObservation::Published {
                up: PublishedLimitSide::Bound { raw_price: 21.85 },
                down: PublishedLimitSide::Bound { raw_price: 17.87 },
            }
        );
        assert_eq!(
            s2019.published_limits[1].observation,
            PublishedLimitObservation::Published {
                up: PublishedLimitSide::Bound { raw_price: 22.28 },
                down: PublishedLimitSide::Bound { raw_price: 18.23 },
            }
        );

        // 3. 001872.SZ and 302132.SZ pass dual-row bitwise agreement before effective date
        //    and canonical lookup on/after effective date.
        let s2018 = run_real_state(
            &root,
            "001872.SZ",
            (2018, 12, 18),
            (2018, 12, 26),
            Some("cn_ashare_v1"),
        )
        .expect("001872.SZ across 2018-12-26");
        assert!(!s2018.cells.is_empty());

        let s2025 = run_real_state(
            &root,
            "302132.SZ",
            (2025, 2, 14),
            (2025, 2, 17),
            Some("cn_ashare_v1"),
        )
        .expect("302132.SZ across 2025-02-17");
        assert_eq!(s2025.dates.len(), 2);
        assert_eq!(
            s2025.published_limits[0].observation,
            PublishedLimitObservation::Published {
                up: PublishedLimitSide::Bound { raw_price: 86.76 },
                down: PublishedLimitSide::Bound { raw_price: 57.84 },
            }
        );
        assert_eq!(
            s2025.published_limits[1].observation,
            PublishedLimitObservation::Published {
                up: PublishedLimitSide::Bound { raw_price: 86.62 },
                down: PublishedLimitSide::Bound { raw_price: 57.74 },
            }
        );

        // 4. Config validation rejects fund product, empty spec, and mixing with legacy history.
        let fund_toml = format!(
            r#"version = 1
[env]
scope = "research"
[data]
calendar_source = "tushare_fund"
[data.routes]
"1d" = "fund_daily"
[[data.sources]]
name = "tushare_fund"
kind = "tushare"
transport = "FileScan"
params = {{ root = '{}', product = 'fund', code_change_catalog = 'cn_ashare_v1' }}
[data.sources.rename]
ts_code = "symbol"
trade_date = "trade_date"
open = "open"
high = "high"
low = "low"
close = "close"
pre_close = "prev_close"
vol = "volume"
amount = "amount"
adj_factor = "adj_factor"
[[data.datasets]]
name = "fund_daily"
source = "tushare_fund"
frequency = "1d"
"#,
            root.display()
        );
        assert!(crate::parse_config(&fund_toml).is_err());

        let mixed_toml = format!(
            r#"version = 1
[env]
scope = "research"
[data]
calendar_source = "tushare_daily"
[data.routes]
"1d" = "stock_daily"
[[data.sources]]
name = "tushare_daily"
kind = "tushare"
transport = "FileScan"
params = {{ root = '{}', code_change_catalog = 'cn_ashare_v1', security_code_history = 'm.json', security_code_history_sha256 = 'abc' }}
[data.sources.rename]
ts_code = "symbol"
trade_date = "trade_date"
open = "open"
high = "high"
low = "low"
close = "close"
pre_close = "prev_close"
vol = "volume"
amount = "amount"
adj_factor = "adj_factor"
[[data.datasets]]
name = "stock_daily"
source = "tushare_daily"
frequency = "1d"
"#,
            root.display()
        );
        assert!(crate::parse_config(&mixed_toml).is_err());
    }
}
