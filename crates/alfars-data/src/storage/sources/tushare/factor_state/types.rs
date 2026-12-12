//! Stable Data-owned factor-state carriers, wire serialization, and fingerprint helpers (L1).

use alfars_core::time::{Date, Frequency, Timestamp, TradingDate};

use crate::{
    AdjustmentAnchor, BoundCalendar, CalendarKind, CalendarVersion, DataError, DataVersion,
    DatasetRegistry, FieldName, InstrumentId, Panel, PanelCalendarLineage, PanelCore,
    PanelInputLineage, PanelPriceBasis, PanelVersion, PanelWire, PoolSnapshotVersion,
    SchemaVersion, Sha256Hasher,
};

pub(super) fn state_error(reason: impl Into<String>) -> DataError {
    DataError::Internal {
        reason: reason.into(),
    }
}

pub(super) fn state_resource(detail: impl Into<String>) -> DataError {
    DataError::ResourceLimit {
        detail: detail.into(),
    }
}

pub(super) fn state_vec<T>(capacity: usize, name: &str) -> Result<Vec<T>, DataError> {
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

pub(super) fn daily_state_owner_bound(
    raw_benchmark: &VersionedPanelInput,
) -> Result<usize, DataError> {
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

pub(super) fn payload_hash<T: serde::Serialize>(value: &T) -> Result<String, DataError> {
    let mut writer = Sha256Hasher::new();
    serde_json::to_writer(&mut writer, value)
        .map_err(|error| state_error(format!("stable wire serialization failed: {error}")))?;
    Ok(writer.finalize_hex())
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
        deserialize_with = "super::super::security_code_history::deserialize_present_snapshot"
    )]
    pub security_code_history:
        Option<super::super::security_code_history::SecurityCodeHistorySnapshot>,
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

    #[allow(
        clippy::too_many_arguments,
        reason = "factor state builder preserves exact PIT lineage and budget arguments"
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
        Ok(Sha256Hasher::digest_hex(bytes))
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

impl BoundCalendar {
    pub fn annualization_wire(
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
    pub(super) fn from_source(value: f64) -> Result<Self, DataError> {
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

    pub(super) fn validate(self) -> Result<(), DataError> {
        match self {
            Self::Bound { raw_price } if raw_price.is_finite() && raw_price > 0.0 => Ok(()),
            Self::SourceSentinel { raw_value } if raw_value.to_bits() == 0.0_f64.to_bits() => {
                Ok(())
            }
            _ => Err(state_error("published limit side tag/value mismatch")),
        }
    }

    pub(super) fn bound(self) -> Option<f64> {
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
        deserialize_with = "super::super::security_code_history::deserialize_present_snapshot"
    )]
    pub security_code_history:
        Option<super::super::security_code_history::SecurityCodeHistorySnapshot>,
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
pub(super) struct CanonicalDailyTradableState<'a>(pub(super) &'a DailyTradableState);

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
        Ok(Sha256Hasher::digest_hex(bytes))
    }
}
