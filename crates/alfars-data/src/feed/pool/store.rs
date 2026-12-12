//! `Pool` state container, authority binding, and write/maintenance mutations (L1).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::{Arc, RwLock};

use alfars_core::time::{Date, Timestamp, TradingDate};

use crate::schema::master::Master;
use crate::schema::registry::DatasetRegistry;
use crate::schema::types::*;
use crate::storage::archive::Archive;

use super::columnar::{ColumnRows, ColumnarTable, read_lock, write_lock};

type ColumnMap = RwLock<HashMap<DatasetHandle, ColumnarTable>>;
type VectorMap = RwLock<HashMap<DatasetHandle, Vec<VectorField>>>;
type NeighborMap = RwLock<HashMap<DatasetHandle, Vec<(InstrumentId, Vec<NeighborEntry>)>>>;
type EventMap = RwLock<HashMap<DatasetHandle, Vec<(InstrumentId, Vec<FeedEvent>)>>>;

#[derive(Debug, Clone, PartialEq)]
pub(super) struct PoolSnapshotRecord {
    pub(super) members: Vec<InstrumentId>,
    pub(super) version: DataVersion,
}

/// Data-owned proof that a complete explicit `PoolContract` has passed the
/// canonical Pool validator. Private fields prevent callers from substituting
/// an opaque fingerprint for the resolved contract.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedExplicitUniverseSelection {
    contract_fingerprint: String,
}

impl ResolvedExplicitUniverseSelection {
    pub fn contract_fingerprint(&self) -> &str {
        &self.contract_fingerprint
    }
}

type MembershipMap = RwLock<HashMap<PoolMembershipKey, BTreeMap<Timestamp, PoolSnapshotRecord>>>;

pub struct Pool {
    pub(super) members: MembershipMap,
    pub(super) columns: ColumnMap,
    pub(super) vectors: VectorMap,
    pub(super) neighbors: NeighborMap,
    pub(super) events: EventMap,
    pub(super) coverage: RwLock<HashMap<DatasetHandle, CoverageDecl>>,
    /// cr-057alpha §B: the archive is held, no longer dropped — composite
    /// slices take their version from it (`try_current_version`, never a
    /// panic) and the stale check compares member current versions against
    /// the materialized lineage inputs through it. cr-057beta §B: held
    /// shared (`Arc`, the same share the Feed holds) instead of borrowed —
    /// the lab retains the assembled env plus the long-lived row-face Pool
    /// in one struct, which a borrowing Pool makes self-referential.
    pub(super) archive: Arc<Archive>,
    pub(super) registry: DatasetRegistry,
    /// cr-057alpha §B: handles declared/known as composite; the slice
    /// composite branch keys off this set (a composite never stitched is
    /// still a composite — its query is `Unmaterialized`, not an empty
    /// physical slice). Pre-populated at construction from the registry
    /// (T-3: the guarantee is structural, not caller discipline);
    /// `mark_composite` remains for composites registered after Pool
    /// construction (stitch re-marks, idempotently).
    pub(super) composites: RwLock<HashSet<DatasetHandle>>,
    /// Data-owned calendar and symbol registry needed by derived Panel owners.
    /// They are bound only by `AssembledDataEnv::pool`, never caller supplied
    /// at a financial calculation boundary.
    pub(super) bound_calendar: RwLock<Option<Arc<BoundCalendar>>>,
    pub(super) symbol_ids: RwLock<BTreeMap<u64, String>>,
    pub(super) research_only_sources: RwLock<BTreeSet<SourceId>>,
    pub(super) default_version: DataVersion,
}

impl Pool {
    pub fn new(archive: Arc<Archive>, _master: &Master, registry: &DatasetRegistry) -> Self {
        Self {
            members: RwLock::new(HashMap::new()),
            columns: RwLock::new(HashMap::new()),
            vectors: RwLock::new(HashMap::new()),
            neighbors: RwLock::new(HashMap::new()),
            events: RwLock::new(HashMap::new()),
            coverage: RwLock::new(HashMap::new()),
            archive,
            registry: registry.clone(),
            composites: RwLock::new(registry.composite_handles().into_iter().collect()),
            bound_calendar: RwLock::new(None),
            symbol_ids: RwLock::new(BTreeMap::new()),
            research_only_sources: RwLock::new(registry.research_only_sources().clone()),
            default_version: DataVersion {
                // DEBT-038: all-zero default version must not be returned as real
                dataset: DatasetHandle(0),
                schema: SchemaVersion { major: 1, minor: 0 },
                fingerprint: String::new(),
                created_at: Timestamp::from_micros(0),
                supersedes: None,
            },
        }
    }

    pub(super) fn require_ordinary_dataset(
        &self,
        dataset: &DatasetHandle,
    ) -> Result<(), DataError> {
        let restricted = self
            .research_only_sources
            .read()
            .map_err(|_| DataError::Internal {
                reason: "pool research_only_sources lock poisoned".to_string(),
            })?;
        if restricted.is_empty() {
            return Ok(());
        }
        let rejected = if let Some(descriptor) = self.registry.find(dataset) {
            restricted.contains(&descriptor.source)
        } else if let Some(composite) = self.registry.composite(dataset) {
            // Registry rejects nested composites; every field names a physical member.
            for field in &composite.decl.fields {
                let descriptor =
                    self.registry
                        .find(&field.from)
                        .ok_or_else(|| DataError::Contract {
                            detail: "composite physical member is absent".into(),
                        })?;
                if restricted.contains(&descriptor.source) {
                    return Err(DataError::Contract {
                        detail: "security code history requires bounded research owners; ordinary composite reads are unsupported".into(),
                    });
                }
            }
            false
        } else {
            return Err(DataError::UnknownReference {
                kind: ReferenceKind::Dataset,
                key: format!("{dataset:?}"),
            });
        };
        if rejected {
            return Err(DataError::Contract {
                detail: "security code history requires bounded research owners; ordinary Pool reads are unsupported".into(),
            });
        }
        Ok(())
    }

    pub fn with_panel_authority(
        mut self,
        calendar: Option<Arc<BoundCalendar>>,
        symbol_ids: BTreeMap<u64, String>,
    ) -> Self {
        self.bound_calendar = RwLock::new(calendar);
        self.symbol_ids = RwLock::new(symbol_ids);
        self
    }

    pub fn bind_panel_authority(
        &self,
        calendar: Option<Arc<BoundCalendar>>,
        symbol_ids: BTreeMap<u64, String>,
    ) -> Result<(), DataError> {
        *write_lock(&self.bound_calendar, "bound_calendar")? = calendar;
        *write_lock(&self.symbol_ids, "symbol_ids")? = symbol_ids;
        Ok(())
    }

    pub fn bound_panel_calendar(&self) -> Option<Arc<BoundCalendar>> {
        self.bound_calendar.read().ok()?.clone()
    }

    pub fn bound_symbol_ids(&self) -> Result<BTreeMap<u64, String>, DataError> {
        let mut symbols = read_lock(&self.symbol_ids, "symbol_ids")?.clone();
        // File-backed sources discover instruments while DataSync
        // materializes rows, after the startup registry snapshot was bound.
        // Merge those Data-owned row identities so derived Panel owners do
        // not reject a legitimate post-startup instrument as caller-unknown.
        for table in read_lock(&self.columns, "columns")?.values() {
            for &instrument in &table.instruments {
                symbols
                    .entry(instrument.as_u64())
                    .or_insert_with(|| format!("instrument-{}", instrument.as_u64()));
            }
        }
        Ok(symbols)
    }

    pub fn panel_registry(&self) -> &DatasetRegistry {
        &self.registry
    }

    /// Resolve the complete explicit contract through Data before Expr may
    /// include its identity in a stable factor release.
    pub fn resolve_explicit_selection(
        &self,
        contract: &PoolContract,
    ) -> Result<ResolvedExplicitUniverseSelection, DataError> {
        if !matches!(contract.base, PoolBase::Explicit(_)) {
            return Err(DataError::Internal {
                reason: "explicit universe selection requires PoolBase::Explicit".to_string(),
            });
        }
        Ok(ResolvedExplicitUniverseSelection {
            contract_fingerprint: pool_contract_fingerprint(contract)?,
        })
    }

    pub fn publish_snapshot(
        &self,
        contract: &PoolContract,
        at: Timestamp,
        members: Vec<InstrumentId>,
        version: DataVersion,
    ) -> Result<(), DataError> {
        if matches!(contract.base, PoolBase::Explicit(_)) {
            return Err(DataError::Internal {
                reason: "explicit PoolContract membership is not published".to_string(),
            });
        }
        if !members.windows(2).all(|pair| pair[0] < pair[1]) {
            return Err(DataError::Internal {
                reason: "published pool members must be strictly increasing and unique".to_string(),
            });
        }
        if version.dataset.0 == 0 || version.fingerprint.is_empty() {
            return Err(DataError::Internal {
                reason: "published pool snapshot requires a non-placeholder DataVersion"
                    .to_string(),
            });
        }
        let key = pool_membership_key(contract)?;
        let record = PoolSnapshotRecord { members, version };
        let mut all_members = self.members.write().map_err(|_| DataError::Internal {
            reason: "pool members lock poisoned".to_string(),
        })?;
        let timeline = all_members.entry(key).or_default();
        match timeline.get(&at) {
            Some(existing) if existing == &record => Ok(()),
            Some(_) => Err(DataError::Internal {
                reason: format!(
                    "non-idempotent pool snapshot publication at {}",
                    at.micros()
                ),
            }),
            None => {
                timeline.insert(at, record);
                Ok(())
            }
        }
    }

    pub fn insert_row(
        &self,
        dataset: DatasetHandle,
        date: Date,
        instrument: InstrumentId,
        fields: Vec<(FieldName, f64)>,
        missing: Vec<(FieldName, MissingReason)>,
    ) -> Result<(), DataError> {
        write_lock(&self.columns, "columns")?
            .entry(dataset)
            .or_default()
            .push_row(date, instrument, fields, missing);
        Ok(())
    }

    pub fn insert_rows_batch(
        &self,
        dataset: DatasetHandle,
        rows: ColumnRows,
        mark_columns: Option<&[String]>,
    ) -> Result<(), DataError> {
        write_lock(&self.columns, "columns")?
            .entry(dataset)
            .or_default()
            .push_rows_batch(rows, mark_columns);
        Ok(())
    }

    pub fn merge_projected_rows(
        &self,
        dataset: DatasetHandle,
        pulled_dates: &HashSet<Date>,
        rows: ColumnRows,
        projected_columns: &[String],
    ) -> Result<(), DataError> {
        write_lock(&self.columns, "columns")?
            .entry(dataset)
            .or_default()
            .merge_projected_rows(pulled_dates, rows, projected_columns);
        Ok(())
    }

    pub fn merge_projected_columnar(
        &self,
        dataset: DatasetHandle,
        batch: ColumnarBatch,
        mark_columns: Option<&[String]>,
    ) -> Result<(), DataError> {
        write_lock(&self.columns, "columns")?
            .entry(dataset)
            .or_default()
            .merge_projected_columnar(batch, mark_columns);
        Ok(())
    }

    pub fn replace_columnar(
        &self,
        dataset: DatasetHandle,
        batch: ColumnarBatch,
        mark_columns: Option<&[String]>,
    ) -> Result<(), DataError> {
        let mut guard = write_lock(&self.columns, "columns")?;
        let table = guard.entry(dataset).or_default();
        *table = ColumnarTable::default();
        table.merge_projected_columnar(batch, mark_columns);
        Ok(())
    }

    /// Return the subset of `expected_dates` for which at least one column in
    /// `required_columns` has not yet been materialized into `dataset`.
    pub fn missing_dates_for_columns(
        &self,
        dataset: &DatasetHandle,
        required_columns: &[String],
        expected_dates: &[Date],
    ) -> Result<Vec<Date>, DataError> {
        let columns = read_lock(&self.columns, "columns")?;
        let Some(table) = columns.get(dataset) else {
            return Ok(expected_dates.to_vec());
        };
        if required_columns.is_empty() {
            return Ok(Vec::new());
        }
        Ok(expected_dates
            .iter()
            .copied()
            .filter(|d| {
                required_columns.iter().any(|col| {
                    table
                        .materialized_columns
                        .get(col)
                        .is_none_or(|dates| !dates.contains(d))
                })
            })
            .collect())
    }

    pub fn insert_vector(
        &self,
        dataset: DatasetHandle,
        field: VectorField,
    ) -> Result<(), DataError> {
        write_lock(&self.vectors, "vectors")?
            .entry(dataset)
            .or_default()
            .push(field);
        Ok(())
    }

    pub fn insert_neighbors(
        &self,
        dataset: DatasetHandle,
        key: InstrumentId,
        entries: Vec<NeighborEntry>,
    ) -> Result<(), DataError> {
        write_lock(&self.neighbors, "neighbors")?
            .entry(dataset)
            .or_default()
            .push((key, entries));
        Ok(())
    }

    pub fn insert_events(
        &self,
        dataset: DatasetHandle,
        events: Vec<(InstrumentId, Vec<FeedEvent>)>,
    ) -> Result<(), DataError> {
        write_lock(&self.events, "events")?.insert(dataset, events);
        Ok(())
    }

    pub fn insert_coverage(
        &self,
        dataset: DatasetHandle,
        decl: CoverageDecl,
    ) -> Result<(), DataError> {
        write_lock(&self.coverage, "coverage")?.insert(dataset, decl);
        Ok(())
    }

    /// cr-057alpha §B: mark a handle as composite — `Pool::new` pre-marks
    /// every composite registered at construction (T-3), so this channel
    /// remains only for composites registered AFTER the Pool exists;
    /// `Feed::stitch_composite` re-marks at materialization (idempotent).
    /// The slice composite branch keys off this set (a never-stitched
    /// composite still resolves here, so its query is `Unmaterialized`,
    /// not an empty physical slice).
    pub fn mark_composite(&self, dataset: DatasetHandle) -> Result<(), DataError> {
        write_lock(&self.composites, "composites")?.insert(dataset);
        Ok(())
    }

    /// cr-057alpha §B: raw columnar rows of a dataset — stitch reads member
    /// rows through this channel (the archive intentionally has no data
    /// read face, review-2 F-9).
    pub fn column_rows(&self, dataset: &DatasetHandle) -> Result<ColumnRows, DataError> {
        Ok(read_lock(&self.columns, "columns")?
            .get(dataset)
            .map(|table| (0..table.len()).map(|i| table.materialize_row(i)).collect())
            .unwrap_or_default())
    }

    /// Incremental-sync rollback snapshot: only the rows whose dates the pull
    /// actually returned can be mutated by the reload, so the pre-load copy
    /// is bounded by those dates instead of cloning the whole retained
    /// dataset on every chunk.
    pub fn column_rows_for_dates(
        &self,
        dataset: &DatasetHandle,
        dates: &HashSet<Date>,
    ) -> Result<ColumnRows, DataError> {
        Ok(read_lock(&self.columns, "columns")?
            .get(dataset)
            .map(|table| {
                table
                    .dates
                    .iter()
                    .enumerate()
                    .filter(|(_, d)| dates.contains(d))
                    .map(|(i, _)| table.materialize_row(i))
                    .collect()
            })
            .unwrap_or_default())
    }

    /// Conservative retained-bytes accounting for the columnar Pool plus the
    /// archive's compact physical entries. Charges actual Vec capacities across
    /// dates, instruments, dense f64/u8 columns, interned field metadata, and
    /// coverage sets. Fails closed (`u64::MAX`) if the columns lock is poisoned.
    pub fn versions_compatible_under_projection(
        &self,
        dataset_name: &str,
        fp_a: &str,
        fp_b: &str,
    ) -> bool {
        let Ok(handle) = self.registry.resolve(dataset_name) else {
            return false;
        };
        self.archive
            .versions_compatible_under_projection(handle, fp_a, fp_b)
    }

    pub fn retained_data_bytes(&self) -> u64 {
        let Ok(columns) = self.columns.read() else {
            return u64::MAX;
        };
        let mut bytes = 0_u64;
        for table in columns.values() {
            bytes = bytes.saturating_add(table.retained_bytes());
        }
        bytes.saturating_add(self.archive.retained_bytes())
    }

    /// cr-057alpha §B: drop all columnar rows of a dataset — stitch
    /// re-materialization replaces rows wholesale, and the append-failure
    /// rollback restores the prior rows after clearing.
    pub fn clear_rows(&self, dataset: &DatasetHandle) -> Result<(), DataError> {
        write_lock(&self.columns, "columns")?.remove(dataset);
        Ok(())
    }

    /// cr-057beta §A-ter: per-date replacement for incremental sync reload
    /// — drop the dataset's rows whose date is in `dates` (ONLY the dates
    /// the pull actually returned; unpulled window dates stay untouched,
    /// review-3 F-8).
    pub fn remove_dates(
        &self,
        dataset: &DatasetHandle,
        dates: &HashSet<Date>,
    ) -> Result<(), DataError> {
        if let Some(table) = write_lock(&self.columns, "columns")?.get_mut(dataset) {
            table.remove_dates(dates);
        }
        Ok(())
    }
}

pub(super) fn pool_membership_key(contract: &PoolContract) -> Result<PoolMembershipKey, DataError> {
    Ok(PoolMembershipKey(pool_contract_fingerprint(contract)?))
}

/// Shared dense-plane price finalization for Pool and bounded Data acquisition.
pub fn apply_panel_price_basis(
    input_fields: &[FieldName],
    fields: &[FieldName],
    dates: &[TradingDate],
    instruments: &[InstrumentId],
    basis: PanelPriceBasis,
    values: Vec<f64>,
    missing: Vec<Option<MissingReason>>,
) -> Result<(Vec<f64>, Vec<Option<MissingReason>>), DataError> {
    let field_indices: BTreeMap<&str, usize> = input_fields
        .iter()
        .enumerate()
        .map(|(i, f)| (f.as_str(), i))
        .collect();
    let cells_per_channel =
        dates
            .len()
            .checked_mul(instruments.len())
            .ok_or_else(|| DataError::Internal {
                reason: "Panel channel shape overflow".to_string(),
            })?;
    let (output_values, output_missing) = match basis {
        PanelPriceBasis::Raw => {
            if input_fields != fields {
                return Err(DataError::Internal {
                    reason: "Raw Panel input/output fields diverged after validation".to_string(),
                });
            }
            (values, missing)
        }
        PanelPriceBasis::BackwardAdjusted {
            anchor: AdjustmentAnchor::FirstValid,
        } => {
            let output_cell_count =
                fields
                    .len()
                    .checked_mul(cells_per_channel)
                    .ok_or_else(|| DataError::Internal {
                        reason: "adjusted Panel shape overflow".to_string(),
                    })?;
            let mut adjusted_values = Vec::new();
            adjusted_values
                .try_reserve_exact(output_cell_count)
                .map_err(|error| DataError::Internal {
                    reason: format!("adjusted Panel value allocation failed: {error}"),
                })?;
            let mut adjusted_missing = Vec::new();
            adjusted_missing
                .try_reserve_exact(output_cell_count)
                .map_err(|error| DataError::Internal {
                    reason: format!("adjusted Panel missing allocation failed: {error}"),
                })?;
            for field in fields {
                let channel = *field_indices.get(field.as_str()).ok_or_else(|| {
                    DataError::UnknownReference {
                        kind: ReferenceKind::Field,
                        key: field.as_str().to_string(),
                    }
                })?;
                let start = channel * cells_per_channel;
                adjusted_values.extend_from_slice(&values[start..start + cells_per_channel]);
                adjusted_missing.extend_from_slice(&missing[start..start + cells_per_channel]);
            }
            let adjustment_channel =
                *field_indices
                    .get("adj_factor")
                    .ok_or_else(|| DataError::UnknownReference {
                        kind: ReferenceKind::Field,
                        key: "adj_factor".to_string(),
                    })?;
            let price_channels: Vec<(usize, usize)> = fields
                .iter()
                .enumerate()
                .filter(|(_, field)| matches!(field.as_str(), "close" | "vwap"))
                .map(|(output, field)| {
                    let input = *field_indices.get(field.as_str()).ok_or_else(|| {
                        DataError::UnknownReference {
                            kind: ReferenceKind::Field,
                            key: field.as_str().to_string(),
                        }
                    })?;
                    Ok((output, input))
                })
                .collect::<Result<Vec<_>, DataError>>()?;
            if price_channels.is_empty() {
                return Err(DataError::Internal {
                    reason: "BackwardAdjusted Panel requires close or vwap".to_string(),
                });
            }
            for (instrument_index, instrument) in instruments.iter().enumerate() {
                let any_price_present = (0..dates.len()).any(|date_index| {
                    price_channels.iter().any(|(_, input_channel)| {
                        let offset = input_channel * cells_per_channel
                            + date_index * instruments.len()
                            + instrument_index;
                        missing[offset].is_none()
                    })
                });
                if !any_price_present {
                    // Window-inactive instrument (e.g., redeemed/delisted before window
                    // or suspended with no valid price bars in [start, end]): keep its
                    // output price cells all-NaN / Missing without failing panel assembly.
                    continue;
                }
                let anchor = (0..dates.len()).find_map(|date_index| {
                    let adjustment_offset = adjustment_channel * cells_per_channel
                        + date_index * instruments.len()
                        + instrument_index;
                    let factor_present = missing[adjustment_offset].is_none()
                        && values[adjustment_offset].is_finite()
                        && values[adjustment_offset] > 0.0;
                    let price_present = price_channels.iter().any(|(_, input_channel)| {
                        let offset = input_channel * cells_per_channel
                            + date_index * instruments.len()
                            + instrument_index;
                        missing[offset].is_none()
                    });
                    (factor_present && price_present).then_some(values[adjustment_offset])
                });
                let anchor = anchor.ok_or_else(|| DataError::PriceUnavailable {
                    reason: format!(
                        "instrument {:?} has no first valid adjustment anchor in the Panel window",
                        instrument
                    ),
                })?;
                for (date_index, date) in dates.iter().enumerate() {
                    let adjustment_offset = adjustment_channel * cells_per_channel
                        + date_index * instruments.len()
                        + instrument_index;
                    for (output_channel, input_channel) in &price_channels {
                        let input_offset = input_channel * cells_per_channel
                            + date_index * instruments.len()
                            + instrument_index;
                        if missing[input_offset].is_some() {
                            continue;
                        }
                        if missing[adjustment_offset].is_some()
                            || !values[adjustment_offset].is_finite()
                            || values[adjustment_offset] <= 0.0
                        {
                            return Err(DataError::PriceUnavailable {
                                reason: format!(
                                    "instrument {:?} has present price but invalid adj_factor on {:?}",
                                    instrument, date
                                ),
                            });
                        }
                        let adjusted = values[input_offset] * values[adjustment_offset] / anchor;
                        if !adjusted.is_finite() {
                            return Err(DataError::PriceUnavailable {
                                reason: format!(
                                    "instrument {:?} adjustment is non-finite on {:?}",
                                    instrument, date
                                ),
                            });
                        }
                        let output_offset = output_channel * cells_per_channel
                            + date_index * instruments.len()
                            + instrument_index;
                        adjusted_values[output_offset] = adjusted;
                    }
                }
            }
            (adjusted_values, adjusted_missing)
        }
        PanelPriceBasis::BackwardAdjusted {
            anchor: AdjustmentAnchor::Cumulative,
        } => {
            let output_cell_count =
                fields
                    .len()
                    .checked_mul(cells_per_channel)
                    .ok_or_else(|| DataError::Internal {
                        reason: "cumulative adjusted Panel shape overflow".to_string(),
                    })?;
            let mut adjusted_values = Vec::new();
            adjusted_values
                .try_reserve_exact(output_cell_count)
                .map_err(|error| DataError::Internal {
                    reason: format!("cumulative adjusted Panel value allocation failed: {error}"),
                })?;
            let mut adjusted_missing = Vec::new();
            adjusted_missing
                .try_reserve_exact(output_cell_count)
                .map_err(|error| DataError::Internal {
                    reason: format!("cumulative adjusted Panel missing allocation failed: {error}"),
                })?;
            let needs_adj = fields
                .iter()
                .any(|f| crate::panel::core::is_cumulative_adjusted_field(f.as_str()));
            let adjustment_channel = if needs_adj {
                Some(*field_indices.get("adj_factor").ok_or_else(|| {
                    DataError::UnknownReference {
                        kind: ReferenceKind::Field,
                        key: "adj_factor".to_string(),
                    }
                })?)
            } else {
                None
            };
            for (output_channel, field) in fields.iter().enumerate() {
                let physical_name =
                    crate::panel::core::raw_escape_hatch_physical_field(field.as_str())
                        .unwrap_or(field.as_str());
                let input_channel = *field_indices.get(physical_name).ok_or_else(|| {
                    DataError::UnknownReference {
                        kind: ReferenceKind::Field,
                        key: physical_name.to_string(),
                    }
                })?;
                let start = input_channel * cells_per_channel;
                adjusted_values.extend_from_slice(&values[start..start + cells_per_channel]);
                adjusted_missing.extend_from_slice(&missing[start..start + cells_per_channel]);

                let is_price =
                    crate::panel::core::is_cumulative_adjusted_price_field(field.as_str());
                let is_volume =
                    crate::panel::core::is_cumulative_adjusted_volume_field(field.as_str());
                if !is_price && !is_volume {
                    continue;
                }
                let adj_channel =
                    adjustment_channel.ok_or_else(|| DataError::UnknownReference {
                        kind: ReferenceKind::Field,
                        key: "adj_factor".to_string(),
                    })?;
                for (date_index, date) in dates.iter().enumerate() {
                    for (instrument_index, instrument) in instruments.iter().enumerate() {
                        let cell_index = date_index * instruments.len() + instrument_index;
                        let input_offset = input_channel * cells_per_channel + cell_index;
                        if missing[input_offset].is_some() {
                            continue;
                        }
                        let adjustment_offset = adj_channel * cells_per_channel + cell_index;
                        if missing[adjustment_offset].is_some()
                            || !values[adjustment_offset].is_finite()
                            || values[adjustment_offset] <= 0.0
                        {
                            return Err(DataError::PriceUnavailable {
                                reason: format!(
                                    "instrument {:?} has present {:?} but invalid adj_factor on {:?}",
                                    instrument,
                                    field.as_str(),
                                    date
                                ),
                            });
                        }
                        let adjusted = if is_price {
                            values[input_offset] * values[adjustment_offset]
                        } else {
                            values[input_offset] / values[adjustment_offset]
                        };
                        if !adjusted.is_finite() {
                            return Err(DataError::PriceUnavailable {
                                reason: format!(
                                    "instrument {:?} cumulative adjustment for {:?} is non-finite on {:?}",
                                    instrument,
                                    field.as_str(),
                                    date
                                ),
                            });
                        }
                        let output_offset = output_channel * cells_per_channel + cell_index;
                        adjusted_values[output_offset] = adjusted;
                    }
                }
            }
            (adjusted_values, adjusted_missing)
        }
    };
    Ok((output_values, output_missing))
}
