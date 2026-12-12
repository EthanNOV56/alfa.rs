//! Point-in-Time `Pool` read/query surface (`snapshot`, `slice`, `panel`, `event_view`) (L1).

use std::collections::{BTreeMap, HashMap, HashSet};

use alfars_core::time::{
    Date, DateRange, Duration, Frequency, Timestamp, TradingDate, VisibilityCtx,
};

use crate::schema::types::*;

use super::columnar::{
    CELL_ABSENT, CELL_PRESENT, CELL_REASON_BASE, CELL_REASON_OVERFLOW, read_lock,
};
use super::store::{Pool, apply_panel_price_basis, pool_membership_key};

// ---------------------------------------------------------------------------
// §3.8 Pool
// ---------------------------------------------------------------------------

impl Pool {
    pub fn snapshot(
        &self,
        ctx: &VisibilityCtx,
        at: Timestamp,
        contract: &PoolContract,
    ) -> Result<PoolSnapshot, DataError> {
        // cr-055: query point ≤ ctx visible upper bound (fail-closed, no
        // silent clamp); the members lookup below is itself the point query,
        // so no row-level filter applies here.
        ctx.check_query_point(at)
            .map_err(|e| DataError::VisibilityBreach {
                reason: format!("snapshot.at: {e}"),
            })?;
        if let PoolBase::Explicit(declared) = &contract.base {
            let mut members = declared.clone();
            members.sort();
            members.dedup();
            return Ok(PoolSnapshot {
                taken_at: at,
                members,
                contract: contract.clone(),
                version: PoolSnapshotVersion::ExplicitContract {
                    fingerprint: pool_contract_fingerprint(contract)?,
                },
            });
        }
        let key = pool_membership_key(contract)?;
        let all_members = self.members.read().map_err(|_| DataError::Internal {
            reason: "pool members lock poisoned".to_string(),
        })?;
        let found = all_members
            .get(&key)
            .and_then(|timeline| timeline.range(..=at).next_back());
        let Some((taken_at, record)) = found else {
            return Err(DataError::SnapshotUnavailable {
                at,
                contract_key: key.0,
            });
        };
        // cr-064 (as_of ruling, corrected 2026-08-18): the pre-lake past
        // relaxes publication gates on the informational face too — see
        // the panel.rs validate_data_version note.
        let _ = (record.version.created_at, at);
        Ok(PoolSnapshot {
            taken_at: *taken_at,
            members: record.members.clone(),
            contract: contract.clone(),
            version: PoolSnapshotVersion::Published(record.version.clone()),
        })
    }

    pub fn slice(
        &self,
        ctx: &VisibilityCtx,
        dataset: &DatasetHandle,
        instrument: InstrumentId,
        window: DateRange,
        columns: &[FieldName],
    ) -> Result<ColumnSlice, DataError> {
        self.require_ordinary_dataset(dataset)?;
        // cr-057alpha §B: composite handles read the same in-memory
        // columnar store, but the version comes from the archive's
        // materialized version — never `default_version` — and the query is
        // fail-closed: never stitched = `Unmaterialized` Err (N-13, no
        // panic); any member's current version diverging from the
        // materialized inputs = `StaleComposite` Err (F-5/N-11 — the
        // archive's lineage steps are the only inputs store, no self-made
        // version storage; fingerprints carry version identity here).
        let is_composite = self
            .composites
            .read()
            .map_err(|_| DataError::Internal {
                reason: "pool composites lock poisoned".to_string(),
            })?
            .contains(dataset);
        let slice_version = if is_composite {
            let Some(version) = self.archive.try_current_version(dataset) else {
                return Err(DataError::Unmaterialized {
                    dataset: format!("{dataset:?}"),
                });
            };
            for step in &self.archive.try_lineage(&version)?.steps {
                let Some(input) = &step.input else {
                    continue;
                };
                let diverged = self
                    .archive
                    .try_current_version(&input.dataset)
                    .map(|current| current.fingerprint != input.fingerprint)
                    .unwrap_or(true);
                if diverged {
                    return Err(DataError::StaleComposite {
                        dataset: format!("{dataset:?}"),
                        member: format!("{:?}", input.dataset),
                    });
                }
            }
            Some(version)
        } else {
            // cr-057beta (review-3 N-9): physical handles take their version
            // from the archive too (`try_current_version`, never a panic) —
            // same reroute as the composite branch (cr-057alpha precedent).
            // `default_version` remains only while no version exists yet.
            self.archive.try_current_version(dataset)
        };
        let rows_data = self.columns.read().map_err(|_| DataError::Internal {
            reason: "pool columns lock poisoned".to_string(),
        })?;
        let table = rows_data.get(dataset);
        // cr-055: rows are day-keyed — the visibility filter is the
        // day-granularity mechanical dispatch (`admits_day`).
        let mut selected_idx: Vec<(Date, usize)> = if let Some(table) = table {
            table
                .dates
                .iter()
                .zip(&table.instruments)
                .enumerate()
                .filter_map(|(idx, (&d, &inst))| {
                    (inst == instrument
                        && d >= window.start()
                        && d <= window.end()
                        && ctx.admits_day(TradingDate::from_days(d.days() as u64)))
                    .then_some((d, idx))
                })
                .collect()
        } else {
            Vec::new()
        };
        selected_idx.sort_by_key(|(d, _)| *d);
        let rows: Vec<TradingDate> = selected_idx
            .iter()
            .map(|(d, _)| TradingDate::from_days(d.days() as u64))
            .collect();
        let mut out_columns: Vec<(FieldName, Vec<f64>)> = columns
            .iter()
            .map(|c| (c.clone(), Vec::with_capacity(selected_idx.len())))
            .collect();
        let mut out_missing: Vec<(FieldName, Vec<Option<MissingReason>>)> = columns
            .iter()
            .map(|c| (c.clone(), Vec::with_capacity(selected_idx.len())))
            .collect();
        if let Some(table) = table {
            let col_indices: Vec<Option<usize>> = columns
                .iter()
                .map(|c| table.field_index.get(c.as_str()).copied())
                .collect();
            for (_, row_idx) in &selected_idx {
                for (ci, ((_, vec), (_, mvec))) in col_indices
                    .iter()
                    .zip(out_columns.iter_mut().zip(out_missing.iter_mut()))
                {
                    match ci {
                        Some(col) => {
                            let reason = table.reason_at(*col, *row_idx);
                            if reason.is_none() {
                                vec.push(table.values[*col][*row_idx]);
                                mvec.push(None);
                            } else {
                                vec.push(f64::NAN);
                                mvec.push(reason);
                            }
                        }
                        None => {
                            vec.push(f64::NAN);
                            mvec.push(Some(MissingReason::Missing));
                        }
                    }
                }
            }
        }
        Ok(ColumnSlice {
            dataset: *dataset,
            window,
            rows,
            columns: out_columns,
            missing: out_missing,
            marks: vec![],
            // cr-057alpha §B + cr-057beta (N-9): composite handles carry
            // the materialized archive version, physical handles their
            // archive current version when one exists; `default_version`
            // stays reserved for never-versioned data (the other five
            // sites are untouched).
            version: slice_version.unwrap_or_else(|| self.default_version.clone()),
        })
    }

    /// cr-066: many-instrument slice over ONE dataset — a single scan of
    /// the dataset's rows serves every request (the universe-driven panel
    /// axis makes N inputs ≈ the whole market over one table; a
    /// per-instrument `slice` was a full-table pass per input). Output[i]
    /// is byte-identical to `slice(ctx, dataset, requests[i].0, window,
    /// &requests[i].1)` — same version resolution (including the
    /// composite Unmaterialized/StaleComposite guards), same row
    /// filtering/ordering, same column/missing construction.
    pub fn slice_many(
        &self,
        ctx: &VisibilityCtx,
        dataset: &DatasetHandle,
        requests: &[(InstrumentId, Vec<FieldName>)],
        window: DateRange,
    ) -> Result<Vec<ColumnSlice>, DataError> {
        self.require_ordinary_dataset(dataset)?;
        let slice_version = self.resolve_dataset_version(dataset)?;
        // One scan buckets the in-window, admitted rows per requested
        // instrument (scan order; sorted by date per bucket below, same
        // ordering discipline as `slice`).
        let mut buckets: std::collections::HashMap<
            InstrumentId,
            Vec<(alfars_core::time::Date, usize)>,
        > = std::collections::HashMap::new();
        let rows_data = self.columns.read().map_err(|_| DataError::Internal {
            reason: "pool columns lock poisoned".to_string(),
        })?;
        let table = rows_data.get(dataset);
        if let Some(table) = table {
            let wanted: std::collections::HashSet<InstrumentId> =
                requests.iter().map(|(instrument, _)| *instrument).collect();
            for (index, (&d, &inst)) in table.dates.iter().zip(&table.instruments).enumerate() {
                if wanted.contains(&inst)
                    && d >= window.start()
                    && d <= window.end()
                    && ctx.admits_day(TradingDate::from_days(d.days() as u64))
                {
                    buckets.entry(inst).or_default().push((d, index));
                }
            }
        }
        let mut out = Vec::with_capacity(requests.len());
        for (instrument, columns) in requests {
            let selected_idx: Vec<(Date, usize)> = buckets
                .get(instrument)
                .map(|bucket| {
                    let mut bucket = bucket.clone();
                    bucket.sort_by_key(|(d, _)| *d);
                    bucket
                })
                .unwrap_or_default();
            let rows: Vec<TradingDate> = selected_idx
                .iter()
                .map(|(d, _)| TradingDate::from_days(d.days() as u64))
                .collect();
            let mut out_columns: Vec<(FieldName, Vec<f64>)> = columns
                .iter()
                .map(|c| (c.clone(), Vec::with_capacity(selected_idx.len())))
                .collect();
            let mut out_missing: Vec<(FieldName, Vec<Option<MissingReason>>)> = columns
                .iter()
                .map(|c| (c.clone(), Vec::with_capacity(selected_idx.len())))
                .collect();
            if let Some(table) = table {
                let col_indices: Vec<Option<usize>> = columns
                    .iter()
                    .map(|c| table.field_index.get(c.as_str()).copied())
                    .collect();
                for (_, row_idx) in &selected_idx {
                    for (ci, ((_, vec), (_, mvec))) in col_indices
                        .iter()
                        .zip(out_columns.iter_mut().zip(out_missing.iter_mut()))
                    {
                        match ci {
                            Some(col) => {
                                let reason = table.reason_at(*col, *row_idx);
                                if reason.is_none() {
                                    vec.push(table.values[*col][*row_idx]);
                                    mvec.push(None);
                                } else {
                                    vec.push(f64::NAN);
                                    mvec.push(reason);
                                }
                            }
                            None => {
                                vec.push(f64::NAN);
                                mvec.push(Some(MissingReason::Missing));
                            }
                        }
                    }
                }
            }
            out.push(ColumnSlice {
                dataset: *dataset,
                window,
                rows,
                columns: out_columns,
                missing: out_missing,
                marks: vec![],
                version: slice_version
                    .clone()
                    .unwrap_or_else(|| self.default_version.clone()),
            });
        }
        Ok(out)
    }

    fn resolve_dataset_version(
        &self,
        dataset: &DatasetHandle,
    ) -> Result<Option<DataVersion>, DataError> {
        let is_composite = self
            .composites
            .read()
            .map_err(|_| DataError::Internal {
                reason: "pool composites lock poisoned".to_string(),
            })?
            .contains(dataset);
        if is_composite {
            let Some(version) = self.archive.try_current_version(dataset) else {
                return Err(DataError::Unmaterialized {
                    dataset: format!("{dataset:?}"),
                });
            };
            for step in &self.archive.try_lineage(&version)?.steps {
                let Some(input) = &step.input else {
                    continue;
                };
                let diverged = self
                    .archive
                    .try_current_version(&input.dataset)
                    .map(|current| current.fingerprint != input.fingerprint)
                    .unwrap_or(true);
                if diverged {
                    return Err(DataError::StaleComposite {
                        dataset: format!("{dataset:?}"),
                        member: format!("{:?}", input.dataset),
                    });
                }
            }
            Ok(Some(version))
        } else {
            Ok(self.archive.try_current_version(dataset))
        }
    }

    pub fn coverage(&self, dataset: &DatasetHandle) -> Result<CoverageDecl, DataError> {
        Ok(read_lock(&self.coverage, "coverage")?
            .get(dataset)
            .cloned()
            .unwrap_or(CoverageDecl {
                start: None,
                end: None,
                gaps: vec![],
            }))
    }

    // DEBT-060: no VisibilityCtx / query-point check; `values` are not
    // window-clipped and misalign with `rows` — close before first consumer.
    pub fn vector_slice(
        &self,
        dataset: &DatasetHandle,
        window: DateRange,
        fields: &[FieldName],
    ) -> Result<VectorSlice, DataError> {
        self.require_ordinary_dataset(dataset)?;
        let columns: Vec<VectorField> = self
            .vectors
            .read()
            .map_err(|_| DataError::Internal {
                reason: "pool vectors lock poisoned".to_string(),
            })?
            .get(dataset)
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .filter(|v| fields.iter().any(|f| f == &v.name))
            .collect();
        for v in &columns {
            if v.values.iter().any(|row| row.len() != v.dim) {
                return Err(DataError::Internal {
                    reason: format!("vector dim mismatch for {}", v.name.as_str()),
                });
            }
        }
        let rows = self
            .columns
            .read()
            .map_err(|_| DataError::Internal {
                reason: "pool columns lock poisoned".to_string(),
            })?
            .get(dataset)
            .map(|table| {
                table
                    .dates
                    .iter()
                    .copied()
                    .filter(|d| *d >= window.start() && *d <= window.end())
                    .map(|d| TradingDate::from_days(d.days() as u64))
                    .collect()
            })
            .unwrap_or_default();
        Ok(VectorSlice {
            dataset: *dataset,
            window,
            rows,
            columns,
            marks: vec![],
            version: self
                .archive
                .try_current_version(dataset)
                .unwrap_or_else(|| self.default_version.clone()),
        })
    }

    // DEBT-060: no VisibilityCtx / time filter; NeighborEntry has no time
    // dimension — close before first consumer.
    pub fn neighbor_view(
        &self,
        spec: &RelationSpec,
        at: Timestamp,
    ) -> Result<NeighborView, DataError> {
        self.require_ordinary_dataset(&spec.dataset)?;
        Ok(NeighborView {
            at,
            entries: self
                .neighbors
                .read()
                .map_err(|_| DataError::Internal {
                    reason: "pool neighbors lock poisoned".to_string(),
                })?
                .get(&spec.dataset)
                .cloned()
                .unwrap_or_default(),
            version: self
                .archive
                .try_current_version(&spec.dataset)
                .unwrap_or_else(|| self.default_version.clone()),
        })
    }

    pub fn panel(
        &self,
        ctx: &VisibilityCtx,
        calendar: &BoundCalendar,
        spec: &PanelSpec,
    ) -> Result<Panel, DataError> {
        for input in &spec.inputs {
            self.require_ordinary_dataset(&input.dataset)?;
        }
        ctx.check_query_point(spec.as_of)
            .map_err(|error| DataError::VisibilityBreach {
                reason: format!("panel.as_of: {error}"),
            })?;
        if spec.frequency != Frequency::D1 {
            return Err(DataError::UnsupportedFrequency {
                reference: format!("{:?}", spec.frequency),
            });
        }
        if spec.usage == Usage::Execution && spec.price_basis != PanelPriceBasis::Raw {
            return Err(DataError::Internal {
                reason: "Execution Panel requires raw price basis".to_string(),
            });
        }
        if spec.market != "CN"
            || calendar.semantics().market() != spec.market
            || calendar.lineage().market() != spec.market
            || calendar.lineage().kind() != &CalendarKind::Trading
        {
            return Err(DataError::Internal {
                reason: format!(
                    "PanelSpec market {:?} does not match bound calendar market {:?}",
                    spec.market,
                    calendar.lineage().market()
                ),
            });
        }
        // cr-064 (B10 as_of fix, mirrors PanelSpec): the calendar is a
        // pre-announced schedule fact — day-capped by the panel window
        // (end ≤ as_of trading day), not publication-gated; informational
        // inputs keep their publication gates. Pre-lake history declares
        // revision-ignorance (unrecoverable snapshots); from the lake era
        // on, per-observation versioning makes revisions detectable.
        let as_of_day = calendar
            .semantics()
            .trading_date_of(spec.as_of)
            .map_err(|error| DataError::Internal {
                reason: format!("PanelSpec as_of trading date lookup failed: {error}"),
            })?;
        if TradingDate::from(spec.window.end()) > as_of_day {
            return Err(DataError::Internal {
                reason: format!(
                    "PanelSpec window end {:?} is later than as_of trading date {:?}",
                    spec.window.end(),
                    as_of_day
                ),
            });
        }

        let dates: Vec<TradingDate> = calendar
            .semantics()
            .trading_days_in(spec.window)
            .iter()
            .copied()
            .filter(|date| ctx.admits_day(*date))
            .collect();

        let mut instruments: Vec<InstrumentId> =
            spec.inputs.iter().map(|input| input.instrument).collect();
        instruments.sort();
        instruments.dedup();
        let universe_version = if let Some(contract) = &spec.universe {
            let snapshot = self.snapshot(ctx, spec.as_of, contract)?;
            let members: HashSet<InstrumentId> = snapshot.members.into_iter().collect();
            instruments.retain(|instrument| members.contains(instrument));
            Some(snapshot.version)
        } else {
            None
        };

        let mut input_fields: Vec<FieldName> = spec
            .inputs
            .iter()
            .flat_map(|input| input.fields.iter().cloned())
            .collect();
        input_fields.sort_by(|left, right| left.as_str().cmp(right.as_str()));
        input_fields.dedup_by(|left, right| left.as_str() == right.as_str());
        let fields = spec.output_fields.clone();

        let input_cell_count = input_fields
            .len()
            .checked_mul(dates.len())
            .and_then(|count| count.checked_mul(instruments.len()))
            .ok_or_else(|| DataError::Internal {
                reason: "Panel shape product overflow".to_string(),
            })?;
        let mut values = if input_cell_count >= 500_000 {
            use rayon::prelude::*;
            let mut v = vec![0.0_f64; input_cell_count];
            v.par_chunks_mut(65_536).for_each(|c| c.fill(f64::NAN));
            v
        } else {
            let mut v = Vec::new();
            v.try_reserve_exact(input_cell_count)
                .map_err(|error| DataError::Internal {
                    reason: format!("Panel value allocation failed: {error}"),
                })?;
            v.resize(input_cell_count, f64::NAN);
            v
        };
        let mut missing = if input_cell_count >= 500_000 {
            use rayon::prelude::*;
            let mut m: Vec<Option<MissingReason>> = vec![None; input_cell_count];
            m.par_chunks_mut(65_536)
                .for_each(|c| c.fill(Some(MissingReason::Missing)));
            m
        } else {
            let mut m = Vec::new();
            m.try_reserve_exact(input_cell_count)
                .map_err(|error| DataError::Internal {
                    reason: format!("Panel missing allocation failed: {error}"),
                })?;
            m.resize(input_cell_count, Some(MissingReason::Missing));
            m
        };
        let mut written = if input_cell_count >= 500_000 {
            vec![false; input_cell_count]
        } else {
            let mut w = Vec::new();
            w.try_reserve_exact(input_cell_count)
                .map_err(|error| DataError::Internal {
                    reason: format!("Panel authority allocation failed: {error}"),
                })?;
            w.resize(input_cell_count, false);
            w
        };

        let date_indices: BTreeMap<TradingDate, usize> = dates
            .iter()
            .copied()
            .enumerate()
            .map(|(index, date)| (date, index))
            .collect();
        // O(1) dense day -> date_index lookup avoiding BTreeMap lookups per row.
        let (date_lut_min_day, date_lut): (u32, Vec<usize>) =
            if let (Some(first), Some(last)) = (dates.first(), dates.last()) {
                if let (Ok(first_d), Ok(last_d)) = (Date::try_from(*first), Date::try_from(*last)) {
                    let min_d = first_d.days();
                    let max_d = last_d.days();
                    let span = max_d
                        .checked_sub(min_d)
                        .and_then(|d| usize::try_from(d).ok())
                        .and_then(|d| d.checked_add(1));
                    if let Some(span) = span
                        && span <= 1_000_000
                    {
                        let mut lut = vec![usize::MAX; span];
                        for (index, td) in dates.iter().enumerate() {
                            if let Ok(d) = Date::try_from(*td)
                                && let Some(off) = d
                                    .days()
                                    .checked_sub(min_d)
                                    .and_then(|v| usize::try_from(v).ok())
                                && off < lut.len()
                            {
                                lut[off] = index;
                            }
                        }
                        (min_d, lut)
                    } else {
                        (0, Vec::new())
                    }
                } else {
                    (0, Vec::new())
                }
            } else {
                (0, Vec::new())
            };
        let lookup_date_index = |d: Date, td: TradingDate| -> Option<usize> {
            if !date_lut.is_empty() {
                let day = d.days();
                if day >= date_lut_min_day {
                    let off = (day - date_lut_min_day) as usize;
                    if off < date_lut.len() {
                        let idx = date_lut[off];
                        return (idx != usize::MAX).then_some(idx);
                    }
                }
                return None;
            }
            date_indices.get(&td).copied()
        };

        let instrument_indices: BTreeMap<InstrumentId, usize> = instruments
            .iter()
            .copied()
            .enumerate()
            .map(|(index, instrument)| (instrument, index))
            .collect();
        let field_indices: BTreeMap<&str, usize> = input_fields
            .iter()
            .enumerate()
            .map(|(index, field)| (field.as_str(), index))
            .collect();
        let marks = Vec::new();
        let mut lineages = Vec::new();

        // Direct columnar scatter per dataset: avoids materializing N
        // per-instrument `ColumnSlice` copies while enforcing the exact same
        // version, visibility, calendar, finite/NaN, and authority checks.
        let mut by_dataset: HashMap<DatasetHandle, Vec<usize>> = HashMap::new();
        for (index, input) in spec.inputs.iter().enumerate() {
            by_dataset.entry(input.dataset).or_default().push(index);
        }
        let mut dataset_versions: HashMap<DatasetHandle, DataVersion> =
            HashMap::with_capacity(by_dataset.len());
        let n_dates = dates.len();
        let n_instruments = instruments.len();
        let plane_len = n_dates * n_instruments;
        {
            let rows_data = self.columns.read().map_err(|_| DataError::Internal {
                reason: "pool columns lock poisoned".to_string(),
            })?;
            for (&dataset, indices) in &by_dataset {
                let version = self
                    .resolve_dataset_version(&dataset)?
                    .ok_or_else(|| DataError::Internal {
                        reason: format!(
                            "dataset {dataset:?} slice has no archived DataVersion (placeholder disallowed)"
                        ),
                    })?;
                if version.dataset != dataset || version.fingerprint.is_empty() {
                    return Err(DataError::Internal {
                        reason: format!(
                            "dataset {dataset:?} slice has a placeholder or mismatched DataVersion"
                        ),
                    });
                }
                let _ = (version.created_at, spec.as_of);
                dataset_versions.insert(dataset, version);
                let Some(table) = rows_data.get(&dataset) else {
                    continue;
                };
                // Map instrument -> list of (instrument_index, Vec<(channel, Option<table_col>, field_name)>).
                type InstChannelBindings<'a> = Vec<(usize, Vec<(usize, Option<usize>, &'a str)>)>;
                let mut per_inst: HashMap<InstrumentId, InstChannelBindings<'_>> =
                    HashMap::with_capacity(indices.len());
                for &idx in indices {
                    let input = &spec.inputs[idx];
                    let Some(instrument_index) = instrument_indices.get(&input.instrument).copied()
                    else {
                        continue;
                    };
                    let mut bindings = Vec::with_capacity(input.fields.len());
                    for field in &input.fields {
                        let channel = *field_indices.get(field.as_str()).ok_or_else(|| {
                            DataError::UnknownReference {
                                kind: ReferenceKind::Field,
                                key: field.as_str().to_string(),
                            }
                        })?;
                        let table_col = table.field_index.get(field.as_str()).copied();
                        bindings.push((channel, table_col, field.as_str()));
                    }
                    per_inst
                        .entry(input.instrument)
                        .or_default()
                        .push((instrument_index, bindings));
                }
                if per_inst.is_empty() {
                    continue;
                }

                // Fast path: every instrument in this dataset has a single target with identical
                // (channel, table_col) bindings (the standard 1d_panel / research layout).
                // Resolve (row_idx -> plane_cell) ONCE with last-instrument caching + O(1) date LUT,
                // then scatter channel-by-channel in parallel so each thread touches one contiguous
                // plane instead of striding across all channels simultaneously.
                let mut uniform_bindings: Option<&[(usize, Option<usize>, &str)]> = None;
                let mut is_uniform = true;
                for targets in per_inst.values() {
                    if targets.len() != 1 {
                        is_uniform = false;
                        break;
                    }
                    let b = targets[0].1.as_slice();
                    match uniform_bindings {
                        None => uniform_bindings = Some(b),
                        Some(first) if first == b => {}
                        Some(_) => {
                            is_uniform = false;
                            break;
                        }
                    }
                }

                if is_uniform
                    && plane_len > 0
                    && let Some(bindings) = uniform_bindings
                    && !bindings.is_empty()
                {
                    let mut inst_to_col: ahash::AHashMap<InstrumentId, usize> =
                        ahash::AHashMap::with_capacity(per_inst.len());
                    for (&inst, targets) in &per_inst {
                        inst_to_col.insert(inst, targets[0].0);
                    }
                    // Precompute row -> cell mapping once; bucket by date_index so plane writes
                    // stay sequential inside each row (~44 KB -> L1/L2 cache hot).
                    let mut date_counts = vec![0usize; n_dates];
                    let mut row_cells: Vec<(usize, usize)> = Vec::with_capacity(table.dates.len());
                    let mut last_inst: Option<(InstrumentId, Option<usize>)> = None;
                    for (row_idx, (&d, &inst)) in
                        table.dates.iter().zip(&table.instruments).enumerate()
                    {
                        if d < spec.window.start() || d > spec.window.end() {
                            continue;
                        }
                        let td = TradingDate::from_days(d.days() as u64);
                        if !ctx.admits_day(td) {
                            continue;
                        }
                        let instrument_index = match last_inst {
                            Some((li, idx_opt)) if li == inst => match idx_opt {
                                Some(i) => i,
                                None => continue,
                            },
                            _ => {
                                let idx_opt = inst_to_col.get(&inst).copied();
                                last_inst = Some((inst, idx_opt));
                                match idx_opt {
                                    Some(i) => i,
                                    None => continue,
                                }
                            }
                        };
                        let date_index =
                            lookup_date_index(d, td).ok_or_else(|| DataError::Internal {
                                reason: format!(
                                    "dataset {dataset:?} returned row {td:?} outside the calendar Panel axis"
                                ),
                            })?;
                        date_counts[date_index] += 1;
                        row_cells.push((row_idx, date_index * n_instruments + instrument_index));
                    }

                    // O(N) counting sort by date_index so writes into each channel plane are
                    // cache-local row-by-row instead of striding 44 KB per element.
                    let mut date_offsets = vec![0usize; n_dates];
                    let mut running = 0usize;
                    for d_i in 0..n_dates {
                        date_offsets[d_i] = running;
                        running += date_counts[d_i];
                    }
                    let mut ordered_cells: Vec<(usize, usize)> = vec![(0, 0); row_cells.len()];
                    for &(row_idx, cell) in &row_cells {
                        let d_i = cell / n_instruments;
                        let pos = date_offsets[d_i];
                        date_offsets[d_i] = pos + 1;
                        ordered_cells[pos] = (row_idx, cell);
                    }
                    drop(row_cells);

                    // Build a channel -> (table_col, field_name) lookup for parallel per-channel scatter.
                    let mut chan_map: Vec<Option<(Option<usize>, &str)>> =
                        vec![None; input_fields.len()];
                    for &(channel, table_col, field_name) in bindings {
                        if chan_map[channel].is_some() {
                            return Err(DataError::Internal {
                                reason: format!(
                                    "duplicate Panel authority at field {field_name:?} in dataset {dataset:?}"
                                ),
                            });
                        }
                        chan_map[channel] = Some((table_col, field_name));
                    }

                    use rayon::prelude::*;
                    let no_overflow = table.overflow_reasons.is_empty();
                    let scatter_res: Result<(), DataError> = values
                        .par_chunks_mut(plane_len)
                        .zip(missing.par_chunks_mut(plane_len))
                        .zip(written.par_chunks_mut(plane_len))
                        .enumerate()
                        .try_for_each(|(channel, ((val_plane, miss_plane), writ_plane))| {
                            let Some((table_col, field_name)) = chan_map[channel] else {
                                return Ok(());
                            };
                            match table_col {
                                Some(col) => {
                                    let src_vals = table.values[col].as_slice();
                                    let src_codes = table.missing_codes[col].as_slice();
                                    for &(row_idx, cell) in &ordered_cells {
                                        if writ_plane[cell] {
                                            let td = TradingDate::from_days(
                                                table.dates[row_idx].days() as u64,
                                            );
                                            let inst = table.instruments[row_idx];
                                            return Err(DataError::Internal {
                                                reason: format!(
                                                    "duplicate Panel authority at field {field_name:?}, date {td:?}, instrument {inst:?}"
                                                ),
                                            });
                                        }
                                        let code = src_codes[row_idx];
                                        if code == CELL_PRESENT {
                                            let v = src_vals[row_idx];
                                            if !v.is_finite() {
                                                return Err(DataError::Internal {
                                                    reason: format!(
                                                        "dataset {dataset:?} field {field_name:?} has a non-finite present value"
                                                    ),
                                                });
                                            }
                                            val_plane[cell] = v;
                                            miss_plane[cell] = None;
                                        } else {
                                            let reason = if code == CELL_ABSENT {
                                                Some(MissingReason::Missing)
                                            } else if no_overflow || code != CELL_REASON_OVERFLOW {
                                                Some(
                                                    table.missing_reasons
                                                        [usize::from(code - CELL_REASON_BASE)]
                                                    .clone(),
                                                )
                                            } else {
                                                table.reason_at(col, row_idx)
                                            };
                                            val_plane[cell] = f64::NAN;
                                            miss_plane[cell] = reason;
                                        }
                                        writ_plane[cell] = true;
                                    }
                                }
                                None => {
                                    for &(row_idx, cell) in &ordered_cells {
                                        if writ_plane[cell] {
                                            let td = TradingDate::from_days(
                                                table.dates[row_idx].days() as u64,
                                            );
                                            let inst = table.instruments[row_idx];
                                            return Err(DataError::Internal {
                                                reason: format!(
                                                    "duplicate Panel authority at field {field_name:?}, date {td:?}, instrument {inst:?}"
                                                ),
                                            });
                                        }
                                        val_plane[cell] = f64::NAN;
                                        miss_plane[cell] = Some(MissingReason::Missing);
                                        writ_plane[cell] = true;
                                    }
                                }
                            }
                            Ok(())
                        });
                    scatter_res?;
                    continue;
                }

                for (row_idx, (&d, &inst)) in table.dates.iter().zip(&table.instruments).enumerate()
                {
                    if d < spec.window.start() || d > spec.window.end() {
                        continue;
                    }
                    let td = TradingDate::from_days(d.days() as u64);
                    if !ctx.admits_day(td) {
                        continue;
                    }
                    let Some(targets) = per_inst.get(&inst) else {
                        continue;
                    };
                    let date_index =
                        lookup_date_index(d, td).ok_or_else(|| DataError::Internal {
                            reason: format!(
                                "dataset {dataset:?} returned row {td:?} outside the calendar Panel axis"
                            ),
                        })?;
                    for (instrument_index, bindings) in targets {
                        for &(channel, table_col, field_name) in bindings {
                            let (value, reason) = match table_col {
                                Some(col) => {
                                    let r = table.reason_at(col, row_idx);
                                    if r.is_none() {
                                        (table.values[col][row_idx], None)
                                    } else {
                                        (f64::NAN, r)
                                    }
                                }
                                None => (f64::NAN, Some(MissingReason::Missing)),
                            };
                            match &reason {
                                None if !value.is_finite() => {
                                    return Err(DataError::Internal {
                                        reason: format!(
                                            "dataset {dataset:?} field {field_name:?} has a non-finite present value"
                                        ),
                                    });
                                }
                                Some(_) if !value.is_nan() => {
                                    return Err(DataError::Internal {
                                        reason: format!(
                                            "dataset {dataset:?} field {field_name:?} missing value is not NaN"
                                        ),
                                    });
                                }
                                _ => {}
                            }
                            let offset = (channel * n_dates + date_index) * n_instruments
                                + *instrument_index;
                            if written[offset] {
                                return Err(DataError::Internal {
                                    reason: format!(
                                        "duplicate Panel authority at field {field_name:?}, date {td:?}, instrument {inst:?}"
                                    ),
                                });
                            }
                            values[offset] = value;
                            missing[offset] = reason;
                            written[offset] = true;
                        }
                    }
                }
            }
        }
        for input in &spec.inputs {
            if !instrument_indices.contains_key(&input.instrument) {
                continue;
            }
            let version = dataset_versions
                .get(&input.dataset)
                .ok_or_else(|| DataError::Unmaterialized {
                    dataset: format!("{:?}", input.dataset),
                })?
                .clone();
            lineages.push(PanelInputLineage::new(
                input.instrument,
                input.fields.clone(),
                version,
            ));
        }

        let (output_values, output_missing) = apply_panel_price_basis(
            &input_fields,
            &fields,
            &dates,
            &instruments,
            spec.price_basis,
            values,
            missing,
        )?;
        let core = PanelCore::try_new(
            fields.len(),
            dates,
            instruments,
            output_values,
            output_missing,
        )?;
        let version = PanelVersion::try_new(
            &self.registry,
            fields,
            lineages,
            spec.as_of,
            calendar.lineage().clone(),
            universe_version,
            spec.price_basis,
            &core,
        )?;
        Panel::try_new(core, marks, version)
    }

    /// Bounded strict-factor panel construction (CR-072a C10). The bound
    /// covers the task-owned canonical output buffers and is checked before
    /// the general panel path allocates them; it is never inferred from host
    /// free memory and never treated as a second run-level default.
    pub fn panel_bounded(
        &self,
        ctx: &VisibilityCtx,
        calendar: &BoundCalendar,
        spec: &PanelSpec,
        allocation_budget_bytes: u64,
    ) -> Result<Panel, DataError> {
        for input in &spec.inputs {
            self.require_ordinary_dataset(&input.dataset)?;
        }
        if allocation_budget_bytes == 0 {
            return Err(DataError::Internal {
                reason: "panel_bounded allocation_budget_bytes must be positive".into(),
            });
        }
        let dates = calendar.semantics().trading_days_in(spec.window).len();
        let mut instruments = spec
            .inputs
            .iter()
            .map(|input| input.instrument)
            .collect::<Vec<_>>();
        instruments.sort();
        instruments.dedup();
        let cells = dates
            .checked_mul(instruments.len())
            .and_then(|value| value.checked_mul(spec.output_fields.len()))
            .ok_or_else(|| DataError::Internal {
                reason: "panel_bounded shape overflow".into(),
            })?;
        let numeric = cells
            .checked_mul(std::mem::size_of::<f64>())
            .ok_or_else(|| DataError::Internal {
                reason: "panel_bounded numeric allocation overflow".into(),
            })?;
        let missing = cells
            .checked_mul(std::mem::size_of::<Option<MissingReason>>())
            .ok_or_else(|| DataError::Internal {
                reason: "panel_bounded missing allocation overflow".into(),
            })?;
        let axes = dates
            .checked_mul(std::mem::size_of::<TradingDate>())
            .and_then(|value| {
                instruments
                    .len()
                    .checked_mul(std::mem::size_of::<InstrumentId>())
                    .and_then(|instrument_bytes| value.checked_add(instrument_bytes))
            })
            .ok_or_else(|| DataError::Internal {
                reason: "panel_bounded axis allocation overflow".into(),
            })?;
        let required = numeric
            .checked_add(missing)
            .and_then(|value| value.checked_add(axes))
            .ok_or_else(|| DataError::Internal {
                reason: "panel_bounded allocation total overflow".into(),
            })?;
        if required as u64 > allocation_budget_bytes {
            return Err(DataError::Internal {
                reason: format!(
                    "panel_bounded requires {required} bytes, allocation budget is {allocation_budget_bytes}"
                ),
            });
        }
        self.panel(ctx, calendar, spec)
    }

    pub fn event_view(
        &self,
        ctx: &VisibilityCtx,
        dataset: &DatasetHandle,
        instruments: &[InstrumentId],
        window: Duration,
        at: Timestamp,
        filter: Option<EventFilter>,
    ) -> Result<EventView, DataError> {
        self.require_ordinary_dataset(dataset)?;
        // cr-055: query point ≤ ctx visible upper bound; the existing
        // `t ≤ at` row filter then implies `t ≤ bound` — no separate row
        // pass needed.
        ctx.check_query_point(at)
            .map_err(|e| DataError::VisibilityBreach {
                reason: format!("event_view.at: {e}"),
            })?;
        let events: Vec<(InstrumentId, Vec<FeedEvent>)> = self
            .events
            .read()
            .map_err(|_| DataError::Internal {
                reason: "pool events lock poisoned".to_string(),
            })?
            .get(dataset)
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .filter(|(id, _)| instruments.contains(id))
            .map(|(id, evs)| {
                let filtered: Vec<FeedEvent> = evs
                    .into_iter()
                    .filter(|e| {
                        if matches!(e, FeedEvent::Bar { bar, .. } if !bar.closed) {
                            return false;
                        }
                        let t = event_timestamp(e);
                        t.micros() <= at.micros()
                            && t.micros() + window.micros() >= at.micros()
                            && match &filter {
                                Some(EventFilter::ByType(kind)) => feed_event_kind(e) == *kind,
                                _ => true,
                            }
                    })
                    .collect();
                (id, filtered)
            })
            .collect();
        Ok(EventView {
            dataset: *dataset,
            at,
            window,
            filter,
            events,
            version: self
                .archive
                .try_current_version(dataset)
                .unwrap_or_else(|| self.default_version.clone()),
        })
    }
}

fn feed_event_kind(event: &FeedEvent) -> FeedEventKind {
    match event {
        FeedEvent::Bar { .. } => FeedEventKind::Bar,
        FeedEvent::Trade { .. } => FeedEventKind::Trade,
        FeedEvent::Quote { .. } => FeedEventKind::Quote,
        FeedEvent::Status { .. } => FeedEventKind::Status,
        FeedEvent::Auction { .. } => FeedEventKind::Auction,
        FeedEvent::Correction { .. } => FeedEventKind::Correction,
    }
}
