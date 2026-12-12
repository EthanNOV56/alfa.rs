//! Batch ingestion, dtype normalization, composite stitching, and pool loading for `Feed` (L1).

use std::collections::{BTreeMap, HashMap, HashSet};

use alfars_core::time::{Date, DateRange, Frequency, Timestamp};
use chrono::Datelike;

use crate::Sha256Hasher;
use crate::feed::pool::Pool;
use crate::schema::canonical::derive_canonical_fields;
use crate::schema::gateway::Gateway;
use crate::schema::registry::DatasetRegistry;
use crate::schema::types::*;
use crate::storage::archive::{Archive, DerivationDecl, apply_schema_map};

use super::replay::{Feed, clean_batch_to_events};

impl Feed {
    /// Apply the ordinary row-surface projection to one bounded corpus
    /// source batch without publishing it to Archive or retaining it in a
    /// Pool.  This is deliberately crate-private: the full `sync` verb owns
    /// normal ingestion, while the corpus exporter needs the same canonical
    /// mapping/gate semantics with a bounded market-row lifetime.
    pub fn project_expr_corpus_batch(
        &self,
        source: SourceId,
        dataset: DatasetHandle,
        raw: RawBatch,
    ) -> Result<CleanBatch, DataError> {
        if raw.source != source {
            return Err(DataError::Internal {
                reason: "bounded corpus batch/source mismatch".to_string(),
            });
        }
        let registered = self
            .sources
            .get(&source)
            .ok_or_else(|| DataError::UnknownReference {
                kind: ReferenceKind::Instrument,
                key: format!("{source:?}"),
            })?;
        let capabilities = registered.capabilities();
        let (raw, outcome) = project_row_batch(
            &self.registry,
            &self.gateway,
            self.supply.as_ref(),
            &capabilities,
            &dataset,
            raw,
        )?;
        let _ = raw;
        if outcome.verdict == Disposition::Rejected {
            return Err(DataError::Internal {
                reason: "gateway rejected bounded corpus batch".to_string(),
            });
        }
        if let Some(mark) = outcome
            .marks
            .iter()
            .find(|mark| mark.rule.starts_with("dtype:"))
        {
            return Err(DataError::Internal {
                reason: format!(
                    "bounded corpus batch carries dtype mark {:?} — not exportable",
                    mark.rule
                ),
            });
        }
        outcome.batch.ok_or_else(|| DataError::Internal {
            reason: "gateway accepted bounded corpus batch without a clean batch".to_string(),
        })
    }

    /// cr-057beta §A: sync gains the `pool` parameter (same pass-by-ref
    /// precedent as `stitch_composite` — Feed does not hold the Pool) and
    /// the row-surface pipeline, order pinned: pull → schema map → symbol
    /// row filter (§A-bis) → ingest dtype normalization (§C) →
    /// duplicate-value dedup (§D) → Gateway → Pool load (reload semantics
    /// §A-ter) → `Archive::append` publish → `ack`. The event face (memory
    /// events + tick event archive) is unchanged.
    // DEBT-040 (wired, cr-057beta batch 2): the production caller is the
    // DataSync station (the lab scheduler's `run_data_sync`).
    pub fn sync(
        &mut self,
        pool: &Pool,
        source: &SourceId,
        dataset: &DatasetHandle,
        mode: SyncMode,
        window: Option<DateRange>,
    ) -> Result<SyncReceipt, DataError> {
        self.sync_projected(pool, source, dataset, mode, window, None, 1)
    }

    /// Bounded column-projected + parallel variant of `Feed::sync` used by
    /// chunked on-demand materialization. When `projected_fields` is `Some`,
    /// only those canonical fields (plus `symbol`/`trade_date` and any inputs
    /// required by declared derivations such as `vwap` -> `amount`/`volume`)
    /// are pulled, validated against the projected contract, and merged into
    /// the columnar `Pool` without disturbing other materialized columns.
    #[allow(
        clippy::too_many_arguments,
        reason = "public Feed::sync_projected signature preserves existing cross-crate call sites"
    )]
    pub fn sync_projected(
        &mut self,
        pool: &Pool,
        source: &SourceId,
        dataset: &DatasetHandle,
        mode: SyncMode,
        window: Option<DateRange>,
        projected_fields: Option<&[String]>,
        max_threads: usize,
    ) -> Result<SyncReceipt, DataError> {
        if !self.registry.has(dataset) {
            return Err(DataError::UnknownReference {
                kind: ReferenceKind::Dataset,
                key: format!("{dataset:?}"),
            });
        }
        let src = self
            .sources
            .get_mut(source)
            .ok_or_else(|| DataError::UnknownReference {
                kind: ReferenceKind::Instrument,
                key: format!("{source:?}"),
            })?;
        let caps = src.capabilities();
        let required = match mode {
            SyncMode::FullBaseline | SyncMode::Incremental => Capability::BatchPull,
        };
        if !caps.capabilities.contains(&required)
            && !caps.capabilities.contains(&Capability::FileScan)
        {
            return Err(DataError::UnsupportedCapability {
                source: *source,
                capability: required,
            });
        }
        let cursor = src.cursor(dataset)?;
        // cr-057beta §A-ter (review-3 F-8): full mode ignores the cursor
        // watermark and re-pulls the whole window — a cursor-carrying full
        // pull would clear the Pool and then load only post-watermark rows
        // (the CH query adds `date >= watermark` whenever a cursor exists,
        // sources.rs:1611-1615), silently losing in-window history.
        // Incremental pushes the cursor down as before. (Correction reloads
        // on cursor-based sources require full mode — documented in §A-ter.)
        let pull_cursor = match mode {
            SyncMode::FullBaseline => None,
            SyncMode::Incremental => cursor.as_ref(),
        };
        let full_contract = self.registry.descriptor(dataset)?.contract.clone();
        let effective_contract = match projected_fields {
            Some(fields) => project_contract(&full_contract, fields),
            None => full_contract.clone(),
        };
        let tick_shaped = full_contract
            .fields
            .iter()
            .any(|f| f.name.as_str() == "event_kind");
        let row_face =
            !tick_shaped && self.registry.descriptor(dataset)?.frequency == Frequency::D1;

        // Fast columnar path for single-file 1d_panel Parquet sources:
        // bypasses per-row TypedRawRow/CleanRow String pivoting and loads
        // Arrow numeric slices straight into the columnar Pool.
        if row_face
            && let Some(archive) = &self.archive
            && let Some(col_batch) = src.pull_columnar_projected(
                dataset,
                window,
                projected_fields,
                &effective_contract,
                self.supply.as_ref(),
            )?
        {
            let received_at = col_batch.received_at;
            let published = if !col_batch.dates.is_empty() {
                let is_projected =
                    matches!((&mode, projected_fields), (SyncMode::Incremental, Some(_)));
                let version =
                    archive.append_projected_columnar(*dataset, &col_batch, is_projected)?;
                match mode {
                    SyncMode::FullBaseline => {
                        pool.replace_columnar(*dataset, col_batch, projected_fields)?;
                    }
                    SyncMode::Incremental => {
                        pool.merge_projected_columnar(*dataset, col_batch, projected_fields)?;
                    }
                }
                Some(version)
            } else {
                None
            };
            if let Some(advanced) = src.cursor(dataset)? {
                src.ack(dataset, &advanced)?;
            } else if let Some(c) = cursor.as_ref() {
                src.ack(dataset, c)?;
            }
            let receipt = IngestReceipt {
                version: published.unwrap_or(DataVersion {
                    dataset: *dataset,
                    schema: SchemaVersion { major: 1, minor: 0 },
                    fingerprint: String::new(),
                    created_at: received_at,
                    supersedes: None,
                }),
                marks: Vec::new(),
            };
            return Ok(SyncReceipt {
                receipt,
                cursor: cursor.unwrap_or(SyncCursor {
                    source: *source,
                    dataset: *dataset,
                    position: CursorPosition::Offset(0),
                    updated_at: received_at,
                }),
            });
        }

        let raw = src.pull_batch_projected(
            dataset,
            window,
            pull_cursor,
            projected_fields,
            max_threads.max(1),
        )?;
        let (raw, outcome) = project_row_batch_with_contract(
            &effective_contract,
            &self.gateway,
            self.supply.as_ref(),
            &caps,
            raw,
        )?;
        if outcome.verdict == Disposition::Rejected {
            return Err(DataError::Internal {
                reason: "gateway rejected sync batch".to_string(),
            });
        }
        if let Some(batch) = &outcome.batch {
            // Only retain in-memory FeedEvent copies for event/tick feeds or
            // archive-less feeds; D1 row-face Pool datasets never read
            // `Feed.events`, and populating it unconditionally leaked ~1-2 GiB
            // of uncounted FeedEvents on full-history A-share syncs.
            if !(row_face && self.archive.is_some()) {
                let events = clean_batch_to_events(dataset, batch);
                self.events
                    .write()
                    .map_err(|_| DataError::Internal {
                        reason: "feed events lock poisoned".to_string(),
                    })?
                    .extend(events);
            }
            // cr-050 tick face: symbol-bound file datasets archive Trade
            // events through the event face (already gated); memory path
            // stays as fallback. Conversion runs on the post-schema-map raw
            // batch via the golden converter — Gateway::check emits
            // CleanRows::Numeric, so the typed rows only exist pre-gate.
            if tick_shaped && let Some(archive) = &self.archive {
                // Timezone policy B: exchange-local wall
                // clocks re-base to true UTC via the market metadata channel
                // (A15 — unknown market = hard error, never a guessed offset).
                let desc = self.registry.descriptor(dataset)?;
                let offset = match desc.contract.timestamp.zone {
                    ZoneBasis::Utc => None,
                    ZoneBasis::ExchangeLocal => Some(
                        crate::market_utc_offset_micros(&desc.market).ok_or_else(|| {
                            DataError::Internal {
                                reason: format!(
                                    "ExchangeLocal zone with unknown market {}",
                                    desc.market
                                ),
                            }
                        })?,
                    ),
                };
                let trade_events =
                    crate::storage::sources::raw_batch_to_trade_events(&raw, offset)?;
                // cr-051 Quote face: snapshot rows of the same batch convert
                // to Quote events; both faces merge into ONE non-decreasing
                // stream (stable k-way merge of individually ordered
                // sources — not a re-sort; within-source disorder still
                // trips append_events' write-side assertion).
                let quote_events =
                    crate::storage::sources::raw_batch_to_quote_events(&raw, offset)?;
                let mut merged = Vec::with_capacity(trade_events.len() + quote_events.len());
                let (mut ti, mut qi) = (0usize, 0usize);
                loop {
                    match (trade_events.get(ti), quote_events.get(qi)) {
                        (Some(t), Some(q)) => {
                            if event_timestamp(t).micros() <= event_timestamp(q).micros() {
                                merged.push(t.clone());
                                ti += 1;
                            } else {
                                merged.push(q.clone());
                                qi += 1;
                            }
                        }
                        (Some(t), None) => {
                            merged.push(t.clone());
                            ti += 1;
                        }
                        (None, Some(q)) => {
                            merged.push(q.clone());
                            qi += 1;
                        }
                        (None, None) => break,
                    }
                }
                if !merged.is_empty() {
                    archive.append_events(dataset, merged, *source)?;
                }
            }
        }
        // cr-057beta §A row face: symbol-bound 1d-family datasets load the
        // gated rows into the Pool (reload semantics §A-ter) and publish the
        // version through `Archive::append` — the 1d row materialization
        // point (none existed before). Tick datasets keep the event face
        // only (§G.7); minute families belong to the DEBT-014 successor
        // batch. An archive-less Feed is the event-only face (same
        // condition shape as the event archive above).
        let mut published = None;
        if row_face && let (Some(archive), Some(batch)) = (&self.archive, &outcome.batch) {
            // §C load gate: a batch carrying any `dtype:*` quality mark
            // never enters the Pool (explicit Err — closes the
            // `max_violation_rate`-tolerant `Repaired` zero-fill path,
            // review-1 F-2; the DEBT-038 zero-fill body itself is untouched).
            if let Some(mark) = outcome.marks.iter().find(|m| m.rule.starts_with("dtype:")) {
                return Err(DataError::Internal {
                    reason: format!(
                        "sync batch carries dtype mark {:?} — not loaded into Pool",
                        mark.rule
                    ),
                });
            }
            let row_count = match &batch.rows {
                CleanRows::Numeric(rows) => rows.len(),
                CleanRows::Typed(rows) => rows.len(),
            };
            if row_count > 0 {
                published = Some(load_pool_and_publish(
                    pool,
                    archive,
                    dataset,
                    mode,
                    batch,
                    raw.received_at,
                    projected_fields,
                )?);
            }
            // An empty pull loads nothing and clears nothing (§A-ter: an
            // empty re-pull leaves existing rows untouched; the
            // empty-after-filter case already errored at §A-bis).
        }
        if let Some(advanced) = src.cursor(dataset)? {
            src.ack(dataset, &advanced)?;
        } else if let Some(c) = cursor.as_ref() {
            src.ack(dataset, c)?;
        }
        let receipt = IngestReceipt {
            version: published.unwrap_or(DataVersion {
                dataset: *dataset,
                schema: SchemaVersion { major: 1, minor: 0 },
                fingerprint: String::new(),
                created_at: raw.received_at,
                supersedes: None,
            }),
            marks: outcome.marks,
        };
        Ok(SyncReceipt {
            receipt,
            cursor: cursor.unwrap_or(SyncCursor {
                source: *source,
                dataset: *dataset,
                position: CursorPosition::Offset(0),
                updated_at: raw.received_at,
            }),
        })
    }

    /// cr-057alpha §B: materialize a composite dataset. Reads the members'
    /// columnar rows from the Pool (the archive intentionally has no read
    /// face — the Pool is where sync-loaded rows live), selects columns by
    /// the authoritative field map, unions the row axes (a date missing
    /// from the authoritative member = field-level missing, never filled
    /// from a secondary member, never resampled/converted), then IN PINNED
    /// ORDER (review-3 N-15): loads the stitched rows into the Pool via
    /// `insert_row` → publishes the version through `Archive::append_derived`;
    /// an append failure rolls the Pool load back (no "version published,
    /// Pool empty" state). Atomicity (N-3): nothing is published before the
    /// append — any member read failure leaves the version untouched. The
    /// batch does NOT re-pass the Gateway (design rule: member
    /// batches each passed `sync`'s gate; stitch adds no new information
    /// and no numeric processing; the derived channel `append_derived` is
    /// explicit, not a disguised ordinary CleanBatch). Idempotent: an
    /// unchanged member version combination returns the existing version
    /// without minting a new one. Unregistered / non-composite handle =
    /// Err. `pool` is a parameter because Feed does not hold the Pool
    /// (spec-amendment pins the verb on Feed; the wiring lands here).
    pub fn stitch_composite(
        &mut self,
        pool: &Pool,
        composite: &DatasetHandle,
        window: Option<DateRange>,
    ) -> Result<IngestReceipt, DataError> {
        let Some(registration) = self.registry.composite(composite) else {
            if self.registry.has(composite) {
                return Err(DataError::Internal {
                    reason: format!("{composite:?} is not a composite dataset"),
                });
            }
            return Err(DataError::UnknownReference {
                kind: ReferenceKind::Dataset,
                key: format!("{composite:?}"),
            });
        };
        let decl = registration.decl.clone();
        let snapshots = registration.snapshots.clone();
        let archive = self.archive.as_ref().ok_or_else(|| DataError::Internal {
            reason: "stitch_composite requires an archive (with_archive)".to_string(),
        })?;
        // N-1: re-check the registration-time snapshots — a member contract
        // that dropped or re-specified an authoritative field
        // (SupplyChange::FieldDiscontinued family) is an explicit Err.
        for (member, field, spec) in &snapshots {
            let current = self
                .registry
                .descriptor(member)?
                .contract
                .fields
                .iter()
                .find(|f| f.name == *field)
                .ok_or_else(|| DataError::Internal {
                    reason: format!(
                        "member {member:?} no longer declares authoritative field {} (FieldDiscontinued)",
                        field.as_str()
                    ),
                })?;
            if current != spec {
                return Err(DataError::Internal {
                    reason: format!(
                        "member {member:?} FieldSpec for authoritative field {} drifted since registration",
                        field.as_str()
                    ),
                });
            }
        }
        let mut members: Vec<DatasetHandle> = decl.fields.iter().map(|cf| cf.from).collect();
        members.sort_by_key(|h| h.0);
        members.dedup();
        // Member current versions = the materialization inputs; any member
        // never materialized = Err before any mutation.
        let mut inputs: Vec<DataVersion> = Vec::with_capacity(members.len());
        for member in &members {
            let version =
                archive
                    .try_current_version(member)
                    .ok_or_else(|| DataError::Unmaterialized {
                        dataset: format!("{member:?}"),
                    })?;
            inputs.push(version);
        }
        // Declarative fingerprint (§1.8): hash(rule_version + member
        // fingerprints in handle order) — NOT a content hash; a
        // rule_version change with unchanged content still mints a version.
        let mut hasher = Sha256Hasher::new();
        hasher.update(decl.rule_version.as_bytes());
        for input in &inputs {
            hasher.update(b"\x00");
            hasher.update(input.fingerprint.as_bytes());
        }
        let fingerprint = hasher.finalize_hex();
        // Idempotent: an unchanged member version combination returns the
        // existing version; no new version is minted. Reload exception
        // (acceptance F-4): the version exists but the Pool holds no
        // composite rows (process restart with durable versions) — fall
        // through to rebuild + reload, then return the existing version
        // WITHOUT re-publishing.
        let existing_same = match archive.try_current_version(composite) {
            Some(v) if v.fingerprint == fingerprint => Some(v),
            _ => None,
        };
        if let Some(v) = &existing_same
            && !pool.column_rows(composite)?.is_empty()
        {
            return Ok(IngestReceipt {
                version: v.clone(),
                marks: vec![],
            });
        }
        // Build stitched rows purely mechanically (column select by field
        // map + row-axis union; the authoritative member missing a date =
        // field-level missing with its recorded reason, `Missing` when none
        // was recorded). All reads complete before any mutation (N-3).
        // cr-064: the stitch axis is (date, instrument) — field-level
        // authority composition across same-table-family members, with the
        // instrument axis riding each member row (the cr-057beta same-symbol
        // member constraint is retired).
        let mut axis: BTreeMap<(Date, InstrumentId), BTreeMap<String, f64>> = BTreeMap::new();
        let mut reasons: BTreeMap<((Date, InstrumentId), String), MissingReason> = BTreeMap::new();
        for cf in &decl.fields {
            for (date, instrument, fields, missing) in pool.column_rows(&cf.from)? {
                if let Some(w) = window
                    && (date < w.start() || date > w.end())
                {
                    continue;
                }
                match fields.iter().find(|(f, _)| f == &cf.field) {
                    Some((_, v)) => {
                        axis.entry((date, instrument))
                            .or_default()
                            .insert(cf.field.as_str().to_string(), *v);
                    }
                    None => {
                        axis.entry((date, instrument));
                        let reason = missing
                            .iter()
                            .find(|(f, _)| f == &cf.field)
                            .map(|(_, r)| r.clone())
                            .unwrap_or(MissingReason::Missing);
                        reasons.insert(((date, instrument), cf.field.as_str().to_string()), reason);
                    }
                }
            }
        }
        let mut stitched: DateKeyedRows = Vec::with_capacity(axis.len());
        for ((date, instrument), values) in &axis {
            let mut fields = Vec::with_capacity(decl.fields.len());
            let mut missing = Vec::new();
            for cf in &decl.fields {
                match values.get(cf.field.as_str()) {
                    Some(v) => fields.push((cf.field.clone(), *v)),
                    None => {
                        let reason = reasons
                            .get(&((*date, *instrument), cf.field.as_str().to_string()))
                            .cloned()
                            .unwrap_or(MissingReason::Missing);
                        missing.push((cf.field.clone(), reason));
                    }
                }
            }
            stitched.push((*date, *instrument, fields, missing));
        }
        // Pinned order step 1: load the Pool (wholesale replace; the prior
        // rows are snapshotted for the append-failure rollback).
        let prior = pool.column_rows(composite)?;
        pool.clear_rows(composite)?;
        pool.mark_composite(*composite)?;
        for (date, instrument, fields, missing) in &stitched {
            pool.insert_row(
                *composite,
                *date,
                *instrument,
                fields.clone(),
                missing.clone(),
            )?;
        }
        // Reload path (F-4): the version already existed — rows are back in
        // the Pool; nothing to publish and no rollback needed.
        if let Some(v) = existing_same {
            return Ok(IngestReceipt {
                version: v,
                marks: vec![],
            });
        }
        // Pinned order step 2: publish via the derived channel. The row
        // instrument is inert for the derived blob (Pool columnar rows are
        // date-keyed, symbol-less); symbol-bound members (binding equality
        // checked at registration, N-19) resolve their stable id, unbound
        // full-market composites carry InstrumentId(0) this batch.
        let created = inputs
            .iter()
            .map(|v| v.created_at)
            .max_by_key(|t| t.micros())
            .unwrap_or(Timestamp::from_micros(0));
        let marks = vec![QualityMark {
            rule: format!("composite-derive:{}", decl.rule_version),
            disposition: Disposition::Pass,
            missing: None,
            source: SourceId(0),
            at: created,
        }];
        let batch = CleanBatch {
            raw_version: DataVersion::new(*composite, "", created),
            rows: CleanRows::Numeric(
                stitched
                    .iter()
                    .map(|(_, row_instrument, fields, _)| CleanRow {
                        instrument: *row_instrument,
                        fields: fields.clone(),
                        // Field-level missing lives in the Pool per §A-bis;
                        // the row-level slot stays None here.
                        missing: None,
                    })
                    .collect(),
            ),
            marks: marks.clone(),
            verdict: Disposition::Pass,
        };
        let derivation = DerivationDecl {
            rule_version: decl.rule_version.clone(),
            inputs,
            fingerprint,
        };
        match archive.append_derived(batch, derivation) {
            Ok(version) => Ok(IngestReceipt { version, marks }),
            Err(e) => {
                // Rollback: restore the pre-load Pool rows — no "version
                // published but Pool empty", no half-loaded state either.
                let _ = pool.clear_rows(composite);
                for (date, instrument, fields, missing) in prior {
                    let _ = pool.insert_row(*composite, date, instrument, fields, missing);
                }
                Err(e)
            }
        }
    }

    pub fn blocks_source_switch(&self, current: &RawBatch, candidate: &RawBatch) -> bool {
        format!("{current:?}") != format!("{candidate:?}")
    }
}

/// Build a projected `DataContract` carrying only `symbol`, `trade_date`, the
/// requested canonical fields, and any inputs needed to derive them (e.g.,
/// `vwap` requires `amount` and `volume`).
fn project_contract(full: &DataContract, requested: &[String]) -> DataContract {
    let mut keep: HashSet<&str> = HashSet::with_capacity(requested.len() + 4);
    keep.insert("symbol");
    keep.insert("trade_date");
    for name in requested {
        keep.insert(name.as_str());
        if name == "vwap" {
            keep.insert("amount");
            keep.insert("volume");
        }
    }
    let mut out = full.clone();
    out.fields.retain(|spec| keep.contains(spec.name.as_str()));
    out
}

/// Chunk-invariant owner of the row projection shared by ordinary sync and
/// the bounded corpus exporter.  It has no Archive/Pool side effects.
fn project_row_batch(
    registry: &DatasetRegistry,
    gateway: &Gateway,
    supply: Option<&HashSet<String>>,
    capabilities: &SourceCapabilities,
    dataset: &DatasetHandle,
    raw: RawBatch,
) -> Result<(RawBatch, GateOutcome), DataError> {
    let contract = registry.descriptor(dataset)?.contract.clone();
    project_row_batch_with_contract(&contract, gateway, supply, capabilities, raw)
}

fn project_row_batch_with_contract(
    contract: &DataContract,
    gateway: &Gateway,
    supply: Option<&HashSet<String>>,
    capabilities: &SourceCapabilities,
    raw: RawBatch,
) -> Result<(RawBatch, GateOutcome), DataError> {
    let raw = apply_schema_map(raw, contract, &capabilities.schema_map)?;
    // Only derive fields that are present in the active (possibly projected) contract.
    let active_derived: Vec<FieldName> = capabilities
        .derived_fields
        .iter()
        .filter(|field| contract.fields.iter().any(|spec| &spec.name == *field))
        .cloned()
        .collect();
    let raw = derive_canonical_fields(raw, &active_derived)?;
    // cr-064: ingest supply scope — the declared symbol set filters the
    // whole-market source rows (row-level membership, byte-exact; the
    // instrument axis rides each surviving row).
    let raw = match supply {
        Some(supply) if !supply.is_empty() => filter_rows_by_supply(raw, supply)?,
        _ => raw,
    };
    // §C ingest dtype normalization and §D duplicate-value dedup are the
    // same pre-Gateway stages used by `Feed::sync`.
    let raw = normalize_ingest_dtypes(raw, contract)?;
    let raw = dedup_trade_date(raw)?;
    let calendar = CalendarFacts {
        kind: CalendarKind::Trading,
        version: CalendarVersion::Official,
        market: "CN".to_string(),
        days: vec![],
        published_at: raw.received_at,
    };
    let outcome = gateway.check(&raw, contract, &calendar);
    Ok((raw, outcome))
}

/// TypedValue variant label for normalization error messages.
fn variant_name(value: &TypedValue) -> &'static str {
    match value {
        TypedValue::Number(_) => "Number",
        TypedValue::Integer(_) => "Integer",
        TypedValue::Text(_) => "Text",
        TypedValue::Flag(_) => "Flag",
        TypedValue::Time(_) => "Time",
        TypedValue::Day(_) => "Day",
    }
}

/// `yyyymmdd` shape check: eight digits forming a valid civil date.
fn yyyymmdd_valid(value: i64) -> bool {
    (10_000_000..=99_999_999).contains(&value)
        && Date::from_civil(
            (value / 10000) as i32,
            ((value / 100) % 100) as u8,
            (value % 100) as u8,
        )
        .is_some()
}

/// cr-057beta §C: ingest dtype normalization — the CLOSED conversion
/// vocabulary governs semantic dtype differences only. `Integer`/`Number`
/// are physical representation variants of numeric values and pass through
/// (representation-level, not conversions — FieldDType semantic
/// discrimination does not apply to them); `Text` against a `Text`
/// contract field passes. First and only vocabulary entry:
/// `Day → Count(yyyymmdd)` — a pure integer recode (lossless; `Day` is a
/// civil day, no timezone interpretation). Every other non-numeric
/// TypedValue variant against the contract dtype is an out-of-vocabulary
/// semantic difference = explicit Err at THIS stage, before the Gateway
/// (it never reaches the gateway's dtype-violation branch). Fields with
/// duplicate values in one row (the §D double-value case) defer to the
/// dedup stage. Text-channel rows carry strings; the gateway's text branch
/// owns their parsing.
fn normalize_ingest_dtypes(raw: RawBatch, contract: &DataContract) -> Result<RawBatch, DataError> {
    let RawRows::Typed(mut rows) = raw.rows else {
        return Ok(raw);
    };
    let contract_dtypes: HashMap<&str, &FieldDType> = contract
        .fields
        .iter()
        .map(|f| (f.name.as_str(), &f.dtype))
        .collect();
    // Fast-path schema cache from row 0: avoids O(C^2) duplicate check and
    // per-cell HashMap lookups across 100k+ uniform Parquet/DataFrame rows.
    let cached_schema: Option<(Vec<String>, Vec<&FieldDType>)> = rows.first().and_then(|first| {
        let n_cols = first.values.len();
        for i in 0..n_cols {
            let ni = first.values[i].0.as_str();
            for (nj, _) in &first.values[(i + 1)..n_cols] {
                if nj.as_str() == ni {
                    return None;
                }
            }
        }
        let mut names = Vec::with_capacity(n_cols);
        let mut dtypes = Vec::with_capacity(n_cols);
        for (name, _) in &first.values {
            let &dtype = contract_dtypes.get(name.as_str())?;
            names.push(name.as_str().to_string());
            dtypes.push(dtype);
        }
        Some((names, dtypes))
    });
    for row in &mut rows {
        if let Some((cached_names, cached_dtypes)) = &cached_schema
            && row.values.len() == cached_names.len()
            && row
                .values
                .iter()
                .zip(cached_names)
                .all(|((n, _), cn)| n.as_str() == cn.as_str())
        {
            for ((name, value), &dtype) in row.values.iter_mut().zip(cached_dtypes) {
                match value {
                    TypedValue::Number(_) | TypedValue::Integer(_) => {}
                    TypedValue::Flag(b) if *dtype != FieldDType::Text => {
                        *value = TypedValue::Number(if *b { 1.0 } else { 0.0 });
                    }
                    TypedValue::Text(_) if *dtype == FieldDType::Text => {}
                    TypedValue::Text(s) if *dtype == FieldDType::Ratio => {
                        *value = TypedValue::Integer(
                            crate::storage::sources::stable_category_hash_i64(s),
                        );
                    }
                    TypedValue::Day(d) if *dtype == FieldDType::Count => {
                        let n =
                            chrono::NaiveDate::try_from(*d).map_err(|e| DataError::Internal {
                                reason: format!("invalid civil date: {e}"),
                            })?;
                        *value = TypedValue::Integer(
                            n.year() as i64 * 10000 + n.month() as i64 * 100 + n.day() as i64,
                        );
                    }
                    v => {
                        return Err(DataError::Internal {
                            reason: format!(
                                "ingest normalization: {} against contract dtype {:?} for field {} is outside the closed conversion vocabulary",
                                variant_name(v),
                                dtype,
                                name.as_str()
                            ),
                        });
                    }
                }
            }
            continue;
        }
        let n_cols = row.values.len();
        let mut has_dup = false;
        for i in 0..n_cols {
            let ni = row.values[i].0.as_str();
            for (nj, _) in &row.values[(i + 1)..n_cols] {
                if nj.as_str() == ni {
                    has_dup = true;
                    break;
                }
            }
            if has_dup {
                break;
            }
        }
        if !has_dup {
            for (name, value) in &mut row.values {
                let Some(&dtype) = contract_dtypes.get(name.as_str()) else {
                    return Err(DataError::Internal {
                        reason: format!(
                            "ingest normalization: field {} not in contract",
                            name.as_str()
                        ),
                    });
                };
                match value {
                    TypedValue::Number(_) | TypedValue::Integer(_) => {}
                    TypedValue::Flag(b) if *dtype != FieldDType::Text => {
                        *value = TypedValue::Number(if *b { 1.0 } else { 0.0 });
                    }
                    TypedValue::Text(_) if *dtype == FieldDType::Text => {}
                    TypedValue::Text(s) if *dtype == FieldDType::Ratio => {
                        *value = TypedValue::Integer(
                            crate::storage::sources::stable_category_hash_i64(s),
                        );
                    }
                    TypedValue::Day(d) if *dtype == FieldDType::Count => {
                        let n =
                            chrono::NaiveDate::try_from(*d).map_err(|e| DataError::Internal {
                                reason: format!("invalid civil date: {e}"),
                            })?;
                        *value = TypedValue::Integer(
                            n.year() as i64 * 10000 + n.month() as i64 * 100 + n.day() as i64,
                        );
                    }
                    v => {
                        return Err(DataError::Internal {
                            reason: format!(
                                "ingest normalization: {} against contract dtype {:?} for field {} is outside the closed conversion vocabulary",
                                variant_name(v),
                                dtype,
                                name.as_str()
                            ),
                        });
                    }
                }
            }
            continue;
        }
        let mut counts: HashMap<String, usize> = HashMap::new();
        for (name, _) in &row.values {
            *counts.entry(name.as_str().to_string()).or_default() += 1;
        }
        for (name, value) in &mut row.values {
            if counts.get(name.as_str()).copied().unwrap_or(0) > 1 {
                continue;
            }
            let Some(&dtype) = contract_dtypes.get(name.as_str()) else {
                return Err(DataError::Internal {
                    reason: format!(
                        "ingest normalization: field {} not in contract",
                        name.as_str()
                    ),
                });
            };
            match value {
                TypedValue::Number(_) | TypedValue::Integer(_) => {}
                TypedValue::Flag(b) if *dtype != FieldDType::Text => {
                    *value = TypedValue::Number(if *b { 1.0 } else { 0.0 });
                }
                TypedValue::Text(_) if *dtype == FieldDType::Text => {}
                TypedValue::Text(s) if *dtype == FieldDType::Ratio => {
                    *value =
                        TypedValue::Integer(crate::storage::sources::stable_category_hash_i64(s));
                }
                TypedValue::Day(d) if *dtype == FieldDType::Count => {
                    let n = chrono::NaiveDate::try_from(*d).map_err(|e| DataError::Internal {
                        reason: format!("invalid civil date: {e}"),
                    })?;
                    *value = TypedValue::Integer(
                        n.year() as i64 * 10000 + n.month() as i64 * 100 + n.day() as i64,
                    );
                }
                v => {
                    return Err(DataError::Internal {
                        reason: format!(
                            "ingest normalization: {} against contract dtype {:?} for field {} is outside the closed conversion vocabulary",
                            variant_name(v),
                            dtype,
                            name.as_str()
                        ),
                    });
                }
            }
        }
    }
    Ok(RawBatch {
        source: raw.source,
        rows: RawRows::Typed(rows),
        received_at: raw.received_at,
        encoding_applied: raw.encoding_applied,
    })
}

/// cr-057beta §D: duplicate-value dedup — the renamed file column
/// (`trade_date` Text) and the hive partition-injected column
/// (`trade_date` Integer, sources.rs:862-872) arriving in the SAME row.
/// Explicit priority + value-level consistency check, fail-closed: both
/// sides normalize to the contract dtype (the Text side parses as
/// `yyyymmdd` — a parse failure or non-yyyymmdd format is an explicit Err,
/// no format guessing); unequal values = DataError (the data
/// self-contradicts; never silently pick a side); equal = keep the
/// partition-injected value (path-derived wins — the hive layout validator
/// pins YYYYMMDD fixed width, the file column is free text) and drop the
/// file column value. Single-sided rows do not trigger dedup — they went
/// through §C normalization/passthrough.
fn dedup_trade_date(raw: RawBatch) -> Result<RawBatch, DataError> {
    let RawRows::Typed(rows) = raw.rows else {
        return Ok(raw);
    };
    let mut out = Vec::with_capacity(rows.len());
    for row in rows {
        let duplicates = row
            .values
            .iter()
            .filter(|(f, _)| f.as_str() == "trade_date")
            .count();
        if duplicates < 2 {
            out.push(row);
            continue;
        }
        let mut normalized_values: Vec<i64> = Vec::with_capacity(duplicates);
        for (f, v) in &row.values {
            if f.as_str() != "trade_date" {
                continue;
            }
            match v {
                TypedValue::Text(t) => {
                    let parsed = t
                        .parse::<i64>()
                        .ok()
                        .filter(|v| yyyymmdd_valid(*v))
                        .ok_or_else(|| DataError::Internal {
                            reason: format!(
                                "file trade_date {t:?} is not yyyymmdd (no format guessing)"
                            ),
                        })?;
                    normalized_values.push(parsed);
                }
                TypedValue::Integer(i) => {
                    if !yyyymmdd_valid(*i) {
                        return Err(DataError::Internal {
                            reason: format!(
                                "duplicate trade_date integer {i} is not valid yyyymmdd"
                            ),
                        });
                    }
                    normalized_values.push(*i);
                }
                TypedValue::Day(d) => {
                    let n = chrono::NaiveDate::try_from(*d).map_err(|e| DataError::Internal {
                        reason: format!("invalid civil date: {e}"),
                    })?;
                    normalized_values
                        .push(n.year() as i64 * 10000 + n.month() as i64 * 100 + n.day() as i64);
                }
                other => {
                    return Err(DataError::Internal {
                        reason: format!(
                            "duplicate trade_date value in unexpected shape {}",
                            variant_name(other)
                        ),
                    });
                }
            }
        }
        let partition = normalized_values[0];
        if let Some(&other) = normalized_values.iter().find(|&&v| v != partition) {
            return Err(DataError::Internal {
                reason: format!(
                    "duplicate trade_date values disagree: file {other} vs partition {partition} (never silently pick a side)"
                ),
            });
        }
        // Equal: keep the partition-injected value, drop the file column.
        let mut values = Vec::with_capacity(row.values.len());
        let mut kept = false;
        for (f, v) in row.values {
            if f.as_str() == "trade_date" {
                if !kept {
                    values.push((f, TypedValue::Integer(partition)));
                    kept = true;
                }
                continue;
            }
            values.push((f, v));
        }
        out.push(TypedRawRow { values });
    }
    Ok(RawBatch {
        source: raw.source,
        rows: RawRows::Typed(out),
        received_at: raw.received_at,
        encoding_applied: raw.encoding_applied,
    })
}

/// The date-keyed Pool row model: `(row key, present business values,
/// absent fields with their missing reasons)` per trading date. Shared by
/// the sync row load and the composite stitch derived channel (the
/// `StitchedRows` local alias unified here, review F-3).
// cr-064: decoded rows carry the instrument axis (CleanRow.instrument —
// previously dropped at decode under the date-keyed single-symbol model).
type DateKeyedRows = Vec<(
    Date,
    InstrumentId,
    Vec<(FieldName, f64)>,
    Vec<(FieldName, MissingReason)>,
)>;

/// cr-057beta §A/§A-ter: load the gated rows into the Pool with reload
/// semantics, then publish the version through `Archive::append` — pinned
/// order, same transaction semantics as `stitch_composite`: an append
/// failure rolls the Pool load back to the pre-load rows (no "version
/// published but Pool empty" and no "Pool loaded but no version"
/// half-states). Reload: full = `clear_rows` + load; incremental =
/// per-date replacement covering ONLY the dates the pull actually
/// returned (review-3 F-8 — unpulled window dates stay untouched).
fn load_pool_and_publish(
    pool: &Pool,
    archive: &Archive,
    dataset: &DatasetHandle,
    mode: SyncMode,
    batch: &CleanBatch,
    received_at: Timestamp,
    projected_fields: Option<&[String]>,
) -> Result<DataVersion, DataError> {
    let CleanRows::Numeric(rows) = &batch.rows else {
        return Err(DataError::Internal {
            reason: "sync row face requires numeric clean rows".to_string(),
        });
    };
    let keep_projected: Option<HashSet<&str>> =
        projected_fields.map(|fields| fields.iter().map(String::as_str).collect());
    // Decode the gated rows into the date-keyed Pool row model: the
    // `trade_date` dimension column is the row key (a missing or malformed
    // key is an explicit Err — a date-less row cannot be loaded); the
    // `symbol`/`trade_date` dimension columns never become Pool fields
    // (registry N-19); a NaN business value is a gateway-recorded field
    // absence and carries the row's missing reason.
    let mut decoded: DateKeyedRows = Vec::with_capacity(rows.len());
    let mut pulled_dates: HashSet<Date> = HashSet::new();
    for row in rows {
        let date_value = row
            .fields
            .iter()
            .find(|(f, _)| f.as_str() == "trade_date")
            .map(|(_, v)| *v)
            .filter(|v| v.is_finite() && v.fract() == 0.0)
            .ok_or_else(|| DataError::Internal {
                reason: format!("{dataset:?} row without a trade_date key cannot enter the Pool"),
            })?;
        let yyyymmdd = date_value as i64;
        if !yyyymmdd_valid(yyyymmdd) {
            return Err(DataError::Internal {
                reason: format!("{dataset:?} row trade_date {yyyymmdd} is not yyyymmdd"),
            });
        }
        let date = Date::from_civil(
            (yyyymmdd / 10000) as i32,
            ((yyyymmdd / 100) % 100) as u8,
            (yyyymmdd % 100) as u8,
        )
        .ok_or_else(|| DataError::Internal {
            reason: format!("{dataset:?} row trade_date {yyyymmdd} is out of civil range"),
        })?;
        let mut fields = Vec::new();
        let mut missing = Vec::new();
        for (f, v) in &row.fields {
            if f.as_str() == "trade_date" || f.as_str() == "symbol" {
                continue;
            }
            if let Some(keep) = &keep_projected
                && !keep.contains(f.as_str())
            {
                continue;
            }
            if v.is_nan() {
                missing.push((
                    f.clone(),
                    row.missing.clone().unwrap_or(MissingReason::Missing),
                ));
            } else {
                fields.push((f.clone(), *v));
            }
        }
        pulled_dates.insert(date);
        decoded.push((date, row.instrument, fields, missing));
    }
    // Pinned order step 1: load the Pool (the prior rows are snapshotted
    // for the append-failure rollback). Incremental only mutates the pulled
    // dates, so its snapshot is date-filtered: a chunked on-demand sync must
    // not clone the whole retained dataset on every chunk.
    let prior = match mode {
        SyncMode::FullBaseline => pool.column_rows(dataset)?,
        SyncMode::Incremental => pool.column_rows_for_dates(dataset, &pulled_dates)?,
    };
    match (&mode, projected_fields) {
        (SyncMode::Incremental, Some(projected)) => {
            pool.merge_projected_rows(*dataset, &pulled_dates, decoded, projected)?;
        }
        (SyncMode::FullBaseline, _) => {
            pool.clear_rows(dataset)?;
            pool.insert_rows_batch(*dataset, decoded, projected_fields)?;
        }
        (SyncMode::Incremental, None) => {
            pool.remove_dates(dataset, &pulled_dates)?;
            pool.insert_rows_batch(*dataset, decoded, None)?;
        }
    }
    // Pinned order step 2: publish through the existing `Archive::append`
    // verb. The gateway batch's raw_version carries DatasetHandle(0) (the
    // gate is dataset-agnostic); refit it with the real dataset, same as
    // the stitch derived channel does.
    let append_res = if matches!((&mode, projected_fields), (SyncMode::Incremental, Some(_))) {
        archive.append_projected_ref(*dataset, received_at, batch)
    } else {
        let publish = CleanBatch {
            raw_version: DataVersion::new(*dataset, "", received_at),
            rows: batch.rows.clone(),
            marks: batch.marks.clone(),
            verdict: batch.verdict,
        };
        archive.append(publish)
    };
    match append_res {
        Ok(version) => Ok(version),
        Err(e) => {
            // Rollback: restore exactly the rows this load could mutate — no
            // "version published but Pool empty", no half-loaded state either.
            match mode {
                SyncMode::FullBaseline => {
                    let _ = pool.clear_rows(dataset);
                }
                SyncMode::Incremental => {
                    let _ = pool.remove_dates(dataset, &pulled_dates);
                }
            }
            for (date, instrument, fields, missing) in prior {
                let _ = pool.insert_row(*dataset, date, instrument, fields, missing);
            }
            Err(e)
        }
    }
}

/// cr-064: ingest supply-scope row filter — byte-exact membership in the
/// declared symbol set (the retired single-binding filter generalized to
/// the supply set). A non-empty source window filtering to zero rows is an
/// explicit Err (no empty version, no cursor advance) — same discipline as
/// the cr-057beta single-binding filter.
fn filter_rows_by_supply(raw: RawBatch, supply: &HashSet<String>) -> Result<RawBatch, DataError> {
    let was_nonempty = match &raw.rows {
        RawRows::Text(rows) => !rows.is_empty(),
        RawRows::Typed(rows) => !rows.is_empty(),
    };
    let rows = match raw.rows {
        RawRows::Text(rows) => RawRows::Text(
            rows.into_iter()
                .filter(|r| {
                    r.fields
                        .iter()
                        .find(|(f, _)| f.as_str() == "symbol")
                        .is_some_and(|(_, code)| supply.contains(code))
                })
                .collect(),
        ),
        RawRows::Typed(rows) => RawRows::Typed(
            rows.into_iter()
                .filter(|r| {
                    r.values
                        .iter()
                        .find(|(f, _)| f.as_str() == "symbol")
                        .is_some_and(|(_, v)| match v {
                            TypedValue::Text(code) => supply.contains(code),
                            _ => false,
                        })
                })
                .collect(),
        ),
    };
    let empty = match &rows {
        RawRows::Text(rows) => rows.is_empty(),
        RawRows::Typed(rows) => rows.is_empty(),
    };
    if was_nonempty && empty {
        return Err(DataError::Internal {
            reason: "source window non-empty but the declared supply matched zero rows".to_string(),
        });
    }
    Ok(RawBatch {
        source: raw.source,
        rows,
        received_at: raw.received_at,
        encoding_applied: raw.encoding_applied,
    })
}
