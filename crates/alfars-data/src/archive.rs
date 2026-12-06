use super::canonical::{convert_text_unit, convert_typed_unit};
use super::feed::event_timestamp;
use super::store::Store;
use super::types::*;
use alfars_core::time::{DateRange, Timestamp, VisibilityCtx};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::sync::{PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard};

fn read_infallible<T>(lock: &RwLock<T>) -> RwLockReadGuard<'_, T> {
    lock.read().unwrap_or_else(PoisonError::into_inner) // prod-check: allow-poison-recover
}

fn write_infallible<T>(lock: &RwLock<T>) -> RwLockWriteGuard<'_, T> {
    lock.write().unwrap_or_else(PoisonError::into_inner) // prod-check: allow-poison-recover
}

/// cr-057alpha §B: derived-materialization declaration. `inputs` carries
/// the multi-member version combination (CleanBatch.raw_version's single
/// value cannot hold it); `fingerprint` is the declarative fingerprint of
/// §1.8 — `hash(rule_version + member fingerprints in order)`, NOT a
/// content hash (a rule_version change with unchanged content must still
/// mint a new version, review-1 F-2).
#[derive(Debug, Clone, PartialEq)]
pub struct DerivationDecl {
    pub rule_version: String,
    pub inputs: Vec<DataVersion>,
    pub fingerprint: String,
}

pub struct Archive {
    store: Store,
    versions: RwLock<HashMap<DatasetHandle, Vec<DataVersion>>>,
    lineages: RwLock<HashMap<String, Lineage>>,
    /// Versions appended solely by additive projected-column materialization
    /// (`SyncMode::Incremental` with `projected_fields = Some(_)`), which add
    /// previously unmaterialized columns without overwriting existing columns.
    projected_merges: RwLock<HashSet<(DatasetHandle, String)>>,
}

impl Archive {
    pub fn new(store: &Store) -> Self {
        Self {
            store: store.clone(),
            versions: RwLock::new(HashMap::new()),
            lineages: RwLock::new(HashMap::new()),
            projected_merges: RwLock::new(HashSet::new()),
        }
    }

    fn write_versions(
        &self,
    ) -> Result<RwLockWriteGuard<'_, HashMap<DatasetHandle, Vec<DataVersion>>>, DataError> {
        self.versions.write().map_err(|_| DataError::Internal {
            reason: "archive versions lock poisoned".to_string(),
        })
    }

    fn write_lineages(&self) -> Result<RwLockWriteGuard<'_, HashMap<String, Lineage>>, DataError> {
        self.lineages.write().map_err(|_| DataError::Internal {
            reason: "archive lineages lock poisoned".to_string(),
        })
    }

    fn write_projected_merges(
        &self,
    ) -> Result<RwLockWriteGuard<'_, HashSet<(DatasetHandle, String)>>, DataError> {
        self.projected_merges
            .write()
            .map_err(|_| DataError::Internal {
                reason: "archive projected_merges lock poisoned".to_string(),
            })
    }
}

// ---------------------------------------------------------------------------
// §3.7 Archive
// ---------------------------------------------------------------------------

impl Archive {
    pub fn append(&self, batch: CleanBatch) -> Result<DataVersion, DataError> {
        let fingerprint = if self.store.fingerprint_enabled() {
            let mut parts = clean_rows_to_strings(&batch.rows);
            parts.sort();
            let mut hasher = Sha256::new();
            for part in &parts {
                update_clean_row_fingerprint(&mut hasher, part);
            }
            finish_clean_row_fingerprint(hasher)
        } else {
            "placeholder".to_string()
        };
        let created_at = batch
            .marks
            .first()
            .map(|m| m.at)
            .unwrap_or(Timestamp::from_micros(0));
        let dataset = batch.raw_version.dataset;
        let version = DataVersion {
            dataset,
            schema: batch.raw_version.schema.clone(),
            fingerprint,
            created_at,
            supersedes: None,
        };
        let mut versions = self.write_versions()?;
        let mut lineages = self.write_lineages()?;
        let chain = versions.entry(dataset).or_default();
        let prev = chain.last().cloned();
        let mut v = version.clone();
        if let Some(p) = prev {
            v.supersedes = Some(Box::new(p));
        }
        // Atomicity (T-2): the fallible store write precedes the in-memory
        // index mutation — a failed append leaves no half-published state.
        // The archive has no batch read face (review-2 F-9), so retaining the
        // whole Debug rendering here was pure memory: it grew with the sync
        // window and was never read. Keep the key/atomicity contract with a
        // compact fingerprint marker instead.
        let key = format!("archive:{dataset:?}:{}", v.fingerprint);
        self.store.put(&key, v.fingerprint.as_bytes().to_vec())?;
        chain.push(v.clone());
        lineages.insert(
            format!("{dataset:?}:{}", v.fingerprint),
            Lineage {
                steps: vec![LineageStep {
                    stage: "gateway-append".to_string(),
                    input: None,
                    output: v.clone(),
                }],
            },
        );
        Ok(v)
    }

    /// Publish an additive projected-column merge (`merge_projected_rows`) so
    /// downstream research preview checks can distinguish benign column
    /// expansion within the same session from row-mutating reloads.
    pub fn append_projected(&self, batch: CleanBatch) -> Result<DataVersion, DataError> {
        self.append_projected_ref(
            batch.raw_version.dataset,
            batch
                .marks
                .first()
                .map(|m| m.at)
                .unwrap_or(Timestamp::from_micros(0)),
            &batch,
        )
    }

    /// Zero-clone fast path for additive projected-column merges: computes an
    /// order-independent 128-bit non-cryptographic content fingerprint directly
    /// over `&CleanBatch` in a single allocation-free pass (no `CleanBatch`
    /// clone, no `Debug` float formatting, no per-row SHA-256).
    pub fn append_projected_ref(
        &self,
        dataset: DatasetHandle,
        received_at: Timestamp,
        batch: &CleanBatch,
    ) -> Result<DataVersion, DataError> {
        let fingerprint = if self.store.fingerprint_enabled() {
            fast_clean_rows_fingerprint(&batch.rows)
        } else {
            "placeholder".to_string()
        };
        let created_at = batch.marks.first().map(|m| m.at).unwrap_or(received_at);
        let version = DataVersion {
            dataset,
            schema: batch.raw_version.schema.clone(),
            fingerprint,
            created_at,
            supersedes: None,
        };
        let mut versions = self.write_versions()?;
        let mut lineages = self.write_lineages()?;
        let mut projected_merges = self.write_projected_merges()?;
        let chain = versions.entry(dataset).or_default();
        let prev = chain.last().cloned();
        let mut v = version;
        if let Some(p) = prev {
            v.supersedes = Some(Box::new(p));
        }
        let key = format!("archive:{dataset:?}:{}", v.fingerprint);
        self.store.put(&key, v.fingerprint.as_bytes().to_vec())?;
        chain.push(v.clone());
        lineages.insert(
            format!("{dataset:?}:{}", v.fingerprint),
            Lineage {
                steps: vec![LineageStep {
                    stage: "gateway-append".to_string(),
                    input: None,
                    output: v.clone(),
                }],
            },
        );
        projected_merges.insert((v.dataset, v.fingerprint.clone()));
        Ok(v)
    }

    /// Direct columnar version publication for `1d_panel` Parquet fast path:
    /// computes a single-pass, zero-allocation 128-bit fingerprint directly
    /// over contiguous columnar slices without materializing `CleanBatch`.
    pub fn append_projected_columnar(
        &self,
        dataset: DatasetHandle,
        batch: &ColumnarBatch,
        is_projected: bool,
    ) -> Result<DataVersion, DataError> {
        let fingerprint = if self.store.fingerprint_enabled() {
            fast_columnar_batch_fingerprint(batch)
        } else {
            "placeholder".to_string()
        };
        let version = DataVersion {
            dataset,
            schema: SchemaVersion { major: 1, minor: 0 },
            fingerprint,
            created_at: batch.received_at,
            supersedes: None,
        };
        let mut versions = self.write_versions()?;
        let mut lineages = self.write_lineages()?;
        let mut projected_merges = if is_projected {
            Some(self.write_projected_merges()?)
        } else {
            None
        };
        let chain = versions.entry(dataset).or_default();
        let prev = chain.last().cloned();
        let mut v = version;
        if let Some(p) = prev {
            v.supersedes = Some(Box::new(p));
        }
        let key = format!("archive:{dataset:?}:{}", v.fingerprint);
        self.store.put(&key, v.fingerprint.as_bytes().to_vec())?;
        chain.push(v.clone());
        lineages.insert(
            format!("{dataset:?}:{}", v.fingerprint),
            Lineage {
                steps: vec![LineageStep {
                    stage: "gateway-append".to_string(),
                    input: None,
                    output: v.clone(),
                }],
            },
        );
        if let Some(projected_merges) = projected_merges.as_mut() {
            projected_merges.insert((v.dataset, v.fingerprint.clone()));
        }
        Ok(v)
    }

    /// True iff `fp_a` and `fp_b` both belong to the dataset's in-session
    /// version chain and every intermediate transition between them is a pure
    /// additive projected-column merge (`append_projected`).
    pub fn versions_compatible_under_projection(
        &self,
        dataset: DatasetHandle,
        fp_a: &str,
        fp_b: &str,
    ) -> bool {
        if fp_a == fp_b {
            return true;
        }
        let Ok(versions) = self.versions.read() else {
            return false;
        };
        let Some(chain) = versions.get(&dataset) else {
            return false;
        };
        let Some(idx_a) = chain.iter().rposition(|v| v.fingerprint == fp_a) else {
            return false;
        };
        let Some(idx_b) = chain.iter().rposition(|v| v.fingerprint == fp_b) else {
            return false;
        };
        let (lo, hi) = if idx_a < idx_b {
            (idx_a, idx_b)
        } else {
            (idx_b, idx_a)
        };
        let Ok(projected) = self.projected_merges.read() else {
            return false;
        };
        chain[(lo + 1)..=hi]
            .iter()
            .all(|v| projected.contains(&(dataset, v.fingerprint.clone())))
    }

    /// cr-057alpha §B: derived-materialization channel — the ONLY write
    /// path besides `append`, and it accepts composite stitch batches ONLY
    /// (ordinary batches still go through `append`; the :79 write-path
    /// whitelist gains this one derived channel, never a disguised ordinary
    /// CleanBatch). Publishes a derived version: fingerprint = the
    /// declarative `decl.fingerprint` (no content hash); `Lineage` gets one
    /// `stage="stitch"` step per member version; the stored batch is forced
    /// to `verdict = Pass` (member batches all passed the gate, N-8) and
    /// its `raw_version` is refilled with the composite's own previous
    /// version (the supersedes chain). Empty inputs = Err.
    pub fn append_derived(
        &self,
        batch: CleanBatch,
        decl: DerivationDecl,
    ) -> Result<DataVersion, DataError> {
        if decl.inputs.is_empty() {
            return Err(DataError::Internal {
                reason: "derivation requires at least one input version".to_string(),
            });
        }
        let dataset = batch.raw_version.dataset;
        let created_at = batch
            .marks
            .first()
            .map(|m| m.at)
            .unwrap_or(Timestamp::from_micros(0));
        let mut versions = self.write_versions()?;
        let mut lineages = self.write_lineages()?;
        let chain = versions.entry(dataset).or_default();
        let prev = chain.last().cloned();
        let version = DataVersion {
            dataset,
            schema: batch.raw_version.schema.clone(),
            fingerprint: decl.fingerprint,
            created_at,
            supersedes: prev.clone().map(Box::new),
        };
        // Atomicity (T-2): the fallible store write precedes the in-memory
        // version/lineage mutation — a failed derived append publishes
        // nothing, so stitch's Pool rollback pairs with an untouched
        // version chain. Like `append`, the archive has no batch read face:
        // retain only the compact fingerprint marker, never a whole-batch
        // Debug rendering.
        let key = format!("archive:{dataset:?}:{}", version.fingerprint);
        self.store
            .put(&key, version.fingerprint.as_bytes().to_vec())?;
        chain.push(version.clone());
        let steps = decl
            .inputs
            .iter()
            .map(|input| LineageStep {
                stage: "stitch".to_string(),
                input: Some(input.clone()),
                output: version.clone(),
            })
            .collect();
        lineages.insert(
            format!("{dataset:?}:{}", version.fingerprint),
            Lineage { steps },
        );
        Ok(version)
    }

    /// cr-050: event-face archive — serialize FeedEvent records (serde,
    /// format versioned with the DataVersion chain) + version/lineage.
    /// Write side fixes the event order once (non-decreasing `at` asserted
    /// here, out of order = DataError); read side never re-sorts.
    pub fn append_events(
        &self,
        dataset: &DatasetHandle,
        events: Vec<FeedEvent>,
        source: SourceId,
    ) -> Result<DataVersion, DataError> {
        let mut prev_at: Option<u64> = None;
        for event in &events {
            let at = event_timestamp(event).micros();
            if let Some(p) = prev_at
                && at < p
            {
                return Err(DataError::Storage {
                    stage: "append_events-order".to_string(),
                    reason: "events out of order at write (source violates order contract)"
                        .to_string(),
                });
            }
            prev_at = Some(at);
        }
        let payload = serde_json::to_vec(&events).map_err(|e| DataError::Storage {
            stage: "append_events-serialize".to_string(),
            reason: e.to_string(),
        })?;
        let mut versions = self.write_versions()?;
        let mut lineages = self.write_lineages()?;
        let chain = versions.entry(*dataset).or_default();
        let prev = chain.last().cloned();
        let idx = chain.len();
        let version = DataVersion {
            dataset: *dataset,
            schema: SchemaVersion { major: 1, minor: 0 },
            fingerprint: format!("events-{idx}"),
            created_at: events
                .first()
                .map(event_timestamp)
                .unwrap_or(Timestamp::from_micros(0)),
            supersedes: prev.map(Box::new),
        };
        // Atomicity (T-2): the fallible store write precedes the in-memory
        // index mutation, same as append/append_derived.
        let key = format!("archive:{dataset:?}:events:{idx}");
        self.store.put(&key, payload)?;
        chain.push(version.clone());
        lineages.insert(
            format!("{dataset:?}:{}", version.fingerprint),
            Lineage {
                steps: vec![LineageStep {
                    stage: "gateway-append-events".to_string(),
                    input: None,
                    output: version.clone(),
                }],
            },
        );
        let _ = source;
        Ok(version)
    }

    /// cr-050: does this dataset have an event-face archive? (replay uses
    /// this to decide between the storage branch and the memory fallback.)
    pub fn has_event_archive(&self, dataset: &DatasetHandle) -> bool {
        let prefix = format!("archive:{dataset:?}:events:");
        !self.store.keys_with_prefix(&prefix).is_empty()
    }

    /// cr-050: stream archived events for (dataset, window) — read ALL event
    /// blobs of the dataset's version chain in append order, deserialize,
    /// push one-by-one (lazy, no second collect), keep archive order +
    /// non-decreasing `at` check (out of order = DataError), window filter
    /// (no events outside window). cr-055: the visibility ctx filters
    /// mechanically (`at` beyond the ctx's upper bound never streams).
    pub fn event_stream(
        &self,
        ctx: &VisibilityCtx,
        dataset: &DatasetHandle,
        window: DateRange,
    ) -> Result<FeedStream, DataError> {
        let prefix = format!("archive:{dataset:?}:events:");
        let mut keys = self.store.keys_with_prefix(&prefix);
        // Append index is the key suffix; sort numerically (lexicographic
        // order breaks at idx >= 10).
        keys.sort_by_key(|k| {
            k.rsplit(':')
                .next()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(0)
        });
        let stream = FeedStream::new();
        let mut prev_at: Option<u64> = None;
        for key in &keys {
            let payload = self.store.get(key).ok_or_else(|| DataError::Storage {
                stage: "event_stream-read".to_string(),
                reason: format!("missing archive blob {key}"),
            })?;
            let events: Vec<FeedEvent> =
                serde_json::from_slice(&payload).map_err(|e| DataError::Storage {
                    stage: "event_stream-deserialize".to_string(),
                    reason: e.to_string(),
                })?;
            for event in events {
                let at = event_timestamp(&event);
                if let Some(p) = prev_at
                    && at.micros() < p
                {
                    return Err(DataError::Storage {
                        stage: "event_stream-order".to_string(),
                        reason: "archive events out of order (corrupt or tampered)".to_string(),
                    });
                }
                prev_at = Some(at.micros());
                if matches!(&event, FeedEvent::Bar { bar, .. } if !bar.closed)
                    && !matches!(ctx, VisibilityCtx::Prod(_))
                {
                    continue;
                }
                let Ok(date) = at.date_in(alfars_core::time::MarketTz::Utc) else {
                    continue;
                };
                if date < window.start() || date > window.end() {
                    continue;
                }
                if !ctx.admits(at) {
                    continue;
                }
                stream.push(event);
            }
        }
        Ok(stream)
    }

    pub fn current_version(&self, dataset: &DatasetHandle) -> DataVersion {
        self.try_current_version(dataset)
            .expect("no version for dataset; prefer Archive::try_current_version") // prod-check: allow-expect
    }

    /// cr-052: non-panicking variant — the single-source version lookup for
    /// I-30 bindings (callers fail-closed on None instead of panicking).
    pub fn try_current_version(&self, dataset: &DatasetHandle) -> Option<DataVersion> {
        self.versions
            .read()
            .ok()?
            .get(dataset)
            .and_then(|chain| chain.last().cloned())
    }

    pub(crate) fn try_lineage(&self, version: &DataVersion) -> Result<Lineage, DataError> {
        let lineages = self.lineages.read().map_err(|_| DataError::Internal {
            reason: "archive lineages lock poisoned".to_string(),
        })?;
        Ok(lineages
            .get(&format!("{:?}:{}", version.dataset, version.fingerprint))
            .cloned()
            .unwrap_or(Lineage { steps: vec![] }))
    }

    pub fn lineage(&self, version: &DataVersion) -> Lineage {
        read_infallible(&self.lineages)
            .get(&format!("{:?}:{}", version.dataset, version.fingerprint))
            .cloned()
            .unwrap_or(Lineage { steps: vec![] })
    }

    /// Conservative retained-bytes accounting for the archive's physical
    /// entries. Regular batch entries are compact fingerprint markers (no
    /// read face); event-face entries carry the real serialized payload.
    pub fn retained_bytes(&self) -> u64 {
        self.store.retained_bytes()
    }

    /// Fail-closed rollback for on-demand materialization: drop every version
    /// (and its compact store entry/lineage) appended for `dataset`. Callers
    /// use this only when the dataset had NO current version before the
    /// attempt, so a cap-rejected materialization leaves the dataset exactly
    /// unmaterialized instead of half-materialized across chunk versions.
    pub fn discard_dataset_versions(&self, dataset: &DatasetHandle) {
        let mut versions = write_infallible(&self.versions);
        let Some(chain) = versions.remove(dataset) else {
            return;
        };
        let mut lineages = write_infallible(&self.lineages);
        for version in chain {
            self.store
                .remove(&format!("archive:{dataset:?}:{}", version.fingerprint));
            lineages.remove(&format!("{dataset:?}:{}", version.fingerprint));
        }
    }
}

/// Execute SourceSchemaMap semantics: source column -> contract field,
/// unknown source column = hard error, declared unit/tz conversion without
/// a configured registry = hard error (no silent wrong data).
pub fn apply_schema_map(
    raw: RawBatch,
    contract: &DataContract,
    schema_map: &SourceSchemaMap,
) -> Result<RawBatch, DataError> {
    let lookup: std::collections::HashMap<&str, &SchemaMapEntry> = schema_map
        .entries
        .iter()
        .map(|e| (e.source_column.as_str(), e))
        .collect();
    let contract_names: std::collections::HashSet<&str> =
        contract.fields.iter().map(|f| f.name.as_str()).collect();
    let map_field = |name: &str| -> Result<(FieldName, Option<(String, String)>), DataError> {
        if let Some(entry) = lookup.get(name) {
            let mut conversion = None;
            if let Some(unit_from) = &entry.unit_from {
                let target_unit = contract
                    .fields
                    .iter()
                    .find(|f| f.name == entry.field)
                    .map(|f| f.unit.as_str())
                    .unwrap_or("");
                super::canonical::unit_scale(unit_from, target_unit)?;
                conversion = Some((unit_from.clone(), target_unit.to_string()));
            }
            if let Some(tz_from) = &entry.tz_from
                && *tz_from != contract.timestamp.zone
            {
                return Err(DataError::Internal {
                    reason: "tz conversion not configured".to_string(),
                });
            }
            return Ok((entry.field.clone(), conversion));
        }
        if contract_names.contains(name) {
            return Ok((FieldName::new(name), None));
        }
        Err(DataError::UnknownReference {
            kind: ReferenceKind::Field,
            key: name.to_string(),
        })
    };
    let rows = match raw.rows {
        RawRows::Text(rows) => RawRows::Text(
            rows.into_iter()
                .map(|r| {
                    let fields = r
                        .fields
                        .into_iter()
                        .map(|(name, value)| {
                            let (field, conversion) = map_field(name.as_str())?;
                            let value = match conversion {
                                Some((unit_from, unit_to)) => {
                                    convert_text_unit(value, &unit_from, &unit_to)?
                                }
                                None => value,
                            };
                            Ok((field, value))
                        })
                        .collect::<Result<Vec<_>, DataError>>()?;
                    Ok(RawRow { fields })
                })
                .collect::<Result<Vec<_>, DataError>>()?,
        ),
        RawRows::Typed(mut rows) => {
            if let Some(first) = rows.first() {
                // Fast cached schema mapping: validate row 0 once and reuse
                // column-index mappings for every row with matching schema.
                let cached_src: Vec<String> = first
                    .values
                    .iter()
                    .map(|(n, _)| n.as_str().to_string())
                    .collect();
                let mut cached_map: Vec<(Option<FieldName>, Option<(String, String)>)> =
                    Vec::with_capacity(cached_src.len());
                let mut identity_all = true;
                for name in &cached_src {
                    let (mapped, conv) = map_field(name.as_str())?;
                    let renamed = if mapped.as_str() == name.as_str() {
                        None
                    } else {
                        identity_all = false;
                        Some(mapped)
                    };
                    if conv.is_some() {
                        identity_all = false;
                    }
                    cached_map.push((renamed, conv));
                }
                for r in &mut rows {
                    let same_schema = r.values.len() == cached_src.len()
                        && r.values
                            .iter()
                            .zip(&cached_src)
                            .all(|((n, _), s)| n.as_str() == s.as_str());
                    if same_schema {
                        if identity_all {
                            continue;
                        }
                        for ((name, value), (renamed, conv)) in r.values.iter_mut().zip(&cached_map)
                        {
                            if let Some(target) = renamed {
                                *name = target.clone();
                            }
                            if let Some((unit_from, unit_to)) = conv {
                                let moved = std::mem::replace(value, TypedValue::Number(0.0));
                                *value = convert_typed_unit(moved, unit_from, unit_to)?;
                            }
                        }
                    } else {
                        for (name, value) in &mut r.values {
                            let (field, conversion) = map_field(name.as_str())?;
                            if field.as_str() != name.as_str() {
                                *name = field;
                            }
                            if let Some((unit_from, unit_to)) = conversion {
                                let moved = std::mem::replace(value, TypedValue::Number(0.0));
                                *value = convert_typed_unit(moved, &unit_from, &unit_to)?;
                            }
                        }
                    }
                }
            }
            RawRows::Typed(rows)
        }
    };
    Ok(RawBatch {
        source: raw.source,
        rows,
        received_at: raw.received_at,
        encoding_applied: raw.encoding_applied,
    })
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn fast_clean_rows_fingerprint(rows: &CleanRows) -> String {
    let mut acc_sum: u64 = 0;
    let mut acc_xor: u64 = 0;
    let mut acc_rot: u64 = 0;
    let count: u64 = match rows {
        CleanRows::Numeric(rs) => {
            // Cache field-name hashes from row 0 for uniform columnar batches.
            let cached_schema: Option<(Vec<String>, Vec<u64>)> = rs.first().map(|first| {
                let names: Vec<String> = first
                    .fields
                    .iter()
                    .map(|(f, _)| f.as_str().to_string())
                    .collect();
                let hashes: Vec<u64> = names.iter().map(|n| fnv1a_64(n.as_bytes())).collect();
                (names, hashes)
            });
            for row in rs {
                let mut h1 = splitmix64(row.instrument.0 ^ (row.fields.len() as u64));
                let mut h2 = splitmix64(row.instrument.0.wrapping_mul(0x517c_c1b7_2722_0a95));
                if let Some((cached_names, cached_hashes)) = &cached_schema
                    && row.fields.len() == cached_names.len()
                    && row
                        .fields
                        .iter()
                        .zip(cached_names)
                        .all(|((f, _), cn)| f.as_str() == cn.as_str())
                {
                    for ((_, v), &fh) in row.fields.iter().zip(cached_hashes) {
                        let bits = if v.is_nan() {
                            f64::NAN.to_bits()
                        } else {
                            v.to_bits()
                        };
                        h1 = splitmix64(h1 ^ fh ^ bits);
                        h2 = h2.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ bits.rotate_left(13) ^ fh;
                    }
                } else {
                    for (f, v) in &row.fields {
                        let fh = fnv1a_64(f.as_str().as_bytes());
                        let bits = if v.is_nan() {
                            f64::NAN.to_bits()
                        } else {
                            v.to_bits()
                        };
                        h1 = splitmix64(h1 ^ fh ^ bits);
                        h2 = h2.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ bits.rotate_left(13) ^ fh;
                    }
                }
                if let Some(m) = &row.missing {
                    let mh = fnv1a_64(format!("{m:?}").as_bytes());
                    h1 = splitmix64(h1 ^ mh);
                    h2 ^= mh.rotate_left(29);
                }
                let r1 = splitmix64(h1);
                let r2 = splitmix64(h2);
                // Order-independent multiset accumulators.
                acc_sum = acc_sum.wrapping_add(r1);
                acc_xor ^= r2;
                acc_rot = acc_rot.wrapping_add(r1.rotate_left(17) ^ r2);
            }
            rs.len() as u64
        }
        CleanRows::Typed(rs) => {
            for row in rs {
                let mh = fnv1a_64(format!("{row:?}").as_bytes());
                let r1 = splitmix64(mh);
                let r2 = splitmix64(mh.rotate_left(31));
                acc_sum = acc_sum.wrapping_add(r1);
                acc_xor ^= r2;
                acc_rot = acc_rot.wrapping_add(r1.rotate_left(17) ^ r2);
            }
            rs.len() as u64
        }
    };
    let hi = splitmix64(acc_sum ^ count.rotate_left(19));
    let lo = splitmix64(acc_xor ^ acc_rot.rotate_left(7) ^ count);
    format!("fast128:{hi:016x}{lo:016x}")
}

fn fast_columnar_batch_fingerprint(batch: &ColumnarBatch) -> String {
    let n = batch.dates.len();
    // Pre-sort columns by canonical field name so column order is deterministic.
    let mut order: Vec<usize> = (0..batch.columns.len()).collect();
    order.sort_by(|&a, &b| batch.columns[a].0.as_str().cmp(batch.columns[b].0.as_str()));
    let col_hashes: Vec<u64> = order
        .iter()
        .map(|&idx| fnv1a_64(batch.columns[idx].0.as_str().as_bytes()))
        .collect();
    // Hash axes + per-column contiguous slices in order-independent row blocks
    // with zero heap allocations and vectorizable inner loops.
    let mut h_axes = splitmix64(n as u64);
    for (&d, &inst) in batch.dates.iter().zip(&batch.instruments) {
        let key = (u64::from(d.days()) << 32) ^ inst.0;
        h_axes = h_axes.wrapping_add(splitmix64(key));
    }
    let mut h_cols1 = splitmix64(h_axes ^ (order.len() as u64));
    let mut h_cols2 = splitmix64(0x517c_c1b7_2722_0a95 ^ (n as u64));
    for (&col_idx, &name_hash) in order.iter().zip(&col_hashes) {
        let vals = &batch.columns[col_idx].1;
        let mut c1 = splitmix64(name_hash ^ (vals.len() as u64));
        let mut c2 = name_hash;
        for ((&d, &inst), &v) in batch.dates.iter().zip(&batch.instruments).zip(vals.iter()) {
            let bits = if v.is_nan() {
                0x7ff8_0000_0000_0000_u64
            } else if v == 0.0 {
                0_u64
            } else {
                v.to_bits()
            };
            let cell = splitmix64((u64::from(d.days()) << 32) ^ inst.0 ^ bits.rotate_left(13));
            c1 = c1.wrapping_add(cell);
            c2 ^= cell.rotate_left(17);
        }
        h_cols1 = splitmix64(h_cols1 ^ c1);
        h_cols2 = splitmix64(h_cols2 ^ c2);
    }
    let hi = splitmix64(h_axes ^ h_cols1);
    let lo = splitmix64(h_cols2 ^ (n as u64).rotate_left(23));
    format!("col128:{hi:016x}{lo:016x}")
}

fn clean_rows_to_strings(rows: &CleanRows) -> Vec<String> {
    match rows {
        CleanRows::Numeric(rs) => rs.iter().map(clean_row_fingerprint_part).collect(),
        CleanRows::Typed(rs) => rs.iter().map(|r| format!("{r:?}")).collect(),
    }
}

/// Exact per-row text owned by the existing Archive content fingerprint.
/// The corpus exporter external-sorts these parts so it can reproduce the
/// ordinary full-batch version without retaining every market row.
pub fn clean_row_fingerprint_part(row: &CleanRow) -> String {
    format!("{row:?}")
}

pub fn update_clean_row_fingerprint(hasher: &mut Sha256, part: &str) {
    hasher.update(part.as_bytes());
    hasher.update(b"\x00");
}

pub fn finish_clean_row_fingerprint(hasher: Sha256) -> String {
    hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}
