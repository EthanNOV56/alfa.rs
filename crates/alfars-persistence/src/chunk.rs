//! L2 chunked storage (persistence-surface §1.3; algo A-06).

use alfars_core::temporal::{Frequency, Timestamp};
use std::sync::{Arc, Mutex};

use super::error::PersistenceError;
use super::keys::ContentKey;
use super::{PersistenceStore, StoreState};

#[derive(Debug, Clone, PartialEq)]
pub struct ChunkMeta {
    pub start: i64,
    pub end: i64,
    pub file: String,
    pub rows: usize,
    pub bytes: u64,
    pub created_at: Timestamp,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Manifest {
    pub schema: String,
    pub layer: String,
    pub key: ContentKey,
    pub output_freq: Frequency,
    pub ts_encoding: String,
    /// Chunk metadata directory (spec §1.3); populated by the storage owner.
    pub chunks: Vec<ChunkMeta>,
}

pub struct ChunkStore {
    state: Arc<Mutex<StoreState>>,
}

impl ChunkStore {
    pub fn new(store: &PersistenceStore) -> Self {
        Self {
            state: Arc::clone(&store.state),
        }
    }

    /// Store one chunk: axis positions are ordinal (start = previous end),
    /// end = start + 1; the manifest is recorded alongside (algo A-06).
    pub fn store(
        &self,
        key: &ContentKey,
        manifest: &Manifest,
        chunk: &[u8],
    ) -> Result<ChunkMeta, PersistenceError> {
        let mut st = super::lock_store_state(&self.state)?;
        let key_s = key.as_str().to_string();
        let start = *st.chunk_axis.get(&key_s).unwrap_or(&0);
        let id = st.next_chunk_id;
        st.next_chunk_id += 1;
        let meta = ChunkMeta {
            start,
            end: start + 1,
            file: format!("{}.chunk.{id}", key.as_str()),
            rows: 1,
            bytes: chunk.len() as u64,
            created_at: Timestamp(1),
        };
        st.chunks
            .entry(key_s.clone())
            .or_default()
            .push((meta.clone(), chunk.to_vec()));
        st.chunk_axis.insert(key_s.clone(), meta.end);
        st.manifests.insert(key_s, manifest.clone());
        Ok(meta)
    }

    /// Load chunk metadata intersecting `range`, ordered by start ascending
    /// (algo A-06: start ascending, end continuous, no overlap).
    pub fn load(
        &self,
        key: &ContentKey,
        range: (i64, i64),
    ) -> Result<Vec<ChunkMeta>, PersistenceError> {
        let st = super::lock_store_state(&self.state)?;
        let mut metas: Vec<ChunkMeta> = st
            .chunks
            .get(key.as_str())
            .map(|chunks| {
                chunks
                    .iter()
                    .filter(|(m, _)| m.end > range.0 && m.start < range.1)
                    .map(|(m, _)| m.clone())
                    .collect()
            })
            .unwrap_or_default();
        metas.sort_by_key(|m| m.start);
        Ok(metas)
    }

    /// Coverage gaps of `request` against existing spans (algo A-07,
    /// cr-l4-020): overlapping and adjacent spans merge first, then the
    /// uncovered sub-intervals of the closed request interval are returned
    /// sorted and disjoint. Granularity-agnostic (caller picks the axis).
    pub fn gaps(&self, request: (i64, i64), existing: &[(i64, i64)]) -> Vec<(i64, i64)> {
        gap_spans(request, existing)
    }

    /// Missing calendar years in year space for a key's chunk coverage.
    /// The chunk axis is interpreted as year ordinals (declared mapping);
    /// returns the uncovered years ascending.
    pub fn missing_years(&self, key: &ContentKey, start_year: i64, end_year: i64) -> Vec<i64> {
        let st = super::lock_store_state_recover(&self.state);
        // Chunk meta uses a half-open axis [start, end); gap_spans works on
        // closed intervals, so the coverage maps to [start, end-1].
        let spans: Vec<(i64, i64)> = st
            .chunks
            .get(key.as_str())
            .map(|chunks| {
                chunks
                    .iter()
                    .map(|(m, _)| (m.start, m.end.saturating_sub(1)))
                    .collect()
            })
            .unwrap_or_default();
        gap_spans((start_year, end_year), &spans)
            .into_iter()
            .flat_map(|(a, b)| (a..=b).collect::<Vec<i64>>())
            .collect()
    }

    /// Internal byte read used by loaders/tests; not part of the pub surface.
    #[allow(dead_code)] // DEBT-040: persistence contract surface pending wiring (B5)
    pub fn read(&self, key: &ContentKey, meta: &ChunkMeta) -> Result<Vec<u8>, PersistenceError> {
        let st = super::lock_store_state(&self.state)?;
        st.chunks
            .get(key.as_str())
            .and_then(|chunks| {
                chunks
                    .iter()
                    .find(|(m, _)| m.file == meta.file)
                    .map(|(_, b)| b.clone())
            })
            .ok_or(PersistenceError::NotFound)
    }
}

/// Closed-interval gap computation: subtract the merged existing spans
/// from the request interval. Adjacent spans (`a.end + 1 == b.start`) merge.
fn gap_spans(request: (i64, i64), existing: &[(i64, i64)]) -> Vec<(i64, i64)> {
    let (req_start, req_end) = request;
    if req_start > req_end {
        return Vec::new();
    }
    let mut spans: Vec<(i64, i64)> = existing
        .iter()
        .map(|&(s, e)| (s.min(e), s.max(e)))
        .collect();
    spans.sort_unstable();
    let mut merged: Vec<(i64, i64)> = Vec::new();
    for (s, e) in spans {
        if let Some(last) = merged.last_mut()
            && s <= last.1.saturating_add(1)
        {
            last.1 = last.1.max(e);
            continue;
        }
        merged.push((s, e));
    }
    let mut out = Vec::new();
    let mut cur = req_start;
    for (s, e) in merged {
        if e < cur {
            continue;
        }
        if s > req_end {
            break;
        }
        if s > cur {
            out.push((cur, s - 1));
        }
        cur = cur.max(e.saturating_add(1));
        if cur > req_end {
            break;
        }
    }
    if cur <= req_end {
        out.push((cur, req_end));
    }
    out
}

#[cfg(test)]
mod lane4_tests {
    use super::*;
    use alfars_core::ids::StorageHandle;

    fn store() -> PersistenceStore {
        PersistenceStore::new(StorageHandle(1), "v1".into())
    }

    fn key() -> ContentKey {
        super::super::keys::ContentKey::derive(&super::super::keys::KeySpec::new(
            "chunk",
            vec!["panel".into()],
            "v1",
        ))
        .unwrap()
    }

    fn manifest(k: &ContentKey) -> Manifest {
        Manifest {
            schema: "v1".into(),
            layer: "chunk".into(),
            key: k.clone(),
            output_freq: Frequency::D1,
            ts_encoding: "ordinal".into(),
            chunks: Vec::new(),
        }
    }

    #[test]
    fn persistence_slice_equals_whole() {
        let s = store();
        let cs = ChunkStore::new(&s);
        let k = key();
        let m = manifest(&k);
        let _a = cs.store(&k, &m, b"aaaa").unwrap();
        let _b = cs.store(&k, &m, b"bbbb").unwrap();
        let whole = cs.load(&k, (0, 2)).unwrap();
        assert_eq!(whole.len(), 2);
        assert_eq!(whole[0].start, 0);
        assert_eq!(whole[1].start, 1);
        let joined: Vec<u8> = whole
            .iter()
            .flat_map(|meta| cs.read(&k, meta).unwrap())
            .collect();
        assert_eq!(joined, b"aaaabbbb");
        // Partial range returns only intersecting chunks, still byte-joined.
        let tail = cs.load(&k, (1, 2)).unwrap();
        assert_eq!(tail.len(), 1);
        assert_eq!(cs.read(&k, &tail[0]).unwrap(), b"bbbb");
        // Empty range.
        assert!(cs.load(&k, (9, 10)).unwrap().is_empty());
    }

    #[test]
    fn persistence_gaps_interval_algebra() {
        let cs = ChunkStore::new(&store());
        // Full coverage -> no gaps.
        assert_eq!(cs.gaps((0, 10), &[(0, 10)]), Vec::<(i64, i64)>::new());
        // Partial coverage -> one gap.
        assert_eq!(cs.gaps((0, 10), &[(0, 4)]), vec![(5, 10)]);
        // Adjacent spans merge.
        assert_eq!(cs.gaps((0, 10), &[(0, 3), (4, 7)]), vec![(8, 10)]);
        // Overlapping spans merge.
        assert_eq!(cs.gaps((0, 10), &[(0, 5), (3, 8)]), vec![(9, 10)]);
        // Request outside coverage -> full gap.
        assert_eq!(cs.gaps((20, 25), &[(0, 10)]), vec![(20, 25)]);
        // Inverted request -> empty.
        assert_eq!(cs.gaps((10, 0), &[(0, 10)]), Vec::<(i64, i64)>::new());
    }

    #[test]
    fn persistence_missing_years() {
        let s = store();
        let cs = ChunkStore::new(&s);
        let k = key();
        let m = manifest(&k);
        cs.store(&k, &m, b"y2020").unwrap(); // chunk 0: start 0..1
        cs.store(&k, &m, b"y2022").unwrap(); // chunk 1: start 1..2
        // Year-space mapping: chunk ordinals are year ordinals (declared).
        let missing = cs.missing_years(&k, 0, 3);
        assert_eq!(missing, vec![2, 3], "years 2 and 3 are not covered");
        let covered = cs.missing_years(&k, 0, 1);
        assert_eq!(covered, Vec::<i64>::new());
    }
}
