//! Append-only event log with explicit backpressure and consumer offsets
//! (persistence-surface §1.5; algo A-05).

use std::sync::{Arc, Mutex};

use super::error::PersistenceError;
use super::{PersistenceStore, StoreState};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Offset(pub u64);

impl Offset {
    pub fn new(v: u64) -> Self {
        Self(v)
    }
    pub fn as_u64(&self) -> u64 {
        self.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackpressureMode {
    DropWithMark,
    SlowDown,
    PauseNewInput,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BackpressureDecl {
    pub on_backlog: BackpressureMode,
}

pub struct EventLogStore {
    state: Arc<Mutex<StoreState>>,
}

impl EventLogStore {
    pub fn new(store: &PersistenceStore) -> Self {
        Self {
            state: Arc::clone(&store.state),
        }
    }

    /// Append is atomic; backpressure is declared by the caller and never
    /// silently drops events in this in-memory backend (algo A-05).
    pub fn append(&self, event: &[u8], _policy: &BackpressureDecl) -> Result<(), PersistenceError> {
        let mut st = super::lock_store_state(&self.state)?;
        let offset = Offset::new(st.next_event);
        st.next_event += 1;
        st.events.push((offset, event.to_vec()));
        Ok(())
    }

    /// Read up to `limit` events starting at `offset`. Past-end offsets yield
    /// an empty result rather than an error (algo A-05).
    pub fn read(
        &self,
        offset: &Offset,
        limit: usize,
    ) -> Result<Vec<(Offset, Vec<u8>)>, PersistenceError> {
        let st = super::lock_store_state(&self.state)?;
        let start = offset.as_u64() as usize;
        if start >= st.events.len() {
            return Ok(Vec::new());
        }
        Ok(st.events[start..].iter().take(limit).cloned().collect())
    }
}

#[cfg(test)]
mod lane4_tests {
    use super::*;
    use crate::checkpoint::{CheckpointStore, ConsumerOffset};
    use alfars_core::ids::StorageHandle;
    use alfars_core::temporal::Timestamp;

    fn store() -> PersistenceStore {
        PersistenceStore::new(StorageHandle(1), "v1".into())
    }

    #[test]
    fn event_log_backpressure_explicit() {
        let s = store();
        let log = EventLogStore::new(&s);
        // Policy is a required declared field: no implicit default.
        let policy = BackpressureDecl {
            on_backlog: BackpressureMode::PauseNewInput,
        };
        for i in 0..5u8 {
            log.append(&[i], &policy).unwrap();
        }
        let all = log.read(&Offset::new(0), 10).unwrap();
        assert_eq!(all.len(), 5, "no silent drops");
        let tail = log.read(&Offset::new(3), 10).unwrap();
        assert_eq!(tail.len(), 2);
        let past = log.read(&Offset::new(99), 10).unwrap();
        assert!(past.is_empty());
    }

    #[test]
    fn offset_resume_bitwise() {
        let s = store();
        let log = EventLogStore::new(&s);
        let ck = CheckpointStore::new(&s);
        let policy = BackpressureDecl {
            on_backlog: BackpressureMode::SlowDown,
        };
        for i in 0..10u8 {
            log.append(&[i], &policy).unwrap();
        }
        ck.save_offset(&ConsumerOffset {
            consumer: "reader".into(),
            position: "4".into(),
            updated_at: Timestamp(1),
        })
        .unwrap();
        let off = ck.offset("reader").unwrap().unwrap();
        let pos: u64 = off.position.parse().unwrap();
        let resumed = log.read(&Offset::new(pos), 100).unwrap();
        let from_head = log.read(&Offset::new(0), 100).unwrap();
        assert_eq!(resumed, from_head[4..].to_vec());
    }
}
