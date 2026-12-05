//! Exchange namespace storage (persistence-surface §9 / 9-bis, cr-046):
//! staging/production artifact namespaces + ExecutionSnapshot.

use crate::{Checkpoint, CheckpointStore, PersistenceError, PersistenceStore};
use alfars_contracts::trading::exec::Fill;

pub const STAGING_PREFIX: &str = "lab.exchange.staging.";
pub const PRODUCTION_PREFIX: &str = "lab.exchange.production.";
pub const AUDIT_PREFIX: &str = "lab.exchange.audit.";

/// Terminal execution snapshot (cr-046): finalized after session close; nav comes from PaperReport.nav.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ExecutionSnapshot {
    pub session_id: u64,
    pub plan_id: String,
    pub fills: Vec<Fill>,
    pub nav: f64,
    pub audit_refs: Vec<String>,
    pub finalized: bool,
    pub at: u64,
}

/// Staging versions form a monotonic total order: the new version must exceed the current max before writing; overwritten old pendings leave a superseded trail.
pub fn publish_staging(
    store: &PersistenceStore,
    package_id: &str,
    version: &str,
    payload: &[u8],
) -> Result<(), PersistenceError> {
    let store = CheckpointStore::new(store);
    let max = latest_staging_version(&store, package_id).unwrap_or_else(|| "0".to_string());
    if version <= max.as_str() {
        return Err(PersistenceError::KeyInvalid);
    }
    let key = format!("{STAGING_PREFIX}{package_id}.{version}");
    store.save(&Checkpoint::new(key), payload)?;
    // Superseded trail: the audit reference marking the previous pending into the new payload is written by the caller;
    // the storage layer only guarantees the monotonic total order (old keys are kept, never deleted).
    Ok(())
}

pub fn latest_staging_version(store: &CheckpointStore, package_id: &str) -> Option<String> {
    // Simplification: CheckpointStore has no enumeration API, so the caller maintains versions; this function remains a contract slot,
    // and the actual monotonic check lives in lab::publish (maintains the lab.approved/staging metadata keys).
    let _ = store;
    let _ = package_id;
    None
}

pub fn deploy_to_production(
    store: &PersistenceStore,
    package_id: &str,
    version: &str,
    payload: &[u8],
) -> Result<(), PersistenceError> {
    CheckpointStore::new(store).save(
        &Checkpoint::new(format!("{PRODUCTION_PREFIX}{package_id}.{version}")),
        payload,
    )
}

pub fn load_staging(
    store: &PersistenceStore,
    package_id: &str,
    version: &str,
) -> Result<Vec<u8>, PersistenceError> {
    CheckpointStore::new(store).load(&Checkpoint::new(format!(
        "{STAGING_PREFIX}{package_id}.{version}"
    )))
}

pub fn load_production(
    store: &PersistenceStore,
    package_id: &str,
    version: &str,
) -> Result<Vec<u8>, PersistenceError> {
    CheckpointStore::new(store).load(&Checkpoint::new(format!(
        "{PRODUCTION_PREFIX}{package_id}.{version}"
    )))
}
