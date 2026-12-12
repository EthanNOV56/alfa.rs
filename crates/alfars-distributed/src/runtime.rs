//! Synchronous distributed research coordinator runtime (Depth-4 module, ADR-021;
//! zero `tokio` — OS signal loops live strictly in L4 `alfars-cli`).

use std::path::Path;
use std::sync::Arc;
#[cfg(target_os = "linux")]
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;

#[cfg(target_os = "linux")]
use alfars_audit::{AuditEngine, SignerHandle};
use alfars_contracts::domain_ids::distributed::DistributedResearchErrorCode;
#[cfg(target_os = "linux")]
use alfars_core::ids::StorageHandle;
#[cfg(target_os = "linux")]
use alfars_core::time::{Clock, SystemClock, Timestamp};
#[cfg(target_os = "linux")]
use alfars_lab::FactorResearchProfile;
#[cfg(target_os = "linux")]
use alfars_lab::legacy::factor_warehouse::{LegacyLabWarehouseExt, load_factor_warehouse_config};
#[cfg(target_os = "linux")]
use alfars_lab::legacy::task_graph::LegacyLabDataExt;
use alfars_lab::{AlfarsLab, LabError};

#[cfg(target_os = "linux")]
use crate::config::DistributedResearchLaunchConfig;
use crate::config::load_distributed_research_config;
use crate::coordinator::DistributedResearchCoordinator;
use crate::error::distributed_error;
#[cfg(target_os = "linux")]
use crate::http::CoordinatorServerHandle;

#[cfg(target_os = "linux")]
fn from_distributed_config(
    clock: Box<dyn Clock>,
    mut launch: DistributedResearchLaunchConfig,
    data_env: alfars_data::AssembledDataEnv,
    factor_warehouse: alfars_warehouse::FactorWarehouseConfig,
    profile: FactorResearchProfile,
    audit: AuditEngine,
) -> Result<(AlfarsLab, DistributedResearchCoordinator), LabError> {
    launch.validate()?;
    let opened_at = clock.now();
    let route_1d = data_env
        .routes
        .get("1d")
        .or(data_env.master_source.as_ref())
        .cloned()
        .unwrap_or_else(|| "none".to_string());
    let version = alfars_core::ids::DataVersion {
        dataset: alfars_core::ids::DatasetHandle::new(1),
        schema: alfars_core::ids::SchemaVersion { major: 1, minor: 0 },
        fingerprint: format!("config:{}:{route_1d}", data_env.scope),
        created_at: Timestamp::from_micros(0),
        supersedes: None,
    };
    let profile_name = data_env.scope.clone();
    let persistence = alfars_persistence::PersistenceStore::new(
        StorageHandle::new(1),
        "distributed-authority-local-scheduler-v1".into(),
    );
    let mut lab = AlfarsLab::new(clock, persistence, audit);
    lab.bind_data_pool(alfars_data::DataPool::new(version));
    lab.bind_profile(&profile_name, None);
    lab.bind_tushare_data_env(data_env);
    let warehouse = alfars_warehouse::FactorWarehouseStore::open(&factor_warehouse)
        .map_err(|error| LabError::Internal(format!("factor warehouse open: {error}")))?;
    warehouse
        .initialize()
        .map_err(|error| LabError::Internal(format!("factor warehouse initialize: {error}")))?;
    let coordinator = DistributedResearchCoordinator::open(&launch, opened_at, &warehouse)?;
    let scheduler_store = coordinator.journal_store.clone();
    lab.bind_factor_warehouse_store(warehouse, profile)?;
    lab.set_scheduler_checkpoint_store(Some(scheduler_store));
    Ok((lab, coordinator))
}

/// Loads `config_path` via bounded `O_NOFOLLOW` TOML parsing and opens
/// `(AlfarsLab, DistributedResearchCoordinator)` when `[distributed_research]` is present.
///
/// Returns `Ok(None)` for valid `version = 1` shared configs without a
/// `[distributed_research]` table so callers such as `AlfarsLab.from_config` can fall
/// through to non-distributed lab initialization.
pub fn open_distributed_coordinator_from_toml(
    config_path: &Path,
) -> Result<Option<(AlfarsLab, DistributedResearchCoordinator)>, LabError> {
    let Some(launch) = load_distributed_research_config(config_path)? else {
        return Ok(None);
    };
    #[cfg(not(target_os = "linux"))]
    {
        let _ = launch;
        return Err(distributed_error(
            DistributedResearchErrorCode::UnsupportedCapability,
            "research coordinator authority requires Linux",
        ));
    }
    #[cfg(target_os = "linux")]
    {
        let data_env = alfars_data::from_config(config_path).map_err(|error| {
            distributed_error(
                DistributedResearchErrorCode::InvalidRequest,
                format!("coordinator Data startup failed: {error:?}"),
            )
        })?;
        let (factor_warehouse, profile) =
            load_factor_warehouse_config(config_path)?.ok_or_else(|| {
                distributed_error(
                    DistributedResearchErrorCode::InvalidRequest,
                    "[distributed_research] requires [factor_warehouse] and its profile",
                )
            })?;
        let clock: Box<dyn Clock> = Box::new(SystemClock::new());
        let audit = AuditEngine::new(clock.as_ref(), SignerHandle::new(), StorageHandle::new(0));
        let opened =
            from_distributed_config(clock, launch, data_env, factor_warehouse, profile, audit)?;
        Ok(Some(opened))
    }
}

#[cfg(not(target_os = "linux"))]
pub fn run_research_coordinator_until(
    config_path: &Path,
    stop: Arc<AtomicBool>,
) -> Result<(), LabError> {
    let _ = (config_path, stop);
    Err(distributed_error(
        DistributedResearchErrorCode::UnsupportedCapability,
        "research coordinator authority requires Linux",
    ))
}

/// Opens and serves the Linux single-authority research coordinator synchronously
/// until `stop` transitions to `true` (or a fatal listener error occurs), then
/// joins all active HTTP handler threads and shuts down the coordinator cleanly.
#[cfg(target_os = "linux")]
pub fn run_research_coordinator_until(
    config_path: &Path,
    stop: Arc<AtomicBool>,
) -> Result<(), LabError> {
    let Some((mut lab, mut coordinator)) = open_distributed_coordinator_from_toml(config_path)?
    else {
        return Err(distributed_error(
            DistributedResearchErrorCode::InvalidRequest,
            "alfars-coordinator requires a [distributed_research] table",
        ));
    };
    coordinator.start_research_coordinator(&mut lab)?;
    let listener = coordinator.research_listener_clone()?;
    let lab = Arc::new(Mutex::new(lab));
    let distributed = Arc::new(Mutex::new(Some(coordinator)));
    let handle = match CoordinatorServerHandle::spawn(
        Arc::clone(&lab),
        Arc::clone(&distributed),
        listener,
        stop,
    ) {
        Ok(handle) => handle,
        Err(error) => {
            if let Ok(mut guard) = distributed.lock()
                && let Some(coordinator) = guard.as_mut()
            {
                coordinator.force_close_listener();
            }
            return Err(error);
        }
    };
    let serve_result = handle.wait_until_stopped();
    let mut guard = distributed.lock().map_err(|_| {
        distributed_error(
            DistributedResearchErrorCode::Internal,
            "distributed coordinator mutex poisoned during shutdown",
        )
    })?;
    if let Some(coordinator) = guard.as_mut() {
        if serve_result.is_err() {
            coordinator.force_close_listener();
        } else {
            coordinator.stop_research_coordinator()?;
        }
    }
    serve_result
}

#[cfg(test)]
mod tests {
    #[cfg(not(target_os = "linux"))]
    use super::*;

    #[cfg(not(target_os = "linux"))]
    #[test]
    fn distributed_mining_windows_coordinator_unsupported_before_config_access() {
        let root = tempfile::tempdir().unwrap();
        let config_path = root.path().join("missing-coordinator.toml");
        let error = run_research_coordinator_until(&config_path, Arc::new(AtomicBool::new(false)))
            .unwrap_err();
        match error {
            LabError::DistributedResearch { code, detail } => {
                assert_eq!(code, DistributedResearchErrorCode::UnsupportedCapability);
                assert_eq!(detail, "research coordinator authority requires Linux");
            }
            other => panic!("expected distributed unsupported capability, got {other:?}"),
        }
        assert!(!config_path.exists());
        assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 0);
    }
}
