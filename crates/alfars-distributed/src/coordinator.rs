//! Headless coordinator entry over the same authority implementation as Python.

use std::path::Path;
#[cfg(target_os = "linux")]
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(target_os = "linux")]
use std::sync::{Arc, Mutex};

#[cfg(not(target_os = "linux"))]
use super::DistributedResearchErrorCode;
#[cfg(target_os = "linux")]
use super::{from_distributed_config, load_distributed_research_config};
#[cfg(target_os = "linux")]
use alfars_audit::{AuditEngine, SignerHandle};
#[cfg(target_os = "linux")]
use alfars_core::ids::StorageHandle;
#[cfg(target_os = "linux")]
use alfars_core::time::{Clock, SystemClock};
use alfars_lab::LabError;
#[cfg(target_os = "linux")]
use alfars_lab::legacy::factor_warehouse::load_factor_warehouse_config;

#[cfg(target_os = "linux")]
fn config_error(detail: impl Into<String>) -> LabError {
    LabError::DistributedResearch {
        code: super::DistributedResearchErrorCode::InvalidRequest,
        detail: detail.into(),
    }
}

#[cfg(not(target_os = "linux"))]
pub fn run_research_coordinator(config_path: &Path) -> Result<(), LabError> {
    let _ = config_path;
    Err(LabError::DistributedResearch {
        code: DistributedResearchErrorCode::UnsupportedCapability,
        detail: "research coordinator authority requires Linux".into(),
    })
}

#[cfg(target_os = "linux")]
pub fn run_research_coordinator(config_path: &Path) -> Result<(), LabError> {
    let launch = load_distributed_research_config(config_path)?.ok_or_else(|| {
        config_error("alfars-coordinator requires a [distributed_research] table")
    })?;
    let data_env = alfars_data::from_config(config_path)
        .map_err(|error| config_error(format!("coordinator Data startup failed: {error:?}")))?;
    let (factor_warehouse, profile) =
        load_factor_warehouse_config(config_path)?.ok_or_else(|| {
            config_error("alfars-coordinator requires [factor_warehouse] and its profile")
        })?;
    let clock: Box<dyn Clock> = Box::new(SystemClock::new());
    let audit = AuditEngine::new(clock.as_ref(), SignerHandle::new(), StorageHandle::new(0));
    let (mut lab, mut coordinator) =
        from_distributed_config(clock, launch, data_env, factor_warehouse, profile, audit)?;
    coordinator.start_research_coordinator(&mut lab)?;
    let listener = coordinator.research_listener_clone()?;
    let lab = Arc::new(Mutex::new(lab));
    let distributed = Arc::new(Mutex::new(Some(coordinator)));
    let stop = Arc::new(AtomicBool::new(false));
    let server_lab = Arc::clone(&lab);
    let server_distributed = Arc::clone(&distributed);
    let server_stop = Arc::clone(&stop);
    let server = std::thread::spawn(move || {
        super::serve_research_listener(server_lab, server_distributed, listener, server_stop)
    });
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|error| config_error(format!("coordinator signal runtime failed: {error}")))?;
    #[cfg(unix)]
    runtime.block_on(async {
        let mut terminate =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
                .map_err(|error| config_error(format!("SIGTERM registration failed: {error}")))?;
        tokio::select! {
            result = tokio::signal::ctrl_c() => result
                .map_err(|error| config_error(format!("SIGINT wait failed: {error}"))),
            _ = terminate.recv() => Ok(()),
        }
    })?;
    #[cfg(not(unix))]
    runtime
        .block_on(tokio::signal::ctrl_c())
        .map_err(|error| config_error(format!("console close wait failed: {error}")))?;
    stop.store(true, Ordering::Release);
    server
        .join()
        .map_err(|_| config_error("coordinator listener thread panicked"))??;
    Ok(())
}

#[cfg(all(test, not(target_os = "linux")))]
mod tests {
    use super::*;

    #[test]
    fn distributed_mining_windows_coordinator_unsupported_before_config_access() {
        let root = tempfile::tempdir().unwrap();
        let config_path = root.path().join("missing-coordinator.toml");
        let error = run_research_coordinator(&config_path).unwrap_err();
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
