#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

fn run_with_signals(config_path: &Path) -> Result<(), String> {
    let stop = Arc::new(AtomicBool::new(false));
    let thread_stop = Arc::clone(&stop);
    let thread_path = config_path.to_path_buf();
    let (done_tx, done_rx) = tokio::sync::oneshot::channel::<()>();
    let coordinator = std::thread::Builder::new()
        .name("alfars-coordinator-main".to_string())
        .spawn(move || {
            let result =
                alfars_distributed::run_research_coordinator_until(&thread_path, thread_stop)
                    .map_err(|error| format!("{error}"));
            let _ = done_tx.send(());
            result
        })
        .map_err(|error| format!("coordinator thread spawn failed: {error}"))?;

    let signal_result: Result<(), String> = (|| {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|error| format!("coordinator signal runtime failed: {error}"))?;
        #[cfg(unix)]
        {
            runtime.block_on(async move {
                let mut terminate =
                    tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
                        .map_err(|error| format!("SIGTERM registration failed: {error}"))?;
                tokio::select! {
                    _ = done_rx => Ok(()),
                    result = tokio::signal::ctrl_c() => result
                        .map_err(|error| format!("SIGINT wait failed: {error}")),
                    _ = terminate.recv() => Ok(()),
                }
            })
        }
        #[cfg(not(unix))]
        {
            runtime.block_on(async move {
                tokio::select! {
                    _ = done_rx => Ok(()),
                    result = tokio::signal::ctrl_c() => result
                        .map_err(|error| format!("console close wait failed: {error}")),
                }
            })
        }
    })();

    stop.store(true, Ordering::Release);
    let coordinator_result = coordinator
        .join()
        .map_err(|_| "coordinator thread panicked".to_string())?;
    coordinator_result?;
    signal_result
}

fn main() -> ExitCode {
    let mut args = std::env::args_os().skip(1);
    let result = match (args.next(), args.next(), args.next()) {
        (Some(flag), Some(path), None) if flag == "--config" => {
            run_with_signals(&PathBuf::from(path))
        }
        _ => Err("usage: alfars-coordinator --config <absolute-coordinator.toml>".to_string()),
    };
    if let Err(error) = result {
        eprintln!("alfars-coordinator: {error}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
