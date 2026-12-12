//! Shared CLI plumbing for `alfars-coordinator` and `alfars-worker`, plus
//! `BrokenPipe`-safe stdout/stderr helpers for all `alfars-cli` binaries.

use std::ffi::OsString;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// Parsed action for `--config`-driven cluster binaries.
#[derive(Debug, PartialEq, Eq)]
pub enum CliAction {
    Help,
    Version,
    Run(PathBuf),
}

fn non_empty_path(raw: OsString) -> Result<PathBuf, String> {
    if raw.is_empty() || raw.to_str().is_some_and(|s| s.trim().is_empty()) {
        return Err("config path must not be empty".to_string());
    }
    Ok(PathBuf::from(raw))
}

/// Parse `-h`/`--help`, `-V`/`--version`, and `--config <PATH>` / `--config=<PATH>`.
pub fn parse_config_cli_args<I>(args: I, usage: &str) -> Result<CliAction, String>
where
    I: IntoIterator<Item = OsString>,
{
    let mut iter = args.into_iter();
    match (iter.next(), iter.next(), iter.next()) {
        (Some(arg), None, None) if arg == "--help" || arg == "-h" => Ok(CliAction::Help),
        (Some(arg), None, None) if arg == "--version" || arg == "-V" => Ok(CliAction::Version),
        (Some(arg), None, None) => {
            if let Some(raw) = arg.to_str().and_then(|s| s.strip_prefix("--config=")) {
                non_empty_path(OsString::from(raw)).map(CliAction::Run)
            } else {
                Err(usage.to_string())
            }
        }
        (Some(flag), Some(path), None) if flag == "--config" => {
            non_empty_path(path).map(CliAction::Run)
        }
        _ => Err(usage.to_string()),
    }
}

/// Run the distributed research coordinator until OS termination (`SIGINT`/`SIGTERM`)
/// or clean coordinator exit.
pub fn run_coordinator_with_signals(config_path: &Path) -> Result<(), String> {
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
                    biased;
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
                    biased;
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

/// Run the headless distributed research worker against `config_path`.
pub fn run_worker(config_path: &Path) -> Result<(), String> {
    alfars_distributed::run_research_worker(config_path).map_err(|error| format!("{error}"))
}

/// Write a line to stdout without panicking on `BrokenPipe`.
pub fn write_stdout_line(text: &str) -> io::Result<()> {
    let mut out = io::stdout().lock();
    match writeln!(out, "{text}") {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == io::ErrorKind::BrokenPipe => Ok(()),
        Err(err) => Err(err),
    }
}

/// Write a line to stderr without panicking on `BrokenPipe`.
pub fn write_stderr_line(text: &str) -> io::Result<()> {
    let mut err_out = io::stderr().lock();
    match writeln!(err_out, "{text}") {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == io::ErrorKind::BrokenPipe => Ok(()),
        Err(err) => Err(err),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_USAGE: &str = "usage: test --config <PATH>";

    fn os(args: &[&str]) -> Vec<OsString> {
        args.iter().map(OsString::from).collect()
    }

    #[test]
    fn parse_config_cli_args_handles_help_version_and_config_forms() {
        assert_eq!(
            parse_config_cli_args(os(&["--help"]), SAMPLE_USAGE),
            Ok(CliAction::Help)
        );
        assert_eq!(
            parse_config_cli_args(os(&["-h"]), SAMPLE_USAGE),
            Ok(CliAction::Help)
        );
        assert_eq!(
            parse_config_cli_args(os(&["--version"]), SAMPLE_USAGE),
            Ok(CliAction::Version)
        );
        assert_eq!(
            parse_config_cli_args(os(&["-V"]), SAMPLE_USAGE),
            Ok(CliAction::Version)
        );
        assert_eq!(
            parse_config_cli_args(os(&["--config", "/tmp/node.toml"]), SAMPLE_USAGE),
            Ok(CliAction::Run(PathBuf::from("/tmp/node.toml")))
        );
        assert_eq!(
            parse_config_cli_args(os(&["--config=/tmp/node.toml"]), SAMPLE_USAGE),
            Ok(CliAction::Run(PathBuf::from("/tmp/node.toml")))
        );
        assert!(parse_config_cli_args(os(&["--config", ""]), SAMPLE_USAGE).is_err());
        assert!(parse_config_cli_args(os(&["--config", "   "]), SAMPLE_USAGE).is_err());
        assert!(parse_config_cli_args(os(&["--config="]), SAMPLE_USAGE).is_err());
        assert!(parse_config_cli_args(os(&[]), SAMPLE_USAGE).is_err());
        assert!(
            parse_config_cli_args(os(&["--config=/tmp/a.toml", "extra"]), SAMPLE_USAGE).is_err()
        );
        assert!(parse_config_cli_args(os(&["--unknown"]), SAMPLE_USAGE).is_err());
    }
}
