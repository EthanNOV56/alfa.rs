#![forbid(unsafe_code)]

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

const USAGE: &str = "usage: alfars-coordinator --config <absolute-coordinator.toml>\n\
options:\n\
  --config <PATH>, --config=<PATH>  Absolute coordinator TOML configuration file\n\
  -h, --help                        Print this help message and exit\n\
  -V, --version                     Print version information and exit";

#[derive(Debug, PartialEq, Eq)]
enum CliAction {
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

fn parse_args<I>(args: I) -> Result<CliAction, String>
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
                Err(USAGE.to_string())
            }
        }
        (Some(flag), Some(path), None) if flag == "--config" => {
            non_empty_path(path).map(CliAction::Run)
        }
        _ => Err(USAGE.to_string()),
    }
}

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

fn main() -> ExitCode {
    match parse_args(std::env::args_os().skip(1)) {
        Ok(CliAction::Help) => {
            println!("{USAGE}");
            ExitCode::SUCCESS
        }
        Ok(CliAction::Version) => {
            println!("alfars-coordinator {}", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        Ok(CliAction::Run(path)) => match run_with_signals(&path) {
            Ok(()) => ExitCode::SUCCESS,
            Err(error) => {
                eprintln!("alfars-coordinator: {error}");
                ExitCode::FAILURE
            }
        },
        Err(error) => {
            eprintln!("alfars-coordinator: {error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn os(args: &[&str]) -> Vec<OsString> {
        args.iter().map(OsString::from).collect()
    }

    #[test]
    fn coordinator_cli_parses_help_version_and_config_forms() {
        assert_eq!(parse_args(os(&["--help"])), Ok(CliAction::Help));
        assert_eq!(parse_args(os(&["-h"])), Ok(CliAction::Help));
        assert_eq!(parse_args(os(&["--version"])), Ok(CliAction::Version));
        assert_eq!(parse_args(os(&["-V"])), Ok(CliAction::Version));
        assert_eq!(
            parse_args(os(&["--config", "/tmp/coordinator.toml"])),
            Ok(CliAction::Run(PathBuf::from("/tmp/coordinator.toml")))
        );
        assert_eq!(
            parse_args(os(&["--config=/tmp/coordinator.toml"])),
            Ok(CliAction::Run(PathBuf::from("/tmp/coordinator.toml")))
        );
        assert!(parse_args(os(&["--config", ""])).is_err());
        assert!(parse_args(os(&["--config", "   "])).is_err());
        assert!(parse_args(os(&["--config="])).is_err());
        assert!(parse_args(os(&[])).is_err());
        assert!(parse_args(os(&["--config=/tmp/a.toml", "extra"])).is_err());
        assert!(parse_args(os(&["--unknown"])).is_err());
    }
}
