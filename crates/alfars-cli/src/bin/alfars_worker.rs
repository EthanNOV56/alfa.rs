#![forbid(unsafe_code)]

use std::ffi::OsString;
use std::path::PathBuf;
use std::process::ExitCode;

const USAGE: &str = "usage: alfars-worker --config <absolute-worker.toml>\n\
options:\n\
  --config <PATH>, --config=<PATH>  Absolute worker TOML configuration file\n\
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

fn main() -> ExitCode {
    match parse_args(std::env::args_os().skip(1)) {
        Ok(CliAction::Help) => {
            println!("{USAGE}");
            ExitCode::SUCCESS
        }
        Ok(CliAction::Version) => {
            println!("alfars-worker {}", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        Ok(CliAction::Run(path)) => match alfars_distributed::run_research_worker(&path) {
            Ok(()) => ExitCode::SUCCESS,
            Err(error) => {
                eprintln!("alfars-worker: {error}");
                ExitCode::FAILURE
            }
        },
        Err(error) => {
            eprintln!("alfars-worker: {error}");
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
    fn worker_cli_parses_help_version_and_config_forms() {
        assert_eq!(parse_args(os(&["--help"])), Ok(CliAction::Help));
        assert_eq!(parse_args(os(&["-h"])), Ok(CliAction::Help));
        assert_eq!(parse_args(os(&["--version"])), Ok(CliAction::Version));
        assert_eq!(parse_args(os(&["-V"])), Ok(CliAction::Version));
        assert_eq!(
            parse_args(os(&["--config", "/tmp/worker.toml"])),
            Ok(CliAction::Run(PathBuf::from("/tmp/worker.toml")))
        );
        assert_eq!(
            parse_args(os(&["--config=/tmp/worker.toml"])),
            Ok(CliAction::Run(PathBuf::from("/tmp/worker.toml")))
        );
        assert!(parse_args(os(&["--config", ""])).is_err());
        assert!(parse_args(os(&["--config", "   "])).is_err());
        assert!(parse_args(os(&["--config="])).is_err());
        assert!(parse_args(os(&[])).is_err());
        assert!(parse_args(os(&["--config=/tmp/a.toml", "extra"])).is_err());
        assert!(parse_args(os(&["--unknown"])).is_err());
    }
}
