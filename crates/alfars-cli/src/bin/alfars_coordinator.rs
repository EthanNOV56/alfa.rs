#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        unreachable_pub,
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::print_stdout,
        clippy::print_stderr,
        clippy::unused_self,
        clippy::allow_attributes_without_reason,
    )
)]

use std::process::ExitCode;

use alfars_cli::cluster::{
    CliAction, parse_config_cli_args, run_coordinator_with_signals, write_stderr_line,
    write_stdout_line,
};

const USAGE: &str = "usage: alfars-coordinator --config <absolute-coordinator.toml>\n\
options:\n\
  --config <PATH>, --config=<PATH>  Absolute coordinator TOML configuration file\n\
  -h, --help                        Print this help message and exit\n\
  -V, --version                     Print version information and exit";

fn main() -> ExitCode {
    match parse_config_cli_args(std::env::args_os().skip(1), USAGE) {
        Ok(CliAction::Help) => {
            let _ = write_stdout_line(USAGE);
            ExitCode::SUCCESS
        }
        Ok(CliAction::Version) => {
            let _ = write_stdout_line(&format!("alfars-coordinator {}", env!("CARGO_PKG_VERSION")));
            ExitCode::SUCCESS
        }
        Ok(CliAction::Run(path)) => match run_coordinator_with_signals(&path) {
            Ok(()) => ExitCode::SUCCESS,
            Err(error) => {
                let _ = write_stderr_line(&format!("alfars-coordinator: {error}"));
                ExitCode::FAILURE
            }
        },
        Err(error) => {
            let _ = write_stderr_line(&format!("alfars-coordinator: {error}"));
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsString;
    use std::path::PathBuf;

    fn os(args: &[&str]) -> Vec<OsString> {
        args.iter().map(OsString::from).collect()
    }

    #[test]
    fn coordinator_cli_parses_help_version_and_config_forms() {
        assert_eq!(
            parse_config_cli_args(os(&["--help"]), USAGE),
            Ok(CliAction::Help)
        );
        assert_eq!(
            parse_config_cli_args(os(&["-h"]), USAGE),
            Ok(CliAction::Help)
        );
        assert_eq!(
            parse_config_cli_args(os(&["--version"]), USAGE),
            Ok(CliAction::Version)
        );
        assert_eq!(
            parse_config_cli_args(os(&["-V"]), USAGE),
            Ok(CliAction::Version)
        );
        assert_eq!(
            parse_config_cli_args(os(&["--config", "/tmp/coordinator.toml"]), USAGE),
            Ok(CliAction::Run(PathBuf::from("/tmp/coordinator.toml")))
        );
        assert_eq!(
            parse_config_cli_args(os(&["--config=/tmp/coordinator.toml"]), USAGE),
            Ok(CliAction::Run(PathBuf::from("/tmp/coordinator.toml")))
        );
        assert!(parse_config_cli_args(os(&["--config", ""]), USAGE).is_err());
        assert!(parse_config_cli_args(os(&["--config", "   "]), USAGE).is_err());
        assert!(parse_config_cli_args(os(&["--config="]), USAGE).is_err());
        assert!(parse_config_cli_args(os(&[]), USAGE).is_err());
        assert!(parse_config_cli_args(os(&["--config=/tmp/a.toml", "extra"]), USAGE).is_err());
        assert!(parse_config_cli_args(os(&["--unknown"]), USAGE).is_err());
    }
}
