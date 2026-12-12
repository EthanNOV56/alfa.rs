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

//! alfars — project CLI.
//!
//! Usage:
//!   alfars init [--config PATH]
//!   alfars -h | --help
//!   alfars -V | --version
//!
//! `init` generates the project config file (default `~/.alfars/config.toml`)
//! from the embedded unified template (env/instrument/data + tushare/paths +
//! mine) atomically with `0o600` permissions and `O_EXCL` create-new semantics.
//! It never overwrites an existing file or follows a symlink.

use alfars_cli::cluster::{write_stderr_line, write_stdout_line};
use alfars_cli::ingest::tushare::config::{default_config_path, init_config};
use anyhow::{Context, Result, bail};
use std::path::PathBuf;
use std::process::ExitCode;

const USAGE: &str = "\
alfars — project CLI

Usage:
  alfars init [--config PATH]
  alfars -h | --help
  alfars -V | --version

Subcommands:
  init    Generate ~/.alfars/config.toml (or --config PATH) from the
          embedded template (0o600, create-new); refuses to overwrite.

Options:
  -h, --help      Print this help message and exit
  -V, --version   Print version information and exit";

#[derive(Debug, PartialEq, Eq)]
enum AlfarsAction {
    Help,
    Version,
    Init(Option<PathBuf>),
}

fn parse_args(args: &[String]) -> Result<AlfarsAction> {
    if args.is_empty() || args.iter().any(|a| a == "--help" || a == "-h") {
        return Ok(AlfarsAction::Help);
    }
    if args.len() == 1 && (args[0] == "--version" || args[0] == "-V") {
        return Ok(AlfarsAction::Version);
    }
    let sub = args[0].as_str();
    let mut config_path: Option<PathBuf> = None;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--config" => {
                i += 1;
                let value = args
                    .get(i)
                    .cloned()
                    .with_context(|| "missing value for --config")?;
                if value.trim().is_empty() {
                    bail!("--config path must not be empty");
                }
                config_path = Some(PathBuf::from(value));
            }
            arg if arg.starts_with("--config=") => {
                let value = &arg["--config=".len()..];
                if value.trim().is_empty() {
                    bail!("--config path must not be empty");
                }
                config_path = Some(PathBuf::from(value));
            }
            other => bail!("unknown argument {other:?} for `alfars {sub}`"),
        }
        i += 1;
    }
    match sub {
        "init" => Ok(AlfarsAction::Init(config_path)),
        other => bail!("unknown subcommand {other:?}\n{USAGE}"),
    }
}

fn main() -> ExitCode {
    if let Err(e) = run() {
        let _ = write_stderr_line(&format!("error: {e:#}"));
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

fn run() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match parse_args(&args)? {
        AlfarsAction::Help => {
            write_stdout_line(USAGE)?;
            Ok(())
        }
        AlfarsAction::Version => {
            write_stdout_line(&format!("alfars {}", env!("CARGO_PKG_VERSION")))?;
            Ok(())
        }
        AlfarsAction::Init(config_path) => {
            let dest = config_path.unwrap_or_else(default_config_path);
            let path = init_config(&dest)?;
            write_stdout_line(&format!("created {}", path.display()))?;
            write_stdout_line("edit it to fill in your token / save_dir / LLM provider, then:")?;
            write_stdout_line("  fetch-tushare --health   # verify the tushare capability")?;
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(items: &[&str]) -> Vec<String> {
        items.iter().map(|v| (*v).to_string()).collect()
    }

    #[test]
    fn alfars_cli_parses_help_version_and_init() {
        assert_eq!(parse_args(&s(&[])).unwrap(), AlfarsAction::Help);
        assert_eq!(parse_args(&s(&["-h"])).unwrap(), AlfarsAction::Help);
        assert_eq!(parse_args(&s(&["--help"])).unwrap(), AlfarsAction::Help);
        assert_eq!(parse_args(&s(&["-V"])).unwrap(), AlfarsAction::Version);
        assert_eq!(
            parse_args(&s(&["--version"])).unwrap(),
            AlfarsAction::Version
        );
        assert_eq!(parse_args(&s(&["init"])).unwrap(), AlfarsAction::Init(None));
        assert_eq!(
            parse_args(&s(&["init", "--config", "/tmp/c.toml"])).unwrap(),
            AlfarsAction::Init(Some(PathBuf::from("/tmp/c.toml")))
        );
        assert_eq!(
            parse_args(&s(&["init", "--config=/tmp/c.toml"])).unwrap(),
            AlfarsAction::Init(Some(PathBuf::from("/tmp/c.toml")))
        );
        assert!(parse_args(&s(&["init", "--config"])).is_err());
        assert!(parse_args(&s(&["init", "--config="])).is_err());
        assert!(parse_args(&s(&["init", "--unknown"])).is_err());
        assert!(parse_args(&s(&["unknown"])).is_err());
    }
}
