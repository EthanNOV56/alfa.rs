//! alfars — project CLI.
//!
//! Usage:
//!   alfars init [--config PATH]
//!
//! `init` generates the project config file (default `~/.alfars/config.toml`)
//! from the embedded unified template (env/instrument/data + tushare/paths +
//! mine). It never overwrites an existing file. Other project subcommands
//! (fetch, lab, ...) can be added here as the CLI grows.

use alfars_cli::ingest::tushare::config::{default_config_path, init_config};
use anyhow::{Context, Result, bail};
use std::path::PathBuf;
use std::process::ExitCode;

const USAGE: &str = "\
alfars — project CLI

Usage:
  alfars init [--config PATH]

Subcommands:
  init    Generate ~/.alfars/config.toml (or --config PATH) from the
          embedded template; refuses to overwrite an existing file.
";

fn main() -> ExitCode {
    if let Err(e) = run() {
        eprintln!("error: {e:#}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

fn run() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "--help" || a == "-h") {
        print!("{USAGE}");
        return Ok(());
    }
    let sub = args[0].as_str();
    let mut config_path: Option<PathBuf> = None;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--config" => {
                i += 1;
                config_path = Some(
                    args.get(i)
                        .cloned()
                        .with_context(|| "missing value for --config")?
                        .into(),
                );
            }
            other => bail!("unknown argument {other:?} for `alfars {sub}`"),
        }
        i += 1;
    }
    match sub {
        "init" => {
            let dest = config_path.unwrap_or_else(default_config_path);
            let path = init_config(&dest)?;
            println!("created {}", path.display());
            println!("edit it to fill in your token / save_dir / LLM provider, then:");
            println!("  fetch-tushare --health   # verify the tushare capability");
            Ok(())
        }
        other => bail!("unknown subcommand {other:?}\n{USAGE}"),
    }
}
