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

//! Parquet lake hive-layout migration CLI (thin wrapper over `alfars_cli::ingest::migrate`).
//!
//! Usage:
//!   migrate_lake [--src ROOT] [--out ROOT] [--years 2011,2012]
//!                [--full-verify 2011] [--sample N]
//!   migrate_lake -h | --help
//!   migrate_lake -V | --version
//!
//! Defaults: `ALFARS_MIGRATE_SRC` (or `./data/daily_1d`), `ALFARS_MIGRATE_OUT`
//! (or `./data/daily_1d_hive`), `--full-verify 2011` (value-compared in full),
//! `--sample 5` (evenly-spaced days value-compared for every other year). Copy
//! semantics — the source tree is never destroyed; the value-level gate blocks
//! a divergent migration with a non-zero exit.

use alfars_cli::cluster::{write_stderr_line, write_stdout_line};
use alfars_cli::ingest::migrate::{
    MigrateError, MigrationReport, VerifyMode, migrate_all, migrate_year, validate_year,
};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

const USAGE: &str = "\
migrate_lake — Parquet daily lake to Hive layout migration CLI

Usage:
  migrate_lake [--src ROOT] [--out ROOT] [--years YYYY,YYYY]
               [--full-verify YYYY,YYYY] [--sample N]
  migrate_lake -h | --help
  migrate_lake -V | --version

Options:
  --src ROOT                Source lake root (default: $ALFARS_MIGRATE_SRC or data/daily_1d)
  --out ROOT                Destination Hive root (default: $ALFARS_MIGRATE_OUT or data/daily_1d_hive)
  --years YYYY[,YYYY...]    Comma-separated 4-digit years to migrate (default: all discovered)
  --full-verify YYYY[,...]  Comma-separated 4-digit years verified on all days (default: 2011)
  --sample N                Sampled verification days for non-full-verify years (default: 5)
  -h, --help                Print this help message and exit
  -V, --version             Print version information and exit";

#[derive(Debug, PartialEq, Eq)]
enum MigrateCliAction {
    Help,
    Version,
    Run(MigrateCliArgs),
}

#[derive(Debug, PartialEq, Eq)]
struct MigrateCliArgs {
    src: PathBuf,
    out: PathBuf,
    years: Option<Vec<String>>,
    full_verify: Vec<String>,
    sample: usize,
}

fn parse_year_list(raw: &str, flag: &str) -> Result<Vec<String>, String> {
    let mut parsed = Vec::new();
    for part in raw.split(',') {
        let year = part.trim();
        validate_year(year).map_err(|err| format!("{flag}: {err}"))?;
        parsed.push(year.to_string());
    }
    if parsed.is_empty() {
        return Err(format!("{flag} requires at least one 4-digit year (YYYY)"));
    }
    Ok(parsed)
}

fn parse_args(
    args: &[String],
    default_src: PathBuf,
    default_out: PathBuf,
) -> Result<MigrateCliAction, String> {
    if args.iter().any(|a| a == "--help" || a == "-h") {
        return Ok(MigrateCliAction::Help);
    }
    if args.len() == 1 && (args[0] == "--version" || args[0] == "-V") {
        return Ok(MigrateCliAction::Version);
    }

    let mut src = default_src;
    let mut out = default_out;
    let mut years: Option<Vec<String>> = None;
    let mut full_verify = vec!["2011".to_string()];
    let mut sample = 5usize;

    let mut i = 0;
    while i < args.len() {
        let take = |i: &mut usize| -> Result<String, String> {
            *i += 1;
            args.get(*i)
                .cloned()
                .ok_or_else(|| format!("missing value for {}", args[*i - 1]))
        };
        match args[i].as_str() {
            "--src" => src = PathBuf::from(take(&mut i)?),
            "--out" => out = PathBuf::from(take(&mut i)?),
            "--years" => {
                let raw = take(&mut i)?;
                years = Some(parse_year_list(&raw, "--years")?);
            }
            "--full-verify" => {
                let raw = take(&mut i)?;
                full_verify = parse_year_list(&raw, "--full-verify")?;
            }
            "--sample" => {
                let raw = take(&mut i)?;
                sample = raw
                    .parse()
                    .map_err(|_| "--sample expects a non-negative integer".to_string())?;
            }
            other => return Err(format!("unknown argument {other:?}")),
        }
        i += 1;
    }

    Ok(MigrateCliAction::Run(MigrateCliArgs {
        src,
        out,
        years,
        full_verify,
        sample,
    }))
}

fn main() -> ExitCode {
    let default_src = std::env::var("ALFARS_MIGRATE_SRC")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("data/daily_1d"));
    let default_out = std::env::var("ALFARS_MIGRATE_OUT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("data/daily_1d_hive"));

    let args: Vec<String> = std::env::args().skip(1).collect();
    let parsed = match parse_args(&args, default_src, default_out) {
        Ok(MigrateCliAction::Help) => {
            let _ = write_stdout_line(USAGE);
            return ExitCode::SUCCESS;
        }
        Ok(MigrateCliAction::Version) => {
            let _ = write_stdout_line(&format!("migrate_lake {}", env!("CARGO_PKG_VERSION")));
            return ExitCode::SUCCESS;
        }
        Ok(MigrateCliAction::Run(parsed)) => parsed,
        Err(msg) => {
            let _ = write_stderr_line(&msg);
            return ExitCode::from(2);
        }
    };

    let _ = write_stdout_line(&format!(
        "migrate_lake: src={} out={}",
        parsed.src.display(),
        parsed.out.display()
    ));
    let started = Instant::now();
    let run = || -> Result<MigrationReport, MigrateError> {
        match &parsed.years {
            Some(years) => {
                let mut reports = Vec::new();
                for year in years {
                    let verify = if parsed.full_verify.contains(year) {
                        VerifyMode::All
                    } else {
                        VerifyMode::Sample(parsed.sample)
                    };
                    reports.push(migrate_year(&parsed.src, &parsed.out, year, verify)?);
                }
                Ok(MigrationReport { years: reports })
            }
            None => migrate_all(&parsed.src, &parsed.out, &parsed.full_verify, parsed.sample),
        }
    };
    match run() {
        Ok(report) => {
            let mut total_rows = 0u64;
            let mut total_bytes = 0u64;
            for year in &report.years {
                total_rows += year.rows;
                total_bytes += year.bytes;
                let _ = write_stdout_line(&format!(
                    "year {}: {} days, {} rows, {:.1} MiB, verified {} days/{} rows, {:.1}s",
                    year.year,
                    year.days,
                    year.rows,
                    year.bytes as f64 / (1024.0 * 1024.0),
                    year.verified_days,
                    year.verified_rows,
                    year.elapsed.as_secs_f64(),
                ));
            }
            let secs = started.elapsed().as_secs_f64();
            let (rows_per_sec, mib_per_sec) = if secs > 0.0 {
                (
                    total_rows as f64 / secs,
                    total_bytes as f64 / (1024.0 * 1024.0) / secs,
                )
            } else {
                (0.0, 0.0)
            };
            let _ = write_stdout_line(&format!(
                "TOTAL: {} rows, {:.1} MiB in {:.1}s ({:.0} rows/s, {:.1} MiB/s) — value-level gate PASS",
                total_rows,
                total_bytes as f64 / (1024.0 * 1024.0),
                secs,
                rows_per_sec,
                mib_per_sec,
            ));
            ExitCode::SUCCESS
        }
        Err(e) => {
            let _ = write_stderr_line(&format!("MIGRATION GATE FAILURE: {e}"));
            ExitCode::FAILURE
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
    fn migrate_lake_cli_parses_help_version_and_validates_years() {
        let src = PathBuf::from("src");
        let out = PathBuf::from("out");
        assert_eq!(
            parse_args(&s(&["-h"]), src.clone(), out.clone()),
            Ok(MigrateCliAction::Help)
        );
        assert_eq!(
            parse_args(&s(&["--help"]), src.clone(), out.clone()),
            Ok(MigrateCliAction::Help)
        );
        assert_eq!(
            parse_args(&s(&["-V"]), src.clone(), out.clone()),
            Ok(MigrateCliAction::Version)
        );
        assert_eq!(
            parse_args(&s(&["--version"]), src.clone(), out.clone()),
            Ok(MigrateCliAction::Version)
        );
        assert_eq!(
            parse_args(
                &s(&[
                    "--years",
                    "2011, 2012",
                    "--full-verify",
                    "2012",
                    "--sample",
                    "3"
                ]),
                src.clone(),
                out.clone(),
            ),
            Ok(MigrateCliAction::Run(MigrateCliArgs {
                src: src.clone(),
                out: out.clone(),
                years: Some(vec!["2011".to_string(), "2012".to_string()]),
                full_verify: vec!["2012".to_string()],
                sample: 3,
            }))
        );
        assert!(parse_args(&s(&["--years", "../../escape"]), src.clone(), out.clone()).is_err());
        assert!(parse_args(&s(&["--years", "2011,202a"]), src.clone(), out.clone()).is_err());
        assert!(parse_args(&s(&["--full-verify", "../2011"]), src.clone(), out.clone()).is_err());
        assert!(parse_args(&s(&["--unknown"]), src, out).is_err());
    }
}
