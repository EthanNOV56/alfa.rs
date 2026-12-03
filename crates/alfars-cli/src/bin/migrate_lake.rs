//! Parquet lake hive-layout migration CLI (thin wrapper over `alfars_data::migrate`).
//!
//! Usage:
//!   migrate_lake [--src ROOT] [--out ROOT] [--years 2011,2012]
//!                [--full-verify 2011] [--sample N]
//!
//! Defaults: `ALFARS_MIGRATE_SRC` (or `./data/daily_1d`), `ALFARS_MIGRATE_OUT`
//! (or `./data/daily_1d_hive`), `--full-verify 2011` (value-compared in full),
//! `--sample 5` (evenly-spaced days value-compared for every other year). Copy
//! semantics — the source tree is never destroyed; the value-level gate blocks
//! a divergent migration with a non-zero exit.

use alfars_data::migrate::{MigrationReport, migrate_all, migrate_year};
use std::path::PathBuf;
use std::process;
use std::time::Instant;

fn main() {
    let default_src = std::env::var("ALFARS_MIGRATE_SRC")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("data/daily_1d"));
    let default_out = std::env::var("ALFARS_MIGRATE_OUT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("data/daily_1d_hive"));

    let mut src = default_src;
    let mut out = default_out;
    let mut years: Option<Vec<String>> = None;
    let mut full_verify = vec!["2011".to_string()];
    let mut sample = 5usize;

    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        let take = |i: &mut usize| -> String {
            *i += 1;
            args.get(*i).cloned().unwrap_or_else(|| {
                eprintln!("missing value for {}", args[*i - 1]);
                process::exit(2);
            })
        };
        match args[i].as_str() {
            "--src" => src = PathBuf::from(take(&mut i)),
            "--out" => out = PathBuf::from(take(&mut i)),
            "--years" => {
                years = Some(
                    take(&mut i)
                        .split(',')
                        .map(|s| s.trim().to_string())
                        .collect(),
                )
            }
            "--full-verify" => {
                full_verify = take(&mut i)
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .collect()
            }
            "--sample" => {
                sample = take(&mut i).parse().unwrap_or_else(|_| {
                    eprintln!("--sample expects a positive integer");
                    process::exit(2);
                })
            }
            other => {
                eprintln!("unknown argument {other:?}");
                process::exit(2);
            }
        }
        i += 1;
    }

    println!("migrate_lake: src={} out={}", src.display(), out.display());
    let started = Instant::now();
    let run = || -> Result<MigrationReport, alfars_data::migrate::MigrateError> {
        match years {
            Some(years) => {
                let mut reports = Vec::new();
                for year in &years {
                    let verify = if full_verify.contains(year) {
                        alfars_data::migrate::VerifyMode::All
                    } else {
                        alfars_data::migrate::VerifyMode::Sample(sample)
                    };
                    reports.push(migrate_year(&src, &out, year, verify)?);
                }
                Ok(MigrationReport { years: reports })
            }
            None => migrate_all(&src, &out, &full_verify, sample),
        }
    };
    match run() {
        Ok(report) => {
            let mut total_rows = 0u64;
            let mut total_bytes = 0u64;
            for year in &report.years {
                total_rows += year.rows;
                total_bytes += year.bytes;
                println!(
                    "year {}: {} days, {} rows, {:.1} MiB, verified {} days/{} rows, {:.1}s",
                    year.year,
                    year.days,
                    year.rows,
                    year.bytes as f64 / (1024.0 * 1024.0),
                    year.verified_days,
                    year.verified_rows,
                    year.elapsed.as_secs_f64(),
                );
            }
            let secs = started.elapsed().as_secs_f64();
            println!(
                "TOTAL: {} rows, {:.1} MiB in {:.1}s ({:.0} rows/s, {:.1} MiB/s) — value-level gate PASS",
                total_rows,
                total_bytes as f64 / (1024.0 * 1024.0),
                secs,
                total_rows as f64 / secs,
                total_bytes as f64 / (1024.0 * 1024.0) / secs,
            );
        }
        Err(e) => {
            eprintln!("MIGRATION GATE FAILURE: {e}");
            process::exit(1);
        }
    }
}
