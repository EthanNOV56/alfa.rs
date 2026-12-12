//! fetch-tushare — Tushare fetch capability CLI (thin wrapper over
//! `alfars_cli::ingest::tushare`).
//!
//! Usage:
//!   fetch-tushare <table|asset|group|all> [--config PATH] [--sample N] [--force]
//!                 [--raw-only] [--migrate-hive] [--incremental]
//!                 [--lookback N] [--start-date YYYYMMDD] [--health]
//!   fetch-tushare --health
//!   fetch-tushare index_weight --index-code CODE [--config PATH]
//!   fetch-tushare bak_basic --trade-date YYYYMMDD [--config PATH]
//!
//! Asset targets: stock | etf | commodity | option (each includes trade_cal).
//!
//! Config default: ~/.alfars/config.toml (version = 1; [tushare] endpoint/
//! token, [paths] save_dir). Token precedence: config > TUSHARE_API_KEY
//! env > .env. Raw responses: <save_dir>/raw/...; derived products:
//! <save_dir>/hive/... + _fetch_state.json.

use alfars_cli::ingest::tushare::client::TushareClient;
use alfars_cli::ingest::tushare::config::TushareConfig;
use alfars_cli::ingest::tushare::fetch::{
    RunOptions, refresh_backup_listing_date, refresh_index_weight_code, resolve_names, run_target,
};
use alfars_cli::ingest::tushare::health::run_health;
use alfars_cli::ingest::tushare::state::{FetchLocks, FetchState, WritableFetchState};
use anyhow::{Context, Result, bail};
use std::path::PathBuf;
use std::process::ExitCode;

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(e) => {
            if alfars_cli::ingest::tushare::logging::is_initialized() {
                tracing::error!("error: {e:#}");
            } else {
                eprintln!("error: {e:#}");
            }
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<ExitCode> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut config_path: Option<PathBuf> = None;
    let mut sample: Option<usize> = None;
    let mut force = false;
    let mut raw_only = false;
    let mut migrate = false;
    let mut incremental = false;
    let mut lookback = 7usize;
    let mut explicit_lookback = false;
    let mut start_date: Option<String> = None;
    let mut index_code: Option<String> = None;
    let mut trade_date: Option<String> = None;
    let mut health = false;
    let mut positional: Vec<String> = Vec::new();
    let mut unknown: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        let take = |i: &mut usize| -> Result<String> {
            *i += 1;
            args.get(*i)
                .cloned()
                .with_context(|| format!("missing value for {}", args[*i - 1]))
        };
        match args[i].as_str() {
            "--config" => config_path = Some(PathBuf::from(take(&mut i)?)),
            "--sample" => {
                let v = take(&mut i)?;
                let n: usize = v
                    .parse()
                    .with_context(|| "usage: --sample N (positive integer)")?;
                if n == 0 {
                    bail!("usage: --sample N (positive integer)");
                }
                sample = Some(n);
            }
            "--force" => force = true,
            "--raw-only" => raw_only = true,
            "--migrate-hive" => migrate = true,
            "--incremental" => incremental = true,
            "--lookback" => {
                explicit_lookback = true;
                lookback = take(&mut i)?
                    .parse()
                    .with_context(|| "usage: --lookback N (days, >= 0)")?;
            }
            "--start-date" => {
                let v = take(&mut i)?;
                if v.len() != 8 || chrono::NaiveDate::parse_from_str(&v, "%Y%m%d").is_err() {
                    bail!("usage: --start-date YYYYMMDD (valid calendar date)");
                }
                start_date = Some(v);
            }
            "--index-code" => {
                if index_code.is_some() {
                    bail!("usage: --index-code accepts exactly one code");
                }
                index_code = Some(take(&mut i)?);
            }
            "--trade-date" => {
                if trade_date.is_some() {
                    bail!("--trade-date accepts exactly one date");
                }
                trade_date = Some(take(&mut i)?);
            }
            "--health" => health = true,
            s if s.starts_with("--") => unknown.push(s.to_string()),
            s => positional.push(s.to_string()),
        }
        i += 1;
    }
    if !unknown.is_empty() {
        bail!(
            "unknown or not-yet-implemented flag(s): {} (--since/--refresh/--flat land in later phases)",
            unknown.join(", ")
        );
    }
    if index_code.is_some()
        && (positional != ["index_weight"]
            || sample.is_some()
            || raw_only
            || migrate
            || incremental
            || explicit_lookback
            || force
            || health)
    {
        bail!(
            "usage: index_weight --index-code CODE [--config PATH]; other modes cannot be combined"
        );
    }
    if trade_date.is_some()
        && (positional != ["bak_basic"]
            || index_code.is_some()
            || sample.is_some()
            || raw_only
            || migrate
            || incremental
            || explicit_lookback
            || force
            || health)
    {
        bail!(
            "usage: bak_basic --trade-date YYYYMMDD [--config PATH]; other modes cannot be combined"
        );
    }
    if migrate && (incremental || sample.is_some()) {
        bail!("usage: --migrate-hive is mutually exclusive with --incremental/--sample");
    }
    if raw_only && (migrate || incremental || sample.is_some() || force || health) {
        bail!(
            "usage: --raw-only is mutually exclusive with --migrate-hive/--incremental/--sample/--force/--health"
        );
    }
    if sample.is_some() && health {
        bail!("usage: --sample is mutually exclusive with --health");
    }
    let cfg = TushareConfig::load(config_path.as_deref())?;

    // Health-only mode: read-only, no run lock (design 08 §3.2 R4).
    if health && positional.is_empty() {
        let state = FetchState::load(&cfg.state_path())?;
        let report = run_health(&cfg, &state)?;
        if report.status != "ok" {
            return Ok(ExitCode::FAILURE);
        }
        return Ok(ExitCode::SUCCESS);
    }

    let log_dir = alfars_cli::ingest::tushare::logging::init(&cfg.logs_dir())?;
    tracing::info!("[startup] log_dir={}", log_dir.display());
    if migrate && force {
        tracing::info!("[migrate] --force has no effect: --migrate-hive always rebuilds");
    }

    let target = positional
        .first()
        .cloned()
        .with_context(|| "missing target; table|asset(stock,etf,commodity,option)|group(universe,market,fina,events,tradability,margin,index,sellside,macro,etf,commodity,option)|all")?;
    if positional.len() > 1 {
        bail!("usage: exactly one target expected, got {:?}", positional);
    }
    // Migration is local-only and must not require credentials merely to
    // construct the client handle that the shared runner accepts.
    let token = match cfg.token.clone() {
        Some(token) => token,
        None if migrate => String::new(),
        None => {
            bail!("TUSHARE_API_KEY not found in config, env, or .env — add it first")
        }
    };
    let client = TushareClient::new(&cfg.endpoint, &token)?;
    client.set_fail_log(cfg.fail_log_path());
    if !migrate {
        client.set_raw_dir(cfg.raw_dir());
    }

    // Per-table non-blocking locks: disjoint table sets fetch concurrently
    // (index vs financial statements); overlapping sets still conflict.
    // Legacy `_fetch.lock` is not consulted, so an older index process holding
    // it does not block a new disjoint batch.
    let lock_tables: Vec<&str> = if migrate {
        resolve_names("all")?
    } else if index_code.is_some() {
        vec!["index_weight"]
    } else if trade_date.is_some() {
        vec!["bak_basic"]
    } else {
        resolve_names(&target)?
    };
    let _locks = FetchLocks::acquire(&cfg.save_dir, &lock_tables)?;
    // A selected checkpoint does not certify or resume the whole table.
    if let Some(code) = index_code {
        refresh_index_weight_code(&cfg, &client, &code)?;
        return Ok(ExitCode::SUCCESS);
    }
    if let Some(day) = trade_date {
        refresh_backup_listing_date(&cfg, &client, &day)?;
        return Ok(ExitCode::SUCCESS);
    }
    let mut state = if sample.is_some() || raw_only {
        WritableFetchState::default()
    } else {
        WritableFetchState::load(&cfg.state_path())?
    };
    let opts = RunOptions {
        sample,
        raw_only,
        force,
        migrate,
        incremental,
        lookback,
        start_date,
    };
    resolve_names(&target)?; // validate before doing any work
    run_target(&cfg, &client, &target, &opts, &mut state)?;

    if health {
        let report = run_health(&cfg, &state)?;
        if report.status != "ok" {
            return Ok(ExitCode::FAILURE);
        }
    }
    Ok(ExitCode::SUCCESS)
}
