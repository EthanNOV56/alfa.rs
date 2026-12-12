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

//! fetch-akshare — Pure-Rust public CN market data ingest CLI for `.data/akshare`.
//!
//! Fetches raw + backward-adjusted (`hfq`) daily bars from Tencent's public kline
//! endpoint with zero Python dependencies and writes the canonical `.data/akshare`
//! Hive lake read directly by L1 `alfars-data` (`kind = "akshare"`), `DataSpec`,
//! and `alfars.akshare`.

use std::collections::HashSet;
use std::path::PathBuf;
use std::process::ExitCode;

use alfars_cli::cluster::{write_stderr_line, write_stdout_line};
use alfars_cli::ingest::akshare::{
    AkShareClient, AkShareLakeWriter, PRESET_ETF, PRESET_SMALL_INDICES, PRESET_SMALL_STOCKS,
    load_symbols_file, normalize_ts_code, write_akshare_config_toml,
};
use alfars_data::storage::sources::AkShareProduct;
use anyhow::{Context, Result, bail};
use chrono::{Datelike, Local, NaiveDate};

const USAGE: &str = "\
fetch-akshare — Pure-Rust public CN daily-bar ingest CLI (.data/akshare Hive lake)

Usage:
  fetch-akshare [--save-dir PATH] [--product stock|etf|index|all]
                [--symbols CODE1,CODE2,...] [--symbols-file PATH]
                [--preset small|etf] [--start YYYYMMDD] [--end YYYYMMDD]
                [--throttle-ms MS] [--retries N] [--write-config PATH]
  fetch-akshare -h | --help
  fetch-akshare -V | --version

Options:
  --save-dir PATH       Target lake directory (default: .data/akshare)
  --product KIND        Target product: stock | etf | index | all (default: stock, or inferred from --preset)
  --symbols LIST        Comma-separated canonical ts_codes (e.g. 600519.SH,000001.SZ)
  --symbols-file PATH   File with one canonical ts_code per line (# comments ignored)
  --preset NAME         Built-in basket: small (30 liquid CSI300 A-shares + 000300.SH) | etf (12 liquid CN ETFs)
  --start YYYYMMDD      Start date inclusive (default: 20230101)
  --end YYYYMMDD        End date inclusive (default: today)
  --throttle-ms MS      Minimum delay between HTTP requests in ms (default: 120)
  --retries N           Max HTTP retry attempts per request (default: 3)
  --write-config PATH   Write a ready-to-run version=1 TOML config for alfars_data::from_config
  -h, --help            Print this help message and exit
  -V, --version         Print version information and exit";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProductArg {
    Stock,
    Etf,
    Index,
    All,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PresetArg {
    Small,
    Etf,
}

#[derive(Debug, PartialEq, Eq)]
enum CliAction {
    Help,
    Version,
    Run(CliArgs),
}

#[derive(Debug, PartialEq, Eq)]
struct CliArgs {
    save_dir: PathBuf,
    product: Option<ProductArg>,
    symbols: Vec<String>,
    symbols_file: Option<PathBuf>,
    preset: Option<PresetArg>,
    start: String,
    end: String,
    throttle_ms: u64,
    retries: usize,
    write_config: Option<PathBuf>,
}

fn today_yyyymmdd() -> String {
    let now = Local::now();
    format!("{:04}{:02}{:02}", now.year(), now.month(), now.day())
}

fn validate_yyyymmdd(flag: &str, value: &str) -> Result<String> {
    if value.len() != 8
        || !value.bytes().all(|b| b.is_ascii_digit())
        || NaiveDate::parse_from_str(value, "%Y%m%d").is_err()
    {
        bail!("usage: {flag} YYYYMMDD (valid calendar date), got {value:?}");
    }
    Ok(value.to_string())
}

fn parse_args(args: &[String]) -> Result<CliAction> {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        return Ok(CliAction::Help);
    }
    if args.len() == 1 && (args[0] == "-V" || args[0] == "--version") {
        return Ok(CliAction::Version);
    }

    let mut save_dir = PathBuf::from(".data/akshare");
    let mut product: Option<ProductArg> = None;
    let mut symbols: Vec<String> = Vec::new();
    let mut symbols_file: Option<PathBuf> = None;
    let mut preset: Option<PresetArg> = None;
    let mut start = "20230101".to_string();
    let mut end = today_yyyymmdd();
    let mut throttle_ms = 120_u64;
    let mut retries = 3_usize;
    let mut write_config: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        let take = |idx: &mut usize| -> Result<String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .with_context(|| format!("missing value for {}", args[*idx - 1]))
        };
        match args[i].as_str() {
            "--save-dir" => save_dir = PathBuf::from(take(&mut i)?),
            "--product" => {
                let raw = take(&mut i)?;
                product = Some(match raw.as_str() {
                    "stock" => ProductArg::Stock,
                    "etf" => ProductArg::Etf,
                    "index" => ProductArg::Index,
                    "all" => ProductArg::All,
                    other => {
                        bail!("unsupported --product {other:?} (expected stock|etf|index|all)")
                    }
                });
            }
            "--symbols" => {
                let raw = take(&mut i)?;
                for token in raw.split(',') {
                    let trimmed = token.trim();
                    if !trimmed.is_empty() {
                        symbols.push(normalize_ts_code(trimmed)?);
                    }
                }
            }
            "--symbols-file" => symbols_file = Some(PathBuf::from(take(&mut i)?)),
            "--preset" => {
                let raw = take(&mut i)?;
                preset = Some(match raw.as_str() {
                    "small" => PresetArg::Small,
                    "etf" => PresetArg::Etf,
                    other => bail!("unsupported --preset {other:?} (expected small|etf)"),
                });
            }
            "--start" => start = validate_yyyymmdd("--start", &take(&mut i)?)?,
            "--end" => end = validate_yyyymmdd("--end", &take(&mut i)?)?,
            "--throttle-ms" => {
                throttle_ms = take(&mut i)?
                    .parse()
                    .context("usage: --throttle-ms MS (non-negative integer)")?;
            }
            "--retries" => {
                let n: usize = take(&mut i)?
                    .parse()
                    .context("usage: --retries N (positive integer)")?;
                if n == 0 {
                    bail!("usage: --retries N (must be >= 1)");
                }
                retries = n;
            }
            "--write-config" => write_config = Some(PathBuf::from(take(&mut i)?)),
            other => bail!("unknown argument {other:?}; run with --help for usage"),
        }
        i += 1;
    }

    if start > end {
        bail!("--start ({start}) must be <= --end ({end})");
    }
    if preset.is_none() && symbols.is_empty() && symbols_file.is_none() {
        bail!(
            "specify at least one of --preset small|etf, --symbols CODE,..., or --symbols-file PATH"
        );
    }

    Ok(CliAction::Run(CliArgs {
        save_dir,
        product,
        symbols,
        symbols_file,
        preset,
        start,
        end,
        throttle_ms,
        retries,
        write_config,
    }))
}

fn dedup_preserve(items: impl IntoIterator<Item = String>) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for item in items {
        if seen.insert(item.clone()) {
            out.push(item);
        }
    }
    out
}

fn resolve_fetch_plan(parsed: &CliArgs) -> Result<Vec<(AkShareProduct, Vec<String>)>> {
    let mut explicit = parsed.symbols.clone();
    if let Some(ref path) = parsed.symbols_file {
        explicit.extend(load_symbols_file(path)?);
    }
    let explicit = dedup_preserve(explicit);

    let mut plan: Vec<(AkShareProduct, Vec<String>)> = Vec::new();
    match (parsed.preset, parsed.product) {
        (Some(PresetArg::Small), None | Some(ProductArg::All)) => {
            let stocks = dedup_preserve(
                PRESET_SMALL_STOCKS
                    .iter()
                    .map(|s| (*s).to_string())
                    .chain(explicit),
            );
            let indices = PRESET_SMALL_INDICES
                .iter()
                .map(|s| (*s).to_string())
                .collect();
            plan.push((AkShareProduct::Stock, stocks));
            plan.push((AkShareProduct::Index, indices));
        }
        (Some(PresetArg::Small), Some(ProductArg::Stock)) => {
            let stocks = dedup_preserve(
                PRESET_SMALL_STOCKS
                    .iter()
                    .map(|s| (*s).to_string())
                    .chain(explicit),
            );
            plan.push((AkShareProduct::Stock, stocks));
        }
        (Some(PresetArg::Small), Some(ProductArg::Index)) => {
            let indices = dedup_preserve(
                PRESET_SMALL_INDICES
                    .iter()
                    .map(|s| (*s).to_string())
                    .chain(explicit),
            );
            plan.push((AkShareProduct::Index, indices));
        }
        (Some(PresetArg::Small), Some(ProductArg::Etf)) => {
            bail!("--preset small targets stock/index; use --preset etf or --symbols for etf");
        }
        (Some(PresetArg::Etf), None | Some(ProductArg::Etf)) => {
            let etfs = dedup_preserve(PRESET_ETF.iter().map(|s| (*s).to_string()).chain(explicit));
            plan.push((AkShareProduct::Etf, etfs));
        }
        (Some(PresetArg::Etf), Some(ProductArg::All)) => {
            let etfs = dedup_preserve(PRESET_ETF.iter().map(|s| (*s).to_string()).chain(explicit));
            let indices = PRESET_SMALL_INDICES
                .iter()
                .map(|s| (*s).to_string())
                .collect();
            plan.push((AkShareProduct::Etf, etfs));
            plan.push((AkShareProduct::Index, indices));
        }
        (Some(PresetArg::Etf), Some(ProductArg::Stock | ProductArg::Index)) => {
            bail!("--preset etf targets etf/all; use --preset small or --symbols for stock/index");
        }
        (None, Some(ProductArg::All)) => {
            bail!("--product all requires --preset small or --preset etf");
        }
        (None, prod) => {
            if explicit.is_empty() {
                bail!("no valid symbols loaded from --symbols / --symbols-file");
            }
            let target = match prod.unwrap_or(ProductArg::Stock) {
                ProductArg::Stock => AkShareProduct::Stock,
                ProductArg::Etf => AkShareProduct::Etf,
                ProductArg::Index => AkShareProduct::Index,
                ProductArg::All => AkShareProduct::Stock,
            };
            plan.push((target, explicit));
        }
    }
    Ok(plan)
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(e) => {
            if alfars_cli::ingest::tushare::logging::is_initialized() {
                tracing::error!("error: {e:#}");
            } else {
                let _ = write_stderr_line(&format!("error: {e:#}"));
            }
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<ExitCode> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let parsed = match parse_args(&args)? {
        CliAction::Help => {
            write_stdout_line(USAGE)?;
            return Ok(ExitCode::SUCCESS);
        }
        CliAction::Version => {
            write_stdout_line(&format!("fetch-akshare {}", env!("CARGO_PKG_VERSION")))?;
            return Ok(ExitCode::SUCCESS);
        }
        CliAction::Run(parsed) => parsed,
    };

    let plan = resolve_fetch_plan(&parsed)?;
    let log_dir = alfars_cli::ingest::tushare::logging::init_with_prefix(
        &parsed.save_dir.join("logs"),
        "fetch-akshare",
    )?;
    tracing::info!(
        "[startup] save_dir={} log_dir={} range={}..={}",
        parsed.save_dir.display(),
        log_dir.display(),
        parsed.start,
        parsed.end
    );

    let client = AkShareClient::new(parsed.throttle_ms, parsed.retries)?;
    let writer = AkShareLakeWriter::new(&parsed.save_dir);

    let mut primary_config_target: Option<(AkShareProduct, Vec<String>)> = None;

    for (product, symbols) in plan {
        tracing::info!(
            "[fetch] table={} symbols={} range={}..={}",
            product.table_name(),
            symbols.len(),
            parsed.start,
            parsed.end
        );
        let mut all_bars = Vec::new();
        let mut succeeded_symbols = Vec::new();
        for sym in &symbols {
            match client.fetch_daily_bars(sym, product, &parsed.start, &parsed.end) {
                Ok(bars) => {
                    tracing::info!(
                        "[fetch] {} {} -> {} bars",
                        product.table_name(),
                        sym,
                        bars.len()
                    );
                    if !bars.is_empty() {
                        succeeded_symbols.push(sym.clone());
                    }
                    all_bars.extend(bars);
                }
                Err(err) => {
                    tracing::warn!("[fetch] {} {} failed: {err:#}", product.table_name(), sym);
                }
            }
        }
        if all_bars.is_empty() {
            bail!(
                "fetched 0 bars for {} ({} symbol(s) requested)",
                product.table_name(),
                symbols.len()
            );
        }
        let summary = writer.write_daily_bars(product, &all_bars)?;
        write_stdout_line(&format!(
            "[ok] table={} rows={} partitions={} symbols={} range={}..={}",
            summary.table,
            summary.rows_written,
            summary.partitions_updated,
            summary.symbols_updated,
            summary.min_date.as_deref().unwrap_or("-"),
            summary.max_date.as_deref().unwrap_or("-"),
        ))?;
        if primary_config_target.is_none() {
            primary_config_target = Some((product, succeeded_symbols));
        }
    }

    if let Some(ref cfg_path) = parsed.write_config
        && let Some((product, syms)) = primary_config_target
    {
        write_akshare_config_toml(cfg_path, &parsed.save_dir, product, &syms)?;
        write_stdout_line(&format!(
            "[ok] wrote AkShare startup config -> {}",
            cfg_path.display()
        ))?;
    }

    Ok(ExitCode::SUCCESS)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(items: &[&str]) -> Vec<String> {
        items.iter().map(|v| (*v).to_string()).collect()
    }

    #[test]
    fn fetch_akshare_cli_parses_help_version_presets_and_symbols() {
        assert_eq!(parse_args(&s(&["-h"])).unwrap(), CliAction::Help);
        assert_eq!(parse_args(&s(&["--help"])).unwrap(), CliAction::Help);
        assert_eq!(parse_args(&s(&["-V"])).unwrap(), CliAction::Version);
        assert_eq!(parse_args(&s(&["--version"])).unwrap(), CliAction::Version);

        let small = parse_args(&s(&[
            "--preset",
            "small",
            "--start",
            "20230101",
            "--end",
            "20251231",
            "--throttle-ms",
            "80",
            "--retries",
            "4",
        ]))
        .unwrap();
        let CliAction::Run(small_args) = small else {
            panic!("expected Run");
        };
        let plan = resolve_fetch_plan(&small_args).unwrap();
        assert_eq!(plan.len(), 2);
        assert_eq!(plan[0].0, AkShareProduct::Stock);
        assert_eq!(plan[0].1.len(), 30);
        assert_eq!(plan[1].0, AkShareProduct::Index);
        assert_eq!(plan[1].1, vec!["000300.SH"]);

        let etf = parse_args(&s(&[
            "--preset", "etf", "--start", "20240101", "--end", "20241231",
        ]))
        .unwrap();
        let CliAction::Run(etf_args) = etf else {
            panic!("expected Run");
        };
        let etf_plan = resolve_fetch_plan(&etf_args).unwrap();
        assert_eq!(etf_plan.len(), 1);
        assert_eq!(etf_plan[0].0, AkShareProduct::Etf);
        assert_eq!(etf_plan[0].1.len(), 12);

        let custom = parse_args(&s(&[
            "--product",
            "stock",
            "--symbols",
            "600519.SH,000001.sz",
            "--start",
            "20240101",
            "--end",
            "20240630",
        ]))
        .unwrap();
        let CliAction::Run(custom_args) = custom else {
            panic!("expected Run");
        };
        assert_eq!(custom_args.symbols, vec!["600519.SH", "000001.SZ"]);

        // Error cases
        assert!(parse_args(&s(&[])).is_err());
        assert!(
            parse_args(&s(&[
                "--preset", "small", "--start", "20250101", "--end", "20240101"
            ]))
            .is_err()
        );
        assert!(parse_args(&s(&["--preset", "small", "--start", "20241399"])).is_err());
        assert!(parse_args(&s(&["--preset", "small", "--retries", "0"])).is_err());
        assert!(parse_args(&s(&["--preset", "unknown"])).is_err());
        assert!(parse_args(&s(&["--unknown-flag"])).is_err());
    }
}
