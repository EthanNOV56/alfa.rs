//! Opt-in real-corpus experiment governed by CR-187/188 and algo/lob-experiment.

use alfars_cli::lob_archive::{ReadLimits, inventory_archive, read_case};
use alfars_core::time::Date;
use alfars_executor::legacy::lob_experiment::corpus::{CaseSelection, MemberEvidence};
use alfars_executor::legacy::lob_experiment::{
    COMMAND_SELECTION, CaseReport, ExperimentLimits, PROFILE_ID, run_case,
};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::PathBuf;
use std::process::ExitCode;

const DATES: [&str; 3] = ["20170106", "20251231", "20260724"];
const ALGORITHM: &str = include_str!("../../../../docs/developer/reference/lob-experiment.md");

struct Options {
    data_root: PathBuf,
    output: PathBuf,
    dates: Vec<String>,
    symbols: Vec<String>,
    strict: bool,
}

#[derive(Serialize)]
struct ReportCase {
    date: String,
    symbol: String,
    archive_member_count: usize,
    order_rows: Option<usize>,
    queue_rows: Option<usize>,
    source_intervals_local_ms: BTreeMap<&'static str, Option<[u32; 2]>>,
    members: Vec<MemberEvidence>,
    deterministic: bool,
    replay_sha256: String,
    outcome: CaseReport,
}

#[derive(Serialize)]
struct Report {
    schema_version: u32,
    profile_id: &'static str,
    algorithm: &'static str,
    algorithm_sha256: String,
    authority: &'static str,
    coverage: &'static str,
    price_unit: &'static str,
    quantity_unit: &'static str,
    local_timezone: &'static str,
    max_member_bytes: usize,
    max_member_rows: usize,
    max_archive_members: usize,
    max_examples_per_category: usize,
    max_diagnostic_commands: usize,
    max_prefix_comparisons: u64,
    command_selection: &'static str,
    invariants_ok: bool,
    reconstruction_consistent: bool,
    cases: Vec<ReportCase>,
}

fn main() -> ExitCode {
    match execute() {
        Ok(code) => code,
        Err(error) => {
            eprintln!("lob_experiment: {error}");
            ExitCode::from(2)
        }
    }
}

fn usage() {
    println!(
        "lob_experiment --data-root <stock_l2> --output <report.json> \
         [--dates 20170106,20251231,20260724] [--symbols 000001.SZ,600000.SH] [--strict]\n\
         Reads full selected members; all three sample epochs and both symbols are defaults.\n\
         Exit 0: complete report produced. Exit 1 with --strict: inconsistent or unavailable.\n\
         Exit 2: invalid input or processing error. Provider hypotheses are not certified."
    );
}

fn options() -> Result<Option<Options>, String> {
    let mut data_root = std::env::var_os("ALFARS_LOB_DATA_ROOT").map(PathBuf::from);
    let mut output = None;
    let mut dates = DATES.iter().map(|s| (*s).to_owned()).collect();
    let mut symbols = vec!["000001.SZ".to_owned(), "600000.SH".to_owned()];
    let mut strict = false;
    let mut args = std::env::args().skip(1);
    let mut seen = BTreeSet::new();
    while let Some(arg) = args.next() {
        if arg == "--help" || arg == "-h" {
            usage();
            return Ok(None);
        }
        if !seen.insert(arg.clone()) {
            return Err(format!("duplicate option {arg}"));
        }
        if arg == "--strict" {
            strict = true;
            continue;
        }
        if !matches!(
            arg.as_str(),
            "--data-root" | "--output" | "--dates" | "--symbols"
        ) {
            return Err(format!("unknown option {arg}"));
        }
        let value = args
            .next()
            .ok_or_else(|| format!("missing value for {arg}"))?;
        match arg.as_str() {
            "--data-root" => data_root = Some(PathBuf::from(value)),
            "--output" => output = Some(PathBuf::from(value)),
            "--dates" => dates = selection(&value)?,
            "--symbols" => symbols = selection(&value)?,
            _ => unreachable!("option was checked"),
        }
    }
    for date in &dates {
        if !DATES.contains(&date.as_str()) {
            return Err(format!(
                "date {date:?} is outside the reviewed three-epoch profile"
            ));
        }
    }
    for symbol in &symbols {
        let bytes = symbol.as_bytes();
        if bytes.len() != 9
            || !bytes[..6].iter().all(u8::is_ascii_digit)
            || !(symbol.ends_with(".SZ") || symbol.ends_with(".SH"))
        {
            return Err(format!("invalid CN symbol {symbol:?}"));
        }
    }
    let output = output.ok_or("--output is required")?;
    if output.extension().and_then(|s| s.to_str()) != Some("json") {
        return Err("--output must name a .json report".into());
    }
    Ok(Some(Options {
        data_root: data_root.ok_or("--data-root or ALFARS_LOB_DATA_ROOT is required")?,
        output,
        dates,
        symbols,
        strict,
    }))
}

fn selection(value: &str) -> Result<Vec<String>, String> {
    let values: Vec<_> = value.split(',').map(|s| s.trim().to_owned()).collect();
    let unique: BTreeSet<_> = values.iter().collect();
    if values.iter().any(String::is_empty) || unique.len() != values.len() {
        return Err("selection must contain distinct nonempty values".into());
    }
    Ok(values)
}

fn interval(mut times: impl Iterator<Item = u32>) -> Option<[u32; 2]> {
    let first = times.next()?;
    Some(times.fold([first, first], |[start, end], at| {
        [start.min(at), end.max(at)]
    }))
}

fn execute() -> Result<ExitCode, Box<dyn std::error::Error>> {
    let Some(opts) = options().map_err(std::io::Error::other)? else {
        return Ok(ExitCode::SUCCESS);
    };
    let limits = ReadLimits::default();
    let experiment_limits = ExperimentLimits::default();
    let mut report = Report {
        schema_version: 2,
        profile_id: PROFILE_ID,
        algorithm: ALGORITHM,
        algorithm_sha256: format!("{:x}", Sha256::digest(ALGORITHM.as_bytes())),
        authority: "Experimental hypotheses; provider identity and status mappings unverified",
        coverage: "Full selected instrument/date members from each requested sample archive",
        price_unit: "integer 1e-4 CNY",
        quantity_unit: "integer shares",
        local_timezone: "Asia/Shanghai (UTC+08:00)",
        max_member_bytes: limits.max_member_bytes,
        max_member_rows: limits.max_member_rows,
        max_archive_members: limits.max_archive_members,
        max_examples_per_category: experiment_limits.examples_per_category,
        max_diagnostic_commands: experiment_limits.command_budget,
        max_prefix_comparisons: experiment_limits.max_prefix_comparisons,
        command_selection: COMMAND_SELECTION,
        invariants_ok: true,
        reconstruction_consistent: true,
        cases: Vec::new(),
    };
    for date_text in opts.dates {
        let date = Date::from_civil(
            date_text[..4].parse()?,
            date_text[4..6].parse()?,
            date_text[6..].parse()?,
        )
        .ok_or("invalid calendar date")?;
        let inventory = inventory_archive(&opts.data_root, date, limits)?;
        eprintln!("{date_text}: {} archive members", inventory.member_count());
        for symbol in &opts.symbols {
            let case = read_case(
                &inventory,
                CaseSelection {
                    date,
                    symbol: symbol.clone(),
                },
                limits,
            )?;
            let first = run_case(&case)?;
            let first_bytes = serde_json::to_vec(&first)?;
            let second_bytes = serde_json::to_vec(&run_case(&case)?)?;
            let deterministic = first_bytes == second_bytes;
            report.invariants_ok &= first.invariants_ok && deterministic;
            report.reconstruction_consistent &= first.reconstruction_consistent;
            eprintln!(
                "{date_text}/{symbol}: invariants={} reconstruction={} deterministic={deterministic}",
                first.invariants_ok, first.reconstruction_consistent
            );
            report.cases.push(ReportCase {
                date: date_text.clone(),
                symbol: symbol.clone(),
                archive_member_count: inventory.member_count(),
                order_rows: case.orders.as_ref().map(Vec::len),
                queue_rows: case.queues.as_ref().map(Vec::len),
                source_intervals_local_ms: BTreeMap::from([
                    (
                        "quote",
                        interval(case.quotes.iter().map(|r| r.meta.time_ms)),
                    ),
                    (
                        "order",
                        interval(case.orders.iter().flatten().map(|r| r.meta.time_ms)),
                    ),
                    (
                        "trade",
                        interval(case.trades.iter().map(|r| r.meta.time_ms)),
                    ),
                    (
                        "queue",
                        interval(case.queues.iter().flatten().map(|r| r.meta.time_ms)),
                    ),
                ]),
                members: case.members,
                deterministic,
                replay_sha256: format!("{:x}", Sha256::digest(&first_bytes)),
                outcome: first,
            });
        }
    }
    let parent = opts.output.parent().filter(|p| !p.as_os_str().is_empty());
    let directory = parent.unwrap_or_else(|| std::path::Path::new("."));
    std::fs::create_dir_all(directory)?;
    let mut pending = tempfile::NamedTempFile::new_in(directory)?;
    serde_json::to_writer_pretty(pending.as_file_mut(), &report)?;
    pending.write_all(b"\n")?;
    pending.as_file().sync_all()?;
    pending.persist(&opts.output)?;
    println!(
        "{} cases written to {}",
        report.cases.len(),
        opts.output.display()
    );
    Ok(ExitCode::from(u8::from(
        opts.strict && (!report.invariants_ok || !report.reconstruction_consistent),
    )))
}
