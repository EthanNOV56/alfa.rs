//! Real-corpus consumer of the CR-189 stateful engines.

use alfars_cli::lob_archive::{ReadLimits, inventory_archive, read_case};
use alfars_core::time::Date;
use alfars_executor::legacy::lob_experiment::corpus::CaseSelection;
use alfars_executor::legacy::lob_experiment::engine::{
    EngineAssumptions, EngineLimits, EngineProvenance, MatchingView, OrderBookReplay,
    ReconstructedBook, SnapshotMatchEngine,
};
use alfars_executor::legacy::lob_experiment::{
    COMMAND_SELECTION, MatchingReport, PROFILE_ID, ReconstructionReport, diagnostic_commands,
};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::PathBuf;
use std::process::ExitCode;

const ALGORITHM: &str = include_str!("../../../../docs/developer/reference/lob-experiment.md");

#[derive(Serialize)]
struct CaseResult {
    assumptions: EngineAssumptions,
    provenance: EngineProvenance,
    advances: usize,
    native_view: ReconstructedBook,
    native_report: ReconstructionReport,
    matching_view: MatchingView,
    matching_report: MatchingReport,
}

#[derive(Serialize)]
struct CoreReport {
    schema_version: u32,
    profile_id: &'static str,
    authority: &'static str,
    command_selection: &'static str,
    limits: EngineLimits,
    algorithm: &'static str,
    algorithm_sha256: String,
    cases: Vec<CaseResult>,
}

fn main() -> ExitCode {
    if let Err(error) = execute() {
        eprintln!("lob_core: {error}");
        return ExitCode::from(2);
    }
    ExitCode::SUCCESS
}

fn execute() -> Result<(), Box<dyn std::error::Error>> {
    let mut root = std::env::var_os("ALFARS_LOB_DATA_ROOT").map(PathBuf::from);
    let mut output = None;
    let mut args = std::env::args().skip(1);
    let mut seen = BTreeSet::new();
    while let Some(arg) = args.next() {
        if matches!(arg.as_str(), "--help" | "-h") {
            println!(
                "lob_core --data-root <stock_l2> --output <new-report.json>\nReplays all three reviewed epochs and both symbols through stateful engines.\nOutput must be new. Exit 0 means a report was produced, not complete reconstruction."
            );
            return Ok(());
        }
        if !matches!(arg.as_str(), "--data-root" | "--output") || !seen.insert(arg.clone()) {
            return Err(format!("unknown or duplicate option {arg}").into());
        }
        let value = args
            .next()
            .ok_or_else(|| format!("missing value for {arg}"))?;
        if arg == "--data-root" {
            root = Some(PathBuf::from(value));
        } else {
            output = Some(PathBuf::from(value));
        }
    }
    let root = root.ok_or("--data-root or ALFARS_LOB_DATA_ROOT is required")?;
    let output = output.ok_or("--output is required")?;
    if output.extension().and_then(|e| e.to_str()) != Some("json") || output.exists() {
        return Err("--output must name a new .json file".into());
    }
    let limits = EngineLimits::default();
    let mut report = CoreReport {
        schema_version: 1,
        profile_id: PROFILE_ID,
        authority: "Finite real-source experiment; assumptions unconfirmed by provider; no exchange-completeness or production-admission claim",
        command_selection: COMMAND_SELECTION,
        limits,
        algorithm: ALGORITHM,
        algorithm_sha256: format!("{:x}", Sha256::digest(ALGORITHM.as_bytes())),
        cases: Vec::new(),
    };
    for (year, month, day) in [(2017, 1, 6), (2025, 12, 31), (2026, 7, 24)] {
        let date = Date::from_civil(year, month, day).expect("fixed reviewed date");
        let read_limits = ReadLimits::default();
        let inventory = inventory_archive(&root, date, read_limits)?;
        for symbol in ["000001.SZ", "600000.SH"] {
            let case = read_case(
                &inventory,
                CaseSelection {
                    date,
                    symbol: symbol.into(),
                },
                read_limits,
            )?;
            let mut native = OrderBookReplay::try_new(&case, limits)?;
            let mut matcher = SnapshotMatchEngine::try_new(&case, limits)?;
            let commands = diagnostic_commands(&case, limits.command_budget)?;
            let end = case
                .quotes
                .iter()
                .map(|r| r.meta.at)
                .chain(case.orders.iter().flatten().map(|r| r.meta.at))
                .chain(case.trades.iter().map(|r| r.meta.at))
                .max()
                .expect("admitted quote product");
            let mut next_command = 0;
            let mut advances = 0;
            // Each boundary is genuine. Group closure remains the engines' duty.
            for at in case
                .quotes
                .iter()
                .step_by(97)
                .map(|r| r.meta.at)
                .chain(std::iter::once(end))
            {
                while next_command < commands.len() && commands[next_command].at <= at {
                    matcher.try_submit(commands[next_command].clone())?;
                    next_command += 1;
                }
                native.try_advance_to(at)?;
                matcher.try_advance_to(at)?;
                advances += 1;
            }
            if next_command != commands.len() {
                return Err("diagnostic command lies beyond the admitted source".into());
            }
            let native_view = native.try_view()?;
            let matching_view = matcher.try_view()?;
            eprintln!(
                "{year:04}{month:02}{day:02}/{symbol}: quality={:?}, violations={}, fills={}",
                native_view.quality.status,
                native_view.quality.observed_violations,
                matching_view.fill_count
            );
            let result = CaseResult {
                assumptions: native.assumptions().clone(),
                provenance: native.provenance().clone(),
                advances,
                native_view,
                native_report: native.try_finish()?,
                matching_view,
                matching_report: matcher.try_finish()?,
            };
            if !result.native_report.invariants_ok || !result.matching_report.invariants_ok {
                return Err("engine conservation invariant failed".into());
            }
            report.cases.push(result);
        }
    }
    let bytes = serde_json::to_vec_pretty(&report)?;
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output)?;
    file.write_all(&bytes)?;
    file.write_all(b"\n")?;
    file.sync_all()?;
    Ok(())
}
