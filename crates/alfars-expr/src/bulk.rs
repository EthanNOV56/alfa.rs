//! Development-scale comparison of the Rust evaluator with native-Python results.
//!
//! The accepted TuShare carrier is rebound through Data, each formula is
//! parsed and checked by the public Rust expression path, and the resulting
//! cells are compared against independently generated Python Parquet files.
//! This is intentionally a diagnostic surface rather than an acceptance or
//! factor-registration shortcut.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::ffi::OsString;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
#[cfg(unix)]
use std::os::unix::fs::MetadataExt;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use arrow::array::{Array, UInt8Array, UInt64Array};
use bytes::Bytes;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use alfars_contracts::market::missing::MissingReason;
use alfars_data::legacy::research::rebind_expr_corpus_carrier_for_diagnostics;

use super::error::FactorError;
use super::eval::{EvalEngine, ExprInput, Participation, PreparedEvalRequest};
use super::operator::OperatorRegistry;
use super::parser::parse_checked_program;
use super::registry::FactorId;

const RELATIVE_TOLERANCE: f64 = 1.0e-12;
const CANONICAL_NAN_BITS: u64 = 0x7ff8_0000_0000_0000;
const MAX_COMPARISON_WORKERS: usize = 3;
const BULK_SCHEMA_VERSION: u64 = 2;
const BULK_RESULT_SCHEMA: &str = "expr-bulk-result-v2";
const COMPARISON: &str = "missing-exact; finite exact-or-1e-12-relative-or-absolute";
const RESULT_LOGICAL_DOMAIN: &[u8] = b"alfars.expr-bulk-result.v2\0";
const EXPECTED_CASE_COUNT: usize = 284;
const EXPECTED_FAILURE_CASE_ID: &str =
    "case-v1-e1e55d011bc3468dc653eb1380dea603ea4e74b14dd00e9bcede47ceb9805c49";
const EXPECTED_DISPOSITIONS: [&str; 3] = ["runnable", "mechanical_dialect", "scalar_operator"];
const EXPECTED_PYTHON_DISTRIBUTIONS: [&str; 8] = [
    "charset-normalizer",
    "numpy",
    "pandas",
    "pyarrow",
    "python-dateutil",
    "pytz",
    "scipy",
    "six",
];
const PYTHON_SOURCE_PATHS: [&str; 6] = [
    "scripts/expr_corpus/__init__.py",
    "scripts/expr_corpus/formula_ast.py",
    "scripts/expr_corpus/lowering.py",
    "scripts/expr_corpus/models.py",
    "scripts/expr_corpus/protocol.py",
    "scripts/expr_corpus/run_bulk_oracle.py",
];
const ENVIRONMENT_SOURCE_PATHS: [&str; 2] = ["pyproject.toml", "uv.lock"];

#[derive(Debug)]
struct Cli {
    manifest: PathBuf,
    contract: PathBuf,
    python_run: PathBuf,
    report: PathBuf,
    mismatches: Option<PathBuf>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct BulkRoster {
    schema_version: u64,
    cases: Vec<BulkCase>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct BulkCase {
    ordinal: u64,
    case_id: String,
    formula: String,
    fields: Vec<String>,
    result: String,
    receipt: String,
    source_file: String,
    source_start_byte: u64,
    source_end_byte: u64,
    formula_sha256: String,
    lowering_sha256: String,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct BulkFailures {
    schema_version: u64,
    cases: Vec<BulkFailure>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct BulkFailure {
    ordinal: u64,
    case_id: String,
    code: String,
    detail: String,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
struct FileReference {
    path: String,
    byte_length: u64,
    sha256: String,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct CarrierProduct {
    role: String,
    relative_path: String,
    schema_id: String,
    row_count: u64,
    byte_length: u64,
    byte_sha256: String,
    logical_sha256: String,
}

#[derive(Debug, Deserialize)]
struct CarrierManifestProductRoster {
    products: Vec<CarrierProduct>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct CarrierBinding {
    root: String,
    manifest: FileReference,
    contract: FileReference,
    date_count: u64,
    symbol_count: u64,
    dense_row_count: u64,
    products: Vec<CarrierProduct>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct BulkIntent {
    run_identity: String,
    schema_version: u64,
    comparison: String,
    relative_tolerance: f64,
    repository_root: String,
    corpus_root: String,
    dispositions: Vec<String>,
    python_version: String,
    dependencies: BTreeMap<String, String>,
    python_runtime: PythonRuntimeIdentity,
    environment_sources: Vec<FileReference>,
    catalog: FileReference,
    carrier: CarrierBinding,
    python_sources: Vec<FileReference>,
    rust_sources: Vec<FileReference>,
    corpus_sources: Vec<FileReference>,
    cases: FileReference,
    case_count: usize,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct AbsoluteFileReference {
    path: String,
    byte_length: u64,
    sha256: String,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct InstalledDistributionFingerprint {
    name: String,
    version: String,
    file_count: u64,
    byte_length: u64,
    fingerprint: String,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PythonRuntimeIdentity {
    implementation: String,
    cache_tag: String,
    platform: String,
    executable: AbsoluteFileReference,
    distributions: Vec<InstalledDistributionFingerprint>,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
struct ProductDescriptor {
    relative_path: String,
    byte_length: u64,
    sha256: String,
    logical_sha256: String,
    row_count: u64,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
struct ProductReceipt {
    schema_version: u64,
    run_identity: String,
    ordinal: u64,
    case_id: String,
    formula_sha256: String,
    lowering_sha256: String,
    product: ProductDescriptor,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PythonBulkRun {
    schema_version: u64,
    run_identity: String,
    comparison: String,
    relative_tolerance: f64,
    intent: FileReference,
    cases: FileReference,
    failures: FileReference,
    case_count: usize,
    product_count: usize,
    failure_count: usize,
    products: Vec<ProductReceipt>,
}

#[derive(Debug)]
struct AuthenticatedBulkRun {
    root: PathBuf,
    run_reference: FileReference,
    run_identity: String,
    roster: BulkRoster,
    failures: BulkFailures,
    products: HashMap<String, ProductReceipt>,
}

#[derive(Debug)]
struct AuthenticatedCarrierFiles {
    manifest: Vec<u8>,
    contract: Vec<u8>,
    products: Vec<(String, Vec<u8>)>,
}

#[derive(Debug)]
struct MaterializedCarrierSnapshot {
    _directory: tempfile::TempDir,
    manifest: PathBuf,
    contract: PathBuf,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct BulkReport {
    schema_version: u64,
    run_identity: String,
    python_run: FileReference,
    comparison: String,
    relative_tolerance: f64,
    case_count: usize,
    cell_count: u64,
    finite_exact_count: u64,
    finite_tolerance_count: u64,
    missing_mismatch_count: u64,
    finite_mismatch_count: u64,
    cases: Vec<CaseReport>,
}

#[derive(Debug, Serialize)]
struct BulkErrorReport {
    schema_version: u64,
    run_identity: String,
    python_run: FileReference,
    verified_error_count: usize,
    cases: Vec<BulkVerifiedError>,
}

#[derive(Debug, Serialize)]
struct BulkVerifiedError {
    ordinal: u64,
    case_id: String,
    python_code: String,
    python_detail: String,
    rust_detail: String,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct CaseReport {
    ordinal: u64,
    case_id: String,
    cells: u64,
    finite_exact: u64,
    finite_tolerance: u64,
    missing_mismatches: u64,
    finite_mismatches: u64,
    first_mismatch: Option<String>,
}

fn contract_error(detail: impl Into<String>) -> FactorError {
    FactorError::ContractViolation {
        detail: detail.into(),
    }
}

fn io_error(operation: &str, error: std::io::Error) -> FactorError {
    contract_error(format!("{operation}: {error}"))
}

fn valid_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn direct_file_bytes(path: &Path, label: &str) -> Result<Vec<u8>, FactorError> {
    let binding_before =
        fs::symlink_metadata(path).map_err(|error| io_error(&format!("inspect {label}"), error))?;
    if binding_before.file_type().is_symlink() || !binding_before.is_file() {
        return Err(contract_error(format!(
            "{label} is not a direct regular file"
        )));
    }
    let mut file = File::open(path).map_err(|error| io_error(&format!("open {label}"), error))?;
    let before = file
        .metadata()
        .map_err(|error| io_error(&format!("inspect opened {label}"), error))?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)
        .map_err(|error| io_error(&format!("read {label}"), error))?;
    let after = file
        .metadata()
        .map_err(|error| io_error(&format!("reinspect opened {label}"), error))?;
    let binding_after = fs::symlink_metadata(path)
        .map_err(|error| io_error(&format!("reinspect {label}"), error))?;
    if binding_after.file_type().is_symlink()
        || !binding_after.is_file()
        || before.len() != after.len()
        || before.modified().ok() != after.modified().ok()
    {
        return Err(contract_error(format!("{label} changed while being read")));
    }
    #[cfg(unix)]
    if before.dev() != after.dev()
        || before.ino() != after.ino()
        || before.nlink() != 1
        || after.nlink() != 1
        || binding_before.dev() != before.dev()
        || binding_before.ino() != before.ino()
        || binding_after.dev() != before.dev()
        || binding_after.ino() != before.ino()
    {
        return Err(contract_error(format!(
            "{label} binding or link count changed while being read"
        )));
    }
    Ok(bytes)
}

fn read_bound_file(
    root: &Path,
    reference: &FileReference,
    label: &str,
) -> Result<(PathBuf, Vec<u8>), FactorError> {
    if !valid_sha256(&reference.sha256) {
        return Err(contract_error(format!("{label} has an invalid SHA-256")));
    }
    let path = root.join(checked_relative_path(&reference.path)?);
    let bytes = direct_file_bytes(&path, label)?;
    if bytes.len() as u64 != reference.byte_length || sha256_hex(&bytes) != reference.sha256 {
        return Err(contract_error(format!(
            "{label} differs from its bound bytes"
        )));
    }
    Ok((path, bytes))
}

fn validate_source_references(
    root: &Path,
    references: &[FileReference],
    expected: &[&str],
    label: &str,
) -> Result<(), FactorError> {
    let actual = references
        .iter()
        .map(|reference| reference.path.as_str())
        .collect::<Vec<_>>();
    if actual != expected {
        return Err(contract_error(format!("{label} source roster differs")));
    }
    for (index, reference) in references.iter().enumerate() {
        read_bound_file(root, reference, &format!("{label} source {index}"))?;
    }
    Ok(())
}

fn validate_python_runtime(
    runtime: &PythonRuntimeIdentity,
    dependencies: &BTreeMap<String, String>,
) -> Result<(), FactorError> {
    if runtime.implementation != "cpython"
        || runtime.cache_tag.is_empty()
        || runtime.platform.is_empty()
        || runtime.distributions.len() != dependencies.len()
    {
        return Err(contract_error("Python runtime identity is invalid"));
    }
    let executable = Path::new(&runtime.executable.path);
    let executable_bytes = if executable.is_absolute() {
        direct_file_bytes(executable, "Python interpreter")?
    } else {
        return Err(contract_error("Python interpreter path is not absolute"));
    };
    if !valid_sha256(&runtime.executable.sha256)
        || executable_bytes.len() as u64 != runtime.executable.byte_length
        || sha256_hex(&executable_bytes) != runtime.executable.sha256
    {
        return Err(contract_error("Python interpreter identity is invalid"));
    }
    for (distribution, (name, version)) in runtime.distributions.iter().zip(dependencies) {
        if distribution.name != *name
            || distribution.version != *version
            || distribution.file_count == 0
            || distribution.byte_length == 0
            || !valid_sha256(&distribution.fingerprint)
        {
            return Err(contract_error(
                "Python installed distribution identity is invalid",
            ));
        }
    }
    Ok(())
}

fn collect_rust_sources(
    repository_root: &Path,
    directory: &Path,
    output: &mut Vec<String>,
) -> Result<(), FactorError> {
    for entry in fs::read_dir(directory)
        .map_err(|error| io_error("enumerate Rust source directory", error))?
    {
        let entry = entry.map_err(|error| io_error("read Rust source entry", error))?;
        let path = entry.path();
        let metadata = fs::symlink_metadata(&path)
            .map_err(|error| io_error("inspect Rust source entry", error))?;
        if metadata.file_type().is_symlink() {
            return Err(contract_error("Rust source tree contains a symlink"));
        }
        if metadata.is_dir() {
            collect_rust_sources(repository_root, &path, output)?;
        } else if metadata.is_file()
            && path.extension().and_then(|value| value.to_str()) == Some("rs")
        {
            output.push(
                path.strip_prefix(repository_root)
                    .map_err(|_| contract_error("Rust source escaped the repository"))?
                    .to_str()
                    .ok_or_else(|| contract_error("Rust source path is not UTF-8"))?
                    .replace('\\', "/"),
            );
        }
    }
    Ok(())
}

fn expected_rust_source_paths(repository_root: &Path) -> Result<Vec<String>, FactorError> {
    let mut paths = vec![
        "Cargo.lock".to_string(),
        "Cargo.toml".to_string(),
        "build.rs".to_string(),
        "examples/configs/config.example.toml".to_string(),
    ];
    collect_rust_sources(repository_root, &repository_root.join("src"), &mut paths)?;
    paths.sort_by(|left, right| left.as_bytes().cmp(right.as_bytes()));
    paths.dedup();
    Ok(paths)
}

fn parse_cli(args: Vec<OsString>) -> Result<Cli, FactorError> {
    if !(4..=5).contains(&args.len()) {
        return Err(contract_error(
            "usage: expr_bulk_compare <carrier-manifest> <contract> <python-bulk-run.json> <report.json> [prior-report.json]",
        ));
    }
    Ok(Cli {
        manifest: PathBuf::from(&args[0]),
        contract: PathBuf::from(&args[1]),
        python_run: PathBuf::from(&args[2]),
        report: PathBuf::from(&args[3]),
        mismatches: args.get(4).map(PathBuf::from),
    })
}

fn mismatch_case_ids(
    path: Option<&Path>,
    known: &HashSet<&str>,
    run_identity: &str,
) -> Result<Option<HashSet<String>>, FactorError> {
    let Some(path) = path else {
        return Ok(None);
    };
    let bytes = fs::read(path).map_err(|error| io_error("read prior bulk report", error))?;
    let report: BulkReport = serde_json::from_slice(&bytes)
        .map_err(|error| contract_error(format!("decode prior bulk report: {error}")))?;
    if report.schema_version != BULK_SCHEMA_VERSION || report.run_identity != run_identity {
        return Err(contract_error("prior bulk report schema is not bulk-v2"));
    }
    let selected = report
        .cases
        .into_iter()
        .filter(|case| case.missing_mismatches != 0 || case.finite_mismatches != 0)
        .map(|case| case.case_id)
        .collect::<HashSet<_>>();
    if selected.is_empty()
        || selected
            .iter()
            .any(|case_id| !known.contains(case_id.as_str()))
    {
        return Err(contract_error(
            "prior bulk report has no mismatches or references an unknown case",
        ));
    }
    Ok(Some(selected))
}

fn read_roster(path: &Path) -> Result<BulkRoster, FactorError> {
    let bytes = direct_file_bytes(path, "bulk case roster")?;
    decode_roster(&bytes)
}

fn decode_roster(bytes: &[u8]) -> Result<BulkRoster, FactorError> {
    let roster: BulkRoster =
        serde_json::from_slice(bytes).map_err(|error| contract_error(error.to_string()))?;
    if roster.schema_version != BULK_SCHEMA_VERSION || roster.cases.is_empty() {
        return Err(contract_error("bulk case roster schema/cohort is invalid"));
    }
    let mut ids = HashSet::new();
    for (ordinal, case) in roster.cases.iter().enumerate() {
        if case.ordinal != ordinal as u64
            || case.case_id.is_empty()
            || case.formula.trim().is_empty()
            || case.fields.is_empty()
            || !valid_sha256(&case.formula_sha256)
            || !valid_sha256(&case.lowering_sha256)
            || !ids.insert(case.case_id.as_str())
        {
            return Err(contract_error("bulk case roster identity/order is invalid"));
        }
        let mut prior = None;
        for field in &case.fields {
            if field.is_empty()
                || prior.is_some_and(|value: &String| value.as_bytes() >= field.as_bytes())
            {
                return Err(contract_error("bulk case field roster is not canonical"));
            }
            prior = Some(field);
        }
        checked_relative_path(&case.result)?;
        checked_relative_path(&case.receipt)?;
        checked_relative_path(&case.source_file)?;
        if case.source_start_byte >= case.source_end_byte
            || format!("{:x}", Sha256::digest(case.formula.as_bytes())) != case.formula_sha256
        {
            return Err(contract_error(
                "bulk case source bounds or formula digest is invalid",
            ));
        }
    }
    Ok(roster)
}

fn decode_failures(bytes: &[u8], roster: &BulkRoster) -> Result<BulkFailures, FactorError> {
    let failures: BulkFailures = serde_json::from_slice(bytes)
        .map_err(|error| contract_error(format!("decode Python failure roster: {error}")))?;
    if failures.schema_version != BULK_SCHEMA_VERSION
        || failures.cases.len() != 1
        || failures.cases[0].case_id != EXPECTED_FAILURE_CASE_ID
        || failures.cases[0].code != "oracle_numerical"
    {
        return Err(contract_error(
            "Python failure roster schema/cohort is invalid",
        ));
    }
    let mut ids = HashSet::new();
    for failure in &failures.cases {
        let Some(case) = usize::try_from(failure.ordinal)
            .ok()
            .and_then(|ordinal| roster.cases.get(ordinal))
        else {
            return Err(contract_error(
                "Python failure ordinal is outside the bulk roster",
            ));
        };
        if case.case_id != failure.case_id
            || failure.code != "oracle_numerical"
            || failure.detail.is_empty()
            || !ids.insert(failure.case_id.as_str())
        {
            return Err(contract_error("Python failure identity/type is invalid"));
        }
    }
    Ok(failures)
}

fn validate_catalog_roster(bytes: &[u8], roster: &BulkRoster) -> Result<(), FactorError> {
    let mut reader = csv::ReaderBuilder::new()
        .delimiter(b'\t')
        .has_headers(true)
        .flexible(false)
        .from_reader(bytes);
    let headers = reader
        .headers()
        .map_err(|error| contract_error(format!("read factor catalog header: {error}")))?
        .clone();
    let column = |name: &str| {
        headers
            .iter()
            .position(|value| value == name)
            .ok_or_else(|| contract_error(format!("factor catalog lacks {name:?}")))
    };
    let case_id = column("case_id")?;
    let disposition = column("primary_disposition")?;
    let frequency = column("frequency_class")?;
    let unified_available = column("unified_available")?;
    let source_file = column("unified_source_file")?;
    let source_start = column("unified_start_byte")?;
    let source_end = column("unified_end_byte")?;
    let unified_sha256 = column("unified_sha256")?;
    let ambiguity_columns = [
        column("authority_ambiguous")?,
        column("unified_ambiguous")?,
        column("frequency_ambiguous")?,
        column("field_ambiguous")?,
        column("operator_ambiguous")?,
    ];
    let supported = EXPECTED_DISPOSITIONS.into_iter().collect::<HashSet<_>>();
    let mut selected = Vec::new();
    for row in reader.records() {
        let row =
            row.map_err(|error| contract_error(format!("read factor catalog row: {error}")))?;
        if supported.contains(row.get(disposition).unwrap_or_default())
            && row.get(frequency) == Some("D1")
            && row.get(unified_available) == Some("true")
            && ambiguity_columns
                .iter()
                .all(|index| row.get(*index) == Some("false"))
        {
            selected.push((
                row.get(case_id).unwrap_or_default().to_string(),
                row.get(source_file).unwrap_or_default().to_string(),
                row.get(source_start)
                    .unwrap_or_default()
                    .parse::<u64>()
                    .map_err(|error| {
                        contract_error(format!("parse catalog source start: {error}"))
                    })?,
                row.get(source_end)
                    .unwrap_or_default()
                    .parse::<u64>()
                    .map_err(|error| {
                        contract_error(format!("parse catalog source end: {error}"))
                    })?,
                row.get(unified_sha256).unwrap_or_default().to_string(),
            ));
        }
    }
    selected.sort_by(|left, right| left.0.as_bytes().cmp(right.0.as_bytes()));
    if selected.len() != EXPECTED_CASE_COUNT || selected.len() != roster.cases.len() {
        return Err(contract_error(
            "factor catalog does not select the complete supported cohort",
        ));
    }
    for (case, (id, source, start, end, digest)) in roster.cases.iter().zip(selected) {
        if case.case_id != id
            || case.source_file != source
            || case.source_start_byte != start
            || case.source_end_byte != end
            || case.formula_sha256 != digest
        {
            return Err(contract_error(
                "bulk case roster differs from the selected factor catalog rows",
            ));
        }
    }
    Ok(())
}

fn checked_relative_path(value: &str) -> Result<PathBuf, FactorError> {
    let path = Path::new(value);
    if path.as_os_str().is_empty()
        || path.is_absolute()
        || path
            .components()
            .any(|component| !matches!(component, Component::Normal(_)))
    {
        return Err(contract_error(
            "bulk result path is not a normalized relative path",
        ));
    }
    Ok(path.to_path_buf())
}

fn same_file_path(left: &Path, right: &Path, label: &str) -> Result<(), FactorError> {
    let left =
        fs::canonicalize(left).map_err(|error| io_error(&format!("resolve {label}"), error))?;
    let right = fs::canonicalize(right)
        .map_err(|error| io_error(&format!("resolve bound {label}"), error))?;
    if left != right {
        return Err(contract_error(format!(
            "{label} path differs from the Python run"
        )));
    }
    Ok(())
}

fn validate_intent_identity(bytes: &[u8], intent: &BulkIntent) -> Result<(), FactorError> {
    if !valid_sha256(&intent.run_identity) {
        return Err(contract_error("bulk run identity is not a SHA-256"));
    }
    let mut value: serde_json::Value = serde_json::from_slice(bytes)
        .map_err(|error| contract_error(format!("decode bulk intent identity: {error}")))?;
    let object = value
        .as_object_mut()
        .ok_or_else(|| contract_error("bulk intent root is not an object"))?;
    object
        .remove("run_identity")
        .ok_or_else(|| contract_error("bulk intent run_identity is absent"))?;
    let mut canonical = serde_json::to_vec(&value)
        .map_err(|error| contract_error(format!("encode bulk intent identity: {error}")))?;
    canonical.push(b'\n');
    if sha256_hex(&canonical) != intent.run_identity {
        return Err(contract_error(
            "bulk run identity does not match its canonical intent",
        ));
    }
    Ok(())
}

fn validate_carrier_binding(
    binding: &CarrierBinding,
    repository_root: &Path,
    manifest: &Path,
    contract: &Path,
) -> Result<AuthenticatedCarrierFiles, FactorError> {
    let carrier_root = Path::new(&binding.root);
    if !carrier_root.is_absolute()
        || binding.date_count == 0
        || binding.symbol_count == 0
        || binding
            .date_count
            .checked_mul(binding.symbol_count)
            .is_none_or(|rows| rows != binding.dense_row_count)
    {
        return Err(contract_error("bulk carrier root/dimensions are invalid"));
    }
    let (bound_manifest, manifest_bytes) =
        read_bound_file(carrier_root, &binding.manifest, "carrier manifest")?;
    let (bound_contract, contract_bytes) =
        read_bound_file(repository_root, &binding.contract, "corpus contract")?;
    same_file_path(manifest, &bound_manifest, "carrier manifest")?;
    same_file_path(contract, &bound_contract, "corpus contract")?;
    let manifest_text = std::str::from_utf8(&manifest_bytes)
        .map_err(|error| contract_error(format!("carrier manifest is not UTF-8: {error}")))?;
    let manifest_products: CarrierManifestProductRoster = toml::from_str(manifest_text)
        .map_err(|error| contract_error(format!("decode carrier product roster: {error}")))?;
    if manifest_products.products != binding.products {
        return Err(contract_error(
            "bulk carrier products differ from the bound carrier manifest",
        ));
    }
    let expected = [
        ("date_axis", binding.date_count),
        ("instrument_axis", binding.symbol_count),
        ("panel_input_lineage", binding.symbol_count),
        ("daily_carrier", binding.dense_row_count),
        ("panel_marks", 0),
    ];
    if binding.products.len() != expected.len() {
        return Err(contract_error("bulk carrier product roster is incomplete"));
    }
    let mut product_bytes = Vec::with_capacity(expected.len());
    for (product, (role, rows)) in binding.products.iter().zip(expected) {
        if product.role != role
            || product.row_count != rows
            || product.schema_id.is_empty()
            || !valid_sha256(&product.byte_sha256)
            || !valid_sha256(&product.logical_sha256)
        {
            return Err(contract_error("bulk carrier product identity is invalid"));
        }
        let reference = FileReference {
            path: product.relative_path.clone(),
            byte_length: product.byte_length,
            sha256: product.byte_sha256.clone(),
        };
        let (_, bytes) = read_bound_file(carrier_root, &reference, &format!("carrier {role}"))?;
        product_bytes.push((product.relative_path.clone(), bytes));
    }
    Ok(AuthenticatedCarrierFiles {
        manifest: manifest_bytes,
        contract: contract_bytes,
        products: product_bytes,
    })
}

fn write_snapshot_file(path: &Path, bytes: &[u8], label: &str) -> Result<(), FactorError> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|error| io_error(&format!("create {label} parent"), error))?;
    }
    let mut output = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(path)
        .map_err(|error| io_error(&format!("create {label}"), error))?;
    output
        .write_all(bytes)
        .map_err(|error| io_error(&format!("write {label}"), error))?;
    output
        .sync_all()
        .map_err(|error| io_error(&format!("fsync {label}"), error))?;
    Ok(())
}

fn materialize_carrier_snapshot(
    files: AuthenticatedCarrierFiles,
) -> Result<MaterializedCarrierSnapshot, FactorError> {
    let directory = tempfile::Builder::new()
        .prefix("expr-bulk-carrier-")
        .tempdir()
        .map_err(|error| io_error("create authenticated carrier snapshot", error))?;
    let carrier_root = directory.path().join("accepted");
    fs::create_dir(&carrier_root)
        .map_err(|error| io_error("create authenticated carrier root", error))?;
    let manifest = carrier_root.join("carrier_run_v1.toml");
    write_snapshot_file(&manifest, &files.manifest, "carrier manifest snapshot")?;
    for (relative, bytes) in files.products {
        let path = carrier_root.join(checked_relative_path(&relative)?);
        write_snapshot_file(&path, &bytes, "carrier product snapshot")?;
    }
    let contract = directory.path().join("corpus_contract.toml");
    write_snapshot_file(&contract, &files.contract, "corpus contract snapshot")?;
    alfars_persistence::corpus_fs::sync_directory(&carrier_root)
        .map_err(|error| io_error("fsync authenticated carrier root", error))?;
    alfars_persistence::corpus_fs::sync_directory(directory.path())
        .map_err(|error| io_error("fsync authenticated carrier snapshot", error))?;
    Ok(MaterializedCarrierSnapshot {
        _directory: directory,
        manifest,
        contract,
    })
}

fn read_authenticated_run(
    path: &Path,
    manifest: &Path,
    contract: &Path,
) -> Result<(AuthenticatedBulkRun, AuthenticatedCarrierFiles), FactorError> {
    let run_bytes = direct_file_bytes(path, "Python bulk run manifest")?;
    let run: PythonBulkRun = serde_json::from_slice(&run_bytes)
        .map_err(|error| contract_error(format!("decode Python bulk run manifest: {error}")))?;
    if run.schema_version != BULK_SCHEMA_VERSION
        || run.comparison != COMPARISON
        || run.relative_tolerance.to_bits() != RELATIVE_TOLERANCE.to_bits()
        || !valid_sha256(&run.run_identity)
        || run.case_count != EXPECTED_CASE_COUNT
        || run.product_count != EXPECTED_CASE_COUNT - 1
        || run.failure_count != 1
        || run.product_count + run.failure_count != run.case_count
        || run.product_count != run.products.len()
    {
        return Err(contract_error("Python bulk run header/counts are invalid"));
    }
    let root = path
        .parent()
        .ok_or_else(|| contract_error("Python bulk run has no parent"))?
        .to_path_buf();
    let run_name = path
        .file_name()
        .and_then(|value| value.to_str())
        .ok_or_else(|| contract_error("Python bulk run filename is not UTF-8"))?;
    let run_reference = FileReference {
        path: run_name.to_string(),
        byte_length: run_bytes.len() as u64,
        sha256: sha256_hex(&run_bytes),
    };
    let (_, intent_bytes) = read_bound_file(&root, &run.intent, "bulk run intent")?;
    let intent: BulkIntent = serde_json::from_slice(&intent_bytes)
        .map_err(|error| contract_error(format!("decode bulk run intent: {error}")))?;
    validate_intent_identity(&intent_bytes, &intent)?;
    if intent.schema_version != BULK_SCHEMA_VERSION
        || intent.run_identity != run.run_identity
        || intent.comparison != COMPARISON
        || intent.relative_tolerance.to_bits() != RELATIVE_TOLERANCE.to_bits()
        || intent.case_count != EXPECTED_CASE_COUNT
        || intent.dispositions != EXPECTED_DISPOSITIONS
        || intent.python_version.is_empty()
        || intent
            .dependencies
            .keys()
            .map(String::as_str)
            .collect::<Vec<_>>()
            != EXPECTED_PYTHON_DISTRIBUTIONS
    {
        return Err(contract_error("bulk run intent profile is invalid"));
    }
    let repository_root = Path::new(&intent.repository_root);
    let corpus_root = Path::new(&intent.corpus_root);
    if repository_root != Path::new(env!("CARGO_MANIFEST_DIR")) || !corpus_root.is_absolute() {
        return Err(contract_error("bulk run source roots are not absolute"));
    }
    validate_python_runtime(&intent.python_runtime, &intent.dependencies)?;
    validate_source_references(
        repository_root,
        &intent.environment_sources,
        &ENVIRONMENT_SOURCE_PATHS,
        "Python environment",
    )?;
    validate_source_references(
        repository_root,
        &intent.python_sources,
        &PYTHON_SOURCE_PATHS,
        "Python",
    )?;
    let rust_source_paths = expected_rust_source_paths(repository_root)?;
    let rust_source_path_refs = rust_source_paths
        .iter()
        .map(String::as_str)
        .collect::<Vec<_>>();
    validate_source_references(
        repository_root,
        &intent.rust_sources,
        &rust_source_path_refs,
        "Rust",
    )?;
    let (_, catalog_bytes) = read_bound_file(repository_root, &intent.catalog, "factor catalog")?;
    let carrier_files =
        validate_carrier_binding(&intent.carrier, repository_root, manifest, contract)?;
    if intent.cases != run.cases {
        return Err(contract_error(
            "intent and final run bind different case rosters",
        ));
    }
    let (_, cases_bytes) = read_bound_file(&root, &run.cases, "bulk case roster")?;
    let roster = decode_roster(&cases_bytes)?;
    validate_catalog_roster(&catalog_bytes, &roster)?;
    if roster.cases.len() != EXPECTED_CASE_COUNT {
        return Err(contract_error(
            "bulk case roster is not the full supported cohort",
        ));
    }
    let (_, failure_bytes) = read_bound_file(&root, &run.failures, "bulk failure roster")?;
    let failures = decode_failures(&failure_bytes, &roster)?;
    if failures.cases.len() != run.failure_count {
        return Err(contract_error("bulk failure count differs from its roster"));
    }
    let expected_corpus_paths = roster
        .cases
        .iter()
        .map(|case| case.source_file.as_str())
        .collect::<HashSet<_>>();
    let actual_corpus_paths = intent
        .corpus_sources
        .iter()
        .map(|reference| reference.path.as_str())
        .collect::<HashSet<_>>();
    if expected_corpus_paths != actual_corpus_paths
        || intent.corpus_sources.len() != expected_corpus_paths.len()
    {
        return Err(contract_error(
            "bulk corpus source roster differs from its cases",
        ));
    }
    let mut corpus_bytes = HashMap::new();
    for reference in &intent.corpus_sources {
        let (_, bytes) = read_bound_file(corpus_root, reference, "corpus source")?;
        corpus_bytes.insert(reference.path.as_str(), bytes);
    }
    for case in &roster.cases {
        let source = corpus_bytes
            .get(case.source_file.as_str())
            .ok_or_else(|| contract_error("bulk case source is absent"))?;
        let start = usize::try_from(case.source_start_byte)
            .map_err(|_| contract_error("bulk case source start does not fit usize"))?;
        let end = usize::try_from(case.source_end_byte)
            .map_err(|_| contract_error("bulk case source end does not fit usize"))?;
        if end > source.len()
            || start >= end
            || source.get(start..end) != Some(case.formula.as_bytes())
        {
            return Err(contract_error(
                "bulk case formula differs from its source span",
            ));
        }
    }
    let failure_ids = failures
        .cases
        .iter()
        .map(|failure| failure.case_id.as_str())
        .collect::<HashSet<_>>();
    let mut products = HashMap::new();
    for receipt in run.products {
        let case = usize::try_from(receipt.ordinal)
            .ok()
            .and_then(|ordinal| roster.cases.get(ordinal))
            .ok_or_else(|| contract_error("bulk product ordinal is outside the roster"))?;
        if receipt.schema_version != BULK_SCHEMA_VERSION
            || receipt.run_identity != run.run_identity
            || receipt.case_id != case.case_id
            || receipt.formula_sha256 != case.formula_sha256
            || receipt.lowering_sha256 != case.lowering_sha256
            || receipt.product.relative_path != case.result
            || receipt.product.row_count != intent.carrier.dense_row_count
            || !valid_sha256(&receipt.product.sha256)
            || !valid_sha256(&receipt.product.logical_sha256)
            || failure_ids.contains(receipt.case_id.as_str())
            || products
                .insert(receipt.case_id.clone(), receipt.clone())
                .is_some()
        {
            return Err(contract_error("bulk product receipt identity is invalid"));
        }
        let receipt_path = root.join(checked_relative_path(&case.receipt)?);
        let receipt_bytes = direct_file_bytes(&receipt_path, "bulk product receipt")?;
        let disk_receipt: ProductReceipt = serde_json::from_slice(&receipt_bytes)
            .map_err(|error| contract_error(format!("decode bulk product receipt: {error}")))?;
        if disk_receipt != receipt {
            return Err(contract_error(
                "bulk product receipt differs from the final run manifest",
            ));
        }
    }
    if products.len() != run.product_count
        || roster.cases.iter().any(|case| {
            failure_ids.contains(case.case_id.as_str()) == products.contains_key(&case.case_id)
        })
    {
        return Err(contract_error(
            "bulk products and failures do not partition the case roster",
        ));
    }
    Ok((
        AuthenticatedBulkRun {
            root,
            run_reference,
            run_identity: run.run_identity,
            roster,
            failures,
            products,
        },
        carrier_files,
    ))
}

fn missing_code(reason: &Option<MissingReason>) -> u8 {
    match reason {
        None => 0,
        Some(MissingReason::Missing) => 1,
        Some(MissingReason::NotTradable) => 2,
        Some(MissingReason::Zero) => 3,
        Some(MissingReason::NotInUniverse) => 4,
    }
}

fn compare_case(
    case: &BulkCase,
    result_root: &Path,
    receipt: &ProductReceipt,
    run_identity: &str,
    value: &super::eval::FactorValue,
) -> Result<CaseReport, FactorError> {
    let result_path = result_root.join(checked_relative_path(&case.result)?);
    let product_bytes = direct_file_bytes(&result_path, "Python result")?;
    if product_bytes.len() as u64 != receipt.product.byte_length
        || sha256_hex(&product_bytes) != receipt.product.sha256
    {
        return Err(contract_error(
            "Python result bytes differ from their receipt",
        ));
    }
    let builder = ParquetRecordBatchReaderBuilder::try_new(Bytes::from(product_bytes))
        .map_err(|error| contract_error(format!("open Python result Parquet: {error}")))?;
    let schema = builder.schema();
    if schema.fields().len() != 2
        || schema.field(0).name() != "f64_bits"
        || schema.field(1).name() != "missing_code"
        || schema.field(0).data_type() != &arrow::datatypes::DataType::UInt64
        || schema.field(1).data_type() != &arrow::datatypes::DataType::UInt8
        || schema.field(0).is_nullable()
        || schema.field(1).is_nullable()
        || schema.metadata().len() != 6
        || schema
            .metadata()
            .get("expr_bulk_schema")
            .map(String::as_str)
            != Some(BULK_RESULT_SCHEMA)
        || schema.metadata().get("run_identity").map(String::as_str) != Some(run_identity)
        || schema.metadata().get("ordinal").map(String::as_str)
            != Some(case.ordinal.to_string().as_str())
        || schema.metadata().get("case_id").map(String::as_str) != Some(case.case_id.as_str())
        || schema.metadata().get("formula_sha256").map(String::as_str)
            != Some(case.formula_sha256.as_str())
        || schema.metadata().get("lowering_sha256").map(String::as_str)
            != Some(case.lowering_sha256.as_str())
    {
        return Err(contract_error(
            "Python result schema differs from authenticated bulk-v2",
        ));
    }
    let mut reader = builder
        .with_batch_size(262_144)
        .build()
        .map_err(|error| contract_error(format!("build Python result reader: {error}")))?;
    let values = value.values();
    let missing = value.missing();
    if values.len() != missing.len() {
        return Err(contract_error(
            "Rust FactorValue value/missing lengths differ",
        ));
    }

    let mut offset = 0usize;
    let mut finite_exact = 0u64;
    let mut finite_tolerance = 0u64;
    let mut missing_mismatches = 0u64;
    let mut finite_mismatches = 0u64;
    let mut first_mismatch = None;
    let mut bits_digest = Sha256::new();
    let mut missing_digest = Sha256::new();
    for batch in &mut reader {
        let batch =
            batch.map_err(|error| contract_error(format!("read Python result batch: {error}")))?;
        if batch.num_columns() != 2
            || batch.column(0).null_count() != 0
            || batch.column(1).null_count() != 0
        {
            return Err(contract_error(
                "Python result batch has invalid columns/nulls",
            ));
        }
        let expected_bits = batch
            .column(0)
            .as_any()
            .downcast_ref::<UInt64Array>()
            .ok_or_else(|| contract_error("Python f64_bits column is not UInt64"))?;
        let expected_missing = batch
            .column(1)
            .as_any()
            .downcast_ref::<UInt8Array>()
            .ok_or_else(|| contract_error("Python missing_code column is not UInt8"))?;
        let mut encoded_bits = Vec::with_capacity(batch.num_rows() * 8);
        for value in expected_bits.values() {
            encoded_bits.extend_from_slice(&value.to_le_bytes());
        }
        bits_digest.update(&encoded_bits);
        missing_digest.update(expected_missing.values().as_ref());
        for index in 0..batch.num_rows() {
            let dense = offset + index;
            if dense >= values.len() {
                return Err(contract_error("Python result has more cells than Rust"));
            }
            let expected_code = expected_missing.value(index);
            if !matches!(expected_code, 0 | 1 | 4) {
                return Err(contract_error(
                    "Python result contains a forbidden source-specific missing code",
                ));
            }
            let actual_code = missing_code(&missing[dense]);
            if expected_code != actual_code {
                missing_mismatches += 1;
                first_mismatch.get_or_insert_with(|| {
                    format!(
                        "dense {dense}: Python missing {expected_code}, Rust missing {actual_code}"
                    )
                });
                continue;
            }
            let expected = expected_bits.value(index);
            if expected_code != 0 {
                if expected != CANONICAL_NAN_BITS || !values[dense].is_nan() {
                    missing_mismatches += 1;
                    first_mismatch.get_or_insert_with(|| {
                        format!("dense {dense}: invalid missing placeholder")
                    });
                }
                continue;
            }
            let actual_value = values[dense];
            let expected_value = f64::from_bits(expected);
            if !actual_value.is_finite() || !expected_value.is_finite() {
                finite_mismatches += 1;
                first_mismatch
                    .get_or_insert_with(|| format!("dense {dense}: present non-finite value"));
            } else if actual_value.to_bits() == expected {
                finite_exact += 1;
            } else {
                let difference = (actual_value - expected_value).abs();
                let scale = actual_value.abs().max(expected_value.abs());
                if difference <= RELATIVE_TOLERANCE.max(RELATIVE_TOLERANCE * scale) {
                    finite_tolerance += 1;
                } else {
                    finite_mismatches += 1;
                    first_mismatch.get_or_insert_with(|| {
                        format!("dense {dense}: Python {expected_value:?}, Rust {actual_value:?}")
                    });
                }
            }
        }
        offset += batch.num_rows();
    }
    if offset != values.len() {
        return Err(contract_error("Python/Rust result cell counts differ"));
    }
    let mut logical = Sha256::new();
    logical.update(RESULT_LOGICAL_DOMAIN);
    logical.update((offset as u64).to_be_bytes());
    logical.update(bits_digest.finalize());
    logical.update(missing_digest.finalize());
    if offset as u64 != receipt.product.row_count
        || format!("{:x}", logical.finalize()) != receipt.product.logical_sha256
    {
        return Err(contract_error(
            "Python result logical content differs from its receipt",
        ));
    }
    Ok(CaseReport {
        ordinal: case.ordinal,
        case_id: case.case_id.clone(),
        cells: offset as u64,
        finite_exact,
        finite_tolerance,
        missing_mismatches,
        finite_mismatches,
        first_mismatch,
    })
}

fn participation(carrier: &alfars_data::legacy::research::ExprCorpusCarrier) -> Participation {
    Participation {
        members: carrier.participation_members().to_vec(),
        min_count: carrier.participation_min_count(),
        fingerprint: carrier.participation_fingerprint().to_string(),
    }
}

fn evaluate_case(
    case: &BulkCase,
    carrier: &alfars_data::legacy::research::ExprCorpusCarrier,
    operators: &OperatorRegistry,
) -> Result<super::eval::FactorValue, FactorError> {
    let checked = parse_checked_program(case.formula.trim(), operators)?;
    let factor_id = FactorId::from_persisted(case.ordinal + 1)
        .ok_or_else(|| contract_error("bulk factor id is zero"))?;
    let request = PreparedEvalRequest::new(
        factor_id,
        checked,
        vec![ExprInput::panel(carrier.panel().clone())],
        "CN".to_string(),
        None,
        Some(participation(carrier)),
        operators,
    )?;
    EvalEngine::new(operators).evaluate_batch(&request)
}

fn publish_json_file<T: Serialize>(path: &Path, value: &T, label: &str) -> Result<(), FactorError> {
    if path.exists() {
        return Err(contract_error(format!("{label} already exists")));
    }
    let parent = path
        .parent()
        .ok_or_else(|| contract_error(format!("{label} has no parent")))?;
    fs::create_dir_all(parent)
        .map_err(|error| io_error(&format!("create {label} parent"), error))?;
    let directory = alfars_persistence::corpus_fs::CorpusDirectory::open(parent)
        .map_err(|error| io_error(&format!("bind {label} parent"), error))?;
    let temporary = parent.join(format!(
        ".{}.staging",
        path.file_name()
            .and_then(|value| value.to_str())
            .ok_or_else(|| contract_error(format!("{label} filename is not UTF-8")))?
    ));
    let result = (|| {
        let mut output = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&temporary)
            .map_err(|error| io_error(&format!("create {label} staging file"), error))?;
        serde_json::to_writer_pretty(&mut output, value)
            .map_err(|error| contract_error(format!("serialize {label}: {error}")))?;
        output
            .write_all(b"\n")
            .map_err(|error| io_error(&format!("finish {label}"), error))?;
        output
            .sync_all()
            .map_err(|error| io_error(&format!("fsync {label}"), error))?;
        drop(output);

        // A hard-link publication has create-new semantics: unlike rename, it
        // cannot overwrite a report created by a concurrent process.
        fs::hard_link(&temporary, path)
            .map_err(|error| io_error(&format!("publish {label}"), error))?;
        directory
            .sync_all()
            .map_err(|error| io_error(&format!("fsync {label} parent"), error))?;
        fs::remove_file(&temporary)
            .map_err(|error| io_error(&format!("remove {label} staging file"), error))?;
        directory
            .sync_all()
            .map_err(|error| io_error(&format!("fsync {label} parent"), error))?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temporary);
        let _ = directory.sync_all();
    }
    result
}

fn run(cli: Cli) -> Result<(), FactorError> {
    if cli.report.exists() {
        return Err(contract_error("bulk comparison report already exists"));
    }
    let (authenticated, carrier_files) =
        read_authenticated_run(&cli.python_run, &cli.manifest, &cli.contract)?;
    let known = authenticated
        .roster
        .cases
        .iter()
        .map(|case| case.case_id.as_str())
        .collect::<HashSet<_>>();
    let selected = mismatch_case_ids(
        cli.mismatches.as_deref(),
        &known,
        &authenticated.run_identity,
    )?;
    let carrier_snapshot = materialize_carrier_snapshot(carrier_files)?;
    let carrier = rebind_expr_corpus_carrier_for_diagnostics(
        &carrier_snapshot.manifest,
        &carrier_snapshot.contract,
    )
    .map_err(|error| contract_error(format!("Data carrier rebind failed: {error:?}")))?;
    drop(carrier_snapshot);
    let operators = OperatorRegistry::platform();
    let work = authenticated
        .roster
        .cases
        .iter()
        .filter(|case| authenticated.products.contains_key(&case.case_id))
        .filter(|case| {
            selected
                .as_ref()
                .is_none_or(|ids| ids.contains(&case.case_id))
        })
        .collect::<Vec<_>>();
    let worker_count = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(MAX_COMPARISON_WORKERS)
        .min(work.len());
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(worker_count)
        .thread_name(|index| format!("expr-bulk-{index}"))
        .build()
        .map_err(|error| contract_error(format!("build bulk worker pool: {error}")))?;
    let completed = AtomicUsize::new(0);
    let case_reports = pool.install(|| {
        work.par_iter()
            .map(|case| {
                let value = evaluate_case(case, &carrier, &operators)?;
                let receipt = authenticated
                    .products
                    .get(&case.case_id)
                    .ok_or_else(|| contract_error("bulk case product receipt is absent"))?;
                let report = compare_case(
                    case,
                    &authenticated.root,
                    receipt,
                    &authenticated.run_identity,
                    &value,
                )?;
                let finished = completed.fetch_add(1, Ordering::Relaxed) + 1;
                let mismatch_count = report.missing_mismatches + report.finite_mismatches;
                eprintln!(
                    "compared {finished}/{} {} mismatches={}{}",
                    work.len(),
                    case.case_id,
                    mismatch_count,
                    report
                        .first_mismatch
                        .as_deref()
                        .map_or_else(String::new, |detail| format!(" first={detail}"))
                );
                Ok(report)
            })
            .collect::<Result<Vec<_>, FactorError>>()
    })?;
    let report = BulkReport {
        schema_version: BULK_SCHEMA_VERSION,
        run_identity: authenticated.run_identity,
        python_run: authenticated.run_reference,
        comparison: COMPARISON.to_string(),
        relative_tolerance: RELATIVE_TOLERANCE,
        case_count: case_reports.len(),
        cell_count: case_reports.iter().map(|case| case.cells).sum(),
        finite_exact_count: case_reports.iter().map(|case| case.finite_exact).sum(),
        finite_tolerance_count: case_reports.iter().map(|case| case.finite_tolerance).sum(),
        missing_mismatch_count: case_reports
            .iter()
            .map(|case| case.missing_mismatches)
            .sum(),
        finite_mismatch_count: case_reports.iter().map(|case| case.finite_mismatches).sum(),
        cases: case_reports,
    };
    publish_json_file(&cli.report, &report, "bulk comparison report")
}

fn verify_failures(
    manifest: &Path,
    contract: &Path,
    python_run: &Path,
    error_report: &Path,
) -> Result<(), FactorError> {
    let (authenticated, carrier_files) = read_authenticated_run(python_run, manifest, contract)?;
    let carrier_snapshot = materialize_carrier_snapshot(carrier_files)?;
    let carrier = rebind_expr_corpus_carrier_for_diagnostics(
        &carrier_snapshot.manifest,
        &carrier_snapshot.contract,
    )
    .map_err(|error| contract_error(format!("Data carrier rebind failed: {error:?}")))?;
    drop(carrier_snapshot);
    let operators = OperatorRegistry::platform();
    let mut verified = Vec::with_capacity(authenticated.failures.cases.len());
    for expected in &authenticated.failures.cases {
        let case = &authenticated.roster.cases[expected.ordinal as usize];
        match evaluate_case(case, &carrier, &operators) {
            Err(FactorError::Numerical { detail }) => {
                verified.push(BulkVerifiedError {
                    ordinal: case.ordinal,
                    case_id: case.case_id.clone(),
                    python_code: expected.code.clone(),
                    python_detail: expected.detail.clone(),
                    rust_detail: detail,
                });
            }
            Err(error) => {
                return Err(contract_error(format!(
                    "{} Python {} became a different Rust error: {error:?}",
                    case.case_id, expected.code
                )));
            }
            Ok(_) => {
                return Err(contract_error(format!(
                    "{} Python {} unexpectedly produced a Rust value",
                    case.case_id, expected.code
                )));
            }
        }
    }
    eprintln!(
        "verified {} bulk numerical rejection(s)",
        authenticated.failures.cases.len()
    );
    let report = BulkErrorReport {
        schema_version: BULK_SCHEMA_VERSION,
        run_identity: authenticated.run_identity,
        python_run: authenticated.run_reference,
        verified_error_count: verified.len(),
        cases: verified,
    };
    publish_json_file(error_report, &report, "bulk error report")
}

fn compile_roster(path: &Path) -> Result<(), FactorError> {
    let roster = read_roster(path)?;
    let operators = OperatorRegistry::platform();
    for case in &roster.cases {
        parse_checked_program(case.formula.trim(), &operators).map_err(|error| {
            contract_error(format!(
                "bulk expression {} ({}) failed to compile: {error:?}; formula={:?}",
                case.ordinal, case.case_id, case.formula
            ))
        })?;
    }
    eprintln!("compiled {} bulk expressions", roster.cases.len());
    Ok(())
}

#[doc(hidden)]
pub fn run_expr_bulk_compare(args: Vec<OsString>) -> Result<(), FactorError> {
    if args.first().is_some_and(|value| value == "--compile-only") {
        if args.len() != 2 {
            return Err(contract_error(
                "usage: expr_bulk_compare --compile-only <cases.json>",
            ));
        }
        return compile_roster(Path::new(&args[1]));
    }
    if args.first().is_some_and(|value| value == "--verify-errors") {
        if args.len() != 5 {
            return Err(contract_error(
                "usage: expr_bulk_compare --verify-errors <carrier-manifest> <contract> <python-bulk-run.json> <error-report.json>",
            ));
        }
        return verify_failures(
            Path::new(&args[1]),
            Path::new(&args[2]),
            Path::new(&args[3]),
            Path::new(&args[4]),
        );
    }
    run(parse_cli(args)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bulk_result_paths_are_confined() {
        assert_eq!(
            checked_relative_path("cells/000001.parquet").expect("valid path"),
            PathBuf::from("cells/000001.parquet")
        );
        for invalid in ["", "/tmp/out", "../out", "cells/../out", "./out"] {
            assert!(
                checked_relative_path(invalid).is_err(),
                "accepted {invalid:?}"
            );
        }
    }

    #[test]
    fn bulk_missing_codes_match_the_data_contract() {
        assert_eq!(missing_code(&None), 0);
        assert_eq!(missing_code(&Some(MissingReason::Missing)), 1);
        assert_eq!(missing_code(&Some(MissingReason::NotTradable)), 2);
        assert_eq!(missing_code(&Some(MissingReason::Zero)), 3);
        assert_eq!(missing_code(&Some(MissingReason::NotInUniverse)), 4);
    }

    #[test]
    fn bulk_failure_roster_is_bound_to_the_compiled_case() {
        let roster = BulkRoster {
            schema_version: BULK_SCHEMA_VERSION,
            cases: vec![BulkCase {
                ordinal: 0,
                case_id: EXPECTED_FAILURE_CASE_ID.to_string(),
                formula: "log(1d:close)".to_string(),
                fields: vec!["close".to_string()],
                result: "cells/000000.parquet".to_string(),
                receipt: "receipts/000000.json".to_string(),
                source_file: "technical.md".to_string(),
                source_start_byte: 1,
                source_end_byte: 2,
                formula_sha256: "0".repeat(64),
                lowering_sha256: "1".repeat(64),
            }],
        };
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("failures.json");
        fs::write(
            &path,
            br#"{"schema_version":2,"cases":[{"ordinal":0,"case_id":"case-b","code":"oracle_numerical","detail":"non-finite"}]}"#,
        )
        .expect("write failure roster");
        let bytes = direct_file_bytes(&path, "test failure roster").expect("read failure roster");
        assert!(decode_failures(&bytes, &roster).is_err());

        fs::write(
            &path,
            format!(
                "{{\"schema_version\":2,\"cases\":[{{\"ordinal\":0,\"case_id\":\"{EXPECTED_FAILURE_CASE_ID}\",\"code\":\"oracle_numerical\",\"detail\":\"non-finite\"}}]}}"
            ),
        )
        .expect("write exact failure roster");
        let bytes = direct_file_bytes(&path, "test failure roster").expect("read failure roster");
        decode_failures(&bytes, &roster).expect("exact expected failure");
    }

    #[test]
    fn bulk_report_publication_never_overwrites() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let path = directory.path().join("report.json");
        publish_json_file(&path, &serde_json::json!({"generation": 1}), "test report")
            .expect("publish first report");
        let original = fs::read(&path).expect("read first report");
        assert!(
            publish_json_file(&path, &serde_json::json!({"generation": 2}), "test report").is_err()
        );
        assert_eq!(fs::read(&path).expect("reread first report"), original);
    }
}
