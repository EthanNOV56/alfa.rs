//! Checked Rust side of the local Expr-corpus differential harness.
//!
//! The public entry point is deliberately orchestration-only. It does not
//! expose raw expression construction or arbitrary factor ids. The phase gate
//! is evaluated before the carrier, corpus root, catalog, or output path is
//! opened, so a catalog awaiting independent review cannot accidentally
//! produce numerical evidence.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::ffi::OsString;
use std::fs::{self, File};
use std::io::{Read, Write};
#[cfg(unix)]
use std::io::{Seek, SeekFrom};
#[cfg(unix)]
use std::os::unix::fs::MetadataExt;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use arrow::array::{
    ArrayRef, FixedSizeBinaryArray, StringArray, UInt8Array, UInt32Array, UInt64Array,
};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use parquet::arrow::{ArrowWriter, arrow_reader::ParquetRecordBatchReaderBuilder};
use parquet::basic::{Compression, Encoding, ZstdLevel};
use parquet::file::properties::{EnabledStatistics, WriterProperties, WriterVersion};
use sha2::{Digest, Sha256};

use alfars_contracts::market::missing::MissingReason;
use alfars_core::ids::InstrumentId;
use alfars_core::time::{Date, DateRange, Frequency, TradingDate};
use alfars_data::PanelCore;
use alfars_data::legacy::research::{ExprCorpusCarrier, rebind_expr_corpus_carrier};

use super::ast::split_field;
use super::checked::CheckedExpr;
use super::deps::{Dependency, DependencyGraph, DependencyKind};
use super::error::FactorError;
use super::eval::{EvalEngine, ExprInput, Participation, PreparedEvalRequest};
use super::operator::OperatorRegistry;
use super::parser::{parse_checked_expression, parse_checked_program};
use super::registry::{
    CheckedFactorContract, CoverageDecl, FactorContract, FactorId, FactorRegistry, GateEvidence,
    MarketParams, MarketParamsDecl, PremiseDecl,
};

const FACTOR_HEADER: [&str; 37] = [
    "case_id",
    "source_file",
    "source_record_ordinal",
    "source_date_or_set",
    "slug",
    "record_start_byte",
    "record_end_byte",
    "stratum",
    "representation",
    "authority_source_file",
    "authority_start_byte",
    "authority_end_byte",
    "authority_sha256",
    "authority_available",
    "reference_expression_source_file",
    "reference_expression_start_byte",
    "reference_expression_end_byte",
    "reference_expression_template_sha256",
    "reference_expression_binding_key",
    "reference_expression_binding_value",
    "reference_expression_rendered_sha256",
    "unified_source_file",
    "unified_start_byte",
    "unified_end_byte",
    "unified_sha256",
    "unified_available",
    "authority_ambiguous",
    "unified_ambiguous",
    "frequency_ambiguous",
    "field_ambiguous",
    "operator_ambiguous",
    "source_author",
    "source_author_provenance",
    "frequency_class",
    "field_occurrence_count",
    "operator_occurrence_count",
    "primary_disposition",
];

const PARITY_HEADER: [&str; 19] = [
    "case_id",
    "authority_lowering_id",
    "authority_lowering_sha256",
    "unified_rust_input_sha256",
    "required_carrier_fields_sha256",
    "required_carrier_field_count",
    "carrier_frequency",
    "comparator",
    "comparison_mode",
    "finite_tolerance",
    "estimated_rows",
    "estimated_cells",
    "estimated_uncompressed_bytes",
    "semantic_admitted",
    "data_admitted",
    "executable_admitted",
    "source_author",
    "source_author_provenance",
    "typed_disposition",
];

const PARITY_REVIEW_TOP_LEVEL_KEYS: [&str; 10] = [
    "schema_version",
    "corpus_sha256",
    "contract_sha256",
    "factor_catalog_sha256",
    "parity_sha256",
    "code_manifest_sha256",
    "reviewer",
    "reviewer_provenance",
    "admitted_case_count",
    "cases",
];

const PARITY_REVIEW_CASE_KEYS: [&str; 10] = [
    "case_id",
    "parity_row_sha256",
    "authority_sha256",
    "lowering_id",
    "lowering_sha256",
    "source_author",
    "source_author_provenance",
    "harness_author",
    "harness_author_provenance",
    "verdict",
];

const PENDING_PHASE: &str = "pre_numerical_review_pending";
const READY_PHASE: &str = "parity_review_frozen";
const SHARED_RUN_LOCK_BASENAME: &str = ".expr-corpus-run.lock";

fn contract_error(detail: impl Into<String>) -> FactorError {
    FactorError::ContractViolation {
        detail: detail.into(),
    }
}

fn io_error(label: &str, error: impl std::fmt::Display) -> FactorError {
    contract_error(format!("{label}: {error}"))
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn is_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .as_bytes()
            .iter()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(byte))
}

fn require_sha256(value: &str, label: &str) -> Result<(), FactorError> {
    if !is_sha256(value) {
        return Err(contract_error(format!(
            "{label} must be 64 lowercase hexadecimal characters"
        )));
    }
    Ok(())
}

fn decode_sha256(value: &str, label: &str) -> Result<[u8; 32], FactorError> {
    require_sha256(value, label)?;
    let mut output = [0u8; 32];
    for (index, pair) in value.as_bytes().as_chunks::<2>().0.iter().enumerate() {
        let nibble = |byte: u8| -> u8 {
            match byte {
                b'0'..=b'9' => byte - b'0',
                b'a'..=b'f' => byte - b'a' + 10,
                _ => unreachable!("require_sha256 checked lowercase hex"),
            }
        };
        output[index] = (nibble(pair[0]) << 4) | nibble(pair[1]);
    }
    Ok(output)
}

fn canonical_text_bytes<'a>(bytes: &'a [u8], label: &str) -> Result<&'a str, FactorError> {
    if bytes.starts_with(&[0xef, 0xbb, 0xbf]) {
        return Err(contract_error(format!("{label} has a UTF-8 BOM")));
    }
    if bytes.contains(&b'\r') {
        return Err(contract_error(format!("{label} contains CR bytes")));
    }
    if !bytes.is_empty() && !bytes.ends_with(b"\n") {
        return Err(contract_error(format!("{label} lacks one final LF")));
    }
    std::str::from_utf8(bytes)
        .map_err(|error| contract_error(format!("{label} is not UTF-8: {error}")))
}

fn read_canonical_text(path: &Path, label: &str) -> Result<(Vec<u8>, String), FactorError> {
    let bytes = fs::read(path).map_err(|error| io_error(&format!("read {label}"), error))?;
    let text = canonical_text_bytes(&bytes, label)?.to_string();
    Ok((bytes, text))
}

fn table<'a>(value: &'a toml::Value, label: &str) -> Result<&'a toml::Table, FactorError> {
    value
        .as_table()
        .ok_or_else(|| contract_error(format!("{label} must be a TOML table")))
}

fn string<'a>(value: Option<&'a toml::Value>, label: &str) -> Result<&'a str, FactorError> {
    value
        .and_then(toml::Value::as_str)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| contract_error(format!("{label} must be a nonempty string")))
}

fn integer(value: Option<&toml::Value>, label: &str) -> Result<u64, FactorError> {
    let value = value
        .and_then(toml::Value::as_integer)
        .ok_or_else(|| contract_error(format!("{label} must be an integer")))?;
    u64::try_from(value).map_err(|_| contract_error(format!("{label} must be a u64")))
}

fn exact_keys(table: &toml::Table, expected: &[&str], label: &str) -> Result<(), FactorError> {
    let actual = table.keys().map(String::as_str).collect::<HashSet<_>>();
    let expected_set = expected.iter().copied().collect::<HashSet<_>>();
    if actual != expected_set || table.len() != expected.len() {
        return Err(contract_error(format!(
            "{label} key set differs from {expected:?}"
        )));
    }
    Ok(())
}

fn flat_toml_table_key_order(
    text: &str,
    section: &str,
) -> Result<Option<Vec<String>>, FactorError> {
    let exact_header = format!("[{section}]");
    let mut in_section = false;
    let mut found = false;
    let mut keys = Vec::new();
    for raw in text.lines() {
        let line = raw.trim();
        if line == exact_header {
            if found {
                return Err(contract_error(format!(
                    "duplicate exact [{section}] source section"
                )));
            }
            found = true;
            in_section = true;
            continue;
        }
        if in_section && line.starts_with('[') {
            break;
        }
        if !in_section || line.is_empty() || line.starts_with('#') {
            continue;
        }
        let key = line
            .split_once('=')
            .map(|(key, _)| key.trim())
            .filter(|key| !key.is_empty())
            .ok_or_else(|| {
                contract_error(format!(
                    "[{section}] must use one flat key/value assignment per line"
                ))
            })?;
        keys.push(key.to_string());
    }
    Ok(found.then_some(keys))
}

fn require_flat_toml_source_order(
    text: &str,
    array_header: Option<&str>,
    expected_top: &[&str],
    expected_rows: &[&str],
    label: &str,
) -> Result<(), FactorError> {
    let mut top = Vec::new();
    let mut rows = Vec::<Vec<String>>::new();
    let mut current_row = None::<usize>;
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line.starts_with("[[") {
            if Some(line) != array_header {
                return Err(contract_error(format!(
                    "{label} has an unexpected array-table header {line:?}"
                )));
            }
            rows.push(Vec::new());
            current_row = Some(rows.len() - 1);
            continue;
        }
        if line.starts_with('[') {
            return Err(contract_error(format!(
                "{label} has an unexpected table header {line:?}"
            )));
        }
        let key = line
            .split_once('=')
            .map(|(key, _)| key.trim())
            .filter(|key| !key.is_empty())
            .ok_or_else(|| contract_error(format!("{label} has a malformed key line")))?;
        if let Some(index) = current_row {
            rows[index].push(key.to_string());
        } else {
            top.push(key.to_string());
        }
    }
    if top != expected_top {
        return Err(contract_error(format!(
            "{label} top-level source key order differs"
        )));
    }
    for (index, row) in rows.iter().enumerate() {
        if row.iter().map(String::as_str).collect::<Vec<_>>() != expected_rows {
            return Err(contract_error(format!(
                "{label} row {index} source key order differs"
            )));
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Generation {
    A,
    B,
}

impl Generation {
    fn parse(value: &OsString) -> Result<Self, FactorError> {
        match value.to_str() {
            Some("a") => Ok(Self::A),
            Some("b") => Ok(Self::B),
            _ => Err(contract_error("--generation must be exactly 'a' or 'b'")),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Cli {
    manifest: PathBuf,
    contract: PathBuf,
    catalog: PathBuf,
    generation: Generation,
    output: PathBuf,
    reproduce: Option<PathBuf>,
    reproduction_intent: Option<PathBuf>,
    reproduction_receipt: Option<PathBuf>,
    delete_second_generation: bool,
    python_reproduction_intent: PathBuf,
    python_reproduction_receipt: PathBuf,
    run_lock: PathBuf,
}

impl Cli {
    fn parse(args: Vec<OsString>) -> Result<Self, FactorError> {
        let mut values = BTreeMap::<String, OsString>::new();
        let mut delete_second_generation = false;
        let mut index = 0;
        while index < args.len() {
            let flag = args[index]
                .to_str()
                .ok_or_else(|| contract_error("CLI flags must be UTF-8"))?;
            if flag == "--delete-second-generation" {
                if delete_second_generation {
                    return Err(contract_error(
                        "duplicate --delete-second-generation argument",
                    ));
                }
                delete_second_generation = true;
                index += 1;
                continue;
            }
            if !matches!(
                flag,
                "--manifest"
                    | "--contract"
                    | "--catalog"
                    | "--generation"
                    | "--output"
                    | "--reproduce"
                    | "--reproduction-intent"
                    | "--reproduction-receipt"
                    | "--python-reproduction-intent"
                    | "--python-reproduction-receipt"
                    | "--run-lock"
            ) {
                return Err(contract_error(format!("unknown argument {flag:?}")));
            }
            let value = args
                .get(index + 1)
                .ok_or_else(|| contract_error(format!("missing value for {flag}")))?
                .clone();
            if value.to_str().is_some_and(|value| value.starts_with("--")) {
                return Err(contract_error(format!("missing value for {flag}")));
            }
            if values.insert(flag.to_string(), value).is_some() {
                return Err(contract_error(format!("duplicate argument {flag}")));
            }
            index += 2;
        }
        let take_path = |flag: &str| {
            values
                .get(flag)
                .map(PathBuf::from)
                .ok_or_else(|| contract_error(format!("missing {flag}")))
        };
        let manifest = take_path("--manifest")?;
        let contract = take_path("--contract")?;
        let catalog = take_path("--catalog")?;
        let generation = Generation::parse(
            values
                .get("--generation")
                .ok_or_else(|| contract_error("missing --generation"))?,
        )?;
        let output = take_path("--output")?;
        let reproduce = values.get("--reproduce").map(PathBuf::from);
        let reproduction_intent = values.get("--reproduction-intent").map(PathBuf::from);
        let reproduction_receipt = values.get("--reproduction-receipt").map(PathBuf::from);
        let manifest_lexical = lexical_absolute(&manifest, "--manifest")?;
        let run_root = manifest_lexical
            .parent()
            .ok_or_else(|| contract_error("carrier manifest has no parent"))?;
        let exact_optional_alias = |flag: &str, derived: PathBuf| {
            if let Some(value) = values.get(flag) {
                let supplied = lexical_absolute(Path::new(value), flag)?;
                if supplied != derived {
                    return Err(contract_error(format!(
                        "{flag} must equal the carrier-manifest sibling {}",
                        derived.display()
                    )));
                }
            }
            Ok(derived)
        };
        let python_reproduction_intent = exact_optional_alias(
            "--python-reproduction-intent",
            run_root.join("python_reproduction_intent_v1.toml"),
        )?;
        let python_reproduction_receipt = exact_optional_alias(
            "--python-reproduction-receipt",
            run_root.join("python_reproduction_v1.toml"),
        )?;
        let run_lock = exact_optional_alias("--run-lock", run_root.join(SHARED_RUN_LOCK_BASENAME))?;
        match generation {
            Generation::A => {
                if reproduce.is_some()
                    || reproduction_intent.is_some()
                    || reproduction_receipt.is_some()
                    || delete_second_generation
                {
                    return Err(contract_error(
                        "generation A forbids reproduction/deletion arguments",
                    ));
                }
            }
            Generation::B => {
                if reproduce.is_none()
                    || reproduction_intent.is_none()
                    || reproduction_receipt.is_none()
                    || !delete_second_generation
                {
                    return Err(contract_error(
                        "generation B requires --reproduce, --reproduction-intent, --reproduction-receipt, and --delete-second-generation",
                    ));
                }
            }
        }
        Ok(Self {
            manifest,
            contract,
            catalog,
            generation,
            output,
            reproduce,
            reproduction_intent,
            reproduction_receipt,
            delete_second_generation,
            python_reproduction_intent,
            python_reproduction_receipt,
            run_lock,
        })
    }
}

#[derive(Debug)]
struct PhaseContract {
    root: toml::Table,
    sha256: String,
    predecessor_source_view_key_order: Option<Vec<String>>,
}

#[derive(Debug, Clone)]
struct HarnessBudgets {
    resident_memory_budget_bytes: u64,
    local_artifact_budget_bytes: u64,
    free_space_reserve_bytes: u64,
    max_admitted_cases: u64,
    max_dense_rows_per_case: u64,
    max_result_cells_per_implementation: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct CarrierRequirementContract {
    requirement_id: String,
    fields: Vec<String>,
    temporary_f64_arrays: u64,
    temporary_u8_arrays: u64,
    fixed_bytes: u64,
}

#[derive(Debug, Clone)]
struct RustHarnessContract {
    profile: CatalogProfile,
    contract_sha256: String,
    corpus_sha256: String,
    repository_root: PathBuf,
    source_policy: CatalogSourcePolicy,
    factor_catalog_path: PathBuf,
    factor_catalog_sha256: String,
    factor_catalog_rows: u64,
    parity_catalog_path: PathBuf,
    parity_sha256: String,
    parity_review_path: PathBuf,
    code_manifest_sha256: String,
    harness_author: String,
    harness_author_provenance: String,
    dataset_key: String,
    expected_date_count: u64,
    expected_symbol_count: u64,
    expected_dense_row_count: u64,
    tool_identity: String,
    parquet_row_group_rows: usize,
    parquet_compression: String,
    parquet_compression_level: i32,
    parquet_use_dictionary: bool,
    parquet_write_statistics: bool,
    parquet_version: String,
    parquet_data_page_version: String,
    cell_batch_rows: u64,
    writer_buffer_bytes: u64,
    reader_buffer_bytes: u64,
    physical_format_allowance_bytes: u64,
    budgets: HarnessBudgets,
    requirements: BTreeMap<String, CarrierRequirementContract>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CatalogArtifactKeys {
    path: &'static str,
    rows: &'static str,
    sha256: &'static str,
    expected_path: &'static str,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CatalogProfile {
    lowering_profile: &'static str,
    catalog_schema: &'static str,
    catalog_generation_profile: Option<&'static str>,
    tool_identity: &'static str,
    gate_code_id_prefix: &'static str,
    gate_version_prefix: &'static str,
    market_version_prefix: &'static str,
    parity_review_relative_path: &'static str,
    predecessor_schema_version: Option<&'static str>,
    predecessor_payload_sha256: Option<&'static str>,
    predecessor_receipt_relative_path: Option<&'static str>,
    predecessor_receipt_sha256: Option<&'static str>,
    factor_artifact: CatalogArtifactKeys,
    parity_artifact: CatalogArtifactKeys,
    factor_rows: u64,
    technical_prefilter_rows: u64,
    parity_rows: u64,
    admitted_cases: u64,
    additive_case_ids: &'static [&'static str],
    admitted_case_ids: &'static [&'static str],
    corpus_file_count: usize,
    authority_file_count: usize,
    required_code_paths: &'static [&'static str],
}

const LEGACY_V1_CONTRACT_SHA256: &str =
    "07a952336af6e35b8b9e0b09ba65d6feb69e3e41e2b16d94911b83c3f2e3c830";
const LEGACY_V1_FIXED_BYTES: u64 = 1_073_741_824;
const V2_PRODUCTION_FIXED_ENVELOPE_BYTES: u64 = 4_294_967_296;
const V2_EXACT_REPRODUCTION_PEAK_BYTES: u64 = 7_877_927_232;
const V2_CEILING_REPRODUCTION_PEAK_BYTES: u64 = 31_270_955_328;

const PREDECESSOR_SOURCE_VIEW_KEYS: [&str; 4] = [
    "schema_version",
    "payload_sha256",
    "receipt_relative_path",
    "receipt_sha256",
];

const BROAD_ALPHA_PREDECESSOR_SCHEMA_VERSION: &str =
    "alfars-expr-corpus-predecessor-source-view-v1";

const BROAD_ALPHA_PREDECESSOR_PAYLOAD_SHA256: &str =
    "f9a85d6776735e4dc21153fdd09fec0453644dd025d627a6620cd6f615f8fbff";

const BROAD_ALPHA_PREDECESSOR_RECEIPT_RELATIVE_PATH: &str = concat!(
    "local_tests/expr_corpus/predecessor-source-views/",
    "f9a85d6776735e4dc21153fdd09fec0453644dd025d627a6620cd6f615f8fbff/",
    "source_view_v1.toml",
);

const BROAD_ALPHA_PREDECESSOR_RECEIPT_SHA256: &str =
    "800a5d7195feddf1d9e0ab7458253e3677ff61b6cfc431825baf0378e570070b";

const CATALOG_SCHEMA_KEYS: [&str; 6] = [
    "version",
    "absent",
    "empty",
    "percent_escapes",
    "byte_spans",
    "line_endings",
];

const CATALOG_PATH_ROUTING_KEYS: [&str; 7] = [
    "unified_root",
    "corpus_authority_root",
    "repository_authority_root",
    "repository_authority_prefix",
    "repository_authority_allowlist",
    "reference_expression_root",
    "reference_expression_allowlist",
];

const CATALOG_SELECTION_KEYS_V1: [&str; 4] = [
    "technical_source_file",
    "prefilter_count",
    "membership",
    "phase1_lowering_state",
];

const CATALOG_SELECTION_KEYS_V2: [&str; 10] = [
    "catalog_generation_profile",
    "technical_source_file",
    "prefilter_count",
    "additive_case_count",
    "selected_case_count",
    "membership",
    "additive_case_ids",
    "admitted_case_count",
    "admitted_case_ids",
    "phase1_lowering_state",
];

const MTM_CASE_ID: &str =
    "case-v1-58f60312e945fca6b31fe7fb5c65e5b66de0ca47cd5856e1e093e177c9949be4";

const BROAD_ALPHA_BATCH_1_ADDITIVE_CASE_IDS: [&str; 8] = [
    "case-v1-04445390083363af6be3c9f10953648a5ac37c7ad9e98e0d5d9ce9e92bf73272",
    "case-v1-0cbed493c2ef691a843287d2e0233e3f67f92ac4d0d8d3d63018a839d9312031",
    "case-v1-10b494293feae8f8bd96e5a9e34f69595a25a53e1c1d76d2a9125afc172492f6",
    "case-v1-19f15dd4284fed3513a24a3a097eaaf7a6fcb032dd0a1de9316bcbad613b3341",
    "case-v1-4b320c97d63cdf28ab1b649743d66036f8750d9a844cf1548fa4ba6c1e1b4b6b",
    "case-v1-6ebfa00f4594af705205176397618ba95882e40e329f5c43578366781e708818",
    "case-v1-9b9832dd9623beb143031f8fce159b8b251b30ca3b52030ebef513b7f0791a02",
    "case-v1-e610ebdf6119197f4bf927752e438533f508522df15749c914c0ba7717325999",
];

const BROAD_ALPHA_BATCH_1_ADMITTED_CASE_IDS: [&str; 9] = [
    "case-v1-04445390083363af6be3c9f10953648a5ac37c7ad9e98e0d5d9ce9e92bf73272",
    "case-v1-0cbed493c2ef691a843287d2e0233e3f67f92ac4d0d8d3d63018a839d9312031",
    "case-v1-10b494293feae8f8bd96e5a9e34f69595a25a53e1c1d76d2a9125afc172492f6",
    "case-v1-19f15dd4284fed3513a24a3a097eaaf7a6fcb032dd0a1de9316bcbad613b3341",
    "case-v1-4b320c97d63cdf28ab1b649743d66036f8750d9a844cf1548fa4ba6c1e1b4b6b",
    MTM_CASE_ID,
    "case-v1-6ebfa00f4594af705205176397618ba95882e40e329f5c43578366781e708818",
    "case-v1-9b9832dd9623beb143031f8fce159b8b251b30ca3b52030ebef513b7f0791a02",
    "case-v1-e610ebdf6119197f4bf927752e438533f508522df15749c914c0ba7717325999",
];

const MTM_ONLY_V1_ADMITTED_CASE_IDS: [&str; 1] = [MTM_CASE_ID];

const PYTHON_HARNESS_KEYS_V1: [&str; 28] = [
    "schema_version",
    "parity_review_relative_path",
    "carrier_manifest_top_level_keys",
    "python_run_top_level_keys",
    "rust_run_top_level_keys",
    "reproduction_intent_top_level_keys",
    "reproduction_final_top_level_keys",
    "differential_run_top_level_keys",
    "cell_batch_rows",
    "parquet_row_group_rows",
    "parquet_compression",
    "parquet_compression_level",
    "parquet_use_dictionary",
    "parquet_write_statistics",
    "parquet_version",
    "parquet_data_page_version",
    "writer_buffer_bytes",
    "reader_buffer_bytes",
    "physical_format_allowance_bytes",
    "tool_identity",
    "comparison_modes",
    "comparison_mode_kinds",
    "discrepancy_fixed_bytes_per_row",
    "required_versions",
    "missing_codes",
    "match_codes",
    "carrier_requirements",
    "parquet_schemas",
];

const PYTHON_HARNESS_KEYS_V2: [&str; 29] = [
    "schema_version",
    "lowering_profile",
    "parity_review_relative_path",
    "carrier_manifest_top_level_keys",
    "python_run_top_level_keys",
    "rust_run_top_level_keys",
    "reproduction_intent_top_level_keys",
    "reproduction_final_top_level_keys",
    "differential_run_top_level_keys",
    "cell_batch_rows",
    "parquet_row_group_rows",
    "parquet_compression",
    "parquet_compression_level",
    "parquet_use_dictionary",
    "parquet_write_statistics",
    "parquet_version",
    "parquet_data_page_version",
    "writer_buffer_bytes",
    "reader_buffer_bytes",
    "physical_format_allowance_bytes",
    "tool_identity",
    "comparison_modes",
    "comparison_mode_kinds",
    "discrepancy_fixed_bytes_per_row",
    "required_versions",
    "missing_codes",
    "match_codes",
    "carrier_requirements",
    "parquet_schemas",
];

const PYTHON_RUN_TOP_LEVEL_KEYS: [&str; 16] = [
    "schema_version",
    "implementation",
    "generation",
    "tool_identity",
    "contract_sha256",
    "carrier_manifest_sha256",
    "catalog_sha256",
    "parity_review_sha256",
    "code_manifest_sha256",
    "symbol_authority_sha256",
    "panel_version_sha256",
    "factor_count",
    "dense_rows_per_factor",
    "total_cells",
    "metadata",
    "partitions",
];

const RUST_RUN_TOP_LEVEL_KEYS: [&str; 17] = [
    "schema_version",
    "implementation",
    "generation",
    "tool_identity",
    "contract_sha256",
    "carrier_manifest_sha256",
    "catalog_sha256",
    "parity_review_sha256",
    "code_manifest_sha256",
    "symbol_authority_sha256",
    "panel_version_sha256",
    "factor_count",
    "dense_rows_per_factor",
    "total_cells",
    "factor_contracts",
    "metadata",
    "partitions",
];

const REPRODUCTION_INTENT_KEYS: [&str; 16] = [
    "schema_version",
    "implementation",
    "tool_identity",
    "contract_sha256",
    "carrier_manifest_sha256",
    "catalog_sha256",
    "parity_review_sha256",
    "code_manifest_sha256",
    "generation_a_manifest_sha256",
    "generation_b_manifest_sha256",
    "equal_product_count",
    "equal_cell_count",
    "all_equal",
    "generation_b_root_name",
    "products",
    "delete_targets",
];

const REPRODUCTION_FINAL_KEYS: [&str; 19] = [
    "schema_version",
    "implementation",
    "tool_identity",
    "contract_sha256",
    "carrier_manifest_sha256",
    "catalog_sha256",
    "parity_review_sha256",
    "code_manifest_sha256",
    "generation_a_manifest_sha256",
    "generation_b_manifest_sha256",
    "equal_product_count",
    "equal_cell_count",
    "all_equal",
    "generation_b_root_name",
    "intent_sha256",
    "deleted_target_count",
    "all_targets_absent",
    "products",
    "delete_targets",
];

const REQUIRED_CODE_PATHS_V1: [&str; 23] = [
    "scripts/expr_corpus/__init__.py",
    "scripts/expr_corpus/build_acceptance_receipt.py",
    "scripts/expr_corpus/build_catalog.py",
    "scripts/expr_corpus/catalog_tests.py",
    "scripts/expr_corpus/check_parity_review.py",
    "scripts/expr_corpus/compare.py",
    "scripts/expr_corpus/lowering.py",
    "scripts/expr_corpus/models.py",
    "scripts/expr_corpus/protocol.py",
    "scripts/expr_corpus/reproduction.py",
    "scripts/expr_corpus/run_oracle.py",
    "scripts/expr_corpus/run_python_oracle.py",
    "scripts/expr_corpus/tests/test_acceptance.py",
    "scripts/expr_corpus/tests/test_compare.py",
    "scripts/expr_corpus/tests/test_models.py",
    "scripts/expr_corpus/tests/test_protocol.py",
    "scripts/expr_corpus/tests/test_reproduction.py",
    "src/bin/expr_corpus_eval.rs",
    "src/bin/expr_corpus_export.rs",
    "src/data/expr_corpus.rs",
    "src/expr/corpus.rs",
    "src/expr/mod.rs",
    "tests/test_expr_corpus.py",
];

const REQUIRED_CODE_PATHS_V2: [&str; 27] = [
    "scripts/expr_corpus/__init__.py",
    "scripts/expr_corpus/build_acceptance_receipt.py",
    "scripts/expr_corpus/build_catalog.py",
    "scripts/expr_corpus/catalog_tests.py",
    "scripts/expr_corpus/check_parity_review.py",
    "scripts/expr_corpus/compare.py",
    "scripts/expr_corpus/lowering.py",
    "scripts/expr_corpus/models.py",
    "scripts/expr_corpus/predecessor_source_view.py",
    "scripts/expr_corpus/protocol.py",
    "scripts/expr_corpus/reproduction.py",
    "scripts/expr_corpus/run_oracle.py",
    "scripts/expr_corpus/run_python_oracle.py",
    "scripts/expr_corpus/tests/test_acceptance.py",
    "scripts/expr_corpus/tests/test_compare.py",
    "scripts/expr_corpus/tests/test_models.py",
    "scripts/expr_corpus/tests/test_predecessor_source_view.py",
    "scripts/expr_corpus/tests/test_protocol.py",
    "scripts/expr_corpus/tests/test_reproduction.py",
    "src/bin/expr_corpus_eval.rs",
    "src/bin/expr_corpus_export.rs",
    "src/data/expr_corpus.rs",
    "src/data/panel.rs",
    "src/expr/corpus.rs",
    "src/expr/eval.rs",
    "src/expr/mod.rs",
    "tests/test_expr_corpus.py",
];

const REQUIRED_AUTHORITY_SOURCE_PATHS: [&str; 4] = [
    "assets/factor_library/reference/alpha101.md",
    "assets/factor_library/reference/alpha158.md",
    "assets/factor_library/reference/alpha191.md",
    "assets/factor_library/reference/tushare.md",
];

const MTM_ONLY_V1_PROFILE: CatalogProfile = CatalogProfile {
    lowering_profile: "mtm-only-v1",
    catalog_schema: "expr-corpus-catalog-v1",
    catalog_generation_profile: None,
    tool_identity: "expr-corpus-harness-v1",
    gate_code_id_prefix: "expr-corpus-harness-v1",
    gate_version_prefix: "corpus_contract_v1",
    market_version_prefix: "corpus-contract-v1",
    parity_review_relative_path: "parity_review_v1.toml",
    predecessor_schema_version: None,
    predecessor_payload_sha256: None,
    predecessor_receipt_relative_path: None,
    predecessor_receipt_sha256: None,
    factor_artifact: CatalogArtifactKeys {
        path: "factor_catalog_v1_tsv_path",
        rows: "factor_catalog_v1_tsv_rows",
        sha256: "factor_catalog_v1_tsv_sha256",
        expected_path: "tests/golden/expr_corpus/factor_catalog_v1.tsv",
    },
    parity_artifact: CatalogArtifactKeys {
        path: "parity_cases_v1_tsv_path",
        rows: "parity_cases_v1_tsv_rows",
        sha256: "parity_cases_v1_tsv_sha256",
        expected_path: "tests/golden/expr_corpus/parity_cases_v1.tsv",
    },
    factor_rows: 1_698,
    technical_prefilter_rows: 97,
    parity_rows: 97,
    admitted_cases: 1,
    additive_case_ids: &[],
    admitted_case_ids: &MTM_ONLY_V1_ADMITTED_CASE_IDS,
    corpus_file_count: 17,
    authority_file_count: 4,
    required_code_paths: &REQUIRED_CODE_PATHS_V1,
};

const BROAD_ALPHA_BATCH_1_V2_PROFILE: CatalogProfile = CatalogProfile {
    lowering_profile: "broad-alpha-batch-1-v2",
    catalog_schema: "expr-corpus-catalog-v2",
    catalog_generation_profile: Some("broad-alpha-batch-1"),
    tool_identity: "expr-corpus-harness-v2",
    gate_code_id_prefix: "expr-corpus-harness-v2",
    gate_version_prefix: "corpus_contract_v2",
    market_version_prefix: "corpus-contract-v2",
    parity_review_relative_path: "parity_review_v2.toml",
    predecessor_schema_version: Some(BROAD_ALPHA_PREDECESSOR_SCHEMA_VERSION),
    predecessor_payload_sha256: Some(BROAD_ALPHA_PREDECESSOR_PAYLOAD_SHA256),
    predecessor_receipt_relative_path: Some(BROAD_ALPHA_PREDECESSOR_RECEIPT_RELATIVE_PATH),
    predecessor_receipt_sha256: Some(BROAD_ALPHA_PREDECESSOR_RECEIPT_SHA256),
    factor_artifact: CatalogArtifactKeys {
        path: "factor_catalog_v1_tsv_path",
        rows: "factor_catalog_v1_tsv_rows",
        sha256: "factor_catalog_v1_tsv_sha256",
        expected_path: "tests/golden/expr_corpus/factor_catalog_v1.tsv",
    },
    parity_artifact: CatalogArtifactKeys {
        path: "parity_cases_v2_tsv_path",
        rows: "parity_cases_v2_tsv_rows",
        sha256: "parity_cases_v2_tsv_sha256",
        expected_path: "tests/golden/expr_corpus/parity_cases_v2.tsv",
    },
    factor_rows: 1_698,
    technical_prefilter_rows: 97,
    parity_rows: 105,
    admitted_cases: 9,
    additive_case_ids: &BROAD_ALPHA_BATCH_1_ADDITIVE_CASE_IDS,
    admitted_case_ids: &BROAD_ALPHA_BATCH_1_ADMITTED_CASE_IDS,
    corpus_file_count: 17,
    authority_file_count: 4,
    required_code_paths: &REQUIRED_CODE_PATHS_V2,
};

fn required_table<'a>(root: &'a toml::Table, key: &str) -> Result<&'a toml::Table, FactorError> {
    root.get(key)
        .ok_or_else(|| contract_error(format!("corpus contract lacks [{key}]")))
        .and_then(|value| table(value, key))
}

fn bool_value(value: Option<&toml::Value>, label: &str) -> Result<bool, FactorError> {
    value
        .and_then(toml::Value::as_bool)
        .ok_or_else(|| contract_error(format!("{label} must be Boolean")))
}

fn usize_value(value: Option<&toml::Value>, label: &str) -> Result<usize, FactorError> {
    usize::try_from(integer(value, label)?)
        .map_err(|_| contract_error(format!("{label} does not fit usize")))
}

fn string_array(value: Option<&toml::Value>, label: &str) -> Result<Vec<String>, FactorError> {
    let values = value
        .and_then(toml::Value::as_array)
        .ok_or_else(|| contract_error(format!("{label} must be a string array")))?;
    if values.is_empty() {
        return Err(contract_error(format!("{label} must be nonempty")));
    }
    values
        .iter()
        .enumerate()
        .map(|(index, value)| {
            value
                .as_str()
                .filter(|value| !value.is_empty())
                .map(str::to_string)
                .ok_or_else(|| contract_error(format!("{label}[{index}] must be a string")))
        })
        .collect()
}

fn exact_string_array(
    value: Option<&toml::Value>,
    label: &str,
    expected: &[&str],
) -> Result<(), FactorError> {
    let actual = string_array(value, label)?;
    if actual.iter().map(String::as_str).collect::<Vec<_>>() != expected {
        return Err(contract_error(format!(
            "{label} differs from the closed raw-byte-sorted identity roster"
        )));
    }
    Ok(())
}

fn parse_carrier_requirements(
    harness: &toml::Table,
) -> Result<BTreeMap<String, CarrierRequirementContract>, FactorError> {
    let rows = harness
        .get("carrier_requirements")
        .and_then(toml::Value::as_array)
        .ok_or_else(|| contract_error("python_harness.carrier_requirements must be nonempty"))?;
    if rows.is_empty() {
        return Err(contract_error(
            "python_harness.carrier_requirements must be nonempty",
        ));
    }
    let mut requirements = BTreeMap::new();
    let mut previous = None::<Vec<u8>>;
    for (index, raw) in rows.iter().enumerate() {
        let label = format!("python_harness.carrier_requirements[{index}]");
        let row = table(raw, &label)?;
        exact_keys(
            row,
            &[
                "requirement_id",
                "fields",
                "temporary_f64_arrays",
                "temporary_u8_arrays",
                "fixed_bytes",
            ],
            &label,
        )?;
        let requirement_id = string(
            row.get("requirement_id"),
            &format!("{label}.requirement_id"),
        )?;
        require_sha256(requirement_id, &format!("{label}.requirement_id"))?;
        let encoded = requirement_id.as_bytes().to_vec();
        if previous.as_ref().is_some_and(|prior| prior >= &encoded) {
            return Err(contract_error(
                "carrier requirements are not strict raw-byte sorted",
            ));
        }
        previous = Some(encoded);
        let fields = string_array(row.get("fields"), &format!("{label}.fields"))?;
        if !fields
            .windows(2)
            .all(|pair| pair[0].as_bytes() < pair[1].as_bytes())
            || field_set_sha256(&fields) != requirement_id
        {
            return Err(contract_error(format!(
                "{label} does not name its strict raw-byte-sorted field set",
            )));
        }
        let requirement = CarrierRequirementContract {
            requirement_id: requirement_id.to_string(),
            fields,
            temporary_f64_arrays: integer(
                row.get("temporary_f64_arrays"),
                &format!("{label}.temporary_f64_arrays"),
            )?,
            temporary_u8_arrays: integer(
                row.get("temporary_u8_arrays"),
                &format!("{label}.temporary_u8_arrays"),
            )?,
            fixed_bytes: integer(row.get("fixed_bytes"), &format!("{label}.fixed_bytes"))?,
        };
        if requirements
            .insert(requirement_id.to_string(), requirement)
            .is_some()
        {
            return Err(contract_error("duplicate carrier requirement id"));
        }
    }
    Ok(requirements)
}

fn contract_repository_root(path: &Path) -> Result<PathBuf, FactorError> {
    let canonical =
        canonical_path(path).map_err(|error| io_error("canonicalize contract", error))?;
    canonical
        .parent()
        .and_then(Path::parent)
        .and_then(Path::parent)
        .and_then(Path::parent)
        .map(Path::to_path_buf)
        .ok_or_else(|| contract_error("contract path is not under tests/golden/expr_corpus"))
}

fn code_manifest_digest(rows: &[(String, String)]) -> Result<String, FactorError> {
    let domain = b"alfars.expr-corpus-harness-code-manifest.v1";
    let mut digest = Sha256::new();
    digest.update((domain.len() as u64).to_be_bytes());
    digest.update(domain);
    digest.update((rows.len() as u64).to_be_bytes());
    for (path, hash) in rows {
        let encoded = path.as_bytes();
        digest.update((encoded.len() as u64).to_be_bytes());
        digest.update(encoded);
        digest.update(decode_sha256(hash, "code manifest source hash")?);
    }
    Ok(format!("{:x}", digest.finalize()))
}

impl CatalogProfile {
    fn validate_predecessor_source_view(self, phase: &PhaseContract) -> Result<(), FactorError> {
        match (
            self.predecessor_schema_version,
            self.predecessor_payload_sha256,
            self.predecessor_receipt_relative_path,
            self.predecessor_receipt_sha256,
        ) {
            (None, None, None, None) => {
                if phase.root.contains_key("predecessor_source_view")
                    || phase.predecessor_source_view_key_order.is_some()
                {
                    return Err(contract_error(
                        "the exact legacy catalog v1 contract cannot carry predecessor_source_view",
                    ));
                }
            }
            (
                Some(expected_schema),
                Some(expected_payload_sha256),
                Some(expected_path),
                Some(expected_receipt_sha256),
            ) => {
                let receipt = required_table(&phase.root, "predecessor_source_view")?;
                exact_keys(
                    receipt,
                    &PREDECESSOR_SOURCE_VIEW_KEYS,
                    "predecessor_source_view",
                )?;
                if phase
                    .predecessor_source_view_key_order
                    .as_ref()
                    .map(|keys| keys.iter().map(String::as_str).collect::<Vec<_>>())
                    .as_deref()
                    != Some(PREDECESSOR_SOURCE_VIEW_KEYS.as_slice())
                {
                    return Err(contract_error(
                        "predecessor_source_view key order differs from the exact four-key profile",
                    ));
                }
                let schema_version = string(
                    receipt.get("schema_version"),
                    "predecessor_source_view.schema_version",
                )?;
                let payload_sha256 = string(
                    receipt.get("payload_sha256"),
                    "predecessor_source_view.payload_sha256",
                )?;
                require_sha256(payload_sha256, "predecessor_source_view.payload_sha256")?;
                let relative_path = string(
                    receipt.get("receipt_relative_path"),
                    "predecessor_source_view.receipt_relative_path",
                )?;
                normalize_source_relative(
                    relative_path,
                    "predecessor_source_view.receipt_relative_path",
                )?;
                let receipt_sha256 = string(
                    receipt.get("receipt_sha256"),
                    "predecessor_source_view.receipt_sha256",
                )?;
                require_sha256(receipt_sha256, "predecessor_source_view.receipt_sha256")?;
                let path_payload_sha256 = Path::new(relative_path)
                    .parent()
                    .and_then(Path::file_name)
                    .and_then(|component| component.to_str())
                    .ok_or_else(|| {
                        contract_error(
                            "predecessor_source_view receipt path lacks a UTF-8 payload directory",
                        )
                    })?;
                if path_payload_sha256 != payload_sha256 {
                    return Err(contract_error(
                        "predecessor_source_view payload hash and receipt path disagree",
                    ));
                }
                if schema_version != expected_schema
                    || payload_sha256 != expected_payload_sha256
                    || relative_path != expected_path
                    || receipt_sha256 != expected_receipt_sha256
                {
                    return Err(contract_error(
                        "predecessor_source_view differs from the exact reviewed receipt identity",
                    ));
                }
            }
            _ => {
                return Err(contract_error(
                    "catalog profile predecessor receipt identity is incomplete",
                ));
            }
        }
        Ok(())
    }

    fn validate_selection(self, phase: &PhaseContract) -> Result<(), FactorError> {
        let selection = required_table(&phase.root, "catalog_selection")?;
        match self.catalog_generation_profile {
            None => {
                exact_keys(selection, &CATALOG_SELECTION_KEYS_V1, "catalog_selection")?;
                if string(
                    selection.get("technical_source_file"),
                    "catalog_selection.technical_source_file",
                )? != "technical.md"
                    || integer(
                        selection.get("prefilter_count"),
                        "catalog_selection.prefilter_count",
                    )? != self.technical_prefilter_rows
                    || string(selection.get("membership"), "catalog_selection.membership")?
                        != "all_dated_records_before_semantic_data_or_executable_filter"
                    || string(
                        selection.get("phase1_lowering_state"),
                        "catalog_selection.phase1_lowering_state",
                    )? != READY_PHASE
                {
                    return Err(contract_error(
                        "catalog_selection differs from the exact legacy v1 cohort",
                    ));
                }
            }
            Some(generation_profile) => {
                exact_keys(selection, &CATALOG_SELECTION_KEYS_V2, "catalog_selection")?;
                let additive_count = u64::try_from(self.additive_case_ids.len())
                    .map_err(|_| contract_error("additive case count overflows u64"))?;
                if self.technical_prefilter_rows.checked_add(additive_count)
                    != Some(self.parity_rows)
                    || u64::try_from(self.admitted_case_ids.len()).ok() != Some(self.admitted_cases)
                {
                    return Err(contract_error(
                        "catalog v2 profile cohort arithmetic is inconsistent",
                    ));
                }
                if string(
                    selection.get("catalog_generation_profile"),
                    "catalog_selection.catalog_generation_profile",
                )? != generation_profile
                    || string(
                        selection.get("technical_source_file"),
                        "catalog_selection.technical_source_file",
                    )? != "technical.md"
                    || integer(
                        selection.get("prefilter_count"),
                        "catalog_selection.prefilter_count",
                    )? != self.technical_prefilter_rows
                    || integer(
                        selection.get("additive_case_count"),
                        "catalog_selection.additive_case_count",
                    )? != additive_count
                    || integer(
                        selection.get("selected_case_count"),
                        "catalog_selection.selected_case_count",
                    )? != self.parity_rows
                    || integer(
                        selection.get("admitted_case_count"),
                        "catalog_selection.admitted_case_count",
                    )? != self.admitted_cases
                    || string(selection.get("membership"), "catalog_selection.membership")?
                        != "all_dated_technical_records_plus_exact_reviewed_additive_case_ids"
                    || string(
                        selection.get("phase1_lowering_state"),
                        "catalog_selection.phase1_lowering_state",
                    )? != READY_PHASE
                {
                    return Err(contract_error(
                        "catalog_selection differs from the closed broad-alpha cohort",
                    ));
                }
                exact_string_array(
                    selection.get("additive_case_ids"),
                    "catalog_selection.additive_case_ids",
                    self.additive_case_ids,
                )?;
                exact_string_array(
                    selection.get("admitted_case_ids"),
                    "catalog_selection.admitted_case_ids",
                    self.admitted_case_ids,
                )?;
            }
        }
        Ok(())
    }

    fn parse(phase: &PhaseContract) -> Result<Self, FactorError> {
        let schema = required_table(&phase.root, "catalog_schema")?;
        let harness = required_table(&phase.root, "python_harness")?;
        let data_carrier = required_table(&phase.root, "data_carrier")?;
        let code_manifest = required_table(&phase.root, "harness_code_manifest")?;
        let code_manifest_sha256 = string(
            code_manifest.get("manifest_sha256"),
            "harness_code_manifest.manifest_sha256",
        )?;
        require_sha256(
            code_manifest_sha256,
            "harness_code_manifest.manifest_sha256",
        )?;
        validate_data_carrier_code_manifest_binding(data_carrier, code_manifest_sha256)?;
        exact_keys(schema, &CATALOG_SCHEMA_KEYS, "catalog_schema")?;
        if string(schema.get("absent"), "catalog_schema.absent")? != "<absent>"
            || string(schema.get("empty"), "catalog_schema.empty")? != "<empty>"
            || string(schema.get("byte_spans"), "catalog_schema.byte_spans")?
                != "zero_based_end_exclusive_utf8_source_bytes"
            || string(schema.get("line_endings"), "catalog_schema.line_endings")? != "LF"
            || string_array(
                schema.get("percent_escapes"),
                "catalog_schema.percent_escapes",
            )? != ["%09=TAB", "%0A=LF", "%0D=CR", "%25=PERCENT"]
        {
            return Err(contract_error("catalog_schema wire vocabulary differs"));
        }

        let profile = match string(schema.get("version"), "catalog_schema.version")? {
            "expr-corpus-catalog-v1" => {
                if phase.sha256 != LEGACY_V1_CONTRACT_SHA256 {
                    return Err(contract_error(
                        "field-absent catalog v1 is allowed only for the exact legacy contract SHA",
                    ));
                }
                exact_keys(harness, &PYTHON_HARNESS_KEYS_V1, "python_harness")?;
                if phase.root.contains_key("catalog_path_routing") {
                    return Err(contract_error(
                        "the exact legacy catalog v1 contract cannot carry path routing",
                    ));
                }
                MTM_ONLY_V1_PROFILE
            }
            "expr-corpus-catalog-v2" => {
                exact_keys(harness, &PYTHON_HARNESS_KEYS_V2, "python_harness")?;
                if string(
                    harness.get("lowering_profile"),
                    "python_harness.lowering_profile",
                )? != BROAD_ALPHA_BATCH_1_V2_PROFILE.lowering_profile
                {
                    return Err(contract_error("unknown catalog v2 lowering profile"));
                }
                let routing = required_table(&phase.root, "catalog_path_routing")?;
                exact_keys(routing, &CATALOG_PATH_ROUTING_KEYS, "catalog_path_routing")?;
                for (key, expected) in [
                    ("unified_root", "ALFARS_EXPR_CORPUS_ROOT"),
                    ("corpus_authority_root", "ALFARS_EXPR_CORPUS_ROOT"),
                    ("repository_authority_root", "contract_repository_root"),
                    (
                        "repository_authority_prefix",
                        "assets/factor_library/reference/",
                    ),
                    (
                        "repository_authority_allowlist",
                        "catalog_authority_sources.files",
                    ),
                    ("reference_expression_root", "contract_repository_root"),
                    (
                        "reference_expression_allowlist",
                        "catalog_authority_sources.files",
                    ),
                ] {
                    if string(routing.get(key), &format!("catalog_path_routing.{key}"))? != expected
                    {
                        return Err(contract_error(format!(
                            "catalog_path_routing.{key} differs from the closed v2 route"
                        )));
                    }
                }
                BROAD_ALPHA_BATCH_1_V2_PROFILE
            }
            other => {
                return Err(contract_error(format!(
                    "unsupported catalog schema {other:?}"
                )));
            }
        };

        if integer(
            harness.get("schema_version"),
            "python_harness.schema_version",
        )? != 1
        {
            return Err(contract_error("unsupported python_harness schema"));
        }
        if string(harness.get("tool_identity"), "python_harness.tool_identity")?
            != profile.tool_identity
        {
            return Err(contract_error(format!(
                "{} requires tool_identity {:?}",
                profile.lowering_profile, profile.tool_identity
            )));
        }
        if string(
            harness.get("parity_review_relative_path"),
            "python_harness.parity_review_relative_path",
        )? != profile.parity_review_relative_path
        {
            return Err(contract_error(format!(
                "{} requires parity review {:?}",
                profile.lowering_profile, profile.parity_review_relative_path
            )));
        }
        profile.validate_predecessor_source_view(phase)?;
        profile.validate_selection(phase)?;
        Ok(profile)
    }
}

fn validate_data_carrier_code_manifest_binding(
    data_carrier: &toml::Table,
    code_manifest_sha256: &str,
) -> Result<(), FactorError> {
    let carrier_sha256 = string(
        data_carrier.get("harness_code_manifest_sha256"),
        "data_carrier.harness_code_manifest_sha256",
    )?;
    require_sha256(carrier_sha256, "data_carrier.harness_code_manifest_sha256")?;
    if carrier_sha256 != code_manifest_sha256 {
        return Err(contract_error(
            "Data/Rust harness code manifest contracts diverge",
        ));
    }
    Ok(())
}

impl RustHarnessContract {
    fn load(path: &Path, phase: &PhaseContract) -> Result<Self, FactorError> {
        let repository_root = contract_repository_root(path)?;
        let profile = CatalogProfile::parse(phase)?;
        let corpus = required_table(&phase.root, "catalog_corpus")?;
        let authority_sources = required_table(&phase.root, "catalog_authority_sources")?;
        let source_policy = CatalogSourcePolicy::from_contract(corpus, authority_sources, profile)?;
        if integer(corpus.get("factor_count"), "catalog_corpus.factor_count")?
            != profile.factor_rows
        {
            return Err(contract_error(format!(
                "{} catalog cohort counts differ from its closed profile",
                profile.lowering_profile
            )));
        }
        let artifacts = required_table(&phase.root, "catalog_artifacts")?;
        let budgets = required_table(&phase.root, "budgets")?;
        let harness = required_table(&phase.root, "python_harness")?;
        let code = required_table(&phase.root, "harness_code_manifest")?;
        let data_carrier = required_table(&phase.root, "data_carrier")?;
        let data_query = data_carrier
            .get("query")
            .ok_or_else(|| contract_error("corpus contract lacks [data_carrier.query]"))
            .and_then(|value| table(value, "data_carrier.query"))?;
        let data_identity = data_carrier
            .get("identity")
            .ok_or_else(|| contract_error("corpus contract lacks [data_carrier.identity]"))
            .and_then(|value| table(value, "data_carrier.identity"))?;
        exact_keys(
            code,
            &[
                "schema_version",
                "manifest_sha256",
                "harness_author",
                "harness_author_provenance",
                "files",
            ],
            "harness_code_manifest",
        )?;
        let python_run_keys = string_array(
            harness.get("python_run_top_level_keys"),
            "python_harness.python_run_top_level_keys",
        )?;
        let rust_run_keys = string_array(
            harness.get("rust_run_top_level_keys"),
            "python_harness.rust_run_top_level_keys",
        )?;
        let reproduction_intent_keys = string_array(
            harness.get("reproduction_intent_top_level_keys"),
            "python_harness.reproduction_intent_top_level_keys",
        )?;
        let reproduction_final_keys = string_array(
            harness.get("reproduction_final_top_level_keys"),
            "python_harness.reproduction_final_top_level_keys",
        )?;
        if python_run_keys
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>()
            != PYTHON_RUN_TOP_LEVEL_KEYS
            || rust_run_keys.iter().map(String::as_str).collect::<Vec<_>>()
                != RUST_RUN_TOP_LEVEL_KEYS
            || reproduction_intent_keys
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>()
                != REPRODUCTION_INTENT_KEYS
            || reproduction_final_keys
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>()
                != REPRODUCTION_FINAL_KEYS
        {
            return Err(contract_error(
                "Rust run/reproduction key contracts differ from the implemented v1 schema",
            ));
        }

        let code_rows = code
            .get("files")
            .and_then(toml::Value::as_array)
            .ok_or_else(|| contract_error("harness_code_manifest.files must be nonempty"))?;
        if code_rows.is_empty() {
            return Err(contract_error(
                "harness_code_manifest.files must be nonempty",
            ));
        }
        let code_source_root =
            StableSourceRoot::open(&repository_root, "harness code repository root")?;
        let mut parsed_rows = Vec::with_capacity(code_rows.len());
        let mut previous = None::<Vec<u8>>;
        let mut seen_paths = HashSet::new();
        for (index, raw) in code_rows.iter().enumerate() {
            let row = table(raw, &format!("harness_code_manifest.files[{index}]"))?;
            exact_keys(row, &["path", "sha256"], "harness code file")?;
            let relative = string(row.get("path"), "code_manifest.file.path")?;
            normalize_relative(relative, "code_manifest.file.path")?;
            let encoded = relative.as_bytes().to_vec();
            if previous.as_ref().is_some_and(|prior| prior >= &encoded) {
                return Err(contract_error(
                    "harness code manifest paths are not strict raw-byte sorted",
                ));
            }
            previous = Some(encoded);
            let hash = string(row.get("sha256"), "code_manifest.file.sha256")?;
            require_sha256(hash, "code_manifest.file.sha256")?;
            let source_bytes =
                code_source_root.read(relative, &format!("harness source {relative:?}"))?;
            if sha256_hex(&source_bytes) != hash {
                return Err(contract_error(format!(
                    "harness source hash changed for {relative:?}"
                )));
            }
            seen_paths.insert(relative.to_string());
            parsed_rows.push((relative.to_string(), hash.to_string()));
        }
        code_source_root.revalidate("harness code repository root")?;
        let required_paths = profile
            .required_code_paths
            .iter()
            .map(|path| (*path).to_string())
            .collect::<HashSet<_>>();
        if seen_paths != required_paths || parsed_rows.len() != profile.required_code_paths.len() {
            return Err(contract_error(format!(
                "harness code manifest is not the complete {} source/test set",
                profile.lowering_profile
            )));
        }
        let code_manifest_sha256 = string(
            code.get("manifest_sha256"),
            "harness_code_manifest.manifest_sha256",
        )?
        .to_string();
        require_sha256(
            &code_manifest_sha256,
            "harness_code_manifest.manifest_sha256",
        )?;
        if code_manifest_digest(&parsed_rows)? != code_manifest_sha256 {
            return Err(contract_error("harness code manifest digest mismatch"));
        }
        if integer(
            code.get("schema_version"),
            "harness_code_manifest.schema_version",
        )? != 1
        {
            return Err(contract_error("unsupported harness code manifest schema"));
        }

        let factor_relative = string(
            artifacts.get(profile.factor_artifact.path),
            &format!("catalog_artifacts.{}", profile.factor_artifact.path),
        )?;
        let parity_relative = string(
            artifacts.get(profile.parity_artifact.path),
            &format!("catalog_artifacts.{}", profile.parity_artifact.path),
        )?;
        normalize_relative(
            factor_relative,
            &format!("catalog_artifacts.{}", profile.factor_artifact.path),
        )?;
        normalize_relative(
            parity_relative,
            &format!("catalog_artifacts.{}", profile.parity_artifact.path),
        )?;
        if factor_relative != profile.factor_artifact.expected_path
            || parity_relative != profile.parity_artifact.expected_path
        {
            return Err(contract_error(format!(
                "{} artifact paths differ from the explicit profile",
                profile.lowering_profile
            )));
        }
        let parity_review_relative = string(
            harness.get("parity_review_relative_path"),
            "python_harness.parity_review_relative_path",
        )?;
        let review_relative = normalize_relative(
            parity_review_relative,
            "python_harness.parity_review_relative_path",
        )?;
        let contract_parent = canonical_path(path)
            .map_err(|error| io_error("canonicalize contract", error))?
            .parent()
            .ok_or_else(|| contract_error("contract has no parent"))?
            .to_path_buf();
        let compression_level = i32::try_from(integer(
            harness.get("parquet_compression_level"),
            "python_harness.parquet_compression_level",
        )?)
        .map_err(|_| contract_error("Parquet compression level does not fit i32"))?;
        let factor_catalog_rows = integer(
            artifacts.get(profile.factor_artifact.rows),
            &format!("catalog_artifacts.{}", profile.factor_artifact.rows),
        )?;
        let parity_rows = integer(
            artifacts.get(profile.parity_artifact.rows),
            &format!("catalog_artifacts.{}", profile.parity_artifact.rows),
        )?;
        if factor_catalog_rows != profile.factor_rows || parity_rows != profile.parity_rows {
            return Err(contract_error(format!(
                "{} catalog row counts differ from its closed profile",
                profile.lowering_profile
            )));
        }
        let requirements = parse_carrier_requirements(harness)?;
        let contract = Self {
            profile,
            contract_sha256: phase.sha256.clone(),
            corpus_sha256: string(
                corpus.get("manifest_sha256"),
                "catalog_corpus.manifest_sha256",
            )?
            .to_string(),
            repository_root: repository_root.clone(),
            source_policy,
            factor_catalog_path: repository_root.join(factor_relative),
            factor_catalog_sha256: string(
                artifacts.get(profile.factor_artifact.sha256),
                &format!("catalog_artifacts.{}", profile.factor_artifact.sha256),
            )?
            .to_string(),
            factor_catalog_rows,
            parity_catalog_path: repository_root.join(parity_relative),
            parity_sha256: string(
                artifacts.get(profile.parity_artifact.sha256),
                &format!("catalog_artifacts.{}", profile.parity_artifact.sha256),
            )?
            .to_string(),
            parity_review_path: contract_parent.join(review_relative),
            code_manifest_sha256,
            harness_author: string(
                code.get("harness_author"),
                "harness_code_manifest.harness_author",
            )?
            .to_string(),
            harness_author_provenance: string(
                code.get("harness_author_provenance"),
                "harness_code_manifest.harness_author_provenance",
            )?
            .to_string(),
            dataset_key: string(
                data_identity.get("dataset_key"),
                "data_carrier.identity.dataset_key",
            )?
            .to_string(),
            expected_date_count: integer(
                data_query.get("expected_date_count"),
                "data_carrier.query.expected_date_count",
            )?,
            expected_symbol_count: integer(
                data_query.get("expected_symbol_count"),
                "data_carrier.query.expected_symbol_count",
            )?,
            expected_dense_row_count: integer(
                data_query.get("expected_dense_row_count"),
                "data_carrier.query.expected_dense_row_count",
            )?,
            tool_identity: string(harness.get("tool_identity"), "python_harness.tool_identity")?
                .to_string(),
            parquet_row_group_rows: usize_value(
                harness.get("parquet_row_group_rows"),
                "python_harness.parquet_row_group_rows",
            )?,
            parquet_compression: string(
                harness.get("parquet_compression"),
                "python_harness.parquet_compression",
            )?
            .to_string(),
            parquet_compression_level: compression_level,
            parquet_use_dictionary: bool_value(
                harness.get("parquet_use_dictionary"),
                "python_harness.parquet_use_dictionary",
            )?,
            parquet_write_statistics: bool_value(
                harness.get("parquet_write_statistics"),
                "python_harness.parquet_write_statistics",
            )?,
            parquet_version: string(
                harness.get("parquet_version"),
                "python_harness.parquet_version",
            )?
            .to_string(),
            parquet_data_page_version: string(
                harness.get("parquet_data_page_version"),
                "python_harness.parquet_data_page_version",
            )?
            .to_string(),
            cell_batch_rows: integer(
                harness.get("cell_batch_rows"),
                "python_harness.cell_batch_rows",
            )?,
            writer_buffer_bytes: integer(
                harness.get("writer_buffer_bytes"),
                "python_harness.writer_buffer_bytes",
            )?,
            reader_buffer_bytes: integer(
                harness.get("reader_buffer_bytes"),
                "python_harness.reader_buffer_bytes",
            )?,
            physical_format_allowance_bytes: integer(
                harness.get("physical_format_allowance_bytes"),
                "python_harness.physical_format_allowance_bytes",
            )?,
            budgets: HarnessBudgets {
                resident_memory_budget_bytes: integer(
                    budgets.get("resident_memory_budget_bytes"),
                    "budgets.resident_memory_budget_bytes",
                )?,
                local_artifact_budget_bytes: integer(
                    budgets.get("local_artifact_budget_bytes"),
                    "budgets.local_artifact_budget_bytes",
                )?,
                free_space_reserve_bytes: integer(
                    budgets.get("free_space_reserve_bytes"),
                    "budgets.free_space_reserve_bytes",
                )?,
                max_admitted_cases: integer(
                    budgets.get("max_admitted_cases"),
                    "budgets.max_admitted_cases",
                )?,
                max_dense_rows_per_case: integer(
                    budgets.get("max_dense_rows_per_case"),
                    "budgets.max_dense_rows_per_case",
                )?,
                max_result_cells_per_implementation: integer(
                    budgets.get("max_result_cells_per_implementation"),
                    "budgets.max_result_cells_per_implementation",
                )?,
            },
            requirements,
        };
        if contract.parquet_row_group_rows == 0
            || contract.parquet_compression != "zstd"
            || contract.parquet_compression_level <= 0
            || contract.parquet_use_dictionary
            || contract.parquet_write_statistics
            || contract.parquet_version != "2.6"
            || contract.parquet_data_page_version != "2.0"
        {
            return Err(contract_error(
                "Parquet physical contract differs from the retained wire schema",
            ));
        }
        validate_declared_carrier_requirements(&contract)?;
        Ok(contract)
    }
}

impl PhaseContract {
    fn load(path: &Path) -> Result<Self, FactorError> {
        let (bytes, text) = read_canonical_text(path, "corpus contract")?;
        let predecessor_source_view_key_order =
            flat_toml_table_key_order(&text, "predecessor_source_view")?;
        let root: toml::Table = toml::from_str(&text)
            .map_err(|error| contract_error(format!("malformed corpus contract: {error}")))?;
        let selection = root
            .get("catalog_selection")
            .ok_or_else(|| contract_error("corpus contract lacks [catalog_selection]"))?;
        let selection = table(selection, "catalog_selection")?;
        let state = string(
            selection.get("phase1_lowering_state"),
            "catalog_selection.phase1_lowering_state",
        )?;
        match state {
            PENDING_PHASE => {
                return Err(contract_error(
                    "catalog/parity review must freeze authority lowerings before numerical work",
                ));
            }
            READY_PHASE => {}
            other => {
                return Err(contract_error(format!(
                    "unknown phase1_lowering_state {other:?}"
                )));
            }
        }
        let sha256 = sha256_hex(&bytes);
        Ok(Self {
            root,
            sha256,
            predecessor_source_view_key_order,
        })
    }

    fn tool_identity(&self) -> Result<&str, FactorError> {
        let harness = required_table(&self.root, "python_harness")?;
        string(harness.get("tool_identity"), "python_harness.tool_identity")
    }
}

fn normalize_relative(value: &str, label: &str) -> Result<PathBuf, FactorError> {
    let path = Path::new(value);
    if value.is_empty()
        || value.contains('\\')
        || value.contains(['*', '?', '[', ']'])
        || path.is_absolute()
        || path
            .components()
            .any(|component| !matches!(component, Component::Normal(_)))
    {
        return Err(contract_error(format!(
            "{label} is not a normalized relative path: {value:?}"
        )));
    }
    Ok(path.to_path_buf())
}

fn normalize_source_relative(value: &str, label: &str) -> Result<PathBuf, FactorError> {
    if value.contains('\0') {
        return Err(contract_error(format!("{label} contains a NUL path byte")));
    }
    let path = normalize_relative(value, label)?;
    // Validate the POSIX wire spelling before host path conversion. A Windows
    // PathBuf rebuilt from components inserts backslashes even for valid wire
    // paths; comparing that representation with `value` rejects every subpath.
    if value
        .split('/')
        .any(|member| matches!(member, "" | "." | ".."))
    {
        return Err(contract_error(format!(
            "{label} uses a normalized path alias: {value:?}"
        )));
    }
    Ok(path)
}

#[test]
fn source_relative_wire_paths_are_host_independent() {
    for value in [
        "technical.md",
        "assets/factor_library/reference/alpha101.md",
    ] {
        let path = normalize_source_relative(value, "source").expect("canonical wire path");
        assert_eq!(path, PathBuf::from(value));
    }
    for value in [
        "", ".", "..", "a/./b", "a/../b", "a//b", "a/", "/a", "a\\b", "a\0b", "a/*",
    ] {
        assert!(
            normalize_source_relative(value, "source").is_err(),
            "{value:?}"
        );
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct CatalogSourceIdentity {
    relative_path: String,
    byte_length: u64,
    line_count: u64,
    sha256: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CatalogSourceRole {
    Record,
    Authority,
    ReferenceExpression,
    Unified,
}

impl CatalogSourceRole {
    fn label(self) -> &'static str {
        match self {
            Self::Record => "catalog record",
            Self::Authority => "authority",
            Self::ReferenceExpression => "reference expression",
            Self::Unified => "unified source",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CatalogSourceStore {
    Corpus,
    Repository,
}

#[derive(Debug, Clone)]
struct CatalogSourcePolicy {
    corpus_files: HashMap<String, CatalogSourceIdentity>,
    authority_files: HashMap<String, CatalogSourceIdentity>,
}

#[derive(Debug, Clone)]
struct BoundCatalogSources {
    policy: CatalogSourcePolicy,
    corpus_bytes: HashMap<String, Arc<[u8]>>,
    authority_bytes: HashMap<String, Arc<[u8]>>,
}

fn parse_source_identities(
    root_table: &toml::Table,
    label: &str,
    expected_count: usize,
) -> Result<HashMap<String, CatalogSourceIdentity>, FactorError> {
    let declared_count = usize::try_from(integer(
        root_table.get("file_count"),
        &format!("{label}.file_count"),
    )?)
    .map_err(|_| contract_error(format!("{label}.file_count does not fit usize")))?;
    let rows = root_table
        .get("files")
        .and_then(toml::Value::as_array)
        .ok_or_else(|| contract_error(format!("{label}.files must be an array of tables")))?;
    if declared_count != expected_count || rows.len() != expected_count {
        return Err(contract_error(format!(
            "{label} file roster count differs from profile {expected_count}"
        )));
    }

    let mut result = HashMap::with_capacity(rows.len());
    let mut previous = None::<Vec<u8>>;
    for (index, raw) in rows.iter().enumerate() {
        let row = table(raw, &format!("{label}.files[{index}]"))?;
        exact_keys(
            row,
            &["name", "bytes", "lines", "sha256"],
            &format!("{label}.files[{index}]"),
        )?;
        let relative_path = string(row.get("name"), &format!("{label}.files[{index}].name"))?;
        normalize_source_relative(relative_path, &format!("{label}.files[{index}].name"))?;
        let raw_path = relative_path.as_bytes().to_vec();
        if previous.as_ref().is_some_and(|prior| prior >= &raw_path) {
            return Err(contract_error(format!(
                "{label} paths are not strict raw-byte sorted"
            )));
        }
        previous = Some(raw_path);
        let sha256 = string(row.get("sha256"), &format!("{label}.files[{index}].sha256"))?;
        require_sha256(sha256, &format!("{label}.files[{index}].sha256"))?;
        let identity = CatalogSourceIdentity {
            relative_path: relative_path.to_string(),
            byte_length: integer(row.get("bytes"), &format!("{label}.files[{index}].bytes"))?,
            line_count: integer(row.get("lines"), &format!("{label}.files[{index}].lines"))?,
            sha256: sha256.to_string(),
        };
        if identity.byte_length == 0 || result.insert(relative_path.to_string(), identity).is_some()
        {
            return Err(contract_error(format!(
                "{label} contains an empty or duplicate source row"
            )));
        }
    }
    Ok(result)
}

impl CatalogSourcePolicy {
    fn from_contract(
        corpus: &toml::Table,
        authority: &toml::Table,
        profile: CatalogProfile,
    ) -> Result<Self, FactorError> {
        let policy = Self {
            corpus_files: parse_source_identities(
                corpus,
                "catalog_corpus",
                profile.corpus_file_count,
            )?,
            authority_files: parse_source_identities(
                authority,
                "catalog_authority_sources",
                profile.authority_file_count,
            )?,
        };
        policy.validate_rosters(profile)?;
        Ok(policy)
    }

    fn validate_rosters(&self, profile: CatalogProfile) -> Result<(), FactorError> {
        if self.corpus_files.len() != profile.corpus_file_count
            || self.authority_files.len() != profile.authority_file_count
        {
            return Err(contract_error("catalog source roster count mismatch"));
        }
        if self
            .corpus_files
            .keys()
            .any(|path| self.authority_files.contains_key(path))
        {
            return Err(contract_error(
                "a catalog source path occurs in both role-root file arrays",
            ));
        }
        let actual_authority = self
            .authority_files
            .keys()
            .map(String::as_str)
            .collect::<HashSet<_>>();
        let expected_authority = REQUIRED_AUTHORITY_SOURCE_PATHS
            .iter()
            .copied()
            .collect::<HashSet<_>>();
        if actual_authority != expected_authority
            || self
                .authority_files
                .keys()
                .any(|path| !path.starts_with("assets/factor_library/reference/"))
            || self
                .corpus_files
                .keys()
                .any(|path| path.starts_with("assets/factor_library/reference/"))
        {
            return Err(contract_error(
                "catalog authority allowlist differs from the closed profile",
            ));
        }
        Ok(())
    }

    fn route(
        &self,
        role: CatalogSourceRole,
        relative_path: &str,
        label: &str,
    ) -> Result<CatalogSourceStore, FactorError> {
        normalize_source_relative(relative_path, &format!("{label}.path"))?;
        let in_corpus = self.corpus_files.contains_key(relative_path);
        let in_authority = self.authority_files.contains_key(relative_path);
        if in_corpus && in_authority {
            return Err(contract_error(format!(
                "{label} occurs in both source role roots"
            )));
        }
        match role {
            CatalogSourceRole::Record | CatalogSourceRole::Unified if in_corpus => {
                Ok(CatalogSourceStore::Corpus)
            }
            CatalogSourceRole::Authority if in_corpus => Ok(CatalogSourceStore::Corpus),
            CatalogSourceRole::Authority | CatalogSourceRole::ReferenceExpression
                if in_authority
                    && relative_path.starts_with("assets/factor_library/reference/") =>
            {
                Ok(CatalogSourceStore::Repository)
            }
            _ => Err(contract_error(format!(
                "{label} is not an exact member of the {} role-root allowlist",
                role.label()
            ))),
        }
    }

    fn bind(
        &self,
        corpus_root: &Path,
        repository_root: &Path,
        expected_manifest_sha256: &str,
    ) -> Result<BoundCatalogSources, FactorError> {
        self.bind_after_corpus_inventory(
            corpus_root,
            repository_root,
            expected_manifest_sha256,
            || {},
        )
    }

    fn bind_after_corpus_inventory<F>(
        &self,
        corpus_root: &Path,
        repository_root: &Path,
        expected_manifest_sha256: &str,
        after_inventory: F,
    ) -> Result<BoundCatalogSources, FactorError>
    where
        F: FnOnce(),
    {
        require_sha256(expected_manifest_sha256, "catalog_corpus.manifest_sha256")?;
        let corpus_root = validate_direct_source_root(corpus_root, "authentic corpus root")?;
        let repository_root =
            validate_direct_source_root(repository_root, "contract repository root")?;
        if corpus_root == repository_root {
            return Err(contract_error(
                "corpus and repository authority roots must be distinct",
            ));
        }
        let corpus_binding = StableSourceRoot::open(&corpus_root, "authentic corpus root")?;
        let repository_binding =
            StableSourceRoot::open(&repository_root, "contract repository root")?;

        let actual_corpus_paths = corpus_binding.inventory("authentic corpus root")?;
        let expected_corpus_paths = self.corpus_files.keys().cloned().collect::<HashSet<_>>();
        if actual_corpus_paths != expected_corpus_paths {
            return Err(contract_error(
                "corpus root entries differ from catalog_corpus.files",
            ));
        }
        after_inventory();
        corpus_binding.revalidate("authentic corpus root")?;

        let mut corpus_paths = self.corpus_files.keys().collect::<Vec<_>>();
        corpus_paths.sort_by(|left, right| left.as_bytes().cmp(right.as_bytes()));
        let mut manifest = Vec::new();
        let mut corpus_bytes = HashMap::with_capacity(corpus_paths.len());
        for relative_path in corpus_paths {
            let identity = &self.corpus_files[relative_path];
            let bytes = corpus_binding
                .read_verified(identity, &format!("corpus source {relative_path:?}"))?;
            manifest.extend_from_slice(identity.sha256.as_bytes());
            manifest.extend_from_slice(b"  ");
            manifest.extend_from_slice(relative_path.as_bytes());
            manifest.push(b'\n');
            corpus_bytes.insert(relative_path.clone(), Arc::<[u8]>::from(bytes));
        }
        if sha256_hex(&manifest) != expected_manifest_sha256 {
            return Err(contract_error("corpus manifest differs from contract"));
        }
        corpus_binding.revalidate("authentic corpus root")?;

        let mut authority_bytes = HashMap::with_capacity(self.authority_files.len());
        for (relative_path, identity) in &self.authority_files {
            let bytes = repository_binding.read_verified(
                identity,
                &format!("repository authority source {relative_path:?}"),
            )?;
            authority_bytes.insert(relative_path.clone(), Arc::<[u8]>::from(bytes));
        }
        repository_binding.revalidate("contract repository root")?;
        Ok(BoundCatalogSources {
            policy: self.clone(),
            corpus_bytes,
            authority_bytes,
        })
    }
}

#[cfg(windows)]
fn validate_direct_source_root(path: &Path, label: &str) -> Result<PathBuf, FactorError> {
    Ok(StableSourceRoot::open(path, label)?.root)
}

#[cfg(not(windows))]
fn validate_direct_source_root(path: &Path, label: &str) -> Result<PathBuf, FactorError> {
    if !path.is_absolute()
        || path
            .components()
            .any(|component| !matches!(component, Component::RootDir | Component::Normal(_)))
    {
        return Err(contract_error(format!(
            "{label} must be a normalized absolute path"
        )));
    }
    let metadata =
        fs::symlink_metadata(path).map_err(|error| io_error(&format!("lstat {label}"), error))?;
    if metadata.file_type().is_symlink() || !metadata.is_dir() {
        return Err(contract_error(format!(
            "{label} must be a direct directory, not a symlink"
        )));
    }
    let canonical =
        canonical_path(path).map_err(|error| io_error(&format!("canonicalize {label}"), error))?;
    if canonical.as_os_str() != path.as_os_str() {
        return Err(contract_error(format!(
            "{label} uses a symlink or normalized path alias"
        )));
    }
    Ok(canonical)
}

#[cfg(unix)]
fn source_directory_flags() -> rustix::fs::OFlags {
    rustix::fs::OFlags::RDONLY
        | rustix::fs::OFlags::DIRECTORY
        | rustix::fs::OFlags::NOFOLLOW
        | rustix::fs::OFlags::CLOEXEC
}

#[cfg(unix)]
fn same_source_file_snapshot(left: &rustix::fs::Stat, right: &rustix::fs::Stat) -> bool {
    (
        left.st_dev,
        left.st_ino,
        left.st_mode,
        left.st_nlink,
        left.st_size,
        left.st_mtime,
        left.st_mtime_nsec,
        left.st_ctime,
        left.st_ctime_nsec,
    ) == (
        right.st_dev,
        right.st_ino,
        right.st_mode,
        right.st_nlink,
        right.st_size,
        right.st_mtime,
        right.st_mtime_nsec,
        right.st_ctime,
        right.st_ctime_nsec,
    )
}

#[cfg(unix)]
#[allow(clippy::unnecessary_cast)]
#[inline]
fn stat_identity(stat: &rustix::fs::Stat) -> (u64, u64) {
    (stat.st_dev as u64, stat.st_ino as u64)
}

#[cfg(unix)]
fn revalidate_source_directory_chain(
    directories: &[std::os::fd::OwnedFd],
    identities: &[(u64, u64)],
    bindings: &[OsString],
    label: &str,
) -> Result<(), FactorError> {
    if directories.len() != identities.len() || bindings.len() + 1 != directories.len() {
        return Err(contract_error(format!(
            "{label} retained directory chain is inconsistent"
        )));
    }
    for (directory, expected) in directories.iter().zip(identities) {
        let observed = rustix::fs::fstat(directory)
            .map_err(|error| io_error(&format!("fstat retained {label} directory"), error))?;
        if rustix::fs::FileType::from_raw_mode(observed.st_mode) != rustix::fs::FileType::Directory
            || stat_identity(&observed) != *expected
        {
            return Err(contract_error(format!(
                "{label} retained directory identity changed while being read"
            )));
        }
    }
    for (index, name) in bindings.iter().enumerate() {
        let rebound = rustix::fs::statat(
            &directories[index],
            name,
            rustix::fs::AtFlags::SYMLINK_NOFOLLOW,
        )
        .map_err(|error| io_error(&format!("revalidate {label} directory binding"), error))?;
        if rustix::fs::FileType::from_raw_mode(rebound.st_mode) != rustix::fs::FileType::Directory
            || stat_identity(&rebound) != identities[index + 1]
        {
            return Err(contract_error(format!(
                "{label} directory binding changed or became a symlink while being read"
            )));
        }
    }
    Ok(())
}

#[cfg(unix)]
struct StableSourceRoot {
    directories: Vec<std::os::fd::OwnedFd>,
    identities: Vec<(u64, u64)>,
    bindings: Vec<OsString>,
}

#[cfg(unix)]
impl StableSourceRoot {
    fn open(root: &Path, label: &str) -> Result<Self, FactorError> {
        if !root.is_absolute()
            || root
                .components()
                .any(|component| !matches!(component, Component::RootDir | Component::Normal(_)))
        {
            return Err(contract_error(format!(
                "{label} must be a normalized absolute path"
            )));
        }
        let anchor = rustix::fs::openat(
            rustix::fs::CWD,
            Path::new("/"),
            source_directory_flags(),
            rustix::fs::Mode::empty(),
        )
        .map_err(|error| io_error(&format!("open {label} filesystem anchor"), error))?;
        let anchor_stat = rustix::fs::fstat(&anchor)
            .map_err(|error| io_error(&format!("fstat {label} filesystem anchor"), error))?;
        if rustix::fs::FileType::from_raw_mode(anchor_stat.st_mode)
            != rustix::fs::FileType::Directory
        {
            return Err(contract_error(format!(
                "{label} filesystem anchor is not a directory"
            )));
        }
        let mut context = Self {
            directories: vec![anchor],
            identities: vec![stat_identity(&anchor_stat)],
            bindings: Vec::new(),
        };
        for component in root.components() {
            let name = match component {
                Component::RootDir => continue,
                Component::Normal(name) => name.to_os_string(),
                _ => unreachable!("the source root was lexically validated"),
            };
            let next = rustix::fs::openat(
                context
                    .directories
                    .last()
                    .expect("source root anchor is retained"),
                &name,
                source_directory_flags(),
                rustix::fs::Mode::empty(),
            )
            .map_err(|error| {
                if error == rustix::io::Errno::LOOP || error == rustix::io::Errno::NOTDIR {
                    contract_error(format!(
                        "{label} uses a symlink or non-directory in its directory chain"
                    ))
                } else {
                    io_error(&format!("open {label} directory component"), error)
                }
            })?;
            let stat = rustix::fs::fstat(&next)
                .map_err(|error| io_error(&format!("fstat {label} directory component"), error))?;
            if rustix::fs::FileType::from_raw_mode(stat.st_mode) != rustix::fs::FileType::Directory
            {
                return Err(contract_error(format!(
                    "{label} has a non-directory component"
                )));
            }
            context.bindings.push(name);
            context.identities.push(stat_identity(&stat));
            context.directories.push(next);
        }
        context.revalidate(label)?;
        Ok(context)
    }

    fn root_fd(&self) -> &std::os::fd::OwnedFd {
        self.directories
            .last()
            .expect("source root anchor is retained")
    }

    fn revalidate(&self, label: &str) -> Result<(), FactorError> {
        revalidate_source_directory_chain(
            &self.directories,
            &self.identities,
            &self.bindings,
            label,
        )
    }

    fn inventory(&self, label: &str) -> Result<HashSet<String>, FactorError> {
        self.revalidate(label)?;
        let scan_fd = rustix::fs::openat(
            self.root_fd(),
            ".",
            source_directory_flags(),
            rustix::fs::Mode::empty(),
        )
        .map_err(|error| io_error(&format!("open {label} inventory descriptor"), error))?;
        let scan_stat = rustix::fs::fstat(&scan_fd)
            .map_err(|error| io_error(&format!("fstat {label} inventory descriptor"), error))?;
        if stat_identity(&scan_stat)
            != *self
                .identities
                .last()
                .expect("source root identity is retained")
        {
            return Err(contract_error(format!(
                "{label} inventory descriptor differs from the retained root"
            )));
        }
        let mut directory = rustix::fs::Dir::read_from(scan_fd)
            .map_err(|error| io_error(&format!("enumerate {label}"), error))?;
        let mut names = HashSet::new();
        for entry in &mut directory {
            let entry = entry.map_err(|error| io_error(&format!("read {label} entry"), error))?;
            let name = entry
                .file_name()
                .to_str()
                .map_err(|_| contract_error(format!("{label} has a non-UTF-8 filename")))?;
            if matches!(name, "." | "..") {
                continue;
            }
            normalize_source_relative(name, &format!("{label} entry"))?;
            if !names.insert(name.to_string()) {
                return Err(contract_error(format!(
                    "{label} contains duplicate path spellings"
                )));
            }
        }
        self.revalidate(label)?;
        Ok(names)
    }

    fn read_after_open<F>(
        &self,
        relative_path: &str,
        label: &str,
        after_open: F,
    ) -> Result<Vec<u8>, FactorError>
    where
        F: FnOnce(),
    {
        self.revalidate(label)?;
        let relative = normalize_source_relative(relative_path, &format!("{label}.path"))?;
        let components = relative
            .components()
            .map(|component| match component {
                Component::Normal(name) => name.to_os_string(),
                _ => unreachable!("normalize_source_relative returned only normal components"),
            })
            .collect::<Vec<_>>();
        let (file_name, relative_directories) = components
            .split_last()
            .ok_or_else(|| contract_error(format!("{label} path is empty")))?;
        let root_copy = rustix::fs::openat(
            self.root_fd(),
            ".",
            source_directory_flags(),
            rustix::fs::Mode::empty(),
        )
        .map_err(|error| io_error(&format!("duplicate {label} root descriptor"), error))?;
        let root_stat = rustix::fs::fstat(&root_copy)
            .map_err(|error| io_error(&format!("fstat duplicated {label} root"), error))?;
        if stat_identity(&root_stat)
            != *self
                .identities
                .last()
                .expect("source root identity is retained")
        {
            return Err(contract_error(format!(
                "{label} duplicated root identity differs"
            )));
        }
        let mut directories = vec![root_copy];
        let mut identities = vec![stat_identity(&root_stat)];
        let mut bindings = Vec::with_capacity(relative_directories.len());
        for name in relative_directories {
            let next = rustix::fs::openat(
                directories
                    .last()
                    .expect("relative source root is retained"),
                name,
                source_directory_flags(),
                rustix::fs::Mode::empty(),
            )
            .map_err(|error| {
                if error == rustix::io::Errno::LOOP || error == rustix::io::Errno::NOTDIR {
                    contract_error(format!(
                        "{label} uses a symlink or non-directory in its directory chain"
                    ))
                } else {
                    io_error(&format!("open {label} directory component"), error)
                }
            })?;
            let stat = rustix::fs::fstat(&next)
                .map_err(|error| io_error(&format!("fstat {label} directory component"), error))?;
            if rustix::fs::FileType::from_raw_mode(stat.st_mode) != rustix::fs::FileType::Directory
            {
                return Err(contract_error(format!(
                    "{label} has a non-directory intermediate component"
                )));
            }
            bindings.push(name.clone());
            identities.push(stat_identity(&stat));
            directories.push(next);
        }

        let parent = directories
            .last()
            .expect("relative source root is retained");
        let descriptor = rustix::fs::openat(
            parent,
            file_name,
            rustix::fs::OFlags::RDONLY
                | rustix::fs::OFlags::NOFOLLOW
                | rustix::fs::OFlags::NONBLOCK
                | rustix::fs::OFlags::CLOEXEC,
            rustix::fs::Mode::empty(),
        )
        .map_err(|error| {
            if error == rustix::io::Errno::LOOP {
                contract_error(format!("{label} uses a symlink instead of a direct file"))
            } else {
                io_error(&format!("open {label} relative to retained parent"), error)
            }
        })?;
        let before = rustix::fs::fstat(&descriptor)
            .map_err(|error| io_error(&format!("fstat opened {label}"), error))?;
        if rustix::fs::FileType::from_raw_mode(before.st_mode) != rustix::fs::FileType::RegularFile
        {
            return Err(contract_error(format!(
                "{label} is not a direct regular file"
            )));
        }
        if before.st_nlink != 1 {
            return Err(contract_error(format!(
                "{label} is a hard-link alias instead of a unique file"
            )));
        }
        let mut file = File::from(descriptor);
        after_open();
        self.revalidate(label)?;
        revalidate_source_directory_chain(&directories, &identities, &bindings, label)?;
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)
            .map_err(|error| io_error(&format!("read {label}"), error))?;
        file.seek(SeekFrom::Start(0))
            .map_err(|error| io_error(&format!("rewind {label}"), error))?;
        let mut repeated = Vec::new();
        file.read_to_end(&mut repeated)
            .map_err(|error| io_error(&format!("reread {label}"), error))?;

        let after = rustix::fs::fstat(&file)
            .map_err(|error| io_error(&format!("fstat {label} after read"), error))?;
        if after.st_nlink != 1 {
            return Err(contract_error(format!(
                "{label} acquired a hard-link alias while being read"
            )));
        }
        if !same_source_file_snapshot(&before, &after) || bytes != repeated {
            return Err(contract_error(format!(
                "{label} changed descriptor identity, metadata, or bytes while being read"
            )));
        }
        let rebound = rustix::fs::statat(parent, file_name, rustix::fs::AtFlags::SYMLINK_NOFOLLOW)
            .map_err(|error| io_error(&format!("revalidate {label} final binding"), error))?;
        if rustix::fs::FileType::from_raw_mode(rebound.st_mode) != rustix::fs::FileType::RegularFile
            || rebound.st_nlink != 1
            || !same_source_file_snapshot(&after, &rebound)
        {
            return Err(contract_error(format!(
                "{label} final binding changed, became an alias, or became a symlink while being read"
            )));
        }
        revalidate_source_directory_chain(&directories, &identities, &bindings, label)?;
        self.revalidate(label)?;
        Ok(bytes)
    }

    fn read(&self, relative_path: &str, label: &str) -> Result<Vec<u8>, FactorError> {
        self.read_after_open(relative_path, label, || {})
    }

    fn read_verified_after_open<F>(
        &self,
        identity: &CatalogSourceIdentity,
        label: &str,
        after_open: F,
    ) -> Result<Vec<u8>, FactorError>
    where
        F: FnOnce(),
    {
        let bytes = self.read_after_open(&identity.relative_path, label, after_open)?;
        let observed_length = u64::try_from(bytes.len())
            .map_err(|_| contract_error(format!("{label} byte length overflows u64")))?;
        let observed_lines = u64::try_from(bytes.iter().filter(|byte| **byte == b'\n').count())
            .map_err(|_| contract_error(format!("{label} line count overflows u64")))?;
        if observed_length != identity.byte_length
            || observed_lines != identity.line_count
            || sha256_hex(&bytes) != identity.sha256
        {
            return Err(contract_error(format!(
                "{label} whole-file bytes/LF/SHA identity mismatch"
            )));
        }
        Ok(bytes)
    }

    fn read_verified(
        &self,
        identity: &CatalogSourceIdentity,
        label: &str,
    ) -> Result<Vec<u8>, FactorError> {
        self.read_verified_after_open(identity, label, || {})
    }
}

#[cfg(windows)]
struct StableSourceRoot {
    root: PathBuf,
    binding: alfars_persistence::windows_worker_fs::WindowsStableDirectory,
}

#[cfg(windows)]
impl StableSourceRoot {
    fn open(root: &Path, label: &str) -> Result<Self, FactorError> {
        if !root.is_absolute() {
            return Err(contract_error(format!(
                "{label} must be a normalized absolute path"
            )));
        }
        let root = lexical_absolute(root, label)?;
        let binding = alfars_persistence::windows_worker_fs::WindowsStableDirectory::open(&root)
            .map_err(|error| contract_error(format!("bind {label}: {error}")))?;
        let result = Self { root, binding };
        result.revalidate(label)?;
        Ok(result)
    }

    fn revalidate(&self, label: &str) -> Result<(), FactorError> {
        self.binding
            .revalidate()
            .map_err(|error| contract_error(format!("revalidate {label}: {error}")))?;
        if canonical_path(&self.root)
            .map_err(|error| io_error(&format!("canonicalize {label}"), error))?
            != self.root
        {
            return Err(contract_error(format!(
                "{label} uses a symlink or normalized path alias"
            )));
        }
        self.binding
            .revalidate()
            .map_err(|error| contract_error(format!("revalidate canonical {label}: {error}")))
    }

    fn inventory(&self, label: &str) -> Result<HashSet<String>, FactorError> {
        self.revalidate(label)?;
        let mut names = HashSet::new();
        for entry in
            fs::read_dir(&self.root).map_err(|error| io_error(&format!("read {label}"), error))?
        {
            let entry = entry.map_err(|error| io_error(&format!("read {label} entry"), error))?;
            let name = entry
                .file_name()
                .into_string()
                .map_err(|_| contract_error(format!("{label} has a non-UTF-8 filename")))?;
            normalize_source_relative(&name, &format!("{label} entry"))?;
            if !names.insert(name) {
                return Err(contract_error(format!(
                    "{label} contains duplicate path spellings"
                )));
            }
        }
        self.revalidate(label)?;
        Ok(names)
    }

    fn read_bounded(
        &self,
        relative_path: &str,
        cap: Option<u64>,
        label: &str,
    ) -> Result<Vec<u8>, FactorError> {
        self.revalidate(label)?;
        let relative = normalize_source_relative(relative_path, &format!("{label}.path"))?;
        let path = lexical_absolute(&self.root.join(relative), label)?;
        if !path.starts_with(&self.root) {
            return Err(contract_error(format!("{label} escapes its selected root")));
        }
        // Verified sources use their declared length. General code-manifest
        // reads use the observed length. Source admission also imposes a fixed
        // 16 MiB ceiling before allocation, regardless of either supplied size.
        let max_bytes = match cap {
            Some(value) => value,
            None => fs::symlink_metadata(&path)
                .map_err(|error| io_error(&format!("size {label}"), error))?
                .len(),
        };
        let mut input =
            alfars_persistence::windows_worker_fs::open_stable_source_input(&path, max_bytes)
                .map_err(|error| contract_error(format!("bind {label}: {error}")))?;
        if canonical_path(&path)
            .map_err(|error| io_error(&format!("canonicalize {label}"), error))?
            != path
        {
            return Err(contract_error(format!(
                "{label} uses a normalized path alias"
            )));
        }
        let bytes = input
            .read_bytes()
            .map_err(|error| contract_error(format!("read {label}: {error}")))?;
        self.revalidate(label)?;
        input
            .revalidate()
            .map_err(|error| contract_error(format!("revalidate {label} bytes: {error}")))?;
        Ok(bytes)
    }

    fn read(&self, relative_path: &str, label: &str) -> Result<Vec<u8>, FactorError> {
        self.read_bounded(relative_path, None, label)
    }

    fn read_verified(
        &self,
        identity: &CatalogSourceIdentity,
        label: &str,
    ) -> Result<Vec<u8>, FactorError> {
        let bytes =
            self.read_bounded(&identity.relative_path, Some(identity.byte_length), label)?;
        if u64::try_from(bytes.len()).ok() != Some(identity.byte_length)
            || u64::try_from(bytes.iter().filter(|byte| **byte == b'\n').count()).ok()
                != Some(identity.line_count)
            || sha256_hex(&bytes) != identity.sha256
        {
            return Err(contract_error(format!(
                "{label} whole-file bytes/LF/SHA identity mismatch"
            )));
        }
        Ok(bytes)
    }
}

#[cfg(not(any(unix, windows)))]
struct StableSourceRoot;

#[cfg(all(windows, test))]
#[test]
fn windows_corpus_source_reads_verify_exact_held_bytes() {
    let temporary = tempfile::tempdir().unwrap();
    let root = temporary.path().join("corpus");
    fs::create_dir(&root).unwrap();
    let bytes = include_bytes!("operator.rs");
    fs::write(root.join("operator.rs"), bytes).unwrap();
    let binding = StableSourceRoot::open(&root, "source root").unwrap();
    let identity = CatalogSourceIdentity {
        relative_path: "operator.rs".into(),
        byte_length: bytes.len() as u64,
        line_count: bytes.iter().filter(|byte| **byte == b'\n').count() as u64,
        sha256: sha256_hex(bytes),
    };
    assert_eq!(binding.read_verified(&identity, "source").unwrap(), bytes);
    assert_eq!(binding.read("operator.rs", "source").unwrap(), bytes);
    assert_eq!(
        binding.inventory("source root").unwrap(),
        HashSet::from(["operator.rs".into()])
    );
    let mut wrong = identity.clone();
    wrong.byte_length -= 1;
    assert!(binding.read_verified(&wrong, "short source").is_err());
    wrong = identity.clone();
    wrong.line_count += 1;
    assert!(binding.read_verified(&wrong, "source lines").is_err());
    wrong = identity;
    wrong.sha256 = "0".repeat(64);
    assert!(binding.read_verified(&wrong, "source hash").is_err());
    assert!(binding.read("../operator.rs", "escaping source").is_err());
    assert!(fs::rename(&root, temporary.path().join("moved")).is_err());
    binding.revalidate("source root").unwrap();
}

#[cfg(not(any(unix, windows)))]
impl StableSourceRoot {
    fn open(root: &Path, label: &str) -> Result<Self, FactorError> {
        Err(contract_error(format!(
            "stable {label} binding is unsupported for {root:?}"
        )))
    }
    fn revalidate(&self, label: &str) -> Result<(), FactorError> {
        Err(contract_error(format!(
            "stable {label} revalidation is unsupported"
        )))
    }
    fn inventory(&self, label: &str) -> Result<HashSet<String>, FactorError> {
        Err(contract_error(format!(
            "stable {label} inventory is unsupported"
        )))
    }
    fn read(&self, relative_path: &str, label: &str) -> Result<Vec<u8>, FactorError> {
        Err(contract_error(format!(
            "stable {label} read is unsupported for {relative_path}"
        )))
    }
    fn read_verified(
        &self,
        identity: &CatalogSourceIdentity,
        label: &str,
    ) -> Result<Vec<u8>, FactorError> {
        Err(contract_error(format!(
            "verified {label} read is unsupported for {}",
            identity.relative_path
        )))
    }
}

#[cfg(all(unix, test))]
fn read_verified_source_file_after_open<F>(
    root: &Path,
    identity: &CatalogSourceIdentity,
    label: &str,
    after_open: F,
) -> Result<Vec<u8>, FactorError>
where
    F: FnOnce(),
{
    StableSourceRoot::open(root, label)?.read_verified_after_open(identity, label, after_open)
}

fn percent_decode(cell: &str, label: &str) -> Result<String, FactorError> {
    let bytes = cell.as_bytes();
    let mut output = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] != b'%' {
            output.push(bytes[index]);
            index += 1;
            continue;
        }
        let code = bytes
            .get(index + 1..index + 3)
            .ok_or_else(|| contract_error(format!("{label} has a truncated percent escape")))?;
        output.push(match code {
            b"09" => b'\t',
            b"0A" => b'\n',
            b"0D" => b'\r',
            b"25" => b'%',
            _ => {
                return Err(contract_error(format!(
                    "{label} has a forbidden percent escape"
                )));
            }
        });
        index += 3;
    }
    String::from_utf8(output)
        .map_err(|error| contract_error(format!("{label} escape is not UTF-8: {error}")))
}

fn percent_encode(cell: &str) -> String {
    cell.replace('%', "%25")
        .replace('\t', "%09")
        .replace('\r', "%0D")
        .replace('\n', "%0A")
}

#[derive(Debug, Clone)]
struct TsvRow {
    values: HashMap<String, String>,
    row_sha256: String,
}

fn parse_tsv(bytes: &[u8], header: &[&str], label: &str) -> Result<Vec<TsvRow>, FactorError> {
    let text = canonical_text_bytes(bytes, label)?;
    let mut lines = text.split_terminator('\n');
    let actual_header = lines
        .next()
        .ok_or_else(|| contract_error(format!("{label} is empty")))?
        .split('\t')
        .collect::<Vec<_>>();
    if actual_header != header {
        return Err(contract_error(format!("{label} header differs from v1")));
    }
    let mut rows = Vec::new();
    for (offset, line) in lines.enumerate() {
        let encoded = line.split('\t').collect::<Vec<_>>();
        if encoded.len() != header.len() {
            return Err(contract_error(format!(
                "{label}:{} has {} cells, expected {}",
                offset + 2,
                encoded.len(),
                header.len()
            )));
        }
        let mut values = HashMap::with_capacity(header.len());
        for (column, cell) in header.iter().zip(encoded) {
            let decoded = percent_decode(cell, &format!("{label}:{}:{column}", offset + 2))?;
            if percent_encode(&decoded) != cell {
                return Err(contract_error(format!(
                    "{label}:{}:{column} is not canonically escaped",
                    offset + 2
                )));
            }
            values.insert((*column).to_string(), decoded);
        }
        let mut encoded_line = line.as_bytes().to_vec();
        encoded_line.push(b'\n');
        rows.push(TsvRow {
            values,
            row_sha256: sha256_hex(&encoded_line),
        });
    }
    Ok(rows)
}

fn parse_bool(value: &str, label: &str) -> Result<bool, FactorError> {
    match value {
        "true" => Ok(true),
        "false" => Ok(false),
        _ => Err(contract_error(format!(
            "{label} must be exactly 'true' or 'false'"
        ))),
    }
}

fn parse_u64(value: &str, label: &str) -> Result<u64, FactorError> {
    let parsed = value
        .parse::<u64>()
        .map_err(|_| contract_error(format!("{label} is not a u64")))?;
    if parsed.to_string() != value {
        return Err(contract_error(format!("{label} is not canonical base-10")));
    }
    Ok(parsed)
}

#[derive(Debug, Clone)]
struct CatalogSourceSpan {
    source_file: String,
    start_byte: u64,
    end_byte: u64,
    sha256: String,
}

#[derive(Debug, Clone)]
struct FactorCatalogRow {
    source_file: String,
    source_date_or_set: String,
    authority: Option<CatalogSourceSpan>,
    reference_expression: Option<CatalogSourceSpan>,
    unified: Option<CatalogSourceSpan>,
    source_author: String,
    source_author_provenance: String,
}

#[derive(Debug, Clone)]
struct ParityCase {
    factor_ordinal: u32,
    case_id: String,
    unified_sha256: String,
    parity_row_sha256: String,
    authority_lowering_id: String,
    authority_lowering_sha256: String,
    required_carrier_fields_sha256: String,
    required_carrier_field_count: u64,
    estimated_rows: u64,
    estimated_cells: u64,
    estimated_uncompressed_bytes: u64,
    source_author: String,
    source_author_provenance: String,
    factor: FactorCatalogRow,
}

fn row_value<'a>(row: &'a TsvRow, key: &str) -> Result<&'a str, FactorError> {
    row.values
        .get(key)
        .map(String::as_str)
        .ok_or_else(|| contract_error(format!("TSV row lacks {key}")))
}

fn reference_expression_span(
    row: &TsvRow,
    case_id: &str,
) -> Result<Option<CatalogSourceSpan>, FactorError> {
    let values = [
        row_value(row, "reference_expression_source_file")?,
        row_value(row, "reference_expression_start_byte")?,
        row_value(row, "reference_expression_end_byte")?,
        row_value(row, "reference_expression_template_sha256")?,
        row_value(row, "reference_expression_binding_key")?,
        row_value(row, "reference_expression_binding_value")?,
        row_value(row, "reference_expression_rendered_sha256")?,
    ];
    if values.iter().all(|value| *value == "<absent>") {
        return Ok(None);
    }
    if values.contains(&"<absent>") {
        return Err(contract_error(format!(
            "{case_id}.reference_expression has a partial absent encoding"
        )));
    }
    require_sha256(
        values[3],
        &format!("{case_id}.reference_expression_template_sha256"),
    )?;
    require_sha256(
        values[6],
        &format!("{case_id}.reference_expression_rendered_sha256"),
    )?;
    let start_byte = parse_u64(
        values[1],
        &format!("{case_id}.reference_expression_start_byte"),
    )?;
    let end_byte = parse_u64(
        values[2],
        &format!("{case_id}.reference_expression_end_byte"),
    )?;
    if start_byte >= end_byte {
        return Err(contract_error(format!(
            "{case_id}.reference_expression span is empty or reversed"
        )));
    }
    Ok(Some(CatalogSourceSpan {
        source_file: values[0].to_string(),
        start_byte,
        end_byte,
        sha256: values[3].to_string(),
    }))
}

fn catalog_rows(
    path: &Path,
    expected_hash: &str,
    expected_rows: u64,
    source_policy: &CatalogSourcePolicy,
) -> Result<HashMap<String, FactorCatalogRow>, FactorError> {
    let bytes = fs::read(path).map_err(|error| io_error("read factor catalog", error))?;
    if sha256_hex(&bytes) != expected_hash {
        return Err(contract_error("factor catalog hash differs from contract"));
    }
    let rows = parse_tsv(&bytes, &FACTOR_HEADER, "factor catalog")?;
    if rows.len() as u64 != expected_rows {
        return Err(contract_error(
            "factor catalog row count differs from contract",
        ));
    }
    let mut result = HashMap::with_capacity(rows.len());
    for row in rows {
        let case_id = row_value(&row, "case_id")?.to_string();
        if result.contains_key(&case_id) {
            return Err(contract_error(format!(
                "duplicate factor catalog case {case_id}"
            )));
        }
        let mut booleans = HashMap::new();
        for boolean in [
            "authority_available",
            "unified_available",
            "authority_ambiguous",
            "unified_ambiguous",
            "frequency_ambiguous",
            "field_ambiguous",
            "operator_ambiguous",
        ] {
            booleans.insert(
                boolean,
                parse_bool(row_value(&row, boolean)?, &format!("{case_id}.{boolean}"))?,
            );
        }
        let span =
            |prefix: &str, available: bool| -> Result<Option<CatalogSourceSpan>, FactorError> {
                let file = row_value(&row, &format!("{prefix}_source_file"))?;
                let start = row_value(&row, &format!("{prefix}_start_byte"))?;
                let end = row_value(&row, &format!("{prefix}_end_byte"))?;
                let hash_key = if prefix == "unified" {
                    "unified_sha256"
                } else {
                    "authority_sha256"
                };
                let hash = row_value(&row, hash_key)?;
                if !available {
                    if [file, start, end, hash]
                        .iter()
                        .any(|value| *value != "<absent>")
                    {
                        return Err(contract_error(format!(
                            "{case_id}.{prefix} absent span is not canonical"
                        )));
                    }
                    return Ok(None);
                }
                require_sha256(hash, &format!("{case_id}.{hash_key}"))?;
                let start_byte = parse_u64(start, &format!("{case_id}.{prefix}_start_byte"))?;
                let end_byte = parse_u64(end, &format!("{case_id}.{prefix}_end_byte"))?;
                if start_byte >= end_byte {
                    return Err(contract_error(format!(
                        "{case_id}.{prefix} span is empty or reversed"
                    )));
                }
                Ok(Some(CatalogSourceSpan {
                    source_file: file.to_string(),
                    start_byte,
                    end_byte,
                    sha256: hash.to_string(),
                }))
            };
        let factor = FactorCatalogRow {
            source_file: row_value(&row, "source_file")?.to_string(),
            source_date_or_set: row_value(&row, "source_date_or_set")?.to_string(),
            reference_expression: reference_expression_span(&row, &case_id)?,
            authority: span("authority", booleans["authority_available"])?,
            unified: span("unified", booleans["unified_available"])?,
            source_author: row_value(&row, "source_author")?.to_string(),
            source_author_provenance: row_value(&row, "source_author_provenance")?.to_string(),
        };
        source_policy.route(
            CatalogSourceRole::Record,
            &factor.source_file,
            &format!("{case_id}.source_file"),
        )?;
        for (role, span, label) in [
            (
                CatalogSourceRole::Authority,
                factor.authority.as_ref(),
                "authority",
            ),
            (
                CatalogSourceRole::ReferenceExpression,
                factor.reference_expression.as_ref(),
                "reference_expression",
            ),
            (
                CatalogSourceRole::Unified,
                factor.unified.as_ref(),
                "unified",
            ),
        ] {
            if let Some(span) = span {
                source_policy.route(role, &span.source_file, &format!("{case_id}.{label}"))?;
            }
        }
        result.insert(case_id, factor);
    }
    Ok(result)
}

fn is_canonical_civil_date(value: &str) -> bool {
    let bytes = value.as_bytes();
    if bytes.len() != 10
        || bytes[4] != b'-'
        || bytes[7] != b'-'
        || bytes
            .iter()
            .enumerate()
            .any(|(index, byte)| index != 4 && index != 7 && !byte.is_ascii_digit())
    {
        return false;
    }
    let Some(year) = value[0..4].parse::<i32>().ok() else {
        return false;
    };
    let Some(month) = value[5..7].parse::<u8>().ok() else {
        return false;
    };
    let Some(day) = value[8..10].parse::<u8>().ok() else {
        return false;
    };
    Date::from_civil(year, month, day).is_some()
}

fn same_case_id_roster(actual: &[String], expected: &[&str]) -> bool {
    actual
        .iter()
        .map(String::as_str)
        .eq(expected.iter().copied())
}

fn load_admitted_cases(
    parity_path: &Path,
    parity_hash: &str,
    profile: CatalogProfile,
    factors: HashMap<String, FactorCatalogRow>,
    max_admitted_cases: u64,
) -> Result<Vec<ParityCase>, FactorError> {
    let bytes = fs::read(parity_path).map_err(|error| io_error("read parity catalog", error))?;
    if sha256_hex(&bytes) != parity_hash {
        return Err(contract_error("parity catalog hash differs from contract"));
    }
    let rows = parse_tsv(&bytes, &PARITY_HEADER, "parity catalog")?;
    if rows.len() as u64 != profile.parity_rows {
        return Err(contract_error(
            "parity catalog row count differs from contract",
        ));
    }
    let mut cases = Vec::new();
    let mut additive_case_ids = Vec::with_capacity(profile.additive_case_ids.len());
    let mut admitted_case_ids = Vec::with_capacity(profile.admitted_case_ids.len());
    let mut technical_prefilter_rows = 0_u64;
    let mut previous = None::<String>;
    let mut seen = HashSet::new();
    for row in rows {
        let case_id = row_value(&row, "case_id")?.to_string();
        if !seen.insert(case_id.clone()) {
            return Err(contract_error(format!("duplicate parity case {case_id}")));
        }
        if previous
            .as_ref()
            .is_some_and(|prior| prior.as_bytes() >= case_id.as_bytes())
        {
            return Err(contract_error(
                "parity catalog is not strictly case-id sorted",
            ));
        }
        previous = Some(case_id.clone());
        let admitted = ["semantic_admitted", "data_admitted", "executable_admitted"]
            .into_iter()
            .map(|key| parse_bool(row_value(&row, key)?, &format!("{case_id}.{key}")))
            .collect::<Result<Vec<_>, FactorError>>()?
            .into_iter()
            .all(|value| value);
        let factor = factors
            .get(&case_id)
            .ok_or_else(|| contract_error(format!("orphan parity case {case_id}")))?
            .clone();
        if factor.source_file != "technical.md" {
            return Err(contract_error(format!(
                "parity case {case_id} is outside technical.md"
            )));
        }
        if profile
            .additive_case_ids
            .binary_search_by(|candidate| candidate.as_bytes().cmp(case_id.as_bytes()))
            .is_ok()
        {
            if !factor.source_date_or_set.starts_with("set:")
                || factor.source_date_or_set.len() == "set:".len()
            {
                return Err(contract_error(format!(
                    "additive parity case {case_id} is not a catalog set record"
                )));
            }
            additive_case_ids.push(case_id.clone());
        } else {
            if !is_canonical_civil_date(&factor.source_date_or_set) {
                return Err(contract_error(format!(
                    "non-additive parity case {case_id} is not a dated technical record"
                )));
            }
            technical_prefilter_rows = technical_prefilter_rows
                .checked_add(1)
                .ok_or_else(|| contract_error("technical prefilter row count overflow"))?;
        }
        if !admitted {
            continue;
        }
        admitted_case_ids.push(case_id.clone());
        let unified_sha256 = row_value(&row, "unified_rust_input_sha256")?.to_string();
        let lowering_sha256 = row_value(&row, "authority_lowering_sha256")?.to_string();
        require_sha256(
            &unified_sha256,
            &format!("{case_id}.unified_rust_input_sha256"),
        )?;
        require_sha256(
            &lowering_sha256,
            &format!("{case_id}.authority_lowering_sha256"),
        )?;
        let required_carrier_fields_sha256 =
            row_value(&row, "required_carrier_fields_sha256")?.to_string();
        require_sha256(
            &required_carrier_fields_sha256,
            &format!("{case_id}.required_carrier_fields_sha256"),
        )?;
        if row_value(&row, "carrier_frequency")? != "D1"
            || row_value(&row, "comparator")? != "numeric_class_then_case_mode"
        {
            return Err(contract_error(format!(
                "{case_id} parity frequency/comparator differs"
            )));
        }
        if factor.unified.as_ref().map(|span| span.sha256.as_str()) != Some(unified_sha256.as_str())
            || factor.source_author != row_value(&row, "source_author")?
            || factor.source_author_provenance != row_value(&row, "source_author_provenance")?
        {
            return Err(contract_error(format!(
                "{case_id} factor/parity identity mismatch"
            )));
        }
        cases.push(ParityCase {
            factor_ordinal: u32::try_from(cases.len())
                .map_err(|_| contract_error("factor ordinal overflow"))?,
            case_id: case_id.clone(),
            unified_sha256,
            authority_lowering_id: row_value(&row, "authority_lowering_id")?.to_string(),
            authority_lowering_sha256: lowering_sha256,
            required_carrier_fields_sha256,
            required_carrier_field_count: parse_u64(
                row_value(&row, "required_carrier_field_count")?,
                &format!("{case_id}.required_carrier_field_count"),
            )?,
            estimated_rows: parse_u64(
                row_value(&row, "estimated_rows")?,
                &format!("{case_id}.estimated_rows"),
            )?,
            estimated_cells: parse_u64(
                row_value(&row, "estimated_cells")?,
                &format!("{case_id}.estimated_cells"),
            )?,
            estimated_uncompressed_bytes: parse_u64(
                row_value(&row, "estimated_uncompressed_bytes")?,
                &format!("{case_id}.estimated_uncompressed_bytes"),
            )?,
            source_author: factor.source_author.clone(),
            source_author_provenance: factor.source_author_provenance.clone(),
            factor,
            parity_row_sha256: row.row_sha256,
        });
    }
    if cases.is_empty() {
        return Err(contract_error("no admitted parity cases"));
    }
    if technical_prefilter_rows != profile.technical_prefilter_rows
        || !same_case_id_roster(&additive_case_ids, profile.additive_case_ids)
    {
        return Err(contract_error(
            "parity catalog cohort differs from the closed profile selection",
        ));
    }
    if cases.len() as u64 != profile.admitted_cases
        || !same_case_id_roster(&admitted_case_ids, profile.admitted_case_ids)
    {
        return Err(contract_error(format!(
            "admitted parity case roster differs from profile {}",
            profile.admitted_cases
        )));
    }
    if cases.len() as u64 > max_admitted_cases {
        return Err(FactorError::ResourceLimit {
            detail: "admitted cases exceed max_admitted_cases".to_string(),
        });
    }
    Ok(cases)
}

#[derive(Debug, Clone)]
struct ReviewRow {
    review_row_sha256: String,
    harness_author: String,
    harness_author_provenance: String,
}

fn canonical_review_row(row: &toml::Table) -> Result<Vec<u8>, FactorError> {
    exact_keys(row, &PARITY_REVIEW_CASE_KEYS, "parity review case")?;
    let mut bytes = Vec::new();
    for key in PARITY_REVIEW_CASE_KEYS {
        let value = string(row.get(key), &format!("parity review case.{key}"))?;
        bytes.extend_from_slice(&(key.len() as u64).to_be_bytes());
        bytes.extend_from_slice(key.as_bytes());
        bytes.extend_from_slice(&(value.len() as u64).to_be_bytes());
        bytes.extend_from_slice(value.as_bytes());
    }
    Ok(bytes)
}

fn validate_parity_review(
    path: &Path,
    contract: &RustHarnessContract,
    cases: &[ParityCase],
) -> Result<(String, HashMap<String, ReviewRow>), FactorError> {
    let (bytes, text) = read_canonical_text(path, "parity review")?;
    require_flat_toml_source_order(
        &text,
        Some("[[cases]]"),
        &PARITY_REVIEW_TOP_LEVEL_KEYS[..PARITY_REVIEW_TOP_LEVEL_KEYS.len() - 1],
        &PARITY_REVIEW_CASE_KEYS,
        "parity review",
    )?;
    let receipt_sha256 = sha256_hex(&bytes);
    let root: toml::Table = toml::from_str(&text)
        .map_err(|error| contract_error(format!("malformed parity review: {error}")))?;
    exact_keys(&root, &PARITY_REVIEW_TOP_LEVEL_KEYS, "parity review")?;
    if integer(root.get("schema_version"), "parity_review.schema_version")? != 1
        || string(root.get("corpus_sha256"), "parity_review.corpus_sha256")?
            != contract.corpus_sha256
        || string(root.get("contract_sha256"), "parity_review.contract_sha256")?
            != contract.contract_sha256
        || string(
            root.get("factor_catalog_sha256"),
            "parity_review.factor_catalog_sha256",
        )? != contract.factor_catalog_sha256
        || string(root.get("parity_sha256"), "parity_review.parity_sha256")?
            != contract.parity_sha256
        || string(
            root.get("code_manifest_sha256"),
            "parity_review.code_manifest_sha256",
        )? != contract.code_manifest_sha256
        || integer(
            root.get("admitted_case_count"),
            "parity_review.admitted_case_count",
        )? != cases.len() as u64
    {
        return Err(contract_error("parity review header identity mismatch"));
    }
    let reviewer = string(root.get("reviewer"), "parity_review.reviewer")?;
    let reviewer_provenance = string(
        root.get("reviewer_provenance"),
        "parity_review.reviewer_provenance",
    )?;
    if reviewer == contract.harness_author
        && reviewer_provenance == contract.harness_author_provenance
    {
        return Err(contract_error(
            "parity reviewer must be independent of the harness author",
        ));
    }
    let rows = root
        .get("cases")
        .and_then(toml::Value::as_array)
        .ok_or_else(|| contract_error("parity_review.cases must be an array of tables"))?;
    if rows.len() != cases.len() {
        return Err(contract_error("parity review case count mismatch"));
    }
    let mut result = HashMap::with_capacity(rows.len());
    for (ordinal, (raw, case)) in rows.iter().zip(cases).enumerate() {
        let row = table(raw, &format!("parity_review.cases[{ordinal}]"))?;
        exact_keys(
            row,
            &PARITY_REVIEW_CASE_KEYS,
            &format!("parity_review.cases[{ordinal}]"),
        )?;
        for (key, expected) in [
            ("case_id", case.case_id.as_str()),
            ("parity_row_sha256", case.parity_row_sha256.as_str()),
            (
                "authority_sha256",
                case.factor
                    .authority
                    .as_ref()
                    .map(|span| span.sha256.as_str())
                    .ok_or_else(|| contract_error("admitted case lacks authority span"))?,
            ),
            ("lowering_id", case.authority_lowering_id.as_str()),
            ("lowering_sha256", case.authority_lowering_sha256.as_str()),
            ("source_author", case.source_author.as_str()),
            (
                "source_author_provenance",
                case.source_author_provenance.as_str(),
            ),
            ("harness_author", contract.harness_author.as_str()),
            (
                "harness_author_provenance",
                contract.harness_author_provenance.as_str(),
            ),
            ("verdict", "PASS"),
        ] {
            if string(row.get(key), &format!("review[{ordinal}].{key}"))? != expected {
                return Err(contract_error(format!(
                    "parity review case {} {key} mismatch",
                    case.case_id
                )));
            }
        }
        result.insert(
            case.case_id.clone(),
            ReviewRow {
                review_row_sha256: sha256_hex(&canonical_review_row(row)?),
                harness_author: contract.harness_author.clone(),
                harness_author_provenance: contract.harness_author_provenance.clone(),
            },
        );
    }
    Ok((receipt_sha256, result))
}

impl BoundCatalogSources {
    fn extract_span(
        &self,
        role: CatalogSourceRole,
        source: &CatalogSourceSpan,
        label: &str,
    ) -> Result<String, FactorError> {
        require_sha256(&source.sha256, &format!("{label}.sha256"))?;
        let store = self.policy.route(role, &source.source_file, label)?;
        let bytes = match store {
            CatalogSourceStore::Corpus => self.corpus_bytes.get(&source.source_file),
            CatalogSourceStore::Repository => self.authority_bytes.get(&source.source_file),
        }
        .ok_or_else(|| contract_error(format!("{label} was not verified under its role root")))?;
        let start = usize::try_from(source.start_byte)
            .map_err(|_| contract_error(format!("{label} span start overflows usize")))?;
        let end = usize::try_from(source.end_byte)
            .map_err(|_| contract_error(format!("{label} span end overflows usize")))?;
        if start >= end {
            return Err(contract_error(format!("{label} span is empty or reversed")));
        }
        let span = bytes
            .get(start..end)
            .ok_or_else(|| contract_error(format!("{label} span is out of bounds")))?;
        if span.contains(&b'\r') || sha256_hex(span) != source.sha256 {
            return Err(contract_error(format!(
                "{label} range SHA identity mismatch"
            )));
        }
        std::str::from_utf8(span)
            .map(str::to_string)
            .map_err(|error| contract_error(format!("{label} span is not UTF-8: {error}")))
    }
}

fn corpus_root_from_env() -> Result<PathBuf, FactorError> {
    let value = std::env::var_os("ALFARS_EXPR_CORPUS_ROOT")
        .ok_or_else(|| contract_error("ALFARS_EXPR_CORPUS_ROOT is required"))?;
    let path = PathBuf::from(value);
    if !path.is_absolute() {
        return Err(contract_error(
            "ALFARS_EXPR_CORPUS_ROOT must be an absolute path",
        ));
    }
    Ok(path)
}

#[derive(Default)]
struct Canonical(Vec<u8>);

impl Canonical {
    fn u8(&mut self, value: u8) {
        self.0.push(value);
    }

    fn u32(&mut self, value: u32) {
        self.0.extend_from_slice(&value.to_be_bytes());
    }

    fn u64(&mut self, value: u64) {
        self.0.extend_from_slice(&value.to_be_bytes());
    }

    fn bool(&mut self, value: bool) {
        self.u8(u8::from(value));
    }

    fn bytes(&mut self, value: &[u8]) {
        self.u64(value.len() as u64);
        self.0.extend_from_slice(value);
    }

    fn text(&mut self, value: &str) {
        self.bytes(value.as_bytes());
    }
}

fn percent_encode_evidence(value: &str) -> String {
    let mut output = String::new();
    for byte in value.as_bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'~' | b'/' | b':') {
            output.push(char::from(*byte));
        } else {
            output.push_str(&format!("%{byte:02X}"));
        }
    }
    output
}

fn field_set_sha256(fields: &[String]) -> String {
    let domain = b"expr-corpus-token-set.v1";
    let mut sorted = fields.to_vec();
    sorted.sort_by(|left, right| left.as_bytes().cmp(right.as_bytes()));
    let mut canonical = Canonical::default();
    canonical.bytes(domain);
    canonical.u64(sorted.len() as u64);
    for field in sorted {
        canonical.text(&field);
    }
    sha256_hex(&canonical.0)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FixedEnvelopeBreakdown {
    rust_stream_value_f64_bytes: u64,
    rust_stream_missing_bytes: u64,
    rust_comparison_clone_f64_bytes: u64,
    rust_comparison_clone_missing_bytes: u64,
    rust_compact_bits_bytes: u64,
    rust_compact_missing_bytes: u64,
    rust_date_axis_bytes: u64,
    rust_instrument_axis_bytes: u64,
    scalar_streaming_state: u64,
    rust_required_bytes: u64,
    python_final_value_bytes: u64,
    python_final_missing_bytes: u64,
    python_result_bits_bytes: u64,
    python_non_f64_numeric_scratch: u64,
    python_required_bytes: u64,
    required_bytes: u64,
    envelope_bytes: u64,
    margin_bytes: u64,
}

fn v2_fixed_envelope_breakdown(
    dense_rows: u64,
    date_count: u64,
    symbol_count: u64,
) -> Result<FixedEnvelopeBreakdown, FactorError> {
    // Dedicated expression-temporary, selected-carrier, participation, and
    // Parquet reader/writer terms are excluded here.  This fixed component
    // computes each implementation separately, then takes the component
    // maximum. Every governed plane is named below; widths come from the
    // production Rust carriers rather than a trusted contract number.
    let f64_bytes = std::mem::size_of::<f64>() as u64;
    let missing_bytes = std::mem::size_of::<Option<MissingReason>>() as u64;
    let compact_bits_bytes = std::mem::size_of::<u64>() as u64;
    let compact_missing_bytes = std::mem::size_of::<u8>() as u64;
    let date_bytes = std::mem::size_of::<TradingDate>() as u64;
    let instrument_bytes = std::mem::size_of::<InstrumentId>() as u64;
    let rust_stream_value_f64_bytes = checked_mul(
        dense_rows,
        f64_bytes,
        "fixed Rust stream FactorValue values",
    )?;
    let rust_stream_missing_bytes = checked_mul(
        dense_rows,
        missing_bytes,
        "fixed Rust stream FactorValue missing",
    )?;
    let rust_comparison_clone_f64_bytes = checked_mul(
        dense_rows,
        f64_bytes,
        "fixed Rust comparison FactorValue clone values",
    )?;
    let rust_comparison_clone_missing_bytes = checked_mul(
        dense_rows,
        missing_bytes,
        "fixed Rust comparison FactorValue clone missing",
    )?;
    let rust_compact_bits_bytes =
        checked_mul(dense_rows, compact_bits_bytes, "fixed Rust compact bits")?;
    let rust_compact_missing_bytes = checked_mul(
        dense_rows,
        compact_missing_bytes,
        "fixed Rust compact missing",
    )?;
    let rust_date_axis_bytes = checked_mul(
        checked_mul(date_count, date_bytes, "fixed Rust date-axis bytes")?,
        4,
        "fixed Rust date-axis copies",
    )?;
    let rust_instrument_axis_bytes = checked_mul(
        checked_mul(
            symbol_count,
            instrument_bytes,
            "fixed Rust instrument-axis bytes",
        )?,
        4,
        "fixed Rust instrument-axis copies",
    )?;
    let scalar_streaming_state = checked_mul(
        4,
        u64::try_from(PanelCore::CANONICAL_WIRE_MAX_WRITE_BYTES)
            .map_err(|_| contract_error("PanelWire scalar bound does not fit u64"))?,
        "fixed scalar streaming state",
    )?;
    let rust_required_bytes = [
        rust_stream_value_f64_bytes,
        rust_stream_missing_bytes,
        rust_comparison_clone_f64_bytes,
        rust_comparison_clone_missing_bytes,
        rust_compact_bits_bytes,
        rust_compact_missing_bytes,
        rust_date_axis_bytes,
        rust_instrument_axis_bytes,
        scalar_streaming_state,
    ]
    .into_iter()
    .try_fold(0, |total, value| {
        checked_add(total, value, "fixed Rust production stages")
    })?;
    let python_final_value_bytes = checked_mul(dense_rows, f64_bytes, "fixed Python final values")?;
    let python_final_missing_bytes = checked_mul(
        dense_rows,
        compact_missing_bytes,
        "fixed Python final missing",
    )?;
    let python_result_bits_bytes = checked_mul(
        dense_rows,
        compact_bits_bytes,
        "fixed Python copied result bits",
    )?;
    let python_non_f64_numeric_scratch = checked_mul(
        dense_rows,
        f64_bytes,
        "fixed Python non-f64 numeric scratch",
    )?;
    let python_required_bytes = [
        python_final_value_bytes,
        python_final_missing_bytes,
        python_result_bits_bytes,
        python_non_f64_numeric_scratch,
    ]
    .into_iter()
    .try_fold(0, |total, value| {
        checked_add(total, value, "fixed Python production stages")
    })?;
    let required_bytes = rust_required_bytes.max(python_required_bytes);
    if required_bytes > V2_PRODUCTION_FIXED_ENVELOPE_BYTES {
        return Err(FactorError::ResourceLimit {
            detail: "fixed production stages exceed the v2 envelope".to_string(),
        });
    }
    Ok(FixedEnvelopeBreakdown {
        rust_stream_value_f64_bytes,
        rust_stream_missing_bytes,
        rust_comparison_clone_f64_bytes,
        rust_comparison_clone_missing_bytes,
        rust_compact_bits_bytes,
        rust_compact_missing_bytes,
        rust_date_axis_bytes,
        rust_instrument_axis_bytes,
        scalar_streaming_state,
        rust_required_bytes,
        python_final_value_bytes,
        python_final_missing_bytes,
        python_result_bits_bytes,
        python_non_f64_numeric_scratch,
        python_required_bytes,
        required_bytes,
        envelope_bytes: V2_PRODUCTION_FIXED_ENVELOPE_BYTES,
        margin_bytes: V2_PRODUCTION_FIXED_ENVELOPE_BYTES - required_bytes,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ArtifactResourceArithmetic {
    exact_cells: u64,
    ceiling_cells: u64,
    carrier_payload_bytes: u64,
    exact_compact_bytes: u64,
    exact_reproduction_base_bytes: u64,
    exact_reproduction_peak_bytes: u64,
    exact_differential_base_bytes: u64,
    exact_differential_peak_bytes: u64,
    ceiling_compact_bytes: u64,
    ceiling_reproduction_base_bytes: u64,
    ceiling_reproduction_peak_bytes: u64,
    ceiling_reproduction_budget_margin_bytes: u64,
    ceiling_differential_base_bytes: u64,
    ceiling_differential_peak_bytes: u64,
}

fn artifact_resource_arithmetic(
    exact_case_count: u64,
    ceiling_case_count: u64,
    dense_rows: u64,
    physical_format_allowance_bytes: u64,
    local_artifact_budget_bytes: u64,
) -> Result<ArtifactResourceArithmetic, FactorError> {
    if exact_case_count == 0 || ceiling_case_count < exact_case_count {
        return Err(contract_error(
            "artifact case ceiling must cover a nonempty exact cohort",
        ));
    }
    let exact_cells = checked_mul(exact_case_count, dense_rows, "exact artifact cells")?;
    let ceiling_cells = checked_mul(ceiling_case_count, dense_rows, "ceiling artifact cells")?;
    let compact_cell_bytes = checked_add(
        std::mem::size_of::<u64>() as u64,
        std::mem::size_of::<u8>() as u64,
        "compact result cell bytes",
    )?;
    let exact_compact_bytes = checked_mul(
        exact_cells,
        compact_cell_bytes,
        "exact compact result bytes",
    )?;
    let ceiling_compact_bytes = checked_mul(
        ceiling_cells,
        compact_cell_bytes,
        "ceiling compact result bytes",
    )?;
    let carrier_field_bytes = checked_add(
        checked_mul(
            2,
            std::mem::size_of::<u64>() as u64,
            "carrier f64/bit bytes",
        )?,
        std::mem::size_of::<u8>() as u64,
        "carrier field bytes",
    )?;
    let carrier_row_bytes = checked_add(
        checked_mul(9, carrier_field_bytes, "nine-field carrier bytes")?,
        std::mem::size_of::<u8>() as u64,
        "carrier participation byte",
    )?;
    let carrier_payload_bytes = checked_mul(
        dense_rows,
        carrier_row_bytes,
        "carrier logical payload bytes",
    )?;
    let graph = |compact: u64, cells: u64, qualifier: &str| {
        let reproduction_base = checked_add(
            carrier_payload_bytes,
            checked_mul(3, compact, &format!("{qualifier} A/A/B result bytes"))?,
            &format!("{qualifier} reproduction base"),
        )?;
        let reproduction_peak = checked_add(
            reproduction_base,
            physical_format_allowance_bytes,
            &format!("{qualifier} reproduction peak"),
        )?;
        let differential_base = checked_add(
            checked_add(
                carrier_payload_bytes,
                checked_mul(2, compact, &format!("{qualifier} A/A result bytes"))?,
                &format!("{qualifier} differential retained bytes"),
            )?,
            cells,
            &format!("{qualifier} differential match bytes"),
        )?;
        let differential_peak = checked_add(
            differential_base,
            physical_format_allowance_bytes,
            &format!("{qualifier} differential peak"),
        )?;
        Ok::<_, FactorError>((
            reproduction_base,
            reproduction_peak,
            differential_base,
            differential_peak,
        ))
    };
    let (
        exact_reproduction_base_bytes,
        exact_reproduction_peak_bytes,
        exact_differential_base_bytes,
        exact_differential_peak_bytes,
    ) = graph(exact_compact_bytes, exact_cells, "exact")?;
    let (
        ceiling_reproduction_base_bytes,
        ceiling_reproduction_peak_bytes,
        ceiling_differential_base_bytes,
        ceiling_differential_peak_bytes,
    ) = graph(ceiling_compact_bytes, ceiling_cells, "ceiling")?;
    if ceiling_reproduction_peak_bytes > local_artifact_budget_bytes
        || ceiling_differential_peak_bytes > local_artifact_budget_bytes
    {
        return Err(FactorError::ResourceLimit {
            detail: "artifact ceiling exceeds the local artifact budget".to_string(),
        });
    }
    Ok(ArtifactResourceArithmetic {
        exact_cells,
        ceiling_cells,
        carrier_payload_bytes,
        exact_compact_bytes,
        exact_reproduction_base_bytes,
        exact_reproduction_peak_bytes,
        exact_differential_base_bytes,
        exact_differential_peak_bytes,
        ceiling_compact_bytes,
        ceiling_reproduction_base_bytes,
        ceiling_reproduction_peak_bytes,
        ceiling_reproduction_budget_margin_bytes: local_artifact_budget_bytes
            - ceiling_reproduction_peak_bytes,
        ceiling_differential_base_bytes,
        ceiling_differential_peak_bytes,
    })
}

fn v2_artifact_resource_arithmetic(
    contract: &RustHarnessContract,
) -> Result<ArtifactResourceArithmetic, FactorError> {
    let arithmetic = artifact_resource_arithmetic(
        contract.profile.admitted_cases,
        contract.profile.parity_rows,
        contract.expected_dense_row_count,
        contract.physical_format_allowance_bytes,
        contract.budgets.local_artifact_budget_bytes,
    )?;
    if arithmetic.exact_reproduction_peak_bytes != V2_EXACT_REPRODUCTION_PEAK_BYTES
        || arithmetic.ceiling_reproduction_peak_bytes != V2_CEILING_REPRODUCTION_PEAK_BYTES
    {
        return Err(contract_error(
            "broad-alpha artifact arithmetic differs from the checked 9/105 plan",
        ));
    }
    Ok(arithmetic)
}

fn requirement_row(
    fields: &[&str],
    temporary_f64_arrays: u64,
    temporary_u8_arrays: u64,
    fixed_bytes: u64,
) -> CarrierRequirementContract {
    let fields = fields
        .iter()
        .map(|field| (*field).to_string())
        .collect::<Vec<_>>();
    CarrierRequirementContract {
        requirement_id: field_set_sha256(&fields),
        fields,
        temporary_f64_arrays,
        temporary_u8_arrays,
        fixed_bytes,
    }
}

fn expected_carrier_requirements(
    profile: CatalogProfile,
) -> BTreeMap<String, CarrierRequirementContract> {
    let rows = if profile.catalog_schema == MTM_ONLY_V1_PROFILE.catalog_schema {
        vec![requirement_row(&["close"], 4, 5, LEGACY_V1_FIXED_BYTES)]
    } else {
        vec![
            requirement_row(&["close"], 4, 5, V2_PRODUCTION_FIXED_ENVELOPE_BYTES),
            requirement_row(
                &["high", "low", "open"],
                5,
                6,
                V2_PRODUCTION_FIXED_ENVELOPE_BYTES,
            ),
            requirement_row(&["close", "open"], 5, 6, V2_PRODUCTION_FIXED_ENVELOPE_BYTES),
            requirement_row(
                &["close", "high", "low", "open"],
                9,
                8,
                V2_PRODUCTION_FIXED_ENVELOPE_BYTES,
            ),
            requirement_row(&["close", "high"], 3, 5, V2_PRODUCTION_FIXED_ENVELOPE_BYTES),
            requirement_row(&["close", "low"], 3, 5, V2_PRODUCTION_FIXED_ENVELOPE_BYTES),
            requirement_row(&["close", "vwap"], 3, 5, V2_PRODUCTION_FIXED_ENVELOPE_BYTES),
        ]
    };
    rows.into_iter()
        .map(|row| (row.requirement_id.clone(), row))
        .collect()
}

fn validate_declared_carrier_requirements(
    contract: &RustHarnessContract,
) -> Result<(), FactorError> {
    if contract.requirements != expected_carrier_requirements(contract.profile) {
        return Err(contract_error(format!(
            "{} carrier requirements differ from production liveness",
            contract.profile.lowering_profile
        )));
    }
    if contract.profile.catalog_schema == BROAD_ALPHA_BATCH_1_V2_PROFILE.catalog_schema {
        let breakdown = v2_fixed_envelope_breakdown(
            contract.expected_dense_row_count,
            contract.expected_date_count,
            contract.expected_symbol_count,
        )?;
        if breakdown.envelope_bytes != V2_PRODUCTION_FIXED_ENVELOPE_BYTES {
            return Err(contract_error("v2 fixed resource envelope drift"));
        }
    }
    Ok(())
}

fn rust_checked_f64_floor(fields: &[String]) -> Option<u64> {
    match fields
        .iter()
        .map(String::as_str)
        .collect::<Vec<_>>()
        .as_slice()
    {
        ["close"] => Some(3),
        ["high", "low", "open"] | ["close", "open"] => Some(5),
        ["close", "high", "low", "open"] => Some(9),
        ["close", "high"] | ["close", "low"] | ["close", "vwap"] => Some(3),
        _ => None,
    }
}

fn validate_checked_requirement_liveness(
    contract: &RustHarnessContract,
    cases: &[PreparedCorpusCase],
) -> Result<(), FactorError> {
    let mut derived = BTreeMap::<String, u64>::new();
    for case in cases {
        let fields = canonical_checked_carrier_fields(
            &case.checked,
            Frequency::D1,
            &format!("{}.resource", case.catalog.case_id),
        )?;
        let requirement_id = field_set_sha256(&fields);
        if requirement_id != case.catalog.required_carrier_fields_sha256 {
            return Err(contract_error(format!(
                "{} checked resource field hash differs",
                case.catalog.case_id
            )));
        }
        let nodes = u64::try_from(case.checked.structural().unique_nodes())
            .map_err(|_| contract_error("checked expression node count does not fit u64"))?;
        derived
            .entry(requirement_id)
            .and_modify(|maximum| *maximum = (*maximum).max(nodes))
            .or_insert(nodes);
    }
    let expected = expected_carrier_requirements(contract.profile);
    if derived.len() != expected.len() {
        return Err(contract_error(
            "checked expression resource field-set count differs from the contract",
        ));
    }
    for (requirement_id, row) in expected {
        let checked_nodes = derived
            .get(&requirement_id)
            .copied()
            .ok_or_else(|| contract_error("checked resource requirement is absent"))?;
        let rust_floor = rust_checked_f64_floor(&row.fields)
            .ok_or_else(|| contract_error("checked resource field set is unknown"))?;
        if checked_nodes != rust_floor || contract.requirements.get(&requirement_id) != Some(&row) {
            return Err(contract_error(format!(
                "requirement {requirement_id} differs from checked-expression liveness"
            )));
        }
    }
    Ok(())
}

fn canonical_checked_carrier_fields(
    checked: &CheckedExpr,
    carrier_frequency: Frequency,
    label: &str,
) -> Result<Vec<String>, FactorError> {
    let mut fields = Vec::with_capacity(checked.referenced_fields().len());
    for field in checked.referenced_fields() {
        let (frequency, name) = split_field(field.as_str());
        let frequency = frequency.unwrap_or(Frequency::D1);
        if frequency != carrier_frequency {
            return Err(contract_error(format!(
                "{label} checked field {} has frequency {frequency:?}, expected {carrier_frequency:?}",
                field.as_str()
            )));
        }
        fields.push(name.to_string());
    }
    fields.sort();
    fields.dedup();
    Ok(fields)
}

fn validate_checked_carrier_field_closure(
    checked: &CheckedExpr,
    carrier_frequency: Frequency,
    required_field_count: u64,
    required_fields_sha256: &str,
    label: &str,
) -> Result<(), FactorError> {
    let fields = canonical_checked_carrier_fields(checked, carrier_frequency, label)?;
    if fields.len() as u64 != required_field_count
        || field_set_sha256(&fields) != required_fields_sha256
    {
        return Err(contract_error(format!(
            "{label} checked field closure differs from parity admission"
        )));
    }
    Ok(())
}

#[derive(Debug, Clone)]
struct PreparedCorpusCase {
    catalog: ParityCase,
    checked: CheckedExpr,
    review: ReviewRow,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct ArtifactRecord {
    name: String,
    relative_path: String,
    byte_length: u64,
    sha256: String,
    logical_sha256: String,
    row_count: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct FactorContractRecord {
    factor_ordinal: u32,
    case_id: String,
    registered_factor_id: u64,
    checked_canonical_text: String,
    factor_key: String,
    output_frequency: String,
    market: String,
    market_version: String,
    coverage_start: String,
    coverage_end: String,
    min_coverage_f64_bits_hex: String,
    expected_missing_ratio_f64_bits_hex: String,
    changes_watch: bool,
    premise_count: u64,
    dependency_dataset_key: String,
    dependency_role: String,
    cs_pipeline: String,
    operator_refs: Vec<String>,
    gate_definition_doc: String,
    gate_inspection_report: String,
    gate_code_id: String,
    gate_version: String,
    gate_author: String,
    gate_dependency_dataset_key: String,
    factor_contract_template_sha256: String,
    factor_contract_registered_sha256: String,
    gate_evidence_sha256: String,
    alias_of_case_id: String,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct PythonRunManifest {
    schema_version: u64,
    implementation: String,
    generation: String,
    tool_identity: String,
    contract_sha256: String,
    carrier_manifest_sha256: String,
    catalog_sha256: String,
    parity_review_sha256: String,
    code_manifest_sha256: String,
    symbol_authority_sha256: String,
    panel_version_sha256: String,
    factor_count: u64,
    dense_rows_per_factor: u64,
    total_cells: u64,
    metadata: ArtifactRecord,
    partitions: Vec<ArtifactRecord>,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct RustRunManifest {
    schema_version: u64,
    implementation: String,
    generation: String,
    tool_identity: String,
    contract_sha256: String,
    carrier_manifest_sha256: String,
    catalog_sha256: String,
    parity_review_sha256: String,
    code_manifest_sha256: String,
    symbol_authority_sha256: String,
    panel_version_sha256: String,
    factor_count: u64,
    dense_rows_per_factor: u64,
    total_cells: u64,
    factor_contracts: Vec<FactorContractRecord>,
    metadata: ArtifactRecord,
    partitions: Vec<ArtifactRecord>,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct ReproductionProduct {
    name: String,
    factor_ordinal: i64,
    a_relative_path: String,
    a_byte_length: u64,
    a_sha256: String,
    a_logical_sha256: String,
    a_row_count: u64,
    b_relative_path: String,
    b_byte_length: u64,
    b_sha256: String,
    b_logical_sha256: String,
    b_row_count: u64,
    equal_bytes: bool,
    equal_logical: bool,
    equal_rows: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct DeleteTarget {
    relative_path: String,
    byte_length: u64,
    sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct ReproductionIntent {
    schema_version: u64,
    implementation: String,
    tool_identity: String,
    contract_sha256: String,
    carrier_manifest_sha256: String,
    catalog_sha256: String,
    parity_review_sha256: String,
    code_manifest_sha256: String,
    generation_a_manifest_sha256: String,
    generation_b_manifest_sha256: String,
    equal_product_count: u64,
    equal_cell_count: u64,
    all_equal: bool,
    generation_b_root_name: String,
    products: Vec<ReproductionProduct>,
    delete_targets: Vec<DeleteTarget>,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct ReproductionFinal {
    schema_version: u64,
    implementation: String,
    tool_identity: String,
    contract_sha256: String,
    carrier_manifest_sha256: String,
    catalog_sha256: String,
    parity_review_sha256: String,
    code_manifest_sha256: String,
    generation_a_manifest_sha256: String,
    generation_b_manifest_sha256: String,
    equal_product_count: u64,
    equal_cell_count: u64,
    all_equal: bool,
    generation_b_root_name: String,
    intent_sha256: String,
    deleted_target_count: u64,
    all_targets_absent: bool,
    products: Vec<ReproductionProduct>,
    delete_targets: Vec<DeleteTarget>,
}

#[derive(Debug, Clone)]
struct PythonCompletion {
    carrier_manifest_sha256: String,
    parity_review_sha256: String,
    factor_count: u64,
    dense_rows_per_factor: u64,
    total_cells: u64,
}

#[derive(Debug, Clone)]
struct LoadedPythonRun {
    sha256: String,
    manifest: PythonRunManifest,
}

#[derive(Debug, Clone)]
struct LoadedRustRun {
    path: PathBuf,
    sha256: String,
    manifest: RustRunManifest,
}

#[derive(Debug, Clone)]
struct RegisteredCase {
    prepared: PreparedCorpusCase,
    factor_id: FactorId,
    alias_of_case_id: Option<String>,
    evidence: GateEvidence,
    record: FactorContractRecord,
}

fn canonical_gate_digest(record: &FactorContractRecord) -> String {
    let mut value = Canonical::default();
    value.text("alfars.expr-corpus-gate-evidence.v1");
    value.text(&record.gate_definition_doc);
    value.text(&record.gate_inspection_report);
    value.text(&record.gate_code_id);
    value.text(&record.gate_version);
    value.text(&record.gate_author);
    value.text(&record.gate_dependency_dataset_key);
    sha256_hex(&value.0)
}

fn canonical_contract_digest(record: &FactorContractRecord, id: u64) -> String {
    let mut value = Canonical::default();
    value.text("alfars.expr-corpus-factor-contract.v1");
    value.u64(id);
    value.text(&record.checked_canonical_text);
    value.text(&record.factor_key);
    value.text(&record.output_frequency);
    value.text(&record.market);
    value.text(&record.market_version);
    value.text(&record.coverage_start);
    value.text(&record.coverage_end);
    value.text(&record.min_coverage_f64_bits_hex);
    value.text(&record.expected_missing_ratio_f64_bits_hex);
    value.bool(record.changes_watch);
    value.u64(record.premise_count);
    value.text(&record.dependency_dataset_key);
    value.text(&record.dependency_role);
    value.text(&record.cs_pipeline);
    value.u64(record.operator_refs.len() as u64);
    for operator in &record.operator_refs {
        value.text(operator);
    }
    sha256_hex(&value.0)
}

fn checked_cases(
    sources: &BoundCatalogSources,
    cases: Vec<ParityCase>,
    reviews: &HashMap<String, ReviewRow>,
    operators: &OperatorRegistry,
) -> Result<Vec<PreparedCorpusCase>, FactorError> {
    let mut result = Vec::with_capacity(cases.len());
    for case in cases {
        let authority = case
            .factor
            .authority
            .as_ref()
            .ok_or_else(|| contract_error(format!("{} lacks authority", case.case_id)))?;
        let _ = sources.extract_span(
            CatalogSourceRole::Authority,
            authority,
            &format!("{}.authority", case.case_id),
        )?;
        if let Some(reference) = &case.factor.reference_expression {
            let _ = sources.extract_span(
                CatalogSourceRole::ReferenceExpression,
                reference,
                &format!("{}.reference_expression", case.case_id),
            )?;
        }
        let unified = case
            .factor
            .unified
            .as_ref()
            .ok_or_else(|| contract_error(format!("{} lacks unified input", case.case_id)))?;
        let source = sources.extract_span(
            CatalogSourceRole::Unified,
            unified,
            &format!("{}.unified", case.case_id),
        )?;
        let checked = match parse_checked_expression(&source, operators) {
            Ok(checked) => checked,
            Err(expression_error) => parse_checked_program(&source, operators).map_err(|program_error| {
                contract_error(format!(
                    "{} checked expression/program rejection: expression={expression_error:?}; program={program_error:?}",
                    case.case_id
                ))
            })?,
        };
        checked.require_executable(operators)?;
        if checked.root_frequency() != Frequency::D1
            || checked.root_type() != super::ValueType::Scalar
        {
            return Err(contract_error(format!(
                "{} is not an executable D1 scalar",
                case.case_id
            )));
        }
        validate_checked_carrier_field_closure(
            &checked,
            Frequency::D1,
            case.required_carrier_field_count,
            &case.required_carrier_fields_sha256,
            &case.case_id,
        )?;
        let review = reviews
            .get(&case.case_id)
            .ok_or_else(|| contract_error(format!("{} lacks review row", case.case_id)))?
            .clone();
        result.push(PreparedCorpusCase {
            catalog: case,
            checked,
            review,
        });
    }
    Ok(result)
}

fn register_cases(
    prepared: Vec<PreparedCorpusCase>,
    operators: &OperatorRegistry,
    dataset: alfars_core::ids::DatasetHandle,
    contract: &RustHarnessContract,
    review_sha256: &str,
) -> Result<(FactorRegistry, Vec<RegisteredCase>), FactorError> {
    let graph = DependencyGraph::new();
    let mut registry = FactorRegistry::new(&graph, operators);
    let mut earliest = HashMap::<u64, String>::new();
    let mut registered = Vec::with_capacity(prepared.len());
    for case in prepared {
        let authority = case
            .catalog
            .factor
            .authority
            .as_ref()
            .ok_or_else(|| contract_error("checked case lost authority span"))?;
        let definition_doc = format!(
            "authority:{}#bytes={}:{};sha256={}",
            percent_encode_evidence(&authority.source_file),
            authority.start_byte,
            authority.end_byte,
            authority.sha256
        );
        let inspection_report = format!(
            "parity_review:receipt_sha256={review_sha256};case_id={};review_row_sha256={};parity_row_sha256={}",
            percent_encode_evidence(&case.catalog.case_id),
            case.review.review_row_sha256,
            case.catalog.parity_row_sha256,
        );
        let code_id = format!(
            "{}@sha256:{}",
            contract.profile.gate_code_id_prefix, contract.code_manifest_sha256
        );
        let version = format!(
            "{}@sha256:{}",
            contract.profile.gate_version_prefix, contract.contract_sha256
        );
        let market_version = format!(
            "{}@sha256:{}",
            contract.profile.market_version_prefix, contract.contract_sha256
        );
        let author = format!(
            "source={};source_ref={};harness={};harness_ref={}",
            percent_encode_evidence(&case.catalog.source_author),
            percent_encode_evidence(&case.catalog.source_author_provenance),
            percent_encode_evidence(&case.review.harness_author),
            percent_encode_evidence(&case.review.harness_author_provenance),
        );
        let evidence = GateEvidence {
            definition_doc: definition_doc.clone(),
            inspection_report: inspection_report.clone(),
            code_id: code_id.clone(),
            dependency_data: vec![dataset],
            version: version.clone(),
            author: author.clone(),
        };
        let operator_refs = case
            .checked
            .operator_construction_closure()
            .iter()
            .map(|entry| entry.operator().clone())
            .collect::<Vec<_>>();
        let raw = FactorContract {
            id: FactorId::unassigned(),
            expression: case.checked.normalized().clone(),
            output_freq: Frequency::D1,
            market_params: MarketParamsDecl {
                markets: vec![MarketParams {
                    market: "CN".to_string(),
                    params: Vec::new(),
                    version: market_version.clone(),
                }],
            },
            coverage: CoverageDecl {
                covered_range: Some(
                    DateRange::new(
                        Date::from_civil(2018, 1, 1)
                            .ok_or_else(|| contract_error("invalid fixed coverage start"))?,
                        Date::from_civil(2024, 12, 31)
                            .ok_or_else(|| contract_error("invalid fixed coverage end"))?,
                    )
                    .ok_or_else(|| contract_error("invalid fixed coverage range"))?,
                ),
                min_coverage: 0.0,
                expected_missing_ratio: 1.0,
                changes_watch: false,
            },
            premise: PremiseDecl {
                premises: Vec::new(),
            },
            dependencies: vec![Dependency {
                kind: DependencyKind::Data(dataset),
                role: "primary_panel".to_string(),
            }],
            cs_pipeline: None,
            operator_refs,
        };
        let checked_contract = CheckedFactorContract::check(raw, operators)?;
        let factor_id = registry.register_checked(checked_contract, &evidence)?;
        let id_value = factor_id.as_u64();
        let alias_of_case_id = earliest.get(&id_value).cloned();
        earliest
            .entry(id_value)
            .or_insert_with(|| case.catalog.case_id.clone());
        let operator_refs = case
            .checked
            .operator_construction_closure()
            .iter()
            .map(|entry| entry.operator().0.clone())
            .collect::<Vec<_>>();
        let mut record = FactorContractRecord {
            factor_ordinal: case.catalog.factor_ordinal,
            case_id: case.catalog.case_id.clone(),
            registered_factor_id: id_value,
            checked_canonical_text: case.checked.canonical().to_string(),
            factor_key: case.checked.key().0.clone(),
            output_frequency: "D1".to_string(),
            market: "CN".to_string(),
            market_version,
            coverage_start: "2018-01-01".to_string(),
            coverage_end: "2024-12-31".to_string(),
            min_coverage_f64_bits_hex: format!("{:016x}", 0.0f64.to_bits()),
            expected_missing_ratio_f64_bits_hex: format!("{:016x}", 1.0f64.to_bits()),
            changes_watch: false,
            premise_count: 0,
            dependency_dataset_key: contract.dataset_key.clone(),
            dependency_role: "primary_panel".to_string(),
            cs_pipeline: "<absent>".to_string(),
            operator_refs,
            gate_definition_doc: definition_doc,
            gate_inspection_report: inspection_report,
            gate_code_id: code_id,
            gate_version: version,
            gate_author: author,
            gate_dependency_dataset_key: contract.dataset_key.clone(),
            factor_contract_template_sha256: String::new(),
            factor_contract_registered_sha256: String::new(),
            gate_evidence_sha256: String::new(),
            alias_of_case_id: alias_of_case_id
                .clone()
                .unwrap_or_else(|| "<absent>".to_string()),
        };
        record.factor_contract_template_sha256 = canonical_contract_digest(&record, 0);
        record.factor_contract_registered_sha256 = canonical_contract_digest(&record, id_value);
        record.gate_evidence_sha256 = canonical_gate_digest(&record);
        if registry.get(&factor_id).is_none() {
            return Err(contract_error("registered FactorId is not live"));
        }
        registered.push(RegisteredCase {
            prepared: case,
            factor_id,
            alias_of_case_id,
            evidence,
            record,
        });
    }
    Ok((registry, registered))
}

fn result_schema(symbol_authority_sha256: &str) -> Arc<Schema> {
    Arc::new(Schema::new_with_metadata(
        vec![
            Field::new("value_f64_bits", DataType::UInt64, false),
            Field::new("missing_code", DataType::UInt8, false),
        ],
        HashMap::from([(
            "symbol_authority_sha256".to_string(),
            symbol_authority_sha256.to_string(),
        )]),
    ))
}

fn metadata_schema(symbol_authority_sha256: &str) -> Arc<Schema> {
    Arc::new(Schema::new_with_metadata(
        vec![
            Field::new("factor_ordinal", DataType::UInt32, false),
            Field::new("case_id", DataType::Utf8, false),
            Field::new(
                "unified_expression_sha256",
                DataType::FixedSizeBinary(32),
                false,
            ),
            Field::new("checked_canonical_text", DataType::Utf8, false),
            Field::new("factor_key", DataType::Utf8, false),
            Field::new("registered_factor_id", DataType::UInt64, false),
            Field::new("root_frequency", DataType::Utf8, false),
            Field::new("explicit_dependencies", DataType::Utf8, false),
            Field::new("operator_closure_fingerprints", DataType::Utf8, false),
            Field::new("gate_evidence_sha256", DataType::FixedSizeBinary(32), false),
            Field::new(
                "factor_contract_template_sha256",
                DataType::FixedSizeBinary(32),
                false,
            ),
            Field::new(
                "factor_contract_registered_sha256",
                DataType::FixedSizeBinary(32),
                false,
            ),
            Field::new("alias_of_case_id", DataType::Utf8, true),
        ],
        HashMap::from([(
            "symbol_authority_sha256".to_string(),
            symbol_authority_sha256.to_string(),
        )]),
    ))
}

fn writer_properties(contract: &RustHarnessContract) -> Result<WriterProperties, FactorError> {
    if contract.parquet_compression != "zstd"
        || contract.parquet_compression_level <= 0
        || contract.parquet_use_dictionary
        || contract.parquet_write_statistics
        || contract.parquet_version != "2.6"
        || contract.parquet_data_page_version != "2.0"
    {
        return Err(contract_error(
            "Rust harness supports only frozen zstd/no-dictionary/no-statistics Parquet",
        ));
    }
    let level = ZstdLevel::try_new(contract.parquet_compression_level)
        .map_err(|error| contract_error(format!("invalid ZSTD level: {error}")))?;
    Ok(WriterProperties::builder()
        .set_compression(Compression::ZSTD(level))
        .set_dictionary_enabled(false)
        .set_statistics_enabled(EnabledStatistics::None)
        .set_writer_version(WriterVersion::PARQUET_2_0)
        .set_max_row_group_row_count(Some(contract.parquet_row_group_rows.max(1)))
        .build())
}

fn sync_parent(path: &Path) -> Result<(), FactorError> {
    let parent = path
        .parent()
        .ok_or_else(|| contract_error("artifact has no parent directory"))?;
    alfars_persistence::corpus_fs::sync_directory(parent)
        .map_err(|error| io_error("fsync artifact parent", error))
}

fn validate_parquet_temporary(
    path: &Path,
    expected_batch: &RecordBatch,
    contract: &RustHarnessContract,
) -> Result<(), FactorError> {
    let expected_schema = expected_batch.schema();
    let expected_rows = expected_batch.num_rows() as u64;
    require_regular_nonsymlink(path, "Rust Parquet temporary")?;
    let file = File::open(path).map_err(|error| io_error("open Rust Parquet temporary", error))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|error| contract_error(format!("read Rust Parquet temporary footer: {error}")))?;
    let metadata = builder.metadata();
    let footer_rows = metadata.file_metadata().num_rows();
    if builder.schema().as_ref() != expected_schema.as_ref()
        || metadata.file_metadata().version() != 2
        || footer_rows < 0
        || footer_rows as u64 != expected_rows
    {
        return Err(contract_error(
            "Rust Parquet temporary schema/version/row count differs from v1",
        ));
    }
    let maximum = u64::try_from(contract.parquet_row_group_rows)
        .map_err(|_| contract_error("Rust Parquet row-group maximum does not fit u64"))?;
    if maximum == 0 {
        return Err(contract_error("Rust Parquet row-group maximum is zero"));
    }
    let expected_groups = if expected_rows == 0 {
        0
    } else {
        expected_rows.div_ceil(maximum)
    };
    if metadata.row_groups().len() as u64 != expected_groups {
        return Err(contract_error(
            "Rust Parquet temporary row-group count differs from v1",
        ));
    }
    for (index, group) in metadata.row_groups().iter().enumerate() {
        let consumed = (index as u64)
            .checked_mul(maximum)
            .ok_or_else(|| contract_error("Rust Parquet row-group offset overflow"))?;
        let expected_group_rows = expected_rows.saturating_sub(consumed).min(maximum);
        if group.num_rows() < 0 || group.num_rows() as u64 != expected_group_rows {
            return Err(contract_error(
                "Rust Parquet temporary row-group size differs from v1",
            ));
        }
        for column in group.columns() {
            if !matches!(column.compression(), Compression::ZSTD(_))
                || column.statistics().is_some()
                || column.encodings().any(|encoding| {
                    matches!(
                        encoding,
                        Encoding::PLAIN_DICTIONARY | Encoding::RLE_DICTIONARY
                    )
                })
            {
                return Err(contract_error(
                    "Rust Parquet temporary physical properties differ from v1",
                ));
            }
        }
    }
    let mut reader = builder
        .build()
        .map_err(|error| contract_error(format!("open Rust Parquet temporary reader: {error}")))?;
    let mut decoded_rows = 0u64;
    for decoded in &mut reader {
        let batch = decoded.map_err(|error| {
            contract_error(format!("decode Rust Parquet temporary batch: {error}"))
        })?;
        let decoded_schema = batch.schema();
        // Arrow 58 exposes the file schema metadata on `builder.schema()` above,
        // but omits it from decoded batches. Accept only that omission or an
        // exact copy; fields and nullability remain exact in either case.
        if decoded_schema.fields() != expected_schema.fields()
            || (!decoded_schema.metadata().is_empty()
                && decoded_schema.metadata() != expected_schema.metadata())
        {
            return Err(contract_error(format!(
                "Rust Parquet temporary decoded schema differs from v1: expected {expected_schema:?}, decoded {:?}",
                decoded_schema
            )));
        }
        if let Some((index, (column, field))) = batch
            .columns()
            .iter()
            .zip(expected_schema.fields())
            .enumerate()
            .find(|(_, (column, field))| !field.is_nullable() && column.null_count() != 0)
        {
            return Err(contract_error(format!(
                "Rust Parquet temporary decoded nullability differs from v1 at column {index} ({:?}): expected non-null, decoded {} nulls",
                field.name(),
                column.null_count()
            )));
        }
        let offset = usize::try_from(decoded_rows)
            .map_err(|_| contract_error("Rust Parquet decoded offset does not fit usize"))?;
        for (index, actual) in batch.columns().iter().enumerate() {
            let expected = expected_batch.column(index).slice(offset, batch.num_rows());
            if actual.to_data() != expected.to_data() {
                return Err(contract_error(
                    "Rust Parquet temporary decoded values differ from the input batch",
                ));
            }
        }
        decoded_rows = checked_add(
            decoded_rows,
            batch.num_rows() as u64,
            "Rust Parquet decoded rows",
        )?;
    }
    if decoded_rows != expected_rows {
        return Err(contract_error(
            "Rust Parquet temporary decoded row count differs from footer",
        ));
    }
    Ok(())
}

fn abort_temporary_publication(
    temporary: &Path,
    parent: &Path,
    accounting_root: &Path,
    label: &str,
    contract: &RustHarnessContract,
    reservation: ArtifactTransitionReservation,
    error: FactorError,
) -> Result<(), FactorError> {
    let directory = alfars_persistence::corpus_fs::CorpusDirectory::open(parent)
        .map_err(|error| io_error("bind temporary cleanup parent", error))?;
    match fs::remove_file(temporary) {
        Ok(()) => {}
        Err(remove_error) if remove_error.kind() == std::io::ErrorKind::NotFound => {}
        Err(remove_error) => {
            return Err(io_error(
                &format!("remove failed {label} temporary"),
                remove_error,
            ));
        }
    }
    directory.sync_all().map_err(|sync_error| {
        io_error(
            &format!("fsync {label} parent after temporary cleanup"),
            sync_error,
        )
    })?;
    check_artifact_transition(
        accounting_root,
        0,
        reservation.before_bytes,
        reservation.released_before_bytes,
        contract,
    )?;
    Err(error)
}

fn write_parquet_atomic(
    path: &Path,
    schema: Arc<Schema>,
    batch: &RecordBatch,
    contract: &RustHarnessContract,
    accounting_root: &Path,
    reservation: ArtifactTransitionReservation,
) -> Result<(), FactorError> {
    if target_is_present(path, "Parquet output")? {
        return Err(contract_error(format!(
            "refusing to overwrite artifact {}",
            path.display()
        )));
    }
    let parent = path
        .parent()
        .ok_or_else(|| contract_error("Parquet output lacks parent"))?;
    let future_bytes = if reservation.publication_is_reserved_result {
        0
    } else {
        u64::try_from(batch.get_array_memory_size())
            .map_err(|_| contract_error("Parquet batch size does not fit u64"))?
    };
    check_artifact_transition(
        accounting_root,
        future_bytes,
        reservation.before_bytes,
        reservation.released_before_bytes,
        contract,
    )?;
    fs::create_dir_all(parent).map_err(|error| io_error("create Parquet parent", error))?;
    let parent_file = alfars_persistence::corpus_fs::CorpusDirectory::open(parent)
        .map_err(|error| io_error("bind Parquet publication parent", error))?;
    let temporary = parent.join(format!(
        ".{}.tmp",
        path.file_name()
            .and_then(|name| name.to_str())
            .ok_or_else(|| contract_error("Parquet filename is not UTF-8"))?
    ));
    if target_is_present(&temporary, "Parquet temporary")? {
        return Err(contract_error(format!(
            "stale Parquet temporary exists: {}",
            temporary.display()
        )));
    }
    let properties = writer_properties(contract)?;
    let file = File::options()
        .write(true)
        .create_new(true)
        .open(&temporary)
        .map_err(|error| io_error("create Parquet temporary", error))?;
    let mut writer = match ArrowWriter::try_new(file, schema.clone(), Some(properties)) {
        Ok(writer) => writer,
        Err(error) => {
            return abort_temporary_publication(
                &temporary,
                parent,
                accounting_root,
                "Parquet artifact",
                contract,
                reservation,
                contract_error(format!("open Parquet writer: {error}")),
            );
        }
    };
    let result = writer
        .write(batch)
        .and_then(|_| writer.close())
        .map_err(|error| contract_error(format!("write Parquet artifact: {error}")));
    if let Err(error) = result {
        return abort_temporary_publication(
            &temporary,
            parent,
            accounting_root,
            "Parquet artifact",
            contract,
            reservation,
            error,
        );
    }
    if let Err(error) = File::options()
        .read(true)
        .write(cfg!(windows))
        .open(&temporary)
        .and_then(|file| file.sync_all())
        .map_err(|error| io_error("fsync Parquet temporary", error))
    {
        return abort_temporary_publication(
            &temporary,
            parent,
            accounting_root,
            "Parquet artifact",
            contract,
            reservation,
            error,
        );
    }
    let validation = validate_parquet_temporary(&temporary, batch, contract).and_then(|()| {
        check_artifact_transition(
            accounting_root,
            0,
            reservation.after_bytes,
            reservation.released_after_bytes,
            contract,
        )
    });
    if let Err(error) = validation {
        return abort_temporary_publication(
            &temporary,
            parent,
            accounting_root,
            "Parquet artifact",
            contract,
            reservation,
            error,
        );
    }
    if let Err(error) = alfars_persistence::corpus_fs::rename_no_replace(
        &parent_file,
        temporary
            .file_name()
            .ok_or_else(|| contract_error("Parquet temporary has no filename"))?,
        &parent_file,
        path.file_name()
            .ok_or_else(|| contract_error("Parquet path has no filename"))?,
    )
    .map_err(|error| io_error("publish Parquet artifact without replacement", error))
    {
        return abort_temporary_publication(
            &temporary,
            parent,
            accounting_root,
            "Parquet artifact",
            contract,
            reservation,
            error,
        );
    }
    parent_file
        .sync_all()
        .map_err(|error| io_error("fsync Parquet publication parent", error))?;
    check_artifact_transition(
        accounting_root,
        0,
        reservation.after_bytes,
        reservation.released_after_bytes,
        contract,
    )
}

fn hash_file(path: &Path) -> Result<(u64, String), FactorError> {
    let mut file = File::open(path).map_err(|error| io_error("open artifact for hash", error))?;
    let mut digest = Sha256::new();
    let mut length = 0u64;
    let mut buffer = vec![0u8; 8 * 1024 * 1024];
    loop {
        let read = file
            .read(&mut buffer)
            .map_err(|error| io_error("read artifact for hash", error))?;
        if read == 0 {
            break;
        }
        length = length
            .checked_add(read as u64)
            .ok_or_else(|| contract_error("artifact length overflow"))?;
        digest.update(&buffer[..read]);
    }
    Ok((length, format!("{:x}", digest.finalize())))
}

fn cell_logical_hash(bits: &[u64], missing: &[u8]) -> Result<String, FactorError> {
    if bits.len() != missing.len() {
        return Err(contract_error("cell logical planes differ in length"));
    }
    let mut bit_digest = Sha256::new();
    for value in bits {
        bit_digest.update(value.to_be_bytes());
    }
    let missing_digest = Sha256::digest(missing);
    let mut value = Canonical::default();
    value.text("alfars.expr-corpus-cells.v1");
    value.u64(bits.len() as u64);
    value.0.extend_from_slice(&bit_digest.finalize());
    value.0.extend_from_slice(&missing_digest);
    Ok(sha256_hex(&value.0))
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

fn closure_text(checked: &CheckedExpr) -> String {
    checked
        .operator_construction_closure()
        .iter()
        .map(|entry| {
            format!(
                "{}@{}:{}:{}",
                entry.operator().0,
                entry.operator_version().0,
                entry.construction_schema_version(),
                entry.construction_fingerprint()
            )
        })
        .collect::<Vec<_>>()
        .join(",")
}

fn metadata_logical_hash(
    rows: &[RegisteredCase],
    dataset_key: &str,
) -> Result<String, FactorError> {
    let mut value = Canonical::default();
    value.text("alfars.expr-corpus-rust-factor-metadata.v1");
    value.u64(rows.len() as u64);
    for row in rows {
        value.u32(row.prepared.catalog.factor_ordinal);
        value.text(&row.prepared.catalog.case_id);
        value.text(row.prepared.checked.canonical());
        value.text(&row.prepared.checked.key().0);
        value.0.extend_from_slice(&decode_sha256(
            &row.prepared.catalog.unified_sha256,
            "unified expression SHA-256",
        )?);
        value.u64(row.factor_id.as_u64());
        value.text("D1");
        value.text(&format!("data:{dataset_key}:primary_panel"));
        value.text(&closure_text(&row.prepared.checked));
        for digest in [
            &row.record.gate_evidence_sha256,
            &row.record.factor_contract_template_sha256,
            &row.record.factor_contract_registered_sha256,
        ] {
            value
                .0
                .extend_from_slice(&decode_sha256(digest, "Rust metadata digest")?);
        }
        match &row.alias_of_case_id {
            None => value.u8(0),
            Some(alias) => {
                value.u8(1);
                value.text(alias);
            }
        }
    }
    Ok(sha256_hex(&value.0))
}

fn canonical_toml<T: serde::Serialize>(value: &T, label: &str) -> Result<Vec<u8>, FactorError> {
    let text = toml::to_string(value)
        .map_err(|error| contract_error(format!("serialize {label}: {error}")))?;
    if text.contains('\r') || !text.ends_with('\n') {
        return Err(contract_error(format!(
            "{label} serializer did not produce canonical LF text"
        )));
    }
    Ok(text.into_bytes())
}

#[derive(Debug, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct SharedRunLockWire {
    schema_version: u64,
    tool_identity: String,
    contract_sha256: String,
    owner_implementation: String,
    owner_pid: u64,
}

struct SharedRunLock {
    path: PathBuf,
    parent: File,
    file: File,
    released: bool,
}

#[cfg(unix)]
fn verify_shared_lock_inode(path: &Path, parent: &File, file: &File) -> Result<(), FactorError> {
    let parent_path = path
        .parent()
        .ok_or_else(|| contract_error("shared run lock has no parent"))?;
    let filename = path
        .file_name()
        .ok_or_else(|| contract_error("shared run lock has no filename"))?;
    let parent_descriptor_metadata = parent
        .metadata()
        .map_err(|error| io_error("stat shared run lock parent descriptor", error))?;
    let parent_path_metadata = fs::symlink_metadata(parent_path)
        .map_err(|error| io_error("stat shared run lock parent path", error))?;
    if !parent_descriptor_metadata.is_dir()
        || !parent_path_metadata.is_dir()
        || parent_path_metadata.file_type().is_symlink()
        || parent_descriptor_metadata.dev() != parent_path_metadata.dev()
        || parent_descriptor_metadata.ino() != parent_path_metadata.ino()
    {
        return Err(contract_error(
            "shared corpus run lock parent inode changed or aliases a symlink",
        ));
    }
    let descriptor_metadata = file
        .metadata()
        .map_err(|error| io_error("stat shared run lock descriptor", error))?;
    let relative_metadata =
        rustix::fs::statat(parent, filename, rustix::fs::AtFlags::SYMLINK_NOFOLLOW)
            .map_err(|error| io_error("stat shared run lock relative path", error))?;
    let path_metadata =
        fs::symlink_metadata(path).map_err(|error| io_error("stat shared run lock path", error))?;
    if !descriptor_metadata.is_file()
        || !path_metadata.is_file()
        || path_metadata.file_type().is_symlink()
        || rustix::fs::FileType::from_raw_mode(relative_metadata.st_mode)
            != rustix::fs::FileType::RegularFile
        || descriptor_metadata.nlink() != 1
        || path_metadata.nlink() != 1
        || relative_metadata.st_nlink as u64 != 1
        || descriptor_metadata.dev() != path_metadata.dev()
        || descriptor_metadata.ino() != path_metadata.ino()
        || descriptor_metadata.dev() != relative_metadata.st_dev as u64
        || descriptor_metadata.ino() != relative_metadata.st_ino as u64
    {
        return Err(contract_error(
            "shared corpus run lock is not one direct regular inode",
        ));
    }
    Ok(())
}

impl SharedRunLock {
    #[cfg(unix)]
    fn acquire(
        path: &Path,
        tool_identity: &str,
        contract_sha256: &str,
    ) -> Result<Self, FactorError> {
        require_sha256(contract_sha256, "shared run lock contract_sha256")?;
        let path = canonical_future_cli_path(path, "--run-lock")?;
        let parent = path
            .parent()
            .ok_or_else(|| contract_error("shared run lock has no parent"))?;
        let filename = path
            .file_name()
            .ok_or_else(|| contract_error("shared run lock has no filename"))?;
        let parent_descriptor = rustix::fs::open(
            parent,
            rustix::fs::OFlags::RDONLY
                | rustix::fs::OFlags::DIRECTORY
                | rustix::fs::OFlags::NOFOLLOW
                | rustix::fs::OFlags::CLOEXEC,
            rustix::fs::Mode::empty(),
        )
        .map_err(|error| io_error("open shared run lock parent", error))?;
        let parent_file = File::from(parent_descriptor);
        let descriptor = rustix::fs::openat(
            &parent_file,
            filename,
            rustix::fs::OFlags::RDWR
                | rustix::fs::OFlags::CREATE
                | rustix::fs::OFlags::NOFOLLOW
                | rustix::fs::OFlags::CLOEXEC,
            rustix::fs::Mode::RUSR | rustix::fs::Mode::WUSR,
        )
        .map_err(|error| {
            if error == rustix::io::Errno::LOOP {
                contract_error(format!(
                    "shared corpus run lock aliases a symlink: {}",
                    path.display()
                ))
            } else {
                io_error("open shared corpus run lock", error)
            }
        })?;
        let mut file = File::from(descriptor);
        rustix::fs::flock(&file, rustix::fs::FlockOperation::NonBlockingLockExclusive).map_err(
            |error| {
                if error == rustix::io::Errno::WOULDBLOCK
                    || error == rustix::io::Errno::AGAIN
                    || error == rustix::io::Errno::ACCESS
                {
                    contract_error(format!(
                        "shared corpus run lock is already held: {}",
                        path.display()
                    ))
                } else {
                    io_error("acquire shared corpus run lock", error)
                }
            },
        )?;
        verify_shared_lock_inode(&path, &parent_file, &file)?;
        let wire = SharedRunLockWire {
            schema_version: 1,
            tool_identity: tool_identity.to_string(),
            contract_sha256: contract_sha256.to_string(),
            owner_implementation: "rust".to_string(),
            owner_pid: u64::from(std::process::id()),
        };
        let bytes = canonical_toml(&wire, "shared corpus run lock")?;
        file.set_len(0)
            .and_then(|_| file.seek(SeekFrom::Start(0)))
            .and_then(|_| file.write_all(&bytes))
            .and_then(|_| file.sync_all())
            .map_err(|error| io_error("rewrite shared corpus run lock", error))?;
        parent_file
            .sync_all()
            .map_err(|error| io_error("fsync shared run lock parent", error))?;
        verify_shared_lock_inode(&path, &parent_file, &file)?;
        Ok(Self {
            path,
            parent: parent_file,
            file,
            released: false,
        })
    }

    #[cfg(not(unix))]
    fn acquire(
        _path: &Path,
        _tool_identity: &str,
        _contract_sha256: &str,
    ) -> Result<Self, FactorError> {
        Err(contract_error(
            "shared corpus run locking is unavailable on this platform",
        ))
    }

    #[cfg(unix)]
    fn release_inner(&mut self) -> Result<(), FactorError> {
        if self.released {
            return Ok(());
        }
        verify_shared_lock_inode(&self.path, &self.parent, &self.file)
            .map_err(|_| contract_error("shared corpus run lock inode changed before release"))?;
        self.parent
            .sync_all()
            .map_err(|error| io_error("fsync shared run lock release", error))?;
        rustix::fs::flock(&self.file, rustix::fs::FlockOperation::Unlock)
            .map_err(|error| io_error("release shared corpus run lock", error))?;
        self.released = true;
        Ok(())
    }

    #[cfg(not(unix))]
    fn release_inner(&mut self) -> Result<(), FactorError> {
        Err(contract_error(
            "shared corpus run locking is unavailable on this platform",
        ))
    }

    fn release(mut self) -> Result<(), FactorError> {
        self.release_inner()
    }
}

impl Drop for SharedRunLock {
    fn drop(&mut self) {
        if !self.released {
            let _ = self.release_inner();
        }
    }
}

fn publish_bytes_no_replace(
    path: &Path,
    bytes: &[u8],
    label: &str,
    contract: &RustHarnessContract,
    accounting_root: &Path,
    reservation: ArtifactTransitionReservation,
) -> Result<(), FactorError> {
    if target_is_present(path, label)? {
        return Err(contract_error(format!(
            "refusing to replace immutable {label}: {}",
            path.display()
        )));
    }
    let parent = path
        .parent()
        .ok_or_else(|| contract_error(format!("{label} has no parent")))?;
    check_artifact_transition(
        accounting_root,
        bytes.len() as u64,
        reservation.before_bytes,
        reservation.released_before_bytes,
        contract,
    )?;
    fs::create_dir_all(parent)
        .map_err(|error| io_error(&format!("create {label} parent"), error))?;
    let parent_file = alfars_persistence::corpus_fs::CorpusDirectory::open(parent)
        .map_err(|error| io_error("bind publication parent", error))?;
    let filename = path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| contract_error(format!("{label} filename is not UTF-8")))?;
    let temporary = parent.join(format!(".{filename}.tmp.{}", std::process::id()));
    let mut file = File::options()
        .write(true)
        .create_new(true)
        .open(&temporary)
        .map_err(|error| io_error(&format!("create {label} temporary"), error))?;
    let result = file
        .write_all(bytes)
        .and_then(|_| file.sync_all())
        .map_err(|error| io_error(&format!("write {label} temporary"), error));
    if let Err(error) = result {
        drop(file);
        return abort_temporary_publication(
            &temporary,
            parent,
            accounting_root,
            label,
            contract,
            reservation,
            error,
        );
    }
    drop(file);
    if let Err(error) = check_artifact_transition(
        accounting_root,
        0,
        reservation.after_bytes,
        reservation.released_after_bytes,
        contract,
    ) {
        return abort_temporary_publication(
            &temporary,
            parent,
            accounting_root,
            label,
            contract,
            reservation,
            error,
        );
    }
    if let Err(error) = alfars_persistence::corpus_fs::rename_no_replace(
        &parent_file,
        temporary
            .file_name()
            .ok_or_else(|| contract_error("temporary path has no filename"))?,
        &parent_file,
        path.file_name()
            .ok_or_else(|| contract_error("publication path has no filename"))?,
    )
    .map_err(|error| io_error(&format!("publish {label} without replacement"), error))
    {
        return abort_temporary_publication(
            &temporary,
            parent,
            accounting_root,
            label,
            contract,
            reservation,
            error,
        );
    }
    parent_file
        .sync_all()
        .map_err(|error| io_error("fsync publication parent", error))?;
    check_artifact_transition(
        accounting_root,
        0,
        reservation.after_bytes,
        reservation.released_after_bytes,
        contract,
    )
}

fn publish_toml<T: serde::Serialize>(
    path: &Path,
    value: &T,
    label: &str,
    contract: &RustHarnessContract,
    accounting_root: &Path,
    reservation: ArtifactTransitionReservation,
) -> Result<(), FactorError> {
    publish_bytes_no_replace(
        path,
        &canonical_toml(value, label)?,
        label,
        contract,
        accounting_root,
        reservation,
    )
}

fn load_canonical_toml<T>(path: &Path, label: &str) -> Result<(T, String), FactorError>
where
    T: serde::Serialize + serde::de::DeserializeOwned,
{
    let (bytes, text) = read_canonical_text(path, label)?;
    let parsed = toml::from_str::<T>(&text)
        .map_err(|error| contract_error(format!("malformed {label}: {error}")))?;
    if canonical_toml(&parsed, label)? != bytes {
        return Err(contract_error(format!(
            "{label} is not in canonical source order"
        )));
    }
    Ok((parsed, sha256_hex(&bytes)))
}

fn require_regular_nonsymlink(path: &Path, label: &str) -> Result<(), FactorError> {
    let metadata =
        fs::symlink_metadata(path).map_err(|error| io_error(&format!("stat {label}"), error))?;
    if metadata.file_type().is_symlink() || !metadata.is_file() {
        return Err(contract_error(format!(
            "{label} must be a regular non-symlink file"
        )));
    }
    Ok(())
}

fn validate_artifact(
    root: &Path,
    artifact: &ArtifactRecord,
    label: &str,
) -> Result<(), FactorError> {
    let relative = normalize_relative(&artifact.relative_path, &format!("{label}.relative_path"))?;
    require_sha256(&artifact.sha256, &format!("{label}.sha256"))?;
    require_sha256(&artifact.logical_sha256, &format!("{label}.logical_sha256"))?;
    let lexical_root = lexical_absolute(root, &format!("{label} run root"))?;
    let canonical_root = canonical_path(&lexical_root)
        .map_err(|error| io_error(&format!("canonicalize {label} run root"), error))?;
    if canonical_root != lexical_root {
        return Err(contract_error(format!(
            "{label} run root uses a symlink or lexical alias"
        )));
    }
    let candidate = canonical_root.join(relative);
    let lexical_parent = candidate
        .parent()
        .ok_or_else(|| contract_error(format!("{label} has no artifact parent")))?;
    let canonical_parent = canonical_path(lexical_parent)
        .map_err(|error| io_error(&format!("canonicalize {label} parent"), error))?;
    if canonical_parent != lexical_parent {
        return Err(contract_error(format!(
            "{label} parent uses a symlink alias"
        )));
    }
    if canonical_parent != canonical_root && !canonical_parent.starts_with(&canonical_root) {
        return Err(contract_error(format!("{label} escapes its run root")));
    }
    require_regular_nonsymlink(&candidate, label)?;
    let resolved = canonical_path(&candidate)
        .map_err(|error| io_error(&format!("canonicalize {label}"), error))?;
    if resolved != candidate
        || (resolved != canonical_root && !resolved.starts_with(&canonical_root))
    {
        return Err(contract_error(format!(
            "{label} uses a symlink alias or escapes its run root"
        )));
    }
    let (length, hash) = hash_file(&candidate)?;
    if length != artifact.byte_length || hash != artifact.sha256 {
        return Err(contract_error(format!("{label} byte identity mismatch")));
    }
    Ok(())
}

fn load_python_run(
    path: &Path,
    contract: &RustHarnessContract,
) -> Result<LoadedPythonRun, FactorError> {
    let path = canonical_existing_cli_path(path, "Python-A run manifest")?;
    if path.file_name().and_then(|name| name.to_str()) != Some("python_run_v1.toml")
        || path
            .parent()
            .and_then(Path::file_name)
            .and_then(|name| name.to_str())
            != Some("python-a")
    {
        return Err(contract_error(
            "retained Python-A run manifest path differs from v1",
        ));
    }
    let (manifest, sha256) =
        load_canonical_toml::<PythonRunManifest>(&path, "Python-A run manifest")?;
    let (byte_length, physical_sha256) = hash_file(&path)?;
    if byte_length == 0 || physical_sha256 != sha256 {
        return Err(contract_error(
            "retained Python-A run manifest byte identity differs",
        ));
    }
    if manifest.schema_version != 1
        || manifest.implementation != "python"
        || manifest.generation != "a"
        || manifest.tool_identity != contract.tool_identity
        || manifest.contract_sha256 != contract.contract_sha256
        || manifest.catalog_sha256 != contract.parity_sha256
        || manifest.code_manifest_sha256 != contract.code_manifest_sha256
        || manifest.factor_count != contract.profile.admitted_cases
        || manifest.dense_rows_per_factor == 0
        || manifest.factor_count != manifest.partitions.len() as u64
        || manifest.total_cells
            != manifest
                .factor_count
                .checked_mul(manifest.dense_rows_per_factor)
                .ok_or_else(|| contract_error("Python-A run cell-count overflow"))?
    {
        return Err(contract_error(
            "retained Python-A run manifest identity/shape mismatch",
        ));
    }
    for (digest, label) in [
        (&manifest.contract_sha256, "Python-A contract SHA-256"),
        (
            &manifest.carrier_manifest_sha256,
            "Python-A carrier SHA-256",
        ),
        (&manifest.catalog_sha256, "Python-A catalog SHA-256"),
        (
            &manifest.parity_review_sha256,
            "Python-A parity-review SHA-256",
        ),
        (
            &manifest.code_manifest_sha256,
            "Python-A code-manifest SHA-256",
        ),
        (
            &manifest.symbol_authority_sha256,
            "Python-A symbol-authority SHA-256",
        ),
        (
            &manifest.panel_version_sha256,
            "Python-A panel-version SHA-256",
        ),
    ] {
        require_sha256(digest, label)?;
    }
    let root = path
        .parent()
        .ok_or_else(|| contract_error("Python-A run manifest has no root"))?;
    if manifest.metadata.name != "python_factor_metadata"
        || manifest.metadata.relative_path != "python_factor_metadata.parquet"
        || manifest.metadata.byte_length == 0
        || manifest.metadata.row_count != manifest.factor_count
    {
        return Err(contract_error(
            "retained Python-A metadata artifact mapping differs from v1",
        ));
    }
    validate_artifact(
        root,
        &manifest.metadata,
        "retained Python-A metadata artifact",
    )?;
    for (ordinal, partition) in manifest.partitions.iter().enumerate() {
        let expected_name = format!("cells/{ordinal:06}");
        let expected_path = format!("cells/{ordinal:06}.parquet");
        if partition.name != expected_name
            || partition.relative_path != expected_path
            || partition.byte_length == 0
            || partition.row_count != manifest.dense_rows_per_factor
        {
            return Err(contract_error(format!(
                "retained Python-A cell partition {ordinal} differs from v1"
            )));
        }
        validate_artifact(
            root,
            partition,
            &format!("retained Python-A cell partition {ordinal}"),
        )?;
    }
    Ok(LoadedPythonRun { sha256, manifest })
}

fn load_rust_run(
    path: &Path,
    contract: &RustHarnessContract,
    generation: Generation,
) -> Result<LoadedRustRun, FactorError> {
    let path = canonical_existing_cli_path(path, "Rust run manifest")?;
    if path.file_name().and_then(|name| name.to_str()) != Some("rust_run_v1.toml") {
        return Err(contract_error("Rust run manifest filename differs from v1"));
    }
    let (manifest, sha256) = load_canonical_toml::<RustRunManifest>(&path, "Rust run manifest")?;
    let expected_generation = match generation {
        Generation::A => "a",
        Generation::B => "b",
    };
    if manifest.schema_version != 1
        || manifest.implementation != "rust"
        || manifest.generation != expected_generation
        || manifest.tool_identity != contract.tool_identity
        || manifest.contract_sha256 != contract.contract_sha256
        || manifest.catalog_sha256 != contract.parity_sha256
        || manifest.code_manifest_sha256 != contract.code_manifest_sha256
        || manifest.factor_count != contract.profile.admitted_cases
        || manifest.factor_count != manifest.factor_contracts.len() as u64
        || manifest.factor_count != manifest.partitions.len() as u64
        || manifest.total_cells
            != manifest
                .factor_count
                .checked_mul(manifest.dense_rows_per_factor)
                .ok_or_else(|| contract_error("Rust run cell-count overflow"))?
    {
        return Err(contract_error("Rust run manifest identity/shape mismatch"));
    }
    require_sha256(&manifest.contract_sha256, "run.contract_sha256")?;
    for digest in [
        &manifest.carrier_manifest_sha256,
        &manifest.catalog_sha256,
        &manifest.parity_review_sha256,
        &manifest.code_manifest_sha256,
        &manifest.symbol_authority_sha256,
        &manifest.panel_version_sha256,
    ] {
        require_sha256(digest, "Rust run identity digest")?;
    }
    let root = path
        .parent()
        .ok_or_else(|| contract_error("Rust run manifest has no root"))?;
    let expected_gate_code_id = format!(
        "{}@sha256:{}",
        contract.profile.gate_code_id_prefix, contract.code_manifest_sha256
    );
    let expected_gate_version = format!(
        "{}@sha256:{}",
        contract.profile.gate_version_prefix, contract.contract_sha256
    );
    let expected_market_version = format!(
        "{}@sha256:{}",
        contract.profile.market_version_prefix, contract.contract_sha256
    );
    if manifest.metadata.name != "rust_factor_metadata"
        || manifest.metadata.relative_path != "rust_factor_metadata.parquet"
        || manifest.metadata.row_count != manifest.factor_count
    {
        return Err(contract_error(
            "Rust metadata artifact mapping differs from v1",
        ));
    }
    validate_artifact(root, &manifest.metadata, "Rust metadata artifact")?;
    for (ordinal, (partition, contract_row)) in manifest
        .partitions
        .iter()
        .zip(&manifest.factor_contracts)
        .enumerate()
    {
        let expected_name = format!("cells/{ordinal:06}");
        let expected_path = format!("cells/{ordinal:06}.parquet");
        if partition.name != expected_name
            || partition.relative_path != expected_path
            || partition.row_count != manifest.dense_rows_per_factor
            || contract_row.factor_ordinal as usize != ordinal
            || contract_row.registered_factor_id == 0
            || contract_row.gate_code_id != expected_gate_code_id
            || contract_row.gate_version != expected_gate_version
            || contract_row.market_version != expected_market_version
        {
            return Err(contract_error(format!(
                "Rust run partition/contract ordinal {ordinal} differs from v1"
            )));
        }
        validate_artifact(root, partition, &format!("Rust cell partition {ordinal}"))?;
    }
    Ok(LoadedRustRun {
        path,
        sha256,
        manifest,
    })
}

fn artifact_record(
    root: &Path,
    name: String,
    relative_path: String,
    logical_sha256: String,
    row_count: u64,
) -> Result<ArtifactRecord, FactorError> {
    let (byte_length, sha256) = hash_file(&root.join(&relative_path))?;
    Ok(ArtifactRecord {
        name,
        relative_path,
        byte_length,
        sha256,
        logical_sha256,
        row_count,
    })
}

fn binary32_array<'a>(
    values: impl IntoIterator<Item = &'a str>,
    label: &str,
) -> Result<ArrayRef, FactorError> {
    let decoded = values
        .into_iter()
        .map(|value| decode_sha256(value, label).map(Vec::from))
        .collect::<Result<Vec<_>, _>>()?;
    let array = FixedSizeBinaryArray::try_from_iter(decoded.iter().map(Vec::as_slice))
        .map_err(|error| contract_error(format!("construct {label} Arrow array: {error}")))?;
    Ok(Arc::new(array))
}

fn metadata_batch(
    rows: &[RegisteredCase],
    dataset_key: &str,
    symbol_authority_sha256: &str,
) -> Result<RecordBatch, FactorError> {
    let ordinals = UInt32Array::from(
        rows.iter()
            .map(|row| row.prepared.catalog.factor_ordinal)
            .collect::<Vec<_>>(),
    );
    let case_ids =
        StringArray::from_iter_values(rows.iter().map(|row| row.prepared.catalog.case_id.as_str()));
    let canonicals =
        StringArray::from_iter_values(rows.iter().map(|row| row.prepared.checked.canonical()));
    let factor_keys =
        StringArray::from_iter_values(rows.iter().map(|row| row.prepared.checked.key().0.as_str()));
    let factor_ids = UInt64Array::from(
        rows.iter()
            .map(|row| row.factor_id.as_u64())
            .collect::<Vec<_>>(),
    );
    let frequencies = StringArray::from_iter_values(std::iter::repeat_n("D1", rows.len()));
    let dependency = format!("data:{dataset_key}:primary_panel");
    let dependencies =
        StringArray::from_iter_values(std::iter::repeat_n(dependency.as_str(), rows.len()));
    let closures = rows
        .iter()
        .map(|row| closure_text(&row.prepared.checked))
        .collect::<Vec<_>>();
    if closures.iter().any(|closure| {
        let rows = closure.split(',').collect::<Vec<_>>();
        rows.is_empty()
            || rows.iter().any(|value| value.is_empty())
            || rows
                .windows(2)
                .any(|pair| pair[0].as_bytes() >= pair[1].as_bytes())
    }) {
        return Err(contract_error(
            "Rust metadata operator closure is not strict raw-byte sorted and unique",
        ));
    }
    let closure_array = StringArray::from_iter_values(closures.iter().map(String::as_str));
    let aliases = StringArray::from_iter(rows.iter().map(|row| row.alias_of_case_id.as_deref()));
    let arrays: Vec<ArrayRef> = vec![
        Arc::new(ordinals),
        Arc::new(case_ids),
        binary32_array(
            rows.iter()
                .map(|row| row.prepared.catalog.unified_sha256.as_str()),
            "unified_expression_sha256",
        )?,
        Arc::new(canonicals),
        Arc::new(factor_keys),
        Arc::new(factor_ids),
        Arc::new(frequencies),
        Arc::new(dependencies),
        Arc::new(closure_array),
        binary32_array(
            rows.iter()
                .map(|row| row.record.gate_evidence_sha256.as_str()),
            "gate_evidence_sha256",
        )?,
        binary32_array(
            rows.iter()
                .map(|row| row.record.factor_contract_template_sha256.as_str()),
            "factor_contract_template_sha256",
        )?,
        binary32_array(
            rows.iter()
                .map(|row| row.record.factor_contract_registered_sha256.as_str()),
            "factor_contract_registered_sha256",
        )?,
        Arc::new(aliases),
    ];
    RecordBatch::try_new(metadata_schema(symbol_authority_sha256), arrays)
        .map_err(|error| contract_error(format!("construct Rust metadata batch: {error}")))
}

fn result_batch(
    bits: Vec<u64>,
    missing: Vec<u8>,
    symbol_authority_sha256: &str,
) -> Result<RecordBatch, FactorError> {
    if bits.len() != missing.len() {
        return Err(contract_error("Rust result planes differ in length"));
    }
    RecordBatch::try_new(
        result_schema(symbol_authority_sha256),
        vec![
            Arc::new(UInt64Array::from(bits)) as ArrayRef,
            Arc::new(UInt8Array::from(missing)) as ArrayRef,
        ],
    )
    .map_err(|error| contract_error(format!("construct Rust result batch: {error}")))
}

fn canonical_result_planes(
    value: &super::eval::FactorValue,
) -> Result<(Vec<u64>, Vec<u8>), FactorError> {
    let mut bits = Vec::with_capacity(value.values().len());
    let mut missing = Vec::with_capacity(value.values().len());
    for (offset, (cell, reason)) in value.values().iter().zip(value.missing()).enumerate() {
        let (cell_bits, missing_code) = canonical_result_cell(*cell, reason, offset)?;
        bits.push(cell_bits);
        missing.push(missing_code);
    }
    Ok((bits, missing))
}

fn factor_value_matches_compact_planes(
    value: &super::eval::FactorValue,
    expected_bits: &[u64],
    expected_missing: &[u8],
) -> Result<bool, FactorError> {
    if value.values().len() != expected_bits.len() || value.values().len() != expected_missing.len()
    {
        return Ok(false);
    }
    for (offset, (cell, reason)) in value.values().iter().zip(value.missing()).enumerate() {
        let (bits, missing) = canonical_result_cell(*cell, reason, offset)?;
        if bits != expected_bits[offset] || missing != expected_missing[offset] {
            return Ok(false);
        }
    }
    Ok(true)
}

fn canonical_result_cell(
    cell: f64,
    reason: &Option<MissingReason>,
    offset: usize,
) -> Result<(u64, u8), FactorError> {
    match reason {
        None if cell.is_finite() => Ok((cell.to_bits(), 0)),
        None => Err(contract_error(format!(
            "present Rust result cell {offset} is non-finite"
        ))),
        Some(_) if cell.is_nan() => Ok((f64::NAN.to_bits(), missing_code(reason))),
        Some(_) => Err(contract_error(format!(
            "missing Rust result cell {offset} lacks a NaN placeholder"
        ))),
    }
}

fn participation(carrier: &ExprCorpusCarrier) -> Participation {
    Participation {
        members: carrier.participation_members().to_vec(),
        min_count: carrier.participation_min_count(),
        fingerprint: carrier.participation_fingerprint().to_string(),
    }
}

fn prepared_request(
    row: &RegisteredCase,
    carrier: &ExprCorpusCarrier,
    operators: &OperatorRegistry,
) -> Result<PreparedEvalRequest, FactorError> {
    if row.factor_id.as_u64() == 0 {
        return Err(contract_error(
            "unassigned FactorId reached request preparation",
        ));
    }
    PreparedEvalRequest::new(
        row.factor_id.clone(),
        row.prepared.checked.clone(),
        vec![ExprInput::panel(carrier.panel().clone())],
        "CN".to_string(),
        None,
        Some(participation(carrier)),
        operators,
    )
}

fn checked_add(left: u64, right: u64, label: &str) -> Result<u64, FactorError> {
    left.checked_add(right)
        .ok_or_else(|| FactorError::ResourceLimit {
            detail: format!("{label} addition overflow"),
        })
}

fn checked_mul(left: u64, right: u64, label: &str) -> Result<u64, FactorError> {
    left.checked_mul(right)
        .ok_or_else(|| FactorError::ResourceLimit {
            detail: format!("{label} multiplication overflow"),
        })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RustComparisonLiveness {
    factor_value_planes: u64,
    compact_planes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct VerifiedCarrierShape {
    dense_rows: u64,
    total_cells: u64,
}

fn rust_comparison_liveness() -> RustComparisonLiveness {
    // publish_generation drops the batch FactorValue immediately after its
    // compact plane is produced. FactorStream then owns one value and exposes
    // at most one advance/replay clone at a time.
    RustComparisonLiveness {
        factor_value_planes: 2,
        compact_planes: 1,
    }
}

fn verify_carrier_and_preflight(
    carrier: &ExprCorpusCarrier,
    contract: &RustHarnessContract,
    cases: &[RegisteredCase],
    operators: &OperatorRegistry,
) -> Result<VerifiedCarrierShape, FactorError> {
    if carrier.corpus_contract_sha256() != contract.contract_sha256
        || carrier.code_manifest_sha256() != contract.code_manifest_sha256
        || !is_sha256(carrier.carrier_manifest_sha256())
        || !is_sha256(carrier.symbol_authority_sha256())
        || !is_sha256(carrier.panel_version_sha256())
        || !is_sha256(carrier.query_contract_sha256())
        || carrier.participation_min_count() != 0
        || carrier.participation_fingerprint().is_empty()
        || !carrier.panel().marks().is_empty()
    {
        return Err(contract_error(
            "rebound carrier identity/participation differs from R11",
        ));
    }
    let carrier_budgets = carrier.budgets();
    if carrier_budgets.resident_memory_budget_bytes()
        != contract.budgets.resident_memory_budget_bytes
        || carrier_budgets.local_artifact_budget_bytes()
            != contract.budgets.local_artifact_budget_bytes
        || carrier_budgets.free_space_reserve_bytes() != contract.budgets.free_space_reserve_bytes
        || carrier_budgets.max_admitted_cases() != contract.budgets.max_admitted_cases
        || carrier_budgets.max_dense_rows_per_case() != contract.budgets.max_dense_rows_per_case
        || carrier_budgets.max_result_cells_per_implementation()
            != contract.budgets.max_result_cells_per_implementation
    {
        return Err(contract_error("Data/Rust harness budgets differ"));
    }
    if [
        contract.budgets.resident_memory_budget_bytes,
        contract.budgets.local_artifact_budget_bytes,
        contract.budgets.free_space_reserve_bytes,
        contract.budgets.max_admitted_cases,
        contract.budgets.max_dense_rows_per_case,
        contract.budgets.max_result_cells_per_implementation,
        contract.cell_batch_rows,
        contract.writer_buffer_bytes,
        contract.reader_buffer_bytes,
        contract.physical_format_allowance_bytes,
    ]
    .contains(&0)
    {
        return Err(FactorError::ResourceLimit {
            detail: "Rust harness budgets must all be positive".to_string(),
        });
    }
    let date_count = u64::try_from(carrier.panel().dates().len())
        .map_err(|_| contract_error("carrier date count does not fit u64"))?;
    let instrument_count = u64::try_from(carrier.panel().instruments().len())
        .map_err(|_| contract_error("carrier instrument count does not fit u64"))?;
    let dense_rows = checked_mul(date_count, instrument_count, "carrier dense rows")?;
    if date_count == 0
        || instrument_count == 0
        || dense_rows > contract.budgets.max_dense_rows_per_case
        || carrier.participation_members().len() as u64 != date_count
    {
        return Err(FactorError::ResourceLimit {
            detail: "carrier axes/participation exceed the Rust harness contract".to_string(),
        });
    }
    let factor_count = cases.len() as u64;
    let total_cells = checked_mul(factor_count, dense_rows, "Rust result cells")?;
    if factor_count == 0
        || factor_count > contract.budgets.max_admitted_cases
        || total_cells > contract.budgets.max_result_cells_per_implementation
    {
        return Err(FactorError::ResourceLimit {
            detail: "Rust cohort count/cells exceed the harness contract".to_string(),
        });
    }
    let compact_factor_bytes = checked_mul(dense_rows, 9, "compact factor bytes")?;
    for row in cases {
        if row.prepared.catalog.estimated_rows != dense_rows
            || row.prepared.catalog.estimated_cells != dense_rows
            || row.prepared.catalog.estimated_uncompressed_bytes != compact_factor_bytes
        {
            return Err(contract_error(format!(
                "{} parity budget row differs from the rebound carrier",
                row.prepared.catalog.case_id
            )));
        }
    }

    let field_count = carrier.panel().version().fields().len() as u64;
    let panel_cell_bytes = checked_add(
        std::mem::size_of::<f64>() as u64,
        std::mem::size_of::<Option<MissingReason>>() as u64,
        "Panel cell bytes",
    )?;
    let one_panel = checked_mul(
        checked_mul(dense_rows, field_count, "Panel cells")?,
        panel_cell_bytes,
        "Panel resident bytes",
    )?;
    let membership_count =
        carrier
            .participation_members()
            .iter()
            .try_fold(0u64, |total, members| {
                checked_add(
                    total,
                    members.len() as u64,
                    "participation membership count",
                )
            })?;
    // BTreeSet nodes are allocator-owned and implementation-specific.  Eight
    // machine words per member plus one word per day is a deliberately
    // conservative lower-level ownership allowance, counted for both the
    // carrier and the request clone.
    let participation_bytes = checked_add(
        checked_mul(membership_count, 64, "participation node bytes")?,
        checked_mul(date_count, 8, "participation row bytes")?,
        "participation bytes",
    )?;
    let result_plane = checked_mul(dense_rows, panel_cell_bytes, "FactorValue plane")?;
    let comparison_liveness = rust_comparison_liveness();
    let fixed = checked_add(
        checked_add(
            checked_mul(one_panel, 2, "base plus request Panel")?,
            checked_mul(participation_bytes, 2, "base plus request participation")?,
            "Panel/participation resident estimate",
        )?,
        checked_add(
            checked_mul(
                result_plane,
                comparison_liveness.factor_value_planes,
                "stream/replay FactorValue planes",
            )?,
            checked_mul(
                compact_factor_bytes,
                comparison_liveness.compact_planes,
                "compact comparison planes",
            )?,
            "result/serialization resident estimate",
        )?,
        "Rust fixed resident estimate",
    )?;
    let fixed = checked_add(
        fixed,
        checked_add(
            contract.reader_buffer_bytes,
            contract.writer_buffer_bytes,
            "Parquet buffers",
        )?,
        "Rust resident buffers",
    )?;
    let engine = EvalEngine::new(operators);
    for row in cases {
        let request = prepared_request(row, carrier, operators)?;
        let expression_bytes = u64::try_from(engine.estimate_memory(&request)?).map_err(|_| {
            FactorError::ResourceLimit {
                detail: "EvalEngine estimate does not fit u64".to_string(),
            }
        })?;
        let estimate = checked_add(fixed, expression_bytes, "Rust resident estimate")?;
        if estimate > contract.budgets.resident_memory_budget_bytes {
            return Err(FactorError::ResourceLimit {
                detail: format!(
                    "{} requires {estimate} resident bytes, above {}",
                    row.prepared.catalog.case_id, contract.budgets.resident_memory_budget_bytes
                ),
            });
        }
    }
    Ok(VerifiedCarrierShape {
        dense_rows,
        total_cells,
    })
}

fn artifact_tree_bytes(path: &Path) -> Result<u64, FactorError> {
    let metadata = fs::symlink_metadata(path)
        .map_err(|error| io_error("stat Rust artifact live-set path", error))?;
    if metadata.file_type().is_symlink() {
        return Err(contract_error(format!(
            "Rust artifact live set contains a symlink: {}",
            path.display()
        )));
    }
    if metadata.is_file() {
        return Ok(metadata.len());
    }
    if !metadata.is_dir() {
        return Err(contract_error(format!(
            "Rust artifact live-set path is neither file nor directory: {}",
            path.display()
        )));
    }
    let mut total = 0u64;
    for entry in fs::read_dir(path).map_err(|error| io_error("enumerate Rust live set", error))? {
        let entry = entry.map_err(|error| io_error("read Rust live-set entry", error))?;
        total = checked_add(
            total,
            artifact_tree_bytes(&entry.path())?,
            "Rust live-set bytes",
        )?;
    }
    Ok(total)
}

fn filesystem_free_bytes(path: &Path) -> Result<u64, FactorError> {
    #[cfg(unix)]
    {
        let stats = rustix::fs::statvfs(path)
            .map_err(|error| io_error("query Rust artifact filesystem", error))?;
        stats
            .f_bavail
            .checked_mul(stats.f_frsize)
            .ok_or_else(|| FactorError::ResourceLimit {
                detail: "filesystem free-space arithmetic overflow".to_string(),
            })
    }
    #[cfg(windows)]
    {
        alfars_persistence::corpus_fs::windows_free_bytes(path)
            .map_err(|error| io_error("query Rust artifact filesystem", error))
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = path;
        Err(contract_error(
            "Rust corpus free-space enforcement is unavailable on this platform",
        ))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ArtifactTransitionReservation {
    before_bytes: u64,
    after_bytes: u64,
    released_before_bytes: u64,
    released_after_bytes: u64,
    publication_is_reserved_result: bool,
}

impl ArtifactTransitionReservation {
    const NONE: Self = Self {
        before_bytes: 0,
        after_bytes: 0,
        released_before_bytes: 0,
        released_after_bytes: 0,
        publication_is_reserved_result: false,
    };

    const fn unchanged(bytes: u64) -> Self {
        Self {
            before_bytes: bytes,
            after_bytes: bytes,
            released_before_bytes: 0,
            released_after_bytes: 0,
            publication_is_reserved_result: false,
        }
    }

    const fn reserved_result(before_bytes: u64, after_bytes: u64) -> Self {
        Self {
            before_bytes,
            after_bytes,
            released_before_bytes: 0,
            released_after_bytes: 0,
            publication_is_reserved_result: true,
        }
    }

    const fn released_result(before_bytes: u64, after_bytes: u64) -> Self {
        Self {
            before_bytes: 0,
            after_bytes: 0,
            released_before_bytes: before_bytes,
            released_after_bytes: after_bytes,
            publication_is_reserved_result: false,
        }
    }

    const fn unchanged_with_released(remaining_bytes: u64, released_bytes: u64) -> Self {
        Self {
            before_bytes: remaining_bytes,
            after_bytes: remaining_bytes,
            released_before_bytes: released_bytes,
            released_after_bytes: released_bytes,
            publication_is_reserved_result: false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ArtifactReservationProjection {
    live_bytes: u64,
    realized_logical_bytes: u64,
    released_logical_bytes: u64,
    remaining_logical_bytes: u64,
    materialized_overhead_bytes: u64,
    prospective_unregistered_bytes: u64,
    residual_physical_allowance_bytes: u64,
    projected_peak_bytes: u64,
    required_free_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ArtifactPhaseReservation {
    base_bytes: u64,
    peak_bytes: u64,
}

fn artifact_reservation_projection(
    live_bytes: u64,
    future_bytes: u64,
    residual_logical_result_bytes: u64,
    released_logical_result_bytes: u64,
    phase_base_bytes: u64,
    physical_format_allowance_bytes: u64,
    phase_peak_bytes: u64,
) -> Result<ArtifactReservationProjection, FactorError> {
    let committed_logical_bytes = phase_base_bytes
        .checked_sub(residual_logical_result_bytes)
        .ok_or_else(|| contract_error("artifact residual exceeds its phase base"))?;
    let realized_logical_bytes = committed_logical_bytes
        .checked_sub(released_logical_result_bytes)
        .ok_or_else(|| contract_error("artifact released bytes exceed committed logical bytes"))?;
    let materialized_overhead_bytes = live_bytes.saturating_sub(realized_logical_bytes);
    let prospective_unregistered_bytes = future_bytes;
    let prospective_overhead = checked_add(
        materialized_overhead_bytes,
        prospective_unregistered_bytes,
        "artifact prospective physical overhead",
    )?;
    let residual_physical_allowance_bytes = physical_format_allowance_bytes
        .checked_sub(prospective_overhead)
        .ok_or_else(|| FactorError::ResourceLimit {
            detail: format!(
                "artifact physical overhead {prospective_overhead} exceeds {physical_format_allowance_bytes}"
            ),
        })?;
    let projected_peak_bytes = [
        live_bytes,
        prospective_unregistered_bytes,
        residual_logical_result_bytes,
        residual_physical_allowance_bytes,
    ]
    .into_iter()
    .try_fold(0, |total, value| {
        checked_add(total, value, "artifact aggregate reservation")
    })?;
    if projected_peak_bytes > phase_peak_bytes {
        return Err(FactorError::ResourceLimit {
            detail: format!(
                "artifact aggregate reservation {projected_peak_bytes} exceeds {phase_peak_bytes}"
            ),
        });
    }
    let required_free_bytes = [
        prospective_unregistered_bytes,
        residual_logical_result_bytes,
        residual_physical_allowance_bytes,
    ]
    .into_iter()
    .try_fold(0, |total, value| {
        checked_add(total, value, "artifact required free bytes")
    })?;
    Ok(ArtifactReservationProjection {
        live_bytes,
        realized_logical_bytes,
        released_logical_bytes: released_logical_result_bytes,
        remaining_logical_bytes: residual_logical_result_bytes,
        materialized_overhead_bytes,
        prospective_unregistered_bytes,
        residual_physical_allowance_bytes,
        projected_peak_bytes,
        required_free_bytes,
    })
}

fn reserved_result_logical_bytes(
    parent: &Path,
    contract: &RustHarnessContract,
) -> Result<u64, FactorError> {
    let partition_bytes = checked_mul(
        contract.expected_dense_row_count,
        std::mem::size_of::<u64>() as u64 + std::mem::size_of::<u8>() as u64,
        "reserved result partition bytes",
    )?;
    let mut total = 0u64;
    for implementation in ["python", "rust"] {
        for generation in ["a", "b"] {
            for ordinal in 0..contract.profile.admitted_cases {
                let path = parent.join(format!(
                    "{implementation}-{generation}/cells/{ordinal:06}.parquet"
                ));
                match fs::symlink_metadata(&path) {
                    Ok(metadata) if metadata.is_file() && !metadata.file_type().is_symlink() => {
                        total =
                            checked_add(total, partition_bytes, "published reserved result bytes")?;
                    }
                    Ok(_) => {
                        return Err(contract_error(format!(
                            "reserved result product is not a regular file: {}",
                            path.display()
                        )));
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                    Err(error) => return Err(io_error("stat reserved result product", error)),
                }
            }
        }
    }
    Ok(total)
}

fn enforce_artifact_reservation(
    parent: &Path,
    live_bytes: u64,
    future_bytes: u64,
    residual_logical_result_bytes: u64,
    released_logical_result_bytes: u64,
    phase: ArtifactPhaseReservation,
    contract: &RustHarnessContract,
) -> Result<ArtifactReservationProjection, FactorError> {
    if phase.peak_bytes > contract.budgets.local_artifact_budget_bytes {
        return Err(FactorError::ResourceLimit {
            detail: format!(
                "artifact phase peak {} exceeds {}",
                phase.peak_bytes, contract.budgets.local_artifact_budget_bytes
            ),
        });
    }
    let projection = artifact_reservation_projection(
        live_bytes,
        future_bytes,
        residual_logical_result_bytes,
        released_logical_result_bytes,
        phase.base_bytes,
        contract.physical_format_allowance_bytes,
        phase.peak_bytes,
    )?;
    let required = checked_add(
        projection.required_free_bytes,
        contract.budgets.free_space_reserve_bytes,
        "artifact reservation plus free-space reserve",
    )?;
    let free = filesystem_free_bytes(parent)?;
    if free < required {
        return Err(FactorError::ResourceLimit {
            detail: format!(
                "Rust publication requires {required} free bytes, filesystem has {free}"
            ),
        });
    }
    Ok(projection)
}

fn preflight_v2_artifact_capacity(
    parent: &Path,
    contract: &RustHarnessContract,
) -> Result<(), FactorError> {
    if contract.profile.catalog_schema != BROAD_ALPHA_BATCH_1_V2_PROFILE.catalog_schema {
        return Ok(());
    }
    let arithmetic = v2_artifact_resource_arithmetic(contract)?;
    let live = artifact_tree_bytes(parent)?;
    let realized_logical_bytes = checked_add(
        arithmetic.carrier_payload_bytes,
        reserved_result_logical_bytes(parent, contract)?,
        "preflight realized logical bytes",
    )?;
    let ceiling_residual = arithmetic
        .ceiling_reproduction_base_bytes
        .checked_sub(realized_logical_bytes)
        .ok_or_else(|| FactorError::ResourceLimit {
            detail: "published result graph exceeds the 105-case phase base".to_string(),
        })?;
    enforce_artifact_reservation(
        parent,
        live,
        contract.writer_buffer_bytes,
        ceiling_residual,
        0,
        ArtifactPhaseReservation {
            base_bytes: arithmetic.ceiling_reproduction_base_bytes,
            peak_bytes: arithmetic.ceiling_reproduction_peak_bytes,
        },
        contract,
    )?;
    let exact_residual = arithmetic
        .exact_reproduction_base_bytes
        .checked_sub(realized_logical_bytes)
        .ok_or_else(|| FactorError::ResourceLimit {
            detail: "published result graph exceeds the exact nine-case phase base".to_string(),
        })?;
    enforce_artifact_reservation(
        parent,
        live,
        contract.writer_buffer_bytes,
        exact_residual,
        0,
        ArtifactPhaseReservation {
            base_bytes: arithmetic.exact_reproduction_base_bytes,
            peak_bytes: arithmetic.exact_reproduction_peak_bytes,
        },
        contract,
    )?;
    Ok(())
}

fn check_artifact_transition(
    parent: &Path,
    future_bytes: u64,
    residual_logical_result_bytes: u64,
    released_logical_result_bytes: u64,
    contract: &RustHarnessContract,
) -> Result<(), FactorError> {
    let live = artifact_tree_bytes(parent)?;
    let v2 = contract.profile.catalog_schema == BROAD_ALPHA_BATCH_1_V2_PROFILE.catalog_schema;
    if v2 {
        let arithmetic = v2_artifact_resource_arithmetic(contract)?;
        let declared_realized = arithmetic
            .exact_reproduction_base_bytes
            .checked_sub(residual_logical_result_bytes)
            .and_then(|committed| committed.checked_sub(released_logical_result_bytes))
            .ok_or_else(|| {
                contract_error("Rust remaining/released bytes exceed the exact phase base")
            })?;
        let published_realized = checked_add(
            arithmetic.carrier_payload_bytes,
            reserved_result_logical_bytes(parent, contract)?,
            "published exact logical graph",
        )?;
        if published_realized > declared_realized {
            return Err(FactorError::ResourceLimit {
                detail: "Rust residual omits a published result product".to_string(),
            });
        }
        enforce_artifact_reservation(
            parent,
            live,
            future_bytes,
            residual_logical_result_bytes,
            released_logical_result_bytes,
            ArtifactPhaseReservation {
                base_bytes: arithmetic.exact_reproduction_base_bytes,
                peak_bytes: arithmetic.exact_reproduction_peak_bytes,
            },
            contract,
        )?;
        return Ok(());
    }
    if residual_logical_result_bytes != 0 || released_logical_result_bytes != 0 {
        return Err(contract_error(
            "legacy artifact transition cannot carry a v2 logical reservation",
        ));
    }
    let projected = checked_add(live, future_bytes, "Rust projected artifact graph")?;
    if projected > contract.budgets.local_artifact_budget_bytes {
        return Err(FactorError::ResourceLimit {
            detail: format!(
                "Rust projected artifact graph {projected} exceeds {}",
                contract.budgets.local_artifact_budget_bytes
            ),
        });
    }
    let required = checked_add(
        future_bytes,
        contract.budgets.free_space_reserve_bytes,
        "Rust future space plus reserve",
    )?;
    let free = filesystem_free_bytes(parent)?;
    if free < required {
        return Err(FactorError::ResourceLimit {
            detail: format!(
                "Rust publication requires {required} free bytes, filesystem has {free}"
            ),
        });
    }
    Ok(())
}

fn canonical_path(path: &Path) -> std::io::Result<PathBuf> {
    #[cfg(windows)]
    {
        alfars_persistence::corpus_fs::windows_canonical_path(path)
    }
    #[cfg(not(windows))]
    {
        fs::canonicalize(path)
    }
}

#[cfg(windows)]
fn lexical_absolute(path: &Path, label: &str) -> Result<PathBuf, FactorError> {
    alfars_persistence::corpus_fs::windows_lexical_absolute(path)
        .map_err(|error| contract_error(format!("{label}: {error}")))
}

#[cfg(not(windows))]
fn lexical_absolute(path: &Path, label: &str) -> Result<PathBuf, FactorError> {
    let text = path
        .to_str()
        .ok_or_else(|| contract_error(format!("{label} must be UTF-8")))?;
    if text.is_empty()
        || text.contains('\\')
        || text.contains("//")
        || (text.len() > 1 && text.ends_with('/'))
        || text.contains(['*', '?', '[', ']'])
    {
        return Err(contract_error(format!(
            "{label} is not a literal normalized path"
        )));
    }
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|error| io_error("read current directory", error))?
            .join(path)
    };
    if absolute.components().any(|component| {
        matches!(
            component,
            Component::CurDir | Component::ParentDir | Component::Prefix(_)
        )
    }) {
        return Err(contract_error(format!("{label} contains a path alias")));
    }
    Ok(absolute)
}

fn canonical_existing_cli_path(path: &Path, label: &str) -> Result<PathBuf, FactorError> {
    let lexical = lexical_absolute(path, label)?;
    let canonical = canonical_path(&lexical)
        .map_err(|error| io_error(&format!("canonicalize {label}"), error))?;
    if canonical != lexical {
        return Err(contract_error(format!(
            "{label} uses a symlink or lexical alias"
        )));
    }
    require_regular_nonsymlink(&canonical, label)?;
    Ok(canonical)
}

fn canonical_future_cli_path(path: &Path, label: &str) -> Result<PathBuf, FactorError> {
    let lexical = lexical_absolute(path, label)?;
    let parent = lexical
        .parent()
        .ok_or_else(|| contract_error(format!("{label} has no parent")))?;
    let canonical_parent = canonical_path(parent)
        .map_err(|error| io_error(&format!("canonicalize {label} parent"), error))?;
    if canonical_parent != parent {
        return Err(contract_error(format!(
            "{label} parent uses a symlink alias"
        )));
    }
    match fs::symlink_metadata(&lexical) {
        Ok(metadata) => {
            if metadata.file_type().is_symlink()
                || canonical_path(&lexical)
                    .map_err(|error| io_error(&format!("canonicalize {label}"), error))?
                    != lexical
            {
                return Err(contract_error(format!(
                    "{label} uses a symlink or lexical alias"
                )));
            }
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(io_error(&format!("stat {label}"), error)),
    }
    Ok(lexical)
}

fn canonical_shared_run_lock_path(
    manifest_path: &Path,
    requested_path: &Path,
) -> Result<PathBuf, FactorError> {
    let manifest = canonical_existing_cli_path(manifest_path, "--manifest")?;
    let requested = canonical_future_cli_path(requested_path, "--run-lock")?;
    let expected = manifest
        .parent()
        .ok_or_else(|| contract_error("carrier manifest has no parent"))?
        .join(SHARED_RUN_LOCK_BASENAME);
    if requested != expected {
        return Err(contract_error(format!(
            "--run-lock must be the carrier-manifest sibling {}",
            expected.display()
        )));
    }
    Ok(requested)
}

fn validate_cli_paths(
    cli: &Cli,
    contract: &RustHarnessContract,
    reproduction_recovery: bool,
) -> Result<(), FactorError> {
    let manifest = if reproduction_recovery {
        lexical_absolute(&cli.manifest, "--manifest")?
    } else {
        canonical_existing_cli_path(&cli.manifest, "--manifest")?
    };
    let contract_path = canonical_existing_cli_path(&cli.contract, "--contract")?;
    let catalog = if reproduction_recovery {
        lexical_absolute(&cli.catalog, "--catalog")?
    } else {
        canonical_existing_cli_path(&cli.catalog, "--catalog")?
    };
    let contract_owned_catalog = if reproduction_recovery {
        lexical_absolute(&contract.parity_catalog_path, "contract parity catalog")?
    } else {
        canonical_path(&contract.parity_catalog_path)
            .map_err(|error| io_error("canonicalize contract parity catalog", error))?
    };
    if catalog != contract_owned_catalog {
        return Err(contract_error(
            "--catalog is not the contract-owned parity catalog",
        ));
    }
    if manifest.file_name().and_then(|name| name.to_str()) != Some("carrier_run_v1.toml") {
        return Err(contract_error(
            "CLI contract/carrier path identity mismatch",
        ));
    }
    let run_root = manifest
        .parent()
        .map(Path::to_path_buf)
        .ok_or_else(|| contract_error("carrier manifest has no parent"))?;
    let output = canonical_future_cli_path(&cli.output, "--output")?;
    let expected_output_name = match cli.generation {
        Generation::A => "rust-a",
        Generation::B => "rust-b",
    };
    if output != run_root.join(expected_output_name) {
        return Err(contract_error(format!(
            "--output must be the carrier-run sibling {expected_output_name}"
        )));
    }
    if target_is_present(&output, "--output")? {
        let metadata =
            fs::symlink_metadata(&output).map_err(|error| io_error("stat --output", error))?;
        if !metadata.is_dir() {
            return Err(contract_error(
                "existing --output must be a direct non-symlink directory",
            ));
        }
    }
    let python_reproduction_intent = canonical_existing_cli_path(
        &cli.python_reproduction_intent,
        "--python-reproduction-intent",
    )?;
    let python_reproduction_receipt = canonical_existing_cli_path(
        &cli.python_reproduction_receipt,
        "--python-reproduction-receipt",
    )?;
    if python_reproduction_intent != run_root.join("python_reproduction_intent_v1.toml")
        || python_reproduction_receipt != run_root.join("python_reproduction_v1.toml")
    {
        return Err(contract_error(
            "Python reproduction evidence is not in the carrier-owned run root",
        ));
    }
    let mut paths = vec![
        ("manifest", manifest),
        ("contract", contract_path),
        ("catalog", catalog),
        ("output", output.clone()),
        ("python-reproduction-intent", python_reproduction_intent),
        ("python-reproduction-receipt", python_reproduction_receipt),
        (
            "run-lock",
            canonical_future_cli_path(&cli.run_lock, "--run-lock")?,
        ),
    ];
    if let Some(path) = &cli.reproduce {
        let path = canonical_existing_cli_path(path, "--reproduce")?;
        if path != run_root.join("rust-a/rust_run_v1.toml") {
            return Err(contract_error(
                "--reproduce is not the carrier-owned Rust-A manifest",
            ));
        }
        paths.push(("reproduce", path));
    }
    if let Some(path) = &cli.reproduction_intent {
        let path = canonical_future_cli_path(path, "--reproduction-intent")?;
        if path != run_root.join("rust_reproduction_intent_v1.toml") {
            return Err(contract_error(
                "Rust reproduction intent is not in the carrier-owned run root",
            ));
        }
        paths.push(("reproduction-intent", path));
    }
    if let Some(path) = &cli.reproduction_receipt {
        let path = canonical_future_cli_path(path, "--reproduction-receipt")?;
        if path != run_root.join("rust_reproduction_v1.toml") {
            return Err(contract_error(
                "Rust reproduction receipt is not in the carrier-owned run root",
            ));
        }
        paths.push(("reproduction-receipt", path));
    }
    for left in 0..paths.len() {
        for right in left + 1..paths.len() {
            if paths[left].1 == paths[right].1 {
                return Err(contract_error(format!(
                    "CLI paths {} and {} alias",
                    paths[left].0, paths[right].0
                )));
            }
            #[cfg(unix)]
            if !(reproduction_recovery
                && (matches!(paths[left].0, "manifest" | "catalog")
                    || matches!(paths[right].0, "manifest" | "catalog")))
                && let (Ok(left_metadata), Ok(right_metadata)) =
                    (fs::metadata(&paths[left].1), fs::metadata(&paths[right].1))
                && left_metadata.dev() == right_metadata.dev()
                && left_metadata.ino() == right_metadata.ino()
            {
                return Err(contract_error(format!(
                    "CLI paths {} and {} alias one inode",
                    paths[left].0, paths[right].0
                )));
            }
        }
    }
    for (label, path) in &paths {
        if *label != "output" && path.starts_with(&output) {
            return Err(contract_error(format!(
                "CLI path {label} is inside the generation output root"
            )));
        }
    }
    Ok(())
}

fn validate_factor_value_identity(
    value: &super::eval::FactorValue,
    row: &RegisteredCase,
    carrier: &ExprCorpusCarrier,
    dense_rows: u64,
) -> Result<(), FactorError> {
    if value.id != row.factor_id
        || value.market != "CN"
        || value.expression.canonical() != row.prepared.checked.canonical()
        || value.dates() != carrier.panel().dates()
        || value.instruments() != carrier.panel().instruments()
        || value.values().len() as u64 != dense_rows
        || value.missing().len() as u64 != dense_rows
        || value.input_version().fingerprint() != carrier.panel_version_sha256()
        || value.marks != carrier.panel().marks()
        || value.mask_fingerprint().as_deref() != Some(carrier.participation_fingerprint())
    {
        return Err(contract_error(format!(
            "{} FactorValue identity/axes/marks differ from the rebound carrier",
            row.prepared.catalog.case_id
        )));
    }
    Ok(())
}

fn is_reserved_generation_staging_name(name: &str) -> bool {
    [".rust-a.staging", ".rust-b.staging"]
        .iter()
        .any(|prefix| name == *prefix || name.starts_with(&format!("{prefix}.")))
}

fn reject_generation_staging_roots(run_root: &Path) -> Result<(), FactorError> {
    let lexical_root = lexical_absolute(run_root, "carrier run root")?;
    let canonical_root = canonical_path(&lexical_root)
        .map_err(|error| io_error("canonicalize carrier run root", error))?;
    let root_metadata = fs::symlink_metadata(&lexical_root)
        .map_err(|error| io_error("stat carrier run root", error))?;
    if canonical_root != lexical_root
        || root_metadata.file_type().is_symlink()
        || !root_metadata.is_dir()
    {
        return Err(contract_error(
            "carrier run root must be a direct non-symlink directory",
        ));
    }
    for entry in fs::read_dir(&canonical_root)
        .map_err(|error| io_error("enumerate carrier run root staging entries", error))?
    {
        let entry = entry.map_err(|error| io_error("read carrier run root entry", error))?;
        let name = entry.file_name();
        if is_reserved_generation_staging_name(&name.to_string_lossy()) {
            return Err(contract_error(format!(
                "stale generation staging root exists: {}",
                entry.path().display()
            )));
        }
    }
    Ok(())
}

fn publish_generation(
    cli: &Cli,
    contract: &RustHarnessContract,
    carrier: &ExprCorpusCarrier,
    operators: &OperatorRegistry,
    rows: &[RegisteredCase],
    review_sha256: &str,
    carrier_shape: VerifiedCarrierShape,
) -> Result<LoadedRustRun, FactorError> {
    if target_is_present(&cli.output, "generation output")? {
        return Err(contract_error(format!(
            "generation output already exists: {}",
            cli.output.display()
        )));
    }
    let parent = cli
        .output
        .parent()
        .ok_or_else(|| contract_error("generation output has no parent"))?;
    if !parent.is_dir() {
        return Err(contract_error(
            "generation output parent must already exist",
        ));
    }
    let parent_file = alfars_persistence::corpus_fs::CorpusDirectory::open(parent)
        .map_err(|error| io_error("open generation parent", error))?;
    let generation_logical_bytes = checked_mul(
        carrier_shape.total_cells,
        9,
        "Rust compact generation bytes",
    )?;
    let projected = checked_add(
        generation_logical_bytes,
        contract.physical_format_allowance_bytes,
        "Rust generation physical allowance",
    )?;
    let v2 = contract.profile.catalog_schema == BROAD_ALPHA_BATCH_1_V2_PROFILE.catalog_schema;
    let future_generation_bytes = if v2 && matches!(cli.generation, Generation::A) {
        generation_logical_bytes
    } else {
        0
    };
    let mut residual_result_bytes = if v2 {
        checked_add(
            generation_logical_bytes,
            future_generation_bytes,
            "current plus future Rust result reservation",
        )?
    } else {
        0
    };
    if v2 {
        check_artifact_transition(parent, 0, residual_result_bytes, 0, contract)?;
    } else {
        check_artifact_transition(parent, projected, 0, 0, contract)?;
    }

    let output_name = cli
        .output
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| contract_error("generation output name is not UTF-8"))?;
    reject_generation_staging_roots(parent)?;
    let staging = parent.join(format!(".{output_name}.staging"));
    fs::create_dir(&staging).map_err(|error| io_error("create generation staging root", error))?;
    fs::create_dir(staging.join("cells"))
        .map_err(|error| io_error("create generation cell root", error))?;

    let metadata_path = staging.join("rust_factor_metadata.parquet");
    let metadata = metadata_batch(
        rows,
        &contract.dataset_key,
        carrier.symbol_authority_sha256(),
    )?;
    write_parquet_atomic(
        &metadata_path,
        metadata.schema(),
        &metadata,
        contract,
        parent,
        if v2 {
            ArtifactTransitionReservation::unchanged(residual_result_bytes)
        } else {
            ArtifactTransitionReservation::NONE
        },
    )?;
    let metadata_record = artifact_record(
        &staging,
        "rust_factor_metadata".to_string(),
        "rust_factor_metadata.parquet".to_string(),
        metadata_logical_hash(rows, &contract.dataset_key)?,
        rows.len() as u64,
    )?;

    let engine = EvalEngine::new(operators);
    let mut partitions = Vec::with_capacity(rows.len());
    for (ordinal, row) in rows.iter().enumerate() {
        if row.prepared.catalog.factor_ordinal as usize != ordinal {
            return Err(contract_error(
                "registered case ordinals are not contiguous",
            ));
        }
        let request = prepared_request(row, carrier, operators)?;
        let batch = engine.evaluate_batch(&request)?;
        validate_factor_value_identity(&batch, row, carrier, carrier_shape.dense_rows)?;
        let (bits, missing) = canonical_result_planes(&batch)?;
        // Retain only the compact 9-byte/cell oracle before starting the
        // independent stream evaluation.  This makes the lifetime boundary
        // explicit: no first-evaluation FactorValue plane overlaps the second
        // EvalEngine tree.
        drop(batch);

        let mut stream = engine.evaluate_stream(&request)?;
        let streamed = stream
            .advance()
            .ok_or_else(|| contract_error("FactorStream returned no complete value"))??;
        validate_factor_value_identity(&streamed, row, carrier, carrier_shape.dense_rows)?;
        if !factor_value_matches_compact_planes(&streamed, &bits, &missing)? {
            return Err(contract_error(format!(
                "{} batch/stream/replay identity differs",
                row.prepared.catalog.case_id
            )));
        }
        drop(streamed);
        if stream.advance().is_some() {
            return Err(contract_error(format!(
                "{} batch/stream/replay identity differs",
                row.prepared.catalog.case_id
            )));
        }
        let replayed = stream.replay()?;
        validate_factor_value_identity(&replayed, row, carrier, carrier_shape.dense_rows)?;
        if !factor_value_matches_compact_planes(&replayed, &bits, &missing)? {
            return Err(contract_error(format!(
                "{} batch/stream/replay identity differs",
                row.prepared.catalog.case_id
            )));
        }
        drop(replayed);
        drop(stream);
        drop(request);

        let logical_sha256 = cell_logical_hash(&bits, &missing)?;
        let relative_path = format!("cells/{ordinal:06}.parquet");
        let path = staging.join(&relative_path);
        let result = result_batch(bits, missing, carrier.symbol_authority_sha256())?;
        let next_residual_result_bytes = if v2 {
            residual_result_bytes
                .checked_sub(checked_mul(
                    carrier_shape.dense_rows,
                    9,
                    "one Rust compact partition",
                )?)
                .ok_or_else(|| contract_error("Rust result reservation underflow"))?
        } else {
            0
        };
        write_parquet_atomic(
            &path,
            result.schema(),
            &result,
            contract,
            parent,
            if v2 {
                ArtifactTransitionReservation::reserved_result(
                    residual_result_bytes,
                    next_residual_result_bytes,
                )
            } else {
                ArtifactTransitionReservation::NONE
            },
        )?;
        residual_result_bytes = next_residual_result_bytes;
        drop(result);
        partitions.push(artifact_record(
            &staging,
            format!("cells/{ordinal:06}"),
            relative_path,
            logical_sha256,
            carrier_shape.dense_rows,
        )?);
    }

    let generation = match cli.generation {
        Generation::A => "a",
        Generation::B => "b",
    };
    let manifest = RustRunManifest {
        schema_version: 1,
        implementation: "rust".to_string(),
        generation: generation.to_string(),
        tool_identity: contract.tool_identity.clone(),
        contract_sha256: contract.contract_sha256.clone(),
        carrier_manifest_sha256: carrier.carrier_manifest_sha256().to_string(),
        catalog_sha256: contract.parity_sha256.clone(),
        parity_review_sha256: review_sha256.to_string(),
        code_manifest_sha256: contract.code_manifest_sha256.clone(),
        symbol_authority_sha256: carrier.symbol_authority_sha256().to_string(),
        panel_version_sha256: carrier.panel_version_sha256().to_string(),
        factor_count: rows.len() as u64,
        dense_rows_per_factor: carrier_shape.dense_rows,
        total_cells: carrier_shape.total_cells,
        factor_contracts: rows.iter().map(|row| row.record.clone()).collect(),
        metadata: metadata_record,
        partitions,
    };
    let manifest_path = staging.join("rust_run_v1.toml");
    publish_toml(
        &manifest_path,
        &manifest,
        "Rust run manifest",
        contract,
        parent,
        if v2 {
            ArtifactTransitionReservation::unchanged(residual_result_bytes)
        } else {
            ArtifactTransitionReservation::NONE
        },
    )?;
    alfars_persistence::corpus_fs::sync_directory(&staging)
        .map_err(|error| io_error("fsync generation staging root", error))?;
    let actual = artifact_tree_bytes(&staging)?;
    if actual > projected {
        return Err(FactorError::ResourceLimit {
            detail: format!("Rust generation bytes {actual} exceed projected cap {projected}"),
        });
    }
    check_artifact_transition(parent, 0, residual_result_bytes, 0, contract)?;
    alfars_persistence::corpus_fs::rename_no_replace(
        &parent_file,
        staging
            .file_name()
            .ok_or_else(|| contract_error("staging root has no filename"))?,
        &parent_file,
        cli.output
            .file_name()
            .ok_or_else(|| contract_error("output root has no filename"))?,
    )
    .map_err(|error| io_error("publish generation root without replacement", error))?;
    sync_parent(&cli.output)?;
    check_artifact_transition(parent, 0, residual_result_bytes, 0, contract)?;
    load_rust_run(
        &cli.output.join("rust_run_v1.toml"),
        contract,
        cli.generation,
    )
}

fn run_products(run: &RustRunManifest) -> Vec<(i64, &ArtifactRecord)> {
    std::iter::once((-1, &run.metadata))
        .chain(
            run.partitions
                .iter()
                .enumerate()
                .map(|(ordinal, artifact)| (ordinal as i64, artifact)),
        )
        .collect()
}

fn build_reproduction_intent(
    generation_a: &LoadedRustRun,
    generation_b: &LoadedRustRun,
    contract: &RustHarnessContract,
) -> Result<ReproductionIntent, FactorError> {
    let a = &generation_a.manifest;
    let b = &generation_b.manifest;
    if a.generation != "a"
        || b.generation != "b"
        || a.tool_identity != b.tool_identity
        || a.contract_sha256 != b.contract_sha256
        || a.carrier_manifest_sha256 != b.carrier_manifest_sha256
        || a.catalog_sha256 != b.catalog_sha256
        || a.parity_review_sha256 != b.parity_review_sha256
        || a.code_manifest_sha256 != b.code_manifest_sha256
        || a.symbol_authority_sha256 != b.symbol_authority_sha256
        || a.panel_version_sha256 != b.panel_version_sha256
        || a.factor_count != b.factor_count
        || a.dense_rows_per_factor != b.dense_rows_per_factor
        || a.total_cells != b.total_cells
        || a.factor_contracts != b.factor_contracts
    {
        return Err(contract_error("Rust A/B run identity differs"));
    }
    let a_products = run_products(a);
    let b_products = run_products(b);
    if a_products.len() != b_products.len() {
        return Err(contract_error("Rust A/B product count differs"));
    }
    let mut products = Vec::with_capacity(a_products.len());
    let mut delete_targets = Vec::with_capacity(a_products.len() + 1);
    let mut equal_cell_count = 0u64;
    for ((a_ordinal, left), (b_ordinal, right)) in a_products.into_iter().zip(b_products) {
        if a_ordinal != b_ordinal
            || left.name != right.name
            || left.relative_path != right.relative_path
            || left.byte_length != right.byte_length
            || left.sha256 != right.sha256
            || left.logical_sha256 != right.logical_sha256
            || left.row_count != right.row_count
        {
            return Err(contract_error(format!(
                "Rust A/B product {} differs",
                left.name
            )));
        }
        if a_ordinal >= 0 {
            equal_cell_count = checked_add(
                equal_cell_count,
                left.row_count,
                "Rust reproduction equal cells",
            )?;
        }
        products.push(ReproductionProduct {
            name: left.name.clone(),
            factor_ordinal: a_ordinal,
            a_relative_path: left.relative_path.clone(),
            a_byte_length: left.byte_length,
            a_sha256: left.sha256.clone(),
            a_logical_sha256: left.logical_sha256.clone(),
            a_row_count: left.row_count,
            b_relative_path: right.relative_path.clone(),
            b_byte_length: right.byte_length,
            b_sha256: right.sha256.clone(),
            b_logical_sha256: right.logical_sha256.clone(),
            b_row_count: right.row_count,
            equal_bytes: true,
            equal_logical: true,
            equal_rows: true,
        });
        delete_targets.push(DeleteTarget {
            relative_path: right.relative_path.clone(),
            byte_length: right.byte_length,
            sha256: right.sha256.clone(),
        });
    }
    let (manifest_length, manifest_hash) = hash_file(&generation_b.path)?;
    if manifest_hash != generation_b.sha256 {
        return Err(contract_error(
            "generation-B manifest changed after validation",
        ));
    }
    delete_targets.push(DeleteTarget {
        relative_path: "rust_run_v1.toml".to_string(),
        byte_length: manifest_length,
        sha256: manifest_hash,
    });
    let b_root_name = generation_b
        .path
        .parent()
        .and_then(Path::file_name)
        .and_then(|name| name.to_str())
        .ok_or_else(|| contract_error("generation-B root name is not UTF-8"))?;
    normalize_relative(b_root_name, "generation_b_root_name")?;
    Ok(ReproductionIntent {
        schema_version: 1,
        implementation: "rust".to_string(),
        tool_identity: contract.tool_identity.clone(),
        contract_sha256: contract.contract_sha256.clone(),
        carrier_manifest_sha256: a.carrier_manifest_sha256.clone(),
        catalog_sha256: a.catalog_sha256.clone(),
        parity_review_sha256: a.parity_review_sha256.clone(),
        code_manifest_sha256: contract.code_manifest_sha256.clone(),
        generation_a_manifest_sha256: generation_a.sha256.clone(),
        generation_b_manifest_sha256: generation_b.sha256.clone(),
        equal_product_count: products.len() as u64,
        equal_cell_count,
        all_equal: true,
        generation_b_root_name: b_root_name.to_string(),
        products,
        delete_targets,
    })
}

fn validate_reproduction_intent(
    intent: &ReproductionIntent,
    generation_a: &LoadedRustRun,
    generation_b_root: &Path,
    contract: &RustHarnessContract,
) -> Result<(), FactorError> {
    let a = &generation_a.manifest;
    if intent.schema_version != 1
        || intent.implementation != "rust"
        || intent.tool_identity != contract.tool_identity
        || intent.contract_sha256 != contract.contract_sha256
        || intent.carrier_manifest_sha256 != a.carrier_manifest_sha256
        || intent.catalog_sha256 != a.catalog_sha256
        || intent.parity_review_sha256 != a.parity_review_sha256
        || intent.code_manifest_sha256 != contract.code_manifest_sha256
        || intent.generation_a_manifest_sha256 != generation_a.sha256
        || !intent.all_equal
        || intent.equal_product_count != intent.products.len() as u64
        || intent.delete_targets.len() != intent.products.len() + 1
        || generation_b_root.file_name().and_then(|name| name.to_str())
            != Some(intent.generation_b_root_name.as_str())
    {
        return Err(contract_error(
            "Rust reproduction intent identity/shape mismatch",
        ));
    }
    require_sha256(
        &intent.generation_b_manifest_sha256,
        "intent.generation_b_manifest_sha256",
    )?;
    normalize_relative(
        &intent.generation_b_root_name,
        "intent.generation_b_root_name",
    )?;
    let a_products = run_products(a);
    if a_products.len() != intent.products.len() {
        return Err(contract_error("Rust reproduction intent omits A products"));
    }
    let mut equal_cells = 0u64;
    let mut targets = HashSet::new();
    for (index, ((ordinal, artifact), product)) in
        a_products.into_iter().zip(&intent.products).enumerate()
    {
        let expected_name = if ordinal < 0 {
            "rust_factor_metadata".to_string()
        } else {
            format!("cells/{ordinal:06}")
        };
        if product.factor_ordinal != ordinal
            || product.name != expected_name
            || product.name != artifact.name
            || product.a_relative_path != artifact.relative_path
            || product.a_byte_length != artifact.byte_length
            || product.a_sha256 != artifact.sha256
            || product.a_logical_sha256 != artifact.logical_sha256
            || product.a_row_count != artifact.row_count
            || product.a_relative_path != product.b_relative_path
            || product.a_byte_length != product.b_byte_length
            || product.a_sha256 != product.b_sha256
            || product.a_logical_sha256 != product.b_logical_sha256
            || product.a_row_count != product.b_row_count
            || !product.equal_bytes
            || !product.equal_logical
            || !product.equal_rows
        {
            return Err(contract_error(format!(
                "Rust reproduction product {index} differs from A evidence"
            )));
        }
        normalize_relative(
            &product.b_relative_path,
            &format!("intent.products[{index}].b_relative_path"),
        )?;
        if ordinal >= 0 {
            equal_cells = checked_add(equal_cells, product.a_row_count, "intent equal cells")?;
        }
        let target = &intent.delete_targets[index];
        if target.relative_path != product.b_relative_path
            || target.byte_length != product.b_byte_length
            || target.sha256 != product.b_sha256
        {
            return Err(contract_error(format!(
                "Rust reproduction target {index} differs from B evidence"
            )));
        }
        if !targets.insert(target.relative_path.clone()) {
            return Err(contract_error("Rust reproduction intent repeats a target"));
        }
    }
    if equal_cells != intent.equal_cell_count || equal_cells != a.total_cells {
        return Err(contract_error(
            "Rust reproduction equality cell count mismatch",
        ));
    }
    let manifest_target = intent
        .delete_targets
        .last()
        .ok_or_else(|| contract_error("Rust reproduction intent lacks manifest target"))?;
    if manifest_target.relative_path != "rust_run_v1.toml"
        || manifest_target.sha256 != intent.generation_b_manifest_sha256
        || !targets.insert(manifest_target.relative_path.clone())
    {
        return Err(contract_error("Rust reproduction manifest target differs"));
    }
    for (index, target) in intent.delete_targets.iter().enumerate() {
        normalize_relative(
            &target.relative_path,
            &format!("intent.delete_targets[{index}].relative_path"),
        )?;
        require_sha256(
            &target.sha256,
            &format!("intent.delete_targets[{index}].sha256"),
        )?;
    }
    Ok(())
}

fn final_from_intent(intent: &ReproductionIntent, intent_sha256: String) -> ReproductionFinal {
    ReproductionFinal {
        schema_version: intent.schema_version,
        implementation: intent.implementation.clone(),
        tool_identity: intent.tool_identity.clone(),
        contract_sha256: intent.contract_sha256.clone(),
        carrier_manifest_sha256: intent.carrier_manifest_sha256.clone(),
        catalog_sha256: intent.catalog_sha256.clone(),
        parity_review_sha256: intent.parity_review_sha256.clone(),
        code_manifest_sha256: intent.code_manifest_sha256.clone(),
        generation_a_manifest_sha256: intent.generation_a_manifest_sha256.clone(),
        generation_b_manifest_sha256: intent.generation_b_manifest_sha256.clone(),
        equal_product_count: intent.equal_product_count,
        equal_cell_count: intent.equal_cell_count,
        all_equal: intent.all_equal,
        generation_b_root_name: intent.generation_b_root_name.clone(),
        intent_sha256,
        deleted_target_count: intent.delete_targets.len() as u64,
        all_targets_absent: true,
        products: intent.products.clone(),
        delete_targets: intent.delete_targets.clone(),
    }
}

fn target_path(root: &Path, target: &DeleteTarget, label: &str) -> Result<PathBuf, FactorError> {
    let relative = normalize_relative(&target.relative_path, label)?;
    let lexical_root = lexical_absolute(root, "generation-B root")?;
    let canonical_root = canonical_path(&lexical_root)
        .map_err(|error| io_error("canonicalize generation-B root", error))?;
    if canonical_root != lexical_root {
        return Err(contract_error(
            "generation-B root uses a symlink or lexical alias",
        ));
    }
    let path = canonical_root.join(relative);
    let parent = path
        .parent()
        .ok_or_else(|| contract_error(format!("{label} has no parent")))?;
    let canonical_parent = canonical_path(parent)
        .map_err(|error| io_error(&format!("canonicalize {label} parent"), error))?;
    if canonical_parent != parent {
        return Err(contract_error(format!(
            "{label} parent uses a symlink alias"
        )));
    }
    if canonical_parent != canonical_root && !canonical_parent.starts_with(&canonical_root) {
        return Err(contract_error(format!("{label} escapes generation-B root")));
    }
    Ok(path)
}

fn target_is_present(path: &Path, label: &str) -> Result<bool, FactorError> {
    match fs::symlink_metadata(path) {
        Ok(metadata) if metadata.file_type().is_symlink() => Err(contract_error(format!(
            "{label} is a symlink instead of an absent or regular target"
        ))),
        Ok(_) => Ok(true),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(io_error(&format!("stat {label}"), error)),
    }
}

fn delete_authorized_artifact(
    path: &Path,
    label: &str,
    accounting_root: &Path,
    contract: &RustHarnessContract,
    reservation: ArtifactTransitionReservation,
) -> Result<(), FactorError> {
    let parent = path
        .parent()
        .ok_or_else(|| contract_error("recovery artifact has no parent"))?;
    let directory = alfars_persistence::corpus_fs::CorpusDirectory::open(parent)
        .map_err(|error| io_error("bind recovery artifact parent", error))?;
    check_artifact_transition(
        accounting_root,
        0,
        reservation.before_bytes,
        reservation.released_before_bytes,
        contract,
    )?;
    fs::remove_file(path).map_err(|error| io_error("delete authorized B artifact", error))?;
    directory
        .sync_all()
        .map_err(|error| io_error("fsync recovery artifact parent", error))?;
    if target_is_present(path, label)? {
        return Err(contract_error(
            "authorized B artifact remains after deletion",
        ));
    }
    check_artifact_transition(
        accounting_root,
        0,
        reservation.after_bytes,
        reservation.released_after_bytes,
        contract,
    )
}

fn validate_completed_python_reproduction(
    intent_path: &Path,
    final_path: &Path,
    contract: &RustHarnessContract,
) -> Result<PythonCompletion, FactorError> {
    let intent_path = canonical_existing_cli_path(intent_path, "--python-reproduction-intent")?;
    let final_path = canonical_existing_cli_path(final_path, "--python-reproduction-receipt")?;
    if intent_path.file_name().and_then(|name| name.to_str())
        != Some("python_reproduction_intent_v1.toml")
        || final_path.file_name().and_then(|name| name.to_str())
            != Some("python_reproduction_v1.toml")
        || intent_path.parent() != final_path.parent()
    {
        return Err(contract_error(
            "Python reproduction evidence filenames/parent differ from v1",
        ));
    }
    let (intent, intent_sha256) =
        load_canonical_toml::<ReproductionIntent>(&intent_path, "Python reproduction intent")?;
    let (final_record, _) =
        load_canonical_toml::<ReproductionFinal>(&final_path, "Python reproduction final")?;
    if final_record != final_from_intent(&intent, intent_sha256) {
        return Err(contract_error(
            "Python reproduction final is not the exact durable intent plus deletion proof",
        ));
    }
    if intent.schema_version != 1
        || intent.implementation != "python"
        || intent.tool_identity != contract.tool_identity
        || intent.contract_sha256 != contract.contract_sha256
        || intent.catalog_sha256 != contract.parity_sha256
        || intent.code_manifest_sha256 != contract.code_manifest_sha256
        || !intent.all_equal
        || intent.products.len() < 2
        || intent.equal_product_count != intent.products.len() as u64
        || intent.delete_targets.len() != intent.products.len() + 1
        || !final_record.all_targets_absent
        || final_record.deleted_target_count != intent.delete_targets.len() as u64
    {
        return Err(contract_error(
            "Python reproduction evidence identity/shape is not closed",
        ));
    }
    for (digest, label) in [
        (&intent.contract_sha256, "Python intent contract SHA-256"),
        (
            &intent.carrier_manifest_sha256,
            "Python intent carrier SHA-256",
        ),
        (&intent.catalog_sha256, "Python intent catalog SHA-256"),
        (
            &intent.parity_review_sha256,
            "Python intent parity review SHA-256",
        ),
        (
            &intent.code_manifest_sha256,
            "Python intent code manifest SHA-256",
        ),
        (
            &intent.generation_a_manifest_sha256,
            "Python generation-A manifest SHA-256",
        ),
        (
            &intent.generation_b_manifest_sha256,
            "Python generation-B manifest SHA-256",
        ),
    ] {
        require_sha256(digest, label)?;
    }
    let run_root = final_path
        .parent()
        .ok_or_else(|| contract_error("Python reproduction final has no parent"))?;
    let generation_a = load_python_run(
        &run_root.join("python-a").join("python_run_v1.toml"),
        contract,
    )?;
    if generation_a.sha256 != intent.generation_a_manifest_sha256
        || generation_a.manifest.carrier_manifest_sha256 != intent.carrier_manifest_sha256
        || generation_a.manifest.catalog_sha256 != intent.catalog_sha256
        || generation_a.manifest.parity_review_sha256 != intent.parity_review_sha256
        || generation_a.manifest.code_manifest_sha256 != intent.code_manifest_sha256
    {
        return Err(contract_error(
            "Python reproduction intent differs from retained Python-A identity",
        ));
    }
    let mut expected_generation_b = generation_a.manifest.clone();
    expected_generation_b.generation = "b".to_string();
    let expected_generation_b_bytes = canonical_toml(
        &expected_generation_b,
        "reconstructed Python-B run manifest",
    )?;
    let expected_generation_b_sha256 = sha256_hex(&expected_generation_b_bytes);
    let expected_generation_b_byte_length = expected_generation_b_bytes.len() as u64;
    if intent.generation_b_manifest_sha256 != expected_generation_b_sha256 {
        return Err(contract_error(
            "Python generation-B manifest identity differs from reconstructed retained A",
        ));
    }
    let factor_count = (intent.products.len() - 1) as u64;
    if intent.products[0].a_row_count != factor_count
        || generation_a.manifest.factor_count != factor_count
    {
        return Err(contract_error(
            "Python reproduction metadata row count differs from factor products",
        ));
    }
    let dense_rows_per_factor = intent.products[1].a_row_count;
    if dense_rows_per_factor == 0
        || generation_a.manifest.dense_rows_per_factor != dense_rows_per_factor
        || generation_a.manifest.total_cells != intent.equal_cell_count
    {
        return Err(contract_error(
            "Python reproduction cell products must be nonempty",
        ));
    }
    let generation_a_products = std::iter::once(&generation_a.manifest.metadata)
        .chain(generation_a.manifest.partitions.iter())
        .collect::<Vec<_>>();
    if generation_a_products.len() != intent.products.len() {
        return Err(contract_error(
            "Python reproduction intent omits retained Python-A products",
        ));
    }
    let mut expected_targets = Vec::<(&str, u64, &str)>::with_capacity(intent.products.len());
    let mut equal_cells = 0u64;
    for (index, (product, artifact)) in intent
        .products
        .iter()
        .zip(generation_a_products)
        .enumerate()
    {
        let expected_ordinal = if index == 0 { -1 } else { index as i64 - 1 };
        let expected_name = if index == 0 {
            "python_factor_metadata".to_string()
        } else {
            format!("cells/{:06}", index - 1)
        };
        let expected_relative_path = if index == 0 {
            "python_factor_metadata.parquet".to_string()
        } else {
            format!("cells/{:06}.parquet", index - 1)
        };
        if product.factor_ordinal != expected_ordinal
            || product.name != expected_name
            || product.name != artifact.name
            || product.a_relative_path != expected_relative_path
            || product.a_relative_path != artifact.relative_path
            || product.a_byte_length == 0
            || product.a_byte_length != artifact.byte_length
            || product.a_sha256 != artifact.sha256
            || product.a_logical_sha256 != artifact.logical_sha256
            || product.a_row_count != artifact.row_count
            || product.a_relative_path != product.b_relative_path
            || product.a_byte_length != product.b_byte_length
            || product.a_sha256 != product.b_sha256
            || product.a_logical_sha256 != product.b_logical_sha256
            || product.a_row_count != product.b_row_count
            || !product.equal_bytes
            || !product.equal_logical
            || !product.equal_rows
        {
            return Err(contract_error(format!(
                "Python reproduction product {index} is not exact A/B evidence"
            )));
        }
        normalize_relative(
            &product.a_relative_path,
            &format!("Python intent.products[{index}].a_relative_path"),
        )?;
        normalize_relative(
            &product.b_relative_path,
            &format!("Python intent.products[{index}].b_relative_path"),
        )?;
        for (digest, label) in [
            (&product.a_sha256, "a_sha256"),
            (&product.b_sha256, "b_sha256"),
            (&product.a_logical_sha256, "a_logical_sha256"),
            (&product.b_logical_sha256, "b_logical_sha256"),
        ] {
            require_sha256(digest, &format!("Python product {index} {label}"))?;
        }
        if index > 0 {
            if product.a_row_count != dense_rows_per_factor {
                return Err(contract_error(
                    "Python reproduction cell product row counts differ",
                ));
            }
            equal_cells = checked_add(
                equal_cells,
                product.a_row_count,
                "Python reproduction equal cells",
            )?;
        }
        expected_targets.push((
            product.b_relative_path.as_str(),
            product.b_byte_length,
            product.b_sha256.as_str(),
        ));
    }
    if equal_cells != intent.equal_cell_count {
        return Err(contract_error(
            "Python reproduction equal-cell count differs from products",
        ));
    }
    let mut seen_targets = HashSet::new();
    for (index, target) in intent.delete_targets.iter().enumerate() {
        normalize_relative(
            &target.relative_path,
            &format!("Python intent.delete_targets[{index}].relative_path"),
        )?;
        require_sha256(
            &target.sha256,
            &format!("Python intent.delete_targets[{index}].sha256"),
        )?;
        if !seen_targets.insert(target.relative_path.as_str()) {
            return Err(contract_error(
                "Python reproduction intent repeats a deletion target",
            ));
        }
        if index < expected_targets.len() {
            let expected = expected_targets[index];
            if target.relative_path != expected.0
                || target.byte_length != expected.1
                || target.sha256 != expected.2
            {
                return Err(contract_error(format!(
                    "Python reproduction deletion target {index} differs from product evidence"
                )));
            }
        } else if index == expected_targets.len() {
            if target.relative_path != "python_run_v1.toml"
                || target.byte_length != expected_generation_b_byte_length
                || target.sha256 != expected_generation_b_sha256
            {
                return Err(contract_error(
                    "Python reproduction manifest deletion target differs from B evidence",
                ));
            }
        } else {
            return Err(contract_error(
                "Python reproduction evidence has an extra deletion target",
            ));
        }
    }
    let root_name = normalize_relative(
        &intent.generation_b_root_name,
        "Python intent.generation_b_root_name",
    )?;
    if root_name != Path::new("python-b") {
        return Err(contract_error(
            "Python generation-B root name must be exactly python-b",
        ));
    }
    let root = run_root.join(root_name);
    let canonical_root = canonical_path(&root)
        .map_err(|error| io_error("canonicalize Python generation-B root", error))?;
    let root_metadata = fs::symlink_metadata(&root)
        .map_err(|error| io_error("stat Python generation-B root", error))?;
    if canonical_root != root || root_metadata.file_type().is_symlink() || !root_metadata.is_dir() {
        return Err(contract_error(
            "Python generation-B root must remain a direct non-symlink directory",
        ));
    }
    for (index, target) in intent.delete_targets.iter().enumerate() {
        let label = format!("Python closed target {index}");
        if target_is_present(&target_path(&root, target, &label)?, &label)? {
            return Err(contract_error(
                "Python reproduction final is not closed: a generation-B target remains",
            ));
        }
    }
    Ok(PythonCompletion {
        carrier_manifest_sha256: intent.carrier_manifest_sha256,
        parity_review_sha256: intent.parity_review_sha256,
        factor_count,
        dense_rows_per_factor,
        total_cells: intent.equal_cell_count,
    })
}

fn complete_reproduction(
    cli: &Cli,
    contract: &RustHarnessContract,
    generation_a: &LoadedRustRun,
) -> Result<(), FactorError> {
    let intent_path = cli
        .reproduction_intent
        .as_ref()
        .ok_or_else(|| contract_error("generation B lacks reproduction intent path"))?;
    let final_path = cli
        .reproduction_receipt
        .as_ref()
        .ok_or_else(|| contract_error("generation B lacks reproduction receipt path"))?;
    if intent_path.file_name().and_then(|name| name.to_str())
        != Some("rust_reproduction_intent_v1.toml")
        || final_path.file_name().and_then(|name| name.to_str())
            != Some("rust_reproduction_v1.toml")
    {
        return Err(contract_error("Rust reproduction filenames differ from v1"));
    }
    let (intent, intent_sha256) =
        load_canonical_toml::<ReproductionIntent>(intent_path, "Rust reproduction intent")?;
    validate_reproduction_intent(&intent, generation_a, &cli.output, contract)?;
    let expected_final = final_from_intent(&intent, intent_sha256);
    if target_is_present(final_path, "Rust reproduction final")? {
        let (actual, _) =
            load_canonical_toml::<ReproductionFinal>(final_path, "Rust reproduction final")?;
        if actual != expected_final {
            return Err(contract_error(
                "Rust reproduction final differs from durable intent",
            ));
        }
        for (index, target) in intent.delete_targets.iter().enumerate() {
            let label = format!("final target {index}");
            if target_is_present(&target_path(&cli.output, target, &label)?, &label)? {
                return Err(contract_error("Rust reproduction final has a live target"));
            }
        }
        return Ok(());
    }

    // Validate every still-present member before the first unlink.  Absent
    // exact members are valid crash recovery; a changed member aborts without
    // touching any remaining evidence.
    let v2 = contract.profile.catalog_schema == BROAD_ALPHA_BATCH_1_V2_PROFILE.catalog_schema;
    let compact_cell_bytes = std::mem::size_of::<u64>() as u64 + std::mem::size_of::<u8>() as u64;
    let mut released_result_bytes = 0u64;
    let mut targets = Vec::with_capacity(intent.delete_targets.len());
    for (index, target) in intent.delete_targets.iter().enumerate() {
        let label = format!("delete target {index}");
        let path = target_path(&cli.output, target, &label)?;
        let present = target_is_present(&path, &label)?;
        if present {
            require_regular_nonsymlink(&path, &label)?;
            let (length, hash) = hash_file(&path)?;
            if length != target.byte_length || hash != target.sha256 {
                return Err(contract_error(format!(
                    "delete target {index} changed after intent publication"
                )));
            }
        }
        let restored_logical_bytes = if v2 {
            intent
                .products
                .get(index)
                .filter(|product| product.factor_ordinal >= 0)
                .map(|product| {
                    checked_mul(
                        product.b_row_count,
                        compact_cell_bytes,
                        "deleted Rust result logical bytes",
                    )
                })
                .transpose()?
                .unwrap_or(0)
        } else {
            0
        };
        if !present {
            released_result_bytes = checked_add(
                released_result_bytes,
                restored_logical_bytes,
                "crash-recovered released Rust result bytes",
            )?;
        }
        targets.push((path, restored_logical_bytes));
    }
    let parent = cli
        .output
        .parent()
        .ok_or_else(|| contract_error("generation-B root has no parent"))?;
    for (index, (path, restored_logical_bytes)) in targets.iter().enumerate() {
        let label = format!("delete target {index}");
        if !target_is_present(path, &label)? {
            continue;
        }
        let next_released_result_bytes = checked_add(
            released_result_bytes,
            *restored_logical_bytes,
            "post-delete released Rust result bytes",
        )?;
        delete_authorized_artifact(
            path,
            &label,
            parent,
            contract,
            ArtifactTransitionReservation::released_result(
                released_result_bytes,
                next_released_result_bytes,
            ),
        )?;
        released_result_bytes = next_released_result_bytes;
    }
    let final_bytes = canonical_toml(&expected_final, "Rust reproduction final")?;
    check_artifact_transition(
        parent,
        final_bytes.len() as u64,
        0,
        released_result_bytes,
        contract,
    )?;
    publish_bytes_no_replace(
        final_path,
        &final_bytes,
        "Rust reproduction final",
        contract,
        parent,
        ArtifactTransitionReservation::unchanged_with_released(0, released_result_bytes),
    )?;
    let (actual, _) =
        load_canonical_toml::<ReproductionFinal>(final_path, "Rust reproduction final")?;
    if actual != expected_final {
        return Err(contract_error("published Rust reproduction final changed"));
    }
    Ok(())
}

fn publish_intent_and_complete(
    cli: &Cli,
    contract: &RustHarnessContract,
    generation_a: &LoadedRustRun,
    generation_b: &LoadedRustRun,
) -> Result<(), FactorError> {
    let intent_path = cli
        .reproduction_intent
        .as_ref()
        .ok_or_else(|| contract_error("generation B lacks reproduction intent path"))?;
    let intent = build_reproduction_intent(generation_a, generation_b, contract)?;
    let bytes = canonical_toml(&intent, "Rust reproduction intent")?;
    let parent = cli
        .output
        .parent()
        .ok_or_else(|| contract_error("generation-B root has no parent"))?;
    check_artifact_transition(parent, bytes.len() as u64, 0, 0, contract)?;
    publish_bytes_no_replace(
        intent_path,
        &bytes,
        "Rust reproduction intent",
        contract,
        parent,
        ArtifactTransitionReservation::NONE,
    )?;
    complete_reproduction(cli, contract, generation_a)
}

fn validate_rust_a_python_completion(
    generation_a: &LoadedRustRun,
    python_completion: &PythonCompletion,
) -> Result<(), FactorError> {
    let manifest = &generation_a.manifest;
    if manifest.carrier_manifest_sha256 != python_completion.carrier_manifest_sha256
        || manifest.parity_review_sha256 != python_completion.parity_review_sha256
        || manifest.factor_count != python_completion.factor_count
        || manifest.dense_rows_per_factor != python_completion.dense_rows_per_factor
        || manifest.total_cells != python_completion.total_cells
    {
        return Err(contract_error(
            "retained Rust-A identity/shape differs from the completed Python reproduction",
        ));
    }
    Ok(())
}

fn full_run(cli: Cli, phase: PhaseContract) -> Result<(), FactorError> {
    let contract = RustHarnessContract::load(&cli.contract, &phase)?;
    let recovering = if matches!(cli.generation, Generation::B) {
        cli.reproduction_intent
            .as_ref()
            .map(|path| target_is_present(path, "Rust reproduction intent"))
            .transpose()?
            .unwrap_or(false)
    } else {
        false
    };
    validate_cli_paths(&cli, &contract, recovering)?;
    let run_root = cli
        .output
        .parent()
        .ok_or_else(|| contract_error("generation output has no parent"))?;
    preflight_v2_artifact_capacity(run_root, &contract)?;
    let python_completion = validate_completed_python_reproduction(
        &cli.python_reproduction_intent,
        &cli.python_reproduction_receipt,
        &contract,
    )?;

    if !recovering {
        let (_, manifest_sha256) = hash_file(&cli.manifest)?;
        if manifest_sha256 != python_completion.carrier_manifest_sha256 {
            return Err(contract_error(
                "Rust carrier manifest differs from the completed Python reproduction",
            ));
        }
    }

    if matches!(cli.generation, Generation::B) {
        let reproduce = cli
            .reproduce
            .as_ref()
            .ok_or_else(|| contract_error("generation B lacks --reproduce"))?;
        let generation_a = load_rust_run(reproduce, &contract, Generation::A)?;
        validate_rust_a_python_completion(&generation_a, &python_completion)?;
        if recovering {
            // A durable intent is the sole deletion authority.  Recovery does
            // not reopen the carrier, catalog, corpus, or generation-B
            // manifest; it validates every remaining target against the
            // intent and generation-A evidence, then resumes exact deletion.
            return complete_reproduction(&cli, &contract, &generation_a);
        }
        if cli
            .reproduction_receipt
            .as_ref()
            .map(|path| target_is_present(path, "Rust reproduction final"))
            .transpose()?
            .unwrap_or(false)
        {
            return Err(contract_error(
                "Rust reproduction final exists without its durable intent",
            ));
        }
        if target_is_present(&cli.output, "generation-B output")? {
            let generation_b = load_rust_run(
                &cli.output.join("rust_run_v1.toml"),
                &contract,
                Generation::B,
            )?;
            return publish_intent_and_complete(&cli, &contract, &generation_a, &generation_b);
        }
    } else if target_is_present(&cli.output, "generation-A output")? {
        return Err(contract_error("generation-A output already exists"));
    }

    let factor_rows = catalog_rows(
        &contract.factor_catalog_path,
        &contract.factor_catalog_sha256,
        contract.factor_catalog_rows,
        &contract.source_policy,
    )?;
    let cases = load_admitted_cases(
        &cli.catalog,
        &contract.parity_sha256,
        contract.profile,
        factor_rows,
        contract.budgets.max_admitted_cases,
    )?;
    if cases.len() as u64 != python_completion.factor_count {
        return Err(contract_error(
            "completed Python reproduction factor count differs from admitted parity cases",
        ));
    }
    let (review_sha256, reviews) =
        validate_parity_review(&contract.parity_review_path, &contract, &cases)?;
    if review_sha256 != python_completion.parity_review_sha256 {
        return Err(contract_error(
            "Rust parity review differs from the completed Python reproduction",
        ));
    }
    let corpus_root = corpus_root_from_env()?;
    let sources = contract.source_policy.bind(
        &corpus_root,
        &contract.repository_root,
        &contract.corpus_sha256,
    )?;
    let operators = OperatorRegistry::platform();
    let prepared = checked_cases(&sources, cases, &reviews, &operators)?;
    validate_checked_requirement_liveness(&contract, &prepared)?;

    // Data rebind is deliberately after reviewed source construction and
    // capability closure, but before runtime handles enter factor contracts.
    let carrier = rebind_expr_corpus_carrier(&cli.manifest, &cli.contract)
        .map_err(|error| contract_error(format!("Data carrier rebind failed: {error:?}")))?;
    if carrier.carrier_manifest_sha256() != python_completion.carrier_manifest_sha256 {
        return Err(contract_error(
            "rebound Rust carrier differs from the completed Python reproduction",
        ));
    }
    let dataset = carrier.dataset();
    let (registry, registered) =
        register_cases(prepared, &operators, dataset, &contract, &review_sha256)?;
    if registered.iter().any(|row| {
        registry.get(&row.factor_id).is_none()
            || row.evidence.dependency_data.as_slice() != [dataset]
    }) {
        return Err(contract_error(
            "shared FactorRegistry/GateEvidence lost the rebound Data handle",
        ));
    }
    let carrier_shape = verify_carrier_and_preflight(&carrier, &contract, &registered, &operators)?;
    if carrier_shape.dense_rows != python_completion.dense_rows_per_factor
        || carrier_shape.total_cells != python_completion.total_cells
    {
        return Err(contract_error(
            "completed Python reproduction cell shape differs from Rust preflight",
        ));
    }
    let generation = publish_generation(
        &cli,
        &contract,
        &carrier,
        &operators,
        &registered,
        &review_sha256,
        carrier_shape,
    )?;
    drop(registry);

    if matches!(cli.generation, Generation::B) {
        let reproduce = cli
            .reproduce
            .as_ref()
            .ok_or_else(|| contract_error("generation B lacks --reproduce"))?;
        let generation_a = load_rust_run(reproduce, &contract, Generation::A)?;
        publish_intent_and_complete(&cli, &contract, &generation_a, &generation)?;
    }
    Ok(())
}

fn reload_phase_under_lock(
    contract_path: &Path,
    expected_sha256: &str,
) -> Result<PhaseContract, FactorError> {
    let locked_phase = PhaseContract::load(contract_path)?;
    if locked_phase.sha256 != expected_sha256 {
        return Err(contract_error(
            "corpus contract identity changed across shared run-lock acquisition",
        ));
    }
    Ok(locked_phase)
}

/// Run the local checked Expr-corpus diagnostic.
///
/// This is a tool-orchestration entry only. It deliberately takes opaque CLI
/// arguments and returns no raw AST, unchecked contract, or factor identity.
#[doc(hidden)]
pub fn run_expr_corpus_diagnostic(args: Vec<OsString>) -> Result<(), FactorError> {
    let cli = Cli::parse(args)?;
    let phase = PhaseContract::load(&cli.contract)?;
    let run_lock_path = canonical_shared_run_lock_path(&cli.manifest, &cli.run_lock)?;
    let run_root = run_lock_path
        .parent()
        .ok_or_else(|| contract_error("shared run lock has no carrier run root"))?
        .to_path_buf();
    let run_lock = SharedRunLock::acquire(&run_lock_path, phase.tool_identity()?, &phase.sha256)?;
    let run_result =
        reload_phase_under_lock(&cli.contract, &phase.sha256).and_then(|locked_phase| {
            reject_generation_staging_roots(&run_root)?;
            full_run(cli, locked_phase)
        });
    let release_result = run_lock.release();
    match (run_result, release_result) {
        (Ok(()), Ok(())) => Ok(()),
        (Err(error), Ok(())) => Err(error),
        (Ok(()), Err(error)) => Err(error),
        (Err(run_error), Err(release_error)) => Err(contract_error(format!(
            "Rust corpus run failed with {run_error:?}; shared lock release also failed with {release_error:?}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn error_text(error: FactorError) -> String {
        match error {
            FactorError::ContractViolation { detail }
            | FactorError::Numerical { detail }
            | FactorError::ResourceLimit { detail } => detail,
            FactorError::GateRejected { reason }
            | FactorError::Storage { reason }
            | FactorError::Parse { source: reason } => reason,
            other => format!("{other:?}"),
        }
    }

    /// Structural carrier for labeled binary64 integrity vectors. The cells
    /// in this helper are not market observations or financial evidence.
    fn pointwise_integrity_panel(
        left: &[(f64, Option<MissingReason>)],
        right: &[(f64, Option<MissingReason>)],
    ) -> alfars_data::Panel {
        assert_eq!(left.len(), right.len(), "integrity operand width");
        assert!(!left.is_empty(), "integrity vectors are non-empty");

        let date = Date::from_civil(2024, 6, 12).expect("integrity calendar date");
        let dates = vec![alfars_core::time::TradingDate::from_days(u64::from(
            date.days(),
        ))];
        let instruments = (1..=left.len())
            .map(|offset| alfars_core::ids::InstrumentId::new(offset as u64))
            .collect::<Vec<_>>();
        let fields = [
            alfars_data::FieldName::new("left"),
            alfars_data::FieldName::new("right"),
        ];
        let values = left
            .iter()
            .chain(right)
            .map(|(value, _)| *value)
            .collect::<Vec<_>>();
        let missing = left
            .iter()
            .chain(right)
            .map(|(_, reason)| reason.clone())
            .collect::<Vec<_>>();
        let core = alfars_data::PanelCore::try_new(
            fields.len(),
            dates,
            instruments.clone(),
            values,
            missing,
        )
        .expect("valid pointwise integrity PanelCore");

        let mut data_contract = alfars_data::testkit::tick_contract();
        data_contract.fields = fields
            .iter()
            .cloned()
            .map(|name| alfars_data::FieldSpec {
                name,
                dtype: alfars_data::FieldDType::Ratio,
                unit: "pure-binary64-integrity".to_string(),
                range: None,
            })
            .collect();
        let mut data_registry = alfars_data::DatasetRegistry::new();
        let dataset = data_registry
            .register(alfars_data::DatasetDescriptor {
                name: "expr-corpus-pointwise-integrity-not-market-data".to_string(),
                market: "CN".to_string(),
                asset_class: alfars_data::AssetClass::Alternative,
                contract: data_contract,
                caliber: alfars_data::CaliberDecl {
                    entries: Vec::new(),
                },
                disclosure: alfars_data::DisclosureDecl {
                    ready_by: "integrity-only".to_string(),
                    pit_rule: alfars_data::PitRule::EarliestKnowable,
                },
                frequency: Frequency::D1,
                source: alfars_core::ids::SourceId(1),
                storage: alfars_core::ids::StorageHandle::new(1),
            })
            .expect("register pointwise integrity carrier");
        let input_version = alfars_core::ids::DataVersion::new(
            dataset,
            "expr-corpus-pointwise-integrity-v1",
            alfars_core::time::Timestamp::from_micros(1),
        );
        let lineages = instruments
            .iter()
            .map(|instrument| {
                alfars_data::PanelInputLineage::new(
                    *instrument,
                    fields.to_vec(),
                    input_version.clone(),
                )
            })
            .collect();
        let session = |hour, minute| {
            alfars_core::time::Timestamp::from_civil_utc(2024, 6, 12, hour, minute, 0, 0)
                .expect("integrity calendar session")
        };
        let calendar = alfars_data::BoundCalendar::try_new(
            "expr-corpus-pointwise-integrity-calendar".to_string(),
            Arc::new(alfars_core::time::CalendarFacts {
                kind: alfars_core::time::CalendarKind::Trading,
                version: alfars_core::time::CalendarVersion::Official,
                market: "CN".to_string(),
                days: vec![alfars_core::time::CalendarDay {
                    date,
                    sessions: vec![
                        (session(1, 30), session(3, 30)),
                        (session(5, 0), session(7, 0)),
                    ],
                    tags: Vec::new(),
                }],
                published_at: alfars_core::time::Timestamp::from_micros(1),
            }),
        )
        .expect("bind pointwise integrity calendar");
        let version = alfars_data::PanelVersion::try_new(
            &data_registry,
            fields.to_vec(),
            lineages,
            alfars_core::time::Timestamp::from_civil_utc(2024, 6, 13, 0, 0, 0, 0)
                .expect("integrity carrier as-of"),
            calendar.lineage().clone(),
            None,
            alfars_data::PanelPriceBasis::Raw,
            &core,
        )
        .expect("build pointwise integrity PanelVersion");
        alfars_data::Panel::try_new(core, Vec::new(), version)
            .expect("build pointwise integrity Panel")
    }

    fn evaluate_pointwise_expression(
        expression: crate::Expr,
        left: &[(f64, Option<MissingReason>)],
        right: &[(f64, Option<MissingReason>)],
    ) -> Result<super::super::eval::FactorValue, FactorError> {
        let operator_registry = OperatorRegistry::platform();
        let engine = EvalEngine::new(&operator_registry);
        engine.evaluate_batch(&crate::EvalRequest {
            factor_id: FactorId::new(90_001),
            expression,
            inputs: vec![ExprInput::panel(pointwise_integrity_panel(left, right))],
            market: "CN".to_string(),
            window: None,
            participation: None,
        })
    }

    fn evaluate_pointwise_integrity(
        operation: &str,
        left: &[(f64, Option<MissingReason>)],
        right: &[(f64, Option<MissingReason>)],
    ) -> Result<super::super::eval::FactorValue, FactorError> {
        evaluate_pointwise_expression(
            crate::Expr::Binary {
                left: Arc::new(crate::Expr::Column("1d:left".to_string())),
                op: operation.to_string(),
                right: Arc::new(crate::Expr::Column("1d:right".to_string())),
            },
            left,
            right,
        )
    }

    #[test]
    fn expr_corpus_broad_alpha_pointwise_boundaries() {
        // Labeled pure numerical integrity vectors only: none of these cells
        // are market observations or acceptance evidence.
        for (label, operation, left, right, expected) in [
            ("add", "add", 3.0, 2.0, 5.0),
            ("subtract", "sub", 3.0, 2.0, 1.0),
            ("multiply", "mul", 3.0, 2.0, 6.0),
            ("divide", "div", 3.0, 2.0, 1.5),
        ] {
            let expected: f64 = expected;
            let value = evaluate_pointwise_integrity(operation, &[(left, None)], &[(right, None)])
                .unwrap_or_else(|error| panic!("{label} integrity evaluation failed: {error:?}"));
            let (bits, missing) = canonical_result_planes(&value)
                .unwrap_or_else(|error| panic!("{label} corpus encoding failed: {error:?}"));
            assert_eq!(bits, vec![expected.to_bits()], "{label} output bits");
            assert_eq!(missing, vec![0], "{label} output missing code");
        }

        let literal_two = 2.0_f64;
        let literal_epsilon = 0.001_f64;
        assert_eq!(literal_two.to_bits(), 0x4000_0000_0000_0000);
        assert_eq!(literal_epsilon.to_bits(), 0x3f50_624d_d2f1_a9fc);
        let high_low_plus_epsilon = crate::Expr::Binary {
            left: Arc::new(crate::Expr::Binary {
                left: Arc::new(crate::Expr::Column("1d:left".to_string())),
                op: "sub".to_string(),
                right: Arc::new(crate::Expr::Column("1d:right".to_string())),
            }),
            op: "add".to_string(),
            right: Arc::new(crate::Expr::Literal(crate::Literal::Float(literal_epsilon))),
        };
        let exact_cancellation = evaluate_pointwise_expression(
            high_low_plus_epsilon,
            &[(0.0, None)],
            &[(literal_epsilon, None)],
        )
        .expect("evaluate exact high-low+0.001 cancellation");
        let (bits, missing) = canonical_result_planes(&exact_cancellation)
            .expect("encode exact high-low+0.001 cancellation");
        assert_eq!(bits, vec![0x0000_0000_0000_0000]);
        assert_eq!(missing, vec![0]);

        let generic_missing = Some(MissingReason::Missing);
        let generic_missing_division = evaluate_pointwise_integrity(
            "div",
            &[
                (f64::NAN, generic_missing.clone()),
                (1.0, None),
                (f64::NAN, generic_missing.clone()),
            ],
            &[
                (2.0, None),
                (f64::NAN, generic_missing.clone()),
                (f64::NAN, generic_missing.clone()),
            ],
        )
        .expect("generic Missing numerator/denominator/both propagate");
        assert_eq!(
            generic_missing_division.missing(),
            &vec![generic_missing; 3]
        );
        let (bits, missing) = canonical_result_planes(&generic_missing_division)
            .expect("encode generic Missing numerator/denominator/both");
        assert_eq!(bits, vec![0x7ff8_0000_0000_0000; 3]);
        assert_eq!(missing, vec![1; 3]);

        let zero_numerators = [(1.0, None), (1.0, None), (0.0, None), (-0.0, None)];
        let signed_zero_denominators = [(0.0, None), (-0.0, None), (0.0, None), (-0.0, None)];
        let zero_domain =
            evaluate_pointwise_integrity("div", &zero_numerators, &signed_zero_denominators)
                .expect("both signed-zero denominator classes evaluate to missing");
        assert!(zero_domain.values().iter().all(|value| value.is_nan()));
        assert_eq!(
            zero_domain.missing(),
            &vec![Some(MissingReason::Missing); 4],
            "zero-domain division is generic Missing before corpus encoding"
        );
        let (bits, missing) =
            canonical_result_planes(&zero_domain).expect("encode zero-domain division");
        assert_eq!(bits, vec![f64::NAN.to_bits(); 4]);
        assert_eq!(missing, vec![1; 4]);

        let least_subnormal = f64::from_bits(1);
        let signed_finite = evaluate_pointwise_integrity(
            "div",
            &[
                (0.0, None),
                (-0.0, None),
                (0.0, None),
                (-0.0, None),
                (least_subnormal, None),
                (-least_subnormal, None),
            ],
            &[
                (2.0, None),
                (2.0, None),
                (-2.0, None),
                (-2.0, None),
                (1.0, None),
                (1.0, None),
            ],
        )
        .expect("finite signed-zero/subnormal division");
        let (bits, missing) =
            canonical_result_planes(&signed_finite).expect("encode finite edge classes");
        assert_eq!(
            bits,
            vec![
                0x0000_0000_0000_0000,
                0x8000_0000_0000_0000,
                0x8000_0000_0000_0000,
                0x0000_0000_0000_0000,
                0x0000_0000_0000_0001,
                0x8000_0000_0000_0001,
            ],
            "finite signed-zero and subnormal bits are exact"
        );
        assert_eq!(missing, vec![0; 6]);

        let integrity_date = alfars_core::time::TradingDate::from_days(1);
        let integrity_instrument = alfars_core::ids::InstrumentId::new(1);
        for (label, values) in [
            ("NaN in left operand", [f64::NAN, 1.0]),
            ("NaN in right operand", [1.0, f64::NAN]),
            ("positive infinity in left operand", [f64::INFINITY, 1.0]),
            (
                "negative infinity in left operand",
                [f64::NEG_INFINITY, 1.0],
            ),
            ("positive infinity in right operand", [1.0, f64::INFINITY]),
            (
                "negative infinity in right operand",
                [1.0, f64::NEG_INFINITY],
            ),
        ] {
            let error = alfars_data::PanelCore::try_new(
                2,
                vec![integrity_date],
                vec![integrity_instrument],
                values.to_vec(),
                vec![None, None],
            )
            .unwrap_err();
            assert!(
                format!("{error}").contains("present value")
                    && format!("{error}").contains("not finite"),
                "{label} was not rejected at the present-input boundary: {error}"
            );
        }

        let noncanonical_nan = f64::from_bits(0xfff8_0000_0000_0042);
        for (reason, code) in [
            (MissingReason::Missing, 1),
            (MissingReason::NotTradable, 2),
            (MissingReason::Zero, 3),
            (MissingReason::NotInUniverse, 4),
        ] {
            let (bits, observed_code) =
                canonical_result_cell(noncanonical_nan, &Some(reason), code as usize)
                    .expect("canonicalize nonzero corpus missing code");
            assert_eq!(bits, 0x7ff8_0000_0000_0000);
            assert_eq!(observed_code, code);
        }

        let largest = f64::MAX;
        let smallest = f64::from_bits(1);
        for (label, operation, left, right) in [
            ("add overflow", "add", largest, largest),
            ("subtract overflow", "sub", largest, -largest),
            ("multiply overflow", "mul", largest, 2.0),
            ("divide overflow", "div", largest, smallest),
        ] {
            match evaluate_pointwise_integrity(operation, &[(left, None)], &[(right, None)]) {
                Err(FactorError::Numerical { detail }) => assert!(
                    detail.contains("inf produced by operator kernel"),
                    "{label}: {detail}"
                ),
                other => panic!("{label} must reject present infinity, got {other:?}"),
            }
        }

        for (reason, code) in [
            (MissingReason::NotTradable, 2),
            (MissingReason::Zero, 3),
            (MissingReason::NotInUniverse, 4),
        ] {
            assert_eq!(missing_code(&Some(reason.clone())), code);
            for operand in ["left", "right"] {
                let missing = (f64::NAN, Some(reason.clone()));
                let finite = (1.0, None);
                let (left, right) = if operand == "left" {
                    ([missing.clone()], [finite])
                } else {
                    ([finite], [missing.clone()])
                };
                match evaluate_pointwise_integrity("div", &left, &right) {
                    Err(FactorError::ContractViolation { detail }) => {
                        assert!(
                            detail.contains(&format!("MissingReason::{reason:?}")),
                            "{detail}"
                        );
                        assert!(
                            detail.contains("composition precedence is not frozen"),
                            "{detail}"
                        );
                    }
                    other => panic!(
                        "MissingReason::{reason:?} code {code} in {operand} must fail before evaluation, got {other:?}"
                    ),
                }
            }
        }
    }

    fn legacy_phase_fixture() -> PhaseContract {
        let bytes = include_bytes!("../../../tests/golden/expr_corpus/corpus_contract_v1.toml");
        assert_eq!(sha256_hex(bytes), LEGACY_V1_CONTRACT_SHA256);
        PhaseContract {
            root: toml::from_str(
                std::str::from_utf8(bytes).expect("legacy contract fixture must be UTF-8"),
            )
            .expect("parse legacy contract fixture"),
            sha256: LEGACY_V1_CONTRACT_SHA256.to_string(),
            predecessor_source_view_key_order: None,
        }
    }

    fn v2_phase_fixture() -> PhaseContract {
        let mut phase = legacy_phase_fixture();
        phase.sha256 = "f".repeat(64);
        phase
            .root
            .get_mut("catalog_schema")
            .and_then(toml::Value::as_table_mut)
            .expect("catalog_schema table")
            .insert(
                "version".to_string(),
                toml::Value::String("expr-corpus-catalog-v2".to_string()),
            );
        let harness = phase
            .root
            .get_mut("python_harness")
            .and_then(toml::Value::as_table_mut)
            .expect("python_harness table");
        harness.insert(
            "lowering_profile".to_string(),
            toml::Value::String("broad-alpha-batch-1-v2".to_string()),
        );
        harness.insert(
            "tool_identity".to_string(),
            toml::Value::String("expr-corpus-harness-v2".to_string()),
        );
        harness.insert(
            "parity_review_relative_path".to_string(),
            toml::Value::String("parity_review_v2.toml".to_string()),
        );
        let mut routing = toml::Table::new();
        for (key, value) in [
            ("unified_root", "ALFARS_EXPR_CORPUS_ROOT"),
            ("corpus_authority_root", "ALFARS_EXPR_CORPUS_ROOT"),
            ("repository_authority_root", "contract_repository_root"),
            (
                "repository_authority_prefix",
                "assets/factor_library/reference/",
            ),
            (
                "repository_authority_allowlist",
                "catalog_authority_sources.files",
            ),
            ("reference_expression_root", "contract_repository_root"),
            (
                "reference_expression_allowlist",
                "catalog_authority_sources.files",
            ),
        ] {
            routing.insert(key.to_string(), toml::Value::String(value.to_string()));
        }
        phase.root.insert(
            "catalog_path_routing".to_string(),
            toml::Value::Table(routing),
        );
        let mut predecessor = toml::Table::new();
        predecessor.insert(
            "schema_version".to_string(),
            toml::Value::String(BROAD_ALPHA_PREDECESSOR_SCHEMA_VERSION.to_string()),
        );
        predecessor.insert(
            "payload_sha256".to_string(),
            toml::Value::String(BROAD_ALPHA_PREDECESSOR_PAYLOAD_SHA256.to_string()),
        );
        predecessor.insert(
            "receipt_relative_path".to_string(),
            toml::Value::String(BROAD_ALPHA_PREDECESSOR_RECEIPT_RELATIVE_PATH.to_string()),
        );
        predecessor.insert(
            "receipt_sha256".to_string(),
            toml::Value::String(BROAD_ALPHA_PREDECESSOR_RECEIPT_SHA256.to_string()),
        );
        phase.root.insert(
            "predecessor_source_view".to_string(),
            toml::Value::Table(predecessor),
        );
        phase.predecessor_source_view_key_order = Some(
            PREDECESSOR_SOURCE_VIEW_KEYS
                .iter()
                .map(|key| (*key).to_string())
                .collect(),
        );
        let mut selection = toml::Table::new();
        selection.insert(
            "catalog_generation_profile".to_string(),
            toml::Value::String("broad-alpha-batch-1".to_string()),
        );
        selection.insert(
            "technical_source_file".to_string(),
            toml::Value::String("technical.md".to_string()),
        );
        selection.insert("prefilter_count".to_string(), toml::Value::Integer(97));
        selection.insert("additive_case_count".to_string(), toml::Value::Integer(8));
        selection.insert("selected_case_count".to_string(), toml::Value::Integer(105));
        selection.insert(
            "membership".to_string(),
            toml::Value::String(
                "all_dated_technical_records_plus_exact_reviewed_additive_case_ids".to_string(),
            ),
        );
        selection.insert(
            "additive_case_ids".to_string(),
            toml::Value::Array(
                BROAD_ALPHA_BATCH_1_ADDITIVE_CASE_IDS
                    .iter()
                    .map(|case_id| toml::Value::String((*case_id).to_string()))
                    .collect(),
            ),
        );
        selection.insert("admitted_case_count".to_string(), toml::Value::Integer(9));
        selection.insert(
            "admitted_case_ids".to_string(),
            toml::Value::Array(
                BROAD_ALPHA_BATCH_1_ADMITTED_CASE_IDS
                    .iter()
                    .map(|case_id| toml::Value::String((*case_id).to_string()))
                    .collect(),
            ),
        );
        selection.insert(
            "phase1_lowering_state".to_string(),
            toml::Value::String(READY_PHASE.to_string()),
        );
        phase.root.insert(
            "catalog_selection".to_string(),
            toml::Value::Table(selection),
        );
        phase
    }

    fn source_identity(path: &str, bytes: &[u8]) -> CatalogSourceIdentity {
        CatalogSourceIdentity {
            relative_path: path.to_string(),
            byte_length: bytes.len() as u64,
            line_count: bytes.iter().filter(|byte| **byte == b'\n').count() as u64,
            sha256: sha256_hex(bytes),
        }
    }

    fn one_source_policy(corpus_bytes: &[u8], authority_bytes: &[u8]) -> CatalogSourcePolicy {
        let corpus = source_identity("technical.md", corpus_bytes);
        let authority = source_identity(
            "assets/factor_library/reference/reference.md",
            authority_bytes,
        );
        CatalogSourcePolicy {
            corpus_files: HashMap::from([(corpus.relative_path.clone(), corpus)]),
            authority_files: HashMap::from([(authority.relative_path.clone(), authority)]),
        }
    }

    fn corpus_manifest_sha(policy: &CatalogSourcePolicy) -> String {
        let mut paths = policy.corpus_files.keys().collect::<Vec<_>>();
        paths.sort_by(|left, right| left.as_bytes().cmp(right.as_bytes()));
        let mut manifest = Vec::new();
        for path in paths {
            manifest.extend_from_slice(policy.corpus_files[path].sha256.as_bytes());
            manifest.extend_from_slice(b"  ");
            manifest.extend_from_slice(path.as_bytes());
            manifest.push(b'\n');
        }
        sha256_hex(&manifest)
    }

    fn routing_fixture() -> (
        tempfile::TempDir,
        PathBuf,
        PathBuf,
        CatalogSourcePolicy,
        String,
    ) {
        let directory = tempfile::tempdir().expect("routing tempdir");
        let corpus_root = directory.path().join("corpus");
        let repository_root = directory.path().join("repository");
        fs::create_dir(&corpus_root).expect("create corpus root");
        fs::create_dir_all(repository_root.join("assets/factor_library/reference"))
            .expect("create repository authority root");
        let corpus_bytes = b"close / lag(close, 20)\n";
        let authority_bytes = b"$field / close\n";
        fs::write(corpus_root.join("technical.md"), corpus_bytes).expect("write corpus source");
        fs::write(
            repository_root.join("assets/factor_library/reference/reference.md"),
            authority_bytes,
        )
        .expect("write authority source");
        fs::write(repository_root.join("technical.md"), corpus_bytes)
            .expect("write forbidden same-name repository substitute");
        let policy = one_source_policy(corpus_bytes, authority_bytes);
        let manifest = corpus_manifest_sha(&policy);
        (directory, corpus_root, repository_root, policy, manifest)
    }

    fn source_table(declared_count: i64, rows: &[CatalogSourceIdentity]) -> toml::Table {
        let mut result = toml::Table::new();
        result.insert(
            "file_count".to_string(),
            toml::Value::Integer(declared_count),
        );
        result.insert(
            "files".to_string(),
            toml::Value::Array(
                rows.iter()
                    .map(|identity| {
                        let mut row = toml::Table::new();
                        row.insert(
                            "name".to_string(),
                            toml::Value::String(identity.relative_path.clone()),
                        );
                        row.insert(
                            "bytes".to_string(),
                            toml::Value::Integer(identity.byte_length as i64),
                        );
                        row.insert(
                            "lines".to_string(),
                            toml::Value::Integer(identity.line_count as i64),
                        );
                        row.insert(
                            "sha256".to_string(),
                            toml::Value::String(identity.sha256.clone()),
                        );
                        toml::Value::Table(row)
                    })
                    .collect(),
            ),
        );
        result
    }

    #[test]
    fn expr_corpus_contract_profiles_are_closed() {
        let v1 = CatalogProfile::parse(&legacy_phase_fixture()).expect("select exact legacy v1");
        assert_eq!(v1, MTM_ONLY_V1_PROFILE);
        assert_eq!(v1.lowering_profile, "mtm-only-v1");
        assert_eq!(v1.tool_identity, "expr-corpus-harness-v1");
        assert_eq!(v1.gate_code_id_prefix, "expr-corpus-harness-v1");
        assert_eq!(v1.gate_version_prefix, "corpus_contract_v1");
        assert_eq!(v1.market_version_prefix, "corpus-contract-v1");
        assert_eq!(
            (v1.factor_rows, v1.parity_rows, v1.admitted_cases),
            (1698, 97, 1)
        );
        assert_eq!(v1.technical_prefilter_rows, 97);
        assert!(v1.additive_case_ids.is_empty());
        assert_eq!(v1.admitted_case_ids, [MTM_CASE_ID]);
        assert_eq!(v1.predecessor_schema_version, None);
        assert_eq!(v1.predecessor_payload_sha256, None);
        assert_eq!(v1.predecessor_receipt_relative_path, None);
        assert_eq!(v1.predecessor_receipt_sha256, None);
        assert_eq!(v1.required_code_paths.len(), 23);
        assert!(
            !v1.required_code_paths
                .contains(&"scripts/expr_corpus/predecessor_source_view.py")
        );

        let v2 = CatalogProfile::parse(&v2_phase_fixture()).expect("select explicit v2");
        assert_eq!(v2, BROAD_ALPHA_BATCH_1_V2_PROFILE);
        assert_eq!(v2.lowering_profile, "broad-alpha-batch-1-v2");
        assert_eq!(v2.tool_identity, "expr-corpus-harness-v2");
        assert_eq!(v2.gate_code_id_prefix, "expr-corpus-harness-v2");
        assert_eq!(v2.gate_version_prefix, "corpus_contract_v2");
        assert_eq!(v2.market_version_prefix, "corpus-contract-v2");
        assert_eq!(
            (v2.factor_rows, v2.parity_rows, v2.admitted_cases),
            (1698, 105, 9)
        );
        assert_eq!(v2.technical_prefilter_rows, 97);
        assert_eq!(v2.additive_case_ids.len(), 8);
        assert_eq!(v2.admitted_case_ids.len(), 9);
        assert_eq!(
            v2.predecessor_schema_version,
            Some(BROAD_ALPHA_PREDECESSOR_SCHEMA_VERSION)
        );
        assert_eq!(
            v2.predecessor_payload_sha256,
            Some(BROAD_ALPHA_PREDECESSOR_PAYLOAD_SHA256)
        );
        assert_eq!(
            v2.predecessor_receipt_relative_path,
            Some(BROAD_ALPHA_PREDECESSOR_RECEIPT_RELATIVE_PATH)
        );
        assert_eq!(
            v2.predecessor_receipt_sha256,
            Some(BROAD_ALPHA_PREDECESSOR_RECEIPT_SHA256)
        );
        assert!(
            v2.additive_case_ids
                .windows(2)
                .all(|pair| pair[0].as_bytes() < pair[1].as_bytes())
        );
        assert!(
            v2.admitted_case_ids
                .windows(2)
                .all(|pair| pair[0].as_bytes() < pair[1].as_bytes())
        );
        assert!(v2.admitted_case_ids.contains(&MTM_CASE_ID));
        assert_eq!(v2.required_code_paths.len(), 27);
        assert!(
            v2.required_code_paths
                .contains(&"scripts/expr_corpus/predecessor_source_view.py")
        );
        assert!(
            v2.required_code_paths
                .contains(&"scripts/expr_corpus/tests/test_predecessor_source_view.py")
        );
        let mut crossed_carrier_code_manifest = v2_phase_fixture();
        crossed_carrier_code_manifest
            .root
            .get_mut("data_carrier")
            .and_then(toml::Value::as_table_mut)
            .expect("data_carrier table")
            .insert(
                "harness_code_manifest_sha256".to_string(),
                toml::Value::String("0".repeat(64)),
            );
        assert!(
            error_text(CatalogProfile::parse(&crossed_carrier_code_manifest).unwrap_err())
                .contains("Data/Rust harness code manifest contracts diverge")
        );
        assert_eq!(v1.factor_artifact, v2.factor_artifact);
        assert_eq!(v2.parity_artifact.path, "parity_cases_v2_tsv_path");
        assert_eq!(PYTHON_RUN_TOP_LEVEL_KEYS.len(), 16);
        assert_eq!(RUST_RUN_TOP_LEVEL_KEYS.len(), 17);
        assert!(is_canonical_civil_date("2024-02-29"));
        assert!(!is_canonical_civil_date("2023-02-29"));
        assert!(!is_canonical_civil_date("set:alpha158"));

        let mut unpinned_v1 = legacy_phase_fixture();
        unpinned_v1.sha256 = "0".repeat(64);
        assert!(
            error_text(CatalogProfile::parse(&unpinned_v1).unwrap_err())
                .contains("exact legacy contract SHA")
        );

        let mut absent_profile = v2_phase_fixture();
        absent_profile
            .root
            .get_mut("python_harness")
            .and_then(toml::Value::as_table_mut)
            .expect("python_harness")
            .remove("lowering_profile");
        assert!(
            error_text(CatalogProfile::parse(&absent_profile).unwrap_err())
                .contains("key set differs")
        );

        let mut crossed_profile = v2_phase_fixture();
        crossed_profile
            .root
            .get_mut("python_harness")
            .and_then(toml::Value::as_table_mut)
            .expect("python_harness")
            .insert(
                "lowering_profile".to_string(),
                toml::Value::String("mtm-only-v1".to_string()),
            );
        assert!(
            error_text(CatalogProfile::parse(&crossed_profile).unwrap_err())
                .contains("unknown catalog v2 lowering profile")
        );

        let mut crossed_identity = v2_phase_fixture();
        crossed_identity
            .root
            .get_mut("python_harness")
            .and_then(toml::Value::as_table_mut)
            .expect("python_harness")
            .insert(
                "tool_identity".to_string(),
                toml::Value::String("expr-corpus-harness-v1".to_string()),
            );
        assert!(
            error_text(CatalogProfile::parse(&crossed_identity).unwrap_err())
                .contains("requires tool_identity")
        );

        let mut open_route = v2_phase_fixture();
        open_route
            .root
            .get_mut("catalog_path_routing")
            .and_then(toml::Value::as_table_mut)
            .expect("catalog_path_routing")
            .insert(
                "unified_root".to_string(),
                toml::Value::String("contract_repository_root".to_string()),
            );
        assert!(
            error_text(CatalogProfile::parse(&open_route).unwrap_err()).contains("closed v2 route")
        );

        let mut overloaded_prefilter = v2_phase_fixture();
        overloaded_prefilter
            .root
            .get_mut("catalog_selection")
            .and_then(toml::Value::as_table_mut)
            .expect("catalog_selection")
            .insert("prefilter_count".to_string(), toml::Value::Integer(105));
        assert!(
            error_text(CatalogProfile::parse(&overloaded_prefilter).unwrap_err())
                .contains("closed broad-alpha cohort")
        );

        let mut reordered_additions = v2_phase_fixture();
        let additive_ids = reordered_additions
            .root
            .get_mut("catalog_selection")
            .and_then(toml::Value::as_table_mut)
            .and_then(|selection| selection.get_mut("additive_case_ids"))
            .and_then(toml::Value::as_array_mut)
            .expect("catalog_selection.additive_case_ids");
        additive_ids.swap(0, 1);
        assert!(
            error_text(CatalogProfile::parse(&reordered_additions).unwrap_err())
                .contains("raw-byte-sorted identity roster")
        );

        let mut missing_predecessor = v2_phase_fixture();
        missing_predecessor.root.remove("predecessor_source_view");
        assert!(
            error_text(CatalogProfile::parse(&missing_predecessor).unwrap_err())
                .contains("lacks [predecessor_source_view]")
        );

        let mut extra_predecessor_key = v2_phase_fixture();
        extra_predecessor_key
            .root
            .get_mut("predecessor_source_view")
            .and_then(toml::Value::as_table_mut)
            .expect("predecessor_source_view")
            .insert(
                "alias".to_string(),
                toml::Value::String("forbidden".to_string()),
            );
        assert!(
            error_text(CatalogProfile::parse(&extra_predecessor_key).unwrap_err())
                .contains("key set differs")
        );

        let mut reordered_predecessor_keys = v2_phase_fixture();
        reordered_predecessor_keys
            .predecessor_source_view_key_order
            .as_mut()
            .expect("predecessor source order")
            .swap(0, 1);
        assert!(
            error_text(CatalogProfile::parse(&reordered_predecessor_keys).unwrap_err())
                .contains("key order differs")
        );

        let mut crossed_payload_path = v2_phase_fixture();
        crossed_payload_path
            .root
            .get_mut("predecessor_source_view")
            .and_then(toml::Value::as_table_mut)
            .expect("predecessor_source_view")
            .insert(
                "payload_sha256".to_string(),
                toml::Value::String("0".repeat(64)),
            );
        assert!(
            error_text(CatalogProfile::parse(&crossed_payload_path).unwrap_err())
                .contains("payload hash and receipt path disagree")
        );

        let mut mutated_predecessor_sha = v2_phase_fixture();
        mutated_predecessor_sha
            .root
            .get_mut("predecessor_source_view")
            .and_then(toml::Value::as_table_mut)
            .expect("predecessor_source_view")
            .insert(
                "receipt_sha256".to_string(),
                toml::Value::String("0".repeat(64)),
            );
        assert!(
            error_text(CatalogProfile::parse(&mutated_predecessor_sha).unwrap_err())
                .contains("exact reviewed receipt identity")
        );

        let mut crossing_predecessor_path = v2_phase_fixture();
        crossing_predecessor_path
            .root
            .get_mut("predecessor_source_view")
            .and_then(toml::Value::as_table_mut)
            .expect("predecessor_source_view")
            .insert(
                "receipt_relative_path".to_string(),
                toml::Value::String("local_tests/expr_corpus/../source_view_v1.toml".to_string()),
            );
        assert!(
            error_text(CatalogProfile::parse(&crossing_predecessor_path).unwrap_err())
                .contains("not a normalized relative path")
        );

        let mut legacy_with_predecessor = legacy_phase_fixture();
        legacy_with_predecessor.root.insert(
            "predecessor_source_view".to_string(),
            v2_phase_fixture()
                .root
                .remove("predecessor_source_view")
                .expect("v2 predecessor_source_view"),
        );
        assert!(
            error_text(CatalogProfile::parse(&legacy_with_predecessor).unwrap_err())
                .contains("legacy catalog v1 contract cannot carry predecessor_source_view")
        );
    }

    #[test]
    fn data_carrier_code_manifest_binding_is_exact() {
        let expected = "a".repeat(64);
        let mut data_carrier = toml::Table::new();
        data_carrier.insert(
            "harness_code_manifest_sha256".to_string(),
            toml::Value::String(expected.clone()),
        );
        validate_data_carrier_code_manifest_binding(&data_carrier, &expected)
            .expect("cross-bind exact code manifest SHA");

        data_carrier.insert(
            "harness_code_manifest_sha256".to_string(),
            toml::Value::String("b".repeat(64)),
        );
        let error =
            validate_data_carrier_code_manifest_binding(&data_carrier, &expected).unwrap_err();
        assert!(error_text(error).contains("contracts diverge"));

        data_carrier.insert(
            "harness_code_manifest_sha256".to_string(),
            toml::Value::String("not-a-sha".to_string()),
        );
        assert!(validate_data_carrier_code_manifest_binding(&data_carrier, &expected).is_err());
    }

    #[test]
    fn expr_corpus_role_root_routing_fail_closed() {
        let (_directory, corpus_root, repository_root, policy, manifest) = routing_fixture();
        let sources = policy
            .bind(&corpus_root, &repository_root, &manifest)
            .expect("bind exact role roots");
        let corpus_bytes = b"close / lag(close, 20)\n";
        let authority_bytes = b"$field / close\n";
        let unified = CatalogSourceSpan {
            source_file: "technical.md".to_string(),
            start_byte: 0,
            end_byte: corpus_bytes.len() as u64,
            sha256: sha256_hex(corpus_bytes),
        };
        let authority = CatalogSourceSpan {
            source_file: "assets/factor_library/reference/reference.md".to_string(),
            start_byte: 0,
            end_byte: authority_bytes.len() as u64,
            sha256: sha256_hex(authority_bytes),
        };
        assert_eq!(
            sources
                .extract_span(CatalogSourceRole::Unified, &unified, "unified fixture")
                .expect("extract corpus-root unified source"),
            std::str::from_utf8(corpus_bytes).expect("UTF-8 corpus fixture")
        );
        assert_eq!(
            sources
                .extract_span(
                    CatalogSourceRole::ReferenceExpression,
                    &authority,
                    "reference fixture",
                )
                .expect("extract repository-root reference source"),
            std::str::from_utf8(authority_bytes).expect("UTF-8 authority fixture")
        );

        for alias in [
            "",
            ".",
            "../technical.md",
            "/technical.md",
            "technical\\.md",
            "technical.md/",
            "technical//md",
        ] {
            assert!(
                policy
                    .route(CatalogSourceRole::Unified, alias, "aliased unified")
                    .is_err(),
                "path alias {alias:?} must fail"
            );
        }
        assert!(
            policy
                .route(
                    CatalogSourceRole::Unified,
                    "assets/factor_library/reference/reference.md",
                    "crossed unified",
                )
                .is_err()
        );
        assert!(
            policy
                .route(
                    CatalogSourceRole::ReferenceExpression,
                    "technical.md",
                    "crossed reference",
                )
                .is_err()
        );
        assert!(
            policy
                .route(
                    CatalogSourceRole::Authority,
                    "assets/factor_library/reference/unlisted.md",
                    "unlisted authority",
                )
                .is_err()
        );
        assert!(
            policy
                .bind(&repository_root, &corpus_root, &manifest)
                .is_err()
        );

        let mut overlapping = policy.clone();
        overlapping.authority_files.insert(
            "technical.md".to_string(),
            source_identity("technical.md", corpus_bytes),
        );
        assert!(
            error_text(
                overlapping
                    .route(CatalogSourceRole::Unified, "technical.md", "overlap")
                    .unwrap_err()
            )
            .contains("both source role roots")
        );

        let mut wrong_range = unified.clone();
        wrong_range.sha256 = "0".repeat(64);
        assert!(
            error_text(
                sources
                    .extract_span(CatalogSourceRole::Unified, &wrong_range, "wrong range")
                    .unwrap_err()
            )
            .contains("range SHA")
        );
        let mut overflow_range = unified.clone();
        overflow_range.end_byte += 1;
        assert!(
            error_text(
                sources
                    .extract_span(
                        CatalogSourceRole::Unified,
                        &overflow_range,
                        "overflow range"
                    )
                    .unwrap_err()
            )
            .contains("out of bounds")
        );

        let (_directory, corpus_root, repository_root, policy, manifest) = routing_fixture();
        let mut same_length_substitution =
            fs::read(corpus_root.join("technical.md")).expect("read original corpus fixture");
        same_length_substitution[0] ^= 1;
        fs::write(
            corpus_root.join("technical.md"),
            b"wrong corpus substitution\n",
        )
        .expect("mutate corpus fixture");
        let error = error_text(
            policy
                .bind(&corpus_root, &repository_root, &manifest)
                .unwrap_err(),
        );
        // Windows rejects the larger replacement at immutable size admission,
        // before allocating or hashing its bytes.
        #[cfg(windows)]
        assert!(error.contains("23-byte admission cap"), "{error}");
        #[cfg(not(windows))]
        assert!(error.contains("whole-file bytes/LF/SHA"), "{error}");
        fs::write(corpus_root.join("technical.md"), same_length_substitution)
            .expect("substitute equal-length corpus bytes");
        let error = error_text(
            policy
                .bind(&corpus_root, &repository_root, &manifest)
                .unwrap_err(),
        );
        assert!(error.contains("whole-file bytes/LF/SHA"), "{error}");

        let (_directory, corpus_root, repository_root, mut policy, manifest) = routing_fixture();
        policy
            .corpus_files
            .get_mut("technical.md")
            .expect("corpus identity")
            .line_count += 1;
        assert!(
            error_text(
                policy
                    .bind(&corpus_root, &repository_root, &manifest)
                    .unwrap_err()
            )
            .contains("whole-file bytes/LF/SHA")
        );

        let one = source_identity("a.md", b"a\n");
        let two = source_identity("b.md", b"b\n");
        assert!(
            parse_source_identities(&source_table(1, std::slice::from_ref(&one)), "rows", 2)
                .is_err()
        );
        assert!(parse_source_identities(&source_table(2, &[one.clone(), two]), "rows", 1).is_err());
        assert!(
            parse_source_identities(&source_table(2, &[one.clone(), one.clone()]), "rows", 2,)
                .is_err()
        );
        let mut normalized_alias = one;
        normalized_alias.relative_path = "a//b.md".to_string();
        assert!(
            parse_source_identities(&source_table(1, &[normalized_alias]), "rows", 1,).is_err()
        );

        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStringExt;
            use std::os::unix::fs::symlink;

            let (directory, corpus_root, repository_root, policy, manifest) = routing_fixture();
            let root_alias = directory.path().join("corpus-alias");
            symlink(&corpus_root, &root_alias).expect("symlink corpus root");
            assert!(
                error_text(
                    policy
                        .bind(&root_alias, &repository_root, &manifest)
                        .unwrap_err()
                )
                .contains("direct directory")
            );

            let (_directory, corpus_root, repository_root, policy, manifest) = routing_fixture();
            fs::write(
                corpus_root.join(OsString::from_vec(vec![0xff])),
                b"non-UTF-8 alias\n",
            )
            .expect("write non-UTF-8 corpus entry");
            assert!(
                error_text(
                    policy
                        .bind(&corpus_root, &repository_root, &manifest)
                        .unwrap_err()
                )
                .contains("non-UTF-8 filename")
            );

            let (directory, corpus_root, repository_root, policy, manifest) = routing_fixture();
            let linked_repository = directory.path().join("linked-repository");
            fs::create_dir(&linked_repository).expect("create linked repository root");
            symlink(
                repository_root.join(".docs"),
                linked_repository.join(".docs"),
            )
            .expect("symlink authority intermediate");
            assert!(
                error_text(
                    policy
                        .bind(&corpus_root, &linked_repository, &manifest)
                        .unwrap_err()
                )
                .contains("uses a symlink")
            );

            let (directory, corpus_root, repository_root, policy, manifest) = routing_fixture();
            let source = corpus_root.join("technical.md");
            let hardlink = directory.path().join("technical-hardlink.md");
            fs::hard_link(&source, &hardlink).expect("create corpus hard link alias");
            assert!(
                error_text(
                    policy
                        .bind(&corpus_root, &repository_root, &manifest)
                        .unwrap_err()
                )
                .contains("hard-link alias")
            );

            let (_directory, corpus_root, repository_root, policy, manifest) = routing_fixture();
            let authority_path =
                repository_root.join("assets/factor_library/reference/reference.md");
            fs::remove_file(&authority_path).expect("remove direct authority fixture");
            symlink(repository_root.join("technical.md"), &authority_path)
                .expect("symlink final authority source");
            assert!(
                error_text(
                    policy
                        .bind(&corpus_root, &repository_root, &manifest)
                        .unwrap_err()
                )
                .contains("uses a symlink")
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn expr_corpus_stable_reader_rejects_intermediate_rename_symlink_rebind() {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir().expect("stable-reader tempdir");
        let root = directory.path();
        let nested = root.join("nested");
        let moved = root.join("moved");
        fs::create_dir(&nested).expect("create nested source directory");
        let bytes = b"descriptor-relative source\n";
        fs::write(nested.join("source.rs"), bytes).expect("write nested source");
        let identity = source_identity("nested/source.rs", bytes);

        let error =
            read_verified_source_file_after_open(root, &identity, "rename-race source", || {
                fs::rename(&nested, &moved).expect("rename opened source directory");
                symlink("moved", &nested)
                    .expect("replace source directory with same-target symlink");
            })
            .unwrap_err();
        assert!(
            error_text(error).contains("directory binding changed or became a symlink"),
            "the retained descriptor chain must reject a pathname rebind even when it resolves to the same final inode"
        );
    }

    #[cfg(unix)]
    #[test]
    fn expr_corpus_stable_reader_rejects_post_open_hardlink_mutation() {
        let directory = tempfile::tempdir().expect("stable-reader tempdir");
        let root = directory.path();
        let source = root.join("manifest-source.rs");
        let alias = root.join("manifest-source-alias.rs");
        let bytes = b"code-manifest source\n";
        fs::write(&source, bytes).expect("write code-manifest source");
        let identity = source_identity("manifest-source.rs", bytes);

        let error = read_verified_source_file_after_open(
            root,
            &identity,
            "code-manifest hardlink race",
            || fs::hard_link(&source, &alias).expect("add post-open hardlink alias"),
        )
        .unwrap_err();
        assert!(
            error_text(error).contains("acquired a hard-link alias while being read"),
            "the post-read descriptor nlink check must reject code/source alias mutation"
        );
    }

    #[cfg(unix)]
    #[test]
    fn expr_corpus_bound_inventory_rejects_extra_entry_root_swap() {
        let (directory, corpus_root, repository_root, policy, manifest) = routing_fixture();
        let moved_root = directory.path().join("corpus-before-swap");
        let expected_bytes = b"close / lag(close, 20)\n";

        let error = policy
            .bind_after_corpus_inventory(&corpus_root, &repository_root, &manifest, || {
                fs::rename(&corpus_root, &moved_root).expect("move inventoried corpus root");
                fs::create_dir(&corpus_root).expect("create substituted corpus root");
                fs::write(corpus_root.join("technical.md"), expected_bytes)
                    .expect("write matching substituted source");
                fs::write(corpus_root.join("uncontracted-extra.md"), b"extra\n")
                    .expect("write uncontracted substituted entry");
            })
            .unwrap_err();
        assert!(
            error_text(error).contains("directory binding changed"),
            "inventory and all reads must remain bound to one retained root identity"
        );
    }

    #[test]
    fn expr_corpus_v1_catalog_paths_fit_closed_roles() {
        let phase = legacy_phase_fixture();
        let profile = CatalogProfile::parse(&phase).expect("select legacy profile");
        let policy = CatalogSourcePolicy::from_contract(
            required_table(&phase.root, "catalog_corpus").expect("catalog_corpus"),
            required_table(&phase.root, "catalog_authority_sources")
                .expect("catalog_authority_sources"),
            profile,
        )
        .expect("parse legacy source policy");
        let catalog_path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join(profile.factor_artifact.expected_path);
        let artifacts =
            required_table(&phase.root, "catalog_artifacts").expect("catalog_artifacts table");
        let rows = catalog_rows(
            &catalog_path,
            string(
                artifacts.get(profile.factor_artifact.sha256),
                "factor catalog hash",
            )
            .expect("factor catalog hash"),
            profile.factor_rows,
            &policy,
        )
        .expect("all immutable factor rows obey the role-root policy");
        assert_eq!(rows.len(), 1_698);

        let mtm = rows
            .get("case-v1-58f60312e945fca6b31fe7fb5c65e5b66de0ca47cd5856e1e093e177c9949be4")
            .expect("MTM row");
        assert_eq!(
            policy
                .route(
                    CatalogSourceRole::Authority,
                    &mtm.authority.as_ref().expect("MTM authority").source_file,
                    "MTM authority",
                )
                .expect("route MTM authority"),
            CatalogSourceStore::Corpus
        );
        assert!(mtm.reference_expression.is_none());

        let open_0 = rows
            .get("case-v1-10b494293feae8f8bd96e5a9e34f69595a25a53e1c1d76d2a9125afc172492f6")
            .expect("open_0 row");
        assert_eq!(
            open_0
                .reference_expression
                .as_ref()
                .expect("open_0 reference template")
                .sha256,
            "25ec60e050015846dcfc57214ebbef3c5fbca0af3805a2285d50eb13b88da462"
        );
        assert_eq!(
            policy
                .route(
                    CatalogSourceRole::Authority,
                    &open_0
                        .authority
                        .as_ref()
                        .expect("open_0 authority")
                        .source_file,
                    "open_0 authority",
                )
                .expect("route open_0 authority"),
            CatalogSourceStore::Repository
        );

        let alpha101 = rows
            .get("case-v1-19f15dd4284fed3513a24a3a097eaaf7a6fcb032dd0a1de9316bcbad613b3341")
            .expect("Alpha101 row");
        assert_eq!(
            alpha101
                .authority
                .as_ref()
                .expect("Alpha101 authority")
                .source_file,
            "assets/factor_library/reference/tushare.md"
        );
        assert_eq!(
            alpha101
                .reference_expression
                .as_ref()
                .expect("Alpha101 reference")
                .source_file,
            "assets/factor_library/reference/alpha101.md"
        );

        let parity_path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join(profile.parity_artifact.expected_path);
        let cases = load_admitted_cases(
            &parity_path,
            string(
                artifacts.get(profile.parity_artifact.sha256),
                "parity catalog hash",
            )
            .expect("parity catalog hash"),
            profile,
            rows,
            profile.admitted_cases,
        )
        .expect("legacy parity cohort and admitted roster match the exact profile");
        assert_eq!(
            cases
                .iter()
                .map(|case| case.case_id.as_str())
                .collect::<Vec<_>>(),
            profile.admitted_case_ids
        );
    }

    fn base_args(root: &Path) -> Vec<OsString> {
        [
            "--manifest",
            root.join("absent-carrier.toml")
                .to_str()
                .expect("UTF-8 temp path"),
            "--contract",
            root.join("contract.toml")
                .to_str()
                .expect("UTF-8 temp path"),
            "--catalog",
            "absent-parity.tsv",
            "--generation",
            "a",
            "--output",
            root.join("must-not-exist")
                .to_str()
                .expect("UTF-8 temp path"),
            "--python-reproduction-intent",
            root.join("python_reproduction_intent_v1.toml")
                .to_str()
                .expect("UTF-8 temp path"),
            "--python-reproduction-receipt",
            root.join("python_reproduction_v1.toml")
                .to_str()
                .expect("UTF-8 temp path"),
            "--run-lock",
            root.join(SHARED_RUN_LOCK_BASENAME)
                .to_str()
                .expect("UTF-8 temp path"),
        ]
        .into_iter()
        .map(OsString::from)
        .collect()
    }

    fn exact_r11_a_args(root: &Path) -> Vec<OsString> {
        [
            ("--manifest", root.join("carrier_run_v1.toml")),
            ("--contract", root.join("contract.toml")),
            ("--catalog", root.join("parity_cases_v1.tsv")),
            ("--generation", PathBuf::from("a")),
            ("--output", root.join("rust-a")),
        ]
        .into_iter()
        .flat_map(|(flag, value)| [OsString::from(flag), value.into_os_string()])
        .collect()
    }

    fn exact_r11_b_args(root: &Path) -> Vec<OsString> {
        let mut args = exact_r11_a_args(root);
        let generation = args
            .iter()
            .position(|value| value == "--generation")
            .expect("generation flag");
        args[generation + 1] = OsString::from("b");
        let output = args
            .iter()
            .position(|value| value == "--output")
            .expect("output flag");
        args[output + 1] = root.join("rust-b").into_os_string();
        for (flag, path) in [
            ("--reproduce", root.join("rust-a/rust_run_v1.toml")),
            (
                "--reproduction-intent",
                root.join("rust_reproduction_intent_v1.toml"),
            ),
            (
                "--reproduction-receipt",
                root.join("rust_reproduction_v1.toml"),
            ),
        ] {
            args.push(OsString::from(flag));
            args.push(path.into_os_string());
        }
        args.push(OsString::from("--delete-second-generation"));
        args
    }

    fn ready_public_lock_args(root: &Path) -> Vec<OsString> {
        let manifest = root.join("carrier_run_v1.toml");
        fs::write(&manifest, "schema_version = 1\n").expect("write carrier sentinel");
        let contract = root.join("contract.toml");
        fs::write(
            &contract,
            concat!(
                "[catalog_selection]\n",
                "phase1_lowering_state = \"parity_review_frozen\"\n",
                "\n",
                "[python_harness]\n",
                "tool_identity = \"expr-corpus-harness-v1\"\n",
            ),
        )
        .expect("write ready phase contract");
        [
            ("--manifest", manifest),
            ("--contract", contract),
            ("--catalog", root.join("absent-parity.tsv")),
            ("--generation", PathBuf::from("a")),
            ("--output", root.join("rust-a")),
            (
                "--python-reproduction-intent",
                root.join("python_reproduction_intent_v1.toml"),
            ),
            (
                "--python-reproduction-receipt",
                root.join("python_reproduction_v1.toml"),
            ),
            ("--run-lock", root.join(SHARED_RUN_LOCK_BASENAME)),
        ]
        .into_iter()
        .flat_map(|(flag, value)| [OsString::from(flag), value.into_os_string()])
        .collect()
    }

    fn ready_public_b_recovery_args(root: &Path) -> Vec<OsString> {
        let mut args = ready_public_lock_args(root);
        let generation = args
            .iter()
            .position(|value| value == "--generation")
            .expect("generation flag");
        args[generation + 1] = OsString::from("b");
        let output = args
            .iter()
            .position(|value| value == "--output")
            .expect("output flag");
        args[output + 1] = root.join("rust-b").into_os_string();
        for (flag, path) in [
            ("--reproduce", root.join("rust-a/rust_run_v1.toml")),
            (
                "--reproduction-intent",
                root.join("rust_reproduction_intent_v1.toml"),
            ),
            (
                "--reproduction-receipt",
                root.join("rust_reproduction_v1.toml"),
            ),
        ] {
            args.push(OsString::from(flag));
            args.push(path.into_os_string());
        }
        args.push(OsString::from("--delete-second-generation"));
        args
    }

    fn harness_contract(root: &Path, local_artifact_budget_bytes: u64) -> RustHarnessContract {
        RustHarnessContract {
            profile: MTM_ONLY_V1_PROFILE,
            contract_sha256: "0".repeat(64),
            corpus_sha256: "a".repeat(64),
            repository_root: root.to_path_buf(),
            source_policy: CatalogSourcePolicy {
                corpus_files: HashMap::new(),
                authority_files: HashMap::new(),
            },
            factor_catalog_path: root.join("factor.tsv"),
            factor_catalog_sha256: "b".repeat(64),
            factor_catalog_rows: 0,
            parity_catalog_path: root.join("parity.tsv"),
            parity_sha256: "2".repeat(64),
            parity_review_path: root.join("parity_review_v1.toml"),
            code_manifest_sha256: "1".repeat(64),
            harness_author: "test-author".to_string(),
            harness_author_provenance: "test-provenance".to_string(),
            dataset_key: "test-data".to_string(),
            expected_date_count: 1,
            expected_symbol_count: 4,
            expected_dense_row_count: 4,
            tool_identity: "expr-corpus-harness-v1".to_string(),
            parquet_row_group_rows: 4,
            parquet_compression: "zstd".to_string(),
            parquet_compression_level: 3,
            parquet_use_dictionary: false,
            parquet_write_statistics: false,
            parquet_version: "2.6".to_string(),
            parquet_data_page_version: "2.0".to_string(),
            cell_batch_rows: 4,
            writer_buffer_bytes: 1024,
            reader_buffer_bytes: 1024,
            physical_format_allowance_bytes: 1024,
            budgets: HarnessBudgets {
                resident_memory_budget_bytes: 1024,
                local_artifact_budget_bytes,
                free_space_reserve_bytes: 0,
                max_admitted_cases: 1,
                max_dense_rows_per_case: 4,
                max_result_cells_per_implementation: 4,
            },
            requirements: expected_carrier_requirements(MTM_ONLY_V1_PROFILE),
        }
    }

    fn rust_a_python_completion_fixture() -> (LoadedRustRun, PythonCompletion) {
        let artifact = ArtifactRecord {
            name: "rust_factor_metadata".to_string(),
            relative_path: "rust_factor_metadata.parquet".to_string(),
            byte_length: 1,
            sha256: "7".repeat(64),
            logical_sha256: "8".repeat(64),
            row_count: 0,
        };
        let generation_a = LoadedRustRun {
            path: PathBuf::from("rust-a/rust_run_v1.toml"),
            sha256: "5".repeat(64),
            manifest: RustRunManifest {
                schema_version: 1,
                implementation: "rust".to_string(),
                generation: "a".to_string(),
                tool_identity: "expr-corpus-harness-v1".to_string(),
                contract_sha256: "0".repeat(64),
                carrier_manifest_sha256: "4".repeat(64),
                catalog_sha256: "2".repeat(64),
                parity_review_sha256: "3".repeat(64),
                code_manifest_sha256: "1".repeat(64),
                symbol_authority_sha256: "6".repeat(64),
                panel_version_sha256: "9".repeat(64),
                factor_count: 0,
                dense_rows_per_factor: 0,
                total_cells: 0,
                factor_contracts: Vec::new(),
                metadata: artifact,
                partitions: Vec::new(),
            },
        };
        let completion = PythonCompletion {
            carrier_manifest_sha256: "4".repeat(64),
            parity_review_sha256: "3".repeat(64),
            factor_count: 0,
            dense_rows_per_factor: 0,
            total_cells: 0,
        };
        (generation_a, completion)
    }

    fn write_python_completion_fixture(root: &Path) -> (PathBuf, PathBuf, PathBuf, PathBuf) {
        let a_root = root.join("python-a");
        let b_root = root.join("python-b");
        fs::create_dir(&a_root).expect("create Python A root");
        fs::create_dir(&b_root).expect("create Python B root");
        let metadata_bytes = b"metadata";
        let cell_bytes = b"cells";
        fs::create_dir(a_root.join("cells")).expect("create Python A cell root");
        fs::create_dir(b_root.join("cells")).expect("create Python B cell root");
        for generation_root in [&a_root, &b_root] {
            fs::write(
                generation_root.join("python_factor_metadata.parquet"),
                metadata_bytes,
            )
            .expect("write Python metadata sentinel");
            fs::write(generation_root.join("cells/000000.parquet"), cell_bytes)
                .expect("write Python cell sentinel");
        }
        let metadata_sha = sha256_hex(metadata_bytes);
        let cell_sha = sha256_hex(cell_bytes);
        let metadata_artifact = ArtifactRecord {
            name: "python_factor_metadata".to_string(),
            relative_path: "python_factor_metadata.parquet".to_string(),
            byte_length: metadata_bytes.len() as u64,
            sha256: metadata_sha.clone(),
            logical_sha256: "7".repeat(64),
            row_count: 1,
        };
        let cell_artifact = ArtifactRecord {
            name: "cells/000000".to_string(),
            relative_path: "cells/000000.parquet".to_string(),
            byte_length: cell_bytes.len() as u64,
            sha256: cell_sha.clone(),
            logical_sha256: "8".repeat(64),
            row_count: 2,
        };
        let python_manifest = |generation: &str| PythonRunManifest {
            schema_version: 1,
            implementation: "python".to_string(),
            generation: generation.to_string(),
            tool_identity: "expr-corpus-harness-v1".to_string(),
            contract_sha256: "0".repeat(64),
            carrier_manifest_sha256: "4".repeat(64),
            catalog_sha256: "2".repeat(64),
            parity_review_sha256: "3".repeat(64),
            code_manifest_sha256: "1".repeat(64),
            symbol_authority_sha256: "6".repeat(64),
            panel_version_sha256: "9".repeat(64),
            factor_count: 1,
            dense_rows_per_factor: 2,
            total_cells: 2,
            metadata: metadata_artifact.clone(),
            partitions: vec![cell_artifact.clone()],
        };
        let a_manifest_path = a_root.join("python_run_v1.toml");
        let b_manifest_path = b_root.join("python_run_v1.toml");
        fs::write(
            &a_manifest_path,
            canonical_toml(&python_manifest("a"), "Python A fixture manifest")
                .expect("serialize Python A fixture manifest"),
        )
        .expect("write Python A fixture manifest");
        fs::write(
            &b_manifest_path,
            canonical_toml(&python_manifest("b"), "Python B fixture manifest")
                .expect("serialize Python B fixture manifest"),
        )
        .expect("write Python B fixture manifest");
        let (a_manifest_length, a_manifest_sha) =
            hash_file(&a_manifest_path).expect("hash Python A fixture manifest");
        let (b_manifest_length, b_manifest_sha) =
            hash_file(&b_manifest_path).expect("hash Python B fixture manifest");
        assert_eq!(a_manifest_length, b_manifest_length);
        let metadata_product = ReproductionProduct {
            name: "python_factor_metadata".to_string(),
            factor_ordinal: -1,
            a_relative_path: "python_factor_metadata.parquet".to_string(),
            a_byte_length: metadata_bytes.len() as u64,
            a_sha256: metadata_sha.clone(),
            a_logical_sha256: "7".repeat(64),
            a_row_count: 1,
            b_relative_path: "python_factor_metadata.parquet".to_string(),
            b_byte_length: metadata_bytes.len() as u64,
            b_sha256: metadata_sha.clone(),
            b_logical_sha256: "7".repeat(64),
            b_row_count: 1,
            equal_bytes: true,
            equal_logical: true,
            equal_rows: true,
        };
        let cell_product = ReproductionProduct {
            name: "cells/000000".to_string(),
            factor_ordinal: 0,
            a_relative_path: "cells/000000.parquet".to_string(),
            a_byte_length: cell_bytes.len() as u64,
            a_sha256: cell_sha.clone(),
            a_logical_sha256: "8".repeat(64),
            a_row_count: 2,
            b_relative_path: "cells/000000.parquet".to_string(),
            b_byte_length: cell_bytes.len() as u64,
            b_sha256: cell_sha.clone(),
            b_logical_sha256: "8".repeat(64),
            b_row_count: 2,
            equal_bytes: true,
            equal_logical: true,
            equal_rows: true,
        };
        let intent = ReproductionIntent {
            schema_version: 1,
            implementation: "python".to_string(),
            tool_identity: "expr-corpus-harness-v1".to_string(),
            contract_sha256: "0".repeat(64),
            carrier_manifest_sha256: "4".repeat(64),
            catalog_sha256: "2".repeat(64),
            parity_review_sha256: "3".repeat(64),
            code_manifest_sha256: "1".repeat(64),
            generation_a_manifest_sha256: a_manifest_sha,
            generation_b_manifest_sha256: b_manifest_sha.clone(),
            equal_product_count: 2,
            equal_cell_count: 2,
            all_equal: true,
            generation_b_root_name: "python-b".to_string(),
            products: vec![metadata_product, cell_product],
            delete_targets: vec![
                DeleteTarget {
                    relative_path: "python_factor_metadata.parquet".to_string(),
                    byte_length: metadata_bytes.len() as u64,
                    sha256: metadata_sha,
                },
                DeleteTarget {
                    relative_path: "cells/000000.parquet".to_string(),
                    byte_length: cell_bytes.len() as u64,
                    sha256: cell_sha,
                },
                DeleteTarget {
                    relative_path: "python_run_v1.toml".to_string(),
                    byte_length: b_manifest_length,
                    sha256: b_manifest_sha,
                },
            ],
        };
        let intent_path = root.join("python_reproduction_intent_v1.toml");
        fs::write(
            &intent_path,
            canonical_toml(&intent, "Python fixture intent").expect("serialize fixture intent"),
        )
        .expect("write Python fixture intent");
        let (_, intent_sha256) = hash_file(&intent_path).expect("hash fixture intent");
        let final_record = final_from_intent(&intent, intent_sha256);
        let final_path = root.join("python_reproduction_v1.toml");
        fs::write(
            &final_path,
            canonical_toml(&final_record, "Python fixture final").expect("serialize fixture final"),
        )
        .expect("write Python fixture final");
        (intent_path, final_path, a_root, b_root)
    }

    #[test]
    fn pending_phase_fails_before_carrier_catalog_or_output() {
        let directory = tempfile::tempdir().expect("tempdir");
        let contract = directory.path().join("contract.toml");
        fs::write(
            &contract,
            "[catalog_selection]\nphase1_lowering_state = \"pre_numerical_review_pending\"\n",
        )
        .expect("write contract");
        let error = run_expr_corpus_diagnostic(base_args(directory.path())).unwrap_err();
        assert!(
            error_text(error).contains("must freeze authority lowerings before numerical work")
        );
        assert!(!directory.path().join("must-not-exist").exists());
        assert!(!directory.path().join(SHARED_RUN_LOCK_BASENAME).exists());
    }

    #[test]
    fn unknown_phase_fails_closed() {
        let directory = tempfile::tempdir().expect("tempdir");
        fs::write(
            directory.path().join("contract.toml"),
            "[catalog_selection]\nphase1_lowering_state = \"review_maybe\"\n",
        )
        .expect("write contract");
        let error = run_expr_corpus_diagnostic(base_args(directory.path())).unwrap_err();
        assert!(error_text(error).contains("unknown phase1_lowering_state"));
    }

    #[test]
    fn generation_argument_sets_are_closed() {
        let directory = tempfile::tempdir().expect("tempdir");
        let mut a = base_args(directory.path());
        a.push(OsString::from("--delete-second-generation"));
        assert!(error_text(Cli::parse(a).unwrap_err()).contains("generation A forbids"));

        let mut b = base_args(directory.path());
        let generation = b
            .iter()
            .position(|value| value == "a")
            .expect("generation value");
        b[generation] = OsString::from("b");
        assert!(error_text(Cli::parse(b).unwrap_err()).contains("generation B requires"));
    }

    #[test]
    fn exact_r11_commands_derive_canonical_aliases_and_reach_the_phase_gate() {
        let directory = tempfile::tempdir().expect("tempdir");
        let root = directory.path();
        for args in [exact_r11_a_args(root), exact_r11_b_args(root)] {
            let parsed = Cli::parse(args.clone()).expect("parse exact R11 Rust command");
            assert_eq!(
                parsed.run_lock,
                root.join(SHARED_RUN_LOCK_BASENAME),
                "run lock must derive from the carrier manifest"
            );
            assert_eq!(
                parsed.python_reproduction_intent,
                root.join("python_reproduction_intent_v1.toml")
            );
            assert_eq!(
                parsed.python_reproduction_receipt,
                root.join("python_reproduction_v1.toml")
            );
            fs::write(
                root.join("contract.toml"),
                "[catalog_selection]\nphase1_lowering_state = \"pre_numerical_review_pending\"\n",
            )
            .expect("write pending phase contract");
            let error = run_expr_corpus_diagnostic(args).unwrap_err();
            assert!(
                error_text(error).contains("must freeze authority lowerings before numerical work")
            );
        }
    }

    #[test]
    fn optional_canonical_aliases_accept_only_the_manifest_derived_paths() {
        let directory = tempfile::tempdir().expect("tempdir");
        let root = directory.path();
        let aliases = [
            ("--run-lock", root.join(SHARED_RUN_LOCK_BASENAME)),
            (
                "--python-reproduction-intent",
                root.join("python_reproduction_intent_v1.toml"),
            ),
            (
                "--python-reproduction-receipt",
                root.join("python_reproduction_v1.toml"),
            ),
        ];
        let mut explicit = exact_r11_a_args(root);
        for (flag, path) in &aliases {
            explicit.push(OsString::from(flag));
            explicit.push(path.as_os_str().to_os_string());
        }
        Cli::parse(explicit).expect("accept exact explicit canonical aliases");

        for (flag, _) in aliases {
            let mut alternate = exact_r11_a_args(root);
            alternate.push(OsString::from(flag));
            alternate.push(root.join(format!("alternate-{flag}")).into_os_string());
            let error = run_expr_corpus_diagnostic(alternate).unwrap_err();
            assert!(error_text(error).contains("must equal the carrier-manifest sibling"));
        }

        let mut duplicate = exact_r11_a_args(root);
        for _ in 0..2 {
            duplicate.push(OsString::from("--run-lock"));
            duplicate.push(root.join(SHARED_RUN_LOCK_BASENAME).into_os_string());
        }
        let error = Cli::parse(duplicate).unwrap_err();
        assert!(error_text(error).contains("duplicate argument --run-lock"));
    }

    #[test]
    fn strict_tsv_hashes_the_encoded_line() {
        let directory = tempfile::tempdir().expect("tempdir");
        let path = directory.path().join("rows.tsv");
        fs::write(&path, "a\tb\nvalue%2509\tx\n").expect("write TSV");
        let bytes = fs::read(&path).expect("read TSV once");
        let rows = parse_tsv(&bytes, &["a", "b"], "fixture").expect("strict TSV");
        assert_eq!(rows[0].values["a"], "value%09");
        assert_eq!(rows[0].row_sha256, sha256_hex(b"value%2509\tx\n"));
    }

    #[test]
    fn strict_tsv_rejects_noncanonical_escape() {
        let directory = tempfile::tempdir().expect("tempdir");
        let path = directory.path().join("rows.tsv");
        fs::write(&path, "a\n%0a\n").expect("write TSV");
        let bytes = fs::read(&path).expect("read TSV once");
        let error = parse_tsv(&bytes, &["a"], "fixture").unwrap_err();
        assert!(error_text(error).contains("forbidden percent escape"));
    }

    #[test]
    fn generated_toml_source_order_is_recomputed_from_the_wire() {
        let directory = tempfile::tempdir().expect("tempdir");
        let path = directory.path().join("artifact.toml");
        fs::write(
            &path,
            concat!(
                "relative_path = \"cells/000000.parquet\"\n",
                "name = \"cells/000000\"\n",
                "byte_length = 1\n",
                "sha256 = \"0000000000000000000000000000000000000000000000000000000000000000\"\n",
                "logical_sha256 = \"1111111111111111111111111111111111111111111111111111111111111111\"\n",
                "row_count = 1\n",
            ),
        )
        .expect("write reordered TOML");
        let error = load_canonical_toml::<ArtifactRecord>(&path, "artifact").unwrap_err();
        assert!(error_text(error).contains("canonical source order"));
    }

    #[test]
    fn rust_run_section_order_is_a_serializer_anchor() {
        #[derive(serde::Serialize)]
        struct Row {
            value: u64,
        }
        #[derive(serde::Serialize)]
        struct Wire {
            schema_version: u64,
            factor_contracts: Vec<Row>,
            metadata: Row,
            partitions: Vec<Row>,
        }
        let bytes = canonical_toml(
            &Wire {
                schema_version: 1,
                factor_contracts: vec![Row { value: 2 }],
                metadata: Row { value: 3 },
                partitions: vec![Row { value: 4 }],
            },
            "serializer order sentinel",
        )
        .expect("serialize sentinel");
        let text = std::str::from_utf8(&bytes).expect("UTF-8 sentinel");
        let contracts = text.find("[[factor_contracts]]").expect("contracts");
        let metadata = text.find("[metadata]").expect("metadata");
        let partitions = text.find("[[partitions]]").expect("partitions");
        assert!(contracts < metadata && metadata < partitions);
    }

    #[test]
    fn checked_budget_arithmetic_rejects_overflow() {
        let error = checked_add(u64::MAX, 1, "sentinel").unwrap_err();
        assert!(error_text(error).contains("sentinel addition overflow"));
    }

    #[test]
    fn broad_alpha_fixed_envelope_names_exact_production_planes() {
        assert_eq!(std::mem::size_of::<f64>(), 8);
        assert_eq!(std::mem::size_of::<Option<MissingReason>>(), 1);
        assert_eq!(std::mem::size_of::<TradingDate>(), 8);
        assert_eq!(std::mem::size_of::<InstrumentId>(), 8);
        let breakdown = v2_fixed_envelope_breakdown(9_025_088, 1_699, 5_312)
            .expect("derive broad-alpha fixed envelope");
        assert_eq!(breakdown.rust_stream_value_f64_bytes, 72_200_704);
        assert_eq!(breakdown.rust_stream_missing_bytes, 9_025_088);
        assert_eq!(breakdown.rust_comparison_clone_f64_bytes, 72_200_704);
        assert_eq!(breakdown.rust_comparison_clone_missing_bytes, 9_025_088);
        assert_eq!(breakdown.rust_compact_bits_bytes, 72_200_704);
        assert_eq!(breakdown.rust_compact_missing_bytes, 9_025_088);
        assert_eq!(breakdown.rust_date_axis_bytes, 54_368);
        assert_eq!(breakdown.rust_instrument_axis_bytes, 169_984);
        assert_eq!(breakdown.scalar_streaming_state, 256);
        assert_eq!(breakdown.rust_required_bytes, 243_901_984);
        assert_eq!(breakdown.python_final_value_bytes, 72_200_704);
        assert_eq!(breakdown.python_final_missing_bytes, 9_025_088);
        assert_eq!(breakdown.python_result_bits_bytes, 72_200_704);
        assert_eq!(breakdown.python_non_f64_numeric_scratch, 72_200_704);
        assert_eq!(breakdown.python_required_bytes, 225_627_200);
        assert_eq!(breakdown.required_bytes, 243_901_984);
        assert_eq!(breakdown.envelope_bytes, 4_294_967_296);
        assert_eq!(breakdown.margin_bytes, 4_051_065_312);
        assert_eq!(
            rust_comparison_liveness(),
            RustComparisonLiveness {
                factor_value_planes: 2,
                compact_planes: 1,
            }
        );
    }

    #[test]
    fn broad_alpha_artifact_arithmetic_and_transition_reservations_are_exact() {
        let arithmetic =
            artifact_resource_arithmetic(9, 105, 9_025_088, 4_294_967_296, 42_949_672_960)
                .expect("derive 9/105 artifact arithmetic");
        assert_eq!(arithmetic.exact_cells, 81_225_792);
        assert_eq!(arithmetic.ceiling_cells, 947_634_240);
        assert_eq!(arithmetic.carrier_payload_bytes, 1_389_863_552);
        assert_eq!(arithmetic.exact_compact_bytes, 731_032_128);
        assert_eq!(arithmetic.exact_reproduction_base_bytes, 3_582_959_936);
        assert_eq!(arithmetic.exact_reproduction_peak_bytes, 7_877_927_232);
        assert_eq!(arithmetic.exact_differential_base_bytes, 2_933_153_600);
        assert_eq!(arithmetic.exact_differential_peak_bytes, 7_228_120_896);
        assert_eq!(arithmetic.ceiling_compact_bytes, 8_528_708_160);
        assert_eq!(arithmetic.ceiling_reproduction_base_bytes, 26_975_988_032);
        assert_eq!(arithmetic.ceiling_reproduction_peak_bytes, 31_270_955_328);
        assert_eq!(arithmetic.ceiling_differential_base_bytes, 19_394_914_112);
        assert_eq!(arithmetic.ceiling_differential_peak_bytes, 23_689_881_408);
        assert_eq!(
            arithmetic.ceiling_reproduction_budget_margin_bytes,
            11_678_717_632
        );
        assert_eq!(
            artifact_resource_arithmetic(9, 105, 9_025_088, 4_294_967_296, 31_270_955_328,)
                .expect("ceiling exactly at budget")
                .ceiling_reproduction_budget_margin_bytes,
            0
        );
        assert!(
            artifact_resource_arithmetic(9, 105, 9_025_088, 4_294_967_296, 31_270_955_327,)
                .is_err()
        );

        let exact_start = artifact_reservation_projection(
            arithmetic.carrier_payload_bytes,
            0,
            checked_mul(3, arithmetic.exact_compact_bytes, "three results")
                .expect("result reservation"),
            0,
            arithmetic.exact_reproduction_base_bytes,
            4_294_967_296,
            arithmetic.exact_reproduction_peak_bytes,
        )
        .expect("exact transition at cap");
        assert_eq!(exact_start.live_bytes, arithmetic.carrier_payload_bytes);
        assert_eq!(
            exact_start.realized_logical_bytes,
            arithmetic.carrier_payload_bytes
        );
        assert_eq!(
            exact_start.remaining_logical_bytes,
            3 * arithmetic.exact_compact_bytes
        );
        assert_eq!(exact_start.materialized_overhead_bytes, 0);
        assert_eq!(exact_start.prospective_unregistered_bytes, 0);
        assert_eq!(exact_start.residual_physical_allowance_bytes, 4_294_967_296);
        assert_eq!(
            exact_start.projected_peak_bytes,
            arithmetic.exact_reproduction_peak_bytes
        );
        assert_eq!(
            exact_start.required_free_bytes,
            3 * arithmetic.exact_compact_bytes + 4_294_967_296
        );

        let shared_overhead_cap = artifact_reservation_projection(
            arithmetic.carrier_payload_bytes + 4_294_967_296,
            0,
            3 * arithmetic.exact_compact_bytes,
            0,
            arithmetic.exact_reproduction_base_bytes,
            4_294_967_296,
            arithmetic.exact_reproduction_peak_bytes,
        )
        .expect("one shared physical allowance at cap");
        assert_eq!(
            shared_overhead_cap.materialized_overhead_bytes,
            4_294_967_296
        );
        assert_eq!(shared_overhead_cap.residual_physical_allowance_bytes, 0);
        assert_eq!(
            shared_overhead_cap.projected_peak_bytes,
            arithmetic.exact_reproduction_peak_bytes
        );
        assert!(
            artifact_reservation_projection(
                arithmetic.carrier_payload_bytes + 4_294_967_297,
                0,
                3 * arithmetic.exact_compact_bytes,
                0,
                arithmetic.exact_reproduction_base_bytes,
                4_294_967_296,
                arithmetic.exact_reproduction_peak_bytes,
            )
            .is_err()
        );

        // Four B partitions already exist after a crash. Their actual logical
        // bytes move from the residual reservation into the live graph; the
        // aggregate physical allowance is still charged exactly once.
        let partition =
            checked_mul(9_025_088, 9, "one compact partition").expect("partition bytes");
        let completed_b = 4 * partition;
        let realized =
            arithmetic.carrier_payload_bytes + (2 * arithmetic.exact_compact_bytes) + completed_b;
        let residual = arithmetic.exact_compact_bytes - completed_b;
        let crash_stage = artifact_reservation_projection(
            realized + 4_294_967_296,
            0,
            residual,
            0,
            arithmetic.exact_reproduction_base_bytes,
            4_294_967_296,
            arithmetic.exact_reproduction_peak_bytes,
        )
        .expect("crash-stage reservation closes");
        assert_eq!(crash_stage.realized_logical_bytes, realized);
        assert_eq!(crash_stage.remaining_logical_bytes, residual);
        assert_eq!(crash_stage.materialized_overhead_bytes, 4_294_967_296);
        assert_eq!(crash_stage.residual_physical_allowance_bytes, 0);
        assert_eq!(
            crash_stage.projected_peak_bytes,
            arithmetic.exact_reproduction_peak_bytes
        );
        assert!(
            artifact_reservation_projection(
                realized + 4_294_967_297,
                0,
                residual,
                0,
                arithmetic.exact_reproduction_base_bytes,
                4_294_967_296,
                arithmetic.exact_reproduction_peak_bytes,
            )
            .is_err(),
            "one byte of distributed overhead beyond the physical allowance must fail",
        );

        let released_after_delete = artifact_reservation_projection(
            arithmetic.exact_reproduction_base_bytes - partition,
            0,
            0,
            partition,
            arithmetic.exact_reproduction_base_bytes,
            4_294_967_296,
            arithmetic.exact_reproduction_peak_bytes,
        )
        .expect("released deleted result leaves no residual reservation");
        assert_eq!(
            released_after_delete.realized_logical_bytes,
            arithmetic.exact_reproduction_base_bytes - partition
        );
        assert_eq!(released_after_delete.released_logical_bytes, partition);
        assert_eq!(released_after_delete.remaining_logical_bytes, 0);
        assert_eq!(
            released_after_delete.projected_peak_bytes,
            arithmetic.exact_reproduction_peak_bytes - partition
        );
    }

    #[test]
    fn broad_alpha_checked_trees_derive_all_seven_component_maxima() {
        let operators = OperatorRegistry::platform();
        let sources = [
            ("ts_delta(close, 20)", &["close"][..], 3),
            ("(high - low) / open", &["high", "low", "open"][..], 5),
            ("(close - open) / open", &["close", "open"][..], 5),
            (
                "(((close * 2.0) - high) - low) / open",
                &["close", "high", "low", "open"][..],
                9,
            ),
            ("open / close", &["close", "open"][..], 3),
            ("high / close", &["close", "high"][..], 3),
            ("low / close", &["close", "low"][..], 3),
            ("vwap / close", &["close", "vwap"][..], 3),
            (
                "(close - open) / ((high - low) + 0.001)",
                &["close", "high", "low", "open"][..],
                9,
            ),
        ];
        let mut maxima = BTreeMap::<String, u64>::new();
        for (source, expected_fields, expected_nodes) in sources {
            let checked = parse_checked_expression(source, &operators)
                .unwrap_or_else(|error| panic!("parse {source}: {error:?}"));
            let fields = canonical_checked_carrier_fields(&checked, Frequency::D1, source)
                .expect("derive checked fields");
            assert_eq!(
                fields.iter().map(String::as_str).collect::<Vec<_>>(),
                expected_fields
            );
            assert_eq!(checked.structural().unique_nodes() as u64, expected_nodes);
            maxima
                .entry(field_set_sha256(&fields))
                .and_modify(|maximum| *maximum = (*maximum).max(expected_nodes))
                .or_insert(expected_nodes);
        }
        let expected = expected_carrier_requirements(BROAD_ALPHA_BATCH_1_V2_PROFILE);
        assert_eq!(maxima.len(), 7);
        assert_eq!(expected.len(), 7);
        for (requirement_id, row) in expected {
            assert_eq!(
                maxima.get(&requirement_id),
                rust_checked_f64_floor(&row.fields).as_ref()
            );
        }
    }

    #[test]
    fn carrier_requirement_profiles_reject_every_component_mutation() {
        let directory = tempfile::tempdir().expect("tempdir");
        let mut contract = harness_contract(directory.path(), u64::MAX);
        contract.profile = BROAD_ALPHA_BATCH_1_V2_PROFILE;
        contract.expected_date_count = 1_699;
        contract.expected_symbol_count = 5_312;
        contract.expected_dense_row_count = 9_025_088;
        contract.requirements = expected_carrier_requirements(contract.profile);
        validate_declared_carrier_requirements(&contract).expect("exact v2 requirements");
        assert_eq!(contract.requirements.len(), 7);

        let first = contract
            .requirements
            .keys()
            .next()
            .expect("v2 requirement")
            .clone();
        for (component, delta) in [
            ("f64", -1i64),
            ("f64", 1),
            ("u8", -1),
            ("u8", 1),
            ("fixed", -1),
            ("fixed", 1),
        ] {
            let mut mutated = contract.clone();
            let row = mutated
                .requirements
                .get_mut(&first)
                .expect("mutable v2 row");
            let target = match component {
                "f64" => &mut row.temporary_f64_arrays,
                "u8" => &mut row.temporary_u8_arrays,
                "fixed" => &mut row.fixed_bytes,
                _ => unreachable!(),
            };
            *target = if delta < 0 {
                target
                    .checked_sub(delta.unsigned_abs())
                    .expect("positive row")
            } else {
                target.checked_add(delta as u64).expect("bounded row")
            };
            assert!(validate_declared_carrier_requirements(&mutated).is_err());
        }
        let mut wrong_fields = contract.clone();
        wrong_fields
            .requirements
            .get_mut(&first)
            .expect("mutable v2 row")
            .fields = vec!["forged".to_string()];
        assert!(validate_declared_carrier_requirements(&wrong_fields).is_err());
        let mut missing_row = contract.clone();
        missing_row.requirements.remove(&first);
        assert!(validate_declared_carrier_requirements(&missing_row).is_err());

        let legacy = expected_carrier_requirements(MTM_ONLY_V1_PROFILE);
        assert_eq!(legacy.len(), 1);
        let row = legacy.values().next().expect("legacy requirement");
        assert_eq!(row.fields, ["close"]);
        assert_eq!((row.temporary_f64_arrays, row.temporary_u8_arrays), (4, 5));
        assert_eq!(row.fixed_bytes, LEGACY_V1_FIXED_BYTES);
        assert_eq!(
            row.requirement_id,
            "6d0630bc4e0798101695dd266bc84e7aced04fa16e434669af9a85a9f86b51c6"
        );
    }

    #[test]
    fn exact_mtm_source_hashes_the_unprefixed_d1_carrier_field_set() {
        const MTM_SOURCE: &str = "  ts_delta(close, 20)";
        const MTM_SOURCE_SHA256: &str =
            "8f4511300a41fd25b4e00577c502262cd5523a4001200ac3045147519b69de45";
        const CLOSE_FIELD_SET_SHA256: &str =
            "6d0630bc4e0798101695dd266bc84e7aced04fa16e434669af9a85a9f86b51c6";
        let operators = OperatorRegistry::platform();
        assert_eq!(sha256_hex(MTM_SOURCE.as_bytes()), MTM_SOURCE_SHA256);
        let checked =
            parse_checked_expression(MTM_SOURCE, &operators).expect("parse exact MTM source span");
        assert_eq!(checked.root_frequency(), Frequency::D1);
        assert_eq!(
            checked
                .referenced_fields()
                .iter()
                .map(|field| field.as_str())
                .collect::<Vec<_>>(),
            vec!["1d:close"]
        );
        let fields = canonical_checked_carrier_fields(&checked, Frequency::D1, "MTM")
            .expect("normalize MTM carrier fields");
        assert_eq!(fields, vec!["close"]);
        assert_eq!(field_set_sha256(&fields), CLOSE_FIELD_SET_SHA256);
        validate_checked_carrier_field_closure(
            &checked,
            Frequency::D1,
            1,
            CLOSE_FIELD_SET_SHA256,
            "MTM",
        )
        .expect("validate exact MTM field closure");

        let mixed_fields = parse_checked_expression("ts_delta(close + open, 20)", &operators)
            .expect("parse mixed-field sentinel");
        let error = validate_checked_carrier_field_closure(
            &mixed_fields,
            Frequency::D1,
            1,
            CLOSE_FIELD_SET_SHA256,
            "mixed MTM sentinel",
        )
        .unwrap_err();
        assert!(error_text(error).contains("field closure differs"));

        let wrong_frequency = parse_checked_expression("ts_delta(5m:close, 20)", &operators)
            .expect("parse wrong-frequency sentinel");
        let error = validate_checked_carrier_field_closure(
            &wrong_frequency,
            Frequency::D1,
            1,
            CLOSE_FIELD_SET_SHA256,
            "wrong-frequency MTM sentinel",
        )
        .unwrap_err();
        assert!(error_text(error).contains("has frequency M5, expected D1"));
    }

    #[cfg(unix)]
    #[test]
    fn artifact_validation_rejects_a_symlinked_parent_escape() {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir().expect("tempdir");
        let root = directory.path().join("run-root");
        let outside = directory.path().join("outside");
        fs::create_dir(&root).expect("create run root");
        fs::create_dir(&outside).expect("create outside root");
        let bytes = b"escaped artifact";
        fs::write(outside.join("000000.parquet"), bytes).expect("write escaped artifact");
        symlink(&outside, root.join("cells")).expect("link artifact parent outside run root");
        let artifact = ArtifactRecord {
            name: "cells/000000".to_string(),
            relative_path: "cells/000000.parquet".to_string(),
            byte_length: bytes.len() as u64,
            sha256: sha256_hex(bytes),
            logical_sha256: "0".repeat(64),
            row_count: 1,
        };
        let error = validate_artifact(&root, &artifact, "escaped cell artifact").unwrap_err();
        assert!(error_text(error).contains("parent uses a symlink alias"));
    }

    #[test]
    fn relative_run_roots_remain_valid_for_artifact_load_and_recovery_deletion() {
        let current = std::env::current_dir()
            .and_then(|path| canonical_path(&path))
            .expect("canonical current directory");
        let directory = tempfile::Builder::new()
            .prefix("expr-corpus-relative-")
            .tempdir_in(&current)
            .expect("relative-root tempdir");
        let absolute_root = directory.path().join("rust-b");
        fs::create_dir(&absolute_root).expect("create relative run root");
        let relative_root = absolute_root
            .strip_prefix(&current)
            .expect("run root below current directory");
        let bytes = b"relative-root artifact";
        let artifact_path = absolute_root.join("rust_factor_metadata.parquet");
        fs::write(&artifact_path, bytes).expect("write relative-root artifact");
        let artifact = ArtifactRecord {
            name: "rust_factor_metadata".to_string(),
            relative_path: "rust_factor_metadata.parquet".to_string(),
            byte_length: bytes.len() as u64,
            sha256: sha256_hex(bytes),
            logical_sha256: "0".repeat(64),
            row_count: 1,
        };
        validate_artifact(relative_root, &artifact, "relative-root artifact")
            .expect("load artifact through a relative run root");

        let target = DeleteTarget {
            relative_path: artifact.relative_path,
            byte_length: artifact.byte_length,
            sha256: artifact.sha256,
        };
        let resolved = target_path(relative_root, &target, "relative recovery target")
            .expect("resolve relative recovery target");
        assert_eq!(resolved, artifact_path);
        delete_authorized_artifact(
            &resolved,
            "relative recovery target",
            relative_root,
            &harness_contract(relative_root, u64::MAX),
            ArtifactTransitionReservation::NONE,
        )
        .expect("delete relative recovery target");
        assert!(!artifact_path.exists());
    }

    #[cfg(unix)]
    #[test]
    fn shared_run_lock_is_exclusive_durable_and_releasable() {
        let directory = tempfile::tempdir().expect("tempdir");
        let path = directory.path().join("expr_corpus_run_v1.lock");
        let lock = SharedRunLock::acquire(&path, "expr-corpus-harness-v1", &"0".repeat(64))
            .expect("acquire shared lock");
        let initial_metadata = fs::metadata(&path).expect("stat initial shared lock");
        let wire = fs::read_to_string(&path).expect("read shared lock");
        assert!(wire.starts_with("schema_version = 1\n"));
        assert!(wire.contains("owner_implementation = \"rust\"\n"));
        let error = SharedRunLock::acquire(&path, "expr-corpus-harness-v1", &"0".repeat(64))
            .err()
            .expect("second owner must fail");
        assert!(error_text(error).contains("already held"));
        lock.release().expect("release shared lock");
        assert!(path.is_file());
        SharedRunLock::acquire(&path, "expr-corpus-harness-v1", &"0".repeat(64))
            .expect("reacquire shared lock")
            .release()
            .expect("release reacquired lock");
        let recovered_metadata = fs::metadata(&path).expect("stat recovered shared lock");
        assert_eq!(initial_metadata.dev(), recovered_metadata.dev());
        assert_eq!(initial_metadata.ino(), recovered_metadata.ino());
    }

    #[cfg(unix)]
    #[test]
    fn public_run_recovers_a_crash_record_but_a_live_lock_still_excludes() {
        let directory = tempfile::tempdir().expect("tempdir");
        let args = ready_public_lock_args(directory.path());
        let path = directory.path().join(SHARED_RUN_LOCK_BASENAME);
        fs::write(&path, "partial stale record from crashed owner\n")
            .expect("write stale crash record");
        let stale_inode = fs::metadata(&path).expect("stat stale record").ino();

        let error = run_expr_corpus_diagnostic(args.clone()).unwrap_err();
        assert!(!error_text(error).contains("already held"));
        let recovered_inode = fs::metadata(&path).expect("stat recovered record").ino();
        assert_eq!(stale_inode, recovered_inode);
        let recovered: SharedRunLockWire =
            toml::from_str(&fs::read_to_string(&path).expect("read recovered shared lock record"))
                .expect("parse recovered shared lock record");
        assert_eq!(recovered.owner_implementation, "rust");
        assert_eq!(recovered.owner_pid, u64::from(std::process::id()));

        let live = SharedRunLock::acquire(
            &path,
            "expr-corpus-harness-v1",
            &sha256_hex(&fs::read(directory.path().join("contract.toml")).expect("read contract")),
        )
        .expect("acquire live shared lock");
        let error = run_expr_corpus_diagnostic(args).unwrap_err();
        assert!(error_text(error).contains("already held"));
        live.release().expect("release live shared lock");
    }

    #[cfg(unix)]
    #[test]
    fn public_recovery_refuses_finalization_while_any_generation_staging_survives() {
        let directory = tempfile::tempdir().expect("tempdir");
        let root = directory.path();
        let legacy_b_staging = root.join(".rust-b.staging.424242");
        fs::create_dir(&legacy_b_staging).expect("create crashed legacy B staging root");
        let final_path = root.join("rust_reproduction_v1.toml");
        fs::write(&final_path, "preexisting final sentinel\n").expect("write final sentinel");

        let error = run_expr_corpus_diagnostic(ready_public_b_recovery_args(root)).unwrap_err();
        assert!(error_text(error).contains("stale generation staging root exists"));
        assert_eq!(
            fs::read_to_string(&final_path).expect("read unchanged final sentinel"),
            "preexisting final sentinel\n"
        );

        fs::remove_dir(&legacy_b_staging).expect("remove legacy B staging root");
        let fixed_a_staging = root.join(".rust-a.staging");
        fs::create_dir(&fixed_a_staging).expect("create crashed fixed A staging root");
        let error = run_expr_corpus_diagnostic(ready_public_lock_args(root)).unwrap_err();
        assert!(error_text(error).contains("stale generation staging root exists"));
    }

    #[cfg(unix)]
    #[test]
    fn rust_lock_excludes_a_python_flock_owner_attempt() {
        let directory = tempfile::tempdir().expect("tempdir");
        let path = directory.path().join("shared.lock");
        let held = SharedRunLock::acquire(&path, "expr-corpus-harness-v1", &"0".repeat(64))
            .expect("acquire Rust shared lock");
        let script = concat!(
            "import errno, fcntl, os, sys\n",
            "fd = os.open(sys.argv[1], os.O_RDWR | os.O_NOFOLLOW)\n",
            "try:\n",
            "    try:\n",
            "        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)\n",
            "    except OSError as error:\n",
            "        sys.exit(0 if error.errno in {errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK} else 2)\n",
            "    sys.exit(3)\n",
            "finally:\n",
            "    os.close(fd)\n",
        );
        let status = std::process::Command::new("python3")
            .arg("-c")
            .arg(script)
            .arg(&path)
            .status()
            .expect("run Python flock contender");
        assert!(status.success(), "Python unexpectedly acquired Rust lock");
        held.release().expect("release Rust shared lock");
    }

    #[cfg(unix)]
    #[test]
    fn python_flock_owner_excludes_a_rust_lock_attempt() {
        use std::io::{BufRead, BufReader};
        use std::process::Stdio;

        let directory = tempfile::tempdir().expect("tempdir");
        let path = directory.path().join("shared.lock");
        let script = concat!(
            "import fcntl, os, sys\n",
            "fd = os.open(sys.argv[1], os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)\n",
            "fcntl.flock(fd, fcntl.LOCK_EX)\n",
            "print('ready', flush=True)\n",
            "sys.stdin.readline()\n",
            "fcntl.flock(fd, fcntl.LOCK_UN)\n",
            "os.close(fd)\n",
        );
        let mut child = std::process::Command::new("python3")
            .arg("-c")
            .arg(script)
            .arg(&path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("spawn Python flock owner");
        let mut ready = String::new();
        BufReader::new(child.stdout.take().expect("Python owner stdout"))
            .read_line(&mut ready)
            .expect("read Python owner readiness");
        assert_eq!(ready, "ready\n");

        let error = SharedRunLock::acquire(&path, "expr-corpus-harness-v1", &"0".repeat(64))
            .err()
            .expect("Python-held lock must exclude Rust");
        assert!(error_text(error).contains("already held"));
        child
            .stdin
            .take()
            .expect("Python owner stdin")
            .write_all(b"release\n")
            .expect("release Python owner");
        assert!(child.wait().expect("wait for Python owner").success());
    }

    #[test]
    fn shared_run_lock_path_is_owned_by_the_carrier_manifest() {
        let directory = tempfile::tempdir().expect("tempdir");
        let manifest = directory.path().join("carrier_run_v1.toml");
        fs::write(&manifest, "schema_version = \"sentinel\"\n").expect("write manifest");
        let expected = directory.path().join(SHARED_RUN_LOCK_BASENAME);
        assert_eq!(
            canonical_shared_run_lock_path(&manifest, &expected).expect("canonical shared lock"),
            expected
        );
        let alternate = directory.path().join("alternate.lock");
        let error = canonical_shared_run_lock_path(&manifest, &alternate).unwrap_err();
        assert!(error_text(error).contains("carrier-manifest sibling"));
    }

    #[test]
    fn alternate_carrier_run_topology_is_rejected() {
        let directory = tempfile::tempdir().expect("tempdir");
        let root = directory.path();
        let manifest = root.join("carrier_run_v1.toml");
        let contract_path = root.join("contract.toml");
        let catalog = root.join("parity.tsv");
        let python_intent = root.join("python_reproduction_intent_v1.toml");
        let python_final = root.join("python_reproduction_v1.toml");
        for path in [
            &manifest,
            &contract_path,
            &catalog,
            &python_intent,
            &python_final,
        ] {
            fs::write(path, "sentinel\n").expect("write topology sentinel");
        }
        let alternate_root = root.join("alternate");
        fs::create_dir(&alternate_root).expect("create alternate root");
        let mut contract = harness_contract(root, u64::MAX);
        contract.parity_catalog_path = catalog.clone();
        let mut cli = Cli {
            manifest,
            contract: contract_path,
            catalog,
            generation: Generation::A,
            output: alternate_root.join("rust-a"),
            reproduce: None,
            reproduction_intent: None,
            reproduction_receipt: None,
            delete_second_generation: false,
            python_reproduction_intent: python_intent,
            python_reproduction_receipt: python_final,
            run_lock: root.join(SHARED_RUN_LOCK_BASENAME),
        };
        let error = validate_cli_paths(&cli, &contract, false).unwrap_err();
        assert!(error_text(error).contains("carrier-run sibling rust-a"));

        cli.output = root.join("rust-a");
        let alternate_python_intent = alternate_root.join("python_reproduction_intent_v1.toml");
        fs::write(&alternate_python_intent, "sentinel\n").expect("write alternate Python intent");
        cli.python_reproduction_intent = alternate_python_intent;
        let error = validate_cli_paths(&cli, &contract, false).unwrap_err();
        assert!(error_text(error).contains("carrier-owned run root"));
    }

    #[test]
    fn contract_identity_is_reloaded_under_the_shared_lock() {
        let directory = tempfile::tempdir().expect("tempdir");
        let contract = directory.path().join("contract.toml");
        fs::write(
            &contract,
            "[catalog_selection]\nphase1_lowering_state = \"parity_review_frozen\"\n",
        )
        .expect("write initial phase contract");
        let initial = PhaseContract::load(&contract).expect("load initial phase contract");
        fs::write(
            &contract,
            "# changed under lock\n[catalog_selection]\nphase1_lowering_state = \"parity_review_frozen\"\n",
        )
        .expect("replace phase contract while lock is held");
        let error = reload_phase_under_lock(&contract, &initial.sha256).unwrap_err();
        assert!(error_text(error).contains("identity changed across shared run-lock"));
    }

    #[cfg(unix)]
    #[test]
    fn shared_run_lock_refuses_to_unlink_a_substituted_inode() {
        let directory = tempfile::tempdir().expect("tempdir");
        let path = directory.path().join("expr_corpus_run_v1.lock");
        let held = SharedRunLock::acquire(&path, "expr-corpus-harness-v1", &"0".repeat(64))
            .expect("acquire shared lock");
        fs::rename(&path, directory.path().join("moved-lock")).expect("move held inode");
        fs::write(&path, "substitute\n").expect("write substitute inode");
        let error = held.release().unwrap_err();
        assert!(error_text(error).contains("inode changed"));
        assert_eq!(
            fs::read_to_string(&path).expect("substitute remains"),
            "substitute\n"
        );
    }

    #[test]
    fn rust_refuses_python_completion_while_any_b_target_is_live() {
        let directory = tempfile::tempdir().expect("tempdir");
        let contract = harness_contract(directory.path(), u64::MAX);
        let (intent, final_record, _a_root, b_root) =
            write_python_completion_fixture(directory.path());
        let error =
            validate_completed_python_reproduction(&intent, &final_record, &contract).unwrap_err();
        assert!(error_text(error).contains("target remains"));
        fs::remove_file(b_root.join("python_factor_metadata.parquet"))
            .expect("remove Python metadata target");
        fs::remove_file(b_root.join("cells/000000.parquet")).expect("remove Python cell target");
        fs::remove_file(b_root.join("python_run_v1.toml")).expect("remove Python manifest target");
        let completion = validate_completed_python_reproduction(&intent, &final_record, &contract)
            .expect("closed Python reproduction");
        assert_eq!(completion.carrier_manifest_sha256, "4".repeat(64));
        assert_eq!(completion.parity_review_sha256, "3".repeat(64));
        assert_eq!(completion.factor_count, 1);
        assert_eq!(completion.dense_rows_per_factor, 2);
        assert_eq!(completion.total_cells, 2);
    }

    #[test]
    fn python_completion_reopens_retained_a_evidence() {
        let directory = tempfile::tempdir().expect("tempdir");
        let contract = harness_contract(directory.path(), u64::MAX);
        let (intent, final_record, a_root, b_root) =
            write_python_completion_fixture(directory.path());
        for relative in [
            "python_factor_metadata.parquet",
            "cells/000000.parquet",
            "python_run_v1.toml",
        ] {
            fs::remove_file(b_root.join(relative)).expect("remove Python B target");
        }
        fs::write(a_root.join("python_factor_metadata.parquet"), "changed")
            .expect("change retained Python-A metadata");
        let error =
            validate_completed_python_reproduction(&intent, &final_record, &contract).unwrap_err();
        assert!(error_text(error).contains("byte identity mismatch"));
    }

    #[test]
    fn python_completion_enforces_canonical_paths_and_authoritative_lengths() {
        let directory = tempfile::tempdir().expect("tempdir");
        let contract = harness_contract(directory.path(), u64::MAX);
        let (intent_path, final_path, _a_root, b_root) =
            write_python_completion_fixture(directory.path());
        for relative in [
            "python_factor_metadata.parquet",
            "cells/000000.parquet",
            "python_run_v1.toml",
        ] {
            fs::remove_file(b_root.join(relative)).expect("remove Python B target");
        }
        let (mut intent, _) =
            load_canonical_toml::<ReproductionIntent>(&intent_path, "fixture intent")
                .expect("load fixture intent");
        intent.products[1].a_relative_path = "cells/000001.parquet".to_string();
        intent.products[1].b_relative_path = "cells/000001.parquet".to_string();
        intent.delete_targets[1].relative_path = "cells/000001.parquet".to_string();
        fs::write(
            &intent_path,
            canonical_toml(&intent, "changed fixture intent")
                .expect("serialize changed fixture intent"),
        )
        .expect("write changed fixture intent");
        let (_, intent_sha256) = hash_file(&intent_path).expect("hash changed fixture intent");
        fs::write(
            &final_path,
            canonical_toml(
                &final_from_intent(&intent, intent_sha256),
                "changed fixture final",
            )
            .expect("serialize changed fixture final"),
        )
        .expect("write changed fixture final");
        let error = validate_completed_python_reproduction(&intent_path, &final_path, &contract)
            .unwrap_err();
        assert!(error_text(error).contains("not exact A/B evidence"));

        let length_directory = tempfile::tempdir().expect("length tempdir");
        let length_contract = harness_contract(length_directory.path(), u64::MAX);
        let (length_intent_path, length_final_path, _a_root, length_b_root) =
            write_python_completion_fixture(length_directory.path());
        for relative in [
            "python_factor_metadata.parquet",
            "cells/000000.parquet",
            "python_run_v1.toml",
        ] {
            fs::remove_file(length_b_root.join(relative)).expect("remove Python B target");
        }
        let (mut length_intent, _) =
            load_canonical_toml::<ReproductionIntent>(&length_intent_path, "length fixture intent")
                .expect("load length fixture intent");
        length_intent
            .delete_targets
            .last_mut()
            .expect("manifest target")
            .byte_length = 0;
        fs::write(
            &length_intent_path,
            canonical_toml(&length_intent, "changed length fixture intent")
                .expect("serialize changed length fixture intent"),
        )
        .expect("write changed length fixture intent");
        let (_, length_intent_sha256) =
            hash_file(&length_intent_path).expect("hash changed length fixture intent");
        fs::write(
            &length_final_path,
            canonical_toml(
                &final_from_intent(&length_intent, length_intent_sha256),
                "changed length fixture final",
            )
            .expect("serialize changed length fixture final"),
        )
        .expect("write changed length fixture final");
        let error = validate_completed_python_reproduction(
            &length_intent_path,
            &length_final_path,
            &length_contract,
        )
        .unwrap_err();
        assert!(error_text(error).contains("manifest deletion target differs"));
    }

    #[test]
    fn python_completion_reconstructs_the_deleted_b_manifest_identity() {
        let directory = tempfile::tempdir().expect("tempdir");
        let contract = harness_contract(directory.path(), u64::MAX);
        let (intent_path, final_path, _a_root, b_root) =
            write_python_completion_fixture(directory.path());
        for relative in [
            "python_factor_metadata.parquet",
            "cells/000000.parquet",
            "python_run_v1.toml",
        ] {
            fs::remove_file(b_root.join(relative)).expect("remove Python B target");
        }
        let (mut intent, _) =
            load_canonical_toml::<ReproductionIntent>(&intent_path, "forged B fixture intent")
                .expect("load forged B fixture intent");
        let forged_sha256 = "f".repeat(64);
        assert_ne!(intent.generation_b_manifest_sha256, forged_sha256);
        intent.generation_b_manifest_sha256 = forged_sha256.clone();
        intent
            .delete_targets
            .last_mut()
            .expect("Python B manifest deletion target")
            .sha256 = forged_sha256;
        fs::write(
            &intent_path,
            canonical_toml(&intent, "forged B fixture intent")
                .expect("serialize forged B fixture intent"),
        )
        .expect("write forged B fixture intent");
        let (_, intent_sha256) = hash_file(&intent_path).expect("hash forged B fixture intent");
        fs::write(
            &final_path,
            canonical_toml(
                &final_from_intent(&intent, intent_sha256),
                "forged B fixture final",
            )
            .expect("serialize forged B fixture final"),
        )
        .expect("write forged B fixture final");

        let error = validate_completed_python_reproduction(&intent_path, &final_path, &contract)
            .unwrap_err();
        assert!(error_text(error).contains("differs from reconstructed retained A"));
    }

    #[test]
    fn every_rust_b_restart_path_requires_rust_a_to_match_python_completion() {
        let (generation_a, completion) = rust_a_python_completion_fixture();
        validate_rust_a_python_completion(&generation_a, &completion)
            .expect("matching restart identities");

        for field in 0..5 {
            let mut changed = generation_a.clone();
            match field {
                0 => changed.manifest.carrier_manifest_sha256 = "a".repeat(64),
                1 => changed.manifest.parity_review_sha256 = "b".repeat(64),
                2 => changed.manifest.factor_count = 1,
                3 => changed.manifest.dense_rows_per_factor = 1,
                4 => changed.manifest.total_cells = 1,
                _ => unreachable!(),
            }
            let error = validate_rust_a_python_completion(&changed, &completion).unwrap_err();
            assert!(error_text(error).contains("differs from the completed Python reproduction"));
        }
    }

    #[cfg(unix)]
    #[test]
    fn dangling_rust_final_symlink_blocks_before_any_b_deletion() {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir().expect("tempdir");
        let root = directory.path();
        let contract = harness_contract(root, u64::MAX);
        let b_root = root.join("rust-b");
        fs::create_dir(&b_root).expect("create Rust B root");
        let metadata_bytes = b"rust metadata";
        let manifest_bytes = b"rust manifest";
        fs::write(b_root.join("rust_factor_metadata.parquet"), metadata_bytes)
            .expect("write Rust B metadata");
        fs::write(b_root.join("rust_run_v1.toml"), manifest_bytes).expect("write Rust B manifest");
        let metadata_sha = sha256_hex(metadata_bytes);
        let manifest_sha = sha256_hex(manifest_bytes);
        let metadata = ArtifactRecord {
            name: "rust_factor_metadata".to_string(),
            relative_path: "rust_factor_metadata.parquet".to_string(),
            byte_length: metadata_bytes.len() as u64,
            sha256: metadata_sha.clone(),
            logical_sha256: "7".repeat(64),
            row_count: 0,
        };
        let generation_a = LoadedRustRun {
            path: root.join("rust-a/rust_run_v1.toml"),
            sha256: "5".repeat(64),
            manifest: RustRunManifest {
                schema_version: 1,
                implementation: "rust".to_string(),
                generation: "a".to_string(),
                tool_identity: contract.tool_identity.clone(),
                contract_sha256: contract.contract_sha256.clone(),
                carrier_manifest_sha256: "4".repeat(64),
                catalog_sha256: contract.parity_sha256.clone(),
                parity_review_sha256: "3".repeat(64),
                code_manifest_sha256: contract.code_manifest_sha256.clone(),
                symbol_authority_sha256: "6".repeat(64),
                panel_version_sha256: "9".repeat(64),
                factor_count: 0,
                dense_rows_per_factor: 0,
                total_cells: 0,
                factor_contracts: Vec::new(),
                metadata: metadata.clone(),
                partitions: Vec::new(),
            },
        };
        let intent = ReproductionIntent {
            schema_version: 1,
            implementation: "rust".to_string(),
            tool_identity: contract.tool_identity.clone(),
            contract_sha256: contract.contract_sha256.clone(),
            carrier_manifest_sha256: "4".repeat(64),
            catalog_sha256: contract.parity_sha256.clone(),
            parity_review_sha256: "3".repeat(64),
            code_manifest_sha256: contract.code_manifest_sha256.clone(),
            generation_a_manifest_sha256: generation_a.sha256.clone(),
            generation_b_manifest_sha256: manifest_sha.clone(),
            equal_product_count: 1,
            equal_cell_count: 0,
            all_equal: true,
            generation_b_root_name: "rust-b".to_string(),
            products: vec![ReproductionProduct {
                name: metadata.name.clone(),
                factor_ordinal: -1,
                a_relative_path: metadata.relative_path.clone(),
                a_byte_length: metadata.byte_length,
                a_sha256: metadata.sha256.clone(),
                a_logical_sha256: metadata.logical_sha256.clone(),
                a_row_count: metadata.row_count,
                b_relative_path: metadata.relative_path.clone(),
                b_byte_length: metadata.byte_length,
                b_sha256: metadata.sha256.clone(),
                b_logical_sha256: metadata.logical_sha256.clone(),
                b_row_count: metadata.row_count,
                equal_bytes: true,
                equal_logical: true,
                equal_rows: true,
            }],
            delete_targets: vec![
                DeleteTarget {
                    relative_path: metadata.relative_path.clone(),
                    byte_length: metadata.byte_length,
                    sha256: metadata.sha256.clone(),
                },
                DeleteTarget {
                    relative_path: "rust_run_v1.toml".to_string(),
                    byte_length: manifest_bytes.len() as u64,
                    sha256: manifest_sha,
                },
            ],
        };
        let intent_path = root.join("rust_reproduction_intent_v1.toml");
        fs::write(
            &intent_path,
            canonical_toml(&intent, "Rust fixture intent").expect("serialize Rust fixture intent"),
        )
        .expect("write Rust fixture intent");
        let final_path = root.join("rust_reproduction_v1.toml");
        symlink(root.join("missing-final-target"), &final_path)
            .expect("create dangling Rust final symlink");
        let cli = Cli {
            manifest: root.join("carrier_run_v1.toml"),
            contract: root.join("contract.toml"),
            catalog: root.join("parity.tsv"),
            generation: Generation::B,
            output: b_root.clone(),
            reproduce: Some(generation_a.path.clone()),
            reproduction_intent: Some(intent_path),
            reproduction_receipt: Some(final_path),
            delete_second_generation: true,
            python_reproduction_intent: root.join("python_reproduction_intent_v1.toml"),
            python_reproduction_receipt: root.join("python_reproduction_v1.toml"),
            run_lock: root.join(SHARED_RUN_LOCK_BASENAME),
        };
        let error = complete_reproduction(&cli, &contract, &generation_a).unwrap_err();
        assert!(error_text(error).contains("symlink instead of an absent or regular target"));
        assert!(b_root.join("rust_factor_metadata.parquet").is_file());
        assert!(b_root.join("rust_run_v1.toml").is_file());
    }

    #[test]
    fn transition_check_precedes_toml_publication_and_each_deletion() {
        let directory = tempfile::tempdir().expect("tempdir");
        let contract = harness_contract(directory.path(), 0);
        let destination = directory.path().join("receipt.toml");
        let error = publish_bytes_no_replace(
            &destination,
            b"schema_version = 1\n",
            "budget sentinel",
            &contract,
            directory.path(),
            ArtifactTransitionReservation::NONE,
        )
        .unwrap_err();
        assert!(matches!(error, FactorError::ResourceLimit { .. }));
        assert!(!destination.exists());
        assert!(
            fs::read_dir(directory.path())
                .expect("read tempdir")
                .all(|entry| !entry
                    .expect("directory entry")
                    .file_name()
                    .to_string_lossy()
                    .contains(".tmp."))
        );

        let target = directory.path().join("delete-me");
        fs::write(&target, "evidence").expect("write delete sentinel");
        let error = delete_authorized_artifact(
            &target,
            "delete sentinel",
            directory.path(),
            &contract,
            ArtifactTransitionReservation::NONE,
        )
        .unwrap_err();
        assert!(matches!(error, FactorError::ResourceLimit { .. }));
        assert!(target.exists());
    }

    #[test]
    fn temporary_abort_cleanup_is_durable_and_rechecks_restored_transition() {
        let directory = tempfile::tempdir().expect("tempdir");
        let committed = directory.path().join("committed");
        fs::write(&committed, b"x").expect("write committed sentinel");
        let temporary = directory.path().join(".publication.tmp");
        fs::write(&temporary, b"x").expect("write temporary sentinel");
        let at_cap = harness_contract(directory.path(), 1);
        let error = abort_temporary_publication(
            &temporary,
            directory.path(),
            directory.path(),
            "sentinel",
            &at_cap,
            ArtifactTransitionReservation::NONE,
            contract_error("original publication failure"),
        )
        .unwrap_err();
        assert!(error_text(error).contains("original publication failure"));
        assert!(!temporary.exists());

        fs::write(&temporary, b"x").expect("rewrite temporary sentinel");
        let below_committed = harness_contract(directory.path(), 0);
        let error = abort_temporary_publication(
            &temporary,
            directory.path(),
            directory.path(),
            "sentinel",
            &below_committed,
            ArtifactTransitionReservation::NONE,
            contract_error("masked if cleanup transition is unchecked"),
        )
        .unwrap_err();
        assert!(matches!(error, FactorError::ResourceLimit { .. }));
        assert!(!temporary.exists());
    }

    #[test]
    fn artifact_free_space_reserve_blocks_publication_and_recovery() {
        let directory = tempfile::tempdir().expect("tempdir");
        let mut contract = harness_contract(directory.path(), u64::MAX);
        contract.budgets.free_space_reserve_bytes = u64::MAX;
        let output = directory.path().join("unpublished");
        let error = publish_bytes_no_replace(
            &output,
            b"",
            "reserve sentinel",
            &contract,
            directory.path(),
            ArtifactTransitionReservation::NONE,
        )
        .unwrap_err();
        assert!(matches!(error, FactorError::ResourceLimit { .. }));
        assert!(!output.exists());
        assert_eq!(fs::read_dir(directory.path()).unwrap().count(), 0);
        let retained = directory.path().join("retained");
        fs::write(&retained, b"retained structural sentinel").unwrap();
        let error = delete_authorized_artifact(
            &retained,
            "reserve sentinel",
            directory.path(),
            &contract,
            ArtifactTransitionReservation::NONE,
        )
        .unwrap_err();
        assert!(matches!(error, FactorError::ResourceLimit { .. }));
        assert_eq!(
            fs::read(&retained).unwrap(),
            b"retained structural sentinel"
        );
    }

    #[test]
    fn parquet_temporary_is_physically_reopened_before_publication() {
        let directory = tempfile::tempdir().expect("tempdir");
        let contract = harness_contract(directory.path(), u64::MAX);
        let schema = Arc::new(Schema::new(vec![Field::new(
            "value",
            DataType::UInt8,
            false,
        )]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(UInt8Array::from(vec![1u8])) as ArrayRef],
        )
        .expect("construct Parquet sentinel batch");
        let corrupt = directory.path().join("corrupt.parquet.tmp");
        fs::write(&corrupt, "not parquet").expect("write corrupt Parquet sentinel");
        let error = validate_parquet_temporary(&corrupt, &batch, &contract).unwrap_err();
        assert!(error_text(error).contains("footer"));

        let no_budget = harness_contract(directory.path(), 0);
        fs::remove_file(&corrupt).expect("remove corrupt sentinel");
        let destination = directory.path().join("result.parquet");
        let error = write_parquet_atomic(
            &destination,
            schema,
            &batch,
            &no_budget,
            directory.path(),
            ArtifactTransitionReservation::NONE,
        )
        .unwrap_err();
        assert!(matches!(error, FactorError::ResourceLimit { .. }));
        assert!(!destination.exists());
        assert!(!directory.path().join(".result.parquet.tmp").exists());

        let mismatched_schema = Arc::new(Schema::new(vec![Field::new(
            "value",
            DataType::UInt16,
            false,
        )]));
        let mismatched_destination = directory.path().join("mismatched.parquet");
        let error = write_parquet_atomic(
            &mismatched_destination,
            mismatched_schema,
            &batch,
            &contract,
            directory.path(),
            ArtifactTransitionReservation::NONE,
        )
        .unwrap_err();
        assert!(error_text(error).contains("write Parquet artifact"));
        assert!(!mismatched_destination.exists());
        assert!(!directory.path().join(".mismatched.parquet.tmp").exists());

        let nullable_schema =
            Arc::new(Schema::new(vec![Field::new("alias", DataType::Utf8, true)]));
        let nullable_batch = RecordBatch::try_new(
            nullable_schema.clone(),
            vec![Arc::new(StringArray::from(vec![None, Some("case")])) as ArrayRef],
        )
        .expect("construct nullable Parquet sentinel batch");
        let nullable_destination = directory.path().join("nullable.parquet");
        write_parquet_atomic(
            &nullable_destination,
            nullable_schema,
            &nullable_batch,
            &contract,
            directory.path(),
            ArtifactTransitionReservation::NONE,
        )
        .expect("physically validate and publish nullable Parquet");
        assert!(nullable_destination.is_file());
    }

    #[test]
    fn harness_parquet_products_round_trip_preserve_schema_and_values() {
        let directory = tempfile::tempdir().expect("tempdir");
        let contract = harness_contract(directory.path(), u64::MAX);
        let symbol_sha256 = "11".repeat(32);
        let digest = "22".repeat(32);
        let schema = metadata_schema(&symbol_sha256);
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(UInt32Array::from(vec![0u32, 1])) as ArrayRef,
                Arc::new(StringArray::from(vec!["case-000000", "case-000001"])) as ArrayRef,
                binary32_array(
                    std::iter::repeat_n(digest.as_str(), 2),
                    "unified expression",
                )
                .expect("construct unified expression digest"),
                Arc::new(StringArray::from(vec![
                    "ts_delta(1d:close,20)",
                    "ts_delta(1d:close,20)",
                ])) as ArrayRef,
                Arc::new(StringArray::from(vec!["factor-key", "factor-key"])) as ArrayRef,
                Arc::new(UInt64Array::from(vec![1u64, 1])) as ArrayRef,
                Arc::new(StringArray::from(vec!["D1", "D1"])) as ArrayRef,
                Arc::new(StringArray::from(vec![
                    "data:dataset:primary_panel",
                    "data:dataset:primary_panel",
                ])) as ArrayRef,
                Arc::new(StringArray::from(vec!["ts_delta@v1", "ts_delta@v1"])) as ArrayRef,
                binary32_array(std::iter::repeat_n(digest.as_str(), 2), "gate evidence")
                    .expect("construct gate evidence digest"),
                binary32_array(
                    std::iter::repeat_n(digest.as_str(), 2),
                    "factor contract template",
                )
                .expect("construct factor contract template digest"),
                binary32_array(
                    std::iter::repeat_n(digest.as_str(), 2),
                    "registered factor contract",
                )
                .expect("construct registered factor contract digest"),
                Arc::new(StringArray::from(vec![None, Some("case-000000")])) as ArrayRef,
            ],
        )
        .expect("construct metadata Parquet batch");
        let metadata_destination = directory.path().join("metadata.parquet");
        write_parquet_atomic(
            &metadata_destination,
            schema,
            &batch,
            &contract,
            directory.path(),
            ArtifactTransitionReservation::NONE,
        )
        .expect("physically validate and publish metadata Parquet");
        assert!(metadata_destination.is_file());

        let cell_batch = result_batch(
            vec![0x8000_0000_0000_0000, 0x7ff8_0000_0000_0000],
            vec![0, 2],
            &symbol_sha256,
        )
        .expect("construct Rust cell Parquet batch");
        let cell_destination = directory.path().join("cells.parquet");
        write_parquet_atomic(
            &cell_destination,
            cell_batch.schema(),
            &cell_batch,
            &contract,
            directory.path(),
            ArtifactTransitionReservation::NONE,
        )
        .expect("physically validate and publish Rust cell Parquet");
        assert!(cell_destination.is_file());
    }

    #[cfg(unix)]
    #[test]
    fn reproduction_target_rejects_broken_symlink_as_absence() {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir().expect("tempdir");
        let target = directory.path().join("target");
        symlink(directory.path().join("absent"), &target).expect("create broken symlink");
        let error = target_is_present(&target, "sentinel target").unwrap_err();
        assert!(error_text(error).contains("symlink instead of an absent or regular target"));
    }
}
