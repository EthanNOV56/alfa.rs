//! Data-owned carrier and replay boundary for corpus differential testing.
//!
//! The module deliberately keeps registry-local ids out of durable identity.
//! TOML names stable objects, Parquet carries numerical planes, and replay
//! resolves every runtime handle through a freshly assembled Data environment.

use super::factor_state::SourceVersion;
use super::*;
use crate::legacy::research::lake_lock::{FetchState, get_str};
use crate::schema::canonical::{catalog_frequency_label, frequency_from_catalog_label};
use crate::schema::types::{CrossRule, CursorPosition, IngestReceipt, Monotonicity};
use crate::storage::config::{
    CompositeDecl, DatasetDecl, DatasetFamily, MarketInputBinding, RuleCatalogBinding,
    RuleDocumentBinding, SourceDecl, SourceKind, StartupConfig, assemble,
};
use crate::*;
use alfars_core::time::{
    Date, Frequency, ResearchCtx, ResearchCutoff, Timestamp, TradingDate, VisibilityCtx,
};
use arrow::array::{
    Array, BooleanArray, FixedSizeBinaryArray, Float64Array, StringArray, UInt8Array, UInt16Array,
    UInt32Array, UInt64Array,
};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use arrow::record_batch::RecordBatch;
use chrono::NaiveDateTime;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::basic::{Compression, Encoding};
use parquet::file::metadata::ParquetMetaData;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::Ordering;

const CONTRACT_TABLE: &str = "data_carrier";
const CONTRACT_SCHEMA: &str = "expr-corpus-data-carrier-v1";
const MANIFEST_SCHEMA: &str = "expr-corpus-carrier-run-v1";
const STABLE_DESCRIPTOR_DOMAIN: &str = "stable-dataset-descriptor.v1";
const REPLAY_CONFIG_DOMAIN: &str = "replay-startup-config.v1";
const SOURCE_DESCRIPTOR_DOMAIN: &str = "stable-source-descriptor.v1";
const SOURCE_ROSTER_DOMAIN: &str = "stable-source-roster.v1";
const DATA_VERSION_DOMAIN: &str = "ordinary-panel-data-version.v1";
const RECEIPT_MARKS_DOMAIN: &str = "stable-receipt-marks.v1";
const RECEIPT_DOMAIN: &str = "stable-sync-receipt.v1";
const CARRIER_MASK_DOMAIN: &str = "alfars.carrier_mask_fingerprint_v1";
const ROOT_LOCATOR_TAG: &str = "tushare_root";
const UNCOMPRESSED_CARRIER_CELL_PAYLOAD_BYTES: u64 = 1_389_863_552;
const EXPECTED_FIELDS: [&str; 9] = [
    "adj_factor",
    "amount",
    "close",
    "high",
    "low",
    "open",
    "prev_close",
    "volume",
    "vwap",
];
const FIVE_PRODUCTS: [&str; 5] = [
    "stock_basic",
    "trade_cal",
    "daily",
    "adj_factor",
    "daily_basic",
];
const FOUR_RECEIPT_PRODUCTS: [&str; 4] = ["stock_basic", "trade_cal", "daily", "adj_factor"];

fn corpus_error(reason: impl Into<String>) -> DataError {
    DataError::Contract {
        detail: reason.into(),
    }
}

fn resource_error(detail: impl Into<String>) -> DataError {
    DataError::ResourceLimit {
        detail: detail.into(),
    }
}

fn io_error(label: &str, error: impl std::fmt::Display) -> DataError {
    corpus_error(format!("{label}: {error}"))
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ExprCorpusQueryContract {
    market: String,
    frequency: String,
    adjustment: String,
    history_start: String,
    compare_start: String,
    end: String,
    participation_base: String,
    participation_excludes: Vec<String>,
    participation_min_count: u64,
    expected_date_count: u64,
    expected_symbol_count: u64,
    expected_dense_row_count: u64,
    expected_daily_union_symbol_count: u64,
    expected_observation_count: u64,
    expected_participation_count: u64,
    expected_observed_nonmember_count: u64,
    expected_present_per_field: u64,
    expected_missing_per_field: u64,
    fields: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExprCorpusBudgets {
    resident_memory_budget_bytes: u64,
    local_artifact_budget_bytes: u64,
    free_space_reserve_bytes: u64,
    max_admitted_cases: u64,
    max_dense_rows_per_case: u64,
    max_result_cells_per_implementation: u64,
    max_discrepancy_rows: u64,
    max_encoded_discrepancy_detail_bytes: u64,
    max_discrepancy_detail_artifact_bytes: u64,
    parquet_row_group_days: u64,
    parquet_writer_buffer_bytes: u64,
    parquet_reader_buffer_bytes: u64,
    physical_format_allowance_bytes: u64,
}

impl ExprCorpusBudgets {
    pub fn resident_memory_budget_bytes(&self) -> u64 {
        self.resident_memory_budget_bytes
    }

    pub fn local_artifact_budget_bytes(&self) -> u64 {
        self.local_artifact_budget_bytes
    }

    pub fn free_space_reserve_bytes(&self) -> u64 {
        self.free_space_reserve_bytes
    }

    pub fn max_admitted_cases(&self) -> u64 {
        self.max_admitted_cases
    }

    pub fn max_dense_rows_per_case(&self) -> u64 {
        self.max_dense_rows_per_case
    }

    pub fn max_result_cells_per_implementation(&self) -> u64 {
        self.max_result_cells_per_implementation
    }

    fn validate(&self, dense_rows: u64) -> Result<(), DataError> {
        let positive = [
            self.resident_memory_budget_bytes,
            self.local_artifact_budget_bytes,
            self.free_space_reserve_bytes,
            self.max_admitted_cases,
            self.max_dense_rows_per_case,
            self.max_result_cells_per_implementation,
            self.max_discrepancy_rows,
            self.max_encoded_discrepancy_detail_bytes,
            self.max_discrepancy_detail_artifact_bytes,
            self.parquet_row_group_days,
            self.parquet_writer_buffer_bytes,
            self.parquet_reader_buffer_bytes,
            self.physical_format_allowance_bytes,
        ];
        if positive.contains(&0) {
            return Err(resource_error(
                "corpus carrier budgets must all be positive",
            ));
        }
        if dense_rows > self.max_dense_rows_per_case {
            return Err(resource_error(format!(
                "carrier has {dense_rows} dense rows, limit is {}",
                self.max_dense_rows_per_case
            )));
        }
        let cells = self
            .max_admitted_cases
            .checked_mul(dense_rows)
            .ok_or_else(|| resource_error("admitted-case cell count overflow"))?;
        if cells > self.max_result_cells_per_implementation {
            return Err(resource_error(format!(
                "admitted-case cell ceiling {cells} exceeds {}",
                self.max_result_cells_per_implementation
            )));
        }
        if self.max_discrepancy_detail_artifact_bytes > self.physical_format_allowance_bytes {
            return Err(resource_error(
                "discrepancy detail sub-cap exceeds physical-format allowance",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ExprCorpusParquetContract {
    compression: String,
    statistics: String,
    dictionary: String,
    writer_version: String,
    arrow_schema_metadata_key: String,
    canonical_nan_bits: u64,
    present_missing_code: u8,
    missing_code: u8,
    not_tradable_code: u8,
    zero_code: u8,
    not_in_universe_code: u8,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ExprCorpusIdentityContract {
    source_key: String,
    dataset_key: String,
    storage_key: String,
    dataset_registration_slot: u64,
    calendar_source: String,
    physical_partition_keys: Vec<String>,
    source_products: Vec<String>,
    receipt_prerequisites: Vec<String>,
    expected_effective_as_of: String,
    expected_effective_as_of_micros: u64,
    stock_basic_holes: Vec<String>,
    fnv_offset_basis_hex: String,
    fnv_prime_hex: String,
    pool_include_delisted: bool,
    pool_permission_floor: String,
    methodology_kind: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ExprCorpusDataContract {
    schema_version: String,
    harness_code_manifest_sha256: String,
    query: ExprCorpusQueryContract,
    budgets: ExprCorpusBudgets,
    parquet: ExprCorpusParquetContract,
    identity: ExprCorpusIdentityContract,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct HarnessCodeFileV1 {
    path: String,
    sha256: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct HarnessCodeManifestV1 {
    schema_version: u64,
    manifest_sha256: String,
    harness_author: String,
    harness_author_provenance: String,
    files: Vec<HarnessCodeFileV1>,
}

fn repository_root_for_contract(path: &Path) -> Result<PathBuf, DataError> {
    let canonical =
        fs::canonicalize(path).map_err(|error| io_error("canonicalize corpus contract", error))?;
    canonical
        .parent()
        .and_then(Path::parent)
        .and_then(Path::parent)
        .and_then(Path::parent)
        .map(Path::to_path_buf)
        .ok_or_else(|| {
            corpus_error("corpus contract is not located under tests/golden/expr_corpus")
        })
}

fn validate_harness_code_manifest(
    root: &toml::Table,
    contract_path: &Path,
    expected_sha256: &str,
) -> Result<(), DataError> {
    let value = root
        .get("harness_code_manifest")
        .cloned()
        .ok_or_else(|| corpus_error("corpus contract is missing [harness_code_manifest]"))?;
    let manifest: HarnessCodeManifestV1 = value.try_into().map_err(|error| {
        corpus_error(format!(
            "strict [harness_code_manifest] decode failed: {error}"
        ))
    })?;
    if manifest.schema_version != 1
        || manifest.manifest_sha256 != expected_sha256
        || manifest.harness_author.is_empty()
        || manifest.harness_author_provenance.is_empty()
        || manifest.files.is_empty()
    {
        return Err(corpus_error("harness code manifest header mismatch"));
    }
    let repository_root = repository_root_for_contract(contract_path)?;
    let domain = b"alfars.expr-corpus-harness-code-manifest.v1";
    let mut digest = Sha256::new();
    digest.update((domain.len() as u64).to_be_bytes());
    digest.update(domain);
    digest.update((manifest.files.len() as u64).to_be_bytes());
    let mut previous = None::<Vec<u8>>;
    let mut paths = BTreeSet::new();
    for file in &manifest.files {
        let encoded = file.path.as_bytes().to_vec();
        if previous.as_ref().is_some_and(|prior| prior >= &encoded) {
            return Err(corpus_error(
                "harness code manifest paths are not strict raw-byte sorted",
            ));
        }
        previous = Some(encoded.clone());
        let expected = sha256_raw(&file.sha256)?;
        let path = safe_product_path(&repository_root, &file.path)?;
        let metadata = fs::symlink_metadata(&path)
            .map_err(|error| io_error("stat harness code source", error))?;
        if metadata.file_type().is_symlink() || !metadata.file_type().is_file() {
            return Err(corpus_error(format!(
                "harness code source {:?} is not a regular non-symlink file",
                file.path
            )));
        }
        let bytes = fs::read(&path).map_err(|error| io_error("read harness code source", error))?;
        if sha256_hex(&bytes) != file.sha256 || !paths.insert(file.path.as_str()) {
            return Err(corpus_error(format!(
                "harness code source identity mismatch for {:?}",
                file.path
            )));
        }
        digest.update((encoded.len() as u64).to_be_bytes());
        digest.update(encoded);
        digest.update(expected);
    }
    if !paths.contains("src/data/expr_corpus.rs")
        || !paths.contains("src/bin/expr_corpus_export.rs")
        || format!("{:x}", digest.finalize()) != expected_sha256
    {
        return Err(corpus_error(
            "harness code manifest digest or Data source closure mismatch",
        ));
    }
    Ok(())
}

impl ExprCorpusDataContract {
    fn decode(path: &Path) -> Result<(Self, String, toml::Table), DataError> {
        let bytes = fs::read(path).map_err(|error| io_error("read corpus contract", error))?;
        let contract_sha256 = sha256_hex(&bytes);
        let text = std::str::from_utf8(&bytes)
            .map_err(|error| corpus_error(format!("corpus contract is not UTF-8: {error}")))?;
        let root: toml::Table = toml::from_str(text)
            .map_err(|error| corpus_error(format!("corpus contract TOML failed: {error}")))?;
        let value = root.get(CONTRACT_TABLE).cloned().ok_or_else(|| {
            corpus_error(format!("corpus contract is missing [{CONTRACT_TABLE}]"))
        })?;
        let contract: Self = value.try_into().map_err(|error| {
            corpus_error(format!("strict [{CONTRACT_TABLE}] decode failed: {error}"))
        })?;
        contract.validate()?;
        Ok((contract, contract_sha256, root))
    }

    fn load(path: &Path) -> Result<(Self, String), DataError> {
        let (contract, contract_sha256, root) = Self::decode(path)?;
        validate_harness_code_manifest(&root, path, &contract.harness_code_manifest_sha256)?;
        Ok((contract, contract_sha256))
    }

    /// Decode and validate the immutable data contract without rebinding its
    /// historical oracle-source manifest to the current worktree.
    ///
    /// This is restricted to the development comparator: the carrier
    /// manifest still has to bind the exact contract bytes, query, budgets,
    /// ledger, and every Parquet product. Production export/reproduction paths
    /// continue to call `load` and validate the complete source closure.
    fn load_carrier_identity(path: &Path) -> Result<(Self, String), DataError> {
        let (contract, contract_sha256, _) = Self::decode(path)?;
        Ok((contract, contract_sha256))
    }

    fn validate(&self) -> Result<(), DataError> {
        if self.schema_version != CONTRACT_SCHEMA {
            return Err(corpus_error(format!(
                "unknown data carrier contract schema {:?}",
                self.schema_version
            )));
        }
        sha256_raw(&self.harness_code_manifest_sha256)?;
        let query = &self.query;
        if query.market != "CN"
            || query.frequency != "1d"
            || query.adjustment != "raw"
            || query.history_start != "2018-01-01"
            || query.compare_start != "2018-01-01"
            || query.end != "2024-12-31"
            || query.participation_base != "cap_top(4000)"
            || !query.participation_excludes.is_empty()
            || query.participation_min_count != 0
            || query.expected_date_count != 1_699
            || query.expected_symbol_count != 5_312
            || query.expected_dense_row_count != 9_025_088
            || query.expected_daily_union_symbol_count != 5_580
            || query.expected_observation_count != 7_296_072
            || query.expected_participation_count != 6_521_213
            || query.expected_observed_nonmember_count != 774_859
            || query.expected_present_per_field != 7_296_072
            || query.expected_missing_per_field != 1_729_016
            || query.fields != EXPECTED_FIELDS
        {
            return Err(corpus_error(
                "carrier query is not the frozen raw CN D1 contract",
            ));
        }
        let history = parse_civil_date(&query.history_start)?;
        let compare = parse_civil_date(&query.compare_start)?;
        let end = parse_civil_date(&query.end)?;
        if history > compare || compare > end {
            return Err(corpus_error(
                "carrier dates must satisfy history_start <= compare_start <= end",
            ));
        }
        let dense = query
            .expected_date_count
            .checked_mul(query.expected_symbol_count)
            .ok_or_else(|| corpus_error("carrier dense shape overflow"))?;
        if dense != query.expected_dense_row_count
            || query
                .expected_present_per_field
                .checked_add(query.expected_missing_per_field)
                != Some(dense)
            || query
                .expected_participation_count
                .checked_add(query.expected_observed_nonmember_count)
                != Some(query.expected_observation_count)
        {
            return Err(corpus_error("carrier accounting equations do not close"));
        }
        self.budgets.validate(dense)?;
        if self.budgets.resident_memory_budget_bytes != 12_884_901_888
            || self.budgets.local_artifact_budget_bytes != 42_949_672_960
            || self.budgets.free_space_reserve_bytes != 12_884_901_888
            || self.budgets.max_admitted_cases != 256
            || self.budgets.max_dense_rows_per_case != 9_025_088
            || self.budgets.max_result_cells_per_implementation != 2_310_422_528
            || self.budgets.max_discrepancy_rows != 1_048_576
            || self.budgets.max_encoded_discrepancy_detail_bytes != 1_024
            || self.budgets.max_discrepancy_detail_artifact_bytes != 2_147_483_648
            || self.budgets.parquet_row_group_days != 17
            || self.budgets.parquet_writer_buffer_bytes != 268_435_456
            || self.budgets.parquet_reader_buffer_bytes != 268_435_456
            || self.budgets.physical_format_allowance_bytes != 4_294_967_296
        {
            return Err(resource_error("carrier budget contract drift"));
        }
        if self.parquet.canonical_nan_bits != f64::NAN.to_bits()
            || self.parquet.present_missing_code != 0
            || self.parquet.missing_code != 1
            || self.parquet.not_tradable_code != 2
            || self.parquet.zero_code != 3
            || self.parquet.not_in_universe_code != 4
            || self.parquet.arrow_schema_metadata_key != "symbol_authority_sha256"
            || self.parquet.compression != "zstd:3"
            || self.parquet.statistics != "none"
            || self.parquet.dictionary != "disabled"
            || self.parquet.writer_version != "2.0"
        {
            return Err(corpus_error("carrier Parquet code table is not canonical"));
        }
        let identity = &self.identity;
        if identity.source_key != "tushare_expr_corpus"
            || identity.dataset_key != "stock_1d_expr_corpus"
            || identity.storage_key != identity.dataset_key
            || identity.dataset_registration_slot != 1
            || identity.calendar_source != identity.source_key
            || identity.physical_partition_keys != ["trade_date"]
            || identity.source_products != FIVE_PRODUCTS
            || identity.receipt_prerequisites != FOUR_RECEIPT_PRODUCTS
            || identity.expected_effective_as_of != "2026-08-26T20:42:43.353706Z"
            || identity.expected_effective_as_of_micros != 1_787_776_963_353_706
            || identity.fnv_offset_basis_hex != "cbf29ce484222325"
            || identity.fnv_prime_hex != "00000100000001b3"
            || identity.pool_include_delisted
            || identity.pool_permission_floor != "Full"
            || identity.methodology_kind != "none"
        {
            return Err(corpus_error("carrier identity contract is not canonical"));
        }
        if identity.stock_basic_holes != ["000022.SZ", "000043.SZ", "300114.SZ"] {
            return Err(corpus_error("carrier stock_basic hole authority drift"));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ReplayBindingV1 {
    key: String,
    value: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ReplayMarketInputV1 {
    market: String,
    frequency: String,
    dataset_key: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ReplaySourceDeclV1 {
    registration_ordinal: u64,
    source_key: String,
    kind: String,
    transport: String,
    root_locator_provenance: Option<String>,
    export_source_id_provenance_u64: Option<u64>,
    params: Vec<ReplayBindingV1>,
    rename: Vec<ReplayBindingV1>,
    derive: Vec<String>,
    capabilities: StableSourceCapabilitiesV1,
    source_descriptor_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ReplayPhysicalDatasetV1 {
    physical_dataset_ordinal: u64,
    dataset_key: String,
    source_key: String,
    frequency: String,
    family: String,
    partition_keys: Vec<String>,
    storage_key: String,
    dataset_registration_slot: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ReplayCompositeFieldV1 {
    field: String,
    member_dataset_key: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ReplayCompositeV1 {
    composite_ordinal: u64,
    dataset_key: String,
    frequency: String,
    rule_version: String,
    fields: Vec<ReplayCompositeFieldV1>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ReplayRuleDocumentV1 {
    relative_path: String,
    url: String,
    sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ReplayRuleCatalogV1 {
    catalog_ordinal: u64,
    name: String,
    root: String,
    format: String,
    relative_path: String,
    documents: Vec<ReplayRuleDocumentV1>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ReplayStartupConfigV1 {
    schema_version: String,
    raw_config_version: u32,
    scope: String,
    calendar_source: Option<String>,
    master_source: Option<String>,
    instruments: Vec<String>,
    routes: Vec<ReplayBindingV1>,
    market_inputs: Vec<ReplayMarketInputV1>,
    sources: Vec<ReplaySourceDeclV1>,
    physical_datasets: Vec<ReplayPhysicalDatasetV1>,
    composites: Vec<ReplayCompositeV1>,
    rule_catalogs: Vec<ReplayRuleCatalogV1>,
    source_roster_sha256: String,
    replay_startup_config_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StableSchemaMapEntryV1 {
    source_column: String,
    field: String,
    dtype: String,
    enum_values: Vec<String>,
    unit_from: Option<String>,
    tz_from: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StableSourceCapabilitiesV1 {
    capability_tags: Vec<String>,
    schema_map_entries: Vec<StableSchemaMapEntryV1>,
    derived_fields: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StableValueRangeV1 {
    min_f64_bits: Option<u64>,
    max_f64_bits: Option<u64>,
    max_violation_rate_f64_bits: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StableFieldSpecV1 {
    name: String,
    dtype: String,
    enum_values: Vec<String>,
    unit: String,
    range: Option<StableValueRangeV1>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StableCrossRuleV1 {
    kind: String,
    f64_bits: Option<u64>,
    text: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StableDataContractV1 {
    fields: Vec<StableFieldSpecV1>,
    timestamp_zone: String,
    timestamp_bar_endpoint: String,
    timestamp_precision: String,
    missing_three_state: bool,
    missing_max_consecutive: u64,
    missing_min_coverage_f64_bits: u64,
    cross_rules: Vec<StableCrossRuleV1>,
    default_trade_phases: Vec<String>,
    allow_auction: bool,
    allow_after_hours: bool,
    block_isolated: bool,
    frequency_source: String,
    aggregated_from: Option<String>,
    coverage_start_days: Option<u32>,
    coverage_end_days: Option<u32>,
    coverage_gaps: Vec<StableDateRangeV1>,
    rounding_method: String,
    rounding_digits: u8,
    supply_status: String,
    supply_since_micros: Option<u64>,
    day_price: String,
    limit_benchmark: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StableDateRangeV1 {
    start_days: u32,
    end_days: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StableDatasetDescriptorV1 {
    dataset_key: String,
    export_dataset_handle_provenance_u64: Option<u64>,
    export_storage_handle_provenance_u64: Option<u64>,
    source_key: String,
    storage_key: String,
    dataset_registration_slot: u64,
    name: String,
    market: String,
    asset_class: String,
    contract: StableDataContractV1,
    caliber_entries: Vec<ReplayBindingV1>,
    disclosure_ready_by: String,
    disclosure_pit_rule: String,
    frequency: String,
    stable_dataset_descriptor_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StableDataVersionV1 {
    dataset_key: String,
    schema_major: u32,
    schema_minor: u32,
    content_fingerprint: String,
    created_at_micros: u64,
    supersedes: Option<Box<StableDataVersionV1>>,
    stable_data_version_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StableQualityMarkV1 {
    rule: String,
    disposition: String,
    missing: Option<String>,
    source_key: String,
    at_micros: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StableCursorPositionV1 {
    kind: String,
    offset: Option<u64>,
    key_watermark: Option<String>,
    time_watermark_micros: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StableSyncReceiptV1 {
    receipt_data_version_sha256: String,
    marks: Vec<StableQualityMarkV1>,
    ordered_receipt_marks_sha256: String,
    cursor_source_key: String,
    cursor_dataset_key: String,
    position: StableCursorPositionV1,
    updated_at_micros: u64,
    stable_sync_receipt_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StableCalendarLineageV1 {
    source_name: String,
    market: String,
    kind: String,
    version: String,
    published_at_micros: u64,
    rule_schema: String,
    content_fingerprint: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StableMethodologyVersionV1 {
    kind: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StablePanelHeaderV1 {
    schema_version: String,
    market: String,
    frequency: String,
    fields: Vec<String>,
    field_authority_sha256: String,
    date_axis_logical_sha256: String,
    instrument_axis_logical_sha256: String,
    as_of_micros: u64,
    calendar: StableCalendarLineageV1,
    explicit_universe_fingerprint: String,
    participation_fingerprint: String,
    price_basis: String,
    methodology_version: StableMethodologyVersionV1,
    panel_fingerprint: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StablePoolContractV1 {
    /// Canonical unsigned-decimal text because TOML integers are signed i64
    /// and valid FNV InstrumentIds may exceed that range.
    instrument_ids: Vec<String>,
    include_delisted: bool,
    permission_floor: String,
    mask_fingerprint: String,
    contract_fingerprint: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SnapshotFileV1 {
    relative_path: String,
    byte_length: u64,
    sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SnapshotProductV1 {
    name: String,
    last_observed_at: String,
    last_observed_at_micros: u64,
    state_sha256: String,
    files: Vec<SnapshotFileV1>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SnapshotLedgerV1 {
    fetch_state_relative_path: String,
    fetch_state_sha256: String,
    effective_as_of_micros: u64,
    products: Vec<SnapshotProductV1>,
    five_product_ledger_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CarrierProductV1 {
    role: String,
    relative_path: String,
    schema_id: String,
    row_count: u64,
    byte_length: u64,
    byte_sha256: String,
    logical_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CarrierRunManifestV1 {
    schema_version: String,
    run_id: String,
    corpus_contract_sha256: String,
    code_manifest_sha256: String,
    query_contract_sha256: String,
    symbol_authority_sha256: String,
    participation_component_sha256: String,
    carrier_mask_fingerprint: String,
    root_locator_provenance: String,
    query: ExprCorpusQueryContract,
    budgets: ExprCorpusBudgets,
    ledger_before: SnapshotLedgerV1,
    ledger_after: SnapshotLedgerV1,
    replay_startup_config: ReplayStartupConfigV1,
    stable_dataset_descriptor: StableDatasetDescriptorV1,
    stable_data_version: StableDataVersionV1,
    stable_source_version: SourceVersion,
    stable_sync_receipt: StableSyncReceiptV1,
    stable_panel: StablePanelHeaderV1,
    pool_contract: StablePoolContractV1,
    products: Vec<CarrierProductV1>,
}

/// A fully validated carrier rebound through a fresh Data environment.
pub struct ExprCorpusCarrier {
    dataset: DatasetHandle,
    panel: Panel,
    participation_members: Vec<BTreeSet<InstrumentId>>,
    participation_fingerprint: String,
    participation_min_count: usize,
    symbol_authority_sha256: String,
    carrier_manifest_sha256: String,
    corpus_contract_sha256: String,
    code_manifest_sha256: String,
    query_contract_sha256: String,
    panel_version_sha256: String,
    budgets: ExprCorpusBudgets,
}

impl ExprCorpusCarrier {
    pub fn dataset(&self) -> DatasetHandle {
        self.dataset
    }

    pub fn panel(&self) -> &Panel {
        &self.panel
    }

    pub fn participation_members(&self) -> &[BTreeSet<InstrumentId>] {
        &self.participation_members
    }

    pub fn participation_fingerprint(&self) -> &str {
        &self.participation_fingerprint
    }

    pub fn participation_min_count(&self) -> usize {
        self.participation_min_count
    }

    pub fn symbol_authority_sha256(&self) -> &str {
        &self.symbol_authority_sha256
    }

    pub fn carrier_manifest_sha256(&self) -> &str {
        &self.carrier_manifest_sha256
    }

    pub fn corpus_contract_sha256(&self) -> &str {
        &self.corpus_contract_sha256
    }

    pub fn code_manifest_sha256(&self) -> &str {
        &self.code_manifest_sha256
    }

    pub fn query_contract_sha256(&self) -> &str {
        &self.query_contract_sha256
    }

    /// Existing Data-owned `PanelVersion::fingerprint`, exposed under the
    /// cross-language run-manifest name used by both oracle implementations.
    pub fn panel_version_sha256(&self) -> &str {
        &self.panel_version_sha256
    }

    pub fn budgets(&self) -> &ExprCorpusBudgets {
        &self.budgets
    }
}

pub(super) trait ExprCorpusEnvImpl {
    fn bind_expr_corpus_symbol_authority_impl(
        &mut self,
        authority: &[(String, u64)],
    ) -> Result<(), DataError>;
}

impl ExprCorpusEnvImpl for AssembledDataEnv {
    /// Bind the retrospective corpus symbol authority after assembly captured
    /// an empty physical supply scope and before any Pool observes the env.
    fn bind_expr_corpus_symbol_authority_impl(
        &mut self,
        authority: &[(String, u64)],
    ) -> Result<(), DataError> {
        for (source, _) in &self.sources {
            self.require_ordinary_source(source)?;
        }
        if self.expr_corpus_pool_constructed.load(Ordering::Acquire) {
            return Err(corpus_error(
                "expr corpus authority cannot be bound after Pool construction",
            ));
        }
        if !self.instruments.is_empty() || !self.symbol_ids.is_empty() {
            return Err(corpus_error(
                "expr corpus authority requires empty assembled instrument supply",
            ));
        }
        if authority.len() != 5_312 {
            return Err(corpus_error(format!(
                "expr corpus authority requires 5312 rows, got {}",
                authority.len()
            )));
        }
        let checked = verify_symbol_authority(authority)?;
        self.symbol_ids = checked;
        Ok(())
    }
}

fn stable_instrument_id_fvn1a(symbol: &str) -> u64 {
    let mut hash = 0xcbf29ce484222325u64;
    for byte in symbol.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

fn validate_canonical_symbol(symbol: &str) -> bool {
    let bytes = symbol.as_bytes();
    bytes.len() == 9
        && bytes[..6].iter().all(u8::is_ascii_digit)
        && bytes[6] == b'.'
        && matches!(&bytes[7..], b"SH" | b"SZ" | b"BJ")
}

fn verify_symbol_authority(
    authority: &[(String, u64)],
) -> Result<BTreeMap<u64, String>, DataError> {
    let mut symbols = HashSet::with_capacity(authority.len());
    let mut ids = BTreeMap::new();
    let mut previous = None;
    for (ordinal, (symbol, stored)) in authority.iter().enumerate() {
        if !validate_canonical_symbol(symbol) {
            return Err(corpus_error(format!(
                "authority row {ordinal} has noncanonical symbol {symbol:?}"
            )));
        }
        if !symbols.insert(symbol.as_str()) {
            return Err(corpus_error(format!("authority repeats symbol {symbol:?}")));
        }
        let independent = stable_instrument_id_fvn1a(symbol);
        let owner = crate::storage::sources::stable_instrument_id(symbol).as_u64();
        if independent != *stored || owner != *stored {
            return Err(corpus_error(format!(
                "authority id mismatch for {symbol:?}: stored {stored}, FNV {independent}, Data {owner}"
            )));
        }
        if previous.is_some_and(|prior| prior >= *stored) {
            return Err(corpus_error(
                "authority ids must be strictly increasing and unique",
            ));
        }
        previous = Some(*stored);
        if ids.insert(*stored, symbol.clone()).is_some() {
            return Err(corpus_error(format!("authority id collision at {stored}")));
        }
    }
    if ids
        .iter()
        .zip(authority)
        .any(|((id, symbol), (source_symbol, source_id))| {
            id != source_id || symbol.as_bytes() != source_symbol.as_bytes()
        })
    {
        return Err(corpus_error("authority reverse-map recovery failed"));
    }
    Ok(ids)
}

#[derive(Default)]
struct CanonicalBytes(Vec<u8>);

impl CanonicalBytes {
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

    fn lp(&mut self, value: &[u8]) {
        self.u64(value.len() as u64);
        self.0.extend_from_slice(value);
    }

    fn text(&mut self, value: &str) {
        self.lp(value.as_bytes());
    }

    fn option<T>(&mut self, value: Option<&T>, encode: impl FnOnce(&mut Self, &T)) {
        match value {
            None => self.u8(0),
            Some(value) => {
                self.u8(1);
                encode(self, value);
            }
        }
    }

    fn count(&mut self, value: usize) {
        self.u64(value as u64);
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn sha256_raw(text: &str) -> Result<[u8; 32], DataError> {
    if text.len() != 64
        || !text
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err(corpus_error(format!("noncanonical SHA-256 {text:?}")));
    }
    let mut out = [0u8; 32];
    for (index, pair) in text.as_bytes().chunks_exact(2).enumerate() {
        let hex = std::str::from_utf8(pair).expect("ASCII checked");
        out[index] = u8::from_str_radix(hex, 16)
            .map_err(|error| corpus_error(format!("invalid SHA-256 {text:?}: {error}")))?;
    }
    Ok(out)
}

fn hash_file(path: &Path) -> Result<(u64, String), DataError> {
    let mut file = File::open(path).map_err(|error| io_error("open hash input", error))?;
    let mut hasher = Sha256::new();
    let mut length = 0u64;
    let mut buffer = [0u8; 1024 * 1024];
    loop {
        let count = file
            .read(&mut buffer)
            .map_err(|error| io_error("read hash input", error))?;
        if count == 0 {
            break;
        }
        length = length
            .checked_add(count as u64)
            .ok_or_else(|| corpus_error("file length overflow"))?;
        hasher.update(&buffer[..count]);
    }
    Ok((length, format!("{:x}", hasher.finalize())))
}

fn parse_civil_date(value: &str) -> Result<Date, DataError> {
    let parsed = chrono::NaiveDate::parse_from_str(value, "%Y-%m-%d")
        .map_err(|error| corpus_error(format!("invalid civil date {value:?}: {error}")))?;
    Date::from_civil(
        chrono::Datelike::year(&parsed),
        chrono::Datelike::month(&parsed) as u8,
        chrono::Datelike::day(&parsed) as u8,
    )
    .ok_or_else(|| corpus_error(format!("invalid civil date {value:?}")))
}

fn parse_observed_at(value: &str) -> Result<Timestamp, DataError> {
    let parsed = NaiveDateTime::parse_from_str(value, "%Y%m%dT%H%M%S%fZ")
        .map_err(|error| corpus_error(format!("invalid last_observed_at {value:?}: {error}")))?;
    let micros = parsed.and_utc().timestamp_micros();
    if micros < 0 {
        return Err(corpus_error("last_observed_at precedes Unix epoch"));
    }
    Ok(Timestamp::from_micros(micros as u64))
}

fn capability_tag(value: &Capability) -> &'static str {
    match value {
        Capability::Stream => "Stream",
        Capability::BatchPull => "BatchPull",
        Capability::FileScan => "FileScan",
        Capability::ManualEntry => "ManualEntry",
    }
}

fn dtype_projection(value: &FieldDType) -> (String, Vec<String>) {
    match value {
        FieldDType::Price => ("Price".into(), vec![]),
        FieldDType::Volume => ("Volume".into(), vec![]),
        FieldDType::Amount => ("Amount".into(), vec![]),
        FieldDType::Ratio => ("Ratio".into(), vec![]),
        FieldDType::Count => ("Count".into(), vec![]),
        FieldDType::Text => ("Text".into(), vec![]),
        FieldDType::Enum(values) => ("Enum".into(), values.clone()),
    }
}

fn stable_capabilities(value: &SourceCapabilities) -> StableSourceCapabilitiesV1 {
    StableSourceCapabilitiesV1 {
        capability_tags: value
            .capabilities
            .iter()
            .map(capability_tag)
            .map(str::to_string)
            .collect(),
        schema_map_entries: value
            .schema_map
            .entries
            .iter()
            .map(|entry| {
                let (dtype, enum_values) = dtype_projection(&entry.dtype);
                StableSchemaMapEntryV1 {
                    source_column: entry.source_column.clone(),
                    field: entry.field.as_str().to_string(),
                    dtype,
                    enum_values,
                    unit_from: entry.unit_from.clone(),
                    tz_from: entry.tz_from.as_ref().map(|zone| match zone {
                        ZoneBasis::ExchangeLocal => "ExchangeLocal".to_string(),
                        ZoneBasis::Utc => "Utc".to_string(),
                    }),
                }
            })
            .collect(),
        derived_fields: value
            .derived_fields
            .iter()
            .map(|field| field.as_str().to_string())
            .collect(),
    }
}

fn asset_class_tag(value: &AssetClass) -> &'static str {
    match value {
        AssetClass::Equity => "equity",
        AssetClass::Future => "future",
        AssetClass::Bond => "bond",
        AssetClass::Option => "option",
        AssetClass::Fund => "fund",
        AssetClass::Macro => "macro",
        AssetClass::Alternative => "alternative",
    }
}

fn stable_data_contract(value: &DataContract) -> StableDataContractV1 {
    StableDataContractV1 {
        fields: value
            .fields
            .iter()
            .map(|field| {
                let (dtype, enum_values) = dtype_projection(&field.dtype);
                StableFieldSpecV1 {
                    name: field.name.as_str().to_string(),
                    dtype,
                    enum_values,
                    unit: field.unit.clone(),
                    range: field.range.as_ref().map(|range| StableValueRangeV1 {
                        min_f64_bits: range.min.map(f64::to_bits),
                        max_f64_bits: range.max.map(f64::to_bits),
                        max_violation_rate_f64_bits: range.max_violation_rate.to_bits(),
                    }),
                }
            })
            .collect(),
        timestamp_zone: match value.timestamp.zone {
            ZoneBasis::ExchangeLocal => "ExchangeLocal",
            ZoneBasis::Utc => "Utc",
        }
        .into(),
        timestamp_bar_endpoint: match value.timestamp.bar_endpoint {
            BarEndpoint::Open => "Open",
            BarEndpoint::Close => "Close",
        }
        .into(),
        timestamp_precision: match value.timestamp.precision {
            Precision::Second => "Second",
            Precision::Milli => "Milli",
            Precision::Micro => "Micro",
        }
        .into(),
        missing_three_state: value.missing.three_state,
        missing_max_consecutive: value.missing.max_consecutive_missing as u64,
        missing_min_coverage_f64_bits: value.missing.min_coverage.to_bits(),
        cross_rules: value
            .cross_rules
            .iter()
            .map(|rule| match rule {
                CrossRule::HighGeLow => StableCrossRuleV1 {
                    kind: "HighGeLow".into(),
                    f64_bits: None,
                    text: None,
                },
                CrossRule::VolumeImpliesPrice => StableCrossRuleV1 {
                    kind: "VolumeImpliesPrice".into(),
                    f64_bits: None,
                    text: None,
                },
                CrossRule::AdjRatioBound { max } => StableCrossRuleV1 {
                    kind: "AdjRatioBound".into(),
                    f64_bits: Some(max.to_bits()),
                    text: None,
                },
                CrossRule::Reconciliation { rule } => StableCrossRuleV1 {
                    kind: "Reconciliation".into(),
                    f64_bits: None,
                    text: Some(rule.clone()),
                },
                CrossRule::Temporal { monotonic } => StableCrossRuleV1 {
                    kind: "Temporal".into(),
                    f64_bits: None,
                    text: Some(
                        match monotonic {
                            Monotonicity::Strict => "Strict",
                            Monotonicity::NonDecreasing => "NonDecreasing",
                        }
                        .into(),
                    ),
                },
            })
            .collect(),
        default_trade_phases: value
            .bar_composition
            .default_components
            .iter()
            .map(|phase| format!("{phase:?}"))
            .collect(),
        allow_auction: value.bar_composition.allow_auction,
        allow_after_hours: value.bar_composition.allow_after_hours,
        block_isolated: value.bar_composition.block_isolated,
        frequency_source: match value.frequency_source {
            FrequencySource::Direct => "Direct",
            FrequencySource::Aggregated { .. } => "Aggregated",
        }
        .into(),
        aggregated_from: match value.frequency_source {
            FrequencySource::Direct => None,
            FrequencySource::Aggregated { from } => Some(catalog_frequency_label(from).to_string()),
        },
        coverage_start_days: value.coverage.start.map(|date| date.days()),
        coverage_end_days: value.coverage.end.map(|date| date.days()),
        coverage_gaps: value
            .coverage
            .gaps
            .iter()
            .map(|gap| StableDateRangeV1 {
                start_days: gap.start().days(),
                end_days: gap.end().days(),
            })
            .collect(),
        rounding_method: match value.rounding.method {
            RoundMethod::HalfUp => "HalfUp",
            RoundMethod::Truncate => "Truncate",
            RoundMethod::TickRound => "TickRound",
        }
        .into(),
        rounding_digits: value.rounding.digits,
        supply_status: match value.supply {
            SupplyStatus::Active => "Active",
            SupplyStatus::Deprecated { .. } => "Deprecated",
            SupplyStatus::Discontinued { .. } => "Discontinued",
        }
        .into(),
        supply_since_micros: match value.supply {
            SupplyStatus::Active => None,
            SupplyStatus::Deprecated { since } | SupplyStatus::Discontinued { since } => {
                Some(since.micros())
            }
        },
        day_price: match value.price_basis.day_price {
            DayPriceKind::Settlement => "Settlement",
            DayPriceKind::Close => "Close",
            DayPriceKind::Mid => "Mid",
        }
        .into(),
        limit_benchmark: match value.price_basis.limit_benchmark {
            LimitBenchmark::PrevClose => "PrevClose",
            LimitBenchmark::ExReference => "ExReference",
            LimitBenchmark::PrevSettlement => "PrevSettlement",
        }
        .into(),
    }
}

fn canonical_data_contract(bytes: &mut CanonicalBytes, value: &StableDataContractV1) {
    bytes.count(value.fields.len());
    for field in &value.fields {
        bytes.text(&field.name);
        bytes.text(&field.dtype);
        bytes.count(field.enum_values.len());
        for enum_value in &field.enum_values {
            bytes.text(enum_value);
        }
        bytes.text(&field.unit);
        bytes.option(field.range.as_ref(), |bytes, range| {
            bytes.option(range.min_f64_bits.as_ref(), |bytes, value| {
                bytes.u64(*value)
            });
            bytes.option(range.max_f64_bits.as_ref(), |bytes, value| {
                bytes.u64(*value)
            });
            bytes.u64(range.max_violation_rate_f64_bits);
        });
    }
    bytes.text(&value.timestamp_zone);
    bytes.text(&value.timestamp_bar_endpoint);
    bytes.text(&value.timestamp_precision);
    bytes.bool(value.missing_three_state);
    bytes.u64(value.missing_max_consecutive);
    bytes.u64(value.missing_min_coverage_f64_bits);
    bytes.count(value.cross_rules.len());
    for rule in &value.cross_rules {
        bytes.text(&rule.kind);
        bytes.option(rule.f64_bits.as_ref(), |bytes, value| bytes.u64(*value));
        bytes.option(rule.text.as_ref(), |bytes, value| bytes.text(value));
    }
    bytes.count(value.default_trade_phases.len());
    for phase in &value.default_trade_phases {
        bytes.text(phase);
    }
    bytes.bool(value.allow_auction);
    bytes.bool(value.allow_after_hours);
    bytes.bool(value.block_isolated);
    bytes.text(&value.frequency_source);
    bytes.option(value.aggregated_from.as_ref(), |bytes, value| {
        bytes.text(value)
    });
    bytes.option(value.coverage_start_days.as_ref(), |bytes, value| {
        bytes.u32(*value)
    });
    bytes.option(value.coverage_end_days.as_ref(), |bytes, value| {
        bytes.u32(*value)
    });
    bytes.count(value.coverage_gaps.len());
    for gap in &value.coverage_gaps {
        bytes.u32(gap.start_days);
        bytes.u32(gap.end_days);
    }
    bytes.text(&value.rounding_method);
    bytes.u8(value.rounding_digits);
    bytes.text(&value.supply_status);
    bytes.option(value.supply_since_micros.as_ref(), |bytes, value| {
        bytes.u64(*value)
    });
    bytes.text(&value.day_price);
    bytes.text(&value.limit_benchmark);
}

fn stable_descriptor_digest(value: &StableDatasetDescriptorV1) -> String {
    let mut bytes = CanonicalBytes::default();
    bytes.text(STABLE_DESCRIPTOR_DOMAIN);
    bytes.text(&value.dataset_key);
    bytes.text(&value.source_key);
    bytes.text(&value.storage_key);
    bytes.u64(value.dataset_registration_slot);
    bytes.text(&value.name);
    bytes.text(&value.market);
    bytes.text(&value.asset_class);
    canonical_data_contract(&mut bytes, &value.contract);
    bytes.count(value.caliber_entries.len());
    for entry in &value.caliber_entries {
        bytes.text(&entry.key);
        bytes.text(&entry.value);
    }
    bytes.text(&value.disclosure_ready_by);
    bytes.text(&value.disclosure_pit_rule);
    bytes.text(&value.frequency);
    sha256_hex(&bytes.0)
}

fn stable_descriptor_from_runtime(
    descriptor: &DatasetDescriptor,
    dataset_key: &str,
    source_key: &str,
    storage_key: &str,
    slot: u64,
    dataset: DatasetHandle,
) -> StableDatasetDescriptorV1 {
    let mut stable = StableDatasetDescriptorV1 {
        dataset_key: dataset_key.into(),
        export_dataset_handle_provenance_u64: Some(dataset.0),
        export_storage_handle_provenance_u64: Some(descriptor.storage.0),
        source_key: source_key.into(),
        storage_key: storage_key.into(),
        dataset_registration_slot: slot,
        name: descriptor.name.clone(),
        market: descriptor.market.clone(),
        asset_class: asset_class_tag(&descriptor.asset_class).into(),
        contract: stable_data_contract(&descriptor.contract),
        caliber_entries: descriptor
            .caliber
            .entries
            .iter()
            .map(|(key, value)| ReplayBindingV1 {
                key: key.clone(),
                value: value.clone(),
            })
            .collect(),
        disclosure_ready_by: descriptor.disclosure.ready_by.clone(),
        disclosure_pit_rule: match descriptor.disclosure.pit_rule {
            PitRule::EarliestKnowable => "EarliestKnowable",
            PitRule::DisclosureChain => "DisclosureChain",
        }
        .into(),
        frequency: catalog_frequency_label(descriptor.frequency).into(),
        stable_dataset_descriptor_sha256: String::new(),
    };
    stable.stable_dataset_descriptor_sha256 = stable_descriptor_digest(&stable);
    stable
}

fn verify_runtime_descriptor(
    stable: &StableDatasetDescriptorV1,
    descriptor: &DatasetDescriptor,
    dataset: DatasetHandle,
    source: SourceId,
    storage: StorageHandle,
) -> Result<(), DataError> {
    if stable.stable_dataset_descriptor_sha256 != stable_descriptor_digest(stable)
        || stable.name != stable.dataset_key
        || stable.source_key.is_empty()
        || stable.storage_key != stable.dataset_key
        || descriptor.source != source
        || descriptor.storage != storage
    {
        return Err(corpus_error(
            "stable/runtime DatasetDescriptor binding mismatch",
        ));
    }
    let projected = stable_descriptor_from_runtime(
        descriptor,
        &stable.dataset_key,
        &stable.source_key,
        &stable.storage_key,
        stable.dataset_registration_slot,
        dataset,
    );
    if projected.stable_dataset_descriptor_sha256 != stable.stable_dataset_descriptor_sha256 {
        return Err(corpus_error(
            "runtime DatasetDescriptor semantic projection mismatch",
        ));
    }
    Ok(())
}

fn canonical_capabilities(bytes: &mut CanonicalBytes, value: &StableSourceCapabilitiesV1) {
    bytes.count(value.capability_tags.len());
    for tag in &value.capability_tags {
        bytes.text(tag);
    }
    bytes.count(value.schema_map_entries.len());
    for entry in &value.schema_map_entries {
        bytes.text(&entry.source_column);
        bytes.text(&entry.field);
        bytes.text(&entry.dtype);
        bytes.count(entry.enum_values.len());
        for enum_value in &entry.enum_values {
            bytes.text(enum_value);
        }
        bytes.option(entry.unit_from.as_ref(), |bytes, value| bytes.text(value));
        bytes.option(entry.tz_from.as_ref(), |bytes, value| bytes.text(value));
    }
    bytes.count(value.derived_fields.len());
    for field in &value.derived_fields {
        bytes.text(field);
    }
}

fn canonical_source_descriptor(value: &ReplaySourceDeclV1) -> Vec<u8> {
    let mut bytes = CanonicalBytes::default();
    bytes.text(SOURCE_DESCRIPTOR_DOMAIN);
    bytes.u64(value.registration_ordinal);
    bytes.text(&value.source_key);
    bytes.text(&value.kind);
    bytes.text(&value.transport);
    bytes.count(value.params.len());
    for entry in &value.params {
        bytes.text(&entry.key);
        bytes.text(&entry.value);
    }
    bytes.count(value.rename.len());
    for entry in &value.rename {
        bytes.text(&entry.key);
        bytes.text(&entry.value);
    }
    bytes.count(value.derive.len());
    for field in &value.derive {
        bytes.text(field);
    }
    canonical_capabilities(&mut bytes, &value.capabilities);
    bytes.0
}

fn source_roster_digest(sources: &[ReplaySourceDeclV1]) -> Result<String, DataError> {
    let mut bytes = CanonicalBytes::default();
    bytes.text(SOURCE_ROSTER_DOMAIN);
    bytes.count(sources.len());
    for source in sources {
        let digest = sha256_hex(&canonical_source_descriptor(source));
        if source.source_descriptor_sha256 != digest {
            return Err(corpus_error(format!(
                "stable source descriptor digest mismatch for {:?}",
                source.source_key
            )));
        }
        bytes.0.extend_from_slice(&sha256_raw(&digest)?);
    }
    Ok(sha256_hex(&bytes.0))
}

fn canonical_replay_config(value: &ReplayStartupConfigV1) -> Vec<u8> {
    let mut bytes = CanonicalBytes::default();
    bytes.text(REPLAY_CONFIG_DOMAIN);
    bytes.u32(value.raw_config_version);
    bytes.text(&value.scope);
    bytes.option(value.calendar_source.as_ref(), |bytes, value| {
        bytes.text(value)
    });
    bytes.option(value.master_source.as_ref(), |bytes, value| {
        bytes.text(value)
    });
    bytes.count(value.instruments.len());
    for instrument in &value.instruments {
        bytes.text(instrument);
    }
    bytes.count(value.routes.len());
    for route in &value.routes {
        bytes.text(&route.key);
        bytes.text(&route.value);
    }
    bytes.count(value.market_inputs.len());
    for binding in &value.market_inputs {
        bytes.text(&binding.market);
        bytes.text(&binding.frequency);
        bytes.text(&binding.dataset_key);
    }
    bytes.count(value.sources.len());
    for source in &value.sources {
        bytes
            .0
            .extend_from_slice(&canonical_source_descriptor(source));
        if source.kind == "tushare" {
            bytes.text(ROOT_LOCATOR_TAG);
        }
    }
    bytes.count(value.physical_datasets.len());
    for dataset in &value.physical_datasets {
        bytes.u64(dataset.physical_dataset_ordinal);
        bytes.text(&dataset.dataset_key);
        bytes.text(&dataset.source_key);
        bytes.text(&dataset.frequency);
        bytes.text(&dataset.family);
        bytes.count(dataset.partition_keys.len());
        for key in &dataset.partition_keys {
            bytes.text(key);
        }
        bytes.text(&dataset.storage_key);
        bytes.u64(dataset.dataset_registration_slot);
    }
    bytes.count(value.composites.len());
    for composite in &value.composites {
        bytes.u64(composite.composite_ordinal);
        bytes.text(&composite.dataset_key);
        bytes.text(&composite.frequency);
        bytes.text(&composite.rule_version);
        bytes.count(composite.fields.len());
        for field in &composite.fields {
            bytes.text(&field.field);
            bytes.text(&field.member_dataset_key);
        }
    }
    bytes.count(value.rule_catalogs.len());
    for catalog in &value.rule_catalogs {
        bytes.u64(catalog.catalog_ordinal);
        bytes.text(&catalog.name);
        bytes.text(&catalog.root);
        bytes.text(&catalog.format);
        bytes.text(&catalog.relative_path);
        bytes.count(catalog.documents.len());
        for document in &catalog.documents {
            bytes.text(&document.relative_path);
            bytes.text(&document.url);
            bytes.text(&document.sha256);
        }
    }
    bytes.0
}

fn validate_replay_config(value: &ReplayStartupConfigV1) -> Result<(), DataError> {
    if value.schema_version != REPLAY_CONFIG_DOMAIN
        || value.raw_config_version != 1
        || value.scope != "research"
        || !value.instruments.is_empty()
    {
        return Err(corpus_error("replay StartupConfig header is invalid"));
    }
    require_sorted_unique(
        &value.sources,
        |row| row.source_key.as_bytes(),
        "source roster",
    )?;
    require_sorted_unique(
        &value.physical_datasets,
        |row| row.dataset_key.as_bytes(),
        "physical dataset roster",
    )?;
    require_sorted_unique(
        &value.composites,
        |row| row.dataset_key.as_bytes(),
        "composite roster",
    )?;
    require_sorted_unique(
        &value.rule_catalogs,
        |row| row.name.as_bytes(),
        "rule catalogs",
    )?;
    require_sorted_unique(&value.routes, |row| row.key.as_bytes(), "route map")?;
    if !value.market_inputs.windows(2).all(|pair| {
        (
            pair[0].market.as_bytes(),
            pair[0].frequency.as_bytes(),
            pair[0].dataset_key.as_bytes(),
        ) < (
            pair[1].market.as_bytes(),
            pair[1].frequency.as_bytes(),
            pair[1].dataset_key.as_bytes(),
        )
    }) {
        return Err(corpus_error(
            "market inputs must be strictly canonical-order unique",
        ));
    }
    for (index, source) in value.sources.iter().enumerate() {
        if source.registration_ordinal != index as u64 {
            return Err(corpus_error("source registration ordinal gap"));
        }
        require_sorted_unique(&source.params, |row| row.key.as_bytes(), "source params")?;
        require_sorted_unique(&source.rename, |row| row.key.as_bytes(), "source rename")?;
        let expected_transport = match source.kind.as_str() {
            "clickhouse" => "BatchPull",
            "parquet" | "csv" | "tushare" => "FileScan",
            other => return Err(corpus_error(format!("unknown source kind {other:?}"))),
        };
        if source.transport != expected_transport {
            return Err(corpus_error(format!(
                "source {:?} kind/transport mismatch",
                source.source_key
            )));
        }
        let allowed_params: &[&str] = match source.kind.as_str() {
            "clickhouse" => &["host", "port", "database", "table"],
            "parquet" | "csv" => &["root"],
            "tushare" => &[],
            _ => unreachable!("source kind checked"),
        };
        if source
            .params
            .iter()
            .any(|entry| !allowed_params.contains(&entry.key.as_str()))
        {
            return Err(corpus_error(format!(
                "source {:?} contains a noncanonical parameter",
                source.source_key
            )));
        }
        if source.kind == "tushare" {
            let root = source
                .root_locator_provenance
                .as_deref()
                .ok_or_else(|| corpus_error("TuShare source has no root locator provenance"))?;
            if !Path::new(root).is_absolute() {
                return Err(corpus_error("TuShare source root locator must be absolute"));
            }
        } else if source.root_locator_provenance.is_some() {
            return Err(corpus_error(
                "only a TuShare source may carry root locator provenance",
            ));
        }
        let mut derives = HashSet::new();
        if source
            .derive
            .iter()
            .any(|field| !derives.insert(field.as_str()))
        {
            return Err(corpus_error("source derive vector contains a duplicate"));
        }
        let mut capability_tags = HashSet::new();
        if source.capabilities.capability_tags.iter().any(|tag| {
            !matches!(
                tag.as_str(),
                "Stream" | "BatchPull" | "FileScan" | "ManualEntry"
            ) || !capability_tags.insert(tag.as_str())
        }) {
            return Err(corpus_error(
                "source capability vocabulary/order is invalid",
            ));
        }
        for entry in &source.capabilities.schema_map_entries {
            if !matches!(
                entry.dtype.as_str(),
                "Price" | "Volume" | "Amount" | "Ratio" | "Count" | "Text" | "Enum"
            ) || !matches!(
                entry.tz_from.as_deref(),
                None | Some("ExchangeLocal") | Some("Utc")
            ) || (entry.dtype == "Enum") != !entry.enum_values.is_empty()
            {
                return Err(corpus_error("source schema-map vocabulary is invalid"));
            }
        }
        if sha256_hex(&canonical_source_descriptor(source)) != source.source_descriptor_sha256 {
            return Err(corpus_error("stable source descriptor digest mismatch"));
        }
    }
    for (index, dataset) in value.physical_datasets.iter().enumerate() {
        if dataset.physical_dataset_ordinal != index as u64
            || dataset.dataset_registration_slot != (index + 1) as u64
            || dataset.storage_key != dataset.dataset_key
        {
            return Err(corpus_error(
                "physical dataset storage/ordinal law mismatch",
            ));
        }
        let mut partition_keys = HashSet::new();
        if dataset
            .partition_keys
            .iter()
            .any(|key| !partition_keys.insert(key.as_str()))
        {
            return Err(corpus_error("physical dataset repeats a partition key"));
        }
        match dataset.family.as_str() {
            "bar" => {
                parse_frequency(&dataset.frequency)?;
            }
            "tick" if dataset.frequency == "tick" && dataset.partition_keys.is_empty() => {}
            other => {
                return Err(corpus_error(format!(
                    "invalid physical dataset family/frequency {other:?}/{:?}",
                    dataset.frequency
                )));
            }
        }
    }
    for (index, composite) in value.composites.iter().enumerate() {
        if composite.composite_ordinal != index as u64 {
            return Err(corpus_error("composite ordinal gap"));
        }
        parse_frequency(&composite.frequency)?;
        require_sorted_unique(
            &composite.fields,
            |row| row.field.as_bytes(),
            "composite field map",
        )?;
        if composite.fields.is_empty() {
            return Err(corpus_error("composite field map is empty"));
        }
    }
    for (index, catalog) in value.rule_catalogs.iter().enumerate() {
        if catalog.catalog_ordinal != index as u64
            || catalog.name.trim().is_empty()
            || catalog.root.trim().is_empty()
            || catalog.format != "alfars-cn-cash-equity-rules-v1"
        {
            return Err(corpus_error("rule catalog header/ordinal is invalid"));
        }
        if !catalog.documents.windows(2).all(|pair| {
            (
                pair[0].relative_path.as_bytes(),
                pair[0].url.as_bytes(),
                pair[0].sha256.as_bytes(),
            ) < (
                pair[1].relative_path.as_bytes(),
                pair[1].url.as_bytes(),
                pair[1].sha256.as_bytes(),
            )
        }) {
            return Err(corpus_error(
                "rule documents must be strictly canonical-order unique",
            ));
        }
        let mut urls = HashSet::new();
        let mut digests = HashSet::new();
        for document in &catalog.documents {
            sha256_raw(&document.sha256)?;
            if document.url.trim().is_empty()
                || !urls.insert(document.url.as_str())
                || !digests.insert(document.sha256.as_str())
            {
                return Err(corpus_error("rule catalog contains a duplicate document"));
            }
        }
    }
    if source_roster_digest(&value.sources)? != value.source_roster_sha256
        || sha256_hex(&canonical_replay_config(value)) != value.replay_startup_config_sha256
    {
        return Err(corpus_error("replay StartupConfig digest mismatch"));
    }
    let sources: HashSet<&str> = value
        .sources
        .iter()
        .map(|row| row.source_key.as_str())
        .collect();
    let physical_datasets: HashSet<&str> = value
        .physical_datasets
        .iter()
        .map(|row| row.dataset_key.as_str())
        .collect();
    if value
        .composites
        .iter()
        .any(|row| physical_datasets.contains(row.dataset_key.as_str()))
    {
        return Err(corpus_error("physical/composite dataset keys overlap"));
    }
    let datasets: HashSet<&str> = physical_datasets
        .iter()
        .copied()
        .chain(value.composites.iter().map(|row| row.dataset_key.as_str()))
        .collect();
    if value
        .calendar_source
        .as_deref()
        .is_some_and(|key| !sources.contains(key))
        || value
            .master_source
            .as_deref()
            .is_some_and(|key| !sources.contains(key))
        || value
            .physical_datasets
            .iter()
            .any(|row| !sources.contains(row.source_key.as_str()))
        || value
            .routes
            .iter()
            .any(|row| !datasets.contains(row.value.as_str()))
        || value
            .market_inputs
            .iter()
            .any(|row| !datasets.contains(row.dataset_key.as_str()))
        || value.composites.iter().any(|row| {
            row.fields
                .iter()
                .any(|field| !datasets.contains(field.member_dataset_key.as_str()))
        })
    {
        return Err(corpus_error(
            "replay StartupConfig contains an unresolved foreign key",
        ));
    }
    Ok(())
}

fn require_sorted_unique<T>(
    values: &[T],
    key: impl Fn(&T) -> &[u8],
    label: &str,
) -> Result<(), DataError> {
    if !values.windows(2).all(|pair| key(&pair[0]) < key(&pair[1])) {
        return Err(corpus_error(format!(
            "{label} must be strictly raw-byte sorted and unique"
        )));
    }
    Ok(())
}

fn replay_startup_config(value: &ReplayStartupConfigV1) -> Result<StartupConfig, DataError> {
    validate_replay_config(value)?;
    let sources = value
        .sources
        .iter()
        .map(|source| {
            let kind = match source.kind.as_str() {
                "clickhouse" => SourceKind::ClickHouse,
                "parquet" => SourceKind::Parquet,
                "csv" => SourceKind::Csv,
                "tushare" => SourceKind::Tushare,
                other => return Err(corpus_error(format!("unknown source kind {other:?}"))),
            };
            let transport = match source.transport.as_str() {
                "Stream" => Capability::Stream,
                "BatchPull" => Capability::BatchPull,
                "FileScan" => Capability::FileScan,
                "ManualEntry" => Capability::ManualEntry,
                other => return Err(corpus_error(format!("unknown source transport {other:?}"))),
            };
            let mut params: HashMap<String, String> = source
                .params
                .iter()
                .map(|entry| (entry.key.clone(), entry.value.clone()))
                .collect();
            if kind == SourceKind::Tushare {
                let root = source.root_locator_provenance.clone().ok_or_else(|| {
                    corpus_error("TuShare replay source is missing root locator provenance")
                })?;
                if params.insert("root".into(), root).is_some() {
                    return Err(corpus_error("TuShare non-locator params contain root"));
                }
            } else if source.root_locator_provenance.is_some() {
                return Err(corpus_error(
                    "non-TuShare source carries root locator provenance",
                ));
            }
            Ok(SourceDecl {
                name: source.source_key.clone(),
                kind,
                transport,
                params,
                rename: source
                    .rename
                    .iter()
                    .map(|entry| (entry.key.clone(), entry.value.clone()))
                    .collect(),
                derive: source.derive.clone(),
            })
        })
        .collect::<Result<Vec<_>, DataError>>()?;
    let datasets = value
        .physical_datasets
        .iter()
        .map(|dataset| {
            let family = match dataset.family.as_str() {
                "bar" => DatasetFamily::Bar(parse_frequency(&dataset.frequency)?),
                "tick" if dataset.frequency == "tick" => DatasetFamily::Tick,
                other => {
                    return Err(corpus_error(format!(
                        "unknown physical dataset family {other:?}"
                    )));
                }
            };
            Ok(DatasetDecl {
                name: dataset.dataset_key.clone(),
                source: dataset.source_key.clone(),
                frequency: match family {
                    DatasetFamily::Bar(frequency) => frequency,
                    DatasetFamily::Tick => Frequency::D1,
                },
                family,
                partition_keys: dataset.partition_keys.clone(),
            })
        })
        .collect::<Result<Vec<_>, DataError>>()?;
    let composites = value
        .composites
        .iter()
        .map(|composite| {
            Ok(CompositeDecl {
                name: composite.dataset_key.clone(),
                frequency: parse_frequency(&composite.frequency)?,
                rule_version: composite.rule_version.clone(),
                fields: composite
                    .fields
                    .iter()
                    .map(|field| (field.field.clone(), field.member_dataset_key.clone()))
                    .collect(),
            })
        })
        .collect::<Result<Vec<_>, DataError>>()?;
    let market_inputs = value
        .market_inputs
        .iter()
        .map(|binding| {
            Ok(MarketInputBinding::new_for_expr_corpus(
                binding.market.clone(),
                parse_frequency(&binding.frequency)?,
                binding.dataset_key.clone(),
            ))
        })
        .collect::<Result<Vec<_>, DataError>>()?;
    let rule_catalogs = value
        .rule_catalogs
        .iter()
        .map(|catalog| RuleCatalogBinding {
            name: catalog.name.clone(),
            root: catalog.root.clone(),
            format: catalog.format.clone(),
            relative_path: catalog.relative_path.clone(),
            documents: catalog
                .documents
                .iter()
                .map(|document| RuleDocumentBinding {
                    url: document.url.clone(),
                    sha256: document.sha256.clone(),
                    relative_path: document.relative_path.clone(),
                })
                .collect(),
        })
        .collect();
    Ok(StartupConfig {
        scope: value.scope.clone(),
        calendar_source: value.calendar_source.clone(),
        instruments: vec![],
        master_source: value.master_source.clone(),
        routes: value
            .routes
            .iter()
            .map(|entry| (entry.key.clone(), entry.value.clone()))
            .collect(),
        market_inputs,
        sources,
        datasets,
        composites,
        rule_catalogs,
    })
}

fn parse_frequency(value: &str) -> Result<Frequency, DataError> {
    frequency_from_catalog_label(value).ok_or_else(|| DataError::UnsupportedFrequency {
        reference: value.to_string(),
    })
}

fn stable_data_version_digest(value: &StableDataVersionV1) -> Result<String, DataError> {
    fn encode_node(bytes: &mut CanonicalBytes, value: &StableDataVersionV1) {
        bytes.text(&value.dataset_key);
        bytes.u32(value.schema_major);
        bytes.u32(value.schema_minor);
        bytes.text(&value.content_fingerprint);
        bytes.u64(value.created_at_micros);
        bytes.option(value.supersedes.as_deref(), encode_node);
    }
    let mut bytes = CanonicalBytes::default();
    bytes.text(DATA_VERSION_DOMAIN);
    encode_node(&mut bytes, value);
    Ok(sha256_hex(&bytes.0))
}

fn stable_data_version_from_runtime(
    version: &DataVersion,
    dataset_key: &str,
) -> Result<StableDataVersionV1, DataError> {
    let supersedes = version
        .supersedes
        .as_deref()
        .map(|previous| stable_data_version_from_runtime(previous, dataset_key).map(Box::new))
        .transpose()?;
    let mut stable = StableDataVersionV1 {
        dataset_key: dataset_key.to_string(),
        schema_major: version.schema.major,
        schema_minor: version.schema.minor,
        content_fingerprint: version.fingerprint.clone(),
        created_at_micros: version.created_at.micros(),
        supersedes,
        stable_data_version_sha256: String::new(),
    };
    stable.stable_data_version_sha256 = stable_data_version_digest(&stable)?;
    Ok(stable)
}

fn stable_data_version_into_runtime(
    value: &StableDataVersionV1,
    dataset: DatasetHandle,
    dataset_key: &str,
) -> Result<DataVersion, DataError> {
    if value.dataset_key != dataset_key
        || stable_data_version_digest(value)? != value.stable_data_version_sha256
    {
        return Err(corpus_error("stable DataVersion identity mismatch"));
    }
    Ok(DataVersion {
        dataset,
        schema: SchemaVersion {
            major: value.schema_major,
            minor: value.schema_minor,
        },
        fingerprint: value.content_fingerprint.clone(),
        created_at: Timestamp::from_micros(value.created_at_micros),
        supersedes: value
            .supersedes
            .as_deref()
            .map(|previous| stable_data_version_into_runtime(previous, dataset, dataset_key))
            .transpose()?
            .map(Box::new),
    })
}

fn disposition_tag(value: &Disposition) -> (&'static str, u8) {
    match value {
        Disposition::Pass => ("Pass", 0),
        Disposition::Repaired => ("Repaired", 1),
        Disposition::Rejected => ("Rejected", 2),
        Disposition::Downgraded => ("Downgraded", 3),
    }
}

fn missing_tag(value: Option<&MissingReason>) -> Result<(Option<&'static str>, u8), DataError> {
    Ok(match value {
        None => (None, 0),
        Some(MissingReason::Missing) => (Some("Missing"), 1),
        Some(MissingReason::NotTradable) => (Some("NotTradable"), 2),
        Some(MissingReason::Zero) => (Some("Zero"), 3),
        Some(MissingReason::NotInUniverse) => (Some("NotInUniverse"), 4),
    })
}

fn stable_marks_digest(marks: &[StableQualityMarkV1]) -> Result<String, DataError> {
    let mut bytes = CanonicalBytes::default();
    bytes.text(RECEIPT_MARKS_DOMAIN);
    bytes.count(marks.len());
    for mark in marks {
        bytes.text(&mark.rule);
        bytes.u8(match mark.disposition.as_str() {
            "Pass" => 0,
            "Repaired" => 1,
            "Rejected" => 2,
            "Downgraded" => 3,
            other => return Err(corpus_error(format!("unknown disposition {other:?}"))),
        });
        bytes.u8(match mark.missing.as_deref() {
            None => 0,
            Some("Missing") => 1,
            Some("NotTradable") => 2,
            Some("Zero") => 3,
            Some("NotInUniverse") => 4,
            Some(other) => return Err(corpus_error(format!("unknown missing reason {other:?}"))),
        });
        bytes.text(&mark.source_key);
        bytes.u64(mark.at_micros);
    }
    Ok(sha256_hex(&bytes.0))
}

fn stable_receipt_digest(value: &StableSyncReceiptV1) -> Result<String, DataError> {
    let mut bytes = CanonicalBytes::default();
    bytes.text(RECEIPT_DOMAIN);
    bytes.lp(&sha256_raw(&value.receipt_data_version_sha256)?);
    bytes.lp(&sha256_raw(&value.ordered_receipt_marks_sha256)?);
    bytes.text(&value.cursor_source_key);
    bytes.text(&value.cursor_dataset_key);
    match value.position.kind.as_str() {
        "offset" => {
            if value.position.key_watermark.is_some()
                || value.position.time_watermark_micros.is_some()
            {
                return Err(corpus_error("offset cursor carries another tag payload"));
            }
            bytes.u8(0);
            bytes.u64(
                value
                    .position
                    .offset
                    .ok_or_else(|| corpus_error("offset cursor payload is missing"))?,
            );
        }
        "key_watermark" => {
            if value.position.offset.is_some() || value.position.time_watermark_micros.is_some() {
                return Err(corpus_error("key cursor carries another tag payload"));
            }
            bytes.u8(1);
            bytes.text(
                value
                    .position
                    .key_watermark
                    .as_deref()
                    .ok_or_else(|| corpus_error("key cursor payload is missing"))?,
            );
        }
        "time_watermark" => {
            if value.position.offset.is_some() || value.position.key_watermark.is_some() {
                return Err(corpus_error("time cursor carries another tag payload"));
            }
            bytes.u8(2);
            bytes.u64(
                value
                    .position
                    .time_watermark_micros
                    .ok_or_else(|| corpus_error("time cursor payload is missing"))?,
            );
        }
        other => return Err(corpus_error(format!("unknown cursor position {other:?}"))),
    }
    bytes.u64(value.updated_at_micros);
    Ok(sha256_hex(&bytes.0))
}

fn stable_receipt_from_runtime(
    receipt: &SyncReceipt,
    source_key: &str,
    dataset_key: &str,
    stable_version: &StableDataVersionV1,
) -> Result<StableSyncReceiptV1, DataError> {
    let marks = receipt
        .receipt
        .marks
        .iter()
        .map(|mark| {
            let (disposition, _) = disposition_tag(&mark.disposition);
            let (missing, _) = missing_tag(mark.missing.as_ref())?;
            Ok(StableQualityMarkV1 {
                rule: mark.rule.clone(),
                disposition: disposition.into(),
                missing: missing.map(str::to_string),
                source_key: source_key.into(),
                at_micros: mark.at.micros(),
            })
        })
        .collect::<Result<Vec<_>, DataError>>()?;
    let marks_digest = stable_marks_digest(&marks)?;
    let position = match &receipt.cursor.position {
        CursorPosition::Offset(offset) => StableCursorPositionV1 {
            kind: "offset".into(),
            offset: Some(*offset),
            key_watermark: None,
            time_watermark_micros: None,
        },
        CursorPosition::KeyWatermark(key) => StableCursorPositionV1 {
            kind: "key_watermark".into(),
            offset: None,
            key_watermark: Some(key.clone()),
            time_watermark_micros: None,
        },
        CursorPosition::TimeWatermark(timestamp) => StableCursorPositionV1 {
            kind: "time_watermark".into(),
            offset: None,
            key_watermark: None,
            time_watermark_micros: Some(timestamp.micros()),
        },
    };
    let mut stable = StableSyncReceiptV1 {
        receipt_data_version_sha256: stable_version.stable_data_version_sha256.clone(),
        marks,
        ordered_receipt_marks_sha256: marks_digest,
        cursor_source_key: source_key.into(),
        cursor_dataset_key: dataset_key.into(),
        position,
        updated_at_micros: receipt.cursor.updated_at.micros(),
        stable_sync_receipt_sha256: String::new(),
    };
    stable.stable_sync_receipt_sha256 = stable_receipt_digest(&stable)?;
    Ok(stable)
}

fn stable_receipt_into_runtime(
    value: &StableSyncReceiptV1,
    version: DataVersion,
    source: SourceId,
    source_key: &str,
    dataset: DatasetHandle,
    dataset_key: &str,
) -> Result<SyncReceipt, DataError> {
    if value.cursor_source_key != source_key
        || value.cursor_dataset_key != dataset_key
        || value.receipt_data_version_sha256
            != stable_data_version_from_runtime(&version, dataset_key)?.stable_data_version_sha256
        || stable_marks_digest(&value.marks)? != value.ordered_receipt_marks_sha256
        || stable_receipt_digest(value)? != value.stable_sync_receipt_sha256
        || value.marks.iter().any(|mark| mark.source_key != source_key)
    {
        return Err(corpus_error("stable SyncReceipt identity mismatch"));
    }
    let marks = value
        .marks
        .iter()
        .map(|mark| {
            Ok(QualityMark {
                rule: mark.rule.clone(),
                disposition: match mark.disposition.as_str() {
                    "Pass" => Disposition::Pass,
                    "Repaired" => Disposition::Repaired,
                    "Rejected" => Disposition::Rejected,
                    "Downgraded" => Disposition::Downgraded,
                    other => return Err(corpus_error(format!("unknown disposition {other:?}"))),
                },
                missing: match mark.missing.as_deref() {
                    None => None,
                    Some("Missing") => Some(MissingReason::Missing),
                    Some("NotTradable") => Some(MissingReason::NotTradable),
                    Some("Zero") => Some(MissingReason::Zero),
                    Some("NotInUniverse") => Some(MissingReason::NotInUniverse),
                    Some(other) => return Err(corpus_error(format!("unknown missing {other:?}"))),
                },
                source,
                at: Timestamp::from_micros(mark.at_micros),
            })
        })
        .collect::<Result<Vec<_>, DataError>>()?;
    let position = match value.position.kind.as_str() {
        "offset" => CursorPosition::Offset(
            value
                .position
                .offset
                .ok_or_else(|| corpus_error("missing offset"))?,
        ),
        "key_watermark" => CursorPosition::KeyWatermark(
            value
                .position
                .key_watermark
                .clone()
                .ok_or_else(|| corpus_error("missing key watermark"))?,
        ),
        "time_watermark" => CursorPosition::TimeWatermark(Timestamp::from_micros(
            value
                .position
                .time_watermark_micros
                .ok_or_else(|| corpus_error("missing time watermark"))?,
        )),
        other => return Err(corpus_error(format!("unknown cursor position {other:?}"))),
    };
    Ok(SyncReceipt {
        receipt: IngestReceipt { version, marks },
        cursor: SyncCursor {
            source,
            dataset,
            position,
            updated_at: Timestamp::from_micros(value.updated_at_micros),
        },
    })
}

fn participation_component(owner: &str, expected_count: usize) -> Result<[u8; 32], DataError> {
    let prefix = format!("n={expected_count}:h=");
    let hex = owner
        .strip_prefix(&prefix)
        .ok_or_else(|| corpus_error("participation owner count/grammar mismatch"))?;
    sha256_raw(hex)
}

fn carrier_mask_fingerprint(
    ledger_sha256: &str,
    participation_owner: &str,
    symbol_authority_sha256: &str,
    query_contract_sha256: &str,
    calendar_lineage_sha256: &str,
) -> Result<String, DataError> {
    let component = participation_component(participation_owner, 1_699)?;
    let mut bytes = CanonicalBytes::default();
    bytes.text(CARRIER_MASK_DOMAIN);
    bytes.lp(&sha256_raw(ledger_sha256)?);
    bytes.text("cap_top(4000);excludes=[];min_count=0");
    bytes.lp(&component);
    bytes.lp(&sha256_raw(symbol_authority_sha256)?);
    bytes.lp(&sha256_raw(query_contract_sha256)?);
    bytes.lp(&sha256_raw(calendar_lineage_sha256)?);
    Ok(format!(
        "carrier_mask_fingerprint_v1:{}",
        sha256_hex(&bytes.0)
    ))
}

fn validate_source_version_chain(
    source: &SourceVersion,
    version: &StableDataVersionV1,
) -> Result<(), DataError> {
    let mut data_chain = Vec::new();
    let mut cursor = Some(version);
    while let Some(node) = cursor {
        data_chain.push(node);
        cursor = node.supersedes.as_deref();
    }
    data_chain.reverse();
    let mut revisions = source.predecessors.iter().rev().collect::<Vec<_>>();
    revisions.push(&source.current);
    if revisions.len() != data_chain.len() {
        return Err(corpus_error(
            "SourceVersion/DataVersion chain length mismatch",
        ));
    }
    for (index, (revision, node)) in revisions.iter().zip(data_chain).enumerate() {
        if revision.dataset_key != node.dataset_key
            || revision.sequence != index as u64
            || revision.source_schema_major != node.schema_major
            || revision.source_schema_minor != node.schema_minor
            || revision.created_at_micros != node.created_at_micros
            || revision.content_fingerprint != node.content_fingerprint
            || revision.predecessor_fingerprint
                != index
                    .checked_sub(1)
                    .map(|previous| revisions[previous].content_fingerprint.clone())
        {
            return Err(corpus_error("SourceVersion/DataVersion node mismatch"));
        }
    }
    Ok(())
}

fn canonical_snapshot_ledger(value: &SnapshotLedgerV1) -> Vec<u8> {
    let mut bytes = CanonicalBytes::default();
    bytes.text("expr-corpus-five-product-ledger.v1");
    bytes.text(&value.fetch_state_relative_path);
    bytes.text(&value.fetch_state_sha256);
    bytes.u64(value.effective_as_of_micros);
    bytes.count(value.products.len());
    for product in &value.products {
        bytes.text(&product.name);
        bytes.text(&product.last_observed_at);
        bytes.u64(product.last_observed_at_micros);
        bytes.text(&product.state_sha256);
        bytes.count(product.files.len());
        for file in &product.files {
            bytes.text(&file.relative_path);
            bytes.u64(file.byte_length);
            bytes.text(&file.sha256);
        }
    }
    bytes.0
}

fn require_owned_regular_file(path: &Path, label: &str) -> Result<(), DataError> {
    let metadata =
        fs::symlink_metadata(path).map_err(|error| io_error(&format!("inspect {label}"), error))?;
    if metadata.file_type().is_symlink() || !metadata.file_type().is_file() {
        return Err(corpus_error(format!(
            "{label} {} is not an owned regular file",
            path.display()
        )));
    }
    Ok(())
}

fn strict_walk_parquet(root: &Path) -> Result<Vec<PathBuf>, DataError> {
    let root_metadata = fs::symlink_metadata(root)
        .map_err(|error| io_error("inspect TuShare product root", error))?;
    if root_metadata.file_type().is_symlink() || !root_metadata.file_type().is_dir() {
        return Err(corpus_error(format!(
            "TuShare product root {} is not an owned directory",
            root.display()
        )));
    }
    let mut paths = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(directory) = stack.pop() {
        let entries = fs::read_dir(&directory)
            .map_err(|error| io_error("read TuShare product directory", error))?;
        for entry in entries {
            let entry = entry.map_err(|error| io_error("read TuShare product entry", error))?;
            if entry.file_name().to_str().is_none() {
                return Err(corpus_error(format!(
                    "TuShare product entry under {} is not UTF-8",
                    directory.display()
                )));
            }
            let path = entry.path();
            let metadata = fs::symlink_metadata(&path)
                .map_err(|error| io_error("inspect TuShare product entry", error))?;
            let file_type = metadata.file_type();
            if file_type.is_symlink() {
                return Err(corpus_error(format!(
                    "TuShare product tree contains symlink {}",
                    path.display()
                )));
            }
            if file_type.is_dir() {
                stack.push(path);
            } else if file_type.is_file() {
                if path
                    .extension()
                    .is_some_and(|extension| extension == "parquet")
                {
                    paths.push(path);
                }
            } else {
                return Err(corpus_error(format!(
                    "TuShare product tree contains non-regular entry {}",
                    path.display()
                )));
            }
        }
    }
    paths.sort_by(|left, right| left.as_os_str().cmp(right.as_os_str()));
    Ok(paths)
}

fn snapshot_ledger(
    root: &Path,
    query: &ExprCorpusQueryContract,
) -> Result<SnapshotLedgerV1, DataError> {
    let state_path = root.join("_fetch_state.json");
    let state_bytes_before =
        fs::read(&state_path).map_err(|error| io_error("read TuShare fetch state", error))?;
    let state_sha256 = sha256_hex(&state_bytes_before);
    let state = FetchState::load(&state_path)
        .map_err(|error| corpus_error(format!("TuShare fetch state failed: {error:#}")))?;
    let state_bytes_loaded =
        fs::read(&state_path).map_err(|error| io_error("re-read TuShare fetch state", error))?;
    if state_bytes_loaded != state_bytes_before {
        return Err(corpus_error(
            "TuShare fetch state changed while the snapshot ledger was opened",
        ));
    }
    if state.version != 2 {
        return Err(corpus_error(format!(
            "TuShare fetch state version {} is not 2",
            state.version
        )));
    }
    let history_ymd = query.history_start.replace('-', "");
    let end_ymd = query.end.replace('-', "");
    let hive = root.join("hive");
    let mut products = Vec::with_capacity(FIVE_PRODUCTS.len());
    for name in FIVE_PRODUCTS {
        let entry = state.tables.get(name).ok_or_else(|| {
            corpus_error(format!("TuShare fetch state is missing product {name:?}"))
        })?;
        if entry.contains_key("pending_run") {
            return Err(corpus_error(format!(
                "TuShare product {name:?} has a durable pending_run"
            )));
        }
        let observed = get_str(entry, "last_observed_at").ok_or_else(|| {
            corpus_error(format!("TuShare product {name:?} has no last_observed_at"))
        })?;
        let observed_at = parse_observed_at(&observed)?.micros();
        let state_bytes = serde_json::to_vec(entry)
            .map_err(|error| corpus_error(format!("source-state encode failed: {error}")))?;
        let mut paths = Vec::new();
        if matches!(name, "stock_basic" | "trade_cal") {
            let path = crate::storage::sources::tushare::hive::full_product(&hive, name);
            require_owned_regular_file(&path, "TuShare product file")?;
            paths.push(path);
        } else {
            let product_root = hive.join(name);
            for path in strict_walk_parquet(&product_root)? {
                let relative = path
                    .strip_prefix(&hive)
                    .map_err(|error| corpus_error(format!("lake path escaped hive: {error}")))?;
                let date = relative.components().find_map(|component| {
                    component.as_os_str().to_str().and_then(|value| {
                        value
                            .strip_prefix("trade_date=")
                            .filter(|date| date.len() == 8)
                    })
                });
                if date.is_some_and(|date| date >= history_ymd.as_str() && date <= end_ymd.as_str())
                {
                    paths.push(path);
                }
            }
            if paths.is_empty() {
                return Err(corpus_error(format!(
                    "TuShare product {name:?} has no selected date partitions"
                )));
            }
        }
        paths.sort();
        let files = paths
            .into_iter()
            .map(|path| {
                let relative = path
                    .strip_prefix(root)
                    .map_err(|error| corpus_error(format!("lake path escaped root: {error}")))?;
                let relative = relative
                    .to_str()
                    .ok_or_else(|| corpus_error("lake relative path is not UTF-8"))?
                    .replace('\\', "/");
                let (byte_length, sha256) = hash_file(&path)?;
                Ok(SnapshotFileV1 {
                    relative_path: relative,
                    byte_length,
                    sha256,
                })
            })
            .collect::<Result<Vec<_>, DataError>>()?;
        products.push(SnapshotProductV1 {
            name: name.into(),
            last_observed_at: observed,
            last_observed_at_micros: observed_at,
            state_sha256: sha256_hex(&state_bytes),
            files,
        });
    }
    let effective_as_of_micros = products
        .iter()
        .map(|product| product.last_observed_at_micros)
        .max()
        .ok_or_else(|| corpus_error("five-product ledger is empty"))?;
    let mut ledger = SnapshotLedgerV1 {
        fetch_state_relative_path: "_fetch_state.json".into(),
        fetch_state_sha256: state_sha256,
        effective_as_of_micros,
        products,
        five_product_ledger_sha256: String::new(),
    };
    let state_bytes_after = fs::read(&state_path)
        .map_err(|error| io_error("close TuShare fetch-state fence", error))?;
    if state_bytes_after != state_bytes_before {
        return Err(corpus_error(
            "TuShare fetch state changed while the snapshot ledger was hashed",
        ));
    }
    ledger.five_product_ledger_sha256 = sha256_hex(&canonical_snapshot_ledger(&ledger));
    Ok(ledger)
}

fn validate_snapshot_ledger(
    value: &SnapshotLedgerV1,
    root: &Path,
    query: &ExprCorpusQueryContract,
) -> Result<(), DataError> {
    if value.fetch_state_relative_path != "_fetch_state.json"
        || value
            .products
            .iter()
            .map(|product| product.name.as_str())
            .collect::<Vec<_>>()
            != FIVE_PRODUCTS
        || sha256_hex(&canonical_snapshot_ledger(value)) != value.five_product_ledger_sha256
    {
        return Err(corpus_error(
            "five-product snapshot ledger identity mismatch",
        ));
    }
    let current = snapshot_ledger(root, query)?;
    if &current != value {
        return Err(corpus_error("five-product snapshot ledger changed"));
    }
    Ok(())
}

fn four_product_receipt_micros(value: &SnapshotLedgerV1) -> Result<u64, DataError> {
    FOUR_RECEIPT_PRODUCTS
        .iter()
        .map(|name| {
            value
                .products
                .iter()
                .find(|product| product.name == *name)
                .map(|product| product.last_observed_at_micros)
                .ok_or_else(|| corpus_error(format!("receipt prerequisite {name:?} is missing")))
        })
        .collect::<Result<Vec<_>, DataError>>()?
        .into_iter()
        .max()
        .ok_or_else(|| corpus_error("receipt prerequisite set is empty"))
}

fn canonical_query_contract(query: &ExprCorpusQueryContract) -> Vec<u8> {
    let mut bytes = CanonicalBytes::default();
    bytes.text("expr-corpus-query-contract.v1");
    bytes.text(&query.market);
    bytes.text(&query.frequency);
    bytes.text(&query.adjustment);
    bytes.text(&query.history_start);
    bytes.text(&query.compare_start);
    bytes.text(&query.end);
    bytes.text(&query.participation_base);
    bytes.count(query.participation_excludes.len());
    for exclusion in &query.participation_excludes {
        bytes.text(exclusion);
    }
    bytes.u64(query.participation_min_count);
    bytes.u64(query.expected_date_count);
    bytes.u64(query.expected_symbol_count);
    bytes.u64(query.expected_dense_row_count);
    bytes.u64(query.expected_daily_union_symbol_count);
    bytes.u64(query.expected_observation_count);
    bytes.u64(query.expected_participation_count);
    bytes.u64(query.expected_observed_nonmember_count);
    bytes.u64(query.expected_present_per_field);
    bytes.u64(query.expected_missing_per_field);
    bytes.count(query.fields.len());
    for field in &query.fields {
        bytes.text(field);
    }
    bytes.0
}

fn calendar_lineage_projection(value: &PanelCalendarLineage) -> StableCalendarLineageV1 {
    StableCalendarLineageV1 {
        source_name: value.source().into(),
        market: value.market().into(),
        kind: match value.kind() {
            CalendarKind::Trading => "Trading",
            CalendarKind::Publication => "Publication",
            CalendarKind::ConnectChannel => "ConnectChannel",
        }
        .into(),
        version: match value.version() {
            CalendarVersion::Forecast => "Forecast",
            CalendarVersion::Official => "Official",
        }
        .into(),
        published_at_micros: value.published_at().micros(),
        rule_schema: value.rule_schema().into(),
        content_fingerprint: value.content_fingerprint().into(),
    }
}

fn calendar_lineage_digest(value: &StableCalendarLineageV1) -> String {
    let mut bytes = CanonicalBytes::default();
    bytes.text("expr-corpus-calendar-lineage.v1");
    bytes.text(&value.source_name);
    bytes.text(&value.market);
    bytes.text(&value.kind);
    bytes.text(&value.version);
    bytes.u64(value.published_at_micros);
    bytes.text(&value.rule_schema);
    bytes.text(&value.content_fingerprint);
    sha256_hex(&bytes.0)
}

fn field_authority_digest(fields: &[&str]) -> String {
    let mut bytes = CanonicalBytes::default();
    bytes.text("expr-corpus-field-authority.v1");
    bytes.count(fields.len());
    for field in fields {
        bytes.text(field);
    }
    sha256_hex(&bytes.0)
}

fn symbol_authority_digest(authority: &[(String, u64)]) -> Result<String, DataError> {
    let mut bytes = CanonicalBytes::default();
    bytes.text("expr-corpus-symbol-authority.v1");
    bytes.count(authority.len());
    for (ordinal, (symbol, id)) in authority.iter().enumerate() {
        bytes.u32(
            u32::try_from(ordinal)
                .map_err(|_| resource_error("symbol-authority ordinal does not fit u32"))?,
        );
        bytes.u64(*id);
        bytes.text(symbol);
    }
    Ok(sha256_hex(&bytes.0))
}

fn runtime_contract_dates(
    calendar: &BoundCalendar,
    query: &ExprCorpusQueryContract,
) -> Result<Vec<TradingDate>, DataError> {
    let window = alfars_core::time::DateRange::new(
        parse_civil_date(&query.history_start)?,
        parse_civil_date(&query.end)?,
    )
    .ok_or_else(|| corpus_error("carrier query window is inverted"))?;
    let dates = calendar.semantics().trading_days_in(window).to_vec();
    if dates.len() as u64 != query.expected_date_count {
        return Err(corpus_error(format!(
            "Data calendar produced {} dates, expected {}",
            dates.len(),
            query.expected_date_count
        )));
    }
    Ok(dates)
}

fn canonical_manifest_bytes(manifest: &CarrierRunManifestV1) -> Result<Vec<u8>, DataError> {
    let mut text = toml::to_string(manifest)
        .map_err(|error| corpus_error(format!("carrier manifest encode failed: {error}")))?;
    if !text.ends_with('\n') {
        text.push('\n');
    }
    Ok(text.into_bytes())
}

fn parse_manifest(path: &Path) -> Result<(CarrierRunManifestV1, String), DataError> {
    let bytes = fs::read(path).map_err(|error| io_error("read carrier manifest", error))?;
    let hash = sha256_hex(&bytes);
    let text = std::str::from_utf8(&bytes)
        .map_err(|error| corpus_error(format!("carrier manifest is not UTF-8: {error}")))?;
    let manifest: CarrierRunManifestV1 = toml::from_str(text)
        .map_err(|error| corpus_error(format!("strict carrier manifest decode failed: {error}")))?;
    if manifest.schema_version != MANIFEST_SCHEMA {
        return Err(corpus_error(format!(
            "unknown carrier manifest schema {:?}",
            manifest.schema_version
        )));
    }
    validate_manifest_shape(&manifest)?;
    if bytes != canonical_manifest_bytes(&manifest)? {
        return Err(corpus_error(
            "carrier manifest is not the canonical v1 TOML byte encoding",
        ));
    }
    Ok((manifest, hash))
}

fn validate_manifest_shape(manifest: &CarrierRunManifestV1) -> Result<(), DataError> {
    if manifest.run_id.is_empty()
        || Path::new(&manifest.run_id).components().count() != 1
        || !matches!(
            Path::new(&manifest.run_id).components().next(),
            Some(std::path::Component::Normal(_))
        )
    {
        return Err(corpus_error(
            "carrier run_id must be one nonempty path component",
        ));
    }
    for digest in [
        &manifest.corpus_contract_sha256,
        &manifest.code_manifest_sha256,
        &manifest.query_contract_sha256,
        &manifest.symbol_authority_sha256,
        &manifest.participation_component_sha256,
        &manifest.ledger_before.fetch_state_sha256,
        &manifest.ledger_before.five_product_ledger_sha256,
        &manifest.ledger_after.fetch_state_sha256,
        &manifest.ledger_after.five_product_ledger_sha256,
        &manifest.replay_startup_config.source_roster_sha256,
        &manifest.replay_startup_config.replay_startup_config_sha256,
        &manifest
            .stable_dataset_descriptor
            .stable_dataset_descriptor_sha256,
        &manifest.stable_data_version.stable_data_version_sha256,
        &manifest.stable_sync_receipt.receipt_data_version_sha256,
        &manifest.stable_sync_receipt.ordered_receipt_marks_sha256,
        &manifest.stable_sync_receipt.stable_sync_receipt_sha256,
        &manifest.stable_panel.field_authority_sha256,
        &manifest.stable_panel.date_axis_logical_sha256,
        &manifest.stable_panel.instrument_axis_logical_sha256,
        &manifest.stable_panel.panel_fingerprint,
        &manifest.pool_contract.contract_fingerprint,
        &manifest.stable_source_version.lineage_fingerprint,
    ] {
        sha256_raw(digest)?;
    }
    let mask_digest = manifest
        .carrier_mask_fingerprint
        .strip_prefix("carrier_mask_fingerprint_v1:")
        .ok_or_else(|| corpus_error("carrier mask fingerprint has the wrong domain"))?;
    sha256_raw(mask_digest)?;
    if !Path::new(&manifest.root_locator_provenance).is_absolute() {
        return Err(corpus_error(
            "carrier root locator provenance must be absolute",
        ));
    }

    validate_manifest_products(&manifest.query, &manifest.products)?;
    let stable_pool_ids = manifest
        .pool_contract
        .instrument_ids
        .iter()
        .map(|id| {
            if id.is_empty()
                || (id.len() > 1 && id.starts_with('0'))
                || !id.bytes().all(|byte| byte.is_ascii_digit())
            {
                return Err(corpus_error(
                    "Pool InstrumentId is not canonical u64 decimal text",
                ));
            }
            id.parse::<u64>()
                .map_err(|error| corpus_error(format!("Pool InstrumentId is not u64: {error}")))
        })
        .collect::<Result<Vec<_>, DataError>>()?;
    if stable_pool_ids.len() as u64 != manifest.query.expected_symbol_count
        || !stable_pool_ids.windows(2).all(|pair| pair[0] < pair[1])
    {
        return Err(corpus_error(
            "carrier Pool instrument ids are not the full ordered axis",
        ));
    }
    Ok(())
}

fn validate_manifest_products(
    query: &ExprCorpusQueryContract,
    products: &[CarrierProductV1],
) -> Result<(), DataError> {
    let expected = [
        (
            "date_axis",
            "date_axis.parquet",
            "expr-corpus-date-axis.v1",
            query.expected_date_count,
        ),
        (
            "instrument_axis",
            "instrument_axis.parquet",
            "expr-corpus-instrument-axis.v1",
            query.expected_symbol_count,
        ),
        (
            "panel_input_lineage",
            "panel_input_lineage.parquet",
            "expr-corpus-panel-input-lineage.v1",
            query.expected_symbol_count,
        ),
        (
            "daily_carrier",
            "daily_carrier.parquet",
            "expr-corpus-daily-carrier.v1",
            query.expected_dense_row_count,
        ),
        (
            "panel_marks",
            "panel_marks.parquet",
            "expr-corpus-panel-marks.v1",
            0,
        ),
    ];
    if products.len() != expected.len() {
        return Err(corpus_error(
            "carrier manifest must contain exactly five products",
        ));
    }
    let mut paths = HashSet::with_capacity(expected.len());
    for (product, (role, relative_path, schema_id, row_count)) in products.iter().zip(expected) {
        safe_product_path(Path::new("."), &product.relative_path)?;
        sha256_raw(&product.byte_sha256)?;
        sha256_raw(&product.logical_sha256)?;
        if product.role != role
            || product.relative_path != relative_path
            || product.schema_id != schema_id
            || product.row_count != row_count
            || product.byte_length == 0
            || !paths.insert(product.relative_path.as_str())
        {
            return Err(corpus_error("carrier product roster/order/schema drift"));
        }
    }
    Ok(())
}

fn verify_fresh_physical_roster(
    env: &AssembledDataEnv,
    replay: &ReplayStartupConfigV1,
    runtime_sources: &BTreeMap<&str, SourceId>,
) -> Result<(), DataError> {
    if env.scope != replay.scope
        || env.master_source != replay.master_source
        || !env.instruments.is_empty()
        || !env.symbol_ids.is_empty()
        || env.routes
            != replay
                .routes
                .iter()
                .map(|entry| (entry.key.clone(), entry.value.clone()))
                .collect()
    {
        return Err(corpus_error(
            "fresh replay StartupConfig scalar/map projection mismatch",
        ));
    }
    let runtime_market_inputs = env
        .market_inputs
        .iter()
        .map(|binding| {
            (
                binding.market().to_string(),
                catalog_frequency_label(binding.frequency()).to_string(),
                binding.dataset().to_string(),
            )
        })
        .collect::<Vec<_>>();
    let stable_market_inputs = replay
        .market_inputs
        .iter()
        .map(|binding| {
            (
                binding.market.clone(),
                binding.frequency.clone(),
                binding.dataset_key.clone(),
            )
        })
        .collect::<Vec<_>>();
    if runtime_market_inputs != stable_market_inputs
        || env.datasets.len() != replay.physical_datasets.len()
        || env.composites.len() != replay.composites.len()
        || env.rule_catalogs.len() != replay.rule_catalogs.len()
    {
        return Err(corpus_error(
            "fresh replay StartupConfig roster cardinality mismatch",
        ));
    }

    let mut runtime_datasets = BTreeMap::new();
    for (key, handle) in &env.datasets {
        if runtime_datasets.insert(key.as_str(), *handle).is_some() {
            return Err(corpus_error(
                "fresh replay physical dataset key is not unique",
            ));
        }
    }
    for row in &replay.physical_datasets {
        let resolved = env.registry.resolve(&row.dataset_key)?;
        if runtime_datasets.get(row.dataset_key.as_str()).copied() != Some(resolved)
            || resolved != DatasetHandle::new(row.dataset_registration_slot)
        {
            return Err(corpus_error(format!(
                "fresh replay dataset allocation drift for {:?}",
                row.dataset_key
            )));
        }
        let descriptor = env
            .registry
            .find(&resolved)
            .ok_or_else(|| corpus_error("fresh replay physical descriptor is absent"))?;
        let expected_source = runtime_sources
            .get(row.source_key.as_str())
            .copied()
            .ok_or_else(|| corpus_error("fresh replay physical source key is unresolved"))?;
        let expected_frequency = match row.family.as_str() {
            "bar" => parse_frequency(&row.frequency)?,
            "tick" if row.frequency == "tick" => Frequency::D1,
            other => {
                return Err(corpus_error(format!(
                    "invalid fresh replay physical family {other:?}"
                )));
            }
        };
        let expected_partition = (!row.partition_keys.is_empty()).then_some(&row.partition_keys);
        if descriptor.name != row.dataset_key
            || descriptor.source != expected_source
            || descriptor.storage != StorageHandle::new(row.dataset_registration_slot)
            || descriptor.frequency != expected_frequency
            || env.dataset_sources.get(&row.dataset_key) != Some(&row.source_key)
            || env.partition_keys.get(&row.dataset_key) != expected_partition
        {
            return Err(corpus_error(format!(
                "fresh replay physical descriptor drift for {:?}",
                row.dataset_key
            )));
        }
    }

    let mut runtime_composites = BTreeMap::new();
    for (key, handle) in &env.composites {
        if runtime_composites.insert(key.as_str(), *handle).is_some() {
            return Err(corpus_error("fresh replay composite key is not unique"));
        }
    }
    for row in &replay.composites {
        let resolved = env.registry.resolve(&row.dataset_key)?;
        if runtime_composites.get(row.dataset_key.as_str()).copied() != Some(resolved) {
            return Err(corpus_error(format!(
                "fresh replay composite resolution drift for {:?}",
                row.dataset_key
            )));
        }
    }
    for row in &replay.rule_catalogs {
        let runtime = env
            .rule_catalogs
            .get(&row.name)
            .ok_or_else(|| corpus_error("fresh replay rule catalog is absent"))?;
        if runtime.root != row.root
            || runtime.format != row.format
            || runtime.relative_path != row.relative_path
            || runtime.documents
                != row
                    .documents
                    .iter()
                    .map(|document| RuleDocumentBinding {
                        url: document.url.clone(),
                        sha256: document.sha256.clone(),
                        relative_path: document.relative_path.clone(),
                    })
                    .collect::<Vec<_>>()
        {
            return Err(corpus_error(
                "fresh replay rule catalog projection mismatch",
            ));
        }
    }
    Ok(())
}

fn schema_metadata(symbol_authority_sha256: &str) -> HashMap<String, String> {
    HashMap::from([(
        "symbol_authority_sha256".to_string(),
        symbol_authority_sha256.to_string(),
    )])
}

fn date_axis_schema(symbol_authority_sha256: &str) -> SchemaRef {
    Arc::new(Schema::new_with_metadata(
        vec![
            Field::new("date_ordinal", DataType::UInt32, false),
            Field::new("trading_date_days", DataType::UInt32, false),
        ],
        schema_metadata(symbol_authority_sha256),
    ))
}

fn instrument_axis_schema(symbol_authority_sha256: &str) -> SchemaRef {
    Arc::new(Schema::new_with_metadata(
        vec![
            Field::new("instrument_ordinal", DataType::UInt32, false),
            Field::new("instrument_id", DataType::UInt64, false),
            Field::new("canonical_symbol", DataType::Utf8, false),
        ],
        schema_metadata(symbol_authority_sha256),
    ))
}

fn panel_input_lineage_schema(symbol_authority_sha256: &str) -> SchemaRef {
    Arc::new(Schema::new_with_metadata(
        vec![
            Field::new("instrument_ordinal", DataType::UInt32, false),
            Field::new("authority_input_ordinal", DataType::UInt32, false),
            Field::new("field_bitmap", DataType::UInt16, false),
            Field::new("data_version_sha256", DataType::FixedSizeBinary(32), false),
        ],
        schema_metadata(symbol_authority_sha256),
    ))
}

fn daily_carrier_schema(symbol_authority_sha256: &str) -> SchemaRef {
    let mut fields = Vec::with_capacity(EXPECTED_FIELDS.len() * 3 + 1);
    for name in EXPECTED_FIELDS {
        fields.push(Field::new(name, DataType::Float64, false));
        fields.push(Field::new(
            format!("{name}_f64_bits"),
            DataType::UInt64,
            false,
        ));
        fields.push(Field::new(
            format!("{name}_missing_code"),
            DataType::UInt8,
            false,
        ));
    }
    fields.push(Field::new("participation", DataType::Boolean, false));
    Arc::new(Schema::new_with_metadata(
        fields,
        schema_metadata(symbol_authority_sha256),
    ))
}

fn panel_marks_schema(symbol_authority_sha256: &str) -> SchemaRef {
    Arc::new(Schema::new_with_metadata(
        vec![
            Field::new("rule", DataType::Utf8, false),
            Field::new("disposition_code", DataType::UInt8, false),
            Field::new("missing_code", DataType::UInt8, false),
            Field::new("source_key", DataType::Utf8, false),
            Field::new("at_micros", DataType::UInt64, false),
        ],
        schema_metadata(symbol_authority_sha256),
    ))
}

fn safe_product_path(root: &Path, relative: &str) -> Result<PathBuf, DataError> {
    let relative_path = Path::new(relative);
    if relative.is_empty()
        || relative_path.is_absolute()
        || relative_path
            .components()
            .any(|component| !matches!(component, std::path::Component::Normal(_)))
    {
        return Err(corpus_error(format!(
            "carrier product path {relative:?} is not component-normal relative"
        )));
    }
    Ok(root.join(relative_path))
}

fn manifest_product<'a>(
    manifest: &'a CarrierRunManifestV1,
    role: &str,
) -> Result<&'a CarrierProductV1, DataError> {
    let matches = manifest
        .products
        .iter()
        .filter(|product| product.role == role)
        .collect::<Vec<_>>();
    if matches.len() != 1 {
        return Err(corpus_error(format!(
            "carrier manifest requires exactly one {role:?} product"
        )));
    }
    Ok(matches[0])
}

fn validate_product_file(root: &Path, product: &CarrierProductV1) -> Result<PathBuf, DataError> {
    let path = safe_product_path(root, &product.relative_path)?;
    let metadata =
        fs::symlink_metadata(&path).map_err(|error| io_error("stat carrier product", error))?;
    if metadata.file_type().is_symlink() || !metadata.file_type().is_file() {
        return Err(corpus_error(format!(
            "carrier product {:?} is not a regular non-symlink file",
            product.role
        )));
    }
    let (length, hash) = hash_file(&path)?;
    if length != product.byte_length || hash != product.byte_sha256 {
        return Err(corpus_error(format!(
            "carrier product {:?} byte identity mismatch",
            product.role
        )));
    }
    Ok(path)
}

fn expected_product_schema(
    role: &str,
    symbol_authority_sha256: &str,
) -> Result<SchemaRef, DataError> {
    match role {
        "date_axis" => Ok(date_axis_schema(symbol_authority_sha256)),
        "instrument_axis" => Ok(instrument_axis_schema(symbol_authority_sha256)),
        "panel_input_lineage" => Ok(panel_input_lineage_schema(symbol_authority_sha256)),
        "daily_carrier" => Ok(daily_carrier_schema(symbol_authority_sha256)),
        "panel_marks" => Ok(panel_marks_schema(symbol_authority_sha256)),
        other => Err(corpus_error(format!(
            "unknown carrier product role {other:?}"
        ))),
    }
}

fn expected_row_group_rows(
    product: &CarrierProductV1,
    manifest: &CarrierRunManifestV1,
) -> Result<u64, DataError> {
    match product.role.as_str() {
        "date_axis" => Ok(manifest.query.expected_date_count),
        "instrument_axis" | "panel_input_lineage" => Ok(manifest.query.expected_symbol_count),
        "panel_marks" => Ok(1),
        "daily_carrier" => manifest
            .budgets
            .parquet_row_group_days
            .checked_mul(manifest.query.expected_symbol_count)
            .ok_or_else(|| resource_error("carrier Parquet row-group shape overflow")),
        other => Err(corpus_error(format!(
            "unknown carrier product role {other:?}"
        ))),
    }
}

fn validate_parquet_physical_properties(
    metadata: &ParquetMetaData,
    product: &CarrierProductV1,
    manifest: &CarrierRunManifestV1,
) -> Result<(), DataError> {
    if metadata.file_metadata().version() != 2 {
        return Err(corpus_error(format!(
            "carrier product {:?} is not Parquet writer version 2.0",
            product.role
        )));
    }
    let maximum = expected_row_group_rows(product, manifest)?;
    if maximum == 0 {
        return Err(corpus_error("carrier Parquet row-group maximum is zero"));
    }
    let expected_groups = if product.row_count == 0 {
        0
    } else {
        product.row_count.div_ceil(maximum)
    };
    if u64::try_from(metadata.row_groups().len())
        .map_err(|_| resource_error("carrier row-group count does not fit u64"))?
        != expected_groups
    {
        return Err(corpus_error(format!(
            "carrier product {:?} row-group count drifted",
            product.role
        )));
    }
    for (index, group) in metadata.row_groups().iter().enumerate() {
        let consumed = u64::try_from(index)
            .map_err(|_| resource_error("carrier row-group ordinal does not fit u64"))?
            .checked_mul(maximum)
            .ok_or_else(|| resource_error("carrier row-group offset overflow"))?;
        let expected_rows = product
            .row_count
            .checked_sub(consumed)
            .ok_or_else(|| corpus_error("carrier row-group offset exceeds product rows"))?
            .min(maximum);
        let actual_rows = u64::try_from(group.num_rows())
            .map_err(|_| corpus_error("carrier row-group row count is negative"))?;
        if actual_rows != expected_rows {
            return Err(corpus_error(format!(
                "carrier product {:?} row-group size drifted",
                product.role
            )));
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
                return Err(corpus_error(format!(
                    "carrier product {:?} compression/statistics/dictionary contract drifted",
                    product.role
                )));
            }
        }
    }
    Ok(())
}

fn preflight_carrier_products(
    root: &Path,
    manifest: &CarrierRunManifestV1,
    budgets: &ExprCorpusBudgets,
    manifest_present: bool,
    allow_run_artifacts: bool,
) -> Result<u64, DataError> {
    validate_manifest_products(&manifest.query, &manifest.products)?;
    let mut allowed = manifest
        .products
        .iter()
        .map(|product| product.relative_path.as_str())
        .collect::<BTreeSet<_>>();
    if manifest_present {
        allowed.insert("carrier_run_v1.toml");
    }
    let entries = fs::read_dir(root)
        .map_err(|error| io_error("enumerate carrier product root", error))?
        .map(|entry| entry.map_err(|error| io_error("read carrier product entry", error)))
        .collect::<Result<Vec<_>, DataError>>()?;
    if !allow_run_artifacts && entries.len() != allowed.len() {
        return Err(corpus_error(format!(
            "carrier product root contains {} entries, expected {}",
            entries.len(),
            allowed.len()
        )));
    }
    for entry in &entries {
        let name = entry
            .file_name()
            .into_string()
            .map_err(|_| corpus_error("carrier product filename is not UTF-8"))?;
        if !allowed.contains(name.as_str()) {
            if allow_run_artifacts {
                continue;
            }
            return Err(corpus_error(format!(
                "carrier product root contains unexpected entry {name:?}"
            )));
        }
        let kind = entry
            .file_type()
            .map_err(|error| io_error("inspect carrier product entry", error))?;
        if kind.is_symlink() || !kind.is_file() {
            return Err(corpus_error(format!(
                "carrier product root entry {name:?} is not a regular file"
            )));
        }
    }
    for required in &allowed {
        let path = root.join(required);
        let kind = fs::symlink_metadata(&path)
            .map_err(|error| io_error("stat required carrier product", error))?
            .file_type();
        if kind.is_symlink() || !kind.is_file() {
            return Err(corpus_error(format!(
                "required carrier product {required:?} is not a regular file"
            )));
        }
    }

    let mut paths = Vec::with_capacity(manifest.products.len());
    let mut total = 0u64;
    for product in &manifest.products {
        let path = validate_product_file(root, product)?;
        total = total
            .checked_add(product.byte_length)
            .ok_or_else(|| resource_error("carrier product byte total overflow"))?;
        paths.push((product, path));
    }
    let physical_limit = UNCOMPRESSED_CARRIER_CELL_PAYLOAD_BYTES
        .checked_add(budgets.physical_format_allowance_bytes)
        .ok_or_else(|| resource_error("carrier physical-size limit overflow"))?;
    if total > physical_limit || total > budgets.local_artifact_budget_bytes {
        return Err(resource_error(format!(
            "carrier products occupy {total} bytes, physical/local limits are {physical_limit}/{}",
            budgets.local_artifact_budget_bytes
        )));
    }

    for (product, path) in paths {
        let file = File::open(&path).map_err(|error| io_error("open carrier preflight", error))?;
        let builder = ParquetRecordBatchReaderBuilder::try_new(file)
            .map_err(|error| corpus_error(format!("carrier Parquet preflight failed: {error}")))?;
        let expected_schema =
            expected_product_schema(&product.role, &manifest.symbol_authority_sha256)?;
        if builder.schema().as_ref() != expected_schema.as_ref()
            || builder.metadata().file_metadata().num_rows() < 0
            || builder.metadata().file_metadata().num_rows() as u64 != product.row_count
        {
            return Err(corpus_error(format!(
                "carrier product {:?} failed schema/row preflight",
                product.role
            )));
        }
        validate_parquet_physical_properties(builder.metadata(), product, manifest)?;
    }
    Ok(total)
}

fn parquet_batches(
    path: &Path,
    expected_schema: &SchemaRef,
    expected_rows: u64,
) -> Result<Vec<RecordBatch>, DataError> {
    let file = File::open(path).map_err(|error| io_error("open carrier Parquet", error))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|error| corpus_error(format!("carrier Parquet metadata failed: {error}")))?;
    if builder.schema().as_ref() != expected_schema.as_ref()
        || builder.metadata().file_metadata().num_rows() < 0
        || builder.metadata().file_metadata().num_rows() as u64 != expected_rows
    {
        return Err(corpus_error(format!(
            "carrier Parquet schema/row count mismatch for {}",
            path.display()
        )));
    }
    builder
        .build()
        .map_err(|error| corpus_error(format!("carrier Parquet reader failed: {error}")))?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| corpus_error(format!("carrier Parquet batch failed: {error}")))
}

fn downcast<'a, T: 'static>(batch: &'a RecordBatch, name: &str) -> Result<&'a T, DataError> {
    batch
        .column_by_name(name)
        .and_then(|array| array.as_any().downcast_ref::<T>())
        .ok_or_else(|| corpus_error(format!("carrier column {name:?} has the wrong type")))
}

fn read_date_axis(
    root: &Path,
    manifest: &CarrierRunManifestV1,
) -> Result<Vec<TradingDate>, DataError> {
    let product = manifest_product(manifest, "date_axis")?;
    if product.schema_id != "expr-corpus-date-axis.v1"
        || product.row_count != manifest.query.expected_date_count
    {
        return Err(corpus_error("date-axis manifest contract mismatch"));
    }
    let path = validate_product_file(root, product)?;
    let batches = parquet_batches(
        &path,
        &date_axis_schema(&manifest.symbol_authority_sha256),
        product.row_count,
    )?;
    let mut dates = Vec::with_capacity(
        usize::try_from(product.row_count)
            .map_err(|_| resource_error("date-axis row count does not fit usize"))?,
    );
    let mut logical = CanonicalBytes::default();
    logical.text("expr-corpus-date-axis.v1");
    logical.u64(product.row_count);
    for batch in batches {
        let ordinals = downcast::<UInt32Array>(&batch, "date_ordinal")?;
        let days = downcast::<UInt32Array>(&batch, "trading_date_days")?;
        for row in 0..batch.num_rows() {
            let expected = u32::try_from(dates.len())
                .map_err(|_| resource_error("date-axis ordinal does not fit u32"))?;
            if ordinals.value(row) != expected {
                return Err(corpus_error("date-axis ordinal gap"));
            }
            let day = days.value(row);
            if dates
                .last()
                .is_some_and(|previous: &TradingDate| previous.days() >= u64::from(day))
            {
                return Err(corpus_error("date axis is not strictly increasing"));
            }
            dates.push(TradingDate::from_days(u64::from(day)));
            logical.u32(expected);
            logical.u32(day);
        }
    }
    if sha256_hex(&logical.0) != product.logical_sha256 {
        return Err(corpus_error("date-axis logical hash mismatch"));
    }
    Ok(dates)
}

struct InstrumentAxis {
    instruments: Vec<InstrumentId>,
    authority: Vec<(String, u64)>,
}

fn read_instrument_axis(
    root: &Path,
    manifest: &CarrierRunManifestV1,
) -> Result<InstrumentAxis, DataError> {
    let product = manifest_product(manifest, "instrument_axis")?;
    if product.schema_id != "expr-corpus-instrument-axis.v1"
        || product.row_count != manifest.query.expected_symbol_count
    {
        return Err(corpus_error("instrument-axis manifest contract mismatch"));
    }
    let path = validate_product_file(root, product)?;
    let batches = parquet_batches(
        &path,
        &instrument_axis_schema(&manifest.symbol_authority_sha256),
        product.row_count,
    )?;
    let mut authority = Vec::with_capacity(
        usize::try_from(product.row_count)
            .map_err(|_| resource_error("instrument-axis row count does not fit usize"))?,
    );
    let mut logical = CanonicalBytes::default();
    logical.text("expr-corpus-instrument-axis.v1");
    logical.u64(product.row_count);
    for batch in batches {
        let ordinals = downcast::<UInt32Array>(&batch, "instrument_ordinal")?;
        let ids = downcast::<UInt64Array>(&batch, "instrument_id")?;
        let symbols = downcast::<StringArray>(&batch, "canonical_symbol")?;
        for row in 0..batch.num_rows() {
            let expected = u32::try_from(authority.len())
                .map_err(|_| resource_error("instrument-axis ordinal does not fit u32"))?;
            if ordinals.value(row) != expected {
                return Err(corpus_error("instrument-axis ordinal gap"));
            }
            let id = ids.value(row);
            let symbol = symbols.value(row).to_string();
            authority.push((symbol.clone(), id));
            logical.u32(expected);
            logical.u64(id);
            logical.text(&symbol);
        }
    }
    verify_symbol_authority(&authority)?;
    if symbol_authority_digest(&authority)? != manifest.symbol_authority_sha256
        || sha256_hex(&logical.0) != product.logical_sha256
    {
        return Err(corpus_error("instrument-axis authority/hash mismatch"));
    }
    let instruments = authority
        .iter()
        .map(|(_, id)| InstrumentId::new(*id))
        .collect();
    Ok(InstrumentAxis {
        instruments,
        authority,
    })
}

fn read_lineage_ordinals(
    root: &Path,
    manifest: &CarrierRunManifestV1,
    stable_version: &StableDataVersionV1,
) -> Result<(), DataError> {
    let product = manifest_product(manifest, "panel_input_lineage")?;
    if product.schema_id != "expr-corpus-panel-input-lineage.v1"
        || product.row_count != manifest.query.expected_symbol_count
    {
        return Err(corpus_error("panel-input-lineage manifest mismatch"));
    }
    let path = validate_product_file(root, product)?;
    let batches = parquet_batches(
        &path,
        &panel_input_lineage_schema(&manifest.symbol_authority_sha256),
        product.row_count,
    )?;
    let expected_digest = sha256_raw(&stable_version.stable_data_version_sha256)?;
    let mut seen = 0u32;
    let mut logical = CanonicalBytes::default();
    logical.text("expr-corpus-panel-input-lineage.v1");
    logical.u64(product.row_count);
    for batch in batches {
        let instruments = downcast::<UInt32Array>(&batch, "instrument_ordinal")?;
        let authorities = downcast::<UInt32Array>(&batch, "authority_input_ordinal")?;
        let bitmaps = downcast::<UInt16Array>(&batch, "field_bitmap")?;
        let versions = downcast::<FixedSizeBinaryArray>(&batch, "data_version_sha256")?;
        for row in 0..batch.num_rows() {
            if instruments.value(row) != seen
                || authorities.value(row) != seen
                || bitmaps.value(row) != 0x01ff
                || versions.value(row) != expected_digest
            {
                return Err(corpus_error("panel-input-lineage authority mismatch"));
            }
            logical.u32(seen);
            logical.u32(seen);
            logical.0.extend_from_slice(&0x01ffu16.to_be_bytes());
            logical.0.extend_from_slice(&expected_digest);
            seen = seen
                .checked_add(1)
                .ok_or_else(|| corpus_error("lineage ordinal overflow"))?;
        }
    }
    if u64::from(seen) != product.row_count || sha256_hex(&logical.0) != product.logical_sha256 {
        return Err(corpus_error("panel-input-lineage logical hash mismatch"));
    }
    Ok(())
}

fn read_panel_marks(root: &Path, manifest: &CarrierRunManifestV1) -> Result<(), DataError> {
    let product = manifest_product(manifest, "panel_marks")?;
    if product.schema_id != "expr-corpus-panel-marks.v1" || product.row_count != 0 {
        return Err(corpus_error(
            "Panel marks must use the pinned empty product",
        ));
    }
    let path = validate_product_file(root, product)?;
    let batches = parquet_batches(
        &path,
        &panel_marks_schema(&manifest.symbol_authority_sha256),
        0,
    )?;
    if batches.iter().any(|batch| batch.num_rows() != 0) {
        return Err(corpus_error("Panel marks product is not empty"));
    }
    let mut logical = CanonicalBytes::default();
    logical.text("expr-corpus-panel-marks.v1");
    logical.u64(0);
    if sha256_hex(&logical.0) != product.logical_sha256 {
        return Err(corpus_error("Panel marks empty logical hash mismatch"));
    }
    Ok(())
}

type CarrierPlanes = (
    Vec<f64>,
    Vec<Option<MissingReason>>,
    Vec<BTreeSet<InstrumentId>>,
);

fn decode_missing(code: u8, raw_carrier: bool) -> Result<Option<MissingReason>, DataError> {
    Ok(match code {
        0 => None,
        1 => Some(MissingReason::Missing),
        2 => Some(MissingReason::NotTradable),
        3 => Some(MissingReason::Zero),
        4 if !raw_carrier => Some(MissingReason::NotInUniverse),
        4 => return Err(corpus_error("raw carrier contains NotInUniverse")),
        other => {
            return Err(corpus_error(format!(
                "unknown carrier missing code {other}"
            )));
        }
    })
}

fn read_daily_carrier(
    root: &Path,
    manifest: &CarrierRunManifestV1,
    instruments: &[InstrumentId],
) -> Result<CarrierPlanes, DataError> {
    let product = manifest_product(manifest, "daily_carrier")?;
    if product.schema_id != "expr-corpus-daily-carrier.v1"
        || product.row_count != manifest.query.expected_dense_row_count
    {
        return Err(corpus_error("daily-carrier manifest mismatch"));
    }
    let path = validate_product_file(root, product)?;
    let expected_schema = daily_carrier_schema(&manifest.symbol_authority_sha256);
    let file = File::open(&path).map_err(|error| io_error("open daily carrier Parquet", error))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|error| corpus_error(format!("daily carrier metadata failed: {error}")))?;
    if builder.schema().as_ref() != expected_schema.as_ref()
        || builder.metadata().file_metadata().num_rows() < 0
        || builder.metadata().file_metadata().num_rows() as u64 != product.row_count
    {
        return Err(corpus_error(
            "daily carrier Parquet schema/row count mismatch",
        ));
    }
    let batch_rows = usize::try_from(
        manifest
            .budgets
            .parquet_row_group_days
            .checked_mul(manifest.query.expected_symbol_count)
            .ok_or_else(|| resource_error("daily carrier reader batch shape overflow"))?,
    )
    .map_err(|_| resource_error("daily carrier reader batch size does not fit usize"))?;
    let batches = builder
        .with_batch_size(batch_rows)
        .build()
        .map_err(|error| corpus_error(format!("daily carrier reader failed: {error}")))?;
    let rows = usize::try_from(product.row_count)
        .map_err(|_| resource_error("daily carrier row count does not fit usize"))?;
    let cell_count = rows
        .checked_mul(EXPECTED_FIELDS.len())
        .ok_or_else(|| resource_error("daily carrier plane allocation overflow"))?;
    let plane_bytes = checked_budget_term("rebind carrier planes", cell_count as u64, 64)?;
    let participation_bytes = checked_budget_term(
        "rebind participation",
        manifest.query.expected_participation_count,
        64,
    )?;
    let allocation = plane_bytes
        .checked_add(participation_bytes)
        .and_then(|bytes| bytes.checked_add(manifest.budgets.parquet_reader_buffer_bytes))
        .and_then(|bytes| bytes.checked_add(2_147_483_648))
        .ok_or_else(|| resource_error("daily carrier allocation estimate overflow"))?;
    if allocation > manifest.budgets.resident_memory_budget_bytes {
        return Err(resource_error(format!(
            "daily carrier replay estimate {allocation} exceeds resident budget {}",
            manifest.budgets.resident_memory_budget_bytes
        )));
    }
    let mut values = Vec::new();
    values
        .try_reserve_exact(cell_count)
        .map_err(|error| resource_error(format!("carrier values allocation failed: {error}")))?;
    values.resize(cell_count, f64::NAN);
    let mut missing = Vec::new();
    missing
        .try_reserve_exact(cell_count)
        .map_err(|error| resource_error(format!("carrier missing allocation failed: {error}")))?;
    missing.resize(cell_count, Some(MissingReason::Missing));
    let date_count = usize::try_from(manifest.query.expected_date_count)
        .map_err(|_| corpus_error("date count does not fit usize"))?;
    let mut participation = vec![BTreeSet::new(); date_count];
    let instrument_count = instruments.len();
    let mut dense_offset = 0usize;
    let mut present_counts = [0u64; EXPECTED_FIELDS.len()];
    let mut participation_count = 0u64;
    let mut observed_nonmember_count = 0u64;
    let mut logical = Sha256::new();
    update_lp(&mut logical, b"expr-corpus-daily-carrier.v1");
    logical.update(product.row_count.to_be_bytes());
    for batch in batches {
        let batch =
            batch.map_err(|error| corpus_error(format!("daily carrier batch failed: {error}")))?;
        let participant = downcast::<BooleanArray>(&batch, "participation")?;
        let mut channel_arrays = Vec::with_capacity(EXPECTED_FIELDS.len());
        for (channel, field) in EXPECTED_FIELDS.iter().enumerate() {
            let field_values = downcast::<Float64Array>(&batch, field)?;
            let bits = downcast::<UInt64Array>(&batch, &format!("{field}_f64_bits"))?;
            let missing_codes = downcast::<UInt8Array>(&batch, &format!("{field}_missing_code"))?;
            for row in 0..batch.num_rows() {
                let value = field_values.value(row);
                let stored_bits = bits.value(row);
                let reason = decode_missing(missing_codes.value(row), true)?;
                let is_present = reason.is_none();
                if !matches!(reason, None | Some(MissingReason::Missing)) {
                    return Err(corpus_error(
                        "accepted raw carrier permits only Present or ordinary Missing cells",
                    ));
                }
                if value.to_bits() != stored_bits
                    || (reason.is_none() && !value.is_finite())
                    || (reason.is_some() && stored_bits != f64::NAN.to_bits())
                {
                    return Err(corpus_error(format!(
                        "daily carrier field {field:?} value/bits/missing mismatch"
                    )));
                }
                let offset = channel
                    .checked_mul(rows)
                    .and_then(|offset| offset.checked_add(dense_offset))
                    .and_then(|offset| offset.checked_add(row))
                    .ok_or_else(|| resource_error("daily carrier plane offset overflow"))?;
                values[offset] = value;
                missing[offset] = reason;
                if is_present {
                    present_counts[channel] = present_counts[channel]
                        .checked_add(1)
                        .ok_or_else(|| resource_error("carrier present count overflow"))?;
                }
            }
            channel_arrays.push((field_values, missing_codes));
        }
        for row in 0..batch.num_rows() {
            let row_missing_code = channel_arrays[0].1.value(row);
            if channel_arrays
                .iter()
                .any(|(_, missing_codes)| missing_codes.value(row) != row_missing_code)
            {
                return Err(corpus_error(
                    "accepted raw carrier fields disagree on row-level observation presence",
                ));
            }
            for (field_values, missing_codes) in &channel_arrays {
                logical.update(field_values.value(row).to_bits().to_be_bytes());
                logical.update([missing_codes.value(row)]);
            }
            let is_member = participant.value(row);
            logical.update([u8::from(is_member)]);
            if is_member {
                participation_count = participation_count
                    .checked_add(1)
                    .ok_or_else(|| resource_error("carrier participation count overflow"))?;
                let absolute = dense_offset
                    .checked_add(row)
                    .ok_or_else(|| corpus_error("daily carrier dense offset overflow"))?;
                let date = absolute / instrument_count;
                let instrument = absolute % instrument_count;
                let members = participation
                    .get_mut(date)
                    .ok_or_else(|| corpus_error("daily carrier dense offset exceeds date axis"))?;
                members.insert(instruments[instrument]);
            } else if row_missing_code == 0 {
                observed_nonmember_count = observed_nonmember_count
                    .checked_add(1)
                    .ok_or_else(|| resource_error("carrier nonmember count overflow"))?;
            }
        }
        dense_offset = dense_offset
            .checked_add(batch.num_rows())
            .ok_or_else(|| corpus_error("daily carrier dense offset overflow"))?;
    }
    let logical_sha256 = logical
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    if dense_offset != rows || logical_sha256 != product.logical_sha256 {
        return Err(corpus_error(
            "daily carrier logical hash/row count mismatch",
        ));
    }
    for &present in &present_counts {
        let missing_count = product
            .row_count
            .checked_sub(present)
            .ok_or_else(|| corpus_error("carrier present count exceeds dense rows"))?;
        if present != manifest.query.expected_present_per_field
            || missing_count != manifest.query.expected_missing_per_field
        {
            return Err(corpus_error(
                "daily carrier per-field present/missing closure mismatch",
            ));
        }
    }
    if present_counts[0] != manifest.query.expected_observation_count
        || participation_count != manifest.query.expected_participation_count
        || observed_nonmember_count != manifest.query.expected_observed_nonmember_count
    {
        return Err(corpus_error(
            "daily carrier observation/participation/nonmember closure mismatch",
        ));
    }
    Ok((values, missing, participation))
}

fn update_lp(hasher: &mut Sha256, bytes: &[u8]) {
    hasher.update((bytes.len() as u64).to_be_bytes());
    hasher.update(bytes);
}

fn expected_gateway_receipt_mark(source: SourceId, at: Timestamp) -> QualityMark {
    QualityMark {
        rule: "calendar.not_tradable".into(),
        disposition: Disposition::Downgraded,
        missing: Some(MissingReason::NotTradable),
        source,
        at,
    }
}

fn checked_budget_term(label: &str, left: u64, right: u64) -> Result<u64, DataError> {
    left.checked_mul(right)
        .ok_or_else(|| resource_error(format!("{label} budget arithmetic overflow")))
}

pub fn rebind_expr_corpus_carrier(
    manifest: &Path,
    contract: &Path,
) -> Result<ExprCorpusCarrier, DataError> {
    rebind_expr_corpus_carrier_inner(manifest, contract, true)
}

/// Rebind an already-authenticated carrier for iterative cross-language
/// diagnostics while allowing the current oracle implementation to differ
/// from the historical source manifest embedded in the carrier contract.
/// It also trusts the manifest's frozen before/after ledger identity instead
/// of rescanning the entire TuShare lake on every diagnostic iteration.
pub fn rebind_expr_corpus_carrier_for_diagnostics(
    manifest: &Path,
    contract: &Path,
) -> Result<ExprCorpusCarrier, DataError> {
    rebind_expr_corpus_carrier_inner(manifest, contract, false)
}

fn rebind_expr_corpus_carrier_inner(
    manifest: &Path,
    contract: &Path,
    validate_live_sources: bool,
) -> Result<ExprCorpusCarrier, DataError> {
    let (contract, contract_sha256) = if validate_live_sources {
        ExprCorpusDataContract::load(contract)?
    } else {
        ExprCorpusDataContract::load_carrier_identity(contract)?
    };
    let (manifest_value, manifest_sha256) = parse_manifest(manifest)?;
    if manifest_value.corpus_contract_sha256 != contract_sha256
        || manifest_value.code_manifest_sha256 != contract.harness_code_manifest_sha256
        || manifest_value.query != contract.query
        || manifest_value.budgets != contract.budgets
        || manifest_value.query_contract_sha256
            != sha256_hex(&canonical_query_contract(&contract.query))
        || manifest_value.ledger_before != manifest_value.ledger_after
    {
        return Err(corpus_error("carrier manifest/contract identity mismatch"));
    }
    let manifest_root = manifest
        .parent()
        .ok_or_else(|| corpus_error("carrier manifest has no parent directory"))?;
    if manifest.file_name().and_then(|name| name.to_str()) != Some("carrier_run_v1.toml")
        || manifest_root.file_name().and_then(|name| name.to_str())
            != Some(manifest_value.run_id.as_str())
    {
        return Err(corpus_error(
            "carrier manifest filename/run_id binding mismatch",
        ));
    }
    if validate_live_sources {
        preflight_carrier_products(
            manifest_root,
            &manifest_value,
            &contract.budgets,
            true,
            true,
        )?;
    } else {
        // The accepted carrier has already passed full byte/logical-hash and
        // ledger validation. The iterative comparator still checks the exact
        // manifest product roster here, and the readers below independently
        // enforce every schema, axis, row-count, bit/missing, and Panel
        // invariant while constructing the in-memory carrier.
        validate_manifest_products(&manifest_value.query, &manifest_value.products)?;
    }
    let tushare_root = PathBuf::from(&manifest_value.root_locator_provenance);
    if !tushare_root.is_absolute() {
        return Err(corpus_error(
            "TuShare root locator provenance must be absolute",
        ));
    }
    if validate_live_sources {
        validate_snapshot_ledger(
            &manifest_value.ledger_before,
            &tushare_root,
            &contract.query,
        )?;
    }
    if manifest_value.ledger_before.effective_as_of_micros
        != contract.identity.expected_effective_as_of_micros
    {
        return Err(corpus_error(format!(
            "carrier effective as-of drifted from {}",
            contract.identity.expected_effective_as_of
        )));
    }
    let source_row = manifest_value
        .replay_startup_config
        .sources
        .iter()
        .find(|source| source.source_key == contract.identity.source_key)
        .ok_or_else(|| corpus_error("authoritative source key is absent from replay config"))?;
    if source_row.root_locator_provenance.as_deref()
        != Some(manifest_value.root_locator_provenance.as_str())
    {
        return Err(corpus_error("TuShare root locator cross-link mismatch"));
    }
    let startup = replay_startup_config(&manifest_value.replay_startup_config)?;
    let mut env = assemble(&startup)?;
    if env.sources.len() != manifest_value.replay_startup_config.sources.len() {
        return Err(corpus_error(
            "fresh replay source roster cardinality mismatch",
        ));
    }
    let mut runtime_sources = BTreeMap::new();
    for (key, source) in &env.sources {
        if runtime_sources.insert(key.as_str(), *source).is_some() {
            return Err(corpus_error("fresh replay source key is not unique"));
        }
    }
    for stable_source in &manifest_value.replay_startup_config.sources {
        let runtime_source = runtime_sources
            .get(stable_source.source_key.as_str())
            .copied()
            .ok_or_else(|| corpus_error("fresh replay source roster key mismatch"))?;
        let capabilities = env.feed.inspect_source_capabilities(runtime_source)?;
        if capabilities.source != runtime_source
            || stable_capabilities(&capabilities) != stable_source.capabilities
        {
            return Err(corpus_error(format!(
                "registered source capability projection mismatch for {:?}",
                stable_source.source_key
            )));
        }
    }
    let matching_sources = runtime_sources
        .get(contract.identity.source_key.as_str())
        .copied()
        .ok_or_else(|| corpus_error("fresh replay lacks the authoritative source key"))?;
    let source = matching_sources;
    if stable_capabilities(&env.feed.inspect_source_capabilities(source)?)
        != source_row.capabilities
    {
        return Err(corpus_error(
            "authoritative source capability projection mismatch",
        ));
    }
    verify_fresh_physical_roster(
        &env,
        &manifest_value.replay_startup_config,
        &runtime_sources,
    )?;
    let dataset = env.registry.resolve(&contract.identity.dataset_key)?;
    let descriptor = env
        .registry
        .find(&dataset)
        .ok_or_else(|| corpus_error("carrier dataset is not a physical descriptor"))?;
    let expected_storage = StorageHandle::new(contract.identity.dataset_registration_slot);
    verify_runtime_descriptor(
        &manifest_value.stable_dataset_descriptor,
        descriptor,
        dataset,
        source,
        expected_storage,
    )?;
    if manifest_value.stable_dataset_descriptor.dataset_key != contract.identity.dataset_key
        || manifest_value.stable_dataset_descriptor.source_key != contract.identity.source_key
        || manifest_value.stable_dataset_descriptor.storage_key != contract.identity.storage_key
        || manifest_value
            .stable_dataset_descriptor
            .dataset_registration_slot
            != contract.identity.dataset_registration_slot
    {
        return Err(corpus_error(
            "authoritative dataset/storage identity mismatch",
        ));
    }

    let dates = read_date_axis(manifest_root, &manifest_value)?;
    let InstrumentAxis {
        instruments,
        authority,
    } = read_instrument_axis(manifest_root, &manifest_value)?;
    if dates.len() as u64 != contract.query.expected_date_count
        || instruments.len() as u64 != contract.query.expected_symbol_count
    {
        return Err(corpus_error("carrier axes do not match the contract"));
    }
    let authority_symbols = authority
        .iter()
        .map(|(symbol, _)| symbol.as_str())
        .collect::<BTreeSet<_>>();
    if contract
        .identity
        .stock_basic_holes
        .iter()
        .any(|symbol| !authority_symbols.contains(symbol.as_str()))
    {
        return Err(corpus_error(
            "persisted carrier authority omits a frozen stock_basic hole symbol",
        ));
    }
    env.bind_expr_corpus_symbol_authority(&authority)?;
    let runtime_calendar = env.bound_calendar()?;
    if runtime_contract_dates(&runtime_calendar, &contract.query)? != dates {
        return Err(corpus_error(
            "persisted carrier date axis differs from the runtime Data calendar",
        ));
    }
    let rebound_calendar = calendar_lineage_projection(runtime_calendar.lineage());
    if rebound_calendar != manifest_value.stable_panel.calendar {
        return Err(corpus_error("fresh Data calendar lineage mismatch"));
    }
    let master = Master::new(env.archive.as_ref(), &env.registry);
    let pool = env.pool(&master);

    let runtime_version = stable_data_version_into_runtime(
        &manifest_value.stable_data_version,
        dataset,
        &contract.identity.dataset_key,
    )?;
    if manifest_value.stable_source_version.role != EXPECTED_FIELDS.join("+") {
        return Err(corpus_error("ordinary Panel source role drift"));
    }
    validate_source_version_chain(
        &manifest_value.stable_source_version,
        &manifest_value.stable_data_version,
    )?;
    let expected_source = SourceVersion::from_runtime(
        manifest_value.stable_source_version.role.clone(),
        &runtime_version,
        &env.registry,
    )?;
    if expected_source != manifest_value.stable_source_version {
        return Err(corpus_error("Data-owned SourceVersion integrity mismatch"));
    }
    let runtime_receipt = stable_receipt_into_runtime(
        &manifest_value.stable_sync_receipt,
        runtime_version.clone(),
        source,
        &contract.identity.source_key,
        dataset,
        &contract.identity.dataset_key,
    )?;
    if runtime_receipt.receipt.version != runtime_version
        || runtime_receipt.cursor.source != source
        || runtime_receipt.cursor.dataset != dataset
        || !matches!(runtime_receipt.cursor.position, CursorPosition::Offset(0))
    {
        return Err(corpus_error("accepted TuShare receipt replay mismatch"));
    }
    let receipt_micros = four_product_receipt_micros(&manifest_value.ledger_before)?;
    if runtime_version.schema.major != 1
        || runtime_version.schema.minor != 0
        || runtime_version.created_at.micros() != receipt_micros
        || runtime_version.supersedes.is_some()
        || !manifest_value.stable_source_version.predecessors.is_empty()
        || manifest_value.stable_source_version.current.sequence != 0
        || receipt_micros != runtime_receipt.cursor.updated_at.micros()
        || receipt_micros != manifest_value.ledger_before.effective_as_of_micros
    {
        return Err(corpus_error(
            "four-prerequisite receipt timestamp and five-product carrier as-of diverge",
        ));
    }
    if runtime_receipt.receipt.marks
        != vec![expected_gateway_receipt_mark(
            source,
            Timestamp::from_micros(receipt_micros),
        )]
    {
        return Err(corpus_error(
            "persisted receipt does not contain the exact ordinary Gateway mark stream",
        ));
    }
    let reprojected_receipt = stable_receipt_from_runtime(
        &runtime_receipt,
        &contract.identity.source_key,
        &contract.identity.dataset_key,
        &manifest_value.stable_data_version,
    )?;
    if reprojected_receipt != manifest_value.stable_sync_receipt {
        return Err(corpus_error("stable SyncReceipt round-trip mismatch"));
    }

    read_lineage_ordinals(
        manifest_root,
        &manifest_value,
        &manifest_value.stable_data_version,
    )?;
    read_panel_marks(manifest_root, &manifest_value)?;
    let (values, missing, participation_members) =
        read_daily_carrier(manifest_root, &manifest_value, &instruments)?;
    if participation_members
        .iter()
        .any(|members| members.len() > 4_000)
        || participation_members
            .iter()
            .flat_map(|members| members.iter().copied())
            .collect::<BTreeSet<_>>()
            != instruments.iter().copied().collect::<BTreeSet<_>>()
    {
        return Err(corpus_error(
            "persisted cap_top(4000) participation sets do not close to the full axis union",
        ));
    }

    let mut symbols_by_id = BTreeMap::new();
    for (symbol, id) in &authority {
        symbols_by_id.insert(*id, symbol.clone());
    }
    let participation_mask = dates
        .iter()
        .zip(&participation_members)
        .map(|(date, members)| {
            let symbols = members
                .iter()
                .map(|instrument| {
                    symbols_by_id
                        .get(&instrument.as_u64())
                        .cloned()
                        .ok_or_else(|| {
                            corpus_error("participation references an unknown instrument")
                        })
                })
                .collect::<Result<BTreeSet<_>, DataError>>()?;
            let civil_date = Date::try_from(*date).map_err(|e| corpus_error(e.to_string()))?;
            Ok((civil_date, symbols))
        })
        .collect::<Result<Vec<_>, DataError>>()?;
    let participation_owner = super::universe::UniverseLake::participation_fingerprint(
        &contract.query.participation_base,
        &contract.query.participation_excludes,
        &participation_mask,
    );
    if participation_owner != manifest_value.stable_panel.participation_fingerprint {
        return Err(corpus_error(
            "Data-owned participation fingerprint mismatch",
        ));
    }
    let participation_raw = participation_component(&participation_owner, dates.len())?;
    let participation_hex = participation_raw
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    if participation_hex != manifest_value.participation_component_sha256 {
        return Err(corpus_error("participation component digest mismatch"));
    }
    let calendar_digest = calendar_lineage_digest(&manifest_value.stable_panel.calendar);
    let expected_mask = carrier_mask_fingerprint(
        &manifest_value.ledger_before.five_product_ledger_sha256,
        &participation_owner,
        &manifest_value.symbol_authority_sha256,
        &manifest_value.query_contract_sha256,
        &calendar_digest,
    )?;
    if expected_mask != manifest_value.carrier_mask_fingerprint
        || expected_mask != manifest_value.pool_contract.mask_fingerprint
        || manifest_value.pool_contract.instrument_ids
            != instruments
                .iter()
                .copied()
                .map(InstrumentId::as_u64)
                .map(|id| id.to_string())
                .collect::<Vec<_>>()
        || manifest_value.pool_contract.include_delisted
        || manifest_value.pool_contract.permission_floor != "Full"
    {
        return Err(corpus_error("explicit Pool contract identity mismatch"));
    }
    let pool_contract = PoolContract {
        base: PoolBase::Explicit(instruments.clone()),
        include_delisted: false,
        permission_floor: Permission::Full,
        mask_fingerprint: Some(expected_mask),
    };
    let pool_fingerprint = crate::feed::pool::pool_contract_fingerprint(&pool_contract)?;
    if pool_fingerprint != manifest_value.pool_contract.contract_fingerprint
        || pool_fingerprint != manifest_value.stable_panel.explicit_universe_fingerprint
    {
        return Err(corpus_error("Pool snapshot fingerprint mismatch"));
    }
    let as_of = Timestamp::from_micros(manifest_value.stable_panel.as_of_micros);
    let visibility = VisibilityCtx::Research(ResearchCtx::new(
        ResearchCutoff::at(Timestamp::from_micros(u64::MAX)),
        0,
    ));
    let snapshot = pool.snapshot(&visibility, as_of, &pool_contract)?;
    if snapshot.members != instruments
        || snapshot.version
            != (PoolSnapshotVersion::ExplicitContract {
                fingerprint: pool_fingerprint.clone(),
            })
    {
        return Err(corpus_error("fresh Pool explicit snapshot mismatch"));
    }

    let date_axis_logical = &manifest_product(&manifest_value, "date_axis")?.logical_sha256;
    let instrument_axis_logical =
        &manifest_product(&manifest_value, "instrument_axis")?.logical_sha256;
    if manifest_value.stable_panel.schema_version != "panel-version.v1"
        || manifest_value.stable_panel.market != "CN"
        || manifest_value.stable_panel.frequency != "1d"
        || manifest_value.stable_panel.fields != EXPECTED_FIELDS
        || manifest_value.stable_panel.field_authority_sha256
            != field_authority_digest(&EXPECTED_FIELDS)
        || &manifest_value.stable_panel.date_axis_logical_sha256 != date_axis_logical
        || &manifest_value.stable_panel.instrument_axis_logical_sha256 != instrument_axis_logical
        || manifest_value.stable_panel.price_basis != "Raw"
        || manifest_value.stable_panel.methodology_version.kind != "none"
        || manifest_value.stable_panel.as_of_micros
            != manifest_value.ledger_before.effective_as_of_micros
        || manifest_value.stable_panel.calendar.source_name != contract.identity.calendar_source
    {
        return Err(corpus_error("stable Panel header mismatch"));
    }
    let core = PanelCore::try_new(
        EXPECTED_FIELDS.len(),
        dates.clone(),
        instruments.clone(),
        values,
        missing,
    )?;
    let wire = PanelWire::from_core(&core);
    drop(core);
    let stable_panel_owner = StablePanelVersion {
        security_code_history: None,
        schema_version: "panel-version.v1".into(),
        market: "CN".into(),
        frequency_code: "1d".into(),
        fields: EXPECTED_FIELDS
            .iter()
            .map(|field| (*field).into())
            .collect(),
        dates: dates.clone(),
        instruments: instruments.clone(),
        inputs: instruments
            .iter()
            .map(|instrument| StablePanelInputVersion {
                instrument: *instrument,
                fields: EXPECTED_FIELDS
                    .iter()
                    .map(|field| (*field).into())
                    .collect(),
                source: manifest_value.stable_source_version.clone(),
            })
            .collect(),
        as_of_micros: as_of.micros(),
        calendar: StableCalendarVersion {
            source_name: manifest_value.stable_panel.calendar.source_name.clone(),
            market: manifest_value.stable_panel.calendar.market.clone(),
            calendar_kind: match manifest_value.stable_panel.calendar.kind.as_str() {
                "Trading" => "trading",
                "Publication" => "publication",
                "ConnectChannel" => "connect_channel",
                other => return Err(corpus_error(format!("unknown calendar kind {other:?}"))),
            }
            .into(),
            version_code: match manifest_value.stable_panel.calendar.version.as_str() {
                "Official" => "official",
                "Forecast" => "forecast",
                other => {
                    return Err(corpus_error(format!("unknown calendar version {other:?}")));
                }
            }
            .into(),
            published_at_micros: manifest_value.stable_panel.calendar.published_at_micros,
            rule_schema: manifest_value.stable_panel.calendar.rule_schema.clone(),
            content_fingerprint: manifest_value
                .stable_panel
                .calendar
                .content_fingerprint
                .clone(),
        },
        universe: Some(StableUniverseVersion::ExplicitContract {
            contract_fingerprint: pool_fingerprint,
        }),
        participation_fingerprint: Some(participation_owner.clone()),
        price_basis: StablePriceBasis::Raw,
        methodology_version: None,
        fingerprint: manifest_value.stable_panel.panel_fingerprint.clone(),
    };
    let panel = stable_panel_owner.try_into_panel(&wire, &env.registry)?;
    Ok(ExprCorpusCarrier {
        dataset,
        panel,
        participation_members,
        participation_fingerprint: participation_owner,
        participation_min_count: 0,
        symbol_authority_sha256: manifest_value.symbol_authority_sha256,
        carrier_manifest_sha256: manifest_sha256,
        corpus_contract_sha256: contract_sha256,
        code_manifest_sha256: manifest_value.code_manifest_sha256,
        query_contract_sha256: manifest_value.query_contract_sha256,
        panel_version_sha256: manifest_value.stable_panel.panel_fingerprint,
        budgets: manifest_value.budgets,
    })
}

#[cfg(test)]
mod expr_corpus_export_tests {
    use super::*;

    fn frozen_query() -> ExprCorpusQueryContract {
        ExprCorpusQueryContract {
            market: "CN".into(),
            frequency: "1d".into(),
            adjustment: "raw".into(),
            history_start: "2018-01-01".into(),
            compare_start: "2018-01-01".into(),
            end: "2024-12-31".into(),
            participation_base: "cap_top(4000)".into(),
            participation_excludes: vec![],
            participation_min_count: 0,
            expected_date_count: 1_699,
            expected_symbol_count: 5_312,
            expected_dense_row_count: 9_025_088,
            expected_daily_union_symbol_count: 5_580,
            expected_observation_count: 7_296_072,
            expected_participation_count: 6_521_213,
            expected_observed_nonmember_count: 774_859,
            expected_present_per_field: 7_296_072,
            expected_missing_per_field: 1_729_016,
            fields: EXPECTED_FIELDS
                .iter()
                .map(|field| (*field).into())
                .collect(),
        }
    }

    fn frozen_budgets() -> ExprCorpusBudgets {
        ExprCorpusBudgets {
            resident_memory_budget_bytes: 12_884_901_888,
            local_artifact_budget_bytes: 42_949_672_960,
            free_space_reserve_bytes: 12_884_901_888,
            max_admitted_cases: 256,
            max_dense_rows_per_case: 9_025_088,
            max_result_cells_per_implementation: 2_310_422_528,
            max_discrepancy_rows: 1_048_576,
            max_encoded_discrepancy_detail_bytes: 1_024,
            max_discrepancy_detail_artifact_bytes: 2_147_483_648,
            parquet_row_group_days: 17,
            parquet_writer_buffer_bytes: 268_435_456,
            parquet_reader_buffer_bytes: 268_435_456,
            physical_format_allowance_bytes: 4_294_967_296,
        }
    }

    fn frozen_contract() -> ExprCorpusDataContract {
        ExprCorpusDataContract {
            schema_version: CONTRACT_SCHEMA.into(),
            harness_code_manifest_sha256: "11".repeat(32),
            query: frozen_query(),
            budgets: frozen_budgets(),
            parquet: ExprCorpusParquetContract {
                compression: "zstd:3".into(),
                statistics: "none".into(),
                dictionary: "disabled".into(),
                writer_version: "2.0".into(),
                arrow_schema_metadata_key: "symbol_authority_sha256".into(),
                canonical_nan_bits: f64::NAN.to_bits(),
                present_missing_code: 0,
                missing_code: 1,
                not_tradable_code: 2,
                zero_code: 3,
                not_in_universe_code: 4,
            },
            identity: ExprCorpusIdentityContract {
                source_key: "tushare_expr_corpus".into(),
                dataset_key: "stock_1d_expr_corpus".into(),
                storage_key: "stock_1d_expr_corpus".into(),
                dataset_registration_slot: 1,
                calendar_source: "tushare_expr_corpus".into(),
                physical_partition_keys: vec!["trade_date".into()],
                source_products: FIVE_PRODUCTS.iter().map(|value| (*value).into()).collect(),
                receipt_prerequisites: FOUR_RECEIPT_PRODUCTS
                    .iter()
                    .map(|value| (*value).into())
                    .collect(),
                expected_effective_as_of: "2026-08-26T20:42:43.353706Z".into(),
                expected_effective_as_of_micros: 1_787_776_963_353_706,
                stock_basic_holes: vec!["000022.SZ".into(), "000043.SZ".into(), "300114.SZ".into()],
                fnv_offset_basis_hex: "cbf29ce484222325".into(),
                fnv_prime_hex: "00000100000001b3".into(),
                pool_include_delisted: false,
                pool_permission_floor: "Full".into(),
                methodology_kind: "none".into(),
            },
        }
    }

    fn product(
        role: &str,
        relative_path: &str,
        schema_id: &str,
        row_count: u64,
    ) -> CarrierProductV1 {
        CarrierProductV1 {
            role: role.into(),
            relative_path: relative_path.into(),
            schema_id: schema_id.into(),
            row_count,
            byte_length: 1,
            byte_sha256: "22".repeat(32),
            logical_sha256: "33".repeat(32),
        }
    }

    fn frozen_products() -> Vec<CarrierProductV1> {
        vec![
            product(
                "date_axis",
                "date_axis.parquet",
                "expr-corpus-date-axis.v1",
                1_699,
            ),
            product(
                "instrument_axis",
                "instrument_axis.parquet",
                "expr-corpus-instrument-axis.v1",
                5_312,
            ),
            product(
                "panel_input_lineage",
                "panel_input_lineage.parquet",
                "expr-corpus-panel-input-lineage.v1",
                5_312,
            ),
            product(
                "daily_carrier",
                "daily_carrier.parquet",
                "expr-corpus-daily-carrier.v1",
                9_025_088,
            ),
            product(
                "panel_marks",
                "panel_marks.parquet",
                "expr-corpus-panel-marks.v1",
                0,
            ),
        ]
    }

    #[test]
    fn fnv_owner_and_independent_law_match_real_symbols() {
        for symbol in ["000001.SZ", "000002.SZ", "600000.SH", "430047.BJ"] {
            assert_eq!(
                stable_instrument_id_fvn1a(symbol),
                crate::storage::sources::stable_instrument_id(symbol).as_u64()
            );
        }
        assert!(stable_instrument_id_fvn1a("000002.SZ") < stable_instrument_id_fvn1a("000001.SZ"));
    }

    #[test]
    fn frozen_contract_and_budget_boundaries_fail_closed() {
        let contract = frozen_contract();
        contract.validate().unwrap();
        contract
            .budgets
            .validate(contract.query.expected_dense_row_count)
            .unwrap();

        let over_rows = contract.budgets.clone();
        assert!(over_rows.validate(9_025_089).is_err());
        let mut over_cases = contract.budgets.clone();
        over_cases.max_admitted_cases = 257;
        assert!(over_cases.validate(9_025_088).is_err());
        let mut zero = contract.budgets.clone();
        zero.parquet_row_group_days = 0;
        assert!(zero.validate(9_025_088).is_err());
        let mut overflow = contract.budgets.clone();
        overflow.max_admitted_cases = u64::MAX;
        assert!(overflow.validate(9_025_088).is_err());
        let mut oversized_subcap = contract.budgets.clone();
        oversized_subcap.max_discrepancy_detail_artifact_bytes =
            oversized_subcap.physical_format_allowance_bytes + 1;
        assert!(oversized_subcap.validate(9_025_088).is_err());
    }

    #[test]
    fn strict_manifest_product_roster_rejects_every_escape() {
        let query = frozen_query();
        let products = frozen_products();
        validate_manifest_products(&query, &products).unwrap();

        let mut reordered = products.clone();
        reordered.swap(0, 1);
        assert!(validate_manifest_products(&query, &reordered).is_err());
        let mut extra = products.clone();
        extra.push(products[0].clone());
        assert!(validate_manifest_products(&query, &extra).is_err());
        let mut escaped = products.clone();
        escaped[0].relative_path = "../date_axis.parquet".into();
        assert!(validate_manifest_products(&query, &escaped).is_err());
        let mut wrong_hash = products.clone();
        wrong_hash[0].byte_sha256 = "AA".repeat(32);
        assert!(validate_manifest_products(&query, &wrong_hash).is_err());
        let mut empty_file = products;
        empty_file[4].byte_length = 0;
        assert!(validate_manifest_products(&query, &empty_file).is_err());
    }

    #[test]
    fn stable_pool_preserves_unsigned_ids_above_toml_integer_range() {
        let stable = StablePoolContractV1 {
            instrument_ids: vec!["5627398504896957286".into(), "12198176784664379669".into()],
            include_delisted: false,
            permission_floor: "Full".into(),
            mask_fingerprint: format!("carrier_mask_fingerprint_v1:{}", "44".repeat(32)),
            contract_fingerprint: "55".repeat(32),
        };
        let encoded = toml::to_string(&stable).unwrap();
        assert!(encoded.contains("\"12198176784664379669\""));
        assert_eq!(
            toml::from_str::<StablePoolContractV1>(&encoded).unwrap(),
            stable
        );
    }

    #[test]
    fn receipt_codec_distinguishes_order_and_all_position_tags() {
        let marks = vec![StableQualityMarkV1 {
            rule: "calendar.not_tradable".into(),
            disposition: "Downgraded".into(),
            missing: Some("NotTradable".into()),
            source_key: "tushare".into(),
            at_micros: 17,
        }];
        let mark_digest = stable_marks_digest(&marks).unwrap();
        let make = |position| {
            let mut value = StableSyncReceiptV1 {
                receipt_data_version_sha256: "11".repeat(32),
                marks: marks.clone(),
                ordered_receipt_marks_sha256: mark_digest.clone(),
                cursor_source_key: "tushare".into(),
                cursor_dataset_key: "stock_1d".into(),
                position,
                updated_at_micros: 19,
                stable_sync_receipt_sha256: String::new(),
            };
            value.stable_sync_receipt_sha256 = stable_receipt_digest(&value).unwrap();
            value
        };
        let offset = make(StableCursorPositionV1 {
            kind: "offset".into(),
            offset: Some(0),
            key_watermark: None,
            time_watermark_micros: None,
        });
        let key = make(StableCursorPositionV1 {
            kind: "key_watermark".into(),
            offset: None,
            key_watermark: Some("a".into()),
            time_watermark_micros: None,
        });
        let time = make(StableCursorPositionV1 {
            kind: "time_watermark".into(),
            offset: None,
            key_watermark: None,
            time_watermark_micros: Some(u64::MAX),
        });
        assert_ne!(
            offset.stable_sync_receipt_sha256,
            key.stable_sync_receipt_sha256
        );
        assert_ne!(
            key.stable_sync_receipt_sha256,
            time.stable_sync_receipt_sha256
        );
        let mut reversed = vec![marks[0].clone(), marks[0].clone()];
        reversed[0].rule = "first".into();
        reversed[1].rule = "second".into();
        let original = stable_marks_digest(&reversed).unwrap();
        reversed.reverse();
        assert_ne!(original, stable_marks_digest(&reversed).unwrap());
    }

    #[test]
    fn participation_component_rejects_wrong_count_and_uppercase() {
        let good = format!("n=1699:h={}", "ab".repeat(32));
        assert_eq!(participation_component(&good, 1699).unwrap(), [0xab; 32]);
        assert!(participation_component(&good, 1700).is_err());
        let upper = format!("n=1699:h={}", "AB".repeat(32));
        assert!(participation_component(&upper, 1699).is_err());
        assert!(participation_component("n=1699:h=ab", 1699).is_err());
        assert!(participation_component(&format!("n=1699:h={}", "ab".repeat(33)), 1699).is_err());
    }

    #[test]
    fn recursive_data_version_domain_occurs_once_and_nested_tamper_rejects() {
        let leaf = DataVersion {
            dataset: DatasetHandle::new(91),
            schema: SchemaVersion { major: 1, minor: 2 },
            fingerprint: "leaf".into(),
            created_at: Timestamp::from_micros(7),
            supersedes: None,
        };
        let runtime = DataVersion {
            dataset: DatasetHandle::new(91),
            schema: SchemaVersion { major: 3, minor: 4 },
            fingerprint: "current".into(),
            created_at: Timestamp::from_micros(11),
            supersedes: Some(Box::new(leaf)),
        };
        let mut stable =
            stable_data_version_from_runtime(&runtime, "stock_1d_expr_corpus").unwrap();
        let mut expected = CanonicalBytes::default();
        expected.text(DATA_VERSION_DOMAIN);
        expected.text("stock_1d_expr_corpus");
        expected.u32(3);
        expected.u32(4);
        expected.text("current");
        expected.u64(11);
        expected.u8(1);
        expected.text("stock_1d_expr_corpus");
        expected.u32(1);
        expected.u32(2);
        expected.text("leaf");
        expected.u64(7);
        expected.u8(0);
        assert_eq!(stable.stable_data_version_sha256, sha256_hex(&expected.0));
        stable
            .supersedes
            .as_mut()
            .unwrap()
            .stable_data_version_sha256 = "00".repeat(32);
        assert!(
            stable_data_version_into_runtime(
                &stable,
                DatasetHandle::new(1),
                "stock_1d_expr_corpus"
            )
            .is_err()
        );
    }

    #[test]
    fn runtime_provenance_numbers_and_locator_do_not_enter_stable_digests() {
        let contract = StableDataContractV1 {
            fields: vec![],
            timestamp_zone: "Utc".into(),
            timestamp_bar_endpoint: "Close".into(),
            timestamp_precision: "Micro".into(),
            missing_three_state: true,
            missing_max_consecutive: 0,
            missing_min_coverage_f64_bits: 1.0f64.to_bits(),
            cross_rules: vec![],
            default_trade_phases: vec![],
            allow_auction: false,
            allow_after_hours: false,
            block_isolated: true,
            frequency_source: "Direct".into(),
            aggregated_from: None,
            coverage_start_days: None,
            coverage_end_days: None,
            coverage_gaps: vec![],
            rounding_method: "HalfUp".into(),
            rounding_digits: 4,
            supply_status: "Active".into(),
            supply_since_micros: None,
            day_price: "Close".into(),
            limit_benchmark: "PrevClose".into(),
        };
        let descriptor = StableDatasetDescriptorV1 {
            dataset_key: "stock_1d_expr_corpus".into(),
            export_dataset_handle_provenance_u64: Some(1),
            export_storage_handle_provenance_u64: Some(1),
            source_key: "tushare_expr_corpus".into(),
            storage_key: "stock_1d_expr_corpus".into(),
            dataset_registration_slot: 1,
            name: "stock_1d_expr_corpus".into(),
            market: "CN".into(),
            asset_class: "Equity".into(),
            contract,
            caliber_entries: vec![],
            disclosure_ready_by: "close".into(),
            disclosure_pit_rule: "EarliestKnowable".into(),
            frequency: "1d".into(),
            stable_dataset_descriptor_sha256: String::new(),
        };
        let descriptor_digest = stable_descriptor_digest(&descriptor);
        let mut changed = descriptor.clone();
        changed.export_dataset_handle_provenance_u64 = Some(u64::MAX);
        changed.export_storage_handle_provenance_u64 = None;
        assert_eq!(stable_descriptor_digest(&changed), descriptor_digest);

        let mut source = ReplaySourceDeclV1 {
            registration_ordinal: 0,
            source_key: "tushare_expr_corpus".into(),
            kind: "tushare".into(),
            transport: "FileScan".into(),
            root_locator_provenance: Some("/first/local/root".into()),
            export_source_id_provenance_u64: Some(1),
            params: vec![],
            rename: vec![],
            derive: vec![],
            capabilities: StableSourceCapabilitiesV1 {
                capability_tags: vec!["FileScan".into()],
                schema_map_entries: vec![],
                derived_fields: vec![],
            },
            source_descriptor_sha256: String::new(),
        };
        let source_digest = sha256_hex(&canonical_source_descriptor(&source));
        source.root_locator_provenance = Some("/different/local/root".into());
        source.export_source_id_provenance_u64 = Some(u64::MAX);
        assert_eq!(
            sha256_hex(&canonical_source_descriptor(&source)),
            source_digest
        );
    }

    #[cfg(unix)]
    #[test]
    fn snapshot_walk_rejects_symlinked_source_entries() {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir().unwrap();
        let product = directory.path().join("daily");
        let partition = product.join("trade_date=20180102");
        fs::create_dir_all(&partition).unwrap();
        let parquet = partition.join("20180102.parquet");
        fs::write(&parquet, b"source-identity-anchor").unwrap();
        assert_eq!(
            strict_walk_parquet(&product).unwrap(),
            vec![parquet.clone()]
        );

        let linked = partition.join("linked.parquet");
        symlink(&parquet, &linked).unwrap();
        assert!(strict_walk_parquet(&product).is_err());
        assert!(require_owned_regular_file(&linked, "test source").is_err());
    }

    #[test]
    fn stable_panel_methodology_is_a_closed_nested_table() {
        let header = StablePanelHeaderV1 {
            schema_version: "panel-version.v1".into(),
            market: "CN".into(),
            frequency: "1d".into(),
            fields: EXPECTED_FIELDS
                .iter()
                .map(|field| (*field).into())
                .collect(),
            field_authority_sha256: field_authority_digest(&EXPECTED_FIELDS),
            date_axis_logical_sha256: "11".repeat(32),
            instrument_axis_logical_sha256: "22".repeat(32),
            as_of_micros: 1,
            calendar: StableCalendarLineageV1 {
                source_name: "tushare_expr_corpus".into(),
                market: "CN".into(),
                kind: "Trading".into(),
                version: "Official".into(),
                published_at_micros: 1,
                rule_schema: "cn_equity_sessions.v1".into(),
                content_fingerprint: "calendar".into(),
            },
            explicit_universe_fingerprint: "pool".into(),
            participation_fingerprint: format!("n=1699:h={}", "ab".repeat(32)),
            price_basis: "Raw".into(),
            methodology_version: StableMethodologyVersionV1 {
                kind: "none".into(),
            },
            panel_fingerprint: "panel".into(),
        };
        let encoded = toml::to_string(&header).unwrap();
        assert!(encoded.contains("[methodology_version]"));
        assert!(!encoded.contains("methodology_kind"));
        let invalid = encoded.replace("[methodology_version]", "methodology_kind = \"none\"");
        assert!(toml::from_str::<StablePanelHeaderV1>(&invalid).is_err());
    }
}
