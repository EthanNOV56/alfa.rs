//! CR-115 read-only availability inspection through the configured Data owners.
//! Host paths are deliberately absent from the returned dependency identity.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;
use std::path::Path;

use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::LegacyResearchEnvExt;
use super::universe::UniverseDefinition;
use crate::legacy::research::lake_lock::{FetchState, get_str};
use crate::storage::sources::tushare::hive::{full_product, partition_file};
use crate::storage::sources::tushare::source::TushareHiveSource;
use crate::{AssembledDataEnv, CleanRows, DataError, TypedValue};
use alfars_core::time::{Date, DateRange, Frequency};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DailyFieldCoverage {
    pub unit: String,
    pub first_observation: Option<Date>,
    pub last_observation: Option<Date>,
    pub observed_cells: u64,
    pub unavailable_cells: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DailyCoverageDay {
    pub date: Date,
    pub members: usize,
    pub raw_available: bool,
    pub observations_available: bool,
    pub execution_available: bool,
    pub observed_fields: BTreeMap<String, u64>,
    pub issues: Vec<String>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExecutionFingerprintVersion {
    #[default]
    #[serde(rename = "primary_v4")]
    PrimaryV4,
    #[serde(rename = "historical_v5")]
    HistoricalV5,
    #[serde(rename = "code_history_v6")]
    CodeHistoryV6,
}

impl ExecutionFingerprintVersion {
    fn is_primary_v4(&self) -> bool {
        *self == Self::PrimaryV4
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DailyFactorCoverage {
    pub dataset: String,
    pub source: String,
    pub fields: BTreeMap<String, DailyFieldCoverage>,
    pub observation_versions: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub listing_source: Option<super::universe::ListingSource>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "super::security_code_history::deserialize_present_snapshot"
    )]
    pub security_code_history: Option<super::SecurityCodeHistorySnapshot>,
    #[serde(
        default,
        skip_serializing_if = "ExecutionFingerprintVersion::is_primary_v4"
    )]
    pub execution_fingerprint_version: ExecutionFingerprintVersion,
    pub content_fingerprint: String,
    pub calendar_fingerprint: String,
    pub universe: UniverseDefinition,
    pub symbols: Vec<String>,
    pub days: Vec<DailyCoverageDay>,
    pub largest_partition_allocation_bytes: u64,
}

impl DailyFactorCoverage {
    pub fn research_as_of(&self) -> Option<alfars_core::time::Timestamp> {
        self.security_code_history
            .as_ref()
            .map(|context| alfars_core::time::Timestamp::from_micros(context.run_cutoff_micros()))
            .or_else(|| self.listing_source.as_ref().map(|source| source.as_of))
    }
}

fn error(message: impl Into<String>) -> DataError {
    DataError::Contract {
        detail: format!("factor coverage: {}", message.into()),
    }
}

pub(super) fn workspace_sum(parts: &[u64]) -> Result<u64, DataError> {
    parts
        .iter()
        .try_fold(0_u64, |sum, n| sum.checked_add(*n))
        .ok_or_else(|| error("coverage workspace overflow"))
}

pub(super) fn workspace_admit(phase: &str, minimum: u64, grant: u64) -> Result<(), DataError> {
    if minimum > grant {
        return Err(DataError::ResourceLimit {
            detail: format!(
                "coverage workspace phase={phase} minimum={minimum} grant={grant} shortfall={}",
                minimum - grant,
            ),
        });
    }
    Ok(())
}

/// Scalar sufficient requirements, not a source identity or a retained manifest.
/// The same plan admits both real rechecks and the pre-dense history envelope.
#[derive(Debug, Clone, serde::Serialize)]
pub(super) struct CoverageRecheckPlan {
    pub context: u64,
    pub metadata: u64,
    // Diagnostic components already included below, never extra additions.
    pub current_calendar: u64,
    pub listing_calendar: u64,
    pub listing_retained: u64,
    pub listing_peak: u64,
    pub index_pair: u64,
    pub execution_retained: u64,
    pub execution_peak: u64,
    pub partition_peak: u64,
    pub rank_peak: u64,
    pub canonical_peak: u64,
    pub query_open_peak: u64,
    pub peak: u64,
}

impl CoverageRecheckPlan {
    pub fn admit(&self, phase: &str, grant: u64) -> Result<(), DataError> {
        eprintln!(
            "COVERAGE_WORKSPACE phase={phase} grant={grant} minimum={} slack={} terms={self:?}",
            self.peak,
            i128::from(grant) - i128::from(self.peak)
        );
        workspace_admit(phase, self.peak, grant)
    }
}

// Tree-node allowances are the existing 512/2048-byte listing/axis bounds.
// Count every copied day and string; no populated-length serialization is
// mistaken for the coverage clone's heap capacity.
fn recheck_metadata(
    expected: &DailyFactorCoverage,
    required: &BTreeMap<String, String>,
) -> Result<u64, DataError> {
    let mut bytes = workspace_sum(&[
        65536,
        (expected.days.len() as u64)
            .checked_mul(256)
            .ok_or_else(|| error("coverage date metadata overflow"))?,
    ])?;
    for symbol in &expected.symbols {
        bytes = workspace_sum(&[
            bytes,
            2048,
            (symbol.len() as u64)
                .checked_mul(8)
                .ok_or_else(|| error("coverage symbol metadata overflow"))?,
        ])?;
    }
    for (name, unit) in required {
        // Covers the history caller's constructed required-fields map, the
        // output fields map, lookup slots and field-name/JSON temporaries.
        // It is reserved before any footer parser, even though required is
        // borrowed by this routine rather than allocated here.
        bytes = workspace_sum(&[
            bytes,
            2048,
            workspace_sum(&[name.len() as u64, unit.len() as u64])?
                .checked_mul(8)
                .ok_or_else(|| error("coverage field metadata overflow"))?,
        ])?;
    }
    for day in &expected.days {
        for name in day.observed_fields.keys() {
            bytes = workspace_sum(&[bytes, 512, name.len() as u64])?;
        }
        for issue in &day.issues {
            bytes = workspace_sum(&[
                bytes,
                2 * std::mem::size_of::<String>() as u64,
                issue.len() as u64,
            ])?;
        }
    }
    for (table, version) in &expected.observation_versions {
        // Original and closing snapshots plus their hash encoding.
        bytes = workspace_sum(&[
            bytes,
            2048,
            workspace_sum(&[table.len() as u64, version.len() as u64])?
                .checked_mul(8)
                .ok_or_else(|| error("coverage observation metadata overflow"))?,
        ])?;
    }
    Ok(bytes)
}

fn coverage_needs_basic(capabilities: &crate::SourceCapabilities, ranked: bool) -> bool {
    ranked
        || capabilities.schema_map.entries.iter().any(|field| {
            !matches!(
                field.source_column.as_str(),
                "ts_code"
                    | "trade_date"
                    | "open"
                    | "high"
                    | "low"
                    | "close"
                    | "pre_close"
                    | "vol"
                    | "amount"
                    | "adj_factor"
            )
        })
}

pub(super) trait FactorCoveragePlanEnvExt {
    fn coverage_recheck_plan(
        &self,
        expected: &DailyFactorCoverage,
        required: &BTreeMap<String, String>,
        cap: u64,
        lease: &crate::legacy::research::lake_lock::FetchLock,
    ) -> Result<CoverageRecheckPlan, DataError>;
}

impl FactorCoveragePlanEnvExt for AssembledDataEnv {
    fn coverage_recheck_plan(
        &self,
        expected: &DailyFactorCoverage,
        required: &BTreeMap<String, String>,
        cap: u64,
        _lease: &crate::legacy::research::lake_lock::FetchLock,
    ) -> Result<CoverageRecheckPlan, DataError> {
        let context = self.code_history_budget(&expected.source, 4, cap)?;
        let handle = self.registry.resolve(&expected.dataset)?;
        let descriptor = self.registry.descriptor(&handle);
        let capabilities = self.feed.inspect_source_capabilities(descriptor.source)?;
        let ranked = expected.universe.base == "free_cap_top(4000)";
        let basic = coverage_needs_basic(&capabilities, ranked);
        let binding = binding_bytes(&capabilities, descriptor)?.len() as u64;
        let mut schema_owner = std::mem::size_of::<crate::SourceCapabilities>() as u64;
        for entry in &capabilities.schema_map.entries {
            schema_owner = workspace_sum(&[
                schema_owner,
                std::mem::size_of::<crate::SchemaMapEntry>() as u64,
                entry.source_column.len() as u64,
                entry.field.as_str().len() as u64,
                entry.unit_from.as_ref().map_or(0, |s| s.len()) as u64,
            ])?;
        }
        for field in &capabilities.derived_fields {
            schema_owner = workspace_sum(&[
                schema_owner,
                std::mem::size_of::<crate::FieldName>() as u64,
                field.as_str().len() as u64,
            ])?;
        }
        schema_owner = workspace_sum(&[
            schema_owner,
            (capabilities.capabilities.len() as u64)
                .checked_mul(std::mem::size_of::<crate::Capability>() as u64)
                .ok_or_else(|| error("capability metadata overflow"))?,
        ])?;
        // Capabilities and source schema clones plus the transient canonical
        // binding wire. Descriptor/registry are borrowed from the caller.
        let mut metadata = workspace_sum(&[
            recheck_metadata(expected, required)?,
            schema_owner,
            schema_owner,
            binding,
        ])?;
        let root = self.strict_tushare_root(&expected.source)?;
        workspace_admit(
            "metadata_planning",
            workspace_sum(&[context, metadata, 1])?,
            cap,
        )?;
        let mut scratch = cap - context - metadata;
        // This is a real residual operational grant before each serial footer
        // parser. Parquet's internal metadata allocator remains an inherited
        // dependency boundary; this is not a universal arbitrary-footer bound.
        eprintln!(
            "COVERAGE_WORKSPACE phase=metadata_planning context={context} metadata={metadata} scratch={scratch}"
        );
        let (_, calendar) = file_allocation(
            &full_product(&root.join("hive"), "trade_cal"),
            "trade_cal",
            scratch,
        )?;
        // source.bound_calendar returns a retained calendar distinct from the
        // lake's lazy calendar cache. begin_bounded_read's raw calendar is a
        // separate, short-lived query-open decoder below.
        metadata = workspace_sum(&[metadata, calendar])?;
        workspace_admit(
            "calendar_metadata",
            workspace_sum(&[context, metadata, 1])?,
            cap,
        )?;
        scratch = cap - context - metadata;
        let lake = self.universe_lake_as_of(expected.research_as_of())?;
        let (listing_retained, listing_peak) = if let Some(source) = &expected.listing_source {
            lake.listing_workspace(source.as_of, scratch as usize)
                .map_err(|e| error(e.to_string()))?
        } else {
            (0, 0)
        };
        drop(lake);
        let (_, index_path) = selected_index_path(&root)?;
        let (_, index_pit) = file_allocation(&index_path, "selected index PIT", scratch)?;
        let (_, index_current) = file_allocation(
            &root.join("index_weight/000300.SH.parquet"),
            "index_weight/000300.SH",
            scratch,
        )?;
        let index_pair = workspace_sum(&[index_pit, index_current])?;
        let mut tables = vec![
            "stock_basic",
            "trade_cal",
            "daily",
            "adj_factor",
            "stk_limit",
            "suspend_d",
        ];
        if basic {
            tables.push("daily_basic");
        }
        let observations = snapshot(&root, &tables)?;
        let execution_cutoff = if let Some(history) = &expected.security_code_history {
            Some(history.run_cutoff_micros())
        } else if expected.execution_fingerprint_version == ExecutionFingerprintVersion::PrimaryV4 {
            None
        } else {
            expected.listing_source.as_ref().map(|s| s.as_of.micros())
        };
        let (execution_retained, execution_peak) =
            super::factor_state::execution_listing_workspace(
                &root,
                &observations["stock_basic"],
                execution_cutoff,
                &expected.source,
                &expected.symbols,
                scratch,
            )?;
        let mut partition_peak = calendar.max(index_current);
        let (_, stock) = file_allocation(
            &full_product(&root.join("hive"), "stock_basic"),
            "stock_basic",
            scratch,
        )?;
        partition_peak = partition_peak.max(stock);
        let mut rank_decoder = 0_u64;
        let query_open_peak = stock.max(calendar);
        let mut canonical_peak = query_open_peak;
        for day in &expected.days {
            let ymd = chrono::NaiveDate::try_from(day.date)
                .map_err(|e| error(e.to_string()))?
                .format("%Y%m%d")
                .to_string();
            let mut canonical = 0_u64;
            for table in ["daily", "adj_factor", "stk_limit", "suspend_d"]
                .into_iter()
                .chain(basic.then_some("daily_basic"))
            {
                let (_, bound) = file_allocation(
                    &partition_file(&root.join("hive"), table, "trade_date", &ymd),
                    table,
                    scratch,
                )?;
                partition_peak = partition_peak.max(bound);
                if matches!(table, "daily" | "adj_factor" | "daily_basic") {
                    canonical = workspace_sum(&[canonical, bound])?;
                }
                if table == "daily_basic" {
                    rank_decoder = rank_decoder.max(bound);
                }
            }
            canonical_peak = canonical_peak.max(canonical);
        }
        let rank_peak = if ranked {
            workspace_sum(&[
                ((expected.symbols.len() as u64)
                    .checked_add(4000)
                    .and_then(|n| n.checked_mul(128)))
                .ok_or_else(|| error("rank workspace overflow"))?,
                65536,
                rank_decoder,
            ])?
        } else {
            0
        };
        let transients = partition_peak
            .max(rank_peak)
            .max(execution_peak)
            .max(index_pair);
        let after_listing = workspace_sum(&[listing_retained, execution_retained, transients])?
            .max(workspace_sum(&[listing_retained, query_open_peak])?);
        let peak = workspace_sum(&[context, metadata, listing_peak.max(after_listing)])?
            .max(64 * 1024 * 1024);
        Ok(CoverageRecheckPlan {
            context,
            metadata,
            current_calendar: calendar,
            listing_calendar: if expected.listing_source.is_some() {
                calendar
            } else {
                0
            },
            listing_retained,
            listing_peak,
            index_pair,
            execution_retained,
            execution_peak,
            partition_peak,
            rank_peak,
            canonical_peak,
            query_open_peak,
            peak,
        })
    }
}

// Optional diagnostic observations never enter the authenticated digest.
#[cfg(test)]
fn trace_coverage(phase: &str, digest: &Sha256, detail: impl FnOnce() -> serde_json::Value) {
    if std::env::var_os("ALFARS_TEST_COVERAGE_TRACE").is_some() {
        eprintln!(
            "COVERAGE_TRACE {}",
            serde_json::json!({
                "phase": phase,
                "digest": format!("{:x}", digest.clone().finalize()),
                "detail": detail(),
            })
        );
    }
}

// Bound the existing rank resolver's decode, strings and sorting scratch before
// it opens daily_basic. Callers hold the configured source lease during use.
pub(super) fn ranked_members_budget(
    root: &Path,
    dates: &[Date],
    retained_members: usize,
    cap: u64,
) -> Result<(), DataError> {
    let retained = (retained_members as u64)
        .checked_mul(128)
        .and_then(|n| n.checked_add(65536))
        .ok_or_else(|| error("rank membership allocation overflow"))?;
    let available = cap
        .checked_sub(retained)
        .ok_or_else(|| DataError::ResourceLimit {
            detail: "rank membership owner exceeds cap".into(),
        })?;
    let mut digest = Sha256::new();
    for day in dates {
        let ymd = chrono::NaiveDate::try_from(*day)
            .map_err(|e| error(e.to_string()))?
            .format("%Y%m%d")
            .to_string();
        let path = partition_file(&root.join("hive"), "daily_basic", "trade_date", &ymd);
        inspect_file(&path, "rank daily_basic", &mut digest, available)?;
        let batch = crate::storage::sources::tushare::hive::read_parquet(&path)
            .map_err(|e| error(e.to_string()))?;
        validate_rank_partition(&batch, &ymd)?;
    }
    Ok(())
}

fn ranked_symbol_union(
    lake: &super::universe::UniverseLake,
    root: &Path,
    base: &str,
    excludes: &[String],
    dates: &[alfars_core::time::TradingDate],
    cap: u64,
) -> Result<BTreeSet<String>, DataError> {
    let mut symbols = BTreeSet::new();
    for date in dates {
        // The current vector's backing coexists with the growing union until
        // extend finishes; the existing 128-byte member bound covers both.
        let retained = symbols
            .len()
            .checked_add(4000)
            .ok_or_else(|| error("rank union allocation overflow"))?;
        let civil = alfars_core::time::Date::try_from(*date).map_err(|e| error(e.to_string()))?;
        ranked_members_budget(root, &[civil], retained, cap)?;
        symbols.extend(
            lake.members(base, excludes, civil)
                .map_err(|e| error(e.to_string()))?,
        );
    }
    Ok(symbols)
}

fn validate_rank_partition(
    batch: &arrow::record_batch::RecordBatch,
    ymd: &str,
) -> Result<(), DataError> {
    use arrow::datatypes::DataType;
    for name in ["close", "free_share"] {
        let column = batch
            .column_by_name(name)
            .ok_or_else(|| error(format!("rank daily_basic lacks {name}")))?;
        if !matches!(
            column.data_type(),
            DataType::Float32 | DataType::Float64 | DataType::Null
        ) {
            return Err(error(format!(
                "rank daily_basic {name} is not a floating-point column"
            )));
        }
    }
    let symbols = batch
        .column_by_name("ts_code")
        .ok_or_else(|| error("rank daily_basic lacks ts_code"))?;
    if !matches!(symbols.data_type(), DataType::Utf8 | DataType::LargeUtf8) {
        return Err(error("rank daily_basic ts_code is not text"));
    }
    let mut seen = BTreeSet::new();
    for row in 0..batch.num_rows() {
        let symbol = super::universe::cell_str(batch, "ts_code", row)
            .ok_or_else(|| error("rank daily_basic has a null symbol"))?;
        if symbol.len() != 9
            || !symbol.as_bytes()[..6].iter().all(u8::is_ascii_digit)
            || ![".SH", ".SZ", ".BJ"]
                .iter()
                .any(|suffix| symbol.ends_with(suffix))
            || !seen.insert(symbol)
        {
            return Err(error("rank daily_basic has an invalid or duplicate symbol"));
        }
        if batch.column_by_name("trade_date").is_some()
            && crate::storage::sources::tushare::source::required_date_text(
                batch,
                "trade_date",
                row,
            )
            .map_err(error)?
                != ymd
        {
            return Err(error("rank daily_basic date differs from its partition"));
        }
        let close = super::universe::cell_f64(batch, "close", row);
        let shares = super::universe::cell_f64(batch, "free_share", row);
        if close.is_some_and(|v| !v.is_finite())
            || shares.is_some_and(|v| !v.is_finite())
            || close.zip(shares).is_some_and(|(c, s)| !(c * s).is_finite())
        {
            return Err(error("rank daily_basic has a nonfinite ranking input"));
        }
    }
    Ok(())
}

fn snapshot(root: &Path, tables: &[&str]) -> Result<BTreeMap<String, String>, DataError> {
    let state =
        FetchState::load(&root.join("_fetch_state.json")).map_err(|e| error(e.to_string()))?;
    tables
        .iter()
        .map(|table| {
            let entry = state
                .tables
                .get(*table)
                .ok_or_else(|| error(format!("{table} has no committed fetch state")))?;
            if entry.contains_key("pending_run") {
                return Err(error(format!(
                    "{table} has a pending fetch; finish it before planning"
                )));
            }
            let version = get_str(entry, "last_observed_at")
                .ok_or_else(|| error(format!("{table} lacks observation time")))?;
            Ok((table.to_string(), version))
        })
        .collect()
}

fn selected_index_path(root: &Path) -> Result<(String, std::path::PathBuf), DataError> {
    let logical = crate::storage::sources::tushare::hive::checkpoint_logical_path("000300.SH")
        .map_err(|e| error(e.to_string()))?;
    let observed = crate::storage::sources::tushare::hive::latest_pit_observed_at(
        &root.join("pit"),
        "index_weight",
        &logical,
    )
    .map_err(|e| error(e.to_string()))?
    .ok_or_else(|| error("CSI 300 has no per-code PIT observation"))?;
    let version = crate::storage::sources::tushare::hive::pit_version_file(
        &root.join("pit"),
        "index_weight",
        &logical,
        &observed,
    )
    .map_err(|e| error(e.to_string()))?;
    Ok((observed, version))
}

pub(super) fn selected_index_snapshot(
    root: &Path,
    cap: u64,
) -> Result<(String, String, u64), DataError> {
    selected_index_snapshot_mode(root, cap, false)
}

fn selected_index_snapshot_mode(
    root: &Path,
    cap: u64,
    planned: bool,
) -> Result<(String, String, u64), DataError> {
    let (observed, version) = selected_index_path(root)?;
    let mut digest = Sha256::new();
    digest.update(observed.as_bytes());
    let file_grant = if planned { cap } else { cap / 2 };
    let retained_bytes = inspect_file(&version, "selected index PIT", &mut digest, file_grant)?;
    let current_bytes = inspect_file(
        &root.join("index_weight/000300.SH.parquet"),
        "index_weight/000300.SH",
        &mut digest,
        file_grant,
    )?;
    if planned {
        workspace_admit(
            "index_pair",
            workspace_sum(&[retained_bytes, current_bytes])?,
            cap,
        )?;
    }
    let retained = crate::storage::sources::tushare::hive::read_parquet(&version)
        .map_err(|e| error(e.to_string()))?;
    let current = crate::storage::sources::tushare::hive::read_parquet(
        &root.join("index_weight/000300.SH.parquet"),
    )
    .map_err(|e| error(e.to_string()))?;
    if retained != current {
        return Err(error(
            "CSI 300 current shard differs from its latest PIT publication; finish targeted refresh",
        ));
    }
    Ok((
        observed,
        format!("{:x}", digest.finalize()),
        retained_bytes + current_bytes,
    ))
}

#[cfg(test)]
pub(super) fn selected_index_snapshot_for_test(
    root: &Path,
    cap: u64,
) -> Result<(String, String, u64), DataError> {
    selected_index_snapshot(root, cap)
}

#[test]
#[ignore = "requires the campaign's genuine retained CSI300 PIT and current shard"]
fn data_replay_selected_pit_budget_real() -> Result<(), Box<dyn std::error::Error>> {
    let root = std::path::PathBuf::from(
        std::env::var_os("ALFARS_TEST_TUSHARE_ROOT").ok_or("missing ALFARS_TEST_TUSHARE_ROOT")?,
    );
    let _lease = crate::legacy::research::lake_lock::FetchLock::acquire(&root)?;
    let logical = crate::storage::sources::tushare::hive::checkpoint_logical_path("000300.SH")?;
    let observed = crate::storage::sources::tushare::hive::latest_pit_observed_at(
        &root.join("pit"),
        "index_weight",
        &logical,
    )?
    .ok_or("missing latest index_weight PIT observation")?;
    let version = crate::storage::sources::tushare::hive::pit_version_file(
        &root.join("pit"),
        "index_weight",
        &logical,
        &observed,
    )
    .unwrap();
    let mut digest = Sha256::new();
    let retained = inspect_file(&version, "selected index PIT", &mut digest, u64::MAX).unwrap();
    let current = inspect_file(
        &root.join("index_weight/000300.SH.parquet"),
        "index_weight/000300.SH",
        &mut digest,
        u64::MAX,
    )
    .unwrap();
    // The full coverage phase grants one quarter to this pair, which in turn
    // grants one half to each authentic shard. Pin both divisions at the edge.
    let exact = retained.max(current).checked_mul(8).unwrap();
    assert!(selected_index_snapshot(&root, exact / 4).is_ok());
    assert!(matches!(
        selected_index_snapshot(&root, (exact - 1) / 4),
        Err(DataError::ResourceLimit { .. })
    ));
    let old = selected_index_snapshot(&root, 232_917_782 * 2).unwrap_err();
    let message = format!("{old:?}");
    assert!(
        message.contains("needs 322640936 bytes; grant 232917782"),
        "{message}"
    );
    println!(
        "SELECTED_PIT_BUDGET retained={retained} current={current} exact_coverage_grant={exact} exact_and_one_byte_short=true old_failure={message}"
    );
    Ok(())
}

fn binding_bytes(
    capabilities: &crate::SourceCapabilities,
    descriptor: &crate::DatasetDescriptor,
) -> Result<Vec<u8>, DataError> {
    // StartupConfig constructs this exact contract. A different owner must not
    // silently omit its semantics from the portable dependency identity.
    if descriptor.contract
        != crate::storage::config::default_contract(descriptor.contract.fields.clone())
    {
        return Err(error(
            "daily onboarding needs the configured default daily contract",
        ));
    }
    fn dtype(value: &crate::FieldDType) -> (&'static str, &[String]) {
        use crate::FieldDType::*;
        match value {
            Price => ("price", &[]),
            Volume => ("volume", &[]),
            Amount => ("amount", &[]),
            Ratio => ("ratio", &[]),
            Count => ("count", &[]),
            Text => ("text", &[]),
            Enum(values) => ("enum", values),
        }
    }
    let schema = capabilities
        .schema_map
        .entries
        .iter()
        .map(|entry| {
            (
                entry.source_column.as_str(),
                entry.field.as_str(),
                dtype(&entry.dtype),
                &entry.unit_from,
                entry.tz_from.as_ref().map(|zone| match zone {
                    crate::ZoneBasis::ExchangeLocal => "exchange_local",
                    crate::ZoneBasis::Utc => "utc",
                }),
            )
        })
        .collect::<Vec<_>>();
    let fields = descriptor
        .contract
        .fields
        .iter()
        .map(|field| {
            (
                field.name.as_str(),
                dtype(&field.dtype),
                field.unit.as_str(),
                field.range.as_ref().map(|range| {
                    (
                        range.min.map(f64::to_bits),
                        range.max.map(f64::to_bits),
                        range.max_violation_rate.to_bits(),
                    )
                }),
            )
        })
        .collect::<Vec<_>>();
    serde_json::to_vec(&(
        "configured-tushare-daily-binding-2",
        "daily-left-join-unavailable-companions",
        schema,
        capabilities
            .derived_fields
            .iter()
            .map(|field| field.as_str())
            .collect::<Vec<_>>(),
        fields,
        &descriptor.caliber.entries,
        &descriptor.disclosure.ready_by,
        match descriptor.disclosure.pit_rule {
            crate::PitRule::EarliestKnowable => "earliest_knowable",
            crate::PitRule::DisclosureChain => "disclosure_chain",
        },
    ))
    .map_err(|e| error(e.to_string()))
}

// Hash the actual authority bytes, including absent partitions. This is the
// restart input identity, not a progress ledger or a new evidence store.
// Scalar metadata only. inspect_file remains the sole byte-hashing owner and
// preserves the original role/presence/length/content recipe.
pub(super) fn file_allocation(path: &Path, role: &str, cap: u64) -> Result<(u64, u64), DataError> {
    if !path.is_file() {
        return Ok((0, 0));
    }
    let file = std::fs::File::open(path).map_err(|e| error(format!("{role}: {e}")))?;
    let reader = ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|e| error(format!("{role}: {e}")))?;
    let bytes = reader
        .metadata()
        .row_groups()
        .iter()
        .try_fold(0_u64, |sum, group| {
            u64::try_from(group.total_byte_size())
                .ok()
                .and_then(|n| sum.checked_add(n))
        })
        .ok_or_else(|| error("invalid parquet allocation size"))?;
    let rows = u64::try_from(reader.metadata().file_metadata().num_rows())
        .map_err(|_| error("negative parquet rows"))?;
    let bound = bytes
        .checked_mul(24)
        .and_then(|n| rows.checked_mul(4096).and_then(|r| n.checked_add(r)))
        .and_then(|n| n.checked_add(1024 * 1024))
        .ok_or_else(|| error("parquet allocation overflow"))?;
    if bound > cap {
        return Err(DataError::ResourceLimit {
            detail: format!("factor coverage {role} needs {bound} bytes; grant {cap}"),
        });
    }
    Ok((rows, bound))
}

pub(super) fn inspect_file(
    path: &Path,
    role: &str,
    digest: &mut Sha256,
    cap: u64,
) -> Result<u64, DataError> {
    digest.update((role.len() as u64).to_le_bytes());
    digest.update(role.as_bytes());
    if !path.is_file() {
        digest.update([0]);
        return Ok(0);
    }
    digest.update([1]);
    let (_, bound) = file_allocation(path, role, cap)?;
    let mut file = std::fs::File::open(path).map_err(|e| error(e.to_string()))?;
    digest.update(
        file.metadata()
            .map_err(|e| error(e.to_string()))?
            .len()
            .to_le_bytes(),
    );
    let mut buffer = [0_u8; 65536];
    loop {
        let n = file.read(&mut buffer).map_err(|e| error(e.to_string()))?;
        if n == 0 {
            break;
        }
        digest.update(&buffer[..n]);
    }
    Ok(bound)
}

pub(super) trait FactorCoverageEnvImpl {
    fn daily_factor_coverage_impl(
        &self,
        universe: &UniverseDefinition,
        required: &BTreeMap<String, String>,
        window: DateRange,
        max_allocation_bytes: u64,
    ) -> Result<DailyFactorCoverage, DataError>;

    fn daily_factor_coverage_as_of_impl(
        &self,
        universe: &UniverseDefinition,
        required: &BTreeMap<String, String>,
        window: DateRange,
        cap: u64,
        as_of: alfars_core::time::Timestamp,
    ) -> Result<DailyFactorCoverage, DataError>;

    fn daily_factor_coverage_with_lease_impl(
        &self,
        universe: &UniverseDefinition,
        required: &BTreeMap<String, String>,
        window: DateRange,
        cap: u64,
        as_of: alfars_core::time::Timestamp,
    ) -> Result<
        (
            DailyFactorCoverage,
            crate::legacy::research::lake_lock::FetchLock,
        ),
        DataError,
    >;

    fn verify_daily_factor_coverage_impl(
        &self,
        expected: &DailyFactorCoverage,
        required: &BTreeMap<String, String>,
        window: DateRange,
        max_allocation_bytes: u64,
    ) -> Result<(), DataError>;

    fn verify_daily_factor_coverage_under_lease(
        &self,
        expected: &DailyFactorCoverage,
        required: &BTreeMap<String, String>,
        window: DateRange,
        cap: u64,
        lease: &crate::legacy::research::lake_lock::FetchLock,
    ) -> Result<(), DataError>;

    fn verify_daily_factor_coverage_planned(
        &self,
        expected: &DailyFactorCoverage,
        required: &BTreeMap<String, String>,
        window: DateRange,
        cap: u64,
        lease: &crate::legacy::research::lake_lock::FetchLock,
        phase: &str,
    ) -> Result<(), DataError>;

    #[allow(clippy::too_many_arguments)]
    fn verify_daily_factor_coverage_with_plan(
        &self,
        expected: &DailyFactorCoverage,
        required: &BTreeMap<String, String>,
        window: DateRange,
        cap: u64,
        lease: &crate::legacy::research::lake_lock::FetchLock,
        phase: &str,
        plan: &CoverageRecheckPlan,
    ) -> Result<(), DataError>;

    #[allow(clippy::too_many_arguments)]
    fn inspect_factor_coverage(
        &self,
        universe: &UniverseDefinition,
        required: &BTreeMap<String, String>,
        window: DateRange,
        max_allocation_bytes: u64,
        expected: Option<&DailyFactorCoverage>,
        lease: Option<&crate::legacy::research::lake_lock::FetchLock>,
        as_of: Option<alfars_core::time::Timestamp>,
    ) -> Result<DailyFactorCoverage, DataError>;

    #[allow(clippy::too_many_arguments)]
    fn inspect_factor_coverage_planned(
        &self,
        universe: &UniverseDefinition,
        required: &BTreeMap<String, String>,
        window: DateRange,
        max_allocation_bytes: u64,
        expected: Option<&DailyFactorCoverage>,
        lease: Option<&crate::legacy::research::lake_lock::FetchLock>,
        as_of: Option<alfars_core::time::Timestamp>,
        plan: Option<&CoverageRecheckPlan>,
    ) -> Result<DailyFactorCoverage, DataError>;
}

impl FactorCoverageEnvImpl for AssembledDataEnv {
    fn daily_factor_coverage_impl(
        &self,
        universe: &UniverseDefinition,
        required: &BTreeMap<String, String>,
        window: DateRange,
        max_allocation_bytes: u64,
    ) -> Result<DailyFactorCoverage, DataError> {
        self.inspect_factor_coverage(
            universe,
            required,
            window,
            max_allocation_bytes,
            None,
            None,
            None,
        )
    }

    fn daily_factor_coverage_as_of_impl(
        &self,
        universe: &UniverseDefinition,
        required: &BTreeMap<String, String>,
        window: DateRange,
        cap: u64,
        as_of: alfars_core::time::Timestamp,
    ) -> Result<DailyFactorCoverage, DataError> {
        self.inspect_factor_coverage(universe, required, window, cap, None, None, Some(as_of))
    }

    /// Keep coverage counts authoritative through a subsequent membership pass.
    /// The caller lends this exact lease to listing reads, then drops it before
    /// dense acquisition obtains and validates its own lease.
    fn daily_factor_coverage_with_lease_impl(
        &self,
        universe: &UniverseDefinition,
        required: &BTreeMap<String, String>,
        window: DateRange,
        cap: u64,
        as_of: alfars_core::time::Timestamp,
    ) -> Result<
        (
            DailyFactorCoverage,
            crate::legacy::research::lake_lock::FetchLock,
        ),
        DataError,
    > {
        let dataset = self.market_input("CN", Frequency::D1)?.dataset();
        let source = self
            .dataset_sources
            .get(dataset)
            .ok_or_else(|| error("market dataset has no physical source"))?;
        let root = self.strict_tushare_root(source)?;
        let lease = crate::legacy::research::lake_lock::FetchLock::acquire(&root)
            .map_err(|e| error(format!("source is busy: {e}")))?;
        let coverage = self.inspect_factor_coverage(
            universe,
            required,
            window,
            cap,
            None,
            Some(&lease),
            Some(as_of),
        )?;
        Ok((coverage, lease))
    }

    /// Revalidate physical observations and binding identities without decoding
    /// the same market partitions again for every candidate chunk.
    fn verify_daily_factor_coverage_impl(
        &self,
        expected: &DailyFactorCoverage,
        required: &BTreeMap<String, String>,
        window: DateRange,
        max_allocation_bytes: u64,
    ) -> Result<(), DataError> {
        let actual = self.inspect_factor_coverage(
            &expected.universe,
            required,
            window,
            max_allocation_bytes,
            Some(expected),
            None,
            expected.research_as_of(),
        )?;
        #[cfg(test)]
        trace_coverage("verify_unleased", &Sha256::new(), || {
            serde_json::json!({
                "window": window,
                "expected_content": expected.content_fingerprint,
                "actual_content": actual.content_fingerprint,
                "expected_calendar": expected.calendar_fingerprint,
                "actual_calendar": actual.calendar_fingerprint,
                "expected_days": expected.days.len(),
                "actual_days": actual.days.len(),
                "expected_first": expected.days.first().map(|day| day.date),
                "expected_last": expected.days.last().map(|day| day.date),
                "actual_first": actual.days.first().map(|day| day.date),
                "actual_last": actual.days.last().map(|day| day.date),
                "observations_equal": expected.observation_versions == actual.observation_versions,
                "listing_source_equal": expected.listing_source == actual.listing_source,
                "symbols_equal": expected.symbols == actual.symbols,
            })
        });
        if actual.execution_fingerprint_version != expected.execution_fingerprint_version
            || actual.content_fingerprint != expected.content_fingerprint
            || actual.calendar_fingerprint != expected.calendar_fingerprint
            || actual.days.len() != expected.days.len()
        {
            return Err(error(
                "Data observations or binding identities changed since planning",
            ));
        }
        Ok(())
    }

    fn verify_daily_factor_coverage_under_lease(
        &self,
        expected: &DailyFactorCoverage,
        required: &BTreeMap<String, String>,
        window: DateRange,
        cap: u64,
        lease: &crate::legacy::research::lake_lock::FetchLock,
    ) -> Result<(), DataError> {
        let actual = self.inspect_factor_coverage(
            &expected.universe,
            required,
            window,
            cap,
            Some(expected),
            Some(lease),
            expected.research_as_of(),
        )?;
        #[cfg(test)]
        trace_coverage("verify_under_lease", &Sha256::new(), || {
            serde_json::json!({
                "window": window,
                "expected_content": expected.content_fingerprint,
                "actual_content": actual.content_fingerprint,
                "expected_calendar": expected.calendar_fingerprint,
                "actual_calendar": actual.calendar_fingerprint,
                "expected_days": expected.days.len(),
                "actual_days": actual.days.len(),
                "expected_first": expected.days.first().map(|day| day.date),
                "expected_last": expected.days.last().map(|day| day.date),
                "actual_first": actual.days.first().map(|day| day.date),
                "actual_last": actual.days.last().map(|day| day.date),
                "observations_equal": expected.observation_versions == actual.observation_versions,
                "listing_source_equal": expected.listing_source == actual.listing_source,
                "symbols_equal": expected.symbols == actual.symbols,
            })
        });
        if actual.execution_fingerprint_version != expected.execution_fingerprint_version
            || actual.content_fingerprint != expected.content_fingerprint
            || actual.calendar_fingerprint != expected.calendar_fingerprint
            || actual.days.len() != expected.days.len()
        {
            return Err(error(
                "Data observations or bindings changed during bounded acquisition",
            ));
        }
        Ok(())
    }

    fn verify_daily_factor_coverage_planned(
        &self,
        expected: &DailyFactorCoverage,
        required: &BTreeMap<String, String>,
        window: DateRange,
        cap: u64,
        lease: &crate::legacy::research::lake_lock::FetchLock,
        phase: &str,
    ) -> Result<(), DataError> {
        let plan = self.coverage_recheck_plan(expected, required, cap, lease)?;
        self.verify_daily_factor_coverage_with_plan(
            expected, required, window, cap, lease, phase, &plan,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_daily_factor_coverage_with_plan(
        &self,
        expected: &DailyFactorCoverage,
        required: &BTreeMap<String, String>,
        window: DateRange,
        cap: u64,
        lease: &crate::legacy::research::lake_lock::FetchLock,
        phase: &str,
        plan: &CoverageRecheckPlan,
    ) -> Result<(), DataError> {
        plan.admit(phase, cap)?;
        let actual = self.inspect_factor_coverage_planned(
            &expected.universe,
            required,
            window,
            cap,
            Some(expected),
            Some(lease),
            expected.research_as_of(),
            Some(plan),
        )?;
        #[cfg(test)]
        trace_coverage(phase, &Sha256::new(), || {
            serde_json::json!({
                "window":window,"expected_content":expected.content_fingerprint,
                "actual_content":actual.content_fingerprint,
                "observations_equal":expected.observation_versions == actual.observation_versions,
                "symbols_equal":expected.symbols == actual.symbols,
                "listing_source_equal":expected.listing_source == actual.listing_source,
            })
        });
        if actual.execution_fingerprint_version != expected.execution_fingerprint_version
            || actual.content_fingerprint != expected.content_fingerprint
            || actual.calendar_fingerprint != expected.calendar_fingerprint
            || actual.days.len() != expected.days.len()
        {
            return Err(error(
                "Data observations or bindings changed during bounded acquisition",
            ));
        }
        Ok(())
    }

    // Keep the independently authenticated prior source, lease and research
    // cutoff explicit; none may be inferred from a provider fetch timestamp.
    #[allow(clippy::too_many_arguments)]
    fn inspect_factor_coverage(
        &self,
        universe: &UniverseDefinition,
        required: &BTreeMap<String, String>,
        window: DateRange,
        max_allocation_bytes: u64,
        expected: Option<&DailyFactorCoverage>,
        lease: Option<&crate::legacy::research::lake_lock::FetchLock>,
        as_of: Option<alfars_core::time::Timestamp>,
    ) -> Result<DailyFactorCoverage, DataError> {
        self.inspect_factor_coverage_planned(
            universe,
            required,
            window,
            max_allocation_bytes,
            expected,
            lease,
            as_of,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn inspect_factor_coverage_planned(
        &self,
        universe: &UniverseDefinition,
        required: &BTreeMap<String, String>,
        window: DateRange,
        max_allocation_bytes: u64,
        expected: Option<&DailyFactorCoverage>,
        lease: Option<&crate::legacy::research::lake_lock::FetchLock>,
        as_of: Option<alfars_core::time::Timestamp>,
        plan: Option<&CoverageRecheckPlan>,
    ) -> Result<DailyFactorCoverage, DataError> {
        if max_allocation_bytes < 64 * 1024 * 1024 || required.is_empty() {
            return Err(error("coverage needs fields and at least 64 MiB"));
        }
        let dataset = self.market_input("CN", Frequency::D1)?.dataset();
        let handle = self.registry.resolve(dataset)?;
        let descriptor = self.registry.descriptor(&handle);
        let source_name = self
            .dataset_sources
            .get(dataset)
            .ok_or_else(|| error("market dataset has no physical source"))?;
        let context_budget = self.code_history_budget(source_name, 4, max_allocation_bytes)?;
        if let Some(plan) = plan {
            plan.admit("coverage_recheck", max_allocation_bytes)?;
            if plan.context != context_budget || expected.is_none() {
                return Err(error("coverage workspace context differs"));
            }
        }
        let max_allocation_bytes = max_allocation_bytes - context_budget;
        let security_code_history = self.code_history_snapshot(source_name, as_of)?;
        if expected.is_some_and(|prior| {
            prior.security_code_history != security_code_history
                || (prior.execution_fingerprint_version
                    == ExecutionFingerprintVersion::CodeHistoryV6)
                    != security_code_history.is_some()
        }) {
            return Err(error(
                "recorded code-history context or execution recipe differs",
            ));
        }
        let root = self
            .tushare_roots
            .get(source_name)
            .ok_or_else(|| error("market dataset is not Tushare"))?;
        let root = Path::new(root);
        let _read_lease = if lease.is_none() {
            Some(
                crate::legacy::research::lake_lock::FetchLock::acquire(root)
                    .map_err(|e| error(format!("source is busy: {e}")))?,
            )
        } else {
            None
        };
        let calendar = self.bound_calendar()?;
        if calendar.lineage().source() != source_name || !self.instruments.is_empty() {
            return Err(error(
                "daily onboarding requires one configured calendar/market source and whole-table instrument supply",
            ));
        }
        let lake = self.universe_lake_as_of(as_of)?;
        let selection = lake
            .resolve_selection(universe)
            .map_err(|e| error(e.to_string()))?;
        let ranked = selection.resolved_base() == "free_cap_top(4000)";
        if !selection.bounded_research_supported() {
            return Err(error(
                "bounded daily inputs require CSI 300 without exclusions or free_cap_top(4000) with one listing-age exclusion",
            ));
        }
        let lake = if selection.sorted_excludes().is_empty() {
            lake
        } else {
            let cutoff = as_of
                .ok_or_else(|| error("age-filtered coverage requires explicit research as_of"))?;
            let held_lease = lease
                .or(_read_lease.as_ref())
                .expect("coverage source lease");
            if let Some(plan) = plan {
                lake.with_listing_cutoff_planned(
                    cutoff,
                    (max_allocation_bytes - plan.metadata) as usize,
                    held_lease,
                )
            } else {
                lake.with_listing_cutoff_under_lease(
                    cutoff,
                    (max_allocation_bytes / 8) as usize,
                    held_lease,
                )
            }
            .map_err(|e| error(e.to_string()))?
        };
        let listing_source = lake.listing_source().cloned();
        if expected.is_some_and(|prior| prior.listing_source != listing_source) {
            return Err(error("listing evidence changed since planning"));
        }
        let mut fields = BTreeMap::new();
        for (name, unit) in required {
            let spec = descriptor
                .contract
                .fields
                .iter()
                .find(|f| f.name.as_str() == name)
                .ok_or_else(|| error(format!("dataset {dataset} does not supply {name}")))?;
            if spec.unit != *unit {
                return Err(error(format!(
                    "{name}: expected {unit}, configured {}",
                    spec.unit
                )));
            }
            fields.insert(
                name.clone(),
                DailyFieldCoverage {
                    unit: unit.clone(),
                    first_observation: None,
                    last_observation: None,
                    observed_cells: 0,
                    unavailable_cells: 0,
                },
            );
        }
        let capabilities = self.feed.inspect_source_capabilities(descriptor.source)?;
        let mut source = TushareHiveSource::new(descriptor.source, root)
            .for_factor_history()
            .with_schema_map(capabilities.schema_map.clone())
            .with_derived_fields(capabilities.derived_fields.clone())
            .with_security_code_history(self.security_code_history(source_name).cloned(), as_of)?;
        let current_calendar = source.bound_calendar(source_name)?;
        if current_calendar.lineage() != calendar.lineage() {
            return Err(error(
                "configured calendar is stale; reopen Data before planning",
            ));
        }
        let mut tables = vec![
            "stock_basic",
            "trade_cal",
            "daily",
            "adj_factor",
            "stk_limit",
            "suspend_d",
        ];
        let basic = coverage_needs_basic(&capabilities, ranked);
        if basic {
            tables.push("daily_basic");
        }
        let mut observation_versions = snapshot(root, &tables)?;
        let phase_grant = plan.map(|p| max_allocation_bytes - p.metadata - p.listing_retained);
        let index_snapshot = if let Some(grant) = phase_grant {
            selected_index_snapshot_mode(root, grant, true)?
        } else {
            selected_index_snapshot(root, max_allocation_bytes / 4)?
        };
        observation_versions.insert("index_weight/000300.SH".into(), index_snapshot.0.clone());
        let read = source.begin_bounded_read(window)?;
        let mut digest = Sha256::new();
        digest.update(b"alfars.daily-factor-coverage.v1\0");
        super::security_code_history::hash_context(
            &mut digest,
            "coverage-code-history.v1",
            security_code_history.as_ref(),
        )?;
        if let Some(listing) = &listing_source {
            digest.update(serde_json::to_vec(listing).map_err(|e| error(e.to_string()))?);
        }
        digest.update(binding_bytes(&capabilities, descriptor)?);
        digest.update(index_snapshot.1.as_bytes());
        digest.update(
            serde_json::to_vec(&(
                dataset,
                source_name,
                required,
                &observation_versions,
                universe,
                window,
            ))
            .map_err(|e| error(e.to_string()))?,
        );
        #[cfg(test)]
        trace_coverage("binding_window", &digest, || {
            serde_json::json!({
                "expected_present": expected.is_some(),
                "window": window,
                "required": required,
                "universe": universe,
                "listing_source": listing_source,
                "observations": observation_versions,
                "binding": serde_json::from_slice::<serde_json::Value>(
                    &binding_bytes(&capabilities, descriptor).unwrap()).unwrap(),
                "index": index_snapshot.1,
                "cap": max_allocation_bytes,
            })
        });
        let grant = phase_grant.unwrap_or(max_allocation_bytes / 8);
        let mut largest = index_snapshot.2;
        for table in ["stock_basic", "trade_cal"] {
            largest = largest.max(inspect_file(
                &full_product(&root.join("hive"), table),
                table,
                &mut digest,
                grant,
            )?);
        }
        largest = largest.max(inspect_file(
            &root.join("index_weight").join("000300.SH.parquet"),
            "index_weight/000300.SH",
            &mut digest,
            grant,
        )?);
        #[cfg(test)]
        trace_coverage("static_files", &digest, || serde_json::json!({}));
        let rank_dates = calendar.semantics().trading_days_in(window);
        if ranked && let Some(prior) = expected {
            let rank_civil_dates = rank_dates
                .iter()
                .map(|d| alfars_core::time::Date::try_from(*d).map_err(|e| error(e.to_string())))
                .collect::<Result<Vec<_>, _>>()?;
            ranked_members_budget(
                root,
                &rank_civil_dates,
                prior
                    .symbols
                    .len()
                    .checked_add(4000)
                    .ok_or_else(|| error("rank axis overflow"))?,
                grant,
            )?;
        }
        let symbols = match expected {
            Some(prior) => prior.symbols.iter().cloned().collect::<BTreeSet<_>>(),
            None if ranked => ranked_symbol_union(
                &lake,
                root,
                selection.resolved_base(),
                selection.sorted_excludes(),
                &rank_dates,
                grant,
            )?,
            None => calendar
                .semantics()
                .trading_days_in(window)
                .into_iter()
                .filter_map(|date| {
                    let civil = alfars_core::time::Date::try_from(*date).ok()?;
                    lake.members("000300.SH", &[], civil).ok()
                })
                .flatten()
                .collect(),
        };
        source = source.with_symbols(symbols.iter().cloned().collect());
        let symbol_by_id = symbols
            .iter()
            .map(|symbol| {
                (
                    crate::storage::sources::stable_instrument_id(symbol),
                    symbol,
                )
            })
            .collect::<BTreeMap<_, _>>();
        // An authenticated old owner selects its original primary-only recipe.
        // Keep the bounded resolver and all primary/current predecode guards;
        // fresh execution coverage independently authenticates its supplement.
        let execution_cutoff = if let Some(context) = &security_code_history {
            Some(context.run_cutoff_micros())
        } else if expected.is_some_and(|prior| {
            prior.execution_fingerprint_version == ExecutionFingerprintVersion::PrimaryV4
        }) {
            None
        } else {
            listing_source.as_ref().map(|source| source.as_of.micros())
        };
        let execution_listings = super::factor_state::execution_listing_dates(
            root,
            &observation_versions["stock_basic"],
            execution_cutoff,
            source_name,
            &symbols,
            grant,
            true,
            self.security_code_history(source_name).map(AsRef::as_ref),
        )?;
        if let Some(plan) = plan {
            workspace_admit(
                "execution_listing_retained",
                execution_listings.retained_bytes,
                plan.execution_retained,
            )?;
            workspace_admit(
                "execution_listing_peak",
                execution_listings.peak_bytes,
                plan.execution_peak,
            )?;
        }
        largest = largest.max(execution_listings.peak_bytes);
        let execution_fingerprint_version = if security_code_history.is_some() {
            ExecutionFingerprintVersion::CodeHistoryV6
        } else if execution_listings.historical.is_some() {
            ExecutionFingerprintVersion::HistoricalV5
        } else {
            ExecutionFingerprintVersion::PrimaryV4
        };
        if expected.is_some_and(|prior| {
            prior.execution_fingerprint_version != execution_fingerprint_version
        }) {
            return Err(error(
                "recorded execution fingerprint version lacks matching evidence",
            ));
        }
        digest.update(if security_code_history.is_some() {
            b"cn-listed-stock-state.v6\0"
        } else if execution_listings.historical.is_some() {
            b"cn-listed-stock-state.v5\0"
        } else {
            b"cn-listed-stock-state.v4\0"
        });
        digest.update(
            serde_json::to_vec(&execution_listings.primary_identity)
                .map_err(|e| error(e.to_string()))?,
        );
        if let Some(historical) = &execution_listings.historical {
            // Stream the bounded supplementary wire into the same coverage hash.
            serde_json::to_writer(&mut CoverageHashWriter(&mut digest), historical)
                .map_err(|e| error(e.to_string()))?;
        }
        #[cfg(test)]
        trace_coverage("execution_listings", &digest, || {
            let mut symbol_hash = Sha256::new();
            serde_json::to_writer(&mut CoverageHashWriter(&mut symbol_hash), &symbols).unwrap();
            serde_json::json!({
                "symbols": symbols.len(),
                "symbols_sha256": format!("{:x}", symbol_hash.finalize()),
                "primary": execution_listings.primary_identity,
                "historical": execution_listings.historical,
                "execution_fingerprint_version": execution_fingerprint_version,
                "calendar": calendar.lineage().content_fingerprint(),
                "source_dates": read.len(),
                "first": read.date(0),
                "last": read.len().checked_sub(1).and_then(|ordinal| read.date(ordinal)),
            })
        });
        let execution_grant = grant
            .checked_sub(execution_listings.retained_bytes)
            .ok_or_else(|| error("execution listing owners exceed coverage grant"))?;
        let mut days = Vec::new();
        for ordinal in 0..read.len() {
            let ymd = read
                .date(ordinal)
                .ok_or_else(|| error("coverage date missing"))?;
            if ymd.len() != 8 || !ymd.is_ascii() {
                return Err(error("invalid trading date"));
            }
            let year = ymd[..4]
                .parse()
                .map_err(|_| error("invalid trading date"))?;
            let month = ymd[4..6]
                .parse()
                .map_err(|_| error("invalid trading date"))?;
            let day_num = ymd[6..]
                .parse()
                .map_err(|_| error("invalid trading date"))?;
            let date = Date::from_civil(year, month, day_num)
                .ok_or_else(|| error("invalid trading date"))?;
            let mut day = DailyCoverageDay {
                date,
                members: 0,
                raw_available: false,
                observations_available: false,
                execution_available: false,
                observed_fields: BTreeMap::new(),
                issues: Vec::new(),
            };
            for table in ["daily", "adj_factor", "stk_limit", "suspend_d"]
                .into_iter()
                .chain(basic.then_some("daily_basic"))
            {
                let role = format!("{table}/{ymd}");
                largest = largest.max(inspect_file(
                    &partition_file(&root.join("hive"), table, "trade_date", ymd),
                    &role,
                    &mut digest,
                    execution_grant,
                )?);
            }
            #[cfg(test)]
            if ordinal % 256 == 0 || ordinal + 1 == read.len() {
                trace_coverage(
                    "daily_files",
                    &digest,
                    || serde_json::json!({"ordinal": ordinal, "date": date}),
                );
            }
            if let Some(expected) = expected {
                let prior = expected
                    .days
                    .get(ordinal)
                    .filter(|d| d.date == date)
                    .ok_or_else(|| error("coverage trading dates changed"))?;
                days.push(prior.clone());
                continue;
            }
            let members =
                match lake.members(selection.resolved_base(), selection.sorted_excludes(), date) {
                    Ok(members) if !members.is_empty() => {
                        members.into_iter().collect::<BTreeSet<_>>()
                    }
                    Ok(_) => {
                        day.issues.push("historical membership is empty".into());
                        days.push(day);
                        continue;
                    }
                    Err(e) => {
                        if ranked {
                            return Err(error(e.to_string()));
                        }
                        day.issues.push(e.to_string());
                        days.push(day);
                        continue;
                    }
                };
            day.members = members.len();
            let clean = match source.pull_bounded_date(&read, ordinal).and_then(|raw| {
                self.feed
                    .project_expr_corpus_batch(descriptor.source, handle, raw)
            }) {
                Ok(clean) => clean,
                Err(e) => {
                    day.issues.push(format!("daily observations: {e:?}"));
                    days.push(day);
                    continue;
                }
            };
            let mut observed = BTreeMap::<String, u64>::new();
            day.raw_available = true;
            let mut opens = BTreeMap::new();
            match clean.rows {
                CleanRows::Numeric(rows) => {
                    for row in rows {
                        let Some(symbol) = symbol_by_id.get(&row.instrument) else {
                            continue;
                        };
                        for (field, number) in row.fields {
                            if field.as_str() == "open" {
                                opens.insert((*symbol).clone(), number);
                            }
                            if members.contains(*symbol)
                                && number.is_finite()
                                && required.contains_key(field.as_str())
                            {
                                *observed.entry(field.as_str().to_string()).or_default() += 1;
                            }
                        }
                    }
                }
                CleanRows::Typed(rows) => {
                    for row in rows {
                        let symbol = row.values.iter().find_map(|(f, v)| match v {
                            TypedValue::Text(s) if f.as_str() == "symbol" => Some(s),
                            _ => None,
                        });
                        let Some(symbol) = symbol.filter(|s| symbols.contains(*s)) else {
                            continue;
                        };
                        for (field, value) in &row.values {
                            if let TypedValue::Number(number) = value {
                                if field.as_str() == "open" {
                                    opens.insert(symbol.clone(), *number);
                                }
                                if members.contains(symbol)
                                    && number.is_finite()
                                    && required.contains_key(field.as_str())
                                {
                                    *observed.entry(field.as_str().to_string()).or_default() += 1;
                                }
                            }
                        }
                    }
                }
            }
            for (name, field) in &mut fields {
                let n = observed.get(name).copied().unwrap_or(0);
                field.observed_cells += n;
                field.unavailable_cells += (members.len() as u64).saturating_sub(n);
                if n > 0 {
                    field.first_observation.get_or_insert(date);
                    field.last_observation = Some(date);
                }
            }
            day.observations_available = required
                .keys()
                .all(|name| observed.get(name).is_some_and(|n| *n > 0));
            if !day.observations_available {
                day.issues.push(format!(
                    "no member observations for fields {:?}",
                    required
                        .keys()
                        .filter(|name| observed.get(*name).is_none_or(|n| *n == 0))
                        .collect::<Vec<_>>()
                ));
            }
            day.observed_fields = observed;
            match super::factor_state::inspect_daily_execution_coverage(
                root,
                ymd,
                &members,
                &symbols,
                &opens,
                &execution_listings.dates,
                self.security_code_history(source_name).map(AsRef::as_ref),
            ) {
                Ok(()) => day.execution_available = true,
                Err(e) => day.issues.push(format!("strict execution: {e:?}")),
            }
            days.push(day);
        }
        source.finish_bounded_read(&read)?;
        if execution_listings.historical.is_some() || security_code_history.is_some() {
            let reopened = super::factor_state::execution_listing_dates(
                root,
                &observation_versions["stock_basic"],
                execution_cutoff,
                source_name,
                &symbols,
                execution_grant,
                true,
                self.security_code_history(source_name).map(AsRef::as_ref),
            )?;
            largest = largest.max(
                execution_listings
                    .retained_bytes
                    .checked_add(reopened.peak_bytes)
                    .ok_or_else(|| error("execution listing closing peak overflow"))?,
            );
            if reopened.primary_identity != execution_listings.primary_identity
                || reopened.historical != execution_listings.historical
            {
                return Err(error(
                    "execution listing evidence changed during coverage inspection",
                ));
            }
        }
        let mut reopened_versions = snapshot(root, &tables)?;
        let reopened_index = if let Some(grant) = phase_grant {
            selected_index_snapshot_mode(root, grant - execution_listings.retained_bytes, true)?
        } else {
            selected_index_snapshot(root, max_allocation_bytes / 4)?
        };
        reopened_versions.insert("index_weight/000300.SH".into(), reopened_index.0.clone());
        if reopened_versions != observation_versions {
            return Err(error("source changed during coverage inspection"));
        }
        if reopened_index != index_snapshot {
            return Err(error("CSI 300 shard changed during coverage inspection"));
        }
        #[cfg(test)]
        trace_coverage(
            "complete",
            &digest,
            || serde_json::json!({"days": days.len(), "largest_partition": largest}),
        );
        Ok(DailyFactorCoverage {
            dataset: dataset.into(),
            source: source_name.clone(),
            fields,
            observation_versions,
            listing_source,
            security_code_history,
            execution_fingerprint_version,
            content_fingerprint: format!("{:x}", digest.finalize()),
            calendar_fingerprint: calendar.lineage().content_fingerprint().into(),
            universe: universe.clone(),
            symbols: symbols.into_iter().collect(),
            days,
            largest_partition_allocation_bytes: largest
                .checked_add(context_budget)
                .ok_or_else(|| error("code-history coverage allocation overflow"))?,
        })
    }
}

struct CoverageHashWriter<'a>(&'a mut Sha256);

impl std::io::Write for CoverageHashWriter<'_> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.update(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    #[test]
    fn replay_coverage_membership_lease_real() {
        let _guard = REAL_LAKE.lock().unwrap();
        let (env, mut universe, root) = configured_fixture();
        let lake = env.universe_lake().unwrap();
        universe.name = "replay-membership-lease-real".into();
        universe.base = "free_cap_top(4000)".into();
        universe.base_alias = universe.base.clone();
        universe.ingredients = lake.ingredient_fingerprints(&universe.base).unwrap();
        universe.excludes = vec!["listed_lt:2y".into()];
        let at = alfars_core::time::Timestamp::from_civil_utc(2026, 10, 4, 3, 22, 30, 0).unwrap();
        let window = DateRange::new(
            Date::from_civil(2012, 8, 23).unwrap(),
            Date::from_civil(2012, 8, 28).unwrap(),
        )
        .unwrap();
        let required = BTreeMap::from([("close".into(), "CNY".into())]);
        let cap = 4 * 1024 * 1024 * 1024;
        let before = env
            .daily_factor_coverage_as_of(&universe, &required, window, cap, at)
            .unwrap();
        let (coverage, lease) = env
            .daily_factor_coverage_with_lease(&universe, &required, window, cap, at)
            .unwrap();
        assert_eq!(before, coverage);
        assert!(crate::legacy::research::lake_lock::FetchLock::acquire(&root).is_err());
        let lake = lake
            .with_listing_cutoff_under_lease(at, (cap / 8) as usize, &lease)
            .unwrap();
        let members = lake
            .participation(
                &universe.base,
                &universe.excludes,
                &coverage.days.iter().map(|day| day.date).collect::<Vec<_>>(),
            )
            .unwrap();
        assert!(
            coverage
                .days
                .iter()
                .zip(&members)
                .all(|(day, (date, members))| day.date == *date && day.members == members.len())
        );
        drop(lake);
        assert!(crate::legacy::research::lake_lock::FetchLock::acquire(&root).is_err());
        drop(lease);
        drop(crate::legacy::research::lake_lock::FetchLock::acquire(&root).unwrap());
        println!(
            "REPLAY_COVERAGE_LEASE counts_and_identity_equal=true exclusive_through_membership=true released=true"
        );
    }

    #[test]
    fn ranked_listing_consumers_real() {
        use crate::{FieldName, PanelPriceBasis};
        use alfars_core::time::{ProdCtx, Timestamp, VisibilityCtx};
        let _guard = REAL_LAKE.lock().unwrap();
        let (mut env, mut universe, root) = configured_fixture();
        let lake = env.universe_lake().unwrap();
        universe.name = "ranked-two-year-real".into();
        universe.base = "free_cap_top(4000)".into();
        universe.base_alias = universe.base.clone();
        universe.ingredients = lake.ingredient_fingerprints(&universe.base).unwrap();
        universe.excludes = vec!["listed_lt:2y".into()];
        let as_of =
            Timestamp::from_micros(chrono::Utc::now().timestamp_micros().try_into().unwrap());
        let cap = 4 * 1024 * 1024 * 1024;
        let required = BTreeMap::from([("close".into(), "CNY".into())]);
        let window = DateRange::new(
            Date::from_civil(2012, 8, 23).unwrap(),
            Date::from_civil(2012, 8, 28).unwrap(),
        )
        .unwrap();
        assert!(
            env.daily_factor_coverage(&universe, &required, window, cap)
                .is_err()
        );
        let coverage = env
            .daily_factor_coverage_as_of(&universe, &required, window, cap, as_of)
            .unwrap();
        assert!(coverage.listing_source.is_some());
        env.verify_daily_factor_coverage(&coverage, &required, window, cap)
            .unwrap();
        let mut changed = coverage.clone();
        changed
            .listing_source
            .as_mut()
            .unwrap()
            .fingerprint
            .push('x');
        assert!(
            env.verify_daily_factor_coverage(&changed, &required, window, cap)
                .is_err()
        );
        changed = coverage.clone();
        changed.universe.excludes = vec!["listed_lt:1y".into()];
        assert!(
            env.verify_daily_factor_coverage(&changed, &required, window, cap)
                .is_err()
        );
        let bound = lake.with_listing_cutoff(as_of, 512 * 1024 * 1024).unwrap();
        let expected = coverage
            .days
            .iter()
            .map(|d| {
                bound
                    .members(&universe.base, &universe.excludes, d.date)
                    .unwrap()
            })
            .collect::<Vec<_>>();
        assert!(
            coverage
                .days
                .iter()
                .zip(&expected)
                .all(|(d, m)| d.members == m.len())
        );
        let expected_mask =
            crate::legacy::research::universe::UniverseLake::participation_fingerprint(
                &universe.base,
                &universe.excludes,
                &coverage
                    .days
                    .iter()
                    .zip(&expected)
                    .map(|(d, m)| (d.date, m.iter().cloned().collect()))
                    .collect::<Vec<_>>(),
            );
        drop(bound);
        let inputs = env
            .materialize_daily_factor_inputs(
                &coverage,
                &required,
                window,
                as_of,
                &VisibilityCtx::Prod(ProdCtx),
                cap,
            )
            .unwrap();
        assert_eq!(inputs.mask_fingerprint, expected_mask);
        let id = crate::storage::sources::stable_instrument_id("300114.SZ");
        assert!(!inputs.participation[0].contains(&id));
        assert!(inputs.participation[2].contains(&id));
        assert!(inputs.participation[3].contains(&id));
        let close = FieldName::new("close");
        let raw = inputs
            .panel(&env, &[close.clone()], PanelPriceBasis::Raw, false, cap)
            .unwrap();
        let column = raw.instruments().binary_search(&id).unwrap();
        // Authentic pre-entry observations remain for rolling warm-up.
        let before = raw.field_values(&close).unwrap()[column];
        let daily = crate::storage::sources::tushare::hive::read_parquet(&partition_file(
            &root.join("hive"),
            "daily",
            "trade_date",
            "20120823",
        ))
        .unwrap();
        let row = (0..daily.num_rows())
            .find(|&r| {
                super::super::universe::cell_str(&daily, "ts_code", r).as_deref()
                    == Some("300114.SZ")
            })
            .unwrap();
        assert_eq!(
            before.to_bits(),
            super::super::universe::cell_f64(&daily, "close", row)
                .unwrap()
                .to_bits()
        );
        assert!(before.is_finite());
        assert!(raw.field_missing(&close).unwrap()[column].is_none());
        drop(raw);
        drop(inputs);
        let mut unfiltered = universe.clone();
        unfiltered.excludes.clear();
        let old = env
            .daily_factor_coverage(&unfiltered, &required, window, cap)
            .unwrap();
        let canonical = env
            .daily_factor_coverage_as_of(&unfiltered, &required, window, cap, as_of)
            .unwrap();
        assert_eq!(old, canonical);
        assert!(
            serde_json::to_value(old)
                .unwrap()
                .get("listing_source")
                .is_none()
        );
    }

    #[test]
    fn data_ranked_partition_validation_real() {
        let _guard = REAL_LAKE.lock().unwrap();
        let (_, _, root) = configured_fixture();
        let path = partition_file(&root.join("hive"), "daily_basic", "trade_date", "20251230");
        let batch = crate::storage::sources::tushare::hive::read_parquet(&path).unwrap();
        validate_rank_partition(&batch, "20251230").unwrap();
        if batch.column_by_name("trade_date").is_some() {
            assert!(validate_rank_partition(&batch, "20251229").is_err());
        }
        let without_shares = batch
            .project(
                &(0..batch.num_columns())
                    .filter(|&i| batch.schema().field(i).name() != "free_share")
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        assert!(
            validate_rank_partition(&without_shares, "20251230")
                .unwrap_err()
                .to_string()
                .contains("free_share")
        );
    }
    // Both coverage and bounded acquisition hold the real lake's fetch lease.
    pub static REAL_LAKE: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    #[ignore = "requires genuine TuShare ranked membership and market partitions"]
    fn data_ranked_coverage_union_real() {
        let _guard = REAL_LAKE.lock().unwrap();
        let (env, mut universe, root) = configured_fixture();
        let lake = env.universe_lake().unwrap();
        universe.name = "ranked-union-real".into();
        universe.base_alias = "free_cap_top(4000)".into();
        universe.base = universe.base_alias.clone();
        universe.ingredients = lake.ingredient_fingerprints(&universe.base).unwrap();
        let window = DateRange::new(
            Date::from_civil(2025, 1, 2).unwrap(),
            Date::from_civil(2025, 3, 28).unwrap(),
        )
        .unwrap();
        let calendar = env.bound_calendar().unwrap();
        let dates = calendar.semantics().trading_days_in(window);
        let lease = crate::legacy::research::lake_lock::FetchLock::acquire(&root).unwrap();
        let original = dates
            .iter()
            .map(|date| {
                lake.members(&universe.base, &[], Date::try_from(*date).unwrap())
                    .unwrap()
            })
            .collect::<Vec<_>>();
        assert!(original.windows(2).any(|pair| pair[0] != pair[1]));
        let expected = original.iter().flatten().cloned().collect::<BTreeSet<_>>();
        let mut largest = 0;
        for date in dates {
            let ymd = Date::try_from(*date)
                .and_then(chrono::NaiveDate::try_from)
                .unwrap()
                .format("%Y%m%d")
                .to_string();
            let path = partition_file(&root.join("hive"), "daily_basic", "trade_date", &ymd);
            largest = largest.max(
                inspect_file(&path, "rank daily_basic", &mut Sha256::new(), u64::MAX).unwrap(),
            );
        }
        let cap = largest + (expected.len() as u64 + 4000) * 128 + 65536;
        let streamed = ranked_symbol_union(&lake, &root, &universe.base, &[], dates, cap).unwrap();
        assert_eq!(streamed, expected);
        assert!(
            ranked_members_budget(
                &root,
                &dates
                    .iter()
                    .map(|d| Date::try_from(*d).unwrap())
                    .collect::<Vec<_>>(),
                dates.len() * 4000,
                cap
            )
            .is_err()
        );
        assert!(
            ranked_symbol_union(
                &lake,
                &root,
                &universe.base,
                &[],
                &dates[..1],
                4000 * 128 + 65535
            )
            .is_err()
        );
        drop(lease);
        let required = BTreeMap::from([("close".into(), "CNY".into())]);
        let coverage = env
            .daily_factor_coverage(&universe, &required, window, 4 * 1024 * 1024 * 1024)
            .unwrap();
        assert_eq!(coverage.symbols, expected.into_iter().collect::<Vec<_>>());
        assert_eq!(
            coverage
                .days
                .iter()
                .map(|day| day.members)
                .collect::<Vec<_>>(),
            original.iter().map(Vec::len).collect::<Vec<_>>()
        );
        let reopened = env
            .inspect_factor_coverage(
                &universe,
                &required,
                window,
                4 * 1024 * 1024 * 1024,
                Some(&coverage),
                None,
                None,
            )
            .unwrap();
        // Expected mode deliberately skips observation-counter recomputation.
        // Its contract authenticates the source and dated coverage identities.
        assert_eq!(reopened.content_fingerprint, coverage.content_fingerprint);
        assert_eq!(reopened.calendar_fingerprint, coverage.calendar_fingerprint);
        assert_eq!(reopened.observation_versions, coverage.observation_versions);
        assert_eq!(reopened.symbols, coverage.symbols);
        assert_eq!(reopened.days, coverage.days);
        println!(
            "{} genuine dates; {} distinct stocks; union cap {cap}; exact collected/streamed symbols, daily member counts and fresh/expected coverage identities",
            dates.len(),
            streamed.len()
        );
    }

    pub fn configured_fixture() -> (AssembledDataEnv, UniverseDefinition, std::path::PathBuf) {
        let root = crate::testkit::require_tushare_root(
            "factor_library_binding_actual_coverage_and_configured_root",
        );
        configured_fixture_root(root)
    }

    fn configured_fixture_root(
        root: std::path::PathBuf,
    ) -> (AssembledDataEnv, UniverseDefinition, std::path::PathBuf) {
        let root_text = serde_json::to_string(root.to_str().unwrap()).unwrap();
        let config = crate::storage::config::parse_config(&format!(r#"
version = 1
[env]
scope = "research"
[data]
calendar_source = "local_daily"
[[data.sources]]
name = "local_daily"
kind = "tushare"
transport = "FileScan"
params = {{ root = {root_text} }}
rename = {{ ts_code = "symbol", trade_date = "trade_date", open = "open", high = "high", low = "low", close = "close", pre_close = "prev_close", vol = "volume", amount = "amount", adj_factor = "adj_factor", pe = "pe", pe_ttm = "pe_ttm", pb = "pb", ps = "ps", ps_ttm = "ps_ttm", total_mv = "total_mv", circ_mv = "circ_mv", turnover_rate = "turnover_rate", turnover_rate_f = "turnover_rate_f", volume_ratio = "volume_ratio", dv_ratio = "dv_ratio", dv_ttm = "dv_ttm", total_share = "total_share", float_share = "float_share", free_share = "free_share" }}
derive = ["vwap"]
[[data.datasets]]
name = "daily"
source = "local_daily"
frequency = "1d"
[[data.market_inputs]]
market = "CN"
frequency = "1d"
dataset = "daily"
"#)).unwrap();
        let env = super::super::assemble(&config).unwrap();
        let lake = env.universe_lake().unwrap();
        let universe = UniverseDefinition {
            name: "csi300".into(),
            base_alias: "hs300".into(),
            base: "000300.SH".into(),
            excludes: vec![],
            axis_fingerprint: lake.axis_fingerprint().unwrap(),
            ingredients: lake.ingredient_fingerprints("000300.SH").unwrap(),
        };
        (env, universe, root)
    }

    #[test]
    fn factor_library_binding_historical_member_missing_real_data() {
        use crate::{FieldName, MissingReason, PanelPriceBasis};
        use alfars_core::time::{ProdCtx, Timestamp, VisibilityCtx};
        use arrow::array::{Array, Float64Array, StringArray};
        let _guard = REAL_LAKE.lock().unwrap();
        let (mut env, universe, root) = configured_fixture();
        let day = Date::from_civil(2005, 4, 29).unwrap();
        let window = DateRange::new(day, day).unwrap();
        let required = [
            ("close".into(), "CNY".into()),
            ("adj_factor".into(), "1".into()),
        ]
        .into_iter()
        .collect();
        let cap = 4 * 1024 * 1024 * 1024;
        let coverage = env
            .daily_factor_coverage(&universe, &required, window, cap)
            .unwrap();
        assert!(coverage.symbols.iter().any(|symbol| symbol == "990018.SH"));
        assert!(coverage.days[0].raw_available);
        assert!(!coverage.days[0].execution_available);
        let dataset = env.registry.resolve(&coverage.dataset).unwrap();
        let source_id = env.registry.descriptor(&dataset).source;
        let declared =
            TushareHiveSource::new(source_id, &root).with_symbols(vec!["990018.SH".into()]);
        let error = declared.begin_bounded_read(window).err().unwrap();
        assert!(format!("{error:?}").contains("does not contain declared symbols"));

        let as_of =
            Timestamp::from_micros(chrono::Utc::now().timestamp_micros().try_into().unwrap());
        let inputs = env
            .materialize_daily_factor_inputs(
                &coverage,
                &required,
                window,
                as_of,
                &VisibilityCtx::Prod(ProdCtx),
                cap,
            )
            .unwrap();
        let member = crate::storage::sources::stable_instrument_id("990018.SH");
        assert!(inputs.participation[0].contains(&member));
        let fields = ["close", "adj_factor"].map(FieldName::new);
        let panel = inputs
            .panel(
                &env,
                &fields,
                PanelPriceBasis::Raw,
                true,
                cap - inputs.retained_allocation_bytes,
            )
            .unwrap();
        let cell = panel.instruments().binary_search(&member).unwrap();
        for field in &fields {
            assert!(panel.field_values(field).unwrap()[cell].is_nan());
            assert_eq!(
                panel.field_missing(field).unwrap()[cell],
                Some(MissingReason::Missing)
            );
        }
        // Genuine TuShare daily PIT observation: 000001.SZ, 2005-04-29, CNY.
        let peer = crate::storage::sources::stable_instrument_id("000001.SZ");
        let peer_cell = panel.instruments().binary_search(&peer).unwrap();
        assert_eq!(
            panel.field_values(&fields[0]).unwrap()[peer_cell].to_bits(),
            6.2_f64.to_bits()
        );
        assert_eq!(panel.field_missing(&fields[0]).unwrap()[peer_cell], None);
        assert_eq!(panel.dates().len(), 1);
        assert_eq!(panel.instruments().len(), coverage.symbols.len());

        // The authentic calculation union still contains this historical member
        // after suspension coverage begins; strict state must require its listing.
        let execution_day = Date::from_civil(2010, 1, 4).unwrap();
        let history_dates = env
            .bound_calendar()
            .unwrap()
            .semantics()
            .trading_days_in(DateRange::new(day, execution_day).unwrap())
            .iter()
            .map(|date| Date::try_from(*date).unwrap())
            .collect::<Vec<_>>();
        let participation = env
            .universe_lake()
            .unwrap()
            .participation("000300.SH", &[], &history_dates)
            .unwrap();
        let members = &participation.last().unwrap().1;
        let symbols = participation
            .iter()
            .flat_map(|(_, members)| members.iter().cloned())
            .collect::<BTreeSet<_>>();
        assert!(symbols.contains("990018.SH"));
        assert!(!members.contains("990018.SH"));
        let daily = crate::storage::sources::tushare::hive::read_parquet(&partition_file(
            &root.join("hive"),
            "daily",
            "trade_date",
            "20100104",
        ))
        .unwrap();
        let codes = daily
            .column_by_name("ts_code")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        let opens = daily
            .column_by_name("open")
            .unwrap()
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        let open_prices = (0..daily.num_rows())
            .filter(|&row| !opens.is_null(row))
            .map(|row| (codes.value(row).to_string(), opens.value(row)))
            .collect();
        let listing = super::super::factor_state::daily_listing_dates(
            &root,
            &coverage.observation_versions["stock_basic"],
            cap / 8,
            true,
        )
        .unwrap()
        .0;
        let error = super::super::factor_state::inspect_daily_execution_coverage(
            &root,
            "20100104",
            members,
            &symbols,
            &open_prices,
            &listing,
            None,
        )
        .unwrap_err();
        assert!(format!("{error:?}").contains("stock_basic lacks listing row for 990018.SH"));
    }

    #[test]
    fn factor_library_binding_partial_history_materializes_field_masks() {
        use crate::storage::sources::tushare::hive;
        use crate::{AdjustmentAnchor, FieldName, MissingReason, PanelPriceBasis};
        use alfars_core::time::{ProdCtx, Timestamp, VisibilityCtx};
        use arrow::array::{Float64Array, StringArray};
        let _guard = REAL_LAKE.lock().unwrap();
        let (_, _, original) = configured_fixture();
        let temporary = tempfile::tempdir().unwrap();
        let root = temporary.path();
        let day = "20240614";
        let mut files = vec![
            original.join("_fetch_state.json"),
            original.join("index_weight/000300.SH.parquet"),
        ];
        for table in ["stock_basic", "trade_cal", "index_basic"] {
            files.push(full_product(&original.join("hive"), table));
        }
        for table in [
            "daily",
            "adj_factor",
            "daily_basic",
            "stk_limit",
            "suspend_d",
        ] {
            files.push(partition_file(
                &original.join("hive"),
                table,
                "trade_date",
                day,
            ));
        }
        let logical = hive::checkpoint_logical_path("000300.SH").unwrap();
        let observed =
            hive::latest_pit_observed_at(&original.join("pit"), "index_weight", &logical)
                .unwrap()
                .unwrap();
        files.push(
            hive::pit_version_file(&original.join("pit"), "index_weight", &logical, &observed)
                .unwrap(),
        );
        let listing_logical = hive::full_logical_path("stock_basic").unwrap();
        let listing_observed =
            hive::latest_pit_observed_at(&original.join("pit"), "stock_basic", &listing_logical)
                .unwrap()
                .unwrap();
        files.push(
            hive::pit_version_file(
                &original.join("pit"),
                "stock_basic",
                &listing_logical,
                &listing_observed,
            )
            .unwrap(),
        );
        for file in files {
            let destination = root.join(file.strip_prefix(&original).unwrap());
            std::fs::create_dir_all(destination.parent().unwrap()).unwrap();
            std::fs::copy(file, destination).unwrap();
        }
        let (mut env, universe, _) = configured_fixture_root(root.to_path_buf());
        let date = Date::from_civil(2024, 6, 14).unwrap();
        let window = DateRange::new(date, date).unwrap();
        let required = [
            ("close".into(), "CNY".into()),
            ("adj_factor".into(), "1".into()),
        ]
        .into_iter()
        .collect();
        let cap = 4 * 1024 * 1024 * 1024;
        let original_coverage = env
            .daily_factor_coverage(&universe, &required, window, cap)
            .unwrap();
        assert_eq!(
            original_coverage.execution_fingerprint_version,
            ExecutionFingerprintVersion::PrimaryV4
        );
        env.verify_daily_factor_coverage(&original_coverage, &required, window, cap)
            .unwrap();
        // Remove one authentic observation in an isolated copy, never in the live lake.
        let path = partition_file(&root.join("hive"), "adj_factor", "trade_date", day);
        let adjustment = hive::read_parquet(&path).unwrap();
        let codes = adjustment
            .column_by_name("ts_code")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        let retained = (0..adjustment.num_rows())
            .filter(|i| codes.value(*i) != "000001.SZ")
            .map(|i| i as u32)
            .collect::<Vec<_>>();
        assert_eq!(retained.len() + 1, adjustment.num_rows());
        hive::write_parquet(&path, &hive::select_rows(&adjustment, &retained).unwrap()).unwrap();
        let DataError::Contract { detail } = env
            .verify_daily_factor_coverage(&original_coverage, &required, window, cap)
            .unwrap_err()
        else {
            panic!("changed authentic source must reject the original V4 identity");
        };
        assert_eq!(
            detail,
            "factor coverage: Data observations or binding identities changed since planning"
        );
        let daily = hive::read_parquet(&partition_file(
            &root.join("hive"),
            "daily",
            "trade_date",
            day,
        ))
        .unwrap();
        let codes = daily
            .column_by_name("ts_code")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        let index = (0..daily.num_rows())
            .find(|i| codes.value(*i) == "000001.SZ")
            .unwrap();
        let expected = daily
            .column_by_name("close")
            .unwrap()
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap()
            .value(index);
        let coverage = env
            .daily_factor_coverage(&universe, &required, window, cap)
            .unwrap();
        assert!(coverage.days[0].raw_available);
        let now = Timestamp::from_micros(chrono::Utc::now().timestamp_micros().try_into().unwrap());
        let inputs = env
            .materialize_daily_factor_inputs(
                &coverage,
                &required,
                window,
                now,
                &VisibilityCtx::Prod(ProdCtx),
                cap,
            )
            .unwrap();
        let fields = ["adj_factor", "close"].map(FieldName::new);
        let raw = inputs
            .panel(&env, &fields, PanelPriceBasis::Raw, false, cap)
            .unwrap();
        let id = crate::storage::sources::stable_instrument_id("000001.SZ");
        let cell = raw.instruments().binary_search(&id).unwrap();
        let value = |f: &FieldName| raw.field_values(f).unwrap()[cell];
        let mask = |f: &FieldName| raw.field_missing(f).unwrap()[cell].clone();
        assert_eq!(value(&fields[1]).to_bits(), expected.to_bits());
        assert_eq!(mask(&fields[1]), None);
        assert!(value(&fields[0]).is_nan());
        assert_eq!(mask(&fields[0]), Some(MissingReason::Missing));
        // Feed/Data's actual dense masks, rather than a test-authored mask,
        // reach the same adjustment owner used by bounded and Pool panels.
        let error = crate::feed::pool::apply_panel_price_basis(
            &fields,
            &[FieldName::new("close")],
            raw.dates(),
            &[id],
            PanelPriceBasis::BackwardAdjusted {
                anchor: AdjustmentAnchor::FirstValid,
            },
            fields.iter().map(value).collect(),
            fields.iter().map(mask).collect(),
        )
        .unwrap_err();
        assert!(matches!(error, DataError::PriceUnavailable { .. }));
    }

    #[test]
    fn factor_library_binding_actual_coverage_and_configured_root() {
        let _guard = REAL_LAKE.lock().unwrap();
        let (mut env, universe, root) = configured_fixture();
        let day = Date::from_civil(2024, 6, 14).unwrap();
        let window = DateRange::new(day, day).unwrap();
        let fields = [
            ("close", "CNY"),
            ("pe", "1"),
            ("turnover_rate", "1"),
            ("total_mv", "CNY"),
        ]
        .into_iter()
        .map(|(a, b)| (a.into(), b.into()))
        .collect();
        let coverage = env
            .daily_factor_coverage(
                &universe,
                &fields,
                DateRange::new(day, day).unwrap(),
                4 * 1024 * 1024 * 1024,
            )
            .unwrap();
        println!(
            "coverage: {:?}; fields: {:?}",
            coverage.days, coverage.fields
        );
        assert_eq!(coverage.days.len(), 1);
        assert_eq!(coverage.days[0].members, 300);
        assert!(coverage.days[0].observations_available);
        assert!(
            coverage.days[0].execution_available,
            "{:?}",
            coverage.days[0].issues
        );
        assert!(coverage.fields["close"].observed_cells > 0);
        assert!(coverage.fields["pe"].unavailable_cells > 0);
        env.verify_daily_factor_coverage(&coverage, &fields, window, 4 * 1024 * 1024 * 1024)
            .unwrap();
        let mut wrong_identity = coverage.clone();
        wrong_identity.content_fingerprint = "0".repeat(64);
        assert!(
            env.verify_daily_factor_coverage(
                &wrong_identity,
                &fields,
                window,
                4 * 1024 * 1024 * 1024
            )
            .is_err()
        );
        assert!(
            !serde_json::to_string(&coverage)
                .unwrap()
                .contains(root.to_str().unwrap())
        );
        // A differently configured source must not fall back to a valid
        // process-wide lake, even on a machine where one exists.
        env.tushare_roots.insert(
            "local_daily".into(),
            root.join("absent-factor-coverage-root")
                .to_string_lossy()
                .into_owned(),
        );
        assert!(env.universe_lake().unwrap().axis().is_err());
    }

    #[test]
    #[ignore = "full genuine local-lake coverage measurement; run explicitly before freezing the production roster"]
    fn factor_library_binding_full_local_coverage() {
        let _guard = REAL_LAKE.lock().unwrap();
        let (env, universe, _) = configured_fixture();
        let handle = env.registry.resolve("daily").unwrap();
        let fields = env
            .registry
            .descriptor(&handle)
            .contract
            .fields
            .iter()
            .filter(|field| !matches!(field.name.as_str(), "symbol" | "trade_date"))
            .map(|field| (field.name.as_str().to_string(), field.unit.clone()))
            .collect();
        let window = DateRange::new(
            Date::from_civil(2005, 4, 29).unwrap(),
            Date::from_civil(2026, 9, 18).unwrap(),
        )
        .unwrap();
        let coverage = env
            .daily_factor_coverage(&universe, &fields, window, 4 * 1024 * 1024 * 1024)
            .unwrap();
        std::fs::write(
            "target/factor-library-local-coverage.json",
            serde_json::to_vec(&coverage).unwrap(),
        )
        .unwrap();
        let first = coverage
            .days
            .iter()
            .find(|day| day.execution_available && day.observations_available);
        let last_gap = coverage
            .days
            .iter()
            .rfind(|day| !day.execution_available || !day.observations_available);
        println!(
            "coverage days={}, union={}, first complete={first:?}, last gap={last_gap:?}, final={:?}",
            coverage.days.len(),
            coverage.symbols.len(),
            coverage.days.last()
        );
        assert!(!coverage.days.is_empty());
    }

    #[test]
    #[ignore = "inspect authentic suspension conflicts discovered by full coverage"]
    fn factor_library_binding_suspension_gap_evidence() {
        let _guard = REAL_LAKE.lock().unwrap();
        let (env, universe, root) = configured_fixture();
        let date = Date::from_civil(2026, 9, 15).unwrap();
        let members = env
            .universe_lake()
            .unwrap()
            .members("000300.SH", &[], date)
            .unwrap();
        let batch = crate::storage::sources::tushare::hive::read_parquet(&partition_file(
            &root.join("hive"),
            "suspend_d",
            "trade_date",
            "20260915",
        ))
        .unwrap();
        for row in 0..batch.num_rows() {
            let symbol = super::super::universe::cell_str(&batch, "ts_code", row);
            if symbol.as_ref().is_some_and(|s| members.contains(s)) {
                println!(
                    "{:?}",
                    ["ts_code", "trade_date", "suspend_timing", "suspend_type"]
                        .map(|f| (f, super::super::universe::cell_str(&batch, f, row)))
                );
            }
        }
        let field = env
            .registry
            .descriptor(&env.registry.resolve("daily").unwrap())
            .contract
            .fields
            .iter()
            .find(|field| field.name.as_str() == "open")
            .unwrap()
            .clone();
        let coverage = env
            .daily_factor_coverage(
                &universe,
                &BTreeMap::from([("open".to_string(), field.unit)]),
                DateRange::new(date, date).unwrap(),
                4 * 1024 * 1024 * 1024,
            )
            .expect("registered-source coverage after suspension decoding repair");
        assert_eq!(coverage.days.len(), 1);
        let day = &coverage.days[0];
        assert!(
            day.observations_available && day.execution_available,
            "{day:?}"
        );
        println!("repaired suspension-date coverage: {day:?}");
    }

    #[test]
    fn daily_state_suspended_missing_limits_real_data() {
        let _guard = REAL_LAKE.lock().unwrap();
        use crate::*;
        use alfars_core::time::{ProdCtx, Timestamp, VisibilityCtx};
        let (mut env, universe, _) = configured_fixture();
        let required = BTreeMap::from([
            ("open".to_string(), "CNY".to_string()),
            ("close".to_string(), "CNY".to_string()),
        ]);
        let window = DateRange::new(
            Date::from_civil(2014, 4, 24).unwrap(),
            Date::from_civil(2014, 4, 28).unwrap(),
        )
        .unwrap();
        let cap = 4 * 1024 * 1024 * 1024;
        let coverage = env
            .daily_factor_coverage(&universe, &required, window, cap)
            .unwrap();
        assert_eq!(coverage.days.len(), 3);
        assert!(
            coverage.days.iter().all(|d| d.execution_available),
            "{:?}",
            coverage.days
        );
        let inputs = env
            .materialize_daily_factor_inputs(
                &coverage,
                &required,
                window,
                Timestamp::from_micros(chrono::Utc::now().timestamp_micros().try_into().unwrap()),
                &VisibilityCtx::Prod(ProdCtx),
                cap,
            )
            .unwrap();
        for (field, benchmark, prior_price) in [
            ("open", StateBenchmark::Open, 9.99_f64),
            ("close", StateBenchmark::Close, 10.96_f64),
        ] {
            let field = FieldName::new(field);
            let raw = inputs
                .panel(&env, &[field.clone()], PanelPriceBasis::Raw, false, cap)
                .unwrap();
            let version = StablePanelVersion::from_runtime(
                raw.version(),
                raw.dates(),
                raw.instruments(),
                &env.registry,
                "1d",
                Some("cr129-real-membership".into()),
                Some("cr129-raw-benchmark".into()),
            )
            .unwrap();
            let participation = inputs
                .participation
                .iter()
                .flat_map(|members| {
                    raw.instruments().iter().map(|id| {
                        if members.contains(id) {
                            ParticipationState::InUniverse
                        } else {
                            ParticipationState::OutsideParticipation
                        }
                    })
                })
                .collect::<Vec<_>>();
            let wire = env
                .daily_tradable_state_under_lease(
                    &VersionedPanelInput {
                        core: raw.core().clone(),
                        version,
                    },
                    &participation,
                    benchmark,
                    cap,
                    inputs.read_lease(),
                )
                .unwrap();
            let asset = raw
                .instruments()
                .binary_search(&crate::storage::sources::stable_instrument_id("000061.SZ"))
                .unwrap();
            let n = raw.instruments().len();
            assert_eq!(
                raw.field_values(&field).unwrap()[asset].to_bits(),
                prior_price.to_bits()
            );
            for t in 1..3 {
                let cell = t * n + asset;
                assert_eq!(
                    wire.cells[cell].participation,
                    ParticipationState::InUniverse
                );
                assert_eq!(
                    wire.cells[cell].market,
                    Some(MarketTradableState::Suspended)
                );
                assert!(raw.field_values(&field).unwrap()[cell].is_nan());
                assert_eq!(
                    raw.field_missing(&field).unwrap()[cell],
                    Some(MissingReason::Missing)
                );
            }
            assert_eq!(
                wire.published_limits[n + asset].observation,
                PublishedLimitObservation::NotRequiredSuspended
            );
            for (t, up, down) in [(0, 11.17, 9.14), (2, 12.06, 9.86)] {
                assert_eq!(
                    wire.published_limits[t * n + asset].observation,
                    PublishedLimitObservation::Published {
                        up: PublishedLimitSide::Bound { raw_price: up },
                        down: PublishedLimitSide::Bound { raw_price: down },
                    }
                );
            }
            wire.validate_axes().unwrap();
            let encoded = serde_json::to_vec(&wire).unwrap();
            let reopened: DailyTradableState = serde_json::from_slice(&encoded).unwrap();
            reopened.validate_axes().unwrap();
            assert_eq!(reopened, wire);
            for prior in [
                "cn-listed-stock-state.v1",
                "cn-listed-stock-state.v2",
                "cn-listed-stock-state.v3",
            ] {
                let mut wrong = wire.clone();
                wrong.state_rule_version = prior.into();
                if prior != "cn-listed-stock-state.v3" {
                    wrong.listing_source = None;
                }
                wrong.payload_fingerprint = wrong.computed_payload_fingerprint().unwrap();
                assert!(wrong.validate_axes().is_err());
            }
            let mut wrong = wire.clone();
            wrong.cells[n + asset].market = Some(MarketTradableState::Normal);
            wrong.payload_fingerprint = wrong.computed_payload_fingerprint().unwrap();
            assert!(wrong.validate_axes().is_err());
        }
    }

    #[test]
    fn daily_state_delisting_effective_date_real_data() {
        let _guard = REAL_LAKE.lock().unwrap();
        use crate::*;
        use alfars_core::time::{ProdCtx, Timestamp, VisibilityCtx};
        let (mut env, universe, _) = configured_fixture();
        let required = BTreeMap::from([("open".to_string(), "CNY".to_string())]);
        let cap = 4 * 1024 * 1024 * 1024;
        for (month, before, effective, after, symbol, up, down) in [
            (3, 3, 4, 5, "600837.SH", 11.45_f64, 9.37_f64),
            (9, 4, 5, 8, "601989.SH", 5.61_f64, 4.59_f64),
        ] {
            let delisted = Date::from_civil(2025, month, effective).unwrap();
            let window = DateRange::new(
                Date::from_civil(2025, month, before).unwrap(),
                Date::from_civil(2025, month, after).unwrap(),
            )
            .unwrap();
            let coverage = env
                .daily_factor_coverage(&universe, &required, window, cap)
                .unwrap();
            assert_eq!(coverage.days.len(), 3);
            assert!(
                coverage.days.iter().all(|day| day.execution_available),
                "{:?}",
                coverage.days
            );
            let as_of =
                Timestamp::from_micros(chrono::Utc::now().timestamp_micros().try_into().unwrap());
            let inputs = env
                .materialize_daily_factor_inputs(
                    &coverage,
                    &required,
                    window,
                    as_of,
                    &VisibilityCtx::Prod(ProdCtx),
                    cap,
                )
                .unwrap();
            let raw = inputs
                .panel(
                    &env,
                    &[FieldName::new("open")],
                    PanelPriceBasis::Raw,
                    false,
                    cap,
                )
                .unwrap();
            let version = StablePanelVersion::from_runtime(
                raw.version(),
                raw.dates(),
                raw.instruments(),
                &env.registry,
                "1d",
                Some("cr119-real-membership".into()),
                Some("cr119-raw-open".into()),
            )
            .unwrap();
            let participation = inputs
                .participation
                .iter()
                .flat_map(|members| {
                    raw.instruments().iter().map(|id| {
                        if members.contains(id) {
                            ParticipationState::InUniverse
                        } else {
                            ParticipationState::OutsideParticipation
                        }
                    })
                })
                .collect::<Vec<_>>();
            let wire = env
                .daily_tradable_state_under_lease(
                    &VersionedPanelInput {
                        core: raw.core().clone(),
                        version,
                    },
                    &participation,
                    StateBenchmark::Open,
                    cap,
                    inputs.read_lease(),
                )
                .unwrap();
            let asset = raw
                .instruments()
                .binary_search(&crate::storage::sources::stable_instrument_id(symbol))
                .unwrap();
            for t in 0..3 {
                let cell = t * raw.instruments().len() + asset;
                assert_eq!(
                    wire.cells[cell].participation,
                    ParticipationState::InUniverse
                );
                assert!(raw.field_values(&FieldName::new("open")).unwrap()[cell].is_nan());
                assert_eq!(
                    raw.field_missing(&FieldName::new("open")).unwrap()[cell],
                    Some(MissingReason::Missing)
                );
                assert_eq!(
                    wire.cells[cell].market,
                    Some(if t == 0 {
                        MarketTradableState::Suspended
                    } else {
                        MarketTradableState::Delisted
                    })
                );
                let expected = if t == 0 {
                    PublishedLimitObservation::Published {
                        up: PublishedLimitSide::Bound { raw_price: up },
                        down: PublishedLimitSide::Bound { raw_price: down },
                    }
                } else {
                    PublishedLimitObservation::NotRequiredDelisted {
                        delist_date: delisted,
                    }
                };
                assert_eq!(wire.published_limits[cell].observation, expected);
            }
            wire.validate_axes().unwrap();
            let encoded = serde_json::to_vec(&wire).unwrap();
            let reopened: DailyTradableState = serde_json::from_slice(&encoded).unwrap();
            reopened.validate_axes().unwrap();
            assert_eq!(reopened, wire);
            assert_eq!(serde_json::to_vec(&reopened).unwrap(), encoded);
            let terminal_cell = raw.instruments().len() + asset;
            for corruption in 0..6 {
                let mut wrong = wire.clone();
                match corruption {
                    0 => wrong.cells[terminal_cell].market = Some(MarketTradableState::Normal),
                    1 => {
                        wrong.published_limits[terminal_cell].observation =
                            PublishedLimitObservation::NotRequiredDelisted {
                                delist_date: Date::from_civil(2025, month, after).unwrap(),
                            }
                    }
                    2 => {
                        wrong.state_rule_version = "cn-listed-stock-state.v2".into();
                        wrong.listing_source = None;
                    }
                    3 => wrong.listing_source = None,
                    4 => wrong
                        .listing_source
                        .as_mut()
                        .unwrap()
                        .source_name
                        .push_str("-other"),
                    5 => wrong.listing_source.as_mut().unwrap().run_cutoff_micros += 1,
                    _ => unreachable!(),
                }
                wrong.payload_fingerprint = wrong.computed_payload_fingerprint().unwrap();
                assert!(wrong.validate_axes().is_err(), "corruption {corruption}");
            }
            println!(
                "{symbol}: predecessor Suspended, effective day and successor Delisted; membership and missing raw prices preserved"
            );
        }
    }

    #[test]
    fn factor_library_binding_bounded_panel_matches_pool() {
        let _guard = REAL_LAKE.lock().unwrap();
        use crate::*;
        use alfars_core::time::{Frequency, ProdCtx, Timestamp, VisibilityCtx};
        let (mut env, universe, _) = configured_fixture();
        let window = DateRange::new(
            Date::from_civil(2024, 5, 27).unwrap(),
            Date::from_civil(2024, 7, 3).unwrap(),
        )
        .unwrap();
        let required = [
            ("close", "CNY"),
            ("vwap", "CNY"),
            ("adj_factor", "1"),
            ("pe", "1"),
            ("turnover_rate", "1"),
        ]
        .into_iter()
        .map(|(f, u)| (f.into(), u.into()))
        .collect();
        let cap = 4 * 1024 * 1024 * 1024;
        let coverage = env
            .daily_factor_coverage(&universe, &required, window, cap)
            .unwrap();
        let calendar = env.bound_calendar().unwrap();
        // A corrected price/indicator observation may postdate the calendar.
        let as_of =
            Timestamp::from_micros(chrono::Utc::now().timestamp_micros().try_into().unwrap());
        let visibility = VisibilityCtx::Prod(ProdCtx);
        let bounded = env
            .materialize_daily_factor_inputs(&coverage, &required, window, as_of, &visibility, cap)
            .unwrap();
        assert_eq!(
            bounded.observation_fingerprint,
            coverage.content_fingerprint
        );
        assert_eq!(bounded.participation.len(), bounded.dates().len());
        assert!(bounded.retained_allocation_bytes < cap);
        let master = Master::new(&env.archive, &env.registry);
        let pool = env.pool(&master);
        let dataset = env.registry.resolve("daily").unwrap();
        let source = env.registry.descriptor(&dataset).source;
        env.feed
            .sync(
                &pool,
                &source,
                &dataset,
                SyncMode::FullBaseline,
                Some(window),
            )
            .unwrap();
        let transition = bounded
            .participation
            .windows(2)
            .position(|days| days[0] != days[1])
            .expect("real CSI 300 membership transition in the observed window")
            + 1;
        let execution_window = DateRange::new(
            Date::try_from(bounded.dates()[transition]).unwrap(),
            window.end(),
        )
        .unwrap();
        for selected_window in [window, execution_window] {
            let first = bounded
                .dates()
                .iter()
                .position(|d| *d == alfars_core::time::TradingDate::from(selected_window.start()))
                .unwrap();
            let selected_ids = bounded.participation[first..]
                .iter()
                .flat_map(|members| members.iter().copied())
                .collect::<BTreeSet<_>>();
            if selected_window == execution_window {
                assert!(
                    selected_ids.len() < bounded.instruments().len(),
                    "real index removal boundary"
                );
            }
            for (name, basis) in [
                ("close", PanelPriceBasis::Raw),
                ("pe", PanelPriceBasis::Raw),
                ("turnover_rate", PanelPriceBasis::Raw),
                (
                    "close",
                    PanelPriceBasis::BackwardAdjusted {
                        anchor: AdjustmentAnchor::FirstValid,
                    },
                ),
                (
                    "vwap",
                    PanelPriceBasis::BackwardAdjusted {
                        anchor: AdjustmentAnchor::FirstValid,
                    },
                ),
            ] {
                let fields = vec![FieldName::new(name)];
                let mut inputs = fields.clone();
                if basis != PanelPriceBasis::Raw {
                    inputs.push(FieldName::new("adj_factor"));
                }
                let spec = PanelSpec::try_new(
                    &env.registry,
                    &env.symbol_ids,
                    "CN".into(),
                    selected_ids
                        .iter()
                        .map(|id| PanelInput::new(dataset, *id, inputs.clone()))
                        .collect(),
                    fields.clone(),
                    selected_window,
                    as_of,
                    Frequency::D1,
                    None,
                    Usage::Research,
                    basis,
                )
                .unwrap();
                let expected = pool.panel(&visibility, &calendar, &spec).unwrap();
                let actual = bounded
                    .panel_for_spec(&env, &visibility, &calendar, &spec, cap)
                    .unwrap();
                assert!(matches!(
                    bounded.panel_for_spec(&env, &visibility, &calendar, &spec, 1),
                    Err(DataError::ResourceLimit { .. })
                ));
                assert_eq!(actual.dates(), expected.dates());
                assert_eq!(actual.instruments(), expected.instruments());
                assert_eq!(
                    actual.field_missing(&fields[0]).unwrap(),
                    expected.field_missing(&fields[0]).unwrap()
                );
                for (a, b) in actual
                    .field_values(&fields[0])
                    .unwrap()
                    .iter()
                    .zip(expected.field_values(&fields[0]).unwrap())
                {
                    assert!(
                        a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()),
                        "{name}: {a} != {b}"
                    );
                }
            }
        }
        // Nested warm-up is calculated on genuine observations before selecting
        // the execution suffix and its changed membership union.
        use crate::expr::{EvalEngine, ExprInput, FactorId, OperatorRegistry, PreparedEvalRequest};
        let operators = OperatorRegistry::platform();
        let expression =
            crate::expr::parse_checked_program("ts_mean(ts_delta(close, 1), 2)", &operators)
                .unwrap();
        let panel = bounded
            .panel(
                &env,
                &[FieldName::new("close")],
                PanelPriceBasis::Raw,
                true,
                cap,
            )
            .unwrap();
        let request = PreparedEvalRequest::new(
            FactorId::from_persisted(1).unwrap(),
            expression,
            vec![ExprInput::panel(panel)],
            "CN".into(),
            None,
            Some(crate::expr::eval::Participation {
                members: bounded.participation.clone(),
                min_count: 0,
                fingerprint: bounded.mask_fingerprint.clone(),
            }),
            &operators,
        )
        .unwrap();
        let value = EvalEngine::new(&operators)
            .evaluate_batch(&request)
            .unwrap();
        let (projected, version, mask) = bounded
            .project_factor(
                &env,
                value.panel(),
                &value.input_version,
                value.mask_fingerprint.as_deref(),
                execution_window,
                cap,
            )
            .unwrap();
        assert_ne!(version.fingerprint(), value.input_version.fingerprint());
        assert_ne!(mask, bounded.mask_fingerprint);
        let first = value
            .dates()
            .iter()
            .position(|d| *d == alfars_core::time::TradingDate::from(execution_window.start()))
            .unwrap();
        let selected = projected
            .instruments()
            .iter()
            .map(|id| value.instruments().binary_search(id).unwrap())
            .collect::<Vec<_>>();
        for (row, expected_row) in (first..value.dates().len()).enumerate() {
            for (column, expected_column) in selected.iter().enumerate() {
                let i = row * selected.len() + column;
                let j = expected_row * value.instruments().len() + expected_column;
                assert_eq!(projected.channel_missing(0).unwrap()[i], value.missing()[j]);
                assert_eq!(
                    projected.channel_values(0).unwrap()[i].to_bits(),
                    value.values()[j].to_bits()
                );
            }
        }
        let lagged = crate::expr::lag_factor_panel_once(&projected.to_wire()).unwrap();
        let full_lagged = crate::expr::lag_factor_panel_once(&value.panel().to_wire()).unwrap();
        assert!(
            lagged.missing[..selected.len()]
                .iter()
                .all(|m| *m == Some(MissingReason::Missing))
        );
        for row in 1..projected.dates().len() {
            for (column, expected_column) in selected.iter().enumerate() {
                let i = row * selected.len() + column;
                let j = (first + row) * value.instruments().len() + expected_column;
                assert_eq!(lagged.missing[i], full_lagged.missing[j]);
                assert_eq!(lagged.values[i], full_lagged.values[j]);
            }
        }
        assert!(matches!(
            bounded.project_factor(
                &env,
                value.panel(),
                &value.input_version,
                value.mask_fingerprint.as_deref(),
                execution_window,
                1
            ),
            Err(DataError::ResourceLimit { .. })
        ));
        let non_suffix =
            DateRange::new(window.start(), Date::from_civil(2024, 6, 14).unwrap()).unwrap();
        assert!(
            bounded
                .project_factor(
                    &env,
                    value.panel(),
                    &value.input_version,
                    value.mask_fingerprint.as_deref(),
                    non_suffix,
                    cap
                )
                .is_err()
        );
        assert!(
            bounded
                .project_factor(
                    &env,
                    value.panel(),
                    &version,
                    value.mask_fingerprint.as_deref(),
                    execution_window,
                    cap
                )
                .is_err()
        );
    }
}
