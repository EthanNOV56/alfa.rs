//! cr-057alpha §1.2-bis-2: declarative startup configuration — a TOML file
//! (explicit path, no directory convention) parsed at startup into the SAME
//! registration verbs as the programmatic path (`register_source` with the
//! rename-assembled `SourceSchemaMap` → `register` → `register_composite`);
//! there is no second registration channel.
//!
//! Domain discipline: top-level tables are config domains; `version = 1` is
//! mandatory; an unknown top-level domain / an unknown key inside a known
//! domain / an unknown version is a startup-time Err. First domains:
//! `[env]` / `[instrument]` / `[data]`.
//!
//! Parse discipline (fail-closed): bad TOML / dangling references
//! (routes / datasets.source / composites.fields / instrument.master_source)
//! / registration-validation failure / unknown domain / unknown key /
//! unknown version / credential-vocabulary keys = explicit startup Err —
//! the lab never enters a half-configured state.
//!
//! `[instrument].symbols` semantics (review-1 F-4): the ingest supply scope
//! (the symbol filter fed to ClickHouse `with_symbols`), NOT a query-time
//! universe filter (data-surface I-35 boundary).
//!
//! Contract derivation (F-3/F-8): `[[data.datasets]]` carries the minimal
//! key set (name/source/frequency/partition_keys optional); the
//! `DataContract` fields are derived from the canonical contract catalog by
//! field name — a catalog miss is a registration-time Err. A dataset
//! contract = the dimension columns + the source's rename canonical
//! targets + every field the dataset is authoritative for in any composite.
//! Descriptor defaults pinned at implementation time (market = "CN", the
//! only market the timezone channel knows; fixture-shaped caliber /
//! disclosure / missing / timestamp semantics mirroring the data-test
//! fixtures): no default exempts any fail-closed check.

use super::archive::Archive;
use super::sources::tushare::source::{TushareHiveSource, TushareProduct};
use super::sources::{ClickHouseBatchSource, CsvFileSource, ParquetFileSource};
use super::store::Store;
use crate::feed::pool::Pool;
use crate::feed::stream::Feed;
use crate::schema::canonical::{
    CanonicalFieldCatalog, catalog_frequency_label, frequency_from_catalog_label,
};
use crate::schema::gateway::Gateway;
use crate::schema::master::Master;
use crate::schema::registry::{CompositeDatasetDecl, CompositeField, DatasetRegistry};
use crate::schema::types::*;
use alfars_core::time::Frequency;
use serde::Deserialize;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

// ---------------------------------------------------------------------------
// raw TOML shapes (deny_unknown_fields = the unknown-key startup Err)
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawConfig {
    version: u32,
    env: RawEnv,
    instrument: Option<RawInstrument>,
    data: RawData,
    // Other subsystems' domains share the same file (config.example.toml
    // header: "each subsystem reads only its own domains and ignores the
    // rest" — fetch-tushare reads [tushare]/[paths], the mine layer reads
    // [mine]). Accepted and ignored here; a genuinely unknown domain still
    // fails closed via deny_unknown_fields (cr-062: from_config previously
    // rejected the stock `alfars init` template wholesale).
    // Underscore-prefixed + renamed: the values are accepted (so serde
    // tolerates the domains) and intentionally never read.
    #[serde(rename = "tushare")]
    _tushare: Option<RawTushareIgnored>,
    #[serde(rename = "paths")]
    _paths: Option<RawPathsIgnored>,
    #[serde(rename = "mine")]
    _mine: Option<toml::Value>,
    #[serde(rename = "factor_warehouse")]
    _factor_warehouse: Option<toml::Value>,
    #[serde(rename = "distributed_research")]
    _distributed_research: Option<toml::Value>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawTushareIgnored {
    #[serde(rename = "endpoint")]
    _endpoint: Option<String>,
    #[serde(rename = "token")]
    _token: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawPathsIgnored {
    #[serde(rename = "save_dir")]
    _save_dir: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawEnv {
    scope: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawInstrument {
    master_source: Option<String>,
    /// Auto-registration policy: the supply
    /// accepts BOTH forms under one key — array-of-tables (symbol +
    /// asset_class each) and the batch flat array `symbols = ["...", ...]`
    /// (equity assumed). Mixed lists are rejected by the untagged enum.
    #[serde(default, deserialize_with = "deserialize_symbols")]
    symbols: Vec<InstrumentSymbol>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum RawSymbolEntry {
    Table(RawSymbol),
    Flat(String),
}

fn deserialize_symbols<'de, D>(deserializer: D) -> Result<Vec<InstrumentSymbol>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let raw: Vec<RawSymbolEntry> = Vec::deserialize(deserializer)?;
    Ok(raw
        .into_iter()
        .map(|entry| match entry {
            RawSymbolEntry::Table(s) => InstrumentSymbol {
                symbol: s.symbol,
                asset_class: s.asset_class,
            },
            RawSymbolEntry::Flat(code) => InstrumentSymbol {
                symbol: code,
                asset_class: AssetClass::Equity,
            },
        })
        .collect())
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawSymbol {
    symbol: String,
    /// AssetClass lowercase serde form (types.rs `AssetClass` serde rename).
    asset_class: AssetClass,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawData {
    #[serde(default)]
    calendar_source: Option<String>,
    #[serde(default)]
    routes: BTreeMap<String, String>,
    #[serde(default)]
    market_inputs: Vec<RawMarketInputBinding>,
    #[serde(default)]
    sources: Vec<RawSource>,
    #[serde(default)]
    datasets: Vec<RawDataset>,
    #[serde(default)]
    composites: Vec<RawComposite>,
    #[serde(default)]
    rule_catalogs: Vec<RawRuleCatalog>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawRuleCatalog {
    name: String,
    root: String,
    format: String,
    relative_path: String,
    #[serde(default)]
    documents: Vec<RawRuleDocument>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawRuleDocument {
    url: String,
    sha256: String,
    relative_path: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawMarketInputBinding {
    market: String,
    frequency: String,
    dataset: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawSource {
    name: String,
    kind: String,
    transport: String,
    #[serde(default)]
    params: HashMap<String, String>,
    #[serde(default)]
    rename: BTreeMap<String, String>,
    #[serde(default)]
    derive: Vec<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawDataset {
    name: String,
    source: String,
    frequency: String,
    #[serde(default)]
    partition_keys: Vec<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawComposite {
    name: String,
    frequency: String,
    rule_version: String,
    fields: BTreeMap<String, String>,
}

// ---------------------------------------------------------------------------
// typed startup config (parse output; all vocabularies resolved)
// ---------------------------------------------------------------------------

/// `[[instrument.symbols]]` entry: ingest supply scope, not a universe filter.
#[derive(Debug, Clone, PartialEq)]
pub struct InstrumentSymbol {
    pub symbol: String,
    pub asset_class: AssetClass,
}

/// Physical source kind (closed vocabulary: clickhouse | parquet | csv | tushare).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceKind {
    ClickHouse,
    Parquet,
    Csv,
    Tushare,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SourceDecl {
    pub name: String,
    pub kind: SourceKind,
    pub transport: Capability,
    pub params: HashMap<String, String>,
    /// rename increment: physical column → canonical field.
    pub rename: BTreeMap<String, String>,
    /// Canonical fields derived by the shared ingest pipeline.
    pub derive: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DatasetDecl {
    pub name: String,
    pub source: String,
    /// Descriptor frequency.  Tick is an event-family label rather than a
    /// bar `Frequency`, so its registered descriptor retains the established
    /// `D1` convention while `family` preserves the non-bar identity.
    pub frequency: Frequency,
    pub family: DatasetFamily,
    /// File-source hive partition keys (§D); carried for the batch-4
    /// hive/DataFusion layer — parsed, not consumed, this batch.
    pub partition_keys: Vec<String>,
}

/// Physical-dataset family.  `Frequency` remains bar-only; tick is carried
/// only on this internal configuration channel and never added to the frozen
/// temporal vocabulary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DatasetFamily {
    Bar(Frequency),
    Tick,
}

impl DatasetFamily {
    fn catalog_label(self) -> &'static str {
        match self {
            Self::Bar(frequency) => catalog_frequency_label(frequency),
            Self::Tick => "tick",
        }
    }

    fn descriptor_frequency(self) -> Frequency {
        match self {
            Self::Bar(frequency) => frequency,
            Self::Tick => Frequency::D1,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct CompositeDecl {
    pub name: String,
    pub frequency: Frequency,
    pub rule_version: String,
    /// canonical field → authoritative member dataset name.
    pub fields: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MarketInputBinding {
    market: String,
    frequency: Frequency,
    dataset: String,
}

impl MarketInputBinding {
    pub(crate) fn new(market: String, frequency: Frequency, dataset: String) -> Self {
        Self {
            market,
            frequency,
            dataset,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RuleDocumentBinding {
    pub url: String,
    pub sha256: String,
    pub relative_path: String,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RuleCatalogBinding {
    pub name: String,
    pub root: String,
    pub format: String,
    pub relative_path: String,
    pub documents: Vec<RuleDocumentBinding>,
}

impl MarketInputBinding {
    pub fn market(&self) -> &str {
        &self.market
    }

    pub fn frequency(&self) -> Frequency {
        self.frequency
    }

    pub fn dataset(&self) -> &str {
        &self.dataset
    }
}

/// The typed startup config: every vocabulary (scope / kind / transport /
/// frequency / asset_class) resolved, every credential-vocabulary key
/// rejected; cross-references are validated at `assemble`.
#[derive(Debug, Clone, PartialEq)]
pub struct StartupConfig {
    pub scope: String,
    pub calendar_source: Option<String>,
    pub instruments: Vec<InstrumentSymbol>,
    pub master_source: Option<String>,
    /// Frequency route table: key = Frequency prefix + "tick" (closed
    /// vocabulary, every key optional), value = declared dataset name
    /// (physical or composite). Undeclared frequencies hard-error at
    /// resolve time (batch-6 pybind face); the table is only stored here.
    pub routes: BTreeMap<String, String>,
    pub market_inputs: Vec<MarketInputBinding>,
    pub sources: Vec<SourceDecl>,
    pub datasets: Vec<DatasetDecl>,
    pub composites: Vec<CompositeDecl>,
    pub rule_catalogs: Vec<RuleCatalogBinding>,
}

// ---------------------------------------------------------------------------
// credential vocabulary (I-14: credentials only ever travel via .env)
// ---------------------------------------------------------------------------

/// cr-057alpha §C (F-6): one shared credential-key vocabulary —
/// secret / api / token / key / password, case-insensitive substring. This
/// is the same vocabulary as the binding-layer `PyDataSource` check
/// (pybind.rs:1544-1548; the pybind face adopts this shared implementation
/// with batch 6 — this batch does not touch pybind). A match anywhere a
/// config key is free-form = startup-time Err.
pub fn credential_like_key(key: &str) -> bool {
    let k = key.to_lowercase();
    ["secret", "api", "token", "key", "password"]
        .iter()
        .any(|v| k.contains(v))
}

fn config_err(reason: impl Into<String>) -> DataError {
    DataError::Internal {
        reason: reason.into(),
    }
}

fn validate_relative_path(value: &str, label: &str) -> Result<(), DataError> {
    let path = Path::new(value);
    if value.is_empty()
        || value.len() > 4096
        || path.is_absolute()
        || path
            .components()
            .any(|component| !matches!(component, std::path::Component::Normal(_)))
    {
        return Err(config_err(format!(
            "{label} must be a nonempty component-normal relative UTF-8 path"
        )));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// parse
// ---------------------------------------------------------------------------

/// Parse TOML text into the typed startup config (fail-closed on every
/// branch). Cross-references are NOT resolved here — that is `assemble`.
pub fn parse_config(text: &str) -> Result<StartupConfig, DataError> {
    let raw: RawConfig =
        toml::from_str(text).map_err(|e| config_err(format!("config TOML parse failed: {e}")))?;
    if raw.version != 1 {
        return Err(config_err(format!(
            "unknown config version {} (only version = 1 is supported)",
            raw.version
        )));
    }
    if raw.env.scope != "research" && raw.env.scope != "production" {
        return Err(config_err(format!(
            "env.scope must be research|production, got {:?}",
            raw.env.scope
        )));
    }

    // Credential vocabulary: scanned over every free-form key position in
    // the config (params / rename / routes / composite fields). Structural
    // keys are already pinned by deny_unknown_fields, so these four maps
    // are the only places an arbitrary key can appear.
    let scan_key = |key: &str| -> Result<(), DataError> {
        if credential_like_key(key) {
            return Err(config_err(format!(
                "credential-like key '{key}' is forbidden in config (I-14); credentials only travel via .env"
            )));
        }
        Ok(())
    };
    for source in &raw.data.sources {
        for key in source.params.keys().chain(source.rename.keys()) {
            scan_key(key)?;
        }
    }
    for key in raw.data.routes.keys() {
        scan_key(key)?;
    }
    for composite in &raw.data.composites {
        for key in composite.fields.keys() {
            scan_key(key)?;
        }
    }

    let mut rule_catalog_names = HashSet::new();
    let mut rule_catalogs = Vec::with_capacity(raw.data.rule_catalogs.len());
    for catalog in &raw.data.rule_catalogs {
        if !rule_catalog_names.insert(catalog.name.as_str())
            || catalog.name.trim().is_empty()
            || catalog.root.trim().is_empty()
            || !matches!(
                catalog.format.as_str(),
                "alfars-cn-cash-equity-rules-v1"
                    | "alfars-cn-share-exchange-v1"
                    | "alfars-cn-share-exchange-v2"
                    | "alfars-cn-termination-notices-v1"
            )
        {
            return Err(config_err(format!(
                "invalid or duplicate account rule catalog {:?}",
                catalog.name
            )));
        }
        validate_relative_path(&catalog.relative_path, "rule catalog relative_path")?;
        let mut urls = HashSet::new();
        let mut digests = HashSet::new();
        let mut documents = Vec::with_capacity(catalog.documents.len());
        for document in &catalog.documents {
            validate_relative_path(&document.relative_path, "rule document relative_path")?;
            if document.url.trim().is_empty()
                || document.sha256.len() != 64
                || !document
                    .sha256
                    .bytes()
                    .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
                || !urls.insert(document.url.as_str())
                || !digests.insert(document.sha256.as_str())
            {
                return Err(config_err(format!(
                    "invalid or duplicate rule document in catalog {:?}",
                    catalog.name
                )));
            }
            documents.push(RuleDocumentBinding {
                url: document.url.clone(),
                sha256: document.sha256.clone(),
                relative_path: document.relative_path.clone(),
            });
        }
        rule_catalogs.push(RuleCatalogBinding {
            name: catalog.name.clone(),
            root: catalog.root.clone(),
            format: catalog.format.clone(),
            relative_path: catalog.relative_path.clone(),
            documents,
        });
    }

    let mut sources = Vec::with_capacity(raw.data.sources.len());
    for source in &raw.data.sources {
        let kind = match source.kind.as_str() {
            "clickhouse" => SourceKind::ClickHouse,
            "parquet" => SourceKind::Parquet,
            "csv" => SourceKind::Csv,
            "tushare" => SourceKind::Tushare,
            other => {
                return Err(config_err(format!(
                    "unknown source kind {other:?} (closed vocabulary: clickhouse|parquet|csv|tushare)"
                )));
            }
        };
        let transport = match source.transport.as_str() {
            "Stream" => Capability::Stream,
            "BatchPull" => Capability::BatchPull,
            "FileScan" => Capability::FileScan,
            "ManualEntry" => Capability::ManualEntry,
            other => {
                return Err(config_err(format!(
                    "unknown transport {other:?} (frozen Capability vocabulary: Stream|BatchPull|FileScan|ManualEntry)"
                )));
            }
        };
        // kind ⇔ transport consistency: the kind selects the constructed
        // source, whose single capability is fixed; a mismatched transport
        // declaration would mislabel the source (fail-closed).
        let expected = match kind {
            SourceKind::ClickHouse => Capability::BatchPull,
            SourceKind::Parquet | SourceKind::Csv | SourceKind::Tushare => Capability::FileScan,
        };
        if transport != expected {
            return Err(config_err(format!(
                "source {:?}: kind {:?} implies transport {:?}, declared {:?}",
                source.name, kind, expected, transport
            )));
        }
        // Per-kind params key vocabulary (params only carry non-sensitive
        // connection information; an unknown key is a typo, fail-closed).
        let allowed: &[&str] = match kind {
            SourceKind::ClickHouse => &["host", "port", "database", "table"],
            // CR-201 §3.1: `layout = "panel_file"` declares the flat
            // single-file PIT quarterly panel artifact; `layout = "1d_panel"`
            // declares a flat single-file 1d panel parquet; `layout = "calendar_file"`
            // declares a standalone parquet trading calendar; `custom_fields` /
            // `allow_custom_fields` opt into user-declared Float64 columns.
            SourceKind::Parquet => &["root", "layout", "custom_fields", "allow_custom_fields"],
            SourceKind::Csv => &["root"],
            SourceKind::Tushare => &[
                "root",
                "product",
                "code_change_catalog",
                "security_code_history",
                "security_code_history_sha256",
                "security_code_history_second",
                "security_code_history_second_sha256",
            ],
        };
        for key in source.params.keys() {
            if !allowed.contains(&key.as_str()) {
                return Err(config_err(format!(
                    "source {:?}: unknown params key '{key}' for kind {:?} (allowed: {allowed:?})",
                    source.name, kind
                )));
            }
        }
        if let Some(layout) = source.params.get("layout")
            && !matches!(
                layout.as_str(),
                "panel_file" | "q1_asof" | "1d_panel" | "calendar_file"
            )
        {
            return Err(config_err(format!(
                "source {:?}: unsupported parquet layout {layout:?} (closed vocabulary: panel_file — one flat Q1 PIT panel parquet file; q1_asof — the derived daily as-of projection of that panel; 1d_panel — one flat 1d panel parquet file; calendar_file — standalone parquet trading calendar)",
                source.name
            )));
        }
        if let Some(flag) = source.params.get("allow_custom_fields")
            && !matches!(flag.as_str(), "true" | "false")
        {
            return Err(config_err(format!(
                "source {:?}: allow_custom_fields must be \"true\" or \"false\", got {flag:?}",
                source.name
            )));
        }
        if kind == SourceKind::Tushare {
            let tushare_product = match source.params.get("product").map(String::as_str) {
                None | Some("stock") => TushareProduct::Stock,
                Some("fund") => TushareProduct::Fund,
                Some("calendar") => TushareProduct::Calendar,
                Some("cb") => TushareProduct::Cb,
                Some("index") => TushareProduct::Index,
                Some("futures") => TushareProduct::Futures,
                Some("option") => TushareProduct::Option,
                Some("macro") => TushareProduct::Macro,
                Some(other) => {
                    return Err(config_err(format!(
                        "source {:?}: unsupported tushare product {other:?} (closed vocabulary: stock|fund|calendar|cb|index|futures|option|macro)",
                        source.name
                    )));
                }
            };
            if matches!(
                tushare_product,
                TushareProduct::Fund
                    | TushareProduct::Calendar
                    | TushareProduct::Cb
                    | TushareProduct::Index
                    | TushareProduct::Futures
                    | TushareProduct::Option
                    | TushareProduct::Macro
            ) && (source.params.contains_key("security_code_history")
                || source.params.contains_key("security_code_history_second")
                || source.params.contains_key("code_change_catalog"))
            {
                return Err(config_err(format!(
                    "source {:?}: security_code_history/code_change_catalog is unsupported for tushare product {:?}",
                    source.name, tushare_product
                )));
            }
            if let Some(catalog_spec) = source.params.get("code_change_catalog") {
                if catalog_spec.trim().is_empty() {
                    return Err(config_err(format!(
                        "source {:?}: code_change_catalog cannot be empty",
                        source.name
                    )));
                }
                if source.params.contains_key("security_code_history")
                    || source.params.contains_key("security_code_history_second")
                {
                    return Err(config_err(format!(
                        "source {:?}: code_change_catalog cannot be combined with legacy security_code_history",
                        source.name
                    )));
                }
            }
            if source.params.contains_key("security_code_history")
                != source.params.contains_key("security_code_history_sha256")
            {
                return Err(config_err(
                    "security_code_history and security_code_history_sha256 must be supplied together",
                ));
            }
            if source.params.contains_key("security_code_history_second")
                != source
                    .params
                    .contains_key("security_code_history_second_sha256")
                || (source.params.contains_key("security_code_history_second")
                    && !source.params.contains_key("security_code_history"))
            {
                return Err(config_err(
                    "second code-history parameters require each other and the original pair",
                ));
            }
            const TUSHARE_RENAME: [(&str, &str); 25] = [
                ("ts_code", "symbol"),
                ("trade_date", "trade_date"),
                ("open", "open"),
                ("high", "high"),
                ("low", "low"),
                ("close", "close"),
                ("pre_close", "prev_close"),
                ("vol", "volume"),
                ("amount", "amount"),
                ("adj_factor", "adj_factor"),
                ("pe", "pe"),
                ("pb", "pb"),
                ("pe_ttm", "pe_ttm"),
                ("ps", "ps"),
                ("ps_ttm", "ps_ttm"),
                ("volume_ratio", "volume_ratio"),
                ("turnover_rate", "turnover_rate"),
                ("turnover_rate_f", "turnover_rate_f"),
                ("dv_ratio", "dv_ratio"),
                ("dv_ttm", "dv_ttm"),
                ("total_share", "total_share"),
                ("float_share", "float_share"),
                ("free_share", "free_share"),
                ("total_mv", "total_mv"),
                ("circ_mv", "circ_mv"),
            ];
            for (physical, canonical) in &source.rename {
                if !TUSHARE_RENAME.contains(&(physical.as_str(), canonical.as_str())) {
                    return Err(config_err(format!(
                        "source {:?}: unsupported Tushare mapping {physical:?} -> {canonical:?}",
                        source.name
                    )));
                }
            }
        }
        if kind != SourceKind::Tushare && !source.derive.is_empty() {
            return Err(config_err(format!(
                "source {:?}: canonical derivations are not supported for kind {:?}",
                source.name, kind
            )));
        }
        let mut seen_derive = std::collections::HashSet::new();
        for field in &source.derive {
            if field != "vwap" {
                return Err(config_err(format!(
                    "source {:?}: unsupported canonical derivation {field:?}",
                    source.name
                )));
            }
            if !seen_derive.insert(field) {
                return Err(config_err(format!(
                    "source {:?}: duplicate canonical derivation {field:?}",
                    source.name
                )));
            }
            if field == "vwap"
                && (!matches!(source.rename.get("vol"), Some(target) if target == "volume")
                    || !matches!(source.rename.get("amount"), Some(target) if target == "amount"))
            {
                return Err(config_err(format!(
                    "source {:?}: derive=\"vwap\" requires vol -> volume and amount -> amount mappings",
                    source.name
                )));
            }
        }
        sources.push(SourceDecl {
            name: source.name.clone(),
            kind,
            transport,
            params: source.params.clone(),
            rename: source.rename.clone(),
            derive: source.derive.clone(),
        });
    }

    let parse_frequency = |text: &str| -> Result<Frequency, DataError> {
        frequency_from_catalog_label(text).ok_or_else(|| DataError::UnsupportedFrequency {
            reference: text.to_string(),
        })
    };
    let mut datasets = Vec::with_capacity(raw.data.datasets.len());
    for dataset in &raw.data.datasets {
        let family = if dataset.frequency == "tick" {
            if !dataset.partition_keys.is_empty() {
                return Err(config_err(format!(
                    "physical tick dataset {:?} must use the positional event layout and empty partition_keys",
                    dataset.name
                )));
            }
            DatasetFamily::Tick
        } else {
            DatasetFamily::Bar(parse_frequency(&dataset.frequency)?)
        };
        datasets.push(DatasetDecl {
            name: dataset.name.clone(),
            source: dataset.source.clone(),
            frequency: family.descriptor_frequency(),
            family,
            partition_keys: dataset.partition_keys.clone(),
        });
    }
    let mut composites = Vec::with_capacity(raw.data.composites.len());
    for composite in &raw.data.composites {
        composites.push(CompositeDecl {
            name: composite.name.clone(),
            frequency: parse_frequency(&composite.frequency)?,
            rule_version: composite.rule_version.clone(),
            fields: composite.fields.clone(),
        });
    }
    let market_inputs = raw
        .data
        .market_inputs
        .iter()
        .map(|binding| {
            Ok(MarketInputBinding {
                market: binding.market.clone(),
                frequency: parse_frequency(&binding.frequency)?,
                dataset: binding.dataset.clone(),
            })
        })
        .collect::<Result<Vec<_>, DataError>>()?;
    // routes keys: Frequency prefixes + "tick" (closed vocabulary).
    for key in raw.data.routes.keys() {
        if key != "tick" && frequency_from_catalog_label(key).is_none() {
            return Err(DataError::UnsupportedFrequency {
                reference: key.clone(),
            });
        }
    }

    Ok(StartupConfig {
        scope: raw.env.scope,
        calendar_source: raw.data.calendar_source,
        instruments: raw
            .instrument
            .as_ref()
            .map(|i| i.symbols.clone())
            .unwrap_or_default(),
        master_source: raw
            .instrument
            .as_ref()
            .and_then(|i| i.master_source.clone()),
        routes: raw.data.routes,
        market_inputs,
        sources,
        datasets,
        composites,
        rule_catalogs,
    })
}

const MAX_STARTUP_CONFIG_BYTES: usize = 4 * 1024 * 1024;

/// Load the startup config from an explicit path (no directory convention).
pub fn load_config(path: impl AsRef<Path>) -> Result<StartupConfig, DataError> {
    let text = crate::storage::fs_read::read_regular_nofollow_string(
        path.as_ref(),
        MAX_STARTUP_CONFIG_BYTES,
    )
    .map_err(|e| match e {
        DataError::ResourceLimit { .. } => e,
        other => config_err(format!(
            "config file {} unreadable: {other}",
            path.as_ref().display()
        )),
    })?;
    let mut config = parse_config(&text)?;
    let base = path.as_ref().parent().unwrap_or_else(|| Path::new("."));
    for catalog in &mut config.rule_catalogs {
        let root = Path::new(&catalog.root);
        if !root.is_absolute() {
            catalog.root = base.join(root).to_string_lossy().into_owned();
        }
    }
    for source in &mut config.sources {
        for key in ["security_code_history", "security_code_history_second"] {
            if let Some(manifest) = source.params.get_mut(key) {
                let path = Path::new(manifest);
                if !path.is_absolute() {
                    *manifest = std::path::absolute(base.join(path))
                        .map_err(|error| config_err(error.to_string()))?
                        .to_string_lossy()
                        .into_owned();
                }
            }
        }
        if let Some(catalog) = source.params.get_mut("code_change_catalog")
            && catalog != super::sources::tushare::code_change::BUILTIN_CN_ASHARE_V1
        {
            let path = Path::new(catalog);
            if !path.is_absolute() {
                *catalog = std::path::absolute(base.join(path))
                    .map_err(|error| config_err(error.to_string()))?
                    .to_string_lossy()
                    .into_owned();
            }
        }
    }
    Ok(config)
}

// ---------------------------------------------------------------------------
// assemble (the registration-verb sequence; no second channel)
// ---------------------------------------------------------------------------

/// The assembled data environment: registry + feed + the shared archive
/// Arc + the declarative leftovers (routes table, instrument supply scope,
/// master source reference, hive partition keys). The Pool holds its own
/// share of the same archive Arc as the Feed and is created through
/// `pool()` — `Pool::new` pre-marks every registered composite (acceptance
/// re-review T-3), so a declared composite never reaches the query face
/// unmarked.
pub struct AssembledDataEnv {
    pub scope: String,
    pub registry: DatasetRegistry,
    pub feed: Feed,
    pub archive: Arc<Archive>,
    pub bound_calendar: Option<Arc<BoundCalendar>>,
    pub routes: BTreeMap<String, String>,
    pub market_inputs: Vec<MarketInputBinding>,
    pub master_source: Option<String>,
    pub instruments: Vec<InstrumentSymbol>,
    /// cr-058 v6: symbol→id registry (declaration order = InstrumentId —
    /// id 1 = first `[[instrument.symbols]]` entry, matching the existing
    /// single-symbol stations' id-1 convention). Reports resolve numeric
    /// ids back to codes through this table.
    pub symbol_ids: BTreeMap<u64, String>,
    pub sources: Vec<(String, SourceId)>,
    /// Registered filesystem roots for exact Data-owned auxiliary readers,
    /// keyed by source name. Consumers still resolve dataset -> source first;
    /// there is no process-wide/default root selection.
    pub source_roots: BTreeMap<String, String>,
    /// Per-source canonical→physical column map retained from assembly (the
    /// same `assemble_schema_map` the source was registered with). CR-201's
    /// Q1 panel reader resolves `symbol -> ts_code` and every projected field
    /// through this map; nothing re-derives renames from raw config text.
    pub source_schema_maps: BTreeMap<String, SourceSchemaMap>,
    /// Per-source declared derived canonical fields (e.g. `derive = ["vwap"]`).
    pub source_derive: BTreeMap<String, Vec<String>>,
    /// Per-source declared storage layout (e.g. `layout = "panel_file"` / `"q1_asof"`).
    pub source_layouts: BTreeMap<String, Option<String>>,
    /// Registered Tushare source roots retained for Data-owned auxiliary
    /// products such as daily tradability state. Consumers never read these
    /// paths directly; they call Data verbs on the assembled environment.
    pub tushare_roots: BTreeMap<String, String>,
    /// Product family (`Stock` | `Fund`) declared for each registered Tushare source.
    pub tushare_products: BTreeMap<String, TushareProduct>,
    security_code_histories: BTreeMap<
        String,
        Arc<crate::storage::sources::tushare::security_code_history::SecurityCodeHistory>,
    >,
    code_change_catalogs: BTreeMap<String, Arc<super::sources::tushare::CodeChangeCatalog>>,
    pub datasets: Vec<(String, DatasetHandle)>,
    /// Dataset registry key -> its declared physical source key. Auxiliary
    /// Data owners use this exact binding instead of selecting a process-wide
    /// default source in multi-source environments.
    pub dataset_sources: BTreeMap<String, String>,
    pub composites: Vec<(String, DatasetHandle)>,
    /// Dataset name → hive partition keys (§D batch-4 consumption).
    pub partition_keys: BTreeMap<String, Vec<String>>,
    pub rule_catalogs: BTreeMap<String, RuleCatalogBinding>,
}

pub fn configured_tushare_dataset_root<'a>(
    dataset_sources: &'a BTreeMap<String, String>,
    tushare_roots: &'a BTreeMap<String, String>,
    dataset_name: &str,
) -> Option<&'a str> {
    let source_name = dataset_sources.get(dataset_name)?;
    tushare_roots.get(source_name).map(String::as_str)
}

pub(crate) struct InMemoryDataEnvInit {
    pub(crate) scope: String,
    pub(crate) registry: DatasetRegistry,
    pub(crate) feed: Feed,
    pub(crate) archive: Arc<Archive>,
    pub(crate) bound_calendar: Option<Arc<BoundCalendar>>,
    pub(crate) routes: BTreeMap<String, String>,
    pub(crate) market_inputs: Vec<MarketInputBinding>,
    pub(crate) instruments: Vec<InstrumentSymbol>,
    pub(crate) symbol_ids: BTreeMap<u64, String>,
    pub(crate) sources: Vec<(String, SourceId)>,
    pub(crate) source_schema_maps: BTreeMap<String, SourceSchemaMap>,
    pub(crate) source_derive: BTreeMap<String, Vec<String>>,
    pub(crate) source_layouts: BTreeMap<String, Option<String>>,
    pub(crate) datasets: Vec<(String, DatasetHandle)>,
    pub(crate) dataset_sources: BTreeMap<String, String>,
}

impl AssembledDataEnv {
    /// Construct an `AssembledDataEnv` backed directly by an in-memory `DataSource`
    /// (zero temporary Parquet / TOML files).
    pub(crate) fn new_in_memory(init: InMemoryDataEnvInit) -> Self {
        Self {
            scope: init.scope,
            registry: init.registry,
            feed: init.feed,
            archive: init.archive,
            bound_calendar: init.bound_calendar,
            routes: init.routes,
            market_inputs: init.market_inputs,
            master_source: None,
            instruments: init.instruments,
            symbol_ids: init.symbol_ids,
            sources: init.sources,
            source_roots: BTreeMap::new(),
            source_schema_maps: init.source_schema_maps,
            source_derive: init.source_derive,
            source_layouts: init.source_layouts,
            tushare_roots: BTreeMap::new(),
            tushare_products: BTreeMap::new(),
            security_code_histories: BTreeMap::new(),
            code_change_catalogs: BTreeMap::new(),
            datasets: init.datasets,
            dataset_sources: init.dataset_sources,
            composites: Vec::new(),
            partition_keys: BTreeMap::new(),
            rule_catalogs: BTreeMap::new(),
        }
    }

    /// Keep legacy unit harnesses independent of the private authenticated map.
    /// This test-only constructor cannot remove an assembled source restriction.
    #[cfg(any(test, feature = "test-support"))]
    pub fn legacy_test_parts(registry: DatasetRegistry, feed: Feed, archive: Arc<Archive>) -> Self {
        assert!(registry.research_only_sources().is_empty());
        Self {
            scope: String::new(),
            registry,
            feed,
            archive,
            bound_calendar: None,
            routes: BTreeMap::new(),
            market_inputs: Vec::new(),
            master_source: None,
            instruments: Vec::new(),
            symbol_ids: BTreeMap::new(),
            sources: Vec::new(),
            source_roots: BTreeMap::new(),
            source_schema_maps: BTreeMap::new(),
            source_derive: BTreeMap::new(),
            source_layouts: BTreeMap::new(),
            tushare_roots: BTreeMap::new(),
            tushare_products: BTreeMap::new(),
            security_code_histories: BTreeMap::new(),
            code_change_catalogs: BTreeMap::new(),
            datasets: Vec::new(),
            dataset_sources: BTreeMap::new(),
            composites: Vec::new(),
            partition_keys: BTreeMap::new(),
            rule_catalogs: BTreeMap::new(),
        }
    }

    /// True if any registered data source retains an intact string column
    /// addressable by `col_name` (canonical or physical) for exact string lookup (AF-130).
    pub fn has_string_column(&self, col_name: &str) -> bool {
        self.sources
            .iter()
            .any(|(_, sid)| self.feed.has_string_column(*sid, col_name))
    }

    /// Sorted, deduplicated list of string column names retained by registered sources (AF-130).
    pub fn string_column_names(&self) -> Vec<String> {
        let mut names = std::collections::BTreeSet::new();
        for (_, sid) in &self.sources {
            for col in self.feed.string_column_names(*sid) {
                names.insert(col);
            }
        }
        names.into_iter().collect()
    }

    /// Look up exact original string values for `(date, symbol)` pairs in row-major order
    /// (`dates.len() * codes.len()`), returning `None` for missing/null cells (AF-130).
    ///
    /// Respects any physical cutoff already applied to the backing source table.
    pub fn string_column_panel(
        &self,
        col_name: &str,
        dates: &[chrono::NaiveDate],
        codes: &[String],
    ) -> Result<Vec<Option<String>>, DataError> {
        for (_, sid) in &self.sources {
            if self.feed.has_string_column(*sid, col_name) {
                return self.feed.string_column_panel(*sid, col_name, dates, codes);
            }
        }
        if let Some((_, sid)) = self.sources.first() {
            return self.feed.string_column_panel(*sid, col_name, dates, codes);
        }
        Err(DataError::UnknownReference {
            kind: ReferenceKind::Field,
            key: format!("{col_name} (no registered data source)"),
        })
    }

    pub fn tushare_dataset_product(&self, dataset_name: &str) -> Option<TushareProduct> {
        let source_name = self.dataset_sources.get(dataset_name)?;
        self.tushare_products.get(source_name).copied()
    }

    pub fn security_code_history(
        &self,
        source: &str,
    ) -> Option<&Arc<crate::storage::sources::tushare::security_code_history::SecurityCodeHistory>>
    {
        self.security_code_histories.get(source)
    }

    pub fn code_change_catalog(
        &self,
        source: &str,
    ) -> Option<&Arc<super::sources::tushare::CodeChangeCatalog>> {
        self.code_change_catalogs.get(source)
    }

    pub fn code_history_snapshot(
        &self,
        source: &str,
        inclusive_as_of: Option<alfars_core::time::Timestamp>,
    ) -> Result<
        Option<
            crate::storage::sources::tushare::security_code_history::SecurityCodeHistorySnapshot,
        >,
        DataError,
    > {
        self.security_code_history(source)
            .map(|owner| {
                let as_of = inclusive_as_of.ok_or_else(|| {
                    config_err("code history requires an explicit inclusive research cutoff")
                })?;
                owner.validate_sources()?;
                owner.at_cutoff(as_of)
            })
            .transpose()
    }

    pub fn code_history_acquisition_bytes(&self, source: &str) -> u64 {
        self.security_code_history(source)
            .map_or(0, |owner| owner.acquisition_bytes() as u64)
    }

    /// Reserve before rechecking evidence or creating query snapshots. The
    /// decoder allowance covers wire reopening; clones are charged separately.
    pub fn code_history_budget(
        &self,
        source: &str,
        simultaneous_snapshots: usize,
        cap: u64,
    ) -> Result<u64, DataError> {
        use crate::storage::sources::tushare::security_code_history::{
            SNAPSHOT_DECODE_BYTES, SNAPSHOT_OWNER_MAX_BYTES,
        };
        if self.security_code_history(source).is_none() {
            return Ok(0);
        }
        let bytes = simultaneous_snapshots
            .checked_mul(SNAPSHOT_OWNER_MAX_BYTES)
            .and_then(|n| n.checked_add(SNAPSHOT_DECODE_BYTES))
            .and_then(|n| (n as u64).checked_add(self.code_history_acquisition_bytes(source)))
            .ok_or_else(|| config_err("code history allocation overflow"))?;
        if bytes > cap {
            return Err(DataError::ResourceLimit {
                detail: format!("code history owners/recheck require {bytes} bytes; grant {cap}"),
            });
        }
        Ok(bytes)
    }

    pub fn require_ordinary_source(&self, source: &str) -> Result<(), DataError> {
        if self.security_code_history(source).is_some() {
            return Err(config_err(
                "security code history is supported only by bounded daily research; this source path is unsupported",
            ));
        }
        Ok(())
    }

    pub fn require_ordinary_dataset(&self, dataset: &str) -> Result<(), DataError> {
        let handle = self.registry.resolve(dataset)?;
        if let Some(descriptor) = self.registry.find(&handle) {
            if let Some((name, _)) = self.sources.iter().find(|(_, id)| *id == descriptor.source) {
                self.require_ordinary_source(name)?;
            }
        } else if let Some(composite) = self.registry.composite(&handle) {
            for field in &composite.decl.fields {
                let descriptor = self
                    .registry
                    .find(&field.from)
                    .ok_or_else(|| config_err("composite physical source is absent"))?;
                if let Some((name, _)) =
                    self.sources.iter().find(|(_, id)| *id == descriptor.source)
                {
                    self.require_ordinary_source(name)?;
                }
            }
        }
        Ok(())
    }

    /// Create the Pool off the same archive Arc as the Feed (the Pool holds
    /// its own `Arc` share, cr-057beta §B — no borrow, so the env and the
    /// Pool can live in one owner). `Pool::new` pre-marks every composite
    /// the registry holds (T-3: registration alone suffices — no
    /// `mark_composite` pairing required), so a declared-but-never-stitched
    /// composite query is `Unmaterialized`, never an empty physical slice.
    pub fn pool(&self, master: &Master) -> Pool {
        Pool::new(self.archive.clone(), master, &self.registry)
            .with_panel_authority(self.bound_calendar.clone(), self.symbol_ids.clone())
    }

    pub fn bound_calendar(&self) -> Result<Arc<BoundCalendar>, DataError> {
        self.bound_calendar
            .clone()
            .ok_or_else(|| DataError::Internal {
                reason: "Panel workflow requires [data].calendar_source".to_string(),
            })
    }

    /// cr-064: the declared supply in declaration order (the panel axis for
    /// the FactorRun sugar injection).
    pub fn symbols_ordered(&self) -> Vec<String> {
        self.instruments.iter().map(|d| d.symbol.clone()).collect()
    }

    pub fn market_input(
        &self,
        market: &str,
        frequency: Frequency,
    ) -> Result<&MarketInputBinding, DataError> {
        let mut matches = self
            .market_inputs
            .iter()
            .filter(|binding| binding.market == market && binding.frequency == frequency);
        let found = matches.next().ok_or_else(|| DataError::UnknownReference {
            kind: ReferenceKind::Dataset,
            key: format!("market input ({market}, {frequency:?})"),
        })?;
        if matches.next().is_some() {
            return Err(config_err(format!(
                "multiple market inputs for ({market}, {frequency:?})"
            )));
        }
        Ok(found)
    }
}

/// CR-201 §3.1: the Q1 dataset's declared caliber. These are descriptor
/// qualifiers only (they carry no numeric channel); the Q1 panel batch
/// enforces the same vocabulary mechanically on every derivation.
fn q1_caliber() -> CaliberDecl {
    CaliberDecl {
        entries: [
            ("statement_scope", "consolidated"),
            ("accounting_standard", "CAS"),
            ("company_type", "1"),
            ("derivation_policy", "ytd_to_q_ttm_v1"),
            ("restatement_policy", "latest_visible_v1"),
            ("visibility_policy", "visible_row_only_v1"),
            ("unit_policy", "source_cny_once_converted"),
        ]
        .into_iter()
        .map(|(key, value)| (key.to_string(), value.to_string()))
        .collect(),
    }
}

/// Fixture-shaped contract with the given catalog-derived fields (mirrors
/// the data-test `d1_contract` shape; ExchangeLocal zone + "CN" market is
/// the only combination the timezone metadata channel admits).
pub fn default_contract(fields: Vec<FieldSpec>) -> DataContract {
    DataContract {
        fields,
        timestamp: TimestampSemantics {
            zone: ZoneBasis::ExchangeLocal,
            bar_endpoint: BarEndpoint::Close,
            precision: Precision::Micro,
        },
        missing: MissingDecl {
            three_state: true,
            max_consecutive_missing: 3,
            min_coverage: 0.9,
        },
        cross_rules: vec![],
        bar_composition: BarCompositionRule {
            default_components: vec![TradePhase::Continuous],
            allow_auction: false,
            allow_after_hours: false,
            block_isolated: true,
        },
        frequency_source: FrequencySource::Direct,
        coverage: CoverageDecl {
            start: None,
            end: None,
            gaps: vec![],
        },
        rounding: RoundingRule {
            method: RoundMethod::HalfUp,
            digits: 2,
        },
        supply: SupplyStatus::Active,
        price_basis: PriceBasisDecl {
            day_price: DayPriceKind::Close,
            limit_benchmark: LimitBenchmark::PrevClose,
        },
    }
}

/// Catalog derivation: (frequency label, field) → FieldSpec; a miss is a
/// registration-time Err (the catalog is the only derivation source).
fn derive_spec(
    catalog: &CanonicalFieldCatalog,
    label: &str,
    field: &str,
) -> Result<FieldSpec, DataError> {
    catalog
        .lookup(label, field)
        .cloned()
        .ok_or_else(|| DataError::UnknownReference {
            kind: ReferenceKind::Field,
            key: format!("{label}:{field} (canonical catalog miss)"),
        })
}

/// The physical tick face always owns the complete canonical event contract.
/// Field triples still come exclusively from `CanonicalFieldCatalog`; this
/// roster mirrors the real tick/snapshot schema already seeded there and in
/// `data::testkit::tick_contract`.
fn derive_tick_dataset_contract(
    catalog: &CanonicalFieldCatalog,
) -> Result<DataContract, DataError> {
    const BASE_FIELDS: [&str; 13] = [
        "time_ms",
        "price",
        "volume",
        "trade_id",
        "trade_code",
        "trade_date",
        "symbol",
        "amount",
        "high",
        "low",
        "open",
        "prev_close",
        "event_kind",
    ];
    let mut fields = Vec::with_capacity(BASE_FIELDS.len() + 4 * 10);
    for field in BASE_FIELDS {
        fields.push(derive_spec(catalog, "tick", field)?);
    }
    for level in 1..=10 {
        for side in ["bid", "ask"] {
            fields.push(derive_spec(
                catalog,
                "tick",
                &format!("{side}_prices_{level}"),
            )?);
            fields.push(derive_spec(
                catalog,
                "tick",
                &format!("{side}_vols_{level}"),
            )?);
        }
    }
    Ok(default_contract(fields))
}

/// Dataset contract = dimension columns (`symbol`, `trade_date`) + the
/// source's rename canonical targets + every field the dataset is
/// authoritative for. All specs derive from the canonical catalog.
pub fn derive_dataset_contract<'a>(
    catalog: &CanonicalFieldCatalog,
    label: &str,
    rename_targets: impl Iterator<Item = &'a str>,
    derived: impl Iterator<Item = &'a str>,
    authoritative: impl Iterator<Item = &'a str>,
) -> Result<DataContract, DataError> {
    let mut fields = vec![
        derive_spec(catalog, label, "symbol")?,
        derive_spec(catalog, label, "trade_date")?,
    ];
    let mut rest: std::collections::BTreeSet<&str> =
        rename_targets.chain(derived).chain(authoritative).collect();
    rest.remove("symbol");
    rest.remove("trade_date");
    for field in rest {
        fields.push(derive_spec(catalog, label, field)?);
    }
    Ok(default_contract(fields))
}

/// CR-201 §3.1/§3.4/§3.7: Q1 contract = the report-period axis (`symbol`,
/// `end_date`) + the source's canonical rename targets + any authoritative
/// fields. The Q1 row axis is a report-period label, never a decision key;
/// the visibility gate travels as the ordinary `visible_date` field, never
/// as a date/partition key.
fn derive_q1_dataset_contract<'a>(
    catalog: &CanonicalFieldCatalog,
    rename_targets: impl Iterator<Item = &'a str>,
    derived: impl Iterator<Item = &'a str>,
    authoritative: impl Iterator<Item = &'a str>,
) -> Result<DataContract, DataError> {
    let mut fields = vec![
        derive_spec(catalog, "1q", "symbol")?,
        derive_spec(catalog, "1q", "end_date")?,
    ];
    let mut rest: std::collections::BTreeSet<&str> =
        rename_targets.chain(derived).chain(authoritative).collect();
    rest.remove("symbol");
    rest.remove("end_date");
    for field in rest {
        fields.push(derive_spec(catalog, "1q", field)?);
    }
    Ok(default_contract(fields))
}

/// CR-201 Q1 as-of (lead ruling 2026-11-15): the derived D1 dataset contract
/// is exactly the source rename targets ending in `_asof`. The stem must be a
/// registered `1q` field (dtype/unit are copied by the catalog seed in
/// `canonical.rs`), so an as-of field can never outrun the Q1 field registry.
/// The Q1 audit columns (`end_date`, `announced_on`, `visible_date`,
/// `report_type`, `comp_type`) stay reader inputs and are deliberately absent
/// from this contract: the derived panel's axis is trading days × instruments,
/// not report periods.
fn derive_q1_asof_dataset_contract<'a>(
    catalog: &CanonicalFieldCatalog,
    rename_targets: impl Iterator<Item = &'a str>,
) -> Result<DataContract, DataError> {
    let mut fields = Vec::new();
    for target in rename_targets {
        let Some(stem) = target.strip_suffix("_asof") else {
            continue;
        };
        if stem.is_empty() {
            return Err(config_err(
                "q1_asof rename target must be <1q field>_asof, got bare \"_asof\"",
            ));
        }
        let source = catalog
            .lookup("1q", stem)
            .ok_or_else(|| DataError::UnknownReference {
                kind: ReferenceKind::Field,
                key: format!("1q:{stem} (q1_asof source field is not a registered 1q field)"),
            })?;
        let derived = derive_spec(catalog, "1d", target)?;
        if derived.dtype != source.dtype
            || derived.unit != source.unit
            || derived.range != source.range
        {
            return Err(config_err(format!(
                "q1_asof field {target:?} FieldSpec differs from its 1q source {stem:?}"
            )));
        }
        fields.push(derived);
    }
    if fields.is_empty() {
        return Err(config_err(
            "q1_asof dataset requires at least one <1q field>_asof rename target",
        ));
    }
    fields.sort_by(|left, right| left.name.as_str().cmp(right.name.as_str()));
    if !fields
        .windows(2)
        .all(|pair| pair[0].name.as_str() != pair[1].name.as_str())
    {
        return Err(config_err(
            "q1_asof source maps one as-of canonical field to two physical columns",
        ));
    }
    Ok(default_contract(fields))
}

/// Assemble one source's `SourceSchemaMap` (the rename increment's home):
/// for every contract field of every dataset bound to this source, the
/// entry is the rename physical column when one maps to the field, else
/// same-name in-contract passthrough (the :157 "uncovered = hard error"
/// discipline stays: passthrough is contract-internal, never an escape
/// from exhaustive mapping).
pub fn assemble_schema_map(source: &SourceDecl, contracts: &[&DataContract]) -> SourceSchemaMap {
    let mut entries: Vec<SchemaMapEntry> = Vec::new();
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    for contract in contracts {
        for spec in &contract.fields {
            if source
                .derive
                .iter()
                .any(|derived| derived == spec.name.as_str())
            {
                continue;
            }
            let physical = source
                .rename
                .iter()
                .find(|(_, canonical)| canonical.as_str() == spec.name.as_str())
                .map(|(physical, _)| physical.clone())
                .unwrap_or_else(|| spec.name.as_str().to_string());
            if seen.insert(physical.clone()) {
                entries.push(SchemaMapEntry {
                    source_column: physical,
                    field: spec.name.clone(),
                    dtype: spec.dtype.clone(),
                    unit_from: None,
                    tz_from: None,
                });
            }
        }
    }
    SourceSchemaMap { entries }
}

/// CR-201 Q1 as-of (lead ruling 2026-11-15): the flat Q1 panel reader needs
/// the canonical audit columns in addition to the derived output fields. The
/// derived dataset contract intentionally carries only the `_asof` outputs, so
/// its schema map is the ordinary rename projection plus the five Q1 audit
/// mappings (`symbol` included). Missing audit mapping is a registration-time
/// Err; the reader never guesses a physical column name.
fn assemble_q1_asof_schema_map(
    source: &SourceDecl,
    catalog: &CanonicalFieldCatalog,
    contracts: &[&DataContract],
) -> Result<SourceSchemaMap, DataError> {
    let mut map = assemble_schema_map(source, contracts);
    let mut seen: std::collections::HashSet<String> = map
        .entries
        .iter()
        .map(|entry| entry.source_column.clone())
        .collect();
    for audit in [
        "symbol",
        "end_date",
        "announced_on",
        "visible_date",
        "report_type",
        "comp_type",
    ] {
        let physical = source
            .rename
            .iter()
            .find(|(_, canonical)| canonical.as_str() == audit)
            .map(|(physical, _)| physical.clone())
            .ok_or_else(|| {
                config_err(format!(
                    "q1_asof source {:?}: missing audit mapping for canonical column {audit:?}",
                    source.name
                ))
            })?;
        let spec = catalog
            .lookup("1q", audit)
            .ok_or_else(|| DataError::UnknownReference {
                kind: ReferenceKind::Field,
                key: format!("1q:{audit}"),
            })?;
        if seen.insert(physical.clone()) {
            map.entries.push(SchemaMapEntry {
                source_column: physical,
                field: FieldName::new(audit),
                dtype: spec.dtype.clone(),
                unit_from: None,
                tz_from: None,
            });
        }
    }
    Ok(map)
}

/// Assemble the config into the data environment through the registration
/// verbs, in spec order: `register_source` (rename-assembled schema map) →
/// `register` → `register_composite`. `Feed::new` snapshots the registry,
/// so datasets/composites are registered BEFORE the feed exists; source ids
/// are predicted in declaration order (a fresh `Feed` assigns
/// `SourceId(1..)` sequentially) and verified after each `register_source`
/// — a mismatch is an Internal error, never a silent re-keying. The
/// ClickHouse source is constructed but NOT connected (the client is a
/// transport configuration; first network contact happens at `sync`).
pub fn assemble(config: &StartupConfig) -> Result<AssembledDataEnv, DataError> {
    let mut security_code_histories = BTreeMap::new();
    let mut code_change_catalogs = BTreeMap::new();
    for source in &config.sources {
        if let Some(catalog_spec) = source.params.get("code_change_catalog") {
            if source.kind != SourceKind::Tushare {
                return Err(config_err(
                    "code_change_catalog is valid only for Tushare sources",
                ));
            }
            if source.params.get("product").map(String::as_str) == Some("fund") {
                return Err(config_err(format!(
                    "source {:?}: code_change_catalog is unsupported for tushare product \"fund\"",
                    source.name
                )));
            }
            if source.params.contains_key("security_code_history")
                || source.params.contains_key("security_code_history_second")
            {
                return Err(config_err(format!(
                    "source {:?}: code_change_catalog cannot be combined with legacy security_code_history",
                    source.name
                )));
            }
            let catalog = super::sources::tushare::CodeChangeCatalog::load(catalog_spec)?;
            if code_change_catalogs
                .insert(source.name.clone(), catalog)
                .is_some()
            {
                return Err(config_err("duplicate code-change catalog source name"));
            }
        }
        let second = match (
            source.params.get("security_code_history_second"),
            source.params.get("security_code_history_second_sha256"),
        ) {
            (None, None) => None,
            (Some(path), Some(digest))
                if source.kind == SourceKind::Tushare
                    && source.params.contains_key("security_code_history")
                    && source.params.contains_key("security_code_history_sha256") =>
            {
                Some((Path::new(path), digest.as_str()))
            }
            _ => {
                return Err(config_err(
                    "second code-history parameters require the original Tushare pair",
                ));
            }
        };
        match (
            source.params.get("security_code_history"),
            source.params.get("security_code_history_sha256"),
        ) {
            (None, None) => {}
            (Some(path), Some(digest)) if source.kind == SourceKind::Tushare => {
                let owner =
                    crate::storage::sources::tushare::security_code_history::load_security_code_history(
                        Path::new(path),
                        digest,
                        &source.name,
                        second,
                        crate::storage::sources::tushare::security_code_history::ACQUISITION_MAX_BYTES,
                    )?;
                if security_code_histories
                    .insert(source.name.clone(), owner)
                    .is_some()
                {
                    return Err(config_err("duplicate code-history source name"));
                }
            }
            _ => {
                return Err(config_err(
                    "paired security-code-history parameters are valid only for Tushare",
                ));
            }
        }
    }
    for catalog in &config.rule_catalogs {
        let metadata = std::fs::symlink_metadata(&catalog.root).map_err(|error| {
            config_err(format!(
                "rule catalog root {} is unavailable: {error}",
                catalog.root
            ))
        })?;
        if !metadata.is_dir() || metadata.file_type().is_symlink() {
            return Err(config_err(format!(
                "rule catalog root {} must be a no-follow directory",
                catalog.root
            )));
        }
    }
    let mut registry = DatasetRegistry::new();
    // Opt-in user-declared custom Float64 fields on parquet sources:
    // either explicit `params.custom_fields = "col1,col2"` or
    // `params.allow_custom_fields = "true"` (registers any rename target
    // not already in the canonical catalog as Ratio/"1").
    for source in &config.sources {
        if source.kind != SourceKind::Parquet {
            continue;
        }
        let freq_labels: Vec<&str> = {
            let mut labels: Vec<&str> = config
                .datasets
                .iter()
                .filter(|d| d.source == source.name)
                .map(|d| d.family.catalog_label())
                .collect();
            if labels.is_empty() {
                labels.push("1d");
            }
            labels.sort_unstable();
            labels.dedup();
            labels
        };
        if let Some(custom_list) = source.params.get("custom_fields") {
            for raw_field in custom_list.split(',') {
                let field = raw_field.trim();
                if field.is_empty() {
                    continue;
                }
                for label in &freq_labels {
                    registry.register_custom_field(
                        label,
                        field,
                        FieldSpec {
                            name: FieldName::new(field),
                            dtype: FieldDType::Ratio,
                            unit: "1".to_string(),
                            range: None,
                        },
                    );
                }
            }
        }
        if source.params.get("allow_custom_fields").map(String::as_str) == Some("true") {
            for target in source.rename.values() {
                for label in &freq_labels {
                    registry.register_custom_field(
                        label,
                        target,
                        FieldSpec {
                            name: FieldName::new(target),
                            dtype: FieldDType::Ratio,
                            unit: "1".to_string(),
                            range: None,
                        },
                    );
                }
            }
        }
    }
    let catalog = registry.catalog().clone();

    let mut instrument_symbols = HashSet::new();
    for instrument in &config.instruments {
        if !instrument_symbols.insert(instrument.symbol.as_str()) {
            return Err(config_err(format!(
                "duplicate instrument symbol {:?}",
                instrument.symbol
            )));
        }
    }

    // Source name uniqueness + predicted ids + reference validation.
    let mut source_ids: HashMap<&str, SourceId> = HashMap::new();
    for (i, source) in config.sources.iter().enumerate() {
        let id = SourceId((i + 1) as u64);
        if source_ids.insert(source.name.as_str(), id).is_some() {
            return Err(config_err(format!(
                "duplicate source name {:?}",
                source.name
            )));
        }
    }
    if let Some(calendar_source) = &config.calendar_source {
        let source = config
            .sources
            .iter()
            .find(|source| &source.name == calendar_source)
            .ok_or_else(|| DataError::UnknownReference {
                kind: ReferenceKind::Calendar,
                key: format!("calendar_source {calendar_source:?}"),
            })?;
        if !matches!(source.kind, SourceKind::Tushare | SourceKind::Parquet) {
            return Err(DataError::UnsupportedCapability {
                source: source_ids[source.name.as_str()],
                capability: Capability::FileScan,
            });
        }
    }
    for dataset in &config.datasets {
        if !source_ids.contains_key(dataset.source.as_str()) {
            return Err(DataError::UnknownReference {
                kind: ReferenceKind::Instrument,
                key: format!("dataset {:?} source {:?}", dataset.name, dataset.source),
            });
        }
    }
    // CR-201 §3.1/§3.7: the Q1 descriptor is opt-in and the flat
    // single-file PIT panel layout is its only admitted source in this
    // batch. A 1q dataset on a daily hive/tick/CH/CSV source would attach a
    // daily ingestion path to a report-period family, and a panel_file
    // source under any other frequency would mislabel report periods, so
    // both directions fail closed instead of being silently reinterpreted.
    for dataset in &config.datasets {
        let source = config
            .sources
            .iter()
            .find(|source| source.name == dataset.source)
            .ok_or_else(|| DataError::UnknownReference {
                kind: ReferenceKind::Instrument,
                key: format!("dataset {:?} source {:?}", dataset.name, dataset.source),
            })?;
        let layout = source.params.get("layout").map(String::as_str);
        let panel_file = layout == Some("panel_file");
        let q1_asof = layout == Some("q1_asof");
        let panel_1d = layout == Some("1d_panel");
        let calendar_file = layout == Some("calendar_file");
        if calendar_file {
            return Err(config_err(format!(
                "source {:?} declares layout = \"calendar_file\" and cannot bind dataset {:?} (calendar_file is calendar-only)",
                source.name, dataset.name
            )));
        }
        match dataset.family {
            DatasetFamily::Bar(Frequency::Q1) => {
                // CR-201 §3.1: panel_file is a *parquet source* layout, not
                // just a params value. A programmatically assembled
                // `StartupConfig` can pair `layout = "panel_file"` with a
                // ClickHouse/CSV source (`parse_config` already rejects the
                // key for those kinds, but `assemble` is the vetting
                // boundary); such a source must never be reinterpreted as
                // the flat file panel.
                if source.kind != SourceKind::Parquet {
                    return Err(config_err(format!(
                        "Q1 dataset {:?} requires a parquet source with params.layout = \"panel_file\" (the prebuilt PIT quarterly panel); source {:?} is kind {:?}",
                        dataset.name, source.name, source.kind
                    )));
                }
                if !panel_file {
                    return Err(config_err(format!(
                        "Q1 dataset {:?} requires a parquet source with params.layout = \"panel_file\" (the prebuilt PIT quarterly panel); source {:?} does not declare it",
                        dataset.name, source.name
                    )));
                }
                if !dataset.partition_keys.is_empty() {
                    return Err(config_err(format!(
                        "Q1 dataset {:?}: the flat panel file layout does not admit partition_keys (got {:?})",
                        dataset.name, dataset.partition_keys
                    )));
                }
            }
            _ if panel_file => {
                return Err(config_err(format!(
                    "source {:?} declares layout = \"panel_file\" but dataset {:?} is not 1q (the flat panel file layout is Q1-only; use layout = \"1d_panel\" for flat 1d panel parquet files)",
                    source.name, dataset.name
                )));
            }
            _ => {}
        }
        if panel_1d {
            if source.kind != SourceKind::Parquet || source.transport != Capability::FileScan {
                return Err(config_err(format!(
                    "1d_panel source {:?} must be a FileScan parquet source",
                    source.name
                )));
            }
            if dataset.family != DatasetFamily::Bar(Frequency::D1) {
                return Err(config_err(format!(
                    "source {:?} declares layout = \"1d_panel\" but dataset {:?} is {:?}; the flat 1d panel layout is 1d-only",
                    source.name, dataset.name, dataset.frequency
                )));
            }
            if !dataset.partition_keys.is_empty() {
                return Err(config_err(format!(
                    "1d_panel dataset {:?}: flat 1d panel file layout does not admit partition_keys (got {:?})",
                    dataset.name, dataset.partition_keys
                )));
            }
        }
        if q1_asof {
            // Lead ruling 2026-11-15: the derived as-of projection is a
            // daily (1d) panel over the same flat Q1 panel file. The source
            // is the Q1 reader's file, not a daily hive/Pool ingestion path;
            // any other family would silently reinterpret report rows as
            // daily observations.
            if source.kind != SourceKind::Parquet || source.transport != Capability::FileScan {
                return Err(config_err(format!(
                    "q1_asof source {:?} must be a FileScan parquet source pointing at the flat Q1 panel file",
                    source.name
                )));
            }
            if dataset.family != DatasetFamily::Bar(Frequency::D1) {
                return Err(config_err(format!(
                    "source {:?} declares layout = \"q1_asof\" but dataset {:?} is {:?}; the derived as-of projection is 1d-only",
                    source.name, dataset.name, dataset.frequency
                )));
            }
            if !dataset.partition_keys.is_empty() {
                return Err(config_err(format!(
                    "q1_asof dataset {:?}: the flat panel file layout does not admit partition_keys (got {:?})",
                    dataset.name, dataset.partition_keys
                )));
            }
            if !source.derive.is_empty() {
                return Err(config_err(format!(
                    "q1_asof source {:?}: canonical source derivations are not admitted on the flat Q1 panel file",
                    source.name
                )));
            }
        }
    }
    // Lead ruling 2026-11-15: one q1_asof source describes exactly one
    // derived D1 dataset; a second dataset on the same source would make the
    // dispatch (and the derived version lineage) ambiguous.
    for source in &config.sources {
        if source.params.get("layout").map(String::as_str) != Some("q1_asof") {
            continue;
        }
        let bound = config
            .datasets
            .iter()
            .filter(|dataset| dataset.source == source.name)
            .count();
        if bound != 1 {
            return Err(config_err(format!(
                "q1_asof source {:?} must bind exactly one derived D1 dataset (found {bound})",
                source.name
            )));
        }
    }
    if let Some(master) = &config.master_source
        && !source_ids.contains_key(master.as_str())
    {
        return Err(DataError::UnknownReference {
            kind: ReferenceKind::Instrument,
            key: format!("instrument.master_source {master:?}"),
        });
    }

    // Authoritative field sets per member dataset (from every composite).
    let mut authoritative: HashMap<&str, std::collections::BTreeSet<&str>> = HashMap::new();
    for composite in &config.composites {
        for (field, member) in &composite.fields {
            authoritative
                .entry(member.as_str())
                .or_default()
                .insert(field.as_str());
        }
    }

    // Asset class for descriptors: the unanimous instrument class, else
    // Equity (stock-first scope; per-dataset class keys are a future domain
    // extension). No downstream check consumes it this batch.
    let asset_class = {
        let mut classes = config.instruments.iter().map(|s| s.asset_class.clone());
        let first = classes.next().unwrap_or(AssetClass::Equity);
        if classes.all(|c| c == first) {
            first
        } else {
            AssetClass::Equity
        }
    };

    // Verb 2 (register): physical datasets. Contracts derive from the
    // canonical catalog; the optional `symbol` binding (cr-057beta §A-bis,
    // validated above against `[[instrument.symbols]]`) wires into the
    // descriptor — undeclared = None = full-market dataset (the row-face
    // verbs reject those; the date-keyed Pool row model carries no
    // instrument axis).
    let mut dataset_handles: HashMap<String, DatasetHandle> = HashMap::new();
    for (i, dataset) in config.datasets.iter().enumerate() {
        let label = dataset.family.catalog_label();
        let source = config
            .sources
            .iter()
            .find(|s| s.name == dataset.source)
            .ok_or_else(|| DataError::UnknownReference {
                kind: ReferenceKind::Instrument,
                key: format!("dataset {:?} source {:?}", dataset.name, dataset.source),
            })?;
        let q1_asof_layout = source.params.get("layout").map(String::as_str) == Some("q1_asof");
        let rename = &source.rename;
        let derived = &source.derive;
        let contract = match dataset.family {
            DatasetFamily::Bar(Frequency::Q1) => derive_q1_dataset_contract(
                &catalog,
                rename.values().map(String::as_str),
                derived.iter().map(String::as_str),
                authoritative
                    .get(dataset.name.as_str())
                    .into_iter()
                    .flatten()
                    .copied(),
            )?,
            DatasetFamily::Bar(Frequency::D1) if q1_asof_layout => {
                derive_q1_asof_dataset_contract(&catalog, rename.values().map(String::as_str))?
            }
            DatasetFamily::Bar(_) => derive_dataset_contract(
                &catalog,
                label,
                rename.values().map(String::as_str),
                derived.iter().map(String::as_str),
                authoritative
                    .get(dataset.name.as_str())
                    .into_iter()
                    .flatten()
                    .copied(),
            )?,
            DatasetFamily::Tick => {
                if !derived.is_empty() {
                    return Err(config_err(format!(
                        "physical tick dataset {:?} cannot borrow bar-field derivations",
                        dataset.name
                    )));
                }
                for target in rename.values() {
                    derive_spec(&catalog, "tick", target)?;
                }
                derive_tick_dataset_contract(&catalog)?
            }
        };
        // CR-201 §3.1: the 1q descriptor declares the normative statement
        // caliber and the DisclosureChain PIT rule; every other family keeps
        // the existing fixture-shaped defaults (no behavior change).
        let (caliber, disclosure) = if dataset.frequency == Frequency::Q1 {
            (
                q1_caliber(),
                DisclosureDecl {
                    ready_by: "18:00".to_string(),
                    pit_rule: PitRule::DisclosureChain,
                },
            )
        } else {
            (
                CaliberDecl { entries: vec![] },
                DisclosureDecl {
                    ready_by: "18:00".to_string(),
                    pit_rule: PitRule::EarliestKnowable,
                },
            )
        };
        let descriptor = DatasetDescriptor {
            name: dataset.name.clone(),
            market: "CN".to_string(),
            asset_class: asset_class.clone(),
            contract,
            caliber,
            disclosure,
            frequency: dataset.frequency,
            source: source_ids[dataset.source.as_str()],
            storage: StorageHandle::new((i + 1) as u64),
        };
        let handle = registry.register(descriptor)?;
        if q1_asof_layout {
            registry.mark_q1_asof(handle)?;
        }
        dataset_handles.insert(dataset.name.clone(), handle);
    }

    // Verb 3 (register_composite): member names resolve to registered
    // handles — physical or composite (a composite member lands on the
    // registry's nesting rejection; an unknown name is UnknownReference).
    // Registration validation failures pass through unchanged.
    let mut composite_handles: HashMap<String, DatasetHandle> = HashMap::new();
    for composite in &config.composites {
        let label = catalog_frequency_label(composite.frequency);
        let mut fields = Vec::with_capacity(composite.fields.len());
        let mut specs = Vec::with_capacity(composite.fields.len());
        for (field, member) in &composite.fields {
            if config.datasets.iter().any(|dataset| {
                dataset.name == member.as_str() && dataset.family == DatasetFamily::Tick
            }) {
                return Err(config_err(format!(
                    "physical tick dataset {member:?} cannot be a bar composite member"
                )));
            }
            let from = dataset_handles
                .get(member)
                .or_else(|| composite_handles.get(member))
                .copied()
                .ok_or_else(|| DataError::UnknownReference {
                    kind: ReferenceKind::Dataset,
                    key: format!("composite {:?} member {member:?}", composite.name),
                })?;
            if registry.is_q1_asof(&from) {
                // The derived as-of dataset has no Feed/Pool row face to
                // stitch; admitting it as a composite member would promise a
                // query path that cannot be materialized.
                return Err(config_err(format!(
                    "composite {:?} member {member:?} is a derived q1_asof dataset and cannot be stitched",
                    composite.name
                )));
            }
            fields.push(CompositeField {
                field: FieldName::new(field),
                from,
            });
            specs.push(derive_spec(&catalog, label, field)?);
        }
        let decl = CompositeDatasetDecl {
            name: composite.name.clone(),
            market: "CN".to_string(),
            asset_class: asset_class.clone(),
            contract: default_contract(specs),
            caliber: CaliberDecl { entries: vec![] },
            disclosure: DisclosureDecl {
                ready_by: "18:00".to_string(),
                pit_rule: PitRule::EarliestKnowable,
            },
            frequency: composite.frequency,
            fields,
            rule_version: composite.rule_version.clone(),
        };
        let handle = registry.register_composite(decl)?;
        composite_handles.insert(composite.name.clone(), handle);
    }

    let mut market_keys = HashSet::new();
    for binding in &config.market_inputs {
        if binding.market != "CN" {
            return Err(config_err(format!(
                "market input market must be \"CN\"; {:?} is not an alias",
                binding.market
            )));
        }
        if !market_keys.insert((binding.market.clone(), binding.frequency)) {
            return Err(config_err(format!(
                "duplicate market input ({:?}, {:?})",
                binding.market, binding.frequency
            )));
        }
        if config.datasets.iter().any(|dataset| {
            dataset.name == binding.dataset.as_str() && dataset.family == DatasetFamily::Tick
        }) {
            return Err(config_err(format!(
                "physical tick dataset {:?} cannot be a bar market input",
                binding.dataset
            )));
        }
        let handle = registry.resolve(&binding.dataset)?;
        let metadata = registry.panel_metadata(&handle)?;
        if metadata.market != binding.market || metadata.frequency != binding.frequency {
            return Err(config_err(format!(
                "market input does not match dataset {:?} market/frequency",
                binding.dataset
            )));
        }
        // CR-201 §3.1/§3.4: a Q1 market input is the PIT financial panel.
        // Its declared axis is the report-period label `end_date` and its
        // sole visibility gate is the `visible_date` column; the daily price
        // inputs (close/vwap/amount/adj_factor) do not exist in this family
        // and must not be fabricated to satisfy a daily-shaped check.
        // AF-012: Non-equity/Parquet bar datasets (e.g., CN Convertible Bonds,
        // bonds, futures) may omit `adj_factor` (defaulting to unadjusted 1.0)
        // and `vwap`/`amount` (when executing on `close`/`open` or deriving vwap),
        // so only `close` is universally required while optional price/adjustment
        // columns remain unique when declared.
        let required: &[&str] = if binding.frequency == Frequency::Q1 {
            &["end_date", "visible_date"]
        } else {
            &["close"]
        };
        for required in required {
            let count = metadata
                .contract
                .fields
                .iter()
                .filter(|field| field.name.as_str() == *required)
                .count();
            if count != 1 {
                return Err(DataError::UnknownReference {
                    kind: ReferenceKind::Field,
                    key: format!(
                        "market input dataset {:?} must supply exactly one {required}",
                        binding.dataset
                    ),
                });
            }
        }
        if binding.frequency != Frequency::Q1 {
            for optional in ["vwap", "amount", "adj_factor", "open", "volume"] {
                let count = metadata
                    .contract
                    .fields
                    .iter()
                    .filter(|field| field.name.as_str() == optional)
                    .count();
                if count > 1 {
                    return Err(DataError::UnknownReference {
                        kind: ReferenceKind::Field,
                        key: format!(
                            "market input dataset {:?} must supply at most one {optional}",
                            binding.dataset
                        ),
                    });
                }
            }
        }
    }

    // routes values must reference declared datasets (physical or
    // composite); a dangling route is a startup Err (review-3 F-10).
    for (key, value) in &config.routes {
        if !dataset_handles.contains_key(value) && !composite_handles.contains_key(value) {
            return Err(DataError::UnknownReference {
                kind: ReferenceKind::Dataset,
                key: format!("routes[{key:?}] = {value:?}"),
            });
        }
        let family_matches = config
            .datasets
            .iter()
            .find(|dataset| dataset.name == value.as_str())
            .map(|dataset| match dataset.family {
                DatasetFamily::Tick => key == "tick",
                DatasetFamily::Bar(frequency) => catalog_frequency_label(frequency) == key.as_str(),
            })
            .or_else(|| {
                config
                    .composites
                    .iter()
                    .find(|composite| composite.name == value.as_str())
                    .map(|composite| {
                        key != "tick"
                            && catalog_frequency_label(composite.frequency) == key.as_str()
                    })
            })
            .unwrap_or(false);
        if !family_matches {
            return Err(config_err(format!(
                "routes[{key:?}] = {value:?} crosses dataset families"
            )));
        }
    }

    registry.restrict_to_bounded_research(
        security_code_histories
            .keys()
            .map(|name| source_ids[name.as_str()])
            .collect(),
    );

    // Feed + shared archive. Fingerprinting is enabled: composite stitch
    // idempotency/staleness compares version fingerprints, and the
    // placeholder fingerprint would collapse those comparisons.
    let store = Store::with_fingerprint_enabled(true);
    let archive = Archive::new(&store);
    let mut feed = Feed::new(&registry, &Gateway::new())
        .with_archive(archive)
        // cr-064: the declared [[instrument.symbols]] set is the ingest
        // supply scope (row-level membership on whole-table sources).
        .with_supply_scope(
            config
                .instruments
                .iter()
                .map(|declared| declared.symbol.clone())
                .collect(),
        );

    // Verb 1 (register_source): construct in declaration order (predicted
    // ids), assemble the schema map, register, verify the assigned id.
    let supply_scope: Vec<String> = config
        .instruments
        .iter()
        .map(|s| s.symbol.clone())
        .collect();
    let mut registered_sources = Vec::with_capacity(config.sources.len());
    let mut bound_calendar = None;
    let mut source_schema_maps = BTreeMap::new();
    for source in &config.sources {
        let predicted = source_ids[source.name.as_str()];
        let contracts: Vec<&DataContract> = config
            .datasets
            .iter()
            .filter(|d| d.source == source.name)
            .map(|d| {
                Ok(&registry
                    .descriptor(&dataset_handles[d.name.as_str()])?
                    .contract)
            })
            .collect::<Result<Vec<_>, DataError>>()?;
        let schema_map = if source.params.get("layout").map(String::as_str) == Some("q1_asof") {
            assemble_q1_asof_schema_map(source, &catalog, &contracts)?
        } else {
            assemble_schema_map(source, &contracts)
        };
        source_schema_maps.insert(source.name.clone(), schema_map.clone());
        let boxed: Box<dyn DataSource> = match source.kind {
            SourceKind::ClickHouse => {
                let table = source.params.get("table").ok_or_else(|| {
                    config_err(format!(
                        "clickhouse source {:?} requires params.table",
                        source.name
                    ))
                })?;
                let mut src = ClickHouseBatchSource::new(predicted, table)?
                    .with_endpoint(
                        source.params.get("host").map(String::as_str),
                        source.params.get("port").map(String::as_str),
                        source.params.get("database").map(String::as_str),
                    )?
                    .with_schema_map(schema_map);
                if !supply_scope.is_empty() {
                    // Ingest supply scope (review-1 F-4): the declared
                    // instrument symbols filter what the source pulls.
                    src = src.with_symbols(supply_scope.clone());
                }
                Box::new(src)
            }
            SourceKind::Parquet => {
                let root = source.params.get("root").ok_or_else(|| {
                    config_err(format!(
                        "parquet source {:?} requires params.root",
                        source.name
                    ))
                })?;
                // cr-057alpha §D batch 4: hive partition keys declared on the
                // datasets bound to this source select the DataFusion hive
                // engine (empty = positional family manual scan, migration
                // period). Datasets sharing one source must agree on the
                // keys; `with_partition_keys` enforces the trade_date/string
                // vocabulary (fail-closed registration validation).
                let mut key_sets = config
                    .datasets
                    .iter()
                    .filter(|d| d.source == source.name && !d.partition_keys.is_empty())
                    .map(|d| &d.partition_keys);
                let layout_str = source.params.get("layout").map(String::as_str);
                let is_calendar_source =
                    config.calendar_source.as_deref() == Some(source.name.as_str());
                let has_datasets = config.datasets.iter().any(|d| d.source == source.name);
                let mut pq_source =
                    ParquetFileSource::new(predicted, root).with_schema_map(schema_map);
                match layout_str {
                    Some("panel_file") | Some("q1_asof") => {
                        pq_source = pq_source.with_panel_file_layout();
                    }
                    Some("1d_panel") => {
                        pq_source = pq_source.with_1d_panel_layout();
                    }
                    Some("calendar_file") => {
                        pq_source = pq_source.with_calendar_file_layout();
                    }
                    None if is_calendar_source && !has_datasets => {
                        pq_source = pq_source.with_calendar_file_layout();
                    }
                    _ => {}
                }
                if is_calendar_source {
                    bound_calendar = Some(Arc::new(pq_source.bound_calendar(&source.name)?));
                }
                let boxed: Box<dyn DataSource> = match key_sets.next() {
                    Some(keys) => {
                        if key_sets.any(|other| other != keys) {
                            return Err(config_err(format!(
                                "conflicting partition_keys on datasets of one parquet source: {keys:?} vs others"
                            )));
                        }
                        Box::new(pq_source.with_partition_keys(keys)?)
                    }
                    None => Box::new(pq_source),
                };
                boxed
            }
            SourceKind::Csv => {
                let root = source.params.get("root").ok_or_else(|| {
                    config_err(format!("csv source {:?} requires params.root", source.name))
                })?;
                Box::new(CsvFileSource::new(predicted, root).with_schema_map(schema_map))
            }
            SourceKind::Tushare => {
                let root = source.params.get("root").ok_or_else(|| {
                    config_err(format!(
                        "tushare source {:?} requires params.root",
                        source.name
                    ))
                })?;
                let product = match source.params.get("product").map(String::as_str) {
                    None | Some("stock") => TushareProduct::Stock,
                    Some("fund") => TushareProduct::Fund,
                    Some("calendar") => TushareProduct::Calendar,
                    Some("cb") => TushareProduct::Cb,
                    Some("index") => TushareProduct::Index,
                    Some("futures") => TushareProduct::Futures,
                    Some("option") => TushareProduct::Option,
                    Some("macro") => TushareProduct::Macro,
                    Some(other) => {
                        return Err(config_err(format!(
                            "source {:?}: unsupported tushare product {other:?} (closed vocabulary: stock|fund|calendar|cb|index|futures|option|macro)",
                            source.name
                        )));
                    }
                };
                // Decouple calendar-only Tushare sources from [instrument].symbols:
                // if a Tushare source has no datasets bound to it (used solely as
                // calendar_source) or declares product="calendar", do not pass
                // supply_scope so non-equity symbols (e.g. convertible bonds) are
                // not rejected against stock_basic.
                let has_datasets = config.datasets.iter().any(|d| d.source == source.name);
                let mut source_impl = TushareHiveSource::new(predicted, root)
                    .with_product(product)
                    .with_code_change_catalog(code_change_catalogs.get(&source.name).cloned())
                    .with_security_code_history(
                        security_code_histories.get(&source.name).cloned(),
                        None,
                    )?
                    .with_derived_fields(source.derive.iter().map(FieldName::new).collect())
                    .with_schema_map(schema_map);
                if has_datasets && product != TushareProduct::Calendar {
                    source_impl = source_impl.with_symbols(supply_scope.clone());
                }
                if config.calendar_source.as_deref() == Some(source.name.as_str()) {
                    bound_calendar = Some(Arc::new(source_impl.bound_calendar(&source.name)?));
                }
                Box::new(source_impl)
            }
        };
        let actual = feed.register_source(boxed)?;
        if actual != predicted {
            return Err(config_err(format!(
                "source id drift: predicted {predicted:?}, assigned {actual:?}"
            )));
        }
        registered_sources.push((source.name.clone(), actual));
    }

    let archive = feed.archive_arc().ok_or_else(|| DataError::Internal {
        reason: "assembled feed missing attached archive".to_string(),
    })?;
    Ok(AssembledDataEnv {
        security_code_histories,
        code_change_catalogs,
        scope: config.scope.clone(),
        registry,
        feed,
        archive,
        bound_calendar,
        routes: config.routes.clone(),
        market_inputs: config.market_inputs.clone(),
        master_source: config.master_source.clone(),
        instruments: config.instruments.clone(),
        // cr-064: the stable instrument id (sources/CleanRow/Pool rows) is
        // the single id authority — the cr-058 sequential table is unified
        // onto it (declaration order remains the map's iteration order).
        symbol_ids: config
            .instruments
            .iter()
            .map(|s| {
                (
                    crate::storage::sources::stable_instrument_id(&s.symbol).as_u64(),
                    s.symbol.clone(),
                )
            })
            .collect(),
        sources: registered_sources,
        source_roots: config
            .sources
            .iter()
            .filter_map(|source| {
                source
                    .params
                    .get("root")
                    .map(|root| (source.name.clone(), root.clone()))
            })
            .collect(),
        source_schema_maps,
        source_derive: config
            .sources
            .iter()
            .map(|source| (source.name.clone(), source.derive.clone()))
            .collect(),
        source_layouts: config
            .sources
            .iter()
            .map(|source| (source.name.clone(), source.params.get("layout").cloned()))
            .collect(),
        tushare_roots: config
            .sources
            .iter()
            .filter(|source| source.kind == SourceKind::Tushare)
            .filter_map(|source| {
                source
                    .params
                    .get("root")
                    .map(|root| (source.name.clone(), root.clone()))
            })
            .collect(),
        tushare_products: config
            .sources
            .iter()
            .filter(|source| source.kind == SourceKind::Tushare)
            .map(|source| {
                let product = match source.params.get("product").map(String::as_str) {
                    Some("fund") => TushareProduct::Fund,
                    Some("calendar") => TushareProduct::Calendar,
                    Some("cb") => TushareProduct::Cb,
                    Some("index") => TushareProduct::Index,
                    Some("futures") => TushareProduct::Futures,
                    Some("option") => TushareProduct::Option,
                    Some("macro") => TushareProduct::Macro,
                    _ => TushareProduct::Stock,
                };
                (source.name.clone(), product)
            })
            .collect(),
        datasets: dataset_handles.into_iter().collect(),
        dataset_sources: config
            .datasets
            .iter()
            .map(|dataset| (dataset.name.clone(), dataset.source.clone()))
            .collect(),
        composites: composite_handles.into_iter().collect(),
        partition_keys: config
            .datasets
            .iter()
            .filter(|d| !d.partition_keys.is_empty())
            .map(|d| (d.name.clone(), d.partition_keys.clone()))
            .collect(),
        rule_catalogs: config
            .rule_catalogs
            .iter()
            .map(|catalog| (catalog.name.clone(), catalog.clone()))
            .collect(),
    })
}

/// `AlfarsLab.from_config(path)`'s Rust-side carrier (the pybind face lands
/// with batch 6): load + assemble through the same registration verbs.
pub fn from_config(path: impl AsRef<Path>) -> Result<AssembledDataEnv, DataError> {
    assemble(&load_config(path)?)
}

// ---------------------------------------------------------------------------
// tests (cr-057alpha batch-3 Rust anchors; the pytest-side
// `lib_config_startup_fail_closed` anchor is batch 6)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    fn sy() -> crate::schema::types::InstrumentId {
        crate::storage::sources::stable_instrument_id("600731.SH")
    }

    use super::*;

    #[test]
    fn config_physical_tick_owns_complete_canonical_contract() {
        let dir = tempfile::tempdir().unwrap();
        let sym_dir = dir.path().join("20251231/600731.SH");
        std::fs::create_dir_all(&sym_dir).unwrap();
        std::fs::write(sym_dir.join("trades.parquet"), b"x").unwrap();
        let root_escaped = dir.path().to_string_lossy().replace('\\', "/");
        let tick = format!(
            r#"
version = 1

[env]
scope = "research"

[data.routes]
tick = "stock_tick"

[[data.sources]]
name = "tick_parquet"
kind = "parquet"
transport = "FileScan"
params = {{ root = "{root_escaped}" }}

[[data.datasets]]
name = "stock_tick"
source = "tick_parquet"
frequency = "tick"
"#
        );

        let parsed = parse_config(&tick).expect("physical tick config parses");
        assert_eq!(parsed.datasets[0].family, DatasetFamily::Tick);
        assert_eq!(parsed.datasets[0].frequency, Frequency::D1);
        assert!(parsed.datasets[0].partition_keys.is_empty());

        let env = assemble(&parsed).expect("physical tick descriptor registers");
        let handle = env.registry.resolve("stock_tick").expect("tick handle");
        let descriptor = env.registry.find(&handle).expect("physical descriptor");
        assert_eq!(descriptor.frequency, Frequency::D1);
        assert_eq!(descriptor.contract, crate::testkit::tick_contract());
        assert_eq!(descriptor.contract.fields.len(), 13 + 4 * 10);
        for field in &descriptor.contract.fields {
            assert_eq!(
                Some(field),
                env.registry.catalog().lookup("tick", field.name.as_str()),
                "tick descriptor field must be the canonical catalog value"
            );
        }
        assert_eq!(
            env.routes.get("tick").map(String::as_str),
            Some("stock_tick")
        );
        assert!(!env.partition_keys.contains_key("stock_tick"));

        let bar_route_to_tick = tick.replace("tick = \"stock_tick\"", "\"1d\" = \"stock_tick\"");
        assert!(matches!(
            assemble(&parse_config(&bar_route_to_tick).expect("tick dataset still parses")),
            Err(DataError::Internal { .. })
        ));
        let tick_route_to_bar = tick.replace("frequency = \"tick\"", "frequency = \"1d\"");
        assert!(matches!(
            assemble(&parse_config(&tick_route_to_bar).expect("bar dataset still parses")),
            Err(DataError::Internal { .. })
        ));

        let partitioned = tick.replace(
            "frequency = \"tick\"",
            "frequency = \"tick\"\npartition_keys = [\"trade_date\"]",
        );
        assert!(matches!(
            parse_config(&partitioned),
            Err(DataError::Internal { .. })
        ));

        let composite_tick = tick.replace(
            "frequency = \"tick\"",
            "frequency = \"1d\"\n\n[[data.composites]]\nname = \"tick_comp\"\nfrequency = \"tick\"\nrule_version = \"v1\"\nfields = { close = \"stock_tick\" }",
        );
        assert!(matches!(
            parse_config(&composite_tick),
            Err(DataError::UnsupportedFrequency { .. })
        ));

        let market_input_tick = tick.replace(
            "frequency = \"tick\"",
            "frequency = \"1d\"\n\n[[data.market_inputs]]\nmarket = \"CN\"\nfrequency = \"tick\"\ndataset = \"stock_tick\"",
        );
        assert!(matches!(
            parse_config(&market_input_tick),
            Err(DataError::UnsupportedFrequency { .. })
        ));
    }

    #[test]
    fn config_dataset_source_root_exact_multi_instance() {
        let dataset_sources = BTreeMap::from([
            ("stock_primary".into(), "tushare_primary".into()),
            ("stock_correction".into(), "tushare_correction".into()),
        ]);
        let roots = BTreeMap::from([
            ("tushare_primary".into(), "/lake/primary".into()),
            ("tushare_correction".into(), "/lake/correction".into()),
        ]);
        assert_eq!(
            configured_tushare_dataset_root(&dataset_sources, &roots, "stock_primary"),
            Some("/lake/primary")
        );
        assert_eq!(
            configured_tushare_dataset_root(&dataset_sources, &roots, "stock_correction"),
            Some("/lake/correction")
        );
        assert_eq!(
            configured_tushare_dataset_root(&dataset_sources, &roots, "unknown"),
            None
        );
    }

    #[test]
    fn config_tushare_source_declares_vendor_mapping_and_shared_derivation() {
        const CONFIG: &str = r#"
version = 1

[env]
scope = "research"

[[instrument.symbols]]
symbol = "000001.SZ"
asset_class = "equity"

[[data.sources]]
name = "tushare_daily"
kind = "tushare"
transport = "FileScan"
params = { root = "/data/alfars/stock" }
rename = { ts_code = "symbol", trade_date = "trade_date", close = "close", vol = "volume", amount = "amount", adj_factor = "adj_factor" }
derive = ["vwap"]

[[data.datasets]]
name = "stock_1d"
source = "tushare_daily"
frequency = "1d"
"#;
        let parsed = parse_config(CONFIG).unwrap();
        assert_eq!(parsed.sources[0].kind, SourceKind::Tushare);
        assert_eq!(parsed.sources[0].transport, Capability::FileScan);
        assert_eq!(parsed.sources[0].rename["ts_code"], "symbol");
        assert_eq!(parsed.sources[0].rename["vol"], "volume");
        assert_eq!(parsed.sources[0].derive, ["vwap"]);

        let invalid = CONFIG.replace("close = \"close\"", "vendor_close = \"close\"");
        let error = parse_config(&invalid).unwrap_err();
        assert!(
            format!("{error}").contains("unsupported Tushare mapping"),
            "unexpected error: {error:?}"
        );

        let invalid = CONFIG.replace("derive = [\"vwap\"]", "derive = [\"returns\"]");
        let error = parse_config(&invalid).unwrap_err();
        assert!(
            format!("{error}").contains("unsupported canonical derivation"),
            "unexpected error: {error:?}"
        );

        let invalid = CONFIG.replace(", amount = \"amount\"", "");
        let error = parse_config(&invalid).unwrap_err();
        assert!(
            format!("{error}").contains("requires vol -> volume and amount -> amount"),
            "unexpected error: {error:?}"
        );

        let invalid = CONFIG.replace("kind = \"tushare\"", "kind = \"parquet\"");
        let error = parse_config(&invalid).unwrap_err();
        assert!(
            format!("{error}").contains("canonical derivations are not supported"),
            "unexpected error: {error:?}"
        );
    }
    use alfars_core::time::{Date, DateRange, ProdCtx, VisibilityCtx};

    /// The spec §C v1.5 finalized sample, verbatim. Two mechanical
    /// substitutions at test time:
    /// - the parquet root path — `/data/alfars/stock_1d` is the
    ///   post-migration hive location; the anchor points it at a small
    ///   HIVE-layout fixture of REAL day files (`trade_date=YYYYMMDD/`
    ///   copies from the extracted 2011 lake — batch 4: the sample declares
    ///   `partition_keys = ["trade_date"]`, so its root must be the hive
    ///   family; the batch-3 stopgap pointed it at the positional lake).
    ///   The Q13 fully-verbatim boot probe lands with the batch-6 pytest,
    ///   once the migrated lake exists at the pinned path;
    /// - the `fields` inline table is folded onto one line — the sample
    ///   wraps it across lines, which TOML 1.0 inline-table syntax (toml
    ///   crate 0.8) rejects; the fold changes whitespace only.
    const SPEC_SAMPLE: &str = r##"
version = 1

[env]
scope = "research"            # research | production

[instrument]
master_source = "ch_main"     # optional: master data source reference

[[instrument.symbols]]
symbol = "600731.SH"
asset_class = "equity"        # data-surface AssetClass lowercase serde form

[data.routes]                 # frequency -> dataset name (physical or composite); key = Frequency prefix + "tick"
"1d"  = "stock_1d"            # this sample = minimal 1d closed loop (review-3 F-10: every routes
                              # reference must be declared; dangling = startup Err); 5m/tick and
                              # other frequencies extend once the matching [[data.datasets]] are declared

[[data.sources]]              # physical source; params carry only non-sensitive connection info (credentials via .env only, I-14)
name = "ch_main"
kind = "clickhouse"           # clickhouse | parquet | csv (closed vocabulary)
transport = "BatchPull"       # frozen Capability vocabulary (data-surface:127): Stream | BatchPull | FileScan | ManualEntry
params = { host = "192.0.2.10", port = "8123", database = "market", table = "stock_1d" }
rename = { code = "symbol", date = "trade_date", vol = "volume" }   # physical column -> canonical rename delta

[[data.sources]]
name = "pq_1d"
kind = "parquet"
transport = "FileScan"
params = { root = "/data/alfars/stock_1d" }
rename = { code = "symbol", date = "trade_date", vol = "volume", pre_close = "prev_close" }

[[data.datasets]]             # normalized table (cr-064): mixed dates x instruments rows, no symbol key; dataset:source = 1:1 (discipline unchanged)
name = "stock_1d_ch"
source = "ch_main"
frequency = "1d"              # frequency = the sole carrier of the frequency capability

[[data.datasets]]
name = "stock_1d_pq"
source = "pq_1d"
frequency = "1d"
partition_keys = ["trade_date"]   # hive partition keys for file sources (optional; partition column type = string, see §D)

[[data.market_inputs]]        # cr-064 triple declaration: one quotes table per market; per-instrument binding retired
market = "CN"
frequency = "1d"
dataset = "stock_1d"

[[data.composites]]           # field-level authority composite only (cr-064): field -> authoritative member; instrument-dimension duty removed
name = "stock_1d"
frequency = "1d"
rule_version = "v1"
fields = { close = "stock_1d_pq", open = "stock_1d_pq", high = "stock_1d_pq", low = "stock_1d_pq",
           prev_close = "stock_1d_pq", vwap = "stock_1d_pq",
           volume = "stock_1d_ch", amount = "stock_1d_ch", adj_factor = "stock_1d_ch",
           pe = "stock_1d_ch", pb = "stock_1d_ch" }
"##;

    fn synthetic_hive_lake() -> tempfile::TempDir {
        use arrow::array::{Float64Array, StringArray};
        use arrow::datatypes::{DataType, Field, Schema};
        use arrow::record_batch::RecordBatch;

        let dir = tempfile::tempdir().unwrap();
        let schema = Arc::new(Schema::new(vec![
            Field::new("code", DataType::Utf8, false),
            Field::new("date", DataType::Utf8, false),
            Field::new("open", DataType::Float64, false),
            Field::new("high", DataType::Float64, false),
            Field::new("low", DataType::Float64, false),
            Field::new("close", DataType::Float64, false),
            Field::new("pre_close", DataType::Float64, false),
            Field::new("vwap", DataType::Float64, false),
            Field::new("vol", DataType::Float64, false),
        ]));
        for day in ["20110104", "20110105", "20110106"] {
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(StringArray::from(vec!["600731.SH"])),
                    Arc::new(StringArray::from(vec![day])),
                    Arc::new(Float64Array::from(vec![10.0])),
                    Arc::new(Float64Array::from(vec![10.5])),
                    Arc::new(Float64Array::from(vec![9.8])),
                    Arc::new(Float64Array::from(vec![10.2])),
                    Arc::new(Float64Array::from(vec![10.0])),
                    Arc::new(Float64Array::from(vec![10.1])),
                    Arc::new(Float64Array::from(vec![1000.0])),
                ],
            )
            .unwrap();
            let file_path = dir.path().join(format!("trade_date={day}/{day}.parquet"));
            crate::storage::sources::tushare::hive::write_parquet(&file_path, &batch).unwrap();
        }
        dir
    }

    /// Happy-path anchor (F-10/F-11 Q13 probe): the spec §C sample boots
    /// end-to-end — sources registered (CH constructed without any network
    /// contact), datasets + composite registered through the same verbs,
    /// the routes table stored, and the composite marked on the Pool (a
    /// never-stitched composite query is `Unmaterialized`, batch-1 #7).
    #[test]
    fn config_startup_spec_sample_boots() {
        let lake = synthetic_hive_lake();
        let text = SPEC_SAMPLE
            .replace(
                "/data/alfars/stock_1d",
                &lake.path().to_string_lossy().replace('\\', "/"),
            )
            .replace(",\n           ", ", ");
        let cfg_dir = tempfile::tempdir().unwrap();
        let path = cfg_dir.path().join("config.toml");
        std::fs::write(&path, &text).unwrap();
        let env = from_config(&path).unwrap();

        assert_eq!(env.scope, "research");
        assert_eq!(env.routes.get("1d").map(String::as_str), Some("stock_1d"));
        assert_eq!(env.sources.len(), 2);
        assert_eq!(env.datasets.len(), 2);
        assert_eq!(env.composites.len(), 1);
        assert_eq!(
            env.partition_keys.get("stock_1d_pq").map(Vec::as_slice),
            Some(&["trade_date".to_string()][..])
        );
        assert_eq!(env.instruments.len(), 1);
        assert_eq!(env.master_source.as_deref(), Some("ch_main"));
        // cr-057beta §A-bis: the declared symbol bindings wire into the
        // descriptors (each validated ∈ [[instrument.symbols]] at boot).

        // The composite handle is marked on the Pool at assembly: an
        // unstitched composite query is Unmaterialized (not an empty slice).
        let composite = env.composites[0].1;
        let master = Master::new(&env.archive, &env.registry);
        let pool = env.pool(&master);
        let window = DateRange::new(
            Date::from_civil(2024, 1, 1).unwrap(),
            Date::from_civil(2024, 12, 31).unwrap(),
        )
        .unwrap();
        let err = pool
            .slice(
                &VisibilityCtx::Prod(ProdCtx),
                &composite,
                sy(),
                window,
                &[FieldName::new("close")],
            )
            .unwrap_err();
        assert!(
            matches!(err, DataError::Unmaterialized { .. }),
            "expected Unmaterialized, got {err:?}"
        );
    }

    /// A valid CH-only baseline (no filesystem involvement): two sources,
    /// two datasets, one composite. Mutations of this text drive the
    /// fail-closed branch matrix below.
    const BASE: &str = r##"
version = 1

[env]
scope = "research"

[[data.sources]]
name = "ch_a"
kind = "clickhouse"
transport = "BatchPull"
params = { table = "stock_1d" }

[[data.sources]]
name = "ch_b"
kind = "clickhouse"
transport = "BatchPull"
params = { table = "stock_1d" }

[[data.datasets]]
name = "ds_a"
source = "ch_a"
frequency = "1d"

[[data.datasets]]
name = "ds_b"
source = "ch_b"
frequency = "1d"

[[data.composites]]
name = "comp"
frequency = "1d"
rule_version = "v1"
fields = { close = "ds_a", volume = "ds_b" }
"##;

    fn try_boot(text: &str) -> Result<AssembledDataEnv, DataError> {
        assemble(&parse_config(text)?)
    }

    fn expect_err(text: &str) -> DataError {
        match try_boot(text) {
            Ok(_) => panic!("config must be rejected at startup"),
            Err(e) => e,
        }
    }

    /// cr-057alpha §C parse discipline: every fail-closed branch is an
    /// explicit startup Err — bad TOML / unknown domain / unknown key /
    /// unknown version / dangling references / credential keys / catalog
    /// misses / registration-validation passthrough / missing required
    /// params. No half-configured state is ever reached.
    #[test]
    fn config_ignores_other_subsystem_domains() {
        // cr-062: the `alfars init` template ships [tushare]/[paths]/[mine]
        // in the same file (each subsystem reads only its own domains,
        // config.example.toml header). The data layer must boot on the
        // template as-is; unknown domains still fail (see
        // config_startup_fail_closed's `[lab]` arm).
        let template = format!(
            "{BASE}\n[tushare]\nendpoint = \"http://api.tushare.pro\"\ntoken = \"x\"\n\n\
             [paths]\nsave_dir = \"/tmp/lake\"\n\n\
             [mine]\nbase_url = \"https://api.deepseek.com\"\nmodel = \"deepseek-chat\"\n"
        );
        let env = try_boot(&template).expect("stock init template must boot from_config");
        assert_eq!(env.scope, "research");
        assert_eq!(env.sources.len(), 2);

        // A genuinely unknown domain beside them still fails closed.
        expect_err(&format!("{template}\n[bogus]\nx = 1\n"));
    }

    #[test]
    fn config_startup_fail_closed() {
        // Baseline sanity: the CH-only fixture assembles cleanly.
        try_boot(BASE).unwrap();

        // Bad TOML.
        expect_err("version = [not toml");

        // Unknown top-level domain.
        expect_err(&format!("{BASE}\n[lab]\nx = 1\n"));

        // Unknown key inside a known domain ([env]).
        expect_err(&BASE.replace("scope = \"research\"", "scope = \"research\"\nbogus = 1"));

        // Unknown version; missing version.
        expect_err(&BASE.replace("version = 1", "version = 2"));
        expect_err(&BASE.replace("version = 1\n", ""));

        // Bad scope vocabulary.
        expect_err(&BASE.replace("scope = \"research\"", "scope = \"staging\""));

        // Dangling route → undeclared dataset (review-3 F-10).
        let dangling_route = BASE.replacen(
            "[[data.sources]]",
            "[data.routes]\n\"1d\" = \"nope\"\n\n[[data.sources]]",
            1,
        );
        assert!(matches!(
            expect_err(&dangling_route),
            DataError::UnknownReference {
                kind: ReferenceKind::Dataset,
                ..
            }
        ));

        // Unknown routes key (frequency vocabulary closed).
        let bad_route_key = BASE.replacen(
            "[[data.sources]]",
            "[data.routes]\n\"3d\" = \"ds_a\"\n\n[[data.sources]]",
            1,
        );
        assert!(matches!(
            expect_err(&bad_route_key),
            DataError::UnsupportedFrequency { .. }
        ));

        // Dangling dataset.source.
        assert!(matches!(
            expect_err(&BASE.replace("source = \"ch_a\"", "source = \"ch_nope\"")),
            DataError::UnknownReference {
                kind: ReferenceKind::Instrument,
                ..
            }
        ));

        // Dangling composite member.
        assert!(matches!(
            expect_err(&BASE.replace("close = \"ds_a\"", "close = \"ds_nope\"")),
            DataError::UnknownReference {
                kind: ReferenceKind::Dataset,
                ..
            }
        ));

        // Dangling instrument.master_source.
        let with_master = BASE.replacen(
            "[[data.sources]]",
            "[instrument]\nmaster_source = \"nope\"\n\n[[data.sources]]",
            1,
        );
        assert!(matches!(
            expect_err(&with_master),
            DataError::UnknownReference {
                kind: ReferenceKind::Instrument,
                ..
            }
        ));

        // cr-057beta §A-bis: a dataset symbol binding outside
        // [[instrument.symbols]] (here: no symbols declared at all) is a
        // startup Err — never a silent zero-row filter at sync time.
        let bad_symbol = BASE.replacen(
            "name = \"ds_a\"",
            "name = \"ds_a\"\nsymbol = \"600731.SH\"",
            1,
        );
        assert!(matches!(
            expect_err(&bad_symbol),
            DataError::Internal { .. }
        ));

        // Credential-vocabulary key in params (I-14; .env only).
        expect_err(&BASE.replace(
            "params = { table = \"stock_1d\" }",
            "params = { table = \"stock_1d\", password = \"x\" }",
        ));
        // …and in rename (free-form keys are scanned everywhere).
        expect_err(&BASE.replace(
            "params = { table = \"stock_1d\" }",
            "params = { table = \"stock_1d\" }\nrename = { api_secret = \"close\" }",
        ));

        // Unknown params key for the kind (typo, fail-closed).
        expect_err(&BASE.replace(
            "params = { table = \"stock_1d\" }",
            "params = { table = \"stock_1d\", bogus_param = \"x\" }",
        ));

        // ClickHouse source without params.table.
        expect_err(&BASE.replace(
            "params = { table = \"stock_1d\" }",
            "params = { host = \"192.0.2.10\" }",
        ));

        // Unknown kind / unknown transport / kind⇔transport mismatch.
        expect_err(&BASE.replace("kind = \"clickhouse\"", "kind = \"influx\""));
        expect_err(&BASE.replace("transport = \"BatchPull\"", "transport = \"Pigeon\""));
        expect_err(&BASE.replacen("transport = \"BatchPull\"", "transport = \"FileScan\"", 1));

        // rename canonical target the catalog cannot derive (underivable = Err).
        assert!(matches!(
            expect_err(&BASE.replace(
                "params = { table = \"stock_1d\" }",
                "params = { table = \"stock_1d\" }\nrename = { weird_col = \"not_a_field\" }",
            )),
            DataError::UnknownReference {
                kind: ReferenceKind::Field,
                ..
            }
        ));

        // Composite registration validation passes through: a dimension
        // column in the field map (N-19) is the registry's explicit Err.
        assert!(matches!(
            expect_err(&BASE.replace(
                "fields = { close = \"ds_a\", volume = \"ds_b\" }",
                "fields = { symbol = \"ds_a\" }",
            )),
            DataError::Internal { .. }
        ));
        // …and an empty field map is rejected by the registry.
        assert!(matches!(
            expect_err(&BASE.replace(
                "fields = { close = \"ds_a\", volume = \"ds_b\" }",
                "fields = {}",
            )),
            DataError::Internal { .. }
        ));

        // Bad asset_class vocabulary (serde form is lowercase-closed).
        let bad_class = BASE.replacen(
            "[[data.sources]]",
            "[[instrument.symbols]]\nsymbol = \"X\"\nasset_class = \"crypto\"\n\n[[data.sources]]",
            1,
        );
        expect_err(&bad_class);

        // Bad dataset frequency.
        assert!(matches!(
            expect_err(&BASE.replace("frequency = \"1d\"", "frequency = \"3d\"")),
            DataError::UnsupportedFrequency { .. }
        ));
    }

    /// Hive registration validation (cr-057alpha §D batch 4): the config
    /// `partition_keys` consumption point — anything but `["trade_date"]`
    /// (single level) or `["year", "trade_date"]` (two level), string type
    /// by construction, is an explicit startup Err. Conflicting key sets on
    /// datasets sharing one source are rejected too.
    #[test]
    fn config_hive_partition_keys_fail_closed() {
        const PQ: &str = r##"
version = 1

[env]
scope = "research"

[[data.sources]]
name = "pq"
kind = "parquet"
transport = "FileScan"
params = { root = "/nonexistent-hive-root" }

[[data.datasets]]
name = "ds"
source = "pq"
frequency = "1d"
"##;
        // Non-trade_date key: explicit registration Err (key validation
        // precedes any filesystem access).
        assert!(matches!(
            expect_err(&format!("{PQ}partition_keys = [\"symbol\"]\n")),
            DataError::UnsupportedLayout { .. }
        ));
        // Wrong order of the two-level form.
        assert!(matches!(
            expect_err(&format!(
                "{PQ}partition_keys = [\"trade_date\", \"year\"]\n"
            )),
            DataError::UnsupportedLayout { .. }
        ));
        // Valid key sets pass key validation and proceed to hive layout
        // validation (missing root → Transport, not a key error).
        assert!(matches!(
            expect_err(&format!("{PQ}partition_keys = [\"trade_date\"]\n")),
            DataError::Transport { .. }
        ));
        assert!(matches!(
            expect_err(&format!(
                "{PQ}partition_keys = [\"year\", \"trade_date\"]\n"
            )),
            DataError::Transport { .. }
        ));
        // Conflicting key sets across datasets of one source.
        let conflict = format!(
            "{PQ}partition_keys = [\"trade_date\"]\n\n[[data.datasets]]\nname = \"ds2\"\nsource = \"pq\"\nfrequency = \"1d\"\npartition_keys = [\"year\", \"trade_date\"]\n"
        );
        assert!(matches!(expect_err(&conflict), DataError::Internal { .. }));
    }

    #[test]
    fn config_tushare_fund_product_validation() {
        use arrow::array::StringArray;
        use arrow::datatypes::{DataType, Field, Schema};
        use arrow::record_batch::RecordBatch;

        let dir = tempfile::tempdir().unwrap();
        let hive = dir.path().join("hive");
        std::fs::create_dir_all(hive.join("fund_daily")).unwrap();
        std::fs::create_dir_all(hive.join("fund_adj")).unwrap();
        let fund_basic = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new(
                "ts_code",
                DataType::Utf8,
                false,
            )])),
            vec![Arc::new(StringArray::from(vec!["510300.SH"]))],
        )
        .unwrap();
        crate::storage::sources::tushare::hive::write_parquet(
            &hive.join("fund_basic/fund_basic.parquet"),
            &fund_basic,
        )
        .unwrap();
        let trade_cal = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("cal_date", DataType::Utf8, false),
                Field::new("is_open", DataType::Utf8, false),
            ])),
            vec![
                Arc::new(StringArray::from(vec!["20240614"])),
                Arc::new(StringArray::from(vec!["1"])),
            ],
        )
        .unwrap();
        crate::storage::sources::tushare::hive::write_parquet(
            &hive.join("trade_cal/trade_cal.parquet"),
            &trade_cal,
        )
        .unwrap();
        std::fs::write(
            dir.path().join("_fetch_state.json"),
            r#"{"version":2,"tables":{"fund_basic":{"last_observed_at":"20260815T010000000000000Z"},"trade_cal":{"last_observed_at":"20260815T010000000000000Z"},"fund_daily":{"last_observed_at":"20260815T010000000000000Z"},"fund_adj":{"last_observed_at":"20260815T010000000000000Z"}}}"#,
        )
        .unwrap();
        let root_escaped = dir.path().to_string_lossy().replace('\\', "/");
        let base = format!(
            r#"version = 1

[env]
scope = "research"

[instrument]
[[instrument.symbols]]
symbol = "510300.SH"
asset_class = "fund"

[data]
[data.routes]
"1d" = "etf_daily"

[[data.sources]]
name = "tushare_etf"
kind = "tushare"
transport = "FileScan"
params = {{ root = "{root_escaped}", product = "fund" }}
derive = ["vwap"]

[data.sources.rename]
ts_code = "symbol"
trade_date = "trade_date"
open = "open"
high = "high"
low = "low"
close = "close"
pre_close = "prev_close"
vol = "volume"
amount = "amount"
adj_factor = "adj_factor"

[[data.datasets]]
name = "etf_daily"
source = "tushare_etf"
frequency = "1d"
"#
        );
        let assembled = try_boot(&base).unwrap();
        assert_eq!(
            assembled.tushare_dataset_product("etf_daily"),
            Some(TushareProduct::Fund)
        );
        // Invalid product value fails closed
        let bad = base.replace("product = \"fund\"", "product = \"crypto\"");
        assert!(try_boot(&bad).is_err());
    }
}
