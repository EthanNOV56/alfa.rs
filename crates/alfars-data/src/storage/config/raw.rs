//! Raw TOML startup-configuration schemas, validated config value types, and lexical validators (L1).

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use alfars_core::time::Frequency;
use serde::Deserialize;

use crate::schema::canonical::catalog_frequency_label;
use crate::schema::types::{AssetClass, Capability, DataError};

// ---------------------------------------------------------------------------
// raw TOML shapes (deny_unknown_fields = the unknown-key startup Err)
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct RawConfig {
    pub(super) version: u32,
    pub(super) env: RawEnv,
    pub(super) instrument: Option<RawInstrument>,
    pub(super) data: RawData,
    // Other subsystems' domains share the same file (config.example.toml
    // header: "each subsystem reads only its own domains and ignores the
    // rest" — fetch-tushare reads [tushare]/[paths], the mine layer reads
    // [mine]). Accepted and ignored here; a genuinely unknown domain still
    // fails closed via deny_unknown_fields (cr-062: from_config previously
    // rejected the stock `alfars init` template wholesale).
    // Underscore-prefixed + renamed: the values are accepted (so serde
    // tolerates the domains) and intentionally never read.
    #[serde(rename = "tushare")]
    pub(super) _tushare: Option<RawTushareIgnored>,
    #[serde(rename = "akshare")]
    pub(super) _akshare: Option<toml::Value>,
    #[serde(rename = "paths")]
    pub(super) _paths: Option<RawPathsIgnored>,
    #[serde(rename = "mine")]
    pub(super) _mine: Option<toml::Value>,
    #[serde(rename = "factor_warehouse")]
    pub(super) _factor_warehouse: Option<toml::Value>,
    #[serde(rename = "distributed_research")]
    pub(super) _distributed_research: Option<toml::Value>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct RawTushareIgnored {
    #[serde(rename = "endpoint")]
    pub(super) _endpoint: Option<String>,
    #[serde(rename = "token")]
    pub(super) _token: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct RawPathsIgnored {
    #[serde(rename = "save_dir")]
    pub(super) _save_dir: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct RawEnv {
    pub(super) scope: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct RawInstrument {
    pub(super) master_source: Option<String>,
    /// Auto-registration policy: the supply
    /// accepts BOTH forms under one key — array-of-tables (symbol +
    /// asset_class each) and the batch flat array `symbols = ["...", ...]`
    /// (equity assumed). Mixed lists are rejected by the untagged enum.
    #[serde(default, deserialize_with = "deserialize_symbols")]
    pub(super) symbols: Vec<InstrumentSymbol>,
}

#[derive(Deserialize)]
#[serde(untagged)]
pub(super) enum RawSymbolEntry {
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
pub(super) struct RawSymbol {
    pub(super) symbol: String,
    /// AssetClass lowercase serde form (types.rs `AssetClass` serde rename).
    pub(super) asset_class: AssetClass,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct RawData {
    #[serde(default)]
    pub(super) calendar_source: Option<String>,
    #[serde(default)]
    pub(super) routes: BTreeMap<String, String>,
    #[serde(default)]
    pub(super) market_inputs: Vec<RawMarketInputBinding>,
    #[serde(default)]
    pub(super) sources: Vec<RawSource>,
    #[serde(default)]
    pub(super) datasets: Vec<RawDataset>,
    #[serde(default)]
    pub(super) composites: Vec<RawComposite>,
    #[serde(default)]
    pub(super) rule_catalogs: Vec<RawRuleCatalog>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct RawRuleCatalog {
    pub(super) name: String,
    pub(super) root: String,
    pub(super) format: String,
    pub(super) relative_path: String,
    #[serde(default)]
    pub(super) documents: Vec<RawRuleDocument>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct RawRuleDocument {
    pub(super) url: String,
    pub(super) sha256: String,
    pub(super) relative_path: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct RawMarketInputBinding {
    pub(super) market: String,
    pub(super) frequency: String,
    pub(super) dataset: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct RawSource {
    pub(super) name: String,
    pub(super) kind: String,
    pub(super) transport: String,
    #[serde(default)]
    pub(super) params: HashMap<String, String>,
    #[serde(default)]
    pub(super) rename: BTreeMap<String, String>,
    #[serde(default)]
    pub(super) derive: Vec<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct RawDataset {
    pub(super) name: String,
    pub(super) source: String,
    pub(super) frequency: String,
    #[serde(default)]
    pub(super) partition_keys: Vec<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct RawComposite {
    pub(super) name: String,
    pub(super) frequency: String,
    pub(super) rule_version: String,
    pub(super) fields: BTreeMap<String, String>,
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

/// Physical source kind (closed vocabulary: clickhouse | parquet | csv | tushare | akshare).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceKind {
    ClickHouse,
    Parquet,
    Csv,
    Tushare,
    AkShare,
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
    pub(super) fn catalog_label(self) -> &'static str {
        match self {
            Self::Bar(frequency) => catalog_frequency_label(frequency),
            Self::Tick => "tick",
        }
    }

    pub(super) fn descriptor_frequency(self) -> Frequency {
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
    pub(super) market: String,
    pub(super) frequency: Frequency,
    pub(super) dataset: String,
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

pub(super) fn config_err(reason: impl Into<String>) -> DataError {
    DataError::Internal {
        reason: reason.into(),
    }
}

pub(super) fn validate_relative_path(value: &str, label: &str) -> Result<(), DataError> {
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
