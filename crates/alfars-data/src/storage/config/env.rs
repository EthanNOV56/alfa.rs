//! `AssembledDataEnv` container, in-memory constructor, and dataset contract/schema-map derivation (L1).

use std::collections::BTreeMap;
use std::sync::Arc;

use alfars_core::time::Frequency;

use crate::feed::pool::Pool;
use crate::feed::stream::Feed;
use crate::schema::canonical::CanonicalFieldCatalog;
use crate::schema::master::Master;
use crate::schema::registry::DatasetRegistry;
use crate::schema::types::*;
use crate::storage::archive::Archive;
use crate::storage::sources::tushare::code_change::CodeChangeCatalog;
use crate::storage::sources::tushare::source::TushareProduct;

use super::raw::{
    InstrumentSymbol, MarketInputBinding, RuleCatalogBinding, SourceDecl, config_err,
};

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
    pub(super) security_code_histories: BTreeMap<
        String,
        Arc<crate::storage::sources::tushare::security_code_history::SecurityCodeHistory>,
    >,
    pub(super) code_change_catalogs: BTreeMap<String, Arc<CodeChangeCatalog>>,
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
    pub(crate) source_roots: BTreeMap<String, String>,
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
            source_roots: init.source_roots,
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

    pub fn code_change_catalog(&self, source: &str) -> Option<&Arc<CodeChangeCatalog>> {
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
pub(super) fn q1_caliber() -> CaliberDecl {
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
pub(super) fn derive_spec(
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
pub(super) fn derive_tick_dataset_contract(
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
pub(super) fn derive_q1_dataset_contract<'a>(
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
pub(super) fn derive_q1_asof_dataset_contract<'a>(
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
pub(super) fn assemble_q1_asof_schema_map(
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
