//! Declarative startup-configuration assembly (`assemble` & `from_config`) (L1).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

use alfars_core::time::Frequency;

use crate::feed::stream::Feed;
use crate::schema::canonical::catalog_frequency_label;
use crate::schema::gateway::Gateway;
use crate::schema::registry::{CompositeDatasetDecl, CompositeField, DatasetRegistry};
use crate::schema::types::*;
use crate::storage::archive::Archive;
use crate::storage::sources::tushare::source::{TushareHiveSource, TushareProduct};
use crate::storage::sources::{
    AkShareHiveSource, AkShareProduct, ClickHouseBatchSource, CsvFileSource, ParquetFileSource,
};
use crate::storage::store::Store;

use super::env::{
    AssembledDataEnv, assemble_q1_asof_schema_map, assemble_schema_map, default_contract,
    derive_dataset_contract, derive_q1_asof_dataset_contract, derive_q1_dataset_contract,
    derive_spec, derive_tick_dataset_contract, q1_caliber,
};
use super::parse::load_config;
use super::raw::{DatasetFamily, SourceKind, StartupConfig, config_err};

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
            let catalog = crate::storage::sources::tushare::code_change::CodeChangeCatalog::load(
                catalog_spec,
            )?;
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
        if !matches!(
            source.kind,
            SourceKind::Tushare | SourceKind::Parquet | SourceKind::AkShare
        ) {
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
            SourceKind::AkShare => {
                let root = source.params.get("root").ok_or_else(|| {
                    config_err(format!(
                        "akshare source {:?} requires params.root",
                        source.name
                    ))
                })?;
                let product = match source.params.get("product").map(String::as_str) {
                    None | Some("stock") => AkShareProduct::Stock,
                    Some("etf") => AkShareProduct::Etf,
                    Some("index") => AkShareProduct::Index,
                    Some("calendar") => AkShareProduct::Calendar,
                    Some(other) => {
                        return Err(config_err(format!(
                            "source {:?}: unsupported akshare product {other:?} (closed vocabulary: stock|etf|index|calendar)",
                            source.name
                        )));
                    }
                };
                let has_datasets = config.datasets.iter().any(|d| d.source == source.name);
                let mut source_impl = AkShareHiveSource::new(predicted, root)
                    .with_product(product)
                    .with_derived_fields(source.derive.iter().map(FieldName::new).collect())
                    .with_schema_map(schema_map);
                if has_datasets && product != AkShareProduct::Calendar {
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
