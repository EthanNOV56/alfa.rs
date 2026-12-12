//! Fail-closed TOML startup-configuration parser and bounded `O_NOFOLLOW` file loader (L1).

use std::collections::HashSet;
use std::path::Path;

use alfars_core::time::Frequency;

use crate::schema::canonical::frequency_from_catalog_label;
use crate::schema::types::{Capability, DataError};
use crate::storage::sources::AkShareProduct;
use crate::storage::sources::tushare::source::TushareProduct;

use super::raw::{
    CompositeDecl, DatasetDecl, DatasetFamily, MarketInputBinding, RawConfig, RuleCatalogBinding,
    RuleDocumentBinding, SourceDecl, SourceKind, StartupConfig, config_err, credential_like_key,
    validate_relative_path,
};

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
            "akshare" => SourceKind::AkShare,
            other => {
                return Err(config_err(format!(
                    "unknown source kind {other:?} (closed vocabulary: clickhouse|parquet|csv|tushare|akshare)"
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
            SourceKind::Parquet | SourceKind::Csv | SourceKind::Tushare | SourceKind::AkShare => {
                Capability::FileScan
            }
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
            SourceKind::AkShare => &["root", "product"],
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
        if kind == SourceKind::AkShare {
            let ak_product = match source.params.get("product").map(String::as_str) {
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
            const AKSHARE_RENAME: [(&str, &str); 16] = [
                ("ts_code", "symbol"),
                ("trade_date", "trade_date"),
                ("open", "open"),
                ("high", "high"),
                ("low", "low"),
                ("close", "close"),
                ("prev_close", "prev_close"),
                ("volume", "volume"),
                ("amount", "amount"),
                ("adj_factor", "adj_factor"),
                ("turnover_rate", "turnover_rate"),
                ("vwap", "vwap"),
                ("pe_ttm", "pe_ttm"),
                ("pb", "pb"),
                ("total_mv", "total_mv"),
                ("circ_mv", "circ_mv"),
            ];
            for (physical, canonical) in &source.rename {
                if !AKSHARE_RENAME.contains(&(physical.as_str(), canonical.as_str())) {
                    return Err(config_err(format!(
                        "source {:?}: unsupported AkShare mapping {physical:?} -> {canonical:?}",
                        source.name
                    )));
                }
                if ak_product != AkShareProduct::Stock
                    && matches!(physical.as_str(), "pe_ttm" | "pb" | "total_mv" | "circ_mv")
                {
                    return Err(config_err(format!(
                        "source {:?}: valuation field {physical:?} is only supported for akshare product \"stock\"",
                        source.name
                    )));
                }
            }
        }
        if !matches!(kind, SourceKind::Tushare | SourceKind::AkShare) && !source.derive.is_empty() {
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
            if field == "vwap" {
                let vol_phys = match kind {
                    SourceKind::Tushare => "vol",
                    SourceKind::AkShare => "volume",
                    _ => "",
                };
                if !matches!(source.rename.get(vol_phys), Some(target) if target == "volume")
                    || !matches!(source.rename.get("amount"), Some(target) if target == "amount")
                {
                    return Err(config_err(format!(
                        "source {:?}: derive=\"vwap\" requires {vol_phys} -> volume and amount -> amount mappings",
                        source.name
                    )));
                }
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
            && catalog != crate::storage::sources::tushare::code_change::BUILTIN_CN_ASHARE_V1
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
