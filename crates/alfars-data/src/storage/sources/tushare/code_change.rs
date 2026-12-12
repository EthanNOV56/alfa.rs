//! CR-203: generalized, data-driven security code-change catalog for TuShare sources.
//!
//! Orthogonal to the legacy closed two-issuer `security_code_history` (CR-179/CR-184):
//! supports arbitrary issuers and multi-hop rename chains from a validated CSV catalog
//! (built-in `cn_ashare_v1` or an external file path), fails closed on conflicts or
//! post-effective fallback, and does not restrict ordinary `Pool` reads.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::sync::Arc;

use sha2::{Digest, Sha256};

use crate::DataError;
use alfars_core::time::Date;

pub const BUILTIN_CN_ASHARE_V1: &str = "cn_ashare_v1";
const BUILTIN_CN_ASHARE_V1_CSV: &str =
    include_str!("../../../../../../assets/rules/security_code_changes/cn_code_changes.csv");
const EXPECTED_HEADER: &str = "canonical_symbol,previous_symbol,effective_date,note";
const MAX_CATALOG_BYTES: u64 = 1024 * 1024;
const MAX_SYMBOL_BYTES: usize = 16;

#[derive(Debug, Clone, PartialEq, Eq)]
struct CodeChangeEntry {
    previous_symbol: String,
    effective_ymd: i64,
}

#[derive(Debug, Clone)]
pub struct CodeChangeCatalog {
    /// Terminal canonical symbol -> historical entries ordered by
    /// `(effective_ymd DESC, previous_symbol ASC)` so most-recent aliases
    /// appear first when resolving pre-effective dates.
    by_canonical: BTreeMap<String, Vec<CodeChangeEntry>>,
    /// Direct or chained `previous_symbol` -> `(terminal_canonical, effective_ymd)`.
    previous_to_canonical: BTreeMap<String, (String, i64)>,
    content_sha256: String,
}

fn catalog_error(detail: impl std::fmt::Display) -> DataError {
    DataError::Contract {
        detail: format!("code change catalog: {detail}"),
    }
}

fn validate_symbol(value: &str, role: &str, line_no: usize) -> Result<(), DataError> {
    if value.is_empty()
        || value.len() > MAX_SYMBOL_BYTES
        || !value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'_' || b == b'-')
    {
        return Err(catalog_error(format!(
            "line {line_no}: invalid {role} {value:?}"
        )));
    }
    Ok(())
}

fn parse_effective_date(value: &str, line_no: usize) -> Result<(Date, i64), DataError> {
    if value.len() != 8 || !value.bytes().all(|b| b.is_ascii_digit()) {
        return Err(catalog_error(format!(
            "line {line_no}: invalid effective_date {value:?} (expected YYYYMMDD)"
        )));
    }
    let ymd = value.parse::<i64>().map_err(|error| {
        catalog_error(format!("line {line_no}: invalid effective_date: {error}"))
    })?;
    let year = (ymd / 10_000) as i32;
    let month = ((ymd / 100) % 100) as u8;
    let day = (ymd % 100) as u8;
    let date = Date::from_civil(year, month, day).ok_or_else(|| {
        catalog_error(format!(
            "line {line_no}: out-of-range civil effective_date {value:?}"
        ))
    })?;
    Ok((date, ymd))
}

impl CodeChangeCatalog {
    pub fn load(spec: &str) -> Result<Arc<Self>, DataError> {
        if spec == BUILTIN_CN_ASHARE_V1 {
            return Self::parse_csv(BUILTIN_CN_ASHARE_V1_CSV.as_bytes()).map(Arc::new);
        }
        let path = Path::new(spec);
        let meta = std::fs::symlink_metadata(path)
            .map_err(|error| catalog_error(format!("cannot stat {}: {error}", path.display())))?;
        if meta.file_type().is_symlink() || !meta.is_file() {
            return Err(catalog_error(format!(
                "{} must be a regular non-symlink file",
                path.display()
            )));
        }
        if meta.len() == 0 || meta.len() > MAX_CATALOG_BYTES {
            return Err(DataError::ResourceLimit {
                detail: format!(
                    "code change catalog {} size {} bytes is outside 1..={MAX_CATALOG_BYTES}",
                    path.display(),
                    meta.len()
                ),
            });
        }
        let file = File::open(path)
            .map_err(|error| catalog_error(format!("cannot open {}: {error}", path.display())))?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(meta.len() as usize)
            .map_err(|_| DataError::ResourceLimit {
                detail: "code change catalog allocation failed".into(),
            })?;
        file.take(MAX_CATALOG_BYTES + 1)
            .read_to_end(&mut bytes)
            .map_err(|error| catalog_error(format!("cannot read {}: {error}", path.display())))?;
        if bytes.len() as u64 != meta.len() {
            return Err(catalog_error(format!(
                "{} changed while reading",
                path.display()
            )));
        }
        Self::parse_csv(&bytes).map(Arc::new)
    }

    pub fn parse_csv(bytes: &[u8]) -> Result<Self, DataError> {
        let text = std::str::from_utf8(bytes)
            .map_err(|error| catalog_error(format!("invalid UTF-8: {error}")))?;
        let mut lines = text.lines().enumerate();
        let Some((_, header)) = lines.next() else {
            return Err(catalog_error("catalog is empty"));
        };
        if header.trim_end_matches('\r') != EXPECTED_HEADER {
            return Err(catalog_error(format!(
                "unexpected CSV header {:?} (expected {:?})",
                header.trim_end_matches('\r'),
                EXPECTED_HEADER
            )));
        }

        // Direct edges: previous_symbol -> (direct_canonical, effective_ymd).
        let mut direct: BTreeMap<String, (String, i64)> = BTreeMap::new();
        for (idx, raw_line) in lines {
            let line_no = idx + 1;
            let line = raw_line.trim_end_matches('\r');
            if line.trim().is_empty() {
                continue;
            }
            let parts: Vec<&str> = line.splitn(4, ',').collect();
            if parts.len() != 4 {
                return Err(catalog_error(format!(
                    "line {line_no}: expected 4 comma-separated columns"
                )));
            }
            let canonical = parts[0];
            let previous = parts[1];
            let effective_raw = parts[2];
            validate_symbol(canonical, "canonical_symbol", line_no)?;
            validate_symbol(previous, "previous_symbol", line_no)?;
            if canonical == previous {
                return Err(catalog_error(format!(
                    "line {line_no}: canonical_symbol and previous_symbol are identical ({canonical})"
                )));
            }
            let (_, effective_ymd) = parse_effective_date(effective_raw, line_no)?;
            if direct
                .insert(previous.to_owned(), (canonical.to_owned(), effective_ymd))
                .is_some()
            {
                return Err(catalog_error(format!(
                    "line {line_no}: duplicate previous_symbol {previous:?}"
                )));
            }
        }

        // Resolve multi-hop rename chains (A -> B @ d1, B -> C @ d2) to terminal canonical
        // symbols, rejecting cycles and non-increasing effective dates along any chain.
        let mut by_canonical: BTreeMap<String, Vec<CodeChangeEntry>> = BTreeMap::new();
        let mut previous_to_canonical: BTreeMap<String, (String, i64)> = BTreeMap::new();

        for (prev, (first_next, first_ymd)) in &direct {
            let mut visited = BTreeSet::new();
            visited.insert(prev.as_str());
            let mut cur_target = first_next.as_str();
            let mut prev_ymd = *first_ymd;
            while let Some((next_target, next_ymd)) = direct.get(cur_target) {
                if !visited.insert(cur_target) {
                    return Err(catalog_error(format!(
                        "rename cycle detected involving {cur_target:?}"
                    )));
                }
                if *next_ymd <= prev_ymd {
                    return Err(catalog_error(format!(
                        "chained rename dates must strictly increase ({prev} -> {cur_target} @ {prev_ymd}, then -> {next_target} @ {next_ymd})"
                    )));
                }
                prev_ymd = *next_ymd;
                cur_target = next_target.as_str();
            }
            if !visited.insert(cur_target) {
                return Err(catalog_error(format!(
                    "rename cycle detected involving {cur_target:?}"
                )));
            }
            let terminal = cur_target.to_owned();
            previous_to_canonical.insert(prev.clone(), (terminal.clone(), *first_ymd));
            by_canonical
                .entry(terminal)
                .or_default()
                .push(CodeChangeEntry {
                    previous_symbol: prev.clone(),
                    effective_ymd: *first_ymd,
                });
        }

        for entries in by_canonical.values_mut() {
            entries.sort_by(|a, b| {
                b.effective_ymd
                    .cmp(&a.effective_ymd)
                    .then_with(|| a.previous_symbol.cmp(&b.previous_symbol))
            });
        }

        let content_sha256 = format!("{:x}", Sha256::digest(bytes));
        Ok(Self {
            by_canonical,
            previous_to_canonical,
            content_sha256,
        })
    }

    pub fn content_sha256(&self) -> &str {
        &self.content_sha256
    }

    pub fn is_previous_symbol(&self, symbol: &str) -> bool {
        self.previous_to_canonical.contains_key(symbol)
    }

    pub fn is_canonical_symbol(&self, symbol: &str) -> bool {
        self.by_canonical.contains_key(symbol)
    }

    /// Map any historical previous code to its terminal canonical code.
    pub fn canonical_symbol<'a>(&'a self, symbol: &'a str) -> &'a str {
        self.previous_to_canonical
            .get(symbol)
            .map_or(symbol, |(canonical, _)| canonical.as_str())
    }

    /// If `symbol` is a previous code strictly before its `effective_ymd` on `ymd`,
    /// returns its terminal canonical symbol; returns `None` on/after `effective_ymd`
    /// or for ordinary symbols.
    pub fn fallback_target(&self, symbol: &str, ymd: i64) -> Option<&str> {
        let (canonical, effective_ymd) = self.previous_to_canonical.get(symbol)?;
        (ymd < *effective_ymd).then_some(canonical.as_str())
    }

    /// All historical previous codes ever mapped to `canonical` (most recent first).
    pub fn all_previous_symbols(&self, canonical: &str) -> Vec<&str> {
        let Some(entries) = self.by_canonical.get(canonical) else {
            return Vec::new();
        };
        entries
            .iter()
            .map(|entry| entry.previous_symbol.as_str())
            .collect()
    }

    /// CR-203 `adj_factor` cross-code continuity guard.
    ///
    /// Triggered whenever a canonical symbol's `adj_factor` source transitions
    /// between a pre-effective previous-code fallback and the canonical series
    /// across adjacent trading sessions. Verifies that the backward-adjusted
    /// close-to-pre_close continuity identity
    /// `(curr_pre_close * curr_adj) / (prev_close * prev_adj) ≈ 1.0` holds
    /// within vendor rounding tolerance (`5e-3`), failing closed on any
    /// implicit adjustment-base jump.
    pub fn verify_adj_factor_transition_continuity(
        prev_close: Option<f64>,
        prev_adj: Option<f64>,
        curr_pre_close: Option<f64>,
        curr_adj: Option<f64>,
        context: &str,
    ) -> Result<(), DataError> {
        const MAX_REL_DRIFT: f64 = 5e-3;
        let (Some(prev_adj), Some(curr_adj)) = (prev_adj, curr_adj) else {
            return Ok(());
        };
        if !prev_adj.is_finite() || prev_adj <= 0.0 || !curr_adj.is_finite() || curr_adj <= 0.0 {
            return Err(catalog_error(format!(
                "non-positive or non-finite adj_factor across code-change transition for {context}: prev={prev_adj}, curr={curr_adj}"
            )));
        }
        if let (Some(prev_close), Some(curr_pre_close)) = (prev_close, curr_pre_close)
            && prev_close.is_finite()
            && prev_close > 0.0
            && curr_pre_close.is_finite()
            && curr_pre_close > 0.0
        {
            let ratio = (curr_pre_close * curr_adj) / (prev_close * prev_adj);
            if !ratio.is_finite() || (ratio - 1.0).abs() > MAX_REL_DRIFT {
                return Err(catalog_error(format!(
                    "adj_factor scale continuity violation across code-change transition for {context}: prev_close={prev_close}, prev_adj={prev_adj}, curr_pre_close={curr_pre_close}, curr_adj={curr_adj}, ratio={ratio:.6}"
                )));
            }
        }
        Ok(())
    }

    /// Historical alias codes valid strictly before their `effective_date` on `ymd`.
    /// Ordered most-recent first (supporting multi-hop rename chains).
    pub fn active_previous_symbols(&self, canonical: &str, ymd: i64) -> Vec<&str> {
        let Some(entries) = self.by_canonical.get(canonical) else {
            return Vec::new();
        };
        entries
            .iter()
            .filter(|entry| ymd < entry.effective_ymd)
            .map(|entry| entry.previous_symbol.as_str())
            .collect()
    }

    /// Build the set of `ts_code` keys to scan from `stk_limit` on date `ymd`.
    /// Fails closed if the requested symbol axis simultaneously carries a retired
    /// `previous_symbol` alongside its `canonical_symbol`.
    pub fn limit_query_symbols<'a>(
        &self,
        symbols: &'a BTreeSet<String>,
        ymd: i64,
    ) -> Result<Cow<'a, BTreeSet<String>>, DataError> {
        let mut extra = Vec::new();
        for symbol in symbols {
            if let Some((canonical, _)) = self.previous_to_canonical.get(symbol)
                && symbols.contains(canonical)
            {
                return Err(catalog_error(format!(
                    "axis contains both retired code {symbol} and canonical code {canonical}"
                )));
            }
            for prev in self.active_previous_symbols(symbol, ymd) {
                if !symbols.contains(prev) {
                    extra.push(prev.to_owned());
                }
            }
        }
        if extra.is_empty() {
            return Ok(Cow::Borrowed(symbols));
        }
        let mut expanded = symbols.clone();
        expanded.extend(extra);
        Ok(Cow::Owned(expanded))
    }

    /// Resolve a raw `stk_limit` observation map back to the requested canonical axis.
    ///
    /// Rules (CR-203):
    /// - On or after `effective_date`: only `canonical_symbol` is admitted (no fallback).
    /// - Strictly before `effective_date`:
    ///   - Canonical present + previous absent -> use canonical.
    ///   - Canonical absent + previous present -> fall back to previous on the same date.
    ///   - Both present -> require exact equality (`PartialEq`); mismatch fails closed.
    ///   - Neither present -> leave absent so downstream Delisted / full-day Suspended /
    ///     OutsideParticipation / fail-closed missing-limit gates apply unchanged.
    pub fn resolve_limit_map<T: PartialEq + Clone>(
        &self,
        mut raw: BTreeMap<String, T>,
        symbols: &BTreeSet<String>,
        ymd: i64,
        ymd_str: &str,
    ) -> Result<BTreeMap<String, T>, DataError> {
        let mut resolved = BTreeMap::new();
        for symbol in symbols {
            let mut chosen = raw.remove(symbol);
            let aliases = self.active_previous_symbols(symbol, ymd);
            for prev in aliases {
                let Some(alias_val) = raw.remove(prev) else {
                    continue;
                };
                if let Some(existing) = &chosen {
                    if existing != &alias_val {
                        return Err(catalog_error(format!(
                            "conflicting stk_limit observations for {symbol} and alias {prev} on {ymd_str}"
                        )));
                    }
                } else {
                    chosen = Some(alias_val);
                }
            }
            if let Some(obs) = chosen {
                resolved.insert(symbol.clone(), obs);
            }
        }
        Ok(resolved)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_cn_ashare_v1_loads_all_three_issuers() {
        let cat = CodeChangeCatalog::load(BUILTIN_CN_ASHARE_V1).expect("builtin catalog");
        assert_eq!(cat.content_sha256().len(), 64);
        assert!(cat.is_previous_symbol("000043.SZ"));
        assert!(cat.is_previous_symbol("000022.SZ"));
        assert!(cat.is_previous_symbol("300114.SZ"));
        assert!(!cat.is_previous_symbol("001914.SZ"));

        assert_eq!(
            cat.active_previous_symbols("001914.SZ", 20140701),
            vec!["000043.SZ"]
        );
        assert_eq!(
            cat.active_previous_symbols("001914.SZ", 20191215),
            vec!["000043.SZ"]
        );
        assert!(
            cat.active_previous_symbols("001914.SZ", 20191216)
                .is_empty()
        );

        assert_eq!(
            cat.active_previous_symbols("001872.SZ", 20181225),
            vec!["000022.SZ"]
        );
        assert!(
            cat.active_previous_symbols("001872.SZ", 20181226)
                .is_empty()
        );

        assert_eq!(
            cat.active_previous_symbols("302132.SZ", 20250216),
            vec!["300114.SZ"]
        );
        assert!(
            cat.active_previous_symbols("302132.SZ", 20250217)
                .is_empty()
        );
    }

    #[test]
    fn resolve_limit_map_handles_fallback_agreement_conflict_and_post_effective() {
        let cat = CodeChangeCatalog::load(BUILTIN_CN_ASHARE_V1).unwrap();
        let symbols: BTreeSet<String> = ["001914.SZ", "001872.SZ", "000001.SZ"]
            .into_iter()
            .map(str::to_owned)
            .collect();

        // Pre-effective: 001914.SZ falls back to 000043.SZ; 001872.SZ agrees with 000022.SZ.
        let query = cat.limit_query_symbols(&symbols, 20140701).unwrap();
        assert!(query.contains("000043.SZ"));
        assert!(query.contains("000022.SZ"));
        let raw = BTreeMap::from([
            ("000043.SZ".to_owned(), (530_u64, 434_u64)),
            ("001872.SZ".to_owned(), (1428, 1168)),
            ("000022.SZ".to_owned(), (1428, 1168)),
            ("000001.SZ".to_owned(), (1100, 900)),
        ]);
        let resolved = cat
            .resolve_limit_map(raw, &symbols, 20140701, "20140701")
            .unwrap();
        assert_eq!(resolved["001914.SZ"], (530, 434));
        assert_eq!(resolved["001872.SZ"], (1428, 1168));
        assert_eq!(resolved["000001.SZ"], (1100, 900));

        // Dual-row mismatch must fail closed.
        let conflict = BTreeMap::from([
            ("001872.SZ".to_owned(), (1428, 1168)),
            ("000022.SZ".to_owned(), (1429, 1168)),
        ]);
        let err = cat
            .resolve_limit_map(conflict, &symbols, 20140701, "20140701")
            .unwrap_err();
        assert!(err.to_string().contains("conflicting stk_limit"));

        // On/after effective_date: 000043.SZ must NOT supply 001914.SZ.
        let post_raw = BTreeMap::from([("000043.SZ".to_owned(), (2228, 1823))]);
        let post = cat
            .resolve_limit_map(post_raw, &symbols, 20191216, "20191216")
            .unwrap();
        assert!(!post.contains_key("001914.SZ"));
    }

    #[test]
    fn multi_hop_chain_and_validation_rejections() {
        let csv = concat!(
            "canonical_symbol,previous_symbol,effective_date,note\n",
            "000002.SZ,000001.SZ,20180101,first rename\n",
            "000003.SZ,000002.SZ,20200101,second rename\n",
        );
        let cat = CodeChangeCatalog::parse_csv(csv.as_bytes()).unwrap();
        assert_eq!(
            cat.active_previous_symbols("000003.SZ", 20170101),
            vec!["000002.SZ", "000001.SZ"]
        );
        assert_eq!(
            cat.active_previous_symbols("000003.SZ", 20190101),
            vec!["000002.SZ"]
        );
        assert!(
            cat.active_previous_symbols("000003.SZ", 20200101)
                .is_empty()
        );

        // Cycle must fail closed.
        let cycle = concat!(
            "canonical_symbol,previous_symbol,effective_date,note\n",
            "000002.SZ,000001.SZ,20180101,hop1\n",
            "000001.SZ,000002.SZ,20200101,hop2\n",
        );
        assert!(CodeChangeCatalog::parse_csv(cycle.as_bytes()).is_err());

        // Non-increasing chained dates must fail closed.
        let bad_order = concat!(
            "canonical_symbol,previous_symbol,effective_date,note\n",
            "000002.SZ,000001.SZ,20200101,hop1\n",
            "000003.SZ,000002.SZ,20190101,hop2\n",
        );
        assert!(CodeChangeCatalog::parse_csv(bad_order.as_bytes()).is_err());

        // Duplicate previous_symbol must fail closed.
        let dup = concat!(
            "canonical_symbol,previous_symbol,effective_date,note\n",
            "000002.SZ,000001.SZ,20180101,first\n",
            "000003.SZ,000001.SZ,20200101,second\n",
        );
        assert!(CodeChangeCatalog::parse_csv(dup.as_bytes()).is_err());

        // Self-mapping and invalid civil date must fail closed.
        let self_map = "canonical_symbol,previous_symbol,effective_date,note\n000001.SZ,000001.SZ,20180101,self\n";
        assert!(CodeChangeCatalog::parse_csv(self_map.as_bytes()).is_err());
        let bad_date = "canonical_symbol,previous_symbol,effective_date,note\n000002.SZ,000001.SZ,20180230,bad\n";
        assert!(CodeChangeCatalog::parse_csv(bad_date.as_bytes()).is_err());
        let bad_header = "canon,prev,date,note\n000002.SZ,000001.SZ,20180101,x\n";
        assert!(CodeChangeCatalog::parse_csv(bad_header.as_bytes()).is_err());

        // Axis containing both retired and canonical code must fail closed.
        let both_axis: BTreeSet<String> = ["000001.SZ", "000003.SZ"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        assert!(cat.limit_query_symbols(&both_axis, 20170101).is_err());
    }

    #[test]
    fn external_csv_file_loads_and_rejects_symlink() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("custom.csv");
        std::fs::write(
            &file,
            "canonical_symbol,previous_symbol,effective_date,note\n001914.SZ,000043.SZ,20191216,custom\n",
        )
        .unwrap();
        let loaded = CodeChangeCatalog::load(file.to_str().unwrap()).unwrap();
        assert_eq!(
            loaded.active_previous_symbols("001914.SZ", 20140701),
            vec!["000043.SZ"]
        );

        #[cfg(unix)]
        {
            let link = dir.path().join("link.csv");
            std::os::unix::fs::symlink(&file, &link).unwrap();
            assert!(CodeChangeCatalog::load(link.to_str().unwrap()).is_err());
        }
    }

    #[test]
    fn adj_factor_transition_continuity_guard_unit() {
        // Same price, tiny vendor rounding difference (8.333 -> 8.334 = 0.012%): passes.
        CodeChangeCatalog::verify_adj_factor_transition_continuity(
            Some(10.0),
            Some(8.333),
            Some(10.0),
            Some(8.334),
            "001914.SZ on 20191216",
        )
        .unwrap();

        // Ex-dividend corporate action: close=10.0 -> pre_close=9.5, adj 8.0 -> 8.42105: passes.
        CodeChangeCatalog::verify_adj_factor_transition_continuity(
            Some(10.0),
            Some(8.0),
            Some(9.5),
            Some(8.0 * 10.0 / 9.5),
            "001914.SZ ex-div",
        )
        .unwrap();

        // Implicit adjustment-base reset (adj jumps 8.333 -> 1.0 while pre_close == close): fails closed!
        let err = CodeChangeCatalog::verify_adj_factor_transition_continuity(
            Some(20.25),
            Some(8.333),
            Some(20.25),
            Some(1.0),
            "001914.SZ base reset",
        )
        .unwrap_err();
        assert!(err.to_string().contains("scale continuity violation"));

        // Non-positive adj_factor fails closed.
        assert!(
            CodeChangeCatalog::verify_adj_factor_transition_continuity(
                Some(20.25),
                Some(0.0),
                Some(20.25),
                Some(1.0),
                "zero adj",
            )
            .is_err()
        );
    }

    #[test]
    fn universe_and_tushare_source_five_table_code_change_catalog_real_data() {
        let root = crate::testkit::require_tushare_root(
            "universe_and_tushare_source_five_table_code_change_catalog_real_data",
        );
        let cat = CodeChangeCatalog::load(BUILTIN_CN_ASHARE_V1).unwrap();

        // 1. UniverseLake with CodeChangeCatalog deduplicates retired codes even WITHOUT listed_lt.
        let lake =
            crate::storage::sources::tushare::universe::UniverseLake::from_root(root.clone())
                .with_code_change_catalog(Some(cat));
        let day = Date::from_civil(2014, 7, 1).unwrap();
        let members = lake
            .members("free_cap_top(4000)", &[], day)
            .expect("members on 20140701 without listed_lt");
        assert!(members.iter().any(|s| s == "001914.SZ"));
        assert!(members.iter().any(|s| s == "001872.SZ"));
        assert!(members.iter().any(|s| s == "302132.SZ"));
        assert!(!members.iter().any(|s| s == "000043.SZ"));
        assert!(!members.iter().any(|s| s == "000022.SZ"));
        assert!(!members.iter().any(|s| s == "300114.SZ"));

        // 2. TushareHiveSource with CodeChangeCatalog selects canonical daily/daily_basic/adj_factor
        //    (preserving 4dp canonical dv_ratio and excluding retired previous codes).
        let toml_text = format!(
            r#"version = 1
[env]
scope = "research"
[data]
calendar_source = "tushare_daily"
[data.routes]
"1d" = "stock_daily"
[[data.sources]]
name = "tushare_daily"
kind = "tushare"
transport = "FileScan"
params = {{ root = '{}', code_change_catalog = 'cn_ashare_v1' }}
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
dv_ratio = "dv_ratio"
[[data.datasets]]
name = "stock_daily"
source = "tushare_daily"
frequency = "1d"
"#,
            root.display()
        );
        let cfg = crate::parse_config(&toml_text).unwrap();
        let mut env = crate::assemble(&cfg).unwrap();
        let source = env.sources[0].1;
        let dataset = env.datasets[0].1;
        let master = crate::Master::new(&env.archive, &env.registry);
        let pool = env.pool(&master);
        let window = alfars_core::time::DateRange::new(day, day).unwrap();
        env.feed
            .sync(
                &pool,
                &source,
                &dataset,
                crate::SyncMode::FullBaseline,
                Some(window),
            )
            .expect("sync real tushare with cn_ashare_v1");

        // Retired codes must NOT appear in the synced Pool.
        let prev_id = crate::storage::sources::stable_instrument_id("000043.SZ");
        let canon_id = crate::storage::sources::stable_instrument_id("001914.SZ");
        let ctx = alfars_core::time::VisibilityCtx::Prod(alfars_core::time::ProdCtx);
        let cols = [crate::FieldName::new("close")];
        let prev_rows = pool
            .slice(&ctx, &dataset, prev_id, window, &cols)
            .expect("slice previous");
        assert!(
            prev_rows.rows.is_empty(),
            "retired 000043.SZ must be excluded"
        );
        let canon_rows = pool
            .slice(&ctx, &dataset, canon_id, window, &cols)
            .expect("slice canonical");
        assert_eq!(canon_rows.rows.len(), 1);
    }

    #[test]
    fn tushare_source_fallback_and_adj_continuity_guard_isolated_hive() {
        use arrow::array::{Float64Array, RecordBatch, StringArray};
        use arrow::datatypes::{DataType, Field, Schema};
        use parquet::arrow::ArrowWriter;

        fn write_parquet(path: &Path, batch: &RecordBatch) {
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            let file = std::fs::File::create(path).unwrap();
            let mut writer = ArrowWriter::try_new(file, batch.schema(), None).unwrap();
            writer.write(batch).unwrap();
            writer.close().unwrap();
        }

        fn build_hive(dir: &Path, prev_adj_20191213: f64) {
            let hive = dir.join("hive");
            // Minimal _fetch_state.json for trade_cal, stock_basic, daily, adj_factor.
            let state = serde_json::json!({
                "tables": {
                    "trade_cal": { "last_observed_at": "20261122T065522794435777Z", "pending": false },
                    "stock_basic": { "last_observed_at": "20261122T065522794435777Z", "pending": false },
                    "daily": { "last_observed_at": "20261122T065522794435777Z", "pending": false },
                    "adj_factor": { "last_observed_at": "20261122T065522794435777Z", "pending": false }
                }
            });
            std::fs::write(
                dir.join("_fetch_state.json"),
                serde_json::to_string(&state).unwrap(),
            )
            .unwrap();

            // stock_basic: canonical 001914.SZ.
            let sb_schema = Arc::new(Schema::new(vec![
                Field::new("ts_code", DataType::Utf8, false),
                Field::new("list_date", DataType::Utf8, false),
            ]));
            let sb_batch = RecordBatch::try_new(
                sb_schema,
                vec![
                    Arc::new(StringArray::from(vec!["001914.SZ"])),
                    Arc::new(StringArray::from(vec!["19940928"])),
                ],
            )
            .unwrap();
            write_parquet(&hive.join("stock_basic/stock_basic.parquet"), &sb_batch);

            // trade_cal: 20191213 and 20191216 open.
            let cal_schema = Arc::new(Schema::new(vec![
                Field::new("cal_date", DataType::Utf8, false),
                Field::new("is_open", DataType::Float64, false),
            ]));
            let cal_batch = RecordBatch::try_new(
                cal_schema,
                vec![
                    Arc::new(StringArray::from(vec!["20191213", "20191216"])),
                    Arc::new(Float64Array::from(vec![1.0, 1.0])),
                ],
            )
            .unwrap();
            write_parquet(&hive.join("trade_cal/trade_cal.parquet"), &cal_batch);

            // daily & adj_factor on 20191213: ONLY previous code 000043.SZ exists (001914.SZ absent!).
            let daily_schema = Arc::new(Schema::new(vec![
                Field::new("ts_code", DataType::Utf8, false),
                Field::new("open", DataType::Float64, true),
                Field::new("high", DataType::Float64, true),
                Field::new("low", DataType::Float64, true),
                Field::new("close", DataType::Float64, true),
                Field::new("pre_close", DataType::Float64, true),
                Field::new("vol", DataType::Float64, true),
                Field::new("amount", DataType::Float64, true),
            ]));
            let adj_schema = Arc::new(Schema::new(vec![
                Field::new("ts_code", DataType::Utf8, false),
                Field::new("adj_factor", DataType::Float64, true),
            ]));

            let d13 = RecordBatch::try_new(
                daily_schema.clone(),
                vec![
                    Arc::new(StringArray::from(vec!["000043.SZ"])),
                    Arc::new(Float64Array::from(vec![19.91])),
                    Arc::new(Float64Array::from(vec![20.49])),
                    Arc::new(Float64Array::from(vec![19.71])),
                    Arc::new(Float64Array::from(vec![20.25])),
                    Arc::new(Float64Array::from(vec![19.86])),
                    Arc::new(Float64Array::from(vec![70969.4])),
                    Arc::new(Float64Array::from(vec![142983.766])),
                ],
            )
            .unwrap();
            write_parquet(
                &hive.join("daily/trade_date=20191213/20191213.parquet"),
                &d13,
            );

            let a13 = RecordBatch::try_new(
                adj_schema.clone(),
                vec![
                    Arc::new(StringArray::from(vec!["000043.SZ"])),
                    Arc::new(Float64Array::from(vec![prev_adj_20191213])),
                ],
            )
            .unwrap();
            write_parquet(
                &hive.join("adj_factor/trade_date=20191213/20191213.parquet"),
                &a13,
            );

            // daily & adj_factor on 20191216 (effective_date): canonical 001914.SZ exists.
            let d16 = RecordBatch::try_new(
                daily_schema,
                vec![
                    Arc::new(StringArray::from(vec!["001914.SZ"])),
                    Arc::new(Float64Array::from(vec![20.27])),
                    Arc::new(Float64Array::from(vec![20.28])),
                    Arc::new(Float64Array::from(vec![18.29])),
                    Arc::new(Float64Array::from(vec![19.26])),
                    Arc::new(Float64Array::from(vec![20.25])),
                    Arc::new(Float64Array::from(vec![115301.68])),
                    Arc::new(Float64Array::from(vec![221928.745])),
                ],
            )
            .unwrap();
            write_parquet(
                &hive.join("daily/trade_date=20191216/20191216.parquet"),
                &d16,
            );

            let a16 = RecordBatch::try_new(
                adj_schema,
                vec![
                    Arc::new(StringArray::from(vec!["001914.SZ"])),
                    Arc::new(Float64Array::from(vec![8.334])),
                ],
            )
            .unwrap();
            write_parquet(
                &hive.join("adj_factor/trade_date=20191216/20191216.parquet"),
                &a16,
            );
        }

        fn sync_window(dir: &Path) -> Result<usize, DataError> {
            let toml_text = format!(
                r#"version = 1
[env]
scope = "research"
[data]
calendar_source = "tushare_daily"
[data.routes]
"1d" = "stock_daily"
[[data.sources]]
name = "tushare_daily"
kind = "tushare"
transport = "FileScan"
params = {{ root = '{}', code_change_catalog = 'cn_ashare_v1' }}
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
name = "stock_daily"
source = "tushare_daily"
frequency = "1d"
"#,
                dir.display()
            );
            let cfg = crate::parse_config(&toml_text)?;
            let mut env = crate::assemble(&cfg)?;
            let source = env.sources[0].1;
            let dataset = env.datasets[0].1;
            let master = crate::Master::new(&env.archive, &env.registry);
            let pool = env.pool(&master);
            let window = alfars_core::time::DateRange::new(
                Date::from_civil(2019, 12, 13).unwrap(),
                Date::from_civil(2019, 12, 16).unwrap(),
            )
            .unwrap();
            env.feed.sync(
                &pool,
                &source,
                &dataset,
                crate::SyncMode::FullBaseline,
                Some(window),
            )?;
            let id = crate::storage::sources::stable_instrument_id("001914.SZ");
            let ctx = alfars_core::time::VisibilityCtx::Prod(alfars_core::time::ProdCtx);
            let cols = [crate::FieldName::new("close")];
            Ok(pool.slice(&ctx, &dataset, id, window, &cols)?.rows.len())
        }

        // Case A: continuous adj_factor (8.333 -> 8.334 across rename) succeeds and yields 2 bars!
        let ok_dir = tempfile::tempdir().unwrap();
        build_hive(ok_dir.path(), 8.333);
        let count = sync_window(ok_dir.path()).expect("continuous fallback transition must pass");
        assert_eq!(count, 2);

        // Case B: tampered adj_factor base reset (1.0 -> 8.334 with unchanged pre_close) fails closed!
        let bad_dir = tempfile::tempdir().unwrap();
        build_hive(bad_dir.path(), 1.0);
        let err = sync_window(bad_dir.path()).unwrap_err();
        assert!(
            err.to_string().contains("scale continuity violation"),
            "unexpected error: {err}"
        );
    }
}
