//! Read-only Tushare `_fetch_state.json` v2 schema, typed JSON accessors, and
//! retired Shenwan 2014 L2 taxonomy codes (ADR-008 / ADR-022 Stage 2).
//!
//! Write-side locking, atomic state merging, failure logging, and backup-listing
//! publication live strictly in L4 `alfars-cli`.

use anyhow::{Context, Result};
use serde_json::{Map, Value};
use std::collections::BTreeMap;
use std::path::Path;

/// Exact retired Tushare Shenwan 2014 L2 industry codes reviewed against the
/// published historical taxonomy. No prefix or name inference is performed.
pub const RETIRED_SW2014_L2_CODES: [&str; 11] = [
    "801031.SI",
    "801052.SI",
    "801061.SI",
    "801062.SI",
    "801071.SI",
    "801091.SI",
    "801121.SI",
    "801122.SI",
    "801201.SI",
    "801221.SI",
    "801224.SI",
];

/// Read-only snapshot of `_fetch_state.json` (version 2 layout).
#[derive(Debug, Clone, Default)]
pub struct FetchState {
    pub version: u32,
    pub tables: BTreeMap<String, Map<String, Value>>,
}

impl FetchState {
    /// Load `_fetch_state.json`. A missing file yields an empty v2 state; a
    /// present file is decoded fail-closed via [`Self::from_bytes`].
    pub fn load(path: &Path) -> Result<FetchState> {
        let bytes = match std::fs::read(path) {
            Ok(bytes) => bytes,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                return Ok(FetchState {
                    version: 2,
                    tables: BTreeMap::new(),
                });
            }
            Err(err) => {
                return Err(err)
                    .with_context(|| format!("state file {} unreadable", path.display()));
            }
        };
        Self::from_bytes(&bytes).with_context(|| format!("state file {} corrupt", path.display()))
    }

    /// Decode a `_fetch_state.json` payload from bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<FetchState> {
        let v: Value = serde_json::from_slice(bytes).context("fetch state is corrupt")?;
        let tables = v
            .get("tables")
            .and_then(|t| t.as_object())
            .map(|t| {
                t.iter()
                    .map(|(k, v)| (k.clone(), v.as_object().cloned().unwrap_or_default()))
                    .collect()
            })
            .unwrap_or_default();
        let version = v
            .get("version")
            .and_then(|x| x.as_u64())
            .and_then(|x| u32::try_from(x).ok())
            .unwrap_or(2);
        Ok(FetchState { version, tables })
    }
}

/// Read an optional UTF-8 string field from a table state entry.
pub fn get_str(m: &Map<String, Value>, k: &str) -> Option<String> {
    m.get(k).and_then(|v| v.as_str()).map(|s| s.to_string())
}

/// Read an optional unsigned integer field from a table state entry.
pub fn get_u64(m: &Map<String, Value>, k: &str) -> Option<u64> {
    m.get(k).and_then(|v| v.as_u64())
}

/// Read an optional boolean field from a table state entry.
pub fn get_bool(m: &Map<String, Value>, k: &str) -> Option<bool> {
    m.get(k).and_then(|v| v.as_bool())
}

/// Read a string-array field from a table state entry (missing/non-array -> empty).
pub fn get_str_list(m: &Map<String, Value>, k: &str) -> Vec<String> {
    m.get(k)
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|x| x.as_str())
                .map(|s| s.to_string())
                .collect()
        })
        .unwrap_or_default()
}

/// Clone the `instances` object map from an index-family table state entry.
pub fn instances(m: &Map<String, Value>) -> Map<String, Value> {
    m.get("instances")
        .and_then(|v| v.as_object())
        .cloned()
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn load_missing_returns_empty_v2_state() {
        let dir = tempfile::tempdir().unwrap();
        let state = FetchState::load(&dir.path().join("_fetch_state.json")).unwrap();
        assert_eq!(state.version, 2);
        assert!(state.tables.is_empty());
    }

    #[test]
    fn from_bytes_decodes_typed_getters_and_rejects_corrupt_json() {
        let raw = br#"{
            "version": 2,
            "tables": {
                "top_list": {
                    "kind": "date",
                    "rows_total": 123,
                    "daily_expected": true,
                    "trusted_empty_dates": ["20260101"],
                    "instances": {"000300.SH": {"merged_until": "20260813"}}
                }
            }
        }"#;
        let state = FetchState::from_bytes(raw).unwrap();
        assert_eq!(state.version, 2);
        let entry = state.tables.get("top_list").unwrap();
        assert_eq!(get_str(entry, "kind").as_deref(), Some("date"));
        assert_eq!(get_u64(entry, "rows_total"), Some(123));
        assert_eq!(get_bool(entry, "daily_expected"), Some(true));
        assert_eq!(get_str_list(entry, "trusted_empty_dates"), vec!["20260101"]);
        assert!(instances(entry).contains_key("000300.SH"));
        assert!(FetchState::from_bytes(b"{corrupt").is_err());
        assert_eq!(RETIRED_SW2014_L2_CODES.len(), 11);
    }
}
