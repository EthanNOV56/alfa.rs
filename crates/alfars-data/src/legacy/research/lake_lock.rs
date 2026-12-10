//! Fetch state (`_fetch_state.json` v2), run lock (`_fetch.lock`) and
//! failure log (`_failures.log`) — Python-compatible layout (design 08 v5.2
//! §3). All state writes are tmp + rename atomic.

use anyhow::{Context, Result};
use chrono::{Datelike, Local, NaiveDateTime, TimeZone};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;
use std::time::Duration;

struct FileUnlockGuard(std::fs::File);

impl Drop for FileUnlockGuard {
    fn drop(&mut self) {
        let _ = self.0.unlock();
    }
}

#[derive(Debug, Clone, Default)]
pub struct FetchState {
    pub version: u32,
    pub tables: BTreeMap<String, Map<String, Value>>,
    /// Tables mutated through `entry` in this process. `save` merges only
    /// these into the on-disk state so two per-table fetchers cannot clobber
    /// each other's entries.
    dirty: BTreeSet<String>,
}

impl FetchState {
    pub fn load(path: &Path) -> Result<FetchState> {
        if !path.exists() {
            return Ok(FetchState {
                version: 2,
                tables: BTreeMap::new(),
                dirty: BTreeSet::new(),
            });
        }
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("state file {} unreadable", path.display()))?;
        Self::from_bytes(text.as_bytes())
            .with_context(|| format!("state file {} corrupt", path.display()))
    }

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
        Ok(FetchState {
            version: v.get("version").and_then(|x| x.as_u64()).unwrap_or(2) as u32,
            tables,
            dirty: BTreeSet::new(),
        })
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("state directory {} unavailable", parent.display()))?;
        }
        // Serialize the read-merge-write across per-table fetchers. The lock is
        // held for the short merge+rename only, never for the fetch itself.
        let lock_path = path.with_file_name("_fetch_state.lock");
        let lock_file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(false)
            .open(&lock_path)
            .with_context(|| format!("cannot open state lock {}", lock_path.display()))?;
        let mut locked = false;
        for _ in 0..600 {
            match lock_file.try_lock() {
                Ok(()) => {
                    locked = true;
                    break;
                }
                Err(_) => std::thread::sleep(Duration::from_millis(10)),
            }
        }
        anyhow::ensure!(locked, "state lock {} is busy", lock_path.display());
        let _lock_guard = FileUnlockGuard(lock_file);

        let mut merged = FetchState::load(path)
            .with_context(|| format!("state file {} unreadable", path.display()))?;
        merged.version = merged.version.max(self.version);
        if self.dirty.is_empty() && !path.exists() {
            merged.tables = self.tables.clone();
        }
        for name in &self.dirty {
            if let Some(table) = self.tables.get(name) {
                merged.tables.insert(name.clone(), table.clone());
            }
        }
        let mut obj = Map::new();
        obj.insert("version".to_string(), Value::Number(merged.version.into()));
        let tables = merged
            .tables
            .iter()
            .map(|(k, v)| (k.clone(), Value::Object(v.clone())))
            .collect();
        obj.insert("tables".to_string(), Value::Object(tables));
        let text = serde_json::to_string_pretty(&Value::Object(obj))
            .context("state serialization failed")?;
        let tmp = path.with_extension(format!("json.tmp.{}", std::process::id()));
        std::fs::write(&tmp, format!("{text}\n"))
            .with_context(|| format!("state tmp write failed: {}", tmp.display()))?;
        std::fs::rename(&tmp, path)
            .with_context(|| format!("state atomic replace failed: {}", path.display()))?;
        Ok(())
    }

    pub fn entry(&mut self, name: &str) -> &mut Map<String, Value> {
        self.dirty.insert(name.to_string());
        self.tables.entry(name.to_string()).or_default()
    }
}

// ---------------------------------------------------------------------------
// typed helpers over a table state map (Python-compatible keys)
// ---------------------------------------------------------------------------

pub fn get_str(m: &Map<String, Value>, k: &str) -> Option<String> {
    m.get(k).and_then(|v| v.as_str()).map(|s| s.to_string())
}

pub fn get_u64(m: &Map<String, Value>, k: &str) -> Option<u64> {
    m.get(k).and_then(|v| v.as_u64())
}

pub fn get_bool(m: &Map<String, Value>, k: &str) -> Option<bool> {
    m.get(k).and_then(|v| v.as_bool())
}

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

pub fn set_str(m: &mut Map<String, Value>, k: &str, v: &str) {
    m.insert(k.to_string(), Value::String(v.to_string()));
}

pub fn set_u64(m: &mut Map<String, Value>, k: &str, v: u64) {
    m.insert(k.to_string(), Value::Number(v.into()));
}

pub fn set_bool(m: &mut Map<String, Value>, k: &str, v: bool) {
    m.insert(k.to_string(), Value::Bool(v));
}

pub fn set_str_list(m: &mut Map<String, Value>, k: &str, v: &[String]) {
    m.insert(
        k.to_string(),
        Value::Array(v.iter().map(|s| Value::String(s.clone())).collect()),
    );
}

pub fn instances_mut(m: &mut Map<String, Value>) -> &mut Map<String, Value> {
    m.entry("instances".to_string())
        .or_insert_with(|| Value::Object(Map::new()))
        .as_object_mut()
        .expect("instances must be an object")
}

pub fn instances(m: &Map<String, Value>) -> Map<String, Value> {
    m.get("instances")
        .and_then(|v| v.as_object())
        .cloned()
        .unwrap_or_default()
}

// ---------------------------------------------------------------------------
// lock + failures log
// ---------------------------------------------------------------------------

/// Non-blocking exclusive run lock (`_fetch.lock`). All fetch/migrate/
/// refresh entrypoints take it; `--health` never does. Uses std file
/// locking (stable since Rust 1.89) — no extra dependency.
pub struct FetchLock {
    file: std::fs::File,
    root: std::path::PathBuf,
}

impl FetchLock {
    pub fn retained_allocation_bytes(&self) -> Result<usize> {
        std::mem::size_of::<Self>()
            .checked_add(self.root.capacity())
            .ok_or_else(|| anyhow::anyhow!("source lease retained allocation overflow"))
    }

    pub fn acquire(save_dir: &Path) -> Result<FetchLock> {
        Self::acquire_file(save_dir, "_fetch.lock")
    }

    /// CR-201 follow-up: per-table lock, so disjoint table sets fetch
    /// concurrently (`index` vs `income`/`balancesheet`/...). The file name is
    /// `_fetch.<table>.lock`; overlapping table sets still conflict.
    pub fn acquire_table(save_dir: &Path, table: &str) -> Result<FetchLock> {
        anyhow::ensure!(
            !table.is_empty()
                && table
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_'),
            "invalid table lock name {table:?}"
        );
        Self::acquire_file(save_dir, &format!("_fetch.{table}.lock"))
    }

    fn acquire_file(save_dir: &Path, name: &str) -> Result<FetchLock> {
        std::fs::create_dir_all(save_dir)
            .with_context(|| format!("cannot create save dir {}", save_dir.display()))?;
        let path = save_dir.join(name);
        let file = std::fs::File::create(&path)
            .with_context(|| format!("cannot open lock file {}", path.display()))?;
        file.try_lock().map_err(|_| {
            anyhow::anyhow!(
                "another fetch/migrate process holds {}; exiting",
                path.display()
            )
        })?;
        let root = match std::fs::canonicalize(save_dir) {
            Ok(root) => root,
            Err(err) => {
                let _ = file.unlock();
                return Err(err.into());
            }
        };
        Ok(FetchLock { file, root })
    }

    pub fn ensure_root(&self, root: &Path) -> Result<()> {
        anyhow::ensure!(
            std::fs::canonicalize(root)? == self.root,
            "source lease belongs to another root"
        );
        Ok(())
    }
}

impl Drop for FetchLock {
    fn drop(&mut self) {
        let _ = self.file.unlock();
    }
}

/// A set of per-table run locks held for one command. Tables are sorted and
/// deduplicated before acquisition so two commands with overlapping sets
/// cannot deadlock; a busy table releases the already-acquired locks.
pub struct FetchLocks {
    _locks: Vec<FetchLock>,
}

impl FetchLocks {
    pub fn acquire(save_dir: &Path, tables: &[&str]) -> Result<FetchLocks> {
        let mut names: Vec<&str> = tables.to_vec();
        names.sort_unstable();
        names.dedup();
        let mut locks = Vec::with_capacity(names.len());
        for table in names {
            locks.push(FetchLock::acquire_table(save_dir, table)?);
        }
        Ok(FetchLocks { _locks: locks })
    }
}

/// Append one failure line: `YYYY-MM-DD HH:MM:SS\t<table>\t<unit>\t<Type>: <msg>`.
pub fn log_fail(path: &Path, table: &str, unit: &str, err: &dyn std::fmt::Display) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut f = OpenOptions::new().create(true).append(true).open(path)?;
    let now = Local::now().format("%Y-%m-%d %H:%M:%S");
    writeln!(f, "{now}\t{table}\t{unit}\t{err}")?;
    Ok(())
}

/// Count failure lines written within the last 24h.
pub fn count_failures_24h(path: &Path) -> u64 {
    count_failures_24h_for(path, None)
}

/// Count recent failure lines, optionally scoped to one table. Health is
/// table-local: a failure in one endpoint must not degrade every table.
pub fn count_failures_24h_for(path: &Path, table: Option<&str>) -> u64 {
    let Ok(text) = std::fs::read_to_string(path) else {
        return 0;
    };
    let now = Local::now();
    text.lines()
        .filter(|l| {
            let mut fields = l.split('\t');
            let Some(ts) = fields.next() else {
                return false;
            };
            let Some(log_table) = fields.next() else {
                return false;
            };
            if table.is_some_and(|expected| expected != log_table) {
                return false;
            }
            let Ok(dt) = NaiveDateTime::parse_from_str(ts, "%Y-%m-%d %H:%M:%S") else {
                return false;
            };
            let dt = Local.from_local_datetime(&dt).single();
            dt.map(|d| now.signed_duration_since(d) <= chrono::Duration::hours(24))
                .unwrap_or(false)
        })
        .count() as u64
}

pub fn today_yyyymmdd() -> String {
    let now = Local::now();
    format!("{:04}{:02}{:02}", now.year(), now.month(), now.day())
}

/// Normalize a date string to YYYYMMDD (tolerates ISO `YYYY-MM-DD` from
/// Python-era state entries; reject-2 F4 auxiliary). Returns "" on garbage.
pub fn norm_yyyymmdd(s: &str) -> String {
    let t = s.trim();
    if t.len() == 10 && t.as_bytes()[4] == b'-' && t.as_bytes()[7] == b'-' {
        let mut out = String::with_capacity(8);
        for c in t.bytes() {
            if c != b'-' {
                out.push(c as char);
            }
        }
        if out.len() == 8 && out.chars().all(|c| c.is_ascii_digit()) {
            return out;
        }
    }
    if t.len() == 8 && t.chars().all(|c| c.is_ascii_digit()) {
        t.to_string()
    } else {
        String::new()
    }
}

pub fn now_iso() -> String {
    Local::now().format("%Y-%m-%dT%H:%M:%S%:z").to_string()
}

/// Quarantined research extension trait on [`TushareHiveSource`] (ADR-008 Stage 3).
pub trait LegacyResearchTushareSourceExt {
    /// The same pending-run/observation guard as bounded bar reads, without
    /// materializing stock_basic or the calendar for an auxiliary factor scan.
    fn bounded_observation_snapshot(
        &self,
        budget: usize,
    ) -> std::result::Result<Vec<(String, String)>, crate::DataError>;
}

impl LegacyResearchTushareSourceExt
    for crate::storage::sources::tushare::source::TushareHiveSource
{
    fn bounded_observation_snapshot(
        &self,
        budget: usize,
    ) -> std::result::Result<Vec<(String, String)>, crate::DataError> {
        let bytes = crate::legacy::execution::account_market::read_regular_nofollow(
            self.root_path(),
            "_fetch_state.json",
            budget / 16,
        )?;
        let state = FetchState::from_bytes(&bytes)
            .map_err(|error| self.source_error_msg(format!("fetch state: {error}")))?;
        self.observation_snapshot(&state).map(|rows| {
            rows.into_iter()
                .map(|(table, observed)| (table.to_string(), observed))
                .collect()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tushare_state_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("_fetch_state.json");
        let mut st = FetchState::load(&p).unwrap();
        let e = st.entry("top_list");
        set_str(e, "kind", "date");
        set_str(e, "merged_until", "20260813");
        set_str_list(e, "trusted_empty_dates", &["20260101".to_string()]);
        set_u64(e, "rows_total", 123);
        st.save(&p).unwrap();
        let st2 = FetchState::load(&p).unwrap();
        let e2 = st2.tables.get("top_list").unwrap();
        assert_eq!(get_str(e2, "kind").as_deref(), Some("date"));
        assert_eq!(get_str(e2, "merged_until").as_deref(), Some("20260813"));
        assert_eq!(get_str_list(e2, "trusted_empty_dates"), vec!["20260101"]);
        assert_eq!(get_u64(e2, "rows_total"), Some(123));
    }

    #[test]
    #[test]
    fn tushare_state_save_merges_disjoint_tables() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("_fetch_state.json");
        // Both processes load the same empty state before either saves.
        let mut first = FetchState::load(&path).unwrap();
        let mut second = FetchState::load(&path).unwrap();
        first
            .entry("income")
            .insert("rows_total".into(), Value::from(11));
        first.save(&path).unwrap();
        second
            .entry("balancesheet")
            .insert("rows_total".into(), Value::from(22));
        second.save(&path).unwrap();
        let merged = FetchState::load(&path).unwrap();
        assert_eq!(get_u64(&merged.tables["income"], "rows_total"), Some(11));
        assert_eq!(
            get_u64(&merged.tables["balancesheet"], "rows_total"),
            Some(22)
        );
    }

    fn tushare_lock_mutual_exclusion() {
        let dir = tempfile::tempdir().unwrap();
        let a = FetchLock::acquire(dir.path()).unwrap();
        let b = FetchLock::acquire(dir.path());
        assert!(b.is_err());
        drop(a);
        assert!(FetchLock::acquire(dir.path()).is_ok());
    }

    #[test]
    fn tushare_per_table_locks_are_independent() {
        let dir = tempfile::tempdir().unwrap();
        let income = FetchLock::acquire_table(dir.path(), "income").unwrap();
        let index = FetchLock::acquire_table(dir.path(), "index_weight").unwrap();
        assert!(FetchLock::acquire_table(dir.path(), "income").is_err());
        assert!(FetchLock::acquire_table(dir.path(), "index_weight").is_err());
        drop(income);
        assert!(FetchLock::acquire_table(dir.path(), "income").is_ok());
        drop(index);
    }

    #[test]
    fn tushare_fetch_locks_hold_the_whole_table_set() {
        let dir = tempfile::tempdir().unwrap();
        let locks = FetchLocks::acquire(dir.path(), &["income", "balancesheet"]).unwrap();
        assert!(FetchLock::acquire_table(dir.path(), "income").is_err());
        assert!(FetchLock::acquire_table(dir.path(), "cashflow").is_ok());
        drop(locks);
        assert!(FetchLocks::acquire(dir.path(), &["income", "balancesheet"]).is_ok());
    }

    #[test]
    fn tushare_failures_log_append_and_count() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("_failures.log");
        log_fail(&p, "income", "000001.SZ", &"boom").unwrap();
        log_fail(&p, "income", "000002.SZ", &"boom2").unwrap();
        log_fail(&p, "top_list", "20260814", &"boom3").unwrap();
        assert_eq!(count_failures_24h(&p), 3);
        assert_eq!(count_failures_24h_for(&p, Some("income")), 2);
        assert_eq!(count_failures_24h_for(&p, Some("top_list")), 1);
    }

    #[test]
    fn tushare_today_is_8_digits() {
        let t = today_yyyymmdd();
        assert_eq!(t.len(), 8);
        assert!(t.chars().all(|c| c.is_ascii_digit()));
    }

    #[test]
    fn tushare_norm_yyyymmdd_accepts_iso() {
        assert_eq!(norm_yyyymmdd("2026-08-13"), "20260813");
        assert_eq!(norm_yyyymmdd("20260813"), "20260813");
        assert_eq!(norm_yyyymmdd(" 2026-08-13 "), "20260813");
        assert_eq!(norm_yyyymmdd("garbage"), "");
        assert_eq!(norm_yyyymmdd(""), "");
    }
}
