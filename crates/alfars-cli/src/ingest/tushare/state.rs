//! Write-side Tushare state coordination, per-table advisory locks, failure
//! logging, and date helpers backed by L1 `alfars-persistence` primitives
//! (ADR-022 Stage 2).

use alfars_persistence::PersistenceError;
use alfars_persistence::atomic::lock::ExclusiveFileLock;
use alfars_persistence::atomic::{AtomicWriteOptions, write_bytes_atomic};
use alfars_persistence::fs::{open_append_regular_nofollow, read_regular_nofollow_bounded};
use anyhow::{Context, Result, bail};
use chrono::{Datelike, Local, NaiveDateTime, TimeZone};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::ops::Deref;
use std::path::Path;
use std::time::Duration;

pub use alfars_data::storage::sources::tushare::state::FetchState;
pub(crate) use alfars_data::storage::sources::tushare::state::{
    get_bool, get_str, get_str_list, get_u64, instances,
};

const STATE_LOCK_ATTEMPTS: usize = 600;
const STATE_LOCK_SLEEP: Duration = Duration::from_millis(10);
const MAX_FAIL_LOG_BYTES: usize = 16 * 1024 * 1024;

/// Dirty-tracked writable wrapper around read-only L1 [`FetchState`].
///
/// Only table entries mutated via [`Self::entry`] are merged on [`Self::save`],
/// preventing concurrent per-table fetchers from clobbering each other's state.
#[derive(Debug, Clone)]
pub struct WritableFetchState {
    inner: FetchState,
    dirty: BTreeSet<String>,
}

impl Default for WritableFetchState {
    fn default() -> Self {
        Self {
            inner: FetchState {
                version: 2,
                tables: BTreeMap::new(),
            },
            dirty: BTreeSet::new(),
        }
    }
}

impl Deref for WritableFetchState {
    type Target = FetchState;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl AsRef<FetchState> for WritableFetchState {
    fn as_ref(&self) -> &FetchState {
        &self.inner
    }
}

impl WritableFetchState {
    /// Load `_fetch_state.json` into a dirty-tracked writable wrapper.
    pub fn load(path: &Path) -> Result<Self> {
        let inner = FetchState::load(path)?;
        Ok(Self {
            inner,
            dirty: BTreeSet::new(),
        })
    }

    /// Return a mutable reference to `name`'s table map, recording it as dirty
    /// so [`Self::save`] merges this entry into the on-disk state.
    pub(crate) fn entry(&mut self, name: &str) -> &mut Map<String, Value> {
        self.dirty.insert(name.to_string());
        self.inner.tables.entry(name.to_string()).or_default()
    }

    /// Serialize and atomically merge dirty entries into `_fetch_state.json`
    /// under an L1 [`ExclusiveFileLock`] (`_fetch_state.lock`).
    pub(crate) fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("state directory {} unavailable", parent.display()))?;
        }

        // Consistent lock hierarchy across alfars-data & alfars-cli:
        // `_fetch.<table>.lock` < `_fetch.lock` < `_fetch_state.lock`.
        let lake_lock_path = path.with_file_name("_fetch.lock");
        let _lake_lock = acquire_state_lock(&lake_lock_path)?;
        let lock_path = path.with_file_name("_fetch_state.lock");
        let _lock = acquire_state_lock(&lock_path)?;

        let mut merged = FetchState::load(path)
            .with_context(|| format!("state file {} unreadable", path.display()))?;
        merged.version = merged.version.max(self.inner.version);
        if self.dirty.is_empty() && !path.exists() {
            merged.tables = self.inner.tables.clone();
        }
        for name in &self.dirty {
            if let Some(table) = self.inner.tables.get(name) {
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
        let mut bytes =
            serde_json::to_vec_pretty(&Value::Object(obj)).context("state serialization failed")?;
        bytes.push(b'\n');

        write_atomic_0600(path, &bytes)
            .with_context(|| format!("state atomic publish failed for {}", path.display()))?;
        Ok(())
    }
}

/// Atomically publish `bytes` to `path` with `0o600` permissions, parent
/// directory creation, and parent `fsync` via L1 `alfars-persistence`.
pub(crate) fn write_atomic_0600(path: &Path, bytes: &[u8]) -> Result<()> {
    let options = AtomicWriteOptions {
        create_parents: true,
        unix_mode: Some(0o600),
        sync_parent: true,
    };
    write_bytes_atomic(path, bytes, &options)
        .map_err(|err| anyhow::anyhow!("cannot atomically write {}: {err}", path.display()))
}

fn acquire_state_lock(lock_path: &Path) -> Result<ExclusiveFileLock> {
    for _ in 0..STATE_LOCK_ATTEMPTS {
        match ExclusiveFileLock::try_acquire(lock_path) {
            Ok(lock) => return Ok(lock),
            Err(PersistenceError::Busy(_)) => std::thread::sleep(STATE_LOCK_SLEEP),
            Err(err) => {
                bail!("cannot acquire state lock {}: {err}", lock_path.display());
            }
        }
    }
    bail!("state lock {} is busy", lock_path.display())
}

/// Acquire a non-blocking exclusive lake-wide swap lock (`<save_dir>/_fetch.lock`)
/// fencing mutating `atomic_swap_table` directory swaps against concurrent shared
/// read-only PIT readers (`alfars_data::storage::sources::tushare::FetchLock`).
pub(crate) fn try_acquire_lake_swap_lock(save_dir: &Path) -> Result<ExclusiveFileLock> {
    std::fs::create_dir_all(save_dir)
        .with_context(|| format!("cannot create save dir {}", save_dir.display()))?;
    let path = save_dir.join("_fetch.lock");
    ExclusiveFileLock::try_acquire(&path).map_err(|err| match err {
        PersistenceError::Busy(_) => anyhow::anyhow!(
            "another reader or fetch/migrate process holds {}; refusing table swap",
            path.display()
        ),
        other => anyhow::anyhow!("cannot acquire lake swap lock {}: {other}", path.display()),
    })
}

// ---------------------------------------------------------------------------
// Per-table advisory locks backed by L1 ExclusiveFileLock
// ---------------------------------------------------------------------------

/// Non-blocking exclusive per-table run lock (`_fetch.<table>.lock`).
struct FetchLock {
    _lock: ExclusiveFileLock,
}

impl FetchLock {
    /// Acquire a per-table exclusive lock so disjoint table sets can fetch
    /// concurrently while overlapping sets still conflict.
    fn acquire_table(save_dir: &Path, table: &str) -> Result<Self> {
        anyhow::ensure!(
            !table.is_empty()
                && table
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_'),
            "invalid table lock name {table:?}"
        );
        std::fs::create_dir_all(save_dir)
            .with_context(|| format!("cannot create save dir {}", save_dir.display()))?;
        let path = save_dir.join(format!("_fetch.{table}.lock"));
        let lock = ExclusiveFileLock::try_acquire(&path).map_err(|err| match err {
            PersistenceError::Busy(_) => {
                anyhow::anyhow!(
                    "another fetch/migrate process holds {}; exiting",
                    path.display()
                )
            }
            other => anyhow::anyhow!("cannot acquire lock file {}: {other}", path.display()),
        })?;
        Ok(Self { _lock: lock })
    }
}

/// Ordered set of per-table run locks held for one CLI invocation.
///
/// Table names are sorted and deduplicated before acquisition so concurrent
/// commands with overlapping sets cannot deadlock; any busy table drops all
/// previously acquired locks on error.
pub struct FetchLocks {
    _locks: Vec<FetchLock>,
}

impl FetchLocks {
    pub fn acquire(save_dir: &Path, tables: &[&str]) -> Result<Self> {
        let mut names: Vec<&str> = tables.to_vec();
        names.sort_unstable();
        names.dedup();
        let mut locks = Vec::with_capacity(names.len());
        for table in names {
            locks.push(FetchLock::acquire_table(save_dir, table)?);
        }
        Ok(Self { _locks: locks })
    }
}

// ---------------------------------------------------------------------------
// Write mutators, failure log, and date helpers
// ---------------------------------------------------------------------------

pub(crate) fn set_str(m: &mut Map<String, Value>, k: &str, v: &str) {
    m.insert(k.to_string(), Value::String(v.to_string()));
}

pub(crate) fn set_u64(m: &mut Map<String, Value>, k: &str, v: u64) {
    m.insert(k.to_string(), Value::Number(v.into()));
}

pub(crate) fn set_bool(m: &mut Map<String, Value>, k: &str, v: bool) {
    m.insert(k.to_string(), Value::Bool(v));
}

pub(crate) fn set_str_list(m: &mut Map<String, Value>, k: &str, v: &[String]) {
    m.insert(
        k.to_string(),
        Value::Array(v.iter().map(|s| Value::String(s.clone())).collect()),
    );
}

/// Append one failure line: `YYYY-MM-DD HH:MM:SS\t<table>\t<unit>\t<err>`.
pub(crate) fn log_fail(
    path: &Path,
    table: &str,
    unit: &str,
    err: &dyn std::fmt::Display,
) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let mut f = open_append_regular_nofollow(path, 0o600)
        .map_err(|e| anyhow::anyhow!("cannot open failure log {}: {e}", path.display()))?;
    let now = Local::now().format("%Y-%m-%d %H:%M:%S");
    writeln!(f, "{now}\t{table}\t{unit}\t{err}")?;
    Ok(())
}

/// Count recent failure lines written within the last 24h, optionally scoped to one table.
pub(crate) fn count_failures_24h_for(path: &Path, table: Option<&str>) -> u64 {
    let Ok(bytes) = read_regular_nofollow_bounded(path, MAX_FAIL_LOG_BYTES) else {
        return 0;
    };
    let Ok(text) = String::from_utf8(bytes) else {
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

pub(crate) fn today_yyyymmdd() -> String {
    let now = Local::now();
    format!("{:04}{:02}{:02}", now.year(), now.month(), now.day())
}

/// Normalize a date string to `YYYYMMDD` (tolerates ISO `YYYY-MM-DD` from
/// Python-era state entries). Returns `""` on garbage.
pub(crate) fn norm_yyyymmdd(s: &str) -> String {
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

pub(crate) fn now_iso() -> String {
    Local::now().format("%Y-%m-%dT%H:%M:%S%:z").to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tushare_state_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("_fetch_state.json");
        let mut st = WritableFetchState::load(&p).unwrap();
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
    fn disjoint_state_tables_are_preserved_across_saves() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("_fetch_state.json");
        let mut first = WritableFetchState::load(&path).unwrap();
        let mut second = WritableFetchState::load(&path).unwrap();
        first.entry("income").insert("rows_total".into(), 11.into());
        first.save(&path).unwrap();
        second
            .entry("balancesheet")
            .insert("rows_total".into(), 22.into());
        second.save(&path).unwrap();
        let merged = FetchState::load(&path).unwrap();
        assert_eq!(get_u64(&merged.tables["income"], "rows_total"), Some(11));
        assert_eq!(
            get_u64(&merged.tables["balancesheet"], "rows_total"),
            Some(22)
        );
    }

    #[test]
    fn fetch_state_save_releases_state_lock_on_success_and_error() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("_fetch_state.json");
        let lock_path = dir.path().join("_fetch_state.lock");

        let mut state = WritableFetchState::load(&path).unwrap();
        state.entry("income").insert("rows_total".into(), 7.into());
        state.save(&path).unwrap();
        let probe = ExclusiveFileLock::try_acquire(&lock_path).unwrap();
        probe.unlock().unwrap();

        // Corrupt existing state so save() errors after acquiring `_fetch_state.lock`.
        std::fs::write(&path, b"{corrupt json").unwrap();
        assert!(state.save(&path).is_err());

        // Lock must be released automatically on the error path too.
        let probe_after_err = ExclusiveFileLock::try_acquire(&lock_path).unwrap();
        probe_after_err.unlock().unwrap();
    }

    #[test]
    fn per_table_locks_are_independent_and_set_overlap_conflicts() {
        let dir = tempfile::tempdir().unwrap();
        let income = FetchLock::acquire_table(dir.path(), "income").unwrap();
        let index = FetchLock::acquire_table(dir.path(), "index_weight").unwrap();
        assert!(FetchLock::acquire_table(dir.path(), "income").is_err());
        assert!(FetchLock::acquire_table(dir.path(), "index_weight").is_err());
        drop(income);
        assert!(FetchLock::acquire_table(dir.path(), "income").is_ok());
        drop(index);

        let set = FetchLocks::acquire(dir.path(), &["income", "balancesheet"]).unwrap();
        assert!(FetchLock::acquire_table(dir.path(), "income").is_err());
        assert!(FetchLock::acquire_table(dir.path(), "cashflow").is_ok());
        drop(set);
        assert!(FetchLocks::acquire(dir.path(), &["income", "balancesheet"]).is_ok());
    }

    #[test]
    fn fetch_lock_rejects_invalid_table_names() {
        let dir = tempfile::tempdir().unwrap();
        for invalid in ["", "../escape", "UPPER", "a-b", "a/b"] {
            assert!(FetchLock::acquire_table(dir.path(), invalid).is_err());
        }
    }

    #[test]
    fn tushare_failures_log_append_and_count() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("_failures.log");
        log_fail(&p, "income", "000001.SZ", &"boom").unwrap();
        log_fail(&p, "income", "000002.SZ", &"boom2").unwrap();
        log_fail(&p, "top_list", "20260814", &"boom3").unwrap();
        assert_eq!(count_failures_24h_for(&p, None), 3);
        assert_eq!(count_failures_24h_for(&p, Some("income")), 2);
        assert_eq!(count_failures_24h_for(&p, Some("top_list")), 1);
        #[cfg(unix)]
        {
            use std::os::unix::fs::{PermissionsExt, symlink};
            let mode = std::fs::metadata(&p).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
            let link = dir.path().join("_failures_link.log");
            symlink(&p, &link).unwrap();
            assert!(log_fail(&link, "income", "000003.SZ", &"boom4").is_err());
            assert_eq!(count_failures_24h_for(&link, None), 0);
        }
    }

    #[test]
    fn shared_pit_reader_excludes_lake_swap_lock_and_coexists_with_sibling_readers() {
        use alfars_data::storage::sources::tushare::FetchLock as PitFetchLock;

        let dir = tempfile::tempdir().unwrap();
        let reader_a = PitFetchLock::acquire(dir.path()).unwrap();
        let reader_b = PitFetchLock::acquire(dir.path()).unwrap();

        assert!(
            try_acquire_lake_swap_lock(dir.path()).is_err(),
            "exclusive swap lock must fail while shared PIT readers are active"
        );
        drop(reader_a);
        assert!(try_acquire_lake_swap_lock(dir.path()).is_err());
        drop(reader_b);

        let swap = try_acquire_lake_swap_lock(dir.path()).unwrap();
        assert!(
            PitFetchLock::acquire(dir.path()).is_err(),
            "shared PIT reader must fail while exclusive swap lock is held"
        );
        drop(swap);
        assert!(PitFetchLock::acquire(dir.path()).is_ok());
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
