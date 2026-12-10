//! concurrent per-table fetchers must not clobber each
//! other's `_fetch_state.json` entries (merge-on-save).

use alfars_data::legacy::research::lake_lock::FetchState;

#[test]
fn disjoint_state_tables_are_preserved_across_saves() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("_fetch_state.json");
    let mut first = FetchState::load(&path).unwrap();
    let mut second = FetchState::load(&path).unwrap();
    first.entry("income").insert("rows_total".into(), 11.into());
    first.save(&path).unwrap();
    second
        .entry("balancesheet")
        .insert("rows_total".into(), 22.into());
    second.save(&path).unwrap();
    let merged = FetchState::load(&path).unwrap();
    assert!(merged.tables.contains_key("income"));
    assert!(merged.tables.contains_key("balancesheet"));
}

#[test]
fn fetch_state_save_releases_state_lock_on_success_and_error() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("_fetch_state.json");
    let lock_path = dir.path().join("_fetch_state.lock");

    // Normal save must explicitly unlock `_fetch_state.lock`.
    let mut state = FetchState::load(&path).unwrap();
    state.entry("income").insert("rows_total".into(), 7.into());
    state.save(&path).unwrap();
    let probe = std::fs::OpenOptions::new()
        .write(true)
        .open(&lock_path)
        .unwrap();
    probe.try_lock().unwrap();
    probe.unlock().unwrap();
    drop(probe);

    // Corrupt existing state so save() errors after acquiring `_fetch_state.lock`.
    std::fs::write(&path, b"{corrupt json").unwrap();
    assert!(state.save(&path).is_err());

    // Lock must be explicitly unlocked on the error path too.
    let probe_after_err = std::fs::OpenOptions::new()
        .write(true)
        .open(&lock_path)
        .unwrap();
    probe_after_err.try_lock().unwrap();
    probe_after_err.unlock().unwrap();
}
