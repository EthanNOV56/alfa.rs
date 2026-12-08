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
