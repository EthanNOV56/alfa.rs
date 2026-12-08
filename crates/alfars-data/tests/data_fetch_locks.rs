//! per-table fetch locks isolate disjoint table sets while
//! still excluding two writers of the same table.

use alfars_data::legacy::research::lake_lock::{FetchLock, FetchLocks};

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
