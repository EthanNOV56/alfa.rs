# `alfars-data::legacy` Quarantine Specification

> Layer: **L1 Quarantine (`alfars-data::legacy`)** · Architecture: [alfars-data.md](../../../architecture/modules/l1/alfars-data.md) · Governing ADR: [ADR-008](../../../decisions/ADR-008-l1-data-plane-decomposition.md)

This specification defines the temporary quarantine boundary for misplaced L2/L3/A-share-specific modules with active external callers (`alfars_data::legacy::{execution, research}`), its mechanical policy gates, and the exact exit criteria that govern deletion of this module and this document.

---

## 1. Structural Isolation Invariants

- **One-Way Dependency**: `legacy/` may import from core `{schema, storage, panel, feed}`, but **no core domain** may import `crate::legacy::*`.
- **No New Callers**: `tools/policy.toml` enforces crate-level allowlists on `alfars_data::legacy::execution` and `alfars_data::legacy::research` via `tools/check_policy.py` (mirroring `alfars_contracts::legacy`). Any reference from a non-allowlisted crate fails CI.
- **No `AssembledDataEnv` Pollution**: Quarantined modules MUST NOT attach inherent `impl AssembledDataEnv` blocks scattered across the crate root. Quarantined operations expose explicit legacy extension traits (e.g., `LegacyExecutionEnvExt`, `LegacyResearchEnvExt`) or standalone functions inside `legacy/`, making every quarantined call site explicit and mechanically auditable.
- **No New Features**: Only bug fixes or migration shims needed to drain callers out of `legacy/` are permitted.

---

## 2. Mechanical Policy Allowlists (`tools/policy.toml`)

```toml
[architecture.legacy_quarantine]
"alfars_contracts::legacy" = ["alfars-data", "alfars-executor", "alfars-portfolio"]
"alfars_data::legacy::execution" = ["alfars-cli", "alfars-executor", "alfars-lab"]
"alfars_data::legacy::research" = [
    "alfars-book",
    "alfars-cli",
    "alfars-diag",
    "alfars-distributed",
    "alfars-executor",
    "alfars-expr",
    "alfars-lab",
    "alfars-mine",
    "alfars-py",
    "alfars-risk",
    "alfars-strat",
    "alfars-warehouse",
]

[architecture.legacy_internal_seams]
# 0 internal seams for `legacy::execution`; 4 pre-Stage-3 seams for `legacy::research`
# (`security_code_history` on `AssembledDataEnv`/`PanelVersion`/`TushareHiveSource` and `lake_lock::FetchState` on `TushareHiveSource`).
"alfars_data::legacy::research" = [
    "crates/alfars-data/src/config.rs",
    "crates/alfars-data/src/panel.rs",
    "crates/alfars-data/src/tushare/source.rs",
    "crates/alfars-data/src/types.rs",
]
```

Allowlists and internal seams shrink monotonically as external consumers and Stage 3 seams migrate out; empty allowlists trigger module deletion.

---

## 3. Quarantine Inventory, Immediate Pruning & Exit Criteria

| Quarantine Submodule | Modules Contained | Trimmed Immediately in Stage 1 | Exit Destination & Retired Dependencies |
|---|---|---|---|
| `legacy::execution` (~12.6k LOC) | `lob_replay`, `account_market`, `portfolio_pricing`, `execution_rules`, `lob_experiment` | — | Move into L2 `alfars-executor` & `alfars-portfolio` (and L4 `alfars-cli` for `lob_experiment`). **Retires**: `alfars_contracts::legacy` (enabling full deletion of `crates/alfars-contracts/src/legacy/`), `rustix`, `cap-std`, `cap-fs-ext`, and `zip` from `alfars-data`. |
| `legacy::research` (~36.7k LOC) | `expr_corpus`, `factor_inputs`, `factor_state`, `factor_coverage`, `label_evidence`, `daily_styles`, `daily_style_history`, `daily_style_projection`, `pit_neutral_snapshots`, `oracle_export`, `mining_snapshot`, `local_mine_inputs`, `research_index`, `security_code_history`, `share_scale`, `universe`, `universe_listing`, `share_exchange`, `termination_notice`, `lake_lock` (`FetchLock`/`FetchState`), `official_industry`, `backup_listings`, `legacy_industry` | Delete `expr_corpus::run_expr_corpus_export_cli` (0 callers); delete `universe::acquire_shenwan_history` & `official_industry::acquire` (0 external callers); strip `reqwest` from `termination_notice` | Move research/style/mining/screening/corpus modules into L2 (`risk`, `book`, `expr`, `diag`) & L3 (`lab`, `mine`, `distributed`), and decouple `StablePanelVersion` from `SecurityCodeHistorySnapshot` so `label_evidence` can re-home cleanly. **Retires**: `alfars-persistence` (making L1 `data` and `persistence` 100% independent siblings), `calamine` (plus `RUSTSEC-2026-0628` ignore in `deny.toml`), `rustix`, and production `tempfile`. |
