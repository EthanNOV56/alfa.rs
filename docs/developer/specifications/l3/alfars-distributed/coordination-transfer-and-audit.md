# `alfars-distributed` Coordination, Transfer, Authority & Audit Specification

> Layer: **L3 Business / Distributed Coordination Plane (`alfars-distributed`, Depth-3 L3 Crate · Fifth & Final Decomposed L3 Crate · Zero `legacy/` Module)** · Architecture: [alfars-distributed.md](../../../architecture/modules/l3/alfars-distributed.md) · Governing ADR: [ADR-021](../../../decisions/ADR-021-l3-distributed-coordination-decomposition.md)

This specification defines the caller-first public and crate-internal contracts for L0b distributed ID promotion (`alfars-contracts::domain_ids::distributed`), the complete domino deletion of L1 `alfars-persistence::legacy` (`-2,605` LOC) with Windows test helper relocation into clean `alfars_persistence::fs::windows`, the two relocated factor-warehouse helpers in `alfars-lab::legacy::factor_warehouse` that let `alfars-distributed` drop `alfars-expr` and exit both `alfars_expr::legacy::*` allowlists, the Stage 1a zero-caller deletion manifest (`~13,340` LOC), exact public vs. `pub(crate)` module contracts across `error`, `coordination_audit`, `types`, `config`, `transfer`, `authority`, `task_exec`, and `coordinator/{lifecycle, snapshot, wave, sessions}`, Stage 2 vertical absorption contracts (`Replace-Don't-Append`), and the 16th `[strict_lint_ratchet]` & `--lib` CI revival criteria.

Companion specification:
- [http-worker-and-runtime.md](http-worker-and-runtime.md) — Hardened loopback HTTP/1.1 control-plane server (`http.rs`), zero-`reqwest`/zero-`winsafe`/zero-`zeroize` worker runtime (`worker.rs`), synchronous coordinator runtime (`runtime.rs`), hardened L4 `alfars-cli` binaries (`alfars_coordinator.rs`, `alfars_worker.rs`), and Stage 3 PyO3 repairs, 3-place `alfars.replay_coordination_audit`, and offline oracle contract.

---

## Compliance Baseline

- **Strictly Acyclic 16-File Rust 2024 Core DAG (`0` Cycles, `0` Single-File Dirs, `0` `mod.rs`, `0` `#[path]`, `0` `pub use *`, `0` `legacy/` Module)**:
  - **Depth 0 (Pure Leaves — `0` crate-internal imports)**: `error.rs`, `coordination_audit.rs`.
  - **Depth 1**: `types.rs` → `{error}`; `config.rs` → `{error, types}`; `transfer.rs` → `{error}`.
  - **Depth 2**: `authority.rs` → `{error, types, config, transfer}`; `task_exec.rs` → `{error, types, transfer}`.
  - **Depth 3**: `coordinator.rs` + `coordinator/{lifecycle, snapshot, wave, sessions}.rs` → `{error, coordination_audit, types, config, transfer, authority, task_exec}`.
  - **Depth 4**: `http.rs` → `{error, types, transfer, coordinator}`; `runtime.rs` → `{error, types, config, coordinator, http}`; `worker.rs` → `{error, types, config, transfer, task_exec}`.
  - **Peer Isolation**: `http.rs ⊥ worker.rs`; `authority.rs ⊥ task_exec.rs`; `runtime.rs` never imports `worker.rs`; `worker.rs` never imports `coordinator.rs` or `http.rs`.
  - **Size Bound**: Maximum production source file `<= ~1,150` LOC (`0` monoliths).
- **Historic L1 Domino Deletion & Heavy-Dep Convergence**:
  - Deletes `crates/alfars-persistence/src/legacy.rs`, `legacy/research_transfer.rs`, and `legacy/worker_protocol.rs` (`-2,605` LOC), making L1 `alfars-persistence` the workspace's first 100% legacy-free L1 crate.
  - Locks `heavy_deps.winsafe = ["alfars-persistence"]` (`2 -> 1`) and `heavy_deps.zeroize = ["alfars-persistence"]` (`2 -> 1`) in `tools/policy.toml`.
- **Target Dependency Diet (`18 prod [17 cross-platform + 1 Windows] / 3 dev` -> `11 prod [all cross-platform, 0 L2 deps] / 2 dev`)**:
  - Drops `winsafe`, `zeroize`, `reqwest`, `tokio`, `sha2`, `rand`, `alfars-expr`, and dev-dep `alfars-lab[test-support]`.
  - Retains strictly `alfars-core`, `alfars-contracts`, `alfars-data`, `alfars-persistence`, `alfars-audit`, `alfars-warehouse`, `alfars-mine`, `alfars-lab`, `serde`, `serde_json`, `toml` (plus feature `gpu = ["alfars-lab/gpu"]`), and dev-deps `alfars-data[test-support]` and `tempfile`.
- **Caller-First Public Surface**: Every newly proposed `pub` symbol in this specification cites at least one concrete production caller (`crate/file:line`) targeted in its implementing stage. Zero 0-caller speculative `pub` APIs are permitted.
- **Safety & Lint Ratchet**: `#![forbid(unsafe_code)]`, locked in Stage 1b as the **16th / 21** crate (**5/5 L3 — 100% L3 Complete**) in `tools/policy.toml [strict_lint_ratchet]` (all 7 required lints), with offline `cargo test -p alfars-distributed --lib` and `--test '*'` wired into `Makefile` and `.github/workflows/ci.yml`.

---

## 1. L0b Promotion of Distributed IDs & Exhaustive Error Code Codec (`alfars-contracts::domain_ids::distributed`)

Amends [ADR-007](../../../decisions/ADR-007-l0-core-contracts-decomposition.md) by completing the set of lowercase SHA-256 distributed domain IDs inside `crates/alfars-contracts/src/domain_ids/distributed.rs` (`7 -> 9` IDs) and adding an authoritative `as_str()` codec to `DistributedResearchErrorCode`.

### 1.1 Exact L0b Contract (`crates/alfars-contracts/src/domain_ids/distributed.rs`)

```rust
// Added via the existing `distributed_id!` macro alongside the 7 existing IDs:
distributed_id!(
    ResearchCoordinatorAuthorityId,
    ResearchCoordinatorAuthorityTag,
    "research coordinator authority id"
);
distributed_id!(
    ResearchCoordinatorJournalId,
    ResearchCoordinatorJournalTag,
    "research coordinator journal id"
);

impl DistributedResearchErrorCode {
    /// Returns the wire-canonical `snake_case` string matching `#[serde(rename_all = "snake_case")]`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InvalidRequest => "invalid_request",
            Self::UnsupportedVersion => "unsupported_version",
            Self::UnsupportedCapability => "unsupported_capability",
            Self::AuthenticationFailed => "authentication_failed",
            Self::ScopeMismatch => "scope_mismatch",
            Self::NotFound => "not_found",
            Self::Integrity => "integrity",
            Self::ResourceLimit => "resource_limit",
            Self::AuthorityBusy => "authority_busy",
            Self::AuthorityBindingMismatch => "authority_binding_mismatch",
            Self::CoordinatorUnavailable => "coordinator_unavailable",
            Self::LeaseExpired => "lease_expired",
            Self::StaleSession => "stale_session",
            Self::StaleGeneration => "stale_generation",
            Self::StaleFence => "stale_fence",
            Self::InvalidResult => "invalid_result",
            Self::NondeterministicResult => "nondeterministic_result",
            Self::Conflict => "conflict",
            Self::Internal => "internal",
        }
    }
}
```

### 1.2 Serialization, Validation & Error Compatibility Invariants

- **Wire Identity**: Both `ResearchCoordinatorAuthorityId` and `ResearchCoordinatorJournalId` wrap `Sha256Hex<Tag>` with `#[serde(transparent)]`, preserving exact 64-character lowercase hexadecimal JSON serialization, `Display`, `Ord`, `Hash`, `as_str(&self) -> &str`, and `from_digest([u8; 32]) -> Self`.
- **Parse Error Type Migration**: `parse(value)` returns `Result<Self, DistributedIdError>` (`code: DistributedResearchErrorCode::InvalidRequest`) instead of the retired `PersistenceError::TransferIntegrity`. Callers inside `alfars-distributed` convert `DistributedIdError` directly into `LabError::DistributedResearch` via `From<DistributedIdError> for LabError` (already implemented in `alfars-lab::error`), and `transfer.rs` maps invalid binding authority/journal IDs to `DistributedResearchErrorCode::AuthorityBindingMismatch` or `DistributedResearchErrorCode::Integrity` as specified in §5.2.3.
- **Depth-0 Leaf Preservation**: Because `coordination_audit.rs` imports `ResearchCoordinatorAuthorityId` directly from L0b `alfars_contracts::domain_ids::distributed`, `coordination_audit.rs` maintains **`0` crate-internal imports** and **`0` L1 imports**.
- **L0b Strict Lint Compliance**: `as_str(self)` is `#[must_use]` and `const fn`, and passes `alfars-contracts`'s crate-level `deny(clippy::must_use_candidate, clippy::missing_const_for_fn, clippy::trivially_copy_pass_by_ref)`.

### 1.3 Concrete Production Caller Table (L0b Additions)

| Newly Proposed `pub` Symbol | Stage | Concrete Production Callers (`crate/file:line`) |
|---|---|---|
| `alfars_contracts::domain_ids::distributed::ResearchCoordinatorAuthorityId` | Stage 1a | `crates/alfars-distributed/src/coordination_audit.rs:16,51` (`ResearchCoordinationAudit::authority_id`); `crates/alfars-distributed/src/transfer.rs` (migrated from `crates/alfars-persistence/src/legacy/research_transfer.rs:203,250`); `crates/alfars-distributed/src/coordinator/lifecycle.rs` (migrated from `crates/alfars-distributed/src/research.rs:2362`); `crates/alfars-distributed/tests/coordination_audit_replay.rs:17,30` |
| `alfars_contracts::domain_ids::distributed::ResearchCoordinatorJournalId` | Stage 1a | `crates/alfars-distributed/src/transfer.rs` (migrated from `crates/alfars-persistence/src/legacy/research_transfer.rs:204,234,253,295` — `ResearchCoordinatorAuthorityBinding::journal_id`) |
| `DistributedResearchErrorCode::as_str` | Stage 2 | `crates/alfars-py/src/conversions.rs:116–141` (replaces manual `distributed_error_code()` match); `crates/alfars-py/src/cluster_warehouse.rs:425–429` (`PyMiningWave::terminal_error`, fixing the `"authoritybusy"` snake_case defect); `crates/alfars-py/src/audit.rs` (Stage 3 `replay_coordination_audit` projection) |

---

## 2. Historic L1 Domino Deletion (`alfars-persistence::legacy`) & Windows Test Helper Relocation

Amends [ADR-009](../../../decisions/ADR-009-l1-control-plane-persistence-decomposition.md). Following [ADR-020](../../../decisions/ADR-020-l3-session-orchestrator-lab-decomposition.md)'s deletion of `alfars_persistence::legacy::lab_compat`, `alfars-distributed` is the **sole remaining workspace consumer** of `alfars_persistence::legacy::{research_transfer, worker_protocol}`. Stage 1a retires `crates/alfars-persistence/src/legacy/` in its entirety.

### 2.1 Deletion & Cleanup Manifest in `crates/alfars-persistence` (Stage 1a)

| Artifact / File in `alfars-persistence` | Baseline State | Mandatory Stage 1a Action |
|---|---|---|
| `crates/alfars-persistence/src/legacy.rs` (`9` LOC) | Declares `pub mod research_transfer;` and `pub mod worker_protocol;` | **Delete file**; delete `pub mod legacy;` from `crates/alfars-persistence/src/lib.rs:28` and update module doc comment (`lib.rs:4–5`) |
| `crates/alfars-persistence/src/legacy/research_transfer.rs` (`663` LOC) | Thin CAS facade + `ResearchCoordinatorAuthorityId` / `ResearchCoordinatorJournalId` / `ResearchCoordinatorAuthorityBinding` | **Delete file**; IDs promoted to L0b (§1), transfer store & authority binding absorbed into `crates/alfars-distributed/src/transfer.rs` (§5.2.3) |
| `crates/alfars-persistence/src/legacy/worker_protocol.rs` (`1,933` LOC) | Windows worker provisioning (`seal_worker_root`, `provision_worker_credential`, `inspect_pe_shape`, `open_stable_executable_input`) + `3` Windows test helpers | **Delete file**; zero production callers remain after deleting `golden4_operator.rs` (`-1,933` LOC); relocate the `3` Windows test helpers into clean `fs/windows.rs` (§2.3) |
| `crates/alfars-persistence/Cargo.toml:24` | `rand.workspace = true` under `[target.'cfg(windows)'.dependencies]` (used solely in `worker_protocol.rs:105`) | **Delete `rand.workspace = true`** (Windows deps `6 -> 5`; total prod deps `13 -> 12`) |
| `crates/alfars-persistence/src/error.rs:36–41, 147–157` | `PersistenceError::TransferIntegrity(String)` and `PersistenceError::TransferLimit { stage, requested, limit }` | **Delete both variants** and their `Display` arms (`0` remaining callers once `research_transfer.rs` is deleted and `alfars-distributed/src/error.rs` drops both match arms) |

### 2.2 Exact Visibility Narrowing in `crates/alfars-persistence/src/fs/windows.rs`

Deleting `legacy/worker_protocol.rs` eliminates the sole cross-module caller of the `37` widened `pub(crate)` Windows filesystem items in `crates/alfars-persistence/src/fs/windows.rs`.

- **Narrowed back to private (`mod platform` / module-private) or deleted (`0` remaining callers)**:
  - Module-level types/functions: `WindowsPathKind`, `WindowsAccessContract` (and `sddl_right`), `WindowsObjectFacts` (and its `8` `pub(crate)` fields), `require_same_windows_identity`, `validate_windows_physical_facts`.
  - Direct-deleted zero-caller methods: `WindowsCredentialFile::into_file` (`fs/windows.rs:179`, `0` callers), `WindowsCacheContext::from_sealed_root` (`fs/windows.rs:1246`, `0` callers).
  - Narrowed methods on `WindowsCacheContext`: `sid`, `root_lexical`, `ancestor_identities`, `ensure_temp_registration_available`, `register_temp_identity`, `require_member`, `revalidate_root`; `retained_guard_count` gated `#[cfg(test)]` (`fs/windows.rs:1965, 2371`).
  - Narrowed `platform` items (removed from `pub(crate) use platform::{...}` at `fs/windows.rs:2622–2631`): `DirectoryChain` (and fields `identity`, `identities`, `guards`), `ExactSecurityObservation`, `combine_errors`, `create_credential`, `credential_deletion_facts`, `credential_error_after_rebind`, `current_process_sid_string`, `error_after_parent_rebind`, `fixed_drive_lexical`, `inspect_owner_sid`, `inspect_protected_object`, `observe_exact_security`, `open_credential_with_identity`, `open_delete_on_close`, `open_directory`, `open_directory_chain_parts`, `open_exclusive_regular`, `open_sealing_directory`, `open_stable_input_with_validator`, `os_error`, `rebind_credential_parent`, `rebind_parent`, `set_exact_dacl`, `stable_identity`.
  - Narrowed field: `WindowsLexicalPath.members` becomes private (only `fs.rs:122` calls `parse_windows_fixed_path_text`, discarding the returned value).
- **Retained `pub(crate)` items strictly required by clean core `alfars-persistence` modules (`4` items + `WindowsLexicalPath`)**:
  1. `parse_windows_fixed_path_text` & `WindowsLexicalPath` — called by `crates/alfars-persistence/src/fs.rs:122`.
  2. `open_credential` — called by `crates/alfars-persistence/src/fs/credential.rs:81`.
  3. `inspect_physical_object` — called by `crates/alfars-persistence/src/fs/windows/storage.rs:20`.
  4. `execution_inspect_physical_object` — called by `crates/alfars-persistence/src/fs/windows/storage.rs:20`.

### 2.3 Replacement of Windows Test Helpers in Clean L1 `alfars_persistence::fs::windows`

Two Windows-only unit test suites inside `alfars-distributed` (`worker.rs:992,993,1002` and `transfer.rs` tests migrated from `research_transfer.rs:450`) require protected current-user NTFS DACLs on temporary test directories/files. Because `alfars-persistence` carries zero `[features]` and `alfars-distributed` keeps strictly `2` dev-dependencies (`alfars-data[test-support]` and `tempfile`), the three pure-NTFS ACL test fixture helpers move directly into `crates/alfars-persistence/src/fs/windows.rs` inside `#[cfg(windows)] mod platform` (allowing all internal DACL primitives to stay private inside `mod platform`) and are re-exported under `#[cfg(windows)] #[doc(hidden)]`:

```rust
// crates/alfars-persistence/src/fs/windows.rs (inside `#[cfg(windows)] mod platform`,
// re-exported via `#[cfg(windows)] #[doc(hidden)] pub use platform::{...};`)

/// Applies the exact protected current-user `FILE_ALL_ACCESS` DACL to a Windows
/// fixed-drive test cache directory.
pub fn secure_test_cache_root(path: &Path) -> Result<(), String>;

/// Applies the exact protected current-user read-only (`FILE_READ | SYNCHRONIZE`)
/// DACL to a Windows fixed-drive test cache directory (negative ACL test fixture).
pub fn secure_test_cache_root_read_only(path: &Path) -> Result<(), String>;

/// Applies the exact protected current-user read-only (`FILE_READ | SYNCHRONIZE`)
/// DACL to a Windows fixed-drive test credential file.
pub fn secure_test_credential(path: &Path) -> Result<(), String>;
```

- **Exact Semantics**: Identical to baseline `worker_protocol.rs:1362–1388` (`fixed_drive_lexical(path)?` + `current_process_sid_string()?` + `open_directory(path, true)` / `open_exclusive_regular(path, true)` + `set_exact_dacl(...)`).
- **Concrete Callers**:
  - `crates/alfars-distributed/src/worker.rs:992, 993, 1002` (`#[cfg(windows)] #[test] fn distributed_worker_rejects_credential_filesystem_before_connect`).
  - `crates/alfars-distributed/src/transfer.rs` (`#[cfg(test)]` `fn root()`, migrated from `crates/alfars-persistence/src/legacy/research_transfer.rs:450`).
- **Policy Guard Compatibility**: Because all three names are relocated verbatim from deleted `crates/alfars-persistence/src/legacy/worker_protocol.rs` in the same Stage 1a commit, `tools/check_policy.py` recognizes them in `removed_pub_idents` with zero policy exceptions.

### 2.4 Policy & Test Guard Updates (`tools/policy.toml` & `py-alfars/tests/test_policy_guard.py`)

Stage 1a updates `tools/policy.toml` atomically in the same commit:
1. `[architecture.heavy_deps]`:
   - `winsafe = ["alfars-persistence"]` (`2 -> 1`, removing `"alfars-distributed"`).
   - `zeroize = ["alfars-persistence"]` (`2 -> 1`, removing `"alfars-distributed"`).
2. `[architecture.legacy_quarantine]` (`28 -> 26` entries):
   - Delete `"alfars_persistence::legacy::research_transfer"`.
   - Delete `"alfars_persistence::legacy::worker_protocol"`.
   - Remove `"alfars-distributed"` from `"alfars_lab::legacy::opt_portfolio_legacy"` (`3 -> 2`), `"alfars_expr::legacy::factor_warehouse"` (`3 -> 2`), and `"alfars_expr::legacy::registry"` (`4 -> 3`).
3. `[architecture.legacy_forbid_inherent_impls]` (`10 -> 9` blocks):
   - Delete the entire `24`-type `"crates/alfars-persistence/src/legacy"` block (`tools/policy.toml:197–222`).
4. `py-alfars/tests/test_policy_guard.py:586–617`:
   - Replace the baseline assertions expecting `alfars_persistence::legacy::{research_transfer, worker_protocol}` and `legacy_forbid_inherent_impls["crates/alfars-persistence/src/legacy"]` with negative assertions verifying `alfars-persistence` is 100% legacy-free and `heavy_deps.{winsafe, zeroize} == ["alfars-persistence"]`.

---

## 3. Exiting `alfars-expr` & Both `alfars_expr::legacy::*` Allowlists (`alfars-lab::legacy::factor_warehouse` Relocation)

Baseline `crates/alfars-distributed/src/research.rs` pulls the entire L2 `alfars-expr` crate and consumes **two** `[architecture.legacy_quarantine]` allowlists (`alfars_expr::legacy::factor_warehouse` and `alfars_expr::legacy::registry`) strictly across **five lines** (`research.rs:2685, 2694, 2695, 2701, 4186`). Relocating two focused legacy-bridge helpers into `crates/alfars-lab/src/legacy/factor_warehouse/research.rs` (already allowlisted for both `alfars_expr::legacy::{factor_warehouse, registry}` and already imported by `alfars-distributed`) drops `alfars-expr` from `crates/alfars-distributed/Cargo.toml` completely (**zero direct L2 dependencies**).

### 3.1 Exact Relocated Helpers in `alfars_lab::legacy::factor_warehouse` (Stage 1a)

Exported from `crates/alfars-lab/src/legacy/factor_warehouse/research.rs` and re-exported by `crates/alfars-lab/src/legacy/factor_warehouse.rs`:

```rust
/// Derive the canonical CN 1d `FactorResearchScopeId` for a resolved PIT universe
/// selection and market name (replaces `alfars-distributed/src/research.rs:2684–2711`).
pub fn derive_cn_daily_research_scope_id(
    selection: &alfars_data::legacy::research::universe::ResolvedUniverseSelection,
    market: &str,
) -> Result<alfars_contracts::domain_ids::expr::FactorResearchScopeId, LabError>;

/// Build a governed `FactorCandidateSpec` with canonical distributed-mining
/// `GateEvidence` (replaces `alfars-distributed/src/research.rs:4182–4199`).
pub fn distributed_mine_candidate_spec(
    definition_id: &alfars_contracts::domain_ids::expr::FactorDefinitionId,
    expression: String,
    direction: alfars_contracts::domain_ids::expr::FactorDirection,
    source_owner_id: &str,
    dataset: alfars_core::ids::DatasetHandle,
    profile: &FactorResearchProfile,
) -> FactorCandidateSpec;
```

### 3.2 Behavioral Equivalence & Caller Contracts

1. **`derive_cn_daily_research_scope_id(selection, market)`**:
   - Constructs `UniverseSelectionDecl::from_named_pit(selection)` (mapping errors to `LabError::DistributedResearch { code: ScopeMismatch, detail: format!("stable universe projection failed: {error:?}") }`).
   - Constructs `MarketParamsDecl { markets: vec![MarketParams { market: market.to_string(), params: Vec::new(), version: "cn-equity-daily".into() }] }`.
   - Calls `derive_research_scope_id(&market_params, &stable_universe, Frequency::D1)` (mapping errors to `LabError::DistributedResearch { code: ScopeMismatch, detail: format!("research scope derivation failed: {error:?}") }`).
   - **Concrete Production Caller**: `crates/alfars-distributed/src/coordinator/snapshot.rs` (`DistributedResearchCoordinator::create_mining_snapshot`, migrated from `research.rs:2684–2711`).
2. **`distributed_mine_candidate_spec(...)`**:
   - Maps `direction` (`Long -> "long"`, `Reverse -> "reverse"`).
   - Populates `FactorCandidateSpec` identically to baseline `research.rs:4182–4199`:
     - `name`: `format!("mined-{definition_id}-{direction_str}")`
     - `tags`: `vec!["distributed-mine".to_string(), "gp".to_string()]`
     - `evidence`: `GateEvidence { definition_doc: "CR-092 distributed Mine discovery".to_string(), inspection_report: format!("mine-run:{source_owner_id}"), code_id: alfars_core::provenance::git_hash().to_string(), dependency_data: vec![dataset], version: "distributed-mine-v1".to_string(), author: profile.actor.clone() }`
     - `market`: `profile.market.clone()`, `universe`: `profile.universe.clone()`, `direction`, `supersedes: None`, `revision_reason: None`.
   - **Concrete Production Caller**: `crates/alfars-distributed/src/coordinator/wave.rs` (`DistributedResearchCoordinator::admit_mining_wave`, migrated from `research.rs:4182–4199`).

### 3.3 Consumed Legacy Allowlist Disposition (`9 -> 4` Retained, `0` `alfars_distributed::legacy`)

| # | Upstream Legacy Allowlist | Disposition (Stage 1a) | Concrete Remaining Bridge (if retained) |
|---|---|---|---|
| 1 | `alfars_persistence::legacy::research_transfer` | **Exited & 100% Deleted Workspace-Wide** | — |
| 2 | `alfars_persistence::legacy::worker_protocol` | **Exited & 100% Deleted Workspace-Wide** | — |
| 3 | `alfars_lab::legacy::opt_portfolio_legacy` | **Exited** (pruned with dead Golden-4 & `real_opt_fixture` dev test) | — |
| 4 | `alfars_expr::legacy::factor_warehouse` | **Exited** (`derive_cn_daily_research_scope_id` in `alfars-lab`) | — |
| 5 | `alfars_expr::legacy::registry` | **Exited** (`distributed_mine_candidate_spec` in `alfars-lab`) | — |
| 6 | `alfars_data::legacy::research` | Retained (active bridge) | `MiningDataSnapshotId`, `MiningDataSnapshotManifest`, `MiningDateImage`, `MiningTaskDataView`, `LegacyResearchEnvExt`, `UniverseLake` |
| 7 | `alfars_lab::legacy::task_graph` | Retained (active bridge) | `TaskGraph`, `TaskId`, `TaskKind`, `TaskSpec`, `Report`, `RetryPolicy`, `ErrorClass`, `LegacyLabDataExt`, `LegacyLabTaskGraphExt`, `scheduler::sync_dataset` |
| 8 | `alfars_lab::legacy::factor_warehouse` | Retained (active bridge) | `FactorBatchReport`, `FactorBatchTaskRequest`, `FactorResearchProfile`, `LegacyLabWarehouseExt`, `load_factor_warehouse_config`, plus §3.1 helpers |
| 9 | `alfars_lab::legacy::local_mine_legacy` | Retained (active bridge) | `DirectedMineCandidate`, `directed_definition`, `expand_directed_definitions`, `insert_directed_definition` |

`alfars-distributed` defines **zero** `alfars_distributed::legacy` module.

---

## 4. Stage 1a Zero-Caller Direct-Deletion Manifest (`~13,340` LOC)

All zero-caller benchmark harnesses, schema-mutating `#[cfg(test)]` hooks, and dead facades are deleted directly in Stage 1a (never quarantined):

| Deleted Item / File | Baseline Location & LOC | External Callers | Verification Impact |
|---|---|---|---|
| `golden4_operator.rs` + `run_golden4_operator` root export | `crates/alfars-distributed/src/golden4_operator.rs` (`3,609` LOC), `lib.rs:19–20` | `0` | Drops `rand` & `worker_protocol` callers |
| `golden4_worker.rs` (`Golden4WorkerControl`, `Golden4WorkerDirective`) | `crates/alfars-distributed/src/golden4_worker.rs` (`4,165` LOC), `worker.rs:19,798,823–836` | `0` | Drops `winsafe` & `rand` completely |
| `golden4_tests.rs` | `crates/alfars-distributed/src/golden4_tests.rs` (`4,412` LOC), `lib.rs:10–11` | `0` (hard-panicked on nonexistent private JSON fixture) | Eliminates broken benchmark test module |
| Embedded `#[cfg(test)]` benchmark hooks (`MiningPerformanceAbandonRecord`, `BenchmarkBlobTransfer`, `Journal.performance_abandons`, `Coordinator.benchmark_*`, `create/configure/release/pause/clear_performance_mining_batch`, `abandon_mining_wave_for_performance`, `begin/finish_benchmark_blob_transfer`) | `research.rs:620–630, 1156–1158, 1209–1221, 1306–1315, 2224–2303, 2977–3243, 3549–3776, 5320–5352`; `http.rs:903–904, 908–913` (`758` LOC) | `0` | **Invariant**: `DistributedResearchJournal` serialized JSON schema is bit-for-bit identical between production and `#[cfg(test)]` builds |
| `DistributedLab` wrapper struct & `lib.rs` export | `research.rs:5518–5914` (`396` LOC), `lib.rs:23` | `0` (unit tests migrate directly onto `(AlfarsLab, DistributedResearchCoordinator)`) | Removes dead parallel facade |
| `distributed_mining_retained_factor_warehouse_admission_exact` dependency on `alfars-lab[test-support]` | `research.rs:8016`, `Cargo.toml:37` | `0` prod | Drops `alfars-lab[test-support]` dev-dep (`3 -> 2`) and exits `alfars_lab::legacy::opt_portfolio_legacy` |

---

## 5. Depth 0–3 Module Contracts & Exact Public vs. `pub(crate)` Visibility Matrix

All modules under `crates/alfars-distributed/src/` are private (`mod ...;`) except `pub mod coordination_audit;`. Under `deny(unreachable_pub)` (locked in Stage 1b), **every** `pub` item inside a private module MUST be explicitly re-exported in `crates/alfars-distributed/src/lib.rs`, and every symbol lacking an external workspace caller MUST be `pub(crate)` or private.

### 5.1 Depth 0 — Pure Leaves (`error.rs`, `coordination_audit.rs`)

#### 5.1.1 `error.rs` (`pub(crate)` Pure Leaf — `0` Crate-Internal Imports)

Owns all error construction, persistence error mapping, and L0a `Sha256Sink` hashing helpers (eliminating `sha2` from `alfars-distributed/Cargo.toml`):

```rust
pub(crate) const FORMAT_VERSION: u16 = 1;

pub(crate) fn distributed_error(
    code: DistributedResearchErrorCode,
    detail: impl Into<String>,
) -> LabError;

/// Maps clean L1 `PersistenceError` variants (with `TransferIntegrity` and `TransferLimit`
/// deleted in Stage 1a) to `LabError::DistributedResearch`.
pub(crate) fn distributed_persistence_error(error: PersistenceError) -> LabError;

pub(crate) fn valid_sha256(value: &str) -> bool;

/// Computes SHA-256 over `domain || (bytes.len() as u64).to_be_bytes() || bytes`
/// using L0a `alfars_core::codec::canonical_json::Sha256Sink` (zero direct `sha2`).
pub(crate) fn hash_canonical_bytes<T: Serialize>(
    domain: &[u8],
    value: &T,
) -> Result<[u8; 32], LabError>;

pub(crate) fn hash_canonical<T: Serialize>(
    domain: &[u8],
    value: &T,
) -> Result<String, LabError>;

/// Computes raw 32-byte SHA-256 digest of a byte slice using L0a `Sha256Sink`.
pub(crate) fn sha256_bytes(bytes: &[u8]) -> Result<[u8; 32], LabError>;

/// Computes lowercase 64-hex SHA-256 digest of a byte slice using L0a `Sha256Sink`.
pub(crate) fn sha256_hex_bytes(bytes: &[u8]) -> Result<String, LabError>;

/// Computes lowercase 64-hex SHA-256 digest of length-prefixed `(domain, fields)` using
/// L0a `Sha256Sink`: `domain || (fields.len() as u64).to_be_bytes() || prod_i (len_i || field_i)`.
pub(crate) fn identity_digest(domain: &[u8], fields: &[&[u8]]) -> Result<String, LabError>;
```

- **Exact Error Mapping Invariants (`distributed_persistence_error`)**:
  - `InvalidResearchConfig | InvalidWarehouseConfig | InvalidConfig | KeyInvalid | ReadOnlyViolation` -> `InvalidRequest`
  - `ResearchUnsupportedFormat | UnsupportedFormat` -> `UnsupportedVersion`
  - `ResearchUnsupportedFilesystem | UnsupportedFilesystem` -> `UnsupportedCapability`
  - `NotFound` -> `NotFound`
  - `ResearchLimitExceeded | DecompressionLimitExceeded | LimitExceeded` -> `ResourceLimit`
  - `AuthorityBusy | ResearchStoreBusy | WriterBusy | Busy` -> `AuthorityBusy`
  - `AuthorityBindingMismatch` -> `AuthorityBindingMismatch`
  - `ResearchConflict | Conflict | Collision | AlreadyExists | ConcurrentNamespaceUpdate` -> `Conflict`
  - `ResearchIntegrity | Integrity | FingerprintMismatch | CompressionFailed | DecompressionFailed | WalCorruption | ResearchRecoveryRequired | RecoveryRequired | ResearchWriteIndeterminate | WriteIndeterminate` -> `Integrity`
  - `ResearchIo | Io` -> `CoordinatorUnavailable`
  - `Internal` -> `Internal`

#### 5.1.2 `coordination_audit.rs` (`pub mod coordination_audit` — `0` Crate-Internal Imports)

- **Public Contract**:
  - `pub const RESEARCH_COORDINATION_AUDIT_SCHEMA: &str = "alfars.distributed.research_coordination.v1";`
  - `pub(crate) const MAX_RESEARCH_AUDIT_BYTES: usize = 1024 * 1024;`
  - `pub enum ResearchCoordinationAuditKind` (`16` variants: `AuthorityOpened`, `AuthorityRejected`, `WaveTransition`, `WorkerRegistered`, `WorkerDraining`, `WorkerOffline`, `LeaseGranted`, `LeaseRenewed`, `LeaseExpired`, `LeaseReassigned`, `CheckpointCommitted`, `ResultCommitted`, `ResultReplay`, `ResultNondeterministic`, `ResultInvalid`, `AdmissionCommitted`).
  - `pub struct ResearchCoordinationAudit` (`format_version: u16`, `kind: ResearchCoordinationAuditKind`, `authority_id: ResearchCoordinatorAuthorityId` [from L0b!], `coordinator_generation: u64`, `wave_id: Option<MiningWaveId>`, `worker_id: Option<ResearchWorkerId>`, `session_id: Option<ResearchWorkerSessionId>`, `task_id: Option<ResearchTaskId>`, `fencing_epoch: Option<u64>`, `owner_ids: Vec<String>`, `error: Option<DistributedResearchErrorCode>`), `#[serde(deny_unknown_fields)]`.
  - `pub fn replay_research_coordination(events: &[SignedAuditEvent]) -> Result<Vec<ResearchCoordinationAudit>, AuditError>`.
- **Fail-Closed Validation Truth Table (`replay_research_coordination`)**:
  1. **Hash/ID Chain Continuity**: Every event `i` must satisfy `event.prev == prior_event_id` (`None` at `i == 0`) and `event_ids.insert(event.event_id)` (no duplicate `event_id`). Failure -> `Err(AuditError::ValidationFailed)`.
  2. **Kind / Schema Cross-Consistency**:
     - `(AuditEventKind::ResearchCoordination, AuditPayload::Structured { schema, payload_json })` with `schema == RESEARCH_COORDINATION_AUDIT_SCHEMA` -> decode & validate.
     - `(AuditEventKind::ResearchCoordination, _)` (wrong payload variant or mismatched schema) -> `Err(AuditError::ValidationFailed)`.
     - `(_, AuditPayload::Structured { schema, .. })` where `schema == RESEARCH_COORDINATION_AUDIT_SCHEMA` (coordination schema smuggled under another event kind) -> `Err(AuditError::ValidationFailed)`.
     - All other non-coordination events -> chain-checked and skipped.
  3. **Canonical Bounded JSON Roundtrip**: Deserialize via `deserialize_json_bounded(payload_json.as_bytes(), JsonLimits::new(MAX_RESEARCH_AUDIT_BYTES, JsonLimits::DEFAULT_MAX_DEPTH))`, re-encode via `canonical_json_to_vec_bounded(&payload, MAX_RESEARCH_AUDIT_BYTES)`, and require byte-exact equality `canonical.as_slice() == payload_json.as_bytes()`.
  4. **Monotonic Authority & Sorted Owners**: Require `format_version == 1`, strictly ascending deduplicated `owner_ids` (`!owner_ids.windows(2).any(|p| p[0] >= p[1])`), constant `authority_id` across the entire chain, and non-decreasing `coordinator_generation >= prior_generation`.
  5. **Per-Kind Exact Field Shape**:
     - `AuthorityOpened | AuthorityRejected`: `wave_id`, `worker_id`, `session_id`, `task_id`, `fencing_epoch` all `None`.
     - `WaveTransition | AdmissionCommitted`: `wave_id.is_some()`.
     - `WorkerRegistered | WorkerDraining | WorkerOffline`: `worker_id.is_some() && session_id.is_some()`.
     - `LeaseGranted | LeaseRenewed | LeaseExpired | LeaseReassigned | CheckpointCommitted | ResultCommitted | ResultReplay | ResultNondeterministic | ResultInvalid`: `session_id.is_some() && task_id.is_some() && fencing_epoch.is_some()`.
  6. **Unique Transition Guard**: `(kind, coordinator_generation, wave_id, worker_id, session_id, task_id, fencing_epoch)` MUST be unique across the chain for `AuthorityOpened`, `AuthorityRejected`, `WorkerRegistered`, `LeaseGranted`, `LeaseExpired`, `LeaseReassigned`, `ResultCommitted`, `ResultNondeterministic`, `ResultInvalid`, and `AdmissionCommitted`.
- **Concrete Production Callers**: `crates/alfars-distributed/src/coordinator/lifecycle.rs` (`append_research_audit`), `crates/alfars-distributed/tests/coordination_audit_replay.rs:13–15`, Stage 3 `crates/alfars-py/src/audit.rs` (`alfars.replay_coordination_audit`).

---

### 5.2 Depth 1 — Canonical DTOs, Config & Thin Transfer (`types.rs`, `config.rs`, `transfer.rs`)

#### 5.2.1 `types.rs` (`-> {error}`)

Splits strictly between **caller-backed `pub` types** (re-exported at crate root `lib.rs`) and **`pub(crate)` internal wire/protocol DTOs** (`0` external callers):

- **Public (`pub`, re-exported at `lib.rs`)**:
  - `DistributedTaskLimits` (`pub fn new(...)` with `#[allow(clippy::too_many_arguments, reason = "...")]`, `pub fn validate(&self)`). Callers: `crates/alfars-py/src/cluster_warehouse.rs:147,174–253`, `crates/alfars-py/src/ns/cluster.rs:66`.
  - `MiningWaveSpec` (`pub fn new(...)`, Stage 2 `pub fn from_raw_ids(...)` [§6.3], `pub fn validate(&self)`). Eliminates baseline `.expect("nonempty checked")` at `research.rs:335` via `let Some(first) = self.discovery_requests.first() else { return Err(...); };`. Callers: `crates/alfars-py/src/cluster_warehouse.rs:267–353`, `crates/alfars-py/src/ns/cluster.rs:151`.
  - `MiningWave` (`16` public fields). Callers: `crates/alfars-py/src/cluster_warehouse.rs:360–455`, `crates/alfars-py/src/ns/cluster.rs:151–230`.
  - `MiningWaveState` (`Draft`, `Discovering`, `DiscoveryClosed`, `Admitting`, `Published`, `Aborted`) + Stage 2 `pub const fn as_str(self) -> &'static str` (§6.4). Caller: `crates/alfars-py/src/cluster_warehouse.rs:363–372`.
  - `ResearchWorkerSession` (`10` public fields) + its transitively public field types:
    - `ResearchWorkerState` (`Active`, `Draining`, `Offline`) + Stage 2 `pub const fn as_str(self) -> &'static str`.
    - `ResearchWorkerBuild` (`code_git_hash`, `cargo_lock_sha256`, `rustc_semver`, `feature_fingerprint`, `binary_sha256`).
    - `ResearchWorkerPlatform` (`operating_system`, `architecture`, `pointer_width`, `compute`).
    - `ResearchWorkerOperatingSystem` (`Linux`, `Windows`) + Stage 2 `pub const fn as_str(self) -> &'static str`.
    - `ResearchWorkerArchitecture` (`X86_64`) + Stage 2 `pub const fn as_str(self) -> &'static str`.
    - `ResearchWorkerCompute` (`Cpu`) + Stage 2 `pub const fn as_str(self) -> &'static str`.
    - `ResearchWorkerCapability` (`CpuMineDataCacheV1`) + Stage 2 `pub const fn as_str(self) -> &'static str`.
    - Callers: `crates/alfars-py/src/cluster_warehouse.rs:462–559`, `crates/alfars-py/src/ns/cluster.rs:191–204`.
  - `ResearchWorkerDrainReceipt` (`7` public fields). Callers: `crates/alfars-py/src/cluster_warehouse.rs:566–609`, `crates/alfars-py/src/ns/cluster.rs:208–217`.
- **Crate-Internal (`pub(crate)` — `0` External Workspace Callers)**:
  - `ResearchTaskKind`, `ResearchTaskInputKind`, `ResearchTaskInputOwner`, `ResearchSemanticOwnerKind`, `ResearchWorkerBinaryAdmission`, `ResearchWorkerCompatibilityPolicy` (`from_launch`, `validate`, `admits`), `ResearchWorkerDeclaration`, `ResearchTaskEnvelope`, `ResearchTaskLease` (`fixed_timing`), `ResearchTaskCheckpoint`, `ResearchTaskResult`, `MiningWaveAdmissionState`, `MiningWaveAdmissionRecord`, `ResearchTaskReceipt`, `ResearchTaskState`, `ResearchTaskCheckpointReceipt`, `ResearchTaskStatus`, `ResearchWorkerLeaseDirective`, `ResearchWorkerLeaseRequest`, `ResearchWorkerLeaseResponse`, `ResearchTaskRenewResponse`, `ResearchTaskCheckpointRequest`, `ResearchTaskCommitRequest`, `DistributedResearchErrorBody`, `ResearchBlobLeaseAuthorization`, `ResearchBlobUploadReceipt`.
  - Shared bounds constants (`MAX_AUTHORITY_WORKERS`, `MAX_COLLECTION_ITEMS`, `MAX_JSON_DEPTH`, `MAX_LEASE_BATCH`, `MAX_MANIFEST_BYTES`, `MAX_OWNER_BYTES`, `MAX_SNAPSHOT_BYTES`, `LEASE_TTL_MICROS`, `RENEW_AFTER_MICROS`).

#### 5.2.2 `config.rs` (`-> {error, types}`)

- **Visibility Staging**:
  - In Stage 1a–1b (before Stage 2 absorbs TOML opening into `runtime::open_distributed_coordinator_from_toml`), `DistributedResearchLaunchConfig` and `load_distributed_research_config` remain temporarily `pub` for `crates/alfars-py/src/lab.rs:514`.
  - In **Stage 2**, once `crates/alfars-py/src/lab.rs:513–536` switches to `open_distributed_coordinator_from_toml`, `DistributedResearchLaunchConfig` and `load_distributed_research_config` narrow to **`pub(crate)`** (leaving `0` zero-caller `pub` config loaders at crate root!).
  - `ResearchWorkerCredentialAdmission`, `ResearchWorkerLaunchConfig`, `load_research_worker_config`, `normalized_node_name`, `normalized_absolute`, `valid_git_hash`, `LoopbackHost`, `LoopbackHttpEndpoint`, and `parse_loopback_http_endpoint` are **`pub(crate)`** from Stage 1a onward.
- **Defect #6 — Bounded `O_NOFOLLOW` TOML Reading (Replacing Raw `std::fs::read_to_string`)**:
  - `MAX_CONFIG_BYTES: usize = 1_048_576` (1 MiB hard cap).
  - Crate-internal `read_toml_file_bounded(path: &Path, stage: &str) -> Result<String, LabError>`:
    - **Unix (`#[cfg(unix)]`)**: Splits `(parent, file_name)` (rejecting missing/empty file name), anchors `parent` via clean L1 `alfars_persistence::fs::unix::open_dir_nofollow(parent)`, opens `file_name` via `openat_fd(&dir_fd, file_name, UnixOpenFlags::RDONLY | UnixOpenFlags::NOFOLLOW | UnixOpenFlags::CLOEXEC, 0)` (rejecting symlinks with `ELOOP`), verifies `fstat_fd(&fd)?.is_file` on the opened descriptor (rejecting directories/FIFOs/sockets/devices), wraps `File::from(fd)`, reads via `.take((MAX_CONFIG_BYTES as u64).saturating_add(1))` with `EINTR` retry, rejects `bytes.len() > MAX_CONFIG_BYTES` with `DistributedResearchErrorCode::ResourceLimit`, and decodes UTF-8 fail-closed.
    - **Windows (`#[cfg(windows)]`)**: Opens via clean L1 `alfars_persistence::fs::windows::open_stable_input(path, MAX_CONFIG_BYTES as u64)` and reads via `input.read_bytes()` (enforcing fixed drive, non-reparse, single-link regular file, and anti-TOCTOU identity check), then decodes UTF-8 fail-closed.
  - Both `load_distributed_research_config` and `load_research_worker_config` read exclusively through `read_toml_file_bounded` (`0` raw `std::fs::read_to_string` calls anywhere in `alfars-distributed`).
- **Zero-`reqwest` Loopback URL Parser**: `parse_loopback_http_endpoint(raw: &str) -> Result<LoopbackHttpEndpoint, LabError>` (exact grammar and IPv4/IPv6 disambiguation specified in [http-worker-and-runtime.md §2.1](http-worker-and-runtime.md#21-strict-zero-reqwest-loopback-http-uri-parser-configrs)).

#### 5.2.3 `transfer.rs` (`-> {error}`) — Thin CAS Wrapper over Clean L1 `BlobStore`

Absorbs the protocol types formerly in `crates/alfars-persistence/src/legacy/research_transfer.rs` directly into `alfars-distributed` as **`pub(crate)`** (`0` external callers), delegating 100% of physical CAS storage, staging, streaming SHA-256 verification, `NOREPLACE` publication, reopen integrity, and quota enforcement to clean L1 `alfars_persistence::blob::BlobStore`:

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ResearchTransferMediaType {
    DataSnapshotManifest,
    DataSnapshotMember,
    MineDiscoveryPayload,
    MineDiscoveryCheckpoint,
    MineDiscoveryResult,
}

impl ResearchTransferMediaType {
    pub(crate) const fn as_str(self) -> &'static str;
    pub(crate) fn from_upload_header(value: &str) -> Result<Self, LabError>;
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ResearchTransferStoreConfig {
    pub(crate) root: PathBuf,
    pub(crate) max_blob_bytes: u64,
    pub(crate) max_total_bytes: u64,
    pub(crate) max_blob_count: usize,
    pub(crate) buffer_bytes: usize,
    pub(crate) max_task_allocation_bytes: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ResearchTransferBlobDescriptor {
    pub(crate) format_version: u16,
    pub(crate) sha256: String,
    pub(crate) byte_len: u64,
    pub(crate) media_type: ResearchTransferMediaType,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ResearchCoordinatorAuthorityBinding {
    pub(crate) format_version: u16,
    pub(crate) authority_id: ResearchCoordinatorAuthorityId, // L0b alfars-contracts
    pub(crate) journal_id: ResearchCoordinatorJournalId,     // L0b alfars-contracts
    pub(crate) journal_schema: String,
    pub(crate) warehouse_format_version: u16,
    pub(crate) warehouse_research_namespace: String,
    pub(crate) warehouse_root_fingerprint: String,
    pub(crate) transfer_root_fingerprint: String,
    pub(crate) credential_set_fingerprint: String,
    pub(crate) worker_policy_fingerprint: String,
}

#[cfg(target_os = "linux")]
pub(crate) struct ResearchCoordinatorAuthorityBindingInput<'a> {
    pub(crate) journal_root: &'a Path,
    pub(crate) journal_schema: &'a str,
    pub(crate) warehouse_format_version: u16,
    pub(crate) warehouse_research_namespace: &'a str,
    pub(crate) warehouse_root: &'a Path,
    pub(crate) transfer_root: &'a Path,
    pub(crate) credential_set_fingerprint: String,
    pub(crate) worker_policy_fingerprint: String,
}

#[derive(Clone)]
pub(crate) struct ResearchTransferStore {
    store: alfars_persistence::blob::BlobStore,
    max_blob_bytes: u64,
}

pub(crate) struct ResearchTransferStagedBlob {
    staged: alfars_persistence::blob::StagedBlob,
    descriptor: ResearchTransferBlobDescriptor,
}

impl ResearchTransferStore {
    pub(crate) fn open(config: &ResearchTransferStoreConfig) -> Result<Self, LabError>;
    pub(crate) fn root(&self) -> &Path;
    pub(crate) fn admit<R: Read>(
        &self,
        descriptor: &ResearchTransferBlobDescriptor,
        reader: &mut R,
    ) -> Result<ResearchTransferBlobDescriptor, LabError>;
    pub(crate) fn stage<R: Read>(
        &self,
        descriptor: &ResearchTransferBlobDescriptor,
        reader: &mut R,
    ) -> Result<ResearchTransferStagedBlob, LabError>;
    pub(crate) fn open_blob(
        &self,
        descriptor: &ResearchTransferBlobDescriptor,
    ) -> Result<std::fs::File, LabError>;
    /// Defect #6 single authoritative bounded reader: validates `descriptor.byte_len <= allocation_cap`,
    /// opens verified blob handle, reads at most `expected + 1` bytes via `.take(expected + 1)` with
    /// `EINTR` retry, and fails closed with `Integrity` if observed length != `expected`.
    pub(crate) fn read_blob_exact(
        &self,
        descriptor: &ResearchTransferBlobDescriptor,
        allocation_cap: usize,
    ) -> Result<Vec<u8>, LabError>;
}
```

- **Exact Invariants**:
  - **Root Admission**: On Unix (`#[cfg(not(windows))]`), enforces real non-symlink normalized directory with exact `0o700` mode via `open_dir_nofollow` + `fstat_fd` (eliminating `symlink_metadata` TOCTOU). On Windows (`#[cfg(windows)]`), opens `alfars_persistence::fs::windows::WindowsCacheContext::open(&config.root)`.
  - **Domain-Separated Identity Digests (Zero `sha2`)**: Computes `journal_id`, `warehouse_root_fingerprint`, `transfer_root_fingerprint`, and `authority_id` via `error::identity_digest` over L0a `Sha256Sink` using the exact existing domain prefixes (`b"alfars.research-coordinator-journal-v1\0"`, `b"alfars.research-coordinator-warehouse-root-v1\0"`, `b"alfars.research-coordinator-transfer-root-v1\0"`, `b"alfars.research-coordinator-authority-v1\0"`), preserving 100% bit-exact authority IDs across restarts.
  - **Defect #6 Bounded Blob Reads**: Every caller in `authority.rs`, `task_exec.rs`, `coordinator/wave.rs`, `coordinator/sessions.rs`, and `worker.rs` replaces unbounded `file.read_to_end(&mut bytes)` with `transfer_store.read_blob_exact(descriptor, allocation_cap)` (which uses `file.take(descriptor.byte_len.saturating_add(1))` + exact `bytes.len() == expected` verification).
  - **Migrated Tests**: All `5` CAS atomicity/deduplication/collision/stale-temp unit tests from deleted `crates/alfars-persistence/src/legacy/research_transfer.rs:465–662` move into `transfer.rs` `#[cfg(test)]` (calling `alfars_persistence::fs::windows::secure_test_cache_root` on Windows).

---

### 5.3 Depth 2 — Authority Persistence & Portable Task Execution (`authority.rs`, `task_exec.rs`)

#### 5.3.1 `authority.rs` (`-> {error, types, config, transfer}`, `pub(crate)`)

Owns `DistributedResearchJournal`, `FactorWarehouseCoordinatorAuthority`, constant-time `CredentialRoster`, and atomic journal/audit commit ordering:

1. **Identical Production & Test Journal Schema**:
   - `DistributedResearchJournal` contains strictly the `18` persistent fields (`format_version`, `coordinator_generation`, `next_wave_sequence`, `next_session_ordinal`, `specs`, `waves`, `snapshot_descriptors`, `snapshot_datasets`, `task_envelopes`, `task_checkpoints`, `task_results`, `directed_candidates`, `admissions`, `tasks`, `sessions`, `session_ordinals`, `drain_receipts`, `worker_wave_assignments`) with `#[serde(deny_unknown_fields)]` and **zero** `#[cfg(test)]` fields (`performance_abandons` deleted).
2. **Constant-Time Full-Roster Credential Verification (Defect #4)**:
   - `pub(crate) struct CredentialRoster { entries: Vec<(String, [u8; 32])> }` built at coordinator open by decoding each admitted 64-char hex `credential_sha256` into `[u8; 32]` (validated fail-closed during `DistributedResearchLaunchConfig::validate()`).
   - `pub(crate) fn authenticate(&self, candidate_sha256: &[u8; 32]) -> Result<String, LabError>`:
     - Computes constant-time 32-byte equality `fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> u8` via full 32-byte XOR fold (`let mut diff = 0u8; for i in 0..32 { diff |= a[i] ^ b[i]; } diff`).
     - Iterates across **every** entry in `self.entries` without early return or short-circuiting (`for (idx, (_, expected)) in self.entries.iter().enumerate()`), recording `matched_idx` only when `ct_eq_32(expected, candidate_sha256) == 0`.
     - After the full roster pass completes, returns `Ok(self.entries[idx].0.clone())` if matched, else `Err(distributed_error(AuthenticationFailed, "worker credential is not admitted"))`.
3. **Copy-on-Write Atomic Journal & Audit Commit Ordering (Defect #8)**:
   - **Retire In-Place `persist(&self)`**: Delete `persist(&self)` completely so NO coordinator transition can ever mutate `self.journal` in place before durable persistence (fixing baseline `create_mining_snapshot` at `research.rs:2874–2885` and `create_mining_wave` at `research.rs:2920–2954`).
   - **Atomic Two-Step Staging (`commit_journal_and_audits`)**:
     ```rust
     pub(crate) struct PendingCoordinationAudit {
         pub(crate) kind: ResearchCoordinationAuditKind,
         pub(crate) wave_id: Option<MiningWaveId>,
         pub(crate) worker_id: Option<ResearchWorkerId>,
         pub(crate) session_id: Option<ResearchWorkerSessionId>,
         pub(crate) task_id: Option<ResearchTaskId>,
         pub(crate) fencing_epoch: Option<u64>,
         pub(crate) owner_ids: Vec<String>,
         pub(crate) error: Option<DistributedResearchErrorCode>,
     }
     ```
     For every durable state transition:
     1. Clone `let mut next = self.journal.clone();` and apply all mutations exclusively to `next`.
     2. **Pre-encode & validate** all `PendingCoordinationAudit` payloads against `canonical_json_to_vec_bounded(..., MAX_RESEARCH_AUDIT_BYTES)` and UTF-8 checks **before** touching disk, so malformed/oversize audit payloads fail closed with zero disk or in-memory mutation.
     3. Persist `next` atomically via `CheckpointStore::from_research_local(&self.journal_store).save(&Checkpoint::new("distributed-research.journal.v1"), &encoded_journal_bytes)` (backed by L1 atomic publication + fsync).
     4. Append each pre-encoded `AuditPayload::Structured` event to `lab.audit_engine_mut()`.
        - If an audit append fails after the journal checkpoint write (e.g., disabled signer or WAL storage fault), attempt best-effort rollback of the checkpoint to the previous serialized `self.journal` bytes, **do not** swap `self.journal = next` (or swap in-memory state only on success so live coordinator state never silently advances past an un-audited failure), and return the audit error fail-closed.
     5. Only after both journal save and audit appends succeed, commit `self.journal = next` and apply companion in-memory maps (`monotonic_deadlines`, `session_capacities`, `snapshots`).
4. **Snapshot Reload on Restart**:
   - Replaces unbounded `file.read_to_end(&mut bytes)` (`research.rs:1794`) with `transfer_store.read_blob_exact(descriptor, launch.journal_max_task_allocation_bytes)?`.

#### 5.3.2 `task_exec.rs` (`-> {error, types, transfer}`, `pub(crate)`)

- Owns `pub(crate) struct ExecutedResearchTask`, `pub(crate) fn execute_cached_research_task(...)`, `pub(crate) fn mine_semantic_task_fingerprint(...)`, `pub(crate) fn mine_payload_matches_envelope(...)`, and `pub(crate) fn committed_mine_payload(...)`.
- Replaces `read_cached_blob`'s unbounded `read_to_end` (`research.rs:1351`) with `transfer_store.read_blob_exact(...)`.
- Replaces all `sha2::Sha256::digest` calls (`research.rs:1532, 1543, 1619`) with `error::sha256_hex_bytes(...)` over L0a `Sha256Sink`.

---

### 5.4 Depth 3 — `DistributedResearchCoordinator` (`coordinator.rs` + `coordinator/{lifecycle, snapshot, wave, sessions}.rs`)

- **Struct Encapsulation (`coordinator.rs`)**:
  - `pub struct DistributedResearchCoordinator` exposes **ZERO `pub` fields** — all `14` fields (`journal`, `journal_store`, `transfer_store`, `snapshots`, `worker_policy`, `credential_roster: CredentialRoster`, `listen`, `running`, `listener`, `monotonic_deadlines`, `monotonic_origin`, `last_monotonic_tick`, `session_capacities`, `authority`) are strictly **`pub(crate)`** (eliminating all unnameable `pub` fields and deleting all `6` `#[cfg(test)]` `benchmark_*` fields).
- **Submodule & Visibility Split**:

| Submodule | `pub` Methods (External Callers Cited) | `pub(crate)` Methods (Internal / HTTP / Test Only) |
|---|---|---|
| `coordinator/lifecycle.rs` | `is_running(&self)` (`alfars-py/src/lab.rs:340`); `start_research_coordinator(&mut self, lab: &mut AlfarsLab)` (`alfars-py/src/ns/cluster.rs:103`, `runtime.rs`); `research_listener_clone(&self)` (`alfars-py/src/ns/cluster.rs:105`, `runtime.rs`); `research_coordinator_endpoint(&self)` (`alfars-py/src/ns/cluster.rs:95`, `http.rs`); `stop_research_coordinator(&mut self)` (`alfars-py/src/ns/cluster.rs:131`, `runtime.rs`) | `open`, `force_close_listener` (for `Drop` cleanup), `commit_journal_and_audits`, `append_research_audit`, `monotonic_now`, `expired_tasks`, `validate_live_lease`, `validate_blob_authorization` |
| `coordinator/snapshot.rs` | `create_mining_snapshot(&mut self, lab: &mut AlfarsLab, dataset: &str, profile: &FactorResearchProfile, limits: &DistributedTaskLimits)` (`alfars-py/src/ns/cluster.rs:75`) — uses `alfars_lab::legacy::factor_warehouse::derive_cn_daily_research_scope_id` & copy-on-write `persist_journal(&next)` | — |
| `coordinator/wave.rs` | `create_mining_wave(&mut self, lab: &mut AlfarsLab, spec: &MiningWaveSpec)` (`alfars-py/src/ns/cluster.rs:156`); `mining_wave(&self, id: &MiningWaveId)` (`alfars-py/src/ns/cluster.rs:168`); `start_mining_discovery(&mut self, lab: &mut AlfarsLab, id: &MiningWaveId)` (`alfars-py/src/ns/cluster.rs:180`); `close_mining_discovery(&mut self, lab: &mut AlfarsLab, id: &MiningWaveId)` (`alfars-py/src/ns/cluster.rs:226`); `admit_mining_wave(&mut self, lab: &mut AlfarsLab, id: &MiningWaveId)` (`alfars-py/src/ns/cluster.rs:238`) — uses `distributed_mine_candidate_spec` & `read_blob_exact` | — |
| `coordinator/sessions.rs` | `research_workers(&self, maximum: usize)` (`alfars-py/src/ns/cluster.rs:197`); `drain_research_worker(&mut self, lab: &mut AlfarsLab, worker_id: &ResearchWorkerId)` (`alfars-py/src/ns/cluster.rs:214`) | `authenticate_research_credential(&self, sha256: &[u8; 32])`, `research_session_node`, `open_research_task_blob`, **`prepare_blob_upload`** & **`commit_blob_upload`** (lock-free 2-phase `PUT /v1/blobs`!), `register_research_worker`, `lease_research_tasks`, `renew_research_task`, `checkpoint_research_task`, `commit_research_task`, `research_task_status` (replaces unbounded `file.read_to_end` with `read_blob_exact`) |

- **Elimination of `from_distributed_config` Duplication**:
  - In Stage 1a–1b, `pub fn from_distributed_config(...)` lives in `runtime.rs` (re-exported at `lib.rs` for `alfars-py/src/lab.rs:526`).
  - In Stage 2, once `alfars-py/src/lab.rs:513–536` adopts `open_distributed_coordinator_from_toml`, `from_distributed_config` narrows to **`pub(crate)`** inside `runtime.rs` (`0` remaining external callers).

---

### 5.5 Exhaustive Crate-Root Public Surface (`crates/alfars-distributed/src/lib.rs`)

Every `pub` item exported from `crates/alfars-distributed/src/lib.rs` in the steady-state Stage 2 architecture has a verified external production caller (`0` speculative exports, `0` `unreachable_pub`):

| Exported Path in `lib.rs` | Defining Module | Concrete External Production Callers (`crate/file:line`) |
|---|---|---|
| `pub mod coordination_audit` (`RESEARCH_COORDINATION_AUDIT_SCHEMA`, `ResearchCoordinationAuditKind`, `ResearchCoordinationAudit`, `replay_research_coordination`) | `coordination_audit.rs` | `crates/alfars-distributed/tests/coordination_audit_replay.rs:13–15`; Stage 3 `crates/alfars-py/src/audit.rs` (`alfars.replay_coordination_audit`) |
| `pub use alfars_contracts::domain_ids::distributed::{DistributedResearchErrorCode, MiningWaveId, MiningWaveSpecId, ResearchWorkerId, ResearchWorkerSessionId}` | Re-export (L0b) | `crates/alfars-py/src/ns/cluster.rs:10`, `crates/alfars-py/src/cluster_warehouse.rs` (types appearing in public `MiningWave` / `MiningWaveSpec` / `ResearchWorkerSession` / `ResearchWorkerDrainReceipt` fields) |
| `pub use coordinator::DistributedResearchCoordinator` | `coordinator.rs` | `crates/alfars-py/src/lab.rs:89,134,340`; `crates/alfars-py/src/ns/cluster.rs:10–241` |
| `pub use http::CoordinatorServerHandle` *(Stage 2; replaces `serve_research_listener`)* | `http.rs` | `crates/alfars-py/src/lab.rs:90`; `crates/alfars-py/src/ns/cluster.rs:85–148` |
| `pub use runtime::{open_distributed_coordinator_from_toml, run_research_coordinator_until}` *(Stage 1a introduces `run_research_coordinator_until`; Stage 2 introduces `open_distributed_coordinator_from_toml` and narrows `load_distributed_research_config` / `from_distributed_config` / `DistributedResearchLaunchConfig` to `pub(crate)`)* | `runtime.rs` | `open_distributed_coordinator_from_toml`: `crates/alfars-py/src/lab.rs:513–536`; `run_research_coordinator_until`: `crates/alfars-cli/src/bin/alfars_coordinator.rs:8` |
| `pub use types::{DistributedTaskLimits, MiningWave, MiningWaveSpec, MiningWaveState, ResearchWorkerArchitecture, ResearchWorkerBuild, ResearchWorkerCapability, ResearchWorkerCompute, ResearchWorkerDrainReceipt, ResearchWorkerOperatingSystem, ResearchWorkerPlatform, ResearchWorkerSession, ResearchWorkerState}` | `types.rs` | `crates/alfars-py/src/cluster_warehouse.rs:144–609`; `crates/alfars-py/src/ns/cluster.rs:15–16`; `crates/alfars/src/lib.rs:137–141` |
| `pub use worker::run_research_worker` | `worker.rs` | `crates/alfars-cli/src/bin/alfars_worker.rs:8` |

*(Temporary Stage 1a–1b transition exports removed in Stage 2: `DistributedResearchLaunchConfig`, `load_distributed_research_config`, `from_distributed_config`, `serve_research_listener` — all four are replaced in the same Stage 2 commit that wires `CoordinatorServerHandle` and `open_distributed_coordinator_from_toml` into `crates/alfars-py`.)*

---

## 6. Stage 2 Vertical Absorption Contracts (`Replace-Don't-Append`)

Every absorbed capability below MUST replace its L4 duplicate in `crates/alfars-py` / `crates/alfars-cli` in the **same Stage 2 commit** (zero parallel stacks).

### 6.1 Absorption #1 — `CoordinatorServerHandle` (`crates/alfars-distributed/src/http.rs`)

Replaces manual `ResearchServer { stop, thread }` thread spawning in `crates/alfars-py/src/lab.rs:94–97` and `crates/alfars-py/src/ns/cluster.rs:108–146`, as well as inline thread management in `crates/alfars-distributed/src/runtime.rs`:

```rust
/// Owning, joinable handle to a running loopback HTTP/1.1 coordinator listener
/// and its tracked connection worker pool.
pub struct CoordinatorServerHandle { /* stop, endpoint, accept_thread */ }

impl CoordinatorServerHandle {
    /// Spawns the hardened HTTP/1.1 accept loop on a named OS thread (`"alfars-research-accept"`),
    /// binding it to `stop` so external callers (Python `stop()`/`Drop` or CLI signal handlers)
    /// can trigger deterministic shutdown.
    pub fn spawn(
        lab: Arc<Mutex<AlfarsLab>>,
        distributed: Arc<Mutex<Option<DistributedResearchCoordinator>>>,
        listener: TcpListener,
        stop: Arc<AtomicBool>,
    ) -> Result<Self, LabError>;

    /// Returns the bound `host:port` endpoint string (e.g. `"127.0.0.1:41234"`).
    #[must_use]
    pub fn endpoint(&self) -> &str;

    /// Signals the accept loop to stop accepting new connections without blocking.
    pub fn signal_stop(&self);

    /// Signals stop, joins the accept thread, and waits for every in-flight connection
    /// handler thread to finish before returning the accept loop's exit status.
    pub fn stop(mut self) -> Result<(), LabError>;

    /// Blocks until the accept thread exits (e.g., when an external signal flips `stop`
    /// or a fatal accept error occurs) and joins every in-flight connection handler thread.
    pub fn wait_until_stopped(mut self) -> Result<(), LabError>;
}

impl Drop for CoordinatorServerHandle {
    fn drop(&mut self) {
        // Non-panicking best-effort: signal_stop() + join accept_thread (which joins all workers).
    }
}
```

- **Concrete Production Callers**: `crates/alfars-py/src/lab.rs:90` (`research_server: Arc<Mutex<Option<CoordinatorServerHandle>>>`), `crates/alfars-py/src/ns/cluster.rs:85–148` (`ClusterNS::start` / `ClusterNS::stop`), `crates/alfars-distributed/src/runtime.rs` (`run_research_coordinator_until`).
- **Deleted Duplicates**: `ResearchServer` struct in `crates/alfars-py/src/lab.rs:94–97`; crate-root `pub use http::serve_research_listener` (narrowed to `pub(crate)`).

### 6.2 Absorption #2 — `open_distributed_coordinator_from_toml` (`crates/alfars-distributed/src/runtime.rs`)

Replaces duplicated TOML config loading, `AssembledDataEnv` + `FactorWarehouseConfig` + `FactorResearchProfile` assembly, and `AuditEngine` / `AlfarsLab` / `DistributedResearchCoordinator` startup in `crates/alfars-py/src/lab.rs:513–536` and `crates/alfars-distributed/src/coordinator.rs:41–55`:

```rust
/// Loads `config_path` via bounded `O_NOFOLLOW` TOML parsing.
///
/// - Returns `Ok(None)` when the config file is a valid `version = 1` shared TOML
///   without a `[distributed_research]` table (allowing callers such as `PyLab::from_config`
///   to fall through to non-distributed lab startup).
/// - Returns `Ok(Some((lab, coordinator)))` when `[distributed_research]` is present,
///   after validating `[data]` and `[factor_warehouse]` + profile and opening the
///   single-authority coordinator on Linux (failing closed with `UnsupportedCapability`
///   on non-Linux platforms).
pub fn open_distributed_coordinator_from_toml(
    config_path: &Path,
) -> Result<Option<(AlfarsLab, DistributedResearchCoordinator)>, LabError>;
```

- **Exact Error Contract**:
  - Missing `[factor_warehouse]` or `[factor_warehouse.research]` profile when `[distributed_research]` is present -> `LabError::DistributedResearch { code: InvalidRequest, detail: "[distributed_research] requires [factor_warehouse] and its profile" }` (mapped to `PyValueError` in `alfars-py`, preserving exact exception type of `lab.rs:520`!).
  - Data config error -> `LabError::DistributedResearch { code: InvalidRequest, detail: format!("coordinator Data startup failed: {error:?}") }` (mapped to `PyValueError`).
  - Non-Linux platform when `[distributed_research]` is present -> `LabError::DistributedResearch { code: UnsupportedCapability, detail: "research coordinator authority requires Linux" }`.
- **Concrete Production Callers**: `crates/alfars-py/src/lab.rs:513–536` (`PyLab::from_config`), `crates/alfars-distributed/src/runtime.rs` (`run_research_coordinator_until`).
- **Retired Root Exports**: `DistributedResearchLaunchConfig`, `load_distributed_research_config`, and `from_distributed_config` narrow to `pub(crate)`.

### 6.3 Absorption #3 — `MiningWaveSpec::from_raw_ids` (`crates/alfars-distributed/src/types.rs`)

Replaces binding-layer parsing of `FactorResearchScopeId` and legacy `alfars_data::legacy::research::MiningDataSnapshotId` inside `crates/alfars-py/src/cluster_warehouse.rs:281–300`:

```rust
impl MiningWaveSpec {
    /// Parses raw lowercase SHA-256 `research_scope_id` and `data_snapshot_id` strings
    /// and constructs a validated, content-addressed `MiningWaveSpec`.
    pub fn from_raw_ids(
        research_namespace: String,
        profile: FactorResearchProfile,
        research_scope_id: impl Into<String>,
        data_snapshot_id: impl Into<String>,
        discovery_requests: Vec<MineRunRequest>,
        limits: DistributedTaskLimits,
    ) -> Result<Self, LabError>;
}
```

- **Error Mapping**: Invalid `research_scope_id` or `data_snapshot_id` returns `LabError::DistributedResearch { code: InvalidRequest, detail: ... }` (mapped to `PyValueError` by `lab_err`, preserving exact exception type of `cluster_warehouse.rs:284,287` while removing `alfars_data::legacy::research::MiningDataSnapshotId` from `alfars-py/src/cluster_warehouse.rs`!).
- **Concrete Production Caller**: `crates/alfars-py/src/cluster_warehouse.rs:273–301` (`PyMiningWaveSpec::new`).

### 6.4 Absorption #4 — Exhaustive `as_str()` Enum Codecs (`alfars-contracts` & `alfars-distributed::types`)

Provides single-source-of-truth, compile-time-exhaustive `pub const fn as_str(self) -> &'static str` methods matching `#[serde(rename_all = "snake_case")]` across all distributed enums:

| Enum Type | Owning Module | Exact Exhaustive String Mapping | Concrete Production Callers (`crate/file:line`) |
|---|---|---|---|
| `DistributedResearchErrorCode` | L0b `alfars_contracts::domain_ids::distributed` | All `19` snake_case variants (e.g., `AuthorityBusy => "authority_busy"`) | `crates/alfars-py/src/conversions.rs:116–141`; `crates/alfars-py/src/cluster_warehouse.rs:425–429` *(fixes `"authoritybusy"` bug!)*; Stage 3 `crates/alfars-py/src/audit.rs` |
| `MiningWaveState` | `alfars_distributed::types` | `Draft => "draft"`, `Discovering => "discovering"`, `DiscoveryClosed => "discovery_closed"`, `Admitting => "admitting"`, `Published => "published"`, `Aborted => "aborted"` | `crates/alfars-py/src/cluster_warehouse.rs:363–372, 394, 451` |
| `ResearchWorkerState` | `alfars_distributed::types` | `Active => "active"`, `Draining => "draining"`, `Offline => "offline"` | `crates/alfars-py/src/cluster_warehouse.rs:465–471, 497, 556, 585, 604` |
| `ResearchWorkerOperatingSystem` | `alfars_distributed::types` | `Linux => "linux"`, `Windows => "windows"` | `crates/alfars-py/src/cluster_warehouse.rs:520–525` |
| `ResearchWorkerArchitecture` | `alfars_distributed::types` | `X86_64 => "x86_64"` | `crates/alfars-py/src/cluster_warehouse.rs:527–529` *(removes hardcoded literal)* |
| `ResearchWorkerCompute` | `alfars_distributed::types` | `Cpu => "cpu"` | `crates/alfars-py/src/cluster_warehouse.rs:535–537` *(removes hardcoded literal)* |
| `ResearchWorkerCapability` | `alfars_distributed::types` | `CpuMineDataCacheV1 => "cpu_mine_data_cache_v1"` | `crates/alfars-py/src/cluster_warehouse.rs:539–545` *(removes hardcoded literal)* |
| `ResearchTransferMediaType` *(crate-internal `pub(crate)`)* | `alfars_distributed::transfer` | `DataSnapshotManifest => "data_snapshot_manifest"`, `DataSnapshotMember => "data_snapshot_member"`, `MineDiscoveryPayload => "mine_discovery_payload"`, `MineDiscoveryCheckpoint => "mine_discovery_checkpoint"`, `MineDiscoveryResult => "mine_discovery_result"` | `crates/alfars-distributed/src/http.rs` & `crates/alfars-distributed/src/worker.rs` *(deduplicates `media_type_name` and `media_name`)* |

---

## 7. Stage 1b Strict Lint Ratchet (`16th / 21`, 100% L3 Complete) & `--lib` CI Revival

### 7.1 Honest Elimination of All Strict Lint Debt

Locking `crates/alfars-distributed/src/lib.rs` into `tools/policy.toml [strict_lint_ratchet]` adds the full 7-lint crate attribute:

```rust
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        unreachable_pub,
        unused_crate_dependencies,
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::print_stdout,
        clippy::print_stderr,
        clippy::unused_self,
        clippy::allow_attributes_without_reason,
    )
)]
```

| Baseline Lint Category | Baseline Count | Stage 1b Honest Fix |
|---|---|---|
| Pure-production `.expect()` | `24` (after Golden-4 deletion: `http.rs:400`, `research.rs:335, 4260, 4295, 4316, 4329, 4642, 4756, 4974, 5128, 5235, 5299, 5464`, etc.) | Replace every `.expect()` with `.ok_or_else(|| distributed_error(Internal / Integrity, ...))?` or `let Some(...) = ... else { return Err(...); };` |
| Production `assert!` | `1` (`http.rs:111`) | Change `ConnectionAdmission::new(maximum: NonZeroUsize)` (compile-time non-zero invariant via `NonZeroUsize::new(MAX_IN_FLIGHT_CONNECTIONS)`) |
| `clippy::unused_self` | `2` (`worker.rs:212, 313`) | Convert `ResearchHttpClient::{read_head, read_body}` to associated/free functions taking `stream` & `deadline` |
| Bare `#[allow(...)]` without `reason` | `2` (`research.rs:169, 2343`) | Add explicit `reason = "..."` on `DistributedTaskLimits::new`; replace 9-arg `append_research_audit` with `PendingCoordinationAudit` struct (removing the `#[allow]` completely!) |
| `unreachable_pub` & unnameable `pub` fields | `20` items + `14` fields on `DistributedResearchCoordinator` | Apply exact `pub` vs `pub(crate)` matrix (§5.1–§5.5) and make all `DistributedResearchCoordinator` fields `pub(crate)` |

### 7.2 `--lib` Compile Fixes, Offline CI Wiring & `public_api_contract.rs`

1. **Fix All `38` Pre-Existing `--lib` Compile Errors**: Update unit tests migrated from `research.rs` for current `alfars-core` / `alfars-lab` APIs (`DateRange::start()` / `end()`, `Date::try_from(TradingDate)`, explicit `LegacyLabTaskGraphExt` imports, direct `(AlfarsLab, DistributedResearchCoordinator)` instead of deleted `DistributedLab`).
2. **Gate Real Tushare-Lake Tests Cleanly**: Mark the `11` tests requiring a local authentic Tushare lake (`authentic_execution()`) with `#[ignore = "requires local Tushare lake (ALFARS_TEST_TUSHARE_ROOT)"]` so offline `cargo test -p alfars-distributed --lib` passes deterministically in hermetic CI without touching external market directories.
3. **New External Integration Suite (`crates/alfars-distributed/tests/public_api_contract.rs`)**: Tests the external crate-root public surface (`DistributedTaskLimits` bounds, `MiningWaveSpec::from_raw_ids`, exhaustive `as_str()` enum codecs, `open_distributed_coordinator_from_toml` error/none paths, `CoordinatorServerHandle` start/stop/drop, and `run_research_coordinator_until` / `run_research_worker` non-Linux & invalid-config contracts).
4. **Makefile & CI Enrollment**: Wire `cargo test -p alfars-distributed --lib` and `cargo test -p alfars-distributed --test '*'` (running both `coordination_audit_replay.rs` and `public_api_contract.rs`) into `Makefile` and `.github/workflows/ci.yml`.

---

## 8. Future Extensions (Do Not Implement Yet)

- **Retirement of the `4` Retained Upstream Coordinator-Mining Legacy Bridges**: Once L4 Python distributed mining endpoints migrate off W2/W3 `FactorWarehouseConfig` / `TaskGraph` / `MiningDataSnapshotManifest` onto clean declarative factor-warehouse pipelines, `alfars-distributed` can exit its remaining `4` allowlists (`alfars_data::legacy::research`, `alfars_lab::legacy::{task_graph, factor_warehouse, local_mine_legacy}`) and delete the two relocated helpers in `alfars-lab::legacy::factor_warehouse`.
- **Multi-Architecture & GPU Worker Capabilities**: Extending `ResearchWorkerArchitecture` (e.g., `Aarch64`) and `ResearchWorkerCompute` / `ResearchWorkerCapability` (e.g., GPU mining) is deferred until deterministic cross-architecture floating-point parity proofs exist; exhaustive `as_str()` codecs and `cfg!(target_arch)` fail-closed checks are structured so new variants are compile-time checked everywhere.
