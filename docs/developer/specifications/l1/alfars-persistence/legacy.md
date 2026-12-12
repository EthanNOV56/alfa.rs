# `alfars-persistence::legacy` Quarantine Specification (Retired · 100% Deleted)

> **Status: RETIRED & 100% DELETED ([ADR-020](../../../decisions/ADR-020-l3-session-orchestrator-lab-decomposition.md) Stage 1a & [ADR-021](../../../decisions/ADR-021-l3-distributed-coordination-decomposition.md) Stage 1a)** — `legacy::lab_compat` (`-134` LOC) was deleted in [ADR-020](../../../decisions/ADR-020-l3-session-orchestrator-lab-decomposition.md) Stage 1a, and the final two submodules `legacy::research_transfer` (`-663` LOC) and `legacy::worker_protocol` (`-1,933` LOC) together with `crates/alfars-persistence/src/legacy.rs` (`-9` LOC), Windows `rand`, `PersistenceError::{TransferIntegrity, TransferLimit}`, all `alfars_persistence::legacy::*` allowlists (`28 → 26`), and the `24`-type `legacy_forbid_inherent_impls` policy block (`10 → 9`) were **100% deleted** in [ADR-021](../../../decisions/ADR-021-l3-distributed-coordination-decomposition.md) Stage 1a, making `alfars-persistence` the workspace's **first 100% legacy-free L1 crate** (and sole workspace owner of `lz4`, `winsafe`, `zeroize`, and `windows-permissions`). This document is retained strictly as a historical retirement record.
> Layer: **L1 Quarantine (`alfars-persistence::legacy` — Retired)** · Architecture: [alfars-persistence.md](../../../architecture/modules/l1/alfars-persistence.md) · Governing ADRs: [ADR-009](../../../decisions/ADR-009-l1-control-plane-persistence-decomposition.md) / [ADR-020](../../../decisions/ADR-020-l3-session-orchestrator-lab-decomposition.md) / [ADR-021](../../../decisions/ADR-021-l3-distributed-coordination-decomposition.md)

This specification defines the isolated quarantine boundary for misplaced L3/domain-specific protocols inside `alfars-persistence` that retain active external callers (`alfars_persistence::legacy::{research_transfer, worker_protocol, lab_compat}`), its mechanical CI policy gates in `tools/policy.toml`, its minimal retained symbol inventory, and the exact exit criteria governing deletion of each module.

---

## 1. Structural Isolation Invariants

1. **Strictly One-Way Dependency (`legacy → core`, zero `core → legacy`)**:
   - Modules under `crates/alfars-persistence/src/legacy/` may import from core domains `{error, fs, compress, atomic, blob, checkpoint, wal}`.
   - **Zero** modules in core `{error, fs, compress, atomic, blob, checkpoint, wal}` may import `crate::legacy::*` (0 internal seams permitted, unlike temporary `alfars-data` Stage-3 seams).
2. **Zero Inherent Core `impl` Blocks**:
   - `legacy/` modules MUST NEVER define inherent `impl <CoreType>` blocks for any core persistence type (`CheckpointStore`, `BlobStore`, `WalStore`, `UnixStableDirectory`, `UnixDirectoryChain`, `WindowsStableDirectory`, `WindowsStableFile`, `WindowsCacheContext`, `ScratchDirectory`, `ExclusiveFileLock`, etc. — 24 protected core types in `tools/policy.toml`).
   - All quarantined functionality MUST be exposed as standalone functions, explicit wrapper structs, or extension traits strictly inside `legacy/`.
3. **Crate-Level Policy Allowlists**:
   - `tools/policy.toml` enforces exact per-submodule caller allowlists via `tools/check_policy.py`. Any import from a non-allowlisted crate fails `make check`.
4. **No New Features & Monotonic Shrinkage**:
   - Only bug fixes or migration shims required to drain active callers out of `legacy/` are permitted. Every zero-caller symbol is directly deleted in Stage 1 rather than moved into `legacy/`.

---

## 2. Mechanical Policy Gates (`tools/policy.toml`)

Enforced rules in `tools/policy.toml` (verified by `tools/check_policy.py` on every `make check`):

```toml
[architecture.legacy_quarantine]
"alfars_persistence::legacy::research_transfer" = [
    "alfars-distributed",
    "alfars-warehouse",
    "alfars-audit",
]
"alfars_persistence::legacy::worker_protocol" = [
    "alfars-distributed",
]
"alfars_persistence::legacy::lab_compat" = [
    "alfars-lab",
    "alfars-audit",
]

[architecture.legacy_forbid_inherent_impls]
"crates/alfars-persistence/src/legacy" = [
    "AtomicStageDir",
    "BlobStore",
    "CheckpointStore",
    "CorpusDirectory",
    "ExclusiveFileLock",
    "Lz4StreamEncoder",
    "PersistenceStore",
    "ResearchLocalPersistenceStore",
    "ScratchDirectory",
    "SecretBytes",
    "StagedBlob",
    "UnixBoundLockFile",
    "UnixDirectoryChain",
    "UnixFsStat",
    "UnixLockMode",
    "UnixOpenFlags",
    "UnixStableDirectory",
    "UnixStat",
    "WalStore",
    "WindowsCacheContext",
    "WindowsCredentialFile",
    "WindowsStableDirectory",
    "WindowsStableFile",
    "WindowsStableInput",
]
```

*(Additionally, `tools/policy.toml` enforces zero `[architecture.legacy_internal_seams]` for `alfars_persistence::legacy::*`.)*

---

## 3. Quarantined Submodule Inventory & Direct-Delete Exclusions

### 3.1 `legacy::research_transfer`

- **Policy Allowlist**: `["alfars-distributed", "alfars-warehouse", "alfars-audit"]`
- **Active External Callers**:
  - `alfars-distributed/src/research.rs`: uses `ResearchTransferMediaType`, `ResearchTransferBlobDescriptor`, `ResearchTransferStore`, `ResearchTransferStoreConfig`, `ResearchCoordinatorAuthorityId`, `ResearchCoordinatorJournalId`, `ResearchCoordinatorAuthorityBinding`, `ResearchCoordinatorAuthorityBindingInput`.
  - `alfars-audit/src/event.rs`: uses `ResearchCoordinatorAuthorityId`.
  - `alfars-warehouse/src/storage.rs` (tests): constructs `ResearchTransferStoreConfig`, `ResearchTransferStore`, `ResearchCoordinatorAuthorityBinding`.
- **Minimal Retained Symbols**:
  - `ResearchTransferMediaType` (`DataSnapshotManifest`, `DataSnapshotMember`, `MineDiscoveryPayload`, `MineDiscoveryCheckpoint`, `MineDiscoveryResult`)
  - `ResearchCoordinatorAuthorityId`
  - `ResearchCoordinatorJournalId`
  - `ResearchCoordinatorAuthorityBinding`
  - `ResearchCoordinatorAuthorityBindingInput` (`#[cfg(target_os = "linux")]`)
  - `ResearchTransferStoreConfig`, `ResearchTransferBlobDescriptor`, `ResearchTransferStagedBlob`, `ResearchTransferStore` (thin quarantined protocol wrapper delegating 100% of physical CAS operations directly to core `blob::BlobStore`, with zero duplicate CAS engine and zero direct `rustix::` calls)
- **Physical Core Extracted Out**: Pure SHA-256 streaming staging, `rename_no_replace` publication, bounded reopen verification, and quota enforcement live exclusively in core `blob` (zero media types or authority bindings).

### 3.2 `legacy::worker_protocol`

- **Policy Allowlist**: `["alfars-distributed"]`
- **Active External Callers**:
  - `alfars-distributed/src/golden4_operator.rs`: calls `seal_worker_root`, `provision_worker_credential` (plus `WindowsCacheContext` and `WindowsStableInput`/`open_stable_input` which belong to physical `fs::windows`).
- **Minimal Retained Symbols**:
  - `provision_worker_credential` (enforces 43-byte canonical unpadded base64url encoding of 32 bytes + `"credential"` filename + `.credential-<32hex>.tmp` temp shape)
  - `seal_worker_root` (worker-specific root sealing + DACL policy wrapper)
  - `inspect_pe_shape` (Windows PE executable header/section shape inspection — an execution-plane binary validator, not a persistence primitive)
  - Test helpers tied strictly to worker credential fixture provisioning (`secure_test_cache_root`, `secure_test_cache_root_read_only`, `secure_test_credential`)
- **Physical Core Extracted Out**: `WindowsStableDirectory`, `WindowsStableFile`, `WindowsCacheContext`, `WindowsStableInput`, `WindowsFileIdentity`, `WindowsNodeKind`, `WindowsPublishError`, `WindowsExecutionError`, `WindowsExecutionPathShape`, CR-183a scratch estimators, and generic `fs::credential::read_secret_bytes` live in core `fs::windows` / `fs::credential`.

### 3.3 `legacy::lab_compat`

- **Policy Allowlist**: `["alfars-lab", "alfars-audit"]`
- **Active External Callers**:
  - `alfars-lab/src/lib.rs`: calls `exchange::{publish_staging, load_staging, load_production, deploy_to_production}` and `event_log::EventLogStore::read`.
  - `alfars-audit/src/exchange.rs`: reads `exchange::AUDIT_PREFIX`.
- **Minimal Retained Symbols**:
  - `exchange::STAGING_PREFIX`, `exchange::PRODUCTION_PREFIX`, `exchange::AUDIT_PREFIX`
  - `exchange::{publish_staging, deploy_to_production, load_staging, load_production}` (thin prefix-forwarding helpers over `CheckpointStore`)
  - `event_log::Offset`, `event_log::EventLogStore::{new, read}` (read-only compatibility shim for remaining `alfars-lab` caller; durable audit trails now use `alfars-audit::wal_log::AuditWalLog` backed by `alfars_persistence::wal::WalStore`)
- **Directly Deleted in Stage 1 (0 External Callers — NEVER moved into `legacy/`)**:
  - `exchange::ExecutionSnapshot` (deletes sole `alfars-contracts` DTO dependency)
  - `exchange::latest_staging_version` (0 external callers; always returned `None`)
  - `event_log::BackpressureMode`, `event_log::BackpressureDecl`, `event_log::EventLogStore::append` (0 external callers; retiring the in-memory `Vec` append stub)
  - `checkpoint::{ConsumerOffset, BatchSnapshot, CacheInvalidation, BatchPublisher}`
  - Entire dead prototype modules: `artifact`, `cache`, `chunk`, `config`, fake `gc`, `keys`, and `experiment` (after direct-cutting `alfars-lab`'s single `code_git_hash()` call to `alfars_core::provenance::git_hash()`).

---

## 4. Exit Criteria & Retirement Roadmap

| Quarantine Submodule | Migration Destination | Concrete Exit Criteria for Deletion |
|---|---|---|
| `legacy::research_transfer` | L3 `alfars-distributed` (authority binding & media-type protocol) + L0b/L3 shared IDs if needed by `alfars-audit` | All 3 allowlisted crates construct core `alfars_persistence::blob::BlobStore` directly and own their own media-type/authority DTOs; allowlist reaches `[]`; `legacy/research_transfer.rs` deleted. |
| `legacy::worker_protocol` | L3 `alfars-distributed` (golden4 operator/worker provisioning) | `alfars-distributed` owns 43-byte base64url credential formatting, `seal_worker_root`, and `inspect_pe_shape` built over `alfars_persistence::fs::{windows, credential}`; allowlist reaches `[]`; `legacy/worker_protocol.rs` deleted. |
| `legacy::lab_compat` | L3 `alfars-lab` & `alfars-audit` | `alfars-lab` and `alfars-audit` inline the 3 exchange namespace prefixes directly over `CheckpointStore` and switch event log reads to `alfars_persistence::wal::WalStore`; allowlist reaches `[]`; `legacy/lab_compat.rs` deleted. |
| **Entire `legacy/` module** | N/A | When all 3 submodules are deleted, remove `crates/alfars-persistence/src/legacy.rs`, remove the `alfars_persistence::legacy::*` entries from `tools/policy.toml`, and delete this document. |
