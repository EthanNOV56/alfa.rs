# `alfars-portfolio::legacy` Quarantine, 6-Type L0 Drain & Direct-Deletion Specification (Temporary · Deletion-Bound)

> **Status: Temporary / Deletion-Bound Quarantine Specification**
> Layer: **L2 Quarantine (`alfars-portfolio::legacy::t4`)** · Architecture: [alfars-portfolio.md](../../../architecture/modules/l2/alfars-portfolio.md) · Governing ADR: [ADR-014](../../../decisions/ADR-014-l2-pure-compute-portfolio-construction-plane-decomposition.md)

This temporary, deletion-bound specification defines the policy-guarded `alfars_portfolio::legacy::t4` quarantine module, records the complete Stage 1 zero-caller direct-deletion manifest (31 zero-caller items, ~28+ zero-caller public methods, 6 removed Cargo dependencies, and 4 `std::fs` self-audit tests), specifies the immediate 6-type drain out of L0 `alfars_contracts::legacy::portfolio_t4_dto`, locks the exact `tools/policy.toml` guardrails, and defines the ADR-015 (`alfars-executor`) exit criteria for emptying `alfars-contracts::legacy` completely.

---

## 1. Structural Isolation Invariants

1. **Strictly One-Way Dependency (`legacy::t4 → core`, Zero `core → legacy`)**:
   - `legacy::t4` (`legacy.rs` + `legacy/t4.rs` + `legacy/t4/{records, target}.rs`) may import only core `crate::{error, blend, target}`, L0a `alfars-core`, L0b `alfars-contracts` (including the 24 temporarily L0-pinned types in `alfars_contracts::legacy::portfolio_t4_dto` and `alfars_contracts::legacy::exec_decls`), and `serde`.
   - **Zero** core modules (`error`, `semantics`, `target`, `rounding`, `valuation`, `deadzone`, `blend`, `planning`) may import `crate::legacy::*` or `alfars_contracts::legacy::*` (**0** entries for `alfars-portfolio` in `tools/policy.toml [architecture.legacy_internal_seams]`).
2. **Zero Crate-Root Re-Exports & Zero Wildcard Globs**:
   - `crates/alfars-portfolio/src/lib.rs` MUST NOT `pub use` any symbol from `legacy::t4` (`0` legacy root re-exports).
   - Baseline `src/t4.rs:3` (`pub use alfars_contracts::legacy::portfolio_t4_dto::*;`) is deleted and replaced strictly with explicit named re-exports inside `legacy/t4.rs` (**0 `pub use *`**).
   - All allowlisted downstream callers (`alfars-executor`, `alfars-lab`, `alfars-py`) import T4 symbols explicitly via `alfars_portfolio::legacy::t4::*`.
3. **Zero Inherent Core `impl` Blocks**:
   - `crates/alfars-portfolio/src/legacy/` MUST NEVER define inherent `impl <CoreType>` blocks for any core `alfars-portfolio` nominal type, mechanically enforced by `tools/policy.toml [architecture.legacy_forbid_inherent_impls]`.
4. **Zero Direct `sha2`, Zero Production `.expect()`, Zero Bare `#[allow]`**:
   - Both `legacy/t4/records.rs` and `legacy/t4/target.rs` converge all domain-separated SHA-256 hashing onto L0a `alfars_core::codec::canonical_json::Sha256Sink` + `alfars_core::ids::Sha256Hex` (preserving every baseline domain tag `b"alfars.portfolio.*"` and bit-exact digest while deleting direct `sha2` from `Cargo.toml`).
   - Baseline `.expect("validated nonempty daily")` at `t4_records.rs:1632` is replaced with `.ok_or_else(|| T4PortfolioError::OwnerConflict { ... })?` (**0** production `.expect()`).
   - All `4` bare `#[allow(clippy::too_many_arguments)]` attributes (`t4_records.rs:107,352,1031,1391`) receive explicit `reason = "..."` justifications to satisfy `[strict_lint_ratchet]` (`clippy::allow_attributes_without_reason`).
5. **Monotonic Shrinkage Only**:
   - No new public types, fields, or capabilities may be added to `legacy::t4`.

---

## 2. Quarantined Module: `alfars_portfolio::legacy::t4`

- **Rust 2024 Module Tree (`0` `mod.rs`, `0` `#[path]`, `0` `pub use *`)**:
  - `crates/alfars-portfolio/src/legacy.rs` (`pub mod t4;`)
  - `crates/alfars-portfolio/src/legacy/t4.rs` (6 drained types, explicit named re-exports of actively consumed L0-pinned DTOs, `T4PortfolioError` alias + `From<crate::error::PortfolioError> for T4PortfolioError`, `pub mod records;`, `pub mod target;`, plus explicit named re-exports from `records` and `target`)
  - `crates/alfars-portfolio/src/legacy/t4/records.rs` (pruned durable CN-LOB T4 records)
  - `crates/alfars-portfolio/src/legacy/t4/target.rs` (CN T4 target envelope wrapper delegating blending and long-only projection strictly to core `crate::blend`)
- **Policy Allowlist (`tools/policy.toml [architecture.legacy_quarantine]`)**:
  - `"alfars_portfolio::legacy::t4" = ["alfars-executor", "alfars-lab", "alfars-py"]`

### 2.1 Asymmetric `alfars_contracts::legacy::portfolio_t4_dto` Partition (6 Drained vs. 24 L0-Pinned)

Baseline `crates/alfars-contracts/src/legacy/portfolio_t4_dto.rs` (`1,638 LOC`, `30` types) splits cleanly along L1 `alfars-data::legacy::execution` pinning:

#### A. Immediate Stage 1 Drain Out of L0 into `alfars_portfolio::legacy::t4` (`6` Zero-`alfars-data` Types)

All 6 types below have **zero direct or transitive references** from L1 `alfars-data` and move physically out of `crates/alfars-contracts/src/legacy/portfolio_t4_dto.rs` into `crates/alfars-portfolio/src/legacy/t4.rs` in Stage 1:

| # | Drained Type | Verified External Callers / Ownership Justification |
|---|---|---|
| **1** | `PortfolioPreparationId` | Returned by `PortfolioPreparationRecord::id()`, `PortfolioRunRecord::preparation_id()`; accepted by `PortfolioOrderRecord::new`, `PortfolioExecutionRecord::new`, `crates/alfars-lab/src/portfolio_run.rs:1117,1132,1139` |
| **2** | `PortfolioExecutionId` | Returned by `PortfolioExecutionRecord::id()`, `PortfolioRunRecord::execution_id()`; consumed by `crates/alfars-lab/src/portfolio_run.rs:947,1055,1118,1191` |
| **3** | `PortfolioRunId` | `crates/alfars-lab/src/{lib.rs:2335,2632, records.rs:2934,3013, portfolio_run.rs:16,1105,1370}` |
| **4** | `PortfolioOrderId` | `crates/alfars-executor/src/portfolio_t4.rs:4575`, `legacy::t4::records::{PortfolioOrderDisposition::Replaced, PortfolioOrderRecord, PortfolioFillRecord, PortfolioDailySnapshot}` |
| **5** | `PortfolioFillId` | `crates/alfars-executor/src/portfolio_t4.rs:1370,2524`, `legacy::t4::records::{PortfolioFillRecord, PortfolioLotRecord}` |
| **6** | `ResolvedPortfolioBook` | `crates/alfars-lab/src/portfolio_run.rs:18,1996`, `crates/alfars-executor/src/portfolio_t4.rs:4437`, `legacy::t4::target::build_portfolio_target` |

#### B. Temporarily L0-Pinned Types (`24` Types Pinned Directly or Transitively by `alfars-data::legacy::execution`)

L1 `alfars-data::legacy::execution::{lob_replay, portfolio_pricing, execution_rules, account_market}` cannot depend upward on L2 `alfars-portfolio`; therefore these 24 types remain temporarily in `alfars_contracts::legacy::portfolio_t4_dto` until ADR-015 (`alfars-executor`) evicts `alfars-data::legacy::execution`:

- **Explicitly Re-Exported by Name inside `alfars_portfolio::legacy::t4` (`21` Types, Zero `pub use *`)**:
  ```rust
  pub use alfars_contracts::legacy::portfolio_t4_dto::{
      PortfolioAllocationDecl, PortfolioBookAction, PortfolioBookBinding,
      PortfolioBookBindingInit, PortfolioBookReconstructionDecl, PortfolioCommittedBookSource,
      PortfolioCostDecl, PortfolioError as T4PortfolioError, PortfolioMarkPolicy,
      PortfolioMarketDataDecl, PortfolioMarketReplayId, PortfolioPriceSnapshotId,
      PortfolioReconstructionSegmentDecl, PortfolioRuleSnapshotId, PortfolioRunLimits,
      PortfolioRunRequest, PortfolioSizingSourceDecl, PortfolioSleeveInput, PortfolioT4Decl,
      PortfolioTargetId, PortfolioTargetSnapshot,
  };
  ```
- **NOT Re-Exported Publicly by `alfars-portfolio` (`3` Data-Only / Internal-Only Types)**:
  - `PortfolioMarketChunkId`: consumed solely by `alfars-data::legacy::execution::lob_replay` via `alfars_contracts::legacy::portfolio_t4_dto`.
  - `PortfolioDateBinding`: constructed internally by `legacy::t4::target::build_portfolio_target` from `alfars_contracts::legacy::portfolio_t4_dto::PortfolioDateBinding` (zero external `alfars-portfolio` callers).
  - `PortfolioTargetInputs`: constructed internally by `legacy::t4::target::build_portfolio_target` from `alfars_contracts::legacy::portfolio_t4_dto::PortfolioTargetInputs` (zero external `alfars-portfolio` callers).

### 2.2 One-Way Error Bridge (`From<crate::error::PortfolioError> for T4PortfolioError`)

Defined strictly inside `crates/alfars-portfolio/src/legacy/t4.rs`:

```rust
impl From<crate::error::PortfolioError> for T4PortfolioError {
    fn from(error: crate::error::PortfolioError) -> Self {
        match error {
            crate::error::PortfolioError::InvalidInput { detail } => Self::InvalidRequest { detail },
            crate::error::PortfolioError::DuplicateInstrument { instrument } => {
                Self::MergeConflict { instrument }
            }
            crate::error::PortfolioError::ScheduleMismatch { detail } => {
                Self::SourceMismatch { detail }
            }
            crate::error::PortfolioError::PriceUnavailable { reason } => {
                Self::PriceUnavailable { reason }
            }
            crate::error::PortfolioError::BudgetMismatch { detail } => Self::BudgetMismatch { detail },
            crate::error::PortfolioError::ResourceLimit { detail } => Self::ResourceLimit { detail },
            crate::error::PortfolioError::Internal { reason } => Self::Internal { reason },
        }
    }
}
```

- `alfars-lab/src/error.rs` updates `LabError::Portfolio(alfars_portfolio::legacy::t4::T4PortfolioError)` (matching all T4 callers across `portfolio_run.rs`, `scheduler.rs`, `lib.rs`, `alfars-executor/src/portfolio_t4.rs`, and `alfars-data::legacy::execution`), while `alfars-lab/src/account_backtest.rs:514` calls core `alfars_portfolio::project_long_only_weights` directly and matches core `alfars_portfolio::PortfolioError::ResourceLimit`.

### 2.3 One-Way Delegation Contract (`legacy::t4::target` → Core `blend`)

`crates/alfars-portfolio/src/legacy/t4/target.rs` keeps **zero duplicated weight-projection or temporal blending loops**:

1. **`legacy::t4::project_long_only_weights(original: &[f64]) -> Result<Vec<f64>, T4PortfolioError>`**:
   - One-line wrapper: `crate::blend::project_long_only_weights(original).map_err(T4PortfolioError::from)`.
   - Consumed by `crates/alfars-lab/src/portfolio_run.rs:1936`. (Non-T4 callers such as `crates/alfars-lab/src/account_backtest.rs:514` call core `alfars_portfolio::project_long_only_weights` directly.)
2. **`legacy::t4::build_portfolio_target(request: &PortfolioRunRequest, sleeve_books: &[Vec<ResolvedPortfolioBook>]) -> Result<PortfolioTargetSnapshot, T4PortfolioError>`**:
   - Performs T4-specific provenance checks (sleeve count/roster match against `request.sleeves()`, binding ordinal/name/ID match, `binding.deterministic_fingerprint()`, identical `(research_cutoff_micros, research_scope_id, market == "CN", calendar_fingerprint, return_dataset_name, source_name, source_configuration_fingerprint)` across all committed books, and pre-projected `effective == book.weights` verification via `crate::blend::project_long_only_weights`).
   - Constructs borrowed `Vec<Vec<crate::blend::SleeveBookSlice<'_>>>` and invokes **`crate::blend::blend_sleeves`** with:
     - `allocation`: `SleeveAllocation::Equal` or `SleeveAllocation::Fixed(weights)` derived from `request.allocation()`
     - `market_tz: MarketTz::Utc` (explicit T4 UTC projection preserving bit-exact baseline behavior of `t4_target.rs:210`)
     - `window: Some(request.window())`
     - `max_rebalance_dates: Some(request.max_rebalance_dates())`
     - `max_assets: Some(request.max_assets())`
     - `max_target_cells: Some(request.max_target_cells())`
   - Maps `BlendedPortfolioTarget::{dates, instruments, weights, allocation_weights, active_book_indices}` directly into `PortfolioDateBinding` entries and `PortfolioTargetSnapshot::new(...)`, using L0a `Sha256Sink` + `Sha256Hex` for `portfolio_producer_code_hash()` (bit-exact with baseline `t4_target.rs:41-47`).
   - **Verified Callers**: `crates/alfars-lab/src/portfolio_run.rs:2004`, `crates/alfars-executor/src/portfolio_t4.rs:4435`.

### 2.4 Caller-Backed Retained Inventory in `legacy::t4::records`

| Quarantined Type | Retained `pub` Methods (Verified Caller-Backed) | Verified External Production Callers |
|---|---|---|
| `PortfolioOrderDisposition` | Enum variants (`Pending`, `Filled`, `PartiallyFilled`, `Canceled`, `Expired`, `Replaced`, `Rejected`) | `crates/alfars-executor/src/portfolio_t4.rs`, `crates/alfars-py/src/portfolio.rs:545-555` |
| `PortfolioCancelReason` | Enum variants | `crates/alfars-executor/src/portfolio_t4.rs` |
| `PortfolioRejectReason` | Enum variants | `crates/alfars-executor/src/portfolio_t4.rs` |
| `PortfolioOrderRecord` | `new`, `order_id`, `target_id`, `date_binding_fingerprint`, `parent_ordinal`, `child_ordinal`, `instrument`, `side`, `requested_quantity`, `released_quantity`, `submitted_at`, `deadline_at`, `disposition`, `deterministic_fingerprint`, `terminal_residual`, `validate_owner` | `crates/alfars-executor/src/portfolio_t4.rs:750-758,1358`, `crates/alfars-lab/src/portfolio_run.rs:677`, `crates/alfars-py/src/portfolio.rs:561-642` |
| `PortfolioFillRecord` | `new`, `fill_id`, `order_id`, `event_fingerprint`, `instrument`, `side`, `quantity`, `price_ticks`, `fee_cny`, `at`, `deterministic_fingerprint`, `validate_owner` | `crates/alfars-executor/src/portfolio_t4.rs:1359,2524`, `crates/alfars-lab/src/portfolio_run.rs:682`, `crates/alfars-py/src/portfolio.rs:648-701` |
| `PortfolioTargetPositionRecord` | `new`, `target_id`, `at`, `date_binding_fingerprint`, `instrument`, `plan_quantity`, `value_cny`, `validate_owner` | `crates/alfars-executor/src/portfolio_t4.rs:1928`, `crates/alfars-lab/src/portfolio_run.rs:687,1303,1318-1319,1358-1361` |
| `PortfolioDailySnapshot` | `new`, `date`, `cash_cny`, `nav_cny`, `positions`, `available_positions`, `pending_order_ids`, `deterministic_fingerprint`, `validate_owner` | `crates/alfars-executor/src/portfolio_t4.rs:1297,1377-1387`, `crates/alfars-lab/src/portfolio_run.rs:692`, `crates/alfars-py/src/portfolio.rs:707-757` |
| `PortfolioLotRecord` | `new`, `validate_owner` | `crates/alfars-executor/src/portfolio_t4.rs:1365` |
| `PortfolioResourceInputs` | Public fields | `crates/alfars-lab/src/portfolio_run.rs:721-754` |
| `PortfolioResourcePlan` | `from_inputs` + **11 active getters** (`target_cells`, `market_events`, `event_chunks`, `mark_sessions`, `mark_price_cells`, `orders`, `fills`, `dependency_edges`, `largest_encoded_checkpoint_bytes`, `data_capture_peak_bytes`, `max_task_allocation_bytes`) | `crates/alfars-lab/src/portfolio_run.rs:754,850,1025-1028,1411-1414,1711`, `crates/alfars-executor/src/portfolio_t4.rs:1347-1348,1567-1571,2151` |
| `PortfolioPreparationRecord` | `new`, `id`, `request_fingerprint`, `target_id`, `target_fingerprint`, `market_replay_id`, `market_replay_fingerprint`, `price_snapshot_id`, `price_snapshot_fingerprint`, `rule_snapshot_id`, `rule_snapshot_fingerprint`, `resource_plan`, `input_binding_fingerprints`, `validate_owner` | `crates/alfars-lab/src/portfolio_run.rs:755,1011,1138-1139,1410-1677`, `crates/alfars-executor/src/portfolio_t4.rs:1524-1571` |
| `PreparedPortfolioRun` | `new`, `into_preparation` | `crates/alfars-lab/src/portfolio_run.rs:1016,1024` |
| `PortfolioDependencyRole` | Enum variants | `crates/alfars-lab/src/portfolio_run.rs:869-945` |
| `PortfolioDependencyEdge` | `new` (validation/accessors demoted to private `fn` for `PortfolioRunRecord::validate_edge_roster`) | `crates/alfars-lab/src/portfolio_run.rs:824` |
| `PortfolioExecutionRecord` | `new`, `id`, `target_positions`, `deterministic_fingerprint`, `validate_for_request` (internal join helpers demoted to private `fn`) | `crates/alfars-executor/src/portfolio_t4.rs:1400`, `crates/alfars-lab/src/portfolio_run.rs:947-948,1055,1189,1191,1305` |
| `PortfolioRunRecord` | `semantic_commitment_for`, `new`, `id`, `preparation_id`, `request`, `target_id`, `target_fingerprint`, `market_replay_id`, `market_replay_fingerprint`, `execution_id`, `resource_plan`, `target`, `execution`, `dates`, `assets`, `target_weights`, `orders`, `fills`, `daily`, `report`, `validate_owner` | `crates/alfars-lab/src/{lib.rs:221, portfolio_run.rs:843,1067-1372}`, `crates/alfars-py/src/portfolio.rs:763-900` |

---

## 3. Stage 1 Zero-Caller Direct-Deletion Manifest

Every module, type, function, method, Cargo dependency, and self-audit test below has **verified zero external production callers** across the workspace and is **deleted directly** (or demoted to private/crate-internal where used solely inside `alfars-portfolio`) in Stage 1 — **never** quarantined into `legacy/`.

### 3.1 Deleted / Demoted Top-Level `pub` Items (`31` Baseline Zero-Caller Items)

| # | Baseline Module & Item(s) | Count | Stage 1 Action | Verified Rationale |
|---|---|---|---|---|
| 1 | `align.rs`: `AlignmentBasis`, `AlignedBook`, `align_basis`, `align_books`, `_trading` | 5 | **Delete file** | **0 external callers**; sole consumer of `alfars-book` (physically unloading `alfars-book` and transitive `alfars-risk`/`clarabel`/`amd`/`nalgebra`) |
| 2 | `alloc.rs`: `AllocationRounding`, `RemainderRule`, `AllocationRule`, `AttributionCaliber`, `CapitalBudget`, `allocate_capital`, `round_targets`, `assert_conservation` | 8 | **Delete file** | **0 external callers** (`alfars-diag` defines its own `AttributionCaliber` at `crates/alfars-diag/src/lib.rs:1668`); `round_targets` ignored `AllocationRule` and unconditionally bumped index `0` by `+1.0` |
| 3 | Old `deadzone.rs`: `DeadZoneRule`, `UnadjustedDecl`, `filter_deadzone` | 3 | **Delete file** (replaced in Stage 2 by weight-level `deadzone.rs`) | **0 external callers**; unused `PriceView`-coupled shell |
| 4 | `merge.rs`: `MergeMode`, `ConflictAction`, `MergeRule`, `NetInstruction`, `merge_net` | 5 | **Delete file** | **0 external callers**; broken `MergeMode::Net` never netted or summed across contributors |
| 5 | `view.rs`: `aggregate` + `pub use NetPositionView` re-export | 2 | **Delete file** | `aggregate` has **0 external callers**; `crates/alfars-diag/src/lib.rs:571,731,1295` switches directly to L0b `alfars_contracts::domain_ids::strat_risk::NetPositionView`, allowing `alfars-portfolio` to be dropped from `crates/alfars-diag/Cargo.toml` |
| 6 | `semantics.rs`: `normalize_positions` | 1 | **Delete fn** | **0 external callers**; broken row-`0` `PriceView` indexing ignoring `price_timing` |
| 7 | `plan.rs`: `chain_cash` (delete) & `plan_rebalance` (demote `pub(crate)`) | 2 | **Delete `chain_cash`; demote `plan_rebalance` to `pub(crate)`** (`build_rebalance_plan` in `planning.rs`) | **0 external callers**; `plan_rebalance` is called solely by `delta.rs:188` |
| 8 | `delta.rs`: `compute_parent_target_deltas` | 1 | **Demote `pub(crate)`** (inside `planning.rs`) | **0 external callers**; called solely by `plan_rebalance_from_snapshot` |
| 9 | `t4.rs`: `pub use portfolio_t4_dto::*;` + 4 unused crate-root re-exports (`PortfolioPreparationId`, `PortfolioExecutionId`, `PortfolioDateBinding`, `PortfolioTargetInputs`) | 4 | **Delete `t4.rs` wildcard & root re-exports** | `PortfolioPreparationId`/`PortfolioExecutionId` drained into `legacy::t4` only (not crate root); `PortfolioDateBinding`/`PortfolioTargetInputs` (plus `PortfolioMarketChunkId`) stay unexported internal/data-only L0 types |

### 3.2 Deleted / Demoted Zero-Caller `pub` Methods (`~28+` Methods)

| Baseline Type (`src/semantics.rs`, `src/t4_records.rs`) | Zero-External-Caller `pub` Methods | Stage 1 Action |
|---|---|---|
| `PositionSemantics` | `new` (`semantics.rs:29`) | **Delete** (`0` callers) |
| `PortfolioOrderRecord` | `validate_identity` (`t4_records.rs:205`) | **Demote to private `fn`** (internal call at `t4_records.rs:1544` only) |
| `PortfolioFillRecord` | `validate_identity` (`t4_records.rs:426`) | **Demote to private `fn`** (internal call at `t4_records.rs:381` only) |
| `PreparedPortfolioRun` | `preparation_id` (`L1189`), `resource_plan` (`L1192`) | **Delete** (`0` callers anywhere) |
| `PortfolioDependencyEdge` | `to_kind` (`L1299`), `deterministic_fingerprint` (`L1308`) → **Delete**; `from_commitment`, `ordinal`, `role`, `to_id`, `to_fingerprint`, `validate_owner` → **Demote to private `fn`** | Removes `8` zero-external `pub` methods while preserving internal `validate_edge_roster` checks |
| `PortfolioExecutionRecord` | `terminal_cash_cny` (`L1470`), `terminal_nav_cny` (`L1473`), `producer_code_hash` (`L1479`), `order` (`L1486`), `filled_quantity` (`L1492`), `terminal_residual` (`L1509`) → **Delete**; `preparation_id`, `target_id`, `market_replay_id`, `price_snapshot_id`, `rule_snapshot_id`, `orders`, `fills`, `daily`, `report`, `validate_owner` → **Demote to private `fn`** | Removes `16` zero-external `pub` methods while preserving internal `PortfolioRunRecord` delegation |
| `PortfolioRunRecord` | `semantic_commitment` (`L1848`), `request_fingerprint` (`L1854`), `price_snapshot_id` (`L1872`), `price_snapshot_fingerprint` (`L1875`), `rule_snapshot_id` (`L1878`), `rule_snapshot_fingerprint` (`L1881`), `execution_fingerprint` (`L1887`), `dependency_edges` (`L1893`), `producer_code_hash` (`L1896`) | **Delete** (`9` completely unused `pub` getters) |
| `PortfolioResourcePlan` | **16 completely unused getters** (`assets`, `book_levels`, `encoder_scratch_bytes`, `execution_peak_bytes`, `largest_decoded_checkpoint_bytes`, `opt_replay_peak_bytes`, `peak_live_bytes`, `rebalance_dates`, `reconciliation_snapshots`, `reconstruction_segments`, `release_schedule_cells`, `restart_peak_bytes`, `retained_result_bytes`, `sizing_price_cells`, `sleeves`, `target_peak_bytes`) → **Delete**; `input_books` → **Demote to private `fn`/field access** | Prunes `17` zero-external getters (`28 → 11` active getters retained) |

### 3.3 Removed Cargo Dependencies & Self-Audit Tests (Stage 1)

| Category | Removed Items | Target Post-Stage-1 State |
|---|---|---|
| **Production Dependencies Removed** | `alfars-book` (dead `align.rs`/`tests.rs` only), `sha2` (replaced by L0a `Sha256Sink`/`Sha256Hex`), `chrono` (unused), `serde_json` (unused) | Strictly **`3` prod deps** (`alfars-core`, `alfars-contracts`, `serde`); logical Depth 2 preserved in `tools/policy.toml` |
| **Dev Dependencies Removed** | `approx` (unused), `proptest` (unused) | **`0` dev deps** |
| **Downstream Dependency Cleanup** | `alfars-portfolio` removed from `crates/alfars-diag/Cargo.toml` once `crates/alfars-diag/src/lib.rs:571,731,1295` imports L0b `NetPositionView` directly | Cleaner Depth-2 → Depth-4 crate graph |
| **Deleted `std::fs` Self-Audit Tests** | `lane3_alignment_consumes_temporal_only` (`src/tests.rs:119-155`), `lane3_data_flow_one_way_consumer_previous_layer` (`src/tests.rs:265-282`), `lane3_view_carries_no_measurement` (`src/tests.rs:289-310`), `lane3_net_limit_adjudication_not_in_portfolio` (`src/tests.rs:317-324`) | Replaced by `tools/check_policy.py` and external `crates/alfars-portfolio/tests/public_api_contract.rs` (`0` `std::fs` unit tests) |

---

## 4. Mechanical Policy Gates (`tools/policy.toml`)

Enforced mechanically by `tools/check_policy.py` on every `make check`:

```toml
[architecture]
# Logical Depth 2 remains locked even after physically unloading `alfars-book` from Cargo.toml.
unidirectional_pipelines = [
    ["alfars-core", "alfars-contracts"],
    ["alfars-risk", "alfars-book", "alfars-portfolio", "alfars-executor"],
]

[architecture.legacy_quarantine]
# Retained temporarily during ADR-014 for the 24 alfars-data-pinned DTOs;
# emptied upon ADR-015 (`alfars-executor`).
"alfars_contracts::legacy" = ["alfars-data", "alfars-executor", "alfars-portfolio"]

# Stage 1: policy-quarantine T4 CN-LOB records, target wrapper, 6 drained IDs & 21 re-exports.
"alfars_portfolio::legacy::t4" = [
    "alfars-executor",
    "alfars-lab",
    "alfars-py",
]

[architecture.legacy_forbid_inherent_impls]
# Stage 1 locks the 13 Stage-1 core nominal types (`BlendedPortfolioTarget`, `CashEvent`,
# `ExecutionStep`, `PortfolioError`, `PositionSemantics`, `PriceTiming`, `RebalancePlan`,
# `SemanticsKind`, `SettlementTiming`, `SleeveAllocation`, `SleeveBlendConfig`,
# `SleeveBookSlice`, `TargetPosition`). Stage 2 expands to lock all 24 core nominal types:
"crates/alfars-portfolio/src/legacy" = [
    "BlendedPortfolioTarget",
    "CashEvent",
    "DeadzoneSummary",
    "ExecutionStep",
    "IntegerParentIntent",
    "IntegerTargetPlan",
    "LotRoundingPolicy",
    "OrderIntentInput",
    "ParentTargetDelta",
    "PlannedOrderIntent",
    "PortfolioError",
    "PortfolioRebalanceConfig",
    "PortfolioRebalanceOutput",
    "PortfolioValuation",
    "PositionSemantics",
    "PriceTiming",
    "RebalancePlan",
    "SemanticsKind",
    "SettlementTiming",
    "SleeveAllocation",
    "SleeveBlendConfig",
    "SleeveBookSlice",
    "TargetPosition",
    "ValuationSummary",
]

[strict_lint_ratchet]
# Stage 1: add "crates/alfars-portfolio/src/lib.rs" as the 9th locked workspace crate (7/7 lints).
crates = [
    "crates/alfars-core/src/lib.rs",
    "crates/alfars-contracts/src/lib.rs",
    "crates/alfars-finmath/src/lib.rs",
    "crates/alfars-persistence/src/lib.rs",
    "crates/alfars-expr/src/lib.rs",
    "crates/alfars-strat/src/lib.rs",
    "crates/alfars-risk/src/lib.rs",
    "crates/alfars-book/src/lib.rs",
    "crates/alfars-portfolio/src/lib.rs",
]
```

---

## 5. ADR-015 Handoff & Concrete Retirement Exit Criteria

1. **Emptying L0 `alfars-contracts::legacy` (ADR-015, Depth-3 `alfars-executor`)**:
   - **Precondition**: ADR-014 drains the `6` zero-`alfars-data` types immediately in Stage 1 (`30 → 24` types remaining in `alfars_contracts::legacy::portfolio_t4_dto`).
   - **Trigger**: ADR-015 (`alfars-executor`) evicts `alfars-data::legacy::execution` (`12,949 LOC` across `lob_replay.rs`, `portfolio_pricing.rs`, `execution_rules.rs`, `account_market.rs`, `execution.rs`), severing the sole L1 pin on `portfolio_t4_dto` and `exec_decls`.
   - **Exit Action**: Move or retire the remaining `24` types in `alfars_contracts::legacy::portfolio_t4_dto` (plus `exec_decls`) out of L0, delete `crates/alfars-contracts/src/legacy.rs` and `crates/alfars-contracts/src/legacy/`, and remove `"alfars_contracts::legacy"` from `tools/policy.toml [architecture.legacy_quarantine]`.
   - **Exit Verification**: `crates/alfars-contracts/src/legacy/` does not exist and `rg "alfars_contracts::legacy" crates/` returns zero matches.
2. **Retirement of `alfars_portfolio::legacy::t4` (Allowlist: `["alfars-executor", "alfars-lab", "alfars-py"]`)**:
   - **Trigger**: L2 `alfars-executor` (ADR-015), L3 `alfars-lab`, and L4 `alfars-py` migrate off CN-specific T4 `*_cny` wire envelopes (`PortfolioRunRecord`, `PortfolioOrderRecord`, `PortfolioFillRecord`, `PortfolioDailySnapshot`, `PortfolioTargetSnapshot`) onto market-agnostic core `alfars-portfolio` planning and execution contracts.
   - **Exit Verification**: `rg "alfars_portfolio::legacy::t4" crates/` returns zero matches; `crates/alfars-portfolio/src/legacy.rs`, `crates/alfars-portfolio/src/legacy/`, and both `tools/policy.toml` entries (`legacy_quarantine` and `legacy_forbid_inherent_impls` for `alfars-portfolio`) are deleted completely.
