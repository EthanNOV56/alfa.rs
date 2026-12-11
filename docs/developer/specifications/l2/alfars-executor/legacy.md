# `alfars-executor::legacy` Quarantine, `alfars-expr` Exit, L0/L1 Drain & Direct-Deletion Specification (Temporary · Deletion-Bound)

> **Status: Temporary / Deletion-Bound Quarantine Specification**
> Layer: **L2 Quarantine (`alfars-executor::legacy::{matching, research, serial_matrix, account_matrix, portfolio_t4, lob_experiment}`)** · Architecture: [alfars-executor.md](../../../architecture/modules/l2/alfars-executor.md) · Governing ADR: [ADR-015](../../../decisions/ADR-015-l2-pure-compute-execution-simulation-plane-decomposition.md)

This temporary, deletion-bound specification defines the policy-guarded `alfars_executor::legacy` quarantine boundary, records the complete Stage 1a zero-caller direct-deletion manifest (`5` dead modules + empty `order.rs` re-export shell + `~30+` dead `pub` items + `9` removed production dependencies + `3` removed dev dependencies), specifies the complete `alfars-expr` / `alfars_expr::legacy::qcut` exit contract (`4 → 3` crates), defines the immediate `4`-type L0 `alfars-contracts::legacy` drain and `~1,430`-LOC L1 `alfars-data::legacy::execution` drain, locks exact `tools/policy.toml` allowlists and `legacy_forbid_inherent_impls` guardrails, and specifies the Stage 1b zero-debt safety ratchet and offline `--lib` CI revival.

---

## 1. Structural Isolation Invariants

1. **Strictly One-Way Dependency (`legacy/* → core`, Zero `core → legacy`)**:
   - The six quarantined submodules (`legacy::{matching, research, serial_matrix, account_matrix, portfolio_t4, lob_experiment}`) may depend on core `crate::{error, tradability, cost, account, nav_account, t1}`, L0a `alfars-core`, L0b `alfars-contracts` (including temporarily L0-pinned types in `alfars_contracts::legacy`), L1 `alfars-data` (confined **strictly** to `legacy/*`), L2 `alfars-portfolio` (including `alfars_portfolio::legacy::t4`), `serde`, and `serde_json`.
   - **Zero** core modules (`error`, `tradability`, `cost`, `account`, `nav_account`, `intraday`, `t1`, `gpu_t1`) may import `crate::legacy::*`, `alfars_data::*`, `alfars_expr::*`, `alfars_contracts::legacy::*`, `parquet::*`, or `std::fs` (**`0`** entries for `alfars-executor` in `tools/policy.toml [architecture.legacy_internal_seams]`).
2. **Zero Crate-Root Re-Exports, Zero Wildcard Globs, Zero `#[path]`, Zero `mod.rs`**:
   - `crates/alfars-executor/src/lib.rs` MUST NOT `pub use` any symbol from `crate::legacy::*` (`0` legacy root re-exports).
   - Every allowlisted external caller imports quarantined types explicitly via `alfars_executor::legacy::<submod>::*`.
   - All **`7` baseline `#[path]` attributes** (`serial_matrix.rs:25,32,36,47,52`, `share_exchange.rs`, `share_exchange_tests.rs:2`) are eliminated by migrating child files into standard Rust 2024 module trees (`0` `#[path]`, `0` `mod.rs`, `0` `pub use *`).
3. **Zero Inherent Core `impl` Blocks**:
   - `crates/alfars-executor/src/legacy/` MUST NEVER define inherent `impl <CoreType>` blocks for any core `alfars-executor` nominal type, mechanically enforced by `tools/policy.toml [architecture.legacy_forbid_inherent_impls]` (§5.3).
4. **Zero `alfars-expr`, Zero `parquet`, Zero Direct `sha2`**:
   - All domain-separated SHA-256 hashing across `legacy::account_matrix` (`account_matrix.rs:63,581`), `legacy::serial_matrix` (`serial_matrix.rs:1882`), and drained `legacy::portfolio_t4/execution_rules.rs` (`L374`) converges onto L0a `alfars_core::codec::canonical_json::Sha256Sink` / `Sha256Hex` (preserving every baseline domain tag and bit-exact SHA-256 hex digest while removing direct `sha2` from `Cargo.toml`).
5. **Monotonic Shrinkage & Zero-Debt Safety**:
   - No new public types, fields, or execution engines may be added to `legacy/*`.
   - All `legacy/*` files satisfy the crate-wide 7/7 `[strict_lint_ratchet]` (`0` production `.unwrap()`, `.expect()`, `unreachable!`, bare `#[allow]`, `unreachable_pub`, `print_stdout`, `print_stderr`) and `#![deny(unsafe_code)]` (`0` `unsafe` blocks anywhere in `legacy/*`).

---

## 2. Stage 1a Zero-Caller Direct-Deletion Manifest

### 2.1 Deleted Zero-Caller Modules (`5` Dead Modules + Empty `order.rs` Re-Export Shell)

| Module Deleted | Baseline LOC | External Prod Callers | Structural Cycle / Defect Eliminated |
|---|---|---|---|
| `src/algo.rs` | `930` | `0` | Breaks `{algo, cost, matching}` cycle; deletes dead `OrderIntent`/`Urgency`/`AlgoRuntime`; eliminates `--lib` unused-variable compile error at `algo.rs:677`. |
| `src/lob.rs` | `333` | `0` | Removes unused `OrderBookView` placeholder. |
| `src/reconcile.rs` | `159` | `0` | Removes unused `ReconcilePolicy`/`ReconcileResult` shell (`alfars-py::ReconcileConfig` serializes JSON directly to `alfars-lab`, never touching `alfars-executor::reconcile`). |
| `src/broker.rs` | `69` | `0` | Breaks `{account, broker, facts, order}` cycle; removes unused `_venue: Option<Box<dyn VenueAdapter>>` parameter from `legacy::matching::ExecSession::new` (updating `alfars-lab/src/paper.rs:70–76`). |
| `src/facts.rs` | `59` | `0` | Breaks `{account, broker, facts, order}` cycle; removes dead `PositionReceipt`, `ExecFact`, `ExecDeviationView`. |
| `src/order.rs` | `254` | `0` (native items) | Breaks `{account, broker, facts, order}` cycle; deletes `6` dead native items (`OrderManager`, `CancelReplaceRequest`, `InFlightView`, `atomic_all_or_none`, `FreezeEntry`, `FreezeKind`) and removes `13` dead L0b re-exports (`DeliveryMonthRule`, `ExpiryRule`, `LegGroup`, `LockStatus`, `LotSource`, `OrderDisposition`, `OrderInit`, `OrderStatus`, `OrderType`, `OrderVersion`, `OvernightDisposition`, `PositionBasis`, `PositionEffect`, `TimeInForce`, `TriggerCondition`, `TriggerSpec`, `TriggerType`). Active callers import L0b order contracts from `alfars_contracts` (updating 2 test sites `alfars-diag/src/lib.rs:3314,3324` and `alfars-lab/src/scheduler.rs:8744,8754` to `alfars_contracts::trading::exec::OrderId` or root `alfars_executor::OrderId`). |

### 2.2 Deleted / Demoted Zero-Caller `pub` Items Across Surviving Modules (`~30+` Items)

| Surviving Module | Deleted or Demoted Zero-Caller Items | Disposition |
|---|---|---|
| `cost.rs` (core) | `CostKind`, `CostLineItem`, `CostEstimate`, `CostModel`, `BuiltinCostModel` | **Delete directly** (`0` external callers; `BuiltinCostModel` replaced by `CostConfig::estimate_total_cost`). |
| `account.rs` (core) | `AvailableView`, `SubscriptionEligibility`, `Account::available`, `Account::subscription_eligibility`, `Account::receipt`; dead re-exports `AccountSnapshotError`, `PositionTier` | **Delete directly** (`0` external callers; `AccountSnapshotError`/`PositionTier` live in L0b `alfars-contracts`). |
| `gpu_t1.rs` (core, `gpu`) | `gpu_t1_original`, `GpuT1::synchronize` | **Delete directly** (`0` callers across workspace/benches). |
| `legacy/matching.rs` | `BarView`, `RestingOrder`, `LevelBook`, `MatchEngine::place`, `MatchEngine::match_book`, `MatchEngine::run_auction`, `limit_move_gate`, `bar_fill_price`, `trigger_fires`, `trigger_fill_price`, `dispose_at_deadline`, `cross_book_verdict`, `block_basket_verdict`, `queue_ahead_fill`, `round_to_board_lot` re-export; plus all **`25` `#[allow(dead_code)] // DEBT-040`** attributes | **Delete directly** (`0` external prod callers; retain strictly `MatchEngine::{new, match_order, match_point}`, `MatchInput`, `TickFeedView`, `TICK_SCALE`, `ExecSession`, `ExecSessionId`, `ExecCtx`, `ExecReport`, `ExecMetrics`, `IdempotencyKey`, `MarketBar`, `execute_targets_against_bars`, and active `exec_decls` re-exports). |
| `legacy/research.rs` | `run_cv`, `FoldSpec`, `FoldResult`, `CVReport`, `Checkpoint`, `CapitalShortfallPolicy`, `DeterminismDecl`, `FutureFunctionDecl`, `RegimeSegment`, `ForwardFillPolicy`, `MarketPairingDecl`, `UncertaintyDecl`, `screen_forms_no_fills`, `warmup_filter`, and `#[doc(hidden)] t1_nav_flat_bench` (retired by core `t1::t1_nav_flat_core`) | **Delete directly** (`0` external prod callers). *(Note: `CvScheme` and `compute_report` remain in `legacy::research` until ADR-016 because `alfars-diag/src/lib.rs:158,1537,2009` actively calls them.)* |
| `legacy/portfolio_t4.rs` | `PortfolioReplayBoundary`, `PortfolioLevelDelta`, `PortfolioFeeAccumulator`, `PortfolioReplayEngine`, `validate_market_boundary_effect` (`pub → private`); `PortfolioLevelBook` (`pub → pub(crate)` for `legacy::lob_experiment` only) | **Demote from `pub`** (`0` external prod callers; broken pre-split tests in `alfars-data` deleted in §4.2). |
| `legacy/serial_matrix.rs` | `serial_matrix_signed_factor_writeoff`, `serial_matrix_signed_factor_writeoff_with_cost_schedule`, `serial_matrix_signed_factor_writeoff_with_schedule`, `serial_matrix_t2_with_cost_schedule`, `serial_matrix_t2_with_cost_schedule_gross` (`0` external prod callers; migrate `crates/alfars/tests/t2_weights_pit.rs:92,138,206,220` to canonical `*_and_skip` variants); `serial_matrix_controlled` (`pub → pub(super)` for `controlled_session.rs`); `controlled_session.rs:54` `ControlledChunkDecision` (`pub → pub(super)`, fixing `unreachable_pub`) | **Delete 5 dead wrappers / demote internal helpers**. |
| `legacy/lob_experiment.rs` | `run_case_with_limits`, `run_matching` | **Demote `pub → pub(super)` / `#[cfg(test)]`** (`0` external prod callers; `alfars-cli` calls `run_case` and `diagnostic_commands` only). |

### 2.3 Dependency Diet (`crates/alfars-executor/Cargo.toml`: `17 prod / 5 dev` → `8 prod / ≤2 dev`)

| Category | Dependencies | Action | Justification |
|---|---|---|---|
| **Unused Prod Deps (`6`)** | `ahash`, `ndarray`, `num-bigint`, `num-integer`, `num-traits`, `rayon` | **Remove** | Zero references across `crates/alfars-executor/src/` (`unused_crate_dependencies` enforced in Stage 1b). |
| **Eliminated Heavy / Cross-Layer Prod Deps (`3`)** | `parquet`, `alfars-expr`, `sha2` | **Remove** | `parquet`: `0` prod uses (sole test at `lib.rs:542` replaced/isolated); `alfars-expr`: replaced by §3 `qcut` DTO carriers (`alfars_expr::legacy::qcut` `4 → 3` crates); `sha2`: replaced at 2 prod sites (`account_matrix.rs`, `serial_matrix.rs`) + drained `execution_rules.rs` by L0a `Sha256Sink`. |
| **Unused Dev Deps (`3`)** | `approx`, `proptest`, `rand` | **Remove** | Zero references across all tests. |
| **Retained Prod Deps (`8`)** | `alfars-core`, `alfars-contracts`, `alfars-portfolio`, `alfars-data` *(strictly `legacy/*`-only)*, `chrono`, `serde`, `serde_json`, optional `cudarc` *(strictly `#[cfg(feature = "gpu")] gpu_t1.rs`)* | **Retain** | Minimal acyclic core (`0` L1 in core) + quarantined legacy harness deps. |
| **Retained Dev Deps (`≤2`)** | `alfars-data` (`features = ["test-support"]`), `tempfile` | **Retain** | Required by offline legacy unit tests and `tests/wave5_contracts.rs`. |

---

## 3. Complete `alfars-expr` & `alfars_expr::legacy::qcut` Exit Contract (`4 → 3` Crates)

Baseline `alfars-executor` imports `alfars-expr` **solely** for five passive DTOs from `alfars_expr::legacy::qcut` (`FactorFormationPolicy`, `QcutLabelId` [with `QcutRule`/`QcutRankMethod`], `QcutLabels`, `FactorWeightSubject`, `FactorWeightMatrix`) at `src/research.rs:17` and `src/serial_matrix.rs:21` (plus two test-only calls at `src/research.rs:2076` and `src/share_exchange_result_tests.rs:7`).

### 3.1 Wire-Identical Executor-Owned Carriers (Zero `alfars-expr`)

Defined inside `crates/alfars-executor/src/legacy/serial_matrix.rs` (and shared by `legacy::research` via `super::serial_matrix`):

```rust
use alfars_contracts::domain_ids::expr::FactorDirection;
use alfars_core::ids::InstrumentId;
use alfars_core::time::TradingDate;
use alfars_data::legacy::research::StablePanelVersion;

/// Wire-identical mirror of `alfars_expr::legacy::qcut::QcutRankMethod`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ExecutorQcutRankMethod {
    AverageRankAlpha,
}

/// Wire-identical mirror of `alfars_expr::legacy::qcut::QcutRule`.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExecutorQcutRule {
    pub bins: usize,
    pub rank_method: ExecutorQcutRankMethod,
    pub rule_version: String,
}

/// Wire-identical mirror of `alfars_expr::legacy::qcut::FactorFormationPolicy`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ExecutorFormationPolicy {
    LeadingUnavailablePrefixThenFail,
}

/// Wire-identical mirror of `alfars_expr::legacy::qcut::QcutLabelId`.
/// Preserves bit-exact JSON bytes and SHA-256 fingerprints in `SignedFactorWeightProvenance`
/// (`qcut_label_ref`) and `SerialFactorResult` (`qcut_label_ref`).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExecutorQcutLabelId {
    pub carrier_schema_version: String,
    pub rule: ExecutorQcutRule,
    pub payload_fingerprint: String,
}

/// Mirror of `alfars_expr::legacy::qcut::FactorWeightSubject`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ExecutorWeightSubject {
    Layer { bin: u32 },
    LongShort,
}

/// Borrowed carrier replacing `&alfars_expr::legacy::qcut::FactorWeightMatrix` across
/// `legacy::serial_matrix::{run_serial_matrix, run_serial_matrix_share_exchange}` and
/// `legacy::research::LayerWeightSet::try_from_weight_inputs`.
#[derive(Debug, Clone, Copy)]
pub struct ExecutorWeightMatrixView<'a> {
    pub dates: &'a [TradingDate],
    pub instruments: &'a [InstrumentId],
    pub weights: &'a [f64],
    pub subject: ExecutorWeightSubject,
    pub factor_fingerprint: &'a str,
    pub qcut_label_fingerprint: &'a str,
    pub payload_fingerprint: &'a str,
}

/// Borrowed provenance carrier replacing `&alfars_expr::legacy::qcut::QcutLabels` in
/// `legacy::serial_matrix::{run_serial_matrix, run_serial_matrix_share_exchange}`.
#[derive(Debug, Clone, Copy)]
pub struct ExecutorQcutProvenanceView<'a> {
    pub qcut_label_ref: &'a ExecutorQcutLabelId,
    pub direction: FactorDirection,
    pub factor_instance: &'a str,
    pub factor_value_version_seq: usize,
    pub factor_value_panel_fingerprint: &'a str,
    pub factor_input_panel_version: &'a StablePanelVersion,
}
```

### 3.2 L3 Boundary Adapter (`crates/alfars-lab/src/{scheduler.rs, records.rs}`) & Allowlist Shrink

1. **L3 Adapter Functions** (in `crates/alfars-lab/src/records.rs` / `scheduler.rs`):
   - `to_executor_qcut_label_id(&QcutLabelId) -> ExecutorQcutLabelId`
   - `to_executor_formation_policy(FactorFormationPolicy) -> ExecutorFormationPolicy`
   - `to_executor_weight_view(&FactorWeightMatrix) -> Result<ExecutorWeightMatrixView<'_>, LabError>` — invokes `matrix.validate_integrity()` at the L3 boundary before handing the borrowed view to `alfars-executor::legacy::*`.
   - `to_executor_qcut_provenance(&QcutLabels, &ExecutorQcutLabelId) -> Result<ExecutorQcutProvenanceView<'_>, LabError>` — invokes `labels.validate_integrity()` at the L3 boundary.
   - `crates/alfars-lab/src/scheduler.rs:5538` converts `weight_layers` + `long_short_matrix` into `ExecutorWeightMatrixView` slices for `LayerWeightSet::try_from_weight_inputs`; `scheduler.rs:6806,6825` passes borrowed views into `run_serial_matrix_share_exchange` / `run_serial_matrix`.
   - `crates/alfars-lab/src/records.rs:273` (`assemble_factor_weight_execution`, `L883–884`, `L1045`) converts `QcutLabelId` via `to_executor_qcut_label_id` when building and validating `FactorWeightExecution` / `SerialFactorResult`.
2. **Bit-Exact Fingerprint Guarantee**: Because every field name, order, type, and enum variant name in `ExecutorQcutLabelId`, `ExecutorQcutRule`, `ExecutorQcutRankMethod`, and `ExecutorFormationPolicy` matches `alfars_expr::legacy::qcut` verbatim, `SignedFactorWeightProvenance`, `FactorWeightExecution`, `SerialInputVersions`, and `SerialFactorResult` serialize to **bitwise-identical JSON** and produce **identical SHA-256 digests**.
3. **Test-Only `alfars-expr` Removal Inside `alfars-executor`**:
   - Replace `alfars_expr::kernels::cs::cs_qcut` inside `legacy/research.rs` unit-test helper (`baseline L2076`) with a self-contained 12-line test-local average-rank quantile bin helper.
   - Replace `alfars_expr::legacy::qcut::{factor_qcut_labels_from_panel, signed_top_bottom_weights}` inside `legacy/serial_matrix/share_exchange_result_tests.rs` (`baseline L7`) with a test-local fixture constructing `ExecutorWeightMatrixView` + `ExecutorQcutProvenanceView` directly.
4. **Policy Allowlist Update (`tools/policy.toml`)**:
   - Remove `"alfars-executor"` from `"alfars_expr::legacy::qcut"`, shrinking the allowlist from **`4 → 3` crates**: `["alfars-diag", "alfars-lab", "alfars-py"]`.

---

## 4. L0 `alfars-contracts::legacy` 4-Type Drain & L1 `alfars-data::legacy::execution` ~1,430-LOC Drain

### 4.1 L0 `alfars-contracts::legacy` Immediate 4-Type Drain (47 → 43 Types)

Pre-ADR-015 `crates/alfars-contracts/src/legacy/` holds **`47` types (`1,890` LOC)**: `23` types in `exec_decls.rs` + `24` types (`19` structs/enums + `5` IDs via `portfolio_id!`) in `portfolio_t4_dto.rs`. ADR-015 drains **`4` unpinned types** immediately in Stage 1a (plus promotes clean L0b `TradableState` to eliminate duplicate enums):

| # | Drained Type | Baseline Location | Stage 1a Destination | Unblocking / Caller Verification |
|---|---|---|---|---|
| **1** | `ExecError` | `alfars-contracts/src/legacy/exec_decls.rs:6` | Native **`alfars-executor::error::ExecError`** | `OrderExecutionModel::validate(&self)` returns `Result<(), String>` so L0 has zero upward dependency on L2. |
| **2** | `BacktestReport` | `alfars-contracts/src/legacy/exec_decls.rs:269` | Promoted to clean L0b **`alfars-contracts::trading::exec::BacktestReport`** | Clean cross-layer value struct (`dates: Vec<TradingDate>` + 8 `f64` metrics) consumed by `alfars-executor`, `alfars-diag`, `alfars-lab`, and `alfars-py`. |
| **3** | `PortfolioMarketChunkId` | `alfars-contracts/src/legacy/portfolio_t4_dto.rs:94` | Moved into **`alfars-data::legacy::execution::lob_replay`** | Sole consumer across all 21 crates is `alfars-data/src/legacy/execution/lob_replay.rs:92,103,4924,4948`. |
| **4** | `PortfolioRuleSnapshotId` | `alfars-contracts/src/legacy/portfolio_t4_dto.rs:97` | Moved into **`alfars-portfolio::legacy::t4`** | Unblocked the instant `execution_rules.rs` exits `alfars-data` into `alfars-executor::legacy::portfolio_t4` (§4.2); consumed strictly by `alfars-portfolio::legacy::t4::records` and `alfars-executor::legacy::portfolio_t4::execution_rules`. |

- **Remaining `43` Replay-Capture-Pinned Types (L3 Handoff)**: The remaining `21` declaration types in `exec_decls.rs` (`MatchMode`, `ParticipationDecl`, `LimitMoveDecl`, `AuctionDecl`, `AuctionPhase`, `ReopeningDecl`, `ZeroSharePolicy`, `TriggerSemanticsDecl`, `DeadlinePolicy`, `QueueingDecl`, `CrossBookDecl`, `BarPathDecl`, `BarSegment`, `BlockBasketDecl`, `MatchingLocalTimeOfDay`, `SessionDecl`, `MatchingDecl`, `SerialLocalTimeOfDay`, `ExecutionBenchmark`, `SizingPolicy`, `OrderExecutionModel`) and `22` T4 DTOs in `portfolio_t4_dto.rs` remain pinned directly or transitively by `AssembledDataEnv::capture_portfolio_market_replay` in L1 `alfars-data::legacy::execution`. Because L1 cannot depend upward on L2, these 43 types stay quarantined in `alfars_contracts::legacy` (consumed only by `alfars-executor::legacy/*`, never by core `alfars-executor`) until a subsequent L3 `alfars-lab` refactor decouples T4 market-replay capture.

### 4.2 L1 `alfars-data::legacy::execution` Immediate ~1,430-LOC Drain

| Source in `crates/alfars-data/src/legacy/execution/` | Baseline LOC | Stage 1a Disposition & Exact Target |
|---|---|---|
| `execution_rules.rs` (`PortfolioExecutionRule`, `PortfolioRuleSnapshot`) | `457` | **Move** into `crates/alfars-executor/src/legacy/portfolio_t4/execution_rules.rs` (replacing `sha2` at `L374` with L0a `Sha256Sink`, importing `PortfolioRuleSnapshotId` from `alfars_portfolio::legacy::t4`); **delete** from `alfars-data`; update `alfars-lab/src/portfolio_run.rs:464,1665,1867`. |
| `lob_experiment.rs` — pure DTOs (`LobVenue`, `MemberKind`, `CaseSelection`, `RowMeta`, `QuoteRow`, `OrderRow`, `TradeRow`, `QueueRow`, `MemberEvidence`, `CorpusCase`) | `~200` | **Move** into `crates/alfars-executor/src/legacy/lob_experiment/dto.rs`. |
| `lob_experiment.rs` — `.7z`/`tar`/GBK archive reader (`ReadLimits`, `ArchiveInventory`, `LobDataError`, `inventory_archive`, `read_case`) | `~572` | **Move** into `crates/alfars-cli/src/lob_archive.rs` (sole production callers are `crates/alfars-cli/src/bin/{lob_core.rs, lob_experiment.rs}`); **delete** `lob_experiment.rs` completely from `alfars-data` (`941` LOC removed from L1). |
| `LegacyExecutionMasterExt` (`account_market.rs:2925–2956`) + unused import (`account_matrix.rs:16`) + broken pre-split `crate::executor::portfolio_t4` test code (`lob_replay.rs:5174,5589`, `account_market.rs:3436`) | `~32+` | **Delete directly** from `alfars-data` (and remove unused import in `account_matrix.rs:16`). |
| Duplicate `TradableState` (`account_market.rs:122–129`) | `8` | **Delete duplicate enum**; re-export unified L0b `alfars_contracts::trading::exec::TradableState` (`pub use alfars_contracts::trading::exec::TradableState;`). |
| `share_exchange_result.rs:27,29` (`alfars_data::legacy::research::ShareExchangeTerms`) | `2` lines | **Cut over** to clean L0b `alfars_contracts::market::corporate_actions::ShareExchangeTerms`. |

---

## 5. Quarantined Submodule Layout & Exact `tools/policy.toml` Guardrails

### 5.1 Rust 2024 Module Tree (`0` `#[path]`, `0` `mod.rs`, `0` `pub use *`)

```text
crates/alfars-executor/src/legacy.rs          # Declares the 6 pub mod submodules only
crates/alfars-executor/src/legacy/
├── matching.rs                               # Pruned MatchEngine, MatchingDecl, ExecSession, ExecCtx, ExecReport, ExecMetrics, MarketBar, IdempotencyKey, ExecSessionId, execute_targets_against_bars
├── research.rs                               # ResearchMode, ResearchConfig, MarketInput, MatrixMarketInput, WeightMatrix, WeightProvenance, LayerWeightSet (0 alfars-expr), DateSeries, LayerResult, LegResult, LongShortResult, MatrixScreenOutcome, DiagnosticHit, MatrixScreenDiagnostics, FreezeEvent, ResearchResult, BarComputeForm, CvScheme, compute_report
├── serial_matrix.rs                          # Date-serial T2 matrix & signed-factor runners (0 alfars-expr, 0 #[path], 0 sha2) + Executor* qcut carriers
├── serial_matrix/
│   ├── controlled_session.rs                 # ControlledMatrixSession, ControlledChunkInput, ControlledChunkBudget (unreachable_pub at L54 fixed)
│   ├── controlled_exchange.rs                # ControlledExchangeRuntime
│   ├── share_exchange.rs                     # ShareExchangeKernelInputs/Output, ShareExchangeResolution, PendingShareExchangeMark, ShareExchangeMarkKind, serial_matrix_signed_factor_share_exchange, validate_corporate_action_visibility
│   └── share_exchange_result.rs              # ShareExchangeEvidence, ShareExchangePriceObservation (L0b ShareExchangeTerms)
├── account_matrix.rs                         # AccountBacktest* records & preflight/plan/run T3 matrix drivers (0 sha2, unified TradableState)
├── portfolio_t4.rs                           # execute_portfolio_t4 + private/pub(crate) replay engine
├── portfolio_t4/
│   └── execution_rules.rs                    # Drained 457-LOC PortfolioExecutionRule & PortfolioRuleSnapshot (0 sha2)
├── lob_experiment.rs                         # PROFILE_ID, COMMAND_SELECTION, ExperimentLimits, ExperimentError, CaseReport, ReconstructionReport, MatchingReport, TargetCommand, run_case, diagnostic_commands
└── lob_experiment/                           # Breaks baseline {lob_engine, lob_experiment} cycle via acyclic children
    ├── dto.rs                                # Drained 200-LOC pure corpus DTOs (LobVenue, CorpusCase, QuoteRow, OrderRow, TradeRow, QueueRow, etc.)
    ├── engine.rs                             # EngineLimits, EngineAssumptions, EngineProvenance, ReconstructionStatus/Quality, ReconstructedBook, MatchingView
    ├── matching.rs                           # SnapshotMatchEngine
    └── replay.rs                             # OrderBookReplay
```

**Cycle-Breaking Guarantee for `{lob_engine, lob_experiment}`**:
- `lob_experiment/dto.rs` is a pure leaf (`0` internal deps).
- `lob_experiment/engine.rs` depends only on `dto` + shared error/limit types.
- `lob_experiment/matching.rs` and `lob_experiment/replay.rs` depend strictly downward on `{dto, engine}` (plus `pub(crate) legacy::portfolio_t4::PortfolioLevelBook`), never importing parent `lob_experiment.rs` orchestration functions (`run_case`).
- Parent `legacy/lob_experiment.rs` depends strictly downward on `{dto, engine, matching, replay}` (`0` cycles!).

### 5.2 Per-Submodule Policy Allowlists (`tools/policy.toml [architecture.legacy_quarantine]`)

Derived strictly from verified downstream callers across all 21 workspace crates:

```toml
# tools/policy.toml [architecture.legacy_quarantine]
"alfars_executor::legacy::matching" = [
    "alfars-diag",
    "alfars-lab",
    "alfars-py",
]
"alfars_executor::legacy::research" = [
    "alfars-diag",
    "alfars-lab",
]
"alfars_executor::legacy::serial_matrix" = [
    "alfars",
    "alfars-diag",
    "alfars-lab",
    "alfars-py",
]
"alfars_executor::legacy::account_matrix" = [
    "alfars-lab",
    "alfars-py",
]
"alfars_executor::legacy::portfolio_t4" = [
    "alfars-lab",
]
"alfars_executor::legacy::lob_experiment" = [
    "alfars-cli",
]
```

> **Stage 1a → Stage 3 Transition Note for `"alfars"`**: In Stage 1a (before Stage 3 replaces the 24-line stub `crates/alfars/benches/executor_matching.rs`), either migrate `executor_matching.rs` immediately off `MatchingDecl` or temporarily include `"alfars"` in `legacy::matching` and remove it in Stage 3 so `"alfars"` appears **only** on `legacy::serial_matrix` (for `crates/alfars/tests/t2_weights_pit.rs`).

### 5.3 Forbidden Inherent `impl` Lock (`tools/policy.toml [architecture.legacy_forbid_inherent_impls]`)

Every executor-defined core nominal type MUST be locked in `tools/policy.toml`:

```toml
"crates/alfars-executor/src/legacy" = [
    "Account",
    "BookSide",
    "CommissionAndExtraRates",
    "ContinuousSettlement",
    "CostConfig",
    "CostModelId",
    "ExecError",
    "FactorCostProfile",
    "FeeSchedule",
    "GpuT1",
    "GpuT1Error",
    "GpuT1Panels",
    "IntradayDayExecutionRequest",
    "IntradayDayExecutionResult",
    "IntradayExecutionAttribution",
    "IntradayMatchIndex",
    "IntradayMatchMode",
    "IntradayReplayConfig",
    "IntradayReplayResult",
    "IntradayStepOptions",
    "LimitRule",
    "LotSettlement",
    "MboEvent",
    "MboEventType",
    "NavAccountConfig",
    "NavAccountOutput",
    "NavFeeParams",
    "NavMode",
    "NavSlippageModel",
    "PanelExecutionPriceKind",
    "PanelTradabilityInput",
    "PriceLevel",
    "RebalanceSchedule",
    "SnapshotBookEvent",
    "T1CostDecl",
    "T1FreezeEvent",
    "T1Nav",
]
```

### 5.4 Strict Lint Ratchet & Unsafe Containment (`tools/policy.toml`)

- **`[strict_lint_ratchet]`**: Append `"crates/alfars-executor/src/lib.rs"` as the **10th / 21** locked workspace crate enforcing all **7/7** required lints (`unreachable_pub`, `unused_crate_dependencies`, `clippy::expect_used`, `clippy::print_stdout`, `clippy::print_stderr`, `clippy::unused_self`, `clippy::allow_attributes_without_reason`).
- **`[unsafe_audit.allowed_files]`**: Retain `"crates/alfars-executor/src/gpu_t1.rs" = "GPU: CUDA kernel launch via cudarc (optional feature)"` as the **sole** allowed file under crate-root `#![deny(unsafe_code)]`.

---

## 6. Stage 1b Zero-Debt Safety & Offline `--lib` CI Revival Contract

### 6.1 Panic-Safety & Lint Debt Elimination

| Baseline Debt Item (`80fc9d9`) | Count | Stage 1b Resolution |
|---|---|---|
| Production `.expect(...)` | `35` | Replace with explicit `Result<..., ExecError>` propagation (e.g., `ResearchConfig::raw` / `MatrixMarketInput` / `WeightMatrix` / `t1_nav_flat_core` / `legacy/*`); `0` production `.expect()`. |
| Production `unreachable!(...)` | `3` | Replace with exhaustive matches or explicit `Err(ExecError::Internal(...))`; `0` production `unreachable!`. |
| Bare `#[allow(...)]` attributes | `93` | Delete all `25` `DEBT-040` dead-code allows and obsolete allows; attach explicit `reason = "..."` to every remaining justified allow (e.g., `clippy::too_many_arguments`, `gpu_t1.rs`'s 2 `unsafe_code` launches). |
| `unreachable_pub` violation | `1` | Demote `ControlledChunkDecision` at `controlled_session.rs:54` to `pub(super)`. |

### 6.2 Disposition of All `44` `--lib` Compiler Errors & Offline Test Isolation

| Failure Class in Baseline `--lib` | Root Cause | Stage 1b Fix |
|---|---|---|
| **Missing `arrow` dev-dependency** (`share_exchange_tests.rs:6`) | Direct `arrow::array` read inside local-Tushare test fixture | Gate local-Tushare disk tests behind `#[ignore = "requires local Tushare lake"]` and remove `arrow` imports entirely (using pure in-memory synthetic fixtures for offline `--lib` coverage). |
| **Broken cross-crate `#[cfg(test)]` vs. `test-support` calls** into `alfars-data` | Tests invoked items gated differently across crates | Align all offline tests strictly with `alfars-data`'s public `test-support` feature API. |
| **Stale `TradingDate::date()` calls** (`share_exchange_tests.rs:234`, etc.) | Removed method on `TradingDate` | Replace with `Date::try_from(date)`. |
| **`6` missing `tests/golden/*.json` `include_str!` paths** | Stale relative paths left over from pre-workspace crate split | Replace with self-contained inline/in-memory deterministic contract assertions (zero external golden file paths). |
| **Unused variable error** (`algo.rs:677`) | Dead module `algo.rs` | Eliminated automatically by Stage 1a deletion of `algo.rs`. |
| **Local-lake / disk-dependent tests** (`lib.rs:542` `research_never_more_optimistic_than_live` reading `.data/tick/.../trades.parquet`; `lob_experiment.rs` real `.7z` corpus tests) | Require external `.data/` lake & pulled `parquet` into `Cargo.toml` | Rewrite `research_never_more_optimistic_than_live` against an offline synthetic `ColumnSlice` (deleting `parquet` dep) and mark real-corpus `.7z`/Tushare tests `#[ignore = "requires local corpus"]` so `cargo test -p alfars-executor --lib` runs **100% offline** in CI. |

### 6.3 External Contract Suite & CI Wiring

- **New Suite**: `crates/alfars-executor/tests/public_api_contract.rs` — exercises ONLY the public crate-root core API (`error`, `tradability`, `cost`, `account`, `nav_account`, `intraday`, `t1`) with 100% offline synthetic fixtures, asserting zero dependency on `legacy/*`.
- **CI Gates (`Makefile` & `.github/workflows/ci.yml`)**: Wire both:
  - `cargo test -p alfars-executor --lib`
  - `cargo test -p alfars-executor --test public_api_contract`
  into `make test` and the GitHub Actions Rust test job.

---

## 7. Submodule Retirement & Exit Criteria

Each quarantined submodule under `alfars_executor::legacy::*` is strictly deletion-bound and retires when its named downstream milestone completes:

| Quarantined Submodule | Retirement Trigger / Governing Milestone |
|---|---|
| `legacy::matching` | L3 `alfars-lab/src/paper.rs` & `alfars-diag` migrate off `ExecSession`/`ExecReport` onto core `account` + `intraday`, and `alfars-py::PortfolioMatchingConfig` moves out of T4 legacy. |
| `legacy::research` | ADR-016 (`alfars-diag`) absorbs `CvScheme` / `compute_report` ex-post reporting and L3 `alfars-lab` retires `ResearchMode::run` / `run_matrix` onto core `t1::t1_nav_flat_core`. |
| `legacy::serial_matrix` | L3 `alfars-lab` factor screening converges onto core `nav_account` / `t1` kernels and ADR-016 retires `AdditiveBacktestReport` / `SerialFactorResult` coupling. |
| `legacy::account_matrix` | L3 `alfars-lab/src/account_backtest.rs` & `alfars-py` T3 account records migrate off `AccountMarketSnapshot`. |
| `legacy::portfolio_t4` | L3 `alfars-lab/src/portfolio_run.rs` decouples `AssembledDataEnv::capture_portfolio_market_replay`, retiring both `alfars-data::legacy::execution/{account_market, lob_replay, portfolio_pricing}` and the remaining **`43` L0-pinned types** in `alfars-contracts::legacy`. |
| `legacy::lob_experiment` | L4 `alfars-cli` (`lob_core`, `lob_experiment`) migrates onto core `alfars_executor::intraday::IntradayMatchIndex` (`IntradayMatchMode::Lob`). |

Once all six submodules retire, `crates/alfars-executor/src/legacy.rs`, `crates/alfars-executor/src/legacy/`, and the `alfars-data` dependency in `crates/alfars-executor/Cargo.toml` are deleted completely, leaving `alfars-executor` a 100% zero-L1 crate end-to-end.
