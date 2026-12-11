# `alfars-contracts` Specification

> Layer: **L0b (`alfars-contracts`)** · Architecture: [alfars-contracts.md](../../architecture/modules/l0/alfars-contracts.md) · Governing ADR: [ADR-007](../../decisions/ADR-007-l0-core-contracts-decomposition.md)

This specification defines the public domain contracts, strongly typed cross-domain IDs, object-safe read-only views, invariant validators, pruning decisions, and legacy quarantine boundary for `alfars-contracts` (physically extracted as L0b `crates/alfars-contracts` in ADR-007 Stage 2b via zero-`#[deprecated]` direct cut).

### Lint & Dependency Compliance Baseline
- `#![forbid(unsafe_code)]`, `no_build_rs = true`, and all **11 strict L0 `deny` lints enforced at crate root (`lib.rs`) with 0 `#[allow]`** across all 26 source files ([l0/README.md](../../architecture/modules/l0/README.md)).
- Workspace dependencies: **strictly `alfars-core` only** (zero L1–L4 deps, zero heavy external deps).
- Pure-contract discipline: data representations, invariant validators (`validate`), read-only traits, and deterministic fingerprinting only — **zero business algorithms**.

---

## 1. Cross-Domain Identity Contracts (`domain_ids/`)

All 33 SHA-256 hex identity types under `domain_ids/` (plus `governance::artifact_closure::ArtifactClosureId`, 34 total) directly compose `alfars_core::ids::Sha256Hex<Tag>` behind private tuple fields with `#[serde(transparent)]` — guaranteeing canonical 64-char lowercase hex on both construction (`parse` / `from_digest`) and wire deserialization while preserving exact domain error types and JSON string representation.

| Submodule | Canonical Public Types |
|---|---|
| `domain_ids/audit.rs` | `AuditIdError`, `ApprovalId(pub u64)`, `ArchiveId(pub u64)`, `DecisionEventId` (`Sha256Hex`) |
| `domain_ids/warehouse.rs` | `WarehouseIdError`, `WarehouseForeignId`, `FactorValueId`, `FactorValueContentId`, `PerformanceSnapshotId`, `WarehouseArtifactId`, `WarehouseBatchId`, `NamespaceHeadKey`, `WarehouseDependencyEdgeId` (all `Sha256Hex`), `CanonicalMissingReason`, `CanonicalFactorValueInput<'a>` |
| `domain_ids/expr.rs` | `FactorIdError`, `FactorId(pub u64)`, `FactorDefinitionId`, `FactorEvaluationId`, `FactorReleaseId`, `FactorCandidateId`, `FactorResearchScopeId` (all `Sha256Hex`), `FactorLifecycle`, `FactorFreshness`, `FactorAdmissionVerdict`, `FactorAdmissionRejection`, `FactorAdmissionDisposition`, `FactorDueReason`, `FactorFreshnessVerdict` |
| `domain_ids/diag.rs` | `DiagReportId(pub u64)`, `HypothesisId(pub u64)`, `LifecycleLabel`, `LifecycleTransition`, `HypothesisFamilyId`, `FamilyAliasId`, `FamilyPolicyId`, `HypothesisAttemptId`, `CohortAttemptLinkId`, `CohortId`, `MultipleTestingSnapshotId`, `OutOfSampleLedgerEntryId`, `SimilaritySnapshotId`, `W2StatisticalRunId` (all `Sha256Hex`), `OptCmpReport` |
| `domain_ids/opt.rs` | `OptIdError`, `OptRunId`, `WeightArtifactId` (both `Sha256Hex`) |
| `domain_ids/strat_risk.rs` | `StratId(pub u64)`, `SamplingSemantics`, `RelaxEventId(pub u64)`, `NetPositionView` |
| `domain_ids/distributed.rs` | `DistributedResearchErrorCode`, `DistributedIdError`, `MiningWaveSpecId`, `MiningWaveId`, `ResearchTaskId`, `ResearchWorkerId`, `ResearchWorkerSessionId`, `ResearchTaskCheckpointId`, `ResearchTaskReceiptId` (all `Sha256Hex`) |

---

## 2. Market Domain (`market/`)

### `market/missing.rs` (Extracted Leaf — Breaks Legacy `matrix ↔ signal` Cycle)
```rust
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MissingReason {
    Missing,
    NotTradable,
    Zero,
    NotInUniverse,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MatrixError {
    ShapeOverflow { rows: usize, assets: usize },
    ShapeMismatch { rows: usize, assets: usize, values_len: usize, missing_len: usize },
    BareNaN { index: usize },
}
// Implements `fmt::Display` and `std::error::Error`.
// Zero imports from `signal.rs`. `AlignedMatrix`, `MatrixRole`, `TimeAxis`, and
// `MatrixError::IncompatibleAxis` are deleted (0 external callers).
```

### `market/data_views.rs`
Object-safe read-only view traits allowing L2 pure-math crates (`alfars-risk`, `alfars-book`, `alfars-portfolio`) to consume sealed `alfars-data` snapshots with zero `datafusion` dependency while preserving exact SHA-256 owner fingerprints:
- `DataViewError` (`Debug + Clone + PartialEq + Eq + Display + Error`)
- `EffectiveChannelView<'a>`
- Object-safe traits:
  - `DailyReturnView`
  - `IndustryMembershipView`
  - `BenchmarkWeightView`
  - `DailyStyleObservationsView`
  - `DailyStyleInputView`
  - `DailyStyleProjectionView`
  - `TerminationNoticeView`

### `market/prices.rs`
```rust
#[derive(Debug, Clone, PartialEq)]
pub struct PriceView {
    pub instruments: Vec<InstrumentId>,
    pub dates: Vec<TradingDate>,
    pub prices: Vec<f64>, // row-major: dates × instruments
    pub data_version: DataVersion,
}
```

### `market/corporate_actions.rs`
- `CorporateActionError` (`Debug + Clone + PartialEq + Eq + Display + Error`)
- `ShareExchangeTerms` (validated conversion ratio, cash component, rounding/fractional handling; panic-free `const fn recognition_date` & checked `try_recognition_date`)
- `CorporateActionKind` (`ShareExchange(Box<ShareExchangeTerms>)` keeps stack footprint compact with bit-exact Serde JSON)
- `CorporateActionEvent` (immutable PIT-safe corporate action with revision lineage and canonical SHA-256 wire digest)

---

## 3. Alpha Domain (`alpha/signal.rs`, → `market::missing`)

Decouples `alfars-book` from `alfars-strat` / `lightgbm3`:
- `SignalError` (`ShapeOverflow`, `ShapeMismatch`, `BareNaN`, `Evaluation`, `Internal`)
- `SignalCtx`, `SignalValues`, `SignalArtifactRef<'a>`
- `InfoSet`, `SignalHealth`
- `trait Signal`
- `MappingShape`, `SignConvention`, `SignalMapping`

### Invariants
- `SignalValues` forbids bare `f64::NAN` without a corresponding explicit `MissingReason`.
- Dimensions `(dates.len(), instruments.len())` are checked for overflow on construction (`ShapeOverflow` / `ShapeMismatch`).

---

## 4. Trading Domain (`trading/`, → `market`)

### `trading/exec.rs`
- `OrderId(pub u64)`, `ExecEventId(pub u64)`
- `OrderSide { Buy, Sell }` (`Debug + Clone + Copy + PartialEq + Eq + PartialOrd + Ord + Hash + Serialize + Deserialize`) — **single canonical side enum across the workspace** (`portfolio_t4::Side` deleted via zero-`#[deprecated]` direct cut; identical Serde unit-variant wire format `"Buy"` / `"Sell"`)
- `Fill`, `FillStatus`, `PartialReason`, `RejectReason`

### `trading/account_snapshot.rs`
Three-tier real-account snapshot allowing `alfars-portfolio` to compute rebalance deltas without depending on `alfars-executor`:
- `AccountSnapshotError`
- `PositionTier` (`settled_qty`, `sellable_qty`, `pending_buy_qty`, `pending_sell_qty`, plus `remaining_sellable_qty`)
- `TieredAccountSnapshot` (`account`, `as_of`, `cash_available`, `cash_reserved`, `positions`, `nav`, `version`; `new(...) -> Result<Self, AccountSnapshotError>` and `validate(&self) -> Result<(), AccountSnapshotError>`)

### Invariants
- All cash, NAV, and quantity fields must be finite.
- `pending_buy_qty >= 0.0`, `pending_sell_qty >= 0.0`, `0.0 <= sellable_qty <= settled_qty` for long A-share T+1 inventory, and `cash_reserved >= 0.0`.

---

## 5. Governance Domain (`governance/`, → `trading`, `domain_ids`)

### `governance/decision_facts.rs`
Pure-value decision facts returned by L2 engines (`alfars-risk`, `alfars-book`) and persisted by L3 orchestrators into `alfars-audit`:
- `RelaxCategory`
- `RiskInterventionFact`, `RelaxDecisionFact`, `BreakerVerdictFact`
- `DecisionFact { RiskIntervention(..), RelaxDecision(..), BreakerVerdict(..) }`

### `governance/risk_exec_facts.rs`
Strongly typed audit-ledger fact DTOs shared across `risk`, `executor`, `portfolio`, and `audit`:
- Risk facts: `RiskDecision`, `InterventionMode`, `InterventionTrigger`, `InterventionPlan`, `InterventionRecord`
- Account & order ledger facts: `AccountId`, `DecisionId`, `OrderVersion`, `PositionEffect`, `OrderType`, `TimeInForce`, `OrderStatus`, `PositionBasis`, `DeliveryMonthRule`, `ExpiryRule`, `OvernightDisposition`, `TriggerCondition`, `TriggerType`, `TriggerSpec`, `LegGroup`, `LockStatus`, `LotSource`, `OrderDisposition`, `OrderInit`, `Order`, `CashBook`, `PositionLot`, `PositionBook`, `AccountState`, `AccountSnapshot`
- Reconciliation & execution facts: `Severity`, `ReconcileDiff`, `ExternalOperation`, `ReconcileResult` (dead `startup_recovery: Option<ResearchCheckpoint>` field and `ResearchCheckpoint` struct deleted), `ExecFactPayload`, `ExecFactKind`, `ExecFact`

### `governance/artifact_closure.rs`
Immutable Research (RW) → Production (RO) promotion contracts:
- `ARTIFACT_CLOSURE_FORMAT_VERSION: u16 = 1`
- `WarehouseMode { ResearchRw, ProductionRo }`
- `ArtifactKind`, `ClosureError`
- `ArtifactClosureId`, `ArtifactClosureIdInputs<'a>`, `ArtifactClosureInput`, `ArtifactClosure`
- `PromotionBinding`, `PromotionReceipt`
- **Canonical identity invariant**: `ArtifactClosure`'s content-addressed SHA-256 explicitly excludes `materialized_cache_hint`.

---

## 6. Quarantined Legacy Surface (`legacy/` — No New Consumers)

Exists solely because L1 `alfars-data::legacy::execution` currently hosts misplaced L2 replay/pricing modules (`crates/alfars-data/src/legacy/execution/{lob_replay.rs, portfolio_pricing.rs, execution_rules.rs, account_market.rs}`), which cannot depend upward on L2 crates. Under [ADR-014](../../decisions/ADR-014-l2-pure-compute-portfolio-construction-plane-decomposition.md), **6 zero-`alfars-data` types** (`PortfolioPreparationId`, `PortfolioExecutionId`, `PortfolioRunId`, `PortfolioOrderId`, `PortfolioFillId`, `ResolvedPortfolioBook`) were drained immediately out of `legacy/portfolio_t4_dto.rs` into `alfars_portfolio::legacy::t4`, leaving **24 `alfars-data`-pinned types** (`1,611 LOC`) plus `exec_decls.rs` to be retired in full under ADR-015 (`alfars-executor`).

| Quarantined Submodule | Held Pure DTOs | Mandatory Exit Condition |
|---|---|---|
| `legacy/portfolio_t4_dto.rs` (`24` remaining pinned types, `1,611 LOC`; `6` types drained to `alfars_portfolio::legacy::t4` under ADR-014) | `PortfolioTargetId`, `PortfolioMarketReplayId`, `PortfolioMarketChunkId`, `PortfolioPriceSnapshotId`, `PortfolioRuleSnapshotId`, `PortfolioError`, `PortfolioAllocationDecl` (including pure `resolved` validation), `PortfolioSleeveInput`, `PortfolioBookReconstructionDecl`, `PortfolioBookAction`, `PortfolioReconstructionSegmentDecl`, `PortfolioMarketDataDecl`, `PortfolioSizingSourceDecl`, `PortfolioMarkPolicy`, `PortfolioCostDecl`, `PortfolioT4Decl`, `PortfolioRunLimits`, `PortfolioRunRequest`, `PortfolioBookBindingInit`, `PortfolioBookBinding`, `PortfolioCommittedBookSource<'a>`, `PortfolioDateBinding`, `PortfolioTargetInputs`, `PortfolioTargetSnapshot` (validated constructor `new` + `validate_owner` + canonical SHA-256 fingerprint) | Delete entire module once ADR-015 (`alfars-executor`) evicts `crates/alfars-data/src/legacy/execution/{lob_replay.rs, portfolio_pricing.rs, execution_rules.rs, account_market.rs}` into L2 |
| `legacy/exec_decls.rs` | `ExecError`, `MatchMode`, `ParticipationDecl`, `LimitMoveDecl`, `AuctionDecl`, `AuctionPhase`, `ReopeningDecl`, `ZeroSharePolicy`, `TriggerSemanticsDecl`, `DeadlinePolicy`, `QueueingDecl`, `CrossBookDecl`, `BarPathDecl`, `BarSegment`, `BlockBasketDecl`, `MatchingLocalTimeOfDay`, `SessionDecl`, `MatchingDecl`, `SerialLocalTimeOfDay`, `ExecutionBenchmark`, `SizingPolicy`, `OrderExecutionModel`, `BacktestReport` | Delete entire module and return to `alfars-executor` once ADR-015 evicts `crates/alfars-data/src/legacy/execution/lob_replay.rs` to L2 |

---

## 7. Surface Pruning, Re-Homing & Direct-Cut Summary (Stage 1d & Stage 2b Completed)

### Deleted (Zero External Callers / Duplicate Enums — Zero `#[deprecated]` Shims)
- `AlignedMatrix`, `MatrixRole`, `TimeAxis`, and `MatrixError::IncompatibleAxis` (0 external callers across workspace; `MissingReason` & `MatrixError` live in leaf `market/missing.rs` with zero imports from `alpha/signal.rs`)
- `portfolio_t4::Side` and `impl From<Side> for OrderSide` (unified directly onto `trading::exec::OrderSide` across `alfars-portfolio`, `alfars-executor`, and `alfars-py` with zero JSON/wire regression)
- `ResearchCheckpoint` and `ReconcileResult::startup_recovery` (`governance/risk_exec_facts.rs`; never serialized, always hardcoded `None` in `alfars-executor/src/reconcile.rs`)
- `alfars_core::contracts` module (deleted completely in Stage 2b; all 14 downstream crates direct-cut onto `alfars-contracts` with zero `#[deprecated]` shims)

### Retained as Pure DTO (Canonical Digest & Invariant Participant)
- `PortfolioDateBinding` (`legacy/portfolio_t4_dto.rs`): retained as a pure validated DTO with `new` / `at` / `active_opt_runs` / `deterministic_fingerprint` because `PortfolioTargetSnapshot` persists `date_bindings: Vec<PortfolioDateBinding>` in `validate_owner()` and canonical SHA-256 fingerprinting (`alfars.portfolio.target\0`).

### Re-Homed Out of L0 into L2 `alfars-portfolio`
- `project_long_only_weights` → **L2 `alfars-portfolio`** (`crates/alfars-portfolio/src/blend.rs`, re-exported at `alfars_portfolio::project_long_only_weights` with T4 wrapper in `alfars_portfolio::legacy::t4::target`)
- `build_portfolio_target` → **L2 `alfars-portfolio`** (`crates/alfars-portfolio/src/legacy/t4/target.rs`, delegating blending to core `alfars_portfolio::blend_sleeves` and constructing snapshots through invariant-preserving `PortfolioTargetSnapshot::new(PortfolioTargetInputs)`)
- **ADR-014 6-type L0 drain**: `PortfolioPreparationId`, `PortfolioExecutionId`, `PortfolioRunId`, `PortfolioOrderId`, `PortfolioFillId`, and `ResolvedPortfolioBook` moved out of `legacy/portfolio_t4_dto.rs` into `crates/alfars-portfolio/src/legacy/t4.rs` (`30 → 24` types remaining in `portfolio_t4_dto.rs`).

### Remaining Quarantined Legacy Surface (Policy-Enforced)

| Quarantined Surface | Policy Allowlist (`tools/policy.toml`) | Target End-State |
|---|---|---|
| `alfars_contracts::legacy::*` | `alfars-data`, `alfars-executor`, `alfars-portfolio` | Re-home `alfars-data` replay/pricing callers into L2 and delete `legacy/` |
