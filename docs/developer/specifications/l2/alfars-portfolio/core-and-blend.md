# `alfars-portfolio::{error, semantics, target, blend}` Specification

> Layer: **L2 Pure-Compute Multi-Book Portfolio Construction & Rebalance Planning Plane (`alfars-portfolio` Foundation & Blending)** · Architecture: [alfars-portfolio.md](../../../architecture/modules/l2/alfars-portfolio.md) · Governing ADR: [ADR-014](../../../decisions/ADR-014-l2-pure-compute-portfolio-construction-plane-decomposition.md)

This specification defines the public and crate-internal contracts for the zero-internal-dependency native error leaf (`error`), position and price-timing semantics (`semantics`), target position and rebalance plan carriers (`target`), market-agnostic multi-sleeve temporal alignment and long-only weight projection (`blend`), and the Stage 3 stateless Python entrypoint `alfars.blend_sleeves`.

## Compliance Baseline

- **Strict Acyclic Foundation DAG**: `error` and `semantics` are pure leaves (`0` internal dependencies); `target` depends strictly on `{error, semantics}`; `blend` depends strictly on `error`. Zero `core → legacy` back-edges exist, and `semantics ⊥ blend`.
- **Minimal 3-Prod / 0-Dev Dependency Profile**: None of these modules may import `alfars-book`, `alfars-risk`, `alfars-data`, `alfars-persistence`, `alfars_contracts::legacy`, `sha2`, `chrono`, or `serde_json`. Permitted workspace and third-party crates for the entire `alfars-portfolio` crate are strictly `alfars-core`, `alfars-contracts`, and `serde`.
- **Market-Agnostic Core**: Zero `"CN"` market hardcoding, zero hardcoded `MarketTz::Utc` or `MarketTz::AsiaShanghai`, and zero `*_cny` fields appear anywhere in core modules. Every calendar-date projection accepts an explicit `market_tz: MarketTz`.
- **Caller-First Public Surface**: Every `pub` struct, enum, constant, function, or method cites concrete production callers (`crate/file:line`) targeted in ADR-014 Stages 1–3. Zero-caller placeholders (`align`, `alloc`, old `deadzone`, `merge`, `view::aggregate`, `normalize_positions`, `PositionSemantics::new`, `chain_cash`) are deleted directly in Stage 1 ([legacy.md](legacy.md#3-stage-1-zero-caller-direct-deletion-manifest)).
- **Safety & Hygiene**: `#![forbid(unsafe_code)]`, locked as the **9th / 21** crate in `tools/policy.toml [strict_lint_ratchet]` (7/7 lints), zero production `.unwrap()` / `.expect()` / bare `#[allow]`, Rust 2024 module layout (`0` `mod.rs`, `0` `pub use *`, `0` `#[path]`).

---

## 1. `error` — Native Zero-Internal-Dependency Error Leaf

`error` (`crates/alfars-portfolio/src/error.rs`) replaces the baseline re-export of `alfars_contracts::legacy::portfolio_t4_dto::PortfolioError` (`src/error.rs:3`) with a native, market-agnostic error taxonomy depending solely on `std::fmt`, `std::error::Error`, and L0a `alfars_core::ids::InstrumentId`. Quarantined CN-LOB T4 persistence error variants (`OwnerConflict`, `MissingOwner`, `UnsupportedFormat`, `UnsupportedCapability`, etc.) remain isolated on `legacy::t4::T4PortfolioError` with a one-way `From<crate::error::PortfolioError> for T4PortfolioError` bridge strictly inside [`legacy::t4`](legacy.md#2-quarantined-module-alfars_portfoliolegacyt4).

### 1.1 `PortfolioError`

```rust
use std::fmt;

use alfars_core::ids::InstrumentId;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PortfolioError {
    /// Invalid dimension, non-finite or out-of-range scalar, empty input,
    /// unsorted/duplicate axis, unnormalized weights, or invalid snapshot/config.
    InvalidInput { detail: String },
    /// Duplicate instrument encountered within a target position set or sleeve axis.
    DuplicateInstrument { instrument: InstrumentId },
    /// Sleeve rebalance schedules or axes are misaligned (e.g., mismatched first
    /// rebalance instant, non-strictly-increasing timestamps, or no active book).
    ScheduleMismatch { detail: String },
    /// Missing, non-positive, or non-finite price required for valuation or sizing.
    PriceUnavailable { reason: String },
    /// Planned buy notional exceeds available spendable cash plus sell proceeds.
    BudgetMismatch { detail: String },
    /// Requested allocation, date count, asset count, or cell count exceeded
    /// caller-supplied limits or reservation failed.
    ResourceLimit { detail: String },
    /// Internal structural invariant violation.
    Internal { reason: String },
}

impl fmt::Display for PortfolioError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput { detail } => write!(f, "invalid portfolio input: {detail}"),
            Self::DuplicateInstrument { instrument } => {
                write!(f, "duplicate instrument in portfolio input: {}", instrument.as_u64())
            }
            Self::ScheduleMismatch { detail } => write!(f, "portfolio schedule mismatch: {detail}"),
            Self::PriceUnavailable { reason } => write!(f, "price unavailable: {reason}"),
            Self::BudgetMismatch { detail } => write!(f, "portfolio budget mismatch: {detail}"),
            Self::ResourceLimit { detail } => write!(f, "portfolio resource limit exceeded: {detail}"),
            Self::Internal { reason } => write!(f, "internal portfolio error: {reason}"),
        }
    }
}

impl std::error::Error for PortfolioError {}
```

### 1.2 Variant Caller Audit & `T4PortfolioError` Bridge Mapping

| Variant | Core Producers | External Production / Contract Callers | `From<PortfolioError> for T4PortfolioError` (`legacy::t4`) |
|---|---|---|---|
| `InvalidInput { detail }` | `target::RebalancePlan::new`, `rounding::floor_integer_lots`, `valuation::{mark_to_market_into, strict_marked_nav}`, `deadzone::apply_weight_deadzone_into`, `blend::{project_long_only_weights, blend_sleeves}`, `planning::{plan_order_intent, plan_portfolio_rebalance, plan_integer_parent_intents, weights_to_target_positions, plan_rebalance_from_snapshot}` | `crates/alfars-lab/src/account_backtest.rs:514-519`, `crates/alfars-py/src/portfolio.rs` (mapped to `PyValueError`) | `T4PortfolioError::InvalidRequest { detail }` |
| `DuplicateInstrument { instrument }` | `blend::blend_sleeves` (duplicate instrument in sleeve slice), `planning::plan_rebalance_from_snapshot` (duplicate instrument in `targets`) | `crates/alfars-portfolio/src/planning.rs`, `crates/alfars-py/src/portfolio.rs` (`PyValueError`) | `T4PortfolioError::MergeConflict { instrument }` |
| `ScheduleMismatch { detail }` | `blend::blend_sleeves` (mismatched first rebalance instant, non-increasing timestamps, no active book at target instant) | `crates/alfars-portfolio/src/legacy/t4/target.rs`, `crates/alfars-py/src/portfolio.rs` (`PyValueError`) | `T4PortfolioError::SourceMismatch { detail }` |
| `PriceUnavailable { reason }` | `valuation::strict_marked_nav`, `planning::{weights_to_target_positions, plan_integer_parent_intents, plan_rebalance_from_snapshot}` | `crates/alfars-executor/src/portfolio_t4.rs`, `crates/alfars-lab/src/{lib.rs:2995, scheduler.rs:4712}`, `crates/alfars-py/src/portfolio.rs` (`PyValueError`) | `T4PortfolioError::PriceUnavailable { reason }` |
| `BudgetMismatch { detail }` | `planning::plan_rebalance_from_snapshot` (buy notional exceeds `cash_available + sell_proceeds + 1e-8`) | `crates/alfars-executor/tests/wave5_contracts.rs:321` | `T4PortfolioError::BudgetMismatch { detail }` |
| `ResourceLimit { detail }` | `blend::{project_long_only_weights, blend_sleeves}` (`try_reserve_exact` failure or `max_*` cap exceeded), `planning::plan_integer_parent_intents` (`u64` sizing overflow) | `crates/alfars-lab/src/account_backtest.rs:515-516` (`LabError::ResourceLimit`), `crates/alfars-py/src/portfolio.rs` (`PyMemoryError`) | `T4PortfolioError::ResourceLimit { detail }` |
| `Internal { reason }` | `blend::blend_sleeves` (binary search miss on constructed union axis), `planning::plan_rebalance_from_snapshot` | `crates/alfars-py/src/portfolio.rs` (`PyRuntimeError`) | `T4PortfolioError::Internal { reason }` |

### 1.3 Guarantees

- **Zero Legacy Leakage**: `error.rs` MUST NOT import `alfars_contracts::legacy::*` or `crate::legacy::*`.
- **Clean Human-Readable `Display`**: Every variant formats an explicit prose message rather than delegating to `{self:?}`.
- **Exact Python Exception Mapping** (`crates/alfars-py/src/conversions.rs`):
  - `InvalidInput | DuplicateInstrument | ScheduleMismatch | PriceUnavailable | BudgetMismatch` → `PyValueError`
  - `ResourceLimit` → `PyMemoryError`
  - `Internal` → `PyRuntimeError`

---

## 2. `semantics` — Position & Price-Timing Semantics Leaf

`semantics` (`crates/alfars-portfolio/src/semantics.rs`) is a pure leaf (`0` internal dependencies, `0` workspace crate dependencies) declaring how target quantities and valuation marks are interpreted across downstream execution engines. Dead `PositionSemantics::new` (`0` external callers) and broken `normalize_positions` (`0` external callers; indexed price row `0` and ignored `price_timing`) are deleted directly in Stage 1.

### 2.1 Public Types

```rust
/// Unit interpretation carried by a [`crate::target::TargetPosition`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SemanticsKind {
    Weight,
    Amount,
    Shares,
}

/// Reference price timing convention associated with a target position.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PriceTiming {
    PrevClose,
    Latest,
    FillPrice,
}

/// Explicit semantic annotation attached to every [`crate::target::TargetPosition`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PositionSemantics {
    pub kind: SemanticsKind,
    pub price_timing: PriceTiming,
}
```

### 2.2 Concrete Production Callers

| Symbol | Concrete Production / Contract Callers |
|---|---|
| `SemanticsKind` | `crates/alfars-lab/src/paper.rs:17,144`, `crates/alfars-lab/src/scheduler.rs:4728`, `crates/alfars-executor/tests/wave5_contracts.rs:35,262,313`, `crates/alfars-executor/src/{lib.rs:387,606, matching.rs:1408}`, `planning::weights_to_target_positions` |
| `PriceTiming` | `crates/alfars-lab/src/paper.rs:17,145`, `crates/alfars-lab/src/scheduler.rs:4729`, `crates/alfars-executor/tests/wave5_contracts.rs:35,263,314`, `crates/alfars-executor/src/{lib.rs:388,607, matching.rs:1409}` |
| `PositionSemantics` | `target::TargetPosition.semantics`, `crates/alfars-lab/src/paper.rs:17,143`, `crates/alfars-lab/src/scheduler.rs:56,4727`, `crates/alfars-executor/tests/wave5_contracts.rs:35,261,312`, `planning::weights_to_target_positions` |

> **Compatibility Note**: Adding `Copy` and `Eq` to `PositionSemantics` is strictly backwards-compatible with existing `.clone()` callers (e.g., `wave5_contracts.rs:267-269`) while eliminating unnecessary clones and satisfying `clippy::derive_partial_eq_without_eq`.

---

## 3. `target` — Target Positions & Rebalance Plan Carriers

`target` (`crates/alfars-portfolio/src/target.rs`) absorbs the active data carriers from baseline `plan.rs` (`ExecutionStep`, `SettlementTiming`, `CashEvent`, `RebalancePlan`, and `OrderSide` re-export) alongside `TargetPosition`, while deleting dead `plan::chain_cash` and moving cash-checked plan assembly (`pub(crate) fn build_rebalance_plan`) into `planning.rs`.

### 3.1 Public Types & Constructors

```rust
pub use alfars_contracts::trading::exec::OrderSide;

use crate::error::PortfolioError;
use crate::semantics::PositionSemantics;
use alfars_core::ids::InstrumentId;
use alfars_core::time::Timestamp;

/// Target position with encapsulated identity/quantity accessors.
#[derive(Debug, Clone, PartialEq)]
pub struct TargetPosition {
    instrument: InstrumentId,
    quantity: f64,
    pub semantics: PositionSemantics,
    pub at: Timestamp,
    pub value: f64,
}

impl TargetPosition {
    #[must_use]
    pub const fn new(
        instrument: InstrumentId,
        quantity: f64,
        semantics: PositionSemantics,
        at: Timestamp,
        value: f64,
    ) -> Self;

    #[must_use]
    pub const fn instrument(&self) -> &InstrumentId;

    #[must_use]
    pub const fn quantity(&self) -> f64;
}

/// Ordered single-instrument parent execution step within a [`RebalancePlan`].
#[derive(Debug, Clone, PartialEq)]
pub struct ExecutionStep {
    pub instrument: InstrumentId,
    pub side: OrderSide,
    pub quantity: f64,
}

/// Settlement availability timing for a [`CashEvent`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SettlementTiming {
    T0,
    T1,
}

/// Cash-flow event attached to a [`RebalancePlan`].
#[derive(Debug, Clone, PartialEq)]
pub struct CashEvent {
    pub at: Timestamp,
    pub amount: f64,
    pub available_at: SettlementTiming,
}

/// Validated rebalance plan bundling target positions, execution sequence, and cash chain.
#[derive(Debug, Clone, PartialEq)]
pub struct RebalancePlan {
    targets: Vec<TargetPosition>,
    pub sequence: Vec<ExecutionStep>,
    pub cash_chain: Vec<CashEvent>,
}

impl RebalancePlan {
    /// Wrap non-empty target positions into a rebalance plan with empty `sequence` and `cash_chain`.
    ///
    /// Rejects empty `targets` with `PortfolioError::InvalidInput`.
    pub fn new(targets: Vec<TargetPosition>) -> Result<Self, PortfolioError>;

    /// Crate-internal constructor used by `planning::plan_rebalance_from_snapshot`
    /// to assemble a cash-checked plan with populated `sequence` and `cash_chain`.
    pub(crate) fn from_parts(
        targets: Vec<TargetPosition>,
        sequence: Vec<ExecutionStep>,
        cash_chain: Vec<CashEvent>,
    ) -> Self;

    #[must_use]
    pub fn targets(&self) -> &[TargetPosition];
}
```

### 3.2 Behavioral Invariants & Caller Audit

- **Accessor-Only `TargetPosition::{instrument, quantity}`**: `instrument` and `quantity` remain private fields accessible strictly via `instrument()` and `quantity()`, preserving encapsulation while exposing `semantics`, `at`, and `value` directly to callers.
- **Non-Empty `RebalancePlan::new`**: Rejects `targets.is_empty()` with `PortfolioError::InvalidInput { detail: "rebalance plan requires at least one target".into() }`.
- **Disposition of Baseline `plan.rs` Functions**:
  - `chain_cash`: **0 external callers** → **deleted directly in Stage 1**.
  - `plan_rebalance`: **0 external callers** (invoked solely by `delta.rs:188`) → demoted to `pub(crate) fn build_rebalance_plan` inside `planning.rs` (zero crate-root re-export).

| Symbol | Concrete Production / Contract Callers |
|---|---|
| `OrderSide` (re-export) | `crates/alfars-py/src/portfolio.rs:537-541`, `legacy::t4::records::{PortfolioOrderRecord, PortfolioFillRecord}`, `crates/alfars-executor/tests/wave5_contracts.rs:299-303`, `planning` |
| `TargetPosition` (`new`, `instrument`, `quantity`) | `crates/alfars-executor/src/{lib.rs:106,184,228, matching.rs:18,470,556, research.rs:18,1188}`, `crates/alfars-executor/tests/wave5_contracts.rs:35,267-271,309`, `crates/alfars-lab/src/{paper.rs:17,135,140, scheduler.rs:57,4724}`, `planning` |
| `RebalancePlan` (`new`, `targets`) | `crates/alfars-executor/src/research.rs:18,1188-1197`, `crates/alfars-executor/tests/wave5_contracts.rs:275,298-306`, `crates/alfars-lab/src/scheduler.rs:57,4735`, `planning::plan_rebalance_from_snapshot` |
| `ExecutionStep` | Public field `RebalancePlan.sequence`; read by `crates/alfars-executor/tests/wave5_contracts.rs:298-304`; constructed by `planning` |
| `CashEvent` | Public field `RebalancePlan.cash_chain`; read by `crates/alfars-executor/tests/wave5_contracts.rs:306`; constructed by `planning` |
| `SettlementTiming` | Public field `CashEvent.available_at`; required `pub` by `unreachable_pub` |

---

## 4. `blend` — Market-Agnostic Multi-Sleeve Blending & Long-Only Weight Projection

`blend` (`crates/alfars-portfolio/src/blend.rs`) depends strictly on `error` and L0a `alfars_core::{ids::InstrumentId, time::{DateRange, MarketTz, Timestamp}}`. It replaces the numerical blending and weight-projection math previously embedded inside CN-coupled `t4_target.rs`, serving `alfars-lab/src/account_backtest.rs:514`, `alfars-lab/src/portfolio_run.rs:1936`, `legacy::t4::target::{build_portfolio_target, project_long_only_weights}`, and Stage 3 Python `alfars.blend_sleeves`.

### 4.1 Public Constants, Types & Functions

```rust
use alfars_core::ids::InstrumentId;
use alfars_core::time::{DateRange, MarketTz, Timestamp};

use crate::error::PortfolioError;

/// Fixed numerical-zero bridge tolerance (`1e-12`) for long-only simplex weight validation.
pub const LONG_ONLY_ZERO_TOL: f64 = 1e-12;

/// Sleeve capital allocation policy for multi-sleeve blending.
#[derive(Debug, Clone, PartialEq)]
pub enum SleeveAllocation {
    /// Equal weight across `S` sleeves: `1.0 / S` for the first `S - 1` sleeves,
    /// and exact fixed-order remainder `1.0 - sum(first S - 1)` for the last sleeve.
    Equal,
    /// Explicit strictly positive finite sleeve weights whose fixed-order sum is
    /// within `LONG_ONLY_ZERO_TOL` (`1e-12`) of `1.0`.
    Fixed(Vec<f64>),
}

/// Borrowed single-date, single-sleeve book slice for temporal multi-sleeve blending.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SleeveBookSlice<'a> {
    pub rebalance_at: Timestamp,
    /// Strictly ascending instrument IDs (`instruments[k] < instruments[k + 1]`).
    pub instruments: &'a [InstrumentId],
    /// Long-only weights aligned 1-to-1 with `instruments`.
    pub weights: &'a [f64],
}

/// Market-agnostic configuration for [`blend_sleeves`].
#[derive(Debug, Clone, PartialEq)]
pub struct SleeveBlendConfig {
    /// Sleeve weighting rule (`Equal` or `Fixed`).
    pub allocation: SleeveAllocation,
    /// Explicit market timezone used to map `rebalance_at` instants to civil dates
    /// when filtering against `window` (never hardcoded).
    pub market_tz: MarketTz,
    /// Optional inclusive civil-date filter `[start, end]` evaluated in `market_tz`.
    /// When `None`, every union rebalance instant across all sleeves is emitted.
    pub window: Option<DateRange>,
    /// Optional upper cap on emitted rebalance dates (`ResourceLimit` if exceeded).
    pub max_rebalance_dates: Option<usize>,
    /// Optional upper cap on union instrument count (`ResourceLimit` if exceeded).
    pub max_assets: Option<usize>,
    /// Optional upper cap on `dates.len() * instruments.len()` (`ResourceLimit` if exceeded).
    pub max_target_cells: Option<usize>,
}

/// Blended multi-sleeve target weight matrix on the sorted union instrument axis.
#[derive(Debug, Clone, PartialEq)]
pub struct BlendedPortfolioTarget {
    /// Strictly ascending emitted rebalance instants.
    pub dates: Vec<Timestamp>,
    /// Strictly ascending union instrument axis across all input sleeves.
    pub instruments: Vec<InstrumentId>,
    /// Row-major `(dates.len(), instruments.len())` blended long-only weight matrix.
    pub weights: Vec<f64>,
    /// Resolved per-sleeve allocation weights (length `n_sleeves`).
    pub allocation_weights: Vec<f64>,
    /// Row-major `(dates.len(), n_sleeves)` index of the active book slice in each
    /// sleeve at each emitted instant (carry-forward step hold).
    pub active_book_indices: Vec<usize>,
}

/// Validate and project a long-only weight slice through the fixed `1e-12` numerical-zero bridge.
///
/// Replaces `t4_target::project_long_only_weights` for `alfars-lab/src/account_backtest.rs:514`,
/// `alfars-lab/src/portfolio_run.rs:1936`, and `legacy::t4::target`.
pub fn project_long_only_weights(original: &[f64]) -> Result<Vec<f64>, PortfolioError>;

/// Align multiple chronological sleeves onto the union instrument axis and blend their
/// carry-forward active books using `config`.
///
/// Called directly by `legacy::t4::target::build_portfolio_target` and Stage 3 Python
/// `alfars.blend_sleeves`.
pub fn blend_sleeves(
    sleeves: &[&[SleeveBookSlice<'_>]],
    config: &SleeveBlendConfig,
) -> Result<BlendedPortfolioTarget, PortfolioError>;
```

### 4.2 Preconditions, Postconditions & Truth Table

#### `project_long_only_weights(original: &[f64])`

| Input Condition | Guaranteed Result |
|---|---|
| `original.is_empty()` | `Err(PortfolioError::InvalidInput)` (sum `0.0` violates `|sum - 1.0| <= 1e-12`) |
| Any entry `!w.is_finite()` (`NaN`, `±inf`) | `Err(PortfolioError::InvalidInput)` |
| Any entry `w < -LONG_ONLY_ZERO_TOL` (`< -1e-12`) | `Err(PortfolioError::InvalidInput)` |
| Entry in `[-LONG_ONLY_ZERO_TOL, 0.0]` (including `-0.0`) | Clamped to exact `+0.0` (canonical positive zero); `-w` accumulated into `projected_negative_mass` |
| Aggregate `projected_negative_mass > LONG_ONLY_ZERO_TOL` (or non-finite) | `Err(PortfolioError::InvalidInput)` |
| Fixed-order sum `fold(0.0, \|s, w\| s + w)` satisfies `\|sum - 1.0\| > LONG_ONLY_ZERO_TOL` | `Err(PortfolioError::InvalidInput)` |
| Reservation `try_reserve_exact(original.len())` fails | `Err(PortfolioError::ResourceLimit)` |
| Otherwise | `Ok(effective)` with `effective.len() == original.len()`, every `w >= 0.0` (`!w.is_sign_negative()`), and `|sum(effective) - 1.0| <= 1e-12` |

#### `blend_sleeves(sleeves, config)`

1. **Sleeve Roster & Allocation Validation**:
   - `sleeves.is_empty()` → `Err(PortfolioError::InvalidInput)`.
   - `SleeveAllocation::Equal` resolves `S` weights as `[1.0 / S; S - 1]` followed by `1.0 - sum(first S - 1)` (preserving exact fixed-order summation to `1.0`, matching `PortfolioAllocationDecl::Equal::resolved`).
   - `SleeveAllocation::Fixed(w)` rejects `w.len() != sleeves.len()`, any `!x.is_finite() || x <= 0.0`, or `|fixed_order_sum(w) - 1.0| > LONG_ONLY_ZERO_TOL` with `PortfolioError::InvalidInput`.
   - `config.market_tz.offset_seconds()` is validated via L0a `MarketTz`; an invalid `FixedOffsetMinutes` returns `Err(PortfolioError::InvalidInput)`.
2. **Per-Sleeve Temporal & Axis Validation**:
   - Any empty sleeve `books.is_empty()` → `Err(PortfolioError::ScheduleMismatch)`.
   - Timestamps within each sleeve MUST be strictly increasing (`books[k].rebalance_at < books[k + 1].rebalance_at`); otherwise `Err(PortfolioError::ScheduleMismatch)`.
   - All sleeves MUST share the same initial rebalance instant (`books[0].rebalance_at`); otherwise `Err(PortfolioError::ScheduleMismatch)`.
   - Each book slice MUST satisfy `!instruments.is_empty()`, `instruments.len() == weights.len()`, and strictly increasing `instruments` (`pair[0] < pair[1]`). Duplicate instruments return `Err(PortfolioError::DuplicateInstrument)` (if equal adjacent IDs) or `Err(PortfolioError::InvalidInput)` (if empty, mismatched length, or unsorted).
   - Each book slice's weights are validated and projected through `project_long_only_weights(book.weights)?` (zero silent negative dust).
3. **Output Date Schedule & Window Filtering (`MarketTz`-Aware)**:
   - Collect the sorted unique union of `book.rebalance_at` across all sleeves.
   - If `config.window` is `Some(range)`: project each `rebalance_at` to a civil `Date` using `rebalance_at.date_in(config.market_tz)` and retain instants with `range.start() <= date && date <= range.end()`.
   - Note: `union_instruments` is collected across all input sleeve books (including carry-forward pre-window books that may remain active on the first in-window date, preserving bit-exact parity with `t4_target.rs:215`).
   - Empty `dates` or empty `instruments` → `Err(PortfolioError::InvalidInput)`.
4. **Explicit Resource Caps**:
   - If `config.max_rebalance_dates.is_some_and(|cap| dates.len() > cap)` → `Err(PortfolioError::ResourceLimit)`.
   - If `config.max_assets.is_some_and(|cap| instruments.len() > cap)` → `Err(PortfolioError::ResourceLimit)`.
   - `cell_count = dates.len().checked_mul(instruments.len())`; overflow or exceeding `config.max_target_cells` → `Err(PortfolioError::ResourceLimit)`.
   - `weights` and `active_book_indices` reserve capacity via `try_reserve_exact` (`ResourceLimit` on OOM).
5. **Step-Hold Carry-Forward Blending & Conservation Check**:
   - Maintain a monotonic cursor `cursors[s]` per sleeve `s` (`0..sleeves.len()`).
   - For each emitted instant `at` (`date_ordinal = 0..dates.len()`):
     - Advance `cursors[s]` while `cursors[s] + 1 < sleeves[s].len()` and `sleeves[s][cursors[s] + 1].rebalance_at <= at`.
     - If `sleeves[s][cursors[s]].rebalance_at > at` → `Err(PortfolioError::ScheduleMismatch)` (no active book in sleeve `s` at `at`).
     - Record `active_book_indices[date_ordinal * n_sleeves + s] = cursors[s]`.
     - Accumulate `row[target_index] += allocation_weights[s] * projected_weight` in deterministic sleeve order `s = 0..n_sleeves` and ascending instrument order.
   - Verify post-blend row invariants: every entry is finite and `>= 0.0`, and `|fixed_order_sum(row) - 1.0| <= LONG_ONLY_ZERO_TOL` (else `Err(PortfolioError::InvalidInput)`).
   - **PIT Causality Guarantee**: At any emitted instant `at`, sleeve `s` selects strictly `max { k : books[k].rebalance_at <= at }` — future books (`rebalance_at > at`) are never read.

### 4.3 Concrete Production Callers (`blend`)

| Symbol | Concrete Production Callers |
|---|---|
| `LONG_ONLY_ZERO_TOL` | `blend::{project_long_only_weights, blend_sleeves}`, `crates/alfars-portfolio/tests/public_api_contract.rs` |
| `project_long_only_weights` | `crates/alfars-lab/src/account_backtest.rs:514`, `crates/alfars-portfolio/src/legacy/t4/target.rs` (delegated from `portfolio_run.rs:1936` & `build_portfolio_target`), `blend::blend_sleeves` |
| `SleeveAllocation`, `SleeveBookSlice`, `SleeveBlendConfig`, `BlendedPortfolioTarget`, `blend_sleeves` | `crates/alfars-portfolio/src/legacy/t4/target.rs::build_portfolio_target` (called by `crates/alfars-lab/src/portfolio_run.rs:2004`), Stage 3 `crates/alfars-py/src/portfolio.rs::blend_sleeves` |

---

## 5. Stage 3 Stateless Python Entrypoint: `alfars.blend_sleeves`

Exposed in Stage 3 with mandatory three-place synchronization across `crates/alfars-py/src/lib.rs`, `py-alfars/alfars/__init__.py`, and `py-alfars/alfars/__init__.pyi`:

```python
def blend_sleeves(
    sleeves: Sequence[
        Sequence[tuple[date | datetime | int | str, Sequence[int], Sequence[float]]]
    ],
    *,
    allocation: Literal["equal"] | Sequence[float] = "equal",
    market_tz: str = "UTC",
    window: tuple[date | datetime | int | str, date | datetime | int | str] | None = None,
    max_rebalance_dates: int | None = None,
    max_assets: int | None = None,
    max_target_cells: int | None = None,
) -> dict[str, object]: ...
```

### 5.1 Input & Output Semantics

- **`sleeves`**: Non-empty sequence of sleeves, where each sleeve is a non-empty chronological sequence of `(rebalance_at, instruments, weights)` tuples:
  - `rebalance_at` is parsed via `ts_from_py` (accepting UTC `datetime`, `date`, `YYYYMMDD` `int`, epoch-micros `int`, or `"YYYY-MM-DD"`/`"YYYYMMDD"` `str`).
  - `instruments` is a 1D sequence/NumPy array of non-negative integer `u64` IDs (`InstrumentId::new`).
  - `weights` is a 1D float64 sequence/NumPy array.
- **`allocation`**: `"equal"` (`SleeveAllocation::Equal`) or a sequence of positive finite floats summing to `1.0` (`SleeveAllocation::Fixed`).
- **`market_tz`**: Parsed via the shared `parse_market_tz` helper (`"UTC"` / `"utc"` / `"Z"`, `"Asia/Shanghai"` / `"asia_shanghai"`, or fixed offset `"±HH:MM"` matching `DailyStyleDeclaration`).
- **`window`**: Optional 2-tuple `(start, end)` parsed via `date_from_py` into `DateRange` (rejects `start > end` with `ValueError`).
- **Return Dictionary**:
  - `"dates"`: `list[datetime]` (UTC-aware timestamps matching `BlendedPortfolioTarget.dates`)
  - `"instruments"`: `NDArray[np.uint64]` of shape `(N,)`
  - `"weights"`: C-contiguous `NDArray[np.float64]` of shape `(T, N)`
  - `"allocation_weights"`: `NDArray[np.float64]` of shape `(S,)`
  - `"active_book_indices"`: C-contiguous `NDArray[np.int64]` of shape `(T, S)`
- **Error Mapping**: Core `PortfolioError` maps deterministically (`InvalidInput | DuplicateInstrument | ScheduleMismatch | PriceUnavailable | BudgetMismatch` → `ValueError`; `ResourceLimit` → `MemoryError`; `Internal` → `RuntimeError`).

---

## 6. Future Extensions (Do Not Implement Yet)

- **Long-Short Multi-Sleeve Blending**: Extending `blend_sleeves` to signed gross/net leverage budgets (allowing negative sleeve asset weights and cash buffers) is deferred until a multi-sleeve long-short production workflow consumes it; all current callers (`account_backtest.rs`, `portfolio_run.rs`, T4) require strict long-only fully-invested sleeves.
- **Time-Varying Dynamic Sleeve Allocations**: Allowing sleeve allocation weights to vary by rebalance date (`allocation_matrix: (T, S)`) is deferred until dynamic capital-budget allocation has a concrete L3 consumer.
