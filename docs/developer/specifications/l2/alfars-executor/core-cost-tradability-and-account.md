# `alfars-executor::{error, tradability, cost, account, t1, gpu_t1}` Specification

> Layer: **L2 Pure-Compute Execution Simulation, Settlement & Matching Plane (`alfars-executor` Core Foundation, Cost, Tradability, Account & T+1 Kernels)** · Architecture: [alfars-executor.md](../../../architecture/modules/l2/alfars-executor.md) · Governing ADR: [ADR-015](../../../decisions/ADR-015-l2-pure-compute-execution-simulation-plane-decomposition.md)

This specification defines the public and crate-internal contracts for the six foundational core modules of `alfars-executor`: the native zero-dependency error leaf (`error`), unified tradability and limit-lock rule evaluation (`tradability`), execution cost, slippage, and point-in-time (PIT) statutory fee schedules (`cost`), core account state and three-tier snapshot projection (`account`), the date-serial T+1 matrix NAV kernel (`t1`), and the optional CUDA T+1 screening backend (`gpu_t1`).

## Compliance Baseline

- **Strict Acyclic Foundation DAG (`0` Cycles)**: `error` and `tradability` are pure leaves (`0` internal dependencies); `cost` and `account` depend strictly on `error`; `t1` and optional `#[cfg(feature = "gpu")] gpu_t1` depend strictly on `{error, cost}`. Peer orthogonality holds strictly: `cost ⊥ tradability ⊥ account`, `t1 ⊥ gpu_t1 ⊥ account`, and `0` `core → legacy` back-edges exist anywhere in the crate.
- **Zero L1 / Zero `alfars-expr` / Zero Disk I/O in Core**: None of these six modules may import `alfars-data`, `alfars-expr`, `alfars_contracts::legacy`, `parquet`, `sha2`, `arrow`, or `std::fs`. Upstream dependencies for core modules are strictly L0a `alfars-core`, clean L0b `alfars-contracts`, `chrono`, `serde`, and optional `cudarc` isolated exclusively behind `#[cfg(feature = "gpu")]` in `gpu_t1.rs`.
- **Caller-First Public Surface**: Every `pub` struct, enum, type alias, constant, function, and method below cites concrete production callers (`crate/file:line`) targeted in ADR-015 Stages 1a–3. All zero-caller dead modules (`algo`, `lob`, `reconcile`, `facts`, `broker`, `order`) and dead items (`CostKind`, `CostLineItem`, `CostModel`, `BuiltinCostModel`, `CostEstimate`, `AvailableView`, `SubscriptionEligibility`, `gpu_t1_original`, `GpuT1::synchronize`, `t1_nav_flat_bench`) were deleted directly in ADR-015 Stage 1a (and all remaining temporary `legacy/*` submodules were permanently retired in ADR-022 / ADR-024 Stage 2).
- **Safety, Lint Ratchet & Rust 2024 Layout**: `#![deny(unsafe_code)]` at `crates/alfars-executor/src/lib.rs`, with `unsafe` confined solely to the `2` CUDA kernel launch blocks inside `gpu_t1.rs` carrying explicit `#[allow(unsafe_code, reason = "...")]` and `// SAFETY:` proofs (matching `tools/policy.toml [unsafe_audit.allowed_files]`). Locked as the **10th / 21** crate in `tools/policy.toml [strict_lint_ratchet]` (7/7 lints), zero production `.unwrap()` / `.expect()` / `unreachable!` / bare `#[allow]` / `unreachable_pub`, and `0` `mod.rs` / `0` `pub use *` / `0` `#[path]`.

---

## 1. `error` — Native Zero-Internal-Dependency Error Leaf

`error` (`crates/alfars-executor/src/error.rs`) drains `ExecError` physically out of L0 `alfars_contracts::legacy::exec_decls` (`crates/alfars-contracts/src/legacy/exec_decls.rs:6–42`) into its authoritative L2 execution owner. It depends strictly on `std::fmt` and `std::error::Error` (`0` internal dependencies, `0` workspace dependencies).

> **L0 Decoupling Note**: To keep L0 `alfars-contracts` strictly acyclic after `ExecError` exits `alfars_contracts::legacy::exec_decls`, `OrderExecutionModel::validate(&self)` in `crates/alfars-contracts/src/legacy/exec_decls.rs:235` changes its return type from `Result<(), ExecError>` to `Result<(), String>`. Existing callers map the message cleanly (`PortfolioError::InvalidRequest` in `portfolio_t4_dto.rs:460`, `PyValueError` in `alfars-py/src/portfolio.rs:403`, and `ExecError::Internal` in `legacy::serial_matrix`).

### 1.1 `ExecError`

```rust
use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExecError {
    /// Target weight, quantity, or plan structure violates execution invariants.
    InvalidTarget,
    /// Referenced order identifier is not present in the active order set.
    UnknownOrder,
    /// Referenced account identifier is not registered.
    UnknownAccount,
    /// Execution timestamp violates research cutoff or visibility boundary.
    CutoffViolation,
    /// Conflicting replay detected under an existing idempotency key.
    IdempotencyConflict,
    /// Simulated or external venue rejection.
    Venue,
    /// Available cash plus settlement proceeds cannot fund a buy fill.
    InsufficientFunds,
    /// Available position quantity cannot cover a sell fill.
    InsufficientPosition,
    /// Allocation cap, cell budget, or numeric sizing limit exceeded.
    ResourceLimit(String),
    /// Unsupported wire, schema, or serialization format encountered.
    UnsupportedFormat(String),
    /// Provenance, owner identity, or continuation axis mismatch.
    OwnerMismatch(String),
    /// Negative, non-finite, or otherwise invalid cost/fee parameter.
    InvalidCost(String),
    /// General validation or internal execution invariant failure.
    Internal(String),
}

impl fmt::Display for ExecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidTarget => write!(f, "invalid target"),
            Self::UnknownOrder => write!(f, "unknown order"),
            Self::UnknownAccount => write!(f, "unknown account"),
            Self::CutoffViolation => write!(f, "cutoff violation"),
            Self::IdempotencyConflict => write!(f, "idempotency conflict"),
            Self::Venue => write!(f, "venue error"),
            Self::InsufficientFunds => write!(f, "insufficient funds"),
            Self::InsufficientPosition => write!(f, "insufficient position"),
            Self::ResourceLimit(msg) => write!(f, "executor resource limit: {msg}"),
            Self::UnsupportedFormat(msg) => write!(f, "unsupported executor format: {msg}"),
            Self::OwnerMismatch(msg) => write!(f, "executor owner mismatch: {msg}"),
            Self::InvalidCost(msg) => write!(f, "invalid execution cost: {msg}"),
            Self::Internal(msg) => write!(f, "internal executor error: {msg}"),
        }
    }
}

impl std::error::Error for ExecError {}
```

### 1.2 Variant Caller Audit & Python Exception Mapping

| Variant | Core / Legacy Producers | External Production / Contract Callers | Python Mapping (`alfars-py`) |
|---|---|---|---|
| `InvalidTarget` | `legacy::research`, `nav_account` | `crates/alfars-lab/src/scheduler.rs:6299` | `PyValueError` |
| `UnknownOrder` | `legacy::matching` | `crates/alfars-lab/src/scheduler.rs:6299` | `PyValueError` |
| `UnknownAccount` | `legacy::matching` | `crates/alfars-lab/src/scheduler.rs:6299` | `PyValueError` |
| `CutoffViolation` | `intraday::execute_intraday_rebalance_step_with_options`, `legacy::matching::ExecSession::execute`, `legacy::serial_matrix::validate_corporate_action_visibility` | `crates/alfars-executor/tests/wave5_contracts.rs:108`, `crates/alfars-lab/src/pipeline_runner.rs` (mapped to `LabError::Lookahead`), `crates/alfars-lab/src/paper.rs:264` | `LookaheadError` |
| `IdempotencyConflict` | `legacy::matching` | `crates/alfars-lab/src/scheduler.rs:6299` | `PyValueError` |
| `Venue` | `legacy::matching` | `crates/alfars-lab/src/paper.rs:264` | `PyRuntimeError` |
| `InsufficientFunds` | `account::Account::apply` | `crates/alfars-executor/src/account.rs:108`, `legacy::matching::execute_targets_against_bars` | `PyValueError` |
| `InsufficientPosition` | `account::Account::apply` | `crates/alfars-executor/src/account.rs:132`, `legacy::matching::execute_targets_against_bars` | `PyValueError` |
| `ResourceLimit(String)` | `legacy::account_matrix`, `legacy::serial_matrix` (`controlled_session`, `share_exchange`) | `crates/alfars-lab/src/scheduler.rs:6301` (`LabError::ResourceLimit`), `crates/alfars-lab/src/strat_lgbm_backtest.rs:1445` | `PyMemoryError` |
| `UnsupportedFormat(String)` | `legacy::account_matrix` | `crates/alfars-lab/src/account_backtest.rs` | `PyValueError` |
| `OwnerMismatch(String)` | `legacy::serial_matrix::controlled_session` | `crates/alfars-lab/src/controlled_opt.rs`, `crates/alfars-lab/src/strat_opt_allocation_real.rs` | `PyValueError` |
| `InvalidCost(String)` | `cost::T1CostDecl::validate`, `cost::FeeSchedule::parse`, `legacy::serial_matrix::controlled_session` | `crates/alfars-lab/src/controlled_opt.rs`, `crates/alfars-py` Stage 3 stateless APIs | `PyValueError` |
| `Internal(String)` | `account`, `nav_account`, `intraday`, `t1`, `legacy::*` | `crates/alfars-lab/src/{research_opt.rs:2873, controlled_opt_full_period.rs:1122, scheduler.rs:6299}` | `PyValueError` (for input/shape validation) / `PyRuntimeError` |

### 1.3 Guarantees

- **Zero Legacy Leakage**: `error.rs` MUST NOT import `alfars_contracts::legacy::*` or `crate::legacy::*`.
- **Display Stability**: Every variant preserves its exact human-readable `Display` prefix so downstream error enrichment helpers (such as `alfars-lab/src/t2_weights.rs:226` `enrich_executor_coords`) match `(t=..., i=...)` coordinates without regression.

---

## 2. `tradability` — Pure-Leaf Unified Tradability & Limit-Lock Rules

`tradability` (`crates/alfars-executor/src/tradability.rs`) is a **zero-internal-dependency pure leaf** unifying discrete instrument tradable states across the workspace and absorbing the CN A-share / convertible-bond limit-lock threshold and panel tradability evaluators out of L3 `alfars-lab/src/{t2_weights.rs, pipeline_runner.rs}`.

### 2.1 Single Canonical `TradableState` (L0b Promotion + Core Re-Export)

Pre-ADR-015, identical 6-variant `TradableState` enums were duplicated in `crates/alfars-data/src/legacy/execution/account_market.rs:122` and `crates/alfars-executor/src/serial_matrix.rs:139`. Because L1 `alfars-data` cannot depend upward on L2 `alfars-executor`, ADR-015 promotes the pure data enum to clean L0b `alfars_contracts::trading::exec::TradableState` (zero business algorithms) and re-exports it from both `alfars_executor::tradability` (canonical L2 surface) and `alfars_data::legacy::execution::account_market` (deleting both duplicate definitions):

```rust
// Defined once in `crates/alfars-contracts/src/trading/exec.rs`:
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[repr(u8)]
pub enum TradableState {
    Normal = 0,
    Suspended = 1,
    LimitUp = 2,
    LimitDown = 3,
    OutsideParticipation = 4,
    Delisted = 5,
}

// Re-exported by `crates/alfars-executor/src/tradability.rs` and crate root `lib.rs`:
pub use alfars_contracts::trading::exec::TradableState;
```

**Wire & Discriminant Invariants**:
- Exact serde variant names (`"Normal"`, `"Suspended"`, `"LimitUp"`, `"LimitDown"`, `"OutsideParticipation"`, `"Delisted"`) preserve bit-exact JSON/wire compatibility with `AccountMarketSnapshot` and `PortfolioMarketBoundaryCell`.
- Explicit `#[repr(u8)]` discriminants (`0..=5`) preserve binary cache compatibility with `CachedMarket.states: Vec<u8>` in `crates/alfars-lab/src/t2_weights.rs:524,1723`.

### 2.2 Public Types & Functions

```rust
/// Limit-lock derivation rule for daily bar/panel tradability evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LimitRule {
    /// Derive the effective rule from the caller's fee/market regime.
    #[default]
    Auto,
    /// Use explicit `up_limit` / `down_limit` columns only (no PIT ratio fallback).
    ColumnsOnly,
    /// CN convertible-bond PIT limit rule (±20% from 2022-08-01; no limit prior).
    CnCbPit,
    /// CN A-share board- and regime-aware PIT limit rule (10% / 20% / 30%).
    CnAsharePit,
    /// Disable all price-limit locks (retain suspension/volume/tradable guards only).
    None,
}

impl LimitRule {
    /// Parse a canonical snake_case string literal.
    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "auto" => Some(Self::Auto),
            "columns_only" => Some(Self::ColumnsOnly),
            "cn_cb_pit" => Some(Self::CnCbPit),
            "cn_ashare_pit" => Some(Self::CnAsharePit),
            "none" => Some(Self::None),
            _ => None,
        }
    }
}

/// Execution price timing convention controlling intraday limit-lock tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PanelExecutionPriceKind {
    Open,
    Close,
    Vwap,
}

/// Borrowed row-major `(n_dates × n_assets)` market columns for pure panel tradability evaluation.
#[derive(Debug, Clone, Copy)]
pub struct PanelTradabilityInput<'a> {
    pub n_dates: usize,
    pub n_assets: usize,
    /// Per-date civil `YYYYMMDD` integers (length `n_dates`).
    pub date_ymds: &'a [i64],
    /// Canonical instrument symbols (length `n_assets`, e.g. `"688001.SH"`).
    pub symbols: &'a [String],
    /// Close prices (optional when caller validates execution price only, e.g. intraday step).
    pub close: Option<&'a [f64]>,
    /// Execution prices used for trading availability (length `n_dates * n_assets`).
    pub exec_price: &'a [f64],
    /// Raw (unadjusted) execution prices compared against raw `up_limit` / `down_limit` / `prev_close`.
    pub raw_exec_price: Option<&'a [f64]>,
    /// Optional bar volume column (`<= 0` or non-finite marks `Suspended`).
    pub volume: Option<&'a [f64]>,
    /// Optional explicit suspension flag (`finite && != 0.0` marks `Suspended`).
    pub is_suspended: Option<&'a [f64]>,
    /// Optional explicit tradable flag (`finite && == 0.0` marks `Suspended`).
    pub tradable_flag: Option<&'a [f64]>,
    /// Optional explicit exchange upper-limit price column.
    pub up_limit: Option<&'a [f64]>,
    /// Optional explicit exchange lower-limit price column.
    pub down_limit: Option<&'a [f64]>,
    /// Optional prior-session raw close column for PIT ratio fallback.
    pub prev_close: Option<&'a [f64]>,
    /// Optional intraday high column (used for `Vwap` limit-down lock check).
    pub high: Option<&'a [f64]>,
    /// Optional intraday low column (used for `Vwap` limit-up lock check).
    pub low: Option<&'a [f64]>,
    pub execution_kind: PanelExecutionPriceKind,
    /// Effective (non-`Auto`) limit rule resolved before panel evaluation.
    pub effective_limit_rule: LimitRule,
    /// When `true` and `execution_kind == Vwap`, missing/non-positive `low`/`high` cells
    /// fall back to `raw_exec_price` (preserving `pipeline_runner.rs:5190–5207` parity);
    /// when `false`, `Vwap` PIT fallback requires finite `low`/`high` (`t2_weights.rs:1790–1809`).
    pub vwap_fallback_to_exec: bool,
}

/// Pure buy-permission predicate for a discrete [`TradableState`].
pub const fn tradable_state_can_buy(state: TradableState) -> bool {
    matches!(state, TradableState::Normal | TradableState::LimitDown)
}

/// Pure sell-permission predicate for a discrete [`TradableState`].
pub const fn tradable_state_can_sell(state: TradableState) -> bool {
    matches!(state, TradableState::Normal | TradableState::LimitUp)
}

/// Decode a compact `u8` discriminant (`0..=5`) into [`TradableState`].
pub const fn decode_tradable_state_u8(code: u8) -> Option<TradableState> {
    match code {
        0 => Some(TradableState::Normal),
        1 => Some(TradableState::Suspended),
        2 => Some(TradableState::LimitUp),
        3 => Some(TradableState::LimitDown),
        4 => Some(TradableState::OutsideParticipation),
        5 => Some(TradableState::Delisted),
        _ => None,
    }
}

/// Resolve `LimitRule::Auto` against a caller-supplied non-`Auto` default rule while
/// keeping `tradability` strictly orthogonal to `cost` (`0` internal dependencies).
///
/// Callers with a [`crate::cost::FeeSchedule`] invoke
/// [`crate::nav_account::resolve_limit_rule_for_schedule`].
pub const fn resolve_effective_limit_rule(rule: LimitRule, auto_default: LimitRule) -> LimitRule {
    match rule {
        LimitRule::Auto => match auto_default {
            LimitRule::Auto => LimitRule::ColumnsOnly,
            other => other,
        },
        other => other,
    }
}

/// Exact PIT CN A-share board price-limit ratio thresholds `(up_ratio, down_ratio)`
/// including the `0.002` rounding tolerance band (module-private helper invoked by
/// `evaluate_panel_tradability`; tightened from `pub` in Stage 2 under Caller-First rules).
fn ashare_board_limit_thresholds(symbol: &str, ymd: i64) -> (f64, f64) {
    let code = symbol.split('.').next().unwrap_or(symbol);
    if code.starts_with("688")
        || code.starts_with("689")
        || ((code.starts_with("300") || code.starts_with("301")) && ymd >= 20_200_824)
    {
        (1.198, 0.802)
    } else if code.starts_with('8') || code.starts_with('4') || code.starts_with("920") {
        (1.298, 0.702)
    } else {
        (1.098, 0.902)
    }
}

/// Exact PIT CN convertible-bond daily price-limit ratio thresholds (`None` prior to
/// `2022-08-01`; `Some((1.198, 0.802))` on and after `2022-08-01`; module-private helper
/// invoked by `evaluate_panel_tradability`).
const fn cn_cb_pit_limit_thresholds(ymd: i64) -> Option<(f64, f64)> {
    if ymd >= 20_220_801 {
        Some((1.198, 0.802))
    } else {
        None
    }
}

/// Derive bar-availability tradable states (`Normal` iff both `close[i]` and `exec_price[i]`
/// are finite strictly positive, else `Suspended`).
pub fn bar_availability_states(close: &[f64], exec_price: &[f64]) -> Vec<TradableState>;

/// Evaluate row-major `(n_dates × n_assets)` panel tradable states without I/O.
///
/// Returns `None` if `n_dates.checked_mul(n_assets)` overflows or any provided slice has an
/// inconsistent length; callers convert `None` into their domain shape-mismatch error.
pub fn evaluate_panel_tradability(input: &PanelTradabilityInput<'_>) -> Option<Vec<TradableState>>;
```

### 2.3 Precedence & Limit-Threshold Truth Tables

#### A. `ashare_board_limit_thresholds` & `cn_cb_pit_limit_thresholds`

| Market / Board | Symbol Prefix (before `.`) | Effective Date (`ymd`) | `(up_th, dn_th)` | Source Rule |
|---|---|---|---|---|
| STAR Market (`SH`) | `688*`, `689*` | All dates | `(1.198, 0.802)` | ±20% (−0.2% rounding tolerance) |
| ChiNext (`SZ`) post-registration | `300*`, `301*` | `ymd >= 20200824` | `(1.198, 0.802)` | ±20% reform effective 2020-08-24 |
| ChiNext (`SZ`) pre-registration | `300*`, `301*` | `ymd < 20200824` | `(1.098, 0.902)` | ±10% pre-reform |
| BSE / NEEQ | `8*`, `4*`, `920*` | All dates | `(1.298, 0.702)` | ±30% |
| Main Board (`SH`/`SZ`) | All other prefixes | All dates | `(1.098, 0.902)` | ±10% |
| CN Convertible Bond (`CnCbPit`) | Any CB symbol | `ymd < 20220801` | `None` | No daily price-limit band |
| CN Convertible Bond (`CnCbPit`) | Any CB symbol | `ymd >= 20220801` | `Some((1.198, 0.802))` | ±20% reform effective 2022-08-01 |

#### B. Cell Evaluation Precedence (`evaluate_panel_tradability`)

Evaluated strictly top-to-bottom per cell `(t, i)` at `idx = t * n_assets + i`:

| Priority | Condition | Output `TradableState` | `(can_buy, can_sell)` |
|---|---|---|---|
| **1** | `exec_price[idx]` not finite `> 0.0`, OR `close` is `Some` and `close[idx]` not finite `> 0.0` | `Suspended` | `(false, false)` |
| **2** | `volume` is `Some` and `!(volume[idx].is_finite() && volume[idx] > 0.0)` | `Suspended` | `(false, false)` |
| **3** | `is_suspended` is `Some` and `is_suspended[idx].is_finite() && is_suspended[idx] != 0.0` | `Suspended` | `(false, false)` |
| **4** | `tradable_flag` is `Some` and `tradable_flag[idx].is_finite() && tradable_flag[idx] == 0.0` | `Suspended` | `(false, false)` |
| **5** | `effective_limit_rule == LimitRule::None` | `Normal` | `(true, true)` |
| **6** | `raw_px = raw_exec_price[idx]` finite `> 0.0` AND `up_limit[idx]` finite `> 0.0` AND `raw_px >= up_limit[idx] - 1e-6` | `LimitUp` | `(false, true)` |
| **7** | `raw_px` finite `> 0.0` AND `down_limit[idx]` finite `> 0.0` AND `raw_px <= down_limit[idx] + 1e-6` | `LimitDown` | `(true, false)` |
| **8** | Explicit limit columns did not fire AND `effective_limit_rule ∈ {CnCbPit, CnAsharePit}` AND `prev_close[idx]` finite `> 0.0` AND threshold `(up_th, dn_th)` exists: `is_up` (`low >= pc * up_th` for `Vwap`, `raw_px >= pc * up_th` for `Open`/`Close`) → `LimitUp`; else `is_dn` (`high <= pc * dn_th` for `Vwap`, `raw_px <= pc * dn_th` for `Open`/`Close`) → `LimitDown` | `LimitUp` / `LimitDown` | `(false, true)` / `(true, false)` |
| **9** | Otherwise | `Normal` | `(true, true)` |

> **Edge Case Note**: When `effective_limit_rule == LimitRule::Auto` is passed directly to `evaluate_panel_tradability`, it behaves as `LimitRule::ColumnsOnly` (never silently assuming CN A-share or CB thresholds).

### 2.4 Caller Audit Table

| Symbol | Concrete Production / Contract Callers |
|---|---|
| `TradableState` | `crates/alfars-executor/src/nav_account.rs:1173`, `crates/alfars-executor/src/legacy/{serial_matrix.rs, account_matrix.rs}`, `crates/alfars-data/src/legacy/execution/account_market.rs:136,183`, `crates/alfars-lab/src/t2_weights.rs:33,1723`, `crates/alfars-py` Stage 3 `simulate_nav_backtest` |
| `tradable_state_can_buy`, `tradable_state_can_sell` | `crates/alfars-executor/src/nav_account.rs:1193–1208`, `crates/alfars-lab/src/pipeline_runner.rs:5140–5227` |
| `decode_tradable_state_u8` | `crates/alfars-lab/src/t2_weights.rs` (`decode_states`), `crates/alfars-py` Stage 3 `simulate_nav_backtest` |
| `LimitRule`, `LimitRule::parse` | `crates/alfars-lab/src/t2_weights.rs:105,152,1319,2633,2689`, `crates/alfars-lab/src/pipeline_runner.rs:569,4330,4398`, `crates/alfars-py/src/conversions.rs:1562`, `crates/alfars-py/src/reports.rs` (Stage 3 `ExecutionSpec` validation) |
| `resolve_effective_limit_rule` | `crates/alfars-executor/src/nav_account.rs` (`resolve_limit_rule_for_schedule`), `crates/alfars-executor/tests/public_api_contract.rs` |
| `ashare_board_limit_thresholds`, `cn_cb_pit_limit_thresholds` *(private in `tradability.rs`)* | Internal helpers invoked exclusively by `evaluate_panel_tradability` (replacing duplicated logic in `alfars-lab/src/t2_weights.rs` and `alfars-lab/src/pipeline_runner.rs`) |
| `PanelExecutionPriceKind`, `PanelTradabilityInput`, `evaluate_panel_tradability`, `bar_availability_states` | `crates/alfars-lab/src/t2_weights.rs:1595,1718–1818` (`build_market`, replacing `~100` inline LOC), `crates/alfars-lab/src/pipeline_runner.rs:5140–5227` (`run_pseudo_prod`, replacing `~88` inline LOC) |

---

## 3. `cost` — Execution Cost, Slippage & PIT Statutory Fee Schedules

`cost` (`crates/alfars-executor/src/cost.rs`) depends strictly on `crate::error::ExecError`, L0a `alfars_core::time::{Date, TradingDate}`, `chrono::Datelike`, and `serde`. It owns every pure execution cost declaration, brokerage-only minimum commission floor (`compute_fill_cost`), liquidity-tiered slippage model (`NavSlippageModel`), unified fee parameter carrier (`NavFeeParams`), and CN PIT statutory fee schedule absorbed from `alfars-lab/src/t2_weights.rs:81,294–467`.

Dead types `CostKind`, `CostLineItem`, `CostEstimate`, `CostModel`, and `BuiltinCostModel` (all zero external production callers, coupled to deleted `algo::OrderIntent`) are deleted directly in Stage 1a; `CostConfig::estimate_total_cost` replaces `BuiltinCostModel::estimate` for `legacy::matching::execute_targets_against_bars`.

### 3.1 Public Types & Constants

```rust
use alfars_core::time::{Date, TradingDate};
use crate::error::ExecError;

/// Opaque identifier for a registered cost model configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CostModelId(pub u64);

/// Bar-execution cost parameters for legacy `ExecSession` / `ResearchConfig`.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CostConfig {
    pub fee_rate: f64,
    pub slippage_bps: f64,
    pub impact_bps: f64,
    pub holding_rate: f64,
    pub min_fee: f64,
    pub round_to: f64,
}

impl Default for CostConfig {
    fn default() -> Self {
        Self {
            fee_rate: 0.0003,
            slippage_bps: 0.5,
            impact_bps: 0.0,
            holding_rate: 0.0,
            min_fee: 5.0,
            round_to: 0.01,
        }
    }
}

impl CostConfig {
    /// Deterministic bar-fill total cost replacing deleted `BuiltinCostModel::estimate`.
    ///
    /// Computes `fee + slippage + impact + holding` on `notional = |qty| * price`, rounding
    /// each component to `round_to` when `round_to.is_finite() && round_to > 0.0`.
    /// Returns `0.0` when `qty` or `price` is non-finite or `notional <= 0.0`.
    pub fn estimate_total_cost(&self, qty: f64, price: f64) -> f64;
}

/// Bilateral proportional execution cost declaration on executed notional (all four rates `>= 0`).
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct T1CostDecl {
    pub buy_fee: f64,
    pub sell_fee: f64,
    pub buy_slippage: f64,
    pub sell_slippage: f64,
}

impl T1CostDecl {
    /// Standard research baseline: `buy_fee = 5 bps`, `sell_fee = 15 bps`,
    /// `buy_slippage = 10 bps`, `sell_slippage = 10 bps`.
    pub const fn defaults() -> Self {
        Self {
            buy_fee: 0.0005,
            sell_fee: 0.0015,
            buy_slippage: 0.001,
            sell_slippage: 0.001,
        }
    }

    /// Reject negative or non-finite cost rates fail-closed with `ExecError::InvalidCost`.
    pub fn validate(&self) -> Result<(), ExecError>;
}

/// Canonical T2/T3 alias for [`T1CostDecl`] (proportional bilateral rates on executed notional).
pub type MatrixCostDecl = T1CostDecl;

/// Closed cost identity token for the standardized strict single-factor backtest route.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum FactorCostProfile {
    AlphaBaseline,
}

impl FactorCostProfile {
    pub const fn resolve(self) -> MatrixCostDecl {
        match self {
            Self::AlphaBaseline => MatrixCostDecl::defaults(),
        }
    }
}

/// Optional liquidity-tiered slippage model layered on top of base `buy_slippage` / `sell_slippage`.
#[derive(Debug, Clone, Copy, PartialEq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NavSlippageModel {
    /// Constant base slippage only.
    #[default]
    Flat,
    /// Square-root market impact:
    /// `impact_bps * 1e-4 * sqrt(clamp(notional / max(adv, max(adv_floor, 1e-12)), 0.0, 1.0))`.
    SqrtImpact { impact_bps: f64, adv_floor: f64 },
}

impl NavSlippageModel {
    /// Additional impact rate strictly above base slippage (`0.0` for `Flat` or non-positive inputs).
    pub fn impact_rate(self, trade_notional: f64, adv: Option<f64>) -> f64;

    /// Total proportional rate `base_rate + self.impact_rate(trade_notional, adv)`.
    pub fn effective_rate(self, base_rate: f64, trade_notional: f64, adv: Option<f64>) -> f64;
}

/// Point-in-time statutory fee schedule layered on top of caller brokerage commission & slippage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FeeSchedule {
    /// Use caller-supplied constant `MatrixCostDecl` rates directly.
    #[default]
    Constant,
    /// CN A-share historical statutory fee schedule (MOF/STA stamp duty on sells,
    /// SSE/SZSE handling + CSRC regulatory, CSDC transfer fee) added to net brokerage commission.
    CnAsharePit,
    /// CN convertible-bond PIT statutory fee schedule: zero stamp duty, zero CSDC transfer,
    /// symmetric `0.4 bps` (`0.00004`) exchange handling + regulatory fee on both sides.
    CnCbPit,
}

impl FeeSchedule {
    /// Parse `None | Some("constant" | "cn_ashare_pit" | "cn_cb_pit")`.
    pub fn parse(raw: Option<&str>) -> Result<Self, ExecError>;
}

/// Per-side decomposition into brokerage commission (subject to `min_commission` floor)
/// and non-brokerage statutory + slippage rates (exempt from `min_commission` floor).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CommissionAndExtraRates {
    pub buy_commission_rate: f64,
    pub sell_commission_rate: f64,
    pub buy_extra_rate: f64,
    pub sell_extra_rate: f64,
}

/// Unified per-fill fee & slippage evaluator shared by `nav_account`, `intraday`, and
/// L3 `pipeline_runner` (replacing duplicated `PpFeeSplit` in `pipeline_runner.rs:3046`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NavFeeParams {
    pub buy_base_rate: f64,
    pub sell_base_rate: f64,
    pub buy_comm_rate: f64,
    pub sell_comm_rate: f64,
    pub buy_extra_base: f64,
    pub sell_extra_base: f64,
    pub min_commission: f64,
    pub slippage_model: NavSlippageModel,
}

impl NavFeeParams {
    pub fn from_day_cost(
        day_cost: &MatrixCostDecl,
        min_commission: f64,
        buy_commission_rate: Option<f64>,
        sell_commission_rate: Option<f64>,
        slippage_model: NavSlippageModel,
    ) -> Self;

    pub fn from_flat_rates(
        buy_rate: f64,
        sell_rate: f64,
        slippage_model: NavSlippageModel,
    ) -> Self;

    pub fn from_commission_and_extra(
        rates: CommissionAndExtraRates,
        min_commission: f64,
        slippage_model: NavSlippageModel,
    ) -> Self;

    pub fn impact_rate(&self, notional: f64, adv: Option<f64>) -> f64;

    pub fn fill_cost(&self, notional: f64, is_buy: bool, adv: Option<f64>) -> f64;
}
```

### 3.2 Public Functions & Statutory Rate Schedule

```rust
/// Single-fill transaction cost with brokerage-only minimum commission floor:
/// `max(notional * comm_rate, min_commission) + notional * extra_rate` for finite `notional > 0.0`,
/// else `0.0`.
///
/// The minimum commission floor applies strictly to brokerage commission (`comm_rate`) and
/// never swallows stamp duty, transfer fees, or slippage (`extra_rate`).
pub fn compute_fill_cost(
    notional: f64,
    is_buy: bool,
    comm_rate: f64,
    extra_rate: f64,
    min_commission: f64,
) -> f64;

/// Return `(buy_statutory_rate, sell_statutory_rate)` for CN A-shares on `date`
/// (excluding brokerage commission).
pub fn cn_ashare_pit_statutory_rates(date: Date) -> (f64, f64);

pub fn cn_ashare_pit_cost_sided(
    date: Date,
    buy_commission: f64,
    sell_commission: f64,
    buy_slippage: f64,
    sell_slippage: f64,
) -> MatrixCostDecl;

pub fn cn_ashare_pit_cost(
    date: Date,
    net_commission: f64,
    buy_slippage: f64,
    sell_slippage: f64,
) -> MatrixCostDecl;

pub fn cn_cb_pit_cost_sided(
    date: Date,
    buy_commission: f64,
    sell_commission: f64,
    buy_slippage: f64,
    sell_slippage: f64,
) -> MatrixCostDecl;

pub fn cn_cb_pit_cost(
    date: Date,
    net_commission: f64,
    buy_slippage: f64,
    sell_slippage: f64,
) -> MatrixCostDecl;

/// Resolve per-side brokerage commission vs. statutory + slippage extra rates on `date`.
pub fn resolve_commission_and_extra_rates(
    date: Date,
    base: &MatrixCostDecl,
    schedule: FeeSchedule,
    buy_commission_override: Option<f64>,
    sell_commission_override: Option<f64>,
) -> CommissionAndExtraRates;

/// Expand a `FeeSchedule` across `dates` (`None` for `FeeSchedule::Constant`,
/// `Some(vec)` of length `dates.len()` for PIT schedules).
pub fn resolve_daily_costs(
    dates: &[TradingDate],
    base: &MatrixCostDecl,
    schedule: FeeSchedule,
) -> Option<Vec<MatrixCostDecl>>;
```

#### CN A-Share PIT Statutory Schedule Truth Table (`cn_ashare_pit_statutory_rates`)

| Date Regime (`YYYYMMDD`) | Handling + CSRC Reg (both) | CSDC Transfer (both) | Stamp Duty (sell only) | `buy_statutory` | `sell_statutory` |
|---|---|---|---|---|---|
| `< 20150801` | `0.0000896` (`0.896 bps`) | `0.00002` (`0.20 bps`) | `0.0010` (`10 bps`) | `0.0001096` | `0.0011096` |
| `20150801 ..= 20220428` | `0.0000687` (`0.687 bps`) | `0.00002` (`0.20 bps`) | `0.0010` (`10 bps`) | `0.0000887` | `0.0010887` |
| `20220429 ..= 20230827` | `0.0000687` (`0.687 bps`) | `0.00001` (`0.10 bps`) | `0.0010` (`10 bps`) | `0.0000787` | `0.0010787` |
| `>= 20230828` (MOF/STA 2023 No. 39) | `0.0000541` (`0.541 bps`) | `0.00001` (`0.10 bps`) | `0.0005` (`5 bps`) | `0.0000641` | `0.0005641` |

#### CN Convertible-Bond PIT Statutory Schedule (`cn_cb_pit_cost_sided`)

| Date Regime | Handling + Reg (both) | Transfer | Stamp Duty | `buy_statutory` | `sell_statutory` |
|---|---|---|---|---|---|
| All dates | `0.00004` (`0.40 bps`) | `0.0` | `0.0` | `0.00004` | `0.00004` |

### 3.3 Caller Audit Table

| Symbol | Concrete Production / Contract Callers |
|---|---|
| `CostModelId` | `crates/alfars-lab/src/paper.rs:12,73`, `crates/alfars-executor/src/legacy/matching.rs` (`ExecSession`) |
| `CostConfig`, `CostConfig::estimate_total_cost` | `crates/alfars-lab/src/scheduler.rs:27,5695`, `crates/alfars-executor/src/legacy/{matching.rs, research.rs}` |
| `T1CostDecl`, `MatrixCostDecl` | `crates/alfars-executor/src/{t1.rs, gpu_t1.rs, nav_account.rs}`, `crates/alfars-lab/src/{t2_weights.rs:29,31, research_opt.rs, pipeline_runner.rs, declarative_warehouse.rs:3805}`, `crates/alfars-py/src/{lab_backtest.rs:330, lab_quantiles.rs:182}`, `crates/alfars/benches/{executor_matrix_screen.rs, executor_matrix_screen_gpu.rs}` |
| `FactorCostProfile` | `crates/alfars-py/src/factor.rs:234`, `crates/alfars-lab/src/{scheduler.rs:10554, factor_research.rs:1670, factor_warehouse_nonevaluable.rs:852}`, `legacy::serial_matrix` |
| `NavSlippageModel` | `crates/alfars-executor/src/nav_account.rs:38`, `crates/alfars-lab/src/{t2_weights.rs:164, pipeline_runner.rs:2932,5299}`, `crates/alfars-py/src/conversions.rs:1579` |
| `NavFeeParams` | `crates/alfars-executor/src/nav_account.rs` (all settlement steps), `crates/alfars-lab/src/pipeline_runner.rs:5293` (replacing deleted `PpFeeSplit`) |
| `compute_fill_cost` | `crates/alfars-executor/src/{cost.rs, nav_account.rs, intraday.rs}`, `crates/alfars-lab/src/pipeline_runner.rs` (via `NavFeeParams`) |
| `FeeSchedule`, `CommissionAndExtraRates`, `cn_ashare_pit_*`, `cn_cb_pit_*`, `resolve_commission_and_extra_rates`, `resolve_daily_costs` | `crates/alfars-lab/src/t2_weights.rs:126,2274,2633,2689,5068`, `crates/alfars-lab/src/pipeline_runner.rs:558,4799,5286`, `crates/alfars-lab/src/research_opt.rs:2766`, `crates/alfars-lab/src/declarative_warehouse.rs:3811`, `crates/alfars-lab/src/lib.rs:103` (re-export for `crates/alfars/tests/t2_weights_pit.rs`), `crates/alfars-py/src/conversions.rs:873`, Stage 3 `alfars.simulate_nav_backtest` |

---

## 4. `account` — Core Account State & Three-Tier Snapshots

`account` (`crates/alfars-executor/src/account.rs`) depends strictly on `crate::error::ExecError`, L0a `alfars_core::{ids::InstrumentId, time::Timestamp}`, and clean L0b `alfars_contracts::{governance::risk_exec_facts::*, trading::{account_snapshot::TieredAccountSnapshot, exec::{Fill, FillStatus, OrderSide}}}`.

**Cycles Severed & Dead Items Deleted (Stage 1a)**:
- Severs baseline `{account, broker, facts, order}` cycle completely by importing `Order`, `OrderSide`, `LockStatus`, and `LotSource` directly from clean L0b `alfars-contracts` and deleting `broker.rs`, `facts.rs`, and `order.rs`.
- Severs `account → legacy::matching` back-edge by changing `Account::apply` from taking `&ExecReport` to taking clean L0b `fills: &[Fill]` and L0a `at: Timestamp`.
- Deletes zero-caller types `AvailableView` (`src/account.rs:19`) and `SubscriptionEligibility` (`src/account.rs:28`), deletes zero-caller methods `Account::available`, `Account::subscription_eligibility`, and `Account::receipt`, and removes zero-external-caller re-exports (`AccountSnapshotError`, `PositionTier` — still exported by L0b `alfars-contracts`; `AvailableView`, `SubscriptionEligibility`, `PositionReceipt` — deleted).

### 4.1 Re-Exported L0b Contracts & `Account` Interface

```rust
use std::sync::{Arc, Mutex, MutexGuard};

use alfars_contracts::governance::risk_exec_facts::{
    LockStatus, LotSource, Order,
};
use alfars_contracts::trading::exec::{Fill, FillStatus, OrderSide};
use alfars_core::ids::InstrumentId;
use alfars_core::time::Timestamp;

use crate::error::ExecError;

pub use alfars_contracts::governance::risk_exec_facts::{
    AccountId, AccountSnapshot, AccountState, CashBook, PositionBook, PositionLot,
};
pub use alfars_contracts::trading::account_snapshot::TieredAccountSnapshot;

/// Thread-safe simulated account ledger backed by L0b [`AccountState`].
#[derive(Debug, Clone)]
pub struct Account {
    pub state: Arc<Mutex<AccountState>>,
}

impl Account {
    /// Create a zero-balance account initialized at `Timestamp(0)`, `version = 0`.
    pub fn new(account: AccountId) -> Self;

    /// Set starting cash and NAV balance (`amount` in account currency).
    pub fn seed_cash(&self, amount: f64);

    /// Atomically apply a batch of signed execution `fills` at timestamp `at`.
    ///
    /// - Non-filled entries (`!matches!(fill.status, FillStatus::Filled | FillStatus::Partial { .. })`)
    ///   are ignored.
    /// - Positive `fill.filled_qty >= 0.0` settles as `OrderSide::Buy` (rejects with
    ///   `ExecError::InsufficientFunds` if `cash + settlement_in < qty * price + fees`).
    /// - Negative `fill.filled_qty < 0.0` settles as `OrderSide::Sell` (rejects with
    ///   `ExecError::InsufficientPosition` if held net quantity `< |filled_qty|`).
    /// - Transactional atomicity: updates are validated and staged on a working clone before
    ///   committing to `self.state`, so any mid-batch error leaves `self.state` unmodified.
    /// - On success, increments `version += 1`, updates `at`, and returns the committed `AccountState`.
    pub fn apply(&mut self, fills: &[Fill], at: Timestamp) -> Result<AccountState, ExecError>;

    /// Return an immutable point-in-time [`AccountSnapshot`] copy.
    pub fn snapshot(&self) -> AccountSnapshot;

    /// Project current holdings, T+1 lots, and active `in_flight` orders into a validated
    /// three-tier [`TieredAccountSnapshot`] at `at` (consumed downstream by
    /// `alfars_portfolio::plan_rebalance_from_snapshot`).
    pub fn to_tiered_snapshot(
        &self,
        at: Timestamp,
        in_flight: &[Order],
    ) -> Result<TieredAccountSnapshot, ExecError>;

    /// Convenience projection at `at` with no in-flight orders (`to_tiered_snapshot(at, &[])`).
    pub fn to_account_snapshot(&self, at: Timestamp) -> Result<TieredAccountSnapshot, ExecError>;

    pub(crate) fn lock_state(&self) -> Result<MutexGuard<'_, AccountState>, ExecError>;
    pub(crate) fn try_state_snapshot(&self) -> Result<AccountState, ExecError>;
    pub(crate) fn state_snapshot_recover(&self) -> AccountState;
}
```

### 4.2 Caller Audit Table

| Symbol | Concrete Production / Contract Callers |
|---|---|
| `Account`, `Account::new`, `Account::seed_cash` | `crates/alfars-lab/src/paper.rs:70–77` (via `ExecSession`), `crates/alfars-executor/src/legacy/{matching.rs, research.rs}`, `crates/alfars-executor/tests/wave5_contracts.rs:166–167` |
| `Account::apply` | `crates/alfars-executor/src/legacy/matching.rs` (`execute_targets_against_bars`, calling `account.apply(&report.fills, report.at)`), `crates/alfars-executor/tests/public_api_contract.rs` |
| `Account::snapshot` | `crates/alfars-lab/src/paper.rs:304` (`PaperSession::close`) |
| `Account::to_tiered_snapshot`, `Account::to_account_snapshot` | `crates/alfars-executor/tests/wave5_contracts.rs:249,257`, `crates/alfars-executor/tests/public_api_contract.rs` |
| `AccountId`, `AccountState`, `CashBook`, `PositionBook`, `PositionLot`, `AccountSnapshot`, `TieredAccountSnapshot` | `crates/alfars-lab/src/paper.rs:11,71`, `crates/alfars-executor/src/legacy/{matching.rs, research.rs}`, `crates/alfars-executor/tests/wave5_contracts.rs:30` |

---

## 5. `t1` — Date-Serial T+1 Matrix NAV Kernel

`t1` (`crates/alfars-executor/src/t1.rs`) extracts the pure-compute T+1 matrix NAV kernels out of baseline `research.rs:563,663–952` into a zero-L1 module depending strictly on `crate::error::ExecError` and `crate::cost::T1CostDecl`. It retires the `#[doc(hidden)] t1_nav_flat_bench` hook (and its production `.expect()` at `research.rs:950`) in favor of the panic-free public function `t1_nav_flat_core`.

### 5.1 Public Types & Functions

```rust
use crate::cost::T1CostDecl;
use crate::error::ExecError;

/// T1 NAV synthesis convention: explicit declaration, never inferred from weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NavMode {
    /// Geometric compounding: `nav[t + 1] = nav[t] * (1.0 + ret[t])`.
    Compound,
    /// Fixed-capital additive accumulation: `nav[t + 1] = capital * (1.0 + sum_{s <= t} ret[s])`.
    Additive,
}

/// Maximal consecutive suspension-freeze span in `(instrument_index, day_index)` coordinates.
/// `end == None` marks an unclosed freeze lasting through the final day `n - 1`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct T1FreezeEvent {
    pub instrument: usize,
    pub start: usize,
    pub end: Option<usize>,
    pub days: usize,
}

/// Output of the T+1 matrix NAV kernel: `nav` has length `n + 1` (`nav[0] == capital`),
/// `ret` has length `n`, and `freeze_events` records every observed freeze span.
#[derive(Debug, Clone, PartialEq)]
pub struct T1Nav {
    pub nav: Vec<f64>,
    pub ret: Vec<f64>,
    pub freeze_events: Vec<T1FreezeEvent>,
}

/// Infallible nested-slice T+1 two-leg NAV kernel (zero suspension-freeze state machine;
/// participation-masked cells with `holding == 0.0 && dw == 0.0` touch no price).
#[allow(
    clippy::too_many_arguments,
    reason = "Matches A-01 two-leg T1 kernel inputs including slice continuation state"
)]
pub fn t1_nav(
    weights: &[Vec<f64>],
    closes: &[Vec<f64>],
    exec_prices: &[Vec<f64>],
    cost: &T1CostDecl,
    capital: f64,
    nav_mode: NavMode,
    prev_weights: Option<&[f64]>,
    prev_closes: Option<&[f64]>,
) -> T1Nav;

/// Fallible, panic-free flat row-major (`n × n_assets`) T+1 two-leg NAV kernel with
/// suspension-freeze state machine (replaces `t1_nav_flat` and `.expect()`-bearing `t1_nav_flat_bench`).
#[allow(
    clippy::too_many_arguments,
    reason = "Matches A-01 flat row-major T1 kernel inputs including slice continuation state"
)]
pub fn t1_nav_flat_core(
    weights: &[f64],
    closes: &[f64],
    exec_prices: &[f64],
    n: usize,
    n_assets: usize,
    cost: &T1CostDecl,
    capital: f64,
    nav_mode: NavMode,
    prev_weights: Option<&[f64]>,
    prev_closes: Option<&[f64]>,
) -> Result<T1Nav, ExecError>;
```

### 5.2 Preconditions, Freeze State Machine & Fail-Closed Contract (`t1_nav_flat_core`)

1. **Input Validation (Zero Panics)**:
   - Rejects `!capital.is_finite() || capital <= 0.0` with `ExecError::Internal`.
   - Validates `cost.validate()?` (`ExecError::InvalidCost` on negative or non-finite rate).
   - Computes `cells = n.checked_mul(n_assets)` (`ExecError::ResourceLimit` on overflow).
   - Rejects `weights.len() != cells || closes.len() != cells || exec_prices.len() != cells` with `ExecError::Internal`.
   - When `prev_weights` or `prev_closes` is `Some(slice)`, rejects `slice.len() != n_assets` with `ExecError::Internal`.
   - Rejects any non-finite entry in `weights` or `prev_weights` with `ExecError::InvalidTarget`.
   - When `n == 0`, returns `Ok(T1Nav { nav: vec![capital], ret: Vec::new(), freeze_events: Vec::new() })`.
2. **Per-Cell Two-Leg Recurrence & Suspension-Freeze Truth Table** (fixed ascending asset order `i = 0..n_assets` for bitwise determinism):
   - Let `holding = effective[i]`, `dw = target - holding`, `exec_ok = exec.is_finite() && exec > 0.0`, `close_ok = close.is_finite() && close > 0.0`.
   - **Freeze (`dw != 0.0 && !exec_ok`)**: `ΔW := 0`, zero cost, zero holding accrual; `effective[i]` and `last_close[i]` remain unchanged; opens `freeze_start[i] = Some(t)` if not already open.
   - **Non-frozen (`dw == 0.0 || exec_ok`)**:
     - Closes any open `freeze_start[i]` into `T1FreezeEvent { instrument: i, start, end: Some(t - 1), days: t - start }`.
     - If `holding != 0.0`: requires `close_ok` (else `Err(ExecError::Internal("t1 kernel: close must be finite positive when held (t=..., i=..., got ...)"))`); if `let Some(denom) = last_close[i]`, adds `holding * (close / denom - 1.0)`.
     - If `dw != 0.0`: requires `close_ok` (else `Err(ExecError::Internal("t1 kernel: close must be finite positive when traded (t=..., i=..., got ...)"))`); adds `dw * (close / exec - 1.0) - dw.max(0.0) * (buy_fee + buy_slippage) - (-dw).max(0.0) * (sell_fee + sell_slippage)`.
     - Updates `if close_ok { last_close[i] = Some(close); }` and `effective[i] = target`.
   - **End-of-window**: any still-open `freeze_start[i]` emits `T1FreezeEvent { instrument: i, start, end: None, days: n - start }` in ascending `i` order.

### 5.3 Caller Audit Table

| Symbol | Concrete Production / Contract Callers |
|---|---|
| `NavMode` | `crates/alfars-lab/src/t2_weights.rs:29,2378`, `crates/alfars-executor/src/legacy/research.rs`, `crates/alfars/benches/executor_matrix_screen.rs`, `crates/alfars-py` Stage 3 `evaluate_t1_nav` |
| `T1Nav`, `T1FreezeEvent` | `crates/alfars-executor/src/legacy/research.rs:1511`, `crates/alfars-lab/src/t2_weights.rs:2378`, `crates/alfars-py` Stage 3 `evaluate_t1_nav` |
| `t1_nav` | `crates/alfars-lab/src/t2_weights.rs:2378`, `crates/alfars-executor/src/legacy/research.rs:1283` |
| `t1_nav_flat_core` | `crates/alfars-executor/src/legacy/research.rs:1522,1563,1576,1589` (`run_matrix`), `crates/alfars/benches/executor_matrix_screen.rs:560,621` (replacing `t1_nav_flat_bench`), `crates/alfars/benches/executor_matching.rs` (Stage 3), `crates/alfars-py` Stage 3 `evaluate_t1_nav` |

---

## 6. `gpu_t1` (`#[cfg(feature = "gpu")]`) — Optional CUDA T+1 Screening Backend

`gpu_t1` (`crates/alfars-executor/src/gpu_t1.rs`) is compiled exclusively behind `#[cfg(feature = "gpu")]` (`Cargo.toml` feature `gpu = ["dep:cudarc"]`) and depends internally ONLY on `crate::cost::T1CostDecl`. It implements the date-parallel original-T1 pure-matrix screening kernel (zero suspension/limit freeze by design; throughput measurement backend, never P&L-identical to freeze-aware `t1_nav_flat_core`).

**Stage 1a Deletions & Safety Hardening**:
- Deletes zero-caller `gpu_t1_original` (`src/gpu_t1.rs:354–367`) and zero-caller `GpuT1::synchronize` (`src/gpu_t1.rs:332–336`).
- Sole audited `unsafe` file in `alfars-executor` (`tools/policy.toml [unsafe_audit.allowed_files]`). Under crate-root `#![deny(unsafe_code)]`, both CUDA launch sites (`run_day_kernel_w` and `scale_weights`) replace bare `#[allow(unsafe_code)]` with:
  ```rust
  #[allow(
      unsafe_code,
      reason = "cudarc kernel launch FFI; argument types match KERNEL_SRC signature 1:1 and device slices outlive the stream launch"
  )]
  ```
  accompanied by `// SAFETY:` proofs.

### 6.1 Public Types & Functions

```rust
use cudarc::driver::CudaSlice;
use crate::cost::T1CostDecl;

/// Loud, non-panicking GPU availability, compile, driver, or shape error (hard-skip contract).
#[derive(Debug)]
pub enum GpuT1Error {
    Driver(String),
    Compile(String),
    Shape(String),
}

/// Device-resident flat row-major (`n × n_assets`) FP64 panels.
pub struct GpuT1Panels {
    pub weights: CudaSlice<f64>,
    pub closes: CudaSlice<f64>,
    pub execs: CudaSlice<f64>,
}

/// CUDA device 0 context + NVRTC-compiled `t1_orig_day` and `scale_f64` kernels.
pub struct GpuT1 { /* private stream & compiled functions */ }

impl GpuT1 {
    pub fn new() -> Result<Self, GpuT1Error>;
    pub fn upload(
        &self,
        weights: &[f64],
        closes: &[f64],
        execs: &[f64],
        n: usize,
        n_assets: usize,
    ) -> Result<GpuT1Panels, GpuT1Error>;
    pub fn upload_weights(
        &self,
        weights: &[f64],
        n: usize,
        n_assets: usize,
    ) -> Result<CudaSlice<f64>, GpuT1Error>;
    pub fn run_day_kernel(
        &self,
        panels: &GpuT1Panels,
        n: usize,
        n_assets: usize,
        cost: &T1CostDecl,
    ) -> Result<Vec<f64>, GpuT1Error>;
    pub fn run_day_kernel_w(
        &self,
        weights: &CudaSlice<f64>,
        panels: &GpuT1Panels,
        n: usize,
        n_assets: usize,
        cost: &T1CostDecl,
    ) -> Result<Vec<f64>, GpuT1Error>;
    pub fn scale_weights(
        &self,
        weights: &CudaSlice<f64>,
        factor: f64,
        cells: usize,
    ) -> Result<CudaSlice<f64>, GpuT1Error>;
}

/// Host-side geometric NAV compounding from daily returns (`nav[0] == 1.0`, length `ret.len() + 1`).
pub fn compound_nav(ret: &[f64]) -> Vec<f64>;
```

### 6.2 Contracts & Caller Audit

- **Hard-Skip Contract**: Missing CUDA driver, missing GPU device, missing `libnvrtc`, NVRTC compile errors, and axis/index-range errors (`n == 0`, `n_assets == 0`, `cells != n * n_assets`, `n > i32::MAX`, `n_assets > i32::MAX`, `cells > i64::MAX`, or `n.checked_mul(n_assets)` overflow) MUST return `Err(GpuT1Error::*)` — never panic.
- **Registered Tolerance Parity**: Per-day lane-strided 256-thread shared-memory tree reduction agrees with CPU scalar original-T1 reference within `≤ 1e-12` relative error on both `ret` and `compound_nav(&ret)` (bitwise parity is not claimed due to reduction order).
- **Verified Callers**: `crates/alfars/benches/executor_matrix_screen_gpu.rs:52,156–247` (`GpuT1::new`, `upload`, `upload_weights`, `run_day_kernel`, `run_day_kernel_w`, `scale_weights`, `compound_nav`, `GpuT1Panels`, `GpuT1Error`).

---

## 7. Crate-Root Core Surface & Internal DAG Matrix

`crates/alfars-executor/src/lib.rs` exports **ONLY** the 8 core modules (`pub mod error; pub mod tradability; pub mod cost; pub mod account; pub mod nav_account; pub mod intraday; pub mod t1; #[cfg(feature = "gpu")] pub mod gpu_t1;`), the policy-quarantined `pub mod legacy;` sink (**zero** `pub use legacy::*` root re-exports), and caller-backed core/L0b root re-exports:

- From `error`: `ExecError`
- From `tradability`: `LimitRule`, `PanelExecutionPriceKind`, `PanelTradabilityInput`, `TradableState`, `bar_availability_states`, `decode_tradable_state_u8`, `evaluate_panel_tradability`, `resolve_effective_limit_rule`, `tradable_state_can_buy`, `tradable_state_can_sell` *(with `ashare_board_limit_thresholds` and `cn_cb_pit_limit_thresholds` kept private inside `tradability.rs`)*
- From `cost`: `CommissionAndExtraRates`, `CostConfig`, `CostModelId`, `FactorCostProfile`, `FeeSchedule`, `MatrixCostDecl`, `NavFeeParams`, `NavSlippageModel`, `T1CostDecl`, `cn_ashare_pit_cost`, `cn_ashare_pit_cost_sided`, `cn_ashare_pit_statutory_rates`, `cn_cb_pit_cost`, `cn_cb_pit_cost_sided`, `compute_fill_cost`, `resolve_commission_and_extra_rates`, `resolve_daily_costs`
- From `account`: `Account`, `AccountId`, `AccountSnapshot`, `AccountState`, `CashBook`, `PositionBook`, `PositionLot`, `TieredAccountSnapshot`
- From `nav_account`: `ContinuousSettlement`, `LotRoundingPolicy`, `LotSettlement`, `NavAccountConfig`, `NavAccountOutput`, `RebalanceSchedule`, `resolve_limit_rule_for_schedule`, `run_nav_account_closed_loop`, `run_nav_account_weights`, `settle_continuous_rebalance`, `settle_continuous_rebalance_with_fees`, `settle_lot_rebalance_step`, `settle_lot_rebalance_step_with_fees`, `settle_signed_continuous_rebalance`, `settle_signed_lot_rebalance_step`
- From `intraday`: `BookSide`, `IntradayDayExecutionRequest`, `IntradayDayExecutionResult`, `IntradayExecutionAttribution`, `IntradayMatchIndex`, `IntradayMatchMode`, `IntradayReplayConfig`, `IntradayReplayResult`, `IntradayStepOptions`, `MboEvent`, `MboEventType`, `PriceLevel`, `SnapshotBookEvent`, `execute_intraday_rebalance_step`, `execute_intraday_rebalance_step_with_options`, `merge_attribution`, `run_intraday_replay`
- From `t1`: `NavMode`, `T1FreezeEvent`, `T1Nav`, `t1_nav`, `t1_nav_flat_core`
- Clean L0b contracts (caller-backed): `alfars_contracts::governance::risk_exec_facts::{DecisionId, Order}`, `alfars_contracts::trading::exec::{BacktestReport, ExecEventId, Fill, FillStatus, OrderId, OrderSide, PartialReason, RejectReason}`

| Core Module | Permitted Internal Deps | Permitted Upstream Crates | Strictly Forbidden |
|---|---|---|---|
| `error` | `∅` | `∅` (std only) | Any internal module, `alfars-data`, `alfars-expr`, `alfars_contracts::legacy`, `std::fs` |
| `tradability` | `∅` | `alfars-contracts` (clean L0b), `serde` | `cost`, `error`, `alfars-data`, `alfars-expr`, `std::fs` |
| `cost` | `error` | `alfars-core`, `chrono`, `serde` | `tradability`, `account`, `alfars-data`, `alfars-expr`, `std::fs` |
| `account` | `error` | `alfars-core`, `alfars-contracts` (clean L0b) | `cost`, `tradability`, `legacy::*`, `alfars-data`, `std::fs` |
| `t1` | `error`, `cost` | `∅` | `tradability`, `account`, `nav_account`, `intraday`, `legacy::*`, `alfars-data` |
| `gpu_t1` (`gpu`) | `error`, `cost` | `cudarc` | `tradability`, `account`, `t1`, `legacy::*`, `alfars-data` |
