# `alfars-mine::{error, hash, grammar, records, evaluator, gp, search, distributed}` & Stage 3 Surface Specification

> Layer: **L3 Business / Expression Mining Plane (`alfars-mine`, Depth-0 L3 Leaf · Third Decomposed L3 Crate · Target 100% Legacy-Free)** · Architecture: [alfars-mine.md](../../../architecture/modules/l3/alfars-mine.md) · Governing ADR: [ADR-019](../../../decisions/ADR-019-l3-expression-mining-plane-decomposition.md)

This specification defines the caller-first public and crate-internal contracts for the core expression mining plane — native error taxonomy (`error`), consolidated L0a domain hashing and civil date formatting (`hash`), unified checked-expression grammar validation and provenance (`grammar`), canonical mining request/record contracts, allocation preflight, and Stage 2 cross-workspace consolidation (`records`), cached panel fitness evaluation (`evaluator`), deterministic `xorshift64*` GP evolution (`gp`), unified search execution and numeric deduplication (`search`), legacy-free distributed worker mining (`distributed`), crate root facade (`lib.rs`), Stage 1 pruning/relocation/diet/ratchet/CI manifest, and Stage 3 Python core surface (`alfars.validate_mine_grammar`, `alfars.plan_mine_allocation`, `alfars.run_gp_mine`, audited repairs across all `9` PyO3 mining classes, and the stdlib-only reference oracle).

Companion specification:
- [external-providers-and-llm.md](external-providers-and-llm.md) — L1 `SecretBytes::from_bytes` upstream amendment, crate-internal shared HTTP/credential/envelope layer (`external`), External LLM v1 protocol (`llm`), External LLM v2 named provider profiles and Stage 2 inspection/verification (`provider`), and `Future Extensions (Do Not Implement Yet)`.

## Compliance Baseline

- **L3 Depth-0 Leaf & Strictly Acyclic 11-Module Rust 2024 Core DAG (`0` Cycles, `0` `legacy/`, `0` `mod.rs`, `0` `#[path]`, `0` `pub use *`)**:
  - Pure internal leaves (`0` internal deps): `error`, `hash`.
  - Core acyclic edges:
    - `grammar` → `{error}`
    - `evaluator` → `{error}`
    - `records` → `{error, hash, grammar}`
    - `gp` → `{error, grammar, records, evaluator}`
    - `search` → `{error, grammar, records, evaluator, gp}`
    - `distributed` → `{error, hash, records, evaluator, gp, search}`
    - `external` → `{error, hash, grammar, records}`
    - `llm` → `{error, hash, grammar, records, external}`
    - `provider` → `{error, hash, grammar, records, external}`
  - Peer orthogonality: `error ⊥ hash`; `grammar ⊥ evaluator`; `distributed ⊥ {external, llm, provider}`; `llm ⊥ provider`.
  - Zero intra-L3 dependencies: `alfars-audit` and `alfars-warehouse` are removed from `Cargo.toml` by deleting zero-caller `require_mine_admission`, promoting `alfars-mine` from L3 Depth 2 to **L3 Depth 0** (parallel leaf alongside [`alfars-audit`](../alfars-audit/core-engine-wal-and-exchange.md)).
- **4-of-4 Crate-Wide Legacy Exit → 100% Legacy-Free Crate**:
  - Exits all four consumed allowlists in `tools/policy.toml [architecture.legacy_quarantine]`: `alfars_expr::legacy::factor_warehouse`, `alfars_expr::legacy::registry`, `alfars_diag::legacy::factor_evidence`, and `alfars_data::legacy::research`.
  - Defines **zero** `alfars_mine::legacy` module, becoming the workspace's **3rd 100% legacy-free crate** (after `alfars-risk` and `alfars-audit`) and **2nd 100% legacy-free L3 crate**.
- **Half-Manifest Dependency Diet (`20 prod / 4 dev → 10 prod / 1 dev`)**:
  - Kept production dependencies (`10`): `alfars-core`, `alfars-contracts`, clean core `alfars-data`, clean core `alfars-persistence`, clean core `alfars-expr`, clean core `alfars-diag`, `reqwest`, `serde`, `serde_json`, `toml`.
  - Kept dev dependency (`1`): `tempfile`.
  - Eliminated dependencies (`10` prod + `3` dev): `ndarray`, `rand`, `rayon`, `tokio`, `cudarc` (optional `gpu`), `alfars-audit`, `alfars-warehouse`, `zeroize`, `sha2`, `chrono`; dev `alfars-data[test-support]`, `approx`, `proptest`.
- **Caller-First Public Surface**: Every `pub` type, enum variant, constant, trait, and function specified below cites concrete cross-file production callers (`crate/file:line`) targeted in its implementing stage (zero supply-side-only `pub` additions that would fail Tier-3b `diff-guard`).
- **Safety & Lint Ratchet**: `#![forbid(unsafe_code)]` (**`18/21` crates** after deleting dead `gpu_similarity.rs`), locked as the **14th / 21** crate (**3rd L3 crate**) in `tools/policy.toml [strict_lint_ratchet]` (7/7 required lints), zero production `.expect()`, zero production `unreachable!`, zero unreasoned `#[allow]`, zero `unreachable_pub`, and zero `clippy::unused_self`.

---

## 1. `error` — Native Zero-Internal-Dependency Error Leaf

`error` (`crates/alfars-mine/src/error.rs`) is a **pure internal leaf (`0` internal module dependencies)**. It owns the three native error domains of `alfars-mine` (`MineError`, `ExternalRuntimeError`, and `ProviderError`), depending strictly on `std::fmt`, `std::error::Error`, and clean core L1 `alfars_persistence::PersistenceError`. Both `llm` and `provider` re-export their respective error types (`pub use crate::error::ExternalRuntimeError;` and `pub use crate::error::ProviderError;`) so all existing caller paths remain intact while allowing `external` to map transport/credential errors cleanly without circular dependencies.

### 1.1 Public Contract

```rust
use std::fmt;

use alfars_persistence::PersistenceError;

/// Native error domain for core deterministic mining, grammar admission,
/// panel evaluation, GP evolution, search finalization, and distributed tasks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MineError {
    /// Logical evaluation budget, AST complexity/allocation limit, or cache cap exceeded.
    BudgetExceeded,
    /// Distributed checkpoint failed canonical decode, version, digest, or payload match.
    CheckpointInvalid,
    /// Distributed discovery payload, phase alignment, or result contract validation failed.
    DistributedContractViolation,
    /// Internal invariant, expression parse/grammar, or serialization fault.
    Internal,
}

impl fmt::Display for MineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BudgetExceeded => f.write_str("mining budget or allocation limit exceeded"),
            Self::CheckpointInvalid => f.write_str("mining checkpoint is invalid"),
            Self::DistributedContractViolation => {
                f.write_str("distributed mining contract violation")
            }
            Self::Internal => f.write_str("internal mining error"),
        }
    }
}

impl std::error::Error for MineError {}

/// Runtime error domain for the External LLM v1 protocol (`llm`, serving `alfars-lab::scheduler`).
#[derive(Debug)]
pub enum ExternalRuntimeError {
    Invalid(&'static str),
    Resource(&'static str),
    Ambiguous(String),
    Persistence(PersistenceError),
}

impl fmt::Display for ExternalRuntimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(msg) | Self::Resource(msg) => f.write_str(msg),
            Self::Ambiguous(id) => {
                write!(f, "external request requires reconciliation: {id}")
            }
            Self::Persistence(err) => write!(f, "external request persistence error: {err}"),
        }
    }
}

impl std::error::Error for ExternalRuntimeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Persistence(err) => Some(err),
            _ => None,
        }
    }
}

impl From<PersistenceError> for ExternalRuntimeError {
    fn from(value: PersistenceError) -> Self {
        Self::Persistence(value)
    }
}

/// Runtime error domain for External LLM v2 named provider profiles (`provider`, serving `alfars-lab::local_mine`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProviderError {
    Invalid(&'static str),
    Resource(&'static str),
    Credential {
        profile: String,
        variable: String,
        detail: &'static str,
    },
    Persistence(String),
    Ambiguous(String),
}

impl fmt::Display for ProviderError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(message) | Self::Resource(message) => formatter.write_str(message),
            Self::Credential {
                profile,
                variable,
                detail,
            } => write!(
                formatter,
                "provider {profile}, credential variable {variable}: {detail}"
            ),
            Self::Persistence(message) => write!(formatter, "provider persistence: {message}"),
            Self::Ambiguous(key) => {
                write!(formatter, "provider request requires reconciliation: {key}")
            }
        }
    }
}

impl std::error::Error for ProviderError {}

impl ProviderError {
    /// Returns `true` iff a paid attempt is in an ambiguous in-flight state
    /// requiring operator reconciliation prior to any retry.
    #[must_use]
    pub fn requires_reconciliation(&self) -> bool {
        matches!(self, Self::Ambiguous(_))
    }
}
```

### 1.2 Pruned Dead Variants & Caller-First Audit (`error`)

**Pruned in Stage 1 (`8` dead `MineError` variants, `0` external production callers workspace-wide)**:
- `TaskFingerprintMismatch` (only dead `MineEngine::run`), `CutoffViolation` (only dead `three_window_cutoff_check`), `LandingGateRejected` (only dead `MineEngine::land`), `SourceUnavailable` (only dead `ExternalModelSource`), `DependencyFailed` (`0` producers), `WarehouseAdmissionRejected` (only dead `require_mine_admission`), `WarehouseIntegrity` (only dead `require_mine_admission` / `derive_mine_declaration`), `StaleCheckpoint` (`0` producers).

| `pub` Symbol | Concrete Producers | Concrete Cross-File Production Callers |
|---|---|---|
| `MineError::BudgetExceeded` | `gp.rs`, `evaluator.rs`, `search.rs`, `distributed.rs`, `records.rs` (Stage 2 `seal_mine_run_record`) | `crates/alfars-lab/src/scheduler.rs:2724,2785`, `crates/alfars-py/src/mine.rs` (Stage 3 `run_gp_mine`) |
| `MineError::CheckpointInvalid` | `distributed.rs` (`DistributedMineCheckpoint::{encode_canonical, decode_canonical}`, `MineEngine::resume_distributed_task`) | `crates/alfars-distributed/src/research.rs:1442–1456`, `crates/alfars-mine/tests/public_api_contract.rs` |
| `MineError::DistributedContractViolation` | `distributed.rs` (`DistributedMineDiscoveryPayload`, `validate_distributed_mine_result`, `MineEngine::execute_distributed_task`) | `crates/alfars-distributed/src/research.rs:1400–1456,3867–3876,5041,5173` |
| `MineError::Internal` | `gp.rs`, `evaluator.rs`, `search.rs`, `distributed.rs`, `records.rs` (Stage 2) | `crates/alfars-lab/src/{scheduler.rs:1834,2626,2727,2788,3013,3022,3049, local_mine.rs:1163}`, `crates/alfars-py/src/mine.rs` (Stage 3) |
| `ExternalRuntimeError` (all 4 variants + `From<PersistenceError>`) | `llm.rs`, `external.rs` | `crates/alfars-lab/src/scheduler.rs:2445–2457,2534,2561,2757,2773,3037,3039` |
| `ProviderError` (all 5 variants + `requires_reconciliation`) | `provider.rs`, `external.rs` | `crates/alfars-lab/src/{local_mine.rs:211–218,747,1020,1144,1149,1219, local_mine_named.rs:244,251,849,864, local_mine_named_records.rs:448,610}` |

---

## 2. `hash` — Crate-Internal Domain SHA-256 & Civil ISO Date Leaf

`hash` (`crates/alfars-mine/src/hash.rs`, strictly crate-internal `pub(crate) mod hash;`, **`0` external `pub` items**) is a **pure internal leaf (`0` internal module dependencies)**. It consolidates all `7` baseline ad-hoc `sha2::Sha256` wrappers (`lib.rs`, `run.rs`, `distributed.rs`, `llm.rs` ×2, `provider.rs` ×2), all `3` manual 64-char hex validators, and both `chrono::NaiveDate` formatters (`llm.rs:739–746`, `provider.rs:369–376`), completely eliminating direct `sha2` and `chrono` dependencies from `crates/alfars-mine/Cargo.toml`.

### 2.1 Crate-Internal Contract

```rust
use std::io::Write;

use alfars_core::codec::canonical_json::Sha256Sink;
use alfars_core::ids::{Sha256Hex, is_valid_sha256_hex};
use alfars_core::time::{Date, DateRange};
use serde::Serialize;

/// Domain-separated SHA-256 over a single length-prefixed byte payload:
/// `SHA256(domain || be_u64(payload.len()) || payload)` → 64-char lowercase hex.
pub(crate) fn sha256_domain_bytes(domain: &[u8], payload: &[u8]) -> Result<String, &'static str>;

/// Domain-separated SHA-256 over two length-prefixed byte payloads:
/// `SHA256(domain || be_u64(first.len()) || first || be_u64(second.len()) || second)`.
pub(crate) fn sha256_domain_pair(
    domain: &[u8],
    first: &[u8],
    second: &[u8],
) -> Result<String, &'static str>;

/// Domain-separated SHA-256 over a slice of length-prefixed byte segments plus an
/// optional big-endian trailing `u64` (used by `local_external_request_id`).
pub(crate) fn sha256_domain_slices(
    domain: &[u8],
    parts: &[&[u8]],
    trailing_u64: Option<u64>,
) -> Result<String, &'static str>;

/// Domain-separated SHA-256 over compact `serde_json::to_vec(value)`:
/// `SHA256(domain || be_u64(json.len()) || json)`.
pub(crate) fn sha256_domain_json<T: Serialize>(
    domain: &[u8],
    value: &T,
) -> Result<String, &'static str>;

/// Canonical 64-character lowercase SHA-256 hex check delegating to L0a `is_valid_sha256_hex`.
#[must_use]
pub(crate) const fn is_valid_digest(value: &str) -> bool {
    is_valid_sha256_hex(value)
}

/// Formats `Date` (days since 1970-01-01) as `YYYY-MM-DD` using pure integer Gregorian
/// civil-calendar arithmetic (Howard Hinnant `civil_from_days`), falling back to
/// `"day-<days>"` beyond `NaiveDate::MAX` (`days > 95_027_997`) for 100% parity with
/// pre-ADR-019 prompt payloads while requiring zero `chrono` dependency.
#[must_use]
pub(crate) fn format_date_iso(date: Date) -> String;

/// Formats a closed civil `DateRange` as `(start_iso, end_iso)`.
#[must_use]
pub(crate) fn format_date_range_iso(range: DateRange) -> (String, String);
```

### 2.2 Bit-Identity Invariants

1. **Streaming Encoding via L0a `Sha256Sink`**:
   - Every length prefix is encoded via `u64::try_from(slice.len())` (erroring cleanly on overflow — zero unchecked `as u64`) followed by `.to_be_bytes()`, written to `Sha256Sink::new()` via `Write::write_all`, and finalized via `let (_, digest) = sink.finish(); Sha256Hex::<()>::from_bytes(digest).into_inner()`.
   - Produces bit-for-bit identical 64-character lowercase hex digests across every pinned wire domain:
     - `b"alfars.mine-run-request\0"`, `b"alfars.mine-run-record\0"`, `b"alfars.mine-external-source-batch\0"`, `b"alfars.mine.external-request-checkpoint\0"`, `b"alfars.mine.external-request\0"` (`records`)
     - `b"alfars.mine-execution\0"`, `b"alfars.mine-public-input\0"`, `b"alfars.mine-cutoff\0"`, `b"alfars.mine-test-window\0"`, `b"alfars.mine-gp-seed\0"` (`distributed` / Stage 2 `records`)
     - `b"alfars.mine.external-prompt\0"`, `b"alfars.mine.external-request-body\0"` (`llm`)
     - `b"alfars.mine.provider-profile.v2\0"`, `b"alfars.mine.provider-owner.v2\0"`, `b"alfars.mine.provider-prompt.v2\0"`, `b"alfars.mine.provider-body.v2\0"`, `b"alfars.mine.provider-response.v2\0"`, `b"alfars.mine.provider-source.v2\0"`, `b"alfars.mine.provider-checkpoint.v2\0"` (`provider`).
2. **Civil Date Parity (Zero `chrono`)**:
   - `format_date_iso(Date::from_days(0))` → `"1970-01-01"`; `format_date_iso(Date::from_civil(2024, 2, 29).unwrap())` → `"2024-02-29"`; `format_date_iso(Date::from_days(u32::MAX))` → `"day-4294967295"`.
   - Eliminates `chrono` completely with zero upstream L0a `alfars-core` API churn (identical to ADR-018 `alfars-warehouse::declarative`).

---

## 3. `grammar` — Unified Checked-Expression Grammar & Provenance

`grammar` (`crates/alfars-mine/src/grammar.rs`) depends strictly on `crate::error`, L0a `alfars_core::{ids::FieldName, time::Timestamp}`, clean core L2 `alfars_expr::{CheckedExpr, OperatorRegistry, ast::split_field, parse_checked_expression}`, and `serde`. It has **zero dependency on `records`**, permanently breaking any `grammar ↔ records` cycle while unifying grammar admission across `search`, `llm`, `provider`, and Stage 3 `alfars.validate_mine_grammar`.

### 3.1 Public Contract

```rust
use alfars_core::ids::FieldName;
use alfars_core::time::Timestamp;
use alfars_expr::{CheckedExpr, OperatorRegistry};
use serde::{Deserialize, Serialize};

/// Canonical maximum AST depth admitted for mined expressions across GP,
/// External LLM v1, Provider v2, and Python core validation.
pub const MAX_MINE_EXPR_DEPTH: usize = 6;

/// Typed grammar/parse rejection taxonomy for candidate expressions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MineExternalCandidateRejection {
    ParseError,
    OperatorNotAllowed,
    FieldNotAllowed,
    ComplexityLimitExceeded,
    CanonicalizationError,
}

/// Admission outcome for a raw expression string against a closed grammar.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum MineExternalCandidateDisposition {
    Accepted { canonical_expression: String },
    Rejected { reason: MineExternalCandidateRejection },
}

/// Origin category of a mined candidate expression (preserved wire enum).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SourceKind {
    Gp,
    ExternalModel,
    Manual,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SourceProvenance {
    pub source: SourceKind,
    pub request_id: String,
    pub model_version: Option<String>,
    pub prompt_hash: Option<String>,
    pub at: Timestamp,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CandidateExpr {
    pub expression: String,
    pub provenance: SourceProvenance,
    pub metadata: Vec<(String, String)>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PerturbationSpec {
    pub field: FieldName,
    pub scale: f64,
    pub probability: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PerturbationDecl {
    pub perturbations: Vec<PerturbationSpec>,
    pub robustness_threshold: Option<f64>,
    pub at: Timestamp,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SimplifyDecl {
    pub rule: String,
    pub domain_preserved: bool,
    pub nan_preserved: bool,
    pub boundary_preserved: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProvenanceLog {
    pub task_id: String,
    pub entries: Vec<SourceProvenance>,
    pub at: Timestamp,
}

/// Single authoritative AST grammar check over an already type-checked [`CheckedExpr`].
///
/// Checks in deterministic precedence order:
/// 1. Every operator in `expression.operator_construction_closure()` is listed in
///    `allowed_operators` → else `Err(MineExternalCandidateRejection::OperatorNotAllowed)`.
/// 2. Every bare field name (`alfars_expr::ast::split_field(f).1`) in
///    `expression.referenced_fields()` is listed in `allowed_fields` → else
///    `Err(MineExternalCandidateRejection::FieldNotAllowed)`.
/// 3. If `max_depth` is `Some(limit)` and `expression.structural().maximum_depth() > limit`
///    → `Err(MineExternalCandidateRejection::ComplexityLimitExceeded)`.
pub fn validate_checked_grammar(
    expression: &CheckedExpr,
    allowed_operators: &[String],
    allowed_fields: &[String],
    max_depth: Option<usize>,
) -> Result<(), MineExternalCandidateRejection>;

/// Parses, type-checks, grammar-checks, and canonicalizes a raw candidate expression string.
///
/// Precedence order:
/// 1. `parse_checked_expression(expression, registry)` → `Rejected { ParseError }`
/// 2. `validate_checked_grammar(&tree, allowed_operators, allowed_fields, Some(max_depth))`
///    → `Rejected { OperatorNotAllowed | FieldNotAllowed | ComplexityLimitExceeded }`
/// 3. `tree.canonical().to_string()` non-empty → `Accepted { canonical_expression }`,
///    else `Rejected { CanonicalizationError }`.
#[must_use]
pub fn classify_candidate(
    expression: &str,
    allowed_operators: &[String],
    allowed_fields: &[String],
    max_depth: usize,
    registry: &OperatorRegistry,
) -> MineExternalCandidateDisposition;
```

### 3.2 Pruned Dead Grammar Surface & Caller-First Audit (`grammar`)

- **Pruned in Stage 1 (`0` external callers)**: `grammar::validate_against_grammar` stub (`grammar.rs:11`), `ExprGrammar` (`lib.rs:687`), `CheckedMineCandidate` (`lib.rs:306`), `check_candidate_expression` (`lib.rs:336`), `check_candidate_expression_platform` (`lib.rs:353`).
- **`FieldName` Identity**: `alfars_data::FieldName` is a re-export of `alfars_core::ids::FieldName` (`crates/alfars-data/src/schema/types.rs:569`); importing directly from `alfars_core::ids::FieldName` keeps `grammar` decoupled from L1 `alfars-data` with 100% type and wire identity.

| `pub` Symbol | Concrete Cross-File Production Callers (`crate/file:line`) |
|---|---|
| `MAX_MINE_EXPR_DEPTH` | `crates/alfars-mine/src/{gp.rs, search.rs, llm.rs, provider.rs}`, `crates/alfars-py/src/mine.rs` (Stage 3) |
| `validate_checked_grammar` | `crates/alfars-mine/src/search.rs` (`run_external_search` grammar gate), `crates/alfars-mine/src/grammar.rs` (`classify_candidate`), `crates/alfars-py/src/mine.rs` (Stage 3 `validate_mine_grammar`) |
| `classify_candidate` | `crates/alfars-mine/src/{llm.rs, provider.rs}`, `crates/alfars-py/src/mine.rs` (Stage 3 `validate_mine_grammar`) |
| `MineExternalCandidateRejection`, `MineExternalCandidateDisposition` | `crates/alfars-mine/src/{records.rs, external.rs, llm.rs, provider.rs}`, `crates/alfars-py/src/mine.rs` (Stage 3) |
| `CandidateExpr` | `crates/alfars-mine/src/{gp.rs, search.rs, external.rs, llm.rs, provider.rs}`, `crates/alfars-lab/src/{scheduler.rs:2775,3041, local_mine.rs:1159, local_mine_named.rs:874}` |
| `SourceKind`, `SourceProvenance` | `crates/alfars-mine/src/{records.rs, gp.rs, distributed.rs, external.rs}`, `crates/alfars-lab/src/scheduler.rs:2860,3132` |
| `PerturbationDecl`, `PerturbationSpec`, `SimplifyDecl`, `ProvenanceLog` | `crates/alfars-mine/src/{records.rs, search.rs, distributed.rs}`, `crates/alfars-lab/src/scheduler.rs:66,2855,2860,3127,3132` |

---

## 4. `records` — Canonical Mining Contracts, Preflight & Stage 2 Consolidation

`records` (`crates/alfars-mine/src/records.rs`) depends strictly on `crate::{error, hash, grammar}`, L0a `alfars_core::time::{DateRange, Timestamp}`, L0b `alfars_contracts::{domain_ids::expr::FactorDirection, market::missing::MissingReason}`, clean core L2 `alfars_expr::OperatorRegistry`, `reqwest::Url`, `serde`, and `serde_json`. It carries **zero** `alfars_data::*` and **zero** `alfars_diag::*` imports.

### 4.1 Stage 1 Relocations Out of `alfars-mine` (Legacy Exit #3 & `simple_hash`)

To execute **Legacy Exit #3 (`alfars_diag::legacy::factor_evidence` `4 → 3` crates)** and sever spurious coupling from `11` non-mining `alfars-lab` modules into `alfars-mine`, Stage 1 performs two clean relocations in the same commit:

1. **`MinePhaseInputRecord` + `MineInputCheckpoint` → `crates/alfars-lab/src/mine_phase.rs`**:
   - Baseline `crates/alfars-mine/src/run.rs:465–701` (`~240` LOC, including private `UnsignedMinePhaseInput`) has **zero** internal production callers inside `alfars-mine`, carries `alfars-lab` task-graph identifiers (`stored_graph_id`, `stored_node_task_id`), and is the sole consumer of `alfars_data::PanelWire`, `alfars_data::legacy::research::StablePanelVersion`, and `alfars_diag::legacy::factor_evidence::FactorLabelEvidence` inside `alfars-mine`.
   - Relocate verbatim into `crates/alfars-lab/src/mine_phase.rs` (`pub(crate) mod mine_phase;`, with `pub(crate) struct MinePhaseInputRecord` and `pub(crate) struct MineInputCheckpoint`), preserving exact `alfars.mine-phase-input\0` / `alfars.mine-input-checkpoint\0` domain hashes, streaming `UnsignedMinePhaseInput` parity, and canonical JSON round-trips.
   - Update all `alfars-lab` import sites (`lib.rs:1379`, `scheduler.rs:64–65`, `local_mine.rs:18`, `local_mine_inputs.rs:6`, `local_mine_named_records.rs:63`) to `crate::mine_phase::{MineInputCheckpoint, MinePhaseInputRecord}`.
2. **`source::simple_hash(s: &str) -> u64` → `crates/alfars-lab/src/mine_phase.rs` (or `crates/alfars-lab/src/lib.rs`)**:
   - Baseline `crates/alfars-mine/src/source.rs:262–269` has **zero** active production callers inside `alfars-mine` (only deleted v0 `MineEngine::run_from` and `ExternalModelSource`) yet is imported at `28` non-mining sites across `11` unrelated `alfars-lab` modules (`factor_research.rs`, `records.rs`, `factor_onboarding.rs`, `strat_opt_history_diagnostic_real.rs`, `package.rs`, `factor_onboarding_diagnostics.rs`, `strat_catalog_source.rs`, `strat_library.rs`, `local_mine_named_economics.rs`, `paper.rs`, `scheduler.rs`).
   - Relocate as `pub(crate) fn simple_hash(s: &str) -> u64` inside `alfars-lab`, preserving bit-identical big-endian first-8-byte SHA-256 truncation while replacing `.try_into().expect(...)` with panic-free `u64::from_be_bytes([d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]])`.

### 4.2 Stage 1 Core Public Contract (`records`)

All canonical wire DTOs preserve exact `#[serde(deny_unknown_fields)]` tags, field order, and SHA-256 domain separators:

```rust
pub enum MinePhase { Train, Validation }

pub enum MineRunSourceDecl {
    Gp,
    ExternalModel(MineExternalModelDecl),
}

pub struct MineExternalModelDecl {
    pub provider: String,            // 1..=64 ASCII [a-z0-9_-]
    pub model: String,               // trimmed non-empty, <= 128
    pub request_template: String,    // trimmed non-empty, <= 16_384
    pub max_candidates: u64,         // >= 1 (and <= min(16, budget/2) in MineRunRequest)
    pub timeout_micros: u64,         // >= 1
    pub temperature: f64,            // finite in [0.0, 2.0]
    pub max_tokens: u64,             // >= 1
    pub max_response_bytes: u64,     // 1..=1_048_576
    pub endpoint: String,            // https://<host>/.../chat/completions, no auth/query/fragment
    pub api_key_file: String,        // trimmed non-empty, <= 4096, no NUL, no `..`, abs or `~/`
}
impl MineExternalModelDecl {
    pub fn validate(&self) -> Result<(), String>;
}

pub struct MineRunRequest {
    pub objective: String,                 // must equal "rank_ic"
    pub universe: Vec<u64>,                // non-empty, strictly ascending, excludes 0
    pub operators: Vec<String>,            // non-empty, unique, trimmed non-empty
    pub fields: Vec<String>,               // non-empty, unique, trimmed non-empty
    pub train: DateRange,                  // train.end() < validation.start()
    pub validation: DateRange,             // validation.end() < test.start() if Some(test)
    pub test: Option<DateRange>,
    pub budget: u64,                       // closed range 6..=4096
    pub max_task_allocation_bytes: u64,    // >= 1
    pub source: MineRunSourceDecl,
}
impl MineRunRequest {
    pub fn validate(&self) -> Result<(), String>;
    pub fn encode_canonical(&self) -> Result<Vec<u8>, String>;
    pub fn decode_canonical(bytes: &[u8]) -> Result<Self, String>;
    pub fn deterministic_fingerprint(&self) -> Result<String, String>;
    // Stage 2 vertical absorption (§4.3):
    pub fn validate_operators(&self) -> Result<(), String>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MineTaskAllocationPlan {
    pub planned_peak_bytes: u64,
}

/// Conservative checked upper bound across capture, checkpoint, GP search,
/// external checkpoint, and publication live stages. Fails if `planned_peak_bytes`
/// exceeds `request.max_task_allocation_bytes` or any checked `u64` arithmetic overflows.
pub fn mine_task_allocation_plan(
    request: &MineRunRequest,
    external_body_bytes: Option<usize>,
) -> Result<MineTaskAllocationPlan, String>;

pub struct MineGpExecutionDecl { /* 12 frozen fields: algorithm..seed */ }
pub enum MineSourcePlanDecl {
    Gp(MineGpExecutionDecl),
    ExternalModel(MineExternalRequestPlan),
}
pub struct MineExternalRequestPlan { /* 10 frozen fields */ }

pub enum MineScoreRejection {
    NoEligibleDates,
    EvaluationError,
    NonFiniteDatedRankIc,
    NotSelectedForValidation,
}
pub enum MineScoreEvidence {
    Measured { signed_mean_rank_ic: f64, measured_dates: u64 },
    Rejected { reason: MineScoreRejection },
}
impl MineScoreEvidence {
    pub fn signed_score(&self) -> Option<f64>;
}

pub enum MineEquivalenceDisposition { Distinct, CanonicalDuplicate, NumericEquivalent }
pub struct MineEquivalenceEvidence {
    pub disposition: MineEquivalenceDisposition,
    pub canonical_representative: String,
    pub numeric_representative: Option<String>,
    pub similarity: Option<f64>,
}

pub struct MineCandidateScore {
    pub expression: String,
    pub canonical_expression: String,
    pub provenance: SourceProvenance,
    pub generation: u64,
    pub ordinal: u64,
    pub train: MineScoreEvidence,
    pub validation: MineScoreEvidence,
    pub equivalence: MineEquivalenceEvidence,
    pub simplification: SimplifyDecl,
    pub direction: Option<FactorDirection>, // must remain None during discovery
    pub node_count: u64,                    // must be >= 1
}
impl MineCandidateScore {
    pub fn validate(&self) -> Result<(), String>;
}

pub struct MineExternalCompletionDecl { /* 6 frozen fields */ }
pub struct MineExternalSourceId {
    pub role: String,                // must equal "mine-source"
    pub payload_fingerprint: String, // matches source_batch.deterministic_fingerprint
}

pub struct MineRunRecord { /* 25 frozen fields */ }
impl MineRunRecord {
    pub fn recompute_fingerprint(&self) -> Result<String, String>;
    pub fn seal(self) -> Result<Self, String>;
    pub fn validate(&self) -> Result<(), String>;
    pub fn encode_canonical(&self) -> Result<Vec<u8>, String>;
    pub fn decode_canonical(bytes: &[u8]) -> Result<Self, String>;
}

pub struct MineExternalCandidateEvidence {
    pub ordinal: u64,
    pub expression: String,
    pub rationale: Option<String>,
    pub disposition: MineExternalCandidateDisposition,
}

pub struct MineExternalSourceBatch { /* 13 frozen fields */ }
impl MineExternalSourceBatch {
    pub fn recompute_fingerprint(&self) -> Result<String, String>;
    pub fn seal(self) -> Result<Self, String>;
    pub fn validate(&self) -> Result<(), String>;
    pub fn encode_canonical(&self) -> Result<Vec<u8>, String>;
    pub fn decode_canonical(bytes: &[u8]) -> Result<Self, String>;
    // Stage 2 vertical absorption (§4.3):
    pub fn completion_decl(&self) -> MineExternalCompletionDecl;
    pub fn source_id(&self) -> MineExternalSourceId;
}

#[allow(
    clippy::large_enum_variant,
    reason = "Preserves frozen canonical JSON wire representation and downstream pattern matches on MineExternalRequestState::Completed"
)]
pub enum MineExternalRequestState {
    Running,
    Completed { source_batch: MineExternalSourceBatch },
}

pub struct MineExternalRequestCheckpoint { /* 11 frozen fields */ }
impl MineExternalRequestCheckpoint {
    pub fn recompute_fingerprint(&self) -> Result<String, String>;
    pub fn seal(self) -> Result<Self, String>;
    pub fn validate(&self) -> Result<(), String>;
    pub fn encode_canonical(&self) -> Result<Vec<u8>, String>;
    pub fn decode_canonical(bytes: &[u8]) -> Result<Self, String>;
}

pub fn local_external_request_id(
    graph_id: &str,
    task_id: &str,
    execution_instance_id: &str,
    request_fingerprint: &str,
    provider: &str,
    endpoint: &str,
    model: &str,
) -> String;
```

**Mandatory Stage 1 Arithmetic & Validation Fixes (`records`)**:
1. **Checked `u64` Evaluation Total (`run.rs:844`)**: `MineRunRecord::validate` MUST compute:
   ```rust
   let total_evaluations = self
       .train_evaluations
       .checked_add(self.validation_evaluations)
       .ok_or_else(|| "MineRun evaluation count overflow".to_string())?;
   ```
   and verify `self.budget_used == total_evaluations && self.budget_used <= self.request.budget`. Unchecked `self.train_evaluations + self.validation_evaluations` is permanently forbidden.
2. **Checked `usize`/`u64` Conversions**: All `len() as u64` / `u64 as usize` conversions inside `mine_task_allocation_plan`, `MineExternalSourceBatch::validate`, and `search.rs` use `u64::try_from` / `usize::try_from` returning explicit overflow errors rather than truncating/wrapping casts.
3. **Strict Digest Checks**: `MineExternalRequestCheckpoint::validate` validates `execution_instance_id`, `request_fingerprint`, `local_request_id`, `plan.prompt_hash`, and `plan.request_body_fingerprint` via `hash::is_valid_digest` (L0a `is_valid_sha256_hex`) rather than length-only `len() == 64`.

### 4.3 Stage 2 Vertically Absorbed Functions (`Replace-Don't-Append`)

Every Stage 2 addition below replaces upstream copies in `alfars-lab` and `alfars-distributed` in the **same commit** (zero parallel stacks):

```rust
/// Group 1: Validates every operator in `self.operators` exists in `OperatorRegistry::platform()`.
/// Returns `Err(format!("unknown Expr operator {op:?}"))` on the first unknown operator.
impl MineRunRequest {
    pub fn validate_operators(&self) -> Result<(), String>;
}

/// Group 2a: Deterministic 64-bit GP seed from domain `"alfars.mine-gp-seed\0"` over
/// `(request_fingerprint, train_input_fingerprint, validation_input_fingerprint, cutoff_micros, generation)`,
/// parsing the leading 16 lowercase hex chars as big-endian `u64`.
pub fn derive_gp_seed(
    request_fingerprint: &str,
    train_input_fingerprint: &str,
    validation_input_fingerprint: &str,
    cutoff_micros: u64,
    generation: u64,
) -> Result<u64, MineError>;

/// Group 2b: Canonical execution fingerprint from domain `"alfars.mine-execution\0"` over
/// `(request_fingerprint, train_input_fingerprint, validation_input_fingerprint, cutoff_micros, generation, source_plan)`.
pub fn mine_execution_fingerprint(
    request_fingerprint: &str,
    train_input_fingerprint: &str,
    validation_input_fingerprint: &str,
    cutoff_micros: u64,
    generation: u64,
    source_plan: &MineSourcePlanDecl,
) -> Result<String, MineError>;

/// Group 2b: Canonical external completion and source-artifact descriptors built from a sealed batch.
impl MineExternalSourceBatch {
    #[must_use]
    pub fn completion_decl(&self) -> MineExternalCompletionDecl;
    #[must_use]
    pub fn source_id(&self) -> MineExternalSourceId;
}

/// Typed input struct for [`seal_mine_run_record`] (avoids `clippy::too_many_arguments`).
pub struct MineRunRecordAssembly {
    pub task_id: String,
    pub request: MineRunRequest,
    pub train_input_fingerprint: String,
    pub validation_input_fingerprint: String,
    pub cutoff_micros: u64,
    pub generation: u64,
    pub calendar_fingerprint: String,
    pub source_plan: MineSourcePlanDecl,
    pub source_completion: Option<MineExternalCompletionDecl>,
    pub source_artifact: Option<MineExternalSourceId>,
    pub candidates: Vec<MineCandidateScore>,
    pub recommendations: Vec<(String, f64)>,
    pub train_evaluations: u64,
    pub validation_evaluations: u64,
}

/// Group 2c: Assembles all derived domain digests (`request_fingerprint`, `execution_fingerprint`,
/// `input_fingerprint`, `cutoff_fingerprint`, `test_declaration_fingerprint`), checked
/// `budget_used = train_evaluations.checked_add(validation_evaluations)`, canonical empty
/// `PerturbationDecl`, `ProvenanceLog`, and returns a sealed, validated [`MineRunRecord`].
pub fn seal_mine_run_record(input: MineRunRecordAssembly) -> Result<MineRunRecord, MineError>;

/// Group 2d: Resolves each `(canonical_expression, signed_validation_score)` entry in
/// `recommendations` to the lexicographically smallest original `candidate.expression` in
/// `candidates` whose `canonical_expression` matches and whose `validation.signed_score()`
/// matches bit-identically (`v.to_bits() == score.to_bits()`).
///
/// Returns `Vec<(canonical_expression, original_expression, score)>` in recommendation order,
/// or `Err(MineError::Internal)` if any recommendation lacks a matching scored candidate.
pub fn resolve_recommended_expressions<'a>(
    candidates: &'a [MineCandidateScore],
    recommendations: &'a [(String, f64)],
) -> Result<Vec<(&'a str, &'a str, f64)>, MineError>;
```

### 4.4 Caller-First Audit (`records`)

| `pub` Symbol | Stage | Concrete Production Callers (`crate/file:line`) |
|---|---|---|
| `MinePhase` | 1 | `crates/alfars-lab/src/{scheduler.rs:64,2027,2149,2173,2196,2599,2606, local_mine.rs:18, local_mine_inputs.rs:6, local_mine_named_inputs.rs:10,24, mine_phase.rs}` |
| `MineRunRequest`, `MineRunSourceDecl`, `MineExternalModelDecl` | 1 | `crates/alfars-lab/src/{lib.rs:1359,1963, scheduler.rs:65, local_mine.rs:18, local_mine_named_records.rs:38}`, `crates/alfars-distributed/src/research.rs:18,3883`, `crates/alfars-py/src/mine.rs:274,297,302,319` |
| `MineTaskAllocationPlan`, `mine_task_allocation_plan` | 1 | `crates/alfars-mine/src/{distributed.rs, llm.rs, provider.rs}`, `crates/alfars-lab/src/{scheduler.rs:2370,2538, local_mine.rs:742}`, `crates/alfars-py/src/mine.rs` (Stage 3 `plan_mine_allocation`) |
| `MineGpExecutionDecl`, `MineSourcePlanDecl`, `MineExternalRequestPlan` | 1 | `crates/alfars-mine/src/{gp.rs, search.rs, distributed.rs, llm.rs}`, `crates/alfars-lab/src/scheduler.rs:65,2624–2637,2715,2744,3027,3064` |
| `MineScoreRejection`, `MineScoreEvidence`, `MineEquivalenceDisposition`, `MineEquivalenceEvidence`, `MineCandidateScore` | 1 | `crates/alfars-mine/src/{search.rs, distributed.rs}`, `crates/alfars-lab/src/{local_mine.rs:396, local_mine_named_records.rs:14,77}`, `crates/alfars-distributed/src/research.rs:3894–3901` |
| `MineExternalCompletionDecl`, `MineExternalSourceId`, `MineRunRecord` | 1 | `crates/alfars-lab/src/{lib.rs:235, scheduler.rs:64–65,2793,2801,2826,3051,3059,3084}`, `crates/alfars-distributed/src/research.rs:3861,5032,5159`, `crates/alfars-py/src/mine.rs:369` |
| `MineExternalCandidateEvidence`, `MineExternalSourceBatch`, `MineExternalRequestState`, `MineExternalRequestCheckpoint`, `local_external_request_id` | 1 | `crates/alfars-mine/src/{external.rs, llm.rs, provider.rs}`, `crates/alfars-lab/src/scheduler.rs:2952` |
| `MineRunRequest::validate_operators` | 2 | Replaces `preflight_mine_operator_request` (`crates/alfars-lab/src/scheduler.rs:1933–1946`) across `4` call sites: `scheduler.rs:2305,2503`, `local_mine.rs:735`, `local_mine_named_inputs.rs:58` (+ Stage 3 `alfars-py/src/mine.rs`) |
| `derive_gp_seed` | 2 | Replaces `3` copies: `crates/alfars-lab/src/scheduler.rs:2324–2335, 2611–2622, 2990–3001` |
| `mine_execution_fingerprint` | 2 | `crates/alfars-lab/src/scheduler.rs:2639–2649` (`MineInputCheckpoint` assembly) + intra-crate `seal_mine_run_record` |
| `MineExternalSourceBatch::{completion_decl, source_id}` | 2 | Replaces `2` duplicate struct builders: `crates/alfars-lab/src/scheduler.rs:2793–2804, 3051–3062` |
| `MineRunRecordAssembly`, `seal_mine_run_record` | 2 | Replaces `3` ~60-LOC assembly blocks: `crates/alfars-mine/src/distributed.rs:243–319`, `crates/alfars-lab/src/scheduler.rs:2821–2873`, `crates/alfars-lab/src/scheduler.rs:3079–3145` |
| `resolve_recommended_expressions` | 2 | Replaces `3` identical loops: `crates/alfars-distributed/src/research.rs:3893–3908`, `crates/alfars-lab/src/local_mine.rs:1373–1385`, `crates/alfars-lab/src/local_mine_named.rs:1003–1015` |

---

## 5. `evaluator` — Cached Panel Fitness Evaluation & Clean Correlation

`evaluator` (`crates/alfars-mine/src/evaluator.rs`, replacing `panel.rs`) depends strictly on `crate::error`, L0a `alfars_core::ids::DataVersion`, L0b `alfars_contracts::domain_ids::expr::FactorId`, clean core L1 `alfars_data::{ColumnSlice, Panel}`, clean core L2 `alfars_expr::{CheckedExpr, OperatorRegistry, eval::{EvalEngine, ExprInput, Participation, PreparedEvalRequest, lag_factor_panel_once}}`, and clean core L2 `alfars_diag::{rank_ic, pearson_corr_opt}`.

### 5.1 Public Contract

```rust
use std::sync::Arc;

use alfars_core::ids::DataVersion;
use alfars_data::{ColumnSlice, Panel};
use alfars_expr::CheckedExpr;
use alfars_expr::eval::Participation;
use serde::Serialize;

use crate::error::MineError;

/// Checked-expression fitness and pairwise similarity evaluator port.
pub trait CheckedFitnessEvaluator {
    fn fitness(&self, expr: &CheckedExpr) -> Result<f64, MineError>;

    fn fitness_batch(&self, exprs: &[CheckedExpr]) -> Result<Vec<f64>, MineError> {
        exprs.iter().map(|e| self.fitness(e)).collect()
    }

    fn fitness_evidence(&self, expr: &CheckedExpr) -> Result<(f64, usize), MineError> {
        let value = self.fitness(expr)?;
        Ok((value, usize::from(value.is_finite())))
    }

    fn fitness_evidence_batch(
        &self,
        exprs: &[CheckedExpr],
    ) -> Result<Vec<(f64, usize)>, MineError> {
        exprs.iter().map(|e| self.fitness_evidence(e)).collect()
    }

    fn numeric_similarity(
        &self,
        _left: &CheckedExpr,
        _right: &CheckedExpr,
    ) -> Result<Option<f64>, MineError> {
        Ok(None)
    }
}

/// Diagnostic physical cache telemetry (never consumes or refunds logical budget).
/// Unconditionally public — fixes the baseline cross-crate `#[cfg(test)]` visibility bug.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct PanelCacheStats {
    pub evaluated_panels: u64,
    pub cache_hits: u64,
    pub entries: usize,
    pub allocated_bytes: u64,
    pub max_bytes: u64,
}

/// Deterministic panel fitness evaluator backed by clean L2 `EvalEngine` + `lag_factor_panel_once`
/// + `alfars_diag::rank_ic` with an optional bounded FIFO canonical-expression cache.
pub struct PanelFitnessEvaluator { /* private fields: engine, operators, inputs, participation, returns, market, data_version, cache: RefCell<PanelCache>, evaluations: Cell<u64>, cache_hits: Cell<u64> */ }

impl PanelFitnessEvaluator {
    #[must_use]
    pub fn new(
        input: Panel,
        returns: Vec<ColumnSlice>,
        market: impl Into<String>,
        data_version: DataVersion,
    ) -> Self;

    /// Configures a bounded canonical-expression panel cache (drops prior cache before reserving).
    pub fn with_cache_budget(self, max_cache_bytes: u64) -> Result<Self, MineError>;

    /// Constructs a participation-masked panel evaluator with an explicit cache budget.
    /// Unconditionally public — fixes the baseline cross-crate `#[cfg(test)]` visibility bug
    /// with `crates/alfars-lab/src/scheduler.rs:1826`.
    pub fn new_with_participation(
        input: Panel,
        returns: Vec<ColumnSlice>,
        market: impl Into<String>,
        data_version: DataVersion,
        participation: Participation,
        max_cache_bytes: u64,
    ) -> Result<Self, MineError>;

    /// Evaluates (or serves from cache) the one-session lagged factor panel values.
    pub fn lagged_panel_values(
        &self,
        expression: &CheckedExpr,
    ) -> Result<Option<Arc<[Option<f64>]>>, MineError>;

    /// Returns physical cache hit/evaluation/allocation counters.
    /// Unconditionally public — fixes the baseline cross-crate `#[cfg(test)]` visibility bug
    /// with `crates/alfars-lab/src/local_mine_named_tests.rs:433–434` and serves Stage 3 `run_gp_mine`.
    #[must_use]
    pub fn cache_stats(&self) -> PanelCacheStats;

    #[must_use]
    pub fn data_version(&self) -> &DataVersion;
}

impl CheckedFitnessEvaluator for PanelFitnessEvaluator { /* ... */ }

/// Pairwise Pearson correlation over aligned optional lagged panel values.
/// Delegates directly to clean core L2 `alfars_diag::pearson_corr_opt`.
#[must_use]
pub fn correlation(left: &[Option<f64>], right: &[Option<f64>]) -> Option<f64> {
    alfars_diag::pearson_corr_opt(left, right)
}
```

### 5.2 Stage 1 Defects Closed, Pruning & Caller-First Audit (`evaluator`)

- **Cross-Crate `#[cfg(test)]` Visibility Bug Fixed**: Removing `#[cfg(test)]` from `PanelCacheStats`, `PanelFitnessEvaluator::new_with_participation`, `PanelFitnessEvaluator::cache_stats`, and the two `Cell<u64>` counters (`16` bytes total) ensures `crates/alfars-lab/src/scheduler.rs:1826` and `crates/alfars-lab/src/local_mine_named_tests.rs:433–434` compile across crate boundaries and lets Stage 3 `alfars.run_gp_mine` report `validation_cache_stats`.
- **Production `unreachable!` Removed (`panel.rs:243`)**: Internal `fn input(&self) -> Option<&Panel>` replaces `_ => unreachable!("PanelFitnessEvaluator owns one scalar Panel")` with zero overhead (returning `Err(MineError::Internal)` in `with_cache_budget` and `(f64::NAN, 0)` in `score_cells` on structural mismatch).
- **Pruned in Stage 1 (`0` external callers)**: Deprecated `FitnessEvaluator` trait (`lib.rs:801–818`), `impl FitnessEvaluator for PanelFitnessEvaluator` (`panel.rs:419–445`, eliminating both bare `#[allow(deprecated)]` attributes), private raw-`Expr` `score` / `lagged_values`, and zero-caller `PanelFitnessEvaluator::new_with_cache_budget` (`panel.rs:174–182`).
- **Dev-Dependency Diet**: Unit test `regression_input_panel` replaces `alfars_data::testkit::tick_contract()` (`panel.rs:556`) with a 4-line inline `DataContract` literal, removing `alfars-data[test-support]` from `[dev-dependencies]`.

| `pub` Symbol | Concrete Cross-File Production Callers (`crate/file:line`) |
|---|---|
| `CheckedFitnessEvaluator` | `crates/alfars-mine/src/{gp.rs, search.rs}`, `crates/alfars-lab/src/{local_mine_inputs.rs:148,153, local_mine_named_tests.rs:15}` |
| `PanelFitnessEvaluator::{new, with_cache_budget}` | `crates/alfars-mine/src/distributed.rs`, `crates/alfars-lab/src/{scheduler.rs:1815, local_mine.rs:1131,1134}`, `crates/alfars-py/src/mine.rs` (Stage 3 `run_gp_mine`) |
| `PanelFitnessEvaluator::new_with_participation` | `crates/alfars-lab/src/scheduler.rs:1826` (`named_mine_phase_evaluator_bound`) |
| `PanelFitnessEvaluator::lagged_panel_values` | `crates/alfars-mine/src/evaluator.rs` (`numeric_similarity`), `crates/alfars-lab/src/local_mine_named_tests.rs:275,351,411–413` |
| `PanelCacheStats`, `PanelFitnessEvaluator::cache_stats` | `crates/alfars-py/src/mine.rs` (Stage 3 `run_gp_mine`), `crates/alfars-lab/src/local_mine_named_tests.rs:433–434`, `crates/alfars-mine/tests/public_api_contract.rs` |
| `PanelFitnessEvaluator::data_version` | Preserved existing `pub fn` (`panel.rs:259`), verified in `crates/alfars-mine/tests/public_api_contract.rs` |
| `correlation` | Preserved existing `pub fn` (`panel.rs:415`), called by `numeric_similarity` and `crates/alfars-mine/tests/public_api_contract.rs` |

---

## 6. `gp` — Deterministic `xorshift64*` Genetic Programming Evolution

`gp` (`crates/alfars-mine/src/gp.rs`) depends strictly on `crate::{error, grammar, records, evaluator}`, L0a `alfars_core::time::Timestamp`, and clean core L2 `alfars_expr::{CheckedExpr, Expr, Literal, OperatorContract, OperatorRegistry, ast::{MAX_PROGRAM_DEPTH, MAX_PROGRAM_EDGES, MAX_PROGRAM_NODES, split_field}, parser::parse_checked_expression}`. Deleting `source.rs` and dead `ExprSource` / `SourceStateInner` permanently eliminates the `gp ↔ source` mutual import cycle.

### 6.1 Public Contract

```rust
use alfars_expr::CheckedExpr;

use crate::error::MineError;
use crate::evaluator::CheckedFitnessEvaluator;
use crate::grammar::CandidateExpr;
use crate::records::{MineGpExecutionDecl, MineRunRequest};

/// Deterministic `xorshift64*` PRNG (bit-pinned: `x ^= x >> 12; x ^= x << 25; x ^= x >> 27; x.wrapping_mul(0x2545F4914F6CDD1D)`).
#[must_use]
pub fn xorshift64(state: &mut u64) -> u64;

#[derive(Debug, Clone, PartialEq)]
pub struct GpSourceConfig {
    pub population_size: usize,
    pub max_generations: usize,
    pub operators: Vec<String>,
    pub terminals: Vec<String>,
    pub max_depth: usize,
    pub tournament_size: usize,
    pub elitism: usize,
    pub crossover_rate: f64,
    pub mutation_rate: f64,
    pub seed: Option<u64>,
    pub stall_generations: usize,
}
impl Default for GpSourceConfig { /* population=50, generations=20, max_depth=6, tournament=3, elitism=2, crossover=0.8, mutation=0.2, stall=5 */ }

/// Single GP population member owning its rendered source, AST, and scalar train fitness.
#[derive(Debug, Clone, PartialEq)]
pub struct Individual { /* private fields: expression: String, tree: Expr, fitness: f64 */ }

/// Deterministic evolutionary expression generator (ramped half-and-half init,
/// elitism + tournament selection, depth-bounded subtree crossover, 3-mode mutation,
/// canonical stall termination).
pub struct GpSource { /* private fields */ }

impl GpSource {
    /// Rejects `population_size == 0 || population_size > 64`, `max_depth < 1`,
    /// empty `operators`/`terminals`, `tournament_size == 0`, `elitism >= population_size`,
    /// rates outside `[0.0, 1.0]` (or NaN), or any operator absent from `OperatorRegistry::platform()`.
    pub fn new(
        task_id: String,
        config: GpSourceConfig,
        seed: u64,
        evaluator: Box<dyn CheckedFitnessEvaluator>,
    ) -> Result<Self, MineError>;

    /// Evaluates the current generation, emits `CandidateExpr` batch with metadata
    /// (`generation`, `signed_train_rank_ic`, `measured_dates`), updates canonical stall counter,
    /// and evolves the next generation (returns empty `Vec` once exhausted).
    pub fn next_generation(&mut self) -> Result<Vec<CandidateExpr>, MineError>;

    /// Delegates pairwise numeric similarity to the owned train evaluator.
    pub fn numeric_similarity(
        &self,
        left: &CheckedExpr,
        right: &CheckedExpr,
    ) -> Result<Option<f64>, MineError>;

    /// Crate-internal evaluator borrow enabling `search::run_gp_search` to share the single
    /// `search::finalize_candidates` pass without copy-pasting finalization logic.
    pub(crate) fn evaluator(&self) -> &dyn CheckedFitnessEvaluator;
}

/// Derives the frozen canonical GP hyperparameter declaration for `(request, seed)`.
///
/// Uses `population = 50.min(budget / 2)` (erroring with `MineError::BudgetExceeded` if `< 2`),
/// `generations = ((budget - population) / population).max(1)`, `max_depth = MAX_MINE_EXPR_DEPTH as u64` (`6`),
/// `tournament_size = 3`, `elitism = 2.min(population - 1)`, `crossover_rate = 0.8`,
/// `mutation_rate = 0.2`, `stall_generations = 5`, `algorithm = "alfars-gp-deterministic"`.
pub fn gp_execution_decl(
    request: &MineRunRequest,
    seed: u64,
) -> Result<MineGpExecutionDecl, MineError>;
```

### 6.2 Stage 1 Panic-Safety & Cycle Elimination (`gp`)

1. **Zero Production `.expect()` (`3/3` eliminated in `gp.rs`)**:
   - `gp.rs:291` (`registry.resolve(&name).expect(...)`) → `.ok_or(MineError::Internal)?`.
   - `gp.rs:368` (`values.pop().expect(...)`) → `.ok_or(MineError::Internal)?`.
   - `gp.rs:383` (`values.pop().expect(...)`) → `.ok_or(MineError::Internal)?`.
2. **Bit-Identical Evolution Preserved**: Ramped half-and-half alternating full/grow (`attempt % 2 == 0`), `xorshift64*` consumption order, atomic `Expr::Let` path collection (`collect_paths`), point/subtree/window (`clamp(2, 120)`) mutation, and canonical stall tracking remain 100% bit-identical to baseline `gp.rs`.
3. **Caller-First Audit (`gp`)**:
   - `GpSource`, `GpSource::new`, `GpSource::next_generation`, `GpSource::evaluator`, `GpSourceConfig`, `Individual`: cross-file production caller `crates/alfars-mine/src/search.rs` (`run_gp_search`).
   - `gp_execution_decl`: `crates/alfars-mine/src/{search.rs, distributed.rs}`, `crates/alfars-lab/src/scheduler.rs:66,2625,3012`, `crates/alfars-py/src/mine.rs` (Stage 3 `plan_mine_allocation`).
   - `xorshift64`: preserved existing `pub fn` (`gp.rs:73`), verified against the stdlib-only oracle in `crates/alfars-mine/tests/public_api_contract.rs`.

---

## 7. `search` — Unified Search Execution & Single `finalize_candidates`

`search` (`crates/alfars-mine/src/search.rs`, replacing `execution.rs`) depends strictly on `crate::{error, grammar, records, evaluator, gp}` and clean core L2 `alfars_expr::{CheckedExpr, OperatorRegistry, parse_checked_expression}`.

### 7.1 Public Contract

```rust
use crate::error::MineError;
use crate::evaluator::CheckedFitnessEvaluator;
use crate::grammar::CandidateExpr;
use crate::records::{MineCandidateScore, MineGpExecutionDecl, MineRunRequest};

/// Output of deterministic GP search over train and validation evaluators.
/// Cleanly re-exported at crate root (fixes baseline `unreachable_pub` #1).
#[derive(Debug, Clone, PartialEq)]
pub struct GpSearchResult {
    pub declaration: MineGpExecutionDecl,
    pub candidates: Vec<MineCandidateScore>,
    pub recommendations: Vec<(String, f64)>,
    pub train_evaluations: u64,
    pub validation_evaluations: u64,
}

/// Output of external-candidate evaluation and equivalence filtering.
/// Cleanly re-exported at crate root (fixes baseline `unreachable_pub` #2).
#[derive(Debug, Clone, PartialEq)]
pub struct ExternalSearchResult {
    pub candidates: Vec<MineCandidateScore>,
    pub recommendations: Vec<(String, f64)>,
    pub train_evaluations: u64,
    pub validation_evaluations: u64,
}

/// Runs deterministic GP evolution (`GpSource`), deduplicates candidates via
/// canonical and `|corr| >= 0.95` numeric clustering, scores up to `population`
/// top train candidates on `validation`, and ranks recommendations.
pub fn run_gp_search(
    task_id: &str,
    request: &MineRunRequest,
    seed: u64,
    train: Box<dyn CheckedFitnessEvaluator>,
    validation: &dyn CheckedFitnessEvaluator,
) -> Result<GpSearchResult, MineError>;

/// Evaluates externally supplied candidates against `train`, gates every expression
/// through `grammar::validate_checked_grammar`, deduplicates via the shared
/// `finalize_candidates` pass, and scores up to `min(50, budget/2, budget - train_evaluations)`
/// distinct candidates on `validation`.
pub fn run_external_search(
    request: &MineRunRequest,
    candidates: Vec<CandidateExpr>,
    train: &dyn CheckedFitnessEvaluator,
    validation: &dyn CheckedFitnessEvaluator,
) -> Result<ExternalSearchResult, MineError>;
```

### 7.2 Single Deduplicated `finalize_candidates` Pipeline (Collapsing `125`-Line Copy-Paste)

Both `run_gp_search` (passing `source.evaluator()`, `validation_limit = population`) and `run_external_search` (passing `train`, `validation_limit = population.min(remaining)`) MUST delegate to one private helper `fn finalize_candidates(mut drafts: Vec<CandidateDraft>, similarity: &dyn CheckedFitnessEvaluator, validation: &dyn CheckedFitnessEvaluator, validation_limit: usize) -> Result<(Vec<MineCandidateScore>, Vec<(String, f64)>, u64), MineError>`:

1. **Canonical Deduplication**: First draft with a given `canonical` expression enters `unique` as `Distinct`; later drafts with the same `canonical` are marked `CanonicalDuplicate` referencing that canonical string.
2. **Pairwise Numeric Equivalence (`|corr| >= 0.95`)**: Sort `unique` lexicographically by `canonical`; for each index, scan previously admitted `numeric_representatives` in deterministic order calling `similarity.numeric_similarity(&rep.tree, &cand.tree)?`. First representative with `sim.abs() >= 0.95` marks the draft `NumericEquivalent { numeric_representative: Some(rep.canonical), similarity: Some(sim) }`; otherwise push index into `numeric_representatives`.
3. **Validation Selection**: Filter `numeric_representatives` having `MineScoreEvidence::Measured` on train; sort descending by `|signed_mean_rank_ic|` (`total_cmp`) with ascending `canonical` tie-breaker; truncate to `validation_limit`; evaluate each selected tree via `validation.fitness_evidence(&tree)?`. Unselected drafts receive `MineScoreEvidence::Rejected { reason: MineScoreRejection::NotSelectedForValidation }`.
4. **Recommendation Ranking**: Filter finalized `MineCandidateScore` rows with `disposition == Distinct` and `validation` `Measured`; sort `(canonical_expression, signed_score)` descending by `|signed_score|` (`total_cmp`) with ascending `canonical_expression` tie-breaker.

- **Grammar Hardening in `run_external_search`**: Every parsed `CheckedExpr` in `run_external_search` is checked via `crate::grammar::validate_checked_grammar(&tree, &request.operators, &request.fields, Some(MAX_MINE_EXPR_DEPTH)).map_err(|_| MineError::Internal)?`, ensuring direct callers cannot bypass grammar admission.
- **Checked Conversions**: All `u64 ↔ usize` conversions use `usize::try_from` / `u64::try_from` (mapping overflow to `MineError::BudgetExceeded`).
- **Caller-First Audit (`search`)**:
  - `GpSearchResult`, `run_gp_search`: `crates/alfars-mine/src/distributed.rs`, `crates/alfars-lab/src/{scheduler.rs:67,2716,3015, local_mine.rs:1172, local_mine_named.rs:887}`, `crates/alfars-py/src/mine.rs` (Stage 3 `run_gp_mine`).
  - `ExternalSearchResult`, `run_external_search`: `crates/alfars-lab/src/{scheduler.rs:66,2783,3048, local_mine.rs:1157, local_mine_named.rs:872}`.

---

## 8. `distributed` — Legacy-Free Distributed Worker Discovery

`distributed` (`crates/alfars-mine/src/distributed.rs`) depends strictly on `crate::{error, hash, grammar, records, evaluator, gp, search}`, L0a `alfars_core::time::Timestamp`, clean core L1 `alfars_data::{ColumnSlice, Panel}`, `serde`, and `serde_json`. It imports **zero `alfars_data::legacy::research::*`** types (executing **Legacy Exit #4**).

### 8.1 Public Contract

```rust
use alfars_data::{ColumnSlice, Panel};
use serde::{Deserialize, Serialize};

use crate::error::MineError;
use crate::records::{MineRunRecord, MineRunRequest};

/// Clean, legacy-free phase input carrier for distributed worker discovery
/// (replaces `&alfars_data::legacy::research::MiningTaskDataView`, ADR-019 Legacy Exit #4).
pub struct PortableMiningPhase {
    pub panel: Panel,
    pub returns: Vec<ColumnSlice>,
    pub input_fingerprint: String,
    pub cutoff_micros: u64,
    pub generation: u64,
    pub calendar_fingerprint: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DistributedMineDiscoveryPayload {
    pub format_version: u16,
    pub request: MineRunRequest,
    pub request_ordinal: u32,
    pub task_fingerprint: String,
    pub deterministic_seed: u64,
    pub max_task_allocation_bytes: usize,
}
impl DistributedMineDiscoveryPayload {
    pub fn validate(&self) -> Result<(), MineError>;
    pub fn encode_canonical(&self) -> Result<Vec<u8>, MineError>;
    pub fn decode_canonical(bytes: &[u8]) -> Result<Self, MineError>;
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DistributedMineCheckpoint {
    pub format_version: u16,
    pub task_fingerprint: String,
    pub request_fingerprint: String,
    pub deterministic_seed: u64,
    pub sequence: u64,
}
impl DistributedMineCheckpoint {
    pub fn started(payload: &DistributedMineDiscoveryPayload) -> Result<Self, MineError>;
    pub fn encode_canonical(&self) -> Result<Vec<u8>, MineError>;
    pub fn decode_canonical(bytes: &[u8]) -> Result<Self, MineError>;
}

/// Verifies that a returned `MineRunRecord` satisfies every distributed discovery contract
/// invariant against `payload` (GP plan parity, provenance format `gp-<task_fp>-<gen>-<local>`,
/// empty perturbation, cutoff alignment, and `record.validate()`).
pub fn validate_distributed_mine_result(
    payload: &DistributedMineDiscoveryPayload,
    record: &MineRunRecord,
) -> Result<(), MineError>;

/// Stateless zero-field unit struct hosting distributed discovery execution entrypoints.
/// Dead v0 stateful fields (`expr_registry`, `evaluator`, `sources`, `tasks`) and methods
/// (`new`, `run`, `resume`, `land`, `run_from`) are deleted in Stage 1.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MineEngine;

impl MineEngine {
    pub fn execute_distributed_task(
        payload: &DistributedMineDiscoveryPayload,
        train: PortableMiningPhase,
        validation: PortableMiningPhase,
    ) -> Result<MineRunRecord, MineError>;

    pub fn resume_distributed_task(
        payload: &DistributedMineDiscoveryPayload,
        checkpoint: &DistributedMineCheckpoint,
        train: PortableMiningPhase,
        validation: PortableMiningPhase,
    ) -> Result<MineRunRecord, MineError>;
}
```

### 8.2 Sole Caller Adapter (`crates/alfars-distributed/src/research.rs:1440–1456`)

At the sole external caller (`crates/alfars-distributed/src/research.rs:1440–1456`), a `~12`-line adapter extracts train and validation phases from `MiningTaskDataView` directly into clean `alfars_mine::PortableMiningPhase`:

1. Verify `data.permitted_date_image_count() == 2` (failing closed with `DistributedResearchErrorCode::InvalidResult` otherwise, matching baseline `distributed.rs:184`).
2. Extract `train_view = data.portable_phase(MiningDateImageRole::Train, payload.request.train, &payload.request.fields)` and `val_view = data.portable_phase(MiningDateImageRole::Validation, payload.request.validation, &payload.request.fields)` (mapping `DataError::ResourceLimit` to `DistributedResearchErrorCode::ResourceLimit` and other errors to `DistributedResearchErrorCode::InvalidResult`).
3. Convert each `MiningPortablePhase` into `alfars_mine::PortableMiningPhase { panel, returns, input_fingerprint, cutoff_micros, generation, calendar_fingerprint }` and invoke `MineEngine::resume_distributed_task(&payload, &restored, train, validation)` or `MineEngine::execute_distributed_task(&payload, train, validation)`.

Inside `MineEngine::execute_distributed_task`:
- Validates `payload.validate()?`, `mine_task_allocation_plan(&payload.request, None)` (`BudgetExceeded`), `matches!(payload.request.source, MineRunSourceDecl::Gp)`, non-empty `train.input_fingerprint` / `validation.input_fingerprint` / `train.calendar_fingerprint`, and alignment `train.cutoff_micros == validation.cutoff_micros && train.generation == validation.generation && train.calendar_fingerprint == validation.calendar_fingerprint`.
- Builds `PanelFitnessEvaluator::new` for `train` and `validation`, runs `search::run_gp_search`, verifies `search.declaration == expected_plan`, seals the resulting `MineRunRecord` (Stage 1 via `hash::sha256_domain_json`; Stage 2 via `records::seal_mine_run_record`), and verifies `validate_distributed_mine_result(payload, &record)?`.
- Validates `task_fingerprint` and `request_fingerprint` in `DistributedMineDiscoveryPayload` and `DistributedMineCheckpoint` via `hash::is_valid_digest` (L0a `is_valid_sha256_hex`).

### 8.3 Caller-First Audit (`distributed`)

| `pub` Symbol | Concrete Cross-File Production Callers (`crate/file:line`) |
|---|---|
| `PortableMiningPhase` | `crates/alfars-distributed/src/research.rs:1440–1452` (Stage 1 adapter) |
| `DistributedMineDiscoveryPayload` | `crates/alfars-distributed/src/research.rs:1400,1538,1574,1580,3323` |
| `DistributedMineCheckpoint` | `crates/alfars-distributed/src/research.rs:1428,1442,4859,4868` |
| `validate_distributed_mine_result` | `crates/alfars-distributed/src/research.rs:3867,5041,5173` |
| `MineEngine::{execute_distributed_task, resume_distributed_task}` | `crates/alfars-distributed/src/research.rs:1448,1450` |

---

## 9. `lib.rs` Facade, Stage 1 Deletion/Policy/Ratchet Manifest & Offline CI

### 9.1 Crate Root Attributes & Thin Explicit Facade (`crates/alfars-mine/src/lib.rs`)

Locked as the **18th / 21** `#![forbid(unsafe_code)]` crate and **14th / 21** (**3rd L3 crate**) in `tools/policy.toml [strict_lint_ratchet]`:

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

pub mod distributed;
pub mod error;
pub mod evaluator;
pub(crate) mod external;
pub mod gp;
pub mod grammar;
pub(crate) mod hash;
pub mod llm;
pub mod provider;
pub mod records;
pub mod search;
```

- **Strict Structural Guarantees**:
  - Exactly **`12` `src/` files** (`lib.rs` + 11 flat `.rs` modules): `0` `mod.rs`, `0` `#[path]`, `0` `pub use *`, `0` `legacy/` modules, `0` internal cycles.
  - Explicit named crate-root `pub use` re-exports preserve all active root-level caller paths (`MineError`, `MineEngine`, `PortableMiningPhase`, `DistributedMineDiscoveryPayload`, `DistributedMineCheckpoint`, `validate_distributed_mine_result`, `CheckedFitnessEvaluator`, `PanelFitnessEvaluator`, `PanelCacheStats`, `correlation`, `GpSource`, `GpSourceConfig`, `gp_execution_decl`, `GpSearchResult`, `ExternalSearchResult`, `run_gp_search`, `run_external_search`, `MAX_MINE_EXPR_DEPTH`, `validate_checked_grammar`, `classify_candidate`, `CandidateExpr`, `SourceKind`, `SourceProvenance`, `PerturbationDecl`, `PerturbationSpec`, `SimplifyDecl`, `ProvenanceLog`, `MineExternalCandidateDisposition`, `MineExternalCandidateRejection`, `MinePhase`, `MineRunRequest`, `MineRunRecord`, `MineCandidateScore`, `MineRunSourceDecl`, `MineExternalModelDecl`, `MineSourcePlanDecl`, `MineTaskAllocationPlan`, `MineGpExecutionDecl`, `MineExternalRequestPlan`, `MineScoreEvidence`, `MineScoreRejection`, `MineEquivalenceDisposition`, `MineEquivalenceEvidence`, `MineExternalCompletionDecl`, `MineExternalSourceId`, `MineExternalSourceBatch`, `MineExternalRequestState`, `MineExternalRequestCheckpoint`, `MineExternalCandidateEvidence`, `mine_task_allocation_plan`, `local_external_request_id`, `MineProviderProfileV2`, `MineProviderThinking`, `MineProviderTransport`, `ProviderSourceBatchV2`, plus Stage 2 `derive_gp_seed`, `mine_execution_fingerprint`, `MineRunRecordAssembly`, `seal_mine_run_record`, `resolve_recommended_expressions`, `MineProviderSelection`).

### 9.2 Stage 1 Complete Deletion, Relocation, Manifest & Policy Manifest

| Target | Stage 1 Action | Verification Basis |
|---|---|---|
| Dead v0 engine & admission cluster (`MineEngine::{new,run,resume,land,run_from}` + 4 fields, `require_mine_admission`, `MineAdmissionEvidence`, `MineCandidateDeclaration`, `derive_mine_declaration`, `mine_source_declaration_fingerprint`, `MineTask`, `MineTarget`, `MineOutput`, `CandidateResult`, `ThreeWindowDecl`, `MineFingerprint`, `RollingMineRule`, `ResourceBudget`, `MultiObjectiveFitness`, `Complexity`, `CostRecalc`, `MineCheckpoint`, `FitnessMetric`, `FitnessDecl`, `PenaltyDecl`, `PenaltyKind`, `SnapshotBinding`, `LandingDecl`, `FactorContractId`, `EquivalenceCheck`, `FactorPool` [buggy `try_admit`], `PoolEntry`, `AdmissionResult`, `PoolGateDecl`, `MetaLearningAnalyzer`, `MetaLearningModel`, `CandidateLogEntry`, `MineRecommendations`, `fingerprint_of`, `three_window_cutoff_check`, `ExprSourceConfig`, `ExternalModelSourceConfig`, `ExprSource`, `SourceCtx`, `SourceState`, `SourceStateInner`, `ManualSource`, `ExternalModelSource`, `LlmRequest`, `LlmCandidate`, `LlmProviderError`, `ExternalCandidateProvider`, `ExprGrammar`, `CheckedMineCandidate`, `check_candidate_expression`, `validate_against_grammar`, deprecated `FitnessEvaluator`, `PanelFitnessEvaluator::new_with_cache_budget`) | **Direct-Delete** (`~1,600+` LOC; deletes `source.rs`) | `0` external production callers workspace-wide (note: stale uncompiled `#[cfg(test)]` test `crates/alfars-lab/src/factor_research.rs:351–355` already references nonexistent pre-workspace `include_str!("../mine/tests.rs")` + `require_mine_admission`; remove or update that stale test anchor if encountered when running `alfars-lab --lib`) |
| Dead unsafe CUDA file `crates/alfars-mine/src/gpu_similarity.rs` (`464` LOC) + `[features] gpu = ["dep:cudarc"]` | **Direct-Delete** + remove `"alfars-mine/gpu"` from `crates/alfars-lab/Cargo.toml:11` | `#[cfg(all(feature = "gpu", test))]` with `0` callers workspace-wide; unlocks `#![forbid(unsafe_code)]` (`18/21`) and isolates `cudarc` strictly to `["alfars-executor"]` |
| `MinePhaseInputRecord` + `MineInputCheckpoint` (`run.rs:465–701`) | **Relocate** → `crates/alfars-lab/src/mine_phase.rs` | `0` internal `alfars-mine` callers; sole consumer of `alfars_diag::legacy::factor_evidence` |
| `source::simple_hash` (`source.rs:262–269`) | **Relocate** → `crates/alfars-lab` (`pub(crate) fn simple_hash`, panic-free) | `0` active `alfars-mine` callers; `28` non-mining sites across `11` `alfars-lab` modules |
| Standalone `#[path]` test files (`provider_tests.rs`, `provider_v1_witness.rs`) + monolithic `tests.rs` | **Inline / Distribute** into owning module `#[cfg(test)] mod tests` + external `crates/alfars-mine/tests/public_api_contract.rs` | Eliminates `2` `#[path]` attributes; yields clean 12-file `src/` + offline contract suite |
| `crates/alfars-mine/Cargo.toml` (`20/4 → 10/1`) | **Remove `10` prod + `3` dev deps**: `ndarray`, `rand`, `rayon`, `tokio`, `cudarc`, `alfars-audit`, `alfars-warehouse`, `zeroize`, `sha2`, `chrono`; dev `alfars-data[test-support]`, `approx`, `proptest` | Half-manifest diet; L3 Depth-0 leaf |
| `tools/policy.toml` | Remove `"alfars-mine"` from `heavy_deps.cudarc` (`→ ["alfars-executor"]`), `heavy_deps.zeroize` (`3 → 2`), all `4` `legacy_quarantine` allowlists (`alfars_data::legacy::research`, `alfars_expr::legacy::{factor_warehouse, registry}`, `alfars_diag::legacy::factor_evidence`), and `unsafe_audit.allowed_files` (`gpu_similarity.rs`, `4 → 3`); add `"crates/alfars-mine/src/lib.rs"` to `unsafe_audit.forbid_crates` (`18/21`) and `strict_lint_ratchet.crates` (`14/21`) | Enforces 4-of-4 legacy exit, Depth-0 hygiene, `#![forbid(unsafe_code)]`, and 7/7 lint ratchet |
| `py-alfars/tests/test_policy_guard.py` | Update lines `141–150` & `222–227` (remove `"alfars-mine"`); add assertions for `cudarc`, `zeroize`, `forbid_crates`, `strict_lint_ratchet`, and `0/4` legacy quarantine for `alfars-mine` | Keeps policy guard test suite in lockstep with `tools/policy.toml` |
| Stale CI test blockers (`tests.rs:1795–1796`, `provider_tests.rs:273,281`) | Fix `include_str!` paths (`../../alfars-py/src/mine.rs`, `../../../py-alfars/alfars/__init__.pyi`); fix `current_exe()` filter to `"provider::tests::local_mine_provider_environment_precedence"` with `"1 passed"` assertion and Unix `0o600` temp `.env` permissions | Restores `75+` offline `--lib` unit tests |
| `Makefile` (`test-rust`) & `.github/workflows/ci.yml` | Add `-p alfars-mine` to both `--lib` and `--test '*'` cargo test invocations | Wires offline unit & `tests/public_api_contract.rs` suites permanently into CI |

---

## 10. Stage 3 Python Core Surface, Audited Binding Repairs & Stdlib-Only Oracle

Stage 3 adds three stateless Python core mining entrypoints in `crates/alfars-py/src/mine.rs`, repairs all `9` audited PyO3 mining classes across `crates/alfars-py/src/{mine.rs, ns/mine.rs, ns/cluster.rs}` and `py-alfars/alfars/__init__.pyi`, maintains strict **three-place synchronization** across `crates/alfars-py/src/lib.rs`, `py-alfars/alfars/__init__.py`, and `py-alfars/alfars/__init__.pyi` (enforced by `py-alfars/tests/test_lib_surface.py`), and adds an independent stdlib-only reference oracle + CI-gated Python test suite.

### 10.1 New Stateless Python Core Entrypoints (`crates/alfars-py/src/mine.rs`)

#### 1. `alfars.validate_mine_grammar`

```python
def validate_mine_grammar(
    expression: str,
    operators: Sequence[str],
    fields: Sequence[str],
    *,
    max_depth: int = 6,
) -> dict[str, Any]: ...
```

- **Input Validation**:
  - `expression`: must be `str` (`TypeError` otherwise).
  - `operators`, `fields`: must be non-empty sequences of unique, trimmed-non-empty `str` (explicitly rejecting bare `str`/`bytes` with `TypeError`; empty/whitespace/duplicate entries or unknown platform operators via `OperatorRegistry::platform().resolve` raise `ValueError`).
  - `max_depth`: validated via `positive_usize_arg("max_depth", max_depth)` (rejects `bool`, `<= 0`, non-`int` with `ValueError`).
- **Behavior**: Calls `alfars_mine::grammar::classify_candidate(expression, &operators, &fields, max_depth, &registry)`. When accepted, re-uses the parsed `CheckedExpr` to compute exact structural telemetry (`unique_nodes`, `maximum_depth`, sorted unique operator names from `operator_construction_closure()`, sorted unique bare field names from `referenced_fields()`).
- **Return Dict Schema**:
  - `"admitted": bool`
  - `"canonical_expression": str | None`
  - `"rejection_reason": Literal["parse_error", "operator_not_allowed", "field_not_allowed", "complexity_limit_exceeded", "canonicalization_error"] | None`
  - `"node_count": int | None`
  - `"depth": int | None`
  - `"operators_used": list[str]`
  - `"fields_used": list[str]`

#### 2. `alfars.plan_mine_allocation`

```python
def plan_mine_allocation(
    config: MineConfig,
    *,
    external_body_bytes: int | None = None,
) -> dict[str, Any]: ...
```

- **Input Validation**:
  - `config`: `MineConfig` (`TypeError` otherwise).
  - `external_body_bytes`: when not `None`, validated via `nonnegative_u64_arg` + `usize::try_from` (rejects `bool`, negative ints with `ValueError`; platform width overflow with `MemoryError`).
  - Calls `config.inner.validate_operators()` (`ValueError` on unknown platform operator) and `alfars_mine::mine_task_allocation_plan(&config.inner, external_body_bytes)` (budget exceeded / overflow → `MemoryError`; invalid request → `ValueError`).
  - When `config.inner.source == MineRunSourceDecl::Gp`, also calls `alfars_mine::gp_execution_decl(&config.inner, 0)` to expose planned GP width/depth.
- **Return Dict Schema**:
  - `"planned_peak_bytes": int`
  - `"max_task_allocation_bytes": int`
  - `"headroom_bytes": int` (`max_task_allocation_bytes - planned_peak_bytes`)
  - `"budget": int`
  - `"source": Literal["gp", "external_model"]`
  - `"request_fingerprint": str` (64 lowercase hex)
  - `"gp_population_size": int | None`
  - `"gp_max_generations": int | None`

#### 3. `alfars.run_gp_mine`

```python
def run_gp_mine(
    train_fields: Mapping[str, Sequence[Sequence[float]]],
    train_returns: Sequence[Sequence[float]],
    validation_fields: Mapping[str, Sequence[Sequence[float]]],
    validation_returns: Sequence[Sequence[float]],
    operators: Sequence[str],
    *,
    budget: int = 20,
    seed: int = 1,
    max_cache_bytes: int = 0,
    max_task_allocation_bytes: int = 67_108_864,
    task_id: str = "py-gp-mine",
) -> dict[str, Any]: ...
```

- **Input Validation**:
  - `train_fields` & `validation_fields`: non-empty mappings with identical field key sets (`str`, trimmed non-empty); each value is a 2D numeric matrix of shape `(T_train, N)` / `(T_val, N)` with `T_train >= 2`, `T_val >= 2`, `N >= 2` (identical `N` across train and validation; rejects `str`/`bytes` with `TypeError`, ragged or mismatched shapes / `bool` cells with `ValueError`; `NaN` maps to `MissingReason::Unavailable`, `±inf` raises `ValueError`).
  - `train_returns` & `validation_returns`: 2D numeric matrices matching `(T_train, N)` and `(T_val, N)`.
  - `operators`: non-empty unique sequence of valid platform operator names (`MineRunRequest::validate_operators`).
  - `budget`: `positive_u64_arg` in `6..=4096`; `seed`: `nonnegative_u64_arg`; `max_cache_bytes`: `nonnegative_u64_arg`; `max_task_allocation_bytes`: `positive_u64_arg`; `task_id`: trimmed non-empty `str`.
- **Behavior (100% Clean Core — Zero Disk I/O, Zero Legacy)**:
  - Builds contiguous non-overlapping synthetic civil date axes (`1..=T_train`, `T_train+1..=T_train+T_val`), clean core L1 `Panel` + `Vec<ColumnSlice>` returns, and two `PanelFitnessEvaluator` instances configured via `with_cache_budget(max_cache_bytes)`.
  - Invokes `alfars_mine::run_gp_search(&task_id, &request, seed, Box::new(train_eval), &val_eval)`, mapping `MineError::BudgetExceeded` → `MemoryError` and `MineError::Internal` → `AlfarsError`.
- **Return Dict Schema**:
  - `"declaration": dict[str, Any]` (full `MineGpExecutionDecl`)
  - `"candidates": list[dict[str, Any]]` (serialized `MineCandidateScore` rows)
  - `"recommendations": list[tuple[str, float]]`
  - `"train_evaluations": int`
  - `"validation_evaluations": int`
  - `"validation_cache_stats": dict[str, int]` (from `val_eval.cache_stats()`: `evaluated_panels`, `cache_hits`, `entries`, `allocated_bytes`, `max_bytes`).

### 10.2 Audited PyO3 Mining Class & `.pyi` Repairs (All `9` Classes)

| File & Class | Verified Baseline Defect | Stage 3 Repair |
|---|---|---|
| `mine.rs` · `MineProviderSelection` | Missing `__repr__` & docstring; raw `PathBuf` without `expand_tilde`; accepts empty/whitespace `config_path` or `profile_name` | Add docstring + `__repr__`; apply `expand_tilde(config_path)` before UTF-8 check; reject empty/whitespace `config_path` or `profile_name` with `PyValueError` |
| `mine.rs` · `MineWorkflowDiscoveryRequest` | Missing `__repr__` & docstring | Add docstring + `__repr__` |
| `mine.rs` · `MineWorkflowRequest` | Missing `__repr__` & docstring; `from_file` omits `expand_tilde`; `.pyi` `to_dict(self) -> dict` | Add docstring + `__repr__`; apply `expand_tilde(path)` in `from_file`; tighten `.pyi` `to_dict(self) -> dict[str, Any]` |
| `mine.rs` · `MineWorkflowStatus` | Missing `__repr__` & docstring; `.pyi` `to_dict(self) -> dict` | Add docstring + `__repr__`; tighten `.pyi` `to_dict(self) -> dict[str, Any]` |
| `mine.rs` · `MineWorkflowPreflight` | Missing `__repr__` & docstring; `.pyi` `to_dict(self) -> dict` | Add docstring + `__repr__`; tighten `.pyi` `to_dict(self) -> dict[str, Any]` |
| `mine.rs` · `MineConfig` | Missing `__repr__`, docstring & **zero** read-only getters; bare `#[allow(clippy::too_many_arguments)]` (line `284`); raw `u64`/`Vec<u64>` accepts Python `bool`; `.pyi` uses loose `list[int]`/`list[str]`/`str` | Add docstring + `__repr__`; add `reason = "..."` to `#[allow]`; guard `budget`, `max_task_allocation_bytes`, and `universe` elements against `bool`/negative ints (`positive_u64_arg` + non-bool sequence parser); expose read-only getters (`objective`, `universe`, `operators`, `fields`, `window`, `budget`, `max_task_allocation_bytes`, `source`, `external`, `deterministic_fingerprint`); tighten `.pyi` to `Sequence[int]`, `Sequence[str]`, `Literal["gp", "external_model"]`, and add all `@property` stubs |
| `mine.rs` · `MineRecommendations` | Missing `__repr__` & docstring; `.pyi` `confidence -> str` | Add docstring + `__repr__`; tighten `.pyi` `confidence -> Literal["none", "medium", "high"]` |
| `ns/mine.rs` · `MineNS` | Missing `__repr__` & method docstrings | Add `__repr__` and concise docstrings on class and methods |
| `ns/cluster.rs` · `ClusterNS` | Missing `__repr__` & method docstrings; `snapshot` accepts empty `dataset`; `workers(*, maximum)` accepts Python `bool` via raw `usize` | Add `__repr__` and concise docstrings; reject empty/whitespace `dataset` in `snapshot` (`PyValueError`); validate `maximum` via `positive_usize_arg("maximum", maximum)` (rejects `bool` and `0`) |

### 10.3 Three-Place Synchronization Roster & Independent Stdlib-Only Oracle

- **Three-Place Sync (`crates/alfars-py/src/lib.rs`, `py-alfars/alfars/__init__.py`, `py-alfars/alfars/__init__.pyi`)**:
  - Register `validate_mine_grammar`, `plan_mine_allocation`, and `run_gp_mine` in `crates/alfars-py/src/lib.rs::register`, re-export and add to `__all__` in `py-alfars/alfars/__init__.py`, and add exact typed signatures in `py-alfars/alfars/__init__.pyi` (verified by `pytest tests/test_lib_surface.py`).
- **Independent Stdlib-Only Oracle (`py-alfars/tests/oracles/mining_gp_oracle.py`)**:
  - Pure Python standard library (`hashlib`, `json`, `math`, `statistics`) with **zero** NumPy/SciPy/`alfars` imports implementing:
    1. Exact `xorshift64*` PRNG sequence parity against `alfars_mine::gp::xorshift64`.
    2. Independent grammar admission rules (operator allowlist, bare field allowlist, depth limit, canonical rejection precedence).
    3. Independent `mine_task_allocation_plan` conservative peak-byte model & exact `planned_peak_bytes == max_task_allocation_bytes` fixed-point boundary check.
    4. Independent 1-session lagged cross-sectional Spearman Rank IC, pairwise `|corr| >= 0.95` Pearson numeric equivalence clustering, and canonical-tie-broken recommendation ranking.
    5. Independent domain-separated SHA-256 request fingerprint (`b"alfars.mine-run-request\0"`) and GP seed derivation (`b"alfars.mine-gp-seed\0"`).
- **CI-Gated Python Suite (`py-alfars/tests/test_mine_core.py`)**:
  - Wired into both `Makefile` (`test-py`) and `.github/workflows/ci.yml`, verifying `alfars.validate_mine_grammar`, `alfars.plan_mine_allocation`, `alfars.run_gp_mine` (determinism across reruns, cache vs. uncached bit-parity, `|corr| >= 0.95` numeric deduplication, budget/shape/bool error handling), and all `9` repaired PyO3 mining classes against `mining_gp_oracle.py` offline in CI.
