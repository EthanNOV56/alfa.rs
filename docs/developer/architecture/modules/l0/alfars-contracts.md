# `alfars-contracts` Architecture

> Layer: **L0b (`alfars-contracts`)** · Governing ADR: [ADR-007](../../../decisions/ADR-007-l0-core-contracts-decomposition.md)

## Purpose & Responsibility Boundaries

- **Owns**: Pure cross-layer financial domain DTOs, strongly typed cross-domain IDs, object-safe read-only data-view traits, invariant validation, and deterministic content fingerprints that keep L1–L4 strictly acyclic and isolated from heavy dependencies.
- **Does NOT own**:
  - Platform-agnostic primitives (`time`, `codec`, `ids`, `provenance` live in L0a `alfars-core`).
  - Optimization, weight-projection, portfolio-construction, risk, or execution algorithms (owned by L2 engines).
  - Permanent residency for L1-knows-L2 legacy coupling (isolated in `legacy` with explicit exit criteria).

## Crate & Module Topology (Rust 2024 Edition)

```text
crates/alfars-contracts/src/
├── lib.rs                           # Crate root (`#![forbid(unsafe_code)]`, 11 crate-level strict L0 `deny` lints, 0 `#[allow]`, depends strictly on `alfars-core`)
├── domain_ids.rs                    # Cross-domain strongly typed IDs composing `alfars_core::ids::Sha256Hex<Tag>`
├── domain_ids/
│   └── {audit, warehouse, expr, diag, opt, strat_risk, distributed}.rs
├── market.rs                        # [Domain 1] Market facts, missingness ontology & read-only data-view traits
├── market/
│   └── {missing, data_views, prices, corporate_actions}.rs
├── alpha.rs                         # [Domain 2] Signal & alpha handoff contracts
├── alpha/
│   └── signal.rs
├── trading.rs                       # [Domain 3] Canonical execution & tiered account-state contracts
├── trading/
│   └── {exec, account_snapshot}.rs
├── governance.rs                    # [Domain 4] Pure-value decision facts, audit ledger facts & closure promotion
├── governance/
│   └── {decision_facts, risk_exec_facts, artifact_closure}.rs
├── legacy.rs                        # [Quarantine] Temporary boundary for unresolved L1→L2 legacy coupling
└── legacy/
    └── {portfolio_t4_dto, exec_decls}.rs
```

### Internal Acyclic Dependency Rules

- **Crate boundary**: `alfars-contracts` depends strictly on `alfars-core` and never on L1–L4; `alfars-core` can never depend on `alfars-contracts` (enforced via workspace policy guard).
- **Domain DAG**:
  - `domain_ids` depends only on `alfars-core`.
  - `alpha` → `market::missing` (unidirectional; breaks the legacy bidirectional matrix/signal coupling).
  - `trading` → `market`.
  - `governance` → `trading` + `domain_ids`.
  - `legacy` is a terminal quarantine sink; no formal domain module inside `alfars-contracts` and no workspace crate outside the explicit policy allowlist (`alfars-data`, `alfars-executor`, `alfars-portfolio`) may depend on `legacy` (enforced mechanically by `tools/check_policy.py`).

## Architectural Invariants

- **Pure-contract discipline**: Permits data representations, invariant validators, read-only traits, and deterministic fingerprinting only — all portfolio-construction and projection algorithms move back to L2 `alfars-portfolio`.
- **Single canonical representation**: Duplicate domain enums (e.g., side representations) collapse directly onto one authoritative type with zero deprecated shims.
- **Honest legacy quarantine**: `legacy` forbids new callers and carries a concrete exit condition — complete deletion once L1 `alfars-data` sheds its misplaced L2 replay and pricing modules.
- **Unified strict L0 lint gate**: Crate root enforces `#![forbid(unsafe_code)]` plus all 11 strict L0 `deny` lints with **0 `#[allow]`** across all 26 source files (matching `alfars-core` and `alfars-finmath`).
- **Unbreakable SHA-256 identity composition**: All 34 SHA-256 hex domain IDs (`domain_ids/*` and `ArtifactClosureId`) compose `alfars_core::ids::Sha256Hex<Tag>` behind private tuple fields with `#[serde(transparent)]`, preventing unvalidated string forgery on construction or deserialization while preserving exact lowercase 64-char hex wire format and domain error types.
- **Error vs. panic boundary**: All contract construction, deserialization, and invariant validation return **recoverable domain errors** (zero production panics).
