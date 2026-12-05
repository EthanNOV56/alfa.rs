# ADR-007: First-Principles L0 Decomposition (`alfars-core`, `alfars-contracts`, `alfars-finmath`) & Legacy Quarantine

Status: Accepted / Implemented (Stages 1–3 Complete — Post-v0.5.0; amends [ADR-001](ADR-001-layered-rust-workspace.md) and [ADR-006](ADR-006-orthogonal-primitives-and-vertical-workflows.md))

## Problem

[ADR-006](ADR-006-orthogonal-primitives-and-vertical-workflows.md) successfully decoupled L1–L4 crates by sinking shared views, identity types, and cross-layer DTOs into L0 (`alfars-core`). However, because `alfars-core` has workspace in-degree `18/18`, using it as a catch-all sink caused it to grow to **21.3k LOC across 31 files** and exposed five structural defects when audited from first principles:

1. **Conflating platform-agnostic physics with evolving domain contracts**: Stable foundation primitives (`temporal`, `resource`, `owner_wire`, `ids`) live in the same compilation root as higher-churn financial domain models (`contracts/*`), so any domain DTO edit invalidates compilation across all 18 downstream crates.
2. **Semantic inversion (upward domain vocabulary leaking into L0)**:
   - `alfars_core::owner_wire::DiagError` embeds L2 diagnostic error semantics (`CutoffViolation`, `UnknownSubject`, `OosReuse`) inside an L0 generic binary wire codec, forcing unrelated crates (`portfolio`, `warehouse`, `lab`) to handle diagnostic error variants.
   - `alfars_core::fs_util::{corpus_fs, windows_worker_fs}` names low-level OS primitives after upper-layer domain concepts (`expr::corpus`, `warehouse::worker`), and carries 4.8k LOC of Windows path/ACL/credential policy inside the global root.
3. **Business algorithms & duplicate invariants inside L0**:
   - `contracts::portfolio_t4` (1.8k LOC) hosts multi-book optimization and weight-projection algorithms (`project_long_only_weights`, `build_portfolio_target`) that belong in L2 `alfars-portfolio`.
   - `contracts::matrix` and `contracts::signal` have an intra-module mutual dependency; `contracts::portfolio_t4::Side` duplicates `contracts::exec::OrderSide`; six `*_ids.rs` modules duplicate 64-char SHA-256 hex newtype validation; and `temporal.rs` mixes UTC and Shanghai calendar conversions alongside unchecked `u32` truncation/underflow paths (`Date::from_civil` pre-1970 wrap, `Date::as_naive` `.expect`, `TradingDate(u64) as u32`).
4. **Narrow-audience numerical library on the global root**: `finmath.rs` (1.9k LOC) is only consumed by 3 crates (`alfars-data`, `alfars-expr`, `alfars-lab`), yet forces `libm` and scalar option/bond pricing solvers onto the compilation root of all 19 crates.
5. **Pseudo-shared legacy dependencies mistaken for true L0 requirements**: Auditing existing upper-layer edges reveals that two large "shared" surfaces exist in L0 only because of unresolved upper-layer legacy code smells:
   - `alfars-data` imports `contracts::portfolio_t4` and `contracts::exec_decls` only because `lob_replay.rs`, `portfolio_pricing.rs`, `execution_rules.rs`, and `account_market.rs` host L2 portfolio/execution replay logic inside L1.
   - L2 pure-compute crates (`alfars-expr/src/corpus.rs`, `alfars-expr/src/bulk.rs`, `alfars-strat/src/model/scratch.rs`) and `alfars-data/src/expr_corpus.rs` call `fs_util` directly instead of delegating physical disk durability to L1 `alfars-persistence`.

## Decision

Adopt a **first-principles L0 decomposition** inspired by proven Rust multi-crate workspaces (NautilusTrader's `core` vs. `model` split, Polars's compilation-profile isolation for narrow-audience primitives, and DataFusion's restraint against micro-crate proliferation), strictly governed by a **legitimate-dependency audit** that quarantines legacy smells rather than codifying them into permanent L0 contracts.

### Target Topology

```mermaid
flowchart TB
    subgraph L0A["L0a · alfars-core (Pure Cross-Platform Primitives · Zero Domain Vocabulary · No build.rs)"]
        core_time["time/<br/>date · timestamp · calendar · visibility (R/PP/P + FieldArrival) · clock"]
        core_codec["codec/<br/>json · canonical_json · wire (WireError)"]
        core_ids["ids/<br/>InstrumentId · DataVersion · unified Sha256Hex&lt;Tag&gt;"]
        core_prov["provenance<br/>source_build_id · git_hash · rustc_semver"]
        core_ids --> core_time
        core_ids --> core_codec
    end

    subgraph L0B["L0b · alfars-contracts (Pure Financial Domain Contracts · Zero Business Algorithms)"]
        c_ids["domain_ids/<br/>audit · warehouse · expr · diag · opt · strat_risk · distributed"]
        c_mkt["market/<br/>missing · data_views · prices · corporate_actions"]
        c_alpha["alpha/<br/>signal"]
        c_trade["trading/<br/>exec (single OrderSide) · account_snapshot"]
        c_gov["governance/<br/>decision_facts · risk_exec_facts · artifact_closure"]
        c_legacy["legacy/ [Quarantined · No New Callers]<br/>portfolio_t4_dto · exec_decls"]

        c_alpha --> c_mkt
        c_trade --> c_mkt
        c_gov --> c_trade
    end

    subgraph EXTRACTED["Extracted / Re-Homed Out of L0a Root"]
        finmath["alfars-finmath [Standalone Pure-Rust Math]<br/>Exclusive owner of libm · consumed only by data / expr / lab"]
        os_fs["OS Atomic FS Primitives (ex-fs_util)<br/>Target home: L1 alfars-persistence (Control-Plane)"]
        rehomed["Re-Homed Upper Logic<br/>portfolio_t4 algos → alfars-portfolio<br/>DiagError semantics → alfars-diag"]
    end

    L0B --> L0A
```

### Architectural Tree & Ownership Boundaries

```text
[L0a] crates/alfars-core        # Pure cross-platform primitives (~6–7k LOC target)
│                               # Allowed deps: chrono, serde, serde_json, sha2
│                               # Forbidden: domain terms, libm, OS/ACL crates (end-state)
├── time/                       # date, timestamp, tz, frequency, visibility (R/PP/P), clock, calendar
├── codec/                      # json, canonical_json, wire (zero DiagError, zero AllocationLedger)
├── ids/                        # core scalar surrogate IDs + generic Sha256Hex<Tag> primitive
└── provenance                  # lightweight runtime build provenance (no build.rs)

[L0b] crates/alfars-contracts   # Pure cross-layer financial DTOs & read-only views
│                               # Depends strictly on alfars-core; zero algorithms
├── domain_ids/                 # audit, warehouse, expr, diag, opt, strat_risk, distributed
├── market/                     # missing, data_views, prices, corporate_actions
├── alpha/                      # signal (unidirectional dependency on market::missing)
├── trading/                    # exec (canonical OrderSide), account_snapshot
├── governance/                 # decision_facts, risk_exec_facts, artifact_closure
└── legacy/                     # Explicit quarantine with exit criteria (forbid new callers):
                                #   - portfolio_t4_dto (exit: move lob_replay/pricing out of data)
                                #   - exec_decls       (exit: move lob_replay out of data)

[Independent] crates/alfars-finmath
                                # Scalar financial math (BS/Black76/Bachelier IV, Bond YTM,
                                # TF binomial CB, Merton DD); exclusive owner of libm;
                                # consumed only by alfars-data, alfars-expr, alfars-lab

[Re-Homed Out of L0]
├── portfolio_t4 algorithms (project_long_only_weights, build_portfolio_target)
│     ──▶ L2 alfars-portfolio
├── DiagError domain variants (CutoffViolation, UnknownSubject, OosReuse)
│     ──▶ L2 alfars-diag (via From<WireError>)
└── OS atomic filesystem primitives (ex-fs_util: corpus_fs + windows_worker_fs)
      ──▶ Target home: L1 alfars-persistence (after retiring direct disk I/O in
          alfars-expr/corpus.rs, alfars-expr/bulk.rs, alfars-strat/model/scratch.rs,
          and alfars-data/expr_corpus.rs)
```

### Non-Negotiable Structural Invariants

1. **Compiler-enforced semantic hygiene**: Because `alfars-core` cannot depend on `alfars-contracts` or any L1–L4 crate, upper-layer domain concepts (`DiagError`, `PortfolioRunRequest`, `ArtifactClosure`, `corpus`, `worker`) are physically impossible to introduce into L0a.
2. **Acyclic internal stratification**:
   - Inside `alfars-core`: `ids` → `{time, codec}`; `time`, `codec`, and `provenance` are independent leaves.
   - Inside `alfars-contracts`: `governance` → `trading` → `market`; `alpha` → `market`; zero circular imports (breaking the legacy `matrix ↔ signal` cycle via `market::missing`).
3. **Pure-contract discipline**: `alfars-contracts` permits only data structures, invariant validators (`validate`), read-only traits, and deterministic fingerprinting/serialization — never optimization, projection, or simulation algorithms.
4. **Honest legacy quarantine**: `alfars-contracts::legacy` is explicitly gated against new consumers (`tools/check_policy.py` policy rule once created) and exists solely until L1 `alfars-data` sheds its misplaced L2 replay/pricing modules (`lob_replay.rs`, `portfolio_pricing.rs`, `execution_rules.rs`).
5. **Explicit temporal safety**: All date/timestamp constructors and conversions in `alfars-core::time` return checked `Option`/`Result` with explicit timezone semantics (UTC vs. Asia/Shanghai) and zero unchecked `as u32` casts or `.expect(...)` panics.

## Alternatives Rejected

- **Keeping a monolithic `alfars-core` with only internal submodules**: Leaves platform-agnostic primitives coupled to evolving financial DTOs inside one compilation root, provides no compiler boundary against semantic inversion, and keeps `libm` and OS filesystem dependencies attached to every crate.
- **Polars-style micro-crate explosion (`alfars-error`, `alfars-time`, `alfars-mem`, `alfars-wire`, `alfars-ids`, ...)**: Introduces unnecessary workspace management overhead and Rust orphan-rule friction for a ~20-crate repository without proportional incremental-build gains beyond the clean `core` / `contracts` / `finmath` three-way cut.
- **Promoting `portfolio_t4` and `exec_decls` into permanent `contracts::trading`**: Immortalizes an L1-knows-L2 legacy layering violation (`alfars-data` hosting portfolio replay/pricing) as a permanent contract surface.
- **Permanently retaining `fs_util` (5.2k LOC + `rustix`/`winsafe`/`cap-std`) in `alfars-core`**: Perpetuates the smell that pure-compute L2 crates (`expr`, `strat`) perform direct OS filesystem publication instead of routing state durability through L1 `alfars-persistence`.

## Consequences

- **Benefits**:
  - Shrinks the universal L0a root (`alfars-core`) from 21.3k LOC to a pure cross-platform ~6–7k LOC kernel with only 4 lightweight external crates (`chrono`, `serde`, `serde_json`, `sha2`).
  - Isolates `libm` and scalar pricing solvers in `alfars-finmath` (3 consumers instead of 19).
  - Isolates domain DTO churn inside `alfars-contracts` and mechanically prevents upper-layer vocabulary from leaking back into L0a.
  - Makes remaining L1/L2 legacy debts (`alfars-data` replay/pricing, L2 direct disk I/O) explicit, measurable, and bounded by clear exit criteria.
- **Trade-offs & Staged Execution**:
  - Increases the workspace from 19 to 21 crates (`alfars-core`, `alfars-contracts`, `alfars-finmath`), updating `tools/policy.toml` layers (`L0a`/`L0b` or `0`/`1` ordering with explicit `no_build_rs` and `#![forbid(unsafe_code)]` on all three).
  - Executed incrementally so every commit keeps `make check` and `make test` green:
    1. **Stage 1 (In-place hygiene, bug fixes & radical slimming inside L0)**:
       - **Stage 1a (`time/`)**: Direct-cut `temporal.rs` into `time/` with pre-indexed `CalendarSemantics`, explicit `MarketTz`, private `DateRange`/`SessionWindow` invariants, and 5 bug fixes.
       - **Stage 1b (`codec/`)**: Direct-cut `resource.rs` + `owner_wire/` (5,066 LOC) into lean 3-submodule `codec/{json, canonical_json, wire}` (~1,404 prod LOC), eliminating over-engineered `AllocationLedger` / `FixedNodeProbe` / hand-rolled `BoundedJson` lexer / field-level `deserialize_with` adapters while preserving 100% bit-exact canonical JSON & binary wire compatibility and re-homing `DiagError` into L2 `alfars-diag`.
       - **Stage 1c (`ids/`, `provenance`, zero-`mod.rs` & `fs_util` surface audit)**: Decompose `ids.rs` into Rust 2024 submodules (`ids/{scalar, digest, field_key, tests}`), re-home `IssuerId`/`VarietyId` to L1 `alfars-data`, introduce `Sha256Hex<Tag>` and deduplicate SHA-256 hex validation/encoding across all `contracts/*_ids.rs` and `artifact_closure.rs`, direct-cut `build_info` → `provenance` with zero `#[deprecated]` shims, eliminate all remaining `mod.rs` files in `alfars-core`, and prune/narrow unused `fs_util::windows_worker_fs` exports while preserving Windows cross-platform compilation.
       - **Stage 1d (`contracts` internal cleanup)**: Replaced `contracts/matrix.rs` with leaf `contracts/missing.rs` (deleting 0-caller `AlignedMatrix`/`MatrixRole`/`TimeAxis`/`MatrixError::IncompatibleAxis` and permanently breaking the `matrix ↔ signal` cycle), direct-cut unified `portfolio_t4::Side` onto `contracts::exec::OrderSide` (zero `#[deprecated]` shims, bit-exact wire format), re-homed `project_long_only_weights` & `build_portfolio_target` into L2 `alfars-portfolio` (retaining `PortfolioDateBinding` as a pure DTO inside `PortfolioTargetSnapshot::new` for canonical digest & validation), and deleted dead `ResearchCheckpoint` + `ReconcileResult::startup_recovery`.
    2. **Stage 2 (Extract `alfars-finmath` & split `alfars-contracts`)**:
       - **Stage 2a (`alfars-finmath` — Completed)**: Extracted standalone pure-Rust `crates/alfars-finmath` (Rust 2024 modules `dist`/`option`/`fixed_income`/`convertible`/`credit`/`tests`, `#![forbid(unsafe_code)]`, `no_build_rs`, 11 strict L0 `deny` lints with 0 `#[allow]`, zero workspace deps), deleted `alfars-core/src/finmath.rs` and dead wrappers (`bond_ytm_scalar`, `bs_put_delta_scalar`) with zero `#[deprecated]` shims, consolidated all direct `libm` usage (`alfars-expr`, `alfars-diag`) into `alfars-finmath` enforced via `tools/policy.toml` (`libm = ["alfars-finmath"]`), fixed an upper-tail cancellation defect in `norm_inv_scalar(p > 0.5)` uncovered by the new independent SciPy reference oracle (`py-alfars/tests/oracles/finmath_oracle.py`), and added `-p alfars-finmath` to strict `Makefile`/CI Clippy & test gates (workspace now 20 crates).
       - **Stage 2b (`alfars-contracts` — Completed)**: Extracted L0b `crates/alfars-contracts` (Rust 2024 zero-`mod.rs` domain layout across `domain_ids`, `market`, `alpha`, `trading`, `governance`, and quarantined `legacy`; `#![forbid(unsafe_code)]`, `no_build_rs`, depending strictly on `alfars-core`/`serde`/`serde_json`/`sha2`), deleted `alfars-core::contracts` with zero `#[deprecated]` shims and direct-cut all 14 downstream crates (88 files), enforced L0a→L0b unidirectionality (`["alfars-core", "alfars-contracts"]`), `zero_workspace_deps = ["alfars-finmath"]`, and `[architecture.legacy_quarantine]` (`alfars_contracts::legacy` allowlisted strictly to `alfars-data`, `alfars-executor`, `alfars-portfolio`) in `tools/policy.toml` + `tools/check_policy.py`, and added `-p alfars-contracts` to strict `Makefile`/CI Clippy & test gates (workspace now 21 crates).
    3. **Stage 3 (Retire `fs_util` from L0a & Unify All L0 Crates — Completed)**:
       - **Stage 3a (`fs_util` → L1 `alfars-persistence` — Completed)**: Moved `corpus_fs.rs` and `windows_worker_fs.rs` directly into L1 `crates/alfars-persistence/src/` (zero `mod.rs`, zero `#[deprecated]` shims), direct-cut all external callers (`alfars-warehouse`, `alfars-strat`, `alfars-expr`, `alfars-data`) onto `alfars_persistence::{corpus_fs, windows_worker_fs}`, stripped all OS-conditional dependencies (`rustix`, `cap-std`, `cap-fs-ext`, `windows-permissions`, `winsafe`, `rand`, `zeroize`) and `tempfile` from `alfars-core`, lifted all 11 strict L0 `deny` lints to crate root in `crates/alfars-core/src/lib.rs` (`0` `#[allow]`), and locked in `unidirectional_pipelines` (`["alfars-persistence", "alfars-data"]`), `zero_workspace_deps = ["alfars-core", "alfars-finmath"]`, isolated OS heavy deps, and `test_alfars_core_is_pure_platform_agnostic`.
       - **Stage 3b (L0b `alfars-contracts` Strictness & `Sha256Hex<Tag>` Composition Polish — Completed)**: Lifted all 11 strict L0 `deny` lints to crate root in `crates/alfars-contracts/src/lib.rs` with **0 `#[allow]`** across all 26 files (unifying all three L0 crates — `alfars-core`, `alfars-contracts`, `alfars-finmath` — at the identical `#![forbid(unsafe_code)]` + 11-`deny` / 0-`#[allow]` bar), eliminated the last `.expect()` and unchecked `u32 as i32` cast in `corporate_actions.rs`, replaced all 6 remaining `#[allow]` attributes via typed init structs (`OrderInit`, `PortfolioRunLimits`, `PortfolioBookBindingInit`) and `Box<ShareExchangeTerms>`, and migrated all **34 SHA-256 hex domain IDs** across `domain_ids/*` and `governance/artifact_closure.rs` to compose `alfars_core::ids::Sha256Hex<Tag>` behind private tuple fields with `#[serde(transparent)]` (closing all `pub String` / `debug_assert!` forgery paths while preserving 100% Serde JSON/wire compatibility).

### Final Implemented Metrics (Stages 1–3 Complete)

| Metric | Before ADR-007 (`v0.5.0`) | After ADR-007 (Stages 1–3) |
|---|---|---|
| Workspace Crates | 19 | **21** (`+alfars-contracts`, `+alfars-finmath`) |
| `alfars-core` Size | ~21.3k LOC (31 files, mixed domain/math/OS) | **4,651 LOC** (24 files, 0 `mod.rs`) |
| `alfars-core` Dependencies | 12+ crates (`libm`, `rustix`, `winsafe`, `cap-std`, `windows-permissions`, `zeroize`, `rand`, ...) | **4 pure crates** (`chrono`, `serde`, `serde_json`, `sha2`), zero OS deps, zero workspace deps, no `build.rs` |
| Unified L0 Lint Posture | Crate-level `unwrap_used`/`panic` only | **All 3 L0 crates (`core`, `contracts`, `finmath`) enforce crate-level 11 strict L0 `deny` lints, 0 `#[allow]`, `#![forbid(unsafe_code)]`** |
| `alfars-contracts` (L0b) | Coupled inside `alfars-core` | **6,019 LOC** (26 files, 0 `mod.rs`, 11 strict `deny` lints, 0 `#[allow]`, 34 SHA-256 IDs composing `Sha256Hex<Tag>`, `legacy/` policy-quarantined) |
| `alfars-finmath` (Standalone L0) | Coupled inside `alfars-core` (`libm` in 3 crates) | **2,072 LOC** (7 files, 0 `mod.rs`, exclusive `libm` owner, 11 strict `deny` lints, 0 `#[allow]`) |
| OS Atomic FS Primitives | `alfars-core::fs_util` | **L1 `alfars-persistence::{corpus_fs, windows_worker_fs}`** (`["alfars-persistence", "alfars-data"]` unidirectional) |
| Calendar Query Performance (10y / 50k ops) | `162.28 ms` (`O(N log N)` + heap allocs) | **`1.44 ms` (`112.7×` speedup, 0 query heap allocs, bit-exact)** |
| `codec/` Production LOC | `5,066 LOC` (`resource.rs` + `owner_wire/`) | **`1,404 LOC` (-72.3%, bit-exact canonical JSON & wire)** |
