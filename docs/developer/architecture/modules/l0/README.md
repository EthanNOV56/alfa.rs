# L0 Foundation Architecture (`alfars-core`, `alfars-contracts`, `alfars-finmath`)

> Governing decision: [ADR-007](../../../decisions/ADR-007-l0-core-contracts-decomposition.md).
> Scope: **Pure architectural boundaries & topology only** — concrete API specs, symbol inventories, and implementation details are defined separately after architecture lock.

## Architectural Principles

1. **Legitimate Dependencies Only**: Existing cross-crate edges are audited before drawing boundaries. Upper-layer legacy violations (L1 hosting L2 logic, L2 performing direct OS disk I/O) are isolated in explicit quarantine with exit criteria rather than codified as permanent L0 surfaces.
2. **Physics vs. Domain Contracts Separation**:
   - **L0a (`alfars-core`)**: Pure platform-agnostic physics and system primitives with zero financial domain vocabulary, zero OS-conditional or heavy dependencies, zero workspace crate dependencies, no `build.rs`, `#![forbid(unsafe_code)]`, and crate-level strict L0 `deny` lints with zero `#[allow]`.
   - **L0b (`alfars-contracts`)**: Pure cross-layer financial domain DTOs and read-only view traits depending strictly on `alfars-core`, with zero business algorithms, no `build.rs`, `#![forbid(unsafe_code)]`, and crate-level strict L0 `deny` lints with zero `#[allow]`.
   - **Standalone (`alfars-finmath`)**: Pure-Rust scalar financial mathematics isolated out of the universal L0a compilation root, depending only on `so-special = "0.6.0"` (`1 prod / 0 dev`), with zero workspace crate dependencies, no `build.rs`, `#![forbid(unsafe_code)]`, and crate-level strict L0 `deny` lints with zero `#[allow]`.
3. **Rust 2024 Edition Layout**: All crates and submodules follow modern Rust layout (`foo.rs` + `foo/*.rs`), eliminating `mod.rs`.
4. **Error vs. Panic Iron Law**:
   - **Recoverable errors (`Result` / `Option`)**: All caller-supplied invalid inputs, boundary/range violations, assembly conflicts, resource limits, and wire/format failures.
   - **Fail-fast panic**: Reserved strictly for unrecoverable invariant corruption where continuing execution would silently cause worse financial or semantic damage.
5. **Minimal Surface & Direct-Cut Clean Evolution**:
   - Unused speculative surfaces (zero external callers) are deleted rather than carried forward speculatively.
   - Because all 21 crates live in one internal workspace, legacy unsafe or ambiguous L0 surfaces are migrated via clean direct cut rather than carrying long-lived `#[deprecated]` shims or relaxing Clippy `-D warnings`.
6. **Strict L0 Lint Gate (Unified Across All Three L0 Crates)**:
   - Non-test code in **all three L0 crates** (`alfars-core`, `alfars-contracts`, `alfars-finmath`) enforces crate-level strict `deny` lints with **zero `#[allow]`** on top of `#![forbid(unsafe_code)]`:
     - **Safety & numeric integrity**: `clippy::unwrap_used`, `clippy::expect_used`, `clippy::panic`, `clippy::cast_possible_truncation`, `clippy::cast_sign_loss`, `clippy::cast_possible_wrap`.
     - **API quality & ergonomics**: `missing_debug_implementations`, `clippy::derive_partial_eq_without_eq`, `clippy::trivially_copy_pass_by_ref`, `clippy::must_use_candidate`, `clippy::missing_const_for_fn`.

## Module Index

| Target Crate | Module | Architecture Doc |
|---|---|---|
| `alfars-core` (`L0a`) | `time` | [alfars-core/time.md](alfars-core/time.md) |
| `alfars-core` (`L0a`) | `codec` | [alfars-core/codec.md](alfars-core/codec.md) |
| `alfars-core` (`L0a`) | `ids` & `provenance` (`fs_util` exited to L1) | [alfars-core/ids.md](alfars-core/ids.md) |
| `alfars-contracts` (`L0b`) | Domain contracts & legacy quarantine | [alfars-contracts.md](alfars-contracts.md) |
| `alfars-finmath` | Standalone scalar financial math | [alfars-finmath.md](alfars-finmath.md) |

## Cross-Crate L0 Topology

```text
alfars-core (L0a)          # Pure cross-platform primitives (time · codec · ids · provenance)
      ▲
alfars-contracts (L0b)     # Pure cross-layer financial DTOs & read-only views (+ legacy quarantine)

alfars-finmath             # Independent pure-Rust scalar financial math (so-special 0.6.0)
```
