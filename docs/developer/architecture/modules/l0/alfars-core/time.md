# `alfars-core::time` Architecture

> Layer: **L0a (`alfars-core`)** · Governing ADR: [ADR-007](../../../../decisions/ADR-007-l0-core-contracts-decomposition.md)

## Purpose & Responsibility Boundaries

- **Owns**: The workspace's single canonical ontology for time and point-in-time (PIT) causality — civil/trading dates, timestamps, durations, explicit market timezone projection, frequency/resampling guardrails, three-lane visibility capability tokens (`Research` / `PseudoProd` / `Prod`), clock abstraction, and read-only trading calendar semantics.
- **Does NOT own**: Market data loading, bar aggregation or resampling execution, task scheduling/timers, or full IANA DST timezone databases.

## Module Topology (Rust 2024 Edition)

```text
crates/alfars-core/src/
├── time.rs                  # Module root & public facade (canonical `alfars_core::time`)
└── time/
    ├── error.rs             # [Leaf] Unified recoverable error domain for time, timezone, frequency & calendar
    ├── primitive.rs         # [Leaf] Timezone-agnostic temporal primitives & ranges
    ├── tz.rs                # [→ error, primitive] Explicit market timezone abstraction & local-date projection
    ├── frequency.rs         # [→ error, primitive] Frequency taxonomy & directional resampling guardrails
    ├── visibility.rs        # [→ error, primitive] Three-lane PIT visibility capability model & field-arrival timing
    ├── clock.rs             # [→ primitive] Wall & deterministic clock abstraction
    └── calendar.rs          # [→ error, primitive, frequency, visibility] Calendar facts, assembly & read-only semantics
```

### Internal Acyclic Dependency Rules

- `error` and `primitive` are zero-internal-dependency leaves.
- `tz`, `frequency`, `visibility`, and `clock` are mutually independent peers depending only on `{error, primitive}`.
- `calendar` sits at the top of `time`, composing `{error, primitive, frequency, visibility}`.

## Architectural Invariants

- **Explicit timezone discipline**: Civil-date projections must be explicit about timezone semantics rather than silently mixing UTC and exchange-local time.
- **Zero silent look-ahead**: Calendar queries for timestamps preceding calendar coverage must fail explicitly rather than falling back to a future trading day.
- **Error vs. panic boundary**:
  - Invalid dates, out-of-range conversions, invalid timezone offsets, calendar assembly conflicts, out-of-coverage queries, visibility breaches, and explicit staleness checks are **recoverable errors**.
  - Consuming an already-superseded calendar snapshot through an infallible read accessor is an **unrecoverable lifecycle invariant breach** (fail-fast rather than silently corrupting PIT alignment).
- **Minimal surface**: Unwired historical concepts and legacy unsafe/ambiguous surfaces are removed directly across the internal workspace rather than carried as deprecated compatibility shims.
