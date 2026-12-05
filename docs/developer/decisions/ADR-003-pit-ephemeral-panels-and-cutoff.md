# ADR-003: Point-in-Time Ephemeral Panels & Mechanical `cutoff` Guard

Status: Accepted

## Problem

Look-ahead bias enters quantitative pipelines through subtle paths: joining financial statements on fiscal period end instead of disclosure date, silently forward-filling suspended instruments, or computing cross-sectional statistics over future universe members.

## Decision

1. Construct aligned `(T × N)` evaluation panels directly in Rust (`alfars-data`) via declarative `DataSpec` supporting backward `AsofJoin`, disclosure-gated `FundamentalAsofJoin`, and explicit typed `MissingReason` masks.
2. Require every `AlfarsLab` session to declare a durable `cutoff` separating Research `[start, cutoff]` from Out-of-Sample `(cutoff, end]`.
3. Provide a built-in mechanical causality proof (`lab.audit_truncation(pipe, trunc_dates=..., tol=0.0)`) that verifies future bars cannot change historical signals or target weights.

## Alternatives Rejected

- **Caller-managed Pandas merges before entering Rust**: Pushes the hardest correctness boundary (PIT joins, suspension masks, calendar alignment) back into ad-hoc notebook code.
- **Convention-only OOS discipline**: Fails silently under iterative factor mining and hyperparameter sweeps.

## Consequences

- **Benefit**: Causality becomes mechanically testable (`tol=0.0`) rather than relying on manual code review alone.
- **Cost**: Input schemas must explicitly declare date/disclosure columns rather than guessing column semantics.
