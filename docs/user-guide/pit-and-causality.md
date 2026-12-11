# Point-in-Time (PIT) Semantics & Causality Guards

Avoiding look-ahead bias and survivorship bias is treated as a mechanical invariant rather than a coding convention.

## Core Mechanisms

### 1. Backward As-Of & Disclosure-Date Joins (`alfars-data`)
Declarative `DataSpec` supports strictly causal join primitives:
- **`AsofJoin`**: Matches each observation date `t` with the most recent record whose timestamp `<= t` (never forward-looking).
- **`FundamentalAsofJoin`**: Gates financial statement fields on **public announcement / disclosure dates** (`ann_date` / `f_ann_date`), never fiscal period end (`end_date`), preventing retroactive restatement leakage.
- **`FuturesRollJoin` / `EventAggJoin` / `IntervalJoin`**: Align continuous contracts and corporate events strictly within visible historical windows.
- **Explicit Missingness (`MissingReason`)**: Unavailable cells (pre-listing, suspended, out-of-universe, undisclosed) carry typed missing masks rather than being silently forward-filled across non-tradable boundaries.

- **PIT Neutral Snapshots & Corporate Actions**: Legacy point-in-time style/neutral snapshots are quarantined in `alfars-data/src/legacy/research/pit_neutral_snapshots.rs` (feeding pure L2 `alfars-risk::styles` via L0b `alfars-contracts::market::data_views` traits), while corporate-action facts (`CorporateActionEvent`, `ShareExchangeTerms`) live in L0b `alfars-contracts::market::corporate_actions` and are shared causally across `alfars-data` and `alfars-executor`.
- **Session Field Availability & Streaming Admission (`FieldArrival`, `MarketFeed`)**: L0a `alfars-core::time::FieldArrival` (`PreOpen`, `Intraday`, `PostClose`) paired with `VisibilityCtx` session helpers gates when daily and intraday fields become causally visible. Streaming sources implement the `alfars-data::feed::MarketFeed` port and admit events strictly in causal order via `FeedStream::drain_admitted`.

### 2. Durable Research Epoch (`cutoff`)
Every `AlfarsLab` session enforces a research cutoff timestamp (`cutoff`):
- Data is partitioned into Research (`[start, cutoff]`) and Pseudo-Production / OOS (`(cutoff, end]`).
- Any attempt to evaluate or optimize inside an out-of-sample window without respecting the epoch boundary fails closed.
- Every run records a canonical SHA-256 fingerprint combining `(cutoff, generation, data_version, config_wire)`.

### 3. Truncation-Invariance Audit (`lab.audit_truncation`)
To mechanically verify that no operator, feature preprocessor, or optimizer leaks future bars:
1. Run the target `Pipeline` on the full date range `[start, end]`.
2. Re-run the exact same `Pipeline` on truncated prefixes `[start, t_k]` for one or more interior dates `t_k`.
3. Assert that historical signals and target weights for all dates `<= t_k` match within `tol` (typically `tol = 0.0` for deterministic pipelines).

```python
audit = lab.audit_truncation(pipe, trunc_dates=[mid_date], tol=0.0)
assert audit.passed and audit.max_abs_diff == 0.0
```

## Known Boundaries
- PIT correctness depends on accurate `ann_date` / universe membership columns in the user's input tables; `alfa.rs` enforces the join semantics mechanically but cannot fabricate missing disclosure timestamps from raw vendor feeds.
- Price-adjusted series used for multi-day returns must be backward-adjusted (`backward_adjusted_cumulative`) or dynamically re-anchored per window to avoid future split ratios contaminating historical price levels.
