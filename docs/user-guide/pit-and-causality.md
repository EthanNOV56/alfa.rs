# Point-in-Time (PIT) Semantics & Causality Guards

Avoiding look-ahead bias and survivorship bias is treated as a mechanical invariant rather than a coding convention.

## Core Mechanisms

### 1. Backward As-Of & Disclosure-Date Joins (`DataSpec`)

Declarative `DataSpec` aligns primary market bars with auxiliary tables using strictly causal join primitives:

- **`AsofJoin`**: Matches each instrument and observation date `t` with the most recent record whose timestamp is `<= t` (never forward-looking).
- **`DateAsofJoin`**: Aligns date-keyed market-wide series (such as benchmark indices, macro indicators, or volatility regimes) onto the primary panel using backward as-of matching on `event_date`, with optional `date_offset_days` (explicit publication lag), `strict_after`, `order_by` (deterministic tie-breaking), `vintage_date`, and `freshness_days` staleness expiry.
- **`FundamentalAsofJoin`**: Gates financial statement fields strictly on **public announcement / disclosure dates** (`ann_date` / `f_ann_date`), never fiscal period end (`end_date`), with built-in restatement protection (`dedup_mode`), YTD-to-single-quarter/TTM differencing, and quarter-lag alignment.
- **`FuturesRollJoin` / `EventAggJoin` / `IntervalJoin`**: Align continuous futures contracts, event aggregates, and point-in-time interval tables strictly within visible historical windows. `EventAggJoin` supports optional lagged windows via `window_offset_days=(lo, hi)` (`0 <= lo <= hi`), aggregating events strictly inside `[t - hi, t - lo]` without leaking events inside `(t - lo, t]`.
- **Conditional Time-Slice Intraday Rollups & Guarded ClickHouse Pushdown**: `IntradayRollupJoin` supports conditional aggregations (`sum_if`, `mean_if`, `std_if`, `skew_if`, `kurt_if`, `first_if`, `last_if`, `min_if`, `max_if`, `corr_if`, `count_if` with `time_between(lo, hi)`) compiled either via local year-streaming Rust execution or declarative `readonly=1` ClickHouse `GROUP BY` pushdown (`isFinite` + `countIf >= k` NULL guards preserving exact empty-slice `NULL`/`NaN` parity with local Rust).
- **Standard Apache Parquet v2 RowGroup-per-Key Pruning**: `inspect_parquet_row_group_keys` and `read_parquet_row_groups_by_keys` prune RowGroups via standard Parquet v2 Footer `ColumnChunkMetaData` (`min == max == key`, encoded with `BYTE_STREAM_SPLIT` + `DELTA_BINARY_PACKED` + `ZSTD`) for $O(|\text{selected keys}|)$ zero-copy Arrow PyCapsule reads without full-file scans.
- **Explicit Missingness (`MissingReason`)**: Unavailable cells (pre-listing, suspended, out-of-universe, undisclosed) carry typed missing masks rather than being silently forward-filled across non-tradable boundaries.
- **Corporate Actions & Session Arrival Gating**: Corporate-action events (splits, share exchanges) and intraday arrival timing (`PreOpen`, `Intraday`, `PostClose`) are modeled causally so post-close fields cannot leak into same-day open decisions.

### 2. Durable Research Epoch (`lab.epoch.cutoff` & Monotonic `generation`)

Every `AlfarsLab` session enforces a research cutoff date set via `cutoff=...` or `lab.set_cutoff(...)` and inspected via `lab.epoch` (`EpochView(cutoff="YYYY-MM-DD", generation=...)`):

- Data is partitioned into Research (`[start, cutoff]`) and Pseudo-Production / OOS (`(cutoff, end]`).
- Every subsequent `lab.set_cutoff(...)` call monotonically increments `lab.epoch.generation`, preventing stale pre-change approvals from leaking across epochs and enforcing strict research / pseudo-production window separation.
- Attempting to evaluate factors, optimize weights, export ML bundles (`purge_gap < label_horizon + 1` or `max_date > lab.epoch.cutoff`), or record `TrialLedger` entries past `is_val_max_date` fails closed with `LookaheadError`.
- Every run records a canonical SHA-256 fingerprint combining `(cutoff, generation, data_version, config_wire)`.

### 3. Zero-Disk Truncation-Invariance Audit (`lab.audit_truncation`)

To mechanically prove that no expression operator, PIT join, preprocessor, model, or optimizer leaks future bars or post-cutoff IPO symbols:

1. Run the target `Pipeline` on the full date range `[start, end]`.
2. Physically truncate the in-memory dataset (or re-materialize `DataSpec` PIT joins directly at each `cutoff=t_k`, with zero temporary files) and re-discover symbols strictly from rows `<= t_k`, preventing future-listed instruments from leaking into historical universes or cross-sectional denominators.
3. Assert that historical universe masks, signals, and target weights for all dates `<= t_k` match within `tol` (`tol = 0.0` for deterministic pipelines) and that post-`t_k` symbols carry zero weight on or before `t_k`.
4. All three ecological `Pipeline` slots — Slot 1 causal `learned_features` (`role="feature"`), Slot 2 `AlphaScore` models, and Slot 3 `DirectWeights` (including Burn neural architectures with contiguous purge-gap sequence warmup where labels stay strictly in `tr_s..=tr_e` while causal feature/macro history continues across `tr_e+1..=inf_e`) — are re-fit from scratch on the truncated prefix and certified to `max_abs_diff == 0.0`.

## Quickstart: `DataSpec` + `DateAsofJoin` + `audit_truncation`

```python
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import alfars as al

# [SYNTHETIC] Daily equity panel + separate benchmark index table
rng = np.random.default_rng(42)
dates = pd.bdate_range("2024-01-02", periods=90).strftime("%Y-%m-%d").tolist()
codes = [f"SYN{i:03d}" for i in range(10)]

bench_close = 3500.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, size=len(dates))))
close = 20.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.018, size=(len(dates), len(codes))), axis=0))

with tempfile.TemporaryDirectory() as td:
    stock_path = Path(td) / "stocks.parquet"
    bench_path = Path(td) / "benchmark.parquet"

    pd.DataFrame(
        {
            "trade_date": np.repeat(dates, len(codes)),
            "ts_code": np.tile(codes, len(dates)),
            "open": (close * 0.999).ravel(),
            "high": (close * 1.010).ravel(),
            "low": (close * 0.990).ravel(),
            "close": close.ravel(),
            "volume": rng.lognormal(12.0, 0.4, size=close.size),
        }
    ).to_parquet(stock_path, index=False)

    pd.DataFrame({"trade_date": dates, "benchmark_close": bench_close}).to_parquet(
        bench_path, index=False
    )

    spec = al.DataSpec(
        primary=al.TableSource(stock_path),
        joins=[
            al.DateAsofJoin(
                al.TableSource(bench_path, key="", date_col="trade_date"),
                event_date="trade_date",
                fields=["benchmark_close"],
                date_offset_days=0,  # set >= 1 if the auxiliary series arrives with a lag
            )
        ],
    )

    pipe = al.Pipeline(
        name="rel_strength_demo",
        factors={
            "rel_mom_10d": (
                "cs_zscore((close / ts_delay(close, 10) - 1.0) "
                "- (benchmark_close / ts_delay(benchmark_close, 10) - 1.0))"
            )
        },
        optimizer=al.BookSpec(solver="kkt", mode="long_only", max_weight=0.25, rebalance_every=5),
    )

    with al.AlfarsLab.from_data_spec(
        spec, cutoff=dates[-1], data_range=(dates[0], dates[-1])
    ) as lab:
        audit = lab.audit_truncation(pipe, trunc_dates=[dates[45], dates[70]], tol=0.0)
        assert audit.passed and audit.max_abs_diff == 0.0
        print(f"PIT audit passed: max_abs_diff={audit.max_abs_diff:.1e}")
```

## Known Boundaries

- PIT correctness depends on accurate `ann_date` / universe membership columns in your input tables; `alfa.rs` enforces the join semantics mechanically but cannot fabricate missing disclosure timestamps from raw vendor feeds.
- Price-adjusted series used for multi-day returns must be backward-adjusted (`backward_adjusted_cumulative` / `hfq`) or dynamically re-anchored per window so future split ratios never retroactively rescale historical price levels.
