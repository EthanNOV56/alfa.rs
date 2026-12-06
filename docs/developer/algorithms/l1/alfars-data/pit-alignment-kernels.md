# `alfars-data::panel::align` PIT Multi-Table Alignment Algorithms

> Layer: **L1 Data-Plane (`alfars-data`)** · Architecture: [alfars-data.md](../../../architecture/modules/l1/alfars-data.md) · Specification: [panel.md](../../../specifications/l1/alfars-data/panel.md)

This document specifies the data structures, dense scatter-gather fast paths, sorted two-pointer PIT joins, and streaming bitemporal projection state machines in `alfars_data::panel::align`.

---

## 1. Dense 2D `(symbol_id × date_id)` Scatter-Gather Fast Path (`pit_kernels` + `joins_dense`)

### Problem With Generic String Hash Joins
Aligning multi-million-row daily sidecar Parquet lakes (`TableJoin`, `StaticJoin`, `IntervalJoin`, `EventCountJoin`) onto a primary `(symbol, date)` table via row-wise `(String, i32)` hash maps incurs high string-hashing overhead, random hash-table cache misses, and large intermediate `DataTable` allocations.

### Dense Grid Index Construction (`DenseJoinIndex::try_build`)
Built once per primary table when both admission guards hold:
- **Row threshold**: $H \ge 50{,}000$ (`DENSE_ROW_THRESHOLD`) — below this, hash/sorted joins have lower setup overhead.
- **Memory cap**: $N_S \times N_D \le 25{,}000{,}000$ (`MAX_DENSE_GRID_CELLS`, capping a dense `f64` grid at $\le 200\text{ MB}$), where $N_S$ is unique sorted symbols and $N_D$ is unique sorted epoch dates.

Structures constructed in $O(H \log N_D + N_S \log N_S)$:
1. `sym_map: AHashMap<String, u32>`: maps symbol strings once to compact dense IDs `0..N_S`.
2. `u_dts_i32: Vec<i32>`: sorted unique epoch days `0..N_D`.
3. `l_idx: Vec<i64>` (length $H$): for each primary row $i$, stores its flat grid coordinate `sid * N_D + d_pos` (or sentinel `N_S * N_D` if null key/date).

### Fast-Path Kernels
- **`pit_table_join_parquet` (Direct Parquet → Dense Grid, $O(R_{\text{files}} + H \cdot K)$)**:
  - Streams projected Parquet columns directly from pruned Hive files without building a full sidecar `DataTable`.
  - Scatters `(sid, d_pos) -> grid[sid * N_D + d_pos]` in deterministic sorted-file order (preserving exact `keep="last"` semantics).
  - Gathers output columns in parallel via `l_idx` (`out[i] = grid[l_idx[i]]`), zero string hashing during gather.
- **`pit_interval_join_dense` (Prefix/Sweep Dense Grid, $O(E + N_S \cdot N_D + H)$)**:
  - For each symbol's intervals `[start_date, end_date]`, maps endpoints to `u_dts_i32` bounds via `partition_point` and fills active cells in deterministic latest-`start_date` order, then gathers via `l_idx`.
- **`pit_event_count_join_dense` (Per-Symbol Difference/Prefix Array, $O(E + N_S \cdot N_D + H)$)**:
  - Accumulates event counts per `(sid, d_pos)` into a dense counter row, computes prefix sums $P[s][d] = \sum_{k \le d} C[s][k]$, and answers arbitrary causal lookback window counts $[d - W, d]$ in $O(1)$ per cell as $P[s][d] - P[s][d - W - 1]$.

---

## 2. General Sorted Per-Symbol PIT Join Algorithms (`joins`, `joins_ext`, `joins_intraday`)

When the dense fast path is ineligible (non-numeric/string columns, dynamic filter expressions, irregular timestamps, or grid $> 25\text{M}$ cells), joins partition rows by symbol key and execute deterministic per-symbol algorithms in parallel (`rayon`):

| Join Kernel | Data Structure & Core Algorithm | Time Complexity | Space Complexity |
|---|---|---|---|
| `AsofJoin` / `DateAsofJoin` | Sort left and right indices per symbol ascending by timestamp/date; single monotonic **two-pointer sweep** advancing `r_ptr` while `right[r_ptr].ts <= left[l_ptr].ts` (checking optional `tolerance`). | $O((H + R) \log(H + R))$ | $O(H + R)$ |
| `FundamentalAsofJoin` (`joins_ext`) | Group right rows by symbol; sort by `(pit_ann, upd_ord, orig_row)` where `pit_ann` is effective disclosure date (`announced_date`). Replay chronologically into a per-symbol bitemporal map `period_q_idx -> latest_value`, emitting immutable `FundSnapshot { eff_ann, values }` at each disclosure date change; answer left dates via binary search (`partition_point`) on `eff_ann <= left_date`. | $O(R \log R + H \log S)$ ($S$ = snapshots/symbol) | $O(R + S \cdot Q)$ |
| `EventStateJoin` (`joins_ext`) | Sort transitions per symbol by `(effective_date, orig_row)`; replay deterministic state machine forward; align onto left dates via two-pointer sweep (`effective_date <= left_date`). | $O((H + R) \log(H + R))$ | $O(H + R)$ |
| `EventAggJoin` / `EventTriggerJoin` | Sort events per symbol by date; maintain sliding causal window `[left_date - W, left_date]` with two pointers (and monotonic deque for `Min`/`Max` or running sum/count for `Sum`/`Mean`). | $O((H + R) \log(H + R))$ | $O(H + R)$ |
| `IntradayRollupJoin` (`joins_intraday`) | Map each intraday bar timestamp `(date, time_of_day_sec)` onto its owning `trading_day` via `SessionClock` (routing post-cutoff night sessions to `next_trading_day` via `partition_point` on `full_cal_i32`). Group bars by `(symbol, trading_day)`, sort intra-day ascending, evaluate intra-session `lag_g` strictly inside group boundaries, and emit one completed-session summary row per `(symbol, trading_day)`. | $O(B \log B + H)$ ($B$ = intraday bars) | $O(B)$ |

### Causality Invariant Across All Kernels
Every lookup predicate is strictly non-strictly backward (`right_time <= left_time`) and every sort tie-breaker depends solely on deterministic attributes of rows at or before `left_time` (never global future statistics or row counts). Consequently, physically truncating all inputs at `trunc_date` leaves every output cell for `date <= trunc_date` **bit-for-bit identical** (`tol = 0.0`).

---

## 3. Streaming Bitemporal Q1→D1 PIT Projection (`panel/align/quarterly.rs`)

### Why `quarterly` Uses a Streaming Projection State Machine
A flat Q1 PIT Parquet panel stores **multiple announced/restated rows per `(instrument, end_date)`** (`end_date`, `announced_on`, `visible_date`, `report_type`, `comp_type`). Loading it through `Pool` would violate `Pool`'s single-authority-per-row invariant; reading the whole file into memory would waste RAM on revisions invisible at `decision_day`.

### Algorithm (`assemble_q1_panel` & `assemble_q1_asof_d1_panel`)
1. **Streaming Projection ($O(R)$ time, $O(N \cdot Q)$ working state)**:
   - Opens the Q1 Parquet file with a `ProjectionMask` restricted strictly to `symbol` + the 5 mandatory audit columns (`Q1_AUDIT_FIELDS`) + requested value fields, streaming `Q1_BATCH_ROWS = 16_384` rows per batch.
   - Admits only rows matching allowed `Q1_REPORT_TYPES` (`1.0 | 4.0 | 5.0`) and `visible_date <= decision_day` (cutoff strictly excludes rows whose `visible_date > decision_day`).
2. **Per-Cell Restatement Winner State Machine**:
   - Maintains `best[(instrument, end_date)] = (max_announced_on, values)`:
     - If `row.announced_on < best.announced_on`: discard (superseded historical filing).
     - If `row.announced_on > best.announced_on`: replace `best` (newer visible restatement).
     - If `row.announced_on == best.announced_on`: compare projected values bit-for-bit; **any divergence fails closed immediately with `DataError::Contract`** (eliminating silent row-order nondeterminism).
3. **D1 As-Of Grid Projection (`assemble_q1_asof_d1_panel`)**:
   - Projects visible quarterly snapshots forward onto the target trading-day grid strictly for dates `d >= visible_date`, leaving pre-disclosure cells as explicit `MissingReason::Missing`.
   - Complexity: $O(R + N \cdot T_{\text{D1}})$ time and $O(N \cdot Q + N \cdot T_{\text{D1}} \cdot C)$ space.
