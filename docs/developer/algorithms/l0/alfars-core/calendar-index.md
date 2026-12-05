# `alfars-core::time` Calendar Pre-Indexing & Query Algorithms

> Layer: **L0a (`alfars-core`)** · Architecture: [time.md](../../../architecture/modules/l0/alfars-core/time.md) · Specification: [time.md](../../../specifications/l0/alfars-core/time.md)

This document specifies the internal data structures and computer-science algorithms used by `CalendarSemantics` to replace $O(N \log N)$ per-query sorting and heap allocation with $O(\log N)$ zero-allocation lookups.

---

## 1. Problem With Naive Scan-and-Sort

In the legacy `temporal.rs` implementation, `CalendarSemantics` stored raw unsorted `Arc<CalendarFacts>` and rebuilt sorted `Vec<TradingDate>` / `Vec<&CalendarDay>` on **every** query (`trading_days_in`, `trading_date_of`, `admitted_trading_day`, `periods_per_year`), plus $O(N)$ linear scans for `day_kind` and `sessions_of`. Calling `trading_date_of` across $M$ bars on a calendar of $N$ days incurred $O(M \cdot N \log N)$ time and $O(M \cdot N)$ temporary heap allocations.

---

## 2. Pre-Indexed Immutable Layout (`CalendarSemantics::new`)

At construction time ($O(N \log N + S \log S)$ once, where $N$ is total days and $S$ is total sessions), `CalendarSemantics::new(&CalendarSet)` builds four flat, cache-friendly read-only arrays:

1. **`day_index: Box<[IndexedDay]>`** (sorted ascending by `date: Date`, deduplicated):
   - Stores `(date: Date, kind: DayKind, sessions_range: Range<usize>)`.
   - Backing sessions are flattened into one contiguous **`session_pool: Box<[SessionWindow]>`** so `sessions_of(date)` returns a zero-allocation slice `&self.session_pool[entry.sessions_range.clone()]`.
2. **`trading_days: Box<[TradingDate]>`** (sorted ascending, strictly deduplicated, containing only days with `!sessions.is_empty()`):
   - Because any closed `DateRange [start, end]` maps to a contiguous subarray of a sorted array, `trading_days_in(window)` returns `&[TradingDate]` with **zero allocation**.
3. **`session_intervals: Box<[SessionInterval]>`** (sorted ascending by `(open, close)`):
   - Each entry holds `(open: Timestamp, close: Timestamp, day: TradingDate, prefix_max_close: Timestamp)` where `prefix_max_close[k] = max_{0 <= i <= k} session_intervals[i].close`.
   - **Why `prefix_max_close`?** Standard binary search on `open` fails if two sessions overlap or a night session from day $D+1$ opens before a late-closing session ends. Maintaining the monotonic prefix maximum `prefix_max_close` enables exact interval-containment lookup in $O(\log S)$ (augmented interval-array trick without allocating a pointer-heavy interval tree).
4. **Lock-free staleness metadata**:
   - `generation: Arc<AtomicU64>` (compared against `built_generation: u64` with `Ordering::Acquire` / `Release` on `CalendarSet::insert`) and `latest_version: Arc<AtomicU8>` (encoding `CalendarVersion` so `check_fresh()` constructs `TemporalError::StaleCalendar { have, current }` without a mutex).

---

## 3. Query Algorithms & Complexity

| Operation | Algorithm | Time | Extra Space |
|---|---|---|---|
| `CalendarSemantics::new` | Flatten days & sessions, sort `day_index`, `trading_days`, `session_intervals`, compute `prefix_max_close` | $O(N \log N + S \log S)$ | $O(N + S)$ (once) |
| `check_fresh` | Single atomic load `generation.load(Acquire) == built_generation` | $O(1)$ | $O(1)$ |
| `day_kind(td)` | `day_index.binary_search_by_key(&td_date, \|d\| d.date)` | $O(\log N)$ | $O(1)$ |
| `sessions_of(td)` | Binary search in `day_index`, slice into `session_pool` | $O(\log N)$ | $O(1)$ (returns `&[SessionWindow]`) |
| `trading_days_in(range)` | Two `partition_point` bounds (`lo = >= start`, `hi = <= end`) on `trading_days` | $O(\log N)$ | $O(1)$ (returns `&[TradingDate]`) |
| `admitted_trading_day(vis)` | `partition_point` on `trading_days` exploiting monotonicity of `vis.admits_day(td)` (all admitted days form a prefix!) | $O(\log N)$ | $O(1)$ |
| `trading_date_of(ts)` | Step 1: interval lookup on `session_intervals` via `hi = partition_point(\|s\| s.open <= ts)`; scan backward while `prefix_max_close > ts` (1 step when sessions are disjoint).<br/>Step 2 (outside session): `partition_point(\|d\| d <= utc_day(ts))` on `trading_days`; if `0`, return `Err(TimestampBeforeCalendar)`. | $O(\log S + \log N)$ (disjoint sessions) | $O(1)$ |
| `periods_per_year(freq)` | Direct read of `trading_days.first()`/`last()` + linear pass over `session_pool` (intraday) or `trading_days` (calendar week/month/quarter counting) | $O(1)$ (`D1`) / $O(S)$ / $O(N)$ | $O(1)$ (`D1`/intraday) / $O(N)$ (calendar sets) |

---

## 4. Correctness Invariants

- **Monotonicity of `admitted_trading_day` binary search**: For both `Research(Date | Instant)` and `PseudoProd(water)`, `VisibilityCtx::admits_day(td)` is monotonically non-increasing over sorted `trading_days` (`true, ..., true, false, ..., false`), so `partition_point(|&td| visibility.admits_day(td))` finds the exact last admitted day in $O(\log N)$ (returning `None` when `idx == 0` or `VisibilityCtx::Prod`).
- **Disjoint & cross-midnight sessions**: In `trading_date_of(ts)`, checking `session_intervals` before falling back to `utc_day(ts)` guarantees that a futures night session belonging to trading day $D$ (opening on calendar day $D - 1$ UTC) resolves to $D$, while any `ts` strictly before the first session and first trading day fails closed with `TimestampBeforeCalendar`.
