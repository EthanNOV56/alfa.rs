# `alfars-lab` Hardened FactorBoard HTTP/1.1 Concurrency, Cross-Process TrialLedger Locking, Desensitized ML Bundle Protocols, Canonical Pipeline Truncation & Pure-Python Oracle

> Layer: **L3 Business / Session & Workflow Orchestrator (`alfars-lab`, Depth-2 L3 Crate)** · Governing ADR: [ADR-020](../../../decisions/ADR-020-l3-session-orchestrator-lab-decomposition.md) · Architecture: [alfars-lab.md](../../../architecture/modules/l3/alfars-lab.md) · Upstream L3 Warehouse: [isolation-locking-mark-sweep-and-declarative.md](../alfars-warehouse/isolation-locking-mark-sweep-and-declarative.md) · Upstream L2 Expr: [cs-fwl-and-qr-solvers.md](../../l2/alfars-expr/cs-fwl-and-qr-solvers.md) · Upstream L2 Diag: [multiple-testing-tearsheet-and-oracle.md](../../l2/alfars-diag/multiple-testing-tearsheet-and-oracle.md) · Upstream L2 Risk: [spectral-and-risk-attribution.md](../../l2/alfars-risk/spectral-and-risk-attribution.md) · Upstream L1 Persistence: [secure-fs-and-atomic-durability.md](../../l1/alfars-persistence/secure-fs-and-atomic-durability.md) · Upstream L0a Codec: [bounded-codec.md](../../l0/alfars-core/bounded-codec.md)

This document specifies the exact concurrency protocols, HTTP/1.1 security parser and cache-coherence guarantees, cross-process read-modify-write locking hierarchy, multiple-testing statistical invariants, desensitized ML bundle permutation and L2 kernel delegation proofs, canonical SHA-256 pipeline fingerprinting and zero-disk PIT truncation invariance theorems, and the independent stdlib-only pure-Python reference oracle for `crates/alfars-lab`:

1. **Section 1 (`factor_board`)**: Hardened `FactorBoardServer` lifecycle, tracked worker `JoinHandle` registry with cooperative shutdown, bounded `250ms` `503 Service Unavailable` rejection, nonblocking `25ms`-polled `TcpListener` accept loop with RAII `RunningGuard`, monotonic `5s` total-request Slowloris deadline + $O(N)$ incremental `\r\n\r\n` scanner, `Arc::ptr_eq` CAS / 404 cache eviction + single-snapshot atomic warehouse reads + fail-closed `500` on lock poison, and RFC 9112 mandatory `Host` DNS-rebinding defense, premature-EOF rejection, exact `16_384`-byte cap, `EINTR` retry, strict ASCII SP + `HTTP/1.0`/`HTTP/1.1` checking, and IPv6 `[::1]` URL normalization.
2. **Section 2 (`trial_ledger` + companion L1 atomic writers)**: Deadlock-free in-process `Mutex` $\to$ cross-process L1 `ExclusiveFileLock` sidecar `.lock` RMW protocol, zero-TOCTOU `ErrorKind::NotFound` direct reads, L1 `write_bytes_atomic` (`0o600`, `sync_parent: true`) across `trial_ledger`, `t2_weights`, and `research_termination`, plus mathematical invariants for monotonic $M_{\text{cum}}$, conservative NaN-penalized BH/BY-FDR (via L2 `alfars-diag`), pairwise aligned strategy correlations, $N_{\text{eff}}$ via L2 `alfars_risk::effective_rank_eigen`, Bailey–López de Prado DSR, and irreversible append-only `TestUnseal` records.
3. **Section 3 (`ml_bundle`)**: Bit-level mathematical comparison of `ml_bundle.rs:230–318` (`CsRank`, `CsRankGauss`, `CsZscore`) against L2 `alfars_expr::kernels::cs::standardize_row_in_place` (including the exact Van der Waerden vs. Hazen plotting-position divergence and caller-backed L2 parameterization that eliminates `alfars-finmath` from `alfars-lab` at 0-ULP parity), deterministic `SplitMix64` Fisher–Yates asset/feature permutation with opaque monotonic date indices, physical trailing `purge_gap` label erasure, exact inverse-scatter de-anonymization, zero-PII `manifest.json` & little-endian domain-separated SHA-256 `bundle_id` via L0a `Sha256Sink`, atomic publication with `unix_mode: Some(0o600)` on `private_key.json`, and L1 `O_NOFOLLOW` anti-TOCTOU verification.
4. **Section 4 (`pipeline` + `pipeline_runner`)**: Canonical key-sorted JSON (`(", ", ": ")` Python parity) and L0a `Sha256Sink` fingerprinting for `PipelineSpec`, `hash_external_factor_tensor`, and `TruncationAuditReport`, formal PIT causality proof for zero-disk in-memory truncation clones (`audit_truncation(..., tol=0.0)`), and shared `(mask, expr)` union deduplication across `run_pipelines_batch`.
5. **Section 5 (Oracle)**: Independent stdlib-only pure-Python reference oracle (`py-alfars/tests/oracles/lab_orchestration_oracle.py`) covering 4 verification families and exact acceptance tolerances.
6. **Section 6**: Time, auxiliary space, and I/O/syscall/network complexity summary table.

> **L3 Depth-2 Session Orchestrator Boundary**: Every algorithm below enforces session-level causality, governance accounting, security framing, or multi-engine workflow coordination downward over L0, L1, L2, and Depth-0/1 L3 planes. Core `alfars-lab` never re-implements L0 scalar math (`alfars-finmath` dropped), raw SHA-256 (`sha2` dropped $\to$ L0a `Sha256Sink`), L1 atomic writes/locks/`O_NOFOLLOW` primitives (`alfars-persistence`), L2 cross-sectional/risk/diagnostic kernels (`alfars-expr`, `alfars-risk`, `alfars-diag`), or passive catalog persistence (`alfars-warehouse::declarative`).

---

## 1. `FactorBoardServer` Hardened Concurrency & HTTP/1.1 Security Protocol (`factor_board`)

`crates/alfars-lab/src/factor_board.rs` embeds a zero-CDN, read-only (`GET`/`HEAD` only) local HTTP/1.1 dashboard over `DeclarativeFactorWarehouse` with strict Train-only OOS firewall and anti-leaderboard `(pillar, display_name, release_id)` ordering. ADR-020 Stage 1b closes **all 6 audited concurrency, DoS, cache-coherence, and HTTP/1.1 protocol defects** without adding `tokio`, `hyper`, or `axum` to `alfars-lab`.

### 1.1 Protocol & Concurrency Constants

| Constant | Value | Role & Invariant |
|---|---|---|
| `MAX_CONCURRENT_CONNECTIONS` | `32` | Upper bound on simultaneous worker permits in `ConnectionGate` (`factor_board.rs:39`) |
| `MAX_REQUEST_BYTES` | `16_384` | Exact hard cap on HTTP request header bytes read prior to `\r\n\r\n` (`factor_board.rs:34`; **0-byte overshoot**) |
| `IO_TIMEOUT` | `5s` | Absolute **total monotonic deadline** (`Instant::now() + 5s`) for reading an entire HTTP request header block, plus response write budget (`factor_board.rs:40`) |
| `WORKER_STOP_POLL` | `100ms` | Per-`read()` socket timeout ceiling inside `read_http_request` so idle/trickling workers observe `stop_flag` within $\le 100\text{ ms}$ |
| `OVERLOAD_503_WRITE_TIMEOUT` | `250ms` | Hard write deadline for `503 Service Unavailable` overload responses so a stalled peer can never block `accept_loop` |
| `ACCEPT_POLL_INTERVAL` | `25ms` | Nonblocking `TcpListener::accept()` sleep cadence on `ErrorKind::WouldBlock` |
| `WAKE_CONNECT_TIMEOUT` | `500ms` | Best-effort loopback self-connect latency hint inside `stop()` (`factor_board.rs:41`) |
| `MAX_FACTORS_LIMIT` | `1_000` | Page size ceiling (`DEFAULT_FACTORS_LIMIT = 200`, `factor_board.rs:35–36`) |
| `MAX_DETAIL_{HISTORY, ALIASES}_LIMIT` | `200` | Detail-view pagination bounds (`factor_board.rs:37–38`) |

### 1.2 Tracked Worker `JoinHandle` Registry, Nonblocking Accept Loop & RAII `RunningGuard` (Defects #1, #2, #3)

#### Baseline Failures (`crates/alfars-lab/src/factor_board.rs`)
1. **Untracked detached workers (`factor_board.rs:368–378`)**: `thread::Builder::new().spawn(...)` discards the returned `JoinHandle<()>`. Calling `FactorBoardServer::stop()` or dropping the server joins only `accept_thread`, leaving in-flight connection workers detached with open `Arc<DeclarativeFactorWarehouse>` handles and filesystem descriptors past teardown.
2. **Unbounded accept-thread `503` write (`factor_board.rs:379–389`)**: When `gate.try_acquire()` returns `None`, `accept_loop` calls `write_response(stream, &json_error(503, ...), false)` directly on the accept thread **with no socket write timeout**. A client advertising a zero TCP receive window stalls `write_all` indefinitely, deadlocking all accepts and preventing `stop()` from joining `accept_thread`.
3. **Blocking accept hang & racy `running` flag (`factor_board.rs:317–331, 351–401`)**: Blocking `listener.incoming()` depends on a single self-connect probe (`TcpStream::connect_timeout(&self.wake_addr, 500ms)`) to unblock `accept()`. If the kernel listen backlog is full or the probe fails, `accept()` hangs permanently; additionally, `running.store(false, Ordering::Release)` at line `400` is skipped if `accept_loop` unwinds.

#### Hardened Lifecycle & Shutdown State Machine

```mermaid
sequenceDiagram
    participant Caller as Caller / Drop
    participant Server as FactorBoardServer
    participant Accept as accept_thread (nonblocking 25ms)
    participant Reg as WorkerRegistry (max 32 handles)
    participant Worker as Connection Worker (100ms poll)

    Caller->>Server: stop() [idempotent]
    Server->>Server: already = stop_flag.swap(true, AcqRel)
    opt !already
        Server-->>Accept: best-effort wake connect (500ms hint)
    end
    Accept->>Accept: observes stop_flag (within 25ms) and breaks
    Accept->>Accept: RunningGuard::drop clears running=false
    Server->>Accept: accept_thread.join() [0 new workers possible]
    Server->>Reg: lock and std::mem::take handles
    loop Every remaining worker handle
        Worker->>Worker: read() wakes (within 100ms), sees stop_flag, returns EmptyClose
        Worker->>Worker: drop(ConnectionPermit), exit
        Server->>Worker: handle.join()
    end
    Server-->>Caller: Return (0 live threads, listener closed)
```

1. **Nonblocking Accept Loop + RAII `RunningGuard` (Defect #3)**:
   - In `FactorBoardServer::start()`, call `listener.set_nonblocking(true)` before spawning `"alfars-factor-board"`.
   - Instantiate `let _running_guard = RunningGuard(Arc::clone(&running));` as the **first statement** in `accept_loop`, where `impl Drop for RunningGuard { fn drop(&mut self) { self.0.store(false, Ordering::Release); } }`. Even under panic unwinding, `running` transitions strictly to `false`.
   - Poll `listener.accept()` in a loop checking `stop_flag.load(Ordering::Acquire)` before and after every accept:
     - `Ok((stream, _))`: Immediately call `stream.set_nonblocking(false)` (mandatory on BSD/macOS where accepted sockets can inherit `O_NONBLOCK` from a nonblocking listener; harmless and explicit on Linux/Windows). If `stop_flag.load(Ordering::Acquire)`, drop `stream` and `break`.
     - `Err(e) if e.kind() == ErrorKind::WouldBlock`: Sleep `ACCEPT_POLL_INTERVAL = 25ms` and re-check `stop_flag`.
     - `Err(e) if e.kind() == ErrorKind::Interrupted`: Retry immediately without sleeping (`EINTR`).
     - Other `Err(e)`: Log at `tracing::debug!` and sleep `10ms` before retrying.
   - `stop()` sets `stop_flag.swap(true, Ordering::AcqRel)` and performs the best-effort `TcpStream::connect_timeout(&self.wake_addr, WAKE_CONNECT_TIMEOUT)` only as a low-latency wakeup optimization; correctness and bounded termination ($\le 25\text{ ms}$) rely strictly on nonblocking polling + `stop_flag`.
2. **Bounded `250ms` `503` Overload Write (Defect #2)**:
   - When `gate.try_acquire()` returns `None` (`active >= MAX_CONCURRENT_CONNECTIONS`), configure `stream.set_write_timeout(Some(OVERLOAD_503_WRITE_TIMEOUT))` (`250ms`) and `stream.set_nodelay(true)` (best-effort), then write the pre-formatted `503 Service Unavailable` response under an explicit monotonic `Instant::now() + 250ms` deadline (`write_all_bounded` retrying only `ErrorKind::Interrupted` while `Instant::now() < deadline` and `!stop_flag.load(Ordering::Acquire)`). If the socket stalls or returns `WouldBlock`/`TimedOut`, drop `stream` immediately and resume `accept_loop`.
3. **Bounded Tracked Worker Registry & Cooperative Join (Defect #1)**:
   - `WorkerRegistry` holds `Mutex<Vec<WorkerSlot>>` where `WorkerSlot { done: Arc<AtomicBool>, handle: JoinHandle<()> }`.
   - Each worker wraps its completion in an RAII `WorkerDoneGuard(Arc<AtomicBool>)` that sets `done.store(true, Ordering::Release)` on drop (normal return or unwind) *before* releasing its `ConnectionPermit`.
   - Before inserting a newly spawned worker in `accept_loop`, reap all slots with `slot.done.load(Ordering::Acquire) == true` (removing them from the `Vec` under lock, dropping the lock, and calling `slot.handle.join()`). Because at most `MAX_CONCURRENT_CONNECTIONS = 32` permits can be live simultaneously, the registry holds at most $32$ active handles (zero unbounded vector growth over long server uptimes!).
   - In `FactorBoardServer::stop()` (and `Drop`, which calls `self.stop()`):
     1. Signal `stop_flag = true` and issue best-effort wake connect.
     2. Join `accept_thread` first — establishing the happens-before barrier that **no further workers will ever be pushed** to `WorkerRegistry`.
     3. Take all remaining `WorkerSlot`s from `WorkerRegistry` (dropping the mutex before joining to avoid holding any lock across `JoinHandle::join()`), join every handle, and clear `running = false`.
   - **Zero-Leak Invariant**: When `stop()` returns, `accept_thread` is joined, `active == 0`, every spawned connection worker has exited and been joined, and `listener` has been dropped (releasing the TCP port immediately).

### 1.3 Monotonic `5s` Slowloris Deadline & $O(N)$ Incremental `\r\n\r\n` Header Scanner (Defect #4)

#### Baseline Failures (`factor_board.rs:425–489, 546–551`)
- Setting `stream.set_read_timeout(Some(Duration::from_secs(5)))` once applies a **per-syscall** timeout: a Slowloris client trickling 1 byte every `4.9s` resets the timer up to `16_384` times, holding a connection permit for $\approx 22.75\text{ hours}$.
- Calling `find_header_end(&buf)` from byte `0` after every read performs $\sum_{i=1}^{N} i = \Theta(N^2)$ work ($\approx 1.34 \times 10^8$ byte checks for 1-byte chunks up to `16 KiB`).

#### Hardened Read & Scan Algorithm
Given `stream: &mut TcpStream`, `stop_flag: &AtomicBool`:
1. Establish a single monotonic deadline at connection entry:
   $$t_{\text{deadline}} = \texttt{Instant::now()} + \texttt{IO\_TIMEOUT} \qquad (\texttt{IO\_TIMEOUT} = 5\text{ s})$$
2. Allocate `buf: Vec<u8>` with initial capacity `1_024`, fixed stack `chunk = [0u8; 1_024]`, and `header_end: Option<usize> = None`.
3. Loop while `header_end.is_none()`:
   - **Cooperative stop check**: If `stop_flag.load(Ordering::Acquire)` $\implies$ return `ReadRequestOutcome::EmptyClose`.
   - **Absolute budget check**: Compute `remaining = t_deadline.checked_duration_since(Instant::now())`. If `None` or `remaining.is_zero()`:
     - If `buf.is_empty()` $\implies$ return `EmptyClose`; else return **`408 Request Timeout`**.
   - **Shrinking bounded read timeout**: `let step_timeout = remaining.min(WORKER_STOP_POLL);` (`100ms`), `stream.set_read_timeout(Some(step_timeout))`.
   - **Exact cap read slice (zero overshoot, Defect #6)**:
     $$r_{\max} = \min\!\big(\texttt{chunk.len()},\; (\texttt{MAX\_REQUEST\_BYTES} + 1) - \texttt{buf.len()}\big)$$
     Read strictly into `&mut chunk[..r_max]`.
   - **Outcome dispatch**:
     - `Ok(0)`: If `buf.is_empty()` $\implies$ `EmptyClose`; else (premature EOF before `\r\n\r\n`) $\implies$ **`400 Bad Request`** (Defect #6).
     - `Ok(n)`:
       - Let `prev_len = buf.len()`; append `&chunk[..n]`.
       - **Incremental $O(N)$ terminator scan**:
         $$\texttt{scan\_start} = \texttt{prev\_len.saturating\_sub}(3)$$
         Search `buf[scan_start..]` for the first 4-byte window `b"\r\n\r\n"`. If found at relative index `rel`, set `header_end = Some(scan_start + rel)` and `break`.
       - If `header_end.is_none() && buf.len() > MAX_REQUEST_BYTES` $\implies$ return **`431 Request Header Fields Too Large`** (`"HTTP request headers exceed 16 KiB limit"`).
     - `Err(e) if e.kind() == ErrorKind::Interrupted`: `continue` (`EINTR` retry, Defect #6).
     - `Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut)`: `continue` (loop head re-evaluates `stop_flag` and monotonic `t_deadline`, returning `408` iff `Instant::now() >= t_deadline`).
     - Any other `Err(_)`: return `EmptyClose`.
4. **Correctness & Complexity Proof**:
   - *Cross-boundary completeness*: Suppose the terminator `b"\r\n\r\n"` begins at byte offset $p$ and was not yet complete in `buf[..prev_len]`. Then $p + 4 > \text{prev\_len} \iff p \ge \text{prev\_len} - 3 = \texttt{scan\_start}$. Therefore `buf[scan_start..]` is guaranteed to contain every newly completed 4-byte terminator regardless of chunk split (`1+3`, `2+2`, `3+1`, or `4+0`).
   - *Exact linear bound*: Each appended byte participates in at most $4$ comparisons across all iterations, bounding total scan work strictly to $\le 4 \cdot (\texttt{MAX\_REQUEST\_BYTES} + 1) = 65{,}540$ byte operations ($O(N)$) and total buffer allocation strictly to $\le 16{,}385$ bytes.
   - *Slowloris wall-clock bound*: Because `t_deadline` is captured once from the monotonic clock and never extended, a connection permit can be held for reading at most `5s` regardless of trickle rate.

### 1.4 Warehouse Cache Coherence, `Arc::ptr_eq` CAS Eviction & Single-Snapshot Atomic Reads (Defect #5)

#### Baseline Failures (`factor_board.rs:87–136, 884–956`; `declarative.rs:1459–2170`)
1. **Blind cache eviction race (`factor_board.rs:120–127`)**: Removing `guard.remove(asset)` after `wh.reload()` fails can evict a newer `Arc<DeclarativeFactorWarehouse>` inserted concurrently by another thread.
2. **404 cache leak (`factor_board.rs:101–107`)**: Returning `404` when an asset class disappears from disk never evicts the stale cached `Arc` from `BoardState::warehouses`.
3. **Silent `Mutex` poison swallowing (`factor_board.rs:124, 132`)**: `if let Ok(mut guard) = self.warehouses.lock()` silently drops poison errors instead of failing closed with `500 Internal Server Error`.
4. **Torn multi-lock HTTP snapshots (`factor_board.rs:884–901, 938–950`)**:
   - `handle_asset_factors` calls `wh.summary()` and then `wh.list_filtered(...)`, each acquiring `wh.state_lock` separately (`crates/alfars-warehouse/src/declarative.rs:1953, 2115`). A concurrent writer committing between the two locks produces inconsistent `summary.m_cum` vs. `page.m_cum` / `records`.
   - `handle_factor_detail` calls `wh.get(release_id)`, `wh.history(...)`, and `wh.aliases(...)` across **three** independent `state_lock` acquisitions (`declarative.rs:1818, 1836, 1881`), allowing torn `(record, history, aliases)` or mid-request `200`/`404` split.

#### Hardened Cache & Snapshot Protocol
1. **Fail-Closed Poison Handling**: Define `fn cache_poison_500() -> HttpResponse { json_error(500, "Internal Server Error", "factor board warehouse cache lock poisoned") }`. Every `self.warehouses.lock()` site returns `Err(cache_poison_500())` on poison — zero `if let Ok(...)` suppression.
2. **404 Cache Eviction**: When `list_asset_classes(&self.store_dir)` does not contain `asset`, lock `self.warehouses` (returning `500` on poison), call `guard.remove(asset)`, and then return `404 Not Found`.
3. **`Arc::ptr_eq` CAS Cache Eviction**: When `cached = Some(wh)` fails `wh.reload()`, re-acquire `self.warehouses.lock().map_err(|_| cache_poison_500())?` and execute:
   ```rust
   if guard.get(asset).is_some_and(|current| Arc::ptr_eq(current, &wh)) {
       let _ = guard.remove(asset);
   }
   ```
   A fresher handle inserted concurrently by another worker has a distinct `Arc` allocation address (`!Arc::ptr_eq`) and is preserved intact.
4. **Coherent Fresh Insert**: After `DeclarativeFactorWarehouse::open_readonly(...)`, lock `self.warehouses.map_err(|_| cache_poison_500())?`, insert `Arc::clone(&handle)`, and return `Ok(handle)`.
5. **Single-Snapshot Atomic Reads per HTTP Request**:
   - `DeclarativeFactorWarehouse` loads/refreshes its `DeclarativeWarehouseState` **once per HTTP request** under a single `state_lock` acquisition, computing all fields of a compound response from that immutable snapshot:
     - **`GET /api/assets/{asset}/factors`**: Single snapshot produces `(DeclarativeWarehouseSummary, DeclarativeFactorPage)` simultaneously (`summary_and_list_filtered`), guaranteeing `summary.m_cum == page.m_cum` and exact membership consistency between `summary.{admitted_alpha_count, admitted_context_count, graveyard_count}` and `records`.
     - **`GET /api/assets/{asset}/factors/{release_id}`**: Single snapshot produces `(DeclarativeFactorRecord, DeclarativeFactorHistory, Vec<DeclarativeAliasRecord>)` simultaneously (`detail_snapshot`), guaranteeing `history.current == record` and consistent alias/event visibility with zero torn reads.

### 1.5 RFC 9112 Mandatory `Host` DNS-Rebinding Guard, Strict Request-Line Syntax & IPv6 URL Formatting (Defect #6)

#### Strict Request-Line & Header Parsing Rules (`read_http_request`)
Given the UTF-8 header block `header_str` strictly preceding the verified `\r\n\r\n` terminator:

1. **CRLF Splitting & Strict ASCII SP Request Line**:
   - Split `header_str` strictly on `"\r\n"` (rejecting any bare `\r` or bare `\n` inside header lines with `400 Bad Request`).
   - Split `request_line` strictly on single ASCII space `' '` (`0x20`), rejecting tabs (`\t`), consecutive spaces, leading/trailing spaces, or != 3 tokens with `400 Bad Request`:
     - `method`: `"GET"` $\to$ `is_head = false`; `"HEAD"` $\to$ `is_head = true`; any valid HTTP token outside `{"GET", "HEAD"}` $\to$ **`405 Method Not Allowed`** with `Allow: GET, HEAD` (wait — validate syntax, version, and `Host` header *before* or alongside method dispatch so malformed/DNS-rebound requests never bypass security checks!).
     - `target`: must start with `'/'` (origin-form per RFC 9112 §3.2.1; rejects absolute-URI proxy probing and empty targets with `400`).
     - `version`: **exact match** `version == "HTTP/1.1" || version == "HTTP/1.0"`. Reject `HTTP/1.9`, `HTTP/2.0`, or arbitrary `HTTP/1.*` prefixes with `400 Bad Request`.
2. **RFC 9112 §3.2 Mandatory `Host` Validation & DNS-Rebinding Allowlist**:
   - Parse every subsequent header line `name: value` (reject lines lacking `':'` or containing whitespace in `name` with `400`).
   - Track `host_header: Option<&str>` for header names matching `name.eq_ignore_ascii_case("host")`:
     - **Duplicate `Host` header** (`host_header.is_some()`): immediately return **`400 Bad Request`** (`"duplicate Host header"`).
     - **Missing `Host` header**: immediately return **`400 Bad Request`** (`"missing Host header"`; mandatory in RFC 9112 §3.2 for HTTP/1.1 and enforced uniformly to prevent HTTP/1.0 DNS-rebinding bypasses against localhost!).
   - **Host Authority Parsing (`parse_host_header(raw_value) -> Result<(String, Option<u16>), ()>`)**:
     - Trim optional HTTP OWS (`' '` and `'\t'`), reject empty values or values containing whitespace, `'/'`, `'@'`, or control characters (`400`).
     - If starting with `'['` (IPv6 literal): locate matching `']'`, extract inner lowercase IPv6 literal `h`, allow optional `:port` strictly after `']'` parsed as `u16` (rejecting non-numeric or leading-`+` ports with `400`), returning `(format!("[{h}]"), port)`.
     - Otherwise: split on at most one `':'` (`host` + optional `u16` `port`; multiple colons without brackets $\to$ `400`), lowercase ASCII `host` (stripping a single trailing `'.'` FQDN root dot if present or rejecting invalid host chars).
     - If `port` is `Some(p)` and `p != bound_port` $\implies$ reject (**`403 Forbidden`** / **`400 Bad Request`** — prevents cross-port origin spoofing).
   - **Allowed Host Set (Computed Once at `FactorBoardServer::start()` from `(config.host, bound_addr)`)**:
     - Normalize `bare_host = config.host.trim().trim_start_matches('[').trim_end_matches(']').to_ascii_lowercase()`.
     - **Loopback bind** (`bound_addr.ip().is_loopback()`, e.g., `127.0.0.1`, `::1`, `localhost`):
       $$\mathcal{H}_{\text{allow}} = \big\{\texttt{"127.0.0.1"},\; \texttt{"localhost"},\; \texttt{"[::1]"}\big\}$$
     - **Explicit non-loopback bind** (`bound_addr.ip()` specific non-unspecified address):
       $$\mathcal{H}_{\text{allow}} = \big\{\text{fmt\_host}(bare\_host),\; \text{fmt\_ip}(bound\_addr.ip())\big\}$$
       where `fmt_ip` brackets IPv6 addresses (`"[...]"`).
     - **Wildcard bind** (`0.0.0.0` or `::`): allow loopback set $\cup \{\text{fmt\_host}(bare\_host)\}$ plus explicitly configured hostnames, rejecting arbitrary external DNS-rebinding domains (`evil.com`, `127.0.0.1.attacker.test`).
     - Any syntactically valid `Host` whose normalized host $\notin \mathcal{H}_{\text{allow}}$ is rejected with **`403 Forbidden`** (`"disallowed Host header (DNS rebinding protection)"`).
3. **IPv6 URL Normalization (`factor_board.rs:298–304`)**:
   - In `FactorBoardServer::start()`, strip any outer brackets from `config.host` (`let normalized = trimmed.strip_prefix('[').and_then(|s| s.strip_suffix(']')).unwrap_or(trimmed);`) so both `"::1"` and `"[::1]"` store canonical bare `self.host = "::1"`, bind `TcpListener::bind((self.host.as_str(), config.port))` cleanly, and format `url()` identically as:
     $$\texttt{url()} = \begin{cases} \texttt{format!("http://[{}]:{}/", self.host, self.port)} & \text{if } \texttt{self.host.contains(':')} \\ \texttt{format!("http://{}:{}/", self.host, self.port)} & \text{otherwise} \end{cases}$$
     guaranteeing `"http://[::1]:<port>/"` and eliminating `"http://[[::1]]:<port>/"` double-bracketing.

#### Complete HTTP Status Code & Security Matrix

| Condition / Probe | Required HTTP Status | Key Headers / Invariant |
|---|---|---|
| Valid `GET /` or `GET /api/*` with allowed `Host` | `200 OK` | `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Cache-Control: no-store`, `Content-Security-Policy: default-src 'self' ...`, `Connection: close` |
| Valid `HEAD /` or `HEAD /api/*` | `200 OK` | Exact `Content-Length` of `GET` body, `0` body bytes sent |
| Non-`GET`/`HEAD` (`POST`/`PUT`/`DELETE`/`PATCH`/`OPTIONS`) with valid `Host` | `405 Method Not Allowed` | `Allow: GET, HEAD` |
| Missing `Host`, duplicate `Host`, bare LF / invalid header syntax, invalid version (`HTTP/1.9`), tab delimiter, path not starting with `/`, malformed `%` escape, `..` path segment | `400 Bad Request` | Fail closed before warehouse lookup |
| Premature EOF (`Ok(0)` with `!buf.is_empty()` and no `\r\n\r\n`) | `400 Bad Request` | Never falls through to parser |
| Disallowed `Host` (DNS rebinding, e.g., `Host: evil.example:8765`, wrong port) | `403 Forbidden` | Rejected before routing or warehouse I/O |
| Request headers exceeding `MAX_REQUEST_BYTES = 16_384` without `\r\n\r\n` | `431 Request Header Fields Too Large` | Buffered bytes strictly $\le 16{,}385$ (`0` overshoot) |
| Slowloris / incomplete headers past `5s` total monotonic deadline | `408 Request Timeout` | Permit released within $\le 5\text{ s}$ wall-clock |
| Active connections at `MAX_CONCURRENT_CONNECTIONS = 32` | `503 Service Unavailable` | Written under bounded `250ms` timeout |
| Deleted/missing asset class | `404 Not Found` | Stale `Arc` evicted from `BoardState::warehouses` |
| Poisoned `BoardState::warehouses` or `DeclarativeFactorWarehouse` mutex | `500 Internal Server Error` | Explicit JSON error, never swallowed |

---

## 2. Cross-Process `TrialLedger` RMW Locking & Multiple-Testing Accounting (`trial_ledger`)

`crates/alfars-lab/src/trial_ledger.rs` implements the opt-in (`TrialLedgerMode::Off` default = zero disk I/O), asset-scoped 3-ledger multiple-testing governance system (`factor_ledger.json`, `strategy_ledger.json`, `test_unseal_ledger.json`).

### 2.1 Deadlock-Free Cross-Process RMW Lock Hierarchy & Zero-TOCTOU Persistence (Defect #9)

#### Baseline Failures (`trial_ledger.rs:383–416, 568–944`)
1. **Zero cross-process mutual exclusion (`trial_ledger.rs:505, 580, 689, 897`)**: `self.io_lock: Mutex<()>` only serializes threads sharing the **same** `TrialLedger` instance. Concurrent worker processes or distinct `AlfarsLab` instances targeting the same `store_dir` execute unsynchronized Read-Modify-Write cycles, silently dropping appended trials and **undercounting $M_{\text{cum}}$** (falsely inflating statistical significance in BH/BY-FDR and DSR).
2. **Exists-then-read TOCTOU (`trial_ledger.rs:383–392`)**: `if !path.exists() { return Ok(None); } fs::read(path)` introduces a check-then-use race instead of matching `ErrorKind::NotFound` directly.

#### Hardened RMW Lock Ordering Protocol

Every mutating ledger method (`record_factor_trial`, `record_strategy_trial`, `record_test_unseal`) follows a **strict 6-step total lock order** per sidecar lock file `<store_dir>/<sanitized_asset>/<ledger_file>.lock` (`factor_ledger.json.lock`, `strategy_ledger.json.lock`, `test_unseal_ledger.json.lock`):

```mermaid
flowchart LR
    M0["0. Validate mode == Record & OOS boundary (0 disk I/O on Off/Readonly/Lookahead)"] --> M1["1. Acquire in-process self.io_lock.lock() (poison -> fail-closed Err)"]
    M1 --> M2["2. Ensure store_dir/asset/ exists & acquire L1 ExclusiveFileLock (.lock sidecar, bounded backoff on Busy)"]
    M2 --> M3["3. Direct fs::read(&path) (NotFound -> empty ledger; 0 path.exists() TOCTOU)"]
    M3 --> M4["4. Check dedup key (Train/Val) or unconditional append (TestUnseal)"]
    M4 --> M5["5. L1 write_bytes_atomic(path, json, unix_mode=0o600, sync_parent=true)"]
    M5 --> M6["6. Drop ExclusiveFileLock -> Drop MutexGuard (reverse lock order)"]
```

1. **Pre-Lock Guards (Zero Disk I/O)**:
   - `TrialLedgerMode::Off` returns `Ok(false)` immediately without creating directories or lock files.
   - `TrialLedgerMode::Readonly` returns `Err(LabError::Internal(...))` without touching disk.
   - `enforce_is_val_boundary(&record.eval_window.1, role)` checks `eval_window.1 <= is_val_max_date` and fails closed with `LabError::Lookahead` *before* acquiring any lock.
2. **Level 1 — In-Process Mutex**: Lock `self.io_lock` (mapping poison to `LabError::Internal`).
3. **Level 2 — Cross-Process L1 `ExclusiveFileLock` (`crates/alfars-persistence/src/atomic/lock.rs:130–171`)**:
   - Create parent directory `<store_dir>/<sanitized_asset>` (`fs::create_dir_all`) strictly in `Record` mode.
   - Acquire `ExclusiveFileLock::try_acquire(&lock_path)`:
     - **Unix**: Anchors parent via `UnixStableDirectory::open`, opens/creates sidecar `.lock` with `O_NOFOLLOW | O_CLOEXEC` (`mode 0o600`, `nlink == 1`), and issues non-blocking `flock(LOCK_EX | LOCK_NB)`.
     - **Windows**: Anchors parent via `WindowsStableDirectory::open`, opens sidecar with `FILE_FLAG_OPEN_REPARSE_POINT (0x0020_0000)`, and issues non-blocking `File::try_lock()`.
   - **Bounded Contention Retry**: Because `ExclusiveFileLock::try_acquire` is intentionally non-blocking (`Err(PersistenceError::Busy(_))` on contention), `trial_ledger` retries `Busy` with capped exponential backoff (`1ms`, `2ms`, `4ms`, ..., capped at `50ms`) up to a bounded monotonic wait budget (`LOCK_ACQUIRE_TIMEOUT = 10s`), returning an explicit `LabError::Internal("trial ledger cross-process lock timed out")` if still held. Non-`Busy` errors (`Integrity`, `Io`) fail closed immediately without retry.
   - **Deadlock-Freedom Proof**: Every transaction locks **at most one** ledger file at a time (`factor` $\perp$ `strategy` $\perp$ `test_unseal`) and always acquires `io_lock` strictly before `ExclusiveFileLock`, releasing in exact LIFO order (`Drop` of `ExclusiveFileLock` $\to$ `Drop` of `MutexGuard`). Hence no cycle can exist in the wait-for graph across threads or processes.
4. **Zero-TOCTOU Direct Read**:
   - Replace `read_json_if_exists` (`trial_ledger.rs:383–400`) with direct `match fs::read(path)`:
     - `Ok(bytes)` $\to$ `serde_json::from_slice(&bytes)`
     - `Err(e) if e.kind() == std::io::ErrorKind::NotFound` $\to$ `Ok(None)`
     - `Err(e)` $\to$ `Err(LabError::Internal(...))`
5. **Monotonic Append / Deduplication**:
   - Train/Val: scan `file_data.records` for `dedup_key()`; if present, return `Ok(false)` (0 writes); otherwise `push(record)`.
   - TestUnseal: unconditionally `push(record)` (zero deduplication).
6. **Durable Atomic Publication via L1 `write_bytes_atomic` (`crates/alfars-persistence/src/atomic.rs:105–238`)**:
   - `AtomicWriteOptions { create_parents: true, unix_mode: Some(0o600), sync_parent: true }`: stages to unique `.{name}.{pid}.{seq}.{nonce}.tmp` (`O_CREAT | O_EXCL | O_NOFOLLOW`, mode `0o600`) $\to$ `write_all` $\to$ `file.sync_all()` $\to$ atomic `renameat` replacement (Windows `MoveFileEx(WRITE_THROUGH)` + `.bak` rollback) $\to$ parent directory `fsync`.
   - Readers (`query_factor_ledger`, `query_strategy_ledger`, `query_test_unseals`) use direct `NotFound`-matching `fs::read` (under `io_lock`), observing strictly complete atomic JSON snapshots with zero torn reads and zero write-side `.lock` creation in `Readonly` mode.

#### Companion L1 Atomic Write Migrations (Defects #7 & #9b)

| Baseline Location | Baseline Defect | Stage 1b L1 Replacement |
|---|---|---|
| `crates/alfars-lab/src/t2_weights.rs:337–347` | Hand-rolled `atomic_write`: deterministic `path.with_extension("tmp")` + `fs::write` + `fs::rename` (zero `fsync`, zero unique temp name, zero parent sync $\implies$ concurrent writer race & torn crash recovery) | Delete `atomic_write`; call `alfars_persistence::atomic::write_bytes_atomic(path, bytes, &AtomicWriteOptions { create_parents: true, unix_mode: Some(0o600), sync_parent: true })` |
| `crates/alfars-lab/src/research_termination.rs:104–118` | `write_sidecar`: non-atomic `OpenOptions::create_new(true)` writing directly to target path (crash mid-write leaves a truncated file that permanently blocks future `create_new` attempts) | Serialize into `Vec<u8>` and publish via `alfars_persistence::atomic::publish_bytes_no_replace` (or `write_bytes_atomic` when overwrite is intended), preserving crash-atomic temp+`sync_all`+parent-`fsync` guarantees |

### 2.2 Multiple-Testing Statistical & Governance Invariants (`trial_ledger.rs:427–500, 605–944`)

1. **Unbypassable OOS Firewall**:
   - `enforce_is_val_boundary`: If `config.is_val_max_date = Some(D_max)` (non-empty), any Train/Val record with `eval_window.1 > D_max` (ISO-8601 lexicographic order) fails closed with `LabError::Lookahead`.
   - `query_factor_ledger` and `query_strategy_ledger` reject `TrialSplitRole::Test` with `LabError::Lookahead` and never access `test_unseal_ledger.json`.
2. **Train Factor Ledger — Monotonic $M_{\text{cum}}$ & Conservative BH/BY-FDR Delegation**:
   - **Deduplication Key**: 5-tuple `(dataset_fingerprint, eval_window.0, eval_window.1, label_spec, canonical_expr_ast_hash)`.
   - **Strict Monotonicity**: Because writes are strictly append-only under cross-process `ExclusiveFileLock`, for any sequence of record calls $t_1 \le t_2$ across $P \ge 1$ concurrent processes:
     $$M_{\text{cum}}(t_2) \ge M_{\text{cum}}(t_1), \qquad \sum_{\text{unique } k} \mathbb{1}[\text{recorded}(k)] = M_{\text{cum}}$$
     with zero lost updates.
   - **Conservative Non-Finite $p$-Value Penalty (`trial_ledger.rs:431–458`)**: Before delegating to L2 `alfars_diag::{bh_fdr_nan_safe, by_fdr_nan_safe}`, every record's $p$-value is mapped to:
     $$\tilde{p}_i = \begin{cases} \operatorname{clamp}(p_i,\, 0.0,\, 1.0) & \text{if } p_i \text{ is finite} \\ 1.0 & \text{if } p_i \text{ is non-finite} \end{cases}$$
     This guarantees failed/degenerate factor trials **still count toward the cumulative multiple-testing family size $m = M_{\text{cum}}$** rather than being silently excluded.
   - **L2 Step-Up BH & BY Equations (`crates/alfars-diag/src/multiple_testing.rs:59–112`)**: Sort $\tilde{p}_{(1)} \le \tilde{p}_{(2)} \le \dots \le \tilde{p}_{(m)}$ (tie-break by ascending index); with $c_{\text{BH}}(m) = 1$ and $c_{\text{BY}}(m) = H_m = \sum_{k=1}^{m} \frac{1}{k}$:
     $$q_{(k)} = \operatorname{clamp}\!\left(\min_{j \in \{k,\dots,m\}} \frac{\tilde{p}_{(j)} \cdot m \cdot c(m)}{j},\; 0.0,\; 1.0\right)$$
     After step-up adjustment, entries whose original $p_i$ was non-finite are restored to `f64::NAN`.
   - **Invariants**: For every finite $p_i \in [0, 1]$, $0 \le p_i \le q_i^{\text{BH}} \le q_i^{\text{BY}} \le 1$, and order monotonicity holds: $p_a \le p_b \implies q_a^{\text{BH}} \le q_b^{\text{BH}}$ and $q_a^{\text{BY}} \le q_b^{\text{BY}}$.
3. **Val Strategy Ledger — Pairwise Aligned Correlation, L2 `effective_rank_eigen` & Cumulative DSR (`trial_ledger.rs:461–500, 717–879`)**:
   - **Deduplication Key**: 5-tuple `(dataset_fingerprint, eval_window.0, eval_window.1, pipeline_fingerprint, exec_fingerprint)`.
   - **Pairwise Date-Aligned Return Correlation Matrix $R \in \mathbb{R}^{K \times K}$**:
     - Each strategy builds a deterministic `BTreeMap<&str, f64>` of finite `(date, return)` pairs so floating-point summation order is strictly ascending by ISO date.
     - $R_{ii} = 1.0$; for $i < j$, iterate overlapping keys of the smaller map against the larger map and compute $R_{ij} = R_{ji} = \texttt{alfars\_diag::pearson\_corr}(x, y).\texttt{unwrap\_or}(0.0)$.
   - **Effective Independent Trials ($N_{\text{eff}}$)**:
     - *Correlation-based*:
       $$N_{\text{eff,corr}} = \begin{cases} 1.0 & K \le 1 \\ \operatorname{clamp}\!\left(1 + (K - 1)\!\left(1 - \frac{2}{K(K-1)} \sum_{0 \le i < j < K} \max(R_{ij}, 0)\right),\; 1.0,\; K\right) & K \ge 2 \end{cases}$$
     - *Primary eigenvalue participation ratio via L2 `alfars_risk::effective_rank_eigen(&corr_matrix, K)` (`crates/alfars-risk/src/spectral.rs:211–252`)*: Symmetrize $R$, compute symmetric eigenvalues $\{\lambda_i\}_{i=1}^K$, set $\lambda_{\max} = \max(0, \max_i \lambda_i)$, rescale $u_i = \lambda_i / \lambda_{\max}$ for all $\lambda_i > 0$ (preventing overflow/underflow):
       $$N_{\text{eff}} = N_{\text{eff,eigen}} = \begin{cases} 0.0 & K = 0 \\ 1.0 & K = 1 \lor \lambda_{\max} \le 0 \\ \operatorname{clamp}\!\left(\frac{\left(\sum_{\lambda_i > 0} u_i\right)^2}{\sum_{\lambda_i > 0} u_i^2},\; 1.0,\; K\right) & \text{otherwise} \end{cases}$$
   - **Cross-Trial Sharpe Dispersion & Effective Trial Count (`trial_ledger.rs:836–855`)**:
     - Sample standard deviation (`ddof = 1`) across all finite `sharpe_ann` values ($\hat{\sigma}_{\text{SR,ann}} = 0.0$ if $< 2$ finite strategies):
       $$\hat{\sigma}_{\text{SR,ann}} = \sqrt{\frac{1}{m_s - 1}\sum_{i=1}^{m_s}\big(\widehat{\text{SR}}_i - \overline{\text{SR}}\big)^2}$$
     - Discrete effective trial count passed to DSR:
       $$N_{\text{trials}} = \begin{cases} 1 & K \le 1 \lor N_{\text{eff}} \le 1.0 + 10^{-12} \\ \max\!\big(1,\; \lceil N_{\text{eff}} \rceil\big) & \text{otherwise} \end{cases}$$
   - **Bailey & López de Prado (2014) Cumulative DSR via L2 `alfars_diag::deflated_sharpe_from_moments` (`multiple_testing.rs:203–259`)**:
     With `PERIODS_PER_YEAR = 252.0`, $\widehat{\text{SR}} = \widehat{\text{SR}}_{\text{ann}} / \sqrt{252}$, $\sigma_{\text{SR}} = \max(\hat{\sigma}_{\text{SR,ann}}, 0) / \sqrt{252}$, $\kappa = \gamma_4 + 3$, and Euler–Mascheroni constant $\gamma = \texttt{std::f64::consts::EULER\_GAMMA}$:
     $$\text{SR}^* = \begin{cases} 0 & N_{\text{trials}} \le 1 \\ \sigma_{\text{SR}} \left[(1 - \gamma)\,\Phi^{-1}\!\left(1 - \frac{1}{N_{\text{trials}}}\right) + \gamma\,\Phi^{-1}\!\left(1 - \frac{1}{N_{\text{trials}}\, e}\right)\right] & N_{\text{trials}} > 1 \end{cases}, \qquad \text{SR}^*_{\text{ann}} = \text{SR}^* \sqrt{252}$$
     $$D = \max\!\left(1 - \gamma_3 \widehat{\text{SR}} + \frac{\kappa - 1}{4} \widehat{\text{SR}}^2,\; 10^{-12}\right), \qquad \text{DSR} = \operatorname{clamp}\!\left(\Phi\!\left(\frac{(\widehat{\text{SR}} - \text{SR}^*)\sqrt{n_{\text{obs}} - 1}}{\sqrt{D}}\right),\; 0.0,\; 1.0\right)$$
     Returns `(f64::NAN, f64::NAN)` whenever $n_{\text{obs}} < 3$ or any input moment is non-finite.
4. **Irreversible Append-Only `TestUnseal` Log (`trial_ledger.rs:321–335, 886–944`)**:
   - Stores strictly 4 metadata fields: `strategy_fingerprint`, `eval_window`, `pre_registered_gate_meta`, `recorded_at`. Zero Test returns, zero Test Sharpe/IC metrics.
   - Zero deduplication, zero deletion/truncation API: every `record_test_unseal` call under `Record` mode strictly increments `n_test_unseals` by `+1` atomically under `ExclusiveFileLock`.

---

## 3. Desensitized `ml_bundle` Permutation, L2 CS Delegation & Secret-File Security (`ml_bundle`)

`crates/alfars-lab/src/ml_bundle.rs` exports zero-PII NumPy `.npy` v1.0 feature/label/mask tensors for off-machine training while keeping de-anonymization metadata strictly outside `bundle_dir` in `private_key.json`.

### 3.1 Exact Comparison: `ml_bundle.rs:230–318` vs. L2 `alfars_expr::kernels::cs` (Dropping `alfars-finmath`)

Baseline `ml_bundle.rs:230–318` contains the **sole** reference to `alfars-finmath` anywhere in `crates/alfars-lab` (`alfars_finmath::norm_inv_scalar` at line `264`). Source-level verification against L2 `crates/alfars-expr/src/kernels/cs.rs:123–275` (`standardize_row_in_place`) reveals exact equivalence for `CsRank`, parameterized exact equivalence for `CsZscore`, and a **critical plotting-position divergence for `CsRankGauss`** that must be parameterized explicitly to preserve bit-exact `features.npy` and `bundle_id` parity:

| `BundleTransform` | Baseline `ml_bundle.rs:230–318` | L2 `alfars_expr::kernels::cs::standardize_row_in_place` (`cs.rs:123–275`) | Parity Analysis & ADR-020 Resolution |
|---|---|---|---|
| **`CsRank`** | Canonicalize `-0.0 -> 0.0`; $k=1 \implies 0.0$; tie-group by `to_bits()`; $\text{avg}_0 = \frac{i+j-1}{2}$; $y = 2.0 \cdot \frac{\text{avg}_0}{k-1} - 1.0 \in [-1, 1]$ | `CsStandardizeMode::Rank { lo: -1.0, hi: 1.0, singleton_zero: true }`, `scale_override: None`: $-1.0 + (1.0 - (-1.0)) \cdot \frac{\text{avg}_0}{m-1}$ | **Exact bit-for-bit identity (`0` ULP)**: IEEE-754 addition is commutative and `1.0 - (-1.0) == 2.0` exactly, so `-1.0 + 2.0 * frac == 2.0 * frac - 1.0` bit-for-bit on every finite input. |
| **`CsZscore`** | Sample `ddof = 1` mean & `std`; $k=1 \implies 0.0$; if `std <= 1e-12 \|\| !std.is_finite()` $\implies 0.0$; else `(v - mean) / std` | `CsStandardizeMode::ZScore { relative_floor: Some(1e-12), singleton_zero: true }`, `scale_override: Some(1.0)`: `eps = 1e-12 * 1.0 = 1e-12`; `sd <= 1e-12` $\implies 0.0$; if `!mean.is_finite() \|\| !sd.is_finite()` $\implies$ `NaN` | **Exact bit-for-bit parity (`0` ULP)** on all finite-moment inputs (`scale_override: Some(1.0)` matches the exact absolute threshold `sd <= 1e-12`; note `relative_floor: None` uses `sd < 1e-15` and `scale_override: None` uses scale-relative `1e-12 * max(\|x\|)`). Overflowing moments fail closed to `NaN` instead of silently collapsing to `0.0`. |
| **`CsRankGauss`** | **Van der Waerden / Weibull** plotting position: $\text{avg}_1 = \frac{i + 1 + j}{2}$, $p_{\text{VdW}} = \frac{\text{avg}_1}{k + 1}$, $z = \Phi^{-1}(\operatorname{clamp}(p_{\text{VdW}},\, 10^{-12},\, 1 - 10^{-12}))$ (`ml_bundle.rs:261–264`, locked by test `ml_bundle.rs:1317`: `norm_inv_scalar(5.0 / 6.0)`) | Existing `CsStandardizeMode::RankGauss { singleton_zero }` uses **Hazen / midpoint** plotting position: $p_{\text{Hazen}} = \frac{i + j}{2m}$, $z = \Phi^{-1}(\operatorname{clamp}(p_{\text{Hazen}},\, 10^{-15},\, 1 - 10^{-15}))$ (`cs.rs:260–262`, locked by `stage2a_absorbed_primitives.rs:116`: `norm_inv_scalar(0.1)`) | **Non-identical!** At $k = 5$, $\Phi^{-1}(5/6) \approx 0.967422$ vs. $\Phi^{-1}(0.9) \approx 1.281552$ ($\Delta = 0.31413$), which would mutate `features.npy` and break `bundle_id` hashes. **Resolution**: Add caller-backed L2 variant `CsStandardizeMode::RankGaussVanDerWaerden { singleton_zero: bool }` inside `alfars_expr::kernels::cs` using $p_{\text{VdW}} = \frac{i+1+j}{2(m+1)}$ and `clamp(1e-12, 1.0 - 1e-12)`. Leaves all existing Hazen callers untouched, drops `alfars-finmath` from `alfars-lab`, and achieves **0-ULP bit-exact parity**. |

### 3.2 Deterministic `SplitMix64` Asset/Feature Permutation, Temporal Anonymization & Reversible De-Anonymization

> **Source-Verified Axis Invariant (`ml_bundle.rs:120–123, 691–754`)**: `ml_bundle` permutes the **asset axis (`asset_perm` over `0..N`)** and **feature axis (`feature_perm` over `0..F`)** while **anonymizing the date axis to opaque monotonic indices `0..T`** (never permuting time rows). Preserving chronological row order `0..T` without leaking calendar date strings is structurally required so off-machine sequence/walk-forward trainers preserve temporal causality and so physical tail label erasure (`t >= T.saturating_sub(purge_gap)`) remains contiguous at the end of the training window. All real calendar dates (`dates`), ticker codes (`codes`), `feature_names`, and `cutoff` live strictly in `private_key.json` outside `bundle_dir`.

1. **Exact 64-Bit `SplitMix64` Recurrence (`ml_bundle.rs:129–152`)**:
   $$
   \begin{aligned}
   s_{k+1} &= \big(s_k + \texttt{0x9E37\_79B9\_7F4A\_7C15}\big) \bmod 2^{64} \\
   z_1 &= \big((s_{k+1} \oplus (s_{k+1} \gg 30)) \cdot \texttt{0xBF58\_476D\_1CE4\_E5B9}\big) \bmod 2^{64} \\
   z_2 &= \big((z_1 \oplus (z_1 \gg 27)) \cdot \texttt{0x94D0\_49BB\_1331\_11EB}\big) \bmod 2^{64} \\
   y_k &= z_2 \oplus (z_2 \gg 31)
   \end{aligned}
   $$
2. **Sequential Reverse Fisher–Yates Shuffle**:
   - Initialize one generator `rng = SplitMix64::new(seed)`.
   - Initialize `asset_perm = [0, 1, ..., N - 1]`; for $i = N - 1$ down to $1$, draw $j = (y_k \text{ as usize}) \bmod (i + 1)$ and swap `asset_perm[i]` $\leftrightarrow$ `asset_perm[j]`.
   - Continuing the **same** `rng` state, initialize `feature_perm = [0, 1, ..., F - 1]` and shuffle identically for $i = F - 1$ down to $1$.
3. **Forward Tensor Projection (`perm[new_pos] = orig_idx`)**:
   - **Features** `(T, N, F)` $\to$ `f32`:
     $$\tilde{X}[t,\, p_a,\, p_f] = \operatorname{f32}\!\big(X^{\text{cs}}[t,\, \pi_A(p_a),\, \pi_F(p_f)]\big)$$
     (non-finite cells $\to$ `f32::NAN`).
   - **Mask** `(T, N)` $\to$ `bool`: $\tilde{M}[t,\, p_a] = M[t,\, \pi_A(p_a)]$ (all `true` when `req.mask == None`).
   - **Labels** `(T, N)` $\to$ `f32` (when `req.labels == Some(Y)`; `req.purge_gap == 0` fails closed):
     $$\tilde{Y}[t,\, p_a] = \begin{cases} \operatorname{f32}\!\big(Y[t,\, \pi_A(p_a)]\big) & \text{if } t < T.\texttt{saturating\_sub}(\texttt{purge\_gap}) \;\land\; \tilde{M}[t,\, p_a] \;\land\; Y[t,\, \pi_A(p_a)]\text{ finite} \\ \texttt{f32::NAN} & \text{otherwise} \end{cases}$$
     Physically erasing the trailing `purge_gap` rows guarantees zero post-cutoff forward-return targets leave the machine.
4. **Exact Reversible De-Anonymization (`import_desensitized_predictions`, `ml_bundle.rs:864–961`)**:
   - Validate `key.bundle_id == expected_bundle_id`, `(pred_t, pred_n) == (key.shape[0], key.shape[1])`, `key.dates.len() == key_t`, `key.codes.len() == key_n`, and `validate_bijection(&key.asset_perm, key_n)` (every index in `0..N` appears exactly once).
   - Invert via scatter:
     $$\forall\, t \in [0, T),\; p_a \in [0, N): \qquad \hat{Y}^{\text{restored}}[t,\, \pi_A(p_a)] = \hat{Y}^{\text{pred}}[t,\, p_a]$$
   - **Bijection Invariant**: Since $\pi_A$ is a verified permutation of $\{0, \dots, N-1\}$, scatter inversion recovers the original asset order with **0 bitwise difference** on every IEEE-754 `f64` prediction value and exact NaN preservation.
5. **`.npy` v1.0 Framing, Zero-PII `manifest.json` & Little-Endian `bundle_id` via L0a `Sha256Sink`**:
   - `.npy` v1.0 header: 6-byte magic `b"\x93NUMPY"`, version `[1, 0]`, little-endian `u16` header length, Python dict literal `{'descr': '<f4'|'|b1', 'fortran_order': False, 'shape': (...), }` padded with ASCII spaces + `'\n'` so `(10 + header_len) % 64 == 0`, followed by little-endian C-order payload bytes.
   - `BundleManifest` (`#[serde(deny_unknown_fields)]`) contains strictly `{bundle_id, shape, transform, purge_gap, files, sha256}` — zero dates, tickers, feature names, cutoff strings, or host paths.
   - `ensure_key_outside_bundle_dir` (`ml_bundle.rs:205–223`) normalizes paths and canonicalizes longest existing ancestors, failing closed if `key_path` equals or lies inside `bundle_dir` (or vice versa).
   - Cryptographic 32-char lowercase hex `bundle_id` (leading 16 bytes of SHA-256 via L0a `Sha256Sink`, replacing raw `sha2::Sha256` at `ml_bundle.rs:564–599`, **little-endian `u64` length prefixes**):
     $$S_{\text{bid}} = \texttt{b"alfars.desensitized-bundle.v1\textbackslash 0"} \,\|\, \operatorname{le64}(T) \,\|\, \operatorname{le64}(N) \,\|\, \operatorname{le64}(F) \,\|\, \operatorname{le64}(|\text{tf}|) \,\|\, \text{tf} \,\|\, \operatorname{le64}(\text{purge\_gap}) \,\|\, \operatorname{le64}(|\text{feat}|) \,\|\, \text{feat} \,\|\, \text{tag}_{\text{lbl}} \,\|\, \operatorname{le64}(|\text{mask}|) \,\|\, \text{mask}$$
     where $\text{tag}_{\text{lbl}} = \texttt{[1]} \|\, \operatorname{le64}(|\text{lbl}|) \,\|\, \text{lbl}$ if `labels.npy` is present else $\texttt{[0]}$.

### 3.3 Atomic Publication, `0o600` `private_key.json` & L1 `O_NOFOLLOW` Anti-TOCTOU Protocol (Defect #8)

#### Baseline Vulnerabilities (`ml_bundle.rs:776–849, 897–902, 982–1085`)
1. Five raw non-atomic `fs::write` calls (`features.npy`, optional `labels.npy`, `mask.npy`, `manifest.json`, `private_key.json`).
2. `private_key.json` (the full de-anonymization key mapping `asset_perm`, `feature_perm`, `dates`, `codes`, `feature_names`, `cutoff`) is written with default process umask (`0o644` world-readable instead of owner-only `0o600`).
3. `verify_desensitized_bundle_dir` runs `fs::symlink_metadata(&p)` followed by `fs::read(&p)` — a classic **TOCTOU symlink-swap window** where an attacker can swap an allowlisted file with a symlink between `lstat` and `open`.

#### Hardened Storage & Verification Protocol

1. **Atomic Publication via L1 `alfars_persistence::atomic::write_bytes_atomic`**:
   - Write `.npy` payloads (`features.npy`, optional `labels.npy`, `mask.npy`) first, then `manifest.json` last (atomic commit barrier) via `write_bytes_atomic` with `AtomicWriteOptions { create_parents: true, unix_mode: Some(0o600), sync_parent: true }`.
   - Write `private_key.json` at `req.key_path` strictly via `write_bytes_atomic` with **`AtomicWriteOptions { create_parents: true, unix_mode: Some(0o600), sync_parent: true }`**, guaranteeing the secret key file is created with mode `0o600` from the very first `openat(O_CREAT | O_EXCL | O_NOFOLLOW, 0o600)` syscall (never transiently world-readable before a `chmod`!).
2. **L1 `O_NOFOLLOW` Anti-TOCTOU Read Protocol (`verify_desensitized_bundle_dir`)**:
   - **Unix**: Open and pin `bundle_dir` via L1 `alfars_persistence::fs::unix::UnixDirectoryChain::open(bundle_dir)` (every ancestor opened `O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC`). Read `manifest.json` and every allowlisted member (`"features.npy"`, `"mask.npy"`, optional `"labels.npy"`) strictly via `UnixDirectoryChain::read_regular_file_verified_with_hook(&[OsStr::new(fname)], || {})` (`crates/alfars-persistence/src/fs/unix.rs:1050–1150`):
     - `openat(parent_fd, fname, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC, 0)` (kernel rejects symlinks atomically with `ELOOP`, closing the `lstat -> open` race completely);
     - `fstat(fd)` enforces `is_file && nlink == 1` (rejecting FIFOs, devices, directories, and hardlink aliases);
     - Double-read + pre/post `fstat` snapshot invariance `(dev, ino, mode, nlink == 1, size, mtime, ctime)` + `statat_nofollow` final binding + directory chain revalidation.
   - **Windows**: Guard `bundle_dir` with L1 `WindowsStableDirectory` (no `FILE_SHARE_DELETE`) and open each member with `FILE_FLAG_OPEN_REPARSE_POINT (0x0020_0000)` + post-read revalidation.
   - Verify allowlist (`files ⊆ {"features.npy", "mask.npy", "labels.npy"}`, zero duplicates, both `features.npy` and `mask.npy` present, `sha256.keys() ⊆ files`), per-file SHA-256 via L0a `Sha256Sink`, and recomputed `bundle_id == manifest.bundle_id`.
3. **Private Key Verification on Import (`import_desensitized_predictions`)**:
   - Read `key_path` through L1 `alfars_persistence::fs::credential::read_secret_bytes` with `CredentialReadPolicy { max_bytes: 64 * 1024 * 1024, allowed_unix_modes: &[0o400, 0o600], require_same_owner: true, reject_nul_bytes: true }` (generous `64 MiB` bound to accommodate large multi-thousand-instrument/multi-decade key JSONs while still enforcing `O_NOFOLLOW`, `nlink == 1`, `(dev, ino)` anti-TOCTOU identity check, owner-only permissions `0o400`/`0o600`, and automatic `Zeroizing` drop of raw key bytes in `SecretBytes`).

---

## 4. `PipelineSpec` Canonical SHA-256 Fingerprinting, Zero-Disk Truncation & Multi-Pipeline Deduplication (`pipeline` + `pipeline_runner`)

### 4.1 Canonical Key-Sorted JSON & L0a `Sha256Sink` Fingerprinting (`pipeline.rs:23–119, 432–549`)

1. **Canonical JSON Serializer (`canonical_json_string`, `pipeline.rs:23–108`)**:
   - Recursively serializes any `serde_json::Value` with every JSON object's keys sorted strictly in ascending UTF-8 / Unicode code-point order, matching Python `json.dumps(obj, sort_keys=True, indent=indent)` byte-for-byte:
     - **Compact mode (`indent = None`)**: array elements separated by `", "`, object entries separated by `", "`, key/value separated by `": "` (matching Python's default `json.dumps(obj, sort_keys=True)` separators `(", ", ": ")`).
     - **Pretty mode (`indent = Some(n)`)**: `",\n"` + `" " * (n * (depth + 1))` between elements/entries, `": "` between key and value.
     - Empty arrays/objects emit `"[]"` and `"{}"`.
2. **Schema v2 `PipelineSpec` Identity (`pipeline.rs:487–548`)**:
   - Projects `PipelineSpec` to a canonical JSON object with fixed schema fields: `schema_version = 2`, `name`, `mask`, `universes`, `factors` (keyed map $\implies$ invariant to factor registration order), `models` (`null` or map of `kind`-tagged `{linear, lgbm, online_expert}` specs), `blend`, `optimizer`, `execution`, and conditionally `external_factor_hashes` **iff** `!external_factor_hashes.is_empty()`.
   - **`canonical_sha256_prefix16` via L0a `Sha256Sink`** (replacing raw `sha2::Sha256` at `pipeline.rs:111–119`):
     - Stream `canonical_json_string(value, None).as_bytes()` into `alfars_core::codec::canonical_json::Sha256Sink`, finalize `(_, digest) = sink.finish()`, and emit the leading 8 bytes (`digest[0..8]`) as 16 lowercase ASCII hex characters (`0` bitwise diff vs. `sha2::Sha256::digest` by Merkle–Damgård streaming associativity).
   - **`hash_external_factor_tensor` via L0a `Sha256Sink` (`pipeline.rs:432–462`)**:
     - Streams domain tag `b"alfars.external-factor-tensor.v1\0"`, little-endian `u64` length-prefixed `dates` and `symbols`, and little-endian `u64` canonical IEEE-754 bits for `values` (`NaN -> f64::NAN.to_bits() = 0x7ff8_0000_0000_0000`, `-0.0 -> 0.0_f64.to_bits() = 0x0000_0000_0000_0000`) into `Sha256Sink`, outputting all 32 bytes as 64 lowercase hex characters.
   - **`TruncationAuditReport::from_rows` Fingerprint (`pipeline.rs:901–909`)**:
     - `canonical_sha256_prefix16` over `{"pipeline", "trunc_dates", "tol", "passed", "universe_mismatch_cells", "max_abs_diff"}` (encoding non-finite `max_abs_diff` as `"inf"`).

### 4.2 Strict PIT Causality Proof over Zero-Disk In-Memory Truncation Clones (`audit_truncation(..., tol=0.0)`)

Absorbed in ADR-020 Stage 2 from `crates/alfars-py/src/lab_direct.rs:932–1001` and `crates/alfars-py/src/pipeline.rs:3786–3802` into `alfars-lab::{session, pipeline_runner}` alongside `PipelineRunner::audit_truncation_table` (`pipeline_runner.rs:6302–6460`):

#### Zero-Disk In-Memory Truncation Clone (`AlfarsLab::clone_truncated_in_memory`)
Given an in-memory direct-booted `AlfarsLab` holding `(table: Arc<DataTable>, env_opts: InMemoryEnvOptions, physical_date_col, full_calendar_days)` and an audit truncation cutoff date $t^*$:

1. **Physical Row Erasure in RAM (0 Disk Writes)**: Filter `(*table)` via `filter_table_by_date_bounds(..., None, Some(t*))`, physically dropping every row with missing date or $d > t^*$. Fail closed if `trunc_table.is_empty()`.
2. **Physical Future-Symbol Erasure**: Clear `trunc_opts.symbols = None` and `trunc_opts.precomputed_symbols = None` and set `trunc_opts.cutoff = Some(t*)`, forcing `AlfarsLab::from_data_table` to discover the symbol universe **strictly from rows $d \le t^*$**. Any instrument IPO'd after $t^*$ does not exist in the truncated session's symbol axis or caches.
3. **Calendar Truncation with Static Exchange Schedule Separation**: Filter `env_opts.calendar_dates` strictly to $\{d \in \mathcal{C} : d \le t^*\}$, while preserving the immutable static holiday calendar `full_calendar_days` solely for forward maturity trading-day counting (`cal_trading_days_between`, AF-066 — static exchange schedules carry zero future market realizations).
4. **Fresh Isolated Session**: Construct a new `AlfarsLab` with `table_generation = 0` and completely empty factor, postprocess, and stage caches, eliminating any possibility of cache bleeding from the full run.

#### Formal Causality Invariance Theorem (`tol = 0.0`)

Let $\mathcal{P}$ be a declarative `PipelineSpec`, $D$ the full market panel on $[t_{\min}, T_{\max}]$, and $D_{\le t^*}$ the physically truncated in-memory clone at $t^* \in [t_{\min}, T_{\max}]$. Let $(U_{\text{full}}, S_{\text{full}}, W_{\text{full}}) = \mathcal{P}(D)$ and $(U_{t^*}, S_{t^*}, W_{t^*}) = \mathcal{P}(D_{\le t^*})$ denote evaluated universe mask(s), blended signal matrix, and optional optimized portfolio weights.

**Theorem (Physical Future-Truncation Causality Invariance)**: Pipeline $\mathcal{P}$ is free of look-ahead bias and survivorship bias at cutoff $t^*$ within tolerance $\varepsilon \ge 0$ (`tol = 0.0` for bit-exact determinism) over comparison window $[t_0, t^*]$ if and only if all four predicates pass:

1. **Zero Universe Membership Drift (`count_universe_mismatches == 0`, `pipeline.rs:714–826`)**:
   - Date sets $D_{\text{full}} \cap [t_0, t^*]$ and $D_{t^*} \cap [t_0, t^*]$ match identically (each missing date adds penalty $\max(N_{\text{full}}, N_{t^*}, 1)$).
   - For every $(d, s) \in D_{\cap} \times S_{\cap}$:
     $$\mathbb{1}\big[U_{\text{full}}(d, s) \text{ finite} \land \neq 0\big] = \mathbb{1}\big[U_{t^*}(d, s) \text{ finite} \land \neq 0\big]$$
   - For every exclusive symbol $s \in (S_{\text{full}} \setminus S_{t^*}) \cup (S_{t^*} \setminus S_{\text{full}})$ on $d \in D_{\cap}$: membership indicator is `false` (`0.0` or `NaN`).
2. **Exact Signal Alignment & NaN-Mask Identity (`compare_aligned_matrices(..., check_future_zero=false)`, `pipeline.rs:573–708`)**:
   - Intersection $D_{\cap} \times S_{\cap}$ is non-empty (empty intersection fails closed with `max_abs_diff = +inf`).
   - For every $(d, s) \in D_{\cap} \times S_{\cap}$: `is_nan(a) == is_nan(b)` (any NaN-mask divergence fails closed immediately with `+inf`), and $\max_{\text{finite}} |S_{\text{full}}(d, s) - S_{t^*}(d, s)| \le \varepsilon$.
3. **Portfolio Weight & Future-Symbol Zero-Allocation Identity (`check_future_zero = true`)**:
   - Same alignment and NaN-mask check on $W_{\text{full}}$ vs. $W_{t^*}$, **plus** for every future-only symbol $s \in S_{\text{full}} \setminus S_{t^*}$ on $d \in D_{\cap}$:
     $$\forall\, \text{non-NaN } W_{\text{full}}(d, s): \quad |W_{\text{full}}(d, s)| \le \varepsilon$$
     proving that instruments listed after $t^*$ never receive non-zero portfolio weight on or before $t^*$.
4. **Strict Callback Axis Closure (`compare_callback_matrices_strict`, `pipeline_runner.rs:1412–1552`)**:
   - Rejects (`+inf`) any row in `trunc_mat` with $d > t^*$, any date-axis difference between `full_dates_le` and `trunc_dates_le`, absence of $t^*$ in `trunc_dates_le`, or any non-NaN value on a symbol exclusive to either side.

Every per-date row passes iff `universe_mismatch_cells == 0 && max_abs_diff.is_finite() && max_abs_diff <= tol`, and the overall `TruncationAuditReport` passes iff every audited cutoff date passes.

### 4.3 Multi-Pipeline Shared `(mask, expr)` Union Deduplication (`run_pipelines_batch`)

Absorbed in ADR-020 Stage 2 from `crates/alfars-py/src/pipeline.rs:3355–3486` into `alfars_lab::pipeline_runner::run_pipelines_batch`:

```mermaid
flowchart LR
    P["P Named Pipelines {(name_k, spec_k, ext_k)}"] --> U["1. Register unique UniverseSpecDto union (first-seen order)"]
    U --> G["2. Group non-external DSL exprs by effective mask (sorted unique Expr sets)"]
    G --> E["3. One eval_lagged_factors_batch call per unique effective mask"]
    E --> C["4. Populate shared_cache keyed by (effective_mask, expr)"]
    C --> R["5. Execute each PipelineRunner::run(..., precomputed_factors=Some(&shared_cache))"]
```

1. **Deterministic Universe Union**: Deduplicate `UniverseSpecDto` by `name` across all $P$ specs in first-seen order (`seen_univs: BTreeSet<String>`) and register once on `AlfarsLab`.
2. **Effective Mask & Factor Grouping**:
   - For each pipeline $k \in \{1, \dots, P\}$, resolve effective mask $m_k = \text{spec}_k.\text{mask}.\text{non\_empty}() \;\text{or}\; \text{lab.default\_mask}$ and effective factor list via `effective_pipeline_factors(&spec_k.factors)` (synthesizing the zero-alpha eligibility sentinel when `factors` is empty for alpha-free ERC/RiskBudget pipelines).
   - For every `(factor_key, expr)` not overridden in `external_factors`, insert `expr` into `grouped_exprs[m_k]` (`BTreeMap<Option<String>, BTreeSet<String>>`).
3. **Single-Pass Batch Evaluation**:
   - For each `(mask_opt, expr_set)` in `grouped_exprs`, assign deterministic temporary keys `"__shared_f_{idx}"` and invoke `eval_lagged_factors_batch(&mut lab, &key_to_expr, mask_opt.as_deref(), max_threads)` once, inserting every resulting `FactorValueRecord` into `shared_cache[(mask_opt, expr)]`.
4. **Exact Work-Reduction & Bit-Identity Guarantee**:
   - Total DSL factor evaluations drop from $\sum_{k=1}^P |F_k^{\text{dsl}}|$ to $U_{\text{shared}} = \left|\bigcup_{k=1}^P \{(m_k, e) : e \in F_k^{\text{dsl}}\}\right| \le \sum_{k=1}^P |F_k^{\text{dsl}}|$ (with intra-batch L2 CSE sharing common subexpressions across all expressions under the same mask).
   - Because `eval_lagged_factors_batch` is a pure deterministic function of `(panel, cutoff, mask, expr)` with zero cross-factor mutation, running pipeline $k$ with `precomputed_factors = Some(&shared_cache)` produces **bit-for-bit identical** signals, weights, and backtests to running pipeline $k$ in isolation.

---

## 5. Independent Stdlib-Only Pure-Python Reference Oracle (`py-alfars/tests/oracles/lab_orchestration_oracle.py`)

Under ADR-020 Stage 3, `py-alfars/tests/oracles/lab_orchestration_oracle.py` and CI-gated `py-alfars/tests/test_lab_core.py` provide independent offline cross-verification for `alfars-lab` orchestration, governance, security, and HTTP invariants (see [verification-and-oracles.md](../../../architecture/verification-and-oracles.md)).

### 5.1 Hard Independence & Stdlib-Only Discipline

- **Permitted imports strictly (Python standard library ONLY)**: `dataclasses`, `hashlib`, `json`, `math`, `pathlib`, `socket`, `struct`, `time`, `typing`.
- **Strictly forbidden**: `alfars`, `numpy`, `scipy`, `pandas`, `polars`, `pyarrow`, and every other third-party or optional package — hermetically verified in CI under the `sys.meta_path` optional-dependency import blocker.
- **Zero shared implementation**: Every canonical JSON serializer, SHA-256 framer, BH/BY-FDR step-up kernel, symmetric Jacobi eigensolver, inverse normal CDF (`math.erfc` + safeguarded bisection/Newton), `SplitMix64` Fisher–Yates permuter, `.npy` v1.0 binary encoder/decoder, and raw TCP HTTP/1.1 security probe is authored independently from Sections 1–4.

### 5.2 Four Independent Oracle Families

```mermaid
flowchart LR
    O1["(1) oracle_pipeline_spec_fingerprint (Canonical JSON SHA-256, external tensor hash & PIT truncation compare)"] --> GATE["test_lab_core.py & test_human_oracles.py (Offline CI Gate)"]
    O2["(2) oracle_trial_ledger_fdr_dsr (Monotonic m_cum, NaN-penalized BH/BY-FDR, Jacobi N_eff & Bailey-LdP DSR)"] --> GATE
    O3["(3) oracle_ml_bundle_desensitize_and_deanonymize (CS transforms, SplitMix64 perm, .npy v1, zero-PII, 0o600 & round-trip)"] --> GATE
    O4["(4) oracle_factor_board_http_security_matrix (Raw TCP probes: Host rebinding, EOF, 16 KiB cap, Slowloris, clean stop)"] --> GATE
```

#### (1) `oracle_pipeline_spec_fingerprint(spec_dict)` (plus `oracle_external_factor_tensor_hash` & `oracle_truncation_compare`)
- Serializes `spec_dict` via `json.dumps(spec_dict, sort_keys=True, ensure_ascii=False)` (preserving Python's exact `(", ", ": ")` separators matching `pipeline.rs:23–108`) and returns `hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]`.
- Independently encodes `hash_external_factor_tensor(dates, symbols, values)` with `b"alfars.external-factor-tensor.v1\x00"`, `struct.pack("<Q", ...)` length prefixes, and canonical IEEE-754 double bit normalization (`math.isnan(v) -> 0x7ff8_0000_0000_0000`, `v == 0.0 -> 0`).
- Independently verifies `compare_aligned_matrices` and `count_universe_mismatches` over `[start_iso, trunc_iso]`, including NaN-pattern mismatch $\to +\infty$, empty intersection $\to +\infty$, and `check_future_zero` survivorship leak detection.

#### (2) `oracle_trial_ledger_fdr_dsr(factor_records, strategy_records, test_unseals, *, is_val_max_date=None, periods_per_year=252.0)`
- **Factor Ledger**: Deduplicates on 5-tuple `(dataset_fingerprint, eval_window[0], eval_window[1], label_spec, canonical_expr_ast_hash)`, asserting monotonic `m_cum`; enforces `eval_window[1] <= is_val_max_date`; maps non-finite `p_value` to `1.0` before computing BH ($c = 1$) and BY ($c = \sum_{k=1}^m 1/k$) step-up backward cumulative minima clamped to `[0, 1]`, restoring non-finite slots to `math.nan`.
- **Strategy Ledger**: Deduplicates on 5-tuple `(dataset_fingerprint, eval_window[0], eval_window[1], pipeline_fingerprint, exec_fingerprint)`; builds exact `K x K` pairwise date-aligned Pearson correlation matrix over sorted overlapping finite dates (`0.0` fallback when $< 2$ pairs or zero variance); computes `n_eff_corr` and pure-Python cyclic Jacobi symmetric eigendecomposition for `n_eff_eigen = clamp((sum u_i)^2 / sum u_i^2, 1.0, K)`; computes sample `ddof=1` `sr_trials_std_ann`, `n_trials = 1 if (K <= 1 or n_eff <= 1 + 1e-12) else max(1, math.ceil(n_eff))`, and Bailey–López de Prado DSR via `Phi(z) = 0.5 * math.erfc(-z / math.sqrt(2.0))` and safeguarded bisection + Newton `inv_norm_cdf(p)` (precision $< 10^{-15}$, `EULER_GAMMA = 0.577215664901532860606512090082402431`).
- **TestUnseal Ledger**: Verifies unconditional `+1` append-only counter without deduplication and strict metadata-only schema (zero return/metric keys).

#### (3) `oracle_ml_bundle_desensitize_and_deanonymize(features, labels, mask, dates, codes, feature_names, *, cutoff, purge_gap, transform, seed, bundle_dir=None, key_path=None)`
- Applies pure-Python causal CS transforms (`cs_rank` on `[-1, 1]`, Van der Waerden `cs_rank_gauss` via `inv_norm_cdf(clamp((i + 1 + j) / (2 * (k + 1)), 1e-12, 1 - 1e-12))`, `cs_zscore` with `ddof = 1` and `std <= 1e-12 -> 0.0`) over finite masked cells.
- Runs 64-bit masked `SplitMix64(seed)` (`MASK64 = (1 << 64) - 1`) reverse Fisher–Yates shuffle for `asset_perm` (`0..N`) followed sequentially by `feature_perm` (`0..F`).
- Physically erases trailing `purge_gap` label rows and masked cells to `math.nan`, encodes `.npy` v1.0 (`\x93NUMPY\x01\x00`, 64-byte-aligned header, `<f4` and `|b1` payloads via `struct.pack`), and computes little-endian SHA-256 `bundle_id` (`b"alfars.desensitized-bundle.v1\x00"`, 32 lowercase hex chars).
- Executes exact inverse scatter de-anonymization (`restored[t][asset_perm[p_a]] = pred[t][p_a]`), asserts **zero PII** across `manifest.json` and `.npy` payloads (none of `dates`, `codes`, `feature_names`, or `cutoff` appears anywhere in `bundle_dir`), verifies `key_path` lies strictly outside `bundle_dir`, and on Unix verifies `(pathlib.Path(key_path).stat().st_mode & 0o777) == 0o600`.

#### (4) `oracle_factor_board_http_security_matrix(host, port, *, valid_path="/api/health", slowloris_probe=False, stop_callback=None)`
- Opens raw TCP sockets (`socket.create_connection((host, port), timeout=5.0)`) sending byte-exact HTTP/1.1 frames and parsing raw status lines and response headers without any client library auto-fixing headers:
  1. **Allowed loopback/bound `Host`**: asserts `200 OK` + mandatory security headers (`x-content-type-options: nosniff`, `x-frame-options: DENY`, `cache-control: no-store`, `content-security-policy`).
  2. **Missing `Host` (`GET /api/health HTTP/1.1\r\n\r\n`)**: asserts **`400`**.
  3. **Duplicate `Host`**: asserts **`400`**.
  4. **DNS-rebinding `Host` (`Host: evil.example:<port>`, `Host: 127.0.0.1.evil.test:<port>`, wrong port `Host: 127.0.0.1:<other>`)**: asserts **`403`** (or `400` for malformed authority).
  5. **Premature EOF (`GET /api/health HTTP/1.1\r\nHost: 127.0.0.1:<port>` + `sock.shutdown(socket.SHUT_WR)`)**: asserts **`400`**.
  6. **Oversize header (`16_385` bytes without `\r\n\r\n`)**: asserts **`431`** (or `400`) and verifies boundary request (`<= 16_384` bytes with `\r\n\r\n`) succeeds with `200`.
  7. **Malformed request line** (`\t` delimiter, `HTTP/1.9`, extra space token): asserts **`400`**.
  8. **Write verbs (`POST`, `PUT`, `DELETE`, `PATCH`)**: asserts **`405`** + `Allow: GET, HEAD`.
  9. **Slowloris total-deadline probe** (when enabled): trickles 1 byte per `0.4s` past the `5s` total deadline and asserts **`408`** termination within bounded wall-clock margin (proving per-read timer does not reset indefinitely).
  10. **Clean `stop()` teardown probe** (when `stop_callback` supplied): holds an idle open TCP connection, invokes `stop_callback()`, asserts bounded return (`< 1s`, zero worker leak/hang), and verifies subsequent `socket.create_connection` raises `OSError` (`ConnectionRefusedError`).

### 5.3 Exact Verification Matrix & Acceptance Tolerances

| # | Oracle Family | Target Rust / Python Entrypoints | Required Verification Scenarios | Acceptance Tolerances |
|---|---|---|---|---|
| **1** | **`oracle_pipeline_spec_fingerprint`** | `PipelineSpec::{to_canonical_json, fingerprint}`, `hash_external_factor_tensor`, `compare_aligned_matrices`, `count_universe_mismatches`, `TruncationAuditReport::from_rows` | Shuffled factor/model map insertion order invariance; `Linear`/`Lgbm`/`OnlineExpert` tagged specs; `external_factor_hashes` inclusion/omission; `-0.0` & NaN-payload normalization; NaN-mismatch `+inf`, empty-intersection `+inf`, and `check_future_zero` future-IPO weight leak | **`0` bitwise diff** on 16-char `PipelineSpec` / report fingerprints and 64-char tensor hashes; **exact** mismatch counts and `max_abs_diff` (`tol = 0.0`) |
| **2** | **`oracle_trial_ledger_fdr_dsr`** | `TrialLedger::{record_factor_trial, query_factor_ledger, record_strategy_trial, query_strategy_ledger, record_test_unseal, query_test_unseals}` | Duplicate rejection & monotonic `m_cum` (including concurrent multi-process/multi-instance RMW); non-finite `p_value` counted in `m_cum` then restored to `NaN`; correlated vs. orthogonal strategy pools (`n_eff_corr`, `n_eff_eigen`, `sr_trials_std_ann`, `cumulative_dsr`, `sr_benchmark_ann`); OOS `is_val_max_date` & `TrialSplitRole::Test` `Lookahead` rejection; irreversible `TestUnseal` count | **Exact** `m_cum`, `n_strategies`, `n_test_unseals`, dedup flags & error classes; **`atol = 1e-12`** on `bh_q`, `by_q`, `corr_matrix`, `n_eff_*`, `sr_trials_std_ann`, `sr_benchmark_ann`, and `cumulative_dsr` |
| **3** | **`oracle_ml_bundle_desensitize_and_deanonymize`** | `ml_bundle::{export_desensitized_bundle, import_desensitized_predictions*, verify_desensitized_bundle_dir}`, `AlfarsLab::export_desensitized_bundle` | All 3 transforms (`cs_rank`, Van der Waerden `cs_rank_gauss`, `cs_zscore`); ties, singletons, `-0.0`, masked cells, and trailing `purge_gap` label erasure; deterministic `SplitMix64` permutations; zero-PII manifest/payload scan; Unix `0o600` mode on `private_key.json`; key-inside-bundle rejection; symlink & tamper fail-closed checks; reversible prediction import | **`0` bitwise diff** on permutations, `bundle_id`, `.npy` bytes (`cs_rank`/`cs_zscore`, exact `f32` parity on `cs_rank_gauss`), and de-anonymized predictions; **exact** `0o600` mode (Unix) and zero-PII check |
| **4** | **`oracle_factor_board_http_security_matrix`** | `FactorBoardServer::{start, stop, url, is_running}` & HTTP/1.1 endpoints (`/`, `/api/health`, `/api/assets`, `/api/assets/{a}/factors`, `/api/assets/{a}/factors/{id}`) | Allowed loopback/bound `Host`; missing/duplicate/rebound `Host` (`400`/`403`); premature EOF (`400`); exact `16_384` vs `16_385` byte boundary (`200` vs `431`/`400`); malformed version/tab (`400`); write verbs (`405`); Slowloris `5s` absolute deadline (`408`); IPv6 `[::1]` URL formatting; bounded `503` overload; clean `stop()` with zero leaked threads | **Exact** HTTP status code (`200`/`400`/`403`/`404`/`405`/`408`/`431`/`503`), exact security headers, and bounded teardown latency (`< 1s` on idle connections) |

---

## 6. Time, Space & I/O Complexity Summary

Let $H \le 16{,}384$ be the HTTP request header byte length, $C_{\max} = 32$ the concurrent connection cap, $R_{\text{wh}}$ the number of factor records in a warehouse snapshot, $M$ the cumulative factor trials in `TrialLedger`, $K$ the unique strategies in the strategy ledger with $T_r$ average daily return observations per strategy, $(T, N, F)$ the dates $\times$ assets $\times$ features dimensions of an `ml_bundle` or panel, $S_{\text{json}}$ the serialized JSON size of a `PipelineSpec` or ledger file, $P$ the number of pipelines in `run_pipelines_batch`, and $U_{\text{shared}} \le \sum_{k=1}^P |F_k^{\text{dsl}}|$ the unique `(mask, expr)` union size.

| Module & Operation | Time Complexity | Auxiliary Space | I/O, Syscall & Network Profile |
|---|---|---|---|
| `factor_board::accept_loop` (idle / active) | $O(1)$ per accept + $O(C_{\max})$ lazy handle reap | $O(C_{\max})$ worker slots ($\le 32$) | Nonblocking `accept()` (`25ms` poll on `WouldBlock`); `503` bounded to `250ms` write timeout |
| `factor_board::read_http_request` (Slowloris + scan) | $O(H)$ ($\le 4H$ header scan comparisons) | $O(H) \le 16{,}385\text{ B}$ | Bounded monotonic `5s` total deadline; `<= 100ms` socket read steps; `EINTR` retried |
| `factor_board::parse_and_validate_host` | $O(H)$ | $O(1)$ (normalized host string) | Pure CPU, 0 I/O |
| `factor_board::open_verified_warehouse` + snapshot read | $O(R_{\text{wh}} \log R_{\text{wh}})$ (filter + anti-leaderboard sort) | $O(R_{\text{wh}})$ single snapshot | 1 `read_dir` + 1 `stat` (cache hit) or 1 atomic JSON load under single `state_lock`; `Arc::ptr_eq` CAS eviction |
| `factor_board::stop` / `Drop` | $O(C_{\max})$ thread joins | $O(1)$ | 1 best-effort loopback connect hint + join `accept_thread` + join $\le 32$ workers ($\le 100\text{ ms}$ idle) |
| `trial_ledger::record_{factor, strategy, test_unseal}` | $O(S_{\text{json}} + M)$ (or $O(S_{\text{json}} + K)$) | $O(S_{\text{json}})$ | `Mutex` $\to$ L1 `ExclusiveFileLock` (`.lock`, `O_NOFOLLOW`, `0o600`, $\le 10\text{ s}$ backoff) $\to$ direct `read` $\to$ L1 `write_bytes_atomic` (`sync_all` + rename + parent `fsync`) |
| `trial_ledger::query_factor_ledger` (BH/BY-FDR) | $O(S_{\text{json}} + M \log M)$ | $O(M)$ | 1 direct `fs::read` (`NotFound` handled, 0 writes) |
| `trial_ledger::query_strategy_ledger` ($N_{\text{eff}}$ + DSR) | $O(S_{\text{json}} + K^2 T_r \log T_r + K^3)$ (symmetric eigen) | $O(K^2 + K T_r)$ | 1 direct `fs::read` (`NotFound` handled, 0 writes) |
| `ml_bundle::export_desensitized_bundle` | $O(T \cdot F \cdot N \log N + T \cdot N \cdot F)$ | $O(T \cdot N \cdot F)$ (`.npy` buffers) | 4–5 L1 `write_bytes_atomic` calls (`sync_all` + parent `fsync`; `private_key.json` strictly `0o600`) |
| `ml_bundle::verify_desensitized_bundle_dir` | $O(T \cdot N \cdot F)$ (double-read + `Sha256Sink`) | $O(T \cdot N \cdot F)$ | L1 `UnixDirectoryChain` (`O_NOFOLLOW` + `fstat` `nlink == 1` + double-read + chain revalidation; 0 TOCTOU) |
| `ml_bundle::import_desensitized_predictions*` | $O(T \cdot N + \|B_{\text{key}}\|)$ | $O(T \cdot N + \|B_{\text{key}}\|)$ | L1 `read_secret_bytes` (`O_NOFOLLOW`, `0o400`/`0o600`, `Zeroizing` `SecretBytes`) |
| `pipeline::{canonical_json_string, fingerprint}` | $O(S_{\text{json}} \log K_{\text{obj}})$ | $O(S_{\text{json}})$ | Pure CPU via L0a `Sha256Sink`, 0 I/O |
| `pipeline::hash_external_factor_tensor` | $O(T + N + T \cdot N)$ | $O(1)$ hash state | Pure CPU via L0a `Sha256Sink`, 0 I/O |
| `session::clone_truncated_in_memory` | $O(\text{rows}(D))$ | $O(\text{rows}(D_{\le t^*}))$ | **0 disk I/O** (in-memory `DataTable` filter & fresh `AlfarsLab`) |
| `pipeline::{compare_aligned_matrices, count_universe_mismatches}` | $O(T \log T + N \log N + T \cdot N)$ | $O(T + N)$ | Pure CPU, 0 I/O |
| `pipeline_runner::run_pipelines_batch` (shared dedup) | $O\big(U_{\text{shared}} \cdot C_{\text{eval}} + \sum_{k=1}^P C_{\text{model}, k}\big)$ | $O(U_{\text{shared}} \cdot T \cdot N)$ | Evaluates each unique `(mask, expr)` **once**; 0 redundant expression scans |
