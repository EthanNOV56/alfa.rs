# `alfars-distributed` HTTP Transport, Worker Runtime, Synchronous Runtime & L4 Surface Specification

> Layer: **L3 Depth-3 Transport & Runtime (`alfars-distributed::{http, worker, runtime}`) + L4 Surfaces (`alfars-cli`, `alfars-py`)** · Architecture: [alfars-distributed.md](../../../architecture/modules/l3/alfars-distributed.md) · Governing ADR: [ADR-021](../../../decisions/ADR-021-l3-distributed-coordination-decomposition.md)

This specification defines the exact behavioral, concurrency, HTTP/1.1 framing, credential security, worker execution, synchronous runtime, CLI binary, and Python binding contracts for `crates/alfars-distributed/src/{http.rs, worker.rs, runtime.rs}`, `crates/alfars-cli/src/bin/{alfars_coordinator.rs, alfars_worker.rs}`, and the Stage 3 `crates/alfars-py` / `py-alfars/` surface.

Companion specification:
- [coordination-transfer-and-audit.md](coordination-transfer-and-audit.md) — L0b ID promotion, L1 `alfars-persistence::legacy` domino deletion, `alfars-expr` exit via `alfars-lab::legacy::factor_warehouse`, Stage 1a deletion manifest, Depth 0–3 module contracts, Stage 2 vertical absorptions, and 16th `[strict_lint_ratchet]` & `--lib` CI revival.

---

## 1. Hardened Loopback HTTP/1.1 Control-Plane Server (`crates/alfars-distributed/src/http.rs`)

`http.rs` is a Depth-4 module depending strictly on `{error, types, transfer, coordinator}` (**`http.rs ⊥ worker.rs`**, zero `zeroize`, zero `sha2`, zero `tokio`, zero `#[cfg(test)]` benchmark hooks).

### 1.1 Wire Bounds, Cumulative Deadlines & Route Table

| Constant / Parameter | Value | Enforcement Point |
|---|---|---|
| `HEADER_BUFFER_BYTES` | `4_608` | Pre-reserved zeroized read buffer; exceeded -> `413 ResourceLimit` |
| `HEADER_READ_CHUNK_BYTES` | `1_024` | Buffered chunk reads (`<= 5` syscalls per head, eliminating 1-byte-per-syscall reads) |
| `START_LINE_BYTES` / `HEADER_SECTION_BYTES` | `512` / `4_096` | Enforced before body reads |
| `MAX_HEADER_FIELDS` / `MAX_HEADER_NAME_BYTES` / `MAX_HEADER_VALUE_BYTES` | `16` / `64` / `512` | Enforced during header parsing |
| `HEAD_DEADLINE` | `5s` | Cumulative wall-clock deadline from connection accept through `\r\n\r\n` |
| `JSON_DEADLINE` | `30s` | Cumulative deadline covering `POST` body read + JSON response write |
| `BLOB_DEADLINE` | `100s` | Cumulative deadline covering `PUT`/`GET` blob transfer + final response flush |
| `SATURATION_WRITE_TIMEOUT` | `250ms` | Hard upper bound on `503 Service Unavailable` write when `MAX_IN_FLIGHT_CONNECTIONS` (`64`) is full |
| `MAX_IN_FLIGHT_CONNECTIONS` | `NonZeroUsize::new(64)` | Compile-time non-zero admission cap (eliminates baseline production `assert!` at `http.rs:111`) |
| `ACCEPT_POLL_INTERVAL` | `10ms` | Non-blocking accept poll sleep when `WouldBlock` occurs |
| `ERROR_DETAIL_BYTES` | `4_096` | UTF-8 char-boundary truncation ceiling for error payloads |

#### Closed Route & Body-Cap Table (Checked BEFORE Body Allocation)

Every request's `(method, path)` is matched against the closed route table **during `preflight_request`, strictly BEFORE allocating or reading any request body** (eliminating baseline `http.rs:490,916`'s 16 MiB allocation before `404` on unknown `POST` paths):

| Method | Exact Path Pattern | Allowed Headers (Exact Roster) | Required `Content-Type` | `Content-Length` Cap |
|---|---|---|---|---|
| `POST` | `/v1/workers/register` | `JSON_HEADERS` (`4`) | `application/json` | `REGISTER_BODY_BYTES` (`65_536`) |
| `POST` | `/v1/tasks/lease` | `JSON_HEADERS` (`4`) | `application/json` | `LEASE_BODY_BYTES` (`4_096`) |
| `POST` | `/v1/tasks/renew` | `JSON_HEADERS` (`4`) | `application/json` | `TASK_BODY_BYTES` (`16_777_216`) |
| `POST` | `/v1/tasks/checkpoint` | `JSON_HEADERS` (`4`) | `application/json` | `TASK_BODY_BYTES` (`16_777_216`) |
| `POST` | `/v1/tasks/commit` | `JSON_HEADERS` (`4`) | `application/json` | `TASK_BODY_BYTES` (`16_777_216`) |
| `POST` | `/v1/tasks/status` | `JSON_HEADERS` (`4`) | `application/json` | `TASK_BODY_BYTES` (`16_777_216`) |
| `GET` | `/v1/tasks/{task}/blobs/{sha256}` | `BLOB_GET_HEADERS` (`8`) | *(none)* | `0` (reject non-zero `Content-Length` or trailing body bytes) |
| `PUT` | `/v1/tasks/{task}/blobs/{sha256}` | `BLOB_PUT_HEADERS` (`11`) | `application/octet-stream` | Enforced against task/transfer `max_transfer_blob_bytes` & media cap |
| *(any other)* | *(any other)* | — | — | **Immediate `404 Not Found` before body read/allocation** |

### 1.2 Lock-Free `PUT /v1/blobs` Staging/Commit & Lock-Free `POST` Response Writing (Defect #1)

The global `lab` and `distributed` mutexes MUST NEVER be held across network socket reads or writes:

1. **Strict Lock Acquisition Order**: Whenever both locks are needed, acquire `lab` FIRST and `distributed` SECOND everywhere to guarantee zero lock-order inversion deadlocks.
2. **Lock-Free Two-Phase `PUT /v1/tasks/{task}/blobs/{sha256}`**:
   - **Phase A (Short Lock #1 — Authorize & Clone Store)**:
     1. Validate path digest == `x-alfars-sha256`, parse `ResearchBlobLeaseAuthorization` and `ResearchTransferBlobDescriptor`.
     2. Acquire `distributed` mutex -> call `ensure_session_node(coordinator, &request, &authorization.worker_session_id)?` -> call `let transfer_store = coordinator.prepare_blob_upload(&authorization, &descriptor)?;` (validates live lease, generation, fencing epoch, monotonic deadline, allowed upload media type `MineDiscoveryCheckpoint | MineDiscoveryResult`, and byte caps against `envelope.limits`, then clones the `Arc`-backed `ResearchTransferStore`).
     3. **Drop `distributed` mutex**.
   - **Phase B (Lock-Free Streaming Upload)**:
     1. Chain any buffered `body_prefix` bytes read past `\r\n\r\n` with `DeadlineReader::new(&mut stream, blob_deadline)` and bound strictly with `.take(descriptor.byte_len)`.
     2. Stream into `let staged = transfer_store.stage(&descriptor, &mut bounded_reader)?;` (computes SHA-256, verifies exact byte length and digest, and fsyncs the temp file in `<transfer_root>/staging/` completely outside all coordinator mutexes).
     3. On any read timeout, disconnect, quota, or SHA-256 mismatch, dropping `staged` automatically unlinks the staging temp file without touching coordinator state.
   - **Phase C (Short Lock #2 — Revalidate Fence & Publish)**:
     1. Re-acquire `distributed` mutex -> call `let receipt = coordinator.commit_blob_upload(&authorization, staged)?;` (re-checks live lease/generation/fence/deadline — rejecting expired or stolen fences before publication — calls `staged.publish()`, and returns `ResearchBlobUploadReceipt`).
     2. Serialize `receipt` to `Vec<u8>` via `serde_json::to_vec`.
     3. **Drop `distributed` mutex**.
   - **Phase D (Lock-Free Response Flush)**:
     1. Write `200 OK` JSON response bytes with `Connection: close` to `stream` under the remaining `BLOB_DEADLINE`.
3. **Lock-Free `POST` Response Writing (All 6 `POST` Endpoints)**:
   - Under `lab` (where required) + `distributed` locks: verify node/session ownership, execute coordinator state transition, and serialize the response struct into `Vec<u8>` (`serde_json::to_vec`).
   - **Drop `distributed` and `lab` guards BEFORE calling `write_json_bytes(stream, &body, json_deadline)`**.
4. **Lock-Free `GET /v1/tasks/{task}/blobs/{sha256}`**:
   - Under short `distributed` lock: verify session ownership and call `open_research_task_blob(&authorization, digest)` returning `(descriptor, File)`.
   - **Drop `distributed` mutex** before writing `200 OK` headers and streaming file chunks to `stream` under `BLOB_DEADLINE`.

### 1.3 Buffered $O(N)$ Incremental Header Scan, Cumulative Deadlines & `EINTR` Retry (Defect #2)

1. **Cumulative Deadline Helper (`DeadlineIo`)**:
   - Every socket read, write, and flush executes inside a loop:
     ```rust
     let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
         return Err(timeout_error);
     };
     if remaining.is_zero() {
         return Err(timeout_error);
     }
     stream.set_read_timeout(Some(remaining))?; // or set_write_timeout
     ```
   - Retries `Err(e) if e.kind() == io::ErrorKind::Interrupted` (`EINTR`) immediately while re-checking the cumulative deadline.
   - Zero unbounded 100-second resets per single byte; a slowloris client dripping 1 byte/second is terminated strictly at `5s` (`HEAD_DEADLINE`).
2. **Buffered Chunk Reads + $O(N)$ Incremental `\r\n\r\n` Scan**:
   - Allocates a pre-reserved `HEADER_BUFFER_BYTES` (`4_608`) buffer wrapped in L1 `SecretBytes` (or zeroized on drop via `SecretBytes::from_bytes` / explicit byte-scrub guard with zero direct `zeroize` crate dependency).
   - Reads up to `HEADER_READ_CHUNK_BYTES.min(HEADER_BUFFER_BYTES - buf.len())` bytes per `stream.read(...)` call.
   - Tracks `prev_len` before each read and scans **only** `&buf[prev_len.saturating_sub(3)..]` for `b"\r\n\r\n"`, guaranteeing strictly $O(N)$ total comparisons (`<= HEADER_BUFFER_BYTES`).
   - Once `\r\n\r\n` is located at `end`:
     - Any trailing bytes `buf[end..]` already read from the TCP stream are copied into `body_prefix: Vec<u8>` (non-secret body bytes, or rejected if `method == "GET"` and `!body_prefix.is_empty()` or `body_prefix.len() > content_length`).
     - The raw header buffer is scrubbed and dropped immediately after parsing headers into `Request`.
   - Eliminates baseline `.expect("loop condition")` at `http.rs:400` by breaking out of the read loop directly with `let end = ...;`.

### 1.4 Strict `0x21..=0x7e` Bearer Token Grammar, Zeroized L1 `SecretBytes` & Constant-Time Auth (Defect #4)

1. **Strict Closed ASCII Header Grammar**:
   - Header names: `1..=64` ASCII bytes in `[A-Za-z0-9-]`, lowercased, no duplicates.
   - Non-`Authorization` header values: `0..=512` bytes strictly in `0x21..=0x7e` (printable non-space ASCII; rejects `0x00..=0x1f`, `0x20`, `0x7f`, and non-ASCII).
   - `Authorization` header value: MUST NOT bypass control-byte checks (closing baseline `http.rs:469–470`!). Enforces exact 50-byte grammar:
     - `value.len() == 50`
     - `&value[..7] == b"Bearer "`
     - `value[7..].iter().all(|&b| (0x21..=0x7e).contains(&b))` (strictly rejecting `0x00..=0x1f`, space `0x20`, DEL `0x7f`, and non-ASCII bytes).
     - Any violation fails closed with `DistributedResearchErrorCode::AuthenticationFailed` (`401 Unauthorized`) or `InvalidRequest` (`400 Bad Request` on malformed control bytes).
2. **Zero `.to_string()` Heap Leak of Credentials**:
   - `RequestHeaders` stores ONLY non-secret headers in `BTreeMap<String, String>`.
   - The `Authorization` token slice (`&raw_value[7..]`, 43 bytes) is moved directly into a dedicated field `authorization: Option<alfars_persistence::fs::credential::SecretBytes>` via `SecretBytes::from_bytes(token_slice.to_vec())` — **never** copied into a heap `String` via `.to_string()` and automatically zeroized on `Drop` by L1 `alfars-persistence`.
   - `credential_sha256(request)` hashes `secret.as_slice()` directly into `[u8; 32]` via L0a `Sha256Sink` (no intermediate hex `String` allocation) and passes `&[u8; 32]` to `coordinator.authenticate_research_credential(&digest)` which runs the constant-time full-roster XOR check in `authority.rs` ([coordination-transfer-and-audit.md §5.3.1](coordination-transfer-and-audit.md#531-authorityrs---error-types-config-transfer-pubcrate)).

### 1.5 HTTP/1.1 Framing, Post-Header Error Isolation, Bounded `250ms` `503` & Accept Resilience (Defect #5)

1. **`Connection: close` on Every Response**:
   - Every response emitted by `write_response`, `write_stream_response`, `write_error`, and `write_saturated_503` includes `Connection: close\r\n` unconditionally.
2. **Post-Header Error Isolation (`headers_sent` Guard)**:
   - `handle_connection` tracks `let mut headers_sent = false;`.
   - `write_stream_response` sets `*headers_sent = true` immediately prior to writing the `HTTP/1.1 200 OK` header bytes (using a single assembled header buffer write so partial headers never race).
   - If any handler returns `Err(error)`:
     - When `!headers_sent`: call `write_error(&mut stream, error, remaining_deadline)` returning a well-formed `application/json` `DistributedResearchErrorBody` with `Connection: close`.
     - When `headers_sent`: **do NOT call `write_error`**; close/drop `stream` immediately so a mid-stream I/O error never appends error JSON onto a `200 OK` binary body.
3. **Bounded `250ms` `503 Service Unavailable` on Connection Saturation**:
   - When `ConnectionAdmission::try_acquire()` returns `None` (`64` active handlers saturated), instead of silently closing the TCP socket (`http.rs:972`):
     - Call `write_saturated_503(stream)`: configures `stream.set_nodelay(true)` (best-effort) and `stream.set_write_timeout(Some(Duration::from_millis(250)))`, writes the pre-built static response:
       ```http
       HTTP/1.1 503 Service Unavailable\r\n
       Connection: close\r\n
       Content-Length: 97\r\n
       Content-Type: application/json\r\n
       \r\n
       {"format_version":1,"code":"coordinator_unavailable","detail":"coordinator connection limit saturated"}
       ```
       (with exact `Content-Length` computed from the static body bytes) under a hard `250ms` cumulative deadline (`EINTR` retry only within `250ms`), and drops `stream` immediately on completion, `WouldBlock`, timeout, or error.
4. **Transient Accept-Loop Resilience**:
   - Inside the accept loop:
     - `Err(e) if e.kind() == ErrorKind::WouldBlock` -> reap finished worker handles, sleep `ACCEPT_POLL_INTERVAL` (`10ms`), continue.
     - `Err(e) if matches!(e.kind(), ErrorKind::Interrupted | ErrorKind::ConnectionAborted)` -> continue immediately without terminating the listener.
     - Any other `Err(e)` -> record fatal `LabError::DistributedResearch { code: CoordinatorUnavailable, .. }`, break out of loop, join all active connection handles, and return the error.
5. **Tracked `JoinHandle` Pool Joined on `stop()` / `Drop` (Defect #3)**:
   - The accept loop owns `active_handlers: Vec<JoinHandle<()>>` (bounded to `<= MAX_IN_FLIGHT_CONNECTIONS` entries by `ConnectionAdmission`).
   - On every accept loop iteration (and before spawning a new handler), reap completed handles (`if handle.is_finished() { let _ = handle.join(); }`).
   - On loop exit (whether via `stop.load(Ordering::Acquire) == true` or fatal accept error), drain and `.join()` **every** remaining handle in `active_handlers` before the accept thread returns.
   - `CoordinatorServerHandle::stop()` and `CoordinatorServerHandle::drop()` set `stop.store(true, Ordering::Release)` and join the accept thread — guaranteeing **`0` leaked or detached threads** after `stop()` or `Drop` returns.

---

## 2. Hardened Loopback URI Parser (`config.rs`) & Headless Worker Runtime (`crates/alfars-distributed/src/worker.rs`)

`worker.rs` is a Depth-4 module depending strictly on `{error, types, config, transfer, task_exec}` (**`worker.rs ⊥ http.rs`**, zero Golden-4 hooks, zero `winsafe`, zero `reqwest`, zero `zeroize`, zero `sha2`, zero `tokio`).

### 2.1 Strict Zero-`reqwest` Loopback `http://` URI Parser (`config.rs`)

Replaces both `reqwest::Url::parse` calls (`research.rs:1099`, `worker.rs:131`), closing baseline scheme-bypass, IPv6 bracket rejection (`research.rs:1106`), and `localhost` IPv4/IPv6 ambiguity bugs:

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LoopbackHost {
    Ipv4,
    Ipv6,
    Localhost,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct LoopbackHttpEndpoint {
    pub(crate) host: LoopbackHost,
    pub(crate) port: u16,
}

impl LoopbackHttpEndpoint {
    /// Returns deterministic loopback candidate socket addresses in connection preference order:
    /// - `Ipv4`      -> `[127.0.0.1:port]`
    /// - `Ipv6`      -> `[[::1]:port]`
    /// - `Localhost` -> `[127.0.0.1:port, [::1]:port]` (IPv4 preferred, deterministic fallback)
    pub(crate) fn socket_addrs(&self) -> Vec<SocketAddr>;
}

pub(crate) fn parse_loopback_http_endpoint(raw: &str) -> Result<LoopbackHttpEndpoint, LabError>;
```

#### Parsing Grammar & Fail-Closed Validation Rules

1. **Control-Byte & Delimiter Rejection**: Reject any byte `< 0x21` or `>= 0x7f` (no whitespace, NUL, CR/LF, non-ASCII), and reject `'@'` (userinfo), `'?'` (query), and `'#'` (fragment).
2. **Exact Scheme**: Must start strictly with lowercase `"http://"` (`scheme == "http"`). Rejects `"https://"`, `"HTTP://"`, `"file://"`, or schemeless strings.
3. **Path**: Split `rest` after `"http://"` at the first `'/'` (if present). The remainder after `'/'` MUST be empty (`""`, i.e., path is absent or `"/"`). Any non-root path (`/v1`, `//`) is rejected with `InvalidRequest`.
4. **Host & Port Disambiguation**:
   - **IPv6 literal**: starts with `'['`:
     - Must match `"[::1]"` (default port `80`) or `"[::1]:<port>"` (`1..=65535`).
     - Rejects unbracketed `::1`, non-loopback IPv6 (`[::2]`, `[fe80::1]`), zone IDs (`%`), empty port `"[::1]:"`, leading signs/non-digits, leading zeros (`080`), or port `0`.
   - **IPv4 / `localhost`**: split on single `':'` (if present; reject multiple colons):
     - Host MUST be strictly `"127.0.0.1"` (`LoopbackHost::Ipv4`) or `"localhost"` (`LoopbackHost::Localhost`).
     - Rejects non-loopback hosts (`0.0.0.0`, `192.168.1.1`, `example.com`), other `127.x.y.z` aliases, or empty host.
     - Optional port must be canonical decimal digits in `1..=65535` (no leading zeros, no `+`/`-`), defaulting to `80` when omitted.
5. **Deterministic `Host` Header Construction in `worker.rs`**:
   - When connecting, `ResearchHttpClient::connect_initial` probes `endpoint.socket_addrs()` in deterministic order (`127.0.0.1:port` before `[::1]:port` for `localhost`), binds the resolved `SocketAddr`, and sets `self.host = resolved_addr.to_string()` (`"127.0.0.1:<port>"` or `"[::1]:<port>"`), guaranteeing exact match with the coordinator's `listener.local_addr().to_string()` `Host` check!

### 2.2 Zero Golden-4, Zero `winsafe`, Zero `zeroize` & L1 `SecretBytes` Credentials

- Deletes `Golden4WorkerControl` / `Golden4WorkerDirective` (`worker.rs:19, 798, 823–836`) completely.
- Replaces `struct WorkerCredential(Zeroizing<[u8; 43]>)` (`worker.rs:118–124, 557–559`) with `Arc<alfars_persistence::fs::credential::SecretBytes>` returned directly by `alfars_persistence::fs::credential::read_secret_bytes(&config.credential_file, &WORKER_CREDENTIAL_POLICY)` after validating exact 43-byte canonical unpadded base64url encoding of 32 bytes (zero direct `zeroize` crate dependency).
- Replaces all `sha2::Sha256` calls (`worker.rs:14, 475, 563, 587, 589`) with L0a `alfars_core::codec::canonical_json::Sha256Sink` (via `error::sha256_hex_bytes` and streaming `Sha256Sink` for binary hashing).

### 2.3 Hardened Worker HTTP Client & Bounded Blob Reads (Defects #2, #5, #6)

1. **Buffered $O(N)$ `read_head` + Cumulative Deadlines + `EINTR` Retry**:
   - Converts `read_head` and `read_body` from `&self` methods (fixing `2` baseline `clippy::unused_self` lints at `worker.rs:212, 313`) to free/associated functions taking `(stream, deadline)`.
   - Uses `1_024`-byte buffered chunk reads, incremental $O(N)$ `\r\n\r\n` scan (`prev_len.saturating_sub(3)`), `body_prefix` forwarding into `read_body` / `download`, `EINTR` retry, and strict cumulative deadlines (`HEAD_DEADLINE = 5s`, `CONTROL_DEADLINE = 30s` for JSON POSTs, `BLOB_DEADLINE = 100s` for blob GET/PUT).
2. **Strict `Connection: close` Validation**:
   - Validates `head.headers.get("connection").map(String::as_str) == Some("close")` on every coordinator response.
   - JSON `200 OK` exact header count = `3` (`connection`, `content-length`, `content-type: application/json`).
   - Blob `GET` `200 OK` exact header count = `5` (`connection`, `content-length`, `content-type: application/octet-stream`, `x-alfars-media-type`, `x-alfars-sha256`).
3. **Bounded `.take(expected + 1)` + Exact-Length Blob Reads (Defect #6)**:
   - Replaces `read_cached`'s unbounded `read_to_end` (`worker.rs:639–669`) by delegating directly to `transfer::ResearchTransferStore::read_blob_exact(descriptor, maximum)` (which checks `expected <= maximum`, reads via `file.take(expected.saturating_add(1))` with `EINTR` retry, and fails closed with `Integrity` if `bytes.len() != expected`).

### 2.4 `lease.renew_after` Renewal + Transient Retry, Runtime Arch, `/proc/self/exe` & Joined Active Threads (Defects #3, #7)

1. **`lease.renew_after`-Driven Renewal Interval (Replacing Hardcoded `95s`)**:
   - On receiving each leased `ResearchTaskLease`, validate `lease.renew_after.micros() > 0 && lease.renew_after < lease.lease_ttl` (fail closed with `Integrity` if violated).
   - Compute per-task `renew_interval = StdDuration::from_micros(task.lease.renew_after.micros())`.
   - Trigger renewal when `task.renewed_at.elapsed() >= renew_interval` (updating `task.lease` and `task.renewed_at` from each renewal response).
2. **Bounded Transient `CoordinatorUnavailable` Retry on `/v1/tasks/renew`**:
   - Constants: `RENEW_MAX_ATTEMPTS: usize = 3`, backoff delays `[200ms, 500ms, 1_000ms]` (each attempt skipped if elapsed time since `task.renewed_at` already exceeds `lease_ttl`).
   - Retry **only** when `coordinator_temporarily_unavailable(&error)` (`DistributedResearchErrorCode::CoordinatorUnavailable`).
   - Non-transient errors (`LeaseExpired`, `StaleFence`, `StaleSession`, `StaleGeneration`, `AuthenticationFailed`, `InvalidRequest`, `Conflict`, `Integrity`) fail immediately without retrying.
3. **Runtime Architecture Detection (`cfg!(target_arch)`)**:
   - Replaces hardcoded `ResearchWorkerArchitecture::X86_64` (`worker.rs:618`) with:
     ```rust
     fn host_worker_architecture() -> Result<ResearchWorkerArchitecture, LabError> {
         if cfg!(target_arch = "x86_64") {
             Ok(ResearchWorkerArchitecture::X86_64)
         } else {
             Err(distributed_error(
                 DistributedResearchErrorCode::UnsupportedCapability,
                 format!(
                     "distributed research worker requires x86_64 architecture (found {})",
                     std::env::consts::ARCH
                 ),
             ))
         }
     }
     ```
   - Similarly checks `cfg!(target_os = "linux")` / `cfg!(target_os = "windows")` and fails closed with `UnsupportedCapability` on unsupported operating systems (instead of silently reporting `Linux` on macOS/BSD!).
4. **Linux `/proc/self/exe` Binary Hashing**:
   - On `#[cfg(target_os = "linux")]`, opens `File::open("/proc/self/exe")` directly to hash the running binary's exact inode (eliminating `current_exe()` path-lookup / rename / unlinked-binary races).
   - On non-Linux targets, opens `std::env::current_exe()?`.
   - Streams bytes into L0a `Sha256Sink` with `EINTR` retry.
5. **Deterministic Active Task Thread Joining on Every Exit Path (Defect #3)**:
   - Wraps `active: Vec<ActiveTask>` inside a local RAII guard `struct ActiveTaskPool(Vec<ActiveTask>)` whose `Drop` implementation joins every remaining `JoinHandle` in `self.0` (ignoring inner task errors/panics during unwinding/error exit without double-panicking).
   - Guarantees that if `finish_task`, `/v1/tasks/renew`, or `/v1/tasks/lease` returns `Err(...)`, **zero** `execute_lease` worker threads remain detached after `run_research_worker` returns.

---

## 3. Synchronous `runtime.rs` & Hardened L4 `alfars-cli` Binaries (Zero `tokio` in `alfars-distributed`)

### 3.1 `crates/alfars-distributed/src/runtime.rs` (Depth 4 — Zero `tokio`)

`runtime.rs` replaces baseline `crates/alfars-distributed/src/coordinator.rs`, completely removing `tokio` from `crates/alfars-distributed/Cargo.toml`:

```rust
/// Loads a shared TOML config via bounded `O_NOFOLLOW` reading and opens
/// `(AlfarsLab, DistributedResearchCoordinator)` when `[distributed_research]` is present.
/// Returns `Ok(None)` for valid `version = 1` configs without `[distributed_research]`.
/// (Introduced in Stage 2; replaces `alfars-py/src/lab.rs:513–536`.)
pub fn open_distributed_coordinator_from_toml(
    config_path: &Path,
) -> Result<Option<(AlfarsLab, DistributedResearchCoordinator)>, LabError>;

/// Opens and serves the Linux single-authority research coordinator synchronously until
/// `stop` transitions to `true` (or a fatal listener error occurs), then joins all active
/// HTTP handler threads and calls `stop_research_coordinator()` cleanly on shutdown.
/// (Introduced in Stage 1a when dropping `tokio`; wired to `CoordinatorServerHandle` in Stage 2.)
pub fn run_research_coordinator_until(
    config_path: &Path,
    stop: Arc<AtomicBool>,
) -> Result<(), LabError>;
```

#### Behavioral & Shutdown Invariants (`run_research_coordinator_until`)

1. **Non-Linux Pre-Access Guard**: On `#[cfg(not(target_os = "linux"))]`, returns `Err(LabError::DistributedResearch { code: UnsupportedCapability, detail: "research coordinator authority requires Linux" })` immediately **before** touching `config_path` (preserving baseline `coordinator.rs:97–110`).
2. **Startup Failure Cleanup**: Opens `(mut lab, mut coordinator)` via `open_distributed_coordinator_from_toml(config_path)` (returning `InvalidRequest` if `[distributed_research]` is absent), calls `coordinator.start_research_coordinator(&mut lab)?`, clones listener, spawns `CoordinatorServerHandle::spawn(Arc::clone(&lab), Arc::clone(&distributed), listener, Arc::clone(&stop))?`. If spawning fails, closes the coordinator listener cleanly before returning `Err`.
3. **Graceful Synchronous Shutdown**:
   - Blocks in `let serve_result = handle.wait_until_stopped();` (accept thread exits promptly on `stop == true` and joins every active HTTP worker thread before returning).
   - Calls `stop_research_coordinator()` under `distributed` lock cleanly on shutdown:
     - If `serve_result` was `Err(e)`, still releases the coordinator listener (`force_close_listener()`) and returns `Err(e)`.
     - If `serve_result` was `Ok(())`, calls `coordinator.stop_research_coordinator()` and returns its `Result<(), LabError>` (so non-terminal waves or online workers are surfaced cleanly as `Conflict` rather than silently masked, while the HTTP listener is already stopped and all threads are joined).
4. **Concrete Production Caller**: `crates/alfars-cli/src/bin/alfars_coordinator.rs` (replacing retired `tokio`-based `run_research_coordinator` in Stage 1a so `alfars-distributed` compiles with zero `tokio` immediately!).

### 3.2 Hardened L4 `alfars-cli` Binaries (`alfars_coordinator.rs` & `alfars_worker.rs`)

Both `crates/alfars-cli/src/bin/alfars_coordinator.rs` and `crates/alfars-cli/src/bin/alfars_worker.rs` enforce:

1. **Crate-Level Safety**: `#![forbid(unsafe_code)]` at the top of both binary entry files.
2. **Standard CLI Flags (`--help` / `-h`, `--version` / `-V`, `--config <PATH>`)**:
   - `--help` or `-h` (sole arg) -> print concise usage block to stdout, return `ExitCode::SUCCESS`.
   - `--version` or `-V` (sole arg) -> print `alfars-coordinator <CARGO_PKG_VERSION>` / `alfars-worker <CARGO_PKG_VERSION>` to stdout, return `ExitCode::SUCCESS`.
   - `--config <PATH>` (exact 2 args, non-empty `<PATH>`) -> launch coordinator / worker.
   - Any other arguments -> print usage error to stderr, return `ExitCode::FAILURE`.
3. **OS Signal Ownership in `alfars_coordinator.rs` (`tokio::signal`)**:
   - Creates `stop = Arc::new(AtomicBool::new(false))` and a `tokio::sync::oneshot` completion channel `(done_tx, done_rx)`.
   - Spawns a named OS thread (`"alfars-coordinator-main"`) calling `alfars_distributed::run_research_coordinator_until(&config_path, Arc::clone(&stop))` and sending its `Result<(), LabError>` through `done_tx`.
   - Runs a lightweight `tokio::runtime::Builder::new_current_thread().enable_all().build()` driving `tokio::select!`:
     - `res = done_rx` -> coordinator exited on its own (e.g., startup config error or `AuthorityBusy`) — immediately exit signal wait without hanging!
     - `sig = ctrl_c()` (and `terminate.recv()` on `#[cfg(unix)]` for `SIGTERM`) -> set `stop.store(true, Ordering::Release)`, then await/join the coordinator thread so `CoordinatorServerHandle` joins all HTTP handlers and `stop_research_coordinator()` finishes cleanly before process exit!
   - If `tokio::runtime::Builder` or `SIGTERM` setup fails, sets `stop.store(true, Ordering::Release)` and joins the coordinator thread before returning `ExitCode::FAILURE` (closing baseline `coordinator.rs:63–80`'s leaked listener thread defect!).

---

## 4. Stage 3 PyO3 Surface Repairs, 3-Place `alfars.replay_coordination_audit` & Test Fixes

### 4.1 PyO3 Enum & Codec Repairs (`crates/alfars-py/src/{cluster_warehouse.rs, conversions.rs}`)

| Baseline Location | Baseline Defect | Mandatory Stage 2 / Stage 3 Repair |
|---|---|---|
| `crates/alfars-py/src/cluster_warehouse.rs:425–429` | `PyMiningWave::terminal_error` used `format!("{value:?}").to_ascii_lowercase()`, emitting `"authoritybusy"` instead of wire-canonical `"authority_busy"` | Return `self.inner.terminal_error.map(alfars_distributed::DistributedResearchErrorCode::as_str)` (`Option<&'static str>`) |
| `crates/alfars-py/src/conversions.rs:116–141` | Hand-rolled 19-arm `distributed_error_code()` match | Delegate directly to `code.as_str()` (from L0b `alfars-contracts`) |
| `crates/alfars-py/src/cluster_warehouse.rs:363–372, 465–471, 520–545` | Manual `wave_state` / `worker_state` / `operating_system` matches + hardcoded `"x86_64"`, `"cpu"`, and `"cpu_mine_data_cache_v1"` ignoring actual enum variants | Delete manual helper matches and delegate every getter directly to exhaustive `.as_str()`: `self.inner.state.as_str()`, `self.inner.platform.operating_system.as_str()`, `self.inner.platform.architecture.as_str()`, `self.inner.platform.compute.as_str()`, `self.inner.capabilities.iter().map(|c| c.as_str().to_string()).collect()` |
| `crates/alfars-py/src/cluster_warehouse.rs:281–300` | `PyMiningWaveSpec::new` directly imported `alfars_data::legacy::research::MiningDataSnapshotId::parse` and `FactorResearchScopeId::parse` | Delegate directly to `alfars_distributed::MiningWaveSpec::from_raw_ids(...)` |

### 4.2 PyO3 Thread Lifecycle, `py.detach` & `PyLab::drop` (`crates/alfars-py/src/{lab.rs, ns/cluster.rs}`)

1. **Replace `ResearchServer` & Duplicated TOML Startup (Stage 2)**:
   - `PyLab.research_server` changes type from `Arc<Mutex<Option<ResearchServer>>>` (`lab.rs:90`) to `Arc<Mutex<Option<alfars_distributed::CoordinatorServerHandle>>>` (deleting `struct ResearchServer` at `lab.rs:94–97`).
   - `PyLab::from_config` (`lab.rs:513–536`) calls `alfars_distributed::open_distributed_coordinator_from_toml(&expanded).map_err(lab_err)?`; on `Some((lab, coordinator))`, returns `Ok(Self::from_inner_distributed(lab, coordinator))`; on `None`, proceeds to non-distributed lab initialization.
   - `ClusterNS::start` (`ns/cluster.rs:85–122`) spawns `CoordinatorServerHandle::spawn(Arc::clone(&lab_ref.inner), Arc::clone(&lab_ref.distributed), listener, Arc::new(AtomicBool::new(false)))`.
2. **GIL Release via `py.detach` in `ClusterNS::stop()` (`ns/cluster.rs:125–148`, Defect #3)**:
   - Step 1: Under `lab` and `distributed` locks, call `coordinator.stop_research_coordinator().map_err(lab_err)?` (if non-terminal waves or online workers remain, returns `Conflict` immediately while keeping the HTTP listener alive!).
   - Step 2: Take `let handle = lab_ref.research_server.lock()?.take();`.
   - Step 3: Release the Python GIL while joining accept and worker threads:
     ```rust
     if let Some(handle) = handle {
         py.detach(move || handle.stop()).map_err(lab_err)?;
     }
     ```
3. **`impl Drop for PyLab` (`crates/alfars-py/src/lab.rs`, Defect #3)**:
   - Implement `Drop` on `PyLab` so dropping a Python `AlfarsLab` without calling `lab.cluster.stop()` or `lab.close()` never leaks running coordinator threads:
     ```rust
     impl Drop for PyLab {
         fn drop(&mut self) {
             if let Ok(mut guard) = self.research_server.lock()
                 && let Some(handle) = guard.take()
             {
                 let _ = handle.stop();
             }
         }
     }
     ```
   - Strictly non-panicking (handles poisoned locks gracefully via `if let Ok(...)` and ignores shutdown errors on drop).

### 4.3 `.pyi` `Literal` Precision (`py-alfars/alfars/__init__.pyi`)

Replace loose `str` annotations on distributed classes (`__init__.pyi:1402–1457`) with exact wire-canonical `Literal[...]` types matching the exhaustive Rust `as_str()` codecs:

- `MiningWave.terminal_error`: `Literal["invalid_request", "unsupported_version", "unsupported_capability", "authentication_failed", "scope_mismatch", "not_found", "integrity", "resource_limit", "authority_busy", "authority_binding_mismatch", "coordinator_unavailable", "lease_expired", "stale_session", "stale_generation", "stale_fence", "invalid_result", "nondeterministic_result", "conflict", "internal"] | None`
- `ResearchWorkerSession.state`: `Literal["active", "draining", "offline"]`
- `ResearchWorkerSession.operating_system`: `Literal["linux", "windows"]`
- `ResearchWorkerSession.architecture`: `Literal["x86_64"]`
- `ResearchWorkerSession.compute`: `Literal["cpu"]`
- `ResearchWorkerSession.capabilities`: `list[Literal["cpu_mine_data_cache_v1"]]`
- `ResearchWorkerDrainReceipt.state`: `Literal["active", "draining", "offline"]`

### 4.4 Three-Place Synchronized `alfars.replay_coordination_audit` (Stage 3)

Synchronized identically across:
1. `crates/alfars-py/src/lib.rs` (`m.add_function(wrap_pyfunction!(replay_coordination_audit, m)?)?;`, implemented in `crates/alfars-py/src/audit.rs`)
2. `py-alfars/alfars/__init__.py` (import from `._core` + `__all__`)
3. `py-alfars/alfars/__init__.pyi` (function stub + `__all__`)

#### Exact Python & Rust Interface Contract

```python
def replay_coordination_audit(
    events: Sequence[Mapping[str, object]],
    *,
    max_bytes: int = 16_777_216,
) -> list[dict[str, object]]:
    """Deterministically replay and validate a signed distributed coordination audit chain.

    Each entry in ``events`` must follow the ``SignedAuditEvent`` schema
    (``event_id``, ``kind``, ``at``, ``actor``, ``payload``, ``signature``, ``prev``).
    Non-coordination events are chain-checked and skipped; coordination events
    are validated fail-closed for canonical JSON, single authority, monotonic
    ``coordinator_generation``, sorted deduplicated ``owner_ids``, per-kind
    exact field shapes, and unique transition tuples.
    """
```

- **Input Validation & Bounds**:
  - Rejects `str`, `bytes`, or non-iterable `events` with `TypeError`.
  - Rejects `max_bytes < 1` or `max_bytes > 67_108_864` (64 MiB) or `bool` `max_bytes` with `ValueError`.
  - Serializes `events` via Python `json.dumps(..., allow_nan=False)` (failing closed with `ValueError` on `NaN`/`Inf` or non-JSON values), rejects encoded byte length `> max_bytes` with `ValueError`, and deserializes into `Vec<alfars_audit::SignedAuditEvent>` via L0a `deserialize_json_bounded(..., JsonLimits::new(max_bytes, 128))` (invalid schema -> `ValueError`).
- **Execution & Error Mapping**:
  - Calls `alfars_distributed::coordination_audit::replay_research_coordination(&signed_events)`.
  - Maps `AuditError::ValidationFailed` -> `AlfarsError("distributed coordination audit replay validation failed")` and `AuditError::Internal(msg)` -> `AlfarsError(msg)`.
- **Return Shape**:
  - Returns `list[dict[str, object]]`, one dictionary per replayed `ResearchCoordinationAudit` entry with exact keys:
    `format_version: int`, `kind: str`, `authority_id: str`, `coordinator_generation: int`, `wave_id: str | None`, `worker_id: str | None`, `session_id: str | None`, `task_id: str | None`, `fencing_epoch: int | None`, `owner_ids: list[str]`, `error: str | None` (canonical snake_case error code or `None`).

### 4.5 Test Path Fix & Stage 3 Offline Oracle / CI Test Scope

1. **`py-alfars/tests/test_distributed_mining.py:22` Fix**:
   - Change `REPO_ROOT = Path(__file__).resolve().parents[1]` (which resolved to `py-alfars/`, breaking `.data/tushare`, `Cargo.lock`, and `target/debug/alfars-worker` lookups!) to:
     ```python
     REPO_ROOT = Path(__file__).resolve().parents[2]
     ```
2. **Independent Stdlib-Only Oracle & Offline CI Suite (Stage 3)**:
   - **`py-alfars/tests/oracles/distributed_coordination_oracle.py`** (pure Python stdlib only — `hashlib`, `hmac`, `json`, `urllib` free): implements `5` independent reference families cross-checked against Rust/PyO3:
     1. **Canonical Domain Identity & SHA-256 Hashing Oracle**: `MiningWaveSpec.spec_id`, `MiningWaveId`, `ResearchCoordinatorAuthorityId`, `ResearchCoordinatorJournalId`, and `DistributedTaskLimits` closed-bound validation.
     2. **Fail-Closed Coordination Audit Replay Oracle**: Independent `replay_coordination_audit_oracle(events)` validating hash-chain `prev` links, duplicate `event_id`, canonical JSON roundtrip, schema/kind cross-consistency, monotonic `coordinator_generation`, strictly ascending `owner_ids`, per-kind shapes, and unique transition tuples — cross-checked directly against `alfars.replay_coordination_audit`.
     3. **Wire Enum Codec & `terminal_error` Parity Oracle**: Verifies all `19` `DistributedResearchErrorCode` values, `6` `MiningWaveState`, `3` `ResearchWorkerState`, `2` `ResearchWorkerOperatingSystem`, `ResearchWorkerArchitecture`, `ResearchWorkerCompute`, and `ResearchWorkerCapability` strings match serde `snake_case`.
     4. **Loopback HTTP/1.1 Framing & URI Grammar Oracle**: Reference parser for strict `http://` loopback URIs (`127.0.0.1`, `[::1]`, `localhost`), Bearer `0x21..=0x7e` token validation, incremental header boundary detection, and constant-time full-roster credential verification semantics.
     5. **Lease, Fencing Epoch & Wave Lifecycle State-Machine Oracle**: Reference state transitions (`Draft -> Discovering -> DiscoveryClosed -> Admitting -> Published`, lease grant/renew/expire/reassign fencing monotonicity, worker drain transitions).
   - **`py-alfars/tests/test_distributed_core.py`**: 100% hermetic offline suite (zero external Tushare lake required) exercising `alfars.replay_coordination_audit`, `DistributedTaskLimits`, `MiningWaveSpec`, error `.code` attributes, `.pyi` / `__all__` 3-place sync, and oracle cross-checks — enrolled as the **29th** CI Python suite in `Makefile` and `.github/workflows/ci.yml`.
