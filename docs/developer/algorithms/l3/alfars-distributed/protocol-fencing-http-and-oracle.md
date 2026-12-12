# `alfars-distributed` Domain-Separated Canonical Identities, Lock-Free HTTP/1.1 Transfer Framing, Fencing & Drain State Machines, Wave Replay & Pure-Python Oracle

> Layer: **L3 Business / Distributed Coordination & Worker Runtime Plane (`alfars-distributed`, Depth-3 L3 Crate · Zero `legacy/` Module)** · Governing ADR: [ADR-021](../../../decisions/ADR-021-l3-distributed-coordination-decomposition.md) · Architecture: [alfars-distributed.md](../../../architecture/modules/l3/alfars-distributed.md) · Upstream L3 Audit: [hash-chain-wal-decision-replay-and-reconcile.md](../alfars-audit/hash-chain-wal-decision-replay-and-reconcile.md) · Upstream L3 Warehouse: [isolation-locking-mark-sweep-and-declarative.md](../alfars-warehouse/isolation-locking-mark-sweep-and-declarative.md) · Upstream L3 Mine: [gp-similarity-dedup-and-oracle.md](../alfars-mine/gp-similarity-dedup-and-oracle.md) · Upstream L3 Lab: [factor-board-ledger-ml-bundle-and-oracle.md](../alfars-lab/factor-board-ledger-ml-bundle-and-oracle.md) · Upstream L1 Persistence: [checkpoint-snapshot-and-cas-sweep.md](../../l1/alfars-persistence/checkpoint-snapshot-and-cas-sweep.md) & [secure-fs-and-atomic-durability.md](../../l1/alfars-persistence/secure-fs-and-atomic-durability.md) · Upstream L0a Codec: [bounded-codec.md](../../l0/alfars-core/bounded-codec.md)

This design note specifies the exact cryptographic framing formats, constant-time credential matching, lock-free two-phase HTTP/1.1 blob transfer and $O(N)$ incremental header parsing, single-authority fencing and worker drain state machines, mining wave lifecycle and nondeterminism/idempotency rules, fail-closed coordination audit replay, and the independent stdlib-only pure-Python reference oracle for `crates/alfars-distributed`:

1. **Section 1 (`types`, `transfer`, `authority`, `worker`)**: Domain-separated canonical SHA-256 identity framing (`hash_canonical_bytes`, `identity_digest`, raw feature digest) migrated bit-for-bit onto L0a `Sha256Sink`, the complete registry of all production domain tags and L0b SHA-256 domain IDs, 43-byte canonical unpadded base64url credential validation over L1 `SecretBytes`, and full-roster `subtle`-free constant-time bearer verification.
2. **Section 2 (`http`, `config`, `worker`)**: Lock-free two-phase `PUT /v1/tasks/{task}/blobs/{sha256}` streaming and lock-free `POST`/`GET` I/O, $O(N)$ incremental `\r\n\r\n` framing with overflow prefix chaining, cumulative monotonic deadlines (`5s` head, `30s` JSON body, `100s` blob stream, `250ms` `503` overload rejection), `EINTR`/accept resilience, tracked joinable `CoordinatorServerHandle` teardown, and strict loopback `http://` URI parsing without `reqwest`.
3. **Section 3 (`authority`, `coordinator/sessions`, `worker`)**: Single-authority `coordinator_generation` reopen recovery, monotonic lease deadlines (`LEASE_TTL_MICROS = 300_000_000`, `RENEW_AFTER_MICROS = 100_000_000`), strictly monotonic `fencing_epoch`, the strict 7-level fencing error precedence (`Integrity -> StaleGeneration -> StaleSession -> NotFound -> StaleFence -> Conflict -> LeaseExpired`), physical `permitted_date_images` `FinalHoldout` isolation, and worker compatibility admission, re-registration supersession, and `Active -> Draining -> Offline` transitions.
4. **Section 4 (`coordinator/wave`, `coordinator/sessions`, `authority`, `task_exec`)**: Mining wave lifecycle (`Draft -> Discovering -> DiscoveryClosed -> Admitting [Prepared -> Submitted -> Committed] -> Published | Aborted`), checkpoint monotonicity vs. exact-payload idempotency, result commit first-commit vs. `ResultReplay` vs. `NondeterministicResult`/`InvalidResult` wave abort, and copy-on-write atomic journal + audit commit/rollback ordering.
5. **Section 5 (`coordination_audit` & Oracle)**: Complete deterministic `replay_research_coordination` specification across all 16 `ResearchCoordinationAuditKind` variants (including the 10-variant transition-uniqueness set) and the 5-family strictly-stdlib-only pure-Python reference oracle (`py-alfars/tests/oracles/distributed_coordination_oracle.py`) + offline CI gate (`py-alfars/tests/test_distributed_core.py`).
6. **Section 6**: Time, auxiliary space, and I/O/syscall/network complexity summary table.

> **L3 Depth-3 Distributed Coordination Boundary**: Every algorithm below enforces multi-node single-authority fencing, bounded loopback transport security, PIT holdout isolation, and deterministic audit replay downward over L0 (`alfars-core`, `alfars-contracts`), L1 (`alfars-data`, 100% legacy-free `alfars-persistence`), and lower-depth L3 crates (`alfars-audit`, `alfars-mine`, `alfars-warehouse`, `alfars-lab`). `alfars-distributed` never carries `sha2`, `zeroize`, `winsafe`, `rand`, `reqwest`, `tokio`, or direct L2 dependencies; all SHA-256 hashing delegates to L0a `Sha256Sink`, all CAS storage, OS file locking, atomic writes, and zeroized `SecretBytes` delegate to L1 `alfars-persistence`, and OS signal loops live exclusively in L4 `alfars-cli`.

---

## 1. Domain-Separated Canonical SHA-256 Identity & Constant-Time Credential Verification (`types`, `transfer`, `authority`, `worker`)

### 1.1 Canonical Wire Framing Functions & L0a `Sha256Sink` Bit-Identity Proof

`alfars-distributed` derives every cryptographic identifier through three deterministic SHA-256 constructions (replacing direct `sha2::Sha256` calls across `research.rs`, `http.rs`, `worker.rs`, and absorbed `transfer.rs` with L0a `alfars_core::codec::canonical_json::Sha256Sink`):

1. **Canonical Compact-JSON Framed Digest (`hash_canonical_bytes` / `hash_canonical`, `research.rs:122–141`)**:
   Given a NUL-terminated ASCII domain tag $d \in \Sigma^* \cdot \{\texttt{0x00}\}$ and a canonical Rust carrier $v$:
   $$J = \texttt{serde\_json::to\_vec}(v), \qquad \operatorname{hash\_canonical\_bytes}(d, v) = \operatorname{SHA256}\!\big(d \,\|\, \operatorname{be64}(|J|) \,\|\, J\big)$$
   where $\operatorname{be64}(k)$ encodes $k$ as an unsigned 64-bit big-endian integer (`(k as u64).to_be_bytes()`). `hash_canonical(d, v)` formats the 32-byte digest as 64 lowercase ASCII hex digits (`[0-9a-f]{64}`) via `alfars_core::ids::Sha256Hex::<()>::from_bytes`.
   - **Canonical Serialization Convention (Struct Declaration Order, Zero Whitespace)**: Unlike `alfars-lab`'s key-sorted `PipelineSpec` pretty/spaced JSON (`(", ", ": ")`), `hash_canonical_bytes` and `canonical_json_to_vec_bounded` serialize via `serde_json::to_vec` / `serde_json::to_writer` using compact separators `(",", ":")` (`ensure_ascii=False`) with **exact Rust struct field declaration order** for structs, positional JSON arrays for Rust tuples, and ascending key order for `BTreeMap` fields (see `crates/alfars-core/src/codec/canonical_json.rs:182–183`). Any independent verifier must preserve struct field order rather than applying `sort_keys=True` globally.

2. **Prefix-Free Multi-Field Byte Digest (`identity_digest`, `research_transfer.rs:115–124` -> `transfer.rs`)**:
   Given a NUL-terminated domain tag $d$ and an ordered slice of $n$ raw byte fields $F = [f_0, f_1, \dots, f_{n-1}]$:
   $$\operatorname{identity\_digest}(d, F) = \operatorname{hex}\!\left(\operatorname{SHA256}\!\left(d \,\|\, \operatorname{be64}(n) \,\|\, \big\|_{i=0}^{n-1} \big(\operatorname{be64}(|f_i|) \,\|\, f_i\big)\right)\right)$$
   - **Injectivity Proof**: Framing both arity $n$ and each field's exact byte length $|f_i|$ in fixed 8-byte big-endian headers produces a uniquely decodable prefix-free encoding over $(\{0,1\}^*)^*$, eliminating cross-field concatenation collisions (e.g., `["ab", "c"]` vs. `["a", "bc"]`).
   - **OS Path Encoding (`path_identity_bytes`, `research_transfer.rs:103–113`)**: On Unix/Linux, `path.as_os_str().as_bytes()` feeds raw normalized OS path bytes; on non-Unix targets, `path.to_string_lossy().as_bytes()`.

3. **Raw Newline-Delimited Worker Feature Digest (`worker.rs:589–594`)**:
   $$\operatorname{feature\_fingerprint} = \operatorname{hex}\!\left(\operatorname{SHA256}\!\left(\texttt{b"alfars.research-worker-features.v1\textbackslash 0"} \,\|\, \texttt{b"cpu\_mine\_data\_cache\_v1\textbackslash n"} \,\|\, \Delta_{\text{gpu}}\right)\right)$$
   where $\Delta_{\text{gpu}} = \texttt{b"gpu\textbackslash n"}$ when compiled with `--features gpu` and empty `b""` otherwise. Note this digest streams raw newline-terminated feature lines **without** length prefixes.

4. **L0a `Sha256Sink` Bit-Identity Proof**:
   `alfars_core::codec::canonical_json::Sha256Sink` wraps `sha2::Sha256` directly behind `std::io::Write` (`canonical_json.rs:123–178`). Feeding $d$, $\operatorname{be64}(\cdot)$, and payload bytes via `Write::write_all` into `Sha256Sink` invokes the exact same Merkle–Damgård compression chain as `sha2::Sha256::update`, guaranteeing **0-bit divergence** across every digest while removing `sha2` from `crates/alfars-distributed/Cargo.toml`.

### 1.2 Complete Domain-Tag & L0b Distributed Identity Registry

All nine distributed domain IDs live together in L0b `crates/alfars-contracts/src/domain_ids/distributed.rs` (including `ResearchCoordinatorAuthorityId` and `ResearchCoordinatorJournalId` promoted from `alfars-persistence::legacy::research_transfer` under ADR-021 Stage 1a), each newtyping `alfars_core::ids::Sha256Hex<Tag>` (`64` lowercase hex bytes `[0-9a-f]{64}`).

| # | Domain Tag (Exact Wire Bytes) | Framing Function | Exact Input Payload / Field Tuple | Output Identity / Field | Source Reference |
|---|---|---|---|---|---|
| **1** | `b"alfars.research-coordinator-journal-v1\0"` | `identity_digest` ($n = 2$) | `[path_identity_bytes(journal_root), journal_schema.as_bytes()]` | `ResearchCoordinatorJournalId` (L0b) | `research_transfer.rs:234–237` |
| **2** | `b"alfars.research-coordinator-warehouse-root-v1\0"` | `identity_digest` ($n = 3$) | `[path_identity_bytes(warehouse_root), warehouse_format_version.to_be_bytes(), warehouse_research_namespace.as_bytes()]` | `warehouse_root_fingerprint` | `research_transfer.rs:238–245` |
| **3** | `b"alfars.research-coordinator-transfer-root-v1\0"` | `identity_digest` ($n = 1$) | `[path_identity_bytes(transfer_root)]` | `transfer_root_fingerprint` | `research_transfer.rs:246–249` |
| **4** | `b"alfars.research-coordinator-authority-v1\0"` | `identity_digest` ($n = 8$) | `[journal_id, journal_schema, warehouse_format_version.to_be_bytes(), warehouse_research_namespace, warehouse_root_fingerprint, transfer_root_fingerprint, credential_set_fingerprint, worker_policy_fingerprint]` | `ResearchCoordinatorAuthorityId` (L0b) | `research_transfer.rs:250–262, 292–304` |
| **5** | `b"alfars.mining-wave-spec\0"` | `hash_canonical_bytes` | `MiningWaveSpecIdentity { format_version, research_namespace, profile, research_scope_id, data_snapshot_id, discovery_requests, limits }` | `MiningWaveSpecId` (L0b) | `research.rs:305–316` |
| **6** | `b"alfars.mining-wave\0"` | `hash_canonical_bytes` | `(spec.research_namespace, sequence, &spec.spec_id)` | `MiningWaveId` (L0b) | `research.rs:2926–2929` |
| **7** | `b"alfars.research-task\0"` | `hash_canonical_bytes` | `(wave_id, ResearchTaskKind::DiscoveryFold, ordinal_u32, &input_owners, ResearchWorkerCapability::CpuMineDataCacheV1)` | `ResearchTaskId` (L0b) | `research.rs:3358–3367` |
| **8** | `b"alfars.research-task-envelope\0"` | `hash_canonical` | `ResearchTaskEnvelope` serialized with **`fingerprint: ""`** (empty placeholder string prior to sealing) | `envelope.fingerprint` | `research.rs:3461–3477` |
| **9** | `b"alfars.research-worker\0"` | `hash_canonical_bytes` | `(node_name, credential_sha256)` | `ResearchWorkerId` (L0b) | `research.rs:4401–4404` |
| **10** | `b"alfars.research-worker-session\0"` | `hash_canonical_bytes` | `(&worker_id, coordinator_generation, ordinal)` | `ResearchWorkerSessionId` (L0b) | `research.rs:4462–4465` |
| **11** | `b"alfars.research-task-checkpoint\0"` | `hash_canonical_bytes` | `(&checkpoint.task_id, checkpoint.sequence, checkpoint.task_fingerprint, checkpoint.payload.sha256, &lease.worker_session_id, lease.fencing_epoch)` | `ResearchTaskCheckpointId` (L0b) | `research.rs:4949–4959` |
| **12** | `b"alfars.research-task-result-receipt\0"` | `hash_canonical_bytes` | `(&result.task_id, result.task_fingerprint, result.semantic_owner_id, result.semantic_owner_sha256, &lease.worker_session_id, lease.fencing_epoch)` | `ResearchTaskReceiptId` (L0b) | `research.rs:5274–5284` |
| **13** | `b"alfars.research-worker-features.v1\0"` | Raw newline stream | `b"cpu_mine_data_cache_v1\n"` + optional `b"gpu\n"` | `build.feature_fingerprint` | `worker.rs:589–594` |
| **14** | `b"alfars.research-worker-compatibility-policy\0"` | `hash_canonical` | `(format_version, code_git_hash, cargo_lock_sha256, rustc_semver, feature_fingerprint, allowed_binaries)` | `worker_policy.deterministic_fingerprint` | `research.rs:869–881` |
| **15** | `b"alfars.research-worker-credential-set\0"` | `hash_canonical` | Sorted `Vec<(node_name, credential_sha256)>` (ascending unique `node_name`) | `credential_set_fingerprint` | `research.rs:1664–1671` |
| **16** | `b"alfars.distributed-mine-semantic-task\0"` | `hash_canonical` | `(FORMAT_VERSION, data_snapshot_id, request_ordinal, request_fingerprint, deterministic_seed, max_task_allocation_bytes)` | `payload.task_fingerprint` | `research.rs:1569–1587` |
| **17** | `b"alfars.distributed-universe-selection\0"` | `hash_canonical` | `(selection.resolved_base(), selection.sorted_excludes(), &participation, &instrument_ids)` | `universe_selection_fingerprint` | `research.rs:2675–2683` |
| **18** | `b"alfars.mining-wave-factor-batch\0"` | `hash_canonical` | `&FactorBatchTaskRequest` (`TestCohort`) | `admission.request_fingerprint` | `research.rs:4207–4208` |
| **19** | `b"alfars.mining-wave-factor-report\0"` | `hash_canonical` | `&FactorBatchReport` | `admission.report_fingerprint` | `research.rs:4088, 4312` |

> **Retiring Test-Only Tag**: `b"alfars.mining-performance-abandon\0"` (`research.rs:3694`) belongs strictly to the deleted `#[cfg(test)]` Golden-4 benchmark hooks and is permanently removed in ADR-021 Stage 1a.

### 1.3 43-Byte Canonical Unpadded Base64url Credential Validation & L1 `SecretBytes` Hygiene

1. **Mathematical Canonicality Invariant (`worker.rs:513–560`)**:
   - A 32-byte (256-bit) bearer secret encodes under unpadded RFC 4648 §5 base64url (`[A-Za-z0-9-_]`) into exactly $\lceil 256 / 6 \rceil = 43$ ASCII characters.
   - Because $43 \times 6 = 258$ bits carry 256 payload bits plus 2 trailing zero bits, the final character `bytes[42]` MUST satisfy:
     $$\operatorname{base64url\_index}(\texttt{bytes}[42]) \;\;\&\;\; \texttt{0b11} == 0$$
     where `base64url_index` maps `A..=Z -> 0..=25`, `a..=z -> 26..=51`, `0..=9 -> 52..=61`, `'-' -> 62`, `'_' -> 63`.
   - Exactly 16 alphabet characters have zero low-2 bits: `{'A','E','I','M','Q','U','Y','c','g','k','o','s','w','0','4','8'}`. Any other final character (e.g., `"AAA...AAB"` with `index('B') = 1`) encodes non-zero padding bits and is rejected fail-closed so two distinct bearer strings can never represent the same 32-byte secret.

2. **Physical Credential File Policy (`worker.rs:524–560`)**:
   - Workers load `config.credential_file` strictly via L1 `alfars_persistence::fs::credential::read_secret_bytes` with:
     ```rust
     CredentialReadPolicy {
         max_bytes: 43,
         allowed_unix_modes: &[0o600],
         require_same_owner: true,
         reject_nul_bytes: false,
     }
     ```
     - **Unix**: `O_NOFOLLOW | O_CLOEXEC`, `is_file && nlink == 1`, `uid == geteuid()`, exact mode `0o600`, pre/post-open `(dev, ino)` anti-TOCTOU identity verification.
     - **Windows**: NTFS fixed volume, non-reparse (`FILE_FLAG_OPEN_REPARSE_POINT`), owner SID + protected owner-only DACL.
   - The returned L1 `SecretBytes` (wrapping `Zeroizing<Vec<u8>>` with redacted `Debug`) is retained directly inside `WorkerCredential(SecretBytes)` — eliminating direct `zeroize` from `alfars-distributed`.

3. **Hardened HTTP `Authorization` Parsing (Defect #4 Fix)**:
   - Baseline `http.rs:469–470, 484, 551` exempted `Authorization` from the closed printable-ASCII byte filter (admitting ASCII control bytes `0x00..=0x1f` and `0x7f`), copied the header value via `.to_string()` into an un-zeroized heap `String` inside `BTreeMap<String, String>`, and skipped base64url canonicality checking.
   - Hardened protocol in `http.rs`:
     1. Reject **all** ASCII control bytes (`byte < 0x20 || byte == 0x7f`) across every header value before dispatch (`Authorization` allows strictly `0x20..=0x7e`; all other headers allow strictly `0x21..=0x7e`).
     2. Extract the raw `Authorization` header bytes directly from the zeroized header scratch buffer into `request.authorization: Option<SecretBytes>` (never inserting into `BTreeMap<String, String>`, zero `.to_string()` copies), scrubbing the header scratch buffer immediately after parsing.
     3. Enforce exact 50-byte grammar: `bytes.len() == 50`, `&bytes[..7] == b"Bearer "`, and `&bytes[7..50]` passes the exact 43-byte canonical unpadded base64url check (`base64url_index(b).is_some()` for all 43 bytes and `base64url_index(bytes[49]) & 0b11 == 0`), mapping any failure to `AuthenticationFailed` (`401`).
     4. Hash `&bytes[7..50]` directly into L0a `Sha256Sink` to obtain the 64-byte lowercase hex digest (or 32-byte digest) passed to `authenticate_research_credential`.

### 1.4 Full-Roster `subtle`-Free Constant-Time Credential Verification (Defect #4 Fix)

Baseline `research.rs:2058–2063` used `credential_roster.iter().find_map(|(node, expected)| (expected.as_bytes() == credential_sha256.as_bytes()).then_some(node.clone()))`, leaking both byte-prefix match length (via short-circuit slice `==`) and roster slot position (via early exit from `find_map`).

Hardened `authority::authenticate_research_credential` executes a **`subtle`-free, branchless, full-roster constant-time scan** over all $R$ entries (`1 <= R <= MAX_AUTHORITY_WORKERS = 1_024`):

1. **Public-Length Pre-Check**: Verify `presented.len() == 64 && valid_sha256(presented)` (fixed public digest length 64 ASCII bytes; invalid format rejects with `AuthenticationFailed` without touching roster secrets). Every roster entry `expected` is already validated to length 64 lowercase hex at config load (`research.rs:988`).
2. **Full-Roster Bitwise Accumulator**:
   ```rust
   let presented_bytes = presented.as_bytes(); // len == 64
   let mut matched_idx: usize = 0;
   let mut found_mask: u8 = 0;

   for (idx, (_node, expected)) in roster.iter().enumerate() {
       let expected_bytes = expected.as_bytes(); // len == 64
       let mut diff: u8 = 0;
       for (&a, &b) in expected_bytes.iter().zip(presented_bytes.iter()) {
           diff |= a ^ b;
       }
       // Branchless zero-test: equals 1 iff diff == 0, else 0.
       let is_match: u8 = ((u16::from(std::hint::black_box(diff)).wrapping_sub(1)) >> 8) as u8 & 1;
       let select_mask: usize = 0usize.wrapping_sub(usize::from(is_match));
       matched_idx = (matched_idx & !select_mask) | (idx & select_mask);
       found_mask |= is_match;
   }

   if std::hint::black_box(found_mask) != 0 {
       Ok(roster[matched_idx].0.clone())
   } else {
       Err(distributed_error(
           DistributedResearchErrorCode::AuthenticationFailed,
           "worker credential is not admitted",
       ))
   }
   ```
3. **Bit-Arithmetic Correctness Proof**:
   - If `diff == 0`: `u16::from(0u8).wrapping_sub(1) == 0xFFFF`, `(0xFFFF >> 8) as u8 & 1 == 1`, `select_mask == usize::MAX`, so `matched_idx` becomes `idx` and `found_mask` becomes `1`.
   - If `diff in 1..=255`: `u16::from(diff).wrapping_sub(1) in 0x0000..=0x00FE`, `(val >> 8) as u8 & 1 == 0`, `select_mask == 0`, so `matched_idx` and `found_mask` remain unchanged.
   - **Duplicate Credential Guard**: At launch config validation (`config.rs`), enforce uniqueness of both `node_name` and `credential_sha256` across `credential_roster` so at most one roster index can ever produce `is_match == 1`.
   - **Constant-Time Bound**: Every authentication call executes strictly $64 \cdot R$ XOR/OR byte operations regardless of match index or prefix overlap, with zero external `subtle` dependency and zero secret-dependent control flow.

---

## 2. Lock-Free Two-Phase `PUT /v1/blobs` Streaming, $O(N)$ Incremental HTTP/1.1 Framing & Zero-`reqwest` Loopback URI Parser (`http`, `config`, `worker`)

### 2.1 Closed HTTP/1.1 Protocol Constants, Endpoint Allowlists & Status Matrix

The coordinator control plane serves a closed loopback HTTP/1.1 protocol (`http.rs:28–63, 179–201`; `worker.rs:39–46`). Every request must match an exact endpoint header roster, strict ASCII grammar, and explicit `Content-Length` (chunked transfer encoding and persistent keep-alive pipelining are intentionally excluded).

| Constant | Value | Role & Invariant |
|---|---|---|
| `HEADER_BUFFER_BYTES` | `4_608` | Hard pre-parser cap on HTTP start line + headers + `\r\n\r\n` (`512 + 4_096`) |
| `START_LINE_BYTES` | `512` | Max ASCII byte length of HTTP start line (`METHOD PATH HTTP/1.1`) |
| `HEADER_SECTION_BYTES` | `4_096` | Max cumulative byte length of header lines + CRLF delimiters (`2 + sum(len + 2)`) |
| `MAX_HEADER_FIELDS` | `16` | Max header fields per request |
| `MAX_HEADER_NAME_BYTES` / `VALUE_BYTES` | `64` / `512` | Per-field ASCII header name (`[A-Za-z0-9-]`) and value bounds |
| `REGISTER_BODY_BYTES` | `65_536` (`64 KiB`) | Max JSON body for `POST /v1/workers/register` |
| `LEASE_BODY_BYTES` | `4_096` (`4 KiB`) | Max JSON body for `POST /v1/tasks/lease` |
| `TASK_BODY_BYTES` / `CONTROL_BYTES` | `16_777_216` (`16 MiB`) | Max JSON body for `POST /v1/tasks/{renew, checkpoint, commit, status}` |
| `ERROR_DETAIL_BYTES` / `ERROR_BYTES` | `4_096` / `8_192` | UTF-8 char-boundary truncated error detail / worker error body cap |
| `MAX_IN_FLIGHT_CONNECTIONS` | `64` | Upper bound on simultaneous worker permits in `ConnectionAdmission` |
| `HEAD_DEADLINE` | `5s` | Cumulative monotonic deadline for reading an HTTP request/response head (Slowloris guard) |
| `JSON_BODY_DEADLINE` | `30s` | Cumulative monotonic deadline for reading/writing JSON control bodies |
| `BLOB_STREAM_DEADLINE` | `100s` | Cumulative monotonic deadline for streaming `PUT`/`GET` blob payloads |
| `OVERLOAD_503_WRITE_TIMEOUT` | `250ms` | Hard write deadline for `503 Service Unavailable` saturation rejection |
| `ACCEPT_POLL` / `STOP_POLL` | `10ms` / `100ms` | Nonblocking accept sleep / per-`read()` timeout ceiling for cooperative stop |

#### Closed Endpoint & Header Allowlist Matrix

| Method & Route | Exact Required Lowercase Header Allowlist | Content-Type | Request Body Cap |
|---|---|---|---|
| `POST /v1/workers/register` | `JSON_HEADERS` (`4`): `authorization`, `content-length`, `content-type`, `host` | `application/json` | `65_536` B |
| `POST /v1/tasks/lease` | `JSON_HEADERS` (`4`) | `application/json` | `4_096` B |
| `POST /v1/tasks/{renew, checkpoint, commit, status}` | `JSON_HEADERS` (`4`) | `application/json` | `16_777_216` B |
| `GET /v1/tasks/{task}/blobs/{sha256}` | `BLOB_GET_HEADERS` (`8`): `authorization`, `content-length`, `host`, `x-alfars-coordinator-generation`, `x-alfars-fencing-epoch`, `x-alfars-format-version`, `x-alfars-task-fingerprint`, `x-alfars-worker-session-id` | *(none)* | `0` B |
| `PUT /v1/tasks/{task}/blobs/{sha256}` | `BLOB_PUT_HEADERS` (`11`): `BLOB_GET_HEADERS` + `content-type`, `x-alfars-media-type`, `x-alfars-sha256` | `application/octet-stream` | Task `max_{checkpoint,result}_bytes <= max_transfer_blob_bytes` |

- **Synchronized `Connection: close` Contract (Defect #5 Fix)**: Every server response (JSON `200`, error JSON, blob stream `200`, and `503` overload) emits `Connection: close\r\n`. Synchronously, the worker response parser accepts the exact closed response rosters:
  - JSON `200`: `{"connection": "close", "content-length": <n>, "content-type": "application/json"}` (`3` headers).
  - Blob `GET` `200`: `{"connection": "close", "content-length": <n>, "content-type": "application/octet-stream", "x-alfars-sha256": <hex>, "x-alfars-media-type": <name>}` (`5` headers).
- **Exact HTTP Status Mapping (`http.rs:179–201`)**:
  - `200 OK`: Success.
  - `400 Bad Request`: `InvalidRequest`, `UnsupportedVersion`, `UnsupportedCapability`, `ScopeMismatch`.
  - `401 Unauthorized`: `AuthenticationFailed`.
  - `404 Not Found`: `NotFound` (validated **before** reading any `POST` body — closing Defect #5's `16 MiB` unknown-route allocation).
  - `409 Conflict`: `Integrity`, `AuthorityBindingMismatch`, `LeaseExpired`, `StaleSession`, `StaleGeneration`, `StaleFence`, `InvalidResult`, `NondeterministicResult`, `Conflict`.
  - `413 Payload Too Large`: `ResourceLimit`.
  - `503 Service Unavailable`: `AuthorityBusy`, `CoordinatorUnavailable`, `Internal` (and connection admission saturation).

### 2.2 Lock-Free Two-Phase `PUT /v1/blobs` Streaming & Lock-Free `POST`/`GET` I/O (Defects #1, #3, #5)

#### Baseline Defect (`http.rs:803–888`)
Baseline `handle_blob_put` holds `distributed.lock()` across the entire `PUT /v1/tasks/{task}/blobs/{sha256}` TCP body stream (up to `100s`) and across `write_json(stream, &response)`, while every `POST` handler holds both `lab.lock()` and `distributed.lock()` across `write_json`. One slow uploader or zero-window TCP peer stalls all concurrent `/v1/tasks/renew` calls, triggering cascading lease expiry across the cluster.

#### Hardened Two-Phase Lock-Free `PUT /v1/blobs` Protocol

```mermaid
sequenceDiagram
    participant Peer as Worker TCP Peer
    participant Conn as HTTP Worker Thread
    participant Lock as distributed Mutex
    participant CAS as L1 BlobStore (Arc Clone)

    Peer->>Conn: PUT /v1/tasks/{task}/blobs/{sha256} + 11 headers (5s head deadline)
    Conn->>Conn: Phase 0: Validate path/header digest, media_type, descriptor (0 locks)
    Conn->>Lock: Phase 1: Acquire distributed mutex
    Conn->>Lock: ensure_session_node + validate_blob_upload_authorization (fence + byte caps)
    Lock-->>Conn: Clone lightweight Arc-backed ResearchTransferStore
    Conn->>Lock: Drop distributed mutex BEFORE reading body bytes
    Conn->>CAS: Phase 2 (UNLOCKED): stage(descriptor, DeadlineReader(100s, Take(byte_len)))
    CAS-->>Conn: StagedBlob (temp file fsynced, exact byte_len & SHA-256 verified)
    Conn->>Lock: Phase 3: Re-acquire distributed mutex
    Conn->>Lock: Re-verify ensure_session_node + validate_blob_authorization (TOCTOU fence guard)
    alt Fence still live
        Conn->>CAS: staged.publish() (NOREPLACE rename + dir fsync + reopen verify)
        Conn->>Conn: Serialize ResearchBlobUploadReceipt JSON to Vec<u8>
        Conn->>Lock: Drop distributed mutex
        Conn->>Peer: Phase 4 (UNLOCKED): Write 200 OK + Connection: close + JSON body
    else Lease expired / reassigned / worker drained during upload
        Conn->>CAS: Drop StagedBlob (automatically unlinks staging temp file)
        Conn->>Lock: Drop distributed mutex
        Conn->>Peer: Write 409 Conflict (StaleFence / LeaseExpired / StaleGeneration)
    end
```

1. **Phase 0 (Pre-Lock Structural Validation)**: Parse `(task_id, path_digest)` via `blob_parts`, verify `x-alfars-sha256 == path_digest`, parse `ResearchBlobLeaseAuthorization`, and construct `ResearchTransferBlobDescriptor` enforcing `media_type in {MineDiscoveryCheckpoint, MineDiscoveryResult}` (else `ScopeMismatch`).
2. **Phase 1 (Short Lock — Authorize & Clone `ResearchTransferStore`)**: Acquire `distributed.lock()`, verify `ensure_session_node` and `validate_blob_upload_authorization` (checking live fence + `byte_len <= max_{checkpoint,result}_bytes <= max_transfer_blob_bytes`), clone `transfer_store: ResearchTransferStore` ($O(1)$ `Arc<BlobStoreInner>` reference increment), and **drop `distributed_guard` immediately**.
3. **Phase 2 (Unlocked Bounded Streaming into L1 `BlobStore` Staging)**: Chain any header-read overflow prefix `prefix_bytes` ahead of `stream`, wrap in `DeadlineReader` enforcing cumulative `BLOB_STREAM_DEADLINE = 100s` with `EINTR` retry and exact `Take(descriptor.byte_len)`, and invoke `transfer_store.stage(&descriptor, &mut bounded_reader)?` with **zero mutexes held**. L1 `BlobStore::stage` streams in `buffer_bytes` (`4 KiB..=1 MiB`) chunks to `<transfer_root>/staging/.blob.<pid>.<seq>.<nonce>.tmp` (`O_CREAT | O_EXCL | O_NOFOLLOW`), checks exact byte count and SHA-256, and `fsync`s the temp file. Any timeout, truncation, or digest mismatch drops `StagedBlob` (auto-unlinking the temp file) without ever blocking another worker.
4. **Phase 3 (Short Lock — Re-Fence & Atomic `NOREPLACE` Publish)**: Re-acquire `distributed.lock()`, re-run `ensure_session_node` and `validate_blob_authorization` (closing the upload-window TOCTOU race where the lease expired or was reassigned while streaming), publish via `staged.publish()` (`NOREPLACE` rename + parent `fsync` + post-publish reopen verification + content-verified deduplication on `AlreadyExists`), serialize `ResearchBlobUploadReceipt` to `Vec<u8>` in memory, and **drop `distributed_guard`**.
5. **Phase 4 (Unlocked Socket Write)**: Write the `200 OK` response bytes to `stream` under `JSON_BODY_DEADLINE` with `Connection: close` and `EINTR` retry.

#### Symmetric Lock-Free `POST`, `GET` & Tracked `CoordinatorServerHandle` Teardown
- **All `POST` Handlers**: Validate `(method, path)` against the closed 6-route table **before** reading the request body (returning `404 Not Found` immediately without allocating up to `16 MiB` — Defect #5). Read and decode canonical bounded JSON **outside** locks, hold `lab` + `distributed` locks strictly during the pure state transition and in-memory JSON encoding of the response `Vec<u8>`, **drop both locks**, and write to the TCP socket lock-free.
- **`GET /v1/tasks/{task}/blobs/{sha256}` & `headers_sent` Guard (Defect #5)**: Open the verified `std::fs::File` under a brief `distributed` lock, drop the lock, and track `let mut headers_sent = false;`. Immediately before flushing the `200 OK` response header block, set `headers_sent = true`. If any read/write/integrity error occurs once `headers_sent == true`, close the socket immediately **without** calling `write_error` (preventing corrupted JSON error frames appended mid-octet-stream!).
- **Tracked `CoordinatorServerHandle` Shutdown (Defect #3)**: Replace detached `drop(handle)` (`http.rs:971`) with a bounded `WorkerRegistry` (`<= MAX_IN_FLIGHT_CONNECTIONS = 64` slots of `{ done: Arc<AtomicBool>, handle: JoinHandle<()> }`, reaped lazily before every spawn). Calling `CoordinatorServerHandle::stop()` (and `Drop`) sets `stop = true`, joins `accept_thread` first (guaranteeing zero future spawns), then drains and joins every remaining connection worker thread (each observing `stop` within `<= STOP_POLL = 100ms`).

### 2.3 $O(N)$ Incremental `\r\n\r\n` Framing State Machine, Overflow Chaining & Cumulative Deadlines (Defects #2 & #5)

#### Baseline Defect (`http.rs:378–399`; `worker.rs:220–241`)
Both server and worker read headers 1 byte per `read()` syscall (`[0u8; 1]`) and scan `header.windows(4)` from offset `0` on every byte under a per-syscall `100s` timeout (`http.rs:39`) — incurring up to $4{,}608$ syscalls, $\Theta(N^2)$ comparisons ($\approx 1.06 \times 10^7$ byte checks), and an unbounded Slowloris window ($4{,}608 \times 99\text{ s} \approx 5.28\text{ days}$ per connection!).

#### Hardened Incremental Chunked Header Scanner

```mermaid
flowchart LR
    S0["Start: deadline = now + HEAD_DEADLINE (5s), buf = ZeroizedVec(cap=4608)"] --> S1{"stop_flag set?"}
    S1 -- "Yes" --> E_STOP["Abort / Close cleanly"]
    S1 -- "No" --> S2{"now >= deadline?"}
    S2 -- "Yes" --> E_TO["Fail: InvalidRequest (header timeout)"]
    S2 -- "No" --> S3["set_read_timeout(min(remaining, 100ms)); read(&mut chunk[..r_max])"]
    S3 -- "EINTR" --> S1
    S3 -- "WouldBlock / TimedOut" --> S1
    S3 -- "Ok(0) EOF" --> E_EOF["Fail: InvalidRequest (premature EOF)"]
    S3 -- "Ok(n > 0)" --> S4["prev = buf.len(); buf.extend(&chunk[..n]); scan_start = prev.saturating_sub(3)"]
    S4 --> S5{"Find b'\\r\\n\\r\\n' in buf[scan_start..]?"}
    S5 -- "Found at rel" --> S6["end = scan_start + rel + 4; verify end <= 4608; overflow = buf[end..]; zeroize header bytes after parse"]
    S5 -- "Not found & buf.len() >= 4608" --> E_LIM["Fail: ResourceLimit (413)"]
    S5 -- "Not found & buf.len() < 4608" --> S1
```

1. **Exact Read Slice & Cross-Boundary Completeness**:
   - Stack read buffer `chunk = [0u8; 1_024]`, header cap `HEADER_BUFFER_BYTES = 4_608`.
   - On each iteration, read into `&mut chunk[..chunk.len().min(HEADER_BUFFER_BYTES - buf.len())]` (or allow reading up to `HEADER_BUFFER_BYTES` total bytes; because headers must fit within `4_608` bytes including `\r\n\r\n`, once `buf.len() == HEADER_BUFFER_BYTES` with no terminator, reject immediately with `ResourceLimit` `413`).
   - Let `prev = buf.len()` before appending `n` bytes. Set `scan_start = prev.saturating_sub(3)` and search `buf[scan_start..]` for the first 4-byte window `b"\r\n\r\n"`.
   - **Correctness Proof**: If `\r\n\r\n` begins at offset $p$ and was not yet complete inside `buf[..prev]`, then $p + 4 > \text{prev} \iff p \ge \text{prev} - 3 = \texttt{scan\_start}$. All four split cases (`1+3`, `2+2`, `3+1`, `4+0`) are therefore detected on the exact chunk that completes the terminator.
   - **Linear Complexity Proof**: Each byte in `buf` participates in at most 4 window comparisons across all iterations, strictly bounding scan work to $\le 4 \cdot 4{,}608 = 18{,}432$ byte operations ($O(N)$) and typical syscalls to $1\text{–}5$.
2. **Overflow Body-Prefix Chaining & Immediate Secret Scrubbing**:
   - Because chunked reads can pull trailing body bytes past `\r\n\r\n` in the same TCP packet, the parser splits `buf` at `end = scan_start + rel + 4`:
     - Copies `body_prefix: Vec<u8> = buf[end..].to_vec()` (containing zero secrets since `Authorization` resides strictly inside `buf[..end]`).
     - Extracts `request.authorization: Option<SecretBytes>` from `buf[..end]` and **immediately scrubs `buf` via `SecretBytes` drop** before dispatching to body reading.
     - Feeds `Cursor::new(body_prefix).chain(stream)` into the bounded `JSON_BODY_DEADLINE` (`30s`) or `BLOB_STREAM_DEADLINE` (`100s`) body reader.
3. **Cumulative Monotonic Deadlines, `250ms` `503` Saturation & `EINTR` Resilience**:
   - **`read_exact_deadline` / `write_all_deadline`**: Captures `deadline = Instant::now() + budget` once, loops with `set_{read,write}_timeout(Some(remaining.min(STOP_POLL)))`, retries `ErrorKind::Interrupted` (`EINTR`) immediately without resetting `deadline`, re-checks `stop_flag` on `WouldBlock`/`TimedOut`, and fails closed once `Instant::now() >= deadline`.
   - **Bounded `250ms` `503` Rejection (`http.rs:972`)**: When `ConnectionAdmission::try_acquire()` returns `None` (`in_flight == 64`), the accept loop sets `stream.set_write_timeout(Some(250ms))` + `set_nodelay(true)` and writes the pre-formatted `HTTP/1.1 503 Service Unavailable\r\nConnection: close\r\n...` JSON body (`code = "authority_busy"`) under a monotonic `250ms` deadline, dropping the stream immediately on stall so a malicious peer cannot freeze `accept()`.
   - **Accept-Loop Resilience (`http.rs:975–983`)**: Explicitly sets `stream.set_nonblocking(false)` on every accepted connection; retries `ErrorKind::Interrupted` (`EINTR`) and `ErrorKind::ConnectionAborted` immediately without exiting; sleeps `ACCEPT_POLL = 10ms` on `ErrorKind::WouldBlock`.

### 2.4 Strict Loopback `http://` URI Parser (`config.rs`, Dropping `reqwest`) & Bounded FS Reads (Defects #6 & #7)

1. **Zero-`reqwest` Strict Loopback `http://` Parser (`config.rs::parse_loopback_http_endpoint`)**:
   Replaces `reqwest::Url::parse` (`research.rs:1099`, `worker.rs:131`) with a zero-dependency deterministic parser enforcing the closed grammar `http://<loopback-host>[:<port>][/]`:
   - **Scheme**: Must start with exact ASCII lowercase prefix `"http://"` (rejects `https://`, `file://`, uppercase/malformed schemes).
   - **Forbidden Characters**: Reject any `'?'` (query), `'#'` (fragment), `'@'` (userinfo), whitespace, or ASCII control byte (`< 0x20` or `0x7f`).
   - **Path**: Split remainder at first `'/'`; if present, trailing path MUST equal `"/"` (rejects `/v1`, `//`, etc.).
   - **Authority (`host` + optional `port`)**:
     - If authority begins with `'['`: require closing `']'`, inner IPv6 literal MUST equal `"::1"` (`Ipv6Addr::LOCALHOST`); optional suffix after `']'` is empty (default port `80`) or `:<port>` where `<port>` is strictly ASCII digits parsing to non-zero `u16` (`1..=65535`).
     - Otherwise: split on at most one `':'`; `host` MUST equal `"127.0.0.1"` or `"localhost"`; optional `<port>` must be strictly ASCII digits parsing to non-zero `u16` (`1..=65535`, default `80`).
   - **Deterministic Loopback Resolution & `Host` Header Normalization**:
     - `"127.0.0.1"` $\to$ `SocketAddr::V4(127.0.0.1:port)`, `Host = "127.0.0.1:<port>"`.
     - `"[::1]"` $\to$ `SocketAddr::V6([::1]:port)`, `Host = "[::1]:<port>"` (fixing baseline `research.rs:1106`, where `reqwest::Url::host_str()` returned `"[::1]"` and conflicted with the unbracketed `"::1"` check!).
     - `"localhost"` $\to$ resolve via `("localhost", port).to_socket_addrs()`, filter strictly to `addr.ip().is_loopback()`, and order deterministically (IPv4 `127.0.0.1` preferred before IPv6 `::1`, or falling back across loopback candidates while setting `Host` to the bound `SocketAddr.to_string()`).

2. **Bounded `O_NOFOLLOW` Config & `.take(expected + 1)` Blob Readers (Defect #6)**:
   - **TOML Config Loaders (`load_distributed_research_config`, `load_research_worker_config`)**: Replace raw `std::fs::read_to_string` (`research.rs:1051, 1086`) with L1 `O_NOFOLLOW` regular-file bounded reading (`MAX_CONFIG_TOML_BYTES = 1_048_576`, rejecting symlinks, non-regular files, and oversized configs before TOML deserialization).
   - **Verified Blob Reads (`read_cached_blob` & manifest/result readers at `research.rs:1351, 1794, 3906, 5199`; `worker.rs:666`)**: Replace unbounded `file.read_to_end(&mut bytes)` with bounded `file.take(expected_len.saturating_add(1)).read_to_end(&mut bytes)` followed by strict `bytes.len() == expected_len` verification — rejecting both truncated and unexpectedly grown files fail-closed with `Integrity` (`409`).

---

## 3. Lease, Fencing Epoch, Monotonic Expiration, `FinalHoldout` Isolation, Worker Drain & Re-Registration State Machine (`authority`, `coordinator/sessions`, `worker`)

### 3.1 Fixed Protocol Constants & Single-Authority `coordinator_generation` Reopen Recovery

| Constant (`research.rs:46–55`) | Value | Invariant |
|---|---|---|
| `FORMAT_VERSION` | `1` | Wire and journal schema version (`journal_schema = "distributed-research-v1"`) |
| `LEASE_TTL_MICROS` | `300_000_000` (`300s`) | Fixed monotonic lease TTL (`ResearchTaskLease::fixed_timing().0`) |
| `RENEW_AFTER_MICROS` | `100_000_000` (`100s`) | Fixed renewal interval (`ResearchTaskLease::fixed_timing().1` = $\frac{1}{3}$ TTL) |
| `MAX_AUTHORITY_WORKERS` | `1_024` | Hard cap on registered workers, `credential_roster`, and `allowed_binaries` |
| `MAX_LEASE_BATCH` | `4_096` | Hard cap on `lease_research_tasks(maximum)` and `max_concurrent_tasks` |
| `MAX_COLLECTION_ITEMS` | `1_000_000` | Upper bound on `max_manifest_members`, `max_wave_tasks`, `max_task_inputs`, `max_directed_candidates` |
| `MAX_JSON_DEPTH` | `128` | Maximum nested JSON depth in `DistributedTaskLimits` and HTTP body decoding |
| `MAX_MANIFEST_BYTES` | `536_870_912` (`512 MiB`) | Upper bound on `limits.max_manifest_bytes` |
| `MAX_OWNER_BYTES` | `68_719_476_736` (`64 GiB`) | Upper bound on task, checkpoint, result, transfer blob, and allocation caps |
| `MAX_SNAPSHOT_BYTES` | `70_368_744_177_664` (`64 TiB`) | Upper bound on `limits.max_snapshot_bytes` |

#### Single-Authority Opening & `coordinator_generation` Reopen Recovery (`research.rs:1651–1852`)
1. **Triple-Root Authority Binding (`FactorWarehouseCoordinatorAuthority::open`)**:
   - Opens `ResearchLocalPersistenceStore` (`journal_root`, `journal_schema = "distributed-research-v1"`), opens `ResearchTransferStore` (`transfer_root`, mode `0o700` on Unix), computes `worker_policy` (`"alfars.research-worker-compatibility-policy\0"`) and `credential_set_fingerprint` (`"alfars.research-worker-credential-set\0"`), and constructs `ResearchCoordinatorAuthorityBinding`.
   - Acquires exclusive `WarehouseAuthorityLease` on `FactorWarehouseStore` and validates/writes checkpoint key `"distributed-research.authority-binding.v1"`: fails closed with `AuthorityBindingMismatch` if the stored journal binding differs or exists without the warehouse marker.
2. **Monotonic Generation Increment & Crash-Recovery Sweep**:
   - Loads checkpoint `"distributed-research.journal.v1"` (or `DistributedResearchJournal::empty()` with `coordinator_generation = 0`, `next_wave_sequence = 1`, `next_session_ordinal = 1` on `NotFound`), rejecting `format_version != 1` (`UnsupportedVersion`).
   - Increments `journal.coordinator_generation = journal.coordinator_generation.checked_add(1)` (`1` on first open, `2` on first reopen, strictly increasing across restarts).
   - **Sweeps every prior-generation live lease**: Every task in `{Leased, Checkpointed}` increments `released_by_worker[worker_id]`, resets `status.state = Ready`, and clears `status.worker_session_id = None` — **strictly preserving `status.fencing_epoch`** (so future leases advance to `fencing_epoch + 1`, fencing off all zombies from prior generations) and **preserving `status.checkpoint`**.
   - **Marks every non-`Offline` prior session `Offline`**: Sets `session.state = Offline` and records a durable `ResearchWorkerDrainReceipt { state: Offline, active_task_count: 0, released_task_count, at: opened_at }`.
   - Atomically persists the recovered journal, reloads and validates every committed `MiningDataSnapshotManifest` blob via bounded `.take(byte_len + 1)`, and initializes fresh in-memory monotonic tracking (`monotonic_origin = Instant::now()`, `last_monotonic_tick = 0`, `monotonic_deadlines = ∅`, `session_capacities = ∅`).

### 3.2 Monotonic Clock, Half-Open Expiration, Monotonic `fencing_epoch` & Worker Renewal

1. **Monotonic Clock Guard (`monotonic_now`, `research.rs:1870–1886`)**:
   - Measures `observed = u64::try_from(monotonic_origin.elapsed().as_micros())`.
   - Fails closed with `Integrity` on `u64` overflow or backward jump (`observed < last_monotonic_tick`), then advances `last_monotonic_tick = observed`.
2. **Half-Open Lease Expiration (`[granted_at, deadline)`)**:
   - Upon lease grant at monotonic tick `now`, sets `deadline = now.checked_add(LEASE_TTL_MICROS)` (`+300s`).
   - A lease is **live** iff `now < deadline`, and **expired** iff `now >= deadline`.
   - Every `lease_research_tasks` call first executes `expired_tasks(now)` (`research.rs:1888–1893, 4538–4579`): every task with `now >= deadline` in `{Leased, Checkpointed}` transitions to `Ready`, clears `worker_session_id = None` (preserving `fencing_epoch`), removes its deadline entry, and emits `LeaseExpired` (`error = Some(LeaseExpired)`).
3. **Strictly Monotonic `fencing_epoch` (`research.rs:4757–4816`)**:
   - Each newly created task initializes at `fencing_epoch = 0` (`Ready`).
   - Each lease grant increments `status.fencing_epoch = status.fencing_epoch.checked_add(1)`:
     - `fencing_epoch == 1` emits **`LeaseGranted`**.
     - `fencing_epoch > 1` (post-expiration, post-re-registration, or post-restart reassignment) emits **`LeaseReassigned`**.
   - Reassigning a task never decreases or reuses an epoch; any delayed checkpoint, blob upload, renewal, or commit carrying an older `(coordinator_generation, worker_session_id, fencing_epoch)` is rejected deterministically.
4. **Renewal Semantics & Hardened Worker Scheduler (Defects #3 & #7)**:
   - On coordinator `renew_research_task` (`research.rs:4825–4876`):
     - `ResearchWorkerState::Active`: extends `monotonic_deadlines[task_id] = now.checked_add(LEASE_TTL_MICROS)`, emits `LeaseRenewed`, returns `directive = Continue`.
     - `ResearchWorkerState::Draining`: **does NOT extend `monotonic_deadlines`**, emits `LeaseRenewed`, returns `directive = Drain`.
     - `ResearchWorkerState::Offline`: fails closed with `StaleSession` (`409`).
   - On worker `worker.rs` (replacing hardcoded `95s` sleep, missing retry, hardcoded `X86_64`, `current_exe()`, and detached task threads):
     - Computes renewal cadence dynamically from the granted lease: `renew_interval = lease.renew_after.min(lease.lease_ttl / 2)` (`100s` under fixed timing, leaving `200s` of safety margin before the `300s` TTL).
     - Retries transient `CoordinatorUnavailable` / `AuthorityBusy` renewal failures with bounded exponential backoff (`250ms -> 500ms -> 1s -> ...`, capped at `5s`) while remaining margin before `lease_ttl` is positive; stops retrying immediately on terminal fencing errors (`StaleGeneration`, `StaleSession`, `StaleFence`, `LeaseExpired`).
     - Detects runtime architecture via `std::env::consts::ARCH` (`"x86_64" -> X86_64`, rejecting unsupported architectures fail-closed with `UnsupportedCapability`) and hashes `/proc/self/exe` directly on Linux (avoiding `current_exe()` path-rename races).
     - Joins **every** spawned `ActiveTask` thread cleanly before returning on drain completion or fatal error (zero detached threads).

### 3.3 Strict 7-Level Fencing Error Precedence (`validate_live_lease` & Companion Validators)

When multiple fencing defects are present simultaneously on a lease, `validate_live_lease` (`research.rs:1895–1984`) evaluates predicates in a **strict total order** so error classification is deterministic across Rust and the independent oracle:

| Precedence Level | Error Code (`DistributedResearchErrorCode`) | Exact Failure Condition (`research.rs:1907–1982`) |
|---|---|---|
| **1** | **`Integrity`** | `lease.format_version != 1` **OR** `(lease.lease_ttl, lease.renew_after) != (300_000_000 μs, 100_000_000 μs)` **OR** `journal.task_envelopes.get(&task_id) != Some(&lease.envelope)` |
| **2** | **`StaleGeneration`** | `lease.coordinator_generation != journal.coordinator_generation` |
| **3** | **`StaleSession`** *(Session Registry)* | `lease.worker_session_id` does not match any active entry in `journal.sessions.values()` |
| **4** | **`NotFound`** | `journal.tasks.get(&task_id)` is `None` |
| **5** | **`StaleSession`** *(Task Owner)* | `status.worker_session_id.as_ref() != Some(&lease.worker_session_id)` *(evaluated strictly before `StaleFence`)* |
| **6** | **`StaleFence`** | `status.fencing_epoch != lease.fencing_epoch` |
| **7** | **`Conflict`** | `status.state` is not in `{ResearchTaskState::Leased, ResearchTaskState::Checkpointed}` |
| **8** | **`LeaseExpired`** | `monotonic_deadlines.get(&task_id)` is `None` **OR** `monotonic_now()? >= deadline` *(note: backward/overflow `monotonic_now` itself fails closed with `Integrity`)* |

#### Precedence Comparison Across Companion Endpoints

| Validator / Endpoint | Exact Ordered Error Precedence |
|---|---|
| `validate_live_lease` (`renew`, `checkpoint`, first `commit`) | `Integrity` $\to$ `StaleGeneration` $\to$ `StaleSession` (registry) $\to$ `NotFound` $\to$ `StaleSession` (task owner) $\to$ `StaleFence` $\to$ `Conflict` $\to$ `LeaseExpired` |
| `validate_blob_authorization` (`GET`/`PUT` blobs, `research.rs:2092–2151`) | `StaleGeneration` (`format_version != 1 \|\| gen != current`) $\to$ `NotFound` (missing envelope or status) $\to$ `StaleFence` (`fingerprint` / `worker_session_id` / `fencing_epoch` mismatch, or `state ∉ {Leased, Checkpointed}`) $\to$ `LeaseExpired` (`deadline` missing or `now >= deadline`) |
| `commit_research_task` (`ResultCommitted` fast path, `research.rs:5010–5163`) | `StaleGeneration` $\to$ `NotFound` (envelope) $\to$ `Integrity` (version/timing/envelope) $\to$ `NotFound` (status) $\to$ if `ResultCommitted`: `Integrity` (missing receipt) $\to$ `StaleSession` $\to$ `StaleFence` $\to$ exact replay (`Ok`) vs. `NondeterministicResult`; otherwise delegates to `validate_live_lease` |
| `research_task_status` (`research.rs:5380–5422`) | `StaleGeneration` (`format_version != 1 \|\| gen != current \|\| envelope != committed`) $\to$ `NotFound` (status) $\to$ `StaleSession` $\to$ `StaleFence` |

### 3.4 `permitted_date_images` & Physical `FinalHoldout` Wire Isolation

Out-of-sample holdout leakage across worker nodes is prevented structurally at snapshot creation, task envelope sealing, blob download authorization, and worker cache mounting:

1. **Snapshot Partitioning (`create_mining_snapshot`, `research.rs:2712–2784`)**: For a profile with $F$ folds, the coordinator materializes exactly $2F + 1$ `MiningDateImage` descriptors inside `MiningDataSnapshotManifest`:
   - For each fold $k \in \{0, \dots, F-1\}$: `(Train, fold_ordinal = Some(k), fold[k].train)` and `(Validation, fold_ordinal = Some(k), fold[k].validation)`.
   - Exactly one holdout image: `(FinalHoldout, fold_ordinal = None, profile.final_holdout)`.
2. **Fold-Scoped Envelope Sealing (`start_mining_discovery`, `research.rs:3409–3427`)**: Task $k$ filters `manifest.date_images` strictly by `image.fold_ordinal == Some(k)` and asserts `permitted_date_images.len() == 2` containing exactly one `Train` and one `Validation` image. Because `FinalHoldout` carries `fold_ordinal == None`, it can **never** enter any discovery task's `permitted_date_images` (which is cryptographically sealed inside `envelope.fingerprint`).
3. **Wire-Level Blob Authorization Gate (`open_research_task_blob`, `research.rs:2166–2216`)**: On `GET /v1/tasks/{task}/blobs/{sha256}`, the coordinator permits **only**:
   - `envelope.data_manifest.sha256`,
   - `envelope.payload.sha256`, or
   - a `manifest.members` entry whose `manifest.date_images[member.date_image_ordinal]` is an element of `envelope.permitted_date_images`.
   Any request for a `FinalHoldout` member digest, another fold's member digest, or an unknown digest fails closed with **`ScopeMismatch`** (`400`) — `FinalHoldout` market data bytes never leave the coordinator over TCP.
4. **Worker-Side Double Check (`execute_cached_research_task`, `research.rs:1449–1454`; `worker.rs:671–714`)**: `MiningTaskDataView::from_verified_cache` asserts `permitted_date_image_count() == 2` before extracting `Train` and `Validation` portable phases.

### 3.5 Worker Compatibility Admission, Re-Registration Supersession & `Active -> Draining -> Offline` State Machine

```mermaid
stateDiagram-v2
    [*] --> Active : "register_research_worker (policy admits + roster auth, ordinal++)"
    Active --> Active : "lease_research_tasks (Continue) / renew (Continue, extends +300s)"
    Active --> Draining : "drain_research_worker with active_task_count > 0 (WorkerDraining)"
    Active --> Offline : "drain_research_worker with active_task_count == 0 (WorkerOffline)"
    Draining --> Draining : "lease_research_tasks (Drain, 0 leases, active > 0) / renew (Drain, no TTL extend)"
    Draining --> Offline : "lease_research_tasks once active_task_count == 0 (WorkerOffline + drain_receipt)"
    Active --> Offline : "coordinator reopen OR same worker_id re-registration (releases tasks -> Ready)"
    Draining --> Offline : "coordinator reopen OR same worker_id re-registration (releases tasks -> Ready)"
    Offline --> Active : "register_research_worker (new ordinal -> new session_id, WorkerRegistered)"
    Offline --> Offline : "drain_research_worker / lease_research_tasks (idempotent Drain + receipt)"
```

1. **Compatibility Admission (`ResearchWorkerCompatibilityPolicy::admits`, `research.rs:927–947`)**: Rejects registration (`UnsupportedCapability`) unless `format_version == 1`, `(code_git_hash, cargo_lock_sha256, rustc_semver, feature_fingerprint)` match exactly, `platform == (Linux|Windows, X86_64, 64, Cpu)`, `capabilities == [CpuMineDataCacheV1]`, and the tuple `(operating_system, architecture, pointer_width, compute, binary_sha256)` is found via `binary_search` in the strictly ascending `allowed_binaries` slice.
2. **Re-Registration Supersession (`register_research_worker`, `research.rs:4413–4518`)**:
   - Derives stable `worker_id = hash_canonical("alfars.research-worker\0", (node_name, credential_sha256))`.
   - Enforces total worker cap `sessions.len() < MAX_AUTHORITY_WORKERS` (`1_024`, else `ResourceLimit`) for brand-new workers.
   - If `worker_id` already has a `previous` session: transitions every `{Leased, Checkpointed}` task owned by `previous.session_id` back to `Ready` (`worker_session_id = None`, `fencing_epoch` preserved), removes their deadlines and `session_capacities[previous.session_id]`, stores an `Offline` `ResearchWorkerDrainReceipt` with `released_task_count`, increments `session_ordinals[worker_id] += 1`, derives a brand-new `session_id = hash_canonical("alfars.research-worker-session\0", (worker_id, coordinator_generation, ordinal))`, and emits `WorkerOffline` (with `owner_ids = released_tasks`) followed by `WorkerRegistered` (with `owner_ids = [binary_sha256]`).
3. **Graceful Drain & Coordinator Stop Barrier (`drain_research_worker`, `lease_research_tasks`, `stop_research_coordinator`)**:
   - `drain_research_worker(worker_id)` transitions directly to `Offline` if `active_task_count == 0` (emitting `WorkerOffline`), or to `Draining` if `active_task_count > 0` (emitting `WorkerDraining`).
   - While `Draining`, the worker finishes in-flight tasks, receives `directive = Drain` on renew/lease polls, and transitions atomically to `Offline` (receiving `drain_receipt: Some(receipt)` and emitting `WorkerOffline`) on the first `lease_research_tasks` poll where `active_count == 0` (prompting the worker process to exit cleanly with `Ok(())`).
   - `stop_research_coordinator` (`research.rs:2487–2508`) fails closed with `Conflict` unless **all** waves are in `{Published, Aborted}` **and** **all** worker sessions are `Offline`.

---

## 4. Mining Wave Lifecycle, Checkpoint Monotonicity, Idempotent Replay vs. Nondeterminism Detection & Atomic Journal+Audit Ordering (`coordinator/wave`, `coordinator/sessions`, `authority`, `task_exec`)

### 4.1 Mining Wave Lifecycle State Machine

```mermaid
stateDiagram-v2
    [*] --> Draft : "create_mining_wave (spec validated, sequence++, WaveTransition)"
    Draft --> Discovering : "start_mining_discovery (N fold tasks Ready, payload blobs admitted, WaveTransition)"
    Discovering --> DiscoveryClosed : "close_mining_discovery (all N ResultCommitted, directed candidates built, WaveTransition)"
    Discovering --> Aborted : "commit_research_task (InvalidResult or NondeterministicResult)"
    DiscoveryClosed --> Admitting : "admit_mining_wave (AdmissionState::Prepared -> Submitted)"
    Admitting --> Published : "admit_mining_wave (execute_enqueued -> AdmissionState::Committed, AdmissionCommitted)"
    Published --> [*]
    Aborted --> [*]
```

| Transition | Entrypoint & Source | Preconditions & Idempotency | Persisted Journal & Audit Effects |
|---|---|---|---|
| `∅ -> Draft` | `create_mining_wave` (`research.rs:2891–2966`) | Valid `MiningWaveSpec` (`discovery_requests.len() == profile.folds.len()`, `request.test.is_none()`, fold dates match, uniform params); profile matches bound authority (`ScopeMismatch`); snapshot exists (`NotFound`). **Idempotent** if a wave with `wave.spec_id == spec.spec_id` already exists. | Allocates `sequence = next_wave_sequence++`; derives `MiningWaveId`; stores `spec` and `Draft` wave; emits `WaveTransition` (`owner_ids = [spec_id]`). |
| `Draft -> Discovering` | `start_mining_discovery` (`research.rs:3244–3547`) | Requires `Draft` (`Conflict` otherwise; **idempotent** if already `Discovering`). Derives deterministic GP seeds, verifies `permitted_date_images` (`Train`, `Validation`) and portable phase extraction, admits all `MineDiscoveryPayload` blobs to CAS. | Inserts `N` `ResearchTaskEnvelope`s and `Ready` `ResearchTaskStatus` records (`fencing_epoch = 0`); updates `wave.state = Discovering`; emits `WaveTransition` (`owner_ids = [spec_id]`). |
| `Discovering -> DiscoveryClosed` | `close_mining_discovery` (`research.rs:3777–4005`) | Requires `Discovering` (`Conflict` otherwise; **idempotent** if already `DiscoveryClosed`). Enforces `discovery_completed_task_count == N`, contiguous ordinals `0..N`, all tasks `ResultCommitted`, re-decodes and re-validates every committed `MineRunRecord` blob, resolves recommended expressions (`InvalidResult` if empty; bounded by `max_directed_candidates`). | Stores `directed_candidates[wave_id]`; sets `wave.state = DiscoveryClosed` and `directed_candidate_count`; emits `WaveTransition` (`owner_ids = [spec_id]`). |
| `DiscoveryClosed -> Admitting -> Published` | `admit_mining_wave` (`research.rs:4007–4356`) | **Idempotent** when `Published` (verifies `AdmissionState::Committed`, `warehouse_batch_id`, and exact re-hash of `FactorBatchReport` via `"alfars.mining-wave-factor-report\0"`). Requires `{DiscoveryClosed, Admitting}`, non-empty `directed_candidates`, unchanged profile/scope/snapshot/cutoff/epoch_generation (`ScopeMismatch`), and verified on-disk snapshot members (`Integrity`). | Crash-resumable 3-step `MiningWaveAdmissionState`: `Prepared` (`sequence = wave.sequence + 1`, `wave.state = Admitting`) $\to$ `Submitted` (after `enqueue_idempotent` on exclusive resource `factor-warehouse:{ns}`) $\to$ `Committed` (`wave.state = Published`, `warehouse_batch_id`, `report_fingerprint`); emits `AdmissionCommitted` (`owner_ids = [warehouse_batch_id, report_fingerprint]`). |
| `Discovering -> Aborted` | `commit_research_task` (`research.rs:5124–5162, 5230–5273`) | Triggered fail-closed by `InvalidResult` (first commit fails shape/decode/semantic validation) or `NondeterministicResult` (post-commit replay submits differing result metadata/bytes). | Sets `task.state ∈ {InvalidResult, Nondeterministic}`, `task.terminal_error`, `wave.state = Aborted`, `wave.terminal_error`; removes deadline; emits `ResultInvalid` or `ResultNondeterministic`. |

### 4.2 Checkpoint Monotonicity & Exact-Payload Idempotency (`checkpoint_research_task`)

On `POST /v1/tasks/checkpoint` (`research.rs:4878–5000`):

1. **Lease & Structural Gate**: Executes `validate_live_lease(lease)` (all 7 levels). Rejects (`InvalidRequest`) if `checkpoint.format_version != 1`, `task_id` or `task_fingerprint` differs from `lease.envelope`, `media_type != MineDiscoveryCheckpoint`, or `byte_len > min(max_checkpoint_bytes, max_transfer_blob_bytes)`.
2. **Semantic Payload Verification**: Reads the already-uploaded checkpoint blob via bounded `.take(byte_len + 1)`, decodes canonical `DistributedMineCheckpoint`, and enforces equality against `DistributedMineCheckpoint::started(&committed_mine_payload)` and `decoded_checkpoint.sequence == checkpoint.sequence` (else `InvalidRequest`).
3. **Idempotency vs. Strict Monotonicity (`research.rs:4931–4948`)**:
   Given prior `status.checkpoint = Some(existing)`:
   - **Exact Idempotent Replay**: If
     $$\texttt{existing.sequence} == \texttt{checkpoint.sequence} \;\land\; \texttt{existing.payload\_sha256} == \texttt{checkpoint.payload.sha256} \;\land\; \texttt{journal.task\_checkpoints[task\_id]} == \texttt{checkpoint}$$
     return `Ok(existing)` immediately with **zero journal writes and zero duplicate audit events**.
   - **Non-Increasing / Conflicting Sequence**: If `checkpoint.sequence <= existing.sequence` (same sequence with differing payload/metadata, or lower sequence number), fail closed with **`Conflict`** (`"checkpoint sequence is not strictly increasing"`).
   - **Strictly Increasing Advance (`existing.is_none() || checkpoint.sequence > existing.sequence`)**: Derive `checkpoint_id` (`"alfars.research-task-checkpoint\0"`), set `status.state = Checkpointed` and `status.checkpoint = Some(receipt)`, store `journal.task_checkpoints[task_id] = checkpoint`, commit journal + `CheckpointCommitted` (`owner_ids = [payload.sha256]`) atomically, and return `Ok(receipt)`.

### 4.3 Result Commit: First Commit vs. Idempotent `ResultReplay` vs. `NondeterministicResult` / `InvalidResult` Wave Abort

```mermaid
flowchart TD
    C0["POST /v1/tasks/commit (lease, result)"] --> C1["Check StaleGeneration -> NotFound(env) -> Integrity(version/timing/env) -> NotFound(status)"]
    C1 --> C2{"committed_status.state == ResultCommitted?"}
    C2 -- "Yes (Post-Commit Path)" --> C3["Verify receipt exists (Integrity), session match (StaleSession), fence match (StaleFence)"]
    C3 --> C4{"journal.task_results[task_id] == Some(result)?"}
    C4 -- "Yes (Exact Match)" --> C5["Re-read blob + decode MineRunRecord + validate_distributed_mine_result + SHA-256 check"]
    C5 -- "Valid" --> C6["Emit ResultReplay (repeatable); return Ok(existing_receipt)"]
    C5 -- "Tampered / Drift" --> C7["Fail: Integrity (409)"]
    C4 -- "No (Differing Result)" --> C8["Task -> Nondeterministic; Wave -> Aborted; persist + emit ResultNondeterministic; return Err(NondeterministicResult)"]
    C2 -- "No (Live Commit Path)" --> C9["validate_live_lease (full 7-level check)"]
    C9 --> C10["Validate shape, bounded read, canonical decode, validate_distributed_mine_result, fingerprint & MineRun owner"]
    C10 -- "Invalid" --> C11["Task -> InvalidResult; Wave -> Aborted; drop deadline; persist + emit ResultInvalid; return Err(InvalidResult)"]
    C10 -- "Valid" --> C12["Derive receipt_id; Task -> ResultCommitted; wave.completed++; drop deadline; persist + emit ResultCommitted; return Ok(receipt)"]
```

- **Why Post-Commit Replay Precedes `validate_live_lease`**: Once a task reaches `ResultCommitted`, its entry in `monotonic_deadlines` is removed (`research.rs:5353–5355`). Checking the `ResultCommitted` branch *before* `validate_live_lease` ensures a worker retrying a lost HTTP response for the exact owning `(coordinator_generation, worker_session_id, fencing_epoch)` succeeds idempotently (`ResultReplay`) even after the deadline entry was cleared, while a stale session (`StaleSession`), stale fence (`StaleFence`), or differing result (`NondeterministicResult` aborting the entire wave!) fails closed deterministically.

### 4.4 Copy-on-Write Atomic Journal & Audit Commit Ordering Discipline (Defect #8 Fix)

#### Baseline Defect (`research.rs:2874–2885, 2948–2953, 3533–3545, 4339–4354, 4979–4998, 5341–5376`)
1. `create_mining_snapshot` and `create_mining_wave` mutated `self.journal` in-place *before* calling `self.persist()`, leaving in-memory coordinator state diverged from disk if persistence failed.
2. All other transitions persisted `next` and replaced `self.journal = next` *before* calling `append_research_audit(lab, ...)`; if audit encoding or `AuditEngine::append` failed, the durable journal advanced without its corresponding coordination audit event.

#### Hardened `authority::commit_journal_with_audit` Protocol
Every state-mutating coordinator transition executes through a single four-step commit barrier:

1. **Isolated Copy-on-Write Staging**: Construct `next: DistributedResearchJournal` as a clone of `self.journal` and stage all in-memory side-table deltas (`next_deadlines`, `next_capacities`) separately — never mutating `self.journal` or in-memory maps prior to durable commit.
2. **Pre-Validation & Pre-Encoding of Audit Payloads (Zero Side Effects)**: Build every `ResearchCoordinationAudit` record for the transition (sorting and deduplicating `owner_ids`), canonically encode each via `canonical_json_to_vec_bounded(&payload, MAX_RESEARCH_AUDIT_BYTES)`, and validate UTF-8 **before** writing a single byte to disk. Any encoding or size failure aborts cleanly with zero disk or memory changes.
3. **Atomic Persistence + Compensating Rollback Guard**:
   - Persist `next` atomically via L1 `CheckpointStore::save` (`write_bytes_atomic` with `sync_all` + parent directory `fsync`).
   - Append the pre-encoded structured event(s) to `lab.audit_engine_mut()`.
   - If `AuditEngine::append` fails after journal persistence, immediately attempt compensating rollback by re-persisting the untouched `&self.journal` via `persist_journal(&self.journal)` and leave `self.journal`, `monotonic_deadlines`, and `session_capacities` completely unmodified (if rollback itself fails, return `Integrity` surfacing the indeterminate recovery state rather than silently advancing memory!).
4. **Commit Barrier**: Only after both durable journal persistence and audit append succeed does the coordinator swap `self.journal = next` and apply staged `monotonic_deadlines` / `session_capacities` updates. For memory-only `renew_research_task`, `monotonic_deadlines` is updated strictly after `append_research_audit` succeeds.

---

## 5. Coordination Audit Replay Verifier & Independent Stdlib-Only Reference Oracle (`coordination_audit`, `distributed_coordination_oracle.py`, `test_distributed_core.py`)

### 5.1 Deterministic Fail-Closed `replay_research_coordination` Verification Rules

`crates/alfars-distributed/src/coordination_audit.rs` is a pure Depth-0 leaf (`0` crate-internal imports; imports `ResearchCoordinatorAuthorityId` directly from L0b `alfars_contracts::domain_ids::distributed`). Given `&[SignedAuditEvent]`, `replay_research_coordination` enforces ten fail-closed invariants (returning `Err(AuditError::ValidationFailed)` on any violation):

1. **Exact Chain Linkage Across All Events**: For every event $e_i$ (including interleaved non-coordination events), `e_i.prev == prior_event` (`None` at $i = 0$, `Some(e_{i-1}.event_id)` for $i \ge 1$).
2. **Global `event_id` Uniqueness**: `event_ids.insert(e_i.event_id)` must return `true` (rejects replayed or duplicated audit events).
3. **Bijective `(kind, schema)` Binding**:
   - `(AuditEventKind::ResearchCoordination, AuditPayload::Structured { schema, payload_json })` with `schema == "alfars.distributed.research_coordination.v1"` (`RESEARCH_COORDINATION_AUDIT_SCHEMA`) $\to$ validated and appended.
   - `AuditEventKind::ResearchCoordination` with any other payload variant or schema $\to$ **fail closed** (`ValidationFailed`).
   - Any non-`ResearchCoordination` kind carrying `schema == RESEARCH_COORDINATION_AUDIT_SCHEMA` $\to$ **fail closed** (`ValidationFailed`).
   - All other non-coordination events $\to$ skipped cleanly after chain-linkage verification.
4. **Bounded Deserialization**: `deserialize_json_bounded` with `JsonLimits::new(MAX_RESEARCH_AUDIT_BYTES = 1_048_576, JsonLimits::DEFAULT_MAX_DEPTH = 64)` and `#[serde(deny_unknown_fields)]`.
5. **Byte-for-Byte Canonical JSON Identity**: Re-encoding the deserialized `ResearchCoordinationAudit` via `canonical_json_to_vec_bounded(&payload, 1_048_576)` (compact UTF-8 JSON, struct field declaration order, PascalCase `kind`, snake_case `error`) MUST match `payload_json.as_bytes()` identically (rejecting whitespace injection, key reordering, duplicate keys, or unknown fields).
6. **Format Version**: `payload.format_version == 1`.
7. **Strictly Ascending Unique `owner_ids`**: `payload.owner_ids.windows(2).all(|p| p[0] < p[1])` (UTF-8 lexicographic strict ordering, zero duplicates).
8. **Single-Authority Invariance**: Every coordination event in the stream must share the exact same `payload.authority_id`.
9. **Non-Decreasing `coordinator_generation`**: `payload.coordinator_generation >= prev_generation` (initialized to `0`).
10. **Exact Per-Variant Field Shape & 10-Variant Transition Uniqueness**: Every event must satisfy its variant's exact `Some`/`None` field predicate and, for the 10 unique transition kinds, must not duplicate the 7-tuple uniqueness key:
    $$K_{\text{tx}} = \big(\texttt{kind},\; \texttt{coordinator\_generation},\; \texttt{wave\_id},\; \texttt{worker\_id},\; \texttt{session\_id},\; \texttt{task\_id},\; \texttt{fencing\_epoch}\big)$$

### 5.2 Complete 16-Variant `ResearchCoordinationAuditKind` Shape & Uniqueness Matrix

| # | Variant (`ResearchCoordinationAuditKind`, PascalCase JSON) | Exact Required / Forbidden Fields (`coordination_audit.rs:110–141`) | `unique_transition`? (`L142–154`) | Operational Meaning |
|---|---|---|---|---|
| **1** | `"AuthorityOpened"` | `wave = None`, `worker = None`, `session = None`, `task = None`, `fence = None` | **Yes (Unique)** | Single authority bound listener once per generation |
| **2** | `"AuthorityRejected"` | `wave = None`, `worker = None`, `session = None`, `task = None`, `fence = None` | **Yes (Unique)** | Authority opening rejected for generation |
| **3** | `"WaveTransition"` | `wave = Some` | No (Repeatable) | Wave progressed (`Draft`, `Discovering`, `DiscoveryClosed`) |
| **4** | `"WorkerRegistered"` | `worker = Some`, `session = Some` | **Yes (Unique)** | Worker admitted with new monotonic `session_id` |
| **5** | `"WorkerDraining"` | `worker = Some`, `session = Some` | No (Repeatable) | Worker entered/remained `Draining` while tasks active |
| **6** | `"WorkerOffline"` | `worker = Some`, `session = Some` | No (Repeatable) | Worker reached `Offline` (drain completion or supersession) |
| **7** | `"LeaseGranted"` | `session = Some`, `task = Some`, `fence = Some` | **Yes (Unique)** | Initial task lease (`fencing_epoch == 1`) |
| **8** | `"LeaseRenewed"` | `session = Some`, `task = Some`, `fence = Some` | No (Repeatable) | Periodic renewal under the same `(session, task, fence)` |
| **9** | `"LeaseExpired"` | `session = Some`, `task = Some`, `fence = Some` | **Yes (Unique)** | Task lease expired (`now >= deadline`), released to `Ready` |
| **10** | `"LeaseReassigned"` | `session = Some`, `task = Some`, `fence = Some` | **Yes (Unique)** | Subsequent task lease (`fencing_epoch > 1`) |
| **11** | `"CheckpointCommitted"` | `session = Some`, `task = Some`, `fence = Some` | No (Repeatable) | Strictly increasing checkpoint committed under fence |
| **12** | `"ResultCommitted"` | `session = Some`, `task = Some`, `fence = Some` | **Yes (Unique)** | First valid canonical task result committed |
| **13** | `"ResultReplay"` | `session = Some`, `task = Some`, `fence = Some` | No (Repeatable) | Idempotent exact-match result commit retry |
| **14** | `"ResultNondeterministic"` | `session = Some`, `task = Some`, `fence = Some` | **Yes (Unique)** | Conflicting post-commit result aborted task & wave |
| **15** | `"ResultInvalid"` | `session = Some`, `task = Some`, `fence = Some` | **Yes (Unique)** | Invalid first-commit result aborted task & wave |
| **16** | `"AdmissionCommitted"` | `wave = Some` | **Yes (Unique)** | Wave factor batch committed to `Published` in warehouse |

*(Summary: **10 unique transitions** and **6 repeatable transitions** across all **16** `ResearchCoordinationAuditKind` variants.)*

### 5.3 Independent Strictly-Stdlib-Only 5-Family Pure-Python Oracle (`distributed_coordination_oracle.py`) & Offline CI Suite (`test_distributed_core.py`)

Under ADR-021 Stage 3, `py-alfars/tests/oracles/distributed_coordination_oracle.py` and the offline CI-gated suite `py-alfars/tests/test_distributed_core.py` (29th CI Python suite) cross-verify `alfars-distributed` against an independent pure-Python reference implementation (see [verification-and-oracles.md](../../../architecture/verification-and-oracles.md)).

#### Hard Independence, Stdlib-Only & Synthetic-Fixture Labeling Guarantees
- **Permitted imports strictly (Python standard library ONLY)**: `dataclasses`, `enum`, `hashlib`, `json`, `socket`, `struct`, `time`, `typing`.
- **Strictly forbidden**: `alfars`, `numpy`, `scipy`, `pandas`, `polars`, `pyarrow`, `requests`, `httpx`, and every other third-party or optional package — verified hermetically in CI under the `sys.meta_path` optional-dependency import blocker (`test_distributed_core.py` and `test_human_oracles.py`).
- **Explicit Synthetic-Fixture Labeling**: Every test fixture, wave specification, worker declaration, synthetic credential, mock HTTP probe, and synthetic audit event stream constructed in `distributed_coordination_oracle.py` and `test_distributed_core.py` is explicitly documented and tagged as a **synthetic protocol/verification fixture** (never presented as live market evidence).

```mermaid
flowchart LR
    F1["(1) oracle_canonical_identities_and_credentials (SHA-256 framing, 11+ tags, 43B b64url, full-roster ct_eq)"] --> GATE["test_distributed_core.py & test_human_oracles.py (Offline CI Gate)"]
    F2["(2) oracle_http_framing_and_uri_parser (Incremental O(N) CRLF scan, overflow chain, loopback URI, raw TCP probes)"] --> GATE
    F3["(3) oracle_lease_fencing_and_worker_drain (Gen reopen, 7-level precedence, TTL/epoch, FinalHoldout, Active->Draining->Offline)"] --> GATE
    F4["(4) oracle_wave_lifecycle_checkpoint_and_commit (Wave FSM, checkpoint monotonicity, ResultReplay vs Nondeterministic abort)"] --> GATE
    F5["(5) oracle_replay_research_coordination (16-kind shape + 10-kind uniqueness + chain/canonical tamper checks vs alfars.replay_coordination_audit)"] --> GATE
```

#### Five Independent Oracle Families & Exact Acceptance Matrix

| # | Oracle Family | Target Rust / Python Entrypoints | Required Synthetic Verification Scenarios | Exact Acceptance Tolerances |
|---|---|---|---|---|
| **1** | **`oracle_canonical_identities_and_credentials`** | `hash_canonical_bytes`, `identity_digest`, `ResearchCoordinatorAuthorityBinding`, `MiningWaveSpec`, `MiningWave`, `ResearchTaskEnvelope`, `ResearchWorkerSession`, `ResearchTaskCheckpointReceipt`, `ResearchTaskReceipt`, `read_credential`, `authenticate_research_credential` | All 11+ domain tags (`journal-v1`, `warehouse-root-v1`, `transfer-root-v1`, `authority-v1`, `mining-wave-spec`, `mining-wave`, `research-task`, `research-task-envelope` with `""` placeholder, `research-worker`, `research-worker-session`, `research-task-checkpoint`, `research-task-result-receipt`, `research-worker-features.v1` CPU vs. GPU); prefix-free `identity_digest` anti-collision; 43-byte base64url canonical padding bit (`index(b[42]) & 0b11 == 0`) accept/reject vectors; full-roster constant-time matching across `1..=1024` entries | **`0` bitwise diff** on all 64-char lowercase SHA-256 hex digests; **exact** boolean & error-code parity on credential acceptance/rejection |
| **2** | **`oracle_http_framing_and_uri_parser`** | `config::parse_loopback_http_endpoint`, `http` header parser, status mapper, `CoordinatorServerHandle` live loopback TCP probes | Loopback URI parsing (`http://127.0.0.1:8080/`, `http://localhost:8080`, `http://[::1]:8080/`); rejection of `https://`, non-loopback hosts, queries, fragments, userinfo, non-root paths; $O(N)$ incremental `\r\n\r\n` detection across `1+3`, `2+2`, `3+1`, and multi-chunk overflow-prefix splits; `4_608` cap boundary (`413`); closed allowlists (`4`/`8`/`11` headers); ASCII control-byte rejection (`400`/`401`); raw TCP probes verifying `Connection: close`, pre-body `404` on unknown `POST` routes, Slowloris head deadline, and bounded `503` saturation | **Exact** parsed `(host, port, normalized_host_header)`, exact overflow bytes, exact HTTP status code (`200`/`400`/`401`/`404`/`409`/`413`/`503`), and exact `DistributedResearchErrorCode` snake_case strings |
| **3** | **`oracle_lease_fencing_and_worker_drain`** | `DistributedResearchCoordinator::{open, register_research_worker, lease_research_tasks, renew_research_task, drain_research_worker, open_research_task_blob, stop_research_coordinator}` | Reopen `coordinator_generation` increment releasing `{Leased, Checkpointed} -> Ready` while preserving `fencing_epoch` & `checkpoint`; half-open expiry (`now == deadline - 1` live vs. `now == deadline` expired); monotonic `fencing_epoch` (`LeaseGranted` vs. `LeaseReassigned`); multi-fault precedence matrix proving all 7 levels `Integrity -> StaleGeneration -> StaleSession -> NotFound -> StaleFence -> Conflict -> LeaseExpired`; `FinalHoldout` & cross-fold member `ScopeMismatch`; `Draining` non-extending renewal + `Active -> Draining -> Offline` + re-registration supersession | **Exact** state transitions, exact `fencing_epoch` & `coordinator_generation` integers, exact `DistributedResearchErrorCode` at every precedence level |
| **4** | **`oracle_wave_lifecycle_checkpoint_and_commit`** | `DistributedResearchCoordinator::{create_mining_wave, start_mining_discovery, close_mining_discovery, admit_mining_wave, checkpoint_research_task, commit_research_task}` | Full `Draft -> Discovering -> DiscoveryClosed -> Admitting (Prepared -> Submitted -> Committed) -> Published` progression + idempotent retries at every stage; checkpoint exact-payload replay vs. non-increasing `Conflict` vs. strictly-increasing advance; result first commit vs. post-commit exact `ResultReplay` vs. differing-bytes `NondeterministicResult` wave abort vs. `InvalidResult` wave abort; atomic journal+audit rollback on injected audit failure | **Exact** wave/task/admission states, exact `terminal_error` (`snake_case`, incl. `"authority_busy"` & `"nondeterministic_result"`), and exact rollback invariance |
| **5** | **`oracle_replay_research_coordination`** | `alfars_distributed::coordination_audit::replay_research_coordination` & 3-place synced **`alfars.replay_coordination_audit`** | Valid multi-generation streams exercising all 16 `ResearchCoordinationAuditKind` variants + interleaved non-coordination events; all fail-closed tamper vectors: broken `prev` link, duplicate `event_id`, mismatched `(kind, schema)`, non-canonical JSON whitespace/key-order, unknown field, `format_version != 1`, unsorted/duplicate `owner_ids`, authority-ID switch, generation regression, malformed field shapes across all 16 kinds, duplicate 7-tuple for each of the 10 unique transitions vs. allowed repeats for all 6 repeatable transitions | **Exact** replayed event list equality (`0` diff) on valid streams and **exact** fail-closed rejection (`ValidationFailed` / `ValueError`) on every tamper vector |

---

## 6. Time, Space & I/O/Network Complexity Summary

Let $H \le 4{,}608$ be the HTTP request/response header byte length, $B$ the JSON or blob payload byte length, $C_{\max} = 64$ the concurrent connection cap, $R \le 1{,}024$ the `credential_roster` size, $W$ the number of committed waves, $T$ the number of tasks in the journal, $M$ the number of snapshot manifest members, $S_{\text{journal}}$ the serialized journal JSON size, and $E$ the number of `SignedAuditEvent` records passed to `replay_research_coordination`.

| Module & Operation | Time Complexity | Auxiliary Space | I/O, Syscall & Network Profile |
|---|---|---|---|
| `types` / `transfer`: `hash_canonical_bytes` / `identity_digest` | $O(|J|)$ / $O(\sum |f_i|)$ | $O(|J|)$ / $O(1)$ (`Sha256Sink`) | Pure CPU via L0a `Sha256Sink`, 0 I/O |
| `authority::authenticate_research_credential` | $\Theta(64 \cdot R)$ (constant-time full scan) | $O(1)$ | Pure CPU, 0 early-exit branches, `SecretBytes` zeroized |
| `http::read_request_head` ($O(N)$ scan + Slowloris cap) | $O(H)$ ($\le 18{,}432$ byte ops) | $O(H) \le 4{,}608\text{ B}$ | Cumulative `5s` deadline, `<= 100ms` read steps, `EINTR` retried |
| `http::handle_blob_put` (Two-Phase Lock-Free Stream) | $O(B)$ streaming SHA-256 + $O(1)$ lock phases | $O(\texttt{buffer\_bytes})$ ($4\text{ KiB}\text{–}1\text{ MiB}$) | **0 mutexes held during TCP stream**; `100s` cumulative deadline; L1 `BlobStore` `stage -> NOREPLACE publish + fsync` |
| `http::accept_loop` & `CoordinatorServerHandle::stop` | $O(1)$ per accept + $O(C_{\max})$ reap/join | $O(C_{\max}) \le 64$ slots | Nonblocking `accept()` (`10ms` poll), `250ms` `503` saturation write, tracked join of all workers |
| `config::parse_loopback_http_endpoint` & TOML loader | $O(|\text{uri}|)$ / $O(|\text{toml}|)$ | $O(|\text{toml}|) \le 1\text{ MiB}$ | Zero `reqwest`; L1 `O_NOFOLLOW` bounded regular-file read |
| `authority::open` (`coordinator_generation` reopen) | $O(S_{\text{journal}} + T + R + \sum |M_{\text{manifest}}|)$ | $O(S_{\text{journal}})$ | Exclusive `WarehouseAuthorityLease`, atomic journal save, `.take(len + 1)` manifest verification |
| `coordinator::sessions::validate_live_lease` | $O(R + \log T)$ (7-level check) | $O(1)$ | Pure memory + 1 monotonic `Instant::elapsed()` check |
| `coordinator::sessions::lease_research_tasks` | $O(T \log T + S_{\text{journal}})$ | $O(S_{\text{journal}} + \text{take})$ | Sweeps expired deadlines + atomic journal save + audit append |
| `coordinator::sessions::{checkpoint, commit}_research_task` | $O(B_{\text{payload}} + S_{\text{journal}})$ | $O(B_{\text{payload}} + S_{\text{journal}})$ | Bounded `.take(len + 1)` CAS read + CoW atomic journal + audit barrier |
| `coordinator::wave::{start, close, admit}_mining_*` | $O(N_{\text{folds}} \cdot C_{\text{mine/verify}} + S_{\text{journal}})$ | $O(S_{\text{journal}})$ | CAS blob admit / `.take(len + 1)` verify + CoW atomic journal + audit barrier |
| `coordination_audit::replay_research_coordination` | $O\big(\sum_{i=1}^{E} (|e_i| + \log E)\big)$ | $O\big(E + \sum |e_i|\big)$ | Pure CPU, 0 I/O, bounded `1 MiB` / depth `64` per event |
