# `alfars-server` Architecture

> Layer: **L4 Surface / Axum HTTP Operational Control Plane (`alfars-server` · 100% Legacy-Free)** · Governing ADR: [ADR-022](../../../decisions/ADR-022-l4-facade-server-and-cli-decomposition.md) (**Accepted / Implemented — Stages 1–3 Complete · 18th / 21 7/7 `[strict_lint_ratchet]` Crate**)
> Scope: **Implemented living architecture & boundaries (ADR-022 Stage 1 Complete)** contrasted against the verified pre-ADR-022 baseline (`f1b09cf`). Behavioral specifications live in [`specifications/l4/alfars-facade-and-server.md`](../../../specifications/l4/alfars-facade-and-server.md).

## Purpose & Responsibility Boundaries

- **Owns (Implemented — ADR-022 Stage 1 Complete)**:
  - **Hardened Axum HTTP/1.1 operational control plane** isolating `axum` exclusively within the workspace (`heavy_deps.axum = ["alfars-server"]`) and projecting **clean core L3 operational, governance, and read-only registry APIs**:
    - **Health & operational telemetry**: `GET /health`, `GET /api/watchdog`, `GET /api/telemetry?limit=...` (explicitly bounded query limit).
    - **Core `AlfarsLab` governance & release workflows**: `POST /api/gate`, `POST /api/deploy`, `POST /api/rollback`, `POST /api/incident`.
    - **Optional read-only `DeclarativeFactorWarehouse` inspection**: `GET /api/warehouse/summary`, `GET /api/warehouse/factors`, `GET /api/warehouse/factors/:name` (enabled when configured with a validated warehouse root).
    - **Clean `AuditEngine` WAL verification**: `POST /api/audit/verify` (verifying hash-chained audit WAL integrity via clean core L3 `alfars-audit`).
  - **Defense-in-depth HTTP security & async runtime isolation**:
    - Strict `IpAddr` bind validation defaulting to loopback (`127.0.0.1`), requiring constant-time Bearer authentication via L1 `SecretBytes` (`ALFARS_SERVER_TOKEN`) whenever binding a non-loopback address (and supported optionally on loopback).
    - RFC 9112 `Host` header DNS-rebinding guard, `DefaultBodyLimit` + L0a `deserialize_json_bounded` depth/size enforcement, bounded `tokio::sync::Semaphore` concurrency cap, per-request timeout, `tokio::task::spawn_blocking` isolation around synchronous `AlfarsLab`/warehouse/audit calls, `with_graceful_shutdown` (`SIGINT`/`SIGTERM`), defensive response headers (`Cache-Control: no-store`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`), sanitized structured JSON error envelopes (`409 Conflict` for `IdempotencyConflict`), and initialized `tracing_subscriber`.
- **Thin Control-Plane Principle**:
  - `alfars-server` translates bounded HTTP requests into core L3 operations and serializes deterministic JSON responses; it owns **zero quantitative compute, zero persistence formats, zero crypto primitives, and zero legacy prototypes**.
- **Does NOT Own (Explicit Non-Goals & Single-Owner Boundaries)**:
  - **Quarantined legacy `TaskGraph` / `ResearchPackage` endpoints (`/api/{submit, cancel, rerun, publish, approve, pull}`)** → permanently retired (`alfars-server` stays 100% legacy-free with zero `alfars_lab::legacy::*` imports).
  - **Distributed mining coordinator HTTP protocol** → owned strictly by L3 [`alfars-distributed`](../l3/alfars-distributed.md) (`http.rs`).
  - **Factor-board local dashboard server (`FactorBoardServer`)** → owned strictly by L3 [`alfars-lab`](../l3/alfars-lab.md).
  - **Secret zeroization & constant-time memory primitives (`SecretBytes`)** → owned strictly by 100% legacy-free L1 [`alfars-persistence`](../l1/alfars-persistence.md).
  - **Bounded JSON decoding (`deserialize_json_bounded`) & time/calendar primitives** → owned strictly by L0a [`alfars-core`](../l0/README.md).
  - **Warehouse mutation/promotion or audit WAL storage internals** → owned strictly by L3 [`alfars-warehouse`](../l3/alfars-warehouse.md) and [`alfars-audit`](../l3/alfars-audit.md).

## Pre-ADR-022 Baseline (`f1b09cf`) vs. Implemented Architecture (ADR-022 Stage 1 Complete)

> **Status**: `ADR-022` is **Accepted / Implemented (Stages 1–3 Complete)**. The left column records the verified baseline (`crates/alfars-server` at commit `f1b09cf`); the right column records the verified implemented architecture.

| Dimension | Pre-ADR-022 Baseline (Verified, `f1b09cf`) | Implemented Architecture (ADR-022 Stage 1 Complete) |
|---|---|---|
| **Crate Footprint & Layout** | Single `src/main.rs` monolith (`623` LOC: `554` prod / `69` test); `0` submodules. | **Balanced `5`-file flat Rust 2024 layout** (`1,446` prod / `769` test = `2,215` LOC: `main.rs`, `config.rs`, `error.rs`, `middleware.rs`, `routes.rs`; `0` single-file dirs, `0` cycles, max prod `routes.rs` `492 ≤ 500` LOC). |
| **Legacy Quarantine & Policy** | Consumes **`2`** allowlists (`alfars_lab::legacy::{task_graph, execution_legacy}`) for `6` legacy routes; stale `tower-http = ["alfars-server"]` rule in `tools/policy.toml:44`. | **100% legacy-free (`2 → 0` allowlists, zero `legacy/` module)**; `/api/{submit, cancel, rerun, publish, approve, pull}` retired; stale `tower-http` rule deleted from `tools/policy.toml`. |
| **Cargo Dependency Profile** | `10` prod / `0` dev deps (`alfars-audit`, `alfars-contracts`, `alfars-core`, `alfars-lab`, `alfars-persistence`, `axum`, `serde`, `serde_json`, `tokio`, `tracing`). | `11` prod (`+tracing-subscriber` for active structured logging) / `1` dev (`tempfile` for warehouse/WAL integration tests); `axum` remains isolated strictly to `alfars-server`. |
| **Security, Concurrency & API Defects** | **`9` audited defects**: zero auth + unchecked `ALFARS_HOST`, no `Host` DNS-rebinding guard, no body/JSON/concurrency/timeout/shutdown controls, blocking `std::sync::Mutex` on Tokio workers, broken `/api/submit` (`400 GateBlocked`), raw `Debug`/error leaks + `400` vs `409`, dropped `tracing::info!`, unbounded `/api/telemetry`, `0/4` tests in CI. | **All `9/9` defects closed** with `9/9` deterministic loopback TCP HTTP/1.1 integration tests: `IpAddr` + mandatory non-loopback `SecretBytes` Bearer auth, RFC 9112 `Host` guard, `DefaultBodyLimit` + L0a `deserialize_json_bounded`, `Semaphore(64)`, `30s` timeout, `spawn_blocking`, `with_graceful_shutdown`, sanitized JSON errors + `409 Conflict` + security headers, `tracing_subscriber`, bounded `?limit=` telemetry. |
| **Lint Ratchet & CI Coverage** | `#![forbid(unsafe_code)]` active, NOT on `[strict_lint_ratchet]` (missing `unreachable_pub`, `unused_crate_dependencies`, `unused_self`, `allow_attributes_without_reason`); `cargo test -p alfars-server` omitted from `Makefile` & CI. | Locked as **`18th / 21` 7/7 `[strict_lint_ratchet]` crate** (`crates/alfars-server/src/main.rs`); `cargo test -p alfars-server --bins` enrolled in both `Makefile` and `.github/workflows/ci.yml`. |

## Cross-Layer Seam: L4 Axum Control Plane (`alfars-server` ↔ L0/L1/L3)

`alfars-server` sits strictly at **L4** (zero downstream workspace crates) and depends downward on clean core L0, L1, and L3 crates without touching L2 compute crates directly:

```text
[Authenticated HTTP/1.1 Clients (Loopback or Bearer-Authorized Remote)]
                                  │
                                  ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ L4 · crates/alfars-server (100% Legacy-Free · 18th Ratchet · 5 Files)      │
│   main.rs        (tracing_subscriber · AppState · TcpListener · Shutdown)  │
│   middleware.rs  (RFC 9112 Host · CT SecretBytes Auth · Body/JSON · Sem ·  │
│                   Timeout · Security Headers)                              │
│   routes.rs      (spawn_blocking: /health · /api/{watchdog, telemetry,     │
│                   gate, deploy, rollback, incident} · /api/warehouse/* ·   │
│                   /api/audit/verify)                                       │
│   config.rs · error.rs (Pure Leaves: IpAddr/Token Config · JSON ApiError)  │
└──────────┬──────────────────────────────┬──────────────────────────────────┘
           ▼                              ▼
  [L3 Core Operational Crates]   [L0 & L1 Clean Core Primitives]
  alfars-lab (Core Lab &         alfars-persistence (100% Legacy-Free: SecretBytes)
    DeclarativeFactorWarehouse)  alfars-core        (Time · deserialize_json_bounded)
  alfars-audit (WAL Verify)      alfars-contracts   (ArchiveId & Domain Contracts)
```

## Implemented Module Topology (Rust 2024 Edition — ADR-022 Stage 1 Complete)

```mermaid
flowchart TB
    subgraph SRV["L4 · crates/alfars-server (Acyclic 5-File Rust 2024 DAG · 100% Legacy-Free · #![forbid(unsafe_code)])"]
        cfg["Depth 0 · config.rs (ServerConfig · IpAddr · SecretBytes Token · Limits · Redacted Debug)"]
        err["Depth 0 · error.rs (ApiError · Sanitized JSON Envelope · 409 Conflict · IntoResponse)"]
        mid["Depth 1 · middleware.rs (Host Guard · CT Bearer Auth · Bounded JSON · Semaphore · Timeout · Headers)"]
        rte["Depth 1 · routes.rs (spawn_blocking Handlers · Core Lab · Read-Only Warehouse · Audit Verify)"]
        main["Depth 2 · main.rs (Binary Root · tracing_subscriber · Router Assembly · Graceful Shutdown)"]

        mid --> cfg
        mid --> err
        rte --> cfg
        rte --> err
        main --> cfg
        main --> err
        main --> mid
        main --> rte
    end

    subgraph DOWN["Downstream Core Dependencies (11 Prod / 1 Dev · Zero L2 · Zero Legacy · Zero tower-http)"]
        l3["L3 Core (alfars-lab · alfars-audit)"]
        l1["L1 Clean Core (alfars-persistence [SecretBytes])"]
        l0["L0 Primitives (alfars-core [Bounded JSON · Time] · alfars-contracts)"]
        http["Runtime & Logging (axum · tokio · serde · serde_json · tracing · tracing-subscriber)"]
    end

    SRV --> l3
    SRV --> l1
    SRV --> l0
    SRV --> http
```

```text
crates/alfars-server/src/          # Balanced Acyclic 5-File Rust 2024 Layout (0 single-file dirs · 0 mod.rs · 0 cycles · max prod <= 500 LOC)
├── main.rs                        # `#![forbid(unsafe_code)]`, 7/7 `[strict_lint_ratchet]` (18th / 21), `tracing_subscriber`, router & `with_graceful_shutdown`
├── config.rs                      # [Depth 0 Leaf] Env parsing, strict `IpAddr` validation, loopback default, mandatory non-loopback `SecretBytes` token, limits
├── error.rs                       # [Depth 0 Leaf] `ApiError` (`IntoResponse`), sanitized JSON `{ code, message }`, `IdempotencyConflict -> 409`, zero `Debug` leaks
├── middleware.rs                  # [Depth 1] RFC 9112 `Host` guard, constant-time Bearer auth, `DefaultBodyLimit` + `deserialize_json_bounded`, `Semaphore`, timeout, security headers
└── routes.rs                      # [Depth 1] `AppState` & `spawn_blocking` handlers: `/health`, `/api/{watchdog, telemetry, gate, deploy, rollback, incident}`, `/api/warehouse/*`, `/api/audit/verify`
```

### Internal Acyclic Dependency Rules

- **Strict 3-Depth Acyclic Module DAG (`0` cycles across `5` files)**:
  - **Depth 0 (Pure Leaves)**: `config.rs` and `error.rs` have **`0`** crate-internal imports (`config.rs ⊥ error.rs`).
  - **Depth 1 (Peer Isolation)**: `middleware.rs` → `{config, error}`; `routes.rs` → `{config, error}`; **`middleware.rs ⊥ routes.rs`** (neither imports the other).
  - **Depth 2 (Binary Root)**: `main.rs` → `{config, error, middleware, routes}` wires the router, layers, state, and graceful shutdown listener.

## Security, Concurrency & Operational Defect Register (`9/9` Closed in Stage 1)

| # | Severity | Baseline Location (`f1b09cf`) | Defect Summary | Target Stage-1 Structural Fix |
|---|---|---|---|---|
| **1** | **Critical (Unauthenticated Exposure)** | `main.rs:542–545` | Unchecked `ALFARS_HOST` string allows binding non-loopback interfaces (`0.0.0.0`) with zero authentication across mutating routes. | Parse `ALFARS_HOST` strictly as `std::net::IpAddr` (default `127.0.0.1`); fail closed at startup if `!ip.is_loopback()` and `ALFARS_SERVER_TOKEN` is absent or empty; verify Bearer tokens via constant-time comparison over L1 `SecretBytes` with ASCII control-byte rejection. |
| **2** | **High (DNS Rebinding)** | `main.rs:527–541` | Missing `Host` header check allows malicious browser pages to reach loopback POST endpoints via DNS rebinding. | Enforce an RFC 9112 `Host` middleware validating that the request authority matches the bound loopback/configured host and port, rejecting mismatched or missing `Host` headers with `403`/`400`. |
| **3** | **High (DoS & Abrupt Shutdown)** | `main.rs:527–552` | No strict request body cap, no bounded JSON depth/size parser, no concurrency cap, no request timeout, and no `SIGINT`/`SIGTERM` graceful shutdown. | Enforce explicit `DefaultBodyLimit`, decode payloads via L0a `deserialize_json_bounded`, bound concurrent requests via `tokio::sync::Semaphore` (`503` on saturation), enforce per-request `tokio::time::timeout` (`408`/`504`), and wire `axum::serve(...).with_graceful_shutdown(...)`. |
| **4** | **High (Async Executor Starvation)** | `main.rs:39–48, 263–520` | Every handler locks `std::sync::Mutex<AlfarsLab>` synchronously directly inside an `async fn` on Tokio worker threads. | Offload all synchronous `AlfarsLab`, `DeclarativeFactorWarehouse`, and `AuditEngine` calls onto `tokio::task::spawn_blocking`. |
| **5** | **High (Broken / Legacy Endpoints)** | `main.rs:240–250, 281–331, 487–522` | Sentinel `build_lab()` makes `/api/submit` fail unconditionally (`400 GateBlocked`), stranding `/api/{cancel, rerun}`, while `/api/{publish, approve, pull}` pull quarantined `execution_legacy`. | Retire all `6` legacy routes; expose strictly clean core L3 routes (`/health`, `/api/{watchdog, telemetry, gate, deploy, rollback, incident}`, optional read-only `/api/warehouse/*`, `/api/audit/verify`). |
| **6** | **Medium (Error Leaks & Status Bugs)** | `main.rs:50–61, 272, 326, 355, 430` | Plain-text error responses leak raw internal error text on `500`, enums format via `Debug`, `IdempotencyConflict` returns `400` instead of `409`, and security headers are absent. | Return structured sanitized JSON `{ "code", "message" }`, map `IdempotencyConflict` → `409 Conflict`, use explicit stable string codecs, and attach `Cache-Control: no-store`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`. |
| **7** | **Medium (Dropped Observability)** | `main.rs:546–550` | `tracing::info!` is invoked without initializing any `tracing_subscriber`. | Wire `tracing-subscriber` (`EnvFilter` defaulting cleanly to `info`) in `main.rs` before TCP bind. |
| **8** | **Medium (Unbounded Telemetry Scan)** | `main.rs:420–438` | `GET /api/telemetry` fetches all events up to `u64::MAX` with no cap. | Support bounded `?limit=` query parameter with explicit default and hard upper cap. |
| **9** | **High (CI & Ratchet Gap)** | `Makefile`, `.github/workflows/ci.yml`, `tools/policy.toml` | `0/4` unit tests run in CI; `main.rs` outside 7/7 `[strict_lint_ratchet]`; stale `tower-http` policy rule. | Lock `crates/alfars-server/src/main.rs` as **18th / 21** 7/7 `[strict_lint_ratchet]` crate, delete stale `tower-http` rule, and enroll `cargo test -p alfars-server` in `Makefile` & CI. |

## Architectural Invariants

- **100% Legacy-Free & Exclusive `axum` Owner**: Zero `alfars_lab::legacy::*` imports (`2 → 0` allowlists), zero `legacy/` module, stale `tower-http` policy rule deleted, and `heavy_deps.axum = ["alfars-server"]` preserved.
- **Balanced Acyclic 5-File Layout**: `config` & `error` pure leaves, `middleware ⊥ routes`, `0` single-file dirs, `0` cycles, max prod file `≤ 500` LOC.
- **Fail-Closed Network Security & Async Isolation**: Non-loopback bind without `ALFARS_SERVER_TOKEN` fails at startup; constant-time L1 `SecretBytes` auth + RFC 9112 `Host` guard + bounded body/JSON/concurrency/timeout + `spawn_blocking` + graceful shutdown + sanitized JSON errors (`409` on conflict) + security headers.
- **18th 7/7 `[strict_lint_ratchet]` Crate & CI Coverage**: `#![forbid(unsafe_code)]`, 7/7 strict lints locked in `tools/policy.toml`, and `cargo test -p alfars-server` green in `Makefile` and `.github/workflows/ci.yml`.
