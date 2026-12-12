//! Hardened, 100% legacy-free Axum HTTP operational control plane (`alfars-server`, ADR-022).
//!
//! Organized as a strictly acyclic 5-file Rust 2024 layout:
//! - Depth 0 pure leaves (`config ⊥ error`): `config.rs`, `error.rs`
//! - Depth 1 security & bounded-JSON extractors: `middleware.rs` (`-> {config, error}`)
//! - Depth 2 blocking-isolated L3 routes: `routes.rs` (`-> {config, error, middleware}`)
//! - Depth 3 binary root: `main.rs`

#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        unreachable_pub,
        unused_crate_dependencies,
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::print_stdout,
        clippy::print_stderr,
        clippy::unused_self,
        clippy::allow_attributes_without_reason,
    )
)]

mod config;
mod error;
mod middleware;
mod routes;

use std::sync::{Arc, Mutex};

use alfars_audit::{AuditEngine, AuditWalConfig, SignerHandle};
use alfars_core::ids::StorageHandle;
use alfars_core::time::{Clock, SystemClock};
use alfars_lab::{AlfarsLab, DeclarativeFactorWarehouse};
use alfars_persistence::PersistenceStore;
use alfars_persistence::wal::WalOpenMode;
use axum::Router;
use tracing_subscriber::EnvFilter;

use crate::config::ServerConfig;
use crate::middleware::{SecurityState, apply_security_layers};
use crate::routes::{AppState, build_router};

fn build_app_state(cfg: &ServerConfig) -> Result<AppState, Box<dyn std::error::Error>> {
    let clock: Box<dyn Clock> = Box::new(SystemClock::new());
    let (audit, audit_wal_configured) = match cfg.audit_wal_path.as_ref() {
        Some(wal_path) => {
            let wal_cfg =
                AuditWalConfig::for_path(wal_path.clone(), WalOpenMode::ReadWriteRecoverTail);
            let (engine, _report) =
                AuditEngine::with_wal(clock.as_ref(), SignerHandle::new(), wal_cfg)?;
            (engine, true)
        }
        None => (
            AuditEngine::new(clock.as_ref(), SignerHandle::new(), StorageHandle::new(0)),
            false,
        ),
    };
    let lab = AlfarsLab::new(
        clock,
        PersistenceStore::new(StorageHandle::new(0), "server".to_string()),
        audit,
    );
    let warehouse = match cfg.warehouse.as_ref() {
        Some(wh_cfg) => Some(Arc::new(DeclarativeFactorWarehouse::open_readonly(
            wh_cfg.root.clone(),
            &wh_cfg.asset_class,
        )?)),
        None => None,
    };
    Ok(AppState {
        lab: Arc::new(Mutex::new(lab)),
        warehouse,
        audit_wal_configured,
    })
}

fn assemble_router(state: AppState, security: Arc<SecurityState>) -> Router {
    apply_security_layers(build_router(state), security)
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sigterm) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            let _ = sigterm.recv().await;
        } else {
            std::future::pending::<()>().await;
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        () = ctrl_c => {},
        () = terminate => {},
    }
    tracing::info!("shutdown signal received, draining in-flight HTTP requests");
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    tracing_subscriber::fmt().with_env_filter(filter).init();

    let cfg = ServerConfig::from_env()?;
    let state = build_app_state(&cfg)?;
    let listener = tokio::net::TcpListener::bind(cfg.bind_addr).await?;
    let local_addr = listener.local_addr()?;
    let auth_enabled = cfg.auth_token.is_some();
    let warehouse_configured = state.warehouse.is_some();
    let audit_wal_configured = state.audit_wal_configured;

    let security = Arc::new(SecurityState::new(
        local_addr,
        cfg.auth_token,
        cfg.allowed_hosts,
        cfg.max_concurrent_requests,
        cfg.request_timeout,
    ));
    let app = assemble_router(state, security);

    tracing::info!(
        addr = %local_addr,
        version = env!("CARGO_PKG_VERSION"),
        auth_enabled,
        warehouse_configured,
        audit_wal_configured,
        "alfars-server listening"
    );

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
    use std::path::PathBuf;
    use std::time::Duration;

    use alfars_lab::{DeclarativeCandidateInput, DeclarativeWarehouseConfig, FactorRole, LabError};
    use alfars_persistence::fs::credential::SecretBytes;
    use axum::http::StatusCode;
    use axum::response::IntoResponse;
    use serde_json::{Value, json};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpListener, TcpStream};
    use tokio::sync::oneshot;

    use super::*;
    use crate::config::{ConfigError, MAX_BODY_BYTES, RawEnvConfig};
    use crate::error::ApiError;
    use crate::middleware::constant_time_eq;

    struct TestServer {
        addr: SocketAddr,
        lab: Arc<Mutex<AlfarsLab>>,
        security: Arc<SecurityState>,
        shutdown_tx: Option<oneshot::Sender<()>>,
        join: tokio::task::JoinHandle<()>,
    }

    impl TestServer {
        async fn spawn(cfg: ServerConfig) -> Self {
            let state = build_app_state(&cfg).expect("build test app state");
            let lab = Arc::clone(&state.lab);
            let listener = TcpListener::bind(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
                .await
                .expect("bind ephemeral loopback port");
            let addr = listener.local_addr().expect("local_addr");
            let security = Arc::new(SecurityState::new(
                addr,
                cfg.auth_token,
                cfg.allowed_hosts,
                cfg.max_concurrent_requests,
                cfg.request_timeout,
            ));
            let app = assemble_router(state, Arc::clone(&security));
            let (tx, rx) = oneshot::channel::<()>();
            let join = tokio::spawn(async move {
                let _ = axum::serve(listener, app)
                    .with_graceful_shutdown(async {
                        let _ = rx.await;
                    })
                    .await;
            });
            Self {
                addr,
                lab,
                security,
                shutdown_tx: Some(tx),
                join,
            }
        }

        async fn stop(mut self) {
            if let Some(tx) = self.shutdown_tx.take() {
                let _ = tx.send(());
            }
            let _ = self.join.await;
        }
    }

    struct HttpResponse {
        status: u16,
        headers: HashMap<String, String>,
        body: Vec<u8>,
    }

    impl HttpResponse {
        fn json(&self) -> Value {
            serde_json::from_slice(&self.body).unwrap_or_else(|e| {
                panic!(
                    "expected valid JSON response (status={}): {e}; raw={:?}",
                    self.status,
                    String::from_utf8_lossy(&self.body)
                )
            })
        }

        fn assert_security_headers(&self) {
            assert_eq!(
                self.headers
                    .get("x-content-type-options")
                    .map(String::as_str),
                Some("nosniff"),
                "missing nosniff on status {}",
                self.status
            );
            assert_eq!(
                self.headers.get("cache-control").map(String::as_str),
                Some("no-store"),
                "missing no-store on status {}",
                self.status
            );
            assert_eq!(
                self.headers.get("x-frame-options").map(String::as_str),
                Some("DENY"),
                "missing DENY on status {}",
                self.status
            );
        }
    }

    async fn send_raw_http(addr: SocketAddr, raw_request: &[u8]) -> HttpResponse {
        let mut stream = TcpStream::connect(addr)
            .await
            .expect("connect to test server");
        stream
            .write_all(raw_request)
            .await
            .expect("write raw HTTP request");
        let _ = stream.flush().await;
        let mut buf = Vec::new();
        stream
            .read_to_end(&mut buf)
            .await
            .expect("read raw HTTP response");
        let split = buf
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("HTTP response header terminator");
        let head = std::str::from_utf8(&buf[..split]).expect("UTF-8 HTTP head");
        let mut lines = head.split("\r\n");
        let status_line = lines.next().expect("status line");
        let status: u16 = status_line
            .split_whitespace()
            .nth(1)
            .expect("status code token")
            .parse()
            .expect("numeric status code");
        let mut headers = HashMap::new();
        for line in lines {
            if let Some((k, v)) = line.split_once(':') {
                headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
            }
        }
        let body = buf[split + 4..].to_vec();
        HttpResponse {
            status,
            headers,
            body,
        }
    }

    async fn send_http(
        addr: SocketAddr,
        method: &str,
        path: &str,
        extra_headers: &[(&str, &str)],
        body: &[u8],
    ) -> HttpResponse {
        let has_host = extra_headers
            .iter()
            .any(|(k, _)| k.eq_ignore_ascii_case("host"));
        let mut req = format!("{method} {path} HTTP/1.1\r\nConnection: close\r\n");
        if !has_host {
            req.push_str(&format!("Host: 127.0.0.1:{}\r\n", addr.port()));
        }
        for (k, v) in extra_headers {
            req.push_str(&format!("{k}: {v}\r\n"));
        }
        if !body.is_empty() {
            req.push_str(&format!("Content-Length: {}\r\n", body.len()));
        }
        req.push_str("\r\n");
        let mut bytes = req.into_bytes();
        bytes.extend_from_slice(body);
        send_raw_http(addr, &bytes).await
    }

    fn loopback_cfg() -> ServerConfig {
        ServerConfig::from_raw(RawEnvConfig::default()).expect("default loopback config")
    }

    #[test]
    fn config_enforces_ip_validation_non_loopback_token_and_redacted_debug() {
        let default_cfg = loopback_cfg();
        assert_eq!(
            default_cfg.bind_addr,
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 8000)
        );
        assert!(default_cfg.auth_token.is_none());

        // Non-loopback without token fails closed.
        let err = ServerConfig::from_raw(RawEnvConfig {
            host: Some("0.0.0.0".into()),
            ..RawEnvConfig::default()
        })
        .expect_err("0.0.0.0 without token must fail");
        assert_eq!(err, ConfigError::NonLoopbackRequiresToken);

        // Non-IP hostname rejected.
        let bad_ip = ServerConfig::from_raw(RawEnvConfig {
            host: Some("not-an-ip".into()),
            ..RawEnvConfig::default()
        })
        .expect_err("hostname must fail");
        assert!(matches!(bad_ip, ConfigError::InvalidHost(_)));

        // Bracketed IPv6 loopback parses cleanly.
        let v6 = ServerConfig::from_raw(RawEnvConfig {
            host: Some("[::1]".into()),
            port: Some("9001".into()),
            ..RawEnvConfig::default()
        })
        .expect("bracketed ipv6 loopback");
        assert_eq!(
            v6.bind_addr,
            SocketAddr::new(IpAddr::V6(Ipv6Addr::LOCALHOST), 9001)
        );

        // Non-loopback with valid token succeeds & Debug never leaks secret bytes.
        let secret_text = "s3cr3t-tok3n-value-XYZ";
        let remote = ServerConfig::from_raw(RawEnvConfig {
            host: Some("0.0.0.0".into()),
            token: Some(secret_text.into()),
            ..RawEnvConfig::default()
        })
        .expect("0.0.0.0 with token");
        let dbg = format!("{remote:?}");
        assert!(dbg.contains("SecretBytes([REDACTED])"));
        assert!(!dbg.contains(secret_text));

        // Control bytes / spaces in token rejected.
        assert!(matches!(
            ServerConfig::from_raw(RawEnvConfig {
                token: Some("bad token\n".into()),
                ..RawEnvConfig::default()
            }),
            Err(ConfigError::InvalidToken(_))
        ));

        // Half-configured warehouse rejected.
        assert_eq!(
            ServerConfig::from_raw(RawEnvConfig {
                warehouse_root: Some("/tmp/wh".into()),
                ..RawEnvConfig::default()
            })
            .expect_err("warehouse root without asset class"),
            ConfigError::IncompleteWarehouseConfig
        );

        // Constant-time compare basic correctness.
        assert!(constant_time_eq(b"alpha-123", b"alpha-123"));
        assert!(!constant_time_eq(b"alpha-123", b"alpha-124"));
        assert!(!constant_time_eq(b"alpha", b"alpha-123"));
    }

    #[tokio::test]
    async fn host_guard_blocks_dns_rebinding_wrong_port_and_missing_host() {
        let srv = TestServer::spawn(loopback_cfg()).await;

        let evil = send_http(
            srv.addr,
            "GET",
            "/health",
            &[("Host", &format!("evil.example:{}", srv.addr.port()))],
            b"",
        )
        .await;
        assert_eq!(evil.status, 403);
        assert_eq!(evil.json()["code"], "forbidden_host");
        evil.assert_security_headers();

        let wrong_port = send_http(
            srv.addr,
            "GET",
            "/health",
            &[("Host", "127.0.0.1:9999")],
            b"",
        )
        .await;
        assert_eq!(wrong_port.status, 403);
        assert_eq!(wrong_port.json()["code"], "forbidden_host");
        wrong_port.assert_security_headers();

        // Raw HTTP/1.0-style request with no Host header -> 400
        let missing_host = send_raw_http(
            srv.addr,
            b"GET /health HTTP/1.0\r\nConnection: close\r\n\r\n",
        )
        .await;
        assert_eq!(missing_host.status, 400);
        assert_eq!(missing_host.json()["code"], "invalid_host_header");
        missing_host.assert_security_headers();

        // Duplicate Host headers -> 400
        let dup_host = send_raw_http(
            srv.addr,
            format!(
                "GET /health HTTP/1.1\r\nHost: 127.0.0.1:{0}\r\nHost: localhost:{0}\r\nConnection: close\r\n\r\n",
                srv.addr.port()
            )
            .as_bytes(),
        )
        .await;
        assert_eq!(dup_host.status, 400);
        assert_eq!(dup_host.json()["code"], "invalid_host_header");
        dup_host.assert_security_headers();

        // Valid localhost:<port> and 127.0.0.1:<port> both pass
        let ok_localhost = send_http(
            srv.addr,
            "GET",
            "/health",
            &[("Host", &format!("localhost:{}", srv.addr.port()))],
            b"",
        )
        .await;
        assert_eq!(ok_localhost.status, 200);
        ok_localhost.assert_security_headers();

        let ok_ip = send_http(srv.addr, "GET", "/health", &[], b"").await;
        assert_eq!(ok_ip.status, 200);
        assert_eq!(ok_ip.json()["version"], env!("CARGO_PKG_VERSION"));

        srv.stop().await;
    }

    #[tokio::test]
    async fn bearer_auth_protects_api_routes_while_exempting_health() {
        let mut cfg = loopback_cfg();
        cfg.auth_token = Some(SecretBytes::from_bytes(b"top-secret-bearer-42".to_vec()));
        let srv = TestServer::spawn(cfg).await;

        // /health remains accessible without Authorization header
        let health = send_http(srv.addr, "GET", "/health", &[], b"").await;
        assert_eq!(health.status, 200);
        health.assert_security_headers();

        // Missing Authorization -> 401 + WWW-Authenticate: Bearer
        let no_auth = send_http(srv.addr, "GET", "/api/watchdog", &[], b"").await;
        assert_eq!(no_auth.status, 401);
        assert_eq!(
            no_auth.headers.get("www-authenticate").map(String::as_str),
            Some("Bearer")
        );
        assert_eq!(no_auth.json()["code"], "unauthorized");
        no_auth.assert_security_headers();

        // Wrong token -> 401
        let wrong_auth = send_http(
            srv.addr,
            "GET",
            "/api/watchdog",
            &[("Authorization", "Bearer wrong-token")],
            b"",
        )
        .await;
        assert_eq!(wrong_auth.status, 401);
        wrong_auth.assert_security_headers();

        // Correct token -> 200
        let ok_auth = send_http(
            srv.addr,
            "GET",
            "/api/watchdog",
            &[("Authorization", "Bearer top-secret-bearer-42")],
            b"",
        )
        .await;
        assert_eq!(ok_auth.status, 200);
        assert_eq!(ok_auth.json()["self_ok"], true);
        ok_auth.assert_security_headers();

        srv.stop().await;
    }

    #[tokio::test]
    async fn bounded_body_json_depth_duplicate_keys_and_media_type_fail_closed() {
        let srv = TestServer::spawn(loopback_cfg()).await;

        // Wrong Content-Type -> 415
        let wrong_ct = send_http(
            srv.addr,
            "POST",
            "/api/rollback",
            &[("Content-Type", "text/plain")],
            br#"{"release_id":"r1"}"#,
        )
        .await;
        assert_eq!(wrong_ct.status, 415);
        assert_eq!(wrong_ct.json()["code"], "unsupported_media_type");
        wrong_ct.assert_security_headers();

        // Oversized body (> 64 KiB) -> 413
        let oversized = format!(r#"{{"release_id":"{}"}}"#, "a".repeat(MAX_BODY_BYTES + 128));
        let too_large = send_http(
            srv.addr,
            "POST",
            "/api/rollback",
            &[("Content-Type", "application/json")],
            oversized.as_bytes(),
        )
        .await;
        assert_eq!(too_large.status, 413);
        assert_eq!(too_large.json()["code"], "payload_too_large");
        too_large.assert_security_headers();

        // Duplicate JSON key -> 400 duplicate_json_key
        let dup = send_http(
            srv.addr,
            "POST",
            "/api/rollback",
            &[("Content-Type", "application/json")],
            br#"{"release_id":"a","release_id":"b"}"#,
        )
        .await;
        assert_eq!(dup.status, 400);
        assert_eq!(dup.json()["code"], "duplicate_json_key");
        dup.assert_security_headers();

        // Nesting depth > 32 -> 400 json_depth_exceeded
        let deep = format!("{}1{}", "[".repeat(40), "]".repeat(40));
        let depth_err = send_http(
            srv.addr,
            "POST",
            "/api/gate",
            &[("Content-Type", "application/json")],
            deep.as_bytes(),
        )
        .await;
        assert_eq!(depth_err.status, 400);
        assert_eq!(depth_err.json()["code"], "json_depth_exceeded");
        depth_err.assert_security_headers();

        srv.stop().await;
    }

    #[tokio::test]
    async fn concurrency_saturation_returns_503_with_security_headers() {
        let mut cfg = loopback_cfg();
        cfg.max_concurrent_requests = 1;
        let srv = TestServer::spawn(cfg).await;

        // Exhaust the sole semaphore permit directly.
        let _held = Arc::clone(&srv.security.concurrency)
            .try_acquire_owned()
            .expect("acquire sole test permit");
        let busy = send_http(srv.addr, "GET", "/health", &[], b"").await;
        assert_eq!(busy.status, 503);
        assert_eq!(busy.json()["code"], "server_busy");
        busy.assert_security_headers();

        drop(_held);
        let ok = send_http(srv.addr, "GET", "/health", &[], b"").await;
        assert_eq!(ok.status, 200);
        srv.stop().await;
    }

    #[tokio::test]
    async fn sanitized_errors_map_conflict_to_409_and_never_leak_internal_paths() {
        let conflict = ApiError::from_lab_error(LabError::IdempotencyConflict {
            task_id: "t-42".into(),
        })
        .into_response();
        assert_eq!(conflict.status(), StatusCode::CONFLICT);
        let conflict_bytes = axum::body::to_bytes(conflict.into_body(), 4096)
            .await
            .expect("read conflict body");
        let conflict_json: Value = serde_json::from_slice(&conflict_bytes).expect("json");
        assert_eq!(conflict_json["code"], "idempotency_conflict");

        let internal = ApiError::from_lab_error(LabError::Internal(
            "secret /tmp/sensitive-internal-path failed".into(),
        ))
        .into_response();
        assert_eq!(internal.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let internal_bytes = axum::body::to_bytes(internal.into_body(), 4096)
            .await
            .expect("read internal body");
        let internal_str = std::str::from_utf8(&internal_bytes).expect("utf8");
        assert!(internal_str.contains("internal_error"));
        assert!(!internal_str.contains("/tmp/sensitive-internal-path"));
    }

    #[tokio::test]
    async fn core_operational_routes_bounded_telemetry_and_retired_404s() {
        let srv = TestServer::spawn(loopback_cfg()).await;

        // Retired legacy routes all return 404 JSON + security headers
        for retired in [
            "/api/submit",
            "/api/cancel",
            "/api/rerun",
            "/api/publish",
            "/api/approve",
            "/api/pull",
        ] {
            let resp = send_http(
                srv.addr,
                "POST",
                retired,
                &[("Content-Type", "application/json")],
                b"{}",
            )
            .await;
            assert_eq!(resp.status, 404, "retired route {retired} must return 404");
            assert_eq!(resp.json()["code"], "not_found");
            resp.assert_security_headers();
        }

        // Watchdog
        let wd = send_http(srv.addr, "GET", "/api/watchdog", &[], b"").await;
        assert_eq!(wd.status, 200);
        assert_eq!(wd.json()["self_ok"], true);
        assert_eq!(wd.json()["checks"][0]["status"], "pass");

        // Gate valid & unknown
        let gate_ok = send_http(
            srv.addr,
            "POST",
            "/api/gate",
            &[("Content-Type", "application/json")],
            br#"{"kind":"PreFlight","inputs":["smoke"]}"#,
        )
        .await;
        assert_eq!(gate_ok.status, 200);
        assert!(matches!(
            gate_ok.json()["verdict"].as_str(),
            Some("pass" | "warn" | "block")
        ));

        let gate_bad = send_http(
            srv.addr,
            "POST",
            "/api/gate",
            &[("Content-Type", "application/json")],
            br#"{"kind":"NotAGate","inputs":[]}"#,
        )
        .await;
        assert_eq!(gate_bad.status, 400);
        assert_eq!(gate_bad.json()["code"], "invalid_gate_kind");

        // Deploy x2 + Rollback + Incident
        for idx in 1..=2 {
            let body = json!({
                "release_id": format!("rel-{idx}"),
                "version": format!("0.5.{idx}"),
                "config_version": "cfg-1",
                "target": "shadow",
                "shadow": true,
                "window_start": 1_704_067_200_000_000_u64,
                "window_end": 1_704_153_600_000_000_u64,
            });
            let dep = send_http(
                srv.addr,
                "POST",
                "/api/deploy",
                &[("Content-Type", "application/json")],
                body.to_string().as_bytes(),
            )
            .await;
            assert_eq!(dep.status, 200);
            assert_eq!(dep.json()["release_id"], format!("rel-{idx}"));
        }

        let rb = send_http(
            srv.addr,
            "POST",
            "/api/rollback",
            &[("Content-Type", "application/json")],
            br#"{"release_id":"rel-1"}"#,
        )
        .await;
        assert_eq!(rb.status, 200);
        assert_eq!(rb.json()["version"], "rollback");

        let rb_missing = send_http(
            srv.addr,
            "POST",
            "/api/rollback",
            &[("Content-Type", "application/json")],
            br#"{"release_id":"does-not-exist"}"#,
        )
        .await;
        assert_eq!(rb_missing.status, 404);
        assert_eq!(rb_missing.json()["code"], "not_found");

        let inc = send_http(
            srv.addr,
            "POST",
            "/api/incident",
            &[("Content-Type", "application/json")],
            br#"{"protocol_id":"p-1","trigger":"drill","disposition":"Degrade","steps":["s1"]}"#,
        )
        .await;
        assert_eq!(inc.status, 200);
        assert!(inc.json()["archive_id"].as_u64().expect("archive_id") > 0);

        // Bounded telemetry (3 events exist: 2 deploys + 1 rollback)
        let tel = send_http(srv.addr, "GET", "/api/telemetry?limit=2", &[], b"").await;
        assert_eq!(tel.status, 200);
        let tel_j = tel.json();
        assert_eq!(tel_j["limit"], 2);
        assert_eq!(tel_j["total_available"], 3);
        assert_eq!(tel_j["truncated"], true);
        assert_eq!(tel_j["events"].as_array().expect("events").len(), 2);
        assert_eq!(tel_j["events"][0]["kind"], "throughput");

        // Out-of-range telemetry limits -> 400
        for bad_q in ["/api/telemetry?limit=0", "/api/telemetry?limit=1001"] {
            let bad = send_http(srv.addr, "GET", bad_q, &[], b"").await;
            assert_eq!(bad.status, 400);
            assert_eq!(bad.json()["code"], "invalid_query");
        }

        // Unconfigured warehouse -> 503
        let no_wh = send_http(srv.addr, "GET", "/api/warehouse/summary", &[], b"").await;
        assert_eq!(no_wh.status, 503);
        assert_eq!(no_wh.json()["code"], "warehouse_not_configured");

        // Unconfigured audit WAL -> 200 configured=false, ok=true
        let no_wal = send_http(srv.addr, "POST", "/api/audit/verify", &[], b"").await;
        assert_eq!(no_wal.status, 200);
        assert_eq!(no_wal.json()["configured"], false);
        assert_eq!(no_wal.json()["ok"], true);

        // Reject arbitrary payload fields on /api/audit/verify
        let bad_wal = send_http(
            srv.addr,
            "POST",
            "/api/audit/verify",
            &[("Content-Type", "application/json")],
            br#"{"path":"/etc/passwd"}"#,
        )
        .await;
        assert_eq!(bad_wal.status, 400);
        assert_eq!(bad_wal.json()["code"], "invalid_json");

        srv.stop().await;
    }

    #[tokio::test]
    async fn readonly_warehouse_routes_serve_persisted_fixture() {
        let dir = tempfile::tempdir().expect("tempdir");
        let wh_cfg = DeclarativeWarehouseConfig {
            store_dir: dir.path().to_path_buf(),
            asset_class: "cn_stock".to_string(),
            ..DeclarativeWarehouseConfig::default()
        };
        let rw = DeclarativeFactorWarehouse::new(wh_cfg).expect("create rw warehouse");
        let reserved = rw
            .reserve(&DeclarativeCandidateInput {
                name: "mom_5d".into(),
                expression: "ts_mean(1d:close, 5) / 1d:close - 1.0".into(),
                universe: Some("all_a".into()),
                direction: "long".into(),
                role: FactorRole::Alpha,
                tags: vec!["momentum".into()],
                market: "cn".into(),
                supersedes: None,
                revision_reason: None,
                truncation_max_diff: Some(0.0),
                paper_vs_live_gap: None,
                max_peer_corr: None,
                pillar: Some("momentum".into()),
                hypothesis: Some("short-horizon mean reversion".into()),
            })
            .expect("reserve synthetic factor");

        let mut cfg = loopback_cfg();
        cfg.warehouse = Some(crate::config::WarehouseConfig {
            root: dir.path().to_path_buf(),
            asset_class: "cn_stock".to_string(),
        });
        let srv = TestServer::spawn(cfg).await;

        let health = send_http(srv.addr, "GET", "/health", &[], b"").await;
        assert_eq!(health.status, 200);
        assert_eq!(health.json()["warehouse_configured"], true);

        let sum = send_http(srv.addr, "GET", "/api/warehouse/summary", &[], b"").await;
        assert_eq!(sum.status, 200);
        assert_eq!(sum.json()["total_releases"], 1);
        assert_eq!(sum.json()["asset_class"], "cn_stock");

        let page = send_http(
            srv.addr,
            "GET",
            "/api/warehouse/factors?role=alpha&limit=10",
            &[],
            b"",
        )
        .await;
        assert_eq!(page.status, 200);
        assert_eq!(page.json()["records"].as_array().expect("records").len(), 1);

        let item = send_http(
            srv.addr,
            "GET",
            &format!("/api/warehouse/factors/{}", reserved.release_id),
            &[],
            b"",
        )
        .await;
        assert_eq!(item.status, 200);
        assert_eq!(item.json()["release_id"], reserved.release_id);

        let missing = send_http(
            srv.addr,
            "GET",
            "/api/warehouse/factors/no-such-release",
            &[],
            b"",
        )
        .await;
        assert_eq!(missing.status, 404);
        assert_eq!(missing.json()["code"], "factor_not_found");

        srv.stop().await;
    }

    #[tokio::test]
    async fn audit_wal_verify_succeeds_intact_and_fails_closed_409_on_tamper() {
        let dir = tempfile::tempdir().expect("tempdir");
        let wal_path: PathBuf = dir.path().join("server_audit.wal");
        let mut cfg = loopback_cfg();
        cfg.audit_wal_path = Some(wal_path.clone());
        cfg.request_timeout = Duration::from_secs(10);
        let srv = TestServer::spawn(cfg).await;

        // Trigger a durable audit write via /api/incident
        let inc = send_http(
            srv.addr,
            "POST",
            "/api/incident",
            &[("Content-Type", "application/json")],
            br#"{"protocol_id":"wal-inc-1","trigger":"test","disposition":"Continue","steps":[]}"#,
        )
        .await;
        assert_eq!(inc.status, 200);

        // Verify intact WAL chain via POST /api/audit/verify
        let ok = send_http(
            srv.addr,
            "POST",
            "/api/audit/verify",
            &[("Content-Type", "application/json")],
            b"{}",
        )
        .await;
        assert_eq!(ok.status, 200);
        let ok_j = ok.json();
        assert_eq!(ok_j["configured"], true);
        assert_eq!(ok_j["ok"], true);
        assert!(ok_j["valid_frames"].as_u64().expect("valid_frames") >= 1);
        assert_eq!(ok_j["head_hash"].as_str().expect("head_hash").len(), 64);

        // Tamper one payload byte on disk and verify fail-closed 409 Conflict
        let mut raw = std::fs::read(&wal_path).expect("read wal bytes");
        assert!(raw.len() > 80, "WAL must contain at least one frame");
        let target_idx = raw.len() - 40;
        raw[target_idx] ^= 0xFF;
        std::fs::write(&wal_path, &raw).expect("write tampered wal");

        let tampered = send_http(srv.addr, "POST", "/api/audit/verify", &[], b"").await;
        assert_eq!(tampered.status, 409);
        assert_eq!(tampered.json()["code"], "audit_wal_integrity_error");
        tampered.assert_security_headers();

        srv.stop().await;
    }

    #[tokio::test]
    async fn timeout_on_blocking_handler_retains_concurrency_permit_until_thread_completes() {
        let mut cfg = loopback_cfg();
        cfg.max_concurrent_requests = 1;
        cfg.request_timeout = Duration::from_millis(80);
        let srv = TestServer::spawn(cfg).await;

        // Hold the lab mutex on a separate OS thread to stall `/api/watchdog`'s `spawn_blocking` task.
        let (locked_tx, locked_rx) = std::sync::mpsc::channel::<()>();
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let lab_ref = Arc::clone(&srv.lab);
        let holder = std::thread::spawn(move || {
            let _guard = lab_ref.lock().expect("lock lab mutex in test");
            locked_tx.send(()).expect("signal locked");
            let _ = release_rx.recv();
        });
        locked_rx.recv().expect("wait until lab mutex held");

        // Request 1 hits the 80ms request_timeout -> 504 Gateway Timeout, while its
        // `spawn_blocking` OS thread remains blocked holding the sole concurrency permit.
        let timed_out = send_http(srv.addr, "GET", "/api/watchdog", &[], b"").await;
        assert_eq!(timed_out.status, 504);
        assert_eq!(timed_out.json()["code"], "request_timeout");
        timed_out.assert_security_headers();
        assert_eq!(
            srv.security.concurrency.available_permits(),
            0,
            "timed-out blocking handler must keep holding its semaphore permit until completion"
        );

        // Burst request 2 must be rejected immediately with 503 instead of bypassing admission.
        let burst = send_http(srv.addr, "GET", "/api/watchdog", &[], b"").await;
        assert_eq!(burst.status, 503);
        assert_eq!(burst.json()["code"], "server_busy");
        burst.assert_security_headers();

        // Release the lab mutex so the stalled `spawn_blocking` thread completes and drops its permit.
        release_tx.send(()).expect("release lab mutex");
        holder.join().expect("join holder thread");

        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while srv.security.concurrency.available_permits() == 0
            && std::time::Instant::now() < deadline
        {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(srv.security.concurrency.available_permits(), 1);

        // Subsequent request succeeds once the blocking thread has genuinely exited.
        let ok = send_http(srv.addr, "GET", "/api/watchdog", &[], b"").await;
        assert_eq!(ok.status, 200);
        assert_eq!(ok.json()["self_ok"], true);
        srv.stop().await;
    }
}
