//! HTTP security & concurrency middleware stack (Depth 1 — depends strictly on `{config, error}`).
//!
//! Outer-to-inner execution order on every request:
//! 1. Defensive security response headers (`nosniff`, `no-store`, `DENY`) on all responses.
//! 2. Bounded concurrency gate (`Semaphore`) rejecting saturation immediately with `503`.
//! 3. Per-request timeout (`504` on expiry).
//! 4. RFC 9112 `Host` DNS-rebinding guard across all routes including `/health`.
//! 5. Constant-time L1 `SecretBytes` Bearer authentication on `/api/*` when configured.

use std::net::{IpAddr, Ipv6Addr, SocketAddr};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use alfars_core::codec::json::{JsonLimits, deserialize_json_bounded};
use alfars_persistence::fs::credential::SecretBytes;
use axum::{
    Router, async_trait,
    body::Bytes,
    extract::{FromRequest, Request, State},
    http::{HeaderName, HeaderValue, StatusCode, header},
    middleware::{self, Next},
    response::{IntoResponse, Response},
};
use serde::{Deserialize, de::DeserializeOwned};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use crate::config::{MAX_BODY_BYTES, MAX_JSON_DEPTH, is_valid_token_bytes};
use crate::error::ApiError;

static HEADER_X_CONTENT_TYPE_OPTIONS: HeaderName =
    HeaderName::from_static("x-content-type-options");
static HEADER_X_FRAME_OPTIONS: HeaderName = HeaderName::from_static("x-frame-options");

/// Shared immutable security & admission policy bound to the active listening socket.
pub(crate) struct SecurityState {
    pub(crate) bound_addr: SocketAddr,
    pub(crate) auth_token: Option<SecretBytes>,
    pub(crate) allowed_hosts: Vec<String>,
    pub(crate) concurrency: Arc<Semaphore>,
    pub(crate) request_timeout: Duration,
}

impl SecurityState {
    pub(crate) fn new(
        bound_addr: SocketAddr,
        auth_token: Option<SecretBytes>,
        allowed_hosts: Vec<String>,
        max_concurrent_requests: usize,
        request_timeout: Duration,
    ) -> Self {
        Self {
            bound_addr,
            auth_token,
            allowed_hosts,
            concurrency: Arc::new(Semaphore::new(max_concurrent_requests)),
            request_timeout,
        }
    }
}

/// Wrap `router` with the complete defense-in-depth middleware stack.
pub(crate) fn apply_security_layers(router: Router, state: Arc<SecurityState>) -> Router {
    router
        .layer(middleware::from_fn_with_state(
            Arc::clone(&state),
            bearer_auth_middleware,
        ))
        .layer(middleware::from_fn_with_state(
            Arc::clone(&state),
            host_guard_middleware,
        ))
        .layer(middleware::from_fn_with_state(
            state,
            admission_and_timeout_middleware,
        ))
        .layer(middleware::from_fn(security_headers_middleware))
}

async fn security_headers_middleware(req: Request, next: Next) -> Response {
    let mut resp = next.run(req).await;
    let headers = resp.headers_mut();
    headers.insert(
        HEADER_X_CONTENT_TYPE_OPTIONS.clone(),
        HeaderValue::from_static("nosniff"),
    );
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    headers.insert(
        HEADER_X_FRAME_OPTIONS.clone(),
        HeaderValue::from_static("DENY"),
    );
    resp
}

/// Request-scoped concurrency permit transferable into `tokio::task::spawn_blocking`.
///
/// Moving the underlying [`OwnedSemaphorePermit`] into the blocking OS thread ensures
/// that a request timeout (`504 Gateway Timeout`) does NOT release the concurrency slot
/// prematurely while the blocking task is still executing.
#[derive(Clone)]
pub(crate) struct RequestConcurrencyPermit(Arc<Mutex<Option<OwnedSemaphorePermit>>>);

impl RequestConcurrencyPermit {
    fn new(permit: OwnedSemaphorePermit) -> Self {
        Self(Arc::new(Mutex::new(Some(permit))))
    }

    pub(crate) fn take(&self) -> Option<OwnedSemaphorePermit> {
        self.0.lock().ok().and_then(|mut slot| slot.take())
    }
}

async fn admission_and_timeout_middleware(
    State(state): State<Arc<SecurityState>>,
    mut req: Request,
    next: Next,
) -> Response {
    let Ok(permit) = Arc::clone(&state.concurrency).try_acquire_owned() else {
        return ApiError::service_unavailable("server_busy", "server concurrency limit reached")
            .into_response();
    };
    let permit_holder = RequestConcurrencyPermit::new(permit);
    req.extensions_mut().insert(permit_holder.clone());
    let resp = match tokio::time::timeout(state.request_timeout, next.run(req)).await {
        Ok(resp) => resp,
        Err(_) => ApiError::gateway_timeout().into_response(),
    };
    // If no handler moved the permit into `spawn_blocking`, release it here when the
    // request completes or times out; if moved into `spawn_blocking`, `take()` returns `None`
    // and the blocking OS thread keeps holding the slot until it finishes.
    drop(permit_holder.take());
    resp
}

async fn host_guard_middleware(
    State(state): State<Arc<SecurityState>>,
    req: Request,
    next: Next,
) -> Response {
    let mut hosts = req.headers().get_all(header::HOST).iter();
    let Some(first) = hosts.next() else {
        return ApiError::bad_request("invalid_host_header", "missing Host header").into_response();
    };
    if hosts.next().is_some() {
        return ApiError::bad_request("invalid_host_header", "duplicate Host header")
            .into_response();
    }
    let raw = first.as_bytes();
    if raw.is_empty() || !raw.iter().all(|&b| matches!(b, 0x21..=0x7e)) {
        return ApiError::bad_request("invalid_host_header", "malformed Host header")
            .into_response();
    }
    let Ok(raw_str) = std::str::from_utf8(raw) else {
        return ApiError::bad_request("invalid_host_header", "malformed Host header")
            .into_response();
    };
    let Ok((host_part, opt_port)) = parse_host_authority(raw_str) else {
        return ApiError::bad_request("invalid_host_header", "malformed Host header")
            .into_response();
    };
    if !is_permitted_host(host_part, opt_port, state.bound_addr, &state.allowed_hosts) {
        return ApiError::forbidden("forbidden_host", "request Host header is not permitted")
            .into_response();
    }
    next.run(req).await
}

async fn bearer_auth_middleware(
    State(state): State<Arc<SecurityState>>,
    req: Request,
    next: Next,
) -> Response {
    let Some(expected) = state.auth_token.as_ref() else {
        return next.run(req).await;
    };
    if req.uri().path() == "/health" {
        return next.run(req).await;
    }

    let mut auth_headers = req.headers().get_all(header::AUTHORIZATION).iter();
    let Some(header_val) = auth_headers.next() else {
        return ApiError::unauthorized().into_response();
    };
    if auth_headers.next().is_some() {
        return ApiError::unauthorized().into_response();
    }
    let Some(candidate) = header_val.as_bytes().strip_prefix(b"Bearer ") else {
        return ApiError::unauthorized().into_response();
    };
    if !is_valid_token_bytes(candidate) || !constant_time_eq(candidate, expected.as_slice()) {
        return ApiError::unauthorized().into_response();
    }
    next.run(req).await
}

/// Branchless constant-time byte-slice comparison over the full length of both slices.
pub(crate) fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let mut diff = a.len() ^ b.len();
    let max_len = a.len().max(b.len());
    for i in 0..max_len {
        let ba = a.get(i).copied().unwrap_or(0);
        let bb = b.get(i).copied().unwrap_or(0);
        diff |= usize::from(ba ^ bb);
    }
    diff == 0
}

fn parse_host_authority(raw: &str) -> Result<(&str, Option<u16>), ()> {
    if let Some(after_open) = raw.strip_prefix('[') {
        let close_idx = after_open.find(']').ok_or(())?;
        let ipv6_str = &after_open[..close_idx];
        if ipv6_str.parse::<Ipv6Addr>().is_err() {
            return Err(());
        }
        let rest = &after_open[close_idx + 1..];
        if rest.is_empty() {
            return Ok((ipv6_str, None));
        }
        let port_str = rest.strip_prefix(':').ok_or(())?;
        let port = parse_strict_port(port_str)?;
        return Ok((ipv6_str, Some(port)));
    }
    if raw.contains('[') || raw.contains(']') {
        return Err(());
    }
    if let Some((host, port_str)) = raw.split_once(':') {
        if host.is_empty() || port_str.contains(':') {
            return Err(());
        }
        let port = parse_strict_port(port_str)?;
        Ok((host, Some(port)))
    } else {
        if raw.is_empty() {
            return Err(());
        }
        Ok((raw, None))
    }
}

fn parse_strict_port(raw: &str) -> Result<u16, ()> {
    if raw.is_empty() || !raw.bytes().all(|b| b.is_ascii_digit()) {
        return Err(());
    }
    raw.parse::<u16>().map_err(|_| ())
}

fn is_permitted_host(
    host: &str,
    opt_port: Option<u16>,
    bound_addr: SocketAddr,
    allowed_hosts: &[String],
) -> bool {
    if let Some(port) = opt_port
        && bound_addr.port() != 0
        && port != bound_addr.port()
    {
        return false;
    }

    let bound_ip = bound_addr.ip();
    if bound_ip.is_loopback() {
        return host.eq_ignore_ascii_case("localhost")
            || host.parse::<IpAddr>().ok() == Some(bound_ip);
    }

    if bound_ip.is_unspecified() {
        return host.parse::<IpAddr>().is_ok()
            || host.eq_ignore_ascii_case("localhost")
            || allowed_hosts.iter().any(|h| h.eq_ignore_ascii_case(host));
    }

    host.parse::<IpAddr>().ok() == Some(bound_ip)
        || allowed_hosts.iter().any(|h| h.eq_ignore_ascii_case(host))
}

/// Custom Axum extractor enforcing `Content-Type: application/json`, 64 KiB body cap,
/// and L0a `deserialize_json_bounded` (max depth 32 + strict duplicate-key rejection).
pub(crate) struct BoundedJson<T>(pub(crate) T);

#[async_trait]
impl<S: Send + Sync, T: DeserializeOwned> FromRequest<S> for BoundedJson<T> {
    type Rejection = ApiError;

    async fn from_request(req: Request, state: &S) -> Result<Self, Self::Rejection> {
        let Some(bytes) = read_json_bytes(req, state, false).await? else {
            return Err(ApiError::bad_request("invalid_json", "empty JSON body"));
        };
        deserialize_json_bounded::<T>(&bytes, JsonLimits::new(MAX_BODY_BYTES, MAX_JSON_DEPTH))
            .map(Self)
            .map_err(ApiError::from_json_error)
    }
}

/// Strict empty-object DTO used by routes that accept either an empty body or `{}`.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct EmptyObject {}

/// Read request body bytes enforcing `Content-Type: application/json` and bounded length.
pub(crate) async fn read_json_bytes<S: Send + Sync>(
    req: Request,
    state: &S,
    allow_empty: bool,
) -> Result<Option<Bytes>, ApiError> {
    let has_ct = req.headers().contains_key(header::CONTENT_TYPE);
    let is_json = req
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.split(';').next())
        .is_some_and(|media| media.trim().eq_ignore_ascii_case("application/json"));
    if !allow_empty && !is_json {
        return Err(ApiError::unsupported_media_type());
    }
    let bytes = Bytes::from_request(req, state).await.map_err(|rej| {
        if rej.status() == StatusCode::PAYLOAD_TOO_LARGE {
            ApiError::payload_too_large()
        } else {
            ApiError::bad_request("invalid_body", "failed to read request body")
        }
    })?;
    if allow_empty && bytes.iter().all(u8::is_ascii_whitespace) {
        return if has_ct && !is_json {
            Err(ApiError::unsupported_media_type())
        } else {
            Ok(None)
        };
    }
    if !is_json {
        return Err(ApiError::unsupported_media_type());
    }
    Ok(Some(bytes))
}
