//! Structured, sanitized HTTP JSON error envelope and domain error mapping (Depth 0 leaf).
//!
//! Guarantees `Content-Type: application/json` with exact `{ "code", "message" }` shape
//! across every failure status and prevents leaking internal `Debug` strings or filesystem
//! paths in `500` responses.

use std::fmt::Display;

use alfars_audit::AuditError;
use alfars_core::codec::json::JsonError;
use alfars_lab::LabError;
use alfars_lab::governance::declarative_warehouse::DeclarativeWarehouseError;
use axum::{
    Json,
    http::{HeaderValue, StatusCode, header},
    response::{IntoResponse, Response},
};
use serde::Serialize;

#[derive(Serialize)]
struct ErrorBody {
    code: &'static str,
    message: String,
}

/// Sanitized HTTP error response carrying a stable snake_case wire code.
#[derive(Debug)]
pub(crate) struct ApiError {
    status: StatusCode,
    code: &'static str,
    message: String,
    www_authenticate: Option<&'static str>,
}

impl ApiError {
    pub(crate) fn bad_request(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            code,
            message: message.into(),
            www_authenticate: None,
        }
    }

    pub(crate) fn unauthorized() -> Self {
        Self {
            status: StatusCode::UNAUTHORIZED,
            code: "unauthorized",
            message: "valid bearer token required".into(),
            www_authenticate: Some("Bearer"),
        }
    }

    pub(crate) fn forbidden(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::FORBIDDEN,
            code,
            message: message.into(),
            www_authenticate: None,
        }
    }

    pub(crate) fn not_found(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::NOT_FOUND,
            code,
            message: message.into(),
            www_authenticate: None,
        }
    }

    pub(crate) fn conflict(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::CONFLICT,
            code,
            message: message.into(),
            www_authenticate: None,
        }
    }

    pub(crate) fn payload_too_large() -> Self {
        Self {
            status: StatusCode::PAYLOAD_TOO_LARGE,
            code: "payload_too_large",
            message: "request body exceeds maximum allowed size".into(),
            www_authenticate: None,
        }
    }

    pub(crate) fn unsupported_media_type() -> Self {
        Self {
            status: StatusCode::UNSUPPORTED_MEDIA_TYPE,
            code: "unsupported_media_type",
            message: "Content-Type must be application/json".into(),
            www_authenticate: None,
        }
    }

    pub(crate) fn too_many_requests(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::TOO_MANY_REQUESTS,
            code,
            message: message.into(),
            www_authenticate: None,
        }
    }

    pub(crate) fn service_unavailable(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::SERVICE_UNAVAILABLE,
            code,
            message: message.into(),
            www_authenticate: None,
        }
    }

    pub(crate) fn gateway_timeout() -> Self {
        Self {
            status: StatusCode::GATEWAY_TIMEOUT,
            code: "request_timeout",
            message: "request exceeded server timeout".into(),
            www_authenticate: None,
        }
    }

    /// Log full detail server-side and emit a strictly sanitized `500` client response.
    pub(crate) fn internal(context: &'static str, detail: impl Display) -> Self {
        tracing::error!(context, error = %detail, "internal server error");
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            code: "internal_error",
            message: "internal server error".into(),
            www_authenticate: None,
        }
    }

    pub(crate) fn from_lab_error(error: LabError) -> Self {
        match error {
            LabError::GateBlocked { reason } => Self::bad_request("gate_blocked", reason),
            LabError::Lookahead { detail } => Self::bad_request("lookahead_violation", detail),
            LabError::Universe { detail } => Self::bad_request("invalid_universe", detail),
            LabError::UnsupportedFormat { found } => {
                Self::bad_request("unsupported_format", format!("unsupported format: {found}"))
            }
            LabError::TaskNotFound => Self::not_found("not_found", "requested resource not found"),
            LabError::IdempotencyConflict { .. } => {
                Self::conflict("idempotency_conflict", "idempotency conflict")
            }
            LabError::ResourceLimit { .. } => {
                Self::too_many_requests("resource_limit", "resource limit exceeded")
            }
            other => Self::internal("lab_error", other),
        }
    }

    pub(crate) fn from_warehouse_error(error: DeclarativeWarehouseError) -> Self {
        match error {
            DeclarativeWarehouseError::InvalidInput(msg)
            | DeclarativeWarehouseError::Lookahead(msg) => {
                Self::bad_request("invalid_warehouse_query", msg)
            }
            DeclarativeWarehouseError::NotFound(_) => {
                Self::not_found("factor_not_found", "factor not found")
            }
            DeclarativeWarehouseError::ReadOnlyViolation(_) => {
                Self::forbidden("warehouse_read_only", "warehouse is read-only")
            }
            DeclarativeWarehouseError::Storage(msg) => {
                tracing::error!(error = %msg, "warehouse storage error");
                Self {
                    status: StatusCode::INTERNAL_SERVER_ERROR,
                    code: "warehouse_storage_error",
                    message: "warehouse storage unavailable".into(),
                    www_authenticate: None,
                }
            }
        }
    }

    pub(crate) fn from_audit_verify_error(error: AuditError) -> Self {
        match error {
            AuditError::StorageUnavailable(_)
            | AuditError::ValidationFailed
            | AuditError::UnsignedEvent => {
                tracing::error!(error = %error, "audit WAL integrity verification failed");
                Self::conflict(
                    "audit_wal_integrity_error",
                    "audit WAL integrity verification failed",
                )
            }
            AuditError::Internal(detail) => Self::internal("audit_verify", detail),
        }
    }

    pub(crate) fn from_json_error(error: JsonError) -> Self {
        match error {
            JsonError::InputTooLarge { .. } => Self::payload_too_large(),
            JsonError::DepthLimitExceeded { .. } => Self::bad_request(
                "json_depth_exceeded",
                "JSON nesting depth exceeds maximum allowed",
            ),
            JsonError::DuplicateKey { .. } => Self::bad_request(
                "duplicate_json_key",
                "duplicate JSON object key is not permitted",
            ),
            JsonError::InvalidJson(_) => {
                Self::bad_request("invalid_json", "request body is not valid JSON")
            }
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let mut resp = (
            self.status,
            Json(ErrorBody {
                code: self.code,
                message: self.message,
            }),
        )
            .into_response();
        if let Some(challenge) = self.www_authenticate {
            resp.headers_mut().insert(
                header::WWW_AUTHENTICATE,
                HeaderValue::from_static(challenge),
            );
        }
        resp
    }
}
