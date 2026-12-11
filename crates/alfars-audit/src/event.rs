//! Signed audit event chain, structured payload validation, and sink trait (ADR-017).

use alfars_contracts::governance::artifact_closure::PromotionBinding;
use alfars_core::codec::json::{JsonLimits, parse_json_bounded};
use alfars_core::time::Timestamp;
use serde::{Deserialize, Serialize};

use crate::error::AuditError;

/// Internal cap on `AuditPayload::Structured::schema` byte length.
const MAX_STRUCTURED_SCHEMA_BYTES: usize = 256;
/// Internal cap on `AuditPayload::Structured::payload_json` byte length (1 MiB).
const MAX_STRUCTURED_PAYLOAD_BYTES: usize = 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct EventId(pub u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SignatureId(pub u64);

/// Opaque signing capability handle controlling whether an [`crate::AuditEngine`]
/// signs appended events or rejects them fail-closed with [`AuditError::UnsignedEvent`].
#[derive(Debug, Clone)]
pub struct SignerHandle {
    enabled: bool,
}

impl SignerHandle {
    /// Creates an enabled signer handle.
    #[allow(
        clippy::new_without_default,
        reason = "callers must explicitly choose SignerHandle::new() or SignerHandle::disabled()"
    )]
    #[must_use]
    pub fn new() -> Self {
        Self { enabled: true }
    }

    /// Creates a disabled signer handle that causes all appends to fail closed with
    /// [`AuditError::UnsignedEvent`].
    #[must_use]
    pub fn disabled() -> Self {
        Self { enabled: false }
    }

    /// Crate-internal check used by `engine` during construction.
    #[must_use]
    pub(crate) fn enabled(&self) -> bool {
        self.enabled
    }
}

/// Authoritative L3 audit event categories (5 live variants).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum AuditEventKind {
    ParamChange,
    IncidentReview,
    DataConfigChange,
    ResearchCoordination,
    ArtifactPromotion,
}

/// Authoritative L3 audit event payloads (3 live variants).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum AuditPayload {
    /// Free-form operational/ritual event label (e.g. `"paper:run:..."`, `"release:..."`).
    Other(String),
    /// Immutable L0b closure promotion binding validated by `PromotionBinding::validate`.
    ArtifactPromotion(PromotionBinding),
    /// Domain-neutral structured JSON event carrying a versioned schema identifier
    /// and canonical bounded JSON text (e.g. distributed research coordination).
    Structured {
        schema: String,
        payload_json: String,
    },
}

/// Immutable signed entry in the append-only audit chain.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SignedAuditEvent {
    pub event_id: EventId,
    pub kind: AuditEventKind,
    pub at: Timestamp,
    pub actor: String,
    pub payload: AuditPayload,
    pub signature: SignatureId,
    pub prev: Option<EventId>,
}

/// Minimal fact-writing sink shared by module consumers (e.g. `alfars-lab::paper`).
pub trait AuditSink {
    fn append(
        &mut self,
        kind: &AuditEventKind,
        actor: &str,
        payload: &AuditPayload,
    ) -> Result<SignedAuditEvent, AuditError>;
}

/// Validate canonical non-empty UTF-8 actor identity (no leading/trailing whitespace, no NUL).
pub(crate) fn validate_actor(actor: &str) -> Result<(), AuditError> {
    if actor.is_empty() || actor.trim() != actor || actor.contains('\0') {
        return Err(AuditError::ValidationFailed);
    }
    Ok(())
}

/// Validate payload domain invariants prior to signing or WAL serialization/deserialization.
pub(crate) fn validate_payload(payload: &AuditPayload) -> Result<(), AuditError> {
    match payload {
        AuditPayload::Other(_) => Ok(()),
        AuditPayload::ArtifactPromotion(binding) => {
            binding.validate().map_err(|_| AuditError::ValidationFailed)
        }
        AuditPayload::Structured {
            schema,
            payload_json,
        } => {
            if schema.is_empty()
                || schema.trim() != schema
                || schema.len() > MAX_STRUCTURED_SCHEMA_BYTES
                || schema.contains('\0')
                || schema.chars().any(char::is_control)
            {
                return Err(AuditError::ValidationFailed);
            }
            if payload_json.is_empty()
                || payload_json.trim() != payload_json
                || payload_json.len() > MAX_STRUCTURED_PAYLOAD_BYTES
            {
                return Err(AuditError::ValidationFailed);
            }
            let limits =
                JsonLimits::new(MAX_STRUCTURED_PAYLOAD_BYTES, JsonLimits::DEFAULT_MAX_DEPTH);
            parse_json_bounded(payload_json.as_bytes(), limits)
                .map(|_| ())
                .map_err(|_| AuditError::ValidationFailed)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_actor_enforces_canonical_nonempty_utf8() {
        assert!(validate_actor("lab").is_ok());
        assert!(validate_actor("distributed-coordinator").is_ok());
        assert_eq!(validate_actor(""), Err(AuditError::ValidationFailed));
        assert_eq!(validate_actor("  "), Err(AuditError::ValidationFailed));
        assert_eq!(validate_actor(" lab"), Err(AuditError::ValidationFailed));
        assert_eq!(validate_actor("lab "), Err(AuditError::ValidationFailed));
        assert_eq!(
            validate_actor("lab\0bad"),
            Err(AuditError::ValidationFailed)
        );
    }

    #[test]
    fn validate_structured_payload_enforces_schema_and_bounded_json() {
        let valid = AuditPayload::Structured {
            schema: "alfars.test.v1".into(),
            payload_json: r#"{"k":"v","n":1}"#.into(),
        };
        assert!(validate_payload(&valid).is_ok());

        for bad in [
            AuditPayload::Structured {
                schema: String::new(),
                payload_json: "{}".into(),
            },
            AuditPayload::Structured {
                schema: " alfars.test.v1".into(),
                payload_json: "{}".into(),
            },
            AuditPayload::Structured {
                schema: "a".repeat(MAX_STRUCTURED_SCHEMA_BYTES + 1),
                payload_json: "{}".into(),
            },
            AuditPayload::Structured {
                schema: "alfars.test\0v1".into(),
                payload_json: "{}".into(),
            },
            AuditPayload::Structured {
                schema: "alfars.test\nv1".into(),
                payload_json: "{}".into(),
            },
            AuditPayload::Structured {
                schema: "alfars.test.v1".into(),
                payload_json: String::new(),
            },
            AuditPayload::Structured {
                schema: "alfars.test.v1".into(),
                payload_json: " {} ".into(),
            },
            AuditPayload::Structured {
                schema: "alfars.test.v1".into(),
                payload_json: "{not-json".into(),
            },
            AuditPayload::Structured {
                schema: "alfars.test.v1".into(),
                payload_json: r#"{"dup":1,"dup":2}"#.into(),
            },
        ] {
            assert_eq!(
                validate_payload(&bad),
                Err(AuditError::ValidationFailed),
                "expected ValidationFailed for {bad:?}"
            );
        }
    }
}
