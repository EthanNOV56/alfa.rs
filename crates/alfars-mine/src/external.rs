//! Crate-internal shared external HTTP client, bounded reader, L1 `SecretBytes`
//! credential loader, zeroized Bearer header builder, and OpenAI chat-completions
//! JSON envelope decoder shared across `llm` (v1) and `provider` (v2).

use std::io::Read;
use std::path::{Path, PathBuf};

use alfars_core::time::Timestamp;
use alfars_persistence::PersistenceError;
use alfars_persistence::fs::credential::{CredentialReadPolicy, SecretBytes, read_secret_bytes};
use serde::Deserialize;
use serde::de::DeserializeOwned;

use crate::grammar::{
    CandidateExpr, MineExternalCandidateDisposition, SourceKind, SourceProvenance,
};
use crate::records::MineExternalCandidateEvidence;

pub(crate) const SYSTEM_PROMPT: &str = "You generate quantitative factor expressions for alfars. Return one JSON object with exactly this shape: {\"candidates\":[{\"expression\":\"ts_mean(1d:close, 5)\",\"rationale\":\"optional text\"}],\"error\":null}. Use only the supplied fields and operators. Do not return Markdown, prose outside JSON, or any field other than candidates and error.";

pub(crate) const MAX_SECRET_BYTES: usize = 16_384;
pub(crate) const MAX_ENV_BYTES: usize = 1_048_576;

/// Unified crate-internal failure category mapped losslessly to both
/// `ExternalRuntimeError` (v1) and `ProviderError` (v2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BoundedReadError {
    Overflow,
    AllocFailed,
    ReadFailed,
    ExceededCap,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CredentialLoadError {
    Resource(&'static str),
    Invalid(&'static str),
}

/// Builds the single authoritative blocking HTTP client for external LLM requests.
///
/// Guarantees:
/// - Bounded connect timeout `min(Duration::from_micros(timeout_micros), 10s)`
/// - Explicit total timeout `Duration::from_micros(timeout_micros)`
/// - `reqwest::redirect::Policy::none()` (never follows 3xx redirects with Bearer auth)
/// - `reqwest::retry::never()` (never silently duplicates paid inference requests)
pub(crate) fn build_blocking_client(
    timeout_micros: u64,
) -> Result<reqwest::blocking::Client, &'static str> {
    let total_timeout = std::time::Duration::from_micros(timeout_micros);
    let connect_timeout = total_timeout.min(std::time::Duration::from_secs(10));
    reqwest::blocking::Client::builder()
        .connect_timeout(connect_timeout)
        .timeout(total_timeout)
        .redirect(reqwest::redirect::Policy::none())
        .retry(reqwest::retry::never())
        .build()
        .map_err(|_| "HTTP client construction failed")
}

/// Reads at most `cap` bytes from `reader`, probing `cap + 1` bytes via
/// `try_reserve_exact` + `Read::take` and rejecting oversize payloads *before*
/// any UTF-8 or JSON parsing.
pub(crate) fn read_bounded(reader: impl Read, cap: usize) -> Result<Vec<u8>, BoundedReadError> {
    let maximum = cap.checked_add(1).ok_or(BoundedReadError::Overflow)?;
    let max_u64 = u64::try_from(maximum).map_err(|_| BoundedReadError::Overflow)?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(maximum)
        .map_err(|_| BoundedReadError::AllocFailed)?;
    reader
        .take(max_u64)
        .read_to_end(&mut bytes)
        .map_err(|_| BoundedReadError::ReadFailed)?;
    if bytes.len() > cap {
        return Err(BoundedReadError::ExceededCap);
    }
    Ok(bytes)
}

/// Constructs a sensitive `Authorization: Bearer <secret>` HTTP header using a
/// zeroized L1 `SecretBytes::from_bytes` staging buffer scrubbed immediately on drop.
pub(crate) fn bearer_authorization_header(
    secret: &SecretBytes,
) -> Result<reqwest::header::HeaderValue, CredentialLoadError> {
    let total =
        7usize
            .checked_add(secret.as_slice().len())
            .ok_or(CredentialLoadError::Resource(
                "authorization allocation failed",
            ))?;
    let mut raw = Vec::new();
    raw.try_reserve_exact(total)
        .map_err(|_| CredentialLoadError::Resource("authorization allocation failed"))?;
    raw.extend_from_slice(b"Bearer ");
    raw.extend_from_slice(secret.as_slice());
    let staged = SecretBytes::from_bytes(raw);
    let mut value = reqwest::header::HeaderValue::from_bytes(staged.as_slice())
        .map_err(|_| CredentialLoadError::Invalid("credential is not header-safe"))?;
    value.set_sensitive(true);
    Ok(value)
}

/// Expands leading `~` / `~/` (and `~\` on Windows) using `HOME` (Unix) or
/// `USERPROFILE` falling back to `HOME` (Windows); rejects relative non-home paths.
pub(crate) fn expand_home_path(locator: &str) -> Result<PathBuf, &'static str> {
    let home_subpath = if locator == "~" {
        Some("")
    } else {
        #[cfg(windows)]
        {
            locator
                .strip_prefix("~/")
                .or_else(|| locator.strip_prefix("~\\"))
        }
        #[cfg(not(windows))]
        {
            locator.strip_prefix("~/")
        }
    };
    if let Some(subpath) = home_subpath {
        #[cfg(windows)]
        let root = std::env::var_os("USERPROFILE")
            .filter(|value| !value.is_empty())
            .or_else(|| std::env::var_os("HOME").filter(|value| !value.is_empty()));
        #[cfg(not(windows))]
        let root = std::env::var_os("HOME").filter(|value| !value.is_empty());
        let root = root.ok_or("credential home is unavailable")?;
        let mut path = PathBuf::from(root);
        if !subpath.is_empty() {
            path.push(subpath);
        }
        Ok(path)
    } else {
        let path = Path::new(locator);
        if !path.is_absolute() {
            return Err("credential path must be absolute or home-relative");
        }
        Ok(path.to_path_buf())
    }
}

/// Reads a private credential file strictly through L1
/// `alfars_persistence::fs::credential::read_secret_bytes`.
pub(crate) fn read_private_credential_file(
    path: &Path,
    max_bytes: usize,
) -> Result<SecretBytes, CredentialLoadError> {
    let policy = CredentialReadPolicy {
        max_bytes,
        allowed_unix_modes: &[0o400, 0o600],
        require_same_owner: true,
        reject_nul_bytes: true,
    };
    read_secret_bytes(path, &policy).map_err(|error| match error {
        PersistenceError::LimitExceeded(_) => {
            CredentialLoadError::Resource("bounded input exceeds cap")
        }
        _ => CredentialLoadError::Invalid("credential open, ownership, or mode rejected"),
    })
}

/// Trims ASCII whitespace from a v1 key file loaded via `read_private_credential_file`,
/// returning an owned zeroized `SecretBytes` buffer (rejects empty payloads).
pub(crate) fn load_trimmed_secret_file(locator: &str) -> Result<SecretBytes, CredentialLoadError> {
    #[cfg(not(any(unix, windows)))]
    {
        let _ = locator;
        Err(CredentialLoadError::Invalid(
            "external credential loader is unsupported on this platform",
        ))
    }
    #[cfg(any(unix, windows))]
    {
        let path = expand_home_path(locator).map_err(CredentialLoadError::Invalid)?;
        let raw = read_private_credential_file(&path, MAX_SECRET_BYTES)?;
        let bytes = raw.as_slice();
        let start = bytes.iter().position(|byte| !byte.is_ascii_whitespace());
        let end = bytes.iter().rposition(|byte| !byte.is_ascii_whitespace());
        let (Some(start), Some(end)) = (start, end) else {
            return Err(CredentialLoadError::Invalid("credential is empty"));
        };
        let len = end
            .checked_sub(start)
            .and_then(|span| span.checked_add(1))
            .ok_or(CredentialLoadError::Resource(
                "credential allocation failed",
            ))?;
        let mut secret = Vec::new();
        secret
            .try_reserve_exact(len)
            .map_err(|_| CredentialLoadError::Resource("credential allocation failed"))?;
        secret.extend_from_slice(&bytes[start..=end]);
        Ok(SecretBytes::from_bytes(secret))
    }
}

/// Validates a v2 credential value (trimmed non-empty, `<= MAX_SECRET_BYTES`, strictly
/// printable non-whitespace ASCII `b'!'..=b'~'`) and stores it in `SecretBytes::from_bytes`.
pub(crate) fn secret_from_printable_ascii(raw: &str) -> Result<SecretBytes, CredentialLoadError> {
    let value = raw.trim();
    if value.is_empty()
        || value.len() > MAX_SECRET_BYTES
        || !value.bytes().all(|byte| (b'!'..=b'~').contains(&byte))
    {
        return Err(CredentialLoadError::Invalid(
            "selected provider credential is empty, oversized or invalid",
        ));
    }
    let mut buf = Vec::new();
    buf.try_reserve_exact(value.len())
        .map_err(|_| CredentialLoadError::Resource("credential allocation failed"))?;
    buf.extend_from_slice(value.as_bytes());
    Ok(SecretBytes::from_bytes(buf))
}

pub(crate) struct DecodedChatCompletion<U> {
    pub(crate) id: String,
    pub(crate) model: String,
    pub(crate) finish_reason: String,
    pub(crate) usage: Option<U>,
    pub(crate) candidates: Vec<RawCandidateEntry>,
}

pub(crate) struct RawCandidateEntry {
    pub(crate) expression: String,
    pub(crate) rationale: Option<String>,
}

#[derive(Deserialize)]
struct OuterChatResponse<U> {
    id: String,
    model: String,
    choices: Vec<OuterChatChoice>,
    usage: Option<U>,
}

#[derive(Deserialize)]
struct OuterChatChoice {
    finish_reason: String,
    message: OuterChatMessage,
}

#[derive(Deserialize)]
struct OuterChatMessage {
    content: String,
}

#[derive(Deserialize)]
struct LenientCandidateEnvelope {
    candidates: Vec<LenientRawCandidate>,
    #[serde(default)]
    error: Option<String>,
}

#[derive(Deserialize)]
struct LenientRawCandidate {
    expression: String,
    #[serde(default)]
    rationale: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StrictCandidateEnvelope {
    candidates: Vec<StrictRawCandidate>,
    error: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StrictRawCandidate {
    expression: String,
    rationale: Option<String>,
}

/// Decodes an OpenAI-compatible chat-completions JSON body and its nested JSON candidate envelope.
pub(crate) fn decode_chat_completion<U: DeserializeOwned>(
    bytes: &[u8],
    expected_model: &str,
    max_candidates: u64,
    strict_inner_fields: bool,
) -> Result<DecodedChatCompletion<U>, &'static str> {
    let outer: OuterChatResponse<U> =
        serde_json::from_slice(bytes).map_err(|_| "external response JSON invalid")?;
    if outer.id.trim().is_empty()
        || outer.id.len() > 4096
        || outer.id.contains('\0')
        || outer.model != expected_model
        || outer.choices.len() != 1
        || outer.choices[0].finish_reason != "stop"
    {
        return Err("external response contract rejected");
    }
    let choice = &outer.choices[0];
    let (error, candidates) = if strict_inner_fields {
        let inner: StrictCandidateEnvelope = serde_json::from_str(&choice.message.content)
            .map_err(|_| "external candidate JSON invalid")?;
        let mapped = inner
            .candidates
            .into_iter()
            .map(|row| RawCandidateEntry {
                expression: row.expression,
                rationale: row.rationale,
            })
            .collect::<Vec<_>>();
        (inner.error, mapped)
    } else {
        let inner: LenientCandidateEnvelope = serde_json::from_str(&choice.message.content)
            .map_err(|_| "external candidate JSON invalid")?;
        let mapped = inner
            .candidates
            .into_iter()
            .map(|row| RawCandidateEntry {
                expression: row.expression,
                rationale: row.rationale,
            })
            .collect::<Vec<_>>();
        (inner.error, mapped)
    };
    let count = u64::try_from(candidates.len()).map_err(|_| "external candidate count overflow")?;
    if error.is_some() || candidates.is_empty() || count > max_candidates {
        return Err("external candidate envelope rejected");
    }
    Ok(DecodedChatCompletion {
        id: outer.id,
        model: outer.model,
        finish_reason: choice.finish_reason.clone(),
        usage: outer.usage,
        candidates,
    })
}

/// Shared conversion from accepted `MineExternalCandidateEvidence` rows into
/// `Vec<CandidateExpr>` with `SourceKind::ExternalModel` provenance and
/// `("source_ordinal", ordinal)` metadata.
pub(crate) fn accepted_candidates_to_exprs(
    candidates: &[MineExternalCandidateEvidence],
    provider_response_id: &str,
    returned_model: &str,
    prompt_hash: &str,
) -> Vec<CandidateExpr> {
    candidates
        .iter()
        .filter_map(|row| match &row.disposition {
            MineExternalCandidateDisposition::Accepted { .. } => Some(CandidateExpr {
                expression: row.expression.clone(),
                provenance: SourceProvenance {
                    source: SourceKind::ExternalModel,
                    request_id: provider_response_id.to_owned(),
                    model_version: Some(returned_model.to_owned()),
                    prompt_hash: Some(prompt_hash.to_owned()),
                    at: Timestamp::from_micros(0),
                },
                metadata: vec![("source_ordinal".into(), row.ordinal.to_string())],
            }),
            MineExternalCandidateDisposition::Rejected { .. } => None,
        })
        .collect()
}
