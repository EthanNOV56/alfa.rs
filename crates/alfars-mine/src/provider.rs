//! Named, versioned provider requests (v2 protocol) for the durable local mining
//! workflow over TOML profiles, L1-secured `.env` credentials, and 3-state CAS
//! checkpoints (`Running -> Received -> Completed`).

use std::collections::BTreeMap;
use std::io::Read;
use std::path::Path;

use alfars_expr::OperatorRegistry;
use alfars_persistence::PersistenceError;
use alfars_persistence::fs::credential::SecretBytes;
use alfars_persistence::fs::read_regular_nofollow_bounded;
use serde::{Deserialize, Serialize};

pub use crate::error::ProviderError;
#[cfg(test)]
use crate::external::read_bounded;
use crate::external::{
    CredentialLoadError, MAX_ENV_BYTES, SYSTEM_PROMPT, accepted_candidates_to_exprs,
    bearer_authorization_header, build_blocking_client, decode_chat_completion,
    read_private_credential_file, secret_from_printable_ascii,
};
use crate::grammar::{
    CandidateExpr, MAX_MINE_EXPR_DEPTH, MineExternalCandidateDisposition, classify_candidate,
};
use crate::hash::{
    format_date_range_iso, is_valid_digest, sha256_domain_bytes, sha256_domain_json,
};
use crate::records::{
    MineExternalCandidateEvidence, MineRunRequest, MineRunSourceDecl, mine_task_allocation_plan,
};

const FORMAT: u16 = 2;
const MAX_RESPONSE_BYTES: u64 = 1_048_576;
const MAX_CONFIG_BYTES: usize = 4_194_304;
const MAX_CHECKPOINT_BYTES: usize = 16 * MAX_RESPONSE_BYTES as usize + 65_536;

fn map_credential_error(error: CredentialLoadError) -> ProviderError {
    match error {
        CredentialLoadError::Resource(detail) => ProviderError::Resource(detail),
        CredentialLoadError::Invalid(detail) => ProviderError::Invalid(detail),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MineProviderTransport {
    #[serde(rename = "openai_json")]
    OpenAiJson,
    #[serde(rename = "deepseek_json")]
    DeepSeekJson,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MineProviderThinking {
    Enabled,
    Disabled,
}

/// Named TOML profile selector for External LLM v2 providers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MineProviderSelection {
    pub config_path: String,
    pub profile_name: String,
}

impl MineProviderSelection {
    /// Validates non-empty trimmed `config_path` and `profile_name`, then loads and validates
    /// the selected [`MineProviderProfileV2`] via [`MineProviderProfileV2::from_config_file`].
    pub fn load_profile(&self) -> Result<MineProviderProfileV2, ProviderError> {
        if self.config_path.trim().is_empty() || self.profile_name.trim().is_empty() {
            return Err(ProviderError::Invalid(
                "invalid provider configuration selection",
            ));
        }
        MineProviderProfileV2::from_config_file(Path::new(&self.config_path), &self.profile_name)
    }
}

/// A frozen credential reference and request declaration, never a secret.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MineProviderProfileV2 {
    pub format_version: u16,
    pub name: String,
    pub transport: MineProviderTransport,
    pub endpoint: String,
    pub model: String,
    pub expected_returned_model: String,
    pub api_key_env: String,
    pub request_template: String,
    pub max_candidates: u64,
    pub timeout_micros: u64,
    pub temperature: Option<f64>,
    pub max_tokens: u64,
    pub max_response_bytes: u64,
    pub max_requests: u64,
    pub thinking: Option<MineProviderThinking>,
    pub reasoning_effort: Option<String>,
}

#[derive(Deserialize)]
struct ProviderConfigFile {
    mine: Option<ProviderConfigDomain>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ProviderConfigDomain {
    #[serde(default)]
    providers: BTreeMap<String, ProviderConfigEntry>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ProviderConfigEntry {
    transport: MineProviderTransport,
    endpoint: String,
    model: String,
    expected_returned_model: String,
    api_key_env: String,
    request_template: String,
    max_candidates: u64,
    timeout_micros: u64,
    temperature: Option<f64>,
    max_tokens: u64,
    max_response_bytes: u64,
    max_requests: u64,
    thinking: Option<MineProviderThinking>,
    reasoning_effort: Option<String>,
}

impl MineProviderProfileV2 {
    pub fn from_config_file(path: &Path, name: &str) -> Result<Self, ProviderError> {
        let bytes =
            read_regular_nofollow_bounded(path, MAX_CONFIG_BYTES).map_err(|error| match error {
                PersistenceError::LimitExceeded(_) => {
                    ProviderError::Resource("provider bounded input exceeds cap")
                }
                _ => ProviderError::Invalid("provider configuration cannot be opened"),
            })?;
        let text = std::str::from_utf8(&bytes)
            .map_err(|_| ProviderError::Invalid("provider configuration must be UTF-8"))?;
        Self::from_toml(text, name)
    }

    /// Other configuration domains belong to their respective subsystems.
    pub fn from_toml(text: &str, name: &str) -> Result<Self, ProviderError> {
        if text.len() > MAX_CONFIG_BYTES || !profile_name_valid(name) {
            return Err(ProviderError::Invalid(
                "invalid provider configuration selection",
            ));
        }
        // Never include parser diagnostics: TOML may contain other credentials.
        let config: ProviderConfigFile = toml::from_str(text)
            .map_err(|_| ProviderError::Invalid("invalid named provider configuration"))?;
        let mut domain = config.mine.ok_or(ProviderError::Invalid(
            "named provider configuration is missing",
        ))?;
        if domain.providers.len() > 64 {
            return Err(ProviderError::Resource("too many named provider profiles"));
        }
        let entry = domain.providers.remove(name).ok_or(ProviderError::Invalid(
            "selected provider profile does not exist",
        ))?;
        let profile = Self {
            format_version: FORMAT,
            name: name.into(),
            transport: entry.transport,
            endpoint: entry.endpoint,
            model: entry.model,
            expected_returned_model: entry.expected_returned_model,
            api_key_env: entry.api_key_env,
            request_template: entry.request_template,
            max_candidates: entry.max_candidates,
            timeout_micros: entry.timeout_micros,
            temperature: entry.temperature,
            max_tokens: entry.max_tokens,
            max_response_bytes: entry.max_response_bytes,
            max_requests: entry.max_requests,
            thinking: entry.thinking,
            reasoning_effort: entry.reasoning_effort,
        };
        profile.validate()?;
        Ok(profile)
    }

    pub fn validate(&self) -> Result<(), ProviderError> {
        let endpoint = reqwest::Url::parse(&self.endpoint).ok();
        let temperature_valid = self
            .temperature
            .is_some_and(|value| value.is_finite() && (0.0..=2.0).contains(&value));
        let options_valid = match self.transport {
            MineProviderTransport::OpenAiJson => {
                temperature_valid && self.thinking.is_none() && self.reasoning_effort.is_none()
            }
            MineProviderTransport::DeepSeekJson => match self.thinking {
                Some(MineProviderThinking::Disabled) => {
                    temperature_valid && self.reasoning_effort.is_none()
                }
                Some(MineProviderThinking::Enabled) => {
                    self.temperature.is_none()
                        && matches!(
                            self.reasoning_effort.as_deref(),
                            Some("low" | "high" | "max")
                        )
                }
                None => false,
            },
        };
        if self.format_version != FORMAT
            || !profile_name_valid(&self.name)
            || !bounded_text(&self.model, 128)
            || !bounded_text(&self.expected_returned_model, 128)
            || !environment_name_valid(&self.api_key_env)
            || !bounded_text(&self.request_template, 16_384)
            || !(1..=16).contains(&self.max_candidates)
            || self.timeout_micros == 0
            || self.max_tokens == 0
            || (self.transport == MineProviderTransport::DeepSeekJson && self.max_tokens > 393_216)
            || !(1..=MAX_RESPONSE_BYTES).contains(&self.max_response_bytes)
            || self.max_requests != 1
            || !options_valid
            || self.endpoint.len() > 4096
            || endpoint.as_ref().is_none_or(|url| {
                url.scheme() != "https"
                    || url.host_str().is_none()
                    || !url.username().is_empty()
                    || url.password().is_some()
                    || url.query().is_some()
                    || url.fragment().is_some()
                    || !url.path().ends_with("/chat/completions")
            })
        {
            return Err(ProviderError::Invalid(
                "invalid provider profile or unsupported request options",
            ));
        }
        Ok(())
    }

    pub fn deterministic_fingerprint(&self) -> Result<String, ProviderError> {
        self.validate()?;
        fingerprint_value(b"alfars.mine.provider-profile.v2\0", self)
    }
}

fn profile_name_valid(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 64
        && value.bytes().all(|byte| {
            byte.is_ascii_lowercase() || byte.is_ascii_digit() || matches!(byte, b'_' | b'-')
        })
}

fn environment_name_valid(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 128
        && value.bytes().enumerate().all(|(index, byte)| {
            byte.is_ascii_alphabetic() || byte == b'_' || (index > 0 && byte.is_ascii_digit())
        })
}

fn bounded_text(value: &str, maximum: usize) -> bool {
    !value.trim().is_empty() && value.len() <= maximum && !value.contains('\0')
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MineProviderRequestPlanV2 {
    pub format_version: u16,
    pub profile: MineProviderProfileV2,
    pub profile_fingerprint: String,
    pub request_fingerprint: String,
    pub prompt_hash: String,
    pub request_body_fingerprint: String,
    pub planned_peak_bytes: u64,
}

#[derive(Debug, Clone)]
pub struct PreparedProviderRequestV2 {
    pub plan: MineProviderRequestPlanV2,
    body: Vec<u8>,
}

impl PreparedProviderRequestV2 {
    pub fn checkpoint_key(&self, owner: &str) -> Result<String, ProviderError> {
        if !bounded_text(owner, 4096) {
            return Err(ProviderError::Invalid("invalid provider execution owner"));
        }
        Ok(format!(
            "mine.provider.v2.{}",
            fingerprint_value(b"alfars.mine.provider-owner.v2\0", &(owner, &self.plan))?
        ))
    }

    #[must_use]
    pub fn planned_peak_bytes(&self) -> u64 {
        self.plan.planned_peak_bytes
    }

    #[must_use]
    pub fn checkpoint_byte_cap(&self) -> u64 {
        self.plan
            .profile
            .max_response_bytes
            .saturating_mul(16)
            .saturating_add(65_536)
    }
}

#[derive(Serialize)]
struct ProviderPrompt<'a> {
    objective: &'a str,
    fields: &'a [String],
    operators: &'a [String],
    train_window: (String, String),
    validation_window: (String, String),
    budget: u64,
    max_candidates: u64,
    instruction: &'a str,
}

#[derive(Serialize)]
struct ProviderMessage<'a> {
    role: &'a str,
    content: &'a str,
}

#[derive(Serialize)]
struct ProviderResponseFormat {
    r#type: &'static str,
}

#[derive(Serialize)]
struct ProviderThinkingOption {
    r#type: MineProviderThinking,
}

#[derive(Serialize)]
struct ProviderRequestBody<'a> {
    model: &'a str,
    messages: [ProviderMessage<'a>; 2],
    response_format: ProviderResponseFormat,
    max_tokens: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f64>,
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking: Option<ProviderThinkingOption>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_effort: Option<&'a str>,
}

pub fn prepare_provider_request(
    request: &MineRunRequest,
    profile: &MineProviderProfileV2,
) -> Result<PreparedProviderRequestV2, ProviderError> {
    request
        .validate()
        .map_err(|_| ProviderError::Invalid("invalid provider scoring declaration"))?;
    profile.validate()?;
    if request.source != MineRunSourceDecl::Gp
        || request.test.is_some()
        || profile.max_candidates > request.budget / 2
    {
        return Err(ProviderError::Invalid(
            "provider scoring adapter must be neutral and exclude holdout",
        ));
    }
    let user = serde_json::to_string(&ProviderPrompt {
        objective: &request.objective,
        fields: &request.fields,
        operators: &request.operators,
        train_window: format_date_range_iso(request.train),
        validation_window: format_date_range_iso(request.validation),
        budget: request.budget,
        max_candidates: profile.max_candidates,
        instruction: &profile.request_template,
    })
    .map_err(|_| ProviderError::Invalid("provider prompt serialization failed"))?;
    let body = serde_json::to_vec(&ProviderRequestBody {
        model: &profile.model,
        messages: [
            ProviderMessage {
                role: "system",
                content: SYSTEM_PROMPT,
            },
            ProviderMessage {
                role: "user",
                content: &user,
            },
        ],
        response_format: ProviderResponseFormat {
            r#type: "json_object",
        },
        max_tokens: profile.max_tokens,
        temperature: profile.temperature,
        stream: false,
        thinking: profile
            .thinking
            .map(|r#type| ProviderThinkingOption { r#type }),
        reasoning_effort: profile.reasoning_effort.as_deref(),
    })
    .map_err(|_| ProviderError::Invalid("provider request serialization failed"))?;
    let baseline = mine_task_allocation_plan(request, Some(body.len()))
        .map_err(|_| ProviderError::Resource("provider scoring allocation exceeds cap"))?
        .planned_peak_bytes;
    let body_len = u64::try_from(body.len())
        .map_err(|_| ProviderError::Resource("provider allocation accounting overflow"))?;
    let max_env_u64 = u64::try_from(MAX_ENV_BYTES)
        .map_err(|_| ProviderError::Resource("provider allocation accounting overflow"))?;
    // Covers raw bytes, JSON byte-array expansion, both CAS owners, decoded
    // text/candidates and replay comparison, including cap+1 read detection.
    let planned_peak_bytes = profile
        .max_response_bytes
        .checked_mul(48)
        .and_then(|value| value.checked_add(body_len.checked_mul(8)?))
        .and_then(|value| value.checked_add(262_144u64.checked_add(max_env_u64)?))
        .and_then(|value| value.checked_add(baseline))
        .ok_or(ProviderError::Resource(
            "provider allocation accounting overflow",
        ))?;
    if planned_peak_bytes > request.max_task_allocation_bytes {
        return Err(ProviderError::Resource(
            "provider response/checkpoint allocation exceeds cap",
        ));
    }
    let request_body_fingerprint = sha256_domain_bytes(b"alfars.mine.provider-body.v2\0", &body)
        .map_err(|_| ProviderError::Invalid("provider body fingerprint failed"))?;
    Ok(PreparedProviderRequestV2 {
        plan: MineProviderRequestPlanV2 {
            format_version: FORMAT,
            profile: profile.clone(),
            profile_fingerprint: profile.deterministic_fingerprint()?,
            request_fingerprint: request
                .deterministic_fingerprint()
                .map_err(|_| ProviderError::Invalid("provider request identity failed"))?,
            prompt_hash: fingerprint_value(
                b"alfars.mine.provider-prompt.v2\0",
                &(SYSTEM_PROMPT, user),
            )?,
            request_body_fingerprint,
            planned_peak_bytes,
        },
        body,
    })
}

fn load_credential(
    profile: &MineProviderProfileV2,
    env_file: Option<&Path>,
) -> Result<SecretBytes, ProviderError> {
    resolve_credential(profile, env_file).map_err(|error| match error {
        ProviderError::Invalid(detail) => ProviderError::Credential {
            profile: profile.name.clone(),
            variable: profile.api_key_env.clone(),
            detail,
        },
        other => other,
    })
}

fn resolve_credential(
    profile: &MineProviderProfileV2,
    env_file: Option<&Path>,
) -> Result<SecretBytes, ProviderError> {
    match std::env::var(&profile.api_key_env) {
        Ok(value) => {
            let owned = SecretBytes::from_bytes(value.into_bytes());
            let text = std::str::from_utf8(owned.as_slice()).map_err(|_| {
                ProviderError::Invalid("selected provider credential is not Unicode")
            })?;
            return secret_from_printable_ascii(text).map_err(map_credential_error);
        }
        Err(std::env::VarError::NotUnicode(_)) => {
            return Err(ProviderError::Invalid(
                "selected provider credential is not Unicode",
            ));
        }
        Err(std::env::VarError::NotPresent) => {}
    }
    let path = env_file.ok_or(ProviderError::Invalid(
        "selected provider credential is unavailable",
    ))?;
    let bytes = read_private_credential_file(path, MAX_ENV_BYTES).map_err(map_credential_error)?;
    let text = std::str::from_utf8(bytes.as_slice())
        .map_err(|_| ProviderError::Invalid("provider dotenv file must be UTF-8"))?;
    parse_literal_credential(text, &profile.api_key_env)
}

fn parse_literal_credential(text: &str, name: &str) -> Result<SecretBytes, ProviderError> {
    let mut selected = None;
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let line = line
            .strip_prefix("export ")
            .map(str::trim_start)
            .unwrap_or(line);
        let Some((key, value)) = line.split_once('=') else {
            if line.split_whitespace().next() == Some(name) {
                return Err(ProviderError::Invalid(
                    "malformed selected dotenv assignment",
                ));
            }
            continue;
        };
        if key.trim() != name {
            continue;
        }
        if selected.is_some() {
            return Err(ProviderError::Invalid(
                "duplicate selected dotenv assignment",
            ));
        }
        let value = value.trim();
        let literal = if let Some(quote @ (b'\'' | b'"')) = value.as_bytes().first().copied() {
            let tail = &value[1..];
            let end = tail
                .find(char::from(quote))
                .ok_or(ProviderError::Invalid("unclosed selected dotenv quotation"))?;
            let suffix = tail[end + 1..].trim();
            if !suffix.is_empty() && !suffix.starts_with('#') {
                return Err(ProviderError::Invalid(
                    "invalid text after selected dotenv quotation",
                ));
            }
            &tail[..end]
        } else {
            value
                .split_once(" #")
                .map(|(value, _)| value)
                .unwrap_or(value)
        };
        selected = Some(secret_from_printable_ascii(literal).map_err(map_credential_error)?);
    }
    selected.ok_or(ProviderError::Invalid(
        "selected provider credential is absent from dotenv file",
    ))
}

fn fingerprint_value(domain: &[u8], value: &impl Serialize) -> Result<String, ProviderError> {
    sha256_domain_json(domain, value)
        .map_err(|_| ProviderError::Invalid("provider owner serialization failed"))
}

/// The workflow adapter supplies warehouse-backed atomic checkpoint storage.
/// A false write result is a lost CAS/insert race, never permission to resend.
pub trait ProviderCheckpointStore {
    fn load(&self, key: &str) -> Result<Option<Vec<u8>>, String>;
    fn insert_if_absent(&self, key: &str, bytes: &[u8]) -> Result<bool, String>;
    fn compare_exchange(&self, key: &str, expected: &[u8], next: &[u8]) -> Result<bool, String>;
}

/// A complete response or the bounded prefix observed before a body failure.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProviderResponseV2 {
    pub status: u16,
    pub body: Vec<u8>,
    pub body_complete: bool,
}

impl ProviderResponseV2 {
    pub fn deterministic_fingerprint(&self) -> Result<String, ProviderError> {
        fingerprint_value(b"alfars.mine.provider-response.v2\0", self)
    }
}

trait ProviderWire: Send + Sync {
    fn send_once(
        &self,
        profile: &MineProviderProfileV2,
        body: &[u8],
        secret: &SecretBytes,
    ) -> Result<ProviderResponseV2, ProviderError>;
}

struct ReqwestProviderWire;

impl ProviderWire for ReqwestProviderWire {
    fn send_once(
        &self,
        profile: &MineProviderProfileV2,
        body: &[u8],
        secret: &SecretBytes,
    ) -> Result<ProviderResponseV2, ProviderError> {
        let client = build_blocking_client(profile.timeout_micros)
            .map_err(|_| ProviderError::Invalid("provider HTTP client construction failed"))?;
        let auth = bearer_authorization_header(secret).map_err(map_credential_error)?;
        let mut response = client
            .post(&profile.endpoint)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .header(reqwest::header::AUTHORIZATION, auth)
            .body(body.to_vec())
            .send()
            .map_err(|_| ProviderError::Invalid("provider HTTP outcome is unavailable"))?;
        let status = response.status().as_u16();
        let expected_length = response.content_length();
        let cap = usize::try_from(profile.max_response_bytes)
            .map_err(|_| ProviderError::Resource("provider response cap overflow"))?;
        let probe_cap = cap
            .checked_add(1)
            .ok_or(ProviderError::Resource("provider response cap overflow"))?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(probe_cap)
            .map_err(|_| ProviderError::Resource("provider response allocation failed"))?;
        let mut buffer = [0u8; 8192];
        let mut body_complete = loop {
            let remaining = probe_cap - bytes.len();
            if remaining == 0 {
                break false;
            }
            let maximum = remaining.min(buffer.len());
            match response.read(&mut buffer[..maximum]) {
                Ok(0) => break true,
                Ok(count) => bytes.extend_from_slice(&buffer[..count]),
                Err(_) => break false,
            }
        };
        let actual_len = u64::try_from(bytes.len())
            .map_err(|_| ProviderError::Resource("provider response length overflow"))?;
        if bytes.len() > cap || expected_length.is_some_and(|length| length != actual_len) {
            bytes.truncate(cap);
            body_complete = false;
        }
        Ok(ProviderResponseV2 {
            status,
            body: bytes,
            body_complete,
        })
    }
}

/// None means the provider did not report that counter; it never means zero.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProviderTokenUsageV2 {
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    pub total_tokens: Option<u64>,
    pub prompt_cache_hit_tokens: Option<u64>,
    pub prompt_cache_miss_tokens: Option<u64>,
    pub completion_tokens_details: Option<ProviderCompletionTokensV2>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProviderCompletionTokensV2 {
    pub reasoning_tokens: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProviderSourceBatchV2 {
    pub format_version: u16,
    pub request_fingerprint: String,
    pub profile_fingerprint: String,
    pub provider: String,
    pub requested_model: String,
    pub expected_returned_model: String,
    pub returned_model: String,
    pub provider_response_id: String,
    pub finish_reason: String,
    pub prompt_hash: String,
    pub request_body_fingerprint: String,
    pub response_fingerprint: String,
    pub usage: Option<ProviderTokenUsageV2>,
    pub candidates: Vec<MineExternalCandidateEvidence>,
    pub accepted_count: u64,
    pub rejected_count: u64,
    pub deterministic_fingerprint: String,
}

impl ProviderSourceBatchV2 {
    fn seal(mut self) -> Result<Self, ProviderError> {
        self.deterministic_fingerprint.clear();
        self.deterministic_fingerprint =
            fingerprint_value(b"alfars.mine.provider-source.v2\0", &self)?;
        self.validate()?;
        Ok(self)
    }

    pub fn validate(&self) -> Result<(), ProviderError> {
        let total = u64::try_from(self.candidates.len())
            .map_err(|_| ProviderError::Invalid("invalid provider source owner"))?;
        let accepted = u64::try_from(
            self.candidates
                .iter()
                .filter(|row| {
                    matches!(
                        row.disposition,
                        MineExternalCandidateDisposition::Accepted { .. }
                    )
                })
                .count(),
        )
        .map_err(|_| ProviderError::Invalid("invalid provider source owner"))?;
        let expected_rejected = total
            .checked_sub(accepted)
            .ok_or(ProviderError::Invalid("invalid provider source owner"))?;
        let mut unsigned = self.clone();
        unsigned.deterministic_fingerprint.clear();
        if self.format_version != FORMAT
            || !profile_name_valid(&self.provider)
            || !bounded_text(&self.requested_model, 128)
            || !bounded_text(&self.expected_returned_model, 128)
            || self.returned_model != self.expected_returned_model
            || !bounded_text(&self.provider_response_id, 4096)
            || self.finish_reason != "stop"
            || [
                &self.request_fingerprint,
                &self.profile_fingerprint,
                &self.prompt_hash,
                &self.request_body_fingerprint,
                &self.response_fingerprint,
            ]
            .iter()
            .any(|value| !is_valid_digest(value))
            || self.candidates.is_empty()
            || self.candidates.len() > 16
            || self.candidates.iter().enumerate().any(|(ordinal, row)| {
                u64::try_from(ordinal).ok() != Some(row.ordinal)
                    || matches!(
                        &row.disposition,
                        MineExternalCandidateDisposition::Accepted {
                            canonical_expression
                        } if canonical_expression.is_empty() || row.expression.trim().is_empty()
                    )
            })
            || self.accepted_count != accepted
            || self.rejected_count != expected_rejected
            || self.deterministic_fingerprint
                != fingerprint_value(b"alfars.mine.provider-source.v2\0", &unsigned)?
        {
            return Err(ProviderError::Invalid("invalid provider source owner"));
        }
        Ok(())
    }

    pub fn encode_canonical(&self) -> Result<Vec<u8>, ProviderError> {
        self.validate()?;
        serde_json::to_vec(self)
            .map_err(|_| ProviderError::Invalid("provider source encoding failed"))
    }

    pub fn decode_canonical(bytes: &[u8]) -> Result<Self, ProviderError> {
        if bytes.len() > MAX_CHECKPOINT_BYTES {
            return Err(ProviderError::Resource("provider source exceeds bound"));
        }
        let value: Self = serde_json::from_slice(bytes)
            .map_err(|_| ProviderError::Invalid("provider source decoding failed"))?;
        if value.encode_canonical()? != bytes {
            return Err(ProviderError::Invalid("provider source is not canonical"));
        }
        Ok(value)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ProviderRequestStateV2 {
    Running,
    Received,
    Completed {
        source_batch: Box<ProviderSourceBatchV2>,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProviderRequestCheckpointV2 {
    pub format_version: u16,
    pub owner: String,
    pub plan: MineProviderRequestPlanV2,
    pub response: Option<ProviderResponseV2>,
    pub state: ProviderRequestStateV2,
    pub deterministic_fingerprint: String,
}

impl ProviderRequestCheckpointV2 {
    fn seal(mut self) -> Result<Self, ProviderError> {
        self.deterministic_fingerprint.clear();
        self.deterministic_fingerprint =
            fingerprint_value(b"alfars.mine.provider-checkpoint.v2\0", &self)?;
        self.validate()?;
        Ok(self)
    }

    pub fn validate(&self) -> Result<(), ProviderError> {
        self.plan.profile.validate()?;
        let response_valid = self.response.as_ref().is_some_and(|response| {
            (100..=599).contains(&response.status)
                && u64::try_from(response.body.len())
                    .is_ok_and(|len| len <= self.plan.profile.max_response_bytes)
        });
        let state_valid = match &self.state {
            ProviderRequestStateV2::Running => self.response.is_none(),
            ProviderRequestStateV2::Received => response_valid,
            ProviderRequestStateV2::Completed { source_batch } => {
                response_valid
                    && source_batch.validate().is_ok()
                    && source_batch.request_fingerprint == self.plan.request_fingerprint
                    && source_batch.profile_fingerprint == self.plan.profile_fingerprint
                    && source_batch.provider == self.plan.profile.name
                    && source_batch.requested_model == self.plan.profile.model
                    && source_batch.expected_returned_model
                        == self.plan.profile.expected_returned_model
                    && source_batch.prompt_hash == self.plan.prompt_hash
                    && source_batch.request_body_fingerprint == self.plan.request_body_fingerprint
                    && self.response.as_ref().is_some_and(|response| {
                        response.body_complete
                            && (200..=299).contains(&response.status)
                            && response.deterministic_fingerprint().ok().as_ref()
                                == Some(&source_batch.response_fingerprint)
                    })
            }
        };
        let mut unsigned = self.clone();
        unsigned.deterministic_fingerprint.clear();
        if self.format_version != FORMAT
            || self.plan.format_version != FORMAT
            || !bounded_text(&self.owner, 4096)
            || self.plan.profile_fingerprint != self.plan.profile.deterministic_fingerprint()?
            || [
                &self.plan.request_fingerprint,
                &self.plan.prompt_hash,
                &self.plan.request_body_fingerprint,
            ]
            .iter()
            .any(|value| !is_valid_digest(value))
            || self.plan.planned_peak_bytes == 0
            || !state_valid
            || self.deterministic_fingerprint
                != fingerprint_value(b"alfars.mine.provider-checkpoint.v2\0", &unsigned)?
        {
            return Err(ProviderError::Invalid("invalid provider checkpoint owner"));
        }
        Ok(())
    }

    pub fn encode_canonical(&self) -> Result<Vec<u8>, ProviderError> {
        self.validate()?;
        let bytes = serde_json::to_vec(self)
            .map_err(|_| ProviderError::Invalid("provider checkpoint encoding failed"))?;
        let byte_len = u64::try_from(bytes.len())
            .map_err(|_| ProviderError::Resource("provider checkpoint exceeds bound"))?;
        let bound = self
            .plan
            .profile
            .max_response_bytes
            .saturating_mul(16)
            .saturating_add(65_536);
        if byte_len > bound {
            return Err(ProviderError::Resource("provider checkpoint exceeds bound"));
        }
        Ok(bytes)
    }

    pub fn decode_canonical(bytes: &[u8]) -> Result<Self, ProviderError> {
        if bytes.len() > MAX_CHECKPOINT_BYTES {
            return Err(ProviderError::Resource("provider checkpoint exceeds bound"));
        }
        let value: Self = serde_json::from_slice(bytes)
            .map_err(|_| ProviderError::Invalid("provider checkpoint decoding failed"))?;
        if value.encode_canonical()? != bytes {
            return Err(ProviderError::Invalid(
                "provider checkpoint is not canonical",
            ));
        }
        Ok(value)
    }
}

fn decode_provider_source(
    response: &ProviderResponseV2,
    request: &MineRunRequest,
    prepared: &PreparedProviderRequestV2,
) -> Result<ProviderSourceBatchV2, ProviderError> {
    let body_len = u64::try_from(response.body.len()).map_err(|_| {
        ProviderError::Resource("provider response body is incomplete or exceeds cap")
    })?;
    if body_len > prepared.plan.profile.max_response_bytes || !response.body_complete {
        return Err(ProviderError::Resource(
            "provider response body is incomplete or exceeds cap",
        ));
    }
    if !(200..=299).contains(&response.status) {
        return Err(ProviderError::Invalid(
            "provider returned non-success HTTP status",
        ));
    }
    let decoded = decode_chat_completion::<ProviderTokenUsageV2>(
        &response.body,
        &prepared.plan.profile.expected_returned_model,
        prepared.plan.profile.max_candidates,
        true,
    )
    .map_err(ProviderError::Invalid)?;
    let registry = OperatorRegistry::platform();
    let mut candidates = Vec::new();
    candidates
        .try_reserve_exact(decoded.candidates.len())
        .map_err(|_| ProviderError::Resource("provider candidate allocation failed"))?;
    for (ordinal, candidate) in decoded.candidates.into_iter().enumerate() {
        let ordinal_u64 = u64::try_from(ordinal)
            .map_err(|_| ProviderError::Resource("provider candidate ordinal overflow"))?;
        candidates.push(MineExternalCandidateEvidence {
            ordinal: ordinal_u64,
            disposition: classify_candidate(
                &candidate.expression,
                &request.operators,
                &request.fields,
                MAX_MINE_EXPR_DEPTH,
                &registry,
            ),
            expression: candidate.expression,
            rationale: candidate.rationale,
        });
    }
    let total = u64::try_from(candidates.len())
        .map_err(|_| ProviderError::Resource("provider candidate count overflow"))?;
    let accepted_count = u64::try_from(
        candidates
            .iter()
            .filter(|row| {
                matches!(
                    row.disposition,
                    MineExternalCandidateDisposition::Accepted { .. }
                )
            })
            .count(),
    )
    .map_err(|_| ProviderError::Resource("provider accepted count overflow"))?;
    let rejected_count = total
        .checked_sub(accepted_count)
        .ok_or(ProviderError::Invalid("invalid provider source owner"))?;
    ProviderSourceBatchV2 {
        format_version: FORMAT,
        request_fingerprint: prepared.plan.request_fingerprint.clone(),
        profile_fingerprint: prepared.plan.profile_fingerprint.clone(),
        provider: prepared.plan.profile.name.clone(),
        requested_model: prepared.plan.profile.model.clone(),
        expected_returned_model: prepared.plan.profile.expected_returned_model.clone(),
        returned_model: decoded.model,
        provider_response_id: decoded.id,
        finish_reason: decoded.finish_reason,
        prompt_hash: prepared.plan.prompt_hash.clone(),
        request_body_fingerprint: prepared.plan.request_body_fingerprint.clone(),
        response_fingerprint: response.deterministic_fingerprint()?,
        usage: decoded.usage,
        rejected_count,
        accepted_count,
        candidates,
        deterministic_fingerprint: String::new(),
    }
    .seal()
}

#[must_use]
pub fn accepted_provider_candidates(source: &ProviderSourceBatchV2) -> Vec<CandidateExpr> {
    accepted_candidates_to_exprs(
        &source.candidates,
        &source.provider_response_id,
        &source.returned_model,
        &source.prompt_hash,
    )
}

pub fn complete_provider_request(
    store: &dyn ProviderCheckpointStore,
    owner: &str,
    request: &MineRunRequest,
    prepared: &PreparedProviderRequestV2,
    env_file: Option<&Path>,
) -> Result<ProviderSourceBatchV2, ProviderError> {
    complete_provider_request_with_wire(
        store,
        owner,
        request,
        prepared,
        env_file,
        &ReqwestProviderWire,
    )
}

fn complete_provider_request_with_wire(
    store: &dyn ProviderCheckpointStore,
    owner: &str,
    request: &MineRunRequest,
    prepared: &PreparedProviderRequestV2,
    env_file: Option<&Path>,
    wire: &dyn ProviderWire,
) -> Result<ProviderSourceBatchV2, ProviderError> {
    let expected = prepare_provider_request(request, &prepared.plan.profile)?;
    if prepared.plan != expected.plan || prepared.body != expected.body {
        return Err(ProviderError::Invalid(
            "provider prepared request owner mismatch",
        ));
    }
    let key = prepared.checkpoint_key(owner)?;
    if let Some(bytes) = store.load(&key).map_err(ProviderError::Persistence)? {
        return observe_provider_checkpoint(store, &key, owner, request, prepared, &bytes);
    }
    // Fail missing/invalid credentials before acquiring the paid-attempt owner.
    let secret = load_credential(&prepared.plan.profile, env_file)?;
    let running = ProviderRequestCheckpointV2 {
        format_version: FORMAT,
        owner: owner.into(),
        plan: prepared.plan.clone(),
        response: None,
        state: ProviderRequestStateV2::Running,
        deterministic_fingerprint: String::new(),
    }
    .seal()?;
    let running_bytes = running.encode_canonical()?;
    if !store
        .insert_if_absent(&key, &running_bytes)
        .map_err(ProviderError::Persistence)?
    {
        let bytes = store
            .load(&key)
            .map_err(ProviderError::Persistence)?
            .ok_or(ProviderError::Invalid(
                "provider attempt disappeared after insert race",
            ))?;
        return observe_provider_checkpoint(store, &key, owner, request, prepared, &bytes);
    }
    // Any no-response error remains Running. The only safe retry is observation.
    let response = wire
        .send_once(&prepared.plan.profile, &prepared.body, &secret)
        .map_err(|_| ProviderError::Ambiguous(key.clone()))?;
    let received = ProviderRequestCheckpointV2 {
        response: Some(response),
        state: ProviderRequestStateV2::Received,
        deterministic_fingerprint: String::new(),
        ..running
    }
    .seal()?;
    let received_bytes = received.encode_canonical()?;
    if !store
        .compare_exchange(&key, &running_bytes, &received_bytes)
        .map_err(ProviderError::Persistence)?
    {
        return Err(ProviderError::Persistence(
            "paid response checkpoint compare-exchange failed; reconcile before retry".into(),
        ));
    }
    observe_provider_checkpoint(store, &key, owner, request, prepared, &received_bytes)
}

/// Read-only inspection of a durable Provider V2 checkpoint for `(owner, request, profile)`.
///
/// Never writes to `store` and never initiates network traffic.
pub fn inspect_provider_checkpoint(
    store: &dyn ProviderCheckpointStore,
    owner: &str,
    request: &MineRunRequest,
    profile: &MineProviderProfileV2,
) -> Result<Option<ProviderRequestCheckpointV2>, ProviderError> {
    let prepared = prepare_provider_request(request, profile)?;
    let key = prepared.checkpoint_key(owner)?;
    let Some(bytes) = store.load(&key).map_err(ProviderError::Persistence)? else {
        return Ok(None);
    };
    decode_verified_checkpoint(owner, &prepared, &bytes).map(Some)
}

/// Verifies that a durable Provider V2 checkpoint exists in `store` for `(owner, request, profile)`,
/// is in [`ProviderRequestStateV2::Completed`], and matches `expected_source` byte-for-byte.
///
/// Never writes to `store` and never initiates network traffic.
pub fn verify_completed_provider_source(
    store: &dyn ProviderCheckpointStore,
    owner: &str,
    request: &MineRunRequest,
    profile: &MineProviderProfileV2,
    expected_source: &ProviderSourceBatchV2,
) -> Result<(), ProviderError> {
    expected_source.validate()?;
    let checkpoint = inspect_provider_checkpoint(store, owner, request, profile)?
        .ok_or(ProviderError::Invalid("completed provider attempt missing"))?;
    match checkpoint.state {
        ProviderRequestStateV2::Completed { source_batch }
            if source_batch.as_ref() == expected_source =>
        {
            Ok(())
        }
        _ => Err(ProviderError::Invalid(
            "completed provider source differs from durable provider response",
        )),
    }
}

fn decode_verified_checkpoint(
    owner: &str,
    prepared: &PreparedProviderRequestV2,
    bytes: &[u8],
) -> Result<ProviderRequestCheckpointV2, ProviderError> {
    let byte_len = u64::try_from(bytes.len())
        .map_err(|_| ProviderError::Resource("provider checkpoint exceeds declared bound"))?;
    if byte_len > prepared.checkpoint_byte_cap() {
        return Err(ProviderError::Resource(
            "provider checkpoint exceeds declared bound",
        ));
    }
    let checkpoint = ProviderRequestCheckpointV2::decode_canonical(bytes)?;
    if checkpoint.owner != owner || checkpoint.plan != prepared.plan {
        return Err(ProviderError::Invalid(
            "provider checkpoint execution owner mismatch",
        ));
    }
    Ok(checkpoint)
}

fn observe_provider_checkpoint(
    store: &dyn ProviderCheckpointStore,
    key: &str,
    owner: &str,
    request: &MineRunRequest,
    prepared: &PreparedProviderRequestV2,
    bytes: &[u8],
) -> Result<ProviderSourceBatchV2, ProviderError> {
    let checkpoint = decode_verified_checkpoint(owner, prepared, bytes)?;
    let existing_completed = match &checkpoint.state {
        ProviderRequestStateV2::Running => {
            return Err(ProviderError::Ambiguous(key.into()));
        }
        ProviderRequestStateV2::Received => None,
        ProviderRequestStateV2::Completed { source_batch } => Some(source_batch.as_ref()),
    };
    let response = checkpoint
        .response
        .as_ref()
        .ok_or(ProviderError::Invalid("provider receipt has no response"))?;
    let source = decode_provider_source(response, request, prepared)?;
    if let Some(source_batch) = existing_completed {
        if *source_batch != source {
            return Err(ProviderError::Invalid(
                "provider completed source differs from retained response",
            ));
        }
    } else {
        let completed = ProviderRequestCheckpointV2 {
            state: ProviderRequestStateV2::Completed {
                source_batch: Box::new(source.clone()),
            },
            deterministic_fingerprint: String::new(),
            ..checkpoint
        }
        .seal()?;
        let completed_bytes = completed.encode_canonical()?;
        if !store
            .compare_exchange(key, bytes, &completed_bytes)
            .map_err(ProviderError::Persistence)?
        {
            // A concurrent owner may have completed the identical receipt.
            if store
                .load(key)
                .map_err(ProviderError::Persistence)?
                .as_deref()
                != Some(completed_bytes.as_slice())
            {
                return Err(ProviderError::Persistence(
                    "provider completion compare-exchange failed".into(),
                ));
            }
        }
    }
    if source.accepted_count == 0 {
        return Err(ProviderError::Invalid(
            "provider supplied no admissible candidate expressions",
        ));
    }
    Ok(source)
}

#[cfg(test)]
mod tests {
    //! Configuration/control-plane regression anchors. No test fabricates market
    //! observations or provider completions. Response tests require a live capture.

    use super::*;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use alfars_core::time::{Date, DateRange};

    const DEEPSEEK_CONFIG: &str = r#"
[mine.providers.deepseek]
transport = "deepseek_json"
endpoint = "https://api.deepseek.com/chat/completions"
model = "deepseek-flash"
expected_returned_model = "deepseek-flash"
api_key_env = "DEEPSEEK_API_KEY"
request_template = "Return distinct daily equity factor expressions as JSON using only the supplied fields and operators."
max_candidates = 4
timeout_micros = 60000000
temperature = 0.0
max_tokens = 2048
max_response_bytes = 1048576
max_requests = 1
thinking = "disabled"
"#;

    fn write_private_env_file(path: &Path, contents: &str) {
        std::fs::write(path, contents).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600)).unwrap();
        }
    }

    /// The declaration of the retained 2024-06-12..19 real-lake case. This test
    /// does not load, create, replace, or score any market observations.
    fn retained_declaration() -> MineRunRequest {
        let mut universe = ["000001.SZ", "000002.SZ"]
            .iter()
            .map(|symbol| alfars_data::storage::sources::stable_instrument_id(symbol).as_u64())
            .collect::<Vec<_>>();
        universe.sort_unstable();
        MineRunRequest {
            objective: "rank_ic".into(),
            universe,
            operators: vec!["add".into(), "sub".into(), "mul".into()],
            fields: vec!["close".into(), "prev_close".into(), "volume".into()],
            train: DateRange::new(
                Date::from_civil(2024, 6, 12).unwrap(),
                Date::from_civil(2024, 6, 14).unwrap(),
            )
            .unwrap(),
            validation: DateRange::new(
                Date::from_civil(2024, 6, 17).unwrap(),
                Date::from_civil(2024, 6, 19).unwrap(),
            )
            .unwrap(),
            test: None,
            budget: 8,
            max_task_allocation_bytes: 256 << 20,
            source: MineRunSourceDecl::Gp,
        }
    }

    #[derive(Default)]
    struct TestCheckpointStore(Mutex<BTreeMap<String, Vec<u8>>>);

    impl ProviderCheckpointStore for TestCheckpointStore {
        fn load(&self, key: &str) -> Result<Option<Vec<u8>>, String> {
            Ok(self.0.lock().unwrap().get(key).cloned())
        }
        fn insert_if_absent(&self, key: &str, bytes: &[u8]) -> Result<bool, String> {
            let mut values = self.0.lock().unwrap();
            if values.contains_key(key) {
                return Ok(false);
            }
            values.insert(key.into(), bytes.to_vec());
            Ok(true)
        }
        fn compare_exchange(
            &self,
            key: &str,
            expected: &[u8],
            next: &[u8],
        ) -> Result<bool, String> {
            let mut values = self.0.lock().unwrap();
            if values.get(key).map(Vec::as_slice) != Some(expected) {
                return Ok(false);
            }
            values.insert(key.into(), next.to_vec());
            Ok(true)
        }
    }

    struct NoSend(AtomicUsize);

    impl ProviderWire for NoSend {
        fn send_once(
            &self,
            _: &MineProviderProfileV2,
            _: &[u8],
            _: &SecretBytes,
        ) -> Result<ProviderResponseV2, ProviderError> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Err(ProviderError::Invalid(
                "replay must never call the provider wire",
            ))
        }
    }

    #[test]
    fn local_mine_provider_profile_identity() {
        let original = MineProviderProfileV2::from_toml(DEEPSEEK_CONFIG, "deepseek").unwrap();
        let request = retained_declaration();
        let prepared = prepare_provider_request(&request, &original).unwrap();
        let body: serde_json::Value = serde_json::from_slice(&prepared.body).unwrap();
        assert_eq!(body["model"], "deepseek-flash");
        assert_eq!(body["response_format"]["type"], "json_object");
        assert_eq!(body["thinking"]["type"], "disabled");
        assert_eq!(body["stream"], false);
        assert!(body.get("reasoning_effort").is_none());
        assert!(
            !String::from_utf8(prepared.body.clone())
                .unwrap()
                .contains("holdout")
        );
        assert!(
            !String::from_utf8(prepared.body.clone())
                .unwrap()
                .contains("DEEPSEEK_API_KEY")
        );

        let alternate_text = DEEPSEEK_CONFIG
            .replace("providers.deepseek", "providers.deepseek_pro")
            .replace("deepseek-flash", "deepseek-v4-pro");
        let multiple = format!("{DEEPSEEK_CONFIG}\n{alternate_text}");
        let alternate = MineProviderProfileV2::from_toml(&multiple, "deepseek_pro").unwrap();
        assert_ne!(
            original.deterministic_fingerprint().unwrap(),
            alternate.deterministic_fingerprint().unwrap()
        );
        assert_eq!(
            prepared.plan.profile, original,
            "editing/selecting another profile cannot change a frozen declaration"
        );
        assert!(MineProviderProfileV2::from_toml(&multiple, "missing").is_err());
        assert!(
            MineProviderProfileV2::from_toml(
                &format!("{DEEPSEEK_CONFIG}\napi_key = 'forbidden'"),
                "deepseek"
            )
            .is_err()
        );

        let mut thinking = original.clone();
        thinking.thinking = Some(MineProviderThinking::Enabled);
        thinking.temperature = None;
        thinking.reasoning_effort = Some("high".into());
        let body: serde_json::Value =
            serde_json::from_slice(&prepare_provider_request(&request, &thinking).unwrap().body)
                .unwrap();
        assert!(body.get("temperature").is_none());
        assert_eq!(body["reasoning_effort"], "high");
        thinking.temperature = Some(0.0);
        assert!(
            thinking.validate().is_err(),
            "ignored temperature is rejected"
        );
        thinking = original.clone();
        thinking.transport = MineProviderTransport::OpenAiJson;
        assert!(
            thinking.validate().is_err(),
            "provider-specific option cannot leak into another transport"
        );
        thinking.thinking = None;
        assert!(thinking.validate().is_ok());

        let mut invalid = original.clone();
        invalid.format_version = 3;
        assert!(invalid.validate().is_err());
        invalid = original.clone();
        invalid.api_key_env = "key-value-is-not-an-environment-name".into();
        assert!(invalid.validate().is_err());
        invalid = original.clone();
        invalid.max_requests = 2;
        assert!(invalid.validate().is_err());
        let mut over_budget = request.clone();
        over_budget.budget = 6;
        assert!(prepare_provider_request(&over_budget, &original).is_err());
        let mut exact = request;
        exact.max_task_allocation_bytes = prepared.planned_peak_bytes();
        assert!(prepare_provider_request(&exact, &original).is_ok());
        exact.max_task_allocation_bytes -= 1;
        assert!(prepare_provider_request(&exact, &original).is_err());
    }

    #[test]
    fn local_mine_provider_running_requires_reconciliation() {
        let profile = MineProviderProfileV2::from_toml(DEEPSEEK_CONFIG, "deepseek").unwrap();
        let request = retained_declaration();
        let prepared = prepare_provider_request(&request, &profile).unwrap();
        let owner = "local-mine-provider-running-regression";
        let key = prepared.checkpoint_key(owner).unwrap();
        let checkpoint = ProviderRequestCheckpointV2 {
            format_version: FORMAT,
            owner: owner.into(),
            plan: prepared.plan.clone(),
            response: None,
            state: ProviderRequestStateV2::Running,
            deterministic_fingerprint: String::new(),
        }
        .seal()
        .unwrap();
        let store = TestCheckpointStore::default();
        assert!(
            store
                .insert_if_absent(&key, &checkpoint.encode_canonical().unwrap())
                .unwrap()
        );
        let wire = NoSend(AtomicUsize::new(0));
        let error =
            complete_provider_request_with_wire(&store, owner, &request, &prepared, None, &wire)
                .unwrap_err();
        assert!(error.requires_reconciliation());
        assert_eq!(wire.0.load(Ordering::SeqCst), 0);
        assert_eq!(
            ProviderRequestCheckpointV2::decode_canonical(&store.load(&key).unwrap().unwrap())
                .unwrap(),
            checkpoint
        );
    }

    #[test]
    fn local_mine_provider_literal_credentials() {
        // Platform metadata exercises credential syntax without reading a private
        // key, inventing market data, or making a provider request.
        let name = "ALFARS_PROVIDER_TEST_ARCHITECTURE";
        let architecture = std::env::consts::ARCH;
        for text in [
            format!("{name}={architecture}\n"),
            format!("export {name}='{architecture}' # literal\n"),
            format!("{name} = \"{architecture}\"\n"),
        ] {
            let secret = parse_literal_credential(&text, name).unwrap();
            assert_eq!(secret.as_slice(), architecture.as_bytes());
            assert_eq!(format!("{secret:?}"), "SecretBytes([REDACTED])");
            assert!(bearer_authorization_header(&secret).unwrap().is_sensitive());
        }
        for text in [
            format!("{name}=\n"),
            format!("{name}='{architecture}\n"),
            format!("{name}='{architecture}' trailing\n"),
            format!("{name}={architecture}\n{name}={architecture}\n"),
            format!("{name} {architecture}\n"),
        ] {
            let error = parse_literal_credential(&text, name).unwrap_err();
            assert!(!error.to_string().contains(architecture));
        }
    }

    #[test]
    fn local_mine_provider_environment_precedence() {
        const CASE: &str = "ALFARS_PROVIDER_ENVIRONMENT_TEST_CASE";
        const VALUE: &str = "ALFARS_PROVIDER_ENVIRONMENT_TEST_VALUE";
        const FILE: &str = "ALFARS_PROVIDER_ENVIRONMENT_TEST_FILE";
        if let Ok(case) = std::env::var(CASE) {
            let mut profile =
                MineProviderProfileV2::from_toml(DEEPSEEK_CONFIG, "deepseek").unwrap();
            profile.api_key_env = VALUE.into();
            let file = std::env::var_os(FILE).unwrap();
            let result = load_credential(&profile, Some(Path::new(&file)));
            match case.as_str() {
                "present" => assert_eq!(
                    result.unwrap().as_slice(),
                    std::env::consts::ARCH.as_bytes()
                ),
                "absent" => assert_eq!(result.unwrap().as_slice(), std::env::consts::OS.as_bytes()),
                "invalid" => assert!(matches!(result, Err(ProviderError::Credential { .. }))),
                _ => panic!("unknown credential precedence test case"),
            }
            return;
        }
        let temporary = tempfile::tempdir().unwrap();
        let file = temporary.path().join(".env");
        write_private_env_file(&file, &format!("{VALUE}={}\n", std::env::consts::OS));
        // Child-specific environment assignments avoid process-global mutation
        // and parallel test races. Both values are real, nonsecret host metadata.
        for case in ["present", "absent", "invalid"] {
            let mut child = std::process::Command::new(std::env::current_exe().unwrap());
            child
                .args([
                    "--exact",
                    "provider::tests::local_mine_provider_environment_precedence",
                    "--nocapture",
                ])
                .env(CASE, case)
                .env(FILE, &file);
            match case {
                "present" => {
                    child.env(VALUE, std::env::consts::ARCH);
                }
                "absent" => {
                    child.env_remove(VALUE);
                }
                "invalid" => {
                    child.env(VALUE, "");
                }
                _ => unreachable!(),
            }
            let output = child.output().unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                output.status.success(),
                "credential precedence child failed: {stdout}"
            );
            assert!(
                stdout.contains("1 passed; 0 failed"),
                "expected 1 passed; 0 failed, got: {stdout}"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn local_mine_provider_permissive_dotenv_rejected_before_running() {
        use std::os::unix::fs::PermissionsExt;

        let mut profile = MineProviderProfileV2::from_toml(DEEPSEEK_CONFIG, "deepseek").unwrap();
        profile.api_key_env = "ALFARS_LOCAL_MINE_ABSENT_CREDENTIAL_PERMISSIVE".into();
        assert!(std::env::var_os(&profile.api_key_env).is_none());
        let temporary = tempfile::tempdir().unwrap();
        let env_file = temporary.path().join(".env");
        std::fs::write(
            &env_file,
            format!("{}={}\n", profile.api_key_env, std::env::consts::ARCH),
        )
        .unwrap();
        std::fs::set_permissions(&env_file, std::fs::Permissions::from_mode(0o644)).unwrap();

        let request = retained_declaration();
        let prepared = prepare_provider_request(&request, &profile).unwrap();
        let store = TestCheckpointStore::default();
        let wire = NoSend(AtomicUsize::new(0));
        let error = complete_provider_request_with_wire(
            &store,
            "permissive-dotenv",
            &request,
            &prepared,
            Some(&env_file),
            &wire,
        )
        .unwrap_err();
        assert!(matches!(error, ProviderError::Credential { .. }));
        assert!(store.0.lock().unwrap().is_empty());
        assert_eq!(wire.0.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn local_mine_provider_frozen_config_file() {
        let temporary = tempfile::tempdir().unwrap();
        let path = temporary.path().join("config.toml");
        std::fs::write(&path, DEEPSEEK_CONFIG).unwrap();
        let original = MineProviderProfileV2::from_config_file(&path, "deepseek").unwrap();
        let request = retained_declaration();
        let frozen = prepare_provider_request(&request, &original).unwrap();
        let checkpoint = ProviderRequestCheckpointV2 {
            format_version: FORMAT,
            owner: "local-mine-provider-frozen-config".into(),
            plan: frozen.plan.clone(),
            response: None,
            state: ProviderRequestStateV2::Running,
            deterministic_fingerprint: String::new(),
        }
        .seal()
        .unwrap();
        let persisted = checkpoint.encode_canonical().unwrap();

        std::fs::write(
            &path,
            DEEPSEEK_CONFIG.replace("max_tokens = 2048", "max_tokens = 1024"),
        )
        .unwrap();
        let changed = MineProviderProfileV2::from_config_file(&path, "deepseek").unwrap();
        let reloaded = prepare_provider_request(&request, &changed).unwrap();
        assert_ne!(
            frozen.plan.profile_fingerprint,
            reloaded.plan.profile_fingerprint
        );
        assert_ne!(
            frozen.plan.request_body_fingerprint,
            reloaded.plan.request_body_fingerprint
        );
        assert_ne!(
            frozen.checkpoint_key(&checkpoint.owner).unwrap(),
            reloaded.checkpoint_key(&checkpoint.owner).unwrap()
        );
        let restored = ProviderRequestCheckpointV2::decode_canonical(&persisted).unwrap();
        assert_eq!(restored.plan.profile, original);
        assert_eq!(restored.plan, frozen.plan);
        assert_eq!(restored.encode_canonical().unwrap(), persisted);
    }

    #[test]
    fn local_mine_provider_missing_credentials_do_not_start_attempt() {
        let mut profile = MineProviderProfileV2::from_toml(DEEPSEEK_CONFIG, "deepseek").unwrap();
        profile.api_key_env = "ALFARS_LOCAL_MINE_ABSENT_CREDENTIAL_PREFLIGHT".into();
        assert!(std::env::var_os(&profile.api_key_env).is_none());
        let request = retained_declaration();
        let prepared = prepare_provider_request(&request, &profile).unwrap();
        let store = TestCheckpointStore::default();
        let wire = NoSend(AtomicUsize::new(0));
        let error = complete_provider_request_with_wire(
            &store,
            "missing-credential",
            &request,
            &prepared,
            None,
            &wire,
        )
        .unwrap_err();
        assert!(matches!(error, ProviderError::Credential { .. }));
        assert!(store.0.lock().unwrap().is_empty());
        assert_eq!(wire.0.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn local_mine_provider_interrupted_send_is_durable_and_not_retried() {
        struct InterruptedWire<'a> {
            store: &'a TestCheckpointStore,
            key: String,
            attempts: AtomicUsize,
            saw_running_before_send: std::sync::atomic::AtomicBool,
        }
        impl ProviderWire for InterruptedWire<'_> {
            fn send_once(
                &self,
                _: &MineProviderProfileV2,
                _: &[u8],
                _: &SecretBytes,
            ) -> Result<ProviderResponseV2, ProviderError> {
                self.attempts.fetch_add(1, Ordering::SeqCst);
                let durable = self
                    .store
                    .load(&self.key)
                    .map_err(ProviderError::Persistence)?
                    .ok_or(ProviderError::Invalid("attempt precedes send"))?;
                let durable = ProviderRequestCheckpointV2::decode_canonical(&durable)?;
                if durable.state == ProviderRequestStateV2::Running && durable.response.is_none() {
                    self.saw_running_before_send.store(true, Ordering::SeqCst);
                }
                Err(ProviderError::Invalid(
                    "interrupted transport has no response",
                ))
            }
        }
        let mut profile = MineProviderProfileV2::from_toml(DEEPSEEK_CONFIG, "deepseek").unwrap();
        profile.api_key_env = "ALFARS_LOCAL_MINE_ABSENT_CREDENTIAL_INTERRUPT".into();
        assert!(std::env::var_os(&profile.api_key_env).is_none());
        let temporary = tempfile::tempdir().unwrap();
        let env_file = temporary.path().join(".env");
        // Real platform metadata exercises transport control flow; no API key or
        // invented provider response is used and no network operation occurs.
        write_private_env_file(
            &env_file,
            &format!("{}={}\n", profile.api_key_env, std::env::consts::ARCH),
        );
        let request = retained_declaration();
        let prepared = prepare_provider_request(&request, &profile).unwrap();
        let owner = "local-mine-provider-interrupted-send";
        let store = TestCheckpointStore::default();
        let wire = InterruptedWire {
            store: &store,
            key: prepared.checkpoint_key(owner).unwrap(),
            attempts: AtomicUsize::new(0),
            saw_running_before_send: std::sync::atomic::AtomicBool::new(false),
        };
        let error = complete_provider_request_with_wire(
            &store,
            owner,
            &request,
            &prepared,
            Some(&env_file),
            &wire,
        )
        .unwrap_err();
        assert!(wire.saw_running_before_send.load(Ordering::SeqCst));
        assert!(error.requires_reconciliation());
        let persisted = store.load(&wire.key).unwrap().unwrap();
        // Remove the runtime credential source before observing the durable attempt.
        std::fs::remove_file(env_file).unwrap();
        let error =
            complete_provider_request_with_wire(&store, owner, &request, &prepared, None, &wire)
                .unwrap_err();
        assert!(error.requires_reconciliation());
        assert_eq!(wire.attempts.load(Ordering::SeqCst), 1);
        assert_eq!(store.load(&wire.key).unwrap().unwrap(), persisted);
    }

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct AuthenticCapture {
        request: MineRunRequest,
        profile: MineProviderProfileV2,
        response: ProviderResponseV2,
    }

    #[test]
    #[ignore = "requires ALFARS_MINE_PROVIDER_CAPTURE from the single separately invoked live request"]
    fn local_mine_provider_attempt_recovery() {
        let path = std::env::var_os("ALFARS_MINE_PROVIDER_CAPTURE")
            .expect("authentic capture path is explicit");
        let bytes = read_bounded(std::fs::File::open(path).unwrap(), MAX_CHECKPOINT_BYTES).unwrap();
        let mut capture: AuthenticCapture =
            serde_json::from_slice(&bytes).expect("authentic capture envelope");
        let actual = prepare_provider_request(&capture.request, &capture.profile).unwrap();
        capture.profile.api_key_env = "ALFARS_LOCAL_MINE_ABSENT_CREDENTIAL_REPLAY".into();
        assert!(std::env::var_os(&capture.profile.api_key_env).is_none());
        let prepared = prepare_provider_request(&capture.request, &capture.profile).unwrap();
        assert_eq!(actual.body, prepared.body);
        assert_ne!(
            actual.plan.profile_fingerprint,
            prepared.plan.profile_fingerprint
        );
        let owner = "local-mine-provider-authentic-replay";
        let key = prepared.checkpoint_key(owner).unwrap();
        let store = TestCheckpointStore::default();
        let received = ProviderRequestCheckpointV2 {
            format_version: FORMAT,
            owner: owner.into(),
            plan: prepared.plan.clone(),
            response: Some(capture.response.clone()),
            state: ProviderRequestStateV2::Received,
            deterministic_fingerprint: String::new(),
        }
        .seal()
        .unwrap();
        store
            .insert_if_absent(&key, &received.encode_canonical().unwrap())
            .unwrap();
        let wire = NoSend(AtomicUsize::new(0));
        let first = complete_provider_request_with_wire(
            &store,
            owner,
            &capture.request,
            &prepared,
            None,
            &wire,
        )
        .unwrap();
        assert!(first.accepted_count > 0);
        let completed_bytes = store.load(&key).unwrap().unwrap();
        let replay = complete_provider_request_with_wire(
            &store,
            owner,
            &capture.request,
            &prepared,
            None,
            &wire,
        )
        .unwrap();
        assert_eq!(first, replay);
        assert_eq!(wire.0.load(Ordering::SeqCst), 0);
        assert_eq!(
            first.response_fingerprint,
            capture.response.deterministic_fingerprint().unwrap()
        );
        assert_eq!(
            ProviderSourceBatchV2::decode_canonical(&first.encode_canonical().unwrap()).unwrap(),
            first
        );
        let completed = ProviderRequestCheckpointV2::decode_canonical(&completed_bytes).unwrap();
        assert_eq!(
            completed.response.as_ref(),
            Some(&capture.response),
            "completed state retains exact authentic bytes"
        );

        let mut truncated = capture.response.clone();
        truncated.body.truncate(truncated.body.len() / 2);
        truncated.body_complete = false;
        assert!(decode_provider_source(&truncated, &capture.request, &prepared).is_err());
        let mut malformed = capture.response.clone();
        malformed.body.pop();
        assert!(decode_provider_source(&malformed, &capture.request, &prepared).is_err());
        let mut mismatch = prepared.clone();
        mismatch
            .plan
            .profile
            .expected_returned_model
            .push_str("-mismatch");
        assert!(decode_provider_source(&capture.response, &capture.request, &mismatch).is_err());
        let mut length = capture.response.clone();
        let mut outer: serde_json::Value = serde_json::from_slice(&length.body).unwrap();
        outer["choices"][0]["finish_reason"] = "length".into();
        length.body = serde_json::to_vec(&outer).unwrap();
        assert!(decode_provider_source(&length, &capture.request, &prepared).is_err());
        outer["choices"][0]["finish_reason"] = "stop".into();
        outer["usage"]["total_tokens"] = (-1).into();
        length.body = serde_json::to_vec(&outer).unwrap();
        assert!(decode_provider_source(&length, &capture.request, &prepared).is_err());

        let mut failed_received = received;
        failed_received.response = Some(malformed);
        failed_received = failed_received.seal().unwrap();
        let failed_bytes = failed_received.encode_canonical().unwrap();
        store
            .0
            .lock()
            .unwrap()
            .insert(key.clone(), failed_bytes.clone());
        assert!(
            complete_provider_request_with_wire(
                &store,
                owner,
                &capture.request,
                &prepared,
                None,
                &wire
            )
            .is_err()
        );
        assert_eq!(store.load(&key).unwrap().unwrap(), failed_bytes);
        assert_eq!(wire.0.load(Ordering::SeqCst), 0);

        for (ordinal, response, profile) in [
            (0, truncated, capture.profile.clone()),
            (1, capture.response.clone(), {
                let mut profile = capture.profile.clone();
                profile.expected_returned_model.push_str("-mismatch");
                profile
            }),
            (2, length, capture.profile.clone()),
        ] {
            let prepared = prepare_provider_request(&capture.request, &profile).unwrap();
            let owner = format!("local-mine-provider-invalid-receipt-{ordinal}");
            let key = prepared.checkpoint_key(&owner).unwrap();
            let received = ProviderRequestCheckpointV2 {
                format_version: FORMAT,
                owner: owner.clone(),
                plan: prepared.plan.clone(),
                response: Some(response),
                state: ProviderRequestStateV2::Received,
                deterministic_fingerprint: String::new(),
            }
            .seal()
            .unwrap();
            let bytes = received.encode_canonical().unwrap();
            assert!(store.insert_if_absent(&key, &bytes).unwrap());
            for _ in 0..2 {
                let error = complete_provider_request_with_wire(
                    &store,
                    &owner,
                    &capture.request,
                    &prepared,
                    None,
                    &wire,
                )
                .unwrap_err();
                assert!(
                    !error.requires_reconciliation(),
                    "received outcome is known"
                );
                assert_eq!(store.load(&key).unwrap().unwrap(), bytes);
            }
        }
        assert_eq!(wire.0.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn provider_selection_load_profile_validates_and_loads_toml() {
        let dir = tempfile::tempdir().unwrap();
        let config_path = dir.path().join("providers.toml");
        std::fs::write(&config_path, DEEPSEEK_CONFIG).unwrap();

        let selection = MineProviderSelection {
            config_path: config_path.to_str().unwrap().to_string(),
            profile_name: "deepseek".into(),
        };
        let profile = selection.load_profile().unwrap();
        assert_eq!(profile.name, "deepseek");
        assert_eq!(profile.model, "deepseek-flash");

        let blank_path = MineProviderSelection {
            config_path: "   ".into(),
            profile_name: "deepseek".into(),
        };
        assert!(matches!(
            blank_path.load_profile(),
            Err(ProviderError::Invalid(_))
        ));

        let blank_name = MineProviderSelection {
            config_path: config_path.to_str().unwrap().to_string(),
            profile_name: " ".into(),
        };
        assert!(matches!(
            blank_name.load_profile(),
            Err(ProviderError::Invalid(_))
        ));
    }

    #[test]
    fn inspect_and_verify_completed_provider_source_are_read_only_and_fail_closed() {
        // Synthetic protocol fixture verifying read-only checkpoint inspection and
        // completed-source verification without performing any network or write I/O.
        struct ReadOnlyStore {
            inner: TestCheckpointStore,
            writes: AtomicUsize,
        }
        impl ProviderCheckpointStore for ReadOnlyStore {
            fn load(&self, key: &str) -> Result<Option<Vec<u8>>, String> {
                self.inner.load(key)
            }
            fn insert_if_absent(&self, _key: &str, _bytes: &[u8]) -> Result<bool, String> {
                self.writes.fetch_add(1, Ordering::SeqCst);
                Err("read-only inspection must never write".into())
            }
            fn compare_exchange(
                &self,
                _key: &str,
                _expected: &[u8],
                _next: &[u8],
            ) -> Result<bool, String> {
                self.writes.fetch_add(1, Ordering::SeqCst);
                Err("read-only inspection must never compare_exchange".into())
            }
        }

        let profile = MineProviderProfileV2::from_toml(DEEPSEEK_CONFIG, "deepseek").unwrap();
        let request = retained_declaration();
        let prepared = prepare_provider_request(&request, &profile).unwrap();
        let owner = "inspect-verify-owner";
        let key = prepared.checkpoint_key(owner).unwrap();

        let store = ReadOnlyStore {
            inner: TestCheckpointStore::default(),
            writes: AtomicUsize::new(0),
        };
        assert_eq!(
            inspect_provider_checkpoint(&store, owner, &request, &profile).unwrap(),
            None
        );

        let running = ProviderRequestCheckpointV2 {
            format_version: FORMAT,
            owner: owner.into(),
            plan: prepared.plan.clone(),
            response: None,
            state: ProviderRequestStateV2::Running,
            deterministic_fingerprint: String::new(),
        }
        .seal()
        .unwrap();
        store
            .inner
            .0
            .lock()
            .unwrap()
            .insert(key.clone(), running.encode_canonical().unwrap());
        let observed = inspect_provider_checkpoint(&store, owner, &request, &profile)
            .unwrap()
            .unwrap();
        assert_eq!(observed, running);

        // Synthetic protocol response matching profile.expected_returned_model.
        let body = serde_json::to_vec(&serde_json::json!({
            "id": "resp-synthetic-protocol",
            "model": "deepseek-flash",
            "choices": [{
                "finish_reason": "stop",
                "message": {
                    "content": "{\"candidates\":[{\"expression\":\"1d:close + 1d:volume\",\"rationale\":\"fixture\"}],\"error\":null}"
                }
            }],
            "usage": null
        }))
        .unwrap();
        let response = ProviderResponseV2 {
            status: 200,
            body,
            body_complete: true,
        };
        let source = decode_provider_source(&response, &request, &prepared).unwrap();

        // Running checkpoint must be rejected by verify_completed_provider_source.
        assert!(matches!(
            verify_completed_provider_source(&store, owner, &request, &profile, &source),
            Err(ProviderError::Invalid(_))
        ));

        // Completed checkpoint matching source succeeds.
        let completed = ProviderRequestCheckpointV2 {
            format_version: FORMAT,
            owner: owner.into(),
            plan: prepared.plan.clone(),
            response: Some(response),
            state: ProviderRequestStateV2::Completed {
                source_batch: Box::new(source.clone()),
            },
            deterministic_fingerprint: String::new(),
        }
        .seal()
        .unwrap();
        store
            .inner
            .0
            .lock()
            .unwrap()
            .insert(key.clone(), completed.encode_canonical().unwrap());
        assert_eq!(
            inspect_provider_checkpoint(&store, owner, &request, &profile)
                .unwrap()
                .unwrap(),
            completed
        );
        verify_completed_provider_source(&store, owner, &request, &profile, &source).unwrap();

        // Tampered expected_source fails closed.
        let mut altered_source = source.clone();
        altered_source.provider_response_id = "resp-other".into();
        let altered_source = altered_source.seal().unwrap();
        assert!(matches!(
            verify_completed_provider_source(&store, owner, &request, &profile, &altered_source),
            Err(ProviderError::Invalid(_))
        ));

        // Tampered owner inside checkpoint fails closed.
        let wrong_owner = ProviderRequestCheckpointV2 {
            owner: "other-owner".into(),
            deterministic_fingerprint: String::new(),
            ..completed
        }
        .seal()
        .unwrap();
        store
            .inner
            .0
            .lock()
            .unwrap()
            .insert(key, wrong_owner.encode_canonical().unwrap());
        assert!(matches!(
            inspect_provider_checkpoint(&store, owner, &request, &profile),
            Err(ProviderError::Invalid(_))
        ));
        assert!(matches!(
            verify_completed_provider_source(&store, owner, &request, &profile, &source),
            Err(ProviderError::Invalid(_))
        ));

        // Zero writes ever attempted during inspection/verification.
        assert_eq!(store.writes.load(Ordering::SeqCst), 0);
    }

    #[cfg(unix)]
    #[test]
    fn provider_from_config_file_rejects_symlinks_and_fifos() {
        use std::os::unix::fs::symlink;

        let dir = tempfile::tempdir().unwrap();
        let real = dir.path().join("providers.toml");
        std::fs::write(&real, DEEPSEEK_CONFIG).unwrap();
        assert!(MineProviderProfileV2::from_config_file(&real, "deepseek").is_ok());

        let link = dir.path().join("providers_link.toml");
        symlink(&real, &link).unwrap();
        assert!(matches!(
            MineProviderProfileV2::from_config_file(&link, "deepseek"),
            Err(ProviderError::Invalid(_))
        ));

        let fifo = dir.path().join("providers.fifo");
        assert!(
            std::process::Command::new("mkfifo")
                .arg(&fifo)
                .status()
                .unwrap()
                .success()
        );
        assert!(matches!(
            MineProviderProfileV2::from_config_file(&fifo, "deepseek"),
            Err(ProviderError::Invalid(_))
        ));
    }
}
