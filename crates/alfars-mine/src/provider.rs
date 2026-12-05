//! Named, versioned provider requests for the durable local mining workflow.
//!
//! Legacy MineRun and external-source records remain unchanged. The workflow
//! owns the source declaration; its MineRunRequest is only a scoring adapter.

use std::collections::BTreeMap;
use std::fmt;
use std::io::Read;
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use zeroize::Zeroizing;

use alfars_core::time::Timestamp;
use alfars_expr::OperatorRegistry;

use super::{
    CandidateExpr, MineExternalCandidateDisposition, MineExternalCandidateEvidence, MineRunRequest,
    MineRunSourceDecl, SourceKind, SourceProvenance, mine_task_allocation_plan,
};

const FORMAT: u16 = 2;
const MAX_RESPONSE_BYTES: u64 = 1_048_576;
const MAX_CONFIG_BYTES: usize = 4_194_304;
const MAX_ENV_BYTES: usize = 1_048_576;
const MAX_SECRET_BYTES: usize = 16_384;
const MAX_CHECKPOINT_BYTES: usize = 16 * MAX_RESPONSE_BYTES as usize + 65_536;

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

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProviderError {
    Invalid(&'static str),
    Resource(&'static str),
    Credential {
        profile: String,
        variable: String,
        detail: &'static str,
    },
    Persistence(String),
    Ambiguous(String),
}

impl fmt::Display for ProviderError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(message) | Self::Resource(message) => formatter.write_str(message),
            Self::Credential {
                profile,
                variable,
                detail,
            } => {
                write!(
                    formatter,
                    "provider {profile}, credential variable {variable}: {detail}"
                )
            }
            Self::Persistence(message) => write!(formatter, "provider persistence: {message}"),
            Self::Ambiguous(key) => {
                write!(formatter, "provider request requires reconciliation: {key}")
            }
        }
    }
}

impl std::error::Error for ProviderError {}

impl ProviderError {
    pub fn requires_reconciliation(&self) -> bool {
        matches!(self, Self::Ambiguous(_))
    }
}

impl MineProviderProfileV2 {
    pub fn from_config_file(path: &Path, name: &str) -> Result<Self, ProviderError> {
        let file = std::fs::File::open(path)
            .map_err(|_| ProviderError::Invalid("provider configuration cannot be opened"))?;
        let bytes = read_bounded(file, MAX_CONFIG_BYTES)?;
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
        fingerprint_value("alfars.mine.provider-profile.v2\0", self)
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
            fingerprint_value("alfars.mine.provider-owner.v2\0", &(owner, &self.plan))?
        ))
    }

    pub fn planned_peak_bytes(&self) -> u64 {
        self.plan.planned_peak_bytes
    }

    pub fn checkpoint_byte_cap(&self) -> u64 {
        self.plan.profile.max_response_bytes * 16 + 65_536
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
    let dates = |range: alfars_core::time::DateRange| {
        let fmt = |d: alfars_core::time::Date| {
            chrono::NaiveDate::try_from(d)
                .map(|nd| nd.to_string())
                .unwrap_or_else(|_| format!("day-{}", d.days()))
        };
        (fmt(range.start()), fmt(range.end()))
    };
    let user = serde_json::to_string(&ProviderPrompt {
        objective: &request.objective,
        fields: &request.fields,
        operators: &request.operators,
        train_window: dates(request.train),
        validation_window: dates(request.validation),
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
                content: super::llm::SYSTEM_PROMPT,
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
    // Covers raw bytes, JSON byte-array expansion, both CAS owners, decoded
    // text/candidates and replay comparison, including cap+1 read detection.
    let planned_peak_bytes = profile
        .max_response_bytes
        .checked_mul(48)
        .and_then(|value| value.checked_add((body.len() as u64).checked_mul(8)?))
        .and_then(|value| value.checked_add(262_144 + MAX_ENV_BYTES as u64))
        .and_then(|value| value.checked_add(baseline))
        .ok_or(ProviderError::Resource(
            "provider allocation accounting overflow",
        ))?;
    if planned_peak_bytes > request.max_task_allocation_bytes {
        return Err(ProviderError::Resource(
            "provider response/checkpoint allocation exceeds cap",
        ));
    }
    Ok(PreparedProviderRequestV2 {
        plan: MineProviderRequestPlanV2 {
            format_version: FORMAT,
            profile: profile.clone(),
            profile_fingerprint: profile.deterministic_fingerprint()?,
            request_fingerprint: request
                .deterministic_fingerprint()
                .map_err(|_| ProviderError::Invalid("provider request identity failed"))?,
            prompt_hash: fingerprint_value(
                "alfars.mine.provider-prompt.v2\0",
                &(super::llm::SYSTEM_PROMPT, user),
            )?,
            request_body_fingerprint: fingerprint("alfars.mine.provider-body.v2\0", &body),
            planned_peak_bytes,
        },
        body,
    })
}

pub struct ProviderSecret(Zeroizing<Vec<u8>>);

impl fmt::Debug for ProviderSecret {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("ProviderSecret([REDACTED])")
    }
}

impl ProviderSecret {
    fn from_value(value: &str) -> Result<Self, ProviderError> {
        let value = value.trim();
        if value.is_empty()
            || value.len() > MAX_SECRET_BYTES
            || !value.bytes().all(|byte| (b'!'..=b'~').contains(&byte))
        {
            return Err(ProviderError::Invalid(
                "selected provider credential is empty, oversized or invalid",
            ));
        }
        Ok(Self(Zeroizing::new(value.as_bytes().to_vec())))
    }

    fn authorization_header(&self) -> Result<reqwest::header::HeaderValue, ProviderError> {
        let mut bytes = Zeroizing::new(Vec::with_capacity(self.0.len() + 7));
        bytes.extend_from_slice(b"Bearer ");
        bytes.extend_from_slice(&self.0);
        let mut header = reqwest::header::HeaderValue::from_bytes(&bytes)
            .map_err(|_| ProviderError::Invalid("provider credential is not header-safe"))?;
        header.set_sensitive(true);
        Ok(header)
    }
}

fn load_credential(
    profile: &MineProviderProfileV2,
    env_file: Option<&Path>,
) -> Result<ProviderSecret, ProviderError> {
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
) -> Result<ProviderSecret, ProviderError> {
    match std::env::var(&profile.api_key_env) {
        Ok(value) => return ProviderSecret::from_value(&Zeroizing::new(value)),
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
    let file = std::fs::File::open(path)
        .map_err(|_| ProviderError::Invalid("explicit provider dotenv file cannot be opened"))?;
    let bytes = Zeroizing::new(read_bounded(file, MAX_ENV_BYTES)?);
    let text = std::str::from_utf8(&bytes)
        .map_err(|_| ProviderError::Invalid("provider dotenv file must be UTF-8"))?;
    parse_literal_credential(text, &profile.api_key_env)
}

fn parse_literal_credential(text: &str, name: &str) -> Result<ProviderSecret, ProviderError> {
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
        selected = Some(ProviderSecret::from_value(literal)?);
    }
    selected.ok_or(ProviderError::Invalid(
        "selected provider credential is absent from dotenv file",
    ))
}

fn read_bounded(reader: impl Read, cap: usize) -> Result<Vec<u8>, ProviderError> {
    let maximum = cap
        .checked_add(1)
        .ok_or(ProviderError::Resource("provider bounded read overflow"))?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(maximum)
        .map_err(|_| ProviderError::Resource("provider bounded read allocation failed"))?;
    reader
        .take(maximum as u64)
        .read_to_end(&mut bytes)
        .map_err(|_| ProviderError::Invalid("provider bounded input read failed"))?;
    if bytes.len() > cap {
        return Err(ProviderError::Resource(
            "provider bounded input exceeds cap",
        ));
    }
    Ok(bytes)
}

fn fingerprint(domain: &str, bytes: &[u8]) -> String {
    let mut digest = Sha256::new();
    digest.update(domain.as_bytes());
    digest.update((bytes.len() as u64).to_be_bytes());
    digest.update(bytes);
    format!("{:x}", digest.finalize())
}

fn fingerprint_value(domain: &str, value: &impl Serialize) -> Result<String, ProviderError> {
    serde_json::to_vec(value)
        .map(|bytes| fingerprint(domain, &bytes))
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
        fingerprint_value("alfars.mine.provider-response.v2\0", self)
    }
}

pub trait ProviderWire: Send + Sync {
    fn send_once(
        &self,
        profile: &MineProviderProfileV2,
        body: &[u8],
        secret: &ProviderSecret,
    ) -> Result<ProviderResponseV2, ProviderError>;
}

struct ReqwestProviderWire;

impl ProviderWire for ReqwestProviderWire {
    fn send_once(
        &self,
        profile: &MineProviderProfileV2,
        body: &[u8],
        secret: &ProviderSecret,
    ) -> Result<ProviderResponseV2, ProviderError> {
        let client = reqwest::blocking::Client::builder()
            .timeout(std::time::Duration::from_micros(profile.timeout_micros))
            .redirect(reqwest::redirect::Policy::none())
            .retry(reqwest::retry::never())
            .build()
            .map_err(|_| ProviderError::Invalid("provider HTTP client construction failed"))?;
        let mut response = client
            .post(&profile.endpoint)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .header(
                reqwest::header::AUTHORIZATION,
                secret.authorization_header()?,
            )
            .body(body.to_vec())
            .send()
            .map_err(|_| ProviderError::Invalid("provider HTTP outcome is unavailable"))?;
        let status = response.status().as_u16();
        let expected_length = response.content_length();
        let cap = profile.max_response_bytes as usize;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(cap + 1)
            .map_err(|_| ProviderError::Resource("provider response allocation failed"))?;
        let mut buffer = [0u8; 8192];
        let mut body_complete = loop {
            let remaining = cap + 1 - bytes.len();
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
        if bytes.len() > cap || expected_length.is_some_and(|length| length != bytes.len() as u64) {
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
            fingerprint_value("alfars.mine.provider-source.v2\0", &self)?;
        self.validate()?;
        Ok(self)
    }

    pub fn validate(&self) -> Result<(), ProviderError> {
        let accepted = self
            .candidates
            .iter()
            .filter(|row| {
                matches!(
                    row.disposition,
                    MineExternalCandidateDisposition::Accepted { .. }
                )
            })
            .count() as u64;
        let mut unsigned = self.clone();
        unsigned.deterministic_fingerprint.clear();
        if self.format_version != FORMAT
            || !profile_name_valid(&self.provider)
            || !bounded_text(&self.requested_model, 128)
            || !bounded_text(&self.expected_returned_model, 128)
            || self.returned_model != self.expected_returned_model
            || !bounded_text(&self.provider_response_id, 4096)
            || self.finish_reason != "stop"
            || [&self.request_fingerprint, &self.profile_fingerprint, &self.prompt_hash,
                &self.request_body_fingerprint, &self.response_fingerprint].iter().any(|value| !is_digest(value))
            || self.candidates.is_empty()
            || self.candidates.len() > 16
            || self.candidates.iter().enumerate().any(|(ordinal, row)| {
                row.ordinal != ordinal as u64
                    || matches!(&row.disposition, MineExternalCandidateDisposition::Accepted { canonical_expression } if canonical_expression.is_empty() || row.expression.trim().is_empty())
            })
            || self.accepted_count != accepted
            || self.rejected_count != self.candidates.len() as u64 - accepted
            || self.deterministic_fingerprint != fingerprint_value("alfars.mine.provider-source.v2\0", &unsigned)?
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
            fingerprint_value("alfars.mine.provider-checkpoint.v2\0", &self)?;
        self.validate()?;
        Ok(self)
    }

    pub fn validate(&self) -> Result<(), ProviderError> {
        self.plan.profile.validate()?;
        let response_valid = self.response.as_ref().is_some_and(|response| {
            (100..=599).contains(&response.status)
                && response.body.len() as u64 <= self.plan.profile.max_response_bytes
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
            .any(|value| !is_digest(value))
            || self.plan.planned_peak_bytes == 0
            || !state_valid
            || self.deterministic_fingerprint
                != fingerprint_value("alfars.mine.provider-checkpoint.v2\0", &unsigned)?
        {
            return Err(ProviderError::Invalid("invalid provider checkpoint owner"));
        }
        Ok(())
    }

    pub fn encode_canonical(&self) -> Result<Vec<u8>, ProviderError> {
        self.validate()?;
        let bytes = serde_json::to_vec(self)
            .map_err(|_| ProviderError::Invalid("provider checkpoint encoding failed"))?;
        if bytes.len() as u64 > self.plan.profile.max_response_bytes * 16 + 65_536 {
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

fn is_digest(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

#[derive(Deserialize)]
struct ProviderChatResponse {
    id: String,
    model: String,
    choices: Vec<ProviderChatChoice>,
    usage: Option<ProviderTokenUsageV2>,
}

#[derive(Deserialize)]
struct ProviderChatChoice {
    finish_reason: String,
    message: ProviderChatMessage,
}

#[derive(Deserialize)]
struct ProviderChatMessage {
    content: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ProviderCandidateEnvelope {
    candidates: Vec<ProviderRawCandidate>,
    error: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ProviderRawCandidate {
    expression: String,
    rationale: Option<String>,
}

fn decode_provider_source(
    response: &ProviderResponseV2,
    request: &MineRunRequest,
    prepared: &PreparedProviderRequestV2,
) -> Result<ProviderSourceBatchV2, ProviderError> {
    if response.body.len() as u64 > prepared.plan.profile.max_response_bytes
        || !response.body_complete
    {
        return Err(ProviderError::Resource(
            "provider response body is incomplete or exceeds cap",
        ));
    }
    if !(200..=299).contains(&response.status) {
        return Err(ProviderError::Invalid(
            "provider returned non-success HTTP status",
        ));
    }
    let outer: ProviderChatResponse = serde_json::from_slice(&response.body)
        .map_err(|_| ProviderError::Invalid("provider response JSON or token usage is invalid"))?;
    if !bounded_text(&outer.id, 4096)
        || outer.model != prepared.plan.profile.expected_returned_model
        || outer.choices.len() != 1
        || outer.choices[0].finish_reason != "stop"
    {
        return Err(ProviderError::Invalid(
            "provider response model, identity or finish contract mismatch",
        ));
    }
    let inner: ProviderCandidateEnvelope = serde_json::from_str(&outer.choices[0].message.content)
        .map_err(|_| ProviderError::Invalid("provider candidate JSON is invalid"))?;
    if inner.error.is_some()
        || inner.candidates.is_empty()
        || inner.candidates.len() as u64 > prepared.plan.profile.max_candidates
    {
        return Err(ProviderError::Invalid(
            "provider candidate envelope violates bounds",
        ));
    }
    let registry = OperatorRegistry::platform();
    let candidates = inner
        .candidates
        .into_iter()
        .enumerate()
        .map(|(ordinal, candidate)| MineExternalCandidateEvidence {
            ordinal: ordinal as u64,
            disposition: super::llm::classify_candidate(&candidate.expression, request, &registry),
            expression: candidate.expression,
            rationale: candidate.rationale,
        })
        .collect::<Vec<_>>();
    let accepted_count = candidates
        .iter()
        .filter(|row| {
            matches!(
                row.disposition,
                MineExternalCandidateDisposition::Accepted { .. }
            )
        })
        .count() as u64;
    ProviderSourceBatchV2 {
        format_version: FORMAT,
        request_fingerprint: prepared.plan.request_fingerprint.clone(),
        profile_fingerprint: prepared.plan.profile_fingerprint.clone(),
        provider: prepared.plan.profile.name.clone(),
        requested_model: prepared.plan.profile.model.clone(),
        expected_returned_model: prepared.plan.profile.expected_returned_model.clone(),
        returned_model: outer.model,
        provider_response_id: outer.id,
        finish_reason: outer.choices[0].finish_reason.clone(),
        prompt_hash: prepared.plan.prompt_hash.clone(),
        request_body_fingerprint: prepared.plan.request_body_fingerprint.clone(),
        response_fingerprint: response.deterministic_fingerprint()?,
        usage: outer.usage,
        rejected_count: candidates.len() as u64 - accepted_count,
        accepted_count,
        candidates,
        deterministic_fingerprint: String::new(),
    }
    .seal()
}

pub fn accepted_provider_candidates(source: &ProviderSourceBatchV2) -> Vec<CandidateExpr> {
    source
        .candidates
        .iter()
        .filter_map(|row| match &row.disposition {
            MineExternalCandidateDisposition::Accepted { .. } => Some(CandidateExpr {
                expression: row.expression.clone(),
                provenance: SourceProvenance {
                    source: SourceKind::ExternalModel,
                    request_id: source.provider_response_id.clone(),
                    model_version: Some(source.returned_model.clone()),
                    prompt_hash: Some(source.prompt_hash.clone()),
                    at: Timestamp::from_micros(0),
                },
                metadata: vec![("source_ordinal".into(), row.ordinal.to_string())],
            }),
            MineExternalCandidateDisposition::Rejected { .. } => None,
        })
        .collect()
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

pub fn complete_provider_request_with_wire(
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

fn observe_provider_checkpoint(
    store: &dyn ProviderCheckpointStore,
    key: &str,
    owner: &str,
    request: &MineRunRequest,
    prepared: &PreparedProviderRequestV2,
    bytes: &[u8],
) -> Result<ProviderSourceBatchV2, ProviderError> {
    if bytes.len() as u64 > prepared.checkpoint_byte_cap() {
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
    if checkpoint.state == ProviderRequestStateV2::Running {
        return Err(ProviderError::Ambiguous(key.into()));
    }
    let response = checkpoint
        .response
        .as_ref()
        .ok_or(ProviderError::Invalid("provider receipt has no response"))?;
    let source = decode_provider_source(response, request, prepared)?;
    match &checkpoint.state {
        ProviderRequestStateV2::Completed { source_batch } => {
            if **source_batch != source {
                return Err(ProviderError::Invalid(
                    "provider completed source differs from retained response",
                ));
            }
        }
        ProviderRequestStateV2::Received => {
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
        ProviderRequestStateV2::Running => {
            unreachable!("Running was rejected before response parsing")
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
#[path = "provider_tests.rs"]
mod tests;
