//! Configurable OpenAI-compatible external Mine source.
//!
//! This module owns only transport, credential, prompt, response, and paid-
//! request checkpoint mechanics. Candidate scoring is shared with GP in
//! `execution`; secrets and graph-private request ids never enter MineRun.

use std::fmt;
use std::io::Read;
#[cfg(any(unix, windows))]
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use alfars_core::time::Timestamp;
use alfars_expr::{OperatorRegistry, parse_checked_expression};
use alfars_persistence::{
    Checkpoint, CheckpointInsert, CheckpointStore, PersistenceError, PersistenceStore,
};

use super::run::local_external_request_id;
use super::{
    CandidateExpr, MineExternalCandidateDisposition, MineExternalCandidateEvidence,
    MineExternalCandidateRejection, MineExternalModelDecl, MineExternalRequestCheckpoint,
    MineExternalRequestPlan, MineExternalRequestState, MineExternalSourceBatch, MineRunRequest,
    SourceKind, SourceProvenance, mine_task_allocation_plan,
};

pub const SYSTEM_PROMPT: &str = "You generate quantitative factor expressions for alfars. Return one JSON object with exactly this shape: {\"candidates\":[{\"expression\":\"ts_mean(1d:close, 5)\",\"rationale\":\"optional text\"}],\"error\":null}. Use only the supplied fields and operators. Do not return Markdown, prose outside JSON, or any field other than candidates and error.";
#[cfg(test)]
#[path = "provider_v1_witness.rs"]
mod v1_compatibility_witness;
#[cfg(any(unix, windows))]
const MAX_SECRET_BYTES: usize = 16_384;
const MAX_EXPR_DEPTH: usize = 6;

#[derive(Debug)]
pub enum ExternalRuntimeError {
    Invalid(&'static str),
    Resource(&'static str),
    Ambiguous(String),
    Persistence(PersistenceError),
}

impl From<PersistenceError> for ExternalRuntimeError {
    fn from(value: PersistenceError) -> Self {
        Self::Persistence(value)
    }
}

#[derive(Clone)]
pub struct PreparedExternalRequest {
    pub plan: MineExternalRequestPlan,
    body: Vec<u8>,
}

impl PreparedExternalRequest {
    pub fn body_len(&self) -> usize {
        self.body.len()
    }
}

#[derive(Serialize)]
struct MineExternalPrompt<'a> {
    objective: &'a str,
    fields: &'a [String],
    operators: &'a [String],
    train_window: (String, String),
    validation_window: (String, String),
    final_holdout_window: Option<(String, String)>,
    budget: u64,
    max_candidates: u64,
    instruction: &'a str,
}

#[derive(Serialize)]
struct MineExternalMessage<'a> {
    role: &'a str,
    content: &'a str,
}

#[derive(Serialize)]
struct MineExternalResponseFormat<'a> {
    #[serde(rename = "type")]
    kind: &'a str,
}

#[derive(Serialize)]
struct MineExternalRequestBody<'a> {
    model: &'a str,
    messages: [MineExternalMessage<'a>; 2],
    response_format: MineExternalResponseFormat<'a>,
    max_tokens: u64,
    temperature: f64,
    stream: bool,
}

#[derive(Deserialize)]
struct ChatResponse {
    id: String,
    model: String,
    choices: Vec<ChatChoice>,
}

#[derive(Deserialize)]
struct ChatChoice {
    finish_reason: String,
    message: ChatMessage,
}

#[derive(Deserialize)]
struct ChatMessage {
    content: String,
}

#[derive(Deserialize)]
struct CandidateEnvelope {
    candidates: Vec<RawCandidate>,
    #[serde(default)]
    error: Option<String>,
}

#[derive(Deserialize)]
struct RawCandidate {
    expression: String,
    #[serde(default)]
    rationale: Option<String>,
}

pub fn prepare_external_request(
    request: &MineRunRequest,
    declaration: &MineExternalModelDecl,
) -> Result<PreparedExternalRequest, ExternalRuntimeError> {
    request
        .validate()
        .map_err(|_| ExternalRuntimeError::Invalid("invalid Mine request"))?;
    declaration
        .validate()
        .map_err(|_| ExternalRuntimeError::Invalid("invalid external declaration"))?;
    let prompt = MineExternalPrompt {
        objective: &request.objective,
        fields: &request.fields,
        operators: &request.operators,
        train_window: date_range(request.train),
        validation_window: date_range(request.validation),
        final_holdout_window: request.test.map(date_range),
        budget: request.budget,
        max_candidates: declaration.max_candidates,
        instruction: &declaration.request_template,
    };
    let user = serde_json::to_string(&prompt)
        .map_err(|_| ExternalRuntimeError::Invalid("prompt serialization failed"))?;
    let body = serde_json::to_vec(&MineExternalRequestBody {
        model: &declaration.model,
        messages: [
            MineExternalMessage {
                role: "system",
                content: SYSTEM_PROMPT,
            },
            MineExternalMessage {
                role: "user",
                content: &user,
            },
        ],
        response_format: MineExternalResponseFormat {
            kind: "json_object",
        },
        max_tokens: declaration.max_tokens,
        temperature: declaration.temperature,
        stream: false,
    })
    .map_err(|_| ExternalRuntimeError::Invalid("request serialization failed"))?;
    mine_task_allocation_plan(request, Some(body.len())).map_err(|_| {
        ExternalRuntimeError::Resource("external request exceeds task allocation cap")
    })?;
    Ok(PreparedExternalRequest {
        plan: MineExternalRequestPlan {
            provider: declaration.provider.clone(),
            endpoint: declaration.endpoint.clone(),
            model: declaration.model.clone(),
            api_key_file: declaration.api_key_file.clone(),
            temperature: declaration.temperature,
            max_tokens: declaration.max_tokens,
            max_candidates: declaration.max_candidates,
            prompt_hash: pair_fingerprint(
                b"alfars.mine.external-prompt\0",
                SYSTEM_PROMPT.as_bytes(),
                user.as_bytes(),
            ),
            request_body_fingerprint: payload_fingerprint(
                b"alfars.mine.external-request-body\0",
                &body,
            ),
            max_response_bytes: declaration.max_response_bytes,
        },
        body,
    })
}

pub trait ExternalWire: Send + Sync {
    fn send_once(
        &self,
        declaration: &MineExternalModelDecl,
        body: &[u8],
        secret: &Secret,
    ) -> Result<Vec<u8>, ExternalRuntimeError>;
}

pub struct ReqwestExternalWire;

impl ExternalWire for ReqwestExternalWire {
    fn send_once(
        &self,
        declaration: &MineExternalModelDecl,
        body: &[u8],
        secret: &Secret,
    ) -> Result<Vec<u8>, ExternalRuntimeError> {
        let client = reqwest::blocking::Client::builder()
            .timeout(std::time::Duration::from_micros(declaration.timeout_micros))
            .redirect(reqwest::redirect::Policy::none())
            .retry(reqwest::retry::never())
            .build()
            .map_err(|_| ExternalRuntimeError::Invalid("HTTP client construction failed"))?;
        let response = client
            .post(&declaration.endpoint)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .header(
                reqwest::header::AUTHORIZATION,
                secret.authorization_header()?,
            )
            .body(body.to_vec())
            .send()
            .map_err(|_| ExternalRuntimeError::Invalid("external request failed"))?;
        if response.status().is_redirection() || !response.status().is_success() {
            return Err(ExternalRuntimeError::Invalid(
                "external provider returned non-success status",
            ));
        }
        if response
            .content_length()
            .is_some_and(|length| length > declaration.max_response_bytes)
        {
            return Err(ExternalRuntimeError::Resource(
                "external response exceeds byte cap",
            ));
        }
        read_bounded(response, declaration.max_response_bytes as usize)
    }
}

pub struct Secret(Vec<u8>);

impl fmt::Debug for Secret {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("Secret([REDACTED])")
    }
}

impl Secret {
    fn authorization_header(&self) -> Result<reqwest::header::HeaderValue, ExternalRuntimeError> {
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(7 + self.0.len())
            .map_err(|_| ExternalRuntimeError::Resource("authorization allocation failed"))?;
        bytes.extend_from_slice(b"Bearer ");
        bytes.extend_from_slice(&self.0);
        let mut value = reqwest::header::HeaderValue::from_bytes(&bytes)
            .map_err(|_| ExternalRuntimeError::Invalid("credential is not header-safe"))?;
        value.set_sensitive(true);
        Ok(value)
    }
}

pub fn load_secret(locator: &str) -> Result<Secret, ExternalRuntimeError> {
    #[cfg(not(any(unix, windows)))]
    {
        let _ = locator;
        Err(ExternalRuntimeError::Invalid(
            "external credential loader is unsupported on this platform",
        ))
    }
    #[cfg(any(unix, windows))]
    {
        use alfars_persistence::fs::credential::{CredentialReadPolicy, read_secret_bytes};

        const POLICY: CredentialReadPolicy = CredentialReadPolicy {
            max_bytes: MAX_SECRET_BYTES,
            allowed_unix_modes: &[0o400, 0o600],
            require_same_owner: true,
            reject_nul_bytes: true,
        };

        let path = expand_home(locator)?;
        let raw = read_secret_bytes(&path, &POLICY).map_err(|error| match error {
            PersistenceError::LimitExceeded(_) => {
                ExternalRuntimeError::Resource("bounded input exceeds cap")
            }
            _ => ExternalRuntimeError::Invalid("credential open, ownership, or mode rejected"),
        })?;
        let bytes = raw.as_slice();
        let start = bytes.iter().position(|byte| !byte.is_ascii_whitespace());
        let end = bytes.iter().rposition(|byte| !byte.is_ascii_whitespace());
        let (Some(start), Some(end)) = (start, end) else {
            return Err(ExternalRuntimeError::Invalid("credential is empty"));
        };
        let mut secret = Vec::new();
        secret
            .try_reserve_exact(end - start + 1)
            .map_err(|_| ExternalRuntimeError::Resource("credential allocation failed"))?;
        secret.extend_from_slice(&bytes[start..=end]);
        Ok(Secret(secret))
    }
}

#[derive(Clone, Copy)]
pub struct ExternalExecution<'a> {
    pub graph_id: &'a str,
    pub graph_submitted_at_micros: u64,
    pub task_id: &'a str,
    pub execution_instance_id: &'a str,
    pub request_fingerprint: &'a str,
}

pub enum ExternalSourcePreflight {
    Completed(Box<MineExternalSourceBatch>),
    Ready(Secret),
}

pub fn preflight_external_source(
    persistence: &PersistenceStore,
    execution: ExternalExecution<'_>,
    declaration: &MineExternalModelDecl,
    prepared: &PreparedExternalRequest,
) -> Result<ExternalSourcePreflight, ExternalRuntimeError> {
    let local_request_id = local_external_request_id(
        execution.graph_id,
        execution.task_id,
        execution.execution_instance_id,
        execution.request_fingerprint,
        &prepared.plan.provider,
        &prepared.plan.endpoint,
        &prepared.plan.model,
    );
    let key = Checkpoint::new(format!(
        "lab.mine.external.{}",
        execution.execution_instance_id
    ));
    let store = CheckpointStore::new(persistence);
    match store.load(&key) {
        Ok(bytes) => {
            return observe_external_checkpoint(
                &bytes,
                &execution,
                &local_request_id,
                &prepared.plan,
            )
            .map(Box::new)
            .map(ExternalSourcePreflight::Completed);
        }
        Err(PersistenceError::NotFound) => {}
        Err(error) => return Err(error.into()),
    }
    load_secret(&declaration.api_key_file).map(ExternalSourcePreflight::Ready)
}

#[cfg(test)]
pub fn complete_external_source(
    persistence: &PersistenceStore,
    execution: ExternalExecution<'_>,
    request: &MineRunRequest,
    declaration: &MineExternalModelDecl,
    prepared: &PreparedExternalRequest,
    wire: &dyn ExternalWire,
) -> Result<MineExternalSourceBatch, ExternalRuntimeError> {
    let preflight = preflight_external_source(persistence, execution, declaration, prepared)?;
    complete_external_source_preflighted(
        persistence,
        execution,
        request,
        declaration,
        prepared,
        preflight,
        wire,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn complete_external_source_preflighted(
    persistence: &PersistenceStore,
    execution: ExternalExecution<'_>,
    request: &MineRunRequest,
    declaration: &MineExternalModelDecl,
    prepared: &PreparedExternalRequest,
    preflight: ExternalSourcePreflight,
    wire: &dyn ExternalWire,
) -> Result<MineExternalSourceBatch, ExternalRuntimeError> {
    if let ExternalSourcePreflight::Completed(source) = preflight {
        return Ok(*source);
    }
    let ExternalSourcePreflight::Ready(secret) = preflight else {
        unreachable!("completed external preflight returned above")
    };
    let local_request_id = local_external_request_id(
        execution.graph_id,
        execution.task_id,
        execution.execution_instance_id,
        execution.request_fingerprint,
        &prepared.plan.provider,
        &prepared.plan.endpoint,
        &prepared.plan.model,
    );
    let key = Checkpoint::new(format!(
        "lab.mine.external.{}",
        execution.execution_instance_id
    ));
    let store = CheckpointStore::new(persistence);

    let running = MineExternalRequestCheckpoint {
        format_version: 1,
        graph_id: execution.graph_id.into(),
        graph_submitted_at_micros: execution.graph_submitted_at_micros,
        task_id: execution.task_id.into(),
        execution_instance_id: execution.execution_instance_id.into(),
        request_fingerprint: execution.request_fingerprint.into(),
        local_request_id: local_request_id.clone(),
        source_batch_ordinal: 0,
        plan: prepared.plan.clone(),
        state: MineExternalRequestState::Running,
        deterministic_fingerprint: String::new(),
    }
    .seal()
    .map_err(|_| ExternalRuntimeError::Invalid("external Running owner invalid"))?;
    let running_bytes = running
        .encode_canonical()
        .map_err(|_| ExternalRuntimeError::Invalid("external Running encoding failed"))?;
    match store.insert_if_absent_exact(&key, &running_bytes) {
        Ok(CheckpointInsert::Inserted) => {}
        Ok(CheckpointInsert::ExistingSame) => {
            let bytes = store.load(&key)?;
            return observe_external_checkpoint(
                &bytes,
                &execution,
                &local_request_id,
                &prepared.plan,
            );
        }
        Err(PersistenceError::Conflict(_)) => {
            let bytes = store.load(&key)?;
            return observe_external_checkpoint(
                &bytes,
                &execution,
                &local_request_id,
                &prepared.plan,
            );
        }
        Err(error) => return Err(error.into()),
    }
    let response = wire.send_once(declaration, &prepared.body, &secret)?;
    let source_batch =
        decode_source_batch(&response, execution.request_fingerprint, request, prepared)?;
    let completed = MineExternalRequestCheckpoint {
        state: MineExternalRequestState::Completed {
            source_batch: source_batch.clone(),
        },
        deterministic_fingerprint: String::new(),
        ..running
    }
    .seal()
    .map_err(|_| ExternalRuntimeError::Invalid("external Completed owner invalid"))?;
    let completed_bytes = completed
        .encode_canonical()
        .map_err(|_| ExternalRuntimeError::Invalid("external Completed encoding failed"))?;
    store.compare_exchange_exact(&key, &running_bytes, &completed_bytes)?;
    Ok(source_batch)
}

fn observe_external_checkpoint(
    bytes: &[u8],
    execution: &ExternalExecution<'_>,
    local_request_id: &str,
    plan: &MineExternalRequestPlan,
) -> Result<MineExternalSourceBatch, ExternalRuntimeError> {
    let checkpoint = MineExternalRequestCheckpoint::decode_canonical(bytes)
        .map_err(|_| ExternalRuntimeError::Invalid("external checkpoint invalid"))?;
    if checkpoint.graph_id != execution.graph_id
        || checkpoint.graph_submitted_at_micros != execution.graph_submitted_at_micros
        || checkpoint.task_id != execution.task_id
        || checkpoint.execution_instance_id != execution.execution_instance_id
        || checkpoint.request_fingerprint != execution.request_fingerprint
        || checkpoint.local_request_id != local_request_id
        || checkpoint.plan != *plan
    {
        return Err(ExternalRuntimeError::Invalid(
            "external checkpoint owner join failed",
        ));
    }
    match checkpoint.state {
        MineExternalRequestState::Running => {
            Err(ExternalRuntimeError::Ambiguous(local_request_id.into()))
        }
        MineExternalRequestState::Completed { source_batch } => Ok(source_batch),
    }
}

fn decode_source_batch(
    bytes: &[u8],
    request_fingerprint: &str,
    request: &MineRunRequest,
    prepared: &PreparedExternalRequest,
) -> Result<MineExternalSourceBatch, ExternalRuntimeError> {
    if bytes.len() > prepared.plan.max_response_bytes as usize {
        return Err(ExternalRuntimeError::Resource(
            "external response exceeds byte cap",
        ));
    }
    let outer: ChatResponse = serde_json::from_slice(bytes)
        .map_err(|_| ExternalRuntimeError::Invalid("external response JSON invalid"))?;
    if outer.id.trim().is_empty()
        || outer.model != prepared.plan.model
        || outer.choices.len() != 1
        || outer.choices[0].finish_reason != "stop"
    {
        return Err(ExternalRuntimeError::Invalid(
            "external response contract rejected",
        ));
    }
    let inner: CandidateEnvelope = serde_json::from_str(&outer.choices[0].message.content)
        .map_err(|_| ExternalRuntimeError::Invalid("external candidate JSON invalid"))?;
    if inner.error.is_some()
        || inner.candidates.is_empty()
        || inner.candidates.len() as u64 > prepared.plan.max_candidates
    {
        return Err(ExternalRuntimeError::Invalid(
            "external candidate envelope rejected",
        ));
    }
    let registry = OperatorRegistry::platform();
    let mut rows = Vec::new();
    rows.try_reserve_exact(inner.candidates.len())
        .map_err(|_| ExternalRuntimeError::Resource("candidate evidence allocation failed"))?;
    for (ordinal, raw) in inner.candidates.into_iter().enumerate() {
        rows.push(MineExternalCandidateEvidence {
            ordinal: ordinal as u64,
            disposition: classify_candidate(&raw.expression, request, &registry),
            expression: raw.expression,
            rationale: raw.rationale,
        });
    }
    let accepted_count = rows
        .iter()
        .filter(|row| {
            matches!(
                row.disposition,
                MineExternalCandidateDisposition::Accepted { .. }
            )
        })
        .count() as u64;
    MineExternalSourceBatch {
        format_version: 1,
        request_fingerprint: request_fingerprint.into(),
        provider: prepared.plan.provider.clone(),
        requested_model: prepared.plan.model.clone(),
        provider_response_id: outer.id,
        returned_model: outer.model,
        finish_reason: outer.choices[0].finish_reason.clone(),
        prompt_hash: prepared.plan.prompt_hash.clone(),
        request_body_fingerprint: prepared.plan.request_body_fingerprint.clone(),
        rejected_count: rows.len() as u64 - accepted_count,
        accepted_count,
        candidates: rows,
        deterministic_fingerprint: String::new(),
    }
    .seal()
    .map_err(|_| ExternalRuntimeError::Invalid("external source owner invalid"))
}

pub fn accepted_external_candidates(source: &MineExternalSourceBatch) -> Vec<CandidateExpr> {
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

pub fn validate_external_source_against_request(
    source: &MineExternalSourceBatch,
    request: &MineRunRequest,
    prepared: &PreparedExternalRequest,
) -> Result<(), ExternalRuntimeError> {
    source
        .validate()
        .map_err(|_| ExternalRuntimeError::Invalid("external source owner invalid"))?;
    if source.request_fingerprint
        != request
            .deterministic_fingerprint()
            .map_err(|_| ExternalRuntimeError::Invalid("Mine request identity failed"))?
        || source.provider != prepared.plan.provider
        || source.requested_model != prepared.plan.model
        || source.prompt_hash != prepared.plan.prompt_hash
        || source.request_body_fingerprint != prepared.plan.request_body_fingerprint
    {
        return Err(ExternalRuntimeError::Invalid(
            "external source/request owner join failed",
        ));
    }
    let registry = OperatorRegistry::platform();
    if source
        .candidates
        .iter()
        .any(|row| classify_candidate(&row.expression, request, &registry) != row.disposition)
    {
        return Err(ExternalRuntimeError::Invalid(
            "external candidate disposition drift",
        ));
    }
    Ok(())
}

pub fn classify_candidate(
    expression: &str,
    request: &MineRunRequest,
    registry: &OperatorRegistry,
) -> MineExternalCandidateDisposition {
    let tree = match parse_checked_expression(expression, registry) {
        Ok(tree) => tree,
        Err(_) => {
            return MineExternalCandidateDisposition::Rejected {
                reason: MineExternalCandidateRejection::ParseError,
            };
        }
    };
    if tree
        .operator_construction_closure()
        .iter()
        .any(|operator| !request.operators.contains(&operator.operator().0))
    {
        return MineExternalCandidateDisposition::Rejected {
            reason: MineExternalCandidateRejection::OperatorNotAllowed,
        };
    }
    if tree.referenced_fields().iter().any(|field| {
        let (_, name) = alfars_expr::ast::split_field(field.as_str());
        !request.fields.iter().any(|allowed| allowed == name)
    }) {
        return MineExternalCandidateDisposition::Rejected {
            reason: MineExternalCandidateRejection::FieldNotAllowed,
        };
    }
    if tree.structural().maximum_depth() > MAX_EXPR_DEPTH {
        return MineExternalCandidateDisposition::Rejected {
            reason: MineExternalCandidateRejection::ComplexityLimitExceeded,
        };
    }
    let canonical_expression = tree.canonical().to_string();
    if canonical_expression.is_empty() {
        MineExternalCandidateDisposition::Rejected {
            reason: MineExternalCandidateRejection::CanonicalizationError,
        }
    } else {
        MineExternalCandidateDisposition::Accepted {
            canonical_expression,
        }
    }
}

fn read_bounded(reader: impl Read, cap: usize) -> Result<Vec<u8>, ExternalRuntimeError> {
    let maximum = cap
        .checked_add(1)
        .ok_or(ExternalRuntimeError::Resource("bounded read overflow"))?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(maximum)
        .map_err(|_| ExternalRuntimeError::Resource("bounded read allocation failed"))?;
    reader
        .take(maximum as u64)
        .read_to_end(&mut bytes)
        .map_err(|_| ExternalRuntimeError::Invalid("bounded read failed"))?;
    if bytes.len() > cap {
        return Err(ExternalRuntimeError::Resource("bounded input exceeds cap"));
    }
    Ok(bytes)
}

#[cfg(any(unix, windows))]
fn expand_home(locator: &str) -> Result<PathBuf, ExternalRuntimeError> {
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
        let root = root.ok_or(ExternalRuntimeError::Invalid(
            "credential home is unavailable",
        ))?;
        let mut path = PathBuf::from(root);
        if !subpath.is_empty() {
            path.push(subpath);
        }
        Ok(path)
    } else {
        let path = Path::new(locator);
        if !path.is_absolute() {
            return Err(ExternalRuntimeError::Invalid(
                "credential path must be absolute or home-relative",
            ));
        }
        Ok(path.to_path_buf())
    }
}

fn date_range(range: alfars_core::time::DateRange) -> (String, String) {
    let fmt = |d: alfars_core::time::Date| {
        chrono::NaiveDate::try_from(d)
            .map(|nd| nd.to_string())
            .unwrap_or_else(|_| format!("day-{}", d.days()))
    };
    (fmt(range.start()), fmt(range.end()))
}

fn pair_fingerprint(domain: &[u8], first: &[u8], second: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(domain);
    hasher.update((first.len() as u64).to_be_bytes());
    hasher.update(first);
    hasher.update((second.len() as u64).to_be_bytes());
    hasher.update(second);
    format!("{:x}", hasher.finalize())
}

fn payload_fingerprint(domain: &[u8], payload: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(domain);
    hasher.update((payload.len() as u64).to_be_bytes());
    hasher.update(payload);
    format!("{:x}", hasher.finalize())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MineRunSourceDecl;
    use alfars_core::ids::StorageHandle;
    use alfars_core::time::{Date, DateRange};
    use alfars_persistence::PersistenceStore;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn request() -> MineRunRequest {
        let declaration = MineExternalModelDecl {
            provider: "deepseek".into(),
            model: "deepseek-v4-flash".into(),
            request_template: "Generate diverse daily equity factor expressions as JSON.".into(),
            max_candidates: 4,
            timeout_micros: 60_000_000,
            temperature: 0.0,
            max_tokens: 2048,
            max_response_bytes: 1 << 20,
            endpoint: "https://api.deepseek.com/chat/completions".into(),
            api_key_file: "~/.config/alfars/credentials/ds-mine.key".into(),
        };
        MineRunRequest {
            objective: "rank_ic".into(),
            universe: vec![1, 2],
            operators: vec!["sub".into(), "add".into()],
            fields: vec!["volume".into(), "close".into()],
            train: DateRange::new(Date::from_days(1), Date::from_days(2)).unwrap(),
            validation: DateRange::new(Date::from_days(3), Date::from_days(4)).unwrap(),
            test: None,
            budget: 8,
            max_task_allocation_bytes: 16 << 20,
            source: MineRunSourceDecl::ExternalModel(declaration),
        }
    }

    #[test]
    fn mine_external_prompt_render_and_hash_golden() {
        let request = request();
        let MineRunSourceDecl::ExternalModel(declaration) = &request.source else {
            unreachable!()
        };
        let prepared = prepare_external_request(&request, declaration).unwrap();
        let body: serde_json::Value = serde_json::from_slice(&prepared.body).unwrap();
        let user = body["messages"][1]["content"].as_str().unwrap();
        assert!(user.contains("\"fields\":[\"volume\",\"close\"]"));
        assert!(user.contains("\"operators\":[\"sub\",\"add\"]"));
        assert!(user.contains("\"budget\":8"));
        assert_eq!(prepared.plan.prompt_hash.len(), 64);
        assert_eq!(prepared.plan.request_body_fingerprint.len(), 64);
    }

    #[test]
    fn mine_external_complete_live_bound_cap_exact() {
        let mut request = request();
        request.max_task_allocation_bytes = u64::MAX;
        let MineRunSourceDecl::ExternalModel(declaration) = &request.source else {
            unreachable!()
        };
        let prepared = prepare_external_request(&request, declaration).unwrap();
        let required = mine_task_allocation_plan(&request, Some(prepared.body.len()))
            .unwrap()
            .planned_peak_bytes;
        request.max_task_allocation_bytes = required;
        let MineRunSourceDecl::ExternalModel(declaration) = &request.source else {
            unreachable!()
        };
        assert!(prepare_external_request(&request, declaration).is_ok());
        request.max_task_allocation_bytes = required - 1;
        let MineRunSourceDecl::ExternalModel(declaration) = &request.source else {
            unreachable!()
        };
        assert!(matches!(
            prepare_external_request(&request, declaration),
            Err(ExternalRuntimeError::Resource(_))
        ));
    }

    #[test]
    fn mine_external_request_body_and_response_owner_exact() {
        let request = request();
        let MineRunSourceDecl::ExternalModel(declaration) = &request.source else {
            unreachable!()
        };
        let prepared = prepare_external_request(&request, declaration).unwrap();
        let response = serde_json::json!({
            "id": "response-1",
            "model": declaration.model,
            "choices": [{
                "finish_reason": "stop",
                "message": {"content": "{\"candidates\":[{\"expression\":\"1d:close + 1d:volume\",\"rationale\":\"liquidity\"},{\"expression\":\"unknown(1d:close)\"}]}"}
            }]
        });
        let batch = decode_source_batch(
            &serde_json::to_vec(&response).unwrap(),
            &request.deterministic_fingerprint().unwrap(),
            &request,
            &prepared,
        )
        .unwrap();
        assert_eq!(batch.accepted_count, 1);
        assert_eq!(batch.rejected_count, 1);
        assert!(matches!(
            batch.candidates[1].disposition,
            MineExternalCandidateDisposition::Rejected {
                reason: MineExternalCandidateRejection::ParseError
            }
        ));
        assert_eq!(
            MineExternalSourceBatch::decode_canonical(&batch.encode_canonical().unwrap()).unwrap(),
            batch
        );
    }

    #[test]
    fn mine_external_invalid_expression_rejected_by_expr_gate() {
        let mut request = request();
        request.budget = 10;
        let MineRunSourceDecl::ExternalModel(declaration) = &mut request.source else {
            unreachable!()
        };
        declaration.max_candidates = 5;
        let MineRunSourceDecl::ExternalModel(declaration) = &request.source else {
            unreachable!()
        };
        let prepared = prepare_external_request(&request, declaration).unwrap();
        let deep =
            "1d:close + (1d:close + (1d:close + (1d:close + (1d:close + (1d:close + 1d:close)))))";
        let content = serde_json::json!({
            "candidates": [
                {"expression": "1d:close + 1d:volume"},
                {"expression": "unknown(1d:close)"},
                {"expression": "1d:close * 1d:volume"},
                {"expression": "1d:close + 1d:open"},
                {"expression": deep}
            ]
        })
        .to_string();
        let response = serde_json::json!({
            "id": "response-gate",
            "model": declaration.model,
            "choices": [{"finish_reason": "stop", "message": {"content": content}}]
        });
        let batch = decode_source_batch(
            &serde_json::to_vec(&response).unwrap(),
            &request.deterministic_fingerprint().unwrap(),
            &request,
            &prepared,
        )
        .unwrap();
        assert_eq!(batch.accepted_count, 1);
        assert_eq!(batch.rejected_count, 4);
        let reasons = batch
            .candidates
            .iter()
            .skip(1)
            .map(|row| match row.disposition {
                MineExternalCandidateDisposition::Rejected { reason } => reason,
                _ => panic!("expected rejection evidence"),
            })
            .collect::<Vec<_>>();
        assert_eq!(
            reasons,
            vec![
                MineExternalCandidateRejection::ParseError,
                MineExternalCandidateRejection::OperatorNotAllowed,
                MineExternalCandidateRejection::FieldNotAllowed,
                MineExternalCandidateRejection::ComplexityLimitExceeded,
            ]
        );
    }

    #[test]
    fn mine_external_source_batch_nested_tamper_rejected() {
        let request = request();
        let MineRunSourceDecl::ExternalModel(declaration) = &request.source else {
            unreachable!()
        };
        let prepared = prepare_external_request(&request, declaration).unwrap();
        let response = serde_json::json!({
            "id": "response-tamper",
            "model": declaration.model,
            "choices": [{
                "finish_reason": "stop",
                "message": {"content": "{\"candidates\":[{\"expression\":\"1d:close + 1d:volume\"}]}"}
            }]
        });
        let mut batch = decode_source_batch(
            &serde_json::to_vec(&response).unwrap(),
            &request.deterministic_fingerprint().unwrap(),
            &request,
            &prepared,
        )
        .unwrap();
        batch.candidates[0].disposition = MineExternalCandidateDisposition::Accepted {
            canonical_expression: "foreign-canonical".into(),
        };
        batch.deterministic_fingerprint = batch.recompute_fingerprint().unwrap();
        assert!(batch.validate().is_ok(), "outer hash alone is insufficient");
        assert!(validate_external_source_against_request(&batch, &request, &prepared).is_err());
    }

    #[test]
    fn mine_external_one_send_no_redirect_or_retry() {
        let source = include_str!("llm.rs");
        assert_eq!(
            source
                .lines()
                .filter(|line| line.trim() == ".send()")
                .count(),
            1
        );
        assert!(source.contains("redirect(reqwest::redirect::Policy::none())"));
        assert!(source.contains("retry(reqwest::retry::never())"));
        let forbidden_response_helper = [".te", "xt()"].concat();
        assert!(!source.contains(&forbidden_response_helper));
    }

    #[test]
    fn mine_external_response_byte_cap_before_parse() {
        assert!(matches!(
            read_bounded(&b"12345"[..], 4),
            Err(ExternalRuntimeError::Resource(_))
        ));
        assert_eq!(read_bounded(&b"1234"[..], 4).unwrap(), b"1234");
    }

    #[test]
    fn mine_external_secret_never_in_debug_error_or_provenance() {
        let secret = Secret(b"canary-secret-value".to_vec());
        assert_eq!(format!("{secret:?}"), "Secret([REDACTED])");
        assert!(!format!("{secret:?}").contains("canary"));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn mine_external_secret_file_owner_mode_and_nofollow() {
        use std::os::unix::fs::{PermissionsExt, symlink};

        let directory = tempfile::tempdir().unwrap();
        let key = directory.path().join("key");
        std::fs::write(&key, b"secret\n").unwrap();
        std::fs::set_permissions(&key, std::fs::Permissions::from_mode(0o600)).unwrap();
        assert_eq!(
            format!("{:?}", load_secret(key.to_str().unwrap()).unwrap()),
            "Secret([REDACTED])"
        );
        let link = directory.path().join("link");
        symlink(&key, &link).unwrap();
        assert!(load_secret(link.to_str().unwrap()).is_err());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn mine_external_insecure_secret_rejects_before_running() {
        use std::os::unix::fs::PermissionsExt;

        struct MustNotSend;
        impl ExternalWire for MustNotSend {
            fn send_once(
                &self,
                _: &MineExternalModelDecl,
                _: &[u8],
                _: &Secret,
            ) -> Result<Vec<u8>, ExternalRuntimeError> {
                panic!("insecure credential must fail before network")
            }
        }

        let directory = tempfile::tempdir().unwrap();
        let key = directory.path().join("key");
        std::fs::write(&key, b"secret\n").unwrap();
        std::fs::set_permissions(&key, std::fs::Permissions::from_mode(0o644)).unwrap();
        let mut request = request();
        let MineRunSourceDecl::ExternalModel(declaration) = &mut request.source else {
            unreachable!()
        };
        declaration.api_key_file = key.to_string_lossy().into_owned();
        let declaration = declaration.clone();
        let prepared = prepare_external_request(&request, &declaration).unwrap();
        let store = PersistenceStore::new(StorageHandle::new(1), "insecure-secret".into());
        let result = complete_external_source(
            &store,
            ExternalExecution {
                graph_id: "g",
                graph_submitted_at_micros: 1,
                task_id: "t",
                execution_instance_id: &"1".repeat(64),
                request_fingerprint: &request.deterministic_fingerprint().unwrap(),
            },
            &request,
            &declaration,
            &prepared,
            &MustNotSend,
        );
        assert!(matches!(result, Err(ExternalRuntimeError::Invalid(_))));
        assert!(matches!(
            CheckpointStore::new(&store).load(&Checkpoint::new(format!(
                "lab.mine.external.{}",
                "1".repeat(64)
            ))),
            Err(PersistenceError::NotFound)
        ));
    }

    struct CountingWire {
        calls: AtomicUsize,
        response: Option<Vec<u8>>,
    }

    impl ExternalWire for CountingWire {
        fn send_once(
            &self,
            _: &MineExternalModelDecl,
            _: &[u8],
            _: &Secret,
        ) -> Result<Vec<u8>, ExternalRuntimeError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.response
                .clone()
                .ok_or(ExternalRuntimeError::Invalid("injected ambiguous failure"))
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn mine_external_completed_batch_replay_no_duplicate_call() {
        use std::os::unix::fs::PermissionsExt;

        let directory = tempfile::tempdir().unwrap();
        let key = directory.path().join("key");
        std::fs::write(&key, b"secret\n").unwrap();
        std::fs::set_permissions(&key, std::fs::Permissions::from_mode(0o600)).unwrap();
        let mut request = request();
        let MineRunSourceDecl::ExternalModel(declaration) = &mut request.source else {
            unreachable!()
        };
        declaration.api_key_file = key.to_string_lossy().into_owned();
        let declaration = declaration.clone();
        let prepared = prepare_external_request(&request, &declaration).unwrap();
        let response = serde_json::json!({
            "id": "response-1",
            "model": declaration.model,
            "choices": [{
                "finish_reason": "stop",
                "message": {"content": "{\"candidates\":[{\"expression\":\"1d:close + 1d:volume\"}]}"}
            }]
        });
        let wire = CountingWire {
            calls: AtomicUsize::new(0),
            response: Some(serde_json::to_vec(&response).unwrap()),
        };
        let store = PersistenceStore::new(StorageHandle::new(1), "completed-replay".into());
        let fingerprint = request.deterministic_fingerprint().unwrap();
        let execution_id = "2".repeat(64);
        let execution = ExternalExecution {
            graph_id: "g",
            graph_submitted_at_micros: 1,
            task_id: "t",
            execution_instance_id: &execution_id,
            request_fingerprint: &fingerprint,
        };
        let stale_absent_preflight =
            preflight_external_source(&store, execution, &declaration, &prepared).unwrap();
        let execute = || {
            complete_external_source(&store, execution, &request, &declaration, &prepared, &wire)
        };
        let first = execute().unwrap();
        let raced = complete_external_source_preflighted(
            &store,
            execution,
            &request,
            &declaration,
            &prepared,
            stale_absent_preflight,
            &wire,
        )
        .unwrap();
        assert_eq!(raced, first, "insert race must re-read Completed state");
        std::fs::remove_file(&key).unwrap();
        let replay = execute().unwrap();
        assert_eq!(replay, first);
        assert_eq!(wire.calls.load(Ordering::SeqCst), 1);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn mine_external_ambiguous_running_fails_without_resend() {
        use std::os::unix::fs::PermissionsExt;

        let directory = tempfile::tempdir().unwrap();
        let key = directory.path().join("key");
        std::fs::write(&key, b"secret\n").unwrap();
        std::fs::set_permissions(&key, std::fs::Permissions::from_mode(0o600)).unwrap();
        let mut request = request();
        let MineRunSourceDecl::ExternalModel(declaration) = &mut request.source else {
            unreachable!()
        };
        declaration.api_key_file = key.to_string_lossy().into_owned();
        let declaration = declaration.clone();
        let prepared = prepare_external_request(&request, &declaration).unwrap();
        let wire = CountingWire {
            calls: AtomicUsize::new(0),
            response: None,
        };
        let store = PersistenceStore::new(StorageHandle::new(1), "ambiguous-replay".into());
        let fingerprint = request.deterministic_fingerprint().unwrap();
        let execution_id = "3".repeat(64);
        let execute = || {
            complete_external_source(
                &store,
                ExternalExecution {
                    graph_id: "g",
                    graph_submitted_at_micros: 1,
                    task_id: "t",
                    execution_instance_id: &execution_id,
                    request_fingerprint: &fingerprint,
                },
                &request,
                &declaration,
                &prepared,
                &wire,
            )
        };
        assert!(matches!(execute(), Err(ExternalRuntimeError::Invalid(_))));
        assert!(matches!(execute(), Err(ExternalRuntimeError::Ambiguous(_))));
        assert_eq!(wire.calls.load(Ordering::SeqCst), 1);
    }
}
