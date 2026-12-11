//! Configurable OpenAI-compatible external Mine source (v1 protocol).
//!
//! This module owns only v1 prompt, response, and `CheckpointStore` paid-request
//! checkpoint mechanics; shared HTTP/secret/envelope plumbing lives in `external`
//! and candidate scoring lives in `search`.

use std::fmt;

use alfars_expr::OperatorRegistry;
use alfars_persistence::fs::credential::SecretBytes;
use alfars_persistence::{
    Checkpoint, CheckpointInsert, CheckpointStore, PersistenceError, PersistenceStore,
};
use serde::Serialize;

pub use crate::error::ExternalRuntimeError;
use crate::external::{
    BoundedReadError, CredentialLoadError, SYSTEM_PROMPT, accepted_candidates_to_exprs,
    bearer_authorization_header, build_blocking_client, decode_chat_completion,
    load_trimmed_secret_file, read_bounded,
};
use crate::grammar::{
    CandidateExpr, MAX_MINE_EXPR_DEPTH, MineExternalCandidateDisposition, classify_candidate,
};
use crate::hash::{format_date_range_iso, sha256_domain_bytes, sha256_domain_pair};
use crate::records::{
    MineExternalCandidateEvidence, MineExternalModelDecl, MineExternalRequestCheckpoint,
    MineExternalRequestPlan, MineExternalRequestState, MineExternalSourceBatch, MineRunRequest,
    local_external_request_id, mine_task_allocation_plan,
};

/// Redacted, automatically zeroized v1 API credential wrapping L1 [`SecretBytes`].
pub struct Secret(SecretBytes);

impl fmt::Debug for Secret {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("Secret([REDACTED])")
    }
}

impl Secret {
    fn authorization_header(&self) -> Result<reqwest::header::HeaderValue, ExternalRuntimeError> {
        bearer_authorization_header(&self.0).map_err(map_credential_error)
    }
}

fn map_credential_error(error: CredentialLoadError) -> ExternalRuntimeError {
    match error {
        CredentialLoadError::Resource(msg) => ExternalRuntimeError::Resource(msg),
        CredentialLoadError::Invalid(msg) => ExternalRuntimeError::Invalid(msg),
    }
}

fn map_bounded_read_error(error: BoundedReadError) -> ExternalRuntimeError {
    match error {
        BoundedReadError::Overflow => ExternalRuntimeError::Resource("bounded read overflow"),
        BoundedReadError::AllocFailed => {
            ExternalRuntimeError::Resource("bounded read allocation failed")
        }
        BoundedReadError::ReadFailed => ExternalRuntimeError::Invalid("bounded read failed"),
        BoundedReadError::ExceededCap => {
            ExternalRuntimeError::Resource("bounded input exceeds cap")
        }
    }
}

fn load_secret(locator: &str) -> Result<Secret, ExternalRuntimeError> {
    load_trimmed_secret_file(locator)
        .map(Secret)
        .map_err(map_credential_error)
}

#[derive(Clone)]
pub struct PreparedExternalRequest {
    pub plan: MineExternalRequestPlan,
    body: Vec<u8>,
}

impl PreparedExternalRequest {
    #[must_use]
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
        train_window: format_date_range_iso(request.train),
        validation_window: format_date_range_iso(request.validation),
        final_holdout_window: request.test.map(format_date_range_iso),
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
    let prompt_hash = sha256_domain_pair(
        b"alfars.mine.external-prompt\0",
        SYSTEM_PROMPT.as_bytes(),
        user.as_bytes(),
    )
    .map_err(|_| ExternalRuntimeError::Invalid("prompt hash failed"))?;
    let request_body_fingerprint =
        sha256_domain_bytes(b"alfars.mine.external-request-body\0", &body)
            .map_err(|_| ExternalRuntimeError::Invalid("request body hash failed"))?;
    Ok(PreparedExternalRequest {
        plan: MineExternalRequestPlan {
            provider: declaration.provider.clone(),
            endpoint: declaration.endpoint.clone(),
            model: declaration.model.clone(),
            api_key_file: declaration.api_key_file.clone(),
            temperature: declaration.temperature,
            max_tokens: declaration.max_tokens,
            max_candidates: declaration.max_candidates,
            prompt_hash,
            request_body_fingerprint,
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
        let client = build_blocking_client(declaration.timeout_micros)
            .map_err(ExternalRuntimeError::Invalid)?;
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
        let cap = usize::try_from(declaration.max_response_bytes)
            .map_err(|_| ExternalRuntimeError::Resource("external response cap overflow"))?;
        read_bounded(response, cap).map_err(map_bounded_read_error)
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

#[allow(
    clippy::too_many_arguments,
    reason = "Preserves frozen v1 external-source preflighted completion contract consumed by alfars-lab::scheduler"
)]
pub fn complete_external_source_preflighted(
    persistence: &PersistenceStore,
    execution: ExternalExecution<'_>,
    request: &MineRunRequest,
    declaration: &MineExternalModelDecl,
    prepared: &PreparedExternalRequest,
    preflight: ExternalSourcePreflight,
    wire: &dyn ExternalWire,
) -> Result<MineExternalSourceBatch, ExternalRuntimeError> {
    let secret = match preflight {
        ExternalSourcePreflight::Completed(source) => return Ok(*source),
        ExternalSourcePreflight::Ready(secret) => secret,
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
        Ok(CheckpointInsert::ExistingSame) | Err(PersistenceError::Conflict(_)) => {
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
    let byte_len = u64::try_from(bytes.len())
        .map_err(|_| ExternalRuntimeError::Resource("external response exceeds byte cap"))?;
    if byte_len > prepared.plan.max_response_bytes {
        return Err(ExternalRuntimeError::Resource(
            "external response exceeds byte cap",
        ));
    }
    let decoded = decode_chat_completion::<serde::de::IgnoredAny>(
        bytes,
        &prepared.plan.model,
        prepared.plan.max_candidates,
        false,
    )
    .map_err(ExternalRuntimeError::Invalid)?;
    let registry = OperatorRegistry::platform();
    let mut rows = Vec::new();
    rows.try_reserve_exact(decoded.candidates.len())
        .map_err(|_| ExternalRuntimeError::Resource("candidate evidence allocation failed"))?;
    for (ordinal, raw) in decoded.candidates.into_iter().enumerate() {
        let ordinal_u64 = u64::try_from(ordinal)
            .map_err(|_| ExternalRuntimeError::Resource("candidate ordinal overflow"))?;
        rows.push(MineExternalCandidateEvidence {
            ordinal: ordinal_u64,
            disposition: classify_candidate(
                &raw.expression,
                &request.operators,
                &request.fields,
                MAX_MINE_EXPR_DEPTH,
                &registry,
            ),
            expression: raw.expression,
            rationale: raw.rationale,
        });
    }
    let total = u64::try_from(rows.len())
        .map_err(|_| ExternalRuntimeError::Resource("candidate count overflow"))?;
    let accepted_count = u64::try_from(
        rows.iter()
            .filter(|row| {
                matches!(
                    row.disposition,
                    MineExternalCandidateDisposition::Accepted { .. }
                )
            })
            .count(),
    )
    .map_err(|_| ExternalRuntimeError::Resource("accepted candidate count overflow"))?;
    let rejected_count = total
        .checked_sub(accepted_count)
        .ok_or(ExternalRuntimeError::Invalid(
            "external source owner invalid",
        ))?;
    MineExternalSourceBatch {
        format_version: 1,
        request_fingerprint: request_fingerprint.into(),
        provider: prepared.plan.provider.clone(),
        requested_model: prepared.plan.model.clone(),
        provider_response_id: decoded.id,
        returned_model: decoded.model,
        finish_reason: decoded.finish_reason,
        prompt_hash: prepared.plan.prompt_hash.clone(),
        request_body_fingerprint: prepared.plan.request_body_fingerprint.clone(),
        rejected_count,
        accepted_count,
        candidates: rows,
        deterministic_fingerprint: String::new(),
    }
    .seal()
    .map_err(|_| ExternalRuntimeError::Invalid("external source owner invalid"))
}

#[must_use]
pub fn accepted_external_candidates(source: &MineExternalSourceBatch) -> Vec<CandidateExpr> {
    accepted_candidates_to_exprs(
        &source.candidates,
        &source.provider_response_id,
        &source.returned_model,
        &source.prompt_hash,
    )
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
    if source.candidates.iter().any(|row| {
        classify_candidate(
            &row.expression,
            &request.operators,
            &request.fields,
            MAX_MINE_EXPR_DEPTH,
            &registry,
        ) != row.disposition
    }) {
        return Err(ExternalRuntimeError::Invalid(
            "external candidate disposition drift",
        ));
    }
    Ok(())
}

#[cfg(test)]
fn complete_external_source(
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grammar::MineExternalCandidateRejection;
    use crate::records::MineRunSourceDecl;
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
        let llm_source = include_str!("llm.rs");
        let ext_source = include_str!("external.rs");
        let prv_source = include_str!("provider.rs");
        assert_eq!(
            llm_source
                .lines()
                .filter(|line| line.trim() == ".send()")
                .count(),
            1
        );
        assert_eq!(
            prv_source
                .lines()
                .filter(|line| line.trim() == ".send()")
                .count(),
            1
        );
        assert!(ext_source.contains("redirect(reqwest::redirect::Policy::none())"));
        assert!(ext_source.contains("retry(reqwest::retry::never())"));
        let forbidden_response_helper = [".te", "xt()"].concat();
        assert!(!llm_source.contains(&forbidden_response_helper));
        assert!(!ext_source.contains(&forbidden_response_helper));
        assert!(!prv_source.contains(&forbidden_response_helper));
    }

    #[test]
    fn mine_external_response_byte_cap_before_parse() {
        assert!(matches!(
            read_bounded(&b"12345"[..], 4).map_err(map_bounded_read_error),
            Err(ExternalRuntimeError::Resource(_))
        ));
        assert_eq!(read_bounded(&b"1234"[..], 4).unwrap(), b"1234");
    }

    #[test]
    fn mine_external_secret_never_in_debug_error_or_provenance() {
        let secret = Secret(SecretBytes::from_bytes(b"canary-secret-value".to_vec()));
        assert_eq!(format!("{secret:?}"), "Secret([REDACTED])");
        assert!(!format!("{secret:?}").contains("canary"));
        let header = secret.authorization_header().unwrap();
        assert!(header.is_sensitive());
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

        struct MustNotSend(AtomicUsize);
        impl ExternalWire for MustNotSend {
            fn send_once(
                &self,
                _: &MineExternalModelDecl,
                _: &[u8],
                _: &Secret,
            ) -> Result<Vec<u8>, ExternalRuntimeError> {
                self.0.fetch_add(1, Ordering::SeqCst);
                Err(ExternalRuntimeError::Invalid(
                    "insecure credential must fail before network",
                ))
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
        let wire = MustNotSend(AtomicUsize::new(0));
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
            &wire,
        );
        assert_eq!(wire.0.load(Ordering::SeqCst), 0);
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

    /// External protocol correctness anchor. Deliberately ignored because it
    /// performs one paid request using the configured hardened credential file.
    #[test]
    #[ignore = "requires a live DeepSeek account and performs one paid request"]
    fn mine_deepseek_live_expr_candidates() {
        let declaration = MineExternalModelDecl {
            provider: "deepseek".into(),
            model: "deepseek-v4-flash".into(),
            request_template: "Return two distinct daily equity factor expressions. Use only add, sub, mul, div, neg, and abs over close, prev_close, and volume."
                .into(),
            max_candidates: 4,
            timeout_micros: 60_000_000,
            temperature: 0.0,
            max_tokens: 2048,
            max_response_bytes: 1 << 20,
            endpoint: "https://api.deepseek.com/chat/completions".into(),
            api_key_file: "~/.config/alfars/credentials/ds-mine.key".into(),
        };
        let request = MineRunRequest {
            objective: "rank_ic".into(),
            universe: vec![1, 2],
            operators: vec![
                "add".into(),
                "sub".into(),
                "mul".into(),
                "div".into(),
                "neg".into(),
                "abs".into(),
            ],
            fields: vec!["close".into(), "prev_close".into(), "volume".into()],
            train: DateRange::new(Date::from_days(1), Date::from_days(2)).unwrap(),
            validation: DateRange::new(Date::from_days(3), Date::from_days(4)).unwrap(),
            test: None,
            budget: 8,
            max_task_allocation_bytes: 32 << 20,
            source: MineRunSourceDecl::ExternalModel(declaration.clone()),
        };
        let request_fingerprint = request.deterministic_fingerprint().unwrap();
        let prepared = prepare_external_request(&request, &declaration).unwrap();
        let execution_instance_id = crate::hash::sha256_raw(b"alfars-live-deepseek-mine-execution");
        let persistence = PersistenceStore::new(StorageHandle::new(0), "mine-live".into());
        let source = complete_external_source(
            &persistence,
            ExternalExecution {
                graph_id: "mine-live-deepseek-graph",
                graph_submitted_at_micros: 1,
                task_id: "mine-live-deepseek-node",
                execution_instance_id: &execution_instance_id,
                request_fingerprint: &request_fingerprint,
            },
            &request,
            &declaration,
            &prepared,
            &ReqwestExternalWire,
        )
        .expect("one configured DeepSeek request must complete");
        validate_external_source_against_request(&source, &request, &prepared)
            .expect("DeepSeek source owner must replay against the exact request");
        assert!(source.accepted_count > 0);
        assert!(!accepted_external_candidates(&source).is_empty());
    }
}

#[cfg(test)]
mod v1_compatibility_witness {
    //! Byte-level compatibility witness for the External LLM v1 protocol.
    //! Consumes one authentic response capture and never invokes a transport.

    use std::collections::BTreeMap;
    use std::io::Read;
    use std::path::Path;

    use serde::{Deserialize, Serialize};

    use super::*;
    use crate::hash::sha256_raw;
    use crate::records::MineRunSourceDecl;

    const BASELINE_COMMIT: &str = "4486513a57eee17d8c0067ac38e8e5627ed4c17a";

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct AuthenticCapture {
        request: MineRunRequest,
        profile: serde_json::Value,
        response: CapturedResponse,
    }

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct CapturedResponse {
        status: u16,
        body: Vec<u8>,
        body_complete: bool,
    }

    #[derive(Serialize)]
    struct WitnessPayload {
        byte_count: usize,
        sha256: String,
        canonical_utf8: String,
    }

    fn bounded_file(path: &Path) -> Vec<u8> {
        const CAP: u64 = 32 * 1024 * 1024;
        let file = std::fs::File::open(path).expect("explicit witness input exists");
        assert!(file.metadata().unwrap().len() <= CAP);
        let mut bytes = Vec::new();
        file.take(CAP + 1).read_to_end(&mut bytes).unwrap();
        assert!(bytes.len() as u64 <= CAP);
        bytes
    }

    #[test]
    #[ignore = "requires authentic capture; run in pinned baseline archive and current source"]
    fn local_mine_provider_v1_byte_compatibility_witness() {
        let capture_path = std::env::var_os("ALFARS_MINE_PROVIDER_CAPTURE")
            .expect("authentic provider capture must be supplied");
        let capture_bytes = bounded_file(Path::new(&capture_path));
        let capture: AuthenticCapture = serde_json::from_slice(&capture_bytes).unwrap();
        assert!(capture.response.body_complete);
        assert!((200..=299).contains(&capture.response.status));
        let response: serde_json::Value = serde_json::from_slice(&capture.response.body).unwrap();
        let text = |field: &str| capture.profile[field].as_str().unwrap().to_owned();
        let number = |field: &str| capture.profile[field].as_u64().unwrap();
        let declaration = MineExternalModelDecl {
            provider: text("name"),
            model: response["model"].as_str().unwrap().into(),
            request_template: text("request_template"),
            max_candidates: number("max_candidates"),
            timeout_micros: number("timeout_micros"),
            temperature: capture.profile["temperature"].as_f64().unwrap(),
            max_tokens: number("max_tokens"),
            max_response_bytes: number("max_response_bytes"),
            endpoint: text("endpoint"),
            // Pre-existing v1 test declaration is only a credential reference.
            api_key_file: "~/.config/alfars/credentials/ds-mine.key".into(),
        };
        declaration.validate().unwrap();
        let mut request = capture.request;
        request.source = MineRunSourceDecl::ExternalModel(declaration.clone());
        let prepared = prepare_external_request(&request, &declaration).unwrap();
        let request_fingerprint = request.deterministic_fingerprint().unwrap();
        let source = decode_source_batch(
            &capture.response.body,
            &request_fingerprint,
            &request,
            &prepared,
        )
        .unwrap();
        let execution_instance_id = sha256_raw(&capture.response.body);
        let graph_id = "authentic-provider-v1-compatibility";
        let task_id = "pinned-source-byte-witness";
        let running = MineExternalRequestCheckpoint {
            format_version: 1,
            graph_id: graph_id.into(),
            graph_submitted_at_micros: u64::from(request.train.start().days()) * 86_400_000_000,
            task_id: task_id.into(),
            execution_instance_id: execution_instance_id.clone(),
            request_fingerprint: request_fingerprint.clone(),
            local_request_id: local_external_request_id(
                graph_id,
                task_id,
                &execution_instance_id,
                &request_fingerprint,
                &prepared.plan.provider,
                &prepared.plan.endpoint,
                &prepared.plan.model,
            ),
            source_batch_ordinal: 0,
            plan: prepared.plan.clone(),
            state: MineExternalRequestState::Running,
            deterministic_fingerprint: String::new(),
        }
        .seal()
        .unwrap();
        let completed = MineExternalRequestCheckpoint {
            state: MineExternalRequestState::Completed {
                source_batch: source.clone(),
            },
            deterministic_fingerprint: String::new(),
            ..running.clone()
        }
        .seal()
        .unwrap();
        let bytes = [
            ("request", request.encode_canonical().unwrap()),
            ("request_fingerprint", request_fingerprint.into_bytes()),
            (
                "external_declaration",
                serde_json::to_vec(&declaration).unwrap(),
            ),
            ("prepared_plan", serde_json::to_vec(&prepared.plan).unwrap()),
            ("prepared_http_body", prepared.body),
            ("source_batch", source.encode_canonical().unwrap()),
            ("running_checkpoint", running.encode_canonical().unwrap()),
            (
                "completed_checkpoint",
                completed.encode_canonical().unwrap(),
            ),
        ];
        let payloads = bytes
            .into_iter()
            .map(|(name, bytes)| {
                (
                    name,
                    WitnessPayload {
                        byte_count: bytes.len(),
                        sha256: sha256_raw(&bytes),
                        canonical_utf8: String::from_utf8(bytes).unwrap(),
                    },
                )
            })
            .collect::<BTreeMap<_, _>>();
        let witness = serde_json::to_vec_pretty(&serde_json::json!({
            "schema": "alfars.mine.v1-compatibility-witness.v1",
            "baseline_commit": BASELINE_COMMIT,
            "capture_sha256": sha256_raw(&capture_bytes),
            "harness_sha256": sha256_raw(include_bytes!("llm.rs")),
            "payloads": payloads,
        }))
        .unwrap();
        if let Some(expected) = std::env::var_os("ALFARS_MINE_V1_WITNESS_BASELINE") {
            assert_eq!(
                witness,
                bounded_file(Path::new(&expected)),
                "all v1 bytes and hashes must match the pre-change implementation"
            );
        }
        let output = std::env::var_os("ALFARS_MINE_V1_WITNESS_OUTPUT")
            .expect("explicit witness output required");
        std::fs::write(output, &witness).unwrap();
        println!(
            "MINE_V1_WITNESS baseline={BASELINE_COMMIT} payloads=8 bytes={} sha256={}",
            witness.len(),
            sha256_raw(&witness)
        );
    }
}
