//! The same harness runs in the pinned pre-change source archive and current
//! source. It consumes one authentic response and never invokes a transport.

use super::*;
use std::collections::BTreeMap;
use std::path::Path;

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

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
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
        // This pre-existing v1 test declaration is only a credential reference.
        // The harness never opens it and never maps a v2 credential to a file.
        api_key_file: "~/.config/alfars/credentials/ds-mine.key".into(),
    };
    declaration.validate().unwrap();
    let mut request = capture.request;
    request.source = crate::MineRunSourceDecl::ExternalModel(declaration.clone());
    let prepared = prepare_external_request(&request, &declaration).unwrap();
    let request_fingerprint = request.deterministic_fingerprint().unwrap();
    let source = decode_source_batch(
        &capture.response.body,
        &request_fingerprint,
        &request,
        &prepared,
    )
    .unwrap();
    let execution_instance_id = sha256(&capture.response.body);
    let graph_id = "authentic-provider-v1-compatibility";
    let task_id = "pinned-source-byte-witness";
    let running = MineExternalRequestCheckpoint {
        format_version: 1,
        graph_id: graph_id.into(),
        graph_submitted_at_micros: request.train.start.days() as u64 * 86_400_000_000,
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
                    sha256: sha256(&bytes),
                    canonical_utf8: String::from_utf8(bytes).unwrap(),
                },
            )
        })
        .collect::<BTreeMap<_, _>>();
    let witness = serde_json::to_vec_pretty(&serde_json::json!({
        "schema": "alfars.mine.v1-compatibility-witness.v1",
        "baseline_commit": BASELINE_COMMIT,
        "capture_sha256": sha256(&capture_bytes),
        "harness_sha256": sha256(include_bytes!("provider_v1_witness.rs")),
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
        sha256(&witness)
    );
}
