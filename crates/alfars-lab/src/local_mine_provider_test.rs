//! Separately invoked, single-attempt provider verification. The warehouse
//! declaration and paid-attempt owner survive a failed or interrupted test.

use super::*;
use alfars_mine::provider::{
    MineProviderThinking, MineProviderTransport, ProviderRequestCheckpointV2,
    complete_provider_request, prepare_provider_request,
};
use alfars_persistence::FactorWarehouseConfig;

#[test]
#[ignore = "one bounded paid request; requires ALFARS_RUN_DEEPSEEK_PROBE=1 and explicit credential/capture paths"]
fn local_mine_provider_single_live_capture() {
    assert_eq!(
        std::env::var("ALFARS_RUN_DEEPSEEK_PROBE").as_deref(),
        Ok("1")
    );
    let capture = std::path::PathBuf::from(
        std::env::var_os("ALFARS_MINE_PROVIDER_CAPTURE").expect("explicit capture path"),
    );
    let credential_file = std::path::PathBuf::from(
        std::env::var_os("ALFARS_MINE_ENV_FILE").expect("explicit runtime-only dotenv path"),
    );
    let workspace = std::env::current_dir().expect("worktree directory");
    assert!(capture.is_absolute() && capture.starts_with(&workspace));
    assert!(
        !capture
            .components()
            .any(|part| part == std::path::Component::ParentDir)
    );
    let directory = capture.parent().expect("capture parent");
    std::fs::create_dir_all(directory).expect("own evidence directory");
    let config = FactorWarehouseConfig {
        format_version: 1,
        research_namespace: "local-mine-provider-verification".into(),
        root: directory.join("provider-warehouse"),
        max_artifact_bytes: 64 << 20,
        max_inline_metadata_bytes: 256 << 10,
        max_batch_metadata_bytes: 16 << 20,
        max_batch_metadata_rows: 256,
        max_batch_candidates: 32,
        max_query_rows: 64,
        orphan_grace_micros: 86_400_000_000,
    };
    let store =
        FactorWarehouseStore::open(&config).expect("dedicated provider verification warehouse");
    store
        .initialize()
        .expect("initialize dedicated provider verification warehouse");
    let journal = Journal {
        store,
        context: ArtifactWriteContext {
            attempted_at_micros: u64::try_from(chrono::Utc::now().timestamp_micros()).unwrap(),
            code_git_hash: alfars_core::build_info::git_hash().into(),
        },
        cap: 64 << 20,
    };
    let mut request = {
        let (record, evaluator, validation) = crate::scheduler::retained_mine_performance_fixture();
        drop(evaluator);
        drop(validation);
        record.request
    };
    request.max_task_allocation_bytes = 256 << 20;
    let profile = MineProviderProfileV2 {
        format_version: 2,
        name: "deepseek_probe".into(),
        transport: MineProviderTransport::DeepSeekJson,
        endpoint: "https://api.deepseek.com/chat/completions".into(),
        model: "deepseek-flash".into(),
        expected_returned_model: "deepseek-flash".into(),
        api_key_env: "DEEPSEEK_API_KEY".into(),
        request_template: "Return four distinct daily equity factor expressions as JSON using only the supplied fields and operators.".into(),
        max_candidates: 4,
        timeout_micros: 60_000_000,
        temperature: Some(0.0),
        max_tokens: 2048,
        max_response_bytes: 1 << 20,
        max_requests: 1,
        thinking: Some(MineProviderThinking::Disabled),
        reasoning_effort: None,
    };
    const OWNER: &str = "local-mine-single-deepseek-verification-20261018";
    // A changed declaration cannot evade an earlier Running checkpoint by
    // computing a new request key. This fixed gate is immutable across runs.
    journal
        .put(
            &key("live-provider-declaration", OWNER).unwrap(),
            &(&request, &profile),
        )
        .expect("live verification declaration must match the first invocation");
    let prepared =
        prepare_provider_request(&request, &profile).expect("bounded real-case provider request");
    let provider_key = prepared.checkpoint_key(OWNER).unwrap();
    let existing = ProviderCheckpointStore::load(&journal, &provider_key)
        .unwrap()
        .is_some();
    let outcome =
        complete_provider_request(&journal, OWNER, &request, &prepared, Some(&credential_file));
    let checkpoint = ProviderCheckpointStore::load(&journal, &provider_key)
        .unwrap()
        .map(|bytes| ProviderRequestCheckpointV2::decode_canonical(&bytes).unwrap());
    if let Some(response) = checkpoint.and_then(|value| value.response) {
        let bytes = serde_json::to_vec(&serde_json::json!({
            "request": &request,
            "profile": &profile,
            "response": response,
        }))
        .unwrap();
        if capture.exists() {
            assert_eq!(
                std::fs::read(&capture).unwrap(),
                bytes,
                "authentic capture is immutable"
            );
        } else {
            use std::io::Write;
            let mut file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&capture)
                .expect("create authentic response capture once");
            file.write_all(&bytes).unwrap();
            file.sync_all().unwrap();
        }
    }
    let source = outcome
        .expect("single bounded provider request; failed receipts remain available without retry");
    assert!(source.accepted_count > 0);
    println!(
        "provider_probe new_attempt={} requested={} returned={} accepted={} rejected={} usage={} response_sha256={}",
        usize::from(!existing),
        source.requested_model,
        source.returned_model,
        source.accepted_count,
        source.rejected_count,
        serde_json::to_string(&source.usage).unwrap(),
        source.response_fingerprint,
    );
}
