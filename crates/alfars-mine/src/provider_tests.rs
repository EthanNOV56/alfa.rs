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
    fn compare_exchange(&self, key: &str, expected: &[u8], next: &[u8]) -> Result<bool, String> {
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
        _: &ProviderSecret,
    ) -> Result<ProviderResponseV2, ProviderError> {
        self.0.fetch_add(1, Ordering::SeqCst);
        panic!("replay must never call the provider wire")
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
        ProviderRequestCheckpointV2::decode_canonical(&store.load(&key).unwrap().unwrap()).unwrap(),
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
        assert_eq!(secret.0.as_slice(), architecture.as_bytes());
        assert_eq!(format!("{secret:?}"), "ProviderSecret([REDACTED])");
        assert!(secret.authorization_header().unwrap().is_sensitive());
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
        let mut profile = MineProviderProfileV2::from_toml(DEEPSEEK_CONFIG, "deepseek").unwrap();
        profile.api_key_env = VALUE.into();
        let file = std::env::var_os(FILE).unwrap();
        let result = load_credential(&profile, Some(Path::new(&file)));
        match case.as_str() {
            "present" => assert_eq!(
                result.unwrap().0.as_slice(),
                std::env::consts::ARCH.as_bytes()
            ),
            "absent" => assert_eq!(
                result.unwrap().0.as_slice(),
                std::env::consts::OS.as_bytes()
            ),
            "invalid" => assert!(matches!(result, Err(ProviderError::Credential { .. }))),
            _ => panic!("unknown credential precedence test case"),
        }
        return;
    }
    let directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/local-mine-provider-tests");
    std::fs::create_dir_all(&directory).unwrap();
    let temporary = tempfile::tempdir_in(directory).unwrap();
    let file = temporary.path().join(".env");
    std::fs::write(&file, format!("{VALUE}={}\n", std::env::consts::OS)).unwrap();
    // Child-specific environment assignments avoid process-global mutation
    // and parallel test races. Both values are real, nonsecret host metadata.
    for case in ["present", "absent", "invalid"] {
        let mut child = std::process::Command::new(std::env::current_exe().unwrap());
        child
            .args([
                "--exact",
                "mine::provider::tests::local_mine_provider_environment_precedence",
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
        assert!(
            output.status.success(),
            "credential precedence child failed: {}",
            String::from_utf8_lossy(&output.stdout)
        );
        assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed"));
    }
}

#[test]
fn local_mine_provider_frozen_config_file() {
    let directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/local-mine-provider-tests");
    std::fs::create_dir_all(&directory).unwrap();
    let temporary = tempfile::tempdir_in(directory).unwrap();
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
    }
    impl ProviderWire for InterruptedWire<'_> {
        fn send_once(
            &self,
            _: &MineProviderProfileV2,
            _: &[u8],
            _: &ProviderSecret,
        ) -> Result<ProviderResponseV2, ProviderError> {
            self.attempts.fetch_add(1, Ordering::SeqCst);
            let durable = self
                .store
                .load(&self.key)
                .unwrap()
                .expect("attempt precedes send");
            let durable = ProviderRequestCheckpointV2::decode_canonical(&durable).unwrap();
            assert_eq!(durable.state, ProviderRequestStateV2::Running);
            assert!(durable.response.is_none());
            Err(ProviderError::Invalid(
                "interrupted transport has no response",
            ))
        }
    }
    let mut profile = MineProviderProfileV2::from_toml(DEEPSEEK_CONFIG, "deepseek").unwrap();
    profile.api_key_env = "ALFARS_LOCAL_MINE_ABSENT_CREDENTIAL_INTERRUPT".into();
    assert!(std::env::var_os(&profile.api_key_env).is_none());
    let directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/local-mine-provider-tests");
    std::fs::create_dir_all(&directory).unwrap();
    let temporary = tempfile::tempdir_in(directory).unwrap();
    let env_file = temporary.path().join(".env");
    // Real platform metadata exercises transport control flow; no API key or
    // invented provider response is used and no network operation occurs.
    std::fs::write(
        &env_file,
        format!("{}={}\n", profile.api_key_env, std::env::consts::ARCH),
    )
    .unwrap();
    let request = retained_declaration();
    let prepared = prepare_provider_request(&request, &profile).unwrap();
    let owner = "local-mine-provider-interrupted-send";
    let store = TestCheckpointStore::default();
    let wire = InterruptedWire {
        store: &store,
        key: prepared.checkpoint_key(owner).unwrap(),
        attempts: AtomicUsize::new(0),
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
    // A credential reference is local control-plane configuration. Changing it
    // leaves the exact recorded HTTP request body unchanged, and proves that
    // both receipt interpretation and completed replay need no credential.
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

    // These are fault transformations of the observed response, never invented
    // provider output used as a correctness anchor.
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
        // Duplicate invocation preserves the exact failed receipt and cannot
        // re-enter the paid wire, including model mismatch and truncation.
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
