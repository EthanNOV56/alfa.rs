//! Offline external public-API contract suite for L3 Depth-0 `alfars-mine` (ADR-019 Stage 1).
//!
//! All panels below are explicitly synthetic mathematical fixtures verifying
//! public API contracts, deterministic GP search, numeric similarity clustering,
//! legacy-free distributed execution, and fail-closed L1 credential security.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use alfars_core::ids::{
    DataVersion, DatasetHandle, InstrumentId, SchemaVersion, SourceId, StorageHandle,
};
use alfars_core::time::{
    CalendarDay, CalendarFacts, CalendarKind, CalendarVersion, Date, DateRange, Frequency,
    Timestamp, TradingDate,
};
use alfars_data::{
    AssetClass, BarCompositionRule, BarEndpoint, BoundCalendar, CaliberDecl, ColumnSlice,
    CoverageDecl, DataContract, DatasetDescriptor, DatasetRegistry, DayPriceKind, DisclosureDecl,
    FieldDType, FieldName, FieldSpec, FrequencySource, LimitBenchmark, MissingDecl, Panel,
    PanelCore, PanelInputLineage, PanelPriceBasis, PanelVersion, PitRule, Precision,
    PriceBasisDecl, RoundMethod, RoundingRule, SupplyStatus, TimestampSemantics, TradePhase,
    ZoneBasis,
};
use alfars_expr::{OperatorRegistry, parse_checked_expression};
use alfars_mine::provider::{
    MineProviderProfileV2, MineProviderSelection, ProviderCheckpointStore, ProviderError,
    ProviderRequestCheckpointV2, ProviderRequestStateV2, ProviderResponseV2,
    complete_provider_request, inspect_provider_checkpoint, prepare_provider_request,
    verify_completed_provider_source,
};
use alfars_mine::{
    CandidateExpr, CheckedFitnessEvaluator, DistributedMineCheckpoint,
    DistributedMineDiscoveryPayload, MAX_MINE_EXPR_DEPTH, MineCandidateScore, MineEngine,
    MineEquivalenceDisposition, MineEquivalenceEvidence, MineError,
    MineExternalCandidateDisposition, MineExternalCandidateEvidence,
    MineExternalCandidateRejection, MineExternalSourceBatch, MineRunRecordAssembly, MineRunRequest,
    MineRunSourceDecl, MineScoreEvidence, MineSourcePlanDecl, PanelFitnessEvaluator,
    PortableMiningPhase, SimplifyDecl, SourceKind, SourceProvenance, classify_candidate,
    correlation, derive_gp_seed, gp_execution_decl, mine_execution_fingerprint,
    mine_task_allocation_plan, resolve_recommended_expressions, run_external_search, run_gp_search,
    seal_mine_run_record, validate_checked_grammar, validate_distributed_mine_result,
};

fn synthetic_version(tag: &str) -> DataVersion {
    DataVersion {
        dataset: DatasetHandle::new(1),
        schema: SchemaVersion { major: 1, minor: 0 },
        fingerprint: tag.to_string(),
        created_at: Timestamp::from_micros(1),
        supersedes: None,
    }
}

fn synthetic_daily_contract(fields: &[&str]) -> DataContract {
    DataContract {
        fields: fields
            .iter()
            .map(|name| FieldSpec {
                name: FieldName::new(*name),
                dtype: FieldDType::Price,
                unit: "CNY".to_string(),
                range: None,
            })
            .collect(),
        timestamp: TimestampSemantics {
            zone: ZoneBasis::ExchangeLocal,
            bar_endpoint: BarEndpoint::Close,
            precision: Precision::Micro,
        },
        missing: MissingDecl {
            three_state: true,
            max_consecutive_missing: 3,
            min_coverage: 0.9,
        },
        cross_rules: vec![],
        bar_composition: BarCompositionRule {
            default_components: vec![TradePhase::Continuous],
            allow_auction: false,
            allow_after_hours: false,
            block_isolated: true,
        },
        frequency_source: FrequencySource::Direct,
        coverage: CoverageDecl {
            start: None,
            end: None,
            gaps: vec![],
        },
        rounding: RoundingRule {
            method: RoundMethod::HalfUp,
            digits: 2,
        },
        supply: SupplyStatus::Active,
        price_basis: PriceBasisDecl {
            day_price: DayPriceKind::Close,
            limit_benchmark: LimitBenchmark::PrevClose,
        },
    }
}

fn synthetic_panel_and_returns(
    start_day: u32,
    close_by_inst: &[Vec<f64>],
    vol_by_inst: &[Vec<f64>],
    ret_by_inst: &[Vec<f64>],
) -> (Panel, Vec<ColumnSlice>) {
    let rows = close_by_inst[0].len();
    let inst_count = close_by_inst.len();
    let dates = (0..rows)
        .map(|offset| TradingDate::from_days(u64::from(start_day) + offset as u64))
        .collect::<Vec<_>>();
    let instruments = (1..=inst_count)
        .map(|id| InstrumentId::new(id as u64))
        .collect::<Vec<_>>();
    // 2 channels: close (channel 0) then volume (channel 1), row-major per channel.
    let mut values = Vec::with_capacity(2 * rows * inst_count);
    for channel in [close_by_inst, vol_by_inst] {
        for row in 0..rows {
            for series in channel {
                values.push(series[row]);
            }
        }
    }
    let core = PanelCore::try_new(
        2,
        dates.clone(),
        instruments.clone(),
        values.clone(),
        vec![None; values.len()],
    )
    .expect("synthetic PanelCore");
    let mut registry = DatasetRegistry::new();
    let mut lineages = Vec::new();
    for (offset, instrument) in instruments.iter().enumerate() {
        let dataset = registry
            .register(DatasetDescriptor {
                name: format!("synthetic-contract-{}", offset + 1),
                market: "CN".to_string(),
                asset_class: AssetClass::Equity,
                contract: synthetic_daily_contract(&["close", "volume"]),
                caliber: CaliberDecl {
                    entries: Vec::new(),
                },
                disclosure: DisclosureDecl {
                    ready_by: "18:00".to_string(),
                    pit_rule: PitRule::EarliestKnowable,
                },
                frequency: Frequency::D1,
                source: SourceId(1),
                storage: StorageHandle::new(1),
            })
            .expect("register synthetic dataset");
        lineages.push(PanelInputLineage::new(
            *instrument,
            vec![FieldName::new("close"), FieldName::new("volume")],
            DataVersion {
                dataset,
                schema: SchemaVersion { major: 1, minor: 0 },
                fingerprint: format!("synthetic-ver-{}", offset + 1),
                created_at: Timestamp::from_micros(1),
                supersedes: None,
            },
        ));
    }
    let session = |hour, minute| {
        Timestamp::from_civil_utc(2024, 6, 12, hour, minute, 0, 0).expect("valid UTC session")
    };
    let calendar = BoundCalendar::try_new(
        "synthetic-calendar".to_string(),
        Arc::new(CalendarFacts {
            kind: CalendarKind::Trading,
            version: CalendarVersion::Official,
            market: "CN".to_string(),
            days: vec![CalendarDay {
                date: Date::from_civil(2024, 6, 12).expect("valid date"),
                sessions: vec![
                    (session(1, 30), session(3, 30)),
                    (session(5, 0), session(7, 0)),
                ],
                tags: Vec::new(),
            }],
            published_at: Timestamp::from_micros(1),
        }),
    )
    .expect("synthetic calendar");
    let version = PanelVersion::try_new(
        &registry,
        vec![FieldName::new("close"), FieldName::new("volume")],
        lineages,
        Timestamp::from_micros(2),
        calendar.lineage().clone(),
        None,
        PanelPriceBasis::Raw,
        &core,
    )
    .expect("synthetic PanelVersion");
    let panel = Panel::try_new(core, Vec::new(), version).expect("synthetic Panel");

    let window = DateRange::new(
        Date::from_days(start_day),
        Date::from_days(start_day + rows as u32 - 1),
    )
    .expect("synthetic DateRange");
    let returns = (0..inst_count)
        .map(|inst| ColumnSlice {
            dataset: DatasetHandle::new(1),
            window,
            rows: dates.clone(),
            columns: vec![
                (FieldName::new("close"), close_by_inst[inst].clone()),
                (FieldName::new("return"), ret_by_inst[inst].clone()),
            ],
            missing: vec![
                (FieldName::new("close"), vec![None; rows]),
                (FieldName::new("return"), vec![None; rows]),
            ],
            marks: vec![],
            version: synthetic_version(&format!("ret-{start_day}-{inst}")),
        })
        .collect::<Vec<_>>();
    (panel, returns)
}

fn base_request() -> MineRunRequest {
    MineRunRequest {
        objective: "rank_ic".into(),
        universe: vec![1, 2, 3, 4],
        operators: vec!["add".into(), "sub".into(), "neg".into()],
        fields: vec!["close".into(), "volume".into()],
        train: DateRange::new(Date::from_days(1), Date::from_days(6)).expect("train range"),
        validation: DateRange::new(Date::from_days(7), Date::from_days(12)).expect("val range"),
        test: None,
        budget: 12,
        max_task_allocation_bytes: 64 << 20,
        source: MineRunSourceDecl::Gp,
    }
}

#[test]
fn request_validation_fingerprint_and_allocation_plan_exact() {
    let mut request = base_request();
    let encoded = request.encode_canonical().unwrap();
    assert_eq!(MineRunRequest::decode_canonical(&encoded).unwrap(), request);
    let fp = request.deterministic_fingerprint().unwrap();
    assert_eq!(fp.len(), 64);
    assert!(
        fp.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    );

    request.max_task_allocation_bytes = u64::MAX;
    let peak = mine_task_allocation_plan(&request, None)
        .unwrap()
        .planned_peak_bytes;
    request.max_task_allocation_bytes = peak;
    assert_eq!(
        mine_task_allocation_plan(&request, None)
            .unwrap()
            .planned_peak_bytes,
        peak
    );
    request.max_task_allocation_bytes = peak - 1;
    assert!(mine_task_allocation_plan(&request, None).is_err());

    let decl = gp_execution_decl(&base_request(), 42).unwrap();
    assert_eq!(decl.population_size, 6);
    assert_eq!(decl.max_generations, 1);
    assert_eq!(decl.max_depth, MAX_MINE_EXPR_DEPTH as u64);
}

#[test]
fn grammar_validation_and_classification_precedence() {
    let registry = OperatorRegistry::platform();
    let ops = vec!["add".to_string(), "sub".to_string()];
    let fields = vec!["close".to_string(), "volume".to_string()];
    assert!(matches!(
        classify_candidate(
            "1d:close + 1d:volume",
            &ops,
            &fields,
            MAX_MINE_EXPR_DEPTH,
            &registry
        ),
        MineExternalCandidateDisposition::Accepted { .. }
    ));
    let checked = parse_checked_expression("1d:close + 1d:volume", &registry).unwrap();
    assert!(validate_checked_grammar(&checked, &ops, &fields, Some(MAX_MINE_EXPR_DEPTH)).is_ok());
    assert_eq!(
        classify_candidate(
            "1d:close * 1d:volume",
            &ops,
            &fields,
            MAX_MINE_EXPR_DEPTH,
            &registry
        ),
        MineExternalCandidateDisposition::Rejected {
            reason: MineExternalCandidateRejection::OperatorNotAllowed,
        }
    );
    assert_eq!(
        classify_candidate(
            "1d:close + 1d:high",
            &ops,
            &fields,
            MAX_MINE_EXPR_DEPTH,
            &registry
        ),
        MineExternalCandidateDisposition::Rejected {
            reason: MineExternalCandidateRejection::FieldNotAllowed,
        }
    );
}

#[test]
fn gp_search_determinism_cache_parity_and_numeric_similarity_dedup() {
    let close = vec![
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        vec![2.0, 4.0, 6.0, 8.0, 10.0, 12.0],
        vec![4.0, 5.0, 7.0, 10.0, 14.0, 19.0],
        vec![10.0, 12.0, 15.0, 19.0, 24.0, 30.0],
    ];
    let volume = vec![
        vec![100.0, 90.0, 110.0, 80.0, 120.0, 95.0],
        vec![50.0, 70.0, 60.0, 85.0, 75.0, 65.0],
        vec![200.0, 180.0, 210.0, 175.0, 195.0, 205.0],
        vec![150.0, 160.0, 140.0, 170.0, 155.0, 165.0],
    ];
    let ret = vec![
        vec![0.01, 0.01, 0.02, 0.01, 0.02, 0.01],
        vec![0.02, 0.03, 0.03, 0.04, 0.03, 0.04],
        vec![0.03, 0.04, 0.05, 0.05, 0.06, 0.05],
        vec![0.05, 0.06, 0.07, 0.08, 0.09, 0.08],
    ];

    let (train_panel_a, train_ret_a) = synthetic_panel_and_returns(1, &close, &volume, &ret);
    let (val_panel_a, val_ret_a) = synthetic_panel_and_returns(7, &close, &volume, &ret);
    let (train_panel_b, train_ret_b) = synthetic_panel_and_returns(1, &close, &volume, &ret);
    let (val_panel_b, val_ret_b) = synthetic_panel_and_returns(7, &close, &volume, &ret);

    let req = base_request();
    let train_uncached =
        PanelFitnessEvaluator::new(train_panel_a, train_ret_a, "CN", synthetic_version("t1"));
    let val_uncached =
        PanelFitnessEvaluator::new(val_panel_a, val_ret_a, "CN", synthetic_version("v1"));
    let res_a = run_gp_search(
        "contract-gp",
        &req,
        42,
        Box::new(train_uncached),
        &val_uncached,
    )
    .unwrap();

    let train_cached =
        PanelFitnessEvaluator::new(train_panel_b, train_ret_b, "CN", synthetic_version("t2"))
            .with_cache_budget(1 << 20)
            .unwrap();
    let val_cached =
        PanelFitnessEvaluator::new(val_panel_b, val_ret_b, "CN", synthetic_version("v2"))
            .with_cache_budget(1 << 20)
            .unwrap();
    let res_b =
        run_gp_search("contract-gp", &req, 42, Box::new(train_cached), &val_cached).unwrap();
    assert_eq!(res_a, res_b);
    assert!(val_cached.cache_stats().entries > 0);

    // Numeric similarity dedup: `1d:close` and `neg(1d:close)` have |corr| == 1.0 >= 0.95.
    let (train_panel_c, train_ret_c) = synthetic_panel_and_returns(1, &close, &volume, &ret);
    let (val_panel_c, val_ret_c) = synthetic_panel_and_returns(7, &close, &volume, &ret);
    let train_eval =
        PanelFitnessEvaluator::new(train_panel_c, train_ret_c, "CN", synthetic_version("t3"))
            .with_cache_budget(1 << 20)
            .unwrap();
    let val_eval =
        PanelFitnessEvaluator::new(val_panel_c, val_ret_c, "CN", synthetic_version("v3"));
    let reg = OperatorRegistry::platform();
    let c_pos = parse_checked_expression("1d:close", &reg).unwrap();
    let c_neg = parse_checked_expression("neg(1d:close)", &reg).unwrap();
    let sim = train_eval
        .numeric_similarity(&c_pos, &c_neg)
        .unwrap()
        .unwrap();
    assert!((sim + 1.0).abs() < 1e-12);
    assert_eq!(
        correlation(
            &[Some(1.0), Some(2.0), Some(3.0)],
            &[Some(2.0), Some(4.0), Some(6.0)]
        ),
        Some(1.0)
    );

    let prov = SourceProvenance {
        source: SourceKind::ExternalModel,
        request_id: "sim-check".into(),
        model_version: None,
        prompt_hash: None,
        at: Timestamp::from_micros(0),
    };
    let ext = run_external_search(
        &req,
        vec![
            CandidateExpr {
                expression: "1d:close".into(),
                provenance: prov.clone(),
                metadata: Vec::new(),
            },
            CandidateExpr {
                expression: "neg(1d:close)".into(),
                provenance: prov,
                metadata: Vec::new(),
            },
        ],
        &train_eval,
        &val_eval,
    )
    .unwrap();
    assert_eq!(
        ext.candidates
            .iter()
            .filter(|c| c.equivalence.disposition == MineEquivalenceDisposition::NumericEquivalent)
            .count(),
        1
    );
    assert_eq!(ext.recommendations.len(), 1);
}

#[test]
fn portable_mining_phase_distributed_execution_and_validation() {
    let close = vec![
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        vec![2.0, 4.0, 6.0, 8.0, 10.0, 12.0],
        vec![4.0, 5.0, 7.0, 10.0, 14.0, 19.0],
        vec![10.0, 12.0, 15.0, 19.0, 24.0, 30.0],
    ];
    let volume = vec![
        vec![10.0, 20.0, 15.0, 25.0, 18.0, 22.0],
        vec![30.0, 25.0, 35.0, 28.0, 32.0, 31.0],
        vec![12.0, 18.0, 16.0, 20.0, 22.0, 19.0],
        vec![40.0, 42.0, 39.0, 45.0, 41.0, 44.0],
    ];
    let ret = vec![
        vec![0.01, 0.01, 0.02, 0.01, 0.02, 0.01],
        vec![0.02, 0.03, 0.03, 0.04, 0.03, 0.04],
        vec![0.03, 0.04, 0.05, 0.05, 0.06, 0.05],
        vec![0.05, 0.06, 0.07, 0.08, 0.09, 0.08],
    ];
    let make_phases = || {
        let (train_panel, train_returns) = synthetic_panel_and_returns(1, &close, &volume, &ret);
        let (val_panel, val_returns) = synthetic_panel_and_returns(7, &close, &volume, &ret);
        (
            PortableMiningPhase {
                panel: train_panel,
                returns: train_returns,
                input_fingerprint: "a".repeat(64),
                cutoff_micros: 1_000_000,
                generation: 1,
                calendar_fingerprint: "c".repeat(64),
            },
            PortableMiningPhase {
                panel: val_panel,
                returns: val_returns,
                input_fingerprint: "b".repeat(64),
                cutoff_micros: 1_000_000,
                generation: 1,
                calendar_fingerprint: "c".repeat(64),
            },
        )
    };
    let payload = DistributedMineDiscoveryPayload {
        format_version: 1,
        request: base_request(),
        request_ordinal: 0,
        task_fingerprint: "d".repeat(64),
        deterministic_seed: 12345,
        max_task_allocation_bytes: 64 << 20,
    };
    let payload_bytes = payload.encode_canonical().unwrap();
    assert_eq!(
        DistributedMineDiscoveryPayload::decode_canonical(&payload_bytes).unwrap(),
        payload
    );
    let checkpoint = DistributedMineCheckpoint::started(&payload).unwrap();
    let cp_bytes = checkpoint.encode_canonical().unwrap();
    assert_eq!(
        DistributedMineCheckpoint::decode_canonical(&cp_bytes).unwrap(),
        checkpoint
    );

    let (train, val) = make_phases();
    let record = MineEngine::execute_distributed_task(&payload, train, val).unwrap();
    validate_distributed_mine_result(&payload, &record).unwrap();

    let (train2, val2) = make_phases();
    let resumed = MineEngine::resume_distributed_task(&payload, &checkpoint, train2, val2).unwrap();
    assert_eq!(record, resumed);

    // Mismatched cutoff fails closed with DistributedContractViolation.
    let (train3, mut val3) = make_phases();
    val3.cutoff_micros += 1;
    assert_eq!(
        MineEngine::execute_distributed_task(&payload, train3, val3),
        Err(MineError::DistributedContractViolation)
    );
}

#[cfg(unix)]
#[test]
fn l1_secret_bytes_and_permissive_dotenv_fail_closed() {
    use std::os::unix::fs::PermissionsExt;

    #[derive(Default)]
    struct MemStore(Mutex<BTreeMap<String, Vec<u8>>>);
    impl ProviderCheckpointStore for MemStore {
        fn load(&self, key: &str) -> Result<Option<Vec<u8>>, String> {
            Ok(self.0.lock().unwrap().get(key).cloned())
        }
        fn insert_if_absent(&self, key: &str, bytes: &[u8]) -> Result<bool, String> {
            let mut map = self.0.lock().unwrap();
            if map.contains_key(key) {
                return Ok(false);
            }
            map.insert(key.into(), bytes.to_vec());
            Ok(true)
        }
        fn compare_exchange(
            &self,
            key: &str,
            expected: &[u8],
            next: &[u8],
        ) -> Result<bool, String> {
            let mut map = self.0.lock().unwrap();
            if map.get(key).map(Vec::as_slice) != Some(expected) {
                return Ok(false);
            }
            map.insert(key.into(), next.to_vec());
            Ok(true)
        }
    }

    let secret = alfars_persistence::fs::credential::SecretBytes::from_bytes(b"tok".to_vec());
    assert_eq!(format!("{secret:?}"), "SecretBytes([REDACTED])");

    let toml_cfg = r#"
[mine.providers.test_profile]
transport = "openai_json"
endpoint = "https://api.example.com/v1/chat/completions"
model = "test-model"
expected_returned_model = "test-model"
api_key_env = "ALFARS_CONTRACT_ABSENT_CREDENTIAL_KEY"
request_template = "Return factor expressions as JSON."
max_candidates = 4
timeout_micros = 30000000
temperature = 0.0
max_tokens = 512
max_response_bytes = 65536
max_requests = 1
"#;
    let profile = MineProviderProfileV2::from_toml(toml_cfg, "test_profile").unwrap();
    let req = base_request();
    let prepared = prepare_provider_request(&req, &profile).unwrap();

    let dir = tempfile::tempdir().unwrap();
    let env_file = dir.path().join(".env");
    std::fs::write(
        &env_file,
        "ALFARS_CONTRACT_ABSENT_CREDENTIAL_KEY=test-token-value\n",
    )
    .unwrap();
    std::fs::set_permissions(&env_file, std::fs::Permissions::from_mode(0o644)).unwrap();

    let store = MemStore::default();
    let err = complete_provider_request(&store, "contract-owner", &req, &prepared, Some(&env_file))
        .unwrap_err();
    assert!(matches!(err, ProviderError::Credential { .. }));
    assert!(
        store.0.lock().unwrap().is_empty(),
        "permissive 0o644 .env must fail closed before writing any checkpoint"
    );
}

#[test]
fn checked_candidate_boundary_zero_raw_parser_or_fitness_escapes() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let forbidden_parse_expr = ["parse_", "expression("].concat();
    let forbidden_parse_prog = ["parse_", "program("].concat();
    let forbidden_raw_fit = ["dyn ", "FitnessEvaluator"].concat();
    for path in [
        "src/distributed.rs",
        "src/error.rs",
        "src/evaluator.rs",
        "src/external.rs",
        "src/gp.rs",
        "src/grammar.rs",
        "src/hash.rs",
        "src/lib.rs",
        "src/llm.rs",
        "src/provider.rs",
        "src/records.rs",
        "src/search.rs",
    ] {
        let source = std::fs::read_to_string(root.join(path)).expect("production source");
        let prod = source.split("#[cfg(test)]").next().unwrap_or(&source);
        assert!(
            !prod.contains(&forbidden_parse_expr),
            "raw parser escape in {path}"
        );
        assert!(
            !prod.contains(&forbidden_parse_prog),
            "raw parser escape in {path}"
        );
        assert!(
            !prod.contains(&forbidden_raw_fit),
            "raw fitness escape in {path}"
        );
    }
}

#[test]
fn stage2_absorbed_records_and_provider_inspection_public_contracts() {
    // 1. MineRunRequest::validate_operators
    let mut req = base_request();
    assert!(req.validate_operators().is_ok());
    req.operators.push("unknown_stage2_op".into());
    assert_eq!(
        req.validate_operators().unwrap_err(),
        "unknown Expr operator \"unknown_stage2_op\""
    );

    // 2. derive_gp_seed, mine_execution_fingerprint, seal_mine_run_record golden SHA-256 parity
    let golden_req = MineRunRequest {
        objective: "rank_ic".into(),
        universe: vec![1, 2, 3],
        operators: vec!["add".into(), "ts_mean".into()],
        fields: vec!["close".into(), "volume".into()],
        train: DateRange::new(Date::from_days(1), Date::from_days(10)).expect("train"),
        validation: DateRange::new(Date::from_days(11), Date::from_days(15)).expect("val"),
        test: None,
        budget: 20,
        max_task_allocation_bytes: 1 << 20,
        source: MineRunSourceDecl::Gp,
    };
    let req_fp = golden_req.deterministic_fingerprint().unwrap();
    let train_fp = "a".repeat(64);
    let val_fp = "b".repeat(64);
    let cutoff = 1_700_000_000_000_000u64;
    let generation = 7u64;
    let seed = derive_gp_seed(&req_fp, &train_fp, &val_fp, cutoff, generation).unwrap();
    assert_eq!(seed, 0xc573_892b_1d7e_6238);

    let plan = MineSourcePlanDecl::Gp(gp_execution_decl(&golden_req, seed).unwrap());
    let exec_fp =
        mine_execution_fingerprint(&req_fp, &train_fp, &val_fp, cutoff, generation, &plan).unwrap();
    assert_eq!(
        exec_fp,
        "f60e5170084f767a5e06c2c2fb32f875c2bc53e22f41d34760d5d7916b1074e2"
    );

    let sealed = seal_mine_run_record(MineRunRecordAssembly {
        task_id: format!("mine-{req_fp}"),
        request: golden_req,
        train_input_fingerprint: train_fp,
        validation_input_fingerprint: val_fp,
        cutoff_micros: cutoff,
        generation,
        calendar_fingerprint: "c".repeat(64),
        source_plan: plan,
        source_completion: None,
        source_artifact: None,
        candidates: Vec::new(),
        recommendations: Vec::new(),
        train_evaluations: 4,
        validation_evaluations: 2,
    })
    .unwrap();
    assert_eq!(sealed.execution_fingerprint, exec_fp);
    assert_eq!(
        sealed.input_fingerprint,
        "e7bc3e981af89a7a49998f01362e499ca0e2b9d2fcca5ac1096c340e17f546bb"
    );
    assert_eq!(
        sealed.cutoff_fingerprint,
        "a9e1911a3833852f7fb074bef562d37ddc82e1ae90594010642f67d78b06d370"
    );
    assert_eq!(
        sealed.test_declaration_fingerprint,
        "1e2a9e8829c8abe5d3edf91078e8359901f478a2e6369e2178bc342b47fa6012"
    );
    assert_eq!(sealed.budget_used, 6);
    assert!(sealed.validate().is_ok());

    // 3. MineExternalSourceBatch::{completion_decl, source_id}
    let batch = MineExternalSourceBatch {
        format_version: 1,
        request_fingerprint: req_fp,
        provider: "deepseek".into(),
        requested_model: "deepseek-flash".into(),
        provider_response_id: "resp-contract-1".into(),
        returned_model: "deepseek-flash".into(),
        finish_reason: "stop".into(),
        prompt_hash: "d".repeat(64),
        request_body_fingerprint: "e".repeat(64),
        candidates: vec![MineExternalCandidateEvidence {
            ordinal: 0,
            expression: "1d:close".into(),
            rationale: None,
            disposition: MineExternalCandidateDisposition::Accepted {
                canonical_expression: "1d:close".into(),
            },
        }],
        accepted_count: 1,
        rejected_count: 0,
        deterministic_fingerprint: String::new(),
    }
    .seal()
    .unwrap();
    let completion = batch.completion_decl();
    let source_id = batch.source_id();
    assert_eq!(
        completion.source_batch_fingerprint,
        batch.deterministic_fingerprint
    );
    assert_eq!(source_id.role, "mine-source");
    assert_eq!(
        source_id.payload_fingerprint,
        batch.deterministic_fingerprint
    );

    // 4. resolve_recommended_expressions bit-exactness and lexicographic selection
    let prov = SourceProvenance {
        source: SourceKind::Gp,
        request_id: "gp-contract-0-0".into(),
        model_version: None,
        prompt_hash: None,
        at: Timestamp::from_micros(0),
    };
    let make_score = |expr: &str, canonical: &str, val: f64| MineCandidateScore {
        expression: expr.into(),
        canonical_expression: canonical.into(),
        provenance: prov.clone(),
        generation: 0,
        ordinal: 0,
        train: MineScoreEvidence::Measured {
            signed_mean_rank_ic: 0.2,
            measured_dates: 4,
        },
        validation: MineScoreEvidence::Measured {
            signed_mean_rank_ic: val,
            measured_dates: 4,
        },
        equivalence: MineEquivalenceEvidence {
            disposition: MineEquivalenceDisposition::Distinct,
            canonical_representative: canonical.into(),
            numeric_representative: None,
            similarity: None,
        },
        simplification: SimplifyDecl {
            rule: "none".into(),
            domain_preserved: true,
            nan_preserved: true,
            boundary_preserved: true,
        },
        direction: None,
        node_count: 1,
    };
    let cands = vec![
        make_score("1d:volume + 1d:close", "add(1d:close,1d:volume)", 0.5),
        make_score("1d:close + 1d:volume", "add(1d:close,1d:volume)", 0.5),
    ];
    let recs = vec![("add(1d:close,1d:volume)".into(), 0.5)];
    let resolved = resolve_recommended_expressions(&cands, &recs).unwrap();
    assert_eq!(
        resolved,
        vec![("add(1d:close,1d:volume)", "1d:close + 1d:volume", 0.5)]
    );
    assert_eq!(
        resolve_recommended_expressions(&cands, &[("add(1d:close,1d:volume)".into(), -0.5)]),
        Err(MineError::Internal)
    );

    // 5. MineProviderSelection, inspect_provider_checkpoint, verify_completed_provider_source
    #[derive(Default)]
    struct ReadOnlyMemStore(Mutex<BTreeMap<String, Vec<u8>>>);
    impl ProviderCheckpointStore for ReadOnlyMemStore {
        fn load(&self, key: &str) -> Result<Option<Vec<u8>>, String> {
            Ok(self.0.lock().unwrap().get(key).cloned())
        }
        fn insert_if_absent(&self, _key: &str, _bytes: &[u8]) -> Result<bool, String> {
            Err("read-only inspection store forbids insert_if_absent".into())
        }
        fn compare_exchange(
            &self,
            _key: &str,
            _expected: &[u8],
            _next: &[u8],
        ) -> Result<bool, String> {
            Err("read-only inspection store forbids compare_exchange".into())
        }
    }

    let dir = tempfile::tempdir().unwrap();
    let cfg_path = dir.path().join("providers.toml");
    let toml_cfg = r#"
[mine.providers.contract_profile]
transport = "openai_json"
endpoint = "https://api.example.com/v1/chat/completions"
model = "contract-model"
expected_returned_model = "contract-model"
api_key_env = "ALFARS_CONTRACT_API_KEY"
request_template = "Return factor expressions as JSON."
max_candidates = 4
timeout_micros = 30000000
temperature = 0.0
max_tokens = 512
max_response_bytes = 65536
max_requests = 1
"#;
    std::fs::write(&cfg_path, toml_cfg).unwrap();
    let selection = MineProviderSelection {
        config_path: cfg_path.to_str().unwrap().to_string(),
        profile_name: "contract_profile".into(),
    };
    let profile = selection.load_profile().unwrap();
    let base_req = base_request();
    let store = ReadOnlyMemStore::default();
    assert_eq!(
        inspect_provider_checkpoint(&store, "contract-owner", &base_req, &profile).unwrap(),
        None
    );

    // Prepare a synthetic Completed checkpoint via public decode/seal flow and verify read-only inspection.
    let prepared = prepare_provider_request(&base_req, &profile).unwrap();
    let key = prepared.checkpoint_key("contract-owner").unwrap();
    let synthetic_resp = ProviderResponseV2 {
        status: 200,
        body: serde_json::to_vec(&serde_json::json!({
            "id": "resp-stage2-contract",
            "model": "contract-model",
            "choices": [{
                "finish_reason": "stop",
                "message": {
                    "content": "{\"candidates\":[{\"expression\":\"1d:close + 1d:volume\",\"rationale\":\"contract\"}],\"error\":null}"
                }
            }],
            "usage": null
        }))
        .unwrap(),
        body_complete: true,
    };
    // Exercise complete_provider_request on a writable temp store pre-seeded with Received
    // (never touches network), then copy the sealed Completed bytes to ReadOnlyMemStore.
    #[derive(Default)]
    struct WritableMemStore(Mutex<BTreeMap<String, Vec<u8>>>);
    impl ProviderCheckpointStore for WritableMemStore {
        fn load(&self, key: &str) -> Result<Option<Vec<u8>>, String> {
            Ok(self.0.lock().unwrap().get(key).cloned())
        }
        fn insert_if_absent(&self, key: &str, bytes: &[u8]) -> Result<bool, String> {
            let mut map = self.0.lock().unwrap();
            if map.contains_key(key) {
                return Ok(false);
            }
            map.insert(key.into(), bytes.to_vec());
            Ok(true)
        }
        fn compare_exchange(
            &self,
            key: &str,
            expected: &[u8],
            next: &[u8],
        ) -> Result<bool, String> {
            let mut map = self.0.lock().unwrap();
            if map.get(key).map(Vec::as_slice) != Some(expected) {
                return Ok(false);
            }
            map.insert(key.into(), next.to_vec());
            Ok(true)
        }
    }
    let writable = WritableMemStore::default();
    // Build Received checkpoint through JSON+seal via complete_provider_request's replay path:
    let received_unsigned = ProviderRequestCheckpointV2 {
        format_version: 2,
        owner: "contract-owner".into(),
        plan: prepared.plan.clone(),
        response: Some(synthetic_resp),
        state: ProviderRequestStateV2::Received,
        deterministic_fingerprint: String::new(),
    };
    let received_json = serde_json::to_vec(&received_unsigned).unwrap();
    // Compute domain-framed SHA-256 via L0a Sha256Sink (same contract as provider.rs)
    let mut sink = alfars_core::codec::canonical_json::Sha256Sink::new();
    std::io::Write::write_all(&mut sink, b"alfars.mine.provider-checkpoint.v2\0").unwrap();
    std::io::Write::write_all(&mut sink, &(received_json.len() as u64).to_be_bytes()).unwrap();
    std::io::Write::write_all(&mut sink, &received_json).unwrap();
    let (_, digest) = sink.finish();
    let received = ProviderRequestCheckpointV2 {
        deterministic_fingerprint: alfars_core::ids::Sha256Hex::<()>::from_bytes(digest)
            .into_inner(),
        ..received_unsigned
    };
    writable
        .insert_if_absent(&key, &received.encode_canonical().unwrap())
        .unwrap();
    let completed_source =
        complete_provider_request(&writable, "contract-owner", &base_req, &prepared, None).unwrap();
    let completed_bytes = writable.load(&key).unwrap().unwrap();
    store.0.lock().unwrap().insert(key, completed_bytes);

    let inspected = inspect_provider_checkpoint(&store, "contract-owner", &base_req, &profile)
        .unwrap()
        .unwrap();
    assert!(matches!(
        inspected.state,
        ProviderRequestStateV2::Completed { .. }
    ));
    verify_completed_provider_source(
        &store,
        "contract-owner",
        &base_req,
        &profile,
        &completed_source,
    )
    .unwrap();
    assert!(matches!(
        verify_completed_provider_source(
            &store,
            "wrong-owner",
            &base_req,
            &profile,
            &completed_source,
        ),
        Err(ProviderError::Invalid(_))
    ));
}
