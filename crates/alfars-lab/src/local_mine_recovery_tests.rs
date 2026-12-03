//! Recovery regression anchors over a genuine, already published Python run.
//! Invoke serially with the acceptance config/id emitted by the Python test.

use super::*;
use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::Mutex;

use alfars_expr::FactorDirection;
use alfars_persistence::{WarehouseArtifactManifest, WarehouseBatchId, WarehouseEntityKind};

static ACCEPTANCE: Mutex<()> = Mutex::new(());

fn acceptance() -> (PathBuf, MineWorkflowId) {
    let config = PathBuf::from(
        std::env::var_os("ALFARS_LOCAL_MINE_ACCEPTANCE_CONFIG")
            .expect("genuine Python workflow config required"),
    );
    assert!(
        config.is_absolute(),
        "use an absolute acceptance config path"
    );
    let canonical_config = config.canonicalize().expect("existing acceptance config");
    let workspace = std::env::current_dir().unwrap().canonicalize().unwrap();
    assert!(
        canonical_config.starts_with(workspace.join("target")),
        "use the isolated acceptance warehouse in this worktree's target directory"
    );
    let id = MineWorkflowId::parse(
        std::env::var("ALFARS_LOCAL_MINE_ACCEPTANCE_ID").expect("published genuine workflow ID"),
    )
    .unwrap();
    (config, id)
}

fn reopen(config: &Path) -> AlfarsLab {
    reopen_at(config, None)
}

fn reopen_at(config: &Path, warehouse_root: Option<&Path>) -> AlfarsLab {
    let clock = alfars_core::temporal::SystemClock::new();
    let audit = alfars_audit::AuditEngine::new(
        &clock,
        alfars_audit::SignerHandle::new(),
        alfars_data::StorageHandle::new(1),
    );
    let mut lab = AlfarsLab::new(
        Box::new(clock),
        alfars_persistence::PersistenceStore::new(
            alfars_data::StorageHandle::new(1),
            "local-mine-recovery-acceptance".into(),
        ),
        audit,
    );
    lab.bind_data_env(alfars_data::from_config(config).expect("genuine Data configuration"));
    let (mut warehouse, profile) =
        super::super::factor_research::load_factor_warehouse_config(config)
            .unwrap()
            .expect("configured warehouse and profile");
    if let Some(root) = warehouse_root {
        warehouse.root = root.to_path_buf();
    }
    lab.bind_factor_warehouse(warehouse, profile).unwrap();
    lab
}

fn discover_variant(lab: &mut AlfarsLab, plan: &FrozenPlan, seed: u64) -> MineWorkflowId {
    lab.mine_restore(plan).unwrap();
    let mut request = plan.request.clone();
    request.seed = seed;
    let id = lab.mine_plan(request).unwrap().workflow_id;
    let discovered = lab.mine_discover(&id, None).unwrap();
    assert_eq!(discovered.stage, MineWorkflowStage::Discovered);
    assert!(discovered.recommendation_count > 0);
    id
}

#[test]
#[ignore = "requires the published genuine Python workflow config/id; run serially"]
fn local_mine_complete_directed_roster_and_statistical_family() {
    let _acceptance = ACCEPTANCE.lock().unwrap();
    let (config, id) = acceptance();
    let mut lab = reopen(&config);
    let status = lab.mine_status(&id).unwrap();
    assert_eq!(status.stage, MineWorkflowStage::Published);
    let (journal, plan, _) = lab.mine_load(&id).unwrap();
    let admission: FrozenAdmission = journal
        .read(&key("admission", id.as_str()).unwrap())
        .unwrap()
        .expect("explicit frozen admission");
    let mut definitions = BTreeMap::<String, (usize, usize)>::new();
    for candidate in &admission.request.candidates {
        let counts = definitions.entry(candidate.expression.clone()).or_default();
        match candidate.direction {
            FactorDirection::Long => counts.0 += 1,
            FactorDirection::Reverse => counts.1 += 1,
        }
    }
    assert!(!definitions.is_empty());
    assert!(definitions.values().all(|count| *count == (1, 1)));
    assert_eq!(admission.request.candidates.len(), definitions.len() * 2);
    assert_eq!(
        admission.cohort.ordered_candidate_ids.len(),
        status.directed_candidate_count
    );
    assert_eq!(
        status.directed_candidate_count,
        admission.request.candidates.len()
    );
    let mut union = BTreeMap::new();
    for ordinal in 0..plan.folds.len() {
        let result: FoldResult = journal
            .read(&key("fold-result", &format!("{}:{ordinal}", id.as_str())).unwrap())
            .unwrap()
            .expect("every completed fold result");
        let owner = hash(&result).unwrap();
        for (canonical, score) in &result.recommendations {
            let source = result
                .candidates
                .iter()
                .find(|candidate| {
                    candidate.canonical_expression == *canonical
                        && candidate.validation.signed_score() == Some(*score)
                })
                .expect("recommendation joins its checked source and signed score");
            super::super::distributed_research::insert_directed_definition(
                &mut union,
                &source.expression,
                &owner,
                &plan.request.profile.market,
            )
            .unwrap();
        }
    }
    let union = super::super::distributed_research::expand_directed_definitions(
        union,
        plan.request.max_directed_candidates,
    )
    .unwrap();
    assert_eq!(union.len(), admission.request.candidates.len());
    assert_eq!(
        union
            .iter()
            .map(|candidate| (&candidate.expression, format!("{:?}", candidate.direction)))
            .collect::<BTreeSet<_>>(),
        admission
            .request
            .candidates
            .iter()
            .map(|candidate| (&candidate.expression, format!("{:?}", candidate.direction)))
            .collect::<BTreeSet<_>>()
    );
    let batch_id = WarehouseBatchId::parse(status.publication_id.unwrap()).unwrap();
    let batch = journal.store.committed_batch(&batch_id).unwrap();
    let runs = batch
        .rows
        .iter()
        .filter(|row| row.entity_kind == WarehouseEntityKind::ArtifactCommit)
        .filter_map(|row| serde_json::from_slice::<WarehouseArtifactManifest>(&row.payload).ok())
        .filter(|manifest| {
            manifest.artifact_kind == "w2-statistical-run"
                && manifest.semantic_version == "w2-statistical-run-1"
        })
        .collect::<Vec<_>>();
    assert_eq!(runs.len(), 1);
    let replay =
        super::super::factor_warehouse::replay_committed_w2_cohort_run(&journal.store, &runs[0].id)
            .unwrap();
    assert_eq!(replay.cohort, admission.cohort);
    assert_eq!(replay.links.len(), status.directed_candidate_count);
    assert_eq!(
        replay
            .links
            .iter()
            .map(|link| &link.candidate_id)
            .collect::<BTreeSet<_>>(),
        admission
            .cohort
            .ordered_candidate_ids
            .iter()
            .collect::<BTreeSet<_>>()
    );
    // Existing exact-value aliases share an attempt, but every directed
    // candidate must resolve to an included family hypothesis.
    let attempts = replay
        .links
        .iter()
        .map(|link| &link.attempt_id)
        .collect::<BTreeSet<_>>();
    assert_eq!(replay.multiple_testing.ledger_attempt_count, attempts.len());
    assert_eq!(replay.multiple_testing.new_attempt_count, attempts.len());
    assert_eq!(
        replay
            .multiple_testing
            .hypotheses
            .iter()
            .map(|hypothesis| &hypothesis.attempt_id)
            .collect::<BTreeSet<_>>(),
        attempts
    );
    assert_eq!(replay.attempts.len(), attempts.len());
    lab.close().unwrap();
}

#[test]
#[ignore = "mutates only the isolated genuine acceptance progress checkpoint; run serially"]
fn local_mine_published_batch_recovers_from_lost_progress_ack() {
    let _acceptance = ACCEPTANCE.lock().unwrap();
    let (config, id) = acceptance();
    let mut lab = reopen(&config);
    let published = lab.mine_status(&id).unwrap();
    assert_eq!(published.stage, MineWorkflowStage::Published);
    let (journal, _, _) = lab.mine_load(&id).unwrap();
    let head = journal.store.committed_view().unwrap().head().clone();
    let mut stale = published.clone();
    stale.stage = MineWorkflowStage::Evaluating;
    stale.publication_id = None;
    journal.status(&id, &stale).unwrap();
    assert_eq!(
        lab.mine_load(&id).unwrap().2.stage,
        MineWorkflowStage::Evaluating
    );
    lab.close().unwrap();
    drop(journal);
    let mut recovered = reopen(&config);
    assert_eq!(recovered.mine_resume(&id, None).unwrap(), published);
    assert_eq!(recovered.mine_freeze_and_evaluate(&id).unwrap(), published);
    let (journal, _, durable) = recovered.mine_load(&id).unwrap();
    assert_eq!(durable, published);
    assert_eq!(
        journal.store.committed_view().unwrap().head(),
        &head,
        "recovery must not publish another admission batch"
    );
    recovered.close().unwrap();
}

#[test]
#[ignore = "uses genuine frozen inputs in a separate acceptance warehouse; run serially"]
fn local_mine_frozen_resume_and_changed_family_predecessor() {
    let _acceptance = ACCEPTANCE.lock().unwrap();
    let (config, published_id) = acceptance();
    let mut original = reopen(&config);
    let (_, plan, _) = original.mine_load(&published_id).unwrap();
    original.close().unwrap();
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let root = config
        .parent()
        .unwrap()
        .join(format!("frozen-recovery-{}-{nonce}", std::process::id()));
    let mut lab = reopen_at(&config, Some(&root));
    let first = discover_variant(&mut lab, &plan, plan.request.seed + 1);
    inject_local_mine_fault(&first, MineWorkflowStage::Frozen);
    let error = lab.mine_freeze_and_evaluate(&first).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("injected local mining interruption")
    );
    let (journal, _, failed) = lab.mine_load(&first).unwrap();
    assert_eq!(failed.stage, MineWorkflowStage::Failed);
    let admission: FrozenAdmission = journal
        .read(&key("admission", first.as_str()).unwrap())
        .unwrap()
        .unwrap();
    assert!(
        super::super::factor_onboarding::onboarding_publication_id(
            &journal.store,
            &admission.cohort.id
        )
        .unwrap()
        .is_none()
    );
    let frozen = serde_json::to_vec(&admission).unwrap();
    lab.close().unwrap();
    drop(journal);
    let mut resumed = reopen_at(&config, Some(&root));
    assert_eq!(
        resumed.mine_resume(&first, None).unwrap().stage,
        MineWorkflowStage::Published
    );
    let (journal, _, _) = resumed.mine_load(&first).unwrap();
    let same: FrozenAdmission = journal
        .read(&key("admission", first.as_str()).unwrap())
        .unwrap()
        .unwrap();
    assert_eq!(serde_json::to_vec(&same).unwrap(), frozen);
    drop(journal);

    let waiting = discover_variant(&mut resumed, &plan, plan.request.seed + 2);
    inject_local_mine_fault(&waiting, MineWorkflowStage::Frozen);
    assert!(
        resumed
            .mine_freeze_and_evaluate(&waiting)
            .unwrap_err()
            .to_string()
            .contains("injected local mining interruption")
    );
    let competitor = discover_variant(&mut resumed, &plan, plan.request.seed + 3);
    assert_eq!(
        resumed.mine_freeze_and_evaluate(&competitor).unwrap().stage,
        MineWorkflowStage::Published
    );
    let head = resumed
        .factor_warehouse
        .as_ref()
        .unwrap()
        .committed_view()
        .unwrap()
        .head()
        .clone();
    resumed.close().unwrap();
    let mut restarted = reopen_at(&config, Some(&root));
    let error = restarted.mine_resume(&waiting, None).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("family predecessor or policy changed since freeze")
    );
    assert_eq!(
        restarted
            .factor_warehouse
            .as_ref()
            .unwrap()
            .committed_view()
            .unwrap()
            .head(),
        &head
    );
    assert!(restarted.mine_status(&waiting).unwrap().incomplete);
    restarted.close().unwrap();
}

#[test]
#[ignore = "compares altered expected identities against genuine Data; no corpus mutation"]
fn local_mine_changed_expected_holdout_and_execution_identity_rejected() {
    let _acceptance = ACCEPTANCE.lock().unwrap();
    let (config, id) = acceptance();
    let mut lab = reopen(&config);
    let (_, plan, _) = lab.mine_load(&id).unwrap();
    lab.mine_verify_data(&plan)
        .expect("genuine frozen Data identities");
    // Corrupt only the private expected owner, never the underlying lake.
    // This is an integrity regression anchor, not a physical-source-change test.
    let changed_digest = hash(&(
        plan.coverage.content_fingerprint.as_str(),
        "changed expected owner",
    ))
    .unwrap();
    let mut changed_holdout = plan.clone();
    changed_holdout.coverage.content_fingerprint = changed_digest.clone();
    assert!(
        lab.mine_verify_data(&changed_holdout)
            .unwrap_err()
            .to_string()
            .contains("Data coverage")
    );
    let mut changed_execution = plan;
    changed_execution.execution_coverage.content_fingerprint = changed_digest;
    assert!(
        lab.mine_verify_data(&changed_execution)
            .unwrap_err()
            .to_string()
            .contains("execution Data identity changed")
    );
    lab.close().unwrap();
}

#[test]
#[ignore = "interrupts genuine completed-fold and pre-engine stages in an isolated warehouse"]
fn local_mine_discovery_and_evaluation_interruptions_preserve_owners() {
    let _acceptance = ACCEPTANCE.lock().unwrap();
    let (config, published_id) = acceptance();
    let mut original = reopen(&config);
    let (_, plan, _) = original.mine_load(&published_id).unwrap();
    original.close().unwrap();
    assert!(plan.folds.len() >= 2);
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let root = config
        .parent()
        .unwrap()
        .join(format!("stage-recovery-{}-{nonce}", std::process::id()));
    let mut lab = reopen_at(&config, Some(&root));
    lab.mine_restore(&plan).unwrap();
    let mut request = plan.request.clone();
    request.seed += 4;
    let id = lab.mine_plan(request).unwrap().workflow_id;
    inject_local_mine_fault(&id, MineWorkflowStage::Discovering);
    assert!(
        lab.mine_discover(&id, None)
            .unwrap_err()
            .to_string()
            .contains("injected local mining interruption")
    );
    let (journal, _, _) = lab.mine_load(&id).unwrap();
    let first_key = key("fold-result", &format!("{}:0", id.as_str())).unwrap();
    let second_key = key("fold-result", &format!("{}:1", id.as_str())).unwrap();
    let first_bytes = journal
        .read_bytes(&first_key)
        .unwrap()
        .expect("first fold durable before interruption");
    assert!(journal.read_bytes(&second_key).unwrap().is_none());
    lab.close().unwrap();
    drop(journal);
    let mut resumed = reopen_at(&config, Some(&root));
    let discovered = resumed.mine_resume(&id, None).unwrap();
    assert_eq!(discovered.stage, MineWorkflowStage::Discovered);
    assert_eq!(discovered.completed_discovery_requests, plan.folds.len());
    let (journal, _, _) = resumed.mine_load(&id).unwrap();
    assert_eq!(
        journal.read_bytes(&first_key).unwrap().unwrap(),
        first_bytes
    );
    assert!(journal.read_bytes(&second_key).unwrap().is_some());
    assert!(
        journal
            .read_bytes(&key("admission", id.as_str()).unwrap())
            .unwrap()
            .is_none()
    );
    drop(journal);
    inject_local_mine_fault(&id, MineWorkflowStage::Evaluating);
    assert!(
        resumed
            .mine_freeze_and_evaluate(&id)
            .unwrap_err()
            .to_string()
            .contains("injected local mining interruption")
    );
    assert!(resumed.onboarding_inputs.is_none());
    assert!(
        resumed
            .data_env
            .as_ref()
            .unwrap()
            .onboarding_inputs
            .is_none()
    );
    let (journal, _, failed) = resumed.mine_load(&id).unwrap();
    assert!(failed.incomplete && failed.publication_id.is_none());
    let admission_key = key("admission", id.as_str()).unwrap();
    let frozen = journal
        .read_bytes(&admission_key)
        .unwrap()
        .expect("complete roster frozen before evaluation");
    resumed.close().unwrap();
    drop(journal);
    let mut restarted = reopen_at(&config, Some(&root));
    assert_eq!(
        restarted.mine_resume(&id, None).unwrap().stage,
        MineWorkflowStage::Published
    );
    let (journal, _, _) = restarted.mine_load(&id).unwrap();
    assert_eq!(journal.read_bytes(&admission_key).unwrap().unwrap(), frozen);
    assert_eq!(
        journal.read_bytes(&first_key).unwrap().unwrap(),
        first_bytes
    );
    restarted.close().unwrap();
}

#[test]
#[ignore = "retains and releases a genuine Data source lease; run serially"]
fn local_mine_close_releases_data_lease_and_rejects_operations() {
    let _acceptance = ACCEPTANCE.lock().unwrap();
    let (config, id) = acceptance();
    let mut lab = reopen(&config);
    let mut other = reopen(&config);
    let (_, plan, _) = lab.mine_load(&id).unwrap();
    lab.mine_restore(&plan).unwrap();
    let (as_of, visibility) =
        super::super::scheduler::research_panel_query(lab.research_ctx().expect("restored cutoff"))
            .unwrap();
    let inputs = Arc::new(
        lab.data_env
            .as_mut()
            .unwrap()
            .env
            .materialize_daily_factor_inputs(
                &plan.coverage,
                &plan.required_fields,
                plan.request.profile.window,
                as_of,
                &visibility,
                plan.request.max_task_allocation_bytes,
            )
            .expect("genuine input materialization"),
    );
    lab.data_env.as_mut().unwrap().onboarding_inputs = Some(inputs.clone());
    lab.onboarding_inputs = Some((id.as_str().into(), inputs));
    let blocked = other
        .data_env
        .as_mut()
        .unwrap()
        .env
        .materialize_daily_factor_inputs(
            &plan.coverage,
            &plan.required_fields,
            plan.request.profile.window,
            as_of,
            &visibility,
            plan.request.max_task_allocation_bytes,
        );
    assert!(matches!(blocked, Err(ref error) if error.to_string().contains("source is busy")));
    lab.close().unwrap();
    lab.close().unwrap();
    assert!(lab.is_closed());
    assert!(
        lab.onboarding_inputs.is_none() && lab.data_env.is_none() && lab.factor_warehouse.is_none()
    );
    assert!(lab.mine_status(&id).is_err());
    assert!(lab.mine_resume(&id, None).is_err());
    let released = other
        .data_env
        .as_mut()
        .unwrap()
        .env
        .materialize_daily_factor_inputs(
            &plan.coverage,
            &plan.required_fields,
            plan.request.profile.window,
            as_of,
            &visibility,
            plan.request.max_task_allocation_bytes,
        )
        .expect("close releases both owners of the source lease");
    drop(released);
    other.close().unwrap();
}

#[test]
#[ignore = "requires the genuine June CSI300 workflow config/id; run serially"]
fn local_mine_retained_data_panel_grant_covers_short_wide_axes() {
    let _acceptance = ACCEPTANCE.lock().unwrap();
    let (config, id) = acceptance();
    let mut lab = reopen(&config);
    let (_, frozen, _) = lab.mine_load(&id).unwrap();
    lab.mine_restore(&frozen).unwrap();
    let (as_of, visibility) =
        super::super::scheduler::research_panel_query(lab.research_ctx().unwrap()).unwrap();
    let env = &mut lab.data_env.as_mut().unwrap().env;
    let inputs = env
        .materialize_daily_factor_inputs(
            &frozen.coverage,
            &frozen.required_fields,
            frozen.request.profile.window,
            as_of,
            &visibility,
            frozen.request.max_task_allocation_bytes,
        )
        .unwrap();
    let dates = inputs.dates().len();
    let instruments = inputs.instruments().len();
    let cap = frozen.request.max_task_allocation_bytes;
    let pool_plan = super::super::scheduler::factor_allocation_plan_with_retained_inputs(
        dates,
        instruments,
        0,
        cap,
    )
    .unwrap();
    let plan = super::super::scheduler::factor_allocation_plan_with_retained_inputs(
        dates,
        instruments,
        inputs.retained_allocation_bytes,
        cap,
    )
    .unwrap();
    let basis = alfars_data::PanelPriceBasis::BackwardAdjusted {
        anchor: alfars_data::AdjustmentAnchor::FirstValid,
    };
    let required = alfars_data::factor_inputs::daily_factor_panel_allocation(
        dates,
        instruments,
        2,
        1,
        basis,
        cap,
    )
    .unwrap();
    let close_grant = |plan: &crate::records::FactorBacktestResourcePlan| {
        plan.allocations
            .iter()
            .find(|allocation| {
                allocation.stage == crate::records::FactorAllocationStage::ClosePanel
            })
            .unwrap()
            .allocation_budget_bytes
    };
    assert!(required > close_grant(&pool_plan));
    assert_eq!(
        close_grant(&pool_plan),
        (dates * instruments * 64 + dates * 1024) as u64
    );
    assert_eq!(close_grant(&plan), required);
    let panel = inputs
        .panel_bound(
            &env.registry,
            &[alfars_data::FieldName::new("close")],
            basis,
            true,
            required,
        )
        .unwrap();
    assert_eq!(panel.dates(), inputs.dates());
    assert_eq!(panel.instruments(), inputs.instruments());
    assert!(matches!(
        inputs.panel_bound(
            &env.registry,
            &[alfars_data::FieldName::new("close")],
            basis,
            true,
            required - 1,
        ),
        Err(alfars_data::DataError::ResourceLimit { .. })
    ));
    let exact = plan.planned_peak_bytes;
    let exact_plan = super::super::scheduler::factor_allocation_plan_with_retained_inputs(
        dates,
        instruments,
        inputs.retained_allocation_bytes,
        exact,
    )
    .unwrap();
    assert_eq!(exact_plan.planned_peak_bytes, exact);
    assert_eq!(exact_plan.allocations, plan.allocations);
    assert!(matches!(
        super::super::scheduler::factor_allocation_plan_with_retained_inputs(
            dates,
            instruments,
            inputs.retained_allocation_bytes,
            exact - 1,
        ),
        Err(LabError::ResourceLimit { .. })
    ));
    println!(
        "RETAINED_DATA_PANEL dates={dates} instruments={instruments} pool_close_grant={} data_close_grant={required} task_peak={exact}",
        close_grant(&pool_plan)
    );
    drop(panel);
    drop(inputs);
    lab.close().unwrap();
}
