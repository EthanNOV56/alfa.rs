use super::lab_methods::{LegacyLabTaskGraphExt, Report, checkpoint_key, load_graph};
use super::scheduler::{
    ErrorClass, RetryPolicy, StoredGraph, StoredNode, TaskGraph, TaskId, TaskKind, TaskSpec,
    TaskState,
};
use crate::error::LabError;
use crate::session::AlfarsLab;
use crate::session::runtime::{ReleasePlan, RollbackPlan};
use crate::session::state::{EPOCH_KEY, LabPersistence};
use alfars_audit::{AuditEngine, AuditEventKind, AuditPayload, AuditQuery, SignerHandle};
use alfars_core::ids::{InstrumentId, StorageHandle};
use alfars_core::time::{Clock, DateRange, Duration, FrozenClock, ResearchCutoff, Timestamp};
use alfars_persistence::{Checkpoint, CheckpointStore, PersistenceStore};

fn clock() -> Box<dyn Clock> {
    Box::new(FrozenClock::new(Timestamp::from_micros(1_000_000)))
}

fn store() -> PersistenceStore {
    PersistenceStore::new(StorageHandle(1), "lab-test".into())
}

fn new_lab() -> AlfarsLab {
    let clock = clock();
    let audit = AuditEngine::new(clock.as_ref(), SignerHandle::new(), StorageHandle(1));
    AlfarsLab::new(clock, store(), audit)
}

fn report_spec(id: &str, start: &str, end: &str) -> TaskSpec {
    TaskSpec {
        id: TaskId::new(id),
        kind: TaskKind::ReportRun,
        inputs: vec![start.into(), end.into()],
        outputs: vec!["audit-report".into()],
        retry: RetryPolicy {
            error_class: ErrorClass::NonRetryable,
            max_attempts: 0,
            backoff: Duration::from_micros(0),
        },
        depends_on: vec![],
    }
}

fn graph() -> TaskGraph {
    TaskGraph {
        tasks: vec![report_spec("r1", "2024-01-01", "2024-01-31")],
        edges: vec![],
        version: "v1".into(),
        concurrency_rules: vec![],
    }
}

fn configured(mut lab: AlfarsLab) -> AlfarsLab {
    // cr-061: the cutoff day must cover the data_range start (mutual
    // validation) — 2024-01-01 equals the range start day, and the PP
    // acceptance windows used downstream (2024-01-02..) stay strictly
    // out-of-sample.
    lab.set_cutoff(alfars_core::time::Timestamp::from_civil_utc(2024, 1, 1, 0, 0, 0, 0).unwrap())
        .unwrap();
    lab.set_data_range(
        DateRange::new(
            alfars_core::time::Date::from_civil(2024, 1, 1).unwrap(),
            alfars_core::time::Date::from_civil(2024, 12, 31).unwrap(),
        )
        .unwrap(),
    )
    .unwrap();
    lab
}

#[test]
fn lab_results_returns_reports_by_exact_task_id() {
    fn reservation(seed: char, local_id: u64) -> alfars_expr::legacy::registry::FactorReservation {
        let value = seed.to_string().repeat(64);
        alfars_expr::legacy::registry::FactorReservation {
            candidate_id: alfars_contracts::domain_ids::expr::FactorCandidateId::parse(&value)
                .unwrap(),
            definition_id: alfars_contracts::domain_ids::expr::FactorDefinitionId::parse(&value)
                .unwrap(),
            release_id: alfars_contracts::domain_ids::expr::FactorReleaseId::parse(&value).unwrap(),
            local_factor_id: alfars_contracts::domain_ids::expr::FactorId::new(local_id),
            existing_definition_alias: false,
        }
    }
    let lab = configured(new_lab());
    let graph_id = TaskId::new("exact-task-results");
    let nodes = [('a', 1_u64), ('b', 2_u64)]
        .into_iter()
        .map(|(seed, local_id)| StoredNode {
            spec: TaskSpec {
                id: TaskId::new(format!("factor-{seed}")),
                kind: TaskKind::FactorReserve,
                inputs: Vec::new(),
                outputs: vec!["reservation".to_string()],
                retry: RetryPolicy {
                    error_class: ErrorClass::NonRetryable,
                    max_attempts: 0,
                    backoff: Duration::from_micros(0),
                },
                depends_on: Vec::new(),
            },
            state: TaskState::Succeeded,
            started_at: 1,
            finished_at: Some(2),
            attempts: 1,
            artifacts: vec![format!(
                "reservation:{}",
                serde_json::to_string(&reservation(seed, local_id)).unwrap()
            )],
            audit_ids: Vec::new(),
            error: None,
        })
        .collect();
    let stored = StoredGraph {
        storage_schema: "lab-task-graph-v1".to_string(),
        version: "exact-task-results-v1".to_string(),
        nodes,
        edges: Vec::new(),
        submitted_at: 1,
    };
    lab.checkpoint_store()
        .save(
            &checkpoint_key(&graph_id),
            &serde_json::to_vec(&stored).unwrap(),
        )
        .unwrap();

    let reports = lab.results(&graph_id).unwrap();
    assert_eq!(
        reports
            .iter()
            .map(|(task_id, _)| task_id.as_str())
            .collect::<Vec<_>>(),
        ["factor-a", "factor-b"]
    );
    assert!(
        reports
            .iter()
            .all(|(_, report)| matches!(report, Report::Reservation(_)))
    );
    assert!(matches!(lab.result(&graph_id), Ok(Report::Reservation(_))));
}

#[test]
fn lab_only_orchestrator() {
    // I-01: domain crates live in separate workspace members enforced by
    // `tools/check_policy.py`; verify no sibling domain directories exist inside
    // `crates/alfars-lab/src/` (note `src/data/` is `alfars-lab`'s own core
    // data-binding module per ADR-020).
    let banned = [
        "expr",
        "strat",
        "opt",
        "portfolio",
        "executor",
        "mine",
        "diag",
        "risk",
        "audit",
        "persistence",
        "temporal",
    ];
    for module in banned {
        let dir = std::path::Path::new("src").join(module);
        if !dir.exists() {
            continue;
        }
        for entry in walk(&dir) {
            let content = std::fs::read_to_string(&entry).unwrap_or_default();
            assert!(
                !content.contains("crate"),
                "{} references crate (I-01 violation)",
                entry.display()
            );
        }
    }
}

fn walk(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
    let mut out = Vec::new();
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                out.extend(walk(&p));
            } else if p.extension().map(|e| e == "rs").unwrap_or(false) {
                out.push(p);
            }
        }
    }
    out
}

#[test]
fn lab_gate_unbypassable() {
    // Default factory: no cutoff/range -> submit gate blocks, nothing runs.
    let mut lab = new_lab();
    let id = lab.submit(&graph());
    assert!(matches!(id, Err(LabError::GateBlocked { .. })));
    // No graph persisted, no run side effects.
    assert!(matches!(
        CheckpointStore::new(&store()).load(&checkpoint_key(&TaskId::new("graph-1"))),
        Err(_)
    ));
    assert!(lab.telemetry(Timestamp::from_micros(u64::MAX)).is_empty());

    // After configuration the same graph submits and succeeds.
    let mut lab = configured(new_lab());
    let id = lab.submit(&graph()).unwrap();
    let report = lab.rerun(&id).unwrap();
    assert_eq!(report.state, TaskState::Succeeded);
    assert_eq!(report.artifacts, vec!["audit-report:2024-01-01:2024-01-31"]);
}

#[test]
fn lab_task_idempotent_rerun() {
    let mut lab = configured(new_lab());
    let id = lab.submit(&graph()).unwrap();
    let report = lab.rerun(&id).unwrap();
    assert_eq!(report.state, TaskState::Succeeded);
    let stored = load_graph(&mut lab, &id).unwrap();
    let node = &stored.nodes[0];
    assert_eq!(node.state, TaskState::Succeeded);
    assert_eq!(node.attempts, 1);
    let finished_first = node.finished_at;
    let telemetry_before = lab.telemetry(Timestamp::from_micros(u64::MAX)).len();

    let report = lab.rerun(&id).unwrap();
    assert_eq!(report.state, TaskState::Succeeded);
    assert_eq!(report.artifacts, vec!["audit-report:2024-01-01:2024-01-31"]);
    let stored = load_graph(&mut lab, &id).unwrap();
    assert_eq!(
        stored.nodes[0].attempts, 1,
        "succeeded node must not re-run"
    );
    assert_eq!(stored.nodes[0].finished_at, finished_first);
    let telemetry_after = lab.telemetry(Timestamp::from_micros(u64::MAX)).len();
    assert_eq!(
        telemetry_after,
        telemetry_before + 1,
        "only the rerun event is new"
    );
}

#[test]
fn lab_mine_run_rejects_invalid_request_before_execution() {
    let mut lab = configured(new_lab());
    let graph = TaskGraph {
        tasks: vec![TaskSpec {
            id: TaskId::new("mine-1"),
            kind: TaskKind::MineRun,
            inputs: vec!["mine-config".into()],
            outputs: vec!["mine-output".into()],
            retry: RetryPolicy {
                error_class: ErrorClass::NonRetryable,
                max_attempts: 0,
                backoff: Duration::from_micros(0),
            },
            depends_on: vec![],
        }],
        edges: vec![],
        version: "v1".into(),
        concurrency_rules: vec![],
    };
    let error = lab
        .submit(&graph)
        .expect_err("invalid Mine owner must fail closed");
    assert!(
        matches!(error, LabError::Internal(message) if message.contains("MineRun request invalid"))
    );
}

fn diag_spec(id: &str, fid: &str, factor: &[f64], ret: &[f64]) -> TaskSpec {
    TaskSpec {
        id: TaskId::new(id),
        kind: TaskKind::DiagRun,
        inputs: vec![
            fid.into(),
            serde_json::to_string(factor).unwrap(),
            serde_json::to_string(ret).unwrap(),
        ],
        outputs: vec!["factor-test-report".into()],
        retry: RetryPolicy {
            error_class: ErrorClass::NonRetryable,
            max_attempts: 0,
            backoff: Duration::from_micros(0),
        },
        depends_on: vec![],
    }
}

#[test]
fn lab_diag_run_retired_flat_envelope_rejected() {
    // cr-068 (spec diag-surface §4, I-19): the flat-array DiagRun
    // envelope ([fid, factor values, return values]) is retired — it
    // produced a prefix-expansion pseudo IC. Submission now fails with
    // an explicit error naming the dependency-chain form; the retired
    // form is never silently accepted.
    let mut lab = configured(new_lab());
    let g = TaskGraph {
        tasks: vec![diag_spec("d1", "1", &[1.0, 2.0, 3.0], &[0.1, 0.2, 0.3])],
        edges: vec![],
        version: "v1".into(),
        concurrency_rules: vec![],
    };
    let id = lab.submit(&g).unwrap();
    let stored = load_graph(&mut lab, &id).unwrap();
    assert_eq!(
        stored.nodes[0].state,
        TaskState::Failed,
        "the retired flat-array envelope must fail, never run"
    );
    let err = stored.nodes[0].error.clone().unwrap_or_default();
    assert!(err.contains("retired (cr-068"), "err: {err}");
    assert!(
        err.contains("strict FactorBacktestRun dependencies"),
        "err names the new form: {err}"
    );
}

#[test]
fn lab_rituals_all_audited() {
    let mut lab = configured(new_lab());
    let range = DateRange::new(
        alfars_core::time::Date::from_civil(2024, 1, 1).unwrap(),
        alfars_core::time::Date::from_civil(2024, 12, 31).unwrap(),
    )
    .unwrap();
    let plan = ReleasePlan {
        release_id: "rel-1".into(),
        version: "v0.1.0".into(),
        config_version: "cfg-7".into(),
        target: "research".into(),
        shadow: false,
        takeover_steps: vec![],
        window: range,
        rollback: RollbackPlan {
            trigger: "manual".into(),
            steps: vec!["revert".into()],
            compatibility: "backward".into(),
        },
        approval: None,
    };
    let record = lab.deploy(&plan).unwrap();
    assert_eq!(record.version, "v0.1.0");
    let query = AuditQuery {
        period: None,
        kinds: vec![AuditEventKind::ParamChange],
        actor: Some("lab".into()),
        subject: None,
        archive_id: None,
        limit: None,
    };
    let result = lab.audit_engine().query(&query);
    assert!(
        result.events.iter().any(
            |e| matches!(&e.payload, AuditPayload::Other(s) if s.contains("release:rel-1:research"))
        ),
        "deploy ritual must land in audit"
    );
    let rb = lab.rollback("rel-1").unwrap();
    assert_eq!(rb.version, "rollback");
    let result = lab.audit_engine().query(&query);
    assert!(
        result.events.iter().any(
            |e| matches!(&e.payload, AuditPayload::Other(s) if s.contains("rollback:rel-1:v0.1.0"))
        ),
        "rollback ritual must land in audit"
    );
}

fn param_change_audit(lab: &AlfarsLab) -> Vec<String> {
    let query = AuditQuery {
        period: None,
        kinds: vec![AuditEventKind::ParamChange],
        actor: Some("lab".into()),
        subject: None,
        archive_id: None,
        limit: None,
    };
    lab.audit_engine()
        .query(&query)
        .events
        .iter()
        .filter_map(|e| match &e.payload {
            AuditPayload::Other(s) => Some(s.clone()),
            _ => None,
        })
        .collect()
}

/// Simulate a process restart: a fresh lab over the same PersistenceStore.
fn restarted(lab: AlfarsLab) -> AlfarsLab {
    let LabPersistence::Memory(persistence) = lab.test_into_persistence() else {
        panic!("legacy restart fixture requires an in-memory Lab");
    };
    let clock = clock();
    let audit = AuditEngine::new(clock.as_ref(), SignerHandle::new(), StorageHandle(1));
    AlfarsLab::new(clock, persistence, audit)
}

fn test_range() -> DateRange {
    DateRange::new(
        alfars_core::time::Date::from_civil(2024, 1, 1).unwrap(),
        alfars_core::time::Date::from_civil(2024, 12, 31).unwrap(),
    )
    .unwrap()
}

#[test]
fn lab_set_cutoff_epoch_generation_and_audit() {
    // cr-055: the first set_cutoff adjudicates generation=0; re-setting
    // is not forbidden but bumps generation and appends an audit event
    // (append-only).
    let mut lab = new_lab();
    let ctx = lab.set_cutoff(Timestamp::from_micros(1)).unwrap();
    assert_eq!(ctx.generation(), 0);
    assert_eq!(ctx.cutoff(), ResearchCutoff::at(Timestamp::from_micros(1)));
    let ctx = lab.set_cutoff(Timestamp::from_micros(2)).unwrap();
    assert_eq!(ctx.generation(), 1);
    let labels = param_change_audit(&lab);
    for label in ["set_cutoff:1:gen0", "set_cutoff:2:gen1"] {
        assert!(
            labels.iter().any(|s| s.contains(label)),
            "audit must record {label} (got {labels:?})"
        );
    }
}

#[test]
fn lab_epoch_persists_across_restart() {
    // cr-055: (cutoff, generation) + data_range persist under `lab.epoch`
    // and reload at construction — epoch continuity across restarts: the
    // submit gate passes without re-setting, and a re-set continues the
    // generation chain instead of laundering it back to 0.
    // cr-061: cutoff values cover the 2024 data_range start (mutual
    // validation); the persistence semantics under test are unchanged.
    let first = Timestamp::from_civil_utc(2025, 1, 1, 0, 0, 0, 0).unwrap();
    let second = Timestamp::from_civil_utc(2025, 6, 30, 0, 0, 0, 0).unwrap();
    let mut lab = new_lab();
    let ctx = lab.set_cutoff(first).unwrap();
    assert_eq!(ctx.generation(), 0);
    lab.set_data_range(test_range()).unwrap();
    let mut lab = restarted(lab);
    assert_eq!(*lab.test_cutoff_mut(), Some(first));
    assert_eq!(*lab.test_generation_mut(), 0);
    assert_eq!(lab.test_data_range(), Some(test_range()));
    // Epoch continuity: the submit gate passes with no re-configuration.
    lab.submit(&graph()).unwrap();
    // A re-set after restart continues the stain chain (generation+1).
    let ctx = lab.set_cutoff(second).unwrap();
    assert_eq!(ctx.generation(), 1);
    let mut lab = restarted(lab);
    assert_eq!(*lab.test_cutoff_mut(), Some(second));
    assert_eq!(*lab.test_generation_mut(), 1);
}

#[test]
fn lab_epoch_corrupt_fails_closed() {
    // cr-055: corrupt/unreadable epoch metadata must not silently reset
    // to a fresh epoch — construction holds the error (no panic) and the
    // first consumption points surface an explicit Err.
    let store = store();
    CheckpointStore::new(&store)
        .save(&Checkpoint::new(EPOCH_KEY), b"not-an-epoch")
        .unwrap();
    let clock = clock();
    let audit = AuditEngine::new(clock.as_ref(), SignerHandle::new(), StorageHandle(1));
    let mut lab = AlfarsLab::new(clock, store, audit);
    let err = lab.set_cutoff(Timestamp::from_micros(1)).unwrap_err();
    assert!(
        matches!(err, LabError::Internal(ref m) if m.contains("corrupt")),
        "set_cutoff err: {err:?}"
    );
    let err = lab.set_data_range(test_range()).unwrap_err();
    assert!(
        matches!(err, LabError::Internal(ref m) if m.contains("corrupt")),
        "set_data_range err: {err:?}"
    );
    let err = lab.submit(&graph()).unwrap_err();
    assert!(
        matches!(err, LabError::GateBlocked { ref reason } if reason.contains("corrupt")),
        "submit err: {err:?}"
    );
}

#[test]
fn lab_set_cutoff_same_cutoff_idempotent() {
    // cr-061: re-setting the SAME cutoff is idempotent — no generation
    // bump, no epoch rewrite (a notebook cell re-run must not stain the
    // epoch); the idempotent re-entry still leaves an audit trace. A
    // DIFFERENT value bumps as before (cr-055).
    let mut lab = new_lab();
    let first = Timestamp::from_civil_utc(2024, 1, 1, 0, 0, 0, 0).unwrap();
    lab.set_cutoff(first).unwrap();
    assert_eq!(lab.epoch_snapshot().unwrap().1, 0);
    lab.set_cutoff(first).unwrap();
    lab.set_cutoff(first).unwrap();
    assert_eq!(
        lab.epoch_snapshot().unwrap().1,
        0,
        "same-value re-set must not bump the generation"
    );
    let labels = param_change_audit(&lab);
    assert_eq!(
        labels
            .iter()
            .filter(|s| s.contains("set_cutoff_same:"))
            .count(),
        2,
        "idempotent re-entries are audited (got {labels:?})"
    );
    let second = Timestamp::from_civil_utc(2024, 2, 1, 0, 0, 0, 0).unwrap();
    lab.set_cutoff(second).unwrap();
    assert_eq!(lab.epoch_snapshot().unwrap().1, 1);
}

#[test]
fn lab_epoch_mutual_validation_rejects_disjoint_window() {
    // cr-061: the data window must not START after the epoch boundary
    // day — a disjoint window would silently starve every research
    // verb (empty ctx-filtered results, no error). Both directions
    // reject explicitly; the END stays free (PP/P tail legitimacy).
    let mut lab = new_lab();
    let cutoff = Timestamp::from_civil_utc(2024, 1, 1, 0, 0, 0, 0).unwrap();
    lab.set_cutoff(cutoff).unwrap();
    let after = DateRange::new(
        alfars_core::time::Date::from_civil(2024, 6, 1).unwrap(),
        alfars_core::time::Date::from_civil(2024, 12, 31).unwrap(),
    )
    .unwrap();
    let err = lab.set_data_range(after).unwrap_err();
    assert!(
        matches!(err, LabError::Internal(ref m) if m.contains("mutual validation")),
        "set_data_range err: {err:?}"
    );
    // set_cutoff direction: a re-set whose boundary day precedes the
    // persisted range start is rejected (range must be reset first).
    lab.set_data_range(test_range()).unwrap();
    let early = Timestamp::from_civil_utc(2023, 1, 1, 0, 0, 0, 0).unwrap();
    let err = lab.set_cutoff(early).unwrap_err();
    assert!(
        matches!(err, LabError::Internal(ref m) if m.contains("mutual validation")),
        "set_cutoff err: {err:?}"
    );
    // The PP/P shape stays legal: cutoff at the range START day with
    // the window extending beyond (paper-lane reserve).
    let mut pp_lab = new_lab();
    pp_lab
        .set_cutoff(Timestamp::from_civil_utc(2024, 1, 1, 0, 0, 0, 0).unwrap())
        .unwrap();
    pp_lab.set_data_range(test_range()).unwrap();
}

#[test]
fn lab_submit_gate_datasync_only_range_exempt() {
    // cr-061: a DataSync-only submission passes the submit gate with
    // cutoff but NO data_range (ingest windows belong to the dataset);
    // every other station still requires both.
    let mut lab = new_lab();
    lab.set_cutoff(Timestamp::from_civil_utc(2024, 1, 1, 0, 0, 0, 0).unwrap())
        .unwrap();
    let retry = RetryPolicy {
        error_class: ErrorClass::NonRetryable,
        max_attempts: 0,
        backoff: Duration::from_micros(0),
    };
    let sync_graph = TaskGraph {
        tasks: vec![TaskSpec {
            id: TaskId::new("ds1"),
            kind: TaskKind::DataSync,
            inputs: vec![
                "stock_1d_pq".into(),
                "2024-01-01".into(),
                "2024-01-31".into(),
                "incremental".into(),
            ],
            outputs: vec!["sync-output".into()],
            retry: retry.clone(),
            depends_on: vec![],
        }],
        edges: vec![],
        version: "v1".into(),
        concurrency_rules: vec![],
    };
    let id = lab.submit(&sync_graph).unwrap();
    let labels = param_change_audit(&lab);
    assert!(
        labels.iter().any(|s| s.contains("gate:SubmitGate:pass")),
        "DataSync-only gate pass must be audited (got {labels:?})"
    );
    // The cutoff check is NOT exempt: DataSync-only without a cutoff
    // still blocks (the epoch must exist before any station runs —
    // review-1 m-3 arm).
    let mut bare = new_lab();
    let err = bare.submit(&sync_graph).unwrap_err();
    assert!(
        matches!(err, LabError::GateBlocked { ref reason } if reason.contains("cutoff")),
        "no-cutoff DataSync err: {err:?}"
    );
    // Control arm: a non-DataSync task without data_range still blocks.
    let err = lab.submit(&graph()).unwrap_err();
    assert!(
        matches!(err, LabError::GateBlocked { ref reason } if reason.contains("data_range")),
        "control err: {err:?}"
    );
    drop(id);
}

#[test]
#[ignore = "requires local Tushare lake"]
fn lab_universe_define_and_members_real_lake() {
    // cr-061 README §1 · E0 A3 (real Tushare lake): define → persisted
    // definition (axis fingerprint + ingredients); members is the pure
    // organ projection; beyond-cutoff days raise Lookahead; vocabulary
    // and liquidity are fail-closed; re-define is idempotent for an
    // identical definition and rejects a different one.
    let mut lab = new_lab();
    lab.set_cutoff(Timestamp::from_civil_utc(2018, 6, 2, 0, 0, 0, 0).unwrap())
        .unwrap();
    let def = lab
        .universe_define("hs300_ex_st", "hs300", vec!["st".into()], None)
        .unwrap();
    assert_eq!(def.base, "000300.SH");
    assert!(def.axis_fingerprint.starts_with("n="));
    assert!(def.ingredients.contains_key("index_weight/000300.SH"));
    // Idempotent re-define (identical definition).
    lab.universe_define("hs300_ex_st", "hs300", vec!["st".into()], None)
        .unwrap();
    // Different definition under the same name = explicit Err.
    let err = lab
        .universe_define("hs300_ex_st", "hs300", vec!["suspended".into()], None)
        .unwrap_err();
    assert!(
        matches!(err, LabError::Universe { ref detail } if detail.contains("named anchors")),
        "redefine err: {err:?}"
    );
    // Members: deterministic projection; excludes bite on the probed
    // real date (2018-06-01: ST∩hs300 = {600074.SH, 600871.SH}).
    let day = alfars_core::time::Date::from_civil(2018, 6, 1).unwrap();
    let with_st = lab.universe_members("hs300_ex_st", day).unwrap();
    let no_st = {
        let mut l2 = new_lab();
        l2.set_cutoff(Timestamp::from_civil_utc(2018, 6, 2, 0, 0, 0, 0).unwrap())
            .unwrap();
        l2.universe_define("base300", "hs300", vec![], None)
            .unwrap();
        l2.universe_members("base300", day).unwrap()
    };
    assert_eq!(with_st.len(), no_st.len() - 2);
    assert!(!with_st.contains(&"600074.SH".to_string()));
    // Beyond-cutoff day = Lookahead, never clamped.
    let future = alfars_core::time::Date::from_civil(2025, 1, 6).unwrap();
    let err = lab.universe_members("hs300_ex_st", future).unwrap_err();
    assert!(
        matches!(err, LabError::Lookahead { ref detail } if detail.contains("beyond the research cutoff")),
        "lookahead err: {err:?}"
    );
    // Cutoff first: membership queries before set_cutoff are Lookahead
    // (the definition itself needs no cutoff — only queries do).
    let mut bare = new_lab();
    bare.universe_define("base300", "hs300", vec![], None)
        .unwrap();
    let err = bare.universe_members("base300", day).unwrap_err();
    assert!(matches!(err, LabError::Lookahead { .. }));
    // Unknown universe name = Universe Err listing known names.
    let err = lab.universe_members("nope", day).unwrap_err();
    assert!(
        matches!(err, LabError::Universe { ref detail } if detail.contains("hs300_ex_st")),
        "unknown err: {err:?}"
    );
}

#[test]
fn lab_universe_define_fail_closed_vocabulary_and_liquidity() {
    // cr-061: closed vocabulary + the deferred liquidity layer is an
    // EXPLICIT Err (never accepted-and-ignored).
    let mut lab = new_lab();
    lab.set_cutoff(Timestamp::from_civil_utc(2024, 1, 1, 0, 0, 0, 0).unwrap())
        .unwrap();
    let err = lab
        .universe_define("u", "hs300", vec!["delisted".into()], None)
        .unwrap_err();
    assert!(
        matches!(err, LabError::Universe { ref detail } if detail.contains("closed vocabulary")),
        "vocab err: {err:?}"
    );
    let err = lab
        .universe_define("u", "hs300", vec![], Some("amount_20d > 50m".into()))
        .unwrap_err();
    assert!(
        matches!(err, LabError::Universe { ref detail } if detail.contains("liquidity")),
        "liquidity err: {err:?}"
    );
    let err = lab.universe_define("", "hs300", vec![], None).unwrap_err();
    assert!(matches!(err, LabError::Universe { .. }));
}

#[test]
fn lab_enter_prod_replay_mode_ungated() {
    // cr-055: replay mode needs no live-broker config; T3 landed the
    // P/PP mutual-exclusion check — with no PP acceptance record the
    // entry fails closed (deployment results must not be unsourced).
    let mut lab = new_lab();
    let err = lab.enter_prod(test_range()).unwrap_err();
    assert!(
        matches!(err, LabError::Internal(ref m) if m.contains("no pseudo-prod acceptance")),
        "err: {err:?}"
    );
    let labels = param_change_audit(&lab);
    assert!(
        labels.iter().any(|s| s.contains("enter_prod:rejected")),
        "rejection must be audited (got {labels:?})"
    );
}

fn civil_range(y1: i32, m1: u8, d1: u8, y2: i32, m2: u8, d2: u8) -> DateRange {
    DateRange::new(
        alfars_core::time::Date::from_civil(y1, m1, d1).unwrap(),
        alfars_core::time::Date::from_civil(y2, m2, d2).unwrap(),
    )
    .unwrap()
}

#[test]
fn lab_pp_acceptance_out_of_sample_rule() {
    // cr-055 promotion chain: the evaluation window must be strictly
    // out-of-sample (> cutoff); on pass the artifact binding
    // (cutoff, generation, data_version, git hash) + window end are
    // persisted as the PP acceptance metadata.
    let mut lab = new_lab();
    let cutoff = alfars_core::time::Timestamp::from_civil_utc(2024, 6, 30, 0, 0, 0, 0).unwrap();
    lab.set_cutoff(cutoff).unwrap();
    // start == cutoff instant → rejected (not strictly greater).
    let err = lab
        .accept_pseudo_prod(civil_range(2024, 6, 30, 2024, 7, 31), "dv-1")
        .unwrap_err();
    assert!(
        matches!(err, LabError::Internal(ref m) if m.contains("out-of-sample")),
        "err: {err:?}"
    );
    // start before the cutoff → rejected.
    assert!(
        lab.accept_pseudo_prod(civil_range(2024, 6, 1, 2024, 7, 31), "dv-1")
            .is_err()
    );
    // strictly after → accepted; metadata persisted with the binding.
    lab.accept_pseudo_prod(civil_range(2024, 7, 1, 2024, 7, 31), "dv-1")
        .unwrap();
    let pp = lab
        .load_pp_acceptance()
        .unwrap()
        .expect("acceptance record");
    assert_eq!(pp.cutoff_micros, cutoff.micros());
    assert_eq!(pp.generation, 0);
    assert_eq!(pp.data_version, "dv-1");
    assert!(!pp.git_hash.is_empty(), "git hash embedded or 'unknown'");
    assert_eq!(
        pp.eval_end_days,
        alfars_core::time::Date::from_civil(2024, 7, 31)
            .unwrap()
            .days()
    );
    let labels = param_change_audit(&lab);
    assert!(labels.iter().any(|s| s.contains("pp_accept:ok")));
    assert!(
        labels
            .iter()
            .any(|s| s.contains("pp_accept:rejected:in-sample"))
    );
}

#[test]
fn lab_enter_prod_pp_mutual_exclusion() {
    // cr-055: P replay window must start strictly after the PP
    // evaluation window end (day precision) — overlap or exact
    // adjacency = explicit Err; strictly after = pass.
    let mut lab = configured(new_lab()); // epoch cutoff at micros=1
    lab.accept_pseudo_prod(civil_range(2024, 1, 15, 2024, 1, 31), "dv-1")
        .unwrap();
    // overlap (start inside the evaluation window) → Err
    let err = lab
        .enter_prod(civil_range(2024, 1, 20, 2024, 2, 29))
        .unwrap_err();
    assert!(
        matches!(err, LabError::Internal(ref m) if m.contains("overlaps")),
        "err: {err:?}"
    );
    // exact adjacency (start day == eval end day) → Err
    let err = lab
        .enter_prod(civil_range(2024, 1, 31, 2024, 2, 29))
        .unwrap_err();
    assert!(
        matches!(err, LabError::Internal(ref m) if m.contains("overlaps")),
        "err: {err:?}"
    );
    // strictly after → pass; window stored, entry audited.
    let window = civil_range(2024, 2, 1, 2024, 2, 29);
    lab.enter_prod(window).unwrap();
    assert_eq!(lab.test_prod_window(), Some(window));
    let labels = param_change_audit(&lab);
    assert!(labels.iter().any(|s| s.contains("enter_prod:rejected")));
    assert!(
        labels
            .iter()
            .any(|s| s.starts_with("enter_prod:") && !s.contains("rejected")),
        "lane entry must be audited (got {labels:?})"
    );
}

#[test]
fn lab_enter_prod_stained_acceptance_rejected() {
    // cr-055 product staining on the promotion chain: re-adjudicating
    // the epoch (set_cutoff → generation+1) stains the PP acceptance —
    // enter_prod refuses the cross-generation acceptance.
    let mut lab = configured(new_lab());
    lab.accept_pseudo_prod(civil_range(2024, 1, 15, 2024, 1, 31), "dv-1")
        .unwrap();
    // cr-061: the stain re-set must be a DIFFERENT cutoff that still
    // covers the persisted data_range start (mutual validation).
    lab.set_cutoff(Timestamp::from_civil_utc(2024, 2, 1, 0, 0, 0, 0).unwrap())
        .unwrap(); // generation 1
    let err = lab
        .enter_prod(civil_range(2024, 2, 1, 2024, 2, 29))
        .unwrap_err();
    assert!(
        matches!(err, LabError::Internal(ref m) if m.contains("stained")),
        "err: {err:?}"
    );
}

#[test]
fn lab_enter_pseudo_prod_water_start() {
    // cr-055 T1: the lane entry is the single PseudoProdCtx construction
    // point; water starts at the replay window start.
    let lab = new_lab();
    let ctx = lab.enter_pseudo_prod(Timestamp::from_micros(1_000_000));
    assert_eq!(ctx.water(), Timestamp::from_micros(1_000_000));
}

#[test]
fn lab_prod_replay_mode_end_to_end_smoke() {
    // cr-055 acceptance review N-2: replay-mode smoke — the full
    // promotion chain (real epoch adjudication → PP acceptance strictly
    // out-of-sample → P entry strictly after the PP window) and then a
    // ProdCtx replay over an in-memory feed sees every event in the P
    // window (no research boundary), the whole chain without an Err.
    // The paper-broker matching parts are covered by executor tests and
    // are not repeated here.
    let mut lab = configured(new_lab()); // epoch cutoff 2024-01-01, data_range 2024
    lab.accept_pseudo_prod(civil_range(2024, 1, 15, 2024, 1, 31), "dv-1")
        .unwrap();
    let prod_window = civil_range(2024, 2, 1, 2024, 2, 29);
    let prod_ctx = lab.enter_prod(prod_window).unwrap();
    // In-memory feed: two Trade events inside the P replay window.
    let registry = alfars_data::DatasetRegistry::new();
    let gateway = alfars_data::Gateway::new();
    let feed = alfars_data::Feed::new(&registry, &gateway);
    let ds = alfars_core::ids::DatasetHandle::new(1);
    let mk = |micros: u64| {
        (
            ds,
            alfars_data::FeedEvent::Trade {
                tick: alfars_data::TradeTick {
                    instrument: InstrumentId::new(1),
                    price: 1.0,
                    volume: 1.0,
                    at: Timestamp::from_micros(micros),
                    direction: alfars_data::DirectionCaliber(0),
                    bust: false,
                },
                source: alfars_core::ids::SourceId(1),
                mark: None,
            },
        )
    };
    let day = 86_400_000_000u64;
    let feb_15 = alfars_core::time::Date::from_civil(2024, 2, 15)
        .unwrap()
        .days() as u64
        * day;
    feed.events
        .write()
        .unwrap()
        .extend(vec![mk(feb_15 + 100), mk(feb_15 + 200)]);
    let stream = feed
        .replay(
            &alfars_core::time::VisibilityCtx::Prod(prod_ctx),
            &ds,
            prod_window,
        )
        .expect("prod replay");
    let mut n = 0;
    while stream.pop().is_some() {
        n += 1;
    }
    assert_eq!(
        n, 2,
        "Prod lane sees the full window (no research boundary)"
    );
}
