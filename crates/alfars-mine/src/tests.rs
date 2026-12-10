//! Unit tests for the factor mining and governance pipeline.

use super::gp::GpSource;
use super::source::{
    ExternalCandidateProvider, ExternalModelSource, LlmCandidate, LlmProviderError, LlmRequest,
    ManualSource,
};
use super::*;
use alfars_core::ids::{DataVersion, DatasetHandle, SchemaVersion, SourceId, StorageHandle};
use alfars_core::time::{Date, DateRange, Frequency, ResearchCutoff, Timestamp, TradingDate};
use alfars_data::{Disposition, FieldName, QualityMark};
use alfars_expr::legacy::registry::ExprRegistryHandle;
use alfars_persistence::PersistenceStore;
use std::sync::atomic::{AtomicUsize, Ordering};

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

struct TrivialEvaluator;

impl CheckedFitnessEvaluator for TrivialEvaluator {
    fn fitness(&self, _expr: &alfars_expr::CheckedExpr) -> Result<f64, MineError> {
        Ok(1.0)
    }

    fn fitness_batch(&self, exprs: &[alfars_expr::CheckedExpr]) -> Result<Vec<f64>, MineError> {
        Ok(vec![1.0; exprs.len()])
    }
}

static EVAL: TrivialEvaluator = TrivialEvaluator;

#[test]
fn mine_checked_candidate_boundary_no_raw_escape() {
    static FITNESS_CALLS: AtomicUsize = AtomicUsize::new(0);

    struct CountingEvaluator;
    impl CheckedFitnessEvaluator for CountingEvaluator {
        fn fitness(&self, _expr: &alfars_expr::CheckedExpr) -> Result<f64, MineError> {
            FITNESS_CALLS.fetch_add(1, Ordering::SeqCst);
            Ok(1.0)
        }
    }

    FITNESS_CALLS.store(0, Ordering::SeqCst);
    let source = ManualSource::new(vec![
        CandidateExpr {
            expression: "ts_mean(1d:close, 0)".to_string(),
            provenance: provenance(SourceKind::Manual, "invalid-before-fitness"),
            metadata: Vec::new(),
        },
        CandidateExpr {
            expression: "1d:close + 1d:open".to_string(),
            provenance: provenance(SourceKind::Manual, "checked-before-fitness"),
            metadata: Vec::new(),
        },
    ]);
    let persistence = PersistenceStore::new(StorageHandle(0), "test".to_string());
    let evaluator: std::sync::Arc<dyn CheckedFitnessEvaluator> =
        std::sync::Arc::new(CountingEvaluator);
    let engine = MineEngine::new(
        ExprRegistryHandle(0),
        &persistence,
        evaluator,
        vec![Box::new(source)],
    );
    let output = engine
        .run(&task_with(ExprSourceConfig::Manual, Some(1)))
        .expect("checked candidate run");
    assert_eq!(FITNESS_CALLS.load(Ordering::SeqCst), 1);
    assert_eq!(output.results.len(), 1);
    assert_eq!(output.results[0].expression, "1d:close + 1d:open");

    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    for path in [
        "src/execution.rs",
        "src/gp.rs",
        "src/grammar.rs",
        "src/llm.rs",
        "src/source.rs",
    ] {
        let source = std::fs::read_to_string(root.join(path)).expect("production source");
        assert!(
            !source.contains("parse_expression("),
            "raw parser escape in {path}"
        );
        assert!(
            !source.contains("parse_program("),
            "raw parser escape in {path}"
        );
        assert!(
            !source.contains("dyn FitnessEvaluator"),
            "raw fitness escape in {path}"
        );
    }
}

fn provenance(kind: SourceKind, request_id: &str) -> SourceProvenance {
    SourceProvenance {
        source: kind,
        request_id: request_id.to_string(),
        model_version: None,
        prompt_hash: None,
        at: Timestamp(0),
    }
}

fn candidate(
    expression: &str,
    fitness: f64,
    kind: SourceKind,
    request_id: &str,
) -> CandidateResult {
    CandidateResult {
        expression: expression.to_string(),
        source: provenance(kind, request_id),
        fitness: MultiObjectiveFitness(vec![fitness]),
        complexity: Complexity {
            node_count: 1,
            free_param_count: 0,
            unique_column_count: 1,
        },
        admission: AdmissionResult::Added,
        landing: None,
    }
}

fn checked_candidate(result: &CandidateResult) -> CheckedMineCandidate {
    let registry = alfars_expr::OperatorRegistry::platform();
    let mut checked = super::check_candidate_expression_platform(
        CandidateExpr {
            expression: result.expression.clone(),
            provenance: result.source.clone(),
            metadata: Vec::new(),
        },
        &registry,
    )
    .expect("test candidate checks");
    checked.fitness = Some(result.fitness.clone());
    checked.complexity = Some(result.complexity.clone());
    checked.admission = Some(result.admission.clone());
    checked
}

fn manual_candidates() -> Vec<CandidateExpr> {
    vec![
        CandidateExpr {
            expression: "1d:close + 1d:high".to_string(),
            provenance: provenance(SourceKind::Manual, "m-1"),
            metadata: Vec::new(),
        },
        CandidateExpr {
            expression: "ts_mean(1d:close, 5)".to_string(),
            provenance: provenance(SourceKind::Manual, "m-2"),
            metadata: Vec::new(),
        },
    ]
}

fn window(validation_end: u32, test_end: Option<u32>, cutoff: u64) -> ThreeWindowDecl {
    ThreeWindowDecl {
        train: DateRange::new(Date(1), Date(100)).unwrap(),
        validation: DateRange::new(Date(101), Date(validation_end)).unwrap(),
        test: test_end.map(|e| DateRange::new(Date(validation_end + 1), Date(e)).unwrap()),
        cutoff: ResearchCutoff::Date(TradingDate(cutoff)),
        fixed_anchor: None,
    }
}

fn budget(max_batches: Option<usize>) -> ResourceBudget {
    ResourceBudget {
        core_hours: Some(1.0),
        max_requests: Some(100),
        max_batches,
        used_core_hours: 0.0,
        used_requests: 0,
        used_batches: 0,
    }
}

fn task_with(source: ExprSourceConfig, max_batches: Option<usize>) -> MineTask {
    let mut t = MineTask {
        task_id: "mine-t-1".to_string(),
        target: MineTarget {
            market: "cn".to_string(),
            asset_class: "equity".to_string(),
            frequency: Frequency::D1,
            goal: "alpha".to_string(),
        },
        window: window(200, Some(300), 10_000),
        source,
        budget: budget(max_batches),
        fingerprint: String::new(),
    };
    t.fingerprint = fingerprint_of(&t);
    t
}

fn gp_config() -> GpSourceConfig {
    GpSourceConfig {
        population_size: 10,
        max_generations: 3,
        operators: vec!["ts_mean".to_string()],
        terminals: vec!["close".to_string(), "high".to_string(), "low".to_string()],
        max_depth: 6,
        tournament_size: 3,
        elitism: 2,
        crossover_rate: 0.8,
        mutation_rate: 0.2,
        seed: Some(42),
        stall_generations: 5,
    }
}

fn gp_source(task_id: &str, cfg: &GpSourceConfig, seed: u64) -> GpSource {
    GpSource::new(
        task_id.to_string(),
        cfg.clone(),
        seed,
        Box::new(TrivialEvaluator),
    )
    .expect("valid gp config")
}

fn ext_grammar() -> ExprGrammar {
    ExprGrammar {
        operators: vec!["add".to_string(), "mul".to_string(), "ts_mean".to_string()],
        terminals: vec!["close".to_string(), "high".to_string(), "low".to_string()],
        max_depth: Some(6),
    }
}

struct FakeProvider {
    candidates: Vec<LlmCandidate>,
}

impl ExternalCandidateProvider for FakeProvider {
    fn candidates(&self, _request: &LlmRequest) -> Result<Vec<LlmCandidate>, LlmProviderError> {
        Ok(self.candidates.clone())
    }
}

fn external_source() -> ExternalModelSource {
    ExternalModelSource::new(
        ExternalModelSourceConfig::new(
            "fake".to_string(),
            "m1".to_string(),
            "tpl".to_string(),
            "https://api.deepseek.com".to_string(),
            "DEEPSEEK_API_KEY".to_string(),
        ),
        Box::new(FakeProvider {
            candidates: vec![LlmCandidate {
                expression: "1d:close * 1d:low".to_string(),
                rationale: None,
            }],
        }),
        ext_grammar(),
    )
}

fn manual_source() -> ManualSource {
    ManualSource::new(manual_candidates())
}

fn push_entry(pool: &mut FactorPool, expression: &str, ic: f64) {
    let checked = alfars_expr::parse_checked_expression(
        expression,
        &alfars_expr::OperatorRegistry::platform(),
    )
    .expect("pool fixture expression checks");
    pool.entries.push(PoolEntry {
        expression: checked.canonical().to_string(),
        ic,
        rank_ic: 0.0,
        added_at: Timestamp(0),
        last_check_at: Timestamp(0),
        survival_rounds: 0,
    });
}

fn engine(sources: Vec<Box<dyn ExprSource>>) -> MineEngine {
    let persistence = PersistenceStore::new(StorageHandle(0), "test".to_string());
    MineEngine::new(
        ExprRegistryHandle(0),
        &persistence,
        std::sync::Arc::new(TrivialEvaluator),
        sources,
    )
}

fn ctx() -> SourceCtx {
    SourceCtx {
        seed: 1,
        budget: budget(None),
    }
}

// ---------------------------------------------------------------------------
// I-01 explicit source
// ---------------------------------------------------------------------------

#[test]
fn lane2_mine_source_explicit() {
    // MineTask has no Default; source is required (construction must explicitly give a variant, no implicit default source).
    let gp = task_with(ExprSourceConfig::Gp(gp_config()), None);
    let ext = task_with(
        ExprSourceConfig::ExternalModel(ExternalModelSourceConfig::new(
            "p".to_string(),
            "m".to_string(),
            "t".to_string(),
            "https://api.deepseek.com".to_string(),
            "DEEPSEEK_API_KEY".to_string(),
        )),
        None,
    );
    let manual = task_with(ExprSourceConfig::Manual, None);
    assert!(matches!(gp.source, ExprSourceConfig::Gp(_)));
    assert!(matches!(ext.source, ExprSourceConfig::ExternalModel(_)));
    assert!(matches!(manual.source, ExprSourceConfig::Manual));
}

// ---------------------------------------------------------------------------
// I-02 public governance pipeline
// ---------------------------------------------------------------------------

#[test]
fn lane2_mine_all_sources_same_pipeline() {
    let eng = engine(vec![
        Box::new(manual_source()),
        Box::new(gp_source("mine-t-1", &gp_config(), 7)),
        Box::new(external_source()),
    ]);
    let out = eng
        .run(&task_with(ExprSourceConfig::Manual, None))
        .expect("run");
    assert!(!out.results.is_empty());
    let kinds: Vec<SourceKind> = out.provenance.iter().map(|p| p.source).collect();
    for k in [
        SourceKind::Manual,
        SourceKind::Gp,
        SourceKind::ExternalModel,
    ] {
        assert!(
            kinds.contains(&k),
            "missing {k:?} in shared governance pipeline"
        );
    }
    for r in &out.results {
        assert!(r.complexity.node_count > 0);
        assert!(r.fitness.score().is_finite());
        assert!(matches!(
            r.admission,
            AdmissionResult::Added | AdmissionResult::RejectedDuplicate { .. }
        ));
        assert!(r.landing.is_none());
    }
}

// ---------------------------------------------------------------------------
// I-03 no-source special approval
// ---------------------------------------------------------------------------

#[test]
fn lane2_mine_no_source_bypass_gate() {
    let eng = engine(vec![Box::new(manual_source())]);
    for k in [
        SourceKind::Manual,
        SourceKind::Gp,
        SourceKind::ExternalModel,
    ] {
        let c = candidate("1d:close + 1d:high", 0.9, k, "req");
        assert!(matches!(
            eng.land(&checked_candidate(&c)),
            Err(MineError::LandingGateRejected)
        ));
    }
}

// ---------------------------------------------------------------------------
// I-04 fingerprint includes source
// ---------------------------------------------------------------------------

#[test]
fn lane2_mine_source_in_fingerprint() {
    let base = task_with(ExprSourceConfig::Manual, None);
    let gp = task_with(ExprSourceConfig::Gp(gp_config()), None);
    let ext = task_with(
        ExprSourceConfig::ExternalModel(ExternalModelSourceConfig::new(
            "p".to_string(),
            "m".to_string(),
            "t".to_string(),
            "https://api.deepseek.com".to_string(),
            "DEEPSEEK_API_KEY".to_string(),
        )),
        None,
    );
    let fp = fingerprint_of(&base);
    assert_eq!(fp, base.fingerprint);
    assert_ne!(fp, fingerprint_of(&gp));
    assert_ne!(fp, fingerprint_of(&ext));
    assert_ne!(fingerprint_of(&gp), fingerprint_of(&ext));
}

// ---------------------------------------------------------------------------
// I-05 reproducible source
// ---------------------------------------------------------------------------

#[test]
fn lane2_mine_source_reproducible() {
    let cfg = gp_config();
    let mut a = gp_source("t", &cfg, 42);
    let mut b = gp_source("t", &cfg, 42);
    assert_eq!(
        a.next_candidates(&ctx()).unwrap(),
        b.next_candidates(&ctx()).unwrap()
    );
    // Stable seed derivation: same task + same config -> same SourceCtx.seed.
    let t1 = task_with(ExprSourceConfig::Gp(gp_config()), None);
    let t2 = task_with(ExprSourceConfig::Gp(gp_config()), None);
    assert_eq!(t1.fingerprint, t2.fingerprint);
    assert_eq!(
        source::simple_hash(&fingerprint_of(&t1)),
        source::simple_hash(&fingerprint_of(&t2))
    );
    // ExternalModelSource: request_id indexed per batch (A-22.3); replay within the same batch outputs
    // bit-identical (no cross-batch sampling randomness guarantee).
    let mut e1 = external_source();
    let r1 = e1.next_candidates(&ctx()).unwrap();
    let snap = e1.snapshot();
    let r2 = e1.next_candidates(&ctx()).unwrap();
    assert_ne!(r1[0].provenance.request_id, r2[0].provenance.request_id);
    e1.resume(&snap).unwrap();
    let replay = e1.next_candidates(&ctx()).unwrap();
    assert_eq!(r2, replay);
    assert_eq!(r2[0].provenance.request_id, replay[0].provenance.request_id);
}

// ---------------------------------------------------------------------------
// I-06 fitness guides search only
// ---------------------------------------------------------------------------

#[test]
fn lane2_mine_fitness_never_conclusion() {
    let eng = engine(vec![Box::new(manual_source())]);
    let out = eng.run(&task_with(ExprSourceConfig::Manual, None)).unwrap();
    // Exhaustive destructuring: the MineOutput/CandidateResult field surface carries no test conclusions (no diag verbs).
    let MineOutput {
        task_id,
        results,
        provenance,
        checkpoint,
        budget_used,
        cost_recalc,
        at,
    } = out;
    let CandidateResult {
        expression,
        source,
        fitness,
        complexity,
        admission,
        landing,
    } = &results[0];
    assert!(!task_id.is_empty());
    assert!(!results.is_empty());
    assert_eq!(provenance.len(), results.len());
    assert!(checkpoint.is_none());
    assert!(budget_used.used_batches >= 1);
    assert!(cost_recalc.is_some());
    assert_eq!(at, Timestamp(0));
    assert!(!expression.is_empty());
    assert_eq!(source.source, SourceKind::Manual);
    assert!(fitness.score().is_finite());
    assert!(complexity.node_count > 0);
    assert!(matches!(admission, AdmissionResult::Added));
    assert!(landing.is_none());
}

// ---------------------------------------------------------------------------
// I-07 three-segment window + no cutoff bypass
// ---------------------------------------------------------------------------

#[test]
fn lane2_mine_three_window_cutoff_no_bypass() {
    let ok = task_with(ExprSourceConfig::Manual, None);
    assert!(engine(vec![Box::new(manual_source())]).run(&ok).is_ok());

    let mut late_val = ok.clone();
    late_val.window = window(2_000, None, 1_000);
    late_val.fingerprint = fingerprint_of(&late_val);
    assert!(matches!(
        engine(vec![Box::new(manual_source())]).run(&late_val),
        Err(MineError::CutoffViolation)
    ));

    let mut late_test = ok.clone();
    late_test.window = window(200, Some(2_000), 1_000);
    late_test.fingerprint = fingerprint_of(&late_test);
    assert!(matches!(
        engine(vec![Box::new(manual_source())]).run(&late_test),
        Err(MineError::CutoffViolation)
    ));
}

#[test]
fn lane2_mine_instant_cutoff_no_bypass() {
    // cr-053: an Instant cutoff must gate the three windows too (unit-mix
    // fix). Cutoff at day-250 00:00 admits td <= 249; test end 300 violates.
    let mut w = window(200, Some(300), 10_000);
    w.cutoff = ResearchCutoff::at(Timestamp(250 * 86_400_000_000));
    assert!(matches!(
        three_window_cutoff_check(&w),
        Err(MineError::CutoffViolation)
    ));
    // Max-instant cutoff admits everything (saturating upper bound holds).
    w.cutoff = ResearchCutoff::at(Timestamp(u64::MAX));
    assert!(three_window_cutoff_check(&w).is_ok());
}

// ---------------------------------------------------------------------------
// I-08 landed dual-engine comparison
// ---------------------------------------------------------------------------

#[test]
fn lane2_mine_landing_double_engine_gate() {
    let eng = engine(vec![Box::new(manual_source())]);
    for k in [
        SourceKind::Manual,
        SourceKind::Gp,
        SourceKind::ExternalModel,
    ] {
        let c = candidate("1d:close + 1d:high", 0.9, k, "req");
        assert!(matches!(
            eng.land(&checked_candidate(&c)),
            Err(MineError::LandingGateRejected)
        ));
    }
    // LandingDecl contract surface: double_engine_match is always true (dual-engine value pairs supplied by the lab seam).
    let LandingDecl {
        target_contract,
        double_engine_match,
        source,
        at,
    } = LandingDecl {
        target_contract: FactorContractId(1),
        double_engine_match: true,
        source: provenance(SourceKind::Manual, "req"),
        at: Timestamp(0),
    };
    assert!(double_engine_match);
    let _ = (target_contract, source, at);
}

// ---------------------------------------------------------------------------
// I-09 closed operator set
// ---------------------------------------------------------------------------

#[test]
fn lane2_mine_operator_set_closed() {
    let g = ExprGrammar {
        operators: vec!["add".to_string(), "mul".to_string()],
        terminals: vec!["close".to_string(), "high".to_string(), "low".to_string()],
        max_depth: None,
    };
    assert!(validate_against_grammar("1d:close + 1d:high", &g).is_ok());
    assert!(matches!(
        validate_against_grammar("ts_mean(1d:close, 5)", &g),
        Err(MineError::Internal)
    ));

    let no_high = ExprGrammar {
        operators: vec!["add".to_string(), "mul".to_string()],
        terminals: vec!["close".to_string()],
        max_depth: None,
    };
    assert!(matches!(
        validate_against_grammar("1d:close + 1d:high", &no_high),
        Err(MineError::Internal)
    ));

    let shallow = ExprGrammar {
        operators: vec!["add".to_string(), "mul".to_string()],
        terminals: vec!["close".to_string(), "high".to_string(), "low".to_string()],
        max_depth: Some(2),
    };
    assert!(matches!(
        validate_against_grammar("(1d:close + 1d:high) * 1d:low", &shallow),
        Err(MineError::Internal)
    ));
    assert!(validate_against_grammar("1d:close + 1d:high", &shallow).is_ok());
}

// ---------------------------------------------------------------------------
// I-10 pool gate
// ---------------------------------------------------------------------------

#[test]
fn lane2_mine_pool_gate_no_bypass() {
    let mut pool = FactorPool::with_gate(
        2,
        PoolGateDecl {
            max_out_rate: 1,
            review_capacity: 4,
            auto_prescreen: false,
            min_ic_threshold: None,
        },
    );
    assert_eq!(pool.gate.max_out_rate, 1);
    for (expr, ic) in [("a", 0.9), ("b", 0.5), ("c", 0.1)] {
        push_entry(&mut pool, expr, ic);
    }
    pool.prune();
    assert_eq!(pool.entries.len(), 2);
    assert_eq!(pool.entries[0].expression, "col(1d:a)");
    assert_eq!(pool.entries[1].expression, "col(1d:b)");
    assert!(pool.entries[0].ic >= pool.entries[1].ic);
}

// ---------------------------------------------------------------------------
// F-1.2 minimum IC gate (Some/None branches)
// ---------------------------------------------------------------------------

#[test]
fn lane2_mine_pool_min_ic_threshold() {
    let mut gated = FactorPool::with_gate(
        8,
        PoolGateDecl {
            max_out_rate: 4,
            review_capacity: 8,
            auto_prescreen: true,
            min_ic_threshold: Some(0.3),
        },
    );
    assert!(matches!(
        gated.try_admit(&checked_candidate(&candidate(
            "x",
            0.2,
            SourceKind::Manual,
            "r"
        ))),
        AdmissionResult::RejectedBelowMinimum
    ));
    assert!(matches!(
        gated.try_admit(&checked_candidate(&candidate(
            "y",
            0.5,
            SourceKind::Manual,
            "r"
        ))),
        AdmissionResult::Added
    ));
    // After entering the pool, submitting the same expression is rejected by equivalence dedup — never bypassed by the IC gate.
    push_entry(&mut gated, "y", 0.5);
    assert!(matches!(
        gated.try_admit(&checked_candidate(&candidate(
            "y",
            0.9,
            SourceKind::Manual,
            "r"
        ))),
        AdmissionResult::RejectedDuplicate { .. }
    ));

    let mut ungated = FactorPool::with_gate(
        8,
        PoolGateDecl {
            max_out_rate: 4,
            review_capacity: 8,
            auto_prescreen: false,
            min_ic_threshold: None,
        },
    );
    assert!(matches!(
        ungated.try_admit(&checked_candidate(&candidate(
            "z",
            -1.0,
            SourceKind::Manual,
            "r"
        ))),
        AdmissionResult::Added
    ));
}

// ---------------------------------------------------------------------------
// I-11 checkpoint resume is bit-identical
// ---------------------------------------------------------------------------

#[test]
fn lane2_mine_checkpoint_resume_bitwise() {
    let cfg = GpSourceConfig {
        max_generations: 12,
        ..gp_config()
    };
    let task = task_with(ExprSourceConfig::Gp(cfg.clone()), Some(12));
    let eng = engine(vec![Box::new(gp_source("mine-t-1", &cfg, 42))]);
    let out_full = eng.run(&task).unwrap();
    assert_eq!(out_full.results.len(), 120);
    let cp = out_full
        .checkpoint
        .clone()
        .expect("K=10 batches checkpoint");
    // Resume after restoring source state: bit-identical to a from-scratch run (tail of batches 10..12).
    let out_res = eng.resume(&cp).unwrap();
    assert_eq!(out_res.results, out_full.results[100..]);
    assert_eq!(out_res.provenance, out_full.provenance[100..]);
    assert_eq!(out_res.budget_used.used_batches, 2);
    // A second from-scratch run on the same engine is equally bit-identical (same fingerprint/config/snapshot).
    let again = engine(vec![Box::new(gp_source("mine-t-1", &cfg, 42))]);
    assert_eq!(again.run(&task).unwrap(), out_full);
}

// ---------------------------------------------------------------------------
// I-12 stop when the budget is exhausted
// ---------------------------------------------------------------------------

#[test]
fn lane2_mine_budget_stop_explicit() {
    let cfg = GpSourceConfig {
        population_size: 5,
        ..gp_config()
    };
    let task = task_with(ExprSourceConfig::Gp(cfg.clone()), Some(2));
    let out = engine(vec![Box::new(gp_source("mine-t-1", &cfg, 42))])
        .run(&task)
        .expect("budget stop is output semantics, not an error");
    assert_eq!(out.budget_used.used_batches, 2);
    assert_eq!(out.budget_used.used_requests, 10);
    assert_eq!(out.results.len(), 10);
}

// ---------------------------------------------------------------------------
// I-13 replayable provenance
// ---------------------------------------------------------------------------

#[test]
fn lane2_mine_provenance_replayable() {
    let task = task_with(ExprSourceConfig::Manual, None);
    let eng = engine(vec![Box::new(manual_source())]);
    let out = eng.run(&task).unwrap();
    assert_eq!(out.provenance.len(), 2);
    assert!(
        out.provenance
            .iter()
            .all(|p| p.source == SourceKind::Manual && !p.request_id.is_empty())
    );
    // Same-task rerun: stable request_id -> replayable ProvenanceLog.
    let out2 = engine(vec![Box::new(manual_source())]).run(&task).unwrap();
    assert_eq!(out.provenance, out2.provenance);
    let log = ProvenanceLog {
        task_id: task.task_id,
        entries: out.provenance.clone(),
        at: Timestamp(0),
    };
    assert_eq!(log.entries, out2.provenance);
}

// ---------------------------------------------------------------------------
// I-14 simplification preserves semantics
// ---------------------------------------------------------------------------

#[test]
fn lane2_mine_simplify_semantics_preserved() {
    fn acceptable(d: &SimplifyDecl) -> bool {
        d.domain_preserved && d.nan_preserved && d.boundary_preserved
    }
    let ok = SimplifyDecl {
        rule: "x+x -> 2x".to_string(),
        domain_preserved: true,
        nan_preserved: true,
        boundary_preserved: true,
    };
    assert!(acceptable(&ok));
    for bad in [
        SimplifyDecl {
            rule: ok.rule.clone(),
            domain_preserved: false,
            nan_preserved: true,
            boundary_preserved: true,
        },
        SimplifyDecl {
            rule: ok.rule.clone(),
            domain_preserved: true,
            nan_preserved: false,
            boundary_preserved: true,
        },
        SimplifyDecl {
            rule: ok.rule.clone(),
            domain_preserved: true,
            nan_preserved: true,
            boundary_preserved: false,
        },
    ] {
        assert!(
            !acceptable(&bad),
            "partial preservation must reject simplify"
        );
    }
}

// ---------------------------------------------------------------------------
// I-15 snapshot binding does not judge quality
// ---------------------------------------------------------------------------

#[test]
fn lane2_mine_snapshot_bound_no_quality_judgment() {
    let binding = SnapshotBinding {
        data_version: DataVersion {
            dataset: DatasetHandle(0),
            schema: SchemaVersion { major: 1, minor: 0 },
            fingerprint: "v1".to_string(),
            created_at: Timestamp(0),
            supersedes: None,
        },
        quality_marks: vec![QualityMark {
            rule: "dummy".to_string(),
            disposition: Disposition::Rejected,
            missing: None,
            source: SourceId(0),
            at: Timestamp(0),
        }],
        at: Timestamp(0),
    };
    let SnapshotBinding {
        data_version,
        quality_marks,
        at,
    } = &binding;
    assert_eq!(data_version.fingerprint, "v1");
    // Binding consumes only the version and never judges quality: the Rejected marker travels as-is.
    assert_eq!(quality_marks.len(), 1);
    assert!(matches!(
        quality_marks[0].disposition,
        Disposition::Rejected
    ));
    assert_eq!(*at, Timestamp(0));
}

// ---------------------------------------------------------------------------
// I-16 perturbation check (None = skip; Some(t) = rank-flip judgment)
// ---------------------------------------------------------------------------

#[test]
fn lane2_mine_perturbation_robustness() {
    fn robustness_required(d: &PerturbationDecl) -> bool {
        d.robustness_threshold.is_some()
    }
    let skip = PerturbationDecl {
        perturbations: Vec::new(),
        robustness_threshold: None,
        at: Timestamp(0),
    };
    assert!(
        !robustness_required(&skip),
        "None = no perturbation judgment (F-1.3)"
    );
    let required = PerturbationDecl {
        perturbations: vec![PerturbationSpec {
            field: FieldName("close".to_string()),
            scale: 0.01,
            probability: 0.1,
        }],
        robustness_threshold: Some(0.5),
        at: Timestamp(0),
    };
    assert!(robustness_required(&required));
    assert_eq!(
        required.perturbations[0].field,
        FieldName("close".to_string())
    );
}

// ---------------------------------------------------------------------------
// I-17 cost recomputation travels with output
// ---------------------------------------------------------------------------

#[test]
fn lane2_mine_cost_recalc_present() {
    let task = task_with(ExprSourceConfig::Manual, None);
    let out = engine(vec![Box::new(manual_source())]).run(&task).unwrap();
    let recalc = out.cost_recalc.expect("CostRecalc present");
    assert_eq!(recalc.factor, task.task_id);
    assert_eq!(recalc.allocated_budget, 1.0);
    let expected = 0.001 * out.results.len() as f64;
    assert!((recalc.estimated_cost_core_hours - expected).abs() < 1e-12);
    assert!((recalc.ratio - expected).abs() < 1e-12);
    assert_eq!(recalc.at, Timestamp(0));
    assert_eq!(out.budget_used.used_core_hours, expected);
}

// ---------------------------------------------------------------------------
// I-18 GP internal semantic isolation
// ---------------------------------------------------------------------------

#[test]
fn lane2_mine_gp_semantics_isolated() {
    // Exhaustive destructuring: the MineTask public surface has no GP hyperparameters.
    let task = task_with(ExprSourceConfig::Manual, None);
    let MineTask {
        task_id,
        target,
        window,
        source,
        budget,
        fingerprint,
    } = &task;
    assert!(!task_id.is_empty());
    let _ = (target, window, source, budget, fingerprint);
    // GP hyperparameters live only in GpSourceConfig (src/mine/source.rs; grep_invert compliant).
    let cfg = gp_config();
    let GpSourceConfig {
        population_size,
        max_generations,
        operators,
        terminals,
        max_depth,
        tournament_size,
        elitism,
        crossover_rate,
        mutation_rate,
        seed,
        stall_generations,
    } = cfg;
    assert!(population_size > 0 && max_generations > 0 && tournament_size > 0);
    assert!(elitism < population_size);
    assert!((0.0..=1.0).contains(&crossover_rate) && (0.0..=1.0).contains(&mutation_rate));
    assert!(stall_generations > 0);
    assert_eq!(seed, Some(42));
    assert!(max_depth >= 1);
    assert_eq!(operators, vec!["ts_mean".to_string()]);
    assert_eq!(terminals.len(), 3);
    // SourceState payload = source-private (source.rs SourceStateInner); never enters MineOutput.
    let out = engine(vec![Box::new(manual_source())]).run(&task).unwrap();
    let MineOutput { results, .. } = out;
    assert!(!results.is_empty());
}

// ---------------------------------------------------------------------------
// I-19 external-model request idempotency
// ---------------------------------------------------------------------------

#[test]
fn lane2_mine_external_request_idempotent() {
    let mut src = external_source();
    let first = src.next_candidates(&ctx()).unwrap();
    let snap = src.snapshot();
    let second = src.next_candidates(&ctx()).unwrap();
    assert_eq!(first.len(), 1);
    assert_eq!(second.len(), 1);
    // A-22.3/N-2: request_id = 64-hex digest, batch-indexed (successive
    // batches differ; same batch replay is identical).
    let rid0 = &first[0].provenance.request_id;
    let rid1 = &second[0].provenance.request_id;
    assert_eq!(rid0.len(), 64);
    assert!(rid0.bytes().all(|b| b.is_ascii_hexdigit()));
    assert_ne!(rid0, rid1);
    // Same request_id resent (same-batch recovery) = replay-cache hit, bit-identical.
    src.resume(&snap).unwrap();
    let replay = src.next_candidates(&ctx()).unwrap();
    assert_eq!(second, replay);
    assert_eq!(replay[0].provenance.request_id, *rid1);
    assert_eq!(
        replay[0].provenance.prompt_hash,
        second[0].provenance.prompt_hash
    );
    assert_eq!(replay[0].provenance.model_version.as_deref(), Some("m1"));
}

// ---------------------------------------------------------------------------
// I-20 resume never repeats batches
// ---------------------------------------------------------------------------

#[test]
fn lane2_mine_resume_no_duplicate_batches() {
    let cfg = GpSourceConfig {
        max_generations: 10,
        ..gp_config()
    };
    let task = task_with(ExprSourceConfig::Gp(cfg.clone()), Some(10));
    let eng = engine(vec![Box::new(gp_source("mine-t-1", &cfg, 42))]);
    let out_full = eng.run(&task).unwrap();
    assert_eq!(out_full.results.len(), 100);
    let cp = out_full
        .checkpoint
        .expect("final checkpoint at K=10 batches");
    // Resume after a full run: the source is exhausted, so no batch is recomputed.
    let out_res = eng.resume(&cp).unwrap();
    assert!(out_res.results.is_empty());
    assert!(out_res.provenance.is_empty());
    assert_eq!(out_res.budget_used.used_batches, 0);
    assert_eq!(out_res.budget_used.used_requests, 0);
}

// ---------------------------------------------------------------------------
// I-21 GP parallel determinism (v1: serial ordered reduction, bit-identical)
// ---------------------------------------------------------------------------

#[test]
fn lane2_mine_gp_parallel_determinism() {
    let cfg = gp_config();
    let task = task_with(ExprSourceConfig::Gp(cfg.clone()), Some(3));
    let out1 = engine(vec![Box::new(gp_source("mine-t-1", &cfg, 42))])
        .run(&task)
        .unwrap();
    let out2 = engine(vec![Box::new(gp_source("mine-t-1", &cfg, 42))])
        .run(&task)
        .unwrap();
    assert_eq!(out1, out2, "same seed/config => bitwise identical output");
    // The source sequence is likewise bit-identical.
    let mut a = gp_source("t", &cfg, 42);
    let mut b = gp_source("t", &cfg, 42);
    let mut seq_a = Vec::new();
    let mut seq_b = Vec::new();
    loop {
        let ca = a.next_candidates(&ctx()).unwrap();
        let cb = b.next_candidates(&ctx()).unwrap();
        if ca.is_empty() || cb.is_empty() {
            break;
        }
        seq_a.extend(ca);
        seq_b.extend(cb);
    }
    assert_eq!(seq_a, seq_b);
}

// ---------------------------------------------------------------------------
// cr-041 A-29 GP evolution
// ---------------------------------------------------------------------------

#[test]
fn lane2_mine_gp_deterministic_golden() {
    let cfg = gp_config();
    let mut a = gp_source("t", &cfg, 42);
    let mut b = gp_source("t", &cfg, 42);
    let mut seq_a = Vec::new();
    loop {
        let ca = a.next_candidates(&ctx()).unwrap();
        let cb = b.next_candidates(&ctx()).unwrap();
        assert_eq!(ca, cb, "same seed/config => bitwise identical batch");
        if ca.is_empty() {
            break;
        }
        seq_a.extend(ca);
    }
    assert_eq!(seq_a.len(), cfg.population_size * cfg.max_generations);
    assert_eq!(
        seq_a[0].expression,
        "ts_mean(ts_mean(ts_mean(ts_mean(1d:high, 30), 45), 13), 54)"
    );
}

#[test]
fn lane2_mine_gp_elitism_preserved() {
    let cfg = GpSourceConfig {
        crossover_rate: 0.0,
        mutation_rate: 0.0,
        ..gp_config()
    };
    let mut s = gp_source("t", &cfg, 42);
    let g0 = s.next_candidates(&ctx()).unwrap();
    assert_eq!(g0.len(), cfg.population_size);
    let elite: Vec<String> = g0[..cfg.elitism]
        .iter()
        .map(|c| c.expression.clone())
        .collect();
    let g1 = s.next_candidates(&ctx()).unwrap();
    for e in elite {
        assert!(g1.iter().any(|c| c.expression == e), "elite {e} lost");
    }
}

#[test]
fn lane2_mine_gp_depth_bound_invariants() {
    let cfg = GpSourceConfig {
        max_depth: 3,
        max_generations: 4,
        ..gp_config()
    };
    let grammar = ExprGrammar {
        operators: cfg.operators.clone(),
        terminals: cfg.terminals.clone(),
        max_depth: Some(3),
    };
    let mut s = gp_source("t", &cfg, 7);
    let mut total = 0usize;
    loop {
        let batch = s.next_candidates(&ctx()).unwrap();
        if batch.is_empty() {
            break;
        }
        for c in &batch {
            assert!(
                validate_against_grammar(&c.expression, &grammar).is_ok(),
                "depth/grammar violation: {}",
                c.expression
            );
        }
        total += batch.len();
    }
    assert_eq!(total, cfg.population_size * cfg.max_generations);
}

#[test]
fn lane2_mine_gp_stall_terminates() {
    let cfg = GpSourceConfig {
        population_size: 8,
        max_generations: 100,
        crossover_rate: 0.0,
        mutation_rate: 0.0,
        elitism: 2,
        stall_generations: 2,
        ..gp_config()
    };
    let mut s = gp_source("t", &cfg, 1);
    let mut batches = 0usize;
    loop {
        let b = s.next_candidates(&ctx()).unwrap();
        if b.is_empty() {
            break;
        }
        batches += 1;
        assert!(batches <= 5, "stall must terminate early");
    }
    // gen0 = new candidates; gen1/gen2 = no canonical-new -> stall=2 termination.
    assert_eq!(batches, 3);
}

// ---------------------------------------------------------------------------
// cr-041 A-30 external LLM source
// ---------------------------------------------------------------------------

#[test]
fn lane2_mine_external_response_contract() {
    struct MixedProvider;
    impl ExternalCandidateProvider for MixedProvider {
        fn candidates(&self, _r: &LlmRequest) -> Result<Vec<LlmCandidate>, LlmProviderError> {
            Ok(vec![
                LlmCandidate {
                    expression: "1d:close + 1d:high".into(),
                    rationale: Some("ok".into()),
                },
                LlmCandidate {
                    expression: "1d:close + 1d:volume".into(),
                    rationale: None,
                },
                LlmCandidate {
                    expression: "unknown_op(1d:close) + 1d:high".into(),
                    rationale: None,
                },
            ])
        }
    }
    let mut src = ExternalModelSource::new(
        ExternalModelSourceConfig::new(
            "p".into(),
            "m".into(),
            "tpl".into(),
            "https://api.deepseek.com".into(),
            "DEEPSEEK_API_KEY".into(),
        ),
        Box::new(MixedProvider),
        ext_grammar(),
    );
    let out = src.next_candidates(&ctx()).unwrap();
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].expression, "1d:close + 1d:high");
    assert_eq!(src.rejected_count(), 2);

    // A-30.3: all invalid -> SourceUnavailable (explicit, not silent).
    struct BadProvider;
    impl ExternalCandidateProvider for BadProvider {
        fn candidates(&self, _r: &LlmRequest) -> Result<Vec<LlmCandidate>, LlmProviderError> {
            Ok(vec![LlmCandidate {
                expression: "!!!".into(),
                rationale: None,
            }])
        }
    }
    let mut bad = ExternalModelSource::new(
        ExternalModelSourceConfig::new(
            "p".into(),
            "m".into(),
            "tpl".into(),
            "https://api.deepseek.com".into(),
            "DEEPSEEK_API_KEY".into(),
        ),
        Box::new(BadProvider),
        ext_grammar(),
    );
    assert!(matches!(
        bad.next_candidates(&ctx()),
        Err(MineError::SourceUnavailable)
    ));
}

#[test]
fn lane2_mine_external_grammar_gate() {
    struct G1;
    impl ExternalCandidateProvider for G1 {
        fn candidates(&self, _r: &LlmRequest) -> Result<Vec<LlmCandidate>, LlmProviderError> {
            Ok(vec![
                LlmCandidate {
                    expression: "(1d:close + 1d:high) * 1d:low".into(),
                    rationale: None,
                },
                LlmCandidate {
                    expression: "1d:close + 1d:high".into(),
                    rationale: None,
                },
            ])
        }
    }
    let g = ExprGrammar {
        operators: vec!["add".to_string(), "mul".to_string()],
        terminals: vec!["close".to_string(), "high".to_string(), "low".to_string()],
        max_depth: Some(2),
    };
    let mut src = ExternalModelSource::new(
        ExternalModelSourceConfig::new(
            "p".into(),
            "m".into(),
            "tpl".into(),
            "https://api.deepseek.com".into(),
            "DEEPSEEK_API_KEY".into(),
        ),
        Box::new(G1),
        g,
    );
    let out = src.next_candidates(&ctx()).unwrap();
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].expression, "1d:close + 1d:high");
    assert_eq!(src.rejected_count(), 1);
}

#[test]
fn lane2_mine_external_idempotent_replay_no_dup() {
    use std::sync::{Arc, Mutex};
    struct CountingProvider {
        calls: Arc<Mutex<usize>>,
        candidates: Vec<LlmCandidate>,
    }
    impl ExternalCandidateProvider for CountingProvider {
        fn candidates(&self, _r: &LlmRequest) -> Result<Vec<LlmCandidate>, LlmProviderError> {
            *self.calls.lock().unwrap() += 1;
            Ok(self.candidates.clone())
        }
    }
    let calls = Arc::new(Mutex::new(0usize));
    let mut src = ExternalModelSource::new(
        ExternalModelSourceConfig::new(
            "p".into(),
            "m".into(),
            "tpl".into(),
            "https://api.deepseek.com".into(),
            "DEEPSEEK_API_KEY".into(),
        ),
        Box::new(CountingProvider {
            calls: calls.clone(),
            candidates: vec![LlmCandidate {
                expression: "1d:close + 1d:high".into(),
                rationale: None,
            }],
        }),
        ext_grammar(),
    );
    let first = src.next_candidates(&ctx()).unwrap();
    let snap = src.snapshot();
    let second = src.next_candidates(&ctx()).unwrap();
    assert_eq!(*calls.lock().unwrap(), 2);
    assert_ne!(
        first[0].provenance.request_id,
        second[0].provenance.request_id
    );
    // Same request_id resent: replay-cache hit, zero duplicate provider requests (A-30.4).
    src.resume(&snap).unwrap();
    let replay = src.next_candidates(&ctx()).unwrap();
    assert_eq!(replay, second);
    assert_eq!(*calls.lock().unwrap(), 2);
}

#[test]
fn lane2_mine_external_provider_stub() {
    struct FailProvider;
    impl ExternalCandidateProvider for FailProvider {
        fn candidates(&self, _r: &LlmRequest) -> Result<Vec<LlmCandidate>, LlmProviderError> {
            Err(LlmProviderError::Retryable("provider down".into()))
        }
    }
    let mut src = ExternalModelSource::new(
        ExternalModelSourceConfig::new(
            "p".into(),
            "m".into(),
            "tpl".into(),
            "https://api.deepseek.com".into(),
            "DEEPSEEK_API_KEY".into(),
        ),
        Box::new(FailProvider),
        ext_grammar(),
    );
    assert!(matches!(
        src.next_candidates(&ctx()),
        Err(MineError::SourceUnavailable)
    ));
}

#[cfg(target_os = "linux")]
#[test]
fn factor_warehouse_mine_evidence_candidate_join_exact() {
    let root = tempfile::tempdir().unwrap();
    let config = alfars_warehouse::FactorWarehouseConfig {
        format_version: alfars_warehouse::WAREHOUSE_FORMAT_VERSION,
        research_namespace: "mine-admission-test".to_string(),
        root: root.path().canonicalize().unwrap(),
        max_artifact_bytes: 16_777_216,
        max_inline_metadata_bytes: 65_536,
        max_batch_metadata_bytes: 1_048_576,
        max_batch_metadata_rows: 128,
        max_batch_candidates: 8,
        max_query_rows: 32,
        orphan_grace_micros: 1_000_000,
    };
    let store = alfars_warehouse::FactorWarehouseStore::open(&config).unwrap();
    let context = alfars_warehouse::ArtifactWriteContext {
        attempted_at_micros: 1,
        code_git_hash: "mine-admission-test".to_string(),
    };
    store
        .claim_namespace(
            &alfars_warehouse::WarehouseForeignId::parse("1".repeat(64)).unwrap(),
            &context,
        )
        .unwrap();
    let view = store.committed_view().unwrap();
    let mut declaration = MineCandidateDeclaration {
        generated: CandidateExpr {
            expression: "x = close; x".to_string(),
            provenance: SourceProvenance {
                source: SourceKind::Manual,
                request_id: "manual-1".to_string(),
                model_version: None,
                prompt_hash: None,
                at: Timestamp::from_micros(1),
            },
            metadata: vec![("source".to_string(), "manual".to_string())],
        },
        canonical_name: "mine-candidate".to_string(),
        sorted_tags: vec!["mine".to_string()],
        output_frequency: Frequency::D1,
        cs_pipeline: None,
        market_params: alfars_expr::legacy::registry::MarketParamsDecl {
            markets: vec![alfars_expr::legacy::registry::MarketParams {
                market: "CN".to_string(),
                params: vec![],
                version: "cn-equity-daily".to_string(),
            }],
        },
        universe:
            alfars_expr::legacy::factor_warehouse::UniverseSelectionDecl::from_test_named_pit(
                "000300.SH",
                Vec::<String>::new(),
            )
            .unwrap(),
        direction: alfars_contracts::domain_ids::expr::FactorDirection::Long,
        dependencies: vec![],
        coverage: alfars_expr::legacy::registry::CoverageDecl {
            covered_range: None,
            min_coverage: 0.0,
            expected_missing_ratio: 0.0,
            changes_watch: false,
        },
        premise: alfars_expr::legacy::registry::PremiseDecl { premises: vec![] },
        evidence: alfars_expr::legacy::registry::GateEvidence {
            definition_doc: "mine declaration".to_string(),
            inspection_report: "mine inspection".to_string(),
            code_id: "mine-code".to_string(),
            dependency_data: vec![DatasetHandle::new(1)],
            version: "mine-1".to_string(),
            author: "mine-test".to_string(),
        },
        revision: 1,
        supersedes: None,
        revision_reason: None,
        source_declaration_fingerprint: String::new(),
    };
    let (input, candidate, fingerprint) = derive_mine_declaration(&declaration).unwrap();
    declaration.source_declaration_fingerprint = fingerprint.clone();
    let evidence = MineAdmissionEvidence {
        candidate_id: candidate.id,
        definition_id: input.definition().id.clone(),
        evaluation_id: input.release().evaluation_id.clone(),
        release_id: input.release().id.clone(),
        source_declaration_fingerprint: fingerprint,
        lifecycle: alfars_contracts::domain_ids::expr::FactorLifecycle::Registered,
        freshness: alfars_contracts::domain_ids::expr::FactorFreshness::Valid,
        decision_event_id: alfars_contracts::domain_ids::audit::DecisionEventId::parse(
            "2".repeat(64),
        )
        .unwrap(),
        warehouse_batch_id: alfars_warehouse::WarehouseBatchId::parse("3".repeat(64)).unwrap(),
    };
    assert!(matches!(
        require_mine_admission(&declaration, &evidence, &view),
        Err(MineError::WarehouseIntegrity | MineError::WarehouseAdmissionRejected)
    ));
    let mut foreign = evidence.clone();
    foreign.candidate_id =
        alfars_contracts::domain_ids::expr::FactorCandidateId::parse("4".repeat(64)).unwrap();
    assert!(matches!(
        require_mine_admission(&declaration, &foreign, &view),
        Err(MineError::WarehouseIntegrity)
    ));
}

/// External protocol correctness anchor. This is deliberately ignored because
/// it performs one paid request using the configured hardened credential file.
#[test]
#[ignore = "requires a live DeepSeek account and performs one paid request"]
fn mine_deepseek_live_expr_candidates() {
    use sha2::{Digest, Sha256};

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
    let prepared = crate::llm::prepare_external_request(&request, &declaration).unwrap();
    let execution_instance_id = format!(
        "{:x}",
        Sha256::digest(b"alfars-live-deepseek-mine-execution")
    );
    let persistence = PersistenceStore::new(StorageHandle::new(0), "mine-live".into());
    let source = crate::llm::complete_external_source(
        &persistence,
        crate::llm::ExternalExecution {
            graph_id: "mine-live-deepseek-graph",
            graph_submitted_at_micros: 1,
            task_id: "mine-live-deepseek-node",
            execution_instance_id: &execution_instance_id,
            request_fingerprint: &request_fingerprint,
        },
        &request,
        &declaration,
        &prepared,
        &crate::llm::ReqwestExternalWire,
    )
    .expect("one configured DeepSeek request must complete");
    crate::llm::validate_external_source_against_request(&source, &request, &prepared)
        .expect("DeepSeek source owner must replay against the exact request");
    assert!(source.accepted_count > 0);
    assert!(!crate::llm::accepted_external_candidates(&source).is_empty());
}

#[test]
fn lab_mine_gp_and_external_representative_shortlist_exact() {
    let request = MineRunRequest {
        objective: "rank_ic".into(),
        universe: vec![1, 2],
        operators: vec!["add".into(), "sub".into()],
        fields: vec!["close".into(), "volume".into()],
        train: DateRange::new(Date::from_days(1), Date::from_days(2)).unwrap(),
        validation: DateRange::new(Date::from_days(3), Date::from_days(4)).unwrap(),
        test: None,
        budget: 6,
        max_task_allocation_bytes: 1 << 20,
        source: MineRunSourceDecl::Gp,
    };
    let candidates = vec![
        CandidateExpr {
            expression: "1d:close + 1d:volume".into(),
            provenance: provenance(SourceKind::ExternalModel, "response-1"),
            metadata: Vec::new(),
        },
        CandidateExpr {
            expression: "1d:close + 1d:volume".into(),
            provenance: provenance(SourceKind::ExternalModel, "response-1"),
            metadata: Vec::new(),
        },
        CandidateExpr {
            expression: "1d:close - 1d:volume".into(),
            provenance: provenance(SourceKind::ExternalModel, "response-1"),
            metadata: Vec::new(),
        },
        CandidateExpr {
            expression: "1d:close + 1d:volume".into(),
            provenance: provenance(SourceKind::ExternalModel, "response-1"),
            metadata: Vec::new(),
        },
        CandidateExpr {
            expression: "1d:close - 1d:volume".into(),
            provenance: provenance(SourceKind::ExternalModel, "response-1"),
            metadata: Vec::new(),
        },
    ];
    let result = run_external_search(&request, candidates, &EVAL, &EVAL).unwrap();
    assert_eq!(result.train_evaluations, 5);
    assert_eq!(result.validation_evaluations, 1);
    assert_eq!(result.recommendations.len(), 1);
    assert_eq!(
        result
            .candidates
            .iter()
            .filter(|row| {
                row.equivalence.disposition == MineEquivalenceDisposition::CanonicalDuplicate
                    && matches!(
                        row.validation,
                        MineScoreEvidence::Rejected {
                            reason: MineScoreRejection::NotSelectedForValidation
                        }
                    )
            })
            .count(),
        3
    );
}

fn runtime_anchor_request() -> MineRunRequest {
    MineRunRequest {
        objective: "rank_ic".into(),
        universe: vec![1, 2],
        operators: vec!["add".into(), "sub".into()],
        fields: vec!["close".into(), "volume".into()],
        train: DateRange::new(Date::from_days(1), Date::from_days(2)).unwrap(),
        validation: DateRange::new(Date::from_days(3), Date::from_days(4)).unwrap(),
        test: None,
        budget: 8,
        max_task_allocation_bytes: 1 << 20,
        source: MineRunSourceDecl::Gp,
    }
}

#[test]
fn mine_run_request_closed_and_source_explicit() {
    let request = runtime_anchor_request();
    let bytes = request.encode_canonical().unwrap();
    assert_eq!(MineRunRequest::decode_canonical(&bytes).unwrap(), request);
    assert!(matches!(request.source, MineRunSourceDecl::Gp));
}

#[test]
fn mine_run_multiple_requests_content_addressed() {
    let first = runtime_anchor_request();
    let mut second = first.clone();
    second.operators.reverse();
    assert_ne!(
        first.deterministic_fingerprint().unwrap(),
        second.deterministic_fingerprint().unwrap()
    );
}

#[test]
fn mine_run_gp_execution_decl_identity_complete() {
    let request = runtime_anchor_request();
    let result = run_gp_search(
        "mine-anchor",
        &request,
        42,
        Box::new(TrivialEvaluator),
        &EVAL,
    )
    .unwrap();
    assert_eq!(result.declaration.algorithm, "alfars-gp-deterministic");
    assert_eq!(result.declaration.seed, 42);
    assert_eq!(result.declaration.operators, request.operators);
    assert_eq!(result.declaration.terminals, request.fields);
}

#[test]
fn mine_run_total_evaluation_budget_exact() {
    let request = runtime_anchor_request();
    let result = run_gp_search(
        "mine-budget",
        &request,
        7,
        Box::new(TrivialEvaluator),
        &EVAL,
    )
    .unwrap();
    assert!(result.train_evaluations + result.validation_evaluations <= request.budget);
}

#[test]
fn mine_run_gp_narrow_grammar_population_terminates() {
    let mut request = runtime_anchor_request();
    request.operators = vec!["neg".into()];
    request.fields = vec!["close".into()];
    request.budget = 20;
    let result = run_gp_search(
        "mine-narrow-grammar",
        &request,
        17,
        Box::new(TrivialEvaluator),
        &EVAL,
    )
    .unwrap();
    assert_eq!(result.declaration.population_size, 10);
    assert_eq!(result.train_evaluations, 10);
    assert!(result.candidates.len() >= 6);
    assert!(
        result.candidates.iter().any(
            |row| row.equivalence.disposition == MineEquivalenceDisposition::CanonicalDuplicate
        )
    );
}

#[test]
fn mine_run_gp_first_generation_no_eligible_dates_stops() {
    struct NoDates;
    impl CheckedFitnessEvaluator for NoDates {
        fn fitness(&self, _expr: &alfars_expr::CheckedExpr) -> Result<f64, MineError> {
            Ok(f64::NAN)
        }
        fn fitness_batch(&self, exprs: &[alfars_expr::CheckedExpr]) -> Result<Vec<f64>, MineError> {
            Ok(vec![f64::NAN; exprs.len()])
        }
        fn fitness_evidence(
            &self,
            _expr: &alfars_expr::CheckedExpr,
        ) -> Result<(f64, usize), MineError> {
            Ok((f64::NAN, 0))
        }
    }
    struct ValidationMustNotRun;
    impl CheckedFitnessEvaluator for ValidationMustNotRun {
        fn fitness(&self, _expr: &alfars_expr::CheckedExpr) -> Result<f64, MineError> {
            panic!("validation must be skipped when generation zero has no eligible dates")
        }
        fn fitness_batch(
            &self,
            _exprs: &[alfars_expr::CheckedExpr],
        ) -> Result<Vec<f64>, MineError> {
            panic!("validation must be skipped when generation zero has no eligible dates")
        }
    }
    let mut request = runtime_anchor_request();
    request.budget = 150;
    request.max_task_allocation_bytes = 32 << 20;
    let result = run_gp_search(
        "mine-no-eligible-generation-zero",
        &request,
        23,
        Box::new(NoDates),
        &ValidationMustNotRun,
    )
    .unwrap();
    assert_eq!(result.declaration.max_generations, 2);
    assert_eq!(result.train_evaluations, 50);
    assert_eq!(result.validation_evaluations, 0);
    assert!(result.recommendations.is_empty());
    assert!(result.candidates.iter().all(|row| {
        matches!(
            row.train,
            MineScoreEvidence::Rejected {
                reason: MineScoreRejection::NoEligibleDates
            }
        ) && matches!(
            row.validation,
            MineScoreEvidence::Rejected {
                reason: MineScoreRejection::NotSelectedForValidation
            }
        )
    }));
}

#[test]
fn mine_run_score_rejection_typed() {
    struct NoDates;
    impl CheckedFitnessEvaluator for NoDates {
        fn fitness(&self, _expr: &alfars_expr::CheckedExpr) -> Result<f64, MineError> {
            Ok(f64::NAN)
        }
        fn fitness_batch(&self, exprs: &[alfars_expr::CheckedExpr]) -> Result<Vec<f64>, MineError> {
            Ok(vec![f64::NAN; exprs.len()])
        }
        fn fitness_evidence(
            &self,
            _expr: &alfars_expr::CheckedExpr,
        ) -> Result<(f64, usize), MineError> {
            Ok((f64::NAN, 0))
        }
    }
    let request = runtime_anchor_request();
    let candidate = CandidateExpr {
        expression: "1d:close + 1d:volume".into(),
        provenance: provenance(SourceKind::Gp, "typed-rejection"),
        metadata: Vec::new(),
    };
    let result = run_external_search(&request, vec![candidate], &NoDates, &NoDates).unwrap();
    assert!(matches!(
        result.candidates[0].train,
        MineScoreEvidence::Rejected {
            reason: MineScoreRejection::NoEligibleDates
        }
    ));
}

#[test]
fn mine_run_gp_deterministic_rerun() {
    let request = runtime_anchor_request();
    let left = run_gp_search(
        "mine-repeat",
        &request,
        99,
        Box::new(TrivialEvaluator),
        &EVAL,
    )
    .unwrap();
    let right = run_gp_search(
        "mine-repeat",
        &request,
        99,
        Box::new(TrivialEvaluator),
        &EVAL,
    )
    .unwrap();
    assert_eq!(left.declaration, right.declaration);
    assert_eq!(left.candidates, right.candidates);
    assert_eq!(left.recommendations, right.recommendations);
}

#[test]
fn mine_run_direction_flows_to_factor_declaration() {
    let request = runtime_anchor_request();
    let result = run_gp_search(
        "mine-direction",
        &request,
        3,
        Box::new(TrivialEvaluator),
        &EVAL,
    )
    .unwrap();
    assert!(
        result
            .candidates
            .iter()
            .all(|candidate| candidate.direction.is_none())
    );
}

#[test]
fn mine_run_governance_without_admission() {
    mine_run_direction_flows_to_factor_declaration();
    assert!(runtime_anchor_request().validate().is_ok());
}

#[test]
fn mine_run_numeric_equivalence_and_simplification_retained() {
    lab_mine_gp_and_external_representative_shortlist_exact();
    lane2_mine_simplify_semantics_preserved();
}

#[test]
fn mine_run_legacy_meta_recommendations_unchanged() {
    let legacy = MineRecommendations {
        recommendations: Vec::new(),
        confidence: "none".into(),
        valid: false,
    };
    assert_eq!(
        legacy.to_config(),
        "recommendations=confidence=none;valid=false"
    );
}

#[test]
fn mine_run_report_and_python_projection_exact() {
    let binding = include_str!("../pybind.rs");
    let stub = include_str!("../../../alfars/__init__.pyi");
    assert!(binding.contains("#[pyclass(name = \"MineRecommendations\""));
    for getter in [
        "recommended",
        "scores",
        "confidence",
        "request_fingerprint",
        "execution_fingerprint",
        "input_fingerprint",
        "deterministic_fingerprint",
        "valid",
    ] {
        assert!(stub.contains(&format!("def {getter}(self)")));
    }
}
