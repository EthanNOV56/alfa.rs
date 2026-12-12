//! Production dual-control core (lab-surface §1.8/§1.9; algo lab-orchestration
//! A-15). refresh = decision plane (batch, persists RebalancePlan artifacts); paper_session =
//! execution plane (consumes the plan, T5 shared matching core); communication only via the plan/fills contracts, fault domains separated.
use std::collections::HashMap;

use crate::error::LabError;
use crate::legacy::task_graph::records::StoredPlanJson;
use alfars_audit::{AuditEventKind, AuditPayload, AuditSink, AuditSinkHandle};
use alfars_contracts::domain_ids::audit::ArchiveId;
use alfars_core::ids::{DataVersion, InstrumentId};
use alfars_core::time::{DateRange, FrozenClock, Timestamp};
use alfars_executor::account::AccountId;
use alfars_executor::cost::CostModelId;
use alfars_executor::legacy::matching::{
    ExecCtx, ExecSession, ExecSessionId, IdempotencyKey, MarketBar, MatchingDecl,
};
use alfars_executor::{Fill, FillStatus};
use alfars_portfolio::{PositionSemantics, PriceTiming, SemanticsKind, TargetPosition};

/// Plan artifact reference (opaque; frozen seam type, lab-surface §1.8).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PlanId(pub String);

impl PlanId {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Execution-plane session handle (lab-surface §1.8): consumes the persisted plan; bars are
/// injected via inject_bars (I-30 data-version binding); fills run through the T5 shared core (I-40 same source).
///
/// Execution channel of a PaperSession (cr-052): bar (inject_bars, cr-045)
/// or tick stream (inject_stream). The mode decides which `run()` branch
/// executes; a second injection (either channel) sets `channel_conflict`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PaperExecMode {
    Bar,
    Tick,
}

pub struct PaperSession {
    session_id: ExecSessionId,
    plan_id: PlanId,
    plan: StoredPlanJson,
    window: DateRange,
    exec: ExecSession,
    injected_version: Option<DataVersion>,
    fills: Vec<Fill>,
    audit_ids: Vec<ArchiveId>,
    audit: AuditSinkHandle,
    closed: bool,
    // cr-052 tick mode state.
    exec_mode: Option<PaperExecMode>,
    channel_conflict: bool,
    tick_stream: Option<alfars_data::FeedStream>,
    tick_decl: Option<MatchingDecl>,
    tick_ran: bool,
}

impl PaperSession {
    pub fn new(
        session_id: ExecSessionId,
        plan_id: PlanId,
        plan: StoredPlanJson,
        window: DateRange,
        capital: f64,
        audit: AuditSinkHandle,
    ) -> Self {
        let at = Timestamp::from_micros(plan.at);
        let exec = ExecSession::new(
            AccountId(0),
            MatchingDecl::default_bar(),
            CostModelId(0),
            &FrozenClock::new(at),
        );
        exec.account.seed_cash(capital);
        Self {
            session_id,
            plan_id,
            plan,
            window,
            exec,
            injected_version: None,
            fills: Vec::new(),
            audit_ids: Vec::new(),
            audit,
            closed: false,
            exec_mode: None,
            channel_conflict: false,
            tick_stream: None,
            tick_decl: None,
            tick_ran: false,
        }
    }

    /// Bar supply channel (cr-045 F-6c/I-30): the lab/caller constructs MarketBar
    /// from real tick slices and injects them; run() verifies data_version == plan.data_version first.
    /// Consumers = cr-045 paper tests + cr-046 lib bindings.
    pub fn inject_bars(
        &mut self,
        data_version: DataVersion,
        bars: HashMap<InstrumentId, MarketBar>,
    ) {
        if self.exec_mode.is_some() {
            self.channel_conflict = true; // cr-052: re-injection/mixing (F-1)
        }
        self.exec_mode = Some(PaperExecMode::Bar);
        self.injected_version = Some(data_version);
        self.exec.inject_bars(bars);
    }

    /// Tick execution-mode injection (cr-052): the replay stream plus the
    /// explicitly carried matching declaration (I-27 — no implicit
    /// defaults). Version binding is checked in run() (I-30, same single
    /// checkpoint as inject_bars); mixing with inject_bars or re-injection
    /// sets the conflict flag and run() fails hard.
    pub fn inject_stream(
        &mut self,
        data_version: DataVersion,
        stream: alfars_data::FeedStream,
        decl: MatchingDecl,
    ) {
        if self.exec_mode.is_some() {
            self.channel_conflict = true;
        }
        self.exec_mode = Some(PaperExecMode::Tick);
        self.injected_version = Some(data_version);
        self.tick_stream = Some(stream);
        self.tick_decl = Some(decl);
    }

    fn targets(&self) -> Vec<TargetPosition> {
        self.plan
            .targets
            .iter()
            .map(|t| {
                TargetPosition::new(
                    InstrumentId::new(t.instrument),
                    t.quantity,
                    PositionSemantics {
                        kind: SemanticsKind::Weight,
                        price_timing: PriceTiming::PrevClose,
                    },
                    Timestamp::from_micros(t.at),
                    t.value,
                )
            })
            .collect()
    }

    pub fn run(&mut self) -> Result<(), LabError> {
        if self.closed {
            return Err(LabError::Internal("paper session already closed".into()));
        }
        // cr-052 F-1: single injection channel, single checkpoint (here,
        // same as the I-30 version check) — mixed or repeated injection is
        // a hard error, never a silent merge.
        if self.channel_conflict {
            return Err(LabError::Internal(
                "paper inject channel conflict (bar/stream mixed or re-injected)".into(),
            ));
        }
        if self.exec_mode.is_none() {
            return Err(LabError::Internal(
                "paper not injected (inject_bars/inject_stream before run)".into(),
            ));
        }
        // I-30: injected data must carry the plan data version (both
        // channels, same obligation).
        match &self.injected_version {
            Some(v) if v.fingerprint == self.plan.data_version => {}
            Some(_) => {
                return Err(LabError::Internal(
                    "paper data version mismatch (lab I-30)".into(),
                ));
            }
            None => {
                return Err(LabError::Internal(
                    "paper data not injected (inject before run)".into(),
                ));
            }
        }
        let at = Timestamp::from_micros(self.plan.at);
        // window is the declared execution window (lab-surface §1.8): the plan timestamp must
        // fall inside it (consumes temporal duration_since; DEBT-040 write-off point).
        let window_start =
            Timestamp::from_micros(u64::from(self.window.start().days()) * 86_400_000_000);
        let window_end =
            Timestamp::from_micros(u64::from(self.window.end().days()) * 86_400_000_000);
        if at < window_start
            || at.duration_since(window_end) > alfars_core::time::Duration::from_micros(0)
        {
            return Err(LabError::Internal(
                "plan at outside paper session window (lab I-21 family)".into(),
            ));
        }
        let targets = self.targets();
        let ctx = ExecCtx {
            session: self.exec.clone(),
            at,
            decision_id: alfars_executor::DecisionId(0),
            idempotency_key: IdempotencyKey::new(format!("paper:{}", self.plan_id.as_str())),
            zone: alfars_data::ZoneBasis::Utc,
        };
        let fills = match self.exec_mode {
            Some(PaperExecMode::Tick) => {
                // cr-052 F-5: single-shot — the replay stream is a
                // single-pass cursor (match_tick peek/pop does not rewind);
                // a second run must fail hard, not silently return empty.
                if self.tick_ran {
                    return Err(LabError::Internal(
                        "tick paper run is single-shot (cr-052: create a new session to re-run)"
                            .into(),
                    ));
                }
                self.tick_ran = true;
                let stream = self.tick_stream.take().ok_or_else(|| {
                    LabError::Internal("tick stream missing after injection".into())
                })?;
                let decl = self.tick_decl.clone().ok_or_else(|| {
                    LabError::Internal("tick matching decl missing after injection".into())
                })?;
                let mut engine = alfars_executor::legacy::matching::MatchEngine::new(decl);
                // Execution watermark = end of the plan window (the plan's
                // decision instant is window start; the session executes
                // over the whole window, cr-052 I-42).
                let tick_ctx = ExecCtx {
                    session: ctx.session.clone(),
                    at: Timestamp::from_micros(
                        (u64::from(self.window.end().days()) + 1) * 86_400_000_000,
                    ),
                    decision_id: ctx.decision_id,
                    idempotency_key: ctx.idempotency_key.clone(),
                    zone: ctx.zone.clone(),
                };
                let report = engine.match_point(
                    &alfars_executor::legacy::matching::MatchInput::Tick(
                        alfars_executor::legacy::matching::TickFeedView { stream },
                    ),
                    &tick_ctx,
                    &targets,
                );
                // Wiring/timebase hard failures (zone, unknown market) must
                // not pass silently; order-level rejects (limit boards)
                // stay in the report.
                if let Some(r) = report
                    .rejects
                    .iter()
                    .find(|r| matches!(r, alfars_executor::RejectReason::Venue(_)))
                {
                    return Err(LabError::Internal(format!(
                        "tick match hard failure: {r:?}"
                    )));
                }
                report.fills
            }
            _ => {
                let report = self
                    .exec
                    .execute(&targets, &ctx)
                    .map_err(|e| LabError::Internal(format!("paper execute failed: {e:?}")))?;
                report.fills
            }
        };
        self.fills.extend(
            fills
                .into_iter()
                .filter(|f| matches!(f.status, FillStatus::Filled | FillStatus::Partial { .. }))
                .collect::<Vec<_>>(),
        );
        self.audit
            .append(
                &AuditEventKind::ParamChange,
                "lab",
                &AuditPayload::Other(format!(
                    "paper:run:{}:{}:{}",
                    self.plan_id.as_str(),
                    self.fills.len(),
                    at.0
                )),
            )
            .map_err(|e| LabError::Internal(format!("audit append failed: {e}")))?;
        Ok(())
    }

    pub fn fills(&self) -> Vec<Fill> {
        self.fills.clone()
    }

    pub fn close(mut self) -> PaperReport {
        let _ = self.audit.append(
            &AuditEventKind::ParamChange,
            "lab",
            &AuditPayload::Other(format!("paper:close:{}", self.plan_id.as_str())),
        );
        self.closed = true;
        PaperReport {
            session_id: self.session_id,
            plan_id: self.plan_id,
            fills: self.fills,
            nav: self.exec.account.snapshot().nav,
            audit_ids: self.audit_ids,
            at: Timestamp::from_micros(self.plan.at),
        }
    }
}

/// Execution-plane report (lab-surface §1.8; session_id finalized as ExecSessionId, cr-045).
#[derive(Debug, Clone, PartialEq)]
pub struct PaperReport {
    pub session_id: ExecSessionId,
    pub plan_id: PlanId,
    pub fills: Vec<Fill>,
    /// cr-046 F-5: terminal NAV (source of ExecutionSnapshot.nav; T5 core account state).
    pub nav: f64,
    pub audit_ids: Vec<ArchiveId>,
    pub at: Timestamp,
}

#[cfg(test)]
mod lane5_tests {
    use super::*;
    use crate::legacy::execution_legacy::LegacyLabExecutionExt;
    use crate::legacy::local_mine_legacy::mine_phase;
    use crate::legacy::task_graph::lab_methods::{
        LegacyLabTaskGraphExt, Report, factor_registry_ref,
    };
    use crate::legacy::task_graph::records;
    use crate::legacy::task_graph::scheduler::{
        ErrorClass, RetryPolicy, TaskGraph, TaskId, TaskKind, TaskSpec,
    };
    use crate::session::AlfarsLab;
    use alfars_audit::{AuditEngine, AuditQuery, SignerHandle};
    use alfars_core::ids::{DataVersion, DatasetHandle, SchemaVersion, StorageHandle};
    use alfars_core::time::TradingDate;
    use alfars_core::time::{Date, DateRange, FrozenClock};
    use alfars_data::DataPool;
    use alfars_persistence::{Checkpoint, PersistenceStore};

    fn ingest_replay_to_pool(
        feed: &alfars_data::Feed,
        dataset: &alfars_core::ids::DatasetHandle,
        window: DateRange,
        ctx: &alfars_core::time::PseudoProdCtx,
    ) -> Result<(DataPool, alfars_core::ids::DataVersion), LabError> {
        let version = feed.archive_current_version(dataset).ok_or_else(|| {
            LabError::Internal(format!("no event archive for {dataset:?} (sync first)"))
        })?;
        let stream = feed
            .replay(
                &alfars_core::time::VisibilityCtx::PseudoProd(*ctx),
                dataset,
                window,
            )
            .map_err(|e| LabError::Internal(format!("replay failed: {e:?}")))?;
        let pool = DataPool::new(version.clone());
        let mut any = false;
        while let Some(ev) = stream.pop() {
            let alfars_data::FeedEvent::Trade { tick, .. } = ev else {
                continue;
            };
            if tick.at.micros() > ctx.water().micros() {
                break;
            }
            let day_civil = tick
                .at
                .date_in(alfars_core::time::MarketTz::Utc)
                .map_err(|e| LabError::Internal(format!("invalid trade timestamp: {e}")))?;
            let day = alfars_core::time::TradingDate::from(day_civil);
            pool.insert(
                tick.instrument,
                day,
                tick.price / alfars_executor::legacy::matching::TICK_SCALE as f64,
            )
            .map_err(|e| LabError::Internal(format!("data pool insert failed: {e:?}")))?;
            any = true;
        }
        if !any {
            return Err(LabError::Internal(
                "empty stream: no prints within the water level (fail-closed)".into(),
            ));
        }
        Ok((pool, version))
    }

    fn new_lab() -> AlfarsLab {
        let clock = Box::new(FrozenClock::new(Timestamp::from_micros(1_000_000)));
        let audit = AuditEngine::new(clock.as_ref(), SignerHandle::new(), StorageHandle::new(1));
        AlfarsLab::new(
            clock,
            PersistenceStore::new(StorageHandle::new(1), "paper-test".into()),
            audit,
        )
    }

    fn configure(lab: &mut AlfarsLab) {
        // cr-055: the u64::MAX cutoff form is retired — the epoch cutoff
        // adjudicates the research boundary (here: the window start, so the
        // paper window is the PP/P reserve); the PP lane's water comes from
        // the lane-entry PseudoProdCtx.
        lab.set_cutoff(Timestamp::from_civil_utc(1970, 1, 2, 0, 0, 0, 0).unwrap())
            .unwrap();
        lab.set_data_range(
            DateRange::new(
                Date::from_civil(1970, 1, 2).unwrap(),
                Date::from_civil(1970, 1, 4).unwrap(),
            )
            .unwrap(),
        )
        .unwrap();
        lab.set_capital(1_000_000.0);
        let pool = DataPool::new(DataVersion {
            dataset: DatasetHandle::new(1),
            schema: SchemaVersion { major: 1, minor: 0 },
            fingerprint: "paper-v1".into(),
            created_at: Timestamp::from_micros(0),
            supersedes: None,
        });
        pool.insert(InstrumentId::new(1), TradingDate::from_days(1), 10.0)
            .unwrap();
        pool.insert(InstrumentId::new(1), TradingDate::from_days(2), 10.5)
            .unwrap();
        lab.bind_data_pool(pool);
    }

    fn book_spec(id: &str) -> TaskSpec {
        let objective = r#"{"form":"mean_variance","params":[{"key":"risk_aversion","semantics":"risk aversion","value":1.0,"range":[0.0,10.0],"calibration_basis":null,"class":"strategy"}]}"#;
        let ladder = r#"{"steps":[{"category":"position_cap","upper_limit":1.0,"requires_approval":false}],"max_levels":1}"#;
        let solver = r#"{"tolerance":1e-8,"max_iterations":100,"covariance_treatment":"shared","regularization":{"l1":0.0,"l2":0.0}}"#;
        let constraints = r#"{"sources":[],"long_only":true,"market_neutral":false,"full_investment":true,"leverage_limit":null,"max_assets":null,"min_position":null,"max_position":null,"group_constraints":[],"factor_exposure_constraints":[],"turnover_limit":null,"cash_buffer":null,"maintenance_margin":null}"#;
        let signals = r#"{"rows":[1],"instruments":[1],"values":[1.0]}"#;
        let cov = r#"{"model":1,"at":0,"matrix":[1.0],"version":"v1"}"#;
        let mapping =
            r#"{"shape":{"Linear":{"slope":1.0,"intercept":0.0}},"clip":null,"sign":"AsIs"}"#;
        TaskSpec {
            id: TaskId::new(id),
            kind: TaskKind::BookRun,
            inputs: vec![
                "[1]".to_string(),
                signals.into(),
                objective.into(),
                ladder.into(),
                solver.into(),
                constraints.into(),
                cov.into(),
                "v1".into(),
                mapping.into(),
            ],
            outputs: vec![],
            retry: RetryPolicy {
                error_class: ErrorClass::NonRetryable,
                max_attempts: 0,
                backoff: alfars_core::time::Duration::from_micros(0),
            },
            depends_on: vec![],
        }
    }

    fn seed_book(lab: &mut AlfarsLab) -> String {
        seed_book_for(lab, 1)
    }

    /// cr-052: variant with an explicit asset id — the streaming-chain
    /// smoke seeds the book with the real instrument id (stable hash of
    /// the symbol) so plan targets match the replayed events.
    fn seed_book_for(lab: &mut AlfarsLab, asset: u64) -> String {
        let graph = TaskGraph {
            tasks: vec![book_spec("book1")],
            edges: vec![],
            version: "v1".into(),
            concurrency_rules: vec![],
        };
        let id = lab.submit(&graph).unwrap();
        let fp = match lab.result(&id).unwrap() {
            Report::Book(b) => b.fingerprint,
            other => panic!("expected Book, got {other:?}"),
        };
        // Consumption payload = 0.5 weight (real BookRun w=1 is fully invested with no fee-position
        // reserve, same as the T5 e2e; refresh consumes artifact weights, BookRun genuinely validates the book pipeline).
        let weights_json = serde_json::to_string(&vec![vec![0.5f64]]).unwrap();
        let book_artifact = serde_json::json!({
            "format_version": "v1",
            "fingerprint": fp,
            "rebalance_dates": [1],
            "assets": [asset],
            "source": "test",
            "weights_artifact": mine_phase::simple_hash(&weights_json).to_string(),
            "weights": [[0.5]],
        })
        .to_string();
        lab.checkpoint_store()
            .save(
                &Checkpoint::new(format!(
                    "lab.book.{}",
                    &book_artifact_json_fingerprint(&book_artifact)
                )),
                book_artifact.as_bytes(),
            )
            .unwrap();
        let fp = book_artifact_json_fingerprint(&book_artifact);
        // Simulated Portfolio assembly (single-book identity, cr-042): persist the portfolio record
        // for refresh consumption (the real task chain = PortfolioConfig -> BookRun portfolio
        // mode; cr-046 lib wiring follows the same path).
        let rec = records::PortfolioRecord {
            book_fingerprint: fp.clone(),
            snapshot_hash: mine_phase::simple_hash(&fp).to_string(),
            format_version: "v1".into(),
            at: 0,
        };
        let json = serde_json::to_vec(&rec).unwrap();
        lab.checkpoint_store()
            .save(&Checkpoint::new(format!("lab.portfolio.{fp}")), &json)
            .unwrap();
        fp
    }

    fn book_artifact_json_fingerprint(artifact: &str) -> String {
        let v: serde_json::Value = serde_json::from_str(artifact).unwrap();
        v["fingerprint"].as_str().unwrap().to_string()
    }

    fn window() -> DateRange {
        DateRange::new(
            Date::from_civil(1970, 1, 2).unwrap(),
            Date::from_civil(1970, 1, 2).unwrap(),
        )
        .unwrap()
    }

    #[test]
    fn lane5_paper_refresh_failure_no_partial_plan() {
        // lab I-29: refresh failure produces no new plan (no partial persistence).
        let mut lab = new_lab();
        configure(&mut lab);
        // Portfolio not persisted (did not go through BookRun) -> refresh fails; no plan key exists.
        let err = lab.refresh("missing-portfolio", window());
        assert!(err.is_err(), "refresh must fail without a stored portfolio");
        let bytes = lab
            .checkpoint_store()
            .load(&Checkpoint::new("lab.plan.plan-1"));
        assert!(bytes.is_err(), "no half-written plan may be persisted");
        // An unbound data_pool fails the same way and produces no plan.
        let mut lab2 = new_lab();
        // cr-055: real epoch cutoff at the window start (u64::MAX retired).
        lab2.set_cutoff(Timestamp::from_civil_utc(1970, 1, 2, 0, 0, 0, 0).unwrap())
            .unwrap();
        lab2.set_data_range(window()).unwrap();
        lab2.set_capital(1.0);
        let err2 = lab2.refresh("x", window());
        assert!(err2.is_err());
    }

    #[test]
    fn lane5_paper_data_version_bound() {
        // lab I-30: inject_bars data_version must == plan.data_version.
        let mut lab = new_lab();
        configure(&mut lab);
        let fp = seed_book(&mut lab);
        let plan_id = lab.refresh(&fp, window()).unwrap();
        let mut session = lab.paper_session(plan_id.as_str(), window()).unwrap();
        let wrong = DataVersion {
            dataset: DatasetHandle::new(1),
            schema: SchemaVersion { major: 1, minor: 0 },
            fingerprint: "wrong-version".into(),
            created_at: Timestamp::from_micros(0),
            supersedes: None,
        };
        session.inject_bars(
            wrong,
            HashMap::from([(
                InstrumentId::new(1),
                MarketBar {
                    price: 10.0,
                    volume: 1e9,
                },
            )]),
        );
        assert!(session.run().is_err(), "version mismatch must reject");
        // Correct version -> run succeeds and produces fills.
        let mut session2 = lab.paper_session(plan_id.as_str(), window()).unwrap();
        let right = DataVersion {
            dataset: DatasetHandle::new(1),
            schema: SchemaVersion { major: 1, minor: 0 },
            fingerprint: "paper-v1".into(),
            created_at: Timestamp::from_micros(0),
            supersedes: None,
        };
        session2.inject_bars(
            right,
            HashMap::from([(
                InstrumentId::new(1),
                MarketBar {
                    price: 10.0,
                    volume: 1e9,
                },
            )]),
        );
        session2.run().unwrap();
        assert!(!session2.fills().is_empty());
    }

    #[test]
    fn lab_paper_audit_trace() {
        // lab I-20: fills/audit complete; paper run/close leaves a trail.
        let mut lab = new_lab();
        configure(&mut lab);
        let fp = seed_book(&mut lab);
        let plan_id = lab.refresh(&fp, window()).unwrap();
        let mut session = lab.paper_session(plan_id.as_str(), window()).unwrap();
        let right = DataVersion {
            dataset: DatasetHandle::new(1),
            schema: SchemaVersion { major: 1, minor: 0 },
            fingerprint: "paper-v1".into(),
            created_at: Timestamp::from_micros(0),
            supersedes: None,
        };
        session.inject_bars(
            right,
            HashMap::from([(
                InstrumentId::new(1),
                MarketBar {
                    price: 10.0,
                    volume: 1e9,
                },
            )]),
        );
        session.run().unwrap();
        let report = session.close();
        assert_eq!(report.plan_id, plan_id);
        assert!(!report.fills.is_empty());
        let query = AuditQuery {
            period: None,
            kinds: vec![alfars_audit::AuditEventKind::ParamChange],
            actor: Some("lab".into()),
            subject: None,
            archive_id: None,
            limit: None,
        };
        let events = lab.audit_engine().query(&query);
        assert!(
            events
                .events
                .iter()
                .any(|e| matches!(&e.payload, alfars_audit::AuditPayload::Other(s) if s.contains("paper:run:"))),
            "paper run must leave an audit trace"
        );
        assert!(
            events
                .events
                .iter()
                .any(|e| matches!(&e.payload, alfars_audit::AuditPayload::Other(s) if s.contains("paper:close:"))),
            "paper close must leave an audit trace"
        );
    }

    #[test]
    fn lab_paper_refresh_independent() {
        // lab I-18: refresh never calls research-side entries — no new factors in the registry, no research tasks in audit.
        let mut lab = new_lab();
        configure(&mut lab);
        let registered_before = factor_registry_ref(&lab).map_or(0, |r| r.list().len());
        let fp = seed_book(&mut lab);
        let plan_id = lab.refresh(&fp, window()).unwrap();
        assert_eq!(
            factor_registry_ref(&lab).map_or(0, |r| r.list().len()),
            registered_before
        );
        let query = AuditQuery {
            period: None,
            kinds: vec![alfars_audit::AuditEventKind::ParamChange],
            actor: Some("lab".into()),
            subject: None,
            archive_id: None,
            limit: None,
        };
        let events = lab.audit_engine().query(&query);
        assert!(
            events
                .events
                .iter()
                .any(|e| matches!(&e.payload, alfars_audit::AuditPayload::Other(s) if s.contains("refresh:ok:"))),
            "refresh must record its own ritual"
        );
        assert_eq!(plan_id.as_str().starts_with("plan-"), true);
    }

    #[test]
    fn lab_book_promotion_ritual() {
        // lab I-19: research artifacts reach production only through the persistence channel (BookRun artifacts); without persistence, reject.
        let mut lab = new_lab();
        configure(&mut lab);
        let err = lab.refresh("not-a-real-portfolio", window());
        assert!(err.is_err(), "refresh without a promoted book must fail");
    }

    #[test]
    fn lab_plan_swap_only_at_boundary() {
        // lab I-22: the session is pinned to the consumed plan; run is forbidden after close (switching only at boundaries).
        let mut lab = new_lab();
        configure(&mut lab);
        let fp = seed_book(&mut lab);
        let plan_id = lab.refresh(&fp, window()).unwrap();
        let mut session = lab.paper_session(plan_id.as_str(), window()).unwrap();
        let right = DataVersion {
            dataset: DatasetHandle::new(1),
            schema: SchemaVersion { major: 1, minor: 0 },
            fingerprint: "paper-v1".into(),
            created_at: Timestamp::from_micros(0),
            supersedes: None,
        };
        session.inject_bars(
            right.clone(),
            HashMap::from([(
                InstrumentId::new(1),
                MarketBar {
                    price: 10.0,
                    volume: 1e9,
                },
            )]),
        );
        session.run().unwrap();
        let report = session.close();
        let fills_len = report.fills.len();
        // A new session consumes the same plan (boundary switch); the old session is closed.
        let mut second = lab.paper_session(plan_id.as_str(), window()).unwrap();
        second.inject_bars(
            right,
            HashMap::from([(
                InstrumentId::new(1),
                MarketBar {
                    price: 10.0,
                    volume: 1e9,
                },
            )]),
        );
        second.run().unwrap();
        assert_eq!(
            second.fills().len(),
            fills_len,
            "same plan replays deterministically"
        );
    }

    #[test]
    #[ignore = "requires local tick data"]
    fn lane5_paper_smoke_real_tick() {
        // cr-052: real chain — register/sync/replay/ingest/refresh/paper
        // tick/reconcile (the manual parquet row reader is retired; the
        // full data discipline — layout contract, gateway, archive — is
        // inside the pseudo-prod smoke now).
        // cr-057beta batch 6: hard-fail gate (cr-057alpha T-6 discipline) —
        // a missing real root panics naming the anchor + the data source.
        let root = alfars_data::testkit::require_tick_root("lane5_paper_smoke_real_tick");
        let root = root.to_str().expect("tick root is utf-8");
        let day = Date::from_civil(2025, 12, 31).unwrap();
        let win = DateRange::new(day, day).unwrap();
        let mut fx = alfars_data::testkit::tick_feed(root, "600731.SH");
        // cr-057beta: sync carries the Pool (row face); the tick face does
        // not load rows — the pool is signature plumbing (built off the
        // feed's own archive; a fresh registry carries no composites).
        let fx_archive = fx.feed.archive_arc().expect("tick fixture archive");
        let fx_reg = alfars_data::DatasetRegistry::new();
        let fx_master = alfars_data::Master::new(&fx_archive, &fx_reg);
        let fx_pool = alfars_data::Pool::new(fx_archive.clone(), &fx_master, &fx_reg);
        fx.feed
            .sync(
                &fx_pool,
                &fx.source,
                &fx.dataset,
                alfars_data::SyncMode::FullBaseline,
                Some(win),
            )
            .expect("sync");
        let mut lab = new_lab();
        // cr-055: epoch cutoff at the replay day start (u64::MAX retired) —
        // the pseudo-prod water is carried by the lane-entry ctx below.
        lab.set_cutoff(
            alfars_core::time::Timestamp::from_civil_utc(2025, 12, 31, 0, 0, 0, 0).unwrap(),
        )
        .unwrap();
        lab.set_data_range(win).unwrap();
        lab.set_capital(1_000_000.0);
        let day_end = alfars_core::time::Timestamp::from_civil_utc(2026, 1, 1, 0, 0, 0, 0).unwrap();
        let ctx = lab.enter_pseudo_prod(day_end);
        let (pool, dv) = ingest_replay_to_pool(&fx.feed, &fx.dataset, win, &ctx).expect("ingest");
        lab.bind_data_pool(pool);
        let fp = seed_book_for(&mut lab, fx.instrument.0);
        let plan_id = lab.refresh(&fp, win).unwrap();
        let mut session = lab.paper_session(plan_id.as_str(), win).unwrap();
        let stream = fx
            .feed
            .replay(
                &alfars_core::time::VisibilityCtx::PseudoProd(ctx),
                &fx.dataset,
                win,
            )
            .expect("replay");
        let mut decl = MatchingDecl::default_bar();
        decl.mode = alfars_executor::legacy::matching::MatchMode::TickLob;
        decl.sessions = alfars_executor::legacy::matching::SessionDecl {
            market: "CN".to_string(),
            continuous: vec![
                (
                    alfars_executor::legacy::matching::LocalTimeOfDay::from_hms(9, 30, 0),
                    alfars_executor::legacy::matching::LocalTimeOfDay::from_hms(11, 30, 0),
                ),
                (
                    alfars_executor::legacy::matching::LocalTimeOfDay::from_hms(13, 0, 0),
                    alfars_executor::legacy::matching::LocalTimeOfDay::from_hms(14, 57, 0),
                ),
            ],
        };
        session.inject_stream(dv, stream, decl);
        session.run().unwrap();
        let fills = session.fills();
        assert!(!fills.is_empty(), "real tick paper run must fill");
        let bytes = lab
            .checkpoint_store()
            .load(&Checkpoint::new(format!("lab.plan.{}", plan_id.as_str())))
            .unwrap();
        let plan_json = String::from_utf8(bytes).unwrap();
        let fills_json = serde_json::to_string(&fills).unwrap();
        let rec_spec = TaskSpec {
            id: TaskId::new("rec1"),
            kind: TaskKind::ReconcileRun,
            inputs: vec![plan_json, fills_json],
            outputs: vec![],
            retry: RetryPolicy {
                error_class: ErrorClass::NonRetryable,
                max_attempts: 0,
                backoff: alfars_core::time::Duration::from_micros(0),
            },
            depends_on: vec![],
        };
        let gid = lab
            .submit(&TaskGraph {
                tasks: vec![rec_spec],
                edges: vec![],
                version: "v1".into(),
                concurrency_rules: vec![],
            })
            .unwrap();
        let report = match lab.result(&gid).unwrap() {
            Report::Reconcile(r) => r,
            other => panic!("expected Reconcile, got {other:?}"),
        };
        assert!(
            report.fill_rate.is_finite() && (0.0..=1.0).contains(&report.fill_rate),
            "fill_rate {}",
            report.fill_rate
        );
        assert!(report.slippage_bps.is_finite());
        assert!(report.deviation.is_finite());
        assert_eq!(report.format_version, "v1");
    }

    // ------------------------------------------------------------------
    // cr-052 T6: streaming consumption boundary tests
    // ------------------------------------------------------------------

    /// Real chain up to (and excluding) paper_session creation. Returns
    /// the data-face fixture, the lab, the plan id, the archive version
    /// (single source), and the pseudo-prod lane ctx (cr-055: water = day
    /// end, so the full replay day is visible to the session supply).
    /// Shared real-tick chain fixture. cr-057beta batch 6: hard-fail — a
    /// missing real root panics naming the anchor + the data source (no
    /// skip form), so the old Option form is retired; callers destructure
    /// directly.
    fn real_tick_chain() -> (
        alfars_data::testkit::TickFeedFixture,
        AlfarsLab,
        PlanId,
        DataVersion,
        DateRange,
        alfars_core::time::PseudoProdCtx,
    ) {
        let root = alfars_data::testkit::require_tick_root(
            "real_tick_chain (lane6 paper real-tick anchors)",
        );
        let root = root.to_str().expect("tick root is utf-8");
        let day = Date::from_civil(2025, 12, 31).unwrap();
        let win = DateRange::new(day, day).unwrap();
        let mut fx = alfars_data::testkit::tick_feed(root, "600731.SH");
        // cr-057beta: sync carries the Pool (row face); the tick face does
        // not load rows — the pool is signature plumbing (built off the
        // feed's own archive; a fresh registry carries no composites).
        let fx_archive = fx.feed.archive_arc().expect("tick fixture archive");
        let fx_reg = alfars_data::DatasetRegistry::new();
        let fx_master = alfars_data::Master::new(&fx_archive, &fx_reg);
        let fx_pool = alfars_data::Pool::new(fx_archive.clone(), &fx_master, &fx_reg);
        fx.feed
            .sync(
                &fx_pool,
                &fx.source,
                &fx.dataset,
                alfars_data::SyncMode::FullBaseline,
                Some(win),
            )
            .expect("sync");
        let mut lab = new_lab();
        // cr-055: epoch cutoff at the replay day start (u64::MAX retired) —
        // the pseudo-prod water is carried by the lane-entry ctx.
        lab.set_cutoff(
            alfars_core::time::Timestamp::from_civil_utc(2025, 12, 31, 0, 0, 0, 0).unwrap(),
        )
        .unwrap();
        lab.set_data_range(win).unwrap();
        lab.set_capital(1_000_000.0);
        let day_end = alfars_core::time::Timestamp::from_civil_utc(2026, 1, 1, 0, 0, 0, 0).unwrap();
        let ctx = lab.enter_pseudo_prod(day_end);
        let (pool, dv) = ingest_replay_to_pool(&fx.feed, &fx.dataset, win, &ctx).expect("ingest");
        lab.bind_data_pool(pool);
        let fp = seed_book_for(&mut lab, fx.instrument.0);
        let plan_id = lab.refresh(&fp, win).unwrap();
        (fx, lab, plan_id, dv, win, ctx)
    }

    fn tick_decl() -> MatchingDecl {
        let mut d = MatchingDecl::default_bar();
        d.mode = alfars_executor::legacy::matching::MatchMode::TickLob;
        d
    }

    #[test]
    #[ignore = "requires local tick data"]
    fn lane6_streaming_ingest_watermark() {
        // lab I-42: only events at <= cutoff feed the reference price.
        // Hand-locked (pyarrow): 600731.SH 2025-12-31 last print before
        // 11:00 local = 67400 ticks = 6.74 CNY; day last = 6.77 CNY.
        // cr-057beta batch 6: hard-fail gate (no skip form).
        let root = alfars_data::testkit::require_tick_root("lane6_streaming_ingest_watermark");
        let root = root.to_str().expect("tick root is utf-8");
        let day = Date::from_civil(2025, 12, 31).unwrap();
        let win = DateRange::new(day, day).unwrap();
        let mut fx = alfars_data::testkit::tick_feed(root, "600731.SH");
        // cr-057beta: sync carries the Pool (row face); the tick face does
        // not load rows — the pool is signature plumbing (built off the
        // feed's own archive; a fresh registry carries no composites).
        let fx_archive = fx.feed.archive_arc().expect("tick fixture archive");
        let fx_reg = alfars_data::DatasetRegistry::new();
        let fx_master = alfars_data::Master::new(&fx_archive, &fx_reg);
        let fx_pool = alfars_data::Pool::new(fx_archive.clone(), &fx_master, &fx_reg);
        fx.feed
            .sync(
                &fx_pool,
                &fx.source,
                &fx.dataset,
                alfars_data::SyncMode::FullBaseline,
                Some(win),
            )
            .expect("sync");
        let lab = new_lab();
        // 11:00 local = 03:00 UTC — the pseudo-prod water (lane-entry ctx).
        let water = alfars_core::time::Timestamp::from_civil_utc(2025, 12, 31, 3, 0, 0, 0).unwrap();
        let ctx = lab.enter_pseudo_prod(water);
        // cr-057: the water's own day row is not visible, so this branch
        // migrates from the day-row face (`DataPool::prices`) to the
        // moment-level event face (capability-preserving move, not a
        // deletion): the last print <= water still yields 6.74.
        let stream = fx
            .feed
            .replay(
                &alfars_core::time::VisibilityCtx::PseudoProd(ctx),
                &fx.dataset,
                win,
            )
            .expect("replay");
        let mut events = Vec::new();
        while let Some(ev) = stream.pop() {
            events.push(ev);
        }
        let archive = std::sync::Arc::new(alfars_data::Archive::new(&alfars_data::Store::new()));
        let reg = alfars_data::DatasetRegistry::new();
        let master = alfars_data::Master::new(&archive, &reg);
        let pool = alfars_data::Pool::new(archive.clone(), &master, &reg);
        pool.insert_events(fx.dataset, vec![(fx.instrument, events)]);
        let view = pool
            .event_view(
                &alfars_core::time::VisibilityCtx::PseudoProd(ctx),
                &fx.dataset,
                &[fx.instrument],
                alfars_core::time::Duration::from_micros(86_400_000_000),
                water,
                Some(alfars_data::EventFilter::ByType(
                    alfars_data::FeedEventKind::Trade,
                )),
            )
            .expect("event_view");
        let last = view.events[0]
            .1
            .last()
            .expect("prints within the water (fail-closed)");
        let alfars_data::FeedEvent::Trade { tick, .. } = last else {
            panic!("trade filter yields trades only");
        };
        assert_eq!(
            tick.price / alfars_executor::legacy::matching::TICK_SCALE as f64,
            6.74,
            "event face: last print <= water still yields the 11:00 print"
        );
        let day_end = alfars_core::time::Timestamp::from_civil_utc(2026, 1, 1, 0, 0, 0, 0).unwrap();
        let ctx2 = lab.enter_pseudo_prod(day_end);
        let (pool2, _) =
            ingest_replay_to_pool(&fx.feed, &fx.dataset, win, &ctx2).expect("ingest full day");
        let view2 = pool2
            .prices(
                &alfars_core::time::VisibilityCtx::PseudoProd(ctx2),
                &[fx.instrument],
                win,
            )
            .expect("prices");
        assert_eq!(view2.prices[0], 6.77, "full day closes at the last print");
    }

    #[test]
    #[ignore = "requires local tick data"]
    fn lane6_paper_tick_window_isolation() {
        // Window outside the archived day -> empty archive -> ingest fails
        // closed (no fabricated reference price).
        // cr-057beta batch 6: hard-fail gate (no skip form).
        let root = alfars_data::testkit::require_tick_root("lane6_paper_tick_window_isolation");
        let root = root.to_str().expect("tick root is utf-8");
        let day = Date::from_civil(2025, 12, 31).unwrap();
        let win = DateRange::new(day, day).unwrap();
        let mut fx = alfars_data::testkit::tick_feed(root, "600731.SH");
        // cr-057beta: sync carries the Pool (row face); the tick face does
        // not load rows — the pool is signature plumbing (built off the
        // feed's own archive; a fresh registry carries no composites).
        let fx_archive = fx.feed.archive_arc().expect("tick fixture archive");
        let fx_reg = alfars_data::DatasetRegistry::new();
        let fx_master = alfars_data::Master::new(&fx_archive, &fx_reg);
        let fx_pool = alfars_data::Pool::new(fx_archive.clone(), &fx_master, &fx_reg);
        fx.feed
            .sync(
                &fx_pool,
                &fx.source,
                &fx.dataset,
                alfars_data::SyncMode::FullBaseline,
                Some(win),
            )
            .expect("sync");
        let lab = new_lab();
        let outside = DateRange::new(
            Date::from_civil(2025, 12, 30).unwrap(),
            Date::from_civil(2025, 12, 30).unwrap(),
        )
        .unwrap();
        let water = alfars_core::time::Timestamp::from_civil_utc(2026, 1, 1, 0, 0, 0, 0).unwrap();
        let ctx = lab.enter_pseudo_prod(water);
        let err = ingest_replay_to_pool(&fx.feed, &fx.dataset, outside, &ctx)
            .map(|_| ())
            .unwrap_err();
        assert!(matches!(err, LabError::Internal(_)), "empty window = Err");
    }

    #[test]
    #[ignore = "requires local tick data"]
    fn lane6_paper_channel_conflict() {
        let (fx, mut lab, plan_id, dv, win, ctx) = real_tick_chain();
        // Mixed channels: stream then bars -> run() hard error (F-1).
        let mut session = lab.paper_session(plan_id.as_str(), win).unwrap();
        let stream = fx
            .feed
            .replay(
                &alfars_core::time::VisibilityCtx::PseudoProd(ctx),
                &fx.dataset,
                win,
            )
            .expect("replay");
        session.inject_stream(dv.clone(), stream, tick_decl());
        session.inject_bars(dv.clone(), HashMap::new());
        let err = session.run().unwrap_err();
        assert!(matches!(err, LabError::Internal(_)), "mixed channels = Err");
        // Repeated same-channel injection also conflicts.
        let mut session2 = lab.paper_session(plan_id.as_str(), win).unwrap();
        let s1 = fx
            .feed
            .replay(
                &alfars_core::time::VisibilityCtx::PseudoProd(ctx),
                &fx.dataset,
                win,
            )
            .expect("replay");
        let s2 = fx
            .feed
            .replay(
                &alfars_core::time::VisibilityCtx::PseudoProd(ctx),
                &fx.dataset,
                win,
            )
            .expect("replay");
        session2.inject_stream(dv.clone(), s1, tick_decl());
        session2.inject_stream(dv, s2, tick_decl());
        assert!(session2.run().is_err(), "re-injection = Err");
    }

    #[test]
    #[ignore = "requires local tick data"]
    fn lane6_paper_tick_version_binding() {
        let (fx, mut lab, plan_id, _dv, win, ctx) = real_tick_chain();
        let mut session = lab.paper_session(plan_id.as_str(), win).unwrap();
        let stream = fx
            .feed
            .replay(
                &alfars_core::time::VisibilityCtx::PseudoProd(ctx),
                &fx.dataset,
                win,
            )
            .expect("replay");
        let wrong = DataVersion {
            dataset: fx.dataset,
            schema: SchemaVersion { major: 1, minor: 0 },
            fingerprint: "wrong".into(),
            created_at: Timestamp::from_micros(0),
            supersedes: None,
        };
        session.inject_stream(wrong, stream, tick_decl());
        let err = session.run().unwrap_err();
        assert!(
            matches!(err, LabError::Internal(_)),
            "I-30 version mismatch = Err"
        );
    }

    #[test]
    #[ignore = "requires local tick data"]
    fn lane6_paper_tick_single_run() {
        let (fx, mut lab, plan_id, dv, win, ctx) = real_tick_chain();
        let mut session = lab.paper_session(plan_id.as_str(), win).unwrap();
        let stream = fx
            .feed
            .replay(
                &alfars_core::time::VisibilityCtx::PseudoProd(ctx),
                &fx.dataset,
                win,
            )
            .expect("replay");
        session.inject_stream(dv, stream, tick_decl());
        session.run().expect("first run fills");
        let err = session.run().unwrap_err();
        assert!(
            matches!(err, LabError::Internal(_)),
            "second run = single-shot Err (F-5)"
        );
    }

    #[test]
    #[ignore = "requires local tick data"]
    fn lane6_reconcile_scale_consistent() {
        // lab I-43: reference price and fill price share one scale — a
        // 1e4 caliber mix would blow slippage to ~1e8 bps.
        let (fx, mut lab, plan_id, dv, win, ctx) = real_tick_chain();
        let mut session = lab.paper_session(plan_id.as_str(), win).unwrap();
        let stream = fx
            .feed
            .replay(
                &alfars_core::time::VisibilityCtx::PseudoProd(ctx),
                &fx.dataset,
                win,
            )
            .expect("replay");
        session.inject_stream(dv, stream, tick_decl());
        session.run().unwrap();
        let fills = session.fills();
        assert!(!fills.is_empty());
        let bytes = lab
            .checkpoint_store()
            .load(&Checkpoint::new(format!("lab.plan.{}", plan_id.as_str())))
            .unwrap();
        let plan_json = String::from_utf8(bytes).unwrap();
        let fills_json = serde_json::to_string(&fills).unwrap();
        let rec_spec = TaskSpec {
            id: TaskId::new("rec-scale"),
            kind: TaskKind::ReconcileRun,
            inputs: vec![plan_json, fills_json],
            outputs: vec![],
            retry: RetryPolicy {
                error_class: ErrorClass::NonRetryable,
                max_attempts: 0,
                backoff: alfars_core::time::Duration::from_micros(0),
            },
            depends_on: vec![],
        };
        let gid = lab
            .submit(&TaskGraph {
                tasks: vec![rec_spec],
                edges: vec![],
                version: "v1".into(),
                concurrency_rules: vec![],
            })
            .unwrap();
        let report = match lab.result(&gid).unwrap() {
            Report::Reconcile(r) => r,
            other => panic!("expected Reconcile, got {other:?}"),
        };
        assert!(
            (0.0..=1.0).contains(&report.fill_rate),
            "fill_rate {}",
            report.fill_rate
        );
        assert!(
            report.slippage_bps.abs() < 500.0,
            "scale-consistent slippage (a 1e4 mix would be ~1e8): {}",
            report.slippage_bps
        );
        assert!(report.deviation.is_finite());
    }

    #[test]
    fn lab_plan_subset_filter() {
        // lab I-23: plan subset filtering = explicit plan narrowing — when the plan contains
        // only a subset of instruments, paper trades only that subset (fill_rate follows the plan).
        let mut lab = new_lab();
        configure(&mut lab);
        // Persist a single-instrument subset plan directly (skip refresh; verify execution-plane subset semantics).
        let stored = records::StoredPlanJson {
            plan_id: "plan-sub".into(),
            format_version: "v1".into(),
            source: Default::default(),
            data_version: "paper-v1".into(),
            targets: vec![records::StoredTarget {
                instrument: 1,
                quantity: 50_000.0,
                at: 86_400_000_000,
                value: 500_000.0,
            }],
            at: 86_400_000_000,
        };
        let json = serde_json::to_vec(&stored).unwrap();
        lab.checkpoint_store()
            .save(&Checkpoint::new("lab.plan.plan-sub"), &json)
            .unwrap();
        let mut session = lab.paper_session("plan-sub", window()).unwrap();
        let right = DataVersion {
            dataset: DatasetHandle::new(1),
            schema: SchemaVersion { major: 1, minor: 0 },
            fingerprint: "paper-v1".into(),
            created_at: Timestamp::from_micros(0),
            supersedes: None,
        };
        session.inject_bars(
            right,
            HashMap::from([(
                InstrumentId::new(1),
                MarketBar {
                    price: 10.0,
                    volume: 1e9,
                },
            )]),
        );
        session.run().unwrap();
        let fills = session.fills();
        assert!(!fills.is_empty());
        assert!(
            fills.iter().all(|f| f.instrument == InstrumentId::new(1)),
            "subset plan must only trade its declared instruments"
        );
    }
}
