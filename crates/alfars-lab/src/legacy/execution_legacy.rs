//! Policy-quarantined legacy T3 account backtest, paper trading session, and
//! research-package exchange plane (`ADR-020` Stage 1a-ii).

use alfars_audit::{AuditEventKind, AuditSinkHandle, ExchangeAuditEntry, ExchangeKind};
use alfars_contracts::domain_ids::audit::ArchiveId;
use alfars_core::ids::InstrumentId;
use alfars_core::time::{DateRange, ProdCtx, Timestamp, VisibilityCtx};
use alfars_executor::legacy::account_matrix::{
    AccountBacktestId, AccountBacktestRecord, AccountBacktestRequest,
};
use alfars_executor::legacy::matching::ExecSessionId;
use alfars_persistence::{Checkpoint, CheckpointStore};

use crate::error::LabError;
use crate::legacy::factor_warehouse::{self, LegacyLabWarehouseExt};
use crate::legacy::task_graph::lab_methods::{
    empty_factor_registry, factor_registry_mut, factor_registry_ref, task_state, task_state_mut,
};
use crate::legacy::task_graph::records::{PortfolioRecord, StoredPlanJson, StoredTarget};
use crate::session::AlfarsLab;
use crate::session::gates::{GateKind, GateRequest, GateVerdict};
use crate::session::runtime::DeploymentRecord;

pub mod account_backtest;
pub mod package;
pub mod paper;

pub use account_backtest::PreparedAccountBacktest;
pub use package::{
    ArtifactMeta, FactorPackageRelease, PackagedAdmissionEvidence, ResearchPackage,
    validate_package,
};
pub use paper::{PaperReport, PaperSession, PlanId};

fn publish_validated_package(
    lab: &mut AlfarsLab,
    pkg: ResearchPackage,
) -> Result<String, LabError> {
    const EXCHANGE_STAGING_PREFIX: &str = "lab.exchange.staging.";
    let persistence = lab
        .memory_persistence("package exchange publication")?
        .clone();
    let versions = lab
        .staging_versions_mut()
        .entry(pkg.package_id.clone())
        .or_default();
    if let Some(last) = versions.last()
        && pkg.version.as_str() <= last.as_str()
    {
        return Err(LabError::Internal(
            "staging version not monotonic (I-32)".into(),
        ));
    }
    if pkg.version.as_str() <= "0" {
        return Err(LabError::Internal(
            "staging write failed: checkpoint key is invalid".into(),
        ));
    }
    versions.push(pkg.version.clone());
    let json = serde_json::to_vec(&pkg)
        .map_err(|e| LabError::Internal(format!("package serialize: {e}")))?;
    CheckpointStore::new(&persistence)
        .save(
            &Checkpoint::new(format!(
                "{EXCHANGE_STAGING_PREFIX}{}.{}",
                pkg.package_id, pkg.version
            )),
            &json,
        )
        .map_err(|e| LabError::Internal(format!("staging write failed: {e}")))?;
    ExchangeAuditEntry {
        kind: ExchangeKind::Publish,
        artifact_ref: format!("{}.{}", pkg.package_id, pkg.version),
        writer_role: lab.writer_role(),
        actor: None,
        evidence: None,
        at: lab.now().0,
    }
    .record(&persistence, &pkg.package_id)
    .map_err(|e| LabError::Internal(format!("exchange audit failed: {e}")))?;
    Ok(pkg.package_id)
}

/// Extension trait exposing quarantined T3 account backtest, paper session, and
/// research-package exchange methods on core `AlfarsLab`.
pub trait LegacyLabExecutionExt {
    fn prepare_account_backtest(
        &mut self,
        request: AccountBacktestRequest,
    ) -> Result<PreparedAccountBacktest, LabError>;
    fn complete_account_backtest(
        &mut self,
        prepared: PreparedAccountBacktest,
    ) -> Result<AccountBacktestRecord, LabError>;
    fn get_account_backtest(
        &self,
        id: &AccountBacktestId,
    ) -> Result<AccountBacktestRecord, LabError>;
    fn reopen_committed_account_backtest_with_limits(
        &self,
        id: &AccountBacktestId,
        max_artifact_bytes: usize,
        max_task_allocation_bytes: usize,
    ) -> Result<AccountBacktestRecord, LabError>;
    fn refresh(&mut self, portfolio_id: &str, window: DateRange) -> Result<PlanId, LabError>;
    fn paper_session(&mut self, plan_id: &str, window: DateRange)
    -> Result<PaperSession, LabError>;
    fn publish(&mut self, pkg: ResearchPackage) -> Result<String, LabError>;
    #[cfg(test)]
    fn publish_package_exchange_test(&mut self, pkg: ResearchPackage) -> Result<String, LabError>;
    fn approve(
        &mut self,
        package_id: &str,
        version: &str,
        actor: &str,
        evidence: &str,
    ) -> Result<(), LabError>;
    fn deploy_package(
        &mut self,
        package_id: &str,
        version: &str,
    ) -> Result<DeploymentRecord, LabError>;
    fn import_package(&mut self, pkg: ResearchPackage) -> Result<String, LabError>;
}

impl LegacyLabExecutionExt for AlfarsLab {
    fn prepare_account_backtest(
        &mut self,
        request: AccountBacktestRequest,
    ) -> Result<PreparedAccountBacktest, LabError> {
        account_backtest::prepare_account_backtest(self, request)
    }

    fn complete_account_backtest(
        &mut self,
        prepared: PreparedAccountBacktest,
    ) -> Result<AccountBacktestRecord, LabError> {
        account_backtest::complete_account_backtest(self, prepared)
    }

    fn get_account_backtest(
        &self,
        id: &AccountBacktestId,
    ) -> Result<AccountBacktestRecord, LabError> {
        account_backtest::get_account_backtest(self, id)
    }

    fn reopen_committed_account_backtest_with_limits(
        &self,
        id: &AccountBacktestId,
        max_artifact_bytes: usize,
        max_task_allocation_bytes: usize,
    ) -> Result<AccountBacktestRecord, LabError> {
        account_backtest::reopen_committed_account_backtest_with_limits(
            self,
            id,
            max_artifact_bytes,
            max_task_allocation_bytes,
        )
    }

    fn refresh(&mut self, portfolio_id: &str, window: DateRange) -> Result<PlanId, LabError> {
        self.ensure_open()?;
        self.ensure_role("refresh")?;
        if let Some((_pid, _ver, ref_version)) = self.last_deployed()
            && let Some(pool) = self.data_pool()
            && pool.version().fingerprint != *ref_version
        {
            return Err(LabError::Internal(format!(
                "production data version {} != package reference {} (I-38, data change requires new package deploy)",
                pool.version().fingerprint,
                ref_version
            )));
        }
        let gate = self.gate(&GateRequest {
            kind: GateKind::SubmitGate,
            inputs: vec![portfolio_id.to_string()],
        });
        if let GateVerdict::Block { reason } = &gate.verdict {
            return Err(LabError::GateBlocked {
                reason: reason.clone(),
            });
        }
        let Some(dr) = self.data_range() else {
            return Err(LabError::Internal(
                "data_range not configured (set_data_range before refresh)".into(),
            ));
        };
        if window.start() < dr.start() || window.end() > dr.end() {
            return Err(LabError::Internal(
                "refresh window outside data_range (lab I-21)".into(),
            ));
        }
        let pool = self.data_pool().ok_or_else(|| {
            LabError::Internal("data pool not bound (bind_data_pool before refresh)".into())
        })?;
        let capital = task_state(self).and_then(|s| s.capital).ok_or_else(|| {
            LabError::Internal("capital not configured (set_capital before refresh)".into())
        })?;
        let pf_bytes = self
            .checkpoint_store()
            .load(&Checkpoint::new(format!("lab.portfolio.{portfolio_id}")))
            .map_err(|_| LabError::TaskNotFound)?;
        let pf: PortfolioRecord = serde_json::from_slice(&pf_bytes)
            .map_err(|e| LabError::Internal(format!("portfolio record invalid: {e}")))?;
        let book_bytes = self
            .checkpoint_store()
            .load(&Checkpoint::new(format!(
                "lab.book.{}",
                pf.book_fingerprint
            )))
            .map_err(|_| LabError::TaskNotFound)?;
        let book: serde_json::Value = serde_json::from_slice(&book_bytes)
            .map_err(|e| LabError::Internal(format!("book artifact invalid: {e}")))?;
        let assets: Vec<u64> = book["assets"]
            .as_array()
            .map(|a| a.iter().filter_map(|v| v.as_u64()).collect())
            .ok_or_else(|| LabError::Internal("book assets missing".into()))?;
        let weights: Vec<Vec<f64>> = serde_json::from_value(book["weights"].clone())
            .map_err(|e| LabError::Internal(format!("book weights invalid: {e}")))?;
        let rebalance_dates: Vec<u64> = book["rebalance_dates"]
            .as_array()
            .map(|a| a.iter().filter_map(|v| v.as_u64()).collect())
            .ok_or_else(|| LabError::Internal("book rebalance_dates missing".into()))?;
        if assets.is_empty() || weights.is_empty() || rebalance_dates.is_empty() {
            return Err(LabError::Internal(
                "book must carry assets/weights/rebalance_dates".into(),
            ));
        }
        let instruments: Vec<InstrumentId> = assets.iter().map(|a| InstrumentId::new(*a)).collect();
        let price_view = pool
            .prices(&VisibilityCtx::Prod(ProdCtx), &instruments, window)
            .map_err(|e| LabError::Internal(format!("reference price unavailable: {e:?}")))?;
        let row = &weights[0];
        let at_micros = u64::from(window.start().days()) * 86_400_000_000;
        let prices = price_view
            .prices
            .get(..instruments.len())
            .ok_or_else(|| LabError::Internal("missing reference price column".into()))?;
        let row_weights: Vec<f64> = (0..instruments.len())
            .map(|j| row.get(j).copied().unwrap_or(0.0))
            .collect();
        let planned_targets = alfars_portfolio::weights_to_target_positions(
            &instruments,
            &row_weights,
            prices,
            capital,
            Timestamp::from_micros(at_micros),
            alfars_portfolio::PositionSemantics {
                kind: alfars_portfolio::SemanticsKind::Amount,
                price_timing: alfars_portfolio::PriceTiming::Latest,
            },
        )
        .map_err(|e| LabError::Internal(format!("refresh target planning failed: {e}")))?;
        let targets: Vec<StoredTarget> = planned_targets
            .into_iter()
            .map(|t| StoredTarget {
                instrument: t.instrument().as_u64(),
                quantity: t.quantity(),
                at: t.at.0,
                value: t.value,
            })
            .collect();
        let plan_id = {
            let state = task_state_mut(self);
            let id = PlanId(format!("plan-{}", state.next_plan));
            state.next_plan += 1;
            id
        };
        let stored = StoredPlanJson {
            plan_id: plan_id.as_str().to_string(),
            format_version: "v1".into(),
            source: Default::default(),
            data_version: price_view.data_version.fingerprint,
            targets,
            at: at_micros,
        };
        let json = serde_json::to_vec(&stored)
            .map_err(|e| LabError::Internal(format!("plan serialize failed: {e}")))?;
        self.checkpoint_store()
            .save(
                &Checkpoint::new(format!("lab.plan.{}", plan_id.as_str())),
                &json,
            )
            .map_err(|e| LabError::Internal(format!("plan persist failed: {e}")))?;
        self.append_ritual(
            &format!("refresh:ok:{}:{}", portfolio_id, plan_id.as_str()),
            &AuditEventKind::ParamChange,
        )?;
        Ok(plan_id)
    }

    fn paper_session(
        &mut self,
        plan_id: &str,
        window: DateRange,
    ) -> Result<PaperSession, LabError> {
        self.ensure_open()?;
        self.ensure_role("trade")?;
        let capital = task_state(self).and_then(|s| s.capital).ok_or_else(|| {
            LabError::Internal("capital not configured (set_capital before paper_session)".into())
        })?;
        let bytes = self
            .checkpoint_store()
            .load(&Checkpoint::new(format!("lab.plan.{plan_id}")))
            .map_err(|_| LabError::TaskNotFound)?;
        let plan: StoredPlanJson = serde_json::from_slice(&bytes)
            .map_err(|e| LabError::Internal(format!("plan artifact invalid: {e}")))?;
        plan.validate_source_version()
            .map_err(|reason| LabError::Internal(format!("plan artifact invalid: {reason}")))?;
        let session_id = {
            let state = task_state_mut(self);
            let id = ExecSessionId(state.next_session);
            state.next_session += 1;
            id
        };
        Ok(PaperSession::new(
            session_id,
            PlanId(plan_id.to_string()),
            plan,
            window,
            capital,
            AuditSinkHandle::from_engine(self.audit_engine()),
        ))
    }

    fn publish(&mut self, pkg: ResearchPackage) -> Result<String, LabError> {
        self.ensure_open()?;
        self.ensure_role("refresh")?;
        package::validate_package(&pkg)?;
        let warehouse =
            self.factor_warehouse_store()
                .ok_or_else(|| LabError::DependencyFailed {
                    task: "FactorWarehouse".to_string(),
                    reason: "local factor package publication requires a warehouse".to_string(),
                })?;
        let empty = empty_factor_registry();
        let registry = factor_registry_ref(self).unwrap_or(&empty);
        for packaged in &pkg.factor_releases {
            let expected = factor_warehouse::packaged_admission_evidence(
                warehouse,
                registry,
                &packaged.input,
            )?;
            if expected != packaged.source_admission {
                return Err(LabError::Internal(
                    "package source admission differs from the current local Registered + Valid owner"
                        .to_string(),
                ));
            }
        }
        publish_validated_package(self, pkg)
    }

    #[cfg(test)]
    fn publish_package_exchange_test(&mut self, pkg: ResearchPackage) -> Result<String, LabError> {
        self.ensure_role("refresh")?;
        package::validate_package(&pkg)?;
        publish_validated_package(self, pkg)
    }

    fn approve(
        &mut self,
        package_id: &str,
        version: &str,
        actor: &str,
        evidence: &str,
    ) -> Result<(), LabError> {
        self.ensure_open()?;
        self.ensure_role("refresh")?;
        let persistence = self.memory_persistence("package approval")?.clone();
        let entry = ExchangeAuditEntry {
            kind: ExchangeKind::Approval,
            artifact_ref: format!("{package_id}.{version}"),
            writer_role: self.writer_role(),
            actor: Some(actor.to_string()),
            evidence: Some(evidence.to_string()),
            at: self.now().0,
        };
        if !entry.approval_evidence_ok() {
            let _ = entry.record(&persistence, package_id);
            return Err(LabError::Internal(
                "approval evidence missing/invalid (I-33)".into(),
            ));
        }
        entry
            .record(&persistence, package_id)
            .map_err(|e| LabError::Internal(format!("exchange audit failed: {e}")))?;
        self.approved_mut()
            .entry(package_id.to_string())
            .or_default()
            .push(version.to_string());
        Ok(())
    }

    fn deploy_package(
        &mut self,
        package_id: &str,
        version: &str,
    ) -> Result<DeploymentRecord, LabError> {
        self.ensure_open()?;
        self.ensure_role("refresh")?;
        const EXCHANGE_STAGING_PREFIX: &str = "lab.exchange.staging.";
        const EXCHANGE_PRODUCTION_PREFIX: &str = "lab.exchange.production.";
        let persistence = self.memory_persistence("production deployment")?.clone();
        if CheckpointStore::new(&persistence)
            .load(&Checkpoint::new(format!(
                "{EXCHANGE_PRODUCTION_PREFIX}{package_id}.{version}"
            )))
            .is_ok()
        {
            return self.load_release(package_id).or_else(|_| {
                Ok(DeploymentRecord {
                    release_id: package_id.to_string(),
                    version: version.to_string(),
                    config_version: "v1".into(),
                    env_diff: None,
                    at: self.now(),
                    audit_id: ArchiveId(0),
                })
            });
        }
        let approved = self.approved().get(package_id).cloned().unwrap_or_default();
        if !approved.iter().any(|v| v == version) {
            return Err(LabError::Internal(format!(
                "package {package_id}.{version} not approved (I-33)"
            )));
        }
        let payload = CheckpointStore::new(&persistence)
            .load(&Checkpoint::new(format!(
                "{EXCHANGE_STAGING_PREFIX}{package_id}.{version}"
            )))
            .or_else(|_| {
                self.checkpoint_store().load(&Checkpoint::new(format!(
                    "lab.package.imported.{package_id}"
                )))
            })
            .map_err(|_| LabError::TaskNotFound)?;
        let pkg: ResearchPackage = serde_json::from_slice(&payload)
            .map_err(|e| LabError::Internal(format!("staging package invalid: {e}")))?;
        package::validate_package(&pkg)?;
        if let Some(pool) = self.data_pool()
            && pool.version().fingerprint != pkg.reference_data_version
        {
            return Err(LabError::Internal(format!(
                "production data version {} != package reference {} (deploy rejected, I-38)",
                pool.version().fingerprint,
                pkg.reference_data_version
            )));
        }
        CheckpointStore::new(&persistence)
            .save(
                &Checkpoint::new(format!(
                    "{EXCHANGE_PRODUCTION_PREFIX}{package_id}.{version}"
                )),
                &payload,
            )
            .map_err(|e| LabError::Internal(format!("production write failed: {e}")))?;
        ExchangeAuditEntry {
            kind: ExchangeKind::Pull,
            artifact_ref: format!("{package_id}.{version}"),
            writer_role: self.writer_role(),
            actor: None,
            evidence: None,
            at: self.now().0,
        }
        .record(&persistence, package_id)
        .map_err(|e| LabError::Internal(format!("exchange audit failed: {e}")))?;
        let record = DeploymentRecord {
            release_id: package_id.to_string(),
            version: version.to_string(),
            config_version: pkg.metadata.format_version.clone(),
            env_diff: None,
            at: self.now(),
            audit_id: ArchiveId(0),
        };
        self.set_last_deployed(Some((
            package_id.to_string(),
            version.to_string(),
            pkg.reference_data_version.clone(),
        )));
        self.store_release(package_id, &record)?;
        Ok(record)
    }

    fn import_package(&mut self, pkg: ResearchPackage) -> Result<String, LabError> {
        self.ensure_open()?;
        self.ensure_role("refresh")?;
        package::validate_package(&pkg)?;
        for packaged in &pkg.factor_releases {
            factor_registry_mut(self)
                .reserve_stable_checked(packaged.input.clone())
                .map_err(|error| {
                    LabError::Internal(format!(
                        "package factor '{}' reservation rejected: {error:?}",
                        packaged.input.release().id.as_str()
                    ))
                })?;
        }
        let json = serde_json::to_vec(&pkg)
            .map_err(|e| LabError::Internal(format!("package serialize: {e}")))?;
        self.checkpoint_store()
            .save(
                &Checkpoint::new(format!("lab.package.imported.{}", pkg.package_id)),
                &json,
            )
            .map_err(|e| LabError::Internal(format!("package import persist: {e}")))?;
        let pf_json = serde_json::to_vec(&pkg.portfolio)
            .map_err(|e| LabError::Internal(format!("portfolio serialize: {e}")))?;
        self.checkpoint_store()
            .save(
                &Checkpoint::new(format!("lab.portfolio.{}", pkg.portfolio.book_fingerprint)),
                &pf_json,
            )
            .map_err(|e| LabError::Internal(format!("portfolio persist: {e}")))?;
        Ok(pkg.package_id)
    }
}
