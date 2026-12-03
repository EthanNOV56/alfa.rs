//! Audit report assembly (audit-surface §1.9; plain assembly, see
//! event-archive.md scope exclusion).

use alfars_core::contracts::diag_ids::{DiagReportId, LifecycleLabel, LifecycleTransition};
use alfars_core::temporal::{DateRange, Timestamp};
use std::sync::{Arc, Mutex};

use super::AuditState;
use super::compliance::RegulatoryObligation;
use super::decisions::DecisionStatement;
use super::overrides::ManualOverride;
use super::recon::ReconLedgerEntry;

#[derive(Debug, Clone, PartialEq)]
pub struct FactorAudit {
    pub subject: String,
    pub current_label: LifecycleLabel,
    pub lifecycle_history: Vec<LifecycleTransition>,
    pub latest_diag: Option<DiagReportId>,
    pub vitality: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AuditReport {
    pub report_id: String,
    pub period: DateRange,
    pub generated_at: Timestamp,
    pub factor_audits: Vec<FactorAudit>,
    pub manual_overrides: Vec<ManualOverride>,
    pub decision_statements: Vec<DecisionStatement>,
    pub recon_summary: Vec<ReconLedgerEntry>,
    pub compliance_summary: Vec<RegulatoryObligation>,
    pub summary: AuditSummary,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AuditSummary {
    pub n_alive: usize,
    pub n_paper: usize,
    pub n_inactive: usize,
    pub n_archived: usize,
    pub n_overrides: usize,
    pub n_decisions: usize,
    pub avg_vitality: f64,
}

pub fn generate(state: &Arc<Mutex<AuditState>>, period: &DateRange) -> AuditReport {
    let (st, _) = super::lock_state_recover(state);
    let n_overrides = st.overrides.len();
    let n_decisions = st.decisions.len();
    AuditReport {
        report_id: format!("audit-{:016x}", st.now),
        period: *period,
        generated_at: Timestamp(st.now),
        factor_audits: Vec::new(),
        manual_overrides: st.overrides.clone(),
        decision_statements: st.decisions.clone(),
        recon_summary: st.recon.values().cloned().collect(),
        compliance_summary: st.obligations.clone(),
        summary: AuditSummary {
            n_alive: 0,
            n_paper: 0,
            n_inactive: 0,
            n_archived: 0,
            n_overrides,
            n_decisions,
            avg_vitality: 0.0,
        },
    }
}
