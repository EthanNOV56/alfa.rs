//! Declarative audit schedule (audit-surface §1.8; algo A-07).

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScheduledTask {
    RollingOOSUpdate,
    DriftCheck,
    CrowdingCheck,
    RealizabilityUpdate,
    FullDiagnostics,
    LabelEvaluation,
    AuditReportGeneration,
    ArchiveAutoCleanup,
    RetentionReview,
    BackupDrill,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AuditSchedule {
    pub daily: Vec<ScheduledTask>,
    pub weekly: Vec<ScheduledTask>,
    pub monthly: Vec<ScheduledTask>,
    pub version: String,
}

impl Default for AuditSchedule {
    fn default() -> Self {
        Self {
            daily: vec![ScheduledTask::RollingOOSUpdate, ScheduledTask::DriftCheck],
            weekly: vec![
                ScheduledTask::CrowdingCheck,
                ScheduledTask::RealizabilityUpdate,
            ],
            monthly: vec![
                ScheduledTask::FullDiagnostics,
                ScheduledTask::LabelEvaluation,
                ScheduledTask::AuditReportGeneration,
                ScheduledTask::ArchiveAutoCleanup,
                ScheduledTask::RetentionReview,
                ScheduledTask::BackupDrill,
            ],
            version: "1".into(),
        }
    }
}

#[cfg(test)]
mod lane4_tests {
    use super::*;

    #[test]
    fn audit_schedule_no_executor() {
        // The schedule is declarative WHAT/WHEN only; there is no executor
        // field or method on the type (compile-level guarantee).
        let s = AuditSchedule::default();
        assert_eq!(s.daily.len(), 2);
        assert_eq!(s.monthly.len(), 6);
        assert!(s.version.starts_with('1'));
    }
}
