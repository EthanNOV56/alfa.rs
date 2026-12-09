//! Per-Lab replay source binding, separate from factor and fit identities.
use super::{AlfarsLab, LabError};
use alfars_core::time::{ResearchCutoff, Timestamp, VisibilityCtx};
use alfars_data::legacy::research::{LegacyResearchEnvExt, TerminationNoticeSnapshot};
use std::sync::Arc;

pub(super) fn invalid(detail: impl std::fmt::Display) -> LabError {
    LabError::ResourceLimit {
        detail: format!("termination replay context: {detail}"),
    }
}

pub(super) fn tag(source: Option<&TerminationNoticeSnapshot>) -> serde_json::Value {
    match source {
        Some(source) => serde_json::json!({"policy":"public-termination-exit.v1",
            "source_fingerprint":source.fingerprint(),"data_cutoff_micros":source.run_cutoff().micros()}),
        None => serde_json::Value::Null,
    }
}

pub(super) fn sidecar(source: &TerminationNoticeSnapshot) -> impl serde::Serialize + '_ {
    #[derive(serde::Serialize)]
    struct View<'a> {
        schema: &'static str,
        policy: &'static str,
        data_cutoff_micros: u64,
        source: &'a TerminationNoticeSnapshot,
    }
    View {
        schema: "termination-replay-policy.v1",
        policy: "public-termination-exit.v1",
        data_cutoff_micros: source.run_cutoff().micros(),
        source,
    }
}

pub(super) fn decision_at(date: alfars_core::time::TradingDate) -> Result<Timestamp, LabError> {
    let micros = date
        .days()
        .checked_mul(86_400_000_000)
        .and_then(|n| n.checked_add(3_600_000_000))
        .ok_or_else(|| invalid("decision time overflow"))?;
    Ok(Timestamp::from_micros(micros))
}

impl AlfarsLab {
    pub(super) fn research_termination_source(
        &mut self,
        cap: usize,
    ) -> Result<Option<Arc<TerminationNoticeSnapshot>>, LabError> {
        if matches!(&self.research_termination, Some(None)) {
            return Ok(None);
        }
        let context = self
            .research_ctx()
            .ok_or_else(|| invalid("Research cutoff required"))?;
        let (_, visibility) = super::scheduler::research_share_exchange_query(context)?;
        let cutoff = match &visibility {
            VisibilityCtx::Research(ctx) => match ctx.cutoff() {
                ResearchCutoff::Instant(t) => t,
                _ => return Err(invalid("exact cutoff required")),
            },
            _ => return Err(invalid("Research visibility required")),
        };
        if let Some(Some(source)) = &self.research_termination {
            if source.run_cutoff() != cutoff {
                return Err(invalid("sealed Data cutoff changed"));
            }
            return Ok(Some(Arc::clone(source)));
        }
        let source = match std::env::var("ALFARS_RESEARCH_TERMINATION_CATALOG") {
            Err(std::env::VarError::NotPresent) => None,
            Err(e) => return Err(invalid(e)),
            Ok(catalog) => {
                if catalog.trim().is_empty() || catalog.trim() != catalog {
                    return Err(invalid("empty or padded catalog"));
                }
                let env = self
                    .data_env
                    .as_ref()
                    .ok_or_else(|| invalid("configured Data required"))?;
                Some(Arc::new(
                    env.env
                        .termination_notice_snapshot(
                            &catalog,
                            &visibility,
                            cap.min(8 * 1024 * 1024),
                        )
                        .map_err(invalid)?,
                ))
            }
        };
        if let (Some(source), Some(path)) = (
            &source,
            std::env::var_os("ALFARS_RESEARCH_TERMINATION_SIDECAR"),
        ) {
            write_sidecar(source, std::path::Path::new(&path))?;
        }
        self.research_termination = Some(source.clone());
        Ok(source)
    }
}

pub(super) fn write_sidecar(
    source: &TerminationNoticeSnapshot,
    path: &std::path::Path,
) -> Result<(), LabError> {
    use std::io::Write;
    let file = std::fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(path)
        .map_err(invalid)?;
    let mut writer = std::io::BufWriter::with_capacity(65536, file);
    serde_json::to_writer(&mut writer, &sidecar(source)).map_err(invalid)?;
    writer.flush().map_err(invalid)?;
    writer.get_ref().sync_all().map_err(invalid)
}
