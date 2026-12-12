//! Fresh-process planning delegates physical acquisition to Data and keeps
//! the established Mine participation/label assembly in the scheduler.
use super::mine_phase::MinePhaseInputRecord;
use alfars_core::ids::InstrumentId;
use alfars_core::time::ResearchCtx;
use alfars_data::legacy::research::LegacyResearchEnvExt;
use alfars_mine::{MinePhase, MineRunRequest};

use crate::error::LabError;
use crate::legacy::task_graph::scheduler::{
    LabDataEnv, assemble_mine_phase_panels, data_resource_error, research_panel_query,
};

pub(super) fn assemble_local_mine_phase(
    request: &MineRunRequest,
    phase: MinePhase,
    request_fingerprint: &str,
    env: &mut LabDataEnv,
    research_ctx: ResearchCtx,
    allocation_grant: u64,
    coverage: Option<&alfars_data::legacy::research::factor_coverage::DailyFactorCoverage>,
) -> Result<MinePhaseInputRecord, LabError> {
    let window = match phase {
        MinePhase::Train => request.train,
        MinePhase::Validation => request.validation,
    };
    let mut instruments = request
        .universe
        .iter()
        .copied()
        .map(InstrumentId::new)
        .collect::<Vec<_>>();
    instruments.sort_unstable();
    let mut fields = request.fields.clone();
    fields.sort_unstable();
    let (as_of, visibility) = research_panel_query(research_ctx)?;
    let (candidate, label) = env
        .env
        .local_mine_raw_panels(
            &fields,
            (&instruments, coverage),
            window,
            as_of,
            &visibility,
            allocation_grant.min(request.max_task_allocation_bytes),
        )
        .map_err(|error| data_resource_error("local Mine input capture", error))?;
    assemble_mine_phase_panels(
        request,
        phase,
        request_fingerprint,
        &env.env.registry,
        research_ctx,
        candidate,
        label,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use alfars_core::time::{Date, ResearchCutoff};
    use alfars_data::SyncMode;

    #[test]
    #[ignore = "requires local Tushare lake"]
    fn local_mine_fresh_process_raw_inputs_match_legacy_real_lake() {
        let fixture = alfars_data::testkit::tushare_daily_two_symbols_window(
            "local_mine_fresh_process_inputs",
            Date::from_civil(2024, 6, 12).unwrap(),
            Date::from_civil(2024, 6, 19).unwrap(),
            None,
        );
        let mut request = crate::legacy::task_graph::scheduler::retained_real_gp_mine_request(
            fixture
                .symbols
                .iter()
                .map(|symbol| alfars_data::storage::sources::stable_instrument_id(symbol).as_u64())
                .collect(),
        )
        .unwrap();
        request.max_task_allocation_bytes = 256 * 1024 * 1024;
        let fingerprint = request.deterministic_fingerprint().unwrap();
        let research = ResearchCtx::new(ResearchCutoff::at(fixture.as_of), 0);
        let mut env = LabDataEnv::new(fixture.env);
        // Capture before any sync: this is the CLI's fresh environment.
        let mut fresh = Vec::new();
        for phase in [MinePhase::Train, MinePhase::Validation] {
            fresh.push(
                assemble_local_mine_phase(
                    &request,
                    phase,
                    &fingerprint,
                    &mut env,
                    research,
                    request.max_task_allocation_bytes,
                    None,
                )
                .unwrap(),
            );
        }
        env.env
            .feed
            .sync(
                &env.pool,
                &fixture.source,
                &fixture.table.1,
                SyncMode::FullBaseline,
                Some(fixture.window),
            )
            .unwrap();
        for (phase, captured) in [MinePhase::Train, MinePhase::Validation]
            .into_iter()
            .zip(fresh)
        {
            let legacy = crate::legacy::task_graph::scheduler::assemble_mine_phase(
                &request,
                phase,
                &fingerprint,
                &mut env,
                research,
            )
            .unwrap();
            assert_eq!(captured.candidate_panel, legacy.candidate_panel);
            assert_eq!(
                captured.candidate_input_version.calendar,
                legacy.candidate_input_version.calendar
            );
            assert_eq!(
                captured.candidate_input_version.universe,
                legacy.candidate_input_version.universe
            );
            // Physical source identities differ from Feed publications; the
            // complete numerical label plane and missing reasons must not.
            assert_eq!(captured.label_evidence.panel, legacy.label_evidence.panel);
            assert_eq!(
                captured.label_evidence.caliber,
                legacy.label_evidence.caliber
            );
            let captured_eval = crate::legacy::task_graph::scheduler::mine_phase_evaluator(
                &captured,
                &env.env.registry,
            )
            .unwrap();
            let legacy_eval = crate::legacy::task_graph::scheduler::mine_phase_evaluator(
                &legacy,
                &env.env.registry,
            )
            .unwrap();
            let operators = alfars_expr::OperatorRegistry::platform();
            for field in &request.fields {
                let expression =
                    alfars_expr::parse_checked_expression(&format!("1d:{field}"), &operators)
                        .unwrap();
                let actual = alfars_mine::CheckedFitnessEvaluator::fitness_evidence(
                    &captured_eval,
                    &expression,
                )
                .unwrap();
                let expected = alfars_mine::CheckedFitnessEvaluator::fitness_evidence(
                    &legacy_eval,
                    &expression,
                )
                .unwrap();
                assert_eq!(actual.1, expected.1);
                assert_eq!(actual.0.is_nan(), expected.0.is_nan());
                if actual.0.is_finite() {
                    assert_eq!(actual.0.to_bits(), expected.0.to_bits());
                }
            }
            let restored =
                MinePhaseInputRecord::decode_canonical(&captured.encode_canonical().unwrap())
                    .unwrap();
            assert_eq!(restored, captured);
            let repeated = assemble_local_mine_phase(
                &request,
                phase,
                &fingerprint,
                &mut env,
                research,
                request.max_task_allocation_bytes,
                None,
            )
            .unwrap();
            assert_eq!(repeated, captured);
        }
        let mut limited = request.clone();
        limited.max_task_allocation_bytes = 1;
        assert!(matches!(
            assemble_local_mine_phase(
                &limited,
                MinePhase::Train,
                &fingerprint,
                &mut env,
                research,
                1,
                None
            ),
            Err(LabError::ResourceLimit { .. })
        ));
    }
}
