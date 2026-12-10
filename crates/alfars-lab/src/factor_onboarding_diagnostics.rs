//! Read-only reproduction using the failed cohort's authentic Data inputs.

use super::*;
use alfars_contracts::domain_ids::expr::FactorId;
use alfars_core::time::{ResearchCtx, ResearchCutoff, Timestamp};
use alfars_data::{FieldName, PanelPriceBasis};
use alfars_expr::{EvalEngine, ExprInput, FactorError, PreparedEvalRequest};
use std::io::Write;

#[test]
#[ignore = "requires ALFARS_TEST_ALPHA190_PLAN and its retained genuine warehouse/lake"]
fn factor_library_alpha190_frozen_inputs_diagnostic() {
    const CAP: u64 = 4 << 30;
    let path = std::path::PathBuf::from(std::env::var_os("ALFARS_TEST_ALPHA190_PLAN").unwrap());
    let config_path = path.with_file_name("factor-warehouse.toml");
    let (config, _) = super::super::factor_research::load_factor_warehouse_config(&config_path)
        .unwrap()
        .unwrap();
    let projection: OnboardingPlan =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let store = FactorWarehouseStore::open(&config).unwrap();
    let frozen = load_plan(&store, &projection.plan_id).unwrap();
    let progress_key = key("progress", &projection.plan_id).unwrap();
    let before = store.checkpoint(&progress_key).unwrap().unwrap();
    let progress = read_state::<Progress>(&store, &progress_key)
        .unwrap()
        .unwrap();
    assert_eq!(progress.status, OnboardingState::Paused);
    let index = frozen
        .projection
        .candidates
        .iter()
        .position(|candidate| Some(&candidate.candidate_id) == progress.current_candidate.as_ref())
        .unwrap();
    let candidate = &frozen.request.candidates[index];
    assert_eq!(candidate.name, "technical.alpha190:root:Long");
    assert_eq!(candidate.direction, FactorDirection::Long);
    let programs: BTreeMap<String, String> = serde_json::from_slice(
        &std::fs::read(path.with_file_name("alpha190-programs.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(programs["root"], candidate.expression);
    let (root_prefix, root_output) = programs["root"].rsplit_once(';').unwrap();
    let (argument_prefix, argument_output) = programs["log_input"].rsplit_once(';').unwrap();
    assert_eq!(root_prefix, argument_prefix);
    assert_eq!(root_output, format!("log({argument_output})"));

    let cutoff = Timestamp::from_micros(
        "2026-09-27T00:00:00Z"
            .parse::<chrono::DateTime<chrono::Utc>>()
            .unwrap()
            .timestamp_micros()
            .try_into()
            .unwrap(),
    );
    let research = ResearchCtx::new(
        ResearchCutoff::Instant(cutoff),
        frozen.cohort.generation.try_into().unwrap(),
    );
    assert_eq!(
        alfars_mine::source::simple_hash(&format!(
            "{:?}|{}",
            research.cutoff(),
            research.generation()
        ))
        .to_string(),
        frozen.cohort.cutoff_fingerprint
    );
    let (as_of, visibility) = super::super::scheduler::research_panel_query(research).unwrap();
    let mut env = alfars_data::from_config(&config_path).unwrap();
    println!("Revalidating and acquiring exact frozen inputs; one worker, 4 GiB grant");
    let inputs = env
        .materialize_daily_factor_inputs(
            &frozen.coverage,
            &frozen.required_fields,
            frozen.request.window,
            as_of,
            &visibility,
            CAP,
        )
        .unwrap();
    // Acquisition above recomputes coverage while holding Data's source lease.
    let cells = inputs
        .dates()
        .len()
        .checked_mul(inputs.instruments().len())
        .unwrap();
    let projected_bytes = u64::try_from(cells)
        .unwrap()
        .checked_mul(
            (std::mem::size_of::<f64>()
                + std::mem::size_of::<Option<alfars_contracts::market::missing::MissingReason>>())
                as u64,
        )
        .unwrap()
        // Input/request projections, retained result planes and witness indices.
        .checked_mul(6)
        .unwrap()
        .checked_add(1024 * (inputs.dates().len() + inputs.instruments().len()) as u64)
        .unwrap();
    let membership_bytes = inputs
        .participation
        .iter()
        .map(|row| row.len() as u64)
        .sum::<u64>()
        .checked_mul(128)
        .unwrap();
    let retained = inputs
        .retained_allocation_bytes
        .checked_add(projected_bytes)
        .unwrap()
        .checked_add(membership_bytes)
        .unwrap();
    assert!(
        retained <= CAP,
        "diagnostic projection allocation cap exceeded"
    );
    let close_field = FieldName::new("close");
    let panel = inputs
        .panel(
            &env,
            std::slice::from_ref(&close_field),
            PanelPriceBasis::Raw,
            true,
            CAP.checked_sub(inputs.retained_allocation_bytes).unwrap(),
        )
        .unwrap();
    assert_eq!(panel.dates(), inputs.dates());
    assert_eq!(panel.instruments(), inputs.instruments());
    assert_eq!(panel.fields(), std::slice::from_ref(&close_field));
    let expected_dates = frozen
        .coverage
        .days
        .iter()
        .filter(|day| {
            day.date >= frozen.request.window.start && day.date <= frozen.request.window.end
        })
        .map(|day| day.date)
        .collect::<Vec<_>>();
    assert_eq!(
        panel
            .dates()
            .iter()
            .map(|day| day.date())
            .collect::<Vec<_>>(),
        expected_dates
    );
    let width = panel.instruments().len();
    let closes = panel.field_values(&close_field).unwrap();
    let missing = panel.field_missing(&close_field).unwrap();
    assert_eq!(closes.len(), missing.len());
    assert!(
        closes
            .iter()
            .zip(missing)
            .all(|(value, reason)| value.is_nan() == reason.is_some())
    );
    let operators = OperatorRegistry::platform();
    let engine = EvalEngine::new(&operators);
    let evaluate = |source: &str, with_participation: bool| {
        let expression = alfars_expr::parse_checked_program(source, &operators).unwrap();
        super::super::scheduler::onboarding_expression_allocation(
            &expression,
            inputs.dates().len(),
            inputs.instruments().len(),
            retained,
            CAP,
        )
        .expect("diagnostic allocation cap exceeded");
        let participation = with_participation.then(|| alfars_expr::eval::Participation {
            members: inputs.participation.clone(),
            min_count: 0,
            fingerprint: inputs.mask_fingerprint.clone(),
        });
        let request = PreparedEvalRequest::new(
            FactorId::new(1),
            expression,
            vec![ExprInput::panel(panel.clone())],
            candidate.market.clone(),
            None,
            participation,
            &operators,
        )
        .unwrap();
        engine.evaluate_batch(&request)
    };
    println!(
        "Frozen panel: {} dates x {} instruments",
        panel.dates().len(),
        width
    );
    let root = evaluate(&candidate.expression, true).expect("masked frozen Alpha190 root");
    assert!(root.values().iter().all(|value| !value.is_infinite()));
    let root_error = match evaluate(&candidate.expression, false) {
        Err(FactorError::Numerical { detail }) => detail,
        Err(error) => panic!("different frozen-input failure: {error:?}"),
        Ok(_) => panic!("unmasked frozen expression must retain its numerical failure"),
    };
    println!("Masked root succeeded; unmasked root retained failure: {root_error}");
    // Keep the full input history but expose diagnostic output outside PIT
    // membership. This result is never published as a factor or admission.
    let argument = evaluate(&programs["log_input"], false).unwrap_or_else(|error| {
        let mut stages = Vec::new();
        for name in [
            "return",
            "threshold_power",
            "threshold",
            "down_square",
            "up_square",
            "up_count",
            "down_count",
            "down_sum",
            "up_sum",
            "numerator",
            "denominator",
            "log_input",
        ] {
            match evaluate(&programs[name], false) {
                Ok(_) => {
                    stages.push(serde_json::json!({"stage": name, "outcome": "finite_or_missing"}))
                }
                Err(stage_error) => {
                    stages.push(
                        serde_json::json!({"stage": name, "error": format!("{stage_error:?}")}),
                    );
                    break;
                }
            }
        }
        std::fs::write(
            path.with_file_name("alpha190-frozen-diagnostic.json"),
            serde_json::to_vec_pretty(&serde_json::json!({"plan_id": projection.plan_id,
                "root_error": root_error, "pre_log_error": format!("{error:?}"), "stages": stages}))
            .unwrap(),
        )
        .unwrap();
        panic!(
            "pre-log subtree failed; recorded named-stage diagnostic before requiring a Log witness"
        );
    });
    let zero_offsets = argument
        .values()
        .iter()
        .enumerate()
        .filter_map(|(offset, value)| (*value == 0.0).then_some(offset))
        .collect::<Vec<_>>();
    println!("Full-history zero Log arguments: {}", zero_offsets.len());
    let finite_offsets = argument
        .values()
        .iter()
        .enumerate()
        .filter_map(|(offset, value)| {
            let row = offset / width;
            let column = offset % width;
            (value.is_finite()
                && *value > 0.0
                && inputs.participation[row].contains(&panel.instruments()[column]))
            .then_some(offset)
        })
        .take(4)
        .collect::<Vec<_>>();
    assert_eq!(zero_offsets.len(), 4);
    assert_eq!(finite_offsets.len(), 4);
    let mut mask_file = std::io::BufWriter::new(
        std::fs::File::create(path.with_file_name("alpha190-membership.u8")).unwrap(),
    );
    for offset in 0..closes.len() {
        let member =
            inputs.participation[offset / width].contains(&panel.instruments()[offset % width]);
        mask_file.write_all(&[u8::from(member)]).unwrap();
        if !member {
            assert!(root.values()[offset].is_nan());
            assert_eq!(
                root.missing()[offset],
                Some(alfars_contracts::market::missing::MissingReason::NotInUniverse)
            );
        } else {
            assert_eq!(
                root.values()[offset].is_nan(),
                argument.values()[offset].is_nan()
            );
            assert_eq!(root.missing()[offset], argument.missing()[offset]);
        }
    }
    mask_file.flush().unwrap();
    for (name, values) in [
        ("alpha190-pre-log.f64", argument.values()),
        ("alpha190-terminal.f64", root.values()),
    ] {
        let mut file =
            std::io::BufWriter::new(std::fs::File::create(path.with_file_name(name)).unwrap());
        for value in values {
            file.write_all(&value.to_le_bytes()).unwrap();
        }
        file.flush().unwrap();
    }
    for offset in &zero_offsets {
        assert!(
            !inputs.participation[offset / width].contains(&panel.instruments()[offset % width])
        );
    }
    let witnesses = zero_offsets.iter().chain(&finite_offsets).map(|offset| {
        let row = offset / width;
        let column = offset % width;
        let instrument = panel.instruments()[column];
        let prices = (row.saturating_sub(38)..=row).map(|index| {
            let at = index * width + column;
            serde_json::json!({"date_days": panel.dates()[index].date().days(),
                "close": closes[at].is_finite().then_some(closes[at]),
                "missing": format!("{:?}", missing[at])})
        }).collect::<Vec<_>>();
        serde_json::json!({"date_days": panel.dates()[row].date().days(),
            "symbol": env.symbol_ids.get(&instrument.as_u64()).unwrap(),
            "row": row, "column": column, "in_universe": inputs.participation[row].contains(&instrument),
            "log_input": argument.values()[*offset], "root": root.values()[*offset].is_finite().then_some(root.values()[*offset]),
            "root_missing": format!("{:?}", root.missing()[*offset]), "prices": prices})
    }).collect::<Vec<_>>();
    drop(argument);
    drop(root);
    let report = serde_json::json!({"plan_id": projection.plan_id, "candidate_id": progress.current_candidate,
        "definition_id": frozen.projection.candidates[index].definition_id,
        "frozen_source_build": frozen.source_build_id, "diagnostic_source_build": alfars_core::provenance::source_build_id(),
        "scope": "exact frozen Data acquisition; unlagged terminal with authentic participation; pre-log diagnostic output mask omitted explicitly",
        "dates": panel.dates().len(), "instruments": width, "data_retained_bytes": inputs.retained_allocation_bytes,
        "allocation_cap": CAP, "root_error": root_error, "zero_log_arguments": zero_offsets.len(), "witnesses": witnesses});
    std::fs::write(
        path.with_file_name("alpha190-frozen-diagnostic.json"),
        serde_json::to_vec_pretty(&report).unwrap(),
    )
    .unwrap();
    assert_eq!(
        store
            .checkpoint(&progress_key)
            .unwrap()
            .unwrap()
            .deterministic_fingerprint,
        before.deterministic_fingerprint
    );
    assert!(
        onboarding_publication_id(&store, &frozen.cohort.id)
            .unwrap()
            .is_none()
    );
    assert!(
        !zero_offsets.is_empty(),
        "pre-log output must explain the reproduced infinity"
    );
    println!(
        "Recorded {} compact witnesses; warehouse progress unchanged",
        report["witnesses"].as_array().unwrap().len()
    );
    drop(panel);
    if std::env::var_os("ALFARS_TEST_FROZEN_PREFLIGHT").is_some() {
        preflight_frozen_roster(&frozen, &env, &inputs, &path, CAP, false);
        assert_eq!(
            store
                .checkpoint(&progress_key)
                .unwrap()
                .unwrap()
                .deterministic_fingerprint,
            before.deterministic_fingerprint
        );
    }
}

#[test]
#[ignore = "requires ALFARS_TEST_SIGNED_PLAN and its retained genuine warehouse/lake"]
fn factor_library_signed_frozen_inputs_diagnostic() {
    const CAP: u64 = 4 << 30;
    let path = std::path::PathBuf::from(std::env::var_os("ALFARS_TEST_SIGNED_PLAN").unwrap());
    let config_path = path.with_file_name("factor-warehouse.toml");
    let (config, _) = super::super::factor_research::load_factor_warehouse_config(&config_path)
        .unwrap()
        .unwrap();
    let projection: OnboardingPlan =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let store = FactorWarehouseStore::open(&config).unwrap();
    let frozen = load_plan(&store, &projection.plan_id).unwrap();
    let progress_key = key("progress", &projection.plan_id).unwrap();
    let before = store.checkpoint(&progress_key).unwrap().unwrap();
    let progress = read_state::<Progress>(&store, &progress_key)
        .unwrap()
        .unwrap();
    assert_eq!(progress.status, OnboardingState::Paused);
    let index = frozen
        .projection
        .candidates
        .iter()
        .position(|candidate| Some(&candidate.candidate_id) == progress.current_candidate.as_ref())
        .unwrap();
    let candidate = &frozen.request.candidates[index];
    assert_eq!(candidate.name, "technical.alpha190:root:Reverse");
    assert_eq!(candidate.direction, FactorDirection::Reverse);
    let cutoff = Timestamp::from_micros(
        "2026-09-27T00:00:00Z"
            .parse::<chrono::DateTime<chrono::Utc>>()
            .unwrap()
            .timestamp_micros()
            .try_into()
            .unwrap(),
    );
    let research = ResearchCtx::new(
        ResearchCutoff::Instant(cutoff),
        frozen.cohort.generation.try_into().unwrap(),
    );
    assert_eq!(
        alfars_mine::source::simple_hash(&format!(
            "{:?}|{}",
            research.cutoff(),
            research.generation()
        ))
        .to_string(),
        frozen.cohort.cutoff_fingerprint
    );
    let (as_of, visibility) = super::super::scheduler::research_panel_query(research).unwrap();
    let mut env = alfars_data::from_config(&config_path).unwrap();
    println!("Acquiring unchanged frozen Data for signed production replay; one worker, 4 GiB");
    let inputs = env
        .materialize_daily_factor_inputs(
            &frozen.coverage,
            &frozen.required_fields,
            frozen.request.window,
            as_of,
            &visibility,
            CAP,
        )
        .unwrap();
    let fields = [FieldName::new("close")];
    let cells = inputs
        .dates()
        .len()
        .checked_mul(inputs.instruments().len())
        .unwrap();
    let retained = inputs
        .retained_allocation_bytes
        .checked_add(
            (cells as u64)
                .checked_mul(
                    6 * (std::mem::size_of::<f64>()
                        + std::mem::size_of::<
                            Option<alfars_contracts::market::missing::MissingReason>,
                        >()) as u64,
                )
                .unwrap(),
        )
        .unwrap()
        .checked_add(
            inputs
                .participation
                .iter()
                .map(|row| row.len() as u64)
                .sum::<u64>()
                * 128,
        )
        .unwrap()
        .checked_add(1024 * (inputs.dates().len() + inputs.instruments().len()) as u64)
        .unwrap();
    assert!(retained < CAP);
    let panel = inputs
        .panel(
            &env,
            &fields,
            PanelPriceBasis::Raw,
            true,
            CAP - inputs.retained_allocation_bytes,
        )
        .unwrap();
    let operators = OperatorRegistry::platform();
    let engine = EvalEngine::new(&operators);
    let evaluate = |direction| {
        let base = alfars_expr::parse_checked_program(&candidate.expression, &operators).unwrap();
        let expression =
            super::super::scheduler::factor_direction_expression(base, direction, &operators)
                .unwrap();
        super::super::scheduler::onboarding_expression_allocation(
            &expression,
            inputs.dates().len(),
            inputs.instruments().len(),
            retained,
            CAP,
        )
        .unwrap();
        let request = PreparedEvalRequest::new(
            FactorId::new(1),
            expression,
            vec![ExprInput::panel(panel.clone())],
            candidate.market.clone(),
            None,
            Some(alfars_expr::eval::Participation {
                members: inputs.participation.clone(),
                min_count: 0,
                fingerprint: inputs.mask_fingerprint.clone(),
            }),
            &operators,
        )
        .unwrap();
        engine.evaluate_batch(&request).unwrap()
    };
    let positive = evaluate(FactorDirection::Long);
    let reverse = evaluate(candidate.direction);
    assert_eq!(positive.missing(), reverse.missing());
    let mut finite = 0;
    for (offset, (long, short)) in positive.values().iter().zip(reverse.values()).enumerate() {
        assert!(!long.is_infinite() && !short.is_infinite());
        if long.is_nan() {
            assert!(short.is_nan());
        } else {
            finite += 1;
            assert_eq!((-long).to_bits(), short.to_bits(), "signed cell {offset}");
        }
        let row = offset / panel.instruments().len();
        let column = offset % panel.instruments().len();
        if !inputs.participation[row].contains(&panel.instruments()[column]) {
            assert_eq!(
                reverse.missing()[offset],
                Some(alfars_contracts::market::missing::MissingReason::NotInUniverse)
            );
        }
    }
    assert!(finite > 0);
    let previous: serde_json::Value = serde_json::from_slice(
        &std::fs::read(path.with_file_name("alpha190-frozen-diagnostic.json")).unwrap(),
    )
    .unwrap();
    let mut witnesses = previous["witnesses"].as_array().unwrap().clone();
    for witness in &mut witnesses {
        let row = witness["row"].as_u64().unwrap() as usize;
        let column = witness["column"].as_u64().unwrap() as usize;
        assert_eq!(
            panel.dates()[row].date().days() as i64,
            witness["date_days"].as_i64().unwrap()
        );
        assert_eq!(
            env.symbol_ids[&panel.instruments()[column].as_u64()],
            witness["symbol"].as_str().unwrap()
        );
        assert_eq!(
            inputs.participation[row].contains(&panel.instruments()[column]),
            witness["in_universe"].as_bool().unwrap()
        );
        let offset = row * panel.instruments().len() + column;
        witness["signed_root"] = serde_json::json!(
            reverse.values()[offset]
                .is_finite()
                .then_some(reverse.values()[offset])
        );
        witness["signed_missing"] = serde_json::json!(format!("{:?}", reverse.missing()[offset]));
    }
    std::fs::write(path.with_file_name("alpha190-signed-diagnostic.json"), serde_json::to_vec_pretty(&serde_json::json!({
        "plan_id": projection.plan_id, "candidate": candidate.name, "source_build": alfars_core::provenance::source_build_id(),
        "cells": cells, "finite_cells": finite, "exact_sign_and_missing_parity": true,
        "allocation_cap": CAP, "witnesses": witnesses,
    })).unwrap()).unwrap();
    println!(
        "Exact signed production Alpha190: {cells} cells, {finite} finite; identical missing masks"
    );
    drop(positive);
    drop(reverse);
    drop(panel);
    if std::env::var_os("ALFARS_TEST_SIGNED_PREFLIGHT").is_some() {
        preflight_frozen_roster(&frozen, &env, &inputs, &path, CAP, true);
    }
    assert_eq!(
        store
            .checkpoint(&progress_key)
            .unwrap()
            .unwrap()
            .deterministic_fingerprint,
        before.deterministic_fingerprint
    );
    assert!(
        onboarding_publication_id(&store, &frozen.cohort.id)
            .unwrap()
            .is_none()
    );
}

fn preflight_frozen_roster(
    frozen: &FrozenOnboarding,
    env: &alfars_data::AssembledDataEnv,
    inputs: &alfars_data::legacy::research::factor_inputs::DailyFactorInputs,
    path: &std::path::Path,
    cap: u64,
    signed: bool,
) {
    let operators = OperatorRegistry::platform();
    let engine = EvalEngine::new(&operators);
    let mut distinct = BTreeMap::<(String, String, String, String), Vec<usize>>::new();
    for (index, candidate) in frozen.request.candidates.iter().enumerate() {
        distinct
            .entry((
                candidate.expression.clone(),
                candidate.market.clone(),
                serde_json::to_string(&candidate.universe).unwrap(),
                if signed {
                    format!("{:?}", candidate.direction)
                } else {
                    String::new()
                },
            ))
            .or_default()
            .push(index);
    }
    let total = distinct.len();
    let mut results = Vec::new();
    let output = path.with_file_name(if signed {
        "signed-preflight-progress.json"
    } else {
        "numerical-preflight-progress.json"
    });
    let started = std::time::Instant::now();
    let mut failures = 0;
    for ((source, market, _, _), aliases) in distinct {
        let candidate = &frozen.request.candidates[aliases[0]];
        let state = |status: &str, results: &Vec<serde_json::Value>, failures: usize| {
            let report = serde_json::json!({"status": status, "plan_id": frozen.projection.plan_id,
                "worker_pid": std::process::id(),
                "source_build": alfars_core::provenance::source_build_id(), "total_unique_expressions": total,
                "completed_unique_expressions": results.len(), "frozen_candidates": frozen.request.candidates.len(),
                "current_candidate": candidate.name, "failures": failures, "elapsed_seconds": started.elapsed().as_secs(),
                "allocation_cap": cap, "production_direction_normalized": signed, "results": results});
            std::fs::write(&output, serde_json::to_vec_pretty(&report).unwrap()).unwrap();
        };
        state("running", &results, failures);
        let begun = std::time::Instant::now();
        let result = (|| -> Result<usize, String> {
            let base = alfars_expr::parse_checked_program(&source, &operators)
                .map_err(|e| format!("{e:?}"))?;
            let expression = if signed {
                super::super::scheduler::factor_direction_expression(
                    base,
                    candidate.direction,
                    &operators,
                )
                .map_err(|e| format!("{e:?}"))?
            } else {
                base
            };
            let fields = expression
                .referenced_fields()
                .iter()
                .map(|field| FieldName::new(alfars_expr::ast::split_field(field.as_str()).1))
                .collect::<Vec<_>>();
            let cells = inputs
                .dates()
                .len()
                .checked_mul(inputs.instruments().len())
                .unwrap() as u64;
            let projection = cells
                .checked_mul(fields.len() as u64)
                .unwrap()
                .checked_mul(
                    (std::mem::size_of::<f64>()
                        + std::mem::size_of::<
                            Option<alfars_contracts::market::missing::MissingReason>,
                        >()) as u64,
                )
                .unwrap()
                .checked_mul(3)
                .unwrap();
            let membership = inputs
                .participation
                .iter()
                .map(|members| members.len() as u64)
                .sum::<u64>()
                * 128;
            let retained = inputs
                .retained_allocation_bytes
                .checked_add(projection)
                .unwrap()
                .checked_add(membership)
                .unwrap()
                .checked_add(1024 * (inputs.dates().len() + inputs.instruments().len()) as u64)
                .unwrap();
            if retained > cap {
                return Err("diagnostic projection ResourceLimit".into());
            }
            super::super::scheduler::onboarding_expression_allocation(
                &expression,
                inputs.dates().len(),
                inputs.instruments().len(),
                retained,
                cap,
            )
            .map_err(|error| format!("{error:?}"))?;
            let panel = inputs
                .panel(
                    env,
                    &fields,
                    PanelPriceBasis::Raw,
                    true,
                    cap - inputs.retained_allocation_bytes,
                )
                .map_err(|e| format!("{e:?}"))?;
            let request = PreparedEvalRequest::new(
                FactorId::new(1),
                expression,
                vec![ExprInput::panel(panel)],
                market,
                None,
                Some(alfars_expr::eval::Participation {
                    members: inputs.participation.clone(),
                    min_count: 0,
                    fingerprint: inputs.mask_fingerprint.clone(),
                }),
                &operators,
            )
            .map_err(|e| format!("{e:?}"))?;
            engine
                .evaluate_batch(&request)
                .map(|value| value.values().iter().filter(|v| v.is_finite()).count())
                .map_err(|e| format!("{e:?}"))
        })();
        if result.is_err() {
            failures += 1;
        }
        results.push(
            serde_json::json!({"candidate": candidate.name, "candidate_indices": aliases,
            "seconds": begun.elapsed().as_secs_f64(), "outcome": result}),
        );
        println!(
            "Numerical preflight {}/{}: {} ({} failures)",
            results.len(),
            total,
            candidate.name,
            failures
        );
        state(
            if results.len() == total {
                if failures == 0 {
                    "completed"
                } else {
                    "attention_required"
                }
            } else {
                "running"
            },
            &results,
            failures,
        );
    }
    assert_eq!(
        failures,
        0,
        "frozen numerical preflight found blockers; inspect {}",
        output.display()
    );
}

#[test]
#[ignore = "requires genuine ALFARS_TEST_ALPHA190_EXTENDED_PLAN and retained Alpha190 programs"]
fn factor_library_alpha190_extended_inputs_diagnostic() {
    const CAP: u64 = 4 << 30;
    let path =
        std::path::PathBuf::from(std::env::var_os("ALFARS_TEST_ALPHA190_EXTENDED_PLAN").unwrap());
    let config_path = path.with_file_name("factor-warehouse.toml");
    let (config, _) = super::super::factor_research::load_factor_warehouse_config(&config_path)
        .unwrap()
        .unwrap();
    let projection: OnboardingPlan =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let store = FactorWarehouseStore::open(&config).unwrap();
    let frozen = load_plan(&store, &projection.plan_id).unwrap();
    let index = frozen
        .request
        .candidates
        .iter()
        .position(|candidate| candidate.name == "technical.alpha190:root:Long")
        .unwrap();
    let candidate = &frozen.request.candidates[index];
    assert_eq!(candidate.direction, FactorDirection::Long);
    let program_path = std::env::var_os("ALFARS_TEST_ALPHA190_PROGRAMS")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            path.parent()
                .unwrap()
                .parent()
                .unwrap()
                .join("alpha190-programs.json")
        });
    let programs: BTreeMap<String, String> =
        serde_json::from_slice(&std::fs::read(program_path).unwrap()).unwrap();
    assert_eq!(programs["root"], candidate.expression);
    let (prefix, output) = programs["root"].rsplit_once(';').unwrap();
    let (argument_prefix, argument_output) = programs["log_input"].rsplit_once(';').unwrap();
    assert_eq!(prefix, argument_prefix);
    assert_eq!(output, format!("log({argument_output})"));
    let start = frozen.projection.candidates[index].calculation_window.start;
    assert_eq!(start, Date::from_civil(2005, 4, 29).unwrap());
    let window = DateRange::new(start, Date::from_civil(2025, 3, 28).unwrap()).unwrap();
    let cutoff = Timestamp::from_micros(
        "2026-09-27T00:00:00Z"
            .parse::<chrono::DateTime<chrono::Utc>>()
            .unwrap()
            .timestamp_micros()
            .try_into()
            .unwrap(),
    );
    let research = ResearchCtx::new(
        ResearchCutoff::Instant(cutoff),
        frozen.cohort.generation.try_into().unwrap(),
    );
    assert_eq!(
        alfars_mine::source::simple_hash(&format!(
            "{:?}|{}",
            research.cutoff(),
            research.generation()
        ))
        .to_string(),
        frozen.cohort.cutoff_fingerprint
    );
    let (as_of, visibility) = super::super::scheduler::research_panel_query(research).unwrap();
    let required = BTreeMap::from([("close".into(), "CNY".into())]);
    let mut env = alfars_data::from_config(&config_path).unwrap();
    println!(
        "Alpha190 extended diagnostic: exact 2005-04-29..2025-03-28, genuine close, one worker, 4 GiB"
    );
    let coverage = env
        .daily_factor_coverage(&frozen.coverage.universe, &required, window, CAP)
        .unwrap();
    assert_eq!(coverage.dataset, frozen.coverage.dataset);
    assert_eq!(coverage.source, frozen.coverage.source);
    for (key, version) in &coverage.observation_versions {
        if let Some(frozen_version) = frozen.coverage.observation_versions.get(key) {
            assert_eq!(version, frozen_version, "source revision changed: {key}");
        }
    }
    let inputs = env
        .materialize_daily_factor_inputs(&coverage, &required, window, as_of, &visibility, CAP)
        .unwrap();
    let cells = inputs
        .dates()
        .len()
        .checked_mul(inputs.instruments().len())
        .unwrap();
    let retained = inputs
        .retained_allocation_bytes
        .checked_add(
            (cells as u64)
                .checked_mul(
                    6 * (std::mem::size_of::<f64>()
                        + std::mem::size_of::<
                            Option<alfars_contracts::market::missing::MissingReason>,
                        >()) as u64,
                )
                .unwrap(),
        )
        .unwrap()
        .checked_add(
            inputs
                .participation
                .iter()
                .map(|row| row.len() as u64)
                .sum::<u64>()
                .checked_mul(128)
                .unwrap(),
        )
        .unwrap()
        .checked_add(1024 * (inputs.dates().len() + inputs.instruments().len()) as u64)
        .unwrap();
    assert!(
        retained < CAP,
        "extended diagnostic projection cap exceeded"
    );
    let field = FieldName::new("close");
    let panel = inputs
        .panel(
            &env,
            std::slice::from_ref(&field),
            PanelPriceBasis::Raw,
            true,
            CAP - inputs.retained_allocation_bytes,
        )
        .unwrap();
    let operators = OperatorRegistry::platform();
    let engine = EvalEngine::new(&operators);
    let evaluate = |source: &str| {
        let base = alfars_expr::parse_checked_program(source, &operators).unwrap();
        let expression = super::super::scheduler::factor_direction_expression(
            base,
            candidate.direction,
            &operators,
        )
        .unwrap();
        super::super::scheduler::onboarding_expression_allocation(
            &expression,
            inputs.dates().len(),
            inputs.instruments().len(),
            retained,
            CAP,
        )
        .unwrap();
        let request = PreparedEvalRequest::new(
            FactorId::new(1),
            expression,
            vec![ExprInput::panel(panel.clone())],
            candidate.market.clone(),
            None,
            Some(alfars_expr::eval::Participation {
                members: inputs.participation.clone(),
                min_count: 0,
                fingerprint: inputs.mask_fingerprint.clone(),
            }),
            &operators,
        )
        .unwrap();
        engine.evaluate_batch(&request)
    };
    let root_outcome = match evaluate(&candidate.expression) {
        Ok(value) => {
            serde_json::json!({"status": "ok", "finite_cells": value.values().iter().filter(|v| v.is_finite()).count()})
        }
        Err(error) => serde_json::json!({"status": "error", "error": format!("{error:?}")}),
    };
    let width = inputs.instruments().len();
    let is_member = |offset: usize| {
        inputs.participation[offset / width].contains(&inputs.instruments()[offset % width])
    };
    let mut stages = Vec::new();
    let mut witness = None;
    let argument_outcome = match evaluate(&programs["log_input"]) {
        Ok(argument) => {
            let (
                mut zero_members,
                mut zero_nonmembers,
                mut nonfinite_members,
                mut nonfinite_nonmembers,
            ) = (0, 0, 0, 0);
            for (offset, value) in argument.values().iter().enumerate() {
                if *value == 0.0 {
                    if is_member(offset) {
                        zero_members += 1;
                        if witness.is_none() {
                            witness = Some(offset);
                        }
                    } else {
                        zero_nonmembers += 1;
                    }
                }
                if !value.is_finite() {
                    if is_member(offset) {
                        nonfinite_members += 1;
                    } else {
                        nonfinite_nonmembers += 1;
                    }
                }
            }
            serde_json::json!({"status": "ok", "count_scope": "post_participation_mask",
                "post_mask_zero_members": zero_members, "post_mask_zero_nonmembers": zero_nonmembers,
                "post_mask_nonfinite_members": nonfinite_members, "post_mask_nonfinite_nonmembers": nonfinite_nonmembers,
                "qualification": "Nonmember NaNs include the output mask; these counts do not establish unmasked nonmember arithmetic. Witnesses identify only actual participating zero Log inputs."})
        }
        Err(error) => serde_json::json!({"status": "error", "error": format!("{error:?}")}),
    };
    for name in [
        "return",
        "threshold_power",
        "threshold",
        "down_square",
        "up_square",
        "up_count",
        "down_count",
        "down_sum",
        "up_sum",
        "numerator",
        "denominator",
        "log_input",
    ] {
        match evaluate(&programs[name]) {
            Ok(value) => stages.push(serde_json::json!({"stage": name, "status": "ok", "witness_value": witness.map(|i| format!("{:?}", value.values()[i])),
                "witness_missing": witness.map(|i| format!("{:?}", value.missing()[i]))})),
            Err(error) => { stages.push(serde_json::json!({"stage": name, "status": "error", "error": format!("{error:?}")})); break; }
        }
    }
    let witness = witness.map(|offset| {
        let row = offset / width;
        let column = offset % width;
        let instrument = panel.instruments()[column];
        let closes = panel.field_values(&field).unwrap();
        let missing = panel.field_missing(&field).unwrap();
        let prices = (row.saturating_sub(39)..=row).map(|t| {
            let cell = t * width + column;
            serde_json::json!({"date_days": panel.dates()[t].days(), "close": closes[cell].is_finite().then_some(closes[cell]), "missing": format!("{:?}", missing[cell]),
                "in_universe": inputs.participation[t].contains(&instrument)})
        }).collect::<Vec<_>>();
        serde_json::json!({"date_days": panel.dates()[row].days(), "instrument": instrument.as_u64(), "symbol": env.symbol_ids.get(&instrument.as_u64()),
            "row": row, "column": column, "in_universe": is_member(offset), "raw_close_history": prices})
    });
    let report = serde_json::json!({"plan_id": projection.plan_id, "candidate_id": frozen.projection.candidates[index].candidate_id,
        "definition_id": frozen.projection.candidates[index].definition_id, "direction": candidate.direction,
        "scope": "extended authentic full-history Data, production direction and participation, unlagged Expr diagnostics only",
        "calculation_window": window, "cutoff_fingerprint": frozen.cohort.cutoff_fingerprint,
        "data_content_fingerprint": coverage.content_fingerprint, "data_retained_bytes": inputs.retained_allocation_bytes,
        "allocation_cap": CAP, "dates": inputs.dates().len(), "instruments": width,
        "root": root_outcome, "log_input": argument_outcome, "witness": witness, "stages": stages});
    std::fs::write(
        path.with_file_name("alpha190-2025-diagnostic.json"),
        serde_json::to_vec_pretty(&report).unwrap(),
    )
    .unwrap();
    println!(
        "Alpha190 extended root: {}; pre-log: {}",
        report["root"], report["log_input"]
    );
}

#[test]
#[ignore = "requires the retained genuine Alpha190 plan and policy witness destination"]
fn factor_library_alpha190_domain_missing() {
    const CAP: u64 = 4 << 30;
    let path =
        std::path::PathBuf::from(std::env::var_os("ALFARS_TEST_ALPHA190_POLICY_PLAN").unwrap());
    let config_path = path.with_file_name("factor-warehouse.toml");
    let (config, _) = super::super::factor_research::load_factor_warehouse_config(&config_path)
        .unwrap()
        .unwrap();
    let projection: OnboardingPlan =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let store = FactorWarehouseStore::open(&config).unwrap();
    let frozen = load_plan(&store, &projection.plan_id).unwrap();
    let index = frozen
        .request
        .candidates
        .iter()
        .position(|candidate| candidate.name == "technical.alpha190:root:Long")
        .unwrap();
    let candidate = &frozen.request.candidates[index];
    assert_eq!(candidate.direction, FactorDirection::Long);
    let program_path = std::env::var_os("ALFARS_TEST_ALPHA190_PROGRAMS")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            path.parent()
                .unwrap()
                .parent()
                .unwrap()
                .join("alpha190-programs.json")
        });
    let programs: BTreeMap<String, String> =
        serde_json::from_slice(&std::fs::read(program_path).unwrap()).unwrap();
    assert_eq!(programs["root"], candidate.expression);
    let (prefix, output) = programs["root"].rsplit_once(';').unwrap();
    let (argument_prefix, argument_output) = programs["log_input"].rsplit_once(';').unwrap();
    assert_eq!(prefix, argument_prefix);
    assert_eq!(output, format!("log({argument_output})"));
    let start = frozen.projection.candidates[index].calculation_window.start;
    assert_eq!(start, Date::from_civil(2005, 4, 29).unwrap());
    let window = DateRange::new(start, Date::from_civil(2025, 3, 28).unwrap()).unwrap();
    let cutoff = Timestamp::from_micros(
        "2026-09-27T00:00:00Z"
            .parse::<chrono::DateTime<chrono::Utc>>()
            .unwrap()
            .timestamp_micros()
            .try_into()
            .unwrap(),
    );
    let research = ResearchCtx::new(
        ResearchCutoff::Instant(cutoff),
        frozen.cohort.generation.try_into().unwrap(),
    );
    assert_eq!(
        alfars_mine::source::simple_hash(&format!(
            "{:?}|{}",
            research.cutoff(),
            research.generation()
        ))
        .to_string(),
        frozen.cohort.cutoff_fingerprint
    );
    let (as_of, visibility) = super::super::scheduler::research_panel_query(research).unwrap();
    let required = BTreeMap::from([("close".into(), "CNY".into())]);
    let mut env = alfars_data::from_config(&config_path).unwrap();
    println!(
        "Alpha190 domain policy: exact 2005-04-29..2025-03-28, genuine close, one worker, 4 GiB"
    );
    let coverage = env
        .daily_factor_coverage(&frozen.coverage.universe, &required, window, CAP)
        .unwrap();
    assert_eq!(coverage.dataset, frozen.coverage.dataset);
    assert_eq!(coverage.source, frozen.coverage.source);
    for (key, version) in &coverage.observation_versions {
        if let Some(frozen_version) = frozen.coverage.observation_versions.get(key) {
            assert_eq!(version, frozen_version, "source revision changed: {key}");
        }
    }
    let inputs = env
        .materialize_daily_factor_inputs(&coverage, &required, window, as_of, &visibility, CAP)
        .unwrap();
    let cells = inputs
        .dates()
        .len()
        .checked_mul(inputs.instruments().len())
        .unwrap();
    let retained = inputs
        .retained_allocation_bytes
        .checked_add(
            (cells as u64)
                .checked_mul(
                    (3 * (std::mem::size_of::<f64>()
                        + std::mem::size_of::<
                            Option<alfars_contracts::market::missing::MissingReason>,
                        >())
                        + 2 * (std::mem::size_of::<Option<f64>>()
                            + std::mem::size_of::<
                                Option<alfars_contracts::market::missing::MissingReason>,
                            >())) as u64,
                )
                .unwrap(),
        )
        .unwrap()
        .checked_add(
            inputs
                .participation
                .iter()
                .map(|row| row.len() as u64)
                .sum::<u64>()
                .checked_mul(128)
                .unwrap(),
        )
        .unwrap()
        .checked_add(1024 * (inputs.dates().len() + inputs.instruments().len()) as u64)
        .unwrap();
    assert!(
        retained < CAP,
        "extended diagnostic projection cap exceeded"
    );
    let field = FieldName::new("close");
    let panel = inputs
        .panel(
            &env,
            std::slice::from_ref(&field),
            PanelPriceBasis::Raw,
            true,
            CAP - inputs.retained_allocation_bytes,
        )
        .unwrap();
    let operators = OperatorRegistry::platform();
    let engine = EvalEngine::new(&operators);
    let evaluate = |source: &str| {
        let base = alfars_expr::parse_checked_program(source, &operators).unwrap();
        let expression = super::super::scheduler::factor_direction_expression(
            base,
            candidate.direction,
            &operators,
        )
        .unwrap();
        super::super::scheduler::onboarding_expression_allocation(
            &expression,
            inputs.dates().len(),
            inputs.instruments().len(),
            retained,
            CAP,
        )
        .unwrap();
        let request = PreparedEvalRequest::new(
            FactorId::new(1),
            expression,
            vec![ExprInput::panel(panel.clone())],
            candidate.market.clone(),
            None,
            Some(alfars_expr::eval::Participation {
                members: inputs.participation.clone(),
                min_count: 0,
                fingerprint: inputs.mask_fingerprint.clone(),
            }),
            &operators,
        )
        .unwrap();
        engine.evaluate_batch(&request)
    };

    // The old plan supplies authentic frozen Data only; it is never executed,
    // resumed, relabeled, or converted into a revised plan by this test.
    let clock = Box::new(alfars_core::time::SystemClock::new());
    let audit = alfars_audit::AuditEngine::new(
        clock.as_ref(),
        alfars_audit::SignerHandle::new(),
        alfars_core::ids::StorageHandle(0),
    );
    let lab = AlfarsLab::new(
        clock,
        alfars_persistence::PersistenceStore::new(
            alfars_core::ids::StorageHandle(0),
            "alpha190-policy-check".into(),
        ),
        audit,
    );
    let prior = &frozen.projection.candidates[index];
    let definition = lab.factor_definition(&prior.source_ids[0]).unwrap();
    assert_eq!(
        definition.numerical_policy,
        "alpha190_nonpositive_log_missing_v1"
    );
    assert_ne!(definition.definition_id, prior.definition_id);
    assert_eq!(definition.source_ids, prior.source_ids);
    assert_eq!(
        definition.source_references[0].source_profile["source_expression"],
        programs["root"]
    );
    assert_eq!(
        definition.source_references[0].source_profile["source_numerical_policy"],
        "source_original_no_added_epsilon"
    );
    assert!(matches!(
        evaluate(&programs["root"]),
        Err(FactorError::Numerical { .. })
    ));

    let argument = evaluate(&programs["log_input"]).unwrap();
    let policy = evaluate(&definition.expression).unwrap();
    let width = inputs.instruments().len();
    let is_member = |offset: usize| {
        inputs.participation[offset / width].contains(&inputs.instruments()[offset % width])
    };
    let mut counts = BTreeMap::from([
        ("positive_members", 0_usize),
        ("zero_members", 0),
        ("negative_members", 0),
        ("missing_members", 0),
        ("nonmembers", 0),
        ("positive_pre2020", 0),
    ]);
    let pre2020_end = Date::from_civil(2019, 12, 31).unwrap();
    for (offset, (&x, &actual)) in argument.values().iter().zip(policy.values()).enumerate() {
        if !is_member(offset) {
            assert!(actual.is_nan());
            assert_eq!(
                policy.missing()[offset],
                Some(alfars_contracts::market::missing::MissingReason::NotInUniverse)
            );
            *counts.get_mut("nonmembers").unwrap() += 1;
        } else if x.is_finite() && x > 0.0 {
            // This is the unchanged native Log kernel on the exact same x.
            assert_eq!(actual.to_bits(), x.ln().to_bits());
            assert_eq!(policy.missing()[offset], None);
            *counts.get_mut("positive_members").unwrap() += 1;
            if inputs.dates()[offset / width].date() <= pre2020_end {
                *counts.get_mut("positive_pre2020").unwrap() += 1;
            }
        } else {
            assert!(!x.is_infinite());
            assert!(actual.is_nan());
            assert_eq!(
                policy.missing()[offset],
                Some(alfars_contracts::market::missing::MissingReason::Missing)
            );
            let key = if x == 0.0 {
                "zero_members"
            } else if x < 0.0 {
                "negative_members"
            } else {
                "missing_members"
            };
            *counts.get_mut(key).unwrap() += 1;
        }
    }
    assert!(counts["positive_pre2020"] > 0);
    assert!(counts["zero_members"] > 0);
    let raw = policy.panel().to_wire();
    let lagged_res = alfars_expr::eval::lag_factor_panel_once(&raw);
    assert!(
        lagged_res.is_ok(),
        "lag_factor_panel_once failed: {lagged_res:?}"
    );
    let Ok(lagged) = lagged_res else {
        return;
    };
    drop(raw);
    let target_day = Date::from_civil(2021, 11, 2).unwrap();
    let target_row = inputs
        .dates()
        .iter()
        .position(|d| d.date() == target_day)
        .unwrap();
    let target_column = inputs
        .instruments()
        .iter()
        .position(|id| {
            env.symbol_ids
                .get(&id.as_u64())
                .is_some_and(|s| s == "001979.SZ")
        })
        .unwrap();
    let target = target_row * width + target_column;
    assert!(is_member(target));
    assert_eq!(argument.values()[target], 0.0);
    assert_eq!(
        policy.missing()[target],
        Some(alfars_contracts::market::missing::MissingReason::Missing)
    );
    assert_eq!(
        inputs.dates()[target_row + 1].date(),
        Date::from_civil(2021, 11, 3).unwrap()
    );
    assert!(is_member(target + width));
    assert_eq!(lagged.values[target + width], None);
    assert_eq!(
        lagged.missing[target + width],
        Some(alfars_contracts::market::missing::MissingReason::Missing)
    );

    let close = panel.field_values(&field).unwrap();
    let close_missing = panel.field_missing(&field).unwrap();
    let complete_prices = |offset: usize| {
        let row = offset / width;
        let column = offset % width;
        row >= 39
            && row + 1 < inputs.dates().len()
            && (row - 39..=row + 1).all(|t| close[t * width + column].is_finite())
    };
    let positive = (39 * width..cells)
        .find(|&offset| {
            complete_prices(offset)
                && is_member(offset)
                && argument.values()[offset] > 0.0
                && inputs.dates()[offset / width].date() <= pre2020_end
        })
        .unwrap();
    let nonmember = (39 * width..cells)
        .find(|&offset| complete_prices(offset) && !is_member(offset))
        .unwrap();
    let witnesses = [target, positive, nonmember];
    let mut named = BTreeMap::new();
    let extract = |values: &[f64], offset: usize| {
        let row = offset / width;
        let column = offset % width;
        (row - 39..=row + 1)
            .map(|t| {
                let value = values[t * width + column];
                value.is_finite().then_some(value)
            })
            .collect::<Vec<_>>()
    };
    named.insert(
        "log_input",
        witnesses.map(|offset| extract(argument.values(), offset)),
    );
    drop(argument);
    for name in ["numerator", "denominator"] {
        let value = evaluate(&programs[name]).unwrap();
        let missing_key = if name == "numerator" {
            "missing_numerator_members"
        } else {
            "missing_denominator_members"
        };
        counts.insert(
            missing_key,
            value
                .values()
                .iter()
                .enumerate()
                .filter(|(offset, x)| is_member(*offset) && x.is_nan())
                .count(),
        );
        if name == "denominator" {
            counts.insert(
                "zero_denominator_members",
                value
                    .values()
                    .iter()
                    .enumerate()
                    .filter(|(offset, x)| is_member(*offset) && **x == 0.0)
                    .count(),
            );
        }
        named.insert(
            name,
            witnesses.map(|offset| extract(value.values(), offset)),
        );
    }
    let reason = |value: &Option<alfars_contracts::market::missing::MissingReason>| {
        value.as_ref().map(|v| format!("{v:?}"))
    };
    let compact = witnesses.iter().enumerate().map(|(which, &offset)| {
        let row = offset / width;
        let column = offset % width;
        let id = inputs.instruments()[column];
        let rows = row - 39..=row + 1;
        let names = named.iter().map(|(name, values)| (*name, values[which].clone())).collect::<BTreeMap<_,_>>();
        serde_json::json!({
            "symbol": env.symbol_ids.get(&id.as_u64()).unwrap(), "instrument": id.as_u64(), "target_index": 39,
            "dates": rows.clone().map(|t| inputs.dates()[t].days()).collect::<Vec<_>>(),
            "close": extract(close, offset),
            "close_missing": rows.clone().map(|t| reason(&close_missing[t*width+column])).collect::<Vec<_>>(),
            "membership": rows.clone().map(|t| inputs.participation[t].contains(&id)).collect::<Vec<_>>(),
            "named_values": names, "policy_root": extract(policy.values(), offset),
            "policy_missing": rows.clone().map(|t| reason(&policy.missing()[t*width+column])).collect::<Vec<_>>(),
            "lagged_root": rows.clone().map(|t| lagged.values[t*width+column]).collect::<Vec<_>>(),
            "lagged_missing": rows.map(|t| reason(&lagged.missing[t*width+column])).collect::<Vec<_>>(),
        })
    }).collect::<Vec<_>>();
    let report = serde_json::json!({
        "format_version": 1, "policy": definition.numerical_policy,
        "installed_library_version": definition.library_version,
        "installed_definition_id": definition.definition_id, "original_definition_id": prior.definition_id,
        "source_ids": definition.source_ids, "source_expression": programs["root"],
        "expression": definition.expression, "operator_profile": definition.operator_profile,
        "old_plan_id": projection.plan_id, "cutoff_fingerprint": frozen.cohort.cutoff_fingerprint,
        "calculation_window": window, "source_identity": coverage.observation_versions,
        "source_content_fingerprint": coverage.content_fingerprint, "domain_counts": counts,
        "count_scope": "full genuine history after participation; numerator and denominator categories overlap root categories; positive values bitwise equal to unchanged native Log; Python verifies compact witnesses only",
        "witnesses": compact,
    });
    let destination =
        std::path::PathBuf::from(std::env::var_os("ALFARS_TEST_ALPHA190_POLICY_WITNESS").unwrap());
    std::fs::write(&destination, serde_json::to_vec_pretty(&report).unwrap()).unwrap();
    println!(
        "REAL_ALPHA190_POLICY counts={} witnesses={} raw_domain_error_preserved=true lagged_zero_date=2021-11-03",
        serde_json::to_string(&counts).unwrap(),
        witnesses.len()
    );
}
