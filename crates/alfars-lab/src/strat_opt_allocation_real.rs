//! Genuine full-axis Opt resource evidence; no strategy scores or held book are
//! invented. Sampled history/Risk admission is distinct from a completed book.
use super::*;
use alfars_core::time::{Date, Timestamp, VisibilityCtx};
use alfars_data::legacy::research::ShareExchangeSnapshot;
use alfars_data::legacy::research::universe::UniverseDefinition;
use alfars_data::{AssembledDataEnv, Master};
use alfars_executor::legacy::serial_matrix::ControlledMatrixSession;
use alfars_risk::{
    DailyStyleDeclaration, LedoitWolfDeclaration, compact_ledoit_wolf_from_view,
    projected_daily_styles, projected_pure_style_portfolios,
};
use std::sync::Arc;

fn save(report: &serde_json::Value) {
    assert!(
        alfars_core::codec::canonical_json::canonical_json_exact_len(report)
            .expect("canonical json len") // policy: allow-expect
            * 4
            <= 32 * 1024 * 1024
    );
    let root = std::path::PathBuf::from(std::env::var_os("ALFARS_TEST_FITTED_ORACLE_DIR").unwrap());
    let temporary = root.join("opt-allocation-progress.tmp");
    std::fs::write(&temporary, serde_json::to_vec_pretty(report).unwrap()).unwrap();
    std::fs::rename(temporary, root.join("opt-allocation-progress.json")).unwrap();
}

// This is the direct N3 session entry, also exercised on the genuine production
// owner by execution_demand_consumer_real. It does not invent scores or holdings.
pub(super) fn execution_session(
    prices: &alfars_data::legacy::research::factor_inputs::DataExecutionPrices,
    axis: &[u64],
    exchange: &ShareExchangeSnapshot,
    cost: alfars_executor::MatrixCostDecl,
    additional_bytes: usize,
) -> Result<ControlledMatrixSession, LabError> {
    controlled_opt::full_period::execution_session(prices, axis, exchange, cost, additional_bytes)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn verify(
    env: &mut AssembledDataEnv,
    visibility: &VisibilityCtx,
    universe: &UniverseDefinition,
    prices: &alfars_data::legacy::research::factor_inputs::DataExecutionPrices,
    exchange: &ShareExchangeSnapshot,
    cap: usize,
    retained: usize,
    mut report: serde_json::Value,
) {
    let dates = prices.dates();
    let instruments = prices.instruments();
    let symbols = prices.symbols();
    let n = dates.len();
    let m = instruments.len();
    let text: usize = symbols.iter().map(String::len).sum();
    let chunk_reserve = add(
        mul(mul(32, m).unwrap(), 8192).unwrap(),
        mul(text, 256).unwrap(),
    )
    .unwrap();
    let scalar_reserve = add(mul(n, 4096).unwrap(), mul(m, 2048).unwrap()).unwrap();
    // Test-only industry snapshots and accumulated JSON evidence coexist with
    // the production owners; charge them separately rather than borrowing the
    // production helper workspace. Eight bounded dated mappings fit this cap.
    let probe_reserve = 64 * 1024 * 1024;
    let reserved = sum(&[retained, chunk_reserve, scalar_reserve, probe_reserve]).unwrap();
    let available = cap.checked_sub(reserved).expect("Opt retained owners");
    report["cap"] = cap.into();
    report["chunk_reserve"] = chunk_reserve.into();
    report["scalar_reserve"] = scalar_reserve.into();
    report["probe_reserve"] = probe_reserve.into();
    report["before_session_grant"] = available.into();
    report["status"] = "execution_evidence_capture".into();
    report["qualification"] = "Full market geometry; sampled downstream Data/Risk/pattern admission. No strategy NAV, no fabricated holdings, no claim every future dated solve fits or is feasible.".into();
    report["samples"] = serde_json::json!([]);
    save(&report);
    report["suspension_source"] = prices.suspension_fingerprint().into();
    // This N3 phase writes an attachment, not a warehouse artifact. Use the
    // sole Data encoder on the same owner; warehouse publication still requires
    // its real store-bound plan. No synthetic cap/context/plan is constructed.
    use std::io::Write;
    use std::mem::size_of;
    use std::path::PathBuf;
    // Existing output-root acquisition is test-harness setup before E exists.
    // Both actual path capacities stay inside the unchanged 64MiB probe reserve.
    let root = PathBuf::from(std::env::var_os("ALFARS_TEST_FITTED_ORACLE_DIR").unwrap());
    let path_request = root
        .as_os_str()
        .as_encoded_bytes()
        .len()
        .checked_add(1 + "execution-prices.bin".len())
        .unwrap();
    let probe_report = alfars_core::codec::canonical_json::canonical_json_exact_len(&report)
        .unwrap()
        .checked_mul(4)
        .unwrap();
    assert!(probe_report <= 32 * 1024 * 1024);
    let path_headers = size_of::<PathBuf>().checked_mul(2).unwrap();
    let path_grant = probe_reserve
        .checked_sub(probe_report)
        .unwrap()
        .checked_sub(path_headers)
        .unwrap()
        .checked_sub(root.capacity())
        .unwrap();
    assert!(path_request <= path_grant);
    let mut path = PathBuf::new();
    path.try_reserve_exact(path_request).unwrap();
    assert!(path.capacity() <= path_grant);
    path.push(&root);
    path.push("execution-prices.bin");
    let native = path
        .as_os_str()
        .as_encoded_bytes()
        .len()
        .checked_mul(6)
        .unwrap()
        .checked_add(1038)
        .unwrap();
    let capture_io = native.checked_add(size_of::<std::fs::File>()).unwrap();
    let wire_grant = available
        .checked_sub(size_of::<Vec<u8>>())
        .unwrap()
        .checked_sub(capture_io)
        .unwrap();
    let encoded = prices.encode_evidence(wire_grant).unwrap();
    assert!(encoded.capacity().checked_add(65_536).unwrap() <= wire_grant);
    let mut file = std::fs::File::create(&path).unwrap();
    file.write_all(&encoded).unwrap();
    drop(file);
    drop(path);
    drop(root);
    report["execution_prices"] =
        controlled_opt::full_period::execution_capture_reference(prices, "execution-prices.bin");
    report["execution_capture_origin"] = "n3_attachment".into();
    report["execution_evidence_bytes"] = encoded.len().into();
    report["execution_product_bytes"] = prices.retained_allocation_bytes().unwrap().into();
    drop(encoded);
    save(&report);
    let axis: Vec<_> = instruments.iter().map(|id| id.as_u64()).collect();
    let session = execution_session(
        prices,
        &axis,
        exchange,
        FactorCostProfile::AlphaBaseline.resolve(),
        available,
    )
    .unwrap();
    let session_bytes = session.retained_allocation_bytes();
    let available = available.checked_sub(session_bytes).unwrap();
    report["session_bytes"] = session_bytes.into();
    report["history_grant"] = available.into();
    let master = Master::new(&env.archive, &env.registry);
    let pool = env.pool(&master);
    let declaration = DailyStyleDeclaration {
        verified_suspensions: true,
        suspension_warmup_sessions: 252,
        estimate_ipo_momentum: true,
        clip_suspended_zero_liquidity: true,
        ..Default::default()
    };
    assert_eq!(declaration.history_sessions().unwrap(), 505);
    // Opening era, late SW2014, SW2021 transition, and latest full-size epoch.
    let mut starts = vec![1usize, n - 32];
    for date in [
        Date::from_civil(2019, 12, 2).unwrap(),
        Date::from_civil(2021, 8, 2).unwrap(),
    ] {
        starts.push(dates.iter().position(|day| day.date() >= date).unwrap());
    }
    starts.sort();
    starts.dedup();
    for start in starts {
        let end = (start + 32).min(n);
        let times: Vec<_> = dates[start..end]
            .iter()
            .map(|day| Timestamp::from_micros(day.days() * 86_400_000_000 + 3_600_000_000))
            .collect();
        report["status"] = "history".into();
        report["active_start"] = dates[start].days().into();
        save(&report);
        let history = env
            .daily_style_projection_history(
                &pool,
                visibility,
                universe,
                &times,
                declaration.history_sessions().unwrap(),
                instruments,
                available,
            )
            .unwrap();
        let executor_reserve = sum(&[
            mul(session_bytes, 2).unwrap(),
            mul(mul(end - start + 1, m).unwrap(), 384).unwrap(),
            mul(m, 64).unwrap(),
            mul(
                end - start + 1,
                add(8192, mul(exchange.terms().len(), 512).unwrap()).unwrap(),
            )
            .unwrap(),
            65536,
        ])
        .unwrap();
        let execution_cap = available.checked_sub(history.retained_budget()).unwrap();
        let callback_cap = execution_cap.checked_sub(executor_reserve).unwrap();
        let mut sample = serde_json::json!({"geometry":history.allocation_geometry(),
            "retained_history":history.retained_budget(),"execution_grant":execution_cap,
            "executor_reserve":executor_reserve,"callback_grant":callback_cap,"dates":[]});
        for row in [0, times.len() - 1] {
            // Empty held axis is an explicit observation request, not a carrier
            // for a simulated book. Full storage bounds below cover extra rows.
            let projection = history.projection(row, &[], callback_cap).unwrap();
            let all_industries = history.allocation_industry_axis(row).unwrap();
            let industry_bytes = all_industries.logical_owner_bytes().unwrap();
            let benchmark_bytes = projection
                .benchmark_universe()
                .logical_owner_bytes()
                .unwrap();
            let h = projection.observations().panel().dates().len();
            let option_bytes =
                std::mem::size_of::<Option<alfars_contracts::market::missing::MissingReason>>();
            let metadata = sum(&[
                industry_bytes,
                benchmark_bytes,
                mul(m, 4096).unwrap(),
                65536,
            ])
            .unwrap();
            let symbols_bound = mul(
                m,
                symbols.iter().map(String::len).max().unwrap() + std::mem::size_of::<String>(),
            )
            .unwrap();
            let observation_metadata = sum(&[
                symbols_bound,
                mul(h, 64).unwrap(),
                mul(m, 2048).unwrap(),
                4096,
            ])
            .unwrap();
            let panel_grant = callback_cap
                .checked_sub(metadata)
                .and_then(|room| room.checked_sub(observation_metadata))
                .unwrap()
                / 2;
            // Four adjusted output fields require five input fields, four
            // outputs, and the existing extra channel in panel_scope's guard.
            let panel_required = sum(&[
                mul(mul(h, m).unwrap(), 10 * (8 + option_bytes)).unwrap(),
                mul(h + m, 1024).unwrap(),
            ])
            .unwrap();
            assert!(panel_required <= panel_grant);
            let initial_metadata = sum(&[
                mul(
                    projection.eligible_rows().len()
                        + projection
                            .benchmark_universe()
                            .pool_snapshot()
                            .members
                            .len()
                        + m,
                    4096,
                )
                .unwrap(),
                benchmark_bytes,
                65536,
            ])
            .unwrap();
            let benchmark_decode =
                sample["geometry"]["benchmark_budget"].as_u64().unwrap() as usize;
            assert!(add(initial_metadata, benchmark_decode).unwrap() <= callback_cap);
            let observations = sum(&[
                observation_metadata,
                mul(mul(h, m).unwrap(), 4 * (8 + option_bytes) + 3).unwrap(),
                4096,
            ])
            .unwrap();
            let projection_bound = add(metadata, observations).unwrap();
            assert!(projection.estimated_allocation_bytes() <= projection_bound);
            let day_cap = callback_cap.checked_sub(projection_bound).unwrap();
            let scratch = sum(&[
                mul(m, 7 * (128 + std::mem::size_of::<usize>() + 5) + 1154).unwrap(),
                mul(h, 64).unwrap(),
                16384,
                mul(mul(m, h).unwrap(), 4 * (8 + option_bytes + 1)).unwrap(),
            ])
            .unwrap();
            let styles_bound = add(projection_bound, scratch).unwrap();
            let styles = Arc::new(
                projected_daily_styles(&projection, &declaration, day_cap)
                    .expect("projected daily styles"), // policy: allow-expect
            );
            // The second industry snapshot and full symbol lookup are probe
            // owners; the other half of the 64 MiB reserve bounds report copies.
            assert!(add(industry_bytes, mul(m, 2048).unwrap()).unwrap() <= 32 * 1024 * 1024);
            assert!(styles.estimated_allocation_bytes() <= styles_bound);
            let styles_grant = day_cap.checked_sub(styles_bound).unwrap();
            let groups = all_industries
                .industries()
                .iter()
                .collect::<BTreeSet<_>>()
                .len();
            let basis = groups + 7;
            let pure_workspace = sum(&[
                mul(
                    sum(&[
                        mul(m, basis).unwrap(),
                        mul(basis, basis).unwrap(),
                        mul(m, 7).unwrap(),
                    ])
                    .unwrap(),
                    256,
                )
                .unwrap(),
                mul(m, 4096).unwrap(),
                65536,
            ])
            .unwrap();
            // Existing pure helper charges its styles parent a second time.
            assert!(add(styles_bound, pure_workspace).unwrap() <= styles_grant);
            let pure =
                projected_pure_style_portfolios(&projection, Arc::clone(&styles), styles_grant)
                    .expect("projected pure style portfolios"); // policy: allow-expect
            let pure_diagnostic = serde_json::json!({"gross":pure.gross_weights(),
                "max_exposure_error":pure.max_exposure_error(),"fingerprint":pure.fingerprint(),
                "asset_keys":pure.styles().asset_keys(),"weights":pure.weights()});
            let pure_bytes =
                alfars_core::codec::canonical_json::canonical_json_exact_len(&pure_diagnostic)
                    .expect("canonical json len"); // policy: allow-expect
            drop(pure);
            let keys: Vec<_> = styles
                .covariance_rows(&projection)
                .unwrap()
                .iter()
                .map(|&i| styles.asset_keys()[i])
                .collect();
            // Existing return helper includes the borrowed projection again.
            assert!(
                sum(&[
                    projection_bound,
                    mul(mul(h, m).unwrap(), 64).unwrap(),
                    mul(m, 16).unwrap()
                ])
                .unwrap()
                    <= styles_grant
            );
            let returns = projection
                .daily_returns_for_assets(&keys, 60, 60, styles_grant)
                .unwrap();
            let extra = m.checked_sub(keys.len()).unwrap();
            let returns_bound = add(
                returns.logical_owner_bytes().unwrap(),
                mul(extra, 60 * 10 + 8).unwrap(),
            )
            .unwrap();
            let covariance_grant = styles_grant.checked_sub(returns_bound).unwrap();
            let covariance = compact_ledoit_wolf_from_view(
                &LedoitWolfDeclaration {
                    lookback_sessions: 60,
                    minimum_observations: 60,
                },
                &returns,
                projection.observations().at(),
                covariance_grant,
            )
            .expect("compact Ledoit-Wolf covariance"); // policy: allow-expect
            let covariance_bound = add(
                covariance.logical_owner_bytes().unwrap(),
                mul(extra, 61 * 8).unwrap(),
            )
            .unwrap();
            let covariance_scratch = sum(&[
                returns_bound,
                mul(m, 63 * 8).unwrap(),
                std::mem::size_of_val(&covariance) + 512,
                returns.fingerprint().len(),
            ])
            .unwrap();
            assert!(covariance_scratch <= covariance_grant);
            let pure_diagnostic_bound = sum(&[
                pure_bytes,
                mul(m, 7 * 2 * std::mem::size_of::<serde_json::Value>() + 256).unwrap(),
                65536,
            ])
            .unwrap();
            let solve_cap = day_cap.checked_sub(pure_diagnostic_bound).unwrap();
            let label_bytes: usize = all_industries
                .industries()
                .iter()
                .chain(styles.style_names())
                .map(|label| label.len() * 4 + 128)
                .sum();
            let solve_owners = sum(&[
                projection_bound,
                styles_bound,
                returns_bound,
                covariance_bound,
                mul(m, 7 * 32 + 512).unwrap(),
                60 * 32,
                16384,
                label_bytes,
            ])
            .unwrap();
            let patterns = [false, true].map(|previous| {
                serde_json::json!({
                    "assets": all_industries.industries().len(),
                    "returns": 60,
                    "styles": 7,
                    "previous_pattern": previous,
                    "owners": solve_owners,
                    "grant": solve_cap,
                })
            });
            let detail = serde_json::json!({"at":times[row],"history_sessions":h,
                "projection_assets":projection.observations().panel().instruments().len(),
                "full_storage_assets":m,"classified_storage_assets":all_industries.asset_keys().len(),
                "industry_asset_keys":all_industries.asset_keys(),"industries":all_industries.industries(),
                "industry_fingerprint":all_industries.fingerprint(),"projection_fingerprint":projection.fingerprint(),
                "projection_bound":projection_bound,"projection_actual":projection.estimated_allocation_bytes(),
                "full_axis_panel_grant":panel_grant,"full_axis_panel_required":panel_required,
                "projection_planning_metadata":initial_metadata,"benchmark_decode":benchmark_decode,
                "day_grant":day_cap,"styles_bound":styles_bound,"styles_actual":styles.estimated_allocation_bytes(),
                "pure_workspace":pure_workspace,"styles_grant":styles_grant,"returns_bound":returns_bound,
                "covariance_grant":covariance_grant,"covariance_bound":covariance_bound,
                "pure_diagnostic_bound":pure_diagnostic_bound,"solver_grant":solve_cap,
                "solver_owner_bound":solve_owners,"patterns":patterns});
            sample["dates"].as_array_mut().unwrap().push(detail);
            report["active_sample"] = sample.clone();
            save(&report);
        }
        report["samples"].as_array_mut().unwrap().push(sample);
        save(&report);
    }
    report["status"] = "completed".into();
    save(&report);
    println!("OPT_ALLOCATION_REAL full_dates={n} storage_assets={m} sampled_chunks=4 cap={cap}");
}
