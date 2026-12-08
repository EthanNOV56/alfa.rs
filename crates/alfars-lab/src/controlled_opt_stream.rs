//! CR-155: one Risk date at a time; reports commit with the execution chunk.
use super::*;
use alfars_risk::CompactCovarianceView;

pub(super) struct SolveInputs<'a> {
    asset_keys: &'a [u64],
    target_positions: &'a [f64],
    previous: Option<&'a [f64]>,
    neutrality: NeutralityInputs<'a>,
    support: Option<&'a PureStylePortfolioReport>,
    controls: &'a LongOnlyControls,
    cap: usize,
}

pub(super) trait StreamCovariance: Sized {
    fn version(&self) -> &str;
    fn reserve(assets: usize) -> Result<usize, LabError>;
    fn retained(&self) -> Result<usize, LabError>;
    fn build(returns: &DailyReturnSnapshot, at: Timestamp, cap: usize) -> Result<Self, LabError>;
    fn solve(
        &self,
        input: SolveInputs<'_>,
    ) -> Result<alfars_book::LongOnlyControlOutput, alfars_book::FeasibilityError>;
}

impl StreamCovariance for CovarianceView {
    fn version(&self) -> &str {
        &self.version
    }
    fn reserve(assets: usize) -> Result<usize, LabError> {
        covariance_workspace(assets)
    }
    fn retained(&self) -> Result<usize, LabError> {
        Self::reserve(self.asset_keys.len())
    }
    fn build(returns: &DailyReturnSnapshot, at: Timestamp, cap: usize) -> Result<Self, LabError> {
        let expected = Self::reserve(returns.asset_keys().len())?
            .checked_add(
                returns
                    .logical_owner_bytes()
                    .map_err(|e| resource(e.to_string()))?,
            )
            .ok_or_else(|| resource("Opt dense construction overflow"))?;
        if expected > cap {
            return Err(resource("Opt dense covariance construction exceeds cap"));
        }
        RiskService::new()
            .ledoit_wolf_covariance(
                &LedoitWolfDeclaration {
                    lookback_sessions: 60,
                    minimum_observations: 60,
                },
                returns,
                at,
            )
            .map_err(|e| invalid(e.to_string()))
    }
    fn solve(
        &self,
        input: SolveInputs<'_>,
    ) -> Result<alfars_book::LongOnlyControlOutput, alfars_book::FeasibilityError> {
        let request = LongOnlyControlInput {
            asset_keys: input.asset_keys,
            target_positions: input.target_positions,
            previous_weights: input.previous,
            covariance: self,
            neutrality: input.neutrality,
            controls: input.controls,
            max_task_allocation_bytes: input.cap,
        };
        if input.support.is_some() {
            solve_long_only_controls_with_pins(&request, input.support)
        } else {
            solve_long_only_controls(&request)
        }
    }
}

impl StreamCovariance for CompactCovarianceView {
    fn version(&self) -> &str {
        self.version()
    }
    fn reserve(assets: usize) -> Result<usize, LabError> {
        compact_covariance_workspace(assets)
    }
    fn retained(&self) -> Result<usize, LabError> {
        self.logical_owner_bytes()
            .map_err(|e| resource(e.to_string()))
    }
    fn build(returns: &DailyReturnSnapshot, at: Timestamp, cap: usize) -> Result<Self, LabError> {
        let covariance = RiskService::new()
            .compact_ledoit_wolf_covariance(
                &LedoitWolfDeclaration {
                    lookback_sessions: 60,
                    minimum_observations: 60,
                },
                returns,
                at,
                cap,
            )
            .map_err(|e| invalid(e.to_string()))?;
        if covariance.input_fingerprint() != returns.fingerprint() {
            return Err(invalid("compact covariance return lineage differs"));
        }
        Ok(covariance)
    }
    fn solve(
        &self,
        input: SolveInputs<'_>,
    ) -> Result<alfars_book::LongOnlyControlOutput, alfars_book::FeasibilityError> {
        alfars_book::solve_compact_long_only_controls(
            &alfars_book::CompactLongOnlyControlInput {
                asset_keys: input.asset_keys,
                target_positions: input.target_positions,
                previous_weights: input.previous,
                covariance: self,
                neutrality: input.neutrality,
                controls: input.controls,
                max_task_allocation_bytes: input.cap,
            },
            input.support,
        )
    }
}

pub(super) fn compact_covariance_workspace(assets: usize) -> Result<usize, LabError> {
    // Centered 60-session returns, column scratch, axis and provenance/hash
    // metadata; the borrowed Data return owner is charged separately.
    assets
        .checked_mul(60 * 16 + 4096)
        .and_then(|v| v.checked_add(1024 * 1024))
        .ok_or_else(|| resource("Opt compact covariance workspace overflow"))
}

pub(super) struct StreamOutput {
    pub kernel: SerialMatrixOutput,
    pub trace: ControlledMatrixTrace,
    pub diagnostics: Vec<serde_json::Value>,
    pub pure_pnl: Vec<f64>,
    pub pure_cumulative: Vec<f64>,
    pub style_names: Vec<String>,
}

struct StagedDay {
    benchmark: Vec<f64>,
    industries: Vec<String>,
    styles: Vec<Option<f64>>,
    asset_keys: Vec<u64>,
    style_names: Vec<String>,
    diagnostic: serde_json::Value,
    pure_pnl: [f64; 7],
}

pub(super) fn report_reserve(decisions: usize, assets: usize) -> Result<usize, LabError> {
    if !(2..=252).contains(&decisions) || !(2..=500).contains(&assets) {
        return Err(resource("bounded controlled Opt report axes exceeded"));
    }
    // Full JSON return flags, trace and assembly copies; separately reserve the
    // <=32 staged benchmark/style owners. No covariance is retained per date.
    let row = report_row_reserve(assets)?;
    decisions
        .checked_add(decisions.min(32))
        .and_then(|v| v.checked_mul(row))
        .ok_or_else(|| resource("Opt report reserve overflow"))
}

fn report_row_reserve(assets: usize) -> Result<usize, LabError> {
    assets
        .checked_mul(96 * size_of::<serde_json::Value>() + 8192)
        .and_then(|v| v.checked_add(4096))
        .ok_or_else(|| resource("Opt report reserve overflow"))
}

pub(super) fn check_stage_metadata(industries: &[String], text: &[&str]) -> Result<(), LabError> {
    // Bound copies before allocating them. Staging keeps only these compact
    // arrays, never the full benchmark source history or DailyStyleReport.
    // The bound also covers industry-key copies in the final JSON report,
    // return-flag Values, map/vector nodes and subsequent serialization copies.
    let text_bytes = industries
        .iter()
        .map(String::as_str)
        .chain(text.iter().copied())
        .try_fold(0usize, |sum, s| sum.checked_add(s.len()))
        .ok_or_else(|| resource("Opt staged metadata overflow"))?;
    let bytes = industries
        .len()
        .checked_mul(96 * size_of::<serde_json::Value>() + 1024)
        .and_then(|v| text_bytes.checked_mul(8).and_then(|s| v.checked_add(s)))
        .and_then(|v| v.checked_add(16 * 1024))
        .ok_or_else(|| resource("Opt staged metadata overflow"))?;
    if bytes > report_row_reserve(industries.len())? {
        return Err(resource("Opt staged/report metadata exceeds reserved row"));
    }
    Ok(())
}

pub(super) fn covariance_workspace(assets: usize) -> Result<usize, LabError> {
    // LW simultaneously owns centered returns, empirical/covariance matrices,
    // construction copies, axis metadata and validation/hash workspaces.
    assets
        .checked_mul(assets)
        .and_then(|v| v.checked_mul(64))
        .and_then(|v| {
            assets
                .checked_mul(60 * 64 + 4096)
                .and_then(|x| v.checked_add(x))
        })
        .and_then(|v| v.checked_add(1024 * 1024))
        .ok_or_else(|| resource("Opt covariance workspace overflow"))
}

#[cfg(test)]
pub(super) fn prepare(
    input: alfars_data::legacy::research::DailyStyleInput,
    axis: &[u64],
    declaration: &DailyStyleDeclaration,
    cap: usize,
) -> Result<RiskDay, LabError> {
    if input.benchmark_universe().benchmark().asset_keys() != axis {
        return Err(invalid(format!(
            "Opt Risk membership differs at {:?}",
            input.at()
        )));
    }
    let dense = covariance_workspace(axis.len())?;
    let universe_bytes = input
        .benchmark_universe()
        .logical_owner_bytes()
        .map_err(|e| resource(e.to_string()))?;
    let return_grant = cap
        .checked_sub(dense)
        .and_then(|v| v.checked_sub(universe_bytes))
        .ok_or_else(|| resource("Opt Risk date exceeds cap"))?;
    let returns = input
        .daily_returns(60, 60, return_grant)
        .map_err(|e| invalid(e.to_string()))?;
    let return_bytes = returns
        .logical_owner_bytes()
        .map_err(|e| resource(e.to_string()))?;
    // daily_returns accounts its input and scratch. Check that its retained
    // result also coexists with the input and dense LW workspace before LW.
    input
        .estimated_allocation_bytes()
        .checked_add(return_bytes)
        .filter(|v| *v <= return_grant)
        .ok_or_else(|| resource("Opt input and returns exceed cap"))?;
    let covariance = RiskService::new()
        .ledoit_wolf_covariance(
            &LedoitWolfDeclaration {
                lookback_sessions: 60,
                minimum_observations: 60,
            },
            &returns,
            input.at(),
        )
        .map_err(|e| invalid(e.to_string()))?;
    let pure_grant = return_grant
        .checked_sub(return_bytes)
        .ok_or_else(|| resource("Opt pure portfolio workspace exceeds cap"))?;
    let pure = RiskService::new()
        .pure_style_portfolios(&input, declaration, pure_grant)
        .map_err(|e| invalid(e.to_string()))?;
    Ok(RiskDay {
        benchmark_pins: false,
        universe: input.benchmark_universe().clone(),
        pure,
        returns,
        covariance,
    })
}

#[cfg(test)]
pub(super) fn prepare_with_pins(
    input: &alfars_data::legacy::research::DailyStyleInput,
    axis: &[u64],
    declaration: &DailyStyleDeclaration,
    cap: usize,
) -> Result<RiskDay, LabError> {
    prepare_pinned::<CovarianceView>(input, axis, declaration, cap)
}

pub(super) fn prepare_compact_with_pins(
    input: &alfars_data::legacy::research::DailyStyleInput,
    axis: &[u64],
    declaration: &DailyStyleDeclaration,
    cap: usize,
) -> Result<RiskDay<CompactCovarianceView>, LabError> {
    prepare_pinned::<CompactCovarianceView>(input, axis, declaration, cap)
}

fn prepare_pinned<C: StreamCovariance>(
    input: &alfars_data::legacy::research::DailyStyleInput,
    axis: &[u64],
    declaration: &DailyStyleDeclaration,
    cap: usize,
) -> Result<RiskDay<C>, LabError> {
    if input.benchmark_universe().benchmark().asset_keys() != axis {
        return Err(invalid(format!(
            "Opt Risk membership differs at {:?}",
            input.at()
        )));
    }
    let covariance_reserve = C::reserve(axis.len())?;
    let universe_bytes = input
        .benchmark_universe()
        .logical_owner_bytes()
        .map_err(|e| resource(e.to_string()))?;
    let pure_grant = cap
        .checked_sub(covariance_reserve)
        .and_then(|v| v.checked_sub(universe_bytes))
        .ok_or_else(|| resource("Opt Risk date exceeds cap"))?;
    let pure = RiskService::new()
        .pure_style_portfolios_with_pins(input, declaration, pure_grant)
        .map_err(|e| invalid(e.to_string()))?;
    // Pure's conservative estimate already includes input and scratch. Keep it
    // reserved while Data creates the supported return owner and LW consumes it.
    let return_grant = pure_grant
        .checked_sub(pure.estimated_allocation_bytes())
        .ok_or_else(|| resource("Opt pure and returns exceed cap"))?;
    let returns = if pure.supported_rows().len() == axis.len() {
        input.daily_returns(60, 60, return_grant)
    } else {
        let keys: Vec<_> = pure.supported_rows().iter().map(|&i| axis[i]).collect();
        input.daily_returns_for_assets(&keys, 60, 60, return_grant)
    }
    .map_err(|e| invalid(e.to_string()))?;
    let return_bytes = returns
        .logical_owner_bytes()
        .map_err(|e| resource(e.to_string()))?;
    input
        .estimated_allocation_bytes()
        .checked_add(return_bytes)
        .filter(|v| *v <= return_grant)
        .ok_or_else(|| resource("Opt input and supported returns exceed cap"))?;
    let covariance = C::build(
        &returns,
        input.at(),
        covariance_reserve
            .checked_add(return_bytes)
            .ok_or_else(|| resource("Opt covariance construction overflow"))?,
    )?;
    Ok(RiskDay {
        benchmark_pins: true,
        universe: input.benchmark_universe().clone(),
        pure,
        returns,
        covariance,
    })
}

fn retained_day<C: StreamCovariance>(day: &RiskDay<C>) -> Result<usize, LabError> {
    // Pure's estimate includes its released input/scratch: conservative when
    // reusing the remaining date allowance for the solver.
    day.pure
        .estimated_allocation_bytes()
        .checked_add(
            day.returns
                .logical_owner_bytes()
                .map_err(|e| resource(e.to_string()))?,
        )
        .and_then(|v| v.checked_add(day.covariance.retained().ok()?))
        .and_then(|v| v.checked_add(day.universe.logical_owner_bytes().ok()?))
        .ok_or_else(|| resource("Opt retained Risk date overflow"))
}

fn realized(day: &mut StagedDay, position: &[f64], close: &[f64]) {
    let m = position.len();
    let total: f64 = (0..m).map(|i| position[i] * close[i]).sum();
    let weights: Vec<_> = (0..m)
        .map(|i| {
            if total == 0.0 {
                0.0
            } else {
                position[i] * close[i] / total
            }
        })
        .collect();
    let active: Vec<_> = weights
        .iter()
        .zip(&day.benchmark)
        .map(|(w, b)| w - b)
        .collect();
    let mut industries = BTreeMap::<String, f64>::new();
    for (industry, value) in day.industries.iter().zip(&active) {
        *industries.entry(industry.clone()).or_default() += value;
    }
    let mut unavailable = vec![Vec::new(); 7];
    let styles: Vec<_> = (0..7)
        .map(|j| {
            let value = (0..m)
                .map(|i| match day.styles[i * 7 + j] {
                    Some(value) => active[i] * value,
                    None => {
                        if active[i] != 0.0 {
                            unavailable[j].push(day.asset_keys[i]);
                        }
                        0.0
                    }
                })
                .sum::<f64>();
            unavailable[j].is_empty().then_some(value)
        })
        .collect();
    day.diagnostic["realized_weights"] = serde_json::json!(weights);
    day.diagnostic["realized_industry_active"] = serde_json::json!(industries);
    day.diagnostic["realized_style_active"] = serde_json::json!(styles);
    day.diagnostic["realized_style_unavailable_asset_keys"] = serde_json::json!(unavailable);
}

#[cfg(test)]
pub(super) fn run(
    market: ControlledChunkInput<'_>,
    target_positions: &[f64],
    cost: &alfars_executor::MatrixCostDecl,
    cap: usize,
    prepare: &mut dyn FnMut(usize, usize) -> Result<RiskDay, LabError>,
) -> Result<StreamOutput, LabError> {
    run_covariance(market, target_positions, cost, cap, prepare)
}

pub(super) fn run_compact(
    market: ControlledChunkInput<'_>,
    target_positions: &[f64],
    cost: &alfars_executor::MatrixCostDecl,
    cap: usize,
    prepare: &mut dyn FnMut(usize, usize) -> Result<RiskDay<CompactCovarianceView>, LabError>,
) -> Result<StreamOutput, LabError> {
    run_covariance(market, target_positions, cost, cap, prepare)
}

fn run_covariance<C: StreamCovariance>(
    market: ControlledChunkInput<'_>,
    target_positions: &[f64],
    cost: &alfars_executor::MatrixCostDecl,
    cap: usize,
    prepare: &mut dyn FnMut(usize, usize) -> Result<RiskDay<C>, LabError>,
) -> Result<StreamOutput, LabError> {
    let n = market.dates.len();
    let m = market.asset_keys.len();
    // The caller has reserved all result/staging bytes before leasing Data.
    report_reserve(n.saturating_sub(1), m)?;
    if target_positions.len() != (n - 1) * m
        || market.close.len() != n * m
        || market.execution_price.len() != n * m
        || market.tradable_state.len() != n * m
    {
        return Err(invalid("Opt stream axes differ"));
    }
    let callback_workspace_bytes = cap
        .checked_sub(16 * 1024 * 1024)
        .filter(|v| *v > 8 * 1024 * 1024)
        .ok_or_else(|| resource("Opt controlled kernel exceeds cap"))?;
    let mut session = ControlledMatrixSession::new(
        market.asset_keys,
        market.dates,
        market.price_owner,
        *cost,
        cap,
    )
    .map_err(|e| invalid(e.to_string()))?;
    let mut out = StreamOutput {
        kernel: SerialMatrixOutput {
            ret: Vec::with_capacity(n),
            pnl: Vec::with_capacity(n),
            turnover: Vec::with_capacity(n),
        },
        trace: ControlledMatrixTrace::with_capacity(n, m),
        diagnostics: Vec::with_capacity(n - 1),
        pure_pnl: vec![0.0; n * 7],
        pure_cumulative: vec![0.0; n * 7],
        style_names: Vec::new(),
    };
    let controls = controls();
    let mut start = 0;
    while start < n - 1 {
        let end = (start + 33).min(n);
        let mut staged = Vec::with_capacity(end - start - 1);
        let chunk = session.run_chunk(ControlledChunkInput {
            dates: &market.dates[start..end], asset_keys: market.asset_keys, price_owner: market.price_owner,
            close: &market.close[start*m..end*m], execution_price: &market.execution_price[start*m..end*m],
            tradable_state: &market.tradable_state[start*m..end*m],
            share_exchange: None,
        }, ControlledChunkBudget { available_bytes: cap, callback_workspace_bytes },
        &mut |t, previous, callback_grant| {
            let convert = |e: LabError| alfars_executor::ExecError::Internal(format!("Opt decision {t}: {e:?}"));
            let row_grant = callback_grant - 8 * 1024 * 1024;
            let day = prepare(t, row_grant).map_err(convert)?;
            let style_names = day.pure.styles().style_names();
            let mut text: Vec<_> = style_names.iter().map(String::as_str).collect();
            text.extend([
                day.pure.styles().fingerprint(), day.pure.fingerprint(), day.universe.fingerprint(),
                day.covariance.version(), day.returns.fingerprint(),
                day.returns.parent_fingerprint().unwrap_or(""),
            ]);
            check_stage_metadata(day.universe.industries().industries(), &text).map_err(convert)?;
            let qp_grant = row_grant.checked_sub(retained_day(&day).map_err(convert)?)
                .ok_or_else(|| alfars_executor::ExecError::ResourceLimit("Opt Risk and solver exceed cap".into()))?;
            let styles = if day.benchmark_pins { day.pure.supported_exposures() }
                else { day.pure.styles().complete_exposures() }
                .map_err(|e| alfars_executor::ExecError::Internal(e.to_string()))?;
            let solved = day.covariance.solve(SolveInputs {
                asset_keys: market.asset_keys, target_positions: &target_positions[(t-1)*m..t*m],
                previous: (t>1).then_some(previous),
                neutrality: NeutralityInputs { industries: day.universe.industries(), benchmark: day.universe.benchmark(), styles: &styles },
                controls: &controls, cap: qp_grant,
                support: day.benchmark_pins.then_some(&day.pure),
            })
            .map_err(|e| alfars_executor::ExecError::Internal(format!("Opt decision {t}: {e:?}")))?;
            let diagnostic = serde_json::json!({
                "date":market.dates[t].days(), "objective":solved.objective,
                "target_one_way_turnover":solved.one_way_turnover,
                "target_industry_active":solved.industry_active, "target_style_active":solved.style_active,
                "target_max_violation":solved.max_constraint_violation,"iterations":solved.iterations,
                "qp_allocation_bytes":solved.allocation_bytes,
                "numerical_zero_count":solved.numerical_zero_count, "numerical_zero_mass":solved.numerical_zero_mass,
                "pure_gross":day.pure.gross_weights(), "pure_exposure_error":day.pure.max_exposure_error(),
                "style_values":day.pure.styles().values(), "style_missing_reasons":day.pure.styles().missing_reasons(),
                "supported_asset_keys":styles.asset_keys(),
                "pinned_asset_keys":market.asset_keys.iter().enumerate()
                    .filter(|(i,_)| day.pure.supported_rows().binary_search(i).is_err())
                    .map(|(_,key)| *key).collect::<Vec<_>>(),
                "risk_sources":{
                    "styles":day.pure.styles().fingerprint(),"pure":day.pure.fingerprint(),
                    "benchmark_universe":day.universe.fingerprint(),"covariance":day.covariance.version(),
                    "returns":day.returns.fingerprint(),"return_parent":day.returns.parent_fingerprint(),
                    "return_dates":day.returns.dates().iter().map(|d| d.days()).collect::<Vec<_>>(),
                    "return_asset_keys":day.returns.asset_keys(),
                    "suspension_derived_returns":day.returns.suspension_derived(),"available_return_count":day.returns.available_count(),
                },
            });
            let mut pure_pnl = [0.0; 7];
            for (k, value) in pure_pnl.iter_mut().enumerate() {
                *value = (0..m).map(|i| day.pure.weights()[i*7+k]
                    * (market.close[t*m+i] / market.close[(t-1)*m+i] - 1.0)).sum();
            }
            staged.push(StagedDay {
                benchmark: day.universe.benchmark().unit_weights().to_vec(),
                industries: day.universe.industries().industries().to_vec(),
                styles: day.pure.styles().values().to_vec(), asset_keys: market.asset_keys.to_vec(),
                style_names: style_names.to_vec(), diagnostic, pure_pnl,
            });
            // The pure weights, covariance owner and return matrix drop here.
            Ok(solved.weights)
        }).map_err(|e| invalid(format!("controlled T2: {e:?}")))?;
        if chunk.first_original_row != start
            || session.last_completed_row() != Some(end - 1)
            || staged.len() != end - start - 1
        {
            return Err(invalid("controlled Risk chunk chronology differs"));
        }
        let skip = usize::from(!chunk.includes_initial_anchor);
        out.kernel.ret.extend_from_slice(&chunk.output.ret[skip..]);
        out.kernel.pnl.extend_from_slice(&chunk.output.pnl[skip..]);
        out.kernel
            .turnover
            .extend_from_slice(&chunk.output.turnover[skip..]);
        out.trace.append_chunk(&chunk.trace, skip, m);
        for (offset, mut day) in staged.into_iter().enumerate() {
            let t = start + offset + 1;
            realized(
                &mut day,
                &chunk.trace.positions[(offset + 1) * m..(offset + 2) * m],
                &market.close[t * m..(t + 1) * m],
            );
            if out.style_names.is_empty() {
                out.style_names = day.style_names;
            }
            for (k, value) in day.pure_pnl.into_iter().enumerate() {
                out.pure_pnl[t * 7 + k] = value;
                out.pure_cumulative[t * 7 + k] = out.pure_cumulative[(t - 1) * 7 + k] + value;
            }
            out.diagnostics.push(day.diagnostic);
        }
        eprintln!("OPT_RISK_EXECUTED {}/{}", end - 1, n - 1);
        start = end - 1;
    }
    Ok(out)
}
