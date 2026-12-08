//! Read-only evidence for the first CR181 Opt return-history rejection.
use super::*;
use alfars_data::FieldName;
use alfars_contracts::market::missing::MissingReason;
use alfars_risk::{DailyStyleDeclaration, RiskService};
use alfars_core::time::VisibilityCtx;

const GRANT: usize = 9 * 1024 * 1024 * 1024;
const OUTPUT_LIMIT: usize = 16 * 1024 * 1024;

struct BoundedOutput {
    writer: BufWriter<File>,
    remaining: usize,
}

impl Write for BoundedOutput {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        if bytes.len() > self.remaining {
            return Err(std::io::Error::other("diagnostic output exceeds 16 MiB"));
        }
        self.writer.write_all(bytes)?;
        self.remaining -= bytes.len();
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.writer.flush()
    }
}

fn record(output: &mut BoundedOutput, value: &impl serde::Serialize) {
    serde_json::to_writer(&mut *output, value).unwrap();
    output.write_all(b"\n").unwrap();
}

#[test]
#[ignore = "requires the preserved genuine CR181 plan and accepted Data configuration"]
fn first_opt_return_history_real() -> Result<(), Box<dyn std::error::Error>> {
    let root = PathBuf::from(std::env::var_os("ALFARS_TEST_OPT_HISTORY_ROOT").unwrap());
    let plan_path = PathBuf::from(std::env::var_os("ALFARS_TEST_OPT_HISTORY_PLAN").unwrap());
    assert!(std::fs::metadata(&plan_path).unwrap().len() <= OUTPUT_LIMIT as u64);
    let plan: crate::StratCatalogPlanSummary =
        serde_json::from_reader(BufReader::new(File::open(&plan_path).unwrap())).unwrap();
    let mut lab = lab(&root);
    let context = lab.research_ctx().unwrap();
    let cutoff_fingerprint = alfars_mine::source::simple_hash(&format!(
        "{:?}|{}",
        context.cutoff(),
        context.generation()
    ))
    .to_string();
    assert_eq!(cutoff_fingerprint, plan.cutoff_fingerprint);
    assert_eq!(
        lab.load_universes().unwrap().get(&plan.universe.name),
        Some(&plan.universe)
    );
    let declaration = DailyStyleDeclaration {
        verified_suspensions: true,
        suspension_warmup_sessions: 252,
        estimate_ipo_momentum: true,
        clip_suspended_zero_liquidity: true,
        ..Default::default()
    };
    let sessions = declaration.history_sessions().unwrap();
    assert_eq!(sessions, 505);
    let day = Date::from_civil(2019, 12, 12).unwrap();
    let at = Timestamp::from_micros(day.days() as u64 * 86_400_000_000 + 3_600_000_000);
    let env = lab.data_env.as_mut().unwrap();
    // The actual first decision starts with no holdings. Data acquires E and B.
    println!("OPT_HISTORY_DIAGNOSTIC acquiring decision=2019-12-12 sessions={sessions}");
    let history = env
        .env
        .daily_style_projection_history(
            &env.pool,
            &VisibilityCtx::Research(context),
            &plan.universe,
            &[at],
            sessions,
            &[],
            GRANT - OUTPUT_LIMIT,
        )
        .unwrap();
    let history_bytes = history.retained_budget();
    let day_grant = GRANT.checked_sub(OUTPUT_LIMIT + history_bytes).unwrap();
    let projection = history.projection(0, &[], day_grant).unwrap();
    let style_grant = day_grant
        .checked_sub(projection.estimated_allocation_bytes())
        .unwrap();
    let styles = RiskService::new()
        .projected_daily_styles(&projection, &declaration, style_grant)
        .unwrap();
    let residual = style_grant
        .checked_sub(styles.estimated_allocation_bytes())
        .unwrap();
    let input = projection.observations();
    let panel = input.panel();
    let n = panel.instruments().len();
    let h = panel.dates().len();
    // This reserve covers the effective channel, selected indices and small records.
    let scratch = h
        .checked_mul(n)
        .unwrap()
        .checked_mul(8 + std::mem::size_of::<Option<MissingReason>>() + 1)
        .unwrap()
        .checked_add(n.checked_mul(256).unwrap())
        .unwrap()
        .checked_add(1024 * 1024)
        .unwrap();
    assert!(
        scratch <= residual,
        "diagnostic scratch exceeds remaining grant"
    );
    let rows = styles.covariance_rows(&projection).unwrap();
    let assets: Vec<_> = rows.iter().map(|&i| styles.asset_keys()[i]).collect();
    // Run the unchanged admission first; its temporary channel is dropped on Err.
    let admission_error = projection
        .daily_returns_for_assets(&assets, 60, 60, residual)
        .err()
        .expect("the preserved first-decision rejection must reproduce");
    let error_text = format!("{admission_error:?}");
    let channel = alfars_data::legacy::research::daily_styles::effective_channel(input, "close")?;
    let valid = |t: usize, i: usize| {
        let j = t * n + i;
        channel.missing[j].is_none() && channel.values[j].is_finite() && channel.values[j] > 0.0
    };
    let mut available = 0;
    let mut breaking_pair = None;
    for t in (1..h).rev() {
        if rows.iter().any(|&i| !valid(t - 1, i) || !valid(t, i)) {
            breaking_pair = Some(t);
            break;
        }
        available += 1;
    }
    let broken = breaking_pair.expect("missing boundary required for this diagnostic");
    let field = FieldName::new("close");
    let raw = panel.field_values(&field).unwrap();
    let missing = panel.field_missing(&field).unwrap();
    let support = input.suspension_support().unwrap();
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(root.join("return-history.jsonl"))
        .unwrap();
    let mut output = BoundedOutput {
        writer: BufWriter::with_capacity(64 * 1024, file),
        remaining: OUTPUT_LIMIT,
    };
    record(
        &mut output,
        &serde_json::json!({
            "kind":"header", "plan_id":plan.plan_id, "plan_path":plan_path,
            "cutoff_fingerprint":cutoff_fingerprint, "universe":plan.universe,
            "compiled_source":Some(alfars_core::provenance::source_build_id()), "decision":at,
            "history_sessions_requested":sessions,"history":history.allocation_geometry(),
            "history_first":panel.dates().first(),"history_last":panel.dates().last(),
            "projection_fingerprint":projection.fingerprint(),"observation_fingerprint":input.fingerprint(),
            "style_fingerprint":styles.fingerprint(),"style_names":styles.style_names(),
            "benchmark_fingerprint":projection.benchmark_universe().benchmark().fingerprint(),
            "suspension_fingerprint":support.fingerprint(),"declaration":declaration,
            "projection_assets":n,"covariance_assets":assets.len(),
            "native_error":error_text,"independent_complete_pairs":available,
            "breaking_pair":[panel.dates()[broken-1],panel.dates()[broken]],
            "history_bytes":history_bytes,"projection_bytes":projection.estimated_allocation_bytes(),
            "style_bytes":styles.estimated_allocation_bytes(),"scratch_bound":scratch,
            "diagnostic_grant":GRANT,"output_limit":OUTPUT_LIMIT,
            "initial_held_count":projection.held_rows().len(),"complete":false
        }),
    );
    let mut offenders = 0;
    for &i in &rows {
        let offending = !valid(broken - 1, i) || !valid(broken, i);
        record(
            &mut output,
            &serde_json::json!({
                "kind":"asset","id":assets[rows.binary_search(&i).unwrap()],
                "symbol":styles.symbols()[i],"row":i,"offending":offending,
                "eligible":projection.eligible_rows().binary_search(&i).is_ok(),
                "benchmark_member":projection.benchmark_universe().pool_snapshot().members
                    .contains(&panel.instruments()[i]),
                "benchmark_weight":projection.benchmark_weights()[i],
                "age_eligible":projection.age_eligible()[i],
                "style_observation_counts":&styles.observation_counts()[i*7..(i+1)*7],
                "style_raw_values":&styles.raw_values()[i*7..(i+1)*7]
            }),
        );
        if !offending {
            continue;
        }
        offenders += 1;
        for t in h.saturating_sub(62)..h {
            let j = t * n + i;
            record(
                &mut output,
                &serde_json::json!({
                    "kind":"cell","id":styles.asset_keys()[i],"symbol":styles.symbols()[i],
                    "date":panel.dates()[t],"raw":raw[j],"raw_debug":format!("{:?}",raw[j]),
                    "raw_missing":missing[j],"effective":channel.values[j],
                    "effective_debug":format!("{:?}",channel.values[j]),
                    "effective_missing":channel.missing[j],"derived":channel.derived[j],
                    "whole_day_suspension":support.whole_day[j],
                    "before_listing":support.before_listing[j],"support_known":support.known[j],
                    "break_boundary":t==broken || t+1==broken
                }),
            );
        }
    }
    record(
        &mut output,
        &serde_json::json!({"kind":"complete","offenders":offenders,
        "covariance_assets":assets.len(),"independent_complete_pairs":available}),
    );
    output.flush().unwrap();
    output.writer.get_ref().sync_all().unwrap();
    assert_eq!(
        available, 50,
        "this single-date acquisition must match the failed replay"
    );
    assert!(error_text.contains(&format!("available={available}, required=60")));
    println!(
        "OPT_HISTORY_DIAGNOSTIC complete available={available} required=60 offenders={offenders}"
    );
    Ok(())
}
