//! Complete source equations against independently checked native Python outputs.

use super::*;
use crate::eval::PreparedEvalRequest;
use crate::kernels::ts as kernels;
use crate::parser::parse_checked_program;

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_unresolved_candidates_match_native() {
    for subset in ["A", "B"] {
        for view in ["head96", "restart51_96", "tail96"] {
            let view = format!("{subset}_{view}");
            compare_genuine_subset_packet(
                &format!("multilayer_candidates_{view}_compact.json"),
                "expr-multilayer-candidates-compact-v1",
                "ALL",
                &view,
                (3, 24, 168),
            );
        }
    }
    for view in ["head96", "restart51_96", "tail96"] {
        compare_genuine_subset_packet(
            &format!("turnover_candidates_{view}_compact.json"),
            "expr-turnover-candidates-compact-v1",
            "ALL",
            view,
            (1, 4, 24),
        );
    }
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_abnormal_financial_primary_compact_matches_native() {
    for view in ["head48", "restart51_48", "tail48"] {
        compare_genuine_subset_packet(
            &format!("abnormal_financial_primary_{view}_compact.json"),
            "expr-abnormal-financial-primary-compact-v1",
            "ALL",
            view,
            (1, 4, 64),
        );
    }
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_valuation_ecm_primary_compact_matches_native() {
    for view in ["head720", "restart51_720", "tail720"] {
        compare_genuine_subset_packet(
            &format!("valuation_ecm_primary_{view}_compact.json"),
            "expr-valuation-ecm-primary-compact-v1",
            "ALL",
            view,
            (1, 2, 42),
        );
    }
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_retail_panic_compact_matches_native() {
    for view in ["head96", "restart51_96", "tail96"] {
        compare_genuine_subset_packet(
            &format!("retail_panic_{view}_compact.json"),
            "expr-retail-panic-compact-v1",
            "ALL",
            view,
            (1, 4, 40),
        );
    }
}

const CS_OLS_NAMES: [&str; 4] = [
    "cs_ols_slope",
    "cs_ols_intercept",
    "cs_ols_fitted",
    "cs_ols_residual",
];

const TREND_REFERENCE_SYMBOLS: [&str; 13] = [
    "000858.SZ",
    "600028.SH",
    "600036.SH",
    "600519.SH",
    "600900.SH",
    "601088.SH",
    "601318.SH",
    "601328.SH",
    "601398.SH",
    "601628.SH",
    "601857.SH",
    "601939.SH",
    "601988.SH",
];
const TREND_REFERENCE_FIELDS: [&str; 2] = ["close", "open"];

fn real_trend_reference_panel() -> (Panel, DatasetRegistry) {
    real_field_panel(
        "complete trend thirteen-member query",
        &TREND_REFERENCE_FIELDS,
        alfars_data::testkit::tushare_daily_ohlc_symbols_window(
            "complete trend thirteen-member query",
            Date::from_civil(2010, 1, 4).unwrap(),
            Date::from_civil(2024, 6, 14).unwrap(),
            &TREND_REFERENCE_SYMBOLS,
        ),
    )
}

fn trend_reference_input(panel: &Panel, registry: &DatasetRegistry) -> serde_json::Value {
    assert_eq!(panel.version().price_basis(), PanelPriceBasis::Raw);
    assert_eq!(panel.dates().len(), 3508);
    assert_eq!(panel.instruments().len(), 13);
    assert_eq!(panel.fields(), &TREND_REFERENCE_FIELDS.map(FieldName::new));
    let dates: Vec<_> = panel
        .dates()
        .iter()
        .map(|date| date.date().as_naive().format("%Y-%m-%d").to_string())
        .collect();
    assert_eq!(dates.first().unwrap(), "2010-01-04");
    assert_eq!(dates.last().unwrap(), "2024-06-14");
    let instruments: Vec<_> = panel
        .instruments()
        .iter()
        .map(|instrument| {
            let symbol = TREND_REFERENCE_SYMBOLS
                .iter()
                .find(|symbol| {
                    alfars_data::storage::sources::stable_instrument_id(symbol) == *instrument
                })
                .unwrap();
            serde_json::json!({"symbol":symbol,"instrument_id_u64":instrument.as_u64().to_string()})
        })
        .collect();
    let mut values = serde_json::Map::new();
    for field in TREND_REFERENCE_FIELDS {
        let plane = panel.field_values(&FieldName::new(field)).unwrap();
        let missing = panel.field_missing(&FieldName::new(field)).unwrap();
        assert!(
            plane
                .iter()
                .zip(missing)
                .all(|(v, m)| m.is_some() || (v.is_finite() && *v > 0.0))
        );
        values.insert(
            field.into(),
            serde_json::json!(plane.iter().zip(missing).map(|(v,m)|
            serde_json::json!({"value_f64_bits":format!("{:016x}",v.to_bits()),"missing_reason":m})
        ).collect::<Vec<_>>()),
        );
    }
    let stable = alfars_data::legacy::research::StablePanelVersion::from_runtime(
        panel.version(),
        panel.dates(),
        panel.instruments(),
        registry,
        "1d",
        None,
        None,
    )
    .unwrap();
    let wire = panel.core().to_wire();
    let replay = stable.try_into_panel(&wire, registry).unwrap();
    assert_eq!(replay.core(), panel.core());
    assert_eq!(replay.version(), panel.version());
    assert_eq!(replay.marks(), panel.marks());
    serde_json::json!({
        "schema":"expr-reference-trend13-input-v1",
        "data_query":{"start":"2010-01-04","end":"2024-06-14","frequency":"1d","price_basis":"Raw","fields":TREND_REFERENCE_FIELDS},
        "row_axis":{"values":dates},"instrument_axis":{"values":instruments},
        "values":values,"stable_panel_version":stable,"panel_wire":wire,"quality_marks":panel.marks(),
    })
}

#[test]
#[ignore = "explicit reviewed genuine Data carrier export"]
fn expr_reference_trend13_carrier_export() {
    let (panel, registry) = real_trend_reference_panel();
    let carrier = trend_reference_input(&panel, &registry);
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/golden/expr_corpus/trend13_ohlcv_carrier.json");
    let mut output = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)
        .unwrap();
    serde_json::to_writer(&mut output, &carrier).unwrap();
    println!(
        "trend Data carrier: 3508 actual dates, 13 instruments, 2 raw fields; wire/version/marks replay exactly"
    );
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_trend_complete_case_compact_matches_native() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/golden/expr_corpus");
    let carrier: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join("trend13_ohlcv_carrier.json")).unwrap())
            .unwrap();
    let packet: serde_json::Value = serde_json::from_slice(
        &std::fs::read(root.join("trend_complete_case_compact.json")).unwrap(),
    )
    .unwrap();
    let (panel, registry) = real_trend_reference_panel();
    assert_eq!(trend_reference_input(&panel, &registry), carrier);
    assert_eq!(packet["schema"], "expr-trend-complete-case-compact-v1");
    assert_eq!(packet["row_axis"], carrier["row_axis"]);
    assert_eq!(packet["instrument_axis"], carrier["instrument_axis"]);
    compare_compact_packet_panel(&packet, &panel, (2, 4, 196));
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_literal_bid_flow_compact_matches_native() {
    for view in ["head96", "restart51_96", "tail96"] {
        compare_genuine_subset_packet(
            &format!("literal_bid_flow_{view}_compact.json"),
            "expr-literal-bid-flow-compact-v1",
            "ALL",
            view,
            (2, 8, 124),
        );
    }
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_primary_qmj_compact_matches_native() {
    for view in ["full", "restart51"] {
        compare_genuine_subset_packet(
            &format!("primary_qmj_{view}_compact.json"),
            "expr-primary-qmj-compact-v1",
            "ALL",
            view,
            (1, 2, 130),
        );
    }
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_neutralized_trend_compact_matches_native() {
    compare_genuine_trend_queries(
        "neutralized_trend",
        "expr-neutralized-trend-compact-v1",
        (1, 2, 116),
    );
}

fn compare_genuine_trend_queries(family: &str, schema: &str, expected: (usize, usize, u64)) {
    compare_genuine_trend_windows(
        family,
        schema,
        expected,
        &[
            (
                "full",
                0,
                3508,
                Date::from_civil(2010, 1, 4).unwrap(),
                Date::from_civil(2024, 6, 14).unwrap(),
            ),
            (
                "restart51",
                51,
                3508,
                Date::from_civil(2010, 3, 23).unwrap(),
                Date::from_civil(2024, 6, 14).unwrap(),
            ),
        ],
    );
}

fn compare_genuine_trend_windows(
    family: &str,
    schema: &str,
    expected: (usize, usize, u64),
    windows: &[(&str, usize, usize, Date, Date)],
) {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/golden/expr_corpus");
    let carrier: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join("trend13_ohlcv_carrier.json")).unwrap())
            .unwrap();
    for &(view, start, stop, start_date, end_date) in windows {
        let packet: serde_json::Value = serde_json::from_slice(
            &std::fs::read(root.join(format!("{family}_{view}_compact.json"))).unwrap(),
        )
        .unwrap();
        let (panel, _) = real_field_panel(
            "reference genuine thirteen-member query",
            &TREND_REFERENCE_FIELDS,
            alfars_data::testkit::tushare_daily_ohlc_symbols_window(
                "reference genuine thirteen-member query",
                start_date,
                end_date,
                &TREND_REFERENCE_SYMBOLS,
            ),
        );
        assert_eq!(packet["schema"], schema);
        assert_eq!(packet["instrument_axis"], carrier["instrument_axis"]);
        assert_eq!(panel.dates().len(), stop - start);
        assert_eq!(panel.instruments().len(), 13);
        for (column, instrument) in panel.instruments().iter().enumerate() {
            assert_eq!(
                instrument.as_u64().to_string(),
                carrier["instrument_axis"]["values"][column]["instrument_id_u64"]
                    .as_str()
                    .unwrap(),
            );
        }
        for (row, date) in panel.dates().iter().enumerate() {
            let expected = &carrier["row_axis"]["values"][start + row];
            assert_eq!(&packet["row_axis"]["values"][row], expected);
            assert_eq!(
                date.date().as_naive().format("%Y-%m-%d").to_string(),
                expected.as_str().unwrap()
            );
        }
        for field in TREND_REFERENCE_FIELDS {
            let values = panel.field_values(&FieldName::new(field)).unwrap();
            let reasons = panel.field_missing(&FieldName::new(field)).unwrap();
            for (index, (value, reason)) in values.iter().zip(reasons).enumerate() {
                assert_eq!(
                    serde_json::json!({"value_f64_bits":format!("{:016x}", value.to_bits()), "missing_reason":reason}),
                    carrier["values"][field][start * 13 + index],
                    "{view} {field} input {index}",
                );
            }
        }
        compare_compact_packet_panel(&packet, &panel, expected);
    }
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_informed_flow_compact_matches_native() {
    for view in ["full", "restart51"] {
        compare_genuine_subset_packet(
            &format!("informed_flow_{view}_compact.json"),
            "expr-informed-flow-compact-v1",
            "ALL",
            view,
            (2, 8, 120),
        );
    }
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_time_center_full_compact_matches_native() {
    compare_genuine_trend_queries(
        "time_center_full",
        "expr-time-center-full-compact-v1",
        (1, 8, 304),
    );
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_log_size_orders_compact_matches_native() {
    for view in ["full", "restart51"] {
        compare_genuine_subset_packet(
            &format!("log_size_orders_{view}_compact.json"),
            "expr-log-size-orders-compact-v1",
            "ALL",
            view,
            (6, 24, 1128),
        );
    }
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_log_size_orders_weekly_compact_matches_native() {
    for view in ["full", "restart51"] {
        compare_genuine_subset_packet(
            &format!("log_size_orders_weekly_{view}_compact.json"),
            "expr-log-size-orders-weekly-compact-v1",
            "ALL",
            view,
            (2, 8, 376),
        );
    }
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_small_jump_primary_compact_matches_native() {
    for view in ["head49", "restart51_49", "tail49"] {
        compare_genuine_subset_packet(
            &format!("small_jump_primary_{view}_compact.json"),
            "expr-small-jump-primary-compact-v1",
            "ALL",
            view,
            (2, 4, 64),
        );
    }
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_big_volume_count_compact_matches_native() {
    for view in ["head25", "restart51_25", "tail25"] {
        compare_genuine_subset_packet(
            &format!("big_volume_count_{view}_compact.json"),
            "expr-big-volume-count-compact-v1",
            "ALL",
            view,
            (1, 8, 128),
        );
    }
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_code_neighbor_compact_matches_native() {
    for view in ["full", "restart51"] {
        compare_genuine_subset_packet(
            &format!("code_neighbor_{view}_compact.json"),
            "expr-code-neighbor-compact-v1",
            "ALL",
            view,
            (2, 6, 66),
        );
    }
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_small_order_active_compact_matches_native() {
    for view in ["full", "restart51"] {
        compare_genuine_subset_packet(
            &format!("small_order_active_{view}_compact.json"),
            "expr-small-order-active-compact-v1",
            "ALL",
            view,
            (1, 4, 100),
        );
    }
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_literal_apl_compact_matches_native() {
    for view in ["full", "restart51"] {
        compare_genuine_subset_packet(
            &format!("literal_apl_{view}_compact.json"),
            "expr-literal-apl-compact-v1",
            "ALL",
            view,
            (1, 8, 64),
        );
    }
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_alpha149_compact_matches_native() {
    for view in ["full", "restart51"] {
        compare_genuine_subset_packet(
            &format!("alpha149_{view}_compact.json"),
            "expr-alpha149-compact-v1",
            "ALL",
            view,
            (1, 2, 34),
        );
    }
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_minute_order_ranking_compact_matches_native() {
    for view in ["full", "restart51"] {
        compare_genuine_subset_packet(
            &format!("minute_order_ranking_{view}_compact.json"),
            "expr-minute-order-ranking-compact-v1",
            "ALL",
            view,
            (3, 24, 264),
        );
    }
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_neutralized_cpv_roles_compact_matches_native() {
    compare_genuine_trend_windows(
        "neutralized_cpv_roles",
        "expr-neutralized-cpv-roles-compact-v1",
        (2, 4, 64),
        &[
            (
                "head96",
                0,
                96,
                Date::from_civil(2010, 1, 4).unwrap(),
                Date::from_civil(2010, 5, 26).unwrap(),
            ),
            (
                "restart51_96",
                51,
                147,
                Date::from_civil(2010, 3, 23).unwrap(),
                Date::from_civil(2010, 8, 10).unwrap(),
            ),
            (
                "tail96",
                3412,
                3508,
                Date::from_civil(2024, 1, 17).unwrap(),
                Date::from_civil(2024, 6, 14).unwrap(),
            ),
        ],
    );
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_intraday_cvar_compact_matches_native() {
    for view in ["full", "restart51"] {
        compare_genuine_subset_packet(
            &format!("intraday_cvar_{view}_compact.json"),
            "expr-intraday-cvar-compact-v1",
            "ALL",
            view,
            (1, 4, 48),
        );
    }
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_alpha143_seed_compact_matches_native() {
    for view in ["head48", "restart51_48", "tail48"] {
        compare_genuine_subset_packet(
            &format!("alpha143_seed_{view}_compact.json"),
            "expr-alpha143-seed-compact-v1",
            "ALL",
            view,
            (1, 2, 10),
        );
    }
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_vpin_volume_buckets_compact_matches_native() {
    for view in ["head25", "restart51_25", "tail25"] {
        compare_genuine_subset_packet(
            &format!("vpin_volume_buckets_{view}_compact.json"),
            "expr-vpin-volume-buckets-compact-v1",
            "ALL",
            view,
            (1, 2, 44),
        );
    }
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_hp_resiliency_compact_matches_native() {
    for view in ["head24", "restart51_24", "tail24"] {
        compare_genuine_subset_packet(
            &format!("hp_resiliency_{view}_compact.json"),
            "expr-hp-resiliency-compact-v1",
            "ALL",
            view,
            (1, 4, 392),
        );
    }
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_literal_rv_jump_compact_matches_native() {
    for view in ["head49", "restart51_49", "tail49"] {
        compare_genuine_subset_packet(
            &format!("literal_rv_jump_{view}_compact.json"),
            "expr-literal-rv-jump-compact-v1",
            "ALL",
            view,
            (2, 8, 80),
        );
    }
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_finite_tsmom_compact_matches_native() {
    for view in ["head48", "restart51_48", "tail48"] {
        compare_genuine_subset_packet(
            &format!("finite_tsmom_{view}_compact.json"),
            "expr-finite-tsmom-compact-v1",
            "ALL",
            view,
            (3, 24, 240),
        );
    }
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_vsa_complete_compact_matches_native() {
    for view in ["head24", "restart51_24", "tail24"] {
        compare_genuine_subset_packet(
            &format!("vsa_complete_{view}_compact.json"),
            "expr-vsa-complete-compact-v1",
            "ALL",
            view,
            (3, 8, 92),
        );
    }
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_positive_rank_compact_matches_native() {
    for view in ["full", "tail520"] {
        compare_genuine_subset_packet(
            &format!("positive_rank_{view}_compact.json"),
            "expr-positive-rank-compact-v1",
            "ALL",
            view,
            (2, 4, 38),
        );
    }
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_alpha190_primary_compact_matches_native() {
    for view in ["full", "tail520"] {
        compare_genuine_subset_packet(
            &format!("alpha190_primary_{view}_compact.json"),
            "expr-alpha190-primary-compact-v1",
            "ALL",
            view,
            (1, 2, 26),
        );
    }
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_price_distance_compact_matches_native() {
    for view in ["head48", "tail48"] {
        compare_genuine_subset_packet(
            &format!("price_distance_{view}_compact.json"),
            "expr-price-distance-compact-v1",
            "ALL",
            view,
            (1, 4, 20),
        );
    }
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_literal_rvlp_compact_matches_native() {
    for view in ["full", "restart51"] {
        compare_genuine_subset_packet(
            &format!("literal_rvlp_{view}_compact.json"),
            "expr-literal-rvlp-compact-v1",
            "ALL",
            view,
            (2, 4, 64),
        );
    }
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_dummy_projection_compact_matches_native() {
    compare_genuine_subset_packet(
        "dummy_projection_balanced336_start694_compact.json",
        "expr-dummy-projection-compact-v1",
        "ALL",
        "balanced336_start694",
        (3, 12, 1736),
    );
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_literal_epgy_compact_matches_native() {
    for view in ["head48", "restart51_48", "tail48"] {
        compare_genuine_subset_packet(
            &format!("literal_epgy_{view}_compact.json"),
            "expr-literal-epgy-compact-v1",
            "ALL",
            view,
            (1, 4, 20),
        );
    }
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_literal_uos_compact_matches_native() {
    for view in ["head48", "restart51_48", "tail48"] {
        compare_genuine_subset_packet(
            &format!("literal_uos_{view}_compact.json"),
            "expr-literal-uos-compact-v1",
            "ALL",
            view,
            (1, 4, 32),
        );
    }
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_extreme_return_domain_compact_matches_native() {
    for view in ["full", "restart51"] {
        compare_genuine_subset_packet(
            &format!("extreme_return_domain_{view}_compact.json"),
            "expr-extreme-return-domain-compact-v1",
            "ALL",
            view,
            (1, 2, 26),
        );
    }
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_super_order_compact_matches_native() {
    for view in ["head25", "restart51_25", "tail25"] {
        compare_genuine_subset_packet(
            &format!("super_order_{view}_compact.json"),
            "expr-super-order-compact-v1",
            "ALL",
            view,
            (1, 2, 24),
        );
    }
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_positive_depth_ema_compact_matches_native() {
    for view in ["head96", "restart51_96", "tail96"] {
        compare_genuine_subset_packet(
            &format!("positive_depth_ema_{view}_compact.json"),
            "expr-positive-depth-ema-compact-v1",
            "ALL",
            view,
            (1, 4, 24),
        );
    }
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_lone_goose_compact_matches_native() {
    for view in ["full", "restart51"] {
        compare_genuine_subset_packet(
            &format!("lone_goose_{view}_compact.json"),
            "expr-lone-goose-compact-v1",
            "ALL",
            view,
            (1, 2, 26),
        );
    }
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_news_size_row_compact_matches_native() {
    compare_genuine_subset_packet(
        "news_size_row_head48_compact.json",
        "expr-news-size-row-compact-v1",
        "ALL",
        "head48",
        (2, 8, 288),
    );
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_analyst_pair_coverage_compact_matches_native() {
    for view in ["head48", "restart51_48", "tail48"] {
        compare_genuine_subset_packet(
            &format!("analyst_pair_coverage_{view}_compact.json"),
            "expr-analyst-pair-coverage-compact-v1",
            "ALL",
            view,
            (2, 4, 16),
        );
    }
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_lead_rank_delayed_compact_matches_native() {
    for view in ["head48", "restart51_48", "tail48"] {
        compare_genuine_subset_packet(
            &format!("lead_rank_delayed_{view}_compact.json"),
            "expr-lead-rank-delayed-compact-v1",
            "ALL",
            view,
            (4, 8, 72),
        );
    }
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_adjusted_roe_compact_matches_native() {
    for view in ["head48", "restart51_48", "tail48"] {
        compare_genuine_subset_packet(
            &format!("adjusted_roe_{view}_compact.json"),
            "expr-adjusted-roe-compact-v1",
            "ALL",
            view,
            (3, 6, 48),
        );
    }
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_reopened_hf_compact_matches_native() {
    for (ordinal, expected) in [(202, (1, 4, 8)), (83, (1, 2, 22))] {
        compare_compact_packet_using(
            &format!("reopened_hf{ordinal}_compact.json"),
            &format!("expr-reopened-hf{ordinal}-compact-v1"),
            expected,
            true,
        );
    }
    for view in ["head48", "restart51_48", "tail48"] {
        compare_genuine_subset_packet(
            &format!("reopened_hf107_{view}_compact.json"),
            "expr-reopened-hf107-compact-v1",
            "ALL",
            view,
            (1, 2, 16),
        );
    }
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_swv_primary_compact_matches_native() {
    for view in ["full", "restart51"] {
        compare_genuine_subset_packet(
            &format!("swv_primary_{view}_compact.json"),
            "expr-swv-primary-compact-v1",
            "ALL",
            view,
            (1, 2, 26),
        );
    }
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_literal_jump_arrival_compact_matches_native() {
    for view in ["full", "restart51"] {
        compare_genuine_subset_packet(
            &format!("literal_jump_arrival_{view}_compact.json"),
            "expr-literal-jump-arrival-compact-v1",
            "ALL",
            view,
            (1, 2, 24),
        );
    }
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_literal_copied_flow_compact_matches_native() {
    for view in ["full", "restart51"] {
        compare_genuine_subset_packet(
            &format!("literal_copied_flow_{view}_compact.json"),
            "expr-literal-copied-flow-compact-v1",
            "ALL",
            view,
            (1, 4, 56),
        );
    }
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_literal_middle_beta_compact_matches_native() {
    for view in ["head48", "restart51_48", "tail48"] {
        compare_genuine_subset_packet(
            &format!("literal_middle_beta_{view}_compact.json"),
            "expr-literal-middle-beta-compact-v1",
            "ALL",
            view,
            (1, 2, 22),
        );
    }
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_literal_tail_pool_compact_matches_native() {
    for view in ["first_complete52", "next_complete52", "last_complete52"] {
        compare_genuine_subset_packet(
            &format!("literal_tail_pool_{view}_compact.json"),
            "expr-literal-tail-pool-compact-v1",
            "ALL",
            view,
            (2, 8, 88),
        );
    }
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_literal_cvar_arms_compact_matches_native() {
    for view in ["head48", "restart51_48", "tail48"] {
        compare_genuine_subset_packet(
            &format!("literal_cvar_arms_{view}_compact.json"),
            "expr-literal-cvar-arms-compact-v1",
            "ALL",
            view,
            (1, 2, 18),
        );
    }
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_qmj_growth_compact_matches_native() {
    for view in ["head48", "restart51_48", "tail48"] {
        compare_genuine_subset_packet(
            &format!("qmj_growth_{view}_compact.json"),
            "expr-qmj-growth-compact-v1",
            "ALL",
            view,
            (2, 4, 128),
        );
    }
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_reopened_risk_compact_matches_native() {
    for (family, expected) in [("duvol", (2, 8, 80)), ("var", (2, 4, 24))] {
        for view in ["head48", "restart51_48", "tail48"] {
            compare_genuine_subset_packet(
                &format!("reopened_{family}_{view}_compact.json"),
                &format!("expr-reopened-{family}-compact-v1"),
                "ALL",
                view,
                expected,
            );
        }
    }
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_alpha054_delayed_compact_matches_native() {
    for view in ["head48", "restart51_48", "tail48"] {
        compare_genuine_subset_packet(
            &format!("alpha054_delayed_{view}_compact.json"),
            "expr-alpha054-delayed-compact-v1",
            "ALL",
            view,
            (1, 2, 292),
        );
    }
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_time_centroid_paired_compact_matches_native() {
    compare_compact_packet_using(
        "time_centroid_paired_compact.json",
        "expr-time-centroid-paired-compact-v1",
        (1, 4, 52),
        true,
    );
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_reopened_indicators_compact_matches_native() {
    compare_genuine_subset_packet(
        "reopened_quality_head8_compact.json",
        "expr-reopened-quality-compact-v1",
        "ALL",
        "head8",
        (1, 4, 32),
    );
    for (family, outputs) in [("cci", 24), ("rmi", 48)] {
        for view in ["head48", "restart51_48", "tail48"] {
            compare_genuine_subset_packet(
                &format!("reopened_{family}_{view}_compact.json"),
                &format!("expr-reopened-{family}-compact-v1"),
                "ALL",
                view,
                (1, 4, outputs),
            );
        }
    }
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_idiosyncratic_size_compact_matches_native() {
    compare_genuine_subset_packet(
        "idiosyncratic_size_head8_compact.json",
        "expr-idiosyncratic-size-compact-v1",
        "ALL",
        "head8",
        (2, 8, 120),
    );
}

#[test]
fn expr_mass_selection_descriptor_closure() {
    use crate::legacy::factor_warehouse::{CheckedFactorReleaseInput, UniverseSelectionDecl};
    use crate::legacy::registry::CheckedFactorContract;
    use crate::operator::{
        ConstructionArgRole, ConstructionDomain, OperatorCapability, OperatorSyntax,
    };
    use alfars_contracts::domain_ids::expr::FactorDirection;
    let registry = platform();
    let all = registry.list();
    let listed = &all[..81];
    assert_eq!(listed.len(), 81);
    assert_eq!(
        listed[79..]
            .iter()
            .map(|id| id.0.as_str())
            .collect::<Vec<_>>(),
        ["ts_mass_sum", "ts_mass_selected"]
    );
    assert_eq!(
        listed
            .iter()
            .filter(|id| registry.descriptor(&id.0).unwrap().capability()
                != &OperatorCapability::Executable)
            .map(|id| id.0.as_str())
            .collect::<Vec<_>>(),
        ["cs_neighbor_agg", "event_agg"]
    );
    let carriers =
        alfars_data::legacy::research::oracle_export::cs_rank_reference_carriers().unwrap();
    let evidence = GateEvidence {
        definition_doc: "docs/user-guide/expression-engine.md".into(),
        inspection_report: "docs/developer/architecture/verification-and-oracles.md".into(),
        code_id: "CR-109 codec verification".into(),
        dependency_data: carriers.products[0]
            .panel
            .version()
            .inputs()
            .iter()
            .map(|input| input.version().dataset)
            .collect(),
        version: "1".into(),
        author: "CR-109 construction test".into(),
    };
    for name in ["ts_mass_sum", "ts_mass_selected"] {
        let descriptor = registry.descriptor(name).unwrap();
        let contract = descriptor.contract();
        assert_eq!(descriptor.syntax(), OperatorSyntax::Call);
        assert_eq!(descriptor.capability(), &OperatorCapability::Executable);
        assert_eq!(contract.version.0, 1);
        assert_eq!(descriptor.construction_schema_version(), 1);
        assert!(contract.aliases.is_empty() && contract.dependencies.is_empty());
        assert_eq!(contract.boundary.window_fill, WindowFill::NaN);
        assert_eq!(contract.boundary.empty_input, EmptyInput::NaN);
        assert_eq!(contract.boundary.all_missing, AllMissing::NaN);
        assert_eq!(contract.domain.zero_division, ZeroDivision::NaN);
        assert_eq!(contract.domain.negative_value, NegativeValue::Allow);
        assert_eq!(contract.rank_semantics.tie_rule, TieRule::Average);
        assert_eq!(
            contract.rank_semantics.rank_stability,
            RankStability::Stable
        );
        assert_eq!(descriptor.output().dtype, ValueType::Scalar);
        assert_eq!(descriptor.output().value_domain, ValueDomain::Numeric);
        let expected = if name == "ts_mass_sum" {
            vec!["x", "score", "mass", "w", "numerator", "denominator"]
        } else {
            vec!["score", "mass", "w", "numerator", "denominator"]
        };
        assert_eq!(descriptor.arguments().len(), expected.len());
        for (index, (argument, name)) in descriptor.arguments().iter().zip(&expected).enumerate() {
            assert_eq!(argument.name(), *name);
            assert_eq!(argument.dtype(), ValueType::Scalar);
            assert!(!argument.optional());
            let parameter = index >= expected.len() - 3;
            assert_eq!(
                argument.role(),
                if parameter {
                    ConstructionArgRole::Parameter
                } else {
                    ConstructionArgRole::Value
                }
            );
            assert_eq!(
                argument.domain(),
                if parameter {
                    ConstructionDomain::PositiveWindowLiteral
                } else {
                    ConstructionDomain::Any
                }
            );
        }
        let fields = if name == "ts_mass_sum" {
            vec!["1d:close", "1d:open", "1d:volume"]
        } else {
            vec!["1d:open", "1d:volume"]
        };
        let prefix = fields.join(",");
        let source = format!("{name}({prefix},3,1,5)");
        let checked = parse_checked_program(&source, &registry).unwrap();
        let mut builder = registry.builder();
        let mut args: Vec<_> = fields
            .iter()
            .map(|field| builder.column((*field).into()).unwrap())
            .collect();
        for value in [3, 1, 5] {
            args.push(builder.literal(Literal::Integer(value)).unwrap());
        }
        let call = builder.call(contract.id.clone(), &args).unwrap();
        let built = builder.finish(call).unwrap();
        assert_eq!(built.canonical(), checked.canonical());
        assert_eq!(built.key(), checked.key());
        assert_eq!(
            built.operator_construction_closure(),
            checked.operator_construction_closure()
        );
        for index in 0..3 {
            for invalid in ["0", "-1", "1.5", "1d:close", "vec(book)"] {
                let mut parameters = ["3", "1", "5"];
                parameters[index] = invalid;
                assert!(
                    parse_checked_program(
                        &format!("{name}({prefix},{})", parameters.join(",")),
                        &registry
                    )
                    .is_err()
                );
            }
        }
        for tail in ["", ",3,1", ",3,1,5,7"] {
            assert!(parse_checked_program(&format!("{name}({prefix}{tail})"), &registry).is_err());
        }
        for tail in ["3.0,1.0,5.0", "3,1,1", "3,2,1"] {
            assert!(parse_checked_program(&format!("{name}({prefix},{tail})"), &registry).is_ok());
        }
        let expression = checked.normalized().clone();
        let checked_contract = CheckedFactorContract::check(
            make_contract(expression.clone(), expression.operators(), Vec::new()),
            &registry,
        )
        .unwrap();
        let release = CheckedFactorReleaseInput::derive(
            checked_contract,
            UniverseSelectionDecl::from_test_named_pit("000300.SH", []).unwrap(),
            FactorDirection::Long,
            Vec::new(),
            evidence.clone(),
            1,
            None,
            None,
            &registry,
        )
        .unwrap();
        let bytes = release.encode_canonical(&registry).unwrap();
        let decoded = CheckedFactorReleaseInput::decode_canonical(&bytes, &registry).unwrap();
        assert_eq!(decoded.encode_canonical(&registry).unwrap(), bytes);
        let mut unavailable = OperatorRegistry::empty_for_tests();
        let mut changed = contract.clone();
        changed.version = OperatorVersion(2);
        unavailable.register(changed).unwrap();
        assert!(CheckedFactorReleaseInput::decode_canonical(&bytes, &unavailable).is_err());
    }
    println!(
        "Mass selectors: exact81 descriptor union; two checked parser/builder/codec closures and invalid-parameter/history rejections"
    );
}

#[test]
fn expr_mass_selection_preserves_existing() {
    expr_cs_paired_ols_descriptor_closure();
}

#[test]
fn expr_normal_cdf_descriptor_closure() {
    use crate::operator::{
        ConstructionArgRole, ConstructionDomain, OperatorCapability, OperatorSyntax,
    };

    expr_mass_selection_descriptor_closure();
    let registry = platform();
    let all = registry.list();
    let listed = &all[..82];
    assert_eq!(listed.len(), 82);
    assert_eq!(listed[81].0, "normal_cdf");
    let descriptor = registry.descriptor("normal_cdf").unwrap();
    let contract = descriptor.contract();
    assert_eq!(descriptor.syntax(), OperatorSyntax::Call);
    assert_eq!(descriptor.capability(), &OperatorCapability::Executable);
    assert_eq!(descriptor.construction_schema_version(), 1);
    assert_eq!(contract.version.0, 1);
    assert!(contract.aliases.is_empty() && contract.dependencies.is_empty());
    assert_eq!(contract.boundary.window_fill, WindowFill::NaN);
    assert_eq!(contract.boundary.empty_input, EmptyInput::NaN);
    assert_eq!(contract.boundary.all_missing, AllMissing::NaN);
    assert_eq!(contract.domain.negative_value, NegativeValue::Allow);
    assert_eq!(descriptor.output().dtype, ValueType::Scalar);
    assert_eq!(descriptor.output().value_domain, ValueDomain::Numeric);
    assert_eq!(descriptor.arguments().len(), 1);
    let argument = &descriptor.arguments()[0];
    assert_eq!(argument.name(), "x");
    assert_eq!(argument.dtype(), ValueType::Scalar);
    assert_eq!(argument.role(), ConstructionArgRole::Value);
    assert_eq!(argument.domain(), ConstructionDomain::Any);
    assert!(!argument.optional());
    let checked = parse_checked_program("normal_cdf(1d:close)", &registry).unwrap();
    let mut builder = registry.builder();
    let x = builder.column("1d:close".into()).unwrap();
    let call = builder.call(contract.id.clone(), &[x]).unwrap();
    let built = builder.finish(call).unwrap();
    assert_eq!(checked.canonical(), built.canonical());
    assert_eq!(checked.key(), built.key());
    assert_eq!(
        checked.operator_construction_closure(),
        built.operator_construction_closure()
    );
    for arguments in ["", "1d:close,1d:open", "vec(book)"] {
        assert!(parse_checked_program(&format!("normal_cdf({arguments})"), &registry).is_err());
    }
    println!("Normal CDF: exact82 union and preserved old81 construction closure");
}

#[test]
fn expr_normal_cdf_kernel_matches_native() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let packet: serde_json::Value = serde_json::from_slice(
        &std::fs::read(root.join("tests/golden/expr_corpus/normal_cdf_real.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(packet["schema"], "normal-cdf-real-v1");
    let tolerance = packet["absolute_tolerance"].as_f64().unwrap();
    assert_eq!(tolerance, 2e-14);
    let decode = |value: &serde_json::Value| {
        value.as_str().map_or(f64::NAN, |bits| {
            f64::from_bits(u64::from_str_radix(bits, 16).unwrap())
        })
    };
    let (mut finite, mut missing) = (0, 0);
    for case in packet["cases"].as_array().unwrap() {
        let arguments = case["argument_bits"].as_array().unwrap();
        let expected = case["expected_bits"].as_array().unwrap();
        assert_eq!(arguments.len(), expected.len());
        assert_eq!(arguments.len(), case["origins"].as_array().unwrap().len());
        for (argument, expected) in arguments.iter().zip(expected) {
            let argument = decode(argument);
            let expected = decode(expected);
            let actual = kernels::unary_value(argument, "normal_cdf").unwrap();
            if expected.is_nan() {
                assert!(argument.is_nan() && actual.is_nan());
                missing += 1;
            } else {
                assert!(actual.is_finite() && (0.0..=1.0).contains(&actual));
                assert!(
                    (actual - expected).abs() <= tolerance,
                    "{} x={argument:?}: actual={actual:?}, expected={expected:?}",
                    case["name"]
                );
                if argument == 0.0 {
                    assert_eq!(actual.to_bits(), 0.5_f64.to_bits());
                }
                finite += 1;
            }
        }
    }
    assert!(finite > 0 && missing > 0);
    println!("Normal CDF: {finite} genuine finite and {missing} Missing primitive operands");
}

#[test]
fn expr_fma_descriptor_closure() {
    use crate::legacy::factor_warehouse::{CheckedFactorReleaseInput, UniverseSelectionDecl};
    use crate::legacy::registry::CheckedFactorContract;
    use crate::operator::{
        ConstructionArgRole, ConstructionDomain, OperatorCapability, OperatorSyntax,
    };
    use alfars_contracts::domain_ids::expr::FactorDirection;

    expr_normal_cdf_descriptor_closure();
    let registry = platform();
    let listed = registry.list();
    assert_eq!(listed.len(), 98);
    assert_eq!(listed[82].0, "fma");
    let historical = listed[..82]
        .iter()
        .map(|id| format!("{:?}\n", registry.descriptor(&id.0).unwrap()))
        .collect::<String>();
    assert_eq!(
        historical,
        include_str!("../../../tests/golden/expr_corpus/fma_old82_descriptors.txt")
    );
    assert_eq!(
        listed
            .iter()
            .filter(|id| registry.descriptor(&id.0).unwrap().capability()
                != &OperatorCapability::Executable)
            .map(|id| id.0.as_str())
            .collect::<Vec<_>>(),
        ["cs_neighbor_agg", "event_agg"]
    );
    let descriptor = registry.descriptor("fma").unwrap();
    let contract = descriptor.contract();
    assert_eq!(descriptor.syntax(), OperatorSyntax::Call);
    assert_eq!(descriptor.capability(), &OperatorCapability::Executable);
    assert_eq!(descriptor.construction_schema_version(), 1);
    assert_eq!(contract.version.0, 1);
    assert!(contract.aliases.is_empty() && contract.dependencies.is_empty());
    assert_eq!(contract.boundary.window_fill, WindowFill::NaN);
    assert_eq!(contract.boundary.empty_input, EmptyInput::NaN);
    assert_eq!(contract.boundary.all_missing, AllMissing::NaN);
    assert_eq!(contract.domain.zero_division, ZeroDivision::NaN);
    assert_eq!(contract.domain.negative_value, NegativeValue::Allow);
    assert_eq!(contract.rank_semantics.tie_rule, TieRule::Average);
    assert_eq!(
        contract.rank_semantics.rank_stability,
        RankStability::Stable
    );
    assert_eq!(descriptor.output().dtype, ValueType::Scalar);
    assert_eq!(descriptor.output().value_domain, ValueDomain::Numeric);
    assert_eq!(descriptor.arguments().len(), 3);
    for (arg, name) in descriptor.arguments().iter().zip(["a", "b", "c"]) {
        assert_eq!(arg.name(), name);
        assert_eq!(arg.dtype(), ValueType::Scalar);
        assert_eq!(arg.role(), ConstructionArgRole::Value);
        assert_eq!(arg.domain(), ConstructionDomain::Any);
        assert!(!arg.optional());
    }
    let checked = parse_checked_program("fma(1d:close,1d:amount,1d:volume)", &registry).unwrap();
    let mut builder = registry.builder();
    let args =
        ["1d:close", "1d:amount", "1d:volume"].map(|field| builder.column(field.into()).unwrap());
    // Draft allocation is permissive; finish is the checked admission boundary.
    for n in [0, 1, 2, 4] {
        let mut invalid = registry.builder();
        let arguments = ["1d:close", "1d:amount", "1d:volume", "1d:open"]
            .map(|field| invalid.column(field.into()).unwrap());
        let call = invalid.call(contract.id.clone(), &arguments[..n]).unwrap();
        assert!(invalid.finish(call).is_err());
    }
    let call = builder.call(contract.id.clone(), &args).unwrap();
    let built = builder.finish(call).unwrap();
    assert_eq!(checked.canonical(), built.canonical());
    assert_eq!(checked.key(), built.key());
    assert_eq!(
        checked.operator_construction_closure(),
        built.operator_construction_closure()
    );
    for arguments in [
        "",
        "1d:close",
        "1d:close,1d:open",
        "1d:close,1d:open,1d:volume,1d:amount",
        "vec(book),1d:close,1d:open",
        "1d:close,vec(book),1d:open",
        "1d:close,1d:open,vec(book)",
    ] {
        assert!(parse_checked_program(&format!("fma({arguments})"), &registry).is_err());
    }
    let expression = checked.normalized().clone();
    let checked_contract = CheckedFactorContract::check(
        make_contract(expression.clone(), expression.operators(), Vec::new()),
        &registry,
    )
    .unwrap();
    let carriers =
        alfars_data::legacy::research::oracle_export::cs_rank_reference_carriers().unwrap();
    let release = CheckedFactorReleaseInput::derive(
        checked_contract,
        UniverseSelectionDecl::from_test_named_pit("000300.SH", []).unwrap(),
        FactorDirection::Long,
        Vec::new(),
        GateEvidence {
            definition_doc: "docs/user-guide/expression-engine.md".into(),
            inspection_report: "docs/developer/architecture/verification-and-oracles.md".into(),
            code_id: "CR-112 construction closure".into(),
            dependency_data: carriers.products[0]
                .panel
                .version()
                .inputs()
                .iter()
                .map(|input| input.version().dataset)
                .collect(),
            version: "1".into(),
            author: "CR-112 construction test".into(),
        },
        1,
        None,
        None,
        &registry,
    )
    .unwrap();
    let bytes = release.encode_canonical(&registry).unwrap();
    assert_eq!(
        CheckedFactorReleaseInput::decode_canonical(&bytes, &registry)
            .unwrap()
            .encode_canonical(&registry)
            .unwrap(),
        bytes
    );
    let mut unavailable = OperatorRegistry::empty_for_tests();
    let mut changed = contract.clone();
    changed.version = OperatorVersion(2);
    unavailable.register(changed).unwrap();
    assert!(CheckedFactorReleaseInput::decode_canonical(&bytes, &unavailable).is_err());
    println!(
        "FMA: exact98 union; all old82 descriptor fields preserved; three required values, parser/builder/codec closure"
    );
}

#[test]
fn expr_fma_kernel_matches_native() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/golden/expr_corpus/fma_real.json");
    let packet: serde_json::Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    assert_eq!(packet["schema"], "fma-real-v1");
    let decode = |v: &serde_json::Value| {
        v.as_str().map_or(f64::NAN, |bits| {
            f64::from_bits(u64::from_str_radix(bits, 16).unwrap())
        })
    };
    let cases = packet["cases"].as_array().unwrap();
    let (mut finite, mut missing) = (0, 0);
    let mut values = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    for case in cases {
        let args = case["argument_bits"].as_array().unwrap();
        assert_eq!(args.len(), 3);
        assert!(!case["origins"].as_array().unwrap().is_empty());
        let args = [decode(&args[0]), decode(&args[1]), decode(&args[2])];
        let expected = decode(&case["expected_bits"]);
        let actual = kernels::fma_value(args[0], args[1], args[2]);
        if expected.is_nan() {
            assert!(args.iter().any(|v| v.is_nan()) && actual.is_nan(), "{case}");
            missing += 1;
        } else {
            assert!(actual.is_finite());
            assert_eq!(actual.to_bits(), expected.to_bits(), "{case}");
            finite += 1;
        }
        crate::eval::operator_output_hygiene([actual]).unwrap();
        for (column, value) in values.iter_mut().zip([args[0], args[1], args[2], expected]) {
            column.push(value);
        }
    }
    assert!(finite > 0 && missing > 0);
    let panels = values.map(|v| ndarray::Array2::from_shape_vec((cases.len(), 1), v).unwrap());
    let snapshots = panels
        .each_ref()
        .map(|p| p.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    let verify = |a, b, c, expected: ndarray::ArrayView2<'_, f64>| {
        let mut actual = kernels::elementwise_fma(a, b, c).unwrap();
        assert_eq!(actual.dim(), expected.dim());
        for (v, e) in actual.iter().zip(expected) {
            assert!(if e.is_nan() {
                v.is_nan()
            } else {
                v.to_bits() == e.to_bits()
            });
        }
        actual.fill(f64::NAN);
    };
    verify(
        panels[0].view(),
        panels[1].view(),
        panels[2].view(),
        panels[3].view(),
    );
    verify(
        panels[0].slice_axis(ndarray::Axis(0), ndarray::Slice::new(0, None, -1)),
        panels[1].slice_axis(ndarray::Axis(0), ndarray::Slice::new(0, None, -1)),
        panels[2].slice_axis(ndarray::Axis(0), ndarray::Slice::new(0, None, -1)),
        panels[3].slice_axis(ndarray::Axis(0), ndarray::Slice::new(0, None, -1)),
    );
    for end in [0, 1, cases.len() / 2, cases.len()] {
        verify(
            panels[0].slice_axis(ndarray::Axis(0), ndarray::Slice::from(0..end)),
            panels[1].slice_axis(ndarray::Axis(0), ndarray::Slice::from(0..end)),
            panels[2].slice_axis(ndarray::Axis(0), ndarray::Slice::from(0..end)),
            panels[3].slice_axis(ndarray::Axis(0), ndarray::Slice::from(0..end)),
        );
    }
    assert!(
        kernels::elementwise_fma(
            panels[0].view(),
            panels[1].slice_axis(ndarray::Axis(0), ndarray::Slice::from(0..0)),
            panels[2].view()
        )
        .is_err()
    );
    assert_eq!(
        snapshots,
        panels
            .each_ref()
            .map(|p| p.iter().map(|v| v.to_bits()).collect::<Vec<_>>())
    );
    println!(
        "FMA: {finite} finite and {missing} Missing genuine triples; exact bits, reverse/prefix/singleton/empty and owned output"
    );
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_fma_compact_matches_native() {
    for view in ["head48", "tail48"] {
        compare_genuine_subset_packet(
            &format!("fma_{view}_compact.json"),
            "expr-fma-compact-v1",
            "ALL",
            view,
            (1, 2, 20),
        );
    }
    let (panel, _) = real_wide_reference_panel();
    let registry = platform();
    let engine = EvalEngine::new(&registry);
    for source in [
        "fma(log(1d:close-1d:close),1d:amount,1d:volume)",
        "fma(1d:close-1d:close,log(1d:close-1d:close),1d:volume)",
        "fma(1d:close-1d:close,1d:amount,log(1d:close-1d:close))",
    ] {
        let request = PreparedEvalRequest::new(
            FactorId::new(112),
            parse_checked_program(source, &registry).unwrap(),
            vec![ExprInput::panel(panel.clone())],
            "CN".into(),
            None,
            None,
            &registry,
        )
        .unwrap();
        assert!(matches!(
            engine.evaluate_batch(&request),
            Err(FactorError::Numerical { .. })
        ));
        assert!(matches!(
            engine.evaluate_stream(&request),
            Err(FactorError::Numerical { .. })
        ));
    }
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_normal_cdf_compact_matches_native() {
    compare_compact_packet_using(
        "normal_cdf_compact.json",
        "expr-normal-cdf-compact-v1",
        (1, 8, 56),
        true,
    );
    let (panel, _) = real_wide_reference_panel();
    let registry = platform();
    let engine = EvalEngine::new(&registry);
    let request = PreparedEvalRequest::new(
        FactorId::new(110),
        parse_checked_program("normal_cdf(log(1d:close-1d:close))", &registry).unwrap(),
        vec![ExprInput::panel(panel)],
        "CN".into(),
        None,
        None,
        &registry,
    )
    .unwrap();
    assert!(matches!(
        engine.evaluate_batch(&request),
        Err(FactorError::Numerical { .. })
    ));
    assert!(matches!(
        engine.evaluate_stream(&request),
        Err(FactorError::Numerical { .. })
    ));
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_literal_parameter_compact_matches_native() {
    compare_compact_packet_using(
        "literal_parameter_compact.json",
        "expr-literal-parameter-compact-v1",
        (3, 20, 124),
        true,
    );
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_consecutive_run_compact_matches_native() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    for view in ["head48", "restart51_48", "tail48"] {
        let file = format!("consecutive_run_{view}_compact.json");
        let packet: serde_json::Value = serde_json::from_slice(
            &std::fs::read(root.join("tests/golden/expr_corpus").join(&file)).unwrap(),
        )
        .unwrap();
        assert!(packet["row_axis"]["values"].as_array().unwrap().len() <= 48);
        compare_genuine_subset_packet(
            &file,
            "expr-consecutive-run-compact-v1",
            "ALL",
            view,
            (1, 2, 10),
        );
    }
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_empirical_tail_compact_matches_native() {
    compare_compact_packet_using(
        "empirical_tail_compact.json",
        "expr-empirical-tail-compact-v1",
        (1, 2, 18),
        true,
    );
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_six_regressor_compact_matches_native() {
    compare_compact_packet_using(
        "six_regressor_compact.json",
        "expr-six-regressor-compact-v1",
        (1, 4, 72),
        true,
    );
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_student_probability_compact_matches_native() {
    compare_compact_packet_using(
        "student_probability_compact.json",
        "expr-student-probability-compact-v1",
        (1, 16, 128),
        true,
    );
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_weighted_ff3_compact_matches_native() {
    compare_compact_packet_using(
        "weighted_ff3_compact.json",
        "expr-weighted-ff3-compact-v1",
        (3, 12, 132),
        true,
    );
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_trade_price_carry_compact_matches_native() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    for view in ["head48", "restart51_48", "tail48"] {
        let file = format!("trade_price_carry_{view}_compact.json");
        let packet: serde_json::Value = serde_json::from_slice(
            &std::fs::read(root.join("tests/golden/expr_corpus").join(&file)).unwrap(),
        )
        .unwrap();
        assert!(packet["row_axis"]["values"].as_array().unwrap().len() <= 48);
        compare_genuine_subset_packet(
            &file,
            "expr-trade-price-carry-compact-v1",
            "ALL",
            view,
            (1, 6, 30),
        );
    }
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_wls_contrast_compact_matches_native() {
    compare_compact_packet_using(
        "wls_contrast_compact.json",
        "expr-wls-contrast-compact-v1",
        (1, 4, 72),
        true,
    );
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_weighted_size_compact_matches_native() {
    compare_compact_packet_using(
        "weighted_size_compact.json",
        "expr-weighted-size-compact-v1",
        (2, 16, 224),
        true,
    );
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_auction_wls_alias_compact_matches_native() {
    compare_compact_packet_using(
        "auction_wls_alias_compact.json",
        "expr-auction-wls-alias-compact-v1",
        (2, 12, 112),
        true,
    );
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_cs_probability_compact_matches_native() {
    compare_compact_packet_using(
        "cs_probability_compact.json",
        "expr-cs-probability-compact-v1",
        (1, 8, 64),
        true,
    );
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_average_receivables_compact_matches_native() {
    compare_compact_packet_using(
        "average_receivables_compact.json",
        "expr-average-receivables-compact-v1",
        (2, 16, 240),
        true,
    );
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_neutralized_cpv_compact_matches_native() {
    compare_compact_packet_using(
        "neutralized_cpv_compact.json",
        "expr-neutralized-cpv-compact-v1",
        (2, 8, 180),
        true,
    );
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_pressure_cpv_compact_matches_native() {
    compare_compact_packet_using(
        "pressure_cpv_compact.json",
        "expr-pressure-cpv-compact-v1",
        (3, 12, 116),
        true,
    );
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_literal_gamma_compact_matches_native() {
    compare_compact_packet_using(
        "literal_gamma_compact.json",
        "expr-literal-gamma-compact-v1",
        (1, 4, 60),
        true,
    );
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_full_depth_intent_compact_matches_native() {
    compare_compact_packet_using(
        "full_depth_intent_compact.json",
        "expr-full-depth-intent-compact-v1",
        (1, 8, 64),
        true,
    );
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_bounded_herding_compact_matches_native() {
    compare_compact_packet_using(
        "bounded_herding_compact.json",
        "expr-bounded-herding-compact-v1",
        (1, 4, 48),
        true,
    );
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_literal_cs_composites_compact_matches_native() {
    compare_compact_packet_using(
        "literal_cs_composites_compact.json",
        "expr-literal-cs-composites-compact-v1",
        (2, 8, 76),
        true,
    );
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_seeded_rsi_compact_matches_native() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    for view in ["head48", "restart51_48", "tail48"] {
        let file = format!("seeded_rsi_{view}_compact.json");
        let packet: serde_json::Value = serde_json::from_slice(
            &std::fs::read(root.join("tests/golden/expr_corpus").join(&file)).unwrap(),
        )
        .unwrap();
        assert!(packet["row_axis"]["values"].as_array().unwrap().len() <= 48);
        compare_genuine_subset_packet(&file, "expr-seeded-rsi-compact-v1", "ALL", view, (1, 4, 40));
    }
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_depth_ema_compact_matches_native() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    for view in ["head96", "restart51_96", "tail96"] {
        let file = format!("depth_ema_{view}_compact.json");
        let packet: serde_json::Value = serde_json::from_slice(
            &std::fs::read(root.join("tests/golden/expr_corpus").join(&file)).unwrap(),
        )
        .unwrap();
        assert!(packet["row_axis"]["values"].as_array().unwrap().len() <= 96);
        compare_genuine_subset_packet(&file, "expr-depth-ema-compact-v1", "ALL", view, (2, 8, 80));
    }
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_capital_recurrence_compact_matches_native() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    for view in ["head48", "restart51_48", "tail48"] {
        let file = format!("capital_recurrence_{view}_compact.json");
        let packet: serde_json::Value = serde_json::from_slice(
            &std::fs::read(root.join("tests/golden/expr_corpus").join(&file)).unwrap(),
        )
        .unwrap();
        assert!(packet["row_axis"]["values"].as_array().unwrap().len() <= 48);
        compare_genuine_subset_packet(
            &file,
            "expr-capital-recurrence-compact-v1",
            "ALL",
            view,
            (2, 16, 128),
        );
    }
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_kvo_compact_matches_native() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    for view in ["head96", "restart51_96", "tail96"] {
        let file = format!("kvo_{view}_compact.json");
        let packet: serde_json::Value = serde_json::from_slice(
            &std::fs::read(root.join("tests/golden/expr_corpus").join(&file)).unwrap(),
        )
        .unwrap();
        assert!(packet["row_axis"]["values"].as_array().unwrap().len() <= 96);
        compare_genuine_subset_packet(&file, "expr-kvo-compact-v1", "ALL", view, (4, 32, 408));
    }
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_literal_rvi_compact_matches_native() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    for view in ["head96", "restart51_96", "tail96"] {
        let file = format!("literal_rvi_{view}_compact.json");
        let packet: serde_json::Value = serde_json::from_slice(
            &std::fs::read(root.join("tests/golden/expr_corpus").join(&file)).unwrap(),
        )
        .unwrap();
        assert!(packet["row_axis"]["values"].as_array().unwrap().len() <= 96);
        compare_genuine_subset_packet(
            &file,
            "expr-literal-rvi-compact-v1",
            "ALL",
            view,
            (2, 8, 192),
        );
    }
}

fn mass_selection_packet() -> serde_json::Value {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let packet: serde_json::Value = serde_json::from_slice(
        &std::fs::read(root.join("tests/golden/expr_corpus/mass_selection_real.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(packet["schema"], "expr-mass-selection-real-v1");
    assert_eq!(packet["cases"].as_array().unwrap().len(), 8);
    packet
}

fn assert_mass_cell(
    actual: f64,
    bits: &serde_json::Value,
    status: &serde_json::Value,
    label: &str,
) {
    match status.as_str().unwrap() {
        "missing" => assert!(
            actual.is_nan(),
            "{label}: expected Missing, actual={actual:?}"
        ),
        "numerical" => assert!(
            actual.is_infinite(),
            "{label}: expected overflow, actual={actual:?}"
        ),
        "present" => assert_eq!(
            actual.to_bits(),
            u64::from_str_radix(bits.as_str().unwrap(), 16).unwrap(),
            "{label}"
        ),
        status => panic!("unknown native status {status}"),
    }
}

fn compare_mass_kernels(source_cases: bool) {
    let packet = mass_selection_packet();
    let mut cells = 0;
    for case in packet["cases"].as_array().unwrap() {
        if case["id"].as_str().unwrap().starts_with("source_") != source_cases {
            continue;
        }
        for view in case["views"].as_array().unwrap() {
            for column in 0..view["instrument_axis"]["values"].as_array().unwrap().len() {
                let score = cs_ols_values(&view["inputs"]["score"][column]);
                let mass = cs_ols_values(&view["inputs"]["mass"][column]);
                let payload = cs_ols_values(&view["inputs"]["x"][column]);
                for name in ["ts_mass_sum", "ts_mass_selected"] {
                    let actual = kernels::ts_mass_selection(
                        &score,
                        &mass,
                        (name == "ts_mass_sum").then_some(payload.as_slice()),
                        case["window"].as_u64().unwrap() as usize,
                        case["numerator"].as_u64().unwrap() as usize,
                        case["denominator"].as_u64().unwrap() as usize,
                    );
                    let expected = &view["expected"][name];
                    assert_eq!(
                        actual.len(),
                        expected["bits"][column].as_array().unwrap().len()
                    );
                    for (row, value) in actual.into_iter().enumerate() {
                        let label = format!(
                            "{} {} {name} column={column} row={row}",
                            case["id"], view["id"]
                        );
                        assert_mass_cell(
                            value,
                            &expected["bits"][column][row],
                            &expected["status"][column][row],
                            &label,
                        );
                        cells += 1;
                    }
                }
            }
        }
    }
    println!(
        "Mass-selection kernels: source_cases={source_cases}, {cells} exact native bits/Missing/overflow cells"
    );
}

#[test]
fn expr_mass_selection_kernel_matches_native() {
    compare_mass_kernels(true);
}

#[test]
fn expr_mass_selection_boundaries() {
    compare_mass_kernels(false);
    let packet = mass_selection_packet();
    for name in [
        "negative_mass_windows",
        "tied_score_windows",
        "zero_total_mass_windows",
        "empty_selection_windows",
        "current_selected_windows",
        "current_unselected_windows",
        "missing_unselected_payload_windows",
        "inclusive_threshold_equalities",
        "fold_overflow_windows",
    ] {
        assert!(
            packet["native_checks"][name].as_u64().unwrap() > 0,
            "{name}"
        );
    }
}

fn mass_input_source(source: &str) -> String {
    let mut result = source.to_owned();
    for field in ["close", "open", "high", "low", "volume", "amount", "vwap"] {
        result = result.replace(field, &format!("1d:{field}"));
    }
    result
}

fn mass_reference_view(view: &serde_json::Value) -> Panel {
    let dates = view["row_axis"]["values"].as_array().unwrap();
    let symbols: Vec<_> = view["instrument_axis"]["values"]
        .as_array()
        .unwrap()
        .iter()
        .map(|instrument| instrument["symbol"].as_str().unwrap())
        .collect();
    let parse_date = |value: &serde_json::Value| {
        let parts: Vec<_> = value.as_str().unwrap().split('-').collect();
        Date::from_civil(
            parts[0].parse().unwrap(),
            parts[1].parse().unwrap(),
            parts[2].parse().unwrap(),
        )
        .unwrap()
    };
    real_field_panel(
        "mass selection real view",
        &WIDE_REFERENCE_FIELDS,
        alfars_data::testkit::tushare_daily_ohlc_symbols_window(
            "mass selection real view",
            parse_date(dates.first().unwrap()),
            parse_date(dates.last().unwrap()),
            &symbols,
        ),
    )
    .0
}

#[test]
fn expr_mass_selection_public_matches_native() {
    let packet = mass_selection_packet();
    let registry = platform();
    let engine = EvalEngine::new(&registry);
    let mut panels = std::collections::HashMap::new();
    let mut programs = 0;
    let mut numerical = 0;
    for case in packet["cases"].as_array().unwrap() {
        for view in case["views"].as_array().unwrap() {
            let panel = panels
                .entry((
                    view["row_axis"].to_string(),
                    view["instrument_axis"].to_string(),
                ))
                .or_insert_with(|| mass_reference_view(view));
            let dates = view["row_axis"]["values"].as_array().unwrap();
            let instruments = view["instrument_axis"]["values"].as_array().unwrap();
            assert_eq!(panel.dates().len(), dates.len());
            assert_eq!(panel.instruments().len(), instruments.len());
            for (actual, expected) in panel.dates().iter().zip(dates) {
                assert_eq!(
                    actual.date().as_naive().format("%Y-%m-%d").to_string(),
                    expected.as_str().unwrap()
                );
            }
            // Compare by genuine instrument identity; the Data query owns its
            // returned ordering even when the native view requests a permutation.
            let columns: Vec<_> = panel
                .instruments()
                .iter()
                .map(|instrument| {
                    instruments
                        .iter()
                        .position(|entry| {
                            entry["instrument_id_u64"].as_str().unwrap()
                                == instrument.as_u64().to_string()
                        })
                        .unwrap()
                })
                .collect();
            assert_eq!(
                columns
                    .iter()
                    .copied()
                    .collect::<std::collections::BTreeSet<_>>()
                    .len(),
                instruments.len()
            );
            let evaluate = |source: &str| {
                PreparedEvalRequest::new(
                    FactorId::new(109),
                    parse_checked_program(source, &registry).unwrap(),
                    vec![ExprInput::panel(panel.clone())],
                    "CN".into(),
                    None,
                    None,
                    &registry,
                )
                .unwrap()
            };
            let inputs: std::collections::HashMap<_, _> = ["x", "score", "mass"]
                .into_iter()
                .map(|name| {
                    (
                        name,
                        mass_input_source(case["expressions"][name].as_str().unwrap()),
                    )
                })
                .collect();
            for name in ["x", "score", "mass"] {
                let output = engine.evaluate_batch(&evaluate(&inputs[name])).unwrap();
                for (column, &native_column) in columns.iter().enumerate() {
                    for row in 0..dates.len() {
                        let index = row * columns.len() + column;
                        let expected = &view["inputs"][name][native_column][row];
                        assert_eq!(output.missing()[index].is_some(), expected.is_null());
                        if let Some(expected) = expected.as_str() {
                            let expected =
                                f64::from_bits(u64::from_str_radix(expected, 16).unwrap());
                            let actual = output.values()[index];
                            if case["input_comparison"][name] == "exact_bits" {
                                assert_eq!(
                                    actual.to_bits(),
                                    expected.to_bits(),
                                    "{} {name} {row}",
                                    case["id"]
                                );
                            } else {
                                assert!(
                                    (actual - expected).abs()
                                        <= 1e-12 * actual.abs().max(expected.abs()).max(1.0)
                                );
                            }
                        }
                    }
                }
            }
            for name in ["ts_mass_sum", "ts_mass_selected"] {
                let arguments = if name == "ts_mass_sum" {
                    format!("{},{},{}", inputs["x"], inputs["score"], inputs["mass"])
                } else {
                    format!("{},{}", inputs["score"], inputs["mass"])
                };
                let source = format!(
                    "{name}({arguments},{},{},{})",
                    case["window"], case["numerator"], case["denominator"]
                );
                let request = evaluate(&source);
                if view["public_status"][name] == "numerical" {
                    let expected = FactorError::Numerical {
                        detail: "inf produced by operator kernel".into(),
                    };
                    assert_eq!(engine.evaluate_batch(&request).unwrap_err(), expected);
                    assert_eq!(engine.evaluate_stream(&request).err(), Some(expected));
                    numerical += 1;
                } else {
                    let batch = engine.evaluate_batch(&request).unwrap();
                    let mut stream = engine.evaluate_stream(&request).unwrap();
                    let streamed = stream.advance().unwrap().unwrap();
                    assert!(stream.advance().is_none());
                    assert_eq!(streamed.instance_fingerprint, batch.instance_fingerprint);
                    for output in [&batch, &streamed] {
                        assert_eq!(output.input_version, *panel.version());
                        assert_eq!(output.marks, panel.marks());
                        for (column, &native_column) in columns.iter().enumerate() {
                            for row in 0..dates.len() {
                                let index = row * columns.len() + column;
                                let expected = &view["expected"][name];
                                let missing = expected["status"][native_column][row] == "missing";
                                assert_eq!(
                                    output.missing()[index].is_some(),
                                    missing,
                                    "{} {} {name} {row}",
                                    case["id"],
                                    view["id"]
                                );
                                if !missing {
                                    assert_eq!(
                                        output.values()[index].to_bits(),
                                        u64::from_str_radix(
                                            expected["bits"][native_column][row].as_str().unwrap(),
                                            16
                                        )
                                        .unwrap(),
                                        "{} {} {name} {row}",
                                        case["id"],
                                        view["id"]
                                    );
                                }
                            }
                        }
                    }
                }
                programs += 1;
            }
        }
    }
    assert_eq!(programs, 32);
    assert_eq!(numerical, 2);
    println!(
        "Mass-selection public: {programs} genuine full/restart programs, {numerical} expected Numerical; exact native batch/stream values, support and Data ownership"
    );
}

fn cs_ols_packet() -> serde_json::Value {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/golden/expr_corpus/cs_paired_ols_primitive.json");
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn cs_ols_selection(name: &str) -> crate::kernels::cs::CsOlsOutput {
    use crate::kernels::cs::CsOlsOutput;
    match name {
        "slope" => CsOlsOutput::Slope,
        "intercept" => CsOlsOutput::Intercept,
        "fitted" => CsOlsOutput::Fitted,
        "residual" => CsOlsOutput::Residual,
        _ => panic!("unknown OLS output"),
    }
}

fn cs_ols_values(words: &serde_json::Value) -> Vec<f64> {
    words
        .as_array()
        .unwrap()
        .iter()
        .map(|word| {
            word.as_str().map_or(f64::NAN, |word| {
                f64::from_bits(u64::from_str_radix(word, 16).unwrap())
            })
        })
        .collect()
}

#[test]
fn expr_cs_paired_ols_kernel_matches_native() {
    let packet = cs_ols_packet();
    assert_eq!(packet["cases"].as_array().unwrap().len(), 38);
    let mut cells = 0;
    for case in packet["cases"].as_array().unwrap() {
        let y = cs_ols_values(&case["y_bits"]);
        let x = cs_ols_values(&case["x_bits"]);
        for name in ["slope", "intercept", "fitted", "residual"] {
            let actual =
                crate::kernels::cs::cs_paired_ols(&y, &x, cs_ols_selection(name)).expect("aligned");
            let expected = cs_ols_values(&case["outputs"][name]);
            assert_eq!(actual.len(), expected.len());
            for (column, (a, e)) in actual.iter().zip(&expected).enumerate() {
                assert!(
                    (a.is_nan() && e.is_nan()) || a.to_bits() == e.to_bits(),
                    "{} {name} column={column} actual={a:?} expected={e:?}",
                    case["id"]
                );
                cells += 1;
            }
        }
    }
    println!("CS paired OLS private kernels:38 measured cases, {cells} exact cells");
}

fn cs_ols_public_case(
    case: &serde_json::Value,
    panel: &Panel,
    participation: Option<crate::eval::Participation>,
) {
    let registry = platform();
    let engine = EvalEngine::new(&registry);
    for name in ["slope", "intercept", "fitted", "residual"] {
        let source = format!(
            "cs_ols_{name}({},{})",
            case["y_expr"].as_str().unwrap(),
            case["x_expr"].as_str().unwrap()
        );
        let request = PreparedEvalRequest::new(
            FactorId::new(108),
            parse_checked_program(&source, &registry).unwrap(),
            vec![ExprInput::panel(panel.clone())],
            "CN".into(),
            None,
            participation.clone(),
            &registry,
        )
        .unwrap();
        let label = format!("{} {name}", case["id"]);
        if case["public_status"][name] == "Numerical" {
            let expected = FactorError::Numerical {
                detail: "inf produced by operator kernel".into(),
            };
            assert_eq!(
                engine.evaluate_batch(&request).unwrap_err(),
                expected,
                "{label}"
            );
            assert_eq!(
                engine.evaluate_stream(&request).err(),
                Some(expected),
                "{label}"
            );
            continue;
        }
        let expected = serde_json::json!({"value_f64_bits":case["outputs"][name], "missing":case["missing"][name], "comparator":{"kind":"exact_bits","tolerance":0.0}});
        let batch = engine
            .evaluate_batch(&request)
            .unwrap_or_else(|error| panic!("{label}: {error:?}"));
        assert_price_volume_reference_output(&label, &expected, &batch, panel);
        let mut stream = engine.evaluate_stream(&request).unwrap();
        let streamed = stream.advance().unwrap().unwrap();
        assert!(stream.advance().is_none());
        assert_price_volume_reference_output(&label, &expected, &streamed, panel);
        assert_eq!(batch.input_version, *panel.version());
        assert_eq!(batch.marks, panel.marks());
        assert_eq!(streamed.input_version, batch.input_version);
        assert_eq!(streamed.instance_fingerprint, batch.instance_fingerprint);
    }
}

#[test]
fn expr_cs_paired_ols_public_matches_native() {
    let packet = cs_ols_packet();
    let (panel, data_registry) = real_wide_reference_panel();
    let carrier = wide_reference_input(&panel, &data_registry);
    assert_eq!(packet["row_axis"], carrier["row_axis"]);
    assert_eq!(packet["instrument_axis"], carrier["instrument_axis"]);
    let cases = packet["public_cases"].as_array().unwrap();
    assert_eq!(cases.len(), 8);
    for case in cases {
        cs_ols_public_case(case, &panel, None);
    }
    println!(
        "CS paired OLS public:32 actual six-stock programs, exact batch/stream and independent selected overflow"
    );
}

#[test]
fn expr_cs_paired_ols_participation_and_boundaries() {
    use crate::eval::Participation;
    let packet = cs_ols_packet();
    let carriers =
        alfars_data::legacy::research::oracle_export::cs_rank_reference_carriers().unwrap();
    let registry = platform();
    let engine = EvalEngine::new(&registry);
    let mut count = 0;
    let mut nested_nonmembers = 0;
    for case in packet["participation_cases"].as_array().unwrap() {
        let product = carriers
            .products
            .iter()
            .find(|product| case["data_product"] == product.name)
            .unwrap();
        let panel = &product.panel;
        let mask = Participation {
            members: product.members.clone(),
            min_count: 0,
            fingerprint: product.fingerprint.clone(),
        };
        assert_eq!(case["fingerprint"], product.fingerprint);
        let actual_members = product
            .members
            .iter()
            .map(|members| {
                panel
                    .instruments()
                    .iter()
                    .map(|id| members.contains(id))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        assert_eq!(case["participation"], serde_json::json!(actual_members));
        cs_ols_public_case(case, panel, Some(mask.clone()));
        count += 1;
        if case["id"] == "all_axis/delta_x" {
            assert_eq!(case["pair_counts"][0], 0);
            assert!(
                case["y_bits"].as_array().unwrap()[..panel.instruments().len()]
                    .iter()
                    .any(|word| !word.is_null())
            );
            let source = format!(
                "cs_ols_slope({},{})",
                case["y_expr"].as_str().unwrap(),
                case["x_expr"].as_str().unwrap()
            );
            for floor in [1, panel.instruments().len() + 1] {
                let mut floor_mask = mask.clone();
                floor_mask.min_count = floor;
                let request = PreparedEvalRequest::new(
                    FactorId::new(108),
                    parse_checked_program(&source, &registry).unwrap(),
                    vec![ExprInput::panel(panel.clone())],
                    "CN".into(),
                    None,
                    Some(floor_mask),
                    &registry,
                )
                .unwrap();
                let error = engine.evaluate_batch(&request).unwrap_err();
                assert!(
                    matches!(&error, FactorError::ContractViolation { detail } if detail.contains("participation floor"))
                );
                if floor == 1 {
                    assert!(format!("{error:?}").contains("row 0 has 0 valid members, min 1"));
                }
                assert_eq!(engine.evaluate_stream(&request).err(), Some(error));
            }
        }
        if case["id"] != "index_hs300/close_on_open" {
            continue;
        }
        let width = panel.instruments().len();
        for name in ["slope", "intercept", "fitted", "residual"] {
            let source = format!("ts_delay(cs_ols_{name}(1d:close,1d:open),1)");
            let request = PreparedEvalRequest::new(
                FactorId::new(108),
                parse_checked_program(&source, &registry).unwrap(),
                vec![ExprInput::panel(panel.clone())],
                "CN".into(),
                None,
                Some(mask.clone()),
                &registry,
            )
            .unwrap();
            let words = case["outputs"][name].as_array().unwrap();
            let mut bits = Vec::new();
            let mut missing = Vec::new();
            for (r, members) in actual_members.iter().enumerate() {
                for (c, member) in members.iter().enumerate() {
                    let prior = if r == 0 {
                        serde_json::Value::Null
                    } else {
                        words[(r - 1) * width + c].clone()
                    };
                    let reason = if !member {
                        serde_json::json!("NotInUniverse")
                    } else if prior.is_null() {
                        serde_json::json!("Missing")
                    } else {
                        serde_json::Value::Null
                    };
                    if *member && r > 0 && !actual_members[r - 1][c] {
                        nested_nonmembers += 1;
                    }
                    bits.push(if reason.is_null() {
                        prior
                    } else {
                        serde_json::Value::Null
                    });
                    missing.push(reason);
                }
            }
            let expected = serde_json::json!({"value_f64_bits":bits,"missing":missing,"comparator":{"kind":"exact_bits","tolerance":0.0}});
            let batch = engine.evaluate_batch(&request).unwrap();
            assert_price_volume_reference_output(&source, &expected, &batch, panel);
            let mut stream = engine.evaluate_stream(&request).unwrap();
            assert_price_volume_reference_output(
                &source,
                &expected,
                &stream.advance().unwrap().unwrap(),
                panel,
            );
            assert!(stream.advance().is_none());
        }
    }
    assert_eq!(count, 6);
    // These observed memberships contain no entry transitions. The evaluator's
    // raw-intermediate test checks postmask before finalization on this same Data.
    println!("Observed entering member coordinates: {nested_nonmembers}");
    for output in [
        crate::kernels::cs::CsOlsOutput::Slope,
        crate::kernels::cs::CsOlsOutput::Intercept,
        crate::kernels::cs::CsOlsOutput::Fitted,
        crate::kernels::cs::CsOlsOutput::Residual,
    ] {
        assert!(
            crate::kernels::cs::cs_paired_ols(&[], &[], output)
                .expect("empty slice")
                .is_empty()
        );
        assert!(matches!(
            crate::kernels::cs::cs_paired_ols(&[], &[f64::NAN], output),
            Err(crate::FactorError::ContractViolation { .. })
        ));
        assert!(matches!(
            crate::kernels::cs::cs_paired_ols(&[f64::INFINITY], &[f64::NAN], output),
            Err(crate::FactorError::Numerical { .. })
        ));
    }
    println!(
        "CS paired OLS participation:24 actual selected programs, four nested postmasks, joint-pair and off-axis floors, shape/Inf rejection"
    );
}

#[test]
fn expr_cs_paired_ols_descriptor_closure() {
    use crate::legacy::factor_warehouse::{CheckedFactorReleaseInput, UniverseSelectionDecl};
    use crate::legacy::registry::CheckedFactorContract;
    use crate::operator::{
        ConstructionArgRole, ConstructionDomain, OperatorCapability, OperatorSyntax,
    };
    use alfars_contracts::domain_ids::expr::FactorDirection;
    let registry = platform();
    let carriers =
        alfars_data::legacy::research::oracle_export::cs_rank_reference_carriers().unwrap();
    let evidence = GateEvidence {
        definition_doc: "docs/user-guide/expression-engine.md".into(),
        inspection_report: "target/expr-cs-ols-implementation-review.md".into(),
        code_id: "CR-108 codec verification".into(),
        dependency_data: carriers.products[0]
            .panel
            .version()
            .inputs()
            .iter()
            .map(|input| input.version().dataset)
            .collect(),
        version: "1".into(),
        author: "CR-108 construction test".into(),
    };
    // Preserve CR-108's exact historical projection; later additive rows have
    // their own whole-platform closure test.
    let all = registry.list();
    let listed = &all[..79];
    assert_eq!(listed.len(), 79);
    let historical = listed[..75]
        .iter()
        .map(|id| format!("{:?}\n", registry.descriptor(&id.0).unwrap()))
        .collect::<String>();
    assert_eq!(
        historical,
        include_str!("../../../tests/golden/expr_corpus/cs_paired_ols_old75_descriptors.txt")
    );
    assert_eq!(
        listed[75..]
            .iter()
            .map(|id| id.0.as_str())
            .collect::<Vec<_>>(),
        CS_OLS_NAMES
    );
    let rejected = listed
        .iter()
        .filter(|id| {
            registry.descriptor(&id.0).unwrap().capability() != &OperatorCapability::Executable
        })
        .map(|id| id.0.as_str())
        .collect::<Vec<_>>();
    assert_eq!(rejected, ["cs_neighbor_agg", "event_agg"]);
    for name in CS_OLS_NAMES {
        let descriptor = registry.descriptor(name).unwrap();
        let contract = descriptor.contract();
        assert_eq!(descriptor.syntax(), OperatorSyntax::Call);
        assert_eq!(descriptor.capability(), &OperatorCapability::Executable);
        assert_eq!(contract.version.0, 1);
        assert_eq!(descriptor.construction_schema_version(), 1);
        assert!(contract.aliases.is_empty() && contract.dependencies.is_empty());
        assert_eq!(
            contract.boundary.window_fill,
            WindowFill::Partial { min_periods: 2 }
        );
        assert_eq!(contract.boundary.empty_input, EmptyInput::NaN);
        assert_eq!(contract.boundary.all_missing, AllMissing::NaN);
        assert_eq!(contract.domain.zero_division, ZeroDivision::NaN);
        assert_eq!(contract.domain.negative_value, NegativeValue::Allow);
        assert_eq!(contract.rank_semantics.tie_rule, TieRule::Average);
        assert_eq!(
            contract.rank_semantics.rank_stability,
            RankStability::Stable
        );
        assert_eq!(descriptor.output().dtype, ValueType::Scalar);
        assert_eq!(descriptor.output().value_domain, ValueDomain::Numeric);
        assert_eq!(descriptor.arguments().len(), 2);
        for (argument, expected) in descriptor.arguments().iter().zip(["y", "x"]) {
            assert_eq!(argument.name(), expected);
            assert_eq!(argument.dtype(), ValueType::Scalar);
            assert_eq!(argument.role(), ConstructionArgRole::Value);
            assert_eq!(argument.domain(), ConstructionDomain::Any);
            assert!(!argument.optional());
        }
        let source = format!("{name}(1d:close,1d:open)");
        let checked = parse_checked_program(&source, &registry).unwrap();
        let mut builder = registry.builder();
        let y = builder.column("1d:close".into()).unwrap();
        let x = builder.column("1d:open".into()).unwrap();
        let root = builder.call(contract.id.clone(), &[y, x]).unwrap();
        let built = builder.finish(root).unwrap();
        assert_eq!(built.canonical(), checked.canonical());
        assert_eq!(built.key(), checked.key());
        assert_eq!(
            built.operator_construction_closure(),
            checked.operator_construction_closure()
        );
        assert_ne!(
            checked.key(),
            parse_checked_program(&format!("{name}(1d:open,1d:close)"), &registry)
                .unwrap()
                .key()
        );
        for arguments in [
            "",
            "1d:close",
            "1d:close,1d:open,2",
            "vec(book),1d:open",
            "1d:close,vec(book)",
        ] {
            assert!(parse_checked_program(&format!("{name}({arguments})"), &registry).is_err());
        }
        let expression = checked.normalized().clone();
        let checked_contract = CheckedFactorContract::check(
            make_contract(expression.clone(), expression.operators(), Vec::new()),
            &registry,
        )
        .unwrap();
        // Codec-only declaration: this test binds no market observations or mask.
        let release = CheckedFactorReleaseInput::derive(
            checked_contract,
            UniverseSelectionDecl::from_test_named_pit("000300.SH", []).unwrap(),
            FactorDirection::Long,
            Vec::new(),
            evidence.clone(),
            1,
            None,
            None,
            &registry,
        )
        .unwrap();
        let bytes = release.encode_canonical(&registry).unwrap();
        let decoded = CheckedFactorReleaseInput::decode_canonical(&bytes, &registry).unwrap();
        assert_eq!(decoded.encode_canonical(&registry).unwrap(), bytes);
        let mut unavailable = OperatorRegistry::empty_for_tests();
        let mut changed = contract.clone();
        changed.version = OperatorVersion(2);
        unavailable.register(changed).unwrap();
        assert!(CheckedFactorReleaseInput::decode_canonical(&bytes, &unavailable).is_err());
    }
    println!(
        "CS paired OLS: old75 full ordered descriptors unchanged; historical79/77 executable; parser, builder, codec and historical identity checks pass"
    );
}

#[test]
fn expr_cs_paired_ols_preserves_existing_regression() {
    expr_paired_ols_kernel_matches_native();
    expr_reference_fifteen_regression_candidates_match_native_python();
}

#[test]
fn expr_reference_hf_distributions_compact_matches_native() {
    compare_compact_packet(
        "hf_distributions_compact.json",
        "expr-hf-distributions-compact-v1",
        (11, 88, 176),
    );
}

#[test]
fn expr_reference_daily_compact_matches_native() {
    compare_compact_packet("daily_compact.json", "expr-daily-compact-v1", (18, 46, 46));
}

#[test]
fn expr_reference_hf_flows_compact_matches_native() {
    compare_compact_packet(
        "hf_flows_compact.json",
        "expr-hf-flows-compact-v1",
        (13, 120, 304),
    );
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_hf_returns_compact_matches_native() {
    let evaluations = compare_compact_packet(
        "hf_returns_compact.json",
        "expr-hf-returns-compact-v1",
        (2, 8, 16),
    );
    // Different formulas, EPS denominators and field bindings must all execute.
    assert_eq!(evaluations, 16);
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_next_daily_compact_matches_native() {
    let evaluations = compare_compact_packet(
        "next_daily_compact.json",
        "expr-next-daily-compact-v1",
        (14, 44, 60),
    );
    // The two KDJ originals share 12 exact programs. Every expected plane is
    // still checked; all distinct programs and the two Alpha84 errors execute.
    assert_eq!(evaluations, 48);
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_remaining_daily_compact_matches_native() {
    let evaluations = compare_compact_packet(
        "remaining_daily_compact.json",
        "expr-remaining-daily-compact-v1",
        (16, 46, 130),
    );
    // Repeated source equations reuse execution, with all 130 native planes
    // still checked independently against both public evaluation modes.
    assert_eq!(evaluations, 72);
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_remaining_hf_compact_matches_native() {
    let evaluations = compare_compact_packet(
        "remaining_hf_compact.json",
        "expr-remaining-hf-compact-v1",
        (41, 194, 404),
    );
    assert_eq!(evaluations, 292);
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_further_daily_compact_matches_native() {
    compare_compact_packet(
        "further_daily_compact.json",
        "expr-further-daily-compact-v1",
        (26, 100, 188),
    );
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_further_hf_compact_matches_native() {
    compare_compact_packet(
        "further_hf_compact.json",
        "expr-further-hf-compact-v1",
        (7, 28, 56),
    );
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_smoothing_regression_compact_matches_native() {
    compare_compact_packet(
        "smoothing_regression_compact.json",
        "expr-smoothing-regression-compact-v1",
        (11, 34, 120),
    );
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_selected_hf_compact_matches_native() {
    compare_compact_packet(
        "selected_hf_compact.json",
        "expr-selected-hf-compact-v1",
        (12, 40, 168),
    );
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_selection_event_compact_matches_native() {
    compare_compact_packet(
        "selection_event_compact.json",
        "expr-selection-event-compact-v1",
        (20, 84, 260),
    );
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_salience_distribution_compact_matches_native() {
    compare_compact_packet(
        "salience_distribution_compact.json",
        "expr-salience-distribution-compact-v1",
        (10, 60, 272),
    );
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_market_residual_compact_matches_native() {
    compare_compact_packet(
        "market_residual_compact.json",
        "expr-market-residual-compact-v1",
        (10, 44, 236),
    );
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_report_slot_compact_matches_native() {
    compare_compact_packet(
        "report_slot_compact.json",
        "expr-report-slot-compact-v1",
        (7, 28, 92),
    );
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_reversal_depth_compact_matches_native() {
    compare_compact_packet(
        "reversal_depth_compact.json",
        "expr-reversal-depth-compact-v1",
        (10, 44, 368),
    );
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_patent_coverage_compact_matches_native() {
    compare_compact_packet(
        "patent_coverage_compact.json",
        "expr-patent-coverage-compact-v1",
        (13, 32, 104),
    );
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_ambiguity_volatility_compact_matches_native() {
    compare_compact_packet(
        "ambiguity_volatility_compact.json",
        "expr-ambiguity-volatility-compact-v1",
        (9, 32, 368),
    );
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_arpp_compact_matches_native() {
    compare_compact_packet("arpp_compact.json", "expr-arpp-compact-v1", (1, 4, 36));
}

#[test]
#[ignore = "generate source-only programs before numerical reference generation"]
fn expr_reference_multivariate_programs_fit_existing_limits() {
    assert_reference_programs_admit("target/expr-reference-multivariate-programs.json");
}

#[test]
#[ignore = "source-only construction before late-group numerical references"]
fn expr_reference_late_programs_fit_existing_limits() {
    assert_reference_programs_admit("target/expr-reference-late-programs.json");
}

fn assert_reference_programs_admit(path: &str) {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let programs: Vec<String> =
        serde_json::from_slice(&std::fs::read(root.join(path)).unwrap()).unwrap();
    assert!(!programs.is_empty());
    let registry = platform();
    let mut maxima = [0; 3];
    for (index, source) in programs.iter().enumerate() {
        let expression = parse_checked_program(source, &registry)
            .unwrap_or_else(|error| panic!("program {index}: {error:?}"));
        let stats = expression.normalized().admit().unwrap();
        maxima[0] = maxima[0].max(stats.unique_nodes);
        maxima[1] = maxima[1].max(stats.edges);
        maxima[2] = maxima[2].max(stats.max_depth);
    }
    println!(
        "{} complete programs admitted; maximum nodes/edges/depth={maxima:?}",
        programs.len()
    );
}

fn build_reference_program(
    program: &serde_json::Value,
    registry: &OperatorRegistry,
) -> crate::CheckedExpr {
    let mut builder = registry.builder();
    let mut built = Vec::new();
    for node in program["nodes"].as_array().unwrap() {
        let args: Vec<_> = node["args"]
            .as_array()
            .unwrap()
            .iter()
            .map(|arg| built[arg.as_u64().unwrap() as usize])
            .collect();
        let value = node["value"].as_str().unwrap();
        let result = match node["kind"].as_str().unwrap() {
            "integer" => builder.literal(Literal::Integer(value.parse().unwrap())),
            "float" => builder.literal(Literal::Float(value.parse().unwrap())),
            "column" => builder.column(value.into()),
            "binary" => builder.binary(
                registry.resolve(value).unwrap().id.clone(),
                args[0],
                args[1],
            ),
            "call" => {
                let descriptor = registry.descriptor(value).unwrap();
                let id = descriptor.contract().id.clone();
                match descriptor.syntax() {
                    crate::OperatorSyntax::Unary => builder.unary(id, args[0]),
                    crate::OperatorSyntax::Binary => builder.binary(id, args[0], args[1]),
                    crate::OperatorSyntax::Call => builder.call(id, &args),
                    syntax => panic!("unexpected scalar operator syntax {syntax:?}"),
                }
            }
            "conditional" => builder.conditional(args[0], args[1], args[2]),
            kind => panic!("unknown public builder instruction {kind}"),
        };
        built.push(result.expect("public builder instruction admission"));
    }
    let nodes = program["nodes"].as_array().unwrap();
    let mut uses = vec![0; nodes.len()];
    for node in nodes {
        for argument in node["args"].as_array().unwrap() {
            uses[argument.as_u64().unwrap() as usize] += 1;
        }
    }
    let mut root = built[program["root"].as_u64().unwrap() as usize];
    // Preserve the existing ownership rule: each reused allocation belongs to
    // an active Let, with dependencies bound before their consumers.
    for index in (0..nodes.len()).rev() {
        if uses[index] > 1 {
            root = builder
                .let_binding(format!("ref_builder_{index}"), built[index], root)
                .expect("public shared-node owner admission");
        }
    }
    builder
        .finish(root)
        .expect("public builder complete-root admission")
}

#[test]
#[ignore = "explicit complete public builder resource check"]
fn expr_reference_builder_programs_fit_existing_limits() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let programs: Vec<serde_json::Value> = serde_json::from_slice(
        &std::fs::read(root.join("target/expr-reference-builder-programs.json")).unwrap(),
    )
    .unwrap();
    assert!(!programs.is_empty());
    let registry = platform();
    let mut maxima = [0; 3];
    for program in &programs {
        let expression = build_reference_program(program, &registry);
        let stats = expression.structural();
        maxima[0] = maxima[0].max(stats.unique_nodes());
        maxima[1] = maxima[1].max(stats.child_edges());
        maxima[2] = maxima[2].max(stats.maximum_depth());
    }
    println!(
        "{} complete public builder programs admitted; maximum nodes/edges/depth={maxima:?}",
        programs.len()
    );
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_multivariate_residual_compact_matches_native() {
    compare_compact_packet(
        "multivariate_residual_compact.json",
        "expr-multivariate-residual-compact-v1",
        (13, 60, 664),
    );
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_final_hf_regression_compact_matches_native() {
    compare_compact_packet_using(
        "final_hf_regression_compact.json",
        "expr-final-hf-regression-compact-v1",
        (5, 18, 380),
        true,
    );
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_trimmed_quantile_compact_matches_native() {
    compare_compact_packet(
        "trimmed_quantile_compact.json",
        "expr-trimmed-quantile-compact-v1",
        (2, 8, 96),
    );
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_wide_daily_compact_matches_native() {
    compare_compact_packet_using(
        "wide_daily_compact.json",
        "expr-wide-daily-compact-v1",
        (4, 14, 316),
        true,
    );
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_long_beta_tail_compact_matches_native() {
    compare_compact_packet_using(
        "long_beta_tail_compact.json",
        "expr-long-beta-tail-compact-v1",
        (5, 32, 672),
        true,
    );
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_hf_residual_neutralization_compact_matches_native() {
    compare_compact_packet_using(
        "hf_residual_neutralization_compact.json",
        "expr-hf-residual-neutralization-compact-v1",
        (16, 96, 2064),
        true,
    );
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_supplied_input_compact_matches_native() {
    compare_compact_packet_using(
        "supplied_input_compact.json",
        "expr-supplied-input-compact-v1",
        (13, 40, 1000),
        true,
    );
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_momentum_slot_compact_matches_native() {
    compare_compact_packet_using(
        "momentum_slot_compact.json",
        "expr-momentum-slot-compact-v1",
        (10, 36, 304),
        true,
    );
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_peer_network_compact_matches_native() {
    compare_compact_packet_using(
        "peer_network_compact.json",
        "expr-peer-network-compact-v1",
        (14, 56, 764),
        true,
    );
}

#[test]
#[ignore = "targeted intermediate-value diagnosis on genuine Data"]
fn expr_reference_wide_intermediate_diagnostic() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let diagnostic: serde_json::Value = serde_json::from_slice(
        &std::fs::read(root.join("target/expr-reference-diagnostic-programs.json")).unwrap(),
    )
    .unwrap();
    let (panel, _) = real_wide_reference_panel();
    let registry = platform();
    let engine = EvalEngine::new(&registry);
    let first = diagnostic["first_row"].as_u64().unwrap() as usize;
    let last = diagnostic["last_row"].as_u64().unwrap() as usize;
    let column = diagnostic["column"].as_u64().unwrap() as usize;
    assert!(first <= last && last < panel.dates().len());
    assert!(column < panel.instruments().len());
    let mut results = serde_json::Map::new();
    for program in diagnostic["programs"].as_array().unwrap() {
        let name = program["name"].as_str().unwrap();
        let expression =
            parse_checked_program(program["source"].as_str().unwrap(), &registry).unwrap();
        let request = PreparedEvalRequest::new(
            FactorId::new(1_200_000),
            expression,
            vec![ExprInput::panel(panel.clone())],
            "CN".into(),
            None,
            None,
            &registry,
        )
        .unwrap();
        let value = engine.evaluate_batch(&request).unwrap();
        let cells = (first..=last)
            .map(|row| {
                let index = row * panel.instruments().len() + column;
                serde_json::json!({"row": row, "value": value.values()[index],
                "bits": format!("{:016x}", value.values()[index].to_bits()),
                "missing": value.missing()[index]})
            })
            .collect::<Vec<_>>();
        results.insert(name.into(), serde_json::json!(cells));
    }
    let path = root.join("target/expr-reference-diagnostic-public.json");
    std::fs::write(&path, serde_json::to_vec(&results).unwrap()).unwrap();
    println!(
        "{} intermediate planes at rows {first}..={last}, column {column}: {}",
        results.len(),
        path.display()
    );
}

#[test]
fn expr_reference_product_prefix_matches_sliding_real_windows() {
    // The full public test replays this Data-owned carrier. Here the extra
    // actual observation forces the old sliding path for a cheap regression.
    let carrier: serde_json::Value =
        serde_json::from_slice(&crate::load_evidence_bytes("long-ohlcv-v1/carrier.json")).unwrap();
    let mut checked = 0;
    let mut domains = [0_usize; 4]; // Missing, zero, negative, infinite inputs.
    for column in 0..2 {
        let field = |name: &str| {
            carrier["values"][name]
                .as_array()
                .unwrap()
                .iter()
                .skip(column)
                .step_by(2)
                .map(|cell| {
                    if cell["missing_reason"].is_null() {
                        f64::from_bits(
                            u64::from_str_radix(cell["value_f64_bits"].as_str().unwrap(), 16)
                                .unwrap(),
                        )
                    } else {
                        f64::NAN
                    }
                })
                .collect::<Vec<_>>()
        };
        let prices = field("close");
        let returns = prices
            .iter()
            .enumerate()
            .map(|(i, price)| {
                if i == 0 {
                    f64::NAN
                } else {
                    price / prices[i - 1] - 1.0
                }
            })
            .collect::<Vec<_>>();
        let gross = returns.iter().map(|r| 1.0 + r).collect::<Vec<_>>();
        let masked = returns
            .iter()
            .map(|r| r * if *r > 0.0 { 1.0 } else { 0.0 })
            .collect::<Vec<_>>();
        let amount = field("amount");
        // Actual amount products exercise genuine overflow, then become
        // nonfinite inputs to a second product, without fabricated values.
        let nested = kernels::ts_product(&amount[..257], 256);
        for source in [&prices, &gross, &returns, &masked, &nested] {
            for start in [0, 51] {
                for length in [1, 2, 20, 64, 128] {
                    let values = &source[start..start + length + 1];
                    let old = kernels::ts_product_sliding_reference(values, length);
                    let prefix = kernels::ts_product(&values[..length], length);
                    let wider = kernels::ts_product(&values[..length], length + 17);
                    for i in 0..length {
                        domains[0] += usize::from(values[i].is_nan());
                        domains[1] += usize::from(values[i] == 0.0);
                        domains[2] +=
                            usize::from(!values[i].is_nan() && values[i].is_sign_negative());
                        domains[3] += usize::from(values[i].is_infinite());
                        for actual in [prefix[i], wider[i]] {
                            if old[i].is_nan() {
                                assert!(actual.is_nan());
                            } else {
                                assert_eq!(actual.to_bits(), old[i].to_bits());
                            }
                            checked += 1;
                        }
                    }
                }
            }
        }
    }
    assert!(domains.iter().all(|count| *count > 0));
    println!("exact product prefix: checked={checked}; Missing/zero/negative/infinite={domains:?}");
}

#[test]
fn expr_reference_product_sliding_matches_old_real_windows() {
    let carrier: serde_json::Value =
        serde_json::from_slice(&crate::load_evidence_bytes("long-ohlcv-v1/carrier.json")).unwrap();
    let mut checked = 0;
    let mut recovered_zero = 0;
    let mut recovered_infinity = 0;
    let mut old_time = std::time::Duration::ZERO;
    let mut new_time = std::time::Duration::ZERO;
    for column in 0..2 {
        let field = |name: &str| {
            carrier["values"][name]
                .as_array()
                .unwrap()
                .iter()
                .skip(column)
                .step_by(2)
                .map(|cell| {
                    if cell["missing_reason"].is_null() {
                        f64::from_bits(
                            u64::from_str_radix(cell["value_f64_bits"].as_str().unwrap(), 16)
                                .unwrap(),
                        )
                    } else {
                        f64::NAN
                    }
                })
                .collect::<Vec<_>>()
        };
        let prices = field("close");
        let returns = prices
            .iter()
            .enumerate()
            .map(|(i, price)| {
                if i == 0 {
                    f64::NAN
                } else {
                    price / prices[i - 1] - 1.0
                }
            })
            .collect::<Vec<_>>();
        let gross = returns.iter().map(|r| 1.0 + r).collect::<Vec<_>>();
        let masked = returns
            .iter()
            .map(|r| r * if *r > 0.0 { 1.0 } else { 0.0 })
            .collect::<Vec<_>>();
        let amount = field("amount");
        // Overflow operands are results of actual amount products. Reversing
        // that real operand sequence also exercises infinity expiration.
        let nested = kernels::ts_product_sliding_reference(&amount[..257], 256);
        for source in [&prices, &gross, &returns, &masked, &nested] {
            for start in [0, 51] {
                let forward = source[start..start + 192].to_vec();
                let reverse = forward.iter().copied().rev().collect::<Vec<_>>();
                for values in [&forward, &reverse] {
                    for width in [0_usize, 1, 2, 5, 20, 64, 128, 191, 192, 193, 256] {
                        let timer = std::time::Instant::now();
                        let old = kernels::ts_product_sliding_reference(values, width);
                        old_time += timer.elapsed();
                        let timer = std::time::Instant::now();
                        let new = kernels::ts_product(values, width);
                        new_time += timer.elapsed();
                        for row in 0..values.len() {
                            if old[row].is_nan() {
                                assert!(new[row].is_nan());
                            } else {
                                assert_eq!(new[row].to_bits(), old[row].to_bits());
                            }
                            checked += 1;
                            if row >= width.max(1) && new[row].is_finite() {
                                let expired = values[row - width.max(1)];
                                recovered_zero += usize::from(expired == 0.0 && new[row] != 0.0);
                                recovered_infinity += usize::from(expired.is_infinite());
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(recovered_zero > 0 && recovered_infinity > 0);
    println!(
        "exact product sliding: {checked} cells; zero recovery={recovered_zero}, infinity recovery={recovered_infinity}; old={old_time:?}, new={new_time:?}"
    );
}

#[test]
fn expr_reference_fourth_power_real_rounding_probe() {
    // Regression anchor for the existing native-pow profile. Fraction/Decimal
    // give 40734d0989aa06f7 here; that ideal-rounding difference is diagnostic.
    let (panel, _) = real_long_reference_panel("fourth-power rounding witness");
    let registry = platform();
    let engine = EvalEngine::new(&registry);
    let evaluate = |source| {
        let expression = parse_checked_program(source, &registry).unwrap();
        let request = PreparedEvalRequest::new(
            FactorId::new(1_200_000),
            expression,
            vec![ExprInput::panel(panel.clone())],
            "CN".into(),
            None,
            None,
            &registry,
        )
        .unwrap();
        engine.evaluate_batch(&request).unwrap()
    };
    let position = 1632 * panel.instruments().len();
    let deviation = evaluate("ts_std(1d:close,750)");
    assert!(deviation.missing()[position].is_none());
    assert_eq!(
        deviation.values()[position].to_bits(),
        0x4010_c4a3_e73b_e6b8
    );
    let power = evaluate("ts_std(1d:close,750)^4");
    let ratio = evaluate("ts_mean(1d:close,750)/(ts_std(1d:close,750)^4)");
    assert!(power.missing()[position].is_none());
    assert!(ratio.missing()[position].is_none());
    assert_eq!(power.values()[position].to_bits(), 0x4073_4d09_89aa_06f8);
    assert_eq!(ratio.values()[position].to_bits(), 0x3fa3_e012_7456_9660);
    println!(
        "fourth-power genuine witness: operand={:016x} Rust_power={:016x} Python_power=40734d0989aa06f8 exact_power=40734d0989aa06f7 Rust_ratio={:016x} exact_ratio=3fa3e01274569661",
        deviation.values()[position].to_bits(),
        power.values()[position].to_bits(),
        ratio.values()[position].to_bits()
    );
}

const WIDE_REFERENCE_SYMBOLS: [&str; 6] = [
    "000001.SZ",
    "000002.SZ",
    "600731.SH",
    "000005.SZ",
    "600000.SH",
    "600006.SH",
];
const WIDE_REFERENCE_FIELDS: [&str; 7] =
    ["amount", "close", "high", "low", "open", "volume", "vwap"];

fn real_wide_reference_panel() -> (Panel, DatasetRegistry) {
    let anchor = "wide expression reference carrier";
    real_field_panel(
        anchor,
        &WIDE_REFERENCE_FIELDS,
        alfars_data::testkit::tushare_daily_ohlc_symbols_window(
            anchor,
            Date::from_civil(2010, 1, 4).unwrap(),
            Date::from_civil(2024, 6, 14).unwrap(),
            &WIDE_REFERENCE_SYMBOLS,
        ),
    )
}

#[test]
#[ignore = "explicit read-only real-history availability measurement"]
fn expr_reference_longer_data_availability() {
    let anchor = "longer expression history availability";
    let (panel, _) = real_field_panel(
        anchor,
        &WIDE_REFERENCE_FIELDS,
        alfars_data::testkit::tushare_daily_ohlc_symbols_window(
            anchor,
            Date::from_civil(2000, 1, 4).unwrap(),
            Date::from_civil(2024, 6, 14).unwrap(),
            &WIDE_REFERENCE_SYMBOLS,
        ),
    );
    let width = panel.instruments().len();
    println!(
        "actual history: rows={} instruments={} first={:?} last={:?}",
        panel.dates().len(),
        width,
        panel.dates().first(),
        panel.dates().last()
    );
    let masks =
        WIDE_REFERENCE_FIELDS.map(|name| panel.field_missing(&FieldName::new(name)).unwrap());
    for (column, instrument) in panel.instruments().iter().enumerate() {
        let symbol = WIDE_REFERENCE_SYMBOLS
            .iter()
            .find(|symbol| {
                alfars_data::storage::sources::stable_instrument_id(symbol) == *instrument
            })
            .unwrap();
        for field in 0..=WIDE_REFERENCE_FIELDS.len() {
            let mut present = 0;
            let mut run = 0;
            let mut maximum = 0;
            for row in 0..panel.dates().len() {
                let index = row * width + column;
                let complete = if field == WIDE_REFERENCE_FIELDS.len() {
                    masks.iter().all(|mask| mask[index].is_none())
                } else {
                    masks[field][index].is_none()
                };
                if complete {
                    present += 1;
                    run += 1;
                    maximum = maximum.max(run);
                } else {
                    run = 0;
                }
            }
            println!(
                "{symbol} {}: present={present} max_complete_run={maximum}",
                WIDE_REFERENCE_FIELDS.get(field).copied().unwrap_or("all7")
            );
        }
    }
}

fn wide_reference_input(panel: &Panel, registry: &DatasetRegistry) -> serde_json::Value {
    assert_eq!(panel.version().price_basis(), PanelPriceBasis::Raw);
    assert_eq!(panel.instruments().len(), WIDE_REFERENCE_SYMBOLS.len());
    assert_eq!(panel.fields(), &WIDE_REFERENCE_FIELDS.map(FieldName::new));
    let dates = panel
        .dates()
        .iter()
        .map(|date| date.date().as_naive().format("%Y-%m-%d").to_string())
        .collect::<Vec<_>>();
    let instruments = panel
        .instruments()
        .iter()
        .map(|instrument| {
            let symbol = WIDE_REFERENCE_SYMBOLS
                .iter()
                .find(|symbol| alfars_data::storage::sources::stable_instrument_id(symbol) == *instrument)
                .expect("declared genuine symbol");
            serde_json::json!({"symbol": symbol, "instrument_id_u64": instrument.as_u64().to_string()})
        })
        .collect::<Vec<_>>();
    let cells = dates.len() * instruments.len();
    let mut values = serde_json::Map::new();
    let mut domains = serde_json::Map::new();
    for field in WIDE_REFERENCE_FIELDS {
        let plane = panel.field_values(&FieldName::new(field)).unwrap();
        let missing = panel.field_missing(&FieldName::new(field)).unwrap();
        assert_eq!(plane.len(), cells);
        assert_eq!(missing.len(), cells);
        assert!(
            plane
                .iter()
                .zip(missing)
                .all(|(v, m)| m.is_some() || v.is_finite())
        );
        let present = missing.iter().filter(|reason| reason.is_none()).count();
        domains.insert(
            field.into(),
            serde_json::json!({"present": present, "missing": cells - present}),
        );
        values.insert(field.into(), serde_json::json!(plane.iter().zip(missing).map(|(v, m)|
            serde_json::json!({"value_f64_bits": format!("{:016x}", v.to_bits()), "missing_reason": m})
        ).collect::<Vec<_>>()));
    }
    let stable = alfars_data::legacy::research::StablePanelVersion::from_runtime(
        panel.version(),
        panel.dates(),
        panel.instruments(),
        registry,
        "1d",
        None,
        None,
    )
    .unwrap();
    let wire = panel.core().to_wire();
    let replay = stable.try_into_panel(&wire, registry).unwrap();
    assert_eq!(replay.core(), panel.core());
    assert_eq!(replay.version(), panel.version());
    assert_eq!(replay.marks(), panel.marks());
    let old: serde_json::Value =
        serde_json::from_slice(&crate::load_evidence_bytes("long-ohlcv-v1/carrier.json")).unwrap();
    assert_eq!(serde_json::json!(dates), old["row_axis"]["values"]);
    for (old_column, instrument) in old["instrument_axis"]["values"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        let column = instruments
            .iter()
            .position(|current| current == instrument)
            .unwrap();
        for field in WIDE_REFERENCE_FIELDS {
            for row in 0..dates.len() {
                assert_eq!(
                    values[field][row * instruments.len() + column],
                    old["values"][field][row * 2 + old_column]
                );
            }
        }
    }
    serde_json::json!({
        "schema": "expr-reference-wide-ohlcv-input-v1",
        "data_query": {"start": "2010-01-04", "end": "2024-06-14", "frequency": "1d", "price_basis": "Raw", "fields": WIDE_REFERENCE_FIELDS, "as_of_micros": stable.as_of_micros},
        "row_axis": {"values": dates}, "instrument_axis": {"values": instruments},
        "session_count": panel.dates().len(), "cells_per_field": cells,
        "field_count": WIDE_REFERENCE_FIELDS.len(), "value_count": cells * WIDE_REFERENCE_FIELDS.len(),
        "values": values, "field_domain": domains, "quality_marks": panel.marks(),
        "stable_panel_version": stable, "panel_wire": wire,
    })
}

#[test]
#[ignore = "explicit genuine Data carrier export"]
fn expr_reference_wide_ohlcv_carrier_export() {
    let (panel, registry) = real_wide_reference_panel();
    let carrier = wide_reference_input(&panel, &registry);
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/golden/expr_corpus/wide_ohlcv_carrier.json");
    let mut destination = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)
        .unwrap();
    serde_json::to_writer(&mut destination, &carrier).unwrap();
    println!(
        "wide carrier: rows={} instruments={} fields={} path={}",
        panel.dates().len(),
        panel.instruments().len(),
        panel.fields().len(),
        path.display()
    );
}

#[test]
fn expr_reference_wide_ohlcv_carrier_replays_actual_data() {
    let (panel, registry) = real_wide_reference_panel();
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/golden/expr_corpus/wide_ohlcv_carrier.json");
    let expected: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    assert_eq!(wide_reference_input(&panel, &registry), expected);
    println!(
        "wide Data replay: {} rows, {} instruments, {} fields; values/reasons/axes/versions/marks exact",
        panel.dates().len(),
        panel.instruments().len(),
        panel.fields().len()
    );
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_volume_rank_compact_matches_native() {
    compare_compact_packet(
        "volume_rank_compact.json",
        "expr-volume-rank-compact-v1",
        (8, 40, 400),
    );
}

fn compare_compact_packet(file: &str, schema: &str, expected: (usize, usize, u64)) -> usize {
    compare_compact_packet_using(file, schema, expected, false)
}

fn compare_compact_packet_using(
    file: &str,
    schema: &str,
    expected: (usize, usize, u64),
    wide: bool,
) -> usize {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let packet: serde_json::Value = serde_json::from_slice(
        &std::fs::read(root.join("tests/golden/expr_corpus").join(file))
            .expect("generate the independently checked reference packet"),
    )
    .unwrap();
    assert_eq!(packet["schema"], schema);
    let (panel, carrier) = if wide {
        let (panel, registry) = real_wide_reference_panel();
        let carrier: serde_json::Value = serde_json::from_slice(
            &std::fs::read(root.join("tests/golden/expr_corpus/wide_ohlcv_carrier.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(wide_reference_input(&panel, &registry), carrier);
        (panel, carrier)
    } else {
        let (panel, data_registry) = real_long_reference_panel(schema);
        let carrier: serde_json::Value =
            serde_json::from_slice(&crate::load_evidence_bytes("long-ohlcv-v1/carrier.json"))
                .unwrap();
        assert_eq!(long_reference_input(&panel, &data_registry), carrier);
        (panel, carrier)
    };
    assert_eq!(packet["row_axis"], carrier["row_axis"]);
    assert_eq!(packet["instrument_axis"], carrier["instrument_axis"]);
    compare_compact_packet_panel(&packet, &panel, expected)
}

fn compare_compact_packet_panel(
    packet: &serde_json::Value,
    panel: &Panel,
    expected: (usize, usize, u64),
) -> usize {
    let schema = packet["schema"].as_str().unwrap();
    let registry = platform();
    let engine = EvalEngine::new(&registry);
    let mut ids = std::collections::BTreeSet::new();
    let mut outputs = 0;
    let mut present = 0;
    let mut missing = 0;
    let mut numerical_errors = 0;
    // One immutable panel per call. Keep both modes so every native expectation
    // is compared directly, including when its comparator permits log rounding.
    let mut evaluations = std::collections::HashMap::new();
    let cases = packet["cases"].as_array().unwrap();
    assert_eq!(cases.len(), expected.1);
    for case in cases {
        ids.insert(case["case_id"].as_str().unwrap());
        for output in case["outputs"].as_array().unwrap() {
            let output_name = &output["name"];
            let output = match output.get("program_index") {
                Some(index) => &packet["programs"][index.as_u64().unwrap() as usize],
                None => output,
            };
            let builder_program = output.get("builder_program");
            let source = match builder_program {
                Some(program) => program.to_string(),
                None => output["expr_formula"].as_str().unwrap().to_owned(),
            };
            let label = format!(
                "source={} profile={} mapping={} variant={} output={}",
                case["ordinal"], case["profile"], case["mapping"], case["variant"], output_name
            );
            if let Some(expected_error) = output.get("expected_error") {
                assert_eq!(expected_error["kind"], "Numerical");
                let expression = parse_checked_program(&source, &registry).unwrap();
                let request = PreparedEvalRequest::new(
                    FactorId::new(1_100_000 + outputs),
                    expression,
                    vec![ExprInput::panel(panel.clone())],
                    "CN".into(),
                    None,
                    None,
                    &registry,
                )
                .unwrap();
                let expected = FactorError::Numerical {
                    detail: "inf produced by operator kernel".into(),
                };
                assert_eq!(
                    engine.evaluate_batch(&request).unwrap_err(),
                    expected,
                    "{label}"
                );
                match engine.evaluate_stream(&request) {
                    Err(error) => assert_eq!(error, expected, "{label}"),
                    Ok(_) => panic!("{label}: stream accepted a native infinity"),
                }
                println!(
                    "{label}: expected Numerical; {}",
                    expected_error["native_witness"]
                );
                numerical_errors += 1;
                outputs += 1;
                continue;
            }
            let (batch, streamed) = evaluations
                .entry((source.clone(), output["comparator"].to_string()))
                .or_insert_with(|| {
                    let expression = match builder_program {
                        Some(program) => {
                            let built = build_reference_program(program, &registry);
                            let parsed = parse_checked_program(
                                output["expr_formula"].as_str().unwrap(),
                                &registry,
                            )
                            .unwrap_or_else(|error| {
                                panic!("{label}: text construction: {error:?}")
                            });
                            assert_eq!(built.canonical(), parsed.canonical(), "{label}");
                            parsed
                        }
                        None => parse_checked_program(&source, &registry)
                            .unwrap_or_else(|error| panic!("{label}: construction: {error:?}")),
                    };
                    let request = PreparedEvalRequest::new(
                        FactorId::new(1_100_000 + outputs),
                        expression,
                        vec![ExprInput::panel(panel.clone())],
                        "CN".into(),
                        None,
                        None,
                        &registry,
                    )
                    .unwrap();
                    let batch = engine
                        .evaluate_batch(&request)
                        .unwrap_or_else(|error| panic!("{label}: evaluation: {error:?}"));
                    let mut stream = engine.evaluate_stream(&request).unwrap();
                    let streamed = stream.advance().unwrap().unwrap();
                    assert!(stream.advance().is_none(), "{label}: stream exhaustion");
                    (batch, streamed)
                });
            assert_price_volume_reference_output(&label, output, batch, panel);
            assert_eq!(batch.input_version, *panel.version());
            assert_eq!(batch.marks, panel.marks());
            assert_price_volume_reference_output(&label, output, streamed, panel);
            assert_eq!(streamed.input_version, batch.input_version);
            assert_eq!(streamed.instance_fingerprint, batch.instance_fingerprint);
            present += output["present_count"].as_u64().unwrap();
            missing += output["missing_count"].as_u64().unwrap();
            outputs += 1;
        }
    }
    assert_eq!(ids.len(), expected.0);
    assert_eq!(outputs, expected.2);
    println!(
        "{schema}: source_candidates={} paths={} outputs={outputs} unique_evaluations={} numerical_errors={numerical_errors} present={present} Missing={missing}; public batch and stream agree with independent native Python",
        ids.len(),
        cases.len(),
        evaluations.len() + numerical_errors
    );
    evaluations.len() + numerical_errors
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_alpha29_singleton_compact_matches_native() {
    for column in 0..6 {
        for view in ["full", "tail520"] {
            compare_genuine_subset_packet(
                &format!("alpha29_singleton_{column}_{view}_compact.json"),
                "expr-alpha29-singleton-compact-v1",
                &format!("S{column}"),
                view,
                (1, 2, 12),
            );
        }
    }
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_finite_recurrence_compact_matches_native() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    for view in ["head48", "restart51_48", "tail48"] {
        let file = format!("finite_recurrence_{view}_compact.json");
        let packet: serde_json::Value = serde_json::from_slice(
            &std::fs::read(root.join("tests/golden/expr_corpus").join(&file)).unwrap(),
        )
        .unwrap();
        assert!(packet["row_axis"]["values"].as_array().unwrap().len() <= 48);
        compare_genuine_subset_packet(
            &file,
            "expr-finite-recurrence-compact-v1",
            "ALL",
            view,
            (2, 8, 32),
        );
    }
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_long_residual_compact_matches_native() {
    compare_compact_packet_using(
        "long_residual_compact.json",
        "expr-long-residual-compact-v1",
        (3, 6, 30),
        true,
    );
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_final_cs_compact_matches_native() {
    compare_compact_packet_using(
        "final_cs_compact.json",
        "expr-final-cs-compact-v1",
        (3, 12, 144),
        true,
    );
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_hf5_quantile_compact_matches_native() {
    compare_compact_packet_using(
        "hf5_quantile_compact.json",
        "expr-hf5-quantile-compact-v1",
        (1, 4, 24),
        true,
    );
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_final_daily_compact_matches_native() {
    compare_compact_packet_using(
        "final_daily_compact.json",
        "expr-final-daily-compact-v1",
        (6, 18, 100),
        true,
    );
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_final_six_hf_compact_matches_native() {
    compare_compact_packet_using(
        "final_six_hf_compact.json",
        "expr-final-six-hf-compact-v1",
        (6, 126, 948),
        true,
    );
    for subset in ["A", "B"] {
        compare_genuine_subset_packet(
            &format!("final_six_hf_93_{subset}_compact.json"),
            "expr-final-six-hf-subset-v1",
            subset,
            "full",
            (1, 4, 152),
        );
    }
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_quantile_selection_compact_matches_native() {
    compare_compact_packet_using(
        "quantile_selection_compact.json",
        "expr-quantile-selection-compact-v1",
        (1, 12, 168),
        true,
    );
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_smart_money_compact_matches_native() {
    compare_compact_packet_using(
        "smart_money_compact.json",
        "expr-smart-money-compact-v1",
        (3, 12, 132),
        true,
    );
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_top_volume_correlation_compact_matches_native() {
    compare_compact_packet_using(
        "top_volume_correlation_compact.json",
        "expr-top-volume-correlation-compact-v1",
        (1, 2, 8),
        true,
    );
}

fn compare_genuine_subset_packet(
    file: &str,
    schema: &str,
    subset: &str,
    view: &str,
    expected: (usize, usize, u64),
) {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let carrier: serde_json::Value = serde_json::from_slice(
        &std::fs::read(root.join("tests/golden/expr_corpus/wide_ohlcv_carrier.json")).unwrap(),
    )
    .unwrap();
    let packet: serde_json::Value = serde_json::from_slice(
        &std::fs::read(root.join("tests/golden/expr_corpus").join(file)).unwrap(),
    )
    .unwrap();
    assert_eq!(packet["schema"], schema);
    assert_eq!(packet["subset"], subset);
    assert_eq!(packet["view"], view);
    let instruments = packet["instrument_axis"]["values"].as_array().unwrap();
    let symbols: Vec<_> = instruments
        .iter()
        .map(|instrument| instrument["symbol"].as_str().unwrap())
        .collect();
    let dates = packet["row_axis"]["values"].as_array().unwrap();
    let parse_date = |value: &serde_json::Value| {
        let parts: Vec<_> = value.as_str().unwrap().split('-').collect();
        Date::from_civil(
            parts[0].parse().unwrap(),
            parts[1].parse().unwrap(),
            parts[2].parse().unwrap(),
        )
        .unwrap()
    };
    let anchor = format!("{schema} subset {subset} {view}");
    let (panel, _) = real_field_panel(
        &anchor,
        &WIDE_REFERENCE_FIELDS,
        alfars_data::testkit::tushare_daily_ohlc_symbols_window(
            &anchor,
            parse_date(dates.first().unwrap()),
            parse_date(dates.last().unwrap()),
            &symbols,
        ),
    );
    assert_eq!(panel.dates().len(), dates.len());
    assert_eq!(panel.instruments().len(), instruments.len());
    let columns: Vec<_> = instruments
        .iter()
        .enumerate()
        .map(|(column, instrument)| {
            assert_eq!(
                panel.instruments()[column].as_u64().to_string(),
                instrument["instrument_id_u64"].as_str().unwrap()
            );
            carrier["instrument_axis"]["values"]
                .as_array()
                .unwrap()
                .iter()
                .position(|value| value == instrument)
                .unwrap()
        })
        .collect();
    let rows: Vec<_> = dates
        .iter()
        .enumerate()
        .map(|(row, date)| {
            assert_eq!(
                panel.dates()[row]
                    .date()
                    .as_naive()
                    .format("%Y-%m-%d")
                    .to_string(),
                date.as_str().unwrap()
            );
            carrier["row_axis"]["values"]
                .as_array()
                .unwrap()
                .iter()
                .position(|value| value == date)
                .unwrap()
        })
        .collect();
    // Requery genuine Data and compare original observations, including
    // Missing reasons, before using the independent numerical packet.
    for field in WIDE_REFERENCE_FIELDS {
        let values = panel.field_values(&FieldName::new(field)).unwrap();
        let missing = panel.field_missing(&FieldName::new(field)).unwrap();
        for (row, &source_row) in rows.iter().enumerate() {
            for (column, &source_column) in columns.iter().enumerate() {
                let index = row * columns.len() + column;
                assert_eq!(
                    serde_json::json!({
                        "value_f64_bits": format!("{:016x}", values[index].to_bits()),
                        "missing_reason": missing[index],
                    }),
                    carrier["values"][field][source_row * 6 + source_column],
                    "{anchor}: {field} row={row} column={column}"
                );
            }
        }
    }
    println!(
        "{anchor}: {} actual dates, {} actual instruments",
        rows.len(),
        columns.len()
    );
    compare_compact_packet_panel(&packet, &panel, expected);
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_centrality_three_node_compact_matches_native() {
    for subset in ["A", "B"] {
        for view in ["full", "restart", "singleton"] {
            compare_genuine_subset_packet(
                &format!("centrality_three_node_{subset}_{view}_compact.json"),
                "expr-centrality-three-node-compact-v1",
                subset,
                view,
                (3, 12, 144),
            );
        }
    }
}

// Separately reviewed thirty-member fundamental-trend input scope. This path
// computes raw dependency masks only; it never evaluates a source expression.
const FUNDAMENTAL_TREND_FIELDS: [&str; 6] = ["close", "open", "high", "low", "volume", "amount"];
const FUNDAMENTAL_TREND_VIEWS: [(&str, usize, usize); 3] = [
    ("head48", 0, 48),
    ("restart51_48", 51, 99),
    ("tail48", 3460, 3508),
];

fn fundamental_trend_calendar() -> Vec<String> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/golden/expr_corpus/wide_ohlcv_carrier.json");
    let existing: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let dates = existing["row_axis"]["values"]
        .as_array()
        .unwrap()
        .iter()
        .map(|date| date.as_str().unwrap().to_owned())
        .collect::<Vec<_>>();
    assert_eq!(dates.len(), 3508);
    assert_eq!(dates.first().unwrap(), "2010-01-04");
    assert_eq!(dates.last().unwrap(), "2024-06-14");
    dates
}

fn fundamental_trend_date(text: &str) -> Date {
    let pieces = text.split('-').collect::<Vec<_>>();
    Date::from_civil(
        pieces[0].parse().unwrap(),
        pieces[1].parse().unwrap(),
        pieces[2].parse().unwrap(),
    )
    .unwrap()
}

fn fundamental_trend_panel(symbols: &[String], dates: &[String]) -> (Panel, DatasetRegistry) {
    assert_eq!(symbols.len(), 30);
    assert_eq!(dates.len(), 48);
    let borrowed = symbols.iter().map(String::as_str).collect::<Vec<_>>();
    let result = real_field_panel(
        "fundamental trend thirty-member fixed view",
        &FUNDAMENTAL_TREND_FIELDS,
        alfars_data::testkit::tushare_daily_ohlc_symbols_window(
            "fundamental trend thirty-member fixed view",
            fundamental_trend_date(dates.first().unwrap()),
            fundamental_trend_date(dates.last().unwrap()),
            &borrowed,
        ),
    );
    let panel = &result.0;
    assert_eq!(panel.instruments().len(), 30);
    assert_eq!(panel.dates().len(), 48);
    assert_eq!(panel.version().price_basis(), PanelPriceBasis::Raw);
    let mut expected_fields = FUNDAMENTAL_TREND_FIELDS;
    expected_fields.sort();
    assert_eq!(panel.fields(), &expected_fields.map(FieldName::new));
    assert_eq!(
        panel
            .dates()
            .iter()
            .map(|date| date.date().as_naive().format("%Y-%m-%d").to_string())
            .collect::<Vec<_>>(),
        dates
    );
    let actual = panel
        .instruments()
        .iter()
        .copied()
        .collect::<std::collections::BTreeSet<_>>();
    let declared = symbols
        .iter()
        .map(|symbol| alfars_data::storage::sources::stable_instrument_id(symbol))
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(actual, declared, "fixed roster must survive the Data query");
    result
}

fn fundamental_trend_support(panel: &Panel) -> (serde_json::Value, bool) {
    const ROWS: usize = 48;
    const COLUMNS: usize = 30;
    let planes =
        FUNDAMENTAL_TREND_FIELDS.map(|name| panel.field_values(&FieldName::new(name)).unwrap());
    let missing =
        FUNDAMENTAL_TREND_FIELDS.map(|name| panel.field_missing(&FieldName::new(name)).unwrap());
    let present = |field: usize, row: usize, column: usize| {
        let index = row * COLUMNS + column;
        missing[field][index].is_none() && planes[field][index].is_finite()
    };
    let positive = |field: usize, row: usize, column: usize| {
        present(field, row, column) && planes[field][row * COLUMNS + column] > 0.0
    };
    let mut raw = serde_json::Map::new();
    for (field, name) in FUNDAMENTAL_TREND_FIELDS.iter().enumerate() {
        let present_count = missing[field]
            .iter()
            .filter(|reason| reason.is_none())
            .count();
        let nonfinite = planes[field]
            .iter()
            .zip(missing[field])
            .filter(|(value, reason)| reason.is_none() && !value.is_finite())
            .count();
        let nonpositive = planes[field]
            .iter()
            .zip(missing[field])
            .filter(|(value, reason)| reason.is_none() && value.is_finite() && **value <= 0.0)
            .count();
        raw.insert(
            (*name).into(),
            serde_json::json!({
                "present": present_count, "missing": ROWS * COLUMNS - present_count,
                "nonfinite": nonfinite, "nonpositive": nonpositive,
            }),
        );
    }

    // Both fixed maps use all six fields at each selected quarter. Amount and
    // volume are the two actual denominators; no quotient is computed here.
    let mut current_ma = vec![vec![false; COLUMNS]; ROWS];
    for (row, members) in current_ma.iter_mut().enumerate().skip(23) {
        let quarter = row - (row - 2) % 3;
        for (column, member) in members.iter_mut().enumerate() {
            *member = (0..8).all(|lag| {
                let source_row = quarter - 3 * lag;
                (0..6).all(|field| present(field, source_row, column))
                    && positive(4, source_row, column)
                    && positive(5, source_row, column)
            });
        }
    }
    let mut maps = serde_json::Map::new();
    let mut passed = true;
    for (binding, price) in [("A", 0usize), ("B", 1usize)] {
        let mut pairs = vec![0usize; ROWS];
        for (row, count) in pairs.iter_mut().enumerate().skip(24) {
            *count = (0..COLUMNS)
                .filter(|&column| {
                    current_ma[row - 1][column]
                        && positive(price, row, column)
                        && positive(price, row - 1, column)
                })
                .count();
        }
        let fits = pairs.iter().map(|&count| count >= 29).collect::<Vec<_>>();
        let mut forecasts = vec![0usize; ROWS];
        for (row, count) in forecasts.iter_mut().enumerate().skip(26) {
            if fits[row - 2..=row].iter().all(|&fit| fit) {
                *count = current_ma[row].iter().filter(|&&member| member).count();
            }
        }
        // Report illegal present operands on the actual source dependency
        // union. Unused/non-quarter diagnostics do not become support guards.
        let mut required_nonfinite = 0usize;
        let mut required_nonpositive = 0usize;
        for field in 0..6 {
            for row in 0..ROWS {
                let quarter_used = row >= 2 && (row - 2) % 3 == 0;
                let response_used = field == price && row >= 23;
                if !quarter_used && !response_used {
                    continue;
                }
                let requires_positive = response_used || (quarter_used && field >= 4);
                for column in 0..COLUMNS {
                    let index = row * COLUMNS + column;
                    if missing[field][index].is_none() {
                        let value = planes[field][index];
                        required_nonfinite += usize::from(!value.is_finite());
                        required_nonpositive +=
                            usize::from(requires_positive && value.is_finite() && value <= 0.0);
                    }
                }
            }
        }
        let forecast_cells = forecasts.iter().sum::<usize>();
        let path_pass = forecast_cells > 0 && required_nonfinite == 0 && required_nonpositive == 0;
        passed &= path_pass;
        maps.insert(binding.into(), serde_json::json!({
            "price": FUNDAMENTAL_TREND_FIELDS[price], "paired_members": pairs,
            "potential_fit_dates": fits.iter().filter(|&&fit| fit).count(),
            "potential_square_fit_dates": pairs.iter().filter(|&&count| count == 29).count(),
            "potential_positive_df_fit_dates": pairs.iter().filter(|&&count| count == 30).count(),
            "forecast_members": forecasts, "potential_forecast_cells": forecast_cells,
            "potential_forecast_dates": forecasts.iter().filter(|&&count| count > 0).count(),
            "required_nonfinite": required_nonfinite,
            "required_nonpositive": required_nonpositive, "support_pass": path_pass,
        }));
    }
    (serde_json::json!({"raw_fields": raw, "maps": maps}), passed)
}

fn fundamental_trend_input(
    panel: &Panel,
    registry: &DatasetRegistry,
    symbols: &[String],
) -> serde_json::Value {
    let dates = panel
        .dates()
        .iter()
        .map(|date| date.date().as_naive().format("%Y-%m-%d").to_string())
        .collect::<Vec<_>>();
    let instruments = panel.instruments().iter().map(|instrument| {
        let symbol = symbols.iter()
            .find(|symbol| alfars_data::storage::sources::stable_instrument_id(symbol) == *instrument)
            .unwrap();
        serde_json::json!({"symbol": symbol, "instrument_id_u64": instrument.as_u64().to_string()})
    }).collect::<Vec<_>>();
    let mut values = serde_json::Map::new();
    for field in FUNDAMENTAL_TREND_FIELDS {
        let plane = panel.field_values(&FieldName::new(field)).unwrap();
        let missing = panel.field_missing(&FieldName::new(field)).unwrap();
        values.insert(field.into(), serde_json::json!(plane.iter().zip(missing).map(|(value, reason)|
            serde_json::json!({"value_f64_bits": format!("{:016x}", value.to_bits()), "missing_reason": reason})
        ).collect::<Vec<_>>()));
    }
    let stable = alfars_data::legacy::research::StablePanelVersion::from_runtime(
        panel.version(),
        panel.dates(),
        panel.instruments(),
        registry,
        "1d",
        None,
        None,
    )
    .unwrap();
    let wire = panel.core().to_wire();
    let replay = stable.try_into_panel(&wire, registry).unwrap();
    assert_eq!(replay.core(), panel.core());
    assert_eq!(replay.version(), panel.version());
    assert_eq!(replay.marks(), panel.marks());
    serde_json::json!({
        "schema": "expr-reference-fundamental-trend30-view-v1",
        "data_query": {"start": dates.first().unwrap(), "end": dates.last().unwrap(),
            "frequency": "1d", "price_basis": "Raw", "fields": FUNDAMENTAL_TREND_FIELDS},
        "row_axis": {"values": dates}, "instrument_axis": {"values": instruments},
        "values": values, "stable_panel_version": stable, "panel_wire": wire,
        "quality_marks": panel.marks(),
    })
}

#[test]
#[ignore = "reviewed constructor and Data-helper admission required before one raw-support query"]
fn expr_reference_fundamental_trend30_support_preflight() {
    use std::io::Write;
    let dates = fundamental_trend_calendar();
    let lake = match std::env::var_os("ALFARS_TEST_TUSHARE_ROOT") {
        Some(root) => alfars_data::legacy::research::universe::UniverseLake::from_root(
            std::path::PathBuf::from(root),
        ),
        None => alfars_data::legacy::research::universe::UniverseLake::from_config_root()
            .unwrap_or_else(|_| panic!("fundamental trend30: configured lake unavailable")),
    };
    let symbols = lake
        .members(
            "cap_top(30)",
            &["listed_lt:15y".to_owned()],
            Date::from_civil(2024, 6, 14).unwrap(),
        )
        .unwrap_or_else(|_| panic!("fundamental trend30: fixed metadata roster unavailable"));
    assert_eq!(
        symbols.len(),
        30,
        "fixed roster cardinality; no substitutions"
    );
    assert!(symbols.windows(2).all(|pair| pair[0] < pair[1]));
    let roster = serde_json::json!({"date": "2024-06-14", "base": "cap_top(30)",
        "excludes": ["listed_lt:15y"], "symbols": symbols});
    println!("fundamental_trend30 frozen_roster_before_prices={roster}");
    std::io::stdout().flush().unwrap();

    let mut panels = Vec::new();
    let mut supported_maps = [false; 2];
    for (view, start, stop) in FUNDAMENTAL_TREND_VIEWS {
        let (panel, registry) = fundamental_trend_panel(&symbols, &dates[start..stop]);
        let (support, _) = fundamental_trend_support(&panel);
        println!(
            "fundamental_trend30 view={view} source_rows={start}:{stop} start={} end={} support={support}",
            dates[start],
            dates[stop - 1]
        );
        std::io::stdout().flush().unwrap();
        for (index, binding) in ["A", "B"].iter().enumerate() {
            let map = &support["maps"][binding];
            assert_eq!(map["required_nonfinite"], 0, "{view}/{binding} domain");
            assert_eq!(map["required_nonpositive"], 0, "{view}/{binding} domain");
            supported_maps[index] |= map["support_pass"].as_bool().unwrap();
            if view == "restart51_48" {
                assert_eq!(map["potential_fit_dates"], 0);
                assert_eq!(map["potential_forecast_cells"], 0);
                assert_eq!(
                    map["paired_members"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|count| count.as_u64().unwrap())
                        .max(),
                    Some(28),
                );
            }
        }
        panels.push((view, panel, registry));
    }
    assert!(
        supported_maps.into_iter().all(|supported| supported),
        "fundamental trend30: a mapping lacks support across all fixed queries; no export"
    );
    let views = panels
        .iter()
        .map(|(view, panel, registry)| {
            (
                (*view).to_owned(),
                fundamental_trend_input(panel, registry, &symbols),
            )
        })
        .collect::<serde_json::Map<_, _>>();
    let carrier = serde_json::json!({
        "schema": "expr-reference-fundamental-trend30-input-v1", "frozen_roster": roster,
        "views": views,
    });
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/golden/expr_corpus/fundamental_trend30_ohlcv_carrier.json");
    let mut output = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .unwrap();
    serde_json::to_writer(&mut output, &carrier).unwrap();
    println!(
        "fundamental_trend30: both mappings supported across fixed queries; all three48x30 views exported including unsupported restart; no factor values"
    );
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_accuracy_weighted_revision_compact_matches_native() {
    for view in ["head48", "restart51_48", "tail48"] {
        compare_genuine_subset_packet(
            &format!("accuracy_weighted_revision_{view}_compact.json"),
            "expr-accuracy-weighted-revision-compact-v1",
            "ALL",
            view,
            (1, 4, 32),
        );
    }
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_fundamental_trend_stationarity_compact_matches_native() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let carrier: serde_json::Value = serde_json::from_slice(
        &std::fs::read(
            root.join("tests/golden/expr_corpus/fundamental_trend30_ohlcv_carrier.json"),
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(
        carrier["schema"],
        "expr-reference-fundamental-trend30-input-v1"
    );
    let symbols = carrier["frozen_roster"]["symbols"]
        .as_array()
        .unwrap()
        .iter()
        .map(|symbol| symbol.as_str().unwrap().to_owned())
        .collect::<Vec<_>>();
    let dates = fundamental_trend_calendar();
    for (view, start, stop) in FUNDAMENTAL_TREND_VIEWS {
        let (panel, registry) = fundamental_trend_panel(&symbols, &dates[start..stop]);
        assert_eq!(
            fundamental_trend_input(&panel, &registry, &symbols),
            carrier["views"][view],
            "fresh Data input must match the fixed {view} carrier"
        );
        let path = root.join(format!(
            "tests/golden/expr_corpus/fundamental_trend_stationarity_{view}_compact.json"
        ));
        let packet: serde_json::Value = serde_json::from_slice(
            &std::fs::read(path).expect("generate the checked stationarity packet"),
        )
        .unwrap();
        assert_eq!(
            packet["schema"],
            "expr-fundamental-trend-stationarity-compact-v1"
        );
        assert_eq!(packet["view"], view);
        assert_eq!(packet["row_axis"], carrier["views"][view]["row_axis"]);
        assert_eq!(
            packet["instrument_axis"],
            carrier["views"][view]["instrument_axis"]
        );
        for case in packet["cases"].as_array().unwrap() {
            assert_eq!(case["variant"], "original");
            assert_eq!(
                case["profile"],
                "fir_quarter3_month1_meanbeta3_complete29_mgs1_stationarity1_compensated_v1"
            );
        }
        let programs = packet["programs"].as_array().unwrap();
        assert!(
            programs
                .iter()
                .all(|program| program.get("expected_error").is_none())
        );
        // The helper returns unique evaluations, not a numerical-error count.
        assert_eq!(
            compare_compact_packet_panel(&packet, &panel, (2, 4, 384)),
            programs.len()
        );
    }
}

#[test]
#[ignore = "generated corpus replay; see scripts/expr_corpus/README.md"]
fn expr_reference_peer_price_compact_matches_native() {
    compare_genuine_trend_windows(
        "peer_price",
        "expr-peer-price-compact-v1",
        (1, 4, 32),
        &[
            (
                "head400",
                0,
                400,
                Date::from_civil(2010, 1, 4).unwrap(),
                Date::from_civil(2011, 8, 24).unwrap(),
            ),
            (
                "restart51_400",
                51,
                451,
                Date::from_civil(2010, 3, 23).unwrap(),
                Date::from_civil(2011, 11, 11).unwrap(),
            ),
            (
                "tail400",
                3108,
                3508,
                Date::from_civil(2022, 10, 21).unwrap(),
                Date::from_civil(2024, 6, 14).unwrap(),
            ),
        ],
    );
}
