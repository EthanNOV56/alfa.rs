//! Integration tests for the bundled curated public benchmark factor catalog.

use std::collections::BTreeSet;

use alfars_data::panel::dataspec::{ColumnData, DataTable, InMemoryEnvOptions};
use alfars_lab::AlfarsLab;
use alfars_lab::dataspec::DirectLabOptions;
use alfars_lab::factor_library::DefinitionReadiness;
use arrow::array::StringArray;
use chrono::NaiveDate;

#[test]
fn curated_public_factor_catalog_loads_and_validates() {
    let d1 = NaiveDate::from_ymd_opt(2024, 1, 2).expect("valid date");
    let d2 = NaiveDate::from_ymd_opt(2024, 1, 3).expect("valid date");
    let table = DataTable::try_new(vec![
        (
            "trade_date".into(),
            ColumnData::Str(StringArray::from(vec!["20240102", "20240103"])),
        ),
        (
            "ts_code".into(),
            ColumnData::Str(StringArray::from(vec!["000001.SZ", "000001.SZ"])),
        ),
        ("close".into(), ColumnData::f64_non_null(vec![10.0, 10.2])),
    ])
    .expect("minimal DataTable");

    let opts = DirectLabOptions {
        env_opts: InMemoryEnvOptions {
            cutoff: Some(d2),
            calendar_dates: Some(vec![d1, d2]),
            ..InMemoryEnvOptions::default()
        },
        data_range: Some((d1, d2)),
    };
    let built = AlfarsLab::from_data_table(table, opts).expect("from_data_table succeeds");
    let catalog = built
        .lab
        .factor_catalog(None)
        .expect("curated daily-v1.json must load cleanly");

    assert_eq!(catalog.library_version, "daily-public-curated-v1");
    assert_eq!(catalog.counts.sources, 41);
    assert_eq!(catalog.counts.unique_definitions, 41);

    let ready_ids: BTreeSet<_> = catalog
        .sources
        .iter()
        .filter(|s| s.readiness == DefinitionReadiness::Ready)
        .flat_map(|s| s.definition_ids.iter())
        .collect();
    assert_eq!(ready_ids.len(), 38);

    for source in &catalog.sources {
        for def_id in &source.definition_ids {
            let def = built
                .lab
                .factor_definition(def_id)
                .expect("catalog definition id must resolve");
            assert!(!def.expression.trim().is_empty());
            assert!(def.source_ids.contains(&source.source_id));
            for val in def.validation.iter().flat_map(|m| m.values()) {
                assert!(
                    !val.contains("docs/impl/") && !val.contains("docs/agents/"),
                    "dangling internal path found in factor catalog validation: {val}"
                );
            }
        }
    }
}
