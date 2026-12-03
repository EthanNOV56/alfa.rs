//! Q1 data-descriptor anchor.
//!
//! Loads the research config over the real prebuilt PIT quarterly financial
//! panel through the same assembly path used by `AlfarsLab.from_config`
//! (`data::from_config`), and asserts the Q1 descriptor + canonical 1q
//! `FieldSpec`s. The Q1 factor/panel evaluation path is a separate batch;
//! this anchor binds the descriptor contract only.

use alfars::data::{
    AssetClass, CanonicalFieldCatalog, Capability, DataError, FieldDType, FieldName, Master,
    PitRule, SourceKind, StartupConfig, SyncMode, assemble, frequency_from_catalog_label,
    from_config, load_config,
};
use alfars::temporal::Frequency;
use std::path::{Path, PathBuf};

const Q1_DATASET: &str = "cn_equity_financials_q1";
const Q1_SOURCE: &str = "q1_panel";

/// `FieldName` has no public string accessor in this batch; its serde form is
/// the canonical newtype string, which the test uses for name comparison.
fn field_name(name: &FieldName) -> String {
    serde_json::to_value(name)
        .expect("FieldName serializes")
        .as_str()
        .expect("FieldName serializes as a string")
        .to_owned()
}

/// Every canonical 1q name declared by the research config: the 133-column
/// panel minus the five §3.3 ratio columns, the three held-back
/// §3.6/Q8 names (`prepayments_q`, `profit_dedt_q`, `profit_dedt_ttm`)
/// and the three §2/§3.8/Q7 per-share names (`basic_eps`,
/// `basic_eps_q`, `basic_eps_ttm`), with `ts_code` renamed to `symbol`. The
/// count is asserted against the real panel footer below.
const PANEL_FIELDS: [&str; 122] = [
    "symbol",
    "end_date",
    "announced_on",
    "report_type",
    "revenue",
    "oper_cost",
    "total_cogs",
    "operate_profit",
    "total_profit",
    "n_income",
    "n_income_attr_p",
    "rd_exp",
    "sell_exp",
    "admin_exp",
    "fin_exp",
    "assets_impair_loss",
    "ebit",
    "income_tax",
    "total_assets",
    "total_liab",
    "total_hldr_eqy_exc_min_int",
    "total_hldr_eqy_inc_min_int",
    "total_cur_assets",
    "total_cur_liab",
    "inventories",
    "accounts_receiv",
    "notes_receiv",
    "notes_payable",
    "non_cur_liab_due_1y",
    "fix_assets",
    "intan_assets",
    "goodwill",
    "st_borr",
    "lt_borr",
    "adv_receipts",
    "prepayments",
    "money_cap",
    "acct_payable",
    "taxes_payable",
    "defer_tax_assets",
    "total_share",
    "n_cashflow_act",
    "c_fr_sale_sg",
    "c_pay_acq_const_fiolta",
    "depr_fa_coga_dpba",
    "amort_intang_assets",
    "profit_dedt",
    "holder_num",
    "visible_date",
    "quarter",
    "revenue_q",
    "revenue_ttm",
    "oper_cost_q",
    "oper_cost_ttm",
    "total_cogs_q",
    "total_cogs_ttm",
    "operate_profit_q",
    "operate_profit_ttm",
    "total_profit_q",
    "total_profit_ttm",
    "n_income_q",
    "n_income_ttm",
    "n_income_attr_p_q",
    "n_income_attr_p_ttm",
    "rd_exp_q",
    "rd_exp_ttm",
    "sell_exp_q",
    "sell_exp_ttm",
    "admin_exp_q",
    "admin_exp_ttm",
    "fin_exp_q",
    "fin_exp_ttm",
    "assets_impair_loss_q",
    "assets_impair_loss_ttm",
    "ebit_q",
    "ebit_ttm",
    "income_tax_q",
    "income_tax_ttm",
    "n_cashflow_act_q",
    "n_cashflow_act_ttm",
    "c_fr_sale_sg_q",
    "c_fr_sale_sg_ttm",
    "c_pay_acq_const_fiolta_q",
    "c_pay_acq_const_fiolta_ttm",
    "depr_fa_coga_dpba_q",
    "depr_fa_coga_dpba_ttm",
    "amort_intang_assets_q",
    "amort_intang_assets_ttm",
    "comp_type",
    "equity_parent_q",
    "total_equity_q",
    "total_liabilities_q",
    "total_assets_q",
    "inventory_q",
    "fixed_assets_q",
    "intangible_assets_q",
    "goodwill_q",
    "accounts_payable_q",
    "accounts_receivable_q",
    "notes_payable_q",
    "notes_receivable_q",
    "current_portion_ncl_q",
    "short_term_borrow_q",
    "long_term_borrow_q",
    "monetary_funds_q",
    "advance_receipts",
    "deferred_tax_assets_q",
    "operating_cost_q",
    "operating_cost_ttm",
    "net_profit_q",
    "net_profit_ttm",
    "op_profit_q",
    "op_profit_ttm",
    "cfo_q",
    "cfo_ttm",
    "total_operation_cost_q",
    "total_operation_cost_ttm",
    "rd_expense_ttm",
    "selling_expense_ttm",
    "admin_expense_ttm",
    "finance_expense_ttm",
    "impairment_ttm",
];

fn config_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("workspace parent")
        .join("alfa.rs/notebooks/quarterly_panel/config_q1.toml")
}

/// §3.3 ratio columns: expression definitions, never data fields.
const RATIO_COLUMNS: [&str; 5] = [
    "gross_margin",
    "netprofit_margin",
    "roe",
    "roa",
    "debt_to_assets",
];

/// §3.6/Q8 held-back names: present in the source artifact but
/// deliberately absent from the catalog, contract and config until the
/// reconciliation/confirmation lands.
const HELD_BACK_NAMES: [&str; 3] = ["prepayments_q", "profit_dedt_q", "profit_dedt_ttm"];

/// §2/§3.6/§3.8/Q7 per-share names: per-share/EPS fields stay out of
/// v1, so they are present in the source artifact but absent from the
/// catalog, contract and config.
const PER_SHARE_NAMES: [&str; 3] = ["basic_eps", "basic_eps_q", "basic_eps_ttm"];

/// The declared source root of the single Q1 parquet source: the anchor reads
/// the real panel path from the config instead of keeping a second hardcode.
fn panel_source_root(config: &StartupConfig) -> String {
    config
        .sources
        .iter()
        .find(|source| source.name == Q1_SOURCE)
        .unwrap_or_else(|| panic!("{Q1_SOURCE} source missing from the Q1 config"))
        .params
        .get("root")
        .unwrap_or_else(|| panic!("{Q1_SOURCE} source declares no params.root"))
        .clone()
}

/// The real panel footer column names, in artifact order.
fn panel_footer_columns(path: &Path) -> Vec<String> {
    let file = std::fs::File::open(path)
        .unwrap_or_else(|error| panic!("real Q1 panel unreadable ({}): {error}", path.display()));
    let builder = parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(file)
        .unwrap_or_else(|error| panic!("real Q1 panel footer unreadable: {error}"));
    builder
        .schema()
        .fields()
        .iter()
        .map(|field| field.name().clone())
        .collect()
}

#[test]
fn cr201_q1_panel_config_loads_q1_descriptor_and_canonical_specs() {
    let config_path = config_path();
    assert!(
        config_path.is_file(),
        "Q1 research config missing: {}",
        config_path.display()
    );
    // The panel path is read from the config's declared source root, not from
    // a second independent hardcode.
    let config = load_config(&config_path).unwrap_or_else(|error| {
        panic!(
            "Q1 research config must parse ({}): {error:?}",
            config_path.display()
        )
    });
    let panel_path = panel_source_root(&config);
    assert!(
        Path::new(&panel_path).is_file(),
        "real Q1 panel missing: {panel_path} (anchor must not silently pass)"
    );

    // The real artifact's footer: 133 columns. The five §3.3 ratio columns
    // and the three §3.6/Q8 held-back names are still published in the
    // artifact; the descriptor excludes them by contract, not by source
    // absence.
    let footer = panel_footer_columns(Path::new(&panel_path));
    assert_eq!(
        footer.len(),
        133,
        "the real Q1 panel footer must have 133 columns: {footer:?}"
    );
    for required in ["ts_code", "visible_date", "prepayments", "profit_dedt"] {
        assert!(
            footer.iter().any(|column| column == required),
            "real Q1 panel footer missing {required}"
        );
    }
    for excluded in RATIO_COLUMNS
        .iter()
        .chain(HELD_BACK_NAMES.iter())
        .chain(PER_SHARE_NAMES.iter())
    {
        assert!(
            footer.iter().any(|column| column == excluded),
            "real Q1 panel footer must still carry the excluded name {excluded}"
        );
    }

    let env = from_config(&config_path).unwrap_or_else(|error| {
        panic!(
            "Q1 panel config must assemble through data::from_config ({}): {error:?}",
            config_path.display()
        )
    });

    let handle = env
        .registry
        .resolve(Q1_DATASET)
        .expect("Q1 dataset resolves");
    let descriptor = env.registry.descriptor(&handle);
    assert_eq!(descriptor.frequency, Frequency::Q1);
    assert_eq!(descriptor.market, "CN");
    assert_eq!(descriptor.asset_class, AssetClass::Equity);
    assert_eq!(descriptor.disclosure.pit_rule, PitRule::DisclosureChain);
    for (key, value) in [
        ("statement_scope", "consolidated"),
        ("accounting_standard", "CAS"),
        ("company_type", "1"),
        ("derivation_policy", "ytd_to_q_ttm_v1"),
        ("restatement_policy", "latest_visible_v1"),
        ("visibility_policy", "visible_row_only_v1"),
        ("unit_policy", "source_cny_once_converted"),
    ] {
        assert!(
            descriptor
                .caliber
                .entries
                .iter()
                .any(|(k, v)| k == key && v == value),
            "Q1 caliber missing {key}={value}: {:?}",
            descriptor.caliber.entries
        );
    }

    let source = env
        .sources
        .iter()
        .find(|(name, _)| name == Q1_SOURCE)
        .expect("Q1 parquet source registered");
    assert_eq!(descriptor.source, source.1);
    assert_eq!(env.routes.get("1q").map(String::as_str), Some(Q1_DATASET));
    let market_input = env
        .market_input("CN", Frequency::Q1)
        .expect("Q1 market input binding resolves");
    assert_eq!(market_input.dataset(), Q1_DATASET);
    assert!(
        !env.partition_keys.contains_key(Q1_DATASET),
        "the flat panel file has no date/partition key"
    );

    assert_eq!(frequency_from_catalog_label("1q"), Some(Frequency::Q1));
    let catalog = CanonicalFieldCatalog::seed();

    // The contract maps exactly 122 of the 133 footer columns: 133
    // − 5 §3.3 ratio columns − 3 §3.6/Q8 held-back names − 3 §2/§3.8/Q7
    // per-share names. A changed footer, a changed exclusion set, or a
    // silently dropped/extra mapping breaks this arithmetic anchor.
    let rename = &config
        .sources
        .iter()
        .find(|source| source.name == Q1_SOURCE)
        .expect("Q1 source")
        .rename;
    let mapped = descriptor.contract.fields.len();
    assert_eq!(mapped, PANEL_FIELDS.len());
    assert_eq!(mapped, 122, "exactly 122 mapped fields after the removals");
    assert_eq!(
        mapped + RATIO_COLUMNS.len() + HELD_BACK_NAMES.len() + PER_SHARE_NAMES.len(),
        footer.len(),
        "the mapped + ratio + held-back + per-share sets must explain every footer column"
    );
    assert_eq!(
        rename.len(),
        mapped,
        "one declared rename per mapped canonical field"
    );
    for (physical, canonical) in rename {
        assert!(
            footer.iter().any(|column| column == physical),
            "rename source column {physical} is missing from the real panel footer"
        );
        assert!(
            descriptor
                .contract
                .fields
                .iter()
                .any(|field| field_name(&field.name) == canonical.as_str()),
            "renamed canonical field {canonical} is missing from the contract"
        );
    }
    for column in &footer {
        if RATIO_COLUMNS.contains(&column.as_str())
            || HELD_BACK_NAMES.contains(&column.as_str())
            || PER_SHARE_NAMES.contains(&column.as_str())
        {
            continue;
        }
        let canonical = rename
            .get(column)
            .map(String::as_str)
            .unwrap_or(column.as_str());
        assert!(
            descriptor
                .contract
                .fields
                .iter()
                .any(|field| field_name(&field.name) == canonical),
            "eligible footer column {column} is not mapped into the contract"
        );
    }

    // Every canonical panel field has one explicit 1q spec, and the
    // descriptor contract is exactly that set (one occurrence each).
    let mut seen = std::collections::HashSet::new();
    for field in PANEL_FIELDS {
        let spec = catalog
            .lookup("1q", field)
            .unwrap_or_else(|| panic!("1q:{field} must be seeded in the canonical catalog"));
        assert!(
            descriptor
                .contract
                .fields
                .iter()
                .any(|candidate| candidate == spec),
            "Q1 descriptor must carry the catalog spec for 1q:{field}"
        );
        assert!(seen.insert(spec.name.clone()), "duplicate 1q:{field}");
    }
    assert_eq!(seen.len(), PANEL_FIELDS.len());

    // Units/dtypes are declared, never inferred from the values.
    for (field, dtype, unit) in [
        ("symbol", FieldDType::Text, "code"),
        ("end_date", FieldDType::Count, "yyyymmdd"),
        ("announced_on", FieldDType::Count, "yyyymmdd"),
        ("visible_date", FieldDType::Count, "yyyymmdd"),
        ("report_type", FieldDType::Count, "source_report_type_code"),
        ("quarter", FieldDType::Count, "quarter_number"),
        ("comp_type", FieldDType::Count, "company_type_code"),
        ("total_assets", FieldDType::Amount, "CNY"),
        ("revenue_ttm", FieldDType::Amount, "CNY"),
        ("equity_parent_q", FieldDType::Amount, "CNY"),
        ("total_share", FieldDType::Volume, "shares"),
        ("holder_num", FieldDType::Count, "holders"),
    ] {
        let spec = catalog.lookup("1q", field).unwrap();
        assert_eq!(spec.dtype, dtype, "1q:{field} dtype");
        assert_eq!(spec.unit, unit, "1q:{field} unit");
    }

    // §3.3: the panel's ratio columns are expression definitions,
    // not data fields (absent from catalog, config and contract).
    for ratio in RATIO_COLUMNS {
        assert!(
            catalog.lookup("1q", ratio).is_none(),
            "{ratio} must stay an expression definition, not a 1q data field"
        );
        assert!(
            !rename.values().any(|canonical| canonical == ratio),
            "ratio column {ratio} must not be a config rename target"
        );
        assert!(
            !descriptor
                .contract
                .fields
                .iter()
                .any(|field| field_name(&field.name) == ratio),
            "ratio column {ratio} must not enter the Q1 contract"
        );
    }
    // The raw names behind the two §3.6/Q8 gates stay registered; only the
    // gated derivatives are withheld.
    for raw in ["prepayments", "profit_dedt"] {
        assert!(
            catalog.lookup("1q", raw).is_some(),
            "raw 1q:{raw} must stay registered; only its gated derivatives are held back"
        );
        assert!(
            descriptor
                .contract
                .fields
                .iter()
                .any(|field| field_name(&field.name) == raw),
            "raw 1q:{raw} must stay in the Q1 contract"
        );
    }
    assert!(catalog.lookup("9q", "total_assets").is_none());
}

/// §3.6/Q8 boundary anchor: the held-back names are absent from the
/// catalog, the config rename table and the derived contract, while the real
/// panel footer still publishes them (the gate is a contract decision).
#[test]
fn cr201_q1_held_back_fields_are_absent() {
    let catalog = CanonicalFieldCatalog::seed();
    for held in HELD_BACK_NAMES {
        assert!(
            catalog.lookup("1q", held).is_none(),
            "1q:{held} is held back by §3.6/Q8 and must not be seeded"
        );
    }

    let config_path = config_path();
    let config = load_config(&config_path).expect("Q1 research config parses");
    let rename = &config
        .sources
        .iter()
        .find(|source| source.name == Q1_SOURCE)
        .expect("Q1 source")
        .rename;
    let footer = panel_footer_columns(Path::new(&panel_source_root(&config)));

    let env = from_config(&config_path).expect("Q1 env assembles");
    let handle = env
        .registry
        .resolve(Q1_DATASET)
        .expect("Q1 dataset resolves");
    let descriptor = env.registry.descriptor(&handle);

    for held in HELD_BACK_NAMES {
        assert!(
            !rename.values().any(|canonical| canonical == held),
            "config rename target {held} is held back and must not be mapped"
        );
        assert!(
            !descriptor
                .contract
                .fields
                .iter()
                .any(|field| field_name(&field.name) == held),
            "Q1 contract carries held-back field {held}"
        );
        assert!(
            footer.iter().any(|column| column == held),
            "the real panel still publishes {held}; the exclusion must be a contract decision"
        );
    }
}

/// §2/§3.8/Q7 boundary anchor: no per-share/EPS name is registered for
/// 1q — not in the catalog, the config rename table or the derived contract —
/// while the research artifact keeps publishing the three columns.
#[test]
fn cr201_q1_per_share_fields_are_absent() {
    let catalog = CanonicalFieldCatalog::seed();
    for name in PER_SHARE_NAMES {
        assert!(
            catalog.lookup("1q", name).is_none(),
            "1q:{name} is a per-share field and stays out of v1 (§2/§3.8/Q7)"
        );
    }

    let config_path = config_path();
    let config = load_config(&config_path).expect("Q1 research config parses");
    let rename = &config
        .sources
        .iter()
        .find(|source| source.name == Q1_SOURCE)
        .expect("Q1 source")
        .rename;
    let footer = panel_footer_columns(Path::new(&panel_source_root(&config)));

    let env = from_config(&config_path).expect("Q1 env assembles");
    let handle = env
        .registry
        .resolve(Q1_DATASET)
        .expect("Q1 dataset resolves");
    let descriptor = env.registry.descriptor(&handle);

    for name in PER_SHARE_NAMES {
        assert!(
            !rename.values().any(|canonical| canonical == name),
            "config rename target {name} is a per-share field and must not be mapped"
        );
        assert!(
            !descriptor
                .contract
                .fields
                .iter()
                .any(|field| field_name(&field.name) == name),
            "Q1 contract carries per-share field {name}"
        );
        assert!(
            footer.iter().any(|column| column == name),
            "the real panel still publishes {name}; the exclusion must be a contract decision"
        );
    }
}

#[test]
fn cr201_q1_config_fails_closed_outside_the_flat_panel_contract() {
    let base = std::fs::read_to_string(config_path()).expect("Q1 research config readable");
    let dir = tempfile::tempdir().expect("temp config dir");
    let expect_err = |text: &str, needle: &str| {
        let path = dir.path().join("config_q1.toml");
        std::fs::write(&path, text).expect("temp config write");
        let error = match from_config(&path) {
            Ok(_) => panic!("mutated Q1 config must fail closed"),
            Err(error) => error,
        };
        let rendered = format!("{error:?}");
        assert!(
            rendered.contains(needle),
            "expected error containing {needle:?}, got {rendered}"
        );
    };

    // A 1q dataset on a date-leaf parquet source (no panel_file layout) is
    // not silently reinterpreted.
    let no_layout = base.replace(", layout = \"panel_file\"", "");
    expect_err(&no_layout, "requires a parquet source with params.layout");

    // The flat panel file has no partition key: end_date is a field.
    let partitioned = base.replacen(
        "frequency = \"1q\"",
        "frequency = \"1q\"\npartition_keys = [\"end_date\"]",
        1,
    );
    expect_err(&partitioned, "does not admit partition_keys");

    // The flat panel layout is Q1-only.
    let wrong_frequency = base.replacen("frequency = \"1q\"", "frequency = \"1d\"", 1);
    expect_err(&wrong_frequency, "is not 1q");

    // Unknown layout vocabulary.
    let wrong_layout = base.replace("layout = \"panel_file\"", "layout = \"hive\"");
    expect_err(&wrong_layout, "unsupported parquet layout");
}

/// P0 evidence: the real panel footer is the registration gate. Mutate the
/// footer of a temp copy (same schema, one mapped column dropped) and assert
/// `data::from_config`/`assemble` fails closed instead of registering a
/// contract whose projection the artifact cannot fulfill.
#[test]
fn cr201_q1_panel_footer_missing_mapped_column_fails_closed() {
    let mut config = load_config(config_path()).expect("Q1 research config parses");
    let real_root = panel_source_root(&config);
    let file = std::fs::File::open(&real_root).expect("real Q1 panel readable");
    let builder = parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(file)
        .expect("real Q1 panel footer readable");
    let real_schema = builder.schema().clone();

    const DROPPED: &str = "revenue";
    let fields: Vec<arrow::datatypes::Field> = real_schema
        .fields()
        .iter()
        .filter(|field| field.name() != DROPPED)
        .map(|field| field.as_ref().clone())
        .collect();
    assert_eq!(fields.len() + 1, real_schema.fields().len());
    let mutated = std::sync::Arc::new(arrow::datatypes::Schema::new(fields));

    let dir = tempfile::tempdir().expect("temp panel dir");
    let path = dir
        .path()
        .join("financials_q1_missing_mapped_column.parquet");
    let output = std::fs::File::create(&path).expect("temp panel create");
    let writer = parquet::arrow::ArrowWriter::try_new(output, mutated, None)
        .expect("temp panel writer (footer-only fixture)");
    // Zero rows: registration reads only the footer schema.
    writer.close().expect("temp panel close");

    config
        .sources
        .iter_mut()
        .find(|source| source.name == Q1_SOURCE)
        .expect("Q1 source")
        .params
        .insert("root".to_string(), path.to_string_lossy().into_owned());

    let error = match assemble(&config) {
        Ok(_) => panic!("a mapped column missing from the panel footer must fail assembly"),
        Err(error) => error,
    };
    let rendered = format!("{error:?}");
    assert!(
        rendered.contains("no such column") && rendered.contains(DROPPED),
        "expected the panel-file projection error naming {DROPPED}, got {rendered}"
    );
    // The fixture only mutates the temp copy: the real panel still has it.
    assert!(
        panel_footer_columns(Path::new(&real_root))
            .iter()
            .any(|column| column == DROPPED)
    );
}

/// P0 evidence: a registered panel_file source cannot be pulled as an
/// unpinned raw scan; `pull_batch` fails closed with `UnsupportedLayout`
/// until the PIT/panel projection (`visible_date <= cutoff`) lands.
#[test]
fn cr201_q1_panel_pull_fails_closed_until_pit_projection() {
    let mut env = from_config(config_path()).expect("Q1 env assembles");
    let handle = env
        .registry
        .resolve(Q1_DATASET)
        .expect("Q1 dataset resolves");
    let source = env
        .sources
        .iter()
        .find(|(name, _)| name == Q1_SOURCE)
        .expect("Q1 source registered")
        .1;
    let master = Master::new(&env.archive, &env.registry);
    let pool = env.pool(&master);
    let error = env
        .feed
        .sync(&pool, &source, &handle, SyncMode::FullBaseline, None)
        .expect_err("panel_file pull must fail closed until the PIT projection lands");
    match error {
        DataError::UnsupportedLayout { source, layout } => {
            assert_eq!(source, env.sources[0].1);
            assert!(
                layout.contains("panel_file pull requires the Q1 PIT/panel projection"),
                "unexpected panel_file pull gate message: {layout}"
            );
        }
        other => panic!("expected UnsupportedLayout from the panel_file pull gate, got {other:?}"),
    }
}

/// Low-risk guard: `layout = "panel_file"` is a parquet-only layout. The TOML
/// vocabulary already rejects it for ClickHouse, but a programmatically
/// assembled `StartupConfig` can pair the two; `assemble` must still fail
/// closed (a Q1 ClickHouse source must never be reread as the flat panel).
#[test]
fn cr201_q1_panel_layout_requires_a_parquet_source() {
    let mut config = load_config(config_path()).expect("Q1 research config parses");
    let source = config
        .sources
        .iter_mut()
        .find(|source| source.name == Q1_SOURCE)
        .expect("Q1 source");
    source.kind = SourceKind::ClickHouse;
    source.transport = Capability::BatchPull;
    source
        .params
        .insert("table".to_string(), "quarterly_panel".to_string());
    assert_eq!(
        source.params.get("layout").map(String::as_str),
        Some("panel_file")
    );

    let error = match assemble(&config) {
        Ok(_) => panic!("Q1 panel_file layout must require a parquet source"),
        Err(error) => error,
    };
    let rendered = format!("{error:?}");
    assert!(
        rendered.contains("requires a parquet source") && rendered.contains("ClickHouse"),
        "expected the Q1 parquet-source guard, got {rendered}"
    );
}
