//! Declarative TOML startup configuration parser and `AssembledDataEnv` builder (L1).
//!
//! Thin facade over [`raw`], [`parse`], [`env`], and [`assemble`].

mod assemble;
mod env;
mod parse;
mod raw;

pub use assemble::{assemble, from_config};
pub(crate) use env::InMemoryDataEnvInit;
pub use env::{
    AssembledDataEnv, assemble_schema_map, configured_tushare_dataset_root, default_contract,
    derive_dataset_contract,
};
pub use parse::{load_config, parse_config};
pub use raw::{
    CompositeDecl, DatasetDecl, DatasetFamily, InstrumentSymbol, MarketInputBinding,
    RuleCatalogBinding, RuleDocumentBinding, SourceDecl, SourceKind, StartupConfig,
    credential_like_key,
};

#[cfg(test)]
use crate::schema::master::Master;
#[cfg(test)]
use crate::schema::types::*;
#[cfg(test)]
use crate::storage::sources::tushare::source::TushareProduct;
#[cfg(test)]
use alfars_core::time::Frequency;
#[cfg(test)]
use std::collections::BTreeMap;
#[cfg(test)]
use std::sync::Arc;

// ---------------------------------------------------------------------------
// tests (cr-057alpha batch-3 Rust anchors; the pytest-side
// `lib_config_startup_fail_closed` anchor is batch 6)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    fn sy() -> crate::schema::types::InstrumentId {
        crate::storage::sources::stable_instrument_id("600731.SH")
    }

    use super::*;

    #[test]
    fn config_physical_tick_owns_complete_canonical_contract() {
        let dir = tempfile::tempdir().unwrap();
        let sym_dir = dir.path().join("20251231/600731.SH");
        std::fs::create_dir_all(&sym_dir).unwrap();
        std::fs::write(sym_dir.join("trades.parquet"), b"x").unwrap();
        let root_escaped = dir.path().to_string_lossy().replace('\\', "/");
        let tick = format!(
            r#"
version = 1

[env]
scope = "research"

[data.routes]
tick = "stock_tick"

[[data.sources]]
name = "tick_parquet"
kind = "parquet"
transport = "FileScan"
params = {{ root = "{root_escaped}" }}

[[data.datasets]]
name = "stock_tick"
source = "tick_parquet"
frequency = "tick"
"#
        );

        let parsed = parse_config(&tick).expect("physical tick config parses");
        assert_eq!(parsed.datasets[0].family, DatasetFamily::Tick);
        assert_eq!(parsed.datasets[0].frequency, Frequency::D1);
        assert!(parsed.datasets[0].partition_keys.is_empty());

        let env = assemble(&parsed).expect("physical tick descriptor registers");
        let handle = env.registry.resolve("stock_tick").expect("tick handle");
        let descriptor = env.registry.find(&handle).expect("physical descriptor");
        assert_eq!(descriptor.frequency, Frequency::D1);
        assert_eq!(descriptor.contract, crate::testkit::tick_contract());
        assert_eq!(descriptor.contract.fields.len(), 13 + 4 * 10);
        for field in &descriptor.contract.fields {
            assert_eq!(
                Some(field),
                env.registry.catalog().lookup("tick", field.name.as_str()),
                "tick descriptor field must be the canonical catalog value"
            );
        }
        assert_eq!(
            env.routes.get("tick").map(String::as_str),
            Some("stock_tick")
        );
        assert!(!env.partition_keys.contains_key("stock_tick"));

        let bar_route_to_tick = tick.replace("tick = \"stock_tick\"", "\"1d\" = \"stock_tick\"");
        assert!(matches!(
            assemble(&parse_config(&bar_route_to_tick).expect("tick dataset still parses")),
            Err(DataError::Internal { .. })
        ));
        let tick_route_to_bar = tick.replace("frequency = \"tick\"", "frequency = \"1d\"");
        assert!(matches!(
            assemble(&parse_config(&tick_route_to_bar).expect("bar dataset still parses")),
            Err(DataError::Internal { .. })
        ));

        let partitioned = tick.replace(
            "frequency = \"tick\"",
            "frequency = \"tick\"\npartition_keys = [\"trade_date\"]",
        );
        assert!(matches!(
            parse_config(&partitioned),
            Err(DataError::Internal { .. })
        ));

        let composite_tick = tick.replace(
            "frequency = \"tick\"",
            "frequency = \"1d\"\n\n[[data.composites]]\nname = \"tick_comp\"\nfrequency = \"tick\"\nrule_version = \"v1\"\nfields = { close = \"stock_tick\" }",
        );
        assert!(matches!(
            parse_config(&composite_tick),
            Err(DataError::UnsupportedFrequency { .. })
        ));

        let market_input_tick = tick.replace(
            "frequency = \"tick\"",
            "frequency = \"1d\"\n\n[[data.market_inputs]]\nmarket = \"CN\"\nfrequency = \"tick\"\ndataset = \"stock_tick\"",
        );
        assert!(matches!(
            parse_config(&market_input_tick),
            Err(DataError::UnsupportedFrequency { .. })
        ));
    }

    #[test]
    fn config_dataset_source_root_exact_multi_instance() {
        let dataset_sources = BTreeMap::from([
            ("stock_primary".into(), "tushare_primary".into()),
            ("stock_correction".into(), "tushare_correction".into()),
        ]);
        let roots = BTreeMap::from([
            ("tushare_primary".into(), "/lake/primary".into()),
            ("tushare_correction".into(), "/lake/correction".into()),
        ]);
        assert_eq!(
            configured_tushare_dataset_root(&dataset_sources, &roots, "stock_primary"),
            Some("/lake/primary")
        );
        assert_eq!(
            configured_tushare_dataset_root(&dataset_sources, &roots, "stock_correction"),
            Some("/lake/correction")
        );
        assert_eq!(
            configured_tushare_dataset_root(&dataset_sources, &roots, "unknown"),
            None
        );
    }

    #[test]
    fn config_tushare_source_declares_vendor_mapping_and_shared_derivation() {
        const CONFIG: &str = r#"
version = 1

[env]
scope = "research"

[[instrument.symbols]]
symbol = "000001.SZ"
asset_class = "equity"

[[data.sources]]
name = "tushare_daily"
kind = "tushare"
transport = "FileScan"
params = { root = "/data/alfars/stock" }
rename = { ts_code = "symbol", trade_date = "trade_date", close = "close", vol = "volume", amount = "amount", adj_factor = "adj_factor" }
derive = ["vwap"]

[[data.datasets]]
name = "stock_1d"
source = "tushare_daily"
frequency = "1d"
"#;
        let parsed = parse_config(CONFIG).unwrap();
        assert_eq!(parsed.sources[0].kind, SourceKind::Tushare);
        assert_eq!(parsed.sources[0].transport, Capability::FileScan);
        assert_eq!(parsed.sources[0].rename["ts_code"], "symbol");
        assert_eq!(parsed.sources[0].rename["vol"], "volume");
        assert_eq!(parsed.sources[0].derive, ["vwap"]);

        let invalid = CONFIG.replace("close = \"close\"", "vendor_close = \"close\"");
        let error = parse_config(&invalid).unwrap_err();
        assert!(
            format!("{error}").contains("unsupported Tushare mapping"),
            "unexpected error: {error:?}"
        );

        let invalid = CONFIG.replace("derive = [\"vwap\"]", "derive = [\"returns\"]");
        let error = parse_config(&invalid).unwrap_err();
        assert!(
            format!("{error}").contains("unsupported canonical derivation"),
            "unexpected error: {error:?}"
        );

        let invalid = CONFIG.replace(", amount = \"amount\"", "");
        let error = parse_config(&invalid).unwrap_err();
        assert!(
            format!("{error}").contains("requires vol -> volume and amount -> amount"),
            "unexpected error: {error:?}"
        );

        let invalid = CONFIG.replace("kind = \"tushare\"", "kind = \"parquet\"");
        let error = parse_config(&invalid).unwrap_err();
        assert!(
            format!("{error}").contains("canonical derivations are not supported"),
            "unexpected error: {error:?}"
        );
    }
    use alfars_core::time::{Date, DateRange, ProdCtx, VisibilityCtx};

    /// The spec §C v1.5 finalized sample, verbatim. Two mechanical
    /// substitutions at test time:
    /// - the parquet root path — `/data/alfars/stock_1d` is the
    ///   post-migration hive location; the anchor points it at a small
    ///   HIVE-layout fixture of REAL day files (`trade_date=YYYYMMDD/`
    ///   copies from the extracted 2011 lake — batch 4: the sample declares
    ///   `partition_keys = ["trade_date"]`, so its root must be the hive
    ///   family; the batch-3 stopgap pointed it at the positional lake).
    ///   The Q13 fully-verbatim boot probe lands with the batch-6 pytest,
    ///   once the migrated lake exists at the pinned path;
    /// - the `fields` inline table is folded onto one line — the sample
    ///   wraps it across lines, which TOML 1.0 inline-table syntax (toml
    ///   crate 0.8) rejects; the fold changes whitespace only.
    const SPEC_SAMPLE: &str = r##"
version = 1

[env]
scope = "research"            # research | production

[instrument]
master_source = "ch_main"     # optional: master data source reference

[[instrument.symbols]]
symbol = "600731.SH"
asset_class = "equity"        # data-surface AssetClass lowercase serde form

[data.routes]                 # frequency -> dataset name (physical or composite); key = Frequency prefix + "tick"
"1d"  = "stock_1d"            # this sample = minimal 1d closed loop (review-3 F-10: every routes
                              # reference must be declared; dangling = startup Err); 5m/tick and
                              # other frequencies extend once the matching [[data.datasets]] are declared

[[data.sources]]              # physical source; params carry only non-sensitive connection info (credentials via .env only, I-14)
name = "ch_main"
kind = "clickhouse"           # clickhouse | parquet | csv (closed vocabulary)
transport = "BatchPull"       # frozen Capability vocabulary (data-surface:127): Stream | BatchPull | FileScan | ManualEntry
params = { host = "192.0.2.10", port = "8123", database = "market", table = "stock_1d" }
rename = { code = "symbol", date = "trade_date", vol = "volume" }   # physical column -> canonical rename delta

[[data.sources]]
name = "pq_1d"
kind = "parquet"
transport = "FileScan"
params = { root = "/data/alfars/stock_1d" }
rename = { code = "symbol", date = "trade_date", vol = "volume", pre_close = "prev_close" }

[[data.datasets]]             # normalized table (cr-064): mixed dates x instruments rows, no symbol key; dataset:source = 1:1 (discipline unchanged)
name = "stock_1d_ch"
source = "ch_main"
frequency = "1d"              # frequency = the sole carrier of the frequency capability

[[data.datasets]]
name = "stock_1d_pq"
source = "pq_1d"
frequency = "1d"
partition_keys = ["trade_date"]   # hive partition keys for file sources (optional; partition column type = string, see §D)

[[data.market_inputs]]        # cr-064 triple declaration: one quotes table per market; per-instrument binding retired
market = "CN"
frequency = "1d"
dataset = "stock_1d"

[[data.composites]]           # field-level authority composite only (cr-064): field -> authoritative member; instrument-dimension duty removed
name = "stock_1d"
frequency = "1d"
rule_version = "v1"
fields = { close = "stock_1d_pq", open = "stock_1d_pq", high = "stock_1d_pq", low = "stock_1d_pq",
           prev_close = "stock_1d_pq", vwap = "stock_1d_pq",
           volume = "stock_1d_ch", amount = "stock_1d_ch", adj_factor = "stock_1d_ch",
           pe = "stock_1d_ch", pb = "stock_1d_ch" }
"##;

    fn synthetic_hive_lake() -> tempfile::TempDir {
        use arrow::array::{Float64Array, StringArray};
        use arrow::datatypes::{DataType, Field, Schema};
        use arrow::record_batch::RecordBatch;

        let dir = tempfile::tempdir().unwrap();
        let schema = Arc::new(Schema::new(vec![
            Field::new("code", DataType::Utf8, false),
            Field::new("date", DataType::Utf8, false),
            Field::new("open", DataType::Float64, false),
            Field::new("high", DataType::Float64, false),
            Field::new("low", DataType::Float64, false),
            Field::new("close", DataType::Float64, false),
            Field::new("pre_close", DataType::Float64, false),
            Field::new("vwap", DataType::Float64, false),
            Field::new("vol", DataType::Float64, false),
        ]));
        for day in ["20110104", "20110105", "20110106"] {
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(StringArray::from(vec!["600731.SH"])),
                    Arc::new(StringArray::from(vec![day])),
                    Arc::new(Float64Array::from(vec![10.0])),
                    Arc::new(Float64Array::from(vec![10.5])),
                    Arc::new(Float64Array::from(vec![9.8])),
                    Arc::new(Float64Array::from(vec![10.2])),
                    Arc::new(Float64Array::from(vec![10.0])),
                    Arc::new(Float64Array::from(vec![10.1])),
                    Arc::new(Float64Array::from(vec![1000.0])),
                ],
            )
            .unwrap();
            let file_path = dir.path().join(format!("trade_date={day}/{day}.parquet"));
            crate::storage::sources::tushare::hive::write_parquet(&file_path, &batch).unwrap();
        }
        dir
    }

    /// Happy-path anchor (F-10/F-11 Q13 probe): the spec §C sample boots
    /// end-to-end — sources registered (CH constructed without any network
    /// contact), datasets + composite registered through the same verbs,
    /// the routes table stored, and the composite marked on the Pool (a
    /// never-stitched composite query is `Unmaterialized`, batch-1 #7).
    #[test]
    fn config_startup_spec_sample_boots() {
        let lake = synthetic_hive_lake();
        let text = SPEC_SAMPLE
            .replace(
                "/data/alfars/stock_1d",
                &lake.path().to_string_lossy().replace('\\', "/"),
            )
            .replace(",\n           ", ", ");
        let cfg_dir = tempfile::tempdir().unwrap();
        let path = cfg_dir.path().join("config.toml");
        std::fs::write(&path, &text).unwrap();
        let env = from_config(&path).unwrap();

        assert_eq!(env.scope, "research");
        assert_eq!(env.routes.get("1d").map(String::as_str), Some("stock_1d"));
        assert_eq!(env.sources.len(), 2);
        assert_eq!(env.datasets.len(), 2);
        assert_eq!(env.composites.len(), 1);
        assert_eq!(
            env.partition_keys.get("stock_1d_pq").map(Vec::as_slice),
            Some(&["trade_date".to_string()][..])
        );
        assert_eq!(env.instruments.len(), 1);
        assert_eq!(env.master_source.as_deref(), Some("ch_main"));
        // cr-057beta §A-bis: the declared symbol bindings wire into the
        // descriptors (each validated ∈ [[instrument.symbols]] at boot).

        // The composite handle is marked on the Pool at assembly: an
        // unstitched composite query is Unmaterialized (not an empty slice).
        let composite = env.composites[0].1;
        let master = Master::new(&env.archive, &env.registry);
        let pool = env.pool(&master);
        let window = DateRange::new(
            Date::from_civil(2024, 1, 1).unwrap(),
            Date::from_civil(2024, 12, 31).unwrap(),
        )
        .unwrap();
        let err = pool
            .slice(
                &VisibilityCtx::Prod(ProdCtx),
                &composite,
                sy(),
                window,
                &[FieldName::new("close")],
            )
            .unwrap_err();
        assert!(
            matches!(err, DataError::Unmaterialized { .. }),
            "expected Unmaterialized, got {err:?}"
        );
    }

    /// A valid CH-only baseline (no filesystem involvement): two sources,
    /// two datasets, one composite. Mutations of this text drive the
    /// fail-closed branch matrix below.
    const BASE: &str = r##"
version = 1

[env]
scope = "research"

[[data.sources]]
name = "ch_a"
kind = "clickhouse"
transport = "BatchPull"
params = { table = "stock_1d" }

[[data.sources]]
name = "ch_b"
kind = "clickhouse"
transport = "BatchPull"
params = { table = "stock_1d" }

[[data.datasets]]
name = "ds_a"
source = "ch_a"
frequency = "1d"

[[data.datasets]]
name = "ds_b"
source = "ch_b"
frequency = "1d"

[[data.composites]]
name = "comp"
frequency = "1d"
rule_version = "v1"
fields = { close = "ds_a", volume = "ds_b" }
"##;

    fn try_boot(text: &str) -> Result<AssembledDataEnv, DataError> {
        assemble(&parse_config(text)?)
    }

    fn expect_err(text: &str) -> DataError {
        match try_boot(text) {
            Ok(_) => panic!("config must be rejected at startup"),
            Err(e) => e,
        }
    }

    /// cr-057alpha §C parse discipline: every fail-closed branch is an
    /// explicit startup Err — bad TOML / unknown domain / unknown key /
    /// unknown version / dangling references / credential keys / catalog
    /// misses / registration-validation passthrough / missing required
    /// params. No half-configured state is ever reached.
    #[test]
    fn config_ignores_other_subsystem_domains() {
        // cr-062: the `alfars init` template ships [tushare]/[paths]/[mine]
        // in the same file (each subsystem reads only its own domains,
        // config.example.toml header). The data layer must boot on the
        // template as-is; unknown domains still fail (see
        // config_startup_fail_closed's `[lab]` arm).
        let template = format!(
            "{BASE}\n[tushare]\nendpoint = \"http://api.tushare.pro\"\ntoken = \"x\"\n\n\
             [paths]\nsave_dir = \"/tmp/lake\"\n\n\
             [mine]\nbase_url = \"https://api.deepseek.com\"\nmodel = \"deepseek-chat\"\n"
        );
        let env = try_boot(&template).expect("stock init template must boot from_config");
        assert_eq!(env.scope, "research");
        assert_eq!(env.sources.len(), 2);

        // A genuinely unknown domain beside them still fails closed.
        expect_err(&format!("{template}\n[bogus]\nx = 1\n"));
    }

    #[test]
    fn config_startup_fail_closed() {
        // Baseline sanity: the CH-only fixture assembles cleanly.
        try_boot(BASE).unwrap();

        // Bad TOML.
        expect_err("version = [not toml");

        // Unknown top-level domain.
        expect_err(&format!("{BASE}\n[lab]\nx = 1\n"));

        // Unknown key inside a known domain ([env]).
        expect_err(&BASE.replace("scope = \"research\"", "scope = \"research\"\nbogus = 1"));

        // Unknown version; missing version.
        expect_err(&BASE.replace("version = 1", "version = 2"));
        expect_err(&BASE.replace("version = 1\n", ""));

        // Bad scope vocabulary.
        expect_err(&BASE.replace("scope = \"research\"", "scope = \"staging\""));

        // Dangling route → undeclared dataset (review-3 F-10).
        let dangling_route = BASE.replacen(
            "[[data.sources]]",
            "[data.routes]\n\"1d\" = \"nope\"\n\n[[data.sources]]",
            1,
        );
        assert!(matches!(
            expect_err(&dangling_route),
            DataError::UnknownReference {
                kind: ReferenceKind::Dataset,
                ..
            }
        ));

        // Unknown routes key (frequency vocabulary closed).
        let bad_route_key = BASE.replacen(
            "[[data.sources]]",
            "[data.routes]\n\"3d\" = \"ds_a\"\n\n[[data.sources]]",
            1,
        );
        assert!(matches!(
            expect_err(&bad_route_key),
            DataError::UnsupportedFrequency { .. }
        ));

        // Dangling dataset.source.
        assert!(matches!(
            expect_err(&BASE.replace("source = \"ch_a\"", "source = \"ch_nope\"")),
            DataError::UnknownReference {
                kind: ReferenceKind::Instrument,
                ..
            }
        ));

        // Dangling composite member.
        assert!(matches!(
            expect_err(&BASE.replace("close = \"ds_a\"", "close = \"ds_nope\"")),
            DataError::UnknownReference {
                kind: ReferenceKind::Dataset,
                ..
            }
        ));

        // Dangling instrument.master_source.
        let with_master = BASE.replacen(
            "[[data.sources]]",
            "[instrument]\nmaster_source = \"nope\"\n\n[[data.sources]]",
            1,
        );
        assert!(matches!(
            expect_err(&with_master),
            DataError::UnknownReference {
                kind: ReferenceKind::Instrument,
                ..
            }
        ));

        // cr-057beta §A-bis: a dataset symbol binding outside
        // [[instrument.symbols]] (here: no symbols declared at all) is a
        // startup Err — never a silent zero-row filter at sync time.
        let bad_symbol = BASE.replacen(
            "name = \"ds_a\"",
            "name = \"ds_a\"\nsymbol = \"600731.SH\"",
            1,
        );
        assert!(matches!(
            expect_err(&bad_symbol),
            DataError::Internal { .. }
        ));

        // Credential-vocabulary key in params (I-14; .env only).
        expect_err(&BASE.replace(
            "params = { table = \"stock_1d\" }",
            "params = { table = \"stock_1d\", password = \"x\" }",
        ));
        // …and in rename (free-form keys are scanned everywhere).
        expect_err(&BASE.replace(
            "params = { table = \"stock_1d\" }",
            "params = { table = \"stock_1d\" }\nrename = { api_secret = \"close\" }",
        ));

        // Unknown params key for the kind (typo, fail-closed).
        expect_err(&BASE.replace(
            "params = { table = \"stock_1d\" }",
            "params = { table = \"stock_1d\", bogus_param = \"x\" }",
        ));

        // ClickHouse source without params.table.
        expect_err(&BASE.replace(
            "params = { table = \"stock_1d\" }",
            "params = { host = \"192.0.2.10\" }",
        ));

        // Unknown kind / unknown transport / kind⇔transport mismatch.
        expect_err(&BASE.replace("kind = \"clickhouse\"", "kind = \"influx\""));
        expect_err(&BASE.replace("transport = \"BatchPull\"", "transport = \"Pigeon\""));
        expect_err(&BASE.replacen("transport = \"BatchPull\"", "transport = \"FileScan\"", 1));

        // rename canonical target the catalog cannot derive (underivable = Err).
        assert!(matches!(
            expect_err(&BASE.replace(
                "params = { table = \"stock_1d\" }",
                "params = { table = \"stock_1d\" }\nrename = { weird_col = \"not_a_field\" }",
            )),
            DataError::UnknownReference {
                kind: ReferenceKind::Field,
                ..
            }
        ));

        // Composite registration validation passes through: a dimension
        // column in the field map (N-19) is the registry's explicit Err.
        assert!(matches!(
            expect_err(&BASE.replace(
                "fields = { close = \"ds_a\", volume = \"ds_b\" }",
                "fields = { symbol = \"ds_a\" }",
            )),
            DataError::Internal { .. }
        ));
        // …and an empty field map is rejected by the registry.
        assert!(matches!(
            expect_err(&BASE.replace(
                "fields = { close = \"ds_a\", volume = \"ds_b\" }",
                "fields = {}",
            )),
            DataError::Internal { .. }
        ));

        // Bad asset_class vocabulary (serde form is lowercase-closed).
        let bad_class = BASE.replacen(
            "[[data.sources]]",
            "[[instrument.symbols]]\nsymbol = \"X\"\nasset_class = \"crypto\"\n\n[[data.sources]]",
            1,
        );
        expect_err(&bad_class);

        // Bad dataset frequency.
        assert!(matches!(
            expect_err(&BASE.replace("frequency = \"1d\"", "frequency = \"3d\"")),
            DataError::UnsupportedFrequency { .. }
        ));
    }

    /// Hive registration validation (cr-057alpha §D batch 4): the config
    /// `partition_keys` consumption point — anything but `["trade_date"]`
    /// (single level) or `["year", "trade_date"]` (two level), string type
    /// by construction, is an explicit startup Err. Conflicting key sets on
    /// datasets sharing one source are rejected too.
    #[test]
    fn config_hive_partition_keys_fail_closed() {
        const PQ: &str = r##"
version = 1

[env]
scope = "research"

[[data.sources]]
name = "pq"
kind = "parquet"
transport = "FileScan"
params = { root = "/nonexistent-hive-root" }

[[data.datasets]]
name = "ds"
source = "pq"
frequency = "1d"
"##;
        // Non-trade_date key: explicit registration Err (key validation
        // precedes any filesystem access).
        assert!(matches!(
            expect_err(&format!("{PQ}partition_keys = [\"symbol\"]\n")),
            DataError::UnsupportedLayout { .. }
        ));
        // Wrong order of the two-level form.
        assert!(matches!(
            expect_err(&format!(
                "{PQ}partition_keys = [\"trade_date\", \"year\"]\n"
            )),
            DataError::UnsupportedLayout { .. }
        ));
        // Valid key sets pass key validation and proceed to hive layout
        // validation (missing root → Transport, not a key error).
        assert!(matches!(
            expect_err(&format!("{PQ}partition_keys = [\"trade_date\"]\n")),
            DataError::Transport { .. }
        ));
        assert!(matches!(
            expect_err(&format!(
                "{PQ}partition_keys = [\"year\", \"trade_date\"]\n"
            )),
            DataError::Transport { .. }
        ));
        // Conflicting key sets across datasets of one source.
        let conflict = format!(
            "{PQ}partition_keys = [\"trade_date\"]\n\n[[data.datasets]]\nname = \"ds2\"\nsource = \"pq\"\nfrequency = \"1d\"\npartition_keys = [\"year\", \"trade_date\"]\n"
        );
        assert!(matches!(expect_err(&conflict), DataError::Internal { .. }));
    }

    #[test]
    fn config_tushare_fund_product_validation() {
        use arrow::array::StringArray;
        use arrow::datatypes::{DataType, Field, Schema};
        use arrow::record_batch::RecordBatch;

        let dir = tempfile::tempdir().unwrap();
        let hive = dir.path().join("hive");
        std::fs::create_dir_all(hive.join("fund_daily")).unwrap();
        std::fs::create_dir_all(hive.join("fund_adj")).unwrap();
        let fund_basic = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new(
                "ts_code",
                DataType::Utf8,
                false,
            )])),
            vec![Arc::new(StringArray::from(vec!["510300.SH"]))],
        )
        .unwrap();
        crate::storage::sources::tushare::hive::write_parquet(
            &hive.join("fund_basic/fund_basic.parquet"),
            &fund_basic,
        )
        .unwrap();
        let trade_cal = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("cal_date", DataType::Utf8, false),
                Field::new("is_open", DataType::Utf8, false),
            ])),
            vec![
                Arc::new(StringArray::from(vec!["20240614"])),
                Arc::new(StringArray::from(vec!["1"])),
            ],
        )
        .unwrap();
        crate::storage::sources::tushare::hive::write_parquet(
            &hive.join("trade_cal/trade_cal.parquet"),
            &trade_cal,
        )
        .unwrap();
        std::fs::write(
            dir.path().join("_fetch_state.json"),
            r#"{"version":2,"tables":{"fund_basic":{"last_observed_at":"20260815T010000000000000Z"},"trade_cal":{"last_observed_at":"20260815T010000000000000Z"},"fund_daily":{"last_observed_at":"20260815T010000000000000Z"},"fund_adj":{"last_observed_at":"20260815T010000000000000Z"}}}"#,
        )
        .unwrap();
        let root_escaped = dir.path().to_string_lossy().replace('\\', "/");
        let base = format!(
            r#"version = 1

[env]
scope = "research"

[instrument]
[[instrument.symbols]]
symbol = "510300.SH"
asset_class = "fund"

[data]
[data.routes]
"1d" = "etf_daily"

[[data.sources]]
name = "tushare_etf"
kind = "tushare"
transport = "FileScan"
params = {{ root = "{root_escaped}", product = "fund" }}
derive = ["vwap"]

[data.sources.rename]
ts_code = "symbol"
trade_date = "trade_date"
open = "open"
high = "high"
low = "low"
close = "close"
pre_close = "prev_close"
vol = "volume"
amount = "amount"
adj_factor = "adj_factor"

[[data.datasets]]
name = "etf_daily"
source = "tushare_etf"
frequency = "1d"
"#
        );
        let assembled = try_boot(&base).unwrap();
        assert_eq!(
            assembled.tushare_dataset_product("etf_daily"),
            Some(TushareProduct::Fund)
        );
        // Invalid product value fails closed
        let bad = base.replace("product = \"fund\"", "product = \"crypto\"");
        assert!(try_boot(&bad).is_err());
    }

    #[test]
    fn config_akshare_source_parse_and_fail_closed() {
        const CONFIG: &str = r#"
version = 1

[env]
scope = "research"

[akshare]
preset = "small"

[[instrument.symbols]]
symbol = "600519.SH"
asset_class = "equity"

[[data.sources]]
name = "akshare_daily"
kind = "akshare"
transport = "FileScan"
params = { root = ".data/akshare", product = "stock" }
rename = { ts_code = "symbol", trade_date = "trade_date", open = "open", high = "high", low = "low", close = "close", prev_close = "prev_close", volume = "volume", amount = "amount", adj_factor = "adj_factor", turnover_rate = "turnover_rate", pe_ttm = "pe_ttm" }
derive = ["vwap"]

[[data.datasets]]
name = "stock_1d"
source = "akshare_daily"
frequency = "1d"
"#;
        let parsed = parse_config(CONFIG).unwrap();
        assert_eq!(parsed.sources[0].kind, SourceKind::AkShare);
        assert_eq!(parsed.sources[0].transport, Capability::FileScan);
        assert_eq!(parsed.sources[0].derive, ["vwap"]);

        // Unsupported product rejects
        let bad_product = CONFIG.replace("product = \"stock\"", "product = \"futures\"");
        assert!(
            format!("{}", parse_config(&bad_product).unwrap_err())
                .contains("unsupported akshare product")
        );

        // Wrong transport rejects
        let bad_transport = CONFIG.replace("transport = \"FileScan\"", "transport = \"BatchPull\"");
        assert!(parse_config(&bad_transport).is_err());

        // Unknown param key rejects
        let bad_param = CONFIG.replace(
            "product = \"stock\"",
            "product = \"stock\", extra = \"bad\"",
        );
        assert!(parse_config(&bad_param).is_err());

        // Unsupported rename rejects
        let bad_rename = CONFIG.replace("volume = \"volume\"", "vol = \"volume\"");
        assert!(
            format!("{}", parse_config(&bad_rename).unwrap_err())
                .contains("unsupported AkShare mapping")
        );

        // Valuation field on non-stock product rejects
        let bad_etf_val = CONFIG.replace("product = \"stock\"", "product = \"etf\"");
        let etf_err = format!("{}", parse_config(&bad_etf_val).unwrap_err());
        assert!(
            etf_err.contains("only supported for akshare product"),
            "unexpected error: {etf_err}"
        );

        // derive = ["vwap"] requires volume -> volume and amount -> amount
        let missing_amt = CONFIG.replace(", amount = \"amount\"", "");
        assert!(
            format!("{}", parse_config(&missing_amt).unwrap_err())
                .contains("requires volume -> volume and amount -> amount")
        );

        // Missing params.root fails closed at assemble
        let missing_root = CONFIG.replace("root = \".data/akshare\", ", "");
        let parsed_no_root = parse_config(&missing_root).unwrap();
        let err = assemble(&parsed_no_root)
            .err()
            .expect("missing params.root must fail closed");
        assert!(format!("{err}").contains("requires params.root"));
    }
}
