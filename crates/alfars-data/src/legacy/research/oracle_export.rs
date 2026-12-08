use super::universe::{UniverseLake, cell_f64, cell_str};
use crate::storage::sources::tushare::hive::{partition_file, read_parquet};
use crate::*;
use alfars_core::time::{Date, DateRange, Frequency, ProdCtx, Timestamp, VisibilityCtx};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

const SOURCE_STATE_MICROS: u64 = 1_787_776_963_353_706;
const SOURCE_STATE_SHA256: &str =
    "b9655e11424c001181c8aa3a9f983ce6b027fd94c9fe6c2f1a3ffb0b552cf10f";
const SYMBOLS: [&str; 2] = ["000001.SZ", "000002.SZ"];
const OHLC_VALUE_FIELDS: [&str; 9] = [
    "open",
    "high",
    "low",
    "close",
    "prev_close",
    "volume",
    "amount",
    "adj_factor",
    "vwap",
];
const OHLC_PANEL_FIELDS: [&str; 9] = [
    "adj_factor",
    "amount",
    "close",
    "high",
    "low",
    "open",
    "prev_close",
    "volume",
    "vwap",
];
const CS_FIELDS: [&str; 4] = ["close", "volume", "total_mv", "participation"];

pub fn export_carrier(carrier: &str, output: &Path) -> anyhow::Result<()> {
    let value = match carrier {
        "daily-ohlc-v1" => export_daily_ohlc()?,
        "daily-cs-v1" => export_daily_cs()?,
        "daily-ohlc-vector-v1" => export_daily_ohlc_vector()?,
        other => anyhow::bail!(
            "unknown carrier {other:?}; expected daily-ohlc-v1, daily-cs-v1, or daily-ohlc-vector-v1"
        ),
    };
    let mut bytes = serde_json::to_vec(&value)?;
    bytes.push(b'\n');
    if let Some(parent) = output.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(output, bytes)?;
    Ok(())
}

fn export_daily_ohlc() -> anyhow::Result<Value> {
    let env = RealOracleEnv::new(date(2024, 6, 12), date(2024, 6, 14))?;
    let panel = env.panel(&OHLC_PANEL_FIELDS, None)?;
    daily_ohlc_value(&env, &panel)
}

fn daily_ohlc_value(env: &RealOracleEnv, panel: &Panel) -> anyhow::Result<Value> {
    daily_ohlc_value_with_state(env, panel, &source_state_sha(&env.root)?)
}

fn daily_ohlc_value_with_state(
    env: &RealOracleEnv,
    panel: &Panel,
    state_sha: &str,
) -> anyhow::Result<Value> {
    let values = panel_values(panel, &OHLC_VALUE_FIELDS)?;
    Ok(obj([
        ("artifact_schema", artifact_schema_daily_ohlc()),
        ("carrier_id", json!("daily-ohlc-v1")),
        ("data_query", data_query_daily_ohlc()),
        ("dataset_version", panel_version_json(env, panel.version())?),
        ("fields", json!(OHLC_VALUE_FIELDS)),
        ("instrument_axis", instrument_axis(panel, env)?),
        ("quality_marks", json!(panel.marks())),
        ("row_axis", row_axis(panel)),
        ("source_locators", json!(source_locators_ohlc())),
        (
            "source_product_sha256",
            json!(source_hashes(&env.root, source_locators_ohlc())?),
        ),
        ("source_state_sha256", json!(state_sha)),
        ("values", values),
    ]))
}

fn export_daily_cs() -> anyhow::Result<Value> {
    let env = RealOracleEnv::new(date(2024, 6, 14), date(2024, 6, 14))?;
    let panel = env.panel(&["close", "volume"], None)?;
    let day = date(2024, 6, 14);
    let lake = UniverseLake::from_root(env.root.clone());
    let excludes = Vec::<String>::new();
    let mask = lake.participation("cap_top(4000)", &excludes, &[day])?;
    let members = mask
        .first()
        .map(|(_, members)| members.clone())
        .ok_or_else(|| anyhow::anyhow!("participation mask is empty"))?;
    let mut selected = Map::new();
    for axis in panel.instruments() {
        let symbol = env
            .symbol_for(*axis)
            .ok_or_else(|| anyhow::anyhow!("instrument {:?} has no symbol", axis))?;
        if !members.contains(symbol) {
            anyhow::bail!("selected symbol {symbol} is absent from cap_top(4000)");
        }
        selected.insert(symbol.to_string(), json!("InUniverse"));
    }
    let total_mv = daily_basic_values(&env.root, day, panel.instruments(), &env.symbol_ids)?;
    let mut values = panel_values(&panel, &["close", "volume"])?;
    values
        .as_object_mut()
        .expect("panel_values returns object")
        .insert("total_mv".to_string(), total_mv);
    values
        .as_object_mut()
        .expect("panel_values returns object")
        .insert(
            "participation".to_string(),
            participation_cells(&members, &panel, &env)?,
        );
    let participation_fingerprint =
        UniverseLake::participation_fingerprint("cap_top(4000)", &excludes, &mask);
    let version = env.cs_panel_version(&panel, &participation_fingerprint)?;
    let owner = obj([
        ("base", json!("cap_top(4000)")),
        ("date", json!("2024-06-14")),
        ("excludes", json!([])),
        ("member_set_sha256", json!(member_set_sha(&members))),
        (
            "participation_fingerprint",
            json!(participation_fingerprint.clone()),
        ),
        ("selected_members", Value::Object(selected)),
    ]);
    Ok(obj([
        ("artifact_schema", artifact_schema_daily_cs()),
        ("carrier_id", json!("daily-cs-v1")),
        ("data_query", data_query_daily_cs()),
        ("dataset_version", panel_version_json(&env, &version)?),
        ("fields", json!(CS_FIELDS)),
        ("instrument_axis", instrument_axis(&panel, &env)?),
        ("participation_owner", owner),
        ("quality_marks", json!(panel.marks())),
        ("row_axis", row_axis(&panel)),
        ("source_locators", json!(source_locators_cs())),
        (
            "source_product_sha256",
            json!(source_hashes(&env.root, source_locators_cs())?),
        ),
        ("source_state_sha256", json!(source_state_sha(&env.root)?)),
        ("values", values),
    ]))
}

fn export_daily_ohlc_vector() -> anyhow::Result<Value> {
    let base = export_daily_ohlc()?;
    let env = RealOracleEnv::new(date(2024, 6, 12), date(2024, 6, 14))?;
    let base_bytes = canonical_bytes(&base)?;
    let values = base
        .get("values")
        .and_then(Value::as_object)
        .ok_or_else(|| anyhow::anyhow!("base carrier lacks values object"))?;
    let rows = base
        .get("row_axis")
        .and_then(|v| v.get("values"))
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow::anyhow!("base carrier lacks row axis"))?
        .len();
    let instruments = base
        .get("instrument_axis")
        .and_then(|v| v.get("values"))
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow::anyhow!("base carrier lacks instrument axis"))?
        .len();
    let mut vector_cells = Vec::with_capacity(rows * instruments);
    for index in 0..rows * instruments {
        let mut components = Vec::with_capacity(4);
        for field in ["open", "high", "low", "close"] {
            let cell = values
                .get(field)
                .and_then(Value::as_array)
                .and_then(|cells| cells.get(index))
                .ok_or_else(|| anyhow::anyhow!("base carrier lacks {field}[{index}]"))?;
            if !cell
                .get("missing_reason")
                .is_some_and(|missing| missing.is_null())
            {
                anyhow::bail!("vector carrier requires non-missing {field}[{index}]");
            }
            let bits = cell
                .get("value_f64_bits")
                .and_then(Value::as_str)
                .ok_or_else(|| anyhow::anyhow!("base carrier lacks {field}[{index}] bits"))?;
            components.push(bits.to_string());
        }
        vector_cells.push(obj([
            ("component_f64_bits", json!(components)),
            ("missing_reason", Value::Null),
        ]));
    }
    Ok(obj([
        ("artifact_schema", artifact_schema_vector()),
        ("carrier_id", json!("daily-ohlc-vector-v1")),
        ("data_query", data_query_vector()),
        ("dataset_version", vector_data_version(&env, &base_bytes)?),
        ("dimension", json!(4)),
        ("field_name", json!("ohlc4")),
        (
            "instrument_axis",
            base.get("instrument_axis")
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("base carrier lacks instrument_axis"))?,
        ),
        (
            "quality_marks",
            base.get("quality_marks")
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("base carrier lacks quality_marks"))?,
        ),
        (
            "row_axis",
            base.get("row_axis")
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("base carrier lacks row_axis"))?,
        ),
        ("source_carrier_sha256", json!(sha256_hex(&base_bytes))),
        (
            "source_locators",
            base.get("source_locators")
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("base carrier lacks source_locators"))?,
        ),
        (
            "source_product_sha256",
            base.get("source_product_sha256")
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("base carrier lacks source_product_sha256"))?,
        ),
        ("source_state_sha256", json!(SOURCE_STATE_SHA256)),
        ("values", Value::Array(vector_cells)),
    ]))
}

struct RealOracleEnv {
    root: PathBuf,
    env: AssembledDataEnv,
    pool: Pool,
    dataset: DatasetHandle,
    daily_basic_dataset: DatasetHandle,
    vector_dataset: DatasetHandle,
    window: DateRange,
    calendar: std::sync::Arc<BoundCalendar>,
    symbol_ids: BTreeMap<u64, String>,
    as_of: Timestamp,
    daily_basic_observed_at: Timestamp,
}

impl RealOracleEnv {
    fn new(start: Date, end: Date) -> anyhow::Result<Self> {
        let root = crate::storage::sources::tushare::default_save_dir()?;
        let root_text = serde_json::to_string(&root.to_string_lossy())?;
        let declarations = SYMBOLS
            .iter()
            .map(|symbol| {
                format!("[[instrument.symbols]]\nsymbol = \"{symbol}\"\nasset_class = \"equity\"\n")
            })
            .collect::<Vec<_>>()
            .join("\n");
        let config = format!(
            r#"
version = 1

[env]
scope = "research"

[data]
calendar_source = "tushare_daily"

{declarations}

[[data.sources]]
name = "tushare_daily"
kind = "tushare"
transport = "FileScan"
params = {{ root = {root_text} }}
rename = {{ ts_code = "symbol", trade_date = "trade_date", open = "open", high = "high", low = "low", close = "close", pre_close = "prev_close", vol = "volume", amount = "amount", adj_factor = "adj_factor" }}
derive = ["vwap"]

[[data.datasets]]
name = "stock_1d"
source = "tushare_daily"
frequency = "1d"

[[data.market_inputs]]
market = "CN"
frequency = "1d"
dataset = "stock_1d"
"#
        );
        let parsed = crate::storage::config::parse_config(&config)?;
        let mut env = crate::storage::config::assemble(&parsed)?;
        let source = *env
            .sources
            .iter()
            .find(|(name, _)| name == "tushare_daily")
            .map(|(_, id)| id)
            .ok_or_else(|| anyhow::anyhow!("tushare_daily source was not assembled"))?;
        let dataset = *env
            .datasets
            .iter()
            .find(|(name, _)| name == "stock_1d")
            .map(|(_, handle)| handle)
            .ok_or_else(|| anyhow::anyhow!("stock_1d dataset was not assembled"))?;
        let mut daily_basic_descriptor = env.registry.descriptor(&dataset).clone();
        daily_basic_descriptor.name = "daily_basic".to_string();
        daily_basic_descriptor.storage = StorageHandle::new(10_001);
        let daily_basic_dataset = env.registry.register(daily_basic_descriptor)?;
        let mut vector_descriptor = env.registry.descriptor(&dataset).clone();
        vector_descriptor.name = "ohlc4".to_string();
        vector_descriptor.storage = StorageHandle::new(10_002);
        let vector_dataset = env.registry.register(vector_descriptor)?;
        let window = DateRange::new(start, end).ok_or_else(|| anyhow::anyhow!("bad window"))?;
        let master = Master::new(&env.archive, &env.registry);
        let pool = env.pool(&master);
        env.feed.sync(
            &pool,
            &source,
            &dataset,
            SyncMode::FullBaseline,
            Some(window),
        )?;
        let calendar = env.bound_calendar()?;
        let symbol_ids = env.symbol_ids.clone();
        Ok(Self {
            root,
            env,
            pool,
            dataset,
            daily_basic_dataset,
            vector_dataset,
            window,
            calendar,
            symbol_ids,
            as_of: Timestamp::from_micros(SOURCE_STATE_MICROS),
            daily_basic_observed_at: Timestamp::from_micros(SOURCE_STATE_MICROS),
        })
    }

    #[cfg(test)]
    fn live(start: Date, end: Date) -> anyhow::Result<Self> {
        let mut env = Self::new(start, end)?;
        let (dates, _, as_of) = crate::storage::sources::tushare::source::real_calendar_snapshot(
            &env.root, env.window,
        )?;
        anyhow::ensure!(
            env.calendar.semantics().trading_days_in(env.window)
                == dates
                    .into_iter()
                    .map(|date| alfars_core::time::TradingDate::from_days(date.days() as u64))
                    .collect::<Vec<_>>(),
            "live oracle calendar observations disagree"
        );
        anyhow::ensure!(
            as_of >= env.calendar.lineage().published_at(),
            "live oracle as-of predates its calendar"
        );
        let observations =
            crate::storage::sources::tushare::source::real_oracle_observation_times(&env.root)?;
        env.daily_basic_observed_at = observations["daily_basic"];
        env.as_of = as_of.max(
            *observations
                .values()
                .max()
                .expect("nonempty oracle prerequisites"),
        );
        Ok(env)
    }

    fn panel(
        &self,
        output_fields: &[&str],
        universe: Option<PoolContract>,
    ) -> anyhow::Result<Panel> {
        let inputs = self
            .symbol_ids
            .keys()
            .map(|instrument| {
                PanelInput::new(
                    self.dataset,
                    InstrumentId::new(*instrument),
                    output_fields.iter().copied().map(FieldName::new).collect(),
                )
            })
            .collect::<Vec<_>>();
        let spec = PanelSpec::try_new(
            &self.env.registry,
            &self.env.symbol_ids,
            "CN".to_string(),
            inputs,
            output_fields.iter().copied().map(FieldName::new).collect(),
            self.window,
            self.as_of,
            Frequency::D1,
            universe,
            Usage::Research,
            PanelPriceBasis::Raw,
        )?;
        Ok(self
            .pool
            .panel(&VisibilityCtx::Prod(ProdCtx), self.calendar.as_ref(), &spec)?)
    }

    fn symbol_for(&self, instrument: InstrumentId) -> Option<&str> {
        self.symbol_ids
            .get(&instrument.as_u64())
            .map(String::as_str)
    }

    fn cs_panel_version(
        &self,
        panel: &Panel,
        participation_fingerprint: &str,
    ) -> anyhow::Result<PanelVersion> {
        let mut inputs = panel.version().inputs().to_vec();
        let daily_basic_path = self
            .root
            .join("hive/daily_basic/trade_date=20240614/20240614.parquet");
        let daily_basic_version = DataVersion::new(
            self.daily_basic_dataset,
            &sha256_file(&daily_basic_path)?,
            self.daily_basic_observed_at,
        );
        for instrument in panel.instruments() {
            inputs.push(PanelInputLineage::new(
                *instrument,
                vec![FieldName::new("total_mv")],
                daily_basic_version.clone(),
            ));
        }
        Ok(PanelVersion::try_new_for_axes(
            &self.env.registry,
            vec![
                FieldName::new("close"),
                FieldName::new("total_mv"),
                FieldName::new("volume"),
            ],
            inputs,
            panel.version().as_of(),
            panel.version().calendar().clone(),
            Some(PoolSnapshotVersion::ExplicitContract {
                fingerprint: participation_fingerprint.to_string(),
            }),
            PanelPriceBasis::Raw,
            panel.dates(),
            panel.instruments(),
        )?)
    }
}

fn panel_values(panel: &Panel, fields: &[&str]) -> anyhow::Result<Value> {
    let mut values = Map::new();
    for field in fields {
        let name = FieldName::new(*field);
        let field_values = panel.field_values(&name)?;
        let field_missing = panel.field_missing(&name)?;
        let cells = field_values
            .iter()
            .zip(field_missing)
            .map(|(value, missing)| numeric_cell(*value, missing.as_ref()))
            .collect::<Vec<_>>();
        values.insert((*field).to_string(), Value::Array(cells));
    }
    Ok(Value::Object(values))
}

fn daily_basic_values(
    root: &Path,
    day: Date,
    instruments: &[InstrumentId],
    symbol_ids: &BTreeMap<u64, String>,
) -> anyhow::Result<Value> {
    let ymd = chrono::NaiveDate::try_from(day)?
        .format("%Y%m%d")
        .to_string();
    let batch = read_parquet(&partition_file(
        &root.join("hive"),
        "daily_basic",
        "trade_date",
        &ymd,
    ))?;
    let mut by_symbol = BTreeMap::new();
    for row in 0..batch.num_rows() {
        if let (Some(symbol), Some(value)) = (
            cell_str(&batch, "ts_code", row),
            cell_f64(&batch, "total_mv", row),
        ) {
            by_symbol.insert(symbol, value);
        }
    }
    let cells = instruments
        .iter()
        .map(|instrument| {
            let symbol = symbol_ids.get(&instrument.as_u64()).ok_or_else(|| {
                anyhow::anyhow!("daily_basic instrument {:?} lacks symbol", instrument)
            })?;
            let value = by_symbol
                .get(symbol)
                .ok_or_else(|| anyhow::anyhow!("daily_basic lacks total_mv for {symbol}"))?;
            Ok(numeric_cell(*value, None))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    Ok(Value::Array(cells))
}

fn participation_cells(
    members: &BTreeSet<String>,
    panel: &Panel,
    env: &RealOracleEnv,
) -> anyhow::Result<Value> {
    let cells = panel
        .instruments()
        .iter()
        .map(|instrument| {
            let symbol = env.symbol_for(*instrument).ok_or_else(|| {
                anyhow::anyhow!("participation instrument {:?} lacks symbol", instrument)
            })?;
            Ok(if members.contains(symbol) {
                obj([
                    ("missing_reason", Value::Null),
                    ("state", json!("InUniverse")),
                ])
            } else {
                obj([
                    ("missing_reason", json!("NotInUniverse")),
                    ("state", json!("OutsideParticipation")),
                ])
            })
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    Ok(Value::Array(cells))
}

fn numeric_cell(value: f64, missing: Option<&MissingReason>) -> Value {
    match missing {
        Some(reason) => obj([
            ("missing_reason", json!(format!("{reason:?}"))),
            ("value_f64_bits", Value::Null),
        ]),
        None => obj([
            ("missing_reason", Value::Null),
            ("value_f64_bits", json!(format!("{:016x}", value.to_bits()))),
        ]),
    }
}

fn panel_version_json(env: &RealOracleEnv, version: &PanelVersion) -> anyhow::Result<Value> {
    let mut ordered_inputs = version.inputs().iter().collect::<Vec<_>>();
    ordered_inputs.sort_by(|left, right| {
        let left_name = env
            .env
            .registry
            .panel_metadata(&left.version().dataset)
            .map(|metadata| metadata.name)
            .unwrap_or("");
        let right_name = env
            .env
            .registry
            .panel_metadata(&right.version().dataset)
            .map(|metadata| metadata.name)
            .unwrap_or("");
        let dataset_rank = |name: &str| if name == "stock_1d" { 0 } else { 1 };
        dataset_rank(left_name)
            .cmp(&dataset_rank(right_name))
            .then_with(|| left.instrument().cmp(&right.instrument()))
            .then_with(|| left_name.cmp(right_name))
    });
    let mut inputs = Vec::new();
    for input in ordered_inputs {
        inputs.push(obj([
            ("fields", json!(field_names(input.fields()))),
            (
                "instrument_id_u64",
                json!(input.instrument().as_u64().to_string()),
            ),
            ("version", data_version_json(env, input.version())?),
        ]));
    }
    let universe = match version.universe() {
        None => Value::Null,
        Some(PoolSnapshotVersion::Published(data_version)) => obj([
            ("kind", json!("Published")),
            ("version", data_version_json(env, data_version)?),
        ]),
        Some(PoolSnapshotVersion::ExplicitContract { fingerprint }) => obj([
            ("fingerprint", json!(fingerprint)),
            ("kind", json!("ExplicitContract")),
        ]),
    };
    let price_basis = match version.price_basis() {
        PanelPriceBasis::Raw => obj([("kind", json!("Raw"))]),
        PanelPriceBasis::BackwardAdjusted {
            anchor: AdjustmentAnchor::FirstValid,
        } => obj([
            ("anchor", json!("FirstValid")),
            ("kind", json!("BackwardAdjusted")),
        ]),
        PanelPriceBasis::BackwardAdjusted {
            anchor: AdjustmentAnchor::Cumulative,
        } => obj([
            ("anchor", json!("Cumulative")),
            ("kind", json!("BackwardAdjusted")),
        ]),
    };
    Ok(obj([
        ("as_of", timestamp_json(version.as_of())),
        ("calendar", calendar_lineage(version.calendar())),
        ("fields", json!(field_names(version.fields()))),
        ("fingerprint", json!(version.fingerprint())),
        ("inputs", Value::Array(inputs)),
        ("layout", json!("channel_date_instrument_c")),
        ("price_basis", price_basis),
        ("schema", json!("panel-version.v1")),
        ("universe", universe),
    ]))
}

fn data_version_json(env: &RealOracleEnv, version: &DataVersion) -> anyhow::Result<Value> {
    let dataset_name = env.env.registry.panel_metadata(&version.dataset)?.name;
    Ok(obj([
        ("created_at", timestamp_json(version.created_at)),
        ("dataset_name", json!(dataset_name)),
        ("fingerprint", json!(version.fingerprint)),
        (
            "schema",
            obj([
                ("major", json!(version.schema.major)),
                ("minor", json!(version.schema.minor)),
            ]),
        ),
        (
            "supersedes",
            match version.supersedes.as_deref() {
                Some(previous) => data_version_json(env, previous)?,
                None => Value::Null,
            },
        ),
    ]))
}

fn vector_data_version(env: &RealOracleEnv, base_bytes: &[u8]) -> anyhow::Result<Value> {
    data_version_json(env, &vector_version(env, base_bytes))
}

fn vector_version(env: &RealOracleEnv, base_bytes: &[u8]) -> DataVersion {
    let mut hasher = Sha256::new();
    hasher.update(b"alfars.expr-authentic-carrier.daily-ohlc-vector.v1\0");
    hasher.update(sha256_hex(base_bytes).as_bytes());
    hasher.update(b"\0ohlc4\x004\0open\0high\0low\0close\0");
    let fingerprint = hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    DataVersion::new(env.vector_dataset, &fingerprint, env.as_of)
}

/// Two independently identified selections of the same authentic price axes.
#[cfg(test)]
pub struct CsRankReferenceProduct {
    pub name: &'static str,
    pub panel: Panel,
    pub members: Vec<BTreeSet<InstrumentId>>,
    pub fingerprint: String,
}

#[cfg(test)]
pub struct CsRankReferenceCarriers {
    pub products: Vec<CsRankReferenceProduct>,
    pub registry: DatasetRegistry,
    pub serialized: Value,
}

/// CR-105: query, select and reopen the genuine carrier inside its Data owner.
#[cfg(test)]
pub fn cs_rank_reference_carriers() -> anyhow::Result<CsRankReferenceCarriers> {
    const CANDIDATES: [&str; 6] = [
        "000001.SZ",
        "000002.SZ",
        "600731.SH",
        "000005.SZ",
        "600000.SH",
        "600006.SH",
    ];
    const FIELDS: [&str; 3] = ["close", "open", "volume"];
    let anchor = "minimum percentile rank authentic Data carrier";
    let crate::testkit::TushareDailyFixture {
        mut env,
        source,
        factor_table,
        symbols,
        window,
        calendar,
        as_of,
        ..
    } = crate::testkit::tushare_daily_symbols_window(
        anchor,
        date(2024, 1, 2),
        date(2024, 6, 14),
        Some(107),
        &CANDIDATES,
    );
    anyhow::ensure!(
        symbols.iter().map(String::as_str).collect::<BTreeSet<_>>()
            == CANDIDATES.into_iter().collect(),
        "rank carrier declaration changed its six-symbol axis"
    );
    let fields = FIELDS.map(FieldName::new).to_vec();
    let master = Master::new(&env.archive, &env.registry);
    let pool = env.pool(&master);
    env.feed.sync(
        &pool,
        &source,
        &factor_table.1,
        SyncMode::FullBaseline,
        Some(window),
    )?;
    let inputs = symbols
        .iter()
        .map(|symbol| {
            PanelInput::new(
                factor_table.1,
                crate::storage::sources::stable_instrument_id(symbol),
                fields.clone(),
            )
        })
        .collect();
    let spec = PanelSpec::try_new(
        &env.registry,
        &env.symbol_ids,
        "CN".into(),
        inputs,
        fields,
        window,
        as_of,
        Frequency::D1,
        None,
        Usage::Research,
        PanelPriceBasis::Raw,
    )?;
    let context = VisibilityCtx::Research(alfars_core::time::ResearchCtx::new(
        alfars_core::time::ResearchCutoff::Instant(Timestamp::from_micros(
            as_of
                .micros()
                .checked_add(1)
                .ok_or_else(|| anyhow::anyhow!("as-of has no successor"))?,
        )),
        0,
    ));
    let base = pool.panel(&context, &calendar, &spec)?;
    let declared_ids = CANDIDATES
        .into_iter()
        .map(crate::storage::sources::stable_instrument_id)
        .collect::<BTreeSet<_>>();
    anyhow::ensure!(
        base.instruments().len() == 6
            && base.instruments().iter().copied().collect::<BTreeSet<_>>() == declared_ids,
        "rank carrier query did not preserve the exact six instruments"
    );
    let dates = base
        .dates()
        .iter()
        .map(|day| Date::try_from(*day))
        .collect::<Result<Vec<_>, _>>()?;
    let day_names = dates
        .iter()
        .map(|day| {
            Ok(chrono::NaiveDate::try_from(*day)?
                .format("%Y-%m-%d")
                .to_string())
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    let instrument_axis = base
        .instruments()
        .iter()
        .map(|id| {
            let symbol = env
                .symbol_ids
                .get(&id.as_u64())
                .ok_or_else(|| anyhow::anyhow!("rank carrier instrument has no Data symbol"))?;
            Ok(json!({"symbol": symbol, "instrument_id_u64": id.as_u64().to_string()}))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    let lake = UniverseLake::from_root(crate::testkit::require_tushare_root(anchor));
    let index_authority = lake.participation("000300.SH", &[], &dates)?;
    let all_symbols = symbols.iter().cloned().collect::<BTreeSet<_>>();
    let all_authority = dates
        .iter()
        .map(|day| (*day, all_symbols.clone()))
        .collect::<Vec<_>>();
    let mut products = Vec::new();
    let mut serialized_products = Map::new();
    for (name, declaration, authority) in [
        ("index_hs300", "000300.SH", index_authority),
        (
            "all_axis",
            "declared complete authenticated six-symbol arithmetic axis",
            all_authority,
        ),
    ] {
        anyhow::ensure!(
            authority.iter().map(|(day, _)| *day).collect::<Vec<_>>() == dates,
            "rank membership date axis differs"
        );
        let fingerprint = UniverseLake::participation_fingerprint(declaration, &[], &authority);
        let members = authority
            .iter()
            .map(|(_, symbols)| {
                base.instruments()
                    .iter()
                    .copied()
                    .filter(|id| symbols.contains(&env.symbol_ids[&id.as_u64()]))
                    .collect::<BTreeSet<_>>()
            })
            .collect::<Vec<_>>();
        let version = PanelVersion::try_new_for_axes(
            &env.registry,
            base.fields().to_vec(),
            base.version().inputs().to_vec(),
            base.version().as_of(),
            base.version().calendar().clone(),
            Some(PoolSnapshotVersion::ExplicitContract {
                fingerprint: fingerprint.clone(),
            }),
            base.version().price_basis(),
            base.dates(),
            base.instruments(),
        )?;
        let panel = Panel::try_new(base.core().clone(), base.marks().to_vec(), version)?;
        let stable = StablePanelVersion::from_runtime(
            panel.version(),
            panel.dates(),
            panel.instruments(),
            &env.registry,
            "1d",
            None,
            None,
        )?;
        let wire = panel.core().to_wire();
        let replay_stable: StablePanelVersion =
            serde_json::from_slice(&serde_json::to_vec(&stable)?)?;
        let replay_wire = serde_json::from_slice(&serde_json::to_vec(&wire)?)?;
        let replay = replay_stable.try_into_panel(&replay_wire, &env.registry)?;
        anyhow::ensure!(
            replay.core() == panel.core() && replay.version() == panel.version(),
            "rank Data wire/version roundtrip differs"
        );
        let mut values = Map::new();
        for field in FIELDS {
            let cells = panel.field_values(&FieldName::new(field))?.iter()
                .zip(panel.field_missing(&FieldName::new(field))?)
                .map(|(value, reason)| json!({"value_f64_bits": format!("{:016x}", value.to_bits()), "missing_reason": reason}))
                .collect::<Vec<_>>();
            values.insert(field.into(), json!(cells));
        }
        let full_authority = authority
            .iter()
            .map(|(day, symbols)| {
                Ok(json!({
                    "date": chrono::NaiveDate::try_from(*day)?.format("%Y-%m-%d").to_string(),
                    "symbols": symbols,
                }))
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        let member_ids = members
            .iter()
            .map(|row| {
                row.iter()
                    .map(|id| id.as_u64().to_string())
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let mask = members
            .iter()
            .map(|row| {
                panel
                    .instruments()
                    .iter()
                    .map(|id| row.contains(id))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        serialized_products.insert(name.into(), json!({
            "name": name, "declaration": declaration, "fingerprint": fingerprint,
            "full_membership_authority": full_authority, "selected_member_ids": member_ids, "participation": mask,
            "row_axis": day_names, "instrument_axis": instrument_axis, "fields": FIELDS,
            "values": values, "marks": panel.marks(), "stable_panel_version": stable, "panel_wire": wire,
            "reopened_core_and_version_equal": true,
        }));
        products.push(CsRankReferenceProduct {
            name,
            panel,
            members,
            fingerprint,
        });
    }
    anyhow::ensure!(
        products[0].fingerprint != products[1].fingerprint,
        "rank selections collapsed their declarations"
    );
    anyhow::ensure!(
        products[0].panel.version() != products[1].panel.version(),
        "rank selections share a PanelVersion"
    );
    let serialized = json!({
        "schema": "expr-reference-cs-rank-carriers-v1",
        "data_query": {"start": "2024-01-02", "end": "2024-06-14", "fields": FIELDS, "candidate_symbols": CANDIDATES, "frequency": "1d", "price_basis": "Raw", "as_of_micros": as_of.micros()},
        "products": serialized_products,
    });
    anyhow::ensure!(
        serde_json::to_vec(&serialized)?.len() <= 16 * 1024 * 1024,
        "rank carrier exceeds16MiB"
    );
    Ok(CsRankReferenceCarriers {
        products,
        registry: env.registry,
        serialized,
    })
}

/// Data-owned authentic carriers used by the Expr public-path oracle.
///
/// This helper is deliberately test-only: production evaluation receives
/// ordinary Data surfaces, while correctness tests bind the exact Tushare
/// observations whose exported bytes were independently reviewed in CR-100.
#[cfg(test)]
pub struct ExprOracleTestCarriers {
    pub daily_ohlc: Panel,
    pub daily_cs: Panel,
    pub vectors: Vec<VectorSlice>,
    pub cs_members: Vec<BTreeSet<InstrumentId>>,
    pub cs_participation_fingerprint: String,
}

#[cfg(test)]
pub fn expr_oracle_test_carriers() -> anyhow::Result<ExprOracleTestCarriers> {
    let historical_ohlc = authentic_oracle_carrier(
        include_bytes!("../../tests/golden/math_dossier/expr_carrier_daily_ohlc_v1.json"),
        "2040b940d9bc0e794e1d1c7d448977ab17b96810fbf8ecf78a03957aa244a789",
    )?;
    let historical_cs = authentic_oracle_carrier(
        include_bytes!("../../tests/golden/math_dossier/expr_carrier_daily_cs_v1.json"),
        "cd6a71f1623d9269f60aacd3aec29eaed0eb82953cb96109a6bed67aeb34ec76",
    )?;
    let historical_vector = authentic_oracle_carrier(
        include_bytes!("../../tests/golden/math_dossier/expr_carrier_daily_ohlc_vector_v1.json"),
        "fbea0dc245dd1ea0be14b3fb9806bfa72de824542526122bf46bccdbf1217d55",
    )?;
    let root = crate::storage::sources::tushare::default_save_dir()?;
    let state_before = sha256_file(&root.join("_fetch_state.json"))?;
    let observation_times =
        crate::storage::sources::tushare::source::real_oracle_observation_times(&root)?;
    let ohlc_products = source_hashes(&root, source_locators_ohlc())?;
    let cs_products = source_hashes(&root, source_locators_cs())?;
    let ohlc_env = RealOracleEnv::live(date(2024, 6, 12), date(2024, 6, 14))?;
    let daily_ohlc = ohlc_env.panel(&OHLC_PANEL_FIELDS, None)?;
    let current_ohlc = daily_ohlc_value_with_state(&ohlc_env, &daily_ohlc, &state_before)?;
    compare_oracle_observations(&current_ohlc, &historical_ohlc)?;
    let base_bytes = canonical_bytes(&current_ohlc)?;
    let vector_version = vector_version(&ohlc_env, &base_bytes);
    let vector_fields = ["open", "high", "low", "close"]
        .into_iter()
        .map(|field| {
            let name = FieldName::new(field);
            Ok((
                daily_ohlc.field_values(&name)?.to_vec(),
                daily_ohlc.field_missing(&name)?.to_vec(),
            ))
        })
        .collect::<Result<Vec<_>, DataError>>()?;
    let instrument_count = daily_ohlc.instruments().len();
    let row_count = daily_ohlc.dates().len();
    let mut vectors = Vec::with_capacity(instrument_count);
    for instrument in 0..instrument_count {
        let mut values = Vec::with_capacity(row_count);
        let mut missing = Vec::with_capacity(row_count);
        for row in 0..row_count {
            let offset = row * instrument_count + instrument;
            let mut components = Vec::with_capacity(4);
            let mut row_missing = None;
            for (field_values, field_missing) in &vector_fields {
                components.push(field_values[offset]);
                if row_missing.is_none() {
                    row_missing = field_missing[offset].clone();
                }
            }
            values.push(components);
            missing.push(row_missing);
        }
        vectors.push(VectorSlice {
            dataset: ohlc_env.vector_dataset,
            window: ohlc_env.window,
            rows: daily_ohlc.dates().to_vec(),
            columns: vec![VectorField {
                name: FieldName::new("ohlc4"),
                dim: 4,
                values,
                missing,
            }],
            marks: daily_ohlc.marks().to_vec(),
            version: vector_version.clone(),
        });
    }

    let cs_env = RealOracleEnv::live(date(2024, 6, 14), date(2024, 6, 14))?;
    let cs_base = cs_env.panel(&["close", "volume"], None)?;
    let day = date(2024, 6, 14);
    let lake = UniverseLake::from_root(cs_env.root.clone());
    let excludes = Vec::<String>::new();
    let participation = lake.participation("cap_top(4000)", &excludes, &[day])?;
    let symbol_members = participation
        .first()
        .map(|(_, members)| members.clone())
        .ok_or_else(|| anyhow::anyhow!("participation mask is empty"))?;
    let participation_fingerprint =
        UniverseLake::participation_fingerprint("cap_top(4000)", &excludes, &participation);
    let instrument_members = cs_base
        .instruments()
        .iter()
        .filter_map(|instrument| {
            cs_env
                .symbol_for(*instrument)
                .filter(|symbol| symbol_members.contains(*symbol))
                .map(|_| *instrument)
        })
        .collect::<BTreeSet<_>>();
    if instrument_members.len() != cs_base.instruments().len() {
        anyhow::bail!("authentic cap_top(4000) carrier excludes a selected instrument");
    }
    let total_mv_json =
        daily_basic_values(&cs_env.root, day, cs_base.instruments(), &cs_env.symbol_ids)?;
    let total_mv = total_mv_json
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("daily_basic values are not an array"))?
        .iter()
        .map(|cell| {
            let bits = cell
                .get("value_f64_bits")
                .and_then(Value::as_str)
                .ok_or_else(|| anyhow::anyhow!("daily_basic cell lacks f64 bits"))?;
            Ok(f64::from_bits(u64::from_str_radix(bits, 16)?))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    let close = cs_base.field_values(&FieldName::new("close"))?;
    let close_missing = cs_base.field_missing(&FieldName::new("close"))?;
    let volume = cs_base.field_values(&FieldName::new("volume"))?;
    let volume_missing = cs_base.field_missing(&FieldName::new("volume"))?;
    let mut values = Vec::with_capacity(close.len() * 3);
    values.extend_from_slice(close);
    values.extend_from_slice(&total_mv);
    values.extend_from_slice(volume);
    let mut missing = Vec::with_capacity(close.len() * 3);
    missing.extend_from_slice(close_missing);
    missing.extend(std::iter::repeat_n(None, total_mv.len()));
    missing.extend_from_slice(volume_missing);
    let core = PanelCore::try_new(
        3,
        cs_base.dates().to_vec(),
        cs_base.instruments().to_vec(),
        values,
        missing,
    )?;
    let version = cs_env.cs_panel_version(&cs_base, &participation_fingerprint)?;
    let daily_cs = Panel::try_new(core, cs_base.marks().to_vec(), version)?;

    for panel in [&daily_ohlc, &daily_cs] {
        anyhow::ensure!(
            panel
                .version()
                .inputs()
                .iter()
                .all(|input| input.version().created_at <= panel.version().as_of()),
            "live oracle as-of predates source observations"
        );
    }

    let mut cs_values = panel_values(&daily_cs, &["close", "volume", "total_mv"])?;
    cs_values
        .as_object_mut()
        .expect("panel values object")
        .insert(
            "participation".to_string(),
            participation_cells(&symbol_members, &cs_base, &cs_env)?,
        );
    let current_cs = json!({
        "artifact_schema": artifact_schema_daily_cs(),
        "carrier_id": "daily-cs-v1", "data_query": data_query_daily_cs(),
        "fields": CS_FIELDS, "values": cs_values,
        "row_axis": row_axis(&daily_cs), "instrument_axis": instrument_axis(&daily_cs, &cs_env)?,
        "quality_marks": daily_cs.marks(),
        "source_locators": source_locators_cs(), "source_product_sha256": cs_products,
        "source_state_sha256": state_before,
        "dataset_version": panel_version_json(&cs_env, daily_cs.version())?,
        "participation_owner": {
            "base": "cap_top(4000)", "date": "2024-06-14", "excludes": [],
            "member_set_sha256": member_set_sha(&symbol_members),
            "participation_fingerprint": participation_fingerprint,
            "selected_members": SYMBOLS.iter().map(|symbol| (symbol.to_string(), "InUniverse")).collect::<BTreeMap<_, _>>(),
        },
    });
    compare_oracle_observations(&current_cs, &historical_cs)?;
    require_oracle_equal(
        "participation_owner",
        &current_cs["participation_owner"],
        &historical_cs["participation_owner"],
    )?;

    let mut vector_cells = Vec::new();
    for row in 0..row_count {
        for vector in &vectors {
            let field = &vector.columns[0];
            vector_cells.push(json!({
                "component_f64_bits": field.values[row].iter().map(|value| format!("{:016x}", value.to_bits())).collect::<Vec<_>>(),
                "missing_reason": field.missing[row].as_ref().map(|reason| format!("{reason:?}")),
            }));
        }
    }
    let current_vector = json!({
        "artifact_schema": artifact_schema_vector(), "carrier_id": "daily-ohlc-vector-v1",
        "data_query": data_query_vector(), "dimension": 4, "field_name": "ohlc4",
        "row_axis": row_axis(&daily_ohlc), "instrument_axis": instrument_axis(&daily_ohlc, &ohlc_env)?,
        "quality_marks": daily_ohlc.marks(), "values": vector_cells,
        "source_locators": source_locators_ohlc(), "source_product_sha256": ohlc_products,
        "source_state_sha256": state_before, "source_carrier_sha256": sha256_hex(&base_bytes),
        "dataset_version": vector_data_version(&ohlc_env, &base_bytes)?,
    });
    compare_oracle_observations(&current_vector, &historical_vector)?;
    for key in ["dimension", "field_name"] {
        require_oracle_equal(key, &current_vector[key], &historical_vector[key])?;
    }
    anyhow::ensure!(
        ohlc_env.as_of == cs_env.as_of,
        "live oracle publication time changed during binding"
    );
    anyhow::ensure!(
        sha256_file(&root.join("_fetch_state.json"))? == state_before,
        "live oracle source state changed during binding"
    );
    anyhow::ensure!(
        source_hashes(&root, source_locators_ohlc())? == ohlc_products,
        "live OHLC products changed during binding"
    );
    anyhow::ensure!(
        source_hashes(&root, source_locators_cs())? == cs_products,
        "live CS products changed during binding"
    );
    anyhow::ensure!(
        crate::storage::sources::tushare::source::real_oracle_observation_times(&root)?
            == observation_times,
        "live oracle source observation times changed during binding"
    );
    println!(
        "oracle-live-compatibility {}",
        json!({
            "schema": "expr-oracle-live-compatibility-v1",
            "historical_reproduction": false,
            "current_ohlc": current_ohlc, "current_cs": current_cs, "current_vector": current_vector,
        "historical_source_state_sha256": SOURCE_STATE_SHA256,
        "source_observation_times": observation_times.iter().map(|(table, time)| (table.to_string(), timestamp_json(*time))).collect::<BTreeMap<_, _>>(),
            "source_product_differences": {
                "ohlc": oracle_product_differences(&ohlc_products, &historical_ohlc),
                "cs": oracle_product_differences(&cs_products, &historical_cs),
            },
        })
    );

    Ok(ExprOracleTestCarriers {
        daily_ohlc,
        daily_cs,
        vectors,
        cs_members: vec![instrument_members],
        cs_participation_fingerprint: participation_fingerprint,
    })
}

#[cfg(test)]
fn authentic_oracle_carrier(bytes: &[u8], expected_sha: &str) -> anyhow::Result<Value> {
    anyhow::ensure!(
        bytes.len() <= 1024 * 1024 && sha256_hex(bytes) == expected_sha,
        "historical oracle carrier byte identity differs"
    );
    Ok(serde_json::from_slice(bytes)?)
}

#[cfg(test)]
fn require_oracle_equal(label: &str, actual: &Value, expected: &Value) -> anyhow::Result<()> {
    anyhow::ensure!(
        actual == expected,
        "live oracle compatibility differs at {label}: actual={actual}, expected={expected}"
    );
    Ok(())
}

#[cfg(test)]
fn compare_oracle_observations(actual: &Value, expected: &Value) -> anyhow::Result<()> {
    for key in [
        "artifact_schema",
        "carrier_id",
        "data_query",
        "fields",
        "row_axis",
        "instrument_axis",
        "quality_marks",
        "values",
        "source_locators",
    ] {
        anyhow::ensure!(
            actual.get(key).is_some() == expected.get(key).is_some(),
            "live oracle omits {key}"
        );
        require_oracle_equal(key, &actual[key], &expected[key])?;
    }
    Ok(())
}

#[cfg(test)]
fn oracle_product_differences(current: &BTreeMap<String, String>, historical: &Value) -> Value {
    Value::Array(
        current
            .iter()
            .filter_map(|(name, hash)| {
                let old = &historical["source_product_sha256"][name];
                (old.as_str() != Some(hash.as_str()))
                    .then(|| json!({"locator": name, "historical": old, "current": hash}))
            })
            .collect(),
    )
}

#[cfg(test)]
mod live_oracle_tests {
    use super::*;

    #[test]
    fn live_oracle_binding_keeps_all_authentic_observations_and_rejects_omissions() {
        let carriers =
            expr_oracle_test_carriers().expect("exact live-to-historical input compatibility");
        assert_eq!(carriers.daily_ohlc.dates().len(), 3);
        assert_eq!(carriers.daily_cs.dates().len(), 1);
        assert_eq!(carriers.vectors.len(), 2);
        let expected: Value = serde_json::from_slice(include_bytes!(
            "../../tests/golden/math_dossier/expr_carrier_daily_ohlc_v1.json"
        ))
        .unwrap();
        compare_oracle_observations(&expected, &expected).unwrap();
        for key in [
            "fields",
            "row_axis",
            "instrument_axis",
            "quality_marks",
            "values",
            "source_locators",
        ] {
            let mut omitted = expected.clone();
            omitted.as_object_mut().unwrap().remove(key);
            assert!(
                compare_oracle_observations(&omitted, &expected).is_err(),
                "{key}"
            );
        }
        let mut permuted = expected.clone();
        permuted["instrument_axis"]["values"]
            .as_array_mut()
            .unwrap()
            .reverse();
        assert!(compare_oracle_observations(&permuted, &expected).is_err());
        let mut prefix = expected.clone();
        prefix["values"]["close"].as_array_mut().unwrap().pop();
        assert!(compare_oracle_observations(&prefix, &expected).is_err());
    }
}

fn row_axis(panel: &Panel) -> Value {
    obj([
        (
            "encoding",
            json!("strictly increasing TradingDate values serialized as YYYY-MM-DD"),
        ),
        (
            "values",
            json!(
                panel
                    .dates()
                    .iter()
                    .map(|date| {
                        alfars_core::time::Date::try_from(*date)
                            .and_then(chrono::NaiveDate::try_from)
                            .map(|d| d.format("%Y-%m-%d").to_string())
                            .unwrap_or_else(|_| format!("day{}", date.days()))
                    })
                    .collect::<Vec<_>>()
            ),
        ),
    ])
}

fn instrument_axis(panel: &Panel, env: &RealOracleEnv) -> anyhow::Result<Value> {
    let values = panel
        .instruments()
        .iter()
        .map(|id| {
            let symbol = env
                .symbol_for(*id)
                .ok_or_else(|| anyhow::anyhow!("instrument {:?} has no canonical symbol", id))?;
            Ok(json!({
                "instrument_id_hex": format!("{:016x}", id.as_u64()),
                "instrument_id_u64": id.as_u64().to_string(),
                "symbol": symbol,
            }))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    Ok(obj([
        (
            "encoding",
            json!(
                "strictly increasing InstrumentId (FNV-1a-64 of canonical Tushare symbol); every entry records decimal u64, 16-digit lowercase hexadecimal, and symbol"
            ),
        ),
        ("values", Value::Array(values)),
    ]))
}

fn calendar_lineage(calendar: &PanelCalendarLineage) -> Value {
    obj([
        ("content_fingerprint", json!(calendar.content_fingerprint())),
        ("kind", json!(format!("{:?}", calendar.kind()))),
        ("market", json!(calendar.market())),
        (
            "published_at",
            json!({
                "micros_i64": calendar.published_at().micros().to_string(),
                "utc": timestamp_utc(calendar.published_at()),
            }),
        ),
        ("rule_schema", json!(calendar.rule_schema())),
        ("source", json!(calendar.source())),
        ("version", json!(format!("{:?}", calendar.version()))),
    ])
}

fn field_names(fields: &[FieldName]) -> Vec<String> {
    fields
        .iter()
        .map(|field| field.as_str().to_string())
        .collect()
}

fn source_hashes(
    root: &Path,
    locators: BTreeMap<&'static str, &'static str>,
) -> anyhow::Result<BTreeMap<String, String>> {
    let mut hashes = BTreeMap::new();
    for (key, path) in locators {
        if key == "fetch_state" {
            continue;
        }
        hashes.insert(
            key.to_string(),
            sha256_file(&root.join(path.strip_prefix(".data/tushare/").unwrap_or(path)))?,
        );
    }
    Ok(hashes)
}

fn source_state_sha(root: &Path) -> anyhow::Result<String> {
    let actual = sha256_file(&root.join("_fetch_state.json"))?;
    if actual != SOURCE_STATE_SHA256 {
        anyhow::bail!(
            "Tushare source state hash drifted: expected {SOURCE_STATE_SHA256}, got {actual}"
        );
    }
    Ok(actual)
}

fn source_locators_ohlc() -> BTreeMap<&'static str, &'static str> {
    BTreeMap::from([
        (
            "adj_factor/20240612",
            ".data/tushare/hive/adj_factor/trade_date=20240612/20240612.parquet",
        ),
        (
            "adj_factor/20240613",
            ".data/tushare/hive/adj_factor/trade_date=20240613/20240613.parquet",
        ),
        (
            "adj_factor/20240614",
            ".data/tushare/hive/adj_factor/trade_date=20240614/20240614.parquet",
        ),
        (
            "daily/20240612",
            ".data/tushare/hive/daily/trade_date=20240612/20240612.parquet",
        ),
        (
            "daily/20240613",
            ".data/tushare/hive/daily/trade_date=20240613/20240613.parquet",
        ),
        (
            "daily/20240614",
            ".data/tushare/hive/daily/trade_date=20240614/20240614.parquet",
        ),
        ("fetch_state", ".data/tushare/_fetch_state.json"),
        (
            "stock_basic",
            ".data/tushare/hive/stock_basic/stock_basic.parquet",
        ),
        (
            "trade_cal",
            ".data/tushare/hive/trade_cal/trade_cal.parquet",
        ),
    ])
}

fn source_locators_cs() -> BTreeMap<&'static str, &'static str> {
    BTreeMap::from([
        (
            "daily/20240614",
            ".data/tushare/hive/daily/trade_date=20240614/20240614.parquet",
        ),
        (
            "daily_basic/20240614",
            ".data/tushare/hive/daily_basic/trade_date=20240614/20240614.parquet",
        ),
        ("fetch_state", ".data/tushare/_fetch_state.json"),
        (
            "stock_basic",
            ".data/tushare/hive/stock_basic/stock_basic.parquet",
        ),
        (
            "trade_cal",
            ".data/tushare/hive/trade_cal/trade_cal.parquet",
        ),
    ])
}

fn data_query_daily_ohlc() -> Value {
    obj([
        (
            "calendar",
            json!("CN trade_cal through Data-owned BoundCalendar"),
        ),
        (
            "dataset",
            json!(
                "stock_1d Data DatasetHandle backed by TushareHiveSource daily + adj_factor with vwap derivation"
            ),
        ),
        ("frequency", json!("1d")),
        (
            "instrument_selection",
            json!(
                "exactly the two instrument_axis entries below; Pool::panel sorts by InstrumentId and no implicit symbol expansion is allowed"
            ),
        ),
        ("market", json!("CN")),
        ("output_fields", json!(OHLC_VALUE_FIELDS)),
        ("price_basis", json!("Raw")),
        ("row_range_inclusive", json!(["2024-06-12", "2024-06-14"])),
        ("usage", json!("Research")),
    ])
}

fn data_query_daily_cs() -> Value {
    obj([
        (
            "calendar",
            json!("CN trade_cal through Data-owned BoundCalendar"),
        ),
        ("frequency", json!("1d")),
        (
            "instrument_selection",
            json!(
                "exactly the two instrument_axis entries below; each must be present in the Data-owned real-lake participation member set; no implicit symbol expansion or caller-supplied membership"
            ),
        ),
        ("market", json!("CN")),
        (
            "participation_definition",
            json!({
                "base": "cap_top(4000)",
                "date": "2024-06-14",
                "excludes": [],
                "fingerprint_algorithm": "Data::UniverseOrgan::participation_fingerprint",
                "owner": "Data::UniverseOrgan::participation",
                "selected_instruments_rule": "000002.SZ and 000001.SZ must both occur in the returned member set; otherwise export fails",
            }),
        ),
        ("price_basis", json!("Raw")),
        ("row_range_inclusive", json!(["2024-06-14", "2024-06-14"])),
        (
            "security_scope",
            json!("CnListedSecurityScope::SseSzseBseListedStock"),
        ),
        ("usage", json!("Research")),
    ])
}

fn data_query_vector() -> Value {
    obj([
        (
            "calendar",
            json!("CN trade_cal through Data-owned BoundCalendar"),
        ),
        ("frequency", json!("1d")),
        (
            "instrument_selection",
            json!("exactly the inherited instrument_axis in inherited order"),
        ),
        ("market", json!("CN")),
        ("output_dimension", json!(4)),
        ("output_field", json!("ohlc4")),
        ("price_basis", json!("Raw")),
        ("row_range_inclusive", json!(["2024-06-12", "2024-06-14"])),
        ("source_fields", json!(["open", "high", "low", "close"])),
        ("usage", json!("Research")),
    ])
}

fn artifact_schema_daily_ohlc() -> Value {
    json!({
        "carrier_id_value": "daily-ohlc-v1",
        "cell_order": "field-major, then row-major, then instrument-minor using the axes above",
        "data_query_schema": "#/carrier_schema_vocabulary/data_query_profiles/daily-ohlc-v1",
        "dataset_version_schema": "#/carrier_schema_vocabulary/panel_version",
        "field_order": OHLC_VALUE_FIELDS,
        "instrument_axis_schema": "#/carrier_schema_vocabulary/instrument_axis",
        "lineage": "dataset_version contains the Data-produced PanelVersion fingerprint, source locators, as-of/cutoff identity, field derivation, and source hashes; the exporter rejects absent or additional lineage",
        "missing_cell": "a missing numeric cell is {value_f64_bits:null,missing_reason:<Missing|NotTradable|Zero|NotInUniverse>} with the exact Rust enum spelling",
        "numeric_cell": "a present numeric cell is {value_f64_bits:<exactly 16 lowercase hexadecimal IEEE-754 bits>,missing_reason:null}; decimal JSON numbers and non-finite present values are forbidden",
        "quality_marks": "exactly #/carrier_schema_vocabulary/quality_marks from the Data Panel; an empty array is legal only when Data emits it and Python may not infer, drop, sort, or synthesize marks",
        "row_axis_schema": "#/carrier_schema_vocabulary/row_axis",
        "schema_id": "alfars.expr-authentic-carrier.daily-ohlc.v1",
        "serialization": "UTF-8 JSON with object keys recursively sorted by unsigned ASCII byte order, no insignificant whitespace, one final LF byte, and no unregistered keys",
        "source_map_schema": "#/carrier_schema_vocabulary/source_maps",
        "top_level_keys": ["artifact_schema", "carrier_id", "data_query", "dataset_version", "fields", "instrument_axis", "quality_marks", "row_axis", "source_locators", "source_product_sha256", "source_state_sha256", "values"],
        "values_shape": "values is an object with exactly the nine field_order keys; each value is an array of exactly row_axis.length * instrument_axis.length = 6 cells in cell_order",
    })
}

fn artifact_schema_daily_cs() -> Value {
    json!({
        "carrier_id_value": "daily-cs-v1",
        "cell_order": "field-major, then row-major, then instrument-minor using the axes above",
        "data_query_schema": "#/carrier_schema_vocabulary/data_query_profiles/daily-cs-v1",
        "dataset_version_schema": "#/carrier_schema_vocabulary/panel_version",
        "field_order": CS_FIELDS,
        "instrument_axis_schema": "#/carrier_schema_vocabulary/instrument_axis",
        "lineage": "dataset_version contains the Data-produced PanelVersion fingerprint, source locators, as-of/cutoff identity, and source hashes; the exporter rejects absent or additional lineage",
        "missing_cell": "a missing numeric cell is {value_f64_bits:null,missing_reason:<Missing|NotTradable|Zero|NotInUniverse>} with the exact Rust enum spelling",
        "numeric_cell": "a present numeric cell is {value_f64_bits:<exactly 16 lowercase hexadecimal IEEE-754 bits>,missing_reason:null}; decimal JSON numbers and non-finite present values are forbidden",
        "participation_cell": "one of {state:InUniverse,missing_reason:null} or {state:OutsideParticipation,missing_reason:NotInUniverse}; exact Rust enum spelling",
        "participation_owner": "object with exact keys [base,date,excludes,member_set_sha256,participation_fingerprint,selected_members]; base/date/excludes equal data_query.participation_definition, member_set_sha256 hashes the complete LF-terminated ASCII-sorted returned member set, participation_fingerprint is emitted by Data::UniverseOrgan::participation_fingerprint, and selected_members proves both axis symbols are present",
        "quality_marks": "exactly #/carrier_schema_vocabulary/quality_marks from the Data Panel; an empty array is legal only when Data emits it and Python may not infer, drop, sort, or synthesize marks",
        "row_axis_schema": "#/carrier_schema_vocabulary/row_axis",
        "schema_id": "alfars.expr-authentic-carrier.daily-cs.v1",
        "serialization": "UTF-8 JSON with object keys recursively sorted by unsigned ASCII byte order, no insignificant whitespace, one final LF byte, and no unregistered keys",
        "source_map_schema": "#/carrier_schema_vocabulary/source_maps",
        "top_level_keys": ["artifact_schema", "carrier_id", "data_query", "dataset_version", "fields", "instrument_axis", "participation_owner", "quality_marks", "row_axis", "source_locators", "source_product_sha256", "source_state_sha256", "values"],
        "values_shape": "values is an object with exactly the four field_order keys; each value is an array of exactly row_axis.length * instrument_axis.length = 2 cells in cell_order",
    })
}

fn artifact_schema_vector() -> Value {
    json!({
        "carrier_id_value": "daily-ohlc-vector-v1",
        "cell_order": "row-major, then instrument-minor using the inherited axes",
        "data_query_schema": "#/carrier_schema_vocabulary/data_query_profiles/daily-ohlc-vector-v1",
        "dataset_version_schema": "#/carrier_schema_vocabulary/data_version",
        "instrument_axis_schema": "#/carrier_schema_vocabulary/instrument_axis with inherit_exactly_from resolved before validation",
        "lineage": "source_carrier_sha256 is the independently reviewed non-null SHA-256 of the exact daily-ohlc-v1 artifact; dataset_version and inherited source identities are mandatory and additional or unequal lineage hard-fails",
        "missing_rule": "DEBT-101 remains fail-closed: this carrier exporter rejects production if any selected base open/high/low/close cell is missing, so no vector missing-reason composition is asserted and every frozen carrier vector cell has missing_reason:null",
        "quality_marks": "exact recursive equality with the internally reproduced daily-ohlc-v1 Data Panel marks; an empty array is legal only when Data emits it, and the vector exporter may not infer, drop, sort, or synthesize marks",
        "row_axis_schema": "#/carrier_schema_vocabulary/row_axis with inherit_exactly_from resolved before validation",
        "schema_id": "alfars.expr-authentic-carrier.daily-ohlc-vector.v1",
        "serialization": "UTF-8 JSON with object keys recursively sorted by unsigned ASCII byte order, no insignificant whitespace, one final LF byte, and no unregistered keys",
        "source_map_schema": "#/carrier_schema_vocabulary/source_maps with inherit_exactly_from resolved before validation",
        "top_level_keys": ["artifact_schema", "carrier_id", "data_query", "dataset_version", "dimension", "field_name", "instrument_axis", "quality_marks", "row_axis", "source_carrier_sha256", "source_locators", "source_product_sha256", "source_state_sha256", "values"],
        "values_shape": "values is an array of exactly row_axis.length * instrument_axis.length = 6 vector cells in cell_order",
        "vector_cell": "a present vector cell is {component_f64_bits:[open_bits,high_bits,low_bits,close_bits],missing_reason:null}; component_f64_bits contains exactly four 16-character lowercase hexadecimal binary64 strings copied bit-for-bit from the corresponding admitted base cells",
    })
}

fn canonical_bytes(value: &Value) -> anyhow::Result<Vec<u8>> {
    let mut bytes = serde_json::to_vec(value)?;
    bytes.push(b'\n');
    Ok(bytes)
}

fn obj<const N: usize>(items: [(&str, Value); N]) -> Value {
    let mut map = Map::new();
    for (key, value) in items {
        map.insert(key.to_string(), value);
    }
    Value::Object(map)
}

fn date(year: i32, month: u8, day: u8) -> Date {
    Date::from_civil(year, month, day).expect("valid CR-100 date")
}

fn member_set_sha(members: &BTreeSet<String>) -> String {
    let mut bytes = Vec::new();
    for member in members {
        bytes.extend_from_slice(member.as_bytes());
        bytes.push(b'\n');
    }
    sha256_hex(&bytes)
}

fn sha256_file(path: &Path) -> anyhow::Result<String> {
    let bytes = std::fs::read(path)?;
    Ok(sha256_hex(&bytes))
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hash = Sha256::new();
    hash.update(bytes);
    hash.finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn timestamp_utc(timestamp: Timestamp) -> String {
    let micros = timestamp.micros() as i64;
    chrono::DateTime::<chrono::Utc>::from_timestamp_micros(micros)
        .expect("timestamp in chrono range")
        .format("%Y-%m-%dT%H:%M:%S%.6fZ")
        .to_string()
}

fn timestamp_json(timestamp: Timestamp) -> Value {
    obj([
        ("micros_i64", json!(timestamp.micros().to_string())),
        ("utc", json!(timestamp_utc(timestamp))),
    ])
}
