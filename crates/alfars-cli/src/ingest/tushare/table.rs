//! Table registry — the tushare fetch manifest (port of the retired
//! Python prototype's `TABLES` / `GROUPS` / `HIVE_PARTITION_KEY`,
//! 69951d9:scripts/tushare_fetch.py; reviewed by review-004/005 and
//! subsequently expanded with A-share market data and Shibor).

use serde_json::{Map, Value};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Group {
    Universe,
    Market,
    Fina,
    Events,
    Tradability,
    Margin,
    Index,
    Sellside,
    Macro,
    Etf,
    Commodity,
    Option,
    Cb,
}

impl Group {
    pub fn as_str(self) -> &'static str {
        match self {
            Group::Universe => "universe",
            Group::Market => "market",
            Group::Fina => "fina",
            Group::Events => "events",
            Group::Tradability => "tradability",
            Group::Margin => "margin",
            Group::Index => "index",
            Group::Sellside => "sellside",
            Group::Macro => "macro",
            Group::Etf => "etf",
            Group::Commodity => "commodity",
            Group::Option => "option",
            Group::Cb => "cb",
        }
    }

    pub fn parse(s: &str) -> Option<Group> {
        Some(match s {
            "universe" => Group::Universe,
            "market" => Group::Market,
            "fina" => Group::Fina,
            "events" => Group::Events,
            "tradability" => Group::Tradability,
            "margin" => Group::Margin,
            "index" => Group::Index,
            "sellside" => Group::Sellside,
            "macro" => Group::Macro,
            "etf" => Group::Etf,
            "commodity" => Group::Commodity,
            "option" => Group::Option,
            "cb" => Group::Cb,
            _ => return None,
        })
    }
}

pub const GROUPS: [Group; 13] = [
    Group::Universe,
    Group::Market,
    Group::Fina,
    Group::Events,
    Group::Tradability,
    Group::Margin,
    Group::Index,
    Group::Sellside,
    Group::Macro,
    Group::Etf,
    Group::Commodity,
    Group::Option,
    Group::Cb,
];

/// Asset-class fetch target. Each target includes the shared `trade_cal`
/// calendar plus every table required for that underlying asset class.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssetTarget {
    Stock,
    Etf,
    Commodity,
    Option,
    Cb,
}

impl AssetTarget {
    pub fn as_str(self) -> &'static str {
        match self {
            AssetTarget::Stock => "stock",
            AssetTarget::Etf => "etf",
            AssetTarget::Commodity => "commodity",
            AssetTarget::Option => "option",
            AssetTarget::Cb => "cb",
        }
    }

    pub fn parse(s: &str) -> Option<AssetTarget> {
        Some(match s {
            "stock" => AssetTarget::Stock,
            "etf" => AssetTarget::Etf,
            "commodity" => AssetTarget::Commodity,
            "option" => AssetTarget::Option,
            "cb" => AssetTarget::Cb,
            _ => return None,
        })
    }

    /// Resolve all table names for this asset class in canonical `TABLES` order.
    pub fn tables(self) -> Vec<&'static str> {
        TABLES
            .iter()
            .filter(|t| match self {
                AssetTarget::Stock => matches!(
                    t.group,
                    Group::Universe
                        | Group::Market
                        | Group::Fina
                        | Group::Events
                        | Group::Tradability
                        | Group::Margin
                        | Group::Index
                        | Group::Sellside
                ),
                AssetTarget::Etf => t.name == "trade_cal" || t.group == Group::Etf,
                AssetTarget::Commodity => t.name == "trade_cal" || t.group == Group::Commodity,
                AssetTarget::Option => t.name == "trade_cal" || t.group == Group::Option,
                AssetTarget::Cb => t.name == "trade_cal" || t.group == Group::Cb,
            })
            .map(|t| t.name)
            .collect()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TableKind {
    /// Whole-table single call set -> single file (hive/<t>/<t>.parquet).
    Full,
    /// Per-stock loops; partitioned by end_date/ann_date/ts_code.
    Stock,
    /// Per-trade-date loops; partitioned by trade_date (or ann_date etc.).
    Date,
    /// Per-code loops (index_daily/index_dailybasic); partitioned by trade_date.
    Index,
    /// Industry membership: per-classification checkpoint shards.
    Classify,
    /// index_weight: per-index full history with cap-halving recursion.
    IndexWeight,
    /// report_rc: slow-track daily quota, partitioned by report_date.
    Sellside,
}

/// A single API call's parameters (full tables). `params` is a const
/// slice; runtime clones happen in `full_calls`.
#[derive(Debug, Clone, PartialEq)]
pub struct Call {
    pub params: &'static [(&'static str, CallValue)],
    pub fields: Option<&'static str>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum CallValue {
    Str(&'static str),
    Int(i64),
    /// Replaced with the current date in YYYYMMDD form.
    Today,
}

macro_rules! call1 {
    ($n:expr, $v:expr $(,)?) => {
        Call {
            params: &[($n, $v)],
            fields: None,
        }
    };
}

macro_rules! call0 {
    () => {
        Call {
            params: &[],
            fields: None,
        }
    };
}

macro_rules! call2 {
    ($a:expr, $b:expr $(,)?) => {
        Call {
            params: &[$a, $b],
            fields: None,
        }
    };
}

macro_rules! call3 {
    ($a:expr, $b:expr, $c:expr $(,)?) => {
        Call {
            params: &[$a, $b, $c],
            fields: None,
        }
    };
}

#[derive(Debug, Clone, Copy)]
pub struct TableSpec {
    pub name: &'static str,
    pub group: Group,
    pub kind: TableKind,
    /// Page size for offset/limit pagination.
    pub page: Option<usize>,
    /// Row-count cap guard: a result of exactly `cap` rows is treated as
    /// possibly-truncated and not written.
    pub cap: Option<usize>,
    /// Date-kind start / end (YYYYMMDD).
    pub start: Option<&'static str>,
    pub end: Option<&'static str>,
    /// Parameter name carrying the date unit for date-kind tables.
    pub date_param: Option<&'static str>,
    /// Fixed unit list (index_daily/index_dailybasic codes).
    pub codes: Option<&'static [&'static str]>,
    /// Hive partition key (None = single-file or state-only).
    pub partition_key: Option<&'static str>,
    /// Per-table rate limit override (seconds between calls).
    pub min_interval: Option<f64>,
    /// Full-table call list.
    pub calls: &'static [Call],
}

impl TableSpec {
    /// Keep historical taxonomy products separate while using TuShare's API.
    pub fn api_name(&self) -> &'static str {
        match self.name {
            "index_classify_sw2014" => "index_classify",
            name => name,
        }
    }
}

macro_rules! sw2014_call {
    ($level:literal) => {
        Call {
            params: &[
                ("level", CallValue::Str($level)),
                ("src", CallValue::Str("SW2014")),
            ],
            fields: Some("index_code,industry_name,parent_code,level,industry_code,is_pub,src"),
        }
    };
}

const fn full_spec(name: &'static str, page: usize, calls: &'static [Call]) -> TableSpec {
    full_group_spec(name, Group::Universe, page, calls)
}

const fn full_group_spec(
    name: &'static str,
    group: Group,
    page: usize,
    calls: &'static [Call],
) -> TableSpec {
    TableSpec {
        name,
        group,
        kind: TableKind::Full,
        page: Some(page),
        cap: None,
        start: None,
        end: None,
        date_param: None,
        codes: None,
        partition_key: None,
        min_interval: None,
        calls,
    }
}

const fn stock_spec(
    name: &'static str,
    group: Group,
    page: Option<usize>,
    cap: Option<usize>,
) -> TableSpec {
    TableSpec {
        name,
        group,
        kind: TableKind::Stock,
        page,
        cap,
        start: None,
        end: None,
        date_param: None,
        codes: None,
        partition_key: None,
        min_interval: None,
        calls: &[],
    }
}

/// CR-201 §3.1/§3.5: consolidated statement report types fetched for
/// `income`/`balancesheet`/`cashflow`. Types 6–12 (parent-only) are not
/// fetched in v1. Types 1/4/5 are the cumulative classes; 2/3 are
/// single-quarter rows retained for cross-check only.
pub const STATEMENT_REPORT_TYPES: [i64; 5] = [1, 2, 3, 4, 5];

/// Stock-family tables whose fetch scope is one call per consolidated report
/// type. Every other stock table keeps the single `ts_code` call.
pub fn is_statement_table(name: &str) -> bool {
    matches!(name, "income" | "balancesheet" | "cashflow")
}

pub fn statement_report_types() -> &'static [i64] {
    &STATEMENT_REPORT_TYPES
}

/// Parameter sets for one stock unit. Statement tables issue one call per
/// `report_type` in declaration order; every other stock table (including
/// `fina_indicator`) keeps exactly one `ts_code`-only call.
pub fn stock_calls(name: &str, ts_code: &str) -> Vec<Map<String, Value>> {
    let mut base = Map::new();
    base.insert("ts_code".to_string(), Value::String(ts_code.to_string()));
    if !is_statement_table(name) {
        return vec![base];
    }
    statement_report_types()
        .iter()
        .map(|report_type| {
            let mut params = base.clone();
            params.insert(
                "report_type".to_string(),
                Value::String(report_type.to_string()),
            );
            params
        })
        .collect()
}

const fn date_spec(
    name: &'static str,
    group: Group,
    date_param: &'static str,
    start: &'static str,
    page: Option<usize>,
    end: Option<&'static str>,
) -> TableSpec {
    TableSpec {
        name,
        group,
        kind: TableKind::Date,
        page,
        cap: None,
        start: Some(start),
        end,
        date_param: Some(date_param),
        codes: None,
        partition_key: None,
        min_interval: None,
        calls: &[],
    }
}

/// Whole-market daily cross-sections. All three official endpoints accept
/// `trade_date`; 6000 is the documented per-call ceiling, so pagination and
/// the client's duplicate-page truncation guard stay enabled.
const fn market_date_spec(name: &'static str, start: &'static str) -> TableSpec {
    TableSpec {
        name,
        group: Group::Market,
        kind: TableKind::Date,
        page: Some(6000),
        cap: None,
        start: Some(start),
        end: None,
        date_param: Some("trade_date"),
        codes: None,
        partition_key: Some("trade_date"),
        min_interval: None,
        calls: &[],
    }
}

pub const TABLES: &[TableSpec] = &[
    // universe (full)
    full_spec(
        "stock_basic",
        5000,
        &[call1!("list_status", CallValue::Str("L"))],
    ),
    full_spec(
        "trade_cal",
        5000,
        &[
            call3!(
                ("exchange", CallValue::Str("SSE")),
                ("start_date", CallValue::Str("19901219")),
                ("end_date", CallValue::Today),
            ),
            call3!(
                ("exchange", CallValue::Str("SZSE")),
                ("start_date", CallValue::Str("19901219")),
                ("end_date", CallValue::Today),
            ),
        ],
    ),
    full_spec(
        "new_share",
        2000,
        &[call2!(
            ("start_date", CallValue::Str("19900101")),
            ("end_date", CallValue::Today),
        )],
    ),
    full_spec("index_basic", 8000, &[call0!()]),
    full_spec(
        "index_classify",
        2000,
        &[
            call2!(
                ("level", CallValue::Str("L1")),
                ("src", CallValue::Str("SW2021"))
            ),
            call2!(
                ("level", CallValue::Str("L2")),
                ("src", CallValue::Str("SW2021"))
            ),
            call2!(
                ("level", CallValue::Str("L3")),
                ("src", CallValue::Str("SW2021"))
            ),
        ],
    ),
    full_spec(
        "index_classify_sw2014",
        2000,
        &[sw2014_call!("L1"), sw2014_call!("L2"), sw2014_call!("L3")],
    ),
    full_spec("bse_mapping", 1000, &[call0!()]),
    // A-share daily market data (whole-market cross-section by trade date).
    market_date_spec("daily", "19901219"),
    market_date_spec("adj_factor", "19901219"),
    market_date_spec("daily_basic", "19901219"),
    market_date_spec("moneyflow", "20100101"),
    // fundamentals (by stock)
    stock_spec("income", Group::Fina, None, None),
    stock_spec("balancesheet", Group::Fina, None, None),
    stock_spec("cashflow", Group::Fina, None, None),
    stock_spec("forecast", Group::Fina, None, None),
    stock_spec("express", Group::Fina, None, None),
    stock_spec("dividend", Group::Fina, None, None),
    stock_spec("fina_audit", Group::Fina, None, None),
    stock_spec("disclosure_date", Group::Fina, None, None),
    stock_spec("fina_indicator", Group::Fina, Some(100), None),
    stock_spec("fina_mainbz", Group::Fina, Some(100), None),
    // events (by stock)
    stock_spec("namechange", Group::Events, None, None),
    stock_spec("stock_company", Group::Events, None, None),
    stock_spec("stk_managers", Group::Events, None, None),
    stock_spec("top10_holders", Group::Events, None, None),
    stock_spec("top10_floatholders", Group::Events, None, None),
    stock_spec("share_float", Group::Events, None, None),
    stock_spec("stk_holdertrade", Group::Events, None, None),
    stock_spec("stk_holdernumber", Group::Events, None, None),
    stock_spec("pledge_stat", Group::Events, Some(1000), None),
    stock_spec("pledge_detail", Group::Events, None, Some(1500)),
    // events (by date)
    date_spec(
        "repurchase",
        Group::Events,
        "ann_date",
        "20110101",
        None,
        None,
    ),
    date_spec(
        "block_trade",
        Group::Events,
        "trade_date",
        "20030101",
        Some(1000),
        None,
    ),
    date_spec(
        "top_list",
        Group::Events,
        "trade_date",
        "20050101",
        None,
        None,
    ),
    date_spec(
        "top_inst",
        Group::Events,
        "trade_date",
        "20130101",
        Some(5000),
        None,
    ),
    // tradability / connect (by date)
    TableSpec {
        cap: Some(5000),
        ..date_spec(
            "suspend_d",
            Group::Tradability,
            "trade_date",
            "20000103",
            None,
            None,
        )
    },
    date_spec(
        "stk_limit",
        Group::Tradability,
        "trade_date",
        "20070101",
        Some(5000),
        None,
    ),
    date_spec(
        "stock_st",
        Group::Tradability,
        "trade_date",
        "20160101",
        None,
        None,
    ),
    // cr-061: ST risk-warning board (per-stock event log — pub/imp dates +
    // st_type with 实施/叠加/撤销 semantics; 6000 credits, doc_id=423).
    // Third ST authority for the namechange×stock_st cross-validation.
    // cap=1000 = the documented per-call limit, used as the truncation
    // sentinel (observed max per-symbol rows: 16).
    stock_spec("st", Group::Tradability, None, Some(1000)),
    date_spec(
        "limit_list_d",
        Group::Tradability,
        "trade_date",
        "20200101",
        Some(2500),
        None,
    ),
    date_spec(
        "hsgt_top10",
        Group::Tradability,
        "trade_date",
        "20141117",
        None,
        None,
    ),
    date_spec(
        "ggt_top10",
        Group::Tradability,
        "trade_date",
        "20141117",
        None,
        None,
    ),
    date_spec(
        "hk_hold",
        Group::Tradability,
        "trade_date",
        "20141117",
        Some(3000),
        None,
    ),
    // margin (by date)
    date_spec(
        "margin",
        Group::Margin,
        "trade_date",
        "20100101",
        None,
        None,
    ),
    date_spec(
        "margin_detail",
        Group::Margin,
        "trade_date",
        "20100101",
        None,
        None,
    ),
    date_spec(
        "margin_secs",
        Group::Margin,
        "trade_date",
        "20100101",
        None,
        None,
    ),
    // index / industry
    TableSpec {
        name: "index_weight",
        group: Group::Index,
        kind: TableKind::IndexWeight,
        page: None,
        cap: None,
        start: None,
        end: None,
        date_param: None,
        codes: None,
        partition_key: Some("trade_date"),
        min_interval: None,
        calls: &[],
    },
    TableSpec {
        name: "index_member_all",
        group: Group::Index,
        kind: TableKind::Classify,
        page: None,
        cap: None,
        start: None,
        end: None,
        date_param: None,
        codes: None,
        partition_key: None,
        min_interval: None,
        calls: &[],
    },
    TableSpec {
        name: "index_member",
        group: Group::Index,
        kind: TableKind::Classify,
        page: Some(2000),
        cap: None,
        start: None,
        end: None,
        date_param: None,
        codes: None,
        partition_key: None,
        min_interval: None,
        calls: &[],
    },
    TableSpec {
        name: "index_daily",
        group: Group::Index,
        kind: TableKind::Index,
        page: Some(2500),
        cap: None,
        start: None,
        end: None,
        date_param: None,
        codes: Some(&["000300.SH"]),
        partition_key: Some("trade_date"),
        min_interval: None,
        calls: &[],
    },
    TableSpec {
        name: "index_dailybasic",
        group: Group::Index,
        kind: TableKind::Index,
        page: Some(2500),
        cap: None,
        start: None,
        end: None,
        date_param: None,
        codes: Some(&[
            "000001.SH",
            "399001.SZ",
            "000016.SH",
            "000905.SH",
            "399005.SZ",
            "399006.SZ",
        ]),
        partition_key: Some("trade_date"),
        min_interval: None,
        calls: &[],
    },
    // sell-side (slow track)
    TableSpec {
        name: "report_rc",
        group: Group::Sellside,
        kind: TableKind::Sellside,
        page: Some(3000),
        cap: None,
        start: Some("20100101"),
        end: None,
        date_param: Some("report_date"),
        codes: None,
        partition_key: Some("report_date"),
        // Server-side hard cap is 300 calls/min (rate-limit error message);
        // 0.21s ≈ 286/min leaves ~5% headroom under it.
        min_interval: Some(0.21),
        calls: &[],
    },
    // Domestic money-market rates. Fetching the complete range is only a few
    // paginated calls and deliberately rescans history for source revisions.
    full_group_spec(
        "shibor",
        Group::Macro,
        2000,
        &[call2!(
            ("start_date", CallValue::Str("20060101")),
            ("end_date", CallValue::Today),
        )],
    ),
    // Exchange-traded funds (ETFs / LOFs; 8000-pt TuShare scope).
    full_group_spec(
        "fund_basic",
        Group::Etf,
        5000,
        &[
            call2!(
                ("market", CallValue::Str("E")),
                ("status", CallValue::Str("L")),
            ),
            call2!(
                ("market", CallValue::Str("E")),
                ("status", CallValue::Str("D")),
            ),
            call2!(
                ("market", CallValue::Str("E")),
                ("status", CallValue::Str("I")),
            ),
        ],
    ),
    full_group_spec(
        "etf_basic",
        Group::Etf,
        5000,
        &[
            call1!("list_status", CallValue::Str("L")),
            call1!("list_status", CallValue::Str("D")),
            call1!("list_status", CallValue::Str("P")),
        ],
    ),
    TableSpec {
        name: "fund_daily",
        group: Group::Etf,
        kind: TableKind::Date,
        page: Some(2000),
        cap: None,
        start: Some("20050223"),
        end: None,
        date_param: Some("trade_date"),
        codes: None,
        partition_key: Some("trade_date"),
        min_interval: None,
        calls: &[],
    },
    TableSpec {
        name: "fund_adj",
        group: Group::Etf,
        kind: TableKind::Date,
        page: Some(2000),
        cap: None,
        start: Some("20050223"),
        end: None,
        date_param: Some("trade_date"),
        codes: None,
        partition_key: Some("trade_date"),
        min_interval: None,
        calls: &[],
    },
    TableSpec {
        name: "fund_share",
        group: Group::Etf,
        kind: TableKind::Date,
        page: Some(2000),
        cap: None,
        start: Some("20050223"),
        end: None,
        date_param: Some("trade_date"),
        codes: None,
        partition_key: Some("trade_date"),
        min_interval: None,
        calls: &[],
    },
    TableSpec {
        name: "fund_nav",
        group: Group::Etf,
        kind: TableKind::Date,
        page: Some(2000),
        cap: None,
        start: Some("20010921"),
        end: None,
        date_param: Some("nav_date"),
        codes: None,
        partition_key: Some("nav_date"),
        min_interval: None,
        calls: &[],
    },
    TableSpec {
        name: "fund_portfolio",
        group: Group::Etf,
        kind: TableKind::Date,
        page: Some(2000),
        cap: None,
        start: Some("20010930"),
        end: None,
        date_param: Some("ann_date"),
        codes: None,
        partition_key: Some("ann_date"),
        min_interval: None,
        calls: &[],
    },
    TableSpec {
        name: "fund_div",
        group: Group::Etf,
        kind: TableKind::Date,
        page: Some(2000),
        cap: None,
        start: Some("20010921"),
        end: None,
        date_param: Some("ann_date"),
        codes: None,
        partition_key: Some("ann_date"),
        min_interval: None,
        calls: &[],
    },
    // Commodity & financial futures + SGE spot (CN onshore exchanges).
    full_group_spec(
        "fut_basic",
        Group::Commodity,
        2000,
        &[
            call1!("exchange", CallValue::Str("CFFEX")),
            call1!("exchange", CallValue::Str("DCE")),
            call1!("exchange", CallValue::Str("CZCE")),
            call1!("exchange", CallValue::Str("SHFE")),
            call1!("exchange", CallValue::Str("INE")),
            call1!("exchange", CallValue::Str("GFEX")),
        ],
    ),
    TableSpec {
        name: "fut_daily",
        group: Group::Commodity,
        kind: TableKind::Date,
        page: Some(2000),
        cap: None,
        start: Some("20050104"),
        end: None,
        date_param: Some("trade_date"),
        codes: None,
        partition_key: Some("trade_date"),
        min_interval: None,
        calls: &[],
    },
    TableSpec {
        name: "fut_mapping",
        group: Group::Commodity,
        kind: TableKind::Date,
        page: Some(2000),
        cap: None,
        start: Some("20050104"),
        end: None,
        date_param: Some("trade_date"),
        codes: None,
        partition_key: Some("trade_date"),
        min_interval: None,
        calls: &[],
    },
    TableSpec {
        name: "fut_settle",
        group: Group::Commodity,
        kind: TableKind::Date,
        page: Some(2000),
        cap: None,
        start: Some("20120104"),
        end: None,
        date_param: Some("trade_date"),
        codes: None,
        partition_key: Some("trade_date"),
        min_interval: None,
        calls: &[],
    },
    TableSpec {
        name: "fut_holding",
        group: Group::Commodity,
        kind: TableKind::Date,
        page: Some(2000),
        cap: None,
        start: Some("20050104"),
        end: None,
        date_param: Some("trade_date"),
        codes: None,
        partition_key: Some("trade_date"),
        min_interval: None,
        calls: &[],
    },
    TableSpec {
        name: "fut_wsr",
        group: Group::Commodity,
        kind: TableKind::Date,
        page: Some(2000),
        cap: None,
        start: Some("20060101"),
        end: None,
        date_param: Some("trade_date"),
        codes: None,
        partition_key: Some("trade_date"),
        min_interval: None,
        calls: &[],
    },
    TableSpec {
        name: "ft_limit",
        group: Group::Commodity,
        kind: TableKind::Date,
        page: Some(2000),
        cap: None,
        start: Some("20050104"),
        end: None,
        date_param: Some("trade_date"),
        codes: None,
        partition_key: Some("trade_date"),
        min_interval: None,
        calls: &[],
    },
    full_group_spec("sge_basic", Group::Commodity, 2000, &[call0!()]),
    TableSpec {
        name: "sge_daily",
        group: Group::Commodity,
        kind: TableKind::Date,
        page: Some(2000),
        cap: None,
        start: Some("20021030"),
        end: None,
        date_param: Some("trade_date"),
        codes: None,
        partition_key: Some("trade_date"),
        min_interval: None,
        calls: &[],
    },
    // Exchange-traded options (ETF, index, and commodity options).
    full_group_spec(
        "opt_basic",
        Group::Option,
        5000,
        &[
            call1!("exchange", CallValue::Str("SSE")),
            call1!("exchange", CallValue::Str("SZSE")),
            call1!("exchange", CallValue::Str("CFFEX")),
            call1!("exchange", CallValue::Str("DCE")),
            call1!("exchange", CallValue::Str("CZCE")),
            call1!("exchange", CallValue::Str("SHFE")),
            call1!("exchange", CallValue::Str("INE")),
            call1!("exchange", CallValue::Str("GFEX")),
        ],
    ),
    TableSpec {
        name: "opt_daily",
        group: Group::Option,
        kind: TableKind::Date,
        page: Some(2000),
        cap: None,
        start: Some("20150209"),
        end: None,
        date_param: Some("trade_date"),
        codes: None,
        partition_key: Some("trade_date"),
        min_interval: None,
        calls: &[],
    },
    // Convertible bonds (AF-079/AF-080): canonical Tushare Pro CB family.
    full_group_spec("cb_basic", Group::Cb, 2000, &[call0!()]),
    full_group_spec("cb_issue", Group::Cb, 2000, &[call0!()]),
    TableSpec {
        name: "cb_daily",
        group: Group::Cb,
        kind: TableKind::Date,
        page: Some(2000),
        cap: None,
        start: Some("20180101"),
        end: None,
        date_param: Some("trade_date"),
        codes: None,
        partition_key: Some("trade_date"),
        min_interval: None,
        calls: &[],
    },
    full_group_spec("cb_call", Group::Cb, 2000, &[call0!()]),
    full_group_spec("cb_price_chg", Group::Cb, 2000, &[call0!()]),
    full_group_spec("cb_rate", Group::Cb, 2000, &[call0!()]),
    full_group_spec("cb_share", Group::Cb, 2000, &[call0!()]),
];

/// Index codes a research lake needs first: the `cr-061` named-universe bases
/// (`hs300` / `zz500` / `zz1000` / `sz50`, see `data/universe.rs`
/// `BASE_ALIASES`) plus the broad-market, board and size/style benchmarks a
/// stock-research notebook opens first.
///
/// `run_index_weight` fetches these before the remaining `index_basic` rows:
/// a fresh lake then becomes universe/factor readable after minutes instead
/// of after the whole index catalog (12.6k codes, hours). This is an ordering
/// decision only — every `index_basic` row is still fetched, and an already
/// completed checkpoint is skipped by the same predicate as before.
pub const PRIORITY_INDEX_CODES: &[&str] = &[
    // named universe bases (cr-061 BASE_ALIASES)
    "000300.SH",
    "000905.SH",
    "000852.SH",
    "000016.SH",
    // broad-market / board benchmarks
    "000001.SH",
    "399001.SZ",
    "399006.SZ",
    "000688.SH",
    "899050.BJ",
    // CSI families and size/style indices commonly used as benchmarks
    "000906.SH",
    "000985.CSI",
    "000922.CSI",
    "000510.SH",
    "399303.SZ",
    "399330.SZ",
    "399673.SZ",
    "000010.SH",
    "399005.SZ",
];

/// Front-load [`PRIORITY_INDEX_CODES`], keep every remaining code in its
/// original `index_basic` order, and drop neither: a priority code absent
/// from `codes` is skipped, and a duplicate input code appears once (its
/// first occurrence wins, so a priority code cannot be displaced by a later
/// duplicate).
pub fn prioritized_index_codes(codes: &[String]) -> Vec<String> {
    let mut seen: std::collections::HashSet<&str> =
        std::collections::HashSet::with_capacity(codes.len());
    let mut ordered = Vec::with_capacity(codes.len());
    for priority in PRIORITY_INDEX_CODES {
        if codes.iter().any(|code| code == priority) && seen.insert(*priority) {
            ordered.push((*priority).to_string());
        }
    }
    for code in codes {
        if seen.insert(code.as_str()) {
            ordered.push(code.clone());
        }
    }
    ordered
}

pub fn lookup(name: &str) -> Option<&'static TableSpec> {
    TABLES.iter().find(|t| t.name == name)
}

/// Partition key per design 08 v5.2 §4 (Python `HIVE_PARTITION_KEY`):
/// explicit key from the registry, plus the stock-family fallbacks.
pub fn partition_key(name: &str) -> Option<&'static str> {
    // Targeted historical listing snapshots do not join bulk-fetch groups.
    if name == "bak_basic" {
        return Some("trade_date");
    }
    let spec = lookup(name)?;
    if let Some(k) = spec.partition_key {
        return Some(k);
    }
    Some(match name {
        "top_list" | "top_inst" | "limit_list_d" | "stk_limit" | "suspend_d" | "stock_st"
        | "hsgt_top10" | "ggt_top10" | "hk_hold" | "margin" | "margin_detail" | "margin_secs"
        | "block_trade" | "daily" | "adj_factor" | "daily_basic" => "trade_date",
        "repurchase" | "forecast" | "express" | "disclosure_date" | "dividend"
        | "top10_holders" | "top10_floatholders" | "share_float" | "stk_holdertrade"
        | "stk_holdernumber" | "pledge_stat" | "pledge_detail" | "stk_managers" | "namechange" => {
            "ann_date"
        }
        // cr-061: ST risk-warning events partition by the IMPLEMENTATION
        // date (the effective timeline the cross-validation reads; pub_date
        // is the announcement). Required — the stock-table hive monthly
        // refresh hard-errors without a key (hive.rs "partition key
        // pending").
        "st" => "imp_date",
        "income" | "balancesheet" | "cashflow" | "fina_indicator" | "fina_audit"
        | "fina_mainbz" => "end_date",
        "stock_company" => "ts_code",
        _ => return None,
    })
}

/// Resolve full-table calls with today substitution. `stock_basic` expands
/// its L/D/P list_status loop with the reviewed field list. Returns
/// `(params, optional fields)` pairs ready for the client.
pub fn full_calls(
    spec: &TableSpec,
    today: &str,
) -> Vec<(Map<String, Value>, Option<&'static str>)> {
    if spec.name == "stock_basic" {
        return ["L", "D", "P"]
            .iter()
            .map(|s| {
                let mut m = Map::new();
                m.insert("list_status".to_string(), Value::String((*s).to_string()));
                (
                    m,
                    Some(
                        "ts_code,symbol,name,area,industry,cnspell,market,exchange,\
                         list_status,delist_date,list_date,act_name,act_ent_type,is_hs",
                    ),
                )
            })
            .collect();
    }
    spec.calls
        .iter()
        .map(|c| {
            let mut m = Map::new();
            for (k, v) in c.params {
                m.insert(
                    (*k).to_string(),
                    match v {
                        CallValue::Str(s) => Value::String((*s).to_string()),
                        CallValue::Int(i) => Value::Number((*i).into()),
                        CallValue::Today => Value::String(today.to_string()),
                    },
                );
            }
            (m, c.fields)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prioritized_index_codes_front_loads_benchmarks_without_losing_rows() {
        let codes: Vec<String> = [
            "399999.SZ",
            "899050.BJ",
            "000300.SH",
            "399999.SZ",
            "000001.SH",
            "000300.SH",
        ]
        .iter()
        .map(|code| code.to_string())
        .collect();
        let ordered = prioritized_index_codes(&codes);
        // Priority order, duplicates collapsed, non-priority tail preserved.
        assert_eq!(ordered.len(), 4);
        assert_eq!(ordered[0], "000300.SH");
        assert_eq!(ordered[1], "000001.SH");
        assert_eq!(ordered[2], "899050.BJ");
        assert_eq!(ordered[3], "399999.SZ");
        // A priority code absent from index_basic is simply skipped.
        assert!(!ordered.iter().any(|code| code == "000905.SH"));
    }

    #[test]
    fn tushare_sw2014_manifest() {
        let all = crate::ingest::tushare::fetch::resolve_names("all").unwrap();
        assert_eq!(all.len(), 74);
        assert!(all.contains(&"index_member") && all.contains(&"index_classify_sw2014"));
        assert_eq!(
            all.iter()
                .map(|name| lookup(name).unwrap().api_name())
                .collect::<std::collections::BTreeSet<_>>()
                .len(),
            73
        );
        let spec = lookup("index_classify_sw2014").unwrap();
        assert_eq!(spec.api_name(), "index_classify");
        assert_eq!(spec.kind, TableKind::Full);
        let calls = full_calls(spec, "20261001");
        assert_eq!(calls.len(), 3);
        for ((params, fields), level) in calls.iter().zip(["L1", "L2", "L3"]) {
            assert_eq!(params["src"], "SW2014");
            assert_eq!(params["level"], level);
            assert!(fields.unwrap().split(',').any(|column| column == "src"));
        }
        let member = lookup("index_member").unwrap();
        assert_eq!(member.api_name(), "index_member");
        assert_eq!(member.kind, TableKind::Classify);
        assert_eq!(member.page, Some(2000));
        for (params, _) in full_calls(lookup("index_classify").unwrap(), "20261001") {
            assert_eq!(params["src"], "SW2021");
        }
    }

    #[test]
    fn tushare_table_registry_scope_counts() {
        // Reviewed 45-table scope plus core A-share daily/adjustment
        // expansion (2026-08-14), Shibor (2026-08-15), CR-113 CSI 300,
        // CR-144 SW2014, multi-asset ETF/commodity/option tables,
        // v0.9.0 AF-079/AF-080 CB + moneyflow tables, and v0.10.0 AF-088
        // fut_holding/fut_wsr/fund_nav/fund_portfolio/fund_div tables.
        assert_eq!(TABLES.len(), 79);
        let mut seen = std::collections::HashSet::new();
        for t in TABLES {
            assert!(seen.insert(t.name), "duplicate table {}", t.name);
        }
        assert_eq!(GROUPS.len(), 13);
        let universe = TABLES.iter().filter(|t| t.group == Group::Universe).count();
        let market = TABLES.iter().filter(|t| t.group == Group::Market).count();
        let fina = TABLES.iter().filter(|t| t.group == Group::Fina).count();
        let macro_tables = TABLES.iter().filter(|t| t.group == Group::Macro).count();
        let etf_tables = TABLES.iter().filter(|t| t.group == Group::Etf).count();
        let commodity_tables = TABLES
            .iter()
            .filter(|t| t.group == Group::Commodity)
            .count();
        let option_tables = TABLES.iter().filter(|t| t.group == Group::Option).count();
        let cb_tables = TABLES.iter().filter(|t| t.group == Group::Cb).count();
        assert_eq!(universe, 7);
        assert_eq!(market, 4);
        assert_eq!(fina, 10);
        assert_eq!(macro_tables, 1);
        assert_eq!(etf_tables, 8);
        assert_eq!(commodity_tables, 9);
        assert_eq!(option_tables, 2);
        assert_eq!(cb_tables, 7);
        let benchmark = lookup("index_daily").unwrap();
        assert_eq!(benchmark.group, Group::Index);
        assert_eq!(benchmark.kind, TableKind::Index);
        assert_eq!(benchmark.codes, Some(&["000300.SH"][..]));
        assert_eq!(benchmark.page, Some(2500));
        assert_eq!(benchmark.partition_key, Some("trade_date"));
    }

    #[test]
    fn tushare_partition_key_matches_design() {
        assert_eq!(partition_key("top_list"), Some("trade_date"));
        assert_eq!(partition_key("daily"), Some("trade_date"));
        assert_eq!(partition_key("adj_factor"), Some("trade_date"));
        assert_eq!(partition_key("daily_basic"), Some("trade_date"));
        assert_eq!(partition_key("income"), Some("end_date"));
        assert_eq!(partition_key("dividend"), Some("ann_date"));
        assert_eq!(partition_key("stock_company"), Some("ts_code"));
        assert_eq!(partition_key("report_rc"), Some("report_date"));
        assert_eq!(partition_key("index_weight"), Some("trade_date"));
        assert_eq!(partition_key("index_daily"), Some("trade_date"));
        assert_eq!(partition_key("index_member_all"), None);
        assert_eq!(partition_key("shibor"), None);
    }

    #[test]
    fn tushare_statement_fetch_scope_uses_consolidated_report_types() {
        assert_eq!(statement_report_types(), &[1, 2, 3, 4, 5]);
        let mut statement_tables: Vec<&str> = TABLES
            .iter()
            .filter(|spec| is_statement_table(spec.name))
            .map(|spec| spec.name)
            .collect();
        statement_tables.sort_unstable();
        assert_eq!(statement_tables, vec!["balancesheet", "cashflow", "income"]);
        for name in ["income", "balancesheet", "cashflow"] {
            assert!(is_statement_table(name));
            let calls = stock_calls(name, "000001.SZ");
            assert_eq!(calls.len(), 5, "{name}: one call per report type");
            for (call, report_type) in calls.iter().zip(1..=5) {
                assert_eq!(call.len(), 2, "{name}: ts_code + report_type only");
                assert_eq!(
                    call.get("ts_code"),
                    Some(&Value::String("000001.SZ".to_string())),
                    "{name}: ts_code preserved"
                );
                assert_eq!(
                    call.get("report_type"),
                    Some(&Value::String(report_type.to_string())),
                    "{name}: report_type must be {report_type}"
                );
            }
        }
    }

    #[test]
    fn tushare_default_stock_tables_do_not_send_report_type() {
        for name in [
            "fina_indicator",
            "forecast",
            "express",
            "dividend",
            "fina_audit",
            "disclosure_date",
            "fina_mainbz",
            "namechange",
            "top10_holders",
            "stk_holdernumber",
        ] {
            assert!(!is_statement_table(name), "{name} is not a statement table");
            let calls = stock_calls(name, "000001.SZ");
            assert_eq!(calls.len(), 1, "{name}: single default call");
            assert_eq!(calls[0].len(), 1, "{name}: only ts_code");
            assert_eq!(
                calls[0].get("ts_code"),
                Some(&Value::String("000001.SZ".to_string()))
            );
            assert!(
                !calls[0].contains_key("report_type"),
                "{name} must not send report_type"
            );
        }
    }

    #[test]
    fn tushare_report_rc_rate_limit_matches_server_cap() {
        // Server hard cap is 300 calls/min (rate-limit error text); the spec
        // must pace below it so full re-fetches do not burn 61s penalties.
        let interval = lookup("report_rc").unwrap().min_interval.unwrap();
        assert!(interval >= 0.2, "interval {interval} exceeds 300 calls/min");
    }

    #[test]
    fn tushare_market_specs_follow_official_daily_contracts() {
        for name in ["daily", "adj_factor", "daily_basic"] {
            let spec = lookup(name).unwrap();
            assert_eq!(spec.group, Group::Market);
            assert_eq!(spec.kind, TableKind::Date);
            assert_eq!(spec.date_param, Some("trade_date"));
            assert_eq!(spec.partition_key, Some("trade_date"));
            assert_eq!(spec.page, Some(6000));
        }
        assert_eq!(lookup("daily").unwrap().start, Some("19901219"));
        assert_eq!(lookup("adj_factor").unwrap().start, Some("19901219"));
        assert_eq!(lookup("daily_basic").unwrap().start, Some("19901219"));
    }

    #[test]
    fn tushare_shibor_spec_preserves_source_rates() {
        let spec = lookup("shibor").unwrap();
        assert_eq!(spec.group, Group::Macro);
        assert_eq!(spec.kind, TableKind::Full);
        assert_eq!(spec.page, Some(2000));
        assert_eq!(spec.partition_key, None);
        let calls = full_calls(spec, "20260815");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0["start_date"], "20060101");
        assert_eq!(calls[0].0["end_date"], "20260815");
        assert!(calls[0].1.is_none());
    }

    #[test]
    fn tushare_full_calls_substitute_today() {
        let spec = lookup("trade_cal").unwrap();
        let calls = full_calls(spec, "20260814");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].0.len(), 3);
        assert_eq!(calls[0].0["exchange"], "SSE");
        assert_eq!(calls[1].0["exchange"], "SZSE");
        assert_eq!(
            calls[0].0.get("end_date"),
            Some(&Value::String("20260814".into()))
        );
        let sb = full_calls(lookup("stock_basic").unwrap(), "20260814");
        assert_eq!(sb.len(), 3);
        assert_eq!(sb[0].0.get("list_status"), Some(&Value::String("L".into())));
    }

    /// Regression anchor: legacy full tables retain parity with the retired
    /// Python prototype (69951d9:scripts/tushare_fetch.py); Rust-native
    /// additions are explicitly appended. Every Full-family table must have
    /// an audited call set.
    /// `index_basic`/`bse_mapping` = one empty-param call (`dict()`);
    /// `index_classify` carries `src="SW2021"`.
    const FULL_CALL_MANIFEST: &[(&str, &[&[&str]])] = &[
        (
            "stock_basic",
            &[&["list_status"], &["list_status"], &["list_status"]],
        ),
        (
            "trade_cal",
            &[
                &["exchange", "start_date", "end_date"],
                &["exchange", "start_date", "end_date"],
            ],
        ),
        ("new_share", &[&["start_date", "end_date"]]),
        ("index_basic", &[&[]]),
        (
            "index_classify",
            &[&["level", "src"], &["level", "src"], &["level", "src"]],
        ),
        ("bse_mapping", &[&[]]),
        ("shibor", &[&["start_date", "end_date"]]),
        (
            "index_classify_sw2014",
            &[&["level", "src"], &["level", "src"], &["level", "src"]],
        ),
        (
            "fund_basic",
            &[
                &["market", "status"],
                &["market", "status"],
                &["market", "status"],
            ],
        ),
        (
            "etf_basic",
            &[&["list_status"], &["list_status"], &["list_status"]],
        ),
        (
            "fut_basic",
            &[
                &["exchange"],
                &["exchange"],
                &["exchange"],
                &["exchange"],
                &["exchange"],
                &["exchange"],
            ],
        ),
        ("sge_basic", &[&[]]),
        (
            "opt_basic",
            &[
                &["exchange"],
                &["exchange"],
                &["exchange"],
                &["exchange"],
                &["exchange"],
                &["exchange"],
                &["exchange"],
                &["exchange"],
            ],
        ),
        ("cb_basic", &[&[]]),
        ("cb_issue", &[&[]]),
        ("cb_call", &[&[]]),
        ("cb_price_chg", &[&[]]),
        ("cb_rate", &[&[]]),
        ("cb_share", &[&[]]),
    ];

    #[test]
    fn tushare_full_family_call_manifest_matches_python() {
        let mut covered = std::collections::HashSet::new();
        for (name, expected) in FULL_CALL_MANIFEST {
            covered.insert(*name);
            let spec = lookup(name).expect("manifest table exists");
            assert_eq!(spec.kind, TableKind::Full, "{name} must be Full");
            let calls = full_calls(spec, "20260814");
            assert_eq!(
                calls.len(),
                expected.len(),
                "{name}: call count != Python TABLES"
            );
            for (call, keys) in calls.iter().zip(*expected) {
                let mut got: Vec<&str> = call.0.keys().map(String::as_str).collect();
                got.sort_unstable();
                let mut want: Vec<&str> = keys.to_vec();
                want.sort_unstable();
                assert_eq!(got, want, "{name}: param keys != Python TABLES");
            }
        }
        for spec in TABLES.iter().filter(|t| t.kind == TableKind::Full) {
            assert!(
                covered.contains(spec.name),
                "{}: Full table missing from manifest snapshot",
                spec.name
            );
        }
    }

    #[test]
    fn tushare_cross_asset_af079_af080_af088_and_backup_listing_manifest() {
        let cb_tables = AssetTarget::Cb.tables();
        for t in [
            "trade_cal",
            "cb_basic",
            "cb_issue",
            "cb_daily",
            "cb_call",
            "cb_price_chg",
            "cb_rate",
            "cb_share",
        ] {
            assert!(cb_tables.contains(&t), "CB target missing {t}");
            assert!(lookup(t).is_some(), "TABLES missing {t}");
        }
        assert_eq!(lookup("cb_daily").unwrap().group, Group::Cb);

        for t in [
            "index_member_all",
            "fina_mainbz",
            "fina_audit",
            "hk_hold",
            "stk_managers",
            "index_daily",
            "index_weight",
            "stk_holdernumber",
            "stk_holdertrade",
            "pledge_stat",
            "share_float",
            "repurchase",
            "top10_holders",
            "top10_floatholders",
            "dividend",
            "namechange",
            "moneyflow",
            "margin_detail",
            "block_trade",
            "top_list",
            "top_inst",
            "stk_limit",
            "suspend_d",
            "forecast",
            "express",
            "report_rc",
            "fut_daily",
            "fut_basic",
            "fut_mapping",
            "fut_holding",
            "fut_wsr",
            "fut_settle",
            "opt_daily",
            "opt_basic",
            "fund_daily",
            "fund_basic",
            "fund_nav",
            "fund_share",
            "fund_portfolio",
            "fund_div",
            "fund_adj",
        ] {
            assert!(lookup(t).is_some(), "missing Tushare table spec {t}");
        }

        // `bak_basic` is a targeted backup-listing table partitioned by trade_date
        // and intentionally excluded from the default `TABLES` full-run manifest.
        assert_eq!(partition_key("bak_basic"), Some("trade_date"));
        assert!(lookup("bak_basic").is_none());
        // Keep `SUSPEND_D_SUPPORT_START` in L1 `alfars-data` synchronized with the manifest.
        assert_eq!(lookup("suspend_d").and_then(|s| s.start), Some("20000103"));
        assert_eq!(
            alfars_data::storage::sources::tushare::SUSPEND_D_SUPPORT_START,
            20000103
        );
    }
}
