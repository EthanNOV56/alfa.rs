//! Pure-Rust declarative DataSpec validation, derivative/intraday join dispatch, and facade (L1).

use std::collections::BTreeMap;

use serde_json::{Map, Value, json};

use crate::DataError;
pub use crate::storage::sources::clickhouse::ClickHouseTableSpec;

pub use super::spec_joins::parse_event_agg_expr;
pub use super::spec_types::{
    AsofJoin, DataSpec, DateAsofJoin, EventAggJoin, EventAggOp, EventCountJoin, EventStateJoin,
    EventStateJoinSpec, EventStateTransition, EventTriggerJoin, ForeignAsset, FundamentalAsofJoin,
    FundamentalAsofJoinSpec, FundamentalDedupMode, FuturesRollJoin, FuturesRollJoinSpec,
    IntervalJoin, IntradayRollupJoin, IntradayRollupJoinSpec, JoinSpec, OptionSurfaceJoin,
    OptionSurfaceJoinSpec, SanitizeAdjFactor, SessionClock, SourceRef, StaticJoin, TableJoin,
    TableSource, UniverseSpec, normalize_fields_spec, normalize_path, parse_hms_strict,
    path_to_posix, sha256_hex_prefix,
};

// ---------------------------------------------------------------------------
// 11. IntradayRollupJoin (AF-084 / AF-085 / AF-090)
// ---------------------------------------------------------------------------

fn check_intraday_expr_safety(
    expr_str: &str,
    has_bar_cutoff: bool,
    context: &str,
) -> Result<super::dsl_parse::DslAst, DataError> {
    if has_bar_cutoff && (expr_str.contains("primary.") || expr_str.contains("primary::")) {
        return Err(DataError::Contract {
            detail: format!(
                "IntradayRollupJoin {context} {expr_str:?} cannot reference same-day daily 'primary.*' columns when bar_cutoff_time is set"
            ),
        });
    }
    let ast = super::dsl_parse::parse_dsl(expr_str)?;
    fn walk_ast(node: &super::dsl_parse::DslAst, context: &str) -> Result<(), DataError> {
        if let super::dsl_parse::DslAst::Call { name, args } = node {
            if name == "lag_g"
                && let Some(k_arg) = args.get(1)
                && let Some(k) = super::dsl::extract_const_num(k_arg)
                && (!k.is_finite() || k < 0.0 || k.fract() != 0.0 || k > f64::from(i32::MAX))
            {
                return Err(DataError::Contract {
                    detail: format!(
                        "IntradayRollupJoin {context}: lag_g() requires a non-negative integer lag 0 <= k <= {} (got {k})",
                        i32::MAX
                    ),
                });
            }
            for a in args {
                walk_ast(a, context)?;
            }
        }
        Ok(())
    }
    walk_ast(&ast, context)?;
    Ok(ast)
}

impl IntradayRollupJoinSpec {
    pub fn new(source: impl Into<TableSource>) -> Self {
        Self {
            source: source.into(),
            left_key: "ts_code".into(),
            right_key: "ts_code".into(),
            bar_derived: Vec::new(),
            aggs: Vec::new(),
            bar_cutoff_time: None,
            filter: None,
            session_clock: None,
        }
    }

    pub fn validate(&self) -> Result<(), DataError> {
        self.source.validate()?;
        if self.left_key.trim().is_empty() {
            return Err(DataError::Contract {
                detail: "IntradayRollupJoin.left_key must be non-empty".into(),
            });
        }
        if self.right_key.trim().is_empty() {
            return Err(DataError::Contract {
                detail: "IntradayRollupJoin.right_key must be non-empty".into(),
            });
        }
        if let Some(clock) = &self.session_clock {
            clock.validate()?;
        }
        if let Some(cut) = &self.bar_cutoff_time
            && parse_hms_strict(cut).is_none()
        {
            return Err(DataError::Contract {
                detail: format!(
                    "IntradayRollupJoin.bar_cutoff_time must be valid 'HH:MM:SS' (got {cut:?})"
                ),
            });
        }
        if self.aggs.is_empty() {
            return Err(DataError::Contract {
                detail: "IntradayRollupJoin.aggs must be non-empty".into(),
            });
        }
        let has_cutoff = self.bar_cutoff_time.is_some();
        for (col, expr) in &self.bar_derived {
            if col.trim().is_empty() || expr.trim().is_empty() {
                return Err(DataError::Contract {
                    detail:
                        "IntradayRollupJoin.bar_derived names and expressions must be non-empty"
                            .into(),
                });
            }
            drop(check_intraday_expr_safety(expr, has_cutoff, "bar_derived")?);
        }
        for (out_col, expr) in &self.aggs {
            if out_col.trim().is_empty() || expr.trim().is_empty() {
                return Err(DataError::Contract {
                    detail: "IntradayRollupJoin.aggs output column names and expressions must be non-empty".into(),
                });
            }
            let ast = check_intraday_expr_safety(expr, has_cutoff, "aggs")?;
            let super::dsl_parse::DslAst::Call { name, args } = ast else {
                return Err(DataError::Contract {
                    detail: format!(
                        "IntradayRollupJoin.aggs[{out_col:?}] must be an outer aggregation call (got {expr:?})"
                    ),
                });
            };
            match name.as_str() {
                "sum" | "mean" | "std" | "skew" | "kurt" | "first" | "last" | "min" | "max" => {
                    if args.len() != 1 {
                        return Err(DataError::Contract {
                            detail: format!(
                                "IntradayRollupJoin agg {name}() expects 1 argument, got {}",
                                args.len()
                            ),
                        });
                    }
                }
                "count" => {
                    if args.len() > 1 {
                        return Err(DataError::Contract {
                            detail: format!(
                                "IntradayRollupJoin agg count() expects 0 or 1 argument, got {}",
                                args.len()
                            ),
                        });
                    }
                }
                "count_if" => {
                    if args.is_empty() || args.len() > 2 {
                        return Err(DataError::Contract {
                            detail: format!(
                                "IntradayRollupJoin agg count_if() expects 1 or 2 arguments, got {}",
                                args.len()
                            ),
                        });
                    }
                }
                "sum_if" | "mean_if" | "std_if" | "skew_if" | "kurt_if" | "first_if"
                | "last_if" | "min_if" | "max_if" => {
                    if args.len() != 2 {
                        return Err(DataError::Contract {
                            detail: format!(
                                "IntradayRollupJoin agg {name}() expects 2 arguments (expr, cond), got {}",
                                args.len()
                            ),
                        });
                    }
                }
                "corr_if" => {
                    if args.len() != 3 {
                        return Err(DataError::Contract {
                            detail: format!(
                                "IntradayRollupJoin agg corr_if() expects 3 arguments (y, x, cond), got {}",
                                args.len()
                            ),
                        });
                    }
                }
                "quantile" | "cov" | "corr" => {
                    if args.len() != 2 {
                        return Err(DataError::Contract {
                            detail: format!(
                                "IntradayRollupJoin agg {name}() expects 2 arguments, got {}",
                                args.len()
                            ),
                        });
                    }
                    if name == "quantile"
                        && let Some(q_arg) = args.get(1)
                    {
                        let q = super::dsl::extract_const_num(q_arg).ok_or_else(|| {
                            DataError::Contract {
                                detail: format!(
                                    "IntradayRollupJoin quantile() second argument must be a numeric literal in [0, 1] (got {expr:?})"
                                ),
                            }
                        })?;
                        if !q.is_finite() || !(0.0..=1.0).contains(&q) {
                            return Err(DataError::Contract {
                                detail: format!(
                                    "IntradayRollupJoin quantile() q must be in [0, 1] (got {q})"
                                ),
                            });
                        }
                    }
                }
                other => {
                    return Err(DataError::Contract {
                        detail: format!(
                            "unsupported IntradayRollupJoin aggregation {other:?} in {expr:?} \
                             (supported: sum, mean, std, skew, kurt, quantile, first, last, min, max, count, cov, corr)"
                        ),
                    });
                }
            }
        }
        Ok(())
    }

    pub fn to_json_value(&self) -> Value {
        json!({
            "aggs": self.aggs,
            "bar_cutoff_time": self.bar_cutoff_time,
            "bar_derived": self.bar_derived,
            "filter": self.filter,
            "kind": "intraday_rollup_join",
            "left_key": self.left_key,
            "right_key": self.right_key,
            "session_clock": self.session_clock.as_ref().map(SessionClock::to_json_value),
            "source": self.source.to_json_value(),
        })
    }
}

impl FuturesRollJoinSpec {
    pub fn new(source: impl Into<TableSource>) -> Self {
        Self {
            source: source.into(),
            product_col: "fut_code".into(),
            contract_col: "ts_code".into(),
            expiry_col: Some("delist_date".into()),
            rank_by: "oi".into(),
            decision_lag_td: 1,
            monotonic_forward: true,
            confirm_days: 1,
            slots: vec![
                "dominant".into(),
                "near".into(),
                "next".into(),
                "far".into(),
            ],
            fields: vec![
                "open".into(),
                "high".into(),
                "low".into(),
                "close".into(),
                "settle".into(),
                "vol".into(),
                "oi".into(),
                "amount".into(),
            ],
            compute_roll_adjusted_ret: true,
            filter: None,
        }
    }

    pub fn validate(&self) -> Result<(), DataError> {
        self.source.validate()?;
        if self.decision_lag_td < 1 {
            return Err(DataError::Contract {
                detail: format!(
                    "FuturesRollJoin.decision_lag_td must be >= 1 (got {}); zero-lag selection leaks same-day OI/volume",
                    self.decision_lag_td
                ),
            });
        }
        if self.confirm_days < 1 {
            return Err(DataError::Contract {
                detail: format!(
                    "FuturesRollJoin.confirm_days must be >= 1 (got {})",
                    self.confirm_days
                ),
            });
        }
        if self.product_col.trim().is_empty()
            || self.contract_col.trim().is_empty()
            || self.rank_by.trim().is_empty()
        {
            return Err(DataError::Contract {
                detail: "FuturesRollJoin product_col, contract_col, and rank_by must be non-empty"
                    .into(),
            });
        }
        if let Some(exp) = &self.expiry_col
            && exp.trim().is_empty()
        {
            return Err(DataError::Contract {
                detail: "FuturesRollJoin.expiry_col must be non-empty when specified".into(),
            });
        }
        if self.slots.is_empty() {
            return Err(DataError::Contract {
                detail: "FuturesRollJoin.slots must be non-empty".into(),
            });
        }
        for slot in &self.slots {
            if !matches!(
                slot.as_str(),
                "dominant" | "sub_dominant" | "near" | "next" | "far"
            ) {
                return Err(DataError::Contract {
                    detail: format!(
                        "unsupported FuturesRollJoin slot {slot:?} (expected dominant|sub_dominant|near|next|far)"
                    ),
                });
            }
        }
        if self.fields.is_empty() || self.fields.iter().any(|f| f.trim().is_empty()) {
            return Err(DataError::Contract {
                detail: "FuturesRollJoin.fields must be non-empty".into(),
            });
        }
        Ok(())
    }

    pub fn to_json_value(&self) -> Value {
        json!({
            "compute_roll_adjusted_ret": self.compute_roll_adjusted_ret,
            "confirm_days": self.confirm_days,
            "contract_col": self.contract_col,
            "decision_lag_td": self.decision_lag_td,
            "expiry_col": self.expiry_col,
            "fields": self.fields,
            "filter": self.filter,
            "kind": "futures_roll_join",
            "monotonic_forward": self.monotonic_forward,
            "product_col": self.product_col,
            "rank_by": self.rank_by,
            "slots": self.slots,
            "source": self.source.to_json_value(),
        })
    }
}

impl OptionSurfaceJoinSpec {
    pub fn new(source: impl Into<TableSource>) -> Self {
        Self {
            source: source.into(),
            underlying_col: "underlying".into(),
            contract_col: "ts_code".into(),
            call_put_col: "call_put".into(),
            strike_col: "exercise_price".into(),
            expiry_col: "maturity_date".into(),
            price_col: "close".into(),
            spot_col: None,
            vol_col: "vol".into(),
            oi_col: "oi".into(),
            multiplier_col: Some("per_unit".into()),
            multiplier_policy: "dominant_oi".into(),
            min_dte: 7,
            target_tenors_days: vec![30, 60],
            metrics: vec![
                "atm_iv".into(),
                "rr25".into(),
                "bf25".into(),
                "term_slope".into(),
                "pc_vol_ratio".into(),
                "pc_oi_ratio".into(),
            ],
            rf_field: "rf".into(),
            div_yield_field: None,
            filter: None,
        }
    }

    pub fn validate(&self) -> Result<(), DataError> {
        self.source.validate()?;
        if self.underlying_col.trim().is_empty()
            || self.contract_col.trim().is_empty()
            || self.call_put_col.trim().is_empty()
            || self.strike_col.trim().is_empty()
            || self.expiry_col.trim().is_empty()
            || self.price_col.trim().is_empty()
        {
            return Err(DataError::Contract {
                detail: "OptionSurfaceJoin required column names must be non-empty".into(),
            });
        }
        if self.min_dte < 0 {
            return Err(DataError::Contract {
                detail: format!(
                    "OptionSurfaceJoin.min_dte must be >= 0 (got {})",
                    self.min_dte
                ),
            });
        }
        if self.target_tenors_days.is_empty() {
            return Err(DataError::Contract {
                detail: "OptionSurfaceJoin.target_tenors_days must be non-empty".into(),
            });
        }
        for &tenor in &self.target_tenors_days {
            if tenor <= 0 {
                return Err(DataError::Contract {
                    detail: format!(
                        "OptionSurfaceJoin.target_tenors_days entries must be > 0 (got {tenor})"
                    ),
                });
            }
        }
        if !matches!(
            self.multiplier_policy.as_str(),
            "dominant_oi" | "standard_only" | "all"
        ) {
            return Err(DataError::Contract {
                detail: format!(
                    "unsupported OptionSurfaceJoin.multiplier_policy {:?} (expected dominant_oi|standard_only|all)",
                    self.multiplier_policy
                ),
            });
        }
        if self.metrics.is_empty() {
            return Err(DataError::Contract {
                detail: "OptionSurfaceJoin.metrics must be non-empty".into(),
            });
        }
        for metric in &self.metrics {
            if !matches!(
                metric.as_str(),
                "atm_iv" | "rr25" | "bf25" | "term_slope" | "pc_vol_ratio" | "pc_oi_ratio"
            ) {
                return Err(DataError::Contract {
                    detail: format!(
                        "unsupported OptionSurfaceJoin metric {metric:?} (expected atm_iv|rr25|bf25|term_slope|pc_vol_ratio|pc_oi_ratio)"
                    ),
                });
            }
        }
        Ok(())
    }

    pub fn to_json_value(&self) -> Value {
        json!({
            "call_put_col": self.call_put_col,
            "contract_col": self.contract_col,
            "div_yield_field": self.div_yield_field,
            "expiry_col": self.expiry_col,
            "filter": self.filter,
            "kind": "option_surface_join",
            "metrics": self.metrics,
            "min_dte": self.min_dte,
            "multiplier_col": self.multiplier_col,
            "multiplier_policy": self.multiplier_policy,
            "oi_col": self.oi_col,
            "price_col": self.price_col,
            "rf_field": self.rf_field,
            "source": self.source.to_json_value(),
            "spot_col": self.spot_col,
            "strike_col": self.strike_col,
            "target_tenors_days": self.target_tenors_days,
            "underlying_col": self.underlying_col,
            "vol_col": self.vol_col,
        })
    }
}

impl JoinSpec {
    pub fn source(&self) -> &TableSource {
        match self {
            Self::Table(j) => &j.source,
            Self::Static(j) => &j.source,
            Self::Asof(j) => &j.source,
            Self::EventTrigger(j) => &j.source,
            Self::EventCount(j) => &j.source,
            Self::Interval(j) => &j.source,
            Self::DateAsof(j) => &j.source,
            Self::EventAgg(j) => &j.source,
            Self::FundamentalAsof(j) => &j.source,
            Self::EventState(j) => &j.source,
            Self::IntradayRollup(j) => &j.source,
            Self::FuturesRoll(j) => &j.source,
            Self::OptionSurface(j) => &j.source,
        }
    }

    pub fn to_json_value(&self) -> Value {
        match self {
            Self::Table(j) => j.to_json_value(),
            Self::Static(j) => j.to_json_value(),
            Self::Asof(j) => j.to_json_value(),
            Self::EventTrigger(j) => j.to_json_value(),
            Self::EventCount(j) => j.to_json_value(),
            Self::Interval(j) => j.to_json_value(),
            Self::DateAsof(j) => j.to_json_value(),
            Self::EventAgg(j) => j.to_json_value(),
            Self::FundamentalAsof(j) => j.to_json_value(),
            Self::EventState(j) => j.to_json_value(),
            Self::IntradayRollup(j) => j.to_json_value(),
            Self::FuturesRoll(j) => j.to_json_value(),
            Self::OptionSurface(j) => j.to_json_value(),
        }
    }
}

impl ForeignAsset {
    pub fn new(data: DataSpec) -> Self {
        Self {
            data: Box::new(data),
            foreign_key: "stk_code".into(),
            target_key: "ts_code".into(),
            project_fields: None,
            project_universes: None,
            lookback_days: None,
        }
    }

    pub fn validate(&self) -> Result<(), DataError> {
        if self.foreign_key.trim().is_empty() {
            return Err(DataError::Contract {
                detail: "ForeignAsset.foreign_key must be non-empty".into(),
            });
        }
        if self.target_key.trim().is_empty() {
            return Err(DataError::Contract {
                detail: "ForeignAsset.target_key must be non-empty".into(),
            });
        }
        self.data.validate()
    }

    pub fn to_json_value(&self) -> Value {
        let pf = match &self.project_fields {
            None => Value::Null,
            Some(pairs) => {
                let mut m = Map::new();
                for (k, v) in pairs {
                    m.insert(k.clone(), Value::String(v.clone()));
                }
                Value::Object(m)
            }
        };
        let pu = match &self.project_universes {
            None => Value::Null,
            Some(us) => Value::Array(us.iter().cloned().map(Value::String).collect()),
        };
        json!({
            "data": self.data.to_json_value(),
            "foreign_key": self.foreign_key,
            "lookback_days": self.lookback_days,
            "project_fields": pf,
            "project_universes": pu,
            "target_key": self.target_key,
        })
    }
}

impl DataSpec {
    pub fn new(primary: impl Into<TableSource>) -> Self {
        Self {
            primary: primary.into(),
            calendar: None,
            joins: Vec::new(),
            row_filter: None,
            derived: Vec::new(),
            foreign_assets: BTreeMap::new(),
            universes: Vec::new(),
            aliases: BTreeMap::new(),
            rename: BTreeMap::new(),
            symbols: None,
            custom_fields: None,
            allow_custom_fields: true,
            post_derived: Vec::new(),
            sanitize_adj_factor: SanitizeAdjFactor::FfillOrOne,
        }
    }

    pub fn validate(&self) -> Result<(), DataError> {
        self.primary.validate()?;
        if let Some(cal) = &self.calendar {
            cal.validate()?;
        }
        if self.primary.key.trim().is_empty() {
            return Err(DataError::Contract {
                detail: "DataSpec.primary.key must be non-empty".into(),
            });
        }
        if self.primary.date_col.trim().is_empty() {
            return Err(DataError::Contract {
                detail: "DataSpec.primary.date_col must be non-empty".into(),
            });
        }
        for u in &self.universes {
            u.validate()?;
        }
        for (ns, fa) in &self.foreign_assets {
            if ns.trim().is_empty() {
                return Err(DataError::Contract {
                    detail: "DataSpec.foreign_assets key must be non-empty".into(),
                });
            }
            fa.validate()?;
        }
        let check_opt_key = |opt: Option<&str>, ctx: &str| -> Result<(), DataError> {
            if let Some(s) = opt
                && s.trim().is_empty()
            {
                return Err(DataError::Contract {
                    detail: format!("{ctx} must be non-empty when specified"),
                });
            }
            Ok(())
        };
        for j in &self.joins {
            match j {
                JoinSpec::EventTrigger(et) => {
                    if et.mode != "ever_triggered" {
                        return Err(DataError::Contract {
                            detail: format!(
                                "unsupported EventTriggerJoin mode {:?} (expected 'ever_triggered')",
                                et.mode
                            ),
                        });
                    }
                    check_opt_key(et.left_on.as_deref(), "EventTriggerJoin.left_on")?;
                    check_opt_key(et.right_on.as_deref(), "EventTriggerJoin.right_on")?;
                }
                JoinSpec::Asof(aj) => {
                    check_opt_key(aj.left_on.as_deref(), "AsofJoin.left_on")?;
                    check_opt_key(aj.right_on.as_deref(), "AsofJoin.right_on")?;
                    check_opt_key(aj.vintage_date.as_deref(), "AsofJoin.vintage_date")?;
                    if aj.date_offset_days < 0 {
                        return Err(DataError::Contract {
                            detail: format!(
                                "AsofJoin.date_offset_days must be >= 0 (got {})",
                                aj.date_offset_days
                            ),
                        });
                    }
                }
                JoinSpec::DateAsof(da) => {
                    check_opt_key(da.vintage_date.as_deref(), "DateAsofJoin.vintage_date")?;
                    if da.date_offset_days < 0 {
                        return Err(DataError::Contract {
                            detail: format!(
                                "DateAsofJoin.date_offset_days must be >= 0 (got {})",
                                da.date_offset_days
                            ),
                        });
                    }
                }
                JoinSpec::EventCount(ec) => {
                    check_opt_key(ec.left_on.as_deref(), "EventCountJoin.left_on")?;
                    check_opt_key(ec.right_on.as_deref(), "EventCountJoin.right_on")?;
                }
                JoinSpec::Interval(iv) => {
                    check_opt_key(iv.left_on.as_deref(), "IntervalJoin.left_on")?;
                    check_opt_key(iv.right_on.as_deref(), "IntervalJoin.right_on")?;
                    check_opt_key(iv.ann_date.as_deref(), "IntervalJoin.ann_date")?;
                }
                JoinSpec::EventAgg(ea) => {
                    check_opt_key(ea.left_on.as_deref(), "EventAggJoin.left_on")?;
                    check_opt_key(ea.right_on.as_deref(), "EventAggJoin.right_on")?;
                    check_opt_key(ea.target_date.as_deref(), "EventAggJoin.target_date")?;
                    if ea.target_date.is_some() != ea.target_window_days.is_some() {
                        return Err(DataError::Contract {
                            detail: "EventAggJoin.target_date and target_window_days must be set together".into(),
                        });
                    }
                    if let Some((lo, hi)) = ea.target_window_days
                        && lo > hi
                    {
                        return Err(DataError::Contract {
                            detail: format!(
                                "EventAggJoin.target_window_days requires lo <= hi (got ({lo}, {hi}))"
                            ),
                        });
                    }
                    for col in &ea.dedup_by {
                        if col.trim().is_empty() {
                            return Err(DataError::Contract {
                                detail: "EventAggJoin.dedup_by column names must be non-empty"
                                    .into(),
                            });
                        }
                    }
                    if ea.aggs.is_empty() {
                        return Err(DataError::Contract {
                            detail: "EventAggJoin.aggs must be non-empty".into(),
                        });
                    }
                    for (out_col, expr) in &ea.aggs {
                        if out_col.trim().is_empty() {
                            return Err(DataError::Contract {
                                detail: "EventAggJoin.aggs output column name must be non-empty"
                                    .into(),
                            });
                        }
                        let op = parse_event_agg_expr(expr)?;
                        if op.is_revision() && ea.dedup_by.is_empty() {
                            return Err(DataError::Contract {
                                detail: format!(
                                    "EventAggJoin revision aggregator {expr:?} requires non-empty dedup_by"
                                ),
                            });
                        }
                    }
                }
                JoinSpec::FundamentalAsof(fa) => {
                    fa.validate()?;
                }
                JoinSpec::EventState(es) => {
                    es.validate()?;
                }
                JoinSpec::IntradayRollup(ir) => {
                    ir.validate()?;
                }
                JoinSpec::FuturesRoll(fr) => {
                    fr.validate()?;
                }
                JoinSpec::OptionSurface(os) => {
                    os.validate()?;
                }
                JoinSpec::Table(tj) => {
                    tj.source.validate()?;
                }
                JoinSpec::Static(sj) => {
                    sj.source.validate()?;
                }
            }
        }
        Ok(())
    }

    pub fn to_json_value(&self) -> Value {
        let derived_val = if self.derived.is_empty() {
            Value::Null
        } else {
            let mut m = Map::new();
            for (k, v) in &self.derived {
                m.insert(k.clone(), Value::String(v.clone()));
            }
            Value::Object(m)
        };
        let post_derived_val = if self.post_derived.is_empty() {
            Value::Null
        } else {
            let mut m = Map::new();
            for (k, v) in &self.post_derived {
                m.insert(k.clone(), Value::String(v.clone()));
            }
            Value::Object(m)
        };
        let fa_val = if self.foreign_assets.is_empty() {
            Value::Null
        } else {
            let mut m = Map::new();
            for (k, fa) in &self.foreign_assets {
                m.insert(k.clone(), fa.to_json_value());
            }
            Value::Object(m)
        };
        let aliases_val = if self.aliases.is_empty() {
            Value::Null
        } else {
            json!(self.aliases)
        };
        let rename_val = if self.rename.is_empty() {
            Value::Null
        } else {
            json!(self.rename)
        };

        json!({
            "aliases": aliases_val,
            "allow_custom_fields": self.allow_custom_fields,
            "calendar": self.calendar.as_ref().map(TableSource::to_json_value),
            "custom_fields": self.custom_fields,
            "derived": derived_val,
            "foreign_assets": fa_val,
            "joins": self.joins.iter().map(JoinSpec::to_json_value).collect::<Vec<_>>(),
            "post_derived": post_derived_val,
            "primary": self.primary.to_json_value(),
            "rename": rename_val,
            "row_filter": self.row_filter,
            "sanitize_adj_factor": self.sanitize_adj_factor.as_str(),
            "schema_version": 1,
            "symbols": self.symbols,
            "universes": self.universes.iter().map(UniverseSpec::to_json_value).collect::<Vec<_>>(),
        })
    }

    pub fn to_json(&self, pretty: bool) -> Result<String, DataError> {
        let v = self.to_json_value();
        let res = if pretty {
            serde_json::to_string_pretty(&v)
        } else {
            serde_json::to_string(&v)
        };
        res.map_err(|e| DataError::Internal {
            reason: format!("failed to serialize DataSpec: {e}"),
        })
    }

    /// Deterministic 16-hex-char SHA-256 fingerprint over canonical sorted JSON.
    pub fn fingerprint(&self) -> String {
        let raw = serde_json::to_string(&self.to_json_value()).unwrap_or_default();
        sha256_hex_prefix(raw.as_bytes(), 16)
    }
}

#[cfg(test)]
mod session_window_tests {
    use super::*;
    use alfars_core::time::{Date, Timestamp};

    #[test]
    fn session_clock_windows_cover_all_variants() {
        let d = Date::from_civil(2024, 5, 6).unwrap();

        let eq = SessionClock::CnEquity.session_window(d).unwrap();
        assert_eq!(
            eq.open(),
            Timestamp::from_civil_utc(2024, 5, 6, 1, 30, 0, 0).unwrap()
        );
        assert_eq!(
            eq.close(),
            Timestamp::from_civil_utc(2024, 5, 6, 7, 0, 0, 0).unwrap()
        );

        let fut = SessionClock::CnFutures.session_window(d).unwrap();
        assert_eq!(
            fut.open(),
            Timestamp::from_civil_utc(2024, 5, 5, 12, 0, 0, 0).unwrap()
        );
        assert_eq!(
            fut.close(),
            Timestamp::from_civil_utc(2024, 5, 6, 7, 0, 0, 0).unwrap()
        );

        let utc = SessionClock::Utc24x7.session_window(d).unwrap();
        assert_eq!(
            utc.open(),
            Timestamp::from_civil_utc(2024, 5, 6, 0, 0, 0, 0).unwrap()
        );
        assert_eq!(
            utc.close(),
            Timestamp::from_civil_utc(2024, 5, 6, 23, 59, 59, 999_999).unwrap()
        );

        let custom = SessionClock::Custom {
            sessions: vec![(20 * 3600, 23 * 3600 + 59 * 60), (0, 2 * 3600)],
            night_rollover_sec: Some(20 * 3600),
        }
        .session_window(d)
        .unwrap();
        assert_eq!(
            custom.open(),
            Timestamp::from_civil_utc(2024, 5, 5, 20, 0, 0, 0).unwrap()
        );
        assert_eq!(
            custom.close(),
            Timestamp::from_civil_utc(2024, 5, 6, 2, 0, 0, 0).unwrap()
        );

        let empty_custom = SessionClock::Custom {
            sessions: vec![],
            night_rollover_sec: None,
        };
        assert!(empty_custom.session_window(d).is_none());
    }
}
