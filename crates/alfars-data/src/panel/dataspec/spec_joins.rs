//! Validation, builders, and JSON serialization for declarative PIT join specs (L1).
//!
//! Depends strictly downward on `spec_types` (zero `dsl`/`dsl_parse` imports).

use std::collections::BTreeMap;

use serde_json::{Value, json};

use crate::DataError;

use super::spec_types::{
    AsofJoin, DateAsofJoin, EventAggJoin, EventAggOp, EventCountJoin, EventStateJoinSpec,
    EventStateTransition, EventTriggerJoin, FundamentalAsofJoinSpec, FundamentalDedupMode,
    IntervalJoin, StaticJoin, TableJoin, TableSource,
};

impl TableJoin {
    pub fn new(source: impl Into<TableSource>) -> Self {
        Self {
            source: source.into(),
            on: vec!["ts_code".into(), "trade_date".into()],
            fields: None,
            aliases: BTreeMap::new(),
            filter: None,
        }
    }

    pub fn to_json_value(&self) -> Value {
        json!({
            "aliases": self.aliases,
            "fields": self.fields,
            "filter": self.filter,
            "kind": "table_join",
            "on": self.on,
            "source": self.source.to_json_value(),
        })
    }
}

impl StaticJoin {
    pub fn new(source: impl Into<TableSource>) -> Self {
        Self {
            source: source.into(),
            on: "ts_code".into(),
            fields: None,
            aliases: BTreeMap::new(),
            filter: None,
        }
    }

    pub fn to_json_value(&self) -> Value {
        json!({
            "aliases": self.aliases,
            "fields": self.fields,
            "filter": self.filter,
            "kind": "static_join",
            "on": self.on,
            "source": self.source.to_json_value(),
        })
    }
}

fn resolve_effective_keys<'a>(
    by: &'a str,
    left_on: Option<&'a str>,
    right_on: Option<&'a str>,
    primary_key: &'a str,
) -> (&'a str, &'a str) {
    let left = left_on.unwrap_or(if by.is_empty() { primary_key } else { by });
    let right = right_on.unwrap_or(by);
    (left, right)
}

impl AsofJoin {
    pub fn new(source: impl Into<TableSource>) -> Self {
        Self {
            source: source.into(),
            by: "ts_code".into(),
            left_on: None,
            right_on: None,
            event_date: "ann_date".into(),
            fields: None,
            aliases: BTreeMap::new(),
            filter: None,
            freshness_days: None,
            map_non_trading_to: None,
            order_by: Vec::new(),
            strict_after: false,
            date_offset_days: 0,
            vintage_date: None,
        }
    }

    pub fn effective_keys<'a>(&'a self, primary_key: &'a str) -> (&'a str, &'a str) {
        resolve_effective_keys(
            &self.by,
            self.left_on.as_deref(),
            self.right_on.as_deref(),
            primary_key,
        )
    }

    pub fn to_json_value(&self) -> Value {
        json!({
            "aliases": self.aliases,
            "by": self.by,
            "date_offset_days": self.date_offset_days,
            "event_date": self.event_date,
            "fields": self.fields,
            "filter": self.filter,
            "freshness_days": self.freshness_days,
            "kind": "asof_join",
            "left_on": self.left_on,
            "map_non_trading_to": self.map_non_trading_to,
            "order_by": self.order_by,
            "right_on": self.right_on,
            "source": self.source.to_json_value(),
            "strict_after": self.strict_after,
            "vintage_date": self.vintage_date,
        })
    }
}

impl EventTriggerJoin {
    pub fn new(source: impl Into<TableSource>) -> Self {
        Self {
            source: source.into(),
            by: "ts_code".into(),
            left_on: None,
            right_on: None,
            event_date: "ann_date".into(),
            predicate: None,
            alias: "triggered".into(),
            mode: "ever_triggered".into(),
            filter: None,
        }
    }

    pub fn effective_keys<'a>(&'a self, primary_key: &'a str) -> (&'a str, &'a str) {
        resolve_effective_keys(
            &self.by,
            self.left_on.as_deref(),
            self.right_on.as_deref(),
            primary_key,
        )
    }

    pub fn to_json_value(&self) -> Value {
        json!({
            "alias": self.alias,
            "by": self.by,
            "event_date": self.event_date,
            "filter": self.filter,
            "kind": "event_trigger_join",
            "left_on": self.left_on,
            "mode": self.mode,
            "predicate": self.predicate,
            "right_on": self.right_on,
            "source": self.source.to_json_value(),
        })
    }
}

impl EventCountJoin {
    pub fn new(source: impl Into<TableSource>) -> Self {
        Self {
            source: source.into(),
            by: "ts_code".into(),
            left_on: None,
            right_on: None,
            date_col: "trade_date".into(),
            predicate: None,
            window_td: 20,
            alias: "event_count".into(),
            filter: None,
        }
    }

    pub fn effective_keys<'a>(&'a self, primary_key: &'a str) -> (&'a str, &'a str) {
        resolve_effective_keys(
            &self.by,
            self.left_on.as_deref(),
            self.right_on.as_deref(),
            primary_key,
        )
    }

    pub fn to_json_value(&self) -> Value {
        json!({
            "alias": self.alias,
            "by": self.by,
            "date_col": self.date_col,
            "filter": self.filter,
            "kind": "event_count_join",
            "left_on": self.left_on,
            "predicate": self.predicate,
            "right_on": self.right_on,
            "source": self.source.to_json_value(),
            "window_td": self.window_td,
        })
    }
}

impl IntervalJoin {
    pub fn new(source: impl Into<TableSource>) -> Self {
        Self {
            source: source.into(),
            by: "ts_code".into(),
            left_on: None,
            right_on: None,
            start_date: "start_date".into(),
            end_date: "end_date".into(),
            ann_date: None,
            predicate: None,
            alias: "in_interval".into(),
            fields: None,
            aliases: BTreeMap::new(),
            filter: None,
        }
    }

    pub fn effective_keys<'a>(&'a self, primary_key: &'a str) -> (&'a str, &'a str) {
        resolve_effective_keys(
            &self.by,
            self.left_on.as_deref(),
            self.right_on.as_deref(),
            primary_key,
        )
    }

    pub fn to_json_value(&self) -> Value {
        json!({
            "alias": self.alias,
            "aliases": self.aliases,
            "ann_date": self.ann_date,
            "by": self.by,
            "end_date": self.end_date,
            "fields": self.fields,
            "filter": self.filter,
            "kind": "interval_join",
            "left_on": self.left_on,
            "predicate": self.predicate,
            "right_on": self.right_on,
            "source": self.source.to_json_value(),
            "start_date": self.start_date,
        })
    }
}

impl DateAsofJoin {
    pub fn new(source: impl Into<TableSource>) -> Self {
        Self {
            source: source.into(),
            event_date: "trade_date".into(),
            fields: None,
            aliases: BTreeMap::new(),
            filter: None,
            freshness_days: None,
            order_by: Vec::new(),
            strict_after: false,
            date_offset_days: 0,
            vintage_date: None,
        }
    }

    pub fn to_json_value(&self) -> Value {
        json!({
            "aliases": self.aliases,
            "date_offset_days": self.date_offset_days,
            "event_date": self.event_date,
            "fields": self.fields,
            "filter": self.filter,
            "freshness_days": self.freshness_days,
            "kind": "date_asof_join",
            "order_by": self.order_by,
            "source": self.source.to_json_value(),
            "strict_after": self.strict_after,
            "vintage_date": self.vintage_date,
        })
    }
}

impl EventAggOp {
    /// Referenced right-table column name, if any (`None` for `count()`).
    pub fn column(&self) -> Option<&str> {
        match self {
            Self::Count => None,
            Self::Sum(c)
            | Self::SumSq(c)
            | Self::Mean(c)
            | Self::Median(c)
            | Self::Min(c)
            | Self::Max(c)
            | Self::First(c)
            | Self::Last(c)
            | Self::NUnique(c)
            | Self::RevisionMean(c)
            | Self::RevisionMedian(c)
            | Self::RevisionUpRatio(c) => Some(c.as_str()),
        }
    }

    /// True if this aggregator computes sequential same-subkey revisions (requires non-empty `dedup_by`).
    pub fn is_revision(&self) -> bool {
        matches!(
            self,
            Self::RevisionMean(_) | Self::RevisionMedian(_) | Self::RevisionUpRatio(_)
        )
    }
}

/// Parse an [`EventAggJoin`] aggregation expression such as `"count()"`, `"mean(eps)"`,
/// `"sum_sq(val)"`, `"median(val)"`, `"min(val)"`, `"max(val)"`, `"first(dt)"`, `"last(dt)"`,
/// `"n_unique(broker)"`, `"revision_mean(eps)"`, `"revision_median(eps)"`, or `"revision_up_ratio(eps)"`.
pub fn parse_event_agg_expr(raw: &str) -> Result<EventAggOp, DataError> {
    let trimmed = raw.trim();
    let Some(open) = trimmed.find('(') else {
        return Err(DataError::Contract {
            detail: format!(
                "invalid EventAggJoin agg expression {raw:?}: expected 'op(col)' or 'count()'"
            ),
        });
    };
    if !trimmed.ends_with(')') {
        return Err(DataError::Contract {
            detail: format!("invalid EventAggJoin agg expression {raw:?}: missing closing ')'"),
        });
    }
    let op_name = trimmed[..open].trim();
    let arg = trimmed[open + 1..trimmed.len() - 1].trim();
    if op_name == "count" {
        if !arg.is_empty() {
            return Err(DataError::Contract {
                detail: format!(
                    "invalid EventAggJoin agg expression {raw:?}: count() takes no arguments"
                ),
            });
        }
        return Ok(EventAggOp::Count);
    }
    if arg.is_empty() || arg.contains(['(', ')', ',']) {
        return Err(DataError::Contract {
            detail: format!(
                "invalid EventAggJoin agg expression {raw:?}: {op_name}() requires a single column name"
            ),
        });
    }
    let col = arg.to_string();
    match op_name {
        "sum" => Ok(EventAggOp::Sum(col)),
        "sum_sq" => Ok(EventAggOp::SumSq(col)),
        "mean" => Ok(EventAggOp::Mean(col)),
        "median" => Ok(EventAggOp::Median(col)),
        "min" => Ok(EventAggOp::Min(col)),
        "max" => Ok(EventAggOp::Max(col)),
        "first" => Ok(EventAggOp::First(col)),
        "last" => Ok(EventAggOp::Last(col)),
        "n_unique" => Ok(EventAggOp::NUnique(col)),
        "revision_mean" => Ok(EventAggOp::RevisionMean(col)),
        "revision_median" => Ok(EventAggOp::RevisionMedian(col)),
        "revision_up_ratio" => Ok(EventAggOp::RevisionUpRatio(col)),
        other => Err(DataError::Contract {
            detail: format!(
                "unsupported EventAggJoin aggregation primitive {other:?} in {raw:?} \
                 (supported: count, sum, sum_sq, mean, median, min, max, first, last, n_unique, \
                  revision_mean, revision_median, revision_up_ratio)"
            ),
        }),
    }
}

impl EventAggJoin {
    pub fn new(source: impl Into<TableSource>) -> Self {
        Self {
            source: source.into(),
            by: "ts_code".into(),
            left_on: None,
            right_on: None,
            event_date: "ann_date".into(),
            window_days: None,
            window_offset_days: None,
            aggs: BTreeMap::new(),
            filter: None,
            freshness_days: None,
            dedup_by: Vec::new(),
            order_by: Vec::new(),
            target_date: None,
            target_window_days: None,
        }
    }

    pub fn effective_keys<'a>(&'a self, primary_key: &'a str) -> (&'a str, &'a str) {
        resolve_effective_keys(
            &self.by,
            self.left_on.as_deref(),
            self.right_on.as_deref(),
            primary_key,
        )
    }

    pub fn to_json_value(&self) -> Value {
        let mut obj = json!({
            "aggs": self.aggs,
            "by": self.by,
            "dedup_by": self.dedup_by,
            "event_date": self.event_date,
            "filter": self.filter,
            "freshness_days": self.freshness_days,
            "kind": "event_agg_join",
            "left_on": self.left_on,
            "order_by": self.order_by,
            "right_on": self.right_on,
            "source": self.source.to_json_value(),
            "target_date": self.target_date,
            "target_window_days": self.target_window_days.map(|(lo, hi)| vec![lo, hi]),
            "window_days": self.window_days,
        });
        if let Some((lo, hi)) = self.window_offset_days
            && let Some(map) = obj.as_object_mut()
        {
            map.insert("window_offset_days".into(), json!([lo, hi]));
        }
        obj
    }
}

impl FundamentalDedupMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::FirstFiling => "first_filing",
            Self::LatestRestatement => "latest_restatement",
        }
    }

    pub fn parse(s: &str) -> Result<Self, DataError> {
        match s {
            "first_filing" => Ok(Self::FirstFiling),
            "latest_restatement" => Ok(Self::LatestRestatement),
            other => Err(DataError::Contract {
                detail: format!(
                    "FundamentalAsofJoin.dedup_mode must be 'first_filing' or 'latest_restatement' (got {other:?})"
                ),
            }),
        }
    }
}

impl FundamentalAsofJoinSpec {
    pub fn new(source: impl Into<TableSource>) -> Self {
        Self {
            source: source.into(),
            left_key: "ts_code".into(),
            right_key: "ts_code".into(),
            ann_date: "ann_date".into(),
            f_ann_date: Some("f_ann_date".into()),
            update_flag: Some("update_flag".into()),
            period_end: "end_date".into(),
            valid_period_mmdd: vec!["0331".into(), "0630".into(), "0930".into(), "1231".into()],
            dedup_mode: FundamentalDedupMode::FirstFiling,
            enforce_monotonic_period: true,
            map_non_trading_to: Some("next_open".into()),
            ytd_flow_fields: Vec::new(),
            stock_fields: Vec::new(),
            quarter_lags: BTreeMap::new(),
            expose_period_index: None,
            filter: None,
            freshness_days: None,
        }
    }

    pub fn validate(&self) -> Result<(), DataError> {
        if self.left_key.trim().is_empty() {
            return Err(DataError::Contract {
                detail: "FundamentalAsofJoin.left_key must be non-empty".into(),
            });
        }
        if self.right_key.trim().is_empty() {
            return Err(DataError::Contract {
                detail: "FundamentalAsofJoin.right_key must be non-empty".into(),
            });
        }
        if self.ann_date.trim().is_empty() {
            return Err(DataError::Contract {
                detail: "FundamentalAsofJoin.ann_date must be non-empty".into(),
            });
        }
        if self.period_end.trim().is_empty() {
            return Err(DataError::Contract {
                detail: "FundamentalAsofJoin.period_end must be non-empty".into(),
            });
        }
        if let Some(c) = &self.f_ann_date
            && c.trim().is_empty()
        {
            return Err(DataError::Contract {
                detail: "FundamentalAsofJoin.f_ann_date must be non-empty when specified".into(),
            });
        }
        if let Some(c) = &self.update_flag
            && c.trim().is_empty()
        {
            return Err(DataError::Contract {
                detail: "FundamentalAsofJoin.update_flag must be non-empty when specified".into(),
            });
        }
        if self.valid_period_mmdd.is_empty() {
            return Err(DataError::Contract {
                detail: "FundamentalAsofJoin.valid_period_mmdd must be non-empty".into(),
            });
        }
        for mmdd in &self.valid_period_mmdd {
            if !matches!(mmdd.as_str(), "0331" | "0630" | "0930" | "1231") {
                return Err(DataError::Contract {
                    detail: format!(
                        "FundamentalAsofJoin.valid_period_mmdd contains unsupported period end {mmdd:?} \
                         (expected subset of '0331', '0630', '0930', '1231')"
                    ),
                });
            }
        }
        if let Some(m) = &self.map_non_trading_to
            && m != "next_open"
        {
            return Err(DataError::Contract {
                detail: format!(
                    "FundamentalAsofJoin.map_non_trading_to must be 'next_open' or None (got {m:?})"
                ),
            });
        }
        if let Some(f) = self.freshness_days
            && f < 0
        {
            return Err(DataError::Contract {
                detail: format!("FundamentalAsofJoin.freshness_days must be >= 0 (got {f})"),
            });
        }
        let mut emitted = std::collections::HashSet::new();
        for (src, prefix) in &self.ytd_flow_fields {
            if src.trim().is_empty() || prefix.trim().is_empty() {
                return Err(DataError::Contract {
                    detail: "FundamentalAsofJoin.ytd_flow_fields entries must be non-empty".into(),
                });
            }
            emitted.insert(format!("{prefix}_q"));
            emitted.insert(format!("{prefix}_ttm"));
        }
        for (src, out) in &self.stock_fields {
            if src.trim().is_empty() || out.trim().is_empty() {
                return Err(DataError::Contract {
                    detail: "FundamentalAsofJoin.stock_fields entries must be non-empty".into(),
                });
            }
            emitted.insert(out.clone());
        }
        if let Some(col) = &self.expose_period_index
            && col.trim().is_empty()
        {
            return Err(DataError::Contract {
                detail: "FundamentalAsofJoin.expose_period_index must be non-empty when specified"
                    .into(),
            });
        }
        for (col, lags) in &self.quarter_lags {
            if !emitted.contains(col) {
                return Err(DataError::Contract {
                    detail: format!(
                        "FundamentalAsofJoin.quarter_lags references unknown emitted column {col:?} \
                         (available: {:?})",
                        emitted
                    ),
                });
            }
            for &k in lags {
                if k == 0 {
                    return Err(DataError::Contract {
                        detail: format!(
                            "FundamentalAsofJoin.quarter_lags for {col:?} must have k >= 1 (got 0)"
                        ),
                    });
                }
            }
        }
        Ok(())
    }

    pub fn to_json_value(&self) -> Value {
        json!({
            "ann_date": self.ann_date,
            "dedup_mode": self.dedup_mode.as_str(),
            "enforce_monotonic_period": self.enforce_monotonic_period,
            "expose_period_index": self.expose_period_index,
            "f_ann_date": self.f_ann_date,
            "filter": self.filter,
            "freshness_days": self.freshness_days,
            "kind": "fundamental_asof_join",
            "left_key": self.left_key,
            "map_non_trading_to": self.map_non_trading_to,
            "period_end": self.period_end,
            "quarter_lags": self.quarter_lags,
            "right_key": self.right_key,
            "source": self.source.to_json_value(),
            "stock_fields": self.stock_fields,
            "update_flag": self.update_flag,
            "valid_period_mmdd": self.valid_period_mmdd,
            "ytd_flow_fields": self.ytd_flow_fields,
        })
    }
}

impl EventStateTransition {
    pub fn to_json_value(&self) -> Value {
        json!({
            "predicate": self.predicate,
            "priority": self.priority,
            "state_value": self.state_value,
        })
    }
}

impl EventStateJoinSpec {
    pub fn new(source: impl Into<TableSource>) -> Self {
        Self {
            source: source.into(),
            left_key: "ts_code".into(),
            right_key: "ts_code".into(),
            event_date: "ann_date".into(),
            transitions: Vec::new(),
            alias: "event_state".into(),
            initial_state: 0.0,
            ttl_days: None,
            expiry_date_col: None,
            subkey: None,
            subkey_value_col: None,
            subkey_agg: None,
            filter: None,
            map_non_trading_to: None,
        }
    }

    pub fn validate(&self) -> Result<(), DataError> {
        if self.left_key.trim().is_empty() {
            return Err(DataError::Contract {
                detail: "EventStateJoin.left_key must be non-empty".into(),
            });
        }
        if self.right_key.trim().is_empty() {
            return Err(DataError::Contract {
                detail: "EventStateJoin.right_key must be non-empty".into(),
            });
        }
        if self.event_date.trim().is_empty() {
            return Err(DataError::Contract {
                detail: "EventStateJoin.event_date must be non-empty".into(),
            });
        }
        if self.alias.trim().is_empty() {
            return Err(DataError::Contract {
                detail: "EventStateJoin.alias must be non-empty".into(),
            });
        }
        if let Some(ttl) = self.ttl_days
            && ttl < 0
        {
            return Err(DataError::Contract {
                detail: format!("EventStateJoin.ttl_days must be >= 0 (got {ttl})"),
            });
        }
        if let Some(exp) = &self.expiry_date_col
            && exp.trim().is_empty()
        {
            return Err(DataError::Contract {
                detail: "EventStateJoin.expiry_date_col must be non-empty when specified".into(),
            });
        }
        if let Some(m) = &self.map_non_trading_to
            && m != "next_open"
        {
            return Err(DataError::Contract {
                detail: format!(
                    "EventStateJoin.map_non_trading_to must be 'next_open' or None (got {m:?})"
                ),
            });
        }
        if let Some(sk) = &self.subkey {
            if sk.trim().is_empty() {
                return Err(DataError::Contract {
                    detail: "EventStateJoin.subkey must be non-empty when specified".into(),
                });
            }
            let agg = self.subkey_agg.as_deref().unwrap_or("sum");
            if !matches!(agg, "sum" | "count") {
                return Err(DataError::Contract {
                    detail: format!(
                        "EventStateJoin.subkey_agg must be 'sum' or 'count' (got {agg:?})"
                    ),
                });
            }
            if agg == "sum"
                && self
                    .subkey_value_col
                    .as_deref()
                    .is_none_or(|c| c.trim().is_empty())
            {
                return Err(DataError::Contract {
                    detail: "EventStateJoin subkey_agg='sum' requires non-empty subkey_value_col"
                        .into(),
                });
            }
            if let Some(vc) = &self.subkey_value_col
                && vc.trim().is_empty()
            {
                return Err(DataError::Contract {
                    detail: "EventStateJoin.subkey_value_col must be non-empty when specified"
                        .into(),
                });
            }
        } else {
            if self.subkey_agg.is_some() || self.subkey_value_col.is_some() {
                return Err(DataError::Contract {
                    detail: "EventStateJoin subkey_agg/subkey_value_col require subkey to be set"
                        .into(),
                });
            }
            if self.transitions.is_empty() {
                return Err(DataError::Contract {
                    detail: "EventStateJoin requires non-empty transitions when subkey is None"
                        .into(),
                });
            }
            for (idx, tr) in self.transitions.iter().enumerate() {
                if tr.predicate.trim().is_empty() {
                    return Err(DataError::Contract {
                        detail: format!(
                            "EventStateJoin.transitions[{idx}].predicate must be non-empty"
                        ),
                    });
                }
            }
        }
        Ok(())
    }

    pub fn to_json_value(&self) -> Value {
        json!({
            "alias": self.alias,
            "event_date": self.event_date,
            "expiry_date_col": self.expiry_date_col,
            "filter": self.filter,
            "initial_state": self.initial_state,
            "kind": "event_state_join",
            "left_key": self.left_key,
            "map_non_trading_to": self.map_non_trading_to,
            "right_key": self.right_key,
            "source": self.source.to_json_value(),
            "subkey": self.subkey,
            "subkey_agg": self.subkey_agg,
            "subkey_value_col": self.subkey_value_col,
            "transitions": self.transitions.iter().map(EventStateTransition::to_json_value).collect::<Vec<_>>(),
            "ttl_days": self.ttl_days,
        })
    }
}
