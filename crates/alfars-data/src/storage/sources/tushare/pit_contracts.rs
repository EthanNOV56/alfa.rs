//! Canonical PIT schema contracts & pre-configured `AsofJoin` builders for
//! option contract adjustments and mutual-fund T+1 NAV tables (`AF-089`).

use std::collections::HashSet;

use crate::panel::dataspec::{AsofJoin, TableSource};

/// Required columns for PIT option contract adjustment tables (`opt_contract_adj`).
pub const OPT_CONTRACT_ADJ_REQUIRED_COLS: &[&str] = &[
    "ts_code",
    "eff_date",
    "vintage_date",
    "exercise_price",
    "per_unit",
];

/// Optional metadata columns recognized on PIT option contract adjustment tables.
pub const OPT_CONTRACT_ADJ_OPTIONAL_COLS: &[&str] = &["adj_reason", "ann_date"];

/// Required columns for PIT mutual-fund T+1 NAV tables (`fund_nav`).
pub const FUND_NAV_T1_REQUIRED_COLS: &[&str] = &[
    "ts_code",
    "nav_date",
    "ann_date",
    "unit_nav",
    "accum_nav",
    "adj_nav",
];

fn validate_required_columns(
    contract_name: &str,
    required: &[&str],
    cols: &[String],
) -> Result<(), String> {
    let present: HashSet<&str> = cols.iter().map(String::as_str).collect();
    let missing: Vec<&str> = required
        .iter()
        .copied()
        .filter(|col| !present.contains(col))
        .collect();
    if missing.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "{contract_name} schema missing required column(s): {:?}",
            missing
        ))
    }
}

/// Validate that `cols` satisfies the canonical PIT option contract adjustment schema.
pub fn validate_opt_contract_adj_columns(cols: &[String]) -> Result<(), String> {
    validate_required_columns("opt_contract_adj", OPT_CONTRACT_ADJ_REQUIRED_COLS, cols)
}

/// Validate that `cols` satisfies the canonical PIT mutual-fund T+1 NAV schema.
pub fn validate_fund_nav_t1_columns(cols: &[String]) -> Result<(), String> {
    validate_required_columns("fund_nav_t1", FUND_NAV_T1_REQUIRED_COLS, cols)
}

/// Construct a pre-configured PIT `AsofJoin` for option contract adjustment histories
/// (`exercise_price`, `per_unit`) gated by `(eff_date, vintage_date)`.
///
/// Pre-ex-div trading dates see unadjusted contract terms, while dates on or after
/// `eff_date` (once `vintage_date <= trade_date`) see adjusted terms (`strict_after = false`).
pub fn opt_contract_adj_asof_join(source: TableSource) -> AsofJoin {
    let mut join = AsofJoin::new(source);
    join.by = "ts_code".into();
    join.event_date = "eff_date".into();
    join.vintage_date = Some("vintage_date".into());
    join.fields = Some(vec!["exercise_price".into(), "per_unit".into()]);
    join.strict_after = false;
    join
}

/// Construct a pre-configured PIT `AsofJoin` for mutual-fund NAV histories enforcing
/// strict `T+1` disclosure visibility (`ann_date < trade_date`, `strict_after = true`).
pub fn fund_nav_t1_asof_join(source: TableSource) -> AsofJoin {
    let mut join = AsofJoin::new(source);
    join.by = "ts_code".into();
    join.event_date = "ann_date".into();
    join.order_by = vec!["nav_date".to_string()];
    join.fields = Some(vec![
        "unit_nav".into(),
        "accum_nav".into(),
        "adj_nav".into(),
    ]);
    join.strict_after = true;
    join
}
