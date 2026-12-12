//! L2/L3 MBO (LOB) table ingestion, `IntradayMatchIndex` loader, and `LabError` execution adapters.

use std::collections::{BTreeMap, HashSet};

use arrow::array::Array;
use chrono::NaiveDate;

use alfars_core::time::Date;
use alfars_data::panel::dataspec::spec::{SessionClock, TableSource};
use alfars_data::panel::dataspec::table::{ColumnData, DataTable};
use alfars_executor::{
    BookSide, ExecError, IntradayDayExecutionRequest, IntradayDayExecutionResult,
    IntradayMatchIndex, IntradayMatchMode, IntradayStepOptions, MboEvent, MboEventType,
};

use crate::error::LabError;

use super::parse::{
    build_snapshot_index, extract_price_col, extract_u64_col, find_first_col, get_valid_f64,
    load_source_with_cutoff, naive_date_to_ymd_i32, parse_timestamp_column,
    resolve_optional_date_col, resolve_row_session_date_and_ts, resolve_symbol_col,
    resolve_timestamp_col, try_date_to_ymd_i32,
};

fn parse_mbo_event_type_str(raw: &str, default_if_wind_order: bool) -> Option<MboEventType> {
    let trimmed = raw.trim().trim_matches('\0');
    if trimmed.is_empty() {
        return if default_if_wind_order {
            Some(MboEventType::Add)
        } else {
            None
        };
    }
    match trimmed.to_ascii_lowercase().as_str() {
        "add" | "a" | "new" | "insert" | "limit" => Some(MboEventType::Add),
        "cancel" | "c" | "del" | "delete" | "d" | "withdraw" => Some(MboEventType::Cancel),
        "trade" | "t" | "fill" | "exec" | "execute" | "f" | "match" => Some(MboEventType::Trade),
        "modify" | "m" | "replace" | "update" => Some(MboEventType::Modify),
        "0" | "1" | "u" if default_if_wind_order => Some(MboEventType::Add),
        _ => None,
    }
}

fn parse_trade_table_event_type_str(raw: &str) -> Option<MboEventType> {
    let trimmed = raw.trim().trim_matches('\0');
    if trimmed.is_empty() {
        return Some(MboEventType::Trade);
    }
    match trimmed.to_ascii_lowercase().as_str() {
        "c" | "cancel" | "del" | "delete" | "d" | "withdraw" => Some(MboEventType::Cancel),
        "0" | "f" | "trade" | "t" | "fill" | "exec" | "match" => Some(MboEventType::Trade),
        _ => None,
    }
}

fn parse_side_str(raw: &str) -> Result<Option<BookSide>, String> {
    let trimmed = raw.trim().trim_matches('\0');
    if trimmed.is_empty() {
        return Ok(None);
    }
    match trimmed.to_ascii_lowercase().as_str() {
        "buy" | "b" | "bid" | "1" | "66" => Ok(Some(BookSide::Buy)),
        "sell" | "s" | "ask" | "2" | "-1" | "65" | "83" => Ok(Some(BookSide::Sell)),
        "0" | "n" | "none" | "neutral" => Ok(None),
        other => Err(other.to_string()),
    }
}

fn ingest_unified_mbo_table(
    table: &DataTable,
    source: &TableSource,
    cutoff_ymd: i32,
    target_symbols: Option<&HashSet<String>>,
    default_clock: Option<&SessionClock>,
    buckets: &mut BTreeMap<(i32, String), Vec<MboEvent>>,
) -> Result<(), LabError> {
    let label = "lob(mbo)";
    let sym_col = resolve_symbol_col(table, source, label)?;
    let ts_col = resolve_timestamp_col(table, source, label)?;
    let ev_col = find_first_col(
        table,
        &["event_type", "type", "action", "委托类型", "成交代码"],
    )
    .ok_or_else(|| {
        LabError::Internal(format!(
            "{label}: missing event_type column (expected one of [\"event_type\", \"type\", \"action\", \"委托类型\", \"成交代码\"]; available: {:?})",
            table.column_names()
        ))
    })?;
    let side_col = find_first_col(
        table,
        &["side", "direction", "bs_flag", "委托代码", "BS标志", "买卖方向"],
    )
    .ok_or_else(|| {
        LabError::Internal(format!(
            "{label}: missing side column (expected one of [\"side\", \"direction\", \"bs_flag\", \"委托代码\", \"BS标志\", \"买卖方向\"]; available: {:?})",
            table.column_names()
        ))
    })?;
    let price_col = find_first_col(table, &["price", "px", "委托价格", "成交价格"]).ok_or_else(
        || {
            LabError::Internal(format!(
                "{label}: missing price column (expected one of [\"price\", \"px\", \"委托价格\", \"成交价格\"]; available: {:?})",
                table.column_names()
            ))
        },
    )?;
    let qty_col = find_first_col(
        table,
        &["qty", "size", "volume", "quantity", "委托数量", "成交数量"],
    )
    .ok_or_else(|| {
        LabError::Internal(format!(
            "{label}: missing qty column (expected one of [\"qty\", \"size\", \"volume\", \"quantity\", \"委托数量\", \"成交数量\"]; available: {:?})",
            table.column_names()
        ))
    })?;
    let oid_col = find_first_col(table, &["order_id", "交易所委托号", "委托编号", "id"])
        .ok_or_else(|| {
            LabError::Internal(format!(
                "{label}: missing order_id column (expected one of [\"order_id\", \"交易所委托号\", \"委托编号\", \"id\"]; available: {:?})",
                table.column_names()
            ))
        })?;

    let bid_oid_col = find_first_col(table, &["bid_order_id", "buy_order_id", "叫买序号"]);
    let ask_oid_col = find_first_col(table, &["ask_order_id", "sell_order_id", "叫卖序号"]);
    let date_col_info = resolve_optional_date_col(table, source);
    let eff_clock = source.session_clock.as_ref().or(default_clock);

    let ts_data = table.column(&ts_col).ok_or_else(|| {
        LabError::Internal(format!("{label}: timestamp column {ts_col:?} missing"))
    })?;
    let parsed_ts = parse_timestamp_column(&ts_col, ts_data, label)?;

    let sym_arr = table
        .column(&sym_col)
        .ok_or_else(|| LabError::Internal(format!("{label}: symbol column {sym_col:?} missing")))?
        .to_str_array();
    let ev_arr = table
        .column(&ev_col)
        .ok_or_else(|| {
            LabError::Internal(format!("{label}: event_type column {ev_col:?} missing"))
        })?
        .to_str_array();
    let side_arr = table
        .column(&side_col)
        .ok_or_else(|| LabError::Internal(format!("{label}: side column {side_col:?} missing")))?
        .to_str_array();

    let is_wind_px = matches!(price_col.as_str(), "委托价格" | "成交价格");
    let (px_vals, px_valid) = extract_price_col(table, &price_col, is_wind_px);
    let (qty_vals, qty_valid) = table
        .column(&qty_col)
        .ok_or_else(|| LabError::Internal(format!("{label}: qty column {qty_col:?} missing")))?
        .to_f64_with_valid();
    let oid_vals = table
        .column(&oid_col)
        .map(extract_u64_col)
        .unwrap_or_default();
    let bid_oid_vals = bid_oid_col
        .as_deref()
        .and_then(|c| table.column(c))
        .map(extract_u64_col);
    let ask_oid_vals = ask_oid_col
        .as_deref()
        .and_then(|c| table.column(c))
        .map(extract_u64_col);
    let date_vec_opt = date_col_info
        .as_ref()
        .and_then(|(dc, is_td)| table.column(dc).map(|c| (c.to_date32(), *is_td)));

    let is_wind_order_ev = ev_col == "委托类型";
    let n = table.num_rows();
    for (row, &ts_entry) in parsed_ts.iter().enumerate().take(n) {
        if sym_arr.is_null(row) {
            continue;
        }
        let sym = sym_arr.value(row).trim();
        if sym.is_empty() {
            continue;
        }
        if let Some(allowed) = target_symbols
            && !allowed.contains(sym)
        {
            continue;
        }

        let (date_col_day, is_explicit_td) = match &date_vec_opt {
            Some(((days, valid), is_td)) => {
                let d_opt = if valid.get(row).copied().unwrap_or(0) != 0 {
                    days.get(row).copied()
                } else {
                    None
                };
                (d_opt, *is_td)
            }
            None => (None, false),
        };
        let Some((ymd, sort_ts_us)) =
            resolve_row_session_date_and_ts(ts_entry, date_col_day, is_explicit_td, eff_clock)
        else {
            return Err(LabError::Internal(format!(
                "{label}: unable to determine trading date for row {row}"
            )));
        };
        if ymd > cutoff_ymd {
            continue;
        }

        let ev_raw = if ev_arr.is_null(row) {
            ""
        } else {
            ev_arr.value(row)
        };
        let event_type = parse_mbo_event_type_str(ev_raw, is_wind_order_ev).ok_or_else(|| {
            LabError::Internal(format!(
                "{label}: unsupported event_type {ev_raw:?} at row {row} (expected add/cancel/trade/modify)"
            ))
        })?;

        let side_raw = if side_arr.is_null(row) {
            ""
        } else {
            side_arr.value(row)
        };
        let side = parse_side_str(side_raw).map_err(|bad| {
            LabError::Internal(format!(
                "{label}: unsupported side {bad:?} at row {row} (expected buy/sell/b/s/bid/ask/1/2)"
            ))
        })?;
        if event_type == MboEventType::Add && side.is_none() {
            return Err(LabError::Internal(format!(
                "{label}: Add event at row {row} requires valid side (got {side_raw:?})"
            )));
        }

        let price = get_valid_f64(&px_vals, &px_valid, row).unwrap_or(0.0);
        let qty = get_valid_f64(&qty_vals, &qty_valid, row).unwrap_or(0.0);
        if qty <= 0.0 && event_type != MboEventType::Cancel {
            continue;
        }
        let order_id = oid_vals.get(row).copied().unwrap_or(0);
        let bid_order_id = bid_oid_vals
            .as_ref()
            .and_then(|v| v.get(row).copied())
            .unwrap_or(0);
        let ask_order_id = ask_oid_vals
            .as_ref()
            .and_then(|v| v.get(row).copied())
            .unwrap_or(0);

        buckets
            .entry((ymd, sym.to_string()))
            .or_default()
            .push(MboEvent {
                timestamp_us: sort_ts_us,
                source_rank: 0,
                seq: row,
                event_type,
                side,
                price,
                qty,
                order_id,
                bid_order_id,
                ask_order_id,
            });
    }
    Ok(())
}

fn ingest_paired_orders_table(
    table: &DataTable,
    source: &TableSource,
    cutoff_ymd: i32,
    target_symbols: Option<&HashSet<String>>,
    default_clock: Option<&SessionClock>,
    buckets: &mut BTreeMap<(i32, String), Vec<MboEvent>>,
) -> Result<(), LabError> {
    let label = "lob(orders)";
    let sym_col = resolve_symbol_col(table, source, label)?;
    let ts_col = resolve_timestamp_col(table, source, label)?;
    let side_col = find_first_col(
        table,
        &["side", "direction", "委托代码", "买卖方向", "bs_flag"],
    )
    .ok_or_else(|| {
        LabError::Internal(format!(
            "{label}: missing side column (expected one of [\"side\", \"direction\", \"委托代码\", \"买卖方向\"]; available: {:?})",
            table.column_names()
        ))
    })?;
    let price_col = find_first_col(table, &["price", "px", "委托价格"]).ok_or_else(|| {
        LabError::Internal(format!(
            "{label}: missing price column (expected one of [\"price\", \"px\", \"委托价格\"]; available: {:?})",
            table.column_names()
        ))
    })?;
    let qty_col = find_first_col(table, &["qty", "size", "volume", "quantity", "委托数量"])
        .ok_or_else(|| {
            LabError::Internal(format!(
                "{label}: missing qty column (expected one of [\"qty\", \"size\", \"volume\", \"委托数量\"]; available: {:?})",
                table.column_names()
            ))
        })?;
    // Prefer `交易所委托号` over `委托编号` so order IDs match `l2_trade`'s `叫买序号`/`叫卖序号`.
    let oid_col = find_first_col(table, &["order_id", "交易所委托号", "委托编号", "id"])
        .ok_or_else(|| {
            LabError::Internal(format!(
                "{label}: missing order_id column (expected one of [\"order_id\", \"交易所委托号\", \"委托编号\", \"id\"]; available: {:?})",
                table.column_names()
            ))
        })?;
    let ev_col = find_first_col(table, &["event_type", "type", "action", "委托类型"]);
    let date_col_info = resolve_optional_date_col(table, source);
    let eff_clock = source.session_clock.as_ref().or(default_clock);

    let ts_data = table.column(&ts_col).ok_or_else(|| {
        LabError::Internal(format!("{label}: timestamp column {ts_col:?} missing"))
    })?;
    let parsed_ts = parse_timestamp_column(&ts_col, ts_data, label)?;

    let sym_arr = table
        .column(&sym_col)
        .ok_or_else(|| LabError::Internal(format!("{label}: symbol column {sym_col:?} missing")))?
        .to_str_array();
    let side_arr = table
        .column(&side_col)
        .ok_or_else(|| LabError::Internal(format!("{label}: side column {side_col:?} missing")))?
        .to_str_array();
    let ev_arr_opt = ev_col
        .as_deref()
        .and_then(|c| table.column(c))
        .map(ColumnData::to_str_array);

    let is_wind_px = price_col == "委托价格";
    let (px_vals, px_valid) = extract_price_col(table, &price_col, is_wind_px);
    let (qty_vals, qty_valid) = table
        .column(&qty_col)
        .ok_or_else(|| LabError::Internal(format!("{label}: qty column {qty_col:?} missing")))?
        .to_f64_with_valid();
    let oid_vals = table
        .column(&oid_col)
        .map(extract_u64_col)
        .unwrap_or_default();
    let date_vec_opt = date_col_info
        .as_ref()
        .and_then(|(dc, is_td)| table.column(dc).map(|c| (c.to_date32(), *is_td)));

    let n = table.num_rows();
    for (row, &ts_entry) in parsed_ts.iter().enumerate().take(n) {
        if sym_arr.is_null(row) {
            continue;
        }
        let sym = sym_arr.value(row).trim();
        if sym.is_empty() {
            continue;
        }
        if let Some(allowed) = target_symbols
            && !allowed.contains(sym)
        {
            continue;
        }
        let (date_col_day, is_explicit_td) = match &date_vec_opt {
            Some(((days, valid), is_td)) => {
                let d_opt = if valid.get(row).copied().unwrap_or(0) != 0 {
                    days.get(row).copied()
                } else {
                    None
                };
                (d_opt, *is_td)
            }
            None => (None, false),
        };
        let Some((ymd, sort_ts_us)) =
            resolve_row_session_date_and_ts(ts_entry, date_col_day, is_explicit_td, eff_clock)
        else {
            return Err(LabError::Internal(format!(
                "{label}: unable to determine trading date for row {row}"
            )));
        };
        if ymd > cutoff_ymd {
            continue;
        }

        let event_type = match &ev_arr_opt {
            Some(arr) => {
                let raw = if arr.is_null(row) { "" } else { arr.value(row) };
                parse_mbo_event_type_str(raw, true).ok_or_else(|| {
                    LabError::Internal(format!(
                        "{label}: unsupported order event_type {raw:?} at row {row}"
                    ))
                })?
            }
            None => MboEventType::Add,
        };

        let side_raw = if side_arr.is_null(row) {
            ""
        } else {
            side_arr.value(row)
        };
        let side = parse_side_str(side_raw).map_err(|bad| {
            LabError::Internal(format!("{label}: unsupported side {bad:?} at row {row}"))
        })?;
        if event_type == MboEventType::Add && side.is_none() {
            continue;
        }

        let price = get_valid_f64(&px_vals, &px_valid, row).unwrap_or(0.0);
        let qty = get_valid_f64(&qty_vals, &qty_valid, row).unwrap_or(0.0);
        if qty <= 0.0 && event_type != MboEventType::Cancel {
            continue;
        }
        let order_id = oid_vals.get(row).copied().unwrap_or(0);

        buckets
            .entry((ymd, sym.to_string()))
            .or_default()
            .push(MboEvent {
                timestamp_us: sort_ts_us,
                source_rank: 0,
                seq: row,
                event_type,
                side,
                price,
                qty,
                order_id,
                bid_order_id: 0,
                ask_order_id: 0,
            });
    }
    Ok(())
}

fn ingest_paired_trades_table(
    table: &DataTable,
    source: &TableSource,
    cutoff_ymd: i32,
    target_symbols: Option<&HashSet<String>>,
    default_clock: Option<&SessionClock>,
    buckets: &mut BTreeMap<(i32, String), Vec<MboEvent>>,
) -> Result<(), LabError> {
    let label = "lob(trades)";
    let sym_col = resolve_symbol_col(table, source, label)?;
    let ts_col = resolve_timestamp_col(table, source, label)?;
    let price_col = find_first_col(table, &["price", "px", "成交价格"]).ok_or_else(|| {
        LabError::Internal(format!(
            "{label}: missing price column (expected one of [\"price\", \"px\", \"成交价格\"]; available: {:?})",
            table.column_names()
        ))
    })?;
    let qty_col = find_first_col(table, &["qty", "size", "volume", "quantity", "成交数量"])
        .ok_or_else(|| {
            LabError::Internal(format!(
                "{label}: missing qty column (expected one of [\"qty\", \"size\", \"volume\", \"成交数量\"]; available: {:?})",
                table.column_names()
            ))
        })?;
    let ev_col = find_first_col(table, &["event_type", "type", "action", "成交代码"]);
    let side_col = find_first_col(table, &["side", "direction", "bs_flag", "BS标志"]);
    let bid_oid_col = find_first_col(table, &["bid_order_id", "buy_order_id", "叫买序号"]);
    let ask_oid_col = find_first_col(table, &["ask_order_id", "sell_order_id", "叫卖序号"]);
    let oid_col = find_first_col(table, &["order_id", "成交编号", "id"]);
    let date_col_info = resolve_optional_date_col(table, source);
    let eff_clock = source.session_clock.as_ref().or(default_clock);

    let ts_data = table.column(&ts_col).ok_or_else(|| {
        LabError::Internal(format!("{label}: timestamp column {ts_col:?} missing"))
    })?;
    let parsed_ts = parse_timestamp_column(&ts_col, ts_data, label)?;

    let sym_arr = table
        .column(&sym_col)
        .ok_or_else(|| LabError::Internal(format!("{label}: symbol column {sym_col:?} missing")))?
        .to_str_array();
    let ev_arr_opt = ev_col
        .as_deref()
        .and_then(|c| table.column(c))
        .map(ColumnData::to_str_array);
    let side_arr_opt = side_col
        .as_deref()
        .and_then(|c| table.column(c))
        .map(ColumnData::to_str_array);

    let is_wind_px = price_col == "成交价格";
    let (px_vals, px_valid) = extract_price_col(table, &price_col, is_wind_px);
    let (qty_vals, qty_valid) = table
        .column(&qty_col)
        .ok_or_else(|| LabError::Internal(format!("{label}: qty column {qty_col:?} missing")))?
        .to_f64_with_valid();
    let bid_oid_vals = bid_oid_col
        .as_deref()
        .and_then(|c| table.column(c))
        .map(extract_u64_col);
    let ask_oid_vals = ask_oid_col
        .as_deref()
        .and_then(|c| table.column(c))
        .map(extract_u64_col);
    let oid_vals = oid_col
        .as_deref()
        .and_then(|c| table.column(c))
        .map(extract_u64_col);
    let date_vec_opt = date_col_info
        .as_ref()
        .and_then(|(dc, is_td)| table.column(dc).map(|c| (c.to_date32(), *is_td)));

    let n = table.num_rows();
    for (row, &ts_entry) in parsed_ts.iter().enumerate().take(n) {
        if sym_arr.is_null(row) {
            continue;
        }
        let sym = sym_arr.value(row).trim();
        if sym.is_empty() {
            continue;
        }
        if let Some(allowed) = target_symbols
            && !allowed.contains(sym)
        {
            continue;
        }
        let (date_col_day, is_explicit_td) = match &date_vec_opt {
            Some(((days, valid), is_td)) => {
                let d_opt = if valid.get(row).copied().unwrap_or(0) != 0 {
                    days.get(row).copied()
                } else {
                    None
                };
                (d_opt, *is_td)
            }
            None => (None, false),
        };
        let Some((ymd, sort_ts_us)) =
            resolve_row_session_date_and_ts(ts_entry, date_col_day, is_explicit_td, eff_clock)
        else {
            return Err(LabError::Internal(format!(
                "{label}: unable to determine trading date for row {row}"
            )));
        };
        if ymd > cutoff_ymd {
            continue;
        }

        let event_type = match &ev_arr_opt {
            Some(arr) => {
                let raw = if arr.is_null(row) { "" } else { arr.value(row) };
                parse_trade_table_event_type_str(raw).ok_or_else(|| {
                    LabError::Internal(format!(
                        "{label}: unsupported trade event_type {raw:?} at row {row}"
                    ))
                })?
            }
            None => MboEventType::Trade,
        };

        let mut side = match &side_arr_opt {
            Some(arr) => {
                let raw = if arr.is_null(row) { "" } else { arr.value(row) };
                parse_side_str(raw).map_err(|bad| {
                    LabError::Internal(format!("{label}: unsupported side {bad:?} at row {row}"))
                })?
            }
            None => None,
        };

        let bid_order_id = bid_oid_vals
            .as_ref()
            .and_then(|v| v.get(row).copied())
            .unwrap_or(0);
        let ask_order_id = ask_oid_vals
            .as_ref()
            .and_then(|v| v.get(row).copied())
            .unwrap_or(0);
        let mut order_id = oid_vals
            .as_ref()
            .and_then(|v| v.get(row).copied())
            .unwrap_or(0);

        // In Wind SZSE `l2_trade`, cancel records carry `成交代码 == 'C'` and identify the
        // cancelled resting order via `叫买序号` (bid) or `叫卖序号` (ask).
        if event_type == MboEventType::Cancel {
            if bid_order_id != 0 {
                order_id = bid_order_id;
                if side.is_none() {
                    side = Some(BookSide::Buy);
                }
            } else if ask_order_id != 0 {
                order_id = ask_order_id;
                if side.is_none() {
                    side = Some(BookSide::Sell);
                }
            }
        }

        let price = get_valid_f64(&px_vals, &px_valid, row).unwrap_or(0.0);
        let qty = get_valid_f64(&qty_vals, &qty_valid, row).unwrap_or(0.0);
        if qty <= 0.0 && event_type != MboEventType::Cancel {
            continue;
        }

        buckets
            .entry((ymd, sym.to_string()))
            .or_default()
            .push(MboEvent {
                timestamp_us: sort_ts_us,
                source_rank: 1,
                seq: row,
                event_type,
                side,
                price,
                qty,
                order_id,
                bid_order_id,
                ask_order_id,
            });
    }
    Ok(())
}

fn build_lob_index(
    primary_source: &TableSource,
    trades_source: Option<&TableSource>,
    cutoff_date: Date,
    target_symbols: Option<&HashSet<String>>,
    default_clock: Option<&SessionClock>,
) -> Result<IntradayMatchIndex, LabError> {
    let cutoff_naive = NaiveDate::try_from(cutoff_date)
        .map_err(|e| LabError::Internal(format!("intraday: invalid cutoff_date: {e}")))?;
    let cutoff_ymd = naive_date_to_ymd_i32(cutoff_naive);
    let mut buckets: BTreeMap<(i32, String), Vec<MboEvent>> = BTreeMap::new();

    match trades_source {
        None => {
            let table =
                load_source_with_cutoff(primary_source, cutoff_naive, default_clock, "lob(mbo)")?;
            if table.num_cols() == 0 && table.num_rows() == 0 {
                if primary_source.source.as_batch().is_some() {
                    return Err(LabError::Internal(
                        "lob(mbo): table has zero columns (missing MBO schema)".into(),
                    ));
                }
            } else {
                ingest_unified_mbo_table(
                    &table,
                    primary_source,
                    cutoff_ymd,
                    target_symbols,
                    default_clock,
                    &mut buckets,
                )?;
            }
        }
        Some(trades_src) => {
            let orders_tbl = load_source_with_cutoff(
                primary_source,
                cutoff_naive,
                default_clock,
                "lob(orders)",
            )?;
            if orders_tbl.num_cols() == 0 && orders_tbl.num_rows() == 0 {
                if primary_source.source.as_batch().is_some() {
                    return Err(LabError::Internal(
                        "lob(orders): table has zero columns (missing order schema)".into(),
                    ));
                }
            } else {
                ingest_paired_orders_table(
                    &orders_tbl,
                    primary_source,
                    cutoff_ymd,
                    target_symbols,
                    default_clock,
                    &mut buckets,
                )?;
            }

            let trades_tbl =
                load_source_with_cutoff(trades_src, cutoff_naive, default_clock, "lob(trades)")?;
            if trades_tbl.num_cols() == 0 && trades_tbl.num_rows() == 0 {
                if trades_src.source.as_batch().is_some() {
                    return Err(LabError::Internal(
                        "lob(trades): table has zero columns (missing trade schema)".into(),
                    ));
                }
            } else {
                ingest_paired_trades_table(
                    &trades_tbl,
                    trades_src,
                    cutoff_ymd,
                    target_symbols,
                    default_clock,
                    &mut buckets,
                )?;
            }
        }
    }

    for events in buckets.values_mut() {
        events.sort_by(|a, b| {
            a.timestamp_us
                .cmp(&b.timestamp_us)
                .then(a.source_rank.cmp(&b.source_rank))
                .then(a.seq.cmp(&b.seq))
        });
    }

    Ok(IntradayMatchIndex::from_mbo_sessions(cutoff_ymd, buckets))
}

/// Load, strictly validate, and PIT-prune (`<= cutoff_date`) an intraday matching index
/// from a `TableSource` (and optional paired `trades_source` in LOB mode).
pub fn load_intraday_match_index(
    mode: IntradayMatchMode,
    primary_source: &TableSource,
    trades_source: Option<&TableSource>,
    cutoff_date: Date,
    target_symbols: Option<&HashSet<String>>,
    default_clock: Option<SessionClock>,
) -> Result<IntradayMatchIndex, LabError> {
    match mode {
        IntradayMatchMode::Snapshot => build_snapshot_index(
            primary_source,
            cutoff_date,
            target_symbols,
            default_clock.as_ref(),
        ),
        IntradayMatchMode::Lob => build_lob_index(
            primary_source,
            trades_source,
            cutoff_date,
            target_symbols,
            default_clock.as_ref(),
        ),
    }
}

// ---------------------------------------------------------------------------
// L3 Error-Mapping Wrappers Delegating to Core `alfars_executor::intraday`
// ---------------------------------------------------------------------------

fn map_intraday_exec_error(err: ExecError, exec_date: Option<Date>, cutoff_ymd: i32) -> LabError {
    match err {
        ExecError::CutoffViolation => {
            let detail = match exec_date.and_then(try_date_to_ymd_i32) {
                Some(exec_ymd) => {
                    format!("intraday execution date {exec_ymd} exceeds index cutoff {cutoff_ymd}")
                }
                None => format!("intraday execution date exceeds index cutoff {cutoff_ymd}"),
            };
            LabError::Lookahead { detail }
        }
        other => LabError::Internal(other.to_string()),
    }
}

/// Execute a single day's rebalance against an immutable, cutoff-pruned [`IntradayMatchIndex`].
pub fn execute_intraday_rebalance_step(
    index: &IntradayMatchIndex,
    req: IntradayDayExecutionRequest<'_>,
) -> Result<IntradayDayExecutionResult, LabError> {
    let exec_date = req.exec_date;
    alfars_executor::execute_intraday_rebalance_step(index, req)
        .map_err(|e| map_intraday_exec_error(e, Some(exec_date), index.cutoff_ymd()))
}

/// Execute a single day's rebalance with full AF-114 / AF-119 / AF-130 / AF-134 options.
pub fn execute_intraday_rebalance_step_with_options(
    index: &IntradayMatchIndex,
    req: IntradayDayExecutionRequest<'_>,
    opts: IntradayStepOptions<'_>,
) -> Result<IntradayDayExecutionResult, LabError> {
    let exec_date = req.exec_date;
    alfars_executor::execute_intraday_rebalance_step_with_options(index, req, opts)
        .map_err(|e| map_intraday_exec_error(e, Some(exec_date), index.cutoff_ymd()))
}
