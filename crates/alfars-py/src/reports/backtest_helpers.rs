//! Shared backtest summary normalization, curve/metric extractors, risk-free
//! & benchmark aligners, and Arrow `RecordBatch` builders for `BacktestResult`
//! and `BacktestComparison`.

use std::collections::HashMap;
use std::sync::Arc;

use arrow::array::{ArrayRef, BooleanArray, Float64Array, Int64Array, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyList, PyString};

use alfars_diag::compute_drawdown;
use alfars_lab::execution::reports::{BacktestCurveMetricsInput, parse_ymd_dates};
use alfars_lab::execution::tearsheet::BacktestCurve;

use super::backtest::PyBacktestResult;
use super::mapping::{
    extract_f64_vec, extract_string_vec, py_mapping_get_str, safe_float, update_dict_from_mapping,
};
use crate::conversions::normalize_naive_date;

pub(super) fn normalize_summary_in_dict(dict: &Bound<'_, PyDict>) -> PyResult<()> {
    if let Some(summary_any) = dict.get_item("summary")?
        && let Ok(summary_dict) = summary_any.cast::<PyDict>()
    {
        let s = summary_dict.copy()?;
        let tv2 = safe_float(s.get_item("avg_daily_turnover")?).unwrap_or(0.0);
        if !s.contains("avg_daily_turnover_2way")? {
            s.set_item("avg_daily_turnover_2way", tv2)?;
        }
        if !s.contains("avg_daily_turnover_1way")? {
            s.set_item("avg_daily_turnover_1way", 0.5 * tv2)?;
        }
        dict.set_item("summary", s)?;
    }
    Ok(())
}

pub(super) fn backtest_curve_from_dict(
    dict: &Bound<'_, PyDict>,
    name: &str,
    is_benchmark: bool,
) -> PyResult<BacktestCurve> {
    let dates = extract_string_vec(dict, "dates")?;
    let nav = extract_f64_vec(dict, "nav")?;
    let summary = dict.get_item("summary")?;
    let (sharpe, ann_return, max_drawdown) = match &summary {
        Some(s) => (
            safe_float(py_mapping_get_str(s, "sharpe")?),
            safe_float(py_mapping_get_str(s, "ann_return")?),
            safe_float(py_mapping_get_str(s, "max_drawdown")?),
        ),
        None => (None, None, None),
    };
    Ok(BacktestCurve {
        name: name.to_string(),
        dates,
        nav,
        sharpe,
        ann_return,
        max_drawdown,
        is_benchmark,
    })
}

pub(super) fn backtest_metrics_from_dict(
    dict: &Bound<'_, PyDict>,
    name: &str,
) -> PyResult<BacktestCurveMetricsInput> {
    let dates = extract_string_vec(dict, "dates")?;
    let returns = extract_f64_vec(dict, "returns")?;
    let summary = dict.get_item("summary")?;
    let default_active = (dates.len() as i64 - 1).max(0);
    let (active_days, total_return, ann_return, ann_vol, sharpe, max_drawdown, calmar, tv1, tv2) =
        match &summary {
            Some(s) => {
                let tv2 = safe_float(py_mapping_get_str(s, "avg_daily_turnover_2way")?)
                    .or_else(|| {
                        safe_float(py_mapping_get_str(s, "avg_daily_turnover").ok().flatten())
                    })
                    .unwrap_or(0.0);
                let tv1 = safe_float(py_mapping_get_str(s, "avg_daily_turnover_1way")?)
                    .unwrap_or(0.5 * tv2);
                let active_days = py_mapping_get_str(s, "active_days")?
                    .and_then(|v| v.extract::<i64>().ok())
                    .unwrap_or(default_active);
                (
                    active_days,
                    safe_float(py_mapping_get_str(s, "total_return")?),
                    safe_float(py_mapping_get_str(s, "ann_return")?),
                    safe_float(py_mapping_get_str(s, "ann_vol")?),
                    safe_float(py_mapping_get_str(s, "sharpe")?),
                    safe_float(py_mapping_get_str(s, "max_drawdown")?),
                    safe_float(py_mapping_get_str(s, "calmar")?),
                    tv1,
                    tv2,
                )
            }
            None => (default_active, None, None, None, None, None, None, 0.0, 0.0),
        };
    let turnover_1way_series = extract_f64_vec(dict, "turnover")
        .ok()
        .filter(|v| v.len() == dates.len())
        .map(|v| v.into_iter().map(|x| 0.5 * x).collect());
    let cash_ratio_series = extract_f64_vec(dict, "cash_ratio")
        .ok()
        .filter(|v| v.len() == dates.len());
    let n_holdings_series = extract_f64_vec(dict, "n_holdings")
        .ok()
        .filter(|v| v.len() == dates.len());
    Ok(BacktestCurveMetricsInput {
        name: name.to_string(),
        dates,
        returns,
        active_days,
        total_return,
        ann_return,
        ann_vol,
        sharpe,
        max_drawdown,
        calmar,
        avg_daily_turnover_1way: tv1,
        avg_daily_turnover_2way: tv2,
        turnover_1way_series,
        cash_ratio_series,
        n_holdings_series,
        n_eff: None,
        dsr_cum: None,
    })
}

pub(crate) fn new_backtest_result_from_mapping<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    name: Option<String>,
    booksize: f64,
    compound: bool,
) -> PyResult<Bound<'py, PyBacktestResult>> {
    let dict = PyDict::new(py);
    update_dict_from_mapping(&dict, data)?;
    normalize_summary_in_dict(&dict)?;
    Bound::new(
        py,
        PyBacktestResult::from_parts(dict.unbind(), name, booksize, compound),
    )
}

fn append_optional_backtest_cols(
    dict: &Bound<'_, PyDict>,
    fields: &mut Vec<Field>,
    arrays: &mut Vec<ArrayRef>,
) -> PyResult<()> {
    for opt_key in ["cost", "n_holdings", "cash_ratio"] {
        if let Some(val) = dict.get_item(opt_key)?
            && let Ok(list) = val.cast::<PyList>()
        {
            if opt_key == "n_holdings" {
                let mut ints: Option<Vec<i64>> = Some(Vec::with_capacity(list.len()));
                for item in list.iter() {
                    if let Ok(v) = item.extract::<i64>() {
                        if let Some(ref mut vec) = ints {
                            vec.push(v);
                        }
                    } else {
                        ints = None;
                        break;
                    }
                }
                if let Some(vec) = ints {
                    fields.push(Field::new(opt_key, DataType::Int64, false));
                    arrays.push(Arc::new(Int64Array::from(vec)));
                    continue;
                }
            }
            let floats: Vec<f64> = list
                .iter()
                .map(|x| x.extract::<f64>())
                .collect::<PyResult<_>>()?;
            fields.push(Field::new(opt_key, DataType::Float64, false));
            arrays.push(Arc::new(Float64Array::from(floats)));
        }
    }
    Ok(())
}

pub(super) fn build_backtest_record_batch(dict: &Bound<'_, PyDict>) -> PyResult<RecordBatch> {
    let dates = extract_string_vec(dict, "dates")?;
    let nav = extract_f64_vec(dict, "nav")?;
    let returns = extract_f64_vec(dict, "returns")?;
    let turnover = extract_f64_vec(dict, "turnover")?;
    let turnover_1way: Vec<f64> = turnover.iter().map(|&v| 0.5 * v).collect();
    let turnover_2way = turnover.clone();
    let dd = compute_drawdown(&nav);

    let mut fields = vec![
        Field::new("trade_date", DataType::Utf8, false),
        Field::new("nav", DataType::Float64, false),
        Field::new("return", DataType::Float64, false),
        Field::new("drawdown", DataType::Float64, false),
        Field::new("turnover", DataType::Float64, false),
        Field::new("turnover_1way", DataType::Float64, false),
        Field::new("turnover_2way", DataType::Float64, false),
    ];
    let mut arrays: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from_iter_values(
            dates.iter().map(String::as_str),
        )),
        Arc::new(Float64Array::from(nav)),
        Arc::new(Float64Array::from(returns)),
        Arc::new(Float64Array::from(dd)),
        Arc::new(Float64Array::from(turnover)),
        Arc::new(Float64Array::from(turnover_1way)),
        Arc::new(Float64Array::from(turnover_2way)),
    ];
    append_optional_backtest_cols(dict, &mut fields, &mut arrays)?;

    let schema = Arc::new(Schema::new(fields));
    RecordBatch::try_new(schema, arrays).map_err(|e| {
        PyValueError::new_err(format!("failed to build BacktestResult RecordBatch: {e}"))
    })
}

pub(super) fn build_backtest_pandas_record_batch(
    dict: &Bound<'_, PyDict>,
) -> PyResult<RecordBatch> {
    let dates = extract_string_vec(dict, "dates")?;
    let returns = extract_f64_vec(dict, "returns")?;
    let nav = extract_f64_vec(dict, "nav")?;
    let pnl = extract_f64_vec(dict, "pnl")?;
    let turnover = extract_f64_vec(dict, "turnover")?;
    let turnover_1way: Vec<f64> = turnover.iter().map(|&v| 0.5 * v).collect();
    let turnover_2way = turnover.clone();
    let dd = compute_drawdown(&nav);

    let mut fields = vec![
        Field::new("date", DataType::Utf8, false),
        Field::new("trade_date", DataType::Utf8, false),
        Field::new("returns", DataType::Float64, false),
        Field::new("return", DataType::Float64, false),
        Field::new("nav", DataType::Float64, false),
        Field::new("pnl", DataType::Float64, false),
        Field::new("turnover", DataType::Float64, false),
        Field::new("turnover_1way", DataType::Float64, false),
        Field::new("turnover_2way", DataType::Float64, false),
        Field::new("drawdown", DataType::Float64, false),
    ];
    let mut arrays: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from_iter_values(
            dates.iter().map(String::as_str),
        )),
        Arc::new(StringArray::from(dates)),
        Arc::new(Float64Array::from(returns.clone())),
        Arc::new(Float64Array::from(returns)),
        Arc::new(Float64Array::from(nav)),
        Arc::new(Float64Array::from(pnl)),
        Arc::new(Float64Array::from(turnover)),
        Arc::new(Float64Array::from(turnover_1way)),
        Arc::new(Float64Array::from(turnover_2way)),
        Arc::new(Float64Array::from(dd)),
    ];
    append_optional_backtest_cols(dict, &mut fields, &mut arrays)?;

    let schema = Arc::new(Schema::new(fields));
    RecordBatch::try_new(schema, arrays)
        .map_err(|e| PyValueError::new_err(format!("BacktestResult.to_pandas failed: {e}")))
}

pub(super) fn build_periodic_table_batch(
    py: Python<'_>,
    dict: &Bound<'_, PyDict>,
    freq: &str,
    benchmark: Option<&Bound<'_, PyAny>>,
    periods_per_year: f64,
) -> PyResult<RecordBatch> {
    if !periods_per_year.is_finite() || periods_per_year <= 0.0 {
        return Err(PyValueError::new_err(format!(
            "periods_per_year must be finite > 0.0 (got {periods_per_year})"
        )));
    }
    let pfreq = match freq.to_ascii_uppercase().as_str() {
        "M" | "ME" | "MONTHLY" => alfars_diag::tearsheet_metrics::PeriodicFreq::Monthly,
        "W" | "W-FRI" | "WEEKLY" => alfars_diag::tearsheet_metrics::PeriodicFreq::Weekly,
        "Y" | "YE" | "A" | "YEARLY" => alfars_diag::tearsheet_metrics::PeriodicFreq::Yearly,
        other => {
            return Err(PyValueError::new_err(format!(
                "periodic_table freq must be 'M', 'W', or 'Y' (got {other:?})"
            )));
        }
    };
    let metrics = backtest_metrics_from_dict(dict, "Strategy")?;
    let naive_dates = parse_ymd_dates(&metrics.dates);
    let bm_aligned = extract_aligned_benchmark_returns(py, &metrics.dates, benchmark)?;
    let input = alfars_diag::tearsheet_metrics::BacktestSeriesInput {
        dates: &naive_dates,
        returns: &metrics.returns,
        turnover_1way: metrics.turnover_1way_series.as_deref(),
        cash_ratio: metrics.cash_ratio_series.as_deref(),
        n_holdings: metrics.n_holdings_series.as_deref(),
    };
    let rows = alfars_diag::tearsheet_metrics::compute_periodic_table(
        &input,
        pfreq,
        bm_aligned.as_deref(),
        periods_per_year,
    );
    let has_bm = bm_aligned.is_some();
    let mut fields = vec![
        Field::new("period", DataType::Utf8, false),
        Field::new("n_days", DataType::Int64, false),
        Field::new("ret", DataType::Float64, true),
        Field::new("vol_ann", DataType::Float64, true),
        Field::new("mdd", DataType::Float64, true),
        Field::new("to_1way_mean", DataType::Float64, true),
        Field::new("cash_mean", DataType::Float64, true),
    ];
    let mut arrays: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from_iter_values(
            rows.iter().map(|r| r.period.as_str()),
        )),
        Arc::new(Int64Array::from_iter_values(
            rows.iter().map(|r| r.n_days as i64),
        )),
        Arc::new(Float64Array::from_iter(
            rows.iter().map(|r| r.ret.is_finite().then_some(r.ret)),
        )),
        Arc::new(Float64Array::from_iter(
            rows.iter()
                .map(|r| r.vol_ann.is_finite().then_some(r.vol_ann)),
        )),
        Arc::new(Float64Array::from_iter(
            rows.iter().map(|r| r.mdd.is_finite().then_some(r.mdd)),
        )),
        Arc::new(Float64Array::from_iter(
            rows.iter()
                .map(|r| r.to_1way_mean.is_finite().then_some(r.to_1way_mean)),
        )),
        Arc::new(Float64Array::from_iter(
            rows.iter()
                .map(|r| r.cash_mean.is_finite().then_some(r.cash_mean)),
        )),
    ];
    if has_bm {
        fields.push(Field::new("bm_ret", DataType::Float64, true));
        fields.push(Field::new("active_ret", DataType::Float64, true));
        fields.push(Field::new("beat_bm", DataType::Boolean, true));
        arrays.push(Arc::new(Float64Array::from_iter(
            rows.iter()
                .map(|r| r.bm_ret.is_finite().then_some(r.bm_ret)),
        )));
        arrays.push(Arc::new(Float64Array::from_iter(
            rows.iter()
                .map(|r| r.active_ret.is_finite().then_some(r.active_ret)),
        )));
        arrays.push(Arc::new(BooleanArray::from_iter(
            rows.iter().map(|r| r.beat_bm),
        )));
    }
    RecordBatch::try_new(Arc::new(Schema::new(fields)), arrays)
        .map_err(|e| PyValueError::new_err(format!("periodic_table RecordBatch: {e}")))
}

pub(super) fn build_monthly_matrix_batch(dict: &Bound<'_, PyDict>) -> PyResult<RecordBatch> {
    let metrics = backtest_metrics_from_dict(dict, "Strategy")?;
    let naive_dates = parse_ymd_dates(&metrics.dates);
    let input = alfars_diag::tearsheet_metrics::BacktestSeriesInput {
        dates: &naive_dates,
        returns: &metrics.returns,
        turnover_1way: None,
        cash_ratio: None,
        n_holdings: None,
    };
    let rows = alfars_diag::tearsheet_metrics::compute_monthly_matrix(&input);
    const MONTH_NAMES: [&str; 12] = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    let mut fields = vec![Field::new("year", DataType::Int64, false)];
    let mut arrays: Vec<ArrayRef> = vec![Arc::new(Int64Array::from_iter_values(
        rows.iter().map(|r| i64::from(r.year)),
    ))];
    for (m_idx, &m_name) in MONTH_NAMES.iter().enumerate() {
        fields.push(Field::new(m_name, DataType::Float64, true));
        arrays
            .push(Arc::new(Float64Array::from_iter(rows.iter().map(|r| {
                r.months[m_idx].is_finite().then_some(r.months[m_idx])
            }))));
    }
    fields.push(Field::new("YTD", DataType::Float64, true));
    arrays.push(Arc::new(Float64Array::from_iter(
        rows.iter().map(|r| r.ytd.is_finite().then_some(r.ytd)),
    )));
    RecordBatch::try_new(Arc::new(Schema::new(fields)), arrays)
        .map_err(|e| PyValueError::new_err(format!("monthly_matrix RecordBatch: {e}")))
}

pub(super) fn build_rolling_metrics_batch(
    py: Python<'_>,
    dict: &Bound<'_, PyDict>,
    window: i64,
    benchmark: Option<&Bound<'_, PyAny>>,
    rf: Option<&Bound<'_, PyAny>>,
    periods_per_year: f64,
) -> PyResult<RecordBatch> {
    if window < 2 {
        return Err(PyValueError::new_err(format!(
            "rolling_metrics window must be >= 2 (got {window})"
        )));
    }
    let window_usize = usize::try_from(window).map_err(|_| {
        PyValueError::new_err(format!(
            "rolling_metrics window out of range (got {window})"
        ))
    })?;
    if !periods_per_year.is_finite() || periods_per_year <= 0.0 {
        return Err(PyValueError::new_err(format!(
            "periods_per_year must be finite > 0.0 (got {periods_per_year})"
        )));
    }
    let metrics = backtest_metrics_from_dict(dict, "Strategy")?;
    let naive_dates = parse_ymd_dates(&metrics.dates);
    let bm_aligned = extract_aligned_benchmark_returns(py, &metrics.dates, benchmark)?;
    let rf_vec = extract_rf_per_period(rf, &metrics.dates, periods_per_year)?;
    let input = alfars_diag::tearsheet_metrics::BacktestSeriesInput {
        dates: &naive_dates,
        returns: &metrics.returns,
        turnover_1way: metrics.turnover_1way_series.as_deref(),
        cash_ratio: metrics.cash_ratio_series.as_deref(),
        n_holdings: metrics.n_holdings_series.as_deref(),
    };
    let rows = alfars_diag::tearsheet_metrics::compute_rolling_metrics(
        &input,
        window_usize,
        bm_aligned.as_deref(),
        &rf_vec,
        periods_per_year,
    );
    let has_bm = bm_aligned.is_some();
    let mut fields = vec![
        Field::new("date", DataType::Utf8, false),
        Field::new("ret", DataType::Float64, true),
        Field::new("vol_ann", DataType::Float64, true),
        Field::new("sharpe", DataType::Float64, true),
        Field::new("mdd", DataType::Float64, true),
    ];
    let mut arrays: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from_iter_values(
            rows.iter().map(|r| r.date.as_str()),
        )),
        Arc::new(Float64Array::from_iter(
            rows.iter().map(|r| r.ret.is_finite().then_some(r.ret)),
        )),
        Arc::new(Float64Array::from_iter(
            rows.iter()
                .map(|r| r.vol_ann.is_finite().then_some(r.vol_ann)),
        )),
        Arc::new(Float64Array::from_iter(
            rows.iter()
                .map(|r| r.sharpe.is_finite().then_some(r.sharpe)),
        )),
        Arc::new(Float64Array::from_iter(
            rows.iter().map(|r| r.mdd.is_finite().then_some(r.mdd)),
        )),
    ];
    if has_bm {
        fields.push(Field::new("active_ret", DataType::Float64, true));
        fields.push(Field::new("ir", DataType::Float64, true));
        fields.push(Field::new("beta", DataType::Float64, true));
        arrays.push(Arc::new(Float64Array::from_iter(
            rows.iter()
                .map(|r| r.active_ret.is_finite().then_some(r.active_ret)),
        )));
        arrays.push(Arc::new(Float64Array::from_iter(
            rows.iter().map(|r| r.ir.is_finite().then_some(r.ir)),
        )));
        arrays.push(Arc::new(Float64Array::from_iter(
            rows.iter().map(|r| r.beta.is_finite().then_some(r.beta)),
        )));
    }
    RecordBatch::try_new(Arc::new(Schema::new(fields)), arrays)
        .map_err(|e| PyValueError::new_err(format!("rolling_metrics RecordBatch: {e}")))
}

pub(super) fn extract_rf_per_period(
    rf: Option<&Bound<'_, PyAny>>,
    dates: &[String],
    periods_per_year: f64,
) -> PyResult<Vec<f64>> {
    if !periods_per_year.is_finite() || periods_per_year <= 0.0 {
        return Err(PyValueError::new_err(format!(
            "periods_per_year must be finite > 0.0 (got {periods_per_year})"
        )));
    }
    let Some(obj) = rf else {
        return Ok(Vec::new());
    };
    if obj.is_none() {
        return Ok(Vec::new());
    }
    if obj.is_instance_of::<PyBool>()
        || obj.is_instance_of::<PyString>()
        || obj.is_instance_of::<PyBytes>()
    {
        return Err(PyTypeError::new_err(
            "rf must be a float, a per-period float sequence, or a date-keyed Mapping[date, float]",
        ));
    }
    if let Ok(v) = obj.extract::<f64>() {
        if !v.is_finite() {
            return Err(PyValueError::new_err("rf must be finite"));
        }
        return Ok(vec![v / periods_per_year]);
    }
    // Python dict or Mapping: align per-period risk-free values by canonical YYYY-MM-DD date key.
    if obj.is_instance_of::<PyDict>() || (obj.hasattr("items")? && obj.hasattr("get")?) {
        let items = obj.call_method0("items")?;
        let mut by_date: HashMap<String, f64> = HashMap::new();
        for entry in items.try_iter()? {
            let pair = entry?;
            let (k, v): (Bound<'_, PyAny>, Bound<'_, PyAny>) = pair.extract()?;
            let key_iso = normalize_naive_date(&k, "rf")?
                .format("%Y-%m-%d")
                .to_string();
            if v.is_instance_of::<PyBool>() {
                return Err(PyTypeError::new_err(
                    "rf mapping values must be finite floats, not bool",
                ));
            }
            let val: f64 = v
                .extract()
                .map_err(|_| PyTypeError::new_err("rf mapping values must be finite floats"))?;
            if !val.is_finite() {
                return Err(PyValueError::new_err(format!(
                    "rf value for date {key_iso:?} must be finite (got {val})"
                )));
            }
            by_date.insert(key_iso, val);
        }
        return Ok(dates
            .iter()
            .map(|d| by_date.get(d).copied().unwrap_or(f64::NAN))
            .collect());
    }
    let mut vals = Vec::with_capacity(dates.len());
    for (idx, item) in obj.try_iter()?.enumerate() {
        let elem = item?;
        if elem.is_instance_of::<PyBool>() {
            return Err(PyTypeError::new_err(
                "rf sequence values must be finite floats, not bool",
            ));
        }
        let val: f64 = elem
            .extract()
            .map_err(|_| PyTypeError::new_err("rf sequence values must be numeric floats"))?;
        if !val.is_finite() {
            return Err(PyValueError::new_err(format!(
                "rf[{idx}] must be finite (got {val})"
            )));
        }
        vals.push(val);
    }
    if !dates.is_empty() && !vals.is_empty() && vals.len() != 1 && vals.len() != dates.len() {
        return Err(PyValueError::new_err(format!(
            "rf sequence length ({}) does not match dates length ({})",
            vals.len(),
            dates.len()
        )));
    }
    Ok(vals)
}

pub(super) fn extract_aligned_benchmark_returns(
    py: Python<'_>,
    dates: &[String],
    benchmark: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<Vec<f64>>> {
    let Some(bm_any) = benchmark else {
        return Ok(None);
    };
    if bm_any.is_none() {
        return Ok(None);
    }
    let bm_dict: Bound<'_, PyDict> = if let Ok(bm_res) = bm_any.cast::<PyBacktestResult>() {
        bm_res.borrow().as_dict(py).clone()
    } else if let Ok(d) = bm_any.cast::<PyDict>() {
        d.clone()
    } else {
        let wrapped = new_backtest_result_from_mapping(py, bm_any, None, 1.0, true)?;
        wrapped.borrow().as_dict(py).clone()
    };
    let bm_dates = extract_string_vec(&bm_dict, "dates")?;
    let bm_rets = extract_f64_vec(&bm_dict, "returns")?;
    let map: HashMap<&str, f64> = bm_dates
        .iter()
        .zip(bm_rets.iter())
        .map(|(d, &r)| (d.as_str(), r))
        .collect();
    let aligned: Vec<f64> = dates
        .iter()
        .map(|d| map.get(d.as_str()).copied().unwrap_or(f64::NAN))
        .collect();
    Ok(Some(aligned))
}
