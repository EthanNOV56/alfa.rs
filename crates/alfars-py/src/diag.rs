use chrono::Datelike;
use numpy::IntoPyArray;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyString};

use alfars_core::time::{Date, TradingDate};

use super::conversions::*;

// ---------------------------------------------------------------------------
// ADR-016 Stage 3: Stateless pure-compute diagnostic Python entrypoints
// ---------------------------------------------------------------------------

fn extract_1d_or_2d_f64(
    obj: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<(bool, usize, usize, Vec<f64>)> {
    if obj.is_instance_of::<PyString>() || obj.is_instance_of::<PyBytes>() {
        return Err(PyTypeError::new_err(format!(
            "{name} must be a 1D or 2D float array or sequence"
        )));
    }
    if let Ok(arr) = obj.extract::<numpy::PyReadonlyArray2<f64>>() {
        let view = arr.as_array();
        let (rows, cols) = view.dim();
        return Ok((true, rows, cols, view.iter().copied().collect()));
    }
    if let Ok(arr) = obj.extract::<numpy::PyReadonlyArray2<f32>>() {
        let view = arr.as_array();
        let (rows, cols) = view.dim();
        return Ok((
            true,
            rows,
            cols,
            view.iter().map(|&v| f64::from(v)).collect(),
        ));
    }
    if let Ok(arr) = obj.extract::<numpy::PyReadonlyArray2<i64>>() {
        let view = arr.as_array();
        let (rows, cols) = view.dim();
        return Ok((true, rows, cols, view.iter().map(|&v| v as f64).collect()));
    }
    if let Ok(arr) = obj.extract::<numpy::PyReadonlyArray2<i32>>() {
        let view = arr.as_array();
        let (rows, cols) = view.dim();
        return Ok((
            true,
            rows,
            cols,
            view.iter().map(|&v| f64::from(v)).collect(),
        ));
    }
    if let Ok(arr) = obj.extract::<numpy::PyReadonlyArray1<f64>>() {
        let view = arr.as_array();
        return Ok((false, 1, view.len(), view.iter().copied().collect()));
    }
    if let Ok(arr) = obj.extract::<numpy::PyReadonlyArray1<f32>>() {
        let view = arr.as_array();
        return Ok((
            false,
            1,
            view.len(),
            view.iter().map(|&v| f64::from(v)).collect(),
        ));
    }
    if let Ok(arr) = obj.extract::<numpy::PyReadonlyArray1<i64>>() {
        let view = arr.as_array();
        return Ok((
            false,
            1,
            view.len(),
            view.iter().map(|&v| v as f64).collect(),
        ));
    }
    if let Ok(arr) = obj.extract::<numpy::PyReadonlyArray1<i32>>() {
        let view = arr.as_array();
        return Ok((
            false,
            1,
            view.len(),
            view.iter().map(|&v| f64::from(v)).collect(),
        ));
    }
    if let Ok(ndim) = obj.getattr("ndim").and_then(|v| v.extract::<usize>())
        && ndim != 1
        && ndim != 2
    {
        return Err(PyValueError::new_err(format!(
            "{name} must be a 1D or 2D float array or sequence (got {ndim}D)"
        )));
    }
    let items: Vec<Bound<'_, PyAny>> = obj
        .try_iter()
        .map_err(|_| {
            PyTypeError::new_err(format!("{name} must be a 1D or 2D float array or sequence"))
        })?
        .collect::<PyResult<_>>()?;
    let Some(first) = items.first() else {
        return Ok((false, 0, 0, Vec::new()));
    };
    if !first.is_instance_of::<PyString>()
        && !first.is_instance_of::<PyBytes>()
        && first.try_iter().is_ok()
    {
        let (rows, cols, flat) = extract_2d_f64(obj, name)?;
        return Ok((true, rows, cols, flat));
    }
    let mut vals = Vec::with_capacity(items.len());
    for elem in items {
        if elem.is_instance_of::<PyBool>() {
            return Err(PyTypeError::new_err(format!(
                "{name} entries must be floats, not bool"
            )));
        }
        let v: f64 = elem
            .extract()
            .map_err(|_| PyTypeError::new_err(format!("{name} entries must be numeric floats")))?;
        vals.push(v);
    }
    let n = vals.len();
    Ok((false, 1, n, vals))
}

fn yearly_ic_to_py<'py>(
    py: Python<'py>,
    summary: &alfars_diag::YearlyRankIc,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("days", summary.days)?;
    d.set_item("mean_rank_ic", summary.mean_rank_ic)?;
    d.set_item("ann_icir", summary.ann_icir)?;
    d.set_item("win_rate", summary.win_rate)?;
    Ok(d)
}

/// Evaluate cross-sectional Spearman Rank IC, Newey-West/Bartlett HAC inference, and lag-1 rank autocorrelation.
///
/// Accepts matching 2D ``(T, N)`` or 1D ``(N,)`` float64 NumPy arrays or nested sequences for
/// ``factor`` and ``forward_returns``. Non-finite cells are excluded pairwise per cross-section,
/// signed zeros (``-0.0`` and ``+0.0``) tie identically, and asymptotic Newey-West/Bartlett HAC
/// fails closed on non-positive long-run variance or insufficient observations.
#[pyfunction]
#[pyo3(signature = (factor, forward_returns, *, lag=0, horizon=1, oos_start=None, dates=None))]
pub(crate) fn evaluate_rank_ic<'py>(
    py: Python<'py>,
    factor: &Bound<'py, PyAny>,
    forward_returns: &Bound<'py, PyAny>,
    lag: i64,
    horizon: i64,
    oos_start: Option<&Bound<'py, PyAny>>,
    dates: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    if lag < 0 {
        return Err(PyValueError::new_err(format!(
            "lag must be >= 0 (got {lag})"
        )));
    }
    if horizon < 1 {
        return Err(PyValueError::new_err(format!(
            "horizon must be >= 1 (got {horizon})"
        )));
    }
    let lag_usize = usize::try_from(lag)
        .map_err(|_| PyValueError::new_err(format!("lag out of range (got {lag})")))?;
    let horizon_usize = usize::try_from(horizon)
        .map_err(|_| PyValueError::new_err(format!("horizon out of range (got {horizon})")))?;

    let (f_is_2d, n_dates, n_assets, f_flat) = extract_1d_or_2d_f64(factor, "factor")?;
    let (r_is_2d, r_dates, r_assets, r_flat) =
        extract_1d_or_2d_f64(forward_returns, "forward_returns")?;
    if f_is_2d != r_is_2d || (n_dates, n_assets) != (r_dates, r_assets) {
        return Err(PyValueError::new_err(format!(
            "forward_returns shape ({r_dates}, {r_assets}) does not match factor shape ({n_dates}, {n_assets})"
        )));
    }
    if n_dates == 0 || n_assets < 2 {
        return Err(PyValueError::new_err(format!(
            "factor and forward_returns require T >= 1 and N >= 2 (got T={n_dates}, N={n_assets})"
        )));
    }

    let parsed_dates: Option<Vec<TradingDate>> = match dates {
        None => None,
        Some(obj) if obj.is_none() => None,
        Some(obj) => {
            if obj.is_instance_of::<PyString>() || obj.is_instance_of::<PyBytes>() {
                return Err(PyTypeError::new_err(
                    "dates must be a sequence of date-like values",
                ));
            }
            let mut out = Vec::with_capacity(n_dates);
            for item in obj.try_iter()? {
                let nd = normalize_naive_date(&item?, "dates")?;
                let d = Date::from_civil(nd.year(), nd.month() as u8, nd.day() as u8)
                    .ok_or_else(|| PyValueError::new_err("dates entry out of civil Date range"))?;
                out.push(TradingDate::from(d));
            }
            if out.len() != n_dates {
                return Err(PyValueError::new_err(format!(
                    "dates length ({}) does not match T ({n_dates})",
                    out.len()
                )));
            }
            Some(out)
        }
    };

    let parsed_oos: Option<Date> = match oos_start {
        None => None,
        Some(obj) if obj.is_none() => None,
        Some(obj) => {
            if parsed_dates.is_none() {
                return Err(PyValueError::new_err(
                    "oos_start requires dates to be provided",
                ));
            }
            let nd = normalize_naive_date(obj, "oos_start")?;
            let d = Date::from_civil(nd.year(), nd.month() as u8, nd.day() as u8)
                .ok_or_else(|| PyValueError::new_err("oos_start out of civil Date range"))?;
            Some(d)
        }
    };

    let mut daily_ic = vec![f64::NAN; n_dates];
    let mut valid_ics = Vec::with_capacity(n_dates);
    let mut is_ics = Vec::new();
    let mut oos_ics = Vec::new();
    let oos_td = parsed_oos.map(TradingDate::from);

    for t in 0..n_dates {
        let off = t * n_assets;
        let ic_opt =
            alfars_diag::rank_ic(&f_flat[off..off + n_assets], &r_flat[off..off + n_assets]);
        if let Some(val) = ic_opt {
            daily_ic[t] = val;
            valid_ics.push(val);
            if let (Some(split), Some(ds)) = (oos_td, parsed_dates.as_ref()) {
                if ds[t] < split {
                    is_ics.push(val);
                } else {
                    oos_ics.push(val);
                }
            }
        }
    }

    let scored_days = valid_ics.len();
    let (mean_ic, std_ic, icir, ann_icir, t_stat, pos_rate) = if scored_days == 0 {
        (f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN)
    } else {
        let slice_sum = alfars_diag::summarize_ic_slice(&valid_ics, horizon_usize);
        let mean = slice_sum.mean_rank_ic;
        let pos = slice_sum.win_rate;
        if scored_days < 2 {
            (mean, f64::NAN, f64::NAN, f64::NAN, f64::NAN, pos)
        } else {
            let nf = scored_days as f64;
            let var = valid_ics.iter().map(|&x| (x - mean).powi(2)).sum::<f64>()
                / ((scored_days - 1) as f64);
            let sd = var.max(0.0).sqrt();
            let icir_val = if sd > 1e-12 { mean / sd } else { 0.0 };
            let t_iid = if sd > 1e-12 {
                mean / (sd / nf.sqrt())
            } else {
                0.0
            };
            (mean, sd, icir_val, slice_sum.ann_icir, t_iid, pos)
        }
    };

    let (t_stat_hac, hac_se, hac_p_value, hac_failure) =
        match alfars_diag::hac_inference(&valid_ics, lag_usize) {
            Ok(res) => (
                res.statistic,
                res.standard_error,
                res.raw_two_sided_p_value,
                None,
            ),
            Err(reason) => (f64::NAN, f64::NAN, f64::NAN, Some(format!("{reason:?}"))),
        };

    let rank_autocorr_lag1 = if n_dates >= 2 {
        let dates_td: Vec<TradingDate> = match &parsed_dates {
            Some(ds) => ds.clone(),
            None => (0..n_dates)
                .map(|d| TradingDate::from_days(19_000 + d as u64))
                .collect(),
        };
        let valid_mask: Vec<bool> = f_flat.iter().map(|v| v.is_finite()).collect();
        let ac = alfars_diag::summarize_rank_autocorr(
            &dates_td,
            &f_flat,
            &valid_mask,
            n_dates,
            n_assets,
            0,
            1,
            parsed_oos,
        );
        if ac.lag_1_scored_days > 0 {
            ac.lag_1_mean
        } else {
            f64::NAN
        }
    } else {
        f64::NAN
    };

    let out = PyDict::new(py);
    out.set_item("daily_ic", daily_ic.into_pyarray(py))?;
    out.set_item("mean_ic", mean_ic)?;
    out.set_item("std_ic", std_ic)?;
    out.set_item("icir", icir)?;
    out.set_item("ann_icir", ann_icir)?;
    out.set_item("t_stat", t_stat)?;
    out.set_item("t_stat_hac", t_stat_hac)?;
    out.set_item("hac_se", hac_se)?;
    out.set_item("hac_p_value", hac_p_value)?;
    out.set_item("hac_failure", hac_failure)?;
    out.set_item("scored_days", scored_days)?;
    out.set_item("pos_rate", pos_rate)?;
    out.set_item("rank_autocorr_lag1", rank_autocorr_lag1)?;
    if parsed_oos.is_some() {
        let is_sum = alfars_diag::summarize_ic_slice(&is_ics, horizon_usize);
        let oos_sum = alfars_diag::summarize_ic_slice(&oos_ics, horizon_usize);
        out.set_item("is_summary", yearly_ic_to_py(py, &is_sum)?)?;
        out.set_item("oos_summary", yearly_ic_to_py(py, &oos_sum)?)?;
    }
    Ok(out)
}

/// Evaluate stateless multiple-testing diagnostics: BH/BY step-up FDR, Deflated Sharpe Ratio (DSR),
/// and CSCV Probability of Backtest Overfitting (PBO).
///
/// Provide at least one of:
/// - ``pvalues``: 1D float sequence/array (NaN/±Inf preserved as NaN) for ``method="bh" | "by"`` FDR.
/// - ``returns``: 1D float periodic return sequence/array for Bailey & López de Prado DSR.
/// - ``strategy_returns``: 2D ``(T, N)`` float matrix (``T >= 2 * n_subperiods``, ``N >= 2``) for CSCV-PBO.
#[pyfunction]
#[pyo3(signature = (
    *,
    pvalues=None,
    method="bh",
    returns=None,
    n_trials=1,
    sr_trials_std_ann=None,
    periods_per_year=252.0,
    strategy_returns=None,
    n_subperiods=16,
    max_combos=2000,
    seed=0,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "Top-level stateless PyO3 multiple-testing entrypoint spans FDR, DSR, and CSCV-PBO options"
)]
pub(crate) fn evaluate_multiple_testing<'py>(
    py: Python<'py>,
    pvalues: Option<&Bound<'py, PyAny>>,
    method: &str,
    returns: Option<&Bound<'py, PyAny>>,
    n_trials: i64,
    sr_trials_std_ann: Option<f64>,
    periods_per_year: f64,
    strategy_returns: Option<&Bound<'py, PyAny>>,
    n_subperiods: i64,
    max_combos: i64,
    seed: i64,
) -> PyResult<Bound<'py, PyDict>> {
    let pvalues = pvalues.filter(|o| !o.is_none());
    let returns = returns.filter(|o| !o.is_none());
    let strategy_returns = strategy_returns.filter(|o| !o.is_none());
    if pvalues.is_none() && returns.is_none() && strategy_returns.is_none() {
        return Err(PyValueError::new_err(
            "at least one of pvalues, returns, or strategy_returns must be provided",
        ));
    }
    if !matches!(method, "bh" | "by") {
        return Err(PyValueError::new_err(format!(
            "method must be 'bh' or 'by' (got {method:?})"
        )));
    }
    if !periods_per_year.is_finite() || periods_per_year <= 0.0 {
        return Err(PyValueError::new_err(format!(
            "periods_per_year must be finite > 0.0 (got {periods_per_year})"
        )));
    }
    if n_trials < 1 {
        return Err(PyValueError::new_err(format!(
            "n_trials must be >= 1 (got {n_trials})"
        )));
    }
    if let Some(s) = sr_trials_std_ann
        && (!s.is_finite() || s < 0.0)
    {
        return Err(PyValueError::new_err(format!(
            "sr_trials_std_ann must be finite >= 0.0 (got {s})"
        )));
    }
    if n_subperiods < 2 || n_subperiods % 2 != 0 {
        return Err(PyValueError::new_err(format!(
            "n_subperiods must be an even integer >= 2 (got {n_subperiods})"
        )));
    }
    if max_combos < 1 {
        return Err(PyValueError::new_err(format!(
            "max_combos must be >= 1 (got {max_combos})"
        )));
    }
    if seed < 0 {
        return Err(PyValueError::new_err(format!(
            "seed must be >= 0 (got {seed})"
        )));
    }

    let n_trials_u =
        usize::try_from(n_trials).map_err(|_| PyValueError::new_err("n_trials out of range"))?;
    let n_sub_u = usize::try_from(n_subperiods)
        .map_err(|_| PyValueError::new_err("n_subperiods out of range"))?;
    let max_combos_u = usize::try_from(max_combos)
        .map_err(|_| PyValueError::new_err("max_combos out of range"))?;
    let seed_u = u64::try_from(seed).map_err(|_| PyValueError::new_err("seed out of range"))?;

    let out = PyDict::new(py);

    if let Some(pv_obj) = pvalues {
        let pvals = extract_1d_f64(pv_obj, "pvalues")?;
        for (idx, &p) in pvals.iter().enumerate() {
            if p.is_finite() && !(0.0..=1.0).contains(&p) {
                return Err(PyValueError::new_err(format!(
                    "pvalues[{idx}] must be in [0.0, 1.0] (got {p})"
                )));
            }
        }
        let qvals = if method == "bh" {
            alfars_diag::bh_fdr_nan_safe(&pvals)
        } else {
            alfars_diag::by_fdr_nan_safe(&pvals)
        };
        out.set_item("fdr_method", method)?;
        out.set_item("qvalues", qvals.into_pyarray(py))?;
    }

    if let Some(ret_obj) = returns {
        let rets = extract_1d_f64(ret_obj, "returns")?;
        let dsr = alfars_diag::deflated_sharpe_ratio(
            &rets,
            n_trials_u,
            &[],
            periods_per_year,
            sr_trials_std_ann,
        );
        let dsr_dict = PyDict::new(py);
        dsr_dict.set_item("dsr", dsr.dsr)?;
        dsr_dict.set_item("sr_ann", dsr.sr_ann)?;
        dsr_dict.set_item("sr_benchmark_ann", dsr.sr_benchmark_ann)?;
        dsr_dict.set_item("skew", dsr.skew)?;
        dsr_dict.set_item("excess_kurtosis", dsr.excess_kurtosis)?;
        dsr_dict.set_item("n_obs", dsr.n_obs)?;
        dsr_dict.set_item("n_trials", dsr.n_trials)?;
        out.set_item("dsr", dsr_dict)?;
    }

    if let Some(mat_obj) = strategy_returns {
        let (n_periods, n_strategies, flat) = extract_2d_f64(mat_obj, "strategy_returns")?;
        if n_strategies < 2 {
            return Err(PyValueError::new_err(format!(
                "strategy_returns requires N >= 2 strategies (got shape ({n_periods}, {n_strategies}))"
            )));
        }
        let min_periods = n_sub_u.saturating_mul(2);
        if n_periods < min_periods {
            return Err(PyValueError::new_err(format!(
                "strategy_returns requires T >= 2 * n_subperiods ({min_periods}), got T={n_periods}"
            )));
        }
        let mut strat_mat = vec![Vec::with_capacity(n_periods); n_strategies];
        for t in 0..n_periods {
            let off = t * n_strategies;
            for (s, row) in strat_mat.iter_mut().enumerate() {
                row.push(flat[off + s]);
            }
        }
        let pbo = alfars_diag::probability_of_backtest_overfitting(
            &strat_mat,
            n_sub_u,
            max_combos_u,
            seed_u,
            &[],
            periods_per_year,
        );
        let pbo_dict = PyDict::new(py);
        pbo_dict.set_item("pbo", pbo.pbo)?;
        pbo_dict.set_item("logit_median", pbo.logit_median)?;
        pbo_dict.set_item("logit_mean", pbo.logit_mean)?;
        pbo_dict.set_item("n_combos", pbo.n_combos)?;
        pbo_dict.set_item("n_subperiods", pbo.n_subperiods)?;
        pbo_dict.set_item("n_strategies", pbo.n_strategies)?;
        out.set_item("pbo", pbo_dict)?;
    }

    Ok(out)
}
