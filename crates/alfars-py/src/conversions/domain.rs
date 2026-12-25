//! Domain-specific Python-to-Rust parsers and report-dict projections (signals,
//! masks, multipliers, warmups, fee schedules, quantile & explicit reports).

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyString};

use alfars_lab::FactorValueRecord;

use super::arrays::serde_to_py_dict;
use super::errors::lab_err;
use super::time::fmt_trading_day;
use crate::factor::PyFactor;
use crate::ns::PyOnlineExpertResult;
use crate::strat::{
    PyStratLgbmResearch, PyStratLinearResearch, PyStratNeuralResearch, PyStratPreview,
};

pub(crate) fn resolve_ic_source(
    report: &Bound<'_, PyAny>,
    ic_source: &str,
) -> PyResult<&'static str> {
    match ic_source {
        "open" => Ok("open"),
        "vwap" => Ok("vwap"),
        "close" => Ok("close"),
        "auto" => {
            let exec_str = if let Ok(d) = report.cast::<PyDict>() {
                d.get_item("execution")?
                    .and_then(|v| v.extract::<String>().ok())
            } else if let Ok(v) = report.call_method1("get", ("execution",)) {
                if v.is_none() {
                    None
                } else {
                    v.extract::<String>().ok()
                }
            } else {
                None
            };
            match exec_str.as_deref() {
                Some("open") => Ok("open"),
                Some("close") => Ok("close"),
                _ => Ok("vwap"),
            }
        }
        other => Err(PyValueError::new_err(format!(
            "unknown ic_source {other:?} (expected 'auto', 'open', 'vwap', or 'close')"
        ))),
    }
}

pub(crate) fn extract_tearsheet_data(
    report: &Bound<'_, PyDict>,
    ic_source: &str,
) -> PyResult<alfars_lab::execution::tearsheet::TearsheetData> {
    let eff_source = resolve_ic_source(report.as_any(), ic_source)?;
    let ic_key = match eff_source {
        "open" => "rank_ic_open",
        "vwap" => "rank_ic_vwap",
        "close" => "rank_ic_close",
        _ => "rank_ic_vwap",
    };
    let ic_any = report
        .get_item(ic_key)?
        .ok_or_else(|| PyValueError::new_err(format!("report missing {ic_key:?}")))?;
    let ic_dict = ic_any.cast::<PyDict>()?;
    let horizon: usize = ic_dict
        .get_item("horizon")?
        .and_then(|v| v.extract::<usize>().ok())
        .or_else(|| {
            report
                .get_item("ic_horizon")
                .ok()
                .flatten()
                .and_then(|v| v.extract::<usize>().ok())
        })
        .unwrap_or(1);
    let ic_dates: Vec<String> = ic_dict
        .get_item("dates")?
        .ok_or_else(|| {
            PyValueError::new_err(
                "report has no RankIC series; call backtest_quantiles(..., return_series=True)",
            )
        })?
        .extract()?;
    let daily_ic: Vec<f64> = ic_dict
        .get_item("daily_ic")?
        .ok_or_else(|| {
            PyValueError::new_err(
                "report has no daily_ic series; call backtest_quantiles(..., return_series=True)",
            )
        })?
        .extract()?;
    let nav_dates: Vec<String> = report
        .get_item("series_dates")?
        .ok_or_else(|| {
            PyValueError::new_err(
                "report has no series_dates; call backtest_quantiles(..., return_series=True)",
            )
        })?
        .extract()?;
    let groups: usize = report
        .get_item("groups")?
        .ok_or_else(|| PyValueError::new_err("report missing 'groups'"))?
        .extract()?;
    let deciles_any = report
        .get_item("deciles")?
        .or(report.get_item("quantiles")?)
        .ok_or_else(|| PyValueError::new_err("report missing 'deciles'"))?;
    let deciles_dict = deciles_any.cast::<PyDict>()?;
    let mut deciles = Vec::with_capacity(groups);
    for g in 1..=groups {
        let key = format!("Q{g}");
        let g_any = deciles_dict
            .get_item(&key)?
            .ok_or_else(|| PyValueError::new_err(format!("report deciles missing {key:?}")))?;
        let g_dict = g_any.cast::<PyDict>()?;
        let nav: Vec<f64> = g_dict
            .get_item("nav")?
            .ok_or_else(|| {
                PyValueError::new_err(format!(
                    "decile {key:?} has no nav series; call backtest_quantiles(..., return_series=True)"
                ))
            })?
            .extract()?;
        deciles.push((key, nav));
    }
    Ok(alfars_lab::execution::tearsheet::TearsheetData {
        horizon,
        ic_dates,
        daily_ic,
        nav_dates,
        deciles,
    })
}

pub(crate) fn parse_fee_schedule(
    fee_schedule: Option<&str>,
) -> PyResult<alfars_executor::FeeSchedule> {
    alfars_executor::FeeSchedule::parse(fee_schedule).map_err(|err| match err {
        alfars_executor::ExecError::InvalidCost(msg) => PyValueError::new_err(msg),
        other => PyValueError::new_err(other.to_string()),
    })
}

pub(crate) fn parse_warmup_arg(warmup: Option<&Bound<'_, PyAny>>) -> PyResult<(usize, bool)> {
    let Some(obj) = warmup else {
        return Ok((1, true));
    };
    if obj.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(
            "warmup must be a non-negative int or 'auto', not bool",
        ));
    }
    if let Ok(s) = obj.extract::<String>() {
        if s == "auto" {
            return Ok((1, true));
        }
        return Err(PyValueError::new_err(format!(
            "unknown warmup {s:?} (expected non-negative int or 'auto')"
        )));
    }
    let val: usize = obj
        .extract()
        .map_err(|_| PyTypeError::new_err("warmup must be a non-negative int or 'auto'"))?;
    Ok((val, false))
}

pub(crate) fn parse_role_thresholds(
    role_thresholds: Option<&Bound<'_, PyAny>>,
) -> PyResult<alfars_lab::execution::t2_weights::RoleThresholds> {
    let mut parsed = alfars_lab::execution::t2_weights::RoleThresholds::default();
    if let Some(obj) = role_thresholds {
        let items = obj.call_method0("items").map_err(|_| {
            PyTypeError::new_err("role_thresholds must be a mapping of str -> float")
        })?;
        for entry in items.try_iter()? {
            let pair = entry?;
            let (key_obj, val_obj): (Bound<'_, PyAny>, Bound<'_, PyAny>) = pair.extract()?;
            let key: String = key_obj
                .extract()
                .map_err(|_| PyTypeError::new_err("role_thresholds keys must be strings"))?;
            if val_obj.is_instance_of::<PyBool>() {
                return Err(PyTypeError::new_err(format!(
                    "role_thresholds[{key:?}] must be a float, not bool"
                )));
            }
            let val: f64 = val_obj.extract().map_err(|_| {
                PyTypeError::new_err(format!("role_thresholds[{key:?}] must be a float"))
            })?;
            match key.as_str() {
                "min_daily_icir" => parsed.min_daily_icir = val,
                "min_mono" => parsed.min_mono = val,
                "min_long_share" => parsed.min_long_share = val,
                "max_short_share" => parsed.max_short_share = val,
                other => {
                    return Err(PyValueError::new_err(format!(
                        "unknown role_thresholds key {other:?} (expected 'min_daily_icir', 'min_mono', 'min_long_share', or 'max_short_share')"
                    )));
                }
            }
        }
    }
    parsed
        .validate()
        .map_err(|e| PyValueError::new_err(format!("{e}")))?;
    Ok(parsed)
}

pub(crate) fn extract_strat_factor_records(
    items: &[Bound<'_, PyAny>],
    fn_name: &str,
) -> PyResult<Vec<std::sync::Arc<FactorValueRecord>>> {
    let mut records = Vec::with_capacity(items.len());
    for (idx, item) in items.iter().enumerate() {
        if let Ok(factor) = item.extract::<PyRef<'_, PyFactor>>() {
            records.push(std::sync::Arc::clone(&factor.inner));
        } else if let Ok(preview) = item.extract::<PyRef<'_, PyStratPreview>>() {
            let name = format!("preview_{idx}_{}", preview.inner.method);
            records.push(std::sync::Arc::new(
                preview
                    .inner
                    .to_factor_record(Some(&name))
                    .map_err(lab_err)?,
            ));
        } else if let Ok(lgbm) = item.extract::<PyRef<'_, PyStratLgbmResearch>>() {
            let name = format!("lgbm_{idx}");
            records.push(std::sync::Arc::new(
                lgbm.inner
                    .to_factor_record(Some(&name), false)
                    .map_err(lab_err)?,
            ));
        } else if let Ok(linear) = item.extract::<PyRef<'_, PyStratLinearResearch>>() {
            let name = format!("linear_{idx}");
            records.push(std::sync::Arc::new(
                linear
                    .inner
                    .to_factor_record(Some(&name), false)
                    .map_err(lab_err)?,
            ));
        } else if let Ok(neural) = item.extract::<PyRef<'_, PyStratNeuralResearch>>() {
            let name = format!("neural_{idx}");
            records.push(std::sync::Arc::new(
                neural
                    .inner
                    .to_factor_record(Some(&name), false)
                    .map_err(lab_err)?,
            ));
        } else if let Ok(online) = item.extract::<PyRef<'_, PyOnlineExpertResult>>() {
            let name = format!("online_{idx}");
            records.push(std::sync::Arc::new(
                online
                    .inner
                    .to_factor_record(Some(&name))
                    .map_err(lab_err)?,
            ));
        } else {
            return Err(PyTypeError::new_err(format!(
                "{fn_name} expects Factor, StratPreview, StratLgbmResearch, StratLinearResearch, or OnlineExpertResult items"
            )));
        }
    }
    Ok(records)
}

pub(crate) fn extract_mask_arg(
    mask: Option<&Bound<'_, PyAny>>,
) -> PyResult<(Option<String>, Option<FactorValueRecord>)> {
    let Some(obj) = mask else {
        return Ok((None, None));
    };
    if obj.is_none() {
        return Ok((None, None));
    }
    if let Ok(s) = obj.extract::<String>() {
        return Ok((Some(s), None));
    }
    if let Ok(f) = obj.extract::<PyRef<'_, PyFactor>>() {
        return Ok((None, Some((*f.inner).clone())));
    }
    Err(PyTypeError::new_err(
        "mask must be a str (field/Expr DSL/universe name), Factor, or None",
    ))
}

fn extract_monotone_sign(v: &Bound<'_, PyAny>, ctx: &str) -> PyResult<i8> {
    if v.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(format!(
            "{ctx} entries must be ints in {{-1, 0, 1}}, not bool"
        )));
    }
    let val: i64 = v
        .extract()
        .map_err(|_| PyTypeError::new_err(format!("{ctx} entries must be ints in {{-1, 0, 1}}")))?;
    if val != -1 && val != 0 && val != 1 {
        return Err(PyValueError::new_err(format!(
            "{ctx} values must be in {{-1, 0, 1}} (got {val})"
        )));
    }
    Ok(val as i8)
}

/// Unwrap an `eval_many` result envelope `{'factors': {...}, 'failed': int, 'failures': {...}}`
/// (`AF-139`).
///
/// Fails loudly with `ValueError` listing the failed factor keys whenever `failed > 0` or
/// `failures` is non-empty so broken factors are never silently dropped.
pub(crate) fn unwrap_eval_many_envelope<'py>(
    obj: &Bound<'py, PyAny>,
    ctx: &str,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    let Ok(dict) = obj.cast::<PyDict>() else {
        return Ok(None);
    };
    let Some(inner_facs) = dict.get_item("factors")? else {
        return Ok(None);
    };
    let Ok(factors_dict) = inner_facs.cast::<PyDict>() else {
        return Ok(None);
    };

    let mut failed_keys: Vec<String> = Vec::new();
    if let Some(fails_obj) = dict.get_item("failures")?
        && !fails_obj.is_none()
    {
        if let Ok(fails_dict) = fails_obj.cast::<PyDict>() {
            for (k, _) in fails_dict.iter() {
                failed_keys.push(k.str()?.to_string());
            }
        } else if let Ok(keys_iter) = fails_obj.call_method0("keys") {
            for k in keys_iter.try_iter()? {
                failed_keys.push(k?.str()?.to_string());
            }
        }
    }
    failed_keys.sort();

    let failed_count: usize = dict
        .get_item("failed")?
        .filter(|v| !v.is_none())
        .and_then(|v| v.extract::<usize>().ok())
        .unwrap_or(failed_keys.len());

    if failed_count > 0 || !failed_keys.is_empty() {
        let eff_count = failed_count.max(failed_keys.len());
        let keys_desc = if failed_keys.is_empty() {
            "<unspecified>".to_string()
        } else {
            failed_keys.join(", ")
        };
        return Err(PyValueError::new_err(format!(
            "{ctx} received eval_many result with {eff_count} failed factor(s) [{keys_desc}]; \
             fix or filter failed factors before passing"
        )));
    }
    Ok(Some(factors_dict.clone()))
}

pub(crate) type MonotoneConstraintsParsed = (
    Option<std::collections::BTreeMap<String, i8>>,
    Option<Vec<i8>>,
);

/// Parse `monotone_constraints` as either a name-keyed mapping (`dict[str, int]`) or
/// positional sequence (`list[int]` / `tuple[int, ...]`), validating all signs in `{-1, 0, 1}`
/// (`AF-133`).
pub(crate) fn parse_monotone_constraints_arg(
    obj: Option<&Bound<'_, PyAny>>,
) -> PyResult<MonotoneConstraintsParsed> {
    let Some(val) = obj else {
        return Ok((None, None));
    };
    if val.is_none() {
        return Ok((None, None));
    }
    if let Ok(d) = val.cast::<PyDict>() {
        let mut map = std::collections::BTreeMap::new();
        for (k, v) in d.iter() {
            let ks: String = k
                .extract()
                .map_err(|_| PyTypeError::new_err("monotone_constraints dict keys must be str"))?;
            let sign = extract_monotone_sign(&v, &format!("monotone_constraints[{ks:?}]"))?;
            map.insert(ks, sign);
        }
        return Ok((Some(map), None));
    }
    if let Ok(items) = val.call_method0("items") {
        let mut map = std::collections::BTreeMap::new();
        for entry in items.try_iter()? {
            let (k, v): (Bound<'_, PyAny>, Bound<'_, PyAny>) = entry?.extract()?;
            let ks: String = k.extract().map_err(|_| {
                PyTypeError::new_err("monotone_constraints mapping keys must be str")
            })?;
            let sign = extract_monotone_sign(&v, &format!("monotone_constraints[{ks:?}]"))?;
            map.insert(ks, sign);
        }
        return Ok((Some(map), None));
    }
    if val.is_instance_of::<PyString>()
        || val.is_instance_of::<PyBytes>()
        || val.is_instance_of::<PyBool>()
    {
        return Err(PyTypeError::new_err(
            "monotone_constraints must be a dict[str, int], sequence of ints in {-1, 0, 1}, or None",
        ));
    }
    if let Ok(iter) = val.try_iter() {
        let mut vec = Vec::new();
        for item in iter {
            let elem = item?;
            vec.push(extract_monotone_sign(&elem, "monotone_constraints")?);
        }
        return Ok((None, Some(vec)));
    }
    Err(PyTypeError::new_err(
        "monotone_constraints must be a dict[str, int], sequence of ints in {-1, 0, 1}, or None",
    ))
}

/// Parse `contract_multiplier` (`None | float | int | str | Mapping[str, float]`) into
/// `Option<alfars_lab::ContractMultiplierSpec>` (`AF-119`).
pub(crate) fn parse_contract_multiplier_arg(
    obj: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<alfars_lab::ContractMultiplierSpec>> {
    let Some(val) = obj else {
        return Ok(None);
    };
    if val.is_none() {
        return Ok(None);
    }
    if val.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(
            "contract_multiplier must be float, str, dict[str, float], or None, not bool",
        ));
    }
    if let Ok(s) = val.extract::<String>() {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Err(PyValueError::new_err(
                "contract_multiplier field name must be non-empty",
            ));
        }
        return Ok(Some(alfars_lab::ContractMultiplierSpec::Field(
            trimmed.to_string(),
        )));
    }
    if let Ok(v) = val.extract::<f64>() {
        if !v.is_finite() || v <= 0.0 {
            return Err(PyValueError::new_err(format!(
                "contract_multiplier scalar must be finite > 0.0 (got {v})"
            )));
        }
        return Ok(Some(alfars_lab::ContractMultiplierSpec::Scalar(v)));
    }
    if let Ok(d) = val.cast::<PyDict>() {
        if d.is_empty() {
            return Err(PyValueError::new_err(
                "contract_multiplier dict must be non-empty",
            ));
        }
        let mut map = std::collections::BTreeMap::new();
        for (k, v) in d.iter() {
            let ks: String = k
                .extract()
                .map_err(|_| PyTypeError::new_err("contract_multiplier dict keys must be str"))?;
            if ks.trim().is_empty() {
                return Err(PyValueError::new_err(
                    "contract_multiplier dict keys must be non-empty strings",
                ));
            }
            if v.is_instance_of::<PyBool>() {
                return Err(PyTypeError::new_err(format!(
                    "contract_multiplier[{ks:?}] must be float > 0.0, not bool"
                )));
            }
            let fv: f64 = v.extract().map_err(|_| {
                PyTypeError::new_err(format!(
                    "contract_multiplier[{ks:?}] must be a positive float"
                ))
            })?;
            if !fv.is_finite() || fv <= 0.0 {
                return Err(PyValueError::new_err(format!(
                    "contract_multiplier[{ks:?}] must be finite > 0.0 (got {fv})"
                )));
            }
            map.insert(ks, fv);
        }
        return Ok(Some(alfars_lab::ContractMultiplierSpec::Map(map)));
    }
    if let Ok(items) = val.call_method0("items") {
        let mut map = std::collections::BTreeMap::new();
        for entry in items.try_iter()? {
            let (k, v): (Bound<'_, PyAny>, Bound<'_, PyAny>) = entry?.extract()?;
            let ks: String = k.extract().map_err(|_| {
                PyTypeError::new_err("contract_multiplier mapping keys must be str")
            })?;
            if ks.trim().is_empty() {
                return Err(PyValueError::new_err(
                    "contract_multiplier mapping keys must be non-empty strings",
                ));
            }
            if v.is_instance_of::<PyBool>() {
                return Err(PyTypeError::new_err(format!(
                    "contract_multiplier[{ks:?}] must be float > 0.0, not bool"
                )));
            }
            let fv: f64 = v.extract().map_err(|_| {
                PyTypeError::new_err(format!(
                    "contract_multiplier[{ks:?}] must be a positive float"
                ))
            })?;
            if !fv.is_finite() || fv <= 0.0 {
                return Err(PyValueError::new_err(format!(
                    "contract_multiplier[{ks:?}] must be finite > 0.0 (got {fv})"
                )));
            }
            map.insert(ks, fv);
        }
        if map.is_empty() {
            return Err(PyValueError::new_err(
                "contract_multiplier mapping must be non-empty",
            ));
        }
        return Ok(Some(alfars_lab::ContractMultiplierSpec::Map(map)));
    }
    Err(PyTypeError::new_err(
        "contract_multiplier must be float, str, Mapping[str, float], or None",
    ))
}

/// Project `Option<ContractMultiplierSpec>` back to Python (`None | float | str | dict[str, float]`).
pub(crate) fn contract_multiplier_to_py(
    py: Python<'_>,
    spec: &Option<alfars_lab::ContractMultiplierSpec>,
) -> PyResult<Py<PyAny>> {
    match spec {
        None => Ok(py.None()),
        Some(alfars_lab::ContractMultiplierSpec::Scalar(v)) => {
            Ok(v.into_pyobject(py)?.into_any().unbind())
        }
        Some(alfars_lab::ContractMultiplierSpec::Field(s)) => {
            Ok(s.as_str().into_pyobject(py)?.into_any().unbind())
        }
        Some(alfars_lab::ContractMultiplierSpec::Map(map)) => {
            let d = PyDict::new(py);
            for (k, &v) in map {
                d.set_item(k, v)?;
            }
            Ok(d.into_any().unbind())
        }
    }
}

pub(crate) fn parse_string_params_dict(
    dict: Option<&Bound<'_, PyDict>>,
) -> PyResult<std::collections::BTreeMap<String, String>> {
    let mut out = std::collections::BTreeMap::new();
    let Some(d) = dict else {
        return Ok(out);
    };
    for (k, v) in d.iter() {
        let key = k.extract::<String>()?;
        let val = if key == "monotone_constraints"
            && !v.is_instance_of::<PyString>()
            && !v.is_instance_of::<PyBytes>()
            && !v.is_instance_of::<PyBool>()
            && v.cast::<PyDict>().is_err()
            && let Ok(iter) = v.try_iter()
        {
            let mut parts: Vec<String> = Vec::new();
            for item in iter {
                let elem = item?;
                let sign = extract_monotone_sign(&elem, "lgbm_params['monotone_constraints']")?;
                parts.push(sign.to_string());
            }
            parts.join(",")
        } else if let Ok(b) = v.extract::<bool>() {
            if b { "true" } else { "false" }.to_string()
        } else if let Ok(i) = v.extract::<i64>() {
            i.to_string()
        } else if let Ok(f) = v.extract::<f64>() {
            f.to_string()
        } else if let Ok(s) = v.extract::<String>() {
            s
        } else {
            return Err(PyTypeError::new_err(format!(
                "lgbm_params[{key:?}] must be bool, int, float, or str"
            )));
        };
        out.insert(key, val);
    }
    Ok(out)
}

pub(crate) type ExtractedSignalMatrix = (
    Vec<alfars_core::time::TradingDate>,
    Vec<alfars_core::ids::InstrumentId>,
    Vec<f64>,
    Vec<bool>,
    Option<Vec<bool>>,
    u8,
);

pub(crate) fn extract_signal_matrix(
    signal: &Bound<'_, PyAny>,
    fn_name: &str,
) -> PyResult<ExtractedSignalMatrix> {
    if let Ok(preview) = signal.extract::<PyRef<'_, PyStratPreview>>() {
        let s = &preview.inner.signal;
        let mask: Vec<bool> = s.missing.iter().map(Option::is_none).collect();
        let outside: Vec<bool> = s
            .missing
            .iter()
            .map(|m| {
                matches!(
                    m,
                    Some(alfars_contracts::market::missing::MissingReason::NotInUniverse)
                )
            })
            .collect();
        Ok((
            s.rows.clone(),
            s.instruments.clone(),
            s.values.clone(),
            mask,
            Some(outside),
            preview.inner.lag_sessions,
        ))
    } else if let Ok(lgbm) = signal.extract::<PyRef<'_, PyStratLgbmResearch>>() {
        let s = &lgbm.inner.baseline().signal;
        let vals = lgbm.inner.values().to_vec();
        let miss = lgbm.inner.missing();
        let mask: Vec<bool> = vals
            .iter()
            .zip(miss)
            .map(|(v, m)| m.is_none() && v.is_finite())
            .collect();
        let outside: Vec<bool> = miss
            .iter()
            .map(|m| {
                matches!(
                    m,
                    Some(alfars_contracts::market::missing::MissingReason::NotInUniverse)
                )
            })
            .collect();
        Ok((
            s.rows.clone(),
            s.instruments.clone(),
            vals,
            mask,
            Some(outside),
            lgbm.inner.baseline().lag_sessions,
        ))
    } else if let Ok(neural) = signal.extract::<PyRef<'_, PyStratNeuralResearch>>() {
        let s = &neural.inner.baseline().signal;
        let vals = neural.inner.values().to_vec();
        let miss = neural.inner.missing();
        let mask: Vec<bool> = vals
            .iter()
            .zip(miss)
            .map(|(v, m)| m.is_none() && v.is_finite())
            .collect();
        let outside: Vec<bool> = miss
            .iter()
            .map(|m| {
                matches!(
                    m,
                    Some(alfars_contracts::market::missing::MissingReason::NotInUniverse)
                )
            })
            .collect();
        Ok((
            s.rows.clone(),
            s.instruments.clone(),
            vals,
            mask,
            Some(outside),
            neural.inner.baseline().lag_sessions,
        ))
    } else if let Ok(linear) = signal.extract::<PyRef<'_, PyStratLinearResearch>>() {
        let s = &linear.inner.baseline().signal;
        let vals = linear.inner.values().to_vec();
        let miss = linear.inner.missing();
        let mask: Vec<bool> = vals
            .iter()
            .zip(miss)
            .map(|(v, m)| m.is_none() && v.is_finite())
            .collect();
        let outside: Vec<bool> = miss
            .iter()
            .map(|m| {
                matches!(
                    m,
                    Some(alfars_contracts::market::missing::MissingReason::NotInUniverse)
                )
            })
            .collect();
        Ok((
            s.rows.clone(),
            s.instruments.clone(),
            vals,
            mask,
            Some(outside),
            linear.inner.baseline().lag_sessions,
        ))
    } else if let Ok(online) = signal.extract::<PyRef<'_, PyOnlineExpertResult>>() {
        let vals = online.inner.values().to_vec();
        let miss = online.inner.missing();
        let mask: Vec<bool> = vals
            .iter()
            .zip(miss)
            .map(|(v, m)| m.is_none() && v.is_finite())
            .collect();
        let outside: Vec<bool> = miss
            .iter()
            .map(|m| {
                matches!(
                    m,
                    Some(alfars_contracts::market::missing::MissingReason::NotInUniverse)
                )
            })
            .collect();
        Ok((
            online.inner.dates().to_vec(),
            online.inner.instruments().to_vec(),
            vals,
            mask,
            Some(outside),
            online.inner.baseline().lag_sessions,
        ))
    } else if let Ok(factor) = signal.extract::<PyRef<'_, PyFactor>>() {
        let panel = factor.inner.panel();
        let mut vals = Vec::with_capacity(panel.values.len());
        let mut mask = Vec::with_capacity(panel.values.len());
        let mut outside = Vec::with_capacity(panel.values.len());
        for (v, m) in panel.values.iter().zip(&panel.missing) {
            outside.push(matches!(
                m,
                Some(alfars_contracts::market::missing::MissingReason::NotInUniverse)
            ));
            match (v, m) {
                (Some(x), None) if x.is_finite() => {
                    vals.push(*x);
                    mask.push(true);
                }
                _ => {
                    vals.push(f64::NAN);
                    mask.push(false);
                }
            }
        }
        Ok((
            factor.inner.dates().to_vec(),
            factor.inner.instruments().to_vec(),
            vals,
            mask,
            Some(outside),
            factor.inner.lag_sessions(),
        ))
    } else {
        Err(PyTypeError::new_err(format!(
            "{fn_name} expects a Factor, StratPreview, StratLgbmResearch, StratLinearResearch, or OnlineExpertResult"
        )))
    }
}

pub(crate) fn quantile_report_to_py_dict(
    py: Python<'_>,
    report: &alfars_lab::execution::t2_weights::QuantileBacktestReport,
) -> PyResult<Py<PyAny>> {
    let dict = PyDict::new(py);
    dict.set_item("n_dates_total", report.n_dates_total)?;
    dict.set_item("n_instruments", report.n_instruments)?;
    dict.set_item("window_full", report.window_full.to_vec())?;
    dict.set_item("window_active", report.window_active.to_vec())?;
    dict.set_item("effective_warmup", report.effective_warmup)?;
    dict.set_item("groups", report.groups)?;
    dict.set_item("ic_horizon", report.ic_horizon)?;
    dict.set_item("ic_only", report.ic_only)?;
    dict.set_item("execution", &report.execution)?;
    dict.set_item("turnover_convention", &report.turnover_convention)?;
    dict.set_item("coverage", serde_to_py_dict(py, &report.coverage)?)?;
    dict.set_item("timings", serde_to_py_dict(py, &report.timings)?)?;
    dict.set_item("budget", serde_to_py_dict(py, &report.budget)?)?;
    let deciles_dict = PyDict::new(py);
    for (label, summary) in &report.deciles {
        deciles_dict.set_item(label, serde_to_py_dict(py, summary)?)?;
    }
    dict.set_item("deciles", &deciles_dict)?;
    dict.set_item("quantiles", &deciles_dict)?;
    let deciles_gross_dict = PyDict::new(py);
    for (label, summary) in &report.deciles_gross {
        deciles_gross_dict.set_item(label, serde_to_py_dict(py, summary)?)?;
    }
    dict.set_item("deciles_gross", deciles_gross_dict)?;
    dict.set_item("ew_gross", serde_to_py_dict(py, &report.ew_gross)?)?;
    dict.set_item(
        "decile_geometry",
        serde_to_py_dict(py, &report.decile_geometry)?,
    )?;
    dict.set_item(
        "top_minus_bottom_net",
        serde_to_py_dict(py, &report.top_minus_bottom_net)?,
    )?;
    dict.set_item(
        "top_minus_bottom_gross",
        serde_to_py_dict(py, &report.top_minus_bottom_gross)?,
    )?;
    if let Some(ref rev_net) = report.bottom_minus_top_net {
        dict.set_item("bottom_minus_top_net", serde_to_py_dict(py, rev_net)?)?;
    }
    if let Some(ref rev_gross) = report.bottom_minus_top_gross {
        dict.set_item("bottom_minus_top_gross", serde_to_py_dict(py, rev_gross)?)?;
    }
    if let Some(ref causal) = report.causal_summary {
        dict.set_item("causal_summary", serde_to_py_dict(py, causal)?)?;
    }
    dict.set_item("rank_ic_open", serde_to_py_dict(py, &report.rank_ic_open)?)?;
    dict.set_item("rank_ic_vwap", serde_to_py_dict(py, &report.rank_ic_vwap)?)?;
    dict.set_item(
        "rank_ic_close",
        serde_to_py_dict(py, &report.rank_ic_close)?,
    )?;
    dict.set_item(
        "rank_autocorr",
        serde_to_py_dict(py, &report.rank_autocorr)?,
    )?;
    if let Some(ref decay) = report.ic_decay {
        let decay_dict = PyDict::new(py);
        for (&h, entry) in decay {
            let item = PyDict::new(py);
            item.set_item("horizon", entry.horizon)?;
            item.set_item("open", serde_to_py_dict(py, &entry.open)?)?;
            item.set_item("vwap", serde_to_py_dict(py, &entry.vwap)?)?;
            item.set_item("close", serde_to_py_dict(py, &entry.close)?)?;
            decay_dict.set_item(h, item)?;
        }
        dict.set_item("ic_decay", decay_dict)?;
    }
    if let Some(ref series_dates) = report.series_dates {
        dict.set_item("series_dates", series_dates)?;
    }
    Ok(dict.into_any().unbind())
}

pub(crate) fn parse_explicit_sizing(
    s: &str,
) -> PyResult<alfars_lab::execution::t2_weights::ExplicitSizing> {
    match s {
        "booksize" => Ok(alfars_lab::execution::t2_weights::ExplicitSizing::Booksize),
        "nav" => Ok(alfars_lab::execution::t2_weights::ExplicitSizing::Nav),
        other => Err(PyValueError::new_err(format!(
            "unknown sizing {other:?} (expected 'booksize' or 'nav')"
        ))),
    }
}

pub(crate) fn parse_limit_rule(s: &str) -> PyResult<alfars_executor::LimitRule> {
    alfars_executor::LimitRule::parse(s).ok_or_else(|| {
        PyValueError::new_err(format!(
            "unknown limit_rule {s:?} (expected 'auto', 'columns_only', 'cn_cb_pit', 'cn_ashare_pit', or 'none')"
        ))
    })
}

pub(crate) fn parse_slippage_model(
    model: &str,
    impact_bps: f64,
    adv_floor: f64,
) -> PyResult<alfars_executor::NavSlippageModel> {
    match model {
        "flat" => Ok(alfars_executor::NavSlippageModel::Flat),
        "sqrt_impact" => {
            if !impact_bps.is_finite() || impact_bps < 0.0 {
                return Err(PyValueError::new_err(format!(
                    "impact_bps must be finite >= 0 (got {impact_bps})"
                )));
            }
            if !adv_floor.is_finite() || adv_floor <= 0.0 {
                return Err(PyValueError::new_err(format!(
                    "adv_floor must be finite > 0 (got {adv_floor})"
                )));
            }
            Ok(alfars_executor::NavSlippageModel::SqrtImpact {
                impact_bps,
                adv_floor,
            })
        }
        other => Err(PyValueError::new_err(format!(
            "unknown slippage_model {other:?} (expected 'flat' or 'sqrt_impact')"
        ))),
    }
}

pub(crate) fn explicit_report_to_py_dict(
    py: Python<'_>,
    report: &alfars_lab::execution::t2_weights::ExplicitWeightsReport,
) -> PyResult<Py<PyAny>> {
    let dict = PyDict::new(py);
    dict.set_item(
        "dates",
        report.dates.iter().map(fmt_trading_day).collect::<Vec<_>>(),
    )?;
    dict.set_item("returns", report.returns.clone())?;
    dict.set_item("nav", report.nav.clone())?;
    dict.set_item("pnl", report.pnl.clone())?;
    dict.set_item("turnover", report.turnover.clone())?;
    dict.set_item("summary", serde_to_py_dict(py, &report.summary)?)?;
    dict.set_item("cache_hit", report.cache_hit)?;
    dict.set_item("turnover_convention", &report.turnover_convention)?;
    if let Some(ref cost) = report.cost {
        dict.set_item("cost", cost.clone())?;
    }
    if let Some(ref n_hold) = report.n_holdings {
        dict.set_item("n_holdings", n_hold.clone())?;
    }
    if let Some(ref cash_r) = report.cash_ratio {
        dict.set_item("cash_ratio", cash_r.clone())?;
    }
    Ok(dict.into_any().unbind())
}

pub(crate) fn extract_factor_lagged_plane(
    factor: PyRef<'_, PyFactor>,
    name: String,
) -> alfars_lab::modeling::research_opt::LaggedPlaneInput {
    let panel = factor.inner.panel();
    let values: Vec<f64> = panel
        .values
        .iter()
        .zip(&panel.missing)
        .map(|(v, m)| match (v, m) {
            (Some(x), None) if x.is_finite() => *x,
            _ => f64::NAN,
        })
        .collect();
    alfars_lab::modeling::research_opt::LaggedPlaneInput {
        name,
        dates: factor.inner.dates().to_vec(),
        instruments: factor.inner.instruments().to_vec(),
        values,
        lag_sessions: factor.inner.lag_sessions(),
    }
}
