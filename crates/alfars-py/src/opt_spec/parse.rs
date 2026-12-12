//! Python argument parsers for `BookSpec` constraints, style exposures,
//! risk budgets, and time-varying scalar series.

use std::collections::{BTreeMap, BTreeSet};

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyModule, PyString};

use alfars_lab::modeling::research_opt::{LaggedPlaneInput, ResearchOptExtras, RiskBudgetsSpec};

use crate::conversions::{extract_1d_f64, extract_factor_lagged_plane, lab_err};
use crate::factor::PyFactor;

pub(super) fn opt_spec_err(e: alfars_lab::LabError) -> PyErr {
    match e {
        alfars_lab::LabError::Internal(msg) => PyValueError::new_err(msg),
        other => lab_err(other),
    }
}

pub(super) type ParsedGroupArg = (
    Option<String>,
    Option<BTreeMap<String, i64>>,
    Option<BTreeMap<i64, String>>,
);

pub(super) fn parse_group_arg(group: Option<&Bound<'_, PyAny>>) -> PyResult<ParsedGroupArg> {
    match group {
        None => Ok((None, None, None)),
        Some(obj) if obj.is_none() => Ok((None, None, None)),
        Some(obj) => {
            if let Ok(s) = obj.extract::<String>() {
                return Ok((Some(s), None, None));
            }
            let entries: Option<Vec<(Bound<'_, PyAny>, Bound<'_, PyAny>)>> =
                if let Ok(dict) = obj.cast::<PyDict>() {
                    Some(dict.iter().collect())
                } else if PyModule::import(obj.py(), "collections.abc")
                    .and_then(|abc| abc.getattr("Mapping"))
                    .and_then(|cls| obj.is_instance(&cls))
                    .unwrap_or(false)
                {
                    let mut pairs = Vec::new();
                    for entry in obj.call_method0("items")?.try_iter()? {
                        let pair: (Bound<'_, PyAny>, Bound<'_, PyAny>) = entry?.extract()?;
                        pairs.push(pair);
                    }
                    Some(pairs)
                } else {
                    None
                };
            let Some(pairs) = entries else {
                return Err(PyTypeError::new_err(
                    "group must be a field/Expr str, Mapping[str, str|int], or None",
                ));
            };
            let mut int_map = BTreeMap::<String, i64>::new();
            let mut str_pairs = Vec::<(String, String)>::new();
            let mut all_ints = true;
            for (k, v) in pairs {
                let ks: String = k.extract()?;
                if !v.is_instance_of::<PyBool>()
                    && let Ok(iv) = v.extract::<i64>()
                {
                    int_map.insert(ks, iv);
                } else {
                    all_ints = false;
                    let vs: String = v.str()?.extract()?;
                    str_pairs.push((ks, vs));
                }
            }
            let labels = if !all_ints {
                for (k, v) in std::mem::take(&mut int_map) {
                    str_pairs.push((k, v.to_string()));
                }
                let mut uniq: BTreeSet<String> = str_pairs.iter().map(|(_, v)| v.clone()).collect();
                let name_to_id: BTreeMap<String, i64> = uniq
                    .iter()
                    .enumerate()
                    .map(|(i, s)| (s.clone(), i as i64))
                    .collect();
                uniq.clear();
                for (k, v) in str_pairs {
                    if let Some(&id) = name_to_id.get(&v) {
                        int_map.insert(k, id);
                    }
                }
                Some(
                    name_to_id
                        .iter()
                        .map(|(name, &id)| (id, name.clone()))
                        .collect(),
                )
            } else {
                None
            };
            Ok((None, Some(int_map), labels))
        }
    }
}

pub(super) fn parse_styles_arg(
    styles: Option<&Bound<'_, PyAny>>,
    extras: &mut ResearchOptExtras,
) -> PyResult<Vec<String>> {
    let mut style_exprs = Vec::new();
    let Some(obj) = styles else {
        return Ok(style_exprs);
    };
    if let Ok(s) = obj.extract::<String>() {
        style_exprs.push(s);
    } else if let Ok(dict) = obj.cast::<PyDict>() {
        for (k, v) in dict.iter() {
            let label: String = k.extract()?;
            if let Ok(s) = v.extract::<String>() {
                style_exprs.push(s);
            } else if let Ok(f) = v.extract::<PyRef<'_, PyFactor>>() {
                extras
                    .style_planes
                    .push(extract_factor_lagged_plane(f, label));
            } else {
                return Err(PyTypeError::new_err(
                    "styles dict values must be field/Expr str or Factor",
                ));
            }
        }
    } else {
        for (idx, item_res) in obj.try_iter()?.enumerate() {
            let item = item_res?;
            if let Ok(s) = item.extract::<String>() {
                style_exprs.push(s);
            } else if let Ok(f) = item.extract::<PyRef<'_, PyFactor>>() {
                let label = format!("style_{idx}");
                extras
                    .style_planes
                    .push(extract_factor_lagged_plane(f, label));
            } else {
                return Err(PyTypeError::new_err(
                    "styles elements must be field/Expr str or Factor",
                ));
            }
        }
    }
    Ok(style_exprs)
}

pub(super) type StyleBounds = (Option<f64>, Option<BTreeMap<String, f64>>);

pub(super) fn parse_style_bounds_arg(
    style_bounds: Option<&Bound<'_, PyAny>>,
) -> PyResult<StyleBounds> {
    match style_bounds {
        None => Ok((None, None)),
        Some(obj) => {
            if let Ok(v) = obj.extract::<f64>() {
                Ok((Some(v), None))
            } else if let Ok(dict) = obj.cast::<PyDict>() {
                let mut m = BTreeMap::new();
                for (k, v) in dict.iter() {
                    m.insert(k.extract::<String>()?, v.extract::<f64>()?);
                }
                Ok((None, Some(m)))
            } else {
                Err(PyTypeError::new_err(
                    "style_bounds must be float, dict[str, float], or None",
                ))
            }
        }
    }
}

pub(super) fn parse_benchmark_weights_arg(
    benchmark_weights: Option<&Bound<'_, PyAny>>,
    extras: &mut ResearchOptExtras,
) -> PyResult<(Option<String>, Option<Vec<f64>>)> {
    match benchmark_weights {
        None => Ok((None, None)),
        Some(obj) if obj.is_none() => Ok((None, None)),
        Some(obj) => {
            if let Ok(s) = obj.extract::<String>() {
                if s.trim() == "equal_weight" {
                    Ok((Some("equal_weight".to_string()), None))
                } else {
                    Ok((Some(s), None))
                }
            } else if let Ok(f) = obj.extract::<PyRef<'_, PyFactor>>() {
                extras.benchmark_plane =
                    Some(extract_factor_lagged_plane(f, "benchmark_weights".into()));
                Ok((None, None))
            } else {
                Ok((None, Some(extract_1d_f64(obj, "benchmark_weights")?)))
            }
        }
    }
}

pub(super) fn parse_net_bounds_arg(
    net_bounds: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<(f64, f64)>> {
    let Some(obj) = net_bounds else {
        return Ok(None);
    };
    if obj.is_none() {
        return Ok(None);
    }
    if obj.is_instance_of::<PyString>()
        || obj.is_instance_of::<PyBytes>()
        || obj.is_instance_of::<PyBool>()
    {
        return Err(PyTypeError::new_err(
            "net_bounds must be a (lo, hi) pair of floats or None",
        ));
    }
    let mut pair = Vec::with_capacity(2);
    let iter = obj.try_iter().map_err(|_| {
        PyTypeError::new_err("net_bounds must be a (lo, hi) pair of floats or None")
    })?;
    for item in iter {
        let elem = item?;
        if elem.is_instance_of::<PyBool>() {
            return Err(PyTypeError::new_err(
                "net_bounds entries must be floats, not bool",
            ));
        }
        pair.push(
            elem.extract::<f64>()
                .map_err(|_| PyTypeError::new_err("net_bounds entries must be floats"))?,
        );
    }
    let [lo, hi] = pair.as_slice() else {
        return Err(PyValueError::new_err(format!(
            "net_bounds must have length 2 (got {})",
            pair.len()
        )));
    };
    Ok(Some((*lo, *hi)))
}

pub(super) fn parse_risk_budgets_args(
    risk_budgets: Option<&Bound<'_, PyAny>>,
    group_risk_budgets: Option<&Bound<'_, PyAny>>,
    extras: &mut ResearchOptExtras,
) -> PyResult<Option<RiskBudgetsSpec>> {
    let has_rb_arg = risk_budgets.is_some_and(|o| !o.is_none());
    let has_grb_arg = group_risk_budgets.is_some_and(|o| !o.is_none());
    if has_rb_arg && has_grb_arg {
        return Err(PyValueError::new_err(
            "BookSpec: pass either risk_budgets= or group_risk_budgets=, not both",
        ));
    }
    let mut risk_budgets_spec: Option<RiskBudgetsSpec> = match risk_budgets {
        None => None,
        Some(obj) if obj.is_none() => None,
        Some(obj) => {
            if let Ok(s) = obj.extract::<String>() {
                if s.trim() == "equal" {
                    Some(RiskBudgetsSpec::Equal)
                } else if s.trim() == "equal_group" {
                    Some(RiskBudgetsSpec::EqualGroup)
                } else {
                    Some(RiskBudgetsSpec::Field(s))
                }
            } else if let Ok(f) = obj.extract::<PyRef<'_, PyFactor>>() {
                extras.risk_budgets_plane =
                    Some(extract_factor_lagged_plane(f, "risk_budgets".into()));
                None
            } else if let Ok(dict) = obj.cast::<PyDict>() {
                let mut m = BTreeMap::new();
                for (k, v) in dict.iter() {
                    if v.is_instance_of::<PyBool>() {
                        return Err(PyTypeError::new_err(
                            "risk_budgets mapping values must be floats, not bool",
                        ));
                    }
                    m.insert(k.extract::<String>()?, v.extract::<f64>()?);
                }
                Some(RiskBudgetsSpec::Map(m))
            } else if PyModule::import(obj.py(), "collections.abc")
                .and_then(|abc| abc.getattr("Mapping"))
                .and_then(|cls| obj.is_instance(&cls))
                .unwrap_or(false)
            {
                let mut m = BTreeMap::new();
                for entry in obj.call_method0("items")?.try_iter()? {
                    let (k, v): (Bound<'_, PyAny>, Bound<'_, PyAny>) = entry?.extract()?;
                    if v.is_instance_of::<PyBool>() {
                        return Err(PyTypeError::new_err(
                            "risk_budgets mapping values must be floats, not bool",
                        ));
                    }
                    m.insert(k.extract::<String>()?, v.extract::<f64>()?);
                }
                Some(RiskBudgetsSpec::Map(m))
            } else if !obj.is_instance_of::<PyBytes>() && !obj.is_instance_of::<PyBool>() {
                let vec = extract_1d_f64(obj, "risk_budgets").or_else(|_| {
                    let mut seq = Vec::new();
                    for item in obj.try_iter().map_err(|_| {
                        PyTypeError::new_err(
                            "risk_budgets must be 'equal', 'equal_group', field/Expr str, Factor, Mapping[str, float], Sequence[float], or None",
                        )
                    })? {
                        let elem = item?;
                        if elem.is_instance_of::<PyBool>() {
                            return Err(PyTypeError::new_err(
                                "risk_budgets sequence entries must be floats, not bool",
                            ));
                        }
                        seq.push(elem.extract::<f64>()?);
                    }
                    Ok::<_, PyErr>(seq)
                })?;
                Some(RiskBudgetsSpec::Vector(vec))
            } else {
                return Err(PyTypeError::new_err(
                    "risk_budgets must be 'equal', 'equal_group', field/Expr str, Factor, Mapping[str, float], Sequence[float], or None",
                ));
            }
        }
    };
    if let Some(obj) = group_risk_budgets
        && !obj.is_none()
    {
        let pairs: Vec<(Bound<'_, PyAny>, Bound<'_, PyAny>)> =
            if let Ok(dict) = obj.cast::<PyDict>() {
                dict.iter().collect()
            } else if PyModule::import(obj.py(), "collections.abc")
                .and_then(|abc| abc.getattr("Mapping"))
                .and_then(|cls| obj.is_instance(&cls))
                .unwrap_or(false)
            {
                let mut out = Vec::new();
                for entry in obj.call_method0("items")?.try_iter()? {
                    let pair: (Bound<'_, PyAny>, Bound<'_, PyAny>) = entry?.extract()?;
                    out.push(pair);
                }
                out
            } else {
                return Err(PyTypeError::new_err(
                    "group_risk_budgets must be a Mapping[str | int, float] or None",
                ));
            };
        let mut m = BTreeMap::new();
        for (k, v) in pairs {
            if k.is_instance_of::<PyBool>() {
                return Err(PyTypeError::new_err(
                    "group_risk_budgets keys must be str or int, not bool",
                ));
            }
            if v.is_instance_of::<PyBool>() {
                return Err(PyTypeError::new_err(
                    "group_risk_budgets values must be floats, not bool",
                ));
            }
            let ks = if let Ok(s) = k.extract::<String>() {
                s
            } else if let Ok(iv) = k.extract::<i64>() {
                iv.to_string()
            } else {
                return Err(PyTypeError::new_err(
                    "group_risk_budgets keys must be str or int",
                ));
            };
            let fv: f64 = v
                .extract()
                .map_err(|_| PyTypeError::new_err("group_risk_budgets values must be floats"))?;
            m.insert(ks, fv);
        }
        risk_budgets_spec = Some(RiskBudgetsSpec::GroupMap(m));
    }
    Ok(risk_budgets_spec)
}

pub(super) type ParsedTimeVaryingScalar = (
    Option<f64>,
    Option<String>,
    Option<Vec<f64>>,
    Option<BTreeMap<String, f64>>,
    Option<LaggedPlaneInput>,
);

pub(super) fn parse_time_varying_scalar(
    arg: Option<&Bound<'_, PyAny>>,
    name: &str,
) -> PyResult<ParsedTimeVaryingScalar> {
    let Some(obj) = arg else {
        return Ok((None, None, None, None, None));
    };
    if obj.is_none() {
        return Ok((None, None, None, None, None));
    }
    if let Ok(v) = obj.extract::<f64>() {
        return Ok((Some(v), None, None, None, None));
    }
    if let Ok(s) = obj.extract::<String>() {
        return Ok((None, Some(s), None, None, None));
    }
    if let Ok(f) = obj.extract::<PyRef<'_, PyFactor>>() {
        return Ok((
            None,
            None,
            None,
            None,
            Some(extract_factor_lagged_plane(f, name.to_string())),
        ));
    }
    if let Ok(dict) = obj.cast::<PyDict>() {
        let mut map = BTreeMap::new();
        for (k, v) in dict.iter() {
            let ds: String = k.extract()?;
            let fv: f64 = v.extract()?;
            map.insert(ds, fv);
        }
        return Ok((None, None, None, Some(map), None));
    }
    if let Ok(iter) = obj.try_iter() {
        let mut seq = Vec::new();
        for item in iter {
            seq.push(item?.extract::<f64>()?);
        }
        return Ok((None, None, Some(seq), None, None));
    }
    Err(PyTypeError::new_err(format!(
        "{name} must be float, Sequence[float], Mapping[str, float], Expr str, Factor, or None"
    )))
}
