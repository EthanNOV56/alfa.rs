use ndarray::Array2;
use numpy::{IntoPyArray, PyArray2};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use alfars_core::time::TradingDate;

use super::factor::PyFactor;

use super::conversions::*;

/// Reusable, solver-agnostic portfolio optimizer specification shared across standalone
/// `lab.opt.optimize(...)` and closed-loop `lab.backtest(signal, optimizer=spec)` / `lab.opt.backtest(...)`.
///
/// Objective conventions (exact 1/2 scaling):
/// - `solver="kkt"`: min (gamma/2) * ||w||_2^2 - alpha^T w + turnover_l1 * ||w - w_prev||_1
///   s.t. lb <= w <= ub, sum(w) = target_sum, group cap with glidepath, hard 1-way turnover cap.
/// - `solver="qp"` (Clarabel): min (risk_aversion/2) * (w - w_b)^T Sigma (w - w_b) + (regularization_l2/2) * ||w - w_b||_2^2 +
///   (turnover_l2/2) * ||w - w_prev||_2^2 - alpha^T w + turnover_l1 * ||w - w_prev||_1
///   s.t. long-only, market-neutral, or signed constraints, optional group/style neutrality or bands,
///   active-risk / `max_active_weight` around `benchmark_weights` (including `"equal_weight"`),
///   `net_bounds`, gross & turnover caps.
/// - `solver="erc"` / `"risk_budget"`: long-only risk-budgeting / equal-risk-contribution portfolio
///   matching `risk_budgets` (including `"equal_group"`) or `group_risk_budgets` under
///   `covariance="diagonal"|"ledoit_wolf"|"sample"|"ewma"`.
///
/// Covariance (`Sigma`) scaling note (`AF-106`, `AF-144`, `AF-153`):
/// - When `covariance="diagonal"`, `"ledoit_wolf"`, `"sample"`, or `"ewma"`, `Sigma` is estimated in **daily return variance** units
///   (typically `~1e-4` to `5e-4`, i.e., daily vol ~1%–2%), whereas `alpha_transform="rank"` / `"zscore_clip"`
///   produces dimensionless `O(1)` alpha scores. Therefore, to balance risk variance against `O(1)` alpha,
///   choose `risk_aversion` scaled accordingly (e.g., `1e3`–`1e5` when `alpha` is `O(1)` vs `1`–`20` when
///   `alpha` is in daily expected return units `~1e-3`).
fn opt_spec_err(e: alfars_lab::LabError) -> PyErr {
    match e {
        alfars_lab::LabError::Internal(msg) => PyValueError::new_err(msg),
        other => lab_err(other),
    }
}

/// Declarative single-sleeve book construction & portfolio optimization specification (QP, KKT, ERC, Risk Budget).
/// Covariance (`Sigma`) is estimated in daily return variance units; `risk_aversion` / `gamma` scales daily return variance; `turnover_l1` scales in alpha units.
#[pyclass(name = "BookSpec", from_py_object)]
#[derive(Clone)]
pub struct PyBookSpec {
    pub(super) inner: alfars_lab::modeling::research_opt::ResearchOptSpec,
    pub(super) extras: alfars_lab::modeling::research_opt::ResearchOptExtras,
}

#[pymethods]
impl PyBookSpec {
    #[new]
    #[pyo3(signature = (
        *,
        solver="kkt",
        mode="long_only",
        mask=None,
        alpha_transform="none",
        gamma=10.0,
        covariance="none",
        cov_lookback=60,
        cov_min_obs=20,
        cov_halflife=60.0,
        cov_diag_shrink=0.10,
        risk_aversion=1.0,
        regularization_l2=1e-4,
        turnover_l1=0.0,
        turnover_l2=0.0,
        max_weight=None,
        min_weight=None,
        gross_limit=None,
        adv=None,
        aum=None,
        adv_cap_frac=0.10,
        group=None,
        group_neutral=false,
        max_group_weight=None,
        styles=None,
        style_neutral=false,
        style_bounds=None,
        benchmark_weights=None,
        active_risk=None,
        max_active_weight=None,
        net_bounds=None,
        risk_budgets=None,
        group_risk_budgets=None,
        max_turnover_1way=None,
        min_pos_weight=0.0,
        target_sum=None,
        rebalance_every=1,
        rebalance_anchor=None,
        drift_band=None,
        max_hold_days=None,
        ramp_daily_deploy=1.0,
        disqualified_policy="force_exit",
        solver_tol=1e-9,
        solver_max_iter=200,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 keyword constructor exposes the full BookSpec configuration surface"
    )]
    pub(crate) fn new(
        solver: &str,
        mode: &str,
        mask: Option<&Bound<'_, PyAny>>,
        alpha_transform: &str,
        gamma: f64,
        covariance: &str,
        cov_lookback: usize,
        cov_min_obs: usize,
        cov_halflife: f64,
        cov_diag_shrink: f64,
        risk_aversion: f64,
        regularization_l2: f64,
        turnover_l1: f64,
        turnover_l2: f64,
        max_weight: Option<&Bound<'_, PyAny>>,
        min_weight: Option<&Bound<'_, PyAny>>,
        gross_limit: Option<&Bound<'_, PyAny>>,
        adv: Option<&Bound<'_, PyAny>>,
        aum: Option<f64>,
        adv_cap_frac: f64,
        group: Option<&Bound<'_, PyAny>>,
        group_neutral: bool,
        max_group_weight: Option<f64>,
        styles: Option<&Bound<'_, PyAny>>,
        style_neutral: bool,
        style_bounds: Option<&Bound<'_, PyAny>>,
        benchmark_weights: Option<&Bound<'_, PyAny>>,
        active_risk: Option<bool>,
        max_active_weight: Option<f64>,
        net_bounds: Option<&Bound<'_, PyAny>>,
        risk_budgets: Option<&Bound<'_, PyAny>>,
        group_risk_budgets: Option<&Bound<'_, PyAny>>,
        max_turnover_1way: Option<f64>,
        min_pos_weight: f64,
        target_sum: Option<&Bound<'_, PyAny>>,
        rebalance_every: usize,
        rebalance_anchor: Option<&Bound<'_, PyAny>>,
        drift_band: Option<f64>,
        max_hold_days: Option<usize>,
        ramp_daily_deploy: f64,
        disqualified_policy: &str,
        solver_tol: f64,
        solver_max_iter: usize,
    ) -> PyResult<Self> {
        let mut extras = alfars_lab::modeling::research_opt::ResearchOptExtras::default();
        let solver_val = alfars_lab::modeling::research_opt::ResearchOptSolver::parse(solver)
            .map_err(opt_spec_err)?;
        let mode_val = alfars_book::prep::PortfolioMode::parse(mode)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let alpha_val = alfars_book::prep::AlphaTransform::parse(alpha_transform)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let cov_val = alfars_lab::modeling::research_opt::ResearchCovModel::parse(covariance)
            .map_err(opt_spec_err)?;
        let disq_val = alfars_book::prep::DisqualifiedPolicy::parse(disqualified_policy)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;

        let mask_expr = match mask {
            None => None,
            Some(obj) => {
                if let Ok(s) = obj.extract::<String>() {
                    Some(s)
                } else if let Ok(f) = obj.extract::<PyRef<'_, PyFactor>>() {
                    extras.mask_plane = Some(extract_factor_lagged_plane(f, "mask".into()));
                    None
                } else {
                    return Err(PyTypeError::new_err(
                        "mask must be a field/Expr str, Factor, or None",
                    ));
                }
            }
        };

        // AF-060: keep conservative scalar fallback (0.05) instead of 1.0 when max_weight is an Expr/Factor
        let (max_weight_scalar, max_weight_expr) = match max_weight {
            None => (0.05, None),
            Some(obj) => {
                if let Ok(v) = obj.extract::<f64>() {
                    (v, None)
                } else if let Ok(s) = obj.extract::<String>() {
                    (0.05, Some(s))
                } else if let Ok(f) = obj.extract::<PyRef<'_, PyFactor>>() {
                    extras.max_weight_plane =
                        Some(extract_factor_lagged_plane(f, "max_weight".into()));
                    (0.05, None)
                } else {
                    return Err(PyTypeError::new_err(
                        "max_weight must be float, field/Expr str, Factor, or None",
                    ));
                }
            }
        };

        let (min_weight_scalar, min_weight_expr) = match min_weight {
            None => (None, None),
            Some(obj) => {
                if let Ok(v) = obj.extract::<f64>() {
                    (Some(v), None)
                } else if let Ok(s) = obj.extract::<String>() {
                    (None, Some(s))
                } else if let Ok(f) = obj.extract::<PyRef<'_, PyFactor>>() {
                    extras.min_weight_plane =
                        Some(extract_factor_lagged_plane(f, "min_weight".into()));
                    (None, None)
                } else {
                    return Err(PyTypeError::new_err(
                        "min_weight must be float, field/Expr str, Factor, or None",
                    ));
                }
            }
        };

        let adv_expr = match adv {
            None => None,
            Some(obj) => {
                if let Ok(s) = obj.extract::<String>() {
                    Some(s)
                } else if let Ok(f) = obj.extract::<PyRef<'_, PyFactor>>() {
                    extras.adv_plane = Some(extract_factor_lagged_plane(f, "adv".into()));
                    None
                } else {
                    return Err(PyTypeError::new_err(
                        "adv must be a field/Expr str, Factor, or None",
                    ));
                }
            }
        };

        let (group_field, group_map, group_labels) = match group {
            None => (None, None, None),
            Some(obj) if obj.is_none() => (None, None, None),
            Some(obj) => {
                if let Ok(s) = obj.extract::<String>() {
                    (Some(s), None, None)
                } else {
                    let entries: Option<Vec<(Bound<'_, PyAny>, Bound<'_, PyAny>)>> =
                        if let Ok(dict) = obj.cast::<PyDict>() {
                            Some(dict.iter().collect())
                        } else if pyo3::types::PyModule::import(obj.py(), "collections.abc")
                            .and_then(|abc| abc.getattr("Mapping"))
                            .and_then(|cls| obj.is_instance(&cls))
                            .unwrap_or(false)
                        {
                            let mut pairs = Vec::new();
                            for entry in obj.call_method0("items")?.try_iter()? {
                                let pair: (Bound<'_, PyAny>, Bound<'_, PyAny>) =
                                    entry?.extract()?;
                                pairs.push(pair);
                            }
                            Some(pairs)
                        } else {
                            None
                        };
                    if let Some(pairs) = entries {
                        let mut int_map = std::collections::BTreeMap::<String, i64>::new();
                        let mut str_pairs = Vec::<(String, String)>::new();
                        let mut all_ints = true;
                        for (k, v) in pairs {
                            let ks: String = k.extract()?;
                            if !v.is_instance_of::<pyo3::types::PyBool>()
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
                            let mut uniq: std::collections::BTreeSet<String> =
                                str_pairs.iter().map(|(_, v)| v.clone()).collect();
                            let name_to_id: std::collections::BTreeMap<String, i64> = uniq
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
                        (None, Some(int_map), labels)
                    } else {
                        return Err(PyTypeError::new_err(
                            "group must be a field/Expr str, Mapping[str, str|int], or None",
                        ));
                    }
                }
            }
        };

        let mut style_exprs = Vec::new();
        if let Some(obj) = styles {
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
        }

        let (style_bound_scalar, style_bound_map) = match style_bounds {
            None => (None, None),
            Some(obj) => {
                if let Ok(v) = obj.extract::<f64>() {
                    (Some(v), None)
                } else if let Ok(dict) = obj.cast::<PyDict>() {
                    let mut m = std::collections::BTreeMap::new();
                    for (k, v) in dict.iter() {
                        m.insert(k.extract::<String>()?, v.extract::<f64>()?);
                    }
                    (None, Some(m))
                } else {
                    return Err(PyTypeError::new_err(
                        "style_bounds must be float, dict[str, float], or None",
                    ));
                }
            }
        };

        let (benchmark_expr, bench_vec) = match benchmark_weights {
            None => (None, None),
            Some(obj) if obj.is_none() => (None, None),
            Some(obj) => {
                if let Ok(s) = obj.extract::<String>() {
                    if s.trim() == "equal_weight" {
                        (Some("equal_weight".to_string()), None)
                    } else {
                        (Some(s), None)
                    }
                } else if let Ok(f) = obj.extract::<PyRef<'_, PyFactor>>() {
                    extras.benchmark_plane =
                        Some(extract_factor_lagged_plane(f, "benchmark_weights".into()));
                    (None, None)
                } else {
                    (None, Some(extract_1d_f64(obj, "benchmark_weights")?))
                }
            }
        };

        // AF-129: parse optional net_bounds = (lo, hi) (accepting tuple, list, or 1D array of len 2).
        let net_bounds_val: Option<(f64, f64)> =
            match net_bounds {
                None => None,
                Some(obj) if obj.is_none() => None,
                Some(obj) => {
                    if obj.is_instance_of::<pyo3::types::PyString>()
                        || obj.is_instance_of::<pyo3::types::PyBytes>()
                        || obj.is_instance_of::<pyo3::types::PyBool>()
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
                        if elem.is_instance_of::<pyo3::types::PyBool>() {
                            return Err(PyTypeError::new_err(
                                "net_bounds entries must be floats, not bool",
                            ));
                        }
                        pair.push(elem.extract::<f64>().map_err(|_| {
                            PyTypeError::new_err("net_bounds entries must be floats")
                        })?);
                    }
                    let [lo, hi] = pair.as_slice() else {
                        return Err(PyValueError::new_err(format!(
                            "net_bounds must have length 2 (got {})",
                            pair.len()
                        )));
                    };
                    Some((*lo, *hi))
                }
            };

        // AF-127 / AF-156: parse risk_budgets & group_risk_budgets (mutually exclusive).
        let has_rb_arg = risk_budgets.is_some_and(|o| !o.is_none());
        let has_grb_arg = group_risk_budgets.is_some_and(|o| !o.is_none());
        if has_rb_arg && has_grb_arg {
            return Err(PyValueError::new_err(
                "BookSpec: pass either risk_budgets= or group_risk_budgets=, not both",
            ));
        }
        let mut risk_budgets_spec: Option<alfars_lab::modeling::research_opt::RiskBudgetsSpec> =
            match risk_budgets {
                None => None,
                Some(obj) if obj.is_none() => None,
                Some(obj) => {
                    if let Ok(s) = obj.extract::<String>() {
                        if s.trim() == "equal" {
                            Some(alfars_lab::modeling::research_opt::RiskBudgetsSpec::Equal)
                        } else if s.trim() == "equal_group" {
                            Some(alfars_lab::modeling::research_opt::RiskBudgetsSpec::EqualGroup)
                        } else {
                            Some(alfars_lab::modeling::research_opt::RiskBudgetsSpec::Field(
                                s,
                            ))
                        }
                    } else if let Ok(f) = obj.extract::<PyRef<'_, PyFactor>>() {
                        extras.risk_budgets_plane =
                            Some(extract_factor_lagged_plane(f, "risk_budgets".into()));
                        None
                    } else if let Ok(dict) = obj.cast::<PyDict>() {
                        let mut m = std::collections::BTreeMap::new();
                        for (k, v) in dict.iter() {
                            if v.is_instance_of::<pyo3::types::PyBool>() {
                                return Err(PyTypeError::new_err(
                                    "risk_budgets mapping values must be floats, not bool",
                                ));
                            }
                            m.insert(k.extract::<String>()?, v.extract::<f64>()?);
                        }
                        Some(alfars_lab::modeling::research_opt::RiskBudgetsSpec::Map(m))
                    } else if pyo3::types::PyModule::import(obj.py(), "collections.abc")
                        .and_then(|abc| abc.getattr("Mapping"))
                        .and_then(|cls| obj.is_instance(&cls))
                        .unwrap_or(false)
                    {
                        let mut m = std::collections::BTreeMap::new();
                        for entry in obj.call_method0("items")?.try_iter()? {
                            let (k, v): (Bound<'_, PyAny>, Bound<'_, PyAny>) = entry?.extract()?;
                            if v.is_instance_of::<pyo3::types::PyBool>() {
                                return Err(PyTypeError::new_err(
                                    "risk_budgets mapping values must be floats, not bool",
                                ));
                            }
                            m.insert(k.extract::<String>()?, v.extract::<f64>()?);
                        }
                        Some(alfars_lab::modeling::research_opt::RiskBudgetsSpec::Map(m))
                    } else if !obj.is_instance_of::<pyo3::types::PyBytes>()
                        && !obj.is_instance_of::<pyo3::types::PyBool>()
                    {
                        let vec = extract_1d_f64(obj, "risk_budgets").or_else(|_| {
                            let mut seq = Vec::new();
                            for item in obj.try_iter().map_err(|_| {
                                PyTypeError::new_err(
                                    "risk_budgets must be 'equal', 'equal_group', field/Expr str, Factor, Mapping[str, float], Sequence[float], or None",
                                )
                            })? {
                                let elem = item?;
                                if elem.is_instance_of::<pyo3::types::PyBool>() {
                                    return Err(PyTypeError::new_err(
                                        "risk_budgets sequence entries must be floats, not bool",
                                    ));
                                }
                                seq.push(elem.extract::<f64>()?);
                            }
                            Ok::<_, PyErr>(seq)
                        })?;
                        Some(alfars_lab::modeling::research_opt::RiskBudgetsSpec::Vector(
                            vec,
                        ))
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
                } else if pyo3::types::PyModule::import(obj.py(), "collections.abc")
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
            let mut m = std::collections::BTreeMap::new();
            for (k, v) in pairs {
                if k.is_instance_of::<pyo3::types::PyBool>() {
                    return Err(PyTypeError::new_err(
                        "group_risk_budgets keys must be str or int, not bool",
                    ));
                }
                if v.is_instance_of::<pyo3::types::PyBool>() {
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
                let fv: f64 = v.extract().map_err(|_| {
                    PyTypeError::new_err("group_risk_budgets values must be floats")
                })?;
                m.insert(ks, fv);
            }
            risk_budgets_spec =
                Some(alfars_lab::modeling::research_opt::RiskBudgetsSpec::GroupMap(m));
        }

        // AF-143: normalize rebalance_anchor ('YYYYMMDD', 'YYYY-MM-DD', int, datetime.date -> canonical YYYY-MM-DD).
        let rebalance_anchor_norm: Option<String> = match rebalance_anchor {
            None => None,
            Some(obj) if obj.is_none() => None,
            Some(obj) => {
                let nd = normalize_naive_date(obj, "rebalance_anchor")?;
                Some(nd.format("%Y-%m-%d").to_string())
            }
        };

        // AF-042: parse scalar / Sequence[float] / Mapping[str, float] / Expr str / Factor
        // for target_sum and gross_limit.
        type ParsedTimeVaryingScalar = (
            Option<f64>,
            Option<String>,
            Option<Vec<f64>>,
            Option<std::collections::BTreeMap<String, f64>>,
            Option<alfars_lab::modeling::research_opt::LaggedPlaneInput>,
        );
        let parse_time_varying_scalar = |arg: Option<&Bound<'_, PyAny>>,
                                         name: &str|
         -> PyResult<ParsedTimeVaryingScalar> {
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
                let mut map = std::collections::BTreeMap::new();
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
        };

        let (
            target_sum_scalar,
            target_sum_expr,
            target_sum_series,
            target_sum_by_date,
            target_sum_plane,
        ) = parse_time_varying_scalar(target_sum, "target_sum")?;
        extras.target_sum_plane = target_sum_plane;

        let (
            gross_limit_scalar,
            gross_limit_expr,
            gross_limit_series,
            gross_limit_by_date,
            gross_limit_plane,
        ) = parse_time_varying_scalar(gross_limit, "gross_limit")?;
        extras.gross_limit_plane = gross_limit_plane;

        let mut inner = alfars_lab::modeling::research_opt::ResearchOptSpec {
            solver: solver_val,
            mode: mode_val,
            mask_expr,
            alpha_transform: alpha_val,
            gamma,
            covariance: cov_val,
            cov_lookback,
            cov_min_obs,
            cov_halflife,
            cov_diag_shrink,
            risk_aversion,
            regularization_l2,
            turnover_l1,
            turnover_l2,
            max_weight: max_weight_scalar,
            max_weight_expr,
            min_weight: min_weight_scalar,
            min_weight_expr,
            gross_limit: gross_limit_scalar,
            gross_limit_expr,
            gross_limit_series,
            gross_limit_by_date,
            adv_expr,
            aum,
            adv_cap_frac,
            group_field,
            group_map,
            group_labels,
            group_neutral,
            max_group_weight,
            style_exprs,
            style_neutral,
            style_bound_scalar,
            style_bound_map,
            benchmark_expr,
            benchmark_weights: bench_vec,
            active_risk,
            max_active_weight,
            net_bounds: net_bounds_val,
            risk_budgets: risk_budgets_spec,
            max_turnover_1way,
            min_pos_weight,
            target_sum: target_sum_scalar,
            target_sum_expr,
            target_sum_series,
            target_sum_by_date,
            rebalance_every,
            rebalance_anchor: rebalance_anchor_norm,
            drift_band,
            max_hold_days,
            ramp_daily_deploy,
            disqualified_policy: disq_val,
            solver_tol,
            solver_max_iter,
        };
        inner.normalize().map_err(opt_spec_err)?;
        inner.validate_with_extras(&extras).map_err(opt_spec_err)?;
        Ok(Self { inner, extras })
    }

    #[getter]
    fn solver(&self) -> &str {
        self.inner.solver.as_str()
    }
    #[getter]
    fn mode(&self) -> &str {
        self.inner.mode.as_str()
    }
    #[getter]
    fn alpha_transform(&self) -> &str {
        self.inner.alpha_transform.as_str()
    }
    #[getter]
    fn gamma(&self) -> f64 {
        self.inner.gamma
    }
    #[getter]
    fn covariance(&self) -> &str {
        self.inner.covariance.as_str()
    }
    #[getter]
    fn cov_lookback(&self) -> usize {
        self.inner.cov_lookback
    }
    #[getter]
    fn cov_min_obs(&self) -> usize {
        self.inner.cov_min_obs
    }
    #[getter]
    fn cov_halflife(&self) -> f64 {
        self.inner.cov_halflife
    }
    #[getter]
    fn cov_diag_shrink(&self) -> f64 {
        self.inner.cov_diag_shrink
    }
    #[getter]
    fn risk_aversion(&self) -> f64 {
        self.inner.risk_aversion
    }
    #[getter]
    fn regularization_l2(&self) -> f64 {
        self.inner.regularization_l2
    }
    #[getter]
    fn turnover_l1(&self) -> f64 {
        self.inner.turnover_l1
    }
    #[getter]
    fn turnover_l2(&self) -> f64 {
        self.inner.turnover_l2
    }
    #[getter]
    fn max_weight(&self) -> f64 {
        self.inner.max_weight
    }
    #[getter]
    fn min_weight(&self) -> Option<f64> {
        self.inner.min_weight
    }
    #[getter]
    fn gross_limit(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        if let Some(ref e) = self.inner.gross_limit_expr {
            Ok(e.clone().into_pyobject(py)?.into_any().unbind())
        } else if let Some(ref seq) = self.inner.gross_limit_series {
            Ok(seq.clone().into_pyobject(py)?.into_any().unbind())
        } else if let Some(ref map) = self.inner.gross_limit_by_date {
            let d = PyDict::new(py);
            for (k, v) in map {
                d.set_item(k, *v)?;
            }
            Ok(d.into_any().unbind())
        } else {
            Ok(self
                .inner
                .gross_limit
                .into_pyobject(py)?
                .into_any()
                .unbind())
        }
    }
    #[getter]
    fn aum(&self) -> Option<f64> {
        self.inner.aum
    }
    #[getter]
    fn adv_cap_frac(&self) -> f64 {
        self.inner.adv_cap_frac
    }
    #[getter]
    fn group_neutral(&self) -> bool {
        self.inner.group_neutral
    }
    #[getter]
    fn max_group_weight(&self) -> Option<f64> {
        self.inner.max_group_weight
    }
    #[getter]
    fn style_neutral(&self) -> bool {
        self.inner.style_neutral
    }
    #[getter]
    fn benchmark_weights(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        if let Some(ref be) = self.inner.benchmark_expr {
            Ok(be.clone().into_pyobject(py)?.into_any().unbind())
        } else if let Some(ref bv) = self.inner.benchmark_weights {
            Ok(bv.clone().into_pyobject(py)?.into_any().unbind())
        } else {
            Ok(py.None())
        }
    }
    #[getter]
    fn active_risk(&self) -> Option<bool> {
        self.inner.active_risk
    }
    #[getter]
    fn max_active_weight(&self) -> Option<f64> {
        self.inner.max_active_weight
    }
    #[getter]
    fn net_bounds(&self) -> Option<(f64, f64)> {
        self.inner.net_bounds
    }
    #[getter]
    fn risk_budgets(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match &self.inner.risk_budgets {
            None | Some(alfars_lab::modeling::research_opt::RiskBudgetsSpec::GroupMap(_)) => {
                Ok(py.None())
            }
            Some(alfars_lab::modeling::research_opt::RiskBudgetsSpec::Equal) => {
                Ok("equal".into_pyobject(py)?.into_any().unbind())
            }
            Some(alfars_lab::modeling::research_opt::RiskBudgetsSpec::EqualGroup) => {
                Ok("equal_group".into_pyobject(py)?.into_any().unbind())
            }
            Some(alfars_lab::modeling::research_opt::RiskBudgetsSpec::Field(s)) => {
                Ok(s.clone().into_pyobject(py)?.into_any().unbind())
            }
            Some(alfars_lab::modeling::research_opt::RiskBudgetsSpec::Map(m)) => {
                let d = PyDict::new(py);
                for (k, v) in m {
                    d.set_item(k, *v)?;
                }
                Ok(d.into_any().unbind())
            }
            Some(alfars_lab::modeling::research_opt::RiskBudgetsSpec::Vector(v)) => {
                Ok(v.clone().into_pyobject(py)?.into_any().unbind())
            }
        }
    }
    #[getter]
    fn group_risk_budgets(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match &self.inner.risk_budgets {
            Some(alfars_lab::modeling::research_opt::RiskBudgetsSpec::GroupMap(m)) => {
                let d = PyDict::new(py);
                for (k, v) in m {
                    d.set_item(k, *v)?;
                }
                Ok(d.into_any().unbind())
            }
            _ => Ok(py.None()),
        }
    }
    #[getter]
    fn max_turnover_1way(&self) -> Option<f64> {
        self.inner.max_turnover_1way
    }
    #[getter]
    fn min_pos_weight(&self) -> f64 {
        self.inner.min_pos_weight
    }
    #[getter]
    fn target_sum(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        if let Some(ref e) = self.inner.target_sum_expr {
            Ok(e.clone().into_pyobject(py)?.into_any().unbind())
        } else if let Some(ref seq) = self.inner.target_sum_series {
            Ok(seq.clone().into_pyobject(py)?.into_any().unbind())
        } else if let Some(ref map) = self.inner.target_sum_by_date {
            let d = PyDict::new(py);
            for (k, v) in map {
                d.set_item(k, *v)?;
            }
            Ok(d.into_any().unbind())
        } else {
            Ok(self.inner.target_sum.into_pyobject(py)?.into_any().unbind())
        }
    }
    #[getter]
    fn rebalance_every(&self) -> usize {
        self.inner.rebalance_every
    }
    #[getter]
    fn rebalance_anchor(&self) -> Option<&str> {
        self.inner.rebalance_anchor.as_deref()
    }
    #[getter]
    fn drift_band(&self) -> Option<f64> {
        self.inner.drift_band
    }
    #[getter]
    fn max_hold_days(&self) -> Option<usize> {
        self.inner.max_hold_days
    }
    #[getter]
    fn ramp_daily_deploy(&self) -> f64 {
        self.inner.ramp_daily_deploy
    }
    #[getter]
    fn disqualified_policy(&self) -> &str {
        self.inner.disqualified_policy.as_str()
    }
    #[getter]
    fn mask(&self) -> Option<&str> {
        self.inner.mask_expr.as_deref()
    }
    #[getter]
    pub(crate) fn _has_mask(&self) -> bool {
        self.inner.mask_expr.is_some() || self.extras.mask_plane.is_some()
    }
    #[getter]
    fn solver_tol(&self) -> f64 {
        self.inner.solver_tol
    }
    #[getter]
    fn solver_max_iter(&self) -> usize {
        self.inner.solver_max_iter
    }

    /// Return a cloned `BookSpec` with `mask` replaced (preserving all other fields & planes).
    pub(crate) fn with_mask(&self, mask: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let mut cloned = self.clone();
        cloned.extras.mask_plane = None;
        cloned.inner.mask_expr = match mask {
            None => None,
            Some(obj) => {
                if let Ok(s) = obj.extract::<String>() {
                    if s.is_empty() { None } else { Some(s) }
                } else if let Ok(f) = obj.extract::<PyRef<'_, PyFactor>>() {
                    cloned.extras.mask_plane = Some(extract_factor_lagged_plane(f, "mask".into()));
                    None
                } else {
                    return Err(PyTypeError::new_err(
                        "mask must be a field/Expr str, Factor, or None",
                    ));
                }
            }
        };
        Ok(cloned)
    }

    /// Serialize this `BookSpec` into a JSON-compatible dictionary (requires no in-memory `Factor` planes).
    pub(crate) fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        if self.extras.mask_plane.is_some()
            || self.extras.max_weight_plane.is_some()
            || self.extras.min_weight_plane.is_some()
            || self.extras.adv_plane.is_some()
            || !self.extras.style_planes.is_empty()
            || self.extras.benchmark_plane.is_some()
            || self.extras.risk_budgets_plane.is_some()
            || self.extras.target_sum_plane.is_some()
            || self.extras.gross_limit_plane.is_some()
        {
            return Err(PyValueError::new_err(
                "BookSpec containing in-memory Factor planes cannot be serialized; use field/Expr strings",
            ));
        }
        let d = PyDict::new(py);
        d.set_item("solver", self.inner.solver.as_str())?;
        d.set_item("mode", self.inner.mode.as_str())?;
        d.set_item("mask", self.inner.mask_expr.as_deref())?;
        d.set_item("alpha_transform", self.inner.alpha_transform.as_str())?;
        d.set_item("gamma", self.inner.gamma)?;
        d.set_item("covariance", self.inner.covariance.as_str())?;
        d.set_item("cov_lookback", self.inner.cov_lookback)?;
        d.set_item("cov_min_obs", self.inner.cov_min_obs)?;
        d.set_item("cov_halflife", self.inner.cov_halflife)?;
        d.set_item("cov_diag_shrink", self.inner.cov_diag_shrink)?;
        d.set_item("risk_aversion", self.inner.risk_aversion)?;
        d.set_item("regularization_l2", self.inner.regularization_l2)?;
        d.set_item("turnover_l1", self.inner.turnover_l1)?;
        d.set_item("turnover_l2", self.inner.turnover_l2)?;
        if let Some(ref e) = self.inner.max_weight_expr {
            d.set_item("max_weight", e.as_str())?;
        } else {
            d.set_item("max_weight", self.inner.max_weight)?;
        }
        if let Some(ref e) = self.inner.min_weight_expr {
            d.set_item("min_weight", e.as_str())?;
        } else {
            d.set_item("min_weight", self.inner.min_weight)?;
        }
        d.set_item("gross_limit", self.gross_limit(py)?)?;
        d.set_item("adv", self.inner.adv_expr.as_deref())?;
        d.set_item("aum", self.inner.aum)?;
        d.set_item("adv_cap_frac", self.inner.adv_cap_frac)?;
        if let Some(ref gf) = self.inner.group_field {
            d.set_item("group", gf.as_str())?;
        } else if let Some(ref gm) = self.inner.group_map {
            let gd = PyDict::new(py);
            if let Some(ref gl) = self.inner.group_labels {
                for (k, v) in gm {
                    if let Some(label) = gl.get(v) {
                        gd.set_item(k, label.as_str())?;
                    } else {
                        gd.set_item(k, *v)?;
                    }
                }
            } else {
                for (k, v) in gm {
                    gd.set_item(k, *v)?;
                }
            }
            d.set_item("group", gd)?;
        } else {
            d.set_item("group", py.None())?;
        }
        d.set_item("group_neutral", self.inner.group_neutral)?;
        d.set_item("max_group_weight", self.inner.max_group_weight)?;
        if self.inner.style_exprs.is_empty() {
            d.set_item("styles", py.None())?;
        } else {
            d.set_item("styles", self.inner.style_exprs.clone())?;
        }
        d.set_item("style_neutral", self.inner.style_neutral)?;
        if let Some(ref bm) = self.inner.style_bound_map {
            let bd = PyDict::new(py);
            for (k, v) in bm {
                bd.set_item(k, *v)?;
            }
            d.set_item("style_bounds", bd)?;
        } else {
            d.set_item("style_bounds", self.inner.style_bound_scalar)?;
        }
        if let Some(ref be) = self.inner.benchmark_expr {
            d.set_item("benchmark_weights", be.as_str())?;
        } else if let Some(ref bv) = self.inner.benchmark_weights {
            d.set_item("benchmark_weights", bv.clone())?;
        } else {
            d.set_item("benchmark_weights", py.None())?;
        }
        d.set_item("active_risk", self.inner.active_risk)?;
        d.set_item("max_active_weight", self.inner.max_active_weight)?;
        d.set_item("net_bounds", self.inner.net_bounds)?;
        d.set_item("risk_budgets", self.risk_budgets(py)?)?;
        d.set_item("group_risk_budgets", self.group_risk_budgets(py)?)?;
        d.set_item("max_turnover_1way", self.inner.max_turnover_1way)?;
        d.set_item("min_pos_weight", self.inner.min_pos_weight)?;
        d.set_item("target_sum", self.target_sum(py)?)?;
        d.set_item("rebalance_every", self.inner.rebalance_every)?;
        d.set_item("rebalance_anchor", self.inner.rebalance_anchor.as_deref())?;
        d.set_item("drift_band", self.inner.drift_band)?;
        d.set_item("max_hold_days", self.inner.max_hold_days)?;
        d.set_item("ramp_daily_deploy", self.inner.ramp_daily_deploy)?;
        d.set_item(
            "disqualified_policy",
            self.inner.disqualified_policy.as_str(),
        )?;
        d.set_item("solver_tol", self.inner.solver_tol)?;
        d.set_item("solver_max_iter", self.inner.solver_max_iter)?;
        Ok(d.into_any().unbind())
    }

    /// Reconstruct a `BookSpec` from a dictionary created by `to_dict()`.
    #[classmethod]
    fn from_dict(
        cls: &Bound<'_, pyo3::types::PyType>,
        data: &Bound<'_, PyDict>,
    ) -> PyResult<Py<PyAny>> {
        let obj = cls.call((), Some(data))?;
        Ok(obj.unbind())
    }

    fn __repr__(&self) -> String {
        format!(
            "BookSpec(solver={:?}, mode={:?}, covariance={:?}, gamma={}, turnover_l1={}, max_weight={})",
            self.inner.solver.as_str(),
            self.inner.mode.as_str(),
            self.inner.covariance.as_str(),
            self.inner.gamma,
            self.inner.turnover_l1,
            self.inner.max_weight,
        )
    }
}

/// Multi-date or single-date decoupled optimization result with NumPy/Polars/Pandas conversions,
/// daily diagnostics, summary statistics, and direct `lab.backtest(opt_res, ...)` interop.
#[pyclass(name = "OptResult", frozen)]
pub struct PyOptResult {
    pub(super) inner: alfars_lab::modeling::research_opt::ResearchOptResult,
}

#[pymethods]
impl PyOptResult {
    #[getter]
    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let t = self.inner.dates.len();
        let n = self.inner.instruments.len();
        Ok(Array2::from_shape_vec((t, n), self.inner.values.clone())
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
            .into_pyarray(py))
    }
    #[getter]
    fn dates(&self) -> Vec<u64> {
        self.inner
            .dates
            .iter()
            .copied()
            .map(TradingDate::days)
            .collect()
    }
    #[getter]
    fn date_strs(&self) -> Vec<String> {
        self.inner.dates.iter().map(fmt_trading_day).collect()
    }
    #[getter]
    fn instruments(&self) -> Vec<u64> {
        self.inner
            .instruments
            .iter()
            .map(|id| id.as_u64())
            .collect()
    }
    #[getter]
    fn symbols(&self) -> Vec<String> {
        self.inner.symbols.clone()
    }
    #[getter]
    fn lag_sessions(&self) -> u8 {
        self.inner.lag_sessions
    }
    #[getter]
    fn solver(&self) -> &str {
        &self.inner.solver
    }
    #[getter]
    fn mode(&self) -> &str {
        &self.inner.mode
    }
    #[getter]
    fn fingerprint(&self) -> &str {
        &self.inner.fingerprint
    }
    #[getter]
    fn diagnostics(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        serde_to_py_dict(py, &self.inner.diagnostics)
    }
    #[getter]
    fn summary(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        serde_to_py_dict(py, &self.inner.summary)
    }

    #[pyo3(signature = (*, non_zero_only=false))]
    fn to_polars(&self, py: Python<'_>, non_zero_only: bool) -> PyResult<Py<PyAny>> {
        let pl = py.import("polars")?;
        let n_dates = self.inner.dates.len();
        let n_assets = self.inner.symbols.len();
        let date_strs = self.date_strs();
        let cap = if non_zero_only {
            n_dates * 32
        } else {
            n_dates * n_assets
        };
        let mut col_dates = Vec::with_capacity(cap);
        let mut col_codes = Vec::with_capacity(cap);
        let mut col_weights = Vec::with_capacity(cap);
        for (t, d_str) in date_strs.iter().enumerate() {
            let off = t * n_assets;
            for (a, sym) in self.inner.symbols.iter().enumerate() {
                let w = self.inner.values.get(off + a).copied().unwrap_or(0.0);
                if non_zero_only && w.abs() <= 1e-12 {
                    continue;
                }
                col_dates.push(d_str.as_str());
                col_codes.push(sym.as_str());
                col_weights.push(w);
            }
        }
        let dict = PyDict::new(py);
        dict.set_item("trade_date", col_dates)?;
        dict.set_item("ts_code", col_codes)?;
        dict.set_item("weight", col_weights)?;
        let df = pl.call_method1("DataFrame", (dict,))?;
        Ok(df.into_any().unbind())
    }

    #[pyo3(signature = (*, non_zero_only=false))]
    fn to_pandas(&self, py: Python<'_>, non_zero_only: bool) -> PyResult<Py<PyAny>> {
        let pd = py.import("pandas")?;
        let n_dates = self.inner.dates.len();
        let n_assets = self.inner.symbols.len();
        let date_strs = self.date_strs();
        let cap = if non_zero_only {
            n_dates * 32
        } else {
            n_dates * n_assets
        };
        let mut col_dates = Vec::with_capacity(cap);
        let mut col_codes = Vec::with_capacity(cap);
        let mut col_weights = Vec::with_capacity(cap);
        for (t, d_str) in date_strs.iter().enumerate() {
            let off = t * n_assets;
            for (a, sym) in self.inner.symbols.iter().enumerate() {
                let w = self.inner.values.get(off + a).copied().unwrap_or(0.0);
                if non_zero_only && w.abs() <= 1e-12 {
                    continue;
                }
                col_dates.push(d_str.as_str());
                col_codes.push(sym.as_str());
                col_weights.push(w);
            }
        }
        let dict = PyDict::new(py);
        dict.set_item("trade_date", col_dates)?;
        dict.set_item("ts_code", col_codes)?;
        dict.set_item("weight", col_weights)?;
        let df = pd.call_method1("DataFrame", (dict,))?;
        Ok(df.into_any().unbind())
    }

    /// Return `{symbol: weight}` for `day` (defaults to the last date in this `OptResult`).
    #[pyo3(signature = (day=None, *, non_zero_only=true))]
    fn weights_at(
        &self,
        py: Python<'_>,
        day: Option<&Bound<'_, PyAny>>,
        non_zero_only: bool,
    ) -> PyResult<Py<PyAny>> {
        let row_idx = self.resolve_row_index(day, "day")?;
        let n_assets = self.inner.symbols.len();
        let off = row_idx * n_assets;
        let out = PyDict::new(py);
        for (a, sym) in self.inner.symbols.iter().enumerate() {
            let w = self.inner.values.get(off + a).copied().unwrap_or(0.0);
            if non_zero_only && w.abs() <= 1e-12 {
                continue;
            }
            out.set_item(sym, w)?;
        }
        Ok(out.into_any().unbind())
    }

    /// Return top-`n` holdings on `at` (defaults to last date) sorted by descending `abs(weight)`.
    #[pyo3(signature = (n=10, *, at=None, as_polars=true))]
    fn top_holdings(
        &self,
        py: Python<'_>,
        n: usize,
        at: Option<&Bound<'_, PyAny>>,
        as_polars: bool,
    ) -> PyResult<Py<PyAny>> {
        let row_idx = self.resolve_row_index(at, "at")?;
        let n_assets = self.inner.symbols.len();
        let off = row_idx * n_assets;
        let row_date = self
            .inner
            .dates
            .get(row_idx)
            .ok_or_else(|| PyRuntimeError::new_err("OptResult row_idx out of bounds"))?;
        let date_str = fmt_trading_day(row_date);
        let mut entries: Vec<(&str, f64)> = self
            .inner
            .symbols
            .iter()
            .enumerate()
            .filter_map(|(a, sym)| {
                let w = self.inner.values.get(off + a).copied().unwrap_or(0.0);
                (w.abs() > 1e-12).then_some((sym.as_str(), w))
            })
            .collect();
        entries.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()).then_with(|| a.0.cmp(b.0)));
        entries.truncate(n);
        let col_dates: Vec<&str> = vec![date_str.as_str(); entries.len()];
        let col_syms: Vec<&str> = entries.iter().map(|(s, _)| *s).collect();
        let col_weights: Vec<f64> = entries.iter().map(|(_, w)| *w).collect();
        let dict = PyDict::new(py);
        dict.set_item("date", col_dates)?;
        dict.set_item("symbol", col_syms)?;
        dict.set_item("weight", col_weights)?;
        let lib = if as_polars {
            py.import("polars")?
        } else {
            py.import("pandas")?
        };
        Ok(lib.call_method1("DataFrame", (dict,))?.into_any().unbind())
    }

    /// Compute symbol-aligned rebalance trades from `prev_weights` (`Mapping[str, float]`, `pd.Series`, or `OptResult`).
    #[pyo3(signature = (prev_weights, *, at=None, min_delta=1e-6, as_polars=true))]
    fn trades_from(
        &self,
        py: Python<'_>,
        prev_weights: &Bound<'_, PyAny>,
        at: Option<&Bound<'_, PyAny>>,
        min_delta: f64,
        as_polars: bool,
    ) -> PyResult<Py<PyAny>> {
        let row_idx = self.resolve_row_index(at, "at")?;
        let target_date = *self
            .inner
            .dates
            .get(row_idx)
            .ok_or_else(|| PyRuntimeError::new_err("OptResult row_idx out of bounds"))?;
        let date_str = fmt_trading_day(&target_date);
        let n_assets = self.inner.symbols.len();
        let off = row_idx * n_assets;

        let mut prev_map: std::collections::BTreeMap<String, f64> =
            std::collections::BTreeMap::new();
        if let Ok(prev_opt) = prev_weights.extract::<PyRef<'_, PyOptResult>>() {
            if prev_opt.inner.dates.is_empty() {
                return Err(PyValueError::new_err("prev_weights OptResult has no dates"));
            }
            let prev_row = match prev_opt.inner.dates.iter().position(|&d| d == target_date) {
                Some(idx) if idx > 0 => idx - 1,
                _ => prev_opt.inner.dates.len() - 1,
            };
            let p_n = prev_opt.inner.symbols.len();
            let p_off = prev_row * p_n;
            for (a, sym) in prev_opt.inner.symbols.iter().enumerate() {
                let w = prev_opt.inner.values.get(p_off + a).copied().unwrap_or(0.0);
                if w.abs() > 1e-12 {
                    prev_map.insert(sym.clone(), w);
                }
            }
        } else if let Ok(dict) = prev_weights.cast::<PyDict>() {
            for (k, v) in dict.iter() {
                let ks: String = k.extract()?;
                let val: f64 = v.extract()?;
                if !val.is_finite() {
                    return Err(PyValueError::new_err(format!(
                        "prev_weights[{ks:?}] must be finite (got {val})"
                    )));
                }
                prev_map.insert(ks, val);
            }
        } else if prev_weights.hasattr("items")? {
            let items = prev_weights.call_method0("items")?;
            for pair_res in items.try_iter()? {
                let pair = pair_res?;
                let (ks, val): (String, f64) = pair.extract()?;
                if !val.is_finite() {
                    return Err(PyValueError::new_err(format!(
                        "prev_weights[{ks:?}] must be finite (got {val})"
                    )));
                }
                prev_map.insert(ks, val);
            }
        } else {
            return Err(PyTypeError::new_err(
                "prev_weights must be a Mapping[str, float], pandas.Series, or OptResult",
            ));
        }

        let mut target_map: std::collections::BTreeMap<String, f64> =
            std::collections::BTreeMap::new();
        for (a, sym) in self.inner.symbols.iter().enumerate() {
            let w = self.inner.values.get(off + a).copied().unwrap_or(0.0);
            target_map.insert(sym.clone(), w);
        }
        let mut all_syms: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
        all_syms.extend(prev_map.keys().cloned());
        all_syms.extend(target_map.keys().cloned());

        struct TradeRow {
            sym: String,
            prev_w: f64,
            target_w: f64,
            delta_w: f64,
            side: &'static str,
            to_1way: f64,
        }
        let mut rows: Vec<TradeRow> = Vec::new();
        for sym in all_syms {
            let pw = prev_map.get(&sym).copied().unwrap_or(0.0);
            let tw = target_map.get(&sym).copied().unwrap_or(0.0);
            let dw = tw - pw;
            if dw.abs() < min_delta {
                continue;
            }
            rows.push(TradeRow {
                sym,
                prev_w: pw,
                target_w: tw,
                delta_w: dw,
                side: if dw > 0.0 { "BUY" } else { "SELL" },
                to_1way: 0.5 * dw.abs(),
            });
        }
        rows.sort_by(|a, b| {
            b.delta_w
                .abs()
                .total_cmp(&a.delta_w.abs())
                .then_with(|| a.sym.cmp(&b.sym))
        });

        let col_dates: Vec<&str> = vec![date_str.as_str(); rows.len()];
        let col_syms: Vec<&str> = rows.iter().map(|r| r.sym.as_str()).collect();
        let col_prev: Vec<f64> = rows.iter().map(|r| r.prev_w).collect();
        let col_target: Vec<f64> = rows.iter().map(|r| r.target_w).collect();
        let col_delta: Vec<f64> = rows.iter().map(|r| r.delta_w).collect();
        let col_side: Vec<&str> = rows.iter().map(|r| r.side).collect();
        let col_to: Vec<f64> = rows.iter().map(|r| r.to_1way).collect();

        let dict = PyDict::new(py);
        dict.set_item("date", col_dates)?;
        dict.set_item("symbol", col_syms)?;
        dict.set_item("prev_weight", col_prev)?;
        dict.set_item("target_weight", col_target)?;
        dict.set_item("delta_weight", col_delta)?;
        dict.set_item("side", col_side)?;
        dict.set_item("turnover_1way", col_to)?;
        let lib = if as_polars {
            py.import("polars")?
        } else {
            py.import("pandas")?
        };
        Ok(lib.call_method1("DataFrame", (dict,))?.into_any().unbind())
    }

    /// Return a 2D NumPy execution-weight matrix guaranteed to have exact-zero row 0
    /// (1-session execution lag) for direct `lab.backtest(weights, ...)` interop (AF-045).
    ///
    /// - `shift=None` (default): if row 0 is already all zero (standard full-panel
    ///   `lag_sessions == 1` output), returns a copy without double-shifting; otherwise
    ///   shifts rows down by 1 session with exact-zero row 0.
    /// - `shift=True`: always shifts rows down by 1 session with exact-zero row 0.
    /// - `shift=False`: returns a copy with row 0 zeroed without shifting.
    #[pyo3(signature = (*, shift=None))]
    fn to_execution_weights<'py>(
        &self,
        py: Python<'py>,
        shift: Option<bool>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let t = self.inner.dates.len();
        let n = self.inner.instruments.len();
        let mut out = vec![0.0_f64; t * n];
        if t == 0 || n == 0 {
            return Ok(Array2::from_shape_vec((t, n), out)
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
                .into_pyarray(py));
        }
        let row0_is_zero = self
            .inner
            .values
            .get(..n)
            .is_none_or(|row0| row0.iter().all(|v| !v.is_finite() || v.abs() <= 1e-12));
        let do_shift = shift.unwrap_or(!row0_is_zero);
        if do_shift {
            for r in 1..t {
                if let (Some(dst), Some(src)) = (
                    out.get_mut(r * n..(r + 1) * n),
                    self.inner.values.get((r - 1) * n..r * n),
                ) {
                    dst.copy_from_slice(src);
                }
            }
        } else if let (Some(dst), Some(src)) = (out.get_mut(n..), self.inner.values.get(n..)) {
            dst.copy_from_slice(src);
        }
        Ok(Array2::from_shape_vec((t, n), out)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
            .into_pyarray(py))
    }

    fn __repr__(&self) -> String {
        format!(
            "OptResult(solver={:?}, mode={:?}, shape=({}, {}), avg_holdings={:.1})",
            self.inner.solver,
            self.inner.mode,
            self.inner.dates.len(),
            self.inner.symbols.len(),
            self.inner.summary.avg_holdings,
        )
    }
}

impl PyOptResult {
    fn resolve_row_index(&self, day: Option<&Bound<'_, PyAny>>, arg: &str) -> PyResult<usize> {
        if self.inner.dates.is_empty() {
            return Err(PyValueError::new_err("OptResult has no dates"));
        }
        match day {
            None => Ok(self.inner.dates.len() - 1),
            Some(obj) => {
                let d = parse_py_date_like(obj, arg)?;
                let target_td = TradingDate::from(d);
                self.inner
                    .dates
                    .iter()
                    .position(|&td| td == target_td)
                    .ok_or_else(|| {
                        PyValueError::new_err(format!(
                            "{arg} {} not found in OptResult dates",
                            alfars_lab::execution::t2_weights::format_ymd(d)
                        ))
                    })
            }
        }
    }
}
