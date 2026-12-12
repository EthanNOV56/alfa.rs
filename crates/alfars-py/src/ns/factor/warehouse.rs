//! Declarative FactorWarehouse verb implementations backing `FactorNS`.

use std::path::PathBuf;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use crate::conversions::{expand_tilde, normalize_naive_date};
use crate::declarative_warehouse::{
    PyDeclarativeFactorBatchReport, PyDeclarativeFactorHistory, PyDeclarativeFactorPage,
    PyDeclarativeFactorRecord, PyFactorCandidate, PyFactorReservation, PyFactorWarehouseConfig,
    UNBOUND_WAREHOUSE_MSG, alias_record_to_py_candidate, extract_declarative_candidate,
    map_warehouse_err, parse_freshness_filter, parse_lifecycle_filter, parse_opt_iso_date,
    parse_opt_role,
};
use crate::lab::{PyLab, checked_lab};

pub(super) fn profile_impl(
    py: Python<'_>,
    lab_py: &Py<PyLab>,
) -> PyResult<PyFactorWarehouseConfig> {
    let lab_ref = lab_py.borrow(py);
    let lab = checked_lab(&lab_ref.inner)?;
    let cfg = lab
        .declarative_factor_warehouse()
        .ok_or_else(|| PyRuntimeError::new_err(UNBOUND_WAREHOUSE_MSG))?
        .config()
        .clone();
    Ok(PyFactorWarehouseConfig { inner: cfg })
}

pub(super) fn reserve_impl(
    py: Python<'_>,
    lab_py: &Py<PyLab>,
    candidate: &Bound<'_, PyAny>,
) -> PyResult<PyFactorReservation> {
    let lab_ref = lab_py.borrow(py);
    let has_decl = {
        let lab = checked_lab(&lab_ref.inner)?;
        lab.declarative_factor_warehouse().is_some()
    };
    if !has_decl {
        return Err(PyRuntimeError::new_err(UNBOUND_WAREHOUSE_MSG));
    }
    let mut input = extract_declarative_candidate(candidate)?;
    if input.universe.is_none()
        && let Some(dm) = lab_ref.default_mask_str(py)
    {
        input.universe = Some(dm);
    }
    let lab = checked_lab(&lab_ref.inner)?;
    let wh = lab
        .declarative_factor_warehouse()
        .ok_or_else(|| PyRuntimeError::new_err(UNBOUND_WAREHOUSE_MSG))?;
    let res = wh.reserve(&input).map_err(map_warehouse_err)?;
    Ok(PyFactorReservation { inner: res })
}

pub(super) struct TestBatchArgs<'a> {
    pub(super) candidates: &'a Bound<'a, PyAny>,
    pub(super) fdr_alpha: Option<f64>,
    pub(super) reason: Option<String>,
    pub(super) window: Option<&'a Bound<'a, PyAny>>,
    pub(super) train_end: Option<&'a Bound<'a, PyAny>>,
    pub(super) groups: Option<usize>,
    pub(super) ic_horizon: Option<usize>,
    pub(super) execution: Option<String>,
    pub(super) mask: Option<String>,
    pub(super) actor: Option<String>,
    pub(super) family: Option<String>,
}

pub(super) fn test_batch_impl(
    py: Python<'_>,
    lab_py: &Py<PyLab>,
    args: TestBatchArgs<'_>,
) -> PyResult<PyDeclarativeFactorBatchReport> {
    let TestBatchArgs {
        candidates,
        fdr_alpha,
        reason,
        window,
        train_end,
        groups,
        ic_horizon,
        execution,
        mask,
        actor,
        family,
    } = args;
    let lab_ref = lab_py.borrow(py);
    let has_decl = {
        let lab = checked_lab(&lab_ref.inner)?;
        lab.declarative_factor_warehouse().is_some()
    };
    if !has_decl {
        return Err(PyRuntimeError::new_err(UNBOUND_WAREHOUSE_MSG));
    }

    let mut inputs = Vec::new();
    for item in candidates.try_iter()? {
        inputs.push(extract_declarative_candidate(&item?)?);
    }

    let norm_window = if let Some(w) = window
        && !w.is_none()
    {
        let items: Vec<Bound<'_, PyAny>> = w.try_iter()?.collect::<PyResult<Vec<_>>>()?;
        let [s_obj, e_obj] = items.as_slice() else {
            return Err(PyValueError::new_err(
                "window must be a (start, end) 2-tuple",
            ));
        };
        let s = normalize_naive_date(s_obj, "window[0]")?
            .format("%Y-%m-%d")
            .to_string();
        let e = normalize_naive_date(e_obj, "window[1]")?
            .format("%Y-%m-%d")
            .to_string();
        Some((s, e))
    } else {
        None
    };
    let norm_train_end = parse_opt_iso_date(train_end, "train_end")?;
    let default_mask = mask.or_else(|| lab_ref.default_mask_str(py));

    let opts = alfars_lab::DeclarativeBatchOptions {
        fdr_alpha,
        reason,
        window: norm_window,
        train_end: norm_train_end,
        groups,
        ic_horizon,
        execution,
        default_mask,
        actor,
        family,
    };

    let mut lab = checked_lab(&lab_ref.inner)?;
    let cfg = lab
        .declarative_factor_warehouse()
        .ok_or_else(|| PyRuntimeError::new_err(UNBOUND_WAREHOUSE_MSG))?
        .config()
        .clone();
    let report = alfars_lab::run_declarative_test_batch(&mut lab, &inputs, &opts)
        .map_err(map_warehouse_err)?;
    Ok(PyDeclarativeFactorBatchReport {
        inner: report,
        config: cfg,
    })
}

pub(super) struct RevisePolicyArgs<'a> {
    pub(super) family_id: String,
    pub(super) fdr_method: &'a str,
    pub(super) fdr_alpha: f64,
    pub(super) minimum_effect: f64,
    pub(super) desired_power: f64,
    pub(super) actor: String,
    pub(super) reason: String,
    pub(super) min_monotonicity: Option<f64>,
}

pub(super) fn revise_policy_impl(
    py: Python<'_>,
    lab_py: &Py<PyLab>,
    args: RevisePolicyArgs<'_>,
) -> PyResult<PyDeclarativeFactorBatchReport> {
    let lab_ref = lab_py.borrow(py);
    let lab = checked_lab(&lab_ref.inner)?;
    let cfg = lab
        .declarative_factor_warehouse()
        .ok_or_else(|| PyRuntimeError::new_err(UNBOUND_WAREHOUSE_MSG))?
        .config()
        .clone();
    let report = alfars_lab::run_declarative_revise_policy(
        &lab,
        &args.family_id,
        args.fdr_method,
        args.fdr_alpha,
        args.minimum_effect,
        args.desired_power,
        args.min_monotonicity,
        &args.actor,
        &args.reason,
    )
    .map_err(map_warehouse_err)?;
    Ok(PyDeclarativeFactorBatchReport {
        inner: report,
        config: cfg,
    })
}

pub(super) fn get_impl(
    py: Python<'_>,
    lab_py: &Py<PyLab>,
    release_id: &str,
) -> PyResult<PyDeclarativeFactorRecord> {
    let lab_ref = lab_py.borrow(py);
    let lab = checked_lab(&lab_ref.inner)?;
    let wh = lab
        .declarative_factor_warehouse()
        .ok_or_else(|| PyRuntimeError::new_err(UNBOUND_WAREHOUSE_MSG))?;
    let rec = wh.get(release_id).map_err(map_warehouse_err)?;
    Ok(PyDeclarativeFactorRecord { inner: rec })
}

pub(super) fn history_impl(
    py: Python<'_>,
    lab_py: &Py<PyLab>,
    release_id: &str,
    after_event_id: Option<&str>,
    limit: usize,
) -> PyResult<PyDeclarativeFactorHistory> {
    let lab_ref = lab_py.borrow(py);
    let lab = checked_lab(&lab_ref.inner)?;
    let wh = lab
        .declarative_factor_warehouse()
        .ok_or_else(|| PyRuntimeError::new_err(UNBOUND_WAREHOUSE_MSG))?;
    let hist = wh
        .history(release_id, after_event_id, limit)
        .map_err(map_warehouse_err)?;
    Ok(PyDeclarativeFactorHistory { inner: hist })
}

pub(super) fn aliases_impl(
    py: Python<'_>,
    lab_py: &Py<PyLab>,
    release_id: &str,
    after_candidate_id: Option<&str>,
    limit: usize,
) -> PyResult<Vec<PyFactorCandidate>> {
    let lab_ref = lab_py.borrow(py);
    let lab = checked_lab(&lab_ref.inner)?;
    let wh = lab
        .declarative_factor_warehouse()
        .ok_or_else(|| PyRuntimeError::new_err(UNBOUND_WAREHOUSE_MSG))?;
    let aliases = wh
        .aliases(release_id, after_candidate_id, limit)
        .map_err(map_warehouse_err)?;
    Ok(aliases
        .into_iter()
        .map(alias_record_to_py_candidate)
        .collect())
}

pub(super) struct ListFactorsArgs<'a> {
    pub(super) status: &'a str,
    pub(super) freshness: Option<&'a str>,
    pub(super) family_id: Option<String>,
    pub(super) tags: Option<Vec<String>>,
    pub(super) after_release_id: Option<String>,
    pub(super) limit: usize,
    pub(super) role: Option<&'a str>,
    pub(super) pillar: Option<String>,
    pub(super) search: Option<String>,
}

pub(super) fn list_impl(
    py: Python<'_>,
    lab_py: &Py<PyLab>,
    args: ListFactorsArgs<'_>,
) -> PyResult<PyDeclarativeFactorPage> {
    let ListFactorsArgs {
        status,
        freshness,
        family_id,
        tags,
        after_release_id,
        limit,
        role,
        pillar,
        search,
    } = args;
    let eff_freshness = match freshness {
        Some(f) => f,
        None => match status {
            "rejected" | "invalidated" | "retired" | "any" => "any",
            _ => "valid",
        },
    };
    let lab_ref = lab_py.borrow(py);
    let has_decl = {
        let lab = checked_lab(&lab_ref.inner)?;
        lab.declarative_factor_warehouse().is_some()
    };
    if !has_decl {
        return Err(PyRuntimeError::new_err(UNBOUND_WAREHOUSE_MSG));
    }
    parse_lifecycle_filter(status)?;
    parse_freshness_filter(eff_freshness)?;
    let parsed_role = parse_opt_role(role)?;
    let mut norm_tags = tags.unwrap_or_default();
    if norm_tags.iter().any(|t| t.trim().is_empty()) {
        return Err(PyValueError::new_err("tags must be non-empty strings"));
    }
    norm_tags.sort_unstable();
    norm_tags.dedup();
    let tags_opt = if norm_tags.is_empty() {
        None
    } else {
        Some(norm_tags.as_slice())
    };

    let lab = checked_lab(&lab_ref.inner)?;
    let wh = lab
        .declarative_factor_warehouse()
        .ok_or_else(|| PyRuntimeError::new_err(UNBOUND_WAREHOUSE_MSG))?;
    let cfg = wh.config().clone();
    let page = wh
        .list_filtered(
            status,
            eff_freshness,
            family_id.as_deref(),
            tags_opt,
            parsed_role,
            pillar.as_deref(),
            search.as_deref(),
            after_release_id.as_deref(),
            limit,
        )
        .map_err(map_warehouse_err)?;
    Ok(PyDeclarativeFactorPage {
        inner: page,
        config: cfg,
    })
}

pub(super) fn export_catalog_impl(
    py: Python<'_>,
    lab_py: &Py<PyLab>,
    format: &str,
    role: Option<&str>,
    include_graveyard: bool,
    path: Option<PathBuf>,
) -> PyResult<String> {
    let parsed_role = parse_opt_role(role)?;
    let lab_ref = lab_py.borrow(py);
    let lab = checked_lab(&lab_ref.inner)?;
    let wh = lab
        .declarative_factor_warehouse()
        .ok_or_else(|| PyRuntimeError::new_err(UNBOUND_WAREHOUSE_MSG))?;
    let expanded = path.map(expand_tilde);
    alfars_lab::governance::declarative_warehouse::export_declarative_catalog_to_path(
        wh,
        format,
        parsed_role,
        include_graveyard,
        expanded.as_deref(),
    )
    .map_err(map_warehouse_err)
}
