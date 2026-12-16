//! Physical future-truncation zero-lookahead auditor backing
//! `AlfarsLab.audit_truncation(...)`.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::Instant;

use chrono::NaiveDate;
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use serde_json::Value;

use alfars_data::panel::dataspec::UniverseSpec;
use alfars_lab::pipeline::runner::{
    PipelineRunner, RawMatrix, TruncationAuditOutcome, TruncationTableAuditOptions,
    TruncationViolation, compare_callback_matrices_strict, compare_universe_matrices_detailed,
    update_per_key_max,
};
use alfars_lab::pipeline::{TruncationAuditReport, TruncationAuditRow, canonical_sha256_prefix16};

use super::helpers::{
    eval_universe_mask_raw_direct, extract_matrix_with_axes, is_mapping, naive_date_to_py,
    opt_window_to_naive_pair, pipeline_lab_err, py_type_name, universe_dto_to_py,
};
use super::results::PyTruncationAuditReport;
use super::spec::{PyPipeline, external_factor_panels, resolve_pipeline_book_config};
use crate::conversions::{normalize_naive_date, parse_window_pair, unwrap_eval_many_envelope};
use crate::dataspec::PyUniverseSpec;
use crate::factor::PyFactor;
use crate::lab::{DetachedLabError, PyLab, checked_lab, checked_lab_detached};
use crate::lab_direct::clone_truncated_in_memory_detached;

/// Resolve `universes` argument (`None`, `"all"`, single registered universe `str`, or
/// `Sequence[str]`) against the Lab's registered `UniverseSpec` / `field_universes`
/// plus optional pipeline-declared universes (`AF-100`).
fn resolve_audit_universes(
    universes: Option<&Bound<'_, PyAny>>,
    registered: &BTreeSet<String>,
) -> PyResult<Vec<String>> {
    let Some(obj) = universes else {
        return Ok(Vec::new());
    };
    if obj.is_none() {
        return Ok(Vec::new());
    }
    if let Ok(s) = obj.extract::<String>() {
        if s == "all" {
            if registered.is_empty() {
                return Err(PyValueError::new_err(
                    "audit_truncation(universes='all') found no registered universes on lab",
                ));
            }
            return Ok(registered.iter().cloned().collect());
        }
        if !registered.contains(&s) {
            return Err(PyValueError::new_err(format!(
                "audit_truncation: unknown universe {s:?} (registered: {:?})",
                registered.iter().collect::<Vec<_>>()
            )));
        }
        return Ok(vec![s]);
    }
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    for item in obj.try_iter()? {
        let name: String = item?
            .extract()
            .map_err(|_| PyTypeError::new_err("audit_truncation universes elements must be str"))?;
        if !registered.contains(&name) {
            return Err(PyValueError::new_err(format!(
                "audit_truncation: unknown universe {name:?} (registered: {:?})",
                registered.iter().collect::<Vec<_>>()
            )));
        }
        if seen.insert(name.clone()) {
            out.push(name);
        }
    }
    Ok(out)
}

/// Extract single `Factor` or `Mapping[str, Factor]` (or `eval_many` envelope, `AF-139`)
/// returned by a callback `builder_fn`.
fn extract_callback_factors(
    py: Python<'_>,
    result_obj: &Bound<'_, PyAny>,
) -> PyResult<Vec<(String, RawMatrix)>> {
    if let Some(unwrapped) = unwrap_eval_many_envelope(result_obj, "audit_truncation callback")? {
        return extract_callback_factors(py, unwrapped.as_any());
    }
    if result_obj.extract::<PyRef<'_, PyFactor>>().is_ok() {
        let mat = extract_matrix_with_axes(py, result_obj)?;
        return Ok(vec![("__factor__".to_string(), mat)]);
    }
    if is_mapping(result_obj) {
        let items = result_obj.call_method0("items")?;
        let mut out: Vec<(String, RawMatrix)> = Vec::new();
        for entry in items.try_iter()? {
            let (k, v): (Bound<'_, PyAny>, Bound<'_, PyAny>) = entry?.extract()?;
            let key = k.extract::<String>().map_err(|_| {
                PyTypeError::new_err("audit_truncation callback mapping keys must be str")
            })?;
            if v.extract::<PyRef<'_, PyFactor>>().is_err() {
                return Err(PyTypeError::new_err(format!(
                    "audit_truncation callback mapping value for {key:?} must be a Factor (got {})",
                    py_type_name(&v)
                )));
            }
            let mat = extract_matrix_with_axes(py, &v)?;
            out.push((key, mat));
        }
        if out.is_empty() {
            return Err(PyValueError::new_err(
                "audit_truncation callback returned an empty mapping",
            ));
        }
        out.sort_by(|a, b| a.0.cmp(&b.0));
        return Ok(out);
    }
    Err(PyTypeError::new_err(format!(
        "audit_truncation callback must return a Factor or Mapping[str, Factor] (got {})",
        py_type_name(result_obj)
    )))
}

struct AuditTruncationCallbackArgs<'py, 'a> {
    callback: Option<&'a Bound<'py, PyAny>>,
    trunc_dates: &'a Bound<'py, PyAny>,
    fit_window: Option<&'a Bound<'py, PyAny>>,
    inference_window: Option<&'a Bound<'py, PyAny>>,
    tol: f64,
    audit_universes: Vec<String>,
    audit_t0: Instant,
}

/// Shared sequential callback and/or universe-only physical future-truncation auditor (`AF-100`).
fn audit_truncation_callback_or_universes_for_lab(
    py: Python<'_>,
    lab_bound: &Bound<'_, PyLab>,
    args: AuditTruncationCallbackArgs<'_, '_>,
) -> PyResult<PyTruncationAuditReport> {
    let AuditTruncationCallbackArgs {
        callback,
        trunc_dates,
        fit_window,
        inference_window,
        tol,
        audit_universes,
        audit_t0,
    } = args;

    let mut norm_trunc: Vec<NaiveDate> = Vec::new();
    for item in trunc_dates.try_iter()? {
        norm_trunc.push(normalize_naive_date(&item?, "trunc_dates")?);
    }
    if norm_trunc.is_empty() {
        return Err(PyValueError::new_err(
            "audit_truncation requires at least one trunc_date",
        ));
    }
    if !tol.is_finite() || tol < 0.0 {
        return Err(PyValueError::new_err(format!(
            "tol must be finite >= 0.0 (got {tol})"
        )));
    }

    let norm_fit = if let Some(fw) = fit_window
        && !fw.is_none()
    {
        Some(parse_window_pair(fw, "fit_window")?)
    } else {
        None
    };

    let norm_inf = if let Some(iw) = inference_window
        && !iw.is_none()
    {
        Some(parse_window_pair(iw, "inference_window")?)
    } else {
        None
    };

    let py_lab_ref = lab_bound.borrow();
    let inner_arc = Arc::clone(&py_lab_ref.inner);
    let (budget_max_bytes, budget_max_threads, lab_cutoff_date, has_trunc_origin) = {
        let g = checked_lab(&inner_arc)?;
        let lc = g.epoch_snapshot().and_then(|(ts, _)| {
            let last_micros = ts.micros().saturating_sub(1);
            i64::try_from(last_micros)
                .ok()
                .and_then(chrono::DateTime::from_timestamp_micros)
                .map(|dt| dt.date_naive())
        });
        (
            g.budget_max_bytes(),
            g.budget_max_threads(),
            lc,
            g.in_memory_state().is_some(),
        )
    };
    if !has_trunc_origin {
        return Err(PyRuntimeError::new_err(
            "lab.audit_truncation() requires a Lab built via AlfarsLab.from_data_spec(...), \
             AlfarsLab.from_parquet(...), or AlfarsLab.from_dataframe(...) so source rows can be physically truncated",
        ));
    }
    let (orig_start_opt, default_mask_snap, reg_specs_rust, field_univs) = {
        let sess = py_lab_ref
            .session
            .lock()
            .map_err(|_| PyRuntimeError::new_err("session lock poisoned"))?;
        let orig_start_opt = sess.data_range.map(|(s, _)| s);
        let dm = sess
            .default_mask
            .as_ref()
            .and_then(|m| m.bind(py).extract::<String>().ok());
        let reg_specs: Vec<UniverseSpec> = sess.universe_specs.values().cloned().collect();
        let field_u: Vec<(String, String)> = sess
            .field_universes
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        (orig_start_opt, dm, reg_specs, field_u)
    };
    drop(py_lab_ref);

    for &t_star in &norm_trunc {
        let t_iso = t_star.format("%Y-%m-%d").to_string();
        if let Some(lc) = lab_cutoff_date
            && t_star > lc
        {
            return Err(PyValueError::new_err(format!(
                "trunc_date {t_iso} exceeds lab.cutoff ({})",
                lc.format("%Y-%m-%d")
            )));
        }
        if let Some(orig_start) = orig_start_opt
            && t_star < orig_start
        {
            return Err(PyValueError::new_err(format!(
                "trunc_date {t_iso} is before data_range start ({})",
                orig_start.format("%Y-%m-%d")
            )));
        }
        if let Some((_, fit_end)) = norm_fit
            && t_star < fit_end
        {
            return Err(PyValueError::new_err(format!(
                "trunc_date {t_iso} is before fit_window end ({})",
                fit_end.format("%Y-%m-%d")
            )));
        }
        if let Some((inf_start, _)) = norm_inf
            && t_star < inf_start
        {
            return Err(PyValueError::new_err(format!(
                "trunc_date {t_iso} is before inference_window start ({})",
                inf_start.format("%Y-%m-%d")
            )));
        }
    }

    // Evaluate full run ONCE on parent lab.
    let full_factors: Vec<(String, RawMatrix)> = if let Some(cb) = callback {
        let full_obj = cb.call1((lab_bound,))?;
        extract_callback_factors(py, &full_obj)?
    } else {
        Vec::new()
    };
    let mut full_univs: Vec<(String, RawMatrix)> = Vec::with_capacity(audit_universes.len());
    for u_name in &audit_universes {
        full_univs.push((
            u_name.clone(),
            eval_universe_mask_raw_direct(py, lab_bound.as_any(), u_name)?,
        ));
    }

    let mut reg_specs: Vec<Py<PyAny>> = Vec::with_capacity(reg_specs_rust.len());
    for u in reg_specs_rust {
        reg_specs.push(
            Bound::new(py, PyUniverseSpec { inner: u })?
                .into_any()
                .unbind(),
        );
    }

    let start_cmp_iso: Option<String> = norm_inf.map(|(s, _)| s.format("%Y-%m-%d").to_string());
    let univ_start_iso: String = orig_start_opt
        .map(|d| d.format("%Y-%m-%d").to_string())
        .or_else(|| {
            full_univs
                .first()
                .and_then(|(_, m)| m.dates.first().cloned())
        })
        .unwrap_or_else(|| "1900-01-01".to_string());
    let trunc_isos: Vec<String> = norm_trunc
        .iter()
        .map(|d| d.format("%Y-%m-%d").to_string())
        .collect();

    let mut per_date: Vec<TruncationAuditRow> = Vec::with_capacity(norm_trunc.len());
    let mut per_key_max_diff: BTreeMap<String, f64> = BTreeMap::new();
    let mut first_violation: Option<TruncationViolation> = None;

    for (&t_star, t_iso) in norm_trunc.iter().zip(trunc_isos.iter()) {
        let t0 = Instant::now();

        // Construct physically truncated child lab with the GIL released so in-process
        // Python HTTP sources (e.g. ClickHouse mocks) cannot deadlock (`AF-147`).
        let trunc_py_lab = clone_truncated_in_memory_detached(py, &inner_arc, t_star)?;
        let trunc_lab: Bound<'_, PyAny> = Bound::new(py, trunc_py_lab)?.into_any();

        // Configure child lab, invoke callback and/or universes, ALWAYS closing child lab.
        type NamedMatrices = Vec<(String, RawMatrix)>;
        let run_res: PyResult<(NamedMatrices, NamedMatrices)> = (|| {
            if budget_max_bytes.is_some() || budget_max_threads.is_some() {
                let bkw = PyDict::new(py);
                bkw.set_item("max_bytes", budget_max_bytes)?;
                bkw.set_item("max_threads", budget_max_threads)?;
                trunc_lab.getattr("set_budget")?.call((), Some(&bkw))?;
            }
            let t_star_py = naive_date_to_py(py, t_star)?;
            trunc_lab.call_method1("set_cutoff", (&t_star_py,))?;
            if let Some(orig_start) = orig_start_opt {
                let orig_start_py = naive_date_to_py(py, orig_start)?;
                trunc_lab.call_method1("set_data_range", (&orig_start_py, &t_star_py))?;
            }
            if !reg_specs.is_empty() {
                let args = PyTuple::new(py, reg_specs.iter().map(|s| s.bind(py)))?;
                trunc_lab
                    .getattr("universe")?
                    .getattr("register")?
                    .call(args, None)?;
            } else {
                for (u_name, u_expr) in &field_univs {
                    trunc_lab
                        .getattr("universe")?
                        .call_method1("from_field", (u_name.as_str(), u_expr.as_str()))?;
                }
            }
            if let Some(ref dm) = default_mask_snap {
                trunc_lab.call_method1("set_default_mask", (dm.as_str(),))?;
            }
            let t_facs = if let Some(cb) = callback {
                let trunc_obj = cb.call1((&trunc_lab,))?;
                extract_callback_factors(py, &trunc_obj)?
            } else {
                Vec::new()
            };
            let mut t_univs = Vec::with_capacity(audit_universes.len());
            for u_name in &audit_universes {
                t_univs.push((
                    u_name.clone(),
                    eval_universe_mask_raw_direct(py, &trunc_lab, u_name)?,
                ));
            }
            Ok((t_facs, t_univs))
        })();
        drop(trunc_lab.call_method0("close"));
        let (trunc_factors, trunc_univs) = run_res?;

        let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;

        let mut row_max = 0.0_f64;
        let mut min_dates = usize::MAX;
        let mut min_syms = usize::MAX;
        let mut row_univ_mismatches: usize = 0;

        if callback.is_some() {
            let keys_match = full_factors.len() == trunc_factors.len()
                && full_factors
                    .iter()
                    .zip(trunc_factors.iter())
                    .all(|((fk, _), (tk, _))| fk == tk);

            if !keys_match {
                row_max = f64::INFINITY;
                min_dates = 0;
                min_syms = 0;
                update_per_key_max(&mut per_key_max_diff, "__keys__", f64::INFINITY);
                if first_violation.is_none() {
                    first_violation = Some(TruncationViolation {
                        trunc_date: t_iso.clone(),
                        key: "__keys__".to_string(),
                        trade_date: t_iso.clone(),
                        symbol: "<callback_keys_mismatch>".to_string(),
                        full_val: full_factors.len() as f64,
                        trunc_val: trunc_factors.len() as f64,
                        abs_diff: f64::INFINITY,
                    });
                }
            } else {
                for ((key, f_mat), (_, t_mat)) in full_factors.iter().zip(trunc_factors.iter()) {
                    let cmp = compare_callback_matrices_strict(
                        f_mat,
                        t_mat,
                        start_cmp_iso.as_deref(),
                        t_iso,
                        tol,
                        key,
                    );
                    update_per_key_max(&mut per_key_max_diff, key, cmp.max_abs_diff);
                    if first_violation.is_none() {
                        first_violation = cmp.first_violation;
                    }
                    if cmp.max_abs_diff.is_nan() || row_max.is_nan() {
                        row_max = f64::NAN;
                    } else if cmp.max_abs_diff > row_max {
                        row_max = cmp.max_abs_diff;
                    }
                    min_dates = min_dates.min(cmp.n_dates);
                    min_syms = min_syms.min(cmp.n_symbols);
                }
            }
        }

        for ((u_name, f_u), (_, t_u)) in full_univs.iter().zip(trunc_univs.iter()) {
            let u_key = format!("universe:{u_name}");
            let u_cmp =
                compare_universe_matrices_detailed(f_u, t_u, &univ_start_iso, t_iso, &u_key);
            row_univ_mismatches += u_cmp.mismatches;
            update_per_key_max(&mut per_key_max_diff, &u_key, u_cmp.max_abs_diff);
            if first_violation.is_none() {
                first_violation = u_cmp.first_violation;
            }
            if u_cmp.max_abs_diff > row_max && !row_max.is_nan() {
                row_max = u_cmp.max_abs_diff;
            }
            min_dates = min_dates.min(u_cmp.n_dates);
            min_syms = min_syms.min(u_cmp.n_symbols);
        }

        if min_dates == usize::MAX {
            min_dates = 0;
        }
        if min_syms == usize::MAX {
            min_syms = 0;
        }

        let row_passed = row_max.is_finite()
            && row_max <= tol
            && row_univ_mismatches == 0
            && min_dates > 0
            && min_syms > 0;
        per_date.push(TruncationAuditRow {
            trunc_date: t_iso.clone(),
            n_dates: min_dates,
            n_symbols: min_syms,
            universe_mismatch_cells: row_univ_mismatches,
            signal_max_abs_diff: row_max,
            weight_max_abs_diff: None,
            max_abs_diff: row_max,
            passed: row_passed,
            elapsed_ms,
        });
    }

    let fp_desc = if let Some(cb) = callback {
        let cb_name = cb
            .getattr("__qualname__")
            .or_else(|_| cb.getattr("__name__"))
            .and_then(|s| s.extract::<String>())
            .unwrap_or_else(|_| "callback".to_string());
        let key_list: Vec<&str> = full_factors.iter().map(|(k, _)| k.as_str()).collect();
        format!("callback:{cb_name}:{key_list:?}:universes:{audit_universes:?}")
    } else {
        format!("universes:{audit_universes:?}")
    };
    let fp = canonical_sha256_prefix16(&Value::String(fp_desc));
    let total_elapsed_ms = audit_t0.elapsed().as_secs_f64() * 1000.0;
    let report =
        TruncationAuditReport::from_rows(&fp, &trunc_isos, tol, per_date, total_elapsed_ms);
    Ok(PyTruncationAuditReport {
        inner: report,
        per_key_max_diff,
        first_violation,
    })
}

/// Typed internal argument bundle for `audit_truncation_for_lab`.
pub(crate) struct AuditTruncationArgs<'py, 'a> {
    pub(crate) pipeline: Option<&'a Bound<'py, PyAny>>,
    pub(crate) trunc_dates: &'a Bound<'py, PyAny>,
    pub(crate) fit_window: Option<&'a Bound<'py, PyAny>>,
    pub(crate) inference_window: Option<&'a Bound<'py, PyAny>>,
    pub(crate) tol: f64,
    pub(crate) max_threads: Option<usize>,
    pub(crate) universes: Option<&'a Bound<'py, PyAny>>,
}

/// Internal Rust orchestration entry point backing `AlfarsLab.audit_truncation(...)` (`AF-100`).
///
/// Accepts a `Pipeline`, a callable `builder_fn(lab) -> Factor | Mapping[str, Factor]`, or
/// `None` (when `universes=` is supplied) and verifies physical future-truncation invariance.
pub(crate) fn audit_truncation_for_lab(
    py: Python<'_>,
    lab_bound: &Bound<'_, PyLab>,
    args: AuditTruncationArgs<'_, '_>,
) -> PyResult<PyTruncationAuditReport> {
    let AuditTruncationArgs {
        pipeline,
        trunc_dates,
        fit_window,
        inference_window,
        tol,
        max_threads,
        universes,
    } = args;

    let audit_t0 = Instant::now();

    let target_opt = pipeline.filter(|p| !p.is_none());

    // Collect currently registered universe names (+ pipeline universes if target is a Pipeline).
    let mut registered_univ_names: BTreeSet<String> = {
        let py_lab_ref = lab_bound.borrow();
        let sess = py_lab_ref
            .session
            .lock()
            .map_err(|_| PyRuntimeError::new_err("session lock poisoned"))?;
        let mut set: BTreeSet<String> = sess.universe_specs.keys().cloned().collect();
        set.extend(sess.field_universes.keys().cloned());
        set
    };
    if let Some(target) = target_opt
        && let Ok(p) = target.extract::<PyRef<'_, PyPipeline>>()
    {
        for dto in &p.spec.universes {
            registered_univ_names.insert(dto.name.clone());
        }
    }

    let audit_universes = resolve_audit_universes(universes, &registered_univ_names)?;

    let Some(target) = target_opt else {
        if audit_universes.is_empty() {
            return Err(PyValueError::new_err(
                "audit_truncation requires a Pipeline/callable target or universes=",
            ));
        }
        return audit_truncation_callback_or_universes_for_lab(
            py,
            lab_bound,
            AuditTruncationCallbackArgs {
                callback: None,
                trunc_dates,
                fit_window,
                inference_window,
                tol,
                audit_universes,
                audit_t0,
            },
        );
    };

    let pipe_ref = match target.extract::<PyRef<'_, PyPipeline>>() {
        Ok(p) => p,
        Err(_) => {
            if target.is_callable() {
                return audit_truncation_callback_or_universes_for_lab(
                    py,
                    lab_bound,
                    AuditTruncationCallbackArgs {
                        callback: Some(target),
                        trunc_dates,
                        fit_window,
                        inference_window,
                        tol,
                        audit_universes,
                        audit_t0,
                    },
                );
            }
            return Err(PyTypeError::new_err(format!(
                "target must be a Pipeline, callable builder_fn(lab) -> Factor | Mapping[str, Factor], or None (with universes=) (got {})",
                py_type_name(target)
            )));
        }
    };
    let pipe_clone = pipe_ref.clone();
    let pipe_fp = pipe_ref.fingerprint(py)?;
    drop(pipe_ref);

    let mut norm_trunc: Vec<NaiveDate> = Vec::new();
    for item in trunc_dates.try_iter()? {
        norm_trunc.push(normalize_naive_date(&item?, "trunc_dates")?);
    }
    if norm_trunc.is_empty() {
        return Err(PyValueError::new_err(
            "audit_truncation requires at least one trunc_date",
        ));
    }
    if !tol.is_finite() || tol < 0.0 {
        return Err(PyValueError::new_err(format!(
            "tol must be finite >= 0.0 (got {tol})"
        )));
    }

    let norm_fit = opt_window_to_naive_pair(fit_window, "fit_window")?;
    let norm_inf = opt_window_to_naive_pair(inference_window, "inference_window")?;

    // Sync pipeline universes into Python wrapper session metadata.
    if !pipe_clone.spec.universes.is_empty() {
        let mut univ_args = Vec::with_capacity(pipe_clone.spec.universes.len());
        for dto in &pipe_clone.spec.universes {
            univ_args.push(universe_dto_to_py(py, dto)?);
        }
        let args_tuple = PyTuple::new(py, univ_args)?;
        lab_bound
            .as_any()
            .getattr("universe")?
            .getattr("register")?
            .call(args_tuple, None)?;
    }

    let default_mask_py = lab_bound.as_any().getattr("default_mask")?;
    let default_mask_str: Option<String> = default_mask_py
        .extract::<String>()
        .ok()
        .filter(|s| !s.is_empty());
    let opt_cfg = resolve_pipeline_book_config(py, &pipe_clone, &default_mask_py)?;

    let inner_arc = Arc::clone(&lab_bound.borrow().inner);
    let audit_opts = TruncationTableAuditOptions {
        fit_window: norm_fit,
        inference_window: norm_inf,
        optimizer: opt_cfg,
        external_factors: external_factor_panels(&pipe_clone.external_factors),
        default_mask: default_mask_str,
        extra_universes: audit_universes,
        max_threads,
        physical_date_col: None,
        fingerprint_override: Some(pipe_fp),
    };
    let spec_for_audit = pipe_clone.spec;
    let outcome: TruncationAuditOutcome = py
        .detach(move || {
            let mut guard = checked_lab_detached(&inner_arc)?;
            PipelineRunner::audit_truncation_for_lab(
                &mut guard,
                &spec_for_audit,
                &norm_trunc,
                tol,
                &audit_opts,
            )
            .map_err(DetachedLabError::Lab)
        })
        .map_err(|err| err.into_py_err(pipeline_lab_err))?;

    Ok(PyTruncationAuditReport {
        inner: outcome.report,
        per_key_max_diff: outcome.per_key_max_diff,
        first_violation: outcome.first_violation,
    })
}
