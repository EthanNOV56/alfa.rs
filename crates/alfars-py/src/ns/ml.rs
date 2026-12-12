//! Native Rust `MlNS` (`lab.ml`) — zero-PII desensitized ML bundle export,
//! verified prediction round-trip import (`AF-146` Phase 1), and declarative
//! remote HTTP compute backend adapter (`AF-148`).

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::Arc;

use numpy::PyReadonlyArray2;
use pyo3::exceptions::{PyMemoryError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyModule, PyString};

use alfars_contracts::market::missing::MissingReason;
use alfars_core::time::{MarketTz, TradingDate};
use alfars_data::panel::dataspec::redact_sensitive;
use alfars_lab::{
    BundleTransform, DesensitizedExportRequest, LabError, export_desensitized_bundle,
    import_desensitized_predictions, import_desensitized_predictions_npy,
    import_desensitized_predictions_npy_bytes, verify_desensitized_bundle_dir,
};

use crate::conversions::{
    OptArg, expand_tilde, extract_mask_arg, extract_strat_factor_records, lab_err,
    unwrap_eval_many_envelope,
};
use crate::factor::PyFactor;
use crate::lab::{PyLab, checked_lab};
use crate::ns::factor_ops::{eval_factors_inner, factor_from_matrix_raw};

fn is_mapping(obj: &Bound<'_, PyAny>) -> bool {
    if obj.cast::<PyDict>().is_ok() {
        return true;
    }
    if let Ok(abc) = PyModule::import(obj.py(), "collections.abc")
        && let Ok(mapping_cls) = abc.getattr("Mapping")
        && let Ok(ok) = obj.is_instance(&mapping_cls)
    {
        return ok;
    }
    false
}

fn is_pathlike(py: Python<'_>, obj: &Bound<'_, PyAny>) -> bool {
    if obj.is_instance_of::<PyString>() {
        return true;
    }
    if let Ok(os) = PyModule::import(py, "os")
        && let Ok(cls) = os.getattr("PathLike")
        && let Ok(ok) = obj.is_instance(&cls)
    {
        return ok;
    }
    false
}

fn map_ml_bundle_err(err: LabError) -> PyErr {
    match &err {
        LabError::Internal(msg)
            if msg.contains("must NOT be inside bundle_dir")
                || msg.contains("must not be inside key_path")
                || msg.contains("bundle_id mismatch")
                || msg.contains("prediction shape")
                || msg.contains("purge_gap")
                || msg.contains("unknown bundle transform")
                || msg.contains("non-empty")
                || msg.contains("expected 2D")
                || msg.contains("unsupported .npy")
                || msg.contains("invalid .npy")
                || msg.contains("not a valid permutation")
                || msg.contains("tampered")
                || msg.contains("manifest")
                || msg.contains("disallowed file")
                || msg.contains("sha256") =>
        {
            PyValueError::new_err(msg.clone())
        }
        LabError::ResourceLimit { detail } => PyMemoryError::new_err(detail.clone()),
        _ => lab_err(err),
    }
}

fn extract_host_secret(raw_url: &str) -> Option<String> {
    let after_scheme = raw_url
        .split_once("://")
        .map(|(_, rest)| rest)
        .unwrap_or(raw_url);
    let authority = after_scheme.split(['/', '?', '#']).next()?;
    let host_port = authority
        .rsplit_once('@')
        .map(|(_, hp)| hp)
        .unwrap_or(authority);
    let host = if let Some(rest) = host_port.strip_prefix('[') {
        rest.split(']').next().unwrap_or(host_port).trim()
    } else {
        host_port.split(':').next().unwrap_or(host_port).trim()
    };
    (!host.is_empty()).then(|| host.to_string())
}

const REMOTE_HTTP_POST_HELPER_PY: &str = r#"
import ssl
import urllib.error
import urllib.request

class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(
            req.full_url, code, f"HTTP redirect ({code}) disallowed", headers, fp
        )
    def http_error_302(self, req, fp, code, msg, headers):
        raise urllib.error.HTTPError(
            req.full_url, code, f"HTTP redirect ({code}) disallowed", headers, fp
        )
    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302

def _post_bundle(url, zip_bytes, headers, timeout_secs, verify_tls, allow_redirects):
    req = urllib.request.Request(url, data=zip_bytes, headers=headers, method="POST")
    ctx = ssl.create_default_context()
    if not verify_tls:
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
    handlers = [urllib.request.HTTPSHandler(context=ctx)]
    if not allow_redirects:
        handlers.append(_NoRedirectHandler())
    opener = urllib.request.build_opener(*handlers)
    try:
        with opener.open(req, timeout=timeout_secs) as resp:
            status = getattr(resp, "status", None)
            if status is None:
                status = resp.getcode()
            resp_bundle_id = resp.headers.get("X-Alfars-Bundle-Id")
            body = resp.read()
            return (int(status), resp_bundle_id, body, None)
    except urllib.error.HTTPError as exc:
        err_body = ""
        try:
            raw = exc.read(512)
            if isinstance(raw, bytes):
                err_body = raw.decode("utf-8", errors="replace")
        except Exception:
            pass
        finally:
            try:
                exc.close()
            except Exception:
                pass
        detail = f"HTTP {exc.code} {exc.reason}"
        if err_body:
            detail = f"{detail}: {err_body}"
        return (None, None, None, detail)
    except Exception as exc:
        return (None, None, None, f"{type(exc).__name__}: {exc}")
"#;

/// Declarative remote HTTP compute backend adapter built strictly atop
/// zero-PII `DesensitizedBundle` (`AF-148`).
#[pyclass(name = "RemoteHttpBackend", from_py_object)]
#[derive(Debug, Clone)]
pub struct PyRemoteHttpBackend {
    url: Option<String>,
    url_env: String,
    token_env: Option<String>,
    auth_header: String,
    auth_scheme: String,
    headers: Vec<(String, String)>,
    timeout_secs: f64,
    verify_tls: bool,
    allow_redirects: bool,
}

#[pymethods]
impl PyRemoteHttpBackend {
    #[new]
    #[pyo3(signature = (
        *,
        url=None,
        url_env="ALFARS_ML_REMOTE_URL",
        token_env=Some("ALFARS_ML_REMOTE_TOKEN"),
        auth_header="Authorization",
        auth_scheme="Bearer",
        headers=None,
        timeout_secs=300.0,
        verify_tls=true,
        allow_redirects=false,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        url: Option<String>,
        url_env: &str,
        token_env: Option<&str>,
        auth_header: &str,
        auth_scheme: &str,
        headers: Option<&Bound<'_, PyAny>>,
        timeout_secs: f64,
        verify_tls: bool,
        allow_redirects: bool,
    ) -> PyResult<Self> {
        let cleaned_url = match url {
            Some(raw) => {
                if raw.contains('\r') || raw.contains('\n') {
                    return Err(PyValueError::new_err(
                        "RemoteHttpBackend: url must not contain CR/LF",
                    ));
                }
                let trimmed = raw.trim();
                if !(trimmed.starts_with("http://") || trimmed.starts_with("https://")) {
                    return Err(PyValueError::new_err(
                        "RemoteHttpBackend: url must start with 'http://' or 'https://'",
                    ));
                }
                Some(trimmed.to_string())
            }
            None => None,
        };

        let cleaned_url_env = url_env.trim().to_string();
        if cleaned_url.is_none() && cleaned_url_env.is_empty() {
            return Err(PyValueError::new_err(
                "RemoteHttpBackend: url_env must be non-empty when url is None",
            ));
        }

        let cleaned_token_env = token_env
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);

        if auth_header.contains('\r') || auth_header.contains('\n') {
            return Err(PyValueError::new_err(
                "RemoteHttpBackend: auth_header must not contain CR/LF",
            ));
        }
        let cleaned_auth_header = auth_header.trim();
        if cleaned_auth_header.is_empty() {
            return Err(PyValueError::new_err(
                "RemoteHttpBackend: auth_header must be non-empty",
            ));
        }

        if auth_scheme.contains('\r') || auth_scheme.contains('\n') {
            return Err(PyValueError::new_err(
                "RemoteHttpBackend: auth_scheme must not contain CR/LF",
            ));
        }
        let cleaned_auth_scheme = auth_scheme.trim().to_string();

        let mut parsed_headers: Vec<(String, String)> = Vec::new();
        if let Some(hdr_obj) = headers
            && !hdr_obj.is_none()
        {
            if !is_mapping(hdr_obj) {
                return Err(PyValueError::new_err(
                    "RemoteHttpBackend: headers must be a mapping of str -> str",
                ));
            }
            for entry in hdr_obj.call_method0("items")?.try_iter()? {
                let (k_obj, v_obj): (Bound<'_, PyAny>, Bound<'_, PyAny>) = entry?.extract()?;
                let k: String = k_obj.extract().map_err(|_| {
                    PyValueError::new_err("RemoteHttpBackend: header names must be str")
                })?;
                let v: String = v_obj.extract().map_err(|_| {
                    PyValueError::new_err("RemoteHttpBackend: header values must be str")
                })?;
                if k.contains('\r') || k.contains('\n') || k.trim().is_empty() {
                    return Err(PyValueError::new_err(
                        "RemoteHttpBackend: header names must be non-empty and must not contain CR/LF",
                    ));
                }
                if v.contains('\r') || v.contains('\n') {
                    return Err(PyValueError::new_err(
                        "RemoteHttpBackend: header values must not contain CR/LF",
                    ));
                }
                parsed_headers.push((k.trim().to_string(), v));
            }
        }

        if !timeout_secs.is_finite() || timeout_secs <= 0.0 {
            return Err(PyValueError::new_err(
                "RemoteHttpBackend: timeout_secs must be finite and > 0",
            ));
        }

        Ok(Self {
            url: cleaned_url,
            url_env: cleaned_url_env,
            token_env: cleaned_token_env,
            auth_header: cleaned_auth_header.to_string(),
            auth_scheme: cleaned_auth_scheme,
            headers: parsed_headers,
            timeout_secs,
            verify_tls,
            allow_redirects,
        })
    }

    #[getter]
    fn url_env(&self) -> &str {
        &self.url_env
    }

    #[getter]
    fn token_env(&self) -> Option<&str> {
        self.token_env.as_deref()
    }

    #[getter]
    fn auth_header(&self) -> &str {
        &self.auth_header
    }

    #[getter]
    fn auth_scheme(&self) -> &str {
        &self.auth_scheme
    }

    #[getter]
    fn timeout_secs(&self) -> f64 {
        self.timeout_secs
    }

    #[getter]
    fn verify_tls(&self) -> bool {
        self.verify_tls
    }

    #[getter]
    fn allow_redirects(&self) -> bool {
        self.allow_redirects
    }

    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let d = PyDict::new(py);
        d.set_item("kind", "remote_http")?;
        d.set_item("timeout_secs", self.timeout_secs)?;
        d.set_item("verify_tls", self.verify_tls)?;
        d.set_item("allow_redirects", self.allow_redirects)?;
        Ok(d.unbind())
    }

    fn to_json(&self) -> PyResult<String> {
        let payload = serde_json::json!({
            "kind": "remote_http",
            "timeout_secs": self.timeout_secs,
            "verify_tls": self.verify_tls,
            "allow_redirects": self.allow_redirects,
        });
        serde_json::to_string(&payload)
            .map_err(|e| PyRuntimeError::new_err(format!("RemoteHttpBackend.to_json failed: {e}")))
    }

    fn __repr__(&self) -> String {
        format!(
            "RemoteHttpBackend(timeout_secs={}, verify_tls={}, allow_redirects={})",
            self.timeout_secs, self.verify_tls, self.allow_redirects
        )
    }
}

fn resolve_bundle_factors<'py>(
    py: Python<'py>,
    lab_py: &Py<PyLab>,
    factors: &Bound<'py, PyAny>,
    eff_mask: Option<&Py<PyAny>>,
) -> PyResult<(Vec<Bound<'py, PyAny>>, Vec<String>)> {
    let source_obj: Bound<'py, PyAny> =
        if let Some(unwrapped) = unwrap_eval_many_envelope(factors, "ml.export_bundle")? {
            unwrapped.into_any()
        } else {
            factors.clone()
        };

    let (mut items, mut names): (Vec<Bound<'py, PyAny>>, Vec<String>) = if is_mapping(&source_obj) {
        let mut ns = Vec::new();
        let mut vals = Vec::new();
        for entry in source_obj.call_method0("items")?.try_iter()? {
            let (k, v): (Bound<'py, PyAny>, Bound<'py, PyAny>) = entry?.extract()?;
            ns.push(k.str()?.to_string());
            vals.push(v);
        }
        (vals, ns)
    } else {
        let mut vals = Vec::new();
        for item in source_obj.try_iter()? {
            vals.push(item?);
        }
        let ns: Vec<String> = (0..vals.len()).map(|i| format!("f{i}")).collect();
        (vals, ns)
    };

    if items.is_empty() {
        return Err(PyValueError::new_err(
            "ml.export_bundle requires at least one factor",
        ));
    }

    let expr_indices: Vec<usize> = items
        .iter()
        .enumerate()
        .filter_map(|(i, it)| it.is_instance_of::<PyString>().then_some(i))
        .collect();

    if !expr_indices.is_empty() {
        let mut expr_items: Vec<(String, String)> = Vec::with_capacity(expr_indices.len());
        let mut seen_keys: BTreeSet<String> = BTreeSet::new();
        let mut idx_to_key: Vec<(usize, String)> = Vec::with_capacity(expr_indices.len());
        for (pos, &idx) in expr_indices.iter().enumerate() {
            let mut key = names.get(idx).cloned().unwrap_or_default();
            if !seen_keys.insert(key.clone()) {
                key = format!("{key}__{pos}");
                seen_keys.insert(key.clone());
            }
            let item = items
                .get(idx)
                .ok_or_else(|| PyRuntimeError::new_err("feature index out of bounds"))?;
            let expr_str: String = item.extract()?;
            expr_items.push((key.clone(), expr_str));
            idx_to_key.push((idx, key));
        }

        let mask_str: Option<String> = eff_mask.and_then(|m| m.bind(py).extract::<String>().ok());
        let inner_arc = Arc::clone(&lab_py.borrow(py).inner);
        let batch_sz = Some(expr_items.len().max(1));
        let many_py = eval_factors_inner(
            py, inner_arc, expr_items, "long", None, mask_str, "CN", None, batch_sz, None, None,
            None, true,
        )?;
        let many_dict = many_py.bind(py).cast::<PyDict>()?;
        let evaluated = many_dict
            .get_item("factors")?
            .ok_or_else(|| PyRuntimeError::new_err("eval_many missing 'factors'"))?;
        let eval_dict = evaluated.cast::<PyDict>()?;
        for (idx, key) in idx_to_key {
            let fac = eval_dict.get_item(&key)?.ok_or_else(|| {
                PyRuntimeError::new_err(format!("missing evaluated feature {key:?}"))
            })?;
            if let Some(slot) = items.get_mut(idx) {
                *slot = fac;
            }
        }
    }

    // Ensure non-empty unique feature names for private_key.json
    let mut used = BTreeSet::new();
    for (i, nm) in names.iter_mut().enumerate() {
        if nm.trim().is_empty() {
            *nm = format!("f{i}");
        }
        if !used.insert(nm.clone()) {
            *nm = format!("{nm}__{i}");
            used.insert(nm.clone());
        }
    }

    Ok((items, names))
}

/// `lab.ml` namespace: zero-PII desensitized ML bundle export and verified prediction import (`AF-146`).
#[pyclass(name = "MlNS")]
pub struct PyMlNS {
    pub(crate) lab: Py<PyLab>,
}

#[pymethods]
impl PyMlNS {
    /// Export a zero-PII desensitized ML training bundle (`.npy` payloads + `manifest.json`)
    /// strictly bounded by `lab.cutoff`, saving the inverse permutation key outside `bundle_dir`
    /// at `key_path`.
    #[pyo3(signature = (
        factors,
        *,
        bundle_dir,
        key_path,
        label=None,
        mask=OptArg::Unset,
        purge_gap=None,
        transform="cs_rank_gauss",
        seed=42,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn export_bundle(
        &self,
        py: Python<'_>,
        factors: &Bound<'_, PyAny>,
        bundle_dir: PathBuf,
        key_path: PathBuf,
        label: Option<String>,
        mask: OptArg<Option<Py<PyAny>>>,
        purge_gap: Option<usize>,
        transform: &str,
        seed: u64,
    ) -> PyResult<Py<PyDict>> {
        let parsed_transform =
            BundleTransform::parse(transform).map_err(|e| PyValueError::new_err(format!("{e}")))?;
        let bundle_dir = expand_tilde(bundle_dir);
        let key_path = expand_tilde(key_path);

        let eff_mask = {
            let lab_ref = self.lab.borrow(py);
            lab_ref.resolve_mask_any(py, &mask)?
        };
        let (resolved_factors, feature_names) =
            resolve_bundle_factors(py, &self.lab, factors, eff_mask.as_ref())?;
        let owned_records = extract_strat_factor_records(&resolved_factors, "ml.export_bundle")?;
        let factor_refs: Vec<&alfars_lab::FactorValueRecord> = owned_records.iter().collect();
        let (mask_expr, mask_factor) = extract_mask_arg(eff_mask.as_ref().map(|m| m.bind(py)))?;

        let first = factor_refs.first().ok_or_else(|| {
            PyValueError::new_err("ml.export_bundle requires at least one factor")
        })?;
        let dates = first.dates();
        let instruments = first.instruments();
        let n_dates = dates.len();
        let n_assets = instruments.len();
        let n_features = factor_refs.len();
        if n_dates == 0 || n_assets == 0 {
            return Err(PyValueError::new_err(
                "ml.export_bundle requires non-empty factor axes",
            ));
        }
        for (idx, rec) in factor_refs.iter().enumerate().skip(1) {
            if rec.dates() != dates || rec.instruments() != instruments {
                let fname = feature_names.get(idx).map(String::as_str).unwrap_or("");
                return Err(PyValueError::new_err(format!(
                    "ml.export_bundle: factor[{idx}] ({fname:?}) dates/instruments axis does not match factor[0]"
                )));
            }
        }

        let lab_ref = self.lab.borrow(py);
        let mut lab = checked_lab(&lab_ref.inner)?;
        let cutoff_as_of = lab.research_as_of().map_err(lab_err)?.ok_or_else(|| {
            PyValueError::new_err(
                "ml.export_bundle requires a research cutoff (call lab.set_cutoff(...) first)",
            )
        })?;
        let cutoff_date = cutoff_as_of
            .date_in(MarketTz::Utc)
            .map_err(|e| PyValueError::new_err(format!("research cutoff out of range: {e}")))?;
        let cutoff_td = TradingDate::from(cutoff_date);
        if let Some(last_date) = dates.last()
            && *last_date > cutoff_td
        {
            return Err(lab_err(LabError::Lookahead {
                detail: format!(
                    "ml.export_bundle: factor max date {} exceeds Lab research cutoff {}",
                    crate::conversions::fmt_trading_day(last_date),
                    alfars_lab::execution::t2_weights::format_ymd(cutoff_date),
                ),
            }));
        }
        let cutoff_str = alfars_lab::execution::t2_weights::format_ymd(cutoff_date);

        let cap = lab.budget_max_bytes().unwrap_or(4 << 30);
        let eff_threads = lab.budget_max_threads();
        let resolved_mask = if mask_expr.is_some() || mask_factor.is_some() {
            alfars_lab::factors::postprocess::resolve_strat_mask(
                &mut lab,
                first,
                mask_expr.as_deref(),
                mask_factor.as_ref(),
                cap,
                eff_threads,
            )
            .map_err(lab_err)?
        } else {
            None
        };

        let tn = n_dates
            .checked_mul(n_assets)
            .ok_or_else(|| PyMemoryError::new_err("ml.export_bundle: shape overflow"))?;
        let mut active_raw = vec![true; tn];
        for (cell, active_slot) in active_raw.iter_mut().enumerate() {
            if let Some(ref m) = resolved_mask
                && !m.get(cell).copied().unwrap_or(false)
            {
                *active_slot = false;
                continue;
            }
            if factor_refs.iter().any(|f| {
                matches!(
                    f.panel().missing.get(cell).and_then(Option::as_ref),
                    Some(MissingReason::NotInUniverse | MissingReason::NotTradable)
                )
            }) {
                *active_slot = false;
            }
        }

        let (labels_raw, effective_purge_gap): (Option<Vec<f64>>, usize) = match label {
            Some(ref label_expr) => {
                let evaluated: alfars_lab::modeling::label::EvaluatedResearchLabel =
                    alfars_lab::modeling::label::evaluate_research_label(
                        &mut lab,
                        &factor_refs,
                        Some(label_expr.as_str()),
                        Some(&active_raw),
                        None,
                        cap,
                    )
                    .map_err(lab_err)?;
                let min_purge = evaluated.required_purge_sessions.saturating_add(1).max(1);
                let eff_purge = match purge_gap {
                    Some(0) => {
                        return Err(PyValueError::new_err(
                            "ml.export_bundle: purge_gap must be >= 1",
                        ));
                    }
                    Some(user_p) if user_p < min_purge => {
                        return Err(lab_err(LabError::Lookahead {
                            detail: format!(
                                "ml.export_bundle: explicit purge_gap={user_p} is smaller than required purge_gap={min_purge} (label_horizon={} + 1) for label {:?}",
                                evaluated.required_purge_sessions, evaluated.label_expr
                            ),
                        }));
                    }
                    Some(user_p) => user_p,
                    None => min_purge,
                };
                let plane: Vec<f64> = evaluated
                    .evidence
                    .panel
                    .values
                    .iter()
                    .map(|v| v.filter(|x| x.is_finite()).unwrap_or(f64::NAN))
                    .collect();
                (Some(plane), eff_purge)
            }
            None => {
                let eff_purge = match purge_gap {
                    Some(0) => {
                        return Err(PyValueError::new_err(
                            "ml.export_bundle: purge_gap must be >= 1",
                        ));
                    }
                    Some(user_p) => user_p,
                    None => 1,
                };
                (None, eff_purge)
            }
        };

        let raw_codes = alfars_lab::execution::t2_weights::resolve_symbols(&lab, instruments)
            .unwrap_or_else(|_| {
                instruments
                    .iter()
                    .map(|id| id.as_u64().to_string())
                    .collect()
            });
        let mut col_order: Vec<usize> = (0..n_assets).collect();
        col_order.sort_by(|&a, &b| raw_codes.get(a).cmp(&raw_codes.get(b)));
        let sorted_codes: Vec<String> = col_order
            .iter()
            .filter_map(|&c| raw_codes.get(c).cloned())
            .collect();
        let date_strs: Vec<String> = dates
            .iter()
            .map(crate::conversions::fmt_trading_day)
            .collect();

        let tnf = tn
            .checked_mul(n_features)
            .ok_or_else(|| PyMemoryError::new_err("ml.export_bundle: tensor shape overflow"))?;
        let mut features_tensor = vec![f64::NAN; tnf];
        let mut mask_sorted = vec![false; tn];
        let mut labels_sorted = labels_raw.as_ref().map(|_| vec![f64::NAN; tn]);

        for t in 0..n_dates {
            let row_off = t * n_assets;
            for (new_a, &orig_a) in col_order.iter().enumerate() {
                let src_cell = row_off + orig_a;
                let dst_cell = row_off + new_a;
                let active = active_raw.get(src_cell).copied().unwrap_or(false);
                if let Some(m_slot) = mask_sorted.get_mut(dst_cell) {
                    *m_slot = active;
                }
                if let (Some(src_l), Some(dst_l)) = (&labels_raw, &mut labels_sorted)
                    && let Some(l_slot) = dst_l.get_mut(dst_cell)
                {
                    *l_slot = if active {
                        src_l.get(src_cell).copied().unwrap_or(f64::NAN)
                    } else {
                        f64::NAN
                    };
                }
                let feat_dst = dst_cell * n_features;
                for (f_idx, rec) in factor_refs.iter().enumerate() {
                    let v = if active
                        && rec
                            .panel()
                            .missing
                            .get(src_cell)
                            .and_then(Option::as_ref)
                            .is_none()
                    {
                        rec.values()
                            .get(src_cell)
                            .copied()
                            .flatten()
                            .filter(|x| x.is_finite())
                            .unwrap_or(f64::NAN)
                    } else {
                        f64::NAN
                    };
                    if let Some(f_slot) = features_tensor.get_mut(feat_dst + f_idx) {
                        *f_slot = v;
                    }
                }
            }
        }

        let req = DesensitizedExportRequest {
            features: &features_tensor,
            labels: labels_sorted.as_deref(),
            mask: Some(&mask_sorted),
            dates: &date_strs,
            codes: &sorted_codes,
            feature_names: &feature_names,
            cutoff: &cutoff_str,
            purge_gap: effective_purge_gap,
            transform: parsed_transform,
            seed,
            bundle_dir: &bundle_dir,
            key_path: &key_path,
        };
        let res = export_desensitized_bundle(&req).map_err(map_ml_bundle_err)?;

        let out = PyDict::new(py);
        out.set_item("bundle_id", res.bundle_id)?;
        out.set_item("bundle_dir", res.bundle_dir.to_string_lossy().as_ref())?;
        out.set_item("key_path", res.key_path.to_string_lossy().as_ref())?;
        out.set_item("shape", vec![res.n_dates, res.n_assets, res.n_features])?;
        out.set_item("transform", res.transform)?;
        out.set_item("purge_gap", res.purge_gap)?;
        out.set_item("manifest_sha256", res.manifest_sha256)?;
        Ok(out.unbind())
    }

    /// Import off-machine model predictions (`.npy` path or 2D NumPy array `(T, N)`),
    /// verify `bundle_id` & shape against `key_path`, invert the private asset permutation,
    /// and wrap into a `lag_sessions == 1` `Factor`.
    #[pyo3(signature = (
        predictions,
        *,
        bundle_id,
        key_path,
        name="external_ml_pred",
        already_lagged=true,
    ))]
    fn import_predictions(
        &self,
        py: Python<'_>,
        predictions: &Bound<'_, PyAny>,
        bundle_id: &str,
        key_path: PathBuf,
        name: &str,
        already_lagged: bool,
    ) -> PyResult<PyFactor> {
        let key_path = expand_tilde(key_path);
        let imported = if is_pathlike(py, predictions) {
            let pred_path = expand_tilde(predictions.extract::<PathBuf>()?);
            import_desensitized_predictions_npy(&pred_path, bundle_id, &key_path)
                .map_err(map_ml_bundle_err)?
        } else {
            let (n_rows, n_cols, flat_vals) = if let Ok(arr) =
                predictions.extract::<PyReadonlyArray2<f64>>()
            {
                let view = arr.as_array();
                let (nr, nc) = view.dim();
                let vals = if let Some(s) = view.as_slice() {
                    s.to_vec()
                } else {
                    view.iter().copied().collect()
                };
                (nr, nc, vals)
            } else if let Ok(arr) = predictions.extract::<PyReadonlyArray2<f32>>() {
                let view = arr.as_array();
                let (nr, nc) = view.dim();
                let vals: Vec<f64> = view.iter().map(|&v| f64::from(v)).collect();
                (nr, nc, vals)
            } else {
                let np = PyModule::import(py, "numpy")?;
                let kwargs = PyDict::new(py);
                kwargs.set_item("dtype", np.getattr("float64")?)?;
                let arr_any = np.call_method("ascontiguousarray", (predictions,), Some(&kwargs))?;
                let ndim: usize = arr_any.getattr("ndim")?.extract()?;
                if ndim != 2 {
                    let shape = arr_any.getattr("shape")?.str()?;
                    return Err(PyValueError::new_err(format!(
                        "ml.import_predictions expects a 2D array or .npy path (got shape {shape})"
                    )));
                }
                let arr = arr_any.extract::<PyReadonlyArray2<f64>>()?;
                let view = arr.as_array();
                let (nr, nc) = view.dim();
                (nr, nc, view.iter().copied().collect())
            };
            import_desensitized_predictions(&flat_vals, n_rows, n_cols, bundle_id, &key_path)
                .map_err(map_ml_bundle_err)?
        };

        let n_dates = imported.dates.len();
        let n_codes = imported.codes.len();
        let lab_ref = self.lab.borrow(py);
        factor_from_matrix_raw(
            &lab_ref,
            imported.dates,
            imported.codes,
            imported.values,
            n_dates,
            n_codes,
            name,
            "long",
            already_lagged,
            "CN",
        )
    }

    /// Verify a desensitized bundle directory, package ONLY the verified zero-PII files into an
    /// in-memory ZIP archive, POST to `backend`, verify the echoed `X-Alfars-Bundle-Id` header
    /// and returned `.npy` predictions against `key_path`, and restore a `lag_sessions == 1`
    /// `Factor` (`AF-148`).
    #[pyo3(signature = (
        bundle_dir,
        *,
        backend,
        key_path,
        bundle_id=None,
        name="external_ml_pred",
        already_lagged=true,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn submit_bundle(
        &self,
        py: Python<'_>,
        bundle_dir: PathBuf,
        backend: PyRef<'_, PyRemoteHttpBackend>,
        key_path: PathBuf,
        bundle_id: Option<&str>,
        name: &str,
        already_lagged: bool,
    ) -> PyResult<PyFactor> {
        let bundle_dir = expand_tilde(bundle_dir);
        let key_path = expand_tilde(key_path);

        let (actual_bundle_id, verified_files) =
            verify_desensitized_bundle_dir(&bundle_dir, bundle_id).map_err(map_ml_bundle_err)?;

        let io_mod = PyModule::import(py, "io")?;
        let zipfile_mod = PyModule::import(py, "zipfile")?;
        let zip_buf = io_mod.call_method0("BytesIO")?;
        let zip_stored = zipfile_mod.getattr("ZIP_STORED")?;
        let zf_kwargs = PyDict::new(py);
        zf_kwargs.set_item("compression", zip_stored)?;
        let zf = zipfile_mod.call_method("ZipFile", (&zip_buf, "w"), Some(&zf_kwargs))?;
        let write_res: PyResult<()> = (|| {
            for (fname, fbytes) in &verified_files {
                let py_bytes = PyBytes::new(py, fbytes);
                zf.call_method1("writestr", (fname.as_str(), py_bytes))?;
            }
            Ok(())
        })();
        let close_res = zf.call_method0("close");
        write_res?;
        close_res?;
        let zip_bytes = zip_buf.call_method0("getvalue")?;

        let resolved_url = match &backend.url {
            Some(u) => u.clone(),
            None => {
                let raw = std::env::var(&backend.url_env).map_err(|_| {
                    PyValueError::new_err(format!(
                        "ml.submit_bundle: remote endpoint URL env var {:?} is not set",
                        backend.url_env
                    ))
                })?;
                if raw.contains('\r') || raw.contains('\n') {
                    return Err(PyValueError::new_err(
                        "ml.submit_bundle: resolved remote URL must not contain CR/LF",
                    ));
                }
                let trimmed = raw.trim().to_string();
                if trimmed.is_empty() {
                    return Err(PyValueError::new_err(format!(
                        "ml.submit_bundle: remote endpoint URL env var {:?} is empty",
                        backend.url_env
                    )));
                }
                trimmed
            }
        };
        if !(resolved_url.starts_with("http://") || resolved_url.starts_with("https://"))
            || resolved_url.contains('\r')
            || resolved_url.contains('\n')
        {
            return Err(PyValueError::new_err(
                "ml.submit_bundle: resolved remote URL must start with 'http://' or 'https://' and contain no CR/LF",
            ));
        }

        let mut token_secret: Option<String> = None;
        let mut auth_header_val: Option<String> = None;
        if let Some(ref env_name) = backend.token_env
            && !env_name.is_empty()
            && let Ok(raw_tok) = std::env::var(env_name)
        {
            if raw_tok.contains('\r') || raw_tok.contains('\n') {
                return Err(PyValueError::new_err(
                    "ml.submit_bundle: resolved auth token must not contain CR/LF",
                ));
            }
            let trimmed = raw_tok.trim();
            if !trimmed.is_empty() {
                let val = if backend.auth_scheme.is_empty() {
                    trimmed.to_string()
                } else {
                    format!("{} {trimmed}", backend.auth_scheme)
                };
                token_secret = Some(trimmed.to_string());
                auth_header_val = Some(val);
            }
        }

        let mut secrets: Vec<String> = vec![resolved_url.clone()];
        if let Some(host) = extract_host_secret(&resolved_url) {
            secrets.push(host);
        }
        if let Some(ref tok) = token_secret {
            secrets.push(tok.clone());
        }
        if let Some(ref auth_val) = auth_header_val {
            secrets.push(auth_val.clone());
        }
        for (_, hv) in &backend.headers {
            if !hv.trim().is_empty() {
                secrets.push(hv.clone());
            }
        }
        let secret_refs: Vec<&str> = secrets.iter().map(String::as_str).collect();

        let py_headers = PyDict::new(py);
        for (hk, hv) in &backend.headers {
            py_headers.set_item(hk.as_str(), hv.as_str())?;
        }
        if let Some(ref auth_val) = auth_header_val {
            py_headers.set_item(backend.auth_header.as_str(), auth_val.as_str())?;
        }
        py_headers.set_item("Content-Type", "application/zip")?;
        py_headers.set_item("Accept", "application/octet-stream")?;
        py_headers.set_item("X-Alfars-Bundle-Id", actual_bundle_id.as_str())?;

        let builtins = PyModule::import(py, "builtins")?;
        let helper_ns = PyDict::new(py);
        builtins.call_method1("exec", (REMOTE_HTTP_POST_HELPER_PY, &helper_ns, &helper_ns))?;
        let post_fn = helper_ns.get_item("_post_bundle")?.ok_or_else(|| {
            PyRuntimeError::new_err("ml.submit_bundle: missing internal _post_bundle helper")
        })?;

        let res_obj = post_fn
            .call1((
                resolved_url.as_str(),
                &zip_bytes,
                &py_headers,
                backend.timeout_secs,
                backend.verify_tls,
                backend.allow_redirects,
            ))
            .map_err(|e| {
                let redacted = redact_sensitive(&e.to_string(), &secret_refs);
                PyRuntimeError::new_err(format!(
                    "ml.submit_bundle: remote HTTP request failed: {redacted}"
                ))
            })?;
        let (status_opt, resp_bundle_id_opt, body_opt, err_detail_opt): (
            Option<i64>,
            Option<String>,
            Option<Bound<'_, PyAny>>,
            Option<String>,
        ) = res_obj.extract().map_err(|e: PyErr| {
            let redacted = redact_sensitive(&e.to_string(), &secret_refs);
            PyRuntimeError::new_err(format!(
                "ml.submit_bundle: invalid remote HTTP response tuple: {redacted}"
            ))
        })?;

        if let Some(err_detail) = err_detail_opt {
            let redacted = redact_sensitive(&err_detail, &secret_refs);
            return Err(PyRuntimeError::new_err(format!(
                "ml.submit_bundle: remote HTTP request failed: {redacted}"
            )));
        }
        let status = status_opt.ok_or_else(|| {
            PyRuntimeError::new_err("ml.submit_bundle: remote HTTP response missing status code")
        })?;
        if !(200..300).contains(&status) {
            return Err(PyRuntimeError::new_err(format!(
                "ml.submit_bundle: remote HTTP endpoint returned status {status}"
            )));
        }

        let got_bundle_id = resp_bundle_id_opt
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        if got_bundle_id != Some(actual_bundle_id.as_str()) {
            let redacted_got = got_bundle_id.map(|s| redact_sensitive(s, &secret_refs));
            return Err(PyValueError::new_err(format!(
                "ml.submit_bundle: remote response bundle_id mismatch (expected {actual_bundle_id:?}, got {redacted_got:?})"
            )));
        }

        let body_obj = body_opt.ok_or_else(|| {
            PyRuntimeError::new_err("ml.submit_bundle: remote HTTP response missing body")
        })?;
        let body_py_bytes = body_obj.cast::<PyBytes>().map_err(|_| {
            PyRuntimeError::new_err("ml.submit_bundle: remote HTTP response body is not bytes")
        })?;

        let imported = import_desensitized_predictions_npy_bytes(
            body_py_bytes.as_bytes(),
            &actual_bundle_id,
            &key_path,
        )
        .map_err(map_ml_bundle_err)?;

        let n_dates = imported.dates.len();
        let n_codes = imported.codes.len();
        let lab_ref = self.lab.borrow(py);
        factor_from_matrix_raw(
            &lab_ref,
            imported.dates,
            imported.codes,
            imported.values,
            n_dates,
            n_codes,
            name,
            "long",
            already_lagged,
            "CN",
        )
    }

    /// One-shot convenience wrapper: export a zero-PII desensitized bundle (into isolated
    /// temporary directories when `bundle_dir` / `key_path` are omitted), submit it to
    /// `backend`, and return the verified restored `Factor` (`AF-148`).
    #[pyo3(signature = (
        factors,
        *,
        backend,
        label=None,
        mask=OptArg::Unset,
        purge_gap=None,
        transform="cs_rank_gauss",
        seed=42,
        name="external_ml_pred",
        already_lagged=true,
        bundle_dir=None,
        key_path=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn run_remote(
        &self,
        py: Python<'_>,
        factors: &Bound<'_, PyAny>,
        backend: PyRef<'_, PyRemoteHttpBackend>,
        label: Option<String>,
        mask: OptArg<Option<Py<PyAny>>>,
        purge_gap: Option<usize>,
        transform: &str,
        seed: u64,
        name: &str,
        already_lagged: bool,
        bundle_dir: Option<PathBuf>,
        key_path: Option<PathBuf>,
    ) -> PyResult<PyFactor> {
        let _bundle_guard = if bundle_dir.is_none() {
            Some(tempfile::tempdir().map_err(|e| {
                PyRuntimeError::new_err(format!(
                    "ml.run_remote: failed to create temporary bundle_dir: {e}"
                ))
            })?)
        } else {
            None
        };
        let eff_bundle_dir = match bundle_dir {
            Some(p) => p,
            None => _bundle_guard
                .as_ref()
                .ok_or_else(|| {
                    PyRuntimeError::new_err("ml.run_remote: missing temporary bundle_dir guard")
                })?
                .path()
                .join("bundle"),
        };

        let _key_guard = if key_path.is_none() {
            Some(tempfile::tempdir().map_err(|e| {
                PyRuntimeError::new_err(format!(
                    "ml.run_remote: failed to create temporary key_path dir: {e}"
                ))
            })?)
        } else {
            None
        };
        let eff_key_path = match key_path {
            Some(p) => p,
            None => _key_guard
                .as_ref()
                .ok_or_else(|| {
                    PyRuntimeError::new_err("ml.run_remote: missing temporary key_path guard")
                })?
                .path()
                .join("private_key.json"),
        };

        let meta_py = self.export_bundle(
            py,
            factors,
            eff_bundle_dir.clone(),
            eff_key_path.clone(),
            label,
            mask,
            purge_gap,
            transform,
            seed,
        )?;
        let bundle_id: String = meta_py
            .bind(py)
            .get_item("bundle_id")?
            .ok_or_else(|| {
                PyRuntimeError::new_err("ml.run_remote: export_bundle missing 'bundle_id'")
            })?
            .extract()?;

        self.submit_bundle(
            py,
            eff_bundle_dir,
            backend,
            eff_key_path,
            Some(&bundle_id),
            name,
            already_lagged,
        )
    }
}
