//! Stateless Python bindings for PCA, rolling PCA residuals, structural factor risk,
//! and Over-Relaxed Woodbury-ADMM portfolio QP (`opt_ext`, split from `opt.rs`).

use numpy::IntoPyArray;
use numpy::ndarray::Array2;
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use alfars_book::admm::{AdmmConfig, AdmmSolution, solve_admm_qp as book_solve_admm_qp};
use alfars_book::qp::{ResearchQpCovariance, ResearchQpMode, ResearchQpProblem};
use alfars_risk::factor_model::{
    StructuralFactorRiskConfig, StructuralFactorRiskEstimate,
    estimate_structural_factor_risk as risk_estimate_structural_factor_risk,
};
use alfars_risk::pca::{
    PcaConfig, PcaFit, RollingPcaResiduals, fit_pca_top_k as risk_fit_pca_top_k,
    rolling_pca_residuals as risk_rolling_pca_residuals,
};

use super::conversions::{extract_1d_f64, extract_1d_i64, extract_2d_bool, extract_2d_f64};

fn to_py_arr2<'py>(
    py: Python<'py>,
    rows: usize,
    cols: usize,
    data: Vec<f64>,
    label: &str,
) -> PyResult<Bound<'py, numpy::PyArray2<f64>>> {
    Array2::from_shape_vec((rows, cols), data)
        .map_err(|e| PyRuntimeError::new_err(format!("{label} shape ({rows}, {cols}) error: {e}")))
        .map(|a| a.into_pyarray(py))
}

/// Fit top-k Principal Component Analysis (`fit_pca_top_k`) on a 2D `(T, P)` matrix.
///
/// Supports optional column centering (`center=True`), unit-L1 loading normalization
/// (`l1_normalize=False`), deterministic sign anchoring (`anchor_col0_positive=False`),
/// and optional out-of-sample projection via `x_new`.
#[pyfunction]
#[pyo3(signature = (
    x,
    *,
    n_components = 1,
    center = true,
    l1_normalize = false,
    anchor_col0_positive = false,
    x_new = None,
))]
pub(crate) fn fit_pca_top_k<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    n_components: usize,
    center: bool,
    l1_normalize: bool,
    anchor_col0_positive: bool,
    x_new: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let (n_obs, n_features, x_flat) = extract_2d_f64(x, "x")?;
    let cfg = PcaConfig {
        n_components,
        center,
        l1_normalize,
        anchor_col0_positive,
    };
    let fit: PcaFit = risk_fit_pca_top_k(&x_flat, n_obs, n_features, &cfg)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;

    let scores_flat = fit
        .transform(&x_flat, n_obs)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let transformed_opt = match x_new {
        None => None,
        Some(obj) if obj.is_none() => None,
        Some(obj) => {
            let (new_rows, new_cols, new_flat) = extract_2d_f64(obj, "x_new")?;
            if new_cols != n_features {
                return Err(PyValueError::new_err(format!(
                    "x_new has {new_cols} features, expected {n_features}"
                )));
            }
            let proj = fit
                .transform(&new_flat, new_rows)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            Some((new_rows, proj))
        }
    };

    let out = PyDict::new(py);
    out.set_item("n_features", fit.n_features)?;
    out.set_item("n_components", fit.n_components)?;
    out.set_item("mean", fit.mean.into_pyarray(py))?;
    out.set_item(
        "components",
        to_py_arr2(
            py,
            fit.n_components,
            fit.n_features,
            fit.components,
            "components",
        )?,
    )?;
    out.set_item("singular_values", fit.singular_values.into_pyarray(py))?;
    out.set_item(
        "explained_variance_ratio",
        fit.explained_variance_ratio.into_pyarray(py),
    )?;
    out.set_item(
        "scores",
        to_py_arr2(py, n_obs, fit.n_components, scores_flat, "scores")?,
    )?;
    if let Some((new_rows, proj)) = transformed_opt {
        out.set_item(
            "transformed",
            to_py_arr2(py, new_rows, fit.n_components, proj, "transformed")?,
        )?;
    }
    Ok(out)
}

/// Compute strictly causal rolling PCA factor-neutralized residuals over `(T, N)` returns.
///
/// For each date `t >= window`, fits thin SVD strictly on `[t - window .. t)` (zero lookahead)
/// and projects date-`t` returns onto the orthogonal complement `I - Q_t Q_t^T`.
#[pyfunction]
#[pyo3(signature = (
    returns,
    *,
    window = 20,
    k = 3,
    min_obs = 10,
    active_mask = None,
))]
pub(crate) fn rolling_pca_residuals<'py>(
    py: Python<'py>,
    returns: &Bound<'py, PyAny>,
    window: usize,
    k: usize,
    min_obs: usize,
    active_mask: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let (n_dates, n_assets, ret_flat) = extract_2d_f64(returns, "returns")?;
    let mask_flat = match active_mask {
        None => None,
        Some(obj) if obj.is_none() => None,
        Some(obj) => {
            let (m_rows, m_cols, flat) = extract_2d_bool(obj, "active_mask")?;
            if (m_rows, m_cols) != (n_dates, n_assets) {
                return Err(PyValueError::new_err(format!(
                    "active_mask shape ({m_rows}, {m_cols}) does not match returns shape ({n_dates}, {n_assets})"
                )));
            }
            Some(flat)
        }
    };

    let res: RollingPcaResiduals = risk_rolling_pca_residuals(
        &ret_flat,
        mask_flat.as_deref(),
        n_dates,
        n_assets,
        window,
        k,
        min_obs,
    )
    .map_err(|e| PyValueError::new_err(e.to_string()))?;

    let offsets_i64: Vec<i64> = res
        .basis_offsets
        .into_iter()
        .map(|v| i64::try_from(v).unwrap_or(i64::MAX))
        .collect();
    let active_i64: Vec<i64> = res
        .basis_active_assets
        .into_iter()
        .map(|v| i64::try_from(v).unwrap_or(i64::MAX))
        .collect();
    let ranks_i64: Vec<i64> = res
        .basis_ranks
        .into_iter()
        .map(|v| i64::try_from(v).unwrap_or(i64::MAX))
        .collect();

    let out = PyDict::new(py);
    out.set_item("n_dates", res.n_dates)?;
    out.set_item("n_assets", res.n_assets)?;
    out.set_item("n_components", res.n_components)?;
    out.set_item(
        "residuals",
        to_py_arr2(py, res.n_dates, res.n_assets, res.residuals, "residuals")?,
    )?;
    out.set_item("basis_offsets", offsets_i64.into_pyarray(py))?;
    out.set_item("basis_active_assets", active_i64.into_pyarray(py))?;
    out.set_item("basis_ranks", ranks_i64.into_pyarray(py))?;
    out.set_item("basis_q", res.basis_q.into_pyarray(py))?;
    Ok(out)
}

/// Estimate an ex-ante structural factor covariance model `Sigma = B F B^T + diag(D)`
/// from a trailing `(T, N)` return matrix, optional continuous styles `(N, K_s)`,
/// categorical `group_ids` `(N,)`, and positive cross-sectional `regression_weights` `(N,)`.
#[pyfunction]
#[pyo3(signature = (
    returns,
    *,
    styles = None,
    group_ids = None,
    regression_weights = None,
    min_obs = 20,
    min_cs_obs = 5,
    min_group_members = 3,
    include_intercept = true,
    ridge_lambda = 1e-2,
    annualization = 252.0,
    factor_cov_shrinkage = 0.15,
    factor_cov_ridge = 1e-5,
    idio_winsor_quantiles = None,
    idio_var_floor = 0.01,
    idio_var_ceil = 0.81,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "Top-level PyO3 structural factor risk entrypoint mirrors StructuralFactorRiskConfig fields"
)]
pub(crate) fn estimate_structural_factor_risk<'py>(
    py: Python<'py>,
    returns: &Bound<'py, PyAny>,
    styles: Option<&Bound<'py, PyAny>>,
    group_ids: Option<&Bound<'py, PyAny>>,
    regression_weights: Option<&Bound<'py, PyAny>>,
    min_obs: usize,
    min_cs_obs: usize,
    min_group_members: usize,
    include_intercept: bool,
    ridge_lambda: f64,
    annualization: f64,
    factor_cov_shrinkage: f64,
    factor_cov_ridge: f64,
    idio_winsor_quantiles: Option<(f64, f64)>,
    idio_var_floor: f64,
    idio_var_ceil: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let (t_rows, n_assets, ret_flat) = extract_2d_f64(returns, "returns")?;
    let (styles_flat, n_styles) = match styles {
        None => (None, 0usize),
        Some(obj) if obj.is_none() => (None, 0usize),
        Some(obj) => {
            let (s_rows, s_cols, flat) = extract_2d_f64(obj, "styles")?;
            if s_rows != n_assets {
                return Err(PyValueError::new_err(format!(
                    "styles row count {s_rows} != n_assets ({n_assets})"
                )));
            }
            (Some(flat), s_cols)
        }
    };
    let groups_vec = match group_ids {
        None => None,
        Some(obj) if obj.is_none() => None,
        Some(obj) => Some(extract_1d_i64(obj, "group_ids")?),
    };
    let reg_w_vec = match regression_weights {
        None => None,
        Some(obj) if obj.is_none() => None,
        Some(obj) => Some(extract_1d_f64(obj, "regression_weights")?),
    };

    let cfg = StructuralFactorRiskConfig {
        min_obs,
        min_cs_obs,
        min_group_members,
        include_intercept,
        ridge_lambda,
        annualization,
        factor_cov_shrinkage,
        factor_cov_ridge,
        idio_winsor_quantiles,
        idio_var_floor,
        idio_var_ceil,
    };

    let est: StructuralFactorRiskEstimate = risk_estimate_structural_factor_risk(
        &ret_flat,
        t_rows,
        n_assets,
        styles_flat.as_deref(),
        n_styles,
        groups_vec.as_deref(),
        reg_w_vec.as_deref(),
        &cfg,
    )
    .map_err(|e| PyValueError::new_err(e.to_string()))?;

    let k = est.n_factors;
    let out = PyDict::new(py);
    out.set_item(
        "loadings",
        to_py_arr2(py, n_assets, k, est.loadings, "loadings")?,
    )?;
    out.set_item(
        "factor_cov",
        to_py_arr2(py, k, k, est.factor_cov, "factor_cov")?,
    )?;
    out.set_item("idio_var", est.idio_var.into_pyarray(py))?;
    out.set_item("diag", est.low_rank.diag.into_pyarray(py))?;
    out.set_item(
        "factors_k_by_n",
        to_py_arr2(
            py,
            est.low_rank.n_factors,
            est.low_rank.n_assets,
            est.low_rank.factors_k_by_n,
            "factors_k_by_n",
        )?,
    )?;
    out.set_item(
        "factor_returns",
        to_py_arr2(
            py,
            est.n_valid_dates,
            k,
            est.factor_returns,
            "factor_returns",
        )?,
    )?;
    out.set_item("active_group_ids", est.active_group_ids.into_pyarray(py))?;
    out.set_item("n_styles", est.n_styles)?;
    out.set_item("n_groups", est.n_groups)?;
    out.set_item("has_intercept", est.has_intercept)?;
    out.set_item("n_factors", est.n_factors)?;
    out.set_item("n_valid_dates", est.n_valid_dates)?;
    Ok(out)
}

/// Solve a single-section constrained convex portfolio QP via Over-Relaxed Woodbury-ADMM
/// (`alfars_book::admm::solve_admm_qp`), with optional causal ex-ante tracking-error
/// bisection (`target_ex_ante_te`) and automatic Clarabel fallback.
#[pyfunction]
#[pyo3(signature = (
    alpha,
    *,
    lb,
    ub,
    h_prev = None,
    mode = "long_only",
    diag = None,
    factors = None,
    cov_dense = None,
    risk_aversion = 1.0,
    regularization_l2 = 1e-4,
    turnover_l1 = 0.0,
    turnover_l2 = 0.0,
    max_turnover_1way = None,
    min_pos_weight = 0.0,
    target_sum = 1.0,
    gross_limit = None,
    group_ids = None,
    group_neutral = false,
    max_group_weight = None,
    group_active_bound = None,
    styles = None,
    style_neutral = false,
    style_bounds = None,
    benchmark_weights = None,
    active_risk = false,
    max_active_weight = None,
    max_off_benchmark_weight = None,
    max_ex_ante_te = None,
    enforce_target_sum = true,
    net_bounds = None,
    max_iter = 1200,
    tol = 1e-7,
    over_relaxation = 1.6,
    adapt_interval = 25,
    target_ex_ante_te = None,
    te_tol = 1e-3,
    max_te_bisection_steps = 10,
    fallback_to_clarabel = true,
    initial_rho = None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "Top-level stateless ADMM QP solver exposes full ResearchQpProblem and AdmmConfig parameters"
)]
pub(crate) fn solve_admm_qp<'py>(
    py: Python<'py>,
    alpha: &Bound<'py, PyAny>,
    lb: &Bound<'py, PyAny>,
    ub: &Bound<'py, PyAny>,
    h_prev: Option<&Bound<'py, PyAny>>,
    mode: &str,
    diag: Option<&Bound<'py, PyAny>>,
    factors: Option<&Bound<'py, PyAny>>,
    cov_dense: Option<&Bound<'py, PyAny>>,
    risk_aversion: f64,
    regularization_l2: f64,
    turnover_l1: f64,
    turnover_l2: f64,
    max_turnover_1way: Option<f64>,
    min_pos_weight: f64,
    target_sum: f64,
    gross_limit: Option<f64>,
    group_ids: Option<&Bound<'py, PyAny>>,
    group_neutral: bool,
    max_group_weight: Option<f64>,
    group_active_bound: Option<f64>,
    styles: Option<&Bound<'py, PyAny>>,
    style_neutral: bool,
    style_bounds: Option<&Bound<'py, PyAny>>,
    benchmark_weights: Option<&Bound<'py, PyAny>>,
    active_risk: bool,
    max_active_weight: Option<f64>,
    max_off_benchmark_weight: Option<f64>,
    max_ex_ante_te: Option<f64>,
    enforce_target_sum: bool,
    net_bounds: Option<(f64, f64)>,
    max_iter: usize,
    tol: f64,
    over_relaxation: f64,
    adapt_interval: usize,
    target_ex_ante_te: Option<f64>,
    te_tol: f64,
    max_te_bisection_steps: usize,
    fallback_to_clarabel: bool,
    initial_rho: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let alpha_vec = extract_1d_f64(alpha, "alpha")?;
    let n = alpha_vec.len();
    if n == 0 {
        return Err(PyValueError::new_err("alpha must be non-empty"));
    }
    let lb_vec = extract_1d_f64(lb, "lb")?;
    let ub_vec = extract_1d_f64(ub, "ub")?;
    let h_prev_vec = match h_prev {
        None => vec![0.0_f64; n],
        Some(obj) if obj.is_none() => vec![0.0_f64; n],
        Some(obj) => extract_1d_f64(obj, "h_prev")?,
    };
    let qp_mode = match mode {
        "long_only" => ResearchQpMode::LongOnly,
        "market_neutral" | "signed" => ResearchQpMode::MarketNeutral,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown mode {other:?} (expected 'long_only', 'market_neutral', or 'signed')"
            )));
        }
    };

    let diag_vec = match diag {
        None => None,
        Some(obj) if obj.is_none() => None,
        Some(obj) => Some(extract_1d_f64(obj, "diag")?),
    };
    let factors_opt = match factors {
        None => None,
        Some(obj) if obj.is_none() => None,
        Some(obj) => {
            let (k_rows, n_cols, flat) = extract_2d_f64(obj, "factors")?;
            if n_cols != n {
                return Err(PyValueError::new_err(format!(
                    "factors shape ({k_rows}, {n_cols}) must have N={n} columns"
                )));
            }
            Some((k_rows, flat))
        }
    };
    let cov_dense_vec = match cov_dense {
        None => None,
        Some(obj) if obj.is_none() => None,
        Some(obj) => {
            let (r, c, flat) = extract_2d_f64(obj, "cov_dense")?;
            if r != n || c != n {
                return Err(PyValueError::new_err(format!(
                    "cov_dense shape ({r}, {c}) must be ({n}, {n})"
                )));
            }
            Some(flat)
        }
    };
    if cov_dense_vec.is_some() && (diag_vec.is_some() || factors_opt.is_some()) {
        return Err(PyValueError::new_err(
            "pass either cov_dense or (diag / factors), not both",
        ));
    }
    if factors_opt.is_some() && diag_vec.is_none() {
        return Err(PyValueError::new_err(
            "factors requires diag to be specified for low-rank-plus-diagonal covariance",
        ));
    }

    let covariance = if let Some(ref dense) = cov_dense_vec {
        ResearchQpCovariance::Dense(dense)
    } else if let (Some(d), Some((k, f))) = (diag_vec.as_deref(), factors_opt.as_ref()) {
        ResearchQpCovariance::LowRank {
            diag: d,
            factors_k_by_n: f,
            k: *k,
        }
    } else if let Some(d) = diag_vec.as_deref() {
        ResearchQpCovariance::Diagonal(d)
    } else {
        ResearchQpCovariance::None
    };

    let group_vec = match group_ids {
        None => None,
        Some(obj) if obj.is_none() => None,
        Some(obj) => Some(extract_1d_i64(obj, "group_ids")?),
    };
    let (styles_flat, n_styles) = match styles {
        None => (None, 0usize),
        Some(obj) if obj.is_none() => (None, 0usize),
        Some(obj) => {
            let (s_rows, s_cols, flat) = extract_2d_f64(obj, "styles")?;
            if s_rows != n {
                return Err(PyValueError::new_err(format!(
                    "styles row count {s_rows} != n_assets ({n})"
                )));
            }
            (Some(flat), s_cols)
        }
    };
    let style_bounds_vec = match style_bounds {
        None => None,
        Some(obj) if obj.is_none() => None,
        Some(obj) => {
            if let Ok(scalar) = obj.extract::<f64>() {
                Some(vec![scalar; n_styles])
            } else {
                Some(extract_1d_f64(obj, "style_bounds").map_err(|_| {
                    PyTypeError::new_err("style_bounds must be a float or 1D float sequence")
                })?)
            }
        }
    };
    let bench_vec = match benchmark_weights {
        None => None,
        Some(obj) if obj.is_none() => None,
        Some(obj) => Some(extract_1d_f64(obj, "benchmark_weights")?),
    };

    let prob = ResearchQpProblem {
        mode: qp_mode,
        alpha: &alpha_vec,
        h_prev: &h_prev_vec,
        lb: &lb_vec,
        ub: &ub_vec,
        covariance,
        risk_aversion,
        regularization_l2,
        turnover_l1,
        turnover_l2,
        max_turnover_1way,
        min_pos_weight,
        target_sum,
        gross_limit,
        group_ids: group_vec.as_deref(),
        group_neutral,
        max_group_weight,
        group_active_bound,
        styles: styles_flat.as_deref(),
        n_styles,
        style_neutral,
        style_bounds: style_bounds_vec.as_deref(),
        benchmark_weights: bench_vec.as_deref(),
        active_risk,
        max_active_weight,
        max_off_benchmark_weight,
        max_ex_ante_te,
        enforce_target_sum,
        net_bounds,
        solver_tol: tol,
        solver_max_iter: max_iter,
    };

    let cfg = AdmmConfig {
        max_iter,
        tol,
        over_relaxation,
        adapt_interval,
        target_ex_ante_te,
        te_tol,
        max_te_bisection_steps,
        fallback_to_clarabel,
        initial_rho,
    };

    let sol: AdmmSolution =
        book_solve_admm_qp(&prob, &cfg, None).map_err(|e| PyValueError::new_err(e.to_string()))?;

    let out = PyDict::new(py);
    out.set_item("weights", sol.weights.into_pyarray(py))?;
    out.set_item("status", sol.status)?;
    out.set_item("iterations", sol.iterations)?;
    out.set_item("primal_residual", sol.primal_residual)?;
    out.set_item("dual_residual", sol.dual_residual)?;
    out.set_item("max_constraint_residual", sol.max_constraint_residual)?;
    out.set_item("objective", sol.objective)?;
    out.set_item("ex_ante_te", sol.ex_ante_te)?;
    out.set_item("effective_risk_aversion", sol.effective_risk_aversion)?;
    out.set_item("used_fallback", sol.used_fallback)?;
    Ok(out)
}
