"""Independent pure-Python + NumPy reference oracle for `alfars-risk` (ADR-012).

Contract:
- Strictly ZERO imports from `alfars` and ZERO optional dependencies (`scipy`, `sklearn`,
  `pandas`, `clarabel`, `lightgbm`, `cvxpy`) — pure Python stdlib + `numpy` ONLY so this
  module executes hermetically inside minimal CI virtual environments.
- Algorithmically independent from Rust internals:
  - Dense Ledoit-Wolf shrinkage evaluates `sum_t ||x_t x_t^T - S||_F^2` via explicit matrix
    outer products rather than reusing `alfars-risk`'s O(T * N) row-norm algebraic identity.
  - Dynamic K-factor pure-style neutralization solves the whitened minimum-norm right-inverse
    problem `min ||W^(-1/2) P||_F^2 s.t. X^T P = [0; I_K]` via thin QR (`np.linalg.qr` +
    triangular solve) rather than `alfars-risk`'s `nalgebra` thin SVD.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

_NON_PSD_NEG_TOL = -1e-12
_ZERO_VAR_GUARD = 1e-300


# ---------------------------------------------------------------------------
# 1. Symmetric Spectral Conditioning & Effective Rank
# ---------------------------------------------------------------------------


def _symmetrize(matrix: np.ndarray) -> np.ndarray:
    a = np.asarray(matrix, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError(f"expected square 2D matrix, got shape {a.shape}")
    if not np.all(np.isfinite(a)):
        raise ValueError("matrix contains non-finite entries")
    return 0.5 * (a + a.T)


def project_psd_oracle(
    matrix: np.ndarray,
    *,
    abs_floor: float = 1e-12,
    rel_floor: float = 0.0,
) -> np.ndarray:
    """Project a square symmetric matrix onto the PSD cone by eigenvalue flooring."""
    if not math.isfinite(abs_floor) or abs_floor < 0.0:
        raise ValueError(f"abs_floor must be finite and >= 0, got {abs_floor}")
    if not math.isfinite(rel_floor) or rel_floor < 0.0:
        raise ValueError(f"rel_floor must be finite and >= 0, got {rel_floor}")

    sym = _symmetrize(matrix)
    n = sym.shape[0]
    if n == 0:
        return sym.copy()
    if n == 1:
        eff_floor = max(float(sym[0, 0]) * rel_floor, abs_floor)
        return np.array([[max(float(sym[0, 0]), eff_floor)]], dtype=np.float64)

    eigvals, eigvecs = np.linalg.eigh(sym)
    eff_floor = max(float(np.max(eigvals)) * rel_floor, abs_floor)
    if float(np.min(eigvals)) >= eff_floor:
        return sym.copy()

    clamped = np.maximum(eigvals, eff_floor)
    reconstructed = (eigvecs * clamped) @ eigvecs.T
    return 0.5 * (reconstructed + reconstructed.T)


def condition_number_oracle(matrix: np.ndarray) -> float | None:
    """Spectral 2-norm condition number `max_i |lam_i| / min_i |lam_i|` (None if singular/empty)."""
    sym = _symmetrize(matrix)
    n = sym.shape[0]
    if n == 0:
        return None
    if n == 1:
        return 1.0 if abs(float(sym[0, 0])) >= 1e-300 else None

    abs_eigs = np.abs(np.linalg.eigvalsh(sym))
    min_abs = float(np.min(abs_eigs))
    max_abs = float(np.max(abs_eigs))
    if min_abs < 1e-300 or max_abs <= 0.0:
        return None
    ratio = max_abs / min_abs
    return ratio if math.isfinite(ratio) else None


def shrink_off_diagonal_oracle(matrix: np.ndarray, intensity: float) -> np.ndarray:
    """Variance-preserving off-diagonal shrinkage: preserves diagonal, scales off-diag by `1 - intensity`."""
    if not math.isfinite(intensity) or not (0.0 <= intensity <= 1.0):
        raise ValueError(f"intensity must be finite and in [0, 1], got {intensity}")
    a = np.asarray(matrix, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError(f"expected square 2D matrix, got shape {a.shape}")
    if not np.all(np.isfinite(a)):
        raise ValueError("matrix contains non-finite entries")

    out = a.copy()
    n = out.shape[0]
    if n <= 1 or intensity == 0.0:
        return out
    mask = ~np.eye(n, dtype=bool)
    if intensity == 1.0:
        out[mask] = 0.0
    else:
        out[mask] *= 1.0 - intensity
    return out


def effective_rank_eigen_oracle(matrix: np.ndarray) -> float:
    """Eigenvalue participation ratio `N_eff = (sum lam_i^+)^2 / sum (lam_i^+)^2`."""
    sym = _symmetrize(matrix)
    n = sym.shape[0]
    if n == 0:
        return 0.0
    if n == 1:
        return 1.0
    eigvals = np.linalg.eigvalsh(sym)
    pos = eigvals[eigvals > 0.0]
    if pos.size == 0:
        return 1.0
    u = pos / float(np.max(pos))
    sum_u = float(np.sum(u))
    sum_u2 = float(np.sum(u * u))
    if sum_u2 <= 0.0 or not (math.isfinite(sum_u) and math.isfinite(sum_u2)):
        return 1.0
    return float(np.clip((sum_u * sum_u) / sum_u2, 1.0, float(n)))


# ---------------------------------------------------------------------------
# 2. Ex-Ante Covariance Estimators (Dense LW, Pairwise LW, EWMA, Sample, Diag)
# ---------------------------------------------------------------------------


def _as_return_matrix(returns: np.ndarray) -> np.ndarray:
    r = np.asarray(returns, dtype=np.float64)
    if r.ndim != 2:
        raise ValueError(f"expected 2D (T, N) return matrix, got shape {r.shape}")
    return r


def ledoit_wolf_dense_oracle(returns: np.ndarray) -> tuple[np.ndarray, float]:
    """Dense Ledoit-Wolf shrinkage toward scaled identity `mu * I` (`ddof=0` MLE).

    Computes `beta_bar = (1 / (N * T^2)) * sum_t ||x_t x_t^T - S||_F^2` via explicit
    outer products (algorithmically independent of `alfars-risk`'s O(T * N) identity).
    """
    r = _as_return_matrix(returns)
    t_rows, n_assets = r.shape
    if n_assets == 0 or t_rows < 2:
        raise ValueError("ledoit_wolf_dense_oracle requires T >= 2 and N >= 1")
    if not np.all(np.isfinite(r)):
        raise ValueError("ledoit_wolf_dense_oracle requires all finite entries")

    x = r - np.mean(r, axis=0, keepdims=True)
    s = (x.T @ x) / float(t_rows)
    mu = float(np.trace(s)) / float(n_assets)
    target = mu * np.eye(n_assets, dtype=np.float64)
    delta = float(np.sum((s - target) ** 2)) / float(n_assets)

    outer_diff_sq = 0.0
    for t in range(t_rows):
        outer_t = np.outer(x[t], x[t])
        diff = outer_t - s
        outer_diff_sq += float(np.sum(diff * diff))
    beta_bar = outer_diff_sq / float(n_assets * t_rows * t_rows)
    beta = min(beta_bar, delta)
    shrinkage = (
        0.0
        if (n_assets == 1 or beta <= 0.0 or delta <= 0.0)
        else float(np.clip(beta / delta, 0.0, 1.0))
    )
    sigma = (1.0 - shrinkage) * s + shrinkage * target
    sigma = 0.5 * (sigma + sigma.T)
    return sigma, shrinkage


def diagonal_variance_masked_oracle(returns: np.ndarray, *, min_obs: int = 2) -> np.ndarray:
    """NaN-safe per-asset unbiased sample variance (`ddof=1`) over finite column entries."""
    r = _as_return_matrix(returns)
    t_rows, n_assets = r.shape
    eff_min = max(min_obs, 2)
    if n_assets == 0 or t_rows < eff_min:
        raise ValueError(f"requires N >= 1 and T >= {eff_min}")

    out = np.empty(n_assets, dtype=np.float64)
    for j in range(n_assets):
        col = r[:, j]
        fin = col[np.isfinite(col)]
        if fin.size < eff_min:
            raise ValueError(f"asset {j} has only {fin.size} finite observations (< {eff_min})")
        out[j] = max(float(np.var(fin, ddof=1)), 0.0)
    return out


def diagonal_covariance_masked_oracle(returns: np.ndarray, *, min_obs: int = 2) -> np.ndarray:
    """Masked per-asset unbiased variance expanded into a dense `(N, N)` diagonal matrix."""
    return np.diag(diagonal_variance_masked_oracle(returns, min_obs=min_obs))


def sample_covariance_complete_case_oracle(returns: np.ndarray, *, min_obs: int = 2) -> np.ndarray:
    """Complete-case unbiased sample covariance (`ddof=1`) over jointly finite rows."""
    r = _as_return_matrix(returns)
    t_rows, n_assets = r.shape
    eff_min = max(min_obs, 2)
    if n_assets == 0 or t_rows < eff_min:
        raise ValueError(f"requires N >= 1 and T >= {eff_min}")

    ok_rows = r[np.all(np.isfinite(r), axis=1)]
    m = ok_rows.shape[0]
    if m < eff_min:
        raise ValueError(f"requires >= {eff_min} complete rows, got {m}")

    centered = ok_rows - np.mean(ok_rows, axis=0, keepdims=True)
    cov = (centered.T @ centered) / float(m - 1)
    cov = 0.5 * (cov + cov.T)
    np.fill_diagonal(cov, np.maximum(np.diag(cov), 0.0))
    return cov


def ledoit_wolf_pairwise_psd_oracle(returns: np.ndarray, *, min_obs: int = 2) -> np.ndarray:
    """Pairwise-complete masked Ledoit-Wolf shrinkage + symmetric PSD eigenvalue floor."""
    r = _as_return_matrix(returns)
    t_rows, n_assets = r.shape
    eff_min = max(min_obs, 2)
    if n_assets == 0 or t_rows < eff_min:
        raise ValueError(f"requires N >= 1 and T >= {eff_min}")

    empirical = np.zeros((n_assets, n_assets), dtype=np.float64)
    beta_sum = 0.0

    for i in range(n_assets):
        col = r[:, i]
        fin = col[np.isfinite(col)]
        m_i = fin.size
        if m_i < eff_min:
            raise ValueError(f"asset {i} has only {m_i} finite observations (< {eff_min})")
        d = fin - float(np.mean(fin))
        z = d * d
        s_mle = float(np.sum(z)) / float(m_i)
        empirical[i, i] = max(float(np.sum(z)) / float(m_i - 1), 0.0)
        beta_sum += float(np.sum((z - s_mle) ** 2)) / float(m_i * m_i)

    for i in range(n_assets):
        ci = r[:, i]
        for j in range(i + 1, n_assets):
            cj = r[:, j]
            ok = np.isfinite(ci) & np.isfinite(cj)
            m_ij = int(np.sum(ok))
            if m_ij < 2:
                continue
            xi = ci[ok]
            xj = cj[ok]
            z = (xi - float(np.mean(xi))) * (xj - float(np.mean(xj)))
            s_mle = float(np.sum(z)) / float(m_ij)
            s_unb = float(np.sum(z)) / float(m_ij - 1)
            empirical[i, j] = s_unb
            empirical[j, i] = s_unb
            beta_sum += 2.0 * float(np.sum((z - s_mle) ** 2)) / float(m_ij * m_ij)

    mu = float(np.trace(empirical)) / float(n_assets)
    target = mu * np.eye(n_assets, dtype=np.float64)
    delta = max(float(np.sum((empirical - target) ** 2)) / float(n_assets), 0.0)
    beta_cand = max(beta_sum / float(n_assets), 0.0)
    beta = min(beta_cand, delta)
    shrinkage = (
        0.0
        if (n_assets == 1 or beta == 0.0 or delta <= 0.0)
        else float(np.clip(beta / delta, 0.0, 1.0))
    )
    shrunk = (1.0 - shrinkage) * empirical + shrinkage * target
    return project_psd_oracle(shrunk, abs_floor=max(1e-10 * mu, 1e-12), rel_floor=0.0)


def ewma_covariance_pairwise_psd_oracle(
    returns: np.ndarray,
    *,
    min_obs: int = 2,
    halflife: float = 20.0,
    diag_shrink: float = 0.0,
) -> np.ndarray:
    """Causal pairwise-complete EWMA covariance + variance-preserving diagonal shrinkage + PSD floor."""
    r = _as_return_matrix(returns)
    t_rows, n_assets = r.shape
    if n_assets == 0 or min_obs < 2 or t_rows < min_obs:
        raise ValueError(f"requires N >= 1, min_obs >= 2, and T >= {min_obs}")
    if not math.isfinite(halflife) or halflife <= 0.0:
        raise ValueError(f"halflife must be finite and > 0, got {halflife}")
    if not math.isfinite(diag_shrink) or not (0.0 <= diag_shrink <= 1.0):
        raise ValueError(f"diag_shrink must be finite and in [0, 1], got {diag_shrink}")

    lam = 2.0 ** (-1.0 / halflife)
    ages = np.arange(t_rows - 1, -1, -1, dtype=np.float64)
    weights = np.power(lam, ages)

    vars_vec = np.empty(n_assets, dtype=np.float64)
    stds_vec = np.empty(n_assets, dtype=np.float64)
    for i in range(n_assets):
        col = r[:, i]
        ok = np.isfinite(col)
        if int(np.sum(ok)) < min_obs:
            raise ValueError(f"asset {i} has fewer than {min_obs} finite observations")
        w_ok = weights[ok]
        r_ok = col[ok]
        w1 = float(np.sum(w_ok))
        w2 = float(np.sum(w_ok * w_ok))
        denom = w1 - w2 / w1
        if not math.isfinite(denom) or denom <= 0.0:
            raise ValueError(f"asset {i} has non-positive EWMA unbiased denominator")
        mean_i = float(np.sum(w_ok * r_ok)) / w1
        ss = float(np.sum(w_ok * (r_ok - mean_i) ** 2))
        var_i = max(ss / denom, 1e-12)
        vars_vec[i] = var_i
        stds_vec[i] = math.sqrt(var_i)

    cov = np.diag(vars_vec)
    off_scale = 1.0 - diag_shrink
    if off_scale > 0.0:
        for i in range(n_assets):
            ci = r[:, i]
            for j in range(i + 1, n_assets):
                cj = r[:, j]
                ok = np.isfinite(ci) & np.isfinite(cj)
                if int(np.sum(ok)) < 2:
                    continue
                w_ok = weights[ok]
                w_sum = float(np.sum(w_ok))
                if not math.isfinite(w_sum) or w_sum <= 0.0:
                    continue
                ri = ci[ok]
                rj = cj[ok]
                mu_i = float(np.sum(w_ok * ri)) / w_sum
                mu_j = float(np.sum(w_ok * rj)) / w_sum
                di = ri - mu_i
                dj = rj - mu_j
                s_ii = float(np.sum(w_ok * di * di))
                s_jj = float(np.sum(w_ok * dj * dj))
                s_ij = float(np.sum(w_ok * di * dj))
                if s_ii > 1e-24 and s_jj > 1e-24:
                    corr_ij = float(np.clip(s_ij / math.sqrt(s_ii * s_jj), -1.0, 1.0))
                else:
                    corr_ij = 0.0
                val = off_scale * corr_ij * stds_vec[i] * stds_vec[j]
                cov[i, j] = val
                cov[j, i] = val

    return project_psd_oracle(cov, abs_floor=1e-12, rel_floor=1e-12)


# ---------------------------------------------------------------------------
# 3. Ex-Ante Portfolio Risk Attribution
# ---------------------------------------------------------------------------


def _validate_cov_weights(cov: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c = np.asarray(cov, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 1:
        raise ValueError(f"weights must be 1D, got shape {w.shape}")
    n = w.size
    if c.shape != (n, n):
        raise ValueError(f"cov shape {c.shape} != ({n}, {n})")
    if not np.all(np.isfinite(c)) or not np.all(np.isfinite(w)):
        raise ValueError("cov and weights must be finite")
    return c, w


def portfolio_variance_oracle(cov: np.ndarray, weights: np.ndarray) -> float:
    """Ex-ante portfolio variance `w^T Sigma w`."""
    c, w = _validate_cov_weights(cov, weights)
    if w.size == 0:
        return 0.0
    return float(w @ (c @ w))


def portfolio_vol_oracle(cov: np.ndarray, weights: np.ndarray) -> float:
    """Ex-ante portfolio volatility `sqrt(w^T Sigma w)` with roundoff guard."""
    var = portfolio_variance_oracle(cov, weights)
    if var < _NON_PSD_NEG_TOL:
        raise ValueError(f"materially negative variance {var} (non-PSD covariance)")
    return 0.0 if var <= 0.0 else math.sqrt(var)


def marginal_risk_contribution_oracle(cov: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Ex-ante marginal risk contribution vector `(Sigma w) / sigma_p`."""
    c, w = _validate_cov_weights(cov, weights)
    if w.size == 0:
        return np.empty(0, dtype=np.float64)
    sw = c @ w
    var = float(w @ sw)
    if var < _NON_PSD_NEG_TOL:
        raise ValueError(f"materially negative variance {var} (non-PSD covariance)")
    if var <= _ZERO_VAR_GUARD:
        return np.zeros(w.size, dtype=np.float64)
    vol = math.sqrt(var)
    if vol < _ZERO_VAR_GUARD:
        return np.zeros(w.size, dtype=np.float64)
    return sw / vol


def risk_contributions_oracle(cov: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Ex-ante fractional risk contribution vector `w_i * (Sigma w)_i / (w^T Sigma w)`."""
    c, w = _validate_cov_weights(cov, weights)
    if w.size == 0:
        return np.empty(0, dtype=np.float64)
    sw = c @ w
    var = float(w @ sw)
    if var < _NON_PSD_NEG_TOL:
        raise ValueError(f"materially negative variance {var} (non-PSD covariance)")
    if var <= _ZERO_VAR_GUARD:
        return np.zeros(w.size, dtype=np.float64)
    return (w * sw) / var


# ---------------------------------------------------------------------------
# 4. Cross-Sectional Order-Statistic Winsorization & Standardization
# ---------------------------------------------------------------------------


def winsorize_bounds_oracle(values: np.ndarray, quantile: float) -> tuple[float, float]:
    """Discrete order-statistic bounds `(ordered[floor(q*(m-1))], ordered[ceil((1-q)*(m-1))])`."""
    x = np.asarray(values, dtype=np.float64)
    fin = x[np.isfinite(x)]
    if fin.size == 0:
        raise ValueError("values must contain at least one finite observation")
    if not math.isfinite(quantile) or not (0.0 <= quantile < 0.5):
        raise ValueError(f"quantile must be finite and in [0, 0.5), got {quantile}")
    ordered = np.sort(fin)
    last = ordered.size - 1
    lo_idx = min(math.floor(quantile * last), last)
    hi_idx = min(math.ceil((1.0 - quantile) * last), last)
    return float(ordered[lo_idx]), float(ordered[hi_idx])


def winsorize_and_standardize_oracle(
    values: np.ndarray,
    *,
    winsorize_quantile: float | None = None,
    standardize: bool = True,
) -> np.ndarray:
    """Apply discrete `lower`/`higher` winsorization and optional `ddof=1` z-score standardization."""
    out = np.asarray(values, dtype=np.float64).copy()
    if out.ndim != 1:
        raise ValueError(f"expected 1D cross-section, got shape {out.shape}")
    fin_mask = np.isfinite(out)
    fin = out[fin_mask]
    if winsorize_quantile is not None and fin.size > 0:
        lo, hi = winsorize_bounds_oracle(fin, winsorize_quantile)
        out[fin_mask] = np.clip(fin, lo, hi)
        fin = out[fin_mask]
    if standardize:
        if fin.size < 2:
            raise ValueError("standardization requires at least 2 finite observations")
        mean = float(np.mean(fin))
        std = float(np.std(fin, ddof=1))
        if not (math.isfinite(mean) and math.isfinite(std)) or std <= 0.0:
            raise ValueError("cross-section has non-positive standard deviation")
        out[fin_mask] = (fin - mean) / std
    return out


# ---------------------------------------------------------------------------
# 5. Dynamic K-Factor WLS / OLS Pure-Style Neutralization (Independent Thin QR)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PureStyleOracleResult:
    weights: np.ndarray
    regression_weights: np.ndarray
    industry_names: list[str]
    style_exposures: np.ndarray
    industry_exposures: np.ndarray
    net_weights: np.ndarray
    gross_weights: np.ndarray


def pure_style_portfolios_oracle(
    styles: np.ndarray,
    industries: Sequence[str],
    *,
    raw_log_cap: np.ndarray | None = None,
) -> PureStyleOracleResult:
    """Independent dynamic K-factor pure-style neutralization solved via thin QR.

    Solves `min tr(P^T W^(-1) P)` subject to `D^T P = 0_{M x K}` and `S^T P = I_K`:
    - When `raw_log_cap` is provided, uses overflow-safe Barra root-cap WLS weights
      `q_r proportional to exp(0.5 * (log_cap_r - max(log_cap)))`.
    - When `raw_log_cap` is `None`, uses uniform OLS weights `q_r = 1 / N`.
    - Solves the whitened system `B^T Y = E_S` (`B = W^(1/2) [D | S]`) via reduced QR
      `B = Q R`, `Y = Q R^(-T) E_S`, `P = W^(1/2) Y` (independent of `nalgebra` thin SVD).
    """
    s_mat = np.asarray(styles, dtype=np.float64)
    if s_mat.ndim != 2:
        raise ValueError(f"styles must be 2D (N, K), got shape {s_mat.shape}")
    n_assets, k_styles = s_mat.shape
    if n_assets == 0 or k_styles == 0:
        raise ValueError("styles must be non-empty")
    if len(industries) != n_assets:
        raise ValueError("industries length must match styles rows")
    if not np.all(np.isfinite(s_mat)):
        raise ValueError("styles must be finite")

    ind_names = sorted(set(industries))
    m_ind = len(ind_names)
    ind_idx = {name: idx for idx, name in enumerate(ind_names)}
    p_cols = m_ind + k_styles
    if n_assets < p_cols:
        raise ValueError(f"underdetermined basis: N={n_assets} < M+K={p_cols}")

    d_mat = np.zeros((n_assets, m_ind), dtype=np.float64)
    for row_i, ind in enumerate(industries):
        d_mat[row_i, ind_idx[ind]] = 1.0
    x_mat = np.hstack([d_mat, s_mat])

    if raw_log_cap is not None:
        log_cap = np.asarray(raw_log_cap, dtype=np.float64)
        if log_cap.shape != (n_assets,) or not np.all(np.isfinite(log_cap)):
            raise ValueError("raw_log_cap must be a finite 1D array of length N")
        shifted = 0.5 * (log_cap - float(np.max(log_cap)))
        q_raw = np.exp(shifted)
        q = q_raw / float(np.sum(q_raw))
    else:
        q = np.full(n_assets, 1.0 / float(n_assets), dtype=np.float64)

    sqrt_q = np.sqrt(q)
    b_mat = x_mat * sqrt_q[:, None]

    # Independent thin QR factorization B = Q R => B^T Y = R^T Q^T Y = E_S
    # Minimum-norm solution: Y = Q @ solve(R^T, E_S), P = diag(sqrt_q) @ Y.
    q_mat, r_mat = np.linalg.qr(b_mat, mode="reduced")
    diag_abs = np.abs(np.diag(r_mat))
    if diag_abs.size == 0 or float(np.min(diag_abs)) <= 1e-12 * float(np.max(diag_abs)):
        raise ValueError("rank-deficient industry/style basis")

    e_s = np.zeros((p_cols, k_styles), dtype=np.float64)
    e_s[m_ind:, :] = np.eye(k_styles, dtype=np.float64)
    z_mat = np.linalg.solve(r_mat.T, e_s)
    y_mat = q_mat @ z_mat
    weights = y_mat * sqrt_q[:, None]

    style_exp = s_mat.T @ weights
    ind_exp = d_mat.T @ weights
    net_w = np.sum(weights, axis=0)
    gross_w = np.sum(np.abs(weights), axis=0)
    return PureStyleOracleResult(
        weights=weights,
        regression_weights=q,
        industry_names=ind_names,
        style_exposures=style_exp,
        industry_exposures=ind_exp,
        net_weights=net_w,
        gross_weights=gross_w,
    )
