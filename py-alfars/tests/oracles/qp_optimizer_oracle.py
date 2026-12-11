"""Independent pure-Python + NumPy reference oracle for `alfars-book` (ADR-013).

Contract:
- Strictly ZERO imports from `alfars` and ZERO optional dependencies (`scipy`, `cvxpy`,
  `clarabel`, `sklearn`, `lightgbm`, `pandas`) — pure Python stdlib + `numpy` ONLY so
  this module executes hermetically inside minimal CI virtual environments.
- Algorithmically independent from Rust internals:
  1. Analytical equality-constrained Markowitz KKT saddle-point solver via `np.linalg.solve`.
  2. Exact sorted-breakpoint / analytical linear-interpolation KKT solver over the <= 6N
     piecewise-linear kink breakpoints (distinct from Rust's safeguarded Newton loop).
  3. Independent pure-NumPy FISTA accelerated proximal gradient and scaled-ADMM linearly
     constrained convex QP solvers (`ZeroConeT` + `NonnegativeConeT`), paired with a
     first-principles KKT optimality certificate (`verify_qp_kkt_certificate`).
  4. Independent pure-NumPy Spinu (2013) log-barrier damped Newton ERC / risk-budgeting
     solver + hierarchical group risk-budget expansion.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

# ---------------------------------------------------------------------------
# 1. Analytical Equality-Constrained Markowitz KKT Saddle-Point Solver
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MarkowitzEqualityKktResult:
    weights: np.ndarray
    eq_duals: np.ndarray
    objective: float
    eq_residual: float


def _build_qp_hessian_and_linear(
    alpha: np.ndarray,
    *,
    covariance: np.ndarray | None = None,
    risk_aversion: float = 1.0,
    regularization_l2: float = 0.0,
    turnover_l2: float = 0.0,
    h_prev: np.ndarray | None = None,
    benchmark_weights: np.ndarray | None = None,
    active_risk: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Assemble exact 1/2-scaled `(Q, q, w_b_eff, h_prev_vec)` matching `ResearchQpProblem`."""
    a = np.asarray(alpha, dtype=np.float64)
    if a.ndim != 1:
        raise ValueError(f"alpha must be 1D, got shape {a.shape}")
    n = a.size
    hp = np.zeros(n, dtype=np.float64) if h_prev is None else np.asarray(h_prev, dtype=np.float64)
    if hp.shape != (n,):
        raise ValueError(f"h_prev shape {hp.shape} != ({n},)")

    if covariance is None:
        sigma = np.zeros((n, n), dtype=np.float64)
    else:
        c = np.asarray(covariance, dtype=np.float64)
        if c.ndim == 1:
            if c.shape != (n,):
                raise ValueError(f"diagonal covariance shape {c.shape} != ({n},)")
            sigma = np.diag(np.maximum(c, 0.0))
        elif c.ndim == 2 and c.shape == (n, n):
            sigma = 0.5 * (c + c.T)
        else:
            raise ValueError(f"covariance must have shape ({n},) or ({n}, {n}), got {c.shape}")

    q_mat = risk_aversion * sigma + (regularization_l2 + turnover_l2) * np.eye(n, dtype=np.float64)
    q_mat = 0.5 * (q_mat + q_mat.T)
    q_vec = -a - turnover_l2 * hp

    if active_risk and benchmark_weights is not None:
        wb = np.asarray(benchmark_weights, dtype=np.float64)
        if wb.shape != (n,):
            raise ValueError(f"benchmark_weights shape {wb.shape} != ({n},)")
        q_vec = q_vec - regularization_l2 * wb - risk_aversion * (sigma @ wb)
    else:
        wb = np.zeros(n, dtype=np.float64)

    return q_mat, q_vec, wb, hp


def solve_markowitz_equality_kkt(
    alpha: np.ndarray,
    *,
    covariance: np.ndarray | None = None,
    risk_aversion: float = 1.0,
    regularization_l2: float = 0.0,
    turnover_l2: float = 0.0,
    h_prev: np.ndarray | None = None,
    benchmark_weights: np.ndarray | None = None,
    active_risk: bool = False,
    eq_matrix: np.ndarray | None = None,
    eq_rhs: np.ndarray | None = None,
    target_sum: float | None = 1.0,
) -> MarkowitzEqualityKktResult:
    """Solve equality-constrained Markowitz QP directly via the KKT saddle-point linear system."""
    q_mat, q_vec, _wb, _hp = _build_qp_hessian_and_linear(
        alpha,
        covariance=covariance,
        risk_aversion=risk_aversion,
        regularization_l2=regularization_l2,
        turnover_l2=turnover_l2,
        h_prev=h_prev,
        benchmark_weights=benchmark_weights,
        active_risk=active_risk,
    )
    n = q_vec.size

    eq_rows: list[np.ndarray] = []
    rhs_vals: list[float] = []
    if target_sum is not None:
        eq_rows.append(np.ones(n, dtype=np.float64))
        rhs_vals.append(float(target_sum))
    if eq_matrix is not None:
        e_in = np.asarray(eq_matrix, dtype=np.float64)
        if e_in.ndim == 1:
            e_in = e_in[None, :]
        if e_in.shape[1] != n:
            raise ValueError(f"eq_matrix columns {e_in.shape[1]} != {n}")
        d_in = (
            np.zeros(e_in.shape[0], dtype=np.float64)
            if eq_rhs is None
            else np.asarray(eq_rhs, dtype=np.float64)
        )
        if d_in.shape != (e_in.shape[0],):
            raise ValueError(f"eq_rhs shape {d_in.shape} != ({e_in.shape[0]},)")
        for r in range(e_in.shape[0]):
            eq_rows.append(e_in[r])
            rhs_vals.append(float(d_in[r]))

    if not eq_rows:
        w = np.linalg.solve(q_mat, -q_vec)
        obj = float(0.5 * (w @ (q_mat @ w)) + q_vec @ w)
        return MarkowitzEqualityKktResult(
            weights=w, eq_duals=np.empty(0, dtype=np.float64), objective=obj, eq_residual=0.0
        )

    e_mat = np.vstack(eq_rows)
    d_vec = np.asarray(rhs_vals, dtype=np.float64)
    p = e_mat.shape[0]
    kkt = np.zeros((n + p, n + p), dtype=np.float64)
    kkt[:n, :n] = q_mat
    kkt[:n, n:] = e_mat.T
    kkt[n:, :n] = e_mat
    rhs = np.concatenate([-q_vec, d_vec])
    sol = np.linalg.solve(kkt, rhs)
    w = sol[:n]
    duals = sol[n:]
    eq_res = float(np.max(np.abs(e_mat @ w - d_vec)))
    obj = float(0.5 * (w @ (q_mat @ w)) + q_vec @ w)
    return MarkowitzEqualityKktResult(weights=w, eq_duals=duals, objective=obj, eq_residual=eq_res)


# ---------------------------------------------------------------------------
# 2. Exact Sorted-Breakpoint / Dual-Bisection KKT Solver
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KktOracleResult:
    weights: np.ndarray
    nu: float
    effective_lam_tc: float


def _eval_prox_weights(
    alpha: np.ndarray,
    h_prev: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    gamma: float,
    lam_tc: float,
    nu: float,
) -> np.ndarray:
    x = (alpha + nu) / gamma
    band = lam_tc / gamma
    diff = x - h_prev
    h_raw = np.where(diff > band, x - band, np.where(diff < -band, x + band, h_prev))
    return np.clip(h_raw, lb, ub)


def solve_kkt_l1_capped_simplex(
    alpha: np.ndarray,
    h_prev: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    *,
    gamma: float = 10.0,
    lam_tc: float = 0.45,
    target_sum: float = 1.0,
) -> KktOracleResult:
    """Exact global optimum via sorted analytical kink breakpoints + 1-step linear interpolation.

    Between any two consecutive sorted breakpoints of
      B_i = {gamma * h_prev_i - alpha_i +/- lam_tc,
             gamma * lb_i - alpha_i +/- lam_tc,
             gamma * ub_i - alpha_i +/- lam_tc},
    S(nu) = sum_i w_i*(nu) is strictly affine in nu, yielding the exact f64 root without
    iterative safeguarded-Newton convergence error.
    """
    a = np.asarray(alpha, dtype=np.float64)
    hp = np.asarray(h_prev, dtype=np.float64)
    lo_b = np.asarray(lb, dtype=np.float64)
    hi_b = np.asarray(ub, dtype=np.float64)
    n = a.size
    if hp.shape != (n,) or lo_b.shape != (n,) or hi_b.shape != (n,):
        raise ValueError("alpha, h_prev, lb, ub must be 1D arrays of identical length")
    if not math.isfinite(gamma) or gamma <= 0.0:
        raise ValueError(f"gamma must be finite > 0, got {gamma}")
    if not math.isfinite(lam_tc) or lam_tc < 0.0:
        raise ValueError(f"lam_tc must be finite >= 0, got {lam_tc}")
    if not math.isfinite(target_sum):
        raise ValueError(f"target_sum must be finite, got {target_sum}")
    if n == 0:
        return KktOracleResult(weights=np.empty(0, dtype=np.float64), nu=0.0, effective_lam_tc=lam_tc)

    hi_safe = np.maximum(hi_b, lo_b)
    if np.any(lo_b > hi_b + 1e-9):
        raise ValueError("infeasible box bounds: lb > ub")

    # AF-042 all-cash short-circuit
    if abs(target_sum) <= 1e-12 and np.all(np.abs(lo_b) <= 1e-12) and np.all(hi_safe >= -1e-12):
        return KktOracleResult(
            weights=np.zeros(n, dtype=np.float64), nu=0.0, effective_lam_tc=lam_tc
        )

    sum_lb = float(np.sum(lo_b))
    sum_ub = float(np.sum(hi_safe))
    if sum_ub <= target_sum + 1e-12:
        return KktOracleResult(weights=hi_safe.copy(), nu=0.0, effective_lam_tc=lam_tc)
    if sum_lb >= target_sum - 1e-12:
        return KktOracleResult(weights=lo_b.copy(), nu=0.0, effective_lam_tc=lam_tc)

    # Enumerate all <= 6N analytical kink breakpoints
    bps = np.concatenate(
        [
            gamma * hp - a - lam_tc,
            gamma * hp - a + lam_tc,
            gamma * lo_b - a - lam_tc,
            gamma * lo_b - a + lam_tc,
            gamma * hi_safe - a - lam_tc,
            gamma * hi_safe - a + lam_tc,
        ]
    )
    tau = np.unique(bps)

    def _s_of(nu_val: float) -> float:
        return float(np.sum(_eval_prox_weights(a, hp, lo_b, hi_safe, gamma, lam_tc, nu_val)))

    # Binary search on sorted breakpoints for S(tau[k]) <= target_sum <= S(tau[k+1])
    left = 0
    right = int(tau.size) - 1
    s_left = _s_of(float(tau[left]))
    s_right = _s_of(float(tau[right]))
    if target_sum <= s_left:
        nu_star = float(tau[left])
    elif target_sum >= s_right:
        nu_star = float(tau[right])
    else:
        while right - left > 1:
            mid = (left + right) // 2
            s_mid = _s_of(float(tau[mid]))
            if s_mid < target_sum:
                left = mid
                s_left = s_mid
            else:
                right = mid
                s_right = s_mid
        t0 = float(tau[left])
        t1 = float(tau[right])
        if abs(s_right - s_left) <= 1e-15:
            nu_star = 0.5 * (t0 + t1)
        else:
            nu_star = t0 + (target_sum - s_left) / (s_right - s_left) * (t1 - t0)

    w = _eval_prox_weights(a, hp, lo_b, hi_safe, gamma, lam_tc, nu_star)
    return KktOracleResult(weights=w, nu=nu_star, effective_lam_tc=lam_tc)


def solve_kkt_section_oracle(
    alpha: np.ndarray,
    h_prev: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    *,
    gamma: float = 10.0,
    lam_tc: float = 0.45,
    target_sum: float = 1.0,
    max_turnover_1way: float | None = None,
) -> KktOracleResult:
    """Exact KKT oracle with optional hard 1-way turnover cap (`0.5 * ||w - h_prev||_1 <= cap`)."""
    base = solve_kkt_l1_capped_simplex(
        alpha, h_prev, lb, ub, gamma=gamma, lam_tc=lam_tc, target_sum=target_sum
    )
    if max_turnover_1way is None:
        return base
    if not math.isfinite(max_turnover_1way) or max_turnover_1way < 0.0:
        raise ValueError(f"max_turnover_1way must be finite >= 0, got {max_turnover_1way}")

    hp = np.asarray(h_prev, dtype=np.float64)
    to_base = 0.5 * float(np.sum(np.abs(base.weights - hp)))
    if to_base <= max_turnover_1way + 1e-12:
        return base

    lo_lam = float(lam_tc)
    hi_lam = max(float(lam_tc) * 2.0, 1.0)
    hi_res = base
    for _ in range(50):
        hi_res = solve_kkt_l1_capped_simplex(
            alpha, h_prev, lb, ub, gamma=gamma, lam_tc=hi_lam, target_sum=target_sum
        )
        if 0.5 * float(np.sum(np.abs(hi_res.weights - hp))) <= max_turnover_1way + 1e-12:
            break
        hi_lam *= 2.0
        if hi_lam > 1e10:
            return hi_res

    best = hi_res
    for _ in range(90):
        mid_lam = 0.5 * (lo_lam + hi_lam)
        cand = solve_kkt_l1_capped_simplex(
            alpha, h_prev, lb, ub, gamma=gamma, lam_tc=mid_lam, target_sum=target_sum
        )
        to_cand = 0.5 * float(np.sum(np.abs(cand.weights - hp)))
        if to_cand > max_turnover_1way:
            lo_lam = mid_lam
        else:
            hi_lam = mid_lam
            best = cand
        if hi_lam - lo_lam <= 1e-13 * (1.0 + hi_lam):
            break
    return best


# ---------------------------------------------------------------------------
# 3. Pure-NumPy FISTA & Scaled-ADMM Convex QP Oracles + Exact KKT Certificate
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QpOracleResult:
    weights: np.ndarray
    objective: float
    primal_res: float
    dual_res: float
    iterations: int
    converged: bool
    eq_duals: np.ndarray
    ineq_duals: np.ndarray


def solve_qp_fista(
    alpha: np.ndarray,
    h_prev: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    *,
    covariance: np.ndarray | None = None,
    risk_aversion: float = 1.0,
    regularization_l2: float = 0.0,
    turnover_l1: float = 0.0,
    turnover_l2: float = 0.0,
    benchmark_weights: np.ndarray | None = None,
    active_risk: bool = False,
    target_sum: float = 1.0,
    tol: float = 1e-11,
    max_iter: int = 8000,
) -> QpOracleResult:
    """Nesterov FISTA with adaptive restart + exact Component-2 L1-box-simplex proximal step."""
    q_mat, q_vec, _wb, hp = _build_qp_hessian_and_linear(
        alpha,
        covariance=covariance,
        risk_aversion=risk_aversion,
        regularization_l2=regularization_l2,
        turnover_l2=turnover_l2,
        h_prev=h_prev,
        benchmark_weights=benchmark_weights,
        active_risk=active_risk,
    )
    lo_b = np.asarray(lb, dtype=np.float64)
    hi_b = np.asarray(ub, dtype=np.float64)

    eigvals = np.linalg.eigvalsh(q_mat)
    lip = max(float(eigvals[-1]), 1e-12)

    w = solve_kkt_l1_capped_simplex(
        -q_vec, hp, lo_b, hi_b, gamma=lip, lam_tc=turnover_l1, target_sum=target_sum
    ).weights
    y = w.copy()
    t_mom = 1.0
    converged = False
    iters = 0
    nu_last = 0.0

    for it in range(1, max_iter + 1):
        iters = it
        grad_y = q_mat @ y + q_vec
        # Prox step: min_{box, sum=S} (L/2)||w||^2 - (L*y - grad_y)^T w + lam_tc ||w - hp||_1
        prox_res = solve_kkt_l1_capped_simplex(
            lip * y - grad_y, hp, lo_b, hi_b, gamma=lip, lam_tc=turnover_l1, target_sum=target_sum
        )
        w_next = prox_res.weights
        nu_last = prox_res.nu
        step_norm = float(np.max(np.abs(w_next - w)))
        if step_norm <= tol:
            w = w_next
            converged = True
            break
        # O'Donoghue-Candes adaptive gradient restart
        if float(np.dot(y - w_next, w_next - w)) > 0.0:
            t_mom = 1.0
            y = w_next.copy()
        else:
            t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_mom * t_mom))
            y = w_next + ((t_mom - 1.0) / t_next) * (w_next - w)
            t_mom = t_next
        w = w_next

    obj = float(0.5 * (w @ (q_mat @ w)) + q_vec @ w + turnover_l1 * np.sum(np.abs(w - hp)))
    primal_res = float(
        max(
            abs(float(np.sum(w)) - target_sum),
            float(np.max(np.maximum(lo_b - w, 0.0))),
            float(np.max(np.maximum(w - hi_b, 0.0))),
        )
    )
    # In prox_step, stationarity uses -nu_last for eq `sum(w) = target_sum`
    return QpOracleResult(
        weights=w,
        objective=obj,
        primal_res=primal_res,
        dual_res=0.0,
        iterations=iters,
        converged=converged,
        eq_duals=np.array([-nu_last], dtype=np.float64),
        ineq_duals=np.empty(0, dtype=np.float64),
    )


def solve_qp_admm(
    p_mat: np.ndarray,
    q_vec: np.ndarray,
    *,
    a_eq: np.ndarray | None = None,
    b_eq: np.ndarray | None = None,
    a_ineq: np.ndarray | None = None,
    b_ineq: np.ndarray | None = None,
    rho: float = 1.0,
    sigma: float = 1e-6,
    alpha_relax: float = 1.6,
    tol: float = 1e-10,
    max_iter: int = 25_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, int, bool]:
    """Scaled ADMM for general linearly constrained convex QPs (`ZeroConeT` + `NonnegativeConeT`).

    Minimizes `0.5 * z^T P z + q^T z` subject to `A_eq z = b_eq`, `A_ineq z <= b_ineq`.
    Returns `(z, y_eq, y_ineq, r_prim, r_dual, iterations, converged)` where `P z + q + A^T y = 0`.
    """
    p = np.asarray(p_mat, dtype=np.float64)
    p = 0.5 * (p + p.T)
    q = np.asarray(q_vec, dtype=np.float64)
    d = q.size

    blocks_a: list[np.ndarray] = []
    blocks_b: list[np.ndarray] = []
    m_eq = 0
    if a_eq is not None and a_eq.size > 0:
        ae = np.asarray(a_eq, dtype=np.float64)
        be = np.asarray(b_eq, dtype=np.float64)
        if ae.ndim == 1:
            ae = ae[None, :]
        m_eq = ae.shape[0]
        blocks_a.append(ae)
        blocks_b.append(be)

    m_ineq = 0
    if a_ineq is not None and a_ineq.size > 0:
        ai = np.asarray(a_ineq, dtype=np.float64)
        bi = np.asarray(b_ineq, dtype=np.float64)
        if ai.ndim == 1:
            ai = ai[None, :]
        m_ineq = ai.shape[0]
        blocks_a.append(ai)
        blocks_b.append(bi)

    if not blocks_a:
        z = np.linalg.solve(p + sigma * np.eye(d), -q)
        return (
            z,
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            0.0,
            0.0,
            1,
            True,
        )

    a_mat = np.vstack(blocks_a)
    b_vec = np.concatenate(blocks_b)
    m = b_vec.size
    ata = a_mat.T @ a_mat

    rho_cur = float(rho)
    eye_d = np.eye(d, dtype=np.float64)

    def _factor(rho_val: float) -> np.ndarray:
        k_mat = p + sigma * eye_d + rho_val * ata
        # Cholesky factorization validates SPD and computes exact inverse via triangular solves
        chol = np.linalg.cholesky(k_mat)
        inv_l = np.linalg.solve(chol, eye_d)
        return inv_l.T @ inv_l

    k_inv = _factor(rho_cur)
    z = np.zeros(d, dtype=np.float64)
    s = np.zeros(m, dtype=np.float64)
    u = np.zeros(m, dtype=np.float64)

    r_prim = float("inf")
    r_dual = float("inf")
    converged = False
    iters = 0

    for it in range(1, max_iter + 1):
        iters = it
        rhs = -q + sigma * z + rho_cur * (a_mat.T @ (b_vec - s - u))
        z_new = k_inv @ rhs
        az = a_mat @ z_new
        v_hat = alpha_relax * az + (1.0 - alpha_relax) * (b_vec - s)

        s_new = np.zeros(m, dtype=np.float64)
        if m_ineq > 0:
            s_new[m_eq:] = np.maximum(b_vec[m_eq:] - v_hat[m_eq:] - u[m_eq:], 0.0)

        u = u + v_hat + s_new - b_vec
        z = z_new

        if it % 25 == 0 or it == max_iter:
            r_prim = float(np.max(np.abs(az + s_new - b_vec)))
            y = rho_cur * u
            r_stat = float(np.max(np.abs(p @ z + q + a_mat.T @ y)))
            r_step = float(rho_cur * np.max(np.abs(a_mat.T @ (s_new - s))))
            r_dual = max(r_stat, r_step)
            if r_prim <= tol and r_dual <= tol:
                s = s_new
                converged = True
                break

            # Adaptive rho rescaling for cross-scale financial QPs
            if it % 250 == 0 and r_prim > 0.0 and r_dual > 0.0:
                ratio = math.sqrt(r_prim / max(r_dual, 1e-16))
                if ratio > 3.0 or ratio < 1.0 / 3.0:
                    new_rho = float(np.clip(rho_cur * ratio, 1e-4, 1e5))
                    if abs(new_rho - rho_cur) / rho_cur > 0.2:
                        u *= rho_cur / new_rho
                        rho_cur = new_rho
                        k_inv = _factor(rho_cur)

        s = s_new

    y_all = rho_cur * u
    y_eq = y_all[:m_eq]
    y_ineq = np.maximum(y_all[m_eq:], 0.0)
    return z, y_eq, y_ineq, r_prim, r_dual, iters, converged


def solve_research_qp_oracle(
    alpha: np.ndarray,
    h_prev: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    *,
    mode: str = "long_only",
    covariance: np.ndarray | None = None,
    risk_aversion: float = 1.0,
    regularization_l2: float = 0.0,
    turnover_l1: float = 0.0,
    turnover_l2: float = 0.0,
    max_turnover_1way: float | None = None,
    target_sum: float = 1.0,
    enforce_target_sum: bool = True,
    net_bounds: tuple[float, float] | None = None,
    gross_limit: float | None = None,
    group_ids: np.ndarray | None = None,
    group_neutral: bool = False,
    max_group_weight: float | None = None,
    styles: np.ndarray | None = None,
    style_neutral: bool = False,
    style_bounds: np.ndarray | float | None = None,
    benchmark_weights: np.ndarray | None = None,
    active_risk: bool = False,
    max_active_weight: float | None = None,
    tol: float = 1e-10,
    max_iter: int = 30_000,
) -> tuple[QpOracleResult, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Full pure-NumPy scaled-ADMM oracle matching `ResearchQpProblem`.

    Returns `(solution, A_eq_w, b_eq_w, A_ineq_w, b_ineq_w, turnover_cap_dual)` so callers can
    also feed the oracle's dual multipliers directly into `verify_qp_kkt_certificate`.
    """
    q_mat_w, q_vec_w, _wb_eff, hp = _build_qp_hessian_and_linear(
        alpha,
        covariance=covariance,
        risk_aversion=risk_aversion,
        regularization_l2=regularization_l2,
        turnover_l2=turnover_l2,
        h_prev=h_prev,
        benchmark_weights=benchmark_weights,
        active_risk=active_risk,
    )
    n = q_vec_w.size
    lo_b = np.asarray(lb, dtype=np.float64).copy()
    hi_b = np.asarray(ub, dtype=np.float64).copy()
    bench = (
        np.zeros(n, dtype=np.float64)
        if benchmark_weights is None
        else np.asarray(benchmark_weights, dtype=np.float64)
    )
    if max_active_weight is not None and benchmark_weights is not None:
        lo_b = np.maximum(lo_b, bench - max_active_weight)
        hi_b = np.minimum(hi_b, bench + max_active_weight)

    need_u = turnover_l1 > 0.0 or max_turnover_1way is not None
    need_v = gross_limit is not None and (mode == "market_neutral" or not enforce_target_sum)
    u_off = n
    v_off = 2 * n if need_u else n
    n_vars = v_off + (n if need_v else 0)

    p_full = np.zeros((n_vars, n_vars), dtype=np.float64)
    p_full[:n, :n] = q_mat_w
    q_full = np.zeros(n_vars, dtype=np.float64)
    q_full[:n] = q_vec_w
    if need_u and turnover_l1 > 0.0:
        q_full[u_off : u_off + n] = turnover_l1

    # Equalities (on w)
    eq_rows_w: list[np.ndarray] = []
    eq_rhs_w: list[float] = []
    if enforce_target_sum:
        eq_rows_w.append(np.ones(n, dtype=np.float64))
        eq_rhs_w.append(float(target_sum))

    group_members: list[np.ndarray] = []
    if group_ids is not None:
        gids = np.asarray(group_ids, dtype=np.int64)
        for g in sorted({int(x) for x in gids if int(x) >= 0}):
            group_members.append(np.where(gids == g)[0])

    if group_neutral and group_members:
        for idx in group_members:
            row = np.zeros(n, dtype=np.float64)
            row[idx] = 1.0
            eq_rows_w.append(row)
            eq_rhs_w.append(float(np.sum(bench[idx])))

    st_mat = None if styles is None else np.asarray(styles, dtype=np.float64)
    if st_mat is not None and st_mat.ndim == 1:
        st_mat = st_mat[:, None]
    n_styles = 0 if st_mat is None else st_mat.shape[1]

    if style_neutral and st_mat is not None and n_styles > 0:
        for k in range(n_styles):
            col = np.nan_to_num(st_mat[:, k], nan=0.0)
            eq_rows_w.append(col)
            eq_rhs_w.append(float(col @ bench))

    # Build full equality matrices
    if eq_rows_w:
        a_eq_w = np.vstack(eq_rows_w)
        b_eq_w = np.asarray(eq_rhs_w, dtype=np.float64)
        a_eq_full = np.zeros((a_eq_w.shape[0], n_vars), dtype=np.float64)
        a_eq_full[:, :n] = a_eq_w
    else:
        a_eq_w = np.zeros((0, n), dtype=np.float64)
        b_eq_w = np.zeros(0, dtype=np.float64)
        a_eq_full = np.zeros((0, n_vars), dtype=np.float64)

    # Build inequalities: first w-only linear inequalities (excluding box), then box, then u/v epigraph
    ineq_rows_w: list[np.ndarray] = []
    ineq_rhs_w: list[float] = []

    if not enforce_target_sum and net_bounds is not None:
        net_lo, net_hi = net_bounds
        ineq_rows_w.append(-np.ones(n, dtype=np.float64))
        ineq_rhs_w.append(-float(net_lo))
        ineq_rows_w.append(np.ones(n, dtype=np.float64))
        ineq_rhs_w.append(float(max(net_hi, net_lo)))

    if not group_neutral and max_group_weight is not None and group_members:
        for idx in group_members:
            if mode == "long_only":
                lb_sum = float(np.sum(lo_b[idx]))
                row = np.zeros(n, dtype=np.float64)
                row[idx] = 1.0
                ineq_rows_w.append(row)
                ineq_rhs_w.append(max(float(max_group_weight), lb_sum))
            else:
                bsum = float(np.sum(bench[idx]))
                row = np.zeros(n, dtype=np.float64)
                row[idx] = 1.0
                ineq_rows_w.append(row)
                ineq_rhs_w.append(bsum + float(max_group_weight))
                ineq_rows_w.append(-row)
                ineq_rhs_w.append(-bsum + float(max_group_weight))

    if not style_neutral and st_mat is not None and n_styles > 0 and style_bounds is not None:
        sb = (
            np.full(n_styles, float(style_bounds), dtype=np.float64)
            if isinstance(style_bounds, (int, float))
            else np.asarray(style_bounds, dtype=np.float64)
        )
        for k in range(n_styles):
            col = np.nan_to_num(st_mat[:, k], nan=0.0)
            b_exp = float(col @ bench)
            ineq_rows_w.append(col)
            ineq_rhs_w.append(b_exp + float(sb[k]))
            ineq_rows_w.append(-col)
            ineq_rhs_w.append(-b_exp + float(sb[k]))

    n_lin_w_ineq = len(ineq_rows_w)
    if n_lin_w_ineq > 0:
        a_ineq_w = np.vstack(ineq_rows_w)
        b_ineq_w = np.asarray(ineq_rhs_w, dtype=np.float64)
    else:
        a_ineq_w = np.zeros((0, n), dtype=np.float64)
        b_ineq_w = np.zeros(0, dtype=np.float64)

    ineq_full_rows: list[np.ndarray] = []
    ineq_full_rhs: list[float] = []
    for k in range(n_lin_w_ineq):
        r = np.zeros(n_vars, dtype=np.float64)
        r[:n] = a_ineq_w[k]
        ineq_full_rows.append(r)
        ineq_full_rhs.append(float(b_ineq_w[k]))

    # Box bounds: -w_i <= -lb_i, w_i <= ub_i
    for i in range(n):
        r_lo = np.zeros(n_vars, dtype=np.float64)
        r_lo[i] = -1.0
        ineq_full_rows.append(r_lo)
        ineq_full_rhs.append(-float(lo_b[i]))
        r_hi = np.zeros(n_vars, dtype=np.float64)
        r_hi[i] = 1.0
        ineq_full_rows.append(r_hi)
        ineq_full_rhs.append(float(hi_b[i]))

    to_cap_row_idx: int | None = None
    if need_u:
        for i in range(n):
            # w_i - u_i <= h_prev_i
            r1 = np.zeros(n_vars, dtype=np.float64)
            r1[i] = 1.0
            r1[u_off + i] = -1.0
            ineq_full_rows.append(r1)
            ineq_full_rhs.append(float(hp[i]))
            # -w_i - u_i <= -h_prev_i
            r2 = np.zeros(n_vars, dtype=np.float64)
            r2[i] = -1.0
            r2[u_off + i] = -1.0
            ineq_full_rows.append(r2)
            ineq_full_rhs.append(-float(hp[i]))
            # -u_i <= 0
            r3 = np.zeros(n_vars, dtype=np.float64)
            r3[u_off + i] = -1.0
            ineq_full_rows.append(r3)
            ineq_full_rhs.append(0.0)
        if max_turnover_1way is not None:
            to_cap_row_idx = len(ineq_full_rows)
            r_to = np.zeros(n_vars, dtype=np.float64)
            r_to[u_off : u_off + n] = 0.5
            ineq_full_rows.append(r_to)
            ineq_full_rhs.append(float(max_turnover_1way))

    if need_v and gross_limit is not None:
        for i in range(n):
            r1 = np.zeros(n_vars, dtype=np.float64)
            r1[i] = 1.0
            r1[v_off + i] = -1.0
            ineq_full_rows.append(r1)
            ineq_full_rhs.append(0.0)
            r2 = np.zeros(n_vars, dtype=np.float64)
            r2[i] = -1.0
            r2[v_off + i] = -1.0
            ineq_full_rows.append(r2)
            ineq_full_rhs.append(0.0)
        r_g = np.zeros(n_vars, dtype=np.float64)
        r_g[v_off : v_off + n] = 1.0
        ineq_full_rows.append(r_g)
        ineq_full_rhs.append(float(gross_limit))

    a_ineq_full = np.vstack(ineq_full_rows)
    b_ineq_full = np.asarray(ineq_full_rhs, dtype=np.float64)

    # Choose well-scaled initial rho based on Hessian diagonal magnitude
    diag_scale = float(np.mean(np.diag(q_mat_w))) if n > 0 else 1.0
    init_rho = float(np.clip(max(diag_scale, 0.1), 0.05, 50.0))

    z, y_eq, y_ineq_full, r_prim, r_dual, iters, converged = solve_qp_admm(
        p_full,
        q_full,
        a_eq=a_eq_full,
        b_eq=b_eq_w,
        a_ineq=a_ineq_full,
        b_ineq=b_ineq_full,
        rho=init_rho,
        tol=tol,
        max_iter=max_iter,
    )
    w = z[:n]
    obj = float(0.5 * (w @ (q_mat_w @ w)) + q_vec_w @ w + turnover_l1 * np.sum(np.abs(w - hp)))
    y_ineq_w = y_ineq_full[:n_lin_w_ineq]
    to_cap_dual = 0.0 if to_cap_row_idx is None else float(y_ineq_full[to_cap_row_idx])
    sol = QpOracleResult(
        weights=w,
        objective=obj,
        primal_res=r_prim,
        dual_res=r_dual,
        iterations=iters,
        converged=converged,
        eq_duals=y_eq,
        ineq_duals=y_ineq_w,
    )
    return sol, a_eq_w, b_eq_w, a_ineq_w, b_ineq_w, to_cap_dual


@dataclass(frozen=True)
class QpKktCertificate:
    primal_eq_res: float
    primal_ineq_res: float
    box_res: float
    stationarity_res: float
    dual_feas_res: float
    comp_slack_res: float

    @property
    def primal_res(self) -> float:
        return max(self.primal_eq_res, self.primal_ineq_res, self.box_res)


def _l1_box_stationarity_res(
    reduced_grad: np.ndarray,
    w: np.ndarray,
    h_prev: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    eff_l1: float,
    *,
    active_tol: float = 1e-6,
) -> float:
    """Exact max violation of `r_i + eff_l1 * s_i in -N_{[l_i, u_i]}(w_i)` across all coordinates."""
    max_viol = 0.0
    for i in range(w.size):
        wi = float(w[i])
        hi = float(h_prev[i])
        li = float(lb[i])
        ui = float(ub[i])
        ri = float(reduced_grad[i])

        if ui - li <= 2.0 * active_tol:
            continue

        if wi > hi + active_tol:
            s_min, s_max = 1.0, 1.0
        elif wi < hi - active_tol:
            s_min, s_max = -1.0, -1.0
        else:
            s_min, s_max = -1.0, 1.0

        lo_val = ri + eff_l1 * s_min
        hi_val = ri + eff_l1 * s_max

        if wi <= li + active_tol:
            # -N_{[l, u]}(l) = [0, +inf) => need hi_val >= 0
            viol = max(0.0, -hi_val)
        elif wi >= ui - active_tol:
            # -N_{[l, u]}(u) = (-inf, 0] => need lo_val <= 0
            viol = max(0.0, lo_val)
        else:
            # Interior: need 0 in [lo_val, hi_val]
            viol = max(0.0, lo_val, -hi_val)
        max_viol = max(max_viol, viol)
    return max_viol


def verify_qp_kkt_certificate(
    weights: np.ndarray,
    alpha: np.ndarray,
    h_prev: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    *,
    covariance: np.ndarray | None = None,
    risk_aversion: float = 1.0,
    regularization_l2: float = 0.0,
    turnover_l1: float = 0.0,
    turnover_l2: float = 0.0,
    benchmark_weights: np.ndarray | None = None,
    active_risk: bool = False,
    a_eq: np.ndarray | None = None,
    b_eq: np.ndarray | None = None,
    a_ineq: np.ndarray | None = None,
    b_ineq: np.ndarray | None = None,
    eq_duals: np.ndarray | None = None,
    ineq_duals: np.ndarray | None = None,
    turnover_cap_dual: float = 0.0,
    active_tol: float = 1e-6,
) -> QpKktCertificate:
    """First-principles convex KKT optimality certificate directly on candidate `weights`.

    Certifies:
    - Primal equality, linear inequality, and box feasibility.
    - L1 subdifferential + box normal-cone stationarity:
      `g + A_eq^T eta + A_ineq^T mu + (turnover_l1 + 0.5 * to_dual) * s in -N_{[lb, ub]}(w)`.
    - Dual non-negativity (`mu >= 0`) and complementary slackness (`mu_j * (b_j - (A w)_j) = 0`).
    """
    w = np.asarray(weights, dtype=np.float64)
    lo_b = np.asarray(lb, dtype=np.float64)
    hi_b = np.asarray(ub, dtype=np.float64)
    q_mat, q_vec, _wb, hp = _build_qp_hessian_and_linear(
        alpha,
        covariance=covariance,
        risk_aversion=risk_aversion,
        regularization_l2=regularization_l2,
        turnover_l2=turnover_l2,
        h_prev=h_prev,
        benchmark_weights=benchmark_weights,
        active_risk=active_risk,
    )
    g = q_mat @ w + q_vec

    # 1. Primal feasibility
    box_res = float(
        max(
            float(np.max(np.maximum(lo_b - w, 0.0))) if w.size else 0.0,
            float(np.max(np.maximum(w - hi_b, 0.0))) if w.size else 0.0,
        )
    )
    if a_eq is not None and a_eq.size > 0:
        ae = np.asarray(a_eq, dtype=np.float64)
        if ae.ndim == 1:
            ae = ae[None, :]
        be = np.asarray(b_eq, dtype=np.float64)
        primal_eq_res = float(np.max(np.abs(ae @ w - be)))
    else:
        ae = np.zeros((0, w.size), dtype=np.float64)
        be = np.zeros(0, dtype=np.float64)
        primal_eq_res = 0.0

    if a_ineq is not None and a_ineq.size > 0:
        ai = np.asarray(a_ineq, dtype=np.float64)
        if ai.ndim == 1:
            ai = ai[None, :]
        bi = np.asarray(b_ineq, dtype=np.float64)
        slacks = bi - ai @ w
        primal_ineq_res = float(np.max(np.maximum(-slacks, 0.0)))
    else:
        ai = np.zeros((0, w.size), dtype=np.float64)
        bi = np.zeros(0, dtype=np.float64)
        slacks = np.zeros(0, dtype=np.float64)
        primal_ineq_res = 0.0

    eff_l1 = float(turnover_l1) + 0.5 * max(float(turnover_cap_dual), 0.0)

    # 2. Dual feasibility & complementarity
    if ineq_duals is not None and ai.shape[0] > 0:
        mu = np.asarray(ineq_duals, dtype=np.float64)
        dual_feas_res = float(np.max(np.maximum(-mu, 0.0)))
        comp_slack_res = float(np.max(np.abs(mu * slacks)))
    else:
        mu = np.zeros(ai.shape[0], dtype=np.float64)
        dual_feas_res = 0.0
        comp_slack_res = 0.0

    # 3. Stationarity (with automatic optimal scalar eta if a single sum equality & eq_duals=None)
    if eq_duals is not None and ae.shape[0] > 0:
        eta = np.asarray(eq_duals, dtype=np.float64)
        r = g + ae.T @ eta + ai.T @ mu
        stat_res = _l1_box_stationarity_res(r, w, hp, lo_b, hi_b, eff_l1, active_tol=active_tol)
    elif ae.shape[0] == 1 and np.allclose(ae[0], 1.0):
        # Compute exact scalar interval [lo_eta, hi_eta] permitted by every coordinate
        base_r = g + ai.T @ mu
        eta_lo = -float("inf")
        eta_hi = float("inf")
        for i in range(w.size):
            wi, hi, li, ui, bi_r = (
                float(w[i]),
                float(hp[i]),
                float(lo_b[i]),
                float(hi_b[i]),
                float(base_r[i]),
            )
            if ui - li <= 2.0 * active_tol:
                continue
            if wi > hi + active_tol:
                s_min, s_max = 1.0, 1.0
            elif wi < hi - active_tol:
                s_min, s_max = -1.0, -1.0
            else:
                s_min, s_max = -1.0, 1.0
            if wi <= li + active_tol:
                # bi_r + eta + eff_l1 * s_max >= 0  =>  eta >= -bi_r - eff_l1 * s_max
                eta_lo = max(eta_lo, -bi_r - eff_l1 * s_max)
            elif wi >= ui - active_tol:
                # bi_r + eta + eff_l1 * s_min <= 0  =>  eta <= -bi_r - eff_l1 * s_min
                eta_hi = min(eta_hi, -bi_r - eff_l1 * s_min)
            else:
                eta_lo = max(eta_lo, -bi_r - eff_l1 * s_max)
                eta_hi = min(eta_hi, -bi_r - eff_l1 * s_min)
        if math.isfinite(eta_lo) and math.isfinite(eta_hi):
            eta_star = 0.5 * (eta_lo + eta_hi)
        elif math.isfinite(eta_lo):
            eta_star = eta_lo
        elif math.isfinite(eta_hi):
            eta_star = eta_hi
        else:
            eta_star = 0.0
        r = base_r + eta_star
        stat_res = _l1_box_stationarity_res(r, w, hp, lo_b, hi_b, eff_l1, active_tol=active_tol)
    else:
        r = g + ai.T @ mu
        stat_res = _l1_box_stationarity_res(r, w, hp, lo_b, hi_b, eff_l1, active_tol=active_tol)

    return QpKktCertificate(
        primal_eq_res=primal_eq_res,
        primal_ineq_res=primal_ineq_res,
        box_res=box_res,
        stationarity_res=stat_res,
        dual_feas_res=dual_feas_res,
        comp_slack_res=comp_slack_res,
    )


# ---------------------------------------------------------------------------
# 4. Pure-NumPy Spinu Log-Barrier Newton ERC & Hierarchical Group Budgets
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RiskBudgetOracleResult:
    weights: np.ndarray
    risk_contributions: np.ndarray
    portfolio_vol: float
    max_budget_error: float
    iterations: int
    converged: bool


def solve_risk_budget_spinu(
    cov: np.ndarray,
    budgets: np.ndarray,
    *,
    target_sum: float = 1.0,
    tol: float = 1e-12,
    max_iter: int = 200,
) -> RiskBudgetOracleResult:
    """Independent pure-NumPy Spinu (2013) log-barrier damped Newton risk-budgeting oracle.

    Minimizes `0.5 * y^T S y - sum_i b_i ln(y_i)` over `y > 0` with `np.linalg.solve`,
    fraction-to-the-boundary step cap 0.99, and Armijo backtracking (`c1 = 1e-4`).
    """
    c = np.asarray(cov, dtype=np.float64)
    b_in = np.asarray(budgets, dtype=np.float64)
    if b_in.ndim != 1:
        raise ValueError("budgets must be 1D")
    n = b_in.size
    if c.shape != (n, n):
        raise ValueError(f"cov shape {c.shape} != ({n}, {n})")
    if n == 0 or target_sum == 0.0:
        z = np.zeros(n, dtype=np.float64)
        return RiskBudgetOracleResult(z, z.copy(), 0.0, 0.0, 0, True)

    active = np.where(np.isfinite(b_in) & (b_in > 0.0))[0]
    if active.size == 0:
        raise ValueError("requires at least one finite positive risk budget")

    s = 0.5 * (c[np.ix_(active, active)] + c[np.ix_(active, active)].T)
    b = b_in[active] / float(np.sum(b_in[active]))
    m = active.size

    if m == 1:
        w = np.zeros(n, dtype=np.float64)
        rc = np.zeros(n, dtype=np.float64)
        w[active[0]] = float(target_sum)
        rc[active[0]] = 1.0
        return RiskBudgetOracleResult(w, rc, float(target_sum * math.sqrt(s[0, 0])), 0.0, 0, True)

    # Diagonal closed-form initialization scaled to unit variance
    y = np.sqrt(b / np.diag(s))
    y = y / math.sqrt(float(y @ (s @ y)))

    def _obj(yv: np.ndarray) -> float:
        return float(0.5 * (yv @ (s @ yv)) - np.sum(b * np.log(yv)))

    def _err(yv: np.ndarray) -> float:
        sy_v = s @ yv
        var_v = float(yv @ sy_v)
        return float(np.max(np.abs((yv * sy_v) / var_v - b)))

    converged = _err(y) <= tol
    iters = 0
    for it in range(1, max_iter + 1):
        if converged:
            break
        iters = it
        sy = s @ y
        grad = sy - b / y
        hess = s + np.diag(b / (y * y))
        step = np.linalg.solve(hess, -grad)
        g_dot_d = float(grad @ step)
        if g_dot_d >= 0.0:
            break

        # Fraction-to-the-boundary rule keeping y > 0
        neg = step < 0.0
        alpha_step = 1.0
        if np.any(neg):
            max_step = float(np.min(-y[neg] / step[neg]))
            alpha_step = min(1.0, 0.99 * max_step)

        f0 = _obj(y)
        while alpha_step > 1e-14:
            y_cand = y + alpha_step * step
            if np.all(y_cand > 0.0) and _obj(y_cand) <= f0 + 1e-4 * alpha_step * g_dot_d:
                y = y_cand
                break
            alpha_step *= 0.5
        else:
            break

        if _err(y) <= tol:
            converged = True
            break

    w_act = float(target_sum) * (y / float(np.sum(y)))
    sw_act = s @ w_act
    var_p = float(w_act @ sw_act)
    rc_act = (w_act * sw_act) / var_p

    weights = np.zeros(n, dtype=np.float64)
    rcs = np.zeros(n, dtype=np.float64)
    weights[active] = w_act
    rcs[active] = rc_act
    return RiskBudgetOracleResult(
        weights=weights,
        risk_contributions=rcs,
        portfolio_vol=math.sqrt(max(var_p, 0.0)),
        max_budget_error=float(np.max(np.abs(rc_act - b))),
        iterations=iters,
        converged=converged,
    )


def _normalize_group_key(raw: str) -> str:
    s = raw.strip()
    try:
        v = float(s)
        if math.isfinite(v) and v.is_integer() and abs(v) <= 9_007_199_254_740_991:
            return str(int(v))
    except ValueError:
        pass
    return s


def resolve_group_risk_budgets_oracle(
    group_labels: Sequence[str | int | None],
    *,
    equal_group: bool = False,
    group_map: Mapping[str | int, float] | None = None,
) -> np.ndarray:
    """Hierarchical group risk-budget expansion matching `alfars-book::erc::resolve_group_risk_budgets`."""
    n = len(group_labels)
    out = np.zeros(n, dtype=np.float64)
    members: dict[str, list[int]] = {}
    for i, lbl in enumerate(group_labels):
        if lbl is None:
            continue
        key = _normalize_group_key(str(lbl))
        members.setdefault(key, []).append(i)

    if equal_group:
        if not members:
            raise ValueError("equal_group requires at least one non-null group label")
        per_group = 1.0 / float(len(members))
        for idxs in members.values():
            share = per_group / float(len(idxs))
            for i in idxs:
                out[i] = share
        return out

    if group_map is None:
        raise ValueError("specify either equal_group=True or group_map")

    norm_map: dict[str, float] = {}
    for k, v in group_map.items():
        if math.isfinite(float(v)) and float(v) > 0.0:
            norm_map[_normalize_group_key(str(k))] = float(v)

    active_total = sum(norm_map[g] for g in members if g in norm_map)
    if not math.isfinite(active_total) or active_total <= 0.0:
        raise ValueError("group_map has no positive weight on active groups")

    for g, idxs in members.items():
        if g in norm_map:
            share = (norm_map[g] / active_total) / float(len(idxs))
            for i in idxs:
                out[i] = share
    return out
