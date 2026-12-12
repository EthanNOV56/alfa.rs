"""Independent stdlib-only pure-Python reference oracle for L3 ``alfars-lab`` (ADR-020).

Hard independence contract (``docs/developer/algorithms/l3/alfars-lab/factor-board-ledger-ml-bundle-and-oracle.md`` §5):
- Imports strictly Python standard library modules ONLY:
  ``collections.abc``, ``dataclasses``, ``hashlib``, ``ipaddress``, ``json``, ``math``,
  ``os``, ``pathlib``, ``socket``, ``struct``, ``time``, ``typing``.
- ZERO ``alfars`` imports, ZERO ``numpy``/``scipy``/``pandas``/``polars``/``pyarrow``/``lightgbm``/
  ``clarabel``/``sklearn`` or any other third-party package (verified hermetically under
  ``sys.meta_path`` import blocker in CI).
- Implements all 4 independent verification families from first principles:
  1. ``TrialLedger`` sequential BH/BY-FDR (conservative NaN penalty), pairwise aligned return
     correlation, pure-Python cyclic Jacobi ``n_eff_eigen`` / ``n_eff_corr``, Bailey-Lopez de Prado
     cumulative DSR, OOS firewall, and append-only ``TestUnseal`` accounting.
  2. ``FactorBoard`` HTTP/1.1 ``Host`` DNS-rebinding allowlist validator, IPv6 host bracket
     normalization, bounded 16 KiB request framing / premature-EOF / malformed line validator,
     and raw TCP HTTP/1.1 security probe matrix.
  3. Desensitized ``ml_bundle`` causal CS transforms (``cs_rank``, Van der Waerden ``cs_rank_gauss``,
     ``cs_zscore``), deterministic ``SplitMix64`` Fisher-Yates bijection, PIT ``purge_gap >= horizon + 1``
     & cutoff monotonicity guard, ``.npy`` v1.0 codec, domain-separated SHA-256 ``bundle_id``,
     zero-PII & ``0o600`` verification, and exact inverse-scatter de-anonymization.
  4. Budget-aware factor chunk planning (``oracle_plan_budgeted_factor_chunks``), canonical
     ``PipelineSpec`` JSON & SHA-256 fingerprint, external factor tensor hash, epoch cutoff/stain
     state machine, and zero-disk PIT truncation parity (``tol = 0.0``, zero future-symbol leakage).
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import math
import os
import socket
import struct
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MASK64: int = (1 << 64) - 1
SPLITMIX64_GAMMA: int = 0x9E37_79B9_7F4A_7C15
SPLITMIX64_MUL1: int = 0xBF58_476D_1CE4_E5B9
SPLITMIX64_MUL2: int = 0x94D0_49BB_1331_11EB
EULER_GAMMA: float = 0.577215664901532860606512090082402431
PERIODS_PER_YEAR: float = 252.0
MAX_REQUEST_BYTES: int = 16_384
CANONICAL_NAN_BITS: int = 0x7FF8_0000_0000_0000

BUNDLE_ID_DOMAIN: bytes = b"alfars.desensitized-bundle.v1\x00"
EXTERNAL_TENSOR_DOMAIN: bytes = b"alfars.external-factor-tensor.v1\x00"

_HTTP_TOKEN_EXTRAS: frozenset[str] = frozenset("!#$%&'*+-.^_`|~")


# ---------------------------------------------------------------------------
# Scalar Probability & Numerical Helpers (Pure stdlib math)
# ---------------------------------------------------------------------------


def oracle_norm_cdf(z: float) -> float:
    """Standard normal CDF ``Phi(z) = 0.5 * erfc(-z / sqrt(2))``."""
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def oracle_inv_norm_cdf(p: float) -> float:
    """High-precision (< 1e-15) inverse standard normal CDF via safeguarded bisection + Newton."""
    if not math.isfinite(p) or p <= 0.0 or p >= 1.0:
        raise ValueError(f"probability must lie in (0, 1), got {p!r}")
    if p == 0.5:
        return 0.0
    # Exploit symmetry around 0.5 for numerical stability in far tails.
    if p < 0.5:
        return -oracle_inv_norm_cdf(1.0 - p)

    # Bracket root of Phi(z) - p = 0 on [0, hi].
    lo = 0.0
    hi = 1.0
    while oracle_norm_cdf(hi) < p:
        lo = hi
        hi *= 2.0
        if hi > 40.0:
            hi = 40.0
            break

    # Safeguarded Newton-bisection loop.
    inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)
    x = 0.5 * (lo + hi)
    for _ in range(100):
        fx = oracle_norm_cdf(x) - p
        if fx < 0.0:
            lo = x
        else:
            hi = x
        if hi - lo <= 1e-15 * max(1.0, abs(x)):
            break
        pdf = inv_sqrt_2pi * math.exp(-0.5 * x * x)
        if pdf > 0.0:
            cand = x - fx / pdf
            if lo < cand < hi:
                x = cand
                continue
        x = 0.5 * (lo + hi)
    return x


def _f32(value: float) -> float:
    """Round an IEEE-754 float64 value to IEEE-754 float32 and back."""
    if not math.isfinite(value):
        return math.nan
    return struct.unpack("<f", struct.pack("<f", value))[0]


# ---------------------------------------------------------------------------
# Family 1: TrialLedger Sequential FDR, DSR / Effective Trials & OOS Firewall
# ---------------------------------------------------------------------------


def oracle_bh_fdr(p_values: Sequence[float]) -> list[float]:
    """Benjamini-Hochberg step-up adjusted q-values with conservative NaN -> 1.0 family-size penalty."""
    m = len(p_values)
    if m == 0:
        return []
    conservative = [min(max(float(p), 0.0), 1.0) if math.isfinite(p) else 1.0 for p in p_values]
    order = sorted(range(m), key=lambda i: (conservative[i], i))
    raw_q = [0.0] * m
    running_min = 1.0
    for rank_idx in range(m - 1, -1, -1):
        orig_idx = order[rank_idx]
        rank = rank_idx + 1
        candidate = conservative[orig_idx] * m / rank
        running_min = min(running_min, candidate)
        raw_q[orig_idx] = min(max(running_min, 0.0), 1.0)
    return [raw_q[i] if math.isfinite(p_values[i]) else math.nan for i in range(m)]


def oracle_by_fdr(p_values: Sequence[float]) -> list[float]:
    """Benjamini-Yekutieli step-up adjusted q-values (harmonic factor ``H_m``) with NaN -> 1.0 penalty."""
    m = len(p_values)
    if m == 0:
        return []
    harmonic = sum(1.0 / k for k in range(1, m + 1))
    conservative = [min(max(float(p), 0.0), 1.0) if math.isfinite(p) else 1.0 for p in p_values]
    order = sorted(range(m), key=lambda i: (conservative[i], i))
    raw_q = [0.0] * m
    running_min = 1.0
    for rank_idx in range(m - 1, -1, -1):
        orig_idx = order[rank_idx]
        rank = rank_idx + 1
        candidate = conservative[orig_idx] * m * harmonic / rank
        running_min = min(running_min, candidate)
        raw_q[orig_idx] = min(max(running_min, 0.0), 1.0)
    return [raw_q[i] if math.isfinite(p_values[i]) else math.nan for i in range(m)]


def oracle_pearson_corr(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Pairwise Pearson correlation matching ``alfars_diag::pearson_corr`` (0.0 fallback)."""
    if len(xs) != len(ys) or len(xs) < 2:
        return 0.0
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = 0.0
    syy = 0.0
    sxy = 0.0
    for x, y in zip(xs, ys, strict=True):
        dx = x - mx
        dy = y - my
        sxx += dx * dx
        syy += dy * dy
        sxy += dx * dy
    denom = math.sqrt(sxx * syy)
    if not math.isfinite(denom) or denom <= 1e-30:
        return 0.0
    corr = sxy / denom
    if not math.isfinite(corr):
        return 0.0
    return min(max(corr, -1.0), 1.0)


def oracle_symmetric_eigenvalues_jacobi(
    matrix_flat: Sequence[float], k: int, *, max_sweeps: int = 100
) -> list[float]:
    """Pure-Python cyclic Jacobi eigensolver for a ``k x k`` real symmetric matrix."""
    if k == 0:
        return []
    if len(matrix_flat) != k * k:
        raise ValueError(f"expected {k * k} matrix entries, got {len(matrix_flat)}")
    # Symmetrize explicitly before Jacobi sweeps.
    a = [
        [0.5 * (float(matrix_flat[i * k + j]) + float(matrix_flat[j * k + i])) for j in range(k)]
        for i in range(k)
    ]
    if k == 1:
        return [a[0][0]]

    for _ in range(max_sweeps):
        max_off = 0.0
        for p in range(k):
            for q in range(p + 1, k):
                val = abs(a[p][q])
                max_off = max(max_off, val)
        if max_off <= 1e-15:
            break
        for p in range(k):
            for q in range(p + 1, k):
                apq = a[p][q]
                if abs(apq) <= 1e-16:
                    continue
                app = a[p][p]
                aqq = a[q][q]
                tau = (aqq - app) / (2.0 * apq)
                t = (1.0 / (tau + math.hypot(1.0, tau))) if tau >= 0.0 else (-1.0 / (-tau + math.hypot(1.0, tau)))
                c = 1.0 / math.hypot(1.0, t)
                s = t * c
                a[p][p] = app - t * apq
                a[q][q] = aqq + t * apq
                a[p][q] = 0.0
                a[q][p] = 0.0
                for r in range(k):
                    if r == p or r == q:
                        continue
                    arp = a[r][p]
                    arq = a[r][q]
                    nrp = c * arp - s * arq
                    nrq = s * arp + c * arq
                    a[r][p] = a[p][r] = nrp
                    a[r][q] = a[q][r] = nrq
    return sorted((a[i][i] for i in range(k)), reverse=True)


def oracle_effective_rank_eigen(corr_flat: Sequence[float], k: int) -> float:
    """Eigenvalue participation ratio ``clamp((sum u_i)^2 / sum u_i^2, 1.0, K)``."""
    if k == 0:
        return 0.0
    if k == 1:
        return 1.0
    eigs = oracle_symmetric_eigenvalues_jacobi(corr_flat, k)
    lam_max = max(0.0, max(eigs))
    if lam_max <= 0.0:
        return 1.0
    scaled = [lam / lam_max for lam in eigs if lam > 0.0]
    s1 = sum(scaled)
    s2 = sum(u * u for u in scaled)
    if s2 <= 0.0 or not math.isfinite(s1) or not math.isfinite(s2):
        return 1.0
    return min(max((s1 * s1) / s2, 1.0), float(k))


def oracle_deflated_sharpe_from_moments(
    sharpe_ann: float,
    n_obs: int,
    skewness: float,
    excess_kurtosis: float,
    sr_trials_std_ann: float,
    n_trials: int,
    *,
    periods_per_year: float = PERIODS_PER_YEAR,
) -> tuple[float, float]:
    """Bailey & Lopez de Prado (2014) cumulative DSR matching ``alfars_diag::deflated_sharpe_from_moments``."""
    if (
        n_obs < 3
        or not math.isfinite(sharpe_ann)
        or not math.isfinite(skewness)
        or not math.isfinite(excess_kurtosis)
        or not math.isfinite(sr_trials_std_ann)
        or not math.isfinite(periods_per_year)
        or periods_per_year <= 0.0
    ):
        return (math.nan, math.nan)
    scale = math.sqrt(periods_per_year)
    sr_hat = sharpe_ann / scale
    sr_std = max(sr_trials_std_ann, 0.0) / scale
    if n_trials <= 1 or sr_std == 0.0:
        sr_star = 0.0
    else:
        n_f = float(n_trials)
        z1 = oracle_inv_norm_cdf(1.0 - 1.0 / n_f)
        z2 = oracle_inv_norm_cdf(1.0 - 1.0 / (n_f * math.e))
        sr_star = sr_std * ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2)
    sr_benchmark_ann = sr_star * scale
    kurtosis = excess_kurtosis + 3.0
    denom_inner = max(1.0 - skewness * sr_hat + ((kurtosis - 1.0) / 4.0) * sr_hat * sr_hat, 1e-12)
    z = (sr_hat - sr_star) * math.sqrt(float(n_obs - 1)) / math.sqrt(denom_inner)
    dsr = min(max(oracle_norm_cdf(z), 0.0), 1.0)
    return (dsr, sr_benchmark_ann)


def oracle_trial_ledger_fdr_dsr(
    factor_records: Sequence[Mapping[str, Any]],
    strategy_records: Sequence[Mapping[str, Any]],
    test_unseals: Sequence[Mapping[str, Any]] = (),
    *,
    is_val_max_date: str | None = None,
    query_split_role: str = "train",
    periods_per_year: float = PERIODS_PER_YEAR,
) -> dict[str, Any]:
    """Independent reference implementation of ``TrialLedger`` OOS firewall, FDR, N_eff, DSR & TestUnseal."""
    if query_split_role == "test":
        raise PermissionError("OOS firewall: querying factor/strategy ledger with Test split is forbidden")

    # 1. Train Factor Ledger: OOS firewall + 5-tuple deduplication + monotonic m_cum
    seen_factors: set[tuple[str, str, str, str, str]] = set()
    kept_factors: list[Mapping[str, Any]] = []
    factor_dedup_flags: list[bool] = []
    m_cum_trace: list[int] = []
    for rec in factor_records:
        win = (str(rec["eval_window"][0]), str(rec["eval_window"][1]))
        if is_val_max_date and win[1] > is_val_max_date:
            raise PermissionError(
                f"OOS firewall: factor eval_window end {win[1]} exceeds is_val_max_date {is_val_max_date}"
            )
        key = (
            str(rec["dataset_fingerprint"]),
            win[0],
            win[1],
            str(rec["label_spec"]),
            str(rec["canonical_expr_ast_hash"]),
        )
        if key in seen_factors:
            factor_dedup_flags.append(False)
        else:
            seen_factors.add(key)
            kept_factors.append(rec)
            factor_dedup_flags.append(True)
        m_cum_trace.append(len(kept_factors))

    p_vals = [float(r["p_value"]) for r in kept_factors]
    bh_q = oracle_bh_fdr(p_vals)
    by_q = oracle_by_fdr(p_vals)

    # 2. Val Strategy Ledger: OOS firewall + 5-tuple dedup + pairwise corr + Jacobi N_eff + DSR
    seen_strats: set[tuple[str, str, str, str, str]] = set()
    kept_strats: list[Mapping[str, Any]] = []
    strat_dedup_flags: list[bool] = []
    for rec in strategy_records:
        win = (str(rec["eval_window"][0]), str(rec["eval_window"][1]))
        if is_val_max_date and win[1] > is_val_max_date:
            raise PermissionError(
                f"OOS firewall: strategy eval_window end {win[1]} exceeds is_val_max_date {is_val_max_date}"
            )
        key = (
            str(rec["dataset_fingerprint"]),
            win[0],
            win[1],
            str(rec["pipeline_fingerprint"]),
            str(rec["exec_fingerprint"]),
        )
        if key in seen_strats:
            strat_dedup_flags.append(False)
        else:
            seen_strats.add(key)
            kept_strats.append(rec)
            strat_dedup_flags.append(True)

    k = len(kept_strats)
    series_maps: list[dict[str, float]] = []
    for rec in kept_strats:
        dates = rec.get("daily_dates", ())
        rets = rec.get("daily_returns", ())
        m_map: dict[str, float] = {}
        for d, r in zip(dates, rets, strict=True):
            rf = float(r)
            if math.isfinite(rf):
                m_map[str(d)] = rf
        series_maps.append(m_map)

    corr_flat = [0.0] * (k * k)
    pos_corr_sum = 0.0
    pair_count = 0
    for i in range(k):
        corr_flat[i * k + i] = 1.0
        for j in range(i + 1, k):
            common_dates = sorted(series_maps[i].keys() & series_maps[j].keys())
            xs = [series_maps[i][d] for d in common_dates]
            ys = [series_maps[j][d] for d in common_dates]
            c = oracle_pearson_corr(xs, ys)
            corr_flat[i * k + j] = c
            corr_flat[j * k + i] = c
            pos_corr_sum += max(c, 0.0)
            pair_count += 1

    if k == 0:
        n_eff_corr = 0.0
        n_eff_eigen = 0.0
    elif k == 1:
        n_eff_corr = 1.0
        n_eff_eigen = 1.0
    else:
        mean_pos_corr = pos_corr_sum / pair_count
        n_eff_corr = min(max(1.0 + (k - 1) * (1.0 - mean_pos_corr), 1.0), float(k))
        n_eff_eigen = oracle_effective_rank_eigen(corr_flat, k)

    n_eff = n_eff_eigen
    finite_srs = [float(r["sharpe_ann"]) for r in kept_strats if math.isfinite(float(r["sharpe_ann"]))]
    if len(finite_srs) < 2:
        sr_trials_std_ann = 0.0
    else:
        mean_sr = sum(finite_srs) / len(finite_srs)
        var_sr = sum((v - mean_sr) ** 2 for v in finite_srs) / (len(finite_srs) - 1)
        sr_trials_std_ann = math.sqrt(var_sr)

    if k <= 1 or n_eff <= 1.0 + 1e-12:
        n_trials = 1
    else:
        n_trials = max(1, math.ceil(n_eff))

    strat_entries: list[dict[str, Any]] = []
    for rec in kept_strats:
        n_obs = len(rec.get("daily_returns", ()))
        dsr, sr_bench = oracle_deflated_sharpe_from_moments(
            float(rec["sharpe_ann"]),
            n_obs,
            float(rec.get("skewness", 0.0)),
            float(rec.get("excess_kurtosis", 0.0)),
            sr_trials_std_ann,
            n_trials,
            periods_per_year=periods_per_year,
        )
        strat_entries.append(
            {
                "strategy_name": rec["strategy_name"],
                "pipeline_fingerprint": rec["pipeline_fingerprint"],
                "sharpe_ann": float(rec["sharpe_ann"]),
                "cumulative_dsr": dsr,
                "sr_benchmark_ann": sr_bench,
            }
        )

    # 3. Irreversible append-only TestUnseal log (zero dedup, metadata-only schema)
    forbidden_unseal_keys = {"daily_returns", "sharpe_ann", "mean_ic", "nav", "pnl"}
    for u in test_unseals:
        leaked = forbidden_unseal_keys & set(u.keys())
        if leaked:
            raise ValueError(f"TestUnseal record contains forbidden metric keys: {sorted(leaked)}")

    return {
        "factor": {
            "m_cum": len(kept_factors),
            "m_cum_trace": m_cum_trace,
            "dedup_inserted": factor_dedup_flags,
            "bh_q": bh_q,
            "by_q": by_q,
        },
        "strategy": {
            "n_strategies": k,
            "dedup_inserted": strat_dedup_flags,
            "corr_matrix": corr_flat,
            "n_eff": n_eff,
            "n_eff_corr": n_eff_corr,
            "n_eff_eigen": n_eff_eigen,
            "sr_trials_std_ann": sr_trials_std_ann,
            "n_trials": n_trials,
            "entries": strat_entries,
        },
        "test_unseals": {
            "n_test_unseals": len(test_unseals),
        },
    }


# ---------------------------------------------------------------------------
# Family 2: FactorBoard HTTP/1.1 Security Validator, IPv6 & Raw TCP Probes
# ---------------------------------------------------------------------------


def oracle_format_factor_board_url(host: str, port: int) -> str:
    """Normalize IPv6/IPv4 host and format ``http://<host>:<port>/`` without double brackets."""
    trimmed = host.strip()
    if trimmed.startswith("[") and trimmed.endswith("]"):
        bare = trimmed[1:-1]
    else:
        bare = trimmed
    if ":" in bare:
        return f"http://[{bare}]:{port}/"
    return f"http://{bare}:{port}/"


def oracle_compute_allowed_hosts(bare_host: str, bound_ip: str) -> set[str]:
    """Compute the DNS-rebinding ``Host`` allowlist matching ``factor_board::compute_allowed_hosts``."""
    ip_obj = ipaddress.ip_address(bound_ip)
    bare_lower = bare_host.strip().strip("[]").lower()
    if ":" in bare_lower:
        try:
            config_host = f"[{ipaddress.IPv6Address(bare_lower)}]"
        except ValueError:
            config_host = f"[{bare_lower}]"
    else:
        config_host = bare_lower
    bound_ip_host = f"[{ip_obj}]" if ip_obj.version == 6 else str(ip_obj)

    if ip_obj.is_loopback:
        return {"127.0.0.1", "localhost", "[::1]"}
    if ip_obj.is_unspecified:
        return {"127.0.0.1", "localhost", "[::1]", config_host, bound_ip_host}
    return {config_host, bound_ip_host}


def oracle_parse_host_header(raw_value: str) -> tuple[str, int | None]:
    """Parse RFC 9112 ``Host`` header value into ``(normalized_host, optional_port)`` or raise ``ValueError``."""
    trimmed = raw_value.strip(" \t")
    if not trimmed:
        raise ValueError("empty Host header")
    for ch in trimmed:
        code = ord(ch)
        if code <= 0x20 or code == 0x7F or ch in "/@\\":
            raise ValueError(f"illegal character in Host header: {ch!r}")
    if trimmed.startswith("["):
        end = trimmed.find("]")
        if end < 0:
            raise ValueError("unclosed IPv6 bracket in Host header")
        ip_str = trimmed[1:end]
        ip_obj = ipaddress.IPv6Address(ip_str)
        rest = trimmed[end + 1 :]
        if not rest:
            return (f"[{ip_obj}]", None)
        if not rest.startswith(":"):
            raise ValueError("unexpected suffix after IPv6 literal")
        port = _parse_strict_port(rest[1:])
        return (f"[{ip_obj}]", port)
    if ":" in trimmed:
        host_part, port_str = trimmed.split(":", 1)
        if ":" in port_str:
            raise ValueError("multiple colons without IPv6 brackets")
        port: int | None = _parse_strict_port(port_str)
    else:
        host_part = trimmed
        port = None
    if not host_part or not all(ch.isascii() and (ch.isalnum() or ch in ".-") for ch in host_part):
        raise ValueError(f"invalid host characters: {host_part!r}")
    normalized = host_part.removesuffix(".").lower()
    if not normalized:
        raise ValueError("empty normalized host")
    return (normalized, port)


def _parse_strict_port(raw_port: str) -> int:
    if not raw_port or not all("0" <= ch <= "9" for ch in raw_port):
        raise ValueError(f"invalid port: {raw_port!r}")
    val = int(raw_port)
    if not (0 <= val <= 65_535):
        raise ValueError(f"port out of u16 range: {val}")
    return val


def _is_http_token(s: str) -> bool:
    return bool(s) and all(
        ch.isascii() and (ch.isalnum() or ch in _HTTP_TOKEN_EXTRAS) for ch in s
    )


def oracle_validate_http_request_frame(
    raw_bytes: bytes,
    *,
    allowed_hosts: set[str],
    bound_port: int,
    max_request_bytes: int = MAX_REQUEST_BYTES,
) -> dict[str, Any]:
    """Validate a raw HTTP/1.x request frame against FactorBoard framing & DNS-rebinding rules."""
    if not raw_bytes:
        return {"status": 0, "outcome": "empty_close"}
    term = raw_bytes.find(b"\r\n\r\n")
    if term < 0:
        if len(raw_bytes) > max_request_bytes:
            return {"status": 431, "outcome": "header_too_large"}
        return {"status": 400, "outcome": "premature_eof"}
    if term + 4 > max_request_bytes:
        return {"status": 431, "outcome": "header_too_large"}
    try:
        header_str = raw_bytes[:term].decode("utf-8")
    except UnicodeDecodeError:
        return {"status": 400, "outcome": "invalid_utf8"}

    lines = header_str.split("\r\n")
    req_line = lines[0]
    if not req_line or "\r" in req_line or "\n" in req_line:
        return {"status": 400, "outcome": "malformed_request_line"}
    parts = req_line.split(" ")
    if len(parts) != 3:
        return {"status": 400, "outcome": "malformed_request_line"}
    method, target, version = parts
    if not _is_http_token(method):
        return {"status": 400, "outcome": "invalid_method"}
    if not target.startswith("/") or any(ord(c) <= 0x20 or ord(c) == 0x7F for c in target):
        return {"status": 400, "outcome": "invalid_target"}
    if version not in ("HTTP/1.1", "HTTP/1.0"):
        return {"status": 400, "outcome": "unsupported_version"}

    host_raw: str | None = None
    for line in lines[1:]:
        if "\r" in line or "\n" in line or ":" not in line:
            return {"status": 400, "outcome": "malformed_header"}
        name, val = line.split(":", 1)
        if not _is_http_token(name):
            return {"status": 400, "outcome": "invalid_header_name"}
        if name.lower() == "host":
            if host_raw is not None:
                return {"status": 400, "outcome": "duplicate_host"}
            host_raw = val

    if host_raw is None:
        return {"status": 400, "outcome": "missing_host"}
    try:
        norm_host, host_port = oracle_parse_host_header(host_raw)
    except ValueError:
        return {"status": 400, "outcome": "malformed_host"}
    if norm_host not in allowed_hosts:
        return {"status": 403, "outcome": "disallowed_host"}
    if host_port is not None and host_port != bound_port:
        return {"status": 403, "outcome": "disallowed_port"}
    if method not in ("GET", "HEAD"):
        return {"status": 405, "outcome": "method_not_allowed", "allow": "GET, HEAD"}
    return {"status": 200, "outcome": "ok", "is_head": method == "HEAD", "target": target}


def _raw_http_probe(
    host: str,
    port: int,
    payload: bytes,
    *,
    shutdown_wr: bool = False,
    timeout: float = 5.0,
) -> tuple[int, dict[str, str], bytes]:
    with socket.create_connection((host, port), timeout=timeout) as sock:
        sock.settimeout(timeout)
        if payload:
            sock.sendall(payload)
        if shutdown_wr:
            sock.shutdown(socket.SHUT_WR)
        chunks: list[bytes] = []
        while True:
            try:
                data = sock.recv(4096)
            except TimeoutError:
                break
            if not data:
                break
            chunks.append(data)
    raw = b"".join(chunks)
    sep = raw.find(b"\r\n\r\n")
    if sep < 0:
        raise AssertionError(f"server returned non-HTTP response: {raw!r}")
    head_lines = raw[:sep].decode("utf-8", errors="replace").split("\r\n")
    status_parts = head_lines[0].split(" ", 2)
    status_code = int(status_parts[1])
    headers: dict[str, str] = {}
    for line in head_lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            headers[k.strip().lower()] = v.strip()
    return status_code, headers, raw[sep + 4 :]


def oracle_factor_board_http_security_matrix(
    host: str,
    port: int,
    *,
    valid_path: str = "/api/health",
    slowloris_probe: bool = False,
    stop_callback: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Execute raw TCP HTTP/1.1 security probes against a running ``FactorBoardServer``."""
    host_hdr = f"[{host}]:{port}" if ":" in host and not host.startswith("[") else f"{host}:{port}"
    other_port = port + 1 if port < 65_535 else port - 1

    # 1. Valid GET + security headers
    s_ok, h_ok, _ = _raw_http_probe(
        host,
        port,
        f"GET {valid_path} HTTP/1.1\r\nHost: {host_hdr}\r\nConnection: close\r\n\r\n".encode("ascii"),
    )
    assert s_ok == 200, f"expected 200, got {s_ok}"
    assert h_ok.get("x-content-type-options") == "nosniff"
    assert h_ok.get("x-frame-options") == "DENY"
    assert h_ok.get("cache-control") == "no-store"
    assert "content-security-policy" in h_ok

    # 2. Missing Host -> 400
    s_missing, _, _ = _raw_http_probe(
        host, port, f"GET {valid_path} HTTP/1.1\r\n\r\n".encode("ascii")
    )
    assert s_missing == 400

    # 3. Duplicate Host -> 400
    s_dup, _, _ = _raw_http_probe(
        host,
        port,
        f"GET {valid_path} HTTP/1.1\r\nHost: {host_hdr}\r\nHost: {host_hdr}\r\n\r\n".encode("ascii"),
    )
    assert s_dup == 400

    # 4. DNS-rebinding Host + wrong port -> 403
    s_rebind, _, _ = _raw_http_probe(
        host,
        port,
        f"GET {valid_path} HTTP/1.1\r\nHost: evil.example:{port}\r\n\r\n".encode("ascii"),
    )
    assert s_rebind == 403
    s_wrong_port, _, _ = _raw_http_probe(
        host,
        port,
        f"GET {valid_path} HTTP/1.1\r\nHost: 127.0.0.1:{other_port}\r\n\r\n".encode("ascii"),
    )
    assert s_wrong_port == 403

    # 5. Premature EOF -> 400
    s_eof, _, _ = _raw_http_probe(
        host,
        port,
        f"GET {valid_path} HTTP/1.1\r\nHost: {host_hdr}".encode("ascii"),
        shutdown_wr=True,
    )
    assert s_eof == 400

    # 6. Exact 16 KiB boundary: 16_384 succeeds, 16_385 -> 431
    prefix = f"GET {valid_path} HTTP/1.1\r\nHost: {host_hdr}\r\nX-Pad: ".encode("ascii")
    exact_pad = MAX_REQUEST_BYTES - len(prefix) - 4
    s_exact, _, _ = _raw_http_probe(host, port, prefix + (b"a" * exact_pad) + b"\r\n\r\n")
    assert s_exact == 200
    s_over, _, _ = _raw_http_probe(host, port, prefix + (b"a" * (exact_pad + 1)) + b"\r\n\r\n")
    assert s_over == 431

    # 7. Malformed request line (tab delimiter, HTTP/1.9) -> 400
    s_tab, _, _ = _raw_http_probe(
        host, port, f"GET\t{valid_path} HTTP/1.1\r\nHost: {host_hdr}\r\n\r\n".encode("ascii")
    )
    assert s_tab == 400
    s_ver, _, _ = _raw_http_probe(
        host, port, f"GET {valid_path} HTTP/1.9\r\nHost: {host_hdr}\r\n\r\n".encode("ascii")
    )
    assert s_ver == 400

    # 8. Write verbs -> 405 + Allow: GET, HEAD
    s_post, h_post, _ = _raw_http_probe(
        host, port, f"POST {valid_path} HTTP/1.1\r\nHost: {host_hdr}\r\n\r\n".encode("ascii")
    )
    assert s_post == 405
    assert h_post.get("allow") == "GET, HEAD"

    results: dict[str, Any] = {
        "valid_get": s_ok,
        "missing_host": s_missing,
        "duplicate_host": s_dup,
        "dns_rebinding_host": s_rebind,
        "wrong_port_host": s_wrong_port,
        "premature_eof": s_eof,
        "exact_16kib": s_exact,
        "oversize_16kib_plus_1": s_over,
        "tab_request_line": s_tab,
        "unsupported_http_version": s_ver,
        "post_method": s_post,
    }

    if slowloris_probe:
        t0 = time.monotonic()
        with socket.create_connection((host, port), timeout=10.0) as sock:
            sock.settimeout(10.0)
            sock.sendall(f"GET {valid_path} HTTP/1.1\r\n".encode("ascii"))
            time.sleep(0.2)
            sock.sendall(b"X-Slow: a")
            chunks: list[bytes] = []
            while True:
                data = sock.recv(1024)
                if not data:
                    break
                chunks.append(data)
        elapsed = time.monotonic() - t0
        raw_sl = b"".join(chunks)
        assert b"408 Request Timeout" in raw_sl, f"expected 408 Slowloris timeout, got {raw_sl!r}"
        results["slowloris_status"] = 408
        results["slowloris_elapsed_secs"] = elapsed

    if stop_callback is not None:
        # Hold an idle TCP socket open while invoking stop_callback() to verify bounded worker join.
        idle = socket.create_connection((host, port), timeout=5.0)
        try:
            t_stop = time.monotonic()
            stop_callback()
            stop_elapsed = time.monotonic() - t_stop
            results["stop_elapsed_secs"] = stop_elapsed
            assert stop_elapsed < 2.0, f"stop() took too long with idle connection: {stop_elapsed:.3f}s"
        finally:
            idle.close()
        closed_ok = False
        try:
            with socket.create_connection((host, port), timeout=0.5):
                pass
        except OSError:
            closed_ok = True
        assert closed_ok, "listener accepted a connection after stop()"
        results["post_stop_refused"] = True

    return results


# ---------------------------------------------------------------------------
# Family 3: Desensitized ml_bundle Permutation, CS Transforms, Purge & Digest
# ---------------------------------------------------------------------------


def oracle_splitmix64_next(state: int) -> tuple[int, int]:
    """One step of 64-bit SplitMix64 returning ``(output_u64, next_state_u64)``."""
    s = (state + SPLITMIX64_GAMMA) & MASK64
    z = s
    z = ((z ^ (z >> 30)) * SPLITMIX64_MUL1) & MASK64
    z = ((z ^ (z >> 27)) * SPLITMIX64_MUL2) & MASK64
    out = (z ^ (z >> 31)) & MASK64
    return (out, s)


def oracle_splitmix64_permutations(n_assets: int, n_features: int, seed: int) -> tuple[list[int], list[int]]:
    """Generate sequential reverse Fisher-Yates ``(asset_perm, feature_perm)`` from ``SplitMix64(seed)``."""
    state = seed & MASK64
    asset_perm = list(range(n_assets))
    for i in range(n_assets - 1, 0, -1):
        val, state = oracle_splitmix64_next(state)
        j = val % (i + 1)
        asset_perm[i], asset_perm[j] = asset_perm[j], asset_perm[i]
    feature_perm = list(range(n_features))
    for i in range(n_features - 1, 0, -1):
        val, state = oracle_splitmix64_next(state)
        j = val % (i + 1)
        feature_perm[i], feature_perm[j] = feature_perm[j], feature_perm[i]
    assert sorted(asset_perm) == list(range(n_assets)), "asset_perm must be a bijection"
    assert sorted(feature_perm) == list(range(n_features)), "feature_perm must be a bijection"
    return asset_perm, feature_perm


def oracle_cs_transform_row(
    values: Sequence[float],
    valid_mask: Sequence[bool],
    transform: str,
) -> list[float]:
    """Causal cross-sectional row transform matching ``ml_bundle.rs`` & L2 ``alfars-expr::kernels::cs``."""
    n = len(values)
    out = [math.nan] * n
    # Collect finite masked indices, canonicalizing -0.0 -> 0.0.
    finite: list[tuple[float, int]] = []
    for idx in range(n):
        v = float(values[idx])
        if valid_mask[idx] and math.isfinite(v):
            finite.append((0.0 if v == 0.0 else v, idx))
    k = len(finite)
    if k == 0:
        return out
    if k == 1:
        out[finite[0][1]] = 0.0
        return out

    if transform == "cs_zscore":
        mean = sum(v for v, _ in finite) / k
        var = sum((v - mean) ** 2 for v, _ in finite) / (k - 1)
        sd = math.sqrt(var)
        if not math.isfinite(sd) or sd <= 1e-12:
            for _, idx in finite:
                out[idx] = 0.0
        else:
            for v, idx in finite:
                out[idx] = (v - mean) / sd
        return out

    finite.sort(key=lambda pair: (pair[0], pair[1]))
    i = 0
    while i < k:
        j = i + 1
        while j < k and finite[j][0] == finite[i][0]:
            j += 1
        if transform == "cs_rank":
            avg0 = 0.5 * (i + j - 1)
            mapped = -1.0 + 2.0 * (avg0 / (k - 1))
        elif transform == "cs_rank_gauss":
            p = 0.5 * (i + 1 + j) / (k + 1)
            p_clamped = min(max(p, 1e-12), 1.0 - 1e-12)
            mapped = oracle_inv_norm_cdf(p_clamped)
        else:
            raise ValueError(f"unsupported bundle transform: {transform!r}")
        for pos in range(i, j):
            out[finite[pos][1]] = mapped
        i = j
    return out


def oracle_validate_bundle_pit_guards(
    dates: Sequence[str],
    cutoff: str,
    *,
    label_horizon: int | None = None,
    purge_gap: int | None = None,
) -> int:
    """Enforce monotonic cutoff ``max(dates) <= cutoff`` and ``purge_gap >= label_horizon + 1``."""
    if not dates:
        raise ValueError("dates must be non-empty")
    for i in range(1, len(dates)):
        if dates[i] <= dates[i - 1]:
            raise ValueError(f"dates must be strictly increasing at index {i}")
    if max(dates) > cutoff:
        raise PermissionError(f"PIT lookahead: max date {max(dates)} exceeds cutoff {cutoff}")
    if label_horizon is not None:
        required = label_horizon + 1
        eff = required if purge_gap is None else purge_gap
        if eff < required:
            raise PermissionError(
                f"PIT lookahead: purge_gap ({eff}) must be >= label_horizon + 1 ({required})"
            )
        return eff
    return 0 if purge_gap is None else purge_gap


def oracle_encode_npy(shape: tuple[int, ...], descr: str, payload: bytes) -> bytes:
    """Encode a C-contiguous NumPy ``.npy`` v1.0 file with 64-byte-aligned header."""
    shape_str = f"({shape[0]},)" if len(shape) == 1 else "(" + ", ".join(str(d) for d in shape) + ")"
    header_dict = f"{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape_str}, }}"
    header_bytes = header_dict.encode("ascii")
    rem = (10 + len(header_bytes) + 1) % 64
    pad = 0 if rem == 0 else (64 - rem)
    full_header = header_bytes + (b" " * pad) + b"\n"
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(full_header)) + full_header + payload


def oracle_ml_bundle_digest(
    shape: tuple[int, int, int],
    transform: str,
    purge_gap: int,
    feat_bytes: bytes,
    lbl_bytes: bytes | None,
    mask_bytes: bytes,
) -> str:
    """Compute exact 32-char lowercase hex ``bundle_id`` matching ``ml_bundle.rs``."""
    t, n, f = shape
    h = hashlib.sha256()
    h.update(BUNDLE_ID_DOMAIN)
    h.update(struct.pack("<QQQ", t, n, f))
    tf_bytes = transform.encode("utf-8")
    h.update(struct.pack("<Q", len(tf_bytes)))
    h.update(tf_bytes)
    h.update(struct.pack("<Q", purge_gap))
    h.update(struct.pack("<Q", len(feat_bytes)))
    h.update(feat_bytes)
    if lbl_bytes is not None:
        h.update(b"\x01")
        h.update(struct.pack("<Q", len(lbl_bytes)))
        h.update(lbl_bytes)
    else:
        h.update(b"\x00")
    h.update(struct.pack("<Q", len(mask_bytes)))
    h.update(mask_bytes)
    return h.hexdigest()[:32]


def oracle_ml_bundle_desensitize_and_deanonymize(
    features: Sequence[Sequence[Sequence[float]]],
    labels: Sequence[Sequence[float]] | None,
    mask: Sequence[Sequence[bool]] | None,
    dates: Sequence[str],
    codes: Sequence[str],
    feature_names: Sequence[str],
    *,
    cutoff: str,
    purge_gap: int,
    transform: str,
    seed: int,
    label_horizon: int | None = None,
    predictions_permuted: Sequence[Sequence[float]] | None = None,
    bundle_dir: Path | str | None = None,
    key_path: Path | str | None = None,
) -> dict[str, Any]:
    """Full reference forward desensitization, digest, zero-PII/0o600 check, and inverse-scatter restoration."""
    eff_purge = oracle_validate_bundle_pit_guards(
        dates,
        cutoff,
        label_horizon=label_horizon,
        purge_gap=purge_gap,
    )
    if labels is not None and eff_purge == 0:
        raise ValueError("purge_gap must be >= 1 when labels are supplied")

    t = len(dates)
    n = len(codes)
    f = len(feature_names)
    eff_mask = [[True] * n for _ in range(t)] if mask is None else [[bool(c) for c in row] for row in mask]

    # Causal per-date CS transform per feature before permutation.
    transformed: list[list[list[float]]] = [[[math.nan] * f for _ in range(n)] for _ in range(t)]
    for fi in range(f):
        for ti in range(t):
            row_in = [float(features[ti][ni][fi]) for ni in range(n)]
            row_out = oracle_cs_transform_row(row_in, eff_mask[ti], transform)
            for ni in range(n):
                transformed[ti][ni][fi] = row_out[ni]

    asset_perm, feature_perm = oracle_splitmix64_permutations(n, f, seed)

    # Permute features -> f32 little-endian .npy
    feat_f32_flat: list[float] = []
    for ti in range(t):
        for pa in range(n):
            oa = asset_perm[pa]
            for pf in range(f):
                of = feature_perm[pf]
                v = transformed[ti][oa][of]
                feat_f32_flat.append(_f32(v) if math.isfinite(v) else math.nan)
    feat_payload = struct.pack(f"<{len(feat_f32_flat)}f", *feat_f32_flat)
    feat_npy = oracle_encode_npy((t, n, f), "<f4", feat_payload)

    # Permute mask -> bool .npy
    mask_flat: list[bool] = []
    for ti in range(t):
        for pa in range(n):
            mask_flat.append(eff_mask[ti][asset_perm[pa]])
    mask_payload = bytes(1 if b else 0 for b in mask_flat)
    mask_npy = oracle_encode_npy((t, n), "|b1", mask_payload)

    # Permute labels with physical trailing purge_gap erasure -> f32 .npy
    lbl_npy: bytes | None = None
    lbl_permuted: list[list[float]] | None = None
    if labels is not None:
        cutoff_row = max(0, t - eff_purge)
        lbl_permuted = []
        lbl_flat: list[float] = []
        for ti in range(t):
            row_out: list[float] = []
            for pa in range(n):
                oa = asset_perm[pa]
                raw_v = float(labels[ti][oa])
                if ti < cutoff_row and eff_mask[ti][oa] and math.isfinite(raw_v):
                    val = _f32(raw_v)
                else:
                    val = math.nan
                row_out.append(val)
                lbl_flat.append(val)
            lbl_permuted.append(row_out)
        lbl_payload = struct.pack(f"<{len(lbl_flat)}f", *lbl_flat)
        lbl_npy = oracle_encode_npy((t, n), "<f4", lbl_payload)

    bundle_id = oracle_ml_bundle_digest((t, n, f), transform, eff_purge, feat_npy, lbl_npy, mask_npy)

    # Inverse-scatter de-anonymization
    restored: list[list[float]] | None = None
    if predictions_permuted is not None:
        if len(predictions_permuted) != t or any(len(r) != n for r in predictions_permuted):
            raise ValueError("predictions_permuted shape mismatch")
        restored = [[math.nan] * n for _ in range(t)]
        for ti in range(t):
            for pa in range(n):
                restored[ti][asset_perm[pa]] = float(predictions_permuted[ti][pa])

    disk_checks: dict[str, Any] = {}
    if bundle_dir is not None:
        bdir = Path(bundle_dir).resolve()
        manifest_path = bdir / "manifest.json"
        manifest_raw = manifest_path.read_bytes()
        manifest_text = manifest_raw.decode("utf-8")
        # Zero-PII scan across manifest.json and all .npy files
        pii_tokens = [tok for tok in (*dates, *codes, *feature_names, cutoff) if len(tok) >= 4]
        leaked_tokens: list[str] = []
        for member in sorted(bdir.iterdir()):
            if member.is_file():
                blob = member.read_bytes()
                for tok in pii_tokens:
                    if tok.encode("utf-8") in blob:
                        leaked_tokens.append(f"{member.name}:{tok}")
        disk_checks["zero_pii"] = len(leaked_tokens) == 0
        disk_checks["leaked_tokens"] = leaked_tokens
        disk_checks["manifest_json"] = json.loads(manifest_text)
        if key_path is not None:
            kpath = Path(key_path).resolve()
            disk_checks["key_outside_bundle"] = not (kpath == bdir or bdir in kpath.parents)
            if os.name == "posix" and kpath.exists():
                disk_checks["key_mode_octal"] = oct(kpath.stat().st_mode & 0o777)

    return {
        "bundle_id": bundle_id,
        "asset_perm": asset_perm,
        "feature_perm": feature_perm,
        "features_npy": feat_npy,
        "labels_npy": lbl_npy,
        "mask_npy": mask_npy,
        "labels_permuted": lbl_permuted,
        "restored_predictions": restored,
        "disk_checks": disk_checks,
    }


# ---------------------------------------------------------------------------
# Family 4: Budget-Aware Chunk Planning, Canonical Pipeline Hash, Epoch & PIT Truncation
# ---------------------------------------------------------------------------


def oracle_plan_budgeted_factor_chunks(
    candidates_with_fields: Sequence[tuple[str, Sequence[str]]],
    *,
    est_rows: int,
    est_cols: int,
    max_bytes: int,
    batch_size: int | None = None,
) -> dict[str, Any]:
    """Independent reference for ``AlfarsLab::plan_budgeted_factor_chunks`` + ``plan_field_chunks``."""
    est_cells = est_rows * est_cols
    if est_cells > 0:
        bytes_per_field = max(est_cells * 24, 1)
        affordable = (max_bytes // 4) // bytes_per_field
        max_union_fields = max(5, min(64, affordable))
    elif max_bytes >= 8_589_934_592:
        max_union_fields = 5
    else:
        max_union_fields = 3

    default_chunk = 128 if (0 < est_cells <= 1_500_000) else 8
    raw_chunk = default_chunk if batch_size is None else batch_size
    chunk_size = max(1, min(256, raw_chunk))

    tagged: list[tuple[list[str], int, str]] = []
    for orig_idx, (key, raw_fields) in enumerate(candidates_with_fields):
        uniq_fields = sorted(set(raw_fields))
        tagged.append((uniq_fields, orig_idx, key))
    tagged.sort(key=lambda item: (len(item[0]), item[0], item[1]))

    chunks: list[list[str]] = []
    cur_chunk: list[str] = []
    cur_fields: set[str] = set()
    for fields, _, key in tagged:
        if not fields:
            if len(cur_chunk) >= chunk_size:
                chunks.append(cur_chunk)
                cur_chunk = []
                cur_fields = set()
            cur_chunk.append(key)
            continue
        merged = cur_fields | set(fields)
        fits_fields = (not cur_chunk) or (len(merged) <= max_union_fields)
        fits_count = len(cur_chunk) < chunk_size
        if fits_fields and fits_count:
            cur_fields = merged
            cur_chunk.append(key)
        else:
            if cur_chunk:
                chunks.append(cur_chunk)
            cur_chunk = [key]
            cur_fields = set(fields)
    if cur_chunk:
        chunks.append(cur_chunk)

    return {
        "max_union_fields": max_union_fields,
        "chunk_size": chunk_size,
        "chunks": chunks,
    }


def oracle_canonical_json(value: Any, *, indent: int | None = None) -> str:
    """Canonical key-sorted JSON matching ``pipeline.rs::canonical_json_string`` byte-for-byte."""
    return json.dumps(value, sort_keys=True, indent=indent, ensure_ascii=False)


def oracle_pipeline_spec_fingerprint(spec_dict: Mapping[str, Any]) -> str:
    """Compute exact 16-char lowercase hex SHA-256 fingerprint over canonical ``PipelineSpec`` JSON."""
    raw = oracle_canonical_json(spec_dict, indent=None).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def oracle_external_factor_tensor_hash(
    dates: Sequence[str],
    symbols: Sequence[str],
    values: Sequence[Sequence[float]],
) -> str:
    """Compute exact 64-char SHA-256 hash matching ``pipeline::hash_external_factor_tensor``."""
    h = hashlib.sha256()
    h.update(EXTERNAL_TENSOR_DOMAIN)
    h.update(struct.pack("<Q", len(dates)))
    for d in dates:
        db = d.encode("utf-8")
        h.update(struct.pack("<Q", len(db)))
        h.update(db)
    h.update(struct.pack("<Q", len(symbols)))
    for s in symbols:
        sb = s.encode("utf-8")
        h.update(struct.pack("<Q", len(sb)))
        h.update(sb)
    for row in values:
        for v in row:
            vf = float(v)
            if math.isnan(vf):
                bits = CANONICAL_NAN_BITS
            elif vf == 0.0:
                bits = 0
            else:
                bits = struct.unpack("<Q", struct.pack("<d", vf))[0]
            h.update(struct.pack("<Q", bits))
    return h.hexdigest()


@dataclass
class OracleEpochState:
    cutoff: str | None = None
    generation: int | None = None
    pp_acceptance: dict[str, Any] | None = None
    prod_window: tuple[str, str] | None = None
    events: list[str] = field(default_factory=list)


def oracle_epoch_state_machine(actions: Sequence[Mapping[str, Any]]) -> OracleEpochState:
    """Reference state machine for epoch cutoff, monotonic generation stain & P/PP mutual exclusion."""
    st = OracleEpochState()
    for act in actions:
        op = act["op"]
        if op == "set_cutoff":
            st.cutoff = str(act["cutoff"])
            st.generation = 0 if st.generation is None else st.generation + 1
            st.events.append(f"set_cutoff:{st.cutoff}:gen={st.generation}")
        elif op == "accept_pseudo_prod":
            if st.cutoff is None or st.generation is None:
                raise ValueError("cutoff must be set before accept_pseudo_prod")
            st.pp_acceptance = {
                "cutoff": st.cutoff,
                "generation": st.generation,
                "eval_start": str(act["eval_start"]),
                "eval_end": str(act["eval_end"]),
            }
            st.events.append(f"accept_pp:gen={st.generation}:{act['eval_start']}..{act['eval_end']}")
        elif op == "enter_prod":
            if st.pp_acceptance is None:
                raise PermissionError("enter_prod requires prior accept_pseudo_prod")
            if (st.cutoff, st.generation) != (st.pp_acceptance["cutoff"], st.pp_acceptance["generation"]):
                raise PermissionError("cross-generation stain: cutoff/generation changed after accept_pseudo_prod")
            replay_start = str(act["replay_start"])
            replay_end = str(act["replay_end"])
            if replay_start <= st.pp_acceptance["eval_end"]:
                raise PermissionError(
                    f"P/PP mutual exclusion violated: replay_start {replay_start} <= pp_eval_end {st.pp_acceptance['eval_end']}"
                )
            st.prod_window = (replay_start, replay_end)
            st.events.append(f"enter_prod:{replay_start}..{replay_end}")
        else:
            raise ValueError(f"unknown epoch action: {op!r}")
    return st


def oracle_truncate_rows_in_memory(
    rows: Sequence[Mapping[str, Any]],
    *,
    date_col: str,
    symbol_col: str,
    t_star: str,
) -> dict[str, Any]:
    """Reference zero-disk in-memory row truncation and symbol rediscovery strictly ``<= t_star``."""
    kept = [r for r in rows if r.get(date_col) is not None and str(r[date_col]) <= t_star]
    if not kept:
        raise ValueError(f"truncation at {t_star} yielded empty table")
    symbols = sorted({str(r[symbol_col]) for r in kept if r.get(symbol_col) is not None})
    dates = sorted({str(r[date_col]) for r in kept})
    return {
        "rows": kept,
        "dates": dates,
        "symbols": symbols,
        "min_date": dates[0],
        "max_date": dates[-1],
    }


def oracle_truncation_compare(
    full_dates: Sequence[str],
    full_codes: Sequence[str],
    full_values: Sequence[Sequence[float]],
    trunc_dates: Sequence[str],
    trunc_codes: Sequence[str],
    trunc_values: Sequence[Sequence[float]],
    *,
    start_date: str | None = None,
    trunc_date: str,
    tol: float = 0.0,
    check_future_zero: bool = False,
) -> dict[str, Any]:
    """Independent matrix parity check for ``audit_truncation(..., tol=0.0)`` with future-symbol leakage check."""
    full_d_idx = {
        d: i
        for i, d in enumerate(full_dates)
        if d <= trunc_date and (start_date is None or d >= start_date)
    }
    trunc_d_idx = {
        d: i
        for i, d in enumerate(trunc_dates)
        if d <= trunc_date and (start_date is None or d >= start_date)
    }
    common_dates = sorted(full_d_idx.keys() & trunc_d_idx.keys())
    full_c_idx = {c: j for j, c in enumerate(full_codes)}
    trunc_c_idx = {c: j for j, c in enumerate(trunc_codes)}
    common_codes = sorted(full_c_idx.keys() & trunc_c_idx.keys())

    if not common_dates or not common_codes:
        return {
            "passed": False,
            "max_abs_diff": math.inf,
            "nan_mismatch_cells": 0,
            "future_symbol_violations": 0,
            "common_dates": 0,
            "common_codes": 0,
        }

    max_abs_diff = 0.0
    nan_mismatches = 0
    for d in common_dates:
        fi = full_d_idx[d]
        ti = trunc_d_idx[d]
        for c in common_codes:
            a = float(full_values[fi][full_c_idx[c]])
            b = float(trunc_values[ti][trunc_c_idx[c]])
            if math.isnan(a) != math.isnan(b):
                nan_mismatches += 1
                max_abs_diff = math.inf
            elif not math.isnan(a):
                diff = abs(a - b)
                max_abs_diff = max(max_abs_diff, diff)

    future_violations = 0
    if check_future_zero:
        future_only = sorted(full_c_idx.keys() - trunc_c_idx.keys())
        for d in common_dates:
            fi = full_d_idx[d]
            for c in future_only:
                v = float(full_values[fi][full_c_idx[c]])
                if not math.isnan(v) and abs(v) > tol:
                    future_violations += 1
                    max_abs_diff = max(max_abs_diff, abs(v))

    passed = (
        nan_mismatches == 0
        and future_violations == 0
        and math.isfinite(max_abs_diff)
        and max_abs_diff <= tol
    )
    return {
        "passed": passed,
        "max_abs_diff": max_abs_diff,
        "nan_mismatch_cells": nan_mismatches,
        "future_symbol_violations": future_violations,
        "common_dates": len(common_dates),
        "common_codes": len(common_codes),
    }


def oracle_count_universe_mismatches(
    full_dates: Sequence[str],
    full_codes: Sequence[str],
    full_mask: Sequence[Sequence[float]],
    trunc_dates: Sequence[str],
    trunc_codes: Sequence[str],
    trunc_mask: Sequence[Sequence[float]],
    *,
    start_date: str | None = None,
    trunc_date: str,
) -> int:
    """Count universe membership mismatches on ``[start_date, trunc_date]`` including exclusive symbols."""
    full_d = {
        d: i
        for i, d in enumerate(full_dates)
        if d <= trunc_date and (start_date is None or d >= start_date)
    }
    trunc_d = {
        d: i
        for i, d in enumerate(trunc_dates)
        if d <= trunc_date and (start_date is None or d >= start_date)
    }
    mismatches = 0
    missing_dates = len(full_d.keys() ^ trunc_d.keys())
    if missing_dates:
        mismatches += missing_dates * max(len(full_codes), len(trunc_codes), 1)

    full_c = {c: j for j, c in enumerate(full_codes)}
    trunc_c = {c: j for j, c in enumerate(trunc_codes)}
    all_codes = sorted(full_c.keys() | trunc_c.keys())
    for d in sorted(full_d.keys() & trunc_d.keys()):
        fi = full_d[d]
        ti = trunc_d[d]
        for c in all_codes:
            in_full = False
            if c in full_c:
                v = float(full_mask[fi][full_c[c]])
                in_full = math.isfinite(v) and v != 0.0
            in_trunc = False
            if c in trunc_c:
                v = float(trunc_mask[ti][trunc_c[c]])
                in_trunc = math.isfinite(v) and v != 0.0
            if in_full != in_trunc:
                mismatches += 1
    return mismatches
