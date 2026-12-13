"""Independent pure-Python + NumPy reference oracle for Alpha158 / Alpha101 / Alpha191.

Contract:
- Strictly ZERO imports from `alfars`.
- Independent recursive-descent parser and pure-NumPy evaluator covering the full
  expression grammar and every operator used across Microsoft Qlib Alpha158 (158),
  WorldQuant Alpha101 (101), and Guotai Junan Alpha191 (191) factor catalogs.
- Independent end-to-end portfolio & backtest references:
  - `equal_weight_composite` / `rank_average_composite` (matching `BlendSpec`),
  - `solve_qp_weights_oracle` (direct independent `clarabel` Python solver when
    available, with a pure-NumPy ADMM fallback for minimal CI environments),
  - `t1_nav_backtest_oracle` (pure-Python T+1 NAV compounding loop).
"""

from __future__ import annotations

import decimal
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

_EXACT_CTX = decimal.Context(prec=120)

# ---------------------------------------------------------------------------
# 1. Independent Expression Tokenizer & Recursive-Descent Parser
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Tok:
    kind: str  # "NUM", "IDENT", "OP", "LPAREN", "RPAREN", "COMMA", "SEMI", "ASSIGN", "EOF"
    value: str


def _tokenize(src: str) -> list[_Tok]:
    tokens: list[_Tok] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if ch.isspace():
            i += 1
            continue
        if ch == "#":
            while i < n and src[i] != "\n":
                i += 1
            continue
        if ch == "(":
            tokens.append(_Tok("LPAREN", "("))
            i += 1
            continue
        if ch == ")":
            tokens.append(_Tok("RPAREN", ")"))
            i += 1
            continue
        if ch == ",":
            tokens.append(_Tok("COMMA", ","))
            i += 1
            continue
        if ch == ";":
            tokens.append(_Tok("SEMI", ";"))
            i += 1
            continue
        if ch in ("<", ">", "=", "!"):
            if i + 1 < n and src[i + 1] == "=":
                tokens.append(_Tok("OP", src[i : i + 2]))
                i += 2
            elif ch == "=":
                tokens.append(_Tok("ASSIGN", "="))
                i += 1
            elif ch in ("<", ">"):
                tokens.append(_Tok("OP", ch))
                i += 1
            else:
                raise ValueError(f"Unexpected character {ch!r} at pos {i} in {src!r}")
            continue
        if ch in "+-*/^&|~":
            tokens.append(_Tok("OP", ch))
            i += 1
            continue
        if ch.isdigit() or (ch == "." and i + 1 < n and src[i + 1].isdigit()):
            start = i
            # Support frequency-prefixed field names like `1d:close`
            j = i
            while j < n and src[j].isdigit():
                j += 1
            if j < n and src[j].isalpha():
                k = j
                while k < n and (src[k].isalnum() or src[k] == "_"):
                    k += 1
                if k < n and src[k] == ":":
                    m = k + 1
                    while m < n and (src[m].isalnum() or src[m] == "_"):
                        m += 1
                    tokens.append(_Tok("IDENT", src[start:m]))
                    i = m
                    continue
            while i < n and src[i].isdigit():
                i += 1
            if i < n and src[i] == ".":
                i += 1
                while i < n and src[i].isdigit():
                    i += 1
            if i < n and src[i] in ("e", "E"):
                i += 1
                if i < n and src[i] in ("+", "-"):
                    i += 1
                exp_start = i
                while i < n and src[i].isdigit():
                    i += 1
                if i == exp_start:
                    raise ValueError(f"Malformed exponent at pos {start} in {src!r}")
            tokens.append(_Tok("NUM", src[start:i]))
            continue
        if ch.isalpha() or ch == "_":
            start = i
            while i < n and (src[i].isalnum() or src[i] == "_"):
                i += 1
            tokens.append(_Tok("IDENT", src[start:i]))
            continue
        raise ValueError(f"Unexpected character {ch!r} at pos {i} in {src!r}")
    tokens.append(_Tok("EOF", ""))
    return tokens


@dataclass(frozen=True)
class _LitNode:
    value: float


@dataclass(frozen=True)
class _VarNode:
    name: str


@dataclass(frozen=True)
class _UnaryNode:
    op: str
    expr: Any


@dataclass(frozen=True)
class _BinaryNode:
    op: str
    left: Any
    right: Any


@dataclass(frozen=True)
class _CallNode:
    name: str
    args: tuple[Any, ...]


@dataclass(frozen=True)
class _ProgramNode:
    bindings: tuple[tuple[str, Any], ...]
    body: Any


_BIN_PREC: dict[str, tuple[int, bool]] = {
    "|": (1, False),
    "or": (1, False),
    "&": (2, False),
    "and": (2, False),
    "<": (3, False),
    "<=": (3, False),
    ">": (3, False),
    ">=": (3, False),
    "==": (3, False),
    "!=": (3, False),
    "+": (4, False),
    "-": (4, False),
    "*": (5, False),
    "/": (5, False),
    "^": (7, True),
}


class _Parser:
    def __init__(self, tokens: list[_Tok]) -> None:
        self._toks = tokens
        self._pos = 0

    def _peek(self, offset: int = 0) -> _Tok:
        idx = self._pos + offset
        if idx < len(self._toks):
            return self._toks[idx]
        return self._toks[-1]

    def _next(self) -> _Tok:
        tok = self._peek()
        if self._pos + 1 < len(self._toks):
            self._pos += 1
        return tok

    def _expect(self, kind: str) -> _Tok:
        tok = self._next()
        if tok.kind != kind:
            raise ValueError(f"Expected {kind}, got {tok}")
        return tok

    def parse_program(self) -> _ProgramNode:
        bindings: list[tuple[str, Any]] = []
        while True:
            # Optional `let name = expr;` or `name = expr;`
            if (
                self._peek().kind == "IDENT"
                and self._peek().value == "let"
                and self._peek(1).kind == "IDENT"
                and self._peek(2).kind == "ASSIGN"
            ):
                self._next()  # let
                name = self._next().value
                self._expect("ASSIGN")
                rhs = self._parse_expr(0)
                self._expect("SEMI")
                bindings.append((name, rhs))
                continue
            if self._peek().kind == "IDENT" and self._peek(1).kind == "ASSIGN":
                name = self._next().value
                self._expect("ASSIGN")
                rhs = self._parse_expr(0)
                self._expect("SEMI")
                bindings.append((name, rhs))
                continue
            break
        body = self._parse_expr(0)
        if self._peek().kind == "SEMI":
            self._next()
        self._expect("EOF")
        return _ProgramNode(tuple(bindings), body)

    def _peek_binop(self) -> tuple[str, int, bool] | None:
        tok = self._peek()
        if tok.kind == "OP" and tok.value in _BIN_PREC:
            p, r = _BIN_PREC[tok.value]
            return tok.value, p, r
        if tok.kind == "IDENT" and tok.value in ("and", "or"):
            p, r = _BIN_PREC[tok.value]
            return tok.value, p, r
        return None

    def _parse_expr(self, min_prec: int) -> Any:
        left = self._parse_prefix()
        while True:
            info = self._peek_binop()
            if info is None:
                break
            op, prec, right_assoc = info
            if prec < min_prec:
                break
            self._next()
            next_min = prec if right_assoc else prec + 1
            right = self._parse_expr(next_min)
            left = _BinaryNode(op, left, right)
        return left

    def _parse_prefix(self) -> Any:
        tok = self._next()
        if tok.kind == "NUM":
            return _LitNode(float(tok.value))
        if tok.kind == "OP" and tok.value in ("-", "+", "~"):
            operand = self._parse_expr(6)
            if tok.value == "+":
                return operand
            return _UnaryNode(tok.value, operand)
        if tok.kind == "IDENT":
            if tok.value == "not" and self._peek().kind != "LPAREN":
                return _UnaryNode("~", self._parse_expr(6))
            if self._peek().kind == "LPAREN":
                self._next()  # '('
                args: list[Any] = []
                if self._peek().kind != "RPAREN":
                    while True:
                        args.append(self._parse_expr(0))
                        if self._peek().kind == "COMMA":
                            self._next()
                            continue
                        break
                self._expect("RPAREN")
                return _CallNode(tok.value, tuple(args))
            if tok.value in ("nan", "NaN", "null"):
                return _LitNode(float("nan"))
            if tok.value == "true":
                return _LitNode(1.0)
            if tok.value == "false":
                return _LitNode(0.0)
            return _VarNode(tok.value)
        if tok.kind == "LPAREN":
            expr = self._parse_expr(0)
            self._expect("RPAREN")
            return expr
        raise ValueError(f"Unexpected token {tok}")


def parse_expression(src: str) -> _ProgramNode:
    """Parse an expression string into an independent AST."""
    return _Parser(_tokenize(src)).parse_program()


# ---------------------------------------------------------------------------
# 2. Pure-NumPy Reference Operator Kernels (First-Principles)
# ---------------------------------------------------------------------------


def _as_panel(x: Any, shape: tuple[int, int]) -> np.ndarray:
    if isinstance(x, np.ndarray):
        if x.shape != shape:
            raise ValueError(f"Panel shape mismatch: {x.shape} != {shape}")
        return x.astype(np.float64, copy=False)
    return np.full(shape, float(x), dtype=np.float64)


def _const_scalar(node: Any, env: Mapping[str, np.ndarray], shape: tuple[int, int]) -> float | None:
    """Evaluate parameter-position literal expressions (like `5`, `-1`, `0.9`, `0.8`)."""
    if isinstance(node, _LitNode):
        return float(node.value)
    if isinstance(node, _UnaryNode) and node.op == "-":
        v = _const_scalar(node.expr, env, shape)
        return None if v is None else -v
    if isinstance(node, _BinaryNode) and node.op in ("+", "-", "*", "/"):
        lv = _const_scalar(node.left, env, shape)
        rv = _const_scalar(node.right, env, shape)
        if lv is None or rv is None:
            return None
        if node.op == "+":
            return lv + rv
        if node.op == "-":
            return lv - rv
        if node.op == "*":
            return lv * rv
        return float("nan") if rv == 0.0 else lv / rv
    return None


def _const_int(node: Any, env: Mapping[str, np.ndarray], shape: tuple[int, int]) -> int:
    v = _const_scalar(node, env, shape)
    if v is None or not math.isfinite(v):
        raise ValueError(f"Expected finite integer parameter literal, got {node!r}")
    return round(v)


def _const_float(node: Any, env: Mapping[str, np.ndarray], shape: tuple[int, int]) -> float:
    v = _const_scalar(node, env, shape)
    if v is None or not math.isfinite(v):
        raise ValueError(f"Expected finite float parameter literal, got {node!r}")
    return float(v)


def _op_div(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        out = np.where(b == 0.0, np.nan, a / b)
    return np.where(np.isfinite(out), out, np.nan)


def _op_pow(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        use_sqrt = (b == 0.5) & np.isfinite(a) & (a >= 0.0)
        res = np.where(use_sqrt, np.sqrt(np.where(use_sqrt, a, 0.0)), np.power(a, b))
    return np.where(np.isinf(res), np.nan, res)


def _op_signed_power(x: np.ndarray, p: np.ndarray) -> np.ndarray:
    out = np.full_like(x, np.nan, dtype=np.float64)
    fin = np.isfinite(x) & np.isfinite(p)
    if not np.any(fin):
        return out
    xf = x[fin]
    pf = p[fin]
    res = np.full_like(xf, np.nan, dtype=np.float64)
    is_zero = xf == 0.0
    res[is_zero & (pf > 0.0)] = 0.0
    nz = ~is_zero
    if np.any(nz):
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            mag = np.power(np.abs(xf[nz]), pf[nz])
        sgn = np.where(xf[nz] > 0.0, 1.0, -1.0)
        val = sgn * mag
        res[nz] = np.where(np.isfinite(val), val, np.nan)
    out[fin] = res
    return out


def _op_returns(x: np.ndarray, lag: int = 1) -> np.ndarray:
    out = np.full_like(x, np.nan, dtype=np.float64)
    if lag <= 0 or lag >= x.shape[0]:
        return out
    prev = x[:-lag]
    cur = x[lag:]
    ok = np.isfinite(prev) & np.isfinite(cur) & (prev != 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        out[lag:] = np.where(ok, cur / prev - 1.0, np.nan)
    return out


def _op_ts_delay(x: np.ndarray, w: int) -> np.ndarray:
    out = np.full_like(x, np.nan, dtype=np.float64)
    if w == 0:
        return x.copy()
    if w < x.shape[0]:
        out[w:] = x[:-w]
    return out


def _op_ts_delta(x: np.ndarray, w: int) -> np.ndarray:
    out = np.full_like(x, np.nan, dtype=np.float64)
    if w < x.shape[0]:
        out[w:] = x[w:] - x[:-w]
    return out


def _apply_min_samples_unary(out: np.ndarray, x: np.ndarray, w: int, min_samples: int) -> np.ndarray:
    if min_samples <= 1:
        return out
    t_len = x.shape[0]
    fin = np.isfinite(x).astype(np.int64)
    csum = np.cumsum(fin, axis=0)
    counts = csum.copy()
    if w < t_len:
        counts[w:] -= csum[:-w]
    return np.where(counts >= min_samples, out, np.nan)


def _apply_min_samples_bivariate(
    out: np.ndarray, x: np.ndarray, y: np.ndarray, w: int, min_samples: int
) -> np.ndarray:
    if min_samples <= 1:
        return out
    t_len = x.shape[0]
    fin = (np.isfinite(x) & np.isfinite(y)).astype(np.int64)
    csum = np.cumsum(fin, axis=0)
    counts = csum.copy()
    if w < t_len:
        counts[w:] -= csum[:-w]
    return np.where(counts >= min_samples, out, np.nan)


def _op_ts_sum(x: np.ndarray, w: int, min_samples: int = 1) -> np.ndarray:
    t_len, n_cols = x.shape
    out = np.full((t_len, n_cols), np.nan, dtype=np.float64)
    req = max(1, min_samples)
    fsum = math.fsum
    isfinite = math.isfinite
    for j in range(n_cols):
        col = x[:, j].tolist()
        for t in range(t_len):
            vals = [v for v in col[max(0, t - w + 1) : t + 1] if isfinite(v)]
            if len(vals) >= req:
                out[t, j] = fsum(vals)
    return out


def _op_ts_mean(x: np.ndarray, w: int, min_samples: int = 1) -> np.ndarray:
    t_len, n_cols = x.shape
    out = np.full((t_len, n_cols), np.nan, dtype=np.float64)
    req = max(1, min_samples)
    fsum = math.fsum
    isfinite = math.isfinite
    for j in range(n_cols):
        col = x[:, j].tolist()
        for t in range(t_len):
            vals = [v for v in col[max(0, t - w + 1) : t + 1] if isfinite(v)]
            cnt = len(vals)
            if cnt >= req:
                out[t, j] = fsum(vals) / float(cnt)
    return out


def _op_ts_count(x: np.ndarray, w: int, min_samples: int | None = None) -> np.ndarray:
    t_len, n_cols = x.shape
    out = np.empty((t_len, n_cols), dtype=np.float64)
    for t in range(t_len):
        win = x[max(0, t - w + 1) : t + 1]
        out[t] = np.sum(np.isfinite(win), axis=0).astype(np.float64)
    if min_samples is not None:
        out = _apply_min_samples_unary(out, x, w, min_samples)
    return out


def _op_ts_std(x: np.ndarray, w: int, min_samples: int = 2) -> np.ndarray:
    t_len, n_cols = x.shape
    out = np.full((t_len, n_cols), np.nan, dtype=np.float64)
    req = max(2, min_samples)
    for t in range(t_len):
        win = x[max(0, t - w + 1) : t + 1]
        fin = np.isfinite(win)
        cnt = np.sum(fin, axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            mean = np.where(cnt > 0, np.sum(np.where(fin, win, 0.0), axis=0) / cnt, 0.0)
            diff = np.where(fin, win - mean[None, :], 0.0)
            var = np.where(cnt >= req, np.sum(diff * diff, axis=0) / (cnt - 1.0), np.nan)
            out[t] = np.sqrt(np.maximum(var, 0.0))
    return out


def _op_ts_min_max(x: np.ndarray, w: int, *, is_max: bool, min_samples: int = 1) -> np.ndarray:
    t_len, n_cols = x.shape
    out = np.full((t_len, n_cols), np.nan, dtype=np.float64)
    req = max(1, min_samples)
    fill = -np.inf if is_max else np.inf
    for t in range(t_len):
        win = x[max(0, t - w + 1) : t + 1]
        fin = np.isfinite(win)
        cnt = np.sum(fin, axis=0)
        vals = np.where(fin, win, fill)
        agg = np.max(vals, axis=0) if is_max else np.min(vals, axis=0)
        out[t] = np.where(cnt >= req, agg, np.nan)
    return out


def _op_ts_argmax_argmin(
    x: np.ndarray, w: int, *, is_max: bool, min_samples: int = 1
) -> np.ndarray:
    """Offset from current bar `t` (`0..w-1`) with rightmost tie winning."""
    t_len, n_cols = x.shape
    out = np.full((t_len, n_cols), np.nan, dtype=np.float64)
    req = max(1, min_samples)
    for t in range(t_len):
        start = max(0, t - w + 1)
        win = x[start : t + 1]
        m = win.shape[0]
        # Reverse so index 0 is current bar `t`; `np.argmax`/`argmin` picks first occurrence -> rightmost tie!
        rev = win[::-1]
        fin = np.isfinite(rev)
        cnt = np.sum(fin, axis=0)
        if is_max:
            idx = np.argmax(np.where(fin, rev, -np.inf), axis=0)
        else:
            idx = np.argmin(np.where(fin, rev, np.inf), axis=0)
        out[t] = np.where((cnt >= req) & (m > 0), idx.astype(np.float64), np.nan)
    return out


def _op_ts_quantile(x: np.ndarray, w: int, q: float, min_samples: int = 1) -> np.ndarray:
    t_len, n_cols = x.shape
    out = np.full((t_len, n_cols), np.nan, dtype=np.float64)
    req = max(1, min_samples)
    for t in range(t_len):
        win = x[max(0, t - w + 1) : t + 1]
        for j in range(n_cols):
            col = win[:, j]
            vals = col[np.isfinite(col)]
            if vals.size >= req:
                out[t, j] = float(np.quantile(vals, q, method="linear"))
    return out


def _op_ts_rank(x: np.ndarray, w: int, min_samples: int = 1) -> np.ndarray:
    t_len, n_cols = x.shape
    out = np.full((t_len, n_cols), np.nan, dtype=np.float64)
    req = max(1, min_samples)
    for t in range(t_len):
        win = x[max(0, t - w + 1) : t + 1]
        for j in range(n_cols):
            cur = x[t, j]
            if not math.isfinite(cur):
                continue
            col = win[:, j]
            vals = col[np.isfinite(col)]
            n = vals.size
            if n < req:
                continue
            if n == 1:
                out[t, j] = 0.5
                continue
            less = int(np.sum(vals < cur))
            eq = int(np.sum(vals == cur))
            avg_rank_1 = less + 0.5 * (eq + 1)
            out[t, j] = (avg_rank_1 - 1.0) / float(n - 1)
    return out


def _op_ts_decay_linear(x: np.ndarray, w: int, min_samples: int = 1) -> np.ndarray:
    """Exact linear decay weights: local index `j in 0..m-1` has weight `w - (m - 1 - j)`."""
    t_len, n_cols = x.shape
    out = np.full((t_len, n_cols), np.nan, dtype=np.float64)
    req = max(1, min_samples)
    ctx = _EXACT_CTX
    from_f = decimal.Decimal.from_float
    for t in range(t_len):
        win = x[max(0, t - w + 1) : t + 1]
        m = win.shape[0]
        wts_int = [w - (m - 1 - j) for j in range(m)]
        for c in range(n_cols):
            col = win[:, c]
            num = decimal.Decimal(0)
            den = 0
            cnt = 0
            for j in range(m):
                v = float(col[j])
                if math.isfinite(v):
                    wt = wts_int[j]
                    num = ctx.add(num, ctx.multiply(from_f(v), decimal.Decimal(wt)))
                    den += wt
                    cnt += 1
            if cnt >= req and den > 0:
                out[t, c] = float(ctx.divide(num, decimal.Decimal(den)))
    return out


def _op_ts_decay_exp(x: np.ndarray, w: int, decay: float, min_samples: int = 1) -> np.ndarray:
    """Exponential decay weights `decay^k` for lag `k = 0..min(t, w-1)`."""
    if not (math.isfinite(decay) and 0.0 < decay <= 1.0):
        raise ValueError(f"ts_decay_exp decay must be in (0, 1], got {decay}")
    t_len, n_cols = x.shape
    out = np.full((t_len, n_cols), np.nan, dtype=np.float64)
    req = max(1, min_samples)
    powers = decay ** np.arange(w, dtype=np.float64)
    for t in range(t_len):
        win = x[max(0, t - w + 1) : t + 1]
        m = win.shape[0]
        # win[m-1] is lag 0 (weight 1.0), win[0] is lag m-1 (weight decay^(m-1))
        wts = powers[:m][::-1, None]
        fin = np.isfinite(win)
        cnt = np.sum(fin, axis=0)
        num = np.sum(np.where(fin, win * wts, 0.0), axis=0)
        den = np.sum(np.where(fin, wts, 0.0), axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[t] = np.where((cnt >= req) & (den > 0.0), num / den, np.nan)
    return out


def _op_ts_product(x: np.ndarray, w: int, min_samples: int = 1) -> np.ndarray:
    t_len, n_cols = x.shape
    out = np.full((t_len, n_cols), np.nan, dtype=np.float64)
    req = max(1, min_samples)
    for t in range(t_len):
        win = x[max(0, t - w + 1) : t + 1]
        fin = np.isfinite(win)
        cnt = np.sum(fin, axis=0)
        prod = np.prod(np.where(fin, win, 1.0), axis=0)
        out[t] = np.where((cnt >= req) & np.isfinite(prod), prod, np.nan)
    return out


def _op_ts_cumprod(x: np.ndarray) -> np.ndarray:
    t_len, n_cols = x.shape
    out = np.full((t_len, n_cols), np.nan, dtype=np.float64)
    acc = np.ones(n_cols, dtype=np.float64)
    for t in range(t_len):
        row = x[t]
        fin = np.isfinite(row)
        acc = np.where(fin, acc * row, acc)
        out[t] = np.where(fin & np.isfinite(acc), acc, np.nan)
    return out


def _op_cumsum(x: np.ndarray) -> np.ndarray:
    t_len, n_cols = x.shape
    out = np.full((t_len, n_cols), np.nan, dtype=np.float64)
    acc = np.zeros(n_cols, dtype=np.float64)
    for t in range(t_len):
        row = x[t]
        fin = np.isfinite(row)
        acc = np.where(fin, acc + row, acc)
        out[t] = np.where(fin, acc, np.nan)
    return out


def _op_sma(x: np.ndarray, w: int, m: float = 1.0, min_samples: int = 1) -> np.ndarray:
    alpha = float(m) / float(w)
    t_len, n_cols = x.shape
    out = np.full((t_len, n_cols), np.nan, dtype=np.float64)
    state = np.full(n_cols, np.nan, dtype=np.float64)
    seen = np.zeros(n_cols, dtype=np.int64)
    for t in range(t_len):
        row = x[t]
        fin = np.isfinite(row)
        seen = np.where(fin, seen + 1, seen)
        has_state = np.isfinite(state)
        next_state = np.where(
            fin,
            np.where(has_state, alpha * row + (1.0 - alpha) * state, row),
            state,
        )
        state = next_state
        out[t] = np.where(fin & (seen >= min_samples), state, np.nan)
    return out


def _op_ema(x: np.ndarray, span: int, min_samples: int = 1) -> np.ndarray:
    return _op_sma(x, span + 1, 2.0, min_samples=min_samples)


def _exact_window_cov_or_corr_1d(xs: np.ndarray, ys: np.ndarray, *, is_corr: bool) -> float:
    """High-precision 50-digit Decimal covariance/correlation matching exact real arithmetic."""
    n = xs.size
    if n < 2:
        return float("nan")
    if is_corr and n == 2:
        dx = float(xs[1]) - float(xs[0])
        dy = float(ys[1]) - float(ys[0])
        if dx == 0.0 or dy == 0.0:
            return float("nan")
        return 1.0 if (dx > 0.0) == (dy > 0.0) else -1.0

    ctx = _EXACT_CTX
    from_f = decimal.Decimal.from_float
    sx = decimal.Decimal(0)
    sy = decimal.Decimal(0)
    sxx = decimal.Decimal(0)
    syy = decimal.Decimal(0)
    sxy = decimal.Decimal(0)
    for xv, yv in zip(xs.tolist(), ys.tolist(), strict=True):
        dx_d = from_f(xv)
        dy_d = from_f(yv)
        sx = ctx.add(sx, dx_d)
        sy = ctx.add(sy, dy_d)
        sxy = ctx.add(sxy, ctx.multiply(dx_d, dy_d))
        if is_corr:
            sxx = ctx.add(sxx, ctx.multiply(dx_d, dx_d))
            syy = ctx.add(syy, ctx.multiply(dy_d, dy_d))
    nd = decimal.Decimal(n)
    cross = ctx.subtract(ctx.multiply(nd, sxy), ctx.multiply(sx, sy))
    if not is_corr:
        denom = decimal.Decimal(n * (n - 1))
        return float(ctx.divide(cross, denom))
    disp_x = ctx.subtract(ctx.multiply(nd, sxx), ctx.multiply(sx, sx))
    disp_y = ctx.subtract(ctx.multiply(nd, syy), ctx.multiply(sy, sy))
    if disp_x <= 0 or disp_y <= 0:
        return float("nan")
    prod = ctx.multiply(disp_x, disp_y)
    r = float(ctx.divide(cross, ctx.sqrt(prod)))
    if not math.isfinite(r):
        return float("nan")
    return float(max(-1.0, min(1.0, r)))


def _op_ts_corr_cov(
    x: np.ndarray, y: np.ndarray, w: int, *, is_corr: bool, min_samples: int = 2
) -> np.ndarray:
    t_len, n_cols = x.shape
    out = np.full((t_len, n_cols), np.nan, dtype=np.float64)
    req = max(2, min_samples)
    for t in range(t_len):
        wx = x[max(0, t - w + 1) : t + 1]
        wy = y[max(0, t - w + 1) : t + 1]
        ok = np.isfinite(wx) & np.isfinite(wy)
        cnt = np.sum(ok, axis=0)
        for j in range(n_cols):
            if cnt[j] < req:
                continue
            mask = ok[:, j]
            out[t, j] = _exact_window_cov_or_corr_1d(wx[mask, j], wy[mask, j], is_corr=is_corr)
    return out


def _op_ts_regression_univariate(
    x: np.ndarray, w: int, kind: Literal["slope", "rsquare", "resi"], min_samples: int = 2
) -> np.ndarray:
    t_len, n_cols = x.shape
    out = np.full((t_len, n_cols), np.nan, dtype=np.float64)
    req = max(2, min_samples)
    for t in range(t_len):
        win = x[max(0, t - w + 1) : t + 1]
        m = win.shape[0]
        idx = np.arange(m, dtype=np.float64)[:, None]
        fin = np.isfinite(win)
        cnt = np.sum(fin, axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            mt = np.where(cnt > 0, np.sum(np.where(fin, idx, 0.0), axis=0) / cnt, 0.0)
            my = np.where(cnt > 0, np.sum(np.where(fin, win, 0.0), axis=0) / cnt, 0.0)
            dt = np.where(fin, idx - mt[None, :], 0.0)
            dy = np.where(fin, win - my[None, :], 0.0)
            stt = np.sum(dt * dt, axis=0)
            sty = np.sum(dt * dy, axis=0)
            valid = (cnt >= req) & (stt > 0.0)
            if kind == "slope":
                out[t] = np.where(valid, sty / stt, np.nan)
            elif kind == "rsquare":
                syy = np.sum(dy * dy, axis=0)
                ok_r2 = valid & (syy > 0.0)
                out[t] = np.where(ok_r2, np.clip((sty * sty) / (stt * syy), 0.0, 1.0), np.nan)
            else:
                cur = x[t]
                slope = np.where(valid, sty / stt, np.nan)
                pred = my + slope * (float(m - 1) - mt)
                out[t] = np.where(valid & np.isfinite(cur), cur - pred, np.nan)
    return out


def _exact_bivariate_resi_1d(ys: np.ndarray, xs: np.ndarray, yt: float, xt: float) -> float:
    """High-precision 50-digit Decimal OLS residual `yt - (alpha + beta * xt)`."""
    n = ys.size
    if n < 2:
        return float("nan")
    ctx = _EXACT_CTX
    from_f = decimal.Decimal.from_float
    if n == 2:
        dx = float(xs[1]) - float(xs[0])
        return float("nan") if dx == 0.0 else 0.0
    sx = decimal.Decimal(0)
    sy = decimal.Decimal(0)
    sxx = decimal.Decimal(0)
    sxy = decimal.Decimal(0)
    for yv, xv in zip(ys.tolist(), xs.tolist(), strict=True):
        xd = from_f(xv)
        yd = from_f(yv)
        sx = ctx.add(sx, xd)
        sy = ctx.add(sy, yd)
        sxx = ctx.add(sxx, ctx.multiply(xd, xd))
        sxy = ctx.add(sxy, ctx.multiply(xd, yd))
    nd = decimal.Decimal(n)
    disp_x = ctx.subtract(ctx.multiply(nd, sxx), ctx.multiply(sx, sx))
    if disp_x <= 0:
        return float("nan")
    cross = ctx.subtract(ctx.multiply(nd, sxy), ctx.multiply(sx, sy))
    # Exact residual: yt - mean_y - (cross / disp_x) * (xt - mean_x)
    # = (n * disp_x * yt - disp_x * sy - cross * (n * xt - sx)) / (n * disp_x)
    xd_t = from_f(xt)
    yd_t = from_f(yt)
    centered_xt = ctx.subtract(ctx.multiply(nd, xd_t), sx)
    num = ctx.subtract(
        ctx.subtract(ctx.multiply(ctx.multiply(nd, disp_x), yd_t), ctx.multiply(disp_x, sy)),
        ctx.multiply(cross, centered_xt),
    )
    den = ctx.multiply(nd, disp_x)
    res = float(ctx.divide(num, den))
    return res if math.isfinite(res) else float("nan")


def _op_ts_bivariate_ols(
    y: np.ndarray,
    x: np.ndarray,
    w: int,
    kind: Literal["beta", "resi", "rsquare"],
    min_samples: int = 2,
) -> np.ndarray:
    t_len, n_cols = y.shape
    out = np.full((t_len, n_cols), np.nan, dtype=np.float64)
    req = max(2, min_samples)
    for t in range(t_len):
        wy = y[max(0, t - w + 1) : t + 1]
        wx = x[max(0, t - w + 1) : t + 1]
        ok = np.isfinite(wy) & np.isfinite(wx)
        cnt = np.sum(ok, axis=0)
        if kind == "resi":
            for j in range(n_cols):
                if cnt[j] < req:
                    continue
                yt = float(y[t, j])
                xt = float(x[t, j])
                if not (math.isfinite(yt) and math.isfinite(xt)):
                    continue
                mask = ok[:, j]
                out[t, j] = _exact_bivariate_resi_1d(wy[mask, j], wx[mask, j], yt, xt)
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            mx = np.where(cnt > 0, np.sum(np.where(ok, wx, 0.0), axis=0) / cnt, 0.0)
            my = np.where(cnt > 0, np.sum(np.where(ok, wy, 0.0), axis=0) / cnt, 0.0)
            dx = np.where(ok, wx - mx[None, :], 0.0)
            dy = np.where(ok, wy - my[None, :], 0.0)
            sxx = np.sum(dx * dx, axis=0)
            sxy = np.sum(dx * dy, axis=0)
            if kind == "beta":
                valid = (cnt >= req) & (sxx > 1e-18)
                out[t] = np.where(valid, sxy / sxx, np.nan)
            else:
                syy = np.sum(dy * dy, axis=0)
                valid = (cnt >= req) & (sxx > 1e-30) & (syy > 1e-30)
                out[t] = np.where(valid, np.clip((sxy * sxy) / (sxx * syy), 0.0, 1.0), np.nan)
    return out


def _op_ts_cond_agg(
    val: np.ndarray,
    cond: np.ndarray,
    w: int,
    kind: Literal["sum", "count", "mean"],
    min_samples: int | None = None,
) -> np.ndarray:
    t_len, n_cols = val.shape
    out = np.full((t_len, n_cols), np.nan, dtype=np.float64)
    if kind == "count":
        req = 0 if min_samples is None else min_samples
    else:
        req = 1 if min_samples is None else max(1, min_samples)
    for t in range(t_len):
        wv = val[max(0, t - w + 1) : t + 1]
        wc = cond[max(0, t - w + 1) : t + 1]
        matched = np.isfinite(wc) & (wc != 0.0) & np.isfinite(wv)
        cnt = np.sum(matched, axis=0)
        if kind == "count":
            out[t] = np.where(cnt >= req, cnt.astype(np.float64), np.nan)
        elif kind == "sum":
            s = np.sum(np.where(matched, wv, 0.0), axis=0)
            out[t] = np.where(cnt >= req, s, np.nan)
        else:
            s = np.sum(np.where(matched, wv, 0.0), axis=0)
            with np.errstate(divide="ignore", invalid="ignore"):
                out[t] = np.where(cnt >= req, s / cnt, np.nan)
    return out


def _average_ranks_1d(vals: np.ndarray) -> np.ndarray:
    n = vals.size
    if n == 0:
        return np.empty(0, dtype=np.float64)
    order = np.argsort(vals, kind="mergesort")
    sv = vals[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sv[j] == sv[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * ((i + 1) + j)
        i = j
    return ranks


def _op_cs_rank(x: np.ndarray, *, pct: bool) -> np.ndarray:
    t_len, n_cols = x.shape
    out = np.full((t_len, n_cols), np.nan, dtype=np.float64)
    for t in range(t_len):
        row = x[t]
        fin = np.isfinite(row)
        n = int(np.sum(fin))
        if n == 0:
            continue
        if n == 1:
            out[t, fin] = 1.0 if pct else 0.5
            continue
        r1 = _average_ranks_1d(row[fin])
        out[t, fin] = r1 / float(n) if pct else (r1 - 1.0) / float(n - 1)
    return out


def _op_cs_zscore(x: np.ndarray) -> np.ndarray:
    t_len, n_cols = x.shape
    out = np.full((t_len, n_cols), np.nan, dtype=np.float64)
    for t in range(t_len):
        row = x[t]
        fin = np.isfinite(row)
        n = int(np.sum(fin))
        if n < 2:
            continue
        vals = row[fin]
        mu = float(np.mean(vals))
        sd = float(np.std(vals, ddof=1))
        if sd > 0.0 and math.isfinite(sd):
            out[t, fin] = (vals - mu) / sd
    return out


def _op_cs_demean(x: np.ndarray) -> np.ndarray:
    t_len, n_cols = x.shape
    out = np.full((t_len, n_cols), np.nan, dtype=np.float64)
    for t in range(t_len):
        row = x[t]
        fin = np.isfinite(row)
        if np.any(fin):
            out[t, fin] = row[fin] - float(np.mean(row[fin]))
    return out


def _op_cs_agg_broadcast(
    x: np.ndarray, kind: Literal["sum", "mean", "min", "max", "median", "std"], ddof: int = 1
) -> np.ndarray:
    t_len, n_cols = x.shape
    out = np.full((t_len, n_cols), np.nan, dtype=np.float64)
    for t in range(t_len):
        row = x[t]
        vals = row[np.isfinite(row)]
        n = vals.size
        if n == 0:
            continue
        if kind == "sum":
            out[t, :] = float(np.sum(vals))
        elif kind == "mean":
            out[t, :] = float(np.mean(vals))
        elif kind == "min":
            out[t, :] = float(np.min(vals))
        elif kind == "max":
            out[t, :] = float(np.max(vals))
        elif kind == "median":
            out[t, :] = float(np.median(vals))
        else:
            if n > ddof:
                out[t, :] = float(np.std(vals, ddof=ddof))
    return out


def _op_group_mean_or_demean(x: np.ndarray, key: np.ndarray, *, demean: bool) -> np.ndarray:
    t_len, n_cols = x.shape
    out = np.full((t_len, n_cols), np.nan, dtype=np.float64)
    for t in range(t_len):
        xr = x[t]
        kr = key[t]
        fin_k = np.isfinite(kr)
        if not np.any(fin_k):
            continue
        # Exact f64 key equality (-0.0 == +0.0)
        keys_norm = np.where(kr == 0.0, 0.0, kr)
        unique_keys = np.unique(keys_norm[fin_k])
        for gk in unique_keys:
            members = fin_k & (keys_norm == gk)
            fin_x = members & np.isfinite(xr)
            if not np.any(fin_x):
                continue
            mu = float(np.mean(xr[fin_x]))
            if demean:
                out[t, fin_x] = xr[fin_x] - mu
            else:
                out[t, members] = mu
    return out


# ---------------------------------------------------------------------------
# 3. Expression Evaluator Entry Point
# ---------------------------------------------------------------------------


def _eval_node(node: Any, env: dict[str, np.ndarray], shape: tuple[int, int]) -> np.ndarray:
    if isinstance(node, _LitNode):
        return np.full(shape, node.value, dtype=np.float64)
    if isinstance(node, _VarNode):
        key = node.name
        if key not in env and ":" in key:
            bare = key.split(":", 1)[1]
            if bare in env:
                return env[bare]
        if key not in env:
            raise KeyError(f"Unknown field or binding {key!r} (available: {sorted(env)})")
        return env[key]
    if isinstance(node, _UnaryNode):
        v = _eval_node(node.expr, env, shape)
        if node.op == "-":
            return -v
        if node.op == "~":
            return np.where(v == 0.0, 1.0, 0.0)
        raise ValueError(f"Unknown unary operator {node.op!r}")
    if isinstance(node, _BinaryNode):
        lhs = _eval_node(node.left, env, shape)
        rhs = _eval_node(node.right, env, shape)
        op = node.op
        if op == "+":
            return lhs + rhs
        if op == "-":
            return lhs - rhs
        if op == "*":
            return lhs * rhs
        if op == "/":
            return _op_div(lhs, rhs)
        if op == "^":
            return _op_pow(lhs, rhs)
        if op == ">":
            return np.where(lhs > rhs, 1.0, 0.0)
        if op == ">=":
            return np.where(lhs >= rhs, 1.0, 0.0)
        if op == "<":
            return np.where(lhs < rhs, 1.0, 0.0)
        if op == "<=":
            return np.where(lhs <= rhs, 1.0, 0.0)
        if op == "==":
            return np.where(lhs == rhs, 1.0, 0.0)
        if op == "!=":
            return np.where(lhs != rhs, 1.0, 0.0)
        if op in ("&", "and"):
            return np.where((lhs != 0.0) & (rhs != 0.0), 1.0, 0.0)
        if op in ("|", "or"):
            return np.where((lhs != 0.0) | (rhs != 0.0), 1.0, 0.0)
        raise ValueError(f"Unknown binary operator {op!r}")
    if isinstance(node, _CallNode):
        return _eval_call(node.name, node.args, env, shape)
    raise ValueError(f"Unsupported AST node {node!r}")


def _eval_call(
    name: str, args: tuple[Any, ...], env: dict[str, np.ndarray], shape: tuple[int, int]
) -> np.ndarray:
    # Elementwise arithmetic / math / logic
    if name == "abs":
        return np.abs(_eval_node(args[0], env, shape))
    if name == "neg":
        return -_eval_node(args[0], env, shape)
    if name == "sign":
        x = _eval_node(args[0], env, shape)
        return np.where(np.isnan(x), np.nan, np.where(x == 0.0, 0.0, np.sign(x)))
    if name == "log":
        x = _eval_node(args[0], env, shape)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(np.isfinite(x) & (x > 0.0), np.log(np.where(x > 0.0, x, 1.0)), np.nan)
    if name == "log10":
        x = _eval_node(args[0], env, shape)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(
                np.isfinite(x) & (x > 0.0), np.log10(np.where(x > 0.0, x, 1.0)), np.nan
            )
    if name == "sqrt":
        x = _eval_node(args[0], env, shape)
        with np.errstate(invalid="ignore"):
            return np.where(np.isfinite(x) & (x >= 0.0), np.sqrt(np.maximum(x, 0.0)), np.nan)
    if name == "exp":
        x = _eval_node(args[0], env, shape)
        with np.errstate(over="ignore", invalid="ignore"):
            res = np.exp(np.where(np.isfinite(x), x, np.nan))
        return np.where(np.isfinite(res), res, np.nan)
    if name == "isnan":
        return np.where(np.isnan(_eval_node(args[0], env, shape)), 1.0, 0.0)
    if name == "isfinite":
        return np.where(np.isfinite(_eval_node(args[0], env, shape)), 1.0, 0.0)
    if name == "not":
        return np.where(_eval_node(args[0], env, shape) == 0.0, 1.0, 0.0)
    if name == "add":
        return _eval_node(args[0], env, shape) + _eval_node(args[1], env, shape)
    if name == "sub":
        return _eval_node(args[0], env, shape) - _eval_node(args[1], env, shape)
    if name == "mul":
        return _eval_node(args[0], env, shape) * _eval_node(args[1], env, shape)
    if name == "div":
        return _op_div(_eval_node(args[0], env, shape), _eval_node(args[1], env, shape))
    if name in ("pow", "power"):
        return _op_pow(_eval_node(args[0], env, shape), _eval_node(args[1], env, shape))
    if name == "signed_power":
        return _op_signed_power(_eval_node(args[0], env, shape), _eval_node(args[1], env, shape))
    if name == "min":
        a = _eval_node(args[0], env, shape)
        b = _eval_node(args[1], env, shape)
        return np.where(np.isnan(a) | np.isnan(b), np.nan, np.minimum(a, b))
    if name == "max":
        a = _eval_node(args[0], env, shape)
        b = _eval_node(args[1], env, shape)
        return np.where(np.isnan(a) | np.isnan(b), np.nan, np.maximum(a, b))
    if name == "clip":
        x = _eval_node(args[0], env, shape)
        lo = _eval_node(args[1], env, shape)
        hi = _eval_node(args[2], env, shape)
        return np.where(
            np.isnan(x) | np.isnan(lo) | np.isnan(hi), np.nan, np.minimum(np.maximum(x, lo), hi)
        )
    if name in ("where", "if"):
        cond = _eval_node(args[0], env, shape)
        a = _eval_node(args[1], env, shape)
        b = _eval_node(args[2], env, shape)
        return np.where(np.isfinite(cond) & (cond != 0.0), a, b)
    if name in ("fill_nan", "coalesce"):
        x = _eval_node(args[0], env, shape)
        fb = _eval_node(args[1], env, shape)
        return np.where(np.isfinite(x), x, fb)
    if name in ("gt", "ge", "lt", "le", "eq", "ne", "and", "or"):
        op_map = {
            "gt": ">",
            "ge": ">=",
            "lt": "<",
            "le": "<=",
            "eq": "==",
            "ne": "!=",
            "and": "&",
            "or": "|",
        }
        return _eval_node(_BinaryNode(op_map[name], args[0], args[1]), env, shape)
    if name in ("gt3", "ge3", "lt3", "le3", "eq3", "ne3"):
        a = _eval_node(args[0], env, shape)
        b = _eval_node(args[1], env, shape)
        fin = np.isfinite(a) & np.isfinite(b)
        if name == "gt3":
            cmp = a > b
        elif name == "ge3":
            cmp = a >= b
        elif name == "lt3":
            cmp = a < b
        elif name == "le3":
            cmp = a <= b
        elif name == "eq3":
            cmp = a == b
        else:
            cmp = a != b
        return np.where(fin, cmp.astype(np.float64), np.nan)

    # Time-series operators
    if name == "returns":
        x = _eval_node(args[0], env, shape)
        lag = _const_int(args[1], env, shape) if len(args) > 1 else 1
        return _op_returns(x, lag)
    if name in ("ts_delay", "delay"):
        return _op_ts_delay(_eval_node(args[0], env, shape), _const_int(args[1], env, shape))
    if name == "ts_delta":
        return _op_ts_delta(_eval_node(args[0], env, shape), _const_int(args[1], env, shape))
    if name == "ts_sum":
        mp = _const_int(args[2], env, shape) if len(args) > 2 else 1
        return _op_ts_sum(_eval_node(args[0], env, shape), _const_int(args[1], env, shape), mp)
    if name == "ts_mean":
        mp = _const_int(args[2], env, shape) if len(args) > 2 else 1
        return _op_ts_mean(_eval_node(args[0], env, shape), _const_int(args[1], env, shape), mp)
    if name == "ts_count":
        mp = _const_int(args[2], env, shape) if len(args) > 2 else None
        return _op_ts_count(_eval_node(args[0], env, shape), _const_int(args[1], env, shape), mp)
    if name == "ts_std":
        mp = _const_int(args[2], env, shape) if len(args) > 2 else 2
        return _op_ts_std(_eval_node(args[0], env, shape), _const_int(args[1], env, shape), mp)
    if name == "ts_max":
        mp = _const_int(args[2], env, shape) if len(args) > 2 else 1
        return _op_ts_min_max(
            _eval_node(args[0], env, shape), _const_int(args[1], env, shape), is_max=True, min_samples=mp
        )
    if name == "ts_min":
        mp = _const_int(args[2], env, shape) if len(args) > 2 else 1
        return _op_ts_min_max(
            _eval_node(args[0], env, shape),
            _const_int(args[1], env, shape),
            is_max=False,
            min_samples=mp,
        )
    if name in ("ts_argmax", "highday"):
        mp = _const_int(args[2], env, shape) if len(args) > 2 else 1
        return _op_ts_argmax_argmin(
            _eval_node(args[0], env, shape), _const_int(args[1], env, shape), is_max=True, min_samples=mp
        )
    if name in ("ts_argmin", "lowday"):
        mp = _const_int(args[2], env, shape) if len(args) > 2 else 1
        return _op_ts_argmax_argmin(
            _eval_node(args[0], env, shape),
            _const_int(args[1], env, shape),
            is_max=False,
            min_samples=mp,
        )
    if name == "ts_quantile":
        mp = _const_int(args[3], env, shape) if len(args) > 3 else 1
        return _op_ts_quantile(
            _eval_node(args[0], env, shape),
            _const_int(args[1], env, shape),
            _const_float(args[2], env, shape),
            min_samples=mp,
        )
    if name == "ts_median":
        mp = _const_int(args[2], env, shape) if len(args) > 2 else 1
        return _op_ts_quantile(
            _eval_node(args[0], env, shape), _const_int(args[1], env, shape), 0.5, min_samples=mp
        )
    if name == "ts_rank":
        mp = _const_int(args[2], env, shape) if len(args) > 2 else 1
        return _op_ts_rank(_eval_node(args[0], env, shape), _const_int(args[1], env, shape), mp)
    if name in ("ts_decay_linear", "ts_wma"):
        mp = _const_int(args[2], env, shape) if len(args) > 2 else 1
        return _op_ts_decay_linear(
            _eval_node(args[0], env, shape), _const_int(args[1], env, shape), min_samples=mp
        )
    if name == "ts_decay_exp":
        mp = _const_int(args[3], env, shape) if len(args) > 3 else 1
        return _op_ts_decay_exp(
            _eval_node(args[0], env, shape),
            _const_int(args[1], env, shape),
            _const_float(args[2], env, shape),
            min_samples=mp,
        )
    if name == "ts_product":
        mp = _const_int(args[2], env, shape) if len(args) > 2 else 1
        return _op_ts_product(_eval_node(args[0], env, shape), _const_int(args[1], env, shape), mp)
    if name in ("ts_cumprod", "cumprod"):
        return _op_ts_cumprod(_eval_node(args[0], env, shape))
    if name in ("cumsum", "ts_cumsum"):
        return _op_cumsum(_eval_node(args[0], env, shape))
    if name in ("sma", "ts_sma"):
        w = _const_int(args[1], env, shape)
        m = _const_float(args[2], env, shape) if len(args) > 2 else 1.0
        mp = _const_int(args[3], env, shape) if len(args) > 3 else 1
        return _op_sma(_eval_node(args[0], env, shape), w, m, min_samples=mp)
    if name in ("ema", "ts_ema"):
        span = _const_int(args[1], env, shape)
        mp = _const_int(args[2], env, shape) if len(args) > 2 else 1
        return _op_ema(_eval_node(args[0], env, shape), span, min_samples=mp)
    if name in ("ts_corr", "ts_correlation"):
        mp = _const_int(args[3], env, shape) if len(args) > 3 else 2
        return _op_ts_corr_cov(
            _eval_node(args[0], env, shape),
            _eval_node(args[1], env, shape),
            _const_int(args[2], env, shape),
            is_corr=True,
            min_samples=mp,
        )
    if name in ("ts_cov", "ts_covariance"):
        mp = _const_int(args[3], env, shape) if len(args) > 3 else 2
        return _op_ts_corr_cov(
            _eval_node(args[0], env, shape),
            _eval_node(args[1], env, shape),
            _const_int(args[2], env, shape),
            is_corr=False,
            min_samples=mp,
        )
    if name == "ts_slope":
        mp = _const_int(args[2], env, shape) if len(args) > 2 else 2
        return _op_ts_regression_univariate(
            _eval_node(args[0], env, shape), _const_int(args[1], env, shape), "slope", mp
        )
    if name == "ts_resi":
        mp = _const_int(args[2], env, shape) if len(args) > 2 else 2
        return _op_ts_regression_univariate(
            _eval_node(args[0], env, shape), _const_int(args[1], env, shape), "resi", mp
        )
    if name == "ts_rsquare":
        is_biv = len(args) == 4 or (
            len(args) == 3 and _const_scalar(args[1], env, shape) is None
        )
        if is_biv:
            mp = _const_int(args[3], env, shape) if len(args) > 3 else 2
            return _op_ts_bivariate_ols(
                _eval_node(args[0], env, shape),
                _eval_node(args[1], env, shape),
                _const_int(args[2], env, shape),
                "rsquare",
                mp,
            )
        mp = _const_int(args[2], env, shape) if len(args) > 2 else 2
        return _op_ts_regression_univariate(
            _eval_node(args[0], env, shape), _const_int(args[1], env, shape), "rsquare", mp
        )
    if name == "ts_regbeta":
        mp = _const_int(args[3], env, shape) if len(args) > 3 else 2
        return _op_ts_bivariate_ols(
            _eval_node(args[0], env, shape),
            _eval_node(args[1], env, shape),
            _const_int(args[2], env, shape),
            "beta",
            mp,
        )
    if name == "ts_regresi":
        mp = _const_int(args[3], env, shape) if len(args) > 3 else 2
        return _op_ts_bivariate_ols(
            _eval_node(args[0], env, shape),
            _eval_node(args[1], env, shape),
            _const_int(args[2], env, shape),
            "resi",
            mp,
        )
    if name == "ts_cond_sum":
        mp = _const_int(args[3], env, shape) if len(args) > 3 else None
        return _op_ts_cond_agg(
            _eval_node(args[0], env, shape),
            _eval_node(args[1], env, shape),
            _const_int(args[2], env, shape),
            "sum",
            mp,
        )
    if name == "ts_cond_count":
        mp = _const_int(args[3], env, shape) if len(args) > 3 else None
        return _op_ts_cond_agg(
            _eval_node(args[0], env, shape),
            _eval_node(args[1], env, shape),
            _const_int(args[2], env, shape),
            "count",
            mp,
        )
    if name == "ts_cond_mean":
        mp = _const_int(args[3], env, shape) if len(args) > 3 else None
        return _op_ts_cond_agg(
            _eval_node(args[0], env, shape),
            _eval_node(args[1], env, shape),
            _const_int(args[2], env, shape),
            "mean",
            mp,
        )

    # Cross-sectional & grouped operators
    if name in ("cs_rank_pct",):
        return _op_cs_rank(_eval_node(args[0], env, shape), pct=True)
    if name in ("cs_rank", "rank"):
        return _op_cs_rank(_eval_node(args[0], env, shape), pct=False)
    if name in ("cs_zscore", "zscore"):
        return _op_cs_zscore(_eval_node(args[0], env, shape))
    if name == "cs_demean":
        return _op_cs_demean(_eval_node(args[0], env, shape))
    if name == "cs_sum":
        return _op_cs_agg_broadcast(_eval_node(args[0], env, shape), "sum")
    if name == "cs_mean":
        return _op_cs_agg_broadcast(_eval_node(args[0], env, shape), "mean")
    if name == "cs_min":
        return _op_cs_agg_broadcast(_eval_node(args[0], env, shape), "min")
    if name == "cs_max":
        return _op_cs_agg_broadcast(_eval_node(args[0], env, shape), "max")
    if name == "cs_median":
        return _op_cs_agg_broadcast(_eval_node(args[0], env, shape), "median")
    if name == "cs_std":
        ddof = _const_int(args[1], env, shape) if len(args) > 1 else 1
        return _op_cs_agg_broadcast(_eval_node(args[0], env, shape), "std", ddof=ddof)
    if name in ("group_neutralize", "group_demean"):
        return _op_group_mean_or_demean(
            _eval_node(args[0], env, shape), _eval_node(args[1], env, shape), demean=True
        )
    if name == "group_mean":
        return _op_group_mean_or_demean(
            _eval_node(args[0], env, shape), _eval_node(args[1], env, shape), demean=False
        )

    raise ValueError(f"Unsupported oracle operator {name!r}")


def evaluate_expr(expr: str, fields: Mapping[str, np.ndarray]) -> np.ndarray:
    """Evaluate a factor expression purely in NumPy over `(T, N)` float64 field panels."""
    if not fields:
        raise ValueError("fields mapping must be non-empty")
    first = next(iter(fields.values()))
    shape = (int(first.shape[0]), int(first.shape[1]))
    env: dict[str, np.ndarray] = {k: _as_panel(v, shape) for k, v in fields.items()}
    prog = parse_expression(expr)
    for var_name, rhs in prog.bindings:
        env[var_name] = _eval_node(rhs, env, shape)
    out = _eval_node(prog.body, env, shape)
    return np.where(np.isfinite(out), out, np.nan)


# ---------------------------------------------------------------------------
# 4. Independent Composite Blending, Clarabel QP Optimizer & T+1 NAV Backtest
# ---------------------------------------------------------------------------


def _transform_cs_blend_row(row: np.ndarray, transform: str) -> np.ndarray:
    out = np.asarray(row, dtype=np.float64).copy()
    if transform == "none":
        return out
    fin = np.isfinite(out)
    m = int(np.sum(fin))
    if m == 0:
        return out
    if m == 1:
        out[fin] = np.nan if transform == "cs_rank" else 0.0
        return out
    vals = out[fin]
    if transform == "cs_rank":
        r0 = _average_ranks_1d(vals) - 1.0
        out[fin] = r0 / float(m - 1) - 0.5
        return out
    if transform == "cs_zscore":
        mu = float(np.mean(vals))
        sd = float(np.std(vals, ddof=1))
        floor = 1e-12 * max(abs(mu), 1.0)
        out[fin] = 0.0 if (not math.isfinite(sd) or sd <= floor) else (vals - mu) / sd
        return out
    raise ValueError(f"Unsupported blend transform {transform!r}")


def equal_weight_composite(
    factors: Mapping[str, np.ndarray] | Sequence[np.ndarray],
    *,
    method: Literal["equal_weight", "rank_average", "zscore_average"] = "equal_weight",
    missing_policy: Literal["renormalize", "zero", "drop"] = "renormalize",
    weights: Sequence[float] | None = None,
) -> np.ndarray:
    """Independent pure-NumPy composite blending matching `BlendSpec`."""
    panels = list(factors.values()) if isinstance(factors, Mapping) else list(factors)
    k = len(panels)
    if k == 0:
        raise ValueError("factors must be non-empty")
    raw = [np.asarray(p, dtype=np.float64) for p in panels]
    t_len, n_assets = raw[0].shape
    w = (
        np.full(k, 1.0 / k, dtype=np.float64)
        if weights is None
        else np.asarray(weights, dtype=np.float64)
    )
    tf = {
        "equal_weight": "none",
        "rank_average": "cs_rank",
        "zscore_average": "cs_zscore",
    }[method]
    stacked = np.full((k, t_len, n_assets), np.nan, dtype=np.float64)
    for idx in range(k):
        for t in range(t_len):
            stacked[idx, t] = _transform_cs_blend_row(raw[idx][t], tf)

    out = np.full((t_len, n_assets), np.nan, dtype=np.float64)
    w_abs_sum = float(np.sum(np.abs(w)))
    for t in range(t_len):
        for a in range(n_assets):
            vals = stacked[:, t, a]
            fin = np.isfinite(vals)
            if not np.any(fin):
                continue
            if missing_policy == "drop":
                if np.all(fin) and w_abs_sum > 1e-12:
                    out[t, a] = float(np.dot(w, vals) / w_abs_sum)
            elif missing_policy == "zero":
                if w_abs_sum > 1e-12:
                    out[t, a] = float(np.dot(w, np.where(fin, vals, 0.0)) / w_abs_sum)
            elif missing_policy == "renormalize":
                den = float(np.sum(np.abs(w[fin])))
                if den > 1e-12:
                    out[t, a] = float(np.dot(w[fin], vals[fin]) / den)
            else:
                raise ValueError(f"Unsupported missing_policy {missing_policy!r}")
    return out


def _transform_book_alpha(raw_row: np.ndarray, eligible: np.ndarray, transform: str) -> np.ndarray:
    n = raw_row.size
    out = np.full(n, -3.0 if transform == "zscore_clip" else 0.0, dtype=np.float64)
    ok = eligible & np.isfinite(raw_row)
    if not np.any(ok):
        return out
    vals = raw_row[ok]
    if transform == "none":
        out[ok] = vals
    elif transform in ("zscore", "zscore_clip"):
        mu = float(np.mean(vals))
        sd = float(np.sqrt(np.mean((vals - mu) ** 2))) + 1e-8
        z = (vals - mu) / sd
        out[ok] = np.clip(z, -3.0, 3.0) if transform == "zscore_clip" else z
    elif transform == "rank":
        m = vals.size
        if m == 1:
            out[ok] = 0.0
        else:
            r0 = _average_ranks_1d(vals) - 1.0
            out[ok] = r0 / float(m - 1) - 0.5
    else:
        raise ValueError(f"Unsupported alpha_transform {transform!r}")
    return out


def _project_box_simplex(v: np.ndarray, lb: np.ndarray, ub: np.ndarray, target_sum: float) -> np.ndarray:
    """Exact Euclidean projection onto `{w : sum(w) = target_sum, lb <= w <= ub}`."""
    bps = np.unique(np.concatenate([v - ub, v - lb]))
    sums = np.array([float(np.sum(np.clip(v - tau, lb, ub))) for tau in bps])
    idx = int(np.searchsorted(-sums, -target_sum, side="left"))
    if idx == 0:
        tau = float(bps[0])
    elif idx >= bps.size:
        tau = float(bps[-1])
    else:
        t0, t1 = float(bps[idx - 1]), float(bps[idx])
        s0, s1 = float(sums[idx - 1]), float(sums[idx])
        tau = 0.5 * (t0 + t1) if abs(s0 - s1) <= 1e-15 else t0 + (target_sum - s0) * (t1 - t0) / (s1 - s0)
    return np.clip(v - tau, lb, ub)


def _solve_single_qp_section_clarabel(
    alpha: np.ndarray,
    h_prev: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    *,
    q_mat: np.ndarray,
    turnover_l1: float,
    turnover_l2: float,
    target_sum: float,
    solver_tol: float,
) -> np.ndarray | None:
    """Solve single-date QP directly via independent `clarabel` Python package if installed."""
    try:
        import clarabel
        from scipy import sparse
    except ImportError:
        return None

    n = alpha.size
    q_eff = 0.5 * (q_mat + q_mat.T) + turnover_l2 * np.eye(n, dtype=np.float64)
    q_vec = -alpha - turnover_l2 * h_prev

    if turnover_l1 > 0.0:
        # Decision variables z = [w (n), u (n)], with u >= |w - h_prev|
        p_csc = sparse.csc_matrix(
            sparse.block_diag([sparse.csc_matrix(q_eff), sparse.csc_matrix((n, n))], format="csc")
        )
        c_vec = np.concatenate([q_vec, np.full(n, turnover_l1, dtype=np.float64)])
        eye_n = sparse.eye(n, format="csc")
        zero_n = sparse.csc_matrix((n, n))
        eq_row = sparse.hstack([sparse.csc_matrix(np.ones((1, n))), sparse.csc_matrix((1, n))])
        # w <= ub, -w <= -lb, w - u <= h_prev, -w - u <= -h_prev
        a_csc = sparse.vstack(
            [
                eq_row,
                sparse.hstack([eye_n, zero_n]),
                sparse.hstack([-eye_n, zero_n]),
                sparse.hstack([eye_n, -eye_n]),
                sparse.hstack([-eye_n, -eye_n]),
            ],
            format="csc",
        )
        b_vec = np.concatenate(
            [
                np.array([target_sum], dtype=np.float64),
                ub,
                -lb,
                h_prev,
                -h_prev,
            ]
        )
        cones = [clarabel.ZeroConeT(1), clarabel.NonnegativeConeT(4 * n)]
    else:
        p_csc = sparse.csc_matrix(q_eff)
        c_vec = q_vec
        eye_n = sparse.eye(n, format="csc")
        a_csc = sparse.vstack(
            [sparse.csc_matrix(np.ones((1, n))), eye_n, -eye_n],
            format="csc",
        )
        b_vec = np.concatenate([np.array([target_sum], dtype=np.float64), ub, -lb])
        cones = [clarabel.ZeroConeT(1), clarabel.NonnegativeConeT(2 * n)]

    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.tol_gap_abs = solver_tol
    settings.tol_gap_rel = solver_tol
    settings.tol_feas = solver_tol
    settings.max_iter = 500
    solver = clarabel.DefaultSolver(p_csc, c_vec, a_csc, b_vec, cones, settings)
    sol = solver.solve()
    return np.asarray(sol.x[:n], dtype=np.float64)


def _solve_single_qp_section_admm(
    alpha: np.ndarray,
    h_prev: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    *,
    q_mat: np.ndarray,
    turnover_l1: float,
    turnover_l2: float,
    target_sum: float,
    tol: float = 1e-11,
    max_iter: int = 8000,
) -> np.ndarray:
    """Pure-NumPy ADMM fallback solver for `min 0.5 w^T Q w + q^T w + lam ||w - h_prev||_1`."""
    n = alpha.size
    q_eff = 0.5 * (q_mat + q_mat.T) + turnover_l2 * np.eye(n, dtype=np.float64)
    q_vec = -alpha - turnover_l2 * h_prev

    if turnover_l1 <= 0.0:
        # Pure-NumPy FISTA on smooth QP over capped simplex
        eig_max = float(np.max(np.linalg.eigvalsh(q_eff)))
        step = 1.0 / max(eig_max, 1e-12)
        w = _project_box_simplex(h_prev.copy(), lb, ub, target_sum)
        y = w.copy()
        t_k = 1.0
        for _ in range(max_iter):
            grad = q_eff @ y + q_vec
            w_next = _project_box_simplex(y - step * grad, lb, ub, target_sum)
            if float(np.max(np.abs(w_next - w))) <= tol:
                return w_next
            t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_k * t_k))
            y = w_next + ((t_k - 1.0) / t_next) * (w_next - w)
            w = w_next
            t_k = t_next
        return w

    # 3-block consensus ADMM: w (smooth quadratic), z1 (box-simplex), z2 (L1 prox around h_prev)
    eig_max = float(np.max(np.linalg.eigvalsh(q_eff)))
    rho = max(eig_max, 1.0)
    lhs = q_eff + 2.0 * rho * np.eye(n, dtype=np.float64)
    chol = np.linalg.cholesky(lhs)
    z1 = _project_box_simplex(h_prev.copy(), lb, ub, target_sum)
    z2 = z1.copy()
    u1 = np.zeros(n, dtype=np.float64)
    u2 = np.zeros(n, dtype=np.float64)
    thresh = turnover_l1 / rho
    for _ in range(max_iter):
        rhs = -q_vec + rho * (z1 - u1) + rho * (z2 - u2)
        y_tmp = np.linalg.solve(chol, rhs)
        w = np.linalg.solve(chol.T, y_tmp)
        z1_new = _project_box_simplex(w + u1, lb, ub, target_sum)
        diff = (w + u2) - h_prev
        z2_new = h_prev + np.sign(diff) * np.maximum(np.abs(diff) - thresh, 0.0)
        u1 += w - z1_new
        u2 += w - z2_new
        r_norm = max(float(np.max(np.abs(w - z1_new))), float(np.max(np.abs(w - z2_new))))
        s_norm = rho * max(float(np.max(np.abs(z1_new - z1))), float(np.max(np.abs(z2_new - z2))))
        z1, z2 = z1_new, z2_new
        if r_norm <= tol and s_norm <= tol:
            break
    return z1


def _drift_weights_causal_oracle(
    h_prev: np.ndarray, prev_ret_row: np.ndarray | None, mode: str
) -> np.ndarray:
    if prev_ret_row is None or mode != "long_only":
        return h_prev.copy()
    r_eff = np.where(np.isfinite(prev_ret_row), prev_ret_row, 0.0)
    denom = 1.0 + float(np.dot(h_prev, r_eff))
    if not math.isfinite(denom) or denom <= 1e-6:
        return h_prev.copy()
    return h_prev * (1.0 + r_eff) / denom


def solve_qp_weights_oracle(
    signal: np.ndarray,
    *,
    mode: Literal["long_only"] = "long_only",
    max_weight: float = 0.25,
    min_weight: float = 0.0,
    rebalance_every: int = 1,
    turnover_l1: float = 0.0,
    turnover_l2: float = 0.0,
    regularization_l2: float = 1e-4,
    alpha_transform: Literal["none", "zscore", "zscore_clip", "rank"] = "none",
    target_sum: float = 1.0,
    covariance: np.ndarray | None = None,
    risk_aversion: float = 1.0,
    close_prices: np.ndarray | None = None,
    solver_tol: float = 1e-10,
) -> tuple[np.ndarray, str]:
    """Independent multi-date QP weight trajectory matching `BookSpec(solver='qp')`.

    Returns `(weights_TN, backend_name)` where `backend_name` is `"clarabel"` when
    independent Python `clarabel` was used, or `"numpy_admm"` in minimal CI without `clarabel`.
    """
    sig = np.asarray(signal, dtype=np.float64)
    t_len, n_assets = sig.shape
    weights = np.zeros((t_len, n_assets), dtype=np.float64)

    rets: np.ndarray | None = None
    if close_prices is not None:
        cp = np.asarray(close_prices, dtype=np.float64)
        rets = _op_returns(cp, 1)

    anchor_idx: int | None = None
    if rebalance_every > 1:
        for t in range(t_len):
            if np.any(np.isfinite(sig[t])):
                anchor_idx = t
                break
        if anchor_idx is None:
            anchor_idx = 0

    h_prev = np.zeros(n_assets, dtype=np.float64)
    backend = "clarabel"

    for t in range(t_len):
        is_reb = rebalance_every <= 1 or (
            anchor_idx is not None and abs(t - anchor_idx) % rebalance_every == 0
        )
        if not is_reb:
            prev_r = rets[t - 1] if (rets is not None and t > 0) else None
            w_t = _drift_weights_causal_oracle(h_prev, prev_r, mode) if t > 0 else h_prev.copy()
            weights[t] = w_t
            h_prev = w_t
            continue

        row = sig[t]
        elig = np.isfinite(row)
        act_idx = np.flatnonzero(elig)
        if act_idx.size == 0:
            weights[t] = 0.0
            h_prev = np.zeros(n_assets, dtype=np.float64)
            continue

        alpha_full = _transform_book_alpha(row, elig, alpha_transform)
        alpha_act = alpha_full[act_idx]
        hp_act = h_prev[act_idx]
        m = act_idx.size
        lb_act = np.full(m, min_weight, dtype=np.float64)
        ub_act = np.full(m, max_weight, dtype=np.float64)

        if covariance is None:
            sigma_act = np.zeros((m, m), dtype=np.float64)
        elif covariance.ndim == 2:
            sigma_act = covariance[np.ix_(act_idx, act_idx)]
        else:
            sigma_act = covariance[t][np.ix_(act_idx, act_idx)]

        q_mat = risk_aversion * sigma_act + regularization_l2 * np.eye(m, dtype=np.float64)
        w_act = _solve_single_qp_section_clarabel(
            alpha_act,
            hp_act,
            lb_act,
            ub_act,
            q_mat=q_mat,
            turnover_l1=turnover_l1,
            turnover_l2=turnover_l2,
            target_sum=target_sum,
            solver_tol=solver_tol,
        )
        if w_act is None:
            backend = "numpy_admm"
            w_act = _solve_single_qp_section_admm(
                alpha_act,
                hp_act,
                lb_act,
                ub_act,
                q_mat=q_mat,
                turnover_l1=turnover_l1,
                turnover_l2=turnover_l2,
                target_sum=target_sum,
            )

        w_t = np.zeros(n_assets, dtype=np.float64)
        w_t[act_idx] = w_act
        weights[t] = w_t
        h_prev = w_t

    return weights, backend


def t1_nav_backtest_oracle(
    weights: np.ndarray,
    exec_prices: np.ndarray,
    close_prices: np.ndarray,
    *,
    buy_fee: float = 0.0005,
    sell_fee: float = 0.0015,
    buy_slippage: float = 0.001,
    sell_slippage: float = 0.001,
    capital: float = 1.0,
    nav_mode: Literal["compound", "additive"] = "compound",
) -> dict[str, np.ndarray]:
    """Independent pure-Python T+1 NAV compounding loop matching `ExecutionSpec(tier='t1')`."""
    w = np.asarray(weights, dtype=np.float64)
    x = np.asarray(exec_prices, dtype=np.float64)
    c = np.asarray(close_prices, dtype=np.float64)
    if w.ndim != 2 or x.shape != w.shape or c.shape != w.shape:
        raise ValueError("weights, exec_prices, and close_prices must have matching 2D shape")

    n_dates, n_assets = w.shape
    ret = np.zeros(n_dates, dtype=np.float64)
    nav = np.empty(n_dates, dtype=np.float64)
    turnover = np.zeros(n_dates, dtype=np.float64)

    effective = np.zeros(n_assets, dtype=np.float64)
    last_close: list[float | None] = [None] * n_assets
    buy_rate = float(buy_fee) + float(buy_slippage)
    sell_rate = float(sell_fee) + float(sell_slippage)
    cur_nav = float(capital)
    cum_ret = 0.0

    for t in range(n_dates):
        day_r = 0.0
        day_to = 0.0
        for i in range(n_assets):
            target = float(w[t, i])
            holding = float(effective[i])
            dw = target - holding
            exec_px = float(x[t, i])
            exec_ok = math.isfinite(exec_px) and exec_px > 0.0
            if dw != 0.0 and not exec_ok:
                continue
            close_px = float(c[t, i])
            close_ok = math.isfinite(close_px) and close_px > 0.0
            if holding != 0.0 and last_close[i] is not None:
                day_r += holding * (close_px / last_close[i] - 1.0)
            if dw != 0.0:
                day_r += dw * (close_px / exec_px - 1.0)
                day_r -= max(dw, 0.0) * buy_rate + max(-dw, 0.0) * sell_rate
                day_to += abs(dw)
            if close_ok:
                last_close[i] = close_px
            effective[i] = target

        ret[t] = day_r
        turnover[t] = day_to
        if nav_mode == "compound":
            cur_nav = cur_nav * (1.0 + day_r)
            nav[t] = cur_nav
        else:
            cum_ret += day_r
            nav[t] = float(capital) * (1.0 + cum_ret)

    return {"returns": ret, "nav": nav, "turnover": turnover}
