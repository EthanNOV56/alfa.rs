"""Independent stdlib-only recursive-descent core-grammar oracle for ``alfars-expr``.

Imports strictly Python stdlib ONLY (``collections.abc``, ``dataclasses``, ``math``, ``re``,
``typing``; verified hermetically under a ``sys.meta_path`` import blocker in CI). Structurally
independent of Rust ``alfars-expr``'s explicit-stack Pratt worklist parser.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

# --- Core grammar tables ---

MAX_MINE_EXPR_DEPTH: int = 6
VALID_FREQUENCIES = frozenset({"1m", "5m", "15m", "30m", "1h", "8h", "1d", "1w", "1mn", "1q"})
RESERVED_BINDING_NAMES = frozenset({"align", "group_by", "vec", "if", "not", "true", "false"}) | (
    frozenset({"null", "nan", "NaN", "in_universe"})
)
LABEL_ONLY_OPS = frozenset({"fwd_ret", "fwd_ret_c2c"})
ELEMENTWISE_BINARY_OPS = frozenset({"add", "sub", "mul", "div", "pow", "min", "max"}) | frozenset(
    {"gt", "ge", "lt", "le", "eq", "ne", "and", "or"}
)
ELEMENTWISE_UNARY_OPS = frozenset({"neg", "abs", "sign", "log", "log10", "exp", "sqrt", "not"})

# Left-associative binary precedence levels (lowest -> highest); unary (-, ~, not) < right-assoc ^.
_BIN_LEVELS: tuple[frozenset[tuple[str, str]], ...] = (
    frozenset({("OP", "|"), ("IDENT", "or")}),
    frozenset({("OP", "&"), ("IDENT", "and")}),
    frozenset(
        {("OP", s) for s in (">", ">=", "<", "<=", "==", "!=")}
        | {("IDENT", w) for w in ("gt", "ge", "lt", "le", "eq", "ne")}
    ),
    frozenset({("OP", "+"), ("OP", "-")}),
    frozenset({("OP", "*"), ("OP", "/")}),
)

_A1 = {
    "+": "add",
    "-": "sub",
    "*": "mul",
    "/": "div",
    "^": "pow",
    "&": "and",
    "|": "or",
    "~": "not",
}
_A2 = {">": "gt", ">=": "ge", "<": "lt", "<=": "le", "==": "eq", "!=": "ne", "pow1": "power"}
_A3 = {"ts_abs": "abs", "ts_log": "log", "ts_less": "min", "ts_greater": "max", "clamp": "clip"}
_A4 = {"delay": "ts_delay", "highday": "ts_argmax", "lowday": "ts_argmin", "ts_sma": "sma"}
_A5 = {"ts_corr": "ts_correlation", "ts_covariance": "ts_cov", "ts_ema": "ema", "ts_ffill": "ffill"}
_A6 = {"is_nan": "isnan", "is_finite": "isfinite", "cumprod": "ts_cumprod", "cummax": "ts_cummax"}
_A7 = {"cummin": "ts_cummin", "rank": "cs_rank", "zscore": "cs_zscore", "winsor": "cs_winsor"}
_A8 = {"cap_neu": "cs_cap_neu", "if_else": "where"}
OPERATOR_ALIASES: dict[str, str] = {**_A1, **_A2, **_A3, **_A4, **_A5, **_A6, **_A7, **_A8}

# Core operator schema: canonical_op -> (min_args, max_args, {param_idx: domain}).
OpSchema = tuple[int, int, dict[int, str]]
_U1 = ("isnan", "isfinite", "cs_rank", "cs_zscore", "cs_demean", "cs_scale")
_U2 = ("ts_cumprod", "ts_cummax", "ts_cummin")
_TS_W = ("ts_mean", "ts_sum", "ts_std", "ts_max", "ts_min", "ts_argmax", "ts_argmin")
CORE_OPERATOR_SCHEMAS: dict[str, OpSchema] = {
    **dict.fromkeys(ELEMENTWISE_BINARY_OPS, (2, 2, {})),
    **dict.fromkeys(ELEMENTWISE_UNARY_OPS, (1, 1, {})),
    **dict.fromkeys((*_U1, *_U2), (1, 1, {})),
    **dict.fromkeys(("power", "cs_cap_neu"), (2, 2, {})),
    **dict.fromkeys(("where", "clip"), (3, 3, {})),
    **dict.fromkeys(_TS_W, (2, 3, {1: "pos_int", 2: "pos_int"})),
    **dict.fromkeys(("ts_delay", "ts_delta"), (2, 2, {1: "pos_int"})),
    **dict.fromkeys(("ts_correlation", "ts_cov"), (3, 4, {2: "pos_int", 3: "pos_int"})),
    "ts_quantile": (3, 4, {1: "pos_int", 2: "unit_closed", 3: "pos_int"}),
    "sma": (2, 4, {1: "pos_int", 2: "finite", 3: "pos_int"}),
    "ema": (2, 3, {1: "pos_int", 2: "pos_int"}),
    "ffill": (1, 2, {1: "pos_int"}),
    "cs_winsor": (1, 2, {1: "nonneg"}),
}

Token = tuple[str, str]  # (kind, value)


class OracleParseError(ValueError):
    """Typed parse or static validation error raised by the independent oracle."""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind


@dataclass(frozen=True)
class AstNode:
    kind: str  # Literal | Column | VarRef | Unary | Binary | Call | Conditional | Let
    value: Any = None
    children: tuple[AstNode, ...] = ()
    unparen_not: bool = False

    def depth(self) -> int:
        return 1 if not self.children else 1 + max(c.depth() for c in self.children)

    def node_count(self) -> int:
        return 1 + sum(c.node_count() for c in self.children)


# --- Independent lexer ---

_TOKEN_RE = re.compile(
    r"(?P<WS>[ \t\r]+)|(?P<COMMENT>#[^\n]*)|(?P<NEWLINE>\n)"
    r"|(?P<LPAREN>\()|(?P<RPAREN>\))|(?P<COMMA>,)|(?P<SEMI>;)"
    r"|(?P<OP>[=><!]=|[+\-*/^&|~><!])|(?P<ASSIGN>=)"
    r"|(?P<FIELD>[0-9]+(?:\.[0-9]*)?(?:[eE][+-]?[0-9]+)?[A-Za-z]+:[A-Za-z_][A-Za-z0-9_]*)"
    r"|(?P<NUM>[0-9]+(?:\.[0-9]*)?(?:[eE][+-]?[0-9]+)?(?![A-Za-z]))"
    r"|(?P<IDENT>[A-Za-z_][A-Za-z0-9_]*)"
)


def lex_expr(source: str) -> list[Token]:
    """Tokenize ``alfars-expr`` DSL source with exact newline-continuation rules."""
    if not isinstance(source, str):
        raise OracleParseError("lex_error", "source must be a str")
    tokens: list[Token] = []
    pos, n, paren_depth = 0, len(source), 0
    while pos < n:
        match = _TOKEN_RE.match(source, pos)
        if match is None:
            raise OracleParseError("lex_error", f"unexpected token near {source[pos : pos + 16]!r}")
        kind, value, pos = str(match.lastgroup), match.group(), match.end()
        if kind in ("WS", "COMMENT"):
            continue
        if kind == "NEWLINE":
            prev_k = tokens[-1][0] if tokens else None
            if paren_depth > 0 or prev_k in ("OP", "ASSIGN"):
                continue
            if prev_k not in (None, "NEWLINE", "SEMI"):
                j = pos
                while j < n and source[j] in (" ", "\t", "\r"):
                    j += 1
                if j < n and (
                    source[j] in ("+", "*", "/", "^", "&", "|")
                    or (source[j] == "-" and j + 1 < n and source[j + 1] in (" ", "\t"))
                ):
                    continue
            tokens.append(("NEWLINE", "\n"))
            continue
        if kind == "LPAREN":
            paren_depth += 1
        elif kind == "RPAREN":
            paren_depth = max(0, paren_depth - 1)
        tokens.append((kind, value))
    tokens.append(("EOF", ""))
    return tokens


# --- Operator resolution, parameter validation & recursive-descent parser ---


def _resolve_op(spelling: str, schemas: Mapping[str, OpSchema]) -> str:
    if spelling in LABEL_ONLY_OPS:
        raise OracleParseError("label_op_forbidden", f"{spelling} is forbidden in factors")
    canonical = OPERATOR_ALIASES.get(spelling, spelling)
    if canonical not in schemas:
        raise OracleParseError("unknown_operator", f"unknown operator {spelling!r}")
    return canonical


def _fold_zero_neg(operand: AstNode) -> AstNode:
    if operand.kind == "Literal" and operand.value[0] in ("int", "float") and operand.value[1] == 0:
        return AstNode("Literal", ("float", 0.0)) if operand.value[0] == "float" else operand
    return AstNode("Unary", "neg", (operand,))


def _eval_const_param(node: AstNode) -> tuple[str, int | float] | None:
    if node.kind == "Literal" and node.value[0] in ("int", "float"):
        return node.value
    if node.kind == "Unary" and node.value == "neg":
        inner = _eval_const_param(node.children[0])
        return None if inner is None else (inner[0], -inner[1])
    if node.kind == "Binary" and node.value in ("add", "sub", "mul", "div", "pow"):
        lhs, rhs = _eval_const_param(node.children[0]), _eval_const_param(node.children[1])
        if lhs is None or rhs is None:
            return None
        op, (lk, lv), (rk, rv) = node.value, lhs, rhs
        if op in ("add", "sub", "mul") and lk == rk == "int":
            return ("int", lv + rv if op == "add" else lv - rv if op == "sub" else lv * rv)
        lf, rf = float(lv), float(rv)
        if op == "div":
            return ("float", float("nan") if rf == 0.0 else lf / rf)
        if op == "pow":
            return ("float", float("nan") if (lf == 0.0 and rf < 0.0) else lf**rf)
        return ("float", lf + rf if op == "add" else lf - rf if op == "sub" else lf * rf)
    return None


def _validate_param(op: str, domain: str, arg: AstNode) -> None:
    val = _eval_const_param(arg)
    if val is None:
        raise OracleParseError("parameter_error", f"{op!r} parameter must be constant literal")
    kind, num = val
    fval = float(num)
    if domain == "pos_int":
        ok = (kind == "int" and int(num) >= 1) or (
            kind == "float" and math.isfinite(fval) and fval >= 1.0 and fval == math.trunc(fval)
        )
        if not ok:
            raise OracleParseError("parameter_error", f"{op!r} window must be integer >= 1")
    elif domain == "unit_closed" and not (math.isfinite(fval) and 0.0 <= fval <= 1.0):
        raise OracleParseError("parameter_error", f"{op!r} parameter must be in [0, 1]")
    elif domain == "nonneg" and not (math.isfinite(fval) and fval >= 0.0):
        raise OracleParseError("parameter_error", f"{op!r} parameter must be >= 0")
    elif domain == "finite" and not math.isfinite(fval):
        raise OracleParseError("parameter_error", f"{op!r} parameter must be finite")


class RecursiveDescentParser:
    """Pure recursive-descent parser for ``alfars-expr`` expressions and SSA programs."""

    def __init__(
        self, tokens: list[Token], *, schemas: Mapping[str, OpSchema] = CORE_OPERATOR_SCHEMAS
    ) -> None:
        self._tokens, self._pos, self._schemas = tokens, 0, schemas
        self._scope: dict[str, AstNode] = {}

    def _peek(self, offset: int = 0) -> Token:
        idx = self._pos + offset
        return self._tokens[idx] if idx < len(self._tokens) else self._tokens[-1]

    def _advance(self) -> Token:
        tok = self._peek()
        self._pos = min(self._pos + 1, len(self._tokens) - 1)
        return tok

    def _expect(self, kind: str, desc: str) -> Token:
        tok = self._advance()
        if tok[0] != kind:
            raise OracleParseError("syntax_error", f"expected {desc}, got {tok!r}")
        return tok

    def _skip_seps(self, *, semi: bool = True) -> None:
        while self._peek()[0] in (("SEMI", "NEWLINE") if semi else ("NEWLINE",)):
            self._advance()

    def _parse_eof_after(self, expr: AstNode) -> AstNode:
        self._skip_seps()
        if self._peek()[0] != "EOF":
            raise OracleParseError("syntax_error", f"unexpected trailing token {self._peek()!r}")
        return expr

    def parse_expression(self) -> AstNode:
        self._skip_seps(semi=False)
        if self._peek()[0] == "EOF":
            raise OracleParseError("syntax_error", "empty expression")
        if self._peek()[0] == "IDENT" and self._peek(1)[0] == "ASSIGN":
            raise OracleParseError("syntax_error", "single expression cannot contain bindings")
        return self._parse_eof_after(self._parse_level(0))

    def parse_program(self) -> tuple[list[tuple[str, AstNode]], AstNode]:
        bindings: list[tuple[str, AstNode]] = []
        seen: set[str] = set()
        while True:
            self._skip_seps()
            if self._peek()[0] != "IDENT" or self._peek(1)[0] != "ASSIGN":
                break
            name = self._advance()[1]
            self._advance()
            if name in seen or name in RESERVED_BINDING_NAMES:
                raise OracleParseError("ssa_error", f"invalid or duplicate binding {name!r}")
            expr = self._parse_level(0)
            if self._peek()[0] not in ("SEMI", "NEWLINE", "EOF"):
                raise OracleParseError("syntax_error", "expected ';' or newline after binding")
            self._scope[name] = expr
            seen.add(name)
            bindings.append((name, expr))
        if self._peek()[0] == "EOF":
            if not bindings:
                raise OracleParseError("syntax_error", "program has no result expression")
            body = AstNode("VarRef", bindings[-1][0])
        else:
            body = self._parse_eof_after(self._parse_level(0))
        used_fields: set[str] = set()
        for _, expr in (*bindings, ("", body)):
            _collect_ops_and_fields(expr, set(), used_fields)
        if any(name in used_fields for name, _ in bindings):
            raise OracleParseError("ssa_error", "binding name collides with a data field")
        return bindings, body

    def _parse_level(self, level: int) -> AstNode:
        if level >= len(_BIN_LEVELS):
            return self._parse_unary()
        ops = _BIN_LEVELS[level]
        left = self._parse_level(level + 1)
        if level == 2:
            if self._peek() in ops:
                if left.unparen_not:
                    raise OracleParseError(
                        "syntax_error",
                        "ambiguous unparenthesized logical negation in comparison",
                    )
                op = _resolve_op(self._advance()[1], self._schemas)
                right = self._parse_level(level + 1)
                if right.unparen_not:
                    raise OracleParseError(
                        "syntax_error",
                        "ambiguous unparenthesized logical negation in comparison",
                    )
                left = AstNode("Binary", op, (left, right))
                if self._peek() in ops:
                    raise OracleParseError(
                        "syntax_error",
                        "ambiguous chained comparison; add explicit parentheses",
                    )
            return left
        while self._peek() in ops:
            op = _resolve_op(self._advance()[1], self._schemas)
            left = AstNode("Binary", op, (left, self._parse_level(level + 1)))
        return left

    def _parse_unary(self) -> AstNode:
        kind, val = self._peek()
        if (kind, val) == ("OP", "-"):
            self._advance()
            _resolve_op("neg", self._schemas)
            return _fold_zero_neg(self._parse_unary())
        if (kind, val) == ("OP", "~") or (
            (kind, val) == ("IDENT", "not")
            and self._peek(1)[0] != "LPAREN"
            and val not in self._scope
        ):
            self._advance()
            return AstNode(
                "Unary",
                _resolve_op(val, self._schemas),
                (self._parse_unary(),),
                unparen_not=True,
            )
        return self._parse_pow()

    def _parse_pow(self) -> AstNode:
        base = self._parse_primary()
        if self._peek() == ("OP", "^"):
            op = _resolve_op(self._advance()[1], self._schemas)
            return AstNode("Binary", op, (base, self._parse_unary()))
        return base

    def _parse_arg_list(self, label: str) -> list[AstNode]:
        self._expect("LPAREN", f"'(' after {label}")
        args: list[AstNode] = []
        if self._peek()[0] != "RPAREN":
            args.append(self._parse_level(0))
            while self._peek()[0] == "COMMA":
                self._advance()
                args.append(self._parse_level(0))
        self._expect("RPAREN", f"')' after {label}")
        return args

    def _parse_primary(self) -> AstNode:
        kind, val = self._advance()
        if kind == "NUM":
            if any(c in val for c in ".eE"):
                f = float(val)
                if not math.isfinite(f):
                    raise OracleParseError("syntax_error", f"non-finite literal {val!r}")
                return AstNode("Literal", ("float", 0.0 if f == 0.0 else f))
            iv = int(val)
            if iv > (1 << 63) - 1:
                raise OracleParseError("syntax_error", f"integer overflow {val!r}")
            return AstNode("Literal", ("int", iv))
        if kind == "FIELD":
            prefix, fname = val.split(":", 1)
            if prefix.lower() not in VALID_FREQUENCIES:
                raise OracleParseError("frequency_error", f"unknown frequency {prefix!r}")
            return AstNode("Column", f"{prefix.lower()}:{fname}")
        if kind == "LPAREN":
            inner = self._parse_level(0)
            self._expect("RPAREN", "')'")
            return AstNode(inner.kind, inner.value, inner.children) if inner.unparen_not else inner
        if kind == "IDENT":
            if self._peek()[0] != "LPAREN":
                if val in self._scope:
                    return AstNode("VarRef", val)
                if val in ("true", "false"):
                    return AstNode("Literal", ("bool", val == "true"))
                if val in ("null", "nan", "NaN"):
                    return AstNode("Literal", ("null", None))
                return AstNode("Column", f"1d:{val}")
            if val == "if":
                args = self._parse_arg_list("if")
                if len(args) != 3:
                    raise OracleParseError("arity_error", f"'if' expects 3 args, got {len(args)}")
                return AstNode("Conditional", "if", tuple(args))
            return self._parse_call(val)
        raise OracleParseError("syntax_error", f"unexpected token {(kind, val)!r}")

    def _parse_call(self, spelling: str) -> AstNode:
        op = _resolve_op(spelling, self._schemas)
        args = self._parse_arg_list(op)
        if op in ("and", "or") and len(args) > 2:
            acc = args[0]
            for rhs in args[1:]:
                acc = AstNode("Binary", op, (acc, rhs))
            return acc
        min_a, max_a, params = self._schemas[op]
        if not (min_a <= len(args) <= max_a):
            raise OracleParseError("arity_error", f"{op!r} expects {min_a}..={max_a} args")
        for idx, domain in params.items():
            if idx < len(args):
                _validate_param(op, domain, args[idx])
        if op in ELEMENTWISE_BINARY_OPS:
            return AstNode("Binary", op, (args[0], args[1]))
        if op in ELEMENTWISE_UNARY_OPS:
            return _fold_zero_neg(args[0]) if op == "neg" else AstNode("Unary", op, (args[0],))
        return AstNode("Call", op, tuple(args))


# --- AST helpers & public oracle entrypoints ---


def _collect_ops_and_fields(node: AstNode, ops: set[str], fields: set[str]) -> None:
    if node.kind in ("Unary", "Binary", "Call"):
        ops.add(str(node.value))
    elif node.kind == "Column":
        fields.add(str(node.value).split(":", 1)[1])
    for child in node.children:
        _collect_ops_and_fields(child, ops, fields)


def _format_literal(lit_kind: str, lit_val: Any) -> str:
    if lit_kind == "bool":
        return "true" if lit_val else "false"
    if lit_kind == "null":
        return "null"
    if lit_kind == "int":
        return str(int(lit_val))
    f = 0.0 if float(lit_val) == 0.0 else float(lit_val)
    if f == math.trunc(f) and abs(f) < 1e16:
        return f"{int(f)}.0"
    s = repr(f)
    return s if any(c in s for c in ".eE") else f"{s}.0"


def _node_to_sexpr(node: AstNode, *, commutative: bool = False) -> str:
    if node.kind == "Literal":
        return f"(lit {_format_literal(*node.value)})"
    if node.kind in ("Column", "VarRef"):
        return f"({'col' if node.kind == 'Column' else 'var'} {node.value})"
    if node.kind == "Binary":
        lhs = _node_to_sexpr(node.children[0], commutative=commutative)
        rhs = _node_to_sexpr(node.children[1], commutative=commutative)
        if commutative and node.value in ("add", "mul") and rhs < lhs:
            lhs, rhs = rhs, lhs
        return f"({node.value} {lhs} {rhs})"
    if node.kind in ("Unary", "Call", "Conditional"):
        head = "if" if node.kind == "Conditional" else str(node.value)
        args = " ".join(_node_to_sexpr(c, commutative=commutative) for c in node.children)
        return f"({head} {args})"
    if node.kind == "Let":
        b, body = (_node_to_sexpr(c, commutative=commutative) for c in node.children)
        return f"(let {node.value} {b} {body})"
    raise OracleParseError("syntax_error", f"unsupported AST node {node.kind!r}")


def _inline_ast(node: AstNode, env: Mapping[str, AstNode]) -> AstNode:
    if node.kind == "VarRef":
        if str(node.value) not in env:
            raise OracleParseError("undefined_var", f"undefined variable {node.value!r}")
        return _inline_ast(env[str(node.value)], env)
    if not node.children:
        return node
    return AstNode(node.kind, node.value, tuple(_inline_ast(c, env) for c in node.children))


def _render_dsl(node: AstNode) -> str:
    if node.kind == "Literal":
        return _format_literal(*node.value)
    if node.kind == "Column":
        return str(node.value)
    if node.kind in ("Unary", "Binary", "Call", "Conditional"):
        head = "if" if node.kind == "Conditional" else str(node.value)
        return f"{head}({', '.join(_render_dsl(c) for c in node.children)})"
    raise OracleParseError("syntax_error", f"cannot render AST node {node.kind!r}")


def oracle_parse_to_sexpr(
    source: str, *, allow_program: bool = False, commutative: bool = False
) -> str:
    """Parse *source* via independent recursive descent and return a canonical S-expression."""
    parser = RecursiveDescentParser(lex_expr(source))
    if not allow_program:
        return _node_to_sexpr(parser.parse_expression(), commutative=commutative)
    bindings, tree = parser.parse_program()
    for name, expr in reversed(bindings):
        tree = AstNode("Let", name, (expr, tree))
    return _node_to_sexpr(tree, commutative=commutative)


def oracle_check_grammar(
    source: str,
    *,
    allowed_operators: Sequence[str],
    allowed_fields: Sequence[str],
    max_depth: int = MAX_MINE_EXPR_DEPTH,
) -> dict[str, Any]:
    """Independently validate *source* against a closed grammar matching ``validate_mine_grammar``."""
    base_rej: dict[str, Any] = {
        "admitted": False,
        "sexpr": None,
        "depth": None,
        "node_count": None,
        "operators_used": [],
        "fields_used": [],
    }
    try:
        root = RecursiveDescentParser(lex_expr(source)).parse_expression()
    except OracleParseError:
        return {**base_rej, "error_kind": "parse_error"}
    ops_used: set[str] = set()
    fields_used: set[str] = set()
    _collect_ops_and_fields(root, ops_used, fields_used)
    depth = root.depth()
    for failed, reason in (
        (any(op not in set(allowed_operators) for op in ops_used), "operator_not_allowed"),
        (any(f not in set(allowed_fields) for f in fields_used), "field_not_allowed"),
        (depth > max_depth, "complexity_limit_exceeded"),
    ):
        if failed:
            return {**base_rej, "error_kind": reason}
    return {
        "admitted": True,
        "sexpr": _node_to_sexpr(root),
        "depth": depth,
        "node_count": root.node_count(),
        "operators_used": sorted(ops_used),
        "fields_used": sorted(fields_used),
        "error_kind": None,
    }


def oracle_inline_let_program(source: str, *, known_fields: Sequence[str] | None = None) -> str:
    """Parse an SSA ``let`` program and inline all bindings into an equivalent single expression."""
    bindings, body = RecursiveDescentParser(lex_expr(source)).parse_program()
    env: dict[str, AstNode] = {}
    for name, expr in bindings:
        env[name] = _inline_ast(expr, env)
    inlined = _inline_ast(body, env)
    if known_fields is not None:
        used_fields: set[str] = set()
        _collect_ops_and_fields(inlined, set(), used_fields)
        unknown = sorted(used_fields - set(known_fields))
        if unknown:
            raise OracleParseError("undefined_var", f"unbound variable(s): {', '.join(unknown)}")
    return _render_dsl(inlined)
