#!/usr/bin/env python3
"""Minimal workspace policy guard for `alfa.rs`.

Standard checks (rustfmt, clippy, cargo-deny, ruff, pytest) run directly via
Makefile and CI. This script enforces the five workspace-specific invariants
that standard tools do not provide out of the box:

  1. arch                - Acyclic L0->L4 crate DAG & heavy-dependency isolation (`cargo metadata`)
  2. unsafe-audit        - `#![forbid(unsafe_code)]` on pure-Rust crates & audited unsafe allowlist
  3. strict-lint-ratchet - Refactored-crate `#![cfg_attr(not(test), deny(...))]` strict lint lock
  4. diff-guard          - Block newly added panics/unsafe, bare `#[allow(...)]`, and 0-caller `pub` symbols
  5. hygiene             - OSS desensitization (personal paths, dangling internal refs, secrets, version parity)

Usage:
    uv run --project py-alfars --no-sync python tools/check_policy.py
    uv run --project py-alfars --no-sync python tools/check_policy.py --diff
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import subprocess
import sys
import time
import tomllib
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = REPO_ROOT / "tools" / "policy.toml"

RE_UNSAFE_USE = re.compile(r"\bunsafe\s*\{|\bunsafe\s+fn\b|\bunsafe\s+impl\b|\bunsafe\s+trait\b")
RE_ALLOW_UNSAFE = re.compile(r"#!?\[allow\([^)]*unsafe_code[^)]*\)\]")
RE_TEST_MOD_START = re.compile(r"^\s*(?:pub\s+)?mod\s+[a-zA-Z0-9_]+\s*\{")
RE_CFG_TEST = re.compile(r"^\s*#\[cfg\([^)]*\btest\b[^)]*\)\]")
RE_ALLOW_ATTR_START = re.compile(r"#!?\[allow\(")
RE_ALLOW_REASON = re.compile(r"\breason\s*=")
RE_STR_LITERAL = re.compile(r'"(?:\\.|[^"\\])*"')
RE_IDENT = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
RE_PUB_ITEM_DECL = re.compile(
    r'^\s*pub\s+(?:(?:async|const|unsafe|extern(?:\s+"[^"]+")?)\s+)*'
    r"(?:fn|struct|enum|trait|type|const|static)\s+([A-Za-z_][A-Za-z0-9_]*)\b"
)
RE_TRAIT_IMPL_START = re.compile(r"^\s*(?:unsafe\s+)?impl(?:<[^>]*>)?\s+.*?\bfor\b")
RE_PUB_USE = re.compile(r"^\s*pub\s+use\b")
RE_CRATE_DENY_DIRECT = re.compile(r"^#!\[\s*(?:deny|forbid)\s*\((.*)\)\s*\]$", re.DOTALL)
RE_CRATE_DENY_CFG_NOT_TEST = re.compile(
    r"^#!\[\s*cfg_attr\s*\(\s*not\s*\(\s*test\s*\)\s*,\s*(?:deny|forbid)\s*\((.*)\)\s*,?\s*\)\s*\]$",
    re.DOTALL,
)

DIFF_FORBIDDEN: list[tuple[str, re.Pattern[str], str | None]] = [
    ("unwrap", re.compile(r"\.unwrap\s*\("), None),
    ("expect", re.compile(r"\.expect\s*\("), "policy: allow-expect"),
    ("panic", re.compile(r"\bpanic!\s*\("), None),
    ("todo", re.compile(r"\b(?:todo|unimplemented)!\s*\("), None),
    ("dbg", re.compile(r"\bdbg!\s*\("), None),
    ("unreachable", re.compile(r"\bunreachable!\s*\("), "policy: allow-unreachable"),
    (
        "bare_allow_safety",
        re.compile(r"#!?\[allow\([^)]*clippy::(?:unwrap_used|expect_used|panic|indexing_slicing)"),
        "policy: allow-safety-lint",
    ),
]

HYGIENE_FORBIDDEN: list[tuple[str, re.Pattern[str]]] = [
    ("unix-home-path", re.compile(r"/(?:home|Users)/[A-Za-z0-9._-]+/", re.IGNORECASE)),
    ("windows-user-path", re.compile(r"[A-Za-z]:[/\\]Users[/\\][A-Za-z0-9._-]+[/\\]", re.IGNORECASE)),
    ("local-mount-path", re.compile(r"/mnt/[A-Za-z0-9._-]+/")),
    (
        "personal-email",
        re.compile(r"\b[A-Za-z0-9._%+-]+@(?:163|126|qq|gmail|outlook|hotmail|icloud)\.com\b", re.IGNORECASE),
    ),
    (
        "private-rfc1918-ip",
        re.compile(
            r"(?:(?<=@)|(?<=//)|(?<=\")|(?<='))\b(?:192\.168\.\d{1,3}\.\d{1,3}|10\.\d{1,3}\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"
        ),
    ),
    (
        "regional-mirror-url",
        re.compile(r"mirrors\.(?:aliyun\.com|tuna\.tsinghua\.edu\.cn|ustc\.edu\.cn)", re.IGNORECASE),
    ),
]

FORBIDDEN_TRACKED_PATH_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("tracked-dotenv", re.compile(r"(?:^|/)\.env(?:\..+)?$")),
]

RE_MD_LINK = re.compile(r'(?:\]\(|href=")([^)"#]+)')

SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("private-key", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
    ("github-pat", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b")),
    ("openai-key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9]{20,}\b")),
    ("aws-key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
]


@dataclasses.dataclass
class CheckResult:
    name: str
    passed: bool
    duration_s: float
    summary: str
    findings: list[str] = dataclasses.field(default_factory=list)


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def run_cmd(cmd: list[str], *, cwd: Path = REPO_ROOT) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=str(cwd), text=True, capture_output=True, check=False)


def production_prefix_end_line(src: str) -> int:
    """Return 1-based line number where inline `#[cfg(test)] mod ... {` begins, else EOF+1."""
    lines = src.splitlines()
    for idx, line in enumerate(lines):
        if RE_CFG_TEST.match(line) and "not(test)" not in line:
            for look in range(idx + 1, min(idx + 5, len(lines))):
                if RE_TEST_MOD_START.match(lines[look]):
                    return idx + 1
                if lines[look].strip() and not lines[look].lstrip().startswith("#["):
                    break
    return len(lines) + 1


def is_test_rs(rel: str) -> bool:
    name = Path(rel).name
    return (
        "/tests/" in f"/{rel}"
        or "/benches/" in f"/{rel}"
        or name == "tests.rs"
        or name.endswith(("_tests.rs", "_test.rs"))
    )


def scan_legacy_quarantine(
    legacy_quarantine: dict[str, list[str]],
    repo_root: Path = REPO_ROOT,
    internal_seams: dict[str, list[str]] | None = None,
) -> list[str]:
    """Block any crate outside the explicit allowlist from importing quarantined legacy paths."""
    crates_dir = repo_root / "crates"
    if not legacy_quarantine or not crates_dir.is_dir():
        return []

    seams_by_prefix = {k: set(v) for k, v in (internal_seams or {}).items()}
    rules: list[
        tuple[
            str,
            set[str],
            str,
            str | None,
            re.Pattern[str],
            re.Pattern[str] | None,
            re.Pattern[str] | None,
            re.Pattern[str] | None,
            re.Pattern[str] | None,
        ]
    ] = []
    for prefix, allowed_crates in sorted(legacy_quarantine.items()):
        allowed_set = set(allowed_crates)
        if "::" in prefix:
            parts = prefix.split("::")
            owner_crate = parts[0].replace("_", "-")
            top_mod = parts[1]
            subpath_rs = "::".join(parts[1:])
            root, leaf = prefix.rsplit("::", 1)
            ext_rx = re.compile(
                rf"\b{re.escape(prefix)}\b"
                rf"|\b{re.escape(root)}::\{{[^}}]*\b{re.escape(leaf)}\b"
                rf"|\b{re.escape(root)}::\*"
            )
            facade_ext_rx: re.Pattern[str] | None = None
            facade_self_rx: re.Pattern[str] | None = None
            facade_lib_bare_rx: re.Pattern[str] | None = None
            facade_mod = parts[0].removeprefix("alfars_") if parts[0].startswith("alfars_") else None
            if len(parts) == 2:
                int_rx = re.compile(
                    rf"\b(?:crate|super)::{re.escape(leaf)}\b"
                    rf"|\b(?:crate|super)::\{{[^}}]*\b{re.escape(leaf)}\b"
                )
                if facade_mod:
                    fm = re.escape(facade_mod)
                    lf = re.escape(leaf)
                    facade_ext_rx = re.compile(
                        rf"\balfars::{fm}::{lf}\b"
                        rf"|\balfars::{fm}::\{{[^}}]*\b{lf}\b"
                        rf"|\balfars::{fm}::\*"
                    )
                    facade_self_rx = re.compile(
                        rf"\b(?:crate|self|super)::{fm}::{lf}\b"
                        rf"|\b(?:crate|self|super)::{fm}::\{{[^}}]*\b{lf}\b"
                        rf"|\b(?:crate|self|super)::{fm}::\*"
                    )
                    facade_lib_bare_rx = re.compile(
                        rf"\b{fm}::{lf}\b"
                        rf"|\b{fm}::\{{[^}}]*\b{lf}\b"
                        rf"|\b{fm}::\*"
                    )
            else:
                int_root = "::".join(parts[1:-1])
                int_rx = re.compile(
                    rf"\b(?:crate|super)::{re.escape(subpath_rs)}\b"
                    rf"|\b(?:crate|super)::{re.escape(int_root)}::\{{[^}}]*\b{re.escape(leaf)}\b"
                    rf"|\b(?:crate|super)::{re.escape(int_root)}::\*"
                    rf"|\b(?:crate|super)::{re.escape(int_root)}\s*(?:;|as\b)"
                )
                if facade_mod:
                    fm = re.escape(facade_mod)
                    sp = re.escape(subpath_rs)
                    ir = re.escape(int_root)
                    lf = re.escape(leaf)
                    facade_ext_rx = re.compile(
                        rf"\balfars::{fm}::{sp}\b"
                        rf"|\balfars::{fm}::{ir}::\{{[^}}]*\b{lf}\b"
                        rf"|\balfars::{fm}::{ir}::\*"
                        rf"|\balfars::{fm}::{ir}\s*(?:;|as\b)"
                    )
                    facade_self_rx = re.compile(
                        rf"\b(?:crate|self|super)::{fm}::{sp}\b"
                        rf"|\b(?:crate|self|super)::{fm}::{ir}::\{{[^}}]*\b{lf}\b"
                        rf"|\b(?:crate|self|super)::{fm}::{ir}::\*"
                        rf"|\b(?:crate|self|super)::{fm}::{ir}\s*(?:;|as\b)"
                    )
                    facade_lib_bare_rx = re.compile(
                        rf"\b{fm}::{sp}\b"
                        rf"|\b{fm}::{ir}::\{{[^}}]*\b{lf}\b"
                        rf"|\b{fm}::{ir}::\*"
                        rf"|\b{fm}::{ir}\s*(?:;|as\b)"
                    )
            rules.append(
                (
                    prefix,
                    allowed_set,
                    owner_crate,
                    top_mod,
                    ext_rx,
                    int_rx,
                    facade_ext_rx,
                    facade_self_rx,
                    facade_lib_bare_rx,
                )
            )
        else:
            owner_crate = prefix.replace("_", "-")
            ext_rx = re.compile(rf"\b{re.escape(prefix)}\b")
            rules.append((prefix, allowed_set, owner_crate, None, ext_rx, None, None, None, None))

    findings: list[str] = []
    for rs in sorted(crates_dir.rglob("*.rs")):
        rel = rs.relative_to(repo_root).as_posix()
        parts = rel.split("/")
        if len(parts) < 3:
            continue
        crate_name = parts[1]
        is_facade_crate = crate_name == "alfars"
        is_facade_lib = rel == "crates/alfars/src/lib.rs"
        src = rs.read_text(encoding="utf-8")
        for (
            prefix,
            allowed_set,
            owner_crate,
            top_mod,
            ext_rx,
            int_rx,
            facade_ext_rx,
            facade_self_rx,
            facade_lib_bare_rx,
        ) in rules:
            if crate_name in allowed_set:
                continue
            is_owner = crate_name == owner_crate
            is_owner_lib = is_owner and top_mod is not None and rel == f"crates/{owner_crate}/src/lib.rs"
            if is_owner_lib:
                lib_reexport_rx = re.compile(
                    rf"\buse\s+(?:(?:crate|self)::)?{re.escape(top_mod)}\b"
                )
                for lineno, line in enumerate(
                    src.splitlines()[: production_prefix_end_line(src) - 1], start=1
                ):
                    code = line.split("//", 1)[0]
                    if lib_reexport_rx.search(code):
                        findings.append(
                            f"{rel}:{lineno}: crate root must not re-export or import quarantined "
                            f"`{prefix}` (only `pub mod {top_mod};` is allowed)"
                        )
                        break
                continue
            is_quarantine_mod = (
                is_owner
                and top_mod is not None
                and (
                    rel == f"crates/{owner_crate}/src/{top_mod}.rs"
                    or rel.startswith(f"crates/{owner_crate}/src/{top_mod}/")
                    or rel == f"crates/{owner_crate}/src/testkit.rs"
                    or is_test_rs(rel)
                    or rel in seams_by_prefix.get(prefix, set())
                )
            )
            if is_quarantine_mod:
                continue
            lines = src.splitlines()
            if is_owner:
                lines = lines[: production_prefix_end_line(src) - 1]
            for lineno, line in enumerate(lines, start=1):
                code = line.split("//", 1)[0]
                if ext_rx.search(code) or (is_owner and int_rx is not None and int_rx.search(code)):
                    findings.append(
                        f"{rel}:{lineno}: quarantined legacy import `{prefix}` disallowed in `{crate_name}` "
                        f"(allowed: {sorted(allowed_set)})"
                    )
                    break
                if (
                    (facade_ext_rx is not None and facade_ext_rx.search(code))
                    or (is_facade_crate and facade_self_rx is not None and facade_self_rx.search(code))
                    or (
                        is_facade_lib
                        and facade_lib_bare_rx is not None
                        and facade_lib_bare_rx.search(code)
                    )
                ):
                    findings.append(
                        f"{rel}:{lineno}: quarantined legacy import `{prefix}` disallowed in `{crate_name}` "
                        f"via facade alias (allowed: {sorted(allowed_set)})"
                    )
                    break
    return findings


def scan_legacy_inherent_impls(
    forbid_inherent: dict[str, list[str]], repo_root: Path = REPO_ROOT
) -> list[str]:
    """Forbid inherent `impl <CoreType>` blocks inside quarantined legacy subtrees (ADR-008 Stage 3)."""
    findings: list[str] = []
    for rel_dir, forbidden_types in sorted(forbid_inherent.items()):
        base = repo_root / rel_dir
        if not base.is_dir() or not forbidden_types:
            continue
        type_alt = "|".join(re.escape(t) for t in sorted(forbidden_types))
        rx = re.compile(
            rf"^\s*impl(?:<[^>]*>)?\s+(?:[A-Za-z0-9_]+::)*({type_alt})(?:<[^>]*>)?\s*(?:\{{|where\b)"
        )
        for rs in sorted(base.rglob("*.rs")):
            rel = rs.relative_to(repo_root).as_posix()
            for lineno, line in enumerate(rs.read_text(encoding="utf-8").splitlines(), start=1):
                code = line.split("//", 1)[0]
                m = rx.match(code)
                if m:
                    findings.append(
                        f"{rel}:{lineno}: inherent `impl {m.group(1)}` disallowed inside `{rel_dir}` "
                        f"(use an explicit Legacy*Ext extension trait)"
                    )
    return findings


def check_independent_siblings(
    adj: dict[str, set[str]], independent_siblings: list[list[str]]
) -> list[str]:
    """Forbid any dependency edge in either direction between independent sibling crates."""
    findings: list[str] = []
    for group in independent_siblings:
        group_set = set(group)
        for crate in group:
            for dep in sorted(adj.get(crate, set())):
                if dep in group_set and dep != crate:
                    findings.append(
                        f"independent sibling edge: `{crate}` -> `{dep}` "
                        f"(siblings {group} must be mutually independent)"
                    )
    return findings


def check_arch(cfg: dict[str, Any], repo_root: Path = REPO_ROOT) -> CheckResult:
    t0 = time.monotonic()
    res = run_cmd(["cargo", "metadata", "--no-deps", "--format-version", "1"], cwd=repo_root)
    if res.returncode != 0:
        return CheckResult("arch", False, time.monotonic() - t0, "cargo metadata failed", [res.stderr.strip()])

    meta = json.loads(res.stdout)
    arch = cfg["architecture"]
    layers: dict[str, int] = arch["layers"]
    heavy_deps: dict[str, list[str]] = arch["heavy_deps"]
    pipelines: list[list[str]] = arch.get("unidirectional_pipelines", [])
    independent_siblings: list[list[str]] = arch.get("independent_siblings", [])
    no_build_rs: set[str] = set(arch.get("no_build_rs", []))
    zero_ws_deps: set[str] = set(arch.get("zero_workspace_deps", []))
    legacy_quarantine: dict[str, list[str]] = arch.get("legacy_quarantine", {})
    legacy_internal_seams: dict[str, list[str]] = arch.get("legacy_internal_seams", {})
    legacy_forbid_inherent: dict[str, list[str]] = arch.get("legacy_forbid_inherent_impls", {})

    ws_pkgs = {p["name"]: p for p in meta["packages"]}
    findings: list[str] = []
    adj: dict[str, set[str]] = defaultdict(set)

    for name, pkg in sorted(ws_pkgs.items()):
        if name not in layers:
            findings.append(f"crate `{name}` missing from tools/policy.toml [architecture.layers]")
        if name in no_build_rs and (Path(pkg["manifest_path"]).parent / "build.rs").exists():
            findings.append(f"crate `{name}` must not have a build.rs")

        for dep in pkg.get("dependencies", []):
            if dep.get("kind") not in (None, "build"):
                continue
            dep_name = dep["name"]
            if dep_name in ws_pkgs:
                adj[name].add(dep_name)
                if name in zero_ws_deps:
                    findings.append(
                        f"zero-workspace-deps violation: `{name}` must not depend on workspace crate `{dep_name}`"
                    )
                if name in layers and dep_name in layers and layers[name] < layers[dep_name]:
                    findings.append(
                        f"upward layer edge: `{name}` (L{layers[name]}) -> `{dep_name}` (L{layers[dep_name]})"
                    )
            if dep_name in heavy_deps and name not in set(heavy_deps[dep_name]):
                findings.append(
                    f"heavy dependency `{dep_name}` leaked into `{name}` (allowed: {heavy_deps[dep_name]})"
                )

    for pipe in pipelines:
        pos = {c: i for i, c in enumerate(pipe)}
        for crate in pipe:
            for dep in adj.get(crate, set()):
                if dep in pos and pos[dep] > pos[crate]:
                    findings.append(f"reverse pipeline edge: `{crate}` -> `{dep}`")

    findings.extend(check_independent_siblings(adj, independent_siblings))
    findings.extend(scan_legacy_quarantine(legacy_quarantine, repo_root, legacy_internal_seams))
    findings.extend(scan_legacy_inherent_impls(legacy_forbid_inherent, repo_root))

    return CheckResult(
        "arch",
        not findings,
        time.monotonic() - t0,
        f"verified {len(ws_pkgs)} crates across L0-L4, {len(heavy_deps)} isolated heavy deps"
        f" & {len(legacy_quarantine)} legacy quarantine rule(s)"
        if not findings
        else f"{len(findings)} layering/isolation violation(s)",
        findings,
    )


def check_unsafe_audit(cfg: dict[str, Any], repo_root: Path = REPO_ROOT) -> CheckResult:
    t0 = time.monotonic()
    ua = cfg["unsafe_audit"]
    forbid_files: list[str] = ua.get("forbid_crates", [])
    allowed: dict[str, str] = ua.get("allowed_files", {})
    findings: list[str] = []

    for rel in forbid_files:
        p = repo_root / rel
        if not p.is_file():
            findings.append(f"configured forbid_crates file missing: {rel}")
        elif "#![forbid(unsafe_code)]" not in p.read_text(encoding="utf-8"):
            findings.append(f"{rel}: missing `#![forbid(unsafe_code)]`")

    for rs in sorted((repo_root / "crates").rglob("*.rs")):
        rel = rs.relative_to(repo_root).as_posix()
        if is_test_rs(rel) or rel in allowed:
            continue
        src = rs.read_text(encoding="utf-8")
        prod_lines = [
            ln.split("//", 1)[0]
            for ln in src.splitlines()[: production_prefix_end_line(src) - 1]
        ]
        prod = "\n".join(prod_lines)
        if RE_UNSAFE_USE.search(prod) or RE_ALLOW_UNSAFE.search(prod):
            findings.append(f"{rel}: unauthorized unsafe code outside tools/policy.toml allowlist")

    return CheckResult(
        "unsafe-audit",
        not findings,
        time.monotonic() - t0,
        f"verified {len(forbid_files)} forbid(unsafe_code) crates & {len(allowed)} audited unsafe file(s)"
        if not findings
        else f"{len(findings)} unauthorized unsafe finding(s)",
        findings,
    )


def _extract_balanced_bracket(text: str, start_idx: int) -> str:
    """Extract `#![...]` or `#[...]` from `start_idx` through its matching `]`."""
    open_idx = text.find("[", start_idx)
    if open_idx == -1:
        return text[start_idx:]
    depth = 0
    in_str = False
    escaped = False
    for idx in range(open_idx, len(text)):
        ch = text[idx]
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                return text[start_idx : idx + 1]
    return text[start_idx:]


def _extract_crate_denied_lints(src: str) -> set[str]:
    """Return lint names denied/forbidden at crate root (`#![deny(...)]` or `#![cfg_attr(not(test), deny(...))]`)."""
    prod_lines = [
        ln.split("//", 1)[0]
        for ln in src.splitlines()[: production_prefix_end_line(src) - 1]
    ]
    prod = "\n".join(prod_lines)
    lints: set[str] = set()
    pos = 0
    while True:
        idx = prod.find("#![", pos)
        if idx == -1:
            break
        attr = _extract_balanced_bracket(prod, idx)
        pos = idx + max(len(attr), 3)
        m = RE_CRATE_DENY_DIRECT.match(attr) or RE_CRATE_DENY_CFG_NOT_TEST.match(attr)
        if not m:
            continue
        for token in m.group(1).split(","):
            name = re.sub(r"\s+", "", token)
            if name:
                lints.add(name)
    return lints


def check_strict_lint_ratchet(cfg: dict[str, Any], repo_root: Path = REPO_ROOT) -> CheckResult:
    t0 = time.monotonic()
    slr = cfg.get("strict_lint_ratchet", {})
    required_lints: list[str] = slr.get("required_lints", [])
    crate_files: list[str] = slr.get("crates", [])
    findings: list[str] = []

    for rel in crate_files:
        p = repo_root / rel
        if not p.is_file():
            findings.append(f"configured strict_lint_ratchet crate missing: {rel}")
            continue
        enforced = _extract_crate_denied_lints(p.read_text(encoding="utf-8"))
        missing = [lint for lint in required_lints if lint not in enforced]
        if missing:
            findings.append(f"{rel}: missing strict ratchet lint(s): {', '.join(missing)}")

    return CheckResult(
        "strict-lint-ratchet",
        not findings,
        time.monotonic() - t0,
        f"verified {len(crate_files)} refactored crate(s) enforce {len(required_lints)} strict lint(s)"
        if not findings
        else f"{len(findings)} strict-lint-ratchet violation(s)",
        findings,
    )


def _is_item_cfg_test(lines: list[str], lineno_1based: int) -> bool:
    """Return True if the item/attribute at `lineno_1based` is directly preceded by `#[cfg(test)]`."""
    idx = lineno_1based - 2
    while idx >= 0:
        stripped = lines[idx].strip()
        if not stripped or stripped.startswith("//"):
            idx -= 1
            continue
        if stripped.startswith("#["):
            if RE_CFG_TEST.match(lines[idx]) and "not(test)" not in stripped:
                return True
            idx -= 1
            continue
        break
    return False


def _extract_allow_attr_at(lines: list[str], lineno_1based: int, fallback_code: str) -> str:
    """Return full balanced `#[allow(...)]` attribute at `lineno_1based` (supports multiline attributes)."""
    idx = lineno_1based - 1
    if 0 <= idx < len(lines):
        m = RE_ALLOW_ATTR_START.search(lines[idx])
        if m:
            raw_window = [
                ln
                for ln in lines[idx : min(len(lines), idx + 25)]
                if not ln.lstrip().startswith("//")
            ]
            if raw_window:
                return _extract_balanced_bracket("\n".join(raw_window), m.start())
    return fallback_code


def _in_trait_impl_block(lines: list[str], target_lineno_1based: int) -> bool:
    """Return True if `target_lineno_1based` lies inside an `impl <Trait> for <Type> { ... }` block."""
    depth = 0
    pending_trait_impl = False
    trait_impl_depth: int | None = None
    limit = min(max(target_lineno_1based - 1, 0), len(lines))
    for i in range(limit):
        code = RE_STR_LITERAL.sub('""', lines[i].split("//", 1)[0])
        if trait_impl_depth is None and RE_TRAIT_IMPL_START.match(code):
            pending_trait_impl = True
        for ch in code:
            if ch == "{":
                depth += 1
                if pending_trait_impl and trait_impl_depth is None:
                    trait_impl_depth = depth
                    pending_trait_impl = False
            elif ch == "}":
                depth = max(depth - 1, 0)
                if trait_impl_depth is not None and depth < trait_impl_depth:
                    trait_impl_depth = None
            elif ch == ";" and pending_trait_impl and trait_impl_depth is None:
                pending_trait_impl = False
    return trait_impl_depth is not None and depth >= trait_impl_depth


def _build_prod_ident_index(repo_root: Path) -> dict[str, set[tuple[str, str, bool]]]:
    """Map identifier -> set of `(rel_path, crate_name, is_reexport_only)` across prod `crates/*/src/**/*.rs`."""
    crates_dir = repo_root / "crates"
    index: dict[str, set[tuple[str, str, bool]]] = defaultdict(set)
    if not crates_dir.is_dir():
        return index

    for rs in sorted(crates_dir.rglob("*.rs")):
        rel = rs.relative_to(repo_root).as_posix()
        parts = rel.split("/")
        if len(parts) < 4 or parts[0] != "crates" or parts[2] != "src" or is_test_rs(rel):
            continue
        crate_name = parts[1]
        is_mod_root = rel == f"crates/{crate_name}/src/lib.rs" or parts[-1] == "mod.rs"
        src = rs.read_text(encoding="utf-8")
        lines = src.splitlines()[: production_prefix_end_line(src) - 1]
        in_pub_use = False
        for line in lines:
            stripped = line.strip()
            if not stripped or stripped.startswith("//"):
                continue
            code = RE_STR_LITERAL.sub('""', line.split("//", 1)[0])
            if is_mod_root and RE_PUB_USE.match(code):
                in_pub_use = True
            is_reexport = is_mod_root and in_pub_use
            for ident in RE_IDENT.findall(code):
                index[ident].add((rel, crate_name, is_reexport))
            if in_pub_use and ";" in code:
                in_pub_use = False
    return index


def scan_added_prod_lines(
    added: list[tuple[str, int, str]],
    cfg: dict[str, Any],
    repo_root: Path = REPO_ROOT,
    *,
    removed_pub_idents: set[str] | None = None,
) -> list[str]:
    allowed_unsafe = set(cfg.get("unsafe_audit", {}).get("allowed_files", {}).keys())
    skip_zero_caller_crates = set(
        cfg.get("diff_guard", {}).get(
            "skip_zero_caller_crates",
            ["alfars", "alfars-py", "alfars-cli", "alfars-server"],
        )
    )
    prefix_cache: dict[str, int] = {}
    lines_cache: dict[str, list[str]] = {}
    prod_ident_index: dict[str, set[tuple[str, str, bool]]] | None = None
    findings: list[str] = []

    for rel, lineno, content in added:
        if not rel.endswith(".rs") or not rel.startswith("crates/") or is_test_rs(rel):
            continue
        if rel not in prefix_cache:
            full = repo_root / rel
            if full.is_file():
                text = full.read_text(encoding="utf-8")
                prefix_cache[rel] = production_prefix_end_line(text)
                lines_cache[rel] = text.splitlines()
            else:
                prefix_cache[rel] = 10**9
                lines_cache[rel] = []
        if lineno >= prefix_cache[rel]:
            continue
        stripped = content.strip()
        if stripped.startswith("//"):
            continue
        code_only = content.split("//", 1)[0]
        code_no_str = RE_STR_LITERAL.sub('""', code_only)
        file_lines = lines_cache[rel]
        if rel not in allowed_unsafe and (RE_UNSAFE_USE.search(code_only) or RE_ALLOW_UNSAFE.search(code_only)):
            findings.append(f"{rel}:{lineno} [unsafe] {stripped}")
        for label, rx, allow_tag in DIFF_FORBIDDEN:
            if rx.search(code_only) and not (allow_tag and allow_tag in content):
                findings.append(f"{rel}:{lineno} [{label}] {stripped}")

        # Tier 3a: Zero new bare #[allow(...)] / #![allow(...)] without `reason = "..."`.
        if RE_ALLOW_ATTR_START.search(code_no_str) and not _is_item_cfg_test(file_lines, lineno):
            attr_text = _extract_allow_attr_at(file_lines, lineno, code_only)
            if not RE_ALLOW_REASON.search(attr_text):
                findings.append(
                    f'{rel}:{lineno} [bare_allow] {stripped} (add `reason = "..."` to #[allow(...)])'
                )

        # Tier 3b: Zero-caller new `pub` symbol guard for internal crates (`crates/<crate>/src/**/*.rs`).
        parts = rel.split("/")
        if len(parts) >= 4 and parts[0] == "crates" and parts[2] == "src":
            crate_name = parts[1]
            is_legacy_or_testkit = (
                rel.startswith(f"crates/{crate_name}/src/legacy/")
                or rel == f"crates/{crate_name}/src/legacy.rs"
                or rel == f"crates/{crate_name}/src/testkit.rs"
            )
            if crate_name not in skip_zero_caller_crates and not is_legacy_or_testkit:
                m_pub = RE_PUB_ITEM_DECL.match(code_no_str)
                if m_pub:
                    ident = m_pub.group(1)
                    if (
                        not (removed_pub_idents and ident in removed_pub_idents)
                        and not _is_item_cfg_test(file_lines, lineno)
                        and not _in_trait_impl_block(file_lines, lineno)
                    ):
                        if prod_ident_index is None:
                            prod_ident_index = _build_prod_ident_index(repo_root)
                        has_caller = any(
                            ref_rel != rel and not (is_reexport and ref_crate == crate_name)
                            for ref_rel, ref_crate, is_reexport in prod_ident_index.get(ident, set())
                        )
                        if not has_caller:
                            findings.append(
                                f"{rel}:{lineno}: new pub symbol '{ident}' has 0 cross-file production callers "
                                f"(make it pub(crate)/private or wire its caller in the same commit)"
                            )
    return findings


def check_diff_guard(cfg: dict[str, Any], repo_root: Path = REPO_ROOT, base_ref: str = "HEAD") -> CheckResult:
    t0 = time.monotonic()
    res = run_cmd(["git", "diff", "-U0", "--no-color", base_ref], cwd=repo_root)
    if res.returncode != 0:
        return CheckResult("diff-guard", True, time.monotonic() - t0, "skipped (git diff unavailable)")

    added: list[tuple[str, int, str]] = []
    removed_pub_idents: set[str] = set()
    cur_file: str | None = None
    cur_line = 0
    for line in res.stdout.splitlines():
        if line.startswith("+++ b/"):
            cur_file = line[6:].strip()
        elif line.startswith("@@ "):
            m = re.search(r"\+(\d+)", line)
            cur_line = int(m.group(1)) if m else 0
        elif line.startswith("+") and not line.startswith("+++") and cur_file:
            added.append((cur_file, cur_line, line[1:]))
            cur_line += 1
        elif line.startswith("-") and not line.startswith("---"):
            code_no_str = RE_STR_LITERAL.sub('""', line[1:].split("//", 1)[0])
            m_pub = RE_PUB_ITEM_DECL.match(code_no_str)
            if m_pub:
                removed_pub_idents.add(m_pub.group(1))

    findings = scan_added_prod_lines(added, cfg, repo_root, removed_pub_idents=removed_pub_idents)
    return CheckResult(
        "diff-guard",
        not findings,
        time.monotonic() - t0,
        f"scanned {len(added)} added diff line(s); zero new panic/unsafe/bare-allow/0-caller-pub regressions"
        if not findings
        else f"{len(findings)} diff-guard regression(s)",
        findings,
    )


def _cargo_to_pep440(version: str) -> str:
    """Normalize Cargo SemVer pre-release tags to PEP 440 (e.g. 0.5.0-alpha.1 -> 0.5.0a1)."""
    m = re.fullmatch(r"(\d+\.\d+\.\d+)-(alpha|beta|rc)\.(\d+)", version)
    if not m:
        return version
    tag = {"alpha": "a", "beta": "b", "rc": "rc"}[m.group(2)]
    return f"{m.group(1)}{tag}{m.group(3)}"


def check_hygiene(repo_root: Path = REPO_ROOT) -> CheckResult:
    t0 = time.monotonic()
    findings: list[str] = []

    # 1. Cargo.toml (SemVer) vs py-alfars/pyproject.toml (PEP 440) version parity
    cargo_toml = repo_root / "Cargo.toml"
    py_toml = repo_root / "py-alfars" / "pyproject.toml"
    if cargo_toml.is_file() and py_toml.is_file():
        c_ver = tomllib.loads(cargo_toml.read_text(encoding="utf-8"))["workspace"]["package"]["version"]
        p_ver = tomllib.loads(py_toml.read_text(encoding="utf-8"))["project"]["version"]
        if _cargo_to_pep440(c_ver) != p_ver:
            findings.append(f"version drift: Cargo.toml={c_ver} != py-alfars/pyproject.toml={p_ver}")

    # 2. No third-party binary rule docs under assets/rules
    rules_dir = repo_root / "assets" / "rules"
    if rules_dir.is_dir():
        for ext in ("*.pdf", "*.docx", "*.html"):
            for bad in sorted(rules_dir.rglob(ext)):
                findings.append(f"third-party binary rule doc: {bad.relative_to(repo_root)}")

    # 3. Deterministic whole-repo hygiene & secret scan across every tracked text file
    binary_exts = {".png", ".jpg", ".jpeg", ".gif", ".ico", ".parquet", ".so", ".dylib", ".dll", ".gz", ".zip", ".whl", ".bin"}
    files_to_scan: list[Path] = []
    if (repo_root / ".git").exists():
        ls = run_cmd(["git", "ls-files"], cwd=repo_root)
        if ls.returncode == 0:
            for line in ls.stdout.splitlines():
                rel = line.strip()
                if not rel:
                    continue
                for label, rx in FORBIDDEN_TRACKED_PATH_PATTERNS:
                    if rx.search(rel) and not rel.endswith(".env.example"):
                        findings.append(f"{rel}: forbidden {label}")
                p = repo_root / rel
                if p.is_file() and p.suffix.lower() not in binary_exts and rel != "tools/check_policy.py":
                    files_to_scan.append(p)
    if not files_to_scan:
        for p in sorted(repo_root.rglob("*")):
            if not p.is_file() or p.suffix.lower() in binary_exts:
                continue
            rel = p.relative_to(repo_root).as_posix()
            if rel.startswith((".git/", "target/", "py-alfars/.venv/")) or rel == "tools/check_policy.py":
                continue
            files_to_scan.append(p)

    all_patterns = [*HYGIENE_FORBIDDEN, *SECRET_PATTERNS]
    for p in files_to_scan:
        try:
            text = p.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        rel = p.relative_to(repo_root).as_posix()
        for label, rx in all_patterns:
            m = rx.search(text)
            if m:
                lineno = text.count("\n", 0, m.start()) + 1
                findings.append(f"{rel}:{lineno}: forbidden {label} ({m.group(0)[:60]})")

        # 4. Verify relative markdown links resolve to real files in README/docs.
        if p.suffix == ".md" and (rel in {"README.md", "py-alfars/README.md"} or rel.startswith("docs/")):
            for m in RE_MD_LINK.finditer(text):
                href = m.group(1).strip()
                if not href or href.startswith(("http://", "https://", "mailto:", "#")):
                    continue
                if not (p.parent / href).resolve().exists():
                    lineno = text.count("\n", 0, m.start()) + 1
                    findings.append(f"{rel}:{lineno}: broken relative link ({href})")

    return CheckResult(
        "hygiene",
        not findings,
        time.monotonic() - t0,
        f"scanned {len(files_to_scan)} tracked file(s): clean"
        if not findings
        else f"{len(findings)} hygiene/secret violation(s)",
        findings,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Minimal workspace policy guard for alfa.rs.")
    parser.add_argument("--diff", action="store_true", help="Run only git diff-guard")
    parser.add_argument("--base", default="HEAD", help="Git base ref for --diff (default: HEAD)")
    args = parser.parse_args(argv)

    cfg = load_config(CONFIG_PATH)
    results = (
        [check_diff_guard(cfg, REPO_ROOT, args.base)]
        if args.diff
        else [
            check_arch(cfg, REPO_ROOT),
            check_unsafe_audit(cfg, REPO_ROOT),
            check_strict_lint_ratchet(cfg, REPO_ROOT),
            check_diff_guard(cfg, REPO_ROOT, args.base),
            check_hygiene(REPO_ROOT),
        ]
    )

    print("\n=== alfa.rs Policy Check ===")
    for r in results:
        tag = "PASS" if r.passed else "FAIL"
        print(f"  [{tag}] {r.name:<20s} ({r.duration_s:4.2f}s)  {r.summary}")
        for f in r.findings[:20]:
            print(f"         - {f}")
    ok = all(r.passed for r in results)
    print(f"Overall: {'PASS' if ok else 'FAIL'} ({sum(r.passed for r in results)}/{len(results)})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
