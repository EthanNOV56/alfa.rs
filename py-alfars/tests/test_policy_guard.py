"""Unit tests for `tools/check_policy.py` workspace policy guards."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "tools" / "check_policy.py"


def _load_policy():
    spec = importlib.util.spec_from_file_location("check_policy", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


cp = _load_policy()


def test_production_prefix_skips_cfg_test_mod_only() -> None:
    src = """\
#[cfg(not(test))]
pub fn prod_fn() {}

#[cfg(test)]
mod tests {
    fn ok() { Some(1).unwrap(); }
}
"""
    assert cp.production_prefix_end_line(src) == 4


def test_diff_guard_catches_prod_panics_unwraps_and_unsafe(tmp_path: Path) -> None:
    prod_file = tmp_path / "crates" / "alfars-core" / "src" / "demo.rs"
    prod_file.parent.mkdir(parents=True)
    prod_file.write_text(
        """\
pub fn bad(x: Option<i32>) -> i32 {
    let a = x.unwrap();
    let b = x.expect("boom");
    let c = x.expect("ok"); // policy: allow-expect
    unsafe { std::hint::unreachable_unchecked() }
    panic!("no");
    #[allow(clippy::unwrap_used)]
    let d = a + b + c;
    d
}
#[cfg(test)]
mod tests {
    fn helper() { Some(1).unwrap(); }
}
""",
        encoding="utf-8",
    )

    cfg = {"unsafe_audit": {"allowed_files": {}}}
    added = [
        ("crates/alfars-core/src/demo.rs", 2, "    let a = x.unwrap();"),
        ("crates/alfars-core/src/demo.rs", 3, '    let b = x.expect("boom");'),
        ("crates/alfars-core/src/demo.rs", 4, '    let c = x.expect("ok"); // policy: allow-expect'),
        ("crates/alfars-core/src/demo.rs", 5, "    unsafe { std::hint::unreachable_unchecked() }"),
        ("crates/alfars-core/src/demo.rs", 6, '    panic!("no");'),
        ("crates/alfars-core/src/demo.rs", 7, "    #[allow(clippy::unwrap_used)]"),
        ("crates/alfars-core/src/demo.rs", 13, "    fn helper() { Some(1).unwrap(); }"),
    ]
    joined = "\n".join(cp.scan_added_prod_lines(added, cfg, tmp_path))
    assert "[unwrap]" in joined
    assert "[expect]" in joined
    assert ":4 " not in joined
    assert "[unsafe]" in joined
    assert "[panic]" in joined
    assert "[bare_allow_safety]" in joined
    assert ":13 " not in joined


def test_hygiene_catches_personal_paths_and_broken_links(tmp_path: Path) -> None:
    (tmp_path / "docs").mkdir()
    (tmp_path / "crates").mkdir()
    unix_sample = "/" + "home" + "/alice/work/repo"
    win_sample = "C:/" + "Users" + "/bob/secret"
    mount_sample = "/mnt/" + "external_disk/data"
    mirror_sample = "https://mirrors." + "aliyun.com/pypi/simple/"
    email_sample = "alice@" + "163.com"
    (tmp_path / "docs" / "leaked.md").write_text(
        f"see [missing](does_not_exist.md), {unix_sample}, {mount_sample}, {email_sample}\n",
        encoding="utf-8",
    )
    (tmp_path / "crates" / "win.rs").write_text(
        f'const P: &str = "{win_sample}";\n// {mirror_sample}\n', encoding="utf-8"
    )
    res = cp.check_hygiene(tmp_path)
    assert not res.passed
    joined = "\n".join(res.findings)
    assert "unix-home-path" in joined
    assert "windows-user-path" in joined
    assert "local-mount-path" in joined
    assert "personal-email" in joined
    assert "regional-mirror-url" in joined
    assert "broken relative link" in joined


def test_repo_policy_covers_all_21_crates_and_zero_legacy() -> None:
    cfg = cp.load_config(REPO_ROOT / "tools" / "policy.toml")
    arch = cfg["architecture"]
    assert len(arch["layers"]) == 22
    assert arch["layers"]["alfars-contracts"] == 0
    assert arch["layers"]["alfars-learn"] == 2
    assert ["alfars-core", "alfars-contracts"] in arch["unidirectional_pipelines"]
    assert ["alfars-learn", "alfars-strat"] in arch["unidirectional_pipelines"]
    assert ["alfars-persistence", "alfars-data"] not in arch["unidirectional_pipelines"]
    assert ["alfars-data", "alfars-persistence"] in arch["independent_siblings"]
    assert ["alfars-learn", "alfars-contracts"] in arch["independent_siblings"]
    assert ["alfars-learn", "alfars-data"] in arch["independent_siblings"]
    assert ["alfars-learn", "alfars-persistence"] in arch["independent_siblings"]
    assert arch["zero_workspace_deps"] == ["alfars-core", "alfars-finmath"]

    heavy = arch["heavy_deps"]
    assert len(heavy) == 20
    assert heavy["libm"] == ["alfars-finmath"]
    assert heavy["arborsum-core"] == ["alfars-learn", "alfars-strat"]
    assert heavy["arborsum-gbdt"] == ["alfars-learn", "alfars-strat"]
    assert heavy["burn"] == ["alfars-learn"]
    assert "lightgbm3" not in heavy
    assert "lightgbm3-sys" not in heavy
    assert heavy["windows-permissions"] == ["alfars-persistence"]
    assert heavy["winsafe"] == ["alfars-persistence"]
    assert heavy["lz4"] == ["alfars-persistence"]
    assert heavy["zeroize"] == ["alfars-persistence"]
    assert heavy["rustix"] == ["alfars-persistence", "alfars-data"]
    assert "tower-http" not in heavy
    assert heavy["axum"] == ["alfars-server"]
    assert heavy["cudarc"] == ["alfars-executor"]
    assert heavy["tracing-appender"] == ["alfars-cli"]
    assert heavy["time"] == ["alfars-cli"]
    assert heavy["zip"] == ["alfars-cli"]

    # ADR-024 Stage 2 milestone: 21/21 crates are permanently zero-legacy.
    for table in ("legacy_quarantine", "legacy_internal_seams", "legacy_forbid_inherent_impls"):
        assert table not in arch
    assert cp.scan_zero_legacy(REPO_ROOT, cfg) == []

    assert "crates/alfars-mine/src/lib.rs" in cfg["unsafe_audit"]["forbid_crates"]
    assert "crates/alfars-learn/src/lib.rs" in cfg["unsafe_audit"]["forbid_crates"]
    assert "crates/alfars-strat/src/lib.rs" in cfg["unsafe_audit"]["forbid_crates"]
    assert "crates/alfars-mine/src/gpu_similarity.rs" not in cfg["unsafe_audit"]["allowed_files"]
    assert "crates/alfars-strat/src/lgbm/ffi.rs" not in cfg["unsafe_audit"]["allowed_files"]
    assert "crates/alfars-strat/src/model/gbdt_blocks.rs" not in cfg["unsafe_audit"]["allowed_files"]
    for cli_bin in (
        "crates/alfars-cli/src/bin/alfars.rs",
        "crates/alfars-cli/src/bin/alfars_coordinator.rs",
        "crates/alfars-cli/src/bin/alfars_worker.rs",
        "crates/alfars-cli/src/bin/fetch_akshare.rs",
        "crates/alfars-cli/src/bin/fetch_tushare.rs",
        "crates/alfars-cli/src/bin/migrate_lake.rs",
    ):
        assert cli_bin in cfg["unsafe_audit"]["forbid_crates"]


def test_independent_siblings_blocks_both_directions() -> None:
    siblings = [["alfars-data", "alfars-persistence"]]
    assert cp.check_independent_siblings({"alfars-data": {"alfars-core"}}, siblings) == []
    fwd = cp.check_independent_siblings({"alfars-data": {"alfars-persistence"}}, siblings)
    rev = cp.check_independent_siblings({"alfars-persistence": {"alfars-data"}}, siblings)
    assert len(fwd) == 1 and "`alfars-data` -> `alfars-persistence`" in fwd[0]
    assert len(rev) == 1 and "`alfars-persistence` -> `alfars-data`" in rev[0]


def test_scan_zero_legacy_passes_clean_and_rejects_reintroduction(tmp_path: Path) -> None:
    def write(rel: str, body: str) -> None:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding="utf-8")

    # Clean workspace: comments and non-legacy identifiers (`legacy_industry`) must pass.
    write(
        "crates/alfars-data/src/storage/sources/tushare/legacy_industry.rs",
        "// Historical note about ::legacy:: paths\npub const RETIRED: &[&str] = &[];\n",
    )
    write(
        "crates/alfars-data/src/storage/sources/tushare/universe.rs",
        "use super::legacy_industry::RETIRED;\npub fn ok() { let _ = RETIRED; }\n",
    )
    assert cp.scan_zero_legacy(tmp_path, {"architecture": {}}) == []

    # Synthetic legacy file, legacy directory, mod legacy;, and ::legacy:: / crate::legacy / super::legacy imports.
    write("crates/alfars-alpha/src/legacy.rs", "pub fn old() {}\n")
    write("crates/alfars-beta/src/legacy/compat.rs", "pub fn old() {}\n")
    write("crates/alfars-alpha/src/lib.rs", "pub mod legacy;\n")
    write(
        "crates/alfars-gamma/src/bad.rs",
        "use alfars_contracts::legacy::exec_decls::ExecError;\n"
        "use crate::legacy::t4;\n"
        "use super::legacy;\n"
        "use alfars::executor::legacy::research::Foo;\n",
    )
    bad_cfg = {
        "architecture": {
            "legacy_quarantine": {"alfars_contracts::legacy": ["alfars-data"]},
            "legacy_internal_seams": {"alfars_data::legacy::research": ["crates/alfars-data/src/x.rs"]},
            "legacy_forbid_inherent_impls": {"crates/alfars-data/src/legacy": ["Pool"]},
        }
    }
    findings = cp.scan_zero_legacy(tmp_path, bad_cfg)
    joined = "\n".join(findings)
    assert "[architecture.legacy_quarantine]" in joined
    assert "[architecture.legacy_internal_seams]" in joined
    assert "[architecture.legacy_forbid_inherent_impls]" in joined
    assert "crates/alfars-alpha/src/legacy.rs: forbidden legacy module file" in joined
    assert "crates/alfars-beta/src/legacy: forbidden legacy module directory" in joined
    assert "crates/alfars-alpha/src/lib.rs:1: forbidden legacy reference `mod legacy`" in joined
    assert "crates/alfars-gamma/src/bad.rs:1" in joined
    assert "crates/alfars-gamma/src/bad.rs:2" in joined
    assert "crates/alfars-gamma/src/bad.rs:3" in joined
    assert "crates/alfars-gamma/src/bad.rs:4" in joined
    assert "legacy_industry.rs" not in joined
    assert "universe.rs" not in joined


def test_alfars_core_is_pure_platform_agnostic() -> None:
    import tomllib

    manifest_path = REPO_ROOT / "crates" / "alfars-core" / "Cargo.toml"
    manifest = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    direct_deps = set(manifest.get("dependencies", {}).keys())
    assert direct_deps <= {"chrono", "serde", "serde_json", "sha2"}
    assert not any(dep.startswith("alfars-") for dep in direct_deps)
    assert "target" not in manifest
    assert not (manifest_path.parent / "build.rs").exists()


def test_cargo_to_pep440_prerelease_mapping() -> None:
    assert cp._cargo_to_pep440("0.5.0") == "0.5.0"
    assert cp._cargo_to_pep440("0.5.0-alpha.1") == "0.5.0a1"
    assert cp._cargo_to_pep440("0.5.0-beta.2") == "0.5.0b2"
    assert cp._cargo_to_pep440("1.0.0-rc.3") == "1.0.0rc3"


def test_strict_lint_ratchet_passes_and_rejects_missing_lint(tmp_path: Path) -> None:
    required = [
        "unreachable_pub",
        "unused_crate_dependencies",
        "clippy::expect_used",
        "clippy::print_stdout",
        "clippy::print_stderr",
        "clippy::unused_self",
        "clippy::allow_attributes_without_reason",
    ]
    good = tmp_path / "crates" / "alfars-good" / "src" / "lib.rs"
    good.parent.mkdir(parents=True)
    good.write_text(
        """\
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        unreachable_pub,
        unused_crate_dependencies,
        clippy::expect_used,
        clippy::print_stdout,
        clippy::print_stderr,
        clippy::unused_self,
        clippy::allow_attributes_without_reason,
    )
)]
""",
        encoding="utf-8",
    )

    bad = tmp_path / "crates" / "alfars-bad" / "src" / "lib.rs"
    bad.parent.mkdir(parents=True)
    bad.write_text(
        """\
#![cfg_attr(
    not(test),
    deny(
        unreachable_pub,
        // clippy::expect_used (commented out — must not satisfy ratchet!)
        clippy::print_stdout,
    )
)]
""",
        encoding="utf-8",
    )

    cfg_ok = {
        "strict_lint_ratchet": {
            "required_lints": required,
            "crates": ["crates/alfars-good/src/lib.rs"],
        }
    }
    res_ok = cp.check_strict_lint_ratchet(cfg_ok, tmp_path)
    assert res_ok.passed, res_ok.findings

    cfg_bad = {
        "strict_lint_ratchet": {
            "required_lints": required,
            "crates": [
                "crates/alfars-good/src/lib.rs",
                "crates/alfars-bad/src/lib.rs",
                "crates/alfars-missing/src/lib.rs",
            ],
        }
    }
    res_bad = cp.check_strict_lint_ratchet(cfg_bad, tmp_path)
    assert not res_bad.passed
    joined = "\n".join(res_bad.findings)
    assert "alfars-bad/src/lib.rs" in joined
    assert "clippy::expect_used" in joined
    assert "unused_crate_dependencies" in joined
    assert "alfars-missing/src/lib.rs" in joined
    assert "alfars-good/src/lib.rs" not in joined


def test_repo_strict_lint_ratchet_and_diff_guard_config() -> None:
    cfg = cp.load_config(REPO_ROOT / "tools" / "policy.toml")
    slr = cfg["strict_lint_ratchet"]
    assert slr["crates"] == [
        "crates/alfars-core/src/lib.rs",
        "crates/alfars-contracts/src/lib.rs",
        "crates/alfars-finmath/src/lib.rs",
        "crates/alfars-data/src/lib.rs",
        "crates/alfars-persistence/src/lib.rs",
        "crates/alfars-expr/src/lib.rs",
        "crates/alfars-learn/src/lib.rs",
        "crates/alfars-strat/src/lib.rs",
        "crates/alfars-risk/src/lib.rs",
        "crates/alfars-book/src/lib.rs",
        "crates/alfars-portfolio/src/lib.rs",
        "crates/alfars-executor/src/lib.rs",
        "crates/alfars-diag/src/lib.rs",
        "crates/alfars-audit/src/lib.rs",
        "crates/alfars-warehouse/src/lib.rs",
        "crates/alfars-mine/src/lib.rs",
        "crates/alfars-lab/src/lib.rs",
        "crates/alfars-distributed/src/lib.rs",
        "crates/alfars/src/lib.rs",
        "crates/alfars-server/src/main.rs",
        "crates/alfars-cli/src/lib.rs",
        "crates/alfars-py/src/lib.rs",
    ]
    assert set(slr["required_lints"]) == {
        "unreachable_pub",
        "unused_crate_dependencies",
        "clippy::expect_used",
        "clippy::print_stdout",
        "clippy::print_stderr",
        "clippy::unused_self",
        "clippy::allow_attributes_without_reason",
    }
    assert set(cfg["diff_guard"]["skip_zero_caller_crates"]) == {
        "alfars",
        "alfars-py",
        "alfars-cli",
        "alfars-server",
    }
    assert cp.check_strict_lint_ratchet(cfg, REPO_ROOT).passed


def test_diff_guard_zero_caller_pub_symbol_ratchet(tmp_path: Path) -> None:
    def write(rel: str, body: str) -> None:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding="utf-8")

    # Internal crate `alfars-core`: defines orphan pub fn, test-only pub fn, reexported-only pub struct,
    # pub(crate) helper, and wired pub fn called from another crate.
    write(
        "crates/alfars-core/src/lib.rs",
        "pub mod api;\npub use api::ReexportedOnly;\n",
    )
    write(
        "crates/alfars-core/src/api.rs",
        """\
pub fn orphan_zero_caller() -> i32 { 1 }
pub fn tested_only_caller() -> i32 { 2 }
pub struct ReexportedOnly;
pub(crate) fn internal_helper() -> i32 { 3 }
pub fn wired_prod_api() -> i32 { 4 }
pub fn moved_existing_api() -> i32 { 5 }
#[cfg(test)]
pub fn cfg_test_helper() -> i32 { 6 }
""",
    )
    # Cross-file test-only reference MUST NOT satisfy production caller requirement.
    write(
        "crates/alfars-core/tests/api_test.rs",
        "fn t() { let _ = alfars_core::api::tested_only_caller(); }\n",
    )
    # Real cross-file production caller for `wired_prod_api`.
    write(
        "crates/alfars-lab/src/consumer.rs",
        "pub fn use_it() -> i32 { alfars_core::api::wired_prod_api() }\n",
    )
    # L4 public surface crate (`alfars-py`) is exempt from zero-caller guard.
    write(
        "crates/alfars-py/src/surface.rs",
        "pub fn py_entrypoint() -> i32 { 99 }\n",
    )
    # Feature-gated testkit helper is exempt.
    write(
        "crates/alfars-data/src/testkit.rs",
        "pub fn synthetic_fixture() -> i32 { 0 }\n",
    )

    cfg = {
        "unsafe_audit": {"allowed_files": {}},
        "diff_guard": {
            "skip_zero_caller_crates": ["alfars", "alfars-py", "alfars-cli", "alfars-server"]
        },
    }
    added = [
        ("crates/alfars-core/src/api.rs", 1, "pub fn orphan_zero_caller() -> i32 { 1 }"),
        ("crates/alfars-core/src/api.rs", 2, "pub fn tested_only_caller() -> i32 { 2 }"),
        ("crates/alfars-core/src/api.rs", 3, "pub struct ReexportedOnly;"),
        ("crates/alfars-core/src/api.rs", 4, "pub(crate) fn internal_helper() -> i32 { 3 }"),
        ("crates/alfars-core/src/api.rs", 5, "pub fn wired_prod_api() -> i32 { 4 }"),
        ("crates/alfars-core/src/api.rs", 6, "pub fn moved_existing_api() -> i32 { 5 }"),
        ("crates/alfars-core/src/api.rs", 8, "pub fn cfg_test_helper() -> i32 { 6 }"),
        ("crates/alfars-py/src/surface.rs", 1, "pub fn py_entrypoint() -> i32 { 99 }"),
        ("crates/alfars-data/src/testkit.rs", 1, "pub fn synthetic_fixture() -> i32 { 0 }"),
    ]
    findings = cp.scan_added_prod_lines(
        added, cfg, tmp_path, removed_pub_idents={"moved_existing_api"}
    )
    joined = "\n".join(findings)
    assert len(findings) == 3, findings
    assert "new pub symbol 'orphan_zero_caller' has 0 cross-file production callers" in joined
    assert "new pub symbol 'tested_only_caller' has 0 cross-file production callers" in joined
    assert "new pub symbol 'ReexportedOnly' has 0 cross-file production callers" in joined
    assert "internal_helper" not in joined
    assert "wired_prod_api" not in joined
    assert "moved_existing_api" not in joined
    assert "cfg_test_helper" not in joined
    assert "py_entrypoint" not in joined
    assert "synthetic_fixture" not in joined


def test_diff_guard_rejects_bare_allow_and_accepts_reasoned_allow(tmp_path: Path) -> None:
    demo = tmp_path / "crates" / "alfars-lab" / "src" / "allows.rs"
    demo.parent.mkdir(parents=True)
    demo.write_text(
        """\
#![allow(clippy::too_many_arguments)]
#[allow(dead_code)]
fn bad_single() {}
#[allow(dead_code, reason = "pending B5 wiring")]
fn good_single() {}
#[allow(
    clippy::too_many_arguments,
    reason = "matches spec https://example.com/spec"
)]
fn good_multiline() {}
// #[allow(dead_code)]
#[cfg(test)]
mod tests {
    #[allow(dead_code)]
    fn test_only() {}
}
""",
        encoding="utf-8",
    )

    cfg = {"unsafe_audit": {"allowed_files": {}}}
    added = [
        ("crates/alfars-lab/src/allows.rs", 1, "#![allow(clippy::too_many_arguments)]"),
        ("crates/alfars-lab/src/allows.rs", 2, "#[allow(dead_code)]"),
        ("crates/alfars-lab/src/allows.rs", 4, '#[allow(dead_code, reason = "pending B5 wiring")]'),
        ("crates/alfars-lab/src/allows.rs", 6, "#[allow("),
        ("crates/alfars-lab/src/allows.rs", 11, "// #[allow(dead_code)]"),
        ("crates/alfars-lab/src/allows.rs", 14, "    #[allow(dead_code)]"),
    ]
    findings = cp.scan_added_prod_lines(added, cfg, tmp_path)
    joined = "\n".join(findings)
    assert len(findings) == 2, findings
    assert ":1 [bare_allow]" in joined
    assert ":2 [bare_allow]" in joined
    assert ":4 " not in joined
    assert ":6 " not in joined
    assert ":11 " not in joined
    assert ":14 " not in joined


def test_repo_structural_hygiene_config_and_clean_workspace() -> None:
    cfg = cp.load_config(REPO_ROOT / "tools" / "policy.toml")
    assert cfg["structural_hygiene"]["max_prod_loc"] == 1550
    res = cp.check_structural_hygiene(cfg, REPO_ROOT)
    assert res.passed, res.findings


def test_structural_hygiene_passes_clean_and_rejects_all_five_violations(tmp_path: Path) -> None:
    def write(rel: str, body: str) -> None:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding="utf-8")

    cfg = {"structural_hygiene": {"max_prod_loc": 20}}

    # Clean Rust 2024 layout:
    # - `<name>.rs` + `<name>/{a, b}.rs` (>= 2 siblings)
    # - explicit `pub use` re-exports
    # - comments/strings mentioning `#[path = ...]` or `pub use *` must not false-positive
    # - `#[cfg(test)] mod tests { use super::*; ... }` tail exceeding max_prod_loc is exempt
    # - `tests.rs` and `#![cfg(test)]` files exceeding max_prod_loc are exempt
    write(
        "crates/alfars-ok/src/lib.rs",
        "pub mod engine;\n#[cfg(test)]\nmod tests;\n#[cfg(test)]\nmod extra_test_mod;\n",
    )
    write(
        "crates/alfars-ok/src/engine.rs",
        'mod a;\nmod b;\npub use a::alpha;\npub use b::beta;\n// pub use a::*;\nconst DOC: &str = "#[path = \\"ignored.rs\\"]";\n',
    )
    write(
        "crates/alfars-ok/src/engine/a.rs",
        "pub fn alpha() -> i32 { 1 }\n\n#[cfg(test)]\nmod tests {\n    pub use super::*;\n"
        + "    fn t() {}\n" * 25
        + "}\n",
    )
    write("crates/alfars-ok/src/engine/b.rs", "pub fn beta() -> i32 { 2 }\n")
    write("crates/alfars-ok/src/tests.rs", "fn big_test() {}\n" * 30)
    write("crates/alfars-ok/src/extra_test_mod.rs", "#![cfg(test)]\n" + "fn t() {}\n" * 30)

    clean_res = cp.check_structural_hygiene(cfg, tmp_path)
    assert clean_res.passed, clean_res.findings

    # Now introduce all 5 forbidden structural-hygiene violations:
    # 1. `mod.rs` under `crates/*/src/**`
    write("crates/alfars-bad/src/legacy_style/mod.rs", "pub fn a() {}\n")
    write("crates/alfars-bad/src/legacy_style/other.rs", "pub fn b() {}\n")
    # 2. `#[path = ...]` attribute in crates/**/*.rs
    write("crates/alfars-bad/tests/custom.rs", '#[path = "shared.rs"]\nmod shared;\n')
    # 3. Production `pub use *` glob re-export (single-line and braced)
    write(
        "crates/alfars-bad/src/facade.rs",
        "mod sub;\npub use sub::*;\npub(crate) use sub::{foo, *};\n",
    )
    # 4. Single-file subdirectory (`only_one/` with 1 `.rs` and 0 subdirs)
    write("crates/alfars-bad/src/only_one/lonely.rs", "pub fn alone() {}\n")
    # 5. Non-test production file exceeding max_prod_loc (21 prod lines > 20)
    write("crates/alfars-bad/src/monolith.rs", "pub fn f() {}\n" * 21)

    bad_res = cp.check_structural_hygiene(cfg, tmp_path)
    assert not bad_res.passed
    joined = "\n".join(bad_res.findings)
    assert "crates/alfars-bad/src/legacy_style/mod.rs: forbidden `mod.rs`" in joined
    assert "crates/alfars-bad/tests/custom.rs:1: forbidden `#[path = ...]` attribute" in joined
    assert "crates/alfars-bad/src/facade.rs:2: forbidden production wildcard re-export" in joined
    assert "crates/alfars-bad/src/facade.rs:3: forbidden production wildcard re-export" in joined
    assert "crates/alfars-bad/src/only_one/: single-file subdirectory containing only `lonely.rs`" in joined
    assert "crates/alfars-bad/src/monolith.rs: 21 prod LOC exceeds structural_hygiene.max_prod_loc (20)" in joined
    assert "alfars-ok" not in joined
