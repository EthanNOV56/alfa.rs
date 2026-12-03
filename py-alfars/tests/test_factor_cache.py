"""Tests for Step 2 content-addressed research factor disk cache (`.afac` v1):
- Bit-exact round-trip across `eval_many` <-> `eval` (shared cache files) and `postprocess`
- Cold-session `postprocess` cache hit bypassing `daily_basic` Pool load
- Deterministic invalidation on upstream mutations:
  1) `hive/daily` price mutation invalidates raw cache
  2) `hive/daily_basic` `circ_mv` mutation invalidates postprocess cache
  3) `pit/index_member_all` Shenwan PIT snapshot refresh invalidates postprocess cache
  4) `cutoff` and `PostprocessConfig` knob changes produce distinct keys
  5) Pre-`observed_at` historical cutoff still fails closed with `cache_dir` set
- Fail-closed tamper/corruption detection (payload bit-flip, truncation, cross-key swap)
- Pre-allocation `max_bytes` admission on cache read (`MemoryError`)
- Carbon Round-2 N1 scale-invariance (`1e-15`-scaled non-collinear vs collinear factor)

NOTE: Uses constructed mathematical fixtures (not real market evidence).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import alfars as al
from tests.test_factor_postprocess import _write_postprocess_fixture


def _open_lab(cfg: Path, cutoff: str = "2024-03-15") -> al.AlfarsLab:
    lab = al.AlfarsLab.from_config(str(cfg))
    lab.set_budget(max_bytes=2 * 1024**3, max_threads=4)
    lab.set_cutoff(cutoff)
    lab.set_data_range("2024-01-02", "2024-02-12")
    return lab


def _afac_files(cache_dir: Path, prefix: str) -> list[Path]:
    return sorted(cache_dir.glob(f"{prefix}_*.afac"))


def _assert_factor_bit_equal(a: al.Factor, b: al.Factor) -> None:
    assert a.deterministic_fingerprint == b.deterministic_fingerprint
    assert a.normalization == b.normalization
    va = np.asarray(a.values, dtype=np.float64)
    vb = np.asarray(b.values, dtype=np.float64)
    assert va.shape == vb.shape
    np.testing.assert_array_equal(np.isnan(va), np.isnan(vb))
    fin = ~np.isnan(va)
    np.testing.assert_array_equal(va[fin].view(np.uint64), vb[fin].view(np.uint64))


def test_factor_cache_roundtrip_invalidation_tamper_and_budget(tmp_path: Path) -> None:
    data_root = tmp_path / "tushare"
    cfg = _write_postprocess_fixture(data_root, n_days=30, n_assets=24)
    cache_dir = tmp_path / "factor_cache"

    expr1 = "1d:close / ts_delay(1d:close, 1) - 1"
    expr2 = "ts_mean(1d:volume, 3) / (1d:volume + 1e-6)"

    # 1. Populate raw cache via eval_many, then verify single `eval` shares exact same .afac file.
    with _open_lab(cfg) as lab:
        res = lab.factor.eval_many(
            [("ret1", expr1), ("vol3", expr2)],
            cache_dir=cache_dir,
        )
        assert res["succeeded"] == 2
        f1_many = res["factors"]["ret1"]
        f2_many = res["factors"]["vol3"]
        raw_files = _afac_files(cache_dir, "raw")
        assert len(raw_files) == 2

        f1_single = lab.factor.eval(expr1, cache_dir=cache_dir)
        f2_single = lab.factor.eval(expr2, cache_dir=cache_dir)
        assert len(_afac_files(cache_dir, "raw")) == 2
        _assert_factor_bit_equal(f1_many, f1_single)
        _assert_factor_bit_equal(f2_many, f2_single)

        # Postprocess cache miss -> write -> warm hit.
        pp1 = lab.factor.postprocess(
            f1_single,
            winsorize="mad",
            industry="sw_l1",
            size="log_circ_mv",
            weights="ols",
            missing_industry="drop",
            standardize="zscore",
            cache_dir=cache_dir,
        )
        pp_files = _afac_files(cache_dir, "pp")
        assert len(pp_files) == 1
        pp1_warm = lab.factor.postprocess(
            f1_single,
            winsorize="mad",
            industry="sw_l1",
            size="log_circ_mv",
            weights="ols",
            missing_industry="drop",
            standardize="zscore",
            cache_dir=cache_dir,
        )
        assert len(_afac_files(cache_dir, "pp")) == 1
        _assert_factor_bit_equal(pp1, pp1_warm)

        # Config change produces distinct cache entry.
        pp1_l2 = lab.factor.postprocess(
            f1_single,
            winsorize="mad",
            industry="sw_l2",
            size="log_circ_mv",
            weights="ols",
            missing_industry="drop",
            standardize="zscore",
            cache_dir=cache_dir,
        )
        assert len(_afac_files(cache_dir, "pp")) == 2
        assert pp1_l2.deterministic_fingerprint != pp1.deterministic_fingerprint

        # N1: Micro-scale non-collinear factor (1e-15 scale) preserves Rank/RankGauss
        # dispersion instead of collapsing to 0.0, while collinear 1e-15*log(circ_mv) -> 0.0.
        tiny_expr = "(1d:close / ts_delay(1d:close, 1) - 1) * 1e-15"
        f_tiny = lab.factor.eval(tiny_expr)
        pp_tiny_rg = lab.factor.postprocess(
            f_tiny,
            winsorize=None,
            industry="sw_l1",
            size="log_circ_mv",
            standardize="rank_gauss",
        )
        tiny_vals = np.asarray(pp_tiny_rg.values, dtype=np.float64)[3:]
        tiny_fin = tiny_vals[np.isfinite(tiny_vals)]
        assert tiny_fin.size > 0
        assert float(np.std(tiny_fin)) > 0.5

        f_tiny_mv = lab.factor.eval("log(1d:circ_mv) * 1e-15")
        pp_tiny_mv = lab.factor.postprocess(
            f_tiny_mv,
            winsorize=None,
            industry="sw_l1",
            size="log_circ_mv",
            standardize="rank_gauss",
        )
        tiny_mv_vals = np.asarray(pp_tiny_mv.values, dtype=np.float64)[1:]
        assert float(np.max(np.abs(tiny_mv_vals[np.isfinite(tiny_mv_vals)]))) == 0.0

    # 2. Brand-new cold session hits BOTH raw and postprocess disk cache bit-identically.
    with _open_lab(cfg) as lab_cold:
        f1_cold = lab_cold.factor.eval(expr1, cache_dir=cache_dir)
        _assert_factor_bit_equal(f1_many, f1_cold)
        pp1_cold = lab_cold.factor.postprocess(
            f1_cold,
            winsorize="mad",
            industry="sw_l1",
            size="log_circ_mv",
            weights="ols",
            missing_industry="drop",
            standardize="zscore",
            cache_dir=cache_dir,
        )
        _assert_factor_bit_equal(pp1, pp1_cold)
        assert len(_afac_files(cache_dir, "raw")) == 2
        assert len(_afac_files(cache_dir, "pp")) == 2

        # Budget admission on cache read: max_bytes=1 must raise MemoryError BEFORE decoding.
        with pytest.raises(MemoryError):
            lab_cold.factor.eval(expr1, max_bytes=1, cache_dir=cache_dir)
        with pytest.raises(MemoryError):
            lab_cold.factor.postprocess(f1_cold, max_bytes=1, cache_dir=cache_dir)

        # Distinct valid cutoff produces a separate cache entry (cutoff is part of the key).
        pp_other_cutoff = lab_cold.factor.postprocess(
            f1_cold,
            winsorize="mad",
            industry="sw_l1",
            size="log_circ_mv",
            weights="ols",
            missing_industry="drop",
            standardize="zscore",
            cutoff="2024-02-20",
            cache_dir=cache_dir,
        )
        _assert_factor_bit_equal(pp1, pp_other_cutoff)
        assert len(_afac_files(cache_dir, "pp")) == 3

        # Lookahead cutoff (before factor end date) still fails closed even with cache_dir set.
        with pytest.raises((ValueError, RuntimeError)):
            lab_cold.factor.postprocess(
                f1_cold,
                cutoff="2024-02-01",
                cache_dir=cache_dir,
            )

    # 3. Tamper & corruption fail-closed checks on a copied cache directory.
    tamper_dir = tmp_path / "tamper_cache"
    tamper_dir.mkdir()
    for p in cache_dir.glob("*.afac"):
        (tamper_dir / p.name).write_bytes(p.read_bytes())

    raw_target = _afac_files(tamper_dir, "raw")[0]
    raw_bytes = bytearray(raw_target.read_bytes())
    raw_bytes[-1] ^= 0xFF  # Flip final payload bit
    raw_target.write_bytes(bytes(raw_bytes))

    with _open_lab(cfg) as lab_t, pytest.raises(RuntimeError, match="SHA-256 integrity mismatch"):
        # One of expr1/expr2 maps to raw_target; evaluate both to hit the tampered file.
        lab_t.factor.eval(expr1, cache_dir=tamper_dir)
        lab_t.factor.eval(expr2, cache_dir=tamper_dir)

    # Cross-key file swap check: rotate every pp file's contents to another key's filename.
    swap_dir = tmp_path / "swap_cache"
    swap_dir.mkdir()
    pp_list = _afac_files(cache_dir, "pp")
    for idx, p in enumerate(pp_list):
        (swap_dir / p.name).write_bytes(pp_list[(idx + 1) % len(pp_list)].read_bytes())
    with _open_lab(cfg) as lab_s, pytest.raises(RuntimeError, match="key mismatch"):
        lab_s.factor.postprocess(
            f1_cold,
            winsorize="mad",
            industry="sw_l1",
            size="log_circ_mv",
            weights="ols",
            missing_industry="drop",
            standardize="zscore",
            cache_dir=swap_dir,
        )

    # Truncated file check.
    trunc_dir = tmp_path / "trunc_cache"
    trunc_dir.mkdir()
    for p in pp_list:
        (trunc_dir / p.name).write_bytes(p.read_bytes()[:40])
    with _open_lab(cfg) as lab_tr, pytest.raises(RuntimeError, match="truncated header"):
        lab_tr.factor.postprocess(
            f1_cold,
            winsorize="mad",
            industry="sw_l1",
            size="log_circ_mv",
            weights="ols",
            missing_industry="drop",
            standardize="zscore",
            cache_dir=trunc_dir,
        )

    # 4. Invalidation on upstream `hive/daily_basic` `circ_mv` mutation (Carbon N2).
    db_file = sorted((data_root / "hive" / "daily_basic").glob("trade_date=*/*.parquet"))[5]
    db_tbl = pq.read_table(db_file)
    old_mv = db_tbl.column("circ_mv").to_pylist()
    new_mv = [v * (3.0 if i % 2 == 0 else 0.5) for i, v in enumerate(old_mv)]
    db_mut = db_tbl.set_column(
        db_tbl.schema.get_field_index("circ_mv"), "circ_mv", pa.array(new_mv)
    )
    pq.write_table(db_mut, db_file)

    with _open_lab(cfg) as lab_mv:
        # Raw expr1 does NOT read daily_basic -> raw cache STILL hits!
        f1_still_hit = lab_mv.factor.eval(expr1, cache_dir=cache_dir)
        assert len(_afac_files(cache_dir, "raw")) == 2
        _assert_factor_bit_equal(f1_many, f1_still_hit)

        # Postprocess DOES read circ_mv -> MUST invalidate and recompute!
        pp_after_mv = lab_mv.factor.postprocess(
            f1_still_hit,
            winsorize="mad",
            industry="sw_l1",
            size="log_circ_mv",
            weights="ols",
            missing_industry="drop",
            standardize="zscore",
            cache_dir=cache_dir,
        )
        assert len(_afac_files(cache_dir, "pp")) == 4
        assert pp_after_mv.deterministic_fingerprint != pp1.deterministic_fingerprint

    # 5. Invalidation on PIT Shenwan snapshot refresh (Carbon N2).
    # Move Asset 1 from L2 801011.SI (L1 801010.SI) into L2 801032.SI (L1 801030.SI)
    # via a newer PIT observed_at version before cutoff.
    pit_dir = data_root / "pit" / "index_member_all" / "checkpoint"
    new_obs = "20240302T000000000000000Z"
    u1_dir = pit_dir / "_file=l2_801011.SI_Y.parquet"
    old_u1 = pq.read_table(next(u1_dir.glob("observed_at=*/data.parquet")))
    keep_mask = [c != "000002.SZ" for c in old_u1.column("ts_code").to_pylist()]
    new_u1 = old_u1.filter(pa.array(keep_mask))
    (u1_dir / f"observed_at={new_obs}").mkdir(parents=True, exist_ok=True)
    pq.write_table(new_u1, u1_dir / f"observed_at={new_obs}" / "data.parquet")

    u2_dir = pit_dir / "_file=l2_801032.SI_Y.parquet"
    old_u2 = pq.read_table(next(u2_dir.glob("observed_at=*/data.parquet")))
    extra_row = pa.table(
        {
            "l1_code": pa.array(["801030.SI"], type=pa.string()),
            "l2_code": pa.array(["801032.SI"], type=pa.string()),
            "ts_code": pa.array(["000002.SZ"], type=pa.string()),
            "in_date": pa.array([20100101], type=pa.int64()),
            "out_date": pa.array([None], type=pa.int64()),
            "is_new": pa.array(["Y"], type=pa.string()),
            "observed_at": pa.array([new_obs], type=pa.string()),
        }
    )
    new_u2 = pa.concat_tables([old_u2, extra_row])
    (u2_dir / f"observed_at={new_obs}").mkdir(parents=True, exist_ok=True)
    pq.write_table(new_u2, u2_dir / f"observed_at={new_obs}" / "data.parquet")

    with _open_lab(cfg) as lab_pit:
        pp_after_pit = lab_pit.factor.postprocess(
            f1_still_hit,
            winsorize="mad",
            industry="sw_l1",
            size="log_circ_mv",
            weights="ols",
            missing_industry="drop",
            standardize="zscore",
            cache_dir=cache_dir,
        )
        assert len(_afac_files(cache_dir, "pp")) == 5
        assert pp_after_pit.deterministic_fingerprint != pp_after_mv.deterministic_fingerprint

    # 6. Invalidation on upstream `hive/daily` price mutation.
    daily_file = sorted((data_root / "hive" / "daily").glob("trade_date=*/*.parquet"))[8]
    d_tbl = pq.read_table(daily_file)
    old_c = d_tbl.column("close").to_pylist()
    new_c = [v * 1.37 for v in old_c]
    d_mut = d_tbl.set_column(d_tbl.schema.get_field_index("close"), "close", pa.array(new_c))
    pq.write_table(d_mut, daily_file)

    with _open_lab(cfg) as lab_price:
        f1_after_price = lab_price.factor.eval(expr1, cache_dir=cache_dir)
        assert len(_afac_files(cache_dir, "raw")) == 3
        assert f1_after_price.deterministic_fingerprint != f1_many.deterministic_fingerprint


def test_factor_cache_carbon_round1_regressions(tmp_path: Path) -> None:
    """Locks every Carbon Round-1 finding (`F1`..`F5`):
    - F1: `lab.set_universe(...)` session filter never collides with unfiltered supply
    - F2: `eval` vs `eval_many` vs partial-hit `eval_many` produce identical
      `deterministic_fingerprint` and share `pp_*.afac` with zero spurious misses
    - F3: `_fetch_state.json` `pending_run` blocks cached `eval` & `postprocess`;
      `code_change_catalog` presence produces distinct `raw_*.afac` & `pp_*.afac` keys
    - F4: `eval_many` accounts cumulative retained `FactorValueRecord` RAM and raises
      `MemoryError` (never swallowing into `failures`), while streaming `on_result` fits
    - F5.1: `WinsorizeSpec::Sigma` is strictly scale-invariant down to `1e-10`
    """
    data_root = tmp_path / "tushare"
    cfg = _write_postprocess_fixture(data_root, n_days=30, n_assets=24)
    cache_dir = tmp_path / "c1"

    expr1 = "1d:close / ts_delay(1d:close, 1) - 1"
    expr2 = "ts_mean(1d:volume, 3) / (1d:volume + 1e-6)"

    # F2: Cohort-invariant fingerprints across direct eval, full batch, partial batch, and postprocess.
    with _open_lab(cfg) as lab:
        res_batch = lab.factor.eval_many([("ret1", expr1), ("vol3", expr2)], cache_dir=cache_dir)
        f1_batch = res_batch["factors"]["ret1"]
        f2_batch = res_batch["factors"]["vol3"]
        f1_direct = lab.factor.eval(expr1)
        f2_direct = lab.factor.eval(expr2)
        assert f1_direct.deterministic_fingerprint == f1_batch.deterministic_fingerprint
        assert f2_direct.deterministic_fingerprint == f2_batch.deterministic_fingerprint
        _assert_factor_bit_equal(f1_direct, f1_batch)
        _assert_factor_bit_equal(f2_direct, f2_batch)

        raw_files_before = _afac_files(cache_dir, "raw")
        assert len(raw_files_before) == 2
        f1_cached = lab.factor.eval(expr1, cache_dir=cache_dir)
        assert f1_cached.deterministic_fingerprint == f1_direct.deterministic_fingerprint
        pp_from_batch = lab.factor.postprocess(f1_batch, cache_dir=cache_dir)
        assert len(_afac_files(cache_dir, "pp")) == 1
        # Calling postprocess on direct uncached eval(expr1) MUST hit the exact same pp_*.afac!
        pp_from_direct = lab.factor.postprocess(f1_direct, cache_dir=cache_dir)
        assert len(_afac_files(cache_dir, "pp")) == 1
        _assert_factor_bit_equal(pp_from_batch, pp_from_direct)

    # Even when expr1 is evaluated uncached in a brand-new Lab session (distinct Pool DataVersion
    # timestamp & no `volume` column loaded), postprocess MUST still hit the exact same pp_*.afac!
    with _open_lab(cfg) as lab_other:
        f1_other = lab_other.factor.eval(expr1)
        pp_from_other = lab_other.factor.postprocess(f1_other, cache_dir=cache_dir)
        assert len(_afac_files(cache_dir, "pp")) == 1
        _assert_factor_bit_equal(pp_from_batch, pp_from_other)

        # F5.1: WinsorizeSpec::Sigma scale invariance down to 1e-10.
        f_cubed = lab_other.factor.eval("pow(1d:close / ts_delay(1d:close, 1) - 1, 3)")
        f_cubed_tiny = lab_other.factor.eval("pow(1d:close / ts_delay(1d:close, 1) - 1, 3) * 1e-10")
        pp_sig = lab_other.factor.postprocess(
            f_cubed,
            winsorize=("sigma", 1.2),
            industry="sw_l1",
            size="log_circ_mv",
            standardize="zscore",
        )
        pp_sig_tiny = lab_other.factor.postprocess(
            f_cubed_tiny,
            winsorize=("sigma", 1.2),
            industry="sw_l1",
            size="log_circ_mv",
            standardize="zscore",
        )
        v1 = np.asarray(pp_sig.values, dtype=np.float64)[3:]
        v2 = np.asarray(pp_sig_tiny.values, dtype=np.float64)[3:]
        fin = np.isfinite(v1) & np.isfinite(v2)
        assert fin.any()
        assert float(np.max(np.abs(v1[fin] - v2[fin]))) < 1e-12

    # Partial hit test on a fresh cache containing only expr1: cohort-projected fields match.
    partial_dir = tmp_path / "partial_cache"
    with _open_lab(cfg) as lab:
        lab.factor.eval(expr1, cache_dir=partial_dir)
        assert len(_afac_files(partial_dir, "raw")) == 1
        res_partial = lab.factor.eval_many(
            [("ret1", expr1), ("vol3", expr2)], cache_dir=partial_dir
        )
        f2_partial_direct = lab.factor.eval(expr2)
        assert res_partial["factors"]["vol3"].deterministic_fingerprint == (
            f2_partial_direct.deterministic_fingerprint
        )
        _assert_factor_bit_equal(res_partial["factors"]["vol3"], f2_partial_direct)

    # F1: Session `lab.set_universe(...)` filter must never collide with full 24-stock supply.
    f1_cache = tmp_path / "f1_universe_cache"
    cs_expr = "cs_rank(1d:close)"
    with _open_lab(cfg) as lab:
        full_uncached = lab.factor.eval(cs_expr)
        full_cached = lab.factor.eval(cs_expr, cache_dir=f1_cache)
        assert np.asarray(full_cached.values).shape == (30, 24)
        _assert_factor_bit_equal(full_uncached, full_cached)

        lab.set_universe("symbol in ('000001.SZ','000002.SZ','000003.SZ')")
        sub_uncached = lab.factor.eval(cs_expr)
        sub_cached = lab.factor.eval(cs_expr, cache_dir=f1_cache)
        assert np.asarray(sub_uncached.values).shape == (30, 3)
        assert np.asarray(sub_cached.values).shape == (30, 3)
        _assert_factor_bit_equal(sub_uncached, sub_cached)
        assert len(_afac_files(f1_cache, "raw")) == 2

    # Reverse order: subset cached first must not poison full 24-stock query.
    f1_rev_cache = tmp_path / "f1_rev_cache"
    with _open_lab(cfg) as lab:
        lab.set_universe("symbol in ('000001.SZ','000002.SZ','000003.SZ')")
        sub_first = lab.factor.eval(cs_expr, cache_dir=f1_rev_cache)
        assert np.asarray(sub_first.values).shape == (30, 3)
    with _open_lab(cfg) as lab:
        full_second = lab.factor.eval(cs_expr, cache_dir=f1_rev_cache)
        assert np.asarray(full_second.values).shape == (30, 24)
        _assert_factor_bit_equal(full_uncached, full_second)
        assert len(_afac_files(f1_rev_cache, "raw")) == 2

    # F3.2: `code_change_catalog = "cn_ashare_v1"` vs omitted must produce distinct cache keys.
    cfg_ccc = tmp_path / "postprocess_ccc.toml"
    cfg_text = cfg.read_text(encoding="utf-8")
    assert "code_change_catalog" not in cfg_text
    cfg_ccc_text = cfg_text.replace(
        f"params = {{ root = '{data_root}' }}",
        f"params = {{ root = '{data_root}', code_change_catalog = 'cn_ashare_v1' }}",
    )
    if cfg_ccc_text == cfg_text:
        cfg_ccc_text = cfg_text.replace(
            f'params = {{ root = "{data_root}" }}',
            f'params = {{ root = "{data_root}", code_change_catalog = "cn_ashare_v1" }}',
        )
    assert "code_change_catalog" in cfg_ccc_text
    cfg_ccc.write_text(cfg_ccc_text, encoding="utf-8")

    ccc_cache = tmp_path / "ccc_cache"
    with _open_lab(cfg) as lab_a:
        fa = lab_a.factor.eval(expr1, cache_dir=ccc_cache)
        lab_a.factor.postprocess(fa, cache_dir=ccc_cache)
    with _open_lab(cfg_ccc) as lab_b:
        fb = lab_b.factor.eval(expr1, cache_dir=ccc_cache)
        lab_b.factor.postprocess(fb, cache_dir=ccc_cache)
    assert len(_afac_files(ccc_cache, "raw")) == 2
    assert len(_afac_files(ccc_cache, "pp")) == 2

    # F3.1: Mid-session `_fetch_state.json` `pending_run` MUST block cached `eval` AND `postprocess`
    # even when `lab_p` is already open and `source_digest_cache` is already warm.
    state_path = data_root / "_fetch_state.json"
    orig_state = state_path.read_text(encoding="utf-8")
    with _open_lab(cfg) as lab_p:
        # Warm the session's source_digest_cache with valid hits first.
        _ = lab_p.factor.eval(expr1, cache_dir=cache_dir)
        _ = lab_p.factor.postprocess(f1_direct, cache_dir=cache_dir)
        try:
            st = json.loads(orig_state)
            st["tables"]["daily"]["pending_run"] = {"run_id": "in-flight-test"}
            state_path.write_text(json.dumps(st), encoding="utf-8")
            with pytest.raises(RuntimeError, match="pending run"):
                lab_p.factor.eval(expr1, cache_dir=cache_dir)
            with pytest.raises(RuntimeError, match="pending run"):
                lab_p.factor.postprocess(f1_direct, cache_dir=cache_dir)
        finally:
            state_path.write_text(orig_state, encoding="utf-8")

    # F4: Cumulative retained RAM admission & `MemoryError` propagation in `eval_many`.
    f4_cache = tmp_path / "f4_cache"
    items_16 = [(f"f{i}", f"1d:close / ts_delay(1d:close, 1) - {i * 0.001:.4f}") for i in range(16)]
    with _open_lab(cfg) as lab:
        res_pop = lab.factor.eval_many(items_16, batch_size=16, cache_dir=f4_cache)
        assert res_pop["succeeded"] == 16
        assert len(_afac_files(f4_cache, "raw")) == 16

    # Cap too small even for 1 factor -> MUST raise MemoryError (never swallow into failures).
    with _open_lab(cfg) as lab_tiny, pytest.raises(MemoryError):
        lab_tiny.factor.eval_many(items_16, batch_size=16, max_bytes=1, cache_dir=f4_cache)

    # Cap large enough for ~1 factor (single eval fits) but NOT 16 retained factors simultaneously:
    # `on_result=None` MUST raise MemoryError; streaming `on_result=cb` MUST succeed for all 16.
    one_factor_cap = 160_000
    with _open_lab(cfg) as lab_one:
        single_ok = lab_one.factor.eval(
            items_16[0][1], max_bytes=one_factor_cap, cache_dir=f4_cache
        )
        assert np.asarray(single_ok.values).shape == (30, 24)
    with _open_lab(cfg) as lab_ret, pytest.raises(MemoryError):
        lab_ret.factor.eval_many(
            items_16, batch_size=16, on_result=None, max_bytes=one_factor_cap, cache_dir=f4_cache
        )
    streamed: list[str] = []
    with _open_lab(cfg) as lab_stream:
        res_stream = lab_stream.factor.eval_many(
            items_16,
            batch_size=16,
            on_result=lambda k, fac, err: streamed.append(k) if err is None else None,
            max_bytes=one_factor_cap,
            cache_dir=f4_cache,
        )
        assert res_stream["succeeded"] == 16
        assert len(streamed) == 16
