"""Exercise real resource ownership without fabricating market observations."""

import pytest

from alfars import AlfarsLab


def test_local_mine_close_rejects_retained_namespaces():
    lab = AlfarsLab.from_env()
    factors = lab.factor
    cluster = lab.cluster
    universe = lab.universe
    lab.close()
    lab.close()
    for operation in (
        factors.profile,
        lambda: cluster.workers(maximum=1),
        lambda: universe.current,
        lambda: lab.epoch,
        lab.telemetry,
        lab.watchdog,
        lambda: lab.factor,
        lambda: lab.set_cutoff("2024-06-14"),
    ):
        with pytest.raises(RuntimeError, match="Lab is closed"):
            operation()


def test_local_mine_context_closes_after_exception():
    lab = AlfarsLab.from_env()
    with pytest.raises(ValueError, match="caller failure"), lab as opened:
        assert opened is lab
        raise ValueError("caller failure")
    with pytest.raises(RuntimeError, match="Lab is closed"):
        lab.__enter__()
