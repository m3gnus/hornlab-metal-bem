"""Multi-source admission must precede mesh work and native discovery."""

from types import SimpleNamespace

import numpy as np
import pytest

import hornlab_metal_bem as bem
from hornlab_metal_bem import sweep


def _unexpected(*args, **kwargs):
    pytest.fail("unsupported multi-source request reached setup")


class _ReachedMesh(Exception):
    pass


def test_public_bm_multi_source_is_admitted(monkeypatch):
    """Burton-Miller batches share one operator like the other formulations:
    admission lets them through to mesh resolution."""

    def reached(*args, **kwargs):
        raise _ReachedMesh

    monkeypatch.setattr(bem, "_resolve_mesh", reached)
    with pytest.raises(_ReachedMesh):
        bem.solve_multi_source(
            object(), [{2: 1.0}, {3: 1.0}],
            bem.SolveConfig(formulation="burton_miller"), [100.0],
        )


def test_one_bm_source_keeps_single_source_route(monkeypatch):
    calls = []
    sentinel = object()

    def single(mesh, frequencies, frame, config):
        calls.append(config)
        return sentinel

    monkeypatch.setattr(sweep, "run_sweep_native_metal", single)
    result = sweep.run_sweep_native_metal_multi_source(
        object(), np.array([100.0]), object(),
        bem.SolveConfig(formulation="burton_miller"), [{2: 1.0}],
    )
    assert result == [sentinel]
    assert calls[0].velocity_sources == {2: 1.0}
    assert calls[0].formulation == "burton_miller"


def test_capabilities_no_longer_refuse_bm_multi_source():
    refusals = bem.capabilities()["features"]["formulation"]["refuses"]
    assert "bm_multi_source" not in {r["id"] for r in refusals}
