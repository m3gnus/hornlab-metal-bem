"""Multi-source admission must precede mesh work and native discovery."""

from types import SimpleNamespace

import numpy as np
import pytest

import hornlab_metal_bem as bem
from hornlab_metal_bem import sweep


def _unexpected(*args, **kwargs):
    pytest.fail("unsupported multi-source request reached setup")


def test_public_bm_multi_source_refuses_before_mesh_or_runtime(monkeypatch):
    monkeypatch.setattr(bem, "_resolve_mesh", _unexpected)
    monkeypatch.setattr(sweep, "_discover_runtime_smoke_cached", _unexpected)
    with pytest.raises(ValueError, match="independent sources.*sequential"):
        bem.solve_multi_source(
            object(), [{2: 1.0}, {3: 1.0}],
            bem.SolveConfig(formulation="burton_miller"), [100.0],
        )


def test_direct_bm_multi_source_refuses_before_runtime(monkeypatch):
    monkeypatch.setattr(sweep, "_discover_runtime_smoke_cached", _unexpected)
    with pytest.raises(ValueError, match="independent sources.*sequential"):
        sweep.run_sweep_native_metal_multi_source(
            SimpleNamespace(physical_tags=np.array([2, 3])), np.array([100.0]),
            object(), bem.SolveConfig(formulation="burton_miller"),
            [{2: 1.0}, {3: 1.0}],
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


def test_capabilities_report_bm_multi_source_refusal():
    refusals = bem.capabilities()["features"]["formulation"]["refuses"]
    detail = next(r for r in refusals if r["id"] == "bm_multi_source")
    assert detail["request_fields"] == ["formulation"]
    assert "sequential" in detail["reason"]
