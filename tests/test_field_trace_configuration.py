"""Replay configuration correspondence; no native helper or kernels run."""

import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from hornlab_metal_bem import field_traces, sweep
from hornlab_metal_bem.mesh import LoadedMesh, make_pure_grid
from hornlab_metal_bem.metal import native
from hornlab_metal_bem.metal.geometry import MetalGeometryError
from hornlab_metal_bem.result import MeshInfo


@pytest.mark.parametrize("complete_images", [False, True])
def test_replay_uses_solve_complete_image_validation(monkeypatch, tmp_path, complete_images):
    vertices = np.array([[1., 0., 0.], [2., 0., 0.], [1., 1., 0.], [1., 0., 1.]])
    triangles = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    mesh = LoadedMesh(
        grid=make_pure_grid(vertices, triangles), physical_tags=np.ones(4, dtype=np.int32),
        info=MeshInfo(4, 4, {1: "body"}, (vertices.min(axis=0), vertices.max(axis=0))),
    )
    original = mesh.grid.vertices.tobytes()
    runtime = replace(
        native.discover_native_runtime(run_smoke_test=False), available=True, reasons=(),
        helper_executable_path=Path(sys.executable),
    )
    monkeypatch.setattr(sweep, "_discover_runtime_smoke_cached", lambda: runtime)
    real, imag = tmp_path / "real.bin", tmp_path / "imag.bin"
    np.array([1.25, -2.5], dtype="<f4").tofile(real)
    np.array([0.5, 4.0], dtype="<f4").tofile(imag)
    captured = []

    def evaluate(self, *args, **kwargs):
        captured.append(args)
        return SimpleNamespace(pressure_real_f32=real, pressure_imag_f32=imag, shape=(2,))

    monkeypatch.setattr(native.MetalNativeStandardSession, "evaluate_standard_exterior", evaluate)
    args = (mesh, 100., 2., np.ones(4, dtype=complex), np.zeros(4, dtype=complex), np.array([[3., 0., 0.], [4., 0., 0.]]))
    if complete_images:
        result = field_traces.evaluate_exterior_from_traces(*args, symmetry_plane="yz", symmetry_complete_images=True)
        np.testing.assert_array_equal(result, [1.25 + .5j, -2.5 + 4j])
        assert len(captured) == 1
    else:
        with pytest.raises(MetalGeometryError, match="requires boundary vertices"):
            field_traces.evaluate_exterior_from_traces(*args, symmetry_plane="yz")
        assert captured == []
    assert mesh.grid.vertices.tobytes() == original
