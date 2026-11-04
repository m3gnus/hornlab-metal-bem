"""Replay preparation reuse without launching a helper or solving a boundary."""

from collections import OrderedDict
from dataclasses import fields, replace
import gc
from types import SimpleNamespace
import weakref

import numpy as np
import pytest

from hornlab_metal_bem import evaluate_exterior_from_traces
from hornlab_metal_bem.mesh import LoadedMesh, make_pure_grid
from hornlab_metal_bem.metal import geometry
from hornlab_metal_bem.metal.native import MetalNativeStandardSession
from hornlab_metal_bem.result import MeshInfo
from tests.test_ground_plane_validation import _tetra


def _mesh():
    vertices, triangles = _tetra(0.5)
    return LoadedMesh(
        make_pure_grid(vertices, triangles), np.ones(4, dtype=np.int32),
        MeshInfo(4, 4, {1: "source"}, (vertices.min(0), vertices.max(0))),
    )


@pytest.fixture
def replay(monkeypatch):
    from hornlab_metal_bem import sweep

    monkeypatch.setattr(
        sweep, "_discover_runtime_smoke_cached", lambda: SimpleNamespace(available=True, helper_executable_path="stubbed-helper"),
    )
    builds, staged, directories = [], [], []
    original = geometry._build_metal_geometry_buffers_with_max_edge

    def build(*args, **kwargs):
        builds.append(1)
        return original(*args, **kwargs)

    def field(session, frequency, k, pressure, neumann, points, **kwargs):
        # Use the real session staging/validation; replace only helper execution.
        directories.append(session.info.work_dir)
        staged.append({
            p.name: p.read_bytes() for p in session.info.geometry_dir.glob("*.bin")
        })
        real = session.info.work_dir / "result-real.bin"
        imag = session.info.work_dir / "result-imag.bin"
        values = np.asarray(points.sum(0) + pressure.sum().real + frequency, dtype="<f4")
        values.tofile(real)
        np.full(len(values), k + neumann.sum().imag, dtype="<f4").tofile(imag)
        return SimpleNamespace(pressure_real_f32=real, pressure_imag_f32=imag, shape=values.shape)

    monkeypatch.setattr(geometry, "_build_metal_geometry_buffers_with_max_edge", build)
    monkeypatch.setattr(MetalNativeStandardSession, "evaluate_standard_exterior", field)

    def evaluate(mesh, frequency=100.0, points=None, **kwargs):
        return evaluate_exterior_from_traces(
            mesh, frequency, frequency / 50.0, np.arange(4, dtype=complex),
            np.ones(4, dtype=complex) * (1.0 + 2.0j),
            np.array([[1.0, 2.0, 3.0]]) if points is None else points, **kwargs,
        )

    return SimpleNamespace(
        evaluate=evaluate, builds=builds, staged=staged, directories=directories,
    )


def test_replay_builds_once_across_frequencies_and_points_with_identical_bytes(replay):
    mesh = _mesh()
    for frequency in (100.0, 200.0):
        points = np.array([[1.0, 2.0, 3.0], [0.0, 0.5, frequency / 100.0]])
        cold = replay.evaluate(_mesh(), frequency, points)
        cached = replay.evaluate(mesh, frequency, points)
        assert cold.tobytes() == cached.tobytes()
        assert replay.staged[-1] == replay.staged[-2]
        assert len(replay.staged[-1]) == 6
    # Two fresh meshes plus one reused retained mesh, rather than four builds.
    assert len(replay.builds) == 3
    assert all(not path.exists() for path in replay.directories)


@pytest.mark.parametrize("mutation", ["vertices", "elements", "tags", "count"])
def test_replay_invalidates_changed_mesh_content(replay, mutation):
    mesh = _mesh()
    replay.evaluate(mesh)
    old = replay.staged[-1]
    if mutation == "vertices":
        mesh.grid.vertices[0, 0] += 0.1
    elif mutation == "elements":
        mesh.grid.elements[:, 0] = mesh.grid.elements[[0, 2, 1], 0]
    elif mutation == "tags":
        mesh.physical_tags[0] = 2
    else:
        mesh.grid = SimpleNamespace(
            vertices=mesh.grid.vertices, elements=mesh.grid.elements, number_of_elements=5,
        )
        with pytest.raises(ValueError, match="number_of_elements"):
            replay.evaluate(mesh)
        return
    replay.evaluate(mesh)
    assert len(replay.builds) == 2
    assert replay.staged[-1] != old


def test_image_and_clearance_validation_still_runs_on_cache_hits(replay):
    mesh = _mesh()
    replay.evaluate(mesh, ground_plane="xy")
    with pytest.raises(ValueError, match="boundary vertices"):
        replay.evaluate(mesh, symmetry_plane="xy")
    with pytest.raises(ValueError, match="clearance"):
        replay.evaluate(mesh, ground_plane="xy", ground_plane_min_clearance_m=0.6)
    replay.evaluate(mesh)
    assert len(replay.builds) == 1  # raw buffers are image-independent


def test_mesh_cache_eviction_releases_prepared_buffers():
    from hornlab_metal_bem._field_geometry import geometry_for_field_replay

    mesh_cache = OrderedDict()
    mesh = _mesh()
    buffers = geometry_for_field_replay(mesh)
    ref = weakref.ref(buffers)
    mesh_cache["first"] = mesh
    del mesh, buffers
    for index in range(3):
        mesh_cache[index] = _mesh()
    mesh_cache.popitem(last=False)
    gc.collect()
    assert ref() is None


def test_cached_buffers_are_owned_immutable_and_byte_identical():
    from hornlab_metal_bem._field_geometry import geometry_for_field_replay
    from hornlab_metal_bem.mesh import make_pure_function_spaces

    mesh = _mesh()
    spaces = make_pure_function_spaces(mesh.grid)
    fresh, _ = geometry._build_metal_geometry_buffers_with_max_edge(
        mesh.grid, mesh.physical_tags, *spaces,
    )
    cached = geometry_for_field_replay(mesh)
    for item in fields(fresh):
        value, other = getattr(fresh, item.name), getattr(cached, item.name)
        if isinstance(value, np.ndarray):
            assert value.tobytes() == other.tobytes()
            assert value.shape == other.shape and value.dtype == other.dtype
            assert not other.flags.writeable
            assert not np.shares_memory(other, mesh.grid.elements)
            assert not np.shares_memory(other, mesh.physical_tags)
        else:
            assert value == other
    assert mesh.grid.elements.flags.writeable
    assert mesh.physical_tags.flags.writeable
    assert geometry_for_field_replay(mesh) is cached
    # Dataclass replacement must not inherit preparation for a different mesh.
    assert geometry_for_field_replay(replace(mesh)) is not cached


def test_cancelled_replay_cleans_session_and_keeps_valid_geometry(replay, monkeypatch):
    mesh = _mesh()
    replay.evaluate(mesh)
    original = MetalNativeStandardSession.evaluate_standard_exterior
    directories = []

    def cancelled(session, *args, **kwargs):
        directories.append(session.info.work_dir)
        raise InterruptedError("cancelled")

    monkeypatch.setattr(MetalNativeStandardSession, "evaluate_standard_exterior", cancelled)
    with pytest.raises(InterruptedError, match="cancelled"):
        replay.evaluate(mesh)
    assert all(not path.exists() for path in directories)
    monkeypatch.setattr(MetalNativeStandardSession, "evaluate_standard_exterior", original)
    replay.evaluate(mesh)
    assert len(replay.builds) == 1
