"""Portable, tiny BM ground controls; native/BEAT qualification is separate."""

from dataclasses import replace
import inspect
import json
from types import SimpleNamespace

import numpy as np
import pytest

from hornlab_metal_bem import SolveConfig, capabilities
from hornlab_metal_bem.burton_miller_reference import assemble_burton_miller_reference
from hornlab_metal_bem.config import GROUND_PLANE_NORMAL_AXIS
from hornlab_metal_bem.metal.native import MetalNativeStandardSession
from tests.test_ground_plane_validation import _buffers, _tetra


@pytest.mark.parametrize("plane", ["xy", "yz", "xz"])
def test_bm_ground_requires_explicit_opt_in(plane):
    assert SolveConfig().experimental_bm_ground is False
    assert inspect.signature(SolveConfig).parameters[
        "experimental_bm_ground"
    ].kind is inspect.Parameter.KEYWORD_ONLY
    with pytest.raises(ValueError, match="experimental_bm_ground=True"):
        SolveConfig(formulation="burton_miller", ground_plane=plane)
    config = SolveConfig(
        formulation="burton_miller", ground_plane=plane,
        experimental_bm_ground=True,
    )
    assert replace(config).experimental_bm_ground is True
    # The experimental option cannot weaken the existing physics contracts.
    with pytest.raises(ValueError, match="Robin/impedance"):
        replace(config, impedance_sources={1: 0.1})
    with pytest.raises(ValueError, match="does not yet compose"):
        replace(config, native_symmetry_plane="yz")
    with pytest.raises(ValueError, match="infinite-baffle"):
        replace(config, aperture_tag=1)


@pytest.mark.parametrize("value", [1, "true", None])
def test_bm_ground_opt_in_is_boolean(value):
    with pytest.raises(ValueError, match="experimental_bm_ground must be a bool"):
        SolveConfig(experimental_bm_ground=value)


def test_capabilities_keep_ground_bm_experimental():
    report = capabilities()
    ground = report["features"]["ground_plane"]
    assert "burton_miller" not in ground["requires"]["formulation"]
    assert "experimental_bm_ground" in report["request_fields"]
    refusal = next(r for r in ground["refuses"] if r["id"] == "ground_burton_miller")
    assert "experimental_bm_ground=True" in refusal["reason"]


@pytest.mark.parametrize("plane", ["xy", "yz", "xz"])
@pytest.mark.parametrize("clearance", [0.05, 0.8])
def test_bm_ground_operators_equal_explicit_mirror_and_keep_physical_mass(
    plane, clearance, tmp_path, monkeypatch,
):
    config = SolveConfig(
        formulation="burton_miller", ground_plane=plane,
        experimental_bm_ground=True,
    )
    vertices, triangles = _tetra(clearance)
    axis = GROUND_PLANE_NORMAL_AXIS[plane]
    vertices[:, [2, axis]] = vertices[:, [axis, 2]]
    if axis != 2:
        triangles = triangles[:, [0, 2, 1]]  # preserve outward orientation
    buffers = _buffers(vertices, triangles)
    def stop_before_helper(session, operation, *, payload_path, result_path):
        assert operation == "assemble_standard_neumann"
        payload = json.loads(payload_path.read_text())
        assert payload["formulation"] == "burton_miller"
        raise InterruptedError("native admission verified")

    monkeypatch.setattr(MetalNativeStandardSession, "_run_native_helper", stop_before_helper)
    # Exercise the real session's geometry checks and manifest, without a helper.
    with MetalNativeStandardSession.create_session(
        geometry_buffers=buffers, ground_plane=config.ground_plane,
        runtime_status=SimpleNamespace(available=True, helper_executable_path="stubbed-helper"), work_dir=tmp_path,
    ) as session:
        manifest = json.loads(session.info.manifest_path.read_text())
        assert manifest["assembly_scope"]["symmetry_plane"] == plane
        with pytest.raises(InterruptedError, match="native admission verified"):
            session.assemble_standard_neumann(
                100.0, 1.7, np.ones(4, dtype=complex), formulation=config.formulation,
            )

    signs = np.ones(3)
    signs[axis] = -1
    n, m = len(vertices), len(triangles)
    full_vertices = np.vstack((vertices, vertices * signs))
    # An odd reflection reverses winding; reverse it back to outward normals.
    full_triangles = np.vstack((triangles, triangles[:, [0, 2, 1]] + n))
    q = np.array([1.0, 0.2j, -0.1, 0.3 + 0.4j])
    image = assemble_burton_miller_reference(
        vertices, triangles, q, 1.7, symmetry_plane=plane, quadrature_order=2,
    )
    full = assemble_burton_miller_reference(
        full_vertices, full_triangles, np.tile(q, 2), 1.7, quadrature_order=2,
    )
    # Fold only the trial columns. The physical test surface is integrated once.
    np.testing.assert_allclose(image.lhs, full.lhs[:n, :n] + full.lhs[:n, n:], atol=2e-14)
    np.testing.assert_allclose(
        image.rhs_operator,
        full.rhs_operator[:n, :m] + full.rhs_operator[:n, m:], atol=2e-14,
    )
    np.testing.assert_array_equal(image.mass, full.mass[:n, :n])
    np.testing.assert_array_equal(image.mass_10, full.mass_10[:n, :m])


@pytest.mark.parametrize("plane", ["xy", "yz", "xz"])
def test_bm_ground_power_counts_the_physical_surface_once(plane):
    from hornlab_metal_bem.sweep import (
        _surface_power_from_pressure_rows, _surface_power_from_tag_averages,
    )

    config = SolveConfig(
        formulation="burton_miller", ground_plane=plane, experimental_bm_ground=True,
    )
    buffers = _buffers(*_tetra(0.5))
    inputs = dict(
        driver_neumann_rows=np.full((1, 4), 1j * config.air_density * 2 * np.pi * 100),
        completed_frequencies_hz=[100.0], face_areas_m2=buffers.triangle_areas_f32,
    )
    def reductions(cfg):
        return (
            _surface_power_from_pressure_rows(
                surface_pressure_rows=[np.full(4, 2.0 + 0j)],
                p1_local2global=buffers.p1_local2global_i32, config=cfg, **inputs,
            ),
            _surface_power_from_tag_averages(
                surface_pressure_avg={1: np.array([2.0 + 0j])}, source_tags=[1],
                physical_tags=np.ones(4, dtype=np.int32), config=cfg, **inputs,
            ),
        )

    for actual, free, physical_copies in zip(
        reductions(config), reductions(replace(config, ground_plane=None)),
        reductions(replace(config, ground_plane=None, native_symmetry_plane=plane)),
    ):
        assert actual.tobytes() == free.tobytes()
        np.testing.assert_array_equal(physical_copies, 2 * actual)
        np.testing.assert_allclose(actual, np.sum(buffers.triangle_areas_f32), rtol=1e-7)
