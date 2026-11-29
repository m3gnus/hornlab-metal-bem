"""Burton–Miller Taylor-moment cache against direct integration.

A batch integrates each band's near and singular pairs once, as Taylor
moments in k, and rebuilds every frequency's pair blocks from them. Gates,
frozen before the first run:

- Same quadrature rule (the band's top-frequency orders): every unit block
  within 1e-8 of its largest entry. The series is truncated at 1e-9 per point
  and rounding adds about exp(6) x 1e-16. In a real band, tier-1 units and
  separated units of the set P take exact inner integrals instead
  (docs/near-field-moments.md),
  which have no same-rule direct counterpart; they are gated against the
  direct assembly below, and on their own against the golden pair vectors
  (test_near_field_golden_native.py).
- Against the per-frequency direct assembly, whose orders follow each k:
  within 1e-3 per unit block (quadrature-level; the adaptive tolerance is
  1e-5 and small leaves loosen it), quadrature and exact-inner units alike.
- End results of a sweep on moments against frequencies solved one at a time
  (always direct): field and surface pressure within 1e-4 relative L2.
"""
from __future__ import annotations

import numpy as np
import pytest

import hornlab_metal_bem as bem
from hornlab_metal_bem.metal import MetalNativeStandardSession, discover_native_runtime
from tests.test_burton_miller_native import _tagged_sphere
from tests.test_metal_native import _geometry_buffers_from_mesh

SAME_RULE = 1e-8
DIRECT = 1e-3
END_TO_END = 1e-4


def _require_native():
    status = discover_native_runtime(run_smoke_test=True)
    if not status.available:
        pytest.skip("Swift/Metal native helper unavailable")


def _sphere_buffers(mode=None):
    mesh = _tagged_sphere(mode)
    return _geometry_buffers_from_mesh(
        mesh.grid.vertices, mesh.grid.elements.T, np.asarray(mesh.physical_tags, np.int32),
    )


def _check(tmp_path, buffers, ks, *, symmetry_plane=None, memory_limit_bytes=None,
           every_band=True, name="check"):
    # every_band: the block comparisons do not depend on the break-even rule.
    with MetalNativeStandardSession.create_session(
        geometry_buffers=buffers, work_dir=tmp_path / name, session_id=name,
        symmetry_plane=symmetry_plane, check_open_edges=False,
    ) as session:
        return session.check_burton_miller_moments(
            ks, memory_limit_bytes=memory_limit_bytes, every_band=every_band,
        )


def _assert_rebuilt_blocks_match(report):
    used = [case for case in report["cases"] if case["uses_moments"]]
    assert used, report
    for case in used:
        assert case["max_rel_same_rule"] < SAME_RULE, case
        assert case["max_rel_direct"] < DIRECT, case
        assert case["max_rel_exact_direct"] < DIRECT, case
    return used


@pytest.mark.parametrize("symmetry_plane", [None, "yz"])
def test_sphere_blocks_rebuilt_from_moments_match_direct(tmp_path, symmetry_plane):
    _require_native()
    report = _check(tmp_path, _sphere_buffers(symmetry_plane), [0.5, 1.5, 2.5, 3.5],
                    symmetry_plane=symmetry_plane)
    assert len(report["bands"]) == 1
    band = report["bands"][0]
    assert band["uses_moments"] and not band["complex_moments"], band
    # A well-shaped sphere has no pair in the set P (no tier 1, and no
    # separated pair within half a face diameter): no exact inner integrals.
    assert band["tier1_units"] == 0 and band["exact_inner_units"] == 0, band
    assert band["frequencies"] == 4
    # One moment pass, at the first frequency of the band.
    assert sum("build_seconds" in case for case in report["cases"]) == 1
    _assert_rebuilt_blocks_match(report)


def _thin_fold_buffers():
    """A sliver cap folded 30 mm over its neighbour (a graded singular pair)
    and a parallel face 20 mm below both (adaptive near pairs)."""
    vertices = np.array([
        [0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 1, 0.03],
        [0, 0, -0.02], [1, 0, -0.02], [0, 1, -0.02],
    ], float)
    triangles = np.array([[0, 1, 2], [0, 3, 1], [4, 6, 5]])
    return _geometry_buffers_from_mesh(vertices.T, triangles, np.ones(3, np.int32))


def test_thin_fold_graded_and_near_blocks_match_direct(tmp_path):
    _require_native()
    report = _check(tmp_path, _thin_fold_buffers(), [0.5, 3.0, 6.0, 9.0])
    assert report["singular_graded_pairs"] > 0 and report["near_items"] > 0, report
    _assert_rebuilt_blocks_match(report)


def test_thin_fold_real_band_uses_exact_inner_integrals(tmp_path):
    """The sliver cap and the 20 mm gap (2 % of the face) are tier 1: a real
    band integrates them with exact inner integrals, a complex band (above)
    with its quadrature rules."""
    _require_native()
    report = _check(tmp_path, _thin_fold_buffers(), [0.5, 1.0, 1.5, 2.0])
    band, = report["bands"]
    assert not band["complex_moments"], band
    assert band["tier1_units"] == report["tier1_units"] > 0, report
    assert band["exact_inner_units"] >= band["tier1_units"], band
    used = _assert_rebuilt_blocks_match(report)
    assert all(case["exact_inner_units"] == band["exact_inner_units"] for case in used), used


def test_thin_fold_mirror_images_use_exact_inner_integrals(tmp_path):
    """With a yz mirror the fold's faces on x = 0 meet their own images:
    touching and separated image units of tier 1 take the exact path too."""
    _require_native()
    ks = [0.5, 1.0, 1.5, 2.0]
    plain = _check(tmp_path, _thin_fold_buffers(), ks, name="plain")
    report = _check(tmp_path, _thin_fold_buffers(), ks, symmetry_plane="yz", name="mirror")
    band, = report["bands"]
    assert not band["complex_moments"], band
    # The image pairs add tier-1 units to the fold's own.
    assert band["tier1_units"] > plain["bands"][0]["tier1_units"] > 0, (band, plain["bands"])
    _assert_rebuilt_blocks_match(report)


def test_fin_folded_at_15_degrees_is_tier1(tmp_path):
    """Two equilateral faces on one edge, opening 15 degrees: closeness 0.22
    (the band), but the fold test of the near-field spec sends them to tier 1."""
    _require_native()
    h, angle = np.sqrt(0.75), np.radians(15.0)
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0.5, h, 0],
                         [0.5, h*np.cos(angle), h*np.sin(angle)]], float)
    buffers = _geometry_buffers_from_mesh(vertices.T, np.array([[0, 1, 2], [1, 0, 3]]),
                                          np.ones(2, np.int32))
    report = _check(tmp_path, buffers, [0.5, 1.0, 1.5, 2.0])
    band, = report["bands"]
    assert band["tier1_units"] == 2, band
    _assert_rebuilt_blocks_match(report)


@pytest.mark.parametrize("symmetry_plane", [None, "yz"])
def test_wide_sweep_splits_into_real_and_complex_bands(tmp_path, symmetry_plane):
    _require_native()
    ks = [0.5, 1.0, 1.5, 2.0, 15.0, 15.3, 15.6, 15.9, 16.2, 16.5]
    report = _check(tmp_path, _sphere_buffers(symmetry_plane), ks, symmetry_plane=symmetry_plane)
    reach = report["max_unit_reach"]
    bands = report["bands"]
    assert len(bands) == 2, bands
    low, high = bands
    assert not low["complex_moments"] and low["k_max"] == pytest.approx(2.0)
    # The top group is beyond the real band's reach, so it is expanded about
    # its own centre.
    assert 16.5*reach > 6.0
    assert high["complex_moments"] and high["k0"] == pytest.approx(15.75)
    assert all(band["uses_moments"] for band in bands), bands
    assert high["exact_inner_units"] == 0, high
    assert sum("build_seconds" in case for case in report["cases"]) == 2
    _assert_rebuilt_blocks_match(report)


def test_memory_limit_narrows_bands_then_falls_back_to_direct(tmp_path):
    _require_native()
    buffers = _sphere_buffers()
    ks = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
    full = _check(tmp_path, buffers, ks, name="unlimited")
    assert len(full["bands"]) == 1 and full["bands"][0]["uses_moments"]
    whole = full["bands"][0]["store_bytes"]

    narrowed = _check(tmp_path, buffers, ks, memory_limit_bytes=whole-1, name="narrowed")
    assert len(narrowed["bands"]) > 1
    for band in narrowed["bands"]:
        assert band["store_bytes"] <= whole-1 or band["direct_reason"] == "memory", band
    assert sum(band["frequencies"] for band in narrowed["bands"]) == len(ks)
    _assert_rebuilt_blocks_match(narrowed)

    none = _check(tmp_path, buffers, ks, memory_limit_bytes=0, name="none")
    assert len(none["bands"]) == len(ks)
    for band in none["bands"]:
        assert not band["uses_moments"] and band["direct_reason"] == "memory", band
    assert not any(case["uses_moments"] for case in none["cases"])


def test_single_frequency_band_is_assembled_directly(tmp_path):
    _require_native()
    report = _check(tmp_path, _sphere_buffers(), [1.5], every_band=False)
    band, = report["bands"]
    assert not band["uses_moments"] and band["direct_reason"] == "few_frequencies"


@pytest.mark.parametrize("mode", [None, "yz"])
def test_moment_sweep_matches_frequencies_solved_alone(mode):
    _require_native()
    mesh = _tagged_sphere(mode)
    observation = bem.ObservationConfig(
        planes=["probe"], angle_count=2,
        custom_points={"probe": np.array([[0.4, 0.3, 3.], [2.1, 0.5, -1.2]])},
    )
    config = bem.native_config(
        formulation="burton_miller", velocity_sources={1: 1., 2: -0.5},
        observation=observation, native_symmetry_plane=mode,
        native_check_open_edges=False, air_density=1., speed_of_sound=1.,
        return_surface_pressure=True,
    )
    frequencies = [k/(2*np.pi) for k in (0.7, 1.2, 1.7, 2.4, 2.9, 3.24)]
    sweep = bem.solve_frequencies(mesh, frequencies, config)
    moments = [d["metal_dispatch"]["bm_moments"] for d in sweep.native_diagnostics]
    assert all(m["used"] for m in moments), moments
    assert sum(m["built_here"] for m in moments) == 1
    for index, frequency in enumerate(frequencies):
        alone = bem.solve_frequencies(mesh, [frequency], config)
        direct = alone.native_diagnostics[0]["metal_dispatch"]["bm_moments"]
        assert not direct["used"] and direct["direct_reason"] == "few_frequencies"
        for name in ("pressure_complex", "surface_pressure_complex"):
            value = getattr(sweep, name)[index]
            reference = getattr(alone, name)[0]
            assert np.linalg.norm(value-reference)/np.linalg.norm(reference) < END_TO_END
