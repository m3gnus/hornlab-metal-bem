from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from hornlab_metal_bem.metal.geometry import (
    MetalGeometryError,
    _build_metal_geometry_buffers_with_max_edge,
    _plane_snap_tolerance,
    build_metal_geometry_buffers,
    validate_native_infinite_baffle_aperture,
)


def _mock_grid(
    vertices_3xn: np.ndarray | None = None,
    triangles_3xm: np.ndarray | None = None,
) -> SimpleNamespace:
    if vertices_3xn is None:
        vertices_3xn = np.array(
            [
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
    if triangles_3xm is None:
        triangles_3xm = np.array(
            [
                [0, 0],
                [1, 2],
                [2, 3],
            ],
            dtype=np.int64,
        )
    return SimpleNamespace(
        vertices=vertices_3xn,
        elements=triangles_3xm,
        number_of_elements=triangles_3xm.shape[1],
    )


def _mock_p1(local2global: np.ndarray | None = None) -> SimpleNamespace:
    if local2global is None:
        local2global = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    return SimpleNamespace(
        local2global=local2global,
        global_dof_count=4,
    )


def _mock_dp0(count: int = 2) -> SimpleNamespace:
    return SimpleNamespace(global_dof_count=count)


def test_build_metal_geometry_buffers_exports_scratch_shapes_and_dtypes():
    grid = _mock_grid()
    p1_space = _mock_p1()
    physical_tags = np.array([1, 2], dtype=np.int64)

    buffers = build_metal_geometry_buffers(
        grid,
        physical_tags,
        p1_space,
        _mock_dp0(),
    )

    assert buffers.vertices_3xn_f32.shape == (3, 4)
    assert buffers.vertices_3xn_f32.dtype == np.float32
    assert buffers.vertices_3xn_f32.flags.c_contiguous
    assert buffers.triangles_3xm_i32.shape == (3, 2)
    assert buffers.triangles_3xm_i32.dtype == np.int32
    assert buffers.physical_tags_i32.tolist() == [1, 2]
    assert buffers.p1_local2global_i32.shape == (2, 3)
    assert buffers.p1_local2global_i32.dtype == np.int32
    assert buffers.p1_dof_count == 4
    assert buffers.dp0_dof_count == 2
    assert buffers.n_vertices == 4
    assert buffers.n_triangles == 2

    np.testing.assert_array_equal(
        buffers.triangles_nx3_i32,
        np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32),
    )
    np.testing.assert_allclose(buffers.triangle_areas_f32, [0.5, 0.5])
    np.testing.assert_allclose(
        buffers.triangle_normals_3xm_f32,
        np.array(
            [
                [0.0, 1.0],
                [0.0, 0.0],
                [1.0, 0.0],
            ],
            dtype=np.float32,
        ),
    )


def test_build_metal_geometry_buffers_reuses_geometry_for_max_edge():
    grid = _mock_grid()
    grid.vertices[2, 1] = 9.0e-7
    buffers, max_edge_m = _build_metal_geometry_buffers_with_max_edge(
        grid,
        np.array([1, 2], dtype=np.int64),
        _mock_p1(),
        _mock_dp0(),
    )
    reference = build_metal_geometry_buffers(
        grid,
        np.array([1, 2], dtype=np.int64),
        _mock_p1(),
        _mock_dp0(),
    )

    assert max_edge_m == np.sqrt(2.0 + (9.0e-7) ** 2)
    for name in (
        "vertices_3xn_f32",
        "triangles_3xm_i32",
        "physical_tags_i32",
        "p1_local2global_i32",
        "triangle_areas_f32",
        "triangle_normals_3xm_f32",
    ):
        np.testing.assert_array_equal(getattr(buffers, name), getattr(reference, name))


@pytest.mark.parametrize("include_max_edge", [False, True])
def test_valid_float32_geometry_retains_frozen_buffer_bytes(include_max_edge):
    # Accepted non-axis-aligned geometry, frozen from the pre-change exporter.
    # A shared arithmetic change in both builder paths must still be detected.
    vertices = np.array([
        [0.125, 1.25, 0.25, 0.5],
        [0.25, 0.375, 1.5, 0.125],
        [0.5, 0.75, 0.875, 1.625],
    ])
    grid = _mock_grid(vertices)
    builder = (
        _build_metal_geometry_buffers_with_max_edge
        if include_max_edge else build_metal_geometry_buffers
    )
    result = builder(grid, [1, 2], _mock_p1(), _mock_dp0())
    buffers = result[0] if include_max_edge else result
    for field, expected in (
        ("vertices_3xn_f32", [
            [1040187392, 1067450368, 1048576000, 1056964608],
            [1048576000, 1052770304, 1069547520, 1040187392],
            [1056964608, 1061158912, 1063256064, 1070596096],
        ]),
        ("triangle_areas_f32", [1060896071, 1061425068]),
        ("triangle_normals_3xm_f32", [
            [3191419828, 1064492265],
            [3196595596, 0],
            [1064461710, 3198281883],
        ]),
    ):
        np.testing.assert_array_equal(
            getattr(buffers, field).view(np.uint32), np.array(expected, dtype=np.uint32)
        )
    np.testing.assert_array_equal(buffers.triangles_3xm_i32, grid.elements)
    np.testing.assert_array_equal(buffers.p1_local2global_i32, _mock_p1().local2global)
    np.testing.assert_array_equal(buffers.physical_tags_i32, [1, 2])


def test_build_metal_geometry_buffers_accepts_tag_column_vector():
    buffers = build_metal_geometry_buffers(
        _mock_grid(),
        np.array([[1], [2]], dtype=np.int32),
        _mock_p1(),
    )

    np.testing.assert_array_equal(
        buffers.physical_tags_i32,
        np.array([1, 2], dtype=np.int32),
    )


def test_build_metal_geometry_buffers_rejects_one_based_triangles():
    one_based_triangles = np.array(
        [
            [1, 1],
            [2, 3],
            [3, 4],
        ],
        dtype=np.int32,
    )

    with pytest.raises(MetalGeometryError, match="zero-based"):
        build_metal_geometry_buffers(
            _mock_grid(triangles_3xm=one_based_triangles),
            np.array([1, 2], dtype=np.int32),
            _mock_p1(),
        )


def test_build_metal_geometry_buffers_rejects_local2global_shape_mismatch():
    with pytest.raises(MetalGeometryError, match="local2global"):
        build_metal_geometry_buffers(
            _mock_grid(),
            np.array([1, 2], dtype=np.int32),
            _mock_p1(np.array([[0, 1, 2]], dtype=np.int32)),
        )


def test_build_metal_geometry_buffers_rejects_one_based_local2global():
    with pytest.raises(MetalGeometryError, match="minimum 0"):
        build_metal_geometry_buffers(
            _mock_grid(),
            np.array([1, 2], dtype=np.int32),
            _mock_p1(np.array([[1, 2, 3], [1, 3, 4]], dtype=np.int32)),
        )


def test_build_metal_geometry_buffers_rejects_physical_tag_count_mismatch():
    with pytest.raises(MetalGeometryError, match="one value per triangle"):
        build_metal_geometry_buffers(
            _mock_grid(),
            np.array([1], dtype=np.int32),
            _mock_p1(),
        )


def test_build_metal_geometry_buffers_rejects_int32_overflow():
    triangles = np.array(
        [
            [0],
            [1],
            [np.iinfo(np.int32).max + 1],
        ],
        dtype=np.int64,
    )

    with pytest.raises(MetalGeometryError, match="int32"):
        build_metal_geometry_buffers(
            _mock_grid(triangles_3xm=triangles),
            np.array([1], dtype=np.int32),
            _mock_p1(np.array([[0, 1, 2]], dtype=np.int32)),
        )


def test_build_metal_geometry_buffers_rejects_zero_area_triangle():
    vertices = np.array(
        [
            [0.0, 1.0, 2.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    triangles = np.array([[0], [1], [2]], dtype=np.int32)

    with pytest.raises(MetalGeometryError, match="zero area"):
        build_metal_geometry_buffers(
            _mock_grid(vertices, triangles),
            np.array([1], dtype=np.int32),
            _mock_p1(np.array([[0, 1, 2]], dtype=np.int32)),
            _mock_dp0(1),
        )


@pytest.mark.parametrize("include_max_edge", [False, True])
@pytest.mark.parametrize(
    ("vertices", "message"),
    [
        ([[1e8, 1e8 + 1, 1e8], [1, 1, 2], [1, 1, 1]], "triangle 0.*float32"),
        ([[1, 2, 3], [1, 2 + 1e-8, 3], [0, 0, 0]], "triangle 0.*float32"),
        ([[0, 1e20, 0], [0, 0, 1e20], [0, 0, 0]], "triangle 0.*float32"),
        ([[0, 1e40, 0], [0, 0, 1e40], [0, 0, 0]], "vertices.*float32"),
    ],
    ids=["rounded-edge", "rounded-collinear", "area-overflow", "coordinate-overflow"],
)
def test_geometry_rejects_invalid_float32_export(vertices, message, include_max_edge):
    builder = (
        _build_metal_geometry_buffers_with_max_edge
        if include_max_edge else build_metal_geometry_buffers
    )
    with pytest.raises(MetalGeometryError, match=message) as excinfo:
        builder(
            _mock_grid(
                np.array(vertices, dtype=np.float64),
                np.array([[0], [1], [2]], dtype=np.int32),
            ),
            np.array([1], dtype=np.int32),
            _mock_p1(np.array([[0, 1, 2]], dtype=np.int32)),
            _mock_dp0(1),
        )
    assert any(word in str(excinfo.value).lower() for word in ("rescale", "translate", "remesh"))


def test_build_metal_geometry_buffers_rejects_dp0_count_mismatch():
    with pytest.raises(MetalGeometryError, match="dp0_space"):
        build_metal_geometry_buffers(
            _mock_grid(),
            np.array([1, 2], dtype=np.int32),
            _mock_p1(),
            _mock_dp0(3),
        )


def test_build_metal_geometry_buffers_snaps_scale_relative_near_plane_vertex():
    # A 1.5 m model is deliberately large enough that its CAD residue should
    # not inherit the same absolute tolerance as a 25 mm throat. The 5e-7
    # relative offset is also the value pinned by the native image-Duffy
    # regression: after this adapter it must reach coordinateKey() as exact
    # zero, not as two differently rounded real/image coordinates.
    scale = 1.5
    near_plane = 5.0e-7 * scale
    vertices = np.array(
        [
            [0.0, scale, 0.0, 0.0],
            [0.0, 0.0, 0.01, -near_plane],
            [near_plane, 0.01, 0.0, 0.01],
        ],
        dtype=np.float64,
    )
    buffers = build_metal_geometry_buffers(
        _mock_grid(vertices),
        np.array([1, 2], dtype=np.int32),
        _mock_p1(),
        _mock_dp0(),
    )

    expected_tolerance = 1.0e-6 * np.linalg.norm(
        vertices.max(axis=1) - vertices.min(axis=1)
    )
    assert expected_tolerance > 1.0e-6
    assert _plane_snap_tolerance(vertices) == pytest.approx(expected_tolerance)
    assert buffers.vertices_3xn_f32[2, 0] == 0.0
    assert buffers.vertices_3xn_f32[1, 3] == 0.0
    # The caller's array is untouched.
    assert vertices[2, 0] == near_plane


def test_build_metal_geometry_buffers_tiny_mesh_preserves_off_plane_vertex():
    # On a 0.1 mm fixture, 5e-7 is a meaningful geometric displacement rather
    # than scale-sized CAD noise. A tolerance inherited from a prior large-mesh
    # call would erase it, which is why the bounding box must be recomputed for
    # every adapter invocation.
    scale = 1.0e-4
    vertices = np.array(
        [
            [5.0e-7, scale, 0.0, 0.0],
            [0.0, 0.0, scale, 0.0],
            [0.0, 0.0, 0.0, scale],
        ],
        dtype=np.float64,
    )
    buffers = build_metal_geometry_buffers(
        _mock_grid(vertices),
        np.array([1, 2], dtype=np.int32),
        _mock_p1(),
        _mock_dp0(),
    )

    assert buffers.vertices_3xn_f32[0, 0] == np.float32(5.0e-7)


def test_plane_snap_tolerance_uses_absolute_floor_for_zero_span_input():
    # Geometry validation later rejects zero-area triangles, but tolerance
    # selection must still be well-defined for a degenerate bounding box so the
    # adapter has no divide-by-scale or cached-scale special case.
    vertices = np.full((3, 4), 5.0e-10, dtype=np.float64)

    assert _plane_snap_tolerance(vertices) == 1.0e-9


def _aperture_buffers(
    *,
    tag: int = 7,
    z_offset: float = 0.0,
    reversed_normal: bool = False,
):
    vertices = np.array(
        [
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [z_offset, z_offset, z_offset, -1.0],
        ],
        dtype=np.float64,
    )
    if reversed_normal:
        triangle_rows = np.array(
            [[0, 2, 1], [2, 0, 3], [1, 2, 3], [0, 1, 3]],
            dtype=np.int32,
        )
    else:
        triangle_rows = np.array(
            [[0, 1, 2], [2, 0, 3], [1, 2, 3], [0, 1, 3]],
            dtype=np.int32,
        )
    triangles = triangle_rows.T
    local2global = triangle_rows
    return build_metal_geometry_buffers(
        _mock_grid(vertices, triangles),
        np.array([tag, 1, 1, 1], dtype=np.int32),
        SimpleNamespace(local2global=local2global, global_dof_count=4),
        _mock_dp0(4),
    )


def _topology_buffers(
    vertices_nx3: np.ndarray,
    triangle_rows: np.ndarray,
    tags: np.ndarray,
):
    triangle_rows = np.asarray(triangle_rows, dtype=np.int32)
    return build_metal_geometry_buffers(
        _mock_grid(np.asarray(vertices_nx3, dtype=np.float64).T, triangle_rows.T),
        np.asarray(tags, dtype=np.int32),
        SimpleNamespace(
            local2global=triangle_rows,
            global_dof_count=int(np.max(triangle_rows)) + 1,
        ),
        _mock_dp0(len(triangle_rows)),
    )


def test_validate_native_infinite_baffle_aperture_accepts_z0_minus_z_disc():
    buffers = _aperture_buffers(reversed_normal=True)

    assert validate_native_infinite_baffle_aperture(buffers, 7) == 7
    assert (
        validate_native_infinite_baffle_aperture(
            buffers,
            7,
            symmetry_plane="yz+xz",
        )
        == 7
    )


def test_validate_native_infinite_baffle_aperture_rejects_missing_or_source_tag():
    buffers = _aperture_buffers()

    with pytest.raises(MetalGeometryError, match="not present"):
        validate_native_infinite_baffle_aperture(buffers, 8)
    with pytest.raises(MetalGeometryError, match="velocity_sources"):
        validate_native_infinite_baffle_aperture(
            buffers,
            7,
            velocity_source_tags=[7],
        )


def test_validate_native_infinite_baffle_aperture_rejects_xy_image_mode():
    with pytest.raises(MetalGeometryError, match="native_symmetry_plane='xy'"):
        validate_native_infinite_baffle_aperture(
            _aperture_buffers(),
            7,
            symmetry_plane="xy",
        )


def test_validate_native_infinite_baffle_aperture_rejects_nonplanar_or_flipped():
    with pytest.raises(MetalGeometryError, match="coplanar at Z=0"):
        validate_native_infinite_baffle_aperture(
            _aperture_buffers(z_offset=1.0e-4, reversed_normal=True),
            7,
        )
    with pytest.raises(MetalGeometryError, match="normals pointing -Z"):
        validate_native_infinite_baffle_aperture(
            _aperture_buffers(),
            7,
        )


def test_validate_native_infinite_baffle_aperture_rejects_open_full_domain():
    vertices = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]]
    )
    buffers = _topology_buffers(
        vertices,
        np.array([[0, 2, 1], [1, 2, 3], [0, 1, 3]], dtype=np.int32),
        np.array([7, 1, 1], dtype=np.int32),
    )

    with pytest.raises(MetalGeometryError, match="full-domain mesh must be watertight"):
        validate_native_infinite_baffle_aperture(buffers, 7)


def test_validate_native_infinite_baffle_aperture_rejects_partial_coplanar_patch():
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, -1.0],
            [1.0 / 3.0, 1.0 / 3.0, 0.0],
        ]
    )
    buffers = _topology_buffers(
        vertices,
        np.array(
            [
                [0, 2, 4],
                [2, 1, 4],
                [1, 0, 4],
                [2, 0, 3],
                [1, 2, 3],
                [0, 1, 3],
            ],
            dtype=np.int32,
        ),
        np.array([7, 1, 1, 1, 1, 1], dtype=np.int32),
    )

    with pytest.raises(MetalGeometryError, match="only part of a coplanar mouth patch"):
        validate_native_infinite_baffle_aperture(buffers, 7)


def test_validate_native_infinite_baffle_aperture_allows_only_symmetry_cut_edges():
    vertices = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]]
    )
    reduced = _topology_buffers(
        vertices,
        np.array([[0, 2, 1], [1, 2, 3]], dtype=np.int32),
        np.array([7, 1], dtype=np.int32),
    )

    assert (
        validate_native_infinite_baffle_aperture(
            reduced,
            7,
            symmetry_plane="yz+xz",
        )
        == 7
    )
    with pytest.raises(MetalGeometryError, match="open edges only on"):
        validate_native_infinite_baffle_aperture(
            reduced,
            7,
            symmetry_plane="yz",
        )


def test_validate_native_infinite_baffle_aperture_rejects_geometry_in_front_of_baffle():
    buffers = _aperture_buffers(reversed_normal=True)
    vertices = np.asarray(buffers.vertices_3xn_f32, dtype=np.float64).T
    vertices[3, 2] = 0.1
    moved = _topology_buffers(
        vertices,
        buffers.triangles_nx3_i32,
        buffers.physical_tags_i32,
    )

    with pytest.raises(MetalGeometryError, match="at or behind Z=0"):
        validate_native_infinite_baffle_aperture(moved, 7)


def test_symmetry_plane_contact_is_optional_for_complete_images():
    # A closed tetrahedron wholly at X>0: a complete body whose mirror is a
    # second physical body, not a cut representative.
    from hornlab_metal_bem.metal.geometry import validate_native_symmetry_plane

    vertices = np.array(
        [[0.2, 1.2, 0.2, 0.2], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    )
    triangles = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]).T
    buffers = build_metal_geometry_buffers(
        _mock_grid(vertices, triangles),
        np.array([2, 2, 2, 2]),
        SimpleNamespace(local2global=triangles.T, global_dof_count=4),
        _mock_dp0(4),
    )
    with pytest.raises(MetalGeometryError, match="boundary vertices on X=0"):
        validate_native_symmetry_plane(buffers, "yz")
    assert validate_native_symmetry_plane(buffers, "yz", require_plane_contact=False) == "yz"
    shifted = vertices.copy()
    shifted[0] -= 0.5  # crossing into X<0 is still refused
    buffers = build_metal_geometry_buffers(
        _mock_grid(shifted, triangles),
        np.array([2, 2, 2, 2]),
        SimpleNamespace(local2global=triangles.T, global_dof_count=4),
        _mock_dp0(4),
    )
    with pytest.raises(MetalGeometryError, match="positive-x"):
        validate_native_symmetry_plane(buffers, "yz", require_plane_contact=False)
