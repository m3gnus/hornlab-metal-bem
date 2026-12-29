"""Sign of the Robin (impedance) wall, against a series solution and a power balance.

Convention: time factor e^{-i omega t}, normals n pointing out of the body into
the air, beta = rho*c/Zs with Zs = p / (velocity INTO the wall). Momentum gives
dp/dn = i*omega*rho*v_n, and the wall moves with v_n = -p/Zs, so

    dp/dn = -i*k*beta*p,      Re(beta) > 0 absorbs.

The reference shares nothing with the boundary-element code: a sphere with
driven and lossy latitude zones is expanded in outgoing spherical harmonics
h_n(kr) P_n(cos theta), and the mixed boundary condition is solved by Galerkin
projection on the Legendre polynomials. Comparing solver paths with each other
cannot catch a sign they share; this can.
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy.special import eval_legendre, spherical_jn, spherical_yn

import hornlab_metal_bem as metal_bem
from hornlab_metal_bem._constants import SPEED_OF_SOUND
from hornlab_metal_bem.mesh import LoadedMesh, make_pure_grid
from hornlab_metal_bem.result import MeshInfo
from native_helper_guard import require_fresh_native_helper

RADIUS = 0.10
RHO = 1.2041
ROWS = 10                       # latitude rows per quarter meridian
CAP_ROW = 5                     # driven cap: 0..45 degrees
RIGID, DRIVE, WALL = 1, 2, 8
FREQUENCIES = np.array([400.0, 900.0, 1500.0])
_ANGLES = np.radians([0.0, 40.0, 80.0, 120.0, 160.0])


def _zone_sphere(*, keep=None, both_caps=False) -> LoadedMesh:
    """Octahedral sphere whose rows lie on circles of latitude.

    ``keep`` selects a mirror-reduced part: 'yz', 'yz+xz' or 'xy'.
    """
    vertices, index = [], {}

    def vertex(row, step):
        # row 0 = north pole, ROWS = equator, 2*ROWS = south pole
        count = 4 * min(row, 2 * ROWS - row)
        step = step % count if count else 0
        if (row, step) not in index:
            theta = 0.5 * np.pi * row / ROWS
            phi = 2.0 * np.pi * step / count if count else 0.0
            index[row, step] = len(vertices)
            vertices.append(
                (np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta))
            )
        return index[row, step]

    triangles, rows = [], []
    for south in (False, True):
        for ring in range(ROWS):
            for quadrant in range(4):
                for step in range(ring + 1):
                    def at(local_row, local_step):
                        row = 2 * ROWS - local_row if south else local_row
                        return vertex(row, quadrant * local_row + local_step)

                    outer = [at(ring, step), at(ring + 1, step), at(ring + 1, step + 1)]
                    faces = [outer]
                    if step < ring:
                        faces.append([at(ring, step), at(ring + 1, step + 1), at(ring, step + 1)])
                    triangles.extend(faces)
                    rows.extend([2 * ROWS - 1 - ring if south else ring] * len(faces))
    xyz = np.array(vertices)
    xyz[np.abs(xyz) < 1e-12] = 0.0
    tri = np.array(triangles, dtype=np.int32)
    rows = np.array(rows)
    corners = xyz[tri]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    inward = np.einsum("ij,ij->i", normals, corners.mean(axis=1)) < 0
    tri[inward] = tri[inward][:, [0, 2, 1]]

    tags = np.full(len(tri), WALL, dtype=np.int32)
    tags[rows < CAP_ROW] = DRIVE
    if both_caps:
        tags[rows >= 2 * ROWS - CAP_ROW] = DRIVE
    kept = np.ones(len(tri), dtype=bool)
    for name, axis in (("yz", 0), ("xz", 1), ("xy", 2)):
        if keep and name in keep.split("+"):
            kept &= np.all(corners[:, :, axis] >= 0.0, axis=1)
    tri, tags = tri[kept], tags[kept]
    used, flat = np.unique(tri, return_inverse=True)
    tri = flat.reshape(-1, 3).astype(np.int32)
    xyz = xyz[used] * RADIUS
    return LoadedMesh(
        grid=make_pure_grid(xyz, tri),
        physical_tags=tags,
        info=MeshInfo(
            n_vertices=len(xyz),
            n_triangles=len(tri),
            physical_groups={DRIVE: "drive", WALL: "wall"},
            bounding_box_m=(xyz.min(axis=0), xyz.max(axis=0)),
        ),
    )


def _points(radius=0.6, angles=_ANGLES):
    # Off both mirror planes, on the positive side of each.
    phi = np.radians(25.0)
    return radius * np.column_stack(
        [np.sin(angles) * np.cos(phi), np.sin(angles) * np.sin(phi), np.cos(angles)]
    )


def series_solution(frequency_hz, beta, *, sign=-1.0, both_caps=False,
                    angles=_ANGLES, radius=0.6, order=90):
    """Return (field pressure, drive W, wall-absorbed W, radiated W).

    ``sign`` is the sign of i*k*beta in dp/dn; -1 is physical, +1 the reversed
    condition the tests must be able to tell apart. Unit drive velocity.
    """
    omega = 2.0 * np.pi * frequency_hz
    k = omega / SPEED_OF_SOUND
    n = np.arange(order)

    def hankel(x, derivative=False):
        return spherical_jn(n, x, derivative) + 1j * spherical_yn(n, x, derivative)

    edge = np.cos(0.5 * np.pi * CAP_ROW / ROWS)
    breaks = [-1.0, -edge, edge, 1.0]
    x0, w0 = np.polynomial.legendre.leggauss(160)
    x = np.concatenate([0.5 * (b - a) * x0 + 0.5 * (a + b) for a, b in zip(breaks, breaks[1:])])
    w = np.concatenate([0.5 * (b - a) * w0 for a, b in zip(breaks, breaks[1:])])
    driven = (x > edge) | (both_caps & (x < -edge))
    legendre = np.array([eval_legendre(m, x) for m in n])
    slope = k * hankel(k * RADIUS, True) / hankel(k * RADIUS)
    wall = np.where(driven, 0.0, beta)
    # sum c_n [slope_n - sign*i*k*wall(x)] P_n(x) = i*omega*rho*v(x)
    matrix = np.einsum("mq,nq,nq,q->mn", legendre, legendre,
                       slope[:, None] - sign * 1j * k * wall[None, :], w)
    rhs = np.einsum("mq,q,q->m", legendre, w, 1j * omega * RHO * driven)
    c = np.linalg.solve(matrix, rhs)

    p = c @ legendre
    # Prescribed drive velocity and wall loss Re(beta)|p|^2/(2 rho c), rather
    # than the series velocity, which rings at the edge of the cap. The radiated
    # power comes from the coefficients alone, so the balance is a real check.
    area = w * 2.0 * np.pi * RADIUS**2
    drive = np.sum(0.5 * np.real(p) * driven * area)
    absorbed = -sign * np.sum(0.5 * np.real(wall) * np.abs(p) ** 2 * area) / (RHO * SPEED_OF_SOUND)
    velocity_n = slope * c / (1j * omega * RHO)
    radiated = np.sum(
        0.5 * np.real(c * np.conj(velocity_n)) * 4.0 * np.pi * RADIUS**2 / (2 * n + 1)
    )
    field = np.array([
        np.sum(c * hankel(k * radius) / hankel(k * RADIUS) * eval_legendre(n, np.cos(a)))
        for a in angles
    ])
    return field, drive, absorbed, radiated


def _relative(actual, expected):
    return float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))


def _config(beta, *, angles=_ANGLES, **overrides):
    points = _points(angles=angles)
    settings = dict(
        velocity_mode="velocity",
        velocity_sources={DRIVE: 1.0},
        impedance_sources={WALL: beta},
        air_density=RHO,
        observation=metal_bem.ObservationConfig(
            planes=["probe"], angle_count=len(points), custom_points={"probe": points}
        ),
        frame_override=metal_bem.ObservationFrame(
            axis=np.array([0.0, 0.0, 1.0]), origin=np.zeros(3),
            u=np.array([1.0, 0.0, 0.0]), v=np.array([0.0, 1.0, 0.0]),
            mouth_center=np.zeros(3), source_center=np.zeros(3),
        ),
    )
    return metal_bem.native_config(**{**settings, **overrides})


CHIEF = np.array([[0.02, 0.015, 0.01], [-0.015, 0.02, -0.01], [0.01, -0.02, 0.03],
                  [0.03, 0.01, -0.02], [-0.01, -0.03, 0.02], [0.005, 0.01, -0.035]])

CASES = {
    "corrected": dict(),
    "reference": dict(metal_native_assembly_mode="reference"),
    "optimized": dict(metal_native_assembly_mode="optimized"),
    "parity": dict(metal_native_assembly_mode="parity"),
    "complex_k": dict(formulation="complex_k", complex_k_shift=0.005),
    "complex_k_reference": dict(
        formulation="complex_k", complex_k_shift=0.005,
        metal_native_assembly_mode="reference",
    ),
    "chief": dict(chief_points=CHIEF),
    "symmetry_yz": dict(native_symmetry_plane="yz"),
    "symmetry_yz_xz": dict(native_symmetry_plane="yz+xz"),
    "symmetry_xy": dict(native_symmetry_plane="xy"),
    "ground_xy": dict(ground_plane="xy"),
}


def test_series_reference_conserves_power_and_absorbs():
    """The reference itself: energy balances, and only -i*k*beta is passive."""
    for frequency in FREQUENCIES:
        for beta in (0.3, 1.0, 0.4 - 0.3j):
            _, drive, absorbed, radiated = series_solution(frequency, beta)
            assert drive == pytest.approx(absorbed + radiated, rel=5e-3)
            assert absorbed > 0.0
            assert series_solution(frequency, beta, sign=1.0)[2] < 0.0


@pytest.mark.slow
@pytest.mark.parametrize("beta", [1.0 + 0.0j, 0.4 - 0.3j], ids=["matched", "reactive"])
@pytest.mark.parametrize("case", CASES)
def test_lossy_wall_matches_series_solution(case, beta):
    require_fresh_native_helper()
    overrides = CASES[case]
    plane = overrides.get("native_symmetry_plane") or overrides.get("ground_plane")
    both = plane == "xy"
    angles = _ANGLES[:3] if both else _ANGLES
    result = metal_bem.solve_frequencies(
        _zone_sphere(keep=plane, both_caps=both),
        FREQUENCIES,
        _config(beta, angles=angles, **overrides),
    )
    for row, frequency in zip(result.pressure_complex, FREQUENCIES):
        physical = series_solution(frequency, beta, both_caps=both, angles=angles)[0]
        reversed_ = series_solution(frequency, beta, sign=1.0, both_caps=both, angles=angles)[0]
        error = _relative(row.ravel(), physical)
        # 'optimized' and 'parity' leave out the near corrections by design: a
        # RIGID sphere on this mesh is 4.5% off there (1.8% when corrected), and
        # both shrink with refinement.
        limit = 0.06 if case in ("optimized", "parity") else 0.04
        assert error < limit, f"{frequency} Hz: {error:.3f} from the series solution"
        assert _relative(row.ravel(), reversed_) > 0.15


@pytest.mark.slow
@pytest.mark.parametrize(
    ("variable", "value"),
    [
        ("DUFFY_MODE", "cpu"),
        ("DUFFY_MODE", "gpu_blocks"),
        ("REGULAR_ASSEMBLY_IMPL", "pair_atomic"),
        ("REGULAR_ASSEMBLY_IMPL", "entrywise"),
        ("REGULAR_ASSEMBLY_IMPL", "block_staged"),
    ],
)
def test_lossy_wall_sign_for_each_assembly_kernel(monkeypatch, variable, value):
    require_fresh_native_helper()
    monkeypatch.setenv(f"HORNLAB_METAL_BEM_NATIVE_{variable}", value)
    result = metal_bem.solve_frequencies(_zone_sphere(), FREQUENCIES, _config(1.0))
    for row, frequency in zip(result.pressure_complex, FREQUENCIES):
        assert _relative(row.ravel(), series_solution(frequency, 1.0)[0]) < 0.04


@pytest.mark.slow
def test_lossy_wall_takes_power_out_of_the_field():
    """Power into the wall is positive and closes the balance, traces included."""
    require_fresh_native_helper()
    mesh = _zone_sphere()
    result = metal_bem.solve_multi_source(
        mesh, [{DRIVE: 1.0}, {DRIVE: 2.0}],
        _config(1.0, return_surface_traces=True), frequencies_hz=FREQUENCIES,
    )[0]
    corners = np.asarray(mesh.grid.vertices).T[np.asarray(mesh.grid.elements).T]
    areas = 0.5 * np.linalg.norm(
        np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1
    )
    wall = mesh.physical_tags == WALL
    for i, frequency in enumerate(FREQUENCIES):
        omega = 2.0 * np.pi * frequency
        p = result.surface_pressure_complex[i][np.asarray(mesh.grid.elements)].mean(axis=0)
        velocity = result.surface_neumann_complex[i] / (1j * omega * RHO)
        flux = 0.5 * np.real(p * np.conj(velocity)) * areas
        _, drive, absorbed, _ = series_solution(frequency, 1.0)
        assert -flux[wall].sum() == pytest.approx(absorbed, rel=0.06)
        assert flux[~wall].sum() == pytest.approx(drive, rel=0.06)
