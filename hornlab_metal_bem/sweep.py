"""Native Metal frequency sweep execution."""
from __future__ import annotations

from dataclasses import replace
import logging
import math
import os
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from numpy.typing import NDArray

from ._constants import REFERENCE_PRESSURE, SPEED_OF_SOUND
from .backends import AssemblyBackendUnavailable
from .bie import (
    _build_driver_neumann_coeffs,
    _build_source_face_scale,
    _compute_impedance,
    _face_indices_for_tags,
    compute_surface_pressure_avg,
    integrate_driven_surface_power,
    normal_velocity_from_driver_neumann,
)
from .config import (
    AxialProfile,
    BIEFormulation,
    GROUND_PLANE_NORMAL_AXIS,
    NATIVE_GROUND_PLANES,
    NATIVE_SYMMETRY_PLANES,
    SolveConfig,
    _effective_axial_tags,
    _impedance_source_tag,
    _validated_impedance_sources,
    _validated_velocity_sources,
)
from .field_traces import (
    _native_field_env_overrides,
    _total_neumann_from_surface_pressure,
)
from .mesh import LoadedMesh, make_pure_function_spaces
from .observation import (
    ObservationFrame,
    build_mirror_evaluation_classes,
    build_observation_points,
    build_sphere_grid_points,
    integrate_sphere_radiated_power,
    sphere_grid_solid_angle_weights,
)
from .result import SolveResult
from .source_identity import solver_source_identity

logger = logging.getLogger(__name__)

_SMOKE_VALIDATED_HELPERS: dict[tuple[str, float], bool] = {}
_SPHERE_SYMMETRY_DEDUPE_ENV = "HORNLAB_METAL_BEM_SPHERE_SYMMETRY_DEDUPE"


def _runtime_identity(runtime):
    """Record both the selected native helper and executing Python sources."""
    from .metal.native import _native_runtime_identity

    return {**_native_runtime_identity(runtime), "source": solver_source_identity()}


def _discover_runtime_smoke_cached():
    """Native runtime discovery that skips the smoke subprocess when this
    process already smoke-validated the same helper binary (path + mtime)."""
    from .metal.native import discover_native_runtime

    runtime = discover_native_runtime(run_smoke_test=False)
    if not runtime.available or runtime.helper_executable_path is None:
        return discover_native_runtime(run_smoke_test=True)

    try:
        key = (
            str(runtime.helper_executable_path),
            runtime.helper_executable_path.stat().st_mtime,
        )
    except OSError:
        return discover_native_runtime(run_smoke_test=True)

    if key in _SMOKE_VALIDATED_HELPERS:
        return runtime

    runtime = discover_native_runtime(run_smoke_test=True)
    if runtime.available:
        _SMOKE_VALIDATED_HELPERS[key] = True
    return runtime


def _build_frequency_grid(config: SolveConfig) -> NDArray[np.float64]:
    if config.freq_spacing == "log":
        return np.geomspace(config.freq_min_hz, config.freq_max_hz, config.freq_count)
    return np.linspace(config.freq_min_hz, config.freq_max_hz, config.freq_count)


def should_route_native_metal(config: SolveConfig) -> bool:
    """Return true when the native Metal path can run this config."""
    if (
        config.native_symmetry_plane is not None
        and config.native_symmetry_plane not in NATIVE_SYMMETRY_PLANES
    ):
        raise AssemblyBackendUnavailable(
            "native_symmetry_plane must be None or one of "
            + ", ".join(repr(p) for p in NATIVE_SYMMETRY_PLANES)
        )
    if (
        config.ground_plane is not None
        and config.ground_plane not in NATIVE_GROUND_PLANES
    ):
        raise AssemblyBackendUnavailable(
            "ground_plane must be None or one of "
            + ", ".join(repr(p) for p in NATIVE_GROUND_PLANES)
        )
    return True


def _read_f32_exact(path: Path, count: int) -> NDArray[np.float32]:
    values = np.fromfile(path, dtype="<f4")
    if values.size != count:
        raise RuntimeError(
            f"native result file {path} holds {values.size} float32 values, "
            f"expected {count}"
        )
    return values


def _read_complex_f32(
    real_path: Path,
    imag_path: Path,
    shape: tuple[int, ...],
    *,
    dtype: type[np.complex64] | type[np.complex128] = np.complex64,
) -> NDArray[np.complex64] | NDArray[np.complex128]:
    count = int(np.prod(shape))
    values = np.empty(shape, dtype=dtype)
    values.real = _read_f32_exact(real_path, count).reshape(shape)
    imag = _read_f32_exact(imag_path, count).reshape(shape)
    # ``real + 1j * imag`` normalized a negative imaginary zero to +0.0 as a
    # side effect of the complex multiply; reproduce that in-place without
    # materializing the multiply and addition temporaries. The real component
    # is NOT bit-identical to that expression: the old form also flipped a
    # stored real -0.0 to +0.0 whenever the paired imaginary part was >= +0.0
    # (and turned a non-finite imaginary part into a NaN real part). Here the
    # real bytes the helper wrote are preserved exactly.
    np.add(imag, np.float32(0.0), out=imag)
    values.imag = imag
    return values


def _warn_iterative_solve_formulation(config: SolveConfig) -> None:
    """Warn when GMRES is asked to solve the undamped ``standard`` operator.

    A body enclosing a sizeable air volume has a dense interior Dirichlet
    spectrum -- on a 0.54 m enclosure above ~6 kHz, dense enough that no
    frequency placement avoids it. The direct LU does not care: those resonances
    lift the condition number to a few times 1e4, which costs a float32 LU
    nothing. GMRES cares a great deal. Measured 2026-09-01 at 8 kHz on a closed
    enclosure, block-Jacobi GMRES needed **344 iterations** under ``standard``
    and **55** under ``complex_k``, same mesh, same preconditioner.

    This warns rather than refuses, for two reasons. The answer is still correct
    -- it is a performance trap, not a wrong result. And the property that
    matters is a trapped interior volume, which no cheap mesh test measures:
    topological closure does not, because every shell the mesher emits is a
    closed two-manifold whether it encloses a cabinet or only its own wall
    thickness. The substantive check is the iteration count itself, which
    ``_warn_slow_iterative_solves`` reports from the solve that actually ran.
    """
    if config.dense_solve_implementation != "gmres":
        return
    if config.formulation != BIEFormulation.STANDARD:
        return
    logger.warning(
        "dense_solve_implementation='gmres' with formulation='standard' solves "
        "the undamped operator. On a body enclosing a sizeable volume this "
        "costs roughly 6x the iterations (measured 344 vs 55 at 8 kHz on a "
        "closed enclosure) for the same answer. Prefer formulation='complex_k' "
        "with the iterative solver."
    )


_GMRES_SLOW_ITERATIONS = 150


def _warn_slow_iterative_solves(
    diagnostics: list[dict], config: SolveConfig
) -> None:
    """Report GMRES runs that needed far more iterations than measured norms.

    150 is the gate this solver was accepted against; real operators measured
    20-35. Crossing it means the operator is behaving unlike anything in the
    Stage 0 study, and the first thing to suspect is an undamped formulation on
    an enclosing body.
    """
    if config.dense_solve_implementation != "gmres":
        return
    worst = 0
    for entry in diagnostics:
        value = entry.get("dense_solve_refine_iterations")
        if isinstance(value, list):
            worst = max([worst, *(int(v) for v in value if v is not None)])
        elif isinstance(value, int):
            worst = max(worst, value)
    if worst <= _GMRES_SLOW_ITERATIONS:
        return
    hint = (
        " The formulation is 'standard'; 'complex_k' damps interior resonances "
        "and measured 6x fewer iterations on an enclosure."
        if config.formulation == BIEFormulation.STANDARD
        else ""
    )
    logger.warning(
        "Iterative solve needed up to %d iterations, past the %d this path was "
        "accepted against (real operators measured 20-35).%s",
        worst,
        _GMRES_SLOW_ITERATIONS,
        hint,
    )


def _native_env_overrides(config: SolveConfig) -> dict[str, str]:
    """Helper-process environment overrides for this solve.

    Passed to the helper subprocess instead of mutating os.environ so
    concurrent solves on different threads cannot race on each other's
    assembly mode or threadgroup overrides.
    """
    overrides: dict[str, str] = {
        "HORNLAB_METAL_BEM_NATIVE_ASSEMBLY_MODE": config.metal_native_assembly_mode,
        "HORNLAB_METAL_BEM_NATIVE_DENSE_SOLVE_DTYPE": config.dense_solve_dtype,
        "HORNLAB_METAL_BEM_NATIVE_DENSE_SOLVE_IMPL": (
            config.dense_solve_implementation
        ),
    }
    overrides.update(_native_field_env_overrides())
    # complex128 zgesv holds a doublecomplex column-major copy alongside the
    # float32 row-major operator, roughly tripling peak solve memory. CHIEF
    # cases route to a complex128 zgels least-squares solve regardless of
    # dense_solve_dtype and hold a slightly larger (n+m) x n copy per worker.
    # Lower the default solve concurrency for both paths unless the caller
    # pinned it (via the env var on os.environ), keeping peak memory bounded.
    if (
        (config.dense_solve_dtype == "float64" or config.chief_points is not None)
        and os.environ.get("HORNLAB_METAL_BEM_NATIVE_SOLVE_CONCURRENCY") is None
    ):
        overrides["HORNLAB_METAL_BEM_NATIVE_SOLVE_CONCURRENCY"] = "3"
    threadgroup_values = {
        "HORNLAB_METAL_BEM_NATIVE_THREADS_PER_GROUP": (
            config.metal_native_threads_per_group
        ),
        "HORNLAB_METAL_BEM_NATIVE_MATRIX_THREADS_PER_GROUP": (
            config.metal_native_matrix_threads_per_group
        ),
        "HORNLAB_METAL_BEM_NATIVE_RHS_THREADS_PER_GROUP": (
            config.metal_native_rhs_threads_per_group
        ),
        "HORNLAB_METAL_BEM_NATIVE_DUFFY_THREADS_PER_GROUP": (
            config.metal_native_duffy_threads_per_group
        ),
        "HORNLAB_METAL_BEM_NATIVE_FIELD_THREADS_PER_GROUP": (
            config.metal_native_field_threads_per_group
        ),
    }
    for name, value in threadgroup_values.items():
        if value is not None:
            overrides[name] = str(value)
    return overrides


def _k_values_for_native(
    frequencies: NDArray[np.float64],
    config: SolveConfig,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    k_real = (
        2.0 * np.pi * frequencies / float(config.speed_of_sound)
    ).astype(np.float32)
    if config.formulation == BIEFormulation.COMPLEX_K:
        k_imag = (k_real.astype(np.float64) * config.complex_k_shift).astype(
            np.float32,
        )
    else:
        k_imag = np.zeros_like(k_real, dtype=np.float32)
    return k_real, k_imag


def _active_impedance_sources(
    physical_tags: NDArray[np.int32],
    config: SolveConfig,
) -> dict[int, complex]:
    active: dict[int, complex] = {}
    if not config.impedance_sources:
        return active
    mesh_tags = {int(tag) for tag in np.unique(physical_tags)}
    for tag, beta in config.impedance_sources.items():
        tag_int = int(tag)
        if tag_int not in mesh_tags:
            logger.warning(
                "impedance_sources references tag %d but mesh has no elements "
                "with that tag; skipping",
                tag_int,
            )
            continue
        active[tag_int] = complex(beta)
    return active


def _impedance_sources_for_frequencies(
    physical_tags: NDArray[np.int32],
    frequencies: NDArray[np.float64],
    config: SolveConfig,
) -> list[dict[int, complex]] | dict[int, complex]:
    """Per-frequency beta dicts (callback) or one static dict (no callback).

    When ``config.impedance_source_callback`` is None this returns the single
    static dict from ``_active_impedance_sources`` (back-compat: one dict reused
    for every case). When a callback is set it is evaluated once per frequency;
    the returned ``{tag: beta}`` OVERRIDES the static value for tags present in
    both and EXTENDS it for new tags. Callback tags not present in the mesh are
    skipped with a warning. Passivity is enforced: any non-finite beta or
    ``Re(beta) < 0`` raises ``ValueError`` (the documented anti-pattern of using
    negative admittance to mask the LF blow-up is rejected here).
    """
    static = _active_impedance_sources(physical_tags, config)
    if config.impedance_source_callback is None:
        return static
    mesh_tags = {int(tag) for tag in np.unique(physical_tags)}
    per_case: list[dict[int, complex]] = []
    for freq in frequencies:
        f = float(freq)
        merged = dict(static)
        callback_betas = _validated_impedance_sources(
            config.impedance_source_callback(f),
            field_name=f"impedance_source_callback({f:.3f}) result",
        )
        for tag, beta in callback_betas.items():
            if tag not in mesh_tags:
                logger.warning(
                    "impedance_source_callback returned tag %d not in mesh; "
                    "skipping",
                    tag,
                )
                continue
            merged[tag] = beta
        per_case.append(merged)
    return per_case


def _build_neumann_rows(
    dp0_space,
    physical_tags: NDArray[np.int32],
    frequencies: NDArray[np.float64],
    config: SolveConfig,
    impedance_sources: list[dict[int, complex]] | dict[int, complex],
    axial_face_scale: NDArray[np.float64] | None = None,
    source_face_scale: NDArray | None = None,
) -> NDArray[np.complex64]:
    """Stack per-frequency Neumann RHS rows.

    ``impedance_sources`` is the per-frequency Robin payload already resolved by
    ``_impedance_sources_for_frequencies`` (a single static dict, or one dict per
    frequency when ``impedance_source_callback`` is set). Its tag set is passed
    into the Neumann builder as the velocity-skip set, so the callback is NEVER
    re-evaluated inside ``bie`` and the skipped tags cannot diverge from the
    Robin tags the solver applies.

    ``source_face_scale`` is the frequency-independent per-face source profile
    multiplier. ``axial_face_scale`` is kept as a back-compat alias for the
    original piston projection. ``None`` keeps the uniform-normal BC. The scale
    is geometry-only, so the caller builds it once and reuses it for every
    frequency row here.
    """
    if source_face_scale is not None:
        if axial_face_scale is not None:
            raise ValueError("pass only one of source_face_scale or axial_face_scale")
        axial_face_scale = source_face_scale

    per_case_list = isinstance(impedance_sources, list)
    resolved_velocity_sources = None
    if config.velocity_source_callback is None:
        resolved_velocity_sources = _validated_velocity_sources(
            config.velocity_sources
        )
        possible_source_tags = resolved_velocity_sources
    else:
        possible_source_tags = np.unique(physical_tags)
    face_indices_by_tag = _face_indices_for_tags(
        physical_tags,
        possible_source_tags,
    )
    rows = []
    for idx, freq in enumerate(frequencies):
        case_sources = (
            impedance_sources[idx] if per_case_list else impedance_sources
        )
        impedance_tags = {int(tag) for tag in case_sources.keys()}
        rows.append(
            _build_driver_neumann_coeffs(
                dp0_space,
                physical_tags,
                2.0 * np.pi * float(freq),
                config,
                np.complex64,
                impedance_tags=impedance_tags,
                source_face_scale=axial_face_scale,
                face_indices_by_tag=face_indices_by_tag,
                resolved_velocity_sources=resolved_velocity_sources,
            )
        )
    return np.stack(rows, axis=0)


def _field_points_3xn(obs_points: NDArray[np.float64]) -> NDArray[np.float32]:
    n_planes, n_angles, _ = obs_points.shape
    return np.ascontiguousarray(
        obs_points.reshape(n_planes * n_angles, 3).T,
        dtype=np.float32,
    )


def _append_sphere_field_points(
    field_points: NDArray[np.float32],
    sphere_points: NDArray[np.float64] | None,
) -> tuple[NDArray[np.float32], int]:
    """Append free-standing sphere points after the polar-arc field points.

    The native field kernel evaluates a flat (3, M) point list, so the sphere
    points ride along in the same solve; ``_system_field`` splits them back off
    by count. Returns the combined (3, M) array and the sphere point count
    (0 when disabled, leaving the arc-only behaviour bit-unchanged).
    """
    if sphere_points is None:
        return field_points, 0
    sphere_3xn = np.ascontiguousarray(
        np.asarray(sphere_points, dtype=np.float64).T, dtype=np.float32
    )
    return np.concatenate([field_points, sphere_3xn], axis=1), int(sphere_3xn.shape[1])


def _resolve_sphere_observation(
    frame: ObservationFrame,
    observation,
) -> tuple[
    NDArray[np.float64] | None,
    NDArray[np.float64] | None,
    NDArray[np.float64] | None,
]:
    """Resolve the sphere observation request to concrete points.

    Explicit ``sphere_points`` pass through unchanged (absolute coordinates,
    caller-owned theta/phi metadata); a ``sphere_grid`` is built here from the
    inferred observation frame so the balloon stays aligned with the polar
    arcs. Returns ``(points, theta_deg, phi_deg)`` — all None when no sphere
    sampling was requested.
    """
    if observation.sphere_points is not None:
        return np.asarray(observation.sphere_points, dtype=np.float64), None, None
    if observation.sphere_grid is not None:
        return build_sphere_grid_points(frame, observation)
    return None, None, None


def _sphere_pressure_from_log(
    solver_log: list[dict],
    n_sphere: int,
) -> NDArray[np.complex128] | None:
    """Stack per-frequency sphere pressure rows recorded in the solver log."""
    if not n_sphere or not solver_log:
        return None
    rows = [entry.get("observation_sphere_pressure_complex") for entry in solver_log]
    if any(row is None for row in rows):
        return None
    return np.stack([np.asarray(row, dtype=np.complex128) for row in rows], axis=0)


def _sphere_symmetry_dedupe_enabled(observation) -> bool:
    """Resolve the per-config setting plus the process-wide A/B escape hatch."""
    if not observation.sphere_symmetry_dedupe:
        return False
    raw = os.environ.get(_SPHERE_SYMMETRY_DEDUPE_ENV)
    if raw is None:
        return True
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def _native_sphere_evaluation_targets(
    sphere_points: NDArray[np.float64] | None,
    config: SolveConfig,
) -> tuple[NDArray[np.float64] | None, NDArray[np.intp] | None]:
    """Dedupe frame-relative native balloons across active mirror planes."""
    if sphere_points is None:
        return None, None
    observation = config.observation
    plane = config.native_symmetry_plane
    if (
        observation.sphere_grid is None
        or plane not in {"yz", "xz", "yz+xz"}
        or not _sphere_symmetry_dedupe_enabled(observation)
    ):
        return sphere_points, None
    return build_mirror_evaluation_classes(sphere_points, plane)


def _sphere_power_from_log(
    solver_log: list[dict],
    config: SolveConfig,
    n_sphere: int,
) -> tuple[NDArray[np.float64] | None, float | None]:
    """Integrate a frame-relative balloon; explicit points have no weights."""
    observation = config.observation
    if observation.sphere_grid is None:
        return None, None
    pressure = _sphere_pressure_from_log(solver_log, n_sphere)
    if pressure is None:
        return None, None
    n_theta, n_phi = observation.sphere_grid
    weights = sphere_grid_solid_angle_weights(
        n_theta,
        n_phi,
        observation.sphere_theta_max_deg,
    )
    power = integrate_sphere_radiated_power(
        pressure,
        distance_m=observation.distance_m,
        solid_angle_weights_sr=weights,
        air_density=config.air_density,
        speed_of_sound=float(config.speed_of_sound),
    )
    return power, float(np.sum(weights))


def _warn_observation_points_inside_the_ground(
    config: SolveConfig,
    obs_points: NDArray[np.float64],
    sphere_points: NDArray[np.float64] | None,
) -> None:
    """Say so when observation points fall inside the rigid half space.

    The image method returns a number everywhere, including on the far side of
    the plane, but that number is the analytic continuation of the exterior
    field into a region the model says is solid. A default 0-180 degree polar
    arc around a body standing on a floor sweeps straight through it, so this
    is the normal way to get meaningless values, not an exotic one. It warns
    rather than raises because the points are legal to ask for -- a caller
    reconstructing the full free-field pair may want exactly them -- and
    because refusing would break the default observation config outright.
    """
    plane = config.ground_plane
    if plane is None:
        return
    axis = GROUND_PLANE_NORMAL_AXIS[plane]
    axis_name = "XYZ"[axis]
    values = [np.asarray(obs_points, dtype=np.float64).reshape(-1, 3)[:, axis]]
    if sphere_points is not None:
        values.append(np.asarray(sphere_points, dtype=np.float64)[:, axis])
    stacked = np.concatenate(values)
    below = int(np.count_nonzero(stacked < 0.0))
    if below == 0:
        return
    warnings.warn(
        f"ground_plane={plane!r} makes {axis_name} < 0 solid, but "
        f"{below} of {stacked.size} observation points lie there. Their "
        "pressure is the analytic continuation of the half-space field, not a "
        "physical result. Restrict the observation arc or sphere to "
        f"{axis_name} >= 0 (for example sphere_theta_max_deg=90 with the frame "
        "axis along the plane), or ignore this if you meant to sample the "
        "mirrored free-field pair.",
        RuntimeWarning,
        stacklevel=3,
    )


def _native_symmetry_surface_multiplier(config: SolveConfig) -> float:
    """How many physical copies of the modelled surface the solve stands for.

    A mirror-reduced symmetry mesh is a fraction of a real body, so its driven
    faces must be counted once per copy. A rigid ground plane's image is not a
    real radiator -- the mesh is already the whole body -- so it counts once,
    however many images the kernel sums.
    """
    if config.ground_plane is not None:
        return 1.0
    symmetry_plane = config.native_symmetry_plane
    if symmetry_plane == "yz+xz":
        return 4.0
    if symmetry_plane in {"yz", "xz", "xy"}:
        return 2.0
    return 1.0


def _surface_power_from_pressure_rows(
    *,
    surface_pressure_rows: list[NDArray[np.complex128]],
    driver_neumann_rows: NDArray[np.complex64],
    completed_frequencies_hz: list[float],
    p1_local2global: NDArray[np.int32],
    face_areas_m2: NDArray[np.float32],
    config: SolveConfig,
) -> NDArray[np.float64] | None:
    """Compute source power from internal P1 pressure and the exact BC rows."""
    count = len(surface_pressure_rows)
    if count == 0:
        return None
    pressure = np.stack(surface_pressure_rows, axis=0)
    local2global = np.asarray(p1_local2global, dtype=np.intp)
    face_pressure = np.mean(pressure[:, local2global], axis=2)
    omega = 2.0 * np.pi * np.asarray(
        completed_frequencies_hz,
        dtype=np.float64,
    )
    velocity = normal_velocity_from_driver_neumann(
        driver_neumann_rows[:count],
        omega,
        config.air_density,
    )
    return integrate_driven_surface_power(
        face_pressure,
        velocity,
        face_areas_m2,
        symmetry_multiplier=_native_symmetry_surface_multiplier(config),
    )


def _surface_power_from_tag_averages(
    *,
    surface_pressure_avg: dict[int, NDArray[np.complex128]],
    source_tags: list[int],
    driver_neumann_rows: NDArray[np.complex64],
    completed_frequencies_hz: list[float],
    physical_tags: NDArray[np.int32],
    face_areas_m2: NDArray[np.float32],
    config: SolveConfig,
) -> NDArray[np.float64]:
    """Fast exact reduction when each source tag has one uniform velocity."""
    count = len(completed_frequencies_hz)
    omega = 2.0 * np.pi * np.asarray(
        completed_frequencies_hz,
        dtype=np.float64,
    )
    velocity = normal_velocity_from_driver_neumann(
        driver_neumann_rows[:count],
        omega,
        config.air_density,
    )
    areas = np.asarray(face_areas_m2, dtype=np.float64)
    power = np.zeros(count, dtype=np.float64)
    for tag in source_tags:
        indices = np.flatnonzero(physical_tags == int(tag))
        if indices.size == 0:
            continue
        tag_velocity = velocity[:, indices]
        reference_velocity = tag_velocity[:, :1]
        if not np.allclose(tag_velocity, reference_velocity, rtol=1.0e-7, atol=0.0):
            raise RuntimeError(
                "uniform source-power reduction received non-uniform face velocity"
            )
        tag_area = float(np.sum(areas[indices]))
        power += 0.5 * np.real(
            surface_pressure_avg[int(tag)][:count]
            * np.conj(reference_velocity[:, 0])
        ) * tag_area
    power *= _native_symmetry_surface_multiplier(config)
    return power


def _mesh_vertices_elements(
    mesh: LoadedMesh,
) -> tuple[NDArray[np.float64], NDArray[np.int32]]:
    vertices = np.asarray(mesh.grid.vertices, dtype=np.float64)
    if vertices.ndim == 2 and vertices.shape[0] == 3 and vertices.shape[1] != 3:
        vertices = vertices.T
    elements = np.asarray(mesh.grid.elements, dtype=np.int32)
    if elements.ndim == 2 and elements.shape[0] == 3 and elements.shape[1] != 3:
        elements = elements.T
    return vertices, elements


def _warn_near_boundary_chief_points(
    mesh: LoadedMesh,
    chief_points: NDArray[np.float64],
    max_edge_m: float,
) -> None:
    """Warn when a CHIEF point sits on or near the boundary surface.

    CHIEF null-field constraint rows are exact only for strictly interior
    points: a point on (or within roughly a quadrature panel of) the wall
    contributes a wrong constraint row that biases the whole least-squares
    solution with no error signal. Distance is approximated as the minimum
    distance to mesh vertices and triangle centroids, which is within one
    edge length of the true surface distance — cheap and adequate for a
    placement sanity check.
    """
    vertices, elements = _mesh_vertices_elements(mesh)
    if elements.size == 0 or max_edge_m <= 0.0:
        return
    centroids = vertices[elements].mean(axis=1)
    anchors = np.vstack([vertices, centroids])
    pts = np.asarray(chief_points, dtype=np.float64).reshape(-1, 3)
    deltas = pts[:, None, :] - anchors[None, :, :]
    min_d = np.sqrt(np.einsum("pak,pak->pa", deltas, deltas)).min(axis=1)
    threshold = 0.5 * float(max_edge_m)
    near = np.nonzero(min_d < threshold)[0]
    if near.size:
        worst = int(near[np.argmin(min_d[near])])
        logger.warning(
            "[hornlab-metal-bem] %d of %d chief_points sit within 0.5*max_edge "
            "(%.4g m) of the boundary mesh (closest: point %d at %.4g m). CHIEF "
            "points must be strictly interior — near-wall points bias the "
            "least-squares solution without any error signal; move them deeper "
            "into the cavity interior.",
            int(near.size),
            int(pts.shape[0]),
            threshold,
            worst,
            float(min_d[worst]),
        )


def _apply_dense_solve_policy(
    diagnostics: dict,
    *,
    threshold: float,
) -> None:
    diagnostics["dense_solve_rcond_warning_threshold"] = float(threshold)
    diagnostics["dense_solve_suspect"] = False
    if threshold <= 0.0:
        return
    raw_rcond = diagnostics.get("dense_solve_rcond")
    if raw_rcond is None:
        # The CHIEF zgels path returns no rcond estimate, so the conditioning
        # policy cannot run there. Mark it explicitly: a plain
        # dense_solve_suspect=False would read as "checked and fine".
        diagnostics["dense_solve_policy_available"] = False
        return
    diagnostics["dense_solve_policy_available"] = True
    try:
        rcond = float(raw_rcond)
    except (TypeError, ValueError):
        return
    if not math.isfinite(rcond):
        return
    if rcond < threshold:
        diagnostics["dense_solve_suspect"] = True
        diagnostics["dense_solve_recommendation"] = (
            "Treat this frequency as suspect; nudge or densify the frequency "
            "grid around the resonance and compare against nearby points. "
            "This flag detects dense-solve conditioning only."
        )


def _apply_mesh_resolution_policy(
    diagnostics: dict,
    *,
    frequency_hz: float,
    mesh_max_edge_m: float,
    elements_per_wavelength_min: float,
    speed_of_sound: float = SPEED_OF_SOUND,
) -> None:
    diagnostics["mesh_max_edge_m"] = float(mesh_max_edge_m)
    diagnostics["mesh_elements_per_wavelength_min"] = float(
        elements_per_wavelength_min
    )
    if mesh_max_edge_m <= 0.0:
        diagnostics["mesh_elements_per_wavelength"] = math.inf
        diagnostics["mesh_max_valid_frequency_hz"] = math.inf
        diagnostics["mesh_resolution_suspect"] = False
        return
    wavelength_m = float(speed_of_sound) / float(frequency_hz)
    elements_per_wavelength = wavelength_m / float(mesh_max_edge_m)
    max_valid_frequency_hz = float(speed_of_sound) / (
        float(elements_per_wavelength_min) * float(mesh_max_edge_m)
    )
    diagnostics["mesh_elements_per_wavelength"] = float(elements_per_wavelength)
    diagnostics["mesh_max_valid_frequency_hz"] = float(max_valid_frequency_hz)
    diagnostics["mesh_resolution_suspect"] = bool(
        elements_per_wavelength < elements_per_wavelength_min
    )


def _system_reductions(
    system,
    mesh: LoadedMesh,
    p1_space,
    source_tags: list[int],
    impedance_source_tag: int,
) -> tuple[complex, dict[int, complex]]:
    if system.impedance is not None and system.surface_pressure_avg is not None:
        return system.impedance, system.surface_pressure_avg

    if system.pressure_real_f32 is None or system.pressure_imag_f32 is None:
        raise RuntimeError(
            "native solve-field result did not include pressure reductions "
            "or surface pressure files"
        )

    pressure_surface = _read_complex_f32(
        Path(system.pressure_real_f32),
        Path(system.pressure_imag_f32),
        tuple(system.pressure_shape),
    )
    p_surface = SimpleNamespace(coefficients=pressure_surface)
    impedance = _compute_impedance(
        mesh.grid,
        p_surface,
        mesh.physical_tags,
        p1_space,
        source_tag=impedance_source_tag,
    )
    pavg = compute_surface_pressure_avg(
        mesh.grid,
        p_surface,
        mesh.physical_tags,
        p1_space,
        source_tags,
    )
    return impedance, pavg


def _system_field(
    system,
    n_planes: int,
    n_angles: int,
    n_sphere: int = 0,
    field_batch_complex: NDArray[np.complex128] | None = None,
    sphere_evaluation_inverse: NDArray[np.intp] | None = None,
) -> tuple[NDArray[np.complex128], NDArray[np.complex128] | None]:
    """Return (arc_pressure, sphere_pressure).

    The flat native field result holds the ``n_planes * n_angles`` polar-arc
    points followed by ``n_sphere`` free-standing sphere points. The arc block is
    reshaped to (n_planes, n_angles); the sphere block is returned flat, or None
    when no sphere points were requested.
    """
    if field_batch_complex is not None:
        if system.field_row_index is None:
            raise RuntimeError("mixed batched and per-case native field results")
        field_complex = field_batch_complex[system.field_row_index]
    else:
        field_complex = _read_complex_f32(
            Path(system.field_real_f32),
            Path(system.field_imag_f32),
            tuple(system.field_shape),
            dtype=np.complex128,
        )
    flat = np.asarray(field_complex).reshape(-1)
    arc_count = n_planes * n_angles
    arc = flat[:arc_count].reshape(n_planes, n_angles)
    sphere = flat[arc_count : arc_count + n_sphere] if n_sphere else None
    if sphere is not None and sphere_evaluation_inverse is not None:
        sphere = sphere[sphere_evaluation_inverse]
    return arc, sphere


def _system_surface_pressure(system) -> NDArray[np.complex128]:
    if system.pressure_real_f32 is None or system.pressure_imag_f32 is None:
        raise RuntimeError("native result did not include requested surface pressure")
    return _read_complex_f32(
        Path(system.pressure_real_f32),
        Path(system.pressure_imag_f32),
        tuple(system.pressure_shape),
        dtype=np.complex128,
    )


def _retained_surface_traces(
    *,
    surface_pressure_rows: list[NDArray[np.complex128]] | None,
    driver_neumann_rows: NDArray[np.complex64],
    p1_local2global: NDArray[np.int32],
    physical_tags: NDArray[np.int32],
    k_real: NDArray[np.float32],
    k_imag: NDArray[np.float32],
    impedance_sources: list[dict[int, complex]] | dict[int, complex],
    return_surface_traces: bool,
) -> tuple[NDArray[np.complex128] | None, NDArray[np.complex128] | None]:
    """Stack retained pressure and reconstruct the helper's total DP0 trace."""
    if surface_pressure_rows is None:
        if return_surface_traces:
            raise RuntimeError("surface trace retention requires surface pressure")
        return None, None
    pressure = np.stack(surface_pressure_rows, axis=0)
    if not return_surface_traces:
        return pressure, None

    count = pressure.shape[0]
    neumann = _total_neumann_from_surface_pressure(
        driver_neumann_rows[:count],
        pressure,
        p1_local2global,
        physical_tags,
        k_real[:count],
        k_imag[:count],
        impedance_sources,
    )
    return pressure, neumann


def _directivity_from_pressure(
    pressure: NDArray[np.complex128],
    on_axis_idx: int,
) -> NDArray[np.float64]:
    # Floor amplitudes at -120 dB SPL so silent points stay finite, the
    # mapping stays monotonic near zero, and log10 never sees 0.
    floor_amplitude = REFERENCE_PRESSURE * 10.0 ** (-120.0 / 20.0)
    amplitudes = np.maximum(np.abs(pressure), floor_amplitude)
    spl_raw = 20.0 * np.log10(amplitudes / REFERENCE_PRESSURE)
    return spl_raw - spl_raw[:, on_axis_idx][:, None]


def _append_system_result(
    *,
    frequency_hz: float,
    system,
    backend: str,
    timing_s: float,
    mesh: LoadedMesh,
    p1_space,
    source_tags: list[int],
    impedance_source_tag: int,
    n_planes: int,
    n_angles: int,
    on_axis_idx: int,
    field_batch_complex: NDArray[np.complex128] | None,
    n_sphere: int = 0,
    sphere_total: int = 0,
    sphere_evaluation_inverse: NDArray[np.intp] | None = None,
    surface_pavg: dict[int, list[complex]],
    pressure_rows: list[NDArray[np.complex128]],
    spl_rows: list[NDArray[np.float64]],
    impedance_rows: list[complex],
    surface_pressure_rows: list[NDArray[np.complex128]] | None,
    native_diagnostics_rows: list[dict],
    solver_log: list[dict],
    completed_freqs: list[float],
    dense_solve_rcond_warning_threshold: float = 0.0,
    mesh_max_edge_m: float = 0.0,
    mesh_elements_per_wavelength_min: float = 6.0,
    speed_of_sound: float = SPEED_OF_SOUND,
) -> dict:
    impedance, pavg = _system_reductions(
        system,
        mesh,
        p1_space,
        source_tags,
        impedance_source_tag,
    )
    for tag in source_tags:
        surface_pavg[tag].append(pavg[tag])

    pressure, sphere_pressure = _system_field(
        system,
        n_planes,
        n_angles,
        n_sphere,
        field_batch_complex,
        sphere_evaluation_inverse,
    )
    directivity = _directivity_from_pressure(pressure, on_axis_idx)
    native_diagnostics = dict(getattr(system, "diagnostics", {}) or {})
    _apply_dense_solve_policy(
        native_diagnostics,
        threshold=dense_solve_rcond_warning_threshold,
    )
    _apply_mesh_resolution_policy(
        native_diagnostics,
        frequency_hz=frequency_hz,
        mesh_max_edge_m=mesh_max_edge_m,
        elements_per_wavelength_min=mesh_elements_per_wavelength_min,
        speed_of_sound=speed_of_sound,
    )
    native_diagnostics["sphere_targets"] = int(sphere_total)
    native_diagnostics["sphere_evaluation_targets"] = int(n_sphere)
    native_diagnostics["sphere_symmetry_dedupe"] = bool(
        sphere_evaluation_inverse is not None
    )
    log_entry = {
        "frequency_hz": frequency_hz,
        "iterations": None,
        "timing_s": timing_s,
        "backend": backend,
        "assembly_s": float(system.assembly_s),
        "dense_solve_s": float(system.dense_solve_s),
        "field_s": float(system.field_s),
        "lapack_info": int(system.lapack_info),
        "impedance": impedance,
        "native_diagnostics": native_diagnostics,
        "observation_sphere_pressure_complex": sphere_pressure,
    }

    completed_freqs.append(frequency_hz)
    pressure_rows.append(pressure)
    spl_rows.append(directivity)
    impedance_rows.append(impedance)
    if surface_pressure_rows is not None:
        surface_pressure_rows.append(_system_surface_pressure(system))
    native_diagnostics_rows.append(native_diagnostics)
    solver_log.append(log_entry)
    return log_entry


def run_sweep_native_metal(
    mesh: LoadedMesh,
    frequencies: NDArray[np.float64],
    frame: ObservationFrame,
    config: SolveConfig,
) -> SolveResult:
    """Run an explicit experimental standard-Neumann sweep with native Metal.

    The native helper currently accelerates corrected dense assembly and
    exterior field evaluation. Linear solving remains a general dense CPU solve
    from the assembled non-Hermitian system.
    """
    should_route_native_metal(config)
    if config.return_surface_traces and config.aperture_tag is not None:
        raise ValueError(
            "return_surface_traces is unavailable for coupled infinite-baffle "
            "solves because aperture Neumann unknowns are not retained"
        )
    frequencies = np.asarray(frequencies, dtype=np.float64)
    if frequencies.size == 0:
        raise ValueError("frequencies must contain at least one value")

    _warn_iterative_solve_formulation(config)

    mesh_tags = {int(tag) for tag in np.unique(mesh.physical_tags)}
    missing_tags = sorted(set(config.velocity_sources) - mesh_tags)
    if missing_tags:
        raise ValueError(
            f"velocity_sources tags {missing_tags} are not present in the mesh; "
            f"available physical tags: {sorted(mesh_tags)}"
        )

    try:
        from .metal.geometry import _build_metal_geometry_buffers_with_max_edge
        from .metal.native import MetalNativeStandardSession
    except Exception as exc:  # pragma: no cover - import/runtime specific.
        raise AssemblyBackendUnavailable(
            f"Native Metal helper could not be imported: {exc}"
        ) from exc

    runtime = _discover_runtime_smoke_cached()
    if not runtime.available:
        reason = "; ".join(runtime.unavailable_reasons)
        raise AssemblyBackendUnavailable(reason)

    runtime_identity = _runtime_identity(runtime)
    t_total = time.time()
    obs_points, angles_deg = build_observation_points(frame, config.observation)
    p1_space, dp0_space = make_pure_function_spaces(mesh.grid)
    geometry_buffers, mesh_max_edge_m = _build_metal_geometry_buffers_with_max_edge(
        mesh.grid,
        mesh.physical_tags,
        p1_space,
        dp0_space,
    )

    source_tags = list(config.velocity_sources.keys())
    # Per-face source profile multiplier, built once (geometry-only) and reused
    # for every frequency row. The frame axis is symmetry-projected, so reduced
    # (half/quarter) caps stay on-axis. None keeps the uniform-normal BC.
    source_face_scale = _build_source_face_scale(
        mesh.grid,
        mesh.physical_tags,
        config,
        frame.axis,
        frame.source_center,
    )
    # Per-frequency beta dicts when impedance_source_callback is set, else a
    # single static dict. Computed once here (before the streaming/non-streaming
    # branch split) so both branches send the identical per-case payloads.
    impedance_sources_arg = _impedance_sources_for_frequencies(
        mesh.physical_tags, frequencies, config
    )
    # CHIEF interior overdetermination points, (m, 3) metres in the mesh frame.
    # Marshal to the (3, m) float32 layout the helper reader expects (same as the
    # observation points). None leaves the solve a plain square LU/zgesv solve.
    chief_points_3xm = None
    if config.chief_points is not None:
        chief_points_3xm = np.ascontiguousarray(
            np.asarray(config.chief_points, dtype=np.float64).T, dtype=np.float32
        )
        _warn_near_boundary_chief_points(
            mesh,
            np.asarray(config.chief_points, dtype=np.float64),
            mesh_max_edge_m,
        )
    surface_pavg: dict[int, list[complex]] = {tag: [] for tag in source_tags}
    pressure_rows: list[NDArray[np.complex128]] = []
    spl_rows: list[NDArray[np.float64]] = []
    impedance_rows: list[complex] = []
    retain_surface_pressure = (
        config.return_surface_pressure or config.return_surface_traces
    )
    # Uniform normal velocity can use the helper's exact area-weighted tag
    # pressure reductions. A varying face profile needs the P1 trace; retain it
    # internally for that reduction without exposing it on SolveResult.
    needs_surface_pressure_for_power = source_face_scale is not None
    surface_pressure_rows: list[NDArray[np.complex128]] | None = (
        []
        if retain_surface_pressure or needs_surface_pressure_for_power
        else None
    )
    native_diagnostics_rows: list[dict] = []
    solver_log: list[dict] = []
    completed_freqs: list[float] = []
    on_axis_idx = int(np.argmin(np.abs(angles_deg)))
    impedance_source_tag = _impedance_source_tag(config.velocity_sources)
    n_planes, n_angles, _ = obs_points.shape
    sphere_points_arr, sphere_theta_deg, sphere_phi_deg = _resolve_sphere_observation(
        frame, config.observation
    )
    n_sphere = 0 if sphere_points_arr is None else int(sphere_points_arr.shape[0])
    _warn_observation_points_inside_the_ground(
        config, obs_points, sphere_points_arr
    )
    sphere_evaluation_points, sphere_evaluation_inverse = (
        _native_sphere_evaluation_targets(sphere_points_arr, config)
    )
    field_points, n_sphere_evaluation = _append_sphere_field_points(
        _field_points_3xn(obs_points), sphere_evaluation_points
    )

    with MetalNativeStandardSession.create_session(
        geometry_buffers=geometry_buffers,
        symmetry_plane=config.native_symmetry_plane,
        ground_plane=config.ground_plane,
        ground_plane_min_clearance_m=config.ground_plane_min_clearance_m,
        aperture_tag=config.aperture_tag,
        velocity_source_tags=source_tags,
        check_open_edges=config.native_check_open_edges,
        require_plane_contact=not config.native_symmetry_complete_images,
        runtime_status=runtime,
        extra_env=_native_env_overrides(config),
    ) as session:
        if config.on_frequency_result is None:
            freq_values = np.asarray(frequencies, dtype=np.float64)
            k_values, k_imag_values = _k_values_for_native(freq_values, config)
            neumann_rows = _build_neumann_rows(
                dp0_space,
                mesh.physical_tags,
                freq_values,
                config,
                impedance_sources_arg,
                source_face_scale=source_face_scale,
            )

            logger.info(
                "Running %d-frequency native Metal resident assembly/solve/field batch.",
                len(freq_values),
            )
            systems = session.assemble_solve_evaluate_standard_neumann_batch(
                freq_values,
                k_values,
                neumann_rows,
                field_points,
                formulation=config.formulation,
                k_imag_f32=k_imag_values,
                impedance_sources=impedance_sources_arg,
                batch_id="all_observation_planes",
                operation_id="assembly-solve-field-resident-batch",
                source_tags=source_tags,
                impedance_source_tag=impedance_source_tag,
                write_surface_pressure=(
                    retain_surface_pressure or needs_surface_pressure_for_power
                ),
                write_batched_field=True,
                dense_solve_dtype=config.dense_solve_dtype,
                chief_points=chief_points_3xm,
                chief_weight=config.chief_weight,
            )
            field_batch_complex: NDArray[np.complex128] | None = None
            if systems and systems[0].field_row_index is not None:
                first = systems[0]
                if first.field_batch_shape is None:
                    raise RuntimeError("native batched field result missing shape")
                field_batch_complex = _read_complex_f32(
                    Path(first.field_real_f32),
                    Path(first.field_imag_f32),
                    tuple(first.field_batch_shape),
                    dtype=np.complex128,
                )

            for i, (freq, system) in enumerate(zip(freq_values, systems)):
                frequency_hz = float(freq)
                timing_s = (
                    float(system.assembly_s)
                    + float(system.dense_solve_s)
                    + float(system.field_s)
                )
                _append_system_result(
                    frequency_hz=frequency_hz,
                    system=system,
                    backend="native_metal_resident_assembly_solve_field_batch",
                    timing_s=timing_s,
                    mesh=mesh,
                    p1_space=p1_space,
                    source_tags=source_tags,
                    impedance_source_tag=impedance_source_tag,
                    n_planes=n_planes,
                    n_angles=n_angles,
                    on_axis_idx=on_axis_idx,
                    field_batch_complex=field_batch_complex,
                    n_sphere=n_sphere_evaluation,
                    sphere_total=n_sphere,
                    sphere_evaluation_inverse=sphere_evaluation_inverse,
                    surface_pavg=surface_pavg,
                    pressure_rows=pressure_rows,
                    spl_rows=spl_rows,
                    impedance_rows=impedance_rows,
                    surface_pressure_rows=surface_pressure_rows,
                    native_diagnostics_rows=native_diagnostics_rows,
                    solver_log=solver_log,
                    completed_freqs=completed_freqs,
                    dense_solve_rcond_warning_threshold=(
                        config.dense_solve_rcond_warning_threshold
                    ),
                    mesh_max_edge_m=mesh_max_edge_m,
                    mesh_elements_per_wavelength_min=(
                        config.mesh_elements_per_wavelength_min
                    ),
                    speed_of_sound=config.speed_of_sound,
                )
                if config.progress_callback is not None:
                    config.progress_callback(i, len(freq_values), frequency_hz)
        else:
            freq_values = np.asarray(frequencies, dtype=np.float64)
            k_values, k_imag_values = _k_values_for_native(freq_values, config)
            neumann_rows = _build_neumann_rows(
                dp0_space,
                mesh.physical_tags,
                freq_values,
                config,
                impedance_sources_arg,
                source_face_scale=source_face_scale,
            )
            logger.info(
                "Running %d-frequency native Metal streamed assembly/solve/field batch.",
                len(freq_values),
            )

            def _on_case_result(i: int, system) -> bool | None:
                frequency_hz = float(freq_values[i])
                logger.info(
                    "[%d/%d] %.1f Hz (native Metal %s assembly)",
                    i + 1,
                    len(freq_values),
                    frequency_hz,
                    config.metal_native_assembly_mode,
                )
                timing_s = (
                    float(system.assembly_s)
                    + float(system.dense_solve_s)
                    + float(system.field_s)
                )
                log_entry = _append_system_result(
                    frequency_hz=frequency_hz,
                    system=system,
                    backend="native_metal_resident_assembly_solve_field_streamed",
                    timing_s=timing_s,
                    mesh=mesh,
                    p1_space=p1_space,
                    source_tags=source_tags,
                    impedance_source_tag=impedance_source_tag,
                    n_planes=n_planes,
                    n_angles=n_angles,
                    on_axis_idx=on_axis_idx,
                    field_batch_complex=None,
                    n_sphere=n_sphere_evaluation,
                    sphere_total=n_sphere,
                    sphere_evaluation_inverse=sphere_evaluation_inverse,
                    surface_pavg=surface_pavg,
                    pressure_rows=pressure_rows,
                    spl_rows=spl_rows,
                    impedance_rows=impedance_rows,
                    surface_pressure_rows=surface_pressure_rows,
                    native_diagnostics_rows=native_diagnostics_rows,
                    solver_log=solver_log,
                    completed_freqs=completed_freqs,
                    dense_solve_rcond_warning_threshold=(
                        config.dense_solve_rcond_warning_threshold
                    ),
                    mesh_max_edge_m=mesh_max_edge_m,
                    mesh_elements_per_wavelength_min=(
                        config.mesh_elements_per_wavelength_min
                    ),
                    speed_of_sound=config.speed_of_sound,
                )
                if config.progress_callback is not None:
                    config.progress_callback(i, len(freq_values), frequency_hz)
                callback_entry = {
                    **log_entry,
                    "observation_pressure_complex": pressure_rows[-1],
                    "observation_directivity_db": spl_rows[-1],
                    "observation_angles_deg": angles_deg,
                    "observation_planes": config.observation.planes,
                }
                if config.on_frequency_result(i, frequency_hz, callback_entry) is False:
                    logger.info("Early stop requested after %.1f Hz", frequency_hz)
                    return False
                return None

            # One resident helper invocation for the whole sweep; per-case
            # results stream back as each frequency completes, and a False
            # callback return terminates the helper early.
            session.assemble_solve_evaluate_standard_neumann_batch(
                freq_values,
                k_values,
                neumann_rows,
                field_points,
                formulation=config.formulation,
                k_imag_f32=k_imag_values,
                impedance_sources=impedance_sources_arg,
                batch_id="all_observation_planes",
                operation_id="assembly-solve-field-resident-stream",
                source_tags=source_tags,
                impedance_source_tag=impedance_source_tag,
                write_surface_pressure=(
                    retain_surface_pressure or needs_surface_pressure_for_power
                ),
                on_case_result=_on_case_result,
                dense_solve_dtype=config.dense_solve_dtype,
                chief_points=chief_points_3xm,
                chief_weight=config.chief_weight,
            )

    from .metal.native import _metal_library_identity

    runtime_identity["metal_library"] = _metal_library_identity(getattr(session, "last_batch_diagnostics", {}))
    sp_avg: dict[int, np.ndarray] = {}
    for tag in source_tags:
        sp_avg[tag] = np.array(surface_pavg[tag], dtype=np.complex128)

    timings = {
        "solve_s": sum(float(entry["timing_s"]) for entry in solver_log),
        "assembly_s": sum(float(entry["assembly_s"]) for entry in solver_log),
        "dense_solve_s": sum(float(entry["dense_solve_s"]) for entry in solver_log),
        "directivity_s": sum(float(entry["field_s"]) for entry in solver_log),
        "total_s": time.time() - t_total,
    }

    surface_pressure_complex, surface_neumann_complex = _retained_surface_traces(
        surface_pressure_rows=(surface_pressure_rows if retain_surface_pressure else None),
        driver_neumann_rows=neumann_rows,
        p1_local2global=geometry_buffers.p1_local2global_i32,
        physical_tags=mesh.physical_tags,
        k_real=k_values,
        k_imag=k_imag_values,
        impedance_sources=impedance_sources_arg,
        return_surface_traces=config.return_surface_traces,
    )
    if surface_pressure_rows is None:
        radiated_power_surface_w = _surface_power_from_tag_averages(
            surface_pressure_avg=sp_avg,
            source_tags=source_tags,
            driver_neumann_rows=neumann_rows,
            completed_frequencies_hz=completed_freqs,
            physical_tags=mesh.physical_tags,
            face_areas_m2=geometry_buffers.triangle_areas_f32,
            config=config,
        )
    else:
        radiated_power_surface_w = _surface_power_from_pressure_rows(
            surface_pressure_rows=surface_pressure_rows,
            driver_neumann_rows=neumann_rows,
            completed_frequencies_hz=completed_freqs,
            p1_local2global=geometry_buffers.p1_local2global_i32,
            face_areas_m2=geometry_buffers.triangle_areas_f32,
            config=config,
        )
    sphere_pressure_complex = _sphere_pressure_from_log(solver_log, n_sphere)
    radiated_power_sphere_w, sphere_coverage_sr = _sphere_power_from_log(
        solver_log,
        config,
        n_sphere,
    )
    _warn_slow_iterative_solves(native_diagnostics_rows, config)

    return SolveResult(
        frequencies_hz=np.array(completed_freqs, dtype=np.float64),
        pressure_complex=np.stack(pressure_rows, axis=0),
        directivity_db=np.stack(spl_rows, axis=0),
        impedance=np.array(impedance_rows, dtype=np.complex128),
        observation_angles_deg=angles_deg,
        observation_points=obs_points,
        observation_planes=config.observation.planes,
        config=config,
        mesh_info=mesh.info,
        timings=timings,
        solver_log=solver_log,
        surface_pressure_avg=sp_avg if sp_avg else None,
        surface_pressure_complex=surface_pressure_complex,
        surface_neumann_complex=surface_neumann_complex,
        native_diagnostics=native_diagnostics_rows,
        native_runtime=runtime_identity,
        sphere_pressure_complex=sphere_pressure_complex,
        sphere_points=sphere_points_arr,
        sphere_theta_deg=sphere_theta_deg,
        sphere_phi_deg=sphere_phi_deg,
        radiated_power_surface_w=radiated_power_surface_w,
        radiated_power_sphere_w=radiated_power_sphere_w,
        radiated_power_sphere_coverage_sr=sphere_coverage_sr,
    )


def _extra_source_system_view(system, extra) -> SimpleNamespace:
    """Per-extra-source view over one solved case for the result builders.

    Mirrors the attribute surface `_append_system_result` reads. The shared
    assembly/dense-solve cost is attributed to source 0's result only; extra
    sources report zero there and their own field-evaluation time, so summing
    per-source timings reproduces the true total instead of multiplying the
    shared factorization by the source count.
    """
    return SimpleNamespace(
        impedance=extra.impedance,
        surface_pressure_avg=extra.surface_pressure_avg,
        pressure_real_f32=extra.pressure_real_f32,
        pressure_imag_f32=extra.pressure_imag_f32,
        pressure_shape=extra.pressure_shape,
        field_real_f32=extra.field_real_f32,
        field_imag_f32=extra.field_imag_f32,
        field_shape=extra.field_shape,
        field_row_index=extra.field_row_index,
        field_batch_shape=extra.field_batch_shape,
        assembly_s=0.0,
        dense_solve_s=0.0,
        field_s=extra.field_s,
        lapack_info=system.lapack_info,
        diagnostics=getattr(system, "diagnostics", {}),
    )


def _source_axes_for_tags(config: SolveConfig, tags) -> dict | None:
    """``config.source_axes`` restricted to ``tags`` (multi-source solves).

    ``config.velocity_sources`` is ignored by the multi-source path, so each
    per-source config sees only its own tags. A source that drives an axial tag
    with no axis raises instead of silently running the legacy axis.
    """
    if config.source_axes is None:
        return None
    wanted = {int(tag) for tag in tags}
    # A per-source config still carries every tag's source_velocity_profiles, so
    # the other sources' axial-profile tags stay "axial" there and need their
    # axes to pass validation.
    keep = wanted | {
        int(tag)
        for tag, profile in (config.source_velocity_profiles or {}).items()
        if isinstance(profile, AxialProfile)
    }
    subset = {
        int(tag): axis
        for tag, axis in config.source_axes.items()
        if int(tag) in keep
    }
    if subset:
        return subset
    probe = replace(
        config, source_axes=None, velocity_sources={t: 1.0 for t in wanted}
    )
    if _effective_axial_tags(probe) & wanted:
        raise ValueError(
            "source_axes has no axis for axial source tag(s) "
            f"{sorted(wanted)}; give every axial source an axis"
        )
    return None


def _validate_multi_source_formulation(config: SolveConfig, source_count: int) -> None:
    """Refuse unsupported BM RHS batches before mesh or native setup."""
    if config.formulation == BIEFormulation.BURTON_MILLER and source_count > 1:
        raise ValueError(
            "burton_miller does not support multiple independent sources in one "
            "batch; run solve_frequencies sequentially for each source with "
            "the same frame_override, or choose formulation='standard' or "
            "'complex_k' for a shared-factorization batch"
        )


def run_sweep_native_metal_multi_source(
    mesh: LoadedMesh,
    frequencies: NDArray[np.float64],
    frame: ObservationFrame,
    config: SolveConfig,
    sources: list[dict[int, complex]],
) -> list[SolveResult]:
    """Solve one sweep with multiple velocity sources sharing each operator.

    Each frequency's system matrix is assembled and factored ONCE in the
    native helper; every entry of ``sources`` contributes one right-hand side
    (multi-RHS) plus its own field evaluation and reductions. Returns one
    ``SolveResult`` per source, each equivalent to a sequential ``solve()``
    with ``config.velocity_sources`` replaced by that source dict (to float32
    tolerance). ``config.velocity_sources`` itself is ignored.

    ``surface_pressure_avg`` is recorded for the sorted union of all source
    tags in EVERY result, so cross-source transfer terms (e.g. radiation-
    impedance matrix columns) come out of one call. Streaming callbacks
    (``on_frequency_result``) are supported and receive a ``source_results``
    list containing one log entry per source. ``velocity_source_callback``
    remains unsupported here because each source vector is fixed for the whole
    shared multi-RHS batch.
    """
    _validate_multi_source_formulation(config, len(sources))
    should_route_native_metal(config)
    if config.return_surface_traces and config.aperture_tag is not None:
        raise ValueError(
            "return_surface_traces is unavailable for coupled infinite-baffle "
            "solves because aperture Neumann unknowns are not retained"
        )
    if not sources:
        raise ValueError("sources must contain at least one velocity dict")
    if config.velocity_source_callback is not None:
        raise ValueError(
            "multi-source solves do not support velocity_source_callback"
        )
    per_source_configs = [
        replace(
            config,
            velocity_sources=dict(source),
            source_axes=_source_axes_for_tags(config, source),
        )
        for source in sources
    ]
    if len(sources) == 1:
        return [
            run_sweep_native_metal(mesh, frequencies, frame, per_source_configs[0])
        ]

    frequencies = np.asarray(frequencies, dtype=np.float64)
    if frequencies.size == 0:
        raise ValueError("frequencies must contain at least one value")

    mesh_tags = {int(tag) for tag in np.unique(mesh.physical_tags)}
    for index, source in enumerate(sources):
        missing_tags = sorted(set(source) - mesh_tags)
        if missing_tags:
            raise ValueError(
                f"sources[{index}] tags {missing_tags} are not present in the "
                f"mesh; available physical tags: {sorted(mesh_tags)}"
            )

    try:
        from .metal.geometry import _build_metal_geometry_buffers_with_max_edge
        from .metal.native import MetalNativeStandardSession
    except Exception as exc:  # pragma: no cover - import/runtime specific.
        raise AssemblyBackendUnavailable(
            f"Native Metal helper could not be imported: {exc}"
        ) from exc

    runtime = _discover_runtime_smoke_cached()
    if not runtime.available:
        reason = "; ".join(runtime.unavailable_reasons)
        raise AssemblyBackendUnavailable(reason)

    runtime_identity = _runtime_identity(runtime)
    t_total = time.time()
    obs_points, angles_deg = build_observation_points(frame, config.observation)
    p1_space, dp0_space = make_pure_function_spaces(mesh.grid)
    geometry_buffers, mesh_max_edge_m = _build_metal_geometry_buffers_with_max_edge(
        mesh.grid,
        mesh.physical_tags,
        p1_space,
        dp0_space,
    )

    # Union of all source tags: every source's result records the average
    # surface pressure on every tag any source drives (or lists at zero
    # velocity), which is exactly the cross-term data an aperture radiation
    # matrix needs.
    source_tags = sorted({int(tag) for source in sources for tag in source})
    # Per-face source profile multiplier over the union of source tags, built
    # once (geometry-only) on the shared frame. None keeps uniform-normal.
    scale_config = replace(
        config,
        velocity_sources={tag: 1.0 for tag in source_tags},
        source_axes=_source_axes_for_tags(config, source_tags),
    )
    source_face_scale = _build_source_face_scale(
        mesh.grid,
        mesh.physical_tags,
        scale_config,
        frame.axis,
        frame.source_center,
    )
    impedance_source_tags = [
        _impedance_source_tag(source) for source in sources
    ]
    impedance_sources_arg = _impedance_sources_for_frequencies(
        mesh.physical_tags, frequencies, config
    )
    chief_points_3xm = None
    if config.chief_points is not None:
        chief_points_3xm = np.ascontiguousarray(
            np.asarray(config.chief_points, dtype=np.float64).T, dtype=np.float32
        )
        _warn_near_boundary_chief_points(
            mesh,
            np.asarray(config.chief_points, dtype=np.float64),
            mesh_max_edge_m,
        )

    n_sources = len(sources)
    surface_pavg = [
        {tag: [] for tag in source_tags} for _ in range(n_sources)
    ]
    pressure_rows: list[list[NDArray[np.complex128]]] = [
        [] for _ in range(n_sources)
    ]
    spl_rows: list[list[NDArray[np.float64]]] = [[] for _ in range(n_sources)]
    impedance_rows: list[list[complex]] = [[] for _ in range(n_sources)]
    retain_surface_pressure = (
        config.return_surface_pressure or config.return_surface_traces
    )
    needs_surface_pressure_for_power = source_face_scale is not None
    surface_pressure_rows: list[list[NDArray[np.complex128]] | None] = [
        []
        if retain_surface_pressure or needs_surface_pressure_for_power
        else None
        for _ in range(n_sources)
    ]
    native_diagnostics_rows: list[list[dict]] = [[] for _ in range(n_sources)]
    solver_logs: list[list[dict]] = [[] for _ in range(n_sources)]
    completed_freqs: list[list[float]] = [[] for _ in range(n_sources)]
    on_axis_idx = int(np.argmin(np.abs(angles_deg)))
    n_planes, n_angles, _ = obs_points.shape
    sphere_points_arr, sphere_theta_deg, sphere_phi_deg = _resolve_sphere_observation(
        frame, config.observation
    )
    n_sphere = 0 if sphere_points_arr is None else int(sphere_points_arr.shape[0])
    _warn_observation_points_inside_the_ground(
        config, obs_points, sphere_points_arr
    )
    sphere_evaluation_points, sphere_evaluation_inverse = (
        _native_sphere_evaluation_targets(sphere_points_arr, config)
    )
    field_points, n_sphere_evaluation = _append_sphere_field_points(
        _field_points_3xn(obs_points), sphere_evaluation_points
    )

    freq_values = np.asarray(frequencies, dtype=np.float64)
    k_values, k_imag_values = _k_values_for_native(freq_values, config)
    per_source_neumann = [
        _build_neumann_rows(
            dp0_space,
            mesh.physical_tags,
            freq_values,
            source_config,
            impedance_sources_arg,
            source_face_scale=source_face_scale,
        )
        for source_config in per_source_configs
    ]

    def _append_case_results(
        index: int,
        system,
        *,
        field_batch_complex: NDArray[np.complex128] | None,
    ) -> float:
        frequency_hz = float(freq_values[index])
        if len(system.extra_sources) != n_sources - 1:
            raise RuntimeError(
                "native multi-source case returned "
                f"{len(system.extra_sources)} extra source(s), expected "
                f"{n_sources - 1}"
            )
        timing_s = (
            float(system.assembly_s)
            + float(system.dense_solve_s)
            + float(system.field_s)
        )
        for source_index in range(n_sources):
            source_system = (
                system
                if source_index == 0
                else _extra_source_system_view(
                    system, system.extra_sources[source_index - 1]
                )
            )
            source_timing = (
                timing_s
                if source_index == 0
                else float(source_system.field_s)
            )
            _append_system_result(
                frequency_hz=frequency_hz,
                system=source_system,
                backend="native_metal_resident_multi_source_batch",
                timing_s=source_timing,
                mesh=mesh,
                p1_space=p1_space,
                source_tags=source_tags,
                impedance_source_tag=impedance_source_tags[source_index],
                n_planes=n_planes,
                n_angles=n_angles,
                on_axis_idx=on_axis_idx,
                field_batch_complex=field_batch_complex,
                n_sphere=n_sphere_evaluation,
                sphere_total=n_sphere,
                sphere_evaluation_inverse=sphere_evaluation_inverse,
                surface_pavg=surface_pavg[source_index],
                pressure_rows=pressure_rows[source_index],
                spl_rows=spl_rows[source_index],
                impedance_rows=impedance_rows[source_index],
                surface_pressure_rows=surface_pressure_rows[source_index],
                native_diagnostics_rows=native_diagnostics_rows[source_index],
                solver_log=solver_logs[source_index],
                completed_freqs=completed_freqs[source_index],
                dense_solve_rcond_warning_threshold=(
                    config.dense_solve_rcond_warning_threshold
                ),
                mesh_max_edge_m=mesh_max_edge_m,
                mesh_elements_per_wavelength_min=(
                    config.mesh_elements_per_wavelength_min
                ),
                speed_of_sound=config.speed_of_sound,
            )
        return frequency_hz

    def _multi_source_callback_entry() -> dict:
        source_entries: list[dict] = []
        for source_index in range(n_sources):
            log_entry = dict(solver_logs[source_index][-1])
            log_entry.update(
                observation_pressure_complex=pressure_rows[source_index][-1],
                observation_directivity_db=spl_rows[source_index][-1],
                observation_angles_deg=angles_deg,
                observation_planes=config.observation.planes,
            )
            source_entries.append(log_entry)
        return {
            **source_entries[0],
            "source_results": source_entries,
        }

    with MetalNativeStandardSession.create_session(
        geometry_buffers=geometry_buffers,
        symmetry_plane=config.native_symmetry_plane,
        ground_plane=config.ground_plane,
        ground_plane_min_clearance_m=config.ground_plane_min_clearance_m,
        aperture_tag=config.aperture_tag,
        velocity_source_tags=source_tags,
        check_open_edges=config.native_check_open_edges,
        require_plane_contact=not config.native_symmetry_complete_images,
        runtime_status=runtime,
        extra_env=_native_env_overrides(config),
    ) as session:
        logger.info(
            "Running %d-frequency x %d-source native Metal multi-RHS batch.",
            len(freq_values),
            n_sources,
        )
        def _on_case_result(i: int, system) -> bool | None:
            frequency_hz = _append_case_results(
                i,
                system,
                field_batch_complex=None,
            )
            if config.progress_callback is not None:
                config.progress_callback(i, len(freq_values), frequency_hz)
            if config.on_frequency_result is not None:
                if (
                    config.on_frequency_result(
                        i,
                        frequency_hz,
                        _multi_source_callback_entry(),
                    )
                    is False
                ):
                    logger.info("Early stop requested after %.1f Hz", frequency_hz)
                    return False
            return None

        systems = session.assemble_solve_evaluate_standard_neumann_batch(
            freq_values,
            k_values,
            per_source_neumann[0],
            field_points,
            formulation=config.formulation,
            k_imag_f32=k_imag_values,
            impedance_sources=impedance_sources_arg,
            batch_id="all_observation_planes",
            operation_id="assembly-solve-field-resident-batch-multi-source",
            source_tags=source_tags,
            impedance_source_tag=impedance_source_tags[0],
            write_surface_pressure=(
                retain_surface_pressure or needs_surface_pressure_for_power
            ),
            write_batched_field=config.on_frequency_result is None,
            on_case_result=_on_case_result if config.on_frequency_result is not None else None,
            dense_solve_dtype=config.dense_solve_dtype,
            chief_points=chief_points_3xm,
            chief_weight=config.chief_weight,
            extra_neumann_dp0=np.stack(per_source_neumann[1:], axis=0),
            extra_impedance_source_tags=impedance_source_tags[1:],
        )
        if config.on_frequency_result is not None:
            systems = []

        field_batch_complex: NDArray[np.complex128] | None = None
        if systems and systems[0].field_row_index is not None:
            first = systems[0]
            if first.field_batch_shape is None:
                raise RuntimeError("native batched field result missing shape")
            field_batch_complex = _read_complex_f32(
                Path(first.field_real_f32),
                Path(first.field_imag_f32),
                tuple(first.field_batch_shape),
                dtype=np.complex128,
            )

        for i, (freq, system) in enumerate(zip(freq_values, systems)):
            frequency_hz = _append_case_results(
                i,
                system,
                field_batch_complex=field_batch_complex,
            )
            if config.progress_callback is not None:
                config.progress_callback(i, len(freq_values), frequency_hz)

    from .metal.native import _metal_library_identity

    runtime_identity["metal_library"] = _metal_library_identity(getattr(session, "last_batch_diagnostics", {}))
    total_s = time.time() - t_total
    results: list[SolveResult] = []
    for source_index in range(n_sources):
        solver_log = solver_logs[source_index]
        sp_avg: dict[int, np.ndarray] = {
            tag: np.array(values, dtype=np.complex128)
            for tag, values in surface_pavg[source_index].items()
        }
        timings = {
            "solve_s": sum(float(entry["timing_s"]) for entry in solver_log),
            "assembly_s": sum(float(entry["assembly_s"]) for entry in solver_log),
            "dense_solve_s": sum(
                float(entry["dense_solve_s"]) for entry in solver_log
            ),
            "directivity_s": sum(
                float(entry["field_s"]) for entry in solver_log
            ),
            # Shared wall clock: the batch solves every source at once, so the
            # per-source split lives in solve_s/assembly_s/dense_solve_s
            # (source 0 carries the shared factorization cost).
            "total_s": total_s if source_index == 0 else 0.0,
        }
        surface_pressure_complex, surface_neumann_complex = _retained_surface_traces(
            surface_pressure_rows=(
                surface_pressure_rows[source_index]
                if retain_surface_pressure
                else None
            ),
            driver_neumann_rows=per_source_neumann[source_index],
            p1_local2global=geometry_buffers.p1_local2global_i32,
            physical_tags=mesh.physical_tags,
            k_real=k_values,
            k_imag=k_imag_values,
            impedance_sources=impedance_sources_arg,
            return_surface_traces=config.return_surface_traces,
        )
        power_pressure_rows = surface_pressure_rows[source_index]
        if power_pressure_rows is None:
            radiated_power_surface_w = _surface_power_from_tag_averages(
                surface_pressure_avg=sp_avg,
                source_tags=source_tags,
                driver_neumann_rows=per_source_neumann[source_index],
                completed_frequencies_hz=completed_freqs[source_index],
                physical_tags=mesh.physical_tags,
                face_areas_m2=geometry_buffers.triangle_areas_f32,
                config=per_source_configs[source_index],
            )
        else:
            radiated_power_surface_w = _surface_power_from_pressure_rows(
                surface_pressure_rows=power_pressure_rows,
                driver_neumann_rows=per_source_neumann[source_index],
                completed_frequencies_hz=completed_freqs[source_index],
                p1_local2global=geometry_buffers.p1_local2global_i32,
                face_areas_m2=geometry_buffers.triangle_areas_f32,
                config=per_source_configs[source_index],
            )
        sphere_pressure_complex = _sphere_pressure_from_log(solver_log, n_sphere)
        radiated_power_sphere_w, sphere_coverage_sr = _sphere_power_from_log(
            solver_log,
            per_source_configs[source_index],
            n_sphere,
        )
        results.append(
            SolveResult(
                frequencies_hz=np.array(
                    completed_freqs[source_index], dtype=np.float64
                ),
                pressure_complex=np.stack(pressure_rows[source_index], axis=0),
                directivity_db=np.stack(spl_rows[source_index], axis=0),
                impedance=np.array(
                    impedance_rows[source_index], dtype=np.complex128
                ),
                observation_angles_deg=angles_deg,
                observation_points=obs_points,
                observation_planes=config.observation.planes,
                config=per_source_configs[source_index],
                mesh_info=mesh.info,
                timings=timings,
                solver_log=solver_log,
                surface_pressure_avg=sp_avg if sp_avg else None,
                surface_pressure_complex=surface_pressure_complex,
                surface_neumann_complex=surface_neumann_complex,
                native_diagnostics=native_diagnostics_rows[source_index],
                native_runtime=dict(runtime_identity),
                sphere_pressure_complex=sphere_pressure_complex,
                sphere_points=sphere_points_arr,
                sphere_theta_deg=sphere_theta_deg,
                sphere_phi_deg=sphere_phi_deg,
                radiated_power_surface_w=radiated_power_surface_w,
                radiated_power_sphere_w=radiated_power_sphere_w,
                radiated_power_sphere_coverage_sr=sphere_coverage_sr,
            )
        )
    return results
