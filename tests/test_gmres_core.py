"""CPU-only checks of the production Swift GMRES and Accelerate wrappers.

Compile only these small sources, with a temporary module cache. No Metal
device, helper discovery, packaged runtime, or acoustic solve is involved.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest


_SOURCES = (
    Path(__file__).resolve().parents[1]
    / "hornlab_metal_bem/metal/native_helper/Sources/HornlabMetalBemNative"
)


@pytest.fixture(scope="module")
def gmres_harness(tmp_path_factory):
    compiler = shutil.which("swiftc")
    if sys.platform != "darwin" or compiler is None:
        pytest.skip("Swift/Accelerate CPU tests require macOS and swiftc")
    root = tmp_path_factory.mktemp("gmres-core")
    # Use the real Geometry declaration rather than duplicating its index map.
    helper_source = (_SOURCES / "main.swift").read_text()
    geometry = helper_source.split("struct TriangleNearMetrics {", 1)[1]
    geometry = "struct TriangleNearMetrics {" + geometry.split(
        "func readGeometry(", 1
    )[0]
    geometry_source = root / "Geometry.swift"
    geometry_source.write_text(geometry)
    # Observe the actual pointers at the LAPACK boundary. The production wrapper
    # still calls real Accelerate; the observer does not change its arithmetic.
    lapack_source = root / "LapackNew.swift"
    lapack_text = (_SOURCES / "LapackNew.swift").read_text()
    marker = "    cgetrs_(trans, n, nrhs, OpaquePointer(a), lda, ipiv, OpaquePointer(b), ldb, info)"
    assert lapack_text.count(marker) == 1
    lapack_source.write_text(lapack_text.replace(
        marker, "    recordCgetrsInputs(a: a, pivots: ipiv)\n" + marker
    ))
    executable = root / "gmres-core"
    subprocess.run(
        [
            compiler,
            "-Xcc", "-DACCELERATE_NEW_LAPACK",
            "-module-cache-path", str(root / "module-cache"),
            str(geometry_source),
            str(lapack_source),
            str(_SOURCES / "GmresSolve.swift"),
            str(Path(__file__).with_name("native_gmres") / "main.swift"),
            "-o", str(executable),
        ],
        capture_output=True, text=True, check=True, timeout=120,
    )

    def run(scenario):
        completed = subprocess.run(
            [str(executable), scenario],
            capture_output=True, text=True, check=True, timeout=20,
            env={"VECLIB_MAXIMUM_THREADS": "1"},
        )
        return json.loads(completed.stdout)

    return run


def test_jacobi_reuses_lu_and_pivots_without_mutation(gmres_harness):
    result = gmres_harness("jacobi_reuse")
    assert result["factor_storage_reused"] is True
    assert result["pivot_storage_reused"] is True
    assert result["factors_unchanged"] is True
    assert result["pivots_unchanged"] is True
    assert result["max_solution_error"] < 1e-5


@pytest.mark.parametrize(
    "scenario", ["nan_rhs", "inf_rhs", "preconditioner_overflow", "preconditioner_underflow"]
)
def test_gmres_refuses_false_zero_solution(gmres_harness, scenario):
    result = gmres_harness(scenario)
    assert result["converged"] is False, result
    assert result["iterations"] == 0
    assert result["relative_residual"] != "0.0"
    assert result["backward_error"] != "0.0"


def test_gmres_accepts_actual_zero_rhs(gmres_harness):
    result = gmres_harness("zero_rhs")
    assert result["converged"] is True
    assert result["iterations"] == 0
    assert result["x_re"] == [0.0]
    assert result["x_im"] == [0.0]
    assert result["relative_residual"] == "0.0"
    assert result["backward_error"] == "0.0"


@pytest.mark.parametrize("scenario", ["complex_system", "restarted_system"])
def test_gmres_complex_solution_and_true_residual(gmres_harness, scenario):
    result = gmres_harness(scenario)
    actual = np.array(result["x_re"]) + 1j * np.array(result["x_im"])
    expected = np.array([1.0 + 0.2j, -2.0 + 0.1j, 0.5 - 0.4j])
    matrix = np.array([
        [4.0 + 0.25j, 1.0 - 0.1j, 0.0],
        [1.0, 3.0 + 0.5j, 0.5],
        [0.0, 0.5, 2.0 - 0.25j],
    ])
    rhs = np.array(result["b_re"], dtype=float) + 1j * np.array(result["b_im"], dtype=float)
    assert result["converged"] is True
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
    assert np.linalg.norm(rhs - matrix @ actual) / np.linalg.norm(rhs) < 1e-5
    assert float(result["relative_residual"]) < 1e-5
    if scenario == "restarted_system":
        assert result["iterations"] > 2
