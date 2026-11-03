"""Compare native process overhead on tiny CPU-reference field replays.

No solve, GPU, installed-runtime modification, or external mesh is required.
Pass --helper to select a debug helper and --work-dir for temporary artifacts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from hornlab_metal_bem.mesh import make_pure_function_spaces, make_pure_grid
from hornlab_metal_bem.metal import (
    MetalNativeRuntimeConfig,
    MetalNativeStandardSession,
    discover_native_runtime,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--helper")
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    config = MetalNativeRuntimeConfig(helper_executable=args.helper, operation_timeout_s=2)
    runtime = discover_native_runtime(config, run_smoke_test=False)
    if not runtime.available:
        parser.error("; ".join(runtime.unavailable_reasons))
    vertices = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=float)
    triangles = np.array([[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4],
                          [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]], dtype=np.int32)
    grid = make_pure_grid(vertices, triangles)
    p1, dp0 = make_pure_function_spaces(grid)
    points = np.array([np.linspace(2, 3, 32), np.full(32, 3), np.full(32, 4)], dtype=np.float32)
    pressure = np.arange(p1.global_dof_count, dtype=np.float32) * (0.2 + 0.1j)
    neumann = np.arange(dp0.global_dof_count, dtype=np.float32) * (0.03 - 0.02j)
    outputs = {}
    responses = {}
    timings = {}
    geometry = {}
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="persistent-helper-bench-", dir=args.work_dir) as root:
        for persistent in (False, True):
            mode = "persistent" if persistent else "oneshot"
            samples = []
            outputs[mode] = []
            responses[mode] = []
            with MetalNativeStandardSession.create_session(
                grid, np.ones(8, dtype=np.int32), p1, dp0,
                runtime_status=runtime, runtime_config=replace(config, persistent_helper=persistent),
                work_dir=Path(root) / mode,
                session_id="benchmark",
                extra_env={"HORNLAB_METAL_BEM_NATIVE_FIELD_MODE": "reference"},
            ) as session:
                geometry[mode] = {path.name: path.read_bytes() for path in session.info.geometry_dir.iterdir()}
                for index in range(10):
                    frequency = (250, 500, 1000)[index % 3]
                    begin = time.perf_counter()
                    result = session.evaluate_standard_exterior(
                        frequency, frequency / 50, pressure, neumann,
                        points + np.float32(index * 0.01), operation_id=f"plane-{index}",
                    )
                    elapsed = time.perf_counter() - begin
                    outputs[mode].append((result.pressure_real_f32.read_bytes(), result.pressure_imag_f32.read_bytes()))
                    response = json.loads((session.info.work_dir / f"plane-{index}" / "field-result.json").read_text())
                    response.pop("field_seconds")
                    responses[mode].append(response)
                    if index:
                        samples.append(elapsed * 1000)
                    assert time.monotonic() - started < 25, "micro-benchmark exceeded its time budget"
            timings[mode] = statistics.median(samples)
    assert geometry["oneshot"] == geometry["persistent"]
    assert outputs["oneshot"] == outputs["persistent"]
    assert responses["oneshot"] == responses["persistent"]
    digest = hashlib.sha256(b"".join(part for pair in outputs["oneshot"] for part in pair)).hexdigest()
    print(json.dumps({
        "median_ms": timings, "runs_per_mode": 10, "warm_samples_per_mode": 9,
        "geometry_byte_equal": True, "pressure_byte_equal": True, "pressure_sha256": digest,
        "responses_equal_except_timing": True,
        "wall_seconds": time.monotonic() - started, "field_mode": "reference",
    }, indent=2))


if __name__ == "__main__":
    main()
