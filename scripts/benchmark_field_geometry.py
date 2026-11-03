"""Short CPU-only replay-preparation benchmark; no helper, solve or device use.

Run with PYTHONPATH=. python scripts/benchmark_field_geometry.py. Compare the
previous per-call preparation with a retained-mesh cache hit. Both routes use
the existing exporter, and all geometry arrays must have identical bytes.
"""

from dataclasses import fields
from hashlib import sha256
from statistics import median
from time import perf_counter

import numpy as np

from hornlab_metal_bem._field_geometry import geometry_for_field_replay
from hornlab_metal_bem.mesh import LoadedMesh, make_pure_function_spaces, make_pure_grid
from hornlab_metal_bem.metal.geometry import _build_metal_geometry_buffers_with_max_edge
from hornlab_metal_bem.result import MeshInfo


def main():
    side = 65
    x, y = np.meshgrid(np.linspace(0.0, 1.0, side), np.linspace(0.0, 1.0, side))
    vertices = np.column_stack((x.ravel(), y.ravel(), 0.2 + x.ravel() ** 2))
    indices = np.arange(side * side).reshape(side, side)
    a = indices[:-1, :-1].ravel()
    b, c, d = a + 1, a + side, a + side + 1
    triangles = np.vstack((np.column_stack((a, b, c)), np.column_stack((b, d, c))))
    mesh = LoadedMesh(
        make_pure_grid(vertices, triangles), np.ones(len(triangles), np.int32),
        MeshInfo(len(vertices), len(triangles), {1: "surface"}, (vertices.min(0), vertices.max(0))),
    )

    def previous_preparation():
        spaces = make_pure_function_spaces(mesh.grid)
        return _build_metal_geometry_buffers_with_max_edge(
            mesh.grid, mesh.physical_tags, *spaces,
        )[0]

    before = previous_preparation()
    after = geometry_for_field_replay(mesh)
    digest = sha256()
    array_count = 0
    for item in fields(before):
        original, cached = getattr(before, item.name), getattr(after, item.name)
        if isinstance(original, np.ndarray):
            assert original.shape == cached.shape and original.dtype == cached.dtype
            assert original.tobytes() == cached.tobytes(), item.name
            digest.update(original.tobytes())
            array_count += 1
        else:
            assert original == cached, item.name

    def measure(function):
        samples = []
        for _ in range(15):
            start = perf_counter()
            function()
            samples.append(perf_counter() - start)
        return median(samples) * 1e3

    before_ms = measure(previous_preparation)
    after_ms = measure(lambda: geometry_for_field_replay(mesh))
    print(f"triangles={len(triangles)}; median of 15 preparations")
    print(f"before_ms={before_ms:.6f}; cached_ms={after_ms:.6f}")
    print(f"identical_geometry_arrays={array_count}; sha256={digest.hexdigest()}")


if __name__ == "__main__":
    main()
