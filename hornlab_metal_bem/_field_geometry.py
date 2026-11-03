"""Immutable replay buffers owned by the retained mesh, with no global cache.

WG already bounds its LoadedMesh cache. Keeping one preparation on each mesh
reuses that eviction/lifetime owner: releasing a mesh releases its buffers.
Raw export is independent of frequency, observation points and images; each
native session still validates symmetry, ground and clearance on every replay.
No helper, files or device resources survive a replay call.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from hashlib import blake2b
from threading import Lock

import numpy as np

from .mesh import LoadedMesh, make_pure_function_spaces
from .metal import geometry


@dataclass(frozen=True)
class _PreparedGeometry:
    signature: bytes
    buffers: geometry.MetalGeometryBuffers


_PREPARATION_LOCK = Lock()


def _mesh_signature(mesh: LoadedMesh) -> bytes:
    """Hash exactly the inputs consumed by pure spaces and the geometry owner."""
    digest = blake2b()
    for value in (mesh.grid.vertices, mesh.grid.elements, mesh.physical_tags):
        array = np.ascontiguousarray(value)
        digest.update(str((array.shape, array.dtype.str)).encode("ascii"))
        digest.update(memoryview(array).cast("B"))
    digest.update(str(getattr(mesh.grid, "number_of_elements", None)).encode("ascii"))
    return digest.digest()


def geometry_for_field_replay(mesh: LoadedMesh) -> geometry.MetalGeometryBuffers:
    """Reuse byte-identical export, invalidating edits to a retained mesh.

    The lock prevents simultaneous replays from preparing the same mesh twice.
    Callers must not edit mesh arrays concurrently with evaluation, just as for
    an uncached export. Failed preparations never replace a valid cache entry.
    """
    with _PREPARATION_LOCK:
        signature = _mesh_signature(mesh)
        cached = mesh._field_geometry_cache
        if isinstance(cached, _PreparedGeometry) and cached.signature == signature:
            return cached.buffers

        p1_space, dp0_space = make_pure_function_spaces(mesh.grid)
        buffers, _ = geometry._build_metal_geometry_buffers_with_max_edge(
            mesh.grid, mesh.physical_tags, p1_space, dp0_space,
        )
        # Export may alias input indices/tags. Own every cached array before
        # freezing it so the caller's mesh remains writable and independent.
        arrays = {}
        for item in fields(buffers):
            value = getattr(buffers, item.name)
            if isinstance(value, np.ndarray):
                owned = value.copy(order="C")
                owned.setflags(write=False)
                arrays[item.name] = owned
        buffers = replace(buffers, **arrays)
        mesh._field_geometry_cache = _PreparedGeometry(signature, buffers)
        return buffers
