# Persistent native sessions

`MetalNativeStandardSession` starts one native helper lazily and reuses it for
subsequent field evaluations and frequency batches. Swift loads the immutable
session geometry once and retains the existing `ResidentMetalContext`, including
its device, queue, pipelines and buffers. Single-plane field replays omit the dense
matrix allocations. The first assembly request upgrades that context and releases
the field-only allocation before allocating the assembly buffers. There is one
retained context per session, with no global session pool.

The default is `MetalNativeRuntimeConfig(persistent_helper=True)`. Select
`persistent_helper=False` for the existing one-shot operation protocol, including
older prebuilt helpers. `HORNLAB_METAL_BEM_PERSISTENT_HELPER=0` forces this fallback
for public sweep callers too. Source-only installations remain discoverable when
Swift and the packaged SwiftPM sources are present. The first smoke test or
session creation prepares a debug helper with `swift build --jobs 1`, then Python
executes the resolved binary directly. Preparation uses the shared process
owner and respects `operation_timeout_s` when configured.
Native operations never launch through SwiftPM.
The fallback uses the same process-tree ownership and cancellation mechanism.

## Lifetime and replay

Use a context manager or call `close()` explicitly. Close releases the helper,
its device allocations and any session-owned temporary directory. Keeping
artifacts retains files only. Garbage collection also closes an abandoned
session, but callers should use explicit lifetime management.

The trace replay API accepts a caller-owned `native_session`. For example, with
an already loaded mesh and retained pressure/Neumann traces:

```python
from hornlab_metal_bem.field_traces import evaluate_exterior_from_traces
from hornlab_metal_bem.mesh import make_pure_function_spaces
from hornlab_metal_bem.metal import MetalNativeStandardSession

p1, dp0 = make_pure_function_spaces(mesh.grid)
with MetalNativeStandardSession.create_session(
    mesh.grid, mesh.physical_tags, p1, dp0,
    symmetry_plane=symmetry_plane,
    ground_plane=ground_plane,
    extra_env={"HORNLAB_METAL_BEM_NATIVE_FIELD_MODE": "optimized"},
) as session:
    for points in requested_planes:
        pressure = evaluate_exterior_from_traces(
            mesh, frequency_hz, k_real, pressure_p1, neumann_dp0, points,
            symmetry_plane=symmetry_plane,
            ground_plane=ground_plane,
            native_session=session,
        )
```

Each replay validates the image/clearance contract and compares the geometry
against the staged bytes. Changed mesh content or image mode requires a new
session. Replay-specific files are removed after reading the pressure, including
on failure. Without `native_session`, the trace API still creates and closes a
session for that call. An integration retaining a mesh must retain/close its
native session explicitly to gain reuse across separate plane requests; no WG
cache or service is added here. The geometry exporter remains the existing owner.

Direct native operations return file descriptors. Use distinct `operation_id`
values if old outputs must remain readable while later operations execute.
Repeated streaming batch IDs clear stale case manifests before dispatch.

## Cancellation, errors and restart

Operations, including input staging and streamed callbacks, serialize per session.
`cancel()` may run from another thread: it immediately kills the session's private
process group, including descendants. Each operation owns its cancellation token
from the start of input staging; cancellation before dispatch prevents launch.
The next operation receives a fresh token. A callback returning `False` stops the
batch and returns the already delivered cases. Timeout, callback exceptions,
interrupts, protocol failures and explicit close also release the entire tree.
An idle helper is released on close. No unrelated process is signalled.

The helper receives newline-delimited JSON requests on stdin. Each request names
its existing payload/result manifests and a unique acknowledgement file. The
acknowledgement includes the request ID, geometry/context build counts, or an
error. It is consumed only when complete and its ID matches. Output data and
numerical kernels use the same operation owners as one-shot execution.

A crashed active request fails with a retry remedy. It is never retried
automatically, so callbacks cannot fire twice. The next request starts a fresh
helper; idle crashes are detected before dispatch. Helper-binary changes,
environment changes and explicit metallib changes also restart the helper before
the next request. Callback code must use another session for nested native work.

## Targeted verification

`tests/test_persistent_native_helper.py` covers process reuse, cancellation and
child cleanup in both modes, crash recovery, runtime invalidation, stale request
guards and native field byte comparisons. GPU controls cover optimized replay
and repeated assembly batches when a Metal device is available.

`scripts/benchmark_persistent_helper.py --helper <binary> --work-dir <temporary-directory>`
runs tiny CPU-reference field replays without a solve. It compares all staged
geometry and pressure bytes and reports median one-shot/persistent timings. It
measures helper/process overhead, not GPU kernel speed or WG end-to-end latency.
