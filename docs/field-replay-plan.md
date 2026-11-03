# Retained field geometry and persistent-helper plan

MBG-3 is present: every replay prepared pure spaces and exported geometry,
then staged files and launched a helper. The implemented stage reuses the
existing geometry exporter and attaches one immutable preparation to each
`LoadedMesh`. WG already retains at most three meshes; its eviction also
releases these buffers. There is no second global mesh cache or field service.

The content signature covers vertices, connectivity, physical tags, shapes,
dtypes and declared element count, including edits in place. Buffer ownership
is independent of writable input arrays. Raw geometry is independent of
frequency, observation coordinates and image mode, so changing those reuses
the export while the existing session validates each image/clearance contract.
Dataclass replacement starts with an empty cache. Failed preparation does not
publish an entry. A replay exception closes its one-shot session and removes
its files; valid immutable geometry remains reusable. Concurrent evaluations
serialize preparation, and callers must not mutate a mesh during evaluation.

`scripts/benchmark_field_geometry.py` compares the previous pure-space/export
path with a warm cache lookup on 8,192 synthetic triangles, without a helper
or solve. It checks the bytes, shape and dtype of all six arrays and the DOF
counts. A measured median of 15 preparations was 0.684916 ms before and
0.254083 ms cached. The concatenated array SHA-256 was
`5a90a3318640d553136ed37c1af6b891b8fb6f624daf3271c57fd669f4d6501f`.
These are preparation timings, with no claim about native end-to-end speed.
Portable tests compare staged geometry bytes and replay argument/result
plumbing using a helper stand-in. Actual native field parity remains to run.

## Persistent helper: plan only

1. Extend the existing native session protocol with create/evaluate/release
   field operations. Python retains identity and lifetime; Swift owns the
   resident geometry, pair data and existing field kernels. Keep the current
   one-shot route as a compatibility fallback. Do not add another WG service.
2. Key a bounded session pool by geometry content, image mode, precision,
   quadrature and helper/shader identity. Keep field-kernel settings that alter
   dispatch in the key too. Bound both entry count and total retained bytes;
   reference-count in-flight users so eviction marks an entry retiring and
   releases it only after their command buffers complete.
3. WG's existing replay request owns cancellation and deadlines. Cancel a
   queued request before dispatch; for an in-flight command, discard its
   response and release its lease after completion. A Python operation ID
   prevents stale responses from replacing a newer plane. On worker death,
   invalidate its sessions and fail the request through the existing owner.
   Stop only a helper process owned by that session.
4. Release on eviction, explicit close and shutdown; a failed load must release
   partial allocations. Define restart/retry ownership once in the existing
   session wrapper. Retained immutable NumPy export must not imply a live
   device allocation or hold a stale helper handle.
5. Before admission, replay fixed retained sphere traces at 250, 500 and
   1,000 Hz onto 32x32 and 128x128 grids, under full/half/quarter and ground
   contracts. Compare cached and uncached native input bytes and complex
   outputs exactly, then compare the same traces/points against BEAT. Capture
   geometry builds, helper starts, device allocations, retained bytes and
   releases: compatible N replays must prepare once, and eviction must return
   allocations to baseline. Test mesh/image/quadrature/helper changes,
   failed creation, concurrency, cancellation and process death. Measure
   preparation, IPC and kernel time separately using the existing field-trace
   benchmark. Native/BEAT work belongs to a later owner qualification run.
