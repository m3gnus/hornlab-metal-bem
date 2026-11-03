# Architecture

This package exposes a Bempp-free acoustic BEM solve path backed by the
package-owned native Swift/Metal helper. The Python package is responsible for
loading meshes, constructing observation coordinates, translating user or
Boundary Lab configuration, and normalizing results. The native helper owns the
resident dense assembly, dense solve, exterior field evaluation, and native
pressure reductions.

Native sessions reuse one directly launched helper across operations. See
[persistent native sessions](persistent-native-helper.md) for replay ownership,
cancellation, crash recovery and the one-shot compatibility option.

## Module Responsibilities

- `hornlab_metal_bem.__init__` is the public package surface. It exports
  `native_config()`, `solve()`, `solve_frequencies()`, mesh loading, config,
  observation, and result types. `native_config()` forces the supported native
  assembly mode and does not expose legacy OpenCL/Bempp options.
- `config.py` defines `SolveConfig`, `ObservationConfig`, velocity-source
  modes, the opt-in `standard`/`complex_k` formulation switch, experimental
  Robin `impedance_sources`, native symmetry options, callback hooks, mesh
  scale, air density, and native threadgroup overrides.
- `mesh.py` loads Gmsh triangle meshes into NumPy-only `PureGrid` and
  `PureFunctionSpace` objects. The native path consumes these Bempp-shaped
  arrays without importing `bempp-cl`.
- `observation.py` infers the acoustic frame from source-tag normals and builds
  polar or caller-supplied observation points.
- `sweep.py` is the production solve coordinator. It builds the frequency grid,
  observation buffers, function spaces, native geometry buffers, Neumann data,
  invokes the resident native session, then assembles `SolveResult`.
- `bie.py` contains Python BIE helper math used around the native path, such as
  source Neumann coefficients and fallback pressure reductions when the helper
  writes full surface pressure instead of reductions.
- `result.py` contains `SolveResult` and `MeshInfo`, including the public array
  shapes returned by `solve()` and `solve_frequencies()`.
- `backends.py` performs production runtime availability checks for the native
  Metal backend.
- `boundary_lab.py` adapts Boundary Lab requests and config objects onto the
  package API.
- `metal/geometry.py`, `metal/session.py`, `metal/native.py`, and the Swift
  files under `metal/` implement the native helper split described below.
- `validation/native_symmetry.py` contains native symmetry validation helpers
  used by the test suite.

## Public API Flow

### Burton–Miller reference

`SolveConfig(formulation="burton_miller")` names an opt-in, real-wavenumber
exterior prescribed-Neumann formulation. For small triangle meshes,
`burton_miller_reference.assemble_burton_miller_reference()` returns the
individual Galerkin blocks and the system
`(½M − D + ηH)p = [−S − η(K′ + ½M₁₀)]q`, with `η = i/k`. The outgoing Green
function is `exp(ikr)/(4πr)` under the package's `exp(-iωt)` time convention;
outward velocity gives `q = +iρωv_n`. `H` uses the weak surface-curl product
and `−k²(n·n′)` Green term, including reflected curls for half and quarter
symmetry. `evaluate_burton_miller_exterior()` evaluates `Dp − Sq` at real `k`.

The double-precision reference is a small-mesh numerical oracle. The native
Swift helper assembles BM into one dense float32 matrix and per-drive RHS.
Well-separated pairs are integrated on the GPU in float32; every singular
(shared vertex, edge or face, including reflected seam images) and near
(centre distance below 1.5 face sizes) triangle pair is excluded there and
integrated completely in float64 on the CPU, so a thin wall never relies on a
large float32 value minus a correction. Singular pairs use Sauter–Schwab
(Duffy) rules whose order follows the pair's closeness (1/aspect, and the
distance of each non-shared vertex from the other face); slivers and close
caps use the adaptive path instead. The adaptive path takes the source
integral in polar coordinates about the projection of the test point, with
sinh-transformed Gauss rules along each fan edge and each ray (their cost
grows only logarithmically as a gap closes or a point nears an edge), and grades the test face
anisotropically, parallel and across each source edge and the line where the
test plane cuts the source, to a relative tolerance of 1e-5. The pair lists,
quadrature orders and GPU exclusion mask are frequency-independent and built
once per session. The helper refuses only faces that share no vertex yet lie
within 1e-6 of their size (the surface touches, intersects or coincides with
itself); single assembly and batches both refuse coupled infinite-baffle
sessions. The config still
refuses coupled infinite-baffle, Robin/impedance and CHIEF combinations.
Ground images require the default-off `experimental_bm_ground=True` option;
the image-method derivation is in `SolveConfig` and the pending numerical
qualification is specified in [the ground plan](bm-ground-qualification.md).
Multiple independent BM sources in one batch are refused at both Python
entry points before setup; one source keeps the supported single-source route.
The default remains `standard`; native BM is opt-in and evaluates the exterior
field with real k.

`solve(mesh, config=None)` and `solve_frequencies(mesh, frequencies_hz,
config=None)` share the same execution flow:

1. Resolve configuration. If omitted, `native_config()` creates a `SolveConfig`
   with native corrected assembly mode.
2. Resolve the mesh. A path is loaded by `load_mesh(..., scale=config.mesh_scale)`;
   an existing `LoadedMesh` is used directly.
3. Resolve the observation frame. `frame_override` is respected first;
   otherwise `infer_frame()` uses the lowest configured velocity-source tag as
   the source tag. When `native_symmetry_plane` is set (a mirror-reduced
   mesh), the inferred axis and origin are projected onto the symmetry
   plane(s) so reduced solves report the full-model frame; image-method
   callers with a full mesh must pass `frame_override`.
4. Route to the native path. `should_route_native_metal()` validates the narrow
   supported native symmetry options.
5. `run_sweep_native_metal()` builds observation points, P1 and DP0 function
   spaces, Metal geometry buffers, frequency and wavenumber arrays, optional
   complex-k imaginary shifts, active Robin admittance maps, and DP0 Neumann
   rows.
6. `MetalNativeStandardSession.create_session()` writes a session manifest and
   geometry binaries, validates native runtime availability, and launches the
   resident helper operations.
7. The production path uses
   `assemble_solve_evaluate_standard_neumann_batch()` for resident assembly,
   Accelerate dense solve, exterior field evaluation, impedance, and source
   surface-pressure reductions. When `return_surface_pressure=True`, it also
   requests solved P1 surface-pressure output from the helper. The
   `return_surface_traces=True` option uses the same output and reconstructs
   total DP0 Neumann data in Python as `q_driver + i*k*beta*avg(p)` on Robin
   faces.
8. Python reads little-endian float32 real/imag result arrays, reshapes them to
   observation planes and angles, computes normalized directivity, accumulates
   timing/log metadata and native diagnostics, and returns `SolveResult`.

`evaluate_exterior_from_traces()` reuses immutable geometry buffers on the
retained `LoadedMesh` and evaluates one `(pressure_p1, neumann_dp0)` pair at
arbitrary `(N, 3)` exterior points. Content changes invalidate preparation;
mesh eviction releases it. Symmetry and ground validation still run on each
call, as do staging and one-shot helper execution. It selects optimized field
mode through per-process environment overrides and gives every invocation a
unique operation id. See [the replay lifetime plan](field-replay-plan.md) for
the separate, unimplemented persistent-helper stage.

`SolveConfig(dense_solve_implementation="gmres")` replaces the direct dense LU
with block-Jacobi preconditioned GMRES over the same assembled operator. The
preconditioner is built once per frequency from a median-split cluster tree over
P1 dof positions and reused across channel drives, so multi-source stays nearly
free. It trades the LU's O(N^3) for O(iterations * N^2); measured on real horn
and enclosure operators it needs 20-35 iterations across kD 5-202 and stays flat
as the mesh refines. It agrees with `cgesv` to within float32 assembly noise and
is opt-in. Only the plain square boundary solve routes to it -- the CHIEF path
solves an overdetermined least-squares system and the coupled-IB path a Schur
complement, and both keep the direct factorisation. Pair it with
`formulation="complex_k"`: the undamped `standard` operator carries interior
resonances that cost roughly 6x the iterations on a body enclosing a sizeable
volume, and `sweep.py` warns about both the configuration and the measured
iteration count. A solve is accepted when its true relative residual meets
the tolerance or its normwise backward error meets what a float32 direct LU
reaches (`8 * sqrt(n) * eps32`); near an interior resonance even the LU's own
relative residual exceeds any fixed floor. Anything else fails with the
iteration count, residual and backward error.

`SolveConfig(formulation="complex_k")` is experimental and opt-in. It follows
the canonical bempp convention `k = k_real * (1 + i*complex_k_shift)` for
assembly only; exterior field evaluation still uses the real acoustic
wavenumber. `SolveConfig(impedance_sources={tag: beta})` is likewise
experimental and maps physical tags to normalized admittance
`beta = rho*c/Zs`. The Robin solve substitutes
`dp/dn = i*k*beta*p` on those tags, omits prescribed velocity data on the same
tags, and evaluates the exterior field with the reconstructed total Neumann
data. While these flags are active, Python sends extra case metadata and the
optimized Metal assembly kernels handle the complex-k damping and Robin
matrix term in `optimized`/`corrected` modes. The Swift reference quadrature
path plus CPU Duffy singular corrections remains available via assembly mode
`reference` as the numerical cross-check, and `parity` mode compares the
regular-only Metal and reference assemblies for the same experimental
parameters. Python also fails fast if the helper result diagnostics do not
acknowledge the experimental `complex_k` or `robin_boundary` fields that were
sent.

When `on_frequency_result` is unset, `sweep.py` sends the full frequency batch
and may request a single batched field output. When `on_frequency_result` is
set, it still sends one full-sweep batch but passes `on_case_result` down to
the session, which opts the helper into streamed per-case results: the helper
writes one `case-XXXX.json` manifest (atomically) as each frequency completes,
Python tails those files to fire `on_frequency_result` while later frequencies
are still solving, and an early-stop request terminates the helper process —
every finished case's outputs are already on disk. Streaming callback entries
include normalized directivity and complex observation pressure for the solved
frequency. Helpers that predate streamed case results degrade gracefully: the
batch runs to completion and callbacks fire from the final batch manifest.

"Resident" refers to buffer and pipeline reuse across the cases of a single
helper invocation: each operation manifest launches one helper process. Both
the batch and streaming paths therefore pay Metal device/pipeline setup and
geometry upload once per sweep.

Inside one `assemble_solve_evaluate_standard_neumann_batch` invocation, the
helper additionally overlaps GPU and CPU work: case i+1's assembly command
buffers are committed before case i's Accelerate dense solve runs, with
even/odd cases writing to double-buffered assembly outputs. Batch wall time
then approaches max(GPU assembly, CPU solve) instead of their sum.

## Boundary Lab Adapter

`boundary_lab.py` exposes backend id `hornlab_metal`.

`create_backend(**default_overrides)` returns a `BoundaryLabBackend` with
capabilities that match the local native backend: streaming, cancellation,
impedance, symmetry, spherical sampling, flat target normalization, and channel
resynthesis are supported; Burton-Miller, remote assets, and parallel workers
are not exposed.

`BoundaryLabSession` accepts either a Boundary Lab `SolveRequest`-like object or
a raw `SimulationConfig`-like object. The adapter deliberately accepts dicts and
ordinary objects and ignores unknown fields so Boundary Lab can evolve
independently. It translates:

- frequency range or explicit `frequencies_hz`
- observation planes, distance, angle bounds/count, origin
- `velocity_sources`, `source_tag`, `driver_tag`, or radiator/channel drive
  objects
- radiator level, polarity, delay, and analog HPF/LPF crossover response
- mesh scale, air density, and symmetry mode

`BoundaryLabSession.solve()` delegates to `solve()` or `solve_frequencies()`.
`solve_stream()` launches a worker thread, uses `on_frequency_result` to publish
per-frequency `FrequencyResult` objects, attaches complex observation pressure
and native diagnostics when the Boundary Lab result type permits extension, and
stops when cancellation is requested.

## Native Helper Split

The native implementation is split so the Python boundary remains explicit and
testable:

- `metal/geometry.py` converts grid and function-space metadata into validated
  NumPy buffers. It enforces zero-based indices, P1/DP0 DOF counts, float32 and
  int32 buffer shapes, triangle areas/normals, and reduced-domain native
  symmetry rules.
- `metal/session.py` owns the language-neutral IPC schema. It defines payload
  dataclasses, binary array descriptors, manifest writers/readers, and Python
  contract validation.
- `metal/native.py` discovers Swift/helper availability, creates temporary
  session work directories, writes operation manifests and binary inputs, calls
  the helper, reads result manifests, and cleans temporary artifacts unless
  asked to keep them.
- `metal/HornlabMetalBemNative.swift` is the Swift script entrypoint used as a
  fallback. It runs the SwiftPM helper package.
- `metal/native_helper/Sources/HornlabMetalBemNative/main.swift` is the helper
  implementation. It validates manifests, runs Metal kernels, calls Accelerate
  dense solve, writes binary outputs, and returns result manifests.

The regular dense-assembly kernel is selected by
`HORNLAB_METAL_BEM_NATIVE_REGULAR_ASSEMBLY_IMPL`. The default `pair_atomic`
runs one thread per triangle pair, computes the pair's 36 kernel evaluations
once, and scatters 3x3 blocks into A with atomic float adds; atomic ordering
makes it nondeterministic at float32 rounding level between runs. `entrywise`
(one thread per matrix entry, bit-reproducible, ~2x slower assembly) and
`block_staged` (pair blocks staged through a large intermediate buffer) remain
selectable for A/B comparison and deterministic debugging.

`HORNLAB_METAL_BEM_NATIVE_DENSE_SOLVE_REFINE` (default 0) enables up to N
mixed-precision iterative-refinement passes after the float32 LU solve: the
residual is accumulated in float64 against the original float32 operator and
corrections are solved through the existing LU factors (cgetrs). Per-case
diagnostics gain `dense_solve_refine_iterations` and
`dense_solve_refine_residual_rel`. This corrects LU/rounding error only —
float32 assembly and quadrature error survive, and it is not an
interior-resonance (CHIEF/Burton-Miller) mitigation; pair it with the
`dense_solve_rcond` suspect flag when sweeping through chamber resonances.

`HORNLAB_METAL_BEM_NATIVE_NEAR_QUADRATURE` (default off) enables a CPU
post-correction pass for close-but-not-touching triangle pairs, mirroring the
Duffy delta pattern: pairs with centroid separation below
`threshold * max(longest edge)` (grammar `level` or `level:threshold`,
threshold default 1.5, level 1 or 2) are re-integrated with the 6-point rule
on `4^level` congruent sub-triangles per side and the delta is applied as
triplets. The opt-in value `auto` chooses level 0, 1, or 2 per frequency from
the mesh's 90th-percentile longest-edge `k*h`, while explicit levels remain
fixed across a batch. Shares the complex-k path and symmetry image handling
with the Duffy corrections; per-case diagnostics gain a `near_quadrature` dict
(`level`, `threshold`, `pair_count`, `seconds`, and `k_h`) plus
`near_quadrature_level` and `near_quadrature_kh`. This targets near-singular
integration error in narrow chamber/port/slot geometry.

In the combined assemble/solve/field batch op the per-case CPU work (Duffy
delta reduction, Accelerate dense solve, cgecon condition estimate) runs on a
bounded worker pool sized by `HORNLAB_METAL_BEM_NATIVE_SOLVE_CONCURRENCY`
(default 6, range 1..8; 1 restores the serial loop), with GPU assembly
running ahead by pool size + 1 cases. Results are consumed and streamed in
case order; per-case `dense_solve_seconds` are worker CPU seconds, so their
batch sum can exceed `wall_seconds`. Two profiling caveats learned the hard
way: per-case GPU command-buffer windows reported by the pipelined sweep are
stretched by concurrent command buffers and overstate kernel cost (use the
sequential assembly-only batch op for kernel A/B), and amortizing the
k-independent pair geometry across wavenumbers in one kernel does not pay on
M-series GPUs — the kernel is throughput-saturated independent of that
geometry, and multi-wavenumber accumulator state collapses occupancy from K=4
up (a prototype multi-k assembly kernel was measured at ~2x single-k cost for
K=4 and rejected; K=2 only broke even).

For experimental `complex_k` and Robin cases the combined op uses the
optimized Metal kernels in `optimized`/`corrected` modes, including the
pair-atomic regular assembly, GPU Duffy delta blocks, and pipelined
assembly/solve overlap when those modes are selected. Explicit assembly mode
`reference` still uses Swift reference quadrature plus CPU Duffy singular
corrections. The helper reports the per-case flags in native diagnostics:
`complex_k`, `assembly_k_imag_f32`, `robin_boundary`, and
`field_uses_total_neumann`.
Python requires the `complex_k` / `robin_boundary` acknowledgements whenever it
sent the corresponding inputs and fails loudly if a stale helper omits them.
The existing `dense_solve_rcond` and `dense_solve_condition_1norm` diagnostics
remain available and should be used to confirm that complex-k suppresses
interior-resonance conditioning spikes.

Runtime discovery prefers an explicit helper executable, then
`HORNLAB_METAL_BEM_NATIVE`, then compiled SwiftPM binaries under
`metal/native_helper/.build/{release,debug}/HornlabMetalBemNative`. If no helper
binary is present, source-only installs remain discoverable with Swift via
`HORNLAB_METAL_BEM_SWIFT` or `swift` on `PATH` and the packaged SwiftPM sources.
The first smoke test or session creation builds a debug helper as a separate
preparation step and executes its resolved binary directly. Preparation uses
the shared process owner and respects `operation_timeout_s` when configured;
native operations never launch through SwiftPM.
Release helper builds should use
`scripts/build_metal_native_release.py --require-metallib`, which precompiles
the embedded Metal assembly kernels into `regular_assembly.metallib` before
running `swift build -c release`. At runtime the helper loads that binary
library when present and falls back to
`makeLibrary(source:)` if the generated metallib is missing. Python package
builds also try to precompile that `.metallib` on macOS before package data is
collected; set `HORNLAB_METAL_BEM_SKIP_METALLIB=1` to skip that optional step.
