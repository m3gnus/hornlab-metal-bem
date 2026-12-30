# Architecture

This package exposes a Bempp-free acoustic BEM solve path backed by the
package-owned native Swift/Metal helper. The Python package is responsible for
loading meshes, constructing observation coordinates, translating user or
Boundary Lab configuration, and normalizing results. The native helper owns the
resident dense assembly, dense solve, exterior field evaluation, and native
pressure reductions.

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
exterior prescribed-Neumann formulation. For small triangle meshes, the test
oracle `tests/burton_miller_reference.py` (`assemble_burton_miller_reference()`)
returns the individual Galerkin blocks and the system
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
once per session.

**Taylor-moment cache.** The CPU quadrature itself does not depend on the
frequency either: every Burton–Miller pair term is `exp(ikr)` times a
k-independent factor. A batch therefore integrates its near and singular pairs
once per band of its frequencies and rebuilds each frequency's pair blocks from
the stored moments, with no quadrature. Expanding about a band centre `k0`,
`exp(ikr) = exp(ik0 r) Σ (i(k−k0)r)ⁿ/n!`, so per unit (a singular pair or a
near-pair piece) and term `n` the helper keeps, in float64, the 3×3 block of
`∫∫ φψ r^(n−3) (y−x)·n_y`, the 3 RHS moments `∫∫ φ r^(n−3) (x−y)·n_x` and the
3×3 block of `∫∫ φψ r^(n−1)` (each over 4π and times `exp(ik0 r)`): 21 values,
real for the band about `k0 = 0` and complex above it. These are the 25
moments of the shared schema less the 4 that are row sums and the total of the
`r^(n−1)` block (the P1 bases sum to one). Frequency k rebuilds the blocks with
`α_n = (i(k−k0))ⁿ/n!` on the `r^(n−1)` moments and
`β_n = (n−1)α_n + ik0 α_(n−1)` on the `r^(n−3)` moments
(`exp(ikr)(ikr−1) = exp(ik0 r) exp(iδr)(iδr + ik0 r − 1)`), including the
`ik(n_x·n_y)G` and `−(i/k)G curl·curl` terms. The moment pass runs the
adaptive and Duffy rules with the quadrature orders of the band's top
frequency, so every frequency of the band is integrated at least as finely
as a direct assembly would; in a real band the inner integrals of the units
in the near-field set P are exact instead (below).

- **Exact inner integrals.** About `k0 = 0` every moment is an integral of a
  power of r over the flat source face, which the Wilton/Graglia recursions
  give in closed form at any test point ([near-field spec](near-field-moments.md)
  §4). A real band's moment pass uses them, for every term, in place of the
  inner quadrature of every tier-1 unit (no shared vertex and a separation
  below 0.1 of the larger face diameter, touching with closeness below
  0.15, or a touching band pair that folds by the spec's fold test,
  `bmFolds`: the spec's tier 1) and of every other separated unit of the spec's
  set P (separation below 0.5 of the larger diameter), under the same
  adaptive outer rule. Tier-1 units take an outer tolerance of 1e-7 and a
  contact floor of 1e-6 of the smaller face height (the spec's tier-1 gate is
  1e-6 per block); the other units keep the standard outer rule. Measured per
  pair, single-threaded, the exact inner integrals are 4.5-15x faster than
  the polar inner rule for separations of 0.15 to 0.5; beyond P they gain
  under 2x and the quadrature rules stay, as do the Duffy rules of touching
  pairs outside tier 1, which are faster there. Complex bands and direct
  assemblies keep every quadrature rule, since `exp(ik0 r)` cannot be
  integrated this way. Thin walls and folds have many units in P. A smooth
  mesh may have none (the test suite's subdivided octahedron sphere, `_tagged_sphere`) or some
  (the qualification sphere S0, a UV sphere, through its pole slivers).
  Against the golden pair
  vectors (`burton_miller_pair_moments`, `tests/test_near_field_golden_native.py`)
  every tier-1 pair is within 3.3e-8 (static moments) and 4.6e-8 (blocks);
  against direct assembly the exact-inner units differ by about the
  quadrature's own 1e-5 tolerance (`max_rel_exact_direct`, gated at 1e-3
  like the other direct comparisons; the golden vectors hold them to 1e-6
  for tier 1 and 1e-8 for the rest).

  System results move by that removed quadrature error, towards the
  converged answer. On the coupled-driver qualification (27 Nov 2026) every
  gate keeps its outcome against the quadrature-only pass (run at
  `0266689`). S0's radiation resistance (Re Zii, about 1e-3 to 1e-4 of |Z| at
  low ka) moves 1.74e-4. Against a same-mesh reference with the adaptive
  tolerance tightened from 1e-5 to 1e-9 it is then within 1.1e-5 to 1.2e-5,
  where the quadrature-only pass was 1.7e-4 off (Zii: 1.4e-7 to 2.4e-7
  against 1.1e-6). S0's Re Zii repeats only to about 2e-5 between identical
  runs (float32 GPU summation), so a figure below that is noise. M3 moves
  about 1.0e-3 on Re Zii (9.98e-4) and at most 4.0e-5 on everything else, and
  its energy balance is unchanged (0.911–0.996).

- **Term count.** A unit with `x = max|k−k0|·reach` (reach: its largest vertex
  distance) keeps the smallest `N > x` terms whose omitted tail,
  `x^N/(N−1)!/(1−x/N)` (a complex band: `max(x, 1)·x^(N−1)/(N−1)!/(1−x/N)`), is
  below 1e-9 of the static term.
- **Bands.** Frequencies within `12/r_max` of the lowest open one form a group
  (`r_max` the largest reach); a group within `6/r_max` of zero may use real
  moments about 0, otherwise complex moments about its centre, whichever
  stores less. So `|k−k0|·r ≤ 6` everywhere: at most about 30 terms, and series
  cancellation of `e⁶ × 1e-16`.
- **When it is used.** It is the batch path, not an option. A band is
  assembled directly, as before, when its store would exceed the memory limit
  (a quarter of physical memory; the band is first halved until it fits) or when
  it has too few frequencies to pay for the moment pass (fewer than
  `2 + 0.08 × mean terms × components`). A single-frequency assembly is always
  direct. Each band's store is freed after its last frequency. If cases come
  out of band order and keeping an earlier band's store would exceed the
  limit, that store is freed early and the band's remaining frequencies are
  assembled directly (`direct_reason: store_evicted`), so stores never thrash.
- **Break-even, measured** (27 Nov 2026, M1 Max, release helper, AC power;
  one direct frequency at the band's top against the moment pass):

  | Case | Triangles | Mean terms | Direct, 1 frequency (s) | Moment pass (s) | Ratio | Rule |
  |---|---|---|---|---|---|---|
  | S0 sphere | 1080 | 14.4 | 1.63 | 3.49 | 2.14 | 2.15 |
  | A box + horn | 3566 | 17.1 | 1.74 | 4.29 | 2.47 | 2.37 |
  | B1 two drivers | 3952 | 16.6 | 2.04 | 4.89 | 2.40 | 2.33 |
  | B2 recess + cone | 5042 | 15.1 | 3.11 | 7.36 | 2.37 | 2.21 |
  | M2 recess | 3828 | 17.3 | 2.03 | 5.03 | 2.47 | 2.38 |
  | M3 folded horn | 4090 | 11.1 | 30.0 | 42.1 | 1.40 | 1.89 |

  The rule (`1 + 0.08 × mean terms × components`) is within about 10 % of
  the measured ratios; moments are used from one frequency above it.
- **End to end** (the 26 Nov coupled-driver qualification rerun through WG's
  job path, same requests and frozen gates; wall seconds per case):

  | Case | Frequencies | BEAT CPU | BEAT Metal | Metal-BEM BM, per frequency | Metal-BEM BM, moments |
  |---|---|---|---|---|---|
  | S0 sphere | 16 | 62 | 7 | 32 | 7.9 |
  | A box + horn | 29 | 50 | 15 | 86 | 12.1 |
  | B1 two drivers | 29 | 84 | 14 | 128 | 16.2 |
  | B2 recess + cone | 29 | 136 | 12 | 148 | 92.0 |
  | M2 recess | 29 | 69 | 15 | 118 | 19.7 |
  | M3 folded horn | 24 | 55 | 13 | 1321 | 77.7 |

  Results differ from per-frequency assembly by at most 9e-6 on the smooth
  cases and 1.2e-4 on M3 (its radiation resistance, a small term; motion,
  current and impedance 7e-6), every gate has the same outcome as before, and
  M3's energy balance is unchanged. B2's time per frequency is its GPU far
  field (about 2.6 s per frequency), not the CPU pairs.
- **Diagnostics.** Each case's `metal_dispatch.bm_moments` reports the band,
  whether moments were used (or `direct_reason`), mean and maximum terms, store
  bytes, the units with exact inner integrals (`exact_inner_units`,
  `tier1_units`) and whether the moment pass ran at that frequency;
  `bm_seconds.moment_build` and `moment_contract` (or `cpu_pairs` for a direct
  assembly) time it. `MetalNativeStandardSession.check_burton_miller_moments`
  compares rebuilt and direct blocks unit by unit (`tests/test_burton_miller_moments.py`);
  exact-inner units, which have no same-rule direct counterpart, are reported
  separately (`max_rel_exact_direct`). `bm_cpu_kernel_evaluations` counts one
  per exact inner evaluation.

The CPU units run largest-first under dynamic scheduling, by an estimated
cost (Duffy points per singular pair, a fixed large cost for graded pairs,
and a cost that grows as a near pair's separation shrinks), the sinh
substitution takes `sinh` and `cosh` from one `exp`, and the Gauss order
search uses a table for the standard tolerance instead of a logarithm per
panel (leaves with a loosened tolerance keep the closed form).

The helper refuses only faces that share no vertex yet lie
within 1e-6 of their size (the surface touches, intersects or coincides with
itself); single assembly and batches both refuse coupled infinite-baffle
sessions. The config still
refuses coupled infinite-baffle, Robin/impedance and CHIEF combinations.
Ground images require the default-off `experimental_bm_ground=True` option;
the image-method derivation is in `SolveConfig` and the pending numerical
qualification is specified in [the ground plan](bm-ground-qualification.md).
Multiple independent BM sources (`solve_multi_source`, and the compiled
route's motion-basis columns) share one operator and one factorisation per
frequency: B's pair coefficients do not depend on the drive, so the GPU pass
and the float64 singular and near blocks form every source's RHS column at
once, and each column gets its own field and surface trace. A column matches
the same source solved alone to float32 atomic-summation noise.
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
   total DP0 Neumann data in Python as `q_driver - i*k*beta*avg(p)` on Robin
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
`dp/dn = -i*k*beta*p` on those tags, omits prescribed velocity data on the same
tags, and evaluates the exterior field with the reconstructed total Neumann
data. While these flags are active, Python sends extra case metadata and the
optimized Metal assembly kernels handle the complex-k damping and Robin
matrix term in `optimized`/`corrected` modes. The Swift reference quadrature
path plus CPU Duffy singular corrections remains available via assembly mode
`reference` as the numerical cross-check, and `parity` mode compares the
regular-only Metal and reference assemblies for the same experimental
parameters. Python also fails fast if the helper result diagnostics do not
acknowledge the experimental `complex_k` field or report the expected
`robin_wall_condition` for the fields that were sent.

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
- `metal/HornlabMetalBemNative.swift` is a Swift script that runs the SwiftPM
  helper package. Operations never use it: they run the prepared or packaged
  helper executable (see `native-ipc.md`). Its name and hash appear in
  diagnostics only.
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
`complex_k`, `assembly_k_imag_f32`, `robin_boundary`,
`robin_wall_condition`, and `field_uses_total_neumann`.
Python requires the `complex_k` acknowledgement and the expected
`robin_wall_condition` whenever it sent the corresponding inputs and fails
loudly if a stale helper omits them.
The existing `dense_solve_rcond` and `dense_solve_condition_1norm` diagnostics
remain available and should be used to confirm that complex-k suppresses
interior-resonance conditioning spikes.

Runtime discovery prefers an explicit helper executable, then
`HORNLAB_METAL_BEM_NATIVE`, then compiled SwiftPM binaries under
`metal/native_helper/.build/{release,debug}/HornlabMetalBemNative`. If no helper
binary is present, it falls back to Swift via `HORNLAB_METAL_BEM_SWIFT` or
`swift` on `PATH` and the script entrypoint.
Release helper builds should use
`scripts/build_metal_native_release.py --require-metallib`, which precompiles
the embedded Metal assembly kernels into `regular_assembly.metallib` before
running `swift build -c release`. At runtime the helper loads that binary
library when present and falls back to
`makeLibrary(source:)` if the generated metallib is missing. Python package
builds also try to precompile that `.metallib` on macOS before package data is
collected; set `HORNLAB_METAL_BEM_SKIP_METALLIB=1` to skip that optional step.
