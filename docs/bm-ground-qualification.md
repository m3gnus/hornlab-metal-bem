# Experimental Burton–Miller rigid ground

MBG-4 is present in the default contract. The implementation allows only an
explicit `SolveConfig(formulation="burton_miller", ground_plane="xz",
experimental_bm_ground=True)` opt-in. The option is keyword-only and defaults
off. Existing defaults and compiled admission are unchanged; WG must not
advertise this combination as qualified. Robin, CHIEF, coupled infinite baffle
and ground-plus-symmetry remain refused.

The image-method derivation is in the `SolveConfig` docstring. The existing
ground validator admits a whole positive-side body, and the session maps the
plane to the existing Swift image masks. BM already reflects positions,
outward normals and surface curls, and treats image singular and near pairs.
Its image count weights both matrix and RHS. Existing ground power reduction
counts the physical body once. No new kernel, normal convention, geometry
transformation or power implementation is introduced.

Portable controls cover all three planes at two clearances on four-face
tetrahedra. They exercise session validation, staged image/formulation
contracts, and compare the reference BM operator/RHS to an explicitly mirrored
outward-oriented mesh with folded trial columns. Physical mass terms are
counted once; both production surface-power reducers agree byte-for-byte
with the one-body reduction, and physical symmetry copies give twice that
power. These tests do not qualify the Swift kernels or BEAT agreement.

## Exact owner qualification plan

Run this after the release gate, using an isolated candidate runtime and the
existing native/BEAT test harnesses. Do not replace an installed runtime.

1. Freeze the two solver revisions, helper and shader hashes, machine/runtime,
   mesh bytes, units, sound speed 343 m/s, density 1.2041 kg/m3 and
   `exp(-i*omega*t)` convention in the evidence. Use real k, prescribed normal
   velocity 1 m/s, no Robin, losses or CHIEF. Use identical vertices, winding,
   source coefficients, physical tags and observation coordinates in all
   three routes. Record geometry bytes before and after request construction.
   The BEAT reference uses `bem_backend="cpu"`, `precision="float64"`,
   `burton_miller_assembly="direct_system"` and `symmetry="ground"` in its
   existing compiled request. Submit the archived request with
   `beat_engine.EngineWorker.submit(request_path)` and always terminate that
   owned worker in `finally`; archive every result event. This selects the
   compiled driver's CPU BM assembly and LU reference without adding a solver
   adapter. Metal uses its direct `solve_frequencies` API because its compiled
   adapter still refuses BM.
2. Use an outward octasphere of radius 0.05 m, initially two subdivisions
   (128 faces), centered at Y=0.05+g for gaps g=0.020 and 0.002 m. Give the
   whole sphere one driven tag. Use frequencies 200, 1,000, 3,361.4 and
   3,498.6 Hz; the latter straddle the isolated sphere's first interior
   Dirichlet resonance at 3,430 Hz. Retain complex P1 pressure and total DP0
   traces. Repeat with one refinement (512 faces) to separate discretization
   error from implementation error; do not change geometry between solvers.
3. At each gap/frequency compare BEAT BM with its validated `ground` mode,
   opt-in Metal BM with `ground_plane="xz"`, and Metal BM on two explicit
   full-space bodies. Construct the image by Y reflection and reversed
   triangle winding; drive both bodies with the same outward-normal velocity.
   Keep one-body area/loading and divide total mirrored power by two for the
   physical comparison. Ground must report exactly one physical source copy.
4. Sample a 9x9 grid at Z=0.20 m with X in [-0.20,0.20] and Y in [0,0.40],
   plus probes (0,0,0.50), (0,0.05,0.50) and (0.10,0.20,0.50), all metres.
   Compare complex pressure, per-face/nodal boundary pressure, integrated
   generalized loading and radiation impedance using the same force weights.
   Check the ground-normal field derivative using symmetric Y probes at
   +/-1e-4 m and again +/-5e-5 m; symmetry should cancel it within roundoff.
   Keep phases and pressure nodes, rather than comparing only SPL.
5. Add a tiny outward tetrahedron with only its apex on Y=0 and then one
   with a ground edge, to exercise shared image vertex/edge singular pairs.
   A face lying on Y=0 must still fail with the placement remedy. Add a
   deliberately too-small clearance guard and intersecting mesh refusal.
   Capture BM singular/near counts, image weight, depth-limit diagnostics and
   matrix residuals. Require no exhausted adaptive-depth cases for admission.
6. Freeze thresholds before execution: Metal image versus explicit mirror
   relative L2 <=2e-3 for pressure/loading; Metal versus BEAT <=5e-3 away
   from resonance and <=1e-2 for close-gap/resonance cases. Apply normalized
   absolute error <=1e-2 times the reference maximum as well; report phase
   errors separately where reference amplitude exceeds 1e-4 of its maximum.
   Physical power/loading must agree with the half mirrored total within
   2e-3. Record all failures; do not loosen tolerances after inspecting output.
7. Extend `tests/test_ground_plane.py` and the BM image controls in
   `tests/test_burton_miller_native.py` with these fixtures and frozen arrays;
   reuse their helper discovery, geometry export and complex-file readers.
   Owner run commands once those tests exist:

   ```sh
   PYTHONPATH=. python -m pytest -q -rs tests/test_bm_ground_contract.py tests/test_ground_plane.py tests/test_burton_miller_native.py -k 'bm_ground'
   ```

   The new native cases must have `bm_ground` in their names and must actually
   run on the candidate helper; skips do not qualify it. Run the BEAT side
   through its existing compiled driver on the identical archived fixture,
   preserving raw complex arrays and comparison metrics in the evidence.
   This plan intentionally adds no new solver service or qualification runner.

Only after these gates pass should the owner decide whether to remove the
experimental restriction, admit the compiled combination and expose an
explicit recorded WG formulation choice. None is part of this change.
