# General FEM regions: owner decision and staged plan

MBG-5 is still present. `compiled.py` requires exactly one unbounded air
region and refuses interfaces, volume groups and region loss models. This
change leaves those guards and all numerical behavior intact. An infinite
baffle or lumped sealed rear chamber cannot reproduce arbitrary cavity modes.
Continue routing interior FEM and coupled FEM–BEM requests to BEAT unless the
owner chooses native Metal ownership. This is a plan, with no FEM code added.

## Ownership and admission

Keep WG's compiled graph, region authoring, request construction, retained
fields and result schema as the single owners. Do not invent a parallel
region graph, field-plane service or network/transducer implementation.
Metal's compiled adapter should eventually dispatch no unbounded region to
interior FEM, no bounded region to exterior BEM, and mixed regions to coupled
FEM–BEM, matching the existing graph semantics. Admit only qualified stages;
unsupported element orders and treatments must give explicit refusal and
the remedy of routing the request to BEAT.

## Stages if native ownership is selected

1. Validate units, positive tetrahedral Jacobians, orientation, physical volume
   tags, per-region material parameters and conforming interface maps from the
   existing compiled graph. Check every interface's incidence and normal sign,
   and reject overlap or unmapped faces. Keep P2 connectivity intact; do not
   silently reduce it to P1.
2. Add a CPU sparse FEM owner for P1 volume mass/stiffness and complex bulk
   loss operators. Cache by geometry, basis, material/loss parameters and
   numerical settings, with bounded lifetime owned by the existing compiled
   solve. Keep frequency-dependent operators in the frequency key. Start with
   the interior-only case; preserve the graph's physical units and phase.
3. Factor/condense interior DOFs on the host and couple interface pressure and
   outward-normal flux to the existing exterior BM owner. Derive signs from
   continuity with opposite region normals, record the derivation and test it.
   Reuse the existing driver network and force weights. Feed condensed blocks
   to the native path; do not implement a second BEM kernel or LU owner.
4. Return the traces and interior reconstruction data through existing field
   outputs. Publish pressure-continuity and flux-balance residuals with clear
   units and normalization, plus radiation decomposition and driver motion,
   current and loading. Cancellation must release factors and resident buffers
   through the existing solve owner.
5. Qualify P2 affine tetrahedra separately, then per-region loss, Miki lining
   and plane-wave terminations as explicit operators. Each stage gets its own
   admission and reference tests. Never substitute lumped models or different
   wall physics for a saved design. Leave saved defaults unchanged.

## Qualification sequence

Freeze solver revisions, request/mesh bytes, quadrature, units, phasor and
normal conventions before comparing. Start with a tiny P1 rigid rectangular
cavity of dimensions 0.20x0.15x0.10 m, checking analytical modes
`f=c/2*sqrt((nx/Lx)^2+(ny/Ly)^2+(nz/Lz)^2)` and mesh refinement. Compare BEAT
nodal complex pressure and residuals at off-mode frequencies and either side
of the first two nonzero modes. Treat the zero-frequency Neumann nullspace
explicitly; do not regularize it without an admitted contract.

Repeat that cavity with an identical bulk loss model in both engines, then
one Miki-lined wall using identical material parameters and sign conventions.
Add one conforming exterior aperture and compare pressure continuity,
opposite-normal flux balance, interior nodal pressure and exterior complex
pressure. Add a voltage-driven transducer and compare diaphragm velocity,
current, generalized loading, input impedance and radiation decomposition.
Check passive energy balance and both interior-only and exterior-only limits.

Finally run an affine P2 patch/convergence case independently of P1. Freeze
case-specific tolerances before each stage, archive raw complex arrays and
residuals, and require refusal tests for every still unsupported stage. A
native result cannot be admitted using only SPL or one far-field probe.
BEAT remains the default route throughout qualification and for any stage the
owner elects not to maintain.
