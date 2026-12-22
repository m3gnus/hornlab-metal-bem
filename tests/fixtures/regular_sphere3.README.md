# Regular sphere mesh

`regular_sphere3.npz` is `bempp_cl.api.shapes.regular_sphere(3)`: 258 vertices
(float64) and 512 triangles (int32), in Bempp's own order and without rounding.
`test_pair_atomic_regular_sphere3_assembly_stays_well_conditioned` needs these
exact coordinates, because the fault it guards came from how they round in the
GPU kernel. Storing them lets the test run where Bempp is not installed.

sha256 `53e6d153028a7abace694e745358b827de822518cf2660cf5b9c530277cf85ee`
