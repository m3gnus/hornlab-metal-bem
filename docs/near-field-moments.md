# Near-field moments: shared specification

This is the one specification of the near- and singular-pair Taylor moments
that two engines implement separately: Metal-BEM's Burton-Miller moment cache
(Swift, `BurtonMiller.swift`, see [architecture](architecture.md)) and BEAT's
static near correction (Julia, on the m3gnus fork: `BeatEngineNearSelection.jl`,
`BeatEngineNearStatic.jl`, `docs/near-correction-static.md`). The code is not
shared. Both engines' tests compute every golden pair here and compare
(Metal-BEM: `burton_miller_pair_moments` and
`tests/test_near_field_golden_native.py`). Either engine can serve as the
other's oracle.

Status (27 Nov 2026): Metal-BEM implements the schema, term count and bands,
and in a real band (k0 = 0) the exact inner integrals of §4 for every tier-1
unit (with an outer contact floor of 1e-6) and every other separated unit of
P (s < 0.5); its complex bands, direct assemblies and other pairs keep its
adaptive and Duffy rules. BEAT implements the schema, the two-tier pair set
P, the exact static inner integrals, a real band about k0 = 0, and the golden
vectors' tests; it does not yet apply the blocks in any assembly route.

## 1. Kernels and conventions

`G = exp(ikr)/(4 pi r)` with the outgoing sign of k (`exp(-i omega t)`; under
`exp(+i omega t)` the engines pass k with the opposite sign). Burton-Miller
pair blocks on a test face `T_x` (P1 bases `phi_i`, normal `n_x`) and a trial
face `T_y` (P1 bases `psi_j` or DP0, normal `n_y`):

| Block | Integrand |
|---|---|
| S (3 x 1) | `phi_i G` |
| K' (3 x 1) | `phi_i dG/dn_x`, with `dG/dn_x = exp(ikr)(ikr - 1)/(4 pi r^3) (x-y).n_x` |
| D (3 x 3) | `phi_i psi_j dG/dn_y`, with `(y-x).n_y` |
| H (3 x 3) | `[(curl phi_i . curl psi_j) - k^2 (n_x.n_y) phi_i psi_j] G` |

`phi_i` and `psi_j` are the P1 hat functions of a face's vertices in the
listed order (`1 - xi - eta`, `xi`, `eta`); `curl phi_i = n x grad phi_i`
with `n` the face's kernel normal. Mirror-image pairs integrate the reflected
trial face (vertices `R y_j`, vertex order kept) with the reflected normal
`R n_y` and the reflected curls `det(R) R curl psi_j` (BEAT's `reflect_curl`;
Metal-BEM's `orientation * n_R x (n_R x e_opp / jac)`, the same vector). The
reflected vertex order is kept, so an image face's geometric orientation and
its normal disagree when `det(R) = -1`.

## 2. Moment schema (25 values per term)

Expanding about a band centre k0,
`exp(ikr) = exp(ik0 r) sum_n (i(k-k0) r)^n/n!`, every term of every block is a
moment of `r^(n-1)` or `r^(n-3)`. Per pair and term n, each over 4 pi, in
physical coordinates:

| Index (1-based) | Name | Moment |
|---|---|---|
| 1-9 | `Md[i,j]` | `int int exp(ik0 r) phi_i psi_j r^(n-3) (y-x).n_y`, row-major (i test) |
| 10-12 | `Mk[i]` | `int int exp(ik0 r) phi_i r^(n-3) (x-y).n_x` |
| 13-21 | `Mg[i,j]` | `int int exp(ik0 r) phi_i psi_j r^(n-1)`, row-major |
| 22-24 | `Ms[i]` | row sums of `Mg` (the RHS moments of `phi_i r^(n-1)`) |
| 25 | `Mt` | total of `Mg` (the moment of `r^(n-1)` the curl term uses) |

Values 22-25 follow from `Mg` because the P1 bases sum to one, so the engines
store the first 21 (Metal-BEM's `bmMomentStride`, BEAT's
`NEAR_STATIC_MOMENT_STRIDE`, same order). About k0 = 0 the moments are real;
about k0 != 0 Metal-BEM stores, per term, the 21 real parts and then the 21
imaginary parts. Metal-BEM's units are pair pieces (a near pair may be split);
a pair's moments are the sum of its pieces'.

**Contraction** at k, with `delta = k - k0`, `alpha_n = (i delta)^n/n!` and
`beta_n = (n-1) alpha_n + i k0 alpha_(n-1)` (from
`exp(ikr)(ikr-1) = exp(ik0 r) exp(i delta r)(i delta r + i k0 r - 1)`):

    S  = sum alpha_n Ms        K' = sum beta_n Mk        D = sum beta_n Md
    H  = (curl_i . curl_j) sum alpha_n Mt - k^2 (n_x.n_y) sum alpha_n Mg

The Burton-Miller combinations are `A = -D + (i/k) H` (3 x 3) and
`C = S + (i/k) K'` (3 x 1). About k0 = 0, `beta_1 = 0`: the `r^(n-3)`
moments of n = 1 are not needed there. BEAT stores them as zero and so do the
golden vectors; Metal-BEM accumulates them anyway, so a comparison skips
values 1-12 of term 1. About k0 != 0 they are needed (`beta_1 = i k0`).

**Term count.** A pair (unit) with `x = max|k - k0| * reach`, reach being
`max_ij |x_i - y_j|` over its test and trial vertices (Metal-BEM's
`bmMaximumVertexDistance`), keeps the smallest `N > x` terms whose omitted
tail is below 1e-9: `x^N/(N-1)!/(1-x/N)` relative to the static term for a
real band; a complex band uses `max(x, 1) x^(N-1)/(N-1)!/(1-x/N)`, relative
to the size of the `i k0 r` family, and can need one term more. At most 60
terms.

**Bands.** Metal-BEM: frequencies within `12/r_max` of the lowest open one
form a group; a group within `6/r_max` of zero may use real moments about 0,
otherwise complex moments about its centre, whichever stores less, so
`|k - k0| r <= 6` everywhere. BEAT (first version): one real band about 0, up
to `k_max * reach = 12` (51 terms, cancellation below
`exp(12) x 1e-16`); it refuses beyond that rather than lose accuracy.

## 3. Pair classification and the two tiers

Faces' diameters are their longest edges; `dmax` is the larger of the pair.

- **s** (no shared vertex): exact triangle-to-triangle distance over `dmax`;
  crossing faces are at 0.
- **closeness** (shared vertex, edge or face): the smallest of both faces'
  inverse aspects `2A/diameter^2` and every non-shared vertex's distance to
  the other face over `dmax` (Metal-BEM's `bmCloseness`). A coincident pair's
  closeness is its inverse aspect.
- **Images:** classified on the reflected trial face with BEAT's
  `geometric_adjacency_info` (tolerance 1e-8 absolute): touching images take
  closeness, separated ones s.

BEAT's set P, two-tier at (s*, c*) = (0.5, 0.3), measured on a thin-walled
folded horn (the plateau of the threshold sweep; larger thresholds change the
system result by under 2 %):

| Tier | Pairs | Integration |
|---|---|---|
| 1 | s < 0.1; closeness < 0.15 | exact static inner integrals (§4), adaptive outer rule with a contact floor |
| band | 0.1 <= s < 0.25 / 0.25 <= s < 0.5 | conical tensor Gauss 16 / 8 per face |
| band | 0.15 <= closeness < 0.3 | Sauter-Schwab (Duffy) 12 |
| outside P | the rest | the engine's own rules |

The band rules are the cheapest fixed rules that met 1e-4 per block against a
converged float64 reference in a stratified sample of 5,179 pairs from five
production meshes; below s = 0.1 and closeness = 0.15 no fixed rule did.
Metal-BEM's own near set (centre distance below 1.5 face sizes, all touching
pairs) is larger. In a real band its tier 1 is the table's; its separated
band pairs (0.1 <= s < 0.5) also take the exact inner integrals, under its
standard adaptive outer rule (4.5-15x faster than its polar inner rule
there), and the rest of its near set keeps its adaptive rules and its Duffy
orders by closeness.

**Known gaps.** Eleven golden band pairs miss the 1e-4 band gate with their
tier's rule (flagged `exceeds_tier_gate`):

- **Folds** (`vertex-13`, `vertex-65`, `vertex-74`): touching faces whose
  interiors come within 0.3-1% of their distance to the contact while their
  free vertices project outside the other face. Closeness sees vertices only,
  so it stays at 0.20-0.22; Duffy 12 errs by 2e-2 to 0.9 and Duffy 24 and 32
  disagree by up to 0.18, so no fixed order converges.
- **Skewed edge contacts** (`edge-skew-45`, `-90`, `-270`, `-330`, closeness
  0.179): Duffy 24 and 32 agree to about 1e-8, but Duffy 12 misses by 1.1e-4
  to 5.9e-3.
- **Skewed vertex contacts** (`vertex-5`, `-22`, `-49`, `-61`, closeness 0.16
  to 0.19): Duffy 12 misses by 8.7e-4 to 2.6e-3.

On production meshes the band rules met 1e-4 on every sampled pair in their
ranges, and none of the 3,341 band touching pairs of the thin-walled horn
above folds within 20 degrees; synthetic geometry is harsher. Metal-BEM's own
Duffy orders by closeness (`BurtonMiller.swift`, comment at the singular-order
table; order 10 from closeness 0.15 to 0.3) miss 1e-4 on the same eleven and
on five more band contacts of closeness 0.15 to 0.2 (`coincident-apex-mid-8`
1.8e-4, `edge-skew-120`, `-160` and `-200` 3.6e-4 to 5.2e-4,
`image-vertex-10` 1.8e-4); `METAL_BAND_MISSES` in
`tests/test_near_field_golden_native.py` lists them. Its separated band pairs
(exact inner integrals) are within 1e-9. Detecting folds (for example by the
fold angle where the faces' projections overlap) and a higher order or tier 1
for skewed contacts are open.

## 4. Exact inner integrals over a flat triangle

These formulas give the moments **about k0 = 0** (real band). About
k0 != 0 the factor `exp(ik0 r)` cannot be integrated this way; exact statics
there would need the singular part of `exp(ik0 r) r^(n-3)` subtracted (which
brings in `I_-2` and `V_-2`) and the smooth remainder integrated by
quadrature. Nobody implements that yet, and the golden vectors hold no
complex-band records; Metal-BEM's complex bands keep their quadrature rules.

`n_o` is the unit normal of `(v2 - v1) x (v3 - v1)` in the listed vertex
order, and `n_y` the trial face's kernel normal (equal to `+-n_o`). At a test
point x: `d = (x - y1).n` with `n = +-n_o` on the side of `n_y` (zero below
1e-12 of the face size; measuring along `n_o` rather than a normal carried
in Float32 keeps the face's own points in its plane), `rho0 = x - d n`.
Per edge e, from `a_e` along unit `t_e` with length `L_e` and outward
in-plane normal `m_e = t_e x n_o` (`n_o` the face's geometric normal, so
`m_e` points out whatever the sign of `n_y`):
`P0 = (a_e - rho0).m_e`, `l- = (a_e - rho0).t_e`, `l+ = l- + L_e`,
`R0^2 = P0^2 + d^2`, `R+- = sqrt(R0^2 + l+-^2)`.

Line integrals `K_q = int_e R^q dl` (Wilton et al. 1984; Graglia 1993):

    K_-1 = log((R+ + l+)/(R- + l-))        if l- >= 0
         = log((R- - l-)/(R+ - l+))        if l+ <= 0
         = log((R+ + l+)(R- - l-)/R0^2)    otherwise (no cancellation)
    K_0  = L_e
    K_q  = (q R0^2 K_(q-2) + l+ R+^q - l- R-^q)/(q+1)     q >= 1

An edge with `P0 = 0` contributes nothing to the `P0 K` sums or to the
solid angle. `K_-1` diverges only for x on the edge segment itself, which an
outer point inside the test face never is (the faces would cross).

Solid angle:
`Omega = sum_e [atan2(P0 l+, R0^2 + |d| R+) - atan2(P0 l-, R0^2 + |d| R-)]`.

Surface integrals `I_q = int R^q dS`, `V_q = int (rho - rho0) R^q dS`:

    d I_-3 = sign(d) Omega              (0 in the plane: the coplanar principal value)
    I_-1   = -|d| Omega + sum_e P0_e K_-1,e
    I_q    = (q d^2 I_(q-2) + sum_e P0_e K_q,e)/(q+2)          q >= 0
    V_-3   = -sum_e m_e K_-1,e          (the tangential edge-log terms)
    V_q    = sum_e m_e K_(q+2),e/(q+2)                        q >= -1

(`I_-2`, `V_-2` are never needed.) With the affine trial basis
`psi_j(rho) = psi_j(rho0) + grad psi_j . (rho - rho0)` and
`x - y = d n_y - (rho - rho0)`:

    int psi_j R^(n-1)            = psi_j(rho0) I_(n-1) + grad psi_j . V_(n-1)
    int psi_j R^(n-3) (y-x).n_y  = -d [psi_j(rho0) I_(n-3) + grad psi_j . V_(n-3)]
    int       R^(n-3) (x-y).n_x  = d (n_x.n_y) I_(n-3) - n_x . V_(n-3)

for every n, with `d I_-3` read as `sign(d) Omega` at n = 0; about k0 = 0
the `r^(n-3)` family skips n = 1. BEAT's tests check `I_q` and `V_q` against brute-force
quadrature to 1e-11 at points above, beside, in the plane of and on an edge
line of a face, and `d I_-3 -> +-2 pi` just above and below its interior.

**Outer rule (BEAT).** Fans of the test face anchored at the singularity (the
third vertex for an edge contact, with `v = 1 - (1-s)^2` toward the contact
edge; the shared vertex for a vertex contact; the centroid for a coincident
pair; the closest point for a separated pair), each a unit square of tensor
Gauss-Kronrod 7/15 panels split by direction until the static-term estimate
is below 3e-7, never below a **contact floor of 1e-6 times the smaller face
height**. A floor of 1e-4 (Metal-BEM's `bmSingularFloor`) leaves up to 3e-6 on
a vertex contact folded over a sliver, above the tier 1 gate: **any
implementation of tier 1 needs a floor of 1e-6 or less**. At 1e-6 every tier
1 golden pair is within 5e-8. Terms n >= 1 use the
Kronrod 15 rule on the final panels.

**Outer rule (Metal-BEM).** Its existing anisotropic adaptive outer rule
(`bmOuter`: pieces graded towards the source edges and the line where the
test plane cuts the source, Gauss orders from a Bernstein-ellipse estimate),
with the exact inner integrals for every term at each outer point. Tier-1
units take a tolerance of 1e-7 and a contact floor of 1e-6 times the smaller
face height (`bmStaticFloor`; the 1e-4 `bmSingularFloor` stays for the
quadrature paths); other near units keep the standard 1e-5 tolerance. Every
tier 1 golden pair is within 3.3e-8 (static moments) and 4.6e-8 (blocks).

## 5. Golden pair vectors

[`tests/fixtures/near_field_golden_pairs.json`](../tests/fixtures/near_field_golden_pairs.json)
(sha256 in its [README](../tests/fixtures/near_field_golden_pairs.README.md);
BEAT carries a byte-identical copy as
`tests/fixtures/near_correction_static_golden.json` under its fixture
manifest). About 200 synthetic pairs, no project geometry:

| Family | What |
|---|---|
| coincident | inverse aspect 0.02 to 0.29, apex mid and near an end |
| edge contact | folds of 3 to 357 degrees (coplanar at 180), normal faces, narrow caps, slivers of aspect about 20, skewed faces; sliver against normal and sliver against sliver |
| vertex contact | random orientations, near-flat folds and slivers, never crossing |
| separated | parallel walls at s = 0.005 to 0.45 (overlapping, half and edge offset), 90-degree caps over a wall, edge-on and small parallel faces, coplanar and tilted neighbours across a sliver gap, random nearby faces |
| images | a face with an edge or a vertex on x = 0, tilted 5 to 85 degrees, and faces near the plane at gaps down to 0.0002 |

All moments are real, about k0 = 0. Each record: `id`, `kind` (`regular`,
`coincident`, `edge_adjacent`, `vertex_adjacent`), `image` and
`transform_signs` (the mirror's sign per axis; `[1, 1, 1]` for none),
`orientation` (BEAT's `singular_orientation_key`: kind code 1 coincident,
2 edge, 3 vertex, then the 1-based shared test vertices and shared trial
vertices, zero-padded; all zeros for a regular pair), `measure` (s or
closeness), `tier` (1 or 2), `rule_order` (0, 16,
8 or 12), the `test` and `trial` vertices (trial as integrated, reflected for
an image), `test_normal`, `trial_normal`, `moments` (8 terms x 25, real, about
k0 = 0), the reference's panel statistics (`floor_limited` counts panels left
at the reference's 1e-9 contact floor; their error is far below the gates),
an independent `check` (with the
fixed rules' own `rule_agreement`, so only a converged check counts), the
`production_static_difference` of BEAT's production rules at generation and
`exceeds_tier_gate` for the known gaps of §3.

**Reference.** The exact inner integrals of §4 with an outer tolerance of
1e-11 and a contact floor of 1e-9. Independent checks where a fixed rule
converges: Duffy 24 against 32 for touching pairs with closeness >= 0.15,
tensor 40 against 48 for separated pairs with s >= 0.1 (`reference_difference`
in the record). The Python test here recomputes the separated pairs' static
moments with its own Gauss rule, which also pins the schema's order, signs and
normalisation independently of either engine.

**Gates.** Two measures, each against the reference:

- *Static moments* (term n = 0): `|dMg|/|Mg|` and
  `|d(Md, Mk)| / max(|(Md, Mk)|, |Mg|/dmax)`, Frobenius norms over the 9 and
  12 values; the larger of the two (`production_static_difference`).
- *Blocks*: `A` and `C` contracted from the eight recorded terms and from the
  implementation's moments truncated to the same eight terms, at
  `k dmax = 0.05, 0.3, 1`; relative Frobenius error, the larger of A and C.
  Eight terms do not converge the series at `k dmax = 1`: the term-count
  bound `x^8/7!/(1-x/8)` at the set's largest reach of 1.85 dmax gives a
  tail of about 3.5e-2. Both sides are cut at the same eight terms (as
  BEAT's test does), so this checks the moments in block units, not the
  blocks of the full kernel.

| Tier | Static moments | Blocks |
|---|---|---|
| 1 | 1e-6 | 1e-6 |
| band | 1e-4 (the level the band rules were validated at, and at which the system result plateaus) | 1e-4 |

Records flagged `exceeds_tier_gate` are expected to miss their gate (BEAT's
tests mark them as known failures, which turn into errors if they start to
pass).

Regeneration (`scripts/near_correction_static_golden.jl` in BEAT) is a new
baseline: update both copies, both hashes and the record of what changed.
