# Near-field moments: shared specification

This is the one specification of the near- and singular-pair Taylor moments
that two engines implement separately: Metal-BEM's Burton-Miller moment cache
(Swift, `BurtonMiller.swift`, see [architecture](architecture.md)) and BEAT's
static near correction (Julia, on the m3gnus fork: `BeatEngineNearSelection.jl`,
`BeatEngineNearStatic.jl`, `docs/near-correction-static.md`). The code is not
shared; each engine is checked against the golden pair vectors here and can
serve as the other's oracle.

Status (27 Nov 2026): Metal-BEM implements the schema, term count and bands
with its existing adaptive and Duffy rules. BEAT implements the schema, the
two-tier pair set P, the exact static inner integrals, a real band about
k0 = 0, and the golden vectors' tests; it does not yet apply the blocks in any
assembly route. Metal-BEM taking the exact statics for its one-off moment pass
is a follow-up.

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

Mirror-image pairs integrate the reflected trial face with the reflected
normal and reflected curls (`reflect_curl`), exactly as the engines' image
passes do; the reflected vertex order is kept, so the face's geometric
orientation and its normal may disagree.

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
about k0 != 0 each has a real and an imaginary part.

**Contraction** at k, with `delta = k - k0`, `alpha_n = (i delta)^n/n!` and
`beta_n = (n-1) alpha_n + i k0 alpha_(n-1)` (from
`exp(ikr)(ikr-1) = exp(ik0 r) exp(i delta r)(i delta r + i k0 r - 1)`):

    S  = sum alpha_n Ms        K' = sum beta_n Mk        D = sum beta_n Md
    H  = (curl_i . curl_j) sum alpha_n Mt - k^2 (n_x.n_y) sum alpha_n Mg

The Burton-Miller combinations are `A = -D + (i/k) H` (3 x 3) and
`C = S + (i/k) K'` (3 x 1). About k0 = 0, `beta_1 = 0`: the `r^(n-3)`
moments of n = 1 are not needed there, and BEAT stores them as zero (the
golden vectors record them as zero too).

**Term count.** A pair (unit) with `x = max|k - k0| * reach`, reach being its
largest vertex-to-vertex distance, keeps the smallest `N > x` terms whose
omitted tail is below 1e-9 of the static term: `x^N/(N-1)!/(1-x/N)` for a
real band; a complex band uses `max(x, 1) x^(N-1)/(N-1)!/(1-x/N)` and can
need one term more. At most 60 terms.

**Bands.** Metal-BEM: frequencies within `12/r_max` of the lowest open one
form a group; a group within `6/r_max` of zero may use real moments about 0,
otherwise complex moments about its centre, whichever stores less, so
`|k - k0| r <= 6` everywhere. BEAT (first version): one real band about 0, up
to `k_max * reach = 12` (about 48 terms, cancellation below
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
pairs) is larger and keeps its adaptive rules.

**Known gaps.** Closeness sees vertices only. Two touching faces whose
interiors fold close onto each other (a fin: trial points within a few
percent of their distance to the contact) while their free vertices project
outside the other face keep a closeness above 0.15, and no Duffy order
converges on them: in the golden set Duffy 12 errs by 1e-4 to 0.9 there, and
Duffy 24 and 32 disagree by up to 0.18. Duffy 12 also misses 1e-4 (1e-3 to
3e-3) on four strongly skewed vertex contacts with closeness 0.16 to 0.19,
although it met 1e-4 on every production-mesh pair of that range. None of
the 3,341 band touching pairs of the thin-walled horn above folds within
20 degrees. The golden vectors keep these pairs, flagged
`exceeds_tier_gate`; detecting folds (for example by the fold angle where
the faces' projections overlap) and moving them to tier 1 is open.

## 4. Exact inner integrals over a flat triangle

At a test point x: `d = (x - y1).n_y` (zero below 1e-12 of the face size),
`rho0 = x - d n_y`. Per edge e, from `a_e` along unit `t_e` with length `L_e`
and outward in-plane normal `m_e = t_e x n_o` (`n_o` the face's geometric
normal, so `m_e` points out whatever the sign of `n_y`):
`P0 = (a_e - rho0).m_e`, `l- = (a_e - rho0).t_e`, `l+ = l- + L_e`,
`R0^2 = P0^2 + d^2`, `R+- = sqrt(R0^2 + l+-^2)`.

Line integrals `K_q = int_e R^q dl` (Wilton et al. 1984; Graglia 1993):

    K_-1 = log((R+ + l+)/(R- + l-))        if l- >= 0
         = log((R- - l-)/(R+ - l+))        if l+ <= 0
         = log((R+ + l+)(R- - l-)/R0^2)    otherwise (no cancellation)
    K_0  = L_e
    K_q  = (q R0^2 K_(q-2) + l+ R+^q - l- R-^q)/(q+1)     q >= 1

Solid angle (zero when `P0 = 0` for an edge):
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

for the static terms (n = 0; and n = 2 for the `r^(n-3)` family) and every
higher term alike. BEAT's tests check `I_q` and `V_q` against brute-force
quadrature to 1e-11 at points above, beside, in the plane of and on an edge
line of a face, and `d I_-3 -> +-2 pi` just above and below its interior.

**Outer rule (BEAT).** Fans of the test face anchored at the singularity (the
third vertex for an edge contact, with `v = 1 - (1-s)^2` toward the contact
edge; the shared vertex for a vertex contact; the centroid for a coincident
pair; the closest point for a separated pair), each a unit square of tensor
Gauss-Kronrod 7/15 panels split by direction until the static-term estimate
is below 3e-7, never below a **contact floor of 1e-6 times the smaller face
height**. (Metal-BEM's `bmSingularFloor` is 1e-4; with the exact statics that
floor leaves up to 3e-6 on a vertex contact folded over a sliver, so BEAT uses
1e-6, which brings every tier 1 golden pair within 5e-8.) Terms n >= 1 use the
embedded Gauss 7 rule on the final panels.

## 5. Golden pair vectors

[`tests/fixtures/near_field_golden_pairs.json`](../tests/fixtures/near_field_golden_pairs.json)
(sha256 in its [README](../tests/fixtures/near_field_golden_pairs.README.md);
BEAT carries a byte-identical copy as
`tests/fixtures/near_correction_static_golden.json` under its fixture
manifest). About 200 synthetic pairs, no project geometry:

| Family | What |
|---|---|
| coincident | inverse aspect 0.02 to 0.29 (and 0.5, 0.85 outside P), apex mid and near an end |
| edge contact | folds of 3 to 357 degrees (coplanar at 180), normal faces, narrow caps, slivers of aspect about 20, skewed faces; sliver against normal and sliver against sliver |
| vertex contact | random orientations, near-flat folds and slivers, never crossing |
| separated | parallel walls at s = 0.005 to 0.45 (overlapping, half and edge offset), 90-degree caps over a wall, edge-on and small parallel faces, coplanar and tilted neighbours across a sliver gap, random nearby faces |
| images | a face with an edge or a vertex on x = 0, tilted 5 to 85 degrees, and faces near the plane at gaps down to 0.0002 |

Each record: `id`, `kind` (`regular`, `coincident`, `edge_adjacent`,
`vertex_adjacent`), `image` and `transform_signs`, `orientation` (BEAT's
`singular_orientation_key`: kind code, test shared vertices, trial shared
vertices), `measure` (s or closeness), `tier` (1 or 2), `rule_order` (0, 16,
8 or 12), the `test` and `trial` vertices (trial as integrated, reflected for
an image), `test_normal`, `trial_normal`, `moments` (8 terms x 25, real, about
k0 = 0), the reference's panel statistics, an independent `check` (with the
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

**Gates.**

| Tier | Per block (A, C at k dmax = 0.05, 0.3, 1) | Static moments |
|---|---|---|
| 1 | 1e-6 | 1e-6 |
| band | 1e-4 (the level the band rules were validated at, and at which the system result plateaus) | 1e-4 |

Records flagged `exceeds_tier_gate` are expected to miss their gate (BEAT's
tests mark them as known failures, which turn into errors if they start to
pass).

Regeneration (`scripts/near_correction_static_golden.jl` in BEAT) is a new
baseline: update both copies, both hashes and the record of what changed.
