"""The native helper's real moments against the golden near-field pair vectors.

``burton_miller_pair_moments`` integrates each golden pair as a real band's
moment pass would (docs/near-field-moments.md): tier-1 pairs with the exact
inner integrals and the static outer tolerance and floor, other separated
pairs of the set P (s < 0.5) with the exact inner integrals and the standard
outer rule, other touching pairs with Metal-BEM's own Duffy rules. Gates are the spec's (section 5), against the recorded reference:

- static moments (term 0): ``|dMg|/|Mg|`` and
  ``|d(Md, Mk)| / max(|(Md, Mk)|, |Mg|/dmax)``, the larger of the two;
- blocks: ``A = -D + (i/k) H`` and ``C = S + (i/k) K'`` contracted from the
  eight recorded terms on both sides at ``k dmax = 0.05, 0.3, 1``, relative
  Frobenius error, the larger of A and C;
- tier 1: 1e-6 on both; band: 1e-4 on both, and 1e-8 for the separated band
  pairs, whose inner integrals are exact too (measured: below 1e-10).

Metal-BEM's tier 1 is the spec's, fold test included (section 3); its band
rules are not (it keeps its own Duffy orders by closeness for touching
pairs). ``METAL_BAND_MISSES`` names the band records those rules miss by more
than the band gate; they must keep missing it, so the list stays exact when
the rules change.
"""
from __future__ import annotations

import json
from math import factorial
from pathlib import Path

import numpy as np
import pytest

from hornlab_metal_bem.metal.native import burton_miller_pair_moments
from native_helper_guard import require_fresh_native_helper

GOLDEN = Path(__file__).parent / "fixtures" / "near_field_golden_pairs.json"
TIER1_GATE = 1e-6
BAND_GATE = 1e-4
EXACT_INNER_GATE = 1e-8
K_DMAX = (0.05, 0.3, 1.0)

# Band pairs on Metal-BEM's own Duffy rules (orders 10 for closeness 0.15 to
# 0.3) that miss 1e-4: contacts of closeness 0.15 to 0.2 that do not fold
# (measured 27 Nov 2026; the folds of the spec's fold test are tier 1).
METAL_BAND_MISSES = {
    "coincident-apex-mid-8", "edge-skew-120", "edge-skew-160", "edge-skew-200",
    "image-vertex-10",
}


def _diameter(record):
    return max(
        np.linalg.norm(np.subtract(tri[i], tri[(i + 1) % 3]))
        for tri in (record["test"], record["trial"]) for i in range(3)
    )


def _curls(tri, normal, orientation):
    """curl phi_i = orientation n x (n x e_opp / jac), Metal-BEM's form."""
    tri = np.asarray(tri, float)
    n = np.asarray(normal, float)
    jac = np.linalg.norm(np.cross(tri[1] - tri[0], tri[2] - tri[0]))
    opposite = (tri[2] - tri[1], tri[0] - tri[2], tri[1] - tri[0])
    return np.array([orientation * np.cross(n, np.cross(n, e) / jac) for e in opposite])


def _blocks(moments, record, k):
    """A (3 x 3) and C (3) from real moments about k0 = 0 (terms x 21)."""
    terms = len(moments)
    alpha = np.array([(1j * k) ** n / factorial(n) for n in range(terms)])
    beta = np.array([(n - 1) * alpha[n] for n in range(terms)])
    md = moments[:, 0:9].reshape(terms, 3, 3)
    mk = moments[:, 9:12]
    mg = np.tensordot(alpha, moments[:, 12:21].reshape(terms, 3, 3), 1)
    image_odd = record["image"] and np.prod(record["transform_signs"]) < 0
    curl = _curls(record["test"], record["test_normal"], 1.0) @ _curls(
        record["trial"], record["trial_normal"], -1.0 if image_odd else 1.0).T
    normals = float(np.dot(record["test_normal"], record["trial_normal"]))
    h = curl * mg.sum() - k * k * normals * mg
    a = -np.tensordot(beta, md, 1) + (1j / k) * h
    c = mg.sum(axis=1) + (1j / k) * (beta @ mk)
    return a, c


def _errors(mine, record, terms):
    reference = np.asarray(record["moments"], float).reshape(terms, 25)[:, :21]
    mine = mine.copy()
    # About k0 = 0 the r^(n-3) moments of n = 1 carry a zero coefficient: the
    # reference records zero, the quadrature paths accumulate them anyway.
    mine[1, :12] = 0.0
    dmax = _diameter(record)
    g = np.linalg.norm(mine[0, 12:21] - reference[0, 12:21]) / np.linalg.norm(reference[0, 12:21])
    d = np.linalg.norm(mine[0, :12] - reference[0, :12]) / max(
        np.linalg.norm(reference[0, :12]), np.linalg.norm(reference[0, 12:21]) / dmax)
    block = 0.0
    for kd in K_DMAX:
        a1, c1 = _blocks(mine, record, kd / dmax)
        a0, c0 = _blocks(reference, record, kd / dmax)
        block = max(block, np.linalg.norm(a1 - a0) / np.linalg.norm(a0),
                    np.linalg.norm(c1 - c0) / np.linalg.norm(c0))
    return max(g, d), block


@pytest.fixture(scope="module")
def measured(tmp_path_factory):
    require_fresh_native_helper()
    golden = json.loads(GOLDEN.read_text())
    pairs = [
        {"test": r["test"], "trial": r["trial"], "test_normal": r["test_normal"],
         "trial_normal": r["trial_normal"], "order_k": 1.0 / _diameter(r)}
        for r in golden["pairs"]
    ]
    terms = golden["terms"]
    result = burton_miller_pair_moments(pairs, terms=terms, work_dir=tmp_path_factory.mktemp("golden"))
    assert result["terms"] == terms and len(result["pairs"]) == len(golden["pairs"])
    rows = []
    for record, entry in zip(golden["pairs"], result["pairs"]):
        mine = np.asarray(entry["moments"], float).reshape(terms, 21)
        rows.append((record, entry, *_errors(mine, record, terms)))
    return rows


def test_tiers_match_the_spec_classification(measured):
    for record, entry, _, _ in measured:
        assert entry["tier1"] == (record["tier"] == 1), record["id"]
        if entry["tier1"]:
            assert entry["path"] == "exact_static", record["id"]
        elif record["kind"] == "regular":
            assert entry["path"] == "exact_inner", record["id"]
        else:
            assert entry["path"] == "duffy", record["id"]


def test_tier1_exact_statics_meet_the_gate(measured):
    tier1 = [row for row in measured if row[0]["tier"] == 1]
    assert len(tier1) >= 120
    for record, _, static, block in tier1:
        assert static <= TIER1_GATE, (record["id"], static)
        assert block <= TIER1_GATE, (record["id"], block)


def test_band_pairs_on_metal_rules(measured):
    band = [row for row in measured if row[0]["tier"] == 2]
    assert METAL_BAND_MISSES <= {row[0]["id"] for row in band}
    for record, entry, static, block in band:
        if entry["path"] == "exact_inner":
            assert max(static, block) <= EXACT_INNER_GATE, (record["id"], static, block)
        missed = max(static, block) > BAND_GATE
        assert missed == (record["id"] in METAL_BAND_MISSES), (record["id"], static, block)


def test_pairs_beyond_the_set_keep_their_quadrature(tmp_path):
    """Parallel faces: tier 1 below s = 0.1, exact inner integrals below 0.5,
    the adaptive inner rule from half a diameter apart."""
    require_fresh_native_helper()
    test = [[0.0, 0.0, 0.0], [0.04, 0.0, 0.0], [0.0, 0.04, 0.0]]
    pairs = []
    for gap in (0.005, 0.027, 0.029):  # s = gap / (0.04 sqrt(2))
        trial = [[x, y, gap] for x, y, _ in test]
        pairs.append({"test": test, "trial": trial, "test_normal": [0.0, 0.0, 1.0],
                      "trial_normal": [0.0, 0.0, -1.0], "order_k": 10.0})
    result = burton_miller_pair_moments(pairs, terms=4, work_dir=tmp_path)
    paths = [(round(entry["separation"], 3), entry["path"]) for entry in result["pairs"]]
    assert paths == [(0.088, "exact_static"), (0.477, "exact_inner"), (0.513, "adaptive")], paths


def _orders(tri):
    """The face's vertices in all three cyclic orders, forwards and reversed."""
    return [[tri[(i + s * j) % 3] for j in range(3)] for i in range(3) for s in (1, -1)]


def test_band_contacts_classify_alike_in_every_vertex_order(tmp_path):
    """The fixture's touching pairs all share vertex 0 or edge (0, 1); each
    band contact (closeness 0.15 to 0.3: the fold test's range) keeps its tier
    and closeness with the shared vertices at every index, either edge
    direction and test and trial swapped."""
    require_fresh_native_helper()
    golden = json.loads(GOLDEN.read_text())
    band = [r for r in golden["pairs"]
            if r["kind"] in ("vertex_adjacent", "edge_adjacent") and 0.15 <= r["measure"] < 0.3]
    assert len(band) >= 27 and {r["tier"] for r in band} == {1, 2}
    pairs, expected = [], []
    for r in band:
        for (test, nt), (trial, ns) in ((("test", "test_normal"), ("trial", "trial_normal")),
                                        (("trial", "trial_normal"), ("test", "test_normal"))):
            for a in _orders(r[test]):
                for b in _orders(r[trial]):
                    pairs.append({"test": a, "trial": b, "test_normal": r[nt],
                                  "trial_normal": r[ns], "order_k": 1.0 / _diameter(r)})
                    expected.append(r)
    result = burton_miller_pair_moments(pairs, terms=1, work_dir=tmp_path)
    for r, entry in zip(expected, result["pairs"]):
        assert entry["tier1"] == (r["tier"] == 1), r["id"]
        assert entry["closeness"] == pytest.approx(r["measure"], rel=1e-9), r["id"]


def test_right_angle_contacts_fold_only_below_closeness_0_2(tmp_path):
    """Two faces opening at exactly a right angle about the edge (0,0,0)-(1,0,0),
    free vertices at height h: closeness h, tier 1 only below 0.2."""
    require_fresh_native_helper()
    pairs = [{"test": [[0, 0, 0], [1, 0, 0], [0.5, h, 0]], "trial": [[1, 0, 0], [0, 0, 0], [0.5, 0, h]],
              "test_normal": [0.0, 0.0, 1.0], "trial_normal": [0.0, 1.0, 0.0], "order_k": 1.0}
             for h in (0.19, 0.21)]
    result = burton_miller_pair_moments(pairs, terms=1, work_dir=tmp_path)
    assert [(round(e["closeness"], 6), e["tier1"]) for e in result["pairs"]] == [(0.19, True), (0.21, False)]
