"""Golden near-field pair vectors (docs/near-field-moments.md, section 5).

Checks the file's own consistency (schema, derived moments, classification,
recorded independent checks) and recomputes the static and first higher
moments of the separated pairs with this test's own Gauss rule, which pins the
schema's component order, signs and normalisation independently of the
engines that produced and consume the vectors. NumPy only; no native helper.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pytest

FIXTURES = Path(__file__).parent / "fixtures"
GOLDEN = FIXTURES / "near_field_golden_pairs.json"
README = FIXTURES / "near_field_golden_pairs.README.md"
KINDS = {"regular", "coincident", "edge_adjacent", "vertex_adjacent"}


@pytest.fixture(scope="module")
def golden():
    return json.loads(GOLDEN.read_text())


def test_hash_matches_readme():
    recorded = re.search(r"sha256 `([0-9a-f]{64})`", README.read_text())
    assert recorded is not None
    assert hashlib.sha256(GOLDEN.read_bytes()).hexdigest() == recorded.group(1)


def test_schema_and_derived_moments(golden):
    assert golden["schema"] == "near-correction-static-golden"
    assert golden["values_per_term"] == 25
    terms = golden["terms"]
    assert len(golden["pairs"]) >= 180
    for record in golden["pairs"]:
        assert record["kind"] in KINDS
        m = np.asarray(record["moments"], float).reshape(terms, 25)
        g = m[:, 12:21].reshape(terms, 3, 3)
        np.testing.assert_allclose(m[:, 21:24], g.sum(axis=2), rtol=1e-12, atol=1e-300)
        np.testing.assert_allclose(m[:, 24], g.sum(axis=(1, 2)), rtol=1e-12, atol=1e-300)
        # beta_1 = 0 about k0 = 0: the r^(n-3) moments of n = 1 are recorded as zero.
        assert not np.any(m[1, :12])


def test_classification(golden):
    c = golden["classification"]
    assert (c["separation"], c["singular_closeness"], c["tier1_separation"], c["tier1_closeness"],
            c["band_tensor_split"]) == (0.5, 0.3, 0.1, 0.15, 0.25)
    for record in golden["pairs"]:
        measure, tier, order = record["measure"], record["tier"], record["rule_order"]
        if record["kind"] == "regular":
            assert measure < c["separation"]
            assert tier == (1 if measure < c["tier1_separation"] else 2)
            assert order == (0 if tier == 1 else 16 if measure < c["band_tensor_split"] else 8)
        else:
            assert measure < c["singular_closeness"]
            assert tier == (1 if measure < c["tier1_closeness"] else 2)
            assert order == (0 if tier == 1 else 12)


def test_recorded_checks(golden):
    """Where the independent fixed rule converged, it agrees with the reference."""
    checked = [r for r in golden["pairs"] if r["check"]["method"] != "none" and r["check"]["rule_agreement"] < 1e-9]
    assert len(checked) >= 40
    for record in checked:
        assert record["check"]["reference_difference"] < 1e-8, record["id"]


def test_known_gaps_are_band_only(golden):
    """Tier 1 meets its gate; the flag marks exactly the band pairs that miss theirs."""
    for record in golden["pairs"]:
        gate = 1e-6 if record["tier"] == 1 else 1e-4
        assert record["exceeds_tier_gate"] == (record["production_static_difference"] > gate), record["id"]
    gaps = [r for r in golden["pairs"] if r["exceeds_tier_gate"]]
    assert all(r["tier"] == 2 for r in gaps)
    assert len(gaps) <= 15


def _unit_normal(tri):
    tri = np.asarray(tri, float)
    n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
    return n / np.linalg.norm(n)


def test_normals(golden):
    """Normals follow the vertex order, except an image trial face's (reflected)."""
    for record in golden["pairs"]:
        np.testing.assert_allclose(record["test_normal"], _unit_normal(record["test"]), atol=1e-12)
        sign = -1.0 if record["image"] and np.prod(record["transform_signs"]) < 0 else 1.0
        np.testing.assert_allclose(record["trial_normal"], sign * _unit_normal(record["trial"]), atol=1e-12)


def _triangle_rule(order):
    """Collapsed (conical) Gauss rule on the reference triangle, weights summing to 1/2."""
    x, w = np.polynomial.legendre.leggauss(order)
    x, w = (x + 1) / 2, w / 2
    u, v = np.meshgrid(x, x, indexing="ij")
    wu, wv = np.meshgrid(w, w, indexing="ij")
    xi, eta = u.ravel(), ((1 - u) * v).ravel()
    return np.column_stack([xi, eta]), (wu * wv * (1 - u)).ravel()


def _moments(test, trial, nx, ny, terms, order=24):
    """The schema's 21 stored values per term, by brute-force Gauss on both faces."""
    points, weights = _triangle_rule(order)
    bases = np.column_stack([1 - points[:, 0] - points[:, 1], points[:, 0], points[:, 1]])

    def physical(tri):
        tri = np.asarray(tri, float)
        area2 = np.linalg.norm(np.cross(tri[1] - tri[0], tri[2] - tri[0]))
        return bases @ tri, weights * area2

    x, wx = physical(test)
    y, wy = physical(trial)
    delta = y[None, :, :] - x[:, None, :]
    r = np.linalg.norm(delta, axis=2)
    w = wx[:, None] * wy[None, :] / (4 * np.pi)
    proj_d = delta @ np.asarray(ny, float)
    proj_k = -(delta @ np.asarray(nx, float))
    out = np.zeros((terms, 21))
    for n in range(terms):
        kernel_g = w * r ** (n - 1)
        kernel_r3 = w * r ** (n - 3)
        mg = bases.T @ kernel_g @ bases
        out[n, 12:21] = mg.ravel()
        if n != 1:
            out[n, 0:9] = (bases.T @ (kernel_r3 * proj_d) @ bases).ravel()
            out[n, 9:12] = bases.T @ (kernel_r3 * proj_k).sum(axis=1)
    return out


def test_separated_pairs_recomputed(golden):
    """Separated pairs with s >= 0.25: Gauss 24 converges far below the gate."""
    terms = 4
    pairs = [r for r in golden["pairs"] if r["kind"] == "regular" and r["measure"] >= 0.25]
    assert len(pairs) >= 10
    for record in pairs:
        mine = _moments(record["test"], record["trial"], record["test_normal"], record["trial_normal"], terms)
        theirs = np.asarray(record["moments"], float).reshape(golden["terms"], 25)[:terms, :21]
        diameter = max(
            np.linalg.norm(np.asarray(tri[i], float) - np.asarray(tri[(i + 1) % 3], float))
            for tri in (record["test"], record["trial"]) for i in range(3)
        )
        for n in range(terms):
            scale = np.linalg.norm(theirs[n, 12:21])
            assert np.linalg.norm(mine[n, 12:21] - theirs[n, 12:21]) <= 1e-8 * scale, (record["id"], n)
            d_scale = max(np.linalg.norm(theirs[n, :12]), scale / diameter)
            assert np.linalg.norm(mine[n, :12] - theirs[n, :12]) <= 1e-8 * d_scale, (record["id"], n)


def test_polynomial_terms_of_every_pair(golden):
    """Terms whose integrands are polynomials (r^(n-1) for odd n, r^(n-3) for odd
    n >= 3) are integrated exactly by Gauss 10 on each face, so every record,
    touching and image pairs included, pins the layout, signs and normalisation."""
    for record in golden["pairs"]:
        # Touching faces share quadrature points (r = 0): the singular terms,
        # unused here, come out infinite.
        with np.errstate(divide="ignore", invalid="ignore"):
            mine = _moments(record["test"], record["trial"], record["test_normal"], record["trial_normal"], 6, order=10)
        theirs = np.asarray(record["moments"], float).reshape(golden["terms"], 25)[:6, :21]
        for n in (1, 3, 5):
            scale = np.linalg.norm(theirs[n, 12:21])
            assert np.linalg.norm(mine[n, 12:21] - theirs[n, 12:21]) <= 1e-9 * scale, (record["id"], n)
        for n in (3, 5):
            scale = max(np.linalg.norm(theirs[n, :12]), 1e-300)
            assert np.linalg.norm(mine[n, :12] - theirs[n, :12]) <= 1e-9 * max(scale, np.linalg.norm(theirs[n, 12:21])), (record["id"], n)
