"""Unit tests for gdrr (density score, graded penalty, gate, re-ranking) on small synthetic data.
Run from the repository root: python -m pytest -q tests"""
import os, sys
import numpy as np
import pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gdrr import SMRFLOPTICS, graded_penalty, pu_average_precision, choose_lambda, rerank, LAMBDAS


def blob_data(n0=4000, n1=200, seed=0):
    """Dense 'ordinary' blob plus sparse, spread-out positives in 2-D."""
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal(0, 0.5, (n0, 2)), rng.normal(0, 3.0, (n1, 2))])
    y = np.r_[np.zeros(n0), np.ones(n1)].astype(int)
    return X, y, rng


# ---- density score (SMR-FLOPTICS) ----

def test_density_shapes_and_range():
    X, _, _ = blob_data()
    D, U, core = SMRFLOPTICS(core_frac=0.2).fit(X).density(X)
    assert D.shape == U.shape == core.shape == (len(X),)
    assert np.all((D >= 0) & (D <= 1)) and np.all(U >= 0)
    assert core.dtype == bool


def test_density_higher_in_dense_region():
    X, y, _ = blob_data()
    D, _, core = SMRFLOPTICS(core_frac=0.2).fit(X).density(X)
    assert D[y == 0].mean() > D[y == 1].mean()
    assert core[y == 0].mean() > core[y == 1].mean()


def test_core_fraction_close_to_target():
    X, _, _ = blob_data()
    for k in (0.1, 0.2, 0.3):
        _, _, core = SMRFLOPTICS(core_frac=k).fit(X).density(X)
        assert abs(core.mean() - k) < 0.1


def test_density_deterministic_and_uses_no_labels():
    X, _, _ = blob_data()
    a = SMRFLOPTICS(seed=3).fit(X).density(X)[0]
    b = SMRFLOPTICS(seed=3).fit(X).density(X)[0]
    np.testing.assert_array_equal(a, b)


def test_far_test_points_get_low_density():
    X, _, _ = blob_data()
    af = SMRFLOPTICS().fit(X)
    D_far = af.density(np.array([[100.0, 100.0], [-100.0, 50.0]]))[0]
    D_center = af.density(np.array([[0.0, 0.0]]))[0]
    assert D_far.max() < D_center.min()


# ---- graded penalty ----

def test_graded_penalty():
    D = np.array([0.0, 0.5, 0.8, 0.9, 1.0])
    p = graded_penalty(D, 0.2)
    np.testing.assert_allclose(p, [0, 0, 0, 0.5, 1.0])
    assert np.all((p >= 0) & (p <= 1))


# ---- PU average precision ----

def test_pu_average_precision_perfect_and_worst():
    s = np.array([1, 1, 0, 0, 0])
    assert pu_average_precision(s, np.array([5, 4, 3, 2, 1.])) == pytest.approx(1.0)
    assert pu_average_precision(s, np.array([1, 2, 3, 4, 5.])) == pytest.approx((1 / 4 + 2 / 5) / 2)


# ---- gate ----

def test_gate_closed_with_too_few_labels():
    s = np.zeros(100, int); s[0] = 1
    lam, info = choose_lambda(np.random.default_rng(0).random(100), s, np.zeros(100))
    assert lam == 0.0 and info["gate"] == 0


def test_gate_opens_when_demoting_core_helps():
    """Weak scorer + positives outside the core: demoting the core raises PU-AP, so the gate should open."""
    X, y, rng = blob_data()
    s = ((y == 1) & (rng.random(len(y)) < 0.3)).astype(int)
    pen = graded_penalty(SMRFLOPTICS(core_frac=0.2).fit(X).density(X)[0], 0.2)
    z = rng.random(len(y)) + 0.2 * y          # nearly uninformative out-of-fold scores
    lam, info = choose_lambda(z, s, pen, n_boot=300, seed=0)
    assert lam > 0 and info["gate"] == 1 and info["gain_lo"] > 0
    assert lam in LAMBDAS


def test_gate_stays_closed_when_positives_sit_in_core():
    """Elliptic-like case: positives inside the dense core, so demotion lowers PU-AP and the gate stays closed."""
    rng = np.random.default_rng(1)
    X = np.vstack([rng.normal(0, 3.0, (4000, 2)), rng.normal(0, 0.3, (200, 2))])
    y = np.r_[np.zeros(4000), np.ones(200)].astype(int)
    s = ((y == 1) & (rng.random(len(y)) < 0.3)).astype(int)
    pen = graded_penalty(SMRFLOPTICS(core_frac=0.2).fit(X).density(X)[0], 0.2)
    z = rng.random(len(y)) + 0.2 * y
    lam, info = choose_lambda(z, s, pen, n_boot=300, seed=0)
    assert lam == 0.0 and info["gate"] == 0


def test_gate_closed_when_penalty_is_zero():
    rng = np.random.default_rng(2)
    s = (rng.random(500) < 0.05).astype(int)
    lam, _ = choose_lambda(rng.random(500), s, np.zeros(500), n_boot=50)
    assert lam == 0.0


def test_gate_reproducible_with_seed():
    X, y, rng = blob_data()
    s = ((y == 1) & (rng.random(len(y)) < 0.3)).astype(int)
    pen = graded_penalty(SMRFLOPTICS().fit(X).density(X)[0], 0.2)
    z = rng.random(len(y)) + 0.2 * y
    assert choose_lambda(z, s, pen, n_boot=100, seed=5) == choose_lambda(z, s, pen, n_boot=100, seed=5)


# ---- re-ranking ----

def test_rerank_identity_when_closed():
    sc = np.array([0.3, 0.1, 0.9])
    np.testing.assert_array_equal(rerank(sc, np.array([1.0, 0.0, 0.5]), 0.0), sc)
    np.testing.assert_array_equal(rerank(sc, np.zeros(3), 0.5), sc)


def test_rerank_demotes_penalised_and_keeps_order_without_penalty():
    sc = np.array([0.9, 0.8, 0.7, 0.6])
    out = rerank(sc, np.array([1.0, 0.0, 0.0, 0.0]), 1.0)
    assert np.argmin(out) == 0                                # penalised top item moves to the bottom
    assert list(np.argsort(-out[1:])) == [0, 1, 2]           # unpenalised items keep their order


# ---- round 3 (audit M04): achieved coverage, train-only fit, ties ----

def test_graded_penalty_training_coverage_near_target():
    """The share of training points with a non-zero graded penalty should be close to core_frac."""
    X, _, _ = blob_data()
    for k in (0.1, 0.2, 0.3):
        D = SMRFLOPTICS(core_frac=k).fit(X).density(X)[0]
        cov = (graded_penalty(D, k) > 0).mean()
        assert abs(cov - k) < 0.1, (k, cov)


def test_scoring_new_points_does_not_change_the_fitted_model():
    """Density is fitted on training points only: scoring other points afterwards leaves training densities unchanged."""
    X, _, rng = blob_data()
    af = SMRFLOPTICS().fit(X)
    before = af.density(X)[0].copy()
    af.density(rng.normal(5, 1, (500, 2)))
    np.testing.assert_array_equal(before, af.density(X)[0])


def test_identical_points_get_identical_density():
    X, _, _ = blob_data()
    af = SMRFLOPTICS().fit(X)
    D = af.density(np.vstack([X[:3], X[:3]]))[0]
    np.testing.assert_array_equal(D[:3], D[3:])
