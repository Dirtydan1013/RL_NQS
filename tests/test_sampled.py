"""The sampled pipeline must agree with exact full-basis results on a small system."""

import jax
import numpy as np
import pytest

from rlnqs.exact import Exact, build_problem
from rlnqs.model import ModelConfig
from rlnqs.sampled import SampledSystem, cgls_matfree, randomized_topk
from rlnqs.solvers import cgls


@pytest.fixture(scope="module")
def setup():
    cfg = ModelConfig(n_sites=8, d_model=16, n_layers=2, n_heads=2, phase_init_std=0.5)
    sys_ = SampledSystem(8, 0.5, cfg)
    ex = Exact(build_problem(8, 0.5), cfg)
    theta = sys_.init(seed=1)
    loc = sys_.batch(theta, jax.random.PRNGKey(0), 512)
    return sys_, ex, theta, loc, sys_.geometry(theta, loc)


def test_samples_follow_born_distribution(setup):
    sys_, ex, theta, _, _ = setup
    s = np.asarray(sys_.sample(theta, jax.random.PRNGKey(3), 20000))
    assert np.all(s.sum(axis=1) == 0)
    states = np.asarray(ex.problem.states)
    index = {tuple(row): i for i, row in enumerate(states)}
    counts = np.bincount([index[tuple(row)] for row in s], minlength=len(states))
    p = ex.local(theta)["p"]
    z = (counts - 20000 * p) / np.sqrt(20000 * p * (1 - p) + 1e-12)
    assert np.abs(z).max() < 5.0


def test_local_energy_matches_dense_hamiltonian(setup):
    sys_, ex, theta, _, _ = setup
    exact = ex.local(theta)
    e = np.asarray(sys_.eloc(theta, ex.problem.states))
    np.testing.assert_allclose(e - exact["E"], exact["A"], rtol=1e-7, atol=1e-8)
    assert sys_.exact["e0"] == pytest.approx(ex.problem.e0, rel=1e-10)


def test_batch_energy_is_consistent_with_exact(setup):
    _, ex, theta, loc, _ = setup
    assert abs(loc["E"] - ex.local(theta)["E"]) < 5 * loc["sem"]


def test_matrix_free_products_match_explicit_matrix(setup):
    sys_, _, theta, loc, geo = setup
    rng = np.random.default_rng(0)
    v, u = rng.normal(size=sys_.n_params), rng.normal(size=geo["X"].shape[0])
    w = loc["p"]
    np.testing.assert_allclose(np.asarray(sys_.x_matvec(theta, loc["configs"], w, v)), geo["X"] @ v, rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(np.asarray(sys_.x_rmatvec(theta, loc["configs"], w, u)), geo["X"].T @ u, rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(2 * np.asarray(sys_.x_rmatvec(theta, loc["configs"], w, geo["a"])), geo["g"], rtol=1e-7, atol=1e-9)


def test_matrix_free_cg_matches_explicit_cg(setup):
    sys_, _, theta, loc, geo = setup
    mv = lambda v: sys_.x_matvec(theta, loc["configs"], loc["p"], v)
    rmv = lambda u: sys_.x_rmatvec(theta, loc["configs"], loc["p"], u)
    x = np.asarray(cgls_matfree(mv, rmv, -geo["a"], 6))
    ref = cgls(geo["X"], -geo["a"], [6])[6]
    np.testing.assert_allclose(x, ref, rtol=1e-5, atol=1e-8)


def test_randomized_topk_recovers_leading_eigenpairs(setup):
    sys_, _, theta, loc, geo = setup
    mv = lambda v: sys_.x_matvec(theta, loc["configs"], loc["p"], v)
    rmv = lambda u: sys_.x_rmatvec(theta, loc["configs"], loc["p"], u)
    k = 8
    V, lam, n_prod = randomized_topk(mv, rmv, geo["X"].shape[0], k, jax.random.PRNGKey(1), oversample=8, power_iters=2)
    V, lam = np.asarray(V), np.asarray(lam)
    w = np.sort(np.linalg.eigvalsh(geo["X"] @ geo["X"].T))[::-1]
    np.testing.assert_allclose(lam[:4], w[:4], rtol=0.02)
    np.testing.assert_allclose(V.T @ V, np.eye(k), atol=1e-8)
    quad = np.sum((geo["X"] @ V) ** 2, axis=0)  # Rayleigh quotients of the returned directions
    np.testing.assert_allclose(quad, lam, rtol=1e-6)
    assert n_prod == (k + 8) * 6


def test_tempered_proposal_is_normalized_and_weights_are_exact(setup):
    sys_, ex, theta, _, _ = setup
    lq = np.asarray(sys_.log_q(theta, ex.problem.states, 2.0))
    assert np.exp(lq).sum() == pytest.approx(1.0, abs=1e-10)
    np.testing.assert_allclose(np.asarray(sys_.log_q(theta, ex.problem.states, 1.0)), np.log(ex.local(theta)["p"]), rtol=1e-9, atol=1e-9)
    s = np.asarray(sys_.sample(theta, jax.random.PRNGKey(5), 20000, 2.0))
    states = np.asarray(ex.problem.states)
    index = {tuple(row): i for i, row in enumerate(states)}
    counts = np.bincount([index[tuple(row)] for row in s], minlength=len(states))
    q = np.exp(lq)
    z = (counts - 20000 * q) / np.sqrt(20000 * q * (1 - q) + 1e-12)
    assert np.abs(z).max() < 5.0


def test_importance_weighted_estimators_match_exact(setup):
    """With many tempered samples the weighted energy, gradient and matrix-free products reproduce the exact ones."""
    sys_, ex, theta, _, _ = setup
    loc = sys_.batch(theta, jax.random.PRNGKey(7), 40000, 2.0)
    exact = ex.geometry(theta)
    assert loc["p"].sum() == pytest.approx(1.0)
    assert 1000 < loc["ess"] < 40000
    assert abs(loc["E"] - exact["E"]) < 5 * loc["sem"]
    assert loc["var"] == pytest.approx(exact["var"], rel=0.1)
    g = 2 * np.asarray(sys_.x_rmatvec(theta, loc["configs"], loc["p"], sys_.a_vector(loc)))
    cos = g @ exact["g"] / np.linalg.norm(g) / np.linalg.norm(exact["g"])
    assert cos > 0.98
    small = sys_.batch(theta, jax.random.PRNGKey(8), 256, 2.0)
    geo = sys_.geometry(theta, small)
    rng = np.random.default_rng(1)
    v, u = rng.normal(size=sys_.n_params), rng.normal(size=geo["X"].shape[0])
    np.testing.assert_allclose(np.asarray(sys_.x_matvec(theta, small["configs"], small["p"], v)), geo["X"] @ v, rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(np.asarray(sys_.x_rmatvec(theta, small["configs"], small["p"], u)), geo["X"].T @ u, rtol=1e-7, atol=1e-9)


def test_blurred_sampling_weights_and_distribution(setup):
    """Blurred batch follows r = (1-q) p + q sum_x K(x'|x) p(x) and the weights are exactly p / r."""
    sys_, ex, theta, _, _ = setup
    q = 0.5
    states = np.asarray(ex.problem.states)
    p = ex.local(theta)["p"]
    H = np.asarray(ex.problem.H)
    adj = (np.abs(H) > 0) & ~np.eye(len(p), dtype=bool)
    K = adj / adj.sum(axis=0, keepdims=True)  # K[x', x] = 1 / N_conn(x)
    r = (1 - q) * p + q * K @ p
    assert r.sum() == pytest.approx(1.0)
    e, ratio = sys_.eloc_blur(theta, ex.problem.states)
    np.testing.assert_allclose(1.0 / ((1 - q) + q * np.asarray(ratio)), p / r, rtol=1e-8)
    np.testing.assert_allclose(np.asarray(e), np.asarray(sys_.eloc(theta, ex.problem.states)), rtol=1e-10, atol=1e-10)
    loc = sys_.batch(theta, jax.random.PRNGKey(11), 20000, blur_q=q)
    index = {tuple(row): i for i, row in enumerate(states)}
    counts = np.bincount([index[tuple(row)] for row in np.asarray(loc["configs"])], minlength=len(states))
    z = (counts - 20000 * r) / np.sqrt(20000 * r * (1 - r) + 1e-12)
    assert np.abs(z).max() < 5.0
    assert loc["ess"] >= (1 - q) * 20000 * 0.98
    exact = ex.local(theta)
    assert abs(loc["E"] - exact["E"]) < 5 * loc["sem"]
    assert loc["var"] == pytest.approx(exact["var"], rel=0.1)
