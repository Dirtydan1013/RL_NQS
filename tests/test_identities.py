"""Exact checks of the identities the whole project rests on (small system, full basis)."""

import jax
import numpy as np
import pytest

from rlnqs.exact import Exact, Kernel, build_problem, infidelity
from rlnqs.model import ModelConfig
from rlnqs.objectives import make_fidelity_regression_loss, make_pwo_loss, make_qftr_loss
from rlnqs.solvers import cgls


@pytest.fixture(scope="module")
def setup():
    prob = build_problem(n_sites=8, j2=0.5)
    cfg = ModelConfig(n_sites=8, d_model=16, n_layers=2, n_heads=2, phase_init_std=0.5)
    ex = Exact(prob, cfg)
    theta = ex.init(seed=1)
    geo = ex.geometry(theta)
    return prob, ex, theta, geo


def cos(u, v):
    return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))


def test_autoregressive_normalization(setup):
    _, _, _, geo = setup
    assert abs(geo["norm"] - 1.0) < 1e-10
    assert abs(geo["p"].sum() - 1.0) < 1e-10


def test_overparameterized_regime(setup):
    prob, ex, _, _ = setup
    assert ex.n_params > 2 * prob.dim


def test_energy_gradient_matches_autodiff(setup):
    _, ex, theta, geo = setup
    np.testing.assert_allclose(geo["g"], np.asarray(ex.energy_grad(theta)), rtol=1e-7, atol=1e-8)


def test_pwo_first_order_consistency(setup):
    _, ex, theta, geo = setup
    grad = np.asarray(jax.grad(make_pwo_loss(ex, geo, eps=0.1, delta=0.3, normalize="none"))(theta))
    np.testing.assert_allclose(grad, geo["g"], rtol=1e-7, atol=1e-8)


def test_qftr_first_order_consistency(setup):
    _, ex, theta, geo = setup
    grad = np.asarray(jax.grad(make_qftr_loss(ex, geo, beta=3.0))(theta))
    np.testing.assert_allclose(grad, geo["g"], rtol=1e-7, atol=1e-8)


def test_fidelity_regression_gradient_is_scaled_energy_gradient(setup):
    _, ex, theta, geo = setup
    dtau, var = 0.02, geo["var"]
    infid0 = dtau**2 * var / (1 + dtau**2 * var)
    grad = np.asarray(jax.grad(make_fidelity_regression_loss(ex, geo, dtau))(theta)) * infid0
    np.testing.assert_allclose(grad, dtau * geo["g"] / (1 + dtau**2 * var), rtol=1e-7, atol=1e-10)


def test_euler_target_infidelity_is_set_by_energy_variance(setup):
    prob, ex, theta, geo = setup
    psi = ex.psi(theta)
    H = np.asarray(prob.H)
    for dtau in (1e-3, 1e-2, 5e-2):
        chi = psi - dtau * (H @ psi - geo["E"] * psi)
        expect = dtau**2 * geo["var"] / (1 + dtau**2 * geo["var"])
        assert infidelity(chi, psi) == pytest.approx(expect, rel=1e-8)


def test_infidelity_is_variance_of_ratio(setup):
    _, ex, theta, geo = setup
    theta2 = theta + 1e-2 * np.random.default_rng(0).normal(size=theta.shape)
    psi1, psi2 = ex.psi(theta), ex.psi(theta2)
    r = psi2 / psi1
    p = geo["p"]
    mean = np.sum(p * r)
    var_form = np.sum(p * np.abs(r - mean) ** 2) / np.sum(p * np.abs(r) ** 2)
    assert var_form == pytest.approx(infidelity(psi2, psi1), rel=1e-8)


def test_qgt_is_local_infidelity(setup):
    _, ex, theta, geo = setup
    d = np.random.default_rng(1).normal(size=theta.shape)
    X = geo["X"]
    for scale in (1e-3, 1e-4):
        dth = scale * d
        quad = float(np.sum((X @ dth) ** 2))
        assert infidelity(ex.psi(theta + dth), ex.psi(theta)) == pytest.approx(quad, rel=20 * scale)


def test_sr_step_fits_imaginary_time_target(setup):
    _, ex, theta, geo = setup
    ker = Kernel(geo["X"], geo["a"])
    dtau = 1e-3 / np.sqrt(geo["var"])
    loss = make_fidelity_regression_loss(ex, geo, dtau)
    assert float(loss(theta)) == pytest.approx(1.0, rel=1e-6)
    assert float(loss(theta + ker.sr(dtau))) < 1e-2
    assert ker.eta(ker.sr(dtau)) == pytest.approx(1.0, abs=1e-8)


def test_candidates_a_and_b_agree_to_leading_order(setup):
    """QF-TR with beta = 1/dtau and fidelity regression share gradients near theta_old."""
    _, ex, theta, geo = setup
    ker = Kernel(geo["X"], geo["a"])
    dtau = 1e-3 / np.sqrt(geo["var"])
    here = theta + 0.5 * ker.sr(dtau)
    ga = np.asarray(jax.grad(make_qftr_loss(ex, geo, beta=1.0 / dtau))(here))
    gb = np.asarray(jax.grad(make_fidelity_regression_loss(ex, geo, dtau))(here))
    assert cos(ga, gb) > 0.999


def test_cgls_first_iterate_is_gradient_and_converges_towards_sr(setup):
    _, _, _, geo = setup
    ker = Kernel(geo["X"], geo["a"])
    its = cgls(geo["X"], -geo["a"], [1, 8, 64])
    assert cos(its[1], -geo["g"]) == pytest.approx(1.0, abs=1e-10)
    etas = [ker.eta(its[k]) for k in (1, 8, 64)]
    assert etas[0] < etas[1] < etas[2] <= 1.0 + 1e-9


def test_layer_blocks_partition_parameters_and_single_block_is_sr(setup):
    from rlnqs.exact import blockdiag_sr

    _, ex, _, geo = setup
    allidx = np.sort(np.concatenate(ex.blocks))
    np.testing.assert_array_equal(allidx, np.arange(ex.n_params))
    assert len(ex.blocks) > 5
    ker = Kernel(geo["X"], geo["a"])
    lam = 1e-6 * ker.w.max()
    one = blockdiag_sr(geo["X"], geo["a"], [np.arange(ex.n_params)], 1.0, lam)
    np.testing.assert_allclose(one, ker.sr(1.0, 1e-6), rtol=1e-5, atol=1e-8)
    assert ker.eta(blockdiag_sr(geo["X"], geo["a"], ex.blocks, 1.0, lam)) < ker.eta(one)


def test_fixed_scale_regression_matches_free_scale_near_theta_old(setup):
    """With full-basis expectations the two forms agree to leading order (same gradient direction, both start at 1)."""
    from rlnqs.objectives import fidelity_regression_loss, ref_arrays

    _, ex, theta, geo = setup
    ref = ref_arrays(geo)
    dtau = 1e-3 / np.sqrt(geo["var"])
    free = lambda th: fidelity_regression_loss(ex.wave, th, ref, dtau)
    fixed = lambda th: fidelity_regression_loss(ex.wave, th, ref, dtau, True)
    assert float(fixed(theta)) == pytest.approx(1.0, rel=1e-3)
    assert cos(np.asarray(jax.grad(free)(theta)), np.asarray(jax.grad(fixed)(theta))) > 0.9999
    here = theta + Kernel(geo["X"], geo["a"]).sr(dtau)
    assert float(fixed(here)) < 1e-2
