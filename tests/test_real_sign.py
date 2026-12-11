"""Real signed-factor ansatz psi = sqrt(q) g: energy estimator, linear fidelity loss, and its gradient."""

import jax
import jax.numpy as jnp
import numpy as np

from rlnqs.model import ModelConfig
from rlnqs.objectives import fidelity_linear_loss, ref_arrays_real
from rlnqs.sampled import SampledSystem


def _setup():
    cfg = ModelConfig(n_sites=8, d_model=16, n_layers=2)
    real, polar = SampledSystem(8, 0.5, cfg, real_sign=True), SampledSystem(8, 0.5, cfg)
    theta = jnp.asarray(real.init(0)) + 0.5 * jax.random.normal(jax.random.PRNGKey(1), (real.n_params,))
    return real, polar, theta


def _exact_energy(real, theta):
    hq, g = real.wave_fn(theta, real.exact["states"])
    psi = jnp.exp(hq) * g
    H = jnp.asarray(real.exact["H"].toarray().real)
    return psi @ (H @ psi) / (psi @ psi)


def test_real_sign_wavefunction_and_energy():
    real, polar, theta = _setup()
    states = real.exact["states"]
    hq, g = (np.asarray(x) for x in real.wave(theta, states))
    hl, phi = (np.asarray(x) for x in polar.wave(theta, states))
    assert np.allclose(hq, hl) and abs(np.exp(2 * hq).sum() - 1) < 1e-10  # q is the network's own distribution
    assert np.allclose(g, np.sqrt(2) * np.cos(phi + np.pi / 4))
    assert (g < 0).any() and (g > 0).any()  # the perturbed state has both signs
    e = float(_exact_energy(real, theta))
    st = real.exact_stats(theta)
    assert abs(st["rel_err"] * abs(real.exact["e0"]) + real.exact["e0"] - e) < 1e-9
    p = np.exp(2 * hq) * g**2
    assert abs(st["neg_w"] - p[g < 0].sum() / p.sum()) < 1e-12
    loc = real.batch(theta, jax.random.PRNGKey(4), 20_000)
    assert abs(loc["E"] - e) < 6 * loc["sem"]
    # The variance estimator is heavy-tailed (configurations with q ~ 1e-8 carry O(1) of it and are never drawn,
    # exactly as for Born sampling of the polar ansatz), so compare with the well-sampled part of the exact sum.
    contrib = np.exp(2 * hq) * (np.asarray(real.eta(theta, states)) - e * g) ** 2 / p.sum()
    seen = np.exp(2 * hq) > 1e-3
    assert 0.9 * contrib[seen].sum() < loc["var"] < 1.1 * contrib.sum()
    # the estimator's ingredient is exact: eta sqrt(q) = H psi on the whole basis
    psi = np.exp(hq) * g
    assert np.abs(np.asarray(real.eta(theta, states)) * np.exp(hq) - real.exact["H"].toarray().real @ psi).max() < 1e-12
    # at initialization (phi ~ 0) the state is the polar ansatz's, with g ~ 1
    g0 = np.asarray(real.wave(jnp.asarray(real.init(0)), states)[1])
    assert np.abs(g0 - 1).max() < 0.2


def test_linear_fidelity_loss_starts_at_one_and_follows_the_energy_gradient():
    real, _, theta = _setup()
    loc = real.batch(theta, jax.random.PRNGKey(5), 20_000)
    ref, dtau = ref_arrays_real(loc), 0.01
    loss = lambda th: fidelity_linear_loss(lambda t: real.wave_fn(t, loc["configs"]), th, ref, dtau)
    assert abs(float(loss(theta)) - 1) < 1e-9
    # d(1 - F)/dtheta at theta_old = dtau dE/dtheta + O(dtau^2)
    v = dtau**2 * loc["var"]
    g_loss = np.asarray(jax.grad(loss)(theta)) * v / (1 + v)
    g_e = np.asarray(jax.grad(lambda th: _exact_energy(real, th))(theta))
    cos = g_loss @ g_e / np.linalg.norm(g_loss) / np.linalg.norm(g_e)
    assert cos > 0.99
    assert abs(np.linalg.norm(g_loss) / (dtau * np.linalg.norm(g_e)) - 1) < 0.1
