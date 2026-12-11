"""Translation-projected wavefunction psi_sym(s) = sum_r chi^r psi(T^r s)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rlnqs.model import ModelConfig
from rlnqs.sampled import SampledSystem

N = 8
CFG = ModelConfig(n_sites=N, d_model=8, n_layers=1)


def full(sys_, theta):
    hl, phi = sys_.wave(theta, sys_.exact["states"])
    return np.exp(np.asarray(hl) + 1j * np.asarray(phi))


def theta_with_phase(sys_, seed=0):
    # the default phase head is ~0; give it weight so the projection is tested on a genuinely complex psi
    prm = sys_.unravel(sys_.init(seed))
    prm["phase"]["w"] = prm["phase"]["w"] * 300.0
    return jax.flatten_util.ravel_pytree(prm)[0]


@pytest.mark.parametrize("chi", [1, -1])
def test_two_translations_is_the_plain_sum(chi):
    plain = SampledSystem(N, 0.7, CFG)
    sym = SampledSystem(N, 0.7, CFG, trans_sym=chi, trans_n=2)
    theta = theta_with_phase(plain)
    psi = full(plain, theta)
    states = np.asarray(plain.exact["states"])
    shifted = np.asarray(plain.hilbert.states_to_numbers(np.ascontiguousarray(np.roll(states, 1, axis=1))))
    np.testing.assert_allclose(full(sym, theta), psi + chi * psi[shifted], rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("chi", [1, -1])
def test_full_group_gives_a_translation_eigenstate(chi):
    sym = SampledSystem(N, 0.7, CFG, trans_sym=chi, trans_n=N)
    theta = theta_with_phase(sym)
    psi = full(sym, theta)
    np.testing.assert_allclose(psi[sym.exact["perm_t"]], chi * psi, rtol=1e-8, atol=1e-11)
    st = sym.exact_stats(theta)
    assert abs(st["trans"] - chi) < 1e-8


def test_importance_weights_reproduce_the_exact_energy():
    sym = SampledSystem(N, 0.7, CFG, trans_sym=-1, trans_n=2)
    theta = theta_with_phase(sym, seed=1)
    psi = full(sym, theta)
    e_exact = np.vdot(psi, sym.exact["H"] @ psi).real / np.vdot(psi, psi).real
    loc = sym.batch(theta, jax.random.PRNGKey(3), 8192)
    assert abs(loc["p"].sum() - 1.0) < 1e-12
    assert loc["p"].max() * 8192 <= 4.0 * 1.5  # |psi_sym|^2 / q <= G^2, up to the self-normalization
    assert abs(loc["E"] - e_exact) < 5.0 * loc["sem"] + 1e-9
    # the batch follows the mixture: empirical frequencies against (1/2) [p(s) + p(Ts)]
    plain = SampledSystem(N, 0.7, CFG)
    p = np.abs(full(plain, theta)) ** 2
    q = 0.5 * (p + p[np.asarray(plain.hilbert.states_to_numbers(np.ascontiguousarray(np.roll(np.asarray(plain.exact["states"]), 1, axis=1))))])
    counts = np.bincount(np.asarray(plain.hilbert.states_to_numbers(np.ascontiguousarray(np.asarray(loc["configs"])))), minlength=len(q))
    assert np.abs(counts / 8192 - q).max() < 5.0 * np.sqrt(q.max() / 8192)
