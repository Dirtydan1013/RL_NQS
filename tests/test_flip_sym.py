"""Spin-flip-even wrapper: symmetric, normalized, and sampled from its own Born distribution."""

import jax
import jax.numpy as jnp
import numpy as np

from rlnqs.model import ModelConfig
from rlnqs.sampled import SampledSystem


def test_flip_sym_wavefunction_and_sampler():
    cfg = ModelConfig(n_sites=8, d_model=16, n_layers=2)
    sym, raw = SampledSystem(8, 0.5, cfg, flip_sym=True), SampledSystem(8, 0.5, cfg)
    theta = jnp.asarray(sym.init(0)) + 0.5 * jax.random.normal(jax.random.PRNGKey(1), (sym.n_params,))
    states, perm = sym.exact["states"], sym.exact["perm_z"]
    hl, phi = (np.asarray(x) for x in sym.wave(theta, states))
    hl_raw = np.asarray(raw.wave(theta, states)[0])
    p, p_raw = np.exp(2 * hl), np.exp(2 * hl_raw)
    assert abs(p_raw.sum() - 1) < 1e-10 and abs(p.sum() - 1) < 1e-10
    assert np.abs(p_raw - p_raw[perm]).max() > 1e-3  # the raw state does break the symmetry
    assert np.allclose(p, 0.5 * (p_raw + p_raw[perm]), atol=1e-12)
    assert np.allclose(hl, hl[perm]) and np.allclose(phi, phi[perm])
    st = sym.exact_stats(theta)
    assert st["max_mz"] < 1e-10 and abs(st["flip_amp"] - 1) < 1e-10
    # sampler: empirical frequencies match p
    n = 200_000
    s = np.asarray(sym.sample(theta, jax.random.PRNGKey(3), n))
    idx = np.asarray(sym.hilbert.states_to_numbers(s))
    freq = np.bincount(idx, minlength=p.size) / n
    assert np.abs(freq - p).max() < 5 * np.sqrt(p.max() / n)
    # local energies of the symmetric state reproduce its exact energy
    loc = sym.batch(theta, jax.random.PRNGKey(4), 20_000)
    psi = np.exp(hl + 1j * phi)
    e = np.vdot(psi, sym.exact["H"] @ psi).real
    assert abs(loc["E"] - e) < 6 * loc["sem"]
