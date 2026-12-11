import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from rlnqs.exact import Kernel
from rlnqs.solvers import make_muon_loop, muon_init, newton_schulz


def test_newton_schulz_is_near_polar_factor():
    rng = np.random.default_rng(0)
    for shape in [(32, 32), (32, 64), (64, 32)]:
        g = jnp.asarray(rng.normal(size=shape) * np.logspace(0, -3, shape[1])[None, :])
        o = np.asarray(newton_schulz(g))
        sv = np.linalg.svd(o, compute_uv=False)
        assert sv.max() < 1.3 and np.median(sv) > 0.6  # the reference iteration only gets the values into a band around 1
        u, _, vt = np.linalg.svd(np.asarray(g), full_matrices=False)
        assert np.sum(o * (u @ vt)) / np.sqrt(np.sum(o**2) * min(shape)) > 0.9  # aligned with the exact polar factor


def test_split_channels_add_up_and_small_channel_gets_equal_weight():
    rng = np.random.default_rng(1)
    A, Bm = jnp.asarray(rng.normal(size=(8, 8))), jnp.asarray(rng.normal(size=(8, 8)))
    la = lambda th: jnp.sum(A * th[:64].reshape(8, 8))
    lb = lambda th: 1e-4 * jnp.sum(Bm * th[:64].reshape(8, 8))  # a channel with a tiny gradient
    theta = jnp.zeros(70)
    mats = [(0, (8, 8))]
    tr1, _ = make_muon_loop((la, lb), 1, mats)(theta, muon_init(theta, 2), 1.0)
    step = -np.asarray(tr1[0][:64]).reshape(8, 8)
    oa, ob = np.asarray(newton_schulz(A)), np.asarray(newton_schulz(Bm))
    np.testing.assert_allclose(step, 0.2 * np.sqrt(8) * (oa + ob) / np.sqrt(2), atol=2e-3)  # the 1e-7 in the normalization shifts the tiny channel slightly
    # the remaining parameters got no gradient and must not move
    assert np.all(np.asarray(tr1[0][64:]) == 0.0)


def test_half_step_has_sr_length_and_lies_between_gradient_and_sr():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(40, 200)) * np.logspace(0, -2, 40)[:, None]
    a = rng.normal(size=40)
    ker = Kernel(X, a)
    d_sr, d_half, d_gd = ker.sr(0.1), ker.half(0.1), -X.T @ a
    np.testing.assert_allclose(np.linalg.norm(X @ d_half), np.linalg.norm(X @ d_sr), rtol=1e-8)
    cos = lambda u, v: float(u @ v / np.linalg.norm(u) / np.linalg.norm(v))
    assert cos(d_half, d_sr) > cos(d_gd, d_sr) and cos(d_half, d_gd) > cos(d_sr, d_gd)
    assert ker.eta(d_half) > ker.eta(d_gd)
