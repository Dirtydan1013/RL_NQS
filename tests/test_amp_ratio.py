"""Two-step-size fidelity target: scalar/pair consistency, normalization, first-order energy descent."""

import jax
import jax.numpy as jnp
import numpy as np

from rlnqs.model import ModelConfig
from rlnqs.objectives import fidelity_regression_loss, ref_arrays
from rlnqs.sampled import SampledSystem


def _setup():
    sys_ = SampledSystem(8, 0.5, ModelConfig(n_sites=8, d_model=16, n_layers=2))
    theta = jnp.asarray(sys_.init(0)) + 0.3 * jax.random.normal(jax.random.PRNGKey(1), (sys_.n_params,))
    loc = sys_.batch(theta, jax.random.PRNGKey(2), 512)
    loss = lambda th, dt: fidelity_regression_loss(lambda t: sys_.wave_fn(t, loc["configs"]), th, ref_arrays(loc), dt)
    return sys_, theta, loc, loss


def test_scalar_equals_equal_pair_and_starts_at_one():
    _, theta, _, loss = _setup()
    other = theta + 1e-2 * jax.random.normal(jax.random.PRNGKey(3), theta.shape)
    assert np.isclose(float(loss(other, 0.03)), float(loss(other, jnp.asarray([0.03, 0.03]))), rtol=1e-10)
    for dt in ([0.03, 0.003], [0.003, 0.03], [0.03, 0.0]):
        assert np.isclose(float(loss(theta, jnp.asarray(dt))), 1.0, rtol=1e-8)


def test_gradient_is_channel_weighted_energy_gradient():
    """At theta_old the loss gradient is 2 (dtau_a X_R^T a_R + dtau_p X_I^T a_I) / infid0, so each channel alone descends."""
    sys_, theta, loc, loss = _setup()
    geo = sys_.geometry(theta, loc)
    m = loc["configs"].shape[0]
    g_amp, g_phase = geo["X"][:m].T @ geo["a"][:m], geo["X"][m:].T @ geo["a"][m:]
    for dt in ([0.02, 0.002], [0.0, 0.02], [0.02, 0.0]):
        g = np.asarray(jax.grad(loss)(theta, jnp.asarray(dt)))
        ref = dt[0] * g_amp + dt[1] * g_phase
        cos = g @ ref / (np.linalg.norm(g) * np.linalg.norm(ref))
        assert cos > 0.999, (dt, cos)
