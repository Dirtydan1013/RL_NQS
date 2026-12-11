import jax.numpy as jnp
import numpy as np

from rlnqs.solvers import ADAM_EPS, adam_init, make_inner_loop, make_lowrank_adam_loop


def quad(theta, A, b):
    return 0.5 * theta @ A @ theta - b @ theta


def test_lowrank_adam_matches_dense_formula_and_reduces_to_adam():
    rng = np.random.default_rng(0)
    n, k, lr = 12, 3, 1e-2
    Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    A = jnp.asarray(Q @ np.diag(np.logspace(0, -4, n)) @ Q.T)
    b = jnp.asarray(rng.normal(size=n))
    U, h = jnp.asarray(Q[:, :k]), jnp.asarray(np.logspace(0, -4, n)[:k])
    th0 = jnp.zeros(n)
    traj, _ = make_lowrank_adam_loop(quad, 1)(th0, adam_init(th0), lr, U, h, A, b)
    g = -np.asarray(b)  # first step: m_hat = g, sqrt(v_hat) = |g|
    dense = np.diag((np.abs(g) + ADAM_EPS) / lr) + np.asarray(U) @ np.diag(np.asarray(h)) @ np.asarray(U).T
    np.testing.assert_allclose(np.asarray(traj[0]), -np.linalg.solve(dense, g), rtol=1e-9)

    plain, _ = make_inner_loop(quad, "adam", 5)(th0, adam_init(th0), lr, A, b)
    tiny, _ = make_lowrank_adam_loop(quad, 5)(th0, adam_init(th0), lr, U, h * 1e-14, A, b)
    np.testing.assert_allclose(np.asarray(tiny), np.asarray(plain), rtol=1e-7)
