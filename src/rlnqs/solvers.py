"""Inner solvers: first-order loops on a frozen objective, and Krylov (CGLS) on the linearized problem."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

B1, B2, ADAM_EPS = 0.9, 0.999, 1e-8


def adam_init(theta):
    return (jnp.zeros_like(theta), jnp.zeros_like(theta), jnp.zeros((), jnp.float64))


def make_inner_loop(loss, opt: str, n_steps: int):
    """Compile  run(theta0, state, lr, *loss_args) -> (trajectory (n_steps, P), state).

    `loss(theta, *loss_args)` is minimized with Adam or plain gradient descent for n_steps.
    `state` is the Adam state (m, v, t); pass adam_init(theta) for a fresh inner loop, or
    carry it across outer iterations to keep momentum.
    """
    grad = jax.grad(loss)

    def run(theta0, state, lr, *loss_args):
        def body(carry, _):
            theta, (m, v, t) = carry
            g = grad(theta, *loss_args)
            if opt == "adam":
                t = t + 1.0
                m = B1 * m + (1.0 - B1) * g
                v = B2 * v + (1.0 - B2) * g * g
                step = (m / (1.0 - B1**t)) / (jnp.sqrt(v / (1.0 - B2**t)) + ADAM_EPS)
            else:
                step = g
            theta = theta - lr * step
            return (theta, (m, v, t)), theta

        (_, state), traj = jax.lax.scan(body, (theta0, state), None, length=n_steps)
        return traj, state

    return jax.jit(run)


NS_COEF = (3.4445, -4.7750, 2.0315)  # quintic Newton-Schulz of the Muon reference implementation


def newton_schulz(g, steps: int = 5):
    """Approximate polar factor U V^T of g = U S V^T: every singular value is pushed to about 1."""
    a, b, c = NS_COEF
    tall = g.shape[0] > g.shape[1]
    x = g.T if tall else g
    x = x / (jnp.linalg.norm(x) + 1e-7)
    for _ in range(steps):
        k = x @ x.T
        x = a * x + (b * k + c * k @ k) @ x
    return x.T if tall else x


def muon_init(theta, n_channels: int = 1):
    z = jnp.zeros_like(theta)
    return (jnp.zeros((n_channels,) + theta.shape), z, z, jnp.zeros((), jnp.float64))


def make_muon_loop(losses, n_steps: int, matrices, beta: float = 0.95, rms: float = 0.2):
    """Muon on the hidden weight matrices, Adam on everything else.

    losses: functions whose gradients add up to the gradient of the objective.  With one function this is plain Muon:
    the Nesterov momentum of each matrix is replaced by its polar factor.  With several ("channels") each channel
    keeps its own momentum and is orthogonalized on its own before the results are added (divided by sqrt(#channels)),
    so a channel with a small gradient moves the shared matrices as much as one with a large gradient.
    matrices: [(start, (rows, cols))] slices of the flat parameter vector.  The orthogonalized update is scaled by
    rms * sqrt(max(rows, cols)), which makes the root-mean-square entry `rms`, to share the learning rate with Adam.

    Compile  run(theta0, state, lr, *loss_args) -> (trajectory, state),  state = muon_init(theta, len(losses)).
    """
    grads = [jax.grad(f) for f in losses]

    def run(theta0, state, lr, *loss_args):
        def body(carry, _):
            theta, (mom, m, v, t) = carry
            gs = jnp.stack([g(theta, *loss_args) for g in grads])
            g = gs.sum(0)
            t = t + 1.0
            m = B1 * m + (1.0 - B1) * g
            v = B2 * v + (1.0 - B2) * g * g
            step = (m / (1.0 - B1**t)) / (jnp.sqrt(v / (1.0 - B2**t)) + ADAM_EPS)
            mom = beta * mom + (1.0 - beta) * gs
            u = (1.0 - beta) * gs + beta * mom  # Nesterov
            for start, shape in matrices:
                sl = slice(start, start + shape[0] * shape[1])
                o = sum(newton_schulz(u[c, sl].reshape(shape)) for c in range(len(grads))) / jnp.sqrt(len(grads))
                step = step.at[sl].set(rms * jnp.sqrt(max(shape)) * o.ravel())
            theta = theta - lr * step
            return (theta, (mom, m, v, t)), theta

        (_, state), traj = jax.lax.scan(body, (theta0, state), None, length=n_steps)
        return traj, state

    return jax.jit(run)


def cgls(X: np.ndarray, b: np.ndarray, record: list[int]) -> dict[int, np.ndarray]:
    """CGLS iterates for min_x |X x - b|^2 from x = 0 (converges to the min-norm solution).

    Each iteration needs one X v (JVP) and one X^T u (VJP), so it is matrix-free in practice.
    """
    x = np.zeros(X.shape[1])
    r = b.copy()
    s = X.T @ r
    p = s.copy()
    gamma = s @ s
    out = {}
    for k in range(1, max(record) + 1):
        q = X @ p
        qq = q @ q
        if qq == 0.0 or gamma == 0.0:
            out.update({j: x.copy() for j in record if j >= k})
            break
        alpha = gamma / qq
        x = x + alpha * p
        r = r - alpha * q
        s = X.T @ r
        gamma_new = s @ s
        p = s + (gamma_new / gamma) * p
        gamma = gamma_new
        if k in record:
            out[k] = x.copy()
    return out


def make_lowrank_adam_loop(loss, n_steps: int):
    """Adam with a low-rank curvature term:  dtheta = -(D / lr + U diag(h) U^T)^-1 m_hat.

    D = sqrt(v_hat) + eps is Adam's diagonal, U (P, k) has orthonormal columns spanning the
    stiffest directions of the inner objective and h (k,) their curvatures.  In span(U) the
    step is Newton-like; in the complement it is the usual Adam step of size lr.  Applied
    with the Woodbury identity, so only a k x k system is solved per step.

    Compile  run(theta0, state, lr, U, h, *loss_args) -> (trajectory, state).
    """
    grad = jax.grad(loss)

    def run(theta0, state, lr, U, h, *loss_args):
        def body(carry, _):
            theta, (m, v, t) = carry
            g = grad(theta, *loss_args)
            t = t + 1.0
            m = B1 * m + (1.0 - B1) * g
            v = B2 * v + (1.0 - B2) * g * g
            m_hat = m / (1.0 - B1**t)
            d_inv = lr / (jnp.sqrt(v / (1.0 - B2**t)) + ADAM_EPS)
            base = d_inv * m_hat
            small = jnp.diag(1.0 / h) + U.T @ (d_inv[:, None] * U)
            step = base - d_inv * (U @ jnp.linalg.solve(small, U.T @ base))
            theta = theta - step
            return (theta, (m, v, t)), theta

        (_, state), traj = jax.lax.scan(body, (theta0, state), None, length=n_steps)
        return traj, state

    return jax.jit(run)
