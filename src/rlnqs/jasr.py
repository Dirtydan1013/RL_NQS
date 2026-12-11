"""Port of JaQMC's robust SR / SPRING / MARCH update (jaqmc/optimizer/sr/jasr.py) to the exact setting.

Follows `scale_by_fisher_inverse.update_fn` and the `max_norm="fixed"` constrained-norm stage of
`robust_sr` step by step.  The only change is that sample averages become p-weighted sums:
the score matrix is our X (centered, sqrt(p)-weighted, real and imaginary rows stacked), whose
null vectors are sqrt(p) per block instead of the uniform vector.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

EPS = 1e-8


@dataclass
class JasrConfig:
    learning_rate: float = 1e-2  # with max_norm="fixed": the Euclidean norm of every update
    damping: float = 1e-3
    max_cond_num: float | None = 1e7
    robust_gamma: str | None = "sqrt"  # None = standard damped SR (gamma = 1 / damping)
    spring_mu: float | None = 0.9
    march_beta: float | None = 0.995
    march_mode: str = "var"  # 'var' | 'diff'


def jasr_init(n_params: int) -> dict:
    return {"prev_delta": np.zeros(n_params), "acc_var": np.ones(n_params)}


def jasr_step(X: np.ndarray, grad: np.ndarray, p: np.ndarray, state: dict, cfg: JasrConfig):
    """One update.  Returns (parameter step, new state)."""
    prev_delta, acc_var = state["prev_delta"], state["acc_var"]
    momentum = cfg.spring_mu * prev_delta if cfg.spring_mu is not None else np.zeros_like(prev_delta)

    if cfg.march_beta is not None and cfg.march_mode == "var":
        score_var = np.sum(X * X, axis=0)
        mask = score_var > EPS
        score_var = score_var / (score_var[mask].mean() if mask.any() else 1.0)
        acc_var = np.where(mask, cfg.march_beta * acc_var + (1.0 - cfg.march_beta) * score_var, acc_var)
    scale = 1.0 / np.sqrt(acc_var + EPS) if cfg.march_beta is not None else np.ones_like(acc_var)

    scaled_grad = scale * grad
    Xj = jnp.asarray(X)
    u_g = Xj @ jnp.asarray(scaled_grad)
    u_p = Xj @ jnp.asarray(momentum)

    gram = (Xj * jnp.asarray(scale)) @ Xj.T
    gram = (gram + gram.T) / 2
    # lift_null_space: double-center on the null vectors, then add the projector back.
    d = p.shape[0]
    sq = np.sqrt(p)
    mean_vec = jnp.asarray(np.block([[sq, np.zeros(d)], [np.zeros(d), sq]]))  # (2, 2D)
    mean_oneside = (gram @ mean_vec.T) @ mean_vec
    mean_all = mean_vec.T @ (mean_vec @ mean_oneside)
    gram = gram - mean_oneside - mean_oneside.T + mean_all + mean_vec.T @ mean_vec

    lam = cfg.damping
    if cfg.max_cond_num is not None:
        lam = max(lam, float(jnp.linalg.eigvalsh(gram)[-1]) / (cfg.max_cond_num - 1.0))
    gamma = 1.0 / max(lam, EPS) if cfg.robust_gamma is None else 1.0 / np.sqrt(max(lam, EPS))
    lo, hi = sorted((1.0, 1.0 / max(lam, EPS)))
    gamma = float(np.clip(gamma, lo, hi))
    gram = gram + lam * jnp.eye(gram.shape[0])

    w = jnp.linalg.solve(gram, u_g)
    z = jnp.linalg.solve(gram, gamma * u_g + u_p - (1.0 - gamma * lam) * w)
    delta = gamma * scaled_grad + momentum - scale * np.asarray(Xj.T @ z)

    if cfg.march_beta is not None and cfg.march_mode == "diff":
        acc_var = cfg.march_beta * acc_var + (1.0 - cfg.march_beta) * (delta - prev_delta) ** 2

    # max_norm="fixed": update = -delta * min(1e8, learning_rate / (|delta| + eps))
    step = -delta * min(1e8, cfg.learning_rate / (np.linalg.norm(delta) + EPS))
    return step, {"prev_delta": delta, "acc_var": acc_var}
