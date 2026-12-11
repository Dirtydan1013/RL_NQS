"""Small complex autoregressive NQS (causal pre-LN transformer) in pure JAX.

log psi(s) = 1/2 log p(s) + i phi(s),  p(s) = prod_i p(s_i | s_<i)  (exactly normalized).

The model is written per-configuration; batch with jax.vmap.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp

NEG = -1e30


@dataclass(frozen=True)
class ModelConfig:
    n_sites: int
    d_model: int = 32
    n_layers: int = 4
    n_heads: int = 4
    mlp_ratio: int = 2
    residual: bool = True  # skip connections on/off (ablation)
    branch_scale: float = 1.0  # multiplies each residual branch
    zero_init_branch: bool = False  # zero-init last linear of each branch (function-preserving growth)
    constrain_sz: bool = True  # restrict the support to total S^z = 0
    phase_init_std: float = 1e-2


def _dense_init(key, n_in, n_out, scale=1.0):
    w = jax.random.normal(key, (n_in, n_out)) * scale / jnp.sqrt(n_in)
    return {"w": w, "b": jnp.zeros((n_out,))}


def init_block(key, cfg: ModelConfig):
    d, dm = cfg.d_model, cfg.d_model * cfg.mlp_ratio
    ks = jax.random.split(key, 6)
    out_scale = 0.0 if cfg.zero_init_branch else 1.0
    return {
        "ln1": {"g": jnp.ones((d,)), "b": jnp.zeros((d,))},
        "q": _dense_init(ks[0], d, d),
        "k": _dense_init(ks[1], d, d),
        "v": _dense_init(ks[2], d, d),
        "o": _dense_init(ks[3], d, d, out_scale),
        "ln2": {"g": jnp.ones((d,)), "b": jnp.zeros((d,))},
        "fc1": _dense_init(ks[4], d, dm),
        "fc2": _dense_init(ks[5], dm, d, out_scale),
    }


def init_params(key, cfg: ModelConfig):
    d = cfg.d_model
    ks = jax.random.split(key, cfg.n_layers + 4)
    return {
        "tok": jax.random.normal(ks[0], (3, d)) * 0.5,  # tokens: 0 = down, 1 = up, 2 = BOS
        "pos": jax.random.normal(ks[1], (cfg.n_sites, d)) * 0.5,
        "blocks": [init_block(ks[4 + i], cfg) for i in range(cfg.n_layers)],
        "lnf": {"g": jnp.ones((d,)), "b": jnp.zeros((d,))},
        "amp": _dense_init(ks[2], d, 2),
        "phase": {
            "w": jax.random.normal(ks[3], (d, 2)) * cfg.phase_init_std / jnp.sqrt(d),
            "b": jnp.zeros((2,)),
        },
    }


def _ln(p, x):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return p["g"] * (x - mu) / jnp.sqrt(var + 1e-6) + p["b"]


def _lin(p, x):
    return x @ p["w"] + p["b"]


def _attention(bp, x, cfg: ModelConfig):
    n, d = x.shape
    h = cfg.n_heads
    dh = d // h
    q = _lin(bp["q"], x).reshape(n, h, dh).transpose(1, 0, 2)
    k = _lin(bp["k"], x).reshape(n, h, dh).transpose(1, 0, 2)
    v = _lin(bp["v"], x).reshape(n, h, dh).transpose(1, 0, 2)
    att = q @ k.transpose(0, 2, 1) / jnp.sqrt(dh)
    causal = jnp.tril(jnp.ones((n, n), dtype=bool))
    att = jnp.where(causal, att, NEG)
    att = jax.nn.softmax(att, axis=-1)
    out = (att @ v).transpose(1, 0, 2).reshape(n, d)
    return _lin(bp["o"], out)


def _block(bp, x, cfg: ModelConfig):
    skip = 1.0 if cfg.residual else 0.0
    x = skip * x + cfg.branch_scale * _attention(bp, _ln(bp["ln1"], x), cfg)
    m = _lin(bp["fc2"], jax.nn.gelu(_lin(bp["fc1"], _ln(bp["ln2"], x))))
    return skip * x + cfg.branch_scale * m


def conditionals(params, s, cfg: ModelConfig):
    """Per-site conditional log-probabilities and phases, shape (N, 2) each ([down, up]).

    Row i depends only on s[:i] (causal), so the same function serves evaluation and sampling.
    """
    n = cfg.n_sites
    t = ((s + 1) // 2).astype(jnp.int32)  # 1 = up
    inp = jnp.concatenate([jnp.array([2], dtype=jnp.int32), t[:-1]])
    x = params["tok"][inp] + params["pos"]
    for bp in params["blocks"]:
        x = _block(bp, x, cfg)
    x = _ln(params["lnf"], x)
    logits = _lin(params["amp"], x)
    ph = _lin(params["phase"], x)
    if cfg.constrain_sz:
        n_up_before = jnp.concatenate([jnp.zeros((1,), jnp.int32), jnp.cumsum(t)[:-1]])
        n_dn_before = jnp.arange(n) - n_up_before
        allow = jnp.stack([n_dn_before < n // 2, n_up_before < n // 2], axis=-1)
        logits = jnp.where(allow, logits, NEG)
    return jax.nn.log_softmax(logits, axis=-1), ph


def log_psi(params, s, cfg: ModelConfig):
    """Return (1/2 log p(s), phi(s)) for one configuration s in {-1,+1}^N."""
    logp, ph = conditionals(params, s, cfg)
    t = ((s + 1) // 2).astype(jnp.int32)
    idx = jnp.arange(cfg.n_sites)
    return 0.5 * logp[idx, t].sum(), ph[idx, t].sum()


def log_q(params, s, cfg: ModelConfig, temp):
    """log q_T(s) of the tempered proposal: every conditional is softmax(log p(.|s_<i) / T), renormalized.

    T = 1 gives log p(s) = log |psi(s)|^2; T > 1 flattens each conditional, so configurations the
    model considers unlikely are still visited.  q_T is exactly normalized, hence p / q_T is an
    exact importance weight.
    """
    logp, _ = conditionals(params, s, cfg)
    t = ((s + 1) // 2).astype(jnp.int32)
    return jax.nn.log_softmax(logp / temp, axis=-1)[jnp.arange(cfg.n_sites), t].sum()


def sample(params, key, cfg: ModelConfig, n_samples: int, temp=1.0):
    """Exact, independent samples, shape (n_samples, N) in {-1,+1}.

    temp = 1: the Born distribution |psi|^2;  temp > 1: the tempered proposal q_T (see log_q).
    """

    def one(k):
        def body(s, inp):
            i, ki = inp
            logp, _ = conditionals(params, s, cfg)
            t = jax.random.categorical(ki, logp[i] / temp)
            return s.at[i].set((2 * t - 1).astype(jnp.int32)), None

        s0 = -jnp.ones((cfg.n_sites,), dtype=jnp.int32)
        s, _ = jax.lax.scan(body, s0, (jnp.arange(cfg.n_sites), jax.random.split(k, cfg.n_sites)))
        return s

    return jax.vmap(one)(jax.random.split(key, n_samples))


def n_params(params) -> int:
    return sum(x.size for x in jax.tree_util.tree_leaves(params))
