"""Can the network represent the exact ground state?  Supervised fit on the full basis.

No sampling and no Hamiltonian in the loss: minimize -log F, F = |P_gs psi_theta|^2 / |psi_theta|^2, where P_gs projects
onto the exact ground space.  If this reaches a small infidelity, a VMC run that stalls at a larger error is limited
by its optimization path, not by the ansatz.

    python experiments/supervised_fit.py --n-sites 16 --j2 0.7 --tag F_N16_j0.7_d32L4_s0
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from rlnqs.model import ModelConfig
from rlnqs.sampled import SampledSystem

RESULTS = Path(__file__).resolve().parent.parent / "results"


def diagnostics(sys_, theta) -> dict:
    ex = sys_.exact
    hl, phi = sys_.wave(jnp.asarray(theta), ex["states"])
    psi = np.exp(np.asarray(hl) + 1j * np.asarray(phi))
    psi = psi / np.linalg.norm(psi)
    ov = ex["gs"].conj().T @ psi
    target = ex["gs"] @ ov  # closest ground state (the ground space may be degenerate)
    f = float(np.sum(np.abs(ov) ** 2))
    target = target / np.linalg.norm(target)
    # the ground space is real; the projection of psi onto it is real up to one global phase when it is a single state
    ph = np.sqrt(np.sum(target**2) / abs(np.sum(target**2)))
    t = (target * np.conj(ph)).real if np.abs((target * np.conj(ph)).imag).max() < 1e-6 else None
    out = {
        "infid": 1.0 - f,
        "rel_err": float((np.vdot(psi, ex["H"] @ psi).real - ex["e0"]) / abs(ex["e0"])),
        # how good the moduli are, ignoring all signs
        "amp_infid": float(1.0 - np.sum(np.abs(psi) * np.abs(target)) ** 2),
    }
    if t is not None:
        # exact Born weight of the configurations whose sign the model gets wrong
        out["sign_wrong_w"] = float(np.sum(t**2 * (np.sign((psi * np.conj(ph)).real) != np.sign(t))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n-sites", type=int, default=16)
    ap.add_argument("--j2", type=float, default=0.5)
    ap.add_argument("--d-model", type=int, default=32)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--log-every", type=int, default=500)
    args = ap.parse_args()

    cfg = ModelConfig(n_sites=args.n_sites, d_model=args.d_model, n_layers=args.n_layers)
    sys_ = SampledSystem(args.n_sites, args.j2, cfg)
    ex = sys_.exact
    states, gs = ex["states"], jnp.asarray(ex["gs"])
    theta = jnp.asarray(sys_.init(args.seed))

    def loss(th):
        hl, phi = sys_.wave_fn(th, states)
        psi = jnp.exp(hl + 1j * phi)
        f = jnp.sum(jnp.abs(gs.conj().T @ psi) ** 2) / jnp.sum(jnp.abs(psi) ** 2)
        return -jnp.log(f + 1e-300)

    sched = optax.warmup_cosine_decay_schedule(0.0, args.lr, min(200, args.steps // 10), args.steps, end_value=args.lr * 1e-2)
    opt = optax.adam(sched)
    state = opt.init(theta)

    @jax.jit
    def chunk(th, st):
        def body(carry, _):
            th, st = carry
            l, g = jax.value_and_grad(loss)(th)
            up, st = opt.update(g, st)
            return (th + up, st), l

        (th, st), ls = jax.lax.scan(body, (th, st), None, length=args.log_every)
        return th, st, ls[-1]

    print(f"n_params {sys_.n_params} dim {states.shape[0]} ground-space dim {gs.shape[1]} e0 {ex['e0']:.6f}", flush=True)
    log, t0 = [], time.time()
    for it in range(0, args.steps, args.log_every):
        theta, state, l = chunk(theta, state)
        d = diagnostics(sys_, theta)
        d.update(step=it + args.log_every, loss=float(l), time=time.time() - t0)
        log.append(d)
        print(" ".join(f"{k} {v:.3e}" if isinstance(v, float) else f"{k} {v}" for k, v in d.items()), flush=True)
        if not np.isfinite(float(l)):
            break
    RESULTS.mkdir(exist_ok=True)
    np.save(RESULTS / f"sfit_{args.tag}.npy", np.asarray(theta))
    (RESULTS / f"sfit_{args.tag}.json").write_text(json.dumps({"args": vars(args), "n_params": sys_.n_params, "log": log, "final": log[-1]}))
    print("final", log[-1])


if __name__ == "__main__":
    main()
