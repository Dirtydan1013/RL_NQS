"""Why are outer steps rejected near convergence?  Inner-loop residual versus learning rate.

Loads a saved parameter vector, draws a few batches, and runs the fidelity-regression inner loop
from a fresh Adam state at several learning rates, with and without the low-rank QGT term.
Prints the normalized residual (1 = no progress, > 1 = worse than not moving) along the inner
trajectory, next to the matrix-free CGLS residual on the same batch as a reference for what a
linearized solve achieves.
"""

from __future__ import annotations

import argparse

import jax
import jax.numpy as jnp
import numpy as np

from rlnqs.model import ModelConfig
from rlnqs.objectives import fidelity_regression_loss, ref_arrays
from rlnqs.sampled import SampledSystem, cgls_matfree, randomized_topk
from rlnqs.solvers import adam_init, make_inner_loop, make_lowrank_adam_loop


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--theta", required=True)
    ap.add_argument("--n-sites", type=int, required=True)
    ap.add_argument("--j2", type=float, default=0.5)
    ap.add_argument("--marshall", action="store_true")
    ap.add_argument("--blur-q", type=float, default=0.0)
    ap.add_argument("--n-samples", type=int, default=1024)
    ap.add_argument("--eps-tr", type=float, default=1e-2)
    ap.add_argument("--dtau-max", type=float, default=0.04)
    ap.add_argument("--lowrank-k", type=int, default=128)
    ap.add_argument("--n-batches", type=int, default=3)
    ap.add_argument("--K", type=int, default=32)
    args = ap.parse_args()

    cfg = ModelConfig(n_sites=args.n_sites)
    sys_ = SampledSystem(args.n_sites, args.j2, cfg, marshall=args.marshall)
    theta = jnp.asarray(np.load(args.theta))
    fid = lambda th, configs, ref, dtau: fidelity_regression_loss(lambda t: sys_.wave_fn(t, configs), th, ref, dtau)
    res_traj = jax.jit(lambda traj, configs, ref, dtau: jax.lax.map(lambda th: fid(th, configs, ref, dtau), traj))
    plain = make_inner_loop(fid, "adam", args.K)
    lowrank = make_lowrank_adam_loop(fid, args.K)
    show = [k for k in (1, 2, 4, 8, 16, 32) if k <= args.K]
    lrs = [1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6]
    print("exact", sys_.exact_stats(theta) if sys_.exact else None, flush=True)

    key = jax.random.PRNGKey(7)
    for b in range(args.n_batches):
        key, k_batch, k_lr = jax.random.split(key, 3)
        loc = sys_.batch(theta, k_batch, args.n_samples, 1.0, args.blur_q)
        configs, ref = loc["configs"], ref_arrays(loc)
        dtau = float(min(np.sqrt(args.eps_tr / ((1 - args.eps_tr) * max(loc["var"], 1e-300))), args.dtau_max))
        infid0 = dtau**2 * loc["var"] / (1 + dtau**2 * loc["var"])
        w = jnp.asarray(loc["p"])
        mv = lambda v: sys_.x_matvec(theta, configs, w, v)
        rmv = lambda u: sys_.x_rmatvec(theta, configs, w, u)
        print(f"\nbatch {b}: var {loc['var']:.3e} dtau {dtau:.4f} infid0 {infid0:.3e} sqrt(infid0/eps_tr) {np.sqrt(infid0 / args.eps_tr):.3e} ess {loc['ess']:.0f}")
        for kcg in (4, 16):
            step = jnp.asarray(cgls_matfree(mv, rmv, -dtau * sys_.a_vector(loc), kcg))
            print(f"  cgls K={kcg:2d}: residual {float(fid(theta + step, configs, ref, dtau)):.3f}  |step| {float(jnp.linalg.norm(step)):.3e}")
        U, lam, _ = randomized_topk(mv, rmv, 2 * args.n_samples, args.lowrank_k, k_lr, power_iters=1)
        h = jnp.asarray(2.0 * np.asarray(lam) / infid0)
        print(f"  top eigenvalue {float(lam[0]):.3e}  k-th {float(lam[-1]):.3e}")
        print("  inner step:            " + " ".join(f"{k:>9d}" for k in show) + "   |theta_K - theta|")
        for name, run in (("adam", lambda lr: plain(theta, adam_init(theta), lr, configs, ref, dtau)), ("lowrank", lambda lr: lowrank(theta, adam_init(theta), lr, U, h, configs, ref, dtau))):
            for lr in lrs:
                traj, _ = run(lr)
                r = np.asarray(res_traj(traj, configs, ref, dtau))
                print(f"  {name:8s} lr {lr:.0e}: " + " ".join(f"{r[k - 1]:9.3f}" for k in show) + f"   {float(jnp.linalg.norm(traj[-1] - theta)):.3e}", flush=True)


if __name__ == "__main__":
    main()
