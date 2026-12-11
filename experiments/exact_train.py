"""Exact (full-basis, no sampling noise) training with different outer-step solvers.

Every method approximates the same thing each outer step: one imaginary-time step of size
dtau = min(sqrt(eps_tr / var_E), dtau_max), i.e. a fixed Fubini-Study trust region.  They
differ only in how the step is realized, so curves isolate the solver / geometry question.

    sr      exact (regularized) min-norm solve               -- MinSR reference
    cg      K CGLS iterations on the linearized problem      -- matrix-free MinSR
    fidreg  K first-order steps on fidelity regression       -- GPWO / IT-SWO style
    linreg  K first-order steps on the *linearized* regression (same optimizer as fidreg; isolates nonlinearity)
    fidlr   fidelity regression, K steps of Adam + low-rank QGT curvature (top-k eigen-directions,
            recomputed every --refresh-every outer steps; exact eigenvectors = best case)
    blockdiag  SR with the exact layer-block-diagonal QGT (best case for K-FAC-type approximations)
    march   robust SR / SPRING / MARCH, ported line by line from JaQMC (defaults = its preset)
    pwo     K Adam steps on the PWO clipped surrogate
    adam    one Adam step on the energy gradient per outer step

One outer step = one evaluation of the local energies.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from rlnqs.exact import Exact, Kernel, blockdiag_sr, build_problem, ground_space_infidelity, infidelity
from rlnqs.jasr import JasrConfig, jasr_init, jasr_step
from rlnqs.model import ModelConfig
from rlnqs.objectives import fidelity_regression_loss, pwo_loss, ref_arrays
from rlnqs.solvers import adam_init, cgls, make_inner_loop, make_lowrank_adam_loop

RESULTS = Path(__file__).resolve().parent.parent / "results"
CKPT_LEVELS = [1e-1, 1e-2, 1e-3, 1e-4]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["sr", "cg", "fidreg", "linreg", "pwo", "adam", "march", "blockdiag", "fidlr"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n-sites", type=int, default=12)
    ap.add_argument("--j2", type=float, default=0.5)
    ap.add_argument("--d-model", type=int, default=32)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--no-residual", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--eps-tr", type=float, default=1e-2)
    ap.add_argument("--dtau-max", type=float, default=0.04)
    ap.add_argument("--lam-rel", type=float, default=1e-6)
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--opt", default="adam", choices=["adam", "sgd"])
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--fresh-adam", action="store_true", help="reset Adam state every outer step")
    ap.add_argument("--pwo-eps", type=float, default=1e-3)
    ap.add_argument("--pwo-delta", type=float, default=0.3)
    ap.add_argument("--pwo-norm", default="separate", choices=["none", "joint", "separate"])
    ap.add_argument("--lowrank-k", type=int, default=64)
    ap.add_argument("--refresh-every", type=int, default=1)
    ap.add_argument("--march-mode", default="var", choices=["diff", "var"])
    ap.add_argument("--spring-mu", type=float, default=0.9, help="negative disables SPRING momentum")
    ap.add_argument("--march-beta", type=float, default=0.995, help="negative disables the MARCH metric")
    ap.add_argument("--jasr-lr", type=float, default=1e-2, help="fixed update norm (JaQMC max_norm='fixed')")
    ap.add_argument("--jasr-damping", type=float, default=1e-3)
    ap.add_argument("--jasr-gamma", default="sqrt", choices=["sqrt", "none"])
    ap.add_argument("--onecycle-steps", type=int, default=0, help="PWO/Adam: cosine one-cycle LR over this many inner steps (peak = --lr)")
    ap.add_argument("--eta-every", type=int, default=0, help="measure SR-cosine of the step every n steps")
    ap.add_argument("--save-ckpt", action="store_true")
    ap.add_argument("--stop-at", type=float, default=1e-7)
    args = ap.parse_args()

    prob = build_problem(args.n_sites, args.j2)
    cfg = ModelConfig(
        n_sites=args.n_sites, d_model=args.d_model, n_layers=args.n_layers, residual=not args.no_residual
    )
    ex = Exact(prob, cfg)
    theta = np.asarray(ex.init(args.seed))
    arch = "res" if cfg.residual else "nores"
    RESULTS.mkdir(exist_ok=True)

    inner = None
    if args.method == "fidreg":
        inner = make_inner_loop(lambda th, ref, dtau: fidelity_regression_loss(ex.wave, th, ref, dtau), args.opt, args.K)
    elif args.method == "pwo":
        inner = make_inner_loop(
            lambda th, ref: pwo_loss(ex.wave, th, ref, args.pwo_eps, args.pwo_delta, args.pwo_norm), "adam", args.K
        )
    elif args.method == "fidlr":
        inner = make_lowrank_adam_loop(lambda th, ref, dtau: fidelity_regression_loss(ex.wave, th, ref, dtau), args.K)
    elif args.method == "linreg":

        def lin_loss(th, th_old, X, a, dtau, var):
            res = X @ (th - th_old) + dtau * a
            return jnp.sum(res**2) / (dtau**2 * var / (1.0 + dtau**2 * var))

        inner = make_inner_loop(lin_loss, args.opt, args.K)
    elif args.method == "adam":
        inner = make_inner_loop(lambda th: ex.energy(th), "adam", 1)
    none = lambda v: None if v < 0 else v
    jasr_cfg = JasrConfig(
        learning_rate=args.jasr_lr,
        damping=args.jasr_damping,
        robust_gamma=None if args.jasr_gamma == "none" else "sqrt",
        spring_mu=none(args.spring_mu),
        march_beta=none(args.march_beta),
        march_mode=args.march_mode,
    )
    jasr_state = jasr_init(ex.n_params)
    state = adam_init(jnp.asarray(theta))
    if args.onecycle_steps:  # same shape as the PWO reference: start = peak/10, end = start/200, 15% warm-up
        import optax

        onecycle = optax.schedules.cosine_onecycle_schedule(
            transition_steps=args.onecycle_steps, peak_value=args.lr, pct_start=0.15, div_factor=10.0, final_div_factor=200.0
        )

    log = {k: [] for k in ["step", "rel_err", "var", "gs_infid", "dtau", "infid_step", "eta", "eta_step", "time"]}
    saved = set()
    grad_evals = 0
    t0 = time.time()
    for it in range(args.steps):
        refresh = args.method == "fidlr" and it % args.refresh_every == 0
        need_geo = refresh or args.method in ("sr", "cg", "linreg", "march", "blockdiag") or (args.eta_every and it % args.eta_every == 0)
        loc = ex.geometry(theta) if need_geo else ex.local(theta)
        rel = (loc["E"] - prob.e0) / abs(prob.e0)
        psi_old = ex.psi(theta)
        dtau = min(np.sqrt(args.eps_tr / ((1 - args.eps_tr) * max(loc["var"], 1e-300))), args.dtau_max)

        if args.save_ckpt:
            for lvl in CKPT_LEVELS:
                if rel < lvl and lvl not in saved:
                    np.save(RESULTS / f"ckpt_{args.tag}_{lvl:.0e}.npy", theta)
                    saved.add(lvl)

        if args.method == "sr":
            ker = Kernel(loc["X"], loc["a"])
            new = theta + ker.sr(dtau, args.lam_rel)
        elif args.method == "cg":
            new = theta + cgls(loc["X"], -dtau * loc["a"], [args.K])[args.K]
            grad_evals += 2 * args.K
        elif args.method == "blockdiag":
            Xj = jnp.asarray(loc["X"])
            lam = args.lam_rel * float(jnp.linalg.eigvalsh(Xj @ Xj.T)[-1])
            step = blockdiag_sr(loc["X"], loc["a"], ex.blocks, dtau, lam)
            # K-FAC-style norm constraint: do not exceed the intended trust region (linearized infidelity).
            quad = float(np.sum((loc["X"] @ step) ** 2))
            target = dtau**2 * loc["var"] / (1 + dtau**2 * loc["var"])
            new = theta + step * min(1.0, np.sqrt(target / max(quad, 1e-300)))
        elif args.method == "fidlr":
            if refresh:
                ker = Kernel(loc["X"], loc["a"])
                top = np.argsort(ker.w)[::-1][: args.lowrank_k]
                lr_U = jnp.asarray(loc["X"].T @ ker.U[:, top] / np.sqrt(ker.w[top]))
                lr_w = ker.w[top]
                grad_evals += 2 * args.lowrank_k  # nominal cost of estimating k directions matrix-free
            infid0 = dtau**2 * loc["var"] / (1 + dtau**2 * loc["var"])
            traj, state = inner(jnp.asarray(theta), state, args.lr, lr_U, jnp.asarray(2.0 * lr_w / infid0), ref_arrays(loc), dtau)
            new = np.asarray(traj[-1])
            grad_evals += args.K
        elif args.method == "march":
            step, jasr_state = jasr_step(loc["X"], loc["g"], loc["p"], jasr_state, jasr_cfg)
            new = theta + step
        else:
            if args.fresh_adam:
                state = adam_init(jnp.asarray(theta))
            hyper = {
                "fidreg": lambda: (ref_arrays(loc), dtau),
                "linreg": lambda: (jnp.asarray(theta), jnp.asarray(loc["X"]), jnp.asarray(loc["a"]), dtau, loc["var"]),
                "pwo": lambda: (ref_arrays(loc),),
                "adam": lambda: (),
            }[args.method]()
            lr = float(onecycle(min(grad_evals, args.onecycle_steps))) if args.onecycle_steps else args.lr
            traj, state = inner(jnp.asarray(theta), state, lr, *hyper)
            new = np.asarray(traj[-1])
            grad_evals += traj.shape[0]

        eta = float("nan")
        if need_geo and args.eta_every and it % args.eta_every == 0:
            ker = Kernel(loc["X"], loc["a"]) if args.method != "sr" and not (args.method == "fidlr" and refresh) else ker
            eta = ker.eta(new - theta)
        log["step"].append(it)
        log["rel_err"].append(float(rel))
        log["var"].append(loc["var"])
        log["gs_infid"].append(ground_space_infidelity(psi_old, prob.gs))
        log["dtau"].append(float(dtau))
        log["infid_step"].append(infidelity(ex.psi(new), psi_old))
        log["eta"].append(eta)
        log["eta_step"].append(it)
        log["time"].append(time.time() - t0)
        if it % 20 == 0:
            print(
                f"{it:5d} rel_err {rel:.3e} var {loc['var']:.3e} dtau {dtau:.4f} "
                f"infid_step {log['infid_step'][-1]:.2e} eta {eta:.3f} t {time.time() - t0:.0f}s",
                flush=True,
            )
        if not np.all(np.isfinite(new)):
            print("non-finite parameters, stopping")
            break
        theta = new
        if rel < args.stop_at:
            break

    out = {"args": vars(args), "n_params": ex.n_params, "dim": prob.dim, "grad_evals": grad_evals, "log": log}
    np.save(RESULTS / f"final_{args.tag}.npy", theta)
    (RESULTS / f"train_{args.tag}.json").write_text(json.dumps(out))
    print("final rel_err", log["rel_err"][-1], "outer steps", len(log["step"]), "grad evals", grad_evals)


if __name__ == "__main__":
    main()
