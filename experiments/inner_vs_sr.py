"""Make-or-break diagnostic: how much of the SR direction does a K-step inner loop recover?

At a fixed reference state theta_old (a checkpoint), every candidate produces an update
dtheta_K after K inner iterations on frozen local energies.  We report

    eta(K) = G-metric cosine between dtheta_K and the exact SR / imaginary-time direction
           = (energy decrease per unit Fubini-Study distance) / (SR optimum), to first order.

Hyper-parameters of first-order loops are swept and the best eta per K is kept, so the
numbers are best-case for those methods.  CGLS counts 2 gradient-equivalents per iteration.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from rlnqs.exact import Exact, Kernel, build_problem, infidelity
from rlnqs.model import ModelConfig
from rlnqs.objectives import fidelity_regression_loss, pwo_loss, ref_arrays
from rlnqs.solvers import adam_init, cgls, make_inner_loop, make_lowrank_adam_loop

RESULTS = Path(__file__).resolve().parent.parent / "results"
KS = [1, 2, 4, 8, 16, 32, 64, 128]
ADAM_LRS = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3]
SGD_FRACS = [0.5, 1.0, 1.8]  # lr as a fraction of 1 / lambda_max of the linearized Hessian
TARGET_INFID = [1e-4, 1e-2]
PWO_EPS = [1e-3, 1e-2, 1e-1]
LOWRANK_KS = [16, 64, 128]
LOWRANK_LRS = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3]
LOG_BINS = np.arange(-12, 1)  # log10(w / w_max) bin edges


def spectrum_profile(ker: Kernel, dtheta: np.ndarray) -> list[float]:
    """Per spectral bin: recovered / wanted imaginary-time component, relative to the overall fit."""
    t = -ker.ua
    d = ker.U.T @ (ker.X @ dtheta)
    scale = (d @ t) / (t @ t)
    logw = np.log10(np.clip(ker.w, 1e-300, None) / ker.w.max())
    out = []
    for lo in LOG_BINS[:-1]:
        m = (logw >= lo) & (logw < lo + 1) & ker.keep
        tt = float(t[m] @ t[m])
        out.append(float((d[m] @ t[m]) / tt / scale) if tt > 0 else float("nan"))
    return out


def target_weight(ker: Kernel) -> list[float]:
    t2 = ker.ua**2
    logw = np.log10(np.clip(ker.w, 1e-300, None) / ker.w.max())
    return [float(t2[(logw >= lo) & (logw < lo + 1) & ker.keep].sum() / t2[ker.keep].sum()) for lo in LOG_BINS[:-1]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True, help="'init' or paths to .npy parameter files")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n-sites", type=int, default=12)
    ap.add_argument("--j2", type=float, default=0.5)
    ap.add_argument("--d-model", type=int, default=32)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--no-residual", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    prob = build_problem(args.n_sites, args.j2)
    cfg = ModelConfig(
        n_sites=args.n_sites, d_model=args.d_model, n_layers=args.n_layers, residual=not args.no_residual
    )
    ex = Exact(prob, cfg)
    kmax = max(KS)
    idx = [k - 1 for k in KS]

    loops = {
        ("fidreg", "sgd"): make_inner_loop(lambda th, ref, dt: fidelity_regression_loss(ex.wave, th, ref, dt), "sgd", kmax),
        ("fidreg", "adam"): make_inner_loop(lambda th, ref, dt: fidelity_regression_loss(ex.wave, th, ref, dt), "adam", kmax),
    }
    lowrank_loop = make_lowrank_adam_loop(lambda th, ref, dt: fidelity_regression_loss(ex.wave, th, ref, dt), kmax)
    for norm in ("separate", "joint"):
        loops[("pwo", norm)] = make_inner_loop(
            lambda th, ref, eps, delta, norm=norm: pwo_loss(ex.wave, th, ref, eps, delta, norm), "adam", kmax
        )

    report = {"args": vars(args), "K": KS, "bins": LOG_BINS.tolist(), "n_params": ex.n_params, "ckpts": {}}
    for name in args.ckpts:
        theta = np.asarray(ex.init(args.seed)) if name == "init" else np.load(name)
        geo = ex.geometry(theta)
        ker = Kernel(geo["X"], geo["a"])
        ref = ref_arrays(geo)
        psi_old = ex.psi(theta)
        th_j = jnp.asarray(theta)
        rel = (geo["E"] - prob.e0) / abs(prob.e0)
        w = ker.w[ker.keep]
        res = {
            "rel_err": float(rel),
            "var": geo["var"],
            "rank": int(ker.keep.sum()),
            "cond": float(w.max() / w.min()),
            "eigs_rel": (np.sort(ker.w)[::-1] / ker.w.max()).tolist(),
            "target_weight": target_weight(ker),
            "methods": {},
        }

        def record(label, etas, profile_from=None, extra=None):
            entry = {"eta": [float(e) for e in etas]}
            if profile_from is not None:
                entry["profile"] = {str(k): spectrum_profile(ker, d) for k, d in profile_from.items()}
            if extra:
                entry.update(extra)
            res["methods"][label] = entry

        record("gradient", [ker.eta(-geo["g"])] * len(KS))
        for lam in (1e-4, 1e-6, 1e-8):
            d = ker.sr(1.0, lam)
            record(f"sr_lam{lam:.0e}", [ker.eta(d)] * len(KS), {0: d})
        its = cgls(geo["X"], -geo["a"], KS)
        record("cg", [ker.eta(its[k]) for k in KS], {k: its[k] for k in (8, 32)})

        def sweep(loop, hyper_sets, lrs_for):
            """Best eta per K over hyper-parameters; returns (etas, best configs, best deltas, moved)."""
            best = np.full(len(KS), -np.inf)
            cfg_best, d_best = [None] * len(KS), [None] * len(KS)
            for hyper, desc in hyper_sets:
                for lr in lrs_for(hyper):
                    traj, _ = loop(th_j, adam_init(th_j), lr, ref, *hyper)
                    deltas = np.asarray(traj)[idx] - theta
                    if not np.all(np.isfinite(deltas)):
                        continue
                    for i, d in enumerate(deltas):
                        e = ker.eta(d)
                        if e > best[i]:
                            best[i], cfg_best[i], d_best[i] = e, {**desc, "lr": float(lr)}, d
            moved = [infidelity(ex.psi(theta + d), psi_old) for d in d_best]
            return best, cfg_best, d_best, moved

        dtaus = [float(np.sqrt(e / ((1 - e) * geo["var"]))) for e in TARGET_INFID]
        lam_max = lambda dt: 2.0 * ker.w.max() / (dt**2 * geo["var"] / (1 + dt**2 * geo["var"]))
        for opt in ("sgd", "adam"):
            hyper_sets = [((dt,), {"target_infid": e}) for dt, e in zip(dtaus, TARGET_INFID)]
            lrs_for = (lambda h: [f / lam_max(h[0]) for f in SGD_FRACS]) if opt == "sgd" else (lambda h: ADAM_LRS)
            best, cfgs, ds, moved = sweep(loops[("fidreg", opt)], hyper_sets, lrs_for)
            record(f"fidreg_{opt}", best, {k: ds[KS.index(k)] for k in (8, 32)}, {"config": cfgs, "infid_moved": moved})

        # Adam + low-rank QGT: exact top-k eigen-directions of G as the curvature term (best case for k).
        order = np.argsort(ker.w)[::-1]
        for k in LOWRANK_KS:
            top = order[:k]
            Uk = jnp.asarray(geo["X"].T @ ker.U[:, top] / np.sqrt(ker.w[top]))

            def loop(th, st, lr, ref_, dt, Uk=Uk, top=top):
                infid0 = dt**2 * geo["var"] / (1 + dt**2 * geo["var"])
                return lowrank_loop(th, st, lr, Uk, jnp.asarray(2.0 * ker.w[top] / infid0), ref_, dt)

            hyper_sets = [((dt,), {"target_infid": e}) for dt, e in zip(dtaus, TARGET_INFID)]
            best, cfgs, ds, moved = sweep(loop, hyper_sets, lambda h: LOWRANK_LRS)
            record(f"fidreg_lowrank{k}", best, {k_: ds[KS.index(k_)] for k_ in (8, 32)}, {"config": cfgs, "infid_moved": moved})

        hyper_sets = []
        for norm in ("separate", "joint"):
            for eps in PWO_EPS:
                hyper_sets.append(((eps, 0.3), {"eps": eps, "norm": norm}))
        best = np.full(len(KS), -np.inf)
        cfgs, ds = [None] * len(KS), [None] * len(KS)
        for norm in ("separate", "joint"):
            sub = [h for h in hyper_sets if h[1]["norm"] == norm]
            b, c, d, _ = sweep(loops[("pwo", norm)], sub, lambda h: ADAM_LRS)
            for i in range(len(KS)):
                if b[i] > best[i]:
                    best[i], cfgs[i], ds[i] = b[i], c[i], d[i]
        moved = [infidelity(ex.psi(theta + d), psi_old) for d in ds]
        record("pwo_adam", best, {k: ds[KS.index(k)] for k in (8, 32)}, {"config": cfgs, "infid_moved": moved})

        report["ckpts"][name] = res
        print(f"\n== {name}: rel_err {rel:.2e}  var {geo['var']:.3e}  rank {res['rank']}/{len(ker.w)}  cond {res['cond']:.1e}")
        print("   method".ljust(18) + "".join(f"K={k:<6d}" for k in KS))
        for label, entry in res["methods"].items():
            print(f"   {label:<15s}" + "".join(f"{e:<8.3f}" for e in entry["eta"]), flush=True)

    (RESULTS / f"inner_vs_sr_{args.tag}.json").write_text(json.dumps(report))


if __name__ == "__main__":
    main()
