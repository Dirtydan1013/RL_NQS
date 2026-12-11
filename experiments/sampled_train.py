"""Monte Carlo training with the same outer-step solvers as exact_train.py.

Each outer step draws one batch from |psi_old|^2, evaluates the local energies once, and takes
one imaginary-time step of size dtau = min(sqrt(eps_tr / var_E), dtau_max), realized by:

    fidreg     K Adam steps on fidelity regression (frozen batch)
    fidlr      same, with Adam + low-rank QGT curvature; directions from the batch, either exactly
               (explicit Jacobian) or by matrix-free randomized subspace iteration
    cg         K matrix-free CGLS iterations (JVP / VJP only)
    sr         MinSR: explicit Jacobian and kernel solve
    march      JaQMC robust SR / SPRING / MARCH port
    blockdiag  exact layer-block-diagonal QGT (best case for K-FAC), norm-constrained
    pwo        K Adam steps on the PWO clipped surrogate
    adam       one Adam step on the VMC gradient

Diagnostics: exact energy error on the full basis (small systems), and the normalized residual
to the imaginary-time target on the training batch versus a fresh held-out batch (their gap
measures inner-loop overfitting; 1 = no progress, 0 = perfect step).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jax
from jax.flatten_util import ravel_pytree
import jax.numpy as jnp
import numpy as np

from rlnqs.exact import Kernel, blockdiag_sr
from rlnqs.jasr import JasrConfig, jasr_init, jasr_step
from rlnqs.model import ModelConfig
from rlnqs.objectives import fidelity_linear_loss, fidelity_regression_loss, pwo_loss, ref_arrays, ref_arrays_real
from rlnqs.sampled import SampledSystem, cgls_matfree, randomized_topk
from rlnqs.solvers import adam_init, make_inner_loop, make_lowrank_adam_loop, make_muon_loop, muon_init

RESULTS = Path(__file__).resolve().parent.parent / "results"
METHODS = ["fidreg", "fidlr", "cg", "sr", "srhalf", "march", "blockdiag", "pwo", "adam"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=METHODS)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n-sites", type=int, default=12)
    ap.add_argument("--j2", type=float, default=0.5)
    ap.add_argument("--d-model", type=int, default=32)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--no-residual", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-samples", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--eps-tr", type=float, default=1e-2)
    ap.add_argument("--dtau-max", type=float, default=0.04)
    ap.add_argument("--lam-rel", type=float, default=1e-3)
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--fresh-adam", action="store_true")
    ap.add_argument("--pwo-eps", type=float, default=1e-3)
    ap.add_argument("--pwo-delta", type=float, default=0.3)
    ap.add_argument("--pwo-norm", default="separate", choices=["none", "joint", "separate"])
    ap.add_argument("--onecycle-steps", type=int, default=0)
    ap.add_argument("--lowrank-k", type=int, default=64)
    ap.add_argument("--refresh-every", type=int, default=1)
    ap.add_argument("--lowrank-est", default="randomized", choices=["exact", "randomized"])
    ap.add_argument("--power-iters", type=int, default=1)
    ap.add_argument("--march-mode", default="var", choices=["diff", "var"])
    ap.add_argument("--spring-mu", type=float, default=0.9)
    ap.add_argument("--march-beta", type=float, default=0.995)
    ap.add_argument("--jasr-lr", type=float, default=1e-1)
    ap.add_argument("--fixed-scale", action="store_true", help="pin the target norm in the fidelity regression (mass conservation)")
    ap.add_argument("--sample-temp", type=float, default=1.0, help="> 1: importance sampling from the tempered proposal")
    ap.add_argument("--marshall", action="store_true", help="Marshall-rotated basis: the nearest-neighbour sign rule is built into H")
    ap.add_argument("--blur-q", type=float, default=0.0, help="> 0: blurred sampling (move each sample to a connected configuration with this probability)")
    ap.add_argument("--reject-above", type=float, default=0.0, help="> 0: discard an outer step whose residual on its own training batch exceeds this (1 = no better than not moving) and reset Adam")
    ap.add_argument(
        "--on-reject",
        default="reset",
        choices=["reset", "keep", "fallback"],
        help="after a rejected step: reset Adam | keep the pre-step Adam state | (fidlr) redo the step without the low-rank term",
    )
    ap.add_argument("--backtrack", type=int, default=0, help="on a rejected step, redo the inner loop on the same batch with half the learning rate, up to this many times")
    ap.add_argument("--lr-grow", type=float, default=1.0, help="after an accepted step multiply the backtracked learning rate by this, up to --lr")
    ap.add_argument("--lr-scale-infid", action="store_true", help="scale the learning rate by sqrt(infid0 / eps_tr): the size of the target displacement relative to the trust-region regime")
    ap.add_argument("--fallback-K", type=int, default=0, help="inner steps of the fallback (0: same as --K)")
    ap.add_argument("--fallback-lr", type=float, default=0.0, help="learning rate of the fallback (0: same as --lr)")
    ap.add_argument("--amp-ratio", type=float, default=1.0, help="(fidreg, fidlr) amplitude step / phase step of the fidelity target; the larger of the two is the trust-region step, so < 1 slows the amplitude and > 1 slows the phase")
    ap.add_argument("--amp-ratio-anneal", type=int, default=0, help="> 0: move the ratio geometrically from --amp-ratio to 1 over this many outer steps")
    ap.add_argument("--amp-ratio-auto", choices=["none", "budget", "ratchet"], default="none", help="(fidreg, fidlr) set the ratio from the batch instead of a schedule: 'budget' gives both channels the same share of the trust region, ratio = min(1, sqrt(var_I / var_R)); 'ratchet' is the same but never decreases")
    ap.add_argument("--amp-ratio-floor", type=float, default=0.01, help="lower bound of the automatic ratio")
    ap.add_argument("--inner-opt", choices=["adam", "muon", "muonsplit"], default="adam", help="(fidreg) inner optimizer: Adam; Muon on the hidden weight matrices; or Muon with the amplitude and the phase part of the gradient orthogonalized separately")
    ap.add_argument("--muon-rms", type=float, default=0.2, help="root-mean-square entry of the orthogonalized update, in units of the learning rate")
    ap.add_argument("--amp-init-scale", type=float, default=1.0, help="multiply the initial weights of the amplitude head by this; 0 starts from p(s) = p(-s) (equal conditionals wherever S^z = 0 allows both)")
    ap.add_argument("--flip-sym", action="store_true", help="spin-flip-even wavefunction from the same network (two evaluations per configuration)")
    ap.add_argument("--real-sign", action="store_true", help="(fidreg) real wavefunction sqrt(q) g with the signed factor g = sqrt(2) cos(phi + pi/4): the sign changes through zero and the batch is drawn from q")
    ap.add_argument("--trans-sym", type=int, default=0, choices=[0, 1, -1], help="+1 / -1: translation-projected wavefunction sum_r chi^r psi(T^r s) from the same network (momentum 0 / pi)")
    ap.add_argument("--trans-n", type=int, default=2, help="number of translations in the projection: 2 (aimed at dimerization) up to --n-sites (exact)")
    ap.add_argument("--init-from", default="", help="start from a saved parameter vector (.npy) instead of the random initialization")
    ap.add_argument("--decay-from", type=int, default=0, help="outer step at which --lr-final / --n-samples-final take effect")
    ap.add_argument("--lr-final", type=float, default=0.0, help="> 0: cosine decay of the learning rate from --lr at --decay-from to this at the last step")
    ap.add_argument("--n-samples-final", type=int, default=0, help="> 0: batch size from --decay-from on")
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--val-every", type=int, default=20)
    ap.add_argument("--stop-at", type=float, default=1e-7)
    args = ap.parse_args()
    if args.amp_ratio != 1.0 and args.method not in ("fidreg", "fidlr"):
        ap.error("--amp-ratio needs a fidelity-target method")
    if args.amp_ratio_auto != "none" and (args.method not in ("fidreg", "fidlr") or args.real_sign or args.amp_ratio != 1.0):
        ap.error("--amp-ratio-auto: fidelity-target method, complex ansatz, and no --amp-ratio")
    if args.inner_opt != "adam" and (args.method != "fidreg" or args.real_sign):
        ap.error("--inner-opt: fidreg with the complex ansatz only")
    if args.real_sign and (args.method != "fidreg" or args.amp_ratio > 1.0 or args.flip_sym or args.fixed_scale or args.sample_temp != 1.0 or args.blur_q):
        ap.error("--real-sign: fidreg only, --amp-ratio <= 1, without --flip-sym / --fixed-scale / tempering / blurring")

    if args.trans_sym and (args.flip_sym or args.real_sign or args.fixed_scale or args.blur_q):
        ap.error("--trans-sym is not combined with --flip-sym / --real-sign / --fixed-scale / blurring")

    cfg = ModelConfig(n_sites=args.n_sites, d_model=args.d_model, n_layers=args.n_layers, residual=not args.no_residual)
    sys_ = SampledSystem(args.n_sites, args.j2, cfg, marshall=args.marshall, flip_sym=args.flip_sym, real_sign=args.real_sign, trans_sym=args.trans_sym, trans_n=args.trans_n)
    theta = np.asarray(sys_.init(args.seed))
    if args.amp_init_scale != 1.0:
        prm = sys_.unravel(jnp.asarray(theta))
        prm["amp"]["w"] = prm["amp"]["w"] * args.amp_init_scale
        theta = np.asarray(ravel_pytree(prm)[0])
    if args.init_from:
        theta = np.load(args.init_from)
        assert theta.shape == (sys_.n_params,), (theta.shape, sys_.n_params)
    key = jax.random.PRNGKey(1000 + args.seed)
    RESULTS.mkdir(exist_ok=True)

    fid = lambda th, configs, ref, dtau: fidelity_regression_loss(lambda t: sys_.wave_fn(t, configs), th, ref, dtau, args.fixed_scale)
    # Diagnostics always use the scale-invariant residual, whatever the training loss is.
    fid_value = jax.jit(lambda th, configs, ref, dtau: fidelity_regression_loss(lambda t: sys_.wave_fn(t, configs), th, ref, dtau))
    make_ref = ref_arrays
    if args.real_sign:
        # psi is real: one channel and one step.  The pair handed to the loss is (dtau, lam); --amp-ratio = rho < 1
        # penalizes moving q, lam = 1 / rho - 1, which caps q's share of a change at rho (see fidelity_linear_loss).
        fid = lambda th, configs, ref, dtau: fidelity_linear_loss(lambda t: sys_.wave_fn(t, configs), th, ref, dtau[0], dtau[1])
        fid_value = jax.jit(lambda th, configs, ref, dtau: fidelity_linear_loss(lambda t: sys_.wave_fn(t, configs), th, ref, dtau[0]))
        make_ref = ref_arrays_real

    def mass(th, loc_):
        """Batch mean of p_new / p_old; 1 if no probability moved between seen and unseen configurations."""
        hl, g = sys_.wave(jnp.asarray(th), loc_["configs"])
        if args.real_sign:
            return float(np.sum(np.exp(2.0 * (np.asarray(hl) - loc_["hq"])) * np.asarray(g) ** 2) / np.sum(loc_["g"] ** 2))
        return float(np.sum(loc_["p"] * np.exp(2.0 * (np.asarray(hl) - loc_["hl"]))))
    inner = None
    init_state = adam_init
    if args.method == "fidreg" and args.inner_opt != "adam":
        idx = sys_.unravel(jnp.arange(sys_.n_params, dtype=jnp.float64))
        matrices = []
        for blk in idx["blocks"]:
            for name in ("q", "k", "v", "o", "fc1", "fc2"):
                leaf = np.asarray(blk[name]["w"]).astype(int)
                assert np.array_equal(leaf.ravel(), leaf[0, 0] + np.arange(leaf.size))
                matrices.append((int(leaf[0, 0]), leaf.shape))
        if args.inner_opt == "muonsplit":
            sg = jax.lax.stop_gradient
            wave_a = lambda t, configs: (lambda hp: (hp[0], sg(hp[1])))(sys_.wave_fn(t, configs))
            wave_p = lambda t, configs: (lambda hp: (sg(hp[0]), hp[1]))(sys_.wave_fn(t, configs))
            losses = tuple(
                (lambda th, configs, ref, dtau, w=w: fidelity_regression_loss(lambda t: w(t, configs), th, ref, dtau, args.fixed_scale))
                for w in (wave_a, wave_p)
            )
        else:
            losses = (fid,)
        inner = make_muon_loop(losses, args.K, matrices, rms=args.muon_rms)
        init_state = lambda th: muon_init(th, len(losses))
    elif args.method == "fidreg":
        inner = make_inner_loop(fid, "adam", args.K)
    elif args.method == "fidlr":
        inner = make_lowrank_adam_loop(fid, args.K)
        fb_K, fb_lr = args.fallback_K or args.K, args.fallback_lr or args.lr
        inner_fb = make_inner_loop(fid, "adam", fb_K) if args.on_reject == "fallback" else None
    elif args.method == "pwo":
        inner = make_inner_loop(
            lambda th, configs, ref: pwo_loss(lambda t: sys_.wave_fn(t, configs), th, ref, args.pwo_eps, args.pwo_delta, args.pwo_norm),
            "adam",
            args.K,
        )
    elif args.method == "adam":

        def vmc_loss(th, configs, ref):
            _, _, p0, adv = ref
            hl, phi = sys_.wave_fn(th, configs)
            return 2.0 * jnp.sum(p0 * (adv.real * hl + adv.imag * phi))

        inner = make_inner_loop(vmc_loss, "adam", 1)
    state = init_state(jnp.asarray(theta))
    if args.onecycle_steps:
        import optax

        onecycle = optax.schedules.cosine_onecycle_schedule(
            transition_steps=args.onecycle_steps, peak_value=args.lr, pct_start=0.15, div_factor=10.0, final_div_factor=200.0
        )
    none = lambda v: None if v < 0 else v
    jasr_cfg = JasrConfig(learning_rate=args.jasr_lr, spring_mu=none(args.spring_mu), march_beta=none(args.march_beta), march_mode=args.march_mode)
    jasr_state = jasr_init(sys_.n_params)

    keys = ["step", "E", "sem", "var", "var_R", "var_I", "dtau", "dtau_amp", "dtau_phase", "max_mz", "flip_amp", "neg_w", "trans", "w_exc", "rel_err", "gs_infid", "train_res", "val_res", "mass_train", "mass_val", "n_distinct", "ess", "rejected", "fallback", "lr", "backtracks", "time"]
    log = {k: [] for k in keys}
    rho_auto = 0.0
    grad_evals, lr_U, lr_w, n_rejected, n_fallback, n_backtrack, lr_mult = 0, None, None, 0, 0, 0, 1.0
    t0 = time.time()
    for it in range(args.steps):
        key, k_batch, k_val, k_lr = jax.random.split(key, 4)
        late = it >= args.decay_from
        n_now = args.n_samples_final if (args.n_samples_final and late) else args.n_samples
        lr_now = args.lr
        if args.lr_final and late:
            frac = (it - args.decay_from) / max(1, args.steps - 1 - args.decay_from)
            lr_now = args.lr_final + 0.5 * (args.lr - args.lr_final) * (1.0 + np.cos(np.pi * frac))
        loc = sys_.batch(theta, k_batch, n_now, args.sample_temp, args.blur_q)
        configs, ref = loc["configs"], make_ref(loc)
        var_r, var_i = float(np.sum(loc["p"] * loc["A"].real ** 2)), float(np.sum(loc["p"] * loc["A"].imag ** 2))
        if args.real_sign:
            var_r, var_i = loc["var"], 0.0  # computed without dividing by g
        rho = args.amp_ratio ** max(0.0, 1.0 - it / args.amp_ratio_anneal) if args.amp_ratio_anneal else args.amp_ratio
        if args.amp_ratio_auto != "none":
            # dtau_a^2 var_R = dtau_p^2 var_I: the amplitude may use as much of the trust region as the phase does, no more
            rho = float(np.clip(np.sqrt(var_i / max(var_r, 1e-300)), args.amp_ratio_floor, 1.0))
            rho_auto = rho = max(rho, rho_auto) if args.amp_ratio_auto == "ratchet" else rho
        m_a, m_p = rho / max(rho, 1.0), 1.0 / max(rho, 1.0)  # channel multipliers, the larger one is 1
        # trust region on the infidelity of the target: dtau^2 (m_a^2 var_R + m_p^2 var_I) / (1 + ...) = eps_tr
        dtau = float(min(np.sqrt(args.eps_tr / ((1 - args.eps_tr) * max(m_a**2 * var_r + m_p**2 * var_i, 1e-300))), args.dtau_max))
        dt = jnp.asarray([dtau * m_a, dtau * m_p])  # what the fidelity loss gets; equal entries when the ratio is 1
        if args.real_sign:  # the step is not split; the ratio becomes the penalty that keeps q from moving
            m_a, m_p = 1.0, 1.0
            dtau = float(min(np.sqrt(args.eps_tr / ((1 - args.eps_tr) * max(var_r, 1e-300))), args.dtau_max))
            dt = jnp.asarray([dtau, 1.0 / rho - 1.0])
        do_val = args.val_every and it % args.val_every == 0
        val = sys_.batch(theta, k_val, n_now, args.sample_temp, args.blur_q) if do_val else None
        nan = float("nan")
        exact = sys_.exact_stats(theta) if (sys_.exact and it % args.eval_every == 0) else {"rel_err": nan, "gs_infid": nan, "max_mz": nan, "flip_amp": nan, "neg_w": nan, "trans": nan, "w_exc": nan}

        state_before = state
        v_target = dtau**2 * (m_a**2 * var_r + m_p**2 * var_i)
        infid0 = v_target / (1 + v_target)
        lr_scale = float(np.sqrt(infid0 / args.eps_tr)) if args.lr_scale_infid else 1.0
        run_inner, lr_base = None, float("nan")  # set by the Adam-based methods; run_inner(lr) -> (trajectory, state)
        w = jnp.asarray(loc["p"])
        mv = lambda v: sys_.x_matvec(theta, configs, w, v)
        rmv = lambda u: sys_.x_rmatvec(theta, configs, w, u)
        if args.method in ("sr", "srhalf", "march", "blockdiag") or (args.method == "fidlr" and args.lowrank_est == "exact" and it % args.refresh_every == 0):
            geo = sys_.geometry(theta, loc)

        if args.method == "sr":
            new = theta + Kernel(geo["X"], geo["a"]).sr(dtau, args.lam_rel)
        elif args.method == "srhalf":
            new = theta + Kernel(geo["X"], geo["a"]).half(dtau, args.lam_rel)
        elif args.method == "march":
            step, jasr_state = jasr_step(geo["X"], geo["g"], geo["p"], jasr_state, jasr_cfg)
            new = theta + step
        elif args.method == "blockdiag":
            Xj = jnp.asarray(geo["X"])
            lam = args.lam_rel * float(jnp.linalg.eigvalsh(Xj @ Xj.T)[-1])
            step = blockdiag_sr(geo["X"], geo["a"], sys_.blocks, dtau, lam)
            quad = float(np.sum((geo["X"] @ step) ** 2))
            new = theta + step * min(1.0, np.sqrt(dtau**2 * loc["var"] / (1 + dtau**2 * loc["var"]) / max(quad, 1e-300)))
        elif args.method == "cg":
            new = theta + np.asarray(cgls_matfree(mv, rmv, -dtau * sys_.a_vector(loc), args.K))
            grad_evals += 2 * args.K
        elif args.method == "fidlr":
            if it % args.refresh_every == 0:
                if args.lowrank_est == "exact":
                    ker = Kernel(geo["X"], geo["a"])
                    top = np.argsort(ker.w)[::-1][: args.lowrank_k]
                    lr_U, lr_w = jnp.asarray(geo["X"].T @ ker.U[:, top] / np.sqrt(ker.w[top])), ker.w[top]
                    grad_evals += 2 * args.lowrank_k
                else:
                    lr_U, lr_w, n_prod = randomized_topk(mv, rmv, 2 * n_now, args.lowrank_k, k_lr, power_iters=args.power_iters)
                    lr_w = np.asarray(lr_w)
                    grad_evals += n_prod
            lr_h, lr_base = jnp.asarray(2.0 * lr_w / infid0), lr_now
            run_inner = lambda lr: inner(jnp.asarray(theta), state_before, lr, lr_U, lr_h, configs, ref, dt)
        else:
            if args.fresh_adam:
                state = init_state(jnp.asarray(theta))
            lr_base = float(onecycle(min(grad_evals, args.onecycle_steps))) if args.onecycle_steps else lr_now
            hyper = (configs, ref, dt) if args.method == "fidreg" else (configs, ref)
            state_in = state
            run_inner = lambda lr: inner(jnp.asarray(theta), state_in, lr, *hyper)

        bad = lambda res: bool(args.reject_above and not res <= args.reject_above)  # also catches NaN
        n_bt = 0
        if run_inner is not None:
            traj, state = run_inner(lr_base * lr_scale * lr_mult)
            new = np.asarray(traj[-1])
            grad_evals += traj.shape[0]
        train_res = float(fid_value(jnp.asarray(new), configs, ref, dt))
        while run_inner is not None and bad(train_res) and n_bt < args.backtrack:
            # Same batch, same local energies: only the inner loop is repeated, with a smaller step.
            lr_mult *= 0.5
            n_bt += 1
            traj, state = run_inner(lr_base * lr_scale * lr_mult)
            new = np.asarray(traj[-1])
            grad_evals += traj.shape[0]
            train_res = float(fid_value(jnp.asarray(new), configs, ref, dt))
        n_backtrack += n_bt
        lr_used = lr_base * lr_scale * lr_mult
        rejected = bad(train_res)
        fell_back = False
        if rejected and args.method == "fidlr" and args.on_reject == "fallback":
            # Same batch, same Adam history, no low-rank term: the k = 0 member of the family.
            traj, state_fb = inner_fb(jnp.asarray(theta), state_before, fb_lr, configs, ref, dt)
            grad_evals += fb_K
            res_fb = float(fid_value(traj[-1], configs, ref, dt))
            if res_fb <= args.reject_above:
                new, state, train_res, rejected, fell_back = np.asarray(traj[-1]), state_fb, res_fb, False, True
                n_fallback += 1
        val_res = float(fid_value(jnp.asarray(new), val["configs"], make_ref(val), dt)) if do_val else float("nan")
        mass_val = mass(new, val) if do_val else float("nan")
        n_distinct = len(np.unique(np.asarray(configs), axis=0))
        row = [it, loc["E"], loc["sem"], loc["var"], var_r, var_i, dtau, dtau * m_a, dtau * m_p, exact["max_mz"], exact["flip_amp"], exact["neg_w"], exact["trans"], exact["w_exc"], exact["rel_err"], exact["gs_infid"], train_res, val_res, mass(new, loc), mass_val, n_distinct, loc["ess"], rejected, fell_back, lr_used, n_bt, time.time() - t0]
        for k, v in zip(keys, row):
            log[k].append(float(v))
        if it % 20 == 0:
            print(
                f"{it:5d} E {loc['E']:.5f}+-{loc['sem']:.5f} rel_err {exact['rel_err']:.3e} var {loc['var']:.3e} "
                f"var_I/var {var_i / max(loc['var'], 1e-300):.2f} max_mz {exact['max_mz']:.2f} flip {exact['flip_amp']:.2f} neg {exact['neg_w']:.2f} T {exact['trans']:+.2f} w_exc {exact['w_exc']:.3f} dtau {dtau * m_a:.4f}/{dtau * m_p:.4f} train_res {train_res:.3f} val_res {val_res:.3f} mass {log['mass_train'][-1]:.3f}/{mass_val:.3f} "
                f"distinct {n_distinct} ess {loc['ess']:.0f} lr {lr_used:.1e} t {time.time() - t0:.0f}s",
                flush=True,
            )
        if rejected:
            n_rejected += 1
            state = init_state(jnp.asarray(theta)) if args.on_reject == "reset" else state_before
            continue
        if not np.all(np.isfinite(new)):
            print("non-finite parameters, stopping")
            break
        theta = new
        lr_mult = min(1.0, lr_mult * args.lr_grow)
        if exact["rel_err"] < args.stop_at:
            break

    final = sys_.exact_stats(theta) if sys_.exact else {}
    out = {"args": vars(args), "n_params": sys_.n_params, "grad_evals": grad_evals, "n_rejected": n_rejected, "n_fallback": n_fallback, "n_backtrack": n_backtrack, "final": final, "log": log}
    (RESULTS / f"strain_{args.tag}.json").write_text(json.dumps(out))
    np.save(RESULTS / f"sfinal_{args.tag}.npy", theta)
    print("final", final, "outer steps", len(log["step"]), "grad evals", grad_evals, "rejected", n_rejected, "fallback", n_fallback, "backtracks", n_backtrack)


if __name__ == "__main__":
    main()
