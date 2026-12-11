"""Inner-loop (sample-reuse) objectives, evaluated with exact full-basis expectations.

Each loss is a pure function  loss(wave, theta, ref, *hyper)  where
    wave(theta) -> (hl, phi)            hl = 1/2 log p
    ref = (hl_old, phi_old, p_old, A)   quantities frozen at theta_old (A = E_loc - E)
Expectations are sums weighted by the frozen p_old, i.e. the infinite-sample limit of
"reuse one batch drawn from the old Born distribution".  Hyper-parameters are traced
arguments so a jitted inner loop compiles once.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp


def ref_arrays(loc) -> tuple:
    return (jnp.asarray(loc["hl"]), jnp.asarray(loc["phi"]), jnp.asarray(loc["p"]), jnp.asarray(loc["A"]))


def _wrap(x):
    return jnp.arctan2(jnp.sin(x), jnp.cos(x))


def pwo_loss(wave, theta, ref, eps, delta, normalize: str = "joint"):
    """PWO clipped surrogate (Duque et al. 2026, Algorithm 1).

    normalize: 'none' | 'joint' (one common scale, keeps the VMC direction)
               | 'separate' (per-channel std, as the paper's tables suggest).
    """
    hl0, phi0, p0, adv = ref
    ar, ai = adv.real, adv.imag
    if normalize == "joint":
        s = jnp.sqrt(jnp.sum(p0 * (ar**2 + ai**2)))
        ar, ai = ar / s, ai / s
    elif normalize == "separate":
        ar = ar / jnp.sqrt(jnp.sum(p0 * ar**2) + 1e-300)
        ai = ai / jnp.sqrt(jnp.sum(p0 * ai**2) + 1e-300)
    hl, phi = wave(theta)
    r = jnp.exp(2.0 * (hl - hl0))
    # The reference code (hyperscalenqs/src/pwo.py) uses the bare wrapped phase difference with
    # per-channel normalized advantages; the factor 2 is only needed to match grad E exactly.
    inc = (1.0 if normalize == "separate" else 2.0) * _wrap(phi - phi0)
    l_r = jnp.maximum(r * ar, jnp.clip(r, 1.0 - eps, 1.0 + eps) * ar)
    l_i = jax.lax.stop_gradient(r) * jnp.maximum(inc * ai, jnp.clip(inc, -delta, delta) * ai)
    return jnp.sum(p0 * (l_r + l_i))


def fidelity_regression_loss(wave, theta, ref, dtau, fixed_scale: bool = False):
    """Infidelity to the Euler imaginary-time target chi = [1 - dtau (H - E)] psi_old.

    Written as a least-squares residual in the ratio r = psi_theta / psi_old against h = 1 - dtau * A,
        1 - F = min_c E_p|r - c h|^2 / E_p|r|^2,
    normalized by its value at theta_old, dtau^2 var / (1 + dtau^2 var), so it starts at 1.
    (That normalization assumes the batch mean of A is zero, as it is for ref built from a batch.)

    fixed_scale=False: c is fitted and the residual is divided by E_p|r|^2 (scale invariant; exact
        infidelity when the expectation runs over the full basis).
    fixed_scale=True: for a normalized ansatz the target is known including its norm, so only the
        global phase of c is fitted, |c| = 1 / sqrt(E_p|h|^2), and there is no division by E_p|r|^2.
        On a sampled batch this pins E_p|r|^2 near 1, i.e. it forbids moving probability mass
        between the sampled configurations and the unseen ones.
    """
    hl0, phi0, p0, adv = ref
    # dtau may be a pair (dtau_amp, dtau_phase): to first order the target is then
    # d(1/2 log p) = -dtau_amp Re A, d(phi) = -dtau_phase Im A.  Any positive pair lowers the energy to
    # first order and has the same fixed points (A = 0); a scalar is the ordinary imaginary-time step.
    d = jnp.broadcast_to(jnp.asarray(dtau), (2,))
    h = 1.0 - (d[0] * adv.real + 1j * d[1] * adv.imag)
    hh = jnp.sum(p0 * jnp.abs(h) ** 2)
    v = d[0] ** 2 * jnp.sum(p0 * adv.real**2) + d[1] ** 2 * jnp.sum(p0 * adv.imag**2)
    infid0 = v / (1.0 + v)
    hl, phi = wave(theta)
    r = jnp.exp((hl - hl0) + 1j * (phi - phi0))
    overlap = jnp.sum(p0 * jnp.conj(h) * r)
    if fixed_scale:
        c = overlap / (jnp.abs(overlap) + 1e-300) / jnp.sqrt(hh)
        res = jnp.sum(p0 * jnp.abs(r - c * h) ** 2)
    else:
        c = overlap / hh
        res = jnp.sum(p0 * jnp.abs(r - c * h) ** 2) / jnp.sum(p0 * jnp.abs(r) ** 2)
    return res / infid0


def ref_arrays_real(loc) -> tuple:
    return (jnp.asarray(loc["hq"]), jnp.asarray(loc["g"]), jnp.asarray(loc["eta"]), jnp.asarray(loc["E"]))


def fidelity_linear_loss(wave, theta, ref, dtau, q_penalty=0.0):
    """Infidelity to chi = [1 - dtau (H - E)] psi_old for the real ansatz psi = sqrt(q) g, batch drawn from q_old.

    wave(theta) -> (1/2 log q, g);  ref = (hq_old, g_old, eta_old, E)  with eta = (H psi_old) / sqrt(q_old).
    Dividing both states by sqrt(q_old) turns overlaps into plain batch means:
        u = sqrt(q / q_old) g,   t = g_old - dtau (eta_old - E g_old),   1 - F = 1 - <u t>^2 / (<u u> <t t>).
    Nothing is divided by g, so the loss and its gradient stay smooth where the sign of psi changes.  Normalized by
    its value at theta_old, dtau^2 V / (<g_old^2> + dtau^2 V) with V = <(eta_old - E g_old)^2>, so it starts at 1.
    For |g| = 1 this is the same number as fidelity_regression_loss.

    q_penalty = lam >= 0 adds lam <(hq - hq_old)^2> / <t^2> before the normalization.  The fidelity alone does not say
    whether a change of psi goes through q or through g (to first order g_old d(hq) + d(g) is what it sees), so with
    lam = 0 the split is whatever the optimizer does.  With lam > 0 the exact minimizer puts the whole change on g
    (checked on free per-sample variables); for a g that moves only a share b of the way, the best q share is
    (1 - b) / (1 + lam) where |g_old| = 1, so 1 / (1 + lam) bounds what q takes over.
    """
    hq0, g0, eta0, e = ref
    resid = eta0 - e * g0
    t = g0 - dtau * resid
    v = dtau**2 * jnp.mean(resid**2)
    infid0 = v / (jnp.mean(g0**2) + v)
    hq, g = wave(theta)
    u = jnp.exp(hq - hq0) * g
    res = 1.0 - jnp.mean(u * t) ** 2 / (jnp.mean(u**2) * jnp.mean(t**2))
    pen = q_penalty * jnp.mean((hq - hq0) ** 2) / jnp.mean(t**2)
    return (res + pen) / infid0


def qftr_loss(wave, theta, ref, beta):
    """Linear energy surrogate + beta * infidelity(psi_theta, psi_old)  (proposal's Candidate A)."""
    hl0, phi0, p0, adv = ref
    hl, phi = wave(theta)
    r = jnp.exp((hl - hl0) + 1j * (phi - phi0))
    rr = jnp.sum(p0 * jnp.abs(r) ** 2)
    lin = 2.0 * jnp.sum(p0 * (jnp.conj(r) * adv).real) / rr
    mean = jnp.sum(p0 * r)
    infid = jnp.sum(p0 * jnp.abs(r - mean) ** 2) / rr
    return lin + beta * infid


def make_pwo_loss(ex, loc, eps, delta, normalize="joint"):
    ref = ref_arrays(loc)
    return lambda theta: pwo_loss(ex.wave, theta, ref, eps, delta, normalize)


def make_fidelity_regression_loss(ex, loc, dtau):
    ref = ref_arrays(loc)
    return lambda theta: fidelity_regression_loss(ex.wave, theta, ref, dtau)


def make_qftr_loss(ex, loc, beta):
    ref = ref_arrays(loc)
    return lambda theta: qftr_loss(ex.wave, theta, ref, beta)
