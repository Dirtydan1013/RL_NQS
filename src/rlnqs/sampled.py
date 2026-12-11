"""Monte Carlo (sampled) counterpart of exact.py.

A batch of M configurations plays the role of the full basis: expectations become weighted
sample means with weights w (sum w = 1), and

    X = [ sqrt(w) (O_R - <O_R>_w) ; sqrt(w) (O_I - <O_I>_w) ]       shape (2M, P)
    a = [ sqrt(w) A_R ; sqrt(w) A_I ]                               A = E_loc - <E_loc>_w

Sampling from the Born distribution gives w = 1/M.  Sampling from the tempered proposal q_T
(model.log_q) gives self-normalized importance weights w ~ p / q_T, which keeps configurations
of small probability in the batch; without them a configuration whose probability falls below
~1/M receives no signal at all and can never recover (support collapse).

Blurred sampling (Wan, Wiersema, Zhang, PRX 16, 031059 (2026), arXiv:2603.18148) is the other
proposal implemented here: draw x from the Born distribution and, with probability q, move it
to a uniformly chosen Hamiltonian-connected configuration.  The batch then follows
    r(x') = (1 - q) p(x') + q sum_{x ~ x'} p(x) / N_conn(x),
and the weight p / r only needs the amplitudes of the neighbours of x', which the local energy
evaluates anyway.  Weights are bounded by 1 / (1 - q) whatever the system size.

so that G = X^T X, g = 2 X^T a and every solver written for the exact case applies unchanged.
X is available either explicitly (per-sample Jacobian; what MinSR-type methods need) or only
through matrix-free products X v (JVP) and X^T u (VJP) with O(P) memory.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import netket as nk
import numpy as np
import scipy.sparse.linalg as spla
from jax.flatten_util import ravel_pytree

from .exact import _layer_blocks
from .model import ModelConfig, init_params, log_psi, log_q, sample


class SampledSystem:
    def __init__(self, n_sites: int, j2: float, cfg: ModelConfig, chunk: int = 8192, exact_eval: bool = True, marshall: bool = False, flip_sym: bool = False, real_sign: bool = False, trans_sym: int = 0, trans_n: int = 2):
        # marshall=True works in the Marshall-rotated basis (sign rule on the nearest-neighbour bonds):
        # same spectrum, but the sign structure of the unfrustrated model is absorbed into H.
        self.cfg, self.n_sites, self.chunk, self.real_sign = cfg, n_sites, chunk, real_sign
        if real_sign and flip_sym:
            raise ValueError("real_sign and flip_sym are not combined")
        if trans_sym not in (0, 1, -1) or (trans_sym and (flip_sym or real_sign)) or not 2 <= trans_n <= n_sites:
            raise ValueError("trans_sym is 0, +1 or -1, 2 <= trans_n <= n_sites, and it is not combined with flip_sym / real_sign")
        self.trans_sym, n_tr = trans_sym, (trans_n if trans_sym else 1)
        tr_sign = jnp.asarray([float(trans_sym) ** r for r in range(n_tr)]) if trans_sym else None
        graph = nk.graph.Chain(n_sites, pbc=True, max_neighbor_order=2)
        self.hilbert = nk.hilbert.Spin(0.5, n_sites, total_sz=0)
        ha = nk.operator.Heisenberg(self.hilbert, graph, J=[1.0, j2], sign_rule=[marshall, False])
        op = ha.to_jax_operator()
        self.n_conn = int(op.max_conn_size)

        template = init_params(jax.random.PRNGKey(0), cfg)
        self.theta0, self.unravel = ravel_pytree(template)
        self.n_params = int(self.theta0.size)
        self.blocks = _layer_blocks(template)
        unravel = self.unravel

        # flip_sym=True: spin-flip-even wavefunction built from the same network,
        #     |psi_sym(s)|^2 = [p(s) + p(-s)] / 2,   arg psi_sym(s) = phi(c(s)),  c(s) = s or -s with first spin up.
        # It stays exactly normalized and exactly samplable (draw s from p, flip it with probability 1/2);
        # the price is two network evaluations per configuration.
        #
        # real_sign=True: real wavefunction with a signed factor, from the same network and the same two heads,
        #     psi(s) = sqrt(q(s)) g(s),   g(s) = sqrt(2) cos(phi(s) + pi/4)   (= sqrt(2) Re[e^{i pi/4} e^{i phi}]).
        # q is the autoregressive distribution and is what gets sampled; g changes sign by passing through zero
        # (phi = pi/4) while q stays finite there, so configurations whose sign is flipping are still visited.
        # phi in {0, pi} gives g = +-1, i.e. every real state of the polar ansatz is represented; at phi = 0
        # g = 1 with dg/dphi = -1, so the sign channel has a first-order gradient from the start.
        # `single` / `wave` then return (1/2 log q, g) instead of (1/2 log p, phi).
        #
        # trans_sym = chi (+1 or -1): translation-projected wavefunction from the same network,
        #     psi_sym(s) = sum_{r < G} chi^r psi(T^r s),   G = trans_n,   T = shift by one site.
        # G = n_sites is the exact projection onto momentum 0 (chi = +1) or pi (chi = -1).  G = 2 costs two evaluations
        # and is exact only if psi is invariant under T^2; it is aimed at dimerization, which breaks T but keeps T^2.
        # psi_sym is not normalized.  It is sampled through the mixture q(s) = (1/G) sum_r p(T^r s) (draw s from p,
        # shift it back by a random r), with importance weights |psi_sym|^2 / q <= G^2 (Cauchy-Schwarz).
        def single(theta, s):
            if trans_sym:
                z = jnp.stack([jnp.stack(log_psi(unravel(theta), jnp.roll(s, r), cfg)) for r in range(n_tr)])
                m = jax.lax.stop_gradient(jnp.max(z[:, 0]))
                a = tr_sign * jnp.exp(z[:, 0] - m)
                re, im = jnp.sum(a * jnp.cos(z[:, 1])), jnp.sum(a * jnp.sin(z[:, 1]))
                return jnp.stack([m + 0.5 * jnp.log(re**2 + im**2 + 1e-300), jnp.arctan2(im, re)])
            hl, phi = log_psi(unravel(theta), s, cfg)
            if real_sign:
                return jnp.stack([hl, jnp.sqrt(2.0) * jnp.cos(phi + 0.25 * jnp.pi)])
            if flip_sym:
                hl2, phi2 = log_psi(unravel(theta), -s, cfg)
                hl = 0.5 * (jnp.logaddexp(2.0 * hl, 2.0 * hl2) - jnp.log(2.0))
                phi = jnp.where(s[0] > 0, phi, phi2)
            return jnp.stack([hl, phi])

        def wave(theta, configs):
            out = jax.lax.map(lambda s: single(theta, s), configs, batch_size=max(1, chunk // n_tr))
            return out[:, 0], out[:, 1]

        def eloc(theta, configs):
            def one(s):
                xp, mels = op.get_conn_padded(s.astype(jnp.int8))
                z0 = single(theta, s)
                zp = jax.vmap(lambda c: single(theta, c.astype(jnp.int32)))(xp)
                return jnp.sum(mels * jnp.exp((zp[:, 0] - z0[0]) + 1j * (zp[:, 1] - z0[1])))

            return jax.lax.map(one, configs, batch_size=max(1, chunk // (self.n_conn * n_tr)))

        def eta(theta, configs):
            """real_sign: (H psi)(s) / sqrt(q(s)) = sum_s' H_ss' sqrt(q(s') / q(s)) g(s'); no division by g(s)."""

            def one(s):
                xp, mels = op.get_conn_padded(s.astype(jnp.int8))
                z0 = single(theta, s)
                zp = jax.vmap(lambda c: single(theta, c.astype(jnp.int32)))(xp)
                return jnp.sum(jnp.real(mels) * jnp.exp(zp[:, 0] - z0[0]) * zp[:, 1])

            return jax.lax.map(one, configs, batch_size=max(1, chunk // self.n_conn))

        def neighbours(s):
            """Padded connected configurations of s and the mask of genuine off-diagonal neighbours."""
            xp, mels = op.get_conn_padded(s.astype(jnp.int8))
            mask = (mels != 0) & jnp.any(xp != s.astype(xp.dtype), axis=-1)
            return xp, mels, mask

        def eloc_blur(theta, configs):
            """Local energies and sum_{x ~ x'} p(x) / (N_conn(x) p(x')) for every x' in configs."""

            def one(s):
                xp, mels, mask = neighbours(s)
                z0 = single(theta, s)
                zp = jax.vmap(lambda c: single(theta, c.astype(jnp.int32)))(xp)
                e = jnp.sum(mels * jnp.exp((zp[:, 0] - z0[0]) + 1j * (zp[:, 1] - z0[1])))
                n_conn = jax.vmap(lambda c: neighbours(c)[2].sum())(xp)
                ratio = jnp.sum(jnp.where(mask, jnp.exp(2.0 * (zp[:, 0] - z0[0])) / jnp.maximum(n_conn, 1), 0.0))
                return e, ratio

            return jax.lax.map(one, configs, batch_size=max(1, chunk // self.n_conn))

        def blur(configs, key, q):
            """With probability q replace each configuration by a uniformly chosen connected one."""

            def one(s, k):
                k1, k2 = jax.random.split(k)
                xp, _, mask = neighbours(s)
                j = jax.random.categorical(k1, jnp.where(mask, 0.0, -jnp.inf))
                move = (jax.random.uniform(k2) < q) & jnp.any(mask)
                return jnp.where(move, xp[j].astype(s.dtype), s)

            return jax.vmap(one)(configs, jax.random.split(key, configs.shape[0]))

        def x_matvec(theta, configs, w, v):
            """X v, shape (2M,): one forward-mode pass."""
            _, (dhl, dphi) = jax.jvp(lambda t: wave(t, configs), (theta,), (v,))
            sw = jnp.sqrt(w)
            return jnp.concatenate([sw * (dhl - w @ dhl), sw * (dphi - w @ dphi)])

        def x_rmatvec(theta, configs, w, u):
            """X^T u, shape (P,): one reverse-mode pass."""
            m = configs.shape[0]
            sw = jnp.sqrt(w)
            cot = lambda c: sw * c - w * (sw @ c)
            _, vjp = jax.vjp(lambda t: wave(t, configs), theta)
            return vjp((cot(u[:m]), cot(u[m:])))[0]

        self.wave_fn = wave  # un-jitted, for use inside jitted losses
        self.wave = jax.jit(wave)
        self.eloc = jax.jit(eloc)
        self.eta = jax.jit(eta)
        self.eloc_blur = jax.jit(eloc_blur)
        self.blur = jax.jit(blur)
        def draw(theta, key, n, temp=1.0):
            if not (flip_sym or trans_sym):
                return sample(unravel(theta), key, cfg, n, temp)  # same random stream as before the options existed
            k1, k2 = jax.random.split(key)
            s = sample(unravel(theta), k1, cfg, n, temp)
            if trans_sym:  # s' = T^-r s, so that T^r s' = s: density (1/G) sum_r p(T^r s')
                return jax.vmap(lambda c, r: jnp.roll(c, -r))(s, jax.random.randint(k2, (n,), 0, n_tr))
            return jnp.where(jax.random.bernoulli(k2, 0.5, (n, 1)), -s, s)

        def log_q_one(theta, s, temp):
            if trans_sym:
                lqs = jnp.stack([log_q(unravel(theta), jnp.roll(s, r), cfg, temp) for r in range(n_tr)])
                return jax.scipy.special.logsumexp(lqs) - jnp.log(float(n_tr))
            lq = log_q(unravel(theta), s, cfg, temp)
            return jnp.logaddexp(lq, log_q(unravel(theta), -s, cfg, temp)) - jnp.log(2.0) if flip_sym else lq

        self.sample = jax.jit(draw, static_argnums=2)
        self.log_q = jax.jit(lambda theta, configs, temp: jax.lax.map(lambda s: log_q_one(theta, s, temp), configs, batch_size=chunk))
        self.x_matvec = jax.jit(x_matvec)
        self.x_rmatvec = jax.jit(x_rmatvec)
        self._jac = jax.jit(
            lambda theta, configs: jax.lax.map(lambda s: jax.jacrev(single)(theta, s), configs, batch_size=256)
        )

        self.exact = None
        if exact_eval and self.hilbert.n_states <= 300_000:
            states = jnp.asarray(self.hilbert.all_states(), dtype=jnp.int32)
            H = ha.to_sparse().tocsr()
            if H.shape[0] <= 4000:
                w, v = np.linalg.eigh(H.toarray())
            else:
                w, v = spla.eigsh(H, k=4, which="SA")
                order = np.argsort(w)
                w, v = w[order], v[:, order]
            k = int(np.sum(w - w[0] < 1e-8 * max(1.0, abs(w[0]))))
            perm_z = np.asarray(self.hilbert.states_to_numbers(np.ascontiguousarray(-np.asarray(self.hilbert.all_states()))))
            perm_t = np.asarray(self.hilbert.states_to_numbers(np.ascontiguousarray(np.roll(np.asarray(self.hilbert.all_states()), 1, axis=1))))
            # "exc": the lowest level above the ground space, if the 4 computed states reach it (large systems) or always (small)
            exc = v[:, k : k + int(np.sum(w[k:] - w[k] < 1e-8 * max(1.0, abs(w[0]))))] if k < len(w) else v[:, :0]
            self.exact = {"states": states, "H": H, "e0": float(w[0]), "gs": v[:, :k], "perm_z": perm_z, "perm_t": perm_t, "exc": exc}

    def init(self, seed: int):
        theta, _ = ravel_pytree(init_params(jax.random.PRNGKey(seed), self.cfg))
        return theta

    def batch(self, theta, key, n_samples: int, temp: float = 1.0, blur_q: float = 0.0) -> dict:
        """Draw a batch and freeze everything an inner loop may reuse.

        temp = 1, blur_q = 0 samples |psi_theta|^2 (weights 1/M).  temp > 1 samples the tempered
        proposal; blur_q > 0 applies blurred sampling.  Both attach self-normalized importance
        weights ("p"), so all estimators still target |psi|^2.
        """
        if blur_q > 0.0 and temp != 1.0:
            raise ValueError("use either tempering or blurring, not both")
        if blur_q > 0.0 and self.trans_sym:
            raise ValueError("blurred sampling is not implemented for the translation-projected wavefunction")
        if self.real_sign:
            return self._batch_real(theta, key, n_samples, temp, blur_q)
        k_s, k_b = jax.random.split(key)
        configs = self.sample(theta, k_s, n_samples, temp)
        if blur_q > 0.0:
            configs = self.blur(configs, k_b, blur_q)
        hl, phi = self.wave(theta, configs)
        hl = np.asarray(hl)
        if blur_q > 0.0:
            e, ratio = self.eloc_blur(theta, configs)
            e = np.asarray(e)
            w = 1.0 / ((1.0 - blur_q) + blur_q * np.asarray(ratio))
            w = w / w.sum()
        elif temp == 1.0 and not self.trans_sym:
            w = np.full(n_samples, 1.0 / n_samples)
            e = np.asarray(self.eloc(theta, configs))
        else:
            lw = 2.0 * hl - np.asarray(self.log_q(theta, configs, temp))
            w = np.exp(lw - lw.max())
            w = w / w.sum()
            e = np.asarray(self.eloc(theta, configs))
        mean = np.sum(w * e)
        adv = e - mean
        var = float(np.sum(w * np.abs(adv) ** 2))
        return {
            "configs": configs,
            "hl": hl,
            "phi": np.asarray(phi),
            "p": w,
            "E": float(mean.real),
            "E_imag": float(mean.imag),
            "A": adv,
            "var": var,
            "sem": float(np.sqrt(np.sum(w**2 * np.abs(adv) ** 2))),
            "ess": float(1.0 / np.sum(w**2)),
        }

    def _batch_real(self, theta, key, n_samples, temp, blur_q) -> dict:
        """real_sign: configurations come from q, so every estimator carries the weight g^2 / sum g^2.

        E = sum g eta / sum g^2 and var = sum (eta - E g)^2 / sum g^2 never divide by g.  "A" (= eta / g - E)
        is kept for the diagnostics that expect it; "hq", "g", "eta" are what the linear fidelity loss uses.
        """
        if temp != 1.0 or blur_q > 0.0:
            raise ValueError("real_sign samples q directly; tempering and blurring are not implemented for it")
        k_s, _ = jax.random.split(key)
        configs = self.sample(theta, k_s, n_samples, 1.0)
        hq, g = (np.asarray(x) for x in self.wave(theta, configs))
        eta = np.asarray(self.eta(theta, configs))
        g2 = float(np.sum(g**2))
        w = g**2 / g2
        e = float(np.sum(g * eta) / g2)
        resid = eta - e * g
        safe = np.where(g != 0.0, g, 1.0)
        return {
            "configs": configs,
            "hq": hq,
            "g": g,
            "eta": eta,
            "hl": hq + np.log(np.abs(safe)),
            "phi": np.where(g < 0.0, np.pi, 0.0),
            "p": w,
            "E": e,
            "E_imag": 0.0,
            "A": (np.where(g != 0.0, eta / safe, 0.0) - e).astype(np.complex128),
            "var": float(np.sum(resid**2) / g2),
            "sem": float(np.sqrt(np.sum(g**2 * resid**2)) / g2),
            "ess": float(1.0 / np.sum(w**2)),
        }

    def a_vector(self, loc) -> np.ndarray:
        sw = np.sqrt(loc["p"])
        return np.concatenate([sw * loc["A"].real, sw * loc["A"].imag])

    def geometry(self, theta, loc) -> dict:
        """Add the explicit (2M, P) matrix X, a and the energy gradient g (needs per-sample Jacobians)."""
        jac = np.asarray(self._jac(theta, loc["configs"]))  # (M, 2, P)
        w = loc["p"]
        sw = np.sqrt(w)[:, None]
        jr, ji = jac[:, 0], jac[:, 1]
        X = np.concatenate([sw * (jr - w @ jr), sw * (ji - w @ ji)], axis=0)
        a = self.a_vector(loc)
        out = dict(loc)
        out.update(X=X, a=a, g=2.0 * X.T @ a)
        return out

    def exact_stats(self, theta) -> dict:
        """Exact energy error and ground-space infidelity on the full basis (small systems only)."""
        ex = self.exact
        hl, phi = self.wave(theta, ex["states"])
        if self.real_sign:  # (1/2 log q, g)
            psi = (np.exp(np.asarray(hl)) * np.asarray(phi)).astype(np.complex128)
        else:
            psi = np.exp(np.asarray(hl) + 1j * np.asarray(phi))
        psi = psi / np.linalg.norm(psi)
        e = float(np.vdot(psi, ex["H"] @ psi).real)
        p = np.abs(psi) ** 2
        return {
            "rel_err": (e - ex["e0"]) / abs(ex["e0"]),
            "gs_infid": float(1.0 - np.sum(np.abs(ex["gs"].conj().T @ psi) ** 2)),
            # spin-flip symmetry breaking: largest static moment |<sigma^z_i>| (0 for a singlet) and the
            # overlap of |psi| with its spin-flipped copy (1 for a singlet)
            "max_mz": float(np.abs(p @ np.asarray(ex["states"])).max()),
            "flip_amp": float(np.sum(np.sqrt(p * p[ex["perm_z"]]))),
            # Born weight of the configurations whose amplitude has a negative real part
            "neg_w": float(np.sum(p[psi.real < 0.0])),
            # translation by one site, <psi|T|psi>, and the weight on the first excited level
            "trans": float(np.vdot(psi, psi[ex["perm_t"]]).real),
            "w_exc": float(np.sum(np.abs(ex["exc"].conj().T @ psi) ** 2)),
        }


def cgls_matfree(matvec, rmatvec, b, n_iters: int):
    """CGLS for min_x |X x - b|^2 from x = 0 using only X v and X^T u products."""
    r = jnp.asarray(b)
    s = rmatvec(r)
    x = jnp.zeros_like(s)
    p = s
    gamma = s @ s
    for _ in range(n_iters):
        q = matvec(p)
        qq = q @ q
        if float(qq) == 0.0 or float(gamma) == 0.0:
            break
        alpha = gamma / qq
        x = x + alpha * p
        r = r - alpha * q
        s = rmatvec(r)
        gamma_new = s @ s
        p = s + (gamma_new / gamma) * p
        gamma = gamma_new
    return x


def randomized_topk(matvec, rmatvec, n_rows: int, k: int, key, oversample: int = 10, power_iters: int = 1):
    """Top-k eigen-directions of G = X^T X from matrix-free products (randomized subspace iteration).

    Returns (V (P, k) with orthonormal columns, eigenvalues (k,), number of X / X^T products used).
    """
    r = k + oversample
    omega = jax.random.normal(key, (r, n_rows))
    rm = lambda U: jnp.stack([rmatvec(u) for u in U])  # (r, P)
    mv = lambda V: jnp.stack([matvec(v) for v in V])  # (r, n_rows)
    q, _ = jnp.linalg.qr(rm(omega).T)
    n_prod = r
    for _ in range(power_iters):
        q, _ = jnp.linalg.qr(rm(mv(q.T)).T)
        n_prod += 2 * r
    b = mv(q.T).T  # (n_rows, r)
    n_prod += r
    _, sv, vt = jnp.linalg.svd(b, full_matrices=False)
    return q @ vt.T[:, :k], sv[:k] ** 2, n_prod
