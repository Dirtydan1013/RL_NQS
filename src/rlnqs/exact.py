"""Full-basis (no Monte Carlo) quantities for small systems.

Everything here is exact up to floating point, so optimizer geometry can be studied
without sampling noise.  Conventions (theta real, psi = exp(hl + i phi), hl = 1/2 log p):

    O_R = d hl / d theta,   O_I = d phi / d theta,   A = E_loc - E = A_R + i A_I
    X   = [sqrt(p) (O_R - <O_R>) ; sqrt(p) (O_I - <O_I>)]      shape (2D, P)
    a   = [sqrt(p) A_R ; sqrt(p) A_I]                          shape (2D,)
    G   = X^T X          (quantum geometric tensor, real part)
    g   = grad E = 2 X^T a
    SR / imaginary-time TDVP:  X dtheta = -dtau * a  (min-norm least squares)
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import netket as nk
import numpy as np
from jax.flatten_util import ravel_pytree

from .model import ModelConfig, init_params, log_psi


@dataclass
class Problem:
    n_sites: int
    j2: float
    states: jnp.ndarray  # (D, N) in {-1, +1}
    H: jnp.ndarray  # (D, D) real symmetric
    e0: float
    e_max: float
    gs: np.ndarray  # (D, k) orthonormal basis of the ground space

    @property
    def dim(self) -> int:
        return self.states.shape[0]


def build_problem(n_sites: int = 12, j2: float = 0.5, constrain_sz: bool = True) -> Problem:
    """J1-J2 Heisenberg chain (J1 = 1, PBC, no sign rule), Pauli-matrix convention."""
    graph = nk.graph.Chain(n_sites, pbc=True, max_neighbor_order=2)
    hi = nk.hilbert.Spin(0.5, n_sites, total_sz=0 if constrain_sz else None)
    ha = nk.operator.Heisenberg(hi, graph, J=[1.0, j2], sign_rule=[False, False])
    H = np.asarray(ha.to_dense(), dtype=np.float64)
    w, v = np.linalg.eigh(H)
    k = int(np.sum(w - w[0] < 1e-9 * max(1.0, abs(w[0]))))
    return Problem(
        n_sites=n_sites,
        j2=j2,
        states=jnp.asarray(hi.all_states(), dtype=jnp.int32),
        H=jnp.asarray(H),
        e0=float(w[0]),
        e_max=float(w[-1]),
        gs=v[:, :k],
    )


def _layer_blocks(params) -> list[np.ndarray]:
    """Index sets of the flat parameter vector, one per layer (weight and bias together).

    These are the blocks a layer-wise curvature approximation such as K-FAC keeps.
    """
    leaves, _ = jax.tree_util.tree_flatten_with_path(params)
    groups, start = {}, 0
    for path, leaf in leaves:
        key = str(path[:-1]) if len(path) > 1 else str(path)
        groups.setdefault(key, []).append(np.arange(start, start + leaf.size))
        start += leaf.size
    return [np.concatenate(v) for v in groups.values()]


def blockdiag_sr(X: np.ndarray, a: np.ndarray, blocks: list[np.ndarray], dtau: float, lam: float) -> np.ndarray:
    """SR with the QGT restricted to its exact layer-diagonal blocks (cross-layer terms dropped).

    Solves (G_bb + lam) dtheta_b = -dtau X_b^T a per layer.  K-FAC additionally factorizes each
    block as a Kronecker product, so this is the best case for that family of approximations.
    """
    out = np.zeros(X.shape[1])
    aj, eye = jnp.asarray(a), jnp.eye(X.shape[0])
    for idx in blocks:
        Xb = jnp.asarray(X[:, idx])
        out[idx] = np.asarray(-dtau * Xb.T @ jnp.linalg.solve(Xb @ Xb.T + lam * eye, aj))
    return out


class Exact:
    """Exact evaluator for one (problem, model) pair, working on flat parameter vectors."""

    def __init__(self, problem: Problem, cfg: ModelConfig, key=None):
        self.problem = problem
        self.cfg = cfg
        template = init_params(jax.random.PRNGKey(0) if key is None else key, cfg)
        self.theta0, self.unravel = ravel_pytree(template)
        self.n_params = int(self.theta0.size)
        self.blocks = _layer_blocks(template)
        states = problem.states

        def single(theta, s):
            hl, phi = log_psi(self.unravel(theta), s, cfg)
            return jnp.stack([hl, phi])

        def wave(theta):
            out = jax.vmap(lambda s: single(theta, s))(states)
            return out[:, 0], out[:, 1]

        self.wave = jax.jit(wave)
        self._jac = jax.jit(lambda theta: jax.vmap(jax.jacrev(single), in_axes=(None, 0))(theta, states))

        def energy(theta):
            hl, phi = wave(theta)
            psi = jnp.exp(hl + 1j * phi)
            return (jnp.vdot(psi, problem.H @ psi) / jnp.vdot(psi, psi)).real

        self.energy = jax.jit(energy)
        self.energy_grad = jax.jit(jax.grad(energy))

    def init(self, seed: int):
        theta, _ = ravel_pytree(init_params(jax.random.PRNGKey(seed), self.cfg))
        return theta

    def psi(self, theta) -> np.ndarray:
        hl, phi = self.wave(theta)
        psi = np.exp(np.asarray(hl) + 1j * np.asarray(phi))
        return psi / np.linalg.norm(psi)

    def local(self, theta) -> dict:
        """Frozen reference quantities at theta (everything a sample-reuse inner loop may use)."""
        hl, phi = self.wave(theta)
        hl, phi = np.asarray(hl), np.asarray(phi)
        psi = np.exp(hl + 1j * phi)
        norm = np.vdot(psi, psi).real
        p = np.abs(psi) ** 2 / norm
        hpsi = np.asarray(self.problem.H) @ psi
        e = (np.vdot(psi, hpsi) / norm).real
        adv = hpsi / psi - e
        return {
            "hl": hl,
            "phi": phi,
            "p": p,
            "norm": norm,
            "E": e,
            "A": adv,
            "var": float(np.sum(p * np.abs(adv) ** 2)),
        }

    def geometry(self, theta) -> dict:
        loc = self.local(theta)
        p, adv = loc["p"], loc["A"]
        jac = np.asarray(self._jac(theta))  # (D, 2, P)
        sq = np.sqrt(p)[:, None]
        jr, ji = jac[:, 0], jac[:, 1]
        X = np.concatenate([sq * (jr - p @ jr), sq * (ji - p @ ji)], axis=0)
        a = np.concatenate([np.sqrt(p) * adv.real, np.sqrt(p) * adv.imag])
        loc.update(X=X, a=a, g=2.0 * X.T @ a)
        return loc


def fidelity(psi1: np.ndarray, psi2: np.ndarray) -> float:
    return float(np.abs(np.vdot(psi1, psi2)) ** 2 / (np.vdot(psi1, psi1).real * np.vdot(psi2, psi2).real))


def infidelity(psi1: np.ndarray, psi2: np.ndarray) -> float:
    """1 - F computed as a least-squares residual (no cancellation for nearby states)."""
    c = np.vdot(psi2, psi1) / np.vdot(psi2, psi2)
    res = psi1 - c * psi2
    return float(np.vdot(res, res).real / np.vdot(psi1, psi1).real)


def ground_space_infidelity(psi: np.ndarray, gs: np.ndarray) -> float:
    psi = psi / np.linalg.norm(psi)
    return float(1.0 - np.sum(np.abs(gs.conj().T @ psi) ** 2))


class Kernel:
    """Eigen-decomposition of the sample-space kernel K = X X^T (the MinSR / NTK matrix)."""

    def __init__(self, X: np.ndarray, a: np.ndarray, rcond: float = 1e-12):
        self.X, self.a = X, a
        Xj = jnp.asarray(X)
        w, U = jnp.linalg.eigh(Xj @ Xj.T)  # on the accelerator when one is available
        self.w, self.U = np.clip(np.asarray(w), 0.0, None), np.asarray(U)
        self.keep = self.w > rcond * self.w.max()
        self.ua = U.T @ a
        self.pa_norm = float(np.linalg.norm(self.ua[self.keep]))  # |P_range(X) a|

    def sr(self, dtau: float = 1.0, lam_rel: float = 0.0) -> np.ndarray:
        """dtheta = -dtau * X^T (K + lam)^-1 a  (min-norm; lam = lam_rel * w_max)."""
        if lam_rel == 0.0:
            inv = np.where(self.keep, 1.0 / np.where(self.keep, self.w, 1.0), 0.0)
        else:
            inv = 1.0 / (self.w + lam_rel * self.w.max())
        return -dtau * self.X.T @ (self.U @ (inv * self.ua))

    def half(self, dtau: float = 1.0, lam_rel: float = 0.0) -> np.ndarray:
        """dtheta along -X^T (K + lam)^-1/2 a, rescaled so that |X dtheta| = dtau |P a| (the length of the SR step).

        SR weights the singular directions of X by 1/s, the plain gradient by s; this is the middle, every direction
        with weight 1 (the Jacobian replaced by its polar factor).
        """
        lam = lam_rel * self.w.max()
        inv = np.where(self.keep, 1.0 / np.sqrt(np.where(self.keep, self.w, 1.0) + lam), 0.0)
        d = -self.X.T @ (self.U @ (inv * self.ua))
        return d * dtau * self.pa_norm / np.linalg.norm(self.w * inv * self.ua)

    def eta(self, dtheta: np.ndarray) -> float:
        """G-metric cosine between dtheta and the exact SR direction.

        Equals (energy decrease per unit Fubini-Study distance) / (the SR optimum), to first order.
        """
        d = self.X @ dtheta
        nd = np.linalg.norm(d)
        return float(-(self.a @ d) / (nd * self.pa_norm)) if nd > 0 else 0.0

    def mode_ratio(self, dtheta: np.ndarray) -> np.ndarray:
        """Per-eigenmode effective imaginary-time step: (U^T X dtheta)_i / (-U^T a)_i."""
        c = self.U.T @ (self.X @ dtheta)
        return np.where(self.keep, c / np.where(np.abs(self.ua) > 0, -self.ua, 1.0), np.nan)
