"""Symmetry content of saved final states (no training): are stuck runs in the wrong symmetry sector?

For every results/sfinal_<tag>.npy the full-basis wavefunction is rebuilt (physical basis; the Marshall
rotation is undone) and decomposed by total spin, momentum, reflection and spin flip.  The state is then
projected onto the ground state's own sector(s) to see how much of the energy error the projection removes.

    python experiments/symmetry_check.py [--tags 'F_*' 'B_*'] [--out results/symmetry_check.json]
"""

from __future__ import annotations

import argparse
import fnmatch
import json
from pathlib import Path

import jax.numpy as jnp
import netket as nk
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from rlnqs.model import ModelConfig
from rlnqs.sampled import SampledSystem

RESULTS = Path(__file__).resolve().parent.parent / "results"


class Sectors:
    """Symmetry operators of the J1-J2 chain on the S^z = 0 basis, and the ground state's quantum numbers."""

    def __init__(self, n: int, j2: float):
        self.n = n
        hi = nk.hilbert.Spin(0.5, n, total_sz=0)
        st = np.asarray(hi.all_states())
        num = lambda s: np.asarray(hi.states_to_numbers(np.ascontiguousarray(s)))
        self.states = st
        self.dim = st.shape[0]
        self.perm_t = num(np.roll(st, 1, axis=1))  # (T psi)[i] = psi[perm_t[i]]
        self.perm_r = num(st[:, ::-1])  # bond-centred reflection i -> n-1-i
        self.perm_z = num(-st)  # global spin flip
        self.marshall = np.where((st[:, ::2] > 0).sum(1) % 2 == 1, -1.0, 1.0)
        chain = nk.graph.Chain(n, pbc=True, max_neighbor_order=2)
        self.H = _real_csr(nk.operator.Heisenberg(hi, chain, J=[1.0, j2], sign_rule=[False, False]))
        full = nk.graph.Graph(edges=[(i, j) for i in range(n) for j in range(i + 1, n)])
        # NetKet's Heisenberg is sum sigma.sigma = 4 sum S.S, so S^2 = 3n/4 + 1/2 sum_{i<j} sigma_i.sigma_j
        self.S2 = (0.5 * _real_csr(nk.operator.Heisenberg(hi, full, J=1.0, sign_rule=False)) + 0.75 * n * sp.identity(self.dim)).tocsr()
        self.spins = np.arange(n // 2 + 1)

        w, v = spla.eigsh(self.H, k=8, which="SA")
        order = np.argsort(w)
        self.levels, v = w[order], v[:, order]
        self.e0 = float(self.levels[0])
        k = int(np.sum(self.levels - self.e0 < 1e-8 * abs(self.e0)))
        self.gs = v[:, :k]
        # quantum numbers of the low-lying levels (degenerate levels show mixed momenta)
        self.level_info = [self.numbers(v[:, i]) for i in range(v.shape[1])]
        # target sectors: S = 0 and every (momentum, reflection parity) present in the ground space
        self.targets = []
        for q in range(n):
            comp = [self.proj_q(self.gs[:, i], q) for i in range(k)]
            g = max(comp, key=np.linalg.norm)
            if np.linalg.norm(g) > 1e-4:
                g = g / np.linalg.norm(g)
                self.targets.append((q, int(np.sign(np.vdot(g, g[self.perm_r]).real))))

    # --- projectors -------------------------------------------------------------------------------------
    def proj_q(self, psi, q: int):
        out, cur = np.zeros(self.dim, complex), psi
        for k in range(self.n):
            out += np.exp(-2j * np.pi * q * k / self.n) * cur
            cur = cur[self.perm_t]
        return out / self.n

    def proj_spin(self, psi, s: int):
        """Lagrange polynomial in S^2 that keeps total spin s only."""
        ev = self.spins * (self.spins + 1.0)
        out = psi
        for s2 in self.spins[::-1]:
            if s2 != s:
                out = (self.S2 @ out - ev[s2] * out) / (ev[s] - ev[s2])
        return out

    def proj_target(self, psi):
        p0 = self.proj_spin(psi, 0)
        out = np.zeros(self.dim, complex)
        for q, r in self.targets:
            c = self.proj_q(p0, q)
            out += 0.5 * (c + r * c[self.perm_r])
        return out

    # --- measurements -----------------------------------------------------------------------------------
    def rel_err(self, psi) -> float:
        return float((np.vdot(psi, self.H @ psi).real / np.vdot(psi, psi).real - self.e0) / abs(self.e0))

    def gs_infid(self, psi) -> float:
        return float(1.0 - np.sum(np.abs(self.gs.conj().T @ psi) ** 2) / np.vdot(psi, psi).real)

    def numbers(self, psi) -> dict:
        psi = psi / np.linalg.norm(psi)
        c, cur = [], psi
        for _ in range(self.n):
            c.append(np.vdot(psi, cur))
            cur = cur[self.perm_t]
        wq = np.fft.fft(np.asarray(c)).real / self.n  # weight of momentum 2 pi q / n
        ws = np.array([np.linalg.norm(self.proj_spin(psi, s)) ** 2 for s in self.spins])
        return {
            "energy": float(np.vdot(psi, self.H @ psi).real),
            "S2": float(np.vdot(psi, self.S2 @ psi).real),
            "w_spin": ws.tolist(),
            "w_q": wq.tolist(),
            "R": float(np.vdot(psi, psi[self.perm_r]).real),
            "Z": float(np.vdot(psi, psi[self.perm_z]).real),
        }

    def analyze(self, psi) -> dict:
        psi = psi / np.linalg.norm(psi)
        out = self.numbers(psi)
        out["rel_err"], out["gs_infid"] = self.rel_err(psi), self.gs_infid(psi)
        out["w_q_target"] = float(sum(out["w_q"][q] for q, _ in self.targets))
        proj = self.proj_target(psi)
        out["w_target"] = float(np.vdot(proj, proj).real)
        if out["w_target"] > 1e-12:
            out["rel_err_proj"], out["gs_infid_proj"] = self.rel_err(proj), self.gs_infid(proj)
        else:
            out["rel_err_proj"], out["gs_infid_proj"] = float("nan"), float("nan")
        return out


def _real_csr(op):
    m = op.to_sparse().tocsr()
    assert abs(m.imag).max() < 1e-12 if np.iscomplexobj(m.data) else True
    return m.real.astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="*", default=["*"], help="glob patterns on the run tag")
    ap.add_argument("--out", default=str(RESULTS / "symmetry_check.json"))
    args = ap.parse_args()

    runs = []
    for f in sorted(RESULTS.glob("sfinal_*.npy")):
        tag = f.stem[len("sfinal_") :]
        meta = RESULTS / f"strain_{tag}.json"
        if meta.exists() and any(fnmatch.fnmatch(tag, p) for p in args.tags):
            d = json.loads(meta.read_text())
            runs.append((tag, d["args"], (d.get("final") or {}).get("rel_err", float("nan"))))
    print(f"{len(runs)} states", flush=True)

    sectors, systems, out = {}, {}, {}
    for tag, a, logged in sorted(runs, key=lambda r: (r[1]["n_sites"], r[1]["j2"], r[0])):
        n, j2 = a["n_sites"], a["j2"]
        if (n, j2) not in sectors:
            sec = sectors[(n, j2)] = Sectors(n, j2)
            print(f"\n=== N={n} J2={j2}  dim {sec.dim}  E0 {sec.e0:.8f}  target sectors S=0, (q, R) in {sec.targets}")
            assert abs(np.linalg.norm(sec.proj_spin(sec.gs[:, 0], 0)) - 1) < 1e-6, "S^2 construction"
            for e, info in zip(sec.levels, sec.level_info):
                qs = {q: round(w, 3) for q, w in enumerate(info["w_q"]) if w > 1e-3}
                print(f"    level E-E0 {e - sec.e0:9.5f}  S(S+1) {info['S2']:6.3f}  momenta {qs}  R {info['R']:+.3f}")
            print(f"{'tag':42s} {'rel_err':>9s} {'gs_infid':>9s} {'<S^2>':>7s} {'w(S=0)':>7s} {'w(q ok)':>7s} {'<R>':>6s} {'<Z>':>6s} {'w(target)':>9s} {'err proj':>9s} {'infid proj':>10s}", flush=True)
        sec = sectors[(n, j2)]
        key = (n, a.get("d_model", 32), a.get("n_layers", 4), not a.get("no_residual", False))
        if key not in systems:
            cfg = ModelConfig(n_sites=n, d_model=key[1], n_layers=key[2], residual=key[3])
            systems[key] = SampledSystem(n, j2, cfg, exact_eval=False)
        hl, phi = systems[key].wave(jnp.asarray(np.load(RESULTS / f"sfinal_{tag}.npy")), jnp.asarray(sec.states, dtype=jnp.int32))
        hl = np.asarray(hl, dtype=np.float64)
        psi = np.exp(hl - hl.max() + 1j * np.asarray(phi, dtype=np.float64))
        if a.get("marshall", False):
            psi = psi * sec.marshall
        if not np.all(np.isfinite(psi)):
            print(f"{tag:42s} non-finite wavefunction, skipped")
            continue
        res = sec.analyze(psi)
        res.update(n_sites=n, j2=j2, marshall=bool(a.get("marshall", False)), logged_rel_err=logged)
        out[tag] = res
        flag = "" if not np.isfinite(logged) or abs(res["rel_err"] - logged) <= 1e-6 + 1e-3 * abs(logged) else "  (differs from logged %.3e)" % logged
        print(
            f"{tag:42s} {res['rel_err']:9.2e} {res['gs_infid']:9.2e} {res['S2']:7.3f} {res['w_spin'][0]:7.4f} {res['w_q_target']:7.4f} "
            f"{res['R']:+6.3f} {res['Z']:+6.3f} {res['w_target']:9.4f} {res['rel_err_proj']:9.2e} {res['gs_infid_proj']:10.2e}{flag}",
            flush=True,
        )
    Path(args.out).write_text(json.dumps(out))


if __name__ == "__main__":
    main()
