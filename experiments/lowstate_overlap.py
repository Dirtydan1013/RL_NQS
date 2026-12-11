"""Where does a trained state sit in the exact low-energy spectrum?  (N <= 16, full basis.)

For each saved parameter vector: weights on the lowest eigenstates, one-site translation <psi|T|psi>, and the
dimer order parameter  D = mean_i (-1)^i <S_i . S_{i+1}>  (zero for a translation-invariant state).

    python experiments/lowstate_overlap.py --j2 0.7 --d-model 64 --n-layers 6 results/sfinal_X.npy ...
"""

from __future__ import annotations

import argparse

import jax.numpy as jnp
import numpy as np
import scipy.sparse.linalg as sla

from rlnqs.model import ModelConfig
from rlnqs.sampled import SampledSystem

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+")
ap.add_argument("--n-sites", type=int, default=16)
ap.add_argument("--j2", type=float, required=True)
ap.add_argument("--d-model", type=int, default=32)
ap.add_argument("--n-layers", type=int, default=4)
ap.add_argument("--k", type=int, default=6)
ap.add_argument("--trans-sym", type=int, default=0)
ap.add_argument("--trans-n", type=int, default=2)
args = ap.parse_args()

n = args.n_sites
sys_ = SampledSystem(n, args.j2, ModelConfig(n_sites=n, d_model=args.d_model, n_layers=args.n_layers), trans_sym=args.trans_sym, trans_n=args.trans_n)
ex = sys_.exact
states = np.asarray(ex["states"])
H = ex["H"]
w, v = sla.eigsh(H, k=args.k, which="SA") if not isinstance(H, np.ndarray) else np.linalg.eigh(H)
order = np.argsort(w)[: args.k]
w, v = w[order], v[:, order]
index = {tuple(s): i for i, s in enumerate(states.tolist())}
perm_t = np.array([index[tuple(np.roll(s, 1))] for s in states.tolist()])
# momentum of each eigenstate from <v|T|v> (meaningful when the level is not degenerate)
tv = [float(v[:, i] @ v[perm_t, i]) for i in range(args.k)]
print("levels E - E0:", " ".join(f"{x - w[0]:.4f}" for x in w))
print("<T> of levels:", " ".join(f"{x:+.2f}" for x in tv))
print("(E - E0) / |E0|:", " ".join(f"{(x - w[0]) / abs(w[0]):.2e}" for x in w))
# diagonal-in-z part is not enough for S.S; build bond operators from H's structure instead: use exchange directly
z = 1 - 2 * states if states.max() == 1 and states.min() == 0 else states


def bond(psi, i):
    j = (i + 1) % n
    zz = 0.25 * np.sum(np.abs(psi) ** 2 * z[:, i] * z[:, j])
    anti = z[:, i] != z[:, j]
    flipped = states.copy()
    flipped[:, [i, j]] = flipped[:, [j, i]]
    perm = np.array([index[tuple(s)] for s in flipped.tolist()])
    return float(zz + 0.5 * np.sum((np.conj(psi) * psi[perm]).real * anti))


for f in args.files:
    theta = np.load(f)
    hl, phi = sys_.wave(jnp.asarray(theta), ex["states"])
    psi = np.exp(np.asarray(hl) + 1j * np.asarray(phi))
    psi = psi / np.linalg.norm(psi)
    wts = np.abs(v.T @ psi) ** 2
    b = np.array([bond(psi, i) for i in range(n)])
    dimer = float(np.mean(b * (-1.0) ** np.arange(n)))
    e = float(np.vdot(psi, H @ psi).real)
    print(f"{f.split('sfinal_')[-1][:-4]}: rel_err {(e - w[0]) / abs(w[0]):.2e} weights {' '.join(f'{x:.3f}' for x in wts)} rest {1 - wts.sum():.3f} <T> {np.vdot(psi, psi[perm_t]).real:+.3f} dimer {dimer:+.3f} bond mean {b.mean():+.3f}")
