"""Amplitude / phase split of the local-energy error of saved final states (no training).

With A = E_loc - E, the first-order imaginary-time target is  d(1/2 log p) = -dtau Re A,  d(phi) = -dtau Im A,
so var_R = E_p[(Re A)^2] and var_I = E_p[(Im A)^2] are the sizes of the amplitude and phase residuals the
fidelity loss asks the network to fit.  A real wavefunction (phases locked to {t, t + pi}) has var_I = 0
whatever its signs are; `lock` = 1 - |E_p exp(2 i phi)| measures how far the phases are from that.

    python experiments/channel_check.py [--tags 'F_*'] [--out results/channel_check.json]
"""

from __future__ import annotations

import argparse
import fnmatch
import json
from pathlib import Path

import jax.numpy as jnp
import netket as nk
import numpy as np

from rlnqs.model import ModelConfig
from rlnqs.sampled import SampledSystem

RESULTS = Path(__file__).resolve().parent.parent / "results"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="*", default=["*"])
    ap.add_argument("--out", default=str(RESULTS / "channel_check.json"))
    args = ap.parse_args()

    runs = []
    for f in sorted(RESULTS.glob("sfinal_*.npy")):
        tag = f.stem[len("sfinal_") :]
        meta = RESULTS / f"strain_{tag}.json"
        if meta.exists() and any(fnmatch.fnmatch(tag, p) for p in args.tags):
            runs.append((tag, json.loads(meta.read_text())["args"]))

    ops, systems, out = {}, {}, {}
    print(f"{'tag':42s} {'var_R':>9s} {'var_I':>9s} {'I/(R+I)':>8s} {'lock':>8s} {'entropy/max':>11s} {'n_eff/dim':>9s} {'mz_1':>6s} {'max|mz|':>7s} {'flip_amp':>8s} {'w_even':>6s}")
    for tag, a in sorted(runs, key=lambda r: (r[1]["n_sites"], r[1]["j2"], bool(r[1].get("marshall", False)), r[0])):
        n, j2, marshall = a["n_sites"], a["j2"], bool(a.get("marshall", False))
        if (n, j2, marshall) not in ops:
            hi = nk.hilbert.Spin(0.5, n, total_sz=0)
            chain = nk.graph.Chain(n, pbc=True, max_neighbor_order=2)
            H = nk.operator.Heisenberg(hi, chain, J=[1.0, j2], sign_rule=[marshall, False]).to_sparse().tocsr()
            st = np.asarray(hi.all_states())
            perm_z = np.asarray(hi.states_to_numbers(np.ascontiguousarray(-st)))  # global spin flip (n = 4m: same in the Marshall basis)
            ops[(n, j2, marshall)] = (jnp.asarray(st, dtype=jnp.int32), H, st, perm_z)
        states, H, st, perm_z = ops[(n, j2, marshall)]
        key = (n, a.get("d_model", 32), a.get("n_layers", 4), not a.get("no_residual", False))
        if key not in systems:
            systems[key] = SampledSystem(n, j2, ModelConfig(n_sites=n, d_model=key[1], n_layers=key[2], residual=key[3]), exact_eval=False)
        hl, phi = systems[key].wave(jnp.asarray(np.load(RESULTS / f"sfinal_{tag}.npy")), states)
        hl, phi = np.asarray(hl, dtype=np.float64), np.asarray(phi, dtype=np.float64)
        psi = np.exp(hl - hl.max() + 1j * phi)
        if not np.all(np.isfinite(psi)):
            continue
        p = np.abs(psi) ** 2
        p = p / p.sum()
        keep = p > 1e-200
        hpsi = H @ psi
        eloc = np.where(keep, hpsi / np.where(keep, psi, 1.0), 0.0)
        e = float(np.sum(p * eloc).real)
        adv = eloc - e
        var_r, var_i = float(np.sum(p * adv.real**2)), float(np.sum(p * adv.imag**2))
        lock = float(1.0 - abs(np.sum(p * np.exp(2j * phi))))
        ent = float(-np.sum(p[keep] * np.log(p[keep])))
        n_eff = float(1.0 / np.sum(p**2))
        mz = (p[:, None] * st).sum(0)  # <sigma^z_i>; zero on every site for a singlet
        flip_amp = float(np.sum(np.sqrt(p * p[perm_z])))  # overlap of |psi| with its spin-flipped copy
        sym = psi + psi[perm_z]  # projection on spin-flip even
        w_even = float(np.vdot(sym, sym).real / (4.0 * np.vdot(psi, psi).real))
        e_even = float((np.vdot(sym, H @ sym) / np.vdot(sym, sym)).real) if w_even > 1e-12 else float("nan")
        out[tag] = dict(mz=mz.tolist(), flip_amp=flip_amp, w_even=w_even, e_even=e_even, n_sites=n, j2=j2, marshall=marshall, energy=e, var_R=var_r, var_I=var_i, lock=lock, entropy=ent, entropy_max=float(np.log(p.size)), n_eff=n_eff, dim=int(p.size))
        print(f"{tag:42s} {var_r:9.2e} {var_i:9.2e} {var_i / (var_r + var_i + 1e-300):8.3f} {lock:8.1e} {ent / np.log(p.size):11.3f} {n_eff / p.size:9.2e} {mz[0]:+6.2f} {np.abs(mz).max():7.2f} {flip_amp:8.3f} {w_even:6.3f}", flush=True)
    Path(args.out).write_text(json.dumps(out))


if __name__ == "__main__":
    main()
