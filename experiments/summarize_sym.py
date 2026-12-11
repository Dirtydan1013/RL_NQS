"""Outcome table for the symmetry-breaking experiments: python experiments/summarize_sym.py 'K_N16_*' ['L_*' ...]"""

import fnmatch
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parent.parent / "results"


def load(patterns):
    runs = {}
    for f in sorted(RESULTS.glob("strain_*.json")):
        tag = f.stem[len("strain_") :]
        if any(fnmatch.fnmatch(tag, p) for p in patterns):
            d = json.loads(f.read_text())
            if "max_mz" in d["log"]:  # older runs did not log the symmetry diagnostics
                runs[tag] = d
    return runs


def summarize(d):
    L = {k: np.asarray(v) for k, v in d["log"].items()}
    ok = np.isfinite(L["rel_err"])
    st, err, mz, flip = L["step"][ok], L["rel_err"][ok], L["max_mz"][ok], L["flip_amp"][ok]
    first = lambda mask: int(st[mask][0]) if mask.any() else None
    return {
        "steps": int(L["step"][-1]) + 1,
        "final": float(d["final"]["rel_err"]),
        "best": float(err.min()),
        "t_1e-2": first(err < 1e-2),
        "t_1e-3": first(err < 1e-3),
        "mz0": float(mz[0]),
        "mz_max": float(mz.max()),
        "mz_end": float(d["final"]["max_mz"]),
        "flip0": float(flip[0]),
        "flip_min": float(flip.min()),
        "flip_end": float(d["final"]["flip_amp"]),
        "t_sym": first(flip > 0.95),  # first evaluation at which the state is (again) spin-flip symmetric
        "varI_share_first50": float(np.nanmean((L["var_I"] / np.maximum(L["var"], 1e-300))[:50])),
    }


def main():
    runs = load([a for a in sys.argv[1:] if not a.startswith("-")] or ["K_*", "L_*"])
    groups = defaultdict(dict)
    for tag, d in runs.items():
        m = re.match(r"(.*)_s(\d+)$", tag)
        groups[m.group(1)][int(m.group(2))] = summarize(d)
    med = lambda xs: float(np.median(xs)) if len(xs) else float("nan")
    print(f"{'arm':22s} {'n':>2s} {'<1e-3':>5s} {'<1e-2':>5s} {'stuck':>5s} {'med t(1e-3)':>11s} {'med final':>9s} {'mz0':>5s} {'mz_end(stuck)':>13s} {'flip_end(stuck)':>15s} {'varI first50':>12s}")
    for arm in sorted(groups):
        g = list(groups[arm].values())
        ok3, ok2 = [r for r in g if r["t_1e-3"] is not None], [r for r in g if r["t_1e-2"] is not None]
        stuck = [r for r in g if r["t_1e-2"] is None]
        print(
            f"{arm:22s} {len(g):2d} {len(ok3):5d} {len(ok2):5d} {len(stuck):5d} {med([r['t_1e-3'] for r in ok3]):11.0f} {med([r['final'] for r in g]):9.1e} "
            f"{med([r['mz0'] for r in g]):5.2f} {med([r['mz_end'] for r in stuck]):13.2f} {med([r['flip_end'] for r in stuck]):15.2f} {med([r['varI_share_first50'] for r in g]):12.2f}"
        )
    if "-v" in sys.argv:
        for arm in sorted(groups):
            for seed, r in sorted(groups[arm].items()):
                print(f"  {arm}_s{seed}: steps {r['steps']} final {r['final']:.1e} t1e-2 {r['t_1e-2']} t1e-3 {r['t_1e-3']} mz {r['mz0']:.2f}->{r['mz_end']:.2f} (max {r['mz_max']:.2f}) flip {r['flip0']:.2f}->{r['flip_end']:.2f} (min {r['flip_min']:.2f}) t_sym {r['t_sym']}")


if __name__ == "__main__":
    main()
