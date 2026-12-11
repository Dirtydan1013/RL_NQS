"""Table of exact-mode training runs: outer steps (= local-energy evaluations) to reach each accuracy."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parent.parent / "results"
LEVELS = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5]


def first_below(err, lvl):
    hit = np.nonzero(err < lvl)[0]
    return str(int(hit[0])) if len(hit) else "-"


def main():
    pattern = sys.argv[1] if len(sys.argv) > 1 else ""
    rows = []
    for path in sorted(RESULTS.glob("train_*.json")):
        tag = path.stem[len("train_") :]
        if pattern and pattern not in tag:
            continue
        run = json.loads(path.read_text())
        err = np.array(run["log"]["rel_err"])
        per_step = run["grad_evals"] / max(len(err), 1)
        rows.append((tag, len(err), per_step, [first_below(err, lvl) for lvl in LEVELS], float(np.nanmin(err)), float(err[-1])))
    print(f"{'run':<28s}{'steps':>6s}{'grads/step':>11s}" + "".join(f"{f'<{lvl:.0e}':>8s}" for lvl in LEVELS) + f"{'best':>10s}{'final':>10s}")
    for tag, n, per, hits, best, final in rows:
        print(f"{tag:<28s}{n:>6d}{per:>11.0f}" + "".join(f"{h:>8s}" for h in hits) + f"{best:>10.1e}{final:>10.1e}")


if __name__ == "__main__":
    main()
