"""Table of sampled training runs (results/strain_*.json)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parent.parent / "results"
LEVELS = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5]


def main():
    pattern = sys.argv[1] if len(sys.argv) > 1 else ""
    head = f"{'run':<30s}{'M':>6s}{'steps':>7s}{'g/step':>8s}" + "".join(f"{f'<{l:.0e}':>8s}" for l in LEVELS)
    print(head + f"{'best':>10s}{'final':>10s}{'train_res':>10s}{'val_res':>9s}")
    for path in sorted(RESULTS.glob("strain_*.json")):
        tag = path.stem[len("strain_") :]
        if pattern and pattern not in tag:
            continue
        run = json.loads(path.read_text())
        log = run["log"]
        err, steps = np.array(log["rel_err"]), np.array(log["step"])
        ok = np.isfinite(err)
        hits = []
        for lvl in LEVELS:
            below = steps[ok][err[ok] < lvl]
            hits.append(str(int(below[0])) if len(below) else "-")
        val, tr = np.array(log["val_res"]), np.array(log["train_res"])
        has_val = np.isfinite(val)
        late = has_val & (steps >= steps.max() / 2)
        print(
            f"{tag:<30s}{run['args']['n_samples']:>6d}{len(steps):>7d}{run['grad_evals'] / max(len(steps), 1):>8.0f}"
            + "".join(f"{h:>8s}" for h in hits)
            + f"{np.nanmin(err):>10.1e}{run['final'].get('rel_err', float('nan')):>10.1e}"
            + f"{np.median(tr[late]) if late.any() else float('nan'):>10.2f}{np.median(val[late]) if late.any() else float('nan'):>9.2f}"
        )


if __name__ == "__main__":
    main()
