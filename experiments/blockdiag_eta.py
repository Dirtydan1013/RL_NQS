"""Fraction of SR-optimal progress kept by the layer-block-diagonal QGT (best case for K-FAC) at checkpoints."""

from __future__ import annotations

import sys

import numpy as np

from rlnqs.exact import Exact, Kernel, blockdiag_sr, build_problem
from rlnqs.model import ModelConfig

prob = build_problem(12, 0.5)
ex = Exact(prob, ModelConfig(n_sites=12))
lams = [1e-2, 1e-3, 1e-4, 1e-6]
print(f"{'checkpoint':<44s}{'rel_err':>9s}" + "".join(f"{f'full {l:.0e}':>11s}{f'block {l:.0e}':>12s}" for l in lams), flush=True)
for name in sys.argv[1:]:
    theta = np.asarray(ex.init(0)) if name == "init" else np.load(name)
    geo = ex.geometry(theta)
    ker = Kernel(geo["X"], geo["a"])
    row = ""
    for lam in lams:
        full = ker.eta(ker.sr(1.0, lam))
        block = ker.eta(blockdiag_sr(geo["X"], geo["a"], ex.blocks, 1.0, lam * ker.w.max()))
        row += f"{full:>11.3f}{block:>12.3f}"
    rel = (geo["E"] - prob.e0) / abs(prob.e0)
    print(f"{name.split('/')[-1]:<44s}{rel:>9.1e}{row}", flush=True)
