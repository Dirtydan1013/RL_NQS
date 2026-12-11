import time, numpy as np, jax
from rlnqs.exact import Exact, Kernel, build_problem
from rlnqs.model import ModelConfig
print(jax.devices())
prob = build_problem(12, 0.5)
ex = Exact(prob, ModelConfig(n_sites=12)); th = np.asarray(ex.init(0))
ex.geometry(th)
t=time.time(); geo = ex.geometry(th); t1=time.time()-t
Kernel(geo["X"], geo["a"])
t=time.time(); ker = Kernel(geo["X"], geo["a"]); t2=time.time()-t
print(f"geometry {t1:.2f}s kernel {t2:.2f}s eta_GD {ker.eta(-geo['g']):.4f} rank {ker.keep.sum()}")
