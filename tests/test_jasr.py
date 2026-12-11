import numpy as np
import pytest

from rlnqs.exact import Exact, Kernel, build_problem
from rlnqs.jasr import JasrConfig, jasr_init, jasr_step
from rlnqs.model import ModelConfig


@pytest.fixture(scope="module")
def geo():
    prob = build_problem(n_sites=8, j2=0.5)
    ex = Exact(prob, ModelConfig(n_sites=8, d_model=16, n_layers=2, n_heads=2, phase_init_std=0.5))
    return ex, ex.geometry(ex.init(seed=1))


def cos(u, v):
    return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))


def test_port_reduces_to_damped_sr_with_fixed_norm(geo):
    ex, g = geo
    ker = Kernel(g["X"], g["a"])
    cfg = JasrConfig(learning_rate=0.05, damping=1e-3, max_cond_num=None, robust_gamma=None, spring_mu=None, march_beta=None)
    step, state = jasr_step(g["X"], g["g"], g["p"], jasr_init(ex.n_params), cfg)
    assert np.linalg.norm(step) == pytest.approx(0.05, rel=1e-6)
    assert cos(step, ker.sr(1.0, 1e-3 / ker.w.max())) == pytest.approx(1.0, abs=1e-6)
    assert np.all(state["acc_var"] == 1.0)


def test_spring_momentum_and_march_metric_change_the_step(geo):
    ex, g = geo
    base = JasrConfig(learning_rate=0.05, spring_mu=None, march_beta=None)
    s0, st = jasr_step(g["X"], g["g"], g["p"], jasr_init(ex.n_params), base)
    spring = JasrConfig(learning_rate=0.05, spring_mu=0.9, march_beta=None)
    s1, _ = jasr_step(g["X"], g["g"], g["p"], st, spring)
    march = JasrConfig(learning_rate=0.05, spring_mu=None, march_beta=0.5)
    s2, st2 = jasr_step(g["X"], g["g"], g["p"], jasr_init(ex.n_params), march)
    assert cos(s0, s1) < 0.999999 and cos(s0, s2) < 0.999999
    assert st2["acc_var"].min() < 1.0 < st2["acc_var"].max()
    for s in (s0, s1, s2):
        assert np.all(np.isfinite(s)) and -(g["g"] @ s) > 0  # descent direction
