"""CPU-only checks of the paper-pipeline modules, library and paper_k10/pipeline (no scratch data needed).

The equality of these modules with the code that produced the paper numbers is checked
separately on the real data by tests/regression/check_library.py.
"""
import os

import numpy as np
import pytest
import torch

from conftest import REPO_ROOT


# ------------------------------------------------------------------ RBF model

def test_dx_rbf_basis():
    from deepRD.noiseSampler.cvaeModels.cvae.rbf import N_BASIS, R_CUT, dx_rbf, featurize
    centers = torch.linspace(0.0, R_CUT, N_BASIS)
    phi = dx_rbf(centers[:, None])
    assert phi.shape == (N_BASIS, N_BASIS)
    assert torch.allclose(torch.diagonal(phi), torch.ones(N_BASIS))       # each basis peaks at its centre
    assert featurize(torch.rand(5, 25)).shape == (5, 40)


def test_rbf_model_dimensions():
    from deepRD.noiseSampler.cvaeModels.cvae.rbf import CVAE_LF_RBF
    assert CVAE_LF_RBF.assign_dims("dimer", "local_dqipipimririm_rbf16") == (6, 40)
    assert CVAE_LF_RBF.assign_dims("dimer", "local_dqipiririm_rbf16") == (6, 34)


def test_lf_recipe_config():
    from pipeline.lf_train import LFRecipe
    r = LFRecipe.from_dict({"bench_dir": "x", "seed": 1, "dagger_seed_base": 2, "hidden": [256, 256]})
    assert r.rbf and r.raw_cond == "local_dqipipimririm" and r.hidden == (256, 256)
    assert r.dagger_finetune_seed == 900000 and r.oracle_seed == 42     # the paper models' values
    raw = LFRecipe.from_dict({"bench_dir": "x", "seed": 1, "cond_type": "local_dqipi"})
    assert not raw.rbf and raw.raw_cond == "local_dqipi"
    with pytest.raises(ValueError):
        LFRecipe.from_dict({"bench_dir": "x", "seed": 1, "epoch": 3})


# -------------------------------------------------------------- time coarse-graining

def _aboba_dimer(n_steps, dt, Gamma, mass, seed=0):
    """Reduced ABOBA dimer trajectory with known noise increments r (interleaved layout)."""
    from deepRD.noiseSampler.cvaeModels.data.timecg import aboba_deterministic_step_dimer
    g = torch.Generator().manual_seed(seed)
    q1, q2 = torch.zeros(1, 1, 3, dtype=torch.float64), torch.tensor([[[0.9, 0.2, 0.0]]], dtype=torch.float64)
    v1, v2 = torch.zeros_like(q1), torch.zeros_like(q2)
    Q, V, R = [], [], []
    for _ in range(n_steps):
        Q.append((q1, q2)); V.append((v1, v2))
        r1 = 0.02 * torch.randn(q1.shape, generator=g, dtype=torch.float64)
        r2 = 0.02 * torch.randn(q2.shape, generator=g, dtype=torch.float64)
        vd1, vd2 = aboba_deterministic_step_dimer(q1, q2, v1, v2, dt, Gamma, mass)
        n1, n2 = vd1 + r1, vd2 + r2
        q1, q2 = q1 + (v1 + n1) * dt / 2, q2 + (v2 + n2) * dt / 2
        v1, v2 = n1, n2
        R.append((r1, r2))
    il = lambda pairs: torch.cat([torch.cat(p, dim=1) for p in pairs], dim=1)  # noqa: E731
    return il(Q), il(V), il(R)


def test_timecg_k1_returns_the_applied_noise():
    from deepRD.noiseSampler.cvaeModels.data.timecg import compute_r_cg_from_fine_dimer, split_particles
    params = {"dt": 0.05, "Gamma": 0.3, "mass": 54.0}
    q, v, r = _aboba_dimer(200, **params)
    _, _, r_cg = compute_r_cg_from_fine_dimer(q, v, 1, params)
    r1, r2 = split_particles(r)
    c1, c2 = split_particles(r_cg)
    assert torch.allclose(c1, r1[:, :-1], atol=1e-12) and torch.allclose(c2, r2[:, :-1], atol=1e-12)


def test_coarse_rows_layout():
    from deepRD.noiseSampler.cvaeModels.data.timecg import coarse_rows
    params = {"dt": 0.005, "Gamma": 0.3, "mass": 54.0}
    q, v, _ = _aboba_dimer(101, **params)
    T2 = q.shape[1]
    raw = np.zeros((T2, 11))
    raw[:, 0] = np.repeat(np.arange(T2 // 2) * params["dt"], 2)
    raw[:, 1:4], raw[:, 4:7], raw[:, 7] = q[0].numpy(), v[0].numpy(), 1.0
    out = coarse_rows(raw, 10, params)
    assert out.shape == (2 * 10, 11) and out.dtype == raw.dtype       # frames 10, 20, ..., 100
    np.testing.assert_allclose(out[0::2, 0], np.arange(1, 11) * 10 * params["dt"])
    assert np.all(out[:, 7] == 1.0)


# --------------------------------------------------------------------- gain rule

def test_gain_rule():
    from pipeline.gain_selection import fine_grid, select_gain
    assert fine_grid(0.6) == [0.6, 0.65, 0.7, 0.75, 0.8]
    assert fine_grid(0.0) == [0.0, 0.05, 0.1, 0.15, 0.2]
    res = {0.6: {"dvx": 1.023}, 0.7: {"dvx": 1.013}, 0.75: {"dvx": 1.008}, 0.8: {"dvx": 1.004}}
    assert select_gain(res, tol=0.01) == (0.75, True)            # smallest gain inside 1 %
    assert select_gain({0.0: {"dvx": 0.96}, 0.2: {"dvx": 0.95}}, tol=0.01) == (0.0, False)  # else closest


# ----------------------------------------------------------- FD balance, ACF, FPT

def test_fd_identity_com_channel():
    """Var(v) = Var(r) / (1 - a^2 - 2ab) exactly for a force-free AR(1) channel."""
    from deepRD.noiseSampler.cvaeModels.diagnostics import fd_balance as F
    rng = np.random.default_rng(0)
    a, b, n = F.A, -0.004, 400_000
    v = np.zeros(n)
    r = np.zeros(n)
    for i in range(n - 1):
        r[i + 1] = b * v[i] + 0.02 * rng.standard_normal()
        v[i + 1] = a * v[i] + r[i + 1]
    out = F.finish(F.sums(v[1000:-1], r[1001:]))
    assert abs(out["b"] - b) < 5e-4
    assert abs(out["var_v_pred"] / out["var_v"] - 1) < 0.02
    same = {"com": {**out, **{k + "_se": 0.0 for k in ("var_v", "var_r", "b")}}}
    rat = F.ratios(same, same)
    assert rat["sigma_r"] == rat["b"] == rat["T_pred"] == rat["T_meas"] == 1.0


def test_connected_acf_white_noise():
    from deepRD.noiseSampler.cvaeModels.diagnostics.acf import blocked_connected_acf
    x = np.random.default_rng(1).standard_normal((4, 20000))
    acf = blocked_connected_acf(x, 50, 5000)
    assert acf[0] == 1.0 and np.max(np.abs(acf[1:])) < 0.03


def test_segment_and_tau():
    from deepRD.noiseSampler.cvaeModels.diagnostics.compare import Comparison, segment
    assert segment(np.zeros((3, 100)), 30).shape == (9, 30)
    C = Comparison(dt=0.05)
    tau, _ = C.tau0(np.exp(-np.arange(2000) * 0.05 / 2.0))    # tau = 2 ns
    assert abs(tau - 2.0) < 0.03


# ---------------------------------------------------------------- paper configs

def test_paper_configs_parse(monkeypatch):
    import importlib.util
    cfg_dir = REPO_ROOT / "scripts" / "stochasticClosureCVAE" / "paper_k10"
    spec = importlib.util.spec_from_file_location("_common", cfg_dir / "_common.py")
    C = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(C)
    monkeypatch.setenv("DEEPRD_DATA", "/data")
    monkeypatch.setenv("DEEPRD_MD", "/md")
    from pipeline.lf_train import LFRecipe
    for f in sorted((cfg_dir / "configs").glob("*.yaml")):
        assert "${" not in str(C.load_config(f)), f
    lf = C.load_config(cfg_dir / "configs" / "lf.yaml")
    seeds = {}
    for name in lf["models"]:
        e = C.lf_model(lf, name)
        r = LFRecipe.from_dict(e["recipe"])
        assert e["final_stage"] in e["rollouts"] or not e["dagger"]
        if name.startswith("m"):
            seeds[name] = (r.seed, r.dagger_seed_base)
    # provenance.json of models_k10/k10_m1..m6
    assert seeds == {f"m{i}": (20260616 + i, 900000 + 10000 * i) for i in range(1, 7)}
    m1 = C.lf_model(lf, "m1")
    assert str(C.lf_stage_dir(m1)) == "/data/models_k10/k10_m1/DAG1" and m1["rollouts"]["STD"] == "k10_STD_m1"
    ladder = C.lf_model(lf, "ladder_dqipi")      # archived STD-only models sit directly in their dir
    assert str(C.lf_stage_dir(ladder)) == "/data/models_k10/ablation/local_dqipi"
    eq = C.load_config(cfg_dir / "configs" / "eq.yaml")
    assert eq["train"]["seed"] == 302 and eq["train"]["total_trajectories"] == 800
    assert C.gain_tag(0.75) == "g075" and C.gain_tag(0.0) == "g000"


def test_scripts_refuse_to_overwrite(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "_common", REPO_ROOT / "scripts" / "stochasticClosureCVAE" / "paper_k10" / "_common.py")
    C = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(C)
    f = tmp_path / "checkpoint.pt"
    C.refuse_overwrite([f], overwrite=False)          # nothing there: fine
    f.write_text("x")
    with pytest.raises(SystemExit):
        C.refuse_overwrite([f], overwrite=False)
    C.refuse_overwrite([f], overwrite=True)
    run = tmp_path / "60x10000"
    assert C.rollout_todo(run, overwrite=False)       # no rollout yet: run it
    run.mkdir()
    with pytest.raises(SystemExit):                   # unfinished (no DONE): stop
        C.rollout_todo(run, overwrite=False)
    (run / "DONE").touch()
    assert not C.rollout_todo(run, overwrite=False)   # finished: skip
    assert C.rollout_todo(run, overwrite=True)
