"""
Paper-candidate checkpoints in the (gitignored) locked_models/ tree:
strict loading, golden-value characterisation of the deterministic decoder mean,
and short reduced-dimer rollouts through the real integrator/sampler boundary.

Skipped automatically when locked_models/ is absent (e.g. a clean clone).
"""
import json
import sys

import numpy as np
import pytest
import torch

import deepRD
from deepRD.diffusionIntegrators import langevinNoiseSamplerDimerGlobal
from deepRD.noiseSampler.cvae.checkpoints import load_run
from deepRD.noiseSampler.cvae.config import build_model_from_config, load_config
from deepRD.noiseSampler.e3cvae.diagnostics import E3DimerRolloutSampler, load_trained_model
from deepRD.noiseSampler.e3cvae.reproduce.fd_sampler import E3DimerRolloutSamplerFD
from deepRD.potentials import pairBistable

from conftest import (BOXSIZE, DT, E3_PAPER_DIR, GAMMA, KBT, LF_PAPER_DIR, LOCKED, MASS, RAD,
                      REPO_ROOT, SCALE, X0, require)

pytestmark = pytest.mark.locked

# Fixed physical state (bond length 1.0 along a skew axis).
_E = np.array([0.6, 0.0, 0.8])
Q1 = np.array([0.1, -0.2, 0.3])
Q2 = Q1 + _E
V1, V2 = np.array([0.12, -0.05, 0.08]), np.array([-0.07, 0.10, -0.02])
V1P, V2P = np.array([0.10, -0.04, 0.07]), np.array([-0.06, 0.09, -0.03])
R1, R2 = np.array([0.010, -0.004, 0.006]), np.array([-0.008, 0.005, -0.003])
R1P, R2P = np.array([0.009, -0.003, 0.005]), np.array([-0.007, 0.004, -0.002])
E3_STATE = np.concatenate([Q1, Q2, V1, V2, V1P, V2P, R1, R2, R1P, R2P])
LF_STATE = np.concatenate([Q1, Q2, [1.0], V1, V2, V1P, V2P, R1, R2, R1P, R2P])

# Decoder means (Tr = Tz = 0) recorded 2026-09-13 at commit 3a04985,
# torch 2.5.1 CPU. A change here means the locked numerical behaviour moved.
LF_GOLDEN = [0.0054577463, -0.0022594952, 0.003917288, -0.0033558682, 0.0019957523, -0.001189467]
E3_GOLDEN = [0.0055838246, -0.0021165363, 0.0031884287, -0.0037851422, 0.002306133, -0.0014430627]


def _strict_load_flat(run_dir):
    cfg = load_config(run_dir / "config.yaml")
    model = build_model_from_config(cfg)
    state = torch.load(run_dir / cfg.paths.checkpoint_name, map_location="cpu", weights_only=True)
    model.load_state_dict(state.get("model_state", state), strict=True)
    return cfg, model


def _rollout(sampler, cond, n_steps=40, seed=0):
    np.random.seed(seed)
    torch.manual_seed(seed)
    plist = deepRD.particleList([
        deepRD.particle([0.0, 0.0, 0.0], velocity=[0.0, 0.0, 0.0], mass=MASS),
        deepRD.particle([X0, 0.0, 0.0], velocity=[0.0, 0.0, 0.0], mass=MASS),
    ])
    integ = langevinNoiseSamplerDimerGlobal(DT, 1, (n_steps + 0.5) * DT, GAMMA, sampler, KBT,
                                            BOXSIZE, "periodic", 0, cond)
    integ.setPairPotential(pairBistable(X0, RAD, SCALE))
    return integ.propagate(plist, outputAux=True)


def _check_traj(t, X, V, R, n_steps):
    assert X.shape == V.shape == R.shape == (n_steps, 2, 3)
    assert np.isfinite(X).all() and np.isfinite(V).all() and np.isfinite(R).all()
    rel = X[:, 1] - X[:, 0]
    rel -= BOXSIZE * np.round(rel / BOXSIZE)
    dx = np.linalg.norm(rel, axis=-1)
    assert dx.min() > 0.2 and dx.max() < 2.0          # bonded dimer stays bonded
    assert np.abs(V).max() < 5.0                        # no runaway (thermal |v| ~ 0.14)


# ── CVAE_LF DAG1 (+ Fix M) ───────────────────────────────────────────────────

def test_lf_paper_model_strict_load_and_golden_mean():
    require(LF_PAPER_DIR)
    cfg, _ = _strict_load_flat(LF_PAPER_DIR)
    assert (cfg.model.model_type, cfg.data.conditioning) == ("CVAE_LF", "local_dqipipimririm")
    _, model, _ = load_run(LF_PAPER_DIR)
    np.testing.assert_allclose(model.sample(LF_STATE, Tr=0.0, Tz=0.0), LF_GOLDEN, rtol=1e-4, atol=1e-8)


def test_lf_paper_model_short_rollout():
    require(LF_PAPER_DIR)
    cfg, model, _ = load_run(LF_PAPER_DIR)
    model.set_temps(Tr=1.0, Tz=1.0)
    _check_traj(*_rollout(model, cfg.data.conditioning), 40)
    a = _rollout(model, cfg.data.conditioning, n_steps=10, seed=3)[1]
    b = _rollout(model, cfg.data.conditioning, n_steps=10, seed=3)[1]
    np.testing.assert_array_equal(a, b)


def test_lf_fixm_wrapper_shifts_only_bond_parallel_relative_component():
    require(LF_PAPER_DIR / "bias_dag1_final.npz")
    fixm = REPO_ROOT / "tests" / "condmean_rollout" / "fixm_sampler.py"
    if not fixm.exists():
        pytest.skip("Fix M wrapper lives in gitignored tests/condmean_rollout/")
    sys.path.insert(0, str(fixm.parent))
    from fixm_sampler import load_cvae_lf_m_run
    _, wrapped, _ = load_cvae_lf_m_run(str(LF_PAPER_DIR), bias_path=str(LF_PAPER_DIR / "bias_dag1_final.npz"),
                                       gain=1.0, boxsize=BOXSIZE)
    _, raw, _ = load_run(LF_PAPER_DIR)
    wrapped.set_temps(Tr=0.0, Tz=0.0)   # the loader pins Tr=Tz=1, which overrides call args
    diff = wrapped.sample(LF_STATE) - raw.sample(LF_STATE, Tr=0.0, Tz=0.0)
    assert np.abs(diff).max() > 0                                          # correction is active
    d1, d2 = diff[:3], diff[3:]
    np.testing.assert_allclose(d1 + d2, 0.0, atol=1e-7)                    # COM untouched
    rel = d2 - d1
    np.testing.assert_allclose(rel - (rel @ _E) * _E, 0.0, atol=1e-7)     # purely along the bond
    wrapped.set_temps(Tr=1.0, Tz=1.0)
    _check_traj(*_rollout(wrapped, "local_dqipipimririm", n_steps=20), 20)


# ── E3 ens_e3_s302 + Fix A @ 0.45 ────────────────────────────────────────────

def test_e3_paper_model_strict_load_and_golden_mean():
    require(E3_PAPER_DIR)
    cfg, norm, model, ckpt = load_trained_model(E3_PAPER_DIR, torch.device("cpu"))
    assert cfg.model.model_type == "E3DimerCVAE" and cfg.experiment.seed == 302
    sampler = E3DimerRolloutSampler(model, norm, BOXSIZE, torch.device("cpu"), Tr=0.0, Tz=0.0)
    np.testing.assert_allclose(sampler.sample(E3_STATE), E3_GOLDEN, rtol=1e-4, atol=1e-8)


def test_e3_fd_gains_file():
    require(E3_PAPER_DIR / "fd_gains_s302.json")
    gains = json.loads((E3_PAPER_DIR / "fd_gains_s302.json").read_text())
    for key in ("gamma_par", "gamma_perp", "gamma_com"):
        assert np.isfinite(gains[key]) and gains[key] < 0     # friction deficits are dissipative
    assert "ens_e3_s302" in gains["run_dir"]


def test_e3_fixa_paper_sampler_short_rollout():
    require(E3_PAPER_DIR)
    _, norm, model, _ = load_trained_model(E3_PAPER_DIR, torch.device("cpu"))
    sampler = E3DimerRolloutSamplerFD(model, norm, BOXSIZE, torch.device("cpu"),
                                      gains_path=E3_PAPER_DIR / "fd_gains_s302.json", gain=0.45)
    _check_traj(*_rollout(sampler, "E3_base"), 40)


# ── bistable locked models ───────────────────────────────────────────────────

@pytest.mark.parametrize("name, cdim", [("piri_003_beta11cp", 6), ("pipimri_003_beta11cp", 9),
                                        ("piririm_015_ens_s204", 9)])
def test_bistable_locked_models_load_and_sample(name, cdim):
    run = LOCKED / "bistable" / name
    require(run)
    _strict_load_flat(run)
    cfg, model, _ = load_run(run)
    assert model.cdim == cdim
    out = model.sample(np.zeros(cdim), Tr=0.0, Tz=0.0)
    assert out.shape == (3,) and np.isfinite(out).all()
