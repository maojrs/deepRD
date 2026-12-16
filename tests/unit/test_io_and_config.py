"""
File formats and serialisation round trips: trajectory h5 files, parameter
files, CVAE YAML configs, the E3 normaliser JSON and the parsed rollout format.
"""
import numpy as np
import pytest
import torch

import deepRD.tools.analysisTools as analysisTools
import deepRD.tools.trajectoryTools as tt
from deepRD.noiseSampler.cvaeModels.cvae import config as cfgmod
from deepRD.noiseSampler.cvaeModels.diagnostics.rollout_diags import _parse_raw, load_trajectories
from deepRD.noiseSampler.cvaeModels.e3cvae.normalization import E3VectorNormalizer

from conftest import REPO_ROOT

DEEP4 = REPO_ROOT / "scripts/stochasticClosureCVAE/paper_k10/configs/deep4.yaml"


def test_parameters_round_trip(tmp_path):
    params = {"dt": 0.05, "Gamma": 0.3, "KbT": 1, "mass": 54.0, "boxsize": 5,
              "boundaryType": "periodic", "conditionedOn": "E3_base"}
    base = str(tmp_path / "parameters")
    analysisTools.writeParameters(base, params)
    assert analysisTools.readParameters(base) == params
    assert "Gamma 0.3" in (tmp_path / "parameters.dat").read_text()


def test_trajectory_write_load_and_rollout_parse(tmp_path):
    """convert2trajectory -> h5 -> loadTrajectory -> _parse_raw is lossless."""
    rng = np.random.default_rng(0)
    T = 7
    t = np.arange(T) * 0.05
    X, V, R = rng.normal(size=(3, T, 2, 3))
    traj = tt.convert2trajectory(t, [X, V, R])
    assert traj.shape == (2 * T, 10)
    np.testing.assert_allclose(traj[0::2, 0], t)          # time column, bead 1
    np.testing.assert_allclose(traj[1::2, 1:4], X[:, 1])  # positions, bead 2
    base = str(tmp_path / "simMoriZwanzigReduced_")
    tt.writeTrajectory(traj, base, 3)
    assert (tmp_path / "simMoriZwanzigReduced_0003.h5").exists()
    np.testing.assert_array_equal(tt.loadTrajectory(base, 3), traj)
    q, v, r = _parse_raw(traj)
    np.testing.assert_allclose(q.numpy(), X.reshape(T, 6), atol=1e-6)
    np.testing.assert_allclose(v.numpy(), V.reshape(T, 6), atol=1e-6)
    np.testing.assert_allclose(r.numpy(), R.reshape(T, 6), atol=1e-6)
    q2, _, _ = load_trajectories(base, n_trajs=1, max_scan=10, verbose=False)
    assert q2.shape == (1, T, 6)


def test_trajectory_statistics_helpers():
    rng = np.random.default_rng(1)
    trajs = [np.column_stack([np.arange(500), rng.normal(2.0, 3.0, size=(500, 3))]) for _ in range(4)]
    mean = tt.calculateMean(trajs, "position")
    np.testing.assert_allclose(mean, 2.0, atol=0.3)
    std = tt.calculateStdDev(trajs, "position", mean=mean)
    np.testing.assert_allclose(std, 3.0, rtol=0.1)


@pytest.mark.xfail(strict=True, raises=AttributeError,
                   reason="calculateVariance calls mean.any() on its default mean=None")
def test_trajectory_variance_default_mean():
    trajs = [np.column_stack([np.arange(10), np.ones((10, 3))])]
    tt.calculateVariance(trajs, "position")


def test_yaml_config_load_save_round_trip(tmp_path):
    cfg = cfgmod.load_config(DEEP4)
    assert cfg.model.model_type == "E3DimerCVAE"
    assert cfg.data.conditioning == "dqpipimririm"
    assert cfg.system.system_type == "dimer"
    out = tmp_path / "config.yaml"
    cfgmod.save_config(cfg, out)
    assert cfgmod.load_config(out) == cfg


def test_config_rejects_missing_required_keys(tmp_path):
    text = DEEP4.read_text().replace("  n_lags: 1\n", "")
    (tmp_path / "config.yaml").write_text(text)
    with pytest.raises(TypeError):
        cfgmod.load_config(tmp_path / "config.yaml")


def test_build_model_from_config_dispatch():
    cfg = cfgmod.load_config(DEEP4)
    with pytest.raises(ValueError):
        cfgmod.build_model_from_config(cfg)          # E3 type is not a flat CVAE
    e3 = cfgmod.build_model_from_config_e3(cfg)
    assert e3.zdim == cfg.model.latent_dim
    assert e3.n_dec_layers == cfg.model.n_dec_layers
    cfg.model.model_type = "CVAE_LF"
    cfg.data.conditioning = "local_dqipipimririm"
    cfg.model.latent_dim = 3
    lf = cfgmod.build_model_from_config(cfg)
    assert type(lf).__name__ == "CVAE_LF" and (lf.idim, lf.cdim) == (6, 25)
    cfg.model.model_type = "NOPE"
    with pytest.raises(ValueError):
        cfgmod.build_model_from_config(cfg)


def test_e3_normalizer_fit_transform_inverse_and_json(tmp_path):
    g = torch.Generator().manual_seed(0)
    keys = ["q1", "q2", "v1_n", "v2_n", "v1_nm1", "v2_nm1",
            "r1_n", "r2_n", "r1_nm1", "r2_nm1", "r1_next", "r2_next"]
    data = {k: torch.randn(100, 3, generator=g) * (5.0 if k.startswith("v") else 0.01) for k in keys}
    norm = E3VectorNormalizer.fit(data)
    out = norm.transform(data)
    torch.testing.assert_close(out["q1"], data["q1"])  # positions untouched
    v_rms = torch.sqrt(torch.cat([out[k] for k in keys if k.startswith("v")]).pow(2).mean())
    r_rms = torch.sqrt(torch.cat([out[k] for k in keys if k.startswith("r")]).pow(2).mean())
    assert v_rms.item() == pytest.approx(1.0, rel=1e-5)
    assert r_rms.item() == pytest.approx(1.0, rel=1e-5)
    torch.testing.assert_close(norm.inverse_transform_aux(out["r2_next"]), data["r2_next"])
    norm.save_json(tmp_path / "n.json")
    back = E3VectorNormalizer.load_json(tmp_path / "n.json")
    assert back.state_dict() == norm.state_dict()
