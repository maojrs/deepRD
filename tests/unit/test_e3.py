"""
E3DimerCVAE: forward/loss/sample shapes, SO(3) encoder invariance and decoder
equivariance, the axial Gaussian likelihood and sampler, train/rollout graph
parity, the Fix-A fluctuation-dissipation sampler, and a tiny training run.
"""
import json

import numpy as np
import pytest
import torch
from e3nn import o3
from torch.utils.data import DataLoader

import e3_smoke
from deepRD.noiseSampler.cvaeModels.e3cvae.axial_covariance import axial_vector_nll, sample_axial_gaussian
from deepRD.noiseSampler.cvaeModels.e3cvae.diagnostics import E3DimerRolloutSampler
from deepRD.noiseSampler.cvaeModels.e3cvae.losses import fluctuation_dissipation_penalty
from deepRD.noiseSampler.cvaeModels.e3cvae.model import E3DimerCVAE
from deepRD.noiseSampler.cvaeModels.e3cvae.normalization import E3VectorNormalizer
from deepRD.noiseSampler.cvaeModels.e3cvae.fd_sampler import E3DimerRolloutSamplerFD
from deepRD.noiseSampler.cvaeModels.e3cvae.tools import (
    DimerE3Dataset,
    collate_dimer_e3_graphs,
    construct_dqpipimririm_tensors,
    rotate_batch_vectors,
)
from deepRD.noiseSampler.cvaeModels.e3cvae.training import train_e3_cvae

from conftest import BOXSIZE

SMALL = "8x0e + 4x1o + 2x2e"


def _model(**kw):
    torch.manual_seed(0)
    return E3DimerCVAE(zdim=3, hidden_irreps=SMALL, **kw).double()


def _batch(model, B=6):
    torch.manual_seed(1)
    return {k: (v.double() if torch.is_tensor(v) and v.is_floating_point() else v)
            for k, v in e3_smoke.make_random_dimer_batch(batch_size=B).items()}


@pytest.mark.parametrize("kw", [{}, {"n_dec_layers": 3}, {"isotropic": True}])
def test_forward_loss_backward_sample(kw):
    model = _model(**kw).float()
    torch.manual_seed(1)
    batch = e3_smoke.make_random_dimer_batch(batch_size=4)
    if kw.get("isotropic"):
        out = model(batch)
        assert out["mu"].shape == (8, 3)
        r, mu, _ = model.sample_torch(batch)
        assert r.shape == (8, 3)
        return
    stats = e3_smoke.smoke_forward_loss_backward_sample(model, batch)
    assert all(np.isfinite(v) for v in stats.values())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


def test_encoder_invariance_and_decoder_equivariance():
    # the in-tree helpers draw float32 rotations, so run them in float32; a broken
    # equivariance shows up at O(1), far above this tolerance.
    model = _model().float().eval()
    torch.manual_seed(1)
    batch = e3_smoke.make_random_dimer_batch(batch_size=6)
    torch.manual_seed(2)
    e3_smoke.test_encoder_invariance(model, batch, atol=1e-4, rtol=1e-4)
    e3_smoke.test_decoder_equivariance(model, batch, atol=1e-4, rtol=1e-4)


def test_sampler_is_rotation_equivariant_under_common_noise():
    model = _model().eval()
    batch = _batch(model)
    R = o3.rand_matrix(dtype=torch.float64)
    rot = rotate_batch_vectors(batch, R)
    torch.manual_seed(3)
    r, mu, ls = model.sample_torch(batch, Tr=0.0)   # Tr=0: decoder mean only
    torch.manual_seed(3)
    r_rot, mu_rot, ls_rot = model.sample_torch(rot, Tr=0.0)
    torch.testing.assert_close(r_rot, r @ R.T, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(ls_rot, ls, atol=1e-6, rtol=1e-5)


def test_axial_nll_equals_full_covariance_gaussian():
    torch.manual_seed(0)
    n = 20
    e = torch.nn.functional.normalize(torch.randn(n, 3, dtype=torch.float64), dim=-1)
    mu = torch.randn(n, 3, dtype=torch.float64)
    y = torch.randn(n, 3, dtype=torch.float64)
    ls_par = torch.randn(n, 1, dtype=torch.float64) * 0.3
    ls_perp = torch.randn(n, 1, dtype=torch.float64) * 0.3
    eeT = e[:, :, None] * e[:, None, :]
    cov = (torch.exp(2 * ls_par)[:, :, None] * eeT
           + torch.exp(2 * ls_perp)[:, :, None] * (torch.eye(3, dtype=torch.float64) - eeT))
    ref = -torch.distributions.MultivariateNormal(mu, cov).log_prob(y)
    torch.testing.assert_close(axial_vector_nll(y, mu, e, ls_par, ls_perp), ref)


def test_axial_sampler_covariance():
    torch.manual_seed(0)
    n = 200_000
    e = torch.nn.functional.normalize(torch.tensor([[1.0, 2.0, -0.5]], dtype=torch.float64), dim=-1).expand(n, 3)
    mu = torch.zeros(n, 3, dtype=torch.float64)
    s_par, s_perp = 0.5, 0.2
    x = sample_axial_gaussian(mu, e, torch.full((n, 1), np.log(s_par), dtype=torch.float64),
                              torch.full((n, 1), np.log(s_perp), dtype=torch.float64))
    emp = (x.T @ x) / n
    eeT = e[0][:, None] * e[0][None, :]
    expected = s_par ** 2 * eeT + s_perp ** 2 * (torch.eye(3, dtype=torch.float64) - eeT)
    torch.testing.assert_close(emp, expected, atol=2e-3, rtol=0)


def test_fd_penalty_zero_when_mean_equals_target():
    model = _model()
    batch = _batch(model)
    out = model(batch)
    assert fluctuation_dissipation_penalty(out, batch).item() >= 0
    out = dict(out, mu=batch["r_next"])
    assert fluctuation_dissipation_penalty(out, batch).item() == pytest.approx(0.0, abs=1e-12)


def test_training_tensors_lag_alignment(dimer_traj):
    q, v, r = dimer_traj
    s = construct_dqpipimririm_tensors(q, v, r)
    T = q.shape[1] // 2
    assert s["q1"].shape == (q.shape[0], T - 2, 3)
    torch.testing.assert_close(s["r1_next"][:, 0], r[:, 0::2][:, 2])
    torch.testing.assert_close(s["r2_n"][:, 0], r[:, 1::2][:, 1])
    torch.testing.assert_close(s["v1_nm1"][:, 0], v[:, 0::2][:, 0])
    with pytest.raises(ValueError):
        construct_dqpipimririm_tensors(q[:, :-1], v[:, :-1], r[:, :-1])


@pytest.mark.parametrize("feat", [{}, {"add_dx_scalar": True, "radial_num_basis": 8, "r_cut": 2.5}])
def test_rollout_sampler_builds_training_graph(dimer_traj, monkeypatch, feat):
    """E3DimerRolloutSampler (30-D integrator vector) must feed the model the same
    decoder graph that training builds, and de-normalise the output."""
    q, v, r = dimer_traj
    s = construct_dqpipimririm_tensors(q, v, r)
    norm = E3VectorNormalizer(velocity_scale=0.1, auxiliary_scale=0.01)
    model = E3DimerCVAE(zdim=3, hidden_irreps=SMALL, **feat).eval()
    i, n = 1, 4
    sample = {k: val[i, n] for k, val in s.items()}
    train_batch = collate_dimer_e3_graphs([norm.transform(sample)], boxsize=BOXSIZE) if not feat else None
    if feat:
        from deepRD.noiseSampler.cvaeModels.e3cvae.tools import build_dimer_graph_batch
        ns = norm.transform({k: val[None] for k, val in sample.items()})
        train_batch = build_dimer_graph_batch(
            ns["q1"], ns["q2"], ns["v1_n"], ns["v2_n"], ns["r1_n"], ns["r2_n"],
            ns["v1_nm1"], ns["v2_nm1"], ns["r1_nm1"], ns["r2_nm1"],
            ns["r1_next"], ns["r2_next"], boxsize=BOXSIZE, **feat)
    captured = {}
    fixed = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

    def fake_sample(batch, Tr=1.0, Tz=1.0):
        captured["batch"] = batch
        return fixed, None, None

    monkeypatch.setattr(model, "sample_torch", fake_sample)
    sampler = E3DimerRolloutSampler(model, norm, BOXSIZE, torch.device("cpu"))
    state = torch.cat([sample[k] for k in ("q1", "q2", "v1_n", "v2_n", "v1_nm1", "v2_nm1",
                                           "r1_n", "r2_n", "r1_nm1", "r2_nm1")]).numpy()
    out = sampler.sample(state)
    np.testing.assert_allclose(out, fixed.reshape(6).numpy() * 0.01, rtol=1e-6)
    got = captured["batch"]
    for key in ("h_dec_base", "edge_index", "edge_vec", "edge_radial", "bond_unit_node", "batch_index"):
        torch.testing.assert_close(got[key], train_batch[key], atol=1e-5, rtol=1e-5)


def test_fd_sampler_gain_zero_is_base_and_correction_formula(monkeypatch):
    base_r = np.arange(6, dtype=np.float64) * 0.01
    monkeypatch.setattr(E3DimerRolloutSampler, "sample", lambda self, c: base_r.copy())
    gains = {"gamma_par": -0.2, "gamma_perp": -0.1, "gamma_com": -0.05}
    model = E3DimerCVAE(zdim=3, hidden_irreps=SMALL)
    norm = E3VectorNormalizer()

    q1, q2 = np.array([2.3, 0.0, 0.0]), np.array([-2.1, 0.0, 0.0])   # bond +0.6 x via PBC
    v1, v2 = np.array([0.3, 0.2, 0.0]), np.array([-0.1, 0.0, 0.4])
    state = np.concatenate([q1, q2, v1, v2, np.zeros(18)])

    zero = E3DimerRolloutSamplerFD(model, norm, BOXSIZE, "cpu", gains=gains, gain=0.0)
    np.testing.assert_array_equal(zero.sample(state), base_r)

    g = 0.45
    fd = E3DimerRolloutSamplerFD(model, norm, BOXSIZE, "cpu", gains=gains, gain=g)
    e = np.array([1.0, 0.0, 0.0])
    dv = v1 - v2
    dvx = dv @ e
    d_rel = g * (gains["gamma_par"] * dvx * e + gains["gamma_perp"] * (dv - dvx * e))
    d_com = g * gains["gamma_com"] * (v1 + v2)
    expected = base_r.copy()
    expected[:3] += 0.5 * (d_rel + d_com)
    expected[3:] += 0.5 * (d_com - d_rel)
    np.testing.assert_allclose(fd.sample(state), expected, atol=1e-12)
    # the correction is odd in the relative velocity and removes relative kinetic energy
    rel_corr = (fd.sample(state) - base_r)[:3] - (fd.sample(state) - base_r)[3:]
    assert rel_corr @ dv < 0


def test_fd_sampler_reads_gains_file(tmp_path):
    path = tmp_path / "gains.json"
    path.write_text(json.dumps({"gamma_par": -1.0, "gamma_perp": -2.0, "gamma_com": -3.0}))
    fd = E3DimerRolloutSamplerFD(E3DimerCVAE(zdim=3, hidden_irreps=SMALL), E3VectorNormalizer(),
                                 BOXSIZE, "cpu", gains_path=path, gain=0.5)
    assert (fd.gamma_par, fd.gamma_perp, fd.gamma_com, fd.gain) == (-1.0, -2.0, -3.0, 0.5)
    with pytest.raises(ValueError):
        E3DimerRolloutSamplerFD(E3DimerCVAE(zdim=3, hidden_irreps=SMALL), E3VectorNormalizer(), BOXSIZE, "cpu")


def test_tiny_e3_training_run(dimer_traj, tmp_path):
    q, v, r = dimer_traj
    s = construct_dqpipimririm_tensors(q, v, r)
    norm = E3VectorNormalizer.fit({k: val.reshape(-1, 3) for k, val in s.items()})
    ds = DimerE3Dataset(norm.transform(s))
    loader = DataLoader(ds, batch_size=8, shuffle=True, collate_fn=collate_dimer_e3_graphs)
    model = E3DimerCVAE(zdim=3, hidden_irreps=SMALL)
    ckpt = tmp_path / "e3.pt"
    hist = train_e3_cvae(model, loader, loader, epochs=3, lr=3e-3, warmup_epochs=1,
                         save_path=str(ckpt), early_stopping=True, patience=100, min_delta=0.0,
                         lambda_fd=0.1)
    assert len(hist["train_total"]) == 3 and np.all(np.isfinite(hist["train_total"]))
    assert hist["train_total"][-1] < hist["train_total"][0]
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    fresh = E3DimerCVAE(zdim=3, hidden_irreps=SMALL)
    fresh.load_state_dict(state["model_state"], strict=True)
