"""
Flat CVAE / CVAE_LF: losses, dataset construction and lag alignment, sampling
shapes and seeding, train/inference conditioning parity for the local frame,
a tiny training run and a strict checkpoint round trip.
"""
import math

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

import deepRD.tools.dimerTools as dt
from deepRD.noiseSampler.cvaeModels.cvae import datasets, losses
from deepRD.noiseSampler.cvaeModels.cvae.training import train_model
from deepRD.noiseSampler.cvaeSampler import CVAE_LF, CVAESampler

from conftest import BOXSIZE


# ── losses ────────────────────────────────────────────────────────────────────

def test_gaussian_nll_known_values():
    x = torch.zeros(4, 3)
    nll = losses.gaussian_nll_diag(x, torch.zeros_like(x), torch.zeros_like(x))
    assert nll.item() == pytest.approx(1.5 * math.log(2 * math.pi), rel=1e-6)
    # sigma = e, residual = e  -> 0.5*(1 + 2 + log 2pi) per dim
    x = torch.full((2, 1), math.e)
    nll = losses.gaussian_nll_diag(x, torch.zeros_like(x), torch.ones_like(x), per_sample=True)
    torch.testing.assert_close(nll, torch.full((2,), 0.5 * (3 + math.log(2 * math.pi))))


def test_kl_known_values_and_free_bits():
    mu, lv = torch.zeros(5, 3), torch.zeros(5, 3)
    assert losses.kl_diag(mu, lv, mu, lv).item() == pytest.approx(0.0)
    # KL(N(1,1) || N(0,1)) = 0.5 per dim
    assert losses.kl_diag(torch.ones(5, 3), lv, mu, lv).item() == pytest.approx(1.5)
    assert losses.kl_diag(mu, lv, mu, lv, free_bits=0.2).item() == pytest.approx(0.6)
    total, nll, kl = losses.elbo_loss(torch.zeros(5, 3), (mu, lv), (torch.ones(5, 3), lv), (mu, lv), beta=0.5)
    assert total.item() == pytest.approx(nll.item() + 0.5 * kl.item())


# ── datasets / lag alignment ─────────────────────────────────────────────────

@pytest.mark.parametrize("cond, cdim", [("piri", 6), ("piririm", 9), ("pipimri", 9), ("pipimririm", 12)])
def test_bistable_conditioning_alignment(cond, cdim):
    n_traj, T = 2, 9
    t = torch.arange(T, dtype=torch.float32)
    # encode (traj, time) in the values so alignment is checkable
    base = (t[None, :, None] + 100 * torch.arange(n_traj)[:, None, None]).expand(n_traj, T, 3)
    q, v, r = base.clone(), base + 1000, base + 2000
    r_next, c = datasets.construct_rc_bistable(q, v, r, cond)
    lag = datasets.get_nlags(cond)
    assert r_next.shape == (n_traj, T - lag, 3) and c.shape == (n_traj, T - lag, cdim)
    n = lag - 1  # first conditioning time index; the target is r^{n+1}
    assert r_next[0, 0, 0].item() == 2000 + n + 1
    assert c[0, 0, 0].item() == 1000 + n                  # v^n leads every set
    assert r_next[1, -1, 0].item() == 2000 + 100 + T - 1  # last target is the last frame
    c0 = c[0, 0].reshape(-1, 3)[:, 0].tolist()
    expected = {"piri": [1000 + n, 2000 + n],
                "piririm": [1000 + n, 2000 + n, 2000 + n - 1],
                "pipimri": [1000 + n, 1000 + n - 1, 2000 + n],
                "pipimririm": [1000 + n, 1000 + n - 1, 2000 + n, 2000 + n - 1]}[cond]
    assert c0 == expected


def test_get_nlags_rejects_unknown():
    with pytest.raises(ValueError):
        datasets.get_nlags("not_a_conditioning")


def test_local_frame_dataset_shapes_and_frame_invariance(dimer_traj):
    q, v, r = dimer_traj
    r_next, c = datasets.construct_rc_dimer_local_frame(q, v, r, "local_dqipipimririm")
    n_traj, T = q.shape[0], q.shape[1] // 2
    assert r_next.shape == (n_traj, T - 2, 6) and c.shape == (n_traj, T - 2, 25)
    # dx column equals the minimal-image bond length at time n
    q1, q2 = q[:, 0::2], q[:, 1::2]
    dx = dt.minimal_image_rel(q1[:, 1:-1], q2[:, 1:-1], boxsize=BOXSIZE).norm(dim=-1)
    torch.testing.assert_close(c[..., 0], dx)
    # local-frame features must not change under a global translation
    shift = torch.tensor([0.37, -0.81, 1.2])
    r_next2, c2 = datasets.construct_rc_dimer_local_frame(q + shift, v, r, "local_dqipipimririm")
    torch.testing.assert_close(c2, c, atol=1e-5, rtol=0)
    torch.testing.assert_close(r_next2, r_next, atol=1e-5, rtol=0)


@pytest.mark.parametrize("cond", [
    "pipimririm",
    "pipimdqiririm",
    pytest.param("pipimdqidpiririm", marks=pytest.mark.xfail(strict=True, reason=(
        "dataset builds [dx, dvx, v, v_prev, r, r_prev] but the integrator passes "
        "[v, v_prev, dx, dvx, r, r_prev]: train/rollout conditioning order mismatch"))),
])
def test_global_frame_dataset_matches_integrator_conditioning(dimer_traj, cond):
    """For flat (non-local) conditionings the sampler consumes the integrator's
    vector verbatim, so it must equal the training vector element by element."""
    import deepRD
    from deepRD.diffusionIntegrators import langevinNoiseSamplerDimerGlobal

    q, v, r = dimer_traj
    _, c_train = datasets.construct_rc_dimer_global_frame(q, v, r, cond)
    q64, v64, r64 = (x.double().numpy() for x in (q, v, r))
    integ = langevinNoiseSamplerDimerGlobal(0.05, 1, 1.0, 0.3, None, 1.0, BOXSIZE, "periodic", 0, cond)
    for i, n in [(0, 1), (2, 7)]:
        parts = []
        for b in (0, 1):
            p = deepRD.particle(q64[i, 2 * n + b], velocity=v64[i, 2 * n + b], mass=1.0)
            p.aux3 = v64[i, 2 * (n - 1) + b]
            p.aux1 = r64[i, 2 * n + b]
            p.aux2 = r64[i, 2 * (n - 1) + b]
            parts.append(p)
        plist = deepRD.particleList(parts)
        integ.calculateRelDistanceVelocity(plist)
        c_int = integ.getConditionedVars(plist[0], plist[1], 0)
        np.testing.assert_allclose(c_int, c_train[i, n - 1].numpy(), atol=1e-5)


# ── samplers ──────────────────────────────────────────────────────────────────

def test_cvae_forward_and_sample_shapes(identity_scaler):
    m = CVAESampler(zdim=3, system_type="bistable", cond_type="piririm", hidden=(16, 16))
    c = torch.randn(10, 9)
    (mu, log_sig), (q_mu, q_lv), (p_mu, p_lv) = m(torch.randn(10, 3), c)
    assert mu.shape == log_sig.shape == (10, 3)
    assert q_mu.shape == p_mu.shape == (10, 3)
    with pytest.raises(ValueError):
        m.sample(np.zeros(9))  # scalers not attached
    m.attach_normalizers(identity_scaler, identity_scaler)
    assert m.sample(np.zeros(9)).shape == (3,)
    assert m.sample(np.zeros((4, 9))).shape == (4, 3)


def test_cvae_sampling_seeded_and_zero_temperature(identity_scaler):
    m = CVAESampler(zdim=3, system_type="dimer", cond_type="pipimririm", hidden=(16, 16))
    m.attach_normalizers(identity_scaler, identity_scaler)
    c = np.random.default_rng(0).normal(size=(5, 24))
    torch.manual_seed(0)
    a = m.sample(c)
    torch.manual_seed(0)
    b = m.sample(c)
    np.testing.assert_array_equal(a, b)
    z0 = m.sample(c, Tr=0.0, Tz=0.0)
    p_mu, _ = m.prior_params(torch.as_tensor(c, dtype=torch.float32))
    mu, _ = m.decode(p_mu, torch.as_tensor(c, dtype=torch.float32))
    np.testing.assert_allclose(z0, mu.detach().numpy(), atol=1e-6)
    # set_temps overrides call arguments
    m.set_temps(Tr=0.0, Tz=0.0)
    np.testing.assert_allclose(m.sample(c), z0, atol=1e-6)


def test_cvae_rejects_unknown_conditioning():
    with pytest.raises(AssertionError):
        CVAESampler(system_type="dimer", cond_type="nope")
    with pytest.raises(AssertionError):
        CVAE_LF(system_type="dimer", cond_type="pipimririm")


def test_cvae_lf_rollout_conditioning_matches_training(dimer_traj, identity_scaler, monkeypatch):
    """The integrator-state -> local conditioning map used in rollouts must equal
    the dataset builder used in training, and the local output must be rotated
    back to the lab frame with the same frame."""
    q, v, r = dimer_traj
    cond = "local_dqipipimririm"
    r_next_loc, c_train = datasets.construct_rc_dimer_local_frame(q, v, r, cond)
    m = CVAE_LF(zdim=3, system_type="dimer", cond_type=cond, hidden=(16, 16))
    m.attach_normalizers(identity_scaler, identity_scaler)

    q1, q2 = q[:, 0::2], q[:, 1::2]
    v1, v2 = v[:, 0::2], v[:, 1::2]
    r1, r2 = r[:, 0::2], r[:, 1::2]
    for i, n in [(0, 1), (1, 5), (2, 10)]:
        dx = dt.minimal_image_rel(q1[i, n], q2[i, n], boxsize=BOXSIZE).norm()
        state = torch.cat([q1[i, n], q2[i, n], dx[None], v1[i, n], v2[i, n], v1[i, n - 1], v2[i, n - 1],
                           r1[i, n], r2[i, n], r1[i, n - 1], r2[i, n - 1]]).numpy()
        captured = {}
        target_loc = r_next_loc[i, n - 1].numpy()[None]

        def fake(c_loc, **kw):
            captured["c"] = c_loc
            return target_loc

        monkeypatch.setattr(m, "_sample_from_conditioning", fake)
        out = m.sample(state)
        np.testing.assert_allclose(captured["c"][0], c_train[i, n - 1].numpy(), atol=1e-5)
        np.testing.assert_allclose(out, torch.cat([r1[i, n + 1], r2[i, n + 1]]).numpy(), atol=1e-5)


def test_cvae_lf_rejects_inconsistent_dx(identity_scaler):
    m = CVAE_LF(zdim=3, system_type="dimer", cond_type="local_dqipipimririm", hidden=(16, 16))
    m.attach_normalizers(identity_scaler, identity_scaler)
    state = np.zeros(31, dtype=np.float32)
    state[3] = 1.0      # bond length 1.0 ...
    state[6] = 0.7      # ... but dx slot says 0.7
    with pytest.raises(ValueError):
        m.sample(state)


# ── tiny training + checkpoint ───────────────────────────────────────────────

def test_tiny_training_run_and_strict_checkpoint_round_trip(tmp_path):
    g = torch.Generator().manual_seed(0)
    n_traj, T = 10, 60
    v = torch.randn(n_traj, T, 3, generator=g)
    r = torch.zeros(n_traj, T, 3)
    for t in range(1, T):  # r^{n+1} depends on (v^n, r^n): learnable signal
        r[:, t] = 0.8 * r[:, t - 1] - 0.3 * v[:, t - 1] + 0.1 * torch.randn(n_traj, 3, generator=g)
    q = torch.zeros_like(v)
    r_next, c, scaler_r, scaler_c = datasets.build_conditioning_and_scalers(
        q, v, r, system_type="bistable", cond_type="piri")
    r_norm, c_norm = datasets.normalize_RC(r_next, c, scaler_r, scaler_c)
    train_ds, val_ds = datasets.make_train_val_ds(
        r_norm, c_norm, torch.ones(len(r_norm), 1), None, T, n_traj, 1, "bistable", "piri")
    train = DataLoader(train_ds, batch_size=64, shuffle=True)
    val = DataLoader(val_ds, batch_size=256)

    model = CVAESampler(zdim=2, system_type="bistable", cond_type="piri", hidden=(32, 32))
    ckpt = tmp_path / "checkpoint.pt"
    hist = train_model(model, train, val, epochs=6, lr=3e-3, beta_max=0.1, warmup_epochs=1,
                       save_path=str(ckpt), early_stopping=True, patience=100, min_delta=0.0)
    assert len(hist["train_total"]) == 6 and all(np.isfinite(hist["train_total"]))
    assert hist["train_total"][-1] < hist["train_total"][0]
    assert hist["best_epoch"] is not None and ckpt.exists()

    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    fresh = CVAESampler(zdim=2, system_type="bistable", cond_type="piri", hidden=(32, 32))
    fresh.load_state_dict(state["model_state"], strict=True)
    fresh.attach_normalizers(scaler_r, scaler_c)
    model.attach_normalizers(scaler_r, scaler_c)
    c0 = c[:7].numpy()
    torch.manual_seed(5)
    a = model.eval().sample(c0)
    torch.manual_seed(5)
    b = fresh.eval().sample(c0)
    np.testing.assert_allclose(a, b, atol=1e-6)
    assert a.shape == (7, 3) and np.isfinite(a).all()


@pytest.mark.xfail(strict=True, reason="train_model only writes save_path without a "
                   "val_loader or with early stopping; val_loader + early_stopping=False "
                   "silently never saves a checkpoint")
def test_train_model_saves_checkpoint_without_early_stopping(tmp_path):
    ds = datasets.RCDataset(torch.randn(64, 3), torch.randn(64, 6))
    loader = DataLoader(ds, batch_size=32)
    model = CVAESampler(zdim=2, system_type="bistable", cond_type="piri", hidden=(8, 8))
    ckpt = tmp_path / "checkpoint.pt"
    train_model(model, loader, loader, epochs=1, save_path=str(ckpt), early_stopping=False)
    assert ckpt.exists()
