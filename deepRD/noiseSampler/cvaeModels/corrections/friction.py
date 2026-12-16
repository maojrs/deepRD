"""
Fix A (friction correction) for both paper models.

* ``calibrate_lf`` (LF, CVAE_LF_RBF) and ``calibrate_eq`` (EQ, E3DimerCVAE): the
  teacher-forced per-channel friction deficit gamma_ch = b_true - b_model for the
  relative-axial, relative-perpendicular and centre-of-mass channels, written to the
  model's ``fd_gains.json``. The rel-axial slope is a centred Cov/Var; rel-perp and COM
  use uncentred dot products; the model's conditional mean is averaged over ``n_draws``
  draws. EQ calibrates on the held-out part of its own training draw (same seed, same
  split), LF on the first files of the score set.
* ``CVAE_LF_RBF_FD`` (here) and ``e3cvae.fd_sampler.E3DimerRolloutSamplerFD``: the
  samplers whose lab-frame sample gets the friction term
  ``gain * gamma_ch * (velocity channel)`` added.

The paper keeps LF at gain 0. Running the gain rule on the six LF k = 10 seeds gives
g = 0 when stage 2 also looks below the stage-1 pick (tests/lf_gain_k10, 2026-11-27).
"""
from pathlib import Path

import h5py
import joblib
import numpy as np
import torch

import deepRD.tools.analysisTools as analysisTools
from deepRD.noiseSampler.cvaeModels.cvae.datasets import build_conditioning_and_scalers, extract_vars, load_datasets
from deepRD.noiseSampler.cvaeModels.e3cvae.diagnostics import load_trained_model, split_by_trajectory
from deepRD.noiseSampler.cvaeModels.e3cvae.tools import build_dimer_graph_batch, construct_dqpipimririm_tensors
from deepRD.noiseSampler.cvaeModels.e3cvae.training import move_graph_batch_to_device
from deepRD.noiseSampler.cvaeModels.cvae.rbf import CVAE_LF_RBF, INTEGRATOR_COND, RBF_COND_TYPE, dx_rbf, load_lf_rbf


def _minimal_image(rel, boxsize):
    return rel - boxsize * np.round(rel / boxsize)


class CVAE_LF_RBF_FD(CVAE_LF_RBF):
    """CVAE_LF_RBF whose lab-frame sample gets the Fix-A friction term added."""

    def configure_fd(self, gains, gain, boxsize=5.0):
        self.gamma_par = float(gains["gamma_par"])
        self.gamma_perp = float(gains["gamma_perp"])
        self.gamma_com = float(gains["gamma_com"])
        self.gain = float(gain)
        self._fd_boxsize = float(boxsize)

    def sample(self, c_n_np, Tr=1.0, Tz=1.0, device=None):
        r = super().sample(c_n_np, Tr=Tr, Tz=Tz, device=device)
        if self.gain == 0.0:
            return r
        c = np.asarray(c_n_np, dtype=np.float64).reshape(-1)
        q1, q2 = c[0:3], c[3:6]
        v1, v2 = c[7:10], c[10:13]          # raw state: q1, q2, dq, v1, v2, ...
        rel = _minimal_image(q2 - q1, self._fd_boxsize)
        e = rel / max(np.linalg.norm(rel), 1e-12)
        dv = v1 - v2
        dvx = float(dv @ e)
        dv_perp = dv - dvx * e
        sv = v1 + v2
        d_rel = self.gain * (self.gamma_par * dvx * e + self.gamma_perp * dv_perp)
        d_com = self.gain * (self.gamma_com * sv)
        r = np.asarray(r, dtype=np.float64).reshape(6).copy()
        r[0:3] += 0.5 * (d_rel + d_com)
        r[3:6] += 0.5 * (d_com - d_rel)
        return r


def load_lf_fd(model_dir, gains, gain, zdim=3, hidden=(256, 256), boxsize=5.0):
    """Load a CVAE_LF_RBF run directory as a friction-corrected sampler."""
    m = load_lf_rbf(model_dir, zdim=zdim, hidden=hidden, cls=CVAE_LF_RBF_FD)
    m.configure_fd(gains, gain, boxsize)
    return m


@torch.no_grad()
def calibrate_lf(model_dir, bench_dir, n_files=30, max_samples=60000, n_draws=8, sample_seed=0,
                 draw_seed=0, zdim=3, hidden=(256, 256)):
    """Teacher-forced friction deficit of an LF model on the first ``n_files`` benchmark files."""
    model_dir, bench_dir = Path(model_dir), Path(bench_dir)
    arr = []
    for i in range(n_files):
        with h5py.File(bench_dir / f"simMoriZwanzig_{i:04d}.h5", "r") as h:
            arr.append(np.asarray(h["msmrd_data"][:]))
    x = torch.tensor(np.stack(arr), dtype=torch.float32)
    q, v, r = x[..., 1:4], x[..., 4:7], x[..., 8:11]
    params = analysisTools.readParameters(str(bench_dir / "parameters"))
    r_next, c_raw, _, _ = build_conditioning_and_scalers(
        q, v, r, system_type="dimer", cond_type=INTEGRATOR_COND, step=1, parameters=params)
    r_next = r_next.numpy().astype(np.float64)
    c_raw = c_raw.numpy().astype(np.float64)

    N = len(r_next)
    idx = np.random.default_rng(sample_seed).permutation(N)[:min(max_samples, N)]
    r_next, c_raw = r_next[idx], c_raw[idx]
    N = len(r_next)

    m = CVAE_LF_RBF(zdim=zdim, system_type="dimer", cond_type=RBF_COND_TYPE, hidden=tuple(hidden))
    st = torch.load(model_dir / "checkpoint.pt", map_location="cpu", weights_only=True)
    m.load_state_dict(st.get("model_state", st), strict=True)
    sc = joblib.load(model_dir / "scalers.pkl")
    m.eval()
    c_t = torch.tensor(c_raw, dtype=torch.float32)
    c = torch.cat([dx_rbf(c_t[:, :1]), c_t[:, 1:]], -1).numpy()
    cn = torch.tensor(sc["scaler_c"].transform(c), dtype=torch.float32)
    torch.manual_seed(draw_seed)
    draws = [sc["scaler_r"].inverse_transform(m.sample_torch(cn).numpy()).astype(np.float64)
             for _ in range(n_draws)]
    r_mean = np.mean(draws, axis=0)

    # local frame: bond axis = x for every sample; v1 = c[1:4], v2 = c[4:7]
    e = np.tile(np.array([1.0, 0.0, 0.0]), (N, 1))
    v1, v2 = c_raw[:, 1:4], c_raw[:, 4:7]
    dv = v1 - v2
    dvx = np.sum(dv * e, axis=-1)
    dv_perp = dv - dvx[:, None] * e
    sv = v1 + v2

    def channels(rr):
        dr = rr[:, :3] - rr[:, 3:]
        dr_par = np.sum(dr * e, axis=-1)
        return dr_par, dr - dr_par[:, None] * e, rr[:, :3] + rr[:, 3:]

    def slope(y, xs):
        return float(np.cov(y, xs, bias=True)[0, 1] / np.var(xs))

    par_t, perp_t, sr_t = channels(r_next)
    par_m, perp_m, sr_m = channels(r_mean)
    var_perp = float(np.mean(np.sum(dv_perp * dv_perp, axis=-1)))
    var_sv = float(np.mean(np.sum(sv * sv, axis=-1)))
    b = {
        "b_par_true": slope(par_t, dvx), "b_par_model": slope(par_m, dvx),
        "b_perp_true": float(np.mean(np.sum(dv_perp * perp_t, -1))) / var_perp,
        "b_perp_model": float(np.mean(np.sum(dv_perp * perp_m, -1))) / var_perp,
        "b_com_true": float(np.mean(np.sum(sv * sr_t, -1))) / var_sv,
        "b_com_model": float(np.mean(np.sum(sv * sr_m, -1))) / var_sv,
    }
    out = {f"gamma_{ch}": b[f"b_{ch}_true"] - b[f"b_{ch}_model"] for ch in ("par", "perp", "com")}
    out.update(b)
    out.update({f"friction_ratio_{ch}": b[f"b_{ch}_model"] / b[f"b_{ch}_true"] for ch in ("par", "perp", "com")})
    out.update({"model_dir": str(model_dir), "bench_dir": str(bench_dir), "n_files": n_files,
                "n_transitions": int(N), "n_draws": n_draws, "sample_seed": sample_seed})
    return out


def _axis_unit(q1, q2, boxsize):
    rel = _minimal_image(q2 - q1, boxsize)
    n = np.linalg.norm(rel, axis=-1, keepdims=True)
    return rel / np.clip(n, 1e-12, None)


@torch.no_grad()
def eq_sample_batch(model, normalizer, flat, sl, boxsize, device, Tr, Tz, n_draws):
    """Teacher-forced draws of model r_{n+1} for a slice of transitions.

    Returns (r1, r2) physical noise, each shape [n_draws, N_slice, 3].
    """
    def sc_v(x):
        return torch.tensor(x[sl] / normalizer.velocity_scale, dtype=torch.float32)

    def sc_r(x):
        return torch.tensor(x[sl] / normalizer.auxiliary_scale, dtype=torch.float32)

    feat = model.graph_featurisation() if hasattr(model, "graph_featurisation") else {}
    batch = build_dimer_graph_batch(
        q1=torch.tensor(flat["q1"][sl], dtype=torch.float32),
        q2=torch.tensor(flat["q2"][sl], dtype=torch.float32),
        v1=sc_v(flat["v1_n"]), v2=sc_v(flat["v2_n"]),
        r1=sc_r(flat["r1_n"]), r2=sc_r(flat["r2_n"]),
        v1_prev=sc_v(flat["v1_nm1"]), v2_prev=sc_v(flat["v2_nm1"]),
        r1_prev=sc_r(flat["r1_nm1"]), r2_prev=sc_r(flat["r2_nm1"]),
        boxsize=boxsize, **feat)
    batch = move_graph_batch_to_device(batch, device)
    outs = []
    for _ in range(n_draws):
        r_norm, _, _ = model.sample_torch(batch, Tr=Tr, Tz=Tz)  # [2N,3] normalised
        r_phys = (r_norm * normalizer.auxiliary_scale).cpu().numpy().reshape(-1, 2, 3)
        outs.append(r_phys)
    outs = np.stack(outs, axis=0)              # [n_draws, N, 2, 3]
    return outs[:, :, 0, :], outs[:, :, 1, :]


def calibrate_eq(run_dir, max_samples=60000, n_draws=8, Tr=1.0, Tz=1.0, batch=8192,
              sample_seed=0, device=None, dataset_dir=None):
    """Teacher-forced friction deficit of an EQ model (E3DimerCVAE) in ``run_dir``.

    ``dataset_dir`` replaces the training-data path stored in the run's config.yaml
    (needed when the run directory was moved to another machine)."""
    device = device or torch.device("cpu")
    config, normalizer, model, ckpt = load_trained_model(Path(run_dir), device)
    boxsize = config.system.boxsize

    # Held-out benchmark transitions, using the SAME split as training.
    np.random.seed(config.experiment.seed)
    torch.manual_seed(config.experiment.seed)
    raw, _ = load_datasets(str(dataset_dir).rstrip("/") + "/" if dataset_dir else config.data.dataset_dir,
                           n_datasets=config.data.train_trajectories,
                           n_total=config.data.total_trajectories, trajtype="bench")
    q, v, r = extract_vars(raw)
    structured = construct_dqpipimririm_tensors(q, v, r)
    _, val = split_by_trajectory(structured, config.data.val_fraction)
    flat = {k: (v_.reshape(-1, 3).numpy() if torch.is_tensor(v_)
                else np.asarray(v_).reshape(-1, 3)) for k, v_ in val.items()}

    N = flat["q1"].shape[0]
    idx = np.random.default_rng(sample_seed).permutation(N)[:min(max_samples, N)]
    for k in flat:
        flat[k] = flat[k][idx]
    N = flat["q1"].shape[0]

    e = _axis_unit(flat["q1"], flat["q2"], boxsize)
    dv = flat["v1_n"] - flat["v2_n"]
    dvx = np.sum(dv * e, axis=-1)
    dv_perp = dv - dvx[:, None] * e
    sv = flat["v1_n"] + flat["v2_n"]

    # TRUE next-step noise
    dr_true = flat["r1_next"] - flat["r2_next"]
    dr_par_true = np.sum(dr_true * e, axis=-1)
    dr_perp_true_vec = dr_true - dr_par_true[:, None] * e
    sr_true = flat["r1_next"] + flat["r2_next"]

    # MODEL next-step noise (teacher-forced), averaged over draws -> conditional mean
    r1d, r2d = [], []
    for s in range(0, N, batch):
        sl = slice(s, min(s + batch, N))
        a1, a2 = eq_sample_batch(model, normalizer, flat, sl, boxsize, device,
                                    Tr, Tz, n_draws)
        r1d.append(a1)
        r2d.append(a2)
    r1_mean = np.concatenate(r1d, axis=1).mean(axis=0)   # [N,3]
    r2_mean = np.concatenate(r2d, axis=1).mean(axis=0)
    dr_mean = r1_mean - r2_mean
    dr_par_mean = np.sum(dr_mean * e, axis=-1)
    dr_perp_mean_vec = dr_mean - dr_par_mean[:, None] * e
    sr_model = r1_mean + r2_mean

    # Friction slopes (Cov / Var) per channel, benchmark vs model.
    def slope(y, x_scalar):
        return float(np.cov(y, x_scalar, bias=True)[0, 1] / np.var(x_scalar))

    b_par_true = slope(dr_par_true, dvx)
    b_par_model = slope(dr_par_mean, dvx)
    var_dvperp = float(np.mean(np.sum(dv_perp * dv_perp, axis=-1)))
    b_perp_true = float(np.mean(np.sum(dv_perp * dr_perp_true_vec, axis=-1))) / var_dvperp
    b_perp_model = float(np.mean(np.sum(dv_perp * dr_perp_mean_vec, axis=-1))) / var_dvperp
    var_sv = float(np.mean(np.sum(sv * sv, axis=-1)))
    b_com_true = float(np.mean(np.sum(sv * sr_true, axis=-1))) / var_sv
    b_com_model = float(np.mean(np.sum(sv * sr_model, axis=-1))) / var_sv

    gains = {
        "gamma_par": b_par_true - b_par_model,
        "gamma_perp": b_perp_true - b_perp_model,
        "gamma_com": b_com_true - b_com_model,
        "b_par_true": b_par_true, "b_par_model": b_par_model,
        "b_perp_true": b_perp_true, "b_perp_model": b_perp_model,
        "b_com_true": b_com_true, "b_com_model": b_com_model,
        "run_dir": str(run_dir), "n_transitions": int(N),
        "best_val_loss": ckpt.get("best_val_loss"),
    }
    return {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
            for k, v in gains.items()}
