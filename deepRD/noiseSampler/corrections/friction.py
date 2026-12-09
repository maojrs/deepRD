"""
Fix A (friction correction) for the LF model, CVAE_LF_RBF.

The E3 version lives in ``deepRD.noiseSampler.e3cvae.reproduce`` (``calibrate_gains``
and ``fd_sampler.E3DimerRolloutSamplerFD``); this module is its LF counterpart, with
the same formulas evaluated in the LF local frame.

* ``calibrate_lf``: teacher-forced per-channel friction deficit gamma_ch = b_true - b_model
  for the relative-axial, relative-perpendicular and centre-of-mass channels. The
  rel-axial slope is a centred Cov/Var; rel-perp and COM use uncentred dot products;
  the model's conditional mean is averaged over ``n_draws`` draws.
* ``CVAE_LF_RBF_FD``: CVAE_LF_RBF whose lab-frame sample gets the friction term
  ``gain * gamma_ch * (velocity channel)`` added.

The paper keeps LF at gain 0. Running the gain rule on the six LF k = 10 seeds gives
g = 0 when stage 2 also looks below the stage-1 pick (tests/lf_gain_k10, 2026-11-27).
Promoted unchanged from ``tests/lf_gain_k10/lf_fd.py``.
"""
from pathlib import Path

import h5py
import joblib
import numpy as np
import torch

import deepRD.tools.analysisTools as analysisTools
from deepRD.noiseSampler.cvae.datasets import build_conditioning_and_scalers
from deepRD.noiseSampler.cvae.rbf import CVAE_LF_RBF, INTEGRATOR_COND, RBF_COND_TYPE, dx_rbf, load_lf_rbf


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
