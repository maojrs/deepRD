"""
Fix M: inference-time conditional-mean correction for CVAE_LF rollouts.

The rollout drift comes from the model's small teacher-forced conditional-mean
bias delta(dx) (RMS ~2.7e-4), amplified by the autoregressive r-feedback loop.
Subtracting delta(dx) from each sampled r's bond-parallel relative component
removes that forcing error. The bias table comes from a separate measurement on
held-out data (centers, delta) stored as an .npz.

Correction, in the lab frame (the recorded r includes it):

    e  = unit bond vector q1 -> q2
    d  = gain * delta(dx)          (linear interpolation of the bias table)
    r1 += 0.5*d*e ;  r2 -= 0.5*d*e     => (r2 - r1).e reduced by d

Promoted verbatim (numerics unchanged) from tests/condmean_rollout/fixm_sampler.py
on 2026-11-27.
"""
import pickle
from pathlib import Path

import numpy as np
import torch

from deepRD.noiseSampler.cvae.config import load_config
from deepRD.noiseSampler.cvaeSampler import CVAE_LF


def _minimal_image(rel, boxsize):
    return rel - boxsize * np.round(rel / boxsize)


class CVAE_LF_M(CVAE_LF):
    def __init__(self, *args, bias_path=None, gain=1.0, boxsize=5.0, **kwargs):
        super().__init__(*args, **kwargs)
        d = np.load(bias_path)
        self._bias_centers = d["centers"].astype(np.float64)
        self._bias_delta = d["delta"].astype(np.float64)
        self.gain = float(gain)
        self._m_boxsize = float(boxsize)

    def sample(self, c_n_np, Tr=1.0, Tz=1.0, device=None):
        r = super().sample(c_n_np, Tr=Tr, Tz=Tz, device=device)
        if self.gain == 0.0:
            return r
        cond_type = getattr(self, "cond_type", None)
        if cond_type != "local_dqipipimririm":
            raise ValueError(f"Fix M implemented for local_dqipipimririm only, got {cond_type!r}")

        c = np.asarray(c_n_np, dtype=np.float64).reshape(-1)
        q1, q2 = c[0:3], c[3:6]
        rel = _minimal_image(q2 - q1, self._m_boxsize)
        dx = float(np.linalg.norm(rel))
        e = rel / max(dx, 1e-12)

        d = self.gain * float(np.interp(dx, self._bias_centers, self._bias_delta))
        r = np.asarray(r, dtype=np.float64).reshape(6).copy()
        r[0:3] += 0.5 * d * e
        r[3:6] -= 0.5 * d * e
        return r


def load_cvae_lf_m_run(run_dir, bias_path, gain=1.0, map_location="cpu", boxsize=5.0):
    """Load a CVAE_LF run directory (config.yaml, checkpoint, scalers) as CVAE_LF_M."""
    run_dir = Path(run_dir)
    config = load_config(run_dir / "config.yaml")
    model = CVAE_LF_M(
        zdim=config.model.latent_dim,
        system_type=config.system.system_type,
        cond_type=config.data.conditioning,
        hidden=tuple(config.model.hidden_dims),
        bias_path=bias_path, gain=gain, boxsize=boxsize,
    )
    checkpoint = torch.load(run_dir / config.paths.checkpoint_name,
                            map_location=map_location, weights_only=True)
    state = checkpoint["model_state"] if isinstance(checkpoint, dict) and "model_state" in checkpoint else checkpoint
    model.load_state_dict(state, strict=False)
    scaler_path = run_dir / config.paths.scaler_name
    try:
        with open(scaler_path, "rb") as f:
            scalers = pickle.load(f)
    except Exception:
        import joblib
        scalers = joblib.load(scaler_path)
    model.attach_normalizers(**scalers)
    model.set_temps(Tr=1.0, Tz=1.0)
    model.eval()
    return config, model, scalers
