"""
Rollout samplers for the trained E3DimerCVAE (integrator key ``E3_base``).

* ``load_trained_model``: config, normaliser and weights of a run directory.
* ``E3DimerRolloutSampler``: turns the integrator's 30-d conditioning vector into an E3
  graph batch, draws r^{n+1} for both beads and returns it in physical units.
* ``E3DimerRolloutSamplerFD``: the same plus Fix A, the friction correction below.

Fix A. The trained E3 decoder reproduces the correct per-step auxiliary-noise magnitude
but only ~72-75% of the benchmark noise-velocity anticorrelation -- the
memory-friction term that dissipates relative and centre-of-mass kinetic energy.
The reduced dynamics therefore run hot (velocity marginal over-dispersed).

``E3DimerRolloutSamplerFD`` adds the missing
friction back as an equivariant, velocity-dependent correction to the sampled
noise:

    e       = bond unit vector (from q1, q2)
    dv      = v1 - v2                        (relative velocity)
    dvx     = dv . e                         (axial relative velocity)
    dv_perp = dv - dvx e                     (perpendicular relative velocity)
    sv      = v1 + v2                        (centre-of-mass velocity, x2)

    d_rel   = g * ( gamma_par * dvx * e + gamma_perp * dv_perp )
    d_com   = g * ( gamma_com * sv )
    r1     += 0.5 * (d_rel + d_com)
    r2     += 0.5 * (d_com - d_rel)

so that Cov(r1 - r2, dv) and Cov(r1 + r2, sv) are pushed toward the benchmark.
The three ``gamma_*`` gains are the per-channel friction deficits calibrated by
``corrections.friction.calibrate_eq``. The scalar gain ``g`` (default 1.0) sweeps 0 (baseline)
-> 1 (full calibrated correction); it is selected on the velocity marginal by
the two-stage rule (paper_k10 ``select_gain.py``) and is orthogonal to the calibration.
"""
import json
from pathlib import Path

import numpy as np
import torch

from deepRD.noiseSampler.cvaeModels.cvae.config import build_model_from_config_e3, load_config
from deepRD.noiseSampler.cvaeModels.e3cvae.normalization import E3VectorNormalizer
from deepRD.noiseSampler.cvaeModels.e3cvae.tools import build_dimer_graph_batch
from deepRD.noiseSampler.cvaeModels.e3cvae.training import move_graph_batch_to_device


def load_trained_model(run_dir: Path, device: torch.device):
    config = load_config(run_dir / "config.yaml")
    normalizer = E3VectorNormalizer.load_json(run_dir / config.paths.scaler_name)
    model = build_model_from_config_e3(config).to(device)
    checkpoint = torch.load(run_dir / config.paths.checkpoint_name, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return config, normalizer, model, checkpoint


class E3DimerRolloutSampler:
    """
    Adapter from the 30D E3_base integrator conditioning vector to E3DimerCVAE.

    Conditioning layout:
        q1 q2 v1_n v2_n v1_nm1 v2_nm1 r1_n r2_n r1_nm1 r2_nm1
    """

    def __init__(self, model, normalizer: E3VectorNormalizer, boxsize: float, device: torch.device, Tr: float = 1.0, Tz: float = 1.0):
        self.model = model
        self.normalizer = normalizer
        self.boxsize = boxsize
        self.device = device
        self.Tr = Tr
        self.Tz = Tz
        # mirror the model's input featurisation (dx scalar / radial resolution) so
        # rollout graphs match how the model was trained (default = legacy).
        self.feat = model.graph_featurisation() if hasattr(model, "graph_featurisation") else {}

    @torch.no_grad()
    def sample(self, conditioned_vars):
        c = np.asarray(conditioned_vars, dtype=np.float32).reshape(30)
        q1, q2 = c[0:3], c[3:6]
        v1, v2 = c[6:9], c[9:12]
        v1p, v2p = c[12:15], c[15:18]
        r1, r2 = c[18:21], c[21:24]
        r1p, r2p = c[24:27], c[27:30]

        structured = {
            "q1": torch.tensor(q1, dtype=torch.float32)[None, :],
            "q2": torch.tensor(q2, dtype=torch.float32)[None, :],
            "v1_n": torch.tensor(v1, dtype=torch.float32)[None, :],
            "v2_n": torch.tensor(v2, dtype=torch.float32)[None, :],
            "v1_nm1": torch.tensor(v1p, dtype=torch.float32)[None, :],
            "v2_nm1": torch.tensor(v2p, dtype=torch.float32)[None, :],
            "r1_n": torch.tensor(r1, dtype=torch.float32)[None, :],
            "r2_n": torch.tensor(r2, dtype=torch.float32)[None, :],
            "r1_nm1": torch.tensor(r1p, dtype=torch.float32)[None, :],
            "r2_nm1": torch.tensor(r2p, dtype=torch.float32)[None, :],
        }
        structured = self.normalizer.transform(structured)
        batch = build_dimer_graph_batch(
            q1=structured["q1"],
            q2=structured["q2"],
            v1=structured["v1_n"],
            v2=structured["v2_n"],
            r1=structured["r1_n"],
            r2=structured["r2_n"],
            v1_prev=structured["v1_nm1"],
            v2_prev=structured["v2_nm1"],
            r1_prev=structured["r1_nm1"],
            r2_prev=structured["r2_nm1"],
            boxsize=self.boxsize,
            **self.feat,
        )
        batch = move_graph_batch_to_device(batch, self.device)
        r_norm, _, _ = self.model.sample_torch(batch, Tr=self.Tr, Tz=self.Tz)
        r_phys = self.normalizer.inverse_transform_aux(r_norm).reshape(2, 3)
        return r_phys.cpu().numpy().reshape(6)


def _minimal_image(rel, boxsize):
    return rel - boxsize * np.round(rel / boxsize)


class E3DimerRolloutSamplerFD(E3DimerRolloutSampler):
    """Base E3 rollout sampler + additive fluctuation-dissipation correction.

    Parameters
    ----------
    model, normalizer, boxsize, device, Tr, Tz
        Passed straight through to ``E3DimerRolloutSampler``.
    gains_path : str or Path, optional
        JSON file written by ``calibrate_eq`` holding ``gamma_par``,
        ``gamma_perp``, ``gamma_com``. Ignored if ``gains`` is given.
    gains : dict, optional
        In-memory gains dict (same keys); takes precedence over ``gains_path``.
    gain : float
        Scalar amplitude of the correction (0 = baseline, 1 = full calibration).
    """

    def __init__(self, model, normalizer, boxsize, device, Tr=1.0, Tz=1.0,
                 gains_path=None, gain=1.0, gains=None):
        super().__init__(model, normalizer, boxsize, device, Tr=Tr, Tz=Tz)
        if gains is None:
            if gains_path is None:
                raise ValueError("provide either `gains` or `gains_path`")
            with open(gains_path, "r") as f:
                gains = json.load(f)
        self.gamma_par = float(gains["gamma_par"])
        self.gamma_perp = float(gains["gamma_perp"])
        self.gamma_com = float(gains["gamma_com"])
        self.gain = float(gain)

    def sample(self, conditioned_vars):
        r = super().sample(conditioned_vars)  # physical 6D [r1(3), r2(3)]
        if self.gain == 0.0:
            return r
        c = np.asarray(conditioned_vars, dtype=np.float64).reshape(30)
        q1, q2 = c[0:3], c[3:6]
        v1, v2 = c[6:9], c[9:12]
        rel = _minimal_image(q2 - q1, self.boxsize)
        e = rel / max(np.linalg.norm(rel), 1e-12)

        dv = v1 - v2
        dvx = float(dv @ e)
        dv_perp = dv - dvx * e
        sv = v1 + v2

        d_rel = self.gain * (self.gamma_par * dvx * e + self.gamma_perp * dv_perp)
        d_com = self.gain * (self.gamma_com * sv)
        r = r.copy()
        r[0:3] += 0.5 * (d_rel + d_com)
        r[3:6] += 0.5 * (d_com - d_rel)
        return r
