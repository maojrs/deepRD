"""
CVAE_LF with the bond length Δx expanded in 16 Gaussian radial basis functions
(the paper's LF model, "local frame + RBF Δx").

    phi_k(dx) = exp(-(dx - c_k)^2 / w^2),  c_k = linspace(0, r_cut, 16),  w = r_cut / 16

This is the same expansion as the E3 model's ``radial_embedding``
(``e3cvae/tools.py``). A smooth MLP fed the raw scalar Δx fits a smoothed
conditional mean E[r_par | Δx] (spectral bias); the localized basis lets the LF
model follow the sharp kink near Δx ~ 0.8 that the E3 model already resolves.

The integrator still requests the raw per-step state with
``conditionedOn='local_dqipipimririm'``; only the model's internal featurization
of the Δx entry changes. Promoted unchanged from ``tests/rbf_dx/cvae_lf_rbf.py``
(2026-12-08); checkpoints trained with that module load here bit-identically.
"""
from pathlib import Path

import joblib
import numpy as np
import torch

from deepRD.tools.trajectoryTools import build_local_frame, to_local, to_xyz
from deepRD.noiseSampler.cvaeSampler import CVAE_LF

RBF_COND_TYPE = "local_dqipipimririm_rbf16"
N_BASIS = 16
R_CUT = 2.0
INTEGRATOR_COND = "local_dqipipimririm"  # integrator dispatch key for the raw state

# Width of the raw conditioning without its Δx column, per RBF conditioning type;
# the model's conditioning width is that + N_BASIS. The v^{n-1}-free variant is the
# thesis E15 ablation.
RAW_MINUS_DX = {
    "local_dqipipimririm_rbf16": 24,   # v^n, v^{n-1}, r^n, r^{n-1}
    "local_dqipiririm_rbf16": 18,      # v^n, r^n, r^{n-1}
}


def dx_rbf(dx: torch.Tensor, num_basis: int = N_BASIS, r_cut: float = R_CUT) -> torch.Tensor:
    """dx: (..., 1) -> (..., num_basis). Same formula as e3cvae/tools.py::radial_embedding."""
    centers = torch.linspace(0.0, r_cut, num_basis, device=dx.device, dtype=dx.dtype)
    widths = r_cut / num_basis
    return torch.exp(-((dx - centers) ** 2) / (widths ** 2))


def featurize(c_raw: torch.Tensor) -> torch.Tensor:
    """Raw local-frame conditioning [N, 25] (Δx first) -> RBF features [N, 40]."""
    return torch.cat([dx_rbf(c_raw[:, 0:1]), c_raw[:, 1:]], dim=-1)


class CVAE_LF_RBF(CVAE_LF):

    @staticmethod
    def assign_dims(system_type: str, cond_type: str, idim_map=None, cdim_map=None):
        if cond_type in RAW_MINUS_DX:
            idim_map = {"dimer": 6}
            assert system_type in idim_map, f"Unknown system_type={system_type!r}"
            return idim_map[system_type], RAW_MINUS_DX[cond_type] + N_BASIS
        return CVAE_LF.assign_dims(system_type, cond_type, idim_map, cdim_map)

    def _sample_local_from_state(self, c_n_np, Tr=1.0, Tz=1.0, device=None):
        """CVAE_LF._sample_local_from_state's 'local_dqipipimririm' branch, with the
        Δx scalar RBF-expanded before concatenation instead of passed raw."""
        c_n_np = np.asarray(c_n_np, dtype=np.float32)
        if c_n_np.ndim != 1:
            raise ValueError('Use function _sample_local_from_state in Integrator only. '
                             'Use _sample_from_conditioning directly.')
        c_n_np = c_n_np.reshape(1, -1)
        q1, q2 = c_n_np[..., :3], c_n_np[..., 3:6]
        c_n_np = c_n_np[..., 6:]

        q1_t, q2_t = torch.from_numpy(q1).to(device=device), torch.from_numpy(q2).to(device=device)
        c_t = torch.from_numpy(c_n_np).to(device=device)
        boxsize = 5.0
        R, bond_len = build_local_frame(q1_t, q2_t, boxsize=boxsize)

        dq = c_t[..., 0:1]
        if not torch.allclose(dq, bond_len[:, None], rtol=1e-4, atol=1e-5):
            raise ValueError(
                f"Provided dx={dq.detach().cpu().numpy()} does not match "
                f"bond_len from q1/q2={bond_len.detach().cpu().numpy()}"
            )
        c_loc_t = torch.cat((dx_rbf(dq), to_local(R, c_t[..., 1:])), dim=-1)

        c_loc_np = c_loc_t.detach().cpu().numpy().astype(np.float32)
        out_loc = self._sample_from_conditioning(c_loc_np, Tr=Tr, Tz=Tz, device=device)
        out_loc_t = torch.from_numpy(out_loc).to(device=device)
        out_xyz = to_xyz(R, out_loc_t).cpu().numpy()
        return out_xyz.squeeze(0)


def load_lf_rbf(checkpoint, zdim=3, hidden=(256, 256), cond_type=RBF_COND_TYPE, cls=CVAE_LF_RBF):
    """Load a CVAE_LF_RBF checkpoint for sampling (scalers next to it in scalers.pkl).

    ``checkpoint`` is the checkpoint file or its run directory. Sets torch to one
    thread, as every rollout worker does.
    """
    checkpoint = Path(checkpoint)
    if checkpoint.is_dir():
        checkpoint = checkpoint / "checkpoint.pt"
    torch.set_num_threads(1)
    m = cls(zdim=zdim, system_type="dimer", cond_type=cond_type, hidden=tuple(hidden))
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    m.load_state_dict(state.get("model_state", state), strict=False)
    m.attach_normalizers(**joblib.load(checkpoint.parent / "scalers.pkl"))
    m.set_temps(Tr=1.0, Tz=1.0)
    m.eval()
    return m
