import torch
import numpy as np

"""
Transforms for CVAE local frame construction and relative velocity computation.
The dimer geometry (minimal image, bond-aligned local frame) is in deepRD.tools.dimerTools.
"""
from deepRD.tools.dimerTools import (  # noqa: F401  (re-exported for the cvae modules)
    build_local_frame, dimer_from_rel_com, dimer_rel_com, minimal_image_rel, to_local, to_xyz)

def compute_norms_separate(x, dim=-1):
    """
    Returns norms of separate component
    x: [..., 6]
    """
    x1_norm = torch.norm(x[..., :3], dim=-1)
    x2_norm = torch.norm(x[..., 3:6], dim=-1)

    return x1_norm, x2_norm


def compute_axisRelVel(q1, q2, v1, v2, boxsize, boundary_type="periodic"):
    """
    Computes axis-relative velocity for a dimer in a fully vectorised way.

    Inputs:
      q1, q2: positions  [..., 3]
      v1, v2: velocities [..., 3]
      boxsize: scalar or 3-vector
      boundary_type: "periodic" or "none"

    Returns:
      axisRelVel: tensor [...]
    """

    # Minimal-image relative position
    rel_pos = minimal_image_rel(q1, q2, boxsize, boundary_type)   # [..., 3]

    # Relative velocity
    rel_vel = v2 - v1                                             # [..., 3]

    # Unit vector along dimer axis
    norm_rel = torch.norm(rel_pos, dim=-1, keepdim=True)          # [..., 1]
    unit_rel = rel_pos / (norm_rel + 1e-12)                       # avoid div-by-zero

    # Projection of relative velocity onto dimer axis
    axis_rel_vel = torch.sum(rel_vel * unit_rel, dim=-1, keepdim=False)  # [...]

    return axis_rel_vel

def compute_dx_dvx(q1, q2, v1, v2, boxsize, boundary_type="periodic", keepdim=False):
    """
    Computes bond length dx and axis-relative velocity dvx for a dimer in a
    fully vectorised way.

    Inputs:
      q1, q2: positions  [..., 3]
      v1, v2: velocities [..., 3]
      boxsize: scalar or 3-vector
      boundary_type: "periodic" or "none"
      keepdim: if True, return dx and dvx as [..., 1]; otherwise [...]

    Returns:
      dx, dvx: tensors with shape [...] or [..., 1] if keepdim=True
    """

    rel = minimal_image_rel(q1, q2, boxsize=boxsize, boundary_type=boundary_type)
    dx = torch.linalg.norm(rel, dim=-1, keepdim=keepdim)
    denom = dx if keepdim else dx.unsqueeze(-1)
    e = rel / denom.clamp_min(1e-12)
    dvx = torch.sum((v2 - v1) * e, dim=-1, keepdim=keepdim)
    
    return (dx, dvx)


def unpack_state_vector(c_n_np, cond_type, device=None):
    if cond_type not in ("E3_base", "E3_dqipipimririm"):
        raise ValueError(f"Unsupported E3 state vector conditioning: {cond_type}")

    c_n_np = np.asarray(c_n_np, dtype=np.float32)
    if c_n_np.ndim == 1:
        c_n_np = c_n_np[None]
    if c_n_np.shape[-1] < 30:
        raise ValueError(
            f"E3 sampling expects a physical state vector with at least 30 values, got {c_n_np.shape[-1]}"
        )

    state = torch.as_tensor(c_n_np, dtype=torch.float32, device=device)

    q1 = state[:, 0:3]
    q2 = state[:, 3:6]
    v1 = state[:, 6:9]
    v2 = state[:, 9:12]
    v1p = state[:, 12:15]
    v2p = state[:, 15:18]
    r1 = state[:, 18:21]
    r2 = state[:, 21:24]
    r1p = state[:, 24:27]
    r2p = state[:, 27:30]

    return q1, q2, v1, v2, v1p, v2p, r1, r2, r1p, r2p
