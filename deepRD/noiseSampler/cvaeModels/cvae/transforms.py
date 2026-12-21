import torch

"""
Transforms for CVAE local frame construction and relative velocity computation.
The dimer geometry (minimal image, bond-aligned local frame) is in deepRD.tools.dimerTools.
"""
from deepRD.tools.dimerTools import (  # noqa: F401  (re-exported for the cvae modules)
    build_local_frame, dimer_from_rel_com, dimer_rel_com, minimal_image_rel, to_local, to_xyz)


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


