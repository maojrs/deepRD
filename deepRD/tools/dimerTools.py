"""Dimer geometry in torch: minimal-image bond vector, the bond-aligned local frame and
lab <-> local transforms of per-particle vectors. Used by the dimer CVAE samplers
(deepRD.noiseSampler.cvaeModels.cvae, cvaeSampler.CVAE_LF) for local-frame conditioning.
"""
import numpy as np
import torch


def dimer_rel_com(a1: torch.Tensor, a2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Given per-particle vectors a1,a2 (...,3), return (rel, com).
    rel = a2 - a1
    com = 0.5*(a1 + a2)
    """
    rel = a2 - a1
    com = 0.5 * (a1 + a2)
    return rel, com


def dimer_from_rel_com(rel: torch.Tensor, com: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Inverse mapping:
    a1 = com - 0.5*rel
    a2 = com + 0.5*rel
    """
    a1 = com - 0.5 * rel
    a2 = com + 0.5 * rel
    return a1, a2


def minimal_image_rel(q1, q2, boxsize=None, boundary_type='periodic'):
    """
    q1, q2: [..., 3] torch tensors
    returns q2 - q1 with minimal-image convention matching trajectoryTools.relativePosition
    """
    rel = q2 - q1  # [..., 3]

    if boundary_type == "periodic" and boxsize is not None:
        # box: tensor of shape [3]
        if torch.is_tensor(boxsize):
            box = boxsize.to(dtype=rel.dtype, device=rel.device)
        elif isinstance(boxsize, (list, tuple, np.ndarray)):
            box = torch.as_tensor(boxsize, dtype=rel.dtype, device=rel.device)
        else:  # scalar -> same in all dims
            box = torch.as_tensor(boxsize, dtype=rel.dtype, device=rel.device)

        if box.ndim == 0:
            box = box.expand(3)
        elif box.numel() == 3:
            box = box.reshape(3)
        else:
            raise ValueError(
                f"boxsize must be a scalar or 3-vector, got shape {tuple(box.shape)}"
            )

        # broadcast box over leading dims, minimal image per component
        rel = rel - box * torch.round(rel / box)

    return rel


def build_local_frame(
    q1: torch.Tensor,
    q2: torch.Tensor,
    boxsize: float = 5.0,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Build bond-aligned local orthonormal frame for a dimer.

    Args
    ----
    q1, q2 : (..., 3)
        Particle positions in lab xyz.
    boxsize : float or (3,)
        Periodic box size(s) used for minimal image convention.
    eps : float
        Numerical epsilon.

    Returns
    -------
    R : (..., 3, 3)
        Rotation matrix whose columns are [e1, e2, e3] in lab coords.
        For any lab vector v_xyz: v_local = R^T @ v_xyz,  v_xyz = R @ v_local.
    r : (...,)
        Bond length ||d|| with minimal image convention.
    """
    # relative vector with minimal image
    d = minimal_image_rel(q1, q2, boxsize)                 # (..., 3)
    r = torch.linalg.norm(d, dim=-1).clamp_min(eps)     # (...,)
    e1 = d / r.unsqueeze(-1)                            # (..., 3)

    # Choose a reference axis not too aligned with e1 to build e2 stably
    # If |e1_x| < 0.9 => use x-axis else y-axis
    ex = torch.zeros_like(e1)
    ex[..., 0] = 1.0
    ey = torch.zeros_like(e1)
    ey[..., 1] = 1.0
    use_ex = (e1[..., 0].abs() < 0.9).unsqueeze(-1)     # (..., 1)
    a = torch.where(use_ex, ex, ey)                      # (..., 3)

    # Gram–Schmidt to make e2 orthogonal to e1
    a_proj = (a * e1).sum(dim=-1, keepdim=True) * e1
    u2 = a - a_proj
    u2_norm = torch.linalg.norm(u2, dim=-1, keepdim=True).clamp_min(eps)
    e2 = u2 / u2_norm                                    # (..., 3)

    # Right-handed e3
    e3 = torch.cross(e1, e2, dim=-1)                     # (..., 3)
    e3_norm = torch.linalg.norm(e3, dim=-1, keepdim=True).clamp_min(eps)
    e3 = e3 / e3_norm

    # Rotation matrix with columns [e1, e2, e3]
    R = torch.stack([e1, e2, e3], dim=-1)                # (..., 3, 3)
    return R, r


def to_local(R: torch.Tensor, v_xyz: torch.Tensor) -> torch.Tensor:
    """
    Convert one or more concatenated 3D lab-frame vectors to local frame.

    Args
    ----
    R : (..., 3, 3)
        Rotation matrix with columns [e1, e2, e3] in lab coords.
    v_xyz : (..., 3*K)
        One or more concatenated 3D vectors in lab xyz coordinates.

    Returns
    -------
    v_local : (..., 3*K)
        Same shape as v_xyz, with each 3D block transformed as R^T @ v.
    """
    if v_xyz.shape[-1] % 3 != 0:
        raise ValueError(
            f"Last dimension of v_xyz must be a multiple of 3, got {v_xyz.shape[-1]}"
        )

    original_shape = v_xyz.shape
    k = original_shape[-1] // 3

    # (..., 3*K) -> (..., K, 3)
    v_blocks = v_xyz.reshape(*original_shape[:-1], k, 3)

    # Need R to broadcast over the K vector blocks.
    # R:        (..., 3, 3)
    # R_T:      (..., 3, 3)
    # R_T_exp:  (..., 1, 3, 3)
    # v_exp:    (..., K, 3, 1)
    v_local = (
        R.transpose(-2, -1).unsqueeze(-3)
        @ v_blocks.unsqueeze(-1)
    ).squeeze(-1)

    # (..., K, 3) -> (..., 3*K)
    return v_local.reshape(*original_shape)


def to_xyz(R: torch.Tensor, v_local: torch.Tensor) -> torch.Tensor:
    """
    Convert one or more concatenated 3D local-frame vectors to lab frame.

    Args
    ----
    R : (..., 3, 3)
        Rotation matrix with columns [e1, e2, e3] in lab coords.
    v_local : (..., 3*K)
        One or more concatenated 3D vectors in local coordinates.

    Returns
    -------
    v_xyz : (..., 3*K)
        Same shape as v_local, with each 3D block transformed as R @ v.
    """
    if v_local.shape[-1] % 3 != 0:
        raise ValueError(
            f"Last dimension of v_local must be a multiple of 3, got {v_local.shape[-1]}"
        )

    original_shape = v_local.shape
    k = original_shape[-1] // 3

    # (..., 3*K) -> (..., K, 3)
    v_blocks = v_local.reshape(*original_shape[:-1], k, 3)

    # R:       (..., 3, 3)
    # R_exp:   (..., 1, 3, 3)
    # v_exp:   (..., K, 3, 1)
    v_xyz = (
        R.unsqueeze(-3)
        @ v_blocks.unsqueeze(-1)
    ).squeeze(-1)

    # (..., K, 3) -> (..., 3*K)
    return v_xyz.reshape(*original_shape)


def dimer_to_local(R: torch.Tensor, a1_xyz: torch.Tensor, a2_xyz: torch.Tensor, rel=True):

    if rel==True:
        a1_xyz, a2_xyz = dimer_rel_com(a1_xyz, a2_xyz)

    a1_loc = to_local(R, a1_xyz)
    a2_loc = to_local(R, a2_xyz)

    return a1_loc, a2_loc

def dimer_to_xyz(R: torch.Tensor, a1_loc: torch.Tensor, a2_loc: torch.Tensor, rel=True):

    a1_xyz = to_xyz(R, a1_loc)
    a2_xyz = to_xyz(R, a2_loc)

    if rel==True:
        a1_xyz, a2_xyz = dimer_from_rel_com(a1_xyz, a2_xyz)

    return a1_xyz, a2_xyz

