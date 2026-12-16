"""
Periodic minimal image, local frames, rel/COM maps and the dx/dvx convention.
The package carries several copies of these helpers; they must agree.
"""
import numpy as np
import pytest
import torch

import deepRD.noiseSampler.cvaeModels.cvae.transforms as transforms
import deepRD.noiseSampler.cvaeModels.diagnostics.rollout_diags as rollout_diags
import deepRD.tools.dimerTools as dt
import deepRD.tools.trajectoryTools as tt
from deepRD.noiseSampler.cvaeModels.e3cvae.fd_sampler import _minimal_image as fd_minimal_image

from conftest import BOXSIZE


def _random_pairs(n=500, seed=0):
    g = torch.Generator().manual_seed(seed)
    q1 = (torch.rand(n, 3, generator=g, dtype=torch.float64) - 0.5) * BOXSIZE
    q2 = (torch.rand(n, 3, generator=g, dtype=torch.float64) - 0.5) * BOXSIZE
    return q1, q2


def test_minimal_image_known_answer():
    q1 = torch.tensor([[2.4, 0.0, 0.0]], dtype=torch.float64)
    q2 = torch.tensor([[-2.4, 0.0, 0.0]], dtype=torch.float64)
    rel = dt.minimal_image_rel(q1, q2, boxsize=BOXSIZE)
    torch.testing.assert_close(rel, torch.tensor([[0.2, 0.0, 0.0]], dtype=torch.float64))


def test_minimal_image_copies_agree():
    q1, q2 = _random_pairs()
    ref = dt.minimal_image_rel(q1, q2, boxsize=BOXSIZE)
    assert (ref.abs() <= BOXSIZE / 2 + 1e-12).all()
    torch.testing.assert_close(transforms.minimal_image_rel(q1, q2, boxsize=BOXSIZE), ref)
    torch.testing.assert_close(rollout_diags.minimal_image_rel(q1, q2, boxsize=BOXSIZE), ref)
    np.testing.assert_allclose(fd_minimal_image((q2 - q1).numpy(), BOXSIZE), ref.numpy())
    # the loop-based numpy version used by the integrators
    for a, b, r in zip(q1.numpy()[:50], q2.numpy()[:50], ref.numpy()[:50]):
        np.testing.assert_allclose(tt.relativePosition(a, b, "periodic", BOXSIZE), r, atol=1e-12)


def test_minimal_image_nonperiodic_is_plain_difference():
    q1, q2 = _random_pairs()
    torch.testing.assert_close(dt.minimal_image_rel(q1, q2, boxsize=BOXSIZE, boundary_type="none"), q2 - q1)


@pytest.mark.parametrize("module", [dt, transforms])
def test_local_frame_is_right_handed_orthonormal_and_bond_aligned(module):
    q1, q2 = _random_pairs()
    # include a bond exactly along x to hit the |e1_x| >= 0.9 branch
    q1 = torch.cat([q1, torch.zeros(1, 3, dtype=q1.dtype)])
    q2 = torch.cat([q2, torch.tensor([[0.7, 0.0, 0.0]], dtype=q2.dtype)])
    R, bond = module.build_local_frame(q1, q2, boxsize=BOXSIZE)
    eye = torch.eye(3, dtype=R.dtype).expand_as(R)
    torch.testing.assert_close(R.transpose(-1, -2) @ R, eye, atol=1e-10, rtol=0)
    torch.testing.assert_close(torch.linalg.det(R), torch.ones(len(R), dtype=R.dtype))
    rel = dt.minimal_image_rel(q1, q2, boxsize=BOXSIZE)
    torch.testing.assert_close(bond, rel.norm(dim=-1))
    torch.testing.assert_close(R[..., 0], rel / bond[:, None])
    # the bond vector is (|d|, 0, 0) in its own local frame
    loc = module.to_local(R, rel)
    torch.testing.assert_close(loc[:, 1:], torch.zeros_like(loc[:, 1:]), atol=1e-10, rtol=0)


@pytest.mark.parametrize("module", [dt, transforms])
def test_to_local_to_xyz_round_trip_multiblock(module):
    q1, q2 = _random_pairs(64)
    R, _ = module.build_local_frame(q1, q2, boxsize=BOXSIZE)
    v = torch.randn(64, 12, dtype=torch.float64)  # four concatenated 3-vectors
    torch.testing.assert_close(module.to_xyz(R, module.to_local(R, v)), v)
    # norms of every 3-block are preserved
    loc = module.to_local(R, v).reshape(64, 4, 3)
    torch.testing.assert_close(loc.norm(dim=-1), v.reshape(64, 4, 3).norm(dim=-1))
    with pytest.raises(ValueError):
        module.to_local(R, torch.zeros(64, 4, dtype=torch.float64))


def test_rel_com_round_trip():
    a1, a2 = torch.randn(2, 10, 3, dtype=torch.float64)
    rel, com = dt.dimer_rel_com(a1, a2)
    torch.testing.assert_close(rel, a2 - a1)
    b1, b2 = dt.dimer_from_rel_com(rel, com)
    torch.testing.assert_close(b1, a1)
    torch.testing.assert_close(b2, a2)
    R, _ = dt.build_local_frame(*_random_pairs(10), boxsize=BOXSIZE)
    l1, l2 = dt.dimer_to_local(R, a1, a2)
    c1, c2 = dt.dimer_to_xyz(R, l1, l2)
    torch.testing.assert_close(c1, a1)
    torch.testing.assert_close(c2, a2)


def test_dx_dvx_sign_convention_and_periodicity():
    # beads straddle the boundary: true separation 0.6 along +x from bead 1 to bead 2
    q1 = torch.tensor([[2.2, 0.0, 0.0]], dtype=torch.float64)
    q2 = torch.tensor([[-2.2, 0.0, 0.0]], dtype=torch.float64)
    v1 = torch.tensor([[0.0, 0.3, 0.0]], dtype=torch.float64)
    v2 = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64)  # bead 2 moving away => opening
    dx, dvx = transforms.compute_dx_dvx(q1, q2, v1, v2, boxsize=BOXSIZE)
    torch.testing.assert_close(dx, torch.tensor([0.6], dtype=torch.float64))
    torch.testing.assert_close(dvx, torch.tensor([1.0], dtype=torch.float64))
    torch.testing.assert_close(transforms.compute_axisRelVel(q1, q2, v1, v2, BOXSIZE), dvx)
    dx2, dvx2 = rollout_diags.compute_dx_dvx(torch.cat([q1, q2], -1)[None], torch.cat([v1, v2], -1)[None])
    torch.testing.assert_close(dx2, dx[None])
    torch.testing.assert_close(dvx2, dvx[None])


def test_rotation_helpers_are_inverse():
    u = np.array([0.3, -0.4, 0.866])
    u /= np.linalg.norm(u)
    v = np.array([1.0, 2.0, -0.5])
    np.testing.assert_allclose(tt.rotateVec(u, u), [1.0, 0.0, 0.0], atol=1e-12)
    rotated = tt.rotateVec(u, v)
    np.testing.assert_allclose(np.linalg.norm(rotated), np.linalg.norm(v))
    np.testing.assert_allclose(tt.rotateVecInverse(u, rotated), v, atol=1e-12)
