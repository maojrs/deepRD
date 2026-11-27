"""
Shared fixtures for the deepRD basic-functionality suite.

Everything here is CPU-only, deterministic and self-contained: no cluster
scratch, no GPU, no campaign modules from other tests/ sub-directories. The
only optional input is the ignored ``locked_models/`` tree, used by the
``locked`` tier and skipped when it is missing.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # keep every test on CPU

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

LOCKED = REPO_ROOT / "locked_models"
LF_PAPER_DIR = LOCKED / "dimer" / "cvae_lf_dag1_fixm"
E3_PAPER_DIR = LOCKED / "dimer" / "e3_ens_e3_s302_fd_g045"

# Dimer geometry shared by every dimer benchmark/CVAE/E3 script.
BOXSIZE = 5.0
X0 = 0.5    # closed-state separation
RAD = 0.5   # half the distance between minima; open state at 1.5
SCALE = 2
# Benchmark integrator parameters (dimer/boxsize5/benchmark/parameters).
DT, GAMMA, KBT, MASS = 0.05, 0.3, 1.0, 54.0


@pytest.fixture(autouse=True)
def _seed_everything():
    np.random.seed(1234)
    torch.manual_seed(1234)
    torch.set_num_threads(1)
    yield


@pytest.fixture
def dimer_traj():
    """Synthetic interleaved dimer trajectories [n_traj, 2*T, 3] (q, v, r).

    Bead 2 sits ~1 bond length from bead 1 with a random orientation, some
    pairs straddle the periodic boundary, and v/r are small random vectors.
    """
    g = torch.Generator().manual_seed(7)
    n_traj, T = 3, 12
    q1 = torch.rand(n_traj, T, 3, generator=g) * BOXSIZE - BOXSIZE / 2
    d = torch.randn(n_traj, T, 3, generator=g)
    d = d / d.norm(dim=-1, keepdim=True) * (0.5 + torch.rand(n_traj, T, 1, generator=g))
    q2 = q1 + d
    q2 = q2 - BOXSIZE * torch.round(q2 / BOXSIZE)  # wrap into the box
    v1, v2 = 0.1 * torch.randn(2, n_traj, T, 3, generator=g)
    r1, r2 = 0.01 * torch.randn(2, n_traj, T, 3, generator=g)

    def interleave(a, b):
        return torch.stack([a, b], dim=2).reshape(n_traj, 2 * T, 3)

    return interleave(q1, q2), interleave(v1, v2), interleave(r1, r2)


class IdentityScaler:
    """Stand-in for sklearn StandardScaler with an identity transform."""

    def transform(self, x):
        return np.asarray(x)

    def inverse_transform(self, x):
        return np.asarray(x)


@pytest.fixture
def identity_scaler():
    return IdentityScaler()


def require(path: Path):
    if not path.exists():
        pytest.skip(f"missing optional artifact: {path.relative_to(REPO_ROOT)}")
