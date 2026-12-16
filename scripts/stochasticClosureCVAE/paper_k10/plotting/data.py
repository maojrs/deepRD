"""Rollout and benchmark arrays for the paper figures, from the archived data under $DEEPRD_DATA.

Estimators (as for the paper): marginals over all frames; global-mean connected ACF on
matched 400 ns blocks; FPT core-set entry-to-arrival (margin 0.3), model rollouts cut into
2400 ns segments vs the uncut 417 x 2400 ns benchmark reference.
"""
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[4]
if str(_REPO) not in sys.path:      # run from a checkout without `pip install -e .`
    sys.path.insert(0, str(_REPO))

import numpy as np

from deepRD.noiseSampler.cvaeModels.diagnostics.acf import blocked_connected_acf
from deepRD.noiseSampler.cvaeModels.diagnostics.compare import DIMER_HI, DIMER_LO, dimer_series, segment
from deepRD.noiseSampler.cvaeModels.diagnostics.rollout_diags import entry_to_arrival_fpt, load_trajectories

import style as S


def bench_dir():
    return S.data_root() / "bench_k10_score"


def rollout_dir(name, run="60x10000"):
    d = S.data_root() / "rollouts_k10" / name / run
    if not (d / "DONE").exists():
        raise FileNotFoundError(f"rollout {d} is missing or unfinished (no DONE)")
    return d


def series(directory, benchmark=False):
    """(dx, dvx) as (n_traj, T) float32 on the 0.05 ns grid."""
    pos, vel, dt = dimer_series(directory, prefix="simMoriZwanzig_" if benchmark else "simMoriZwanzigReduced_")
    assert abs(dt - S.DT) < 1e-12, (directory, dt)
    return pos, vel


def marginals_and_acf(pos, vel):
    return {"dx": pos.ravel(), "dvx": vel.ravel(),
            "acf_dx": blocked_connected_acf(pos, S.LAG_STEPS, S.BLOCK),
            "acf_dvx": blocked_connected_acf(vel, S.LAG_STEPS, S.BLOCK)}


def model_fpt(pos, directions=("CO", "OC")):
    seg = segment(pos, int(round(2400 / S.DT)))
    return {t: np.asarray(entry_to_arrival_fpt(seg, DIMER_LO, DIMER_HI, t, S.DT)) for t in directions}


def reference_fpt(directions=("CO", "OC")):
    ref = S.data_root() / "benchmarkFPTreference_0005_uncut"
    return {t: np.loadtxt(next(ref.glob(f"*_{t}_*.xyz"))) for t in directions}


def condmean_curve(directory, n, prefix="simMoriZwanzigReduced_"):
    q, _v, r = load_trajectories(str(directory / prefix), n, max_scan=2500, verbose=False)
    return S.conditional_curve(q, r)
