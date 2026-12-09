"""
Connected autocorrelation functions on matched blocks (the dimer estimator since
2026-11-21).

``blocked_connected_acf`` cuts (trajectories, time) series into blocks of the benchmark
file length on both sides and subtracts ONE global mean. The earlier estimator
(``rollout_diags.acf_tensor``) subtracted each series' own mean, which on 400-500 ns
benchmark files removes part of the slow well-occupancy fluctuation (tau_int(dx) 10.4
instead of 12.5 ns, spurious anticorrelation beyond 40 ns) while 10 000 ns rollouts are
barely affected. Promoted unchanged from ``scripts/thesis/figure_utils.py``.
"""
import numpy as np


def connected_acf(blocks: np.ndarray, max_lag: int) -> np.ndarray:
    """Globally centered, unbiased connected ACF averaged over scalar blocks."""
    x = np.asarray(blocks, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"connected_acf expects (blocks,time), got {x.shape}")
    if max_lag < 1 or max_lag > x.shape[1]:
        raise ValueError("invalid max_lag")
    mean = float(x.mean())
    acc = np.zeros(max_lag, dtype=np.float64)
    for row in x:
        y = row - mean
        n = len(y)
        f = np.fft.rfft(y, n=2 * n)
        corr = np.fft.irfft(f * np.conjugate(f), n=2 * n)[:max_lag]
        corr /= np.arange(n, n - max_lag, -1)
        acc += corr
    if not np.isfinite(acc[0]) or acc[0] <= 0:
        raise ValueError("ACF has non-positive variance")
    return acc / acc[0]


def blocked_connected_acf(series: np.ndarray, max_lag: int, block_steps: int) -> np.ndarray:
    """Global-mean connected ACF of (trajectories, time) cut into blocks of ``block_steps``."""
    x = np.asarray(series, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"blocked_connected_acf expects (trajectories,time), got {x.shape}")
    n_blocks = x.shape[1] // block_steps
    if n_blocks >= 1:
        x = x[:, : n_blocks * block_steps].reshape(-1, block_steps)
    return connected_acf(x, max_lag)
