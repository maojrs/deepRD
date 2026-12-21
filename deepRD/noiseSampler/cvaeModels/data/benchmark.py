"""
Training and scoring sets cut from a long-trajectory MD benchmark, and the uncut
first-passage-time reference.

For the paper (dimer, MD at dt = 0.005 ns, files of 2500 ns, equilibrated 25 ns):

* ``cut_train_pieces``: source files 0-199; drop the first 100 ns of each and cut the
  rest into consecutive 500 ns pieces (4 per file, 800 pieces), i.e. the same physical
  length as the dt = 0.05 benchmark files. tau_dx ~ 11 ns and <T_OC> ~ 80 ns are far
  below 500 ns, so the pieces are nearly independent.
* ``cut_score_windows``: the next 417 files (200-616), disjoint from training; after the
  same 100 ns trim, six consecutive 400 ns windows per file, each decimated by 10 onto
  the 0.05 ns grid (2500 windows).
* ``uncut_fpt_reference``: core-set entry-to-arrival FPTs (margin 0.3) on the full
  post-trim length (2400 ns) of the scoring files, sampled every 10th step, so passages
  longer than a 400 ns window are kept.

Outputs keep the benchmark layout (``simMoriZwanzig_{j:04d}.h5`` with ``msmrd_data``,
plus ``parameters`` and ``source_files.json`` mapping each output to its source file and
start time). Promoted from ``tests/dimer_dt0005/{make_train_bench,make_score_bench,
fpt_uncut_bench}.py`` (2026-12-08); the file selection by "older than 15 min" there
was only needed while the MD was still being generated.
"""
import json
import multiprocessing as mp
from pathlib import Path

import h5py
import numpy as np

import deepRD.tools.analysisTools as analysisTools
from deepRD.noiseSampler.cvaeModels.diagnostics.rollout_diags import entry_to_arrival_fpt

BOXSIZE = 5.0
DIMER_X0, DIMER_RAD, FPT_MARGIN = 0.5, 0.5, 0.3


def source_files(src, first, stop):
    """Benchmark files with index in [first, stop), sorted by index."""
    files = sorted(Path(src).glob("simMoriZwanzig_*.h5"), key=lambda f: int(f.stem.split("_")[-1]))
    files = [f for f in files if first <= int(f.stem.split("_")[-1]) < stop]
    if len(files) != stop - first:
        raise FileNotFoundError(f"expected {stop - first} files with index in [{first}, {stop}) "
                                f"under {src}, found {len(files)}")
    return files


def cut_train_pieces(src, out, files, trim_ns=100.0, win_ns=500.0):
    """Cut each file after ``trim_ns`` into consecutive ``win_ns`` pieces (full time resolution)."""
    src, out = Path(src), Path(out)
    p = analysisTools.readParameters(str(src / "parameters"))
    dt = float(p["dt"])
    s0, n = int(round(trim_ns / dt)), int(round(win_ns / dt))
    out.mkdir(parents=True, exist_ok=True)
    mapping, j = {}, 0
    total = int(p["timesteps"])
    for f in files:
        starts = range(s0, total - n + 1, n)
        todo = [(j + i, st) for i, st in enumerate(starts)
                if not (out / f"simMoriZwanzig_{j + i:04d}.h5").exists()]
        if todo:
            with h5py.File(f, "r") as h:
                d = h["msmrd_data"]
                assert d.shape[0] == 2 * total, (f, d.shape)
                for jj, st in todo:
                    dst = out / f"simMoriZwanzig_{jj:04d}.h5"
                    tmp = dst.with_suffix(".tmp")
                    with h5py.File(tmp, "w") as g:
                        g.create_dataset("msmrd_data", data=d[2 * st: 2 * (st + n)])
                    tmp.rename(dst)
        for i, st in enumerate(starts):
            mapping[j + i] = [Path(f).name, round(st * dt, 6)]
        j += len(starts)
    newp = dict(p)
    newp.update(numFiles=j, sourceFiles=len(files), timesteps=n, trimNs=trim_ns, sourceDir=str(src))
    analysisTools.writeParameters(str(out / "parameters"), newp)
    (out / "source_files.json").write_text(json.dumps(mapping, indent=0))
    print(f"wrote {j} pieces of {win_ns:g} ns from {len(files)} files (trim {trim_ns:g} ns) -> {out}")
    return newp


def cut_score_windows(src, out, files, n_windows=2500, trim_ns=100.0, win_ns=400.0, dec=10):
    """Consecutive ``win_ns`` windows after ``trim_ns``, every ``dec``-th step, first ``n_windows``."""
    src, out = Path(src), Path(out)
    p = analysisTools.readParameters(str(src / "parameters"))
    dt, total = float(p["dt"]), int(p["timesteps"])
    s0, n = int(round(trim_ns / dt)), int(round(win_ns / dt))
    starts = list(range(s0, total - n + 1, n))
    need = -(-n_windows // len(starts))
    assert len(files) >= need, (len(files), need)
    files = files[:need]
    out.mkdir(parents=True, exist_ok=True)
    mapping, j = {}, 0
    for f in files:
        with h5py.File(f, "r") as h:
            d = h["msmrd_data"]
            assert d.shape[0] == 2 * total, (f, d.shape)
            block = d[2 * s0: 2 * (starts[-1] + n)]
        block = block.reshape(-1, 2, block.shape[-1])          # (T, particle, 11)
        for st in starts:
            if j >= n_windows:
                break
            w = block[st - s0: st - s0 + n: dec].reshape(-1, block.shape[-1])
            dst = out / f"simMoriZwanzig_{j:04d}.h5"
            if not dst.exists():
                tmp = dst.with_suffix(".tmp")
                with h5py.File(tmp, "w") as g:
                    g.create_dataset("msmrd_data", data=w)
                tmp.rename(dst)
            mapping[j] = [Path(f).name, round(st * dt, 6)]
            j += 1
    newp = dict(p)
    newp.update(numFiles=j, stride=dec, timesteps=n // dec, trimNs=trim_ns, windowNs=win_ns,
                sourceDir=str(src), sourceFiles=len(files))
    analysisTools.writeParameters(str(out / "parameters"), newp)
    (out / "source_files.json").write_text(json.dumps(mapping, indent=0))
    print(f"wrote {j} windows of {win_ns:g} ns (decimated x{dec}) from {len(files)} files -> {out}")
    return newp


def _dx_uncut(path, s0, total, dec):
    with h5py.File(path, "r") as h:
        d = h["msmrd_data"]
        assert d.shape[0] == 2 * total, (path, d.shape)
        blk = d[2 * s0:]
    blk = blk.reshape(-1, 2, blk.shape[-1])[::dec]
    rel = blk[:, 1, 1:4] - blk[:, 0, 1:4]
    rel -= BOXSIZE * np.round(rel / BOXSIZE)
    return np.linalg.norm(rel, axis=-1).astype(np.float64)


def uncut_fpt_reference(src, out, files, trim_ns=100.0, dec=10, workers=6, margin=FPT_MARGIN):
    """Core-set entry-to-arrival FPTs (CO, OC) on the full post-trim length of each file.

    Writes ``dx_uncut.npy`` and ``simMoriZwanzigFPTs_{CO,OC}_box5_nsims{N}.xyz``.
    """
    src, out = Path(src), Path(out)
    p = analysisTools.readParameters(str(src / "parameters"))
    dt, total = float(p["dt"]), int(p["timesteps"])
    s0 = int(round(trim_ns / dt))
    with mp.Pool(workers) as pool:
        dx = np.stack(pool.starmap(_dx_uncut, [(Path(f), s0, total, dec) for f in files]))
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "dx_uncut.npy", dx.astype(np.float32))
    dt_out = dt * dec
    lo, hi = DIMER_X0 + margin, DIMER_X0 + 2 * DIMER_RAD - margin
    print(f"{dx.shape[0]} files x {dx.shape[1]} frames ({dx.shape[1] * dt_out:g} ns each, dt_out {dt_out})")
    for d in ("CO", "OC"):
        f = np.asarray(entry_to_arrival_fpt(dx, lo, hi, d, dt_out))
        np.savetxt(out / f"simMoriZwanzigFPTs_{d}_box5_nsims{len(f)}.xyz", f)
        print(f"{d}: n={len(f)} mean={f.mean():.2f} median={np.median(f):.2f} max={f.max():.0f}")
    analysisTools.writeParameters(str(out / "parameters"), {
        "method": "core-set entry-to-arrival, uncut (full post-trim file)", "margin": margin,
        "sourceDir": str(src), "nFiles": len(files), "trimNs": trim_ns, "lengthNs": dx.shape[1] * dt_out,
        "dt": dt_out, "boxsize": BOXSIZE})
    return dx
