"""Capture the Phase-0 golden outputs of the CURRENT (pre-consolidation) code paths.

CODE_RELEASE_SPEC.md §1.5: every module promoted in Phase 2 must reproduce these
numbers. This script deliberately calls the legacy implementations (including the
ones that live in ignored tests/ campaigns); the Phase-2 equality tests will only
read the stored files, never import tests/.

Sections (``--only`` to run a subset):
  lf        paper LF  (k10_m1 DAG1, CVAE_LF_RBF): featurization, teacher-forced
            one-step draws, and a seeded 2 000-step rollout through the
            integrator with every sampler call recorded
  eq        paper EQ  (k10 e3_s302 + Fix A): one-step draws, rollouts at g = 0.75
            and g = 0 with sampler calls recorded
  timecg    k = 1 and k = 10 coarse r on a stored fine slice, plus an end-to-end
            check that make_cg_k10.coarse reproduces bench_k10_train file 0
  fpt       core-set entry-to-arrival FPT, all implementations, synthetic + real dx
  acf       acf_tensor and blocked_connected_acf on the same dx
  metrics   thesis_sweeps/score.raw_metrics + composite_J on a frozen scratch subset
  paper     copies of the end-to-end paper outputs (Table I/II inputs) + a listing
            of the rollout directories they came from
  cond      copy of tests/thesis_sweeps/golden (conditioning builders)

Run on CPU:  CUDA_VISIBLE_DEVICES= python tests/regression/capture_goldens.py
"""
import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "tests" / "regression" / "goldens"
S5 = Path("/group/ag_cmb/scratch/maojrs/stochasticClosure/dimerGlobal/boxsize5/cvaeRuns")
K10 = S5 / "dimer_dt0005"
LF_DIR = K10 / "models_k10" / "k10_m1" / "DAG1"
EQ_DIR = K10 / "models_k10" / "e3_s302"
LF_ROLLOUT = K10 / "rollouts_k10" / "k10_DAG1_m1" / "60x10000"
BENCH_TRAIN = K10 / "bench_k10_train"
BENCH_SCORE = K10 / "bench_k10_score"
FINE_TRAIN = K10 / "bench_train_500ns"

for p in (ROOT, ROOT / "tests" / "DAG", ROOT / "tests" / "rbf_dx", ROOT / "tests" / "thesis_sweeps",
          ROOT / "tests" / "dimer_timecg", ROOT / "tests" / "dimer_dt0005", ROOT / "tests" / "benchmarkFPTs",
          ROOT / "scripts" / "thesis"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

MANIFEST = {"sections": {}}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_npz(name, **arrays):
    path = OUT / f"{name}.npz"
    np.savez_compressed(path, **arrays)
    return path


def record(section, files=(), inputs=(), **info):
    MANIFEST["sections"][section] = {
        "files": {str(Path(f).relative_to(OUT)): sha256(f) for f in files},
        "inputs": {str(p): sha256(p) for p in inputs},
        **info,
    }
    print(f"[{section}] " + ", ".join(str(Path(f).relative_to(OUT)) for f in files), flush=True)


def read_h5(path, rows=None):
    with h5py.File(path, "r") as h:
        return np.asarray(h["msmrd_data"][:rows] if rows else h["msmrd_data"][:])


# --------------------------------------------------------------------------- LF

def section_lf():
    import joblib
    import gen_rollout_rbf as G
    import deepRD.tools.analysisTools as analysisTools
    import deepRD.tools.trajectoryTools as trajectoryTools
    from deepRD.noiseSampler.cvae.datasets import build_conditioning_and_scalers
    from cvae_lf_rbf import CVAE_LF_RBF, RBF_COND_TYPE, dx_rbf

    # one-step, teacher forced, on the first 1000 transitions of bench_k10_score file 0
    raw = read_h5(BENCH_SCORE / "simMoriZwanzig_0000.h5")
    x = torch.tensor(raw[None], dtype=torch.float32)
    params = analysisTools.readParameters(str(BENCH_SCORE / "parameters"))
    r_next, c_raw, _, _ = build_conditioning_and_scalers(
        x[..., 1:4], x[..., 4:7], x[..., 8:11], system_type="dimer",
        cond_type="local_dqipipimririm", step=1, parameters=params)
    c_raw, r_next = c_raw[:1000], r_next[:1000]
    c_feat = torch.cat([dx_rbf(c_raw[:, :1]), c_raw[:, 1:]], -1)

    m = CVAE_LF_RBF(zdim=3, system_type="dimer", cond_type=RBF_COND_TYPE, hidden=(256, 256))
    st = torch.load(LF_DIR / "checkpoint.pt", map_location="cpu", weights_only=True)
    m.load_state_dict(st.get("model_state", st), strict=True)
    sc = joblib.load(LF_DIR / "scalers.pkl")
    m.eval()
    cn = torch.tensor(sc["scaler_c"].transform(c_feat.numpy()), dtype=torch.float32)
    with torch.no_grad():
        torch.manual_seed(0)
        r_norm = m.sample_torch(cn).numpy()
        p_mu, p_logv = m.prior_params(cn)
    r_phys = sc["scaler_r"].inverse_transform(r_norm)

    # rollout through the integrator, legacy driver, every sampler call recorded
    rec = {"c": [], "r": []}
    orig = G.load_model

    def recording_load_model(*a, **k):
        model = orig(*a, **k)
        inner = model.sample

        def sample(c, *aa, **kk):
            out = inner(c, *aa, **kk)
            rec["c"].append(np.array(c, dtype=np.float64))
            rec["r"].append(np.array(out, dtype=np.float64))
            return out
        model.sample = sample
        return model

    G.load_model = recording_load_model
    args = {"checkpoint": str(LF_DIR / "checkpoint.pt"), "hidden": [256, 256], "zdim": 3,
            "tfinal": 100.0, "equilibration_steps": 500, "cond": RBF_COND_TYPE}
    parameters = {"dt": G.U.DT, "Gamma": G.U.GAMMA, "KbT": G.U.KBT, "mass": G.U.MASS,
                  "boxsize": G.U.BOXSIZE, "boundaryType": G.U.BOUNDARY}
    with tempfile.TemporaryDirectory() as td:
        base = str(Path(td) / "sim_")
        G.run_parallel_sim(0, args, parameters, base)
        traj = np.asarray(trajectoryTools.loadTrajectory(base, 0))
    G.load_model = orig

    f = save_npz("lf_k10_m1", c_raw=c_raw.numpy(), r_next_true=r_next.numpy(), c_feat=c_feat.numpy(),
                 c_norm=cn.numpy(), r_norm_seed0=r_norm, r_phys_seed0=r_phys,
                 prior_mu=p_mu.numpy(), prior_logv=p_logv.numpy(),
                 rollout_traj=traj, rollout_sampler_in=np.stack(rec["c"]),
                 rollout_sampler_out=np.stack(rec["r"]))
    record("lf", [f], inputs=[LF_DIR / "checkpoint.pt", LF_DIR / "scalers.pkl",
                              BENCH_SCORE / "simMoriZwanzig_0000.h5"],
           model_dir=str(LF_DIR), one_step="first 1000 transitions, torch.manual_seed(0)",
           rollout={**args, "seed": 0, "driver": "tests/rbf_dx/gen_rollout_rbf.run_parallel_sim",
                    "parameters": parameters, "n_sampler_calls": len(rec["c"])})


# --------------------------------------------------------------------------- EQ

def section_eq():
    import deepRD.tools.analysisTools as analysisTools
    import deepRD.tools.trajectoryTools as trajectoryTools
    import deepRD.noiseSampler.e3cvae.reproduce.generate_rollout as GR
    from deepRD.noiseSampler.e3cvae.diagnostics import load_trained_model
    from deepRD.noiseSampler.e3cvae.tools import construct_dqpipimririm_tensors
    from deepRD.noiseSampler.e3cvae.reproduce.calibrate_gains import model_sample_batch

    raw = read_h5(BENCH_SCORE / "simMoriZwanzig_0000.h5")
    x = torch.tensor(raw[None], dtype=torch.float32)
    stt = construct_dqpipimririm_tensors(x[..., 1:4], x[..., 4:7], x[..., 8:11])
    flat = {k: t.reshape(-1, 3).numpy()[:1000] for k, t in stt.items()}
    _, normalizer, model, _ = load_trained_model(EQ_DIR, torch.device("cpu"))
    torch.manual_seed(0)
    r1, r2 = model_sample_batch(model, normalizer, flat, slice(0, 1000), 5.0, torch.device("cpu"),
                                1.0, 1.0, 1)

    params = analysisTools.readParameters(str(BENCH_TRAIN / "parameters"))
    rollouts = {}
    base_cls = GR.E3DimerRolloutSamplerFD
    for gain in (0.75, 0.0):
        rec = {"c": [], "r": []}

        class Recording(base_cls):
            def sample(self, conditioned_vars):
                out = super().sample(conditioned_vars)
                rec["c"].append(np.array(conditioned_vars, dtype=np.float64))
                rec["r"].append(np.array(out, dtype=np.float64))
                return out

        GR.E3DimerRolloutSamplerFD = Recording
        args = {"run_dir": str(EQ_DIR), "gains_path": str(EQ_DIR / "fd_gains.json"), "gain": gain,
                "Tr": 1.0, "Tz": 1.0, "stride": 1, "tfinal": 100.0, "equilibration_steps": 500}
        with tempfile.TemporaryDirectory() as td:
            base = str(Path(td) / "sim_")
            GR.run_sim(0, args, params, base)
            traj = np.asarray(trajectoryTools.loadTrajectory(base, 0))
        GR.E3DimerRolloutSamplerFD = base_cls
        tag = f"g{int(round(gain * 100)):03d}"
        rollouts[f"rollout_{tag}_traj"] = traj
        rollouts[f"rollout_{tag}_sampler_in"] = np.stack(rec["c"])
        rollouts[f"rollout_{tag}_sampler_out"] = np.stack(rec["r"])

    f = save_npz("eq_k10_s302", **{f"ctx_{k}": v for k, v in flat.items()},
                 r1_seed0=r1[0], r2_seed0=r2[0], **rollouts)
    record("eq", [f], inputs=[EQ_DIR / "checkpoint.pt", EQ_DIR / "config.yaml",
                              EQ_DIR / "e3_normalizer.json", EQ_DIR / "fd_gains.json",
                              BENCH_SCORE / "simMoriZwanzig_0000.h5"],
           model_dir=str(EQ_DIR), one_step="first 1000 transitions, torch.manual_seed(0), 1 draw",
           rollout={"driver": "deepRD.noiseSampler.e3cvae.reproduce.generate_rollout.run_sim",
                    "seed": 0, "tfinal": 100.0, "equilibration_steps": 500, "gains": [0.75, 0.0]})


# ----------------------------------------------------------------------- time-CG

def section_timecg():
    import deepRD.tools.analysisTools as analysisTools
    import make_cg_k10 as MK

    params = analysisTools.readParameters(str(FINE_TRAIN / "parameters"))
    src = FINE_TRAIN / "simMoriZwanzig_0000.h5"
    raw_slice = read_h5(src, rows=10002)
    out10 = MK.coarse(raw_slice, 10, params)
    out1 = MK.coarse(raw_slice, 1, params)
    f = save_npz("timecg_dimer", raw_fine_slice=raw_slice, coarse_k10=out10, coarse_k1=out1,
                 dt=np.float64(params["dt"]), Gamma=np.float64(params["Gamma"]),
                 mass=np.float64(params["mass"]))

    # end to end: the stored k10 training file is exactly coarse(fine file, 10)
    full = read_h5(src)
    mine = MK.coarse(full, 10, params)
    stored = read_h5(BENCH_TRAIN / "simMoriZwanzig_0000.h5")
    same_shape = mine.shape == stored.shape
    maxdiff = float(np.abs(mine - stored).max()) if same_shape else float("nan")
    record("timecg", [f], inputs=[src, BENCH_TRAIN / "simMoriZwanzig_0000.h5"],
           driver="tests/dimer_dt0005/make_cg_k10.coarse -> timecg_data.compute_r_cg_from_fine_dimer",
           fine_slice_rows=10002,
           end_to_end={"shape_match": same_shape, "max_abs_diff_vs_bench_k10_train_0000": maxdiff,
                       "dtype": str(stored.dtype)})


# --------------------------------------------------------------------- FPT / ACF

def real_dx(n=3, steps=40000):
    from deepRD.noiseSampler.diagnostics.rollout_diags import compute_dx_dvx, load_trajectories
    q, v, _ = load_trajectories(str(LF_ROLLOUT / "simMoriZwanzigReduced_"), n, verbose=False)
    dx, _ = compute_dx_dvx(q, v, boxsize=5.0)
    dx = np.asarray(dx.detach().cpu() if hasattr(dx, "detach") else dx)
    return dx[:, :steps].astype(np.float64)


def synthetic_dx(n=3, steps=40000, seed=0):
    """Two-state telegraph process (wells 0.5 / 1.5) plus Gaussian noise."""
    rng = np.random.default_rng(seed)
    out = np.empty((n, steps))
    for i in range(n):
        state, s = 0, np.empty(steps)
        for t in range(steps):
            if rng.random() < (0.002 if state == 0 else 0.0005):
                state = 1 - state
            s[t] = state
        out[i] = 0.5 + s + 0.12 * rng.standard_normal(steps)
    return out


def section_fpt():
    import compute_true_fpt as CTF
    import figure_utils as FU
    from deepRD.noiseSampler.diagnostics import rollout_diags as RD
    from score import segment

    lo, hi, dt = 0.5 + RD.FPT_MARGIN, 0.5 + 2 * 0.5 - RD.FPT_MARGIN, 0.05
    inputs = {"real": real_dx(), "synthetic": synthetic_dx()}
    res, agree = {}, {}
    for name, dx in inputs.items():
        for dirn in ("CO", "OC"):
            a = RD.entry_to_arrival_fpt(dx, lo, hi, dirn, dt)
            b = CTF.entry_to_arrival_fpt(dx, lo, hi, dirn, dt)
            c = FU.entry_to_arrival_fpt(dx, lo, hi, {"CO": "LR", "OC": "RL"}[dirn], dt)
            w = RD.entry_to_arrival_fpt(segment(dx, 10000), lo, hi, dirn, dt)
            res[f"{name}_{dirn}_rollout_diags"] = np.asarray(a)
            res[f"{name}_{dirn}_compute_true_fpt"] = np.asarray(b)
            res[f"{name}_{dirn}_figure_utils"] = np.asarray(c)
            res[f"{name}_{dirn}_window500ns"] = np.asarray(w)
            agree[f"{name}_{dirn}"] = {
                "n": int(np.size(a)),
                "rollout_diags==compute_true_fpt": bool(np.array_equal(a, b)),
                "rollout_diags==figure_utils": bool(np.array_equal(a, c)),
            }
    f = save_npz("fpt", **{f"dx_{k}": v for k, v in inputs.items()}, **res)
    record("fpt", [f], lo=lo, hi=hi, dt=dt, window_steps=10000, agreement=agree,
           real_source=str(LF_ROLLOUT) + " trajs 0-2, first 40000 steps")


def section_acf():
    import figure_utils as FU
    from deepRD.noiseSampler.diagnostics.rollout_diags import acf_tensor

    dx = real_dx()
    np.random.seed(0)
    a = np.asarray(acf_tensor(dx, 1400, dx.shape[0]))
    b = np.asarray(FU.blocked_connected_acf(dx, 1400, 8000))
    f = save_npz("acf", dx_real=dx, acf_tensor_lag1400=a, blocked_connected_lag1400_block8000=b)
    record("acf", [f], args={"acf_tensor": "(dx, 1400, n_traj), np.random.seed(0)",
                             "blocked_connected_acf": "(dx, 1400, 8000)"})


# ----------------------------------------------------------------------- metrics

def listing(d, pattern="*"):
    d = Path(d)
    return sorted([p.name, p.stat().st_size, int(p.stat().st_mtime)] for p in d.glob(pattern) if p.is_file())


def section_metrics():
    import score as SC
    model = SC.collect_dimer(LF_ROLLOUT, 3, 2000.0)
    bench = SC.collect_dimer(BENCH_SCORE, 100, None, prefix="simMoriZwanzig_")
    row = SC.raw_metrics("dimer", model, bench)
    row.update(SC.composite_J(row, SC.load_scales()["dimer"]))
    path = OUT / "metrics_score_frozen_subset.json"
    path.write_text(json.dumps(row, indent=1, default=float))
    lst = OUT / "metrics_inputs_listing.json"
    lst.write_text(json.dumps({"model_dir": str(LF_ROLLOUT), "model": listing(LF_ROLLOUT, "*_000[0-2].h5"),
                               "bench_dir": str(BENCH_SCORE),
                               "bench": listing(BENCH_SCORE, "simMoriZwanzig_00[0-9][0-9].h5")}, indent=0))
    record("metrics", [path, lst], inputs=[ROOT / "tests" / "thesis_sweeps" / "reference_scales.json"],
           call="score.collect_dimer(LF_ROLLOUT, 3, 2000); collect_dimer(BENCH_SCORE, 100, None); "
                "raw_metrics + composite_J(load_scales()['dimer'])", needs_scratch=True)


# -------------------------------------------------------------------- paper / cond

PAPER_OUTPUTS = [
    "tests/dimer_dt0005/compare_paper_k10.json", "tests/dimer_dt0005/compare_paper_k10.txt",
    "tests/dimer_dt0005/scores_paper_k10.jsonl", "tests/dimer_dt0005/scoreboard_paper_k10.txt",
    "tests/fd_balance/tf_onestep_k10.json", "tests/fd_balance/fd_table.txt",
    "tests/fd_balance/fd_balance_full.json",
    "dynCGpaper/figs/k10/paper_metrics_k10.txt",
    "dynCGpaper/tables/fpt_table.tex", "dynCGpaper/tables/fd_table.tex",
]


def section_paper():
    d = OUT / "paper_k10"
    d.mkdir(exist_ok=True)
    files, missing = [], []
    for rel in PAPER_OUTPUTS:
        src = ROOT / rel
        if not src.exists():
            missing.append(rel)
            continue
        dst = d / rel.replace("/", "__")
        shutil.copy2(src, dst)
        files.append(dst)
    roll = {}
    for sub in sorted((K10 / "rollouts_k10").iterdir()):
        for run in sorted(p for p in sub.iterdir() if p.is_dir()):
            roll[f"{sub.name}/{run.name}"] = listing(run, "*.h5")
    lst = d / "rollouts_k10_listing.json"
    lst.write_text(json.dumps(roll))
    files.append(lst)
    record("paper", files, missing=missing, needs_scratch=True,
           note="end-to-end reference: Phase 4 must regenerate these from the archived rollouts")


def section_cond():
    d = OUT / "conditioning"
    d.mkdir(exist_ok=True)
    files = []
    for src in sorted((ROOT / "tests" / "thesis_sweeps" / "golden").iterdir()):
        dst = d / src.name
        shutil.copy2(src, dst)
        files.append(dst)
    record("cond", files, origin="tests/thesis_sweeps/golden (2026-08-05), generator in "
                                 "tests/thesis_sweeps (golden test)")


def section_repro():
    """Do the current code + checkpoints regenerate the ARCHIVED paper rollouts?
    Sim 0 with the production settings (equilibration 10 000 steps), first 2 000
    output steps, compared with file 0 of the production run."""
    import deepRD.tools.analysisTools as analysisTools
    import deepRD.tools.trajectoryTools as trajectoryTools
    import gen_rollout_rbf as G
    import deepRD.noiseSampler.e3cvae.reproduce.generate_rollout as GR
    from cvae_lf_rbf import RBF_COND_TYPE

    out = {}
    with tempfile.TemporaryDirectory() as td:
        base = str(Path(td) / "lf_")
        G.run_parallel_sim(0, {"checkpoint": str(LF_DIR / "checkpoint.pt"), "hidden": [256, 256], "zdim": 3,
                               "tfinal": 100.0, "equilibration_steps": 10000, "cond": RBF_COND_TYPE},
                           {"dt": G.U.DT, "Gamma": G.U.GAMMA, "KbT": G.U.KBT, "mass": G.U.MASS,
                            "boxsize": G.U.BOXSIZE, "boundaryType": G.U.BOUNDARY}, base)
        out["LF k10_DAG1_m1"] = (np.asarray(trajectoryTools.loadTrajectory(base, 0)), LF_ROLLOUT)
        base = str(Path(td) / "eq_")
        params = analysisTools.readParameters(str(BENCH_TRAIN / "parameters"))
        GR.run_sim(0, {"run_dir": str(EQ_DIR), "gains_path": str(EQ_DIR / "fd_gains.json"), "gain": 0.75,
                       "Tr": 1.0, "Tz": 1.0, "stride": 1, "tfinal": 100.0, "equilibration_steps": 10000},
                   params, base)
        out["EQ k10_e3_s302_fd_g075"] = (np.asarray(trajectoryTools.loadTrajectory(base, 0)),
                                         K10 / "rollouts_k10" / "k10_e3_s302_fd_g075" / "60x10000")
    res = {}
    for name, (mine, d) in out.items():
        with h5py.File(d / "simMoriZwanzigReduced_0000.h5", "r") as h:
            arch = np.asarray(h["trajectory"][:len(mine)])
        n = min(len(mine), len(arch))
        diff = np.abs(mine[:n] - arch[:n])
        first = int(np.argmax(diff.max(axis=1) > 0)) if diff.max() > 0 else None
        res[name] = {"rows_compared": n, "max_abs_diff": float(diff.max()),
                     "first_differing_row": first, "bitwise_equal": bool(diff.max() == 0)}
        print(f"[repro] {name}: {res[name]}", flush=True)
    MANIFEST["sections"]["repro"] = {"files": {}, "inputs": {}, "archived_rollout_regeneration": res}


SECTIONS = {"lf": section_lf, "eq": section_eq, "timecg": section_timecg, "fpt": section_fpt,
            "acf": section_acf, "metrics": section_metrics, "paper": section_paper, "cond": section_cond,
            "repro": section_repro}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=sorted(SECTIONS), default=list(SECTIONS))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    man_path = OUT / "manifest.json"
    if man_path.exists():
        MANIFEST["sections"].update(json.loads(man_path.read_text()).get("sections", {}))
    for name in a.only:
        SECTIONS[name]()
    git = lambda *c: subprocess.run(["git", *c], cwd=ROOT, capture_output=True, text=True).stdout
    MANIFEST.update({
        "captured": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_head": git("rev-parse", "HEAD").strip(),
        "uncommitted_tracked_diff_sha256": hashlib.sha256(git("diff", "HEAD").encode()).hexdigest(),
        "uncommitted_tracked_files": git("diff", "HEAD", "--name-only").split(),
        "python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
        "cuda_visible": os.environ.get("CUDA_VISIBLE_DEVICES"),
    })
    man_path.write_text(json.dumps(MANIFEST, indent=1))
    print(f"manifest -> {man_path}")


if __name__ == "__main__":
    main()
