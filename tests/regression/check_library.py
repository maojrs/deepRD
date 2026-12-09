"""
Promotion checks: the library code that replaced the legacy paper path gives the same
numbers.

    CUDA_VISIBLE_DEVICES= python tests/regression/check_library.py [--only lf timecg data acf friction train dagger raw]

Sections and what they compare (all exact / bitwise unless noted):

  lf        deepRD.noiseSampler.cvae.{rbf,lf_rollout} vs goldens/lf_k10_m1.npz: features,
            scaled input, prior, seeded draws, and a seeded rollout with every sampler call
  timecg    deepRD.noiseSampler.data.timecg.coarse_rows vs goldens/timecg_dimer.npz, and
            coarse-graining fine piece 0 vs the stored bench_k10_train file 0
  data      deepRD.noiseSampler.data.benchmark vs the stored k10 datasets: training pieces
            from source files 100-101, scoring windows from files 200-201, uncut dx of files
            200-202, and the uncut FPT reference recomputed from the stored dx. (Raw files
            0-99 were replaced and files 500-616 removed after the k10 sets were cut, so
            those parts of the stored sets cannot be re-cut from the raw directory.)
  acf       diagnostics.acf.blocked_connected_acf vs goldens/acf.npz (the figure_utils copy)
  friction  corrections.friction.calibrate_lf vs the stored lf_gain_k10/k10_m1/fd_gains.json
  train     cvae.lf_recipe.train_std vs the legacy chain (train_k10 -> train_rbf) on 8
            trajectories x 1 epoch: weights, scalers
  dagger    cvae.lf_recipe.dagger_iteration vs the legacy chain (dagger_iter1_rbf ->
            dagger_iter) from that model: 3 rollouts x 50 steps, 1 epoch
  raw       the same for the raw-conditioning comparison models: scalar Δx (STD and DAG1,
            legacy train_ablation + dagger_iter.run_iteration) and the local_dqipi ladder arm

`lf`, `timecg`, `data` and `friction` need the scratch checkpoints and datasets.
`train` and `dagger` also import the legacy campaigns under tests/ (local only), each
side in its own subprocess so torch thread settings cannot leak between them.
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
GOLD = HERE / "goldens"
S = Path("/group/ag_cmb/scratch/maojrs/stochasticClosure/dimerGlobal/boxsize5/cvaeRuns/dimer_dt0005")
SRC = Path("/group/ag_cmb/scratch/maojrs/stochasticClosure/dimer/boxsize5/benchmark_005_dt")
LF_DIR = S / "models_k10" / "k10_m1" / "DAG1"
PY = sys.executable
FAILED = []


def report(name, ok, detail=""):
    print(f"[{name}] {'IDENTICAL' if ok else 'MISMATCH'} {detail}", flush=True)
    if not ok:
        FAILED.append(name)


def same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and np.array_equal(a, b, equal_nan=a.dtype.kind == "f")


def read_h5(path, rows=None):
    with h5py.File(path, "r") as h:
        d = h["msmrd_data"]
        return np.asarray(d[:rows] if rows else d[:])


# --------------------------------------------------------------------------- lf

def section_lf():
    import joblib
    import deepRD.tools.analysisTools as analysisTools
    import deepRD.tools.trajectoryTools as trajectoryTools
    from deepRD.noiseSampler.cvae.datasets import build_conditioning_and_scalers
    from deepRD.noiseSampler.cvae import lf_rollout
    from deepRD.noiseSampler.cvae.rbf import CVAE_LF_RBF, RBF_COND_TYPE, featurize

    g = np.load(GOLD / "lf_k10_m1.npz")
    raw = read_h5(S / "bench_k10_score" / "simMoriZwanzig_0000.h5")
    x = torch.tensor(raw[None], dtype=torch.float32)
    params = analysisTools.readParameters(str(S / "bench_k10_score" / "parameters"))
    _, c_raw, _, _ = build_conditioning_and_scalers(
        x[..., 1:4], x[..., 4:7], x[..., 8:11], system_type="dimer", cond_type="local_dqipipimririm",
        step=1, parameters=params)
    c_feat = featurize(c_raw[:1000])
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
    report("lf one-step", all([same(c_feat, g["c_feat"]), same(cn, g["c_norm"]), same(r_norm, g["r_norm_seed0"]),
                               same(p_mu, g["prior_mu"]), same(p_logv, g["prior_logv"])]))

    rec = {"c": [], "r": []}
    orig = lf_rollout.make_sampler

    def recording(*a, **k):
        model = orig(*a, **k)
        inner = model.sample

        def sample(c, *aa, **kk):
            out = inner(c, *aa, **kk)
            rec["c"].append(np.array(c, dtype=np.float64))
            rec["r"].append(np.array(out, dtype=np.float64))
            return out
        model.sample = sample
        return model

    lf_rollout.make_sampler = recording
    parameters = lf_rollout.physical_parameters(S / "bench_k10_train")
    with tempfile.TemporaryDirectory() as td:
        base = str(Path(td) / "sim_")
        lf_rollout.run_sim(0, str(LF_DIR / "checkpoint.pt"), parameters, base, tfinal=100.0,
                           equilibration_steps=500)
        traj = np.asarray(trajectoryTools.loadTrajectory(base, 0))
    lf_rollout.make_sampler = orig
    report("lf rollout", same(traj, g["rollout_traj"]) and same(np.stack(rec["c"]), g["rollout_sampler_in"])
           and same(np.stack(rec["r"]), g["rollout_sampler_out"]), f"({len(rec['c'])} sampler calls)")


# ----------------------------------------------------------------------- timecg

def section_timecg():
    import deepRD.tools.analysisTools as analysisTools
    from deepRD.noiseSampler.data.timecg import coarse_rows

    g = np.load(GOLD / "timecg_dimer.npz")
    params = analysisTools.readParameters(str(S / "bench_train_500ns" / "parameters"))
    report("timecg slice", same(coarse_rows(g["raw_fine_slice"], 10, params), g["coarse_k10"])
           and same(coarse_rows(g["raw_fine_slice"], 1, params), g["coarse_k1"]))
    full = read_h5(S / "bench_train_500ns" / "simMoriZwanzig_0000.h5")
    report("timecg file 0", same(coarse_rows(full, 10, params), read_h5(S / "bench_k10_train" / "simMoriZwanzig_0000.h5")))


# ------------------------------------------------------------------------- data

def section_data():
    from deepRD.noiseSampler.data import benchmark as B
    from deepRD.noiseSampler.diagnostics.rollout_diags import entry_to_arrival_fpt

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        # raw files 0-99 were replaced after the pieces were cut (2026-11-17); 100-199 are unchanged
        B.cut_train_pieces(SRC, td / "train", B.source_files(SRC, 100, 102))
        ok = all(same(read_h5(td / "train" / f"simMoriZwanzig_{j:04d}.h5"),
                      read_h5(S / "bench_train_500ns" / f"simMoriZwanzig_{400 + j:04d}.h5")) for j in range(8))
        m_new = json.loads((td / "train" / "source_files.json").read_text())
        m_old = json.loads((S / "bench_train_500ns" / "source_files.json").read_text())
        report("data train pieces", ok and all(m_new[k] == m_old[str(400 + int(k))] for k in m_new),
               "(source files 100-101 -> pieces 400-407)")

        B.cut_score_windows(SRC, td / "score", B.source_files(SRC, 200, 202), n_windows=12)
        ok = all(same(read_h5(td / "score" / f"simMoriZwanzig_{j:04d}.h5"),
                      read_h5(S / "bench_score_dec10_400ns" / f"simMoriZwanzig_{j:04d}.h5")) for j in range(12))
        report("data score windows", ok, "(12 windows)")

        files = B.source_files(SRC, 200, 203)
        dx_new = B.uncut_fpt_reference(SRC, td / "fpt", files, workers=3)
        dx_old = np.load(S / "benchmarkFPTreference_0005_uncut" / "dx_uncut.npy")[:3]
        report("data uncut dx", same(dx_new.astype(np.float32), dx_old), "(files 200-202)")
    dx_all = np.load(S / "benchmarkFPTreference_0005_uncut" / "dx_uncut.npy").astype(np.float64)
    ok = True
    for d in ("CO", "OC"):
        ref = np.loadtxt(next((S / "benchmarkFPTreference_0005_uncut").glob(f"*_{d}_*.xyz")))
        ok &= same(np.asarray(entry_to_arrival_fpt(dx_all, B.DIMER_X0 + B.FPT_MARGIN,
                                                   B.DIMER_X0 + 2 * B.DIMER_RAD - B.FPT_MARGIN, d, 0.05)), ref)
    report("data uncut FPT reference", ok, "(from the stored dx, all 417 files)")


# -------------------------------------------------------------------------- acf

def section_acf():
    from deepRD.noiseSampler.diagnostics.acf import blocked_connected_acf
    g = np.load(GOLD / "acf.npz")
    report("acf blocked_connected_acf", same(blocked_connected_acf(g["dx_real"], 1400, 8000),
                                             g["blocked_connected_lag1400_block8000"]))


# --------------------------------------------------------------------- friction

def section_friction():
    from deepRD.noiseSampler.corrections.friction import calibrate_lf
    torch.set_num_threads(4)
    new = calibrate_lf(LF_DIR, S / "bench_k10_score")
    old = json.loads((S / "lf_gain_k10" / "k10_m1" / "fd_gains.json").read_text())
    keys = [k for k in old if k.startswith(("gamma_", "b_", "friction_ratio_"))]
    report("friction calibrate_lf", all(new[k] == old[k] for k in keys), f"({len(keys)} numbers)")


# ---------------------------------------------------------------- train / dagger

# beta warm-up shortened to 1 epoch: train_cvae saves a checkpoint only after the warm-up
SMALL = {"n_datasets": 8, "epochs": 2, "beta_warmup_epochs": 1, "dagger_rollouts": 3, "dagger_steps": 50,
         "dagger_epochs": 1}
SEED, SEED_BASE = 20260617, 910000


def worker_legacy_train(out):
    for p in ("tests/DAG", "tests/rbf_dx", "tests/dimer_tcg_ladder", "tests/dimer_dt0005"):
        sys.path.insert(0, str(ROOT / p))
    import train_k10 as TK
    import train_rbf
    TK.repoint()
    train_rbf.N_DATASETS = SMALL["n_datasets"]
    cfg0 = train_rbf.rbf_config

    def cfg(output_dir):
        c = cfg0(output_dir)
        c.training.epochs = SMALL["epochs"]
        c.training.beta_warmup_epochs = SMALL["beta_warmup_epochs"]
        return c
    train_rbf.rbf_config = cfg
    train_rbf.SEED = SEED
    train_rbf.train(out)


def worker_library_train(out):
    from deepRD.noiseSampler.cvae.lf_recipe import LFRecipe, train_std
    train_std(LFRecipe(bench_dir=str(S / "bench_k10_train"), seed=SEED, dagger_seed_base=SEED_BASE, **SMALL), out)


def worker_legacy_dagger(base, out, work):
    """dagger_iter1_rbf.main with the small settings (main() itself fixes 20 fine-tune epochs)."""
    for p in ("tests/DAG", "tests/rbf_dx", "tests/dimer_tcg_ladder", "tests/dimer_dt0005"):
        sys.path.insert(0, str(ROOT / p))
    from sklearn.preprocessing import StandardScaler
    import train_k10 as TK
    import dagger_iter
    import dagger_iter1_rbf as D
    TK.repoint()
    D.BASE_DIR, D.OUTPUT_DIR, D.WORK_DIR = Path(base), Path(out), Path(work)
    D.SEED, D.SEED_BASE, D.N_DATASETS = SEED, SEED_BASE, SMALL["n_datasets"]
    dagger_iter.M_ROLLOUTS, dagger_iter.T_STEPS = SMALL["dagger_rollouts"], SMALL["dagger_steps"]
    D.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    c_orig, r_orig = D.prep_flat_reference()
    model = D.load_rbf_model(D.BASE_DIR / "checkpoint.pt").to(D.U.device())
    arrays, _ = D.phase2_collect(model, D.WORK_DIR, seed_base=D.SEED_BASE)
    c_query, _ = D.build_c_and_target(arrays)
    matched_r, _ = D.phase3_oracle_label(c_query, c_orig, r_orig, StandardScaler().fit(c_orig))
    np.save(D.WORK_DIR / "aug_c_phys.npy", c_query.numpy())
    np.save(D.WORK_DIR / "aug_r_phys.npy", matched_r)
    D.finetune_rbf(matched_r, c_query.numpy(), c_orig, r_orig, D.OUTPUT_DIR, n_epochs=SMALL["dagger_epochs"])


def worker_library_dagger(base, out, work):
    from deepRD.noiseSampler.cvae.lf_recipe import LFRecipe, dagger_iteration
    dagger_iteration(LFRecipe(bench_dir=str(S / "bench_k10_train"), seed=SEED, dagger_seed_base=SEED_BASE,
                              **SMALL), base, out, work)


def _run_worker(name, *args):
    res = subprocess.run([PY, __file__, "--worker", name, *map(str, args)], cwd=ROOT,
                         capture_output=True, text=True, env={"CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin",
                                                              "MPLBACKEND": "Agg", "HOME": str(Path.home())})
    if res.returncode != 0:
        print(res.stdout[-3000:], res.stderr[-3000:])
        raise RuntimeError(f"worker {name} failed")


def _compare_models(a, b):
    import joblib
    sa = torch.load(Path(a) / "checkpoint.pt", map_location="cpu", weights_only=True)
    sb = torch.load(Path(b) / "checkpoint.pt", map_location="cpu", weights_only=True)
    sa, sb = sa.get("model_state", sa), sb.get("model_state", sb)
    ok = sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)
    ca, cb = joblib.load(Path(a) / "scalers.pkl"), joblib.load(Path(b) / "scalers.pkl")
    for k in ("scaler_r", "scaler_c"):
        ok &= same(ca[k].mean_, cb[k].mean_) and same(ca[k].scale_, cb[k].scale_)
    return ok


def section_train_dagger(do_dagger=True):
    tmp = Path(tempfile.mkdtemp(prefix="check_lf_", dir=S / "tmp_checks" if (S / "tmp_checks").exists() else None))
    _run_worker("legacy_train", tmp / "legacy" / "STD")
    _run_worker("library_train", tmp / "library" / "STD")
    report("train STD", _compare_models(tmp / "legacy" / "STD", tmp / "library" / "STD"),
           f"({SMALL['n_datasets']} trajectories x {SMALL['epochs']} epoch)")
    if do_dagger:
        _run_worker("legacy_dagger", tmp / "legacy" / "STD", tmp / "legacy" / "DAG1", tmp / "legacy" / "work")
        _run_worker("library_dagger", tmp / "legacy" / "STD", tmp / "library" / "DAG1", tmp / "library" / "work")
        ok = _compare_models(tmp / "legacy" / "DAG1", tmp / "library" / "DAG1")
        for f in ("aug_c_phys.npy", "aug_r_phys.npy", "c_flat.npy", "r_next_flat.npy"):
            ok &= same(np.load(tmp / "legacy" / "work" / f), np.load(tmp / "library" / "work" / f))
        report("dagger DAG1", ok, f"({SMALL['dagger_rollouts']} x {SMALL['dagger_steps']} steps, "
               f"{SMALL['dagger_epochs']} epoch; labels and aggregated data too)")
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)


def _legacy_variants():
    for p in ("tests/DAG", "tests/cond_ablation", "tests/dimer_dt0005"):
        sys.path.insert(0, str(ROOT / p))
    import train_k10_variants as TV
    import train_ablation as A
    n = TV.repoint()
    A.DATA_DIR, A.TOTAL_TRAJS, A.N_DATASETS = str(TV.BENCH) + "/", n, SMALL["n_datasets"]
    cfg0 = A.ablation_config

    def cfg(*a, **k):
        c = cfg0(*a, **k)
        c.training.epochs = SMALL["epochs"]
        c.training.beta_warmup_epochs = SMALL["beta_warmup_epochs"]
        return c
    A.ablation_config = cfg
    return A


def worker_legacy_train_raw(cond, out):
    """tests/cond_ablation/train_ablation as train_k10_variants calls it (seed 20260616)."""
    import shutil
    A = _legacy_variants()
    A.SCRATCH_CACHE_ROOT = Path(out).parent / "_train_cache"
    A.train_ablation(cond, "CVAE_LF", out, seed=20260616)
    for f in ("r_next_flat.npy", "c_flat.npy"):   # as train_k10_variants does for the DAgger base
        shutil.copy(A.SCRATCH_CACHE_ROOT / cond / f, Path(out) / f)


def worker_library_train_raw(cond, out):
    from deepRD.noiseSampler.cvae.lf_recipe import LFRecipe, train_std
    train_std(LFRecipe(bench_dir=str(S / "bench_k10_train"), seed=20260616, cond_type=cond, **SMALL), out)


def worker_legacy_dagger_raw(base, out, work):
    _legacy_variants()
    import dagger_iter as D
    D.M_ROLLOUTS, D.T_STEPS, D.N_DAGGER_EPOCHS = SMALL["dagger_rollouts"], SMALL["dagger_steps"], SMALL["dagger_epochs"]
    D.run_iteration(Path(base), Path(out), "iter1", seed_base=900000)
    Path(work).mkdir(parents=True, exist_ok=True)
    for f in ("aug_c_phys.npy", "aug_r_phys.npy", "c_flat.npy", "r_next_flat.npy"):
        (Path(out) / f).rename(Path(work) / f)


def worker_library_dagger_raw(base, out, work):
    from deepRD.noiseSampler.cvae.lf_recipe import LFRecipe, dagger_iteration
    dagger_iteration(LFRecipe(bench_dir=str(S / "bench_k10_train"), seed=20260616, dagger_seed_base=900000,
                              cond_type="local_dqipipimririm", **SMALL), base, out, work)


def section_raw():
    """Scalar-Δx model (STD + DAG1) and one conditioning-ladder arm (local_dqipi, STD)."""
    import shutil
    tmp = Path(tempfile.mkdtemp(prefix="check_raw_"))
    for cond in ("local_dqipipimririm", "local_dqipi"):
        _run_worker("legacy_train_raw", cond, tmp / "legacy" / cond / "STD")
        _run_worker("library_train_raw", cond, tmp / "library" / cond / "STD")
        report(f"raw train {cond}", _compare_models(tmp / "legacy" / cond / "STD", tmp / "library" / cond / "STD"))
    c = "local_dqipipimririm"
    _run_worker("legacy_dagger_raw", tmp / "legacy" / c / "STD", tmp / "legacy" / c / "DAG1", tmp / "legacy" / "work")
    _run_worker("library_dagger_raw", tmp / "legacy" / c / "STD", tmp / "library" / c / "DAG1", tmp / "library" / "work")
    ok = _compare_models(tmp / "legacy" / c / "DAG1", tmp / "library" / c / "DAG1")
    for f in ("aug_c_phys.npy", "aug_r_phys.npy", "c_flat.npy", "r_next_flat.npy"):
        ok &= same(np.load(tmp / "legacy" / "work" / f), np.load(tmp / "library" / "work" / f))
    report("raw dagger scalar DAG1", ok)
    shutil.rmtree(tmp, ignore_errors=True)


WORKERS = {"legacy_train": worker_legacy_train, "library_train": worker_library_train,
           "legacy_dagger": worker_legacy_dagger, "library_dagger": worker_library_dagger,
           "legacy_train_raw": worker_legacy_train_raw, "library_train_raw": worker_library_train_raw,
           "legacy_dagger_raw": worker_legacy_dagger_raw, "library_dagger_raw": worker_library_dagger_raw}
SECTIONS = {"lf": section_lf, "timecg": section_timecg, "data": section_data, "acf": section_acf,
            "friction": section_friction,
            "train": lambda: section_train_dagger(False), "dagger": section_train_dagger, "raw": section_raw}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", choices=sorted(SECTIONS), default=None)
    ap.add_argument("--worker", nargs="+", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.worker:
        WORKERS[a.worker[0]](*a.worker[1:])
        return
    torch.set_num_threads(1)   # as the golden capture
    names = a.only or [n for n in SECTIONS if n != "train"]
    for n in names:
        SECTIONS[n]()
    print("ALL IDENTICAL" if not FAILED else f"FAILED: {FAILED}")
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
