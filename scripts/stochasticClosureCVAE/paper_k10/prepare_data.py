"""Paper data from the raw MD: training pieces, scoring windows, coarse-graining by k, uncut FPT reference.

    python prepare_data.py --config configs/data.yaml [--steps train score coarse fpt] [--workers 10]

Each step is resumable (existing output files are kept). See deepRD.noiseSampler.cvaeModels.data.
Note: the archived sets were cut on 2026-11-17; raw files 0-99 were replaced and files
500-616 removed afterwards, so a re-cut from today's raw directory differs from the
archive for those files. Use the archived sets (Zenodo) to reproduce the paper numbers.
"""
import argparse

from _common import load_config

import deepRD.tools.analysisTools as analysisTools
from deepRD.noiseSampler.cvaeModels.data import benchmark as B
from deepRD.noiseSampler.cvaeModels.data import timecg as T

STEPS = ("train", "score", "coarse", "fpt")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="data.yaml")
    ap.add_argument("--steps", nargs="+", choices=STEPS, default=list(STEPS))
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    c = load_config(a.config)
    src = c["raw_md"]
    if "train" in a.steps:
        t = c["train"]
        B.cut_train_pieces(src, t["out"], B.source_files(src, *t["files"]), t["trim_ns"], t["window_ns"])
    if "score" in a.steps:
        s = c["score"]
        B.cut_score_windows(src, s["out"], B.source_files(src, *s["files"]), s["n_windows"], s["trim_ns"],
                            s["window_ns"], s["decimate"])
    if "coarse" in a.steps:
        k, fine_dt = c["coarse"]["k"], c["coarse"]["fine_dt"]
        p = analysisTools.readParameters(c["train"]["out"] + "/parameters")
        err = T.check_decimation_equivalence(c["train"]["out"] + "/simMoriZwanzig_0000.h5", p, k)
        print(f"decimation equivalence ok: max |r_k(fine) - r_1(decimated)| = {err:.2e}")
        # training pieces are at the fine dt -> coarse-grain by k; scoring windows are already
        # decimated by k -> integrate the coarse step on their own grid (k = 1)
        T.coarse_grain_dir(c["train"]["out"], c["coarse"]["train_out"], k, a.workers, fine_dt, record_stride=k)
        T.coarse_grain_dir(c["score"]["out"], c["coarse"]["score_out"], 1, a.workers, fine_dt, record_stride=k)
    if "fpt" in a.steps:
        f = c["fpt_reference"]
        B.uncut_fpt_reference(src, f["out"], B.source_files(src, *f["files"]), f["trim_ns"], f["decimate"],
                              workers=min(a.workers, 6))


if __name__ == "__main__":
    main()
