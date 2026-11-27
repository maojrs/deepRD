"""Re-run golden capture sections into a temporary directory and compare them with
the stored goldens (bitwise for arrays, exact for JSON). Exit code 1 on any mismatch.

    CUDA_VISIBLE_DEVICES= python tests/regression/verify_goldens.py [--only lf eq fpt acf timecg]

Sections that need the scratch checkpoints or data (lf, eq, timecg, fpt, acf) read
them from the paths in capture_goldens.py. The stored goldens are never written.
"""
import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import capture_goldens as cg  # noqa: E402

FILES = {"lf": ["lf_k10_m1.npz"], "eq": ["eq_k10_s302.npz"], "timecg": ["timecg_dimer.npz"],
         "fpt": ["fpt.npz"], "acf": ["acf.npz"]}


def compare_npz(new, ref):
    bad = []
    with np.load(new, allow_pickle=False) as a, np.load(ref, allow_pickle=False) as b:
        if set(a.files) != set(b.files):
            bad.append(f"keys differ: only new {sorted(set(a.files) - set(b.files))}, "
                       f"only stored {sorted(set(b.files) - set(a.files))}")
        for k in sorted(set(a.files) & set(b.files)):
            x, y = a[k], b[k]
            if x.shape != y.shape or x.dtype != y.dtype:
                bad.append(f"{k}: shape/dtype {x.shape} {x.dtype} vs {y.shape} {y.dtype}")
            elif not np.array_equal(x, y, equal_nan=x.dtype.kind == "f"):
                d = np.nanmax(np.abs(x.astype(float) - y.astype(float))) if x.dtype.kind in "fiu" else "n/a"
                bad.append(f"{k}: values differ (max |diff| {d})")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", choices=sorted(FILES), default=sorted(FILES))
    a = ap.parse_args()
    torch.set_num_threads(1)
    stored = cg.OUT
    failed = False
    with tempfile.TemporaryDirectory() as tmp:
        cg.OUT = Path(tmp)
        for name in a.only:
            cg.SECTIONS[name]()
            for f in FILES[name]:
                bad = compare_npz(Path(tmp) / f, stored / f)
                print(f"[{name}] {f}: {'IDENTICAL' if not bad else 'MISMATCH'}")
                for line in bad:
                    print("    " + line)
                failed |= bool(bad)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
