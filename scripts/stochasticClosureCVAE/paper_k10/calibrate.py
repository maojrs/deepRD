"""Fix A: teacher-forced friction deficit per channel -> <model dir>/fd_gains.json.

    python calibrate.py --config configs/eq_s302.yaml   # e3cvae/reproduce/calibrate_gains.py
    python calibrate.py --config configs/lf_m1.yaml     # corrections.friction.calibrate_lf (on bench_k10_score)
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from _common import load_config


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--bench-dir", default=None, help="LF: teacher-forcing data (default: bench_k10_score "
                    "next to the training set)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    c = load_config(a.config)
    if c["model"] == "eq":
        out = a.out or c["out"] + "/fd_gains.json"
        subprocess.run([sys.executable, "-m", "deepRD.noiseSampler.e3cvae.reproduce.calibrate_gains",
                        "--run-dir", c["out"], "--out-gains", out], check=True)
    else:
        import torch
        from deepRD.noiseSampler.corrections.friction import calibrate_lf
        torch.set_num_threads(4)
        model_dir = Path(c["out"]) / c["stage"]
        bench = a.bench_dir or str(Path(c["recipe"]["bench_dir"]).parent / "bench_k10_score")
        g = calibrate_lf(model_dir, bench)
        out = Path(a.out or model_dir / "fd_gains.json")
        out.write_text(json.dumps(g, indent=2))
        for ch in ("par", "perp", "com"):
            print(f"  {ch:>4}: friction ratio {g['friction_ratio_' + ch]:.3f}  gamma_add {g['gamma_' + ch]:+.6f}")
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
