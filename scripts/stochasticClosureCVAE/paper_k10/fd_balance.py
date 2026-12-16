"""Table II: fluctuation-dissipation balance of the rollouts in the centre-of-mass channel.

    python fd_balance.py --config configs/paper.yaml

Writes <out>/fd_balance.json and <out>/table2.txt. The sigma(dvx) column comes from
compare_paper_k10.json (run compare.py first). A few minutes on one CPU.
"""
import argparse
import glob
import json
from pathlib import Path

from _common import load_config

from deepRD.noiseSampler.cvaeModels.diagnostics import fd_balance as F


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="paper.yaml")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    c = load_config(a.config)
    out = Path(a.out or c["out"])
    out.mkdir(parents=True, exist_ok=True)
    comp_path = out / "compare_paper_k10.json"
    if not comp_path.exists():
        raise SystemExit(f"{comp_path} missing: run compare.py first")
    comp = json.loads(comp_path.read_text())["models"]
    missing = [label for label in c["table2"].values() if label not in comp]
    if missing:
        raise SystemExit(f"{comp_path} has no {', '.join(missing)}: roll them out and rerun compare.py")
    res = {}
    for label, (pattern, nfiles) in c["fd_balance"].items():
        files = sorted(glob.glob(pattern))[:nfiles]
        if len(files) < nfiles:
            raise SystemExit(f"{label}: {len(files)} of {nfiles} files found ({pattern})")
        res[label] = F.analyse(files)
        print(f"{label}: {len(files)} files, residual check {res[label]['check']}", flush=True)
    (out / "fd_balance.json").write_text(json.dumps(res, indent=1, default=float))
    L = [f"{'Model':12s} {'sigma_r+':>9s} {'b+':>6s} {'T_pred':>7s} {'sigma(dvx)':>11s}   (ratios to the benchmark)"]
    for label, cmp_label in c["table2"].items():
        r = F.ratios(res[label], res["bench"], "com")
        sv = 1 + comp[cmp_label]["rel_dvx_std"]
        L.append(f"{label:12s} {r['sigma_r']:9.3f} {r['b']:6.2f} {r['T_pred']:7.3f} {sv:11.3f}"
                 f"   (T_meas {r['T_meas']:.3f})")
    text = "\n".join(L) + "\n"
    (out / "table2.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
