"""Table I and the rollout statements: benchmark vs LF / EQ rollouts with uncertainties.

    python compare.py --config configs/paper.yaml

Writes <out>/compare_paper_k10.{json,txt} and <out>/table1.txt (the rows of Table I).
Reads ~10 GB of rollouts and benchmark; about 15 min on one CPU.
"""
import argparse
import json
from pathlib import Path

from _common import load_config

from deepRD.noiseSampler.cvaeModels.diagnostics.compare import compare, format_table


def table1(res, rows):
    """Table I rows: mu_CO +- SEM, mu_OC +- SEM, KS_CO, KS_OC, k (FPT on the uncut reference)."""
    L = [f"{'Model':10s} {'mu_CO [ns]':>12s} {'mu_OC [ns]':>13s} {'KS_CO':>7s} {'KS_OC':>7s} {'k':>6s}  N_CO/N_OC"]
    for name, label in rows.items():
        o = res[label]
        ks = lambda k: f"{o[k]:7.3f}" if k in o else f"{'---':>7s}"  # noqa: E731
        L.append(f"{name:10s} {o['mu_CO']:6.1f}+-{o['sem_CO']:.1f} {o['mu_OC']:7.1f}+-{o['sem_OC']:.1f} "
                 f"{ks('KS_CO')} {ks('KS_OC')} {o['k']:6.2f}  {o['N_CO']}/{o['N_OC']}")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="paper.yaml")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    c = load_config(a.config)
    out = Path(a.out or c["out"])
    out.mkdir(parents=True, exist_ok=True)
    models = []
    for k, v in c["compare"].items():
        if (Path(v) / "DONE").exists():
            models.append((k, v))
        else:
            print(f"  skip {k}: no rollout (DONE missing) in {v}")
    result = compare(c["bench_score"], c["fpt_reference"], models)
    (out / "compare_paper_k10.json").write_text(json.dumps(result, indent=1))
    text = format_table(result)
    (out / "compare_paper_k10.txt").write_text(text)
    print(text)
    missing = [label for label in c["table1"].values() if label not in result["models"]]
    if missing:
        print(f"table1.txt not written, no rollout for: {', '.join(missing)}")
    else:
        t1 = table1(result["models"], c["table1"])
        (out / "table1.txt").write_text(t1)
        print(t1)
    sd = result["lf_seed_sd"]
    if sd:
        n = sum(label.startswith("LF ") for label in result["models"])
        print(f"Table I footnote, LF training-seed sd over {n} seeds: CO {sd['mu_CO']:.1f} ns, "
              f"OC {sd['mu_OC']:.1f} ns")


if __name__ == "__main__":
    main()
