"""Results figure (fig:results): bond-length / axial-velocity marginals, their ACFs, and the
CO / OC first-passage-time distributions of the LF and EQ models against the benchmark.

    DEEPRD_DATA=... python paper/fig_results.py [--out DIR] [--serif]

Writes marginals, acf, fpt (.png, .pdf). LF = k10_DAG1_m1, EQ = k10_e3_s302_fd_g075.
From dynCGpaper/make_paper_figures_k10.py.
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import data as D  # noqa: E402
import style as S  # noqa: E402
from deepRD.noiseSampler.diagnostics import plots_dimer as pdz  # noqa: E402

LF_ROLLOUT, EQ_ROLLOUT = "k10_DAG1_m1", "k10_e3_s302_fd_g075"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=None, help="default: $DEEPRD_DATA/paper_k10/figs")
    ap.add_argument("--serif", action="store_true")
    ap.add_argument("--bench-label", default=S.BENCH_LABEL, help="legend label of the benchmark")
    a = ap.parse_args()
    out = a.out or S.data_root() / "paper_k10" / "figs"

    b = D.marginals_and_acf(*D.series(D.bench_dir(), benchmark=True))
    lf_pos, lf_vel = D.series(D.rollout_dir(LF_ROLLOUT))
    lf, lf_f = D.marginals_and_acf(lf_pos, lf_vel), D.model_fpt(lf_pos)
    eq_pos, eq_vel = D.series(D.rollout_dir(EQ_ROLLOUT))
    eq, eq_f = D.marginals_and_acf(eq_pos, eq_vel), D.model_fpt(eq_pos)
    ref = D.reference_fpt()

    S.apply(serif=a.serif, bench_label=a.bench_label)
    ex = [{"dx": eq["dx"], "dvx": eq["dvx"], "label": S.E3_LABEL, "color": S.E3_C}]
    fig = pdz.fig_dx_dvx(b["dx"], b["dvx"], lf["dx"], lf["dvx"], S.LF_LABEL, model_color=S.LF_C, extras=ex)
    S.save(fig, "marginals", out, a.serif)
    plt.close(fig)

    lags = np.arange(S.LAG_STEPS) * S.DT
    ex = [{"acf_dx": eq["acf_dx"], "acf_dvx": eq["acf_dvx"], "label": S.E3_LABEL, "color": S.E3_C}]
    fig = pdz.fig_acf_dx_dvx(lags, b["acf_dx"], lf["acf_dx"], b["acf_dvx"], lf["acf_dvx"], S.LF_LABEL,
                             model_color=S.LF_C, dx_xlim=S.DX_ACF_XLIM, dvx_xlim=S.DVX_ACF_XLIM, extras=ex)
    S.save(fig, "acf", out, a.serif)
    plt.close(fig)

    rows = [{"transition_type": t, "b_fpt": ref[t], "m_fpt": lf_f[t], "available": True,
             "extras": [{"m_fpt": eq_f[t], "label": S.E3_LABEL, "color": S.E3_C}]} for t in ("CO", "OC")]
    fig = pdz.fig_fpt(rows, label=S.LF_LABEL, model_color=S.LF_C, kde_only=True)
    S.save(fig, "fpt", out, a.serif)
    plt.close(fig)


if __name__ == "__main__":
    main()
