"""Appendix figure: the EQ model with and without the friction correction (Fix A), against the
benchmark, in one compact 2 x 3 panel figure.

    DEEPRD_DATA=... python plotting/fig_eq_gain.py [--out DIR] [--serif]

Columns: stationary marginals (dx, dvx), ACFs (dx, dvx), FPT densities (CO, OC); no axis
labels (the caption gives the quantities and units). Writes
eq_gain (.png, .pdf). Corrected = k10_e3_s302_fd_g075 (the paper EQ model), no correction =
k10_e3_s302_fd_g000. Same estimators as fig_results.py.
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FormatStrFormatter, MaxNLocator  # noqa: E402

import data as D  # noqa: E402
import style as S  # noqa: E402
from deepRD.noiseSampler.cvaeModels.diagnostics import plots_dimer as pdz  # noqa: E402

EQ_ROLLOUT, EQ_G0_ROLLOUT = "k10_e3_s302_fd_g075", "k10_e3_s302_fd_g000"
G0_C, G0_LS = "#e6550d", (0, (1, 1.3))           # orange, dotted: the same EQ model, Fix A off
FIGSIZE = (7.0, 4.1)                             # inches: full text width of a two-column page
COMPACT = {"font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 7.5,
           "ytick.labelsize": 7.5, "legend.fontsize": 8.5, "lines.linewidth": 1.4,
           "axes.linewidth": 0.7, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
           "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2,
           "axes.titlepad": 4}
BINS = 80


def _auto_xlim(arrays, lo=0.05, hi=99.95):
    both = np.concatenate([np.asarray(a).ravel() for a in arrays])
    a, b = np.percentile(both, lo), np.percentile(both, hi)
    pad = 0.03 * (b - a)
    return a - pad, b + pad


def dist(ax, bench, models):
    xlim = _auto_xlim([bench] + [m for m, *_ in models])
    edges = np.linspace(*xlim, BINS + 1)
    ax.hist(bench, bins=edges, density=True, histtype="stepfilled", color=pdz.BENCH_FILL, alpha=0.12, lw=0)
    ax.hist(bench, bins=edges, density=True, histtype="step", color=pdz.BENCH_COLOR, lw=1.2)
    for m, c, ls in models:
        ax.hist(m, bins=edges, density=True, histtype="step", color=c, ls=ls, lw=1.5)
    ax.set_xlim(xlim)
    ax.set_ylim(bottom=0)


def acf(ax, lags, bench, models, xlim):
    ax.axhline(0.0, color=pdz.GRID_COLOR, lw=0.6, zorder=0)
    ax.plot(lags, bench, color=pdz.BENCH_COLOR, lw=1.4)
    for m, c, ls in models:
        ax.plot(lags, m, color=c, ls=ls, lw=1.5)
    ax.set_xlim(xlim)


def fpt(ax, bench, models):
    pool = np.concatenate([bench] + [m for m, *_ in models])
    xmax = min(pool.max(), float(np.percentile(pool, 99.5)) * 1.15)
    grid = np.linspace(0.0, xmax, 512)
    curves = [(bench, pdz.BENCH_COLOR, "-")] + list(models)
    for d, c, ls in curves:
        ax.plot(grid, pdz.reflected_kde(d, grid), color=c, ls=ls, lw=1.5 if ls != "-" else 1.4)
        ax.axvline(d.mean(), color=c, ls=":", lw=0.8, alpha=0.6)
    # the means, one coloured line per curve (benchmark first)
    for i, (d, c, _ls) in enumerate(curves):
        ax.text(0.97, 0.95 - 0.12 * i, rf"$\mu$ = {d.mean():.1f} ns", color=c, ha="right", va="top",
                transform=ax.transAxes, fontsize=7.5)
    ax.set_xlim(0, xmax)
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=None, help="default: $DEEPRD_DATA/paper_k10/figs")
    ap.add_argument("--serif", action="store_true")
    ap.add_argument("--bench-label", default=S.BENCH_LABEL, help="legend label of the benchmark")
    a = ap.parse_args()
    out = a.out or S.data_root() / "paper_k10" / "figs"

    b = D.marginals_and_acf(*D.series(D.bench_dir(), benchmark=True))
    ref = D.reference_fpt()
    runs = []
    for name in (EQ_ROLLOUT, EQ_G0_ROLLOUT):
        pos, vel = D.series(D.rollout_dir(name))
        runs.append((D.marginals_and_acf(pos, vel), D.model_fpt(pos)))
    (eq, eq_f), (g0, g0_f) = runs
    style = [(S.E3_C, "--"), (G0_C, G0_LS)]
    labels = ["EQ, corrected", "EQ, no correction"]

    S.apply(serif=a.serif, bench_label=a.bench_label)
    plt.rcParams.update(COMPACT)
    fig, ax = plt.subplots(2, 3, figsize=FIGSIZE)

    def pick(key):
        return [(m[key], c, ls) for m, (c, ls) in zip((eq, g0), style)]

    dist(ax[0, 0], b["dx"], pick("dx"))
    dist(ax[1, 0], b["dvx"], pick("dvx"))
    lags = np.arange(S.LAG_STEPS) * S.DT
    acf(ax[0, 1], lags, b["acf_dx"], pick("acf_dx"), S.DX_ACF_XLIM)
    acf(ax[1, 1], lags, b["acf_dvx"], pick("acf_dvx"), S.DVX_ACF_XLIM)
    for i, t in enumerate(("CO", "OC")):
        fpt(ax[i, 2], ref[t], [(f[t], c, ls) for f, (c, ls) in zip((eq_f, g0_f), style)])

    titles = [[r"$P(\Delta x)$", r"ACF $\Delta x$", r"FPT closed$\rightarrow$open"],
              [r"$P(\Delta v_x)$", r"ACF $\Delta v_x$", r"FPT open$\rightarrow$closed"]]
    for i in range(2):
        for j in range(3):
            ax[i, j].set_title(titles[i][j])
            ax[i, j].text(-0.02, 1.02, "abcdef"[3 * i + j], transform=ax[i, j].transAxes,
                          ha="right", va="bottom", fontweight="bold", fontsize=9.5)

    handles = [plt.Line2D([], [], color=pdz.BENCH_COLOR, lw=1.4)] + \
              [plt.Line2D([], [], color=c, ls=ls, lw=1.5) for c, ls in style]
    fig.legend(handles, [S.BENCH_LABEL] + labels, loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 1.0), handlelength=2.6, columnspacing=2.2)
    fig.tight_layout(rect=(0, 0, 1, 0.95), w_pad=0.6, h_pad=0.5)
    S.save(fig, "eq_gain", out, a.serif)
    plt.close(fig)


if __name__ == "__main__":
    main()
