"""Conditional-mean figure (fig:cond, panel b): the dimer potential with the closed/open
conformations, and E[r_par^{n+1} | dx_n] of the benchmark and of three dx featurizations, all
on the k = 10 data.

    DEEPRD_DATA=... python plotting/fig_condmean_potential.py [--out DIR] [--serif]

Arms: RBF embedding = k10_DAG1_m1 (the LF model), scalar dx = k10_scalar_DAG1, no dx =
k10_abl_local_pipimririm. Writes condmean_potential_k10 (.png, .pdf).
From dynCGpaper/make_condmean_potential_figure_k10.py.
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402,F401
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch  # noqa: E402

import data as D  # noqa: E402
import style as S  # noqa: E402
from deepRD.noiseSampler.cvaeModels.diagnostics import plots_dimer as pdz  # noqa: E402

N_BENCH = 1000        # benchmark windows used for the benchmark curve
XMIN = 0.25           # bins below hold ~100-150 samples; their noise squashed the y-range
XLIM = (XMIN - 0.02, 1.75)
VARIANTS = [
    ("RBF embedding", "k10_DAG1_m1", 60, S.LF_C, "--"),
    ("scalar $\\Delta x$", "k10_scalar_DAG1", 60, S.SCALAR_C, "-."),
    (r"no $\Delta x$", "k10_abl_local_pipimririm", 60, S.NODX_C, (0, (3, 1, 1, 1))),
]
KEYS = ["rbf", "scalar", "nodx"]


def curves():
    centers, bench = D.condmean_curve(D.bench_dir(), N_BENCH, prefix="simMoriZwanzig_")
    out = {"centers": centers, "bench": bench}
    for key, (label, name, n, _c, _ls) in zip(KEYS, VARIANTS):
        c, m = D.condmean_curve(D.rollout_dir(name), n)
        assert np.allclose(c, centers)
        out[key] = m
        print(f"  {label}: {name}", flush=True)
    return out


def make_figure(d, serif=False, bench_label=None):
    S.apply(serif=serif, pair=True, bench_label=bench_label)
    centers = d["centers"]
    keep = (centers >= XMIN) & (centers <= XLIM[1])

    fig, (axp, axc) = plt.subplots(
        2, 1, figsize=(6.2, S.PAIR_HEIGHT), sharex=True,
        gridspec_kw={"height_ratios": [1.0, 1.55], "hspace": 0.08})

    # top: potential + conformations (as in make_condmean_potential_figure.py)
    xs = np.linspace(*XLIM, 600)
    axp.plot(xs, S.U(xs), color=S.DIMER_C, lw=2.2, zorder=4, solid_capstyle="round")
    axp.set_ylabel(r"$U(\Delta x)$")
    axp.set_xlim(*XLIM)
    axp.set_ylim(-0.4, 7.0)
    axp.set_autoscale_on(False)
    axp.set_yticks([0, 2, 4])
    axp.grid(False)

    # the k10 axis spans 1.52 in dx vs 1.80 in the original figure: shrink every x-extent of the
    # cartoon/arrows by that ratio so they render at the original physical size (no label overlap,
    # open dimer inside the axis)
    sx = (XLIM[1] - XLIM[0]) / (S.XLIM_K1[1] - S.XLIM_K1[0])
    y_dimer, cart_scale = 5.2, 0.26 * sx
    S.draw_dimer_spheres(axp, S.DX_CLOSED, y_dimer, S.DX_CLOSED, cart_scale)
    S.draw_dimer_spheres(axp, S.DX_OPEN, y_dimer, S.DX_OPEN, cart_scale)
    for x, lab in ((S.DX_CLOSED, "closed"), (S.DX_OPEN, "open")):
        axp.text(x, 4.30, lab, ha="center", va="top", fontsize=13, color="#1a1a1a")

    a_lo, a_hi = S.DX_BARRIER - 0.20 * sx, S.DX_BARRIER + 0.20 * sx
    for (p0, p1, dy) in (((a_lo, a_hi), None, +0.15), ((a_hi, a_lo), None, -0.15)):
        axp.add_patch(FancyArrowPatch((p0[0], y_dimer + dy), (p0[1], y_dimer + dy),
                                      connectionstyle="arc3,rad=-0.40", arrowstyle="-|>",
                                      mutation_scale=10, lw=1.1, color="#4a4a4a", zorder=7))
    axp.text(S.DX_BARRIER, y_dimer + 1.40, "CO", ha="center", va="bottom", fontsize=12, color="#4a4a4a")
    axp.text(S.DX_BARRIER, y_dimer - 1.40, "OC", ha="center", va="top", fontsize=12, color="#4a4a4a")

    # bottom: conditional mean, k = 10 curves on the k10 x range
    axc.axhline(0, color=S.GUIDE_C, lw=0.8, zorder=0)
    axc.plot(centers[keep], d["bench"][keep], color=pdz.BENCH_COLOR, lw=1.8,
             label=S.BENCH_LABEL, zorder=5)
    for key, (label, _roll, _n, color, ls) in zip(KEYS, VARIANTS):
        axc.plot(centers[keep], d[key][keep], color=color, lw=1.8, linestyle=ls,
                 marker="o", markevery=4, markersize=3, label=label)
    axc.set_xlabel(r"relative distance $\Delta x_n$")
    axc.set_ylabel(r"$E[r_\parallel^{(n+1)} \mid \Delta x_n]$")
    axc.legend(loc="lower right", handlelength=2.6, borderaxespad=0.2, labelspacing=0.35)
    axc.set_xlim(*XLIM)

    for ax in (axp, axc):
        ax.axvline(S.DX_BARRIER, color=S.GUIDE_C, lw=0.9, ls=(0, (4, 3)), zorder=1, alpha=0.9)
        for xw in (S.DX_CLOSED, S.DX_OPEN):
            ax.axvline(xw, color=S.GUIDE_C, lw=0.7, ls=(0, (1, 3)), zorder=1, alpha=0.75)
    axp.text(S.DX_BARRIER + 0.045 * sx, S.U(S.DX_BARRIER) + 0.20, "barrier",
             fontsize=12, color="#4a4a4a", ha="left", va="bottom")
    fig.align_ylabels((axp, axc))
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=None, help="default: $DEEPRD_DATA/paper_k10/figs")
    ap.add_argument("--serif", action="store_true")
    ap.add_argument("--bench-label", default=S.BENCH_LABEL, help="legend label of the benchmark")
    a = ap.parse_args()
    fig = make_figure(curves(), a.serif, a.bench_label)
    S.save(fig, "condmean_potential_k10", a.out or S.data_root() / "paper_k10" / "figs", a.serif)


if __name__ == "__main__":
    main()
