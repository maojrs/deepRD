"""Conditioning-set ladder figure (fig:cond, panel a): P(dx), the dx and dvx ACFs and the CO FPT
distribution for four conditioning sets, each trained on the k = 10 data and scored against it.

    DEEPRD_DATA=... python plotting/fig_cond_ladder.py [--out DIR] [--serif]

Arms: full = k10_STD_m1 (the pre-DAgger sibling of the LF model); drop r / single lag / drop dx =
CVAE_LF ladder models (scalar dx, seed 20260616). Writes cond_compare_k10 (.png, .pdf).
From dynCGpaper/make_cond_figure_k10.py --mode k10 (layout without panel titles).
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import data as D  # noqa: E402
import style as S  # noqa: E402
from deepRD.noiseSampler.cvaeModels.diagnostics import plots_dimer as pdz  # noqa: E402

ROLLOUTS = {"full": "k10_STD_m1", "dropr": "k10_abl_local_dqipi", "1lag": "k10_abl_local_dqipiri",
            "dropdx": "k10_abl_local_pipimririm"}
# (label, colour, line style) per arm, as in the paper's original ladder figure
STYLE = {"full": (r"$\{\Delta x,v,v',r,r'\}$", "#c0392b", "-"),
         "dropr": (r"$\{\Delta x,v\}$  (drop $r$)", "#e67e22", (0, (5, 2))),
         "1lag": (r"$\{\Delta x,v,r\}$  (single lag)", "#8e44ad", (0, (1, 1.2))),
         "dropdx": (r"$\{v,v',r,r'\}$  (drop $\Delta x$)", "#27ae60", (0, (3, 1, 1, 1)))}
ORDER = list(ROLLOUTS)
# legend = the conditioning set itself, shared by all four panels
LABELS = {"full": r"$\tilde r^{n+1}\,|\,\Delta x^n, v^n, v^{n-1}, r^n, r^{n-1}$",
          "dropr": r"$\tilde r^{n+1}\,|\,\Delta x^n, v^n$",
          "1lag": r"$\tilde r^{n+1}\,|\,\Delta x^n, v^n, r^n$",
          "dropdx": r"$\tilde r^{n+1}\,|\,v^n, v^{n-1}, r^n, r^{n-1}$"}


def load():
    pos, vel = D.series(D.bench_dir(), benchmark=True)
    bench = {"dx": pos.ravel(), **{k: v for k, v in D.marginals_and_acf(pos, vel).items() if k.startswith("acf")},
             "fpt_co": D.reference_fpt(("CO",))["CO"]}
    var = {}
    for key, name in ROLLOUTS.items():
        pos, vel = D.series(D.rollout_dir(name))
        var[key] = {"dx": pos.ravel(), **{k: v for k, v in D.marginals_and_acf(pos, vel).items() if k.startswith("acf")},
                    "fpt_co": D.model_fpt(pos, ("CO",))["CO"]}
        print(f"  {key}: {name}", flush=True)
    return bench, var


P_LEGEND_FS_MAX = 22.0   # pt; the P(dx) legend starts here and shrinks until it clears the histograms
P_LEGEND_MARGIN = 0.02   # required clearance above the tallest bar under the legend (fraction of y-range)


def fit_p_legend(fig, axP, handles, hists, edges):
    """Place the conditioning-set legend top-left in P(dx) at the LARGEST font size (0.5 pt steps)
    whose every entry (label text and line) clears the histogram bars beneath it. Call after tight_layout."""
    centers = 0.5 * (edges[:-1] + edges[1:])
    top = np.max(hists, axis=0)                      # tallest bar of any series, per bin
    fs = P_LEGEND_FS_MAX
    while True:
        leg = axP.legend(handles=handles, loc="upper left", handlelength=1.3, handletextpad=0.4,
                         borderaxespad=0.0, borderpad=0.35, labelspacing=0.2, fontsize=fs)
        fig.canvas.draw()
        inv, ymax = axP.transData.inverted(), axP.get_ylim()[1]
        clear = []                                   # per entry (label text and its line handle)
        for art in list(leg.get_texts()) + list(leg.legend_handles):
            (x0, y0), (x1, _y1) = inv.transform(art.get_window_extent())
            under = (centers >= x0 - 0.01) & (centers <= x1 + 0.01)
            clear.append(y0 - (top[under].max() if under.any() else 0.0))
        if min(clear) >= P_LEGEND_MARGIN * ymax or fs <= 8:
            print(f"  P(dx) legend: {fs:.1f} pt (min clearance {min(clear):.3f} of y-range {ymax:.2f})")
            return fs
        leg.remove()
        fs -= 0.5


def draw(bench, var, stem, out, serif=False, notitles=True, bench_label=None):
    """Layout of make_cond_figure.main(), resized to sit beside condmean_potential_k10 at the same
    height and font size. notitles: no panel titles / y labels, quantity named in-panel. The
    conditioning-set legend sits top-left in P(dx), auto-sized by fit_p_legend()."""
    S.apply(serif=serif, pair=True, bench_label=bench_label)
    lags = np.arange(S.LAG_STEPS) * S.DT
    fig, axes = plt.subplots(2, 2, figsize=(9.6, S.PAIR_HEIGHT))
    axP, axAx = axes[0]
    axAv, axF = axes[1]

    all_dx = np.concatenate([bench["dx"]] + [var[k]["dx"] for k in ORDER])
    lo, hi = float(np.percentile(all_dx, 0.05)), float(np.percentile(all_dx, 99.95))
    pad = 0.03 * (hi - lo)
    xlim = (lo - pad, hi + pad)
    edges = np.linspace(*xlim, 140)
    hists = [np.histogram(bench["dx"], bins=edges, density=True)[0]]
    hists += [np.histogram(var[k]["dx"], bins=edges, density=True)[0] for k in ORDER]
    axP.hist(bench["dx"], bins=edges, density=True, histtype="stepfilled", color="#111111", alpha=0.10, lw=0)
    axP.hist(bench["dx"], bins=edges, density=True, histtype="step", color="#111111", lw=1.6)
    for k in ORDER:
        _lab, col, ls = STYLE[k]
        axP.hist(var[k]["dx"], bins=edges, density=True, histtype="step", color=col, lw=1.8, ls=ls)
    axP.set_xlim(*xlim); axP.set_ylim(bottom=0)
    axP.set_xlabel(r"bond length $\Delta x$"); axP.set_ylabel("probability density")
    axP.set_title(r"$P(\Delta x)$")
    handles = [plt.Line2D([], [], color="#111111", lw=1.8, label=S.BENCH_LABEL)]
    handles += [plt.Line2D([], [], color=STYLE[k][1], lw=1.8, ls=STYLE[k][2], label=LABELS[k]) for k in ORDER]

    for ax, f, xmax, title in ((axAx, "acf_dx", 60, r"ACF: $\Delta x$"), (axAv, "acf_dvx", 10, r"ACF: $\Delta v_x$")):
        ax.axhline(0, color="#b8b8b8", lw=0.8, zorder=0)
        ax.plot(lags, bench[f], color="#111111", lw=1.8, label=S.BENCH_LABEL)
        for k in ORDER:
            _lab, col, ls = STYLE[k]
            ax.plot(lags, var[k][f], color=col, lw=1.8, ls=ls, label=LABELS[k])
        ax.set_xlim(0, xmax); ax.set_xlabel("lag time [ns]")
        ax.set_ylabel("autocorrelation"); ax.set_title(title)

    b_fpt = np.asarray(bench["fpt_co"]).reshape(-1)
    xmax = float(np.percentile(b_fpt, 99.5)) * 1.15
    grid = np.linspace(0, xmax, 512)
    axF.plot(grid, pdz.reflected_kde(b_fpt, grid), color="#111111", lw=1.8,
             label=f"$\\mu$ = {b_fpt.mean():.0f} ns")
    for k in ORDER:
        _lab, col, ls = STYLE[k]
        m = np.asarray(var[k]["fpt_co"]).reshape(-1)
        axF.plot(grid, pdz.reflected_kde(m, grid), color=col, lw=1.8, ls=ls, label=f"$\\mu$ = {m.mean():.0f} ns")
    axF.set_xlim(0, xmax); axF.set_ylim(bottom=0)
    axF.set_xlabel("first-passage time [ns]"); axF.set_ylabel("probability density")
    axF.set_title(r"CO (closed $\rightarrow$ open) FPT")
    axF.legend(loc="upper right", handlelength=2.6, borderaxespad=0.2, labelspacing=0.35)

    if notitles:
        # no panel titles / y labels (panels grow into the space); the quantity is named in-panel
        for ax in (axP, axAx, axAv, axF):
            ax.set_title(""); ax.set_ylabel("")
        kw = dict(transform=None, ha="right", va="top", fontsize=plt.rcParams["axes.labelsize"])
        for ax, txt in ((axAx, "bond length autocorrelation"), (axAv, "relative velocity autocorrelation"),
                        (axF, "FPT (CO)")):
            ax.text(0.97, 0.95, txt, **(kw | {"transform": ax.transAxes}))
        axF.legend(loc="upper right", bbox_to_anchor=(1.0, 0.86), handlelength=2.6, borderaxespad=0.2,
                   labelspacing=0.35)

    fig.tight_layout(h_pad=0.8, w_pad=1.0)
    fit_p_legend(fig, axP, handles, np.array(hists), edges)
    S.save(fig, stem, out, serif)
    plt.close(fig)
    for k in ["bench"] + ORDER:
        d = bench if k == "bench" else var[k]
        print(f"  {k:7s} tau_dx {np.trapezoid(d['acf_dx'], dx=S.DT):6.2f} ns   CO mean "
              f"{np.mean(d['fpt_co']):6.2f} ns   <dx> {np.mean(d['dx']):.4f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=None, help="default: $DEEPRD_DATA/paper_k10/figs")
    ap.add_argument("--serif", action="store_true")
    ap.add_argument("--bench-label", default=S.BENCH_LABEL, help="legend label of the benchmark")
    a = ap.parse_args()
    draw(*load(), "cond_compare_k10", a.out or S.data_root() / "paper_k10" / "figs", a.serif,
         bench_label=a.bench_label)


if __name__ == "__main__":
    main()
