"""
Shared styling, constants and the dimer cartoon for the paper figures.

From dynCGpaper/{paper_style_k10,make_paper_figures,make_cond_figure,make_condmean_figure,
make_condmean_potential_figure}.py (2026-12-08): only what the k = 10 figures use.

  apply(serif, pair)  pdz.use_pub_style(), then
                        pair=True : font sizes shared by fig:cond and fig:cond_mean, which sit
                                    side by side at the same height (PAIR_HEIGHT)
                        serif=True: STIX serif + stix math (matches revtex)
"""
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[4]
if str(_REPO) not in sys.path:      # run from a checkout without `pip install -e .`
    sys.path.insert(0, str(_REPO))

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb

from deepRD.noiseSampler.cvaeModels.diagnostics import plots_dimer as pdz
from deepRD.noiseSampler.cvaeModels.diagnostics.rollout_diags import minimal_image_rel

# colours and labels (the equivariant model is "EQ" in the manuscript)
BENCH_C = "#111111"
LF_C = "#c0392b"        # crimson
E3_C = "#2c7fb8"        # blue
LF_LABEL, E3_LABEL = "LF", "EQ"
BENCH_LABEL = "benchmark"   # legend label of the benchmark curves (was "benchmark (MZ)" until 2026-12-09)
NODX_C = "#27ae60"      # green: the "drop dx" arm
SCALAR_C = E3_C
DX_ACF_XLIM, DVX_ACF_XLIM = (0.0, 60.0), (0.0, 10.0)
DT = 0.05
LAG_STEPS = int(round(70.0 / DT))       # ACF lag window 70 ns
BLOCK = int(round(400.0 / DT))          # ACF blocks = benchmark window length 400 ns
BOXSIZE = 5.0

PAIR_HEIGHT = 6.0      # inches, both side-by-side figures
PAIR = {"font.size": 13.5, "axes.titlesize": 14, "axes.labelsize": 14, "xtick.labelsize": 12.5,
        "ytick.labelsize": 12.5, "legend.fontsize": 12}
SERIF = {"font.family": "STIXGeneral", "mathtext.fontset": "stix", "pdf.fonttype": 42}

_BASE = pdz.use_pub_style
_EXTRA = {}


def _styled():
    _BASE()
    plt.rcParams.update(_EXTRA)


def apply(serif=False, pair=False, bench_label=None):
    # pdz.fig_* call use_pub_style() internally, which would reset the font: patch it so the
    # pair/serif overrides survive those calls
    global BENCH_LABEL
    if bench_label is not None:
        BENCH_LABEL = bench_label
    pdz.BENCH_LABEL = BENCH_LABEL
    _EXTRA.clear()
    if pair:
        _EXTRA.update(PAIR)
    if serif:
        _EXTRA.update(SERIF)
    pdz.use_pub_style = _styled
    _styled()


def data_root():
    if "DEEPRD_DATA" not in os.environ:
        raise SystemExit("set DEEPRD_DATA to the data root (see the paper_k10 README.md)")
    return Path(os.environ["DEEPRD_DATA"])


def save(fig, stem, out, serif=False):
    d = Path(out) / "serif" if serif else Path(out)
    d.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(d / f"{stem}.{ext}", dpi=400, bbox_inches="tight")
    print(f"saved {d}/{stem}.(png|pdf)")


# ── conditional mean E[r_par^{n+1} | dx_n] ───────────────────────────────────────

EDGES = np.linspace(0.1, 1.9, 41)


def conditional_curve(q, r, edges=EDGES, boxsize=BOXSIZE):
    """E[r_parallel^{n+1} | Delta x_n] over dx bins (>= 50 samples), from (q, r) each (nTrajs, T, 6)."""
    q1, q2 = q[..., :3], q[..., 3:]
    r1, r2 = r[..., :3], r[..., 3:]
    bond = minimal_image_rel(q1, q2, boxsize=boxsize)
    dx = bond.norm(dim=-1)
    e = bond / dx.unsqueeze(-1).clamp_min(1e-12)
    response = ((r2[:, 1:] - r1[:, 1:]) * e[:, :-1]).sum(dim=-1).numpy().reshape(-1)
    cond = dx[:, :-1].numpy().reshape(-1)
    nbins = len(edges) - 1
    idx = np.searchsorted(edges, cond, side="right") - 1
    valid = (idx >= 0) & (idx < nbins) & np.isfinite(response)
    count = np.bincount(idx[valid], minlength=nbins)
    total = np.bincount(idx[valid], weights=response[valid], minlength=nbins)
    mean = np.full(nbins, np.nan)
    enough = count >= 50
    mean[enough] = total[enough] / count[enough]
    centers = 0.5 * (edges[:-1] + edges[1:])
    return centers, mean


# ── dimer bistable pair potential and the to-scale dimer cartoon ─────────────────

SIGMA = 0.5          # particle diameter; x0 = rad = SIGMA
X0 = RAD = SIGMA
SCALE = 2.0
DX_CLOSED, DX_BARRIER, DX_OPEN = 0.5, 1.0, 1.5
XLIM_K1 = (0.10, 1.90)   # x range of the original (k = 1) figure; the cartoon is scaled relative to it
DIMER_C = "#535353"      # potential curve, grey as in fig:dimer
BEAD_C = "#d47348"       # dimer bead mid-tone, sampled from fig:dimer
GUIDE_C = "#9aa0a6"


def U(x):
    return SCALE * (1.0 - ((x - (X0 + RAD)) / RAD) ** 2) ** 2


def _data_aspect(ax):
    """Data units per pixel ratio, so a circle drawn in data coords looks round."""
    bb = ax.get_window_extent()
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    return ((x1 - x0) / bb.width) / ((y1 - y0) / bb.height)   # dx_per_px / dy_per_px


def _sphere_rgba(hex_color, n=512, light=(-0.38, 0.44, 0.81)):
    """
    Ray-traced-looking shaded sphere as an RGBA image, matching the soft, matte
    rendering of the dimer beads in fig:dimer (broad diffuse gradient from the
    upper left, darkening toward the lower-right rim, faint sheen, no hard
    specular dot).
    """
    rgb0 = np.array(to_rgb(hex_color), dtype=float)
    yy, xx = np.mgrid[1:-1:n * 1j, -1:1:n * 1j]
    rr = xx ** 2 + yy ** 2
    z = np.sqrt(np.clip(1.0 - rr, 0.0, 1.0))        # sphere normal, z component

    L = np.asarray(light, dtype=float)
    L /= np.linalg.norm(L)
    V = np.array([0.0, 0.0, 1.0])
    H = L + V
    H /= np.linalg.norm(H)

    ndotl = np.clip(xx * L[0] + yy * L[1] + z * L[2], 0.0, 1.0)
    ndoth = np.clip(xx * H[0] + yy * H[1] + z * H[2], 0.0, 1.0)

    ambient, k_diff, k_spec, shininess = 0.70, 0.44, 0.09, 14.0
    shade = ambient + k_diff * ndotl
    rgb = rgb0[None, None, :] * shade[..., None] + k_spec * (ndoth ** shininess)[..., None]

    # slight extra darkening right at the silhouette, as in the reference render
    rgb *= (0.95 + 0.05 * z ** 0.4)[..., None]

    alpha = np.clip((1.0 - np.sqrt(rr)) * (n / 4.0), 0.0, 1.0)
    return np.dstack([np.clip(rgb, 0.0, 1.0), alpha])


_SPHERE = None


def draw_dimer_spheres(ax, x_center, y_center, bond, scale, diameter=SIGMA):
    """
    Bead pair drawn as shaded 3D spheres: the centre-to-centre separation is
    `bond` and the bead diameter is `diameter`, both shrunk by the same `scale`,
    so the closed and open cartoons stay mutually to scale (the closed pair
    touches; the open pair is a full particle diameter apart).

    Call only after the axis limits are final -- the bead height in data units is
    derived from the live axes aspect so the spheres render round.
    """
    global _SPHERE
    if _SPHERE is None:
        _SPHERE = _sphere_rgba(BEAD_C)
    rx = 0.5 * diameter * scale                     # bead radius in x data units
    ry = rx / _data_aspect(ax)                      # ... and in y data units
    for sign in (-1.0, +1.0):
        cx = x_center + sign * 0.5 * bond * scale
        ax.imshow(_SPHERE, extent=(cx - rx, cx + rx, y_center - ry, y_center + ry),
                  aspect="auto", interpolation="bilinear", zorder=6, clip_on=False)
    return rx, ry
