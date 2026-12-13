"""Shared look of every experiment figure (main text and appendix).

The style follows the reference figures the authors chose: DejaVu Serif, a light
grid, axes without the top and right spines, markers along every curve, and
rounded note boxes.  Each method keeps one encoding in every figure:

    QuotientOpt   blue        solid      circles   (drawn on top)
    Balance-only  light blue  dotted     diamonds
    AdamW         orange      dashed     squares
    SGD-M         charcoal    dash-dot   triangles

Crosses are reserved for diverged runs.  The four colours were checked for
colour-blind separation (OKLab, Machado et al. 2009 protan/deutan simulation):
every pair differs by Delta E >= 16 under protanopia and deuteranopia and by
>= 17 under normal vision, and line style and marker repeat the identity.

Figures are drawn at the width they are printed (\\textwidth = 6.75 in; the
appendix is one column, so \\linewidth is the same) and saved without a tight
bounding box, so the font sizes below are the sizes on the page.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator

TEXTWIDTH = 6.75

METHODS = ("adamw", "sgdm", "balance_only", "quotientopt")
LABEL = {"adamw": "AdamW", "sgdm": "SGD-M", "balance_only": "Balance-only", "quotientopt": "QuotientOpt (ours)"}
SHORT = {"adamw": "AdamW", "sgdm": "SGD-M", "balance_only": "Balance", "quotientopt": "Ours"}
COLOR = {"adamw": "#fe6100", "sgdm": "#4d4d4d", "balance_only": "#6cace4", "quotientopt": "#1f77b4"}
DASH = {"adamw": (0, (3.6, 1.6)), "sgdm": (0, (5.0, 1.4, 1.2, 1.4)),
        "balance_only": (0, (1.0, 1.25)), "quotientopt": "-"}
MARKER = {"adamw": "s", "sgdm": "^", "balance_only": "D", "quotientopt": "o"}
MSIZE = {"adamw": 2.8, "sgdm": 3.3, "balance_only": 2.6, "quotientopt": 3.3}
LW = {"adamw": 1.05, "sgdm": 1.05, "balance_only": 1.25, "quotientopt": 1.4}
ZORDER = {"sgdm": 3, "adamw": 4, "balance_only": 5, "quotientopt": 6}
# Each method's markers are shifted by this fraction of the marker spacing, so
# that curves which coincide still show the markers of every method.
STAGGER = {"adamw": 0.0, "sgdm": 0.5, "balance_only": 0.25, "quotientopt": 0.75}

INK = "#262626"      # text, axes, and note ink
MUTED = "#707070"    # secondary text
REF = "#8a8a8a"      # reference lines: targets, the identity gauge, the divergence ceiling
FLOOR = "#ececec"    # numerical-floor band

RC = {
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 6.9,
    "axes.titlesize": 7.3,
    "axes.labelsize": 6.9,
    "xtick.labelsize": 6.2,
    "ytick.labelsize": 6.2,
    "legend.fontsize": 7.0,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.titlecolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.edgecolor": INK,
    "axes.linewidth": 0.65,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlepad": 3.2,
    "axes.labelpad": 1.6,
    "axes.axisbelow": True,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 2.6,
    "ytick.major.size": 2.6,
    "xtick.minor.size": 1.4,
    "ytick.minor.size": 1.4,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.minor.width": 0.45,
    "ytick.minor.width": 0.45,
    "xtick.major.pad": 1.8,
    "ytick.major.pad": 1.6,
    "axes.grid": True,
    "axes.grid.which": "major",
    "grid.color": "#b0b0b0",
    "grid.alpha": 0.35,
    "grid.linewidth": 0.55,
    "legend.frameon": False,
    "legend.fancybox": True,
    "legend.edgecolor": "#cccccc",
    "legend.framealpha": 0.85,
    "legend.borderpad": 0.35,
    "legend.handletextpad": 0.5,
    "legend.borderaxespad": 0.3,
    "lines.solid_capstyle": "round",
    "lines.dash_capstyle": "butt",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
}
plt.rcParams.update(RC)

NOTE_BOX = dict(boxstyle="round,pad=0.3,rounding_size=0.2", fc="white", ec="#808080", lw=0.55, alpha=0.92)


# ----------------------------------------------------------------------------
# Curves
# ----------------------------------------------------------------------------
def marker_index(x, n: int, method: str, log: bool = False) -> list[int]:
    """Indices of about n points evenly spaced along x (log-spaced on a log axis),
    shifted by the method's stagger."""
    x = np.asarray(x, dtype=float)
    xs = np.log10(x) if log else x
    lo, hi = xs[0], xs[-1]
    step = (hi - lo) / n
    targets = lo + step * (np.arange(n) + 0.06 + 0.88 * STAGGER[method])
    idx = np.clip(np.searchsorted(xs, targets), 0, len(x) - 1)
    return sorted({int(i) for i in idx})


def curve(ax, method, x, y, n_markers: int = 6, log_x: bool = False, label: bool = True, **kw):
    """One method's curve: its colour, dash pattern, width, and staggered markers."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    style = dict(color=COLOR[method], ls=DASH[method], lw=LW[method], zorder=ZORDER[method],
                 label=LABEL[method] if label else None)
    if n_markers:
        style.update(marker=MARKER[method], markevery=marker_index(x, n_markers, method, log_x),
                     ms=MSIZE[method], mfc=COLOR[method], mec="white", mew=0.45)
    style.update(kw)
    return ax.plot(x, y, **style)[0]


def band(ax, method, x, lo, hi, alpha: float = 0.13):
    """Range over runs, drawn under the curves."""
    ax.fill_between(x, lo, hi, color=COLOR[method], alpha=alpha, lw=0, zorder=1)


def running_median(y, window: int):
    """Centred running median over `window` points.  Near the two ends the window
    shrinks symmetrically, so the first and last points are kept as they are."""
    y = np.asarray(y, dtype=float)
    n, h = len(y), window // 2
    return np.array([np.median(y[i - min(h, i, n - 1 - i):i + min(h, i, n - 1 - i) + 1]) for i in range(n)])


# ----------------------------------------------------------------------------
# Legends, notes, axes
# ----------------------------------------------------------------------------
def handle(method, **kw):
    style = dict(color=COLOR[method], ls=DASH[method], lw=LW[method], marker=MARKER[method],
                 ms=MSIZE[method] + 0.5, mfc=COLOR[method], mec="white", mew=0.45)
    style.update(kw)
    return Line2D([], [], **style)


def diverged_handle(method="sgdm"):
    return Line2D([], [], ls="none", marker="x", ms=4.4, mew=1.1, color=COLOR[method])


def top_legend(fig, y: float = 0.998, methods=METHODS, extra=(), **kw):
    """One legend row above all panels; `extra` adds (handle, label) pairs."""
    hs = [handle(m) for m in methods] + [h for h, _ in extra]
    ls = [LABEL[m] for m in methods] + [l for _, l in extra]
    style = dict(ncol=len(hs), loc="upper center", bbox_to_anchor=(0.5, y), frameon=False,
                 handlelength=2.6, columnspacing=1.7, borderaxespad=0.0)
    style.update(kw)
    return fig.legend(hs, ls, **style)


def note(ax, text, x, y, ha="left", va="top", transform=None, **kw):
    """A boxed note in the style of the reference figures."""
    style = dict(fontsize=6.0, color=INK, ha=ha, va=va, bbox=NOTE_BOX, zorder=10, linespacing=1.25,
                 transform=transform if transform is not None else ax.transAxes)
    style.update(kw)
    return ax.text(x, y, text, **style)


def floor_band(ax, lo, hi, text="numerical floor", x=0.97, ha="right", y=None):
    """Shade the range below the floating-point floor, where differences are not interpreted.
    The label sits at height y (default: the middle of the band on a log scale)."""
    ax.axhspan(lo, hi, color=FLOOR, lw=0, zorder=0.5)
    ax.text(x, np.sqrt(lo * hi) if y is None else y, text, fontsize=5.9, color=MUTED, ha=ha,
            va="center" if y is None else "bottom", transform=ax.get_yaxis_transform(), zorder=2)


def decades(ax, axis: str, exponents, minor: bool = False) -> None:
    """Major ticks at the given powers of ten; no minor ticks unless asked."""
    a = ax.yaxis if axis == "y" else ax.xaxis
    a.set_major_locator(FixedLocator([10.0 ** e for e in exponents]))
    if not minor:
        a.set_minor_locator(NullLocator())


def finish(ax, title=None, xlabel=None, ylabel=None):
    if title:
        ax.set_title(title)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)


def sci(v: float, digits: int = 2) -> str:
    """Mantissa with `digits` significant digits times a power of ten, in mathtext."""
    mant, expo = f"{v:.{digits - 1}e}".split("e")
    return rf"${mant}{{\times}}10^{{{int(expo)}}}$"


# ----------------------------------------------------------------------------
# Layout and output
# ----------------------------------------------------------------------------
def pack(fig, axes, gap_w: float = 0.07, gap_h: float = 0.08, margin: float = 0.015,
         top: float = 0.0, bottom: float = 0.0, widths=None, iterations: int = 3) -> None:
    """Place a grid of axes so that no label, tick label, or title overlaps a neighbour.

    The figure keeps its size.  Gaps and margins are in inches; `top` reserves room
    above the panels for a legend; `widths` gives relative panel widths per column."""
    axes = np.atleast_2d(np.asarray(axes, dtype=object))
    nrows, ncols = axes.shape
    W, H = fig.get_size_inches()
    rel = np.ones(ncols) if widths is None else np.asarray(widths, dtype=float)
    for _ in range(iterations):
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        dpi = fig.dpi
        dec = {}
        for ax in axes.flat:
            tb, bb = ax.get_tightbbox(r), ax.get_window_extent(r)
            dec[ax] = ((bb.x0 - tb.x0) / dpi, (tb.x1 - bb.x1) / dpi, (bb.y0 - tb.y0) / dpi, (tb.y1 - bb.y1) / dpi)
        Lc = [max(dec[axes[i, j]][0] for i in range(nrows)) for j in range(ncols)]
        Rc = [max(dec[axes[i, j]][1] for i in range(nrows)) for j in range(ncols)]
        Bc = [max(dec[axes[i, j]][2] for j in range(ncols)) for i in range(nrows)]
        Tc = [max(dec[axes[i, j]][3] for j in range(ncols)) for i in range(nrows)]
        free_w = W - 2 * margin - sum(Lc) - sum(Rc) - gap_w * (ncols - 1)
        free_h = H - 2 * margin - top - bottom - sum(Bc) - sum(Tc) - gap_h * (nrows - 1)
        ws = free_w * rel / rel.sum()
        h = free_h / nrows
        xs, x = [], margin
        for j in range(ncols):
            x += Lc[j]
            xs.append(x)
            x += ws[j] + Rc[j] + gap_w
        ys, y = [], H - margin - top
        for i in range(nrows):
            y -= Tc[i] + h
            ys.append(y)
            y -= Bc[i] + gap_h
        for i in range(nrows):
            for j in range(ncols):
                axes[i, j].set_position([xs[j] / W, ys[i] / H, ws[j] / W, h / H])


def save(fig, path_without_suffix) -> None:
    """Save at the exact figure size (no tight bounding box): the size drawn is the size printed."""
    fig.savefig(f"{path_without_suffix}.pdf")
    fig.savefig(f"{path_without_suffix}.png", dpi=300)
    plt.close(fig)
