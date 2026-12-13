"""Main-text figures for the ICML two-column layout, in the shared style of figstyle.py.

core_losses_row.pdf   -- Figure 2: the loss trajectories of the main comparison
                         (Cora, CiteSeer, SDF, Poisson PINN, matrix completion,
                         the column order of Table 2), drawn from the bundled
                         trajectories in main_plot_data.json.gz.  Lines are the
                         mean over the three initializations of Cora, the SDF,
                         and the PINN, and bands their range; on the SDF and the
                         PINN, where the validation loss jumps from epoch to
                         epoch, every run is first smoothed by a centred
                         41-epoch running median.  Nothing else is smoothed.
gauge_invariance.pdf  -- Figure 3: the twelve-gauge sensing control.  Every plotted
                         value is copied from the two gauge-control tables in
                         Appendix P of the paper: the per-gauge disagreements and
                         the vertical-energy column of the summary.

Both figures are drawn at the width and aspect ratio they have in the paper.

    python3 figure_code/plot_icml_figures.py              # writes to figures/
    python3 figure_code/plot_icml_figures.py --out DIR    # writes elsewhere
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np
from matplotlib.ticker import FixedLocator, NullLocator

from figstyle import (COLOR, METHODS, REF, MUTED, SHORT, TEXTWIDTH, INK, band, curve, decades,
                      diverged_handle, finish, pack, plt, running_median, save, sci, top_legend)

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else ROOT / "figures"
CORE_ASPECT = 4.084381313085365      # width / height of Figure 2 on the page
GAUGE_ASPECT = 3.902853828895144     # width / height of Figure 3 on the page
SMOOTH = 41                          # running-median window (epochs) on the SDF and the PINN


# ----------------------------------------------------------------------------
# Figure 2: training curves of the runs in Table 2
# ----------------------------------------------------------------------------
def core_row(data: dict) -> None:
    panels = ("cora", "citeseer", "sdf", "pinn", "matrix")
    titles = {"cora": "(a) Cora / GCN", "citeseer": "(b) CiteSeer / GCN", "sdf": "(c) SDF / SIREN",
              "pinn": "(d) Poisson / PINN", "matrix": "(e) Matrix completion"}
    ylabels = {"cora": "Validation CE", "citeseer": "Validation CE", "sdf": "Validation MSE",
               "pinn": "Validation MSE", "matrix": "Training MSE"}
    fig, axes = plt.subplots(1, 5, figsize=(TEXTWIDTH, TEXTWIDTH / CORE_ASPECT))
    for ax, panel in zip(axes, panels):
        log_x = panel == "matrix"
        for m in METHODS:
            if panel == "pinn":
                records = [r for r in data["poisson"] if r["method"] == m]
            else:
                records = [r for r in data["core"] if r["panel"] == panel and r["method"] == m]
            assert len(records) == (3 if panel in ("cora", "sdf", "pinn") else 1)
            x = np.asarray(records[0]["epoch"], dtype=float)
            runs = np.array([r["loss"] for r in records], dtype=float)
            assert all(r["epoch"] == records[0]["epoch"] for r in records)
            if panel in ("sdf", "pinn"):
                runs = np.array([running_median(y, SMOOTH) for y in runs])
            if len(runs) == 3:
                band(ax, m, x, runs.min(0), runs.max(0))
            curve(ax, m, x, runs.mean(0), n_markers=6, log_x=log_x)
        finish(ax, titles[panel], "Epoch", ylabels[panel])
        if panel in ("sdf", "pinn", "matrix"):
            ax.set_yscale("log")
        if panel == "sdf":
            decades(ax, "y", [-5, -4, -3, -2, -1])
        if panel == "pinn":
            ax.set_ylim(1.0e-4, 1.2e-2)
            decades(ax, "y", [-4, -3, -2])
        if panel == "matrix":
            ax.set_xscale("log")
            ax.set_xlim(0.8, 2600)
            decades(ax, "x", [0, 1, 2, 3])
            ax.set_ylim(2e-15, 5)
            decades(ax, "y", [-14, -10, -6, -2])
        else:
            ax.set_xlim(-0.03 * x[-1], 1.03 * x[-1])
            ax.set_xticks([0, x[-1] / 2, x[-1]])
            ax.set_xticklabels([0, int(x[-1] / 2), int(x[-1])])
    pack(fig, axes, gap_w=0.075, top=0.165)
    top_legend(fig)
    save(fig, OUT / "core_losses_row")


# ----------------------------------------------------------------------------
# Figure 3: the twelve-gauge sensing control
# ----------------------------------------------------------------------------
# Final product disagreement Delta_T for every prescribed gauge
# (per-gauge table in Appendix P of the paper).  None marks a recorded divergence.
SCALAR_Q = [1e-3, 1e-2, 1e-1, 1e1, 1e2, 1e3]          # q = 1 is the identity gauge
SCALAR = {
    "adamw":        [1.07, 9.30e-1, 2.68e-1, 4.47e-2, 2.99e-1, 8.86e-1],
    "sgdm":         [None, None, 8.71e-1, 3.63e-1, 8.86e-1, None],
    "balance_only": [1.28e-5, 1.36e-5, 1.14e-5, 1.60e-5, 1.50e-5, 1.72e-5],
    "quotientopt":  [1.41e-5, 1.50e-5, 2.03e-5, 2.35e-5, 1.97e-5, 1.98e-5],
}
DENSE_K = [1e0, 1e1, 1e2, 1e3, 1e4]
DENSE = {
    "adamw":        [2.82e-2, 3.48e-2, 6.88e-2, 2.47e-1, 9.35e-1],
    "sgdm":         [5.62e-7, 2.67e-1, 2.92e-1, None, None],
    "balance_only": [1.79e-5, 1.46e-5, 2.47e-5, 2.44e-5, 5.40e-5],
    "quotientopt":  [2.14e-5, 1.55e-5, 2.40e-5, 2.88e-5, 5.20e-5],
}
# Mean update-direction vertical energy (gauge-control summary in Appendix P of the paper).
RHO = {"adamw": 1.35e-1, "sgdm": 5.65e-5, "balance_only": 1.91e-6, "quotientopt": 1.20e-14}
CEIL = 20.0          # where a diverged run is drawn (the "div." row)
BALANCED = 1e-4      # both balanced methods stay below this disagreement (Section 5.2)


def gauge_panel(ax, xs, table, xlabel, title, ylabel=None, identity=False):
    from figstyle import DASH, LW, MARKER, MSIZE, ZORDER, LABEL
    for m in METHODS:
        vals = table[m]
        x_ok = [x for x, v in zip(xs, vals) if v is not None]
        y_ok = [v for v in vals if v is not None]
        ax.plot(x_ok, y_ok, color=COLOR[m], ls=DASH[m], lw=LW[m], marker=MARKER[m], ms=MSIZE[m] + 0.7,
                mfc=COLOR[m], mec="white", mew=0.5, zorder=ZORDER[m], label=LABEL[m])
        x_fail = [x for x, v in zip(xs, vals) if v is None]
        if x_fail:
            ax.plot(x_fail, [CEIL] * len(x_fail), ls="none", marker="x", ms=4.4, mew=1.1,
                    color=COLOR[m], zorder=8)
    ax.axhline(CEIL, color=REF, lw=0.6, ls=(0, (1, 2)), zorder=1)
    ax.axhspan(1e-9, BALANCED, color=COLOR["quotientopt"], alpha=0.07, lw=0, zorder=0)
    ax.text(0.975, 6.5e-8, r"$\Delta_T<10^{-4}$", fontsize=6.0, color=MUTED, ha="right", va="bottom",
            transform=ax.get_yaxis_transform())
    if identity:
        ax.axvline(1.0, color=REF, lw=0.6, ls=(0, (3, 2)), zorder=1)
        ax.text(1.0, 2.2e-3, "identity", fontsize=5.9, color=MUTED, ha="center", va="center", rotation=90,
                bbox=dict(fc="white", ec="none", pad=0.4))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(4e-8, 60)
    ax.yaxis.set_major_locator(FixedLocator([1e-7, 1e-5, 1e-3, 1e-1, CEIL]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels([r"$10^{-7}$", r"$10^{-5}$", r"$10^{-3}$", r"$10^{-1}$", "div."])
    finish(ax, title, xlabel, ylabel)


def gauge_figure() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(TEXTWIDTH, TEXTWIDTH / GAUGE_ASPECT))
    gauge_panel(axes[0], SCALAR_Q, SCALAR, r"Scalar gauge $Q=qI$:  $q$", "(a) Scalar gauges",
                ylabel=r"Product disagreement $\Delta_T$", identity=True)
    decades(axes[0], "x", [-3, -2, -1, 0, 1, 2, 3])
    axes[0].set_xticklabels([r"$10^{-3}$", "", r"$10^{-1}$", r"$1$", r"$10^{1}$", "", r"$10^{3}$"])
    axes[0].set_xlim(4e-4, 2.5e3)
    gauge_panel(axes[1], DENSE_K, DENSE, r"Dense gauge:  $\kappa(Q)$", "(b) Dense gauges")
    decades(axes[1], "x", [0, 1, 2, 3, 4])
    axes[1].set_xticklabels([r"$1$", r"$10$", r"$10^{2}$", r"$10^{3}$", r"$10^{4}$"])
    axes[1].set_xlim(0.45, 2.2e4)
    axes[1].tick_params(labelleft=False)

    ax = axes[2]
    vals = [RHO[m] for m in METHODS]
    bottom = 1e-17
    ax.bar(range(4), [v - bottom for v in vals], bottom=bottom, width=0.6, zorder=3,
           color=[COLOR[m] for m in METHODS], edgecolor="white", linewidth=0.6)
    for i, v in enumerate(vals):
        ax.text(i, v * 2.2, sci(v), ha="center", va="bottom", fontsize=5.8, color=INK, zorder=4)
    # the projection lowers the vertical energy of balance-only by eight orders of magnitude
    hi, lo = RHO["balance_only"], RHO["quotientopt"] * 500   # the arrow stops above the value label
    ax.plot([2.3, 3.3], [hi, hi], color=INK, lw=0.45, ls=(0, (1, 1.3)), zorder=5)
    ax.annotate("", xy=(3.0, lo), xytext=(3.0, hi),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.6, mutation_scale=5, shrinkA=0, shrinkB=0),
                zorder=5)
    ax.text(3.09, np.sqrt(hi * lo), r"$\times10^{-8}$", rotation=90, ha="left", va="center",
            fontsize=5.9, color=INK, zorder=5)
    ax.set_yscale("log")
    ax.set_ylim(bottom, 3e2)
    decades(ax, "y", [-15, -11, -7, -3, 1])
    ax.set_xticks(range(4))
    ax.set_xticklabels([SHORT[m] for m in METHODS])
    ax.set_xlim(-0.55, 3.55)
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis="x", length=0)
    finish(ax, "(c) Vertical update energy", None, r"Vertical energy $\bar\vartheta_{\mathrm{upd}}$")

    pack(fig, axes, gap_w=0.11, top=0.165, widths=[1.12, 1.0, 1.0])
    top_legend(fig, extra=[(diverged_handle(), "SGD-M diverged")], columnspacing=1.4)
    save(fig, OUT / "gauge_invariance")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with gzip.open(Path(__file__).with_name("main_plot_data.json.gz"), "rt", encoding="utf-8") as fh:
        payload = json.load(fh)
    core_row(payload)
    gauge_figure()
    print("wrote core_losses_row.pdf and gauge_invariance.pdf to", OUT)
