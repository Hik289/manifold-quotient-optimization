"""Figures for the ICML two-column layout.

core_losses_row.pdf   -- the five loss trajectories of the main comparison
                         (Cora, CiteSeer, SDF, Poisson PINN, matrix completion,
                         the column order of Table 1), drawn as one full-width
                         row from the bundled trajectories in main_plot_data.json.gz.
gauge_invariance.pdf  -- the twelve-gauge sensing control.  Every plotted value
                         is copied from the per-gauge table
                         (tab:fresh-gauge-cases in main.tex) and from the
                         vertical-energy column of tab:fresh-gauge in main.tex.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
METHODS = {"adamw": "AdamW", "sgdm": "SGD-M", "balance_only": "Balance-only", "quotientopt": "QuotientOpt"}
COLORS = {"adamw": "#596777", "sgdm": "#d79135", "balance_only": "#4d8cb5", "quotientopt": "#15803d"}
STYLES = {"adamw": "-", "sgdm": "--", "balance_only": ":", "quotientopt": "-"}
WIDTH = {"adamw": 1.15, "sgdm": 1.15, "balance_only": 1.3, "quotientopt": 1.8}

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "axes.titlesize": 8.5, "pdf.fonttype": 42, "ps.fonttype": 42,
})


def save(fig, name: str) -> None:
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.015)
    fig.savefig(FIG / f"{name}.png", dpi=240, bbox_inches="tight", pad_inches=0.015)
    plt.close(fig)


def core_row(data: dict) -> None:
    """Five panels in the column order of Table 1: Cora, CiteSeer, SDF, PINN, matrix completion."""
    fig, axes = plt.subplots(1, 5, figsize=(6.95, 1.80))
    fig.subplots_adjust(left=.052, right=.997, bottom=.235, top=.80, wspace=.43)
    titles = {"cora": "(a) Cora / GCN", "citeseer": "(b) CiteSeer / GCN", "sdf": "(c) SDF / SIREN",
              "pinn": "(d) Poisson / PINN", "matrix": "(e) Matrix completion"}
    
    ylabels = {"cora": "Validation CE", "citeseer": "Validation CE", "sdf": "Validation MSE",
               "pinn": "Validation MSE", "matrix": "Training MSE"}
    for ax, panel in zip(axes, ("cora", "citeseer", "sdf", "pinn", "matrix")):
        for method, label in METHODS.items():
            if panel == "pinn":
                records = [r for r in data["poisson"] if r["method"] == method]
            else:
                records = [r for r in data["core"] if r["panel"] == panel and r["method"] == method]
            assert len(records) == (3 if panel in ("cora", "sdf", "pinn") else 1)
            if len(records) == 3:
                for r in records:
                    ax.plot(r["epoch"], r["loss"], color=COLORS[method], alpha=.22, lw=.45)
                y = np.mean([r["loss"] for r in records], axis=0)
                x = records[0]["epoch"]
            else:
                x, y = records[0]["epoch"], records[0]["loss"]
            ax.plot(x, y, color=COLORS[method], ls=STYLES[method], lw=WIDTH[method], label=label,
                    zorder=4 if method == "quotientopt" else 2)
        ax.set_title(titles[panel], loc="left", pad=3)
        ax.set_ylabel(ylabels[panel], labelpad=1.5)
        ax.set_xlabel("Epoch", labelpad=1)
        if panel in ("sdf", "pinn", "matrix"):
            ax.set_yscale("log")
        if panel == "pinn":
            ax.set_ylim(1.0e-4, 1.2e-2)
            ax.set_yticks([1e-4, 1e-3, 1e-2])
        if panel == "matrix":
            ax.set_xscale("log")
        ax.grid(alpha=.16, lw=.5)
        ax.tick_params(length=2.5, pad=1.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, frameon=False, loc="upper center",
               bbox_to_anchor=(.53, 1.03), fontsize=8.5, handlelength=2.4, columnspacing=1.8)
    save(fig, "core_losses_row")


# Final product disagreement Delta_T for every prescribed gauge
# (tab:fresh-gauge-cases in main.tex).  None marks a recorded divergence.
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
# Mean update-direction vertical energy (tab:fresh-gauge in main.tex).
RHO = {"adamw": 1.35e-1, "sgdm": 5.65e-5, "balance_only": 1.91e-6, "quotientopt": 1.20e-14}
FAIL_Y = 8.0


def gauge_panel(ax, xs, table, xlabel, title, fail_x, identity=False):
    for method, label in METHODS.items():
        vals = table[method]
        x_ok = [x for x, v in zip(xs, vals) if v is not None]
        y_ok = [v for v in vals if v is not None]
        ax.plot(x_ok, y_ok, color=COLORS[method], ls=STYLES[method], lw=WIDTH[method],
                marker="o", ms=3.2 if method != "quotientopt" else 3.6,
                mfc="white" if method == "quotientopt" else COLORS[method], mew=.9,
                label=label, zorder=4 if method == "quotientopt" else 2)
        x_fail = [x for x, v in zip(xs, vals) if v is None]
        if x_fail:
            ax.scatter(x_fail, [FAIL_Y] * len(x_fail), marker="x", s=22, lw=1.1,
                       color=COLORS[method], zorder=5)
    ax.axhline(FAIL_Y, color="#999999", lw=.5, ls=(0, (1, 2)), zorder=1)
    ax.text(fail_x, FAIL_Y * 1.55, "SGD-M diverged", fontsize=6.8, color=COLORS["sgdm"],
            va="bottom", ha="center", bbox=dict(facecolor="white", edgecolor="none", pad=.6))
    if identity:
        ax.axvline(1.0, color="#999999", lw=.6, ls=(0, (2, 2)), zorder=1)
        ax.text(1.0, 1.2e-3, "identity", fontsize=6.8, color="#666666", va="center", ha="center",
                bbox=dict(facecolor="white", edgecolor="none", pad=.6))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(4e-8, 90)
    ax.set_yticks([1e-7, 1e-5, 1e-3, 1e-1, 1e1])
    ax.set_xlabel(xlabel, labelpad=1)
    ax.set_ylabel(r"Product disagreement $\Delta_T$", labelpad=2)
    ax.set_title(title, loc="left", pad=3)
    ax.grid(alpha=.16, lw=.5)
    ax.tick_params(length=2.5, pad=1.5)


def gauge_figure() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(6.95, 1.86),
                             gridspec_kw={"width_ratios": [1.12, 1.0, 0.92]})
    fig.subplots_adjust(left=.062, right=.995, bottom=.215, top=.80, wspace=.40)
    gauge_panel(axes[0], SCALAR_Q, SCALAR, r"Scalar gauge $Q=qI$:  $q$", "(a) Scalar gauges", 12.0, identity=True)
    gauge_panel(axes[1], DENSE_K, DENSE, r"Dense gauge:  $\kappa(Q)$", "(b) Dense gauges", 40.0)
    ax = axes[2]
    names = list(METHODS)
    vals = [RHO[m] for m in names]
    bars = ax.bar(range(4), vals, color=[COLORS[m] for m in names], width=.62, zorder=3)
    bars[3].set_hatch("")
    ax.set_yscale("log")
    ax.set_ylim(1e-16, 60)
    ax.set_yticks([1e-15, 1e-11, 1e-7, 1e-3])
    ax.set_xticks(range(4))
    ax.set_xticklabels(["AdamW", "SGD-M", "Balance", "Ours"], fontsize=7.5)
    for i, v in enumerate(vals):
        mant, expo = f"{v:.2e}".split("e")
        ax.text(i, v * 2.6, rf"${mant}{{\times}}10^{{{int(expo)}}}$", ha="center", va="bottom", fontsize=6.6)
    ax.set_ylabel(r"Vertical energy $\bar\vartheta_{\mathrm{upd}}$", labelpad=2)
    ax.set_title("(c) Vertical update energy", loc="left", pad=3)
    ax.grid(axis="y", alpha=.16, lw=.5, zorder=0)
    ax.tick_params(length=2.5, pad=1.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, frameon=False, loc="upper center",
               bbox_to_anchor=(.53, 1.03), fontsize=8.5, handlelength=2.4, columnspacing=1.8)
    save(fig, "gauge_invariance")


if __name__ == "__main__":
    with gzip.open(Path(__file__).with_name("main_plot_data.json.gz"), "rt", encoding="utf-8") as fh:
        payload = json.load(fh)
    core_row(payload)
    gauge_figure()
    print("wrote core_losses_row.pdf and gauge_invariance.pdf to", FIG)
