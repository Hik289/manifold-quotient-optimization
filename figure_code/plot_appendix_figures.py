"""Appendix experiment figures, drawn in the style of the main-text figures.

Every curve comes from appendix_plot_data.json.gz in this folder, which holds
the plotted run records.  With --rebuild, the bundle is first regenerated from
the run records that the campaigns write under experiments/full_proposal.  Nothing is smoothed
or truncated except where an axis limit is stated.  Fonts, colours, line
styles and widths match plot_icml_figures.py.

    python3 figure_code/plot_appendix_figures.py            # from the bundle
    python3 figure_code/plot_appendix_figures.py --rebuild  # from raw records

app_joint_curves.pdf     joint tuning study: validation loss of the run that
                         each method selects on validation loss (CiteSeer,
                         SDF, matrix completion).
app_joint_envelopes.pdf  joint tuning study: validation envelopes on the SDF
                         and matrix completion, and the first 250 epochs of
                         the matrix-completion runs that reach 1e-4 first.
app_initializations.pdf  held-out loss of every run of the initialization
                         study (Cora, SDF, PINN), one marker per initialization.
app_gauge_worst.pdf      gauge control: largest training loss over the twelve
                         gauges at each update, and the vertical energy of the
                         update direction averaged over the finished runs.
app_cora_selected.pdf    Cora runs selected by validation accuracy:
                         validation and training cross-entropy.
cora_all_lr_loss.pdf     validation cross-entropy of every Cora run, one panel
                         per learning rate.
"""

from __future__ import annotations

import gzip
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "figures"
FIG.mkdir(exist_ok=True)
BUNDLE = HERE / "appendix_plot_data.json.gz"
EXP = HERE.parent / "experiments" / "full_proposal"   # run records written by the campaigns

METHODS = {"adamw": "AdamW", "sgdm": "SGD-M", "balance_only": "Balance-only", "quotientopt": "QuotientOpt"}
COLORS = {"adamw": "#596777", "sgdm": "#d79135", "balance_only": "#4d8cb5", "quotientopt": "#15803d"}
STYLES = {"adamw": "-", "sgdm": "--", "balance_only": ":", "quotientopt": "-"}
WIDTH = {"adamw": 1.15, "sgdm": 1.15, "balance_only": 1.3, "quotientopt": 1.8}
TARGET = "#8a8a8a"
JOINT_TASKS = ("citeseer_gcn", "sdf_siren", "completion128_r8")
CORA_LRS = [3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2]

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "axes.titlesize": 8.5, "pdf.fonttype": 42, "ps.fonttype": 42,
})


# --------------------------------------------------------------------------
# Data: extraction from the raw run records, and the bundled copy
# --------------------------------------------------------------------------
def _num(v):
    v = float(v)
    return float(f"{v:.6g}") if math.isfinite(v) else None


def _arr(values):
    return [_num(v) for v in values]


def _rows(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines()]


def _first_hit(curve, a):
    return next((i for i, v in enumerate(curve) if v is not None and v <= a), None)


def extract(exp: Path) -> dict:
    """Read every plotted curve from the raw run records of the experiment folder."""
    progress = json.loads((exp / "new_task_combined/progress.json").read_text())
    initial = json.loads((exp / "new_task_campaign_v1/initial_metrics.json").read_text())
    summary = json.loads((exp / "evidence/summary.json").read_text())

    def joint_path(r):
        return exp / r.get("artifact_directory", "new_task_campaign_v1") / "runs" / r["run_id"] / "trajectory.jsonl"

    D = {"joint_curves": {}, "joint_epochs": {}, "envelopes": {}, "completion_detail": {},
         "completion_initial_mse": initial["completion128_r8"]["validation"]["mse"],
         "gauge": {}, "cora_selected": {}, "cora_all_lr": {}}
    # the run that each method selects in the joint study
    for task in JOINT_TASKS:
        block = progress["tasks"][task]
        D["joint_epochs"][task] = block["task"]["epochs"]
        D["joint_curves"][task] = {}
        for m in METHODS:
            sel = block["selected"][m]
            rows = _rows(joint_path(sel))
            assert len(rows) == block["task"]["epochs"]
            key = sel["selection_key"]
            D["joint_curves"][task][m] = {"epoch": [r["epoch"] for r in rows],
                                          "value": _arr(r["validation"][key] for r in rows)}
    # validation envelopes over the 13 settings (finite prefixes of stopped runs count)
    for task in ("sdf_siren", "completion128_r8"):
        T = progress["tasks"][task]["task"]["epochs"]
        scale = initial[task]["validation"]["mse"]
        D["envelopes"][task] = {}
        for m in METHODS:
            recs = [r for r in progress["records"]
                    if r["config"]["task_name"] == task and r["config"]["method"] == m]
            assert len(recs) == 13, (task, m, len(recs))
            curves, per_run = [], []
            for rec in recs:
                path = exp / rec["artifact_directory"] / "runs" / rec["run_id"] / "trajectory.jsonl"
                values = np.full(T + 1, np.inf)
                values[0] = 1.0
                for row in (_rows(path) if path.exists() else []):
                    v = row["validation"]["mse"] / scale
                    if math.isfinite(v):
                        values[row["epoch"]] = v
                best = np.minimum.accumulate(values)
                curves.append(best)
                per_run.append((rec, list(best)))
            D["envelopes"][task][m] = _arr(np.min(curves, axis=0))
            if task == "completion128_r8":
                cands = [(_first_hit(b, 1e-4), rec["config"]["lr"], rec) for rec, b in per_run
                         if _first_hit(b, 1e-4) is not None]
                if cands:
                    hit, _, rec = min(cands, key=lambda c: c[:2])
                else:
                    rec, hit = progress["tasks"][task]["selected"][m], None
                rows = [r for r in _rows(joint_path(rec)) if r["epoch"] <= 250]
                D["completion_detail"][m] = {"epoch": [r["epoch"] for r in rows], "hit": hit,
                                             "value": _arr(r["validation"]["mse"] / scale for r in rows)}
    # gauge control
    for m in METHODS:
        recs = [r for r in summary["gauge_runs"] if r["config"]["method"] == m]
        assert len(recs) == 12
        losses, energy = [], []
        for rec in recs:
            if rec["status"] != "complete":
                continue
            rows = _rows(exp / "runs" / rec["run_id"] / "trajectory.jsonl")
            assert len(rows) == 1000
            losses.append([r["train_loss"] for r in rows])
            energy.append([r["vertical_energy_ratio"] for r in rows])
        D["gauge"][m] = {"finished": len(losses), "energy": _arr(np.mean(energy, axis=0)),
                         "worst": _arr(np.max(losses, axis=0)) if len(losses) == 12 else None}
    # Cora: the runs selected by validation accuracy, and every learning rate
    for m in METHODS:
        sel = summary["graph_selected"][m]
        assert sel["config"]["lr"] == .01
        rows = _rows(exp / "runs" / sel["run_id"] / "trajectory.jsonl")
        assert [r["epoch"] for r in rows] == list(range(1, 1001))
        D["cora_selected"][m] = {"validation": _arr(r["validation"]["loss"] for r in rows),
                                 "train": _arr(r["train_loss"] for r in rows)}
    runs = {(r["config"]["method"], r["config"]["lr"]): r for r in summary["graph_runs"]}
    for m in METHODS:
        D["cora_all_lr"][m] = {}
        for lr in CORA_LRS:
            key = min((q for q in runs if q[0] == m), key=lambda q: abs(q[1] - lr) / lr)
            assert abs(key[1] - lr) / lr < 1e-6
            rows = _rows(exp / "runs" / runs[key]["run_id"] / "trajectory.jsonl")
            D["cora_all_lr"][m][f"{lr:g}"] = _arr(z["validation"]["loss"] for z in rows)
    return D


def load_data(rebuild: bool) -> dict:
    if rebuild:
        data = extract(EXP)
        with gzip.open(BUNDLE, "wt", encoding="utf-8") as fh:
            json.dump(data, fh, separators=(",", ":"))
        return data
    with gzip.open(BUNDLE, "rt", encoding="utf-8") as fh:
        return json.load(fh)


def A(values):
    return np.array([np.nan if v is None else v for v in values], dtype=float)


# --------------------------------------------------------------------------
# Drawing helpers
# --------------------------------------------------------------------------
def save(fig, name: str) -> None:
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.015)
    fig.savefig(FIG / f"{name}.png", dpi=240, bbox_inches="tight", pad_inches=0.015)
    plt.close(fig)


def style_axis(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", pad=3)
    ax.set_xlabel(xlabel, labelpad=1)
    ax.set_ylabel(ylabel, labelpad=2)
    ax.grid(alpha=.16, lw=.5)
    ax.tick_params(length=2.5, pad=1.5)


def top_legend(fig, y: float = 1.03) -> None:
    handles = [Line2D([], [], color=COLORS[m], ls=STYLES[m], lw=WIDTH[m]) for m in METHODS]
    fig.legend(handles, list(METHODS.values()), ncol=4, frameon=False, loc="upper center",
               bbox_to_anchor=(.53, y), fontsize=8.5, handlelength=2.4, columnspacing=1.8)


def floor_band(ax, lo, hi):
    """Shade the range below the numerical floor, where differences are not interpreted."""
    ax.axhspan(lo, hi, color="#eeeeee", lw=0, zorder=0)
    ax.text(.03, lo * 2.2, "numerical floor", fontsize=6.8, color="#7a7a7a", ha="left", va="bottom",
            transform=ax.get_yaxis_transform(), zorder=1)


def plot_method(ax, method, x, y, **kw):
    ax.plot(x, y, color=COLORS[method], ls=STYLES[method], lw=WIDTH[method],
            zorder=4 if method == "quotientopt" else 2, **kw)


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def joint_curves(D) -> None:
    panels = [("citeseer_gcn", "(a) CiteSeer / GCN", "Validation CE"),
              ("sdf_siren", "(b) SDF / SIREN", "Validation MSE"),
              ("completion128_r8", "(c) Matrix completion", "Validation MSE")]
    fig, axes = plt.subplots(1, 3, figsize=(6.95, 1.82))
    fig.subplots_adjust(left=.062, right=.995, bottom=.235, top=.80, wspace=.30)
    for ax, (task, title, ylabel) in zip(axes, panels):
        for m in METHODS:
            c = D["joint_curves"][task][m]
            plot_method(ax, m, c["epoch"], A(c["value"]))
        if task != "citeseer_gcn":
            ax.set_yscale("log")
        ax.set_xlim(0, D["joint_epochs"][task])
        style_axis(ax, title, "Epoch", ylabel)
    floor_band(axes[2], 1e-18, 1e-14)
    axes[2].set_ylim(1e-18, 1e-2)
    axes[2].set_yticks([1e-16, 1e-12, 1e-8, 1e-4])
    top_legend(fig)
    save(fig, "app_joint_curves")


def joint_envelopes(D) -> dict:
    fig, axes = plt.subplots(1, 3, figsize=(6.95, 1.82))
    fig.subplots_adjust(left=.062, right=.995, bottom=.235, top=.80, wspace=.30)
    hits = {}
    for ax, task, title in ((axes[0], "sdf_siren", "(a) SDF envelope"),
                            (axes[1], "completion128_r8", "(b) Matrix-completion envelope")):
        hits[task] = {}
        for m in METHODS:
            curve = A(D["envelopes"][task][m])
            x = np.arange(len(curve))
            plot_method(ax, m, x[1:], np.maximum(curve, 1e-15)[1:])
            hits[task][m] = {str(a): _first_hit(list(curve), a) for a in (1e-4, 1e-6)}
        for a in (1e-4, 1e-6):
            ax.axhline(a, color=TARGET, lw=.6, ls=(0, (1, 2)), zorder=1)
        ax.set_yscale("log")
        ax.set_xlim(0, len(curve) - 1)
        style_axis(ax, title, "Epoch", "Relative validation MSE")
    axes[0].set_ylim(3e-5, 1.5)
    axes[1].set_ylim(5e-16, 3)
    axes[1].set_yticks([1e-15, 1e-10, 1e-5, 1e0])
    floor_band(axes[1], 5e-16, 1e-14 / D["completion_initial_mse"])
    ax = axes[2]
    for m in METHODS:
        c = D["completion_detail"][m]
        ep, val = np.array(c["epoch"]), A(c["value"])
        plot_method(ax, m, ep, val)
        if c["hit"] is not None:
            j = int(np.where(ep == c["hit"])[0][0])
            ax.scatter([c["hit"]], [val[j]], s=16, color=COLORS[m], zorder=6, edgecolor="white", linewidth=.5)
    ax.axhline(1e-4, color=TARGET, lw=.6, ls=(0, (1, 2)), zorder=1)
    ax.set_yscale("log")
    ax.set_xlim(0, 250)
    ax.set_ylim(1e-6, 3)
    style_axis(ax, "(c) Completion, first 250 epochs", "Epoch", "Relative validation MSE")
    top_legend(fig)
    save(fig, "app_joint_envelopes")
    return hits


# Held-out loss of every run of the initialization study: the values of the
# per-run tables tab:initialization-all and tab:poisson-initializations.
INIT = {
    "cora": {"adamw": [1.05, 1.15, 1.21], "sgdm": [0.86, 0.83, 0.94],
             "balance_only": [0.86, 0.84, 0.94], "quotientopt": [0.86, 0.84, 0.94]},
    "sdf": {"adamw": [6.03, 6.37, 6.25], "sgdm": [24.2, 33.2, 21.2],
            "balance_only": [1.18, 1.10, 1.25], "quotientopt": [1.39, 0.884, 1.04]},
    "pinn": {"adamw": [6.14, 5.88, 6.47], "sgdm": [7.78, 6.44, 7.45],
             "balance_only": [5.02, 4.66, 5.26], "quotientopt": [4.99, 4.66, 5.26]},
}


def initializations() -> None:
    panels = [("cora", "(a) Cora / GCN", "Test CE", False),
              ("sdf", "(b) SDF / SIREN", r"Test MSE ($\times10^{-5}$)", True),
              ("pinn", "(c) Poisson / PINN", r"Test error ($\times10^{-2}$)", False)]
    fig, axes = plt.subplots(1, 3, figsize=(6.95, 1.72))
    fig.subplots_adjust(left=.062, right=.995, bottom=.16, top=.80, wspace=.30)
    markers = ["o", "s", "^"]
    for ax, (task, title, ylabel, logy) in zip(axes, panels):
        for i, m in enumerate(METHODS):
            vals = INIT[task][m]
            mean = float(np.mean(vals))
            ax.plot([i - .26, i + .26], [mean, mean], color=COLORS[m], lw=2.0, zorder=3, solid_capstyle="butt")
            for k, v in enumerate(vals):
                ax.scatter(i + (k - 1) * .13, v, marker=markers[k], s=17, zorder=4,
                           facecolor="white" if m != "quotientopt" else COLORS[m],
                           edgecolor=COLORS[m], linewidth=.9)
        if logy:
            ax.set_yscale("log")
        ax.set_xticks(range(4))
        ax.set_xticklabels(["AdamW", "SGD-M", "Balance", "Ours"], fontsize=7.5)
        ax.set_xlim(-.6, 3.6)
        ax.set_title(title, loc="left", pad=3)
        ax.set_ylabel(ylabel, labelpad=2)
        ax.grid(axis="y", alpha=.16, lw=.5)
        ax.tick_params(length=2.5, pad=1.5)
    handles = [Line2D([], [], color="#555555", marker=mk, ls="none", mfc="white", mec="#555555", ms=4.2)
               for mk in markers] + [Line2D([], [], color="#555555", lw=2.0)]
    fig.legend(handles, ["Initialization 1", "Initialization 2", "Initialization 3", "Mean"], ncol=4,
               frameon=False, loc="upper center", bbox_to_anchor=(.53, 1.03), fontsize=8.5,
               handlelength=1.6, columnspacing=1.8)
    save(fig, "app_initializations")


def gauge_worst(D) -> dict:
    fig, axes = plt.subplots(1, 2, figsize=(6.95, 1.82))
    fig.subplots_adjust(left=.062, right=.995, bottom=.235, top=.80, wspace=.22)
    peaks = {}
    for m in METHODS:
        g = D["gauge"][m]
        plot_method(axes[1], m, range(1, 1001), A(g["energy"]))
        if g["worst"] is None:          # SGD-M diverges under five gauges
            peaks[m] = None
            continue
        worst = A(g["worst"])
        peaks[m] = float(np.nanmax(worst))
        plot_method(axes[0], m, range(1, 1001), worst)
    for ax in axes:
        ax.set_yscale("log")
        ax.set_xlim(0, 1000)
        ax.set_xticks([0, 250, 500, 750, 1000])
    axes[0].set_yticks([1, 10, 100, 1000])
    axes[0].set_yticklabels(["1", "10", "$10^{2}$", "$10^{3}$"])
    axes[1].set_ylim(3e-16, 3)
    axes[1].set_yticks([1e-15, 1e-11, 1e-7, 1e-3])
    style_axis(axes[0], "(a) Worst training loss over the gauges", "Update", "Training loss")
    style_axis(axes[1], "(b) Vertical energy of the update", "Update", r"Mean $\vartheta$ over gauges")
    top_legend(fig)
    save(fig, "app_gauge_worst")
    return peaks


def cora_selected(D) -> dict:
    fig, axes = plt.subplots(1, 2, figsize=(6.95, 1.82))
    fig.subplots_adjust(left=.062, right=.995, bottom=.235, top=.80, wspace=.22)
    final = {}
    for m in METHODS:
        c = D["cora_selected"][m]
        plot_method(axes[0], m, range(1, 1001), A(c["validation"]))
        plot_method(axes[1], m, range(1, 1001), A(c["train"]))
        final[m] = (c["validation"][-1], c["train"][-1])
    axes[1].set_yscale("log")
    for ax in axes:
        ax.set_xlim(0, 1000)
        ax.set_xticks([0, 250, 500, 750, 1000])
    style_axis(axes[0], "(a) Validation cross-entropy", "Epoch", "Validation CE")
    style_axis(axes[1], "(b) Training cross-entropy", "Epoch", "Training CE")
    top_legend(fig)
    save(fig, "app_cora_selected")
    return final


def cora_all_lr(D) -> None:
    lab = {3e-5: r"$3\cdot10^{-5}$", 1e-4: r"$10^{-4}$", 3e-4: r"$3\cdot10^{-4}$",
           1e-3: r"$10^{-3}$", 3e-3: r"$3\cdot10^{-3}$", 1e-2: r"$10^{-2}$"}
    fig, axes = plt.subplots(2, 3, figsize=(6.95, 2.72), sharex=True, sharey=True)
    fig.subplots_adjust(left=.062, right=.995, bottom=.13, top=.875, wspace=.10, hspace=.40)
    for k, (ax, lr) in enumerate(zip(axes.flat, CORA_LRS)):
        for m in METHODS:
            y = A(D["cora_all_lr"][m][f"{lr:g}"])
            plot_method(ax, m, range(1, len(y) + 1), y)
        ax.set_xlim(0, 1000)
        ax.set_ylim(0, 8.4)
        ax.set_xticks([0, 500, 1000])
        ax.set_title(f"({'abcdef'[k]}) learning rate " + lab[lr], loc="left", pad=3)
        ax.grid(alpha=.16, lw=.5)
        ax.tick_params(length=2.5, pad=1.5)
        if k % 3 == 0:
            ax.set_ylabel("Validation CE", labelpad=2)
        if k >= 3:
            ax.set_xlabel("Epoch", labelpad=1)
    top_legend(fig, y=1.01)
    save(fig, "cora_all_lr_loss")


if __name__ == "__main__":
    data = load_data(rebuild="--rebuild" in sys.argv)
    joint_curves(data)
    hits = joint_envelopes(data)
    initializations()
    peaks = gauge_worst(data)
    final = cora_selected(data)
    cora_all_lr(data)
    print("first hitting epochs", json.dumps(hits))
    print("worst-gauge peaks", peaks)
    print("Cora final (validation CE, training CE)", final)
