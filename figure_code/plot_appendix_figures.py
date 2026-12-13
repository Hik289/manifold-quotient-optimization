"""Appendix experiment figures, drawn in the shared style of figstyle.py.

Every curve comes from appendix_plot_data.json.gz in this folder, which holds
the plotted run records.  With --rebuild, the bundle is first regenerated from
the run records that the campaigns write under experiments/full_proposal (or
under the folder given by --exp PATH).  Nothing is smoothed
or truncated except where an axis limit is stated.  Colours, line styles,
markers, and fonts are those of figstyle.py, as in the main-text figures.

    python3 figure_code/plot_appendix_figures.py            # from the bundle
    python3 figure_code/plot_appendix_figures.py --rebuild  # from raw records
    python3 figure_code/plot_appendix_figures.py --out DIR  # write elsewhere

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

import numpy as np
from matplotlib.ticker import FixedLocator, NullLocator

from figstyle import (COLOR, DASH, INK, LW, MARKER, METHODS, MSIZE, MUTED, REF, SHORT, TEXTWIDTH, ZORDER,
                      curve, decades, finish, floor_band, note, pack, plt, save, top_legend)

HERE = Path(__file__).resolve().parent
FIG = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else HERE.parent / "figures"
BUNDLE = HERE / "appendix_plot_data.json.gz"
EXP = (Path(sys.argv[sys.argv.index("--exp") + 1]) if "--exp" in sys.argv
       else HERE.parent / "experiments" / "full_proposal")   # run records written by the campaigns

JOINT_TASKS = ("citeseer_gcn", "sdf_siren", "completion128_r8")
CORA_LRS = [3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
ROW_HEIGHT = 2.0          # inches, one row of panels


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
        if not (EXP / "evidence" / "summary.json").exists():
            sys.exit(f"--rebuild needs the run records in {EXP}: run the campaigns and collect them first")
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
def target_line(ax, a, label=None, x=0.02, ha="left", below=False):
    """A fine validation target, dotted, with its value written just above (or below) the line."""
    ax.axhline(a, color=REF, lw=0.6, ls=(0, (1, 2)), zorder=1)
    if label:
        ax.text(x, a / 1.35 if below else a * 1.35, label, fontsize=5.9, color=MUTED, ha=ha,
                va="top" if below else "bottom", transform=ax.get_yaxis_transform(), zorder=2)


def epoch_axis(ax, T, step=None):
    ax.set_xlim(0, T)
    step = step or T // 4
    ax.set_xticks(list(range(0, T + 1, step)))


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def joint_curves(D) -> None:
    panels = [("citeseer_gcn", "(a) CiteSeer / GCN", "Validation CE"),
              ("sdf_siren", "(b) SDF / SIREN", "Validation MSE"),
              ("completion128_r8", "(c) Matrix completion", "Validation MSE")]
    fig, axes = plt.subplots(1, 3, figsize=(TEXTWIDTH, ROW_HEIGHT))
    for ax, (task, title, ylabel) in zip(axes, panels):
        for m in METHODS:
            c = D["joint_curves"][task][m]
            thin = {} if task == "citeseer_gcn" else {"lw": 0.75 * LW[m]}
            curve(ax, m, c["epoch"], A(c["value"]), n_markers=7, **thin)
        if task != "citeseer_gcn":
            ax.set_yscale("log")
        epoch_axis(ax, D["joint_epochs"][task])
        finish(ax, title, "Epoch", ylabel)
    axes[0].set_yticks([5, 10, 15])
    decades(axes[1], "y", [-5, -4, -3, -2, -1])
    floor_band(axes[2], 1e-18, 1e-14, x=0.03, ha="left", y=2.5e-18)
    axes[2].set_ylim(1e-18, 1e-2)
    decades(axes[2], "y", [-16, -12, -8, -4])
    pack(fig, axes, gap_w=0.12, top=0.17)
    top_legend(fig)
    save(fig, FIG / "app_joint_curves")


def joint_envelopes(D) -> dict:
    fig, axes = plt.subplots(1, 3, figsize=(TEXTWIDTH, ROW_HEIGHT))
    hits = {}
    for ax, task, title in ((axes[0], "sdf_siren", "(a) SDF envelope"),
                            (axes[1], "completion128_r8", "(b) Matrix-completion envelope")):
        hits[task] = {}
        for m in METHODS:
            env = A(D["envelopes"][task][m])
            x = np.arange(len(env))
            curve(ax, m, x[1:], np.maximum(env, 1e-15)[1:], n_markers=7)
            hits[task][m] = {str(a): _first_hit(list(env), a) for a in (1e-4, 1e-6)}
        ax.set_yscale("log")
        epoch_axis(ax, len(env) - 1)
        finish(ax, title, "Epoch", "Relative validation MSE")
    target_line(axes[0], 1e-4, r"$10^{-4}$", x=0.03)
    axes[0].set_ylim(3e-5, 1.5)
    decades(axes[0], "y", [-4, -3, -2, -1, 0])
    for a, lab in ((1e-4, r"$10^{-4}$"), (1e-6, r"$10^{-6}$")):
        target_line(axes[1], a, lab, x=0.6, ha="center", below=True)
    axes[1].set_ylim(5e-16, 3)
    decades(axes[1], "y", [-15, -10, -5, 0])
    floor_band(axes[1], 5e-16, 1e-14 / D["completion_initial_mse"], x=0.03, ha="left", y=1.2e-15)

    ax = axes[2]
    for m in METHODS:
        c = D["completion_detail"][m]
        ep, val = np.array(c["epoch"], dtype=float), A(c["value"])
        curve(ax, m, ep, val, n_markers=6)
        if c["hit"] is not None:
            j = int(np.where(ep == c["hit"])[0][0])
            ax.plot([c["hit"]], [val[j]], ls="none", marker="o", ms=5.2, mfc=COLOR[m], mec=INK, mew=0.7,
                    zorder=9)
    target_line(ax, 1e-4)
    ax.set_yscale("log")
    epoch_axis(ax, 250, step=50)
    ax.set_ylim(1e-6, 4)
    decades(ax, "y", [-6, -4, -2, 0])
    finish(ax, "(c) Completion, first 250 epochs", "Epoch", "Relative validation MSE")
    first = {m: D["completion_detail"][m]["hit"] for m in METHODS}
    note(ax, "First epoch at $10^{-4}$\n"
             f"Ours {first['quotientopt']},  Balance {first['balance_only']}\n"
             f"AdamW {first['adamw']},  SGD-M >2000", 0.97, 0.96, ha="right", va="top", multialignment="left")
    pack(fig, axes, gap_w=0.12, top=0.17)
    top_legend(fig)
    save(fig, FIG / "app_joint_envelopes")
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
    fig, axes = plt.subplots(1, 3, figsize=(TEXTWIDTH, 1.85))
    for ax, (task, title, ylabel, logy) in zip(axes, panels):
        for i, m in enumerate(METHODS):
            vals = INIT[task][m]
            mean = float(np.mean(vals))
            ax.plot([i - 0.36, i + 0.36], [mean, mean], color=COLOR[m], lw=1.5, zorder=3,
                    solid_capstyle="butt")
            ax.plot([i + (k - 1) * 0.17 for k in range(3)], vals, ls="none", marker=MARKER[m],
                    ms=MSIZE[m] + 1.6, mfc=COLOR[m], mec="white", mew=0.6, zorder=ZORDER[m] + 2)
        if logy:
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(FixedLocator([1, 3, 10, 30]))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.set_yticklabels(["1", "3", "10", "30"])
            ax.set_ylim(0.7, 45)
        ax.set_xticks(range(4))
        ax.set_xticklabels([SHORT[m] for m in METHODS])
        ax.set_xlim(-0.6, 3.6)
        ax.grid(axis="x", visible=False)
        ax.tick_params(axis="x", length=0)
        finish(ax, title, None, ylabel)
    pack(fig, axes, gap_w=0.12, top=0.0)
    save(fig, FIG / "app_initializations")


def gauge_worst(D) -> dict:
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH, ROW_HEIGHT))
    peaks = {}
    for m in METHODS:
        g = D["gauge"][m]
        x = np.arange(1, 1001, dtype=float)
        curve(axes[1], m, x, A(g["energy"]), n_markers=7)
        if g["worst"] is None:          # SGD-M diverges under five gauges
            peaks[m] = None
            continue
        worst = A(g["worst"])
        peaks[m] = float(np.nanmax(worst))
        curve(axes[0], m, x, worst, n_markers=7)
    for ax in axes:
        ax.set_yscale("log")
        epoch_axis(ax, 1000, step=250)
    axes[0].yaxis.set_major_locator(FixedLocator([1, 10, 100, 1000]))
    axes[0].yaxis.set_minor_locator(NullLocator())
    axes[0].set_yticklabels(["1", "10", "$10^{2}$", "$10^{3}$"])
    axes[1].set_ylim(3e-16, 3)
    decades(axes[1], "y", [-15, -11, -7, -3])
    finish(axes[0], "(a) Worst training loss over the gauges", "Update", "Training loss")
    finish(axes[1], "(b) Vertical energy of the update", "Update", r"Mean $\vartheta$ over gauges")
    pack(fig, axes, gap_w=0.16, top=0.17)
    top_legend(fig)
    save(fig, FIG / "app_gauge_worst")
    return peaks


def cora_selected(D) -> dict:
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH, ROW_HEIGHT))
    final = {}
    x = np.arange(1, 1001, dtype=float)
    for m in METHODS:
        c = D["cora_selected"][m]
        curve(axes[0], m, x, A(c["validation"]), n_markers=7)
        curve(axes[1], m, x, A(c["train"]), n_markers=7)
        final[m] = (c["validation"][-1], c["train"][-1])
    axes[1].set_yscale("log")
    decades(axes[1], "y", [-7, -5, -3, -1])
    for ax in axes:
        epoch_axis(ax, 1000, step=250)
    finish(axes[0], "(a) Validation cross-entropy", "Epoch", "Validation CE")
    finish(axes[1], "(b) Training cross-entropy", "Epoch", "Training CE")
    pack(fig, axes, gap_w=0.16, top=0.17)
    top_legend(fig)
    save(fig, FIG / "app_cora_selected")
    return final


def cora_all_lr(D) -> None:
    lab = {3e-5: r"$3\cdot10^{-5}$", 1e-4: r"$10^{-4}$", 3e-4: r"$3\cdot10^{-4}$",
           1e-3: r"$10^{-3}$", 3e-3: r"$3\cdot10^{-3}$", 1e-2: r"$10^{-2}$"}
    fig, axes = plt.subplots(2, 3, figsize=(TEXTWIDTH, 3.35), sharex=True, sharey=True)
    for k, (ax, lr) in enumerate(zip(axes.flat, CORA_LRS)):
        for m in METHODS:
            y = A(D["cora_all_lr"][m][f"{lr:g}"])
            curve(ax, m, np.arange(1, len(y) + 1, dtype=float), y, n_markers=7)
        ax.set_xlim(0, 1000)
        ax.set_ylim(0, 8.4)
        ax.set_xticks([0, 250, 500, 750, 1000])
        ax.set_yticks([0, 2, 4, 6, 8])
        ax.set_title(f"({'abcdef'[k]}) learning rate " + lab[lr])
        if k % 3 == 0:
            ax.set_ylabel("Validation CE")
        if k >= 3:
            ax.set_xlabel("Epoch")
    pack(fig, axes, gap_w=0.24, gap_h=0.1, top=0.17)
    top_legend(fig)
    save(fig, FIG / "cora_all_lr_loss")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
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
