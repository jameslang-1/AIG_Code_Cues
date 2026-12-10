from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
PROC = REPO_ROOT / "data" / "processed"
OUT_DIR = REPO_ROOT / "figures"

ALPHA = 0.05
NEGLIGIBLE = 0.15
IEEE_COL_IN = 3.5
IEEE_FULL_IN = 7.16

# Models in order of capability; colour and marker follow the model everywhere.
MODELS = {
    "claude-haiku-4-5-20251001": {"label": "Haiku 4.5", "color": "#257de0", "marker": "o"},
    "qwen2.5-coder:7b": {"label": "Qwen 7B", "color": "#f47230", "marker": "s"},
    "qwen2.5-coder:1.5b": {"label": "Qwen 1.5B", "color": "#00b894", "marker": "^"},
}
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
NONSIG = "#b3b3b3"
ACCENT = "#257de0"   # single-hue marks in Figure 1 (panels already name the model)

# Cue order (grouped) and readable labels for Figure 1
CUE_LABELS = {
    "n_comments": "Comments",
    "comment_density": "Comment density",
    "has_docstring": "Has docstring",
    "docstring_copied": "Docstring copied*",
    "n_docstrings": "Docstrings",
    "loc": "Lines (all)",
    "sloc": "Lines of code",
    "lloc": "Logical lines",
    "n_functions": "Functions",
    "cc_entry": "Complexity (target fn)",
    "cc_max": "Complexity (max)",
    "mi": "Maintainability index",
    "n_names": "Names introduced",
    "mean_name_len": "Mean name length",
    "frac_single_char": "Single-char names",
    "frac_snake_case": "Snake-case names",
    "lint_error": "Lint: errors",
    "lint_warning": "Lint: warnings",
    "lint_refactor": "Lint: refactor",
    "lint_convention": "Lint: convention",
    "lint_total": "Lint: total",
    "lint_per_10_lloc": "Lint per 10 lines",
}
FEATURE_SETS = [("dataset_only", "Dataset\nonly"),
                ("length_only", "+ Length"),
                ("all_cues", "+ All cues")]

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7,
    "axes.edgecolor": TEXT_2,
    "axes.labelcolor": TEXT,
    "xtick.color": TEXT_2,
    "ytick.color": TEXT_2,
    "text.color": TEXT,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "pdf.fonttype": 42,   # embed TrueType fonts (IEEE PDF eXpress requirement)
    "ps.fonttype": 42,
    "savefig.dpi": 300,
})


def save(fig, name: str) -> None:
    OUT_DIR.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"Wrote figures/{name}.pdf (+ .png)")


# --------------------------------------------------------------------------
# Figure 1: RQ1 effect sizes
# --------------------------------------------------------------------------
def classify(r: pd.Series) -> str:
    if pd.isna(r["cliffs_delta"]):
        return "untested"
    if not (r["p_holm"] < ALPHA and abs(r["cliffs_delta"]) >= NEGLIGIBLE):
        return "nonsig"
    if r["within_p_holm"] < ALPHA and r["within_same_direction"] == 1:
        return "held"
    if r["within_p_holm"] < ALPHA and r["within_same_direction"] == 0:
        return "opposite"
    return "not_held"


def figure1(rq1: pd.DataFrame) -> None:
    cues = [c for c in CUE_LABELS if c in set(rq1["cue"])]
    y = {c: i for i, c in enumerate(reversed(cues))}
    rq1 = rq1.assign(status=rq1.apply(classify, axis=1))

    lim = max(0.5, float(np.nanmax(rq1["cliffs_delta"].abs())) + 0.05)
    fig, axes = plt.subplots(1, len(MODELS), sharey=True,
                             figsize=(IEEE_FULL_IN, 0.16 * len(cues) + 0.9))
    for ax, (model, meta) in zip(axes, MODELS.items()):
        d = rq1[rq1["model"] == model]
        ax.axvspan(-NEGLIGIBLE, NEGLIGIBLE, color="#f2f2f2", zorder=0, lw=0)
        ax.axvline(0, color=TEXT_2, lw=0.6, zorder=1)
        for yy in y.values():
            ax.axhline(yy, color=GRID, lw=0.4, zorder=0)
        for _, r in d.iterrows():
            yy, x, s = y[r["cue"]], r["cliffs_delta"], r["status"]
            if s == "untested":
                ax.text(NEGLIGIBLE + 0.02, yy, "constant", ha="left",
                        va="center", fontsize=6, color=TEXT_2, style="italic")
            elif s == "nonsig":
                ax.plot(x, yy, "o", ms=3.2, color=NONSIG, zorder=2)
            elif s == "held":
                ax.plot(x, yy, "o", ms=6.2, color=ACCENT, mec=ACCENT, mew=1.2, zorder=3)
            elif s == "not_held":
                ax.plot(x, yy, "o", ms=5.5, mfc="white", mec=ACCENT, mew=1.2, zorder=3)
            elif s == "opposite":
                ax.plot(x, yy, "X", ms=6, color=TEXT, mec="white", mew=0.5, zorder=3)
        n_mixed = int(d["n_mixed_problems"].iloc[0])
        ax.set_title(f"{meta['label']}\n", pad=4)
        ax.text(0.5, 1.02, f"{n_mixed} mixed-outcome problems", transform=ax.transAxes,
                ha="center", va="bottom", fontsize=7, color=TEXT_2)
        ax.set_xlim(-lim, lim)
        ax.set_xticks([-0.4, -0.2, 0, 0.2, 0.4])
        ax.set_xlabel("Cliff's delta")
        ax.tick_params(axis="y", length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
    axes[0].set_yticks(list(y.values()))
    axes[0].set_yticklabels([CUE_LABELS[c] for c in y])
    axes[0].set_ylim(-0.7, len(cues) - 0.3)

    fig.text(0.5, -0.005, "← higher in incorrect code          higher in correct code →",
             ha="center", va="top", fontsize=7, color=TEXT_2)
    handles = [
        Line2D([], [], ls="", marker="o", ms=6.2, color=ACCENT, mec=ACCENT, mew=1.2,
               label="Significant; held within problems"),
        Line2D([], [], ls="", marker="o", ms=5.5, mfc="white", mec=ACCENT, mew=1.2,
               label="Significant; did not hold within problems"),
        Line2D([], [], ls="", marker="X", ms=6, color=TEXT,
               label="Within problems: opposite direction"),
        Line2D([], [], ls="", marker="o", ms=3.2, color=NONSIG, label="Not significant"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 1.0), handletextpad=0.3, columnspacing=1.2)
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig1_rq1_effect_sizes")


# --------------------------------------------------------------------------
# Figure 2: RQ2 AUC by feature set
# --------------------------------------------------------------------------
def figure2(rq2: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(IEEE_COL_IN, 2.3))
    xs = np.arange(len(FEATURE_SETS))
    offsets = np.linspace(-0.08, 0.08, len(MODELS))
    ax.axhline(0.5, color=TEXT_2, lw=0.7, ls=(0, (4, 3)), zorder=1)
    ax.text(xs[-1] + 0.42, 0.5, "chance", ha="right", va="bottom", fontsize=6.5, color=TEXT_2)

    for (model, meta), off in zip(MODELS.items(), offsets):
        d = rq2[rq2["model"] == model].set_index("feature_set")
        mean = [d.loc[fs, "auc_mean"] for fs, _ in FEATURE_SETS]
        sd = [d.loc[fs, "auc_sd"] for fs, _ in FEATURE_SETS]
        ax.errorbar(xs + off, mean, yerr=sd, color=meta["color"], lw=2, capsize=0,
                    elinewidth=0.9, marker=meta["marker"], ms=5.5, mec="white", mew=0.8,
                    label=meta["label"], zorder=3)
        ax.text(xs[-1] + off + 0.1, mean[-1], f"{meta['label']}  {mean[-1]:.2f}",
                va="center", ha="left", fontsize=6.5, color=TEXT)

    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl in FEATURE_SETS])
    ax.set_xlim(-0.3, len(FEATURE_SETS) - 0.3 + 0.75)
    ax.set_ylim(0.44, 0.82)
    ax.set_ylabel("AUC (mean ± SD, 5 folds)")
    ax.yaxis.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(MODELS), frameon=False,
              handlelength=1.6, columnspacing=1.0, borderaxespad=0.2)
    fig.tight_layout()
    save(fig, "fig2_rq2_auc")


# --------------------------------------------------------------------------
def main() -> None:
    rq1 = pd.read_csv(PROC / "rq1_results.csv")
    rq2 = pd.read_csv(PROC / "rq2_results.csv")
    assert set(MODELS) == set(rq1["model"]) == set(rq2["model"]), \
        f"Model names differ from MODELS: {sorted(set(rq1['model']))}"
    assert (rq1["dataset"] == "pooled").all(), "rq1_results.csv should be the pooled table"
    needed = {fs for fs, _ in FEATURE_SETS}
    assert needed <= set(rq2["feature_set"]), f"rq2_results.csv lacks {needed - set(rq2['feature_set'])}"

    figure1(rq1)
    figure2(rq2)

    counts = rq1.assign(status=rq1.apply(classify, axis=1))["status"].value_counts()
    print("\nFigure 1 marker counts (check against the RQ1 text):")
    print(counts.to_string())


if __name__ == "__main__":
    main()
