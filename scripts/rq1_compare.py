"""Script 4: rq1_compare.py

RQ1: do surface cues differ between correct and incorrect solutions?
For each model and cue: Mann-Whitney U test, Cliff's delta, Holm correction,
then a within-problem check so problem difficulty can't explain the result.

Run from the repo root with the venv active:
    python scripts/rq1_compare.py

Reads:  data/processed/samples.csv, cues_static.csv, cues_lint.csv
Writes: data/processed/rq1_results.csv             (per model, datasets pooled)
        data/processed/rq1_results_by_dataset.csv  (per model x dataset, secondary)

Method
  Main comparison, per model and cue:
    * correct vs incorrect samples, NaN values of that cue dropped
    * scipy.stats.mannwhitneyu(x_correct, x_incorrect, alternative="two-sided")
    * Cliff's delta = 2U / (n_correct * n_incorrect) - 1, where U is for the
      FIRST sample (correct). Positive delta = cue is higher in correct code.
    * magnitude: |d| < 0.147 negligible, < 0.33 small, < 0.474 medium, else
      large (Romano et al., 2006; check and cite the original yourself)
    * Holm correction across the cues tested, once per model
      (once per model x dataset in the secondary table)
  Within-problem check (robustness):
    * keep problems where the model got 1-4 of 5 samples right
    * per problem: mean cue over correct samples - mean over incorrect samples
    * scipy.stats.wilcoxon(diffs) tests whether those differences centre on 0
      (zero differences are dropped, the scipy default)
    * if a cue's difference survives this, it isn't just "hard problems
      produce longer code and more failures"

Decisions (record these in notes.md)
  * Duplicates are kept (genuine model output at temperature 0.8).
  * The 2 samples that don't parse are dropped before analysis.
  * Cues that take a single value for a model are reported as constant and
    not tested (and are left out of that model's Holm correction).
  * docstring_copied only exists for HumanEval, so its "pooled" row is
    HumanEval only.
  * entry_found is not a cue: every sample with entry_found = 0 is incorrect.
"""

from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon
from statsmodels.stats.multitest import multipletests

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
PROC = REPO_ROOT / "data" / "processed"
OUT_POOLED = PROC / "rq1_results.csv"
OUT_BY_DATASET = PROC / "rq1_results_by_dataset.csv"

N_TOTAL_ROWS = 8130
N_SAMPLES_PER_TASK = 5
KEY = ["model", "dataset", "task_id", "sample_idx"]
ALPHA = 0.05

CUES = [
    # comments and docstrings
    "n_comments", "comment_density", "has_docstring", "docstring_copied", "n_docstrings",
    # length and structure
    "loc", "sloc", "lloc", "n_functions",
    # complexity and maintainability
    "cc_entry", "cc_max", "mi",
    # naming
    "n_names", "mean_name_len", "frac_single_char", "frac_snake_case",
    # lint
    "lint_error", "lint_warning", "lint_refactor", "lint_convention",
    "lint_total", "lint_per_10_lloc",
]
OUT_COLUMNS = [
    "model", "dataset", "cue",
    "n_correct", "n_incorrect", "median_correct", "median_incorrect",
    "U", "p", "p_holm", "cliffs_delta", "magnitude",
    "n_mixed_problems", "within_n_problems", "within_median_diff", "within_p",
    "within_p_holm", "within_same_direction", "note",
]


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------
def magnitude(d: float) -> str:
    if math.isnan(d):
        return ""
    a = abs(d)
    if a < 0.147:
        return "negligible"
    if a < 0.33:
        return "small"
    if a < 0.474:
        return "medium"
    return "large"


def main_comparison(g: pd.DataFrame, cue: str) -> dict:
    x_c = g.loc[g["correct"] == 1, cue].dropna().astype(float).to_numpy()
    x_i = g.loc[g["correct"] == 0, cue].dropna().astype(float).to_numpy()
    out = {
        "n_correct": len(x_c), "n_incorrect": len(x_i),
        "median_correct": np.median(x_c) if len(x_c) else math.nan,
        "median_incorrect": np.median(x_i) if len(x_i) else math.nan,
        "U": math.nan, "p": math.nan, "cliffs_delta": math.nan, "note": "",
    }
    if len(x_c) == 0 or len(x_i) == 0:
        out["note"] = "empty group"
        return out
    if np.unique(np.concatenate([x_c, x_i])).size == 1:
        out["note"] = "constant"
        return out
    res = mannwhitneyu(x_c, x_i, alternative="two-sided")
    out["U"], out["p"] = float(res.statistic), float(res.pvalue)
    out["cliffs_delta"] = 2 * out["U"] / (len(x_c) * len(x_i)) - 1
    return out


def mixed_problems(g: pd.DataFrame) -> pd.Index:
    """task_ids where this model got 1-4 of its 5 samples right."""
    n_right = g.groupby("task_id")["correct"].sum()
    return n_right[(n_right >= 1) & (n_right <= N_SAMPLES_PER_TASK - 1)].index


def within_problem(g: pd.DataFrame, cue: str, mixed: pd.Index) -> dict:
    sub = g[g["task_id"].isin(mixed)].dropna(subset=[cue])
    means = sub.groupby(["task_id", "correct"])[cue].mean().unstack("correct")
    # a problem needs at least one non-NaN value on each side
    if 0 not in means.columns or 1 not in means.columns:
        return {"within_n_problems": 0, "within_median_diff": math.nan, "within_p": math.nan}
    diffs = (means[1] - means[0]).dropna().to_numpy()
    out = {"within_n_problems": len(diffs),
           "within_median_diff": float(np.median(diffs)) if len(diffs) else math.nan,
           "within_p": math.nan}
    if len(diffs) and np.any(diffs != 0):
        out["within_p"] = float(wilcoxon(diffs).pvalue)
    return out


def holm(pvals: pd.Series) -> pd.Series:
    """Holm-adjust the non-NaN p-values; NaN stays NaN."""
    adj = pd.Series(np.nan, index=pvals.index)
    ok = pvals.notna()
    if ok.any():
        adj[ok] = multipletests(pvals[ok].to_numpy(), method="holm")[1]
    return adj


def analyse(g: pd.DataFrame, model: str, dataset: str, cues: list[str]) -> pd.DataFrame:
    mixed = mixed_problems(g)
    rows = []
    for cue in cues:
        row = {"model": model, "dataset": dataset, "cue": cue,
               "n_mixed_problems": len(mixed)}
        row.update(main_comparison(g, cue))
        if row["note"]:
            row.update({"within_n_problems": 0, "within_median_diff": math.nan,
                        "within_p": math.nan})
        else:
            row.update(within_problem(g, cue, mixed))
        rows.append(row)
    res = pd.DataFrame(rows)
    res["p_holm"] = holm(res["p"])
    res["within_p_holm"] = holm(res["within_p"])
    res["magnitude"] = res["cliffs_delta"].map(magnitude)
    same = np.sign(res["cliffs_delta"]) == np.sign(res["within_median_diff"])
    res["within_same_direction"] = np.where(
        res["cliffs_delta"].notna() & res["within_median_diff"].notna(),
        same.astype(int), np.nan)
    return res[OUT_COLUMNS]


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def load() -> pd.DataFrame:
    samples = pd.read_csv(PROC / "samples.csv", keep_default_na=False,
                          usecols=KEY + ["correct"])
    static = pd.read_csv(PROC / "cues_static.csv")
    lint = pd.read_csv(PROC / "cues_lint.csv")
    df = (samples.merge(static, on=KEY, how="inner", validate="one_to_one")
                 .merge(lint, on=KEY, how="inner", validate="one_to_one"))
    assert len(df) == N_TOTAL_ROWS, f"Merged table has {len(df)} rows, expected {N_TOTAL_ROWS}"
    missing = [c for c in CUES if c not in df.columns]
    assert not missing, f"Cue columns missing: {missing}"
    return df


def print_summary(res: pd.DataFrame, title: str) -> None:
    print(f"\n=== {title} ===")
    print("Cues with p_holm < 0.05 and at least a small effect (|delta| >= 0.147);")
    print("'within' = within-problem Wilcoxon, Holm-adjusted, and whether its sign agrees.\n")
    for (model, dataset), r in res.groupby(["model", "dataset"], sort=True):
        hits = r[(r["p_holm"] < ALPHA) & (r["cliffs_delta"].abs() >= 0.147)]
        n_mixed = int(r["n_mixed_problems"].iloc[0])
        print(f"{model} [{dataset}]  mixed problems: {n_mixed}")
        if hits.empty:
            print("    (none)")
        for _, h in hits.sort_values("cliffs_delta", key=abs, ascending=False).iterrows():
            within = ("n/a" if math.isnan(h["within_p_holm"])
                      else f"p_holm={h['within_p_holm']:.3g}, "
                           f"{'same' if h['within_same_direction'] == 1 else 'OPPOSITE'} sign")
            print(f"    {h['cue']:<18} delta={h['cliffs_delta']:+.3f} ({h['magnitude']}), "
                  f"medians {h['median_correct']:.3g} vs {h['median_incorrect']:.3g} | "
                  f"within: {within}")
        constant = r.loc[r["note"] == "constant", "cue"].tolist()
        if constant:
            print(f"    constant (not tested): {', '.join(constant)}")


def main() -> None:
    df = load()
    n_unparsed = int((df["parse_ok"] == 0).sum())
    df = df[df["parse_ok"] == 1].copy()
    print(f"Dropped {n_unparsed} samples that don't parse; analysing {len(df)}.")

    with warnings.catch_warnings():
        # scipy warns when ties/zeros force the normal approximation; that is expected
        warnings.simplefilter("ignore", RuntimeWarning)
        warnings.simplefilter("ignore", UserWarning)

        pooled = pd.concat(
            [analyse(g, model, "pooled", CUES) for model, g in df.groupby("model", sort=True)],
            ignore_index=True)
        by_dataset = pd.concat(
            [analyse(g, model, dataset,
                     [c for c in CUES if not (c == "docstring_copied" and dataset != "humaneval")])
             for (model, dataset), g in df.groupby(["model", "dataset"], sort=True)],
            ignore_index=True)

    # ---------------------------------------------------------------- checks
    n_models = df["model"].nunique()
    assert len(pooled) == n_models * len(CUES), "pooled table has the wrong number of rows"
    assert pooled[["model", "cue"]].drop_duplicates().shape[0] == len(pooled)
    tested = pooled.dropna(subset=["p"])
    assert ((tested["cliffs_delta"] >= -1) & (tested["cliffs_delta"] <= 1)).all()
    assert (tested["p_holm"] >= tested["p"] - 1e-12).all(), "Holm made a p-value smaller"
    # n per group must add back up to the analysed samples (for a cue with no NaN)
    for model, g in df.groupby("model"):
        r = pooled[(pooled["model"] == model) & (pooled["cue"] == "lint_total")].iloc[0]
        assert r["n_correct"] + r["n_incorrect"] == len(g)

    print("\nMixed-outcome problems per model (pooled):")
    print(pooled.groupby("model")["n_mixed_problems"].first().to_string())

    print_summary(pooled, "Pooled over both datasets")
    print_summary(by_dataset, "Per dataset (secondary)")

    pooled.to_csv(OUT_POOLED, index=False)
    by_dataset.to_csv(OUT_BY_DATASET, index=False)
    print(f"\nWrote {OUT_POOLED.relative_to(REPO_ROOT)} ({len(pooled)} rows) and "
          f"{OUT_BY_DATASET.relative_to(REPO_ROOT)} ({len(by_dataset)} rows).")


if __name__ == "__main__":
    main()
