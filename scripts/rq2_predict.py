from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
PROC = REPO_ROOT / "data" / "processed"
N_TOTAL_ROWS = 8130
KEY = ["model", "dataset", "task_id", "sample_idx"]
SEED = 42
N_SPLITS = 5
RHO_MAX = 0.8
NEAR_CONSTANT_SHARE = 0.95

# Candidate cues, in priority order for the redundancy filter (sloc first,
# since the length-only baseline uses it).
CANDIDATES = [
    "sloc", "loc", "lloc",
    "n_comments", "comment_density",
    "n_docstrings", "n_functions",
    "cc_max", "mi",
    "n_names",
    "lint_error", "lint_warning", "lint_refactor", "lint_convention", "lint_fatal",
]
# Cue groups for the group tests. Each group is added on top of the length
# baseline (is_mbpp + sloc); only cues kept by the feature filter are used.
# "readability" is a combined group (documentation + naming + mi).
CUE_GROUPS = {
    "extra_length": ["loc", "lloc"],
    "documentation": ["n_comments", "comment_density", "n_docstrings"],
    "complexity": ["cc_max", "mi", "n_functions"],
    "naming": ["n_names"],
    "lint": ["lint_error", "lint_warning", "lint_refactor", "lint_convention", "lint_fatal"],
    "readability": ["n_comments", "comment_density", "n_docstrings", "n_names", "mi"],
}

EXCLUDED = {
    "entry_found": "not a cue: every sample with entry_found = 0 is incorrect",
    "parse_ok": "not a cue: rows with parse_ok = 0 are dropped",
    "docstring_copied": "HumanEval only (NaN for all MBPP)",
    "has_docstring": "NaN for the 50 incorrect samples without an entry function; n_docstrings used",
    "cc_entry": "NaN for the 50 incorrect samples without an entry function; cc_max used",
    "mean_name_len": "NaN when no names are introduced (~1/4 of samples); n_names used",
    "frac_single_char": "NaN when no names are introduced (~1/4 of samples); n_names used",
    "frac_snake_case": "NaN when no names are introduced (~1/4 of samples); n_names used",
    "lint_total": "exact sum of the lint type counts (collinear with them); used in RQ1 only",
    "lint_per_10_lloc": "lint_total / lloc, built from other features; used in RQ1 only",
}


# --------------------------------------------------------------------------
# Data and features
# --------------------------------------------------------------------------
def load() -> pd.DataFrame:
    samples = pd.read_csv(PROC / "samples.csv", keep_default_na=False,
                          usecols=KEY + ["correct"])
    static = pd.read_csv(PROC / "cues_static.csv")
    lint = pd.read_csv(PROC / "cues_lint.csv")
    df = (samples.merge(static, on=KEY, how="inner", validate="one_to_one")
                 .merge(lint, on=KEY, how="inner", validate="one_to_one"))
    assert len(df) == N_TOTAL_ROWS, f"Merged table has {len(df)} rows"
    n_bad = int((df["parse_ok"] == 0).sum())
    df = df[df["parse_ok"] == 1].copy()
    print(f"Dropped {n_bad} samples with parse_ok == 0; {len(df)} remain.")
    df["is_mbpp"] = (df["dataset"] == "mbpp").astype(int)
    return df.sort_values(KEY).reset_index(drop=True)


def select_features(df: pd.DataFrame) -> tuple[list[str], pd.DataFrame]:
    log = [{"cue": c, "status": "excluded", "reason": r} for c, r in EXCLUDED.items()]

    survivors = []
    for c in CANDIDATES:
        share = df[c].value_counts(normalize=True, dropna=True).iloc[0]
        if share >= NEAR_CONSTANT_SHARE:
            log.append({"cue": c, "status": "dropped",
                        "reason": f"near-constant: one value in {share:.1%} of samples"})
        else:
            survivors.append(c)

    rho = df[survivors].corr(method="spearman")
    kept: list[str] = []
    for c in survivors:
        clash = [(k, rho.loc[c, k]) for k in kept if abs(rho.loc[c, k]) > RHO_MAX]
        if clash:
            k, r = max(clash, key=lambda t: abs(t[1]))
            log.append({"cue": c, "status": "dropped",
                        "reason": f"redundant with {k} (Spearman rho = {r:.2f})"})
        else:
            kept.append(c)
            log.append({"cue": c, "status": "kept", "reason": ""})
    return kept, pd.DataFrame(log)


def fill_remaining_nan(df: pd.DataFrame, cols: list[str]) -> None:
    n_nan = df[cols].isna().sum()
    n_nan = n_nan[n_nan > 0]
    if len(n_nan):
        print("Filling remaining NaN with 0 (counts):")
        print("   " + ", ".join(f"{c}={n}" for c, n in n_nan.items()))
    df[cols] = df[cols].fillna(0)


def assign_folds(df: pd.DataFrame) -> pd.Series:
    """One fold per task_id, shared by all models."""
    cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    fold = pd.Series(-1, index=df.index)
    for k, (_, test_idx) in enumerate(cv.split(df, df["correct"], groups=df["task_id"])):
        fold.iloc[test_idx] = k
    assert (fold >= 0).all()
    per_task = df.assign(fold=fold).groupby("task_id")["fold"].nunique()
    assert (per_task == 1).all(), "A problem appears in more than one fold"
    return fold


# --------------------------------------------------------------------------
# Modelling
# --------------------------------------------------------------------------
def make_model(kind: str):
    if kind == "rf":
        return RandomForestClassifier(random_state=SEED)
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


def cv_scores(train_df: pd.DataFrame, test_df: pd.DataFrame, features: list[str],
              kind: str = "lr") -> dict:
    """Train on train_df's training folds, test on test_df's held-out fold."""
    aucs, aps, fold_auc = [], [], {}
    for k in range(N_SPLITS):
        tr = train_df[train_df["fold"] != k]
        te = test_df[test_df["fold"] == k]
        assert not set(tr["task_id"]) & set(te["task_id"]), "train/test share a problem"
        if te["correct"].nunique() < 2 or tr["correct"].nunique() < 2:
            continue
        model = make_model(kind).fit(tr[features], tr["correct"])
        p_correct = model.predict_proba(te[features])[:, 1]
        aucs.append(roc_auc_score(te["correct"], p_correct))
        fold_auc[k] = aucs[-1]
        aps.append(average_precision_score(1 - te["correct"], 1 - p_correct))
    return {"n_folds_scored": len(aucs),
            "auc_mean": np.mean(aucs), "auc_sd": np.std(aucs, ddof=1),
            "ap_mean": np.mean(aps), "fold_auc": fold_auc}


def coefficients(g: pd.DataFrame, features: list[str], model: str) -> pd.DataFrame:
    # sklearn: pipeline fit on all of the model's data; coef is per 1 SD
    pipe = make_model("lr").fit(g[features], g["correct"])
    or_sklearn = np.exp(pipe[-1].coef_[0])

    # GEE on z-scored cues, clustered by problem
    z = g[["correct", "task_id"]].copy()
    sd = g[features].std(ddof=0)
    for f in features:
        z[f] = (g[f] - g[f].mean()) / sd[f] if sd[f] > 0 else 0.0
    usable = [f for f in features if sd[f] > 0]
    formula = "correct ~ " + " + ".join(usable)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = smf.gee(formula, groups="task_id", data=z,
                      family=sm.families.Binomial(),
                      cov_struct=sm.cov_struct.Exchangeable()).fit()
    ci = np.exp(res.conf_int())

    rows = []
    for f, ors in zip(features, or_sklearn):
        rows.append({
            "model": model, "feature": f,
            "odds_ratio_sklearn": ors,
            "odds_ratio": np.exp(res.params[f]) if f in usable else np.nan,
            "ci_low": ci.loc[f, 0] if f in usable else np.nan,
            "ci_high": ci.loc[f, 1] if f in usable else np.nan,
            "p_gee": res.pvalues[f] if f in usable else np.nan,
            "note": "" if f in usable else "constant for this model",
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rf", action="store_true", help="also fit a random forest on all cues")
    args = ap.parse_args()

    df = load()
    cues, feature_log = select_features(df)
    fill_remaining_nan(df, cues)
    print(f"\nKept {len(cues)} cues: {', '.join(cues)}")
    print("Dropped:")
    for _, r in feature_log[feature_log["status"] != "kept"].iterrows():
        print(f"   {r['cue']:<18} {r['reason']}")

    feature_sets = {
        "dataset_only": ["is_mbpp"],
        "length_only": ["is_mbpp", "sloc"],
        "all_cues": ["is_mbpp"] + cues,
    }
    assert "sloc" in cues, "sloc was dropped; the length baseline needs it"

    df["fold"] = assign_folds(df)
    models = sorted(df["model"].unique())
    by_model = {m: df[df["model"] == m] for m in models}

    # ----------------------------------------------- within-model CV
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for m in models:
            g = by_model[m]
            runs = [(name, feats, "lr") for name, feats in feature_sets.items()]
            if args.rf:
                runs.append(("all_cues_random_forest", feature_sets["all_cues"], "rf"))
            for name, feats, kind in runs:
                rows.append({"model": m, "feature_set": name, "n_features": len(feats),
                             "n": len(g), "incorrect_rate": 1 - g["correct"].mean(),
                             **cv_scores(g, g, feats, kind)})
    results = pd.DataFrame(rows)
    fold_aucs = {(r["model"], r["feature_set"]): r["fold_auc"] for r in rows}
    results = results.drop(columns="fold_auc")

    # ----------------------------------------------- group tests
    groups = {name: [c for c in members if c in cues] for name, members in CUE_GROUPS.items()}
    group_rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for m in models:
            g = by_model[m]
            base = fold_aucs[(m, "length_only")]
            tests = [(name, mem) for name, mem in groups.items() if mem]
            tests.append(("all_cues", [c for c in cues if c != "sloc"]))
            for name, members in tests:
                if name == "all_cues":
                    fa = fold_aucs[(m, "all_cues")]
                else:
                    fa = cv_scores(g, g, feature_sets["length_only"] + members)["fold_auc"]
                common = sorted(set(fa) & set(base))
                gains = np.array([fa[k] - base[k] for k in common])
                group_rows.append({
                    "model": m, "group": name, "cues_added": ", ".join(members),
                    "n_features": 2 + len(members),
                    "auc_length_only": np.mean([base[k] for k in common]),
                    "auc_with_group": np.mean([fa[k] for k in common]),
                    "gain_mean": gains.mean(), "gain_sd": gains.std(ddof=1),
                    "folds_improved": f"{int((gains > 0).sum())}/{len(gains)}",
                })
    group_results = pd.DataFrame(group_rows)
    skipped = [n for n, mem in groups.items() if not mem]

    # ----------------------------------------------- 3 x 3 cross-model grid
    grid = pd.DataFrame(index=pd.Index(models, name="train"),
                        columns=pd.Index(models, name="test"), dtype=float)
    for a in models:
        for b in models:
            grid.loc[a, b] = cv_scores(by_model[a], by_model[b],
                                       feature_sets["all_cues"])["auc_mean"]
    diag = results[results["feature_set"] == "all_cues"].set_index("model")["auc_mean"]
    for m in models:
        assert abs(grid.loc[m, m] - diag[m]) < 1e-12, "grid diagonal != within-model CV"

    # ----------------------------------------------- coefficients
    coefs = pd.concat([coefficients(by_model[m], feature_sets["all_cues"], m)
                       for m in models], ignore_index=True)

    # ----------------------------------------------- report
    pd.set_option("display.width", 160)
    print("\n=== Within-model CV (5 folds grouped by problem) ===")
    print("AUC: 0.5 = chance. AP is for detecting INCORRECT code; chance = incorrect_rate.")
    print(results[["model", "feature_set", "n_features", "incorrect_rate",
                   "auc_mean", "auc_sd", "ap_mean", "n_folds_scored"]]
          .round(3).to_string(index=False))

    print("\nAUC gain of all cues over the length-only baseline:")
    piv = results.pivot(index="model", columns="feature_set", values="auc_mean")
    print((piv["all_cues"] - piv["length_only"]).round(3).to_string())

    print("\n=== Group tests: AUC gain over length-only (is_mbpp + sloc), paired by fold ===")
    if skipped:
        print(f"(no kept cues, so not tested: {', '.join(skipped)})")
    for m, gr in group_results.groupby("model", sort=True):
        print(f"\n{m}   length-only AUC = {gr['auc_length_only'].iloc[0]:.3f}")
        for _, r in gr.iterrows():
            print(f"   + {r['group']:<14} AUC {r['auc_with_group']:.3f}  "
                  f"gain {r['gain_mean']:+.3f} (SD {r['gain_sd']:.3f}), "
                  f"better in {r['folds_improved']} folds   [{r['cues_added']}]")

    print("\n=== Cross-model AUC (rows = trained on, columns = tested on) ===")
    print(grid.round(3).to_string())

    print("\n=== GEE odds ratios per 1 SD (for being correct), p < 0.05 ===")
    sig = coefs[coefs["p_gee"] < 0.05].sort_values(["model", "p_gee"])
    for _, r in sig.iterrows():
        print(f"   {r['model']:<28} {r['feature']:<18} OR={r['odds_ratio']:.2f} "
              f"[{r['ci_low']:.2f}, {r['ci_high']:.2f}]  p={r['p_gee']:.3g}")
    if sig.empty:
        print("   (none)")

    # ----------------------------------------------- write
    results.to_csv(PROC / "rq2_results.csv", index=False)
    grid.to_csv(PROC / "cross_model_auc.csv")
    coefs.to_csv(PROC / "rq2_coefficients.csv", index=False)
    feature_log.to_csv(PROC / "rq2_features.csv", index=False)
    group_results.to_csv(PROC / "rq2_groups.csv", index=False)
    print("\nWrote rq2_results.csv, cross_model_auc.csv, rq2_coefficients.csv, "
          "rq2_features.csv, rq2_groups.csv to data/processed/.")


if __name__ == "__main__":
    main()
