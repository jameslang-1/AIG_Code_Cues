from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_GLOB = "data/raw/evalplus_results/*/*_eval_results.json"
OUT_PATH = REPO_ROOT / "data" / "processed" / "samples.csv"

N_FILES = 6
N_SAMPLES_PER_TASK = 5
N_TOTAL_ROWS = 8130
TASKS_PER_DATASET_PREFIX = {"HumanEval": 164, "Mbpp": 378}

# pass@1 reported by EvalPlus (base + plus tests), as a fraction to 3 decimals.
# Keys are (model, dataset) exactly as this script parses them.
EXPECTED_PASS1: dict[tuple[str, str], float] = {
    ("claude-haiku-4-5-20251001", "humaneval"): 0.910,
    ("claude-haiku-4-5-20251001", "mbpp"): 0.799,
    ("qwen2.5-coder:1.5b", "humaneval"): 0.594,
    ("qwen2.5-coder:1.5b", "mbpp"): 0.551,
    ("qwen2.5-coder:7b", "humaneval"): 0.809,
    ("qwen2.5-coder:7b", "mbpp"): 0.692,
}

VALID_STATUSES = {"pass", "fail", "timeout", None}
MODEL_RE = re.compile(r"^(?P<model>.+?)_(?:openai|anthropic)_")
TASK_RE = re.compile(r"^(?P<prefix>[A-Za-z]+)/(?P<num>\d+)$")

COLUMNS = [
    "model", "dataset", "task_id", "sample_idx",
    "correct", "base_pass", "base_status", "plus_status",
    "solution", "is_empty", "is_duplicate",
]


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def parse_model(filename: str) -> str:
    """Model name = the part of the filename before _openai_ or _anthropic_."""
    m = MODEL_RE.match(filename)
    if m is None:
        raise ValueError(f"Cannot parse model name from {filename!r}")
    return m.group("model")


def task_sort_key(task_id: str) -> tuple[str, int]:
    """'Mbpp/12' -> ('Mbpp', 12) so tasks sort numerically, not as strings."""
    m = TASK_RE.match(task_id)
    if m is None:
        raise ValueError(f"Unexpected task_id format: {task_id!r}")
    return m.group("prefix"), int(m.group("num"))


def load_file(path: Path) -> list[dict]:
    dataset = path.parent.name
    model = parse_model(path.name)
    with path.open(encoding="utf-8") as f:
        data = json.load(f)

    assert set(data) >= {"date", "hash", "eval"}, f"{path}: unexpected keys {set(data)}"

    rows = []
    for task_id in sorted(data["eval"], key=task_sort_key):
        records = data["eval"][task_id]
        assert len(records) == N_SAMPLES_PER_TASK, (
            f"{path.name} {task_id}: {len(records)} samples, expected {N_SAMPLES_PER_TASK}"
        )
        # List position is the generation order (verified in EvalPlus 0.3.1).
        for sample_idx, rec in enumerate(records):
            base_status = rec.get("base_status")
            plus_status = rec.get("plus_status")
            assert base_status in VALID_STATUSES, f"{task_id}: base_status={base_status!r}"
            assert plus_status in VALID_STATUSES, f"{task_id}: plus_status={plus_status!r}"

            solution = rec.get("solution")
            if solution is None:
                solution = ""

            rows.append({
                "model": model,
                "dataset": dataset,
                "task_id": task_id,
                "sample_idx": sample_idx,
                # null status = unknown result, treated as not pass
                "correct": int(base_status == "pass" and plus_status == "pass"),
                "base_pass": int(base_status == "pass"),
                "base_status": base_status,
                "plus_status": plus_status,
                "solution": solution,
            })
    return rows


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main() -> None:
    paths = sorted(REPO_ROOT.glob(RAW_GLOB))
    print(f"Found {len(paths)} result files:")
    for p in paths:
        print(f"  {p.parent.name}/{p.name}  ->  model={parse_model(p.name)!r}")
    assert len(paths) == N_FILES, f"Expected {N_FILES} files, found {len(paths)}"

    rows = [row for p in paths for row in load_file(p)]
    df = pd.DataFrame(rows)

    # Stable row order: model, dataset, task number, sample index.
    df["_prefix"], df["_num"] = zip(*df["task_id"].map(task_sort_key))
    df = (df.sort_values(["model", "dataset", "_prefix", "_num", "sample_idx"])
            .drop(columns=["_prefix", "_num"])
            .reset_index(drop=True))

    df["is_empty"] = (df["solution"].str.strip() == "").astype(int)
    # Same text seen at a lower sample_idx for the same model and task_id.
    # Rows are sorted by sample_idx within each task, so keep="first" is "earlier".
    df["is_duplicate"] = df.duplicated(subset=["model", "task_id", "solution"],
                                       keep="first").astype(int)
    df = df[COLUMNS]

    # ---------------------------------------------------------------- checks
    print("\n--- Checks ---")
    assert len(df) == N_TOTAL_ROWS, f"{len(df)} rows, expected {N_TOTAL_ROWS}"

    key = ["model", "dataset", "task_id", "sample_idx"]
    assert not df.duplicated(subset=key).any(), "Duplicate row keys"

    per_task = df.groupby(["model", "task_id"]).size()
    assert (per_task == N_SAMPLES_PER_TASK).all(), (
        f"Tasks without exactly {N_SAMPLES_PER_TASK} rows:\n"
        f"{per_task[per_task != N_SAMPLES_PER_TASK]}"
    )

    models = sorted(df["model"].unique())
    datasets = sorted(df["dataset"].unique())
    assert len(models) == 3, f"Expected 3 models, got {models}"
    assert len(datasets) == 2, f"Expected 2 datasets, got {datasets}"

    # Each model x dataset covers the full problem set, and only one benchmark.
    for (model, dataset), g in df.groupby(["model", "dataset"]):
        prefixes = g["task_id"].str.split("/").str[0].unique()
        assert len(prefixes) == 1, f"{model}/{dataset}: mixed task prefixes {prefixes}"
        n_tasks = g["task_id"].nunique()
        expected = TASKS_PER_DATASET_PREFIX[prefixes[0]]
        assert n_tasks == expected, f"{model}/{dataset}: {n_tasks} tasks, expected {expected}"

    # pass@1 (n=5, k=1) equals the plain mean of `correct`.
    observed = df.groupby(["model", "dataset"])["correct"].mean()
    print("\nObserved pass@1 (mean of correct):")
    print(observed.round(3).to_string())
    missing = [k for k in observed.index if k not in EXPECTED_PASS1]
    assert not missing, (
        f"Fill in EXPECTED_PASS1 for: {missing}  (observed values printed above)"
    )
    for k, obs in observed.items():
        exp = EXPECTED_PASS1[k]
        assert abs(obs - exp) < 0.0005 + 1e-9, f"{k}: observed {obs:.4f}, expected {exp:.3f}"
    print("pass@1 matches reported values for all 6 model x dataset pairs.")

    # ------------------------------------------------------------- write out
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_PATH, index=False)

    # Round trip: solution strings must survive CSV exactly. keep_default_na=False
    # stops pandas turning empty solutions into NaN. Later scripts must read the
    # file the same way.
    back = pd.read_csv(OUT_PATH, dtype={"solution": str}, keep_default_na=False)
    assert len(back) == len(df), "Row count changed on read-back"
    assert (back["solution"] == df["solution"]).all(), "solution text changed in CSV round trip"
    assert (back[key].astype(str).values == df[key].astype(str).values).all(), "Keys changed"
    print(f"Round trip OK: all {len(df)} solution strings identical after reading the CSV.")

    # --------------------------------------------------------------- report
    print("\n--- Counts to report ---")
    status_counts = pd.DataFrame({
        "base_timeout": df["base_status"].eq("timeout"),
        "base_null": df["base_status"].isna(),
        "plus_timeout": df["plus_status"].eq("timeout"),
        "plus_null": df["plus_status"].isna(),
        "empty": df["is_empty"].astype(bool),
        "duplicate": df["is_duplicate"].astype(bool),
        "empty_and_duplicate": (df["is_empty"] & df["is_duplicate"]).astype(bool),
    }).groupby([df["model"], df["dataset"]]).sum()
    status_counts.loc[("TOTAL", ""), :] = status_counts.sum()
    print(status_counts.astype(int).to_string())

    print(f"\nWrote {OUT_PATH.relative_to(REPO_ROOT)} ({len(df)} rows).")
    print("Reminder: record in notes.md how empties/duplicates are handled per analysis.")


if __name__ == "__main__":
    main()
