from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
PROC = REPO_ROOT / "data" / "processed"
SAMPLES_PATH = PROC / "samples.csv"
STATIC_PATH = PROC / "cues_static.csv"
SOL_DIR = PROC / "solutions"
OUT_PATH = PROC / "cues_lint.csv"
SYMBOLS_PATH = PROC / "cues_lint_symbols.csv"

N_TOTAL_ROWS = 8130
KEY = ["model", "dataset", "task_id", "sample_idx"]
TYPES = ["fatal", "error", "warning", "refactor", "convention"]
DISABLED = ",".join([
    "duplicate-code",
    "missing-module-docstring",
    "missing-function-docstring",
    "missing-class-docstring",
    "import-error",
    "missing-final-newline",
    "line-too-long",
    "trailing-whitespace",
])
PYLINT_USAGE_ERROR = 32  # exit-code bit pylint sets for a bad command line


def safe_model(model: str) -> str:
    return model.replace(":", "_")


def file_name(dataset: str, task_id: str, sample_idx: int) -> str:
    number = task_id.split("/")[1]
    return f"{dataset.lower()}_{number}_s{sample_idx}.py"


def run_pylint(folder: Path) -> list[dict]:
    cmd = [
        sys.executable, "-m", "pylint",
        "-j", "0",
        "--recursive=y",
        "--output-format=json2",
        f"--disable={DISABLED}",
        str(folder.relative_to(REPO_ROOT)),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO_ROOT)
    # Non-zero exit is normal: pylint exits non-zero whenever it reports messages.
    if proc.returncode & PYLINT_USAGE_ERROR or not proc.stdout.strip():
        raise RuntimeError(f"pylint failed on {folder} (exit {proc.returncode}):\n"
                           f"{proc.stderr[-2000:]}")
    out = json.loads(proc.stdout)
    assert set(out) >= {"messages", "statistics"}, f"Unexpected pylint keys: {set(out)}"
    return out["messages"]


def main() -> None:
    samples = pd.read_csv(SAMPLES_PATH, dtype={"solution": str}, keep_default_na=False)
    static = pd.read_csv(STATIC_PATH, usecols=KEY + ["lloc"])
    assert len(samples) == N_TOTAL_ROWS and len(static) == N_TOTAL_ROWS

    # ------------------------------------------------ 1. write solution files
    if SOL_DIR.exists():
        shutil.rmtree(SOL_DIR)  # regenerated from samples.csv every run
    file_to_key: dict[Path, dict[str, tuple]] = {}
    for rec in samples.itertuples(index=False):
        folder = SOL_DIR / safe_model(rec.model) / rec.dataset
        folder.mkdir(parents=True, exist_ok=True)
        name = file_name(rec.dataset, rec.task_id, rec.sample_idx)
        path = folder / name
        assert not path.exists(), f"File name collision: {path}"
        path.write_text(rec.solution, encoding="utf-8")
        file_to_key.setdefault(folder, {})[name] = (
            rec.model, rec.dataset, rec.task_id, rec.sample_idx)

    n_files = sum(1 for _ in SOL_DIR.rglob("*.py"))
    assert n_files == N_TOTAL_ROWS, f"Wrote {n_files} .py files, expected {N_TOTAL_ROWS}"
    print(f"Wrote {n_files} solution files to {SOL_DIR.relative_to(REPO_ROOT)}/")

    # ------------------------------------------------ 2. lint each folder
    type_counts: dict[tuple, Counter] = {}
    symbol_counts: dict[tuple, Counter] = {}
    for folder in sorted(file_to_key):
        names = file_to_key[folder]
        t0 = time.time()
        messages = run_pylint(folder)
        print(f"  {folder.relative_to(SOL_DIR)}: {len(names)} files, "
              f"{len(messages)} messages, {time.time() - t0:.0f}s")
        if messages:
            print(f"    first message path as reported: {messages[0]['path']!r}")
        for msg in messages:
            fname = Path(msg["path"]).name
            assert fname in names, f"pylint reported unknown file {msg['path']!r}"
            key = names[fname]
            if msg["type"] in TYPES:
                type_counts.setdefault(key, Counter())[msg["type"]] += 1
            symbol_counts.setdefault(key, Counter())[(msg["symbol"], msg["type"])] += 1

    # ------------------------------------------------ 3. per-sample table
    # Start from every sample, so files with no messages get zeros, not NaN.
    rows = []
    for rec in samples[KEY].itertuples(index=False):
        key = tuple(rec)
        counts = type_counts.get(key, Counter())
        rows.append({**dict(zip(KEY, key)), **{f"lint_{t}": counts[t] for t in TYPES}})
    df = pd.DataFrame(rows)
    df["lint_total"] = df[[f"lint_{t}" for t in TYPES]].sum(axis=1)

    df = df.merge(static, on=KEY, how="left", validate="one_to_one")
    lloc = df["lloc"].astype(float)
    df["lint_per_10_lloc"] = np.where(lloc > 0, df["lint_total"] * 10 / lloc, np.nan)
    df = df.drop(columns="lloc")

    sym_rows = [
        {**dict(zip(KEY, key)), "symbol": sym, "type": typ, "count": n}
        for key, c in symbol_counts.items() for (sym, typ), n in c.items()
    ]
    symbols = (pd.DataFrame(sym_rows, columns=KEY + ["symbol", "type", "count"])
                 .sort_values(KEY + ["symbol"]).reset_index(drop=True))

    # ------------------------------------------------ 4. checks
    print("\n--- Checks ---")
    assert len(df) == N_TOTAL_ROWS, f"{len(df)} rows"
    assert not df.duplicated(subset=KEY).any(), "Duplicate keys"
    count_cols = [f"lint_{t}" for t in TYPES] + ["lint_total"]
    assert df[count_cols].notna().all().all(), "NaN in lint counts"
    assert (df[KEY].astype(str).values == samples[KEY].astype(str).values).all(), \
        "Row keys/order differ from samples.csv"
    assert int(df["lint_total"].sum()) == int(
        symbols.loc[symbols["type"].isin(TYPES), "count"].sum()), \
        "Per-sample totals don't match the symbol table"
    print(f"{len(df)} rows, keys match samples.csv, no NaN counts.")
    print(f"Samples with zero lint messages: {(df['lint_total'] == 0).sum()}")

    print("\nMean lint messages per sample:")
    print(df.groupby(["model", "dataset"])[count_cols + ["lint_per_10_lloc"]]
            .mean().round(2).to_string())

    print("\nTop 15 symbols (total count, samples affected):")
    top = (symbols.groupby(["symbol", "type"])["count"]
                  .agg(total="sum", samples="size")
                  .sort_values("total", ascending=False).head(15))
    print(top.to_string())

    # ------------------------------------------------ 5. write
    df.to_csv(OUT_PATH, index=False)
    symbols.to_csv(SYMBOLS_PATH, index=False)
    print(f"\nWrote {OUT_PATH.relative_to(REPO_ROOT)} ({len(df)} rows) and "
          f"{SYMBOLS_PATH.relative_to(REPO_ROOT)} ({len(symbols)} rows).")


if __name__ == "__main__":
    main()
