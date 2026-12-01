from __future__ import annotations

import argparse
import ast
import io
import math
import re
import tokenize
import warnings
from pathlib import Path

import pandas as pd
from radon.complexity import cc_visit
from radon.metrics import mi_visit
from radon.raw import analyze
from radon.visitors import Function

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
IN_PATH = REPO_ROOT / "data" / "processed" / "samples.csv"
OUT_PATH = REPO_ROOT / "data" / "processed" / "cues_static.csv"

N_TOTAL_ROWS = 8130
KEY = ["model", "dataset", "task_id", "sample_idx"]
SEED = 42

MI_MULTI = False                 # see module docstring
EXCLUDED_NAMES = {"self", "cls"}
SNAKE_RE = re.compile(r"^[a-z_][a-z0-9_]*$")
PARSE_ERRORS = (SyntaxError, ValueError, tokenize.TokenError, RecursionError)

CUE_COLUMNS = [
    "parse_ok", "entry_found",
    "n_comments", "comment_density",
    "has_docstring", "docstring_copied", "n_docstrings",
    "loc", "sloc", "lloc",
    "n_functions", "cc_entry", "cc_max", "mi",
    "n_names", "mean_name_len", "frac_single_char", "frac_snake_case",
]
INT_COLUMNS = [
    "parse_ok", "entry_found", "n_comments", "has_docstring", "docstring_copied",
    "n_docstrings", "loc", "sloc", "lloc", "n_functions", "cc_entry", "cc_max",
    "n_names",
]
FUNC_NODES = (ast.FunctionDef, ast.AsyncFunctionDef)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def norm_ws(s: str) -> str:
    return " ".join(s.split())


def find_entry(tree: ast.Module, entry_point: str):
    """Last top-level def named entry_point (the one Python would call)."""
    found = None
    for node in tree.body:
        if isinstance(node, FUNC_NODES) and node.name == entry_point:
            found = node
    return found


def prompt_docstring(prompt: str, entry_point: str) -> str | None:
    """Docstring of the entry function as written in a HumanEval prompt."""
    try:
        tree = ast.parse(prompt)
    except SyntaxError:
        return None
    node = find_entry(tree, entry_point)
    return ast.get_docstring(node) if node is not None else None


def all_arg_nodes(args: ast.arguments) -> list[ast.arg]:
    out = list(args.posonlyargs) + list(args.args) + list(args.kwonlyargs)
    if args.vararg:
        out.append(args.vararg)
    if args.kwarg:
        out.append(args.kwarg)
    return out


def iter_functions(blocks):
    """All radon Function blocks (functions, methods) plus nested closures."""
    for b in blocks:
        if isinstance(b, Function):
            yield b
            yield from iter_functions(b.closures)
        else:  # radon Class: its methods are already listed flat by cc_visit
            continue


def introduced_names(tree: ast.Module, entry_node, entry_point: str) -> set[str]:
    entry_params: set[str] = set()
    entry_arg_ids: set[int] = set()
    if entry_node is not None:
        for a in all_arg_nodes(entry_node.args):
            entry_params.add(a.arg)
            entry_arg_ids.add(id(a))

    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
        elif isinstance(node, FUNC_NODES) and node.name != entry_point:
            names.add(node.name)
        elif isinstance(node, ast.arg) and id(node) not in entry_arg_ids:
            names.add(node.arg)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            names.add(node.name)

    excluded = EXCLUDED_NAMES | entry_params | {entry_point}
    return {n for n in names if n not in excluded and n.strip("_") != ""}


def empty_cues(parse_ok: int = 0) -> dict:
    cues = {c: math.nan for c in CUE_COLUMNS}
    cues["parse_ok"] = parse_ok
    return cues


def measure(code: str, entry_point: str, prompt_doc: str | None,
            is_humaneval: bool) -> dict:
    """All static cues for one solution. Caller silences SyntaxWarning."""
    if code.strip() == "":
        return empty_cues()
    try:
        tree = ast.parse(code)
    except PARSE_ERRORS:
        return empty_cues()

    cues = empty_cues(parse_ok=1)

    # Comments (inline and full-line)
    toks = tokenize.generate_tokens(io.StringIO(code).readline)
    cues["n_comments"] = sum(1 for t in toks if t.type == tokenize.COMMENT)

    # Length (radon raw: sloc excludes comment, blank and docstring lines)
    raw = analyze(code)
    cues["loc"], cues["sloc"], cues["lloc"] = raw.loc, raw.sloc, raw.lloc
    cues["comment_density"] = cues["n_comments"] / raw.sloc if raw.sloc > 0 else math.nan

    # Docstrings
    entry_node = find_entry(tree, entry_point)
    cues["entry_found"] = int(entry_node is not None)
    entry_doc = ast.get_docstring(entry_node) if entry_node is not None else None
    if entry_node is not None:
        cues["has_docstring"] = int(entry_doc is not None)
    if is_humaneval and prompt_doc is not None:
        cues["docstring_copied"] = int(entry_doc is not None
                                       and norm_ws(entry_doc) == norm_ws(prompt_doc))
    cues["n_docstrings"] = sum(
        1 for n in ast.walk(tree)
        if isinstance(n, FUNC_NODES + (ast.ClassDef,)) and ast.get_docstring(n) is not None
    )
    cues["n_functions"] = sum(1 for n in ast.walk(tree) if isinstance(n, FUNC_NODES))

    # Complexity
    blocks = cc_visit(code)
    funcs = list(iter_functions(blocks))
    entry_blocks = [b for b in blocks
                    if isinstance(b, Function) and not b.is_method and b.name == entry_point]
    if entry_node is not None and entry_blocks:
        cues["cc_entry"] = max(entry_blocks, key=lambda b: b.lineno).complexity
    if funcs:
        cues["cc_max"] = max(f.complexity for f in funcs)
    cues["mi"] = mi_visit(code, multi=MI_MULTI)

    # Naming
    names = introduced_names(tree, entry_node, entry_point)
    cues["n_names"] = len(names)
    if names:
        cues["mean_name_len"] = sum(len(n) for n in names) / len(names)
        cues["frac_single_char"] = sum(len(n) == 1 for n in names) / len(names)
        cues["frac_snake_case"] = sum(bool(SNAKE_RE.match(n)) for n in names) / len(names)
    return cues


def load_problems() -> dict[str, dict]:
    from evalplus.data import get_human_eval_plus, get_mbpp_plus
    problems = {}
    for source in (get_human_eval_plus(), get_mbpp_plus()):
        for task_id, p in source.items():
            problems[task_id] = {"entry_point": p["entry_point"], "prompt": p["prompt"]}
    return problems


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", type=int, default=0,
                    help="print N random samples with their cues for hand-checking")
    args = ap.parse_args()

    # keep_default_na=False: empty solutions must stay "" (not NaN)
    samples = pd.read_csv(IN_PATH, dtype={"solution": str}, keep_default_na=False)
    assert len(samples) == N_TOTAL_ROWS, f"samples.csv has {len(samples)} rows"

    problems = load_problems()
    missing = sorted(set(samples["task_id"]) - set(problems))
    assert not missing, f"{len(missing)} task_ids not in EvalPlus data, e.g. {missing[:5]}"

    # Prompt docstrings for HumanEval, parsed once per problem
    he_docs = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        for tid, p in problems.items():
            if tid.startswith("HumanEval/"):
                he_docs[tid] = prompt_docstring(p["prompt"], p["entry_point"])
    n_no_prompt_doc = sum(v is None for v in he_docs.values())

    rows, errors = [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        for rec in samples.itertuples(index=False):
            ep = problems[rec.task_id]["entry_point"]
            is_he = rec.task_id.startswith("HumanEval/")
            try:
                cues = measure(rec.solution, ep, he_docs.get(rec.task_id), is_he)
            except PARSE_ERRORS as e:  # parsed by ast, but a later step failed
                cues = empty_cues(parse_ok=1)
                errors.append((rec.model, rec.task_id, rec.sample_idx, repr(e)))
            rows.append({**{k: getattr(rec, k) for k in KEY}, **cues})

    df = pd.DataFrame(rows, columns=KEY + CUE_COLUMNS)
    for c in INT_COLUMNS:
        df[c] = df[c].astype("Int64")

    # ---------------------------------------------------------------- checks
    print("--- Checks ---")
    assert len(df) == N_TOTAL_ROWS, f"{len(df)} rows"
    assert not df.duplicated(subset=KEY).any(), "Duplicate keys"
    assert (df[KEY].astype(str).values == samples[KEY].astype(str).values).all(), \
        "Row keys/order differ from samples.csv"
    print(f"{len(df)} rows, keys match samples.csv.")
    if n_no_prompt_doc:
        print(f"NOTE: {n_no_prompt_doc} HumanEval prompts had no parseable docstring "
              "(docstring_copied is NaN for those).")
    if errors:
        print(f"WARNING: {len(errors)} samples parsed but failed in tokenize/radon "
              "(cues NaN, parse_ok=1). First few:")
        for e in errors[:5]:
            print("   ", e)

    grp = df.groupby(["model", "dataset"])
    print("\nParse and entry-point coverage:")
    print(pd.DataFrame({
        "n": grp.size(),
        "parse_fail": grp["parse_ok"].apply(lambda s: int((s == 0).sum())),
        "entry_not_found": grp["entry_found"].apply(lambda s: int((s == 0).sum())),
    }).to_string())

    print("\nCue summary by dataset (median [min, max]; NaN count):")
    for dataset, g in df.groupby("dataset"):
        print(f"\n  {dataset}")
        for c in CUE_COLUMNS[2:]:
            s = g[c].astype(float)
            if s.notna().sum() == 0:
                print(f"    {c:<18} all NaN")
                continue
            flag = "   <- constant" if s.nunique() == 1 else ""
            print(f"    {c:<18} {s.median():8.3f} [{s.min():.3g}, {s.max():.3g}]"
                  f"  NaN={int(s.isna().sum())}{flag}")

    # Near-constant cues are reported, not modelled
    print("\nShare of samples with the most common value (>= 0.95 is near-constant):")
    for dataset, g in df.groupby("dataset"):
        for c in CUE_COLUMNS[2:]:
            s = g[c].dropna()
            if len(s) and s.value_counts(normalize=True).iloc[0] >= 0.95:
                top = s.value_counts(normalize=True)
                print(f"  {dataset:<10} {c:<18} value={top.index[0]} share={top.iloc[0]:.3f}")

    # ---------------------------------------------------------------- write
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_PATH, index=False)
    back = pd.read_csv(OUT_PATH)
    assert len(back) == N_TOTAL_ROWS and not back.duplicated(subset=KEY).any()
    print(f"\nWrote {OUT_PATH.relative_to(REPO_ROOT)} ({len(df)} rows).")

    # ------------------------------------------------------------- hand-check
    if args.show:
        merged = samples.merge(df, on=KEY)
        for _, r in merged.sample(n=args.show, random_state=SEED).iterrows():
            print("\n" + "=" * 78)
            print(f"{r.model} | {r.task_id} | s{r.sample_idx} | correct={r.correct} "
                  f"| entry={problems[r.task_id]['entry_point']}")
            print("-" * 78)
            print(r.solution)
            print("-" * 78)
            print(", ".join(f"{c}={r[c]}" for c in CUE_COLUMNS))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                try:
                    tree = ast.parse(r.solution)
                    ep = problems[r.task_id]["entry_point"]
                    print("names:", sorted(introduced_names(tree, find_entry(tree, ep), ep)))
                except SyntaxError:
                    pass


if __name__ == "__main__":
    main()
