# Project notes

## Setup
- MacBook Pro (24 GB, macOS, zsh), Python 3.12.16 (Homebrew), venv in .venv.
- Main packages: evalplus 0.3.1, anthropic 2.8.0, radon 6.0.1, pylint 4.1.3, pandas 3.1.1,
  scipy 1.18.1, statsmodels 0.15.0, scikit-learn 1.9.1. Everything is pinned in requirements.txt.
- Ollama 0.40.16. EvalPlus tests run locally, not in Docker.
- ~/.zshrc sets ANTHROPIC_API_KEY, plus ANTHROPIC_KEY="$ANTHROPIC_API_KEY" because that's
  the name EvalPlus looks for.
- .gitignore covers .venv, .DS_Store and data/processed/solutions/.

## Models and generation
| Model | ID | Params | Quant | Ollama digest |
|---|---|---|---|---|
| Qwen2.5-Coder 1.5B | qwen2.5-coder:1.5b | 1.5B | Q4_K_M | d7372fd82851 |
| Qwen2.5-Coder 7B | qwen2.5-coder:7b | 7.6B | Q4_K_M | dae161e27b0e |
| Claude Haiku 4.5 | claude-haiku-4-5-20251001 | n/a | n/a | n/a (API) |

- I picked Haiku 4.5 because it's cheap ($1/$5 per MTok as of 2026-11-15) and still accepts
  temperature 0.8 on API version 2023-06-01. Claude 4.7+ rejects anything below 1.
- 5 samples per problem at temperature 0.8 for every model, on HumanEval+ (164) and MBPP+ (378).
- Qwen runs through Ollama (`--backend openai`, localhost:11434/v1); Haiku through
  `--backend anthropic`.
- All models get EvalPlus's default prompt: "Please provide a self-contained Python script
  that solves the following problem in a markdown code block:" plus the problem.
- A sample counts as correct only if it passes both the base and the extra tests, which
  matches EvalPlus's "base + extra" pass@1. Base-only pass is recorded too.

## Things I learned about EvalPlus 0.3.1
- `evalplus.evaluate` runs codegen and then the tests. It needs samples for every problem;
  `--id_range` only works with `evalplus.codegen`.
- It reuses an existing `_eval_results.json`, so delete that file to force a re-evaluation.
  Codegen picks up where it left off if interrupted.
- Output files: `<model>_<backend>_temp_0.8.jsonl` (cleaned code), `.raw.jsonl` (full
  replies) and `_eval_results.json` (statuses). In the results file, each problem's samples
  are listed in generation order, so the list position is the sample number.
- Extra tests run even when base tests fail.
- EvalPlus cleans each reply before testing it: it keeps only the imports, functions and
  classes the solution needs, and drops module docstrings, stray comments, example usage
  and prints. So my cues measure the code that was actually tested.
- The "invalid escape sequence '\w'" warnings during codegen are harmless. They come from
  EvalPlus parsing regex code (e.g. Mbpp/454).
- Sanity checks before the full run: the tiny test (HumanEval/0–2) gave exactly 5 samples
  per problem, and a 1-sample Qwen 1.5B HumanEval run gave pass@1 0.652 base / 0.610 base + extra.

## EvalPlus patches (redo these if the venv is ever rebuilt)
Copies of the patched files are in patches/.
1. `gen/util/anthropic_request.py`: removed the hard-coded `top_p=0.95` (SDK 2.8.0 doesn't
   take top_p).
2. `provider/anthropic.py`: temperature is passed through
   `extra_body={"temperature": self.temperature}`.
3. `provider/anthropic.py`: the client sends `anthropic-version: 2023-06-01`, because the
   SDK's default version (2026-10-21) rejects temperature.
4. `export EVALPLUS_MAX_MEMORY_BYTES=-1` before every run. EvalPlus's default 4 GB memory cap
   makes every test fail on macOS (0/164 before the fix, 107/164 after).

## Full run (Nov 16–17)
I ran each model and dataset as its own command rather than all at once through
run_all.sh, so I could pause between runs and check results. Qwen 7B on MBPP got
interrupted once and resumed without problems. Codegen took 15–60 min per run and testing
2–5 min. All 6 files have every problem with exactly 5 samples (8,130 total).

| Model | HumanEval+ base | HumanEval+ base + extra | MBPP+ base | MBPP+ base + extra |
|---|---|---|---|---|
| Qwen 1.5B | 0.635 | 0.594 | 0.646 | 0.551 |
| Qwen 7B | 0.861 | 0.809 | 0.811 | 0.692 |
| Haiku | 0.950 | 0.910 | 0.925 | 0.799 |

Haiku only got about 9% wrong on HumanEval, under my 20% target. I ran MBPP anyway, where
it got about 20% wrong, or about 17% across both datasets. I kept Haiku, with the low
error rate noted as a limitation.

## Building the sample table (Script 1)
- One row per sample. The mean of `correct` matches EvalPlus's pass@1 for all 6 runs.
- No timeouts, missing statuses or empty solutions.
- Read samples.csv with `keep_default_na=False`, or empty strings turn into NaN.
- **Duplicates:** 1,046 samples (12.9%) are exact repeats of an earlier sample for the same
  problem (Haiku 608, Qwen 1.5B 200, Qwen 7B 238). I'm keeping them all, since a repeat is
  real model behaviour. The within-problem check and grouped CV folds take care of the
  dependence. I didn't run a no-duplicates version.
- **Broken samples:** 2 don't parse (both Qwen 1.5B, MBPP), so they're dropped from the
  analysis. 50 more parse but have no entry function (Haiku 7, Qwen 1.5B 39, Qwen 7B 4),
  and all 50 are wrong. I don't use "entry function found" as a cue, because it basically
  gives away the answer.

## Measuring cues (Scripts 2 and 3)
- **MI:** radon with `multi=False`, so copied HumanEval docstrings don't count as comments.
  MI tops out at 100 (the MBPP median), so it's not great at telling short solutions apart.
- **Length:** sloc/lloc, which skip comments, blank lines and docstrings. loc includes them.
- **Complexity:** cc_entry is the entry function's complexity (the last def with that name);
  cc_max is the highest across all functions, including nested ones.
- **Docstrings:** docstring_copied flags HumanEval solutions whose docstring matches the
  prompt's (MBPP: n/a).
- **Names:** unique names the model introduced itself (variables, loop variables, helper
  functions and their parameters, `except ... as e`). I left out the entry function's name
  and parameters in both datasets, since HumanEval's prompt fixes them, plus self/cls and `_`.
  379 HumanEval and 1,465 MBPP samples introduce no names at all.
- **Basically constant:** frac_snake_case (~99%) and n_functions in MBPP (98%).
- **Pylint:** one run per model/dataset folder, json2 output, matched back by file name.
  I turned off checks that measure the pipeline or the prompt rather than the model:
  - duplicate-code: compares files with each other
  - missing-module-docstring: EvalPlus strips module docstrings
  - missing-function/class-docstring: my docstring cues already cover these
  - import-error: depends on my venv
  - missing-final-newline: fired on 8,128 of 8,130 files because of how EvalPlus stores code
  - line-too-long and trailing-whitespace: mostly inherited from HumanEval prompts
- **Lint counts:** lint_total = fatal + error + warning + refactor + convention. After the
  disabling, 5,624 samples have no messages. One Qwen 7B HumanEval sample has 133
  `reimported` warnings, which alone pushes that group's mean warning count to 1.01.
- invalid-name and too-many-branches overlap a bit with the naming and complexity cues.

## RQ1: Do cues differ between correct and incorrect code? (Script 4)
- For each model and cue: Mann–Whitney U, Cliff's delta (positive = higher in correct
  code), and Holm correction across cues. Delta thresholds: < 0.147 negligible, < 0.33
  small, < 0.474 medium, larger = large. **TODO: find and cite the original source (Romano
  et al., 2006).**
- Robustness check: within-problem Wilcoxon test (simpler to explain than GEE), only on
  problems where 1–4 of the 5 samples are correct. Mixed problems: Haiku 30, Qwen 1.5B 235,
  Qwen 7B 153. Haiku's check is weak.
- Cues that never vary within a model are reported but not tested (e.g. Haiku always writes
  a docstring; Qwen 7B never does on MBPP).
- **Result:** wrong code tends to be longer, more commented and more complex, but most of
  that disappears within problems, so it's mainly a difficulty effect. Exceptions: Haiku's
  loc holds up (p_holm = 0.038), and for Qwen 1.5B, correct attempts at the same problem
  actually have *more* comments.

## RQ2: Can cues predict correctness? (Script 5)
- Same 5 folds for everything: StratifiedGroupKFold, grouped by task_id, seed 42.
- Model: StandardScaler → LogisticRegression. Metrics: ROC AUC (mean ± SD over folds) and
  average precision with "incorrect" as the positive class.
- Features: is_mbpp, sloc, loc, n_comments, n_docstrings, cc_max, mi, n_names, lint_warning,
  lint_refactor, lint_convention.
  - Left out on purpose: cues with lots of NaNs or that leak the answer (entry_found,
    has_docstring, cc_entry, name ratios, docstring_copied) and derived lint totals.
  - Dropped as near-constant: n_functions, lint_error, lint_fatal.
  - Dropped as redundant: lloc (rho 0.97 with sloc), comment_density (0.91 with n_comments).
  - cc_max set to 0 for the 17 samples with no function.
- Odds ratios come with GEE confidence intervals clustered by problem. loc and sloc split
  the length signal, so I read them together.
- **Result:** length alone gets AUC 0.600 (Qwen 1.5B), 0.674 (Qwen 7B) and 0.725 (Haiku).
  Adding every other cue moves that by −0.015 to +0.026, which is within noise. A random
  forest does no better.
- Training on one model and testing on another gives AUC 0.59–0.73, so the pattern
  transfers. Qwen 1.5B is the hardest to predict either way.
- **Group tests:** I added each cue group to the length baseline and compared fold by fold
  (it only counts if the gain beats its SD and shows up in at least 4 of 5 folds). The only
  real gain is documentation for Qwen 1.5B (+0.019, 5/5 folds). Nothing helps Haiku or
  Qwen 7B.

## Reproducibility
- Fixed seeds and sorted inputs everywhere; rerunning Script 5 gives identical results.
- Scripts were tested on fake data under Python 3.13; the real runs used 3.12.

## Limitations to mention
- The models aren't treated identically: Qwen gets Ollama's default system prompt and
  sampling defaults; Haiku gets no system prompt, no top_p, and EvalPlus stop sequences
  (so its replies end without a closing code fence, but the functions are complete).
- Qwen models are 4-bit quantized.
- Max output is 768 tokens. No Qwen 1.5B outputs were cut off, and only 2 samples overall
  fail to parse.
- Prompts leak into the code: HumanEval fixes names and docstrings. I handle this with
  docstring_copied and by excluding entry names; EvalPlus strips copied MBPP docstrings.
- Haiku has few wrong answers (~17%) and only 30 mixed problems, so its results are shaky.
- Cues describe the cleaned-up code, not the full reply.
- EvalPlus tests can still miss bugs.
- I kept duplicates and didn't run a version without them.
- MI caps at 100, and the disabled lint checks were my judgement call.

## Still to do
- Find and cite the source for the Cliff's delta thresholds.
- Maybe: rerun RQ1/RQ2 without duplicates.
- Write the paper (8 pages, IEEE two-column) and the AI Use Statement.
- Make sure the README explains how to rebuild the environment and run Scripts 1–5.
