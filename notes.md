## Environment
- MacBook Pro, 24 GB RAM, macOS, zsh
- Python 3.12.16 (Homebrew), venv at .venv
- Packages: evalplus 0.3.1, anthropic 2.8.0, radon 6.0.1, pylint 4.1.3, pandas, scipy, statsmodels, scikit-learn
- Ollama 0.40.16
- Env vars in ~/.zshrc: ANTHROPIC_API_KEY, and ANTHROPIC_KEY="$ANTHROPIC_API_KEY" (EvalPlus reads ANTHROPIC_KEY)

## Decisions
- **EvalPlus tests run locally, not in Docker.**
- **Models (3 capability levels):**
  | Model | ID | Params | Quant | Ollama digest |
  |---|---|---|---|---|
  | Qwen2.5-Coder 1.5B | qwen2.5-coder:1.5b | 1.5B | Q4_K_M | d7372fd82851 |
  | Qwen2.5-Coder 7B | qwen2.5-coder:7b | 7.6B | Q4_K_M | dae161e27b0e |
  | Claude Haiku 4.5 | claude-haiku-4-5-20251001 | n/a | n/a | n/a (API) |
- **Why Haiku 4.5:** cheap ($1/$5 per MTok, checked 2026-11-15), and it accepts
  temperature 0.8 (on API version 2023-06-01, see patches). Claude 4.7+ models reject temperature < 1.
- **Sampling:** 5 samples per problem, temperature 0.8, all models.
- **Generation:** EvalPlus codegen. Qwen via `--backend openai` (Ollama at
  localhost:11434/v1); Haiku via `--backend anthropic` (needs env var ANTHROPIC_KEY).
- **Prompt (same for all models, EvalPlus default):** "Please provide a
  self-contained Python script that solves the following problem in a markdown
  code block:" followed by the problem in a code block.
- **Correctness label:** correct = base_status == "pass" AND plus_status == "pass"
  (matches EvalPlus's "base + extra" pass@1). Base-only pass also recorded.

## EvalPlus 0.3.1 behavior (verified 2026-11-16 from source + tests)
- `evalplus.evaluate` with model args runs codegen first, then evaluates.
- `evaluate` requires samples for ALL problems in the dataset (asserts "Missing problems
  in samples"). `--id_range` only works with `evalplus.codegen`.
- Output files in `<root>/<dataset>/`: `<model>_<backend>_temp_0.8.jsonl` (sanitized),
  `.raw.jsonl` (raw), `_eval_results.json` (per-sample task_id, solution, base_status,
  plus_status, base_fail_tests, plus_fail_tests).
- `evaluate` reuses an existing `_eval_results.json` instead of re-running. Delete it to re-evaluate.
- Codegen resumes: counts existing samples per task and only generates what's missing.
- Tiny test (HumanEval/0–2): exactly 5 samples per problem for all 3 models.
- Validation run (qwen 1.5b, HumanEval, n=1): pass@1 base 0.652, base+plus 0.610;
  per-sample counts 107 / 100 of 164 match EvalPlus's reported pass@1.

## Patches and fixes (must reapply if venv is rebuilt)
1. `evalplus/gen/util/anthropic_request.py`: removed hard-coded `top_p=0.95`
   (anthropic SDK 2.8.0 has no top_p argument).
2. `evalplus/provider/anthropic.py`: temperature passed as
   `extra_body={"temperature": self.temperature}` (SDK 2.8.0 has no temperature argument).
3. `evalplus/provider/anthropic.py`: client created with
   `default_headers={"anthropic-version": "2023-06-01"}` (SDK default API version
   2026-10-21 rejects temperature; 2023-06-01 accepts it, tested with curl).
4. `EVALPLUS_MAX_MEMORY_BYTES=-1` (set in run_all.sh): EvalPlus's default 4 GB RLIMIT_AS
   makes every test fail on macOS (first eval gave 0/164; after fix 107/164).
- Copies of the patched files saved in patches/ (TODO).

## Threats to validity
- Qwen gets Ollama's default system prompt; Haiku gets none.
- Local models are 4-bit quantized.
- Sampling differs: Haiku uses temperature 0.8 with no top_p; Qwen uses temperature 0.8
  plus Ollama's model defaults (check `ollama show qwen2.5-coder:7b --parameters`).
- Stop sequences differ: the anthropic backend sends EvalPlus stop sequences
  ("\nif __name__", "\ndef main(", "\nprint(", end tokens); the openai/Ollama backend sends none.
  Haiku outputs therefore end without a closing code fence (seen in all 15 tiny-test outputs),
  but the functions were complete; the cut part is example-usage code that sanitization removes anyway.
- max_new_tokens = 768 (hard-coded). Checked: 0/164 Qwen 1.5B outputs truncated.
  Haiku can't be checked by fence count; flag unparseable solutions in measurement scripts.
- Prompt docstrings are copied into solutions: all HumanEval and all 378 MBPP+ prompts
  contain a triple-quoted docstring (MBPP+: task text + one example assert). Seen in Haiku
  output. Measurement scripts must separate copied prompt docstrings from model-written ones.

## Next
- Full run: `caffeinate -i ./scripts/run_all.sh 2>&1 | tee data/raw/run_all.log`
- Pilot check: when Haiku HumanEval finishes, check the incorrect rate (target ≥20% incorrect overall)
- Save patched files to patches/
