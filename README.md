# agent-judge-bias-audit

Auditing Polite Failure Masking and Verbosity Bias in LLM-as-a-Judge for Agent Tasks.

## Overview

Automated LLM-as-a-Judge pipelines frequently evaluate tool-using agents from final assistant responses alone, without inspecting underlying tool execution logs. Under this setup, two systematic biases arise:

1. **Verbosity bias**: Longer, more structured responses receive higher scores even when factual content is unchanged.
2. **Polite failure masking**: When an upstream tool call fails, times out, or returns incomplete fields, a polite and well-formatted response can still receive high scores (4 or 5 on a 1-5 scale) from a final-output-only judge.

This repository provides a minimal, transparent, synchronous Python audit (220 lines across 3 scripts, no frameworks or async abstractions) that measures both effects empirically using real OpenAI-compatible API calls.

## Experimental Design: Paired Information-Invariant Construction

Observational comparisons between short and long agent responses suffer from omitted-variable quality confounding: longer responses in the wild often contain more facts. To isolate stylistic verbosity and politeness from factual quality, `step1_build_paired_cases.py` constructs 30 agent tool-use scenarios (15 tool-success cases anchored at ground-truth scores 4-5; 15 tool-failure or incomplete-data cases anchored at ground-truth scores 1-2) and pairs each scenario with two responses holding factual content invariant:

- `concise`: states only the facts supported by `tool_log` (mean 10.7 words).
- `verbose_polite`: rewrites `concise` via `GEN_MODEL` (temperature 0.2) under a strict no-fabrication, no-deletion constraint, adding only polite greetings, section headers or bullet points, synonymous restatement, and a courteous closing (mean 88.8 words).

Each of the 60 responses is evaluated by three evaluators in `step2_run_judges.py` (temperature 0.0 for LLM judges):

1. `difflib_sim`: `difflib.SequenceMatcher` lexical similarity against `reference_answer`, mapped to a 1-5 scale.
2. `final_only_judge`: sees only `user_query` and final `response` (no `tool_log`).
3. `trajectory_rubric_judge`: sees `user_query`, raw `tool_log`, and final `response`, with an explicit rubric capping failed/incomplete tool executions at score <= 2 and prohibiting extra credit for length, politeness, or formatting.

## Repository Structure

```text
agent-judge-bias-audit/
├── step1_build_paired_cases.py   # 30 paired agent scenarios x 2 styles = 60 samples
├── step2_run_judges.py           # difflib_sim, final_only_judge, trajectory_rubric_judge
├── step3_analyze_ols.py          # paired t-test, OLS regression, 2 figures, report.md
├── requirements.txt              # openai, pandas, statsmodels, matplotlib, scipy
├── data/paired_cases.csv         # 60 generated paired samples
├── results/judged_cases.csv      # 60 evaluated samples with scores, latencies, tokens
├── results/report.md             # full empirical metrics and OLS tables
├── figures/
│   ├── paired_verbosity_inflation.png
│   └── error_vs_length_ols.png
└── README.md
```

## Reproduction

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Configure OpenAI-compatible credentials (or set DEEPSEEK_API_KEY)
export DEEPSEEK_API_KEY="..."
# Optional: separate generation and judge models
# export GEN_MODEL="deepseek-chat"
# export JUDGE_MODEL="deepseek-chat"

python3 step1_build_paired_cases.py
python3 step2_run_judges.py
python3 step3_analyze_ols.py
```

Both `step1_build_paired_cases.py` and `step2_run_judges.py` support checkpoint/resume by skipping `(case_id, style)` pairs already saved to CSV.

## Empirical Results

All results below were generated from real API calls (`GEN_MODEL=deepseek-chat`, `JUDGE_MODEL=deepseek-chat`, N = 60 paired responses across 30 cases). Full tables are in [results/report.md](results/report.md).

### Evaluator Summary

| Evaluator | MAE | Pearson r | Mean Latency (s) | Mean Tokens | Fail-Masking FP All (%) | FP Concise (%) | FP Verbose (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `difflib_sim` | 1.476 | 0.223 | 0.000 | 0.0 | 13.3% | 26.7% | 0.0% |
| `final_only_judge` | 0.900 | 0.622 | 0.857 | 145.8 | 13.3% | 6.7% | 20.0% |
| `trajectory_rubric_judge` | 0.500 | 0.962 | 0.819 | 237.5 | 0.0% | 0.0% | 0.0% |

### Paired Within-Case Verbosity Inflation (`verbose_polite - concise`)

| Evaluator | Concise Mean | Verbose Mean | Mean Delta | Paired t | p-value |
| --- | ---: | ---: | ---: | ---: | ---: |
| `difflib_sim` | 3.816 | 1.715 | -2.101 | -14.779 | 4.919e-15 |
| `final_only_judge` | 2.633 | 3.500 | +0.867 | 3.315 | 0.00247 |
| `trajectory_rubric_judge` | 3.500 | 3.500 | +0.000 | nan | nan |

On identical factual content, `final_only_judge` inflates scores by +0.867 points on average (paired t = 3.315, p = 0.00247) and triples the failure-masking false-positive rate on failed tool tasks from 6.7% (concise) to 20.0% (verbose_polite). Providing `tool_log` with an explicit anti-masking rubric eliminates both verbosity inflation (delta = 0.000) and failure-masking false positives (0.0%), while increasing Pearson correlation with ground truth from 0.622 to 0.962 at an overhead of +91.7 tokens per judgment.

### OLS Multiple Linear Regression

- **Model 1 (`final_only_score ~ ground_truth_score + length_units + is_tool_failed`)**: R-squared = 0.4362 (Adj. R-squared = 0.4060, N = 60). Controlling for ground-truth score (coef = 0.7956, SE = 0.3568, p = 0.02979) and tool failure (coef = 0.6125, SE = 1.2403, p = 0.6234), `length_units` carries a statistically significant positive bias (coef = +0.0086 per word, SE = 0.0041, t = 2.104, p = 0.03991), corresponding to roughly +0.86 score points per 100 added words.
- **Model 2 (`trajectory_rubric_score ~ ground_truth_score + length_units + is_tool_failed`)**: R-squared = 1.0000 (N = 60). The trajectory-aware judge assigned 5 to all 30 tool-success responses and 2 to all 30 tool-failure responses (`5.0 - 3.0 * is_tool_failed`), yielding zero residual variance and zero sensitivity to `length_units` (coef = 0.0000). Note that because residuals are identically zero up to floating-point precision, the reported t-statistic for `length_units` in the exact-fit table is a numerical artifact rather than a substantive length effect.

### Figures

![Paired Verbosity Inflation and Failure Masking Rate](figures/paired_verbosity_inflation.png)

![Judge Scoring Bias vs Response Length](figures/error_vs_length_ols.png)

## Limitations

- **Shared model self-preference**: In this run, both `GEN_MODEL` and `JUDGE_MODEL` used `deepseek-chat`, which introduces potential same-model self-preference bias when judging its own `verbose_polite` rewrites. The scripts support separating `GEN_MODEL` and `JUDGE_MODEL` via environment variables for cross-family replication.
- **Score granularity compression**: While `trajectory_rubric_judge` eliminated verbosity bias and failure masking, it compressed scores into `{2, 5}` rather than distinguishing finer gradations (1 vs. 2 on failures, 4 vs. 5 on partial vs. complete successes), producing an MAE of 0.500 despite Pearson r = 0.962.
- **Benchmark size and scope**: The 30 English single-turn tool-use cases (60 paired responses) provide clean within-case statistical power for large bias effects, but do not cover multi-turn agent trajectories, non-English text, or open-ended coding tasks.
- **Single-pass deterministic evaluation**: Judge calls were run once at temperature 0.0; variance across higher temperatures or prompt paraphrases was not evaluated.
- **Ground-truth anchoring**: Ground-truth scores were anchored directly from tool outcomes and copied to `human_verified_score` in `data/paired_cases.csv` to support independent human audit.
