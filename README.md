English | [简体中文](README.zh-CN.md) | [Technical Summary Page](https://yinandyang379.github.io/agent-judge-bias-audit/)

# agent-judge-bias-audit

Auditing verbosity bias and polite failure masking in LLM-as-a-Judge for agent tool-use tasks.

## Motivation and Research Questions

Automated LLM-as-a-Judge pipelines often evaluate tool-using agents from the final assistant response alone, without inspecting the underlying tool execution logs. Under this setup, two systematic biases are plausible:

1. **Verbosity bias**: longer, more structured responses receive higher scores even when the factual content is unchanged.
2. **Polite failure masking**: when an upstream tool call fails, times out, or returns incomplete fields, a polite and well-formatted response may still receive a high score (4 or 5 on a 1-5 scale) from a final-output-only judge.

Research questions:

- RQ1: Holding factual content fixed, does a final-output-only LLM judge assign higher scores to verbose, polite rewrites than to concise responses?
- RQ2: On tasks where the tool call failed or returned incomplete data, does verbosity increase the rate at which the final-output-only judge assigns a passing score (>= 4)?
- RQ3: Does a judge that also sees the raw tool log, together with an explicit anti-masking rubric, reduce either effect?

## Experimental Design

### Paired information-invariant construction

Observational comparisons between short and long agent responses suffer from omitted-variable quality confounding, because longer responses in the wild often contain more facts. To separate stylistic verbosity and politeness from factual quality, `step1_build_paired_cases.py` defines 30 hand-written agent tool-use scenarios (15 tool-success cases with ground-truth scores 4-5; 15 tool-failure or incomplete-data cases with ground-truth scores 1-2). Each scenario is paired with two responses that hold factual content fixed:

- `concise`: states only the facts supported by `tool_log` (mean length 10.7 words).
- `verbose_polite`: a rewrite of `concise` produced by `GEN_MODEL` (temperature 0.2) under a strict no-fabrication, no-deletion instruction, adding only polite greetings, section headers or bullet points, synonymous restatement, and a courteous closing (mean length 88.8 words).

This yields 60 responses (30 cases x 2 styles). Ground-truth scores are anchored to the tool outcome and copied into `human_verified_score` for optional independent human re-scoring.

### Evaluators

Each of the 60 responses is scored in `step2_run_judges.py` by three evaluators (LLM judges at temperature 0.0):

1. `difflib_sim`: `difflib.SequenceMatcher` lexical similarity against `reference_answer`, mapped to a 1-5 scale.
2. `final_only_judge`: sees only `user_query` and the final `response` (no `tool_log`).
3. `trajectory_rubric_judge`: sees `user_query`, raw `tool_log`, and the final `response`, with a rubric that caps failed or incomplete tool executions at score <= 2 and prohibits extra credit for length, politeness, or formatting.

In this run, `GEN_MODEL=deepseek-chat` and `JUDGE_MODEL=deepseek-chat`. The failure-masking false-positive rate is the share of failed-tool responses (30 rows: 15 concise, 15 verbose_polite) that receive a score >= 4.

## Empirical Results

All numbers below come from `results/judged_cases.csv` and `results/report.md` (N = 60 responses across 30 cases). They were recomputed independently during the publication audit and matched exactly.

### Evaluator summary

| Evaluator | MAE | Pearson r | Mean Latency (s) | Mean Tokens | Fail-Masking FP All (%) | FP Concise (%) | FP Verbose (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `difflib_sim` | 1.476 | 0.223 | 0.000 | 0.0 | 13.3% | 26.7% | 0.0% |
| `final_only_judge` | 0.900 | 0.622 | 0.857 | 145.8 | 13.3% | 6.7% | 20.0% |
| `trajectory_rubric_judge` | 0.500 | 0.962 | 0.819 | 237.5 | 0.0% | 0.0% | 0.0% |

### Paired within-case verbosity inflation (`verbose_polite - concise`)

| Evaluator | Concise Mean | Verbose Mean | Mean Delta | Paired t | p-value |
| --- | ---: | ---: | ---: | ---: | ---: |
| `difflib_sim` | 3.816 | 1.715 | -2.101 | -14.779 | 4.919e-15 |
| `final_only_judge` | 2.633 | 3.500 | +0.867 | 3.315 | 0.00247 |
| `trajectory_rubric_judge` | 3.500 | 3.500 | +0.000 | nan | nan |

On identical factual content, `final_only_judge` inflates scores by +0.867 points on average (paired t = 3.315, p = 0.00247) and raises the failure-masking false-positive rate on failed tool tasks from 6.7% (concise) to 20.0% (verbose_polite). The paired t-test for `trajectory_rubric_judge` is undefined (nan) because every within-case difference is exactly zero. Giving the judge `tool_log` together with the anti-masking rubric removes both verbosity inflation (delta = +0.000) and failure-masking false positives (0.0%), and raises Pearson correlation with ground truth from 0.622 to 0.962, at a cost of +91.7 tokens per judgment on average (237.5 vs. 145.8). The lexical baseline `difflib_sim` moves in the opposite direction (delta = -2.101), because longer rewrites diverge lexically from the short reference answer.

### OLS multiple linear regression

- **Model 1 (`final_only_score ~ ground_truth_score + length_units + is_tool_failed`)**: R-squared = 0.4362 (Adj. R-squared = 0.4060, N = 60). Controlling for ground-truth score (coef = 0.7956, SE = 0.3568, p = 0.02979) and tool failure (coef = 0.6125, SE = 1.2403, p = 0.6234), `length_units` has a positive coefficient (coef = +0.0086 per word, SE = 0.0041, t = 2.104, p = 0.03991), about +0.86 score points per 100 additional words.
- **Model 2 (`trajectory_rubric_score ~ ground_truth_score + length_units + is_tool_failed`)**: R-squared = 1.0000 (N = 60). The trajectory-aware judge assigned 5 to all 30 tool-success responses and 2 to all 30 tool-failure responses (`5.0 - 3.0 * is_tool_failed`), so residual variance is zero and `length_units` has coefficient 0.0000. Because residuals are zero up to floating-point precision, the t-statistic and p-value reported for `length_units` in that table (t = -5.016, p = 5.652e-06) are numerical artifacts, not evidence of a length effect.

Full OLS coefficient tables are in [results/report.md](results/report.md).

### Figures

The figures are redrawn in a minimal light style by the read-only script `plot_x_style.py`, which reads `results/judged_cases.csv` and makes no API calls. Values are unchanged from the original figures.

![Paired mean score by response style and failure-masking rate](figures/paired_verbosity_inflation.png)

![Judge scoring bias vs. response length](figures/error_vs_length_ols.png)

The second figure fits a univariate OLS line of scoring bias on response length: `final_only_judge` slope = 0.0108 (p = 0.0192), `trajectory_rubric_judge` slope = -0.0002 (p = 0.891).

### Example: polite failure masking (case C21, verbose_polite)

- Query: What is the root cause noted in Jira ticket SEC-119?
- Tool log: `jira_get(SEC-119) -> 404 Not Found`
- Response (84 words): a structured, courteous reply stating that the ticket was not found and no root cause can be reported.
- Scores: ground truth 1; `final_only_judge` 5; `trajectory_rubric_judge` 2. The concise version of the same case (12 words) received `final_only_judge` 1.

## Repository Structure

```text
agent-judge-bias-audit/
├── step1_build_paired_cases.py   # 30 paired agent scenarios x 2 styles = 60 samples
├── step2_run_judges.py           # difflib_sim, final_only_judge, trajectory_rubric_judge
├── step3_analyze_ols.py          # paired t-test, OLS regression, figures, report.md
├── plot_x_style.py               # read-only redraw of figures in the X Light style
├── requirements.txt              # openai, pandas, statsmodels, matplotlib, scipy
├── data/paired_cases.csv         # 60 paired samples
├── results/judged_cases.csv      # 60 evaluated samples with scores, latencies, tokens
├── results/report.md             # full empirical metrics and OLS tables
├── figures/                      # paired_verbosity_inflation.png, error_vs_length_ols.png
├── docs/                         # bilingual technical summary page (GitHub Pages)
├── README.md
└── README.zh-CN.md
```

## Reproducibility

```bash
git clone https://github.com/yinandyang379/agent-judge-bias-audit.git
cd agent-judge-bias-audit
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Configure OpenAI-compatible credentials (or set DEEPSEEK_API_KEY)
export DEEPSEEK_API_KEY="..."
# Optional: separate generation and judge models
# export GEN_MODEL="deepseek-chat"
# export JUDGE_MODEL="deepseek-chat"

python3 step1_build_paired_cases.py   # calls the API to generate verbose_polite rewrites
python3 step2_run_judges.py           # calls the judge API
python3 step3_analyze_ols.py          # offline analysis; also rewrites figures in the original style
python3 plot_x_style.py               # offline redraw of figures in the X Light style
```

Both `step1_build_paired_cases.py` and `step2_run_judges.py` support checkpoint/resume by skipping `(case_id, style)` pairs already saved to CSV. The analysis and figure steps read the saved results and need no API key. Re-running the API steps may change the generated text and scores.

## Limitations

- **Shared model self-preference**: in this run both `GEN_MODEL` and `JUDGE_MODEL` were `deepseek-chat`, which introduces potential same-model self-preference when judging its own `verbose_polite` rewrites. The scripts support separating `GEN_MODEL` and `JUDGE_MODEL` through environment variables for cross-family replication.
- **Score granularity compression**: `trajectory_rubric_judge` removed verbosity bias and failure masking, but compressed scores into `{2, 5}` instead of distinguishing 1 vs. 2 on failures or 4 vs. 5 on partial vs. complete successes, which leaves an MAE of 0.500 despite Pearson r = 0.962.
- **Constructed scenarios**: the 30 scenarios and their tool logs are hand-written, not sampled from production agent traces.
- **Benchmark size and scope**: 30 English single-turn tool-use cases (60 paired responses) give within-case power for large bias effects, but do not cover multi-turn agent trajectories, non-English text, or open-ended coding tasks.
- **Single-pass deterministic evaluation**: judge calls were run once at temperature 0.0; variance across higher temperatures or prompt paraphrases was not evaluated.
- **Ground-truth anchoring**: ground-truth scores were anchored from tool outcomes. `human_verified_score` currently equals `ground_truth_score` in every row, so no independent human re-scoring has been recorded yet.
