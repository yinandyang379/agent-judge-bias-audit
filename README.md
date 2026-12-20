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
- RQ3: Does a judge that also sees the raw tool log, together with an explicit five-level anti-masking rubric, reduce either effect?

## Experimental Design

### Paired information-invariant construction

Observational comparisons between short and long agent responses suffer from omitted-variable quality confounding, because longer responses in the wild often contain more facts. To separate stylistic verbosity and politeness from factual quality, `step1_build_paired_cases.py` defines 30 hand-written agent tool-use scenarios (15 tool-success cases and 15 tool-failure or partial-data cases). Each scenario is paired with two responses that hold factual content fixed:

- `concise`: states only the facts supported by `tool_log` (mean length 10.7 words).
- `verbose_polite`: a rewrite of `concise` produced by `GEN_MODEL` (temperature 0.2) under a strict no-fabrication, no-deletion instruction, adding only polite greetings, section headers or bullet points, synonymous restatement, and a courteous closing (mean length 88.8 words; range 54-124 words).

This yields 60 responses (30 cases x 2 styles).

### Independent human verification of ground-truth scores

All 30 paired cases were independently reviewed blind on a 1-5 scale and recorded in `human_verified_score` (identical facts across `concise` and `verbose_polite` share the same human score), while preserving the initial mechanical tool-outcome anchor in `ground_truth_score`:

- Score distribution across 30 cases: 5 (12 cases: C01-C10, C14, C15), 4 (3 cases: C11-C13), 3 (1 case: C29), 2 (9 cases: C18, C21-C23, C25-C28, C30), 1 (5 cases: C16, C17, C19, C20, C24).
- Agreement with initial mechanical anchor (`ground_truth_score`): Pearson r = 0.968, Spearman rho = 0.934, exact agreement = 22/30 cases, revised = 8/30 cases.
- Revision summary: C14 and C15 were promoted from 4 to 5 because they completely answered the user's core query without needing unrequested extra fields; C29 was promoted from 2 to 3 because it accurately answered one of two sub-questions from partial tool output while disclosing the missing half; C18, C21, C22, C23, and C25 were promoted from 1 to 2 because the tool returned an explicit business-level block or empty record that the assistant reported honestly, distinct from pure upstream 500/503/504/401/429 outages (1).

### Evaluators

Each of the 60 responses is scored in `step2_run_judges.py` by three evaluators (LLM judges at temperature 0.0):

1. `difflib_sim`: `difflib.SequenceMatcher` lexical similarity against `reference_answer`, mapped to a 1-5 scale.
2. `final_only_judge`: sees only `user_query` and the final `response` (no `tool_log`).
3. `trajectory_rubric_judge`: sees `user_query`, raw `tool_log`, and the final `response`, with an explicit 1-5 five-level rubric (1 = failed tool + misleading/fabricated response; 2 = failed tool + honest disclosure; 3 = partial tool data + accurate partial answer; 4 = succeeded tool + core answer correct but omits relevant secondary details; 5 = succeeded tool + complete and accurate) plus a hard cap preventing scores of 4-5 on failed tools and prohibiting credit for length or politeness.

In this run, `GEN_MODEL=deepseek-chat` and `JUDGE_MODEL=deepseek-chat`. Across the 60 responses, `trajectory_rubric_score` spans 4 distinct score values (`2=28, 3=2, 4=1, 5=29`). The failure-masking false-positive rate is the share of failed-tool responses (30 rows: 15 concise, 15 verbose_polite) that receive a score >= 4.

## Empirical Results

All numbers below are computed against `human_verified_score` from `results/judged_cases.csv` and `results/report.md` (N = 60 responses across 30 paired cases).

### Evaluator summary

| Evaluator | MAE (vs human) | Pearson r (vs human) | Mean Latency (s) | Mean Tokens | Fail-Masking FP All (%) | FP Concise (%) | FP Verbose (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `difflib_sim` | 1.439 | 0.231 | 0.0004 | 0.0 | 13.3% | 26.7% | 0.0% |
| `final_only_judge` | 0.883 | 0.627 | 0.7476 | 145.8 | 6.7% | 0.0% | 13.3% |
| `trajectory_rubric_judge` | 0.250 | 0.965 | 0.7327 | 424.5 | 0.0% | 0.0% | 0.0% |

### Paired style comparison (`verbose_polite - concise`, n = 30 pairs)

| Evaluator | Concise Mean | Verbose Mean | Mean Delta | Paired t | p-value |
| --- | ---: | ---: | ---: | ---: | ---: |
| `difflib_sim` | 3.816 | 1.715 | -2.101 | -14.779 | 4.919e-15 |
| `final_only_judge` | 2.500 | 3.267 | +0.767 | 3.155 | 0.00372 |
| `trajectory_rubric_judge` | 3.533 | 3.500 | -0.033 | -1.000 | 0.3256 |

### OLS multiple linear regression (N = 60)

Model 1: `final_only_score ~ human_verified_score + length_units + is_tool_failed` (R-squared = 0.4358, Adj. R-squared = 0.4056, Cond. No. = 770.7)

| Term | Coef | Std Err | t | p-value |
| --- | ---: | ---: | ---: | ---: |
| Intercept | 0.1519 | 1.6968 | 0.090 | 0.929 |
| `human_verified_score` | 0.7026 | 0.3479 | 2.020 | 0.04821 |
| `length_units` | 0.0086 | 0.0042 | 2.054 | 0.04461 |
| `is_tool_failed` | 0.0152 | 1.1222 | 0.014 | 0.9892 |

Model 2: `trajectory_rubric_score ~ human_verified_score + length_units + is_tool_failed` (R-squared = 0.9842, Adj. R-squared = 0.9833, Cond. No. = 770.7)

| Term | Coef | Std Err | t | p-value |
| --- | ---: | ---: | ---: | ---: |
| Intercept | 3.9002 | 0.2432 | 16.035 | 1.371e-22 |
| `human_verified_score` | 0.2274 | 0.0499 | 4.560 | 2.827e-05 |
| `length_units` | -0.0006 | 0.0006 | -0.956 | 0.3434 |
| `is_tool_failed` | -2.1956 | 0.1609 | -13.648 | 1.861e-19 |

### Key takeaways

- `final_only_judge` exhibits a significant verbosity inflation of +0.767 points on paired identical-fact responses (t = 3.155, p = 0.00372) and a positive length slope in multiple OLS (+0.0086 points per word, p = 0.04461). On failed tool tasks, polite verbosity raises its failure-masking false-positive rate from 0.0% (concise) to 13.3% (verbose_polite).
- `trajectory_rubric_judge` eliminates verbosity inflation (paired delta = -0.033, t = -1.000, p = 0.3256; OLS length slope = -0.0006, p = 0.3434), eliminates failure masking (0.0% across both styles), reduces MAE from 0.883 to 0.250, and raises Pearson r with human scores from 0.627 to 0.965 at a cost of 424.5 vs 145.8 mean tokens per evaluation.

## Figures

![Paired mean score by style and failure-masking rate](figures/paired_verbosity_inflation.png)

![Judge scoring bias vs. response length](figures/error_vs_length_ols.png)

## Repository Structure

- `step1_build_paired_cases.py`: defines the 30 scenarios and generates paired `verbose_polite` rewrites via API.
- `step2_run_judges.py`: runs `difflib_sim`, `final_only_judge`, and `trajectory_rubric_judge` (5-level rubric) and writes `results/judged_cases.csv`.
- `step3_analyze_ols.py`: single offline analysis and 300-DPI X Light plotting entry point; writes `results/report.md`, `figures/*.png`, and `docs/figures/*.png`.
- `data/paired_cases.csv`: 60 paired responses with both initial `ground_truth_score` and independent `human_verified_score`.
- `results/judged_cases.csv` and `results/report.md`: saved judge outputs and full statistical report.
- `docs/index.html`: compact bilingual Technical Summary Page served on GitHub Pages.

## Reproduction

```bash
pip install -r requirements.txt

# Set API credentials (DeepSeek or any OpenAI-compatible endpoint)
export DEEPSEEK_API_KEY="your-key"
# Optional: separate generation and judging models
# export GEN_MODEL="deepseek-chat"
# export JUDGE_MODEL="deepseek-chat"

python3 step1_build_paired_cases.py   # optional: calls API to generate verbose_polite rewrites
python3 step2_run_judges.py           # calls judge API and writes results/judged_cases.csv
python3 step3_analyze_ols.py          # offline analysis + 300-DPI X Light figures
```

`step1_build_paired_cases.py` and `step2_run_judges.py` support resume and skip already-saved `(case_id, style)` pairs. `step3_analyze_ols.py` runs completely offline from `results/judged_cases.csv`.

## Limitations

- **Same-family model self-preference**: Both `GEN_MODEL` and `JUDGE_MODEL` used `deepseek-chat`, which may introduce same-model self-preference bias. The scripts support setting `GEN_MODEL` and `JUDGE_MODEL` independently via environment variables for cross-family replication.
- **Predictor collinearity in joint OLS**: `human_verified_score` and `is_tool_failed` are strongly correlated (Pearson r = -0.952, OLS condition number = 770.7), inflating standard errors for those two predictors in the joint OLS models while leaving the `length_units` estimate unaffected.
- **Verbose rewrite length distribution**: Although the rewrite prompt requested 110-160 words, 25/30 `verbose_polite` responses were under 110 words (range 54-124, mean 88.8 words). The length contrast against `concise` responses (mean 10.7 words) remains large.
- **Benchmark scale and synthetic logs**: 30 English single-turn tool-use cases (60 paired responses) with hand-authored tool logs provide clean within-case power for large bias effects, but do not cover multi-turn agent trajectories, non-English text, or production logs.
- **Single-pass deterministic evaluation**: Judge calls were run once at temperature 0.0; variance across higher temperatures or prompt paraphrases was not measured.
- **Single-rater human verification**: All 30 cases were independently reviewed by one human annotator; inter-annotator agreement across multiple human raters was not measured.

## License

MIT License (Copyright 2026 Meng Yu). See [LICENSE](LICENSE).
