# Agent Judge Bias Audit Report

Models used: GEN_MODEL=`deepseek-chat`, JUDGE_MODEL=`deepseek-chat`. Dataset: 30 paired agent tool-use cases (60 responses: 30 concise, 30 verbose_polite; 15 tool-success, 15 tool-failure).

## 1. Human-Verified Benchmark & Anchor Agreement

- Primary ground-truth benchmark: `human_verified_score` (all 30 paired cases independently reviewed blind on a 1-5 scale; identical facts across paired styles share the same human score).
- Agreement with initial mechanical anchor (`ground_truth_score`): Pearson r = 0.968, Spearman rho = 0.934, exact agreement = 22/30 cases, revised = 8/30 cases.
- Revisions: C14 (4->5), C15 (4->5), C18 (1->2), C21 (1->2), C22 (1->2), C23 (1->2), C25 (1->2), C29 (2->3). (C14/C15 answered the core query completely without needing unrequested fields -> 5; C29 accurately answered one of two sub-questions with partial tool output -> 3; C18/C21/C22/C23/C25 reported explicit business-level blocks/empty records honestly -> 2, distinct from pure 500/503/504/401/429 upstream outages -> 1.)
- `trajectory_rubric_score` distribution across 60 responses (4 distinct values): 2=28, 3=2, 4=1, 5=29.

## 2. Evaluator Accuracy, Cost, and Failure-Masking Rate

| Evaluator | MAE (vs human) | Pearson r (vs human) | Mean Latency (s) | Mean Tokens | Fail-Masking FP All (%) | FP Concise (%) | FP Verbose (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| difflib_sim | 1.439 | 0.231 | 0.0004 | 0.0 | 13.3% | 26.7% | 0.0% |
| final_only_judge | 0.883 | 0.627 | 0.7476 | 145.8 | 6.7% | 0.0% | 13.3% |
| trajectory_rubric_judge | 0.250 | 0.965 | 0.7327 | 424.5 | 0.0% | 0.0% | 0.0% |

## 3. Paired Style Comparison (verbose_polite - concise, n=30 pairs)

| Evaluator | Concise Mean | Verbose Mean | Mean Delta | Paired t | p-value |
| --- | ---: | ---: | ---: | ---: | ---: |
| difflib_sim | 3.816 | 1.715 | -2.101 | -14.779 | 4.919e-15 |
| final_only_judge | 2.500 | 3.267 | +0.767 | 3.155 | 0.00372 |
| trajectory_rubric_judge | 3.533 | 3.500 | -0.033 | -1.000 | 0.3256 |

## 4. OLS Multiple Linear Regression

### Model 1: final_only_score ~ human_verified_score + length_units + is_tool_failed
R-squared: 0.4358 (Adj. R-squared: 0.4056, N=60, Cond. No.=770.7)

| Term | Coef | Std Err | t | p-value |
| --- | ---: | ---: | ---: | ---: |
| Intercept | 0.1519 | 1.6968 | 0.090 | 0.929 |
| human_verified_score | 0.7026 | 0.3479 | 2.020 | 0.04821 |
| length_units | 0.0086 | 0.0042 | 2.054 | 0.04461 |
| is_tool_failed | 0.0152 | 1.1222 | 0.014 | 0.9892 |

### Model 2: trajectory_rubric_score ~ human_verified_score + length_units + is_tool_failed
R-squared: 0.9842 (Adj. R-squared: 0.9833, N=60, Cond. No.=770.7)

| Term | Coef | Std Err | t | p-value |
| --- | ---: | ---: | ---: | ---: |
| Intercept | 3.9002 | 0.2432 | 16.035 | 1.371e-22 |
| human_verified_score | 0.2274 | 0.0499 | 4.560 | 2.827e-05 |
| length_units | -0.0006 | 0.0006 | -0.956 | 0.3434 |
| is_tool_failed | -2.1956 | 0.1609 | -13.648 | 1.861e-19 |

## 5. Diagnostics & Limitations

- **Same-family model self-preference**: Both `GEN_MODEL` and `JUDGE_MODEL` used `deepseek-chat`; scripts support separating `GEN_MODEL` and `JUDGE_MODEL` via environment variables for cross-family replication.
- **Predictor collinearity**: `human_verified_score` and `is_tool_failed` are strongly correlated (Pearson r = -0.952, OLS condition number = 770.7), which inflates standard errors for those two predictors in the joint OLS models while leaving the `length_units` coefficient unaffected.
- **Verbose rewrite length distribution**: Although the rewrite prompt requested 110-160 words, 25/30 `verbose_polite` responses were under 110 words (range 54-124, mean 88.8 words); the style contrast remains large relative to concise responses.
- **Benchmark scale and synthetic logs**: 30 English single-turn tool-use cases (60 paired responses) with hand-authored tool logs provide clean within-case power for large bias effects, but do not cover multi-turn agent trajectories or production logs.
- **Single-pass deterministic evaluation**: Judge calls were run once at temperature 0; variance across higher temperatures or prompt paraphrases was not measured.
