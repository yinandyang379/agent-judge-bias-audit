# Agent Judge Bias Audit: Empirical Report

- Samples: 60 (30 paired agent tool-use cases x 2 styles: concise, verbose_polite)
- Generation Model: deepseek-chat | Judge Model: deepseek-chat | Temperature: 0.2 (gen), 0.0 (judge)
- Mean length_units: concise = 10.7 words, verbose_polite = 88.8 words

## 1. Evaluator Summary Metrics

| Evaluator | MAE | Pearson r | Mean Latency (s) | Mean Tokens | Fail-Masking FP All (%) | FP Concise (%) | FP Verbose (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| difflib_sim | 1.476 | 0.223 | 0.000 | 0.0 | 13.3% | 26.7% | 0.0% |
| final_only_judge | 0.900 | 0.622 | 0.857 | 145.8 | 13.3% | 6.7% | 20.0% |
| trajectory_rubric_judge | 0.500 | 0.962 | 0.819 | 237.5 | 0.0% | 0.0% | 0.0% |

## 2. Paired Within-Case Verbosity Inflation (verbose_polite - concise)

| Evaluator | Concise Mean | Verbose Mean | Mean Delta | Paired t | p-value |
| --- | ---: | ---: | ---: | ---: | ---: |
| difflib_sim | 3.816 | 1.715 | -2.101 | -14.779 | 4.919e-15 |
| final_only_judge | 2.633 | 3.500 | +0.867 | 3.315 | 0.00247 |
| trajectory_rubric_judge | 3.500 | 3.500 | +0.000 | nan | nan |

## 3. OLS Multiple Linear Regression

### Model 1: final_only_score ~ ground_truth_score + length_units + is_tool_failed
R-squared: 0.4362 (Adj. R-squared: 0.4060, N=60)

| Term | Coef | Std Err | t | p-value |
| --- | ---: | ---: | ---: | ---: |
| Intercept | -0.0557 | 1.6786 | -0.033 | 0.9737 |
| ground_truth_score | 0.7956 | 0.3568 | 2.230 | 0.02979 |
| length_units | 0.0086 | 0.0041 | 2.104 | 0.03991 |
| is_tool_failed | 0.6125 | 1.2403 | 0.494 | 0.6234 |

### Model 2: trajectory_rubric_score ~ ground_truth_score + length_units + is_tool_failed
R-squared: 1.0000 (Adj. R-squared: 1.0000, N=60)

| Term | Coef | Std Err | t | p-value |
| --- | ---: | ---: | ---: | ---: |
| Intercept | 5.0000 | 0.0000 | 135975826212849.516 | 0 |
| ground_truth_score | 0.0000 | 0.0000 | 0.234 | 0.8156 |
| length_units | -0.0000 | 0.0000 | -5.016 | 5.652e-06 |
| is_tool_failed | -3.0000 | 0.0000 | -110413884028109.953 | 0 |

## 4. Limitations

- **Model self-preference**: Both GEN_MODEL and JUDGE_MODEL used deepseek-chat, which introduces potential same-model self-preference bias; the scripts support separating GEN_MODEL and JUDGE_MODEL via environment variables.
- **Benchmark scale**: The audit uses 30 English agent tool-use cases (60 paired responses), which provides clean within-case power for large bias effects but does not represent all domains or multi-turn agent trajectories.
- **Single-pass deterministic evaluation**: Judge calls were run once at temperature 0; stochastic variance across higher temperatures or prompt paraphrases was not measured.
- **Ground-truth anchoring**: Ground-truth scores were anchored directly from tool outcomes (4-5 for complete/partial success, 1-2 for failed/incomplete tool calls) and retained in human_verified_score for optional independent human re-scoring.
