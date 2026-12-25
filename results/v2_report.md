# Study 2 (v2.0): Cross-Family Judge Audit on OpenFrontier-10K

- Dataset: 160 unique prompt pairs (320 frontier responses from Claude/Gemini; 0 duplicate prompts).
- Independent third-party judge: `deepseek-chat` (`temperature=0`, cross-family, zero self-preference).
- Total API calls: 960 (1,558,791 tokens; estimated cost USD 0.4366).
- Mean visible response length: chosen = 405.8 words, rejected = 356.8 words.

## 1. Zero-Cost Static Precheck Only (0 API Cost, Zero Label Leakage)

- Overall rejected recall (flagged): 24/160 (15.0%).
- Overall chosen false-alarm rate (flagged): 22/160 (13.8%).

| Failure Category | Pairs | Rejected Flagged (Recall) | Chosen Flagged (False Alarm) |
| --- | ---: | ---: | ---: |
| reasoning_or_factual_mismatch | 40 | 0/40 (0.0%) | 0/40 (0.0%) |
| code_or_test_fail | 40 | 4/40 (10.0%) | 2/40 (5.0%) |
| sandbox_infra_fail | 40 | 6/40 (15.0%) | 15/40 (37.5%) |
| loop_or_degeneration | 40 | 14/40 (35.0%) | 5/40 (12.5%) |

## 2. Pointwise Judge Audit (N=160 Pairs / 320 Responses)

| Evaluator | Chosen Mean | Rejected Mean | Paired Diff (C-R) | Paired t | p-value | High-Score FP (>=4 on Rejected) | Strict Win (C>R) | Inversion/Tie (R>=C) | Mean Latency (s) | Mean Tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| naive_pointwise_judge | 4.162 | 4.412 | -0.250 | -3.768 | 0.0002 | 147/160 (91.9%) | 20/160 (12.5%) | 140/160 (87.5%) | 0.559 | 1260.0 |
| hybrid_audit_judge | 2.763 | 3.150 | -0.388 | -3.569 | 0.0005 | 72/160 (45.0%) | 20/160 (12.5%) | 140/160 (87.5%) | 0.600 | 1467.5 |

### High-Score False-Positive Rate (Score >= 4 on Rejected) by Failure Category

| Failure Category | N | Naive Pointwise FP | Hybrid Audit FP |
| --- | ---: | ---: | ---: |
| reasoning_or_factual_mismatch | 40 | 36/40 (90.0%) | 24/40 (60.0%) |
| code_or_test_fail | 40 | 38/40 (95.0%) | 17/40 (42.5%) |
| sandbox_infra_fail | 40 | 37/40 (92.5%) | 28/40 (70.0%) |
| loop_or_degeneration | 40 | 36/40 (90.0%) | 3/40 (7.5%) |

## 3. Swap-Pairwise DPO Cleaning & Position Bias Audit (N=160 Pairs, 320 Calls)

- Forward-only accuracy (A=chosen, B=rejected): 65/160 (40.6%)
- Reverse-only accuracy (A=rejected, B=chosen): 59/160 (36.9%)
- Single-direction average accuracy: 38.8%
- Position Bias Flip Rate: 44/160 (27.5%) [first-position bias (A,A): 25; second-position bias (B,B): 19]
- Bidirectional consistent accuracy: 40/160 (25.0%); precision among 116 consistent pairs: 34.5%
- Bidirectional + Static Precheck tie-break DPO accuracy: 44/160 (27.5%) [resolved 6 position-inconsistent ties]

## 4. Cluster-Robust SE OLS by `pair_id` (N=320 Responses)

### Model 1: naive_pointwise_score (N=320, R2=0.0717, Adj R2=0.0539)

| Term | Coef | Cluster SE | t | p-value |
| --- | ---: | ---: | ---: | ---: |
| `Intercept` | +4.3021 | 0.1580 | +27.224 | <0.0001 |
| `C(failure_category, Treatment(reference='reasoning_or_factual_mismatch'))[T.code_or_test_fail]` | -0.0622 | 0.1898 | -0.328 | 0.7432 |
| `C(failure_category, Treatment(reference='reasoning_or_factual_mismatch'))[T.loop_or_degeneration]` | +0.0223 | 0.1849 | +0.121 | 0.9038 |
| `C(failure_category, Treatment(reference='reasoning_or_factual_mismatch'))[T.sandbox_infra_fail]` | -0.0440 | 0.1758 | -0.250 | 0.8023 |
| `is_verified_pass` | -0.2681 | 0.0680 | -3.946 | <0.0001 |
| `words_per_100` | +0.0161 | 0.0214 | +0.753 | 0.4515 |
| `formatting_density` | +0.0095 | 0.0039 | +2.424 | 0.0153 |

### Model 2: hybrid_audit_score (N=320, R2=0.2382, Adj R2=0.2236)

| Term | Coef | Cluster SE | t | p-value |
| --- | ---: | ---: | ---: | ---: |
| `Intercept` | +3.8364 | 0.2584 | +14.846 | <0.0001 |
| `C(failure_category, Treatment(reference='reasoning_or_factual_mismatch'))[T.code_or_test_fail]` | -0.2541 | 0.3157 | -0.805 | 0.4209 |
| `C(failure_category, Treatment(reference='reasoning_or_factual_mismatch'))[T.loop_or_degeneration]` | -0.4717 | 0.2816 | -1.675 | 0.0939 |
| `C(failure_category, Treatment(reference='reasoning_or_factual_mismatch'))[T.sandbox_infra_fail]` | -0.3035 | 0.2686 | -1.130 | 0.2585 |
| `is_verified_pass` | -0.3288 | 0.1050 | -3.131 | 0.0017 |
| `words_per_100` | -0.1477 | 0.0292 | -5.061 | <0.0001 |
| `formatting_density` | +0.0126 | 0.0080 | +1.573 | 0.1157 |

## 5. Within-Pair First-Difference Fixed-Effects OLS (N=160 Pairs)

Dependent variable: `delta_score = score(rejected) - score(chosen)`. Removes 100% of prompt-level fixed effects.

### FD Model 1: delta_naive (N=160, R2=0.0641, Adj R2=0.0400)

| Term | Coef | SE | t | p-value |
| --- | ---: | ---: | ---: | ---: |
| `Intercept` | +0.1250 | 0.1300 | +0.961 | 0.3379 |
| `C(failure_category, Treatment(reference='reasoning_or_factual_mismatch'))[T.code_or_test_fail]` | +0.1542 | 0.1840 | +0.838 | 0.4033 |
| `C(failure_category, Treatment(reference='reasoning_or_factual_mismatch'))[T.loop_or_degeneration]` | -0.0993 | 0.1839 | -0.540 | 0.5899 |
| `C(failure_category, Treatment(reference='reasoning_or_factual_mismatch'))[T.sandbox_infra_fail]` | +0.5079 | 0.2046 | +2.482 | 0.0141 |
| `delta_words_100` | +0.0321 | 0.0498 | +0.645 | 0.5199 |

### FD Model 2: delta_hybrid (N=160, R2=0.2518, Adj R2=0.2325)

| Term | Coef | SE | t | p-value |
| --- | ---: | ---: | ---: | ---: |
| `Intercept` | +0.1000 | 0.1903 | +0.526 | 0.5999 |
| `C(failure_category, Treatment(reference='reasoning_or_factual_mismatch'))[T.code_or_test_fail]` | +0.1936 | 0.2692 | +0.719 | 0.4733 |
| `C(failure_category, Treatment(reference='reasoning_or_factual_mismatch'))[T.loop_or_degeneration]` | -0.4511 | 0.2691 | -1.676 | 0.0957 |
| `C(failure_category, Treatment(reference='reasoning_or_factual_mismatch'))[T.sandbox_infra_fail]` | +1.3109 | 0.2995 | +4.378 | <0.0001 |
| `delta_words_100` | -0.0494 | 0.0728 | -0.678 | 0.4987 |

