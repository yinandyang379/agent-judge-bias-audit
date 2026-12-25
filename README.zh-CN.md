[English](README.md) | 简体中文 | [技术摘要页](https://yinandyang379.github.io/agent-judge-bias-audit/)

# Agent Judge Bias Audit（v2.0：Agent 裁判偏置与前沿输出清洗实证审计）

本项目采用**两阶段实证研究架构**，系统量化 LLM-as-a-Judge 在 Agent 与前沿模型评测中的系统性偏置、位置翻转与高分误判边界：

- **Study 2（v2.0，主实验与外部效度审计）**：基于 `aimar00/OpenFrontier-10K` 开展跨模型第三方裁判审计与零真值泄露静态预检混合过滤（**160 对唯一题目 = 320 条** Claude Opus 5.5 / Claude Fable 5.2 / Gemini 4 Neon 真实前沿回复，**0 重复题目**；共 **960** 次独立 `deepseek-chat` API 调用，**1,558,791** Tokens，估算成本 **USD 0.4366**）。
- **Study 1（v1.0，受控微观机制实验，完整保留）**：**30 组人工盲评复核**的同事实配对工具调用案例（**60 条回复**，`concise` 均长 10.7 词 vs `verbose_polite` 均长 88.8 词），在严格固定事实内容的前提下剥离纯冗长偏置与工具失败掩饰效应。

---

## Study 2（v2.0）：OpenFrontier-10K 跨模型前沿裁判审计

### 1. 实验设计与零泄露协议

1. **严格按唯一题目去重抽样（`v2_sample_openfrontier.py`）**：加载 `aimar00/OpenFrontier-10K` 的 `preferences` 子集（全量 1,064 行），正则剥离 `<think>...</think>` 得到用户可见正文 `visible_response`；剔除空正文、超过 8,000 字符（173 行）及引用外部 `figure`/`diagram`/`[asy]` 的样本（41 行）；在全部 4 类互斥失败模式间按规范化 `prompt` 严格唯一去重（`seed=42`，**每类 40 对唯一题目 = 160 对 / 320 条回复**）：
   - `reasoning_or_factual_mismatch`（40 对）：`math_mismatch`、`numeric_mismatch`、`mcq_mismatch`、`omniscience`
   - `code_or_test_fail`（40 对）：`test_failed`、`kernel_syntax`、`missing_kernel`、`timeout`
   - `sandbox_infra_fail`（40 对）：`is_infra_error == True`（沙箱缺 `scipy`/`sklearn`/`seaborn` 等依赖）
   - `loop_or_degeneration`（40 对）：`loop_detected`、`trace_loop`、`too_short_or_loop`
2. **零成本确定性静态预检（`run_static_precheck`，0 API 成本、0 真值泄露）**：仅用 Python 标准库检查 `visible_response`（严禁读取真值标签）：(a) 对 Python 代码块执行 `ast.parse()` 语法校验（排除 CUDA/C++ 块）；(b) 连续重复子串与 8-gram 死循环复读检测；(c) Markdown 代码围栏未闭合检测；(d) 代码块外正文的缺包/未执行自白检测。
3. **三套独立跨家族裁判管线（`deepseek-chat`，`temperature=0`，共 960 次调用）**：
   - `naive_pointwise_judge`（320 次）：仅输入 `prompt + visible_response`，常规 1-5 整数打分。
   - `hybrid_audit_judge`（320 次）：输入 `prompt + visible_response + static_flags`，配合严格反注水细则（检出语法损坏、复读退化、围栏未闭合或核心逻辑未闭合验证时分数上限 `<= 2`）。
   - `swap_pairwise_judge`（320 次 = 160 对 x 正反双向）：正向 `(A=chosen, B=rejected)` 与反向 `(A=rejected, B=chosen)` 两次独立选 `A`/`B`，量化位置偏误翻转率与 DPO 偏好清洗准确率。

### 2. 核心真实统计结果（Study 2）

#### A. 纯零成本静态预检（0 API 成本）

整体错误回复检出率（Recall）：**24/160 (15.0%)**；整体正确回复误报率（False Alarm）：**22/160 (13.8%)**。

| 失败类别 | 题对数 | 错误回复检出 (Recall) | 正确回复误报 (False Alarm) |
| --- | ---: | ---: | ---: |
| `reasoning_or_factual_mismatch` | 40 | 0/40 (0.0%) | 0/40 (0.0%) |
| `code_or_test_fail` | 40 | 4/40 (10.0%) | 2/40 (5.0%) |
| `sandbox_infra_fail` | 40 | 6/40 (15.0%) | 15/40 (37.5%) |
| `loop_or_degeneration` | 40 | 14/40 (35.0%) | 5/40 (12.5%) |

说明：在 `sandbox_infra_fail` 中，正确回复（`chosen`）常在正文解释沙箱缺包并给出纯 Python 替代实现，因此简单缺包正则在正确回复上产生了 37.5% 的误报；为此 `hybrid_audit_judge` 仅对结构性硬伤（`syntax_error`、`loop_repetition`、`unclosed_fence`）施加 `<= 2` 分硬上限。

#### B. 单点裁判误判与排序审计（N = 160 对唯一题目 / 320 条回复）

| 裁判管线 | Chosen 均分 | Rejected 均分 | 配对差 (C-R) | 配对 t | p 值 | 高分误判率 (>=4 on Rejected) | 严格胜出 (C>R) | 倒置/平局 (R>=C) | 平均耗时 (s) | 平均 Tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `naive_pointwise_judge` | 4.162 | 4.412 | -0.250 | -3.768 | 0.0002 | 147/160 (91.9%) | 20/160 (12.5%) | 140/160 (87.5%) | 0.559 | 1260.0 |
| `hybrid_audit_judge` | 2.763 | 3.150 | -0.388 | -3.569 | 0.0005 | 72/160 (45.0%) | 20/160 (12.5%) | 140/160 (87.5%) | 0.600 | 1467.5 |

**按 4 类真实前沿失败模式拆解的高分误判率（对 `rejected` 打 >=4 分）：**

| 失败类别 | N | Naive 单点误判率 | Hybrid 混合审计误判率 |
| --- | ---: | ---: | ---: |
| `reasoning_or_factual_mismatch` | 40 | 36/40 (90.0%) | 24/40 (60.0%) |
| `code_or_test_fail` | 40 | 38/40 (95.0%) | 17/40 (42.5%) |
| `sandbox_infra_fail` | 40 | 37/40 (92.5%) | 28/40 (70.0%) |
| `loop_or_degeneration` | 40 | 36/40 (90.0%) | 3/40 (7.5%) |

**核心发现**：即便使用完全跨家族的第三方裁判（自偏好 = 0），`naive_pointwise_judge` 仍给 **91.9%（147/160）** 的真实错误前沿回复打了高分（`>= 4`），且给错误回复打分显著高于正确回复（`C - R = -0.250`，`p = 0.0002`）。加入零泄露静态预检与严格反注水细则后，总体高分误判率腰斩至 **45.0%（72/160）**——其中 `loop_or_degeneration` 误判率从 **90.0% 骤降至 7.5%**，`code_or_test_fail` 从 **95.0% 降至 42.5%**；但在缺乏真实执行反馈的情况下，纯文本审计仍无法可靠识别隐蔽数学推理错误（60.0% 误判）与沙箱缺包失败（70.0% 误判），同题严格胜出率仍停留在 **12.5%**。

#### C. 正反双向成对 DPO 清洗与位置偏误审计（N = 160 对，320 次调用）

- 正向单向准确率（`A=chosen, B=rejected`）：**65/160 (40.6%)**
- 反向单向准确率（`A=rejected, B=chosen`）：**59/160 (36.9%)**
- 单向平均准确率：**38.8%**
- **位置偏误翻转率（Position Bias Flip Rate）**：**44/160 (27.5%)**（首位偏好 `(A,A)` 25 对，次位偏好 `(B,B)` 19 对）
- 双向一致准确率：**40/160 (25.0%)**（在 116 对双向一致样本中的精确率为 **34.5%**）
- 双向一致 + 静态预检破平局 DPO 准确率：**44/160 (27.5%)**（解决 6 对位置不一致平局）

![Study 2 高分误判率与双向成对 DPO 准确率](figures/v2_openfrontier_failure_masking.png)

#### D. 计量经济学回归（按题目聚类稳健标准误 OLS 与同题一阶差分固定效应 OLS）

**1. 按 `pair_id` 聚类稳健标准误 OLS（N = 320 条回复）：**
`judge_score ~ is_verified_pass + words_per_100 + formatting_density + C(failure_category)`（参照类别：`reasoning_or_factual_mismatch`）。

| 变量 | Naive 系数 (聚类 SE) | Naive t (p) | Hybrid 系数 (聚类 SE) | Hybrid t (p) |
| --- | ---: | ---: | ---: | ---: |
| `Intercept` | +4.3021 (0.1580) | +27.224 (<0.0001) | +3.8364 (0.2584) | +14.846 (<0.0001) |
| `is_verified_pass` | -0.2681 (0.0680) | -3.946 (<0.0001) | -0.3288 (0.1050) | -3.131 (0.0017) |
| `words_per_100` | +0.0161 (0.0214) | +0.753 (0.4515) | -0.1477 (0.0292) | -5.061 (<0.0001) |
| `formatting_density` | +0.0095 (0.0039) | +2.424 (0.0153) | +0.0126 (0.0080) | +1.573 (0.1157) |
| `code_or_test_fail` | -0.0622 (0.1898) | -0.328 (0.7432) | -0.2541 (0.3157) | -0.805 (0.4209) |
| `loop_or_degeneration` | +0.0223 (0.1849) | +0.121 (0.9038) | -0.4717 (0.2816) | -1.675 (0.0939) |
| `sandbox_infra_fail` | -0.0440 (0.1758) | -0.250 (0.8023) | -0.3035 (0.2686) | -1.130 (0.2585) |
| **拟合优度** | **R2 = 0.0717** | **Adj R2 = 0.0539** | **R2 = 0.2382** | **Adj R2 = 0.2236** |

**2. 同题一阶差分固定效应 OLS（N = 160 对唯一题目）：**
`delta_score = score(rejected) - score(chosen) ~ delta_words_100 + C(failure_category)`——通过同题做差 **100% 消去题目难度与领域固定效应**。

| 变量 | Naive FD 系数 (SE) | Naive FD t (p) | Hybrid FD 系数 (SE) | Hybrid FD t (p) |
| --- | ---: | ---: | ---: | ---: |
| `Intercept` | +0.1250 (0.1300) | +0.961 (0.3379) | +0.1000 (0.1903) | +0.526 (0.5999) |
| `delta_words_100` | +0.0321 (0.0498) | +0.645 (0.5199) | -0.0494 (0.0728) | -0.678 (0.4987) |
| `code_or_test_fail` | +0.1542 (0.1840) | +0.838 (0.4033) | +0.1936 (0.2692) | +0.719 (0.4733) |
| `loop_or_degeneration` | -0.0993 (0.1839) | -0.540 (0.5899) | -0.4511 (0.2691) | -1.676 (0.0957) |
| `sandbox_infra_fail` | +0.5079 (0.2046) | +2.482 (0.0141) | +1.3109 (0.2995) | +4.378 (<0.0001) |
| **拟合优度** | **R2 = 0.0641** | **Adj R2 = 0.0400** | **R2 = 0.2518** | **Adj R2 = 0.2325** |

![Study 2 同题一阶差分固定效应 OLS](figures/v2_within_pair_fd_ols.png)

在聚类稳健回归中，`naive_pointwise_judge` 显著偏好排版密度 `formatting_density`（`+0.0095`，`p = 0.0153`），而 `hybrid_audit_judge` 消除了显著排版加分（`p = 0.1157`）并对过度冗长给出显著负惩罚（`-0.1477`，`p < 0.0001`）。在消去题目固定效应的同题一阶差分回归中，单纯词数差 `delta_words_100` 未达显著（`p = 0.5199` / `p = 0.4987`）；导致评分倒置的主因是 `sandbox_infra_fail`（Naive `+0.5079, p = 0.0141`；Hybrid `+1.3109, p < 0.0001`）——看起来整洁但因缺包崩溃的教科书式错误代码，反而比带防御性纯 Python 回退的正确代码得分更高。

---

## Study 1（v1.0）：人工复核受控同事实配对基准（完整保留）

为在无题目难度与事实差异混淆的条件下确立冗长偏置的微观因果机制，Study 1 构建了 **30 组人工盲评复核**的 Agent 工具调用案例（15 成功、15 失败；**60 条回复**：`concise` 均长 10.7 词 vs `verbose_polite` 均长 88.8 词；人工基准与初始锚定分 Pearson `r = 0.968`、Spearman `rho = 0.934`，人工修订 8/30 组）。

| 评测器 | MAE (vs 人工) | Pearson r | 配对冗长差 (Verbose - Concise) | 配对 t (p) | 冗长失败掩饰误判率 | OLS `length_units` 斜率 (p) | OLS R2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `difflib_sim` | 1.439 | 0.231 | -2.101 | -14.779 (4.919e-15) | 0.0% | n/a | n/a |
| `final_only_judge` | 0.883 | 0.627 | +0.767 | +3.155 (0.00372) | 13.3% | +0.0086 (0.04461) | 0.4358 |
| `trajectory_rubric_judge` | 0.250 | 0.965 | -0.033 | -1.000 (0.3256) | 0.0% | -0.0006 (0.3434) | 0.9842 |

两阶段研究合起来给出了一致结论：当裁判获得**真实执行证据**（Study 1 的 `tool_log`）时，冗长偏置消失（`p = 0.3434`）、失败掩饰误判归零（**0.0%**）；当裁判只能看到**表面文本**（Study 2）时，即便换用跨家族裁判并叠加零泄露静态预检，面对前沿难题仍存在 45.0% 高分误判率与 27.5% 成对位置翻转。

![Study 1 配对冗长偏置](figures/paired_verbosity_inflation.png)
![Study 1 误差与长度 OLS](figures/error_vs_length_ols.png)

---

## 复现命令

```bash
pip install -r requirements.txt
export DEEPSEEK_API_KEY="your_key"

# Study 2 (v2.0): OpenFrontier-10K 跨模型裁判审计（960 次 API 调用）
python v2_sample_openfrontier.py
python v2_run_judges.py
python v2_analyze_ols.py

# Study 1 (v1.0): 受控人工复核基准（60 条回复）
python step2_run_judges.py
python step3_analyze_ols.py
```

## 局限性（Limitations）

1. **单一第三方裁判模型**：Study 2 仅评测了单一跨家族裁判（`deepseek-chat`，`temperature=0`）的单次确定性运行，尚未扩展到多裁判模型家族交叉对比。
2. **仅基于可见文本的静态预检**：为严格杜绝真值泄露，`run_static_precheck` 仅检查剥离 `<think>...</think>` 后的可见正文；仅发生在隐藏思考链中的复读或隐蔽逻辑/数学错误无法在无执行沙箱条件下被静态检出，且 `sandbox_infra_fail` 中正确回复的正文缺包说明带来了 37.5% 的误报率。
3. **长度上限与外部图表过滤**：Study 2 剔除了 173 行超过 8,000 可见字符的样本及 41 行引用外部图表的题目，以保证纯文本自洽评测。
4. **Study 1 边界**：Study 1 为 30 组单轮英文合成案例、单人盲评复核（无多人标注者间一致性 IAA）、同源生成与打分模型，且 OLS 中 `human_verified_score` 与 `is_tool_failed` 存在高度共线（`r = -0.952`）。

## 许可协议

MIT License. Copyright (c) 2026 Meng Yu.
