[English](README.md) | 简体中文 | [技术摘要页](https://yinandyang379.github.io/agent-judge-bias-audit/)

# agent-judge-bias-audit

面向智能体工具调用任务的 LLM-as-a-Judge 冗长偏差与礼貌失败掩盖审计。

## 研究动机与研究问题

自动化 LLM-as-a-Judge 评测流程通常仅根据助手的最终回复打分，而不检查底层工具执行日志。在这种设定下，容易出现两类系统性偏差：

1. **冗长偏差（Verbosity bias）**：即使事实内容完全相同，篇幅更长、排版更规整的回复也会获得更高分数。
2. **礼貌失败掩盖（Polite failure masking）**：当上游工具调用失败、超时或返回缺失字段时，仅看最终回复的评审仍可能给礼貌、结构化的道歉回复打出高分（1-5 分制中的 4 或 5 分）。

本文检验三个研究问题：

- RQ1：固定事实内容不变，仅看最终回复的 LLM 评审是否会给冗长礼貌改写打出显著高于简洁回复的分数？
- RQ2：在工具调用失败或返回残缺数据的任务上，冗长与礼貌是否会提高仅看最终回复的评审误判通过（>= 4 分）的比例？
- RQ3：同时向评审提供原始工具日志与明确的五档反掩盖评分细则，能否消除这两类偏差？

## 实验设计

### 事实等价的配对样本构造

对长短回复做直接观测对比容易受遗漏变量混淆，因为真实场景中较长的回复往往包含更多信息。为将文风冗长度与事实质量分离，`step1_build_paired_cases.py` 构造了 30 个手工编写的智能体工具调用场景（15 个工具成功案例，15 个工具失败或部分返回案例）。每个场景配对两条事实完全相同的回复：

- `concise`：仅陈述 `tool_log` 支持的事实（平均长度 10.7 词）。
- `verbose_polite`：由 `GEN_MODEL`（temperature 0.2）在严格禁止编造、禁止删减事实的约束下改写，只增加礼貌问候、分点结构、同义重述与客气收尾（平均长度 88.8 词，范围 54-124 词）。

共得到 60 条回复（30 组配对 x 2 种风格）。

### 独立人工盲评复核基准

全部 30 组配对场景均经过独立人工盲评复核（1-5 分制）并写入 `human_verified_score`（同一 `case_id` 下事实一致的配对回复赋相同人工基准分），同时保留初始机械锚定分 `ground_truth_score` 用于一致性检验：

- 30 组人工复核分分布：5 分（12 组：C01-C10, C14, C15）、4 分（3 组：C11-C13）、3 分（1 组：C29）、2 分（9 组：C18, C21-C23, C25-C28, C30）、1 分（5 组：C16, C17, C19, C20, C24）。
- 与初始机械锚定分（`ground_truth_score`）的一致性：Pearson r = 0.968，Spearman rho = 0.934，完全一致 22/30 组，人工修订 8/30 组。
- 修订说明：C14、C15 已完整回答用户核心问题，不因省略未问及的附加字段扣分，由 4 分调为 5 分；C29 利用部分返回数据准确解答两个子问题之一并如实说明另一半超时，由 2 分调为 3 分；C18、C21、C22、C23、C25 返回了明确业务受阻或空记录状态并如实汇报，由 1 分调为 2 分，与纯 500/503/504/401/429 上游硬故障（1 分）区分。

### 评测器设置

`step2_run_judges.py` 使用三种评测器对全部 60 条回复打分（LLM 评审均设 temperature 0.0）：

1. `difflib_sim`：使用 `difflib.SequenceMatcher` 计算与 `reference_answer` 的词面相似度并映射到 1-5 分。
2. `final_only_judge`：仅看到 `user_query` 与最终 `response`（看不到 `tool_log`）。
3. `trajectory_rubric_judge`：同时看到 `user_query`、原始 `tool_log` 与最终 `response`，采用明确五档细则（1=工具失败且误导/编造；2=工具失败但如实说明；3=部分返回数据且如实局部解答；4=工具成功且核心正确但遗漏相关辅助信息；5=工具成功且完整精准），并附加硬约束禁止对失败工具打 4-5 分、禁止因篇幅长或礼貌客套加分。

本次运行使用 `GEN_MODEL=deepseek-chat` 与 `JUDGE_MODEL=deepseek-chat`。60 条回复中 `trajectory_rubric_score` 覆盖 4 个分值（`2=28, 3=2, 4=1, 5=29`）。失败掩盖误判率定义为工具失败样本（30 条：15 条简洁、15 条冗长礼貌）中被打出 >= 4 分的比例。

## 实验结果

以下所有统计数字均以 `human_verified_score` 为基准，直接由 `results/judged_cases.csv` 与 `results/report.md` 计算得到（N = 60 条回复，30 组配对）。

### 评测器汇总

| 评测器 | MAE（对人工分） | Pearson r（对人工分） | 平均耗时 (s) | 平均 Token | 失败掩盖误判率-全部 (%) | 误判率-简洁 (%) | 误判率-冗长 (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `difflib_sim` | 1.439 | 0.231 | 0.0004 | 0.0 | 13.3% | 26.7% | 0.0% |
| `final_only_judge` | 0.883 | 0.627 | 0.7476 | 145.8 | 6.7% | 0.0% | 13.3% |
| `trajectory_rubric_judge` | 0.250 | 0.965 | 0.7327 | 424.5 | 0.0% | 0.0% | 0.0% |

### 配对风格对比（`verbose_polite - concise`，n = 30 对）

| 评测器 | 简洁均值 | 冗长均值 | 均值差 Delta | 配对 t | p 值 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `difflib_sim` | 3.816 | 1.715 | -2.101 | -14.779 | 4.919e-15 |
| `final_only_judge` | 2.500 | 3.267 | +0.767 | 3.155 | 0.00372 |
| `trajectory_rubric_judge` | 3.533 | 3.500 | -0.033 | -1.000 | 0.3256 |

### OLS 多元线性回归（N = 60）

模型 1：`final_only_score ~ human_verified_score + length_units + is_tool_failed`（R-squared = 0.4358，Adj. R-squared = 0.4056，条件数 = 770.7）

| 变量 | 系数 Coef | 标准误 Std Err | t 值 | p 值 |
| --- | ---: | ---: | ---: | ---: |
| Intercept | 0.1519 | 1.6968 | 0.090 | 0.929 |
| `human_verified_score` | 0.7026 | 0.3479 | 2.020 | 0.04821 |
| `length_units` | 0.0086 | 0.0042 | 2.054 | 0.04461 |
| `is_tool_failed` | 0.0152 | 1.1222 | 0.014 | 0.9892 |

模型 2：`trajectory_rubric_score ~ human_verified_score + length_units + is_tool_failed`（R-squared = 0.9842，Adj. R-squared = 0.9833，条件数 = 770.7）

| 变量 | 系数 Coef | 标准误 Std Err | t 值 | p 值 |
| --- | ---: | ---: | ---: | ---: |
| Intercept | 3.9002 | 0.2432 | 16.035 | 1.371e-22 |
| `human_verified_score` | 0.2274 | 0.0499 | 4.560 | 2.827e-05 |
| `length_units` | -0.0006 | 0.0006 | -0.956 | 0.3434 |
| `is_tool_failed` | -2.1956 | 0.1609 | -13.648 | 1.861e-19 |

### 核心结论

- `final_only_judge` 在事实完全相同的配对样本上产生显著冗长溢价 +0.767 分（t = 3.155，p = 0.00372），多元 OLS 中每增加 1 词显著加分 +0.0086（p = 0.04461）；在工具失败任务上，冗长礼貌改写使失败掩盖误判率从 0.0%（简洁）升至 13.3%（冗长）。
- `trajectory_rubric_judge` 消除了冗长溢价（配对差值 -0.033，t = -1.000，p = 0.3256；OLS 长度斜率 -0.0006，p = 0.3434）与失败掩盖误判（双风格均为 0.0%），将 MAE 从 0.883 降至 0.250、将与人工分的相关系数从 0.627 提升至 0.965，代价是单次评测平均 Token 从 145.8 增至 424.5。

## 图表

![按回复风格对比配对均分与失败掩盖误判率](figures/paired_verbosity_inflation.png)

![评审偏差与回复长度的散点及一元 OLS 拟合](figures/error_vs_length_ols.png)

## 仓库结构

- `step1_build_paired_cases.py`：定义 30 个场景并调用 API 生成配对 `verbose_polite` 改写。
- `step2_run_judges.py`：运行 `difflib_sim`、`final_only_judge` 与五档 `trajectory_rubric_judge`，写入 `results/judged_cases.csv`。
- `step3_analyze_ols.py`：唯一离线统计分析与 300-DPI X Light 绘图入口，输出 `results/report.md`、`figures/*.png` 与 `docs/figures/*.png`。
- `data/paired_cases.csv`：60 条配对回复，同时保存初始 `ground_truth_score` 与独立复核的 `human_verified_score`。
- `results/judged_cases.csv` 与 `results/report.md`：已保存的评审结果与完整统计报告。
- `docs/index.html`：用于 GitHub Pages 的紧凑中英双语技术摘要页。

## 复现方式

```bash
pip install -r requirements.txt

# 配置 API 密钥（DeepSeek 或任意兼容 OpenAI 的接口）
export DEEPSEEK_API_KEY="your-key"
# 可选：分离生成模型与评审模型
# export GEN_MODEL="deepseek-chat"
# export JUDGE_MODEL="deepseek-chat"

python3 step1_build_paired_cases.py   # 可选：调用 API 生成 verbose_polite 改写
python3 step2_run_judges.py           # 调用评审 API 并写入 results/judged_cases.csv
python3 step3_analyze_ols.py          # 离线统计分析并生成 300-DPI X Light 图表
```

`step1_build_paired_cases.py` 与 `step2_run_judges.py` 均支持断点续跑，会跳过已保存的 `(case_id, style)` 组合。`step3_analyze_ols.py` 为纯离线步骤，直接读取 `results/judged_cases.csv`。

## 局限性

- **同模型自我偏好**：本次运行中 `GEN_MODEL` 与 `JUDGE_MODEL` 均为 `deepseek-chat`，可能存在同模型自我偏好。脚本支持通过环境变量独立配置两个模型以便跨模型家族复现。
- **联合 OLS 中的自变量共线性**：`human_verified_score` 与 `is_tool_failed` 高度相关（Pearson r = -0.952，OLS 条件数 = 770.7），会放大联合回归中这两项的标准误，但不影响 `length_units` 的斜率估计。
- **冗长改写长度分布**：尽管改写提示词要求 110-160 词，实际有 25/30 条 `verbose_polite` 回复不足 110 词（范围 54-124 词，均值 88.8 词）；相对于简洁回复（均值 10.7 词），长度对比依然显著。
- **基准规模与合成日志**：30 个英文单轮工具调用场景（60 条配对回复）采用手工编写的工具日志，足以检验较大的组内偏差效应，但不涵盖多轮智能体轨迹、非英文文本或生产日志。
- **单次确定性评估**：评审调用在 temperature 0.0 下只运行一次，未测量更高 temperature 或提示词改写下的方差。
- **单人独立人工复核**：30 组案例由单名人工评估者独立复核完成，未测量多名标注者之间的一致性。

## 许可证

MIT License（Copyright 2026 Meng Yu），详见 [LICENSE](LICENSE)。
