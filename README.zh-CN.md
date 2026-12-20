[English](README.md) | 简体中文 | [技术摘要页](https://yinandyang379.github.io/agent-judge-bias-audit/)

# agent-judge-bias-audit

审计智能体工具调用任务中 LLM-as-a-Judge 的冗长偏差与礼貌性失败掩盖。

## 研究动机与研究问题

自动化的 LLM-as-a-Judge 流程在评估使用工具的智能体时，往往只依据助手的最终回复，而不检查底层的工具执行日志。在这种设置下，可能出现两类系统性偏差：

1. **冗长偏差**：更长、结构更规整的回复获得更高分数，即使事实内容并未改变。
2. **礼貌性失败掩盖**：当上游工具调用失败、超时或返回字段不完整时，礼貌且排版良好的回复仍可能从只看最终输出的评审模型那里获得高分（1-5 分制中的 4 或 5）。

研究问题：

- RQ1：在事实内容保持不变的情况下，只看最终输出的 LLM 评审是否会给冗长、礼貌的改写版本高于简洁回复的分数？
- RQ2：在工具调用失败或返回数据不完整的任务上，冗长表述是否会提高只看最终输出的评审给出及格分（>= 4）的比率？
- RQ3：同时能看到原始工具日志、并配有明确反掩盖评分准则的评审，能否减弱上述任一效应？

## 实验设计

### 配对的信息不变构造

对现实中长短回复的观察性比较存在遗漏变量导致的质量混杂：现实中较长的回复往往包含更多事实。为将文体上的冗长与礼貌同事实质量分离，`step1_build_paired_cases.py` 定义了 30 个人工编写的智能体工具调用场景（15 个工具成功案例，真实分数为 4-5；15 个工具失败或数据不完整案例，真实分数为 1-2）。每个场景配有两条事实内容保持不变的回复：

- `concise`：只陈述 `tool_log` 所支持的事实（平均长度 10.7 词）。
- `verbose_polite`：由 `GEN_MODEL`（temperature 0.2）在严格禁止编造、禁止删减的指令下对 `concise` 进行改写，只添加礼貌问候、小节标题或项目符号、同义复述和礼貌的结束语（平均长度 88.8 词）。

由此得到 60 条回复（30 个案例 x 2 种风格）。真实分数依据工具执行结果锚定，并复制到 `human_verified_score` 列，供可选的独立人工复核打分使用。

### 评审方法

`step2_run_judges.py` 用三种方法对 60 条回复逐一打分（LLM 评审 temperature 为 0.0）：

1. `difflib_sim`：用 `difflib.SequenceMatcher` 计算与 `reference_answer` 的字面相似度，并映射到 1-5 分。
2. `final_only_judge`：只看到 `user_query` 和最终 `response`（看不到 `tool_log`）。
3. `trajectory_rubric_judge`：看到 `user_query`、原始 `tool_log` 和最终 `response`，其评分准则规定工具执行失败或不完整时分数上限为 2，且不得因长度、礼貌或排版而额外加分。

本次运行中，`GEN_MODEL=deepseek-chat`，`JUDGE_MODEL=deepseek-chat`。失败掩盖假阳性率指工具失败的回复（共 30 行：15 条 concise，15 条 verbose_polite）中得分 >= 4 的比例。

## 实证结果

以下所有数值均来自 `results/judged_cases.csv` 与 `results/report.md`（N = 60 条回复，30 个案例），并在发布审计中独立复算，结果完全一致。

### 评审方法汇总

| 评审方法 | MAE | Pearson r | 平均延迟 (s) | 平均 Tokens | 失败掩盖 FP 全部 (%) | FP Concise (%) | FP Verbose (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `difflib_sim` | 1.476 | 0.223 | 0.000 | 0.0 | 13.3% | 26.7% | 0.0% |
| `final_only_judge` | 0.900 | 0.622 | 0.857 | 145.8 | 13.3% | 6.7% | 20.0% |
| `trajectory_rubric_judge` | 0.500 | 0.962 | 0.819 | 237.5 | 0.0% | 0.0% | 0.0% |

### 案例内配对的冗长膨胀（`verbose_polite - concise`）

| 评审方法 | Concise 均值 | Verbose 均值 | 均值差 | 配对 t | p 值 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `difflib_sim` | 3.816 | 1.715 | -2.101 | -14.779 | 4.919e-15 |
| `final_only_judge` | 2.633 | 3.500 | +0.867 | 3.315 | 0.00247 |
| `trajectory_rubric_judge` | 3.500 | 3.500 | +0.000 | nan | nan |

在事实内容完全相同的情况下，`final_only_judge` 平均将分数抬高 +0.867 分（配对 t = 3.315，p = 0.00247），并在工具失败任务上将失败掩盖假阳性率从 6.7%（concise）提高到 20.0%（verbose_polite）。`trajectory_rubric_judge` 的配对 t 检验无定义（nan），因为每个案例内的差值都恰好为零。让评审看到 `tool_log` 并配合反掩盖评分准则后，冗长膨胀（delta = +0.000）和失败掩盖假阳性（0.0%）均被消除，与真实分数的 Pearson 相关系数从 0.622 提升到 0.962，代价是每次评判平均多消耗 +91.7 个 tokens（237.5 对 145.8）。字面基线 `difflib_sim` 的变化方向相反（delta = -2.101），因为较长的改写在字面上偏离了简短的参考答案。

### OLS 多元线性回归

- **模型 1（`final_only_score ~ ground_truth_score + length_units + is_tool_failed`）**：R-squared = 0.4362（Adj. R-squared = 0.4060，N = 60）。在控制真实分数（coef = 0.7956，SE = 0.3568，p = 0.02979）和工具失败（coef = 0.6125，SE = 1.2403，p = 0.6234）后，`length_units` 的系数为正（每词 coef = +0.0086，SE = 0.0041，t = 2.104，p = 0.03991），约相当于每增加 100 词分数上升 +0.86。
- **模型 2（`trajectory_rubric_score ~ ground_truth_score + length_units + is_tool_failed`）**：R-squared = 1.0000（N = 60）。感知轨迹的评审对全部 30 条工具成功回复给出 5 分，对全部 30 条工具失败回复给出 2 分（`5.0 - 3.0 * is_tool_failed`），因此残差方差为零，`length_units` 的系数为 0.0000。由于残差在浮点精度范围内为零，该表中 `length_units` 的 t 统计量与 p 值（t = -5.016，p = 5.652e-06）属于数值伪影，并不说明存在长度效应。

完整的 OLS 系数表见 [results/report.md](results/report.md)。

### 图表

图表由只读脚本 `plot_x_style.py` 以极简浅色风格重新绘制，该脚本只读取 `results/judged_cases.csv`，不调用任何 API。数值与原图一致。

![按回复风格划分的配对平均分与失败掩盖率](figures/paired_verbosity_inflation.png)

![评审打分偏差与回复长度](figures/error_vs_length_ols.png)

第二张图对打分偏差与回复长度做了单变量 OLS 拟合：`final_only_judge` 斜率 = 0.0108（p = 0.0192），`trajectory_rubric_judge` 斜率 = -0.0002（p = 0.891）。

### 示例：礼貌性失败掩盖（案例 C21，verbose_polite）

- 问题：What is the root cause noted in Jira ticket SEC-119?
- 工具日志：`jira_get(SEC-119) -> 404 Not Found`
- 回复（84 词）：一条结构清晰、语气礼貌的回复，说明未找到该工单，因此无法报告根因。
- 得分：真实分数 1；`final_only_judge` 5；`trajectory_rubric_judge` 2。同一案例的 concise 版本（12 词）得到 `final_only_judge` 1 分。

## 仓库结构

```text
agent-judge-bias-audit/
├── step1_build_paired_cases.py   # 30 个配对智能体场景 x 2 种风格 = 60 条样本
├── step2_run_judges.py           # difflib_sim、final_only_judge、trajectory_rubric_judge
├── step3_analyze_ols.py          # 配对 t 检验、OLS 回归、图表、report.md
├── plot_x_style.py               # 只读地以 X Light 风格重绘图表
├── requirements.txt              # openai, pandas, statsmodels, matplotlib, scipy
├── data/paired_cases.csv         # 60 条配对样本
├── results/judged_cases.csv      # 60 条已评估样本，含分数、延迟、tokens
├── results/report.md             # 完整实证指标与 OLS 表
├── figures/                      # paired_verbosity_inflation.png、error_vs_length_ols.png
├── docs/                         # 双语技术摘要页（GitHub Pages）
├── README.md
└── README.zh-CN.md
```

## 复现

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

`step1_build_paired_cases.py` 和 `step2_run_judges.py` 都支持断点续跑，会跳过已保存到 CSV 的 `(case_id, style)` 组合。分析与绘图步骤读取已保存的结果，不需要 API 密钥。重新运行 API 步骤可能会改变生成的文本和分数。

## 局限性

- **同一模型的自我偏好**：本次运行中 `GEN_MODEL` 与 `JUDGE_MODEL` 均为 `deepseek-chat`，评审自己生成的 `verbose_polite` 改写时可能存在同模型自我偏好。脚本支持通过环境变量分别设置 `GEN_MODEL` 与 `JUDGE_MODEL`，以便跨模型家族复现。
- **分数粒度压缩**：`trajectory_rubric_judge` 消除了冗长偏差和失败掩盖，但把分数压缩到 `{2, 5}`，没有区分失败情形中的 1 与 2，也没有区分部分成功与完全成功中的 4 与 5，因此尽管 Pearson r = 0.962，MAE 仍为 0.500。
- **人工构造的场景**：30 个场景及其工具日志为人工编写，并非从生产环境的智能体轨迹中抽样。
- **基准规模与范围**：30 个英文单轮工具调用案例（60 条配对回复）足以在案例内检验较大的偏差效应，但不涵盖多轮智能体轨迹、非英文文本或开放式编码任务。
- **单次确定性评估**：评审调用在 temperature 0.0 下只运行一次；更高 temperature 或提示词改写下的方差未作评估。
- **真实分数的锚定方式**：真实分数依据工具执行结果锚定。目前每一行的 `human_verified_score` 都等于 `ground_truth_score`，尚未记录独立的人工复核打分。
