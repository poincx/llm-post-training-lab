# GSM8K 配对统计分析

本文档是 `experiments/analysis/gsm8k_paired_analysis.json` 的可读版本，记录 Base、SFT、GRPO 三个模型在 GSM8K test 上的配对比较方法、置信区间、效应大小、同口径 Rule 4 审计以及假阳性修正后的完整重算推断。数值由 `scripts/analysis/paired_gsm8k.py` 生成；手工修改 JSON 后应重新运行脚本，而不是直接编辑 JSON。

> **分支说明：** SFT 与 GRPO 是从同一基座独立训练的两个 LoRA 分支；GRPO 未加载 SFT adapter，文中 SFT 与 GRPO 的差异均指独立分支之间的差异，不代表在 SFT 基础上继续训练。

## 0. 结论摘要

- 样本：GSM8K test 共 **1,319** 道题，三个模型使用完全相同的 `example_id`，因此可以按题配对。
- **SFT 显著低于 Base**：准确率从 66.11% 降到 51.55%，差值为 **−14.56 pp**，95% bootstrap CI 为 **[−17.36, −11.60] pp**。
- **GRPO 显著高于 SFT**：GRPO 准确率为 59.89%，SFT 为 51.55%，差值为 **+8.34 pp**，95% CI 为 **[+5.38, +11.37] pp**。
- **GRPO 仍显著低于 Base**：准确率为 59.89% 对 66.11%，差值为 **−6.22 pp**，95% CI 为 **[−8.79, −3.64] pp**。
- 三项比较经 Holm-Bonferroni 校正后均显著（校正后 p 均小于 0.001）。
- **同口径 Rule 4 审计**：Base 258 条、SFT 903 条、GRPO 903 条 Rule 4 抽到数字的样本按同一脚本审计。SFT 的 1 个启发式复核候选（example 664）经核查不是假阳性；GRPO 的 2 个候选（example 166、666）确认为假阳性；Base 没有复核候选。
- **完整重算推断**：把已确认假阳性（仅 GRPO 166、666）的分数设为 0 后，重新计算全部三项 McNemar 检验、Holm 校正、配对 bootstrap CI 和效应大小。修正后 GRPO 准确率为 59.74%；GRPO − SFT 为 **+8.19 pp**（Holm p = 1.85 × 10⁻⁷），GRPO − Base 为 **−6.37 pp**（Holm p = 1.54 × 10⁻⁶），三项比较仍全部显著，结论方向不变。

## 1. 数据与配对结构

| 项目 | 内容 |
|---|---|
| 数据集 | GSM8K test |
| 样本数 | 1,319 |
| 配对变量 | 同一 `example_id` 上的 exact-match 分数（0/1） |
| 比较 | SFT vs Base、GRPO vs SFT、GRPO vs Base |
| 原始分数 | `experiments/runs/*/eval/gsm8k/evaluation.json` |
| 分析脚本 | `scripts/analysis/paired_gsm8k.py` |
| 公共统计函数 | `scripts/analysis/paired_stats.py` |
| 审计裁决表 | `scripts/analysis/gsm8k_audit_decisions.py` |
| 机器可读结果 | `experiments/analysis/gsm8k_paired_analysis.json` |

对每个样本定义：

| 符号 | 含义 |
|---|---|
| `a` | 旧模型和新模型都答对 |
| `b` | 旧模型答错、新模型答对（gained） |
| `c` | 旧模型答对、新模型答错（lost） |
| `d` | 两个模型都答错 |
| `n` | `a + b + c + d = 1319` |

准确率差值等于不一致对的比例之差：

```text
Δ = (b − c) / n
```

因此 `b` 和 `c` 是配对检验的核心；`a`、`d` 参与准确率计算，但不参与 McNemar 检验。

## 2. 统计方法

### 2.1 精确 McNemar 检验

对每个模型对，只使用不一致样本 `b + c`。原假设是两种模型答对概率相同，即在不一致对中 `b` 与 `c` 各占一半。使用双侧精确二项检验：

```python
p = binomtest(min(b, c), n=b + c, p=0.5, alternative="two-sided").pvalue
```

选择精确二项检验而不是卡方近似，是因为部分比较的 `b + c` 不算特别大，且精确检验在小样本或极端不平衡时更可靠。代价是 p 值可能偏保守。

### 2.2 多重比较校正

三组比较（SFT vs Base、GRPO vs SFT、GRPO vs Base）属于同一分析族，使用 **Holm-Bonferroni** 逐步校正控制族错误率（FWER）。原始分析与敏感性分析各自对同一组的 3 项比较整体重算 Holm 校正。校正只覆盖各自的这三项 GSM8K 比较，不覆盖其他任务或其他指标。

### 2.3 配对 bootstrap 置信区间

准确率差值的 95% CI 使用 **10,000 次配对 percentile bootstrap**：

1. 对 1,319 个样本索引做有放回重采样；
2. 两个模型使用**同一组**重采样索引，以保留配对结构；
3. 每次计算 `mean(new − old)`；
4. 取 bootstrap 分布的 2.5% 和 97.5% 分位数。

随机种子固定为 `42`，结果可复现。百分位 bootstrap 不假设差值服从正态分布，适合二值配对数据；但它只反映“从这 1,319 道题中抽样”的不确定性，不包含训练随机种子、模型初始化或解码设置带来的变异。

### 2.4 效应大小

本文报告两类效应大小：

- **绝对风险差（accuracy difference, pp）**：直接表示准确率变化多少个百分点，与业务可读性最好。
- **配对优势比（matched-pairs odds ratio）**：

```text
OR = b / c
```

`OR < 1` 表示新模型更差，`OR > 1` 表示新模型更好。OR 的 95% CI 使用与准确率差值相同的配对 bootstrap 重采样（per-comparison 10,000 次，种子 42），取 `gained_sum / lost_sum` 的 2.5% 和 97.5% 分位数。

此外给出相对变化 `new_accuracy / old_accuracy − 1` 和 `NNT = 1 / |Δ|`。`NNT` 可理解为“平均每约多少个样本会多（或少）一个正确答案”，仅作直观辅助，不应当作临床式因果指标。

### 2.5 同口径 Rule 4 审计与假阳性修正

GSM8K 的答案抽取共有 4 条优先级规则；Rule 4 是在没有 `####`、没有 `\boxed{}`、也没有显式最终答案短语时“取最后一个数字”的兜底规则。`scripts/analysis/audit_gsm8k_rule4.py` 对 Base、SFT、GRPO 使用完全相同的审计逻辑：识别 Rule 4、剥离开头逐字 prompt 回显、把数字按归一化 token 匹配，并标记答案是否只来自题干（`question_only`）、是否取自 prompt 回显或题干复读、是否出现退化重复等。

对每个模型，所有 **判对且触发启发式复核条件** 的 Rule 4 样本都进行人工裁决，记录在 `scripts/analysis/gsm8k_audit_decisions.py`。只有确认的评估假阳性会在敏感性分析中把分数由 1 改为 0；裁决为“不是假阳性”的候选保持原分数。修正后在**同一套 1,319 道题**上重新运行全部三项配对比较的 McNemar、Holm、bootstrap CI 和效应大小，而不是只改点估计。

审计汇总见 `reports/analysis/gsm8k_rule4_cross_model_audit.md` 及分模型摘要；逐样本审计 CSV/JSONL 为忽略的本地产物，可用脚本重新生成。

## 3. 主要结果

### 3.1 准确率与配对检验（原始分数）

| 比较 | 旧准确率 | 新准确率 | 差值 (pp) | 95% bootstrap CI (pp) | gained / lost / unchanged | McNemar 精确 p | Holm 校正 p |
|---|---:|---:|---:|---:|---:|---:|---:|
| SFT vs Base | 66.11% | 51.55% | **−14.56** | [−17.36, −11.60] | 107 / 299 / 913 | 4.14 × 10⁻²² | 1.24 × 10⁻²¹ |
| GRPO vs SFT | 51.55% | 59.89% | **+8.34** | [+5.38, +11.37] | 258 / 148 / 913 | 5.27 × 10⁻⁸ | 1.05 × 10⁻⁷ |
| GRPO vs Base | 66.11% | 59.89% | **−6.22** | [−8.79, −3.64] | 111 / 193 / 1015 | 2.97 × 10⁻⁶ | 2.97 × 10⁻⁶ |

三组 95% CI 均不包含 0，且 Holm 校正后 p 值仍远小于 0.001。需要注意，统计显著不等于实际重要；这里的结论仅针对当前单次训练和当前评测协议。

### 3.2 效应大小（原始分数）

| 比较 | 差值 (pp) | 配对 OR | OR 95% bootstrap CI | 相对变化 | 不一致对 | NNT |
|---|---:|---:|---:|---:|---:|---:|
| SFT vs Base | −14.56 | 0.358 | [0.283, 0.442] | −22.0% | 406 | 6.9 |
| GRPO vs SFT | +8.34 | 1.743 | [1.433, 2.148] | +16.2% | 406 | 12.0 |
| GRPO vs Base | −6.22 | 0.575 | [0.454, 0.723] | −9.4% | 304 | 16.1 |

解读：

- SFT 相对 Base 的 OR 约为 0.36，说明在不一致样本中，SFT 答对而 Base 答错的概率只有反向情况的约三分之一。
- GRPO 相对 SFT 的 OR 约为 1.74，说明在两者结果不一致的样本中，GRPO 答对而 SFT 答错的概率约为反向情况的 1.74 倍；但 GRPO 整体仍低于 Base。该差异比较的是两条独立训练分支，不代表 GRPO 在 SFT 基础上继续训练。
- GRPO 相对 Base 的 OR 约为 0.58，差距小于 SFT 相对 Base 的差距，但方向仍是下降。

## 4. 同口径 Rule 4 审计

### 4.1 三个模型的审计覆盖

| 模型 | 到达 Rule 4 | 其中无数字 | 审计样本（有数字） | 判对 | 判错 | 取自 prompt 回显 | `question_only` | `completion_only` | `both` | 退化重复标记 | 题干复读 | instruction 复读 | 判对复核候选 | 确认假阳性 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base | 258 | 0 | 258 | 101 | 157 | 0 | 0 | 188 | 70 | 0 | 0 | 0 | 0 | 0 |
| SFT | 913 | 3 | 910 | 443 | 467 | 8 | 8 | 784 | 118 | 4 | 9 | 0 | 1 | 0 |
| GRPO | 904 | 1 | 903 | 497 | 406 | 14 | 14 | 739 | 150 | 29 | 3 | 5 | 2 | 2 |

说明：

- SFT 有 3 条到达 Rule 4 但不含任何数字（example 51、64、1218），GRPO 有 1 条（example 697）；它们已被评测记为错误，仅从审计明细中排除。
- Base 的 Rule 4 样本数较少（258），没有 prompt 回显、题干复读、instruction 复读或退化重复标记，也没有判对复核候选。
- SFT 有 8 条样本的数字取自开头 prompt 回显（均为 `question_only` 且全部判错）；SFT 另外有 31 条样本的 prediction 含 `question_echo`，但被抽中的数字位于 completion。
- 三个模型中，SFT 有 1 个判对复核候选，GRPO 有 2 个，Base 没有。

### 4.2 判对复核候选的裁决

| 模型 | example_id | 抽取答案 | 来源分类 | 回显类型 | 裁决 | 依据 |
|---|---:|---:|---|---|---|---|
| SFT | 664 | 32 | completion_only | none | 不是假阳性 | 模型正确解出题目并得到 32；`degenerate_repetition` 由小数 `5.333333333333333` 中重复的 3 触发，并非退化复读。 |
| GRPO | 166 | 5 | completion_only | instruction_and_question_label_echo | 确认假阳性 | instruction 回显后生成了替换的汽车题；Rule 4 抽取的 `5` 来自 `5 hours`，恰好等于参考答案。 |
| GRPO | 666 | 120 | question_only | question_echo | 确认假阳性 | 输出只回显题干并重复符号，没有尝试解答原题；Rule 4 从回显题干抽到 120。 |

因此，假阳性修正只涉及 GRPO 的 example 166、666；Base 和 SFT 没有确认的 Rule 4 假阳性。Rule 4 无数字样本本来就计 0 分，不需要调整。

## 5. 敏感性分析：假阳性修正后的完整重算

审计发现 GRPO 的两条判对样本属于评估假阳性：`example_id=166` 和 `example_id=666`。敏感性分析将这两条 GRPO 分数强制设为 0，其余样本不变，然后对 1,319 道题**重新计算**三项比较的精确 McNemar、Holm 校正、配对 bootstrap 95% CI、配对 OR 及其 CI。

### 5.1 修正后的点估计

| 模型 | 原始正确数 | 修正后正确数 | 原始准确率 | 修正后准确率 | 变化 |
|---|---:|---:|---:|---:|---:|
| Base | 872 / 1,319 | 872 / 1,319 | 66.11% | 66.11% | 0 |
| SFT | 680 / 1,319 | 680 / 1,319 | 51.55% | 51.55% | 0 |
| GRPO | 790 / 1,319 | 788 / 1,319 | 59.89% | 59.74% | −0.15 pp |

### 5.2 修正后的完整配对推断

| 比较 | 修正后差值 (pp) | 95% bootstrap CI (pp) | gained / lost / unchanged | McNemar 精确 p | Holm 校正 p | 配对 OR [95% CI] | NNT |
|---|---:|---:|---:|---:|---:|---:|---:|
| SFT vs Base | −14.56 | [−17.44, −11.68] | 107 / 299 / 913 | 4.14 × 10⁻²² | 1.24 × 10⁻²¹ | 0.358 [0.285, 0.444] | 6.9 |
| GRPO vs SFT | +8.19 | [+5.23, +11.14] | 257 / 149 / 913 | 9.26 × 10⁻⁸ | 1.85 × 10⁻⁷ | 1.725 [1.408, 2.128] | 12.2 |
| GRPO vs Base | −6.37 | [−8.87, −3.79] | 109 / 193 / 1017 | 1.54 × 10⁻⁶ | 1.54 × 10⁻⁶ | 0.565 [0.440, 0.709] | 15.7 |

与原始推断相比：

- GRPO − SFT 差值的绝对值从 +8.34 pp 缩小到 +8.19 pp；不一致对由 258/148 变为 257/149，McNemar p 从 5.27 × 10⁻⁸ 变为 9.26 × 10⁻⁸，Holm p 从 1.05 × 10⁻⁷ 变为 1.85 × 10⁻⁷，仍高度显著。
- GRPO − Base 差值的绝对值从 −6.22 pp 扩大到 −6.37 pp；McNemar p 从 2.97 × 10⁻⁶ 变为 1.54 × 10⁻⁶，仍高度显著。
- SFT − Base 未受样本修正影响，点估计和检验结果不变；bootstrap CI 因随机流位置不同有约 0.1 pp 的蒙特卡洛波动。

结论对这两个已确认假阳性不敏感：修正后 GRPO 仍显著高于 SFT、显著低于 Base，差值量级基本不变。该修正只覆盖已确认的 Rule 4 假阳性，不覆盖尚未发现的抽取错误、漏判、Rule 4 之外的其他规则错误或其他评测噪声。

## 6. 解释与局限

- **配对设计已利用**：bootstrap 对两个模型使用相同索引，McNemar 只看不一致对，避免了把两个相关准确率当作独立样本比较。
- **单次训练**：每个模型只有一个训练/评测结果，置信区间只反映题目抽样误差，不能外推到重新训练或不同随机种子。
- **评测协议差异**：GRPO 的 GSM8K 评测使用 repetition penalty 1.1，而 Base 和 SFT 的 manifest 未设置该项。Base 使用 `float16` 和普通 completion prompt，SFT/GRPO 使用 `bfloat16` 和 ChatML prompt，stop token 也不同。GRPO 与 Base/SFT 的差值可能部分来自协议差异。
- **exact-match 的局限**：分数只检查最终答案是否匹配，不验证推理过程。审计显示确切存在从 prompt 回显或替换题干取数的假阳性；当前同口径审计只完整覆盖 Rule 4，其余规则的判对样本没有逐条人工复核。
- **敏感性分析范围**：修正只把 2 条 GRPO 确认假阳性设为 0，不代表所有样本都已人工复核；审计候选由启发式标记筛选，可能遗漏没有被标记的假阳性。
- **多重比较范围**：Holm 校正只覆盖本文三项 GSM8K 比较；跨任务、跨指标或多重切片的推断需要另做校正。
- **显著性不等于重要性**：尤其在单数据集、单次训练的情况下，应结合效应大小、失败模式分析和复现实验综合判断。

## 7. 复现

```bash
uv run python -m scripts.analysis.audit_gsm8k_rule4
uv run python -m scripts.analysis.paired_gsm8k
```

`paired_gsm8k.py` 读取以下评测文件与审计裁决表，并写入 `experiments/analysis/gsm8k_paired_analysis.json`：

- `experiments/runs/baseline_full/eval/gsm8k/evaluation.json`
- `experiments/runs/sft_lora/eval/gsm8k/evaluation.json`
- `experiments/runs/grpo_gsm8k/eval/gsm8k/evaluation.json`
- `scripts/analysis/gsm8k_audit_decisions.py`

`audit_gsm8k_rule4.py` 同时读取三个运行目录的 `predictions.jsonl` 与 `evaluation.json`，生成忽略的逐样本审计 CSV/JSONL 和 `reports/analysis/` 下的审计 Markdown 摘要。分析 JSON 记录输入路径、SHA-256、脚本名、git 状态、bootstrap 设置、全部原始与修正后比较结果。报告中的表格来自该 JSON；如需更新数值，请先重新运行脚本，再同步更新本报告。
