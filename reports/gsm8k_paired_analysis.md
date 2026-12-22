# GSM8K 配对统计分析

本文档是 `experiments/analysis/gsm8k_paired_analysis.json` 的可读版本，记录 Base、SFT、GRPO 三个模型在 GSM8K test 上的配对比较方法、置信区间、效应大小和敏感性分析。数值由 `scripts/analysis/paired_gsm8k.py` 生成；手工修改 JSON 后应重新运行脚本，而不是直接编辑 JSON。

## 0. 结论摘要

- 样本：GSM8K test 共 **1,319** 道题，三个模型使用完全相同的 `example_id`，因此可以按题配对。
- **SFT 显著低于 Base**：准确率从 66.11% 降到 51.55%，差值为 **−14.56 pp**，95% bootstrap CI 为 **[−17.36, −11.60] pp**。
- **GRPO 显著高于 SFT**：准确率从 51.55% 升到 59.89%，差值为 **+8.34 pp**，95% CI 为 **[+5.38, +11.30] pp**。
- **GRPO 仍显著低于 Base**：准确率为 59.89% 对 66.11%，差值为 **−6.22 pp**，95% CI 为 **[−8.72, −3.64] pp**。
- 三项比较经 Holm-Bonferroni 校正后均显著（校正后 p 均小于 0.001）。剔除两个已审计的 GRPO 假阳性后，结论方向不变。

## 1. 数据与配对结构

| 项目 | 内容 |
|---|---|
| 数据集 | GSM8K test |
| 样本数 | 1,319 |
| 配对变量 | 同一 `example_id` 上的 exact-match 分数（0/1） |
| 比较 | Base → SFT、SFT → GRPO、Base → GRPO |
| 原始分数 | `experiments/runs/*/eval/gsm8k/evaluation.json` |
| 分析脚本 | `scripts/analysis/paired_gsm8k.py` |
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

## 2. 检验方法

### 2.1 精确 McNemar 检验

对每个模型对，只使用不一致样本 `b + c`。原假设是两种模型答对概率相同，即在不一致对中 `b` 与 `c` 各占一半。使用双侧精确二项检验：

```python
p = binomtest(min(b, c), n=b + c, p=0.5, alternative="two-sided").pvalue
```

选择精确二项检验而不是卡方近似，是因为部分比较的 `b + c` 不算特别大，且精确检验在小样本或极端不平衡时更可靠。代价是 p 值可能偏保守。

### 2.2 多重比较校正

三组比较（SFT vs Base、GRPO vs SFT、GRPO vs Base）属于同一分析族，使用 **Holm-Bonferroni** 逐步校正控制族错误率（FWER）。校正后的 p 值见结果表。该校正只覆盖这三项 GSM8K 比较，不覆盖其他任务或其他指标。

### 2.3 配对 bootstrap 置信区间

准确率差值的 95% CI 使用 **10,000 次配对 bootstrap**：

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

`OR < 1` 表示新模型更差，`OR > 1` 表示新模型更好。OR 的近似 95% CI 使用 Woolf 方法，条件于不一致对：

```text
SE(log OR) = sqrt(1/b + 1/c)
95% CI = exp(log OR ± 1.96 × SE(log OR))
```

此外给出相对变化 `new_accuracy / old_accuracy − 1` 和 `NNT = 1 / |Δ|`。`NNT` 可理解为“平均每约多少个样本会多（或少）一个正确答案”，仅作直观辅助，不应当作临床式因果指标。

## 3. 主要结果

### 3.1 准确率与配对检验

| 比较 | 旧准确率 | 新准确率 | 差值 (pp) | 95% bootstrap CI (pp) | gained / lost / unchanged | McNemar 精确 p | Holm 校正 p |
|---|---:|---:|---:|---:|---:|---:|---:|
| SFT vs Base | 66.11% | 51.55% | **−14.56** | [−17.36, −11.60] | 107 / 299 / 913 | 4.14 × 10⁻²² | 1.24 × 10⁻²¹ |
| GRPO vs SFT | 51.55% | 59.89% | **+8.34** | [+5.38, +11.30] | 258 / 148 / 913 | 5.27 × 10⁻⁸ | 1.05 × 10⁻⁷ |
| GRPO vs Base | 66.11% | 59.89% | **−6.22** | [−8.72, −3.64] | 111 / 193 / 1015 | 2.97 × 10⁻⁶ | 2.97 × 10⁻⁶ |

三组 95% CI 均不包含 0，且 Holm 校正后 p 值仍远小于 0.001。需要注意，统计显著不等于实际重要；这里的结论仅针对当前单次训练和当前评测协议。

### 3.2 效应大小

| 比较 | 差值 (pp) | 配对 OR | OR 近似 95% CI | 相对变化 | 不一致对 | NNT |
|---|---:|---:|---:|---:|---:|---:|
| SFT vs Base | −14.56 | 0.358 | [0.287, 0.446] | −22.0% | 406 | 6.9 |
| GRPO vs SFT | +8.34 | 1.743 | [1.424, 2.134] | +16.2% | 406 | 12.0 |
| GRPO vs Base | −6.22 | 0.575 | [0.455, 0.726] | −9.4% | 304 | 16.1 |

解读：

- SFT 相对 Base 的 OR 约为 0.36，说明在不一致样本中，SFT 答对而 Base 答错的概率只有反向情况的约三分之一。
- GRPO 相对 SFT 的 OR 约为 1.74，说明 GRPO 恢复了一部分被 SFT 损失的样本，但仍不足以回到 Base。
- GRPO 相对 Base 的 OR 约为 0.58，差距小于 SFT 相对 Base 的差距，但方向仍是下降。

## 4. 敏感性分析

审计发现 GRPO 的两条判对样本属于评估假阳性：`example_id=166` 和 `example_id=666`。其中 666 的答案数字来自题干回显；166 是重复退化样本。敏感性分析将这两条 GRPO 分数强制设为 0，其余样本不变。

| 指标 | 原始 GRPO | 调整后 GRPO | 变化 |
|---|---:|---:|---:|
| 正确数 | 790 / 1,319 | 788 / 1,319 | −2 |
| 准确率 | 59.89% | 59.74% | −0.15 pp |

调整后的比较：

| 比较 | 原始差值 (pp) | 调整后差值 (pp) | 变化 |
|---|---:|---:|---:|
| GRPO vs Base | −6.22 | −6.37 | 差距扩大 0.15 pp |
| GRPO vs SFT | +8.34 | +8.19 | 优势缩小 0.15 pp |

结论对这两个已确认假阳性不敏感：GRPO 仍高于 SFT，仍低于 Base，差值量级基本不变。该敏感性分析只调整点估计，没有重新计算 McNemar p 值和 bootstrap CI；它也不覆盖尚未发现的抽取错误、漏判或其他评测噪声。

## 5. 解释与局限

- **配对设计已利用**：bootstrap 对两个模型使用相同索引，McNemar 只看不一致对，避免了把两个相关准确率当作独立样本比较。
- **单次训练**：每个模型只有一个训练/评测结果，置信区间只反映题目抽样误差，不能外推到重新训练或不同随机种子。
- **评测协议差异**：GRPO 的 GSM8K 评测使用 repetition penalty 1.1，而 Base 和 SFT 的 manifest 未设置该项。GRPO 与 Base/SFT 的差值可能部分来自解码协议差异。
- **exact-match 的局限**：分数只检查最终答案是否匹配，不验证推理过程。敏感性分析只处理了两条已审计假阳性，不代表所有样本都已人工复核。
- **多重比较范围**：Holm 校正只覆盖本文三项 GSM8K 比较；跨任务、跨指标或多重切片的推断需要另做校正。
- **显著性不等于重要性**：尤其在单数据集、单次训练的情况下，应结合效应大小、失败模式分析和复现实验综合判断。

## 6. 复现

```bash
uv run python -m scripts.analysis.paired_gsm8k
```

脚本会读取以下评测文件，并写入 `experiments/analysis/gsm8k_paired_analysis.json`：

- `experiments/runs/baseline_full/eval/gsm8k/evaluation.json`
- `experiments/runs/sft_lora/eval/gsm8k/evaluation.json`
- `experiments/runs/grpo_gsm8k/eval/gsm8k/evaluation.json`

本文档中的表格来自该 JSON；如需更新数值，请先重新运行脚本，再同步更新本文档。
