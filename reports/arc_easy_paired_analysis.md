# ARC-Easy 配对统计与等价性检验

本文档是 `experiments/analysis/arc_easy_paired_analysis.json` 的可读版本，记录 Base、SFT、GRPO 三个模型在 ARC-Easy（2,376 道题）上的配对准确率比较、等价性检验、未解析答案（unparsed）次级分析及多重比较校正。数值由 `scripts/analysis/paired_arc_easy.py` 生成；手工修改 JSON 后应重新运行脚本，而不是直接编辑 JSON。

> **分支说明：** SFT 与 GRPO 是从同一基座独立训练的两个 LoRA 分支；GRPO 未加载 SFT adapter，文中 SFT 与 GRPO 的差异均指独立分支之间的差异，不代表在 SFT 基础上继续训练。

## 0. 结论摘要

- 样本：ARC-Easy 共 **2,376** 道题，三个模型使用完全相同的 `example_id`，可按题配对。
- **三组准确率差异均不显著**：
  - SFT vs Base：+0.76 pp，95% CI [−0.25, +1.77] pp，精确 McNemar p = 0.171，Holm 校正 p = 0.512；
  - GRPO vs SFT：−0.67 pp，95% CI [−1.68, +0.34] pp，p = 0.224，Holm p = 0.512；
  - GRPO vs Base：+0.08 pp，95% CI [−0.34, +0.51] pp，p = 0.845，Holm p = 0.845。
- **等价性需要区分边界**：
  - 在主要边界 **±1 pp** 下，只有 GRPO vs Base 被确立为等价（TOST Holm p = 3.09e-05，90% CI [−0.25, +0.42] pp）；SFT vs Base 与 GRPO vs SFT 未在 ±1 pp 内确立等价（Holm p 均为 0.529），90% CI 分别达到 +1.60 pp 与 −1.52 pp。
  - 在敏感性边界 **±2 pp** 下，三组比较均被确立为等价（Holm p 分别为 0.0106、0.0106、1.3e-18）。
  - 因此，“ARC-Easy 基本稳定”更准确的表述是：没有检测到显著差异，且差值在 ±2 pp 内等价；但不能声称所有两两差异都在 ±1 pp 内等价。
- **未解析答案（次级指标）**：Base 4.12%、SFT 3.62%、GRPO 4.08%。SFT 相对 Base 未解析率下降 0.51 pp（Holm p = 0.0226），GRPO 相对 SFT 上升 0.46 pp（Holm p = 0.0255），GRPO 与 Base 无显著差异（Holm p = 1）。差异虽显著但幅度很小，且未解析样本极少。

## 1. 数据与配对结构

| 项目 | 内容 |
|---|---|
| 数据集 | ARC-Easy test |
| 样本数 | 2,376 |
| 配对变量 | 同一 `example_id` 上的 `score`（0/1）；次级变量 `details.predicted_key is None`（未解析） |
| 比较 | SFT vs Base、GRPO vs SFT、GRPO vs Base |
| 原始分数 | `experiments/runs/*/eval/arc_easy/evaluation.json` |
| 分析脚本 | `scripts/analysis/paired_arc_easy.py` |
| 公共统计函数 | `scripts/analysis/paired_stats.py` |
| 机器可读结果 | `experiments/analysis/arc_easy_paired_analysis.json` |

脚本会校验：三个模型 ID 集合一致；`score` 取值合法且与 `details.is_correct` 一致；由逐样本得分重算的 accuracy、correct、incorrect、unparsed 与 `evaluation.json` 中 `metrics` 一致。

对每条配对单位定义 `gained`（旧错新对，或对 unparsed 指标为旧 parsed 新 unparsed）、`lost`（旧对新错）。

## 2. 统计方法

### 2.1 准确率：精确 McNemar + 配对 bootstrap

- 双侧精确 McNemar 检验，等价于在不一致样本上做 `binomtest(min(gained, lost), n=gained+lost, p=0.5)`；
- 10,000 次配对 percentile bootstrap，固定种子 42，对题目索引有放回重采样，两模型共用同一组索引；
- 报告 95% CI（差异推断）与 90% CI（等价性判断）；
- 效应大小：绝对差值（pp）、匹配对优势比 `OR = gained / lost` 及其 bootstrap 95% CI、`NNT = 1 / |diff|`。

### 2.2 等价性检验（TOST）

对准确率三组比较做配对 TOST：

- 主要等价边界：**±1 pp**（对应 README 中“差异小于 1 个百分点”的稳定性表述）；
- 敏感性等价边界：**±2 pp**；
- TOST 使用配对差值的稳健 t 标准误（每个题目为一个独立配对单位，自由度 2,375）；
- 报告每个边界的 `tost_p`（取两侧 p 值较大者）、Holm 校正 p 值，以及 `tost_p < 0.05` 与 90% bootstrap CI 是否落在边界内两种判断；
- 等价性 TOST p 值在每个边界内对 3 组比较做 Holm 校正。

### 2.3 多重比较

- 主终点 accuracy：Holm-Bonferroni 校正覆盖 3 组比较；
- 次级终点 unparsed：在 ARC-Easy 内另行对 3 组比较做 Holm 校正，不混入主终点分析族；
- TOST p 值分别在 ±1 pp、±2 pp 两个边界内对 3 组比较做 Holm 校正。

### 2.4 未解析答案（次级分析）

ARC-Easy 评估把无法解析出 A/B/C/D 的输出计为错误。为避免只把 unparsed 当作“错误”而忽略其行为差异，脚本额外对 `unparsed` 指标做与 accuracy 相同的配对 McNemar、bootstrap CI 和 Holm 校正。由于不一致样本很少（例如 Base vs GRPO 仅有 1 条不一致样本），unparsed 的 OR 置信区间非常不稳定，解读以差值和计数为主。

## 3. 主要结果

### 3.1 准确率

| 比较 | 旧准确率 | 新准确率 | 差值 (pp) | 95% bootstrap CI (pp) | gained / lost / unchanged | McNemar 精确 p | Holm 校正 p | 配对 OR [95% CI] | NNT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SFT vs Base | 77.69% | 78.45% | +0.76 | [−0.25, +1.77] | 86 / 68 / 2222 | 0.171 | 0.512 | 1.265 [0.917, 1.754] | 132.0 |
| GRPO vs SFT | 78.45% | 77.78% | −0.67 | [−1.68, +0.34] | 68 / 84 / 2224 | 0.224 | 0.512 | 0.810 [0.587, 1.114] | 148.5 |
| GRPO vs Base | 77.69% | 77.78% | +0.08 | [−0.34, +0.51] | 14 / 12 / 2350 | 0.845 | 0.845 | 1.167 [0.526, 2.714] | 1188.0 |

### 3.2 等价性检验（准确率）

| 比较 | 差值 (pp) | 90% bootstrap CI (pp) | ±1 pp TOST p | Holm p | ±1 pp 等价 | ±2 pp TOST p | Holm p | ±2 pp 等价 |
|---|---:|---:|---:|---:|---|---:|---:|---|
| SFT vs Base | +0.76 | [−0.08, +1.60] | 0.321 | 0.529 | 否 | 0.00871 | 0.0106 | 是 |
| GRPO vs SFT | −0.67 | [−1.52, +0.17] | 0.265 | 0.529 | 否 | 0.00531 | 0.0106 | 是 |
| GRPO vs Base | +0.08 | [−0.25, +0.42] | 1.03e-05 | 3.09e-05 | 是 | 4.33e-19 | 1.30e-18 | 是 |

解读：

- 三组准确率差异均不显著，且没有一组 95% CI 排除 0；
- 若只关心 GRPO 与 Base，±1 pp 等价成立；若关心 SFT 参与的两组比较，±1 pp 等价不成立，但 ±2 pp 等价成立；
- 统计不显著与等价性成立是两个不同结论，后者依赖预先设定的 SESOI（最小感兴趣差异）。

### 3.3 未解析答案（次级分析）

| 比较 | 旧 unparsed | 新 unparsed | 差值 (pp) | 95% CI (pp) | gained / lost / unchanged | McNemar 精确 p | Holm 校正 p |
|---|---:|---:|---:|---:|---:|---:|---:|
| SFT vs Base | 4.12% | 3.62% | −0.51 | [−0.88, −0.17] | 3 / 15 / 2358 | 0.00754 | 0.0226 |
| GRPO vs SFT | 3.62% | 4.08% | +0.46 | [+0.13, +0.80] | 14 / 3 / 2359 | 0.0127 | 0.0255 |
| GRPO vs Base | 4.12% | 4.08% | −0.04 | [−0.13, +0.00] | 0 / 1 / 2375 | 1 | 1 |

说明：

- 未解析率的变化幅度均小于 1 pp，但对 SFT vs Base、GRPO vs SFT 在 Holm 校正后达到统计显著；
- Base vs GRPO 只有 1 条不一致样本，p 值与 CI 离散，不能据此做精确的 OR 推断；
- unparsed 是“模型没有按要求给出 A/B/C/D”的行为指标，与准确率并非同一终点，解读时不应把 unparsed 变化直接当作能力变化。

## 4. 解释与局限

- **配对设计已利用**：准确率与 unparsed 都按相同 `example_id` 配对，使用精确 McNemar、配对 bootstrap 与配对 TOST；
- **多重比较**：主终点 accuracy 与次级终点 unparsed 分开定义分析族并各自做 Holm 校正；等价性 TOST 在每个边界内单独校正；
- **等价边界是主观选择**：±1 pp 与 ±2 pp 是预先指定的实际可忽略差异阈值；换用其他边界会改变等价性结论；
- **单次训练**：每个模型变体只有一个训练/评测结果；置信区间只反映 2,376 道题的评测抽样不确定性，不包含训练种子或初始化变异；
- **评测协议差异**：Base 使用 `float16`，SFT/GRPO 使用 `bfloat16`；ARC-Easy 的 prompt、最大生成 token 数和 repetition penalty 在三个模型间一致。协议差异仍可能影响跨模型比较，详见 [Evaluation Protocol](../docs/evaluation-protocol.md)；
- **未解析样本处理**：主准确率指标仍沿用官方口径把未解析计为错误；次级分析只描述未解析率本身的差异，没有给出把未解析重新归类后的替代准确率或边界分析。

## 5. 复现

```bash
uv run python -m scripts.analysis.paired_arc_easy
```

脚本会读取以下评测文件，并写入 `experiments/analysis/arc_easy_paired_analysis.json`：

- `experiments/runs/baseline_full/eval/arc_easy/evaluation.json`
- `experiments/runs/sft_lora/eval/arc_easy/evaluation.json`
- `experiments/runs/grpo_gsm8k/eval/arc_easy/evaluation.json`

分析 JSON 记录输入路径、SHA-256、脚本名、git 状态、bootstrap 设置、等价边界和所有比较结果。报告中的表格来自该 JSON；如需更新数值，请先重新运行脚本，再同步更新本报告。
