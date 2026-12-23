# IFEval 配对与聚类统计分析

本文档是 `experiments/analysis/ifeval_paired_analysis.json` 的可读版本，记录 Base、SFT、GRPO 三个模型在 IFEval（541 个 prompt、834 条 instruction）上的配对比较、聚类稳健推断、等价性检验和多重比较校正。数值由 `scripts/analysis/paired_ifeval.py` 生成；手工修改 JSON 后应重新运行脚本，而不是直接编辑 JSON。

> **分支说明：** SFT 与 GRPO 是从同一基座独立训练的两个 LoRA 分支；GRPO 未加载 SFT adapter，文中 SFT 与 GRPO 的差异均指独立分支之间的差异，不代表在 SFT 基础上继续训练。

## 0. 结论摘要

- 样本：IFEval 共 **541** 个 prompt、**834** 条 instruction，三个模型使用完全相同的 prompt 与 instruction。
- **SFT 显著低于 Base**：四个指标均显著下降（Holm 校正后 p 均小于 0.001）。prompt-level strict 从 15.90% 降到 9.43%（−6.47 pp，95% CI [−9.61, −3.51] pp）；instruction-level strict 从 28.54% 降到 15.59%（−12.95 pp，95% CI [−16.09, −9.80] pp）。
- **GRPO 显著高于 SFT**：四个指标均显著高于 SFT（Holm 校正后 p 均小于 0.001）。prompt-level strict 为 +6.84 pp（95% CI [+3.70, +9.98] pp），instruction-level strict 为 +13.55 pp（95% CI [+10.48, +16.71] pp）。
- **GRPO 与 Base 没有显著差异，但也不能据此宣称“等价”或“略优于 Base”**：四个指标的 GRPO − Base 点估计均为正（+0.37 到 +0.96 pp），Holm 校正后 p 值均为 1；在 ±1 pp 与 ±2 pp 两种等价边界下，TOST 检验均未确立等价（Holm 校正后 p 均大于 0.7）。90% bootstrap CI 的上限仍可达约 +2.0 到 +2.6 pp。
- instruction-level 指标按 prompt 聚类处理。配对差值的聚类设计效应约为 **1.00–1.06**，有效样本量约为 785–830（名义 instruction 数为 834）；即配对后组内相关对标准误影响很小，但推断仍使用聚类稳健标准误与按 prompt 重采样的 bootstrap。

## 1. 数据与配对结构

| 项目 | 内容 |
|---|---|
| 数据集 | IFEval |
| prompt 数 | 541 |
| instruction 数 | 834 |
| 配对变量 | 同一 `example_id` 上的 prompt-level 二元得分，以及同一 prompt 内同一位置的 instruction-level 二元得分 |
| 比较 | SFT vs Base、GRPO vs SFT、GRPO vs Base |
| 原始分数 | `experiments/runs/*/eval/ifeval/evaluation.json` 的 `samples[].details` |
| 分析脚本 | `scripts/analysis/paired_ifeval.py` |
| 公共统计函数 | `scripts/analysis/paired_stats.py` |
| 机器可读结果 | `experiments/analysis/ifeval_paired_analysis.json` |

对齐检查在脚本中完成：

1. 三个模型的 `example_id` 集合完全一致，无重复、无缺失；
2. 每个 prompt 的 `instruction_id_list` 在三个模型间完全一致；
3. 每个 prompt 的 instruction 数组长度一致，总计 834 条；
4. 由逐样本得分重算的四个指标与 `evaluation.json` 中记录的 `metrics` 在 1e-12 容差内一致。

对每条配对单位定义 `gained`（旧错新对）、`lost`（旧对新错）、`unchanged`。prompt-level 指标的配对单位是 prompt；instruction-level 指标的配对单位是 instruction，点估计采用与官方指标一致的 micro 口径：所有 instruction 正确数之和除以 instruction 总数 834。

## 2. 统计方法

### 2.1 Prompt-level 指标：精确 McNemar + 配对 bootstrap

prompt-level strict / loose 以 541 个 prompt 为配对单位：

- 双侧精确 McNemar 检验，等价于在不一致 prompt 上做 `binomtest(min(gained, lost), n=gained+lost, p=0.5)`；
- 10,000 次配对 percentile bootstrap，固定随机种子 42，对 prompt 索引有放回重采样，两个模型共用同一组索引；
- 报告 95% CI（用于差异推断）和 90% CI（用于等价性检验）。

### 2.2 Instruction-level 指标：按 prompt 聚类的配对推断

instruction-level strict / loose 以 834 条 instruction 为观测单位、以 541 个 prompt 为聚类：

- 设第 `i` 个 prompt 有 `m_i` 条 instruction，聚类内配对差之和为 `d_i = Σ_j (new_ij − old_ij)`，权重为 `w_i = m_i`；
- 点估计为 `Σ_i d_i / Σ_i w_i`；
- 聚类稳健方差为 `n / (n − 1) × Σ_i (d_i − w_i × estimate)^2 / (Σ_i w_i)^2`，其中 `n = 541`；
- 主检验使用聚类稳健 Wald t 检验（自由度 `n − 1 = 540`），不使用把 instruction 当独立样本的精确 McNemar；
- bootstrap 以 prompt 为整群重采样，保留 prompt 内 instruction 的相关结构；
- 额外报告配对差值的 **设计效应**（聚类稳健方差 / 把 instruction 视为独立的朴素方差）和有效样本量 `834 / design_effect`。

### 2.3 等价性检验（TOST）

对四个指标都做配对 TOST，等价区间预先设定为：

- 主要边界：**±2 pp**；
- 更严格的敏感性边界：**±1 pp**。

TOST 的每一侧使用与主检验相同的聚类稳健 t 标准误（例级/题级数据退化为普通配对 t 标准误）。当 `tost_p < 0.05` 时认为在对应边界内等价；同时报告 90% bootstrap CI 是否完全落在等价边界内，作为一致性检查。等价性检验的 p 值在每个边界内对 4 个指标 × 3 个比较共 12 项做 Holm 校正。

注意：等价区间是“实际可忽略差异”的主观阈值；不显著本身不构成等价性证据，也不构成“无差异”的证明。

### 2.4 效应大小与多重比较

- 效应大小报告绝对差值（pp）、匹配对优势比 `OR = gained / lost` 及其 prompt 整群 bootstrap 95% CI、以及 `NNT = 1 / |diff|`；
- 主检验 p 值在 IFEval 内部对 4 个指标 × 3 个比较共 12 项做 Holm-Bonferroni 校正（`holm_adjusted_p`）；
- 等价性 TOST p 值在每个等价边界内分别对 12 项做 Holm 校正。

## 3. 主要结果

### 3.1 点估计、bootstrap CI 与配对检验

| 指标 | 比较 | 旧值 | 新值 | 差值 (pp) | 95% CI (pp) | gained / lost / unchanged | p | Holm p | OR [95% CI] |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Prompt strict | SFT vs Base | 15.90% | 9.43% | −6.47 | [−9.61, −3.51] | 19 / 54 / 468 | 5.06e-05 | 2.53e-04 | 0.352 [0.191, 0.578] |
| Prompt strict | GRPO vs SFT | 9.43% | 16.27% | +6.84 | [+3.70, +9.98] | 57 / 20 / 464 | 2.93e-05 | 1.76e-04 | 2.850 [1.742, 5.091] |
| Prompt strict | GRPO vs Base | 15.90% | 16.27% | +0.37 | [−1.66, +2.40] | 17 / 15 / 509 | 0.860 | 1 | 1.133 [0.545, 2.375] |
| Prompt loose | SFT vs Base | 17.56% | 9.98% | −7.58 | [−10.72, −4.44] | 20 / 61 / 460 | 5.66e-06 | 3.96e-05 | 0.328 [0.183, 0.524] |
| Prompt loose | GRPO vs SFT | 9.98% | 18.48% | +8.50 | [+5.36, +11.83] | 67 / 21 / 453 | 9.20e-07 | 7.36e-06 | 3.190 [2.062, 5.584] |
| Prompt loose | GRPO vs Base | 17.56% | 18.48% | +0.92 | [−1.11, +2.96] | 19 / 14 / 508 | 0.487 | 1 | 1.357 [0.667, 3.000] |
| Instruction strict | SFT vs Base | 28.54% | 15.59% | −12.95 | [−16.09, −9.80] | 42 / 150 / 642 | 8.12e-15 | 7.31e-14 | 0.280 [0.187, 0.393] |
| Instruction strict | GRPO vs SFT | 15.59% | 29.14% | +13.55 | [+10.48, +16.71] | 153 / 40 / 641 | 2.70e-16 | 2.70e-15 | 3.825 [2.750, 5.643] |
| Instruction strict | GRPO vs Base | 28.54% | 29.14% | +0.60 | [−1.22, +2.49] | 33 / 28 / 773 | 0.529 | 1 | 1.179 [0.700, 2.050] |
| Instruction loose | SFT vs Base | 30.22% | 16.07% | −14.15 | [−17.37, −10.82] | 43 / 161 / 630 | 2.09e-16 | 2.30e-15 | 0.267 [0.180, 0.371] |
| Instruction loose | GRPO vs SFT | 16.07% | 31.18% | +15.11 | [+11.84, +18.34] | 167 / 41 / 626 | 1.71e-18 | 2.05e-17 | 4.073 [2.960, 5.893] |
| Instruction loose | GRPO vs Base | 30.22% | 31.18% | +0.96 | [−0.97, +2.90] | 36 / 28 / 770 | 0.333 | 1 | 1.286 [0.771, 2.188] |

说明：prompt-level 的 p 值来自精确 McNemar；instruction-level 的 p 值来自按 prompt 聚类的稳健 t 检验。

### 3.2 聚类设计效应（instruction-level）

| 指标 | 比较 | 聚类稳健 SE (pp) | 设计效应 | 有效 n |
|---|---|---:|---:|---:|
| Instruction strict | SFT vs Base | 1.62 | 1.02 | 813.9 |
| Instruction strict | GRPO vs SFT | 1.60 | 1.00 | 829.9 |
| Instruction strict | GRPO vs Base | 0.95 | 1.03 | 807.4 |
| Instruction loose | SFT vs Base | 1.67 | 1.03 | 808.6 |
| Instruction loose | GRPO vs SFT | 1.66 | 1.01 | 823.3 |
| Instruction loose | GRPO vs Base | 0.99 | 1.06 | 784.5 |

配对差值层面聚类造成的方差膨胀很小；但指标本身仍属于 prompt 内嵌套结构，报告按 prompt 聚类的标准误、bootstrap 与稳健检验更符合设计。

### 3.3 等价性检验

下表给出 90% bootstrap CI 与两个等价边界的 TOST p 值（括号内为 Holm 校正 p）。

| 指标 | 比较 | 差值 (pp) | 90% CI (pp) | ±1 pp TOST p（Holm） | ±1 pp 等价 | ±2 pp TOST p（Holm） | ±2 pp 等价 |
|---|---|---:|---:|---:|---|---:|---|
| Prompt strict | SFT vs Base | −6.47 | [−9.06, −3.88] | 1（1） | 否 | 0.998（1） | 否 |
| Prompt strict | GRPO vs SFT | +6.84 | [+4.25, +9.43] | 1（1） | 否 | 0.999（1） | 否 |
| Prompt strict | GRPO vs Base | +0.37 | [−1.29, +2.03] | 0.274（1） | 否 | 0.0599（0.719） | 否 |
| Prompt loose | SFT vs Base | −7.58 | [−10.17, −4.99] | 1（1） | 否 | 1（1） | 否 |
| Prompt loose | GRPO vs SFT | +8.50 | [+5.73, +11.28] | 1（1） | 否 | 1（1） | 否 |
| Prompt loose | GRPO vs Base | +0.92 | [−0.92, +2.59] | 0.472（1） | 否 | 0.156（1） | 否 |
| Instruction strict | SFT vs Base | −12.95 | [−15.57, −10.30] | 1（1） | 否 | 1（1） | 否 |
| Instruction strict | GRPO vs SFT | +13.55 | [+11.00, +16.21] | 1（1） | 否 | 1（1） | 否 |
| Instruction strict | GRPO vs Base | +0.60 | [−0.96, +2.18] | 0.337（1） | 否 | 0.0709（0.780） | 否 |
| Instruction loose | SFT vs Base | −14.15 | [−16.87, −11.37] | 1（1） | 否 | 1（1） | 否 |
| Instruction loose | GRPO vs SFT | +15.11 | [+12.35, +17.82] | 1（1） | 否 | 1（1） | 否 |
| Instruction loose | GRPO vs Base | +0.96 | [−0.70, +2.59] | 0.484（1） | 否 | 0.147（1） | 否 |

解读：

- 涉及 SFT 的大幅变化明显不具备等价性，这与显著下降/上升的方向一致；
- GRPO 与 Base 的四个指标差异都不显著，但 90% CI 上限约 +2.0 到 +2.6 pp，因此既不能声称“与 Base 等价”，也不能把“略微超过 Base”当作可靠结论；
- 若要缩小 CI 或宣称等价，需要更多 prompts 或更低噪声的评测设计，而不是依靠点估计大小判断。

## 4. 解释与局限

- **配对与聚类已利用**：prompt-level 指标使用精确 McNemar 和配对 bootstrap；instruction-level 指标使用 prompt 聚类稳健检验与整群 bootstrap，避免把 834 条 instruction 当作彼此独立。
- **多重比较族**：Holm 校正覆盖 IFEval 内部 4 个指标 × 3 个比较 = 12 项主检验；等价性 TOST p 值在每个边界内另行做 12 项 Holm 校正。IFEval 四个指标高度相关，但未在模型间做联合分布建模。
- **单次训练**：每个模型变体只有一个训练/评测结果；置信区间只反映 541 个 prompt（834 条 instruction）的评测抽样不确定性，不包含训练种子、初始化或解码设置带来的变异。
- **评测协议差异**：Base 使用 `float16`，SFT/GRPO 使用 `bfloat16`；三个模型的 IFEval prompt 与 repetition penalty 配置一致。协议差异仍可能影响跨模型比较，详见 [Evaluation Protocol](../docs/evaluation-protocol.md)。
- **等价区间的主观性**：±1 pp 与 ±2 pp 是预先设定的实际可忽略差异边界，不等价不代表存在实质差异，等价也不自动代表模型能力相同。
- **指令类型未分层**：当前指标是全部 instruction 的 micro 平均；不同 instruction 类型的难度和样本量不同，后续可按 instruction 类型做预先登记的亚组分析并控制多重比较。

## 5. 复现

```bash
uv run python -m scripts.analysis.paired_ifeval
```

脚本会读取以下评测文件，并写入 `experiments/analysis/ifeval_paired_analysis.json`：

- `experiments/runs/baseline_full/eval/ifeval/evaluation.json`
- `experiments/runs/sft_lora/eval/ifeval/evaluation.json`
- `experiments/runs/grpo_gsm8k/eval/ifeval/evaluation.json`

分析 JSON 记录输入路径、SHA-256、脚本名、git 状态、bootstrap 设置和所有比较结果。报告中的表格来自该 JSON；如需更新数值，请先重新运行脚本，再同步更新本报告。
