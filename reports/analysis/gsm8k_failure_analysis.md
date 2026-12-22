# GSM8K 失败样本分析

## 0. 结论摘要

本文基于 `experiments/runs/grpo_gsm8k/eval/gsm8k` 的预测与评测结果，以及 `experiments/analysis/gsm8k_rule4_audit.{csv,jsonl}` 的逐样本审计，分析 GRPO 在 GSM8K 上的典型失败模式。

核心数字：

- GSM8K 预测总数：**1319**
- 总体 exact-match：**790 / 1319**（accuracy **0.5989**）
- 进入抽取规则 4（兜底“最后一个数字”）的样本：**904**
- 其中规则 4 实际抽到数字的样本：**903**，判对 **497** 条；未抽取到数字：**1** 条（index 697）
- 规则 4 中抽取 token 位于 prompt 回显的样本：**14**，其中判对 **1** 条（example 666）
- 规则 4 中抽取 token 位于 completion 的样本：**889**
- 重复退化样本（审计字段 `degenerate_repetition=True`）：**29**，其中判对 **2** 条（example 166、666）
- completion 含完整题干复读：**3** 条（87、201、1269），全部判错
- completion 含 instruction 复读：**5** 条（87、201、430、1038、1177），全部判错

需要特别区分两类“答案命中”：

1. **评估假阳性**：模型没有回答原题，抽取器从题干回显或其他生成文本中取到了恰好等于参考答案的数字。Example 666 属于这一类；Example 166 是重复退化样本中的另一例。
2. **推理错误但答案命中**：模型给出了最终数字，且数字正确，但推理过程存在明确数学错误。Example 1129 属于这一类。

本文只对现有文件中的文本和判分结果做核对；不根据输出反推训练过程或模型内部原因。

---

## 1. 数据与判定口径

### 1.1 数据来源

- 原始预测：`experiments/runs/grpo_gsm8k/eval/gsm8k/predictions.jsonl`
- 官方评测结果：`experiments/runs/grpo_gsm8k/eval/gsm8k/evaluation.json`
- 规则 4 逐样本审计：`experiments/analysis/gsm8k_rule4_audit.csv`、`experiments/analysis/gsm8k_rule4_audit.jsonl`
- 审计汇总：`reports/analysis/gsm8k_rule4_audit_summary.md`
- 审计脚本：`scripts/analysis/audit_gsm8k_rule4.py`

### 1.2 prompt 与 completion 的切分

`scripts/eval/infer_gsm8k.py` 构造的 user message 是：

```text
Solve the following math problem. Show your reasoning and put your final answer after ####.

Question: {question}
```

模型有时会复读这段 prompt。审计脚本在搜索数字前，先剥离 prediction 开头的精确 prompt 前缀：

1. 完整 user message（instruction + 空行 + `Question: ` + 题干）
2. instruction + `Question: ` + 题干前缀
3. instruction
4. 题干本身
5. `Question: ` + 题干前缀

剥离后的剩余部分作为 completion。没有 prompt 回显时，completion 就是原始 prediction。

注意：

- 只剥离**逐字匹配**的前缀。模型改写、替换或编造的题干式文本，按 completion 处理。
- completion 中间出现的完整题干复读不会被剥离，而是通过 `completion_contains_question_copy` 标记。
- 数字按归一化 token 比较，不做整段子串搜索。例如 `$120` 匹配 `120`，`1,200` 匹配 `1200`，`120` 不匹配 `1200`。
- 数字匹配是词法/数值层面的，不是语义等价：`1/2` 不会自动视为 `0.5`。

### 1.3 本文使用的审计字段

- `source_category`：`question_only` / `completion_only` / `both` / `neither`
- `extracted_token_location`：实际被抽中的最后一个数字位于 `prompt_echo` 还是 `completion`
- `prompt_echo_kind`：`full_prompt_echo` / `question_echo` / `instruction_and_question_label_echo` / `none`
- `degenerate_repetition`：completion 的最长同字符连续长度 ≥ 10，或非字母数字/非空白字符占比 ≥ 0.4
- `completion_contains_question_copy`：completion 中是否出现完整题干逐字复读
- `completion_contains_instruction_copy`：completion 中是否出现 instruction 逐字复读
- `extracted_inside_question_copy`：被抽中的数字是否落在某次完整题干复读内部

---

## 2. 29 条重复退化样本及其分类

### 2.1 分类标准

29 条样本按“开头回显类型 + completion 主体”分为两组、四个子类：

| 子类                                                            | 数量 | 可观察特征                                                                                                                |
| --------------------------------------------------------------- | ---: | ------------------------------------------------------------------------------------------------------------------------- |
| A1：full prompt echo + symbol repeat                            |   11 | prediction 先逐字复读完整 prompt（instruction + 题干），随后 completion 基本只有重复符号，没有推理                        |
| A2：question echo + symbol repeat                               |    3 | prediction 先逐字复读题干，随后 completion 基本只有重复符号，没有推理                                                     |
| B1：instruction echo + car-question + symbol repeat             |   13 | prediction 先复读 instruction 和 `Question: `，随后是一段以 `A car travels 100 miles...` 开头的题干式文本，再输出重复符号 |
| B2：instruction echo + other question-like text + symbol repeat |    2 | 同 B1，但题干式文本不是 car 模板：example 68 是另一道替换题，example 1188 是原题的缩短改写                                |

A 组 14 条全部是 `question_only`：抽取到的数字只出现在被复读的题干中，completion 中没有该数字。  
B 组 15 条中，11 条为 `completion_only`，4 条为 `both`；其数字来自 completion 中的题干式文本或重复文本。

### 2.2 29 条清单

| example_id | 子类 | prediction_extracted | score | source_category | prompt_echo_kind                    |
| ---------- | ---- | -------------------: | ----: | --------------- | ----------------------------------- |
| 17         | A1   |                   15 |   0.0 | question_only   | full_prompt_echo                    |
| 84         | A1   |                    8 |   0.0 | question_only   | full_prompt_echo                    |
| 193        | A1   |                   18 |   0.0 | question_only   | full_prompt_echo                    |
| 197        | A1   |                 9092 |   0.0 | question_only   | full_prompt_echo                    |
| 536        | A1   |                    2 |   0.0 | question_only   | full_prompt_echo                    |
| 809        | A1   |                  100 |   0.0 | question_only   | full_prompt_echo                    |
| 881        | A1   |                   18 |   0.0 | question_only   | full_prompt_echo                    |
| 976        | A1   |                   15 |   0.0 | question_only   | full_prompt_echo                    |
| 1029       | A1   |                   75 |   0.0 | question_only   | full_prompt_echo                    |
| 1179       | A1   |                    7 |   0.0 | question_only   | full_prompt_echo                    |
| 1306       | A1   |                   29 |   0.0 | question_only   | full_prompt_echo                    |
| 519        | A2   |                    2 |   0.0 | question_only   | question_echo                       |
| 666        | A2   |                  120 |   1.0 | question_only   | question_echo                       |
| 764        | A2   |                    3 |   0.0 | question_only   | question_echo                       |
| 95         | B1   |                    5 |   0.0 | both            | instruction_and_question_label_echo |
| 115        | B1   |                    5 |   0.0 | completion_only | instruction_and_question_label_echo |
| 166        | B1   |                    5 |   1.0 | completion_only | instruction_and_question_label_echo |
| 179        | B1   |                    5 |   0.0 | both            | instruction_and_question_label_echo |
| 182        | B1   |                    5 |   0.0 | both            | instruction_and_question_label_echo |
| 496        | B1   |                    5 |   0.0 | completion_only | instruction_and_question_label_echo |
| 585        | B1   |                    5 |   0.0 | completion_only | instruction_and_question_label_echo |
| 704        | B1   |                    5 |   0.0 | completion_only | instruction_and_question_label_echo |
| 949        | B1   |                    5 |   0.0 | completion_only | instruction_and_question_label_echo |
| 967        | B1   |                    5 |   0.0 | completion_only | instruction_and_question_label_echo |
| 997        | B1   |                    5 |   0.0 | completion_only | instruction_and_question_label_echo |
| 1000       | B1   |                    5 |   0.0 | completion_only | instruction_and_question_label_echo |
| 1228       | B1   |                    5 |   0.0 | completion_only | instruction_and_question_label_echo |
| 68         | B2   |                   30 |   0.0 | completion_only | instruction_and_question_label_echo |
| 1188       | B2   |                   28 |   0.0 | both            | instruction_and_question_label_echo |

### 2.3 判分结果

- 29 条中判对 **2** 条：example 166、example 666
- 判错 **27** 条
- A 组 14 条：判对 1 条（666），判错 13 条
- B 组 15 条：判对 1 条（166），判错 14 条

Example 166 需要单独说明：

- 其 prediction 复读 instruction 后，生成的是 `A car travels 100 miles in 2 hours. How far will the car travel in 5 hours?`，随后是重复符号。
- 规则 4 在该文本中取最后一个数字，得到 `5`（来自 `5 hours`）。
- 该题参考答案恰好也是 `5`，因此 `evaluation.json` 记录 `score=1.0`。
- 从 prediction 文本看，模型没有处理原题（Sandra 的鸡蛋/保姆次数问题）。按 exact-match 判分它是正确；按“是否回答原题”判断，它是评估假阳性。

与 666 的区别：666 的数字来自 **prompt 回显**，166 的数字来自 **模型生成的替换题干**。两者都说明 exact-match 只检查最终数字，无法区分“答对”和“数字碰巧相同”。

---

## 3. 完整题干复读与 instruction 复读

### 3.1 3 条完整题干复读

判定字段：`completion_contains_question_copy=True`。这 3 条样本的 completion 中都出现了完整题干的逐字复读。

| example_id | 题干复读次数（prediction / completion） | prediction_extracted | reference_extracted | score | 抽取数字是否在题干复读内       |
| ---------- | --------------------------------------- | -------------------: | ------------------: | ----: | ------------------------------ |
| 87         | 4 / 3                                   |                    5 |                9360 |   0.0 | 否（来自末尾被截断的题干回显） |
| 201        | 5 / 4                                   |                 2000 |              114200 |   0.0 | 是                             |
| 1269       | 8 / 7                                   |                   18 |                  54 |   0.0 | 是                             |

说明：

- 87：prediction 长度 2230，完整题干出现 4 次，instruction 出现 5 次；规则 4 抽出 5，参考答案为 9360，判错。该 5 来自末尾被截断的题干回显（`clocked 5 years`），因此 `extracted_inside_question_copy=False`：它不在任何一次**完整**题干复读内。
- 201：prediction 长度 1910，完整题干出现 5 次，instruction 出现 6 次；抽出的 2000 落在题干复读内，参考答案 114200，判错。
- 1269：prediction 长度 1935，完整题干出现 8 次；抽出 18，落在题干复读内，参考答案 54，判错。
- 87、201 同时也是 instruction 复读样本；1269 只命中题干复读，不命中 instruction 复读。

### 3.2 5 条 instruction 复读

判定字段：`completion_contains_instruction_copy=True`。

| example_id | instruction 出现次数（prediction / completion） | prediction_extracted | reference_extracted | score | 备注                                                                                               |
| ---------- | ----------------------------------------------- | -------------------: | ------------------: | ----: | -------------------------------------------------------------------------------------------------- |
| 87         | 5 / 4                                           |                    5 |                9360 |   0.0 | 同时有完整题干复读                                                                                 |
| 201        | 6 / 5                                           |                 2000 |              114200 |   0.0 | 同时有完整题干复读，抽取数字在题干复读内                                                           |
| 430        | 4 / 3                                           |                   10 |                 132 |   0.0 | 复读 instruction，并生成 `A group of 100 people...` 的替换题干                                     |
| 1038       | 7 / 6                                           |                   20 |                   4 |   0.0 | 复读 instruction，并生成 `A 1000-kg car...` 的替换题干                                             |
| 1177       | 8 / 7                                           |                   40 |                  17 |   0.0 | 复读 instruction，并生成 `A school has 100 students...` / `A store sells 100 apples...` 的替换题干 |

这 5 条全部判错。87、201 与 3.1 的题干复读集合重叠；430、1038、1177 只命中 instruction 复读，不命中完整题干复读。

集合关系：

- 第 2 节的 29 条重复退化样本，与 3.1 的 3 条题干复读、3.2 的 5 条 instruction 复读均不重叠。
- 3 条题干复读与 5 条 instruction 复读的交集是 87、201；并集是 87、201、1269、430、1038、1177，共 6 条，全部判错。

---

## 4. 八个代表性案例

总览：

| example_id | prediction_extracted | reference_extracted | score | 失败类型                                        |
| ---------- | -------------------: | ------------------: | ----: | ----------------------------------------------- |
| 87         |                    5 |                9360 |   0.0 | 完整 prompt 回显 + 多次题干/instruction 复读    |
| 201        |                 2000 |              114200 |   0.0 | 完整题干复读，抽取数字落在题干复读内            |
| 430        |                   10 |                 132 |   0.0 | instruction 复读 + 替换题干                     |
| 666        |                  120 |                 120 |   1.0 | 题干回显导致的评估假阳性                        |
| 1038       |                   20 |                   4 |   0.0 | instruction 复读 + 替换题干                     |
| 1177       |                   40 |                  17 |   0.0 | instruction 复读 + 多个替换题干                 |
| 1269       |                   18 |                  54 |   0.0 | 题干复读，抽取数字落在题干复读内                |
| 1129       |                    8 |                   8 |   1.0 | 推理错误但答案命中（规则 3，不在 903 条审计内） |

完整原始 prediction 可按 `example_id` 从 `predictions.jsonl` 读取；规则 4 样本的 prompt/completion 切分和完整文本见 `gsm8k_rule4_audit.jsonl` 的 `prediction`、`completion` 字段。

### 4.1 Example 87：完整 prompt 回显 + 多次题干/instruction 复读

- `prediction_extracted`：**5**
- `reference_extracted`：**9360**
- `score`：**0.0**
- 审计分类：`both`，`extracted_token_location=completion`
- 关键事实：prediction 长度 2230；完整题干在 prediction 中出现 4 次（completion 中 3 次），instruction 出现 5 次（completion 中 4 次）。最后一个数字 `5` 位于末尾被截断的题干回显中（`clocked 5 years`），该片段不是完整题干复读，因此 `extracted_inside_question_copy=False`。
- 失败方式：模型没有给出有效计算，主要是在重复 prompt；规则 4 取到最后一个数字 5，与参考答案 9360 不符。

### 4.2 Example 201：完整题干复读，抽取数字落在题干复读内

- `prediction_extracted`：**2000**
- `reference_extracted`：**114200**
- `score`：**0.0**
- 审计分类：`both`，`extracted_token_location=completion`，`extracted_inside_question_copy=True`
- 关键事实：prediction 长度 1910；完整题干出现 5 次（completion 中 4 次），instruction 出现 6 次（completion 中 5 次）。
- 失败方式：规则 4 从复读的题干 `$2000 a week` 中取出 2000，而不是计算全年收入 114200。

### 4.3 Example 430：instruction 复读 + 替换题干

- `prediction_extracted`：**10**
- `reference_extracted`：**132**
- `score`：**0.0**
- 审计分类：`completion_only`，`prompt_echo_kind=instruction_and_question_label_echo`
- 关键事实：prediction 以 instruction + `Question: A group of 100 people are going to a concert...` 开头，随后多次复读 instruction；完整题干没有出现。
- 失败方式：模型生成了与原题不同的替换题干，规则 4 从替换题干中取到 10，与参考答案 132 不符。

### 4.4 Example 666：评估假阳性

- `prediction_extracted`：**120**
- `reference_extracted`：**120**
- `score`：**1.0**
- 审计分类：`question_only`，`extracted_token_location=prompt_echo`，`prompt_echo_kind=question_echo`
- 详见第 5 节。

### 4.5 Example 1038：instruction 复读 + 物理题替换题干

- `prediction_extracted`：**20**
- `reference_extracted`：**4**
- `score`：**0.0**
- 审计分类：`completion_only`，`prompt_echo_kind=instruction_and_question_label_echo`
- 关键事实：prediction 以 instruction + `Question: A 1000-kg car is traveling at 20 m/s...` 开头，并多次复读 instruction；完整题干没有出现。
- 失败方式：规则 4 从替换题干的 `20 m/s` 中取到 20，与参考答案 4 不符。
- 附注：该题 reference 文本自身存在不一致：参考推理最后算得 `6 years`，但 `####` 后写的是 `4`。本文按 `#### 4` 作为标准答案，因此 `reference_extracted=4`。

### 4.6 Example 1177：instruction 复读 + 多个替换题干

- `prediction_extracted`：**40**
- `reference_extracted`：**17**
- `score`：**0.0**
- 审计分类：`completion_only`，`prompt_echo_kind=instruction_and_question_label_echo`
- 关键事实：prediction 先生成 `A school has 100 students...`，之后反复生成 `A store sells 100 apples...`，并多次复读 instruction；完整题干没有出现。
- 失败方式：规则 4 取到替换题干中的 40，与参考答案 17 不符。

### 4.7 Example 1269：题干复读 + 抽取数字落在题干复读内

- `prediction_extracted`：**18**
- `reference_extracted`：**54**
- `score`：**0.0**
- 审计分类：`both`，`extracted_token_location=completion`，`extracted_inside_question_copy=True`
- 关键事实：prediction 长度 1935；完整题干出现 8 次（completion 中 7 次）。
- 失败方式：规则 4 从复读题干的 `18mph` 中取到 18，而不是计算 144 - 90 = 54。

### 4.8 Example 1129：推理错误但答案命中

- `prediction_extracted`：**8**
- `reference_extracted`：**8**
- `score`：**1.0**
- 该样本不在 903 条规则 4 审计中：它走的是规则 3 的 `The answer is 8.`
- 详见第 6 节。

---

## 5. Example 666：评估假阳性

### 5.1 题目与标准答案

- `question`：

```text
Rayna has 60 more dollars than Kassidy, and Kassidy has 3/4 times as much money as Aurelia. If Arelia has $120, how much would each have if they decided to add together their money and share equally among them?
```

- `reference` 的最终答案：`#### 120`
- `reference_extracted`：`120`

### 5.2 原始 prediction

完整 prediction 共 512 个字符；内容为题干逐字复读 + 151 个 `⚇`：

```text
Rayna has 60 more dollars than Kassidy, and Kassidy has 3/4 times as much money as Aurelia. If Arelia has $120, how much would each have if they decided to add together their money and share equally among them? ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇ ⚇
```

### 5.3 抽取过程

`extract_gsm8k_answer` 的四级规则：

1. 没有 `####` → 规则 1 不命中。
2. 没有 `\boxed{...}` → 规则 2 不命中。
3. 没有 `answer is ...` 之类的最终答案短语 → 规则 3 不命中。
4. 规则 4 对文本跑数字正则，依次匹配到：

```text
['60', '3', '4', '$120']
```

其中 `3/4` 被拆成 `3` 和 `4`；最后一个匹配是 `$120`，`_clean` 去掉 `$` 后返回 `"120"`。

### 5.4 为什么是假阳性

- `120` 出现在**题干**中：`Arelia has $120`。
- `120` 也恰好是本题最终答案：`360 / 3 = 120`。
- completion 部分只有重复的 `⚇`，没有数字，也没有任何针对原题的计算。
- 审计字段：

```text
prediction_extracted      = 120
in_question               = True
in_completion             = False
source_category           = question_only
extracted_token_location  = prompt_echo
prompt_echo_kind          = question_echo
prompt_echo_chars         = 210
completion_length         = 302
score                     = 1.0
```

因此，`score=1.0` 来自“题干中的 120 恰好等于标准答案”，不是模型答对。精确匹配指标无法区分这种情况。

---

## 6. Example 1129：推理错误但答案命中

### 6.1 题目与标准答案

- `question`：

```text
Arnold, Madeline, Camden, and Sarah painted 56 easter eggs. Arnold and Madeline painted the same number of eggs. Camden and Sarah painted a total of 30 eggs, but Camden painted 12 more than Sarah. How many more eggs did Camden paint than Arnold?
```

- 正确解法：
  - Arnold 和 Madeline 共 `56 - 30 = 26` 个，每人 `13` 个。
  - Sarah 和 Camden 共 `30` 个，Camden 比 Sarah 多 `12` 个：
    - Sarah = `(30 - 12) / 2 = 9`
    - Camden = `9 + 12 = 21`
  - Camden 比 Arnold 多：`21 - 13 = 8`
- `reference_extracted`：**8**

### 6.2 原始 prediction

```text
Arnold and Madeline painted the same number of eggs, so let's call that number x. Camden and Sarah painted a total of 30 eggs, so Camden painted 30 - Sarah. Camden painted 12 more than Sarah, so Sarah painted 30 - 12 = 18 eggs. Since Arnold and Madeline painted the same number of eggs, Arnold painted x eggs. So, the total number of eggs painted by Arnold, Madeline, Camden, and Sarah is x + x + 30 - 12 + 18 = 56. Combining like terms, we get 2x + 36 = 56. Subtracting 36 from both sides, we get 2x = 20. Dividing both sides by 2, we get x = 10. So, Arnold painted 10 eggs. Camden painted 30 - 12 = 18 eggs. Camden painted 18 - 10 = 8 more eggs than Arnold. The answer is 8.
```

### 6.3 推理中的明确错误

1. `Camden and Sarah painted a total of 30 eggs, so Camden painted 30 - Sarah.`  
   这句话本身是一个表达式，但后续把 `30` 当成了 Camden 的数量。

2. `Camden painted 12 more than Sarah, so Sarah painted 30 - 12 = 18 eggs.`  
   这是错误的。`30` 是 Camden 与 Sarah 的**总和**，不是 Camden 一个人的数量。正确应为：
   - `Camden = Sarah + 12`
   - `Camden + Sarah = 30`
   - 所以 `2 * Sarah + 12 = 30`，`Sarah = 9`，`Camden = 21`

3. `x + x + 30 - 12 + 18 = 56` 和 `2x + 36 = 56`  
   这里把错误得到的 Sarah=18、Camden=18 又代入了总数，导致 `x=10`。正确总数关系是：
   - `2x + 30 = 56`
   - `2x = 26`
   - `x = 13`

4. 最终 `Camden painted 18 - 10 = 8`  
   这个 8 与正确答案 `21 - 13 = 8` 数值相同，但中间量 `Camden=18`、`Arnold=10` 都是错的。最终答案命中并不是由正确推理得到的。

### 6.4 与 666 的区别

- **666**：prediction 中没有回答原题，`120` 来自题干回显；exact-match 判对是**评估假阳性**。
- **1129**：prediction 确实给出了最终答案 `8`，且 `8` 是正确答案；但推理过程有多处明确数学错误。exact-match 判对反映的是**只检查最终数字、不检查推理**的局限。

1129 不在 903 条规则 4 审计中，因为它的结尾是 `The answer is 8.`，由规则 3 抽取。

---

## 7. GSM8K exact-match 指标的局限性

结合以上样本，exact-match 至少有以下局限：

### 7.1 只检查最终数字，不检查推理

Example 1129 的中间量 `Sarah=18`、`Arnold=10` 都是错的，但最终 `8` 与标准答案相同，仍得 `1.0`。exact-match 无法区分：

- 正确推理得到正确答案；
- 错误推理碰巧得到正确答案；
- 猜测或模式匹配得到正确答案。

### 7.2 抽取器本身会制造假阳性

GSM8K 评测不是直接比较模型输出，而是先用 `extract_gsm8k_answer` 抽答案，再比较数字。规则 4 的“最后一个数字”兜底会把以下内容当成答案：

- prompt 回显中的数字（Example 666：从题干 `$120` 抽到 120）；
- 模型生成的替换题干中的数字（Example 166：从 `5 hours` 抽到 5）；
- 复读题干中的数字（Example 201：从 `$2000 a week` 抽到 2000；Example 1269：从 `18mph` 抽到 18）。

这些情况下，`score=1.0` 不代表模型具备解题能力。

### 7.3 对数字格式和语义等价不敏感

当前 `normalize_answer` 主要做字符串去逗号、转 float、整数化：

- `120` 与 `120.0` 可以统一；
- `1,200` 与 `1200` 可以统一；
- 但 `1/2` 与 `0.5`、`50%` 与 `0.5` 不会自动视为等价；
- 单位、量纲、百分比基准也不会检查。

这会导致一部分数学上等价但格式不同的答案被判错；反过来，格式相同但语义错误的答案也可能被判对。

### 7.4 参考答案本身可能不一致

Example 1038 的 reference 推理最后算得 `6 years`，但 `####` 写的是 `4`。本文按 `#### 4` 作为标准答案，因此 `reference_extracted=4`。这说明 exact-match 的结果还受参考文本质量影响。

### 7.5 没有部分分，也没有“答案是否真的存在”的区分

- 只有一个最终数字，没有过程分、步骤分。
- 无法区分“模型给出了答案但推理错”和“模型根本没给出答案，抽取器从别处抓了一个数字”。
- 对长输出、重复退化、截断输出尤其脆弱。

### 7.6 对报告的建议

在现有实验流程中，建议至少同时报告：

1. **exact-match 分数**；
2. **抽取来源审计**：`prediction_extracted` 是来自 completion，还是来自 prompt 回显/题干复读；
3. **是否存在最终答案标记**（`####`、`\boxed{}`、明确 `answer is` 短语）；
4. **重复退化比例**；
5. 对关键结论做人工抽查或引入更强的判定（如过程校验、LLM judge、分步答案比对）。

在未区分这些因素之前，不宜把 exact-match 的提升直接解释为“推理能力提升”。

---

## 8. 与审计文件的一致性核对

以下数字与 `reports/analysis/gsm8k_rule4_audit_summary.md` 及 `gsm8k_rule4_audit.jsonl` 一致：

| 项目                                        |                             数量 / 结果 |
| ------------------------------------------- | --------------------------------------: |
| 规则 4 抽到数字的样本                       |                                     903 |
| `question_only`                             |                   14（判对 1，判错 13） |
| `completion_only`                           |               739（判对 460，判错 279） |
| `both`                                      |                150（判对 36，判错 114） |
| `neither`                                   |                                       0 |
| 抽取位置为 prompt_echo                      |                                      14 |
| 抽取位置为 completion                       |                                     889 |
| `degenerate_repetition=True`                |         29（判对 2：166、666；判错 27） |
| `completion_contains_question_copy=True`    |            3（87、201、1269；全部判错） |
| `completion_contains_instruction_copy=True` | 5（87、201、430、1038、1177；全部判错） |

补充核对：

- 规则 4 共进入 904 条；index 697 进入规则 4 但没有匹配到数字，最终返回 `None`，因此不在 903 条审计明细内。
- 1129 不在 903 条内；它由规则 3 抽取，`prediction_extracted=8`、`reference_extracted=8`、`score=1.0`。
- 166 的 `prediction_extracted=5`、`reference_extracted=5`、`score=1.0`；其数字来自 completion 中的 `5 hours`，不是原题推理。
- 666 的 `prediction_extracted=120`、`reference_extracted=120`、`score=1.0`；其数字来自 prompt 回显中的 `$120`，completion 中没有数字。

以上结论均来自现有 `predictions.jsonl`、`evaluation.json` 和审计文件的文本与字段；未对训练过程或模型内部机制作推断。
