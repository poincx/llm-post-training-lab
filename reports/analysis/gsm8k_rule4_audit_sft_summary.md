# GSM8K Rule 4 Audit — SFT

Rule 4 reached: **913** predictions; audited samples with a number: **910**.
3 additional predictions reached rule 4 but contained no number (example_id 51, 64, 1218) and are excluded.

## Key findings

- 8 predictions took the number from the leading prompt echo; 0 of them are scored correct.
- 902 predictions took the number from the model completion.
- 1 prediction took the number from a verbatim question copy inside the completion (example_id 1227); 0 are scored correct.
- Of the 443 correct predictions, 421 are completion_only, 22 are both, and 0 is question_only.

## Source category

| Category | Samples | Correct | Incorrect |
|---|---:|---:|---:|
| question_only | 8 | 0 | 8 |
| completion_only | 784 | 421 | 363 |
| both | 118 | 22 | 96 |

## Extracted token location

| Location | Samples |
|---|---:|
| completion | 902 |
| prompt_echo | 8 |

## Prompt echo split

| Kind | Samples |
|---|---:|
| none | 879 |
| question_echo | 31 |

## Flags

- Degenerate repetition: **4** (322, 427, 445, 664)
- Completion contains a verbatim question copy: **9** (46, 469, 729, 832, 988, 1043, 1056, 1146, 1227)
- Completion contains the instruction copy: **0**

## question_only samples

| example_id | value | prompt echo | correct |
|---|---|---|---|
| 68 | 5 | question_echo | False |
| 156 | 2 | question_echo | False |
| 236 | 25 | question_echo | False |
| 319 | 45 | question_echo | False |
| 433 | 4 | question_echo | False |
| 496 | 14 | question_echo | False |
| 633 | 70 | question_echo | False |
| 704 | 10 | question_echo | False |

## Method

- A prediction is included when `extract_gsm8k_answer` reaches rule 4 and finds a number.
- Leading prompt echo is stripped before searching the completion. Only exact prompt prefixes are stripped; a paraphrased or fabricated question is treated as completion.
- Numbers are compared as normalized numeric tokens, not substrings. Matching is lexical, not semantic: `1/2` is not treated as `0.5`.
- `question_only`: the value occurs in the question but not in the completion.
- `completion_only`: the value occurs in the completion but not in the question.
- `both`: the value occurs in both. This does not imply that the model used the question occurrence; `extracted_token_location` records where the actual extracted token was.

