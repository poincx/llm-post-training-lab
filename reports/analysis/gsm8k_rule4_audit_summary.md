# GSM8K Rule 4 Audit — GRPO

Rule 4 reached: **904** predictions; audited samples with a number: **903**.
1 additional prediction reached rule 4 but contained no number (example_id 697) and is excluded.

## Key findings

- 14 predictions took the number from the leading prompt echo; 1 of them are scored correct (example_id 666).
- 889 predictions took the number from the model completion.
- 2 predictions took the number from a verbatim question copy inside the completion (example_id 201, 1269); 0 are scored correct.
- Of the 497 correct predictions, 460 are completion_only, 36 are both, and 1 is question_only.

## Source category

| Category | Samples | Correct | Incorrect |
|---|---:|---:|---:|
| question_only | 14 | 1 | 13 |
| completion_only | 739 | 460 | 279 |
| both | 150 | 36 | 114 |

## Extracted token location

| Location | Samples |
|---|---:|
| completion | 889 |
| prompt_echo | 14 |

## Prompt echo split

| Kind | Samples |
|---|---:|
| none | 851 |
| instruction_and_question_label_echo | 34 |
| full_prompt_echo | 13 |
| question_echo | 5 |

## Flags

- Degenerate repetition: **29** (17, 68, 84, 95, 115, 166, 179, 182, 193, 197, 496, 519, 536, 585, 666, 704, 764, 809, 881, 949, 967, 976, 997, 1000, 1029, 1179, 1188, 1228, 1306)
- Completion contains a verbatim question copy: **3** (87, 201, 1269)
- Completion contains the instruction copy: **5** (87, 201, 430, 1038, 1177)

## question_only samples

| example_id | value | prompt echo | correct |
|---|---|---|---|
| 17 | 15 | full_prompt_echo | False |
| 84 | 8 | full_prompt_echo | False |
| 193 | 18 | full_prompt_echo | False |
| 197 | 9092 | full_prompt_echo | False |
| 519 | 2 | question_echo | False |
| 536 | 2 | full_prompt_echo | False |
| 666 | 120 | question_echo | True |
| 764 | 3 | question_echo | False |
| 809 | 100 | full_prompt_echo | False |
| 881 | 18 | full_prompt_echo | False |
| 976 | 15 | full_prompt_echo | False |
| 1029 | 75 | full_prompt_echo | False |
| 1179 | 7 | full_prompt_echo | False |
| 1306 | 29 | full_prompt_echo | False |

## Method

- A prediction is included when `extract_gsm8k_answer` reaches rule 4 and finds a number.
- Leading prompt echo is stripped before searching the completion. Only exact prompt prefixes are stripped; a paraphrased or fabricated question is treated as completion.
- Numbers are compared as normalized numeric tokens, not substrings. Matching is lexical, not semantic: `1/2` is not treated as `0.5`.
- `question_only`: the value occurs in the question but not in the completion.
- `completion_only`: the value occurs in the completion but not in the question.
- `both`: the value occurs in both. This does not imply that the model used the question occurrence; `extracted_token_location` records where the actual extracted token was.

