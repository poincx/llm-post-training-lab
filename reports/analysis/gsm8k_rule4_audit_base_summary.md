# GSM8K Rule 4 Audit — Base

Rule 4 reached: **258** predictions; audited samples with a number: **258**.
No additional prediction reached rule 4 without a number.

## Key findings

- 0 predictions took the number from the leading prompt echo; 0 of them are scored correct.
- 258 predictions took the number from the model completion.
- No prediction took the number from a verbatim question copy inside the completion.
- Of the 101 correct predictions, 87 are completion_only, 14 are both, and 0 is question_only.

## Source category

| Category | Samples | Correct | Incorrect |
|---|---:|---:|---:|
| question_only | 0 | 0 | 0 |
| completion_only | 188 | 87 | 101 |
| both | 70 | 14 | 56 |

## Extracted token location

| Location | Samples |
|---|---:|
| completion | 258 |

## Prompt echo split

| Kind | Samples |
|---|---:|
| none | 258 |

## Flags

- Degenerate repetition: **0**
- Completion contains a verbatim question copy: **0**
- Completion contains the instruction copy: **0**

## question_only samples

| example_id | value | prompt echo | correct |
|---|---|---|---|

## Method

- A prediction is included when `extract_gsm8k_answer` reaches rule 4 and finds a number.
- Leading prompt echo is stripped before searching the completion. Only exact prompt prefixes are stripped; a paraphrased or fabricated question is treated as completion.
- Numbers are compared as normalized numeric tokens, not substrings. Matching is lexical, not semantic: `1/2` is not treated as `0.5`.
- `question_only`: the value occurs in the question but not in the completion.
- `completion_only`: the value occurs in the completion but not in the question.
- `both`: the value occurs in both. This does not imply that the model used the question occurrence; `extracted_token_location` records where the actual extracted token was.

