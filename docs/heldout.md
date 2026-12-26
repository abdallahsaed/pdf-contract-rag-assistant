# Held-out test

**What:** 28 new questions (`eval/questions_heldout.json`): 22 the contract answers and 6 it does not. **Why:** part of the [chunking step](chunking.md) was adjusted after reading mistakes on the first 40 questions, so its scores on those questions could be too good.

The questions were committed before any model ran on them, and nothing in the pipeline was changed afterwards.

## Results: before and after chunking

| Metric | `llama3.2:3b` before | after | `llama3.2:1b` before | after |
|---|---|---|---|---|
| Retrieval recall@1 | 0.864 (19/22) | 0.909 (20/22) | same | same |
| Retrieval recall@3 | 0.909 (20/22) | 0.955 (21/22) | same | same |
| Retrieval MRR@5 | 0.898 | 0.932 | same | same |
| Answer accuracy | 0.773 (17/22) | 0.773 (17/22) | 0.227 (5/22) | 0.318 (7/22) |
| Answer precision | 0.850 (17/20) | 0.944 (17/18) | 0.455 | 0.583 |
| Citation F1 | 0.857 | 0.850 | 0.364 | 0.529 |
| Refusal accuracy | 0.833 (5/6) | 1.000 (6/6) | 1.000 | 1.000 |
| Wrong answers with a citation | 3 | 1 | 6 | 5 |

"Same": retrieval does not depend on the model.

## What this shows

1. **The first 40 questions were too optimistic about chunking.** There, `llama3.2:3b` went from 26 to 28 correct answers. Here it stays at 17.
2. **Retrieval still improves, but by one question,** which is too small to be sure of on 22 questions.
3. **`llama3.2:3b` makes fewer wrong claims after chunking:** 1 wrong answer with a citation instead of 3. It refuses instead of guessing.
4. **`llama3.2:1b` is not good enough.** It answers 7 of 22, so the larger model matters more than the chunking.
5. **The next problem is wrong refusals.** In 3 of the 5 remaining mistakes of `llama3.2:3b`, the right text was the first search result and the model still said the answer was not there.

## Corrections made after the run

Two expected answers were too strict, and were corrected for both versions:

- The governing law is stated on page 22 as well as page 7. Both now count.
- The proving text for the progress-report deadline was longer than the quoted lines.

This changed the retrieval and citation scores of both versions, but no answer score.

## Rule

Do not use these questions for tuning, prompts or fine-tuning data. Run them with `python evaluation.py --heldout`.
