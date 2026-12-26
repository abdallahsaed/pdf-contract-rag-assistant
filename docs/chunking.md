# Chunking by clause and table row

**What:** chunks now follow the contract's own structure instead of being cut every 800 characters. **Why:** the right text was the first search result for only 22 of 32 questions, and 3 answers never reached the LLM.

## What changed

1. **One chunk per clause** (`8.7 Delay Damages`). A clause longer than 1000 characters is split.
2. **One chunk per table row that names a clause** (`Percentage of Retention 14.3 5%`). Other tables stay whole, or are split if they are long.
3. **Every chunk starts with its title**, added if the page does not show it there, so search and the LLM know where the text comes from. Added titles are never quoted in citations.
4. **Table-of-contents pages are left out.** They repeat every clause title but hold no answers.
5. **Clause numbers in rows are marked for the LLM**: `Percentage of Retention (clause 14.3): 5%`. Without this, small models answered "14.3%". Citations still quote the original text.

## Results

Retrieval, same 40 questions:

| Metric | Before | After |
|---|---|---|
| Recall@1 | 0.688 (22/32) | **0.875 (28/32)** |
| Recall@3 (what the LLM sees) | 0.906 (29/32) | **0.969 (31/32)** |
| MRR@5 | 0.801 | **0.930** |

Answers and citations:

| Metric | `llama3.2:1b` before | after | `llama3.2:3b` before | after |
|---|---|---|---|---|
| Answer accuracy | 0.562 | **0.688** | 0.812 | **0.875 (28/32)** |
| Citation precision | 0.826 | **0.958** | 0.833 | **0.966 (28/29)** |
| Citation recall | 0.594 | **0.719** | 0.781 | **0.875 (28/32)** |
| Citation F1 | 0.691 | **0.821** | 0.806 | **0.918** |
| Wrong answers with a citation | 5 | 2 | 4 | 2 |

Better search was not enough by itself. With steps 1 to 4 only, `llama3.2:3b` got 25 correct answers instead of 26, because it read clause numbers as values. Step 5 raised it to 28.

## Limits

- Step 5 was added after looking at mistakes on these same 40 questions, so these scores are optimistic. On 28 [held-out questions](heldout.md), `llama3.2:3b` gave the same number of correct answers before and after (17 of 22).
- Clause headings must look like `8.7 Delay Damages`. A contract with another style falls back to splitting by length.
- The price table is still read as plain text. `llama3.2:3b` takes the "Two Blocks" value for one block in one question.

An older index must be rebuilt with `python embedder.py`.
