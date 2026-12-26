# Citations

**What:** every answer now shows the PDF page, the clause and the exact lines that support it, or a "Not verified" warning. **Why:** in the baseline, 0 of 32 citations were correct (see [evaluation.md](evaluation.md)).

## What was wrong

- Pages were counted from 0, so every page shown was one too low.
- The app always cited the first search result, even when the answer came from another one.
- Clause numbers were not stored at all.

## How it works now

1. **Indexing** (`loader.py`, `chunker.py`): pages start from 1, and each chunk stores the clause it starts in. A clause that continues on the next page keeps its number.
2. **Citing** (`citations.py`): after the LLM answers, the code searches the text the LLM was given for a 3-line passage that contains every number in the answer ("5%", "14 days"). For answers without numbers, most of the words must match. If several passages qualify, the cross-encoder picks the closest.
3. **Checking:** if no passage qualifies, the app says the answer is not verified.

The LLM is not asked for its source, because a 1B model does this unreliably. This also means any Ollama model works without changes.

Example: the model says the maximum delay damages are "8.7%". The contract says "8.7 10%", where 8.7 is the clause number. "8.7%" appears nowhere, so the answer is marked not verified.

## Results

Same 40 questions, `llama3.2:1b`:

| Metric | Before | After |
|---|---|---|
| Citation precision | 0 / 40 | **19 / 23** |
| Citation recall | 0 / 32 | **19 / 32** |
| Citation F1 | 0 | **0.691** |
| Correct answer and citation | 0 / 32 | **18 / 32** |
| Correct clause, when the citation is right | not shown | 16 / 16 |
| Correct answer | 17 / 32 | 18 / 32 |

All 18 correct answers now have a correct citation. The model and prompt did not change: the one extra correct answer is normal variation between runs, not an improvement.

## Limits

- **A citation shows where the text is, not that the answer is right.** 5 of the 14 wrong answers still got one, for example when the model read the wrong column of the price table. The user has to read the quoted lines.
- The remaining citation failures come from wrong or refused answers, so the next gain has to come from the model and the chunking.
- Clause detection expects headings like `8.7 Delay Damages`.

An index built before this change has no clause numbers. Rebuild it with `python embedder.py`.
