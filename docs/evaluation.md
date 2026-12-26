# Evaluation

**What:** a 40-question test for the whole pipeline. **Why:** every later change (citations, chunking, a different model, fine-tuning) has to beat a measured baseline.

## Test set

`eval/questions.json`, written from the sample contract:

| Kind | Count | Tests |
|---|---|---|
| `table` | 18 | Values in the Appendix to Tender, price table and penalties table |
| `clause` | 14 | Rules inside the numbered clauses |
| `unanswerable` | 8 | Information the contract does not contain, so the app must refuse |

Each answerable question stores the expected answer, the real PDF page and the text that proves it.

## Metrics

**Retrieval.** Each question has one proving passage, so recall@k is the share of questions where it is in the top k chunks.

| Metric | Meaning |
|---|---|
| `retrieval_recall@1`, `@3`, `@5` | The proving text is in the top 1, 3 or 5 chunks after reranking. The LLM sees the top 3 |
| `retrieval_recall_before_reranking` | It is anywhere in the dense + BM25 results |
| `retrieval_mrr@5` | Mean of 1 / rank of the proving chunk: 1.0 means always first |

**Answers**

| Metric | Meaning |
|---|---|
| `answer_accuracy` | Correct answers / all 32 answerable questions |
| `answer_precision` | Correct answers / questions the model did not refuse: how far to trust an answer when it gives one |
| `refusal_accuracy` | Refusals / the 8 questions the contract does not answer |

**Citations.** A citation is correct when the page **and** the quoted lines are both right.

| Metric | Meaning |
|---|---|
| `citation_precision` | Correct citations / citations shown |
| `citation_recall` | Correct citations / all 32 answerable questions |
| `citation_f1` | Harmonic mean of the two |
| `answer_and_citation_correct` | Both right for the same question |
| `clause_accuracy` | A correct citation also names the right clause |
| `wrong_answer_with_citation` | Number of wrong answers that still got a citation (lower is better) |

Precision and recall need a set of returned items, so they apply to retrieval and citations. A single answer is right or wrong, so it gets accuracy.

## Baseline

Original pipeline, `llama3.2:1b` (8-bit, temperature 0). Full output: `eval/results/1-baseline-llama3.2-1b.json`.

| Metric | Score | Count |
|---|---|---|
| Retrieval recall@1 | 0.688 | 22 / 32 |
| Retrieval recall@3 | 0.906 | 29 / 32 |
| Retrieval recall@5 | 0.969 | 31 / 32 |
| Retrieval MRR@5 | 0.801 | |
| Answer accuracy | 0.531 | 17 / 32 |
| Answer precision | 0.708 | 17 / 24 |
| Citation precision | **0.000** | 0 / 40 |
| Citation recall | **0.000** | 0 / 32 |
| Refusal accuracy | 1.000 | 8 / 8 |

## Findings

1. **No citation is correct.** Pages are stored from 0 and shown as they are, so each is one too low. The app also always shows the first chunk, which held the proof in only 22 of 32 questions. Fixing the page number alone would give 22 / 32.
2. **Most wrong answers come from the LLM step.** In 12 of the 15 wrong answers, the proving text was in the LLM's context. It refused, picked the wrong table column, or reversed the meaning.
3. **Search misses are few.** The other 3 wrong answers did not have the proving text in the top 3 chunks.

## Progress

| Step | Answer accuracy | Citation precision | Citation recall | Citation F1 |
|---|---|---|---|---|
| 1. Baseline, `llama3.2:1b` | 0.531 | 0.000 | 0.000 | 0.000 |
| 2. [Citations](citations.md), same model | 0.562 | 0.826 | 0.594 | 0.691 |
| 3. [Model comparison](models.md), `llama3.2:3b` | 0.812 | 0.833 | 0.781 | 0.806 |
| 4. [Chunking by clause and row](chunking.md), `llama3.2:3b` | **0.875** | **0.966** | **0.875** | **0.918** |

These 40 questions were used while improving the system. For an unbiased score, see the [held-out test](heldout.md): `llama3.2:3b` gets 0.773 answer accuracy and 0.850 citation F1.

## Run it

```
python evaluation.py                    # default model
python evaluation.py --model <name>     # any model pulled in Ollama
python evaluation.py --retrieval-only   # no Ollama needed
python evaluation.py --heldout          # the 28 held-out questions
python evaluation.py --rescore          # recompute metrics of saved results
pip install pytest && python -m pytest tests   # checks the scoring code
```

## Limits

- One contract and 40 questions, so a change of one or two answers is not meaningful.
- Scoring uses text patterns. Read the saved answers as well as the score.
- If the model is fine-tuned later, both question sets must stay out of the training data.
