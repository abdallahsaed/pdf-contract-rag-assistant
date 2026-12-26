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

| Metric | Passes when |
|---|---|
| `evidence_in_candidates` | The proving text is among the chunks found by dense + BM25 search |
| `evidence_ranked_first` | It is first after reranking |
| `evidence_in_llm_context` | It is in the top 3 chunks, which are all the LLM sees |
| `correct_answer` | The answer has the expected value and is not a refusal |
| `correct_citation` | The page **and** the quoted lines shown to the user are both right |
| `correct_answer_and_citation` | Both of the above. This is the main score |
| `correct_clause` | A correct citation also names the right clause |
| `wrong_answer_with_citation` | A wrong answer still gets a citation (lower is better) |
| `refused_when_not_in_contract` | An unanswerable question gets a refusal |
| `wrongly_refused` | An answerable question gets a refusal (lower is better) |

## Baseline

Original pipeline, `llama3.2:1b` (8-bit, temperature 0). Full output: `eval/results/1-baseline-llama3.2-1b.json`.

| Metric | Score |
|---|---|
| Evidence in candidates | 31 / 32 |
| Evidence ranked first | 22 / 32 |
| Evidence in LLM context | 29 / 32 |
| Correct answer | 17 / 32 |
| Correct citation | **0 / 32** |
| Correct answer and citation | **0 / 32** |
| Refused when not in contract | 8 / 8 |
| Wrongly refused (lower is better) | 8 / 32 |

## Findings

1. **No citation is correct.** Pages are stored from 0 and shown as they are, so each is one too low. The app also always shows the first chunk, which held the proof in only 22 of 32 questions. Fixing the page number alone would give 22 / 32.
2. **Most wrong answers come from the LLM step.** In 12 of the 15 wrong answers, the proving text was in the LLM's context. It refused, picked the wrong table column, or reversed the meaning.
3. **Search misses are few.** The other 3 wrong answers did not have the proving text in the top 3 chunks.

## Progress

| Step | Correct answer | Correct citation | Both |
|---|---|---|---|
| 1. Baseline | 17 / 32 | 0 / 32 | 0 / 32 |
| 2. [Citations](citations.md) | 18 / 32 | 19 / 32 | 18 / 32 |

## Run it

```
python evaluation.py                    # default model
python evaluation.py --model <name>     # any model pulled in Ollama
python evaluation.py --retrieval-only   # no Ollama needed
pip install pytest && python -m pytest tests   # checks the scoring code
```

## Limits

- One contract and 40 questions, so a change of one or two answers is not meaningful.
- Scoring uses text patterns. Read the saved answers as well as the score.
- If the model is fine-tuned later, these questions must stay out of the training data.
