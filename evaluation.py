"""
evaluation.py
Scores the full pipeline (retrieval, answer, citation) on eval/questions.json.

    python evaluation.py                       # default Ollama model
    python evaluation.py --model qwen3:4b      # compare another model
    python evaluation.py --retrieval-only      # no Ollama needed

Scoring is rule-based (regular expressions), so the same output always gets
the same score. What each metric means: docs/evaluation.md
"""

import argparse
import json
import re
import time
from pathlib import Path

from citations import is_refusal

QUESTIONS_PATH = Path("eval/questions.json")
RESULTS_DIR = Path("eval/results")
CONTEXT_SIZE = 3  # generator.py passes the top 3 chunks to the LLM


# ------------------------------------------------------------
# Scoring (no models needed, covered by tests/test_evaluation.py)
# ------------------------------------------------------------

def matches(pattern, text):
    return re.search(pattern, " ".join(text.split()), re.IGNORECASE) is not None


def is_correct_answer(question, answer):
    """Answerable: contains every expected value. Unanswerable: refuses."""
    if question["kind"] == "unanswerable":
        return is_refusal(answer)
    # Some wrong answers contain the right value ("can be extended by MORE than two years")
    forbidden = question.get("answer_must_not_match")
    if is_refusal(answer) or (forbidden and matches(forbidden, answer)):
        return False
    return all(matches(pattern, answer) for pattern in question["answer_must_match"])


def is_correct_citation(question, citation):
    """The cited page is right AND the quoted lines prove the answer."""
    return (
        citation is not None
        and citation["page"] in question["pages"]
        and matches(question["evidence"], citation["quote"])
    )


def first_hit(question, chunks):
    """1-based rank of the first chunk that contains the evidence, or None."""
    for rank, (text, page) in enumerate(chunks, start=1):
        if page in question["pages"] and matches(question["evidence"], text):
            return rank
    return None


def rate(values):
    values = list(values)
    return {"passed": sum(values), "total": len(values)}


def summarize(rows):
    answerable = [r for r in rows if r["kind"] != "unanswerable"]
    summary = {
        "evidence_in_candidates": rate(r["in_candidates"] for r in answerable),
        "evidence_ranked_first": rate(r["rank"] == 1 for r in answerable),
        "evidence_in_llm_context": rate(
            r["rank"] is not None and r["rank"] <= CONTEXT_SIZE for r in answerable
        ),
    }
    if "answer" in rows[0]:
        unanswerable = [r for r in rows if r["kind"] == "unanswerable"]
        summary.update({
            "correct_answer": rate(r["answer_correct"] for r in answerable),
            "correct_citation": rate(r["citation_correct"] for r in answerable),
            "correct_answer_and_citation": rate(
                r["answer_correct"] and r["citation_correct"] for r in answerable
            ),
            "correct_clause": rate(
                r["citation"]["clause"] == r["expected_clause"]
                for r in answerable if r["citation_correct"] and r["expected_clause"]
            ),
            "wrong_answer_with_citation": rate(
                not r["answer_correct"] and r["citation"] is not None for r in rows
            ),
            "refused_when_not_in_contract": rate(
                r["answer_correct"] for r in unanswerable
            ),
            "wrongly_refused": rate(is_refusal(r["answer"]) for r in answerable),
        })
    return summary


# ------------------------------------------------------------
# Running the pipeline
# ------------------------------------------------------------

def text_and_page(document):
    if isinstance(document, dict):
        return document["text"], document["metadata"]["page"]
    return document.page_content, document.metadata["page"]


def run(questions, model=None):
    from bm25_retriever import build_bm25, load_documents, search as bm25_search
    from hybrid_retriever import reciprocal_rank_fusion
    from reranker import rerank
    from retriever import load_vectorstore, search as dense_search

    if model:
        from generator import generate_answer

    vectorstore = load_vectorstore()
    documents = load_documents(vectorstore)
    bm25 = build_bm25(documents)

    rows = []
    for question in questions:
        query = question["question"]
        started = time.perf_counter()
        # Same steps and settings as app.py
        candidates = reciprocal_rank_fusion(
            dense_search(query, vectorstore, k=10),
            bm25_search(query, bm25, documents, k=10),
        )
        reranked = rerank(query, candidates, top_k=5)
        row = {
            "id": question["id"],
            "kind": question["kind"],
            "question": query,
            "expected": question["answer"],
            "expected_pages": question["pages"],
            "retrieved_pages": [text_and_page(d)[1] for d, _ in reranked],
        }
        if question["kind"] != "unanswerable":
            row["in_candidates"] = (
                first_hit(question, [text_and_page(d) for d, _ in candidates]) is not None
            )
            row["rank"] = first_hit(question, [text_and_page(d) for d, _ in reranked])
        if model:
            result = generate_answer(query, reranked, model=model)
            row["answer"] = result["answer"]
            row["citation"] = result["citation"] and {
                key: result["citation"][key] for key in ("page", "clause", "quote")
            }
            row["answer_correct"] = is_correct_answer(question, result["answer"])
            if question["kind"] != "unanswerable":
                row["citation_correct"] = is_correct_citation(
                    question, result["citation"]
                )
                row["expected_clause"] = question["clause"]
        row["seconds"] = round(time.perf_counter() - started, 2)
        rows.append(row)
        print(".", end="", flush=True)
    print()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", help="Ollama model (default: the app's model)")
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--name", help="name of the results file")
    args = parser.parse_args()

    model = None
    if not args.retrieval_only:
        from generator import DEFAULT_MODEL
        model = args.model or DEFAULT_MODEL

    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))["questions"]
    rows = run(questions, model)
    summary = summarize(rows)

    for metric, score in summary.items():
        print(f"{metric:32} {score['passed']:>3} / {score['total']}")
    for row in rows:
        if row.get("answer_correct") is False:
            print(f"\nWRONG {row['id']} {row['question']}")
            print(f"  expected: {row['expected'] or 'a refusal'}")
            print(f"  got:      {row['answer'][:300]}")

    name = args.name or (model or "retrieval-only").replace(":", "-").replace("/", "-")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{name}.json"
    path.write_text(
        json.dumps({"model": model, "summary": summary, "rows": rows},
                   indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
