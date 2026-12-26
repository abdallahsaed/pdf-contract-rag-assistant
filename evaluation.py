"""
evaluation.py
Scores the full pipeline (retrieval, answer, citation) on eval/questions.json.

    python evaluation.py                       # default Ollama model
    python evaluation.py --model qwen3:4b      # compare another model
    python evaluation.py --retrieval-only      # no Ollama needed
    python evaluation.py --heldout             # questions never used for tuning
    python evaluation.py --rescore             # recompute saved results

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
HELDOUT_PATH = Path("eval/questions_heldout.json")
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


def ratio(values):
    values = list(values)
    passed = sum(values)
    return {
        "value": round(passed / len(values), 3) if values else None,
        "count": f"{passed}/{len(values)}",
    }


def summarize(rows):
    """Standard metrics. Each one is defined in docs/evaluation.md."""
    answerable = [r for r in rows if r["kind"] != "unanswerable"]
    unanswerable = [r for r in rows if r["kind"] == "unanswerable"]
    ranks = [r["rank"] for r in answerable]

    summary = {
        "retrieval_recall@1": ratio(r == 1 for r in ranks),
        "retrieval_recall@3": ratio(r is not None and r <= CONTEXT_SIZE for r in ranks),
        "retrieval_recall@5": ratio(r is not None for r in ranks),
        "retrieval_recall_before_reranking": ratio(r["in_candidates"] for r in answerable),
        "retrieval_mrr@5": {"value": round(sum(1 / r for r in ranks if r) / len(ranks), 3)},
    }
    if "answer" not in rows[0]:
        return summary

    answered = [r for r in rows if not is_refusal(r["answer"])]
    cited = [r for r in rows if r["citation"]]
    right_citations = sum(r["citation_correct"] for r in answerable)
    summary.update({
        "answer_accuracy": ratio(r["answer_correct"] for r in answerable),
        "answer_precision": ratio(r["answer_correct"] for r in answered),
        "citation_precision": ratio(r.get("citation_correct", False) for r in cited),
        "citation_recall": ratio(r["citation_correct"] for r in answerable),
        "citation_f1": {
            "value": round(2 * right_citations / (len(cited) + len(answerable)), 3)
        },
        "answer_and_citation_correct": ratio(
            r["answer_correct"] and r["citation_correct"] for r in answerable
        ),
        "clause_accuracy": ratio(
            r["citation"]["clause"] == r["expected_clause"]
            for r in answerable if r["citation_correct"] and r["expected_clause"]
        ),
        "refusal_accuracy": ratio(r["answer_correct"] for r in unanswerable),
        "wrong_answer_with_citation": {
            "count": str(sum(not r["answer_correct"] and bool(r["citation"]) for r in rows))
        },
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


def print_summary(summary):
    for metric, score in summary.items():
        value = "" if score.get("value") is None else f"{score['value']:.3f}"
        print(f"{metric:36} {value:>6}  {score.get('count', '')}")


def load_questions(path):
    return json.loads(path.read_text(encoding="utf-8"))["questions"]


def rescore():
    """Recompute the metrics of saved results without running any model."""
    by_id = {q["id"]: q for path in (QUESTIONS_PATH, HELDOUT_PATH) for q in load_questions(path)}
    for path in sorted(RESULTS_DIR.glob("*.json")):
        saved = json.loads(path.read_text(encoding="utf-8"))
        for row in saved["rows"]:
            if "answer" in row:
                row["answer_correct"] = is_correct_answer(by_id[row["id"]], row["answer"])
        saved["summary"] = summarize(saved["rows"])
        path.write_text(json.dumps(saved, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\n{path.name}")
        print_summary(saved["summary"])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", help="Ollama model (default: the app's model)")
    parser.add_argument("--heldout", action="store_true",
                        help="use the held-out questions")
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--rescore", action="store_true",
                        help="recompute metrics of saved results, no models needed")
    parser.add_argument("--name", help="name of the results file")
    args = parser.parse_args()

    if args.rescore:
        rescore()
        return
    questions = load_questions(HELDOUT_PATH if args.heldout else QUESTIONS_PATH)

    model = None
    if not args.retrieval_only:
        from generator import DEFAULT_MODEL
        model = args.model or DEFAULT_MODEL

    rows = run(questions, model)
    summary = summarize(rows)

    print_summary(summary)
    for row in rows:
        if row.get("answer_correct") is False:
            print(f"\nWRONG {row['id']} {row['question']}")
            print(f"  expected: {row['expected'] or 'a refusal'}")
            print(f"  got:      {row['answer'][:300]}")

    name = args.name or (model or "retrieval-only").replace(":", "-").replace("/", "-")
    if args.heldout and not args.name:
        name = f"heldout-{name}"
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
