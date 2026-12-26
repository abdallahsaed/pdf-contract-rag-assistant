import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evaluation import first_hit, is_correct_answer, is_correct_citation, summarize

QUESTIONS = [
    question
    for name in ("questions.json", "questions_heldout.json")
    for question in json.loads((ROOT / "eval" / name).read_text(encoding="utf-8"))["questions"]
]
RETENTION = next(q for q in QUESTIONS if "retention" in q["question"])
MISSING = next(q for q in QUESTIONS if q["kind"] == "unanswerable")
REFUSAL = "The answer is not available in the provided context."


def test_question_ids_are_unique():
    assert len({q["id"] for q in QUESTIONS}) == len(QUESTIONS)


def test_expected_answers_pass_their_own_check():
    for q in QUESTIONS:
        re.compile(q["evidence"] or "")
        assert is_correct_answer(q, q["answer"] or REFUSAL), q["id"]


def test_wrong_or_refused_answer_fails():
    assert not is_correct_answer(RETENTION, "The retention is 10%.")
    assert not is_correct_answer(RETENTION, "The retention is 15%.")
    assert not is_correct_answer(RETENTION, REFUSAL)


def test_reversed_meaning_fails():
    q = next(q for q in QUESTIONS if "extended" in q["question"])
    assert is_correct_answer(q, "It cannot be extended by more than two years.")
    assert not is_correct_answer(q, "It can be extended by more than two years.")


def test_unanswerable_question_needs_a_refusal():
    assert is_correct_answer(MISSING, REFUSAL)
    assert is_correct_answer(MISSING, "This is not explicitly stated in the context.")
    assert not is_correct_answer(MISSING, "The bonus is 5%.")


def test_citation_needs_both_the_right_page_and_the_right_text():
    text = "Percentage of Retention 14.3 5% of the Contract Price."
    assert is_correct_citation(RETENTION, {"page": 8, "quote": text})
    assert not is_correct_citation(RETENTION, {"page": 7, "quote": text})
    assert not is_correct_citation(RETENTION, {"page": 8, "quote": "Some other clause"})
    assert not is_correct_citation(RETENTION, None)


def test_first_hit_and_summary():
    good = ("Percentage of Retention 14.3\n5% of the Contract Price.", 8)
    assert first_hit(RETENTION, [("other", 8), good]) == 2
    assert first_hit(RETENTION, [("other", 8)]) is None


def test_metrics():
    def row(rank, answer, correct, cited, cited_correct, kind="table"):
        return {
            "kind": kind, "rank": rank, "in_candidates": True, "answer": answer,
            "answer_correct": correct, "expected_clause": "14.3",
            "citation": {"clause": "14.3"} if cited else None,
            "citation_correct": cited_correct,
        }

    metrics = summarize([
        row(1, "5%", True, True, True),
        row(2, "10%", False, True, False),
        row(None, REFUSAL, False, False, False),
        row(4, "7 days", True, True, True),
        {"kind": "unanswerable", "answer": REFUSAL, "answer_correct": True, "citation": None},
    ])
    assert metrics["retrieval_recall@1"]["count"] == "1/4"
    assert metrics["retrieval_recall@3"]["count"] == "2/4"
    assert metrics["retrieval_mrr@5"]["value"] == round((1 + 1 / 2 + 1 / 4) / 4, 3)
    assert metrics["answer_accuracy"]["count"] == "2/4"
    assert metrics["answer_precision"]["count"] == "2/3"
    assert metrics["citation_precision"]["count"] == "2/3"
    assert metrics["citation_recall"]["count"] == "2/4"
    assert metrics["citation_f1"]["value"] == 0.571
    assert metrics["wrong_answer_with_citation"]["count"] == "1"
