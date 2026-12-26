import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from citations import cite, supports

TABLE_ROW = {
    "text": "APPENDIX TO TENDER\n"
            "Maximum amount of delay damages. 8.7 10% of the final Contract Price.",
    "page": 8,
    "clause": "8.7",
    "title": "APPENDIX TO TENDER",
}
CLAUSE = {
    "text": "8.11 Prolonged Suspension\n"
            "If the suspension has continued for more than 90 days, the\n"
            "Contractor may request permission to proceed.",
    "page": 49,
    "clause": "8.11",
    "title": "",
}


def flat_score(pairs):
    return [0.0] * len(pairs)


def test_cites_the_source_that_holds_the_answer():
    citation = cite("What is the maximum amount of delay damages?",
                    "10% of the final Contract Price.", [CLAUSE, TABLE_ROW], flat_score)
    assert (citation["page"], citation["clause"]) == (8, "8.7")

    citation = cite("When can the Contractor ask to proceed?", "After 90 days.",
                    [CLAUSE, TABLE_ROW], flat_score)
    assert (citation["page"], citation["clause"]) == (49, "8.11")


def test_added_title_is_not_quoted():
    citation = cite("What is the maximum amount of delay damages?",
                    "10% of the final Contract Price.", [TABLE_ROW], flat_score)
    assert citation["quote"] == "Maximum amount of delay damages. 8.7 10% of the final Contract Price."


def test_value_that_is_not_in_the_text_is_not_cited():
    # Real llama3.2:1b mistake: it read the clause number 8.7 as a percentage
    answer = "The maximum amount of delay damages is 8.7% of the final Contract Price."
    assert cite("What is the maximum amount of delay damages?", answer, [TABLE_ROW], flat_score) is None


def test_refusal_is_not_cited():
    answer = "The answer is not available in the provided context."
    assert cite("What is the bonus?", answer, [TABLE_ROW], flat_score) is None


def test_answers_without_numbers_need_shared_words():
    row = "Place of Arbitration 20.6 Cairo, Egypt"
    assert supports("Where is the place of arbitration?", "Cairo, Egypt", row)
    assert not supports("Where is the place of arbitration?", "Alexandria", row)


def test_number_split_across_two_lines_is_found():
    row = "remedy any defect within a reasonable time and maximum within 14\ndays, a date may be fixed"
    assert supports("How long to remedy a defect?", "14 days", row)
