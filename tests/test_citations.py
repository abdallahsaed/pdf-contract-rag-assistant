import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.documents import Document

from chunker import chunk_text, clause_after
from citations import cite, supports

TABLE = {
    "text": "for Completion of the whole Project.\n"
            "Maximum amount of delay damages. 8.7 10% of the final Contract Price.\n"
            "Value Engineering 13.2 The fee shall be 5% of saved cost",
    "page": 8,
    "clause": "",
}
CLAUSE = {
    "text": "extended by the Engineer.\n"
            "8.11 Prolonged Suspension\n"
            "If the suspension has continued for more than 90 days, the\n"
            "Contractor may request permission to proceed.",
    "page": 49,
    "clause": "8.10",
}


def flat_score(pairs):
    return [0.0] * len(pairs)


def test_clause_heading_is_carried_and_reset():
    assert clause_after("8.7 Delay Damages\nIf the Contractor fails") == "8.7"
    assert clause_after("more text", "8.7") == "8.7"
    assert clause_after("Annex I\nContractual Milestones", "20.6") is None
    assert clause_after("& 1.3 Settlement, New Cairo – Egypt") is None


def test_chunks_know_their_clause_across_pages():
    pages = [
        Document(page_content="8.7 Delay Damages\nfirst part", metadata={"page": 48}),
        Document(page_content="rest of the clause", metadata={"page": 49}),
    ]
    assert [c.metadata["clause"] for c in chunk_text(pages)] == ["", "8.7"]


def test_cites_a_table_row_with_its_own_clause():
    citation = cite("What is the maximum amount of delay damages?",
                    "10% of the final Contract Price.", [CLAUSE, TABLE], flat_score)
    assert (citation["page"], citation["clause"]) == (8, "8.7")
    assert "10%" in citation["quote"]


def test_cites_the_clause_that_starts_inside_the_chunk():
    citation = cite("When can the Contractor ask to proceed?", "After 90 days.",
                    [CLAUSE], flat_score)
    assert (citation["page"], citation["clause"]) == (49, "8.11")


def test_value_that_is_not_in_the_text_is_not_cited():
    # Real llama3.2:1b mistake: it read the clause number 8.7 as a percentage
    answer = "The maximum amount of delay damages is 8.7% of the final Contract Price."
    assert cite("What is the maximum amount of delay damages?", answer, [TABLE], flat_score) is None


def test_refusal_is_not_cited():
    answer = "The answer is not available in the provided context."
    assert cite("What is the bonus?", answer, [TABLE], flat_score) is None


def test_answers_without_numbers_need_shared_words():
    row = "Place of Arbitration 20.6 Cairo, Egypt"
    assert supports("Where is the place of arbitration?", "Cairo, Egypt", row)
    assert not supports("Where is the place of arbitration?", "Alexandria", row)


def test_number_split_across_two_lines_is_found():
    row = "remedy any defect within a reasonable time and maximum within 14\ndays, a date may be fixed"
    assert supports("How long to remedy a defect?", "14 days", row)
