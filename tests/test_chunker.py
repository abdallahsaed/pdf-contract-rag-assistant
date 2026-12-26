import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.documents import Document

from chunker import chunk_text, mark_row_clause


def chunks(*pages, **options):
    documents = [
        Document(page_content=text, metadata={"page": number})
        for number, text in enumerate(pages, start=1)
    ]
    return [
        (c.metadata["page"], c.metadata["clause"], c.page_content)
        for c in chunk_text(documents, **options)
    ]


def test_each_clause_is_one_chunk():
    assert chunks("8.6 Rate of Progress\nWork faster.\n8.7 Delay Damages\nPay for delay.") == [
        (1, "8.6", "8.6 Rate of Progress\nWork faster."),
        (1, "8.7", "8.7 Delay Damages\nPay for delay."),
    ]


def test_clause_continues_on_the_next_page_with_its_title():
    assert chunks("8.7 Delay Damages\nPay for delay.\n- 40 -", "Up to a maximum.")[1] == (
        2, "8.7", "8.7 Delay Damages\nUp to a maximum.",
    )


def test_each_table_row_is_one_chunk_with_the_section_title():
    page = (
        "SECTION 1.2\nAPPENDIX TO TENDER\nItem Data\n"
        "Percentage of Retention 14.3 5% of the Contract Price.\n"
        "Place of Arbitration 20.6 Cairo,\nEgypt"
    )
    assert chunks(page)[1:] == [
        (1, "14.3", "APPENDIX TO TENDER\nPercentage of Retention 14.3 5% of the Contract Price."),
        (1, "20.6", "APPENDIX TO TENDER\nPlace of Arbitration 20.6 Cairo,\nEgypt"),
    ]


def test_mentioning_an_annex_does_not_end_the_clause():
    page = "8.7 Delay Damages\nAs stated in\nAnnex III: the Contractor pays."
    assert chunks(page) == [(1, "8.7", page)]


def test_a_new_part_ends_the_clause():
    assert chunks("20.6 Expiry of Appointment\nText.", "Annex I\nMilestones\nBlock one is due in May.")[1][1] == ""


def test_long_clause_is_split_and_every_piece_has_the_title():
    page = "8.7 Delay Damages\n" + "\n".join(f"Sentence number {i} here." for i in range(60))
    pieces = chunks(page, chunk_size=400, chunk_overlap=50)
    assert len(pieces) > 2
    assert all(text.startswith("8.7 Delay Damages") and clause == "8.7" for _, clause, text in pieces)


def test_table_of_contents_is_left_out():
    contents = "\n".join(f"8.{i} Some Clause Title" for i in range(1, 10))
    assert chunks(contents) == []


def test_row_clause_number_is_marked_for_the_llm():
    row = "APPENDIX TO TENDER\nPercentage of Retention 14.3 5% of the Contract Price."
    assert mark_row_clause(row, "14.3") == (
        "APPENDIX TO TENDER\nPercentage of Retention (clause 14.3): 5% of the Contract Price."
    )
    clause = "8.7 Delay Damages\nPay for delay."
    assert mark_row_clause(clause, "8.7") == clause
