"""
chunker.py
Splits a contract into chunks that follow its own structure.

Cutting every N characters mixes the end of one clause with the start of the
next, and packs many table rows into one chunk. Here instead:

- Each clause ("8.7 Delay Damages") is its own chunk. Long ones are split.
- Each table row that names a clause ("Percentage of Retention 14.3 5%") is
  its own chunk.
- A chunk that does not start with its own title gets one as a first line, so
  search and the LLM know where the text comes from.
- Table-of-contents pages are left out: they hold titles, never answers.
"""

import re

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# "8.7 Delay Damages" starts a clause. "SECTION 2" or "Annex I" ends the last one.
CLAUSE_HEADING = re.compile(r"^\\?(\d{1,2}\.\d{1,2}) +([A-Z][^.;:]{2,80})$")
NEW_PART = re.compile(r"^(?:SECTION|Section|ANNEX|Annex) +[\dIVX]+(?:\.\d+)?(?: *[-–].*)?$")
TABLE_ROW = re.compile(r"^[A-Z][^\d]{3,80}? (\d{1,2}\.\d{1,2}(?:\.\d{1,2})*)\b")
PAGE_FOOTER = re.compile(r"^(?:Page \d+ of \d+|- ?\d+ ?-)$")
PAGE_TITLE = re.compile(r"^[A-Z][^\d.:;]{8,60}$")


def mark_row_clause(text, clause):
    """
    "Percentage of Retention 14.3 5%" -> "Percentage of Retention (clause 14.3): 5%"

    Small models read the bare clause number as the value ("14.3%"). This
    version is only for the LLM: citations quote the original text.
    """
    lines = text.split("\n")
    for i, line in enumerate(lines[:2]):  # the row, or the added title then the row
        row = TABLE_ROW.match(line)
        if row and row.group(1) == clause:
            lines[i] = f"{line[:row.start(1)]}(clause {clause}):{line[row.end(1):]}"
            break
    return "\n".join(lines)


def is_table_of_contents(lines):
    headings = sum(bool(CLAUSE_HEADING.match(line)) for line in lines)
    return len(lines) > 5 and headings / len(lines) > 0.5


def split_by_structure(documents):
    """Yields (page metadata, clause, title, lines) for each clause or row."""
    clause, title = "", ""
    title_is_next = False

    for document in documents:
        lines = [line.strip() for line in document.page_content.split("\n")]
        lines = [line for line in lines if line and not PAGE_FOOTER.match(line)]
        if not lines or is_table_of_contents(lines):
            continue

        # Outside the clauses, a page can open with its own title
        if not clause and PAGE_TITLE.match(lines[0]) and " " in lines[0]:
            title = lines[0]

        # `clause` belongs to the section, `row_clause` only to one table row
        part, row_clause = [], ""
        for line in lines:
            heading = CLAUSE_HEADING.match(line)
            row = None if clause or heading else TABLE_ROW.match(line)
            new_part = NEW_PART.match(line)

            if (heading or row or new_part) and part:
                yield document.metadata, row_clause or clause, title, part
                part = []

            if heading:
                clause, title, row_clause = heading.group(1), line.lstrip("\\"), ""
            elif new_part:
                clause, title, row_clause = "", "", ""
            elif row:
                row_clause = row.group(1)
            elif title_is_next:
                title = line
            title_is_next = bool(new_part)
            part.append(line)

        if part:
            yield document.metadata, row_clause or clause, title, part


def chunk_text(documents, chunk_size: int = 1000, chunk_overlap: int = 150):
    """
    Splits a list of documents (coming from the PDF loader) into chunks.

    Parameters:
        documents: list of LangChain Document objects, one per page
        chunk_size: a clause longer than this (in characters) is split
        chunk_overlap: how much the pieces of a long clause overlap

    Returns:
        list of Document objects. Besides the page, the metadata holds:
            - clause: clause number, "" if none
            - title: the title added as a first line, "" if none was added.
              It is not on the page at that spot, so it must not be quoted.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n", ". ", " ", ""],
    )

    chunks = []
    for metadata, clause, title, lines in split_by_structure(documents):
        if lines[-1] in title or NEW_PART.match(lines[-1]):
            continue  # only a title: its text starts on the next page
        for piece in splitter.split_text("\n".join(lines)):
            added = "" if title in piece else title
            chunks.append(Document(
                page_content=f"{added}\n{piece}" if added else piece,
                metadata={**metadata, "clause": clause, "title": added},
            ))
    return chunks


if __name__ == "__main__":
    from loader import load_pdf

    docs = load_pdf("data/Contract RI8 (BP#03) - ABEC.pdf")
    chunks = chunk_text(docs)

    print(f"Number of pages: {len(docs)}")
    print(f"Number of chunks: {len(chunks)}")
    for chunk in chunks[20:23]:
        print(f"\n--- Page {chunk.metadata['page']}, clause {chunk.metadata['clause'] or '-'} ---")
        print(chunk.page_content)
