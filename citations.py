"""
citations.py
Finds the exact lines that prove an answer and checks them.

Small local models are not reliable at naming their own sources, so the
citation does not come from the LLM. After the LLM answers, this file looks
for the lines that support the answer in the text the LLM was given:

1. Every number in the answer ("5%", "14 days", "429,123,258") must be in the
   lines. An answer without numbers must share most of its words with them.
2. If several passages qualify, the cross-encoder picks the closest one.
3. If none qualifies, the answer is marked as not verified.
"""

import re

from chunker import CLAUSE_HEADING, clause_after

WINDOW = 3  # lines per passage; one sentence usually spans 2-3 PDF lines

NUMBER = re.compile(r"\d+(?:[.,:]\d+)*(?: ?%| ?per ?cent| (?:working )?(?:days?|months?|years?|weeks?|hours?))?", re.I)
ROW_CLAUSE = re.compile(r"^[A-Z][^\d]{3,80}? (\d{1,2}\.\d{1,2}(?:\.\d{1,2})*)\b")
STOPWORDS = set(
    "the and for that this with from are was has have shall will must may not any its "
    "which who what when where how contract contractor employer engineer stated".split()
)
WORD_SUPPORT = 0.6

REFUSAL = re.compile(
    r"not (?:\w+ly )?(available|stated|provided|mentioned|specified|found|included)"
    r"|does not (state|mention|specify|provide|contain|include)"
    r"|no (information|mention)",
    re.IGNORECASE,
)


def is_refusal(answer):
    return REFUSAL.search(answer) is not None


def numbers(text):
    found = set()
    for match in NUMBER.findall(" ".join(text.split())):
        value = match.lower().replace(",", "").replace("per cent", "%").replace("percent", "%")
        value = value.replace("working ", "").replace(" ", "")
        found.add(re.sub(r"(day|month|year|week|hour)s$", r"\1", value))
    return found


def words(text):
    return {w for w in re.findall(r"[a-z]{3,}", text.lower()) if w not in STOPWORDS}


def answer_facts(question, answer):
    """What a passage must contain, and the function that extracts it."""
    # Numbers repeated from the question ("Stage 1") prove nothing
    facts = numbers(answer) - numbers(question)
    if facts:
        return facts, numbers
    return words(answer) - words(question) or words(answer), words


def supports(question, answer, passage):
    """True if the passage contains the facts stated in the answer."""
    facts, extract = answer_facts(question, answer)
    if extract is numbers:
        return facts <= numbers(passage)
    return bool(facts) and len(facts & words(passage)) / len(facts) >= WORD_SUPPORT


def passages(text):
    """Overlapping groups of lines, with the position of their first line."""
    lines = text.split("\n")
    for start in range(max(1, len(lines) - WINDOW + 1)):
        yield start, "\n".join(lines[start:start + WINDOW])


def find_clause(source, start, passage, facts, extract):
    """The clause of the first line that states a fact from the answer."""
    lines = passage.split("\n")
    position = next((i for i, line in enumerate(lines) if facts & extract(line)), 0)
    before = source["text"].split("\n")[:start + position + 1]
    clause = clause_after("\n".join(before), source["clause"] or None)
    if clause is None:
        # Outside the clauses, a table row can name its own ("Retention 14.3 5%")
        for line in reversed(lines[:position + 1]):
            row = ROW_CLAUSE.match(line)
            if row:
                return row.group(1)
    return clause


def cite(question, answer, sources, score):
    """
    Parameters:
        sources: list of {"text", "page", "clause"} given to the LLM
        score: function taking [(query, passage), ...] and returning relevance

    Returns:
        {"page", "clause", "quote", "context"}, or None if nothing supports
        the answer (a refusal has nothing to cite)
    """
    if is_refusal(answer):
        return None

    found = [
        (source, start, passage)
        for source in sources
        for start, passage in passages(source["text"])
        if supports(question, answer, passage)
    ]
    if not found:
        return None

    query = f"{question} {answer}"
    scores = score([(query, passage) for _, _, passage in found])
    source, start, passage = found[max(range(len(found)), key=lambda i: scores[i])]
    return {
        "page": source["page"],
        "clause": find_clause(source, start, passage, *answer_facts(question, answer)),
        "quote": passage,
        "context": source["text"],
    }
