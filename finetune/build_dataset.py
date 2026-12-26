"""
finetune/build_dataset.py
Builds the fine-tuning data from CUAD, a public set of 510 contracts with
expert annotations (CC BY 4.0, https://zenodo.org/records/4595826).

    python finetune/build_dataset.py path/to/CUAD_v1.json

Each example is the app's own prompt with three chunks of one contract:

- Answerable: one chunk holds the annotated answer, the other two are the
  most similar chunks that do not.
- Not found: the same questions, with only chunks that do not hold the answer.
  In about half of them, one chunk holds the answer to a different question.

The answer is always a value copied from the contract text, never a computed
one, because the app must be able to cite it.
"""

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from prompt import REFUSAL, build_prompt  # noqa: E402

NUMBER = (
    r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|twelve|fifteen"
    r"|eighteen|twenty|thirty|forty-five|sixty|ninety|one hundred(?: and)? "
    r"(?:twenty|eighty))"
)
DURATION = re.compile(
    rf"(?<![\w,.-])(?:{NUMBER} ?\(\d+\)|{NUMBER})(?: |-)"
    r"(?:(?:calendar|business|working|consecutive) )?(?:day|week|month|year)s?\b",
    re.I,
)
MONEY = re.compile(
    r"(?:US)?\$ ?\d{1,3}(?:,?\d{3})*(?:\.\d+)?(?: (?:million|billion))?(?![\w.,]*[\dA-Z])"
)
DATE = re.compile(
    r"\b(?:January|February|March|April|May|June|July|August|September|October"
    r"|November|December) \d{1,2}, \d{4}\b"
)
LAW = re.compile(
    r"\blaws? of (?:the )?(?:(?:State|Commonwealth|Province|Republic) of )?"
    r"((?:[A-Z][a-z]+)(?: (?:[A-Z][a-z]+))?)"
)
CONSENT = re.compile(r"\bprior written (?:consent|approval)\b", re.I)

# For each CUAD category:
# - value: what to copy as the answer
# - topic: words near a value that make it a possible answer. A "not found"
#   context must have none.
# - before / after: the exact wording next to the value. Stricter than `topic`,
#   it keeps out sentences where the value is about something else.
CATEGORIES = {
    "Governing Law": {
        "value": LAW,
        "topic": r"govern|constru|interpret",
        "before": r"govern|constru|interpret",
        "questions": [
            "What is the governing law of the agreement?",
            "Under which law is this agreement interpreted?",
            "Which jurisdiction's law applies to the agreement?",
        ],
    },
    "Agreement Date": {
        "value": DATE,
        "topic": r"agreement|dated|entered|made",
        "before": r"(?:dated|entered|made|effective|as of)\b[^.]{0,60}$",
        "questions": [
            "What is the date of the agreement?",
            "When was the agreement made?",
            "On what date did the parties enter into the agreement?",
        ],
    },
    "Expiration Date": {
        "value": DURATION,
        "topic": r"\bterm\b|duration|in (?:force|effect)",
        "before": r"(?:\bterm\b|duration|in (?:full )?(?:force|effect)|continue|valid)[^.]{0,60}$",
        "after": r"^(?! prior| before| notice| written|'|’)",
        "questions": [
            "How long is the initial term of the agreement?",
            "For what period does the agreement stay in force?",
            "What is the duration of the agreement?",
        ],
    },
    "Renewal Term": {
        "value": DURATION,
        "topic": r"renew|exten|additional|successive",
        "before": r"(?:renew|exten[ds]|additional|successive|another|further)[^.]{0,60}$",
        "after": r"^(?! prior| before| notice| written|'|’)",
        "questions": [
            "How long is each renewal term?",
            "For how long is the agreement renewed after the initial term?",
            "What is the length of the extension period?",
        ],
    },
    "Notice Period To Terminate Renewal": {
        "value": DURATION,
        "topic": r"notice|notif|writing|renew",
        "before": r"(?:notice|notif|writing|least|than|upon|within)[^.]{0,40}$",
        "after": r"^['’]?s?['’]?[^.]{0,20}(?:prior|before|notice|written|in advance)",
        "questions": [
            "How much notice is needed to stop the automatic renewal?",
            "How far ahead must a party say it does not want to renew?",
            "What is the notice period for non-renewal?",
        ],
    },
    "Termination For Convenience": {
        "value": DURATION,
        "topic": r"terminat",
        "before": r"terminat",
        "after": r"^['’]?s?['’]?[^.]{0,20}(?:prior|before|notice|written|in advance)",
        "questions": [
            "How much notice is required to terminate without cause?",
            "How long in advance must a party announce a termination for convenience?",
            "What notice period applies when a party ends the agreement for any reason?",
        ],
    },
    "Warranty Duration": {
        "value": DURATION,
        "topic": r"warrant|defect",
        "before": r"",
        "after": r"^(?=[^.]{0,60}(?:from|after|following|warrant|of (?:the )?(?:date|deliver|shipment)))",
        "questions": [
            "How long does the warranty last?",
            "What is the warranty period?",
            "For how long are the goods or services under warranty?",
        ],
    },
    "Audit Rights": {
        "value": DURATION,
        "topic": r"audit|inspect|examin|records|books",
        "before": r"",
        "after": r"^['’]?s?['’]?[^.]{0,20}(?:prior|notice|written|in advance)",
        "questions": [
            "How much notice must be given before an audit of the records?",
            "How early must a party announce that it will inspect the books?",
        ],
    },
    "Insurance": {
        "value": MONEY,
        "topic": r"insur|coverage",
        "before": r"insur|coverage",
        "questions": [
            "What amount of insurance cover is required?",
            "How much must the insurance policy cover?",
            "What is the required insurance limit?",
        ],
    },
    "Cap On Liability": {
        "value": MONEY,
        "topic": r"liab|exceed|damages",
        "before": r"(?:exceed|limited to|maximum|excess of|up to)[^.]{0,60}$",
        "questions": [
            "What is the liability cap?",
            "Up to what amount can a party be held liable?",
        ],
    },
    "Minimum Commitment": {
        "value": MONEY,
        "topic": r"minimum|at least|less than|commit|guarant",
        "before": r"(?:minimum|at least|less than|commit)[^.]{0,60}$",
        "questions": [
            "What is the minimum purchase or payment commitment?",
            "How much is the guaranteed minimum?",
        ],
    },
    "Anti-Assignment": {
        "value": CONSENT,
        "topic": r"assign|transfer",
        "before": r"(?:assign|transfer)[^.]*(?:without|unless|except)",
        "questions": [
            "What is needed to assign the agreement to someone else?",
            "What does a party have to obtain before it transfers its rights?",
        ],
    },
}

TOTAL = 1200
MAX_PER_CATEGORY = 120  # answerable ones, so no question type dominates
REFUSAL_SHARE = 0.3
VALIDATION_SHARE = 0.1


def squash(text):
    return " ".join(text.split())


def split_contract(text, chunk_size):
    """Undo the hard line breaks inside paragraphs, then split like the app."""
    text = "\n".join(squash(part) for part in re.split(r"\n\s*\n", text) if part.strip())
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_size * 15 // 100,
        separators=["\n", ". ", " ", ""],
    )
    return splitter.split_text(text)


def value_only(category):
    return CATEGORIES[category]["value"] is DATE


def holds_answer(category, value, spans, chunk):
    """True if the chunk has the whole annotated sentence with this value."""
    text = squash(chunk)
    if value_only(category):
        before = text.partition(value)[0]
        return value in text and bool(re.search(CATEGORIES[category]["before"], before, re.I))
    return any(span in text and find_value(category, span) == value for span in spans)


def find_value(category, span):
    """The one value in an annotated sentence, or None if it is not clear."""
    rules = CATEGORIES[category]
    if len(span) > 600 or "omitted>" in span or "**" in span or "[*" in span:
        return None
    matches = list(rules["value"].finditer(span))
    if len({match.group() for match in matches}) != 1:
        return None
    match = matches[0]
    # CUAD marks only the date itself, so its wording is checked in the chunk
    if value_only(category):
        return match.group()
    if not re.search(rules["before"], span[:match.start()], re.I):
        return None
    if not re.search(rules.get("after", ""), span[match.end():], re.I):
        return None
    return match.group(match.lastindex or 0)


def may_answer(category, text):
    """True if some value in the text could be taken for an answer."""
    rules = CATEGORIES[category]
    text = squash(text)
    return any(
        re.search(rules["topic"], text[max(0, m.start() - 250):m.end() + 250], re.I)
        for m in rules["value"].finditer(text)
    )


def as_answer(category, value):
    if category == "Governing Law":
        return f"The laws of {value}"
    if category == "Anti-Assignment":
        return value[0].upper() + value[1:]
    return value


def examples_of(contract, rng):
    """All the examples that one contract can give."""
    paragraph = contract["paragraphs"][0]
    chunks = split_contract(paragraph["context"], rng.choice([500, 1000, 1000]))
    if len(chunks) < 6:
        return
    index = BM25Okapi([re.findall(r"\w+", chunk.lower()) for chunk in chunks])

    def example(kind, category, question, picked, answer):
        return {
            "prompt": build_prompt("\n\n".join(picked), question),
            "completion": answer,
            "kind": kind, "category": category, "contract": contract["title"],
        }

    gold = {}    # category -> the chunk with its answer
    others = {}  # category -> (question, close chunks that do not answer it)
    for qa in paragraph["qas"]:
        category = qa["id"].rsplit("__", 1)[1]
        if category not in CATEGORIES:
            continue
        question = rng.choice(CATEGORIES[category]["questions"])
        scores = index.get_scores(re.findall(r"\w+", question.lower()))
        ranked = sorted(range(len(chunks)), key=lambda i: -scores[i])
        spans = [squash(answer["text"]) for answer in qa["answers"]]
        close = [
            chunks[i] for i in ranked[:15]
            if not may_answer(category, chunks[i])
            and not any(span[:60] in squash(chunks[i]) for span in spans)
        ]
        if len(close) < 3:
            continue
        others[category] = question, close

        # Several different values would make the answer ambiguous
        values = {value for value in (find_value(category, span) for span in spans) if value}
        if len(values) != 1:
            continue
        value = values.pop()
        for chunk in chunks:
            if holds_answer(category, value, spans, chunk):
                gold[category] = chunk
                picked = close[:2]
                picked.insert(rng.choice([0, 0, 1, 2]), chunk)
                yield example("answerable", category, question, picked, as_answer(category, value))
                break

    for category, (question, close) in others.items():
        picked = close[:3]
        tempting = [
            chunk for other, chunk in gold.items()
            if other != category and chunk not in picked and not may_answer(category, chunk)
        ]
        if tempting and rng.random() < 0.6:
            picked[rng.randrange(3)] = rng.choice(tempting)
        yield example("not_found", category, question, picked, REFUSAL)


def cap(examples, limit, rng):
    """At most `limit` examples of each category."""
    rng.shuffle(examples)
    seen = Counter()
    kept = []
    for example in examples:
        if seen[example["category"]] < limit:
            seen[example["category"]] += 1
            kept.append(example)
    return kept


def build(contracts, total, rng):
    pool = [example for contract in contracts for example in examples_of(contract, rng)]
    answerable = cap([e for e in pool if e["kind"] == "answerable"],
                     int(MAX_PER_CATEGORY * total / TOTAL) + 1, rng)
    answerable = answerable[:int(total * (1 - REFUSAL_SHARE))]
    wanted = round(len(answerable) * REFUSAL_SHARE / (1 - REFUSAL_SHARE))
    not_found = [e for e in pool if e["kind"] == "not_found"]
    not_found = cap(not_found, wanted // len(CATEGORIES) + 1, rng)[:wanted]
    examples = answerable + not_found
    rng.shuffle(examples)
    return examples


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("cuad", help="path to CUAD_v1.json")
    parser.add_argument("--out", default=ROOT / "finetune" / "data", type=Path)
    args = parser.parse_args()

    rng = random.Random(42)
    contracts = json.loads(Path(args.cuad).read_text(encoding="utf-8"))["data"]
    rng.shuffle(contracts)

    # Split by contract, so no validation text was seen in training
    cut = int(len(contracts) * VALIDATION_SHARE)
    splits = {
        "validation": build(contracts[:cut], int(TOTAL * VALIDATION_SHARE), rng),
        "train": build(contracts[cut:], TOTAL, rng),
    }

    args.out.mkdir(parents=True, exist_ok=True)
    for name, examples in splits.items():
        with open(args.out / f"{name}.jsonl", "w", encoding="utf-8") as file:
            for example in examples:
                file.write(json.dumps(example, ensure_ascii=False) + "\n")
        print(name, len(examples), dict(Counter(e["kind"] for e in examples)))
        print("  ", dict(Counter(e["category"] for e in examples if e["kind"] == "answerable")))


if __name__ == "__main__":
    main()
