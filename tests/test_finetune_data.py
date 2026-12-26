import json
import re
from pathlib import Path

from prompt import REFUSAL, build_prompt

ROOT = Path(__file__).resolve().parent.parent


def load(name):
    with open(ROOT / "finetune" / "data" / f"{name}.jsonl", encoding="utf-8") as file:
        return [json.loads(line) for line in file]


TRAIN, VALIDATION = load("train"), load("validation")


def parts(example):
    context, question = example["prompt"].split("Context:\n", 1)[1].rsplit("\n\nQuestion:\n", 1)
    return context, question.removesuffix("\n\nDirect answer:")


def test_prompt_is_the_one_the_app_sends():
    for example in TRAIN + VALIDATION:
        assert build_prompt(*parts(example)) == example["prompt"]


def test_every_answer_is_in_its_context():
    for example in TRAIN + VALIDATION:
        answer = example["completion"]
        if example["kind"] == "not_found":
            assert answer == REFUSAL
        else:
            value = answer.removeprefix("The laws of ").lower()
            assert value in " ".join(parts(example)[0].split()).lower()


def test_no_contract_is_in_both_sets():
    assert not {e["contract"] for e in TRAIN} & {e["contract"] for e in VALIDATION}


def test_evaluation_questions_are_not_in_the_data():
    def words(text):
        return " ".join(re.findall(r"\w+", text.lower()))

    asked = {words(parts(example)[1]) for example in TRAIN + VALIDATION}
    for name in ("questions.json", "questions_heldout.json"):
        questions = json.loads((ROOT / "eval" / name).read_text(encoding="utf-8"))
        questions = questions if isinstance(questions, list) else questions["questions"]
        assert not asked & {words(q["question"]) for q in questions}
