"""Exact copy of lm-evaluation-harness gpqa/cot_zeroshot/utils.py with deterministic seed."""

from __future__ import annotations

import hashlib
import random
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import datasets


def preprocess(text):
    if text is None:
        return " "
    text = str(text).strip()
    text = text.replace(" [title]", ". ")
    text = text.replace("  ", " ")
    return text


def process_docs(dataset: "datasets.Dataset") -> "datasets.Dataset":
    def _process_doc(doc):
        choices = [
            preprocess(doc["Incorrect Answer 1"]),
            preprocess(doc["Incorrect Answer 2"]),
            preprocess(doc["Incorrect Answer 3"]),
            preprocess(doc["Correct Answer"]),
        ]
        # Deterministic per-question shuffle so results are 100% reproducible
        seed = int.from_bytes(
            hashlib.sha256(preprocess(doc["Question"]).encode("utf-8")).digest()[:8], "big"
        )
        random.Random(seed).shuffle(choices)
        correct_answer_index = choices.index(preprocess(doc["Correct Answer"]))

        return {
            "Question": preprocess(doc["Question"]),
            "choice1": choices[0],
            "choice2": choices[1],
            "choice3": choices[2],
            "choice4": choices[3],
            "choices": [choices[0], choices[1], choices[2], choices[3]],
            "answer": f"({chr(65 + correct_answer_index)})",
            "answer_letter": chr(65 + correct_answer_index),
            "domain": doc.get("High-level domain", "Unknown"),
        }

    return dataset.map(_process_doc)
