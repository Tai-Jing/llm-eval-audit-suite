"""Unit tests for Unified Answer Extractor Harmonizer, negation guards, and audit alignment."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from llm_eval_audit.extractor import (
    attribute_framework_disagreement,
    extract_mcq_answer,
    extract_yes_no_maybe,
    summarize_harmonization,
)
from llm_eval_audit.gpqa_audit import audit_model_across_frameworks


def test_extract_mcq_explicit_patterns():
    assert extract_mcq_answer("A").answer == "A"
    assert extract_mcq_answer("**(C)**").answer == "C"
    assert extract_mcq_answer("We analyze A and B. Therefore, the final answer is \\boxed{\\text{D}}.").answer == "D"
    assert extract_mcq_answer("Option A is wrong, option C is plausible, ANSWER: **B**.").answer == "B"
    assert extract_mcq_answer("Step 1... Step 2... The correct answer is (H).", valid_choices="ABCDEFGHIJ").answer == "H"
    assert extract_mcq_answer("Thus we conclude option C.\n").answer == "C"
    assert extract_mcq_answer("...analysis...\n(D)").answer == "D"


def test_extract_mcq_rejects_negation_and_lowercase_a():
    assert extract_mcq_answer("This is a completely unfinished thought without any choice letter at all").answer is None
    assert extract_mcq_answer("We can prove the answer is not B and cannot be C.").answer is None
    # Negated B followed by affirmed D -> selects D
    assert extract_mcq_answer("The answer is not B. Therefore, the correct answer is D.").answer == "D"


def test_extract_yes_no_maybe_negation_and_ambiguity():
    assert extract_yes_no_maybe("Yes.") == "yes"
    assert extract_yes_no_maybe("Based on the abstract, Final Answer: **maybe**") == "maybe"
    assert extract_yes_no_maybe("The trial showed no significant difference.\nNo") == "no"
    # Ambiguous prose without explicit final answer should NOT falsely match trailing word
    assert extract_yes_no_maybe("It is not yes and could be no or maybe depending on cohort.") is None


def test_disagreement_attribution_and_harmonization():
    item_regex_miss = attribute_framework_disagreement(
        {
            "opencompass": {"native_pred": None, "native_correct": False, "raw_response": "Let's check... Final Answer: \\boxed{B}"},
            "evalscope": {"native_pred": "B", "native_correct": True, "raw_response": "ANSWER: B"},
            "lm_eval": {"native_pred": "B", "native_correct": True, "raw_response": "The answer is (B)."},
        },
        gold_answer="B",
    )
    assert item_regex_miss["cause"] == "regex_extraction_miss"
    assert item_regex_miss["harmonized_correct"]["opencompass"] is True

    item_prompt_diff = attribute_framework_disagreement(
        {
            "opencompass": {"native_pred": "A", "native_correct": False, "raw_response": "ANSWER: A"},
            "evalscope": {"native_pred": "B", "native_correct": True, "raw_response": "ANSWER: B"},
            "lm_eval": {"native_pred": "B", "native_correct": True, "raw_response": "ANSWER: B"},
        },
        gold_answer="B",
    )
    assert item_prompt_diff["cause"] == "prompt_template_sensitivity"

    summary = summarize_harmonization(
        [item_regex_miss, item_prompt_diff],
        frameworks=["opencompass", "evalscope", "lm_eval"],
    )
    assert summary["native_spread_pp"] == 100.0
    assert summary["harmonized_spread_pp"] == 50.0
    assert summary["spread_reduction_pp"] == 50.0


def test_gpqa_audit_fails_closed_on_fingerprint_mismatch():
    with tempfile.TemporaryDirectory() as td:
        mdir = Path(td) / "model_x"
        mdir.mkdir()
        (mdir / "evalscope.jsonl").write_text(
            json.dumps({"qid": 0, "fingerprint": "aaa", "domain": "Physics", "gold": "A", "native_pred": "A", "native_correct": True, "raw_response": "ANSWER: A"}) + "\n"
        )
        (mdir / "openbench.jsonl").write_text(
            json.dumps({"qid": 0, "fingerprint": "bbb", "domain": "Physics", "gold": "A", "native_pred": "A", "native_correct": True, "raw_response": "ANSWER: A"}) + "\n"
        )
        with pytest.raises(ValueError, match="fingerprint verification failed"):
            audit_model_across_frameworks(mdir, ["evalscope", "openbench"])
        # Also fail closed when fingerprint is missing
        (mdir / "openbench.jsonl").write_text(
            json.dumps({"qid": 0, "domain": "Physics", "gold": "A", "native_pred": "A", "native_correct": True, "raw_response": "ANSWER: A"}) + "\n"
        )
        with pytest.raises(ValueError, match="fingerprint verification failed"):
            audit_model_across_frameworks(mdir, ["evalscope", "openbench"])
