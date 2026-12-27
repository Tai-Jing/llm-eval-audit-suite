"""Pytest regression suite for DeepEval biomedical faithfulness, hallucination & tool-calling."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from deepeval.metrics import ToolCorrectnessMetric
from deepeval.models import OpenAIModel
from deepeval.test_case import LLMTestCase, ToolCall
from llm_eval_audit.frameworks.pubmedqa_deepeval_runner import TOOL_CALL_SCENARIOS


def test_tool_correctness_metric_offline_deterministic():
    """Verify official DeepEval ToolCorrectnessMetric passes exact match and fails mismatch."""
    dummy_model = OpenAIModel(model="gpt-6.1-sol", api_key="offline-test-key")
    metric = ToolCorrectnessMetric(threshold=0.8, model=dummy_model, async_mode=False)
    tc_pass = LLMTestCase(
        input="Look up human TP53 in UniProt",
        actual_output="",
        tools_called=[ToolCall(name="query_uniprot", input_parameters={"gene_symbol": "TP53", "organism": "Homo sapiens"})],
        expected_tools=[ToolCall(name="query_uniprot", input_parameters={"gene_symbol": "TP53", "organism": "Homo sapiens"})],
    )
    assert metric.measure(tc_pass) == 1.0
    assert metric.is_successful()

    tc_fail = LLMTestCase(
        input="Check drug interaction warfarin + fluconazole",
        actual_output="",
        tools_called=[ToolCall(name="search_pubmed", input_parameters={"query": "warfarin"})],
        expected_tools=[ToolCall(name="check_drug_interaction", input_parameters={"drug_a": "warfarin", "drug_b": "fluconazole"})],
    )
    assert metric.measure(tc_fail) == 0.0
    assert not metric.is_successful()


def test_biomed_tool_scenarios_schema_integrity():
    assert len(TOOL_CALL_SCENARIOS) == 12
    tools = {s["expected_tool"] for s in TOOL_CALL_SCENARIOS}
    assert tools == {"query_uniprot", "search_pubmed", "query_clinical_trials", "check_drug_interaction"}


def test_deepeval_report_thresholds_if_present():
    """Automated regression gate on saved live DeepEval report when available."""
    report_path = Path("runs/pubmedqa_deepeval/deepeval_report.json")
    if not report_path.is_file():
        pytest.skip("Live DeepEval report not yet generated")
    data = json.loads(report_path.read_text(encoding="utf-8"))
    for model, stats in data["models"].items():
        assert stats["n_rag_cases"] >= 10, f"{model}: insufficient RAG cases"
        assert stats["n_tool_cases"] == 12, f"{model}: expected 12 tool cases"
        assert stats["tool_name_exact_pct"] >= 80.0, f"{model}: tool accuracy regression"
        assert stats["faithfulness_mean"] >= 0.65, f"{model}: faithfulness regression"
