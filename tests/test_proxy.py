"""Unit tests for the hardened Responses-to-Chat adapter proxy (post Cross-Review)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from llm_eval_audit.config import ProviderConfig, redact_secrets
from llm_eval_audit.proxy import (
    ParsedSSEAccumulator,
    ProxyStore,
    SSEEventParser,
    build_cached_sse_chunks,
    build_chat_completion_response,
    chat_request_to_responses_payload,
    make_cache_key,
    parse_model_and_effort,
    validate_bind_security,
)


def test_parse_model_and_effort_aliases():
    assert parse_model_and_effort("gpt-6.3-astra@medium", None, "low") == ("gpt-6.3-astra", "medium")
    assert parse_model_and_effort("gpt-6.3-astra@high", "low", "medium") == ("gpt-6.3-astra", "low")
    assert parse_model_and_effort("gpt-6.1-sol", None, "low") == ("gpt-6.1-sol", "low")


def test_sse_event_parser_multiline_and_comments():
    parser = SSEEventParser()
    assert parser.feed_line(": keepalive comment\r\n") is None
    assert parser.feed_line('data: {"type": "response.output_text.delta",\r\n') is None
    assert parser.feed_line('data:"delta": "hello"}\r\n') is None
    ev = parser.feed_line("\r\n")
    assert ev is not None
    parsed = json.loads(ev)
    assert parsed["delta"] == "hello"
    # Trailing event flushed at EOF
    assert parser.feed_line('data: {"type":"done"}') is None
    assert json.loads(parser.flush() or "{}")["type"] == "done"


def test_chat_request_translation_with_tools_multimodal_and_system():
    body = {
        "model": "gpt-6.3-astra@medium",
        "messages": [
            {"role": "system", "content": "You are a biomedical assistant."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Inspect this gel blot"},
                    {"type": "image_url", "image_url": {"url": "https://example.org/gel.png"}},
                ],
            },
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "query_uniprot", "arguments": '{"gene":"TP53"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": '{"accession":"P04637"}'},
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "query_uniprot",
                    "description": "Look up protein",
                    "parameters": {"type": "object", "properties": {"gene": {"type": "string"}}},
                },
            }
        ],
        "max_tokens": 10,
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
    }
    payload, req_model = chat_request_to_responses_payload(body, default_effort="low")
    assert req_model == "gpt-6.3-astra@medium"
    assert payload["model"] == "gpt-6.3-astra"
    assert payload["reasoning"] == {"effort": "medium"}
    assert payload["instructions"] == "You are a biomedical assistant."
    assert payload["max_output_tokens"] == 16
    assert payload["stream"] is True
    assert payload["text"] == {"format": {"type": "json_object"}}
    assert payload["tools"][0]["name"] == "query_uniprot"
    # Multimodal content preserved as input_text + input_image
    assert isinstance(payload["input"][0]["content"], list)
    assert payload["input"][0]["content"][1]["type"] == "input_image"
    assert payload["input"][1]["type"] == "function_call"
    assert payload["input"][2]["type"] == "function_call_output"


def test_cache_key_differentiates_stop_seed_and_provider():
    p = {"model": "gpt-6.1-sol", "input": [{"role": "user", "content": "hi"}]}
    k_base = make_cache_key(p, {"model": "gpt-6.1-sol"}, provider_id="https://p1.example/v1")
    k_stop = make_cache_key(p, {"model": "gpt-6.1-sol", "stop": ["END"]}, provider_id="https://p1.example/v1")
    k_seed = make_cache_key(p, {"model": "gpt-6.1-sol", "seed": 7}, provider_id="https://p1.example/v1")
    k_prov = make_cache_key(p, {"model": "gpt-6.1-sol"}, provider_id="https://p2.example/v1")
    assert len({k_base, k_stop, k_seed, k_prov}) == 4


def test_sse_accumulator_and_cached_tool_call_replay():
    acc = ParsedSSEAccumulator()
    acc.feed_event({"type": "response.created", "response": {"id": "resp_tc", "model": "gpt-6.3-astra"}}, 0.1)
    action = acc.feed_event(
        {
            "type": "response.output_item.done",
            "item": {
                "type": "function_call",
                "call_id": "call_abc",
                "name": "query_pubmed",
                "arguments": '{"pmid":"12345"}',
            },
        },
        0.4,
    )
    assert action is not None and action["type"] == "tool_call"
    acc.feed_event(
        {"type": "response.completed", "response": {"id": "resp_tc", "status": "completed", "usage": {"input_tokens": 20, "output_tokens": 10}}},
        0.6,
    )
    assert acc.completed is True
    resp = build_chat_completion_response(acc, "gpt-6.3-astra")
    chunks = build_cached_sse_chunks(resp, "gpt-6.3-astra", include_usage=True)
    # Must replay tool_calls chunk, finish chunk, usage chunk, and [DONE]
    assert any('"tool_calls"' in c and "query_pubmed" in c for c in chunks)
    assert chunks[-1] == "data: [DONE]\n\n"


def test_proxy_store_cache_hit_has_no_fabricated_latency():
    with tempfile.TemporaryDirectory() as td:
        store = ProxyStore(Path(td) / "test.sqlite3")
        store.record_telemetry(
            model="gpt-6.1-sol",
            cache_hit=True,
            stream=False,
            status_code=200,
            retries=0,
            ttft_s=0.5,
            total_s=0.5,
            prompt_tokens=20,
            completion_tokens=11,
            reasoning_tokens=3,
        )
        m = store.summary_metrics()
        assert m["cache_hits"] == 1
        assert m["n_live_ttft"] == 0
        assert m["ttft_p50_s"] is None
        store.close()


def test_bind_security_refuses_unauthenticated_external_bind():
    validate_bind_security("127.0.0.1", None)
    validate_bind_security("0.0.0.0", "secret-proxy-token")
    with pytest.raises(ValueError):
        validate_bind_security("0.0.0.0", None)


def test_secret_redaction_extended():
    cfg = ProviderConfig(base_url="https://relay.example-internal.invalid/v1", api_key="custom+key/with=chars123")
    leaked = (
        f"GET https://user:pass@relay.example-internal.invalid/v1?api_key=abc123456789 "
        f'Authorization: Bearer {cfg.api_key} {{"api_key": "tok_99999999"}}'
    )
    safe = redact_secrets(leaked, cfg)
    assert "custom+key" not in safe
    assert "user:pass" not in safe
    assert "abc123456789" not in safe
    assert "tok_99999999" not in safe
    assert "relay.example-internal.invalid" not in safe
