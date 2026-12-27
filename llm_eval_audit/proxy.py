"""Transparent OpenAI Chat Completions <-> Streaming Responses API Adapter Proxy.

Hardened after GPT-6.2-Astra Cross-Review (CR-01..CR-06, CR-15, CR-16):
- Versioned cache key envelope covering translated payload, provider identity, and all
  output-affecting Chat Completions parameters (stop, n, seed, penalties, logprobs).
- RFC-compliant multiline SSEEventParser handling CRLF, optional colons/spaces, comments,
  and multi-line `data:` concatenation.
- Bounded exponential-backoff retries BEFORE committing streaming HTTP responses, plus
  never caching incomplete streams.
- Thread-safe SQLite WAL store guarded by `threading.Lock` and `busy_timeout=30000`.
- Full cached SSE replay of both text content AND `tool_calls` chunks.
- Loopback-by-default security guard refusing non-loopback binds without explicit Bearer auth.
- Multimodal (`image_url` -> `input_image`) and multi-prompt `/v1/completions` translation.
- Clean separation of live vs cache-hit telemetry (`ttft_s=None`, `total_s=0.0` on cache hits).
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import hmac
import json
import os
import random
import sqlite3
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

import httpx
import uvicorn
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from llm_eval_audit.config import ProviderConfig, load_provider_config, redact_secrets

CACHE_SCHEMA_VERSION = "v2"
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


class SSEEventParser:
    """RFC 8895 compliant Server-Sent Events line-to-event frame parser.

    Buffers multiline `data:` lines until a blank event separator, handles CRLF,
    ignores comment lines starting with `:`, and flushes any trailing buffered event.
    """

    def __init__(self) -> None:
        self._data_lines: List[str] = []

    def feed_line(self, raw_line: str) -> Optional[str]:
        line = raw_line.rstrip("\r\n")
        if line == "":
            return self.flush()
        if line.startswith(":"):
            return None
        if line.startswith("data:"):
            val = line[5:]
            if val.startswith(" "):
                val = val[1:]
            self._data_lines.append(val)
        return None

    def flush(self) -> Optional[str]:
        if not self._data_lines:
            return None
        payload = "\n".join(self._data_lines)
        self._data_lines.clear()
        return payload


@dataclass
class ParsedSSEAccumulator:
    """Reassembles an upstream Responses API SSE stream into a structured result."""

    response_id: str = ""
    model: str = ""
    text_parts: List[str] = field(default_factory=list)
    reasoning_parts: List[str] = field(default_factory=list)
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    usage: Dict[str, Any] = field(default_factory=dict)
    finish_reason: str = "stop"
    ttft_s: Optional[float] = None
    first_event_s: Optional[float] = None
    completed: bool = False
    error_message: Optional[str] = None
    _seen_tool_call_ids: set = field(default_factory=set, repr=False)

    def feed_event(self, ev: Dict[str, Any], elapsed_s: float) -> Optional[Dict[str, Any]]:
        """Process one parsed JSON SSE event; optionally return a chat delta payload."""
        if self.first_event_s is None:
            self.first_event_s = elapsed_s

        etype = ev.get("type", "")
        if etype == "response.created":
            resp = ev.get("response", {})
            self.response_id = resp.get("id", self.response_id)
            self.model = resp.get("model", self.model)
            return None

        if etype == "response.output_text.delta":
            delta = ev.get("delta", "")
            if delta:
                if self.ttft_s is None:
                    self.ttft_s = elapsed_s
                self.text_parts.append(delta)
                return {"type": "text_delta", "content": delta}
            return None

        if etype in ("response.reasoning_summary_text.delta", "response.reasoning.delta"):
            delta = ev.get("delta", "")
            if delta:
                self.reasoning_parts.append(delta)
            return None

        if etype == "response.function_call_arguments.delta":
            if self.ttft_s is None:
                self.ttft_s = elapsed_s
            return None

        if etype == "response.output_item.done":
            item = ev.get("item", {})
            if item.get("type") == "function_call":
                call_id = item.get("call_id") or item.get("id") or f"call_{uuid.uuid4().hex[:12]}"
                if call_id not in self._seen_tool_call_ids:
                    self._seen_tool_call_ids.add(call_id)
                    tc = {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": item.get("name", ""),
                            "arguments": item.get("arguments", "{}"),
                        },
                    }
                    self.tool_calls.append(tc)
                    self.finish_reason = "tool_calls"
                    if self.ttft_s is None:
                        self.ttft_s = elapsed_s
                    return {"type": "tool_call", "tool_call": tc, "index": len(self.tool_calls) - 1}
            return None

        if etype == "response.completed":
            self.completed = True
            resp = ev.get("response", {})
            self.response_id = resp.get("id", self.response_id)
            self.model = resp.get("model", self.model)
            if isinstance(resp.get("usage"), dict):
                self.usage = resp["usage"]
            status = resp.get("status", "completed")
            incomplete = resp.get("incomplete_details") or {}
            if status == "incomplete" and incomplete.get("reason") == "max_output_tokens":
                self.finish_reason = "length"
            elif self.tool_calls:
                self.finish_reason = "tool_calls"
            if not self.text_parts and isinstance(resp.get("output"), list):
                for item in resp["output"]:
                    if item.get("type") == "message":
                        for c in item.get("content", []):
                            if c.get("type") in ("output_text", "text") and c.get("text"):
                                self.text_parts.append(c["text"])
                    elif item.get("type") == "function_call":
                        call_id = item.get("call_id") or item.get("id") or f"call_{uuid.uuid4().hex[:12]}"
                        if call_id not in self._seen_tool_call_ids:
                            self._seen_tool_call_ids.add(call_id)
                            self.tool_calls.append(
                                {
                                    "id": call_id,
                                    "type": "function",
                                    "function": {
                                        "name": item.get("name", ""),
                                        "arguments": item.get("arguments", "{}"),
                                    },
                                }
                            )
                            self.finish_reason = "tool_calls"
            return None

        if etype in ("response.failed", "error"):
            err = ev.get("error") or ev.get("response", {}).get("error") or ev
            self.error_message = str(err)
            return None

        return None

    @property
    def full_text(self) -> str:
        return "".join(self.text_parts)

    def to_chat_usage(self) -> Dict[str, Any]:
        inp = int(self.usage.get("input_tokens", 0) or 0)
        out = int(self.usage.get("output_tokens", 0) or 0)
        tot = int(self.usage.get("total_tokens", inp + out) or (inp + out))
        details = self.usage.get("output_tokens_details") or {}
        reasoning_toks = int(details.get("reasoning_tokens", 0) or 0)
        return {
            "prompt_tokens": inp,
            "completion_tokens": out,
            "total_tokens": tot,
            "completion_tokens_details": {"reasoning_tokens": reasoning_toks},
        }


def parse_model_and_effort(
    model_spec: str,
    request_reasoning_effort: Optional[str],
    default_effort: str,
) -> Tuple[str, str]:
    """Support optional `model@effort` aliases (e.g., `gpt-6.3-astra@medium`)."""
    effort = request_reasoning_effort or default_effort
    model = model_spec.strip()
    if "@" in model:
        base, suffix = model.rsplit("@", 1)
        if suffix in ("minimal", "low", "medium", "high"):
            model = base
            if not request_reasoning_effort:
                effort = suffix
    return model, effort


def _translate_content_parts(content: Any) -> Any:
    """Preserve text and multimodal image_url parts when translating to Responses API."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        has_multimodal = any(
            isinstance(item, dict) and item.get("type") not in ("text", "input_text", "output_text")
            for item in content
        )
        if not has_multimodal:
            parts: List[str] = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict) and "text" in item:
                    parts.append(str(item["text"]))
            return "\n".join(parts)

        translated: List[Dict[str, Any]] = []
        for item in content:
            if isinstance(item, str):
                translated.append({"type": "input_text", "text": item})
            elif isinstance(item, dict):
                itype = item.get("type")
                if itype in ("text", "input_text", "output_text"):
                    translated.append({"type": "input_text", "text": str(item.get("text", ""))})
                elif itype == "image_url":
                    img = item.get("image_url")
                    url = img.get("url") if isinstance(img, dict) else str(img or "")
                    translated.append({"type": "input_image", "image_url": url})
                else:
                    translated.append(item)
        return translated
    return str(content)


def _flatten_text_only(content: Any) -> str:
    res = _translate_content_parts(content)
    if isinstance(res, str):
        return res
    return "\n".join(str(p.get("text", "")) for p in res if isinstance(p, dict) and "text" in p)


def chat_request_to_responses_payload(
    body: Dict[str, Any],
    default_effort: str = "low",
) -> Tuple[Dict[str, Any], str]:
    """Convert an OpenAI Chat Completions JSON body to a Responses API payload."""
    raw_model = str(body.get("model", "gpt-6.1-sol"))
    req_effort = body.get("reasoning_effort")
    if isinstance(body.get("reasoning"), dict) and not req_effort:
        req_effort = body["reasoning"].get("effort")
    model, effort = parse_model_and_effort(raw_model, req_effort, default_effort)

    messages = body.get("messages", [])
    instructions_parts: List[str] = []
    input_items: List[Dict[str, Any]] = []

    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content")
        if role in ("system", "developer"):
            text = _flatten_text_only(content)
            if text:
                instructions_parts.append(text)
            continue

        if role == "tool":
            call_id = msg.get("tool_call_id") or f"call_{uuid.uuid4().hex[:8]}"
            input_items.append(
                {
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": _flatten_text_only(content),
                }
            )
            continue

        if role == "assistant":
            text = _flatten_text_only(content)
            if text:
                input_items.append({"role": "assistant", "content": text})
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function", {})
                input_items.append(
                    {
                        "type": "function_call",
                        "call_id": tc.get("id") or f"call_{uuid.uuid4().hex[:8]}",
                        "name": fn.get("name", ""),
                        "arguments": fn.get("arguments", "{}"),
                    }
                )
            continue

        input_items.append({"role": "user", "content": _translate_content_parts(content)})

    if not input_items:
        input_items.append({"role": "user", "content": ""})

    payload: Dict[str, Any] = {
        "model": model,
        "input": input_items,
        "stream": True,
    }
    if instructions_parts:
        payload["instructions"] = "\n\n".join(instructions_parts)

    if effort:
        payload["reasoning"] = {"effort": effort}

    max_tok = body.get("max_completion_tokens") or body.get("max_tokens")
    if max_tok is not None:
        payload["max_output_tokens"] = max(16, int(max_tok))

    if body.get("temperature") is not None:
        payload["temperature"] = float(body["temperature"])
    if body.get("top_p") is not None:
        payload["top_p"] = float(body["top_p"])

    if body.get("tools"):
        resp_tools = []
        for t in body["tools"]:
            if t.get("type") == "function" and isinstance(t.get("function"), dict):
                fn = t["function"]
                resp_tools.append(
                    {
                        "type": "function",
                        "name": fn.get("name", ""),
                        "description": fn.get("description", ""),
                        "parameters": fn.get("parameters", {"type": "object", "properties": {}}),
                    }
                )
            else:
                resp_tools.append(t)
        payload["tools"] = resp_tools
        if body.get("tool_choice") is not None:
            tc = body["tool_choice"]
            if isinstance(tc, dict) and tc.get("type") == "function" and "function" in tc:
                payload["tool_choice"] = {"type": "function", "name": tc["function"]["name"]}
            else:
                payload["tool_choice"] = tc

    rf = body.get("response_format")
    if isinstance(rf, dict):
        rtype = rf.get("type")
        if rtype == "json_object":
            payload["text"] = {"format": {"type": "json_object"}}
        elif rtype == "json_schema" and isinstance(rf.get("json_schema"), dict):
            js = rf["json_schema"]
            payload["text"] = {
                "format": {
                    "type": "json_schema",
                    "name": js.get("name", "structured_output"),
                    "schema": js.get("schema", {}),
                    "strict": bool(js.get("strict", False)),
                }
            }

    return payload, raw_model


def build_chat_completion_response(
    acc: ParsedSSEAccumulator,
    requested_model: str,
    created_ts: Optional[int] = None,
) -> Dict[str, Any]:
    """Build a standard OpenAI `/v1/chat/completions` JSON response object."""
    msg: Dict[str, Any] = {
        "role": "assistant",
        "content": acc.full_text if (acc.full_text or not acc.tool_calls) else None,
    }
    if acc.tool_calls:
        msg["tool_calls"] = acc.tool_calls

    return {
        "id": acc.response_id or f"chatcmpl-{uuid.uuid4().hex[:16]}",
        "object": "chat.completion",
        "created": created_ts or int(time.time()),
        "model": requested_model,
        "choices": [
            {
                "index": 0,
                "message": msg,
                "finish_reason": acc.finish_reason,
            }
        ],
        "usage": acc.to_chat_usage(),
    }


def make_cache_key(
    payload: Dict[str, Any],
    original_body: Optional[Dict[str, Any]] = None,
    provider_id: str = "default",
) -> str:
    """Versioned SHA-256 cache key covering translated payload + output-affecting request params."""
    extra_semantics: Dict[str, Any] = {}
    if original_body:
        for field_name in (
            "stop",
            "n",
            "seed",
            "presence_penalty",
            "frequency_penalty",
            "logprobs",
            "top_logprobs",
            "user",
        ):
            if field_name in original_body and original_body[field_name] is not None:
                extra_semantics[field_name] = original_body[field_name]

    envelope = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "provider_hash": hashlib.sha256(provider_id.encode("utf-8")).hexdigest()[:16],
        "payload": payload,
        "extra_semantics": extra_semantics,
    }
    canonical = json.dumps(envelope, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_cached_sse_chunks(
    cached: Dict[str, Any],
    requested_model: str,
    include_usage: bool = False,
) -> List[str]:
    """Replay cached chat completion (including both text content and tool_calls) as SSE lines."""
    choice = cached["choices"][0]
    msg = choice["message"]
    cid = cached["id"]
    ts = cached["created"]
    usage = cached.get("usage", {})
    out: List[str] = []
    sent_role = False

    if msg.get("content"):
        delta: Dict[str, Any] = {"role": "assistant", "content": msg["content"]}
        sent_role = True
        chunk = {
            "id": cid,
            "object": "chat.completion.chunk",
            "created": ts,
            "model": requested_model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
        }
        out.append(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n")

    for idx, tc in enumerate(msg.get("tool_calls") or []):
        delta_tc: Dict[str, Any] = {
            "tool_calls": [
                {
                    "index": idx,
                    "id": tc["id"],
                    "type": tc.get("type", "function"),
                    "function": tc["function"],
                }
            ]
        }
        if not sent_role:
            delta_tc["role"] = "assistant"
            sent_role = True
        chunk = {
            "id": cid,
            "object": "chat.completion.chunk",
            "created": ts,
            "model": requested_model,
            "choices": [{"index": 0, "delta": delta_tc, "finish_reason": None}],
        }
        out.append(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n")

    end_chunk = {
        "id": cid,
        "object": "chat.completion.chunk",
        "created": ts,
        "model": requested_model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": choice.get("finish_reason", "stop")}],
    }
    out.append(f"data: {json.dumps(end_chunk, ensure_ascii=False)}\n\n")

    if include_usage:
        usage_chunk = {
            "id": cid,
            "object": "chat.completion.chunk",
            "created": ts,
            "model": requested_model,
            "choices": [],
            "usage": usage,
        }
        out.append(f"data: {json.dumps(usage_chunk, ensure_ascii=False)}\n\n")

    out.append("data: [DONE]\n\n")
    return out


class ProxyStore:
    """Thread-safe SQLite WAL cache and telemetry store guarded by a lock."""

    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(db_path), timeout=30.0, check_same_thread=False)
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA busy_timeout=30000;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS response_cache (
                    cache_key TEXT PRIMARY KEY,
                    model TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    response_json TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS telemetry (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    model TEXT NOT NULL,
                    cache_hit INTEGER NOT NULL,
                    stream INTEGER NOT NULL,
                    status_code INTEGER NOT NULL,
                    retries INTEGER NOT NULL,
                    ttft_s REAL,
                    total_s REAL NOT NULL,
                    tpot_s REAL,
                    prompt_tokens INTEGER NOT NULL,
                    completion_tokens INTEGER NOT NULL,
                    reasoning_tokens INTEGER NOT NULL
                )
                """
            )
            self._conn.commit()

    def get_cached(self, key: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            cur = self._conn.execute(
                "SELECT response_json FROM response_cache WHERE cache_key = ?", (key,)
            )
            row = cur.fetchone()
        if not row:
            return None
        return json.loads(row[0])

    def set_cached(self, key: str, model: str, resp: Dict[str, Any]) -> None:
        encoded = json.dumps(resp, ensure_ascii=False)
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO response_cache (cache_key, model, created_at, response_json) VALUES (?, ?, ?, ?)",
                (key, model, time.time(), encoded),
            )
            self._conn.commit()

    def record_telemetry(
        self,
        *,
        model: str,
        cache_hit: bool,
        stream: bool,
        status_code: int,
        retries: int,
        ttft_s: Optional[float],
        total_s: float,
        prompt_tokens: int,
        completion_tokens: int,
        reasoning_tokens: int,
    ) -> None:
        tpot_s: Optional[float] = None
        if (not cache_hit) and ttft_s is not None and completion_tokens > 1 and total_s > ttft_s:
            tpot_s = (total_s - ttft_s) / (completion_tokens - 1)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO telemetry (
                    ts, model, cache_hit, stream, status_code, retries,
                    ttft_s, total_s, tpot_s, prompt_tokens, completion_tokens, reasoning_tokens
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    time.time(),
                    model,
                    1 if cache_hit else 0,
                    1 if stream else 0,
                    status_code,
                    retries,
                    None if cache_hit else ttft_s,
                    0.0 if cache_hit else total_s,
                    tpot_s,
                    prompt_tokens,
                    completion_tokens,
                    reasoning_tokens,
                ),
            )
            self._conn.commit()

    def summary_metrics(self) -> Dict[str, Any]:
        with self._lock:
            cur = self._conn.execute(
                """
                SELECT
                    COUNT(*),
                    SUM(cache_hit),
                    SUM(CASE WHEN status_code >= 400 THEN 1 ELSE 0 END),
                    SUM(retries),
                    SUM(prompt_tokens),
                    SUM(completion_tokens),
                    SUM(reasoning_tokens)
                FROM telemetry
                """
            )
            total, hits, failures, retries, ptok, ctok, rtok = cur.fetchone()
            cur2 = self._conn.execute(
                "SELECT ttft_s, tpot_s, total_s FROM telemetry WHERE cache_hit = 0 AND status_code = 200"
            )
            rows = cur2.fetchall()

        ttfts = sorted(r[0] for r in rows if r[0] is not None)
        tpots = sorted(r[1] for r in rows if r[1] is not None)
        totals = sorted(r[2] for r in rows if r[2] is not None)

        def pct(vals: List[float], p: float) -> Optional[float]:
            if not vals:
                return None
            idx = min(len(vals) - 1, max(0, int(round((p / 100.0) * (len(vals) - 1)))))
            return round(vals[idx], 4)

        return {
            "total_requests": int(total or 0),
            "cache_hits": int(hits or 0),
            "live_requests": int((total or 0) - (hits or 0)),
            "failed_requests": int(failures or 0),
            "total_retries": int(retries or 0),
            "prompt_tokens": int(ptok or 0),
            "completion_tokens": int(ctok or 0),
            "reasoning_tokens": int(rtok or 0),
            "n_live_ttft": len(ttfts),
            "n_live_tpot": len(tpots),
            "ttft_p50_s": pct(ttfts, 50),
            "ttft_p95_s": pct(ttfts, 95),
            "tpot_p50_s": pct(tpots, 50),
            "tpot_p95_s": pct(tpots, 95),
            "latency_p50_s": pct(totals, 50),
            "latency_p95_s": pct(totals, 95),
        }

    def close(self) -> None:
        with self._lock:
            self._conn.close()


def validate_bind_security(host: str, proxy_auth_token: Optional[str]) -> None:
    """Refuse binding to non-loopback interfaces unless downstream Bearer auth is configured."""
    if host not in LOOPBACK_HOSTS and not proxy_auth_token:
        raise ValueError(
            f"Refusing to bind unauthenticated proxy to non-loopback host {host!r}. "
            "Set --proxy-auth-token or LLM_EVAL_PROXY_AUTH_TOKEN to bind externally."
        )


def create_app(
    config: Optional[ProviderConfig] = None,
    cache_db: str = ".eval_cache/proxy_cache.sqlite3",
    max_concurrency: int = 16,
    max_retries: int = 5,
    timeout_s: float = 180.0,
    proxy_auth_token: Optional[str] = None,
) -> FastAPI:
    """Create the FastAPI transparent adapter proxy application."""
    cfg = config or load_provider_config()
    store = ProxyStore(Path(cache_db))
    sem = asyncio.Semaphore(max_concurrency)
    state: Dict[str, Any] = {}

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        limits = httpx.Limits(
            max_connections=max_concurrency * 2,
            max_keepalive_connections=max_concurrency,
        )
        client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_s, connect=20.0),
            limits=limits,
            headers={
                "Authorization": f"Bearer {cfg.api_key}",
                "Content-Type": "application/json",
                "User-Agent": "llm-eval-audit-proxy/0.2",
            },
        )
        state["client"] = client
        try:
            yield
        finally:
            await client.aclose()
            store.close()

    app = FastAPI(title="LLM Eval Audit Responses-to-Chat Proxy", lifespan=lifespan)

    def _check_auth(authorization: Optional[str]) -> None:
        if not proxy_auth_token:
            return
        expected = f"Bearer {proxy_auth_token}"
        if not authorization or not hmac.compare_digest(authorization.strip(), expected):
            raise HTTPException(status_code=401, detail="Invalid or missing proxy Authorization token.")

    async def _call_upstream_nonstream(
        payload: Dict[str, Any], requested_model: str
    ) -> Tuple[Dict[str, Any], ParsedSSEAccumulator, float, int]:
        client: httpx.AsyncClient = state["client"]
        url = f"{cfg.base_url}/responses"
        retries = 0
        last_err = "unknown error"

        for attempt in range(max_retries + 1):
            t0 = time.perf_counter()
            acc = ParsedSSEAccumulator(model=payload["model"])
            parser = SSEEventParser()
            try:
                async with sem:
                    async with client.stream(
                        "POST",
                        url,
                        json=payload,
                        headers={"Accept": "text/event-stream"},
                    ) as resp:
                        if resp.status_code == 400:
                            err_text = (await resp.aread()).decode("utf-8", errors="replace")
                            if (
                                ("temperature" in err_text or "top_p" in err_text)
                                and ("temperature" in payload or "top_p" in payload)
                            ):
                                payload = {
                                    k: v
                                    for k, v in payload.items()
                                    if k not in ("temperature", "top_p")
                                }
                                retries += 1
                                continue
                            store.record_telemetry(
                                model=payload["model"],
                                cache_hit=False,
                                stream=False,
                                status_code=400,
                                retries=retries,
                                ttft_s=None,
                                total_s=time.perf_counter() - t0,
                                prompt_tokens=0,
                                completion_tokens=0,
                                reasoning_tokens=0,
                            )
                            raise HTTPException(
                                status_code=400,
                                detail=redact_secrets(err_text[:500], cfg),
                            )
                        if resp.status_code in (429, 500, 502, 503, 504):
                            err_text = (await resp.aread()).decode("utf-8", errors="replace")
                            last_err = f"HTTP {resp.status_code}: {redact_secrets(err_text[:300], cfg)}"
                            raise RuntimeError(last_err)
                        if resp.status_code >= 400:
                            err_text = (await resp.aread()).decode("utf-8", errors="replace")
                            raise HTTPException(
                                status_code=resp.status_code,
                                detail=redact_secrets(err_text[:500], cfg),
                            )

                        async for line in resp.aiter_lines():
                            raw_event = parser.feed_line(line)
                            if raw_event is None:
                                continue
                            if raw_event == "[DONE]":
                                break
                            ev = json.loads(raw_event)
                            acc.feed_event(ev, time.perf_counter() - t0)

                        tail = parser.flush()
                        if tail and tail != "[DONE]":
                            acc.feed_event(json.loads(tail), time.perf_counter() - t0)

                if acc.error_message:
                    last_err = redact_secrets(acc.error_message[:300], cfg)
                    raise RuntimeError(last_err)
                if not acc.completed and not acc.full_text and not acc.tool_calls:
                    raise RuntimeError("Upstream stream terminated without response.completed event.")

                total_s = time.perf_counter() - t0
                chat_resp = build_chat_completion_response(acc, requested_model)
                return chat_resp, acc, total_s, retries

            except HTTPException:
                raise
            except Exception as exc:
                last_err = redact_secrets(f"{type(exc).__name__}: {exc}", cfg)
                if attempt >= max_retries:
                    break
                retries += 1
                backoff = min(20.0, (0.8 * (2**attempt)) + random.uniform(0.0, 0.5))
                await asyncio.sleep(backoff)

        store.record_telemetry(
            model=payload["model"],
            cache_hit=False,
            stream=False,
            status_code=502,
            retries=retries,
            ttft_s=None,
            total_s=0.0,
            prompt_tokens=0,
            completion_tokens=0,
            reasoning_tokens=0,
        )
        raise HTTPException(status_code=502, detail=f"Upstream failed after retries: {last_err}")

    async def _open_upstream_stream_with_retry(
        payload: Dict[str, Any]
    ) -> Tuple[Any, httpx.Response, int, float]:
        """Acquire semaphore and establish upstream streaming response BEFORE committing HTTP 200."""
        client: httpx.AsyncClient = state["client"]
        url = f"{cfg.base_url}/responses"
        retries = 0
        last_err = "unknown error"

        for attempt in range(max_retries + 1):
            t0 = time.perf_counter()
            await sem.acquire()
            ctx = client.stream("POST", url, json=payload, headers={"Accept": "text/event-stream"})
            try:
                resp = await ctx.__aenter__()
                if resp.status_code in (429, 500, 502, 503, 504):
                    err_text = (await resp.aread()).decode("utf-8", errors="replace")
                    await ctx.__aexit__(None, None, None)
                    sem.release()
                    last_err = f"HTTP {resp.status_code}: {redact_secrets(err_text[:300], cfg)}"
                    if attempt >= max_retries:
                        break
                    retries += 1
                    await asyncio.sleep(min(20.0, (0.8 * (2**attempt)) + random.uniform(0.0, 0.5)))
                    continue
                if resp.status_code >= 400:
                    err_text = (await resp.aread()).decode("utf-8", errors="replace")
                    status = resp.status_code
                    await ctx.__aexit__(None, None, None)
                    sem.release()
                    store.record_telemetry(
                        model=payload["model"],
                        cache_hit=False,
                        stream=True,
                        status_code=status,
                        retries=retries,
                        ttft_s=None,
                        total_s=time.perf_counter() - t0,
                        prompt_tokens=0,
                        completion_tokens=0,
                        reasoning_tokens=0,
                    )
                    raise HTTPException(status_code=status, detail=redact_secrets(err_text[:500], cfg))
                return ctx, resp, retries, t0
            except HTTPException:
                raise
            except Exception as exc:
                try:
                    await ctx.__aexit__(type(exc), exc, exc.__traceback__)
                except Exception:
                    pass
                sem.release()
                last_err = redact_secrets(f"{type(exc).__name__}: {exc}", cfg)
                if attempt >= max_retries:
                    break
                retries += 1
                await asyncio.sleep(min(20.0, (0.8 * (2**attempt)) + random.uniform(0.0, 0.5)))

        store.record_telemetry(
            model=payload["model"],
            cache_hit=False,
            stream=True,
            status_code=502,
            retries=retries,
            ttft_s=None,
            total_s=0.0,
            prompt_tokens=0,
            completion_tokens=0,
            reasoning_tokens=0,
        )
        raise HTTPException(status_code=502, detail=f"Upstream streaming failed after retries: {last_err}")

    async def _handle_chat(
        request: Request,
        force_nocache: bool,
        x_bypass_cache: Optional[str],
        authorization: Optional[str],
    ):
        _check_auth(authorization)
        body = await request.json()
        stream = bool(body.get("stream", False))
        include_usage = bool((body.get("stream_options") or {}).get("include_usage", False))
        bypass = force_nocache or (str(x_bypass_cache or "").lower() in ("1", "true", "yes"))

        payload, requested_model = chat_request_to_responses_payload(
            body, default_effort=cfg.default_reasoning_effort
        )
        cache_key = None if bypass else make_cache_key(payload, body, provider_id=cfg.base_url)

        if cache_key:
            cached = store.get_cached(cache_key)
            if cached is not None:
                usage = cached.get("usage", {})
                rtok = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
                store.record_telemetry(
                    model=payload["model"],
                    cache_hit=True,
                    stream=stream,
                    status_code=200,
                    retries=0,
                    ttft_s=None,
                    total_s=0.0,
                    prompt_tokens=int(usage.get("prompt_tokens", 0) or 0),
                    completion_tokens=int(usage.get("completion_tokens", 0) or 0),
                    reasoning_tokens=int(rtok or 0),
                )
                if not stream:
                    return JSONResponse(cached)

                async def _replay() -> AsyncIterator[str]:
                    for line in build_cached_sse_chunks(cached, requested_model, include_usage=include_usage):
                        yield line

                return StreamingResponse(_replay(), media_type="text/event-stream")

        if stream:
            ctx, resp, retries, t0 = await _open_upstream_stream_with_retry(payload)

            async def _stream_body() -> AsyncIterator[str]:
                acc = ParsedSSEAccumulator(model=payload["model"])
                parser = SSEEventParser()
                created_ts = int(time.time())
                chunk_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
                sent_role = False
                stream_ok = False
                try:
                    async for line in resp.aiter_lines():
                        raw_ev = parser.feed_line(line)
                        if raw_ev is None:
                            continue
                        if raw_ev == "[DONE]":
                            break
                        ev = json.loads(raw_ev)
                        action = acc.feed_event(ev, time.perf_counter() - t0)
                        if acc.response_id:
                            chunk_id = acc.response_id
                        if action is None:
                            continue
                        if action["type"] == "text_delta":
                            delta_obj: Dict[str, Any] = {"content": action["content"]}
                            if not sent_role:
                                delta_obj["role"] = "assistant"
                                sent_role = True
                            chunk = {
                                "id": chunk_id,
                                "object": "chat.completion.chunk",
                                "created": created_ts,
                                "model": requested_model,
                                "choices": [{"index": 0, "delta": delta_obj, "finish_reason": None}],
                            }
                            yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                        elif action["type"] == "tool_call":
                            tc = action["tool_call"]
                            delta_obj = {
                                "tool_calls": [
                                    {
                                        "index": action["index"],
                                        "id": tc["id"],
                                        "type": "function",
                                        "function": tc["function"],
                                    }
                                ]
                            }
                            if not sent_role:
                                delta_obj["role"] = "assistant"
                                sent_role = True
                            chunk = {
                                "id": chunk_id,
                                "object": "chat.completion.chunk",
                                "created": created_ts,
                                "model": requested_model,
                                "choices": [{"index": 0, "delta": delta_obj, "finish_reason": None}],
                            }
                            yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"

                    tail = parser.flush()
                    if tail and tail != "[DONE]":
                        acc.feed_event(json.loads(tail), time.perf_counter() - t0)

                    stream_ok = acc.completed and not acc.error_message
                    if not stream_ok:
                        err_msg = redact_secrets(
                            acc.error_message or "Upstream stream ended before response.completed", cfg
                        )
                        err_event = {"error": {"message": err_msg, "type": "incomplete_stream_error"}}
                        yield f"event: error\ndata: {json.dumps(err_event, ensure_ascii=False)}\n\n"
                        return

                    final_chunk = {
                        "id": chunk_id,
                        "object": "chat.completion.chunk",
                        "created": created_ts,
                        "model": requested_model,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": acc.finish_reason}],
                    }
                    yield f"data: {json.dumps(final_chunk, ensure_ascii=False)}\n\n"

                    usage = acc.to_chat_usage()
                    if include_usage:
                        usage_chunk = {
                            "id": chunk_id,
                            "object": "chat.completion.chunk",
                            "created": created_ts,
                            "model": requested_model,
                            "choices": [],
                            "usage": usage,
                        }
                        yield f"data: {json.dumps(usage_chunk, ensure_ascii=False)}\n\n"

                    yield "data: [DONE]\n\n"
                finally:
                    await ctx.__aexit__(None, None, None)
                    sem.release()
                    total_s = time.perf_counter() - t0
                    usage = acc.to_chat_usage()
                    if cache_key and stream_ok:
                        store.set_cached(
                            cache_key,
                            payload["model"],
                            build_chat_completion_response(acc, requested_model, created_ts),
                        )
                    store.record_telemetry(
                        model=payload["model"],
                        cache_hit=False,
                        stream=True,
                        status_code=200 if stream_ok else 502,
                        retries=retries,
                        ttft_s=acc.ttft_s,
                        total_s=total_s,
                        prompt_tokens=usage["prompt_tokens"],
                        completion_tokens=usage["completion_tokens"],
                        reasoning_tokens=usage["completion_tokens_details"]["reasoning_tokens"],
                    )

            return StreamingResponse(_stream_body(), media_type="text/event-stream")

        chat_resp, acc, total_s, retries = await _call_upstream_nonstream(payload, requested_model)
        if cache_key and acc.completed:
            store.set_cached(cache_key, payload["model"], chat_resp)
        usage = chat_resp["usage"]
        store.record_telemetry(
            model=payload["model"],
            cache_hit=False,
            stream=False,
            status_code=200,
            retries=retries,
            ttft_s=acc.ttft_s,
            total_s=total_s,
            prompt_tokens=usage["prompt_tokens"],
            completion_tokens=usage["completion_tokens"],
            reasoning_tokens=usage["completion_tokens_details"]["reasoning_tokens"],
        )
        return JSONResponse(chat_resp)

    @app.get("/health")
    async def health():
        return {"status": "ok", "default_reasoning_effort": cfg.default_reasoning_effort}

    @app.get("/metrics")
    async def metrics(authorization: Optional[str] = Header(default=None)):
        _check_auth(authorization)
        return store.summary_metrics()

    @app.get("/v1/models")
    @app.get("/v1/nocache/models")
    async def list_models(authorization: Optional[str] = Header(default=None)):
        _check_auth(authorization)
        client: httpx.AsyncClient = state["client"]
        try:
            resp = await client.get(f"{cfg.base_url}/models")
            if resp.status_code == 200:
                return JSONResponse(resp.json())
        except Exception:
            pass
        return {
            "object": "list",
            "data": [
                {"id": m, "object": "model", "owned_by": "openai"}
                for m in ("gpt-6.3-astra", "gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.1-sol")
            ],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(
        request: Request,
        x_bypass_cache: Optional[str] = Header(default=None),
        authorization: Optional[str] = Header(default=None),
    ):
        return await _handle_chat(request, force_nocache=False, x_bypass_cache=x_bypass_cache, authorization=authorization)

    @app.post("/v1/nocache/chat/completions")
    async def chat_completions_nocache(
        request: Request,
        x_bypass_cache: Optional[str] = Header(default=None),
        authorization: Optional[str] = Header(default=None),
    ):
        return await _handle_chat(request, force_nocache=True, x_bypass_cache=x_bypass_cache, authorization=authorization)

    @app.post("/v1/completions")
    async def legacy_completions(
        request: Request,
        x_bypass_cache: Optional[str] = Header(default=None),
        authorization: Optional[str] = Header(default=None),
    ):
        _check_auth(authorization)
        body = await request.json()
        raw_prompt = body.get("prompt", "")
        prompts = [str(p) for p in raw_prompt] if isinstance(raw_prompt, list) else [str(raw_prompt)]
        if not prompts:
            prompts = [""]

        bypass = str(x_bypass_cache or "").lower() in ("1", "true", "yes")
        choices_out = []
        tot_p, tot_c, tot_r = 0, 0, 0
        last_id = f"cmpl-{uuid.uuid4().hex[:16]}"
        requested_model = str(body.get("model", "gpt-6.1-sol"))

        for idx, p_str in enumerate(prompts):
            chat_body = {
                "model": requested_model,
                "messages": [{"role": "user", "content": p_str}],
                "max_tokens": body.get("max_tokens"),
                "temperature": body.get("temperature"),
                "top_p": body.get("top_p"),
                "stop": body.get("stop"),
                "seed": body.get("seed"),
                "stream": False,
            }
            payload, requested_model = chat_request_to_responses_payload(
                chat_body, default_effort=cfg.default_reasoning_effort
            )
            cache_key = None if bypass else make_cache_key(payload, chat_body, provider_id=cfg.base_url)
            cached = store.get_cached(cache_key) if cache_key else None
            if cached is not None:
                chat_resp = cached
                usage = chat_resp.get("usage", {})
                rtok = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0)
                store.record_telemetry(
                    model=payload["model"],
                    cache_hit=True,
                    stream=False,
                    status_code=200,
                    retries=0,
                    ttft_s=None,
                    total_s=0.0,
                    prompt_tokens=int(usage.get("prompt_tokens", 0) or 0),
                    completion_tokens=int(usage.get("completion_tokens", 0) or 0),
                    reasoning_tokens=rtok,
                )
            else:
                chat_resp, acc, total_s, retries = await _call_upstream_nonstream(payload, requested_model)
                if cache_key and acc.completed:
                    store.set_cached(cache_key, payload["model"], chat_resp)
                usage = chat_resp["usage"]
                rtok = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0)
                store.record_telemetry(
                    model=payload["model"],
                    cache_hit=False,
                    stream=False,
                    status_code=200,
                    retries=retries,
                    ttft_s=acc.ttft_s,
                    total_s=total_s,
                    prompt_tokens=usage["prompt_tokens"],
                    completion_tokens=usage["completion_tokens"],
                    reasoning_tokens=rtok,
                )

            last_id = chat_resp["id"].replace("chatcmpl-", "cmpl-")
            usage = chat_resp["usage"]
            tot_p += int(usage.get("prompt_tokens", 0) or 0)
            tot_c += int(usage.get("completion_tokens", 0) or 0)
            tot_r += int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0)
            choices_out.append(
                {
                    "text": chat_resp["choices"][0]["message"].get("content") or "",
                    "index": idx,
                    "logprobs": None,
                    "finish_reason": chat_resp["choices"][0]["finish_reason"],
                }
            )

        return JSONResponse(
            {
                "id": last_id,
                "object": "text_completion",
                "created": int(time.time()),
                "model": requested_model,
                "choices": choices_out,
                "usage": {
                    "prompt_tokens": tot_p,
                    "completion_tokens": tot_c,
                    "total_tokens": tot_p + tot_c,
                    "completion_tokens_details": {"reasoning_tokens": tot_r},
                },
            }
        )

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Run OpenAI Responses-to-Chat Adapter Proxy")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--cache-db", default=".eval_cache/proxy_cache.sqlite3")
    parser.add_argument("--max-concurrency", type=int, default=16)
    parser.add_argument("--effort", default="low", choices=["minimal", "low", "medium", "high"])
    parser.add_argument(
        "--proxy-auth-token",
        default=os.environ.get("LLM_EVAL_PROXY_AUTH_TOKEN") or None,
    )
    args = parser.parse_args()

    validate_bind_security(args.host, args.proxy_auth_token)
    os.environ["LLM_EVAL_REASONING_EFFORT"] = args.effort
    cfg = load_provider_config()
    app = create_app(
        config=cfg,
        cache_db=args.cache_db,
        max_concurrency=args.max_concurrency,
        proxy_auth_token=args.proxy_auth_token,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
