"""Secure runtime configuration loader (env-first, zero secret logging)."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

try:
    import tomllib
except ImportError:  # pragma: no cover
    import tomli as tomllib  # type: ignore


@dataclass(frozen=True)
class ProviderConfig:
    """Upstream Responses-API provider configuration.

    Never serialize or print `api_key` or `base_url` to logs or artifacts.
    """

    base_url: str
    api_key: str
    default_reasoning_effort: str = "low"

    def __repr__(self) -> str:
        return (
            f"ProviderConfig(base_url='<REDACTED>', api_key='<REDACTED>', "
            f"default_reasoning_effort={self.default_reasoning_effort!r})"
        )


def load_provider_config(
    allow_codex_fallback: bool = True,
    codex_provider_name: str = "md",
) -> ProviderConfig:
    """Load upstream API credentials from environment variables.

    Standard open-source usage reads `OPENAI_API_KEY` and `OPENAI_BASE_URL`.
    For local developer convenience, if `OPENAI_API_KEY` is unset and
    `allow_codex_fallback` is True, reads `~/.codex/config.toml` under
    `[model_providers.<codex_provider_name>]`.
    """
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    base_url = os.environ.get("OPENAI_BASE_URL", "").strip()
    effort = os.environ.get("LLM_EVAL_REASONING_EFFORT", "low").strip() or "low"

    if (not api_key or not base_url) and allow_codex_fallback:
        codex_path = Path(
            os.environ.get("CODEX_CONFIG_PATH", "~/.codex/config.toml")
        ).expanduser()
        if codex_path.is_file():
            with codex_path.open("rb") as f:
                cfg = tomllib.load(f)
            providers = cfg.get("model_providers", {})
            entry = providers.get(codex_provider_name, {})
            if not base_url:
                base_url = str(entry.get("base_url", "")).strip()
            if not api_key:
                api_key = str(
                    entry.get("experimental_bearer_token")
                    or entry.get("api_key")
                    or ""
                ).strip()

    if not api_key:
        raise RuntimeError(
            "Missing API key: set OPENAI_API_KEY environment variable."
        )
    if not base_url:
        base_url = "https://api.openai.com/v1"

    return ProviderConfig(
        base_url=base_url.rstrip("/"),
        api_key=api_key,
        default_reasoning_effort=effort,
    )


def redact_secrets(text: str, config: Optional[ProviderConfig] = None) -> str:
    """Redact API keys, bearer tokens, URL credentials, query secrets, and upstream hosts."""
    if not text:
        return text
    redacted = text
    # Exact configured secrets first (handles arbitrary provider key formats)
    if config is not None:
        if config.api_key:
            redacted = redacted.replace(config.api_key, "<REDACTED_KEY>")
        if config.base_url:
            redacted = redacted.replace(config.base_url, "<REDACTED_BASE_URL>")
            host = re.sub(r"^https?://", "", config.base_url).split("/")[0]
            if "@" in host:
                host = host.split("@", 1)[1]
            if host and host not in ("127.0.0.1", "localhost", "api.openai.com"):
                redacted = redacted.replace(host, "<REDACTED_HOST>")

    # Redact URL userinfo (https://user:pass@host)
    redacted = re.sub(r"(https?://)([^/\s:@]+:[^/\s@]+)@", r"\1<REDACTED_USERINFO>@", redacted)
    # Redact sensitive query parameters (?api_key=...&token=...)
    redacted = re.sub(
        r"([?&](?:api[_-]?key|token|access[_-]?token|key|secret)=)([^&\s\"']+)",
        r"\1<REDACTED_PARAM>",
        redacted,
        flags=re.IGNORECASE,
    )
    # Redact JSON/header credential values
    redacted = re.sub(
        r'("(?:api[_-]?key|authorization|bearer|token|secret)"\s*:\s*")([^"]+)(")',
        r"\1<REDACTED_FIELD>\3",
        redacted,
        flags=re.IGNORECASE,
    )
    # Redact common provider token formats and generic Bearer tokens (including +, /, =)
    redacted = re.sub(r"(?:sk|pk|rk|key)-[A-Za-z0-9_\-+/=]{10,}", "<REDACTED_KEY>", redacted)
    redacted = re.sub(
        r"Bearer\s+[A-Za-z0-9_\-\.+/=]{8,}",
        "Bearer <REDACTED_TOKEN>",
        redacted,
        flags=re.IGNORECASE,
    )
    return redacted
