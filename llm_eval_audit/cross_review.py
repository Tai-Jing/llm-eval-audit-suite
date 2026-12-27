"""Automated GPT Cross-Review Harness for Code & Methodology Auditing.

Sends sanitized core source files and evaluation methodology specifications to a
frontier reviewer model (e.g. `gpt-6.3-astra` / `gpt-6.2-astra`) via the local
Responses-to-Chat proxy, collects structured severity-ranked findings, and saves
a redacted audit log suitable for open-source publication.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List

import httpx

from llm_eval_audit.config import load_provider_config, redact_secrets

REVIEW_SYSTEM_PROMPT = """You are a principal ML evaluation infrastructure engineer and statistician performing a rigorous code & methodology cross-review of an open-source LLM evaluation audit suite.

Inspect the provided code and methodology for:
1. Protocol / proxy bugs (SSE parsing, streaming edge cases, retries, caching key collisions, concurrency hazards).
2. Multiple-choice / Yes-No-Maybe regex extraction edge cases, false positives, or leakage.
3. Statistical formula correctness (McNemar exact vs continuity-corrected, paired bootstrap two-sided p-value, Fleiss' kappa, Cohen's kappa, AlpacaEval 2.0 length-controlled logistic regression).
4. Data leakage or prompt/benchmark alignment flaws.
5. Security / secret redaction hygiene.

Return STRICT JSON with schema:
{
  "overall_verdict": "PASS" | "PASS_WITH_FIXES" | "NEEDS_WORK",
  "summary": "2-3 sentence summary",
  "findings": [
    {
      "id": "CR-01",
      "severity": "HIGH" | "MEDIUM" | "LOW",
      "file": "relative/path.py",
      "title": "short title",
      "detail": "concrete technical issue",
      "recommended_fix": "actionable fix"
    }
  ]
}
"""


def run_cross_review(
    files: List[Path],
    repo_root: Path,
    proxy_base_url: str = "http://127.0.0.1:18080/v1",
    reviewer_model: str = "gpt-6.2-astra@medium",
    output_path: Path = Path("results/gpt_cross_review.json"),
) -> Dict[str, object]:
    """Run GPT cross-review over the selected source files."""
    cfg = load_provider_config()
    bundle_parts: List[str] = []
    for p in files:
        rel = str(p.relative_to(repo_root))
        content = p.read_text(encoding="utf-8")
        bundle_parts.append(f"=== FILE: {rel} ===\n```python\n{content}\n```")

    user_prompt = (
        "Please perform a thorough code and statistical methodology cross-review of the "
        "following modules from `llm-eval-audit-suite`:\n\n" + "\n\n".join(bundle_parts)
    )

    t0 = time.perf_counter()
    with httpx.Client(timeout=180.0) as client:
        resp = client.post(
            f"{proxy_base_url.rstrip('/')}/chat/completions",
            headers={"Authorization": "Bearer local-proxy"},
            json={
                "model": reviewer_model,
                "messages": [
                    {"role": "system", "content": REVIEW_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.0,
                "response_format": {"type": "json_object"},
            },
        )
        resp.raise_for_status()
        data = resp.json()

    elapsed = round(time.perf_counter() - t0, 2)
    raw_content = data["choices"][0]["message"]["content"]
    try:
        parsed = json.loads(raw_content)
    except json.JSONDecodeError:
        parsed = {"overall_verdict": "PARSE_FALLBACK", "raw_review": raw_content, "findings": []}

    record = {
        "reviewer_model": reviewer_model,
        "reviewed_files": [str(p.relative_to(repo_root)) for p in files],
        "elapsed_s": elapsed,
        "usage": data.get("usage", {}),
        "review": parsed,
    }
    safe_json = redact_secrets(json.dumps(record, indent=2, ensure_ascii=False), cfg)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(safe_json + "\n", encoding="utf-8")
    return json.loads(safe_json)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GPT Cross-Review on core evaluation modules")
    parser.add_argument("--proxy-url", default="http://127.0.0.1:18080/v1")
    parser.add_argument("--model", default="gpt-6.2-astra@medium")
    parser.add_argument("--output", default="results/gpt_cross_review.json")
    parser.add_argument(
        "--files",
        nargs="+",
        default=[
            "llm_eval_audit/config.py",
            "llm_eval_audit/proxy.py",
            "llm_eval_audit/extractor.py",
            "llm_eval_audit/stats.py",
        ],
    )
    args = parser.parse_args()
    root = Path.cwd()
    paths = [root / f for f in args.files if (root / f).is_file()]
    res = run_cross_review(
        files=paths,
        repo_root=root,
        proxy_base_url=args.proxy_url,
        reviewer_model=args.model,
        output_path=Path(args.output),
    )
    print(f"Cross-review verdict: {res['review'].get('overall_verdict')} | findings: {len(res['review'].get('findings', []))}")


if __name__ == "__main__":
    main()
