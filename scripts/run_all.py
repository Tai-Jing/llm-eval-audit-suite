"""One-command reproducible CLI orchestrator for the full 8-framework LLM Eval Audit Suite."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run(cmd: list[str]) -> None:
    print(f"\n>>> Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full llm-eval-audit-suite pipeline")
    parser.add_argument("--proxy-url", default="http://127.0.0.1:18080/v1")
    parser.add_argument(
        "--stages",
        nargs="+",
        default=["gpqa", "mmlu_pro", "livebench", "pubmedqa", "alpacaeval", "perf", "report"],
        choices=["gpqa", "mmlu_pro", "livebench", "pubmedqa", "alpacaeval", "perf", "cross_review", "report"],
    )
    parser.add_argument("--extra-summary", default=None)
    args = parser.parse_args()

    py = sys.executable
    if "gpqa" in args.stages:
        _run([py, "-m", "llm_eval_audit.frameworks.gpqa_runners", "--model", "gpt-6.1-sol", "--proxy-url", args.proxy_url])
        _run(
            [
                py,
                "-m",
                "llm_eval_audit.frameworks.gpqa_runners",
                "--model",
                "gpt-6.3-astra",
                "--frameworks",
                "evalscope",
                "simple_evals",
                "openbench",
                "--proxy-url",
                args.proxy_url,
            ]
        )
        _run([py, "-m", "llm_eval_audit.gpqa_audit"])

    if "mmlu_pro" in args.stages:
        _run([py, "-m", "llm_eval_audit.frameworks.mmlu_pro_runner", "--proxy-url", args.proxy_url, "--limit-per-subject", "200"])

    if "livebench" in args.stages:
        _run([py, "-m", "llm_eval_audit.frameworks.livebench_runner", "--proxy-url", args.proxy_url, "--n-per-category", "60"])

    if "pubmedqa" in args.stages:
        _run([py, "-m", "llm_eval_audit.frameworks.pubmedqa_deepeval_runner", "--proxy-url", args.proxy_url, "--n-samples", "250"])

    if "alpacaeval" in args.stages:
        _run([py, "-m", "llm_eval_audit.frameworks.alpacaeval_bias_runner", "--proxy-url", args.proxy_url, "--n-samples", "200"])

    if "perf" in args.stages:
        _run(
            [
                py,
                "-m",
                "llm_eval_audit.frameworks.evalscope_perf_runner",
                "--url",
                f"{args.proxy_url.rstrip('/')}/nocache/chat/completions",
            ]
        )

    if "cross_review" in args.stages:
        _run([py, "-m", "llm_eval_audit.cross_review", "--proxy-url", args.proxy_url])

    if "report" in args.stages:
        cmd = [py, "-m", "llm_eval_audit.report"]
        if args.extra_summary:
            cmd.extend(["--extra-output", args.extra_summary])
        _run(cmd)


if __name__ == "__main__":
    main()
