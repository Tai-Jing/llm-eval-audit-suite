"""Official EvalScope Perf Runner (Concurrent Throughput, TTFT, TPOT Profiling).

Benchmarks real uncached streaming inference through our local Responses-to-Chat
proxy (`/v1/nocache/chat/completions`) across concurrency levels (e.g. P=1, 4, 8)
using the official `evalscope perf` CLI.
"""

from __future__ import annotations

import argparse
import glob
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]


def run_evalscope_perf(
    models: List[str],
    proxy_nocache_url: str = "http://127.0.0.1:18080/v1/nocache/chat/completions",
    out_dir: Path = Path("runs/evalscope_perf"),
    parallels: List[int] = [1, 4, 8],
    numbers: List[int] = [6, 16, 24],
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    evalscope_bin = str(Path(sys.executable).parent / "evalscope")
    prompt_text = (
        "Briefly explain the mechanism of CRISPR-Cas9 double-strand break repair "
        "via NHEJ vs HDR in 3 concise bullet points."
    )

    results: Dict[str, Any] = {"models": {}}
    for model in models:
        model_out = out_dir / model
        model_out.mkdir(parents=True, exist_ok=True)
        cmd = [
            evalscope_bin,
            "perf",
            "--url",
            proxy_nocache_url,
            "--api",
            "openai",
            "--model",
            model,
            "--api-key",
            "local-proxy",
            "--parallel",
            *[str(p) for p in parallels],
            "--number",
            *[str(n) for n in numbers],
            "--prompt",
            prompt_text,
            "--max-tokens",
            "256",
            "--temperature",
            "0.0",
            "--stream",
            "--no-timestamp",
            "--outputs-dir",
            str(model_out),
            "--read-timeout",
            "120",
            "--connect-timeout",
            "30",
        ]
        print(f"[EvalScope Perf] Running for {model} (parallel={parallels}, number={numbers})...", flush=True)
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        elapsed = round(time.perf_counter() - t0, 2)
        (model_out / "cli_stdout.log").write_text(proc.stdout + "\n" + proc.stderr, encoding="utf-8")
        if proc.returncode != 0:
            raise RuntimeError(f"evalscope perf failed for {model}: {proc.stderr[-600:]}")

        # Parse official benchmark_summary.json outputs per concurrency level
        summary_files = sorted(glob.glob(str(model_out / "**" / "benchmark_summary.json"), recursive=True))
        pct_files = sorted(glob.glob(str(model_out / "**" / "benchmark_percentile.json"), recursive=True))
        runs_parsed = []
        for sf in summary_files:
            sdata = json.loads(Path(sf).read_text(encoding="utf-8"))
            pf = Path(sf).parent / "benchmark_percentile.json"
            pdata = json.loads(pf.read_text(encoding="utf-8")) if pf.is_file() else {}
            runs_parsed.append({"summary": sdata, "percentiles": pdata, "dir": str(Path(sf).parent.name)})

        results["models"][model] = {
            "elapsed_s": elapsed,
            "runs": runs_parsed,
        }
        print(f"[EvalScope Perf] DONE {model} in {elapsed}s ({len(runs_parsed)} concurrency profiles)", flush=True)

    (out_dir / "perf_summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run official EvalScope Perf profiling")
    parser.add_argument("--models", nargs="+", default=["gpt-6.1-sol", "gpt-6.3-astra"])
    parser.add_argument("--url", default="http://127.0.0.1:18080/v1/nocache/chat/completions")
    parser.add_argument("--out-dir", default="runs/evalscope_perf")
    parser.add_argument("--parallel", nargs="+", type=int, default=[1, 4, 8])
    parser.add_argument("--number", nargs="+", type=int, default=[6, 16, 24])
    args = parser.parse_args()

    run_evalscope_perf(
        models=args.models,
        proxy_nocache_url=args.url,
        out_dir=REPO_ROOT / args.out_dir,
        parallels=args.parallel,
        numbers=args.number,
    )


if __name__ == "__main__":
    main()
