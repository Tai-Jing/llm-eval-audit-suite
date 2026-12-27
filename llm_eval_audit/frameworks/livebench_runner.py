"""Official LiveBench Contamination-Free Dynamic Benchmark Runner.

Evaluates `gpt-6.3-astra` vs `gpt-6.1-sol` on 240 stratified LiveBench questions
(60 each across Reasoning, Math, Data Analysis, Instruction Following) using
LiveBench's official deterministic scorers (`v1/livebench/process_results/*` and
`v1/livebench/if_runner/instruction_following_eval`).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import httpx

from llm_eval_audit.datasets_loader import load_livebench_stratified
from llm_eval_audit.stats import mcnemar_test, paired_bootstrap_ci

REPO_ROOT = Path(__file__).resolve().parents[2]
LIVEBENCH_V1_ROOT = REPO_ROOT / ".vendor" / "LiveBench" / "v1"


def _ensure_livebench_path() -> None:
    for p in (str(LIVEBENCH_V1_ROOT), str(LIVEBENCH_V1_ROOT / "livebench" / "if_runner")):
        if p not in sys.path:
            sys.path.insert(0, p)


def score_livebench_item(item: Dict[str, Any], llm_answer: str) -> float:
    """Invoke the official LiveBench deterministic scorer for a single question."""
    _ensure_livebench_path()
    task = str(item["task"])
    gt = item.get("ground_truth")
    prompt = item["turns"][0]

    try:
        if task == "spatial":
            from livebench.process_results.reasoning.spatial.utils import spatial_process_results
            return float(spatial_process_results(gt, llm_answer))
        if task == "web_of_lies_v2":
            from livebench.process_results.reasoning.web_of_lies_v2.utils import web_of_lies_process_results
            return float(web_of_lies_process_results(gt, llm_answer))
        if task == "zebra_puzzle":
            from livebench.process_results.reasoning.zebra_puzzle.utils import zebra_puzzle_process_results
            return float(zebra_puzzle_process_results(gt, llm_answer))
        if task == "AMPS_Hard":
            from livebench.process_results.math.AMPS_Hard.utils import amps_hard_process_results
            return float(amps_hard_process_results(gt, llm_answer))
        if task == "math_comp":
            from livebench.process_results.math.math_competitions.utils import (
                aime_process_results,
                mathcontest_process_results,
            )
            if isinstance(gt, str) and len(gt.strip()) == 1 and "A" <= gt.strip() <= "E":
                return float(mathcontest_process_results(gt.strip(), llm_answer, prompt))
            return float(aime_process_results(str(gt), llm_answer))
        if task == "olympiad":
            from livebench.process_results.math.olympiad.utils import proof_rearrangement_process_results
            return float(proof_rearrangement_process_results(gt, llm_answer, edit_distance=True))
        if task == "cta":
            from livebench.process_results.data_analysis.cta.utils import cta_process_results
            return float(cta_process_results(gt, llm_answer))
        if task == "tablejoin":
            from livebench.process_results.data_analysis.tablejoin.utils import joinmap_process_results
            return float(joinmap_process_results(prompt, gt, llm_answer))
        if task == "tablereformat":
            from livebench.process_results.data_analysis.tablereformat.utils import table_process_results
            return float(table_process_results(prompt, gt, llm_answer))
    except Exception:
        return 0.0
    return 0.0


def score_instruction_following_batch(
    if_items: List[Dict[str, Any]],
    answers_by_qid: Dict[str, str],
) -> Dict[str, float]:
    """Run LiveBench's official instruction_following_eval strict verifier."""
    _ensure_livebench_path()
    import re
    import nltk
    from livebench.if_runner.instruction_following_eval import evaluation_main

    try:
        nltk.tokenize.sent_tokenize("Hello world. Second sentence.")
    except LookupError:
        from instruction_following_eval import instructions_util

        instructions_util.split_into_sentences = lambda text: [
            s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()
        ]

    scores: Dict[str, float] = {}
    for item in if_items:
        qid = str(item["question_id"])
        ans = answers_by_qid.get(qid, "")
        # HF Parquet pads union dict keys with None; strip None values before build_description(**kw)
        cleaned_kwargs = [
            {k: v for k, v in (kw or {}).items() if v is not None}
            for kw in (item.get("kwargs") or [])
        ]
        inp = evaluation_main.InputExample(
            key=qid,
            instruction_id_list=item["instruction_id_list"],
            prompt=item["turns"][0],
            kwargs=cleaned_kwargs,
        )
        try:
            out = evaluation_main.test_instruction_following_strict(inp, {item["turns"][0]: ans})
            s1 = 1.0 if out.follow_all_instructions else 0.0
            s2 = sum(1 for x in out.follow_instruction_list if x) / max(len(out.follow_instruction_list), 1)
            scores[qid] = 0.5 * (s1 + s2)
        except Exception:
            scores[qid] = 0.0
    return scores


def _chat(proxy_url: str, model: str, prompt: str, max_tokens: int = 2048) -> str:
    last_err: Exception | None = None
    for attempt in range(7):
        try:
            with httpx.Client(timeout=180.0) as client:
                r = client.post(
                    f"{proxy_url.rstrip('/')}/chat/completions",
                    headers={"Authorization": "Bearer local-proxy"},
                    json={
                        "model": model,
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.0,
                        "max_tokens": max_tokens,
                    },
                )
                if r.status_code in (429, 500, 502, 503, 504):
                    raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
                r.raise_for_status()
                return r.json()["choices"][0]["message"].get("content") or ""
        except Exception as exc:
            last_err = exc
            time.sleep(min(20.0, 1.5 * (2**attempt)))
    raise RuntimeError(f"LiveBench _chat failed after retries: {last_err}")


def run_livebench(
    models: List[str],
    proxy_url: str = "http://127.0.0.1:18080/v1",
    out_dir: Path = Path("runs/livebench"),
    n_per_category: int = 60,
    max_workers: int = 6,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    items = load_livebench_stratified(n_per_category=n_per_category, seed=42)
    per_model: Dict[str, List[Dict[str, Any]]] = {}

    for model in models:
        print(f"[LiveBench] Evaluating {model} on {len(items)} contamination-free questions...", flush=True)
        t0 = time.perf_counter()

        def _gen_one(it: Dict[str, Any]) -> tuple[str, str]:
            return str(it["question_id"]), _chat(proxy_url, model, it["turns"][0])

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            ans_map = dict(pool.map(_gen_one, items))

        if_items = [it for it in items if it["lb_category"] == "instruction_following"]
        if_scores = score_instruction_following_batch(if_items, ans_map)

        recs: List[Dict[str, Any]] = []
        for it in items:
            qid = str(it["question_id"])
            ans = ans_map[qid]
            if it["lb_category"] == "instruction_following":
                sc = float(if_scores.get(qid, 0.0))
            else:
                sc = float(score_livebench_item(it, ans))
            recs.append(
                {
                    "question_id": qid,
                    "category": it["lb_category"],
                    "task": it["task"],
                    "model": model,
                    "score": round(sc, 4),
                    "raw_response": ans,
                }
            )
        per_model[model] = recs
        with (out_dir / f"livebench_{model}.jsonl").open("w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        avg = sum(r["score"] for r in recs) / len(recs) * 100.0
        print(f"[LiveBench] DONE {model}: overall={avg:.2f}% | elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    # Summarize by category & significance
    summary: Dict[str, Any] = {"n_total": len(items), "models": {}, "by_category": {}}
    categories = ["reasoning", "math", "data_analysis", "instruction_following"]
    for m, recs in per_model.items():
        summary["models"][m] = {
            "overall_pct": round(sum(r["score"] for r in recs) / len(recs) * 100.0, 2),
            "by_category": {
                cat: round(
                    sum(r["score"] for r in recs if r["category"] == cat)
                    / max(sum(1 for r in recs if r["category"] == cat), 1)
                    * 100.0,
                    2,
                )
                for cat in categories
            },
        }

    if len(models) >= 2:
        ma, mb = models[0], models[1]
        sa = [r["score"] for r in per_model[ma]]
        sb = [r["score"] for r in per_model[mb]]
        boot = paired_bootstrap_ci(sa, sb, seed=42)
        mcn = mcnemar_test([x >= 0.5 for x in sa], [x >= 0.5 for x in sb])
        summary["comparison"] = {
            "model_a": ma,
            "model_b": mb,
            "delta_pp": round(boot.diff * 100.0, 2),
            "bootstrap_95_ci_pp": [round(boot.ci_low * 100.0, 2), round(boot.ci_high * 100.0, 2)],
            "bootstrap_p_value": boot.p_value_two_sided,
            "mcnemar_p_value": mcn.p_value,
        }
        for cat in categories:
            sca = [r["score"] for r in per_model[ma] if r["category"] == cat]
            scb = [r["score"] for r in per_model[mb] if r["category"] == cat]
            cb = paired_bootstrap_ci(sca, scb, seed=42)
            summary["by_category"][cat] = {
                "n": len(sca),
                f"{ma}_pct": round(cb.mean_a * 100.0, 2),
                f"{mb}_pct": round(cb.mean_b * 100.0, 2),
                "delta_pp": round(cb.diff * 100.0, 2),
                "ci_95_pp": [round(cb.ci_low * 100.0, 2), round(cb.ci_high * 100.0, 2)],
                "p_value": cb.p_value_two_sided,
            }

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LiveBench contamination-free dynamic benchmark")
    parser.add_argument("--models", nargs="+", default=["gpt-6.3-astra", "gpt-6.1-sol"])
    parser.add_argument("--proxy-url", default="http://127.0.0.1:18080/v1")
    parser.add_argument("--out-dir", default="runs/livebench")
    parser.add_argument("--n-per-category", type=int, default=60)
    args = parser.parse_args()

    summary = run_livebench(
        models=args.models,
        proxy_url=args.proxy_url,
        out_dir=REPO_ROOT / args.out_dir,
        n_per_category=args.n_per_category,
    )
    print("[LiveBench] Summary:\n", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
