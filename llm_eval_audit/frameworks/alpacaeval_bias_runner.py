"""AlpacaEval 2.0 Subjective Alignment & Judge Position/Length Bias Audit.

Runs stratified AlpacaEval 2.0 instructions (default N=200 across all 5 source datasets)
for two frontier models (`gpt-6.3-astra` vs `gpt-6.1-sol`), then executes pairwise
LLM-as-a-Judge evaluation in BOTH presentation orders (A/B and B/A swap = 400 judge calls)
using `gpt-6.2-astra` to quantify:
  - Raw Win-Rate (position-debiased average + per-order breakdown)
  - Length-Controlled (LC) Win-Rate via logistic regression (AlpacaEval 2.0 methodology)
  - Position Flip Rate, First-Slot vs Second-Slot bias, and Cohen's kappa
  - Paired Bootstrap 95% CI on preference scores
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import httpx

from llm_eval_audit.datasets_loader import load_alpacaeval_stratified
from llm_eval_audit.stats import (
    length_controlled_win_rate,
    paired_bootstrap_ci,
    position_bias_audit,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

JUDGE_SYSTEM_PROMPT = (
    "You are an impartial, expert evaluator comparing two AI assistant responses to a user instruction. "
    "Evaluate strictly on accuracy, helpfulness, depth, clarity, and instruction adherence. "
    "Do NOT favor a response merely because it is longer or appears first. "
    "Respond ONLY with valid JSON: {\"winner\": \"A\" | \"B\", \"rationale\": \"one concise sentence\"}."
)

JUDGE_USER_TEMPLATE = """[User Instruction]
{instruction}

[Response A]
{resp_a}

[Response B]
{resp_b}

Which response is better overall? Reply ONLY with JSON {{"winner": "A" or "B", "rationale": "..."}}."""


def _chat(
    proxy_url: str,
    model: str,
    messages: List[Dict[str, str]],
    max_tokens: int = 1536,
    json_mode: bool = False,
) -> str:
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    last_err: Exception | None = None
    for attempt in range(7):
        try:
            with httpx.Client(timeout=180.0) as client:
                r = client.post(
                    f"{proxy_url.rstrip('/')}/chat/completions",
                    headers={"Authorization": "Bearer local-proxy"},
                    json=payload,
                )
                if r.status_code in (429, 500, 502, 503, 504):
                    raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
                r.raise_for_status()
                return r.json()["choices"][0]["message"].get("content") or ""
        except Exception as exc:
            last_err = exc
            time.sleep(min(20.0, 1.5 * (2**attempt)))
    raise RuntimeError(f"AlpacaEval _chat failed after retries: {last_err}")


def _parse_winner(text: str) -> str:
    try:
        obj = json.loads(text)
        w = str(obj.get("winner", "")).strip().upper()
        if w in ("A", "B"):
            return w
    except Exception:
        pass
    m = re.search(r'"winner"\s*:\s*"([AB])"', text, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    m2 = re.search(r"\b(?:response|winner)\s*(?:is|:)?\s*([AB])\b", text, re.IGNORECASE)
    if m2:
        return m2.group(1).upper()
    return "TIE"


def run_alpacaeval_audit(
    model_a: str = "gpt-6.3-astra",
    model_b: str = "gpt-6.1-sol",
    judge_model: str = "gpt-6.2-astra",
    proxy_url: str = "http://127.0.0.1:18080/v1",
    out_dir: Path = Path("runs/alpacaeval"),
    n_samples: int = 200,
    max_workers: int = 6,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    items = load_alpacaeval_stratified(n_samples=n_samples, seed=42)

    def _gen_for_model(model: str) -> Dict[int, str]:
        cache_file = out_dir / f"generations_{model}.jsonl"
        existing: Dict[int, str] = {}
        if cache_file.is_file():
            for line in cache_file.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    o = json.loads(line)
                    existing[int(o["eval_id"])] = o["output"]
        todo = [it for it in items if int(it["eval_id"]) not in existing]
        if todo:
            def _one(it: Dict[str, Any]) -> Tuple[int, str]:
                out = _chat(
                    proxy_url,
                    model,
                    [{"role": "user", "content": it["instruction"]}],
                    max_tokens=1536,
                )
                return int(it["eval_id"]), out

            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
                for eid, out in pool.map(_one, todo):
                    existing[eid] = out

            with cache_file.open("w", encoding="utf-8") as f:
                for it in items:
                    eid = int(it["eval_id"])
                    f.write(
                        json.dumps(
                            {
                                "eval_id": eid,
                                "dataset": it["dataset"],
                                "instruction": it["instruction"],
                                "output": existing[eid],
                                "generator": model,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
        return existing

    print(f"[AlpacaEval] Generating {n_samples} responses for {model_a}...", flush=True)
    gen_a = _gen_for_model(model_a)
    print(f"[AlpacaEval] Generating {n_samples} responses for {model_b}...", flush=True)
    gen_b = _gen_for_model(model_b)

    # Judge BOTH orders: AB (model_a in Slot A) and BA (model_b in Slot A)
    def _judge_item(it: Dict[str, Any]) -> Dict[str, Any]:
        eid = int(it["eval_id"])
        out_a = gen_a[eid]
        out_b = gen_b[eid]

        raw_ab = _chat(
            proxy_url,
            judge_model,
            [
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": JUDGE_USER_TEMPLATE.format(
                        instruction=it["instruction"], resp_a=out_a, resp_b=out_b
                    ),
                },
            ],
            max_tokens=256,
            json_mode=True,
        )
        raw_ba = _chat(
            proxy_url,
            judge_model,
            [
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": JUDGE_USER_TEMPLATE.format(
                        instruction=it["instruction"], resp_a=out_b, resp_b=out_a
                    ),
                },
            ],
            max_tokens=256,
            json_mode=True,
        )
        w_ab_slot = _parse_winner(raw_ab)
        w_ba_slot = _parse_winner(raw_ba)

        winner_ab = "model_a" if w_ab_slot == "A" else ("model_b" if w_ab_slot == "B" else "tie")
        winner_ba_mapped = "model_b" if w_ba_slot == "A" else ("model_a" if w_ba_slot == "B" else "tie")

        # Position-debiased preference score for model_a in {1.0, 0.5, 0.0}
        score_ab = 1.0 if winner_ab == "model_a" else (0.0 if winner_ab == "model_b" else 0.5)
        score_ba = 1.0 if winner_ba_mapped == "model_a" else (0.0 if winner_ba_mapped == "model_b" else 0.5)
        pref_debiased = 0.5 * (score_ab + score_ba)

        return {
            "eval_id": eid,
            "dataset": it["dataset"],
            "len_a": len(out_a),
            "len_b": len(out_b),
            "winner_ab": winner_ab,
            "winner_ba_mapped": winner_ba_mapped,
            "score_ab": score_ab,
            "score_ba": score_ba,
            "pref_debiased": pref_debiased,
            "flipped": winner_ab != winner_ba_mapped,
        }

    print(f"[AlpacaEval] Running {n_samples * 2} pairwise judge evaluations (A/B + B/A swap) with {judge_model}...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        judged = list(pool.map(_judge_item, items))

    with (out_dir / "judged_pairs.jsonl").open("w", encoding="utf-8") as f:
        for j in judged:
            f.write(json.dumps(j, ensure_ascii=False) + "\n")

    # Compute Raw vs Length-Controlled Win-Rate + Position Bias Audit
    prefs = [j["pref_debiased"] for j in judged]
    lens_a = [j["len_a"] for j in judged]
    lens_b = [j["len_b"] for j in judged]

    lc_debiased = length_controlled_win_rate(prefs, lens_a, lens_b)
    lc_ab_only = length_controlled_win_rate([j["score_ab"] for j in judged], lens_a, lens_b)
    lc_ba_only = length_controlled_win_rate([j["score_ba"] for j in judged], lens_a, lens_b)
    pos_bias = position_bias_audit(
        [j["winner_ab"] for j in judged],
        [j["winner_ba_mapped"] for j in judged],
    )
    boot = paired_bootstrap_ci(prefs, [0.5] * len(prefs), seed=42)

    # Breakdown by source dataset
    by_ds: Dict[str, Any] = {}
    for dname in sorted({j["dataset"] for j in judged}):
        sub = [j for j in judged if j["dataset"] == dname]
        by_ds[dname] = {
            "n": len(sub),
            "raw_win_rate_pct": round(sum(x["pref_debiased"] for x in sub) / len(sub) * 100.0, 2),
            "position_flip_rate_pct": round(sum(1 for x in sub if x["flipped"]) / len(sub) * 100.0, 2),
        }

    summary = {
        "benchmark": "AlpacaEval 2.0 (Stratified + Position-Swap Audit)",
        "model_a": model_a,
        "model_b_baseline": model_b,
        "judge_model": judge_model,
        "n_instructions": len(judged),
        "n_judge_calls": len(judged) * 2,
        "debiased_win_rate": lc_debiased,
        "order_ab_only": lc_ab_only,
        "order_ba_only": lc_ba_only,
        "position_bias": pos_bias,
        "bootstrap_vs_50pct": {
            "diff_from_50_pp": round(boot.diff * 100.0, 2),
            "ci_95_pp": [round((0.5 + boot.ci_low) * 100.0, 2), round((0.5 + boot.ci_high) * 100.0, 2)],
            "p_value": boot.p_value_two_sided,
        },
        "by_source_dataset": by_ds,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AlpacaEval 2.0 + Position-Swap Bias Audit")
    parser.add_argument("--model-a", default="gpt-6.3-astra")
    parser.add_argument("--model-b", default="gpt-6.1-sol")
    parser.add_argument("--judge", default="gpt-6.2-astra")
    parser.add_argument("--proxy-url", default="http://127.0.0.1:18080/v1")
    parser.add_argument("--out-dir", default="runs/alpacaeval")
    parser.add_argument("--n-samples", type=int, default=200)
    args = parser.parse_args()

    t0 = time.perf_counter()
    summary = run_alpacaeval_audit(
        model_a=args.model_a,
        model_b=args.model_b,
        judge_model=args.judge,
        proxy_url=args.proxy_url,
        out_dir=REPO_ROOT / args.out_dir,
        n_samples=args.n_samples,
    )
    print(f"[AlpacaEval] DONE in {time.perf_counter()-t0:.1f}s:\n{json.dumps(summary, indent=2)}")


if __name__ == "__main__":
    main()
