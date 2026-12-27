"""Official EvalScope MMLU-Pro Life Science (Biology + Chemistry) Runner.

Evaluates frontier models (`gpt-6.3-astra` vs `gpt-6.1-sol`) on 400 stratified
10-option MMLU-Pro questions (200 Biology + 200 Chemistry) via official EvalScope,
computing per-subject accuracy, paired bootstrap 95% CI, and McNemar's test.
"""

from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path
from typing import Any, Dict, List

from llm_eval_audit.stats import mcnemar_test, paired_bootstrap_ci

REPO_ROOT = Path(__file__).resolve().parents[2]


def run_evalscope_mmlu_pro(
    model: str,
    proxy_url: str,
    out_dir: Path,
    limit_per_subject: int = 200,
    batch_size: int = 12,
) -> List[Dict[str, Any]]:
    """Run official EvalScope on MMLU-Pro Biology + Chemistry subsets."""
    from evalscope.config import TaskConfig
    from evalscope.run import run_task

    work_dir = out_dir / model / "evalscope_work"
    work_dir.mkdir(parents=True, exist_ok=True)

    task_cfg = TaskConfig(
        model=model,
        api_url=proxy_url,
        api_key="local-proxy",
        eval_type="openai_api",
        datasets=["mmlu_pro"],
        dataset_args={
            "mmlu_pro": {
                "subset_list": ["biology", "chemistry"],
                "few_shot_num": 0,
            }
        },
        limit=limit_per_subject,
        eval_batch_size=batch_size,
        generation_config={"temperature": 0.0, "max_tokens": 2048},
        work_dir=str(work_dir),
        no_timestamp=True,
        enable_progress_tracker=False,
    )
    run_task(task_cfg=task_cfg)

    review_files = sorted(glob.glob(str(work_dir / "**" / "reviews" / "**" / "*.jsonl"), recursive=True))
    records: List[Dict[str, Any]] = []
    for rf in review_files:
        subject = "biology" if "biology" in Path(rf).name.lower() else (
            "chemistry" if "chemistry" in Path(rf).name.lower() else "unknown"
        )
        with open(rf, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if not line.strip():
                    continue
                obj = json.loads(line)
                ss = obj.get("sample_score", {})
                sd = ss.get("score", {}) if isinstance(ss, dict) else {}
                val = sd.get("value", {})
                acc = float(next(iter(val.values()), 0.0)) if isinstance(val, dict) else float(val or 0.0)
                raw_target = obj.get("target") or sd.get("target") or ""
                if isinstance(raw_target, list):
                    raw_target = raw_target[0] if raw_target else ""
                records.append(
                    {
                        "item_key": f"{subject}_{obj.get('index', idx)}",
                        "subject": subject,
                        "model": model,
                        "gold": str(raw_target).strip().upper(),
                        "pred": str(sd.get("extracted_prediction") or "").strip().upper() or None,
                        "correct": acc >= 0.5,
                        "raw_response": str(sd.get("prediction") or sd.get("completion") or ""),
                    }
                )

    out_path = out_dir / model / "mmlu_pro_bio_chem.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return records


def summarize_mmlu_pro(
    recs_a: List[Dict[str, Any]],
    recs_b: List[Dict[str, Any]],
    model_a: str,
    model_b: str,
) -> Dict[str, Any]:
    """Compare two models on MMLU-Pro Bio+Chem with significance testing."""
    map_a = {r["item_key"]: r for r in recs_a}
    map_b = {r["item_key"]: r for r in recs_b}
    common_keys = sorted(set(map_a.keys()) & set(map_b.keys()))

    def _stats(keys: List[str]) -> Dict[str, Any]:
        ca = [bool(map_a[k]["correct"]) for k in keys]
        cb = [bool(map_b[k]["correct"]) for k in keys]
        boot = paired_bootstrap_ci([float(x) for x in ca], [float(x) for x in cb], seed=42)
        mcn = mcnemar_test(ca, cb)
        return {
            "n": len(keys),
            f"{model_a}_acc_pct": round(boot.mean_a * 100.0, 2),
            f"{model_b}_acc_pct": round(boot.mean_b * 100.0, 2),
            "delta_pp": round(boot.diff * 100.0, 2),
            "bootstrap_95_ci_pp": [round(boot.ci_low * 100.0, 2), round(boot.ci_high * 100.0, 2)],
            "bootstrap_p_value": boot.p_value_two_sided,
            "mcnemar_p_value": mcn.p_value,
            "mcnemar_method": mcn.method,
            "discordant": {"a_only": mcn.n_a_only, "b_only": mcn.n_b_only},
        }

    bio_keys = [k for k in common_keys if k.startswith("biology_")]
    chem_keys = [k for k in common_keys if k.startswith("chemistry_")]
    return {
        "benchmark": "MMLU-Pro (Biology + Chemistry)",
        "framework": "EvalScope",
        "overall": _stats(common_keys),
        "by_subject": {
            "biology": _stats(bio_keys),
            "chemistry": _stats(chem_keys),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EvalScope MMLU-Pro Bio+Chem benchmark")
    parser.add_argument("--models", nargs="+", default=["gpt-6.3-astra", "gpt-6.1-sol"])
    parser.add_argument("--proxy-url", default="http://127.0.0.1:18080/v1")
    parser.add_argument("--out-dir", default="runs/mmlu_pro")
    parser.add_argument("--limit-per-subject", type=int, default=200)
    args = parser.parse_args()

    out_dir = REPO_ROOT / args.out_dir
    all_recs: Dict[str, List[Dict[str, Any]]] = {}
    for m in args.models:
        t0 = time.perf_counter()
        print(f"[MMLU-Pro] Running EvalScope for {m} ({args.limit_per_subject}/subject)...", flush=True)
        recs = run_evalscope_mmlu_pro(m, args.proxy_url, out_dir, limit_per_subject=args.limit_per_subject)
        all_recs[m] = recs
        acc = sum(1 for r in recs if r["correct"]) / max(len(recs), 1) * 100.0
        print(f"[MMLU-Pro] DONE {m}: n={len(recs)} | acc={acc:.2f}% | elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    if len(args.models) >= 2:
        summary = summarize_mmlu_pro(all_recs[args.models[0]], all_recs[args.models[1]], args.models[0], args.models[1])
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print("[MMLU-Pro] Summary:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
