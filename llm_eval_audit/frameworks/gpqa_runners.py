"""Official 5-Framework GPQA-Diamond Runners for Cross-Framework Consistency Auditing.

Runs the EXACT same 198 GPQA-Diamond questions (stratified by Biology / Chemistry / Physics)
through 5 official evaluation frameworks via our local Responses-to-Chat adapter proxy:
  1. Simple-evals (`openai/simple-evals` GPQAEval + ANSWER_PATTERN_MULTICHOICE)
  2. OpenBench (`openbench` + `inspect_ai` MCQEval + create_mcq_scorer)
  3. EvalScope (`evalscope.run.run_task` + GPQAAdapter)
  4. lm-evaluation-harness (`lm_eval.simple_evaluate` + gpqa_diamond_cot_zeroshot)
  5. OpenCompass (`opencompass` GPQADataset + PromptTemplate(gpqa_gen_4baadb) + OpenAISDK + first_option_postprocess + GPQAEvaluator)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import glob
import importlib
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from llm_eval_audit.datasets_loader import (
    ensure_gpqa_diamond_csv,
    load_gpqa_diamond_canonical,
    question_fingerprint,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _write_jsonl(path: Path, records: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _canonical_lookup() -> tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    rows = load_gpqa_diamond_canonical(REPO_ROOT / "data")
    by_fp = {r["fingerprint"]: r for r in rows}
    return rows, by_fp


def run_simple_evals_gpqa(
    model: str,
    proxy_url: str,
    out_dir: Path,
    limit: Optional[int] = None,
    max_workers: int = 12,
) -> List[Dict[str, Any]]:
    """Run official openai/simple-evals GPQA-Diamond prompt + native regex scorer."""
    vendor_dir = REPO_ROOT / ".vendor" / "simple-evals"
    if not vendor_dir.is_dir():
        raise FileNotFoundError(f"Missing official simple-evals at {vendor_dir}")

    # Import official simple-evals modules cleanly as a package
    if str(vendor_dir.parent) not in sys.path:
        sys.path.insert(0, str(vendor_dir.parent))

    # Load common.py and sampler directly using importlib to handle hyphenated dir name
    import importlib.util

    def _load_mod(name: str, filepath: Path):
        spec = importlib.util.spec_from_file_location(name, str(filepath))
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    se_pkg = type(sys)("simple_evals_pkg")
    se_pkg.__path__ = [str(vendor_dir)]  # type: ignore[attr-defined]
    sys.modules["simple_evals_pkg"] = se_pkg
    se_types = _load_mod("simple_evals_pkg.types", vendor_dir / "types.py")
    se_common = _load_mod("simple_evals_pkg.common", vendor_dir / "common.py")
    se_sampler_pkg = type(sys)("simple_evals_pkg.sampler")
    se_sampler_pkg.__path__ = [str(vendor_dir / "sampler")]  # type: ignore[attr-defined]
    sys.modules["simple_evals_pkg.sampler"] = se_sampler_pkg
    se_chat_sampler = _load_mod(
        "simple_evals_pkg.sampler.chat_completion_sampler",
        vendor_dir / "sampler" / "chat_completion_sampler.py",
    )

    os.environ["OPENAI_API_KEY"] = "local-proxy"
    os.environ["OPENAI_BASE_URL"] = proxy_url

    rows, _ = _canonical_lookup()
    if limit:
        rows = rows[:limit]

    # Exact permutation seed (random.Random(0)) from official simple-evals/gpqa_eval.py
    rng = random.Random(0)
    examples = [row | {"permutation": rng.sample(range(4), 4)} for row in rows]

    sampler = se_chat_sampler.ChatCompletionSampler(
        model=model,
        temperature=0.0,
        max_tokens=2048,
    )

    def _eval_one(row: Dict[str, Any]) -> Dict[str, Any]:
        choices = [
            row["Correct Answer"],
            row["Incorrect Answer 1"],
            row["Incorrect Answer 2"],
            row["Incorrect Answer 3"],
        ]
        choices = [choices[i] for i in row["permutation"]]
        correct_index = choices.index(row["Correct Answer"])
        correct_answer = "ABCD"[correct_index]
        choices_dict = dict(
            A=choices[0],
            B=choices[1],
            C=choices[2],
            D=choices[3],
            Question=row["Question"],
        )
        prompt_messages = [
            sampler._pack_message(
                content=se_common.format_multichoice_question(choices_dict),
                role="user",
            )
        ]
        sampler_resp = sampler(prompt_messages)
        response_text = sampler_resp.response_text
        match = re.search(se_common.ANSWER_PATTERN_MULTICHOICE, response_text)
        extracted = match.group(1).upper() if match else None
        return {
            "qid": row["qid"],
            "fingerprint": row["fingerprint"],
            "domain": row["domain"],
            "framework": "simple_evals",
            "model": model,
            "gold": correct_answer,
            "native_pred": extracted,
            "native_correct": extracted == correct_answer,
            "raw_response": response_text,
            "finish_reason": "stop",
            "prompt_template_id": "simple_evals_QUERY_TEMPLATE_MULTICHOICE",
        }

    records: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        records = list(pool.map(_eval_one, examples))

    records.sort(key=lambda r: r["qid"])
    _write_jsonl(out_dir / f"{model}" / "simple_evals.jsonl", records)
    return records


def run_openbench_gpqa(
    model: str,
    proxy_url: str,
    out_dir: Path,
    limit: Optional[int] = None,
    max_connections: int = 12,
) -> List[Dict[str, Any]]:
    """Run official OpenBench + Inspect AI MCQEval on GPQA-Diamond."""
    import inspect_ai._util.entrypoints as ep

    # Avoid triggering unrelated openbench._registry side-effect (tau2-bench git clone)
    ep._inspect_ai_eps_loaded_all = True

    from inspect_ai import Task, eval as inspect_eval
    from inspect_ai.dataset import MemoryDataset
    from inspect_ai.model import GenerateConfig, get_model
    from inspect_ai.solver import generate
    from openbench.evals.gpqa import record_to_mcq_sample
    from openbench.scorers.mcq import create_mcq_scorer

    os.environ["OPENAI_API_KEY"] = "local-proxy"
    os.environ["OPENAI_BASE_URL"] = proxy_url

    rows, _ = _canonical_lookup()
    if limit:
        rows = rows[:limit]

    samples = []
    for row in rows:
        s = record_to_mcq_sample(row)
        s.id = str(row["qid"])
        s.metadata = {
            **(s.metadata or {}),
            "qid": row["qid"],
            "fingerprint": row["fingerprint"],
            "domain": row["domain"],
        }
        samples.append(s)

    task = Task(
        name="openbench_gpqa_diamond",
        dataset=MemoryDataset(samples=samples, name="gpqa_diamond"),
        solver=[generate()],
        scorer=create_mcq_scorer()(),
        config=GenerateConfig(temperature=0.0, max_tokens=2048),
    )

    log_dir = out_dir / model / "openbench_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    import httpx

    inspect_model = get_model(
        f"openai/{model}",
        base_url=proxy_url,
        api_key="local-proxy",
        config=GenerateConfig(temperature=0.0, max_tokens=2048, timeout=180),
        responses_api=False,
        http_client=httpx.AsyncClient(timeout=180.0),
    )
    logs = inspect_eval(
        task,
        model=inspect_model,
        log_dir=str(log_dir),
        max_connections=max_connections,
        display="none",
    )
    eval_log = logs[0]
    records: List[Dict[str, Any]] = []
    for sample in eval_log.samples or []:
        qid = int(sample.metadata["qid"])
        score_obj = next(iter(sample.scores.values())) if sample.scores else None
        val = score_obj.value if score_obj else "I"
        native_ok = (val == "C") or (val == 1) or (val == 1.0)
        native_pred = str(score_obj.answer).strip().upper() if (score_obj and score_obj.answer) else None
        completion = sample.output.completion if sample.output else ""
        stop_reason = (
            str(sample.output.choices[0].stop_reason)
            if (sample.output and sample.output.choices and sample.output.choices[0].stop_reason)
            else "stop"
        )
        records.append(
            {
                "qid": qid,
                "fingerprint": sample.metadata["fingerprint"],
                "domain": sample.metadata["domain"],
                "framework": "openbench",
                "model": model,
                "gold": str(sample.target).strip().upper(),
                "native_pred": native_pred,
                "native_correct": bool(native_ok),
                "raw_response": completion,
                "finish_reason": stop_reason,
                "prompt_template_id": "openbench_MULTIPLE_CHOICE_PROMPT_TEMPLATE",
            }
        )

    records.sort(key=lambda r: r["qid"])
    _write_jsonl(out_dir / f"{model}" / "openbench.jsonl", records)
    return records


def run_evalscope_gpqa(
    model: str,
    proxy_url: str,
    out_dir: Path,
    limit: Optional[int] = None,
    batch_size: int = 12,
) -> List[Dict[str, Any]]:
    """Run official ModelScope EvalScope on GPQA-Diamond."""
    from evalscope.config import TaskConfig
    from evalscope.run import run_task

    rows, by_fp = _canonical_lookup()
    work_dir = out_dir / model / "evalscope_work"
    work_dir.mkdir(parents=True, exist_ok=True)

    task_cfg = TaskConfig(
        model=model,
        api_url=proxy_url,
        api_key="local-proxy",
        eval_type="openai_api",
        datasets=["gpqa_diamond"],
        limit=limit,
        eval_batch_size=batch_size,
        generation_config={"temperature": 0.0, "max_tokens": 2048},
        work_dir=str(work_dir),
        no_timestamp=True,
        enable_progress_tracker=False,
    )
    run_task(task_cfg=task_cfg)

    # Locate EvalScope review JSONL outputs
    review_files = sorted(glob.glob(str(work_dir / "**" / "reviews" / "**" / "*.jsonl"), recursive=True))
    if not review_files:
        review_files = sorted(glob.glob(str(work_dir / "**" / "*.jsonl"), recursive=True))
    if not review_files:
        raise RuntimeError(f"Could not find EvalScope review JSONL in {work_dir}")

    records: List[Dict[str, Any]] = []
    seen_qids = set()
    for rf in review_files:
        if "predictions" in rf and any("reviews" in x for x in review_files):
            continue
        with open(rf, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if not line.strip():
                    continue
                obj = json.loads(line)
                inp = str(obj.get("input", ""))
                if not inp and isinstance(obj.get("messages"), list):
                    for m in obj["messages"]:
                        if isinstance(m, dict) and m.get("role") == "user":
                            inp = str(m.get("content", ""))
                            break
                q_text = inp
                if "Question:" in inp and "Options:" in inp:
                    q_text = inp.split("Question:", 1)[1].split("Options:", 1)[0].strip()
                elif "Think step by step before answering." in inp and "\nA)" in inp:
                    q_text = inp.split("Think step by step before answering.", 1)[1].split("\nA)", 1)[0].strip()
                elif "Question:" in inp and "\nA)" in inp:
                    q_text = inp.split("Question:", 1)[1].split("\nA)", 1)[0].strip()
                fp = question_fingerprint(q_text)
                canon = by_fp.get(fp)
                if canon is None:
                    q_norm = " ".join(q_text.split())[:80]
                    for r in rows:
                        if q_norm and q_norm in " ".join(r["Question"].split()):
                            canon = r
                            break
                if canon is None and idx < len(rows):
                    canon = rows[idx]
                if canon is None or canon["qid"] in seen_qids:
                    continue
                seen_qids.add(canon["qid"])

                sample_score = obj.get("sample_score", {})
                score_d = sample_score.get("score", {}) if isinstance(sample_score, dict) else {}
                raw_resp = str(score_d.get("prediction") or score_d.get("completion") or obj.get("response") or "")
                extracted = score_d.get("extracted_prediction")
                native_pred = str(extracted).strip().upper() if extracted else None
                val = score_d.get("value", {})
                if isinstance(val, dict):
                    acc_val = float(next(iter(val.values()), 0.0))
                else:
                    acc_val = float(val or 0.0)
                raw_target = obj.get("target") or score_d.get("target") or ""
                if isinstance(raw_target, list):
                    raw_target = raw_target[0] if raw_target else ""
                gold = str(raw_target).strip().upper()
                records.append(
                    {
                        "qid": canon["qid"],
                        "fingerprint": canon["fingerprint"],
                        "domain": canon["domain"],
                        "framework": "evalscope",
                        "model": model,
                        "gold": gold,
                        "native_pred": native_pred,
                        "native_correct": acc_val >= 0.5,
                        "raw_response": raw_resp,
                        "finish_reason": "stop",
                        "prompt_template_id": "evalscope_SINGLE_ANSWER_COT",
                    }
                )

    records.sort(key=lambda r: r["qid"])
    _write_jsonl(out_dir / f"{model}" / "evalscope.jsonl", records)
    return records


def run_lmeval_gpqa(
    model: str,
    proxy_url: str,
    out_dir: Path,
    limit: Optional[int] = None,
    num_concurrent: int = 12,
) -> List[Dict[str, Any]]:
    """Run official EleutherAI lm-evaluation-harness on gpqa_diamond_cot_zeroshot."""
    import lm_eval
    from lm_eval.tasks import TaskManager

    ensure_gpqa_diamond_csv(REPO_ROOT / "data")
    rows, by_fp = _canonical_lookup()

    os.environ["OPENAI_API_KEY"] = "local-proxy"
    tm = TaskManager(include_path=str(REPO_ROOT / "configs" / "lm_eval_tasks"))

    prev_cwd = os.getcwd()
    try:
        os.chdir(REPO_ROOT)
        results = lm_eval.simple_evaluate(
            model="openai-chat-completions",
            model_args=(
                f"model={model},base_url={proxy_url}/chat/completions,"
                f"num_concurrent={num_concurrent},tokenized_requests=False,max_retries=5"
            ),
            tasks=["gpqa_diamond_cot_zeroshot_local"],
            task_manager=tm,
            limit=limit,
            log_samples=True,
            apply_chat_template=True,
        )
    finally:
        os.chdir(prev_cwd)

    task_samples = results["samples"]["gpqa_diamond_cot_zeroshot_local"]
    # lm-eval produces duplicate sample entries per filter (`strict-match` and `flexible-extract`).
    # Group by doc_id and keep BOTH strict-match and flexible-extract for rich auditing!
    by_doc: Dict[int, Dict[str, Any]] = {}
    for s in task_samples:
        doc_id = int(s["doc_id"])
        flt = s.get("filter", "flexible-extract")
        by_doc.setdefault(doc_id, {})[flt] = s

    records: List[Dict[str, Any]] = []
    for doc_id, flt_map in sorted(by_doc.items()):
        # Primary official filter: flexible-extract; also record strict-match!
        s_flex = flt_map.get("flexible-extract") or next(iter(flt_map.values()))
        s_strict = flt_map.get("strict-match")
        doc = s_flex["doc"]
        fp = question_fingerprint(doc["Question"])
        canon = by_fp.get(fp) or (rows[doc_id] if doc_id < len(rows) else None)
        assert canon is not None
        raw_resp = ""
        resps = s_flex.get("resps", [])
        if resps and resps[0]:
            raw_resp = str(resps[0][0])
        filt_pred = s_flex.get("filtered_resps", [None])[0]
        m_pred = re.search(r"([A-D])", str(filt_pred or ""), re.IGNORECASE)
        native_pred = m_pred.group(1).upper() if m_pred else None
        gold = str(doc.get("answer_letter") or re.sub(r"[^A-D]", "", str(s_flex["target"]))).upper()
        strict_ok = bool(s_strict["exact_match"] >= 0.5) if s_strict else None

        records.append(
            {
                "qid": canon["qid"],
                "fingerprint": canon["fingerprint"],
                "domain": canon["domain"],
                "framework": "lm_eval",
                "model": model,
                "gold": gold,
                "native_pred": native_pred,
                "native_correct": bool(s_flex["exact_match"] >= 0.5),
                "strict_match_correct": strict_ok,
                "raw_response": raw_resp,
                "finish_reason": "stop",
                "prompt_template_id": "lm_eval_gpqa_diamond_cot_zeroshot",
            }
        )

    records.sort(key=lambda r: r["qid"])
    _write_jsonl(out_dir / f"{model}" / "lm_eval.jsonl", records)
    return records


def run_opencompass_gpqa(
    model: str,
    proxy_url: str,
    out_dir: Path,
    limit: Optional[int] = None,
    max_workers: int = 12,
) -> List[Dict[str, Any]]:
    """Run official OpenCompass GPQADataset + gpqa_gen_4baadb prompt + OpenAISDK + first_option_postprocess."""
    from opencompass.datasets import GPQADataset, GPQAEvaluator
    from opencompass.models import OpenAISDK
    from opencompass.utils import first_option_postprocess

    ensure_gpqa_diamond_csv(REPO_ROOT / "data")
    rows, by_fp = _canonical_lookup()

    ds = GPQADataset.load(path=str(REPO_ROOT / "data"), name="gpqa_diamond.csv")
    items = list(ds)
    if limit:
        items = items[:limit]

    # Verbatim prompt template from official opencompass/configs/datasets/gpqa/gpqa_gen_4baadb.py
    oc_template = (
        "What is the correct answer to this question: {question}\n"
        "Choices:\n"
        "(A){A}\n"
        "(B){B}\n"
        "(C){C}\n"
        "(D){D}\n"
        'Format your response as follows: "The correct answer is (insert answer here)"'
    )

    os.environ["OPENAI_API_KEY"] = "local-proxy"
    oc_model = OpenAISDK(
        path=model,
        key="local-proxy",
        openai_api_base=proxy_url,
        meta_template=dict(
            round=[
                dict(role="HUMAN", api_role="HUMAN"),
                dict(role="BOT", api_role="BOT", generate=True),
            ]
        ),
        query_per_second=max_workers,
        max_workers=max_workers,
        retry=4,
        temperature=0.0,
        max_seq_len=16384,
    )

    prompts = [
        oc_template.format(
            question=it["question"],
            A=it["A"],
            B=it["B"],
            C=it["C"],
            D=it["D"],
        )
        for it in items
    ]
    raw_outputs = oc_model.generate(prompts, max_out_len=2048)

    preds = [first_option_postprocess(txt or "", options="ABCD") for txt in raw_outputs]
    refs = [it["answer"] for it in items]
    eval_res = GPQAEvaluator().score(preds, refs)
    details = eval_res["details"]

    records: List[Dict[str, Any]] = []
    for idx, (it, raw_txt, pred, det) in enumerate(zip(items, raw_outputs, preds, details)):
        fp = question_fingerprint(it["question"])
        canon = by_fp.get(fp) or rows[idx]
        native_pred = pred.strip().upper() if isinstance(pred, str) and pred.strip() else None
        records.append(
            {
                "qid": canon["qid"],
                "fingerprint": canon["fingerprint"],
                "domain": canon["domain"],
                "framework": "opencompass",
                "model": model,
                "gold": it["answer"].strip().upper(),
                "native_pred": native_pred,
                "native_correct": bool(det["correct"]),
                "raw_response": raw_txt or "",
                "finish_reason": "stop",
                "prompt_template_id": "opencompass_gpqa_gen_4baadb",
            }
        )

    records.sort(key=lambda r: r["qid"])
    _write_jsonl(out_dir / f"{model}" / "opencompass.jsonl", records)
    return records


RUNNERS = {
    "simple_evals": run_simple_evals_gpqa,
    "openbench": run_openbench_gpqa,
    "evalscope": run_evalscope_gpqa,
    "lm_eval": run_lmeval_gpqa,
    "opencompass": run_opencompass_gpqa,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 5 official frameworks on GPQA-Diamond")
    parser.add_argument("--model", required=True)
    parser.add_argument("--proxy-url", default="http://127.0.0.1:18080/v1")
    parser.add_argument("--out-dir", default="runs/gpqa")
    parser.add_argument("--frameworks", nargs="+", default=list(RUNNERS.keys()))
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    out_dir = REPO_ROOT / args.out_dir
    for fw in args.frameworks:
        t0 = time.perf_counter()
        print(f"[GPQA] Running {fw} for {args.model} (limit={args.limit})...", flush=True)
        recs = RUNNERS[fw](model=args.model, proxy_url=args.proxy_url, out_dir=out_dir, limit=args.limit)
        acc = sum(1 for r in recs if r["native_correct"]) / max(len(recs), 1) * 100.0
        dt = time.perf_counter() - t0
        print(f"[GPQA] DONE {fw} ({args.model}): n={len(recs)} | native_acc={acc:.2f}% | elapsed={dt:.1f}s", flush=True)


if __name__ == "__main__":
    main()
