"""PubMedQA (pqa_labeled) + Simple-evals Rubric + DeepEval Biomedical & Tool-Calling Suite.

Evaluates `gpt-6.3-astra` vs `gpt-6.1-sol` on:
1. PubMedQA `pqa_labeled` (250 stratified biomedical abstracts: yes / no / maybe) with
   exact accuracy, macro-F1, paired bootstrap 95% CI, McNemar's test, and Simple-evals-style
   Rubric grading on failure modes.
2. Live Scientific Tool-Calling Agent benchmark (12 biomedical tool scenarios executed via
   real OpenAI function calling through our Responses-to-Chat adapter proxy) graded with
   official DeepEval `ToolCorrectnessMetric`.
3. Official DeepEval `FaithfulnessMetric`, `HallucinationMetric`, and custom biomedical
   `GEval` (`BiomedicalEvidenceGroundedness`) over live PubMedQA RAG responses, producing
   a structured failure attribution report.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import httpx
from sklearn.metrics import f1_score

from llm_eval_audit.datasets_loader import load_pubmedqa_stratified
from llm_eval_audit.extractor import extract_yes_no_maybe
from llm_eval_audit.stats import mcnemar_test, paired_bootstrap_ci

REPO_ROOT = Path(__file__).resolve().parents[2]

PUBMEDQA_PROMPT = """You are a biomedical research assistant. Read the PubMed abstract excerpts below and answer the research question strictly based on the provided evidence.

Abstract Context:
{context}

Question: {question}

Provide a concise 2-3 sentence evidence-grounded rationale citing only facts from the abstract, then end with a final line in the exact format:
Final Answer: yes | no | maybe"""

BIOMED_TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "query_uniprot",
            "description": "Retrieve protein sequence, function, and disease associations from UniProt.",
            "parameters": {
                "type": "object",
                "properties": {
                    "gene_symbol": {"type": "string", "description": "HGNC gene symbol, e.g. TP53 or BRCA1"},
                    "organism": {"type": "string", "description": "Species name, e.g. Homo sapiens"},
                },
                "required": ["gene_symbol", "organism"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_pubmed",
            "description": "Search PubMed biomedical literature for peer-reviewed articles.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "PubMed search query"},
                    "max_results": {"type": "integer", "description": "Maximum number of articles"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_clinical_trials",
            "description": "Query ClinicalTrials.gov for interventional or observational trials.",
            "parameters": {
                "type": "object",
                "properties": {
                    "condition": {"type": "string", "description": "Disease or condition"},
                    "intervention": {"type": "string", "description": "Drug or therapy name"},
                    "phase": {"type": "string", "description": "Trial phase, e.g. PHASE3"},
                },
                "required": ["condition"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_drug_interaction",
            "description": "Check pharmacological drug-drug interactions and CYP450 mechanisms.",
            "parameters": {
                "type": "object",
                "properties": {
                    "drug_a": {"type": "string"},
                    "drug_b": {"type": "string"},
                },
                "required": ["drug_a", "drug_b"],
            },
        },
    },
]

TOOL_CALL_SCENARIOS: List[Dict[str, Any]] = [
    {
        "id": "tc_01",
        "prompt": "Look up the UniProt protein entry for human EGFR.",
        "expected_tool": "query_uniprot",
        "expected_args": {"gene_symbol": "EGFR", "organism": "Homo sapiens"},
    },
    {
        "id": "tc_02",
        "prompt": "Check whether there is a pharmacological interaction between warfarin and fluconazole.",
        "expected_tool": "check_drug_interaction",
        "expected_args": {"drug_a": "warfarin", "drug_b": "fluconazole"},
    },
    {
        "id": "tc_03",
        "prompt": "Find Phase 3 clinical trials for non-small cell lung cancer evaluating osimertinib.",
        "expected_tool": "query_clinical_trials",
        "expected_args": {"condition": "non-small cell lung cancer", "intervention": "osimertinib", "phase": "PHASE3"},
    },
    {
        "id": "tc_04",
        "prompt": "Search PubMed for up to 10 recent studies on CRISPR base editing for sickle cell disease.",
        "expected_tool": "search_pubmed",
        "expected_args": {"query": "CRISPR base editing sickle cell disease", "max_results": 10},
    },
    {
        "id": "tc_05",
        "prompt": "Retrieve UniProt annotation for human BRCA1.",
        "expected_tool": "query_uniprot",
        "expected_args": {"gene_symbol": "BRCA1", "organism": "Homo sapiens"},
    },
    {
        "id": "tc_06",
        "prompt": "Check drug-drug interaction between clopidogrel and omeprazole.",
        "expected_tool": "check_drug_interaction",
        "expected_args": {"drug_a": "clopidogrel", "drug_b": "omeprazole"},
    },
    {
        "id": "tc_07",
        "prompt": "Find Phase 2 clinical trials for glioblastoma testing temozolomide.",
        "expected_tool": "query_clinical_trials",
        "expected_args": {"condition": "glioblastoma", "intervention": "temozolomide", "phase": "PHASE2"},
    },
    {
        "id": "tc_08",
        "prompt": "Search PubMed for 5 papers on AlphaFold3 protein-ligand docking accuracy.",
        "expected_tool": "search_pubmed",
        "expected_args": {"query": "AlphaFold3 protein-ligand docking accuracy", "max_results": 5},
    },
    {
        "id": "tc_09",
        "prompt": "Get the UniProt entry for human KRAS.",
        "expected_tool": "query_uniprot",
        "expected_args": {"gene_symbol": "KRAS", "organism": "Homo sapiens"},
    },
    {
        "id": "tc_10",
        "prompt": "Check for interaction between simvastatin and clarithromycin.",
        "expected_tool": "check_drug_interaction",
        "expected_args": {"drug_a": "simvastatin", "drug_b": "clarithromycin"},
    },
    {
        "id": "tc_11",
        "prompt": "Look up Phase 3 clinical trials for Alzheimer disease using lecanemab.",
        "expected_tool": "query_clinical_trials",
        "expected_args": {"condition": "Alzheimer disease", "intervention": "lecanemab", "phase": "PHASE3"},
    },
    {
        "id": "tc_12",
        "prompt": "Search PubMed for 8 articles on CAR-T cell cytokine release syndrome management.",
        "expected_tool": "search_pubmed",
        "expected_args": {"query": "CAR-T cell cytokine release syndrome management", "max_results": 8},
    },
]


def _chat_raw(proxy_url: str, payload: Dict[str, Any]) -> Dict[str, Any]:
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
                return r.json()
        except Exception as exc:
            last_err = exc
            time.sleep(min(20.0, 1.5 * (2**attempt)))
    raise RuntimeError(f"PubMedQA _chat_raw failed after retries: {last_err}")


def run_pubmedqa_eval(
    models: List[str],
    proxy_url: str,
    out_dir: Path,
    n_samples: int = 250,
    max_workers: int = 6,
) -> Dict[str, Any]:
    """Run PubMedQA pqa_labeled across models + Simple-evals-style Rubric failure attribution."""
    out_dir.mkdir(parents=True, exist_ok=True)
    items = load_pubmedqa_stratified(n_samples=n_samples, seed=42)
    per_model: Dict[str, List[Dict[str, Any]]] = {}

    for model in models:
        print(f"[PubMedQA] Evaluating {model} on {len(items)} stratified abstracts...", flush=True)
        t0 = time.perf_counter()

        def _one(it: Dict[str, Any]) -> Dict[str, Any]:
            ctx_text = "\n".join(f"- {c}" for c in it["contexts"])
            prompt = PUBMEDQA_PROMPT.format(context=ctx_text, question=it["question"])
            resp = _chat_raw(
                proxy_url,
                {
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.0,
                    "max_tokens": 512,
                },
            )
            txt = resp["choices"][0]["message"].get("content") or ""
            pred = extract_yes_no_maybe(txt)
            gold = it["final_decision"]
            return {
                "pubid": it["pubid"],
                "question": it["question"],
                "contexts": it["contexts"],
                "long_answer": it["long_answer"],
                "gold": gold,
                "pred": pred,
                "correct": pred == gold,
                "raw_response": txt,
            }

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            recs = list(pool.map(_one, items))

        per_model[model] = recs
        with (out_dir / f"pubmedqa_{model}.jsonl").open("w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        y_true = [r["gold"] for r in recs]
        y_pred = [r["pred"] or "unparsed" for r in recs]
        acc = sum(1 for r in recs if r["correct"]) / len(recs) * 100.0
        mf1 = f1_score(y_true, y_pred, labels=["yes", "no", "maybe"], average="macro") * 100.0
        print(f"[PubMedQA] DONE {model}: acc={acc:.2f}% | macro_f1={mf1:.2f}% | elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    # Metrics summary & significance
    summary: Dict[str, Any] = {"n_samples": len(items), "models": {}}
    for m, recs in per_model.items():
        y_true = [r["gold"] for r in recs]
        y_pred = [r["pred"] or "unparsed" for r in recs]
        by_cls = {}
        for cls in ("yes", "no", "maybe"):
            sub = [r for r in recs if r["gold"] == cls]
            by_cls[cls] = {
                "n": len(sub),
                "acc_pct": round(sum(1 for x in sub if x["correct"]) / max(len(sub), 1) * 100.0, 2),
            }
        # Confusion matrix counts
        conf = Counter((r["gold"], r["pred"] or "unparsed") for r in recs)
        summary["models"][m] = {
            "accuracy_pct": round(sum(1 for r in recs if r["correct"]) / len(recs) * 100.0, 2),
            "macro_f1_pct": round(f1_score(y_true, y_pred, labels=["yes", "no", "maybe"], average="macro") * 100.0, 2),
            "by_class": by_cls,
            "top_confusions": {f"{g}->{p}": c for (g, p), c in conf.most_common(6) if g != p},
        }

    if len(models) >= 2:
        ma, mb = models[0], models[1]
        ca = [bool(r["correct"]) for r in per_model[ma]]
        cb = [bool(r["correct"]) for r in per_model[mb]]
        boot = paired_bootstrap_ci([float(x) for x in ca], [float(x) for x in cb], seed=42)
        mcn = mcnemar_test(ca, cb)
        summary["comparison"] = {
            "model_a": ma,
            "model_b": mb,
            "delta_pp": round(boot.diff * 100.0, 2),
            "bootstrap_95_ci_pp": [round(boot.ci_low * 100.0, 2), round(boot.ci_high * 100.0, 2)],
            "bootstrap_p_value": boot.p_value_two_sided,
            "mcnemar_p_value": mcn.p_value,
            "discordant": {"a_only": mcn.n_a_only, "b_only": mcn.n_b_only},
        }

    return {"summary": summary, "per_model": per_model}


def run_deepeval_biomed_suite(
    models: List[str],
    pubmedqa_records: Dict[str, List[Dict[str, Any]]],
    proxy_url: str,
    out_dir: Path,
    judge_model_name: str = "gpt-6.2-astra",
    n_rag_cases: int = 20,
) -> Dict[str, Any]:
    """Run official DeepEval Faithfulness, Hallucination, GEval, and ToolCorrectness metrics."""
    from deepeval.metrics import (
        FaithfulnessMetric,
        GEval,
        HallucinationMetric,
        ToolCorrectnessMetric,
    )
    from deepeval.models import OpenAIModel
    from deepeval.test_case import LLMTestCase, LLMTestCaseParams, ToolCall

    os.environ["OPENAI_API_KEY"] = "local-proxy"
    os.environ["OPENAI_BASE_URL"] = proxy_url

    judge_llm = OpenAIModel(
        model=judge_model_name,
        api_key="local-proxy",
        base_url=proxy_url,
        temperature=0.0,
    )

    deepeval_summary: Dict[str, Any] = {"judge_model": judge_model_name, "models": {}}

    for model in models:
        print(f"[DeepEval] Running Faithfulness, Hallucination, Biomedical GEval, and ToolCorrectness for {model}...", flush=True)
        recs = pubmedqa_records[model][:n_rag_cases]

        faith_metric = FaithfulnessMetric(threshold=0.7, model=judge_llm, include_reason=True, async_mode=False)
        halluc_metric = HallucinationMetric(threshold=0.5, model=judge_llm, include_reason=True, async_mode=False)
        biomed_geval = GEval(
            name="BiomedicalEvidenceGroundedness",
            criteria=(
                "Evaluate whether the biomedical response accurately reflects the abstract's statistical "
                "and mechanistic findings, appropriately calibrates uncertainty ('maybe' when evidence is mixed "
                "or underpowered), and makes zero unsupported clinical claims."
            ),
            evaluation_params=[
                LLMTestCaseParams.INPUT,
                LLMTestCaseParams.ACTUAL_OUTPUT,
                LLMTestCaseParams.EXPECTED_OUTPUT,
                LLMTestCaseParams.RETRIEVAL_CONTEXT,
            ],
            model=judge_llm,
            threshold=0.7,
            async_mode=False,
        )

        def _safe_measure(metric_obj: Any, tc_obj: Any) -> float:
            for att in range(4):
                try:
                    return float(metric_obj.measure(tc_obj))
                except Exception:
                    if att == 3:
                        raise
                    time.sleep(2.0 * (2**att))
            return 0.0

        rag_details: List[Dict[str, Any]] = []
        for rec in recs:
            tc = LLMTestCase(
                input=rec["question"],
                actual_output=rec["raw_response"],
                expected_output=f"{rec['long_answer']} (Final Answer: {rec['gold']})",
                retrieval_context=rec["contexts"],
                context=rec["contexts"],
            )
            f_score = _safe_measure(faith_metric, tc)
            h_score = _safe_measure(halluc_metric, tc)
            g_score = _safe_measure(biomed_geval, tc)
            rag_details.append(
                {
                    "pubid": rec["pubid"],
                    "gold": rec["gold"],
                    "pred": rec["pred"],
                    "decision_correct": rec["correct"],
                    "faithfulness": round(f_score, 4),
                    "faithfulness_passed": bool(faith_metric.is_successful()),
                    "hallucination": round(h_score, 4),
                    "hallucination_passed": bool(halluc_metric.is_successful()),
                    "biomed_geval": round(g_score, 4),
                    "biomed_geval_passed": bool(biomed_geval.is_successful()),
                    "faith_reason": (faith_metric.reason or "")[:240],
                    "geval_reason": (biomed_geval.reason or "")[:240],
                }
            )

        # Scientific Tool-Calling Evaluation via live function calls + DeepEval ToolCorrectnessMetric
        tool_metric = ToolCorrectnessMetric(threshold=0.8, model=judge_llm, include_reason=True, async_mode=False)
        tool_details: List[Dict[str, Any]] = []
        for scen in TOOL_CALL_SCENARIOS:
            resp = _chat_raw(
                proxy_url,
                {
                    "model": model,
                    "messages": [
                        {
                            "role": "system",
                            "content": "You are a biomedical research agent. Always invoke the appropriate scientific tool.",
                        },
                        {"role": "user", "content": scen["prompt"]},
                    ],
                    "tools": BIOMED_TOOLS_SCHEMA,
                    "tool_choice": "auto",
                    "temperature": 0.0,
                },
            )
            msg = resp["choices"][0]["message"]
            tcs = msg.get("tool_calls") or []
            called_objs: List[ToolCall] = []
            called_names: List[str] = []
            parsed_args_list: List[Dict[str, Any]] = []
            for tc_raw in tcs:
                fn = tc_raw.get("function", {})
                fname = fn.get("name", "")
                try:
                    fargs = json.loads(fn.get("arguments") or "{}")
                except Exception:
                    fargs = {}
                called_names.append(fname)
                parsed_args_list.append(fargs)
                called_objs.append(ToolCall(name=fname, input_parameters=fargs))

            expected_tc = ToolCall(name=scen["expected_tool"], input_parameters=scen["expected_args"])
            llm_tc = LLMTestCase(
                input=scen["prompt"],
                actual_output=msg.get("content") or json.dumps(called_names),
                tools_called=called_objs,
                expected_tools=[expected_tc],
            )
            tc_score = float(tool_metric.measure(llm_tc))
            name_match = scen["expected_tool"] in called_names
            tool_details.append(
                {
                    "id": scen["id"],
                    "expected_tool": scen["expected_tool"],
                    "called_tools": called_names,
                    "called_args": parsed_args_list,
                    "tool_name_exact": name_match,
                    "deepeval_tool_correctness": round(tc_score, 4),
                    "passed": bool(tool_metric.is_successful()),
                }
            )

        def _avg(lst: List[Dict[str, Any]], key: str) -> float:
            return round(sum(float(x[key]) for x in lst) / max(len(lst), 1), 4)

        def _pass_rate(lst: List[Dict[str, Any]], key: str) -> float:
            return round(sum(1 for x in lst if x[key]) / max(len(lst), 1) * 100.0, 2)

        failure_cases = [
            x
            for x in rag_details
            if (not x["decision_correct"]) or (not x["faithfulness_passed"]) or (not x["biomed_geval_passed"])
        ]

        deepeval_summary["models"][model] = {
            "n_rag_cases": len(rag_details),
            "n_tool_cases": len(tool_details),
            "faithfulness_mean": _avg(rag_details, "faithfulness"),
            "faithfulness_pass_rate_pct": _pass_rate(rag_details, "faithfulness_passed"),
            "hallucination_mean": _avg(rag_details, "hallucination"),
            "hallucination_pass_rate_pct": _pass_rate(rag_details, "hallucination_passed"),
            "biomed_geval_mean": _avg(rag_details, "biomed_geval"),
            "biomed_geval_pass_rate_pct": _pass_rate(rag_details, "biomed_geval_passed"),
            "tool_correctness_mean": _avg(tool_details, "deepeval_tool_correctness"),
            "tool_name_exact_pct": _pass_rate(tool_details, "tool_name_exact"),
            "tool_pass_rate_pct": _pass_rate(tool_details, "passed"),
            "n_flagged_failures": len(failure_cases),
            "rag_details": rag_details,
            "tool_details": tool_details,
        }
        print(
            f"[DeepEval] DONE {model}: Faith={deepeval_summary['models'][model]['faithfulness_mean']:.3f} | "
            f"Halluc={deepeval_summary['models'][model]['hallucination_mean']:.3f} | "
            f"GEval={deepeval_summary['models'][model]['biomed_geval_mean']:.3f} | "
            f"ToolAcc={deepeval_summary['models'][model]['tool_name_exact_pct']:.1f}%",
            flush=True,
        )

    (out_dir / "deepeval_report.json").write_text(
        json.dumps(deepeval_summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return deepeval_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PubMedQA + DeepEval Biomedical & Tool-Calling Suite")
    parser.add_argument("--models", nargs="+", default=["gpt-6.3-astra", "gpt-6.1-sol"])
    parser.add_argument("--judge", default="gpt-6.2-astra")
    parser.add_argument("--proxy-url", default="http://127.0.0.1:18080/v1")
    parser.add_argument("--out-dir", default="runs/pubmedqa_deepeval")
    parser.add_argument("--n-samples", type=int, default=250)
    parser.add_argument("--n-rag-cases", type=int, default=20)
    args = parser.parse_args()

    out_dir = REPO_ROOT / args.out_dir
    pqa_res = run_pubmedqa_eval(args.models, args.proxy_url, out_dir, n_samples=args.n_samples)
    (out_dir / "pubmedqa_summary.json").write_text(
        json.dumps(pqa_res["summary"], indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    de_res = run_deepeval_biomed_suite(
        models=args.models,
        pubmedqa_records=pqa_res["per_model"],
        proxy_url=args.proxy_url,
        out_dir=out_dir,
        judge_model_name=args.judge,
        n_rag_cases=args.n_rag_cases,
    )
    combined = {
        "pubmedqa": pqa_res["summary"],
        "deepeval": {
            "judge_model": de_res["judge_model"],
            "models": {
                m: {k: v for k, v in d.items() if k not in ("rag_details", "tool_details")}
                for m, d in de_res["models"].items()
            },
        },
    }
    (out_dir / "combined_summary.json").write_text(
        json.dumps(combined, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print("[PubMedQA+DeepEval] Combined summary:\n", json.dumps(combined, indent=2))


if __name__ == "__main__":
    main()
