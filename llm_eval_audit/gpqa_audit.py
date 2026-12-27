"""Cross-Framework Consistency Audit & Harmonizer Analysis for GPQA-Diamond (N=198).

Enforces strict item alignment across frameworks:
- Rejects or reports duplicate qids within a framework.
- Verifies exact question SHA-256 fingerprint equality across all frameworks for every qid.
- Validates strict boolean `native_correct` schema and passes `valid_choices` & `finish_reason`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

from llm_eval_audit.extractor import (
    extract_mcq_answer,
    summarize_harmonization,
)
from llm_eval_audit.stats import (
    fleiss_kappa_binary,
    mcnemar_test,
    paired_bootstrap_ci,
    pairwise_disagreement_matrix,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _index_and_validate_framework(
    records: List[Dict[str, Any]], framework: str
) -> tuple[Dict[int, Dict[str, Any]], List[int]]:
    indexed: Dict[int, Dict[str, Any]] = {}
    duplicates: List[int] = []
    for rec in records:
        if "qid" not in rec:
            raise ValueError(f"[{framework}] Missing 'qid' field in record.")
        if "native_correct" not in rec or not isinstance(rec["native_correct"], bool):
            raise TypeError(
                f"[{framework}] Record qid={rec.get('qid')} missing strict boolean 'native_correct'."
            )
        qid = int(rec["qid"])
        if qid in indexed:
            duplicates.append(qid)
            continue
        indexed[qid] = rec
    return indexed, duplicates


def _normalize_domain(domain: str) -> str:
    d = (domain or "Unknown").strip().lower()
    if "bio" in d:
        return "Biology"
    if "chem" in d:
        return "Chemistry"
    if "phys" in d:
        return "Physics"
    return domain.strip() or "Unknown"


def audit_model_across_frameworks(
    model_dir: Path,
    frameworks: List[str],
    valid_choices: Sequence[str] = ("A", "B", "C", "D"),
) -> Dict[str, Any]:
    """Run full cross-framework consistency, significance, and harmonization audit for one model."""
    by_fw: Dict[str, Dict[int, Dict[str, Any]]] = {}
    duplicates_by_fw: Dict[str, List[int]] = {}
    raw_counts_by_fw: Dict[str, int] = {}

    for fw in frameworks:
        p = model_dir / f"{fw}.jsonl"
        if not p.is_file():
            continue
        recs = _load_jsonl(p)
        raw_counts_by_fw[fw] = len(recs)
        indexed, dups = _index_and_validate_framework(recs, fw)
        by_fw[fw] = indexed
        duplicates_by_fw[fw] = dups

    present_fws = [fw for fw in frameworks if fw in by_fw]
    if not present_fws:
        raise FileNotFoundError(f"No framework JSONL files found in {model_dir}")

    all_qids = set.union(*(set(by_fw[fw].keys()) for fw in present_fws))
    common_qids = sorted(set.intersection(*(set(by_fw[fw].keys()) for fw in present_fws)))
    missing_by_fw = {
        fw: sorted(all_qids - set(by_fw[fw].keys())) for fw in present_fws
    }

    # Verify exact SHA-256 fingerprint alignment across all frameworks (fail-closed on missing or mismatched!)
    fingerprint_mismatches: List[Dict[str, Any]] = []
    for qid in common_qids:
        fps = {fw: by_fw[fw][qid].get("fingerprint") for fw in present_fws}
        if any(not isinstance(v, str) or not v.strip() for v in fps.values()):
            fingerprint_mismatches.append({"qid": qid, "reason": "missing_fingerprint", "fingerprints": fps})
            continue
        if len(set(fps.values())) > 1:
            fingerprint_mismatches.append({"qid": qid, "reason": "mismatch", "fingerprints": fps})
    if fingerprint_mismatches:
        raise ValueError(
            f"Cross-framework question fingerprint verification failed on {len(fingerprint_mismatches)} items: "
            f"{fingerprint_mismatches[:3]}"
        )

    per_item_audits: List[Dict[str, Any]] = []
    for qid in common_qids:
        domain = _normalize_domain(str(by_fw[present_fws[0]][qid].get("domain", "Unknown")))
        item_map: Dict[str, Dict[str, Any]] = {}
        for fw in present_fws:
            rec = by_fw[fw][qid]
            raw = str(rec.get("raw_response") or "")
            gold = str(rec.get("gold") or "").strip().upper()
            rec_choices = rec.get("valid_choices") or valid_choices
            ext = extract_mcq_answer(
                raw,
                valid_choices=rec_choices,
                finish_reason=rec.get("finish_reason"),
            )
            harm_ok = ext.answer == gold
            item_map[fw] = {
                "gold": gold,
                "native_pred": rec.get("native_pred"),
                "native_correct": rec["native_correct"],
                "harmonized_pred": ext.answer,
                "harmonized_correct": harm_ok,
                "extractor_method": ext.method,
                "ambiguous": ext.ambiguous,
                "truncated_suspect": ext.truncated_suspect,
            }

        native_vals = {fw: item_map[fw]["native_correct"] for fw in present_fws}
        harm_vals = {fw: item_map[fw]["harmonized_correct"] for fw in present_fws}
        extraction_miss_fws = [
            fw
            for fw in present_fws
            if item_map[fw]["native_pred"] != item_map[fw]["harmonized_pred"]
            and (
                item_map[fw]["native_correct"] != item_map[fw]["harmonized_correct"]
                or item_map[fw]["native_pred"] is None
            )
        ]
        trunc_fws = [
            fw
            for fw in present_fws
            if item_map[fw]["truncated_suspect"] and item_map[fw]["harmonized_pred"] is None
        ]

        if len(set(native_vals.values())) <= 1:
            cause = "unanimous_native"
        elif len(set(harm_vals.values())) <= 1:
            cause = "regex_extraction_miss"
        elif trunc_fws:
            cause = "cot_truncation"
        elif extraction_miss_fws:
            cause = "mixed_extraction_and_prompt"
        else:
            cause = "prompt_template_sensitivity"

        per_item_audits.append(
            {
                "qid": qid,
                "domain": domain,
                "cause": cause,
                "native_correct": native_vals,
                "harmonized_correct": harm_vals,
                "extraction_miss_frameworks": extraction_miss_fws,
                "truncation_frameworks": trunc_fws,
            }
        )

    harm_summary = summarize_harmonization(per_item_audits, present_fws)

    native_bools = {fw: [it["native_correct"][fw] for it in per_item_audits] for fw in present_fws}
    harm_bools = {fw: [it["harmonized_correct"][fw] for it in per_item_audits] for fw in present_fws}

    pairwise_tests: Dict[str, Any] = {}
    for i, fw1 in enumerate(present_fws):
        for fw2 in present_fws[i + 1 :]:
            mcn_n = mcnemar_test(native_bools[fw1], native_bools[fw2])
            boot_n = paired_bootstrap_ci(
                [float(x) for x in native_bools[fw1]],
                [float(x) for x in native_bools[fw2]],
                seed=42,
            )
            mcn_h = mcnemar_test(harm_bools[fw1], harm_bools[fw2])
            pairwise_tests[f"{fw1}_vs_{fw2}"] = {
                "native_delta_pp": round(boot_n.diff * 100.0, 2),
                "native_bootstrap_95_ci_pp": [round(boot_n.ci_low * 100.0, 2), round(boot_n.ci_high * 100.0, 2)],
                "native_perm_p": boot_n.p_value_two_sided,
                "native_mcnemar_p": mcn_n.p_value,
                "native_discordant": {"fw1_only": mcn_n.n_a_only, "fw2_only": mcn_n.n_b_only},
                "harmonized_mcnemar_p": mcn_h.p_value,
            }

    by_domain: Dict[str, Any] = {}
    for dom in ("Biology", "Chemistry", "Physics"):
        sub = [it for it in per_item_audits if it["domain"] == dom]
        if not sub:
            continue
        by_domain[dom] = {
            "n": len(sub),
            "native_acc_pct": {
                fw: round(sum(1 for x in sub if x["native_correct"][fw]) / len(sub) * 100.0, 2)
                for fw in present_fws
            },
            "harmonized_acc_pct": {
                fw: round(sum(1 for x in sub if x["harmonized_correct"][fw]) / len(sub) * 100.0, 2)
                for fw in present_fws
            },
        }

    lm_eval_strict_audit = None
    if "lm_eval" in by_fw:
        strict_vals = [by_fw["lm_eval"][qid].get("strict_match_correct") for qid in common_qids]
        if any(v is not None for v in strict_vals):
            strict_ok = sum(1 for v in strict_vals if v)
            flex_ok = sum(1 for x in native_bools["lm_eval"] if x)
            harm_ok = sum(1 for x in harm_bools["lm_eval"] if x)
            n = len(common_qids)
            lm_eval_strict_audit = {
                "n": n,
                "strict_match_acc_pct": round(strict_ok / n * 100.0, 2),
                "flexible_extract_acc_pct": round(flex_ok / n * 100.0, 2),
                "harmonized_acc_pct": round(harm_ok / n * 100.0, 2),
                "strict_to_harmonized_gain_pp": round((harm_ok - strict_ok) / n * 100.0, 2),
            }

    recovered_by_fw = {
        fw: {
            "native_correct": sum(1 for x in native_bools[fw] if x),
            "harmonized_correct": sum(1 for x in harm_bools[fw] if x),
            "recovered_items": sum(
                1 for n_ok, h_ok in zip(native_bools[fw], harm_bools[fw]) if (not n_ok) and h_ok
            ),
            "native_unparsed": sum(1 for qid in common_qids if not by_fw[fw][qid].get("native_pred")),
        }
        for fw in present_fws
    }

    return {
        "model": model_dir.name,
        "frameworks": present_fws,
        "n_items": len(common_qids),
        "alignment_check": {
            "fingerprint_verified": True,
            "raw_counts": raw_counts_by_fw,
            "duplicate_qids": {fw: dups for fw, dups in duplicates_by_fw.items() if dups},
            "missing_qids": {fw: miss for fw, miss in missing_by_fw.items() if miss},
        },
        "harmonization": harm_summary,
        "fleiss_kappa_native": fleiss_kappa_binary(native_bools) if len(present_fws) >= 2 else None,
        "fleiss_kappa_harmonized": fleiss_kappa_binary(harm_bools) if len(present_fws) >= 2 else None,
        "disagreement_matrix_native_pct": pairwise_disagreement_matrix(native_bools),
        "disagreement_matrix_harmonized_pct": pairwise_disagreement_matrix(harm_bools),
        "pairwise_significance": pairwise_tests,
        "by_domain": by_domain,
        "recovered_by_framework": recovered_by_fw,
        "lm_eval_filter_audit": lm_eval_strict_audit,
    }


def compare_models_on_gpqa(
    gpqa_dir: Path,
    model_a: str,
    model_b: str,
    framework: str = "evalscope",
    valid_choices: Sequence[str] = ("A", "B", "C", "D"),
) -> Dict[str, Any]:
    """Paired model comparison on GPQA-Diamond with strict fingerprint alignment."""
    ra, _ = _index_and_validate_framework(_load_jsonl(gpqa_dir / model_a / f"{framework}.jsonl"), model_a)
    rb, _ = _index_and_validate_framework(_load_jsonl(gpqa_dir / model_b / f"{framework}.jsonl"), model_b)
    if set(ra.keys()) != set(rb.keys()):
        raise ValueError(
            f"QID set mismatch between {model_a} ({len(ra)}) and {model_b} ({len(rb)}) on {framework}"
        )
    qids = sorted(ra.keys())
    for q in qids:
        fa = ra[q].get("fingerprint")
        fb = rb[q].get("fingerprint")
        if not fa or not fb or fa != fb:
            raise ValueError(f"Missing or mismatched fingerprint between {model_a} and {model_b} on qid={q}")

    def _calc(subset_qids: List[int]) -> Dict[str, Any]:
        ca = [
            extract_mcq_answer(
                ra[q]["raw_response"],
                valid_choices=ra[q].get("valid_choices") or valid_choices,
                finish_reason=ra[q].get("finish_reason"),
            ).answer
            == ra[q]["gold"]
            for q in subset_qids
        ]
        cb = [
            extract_mcq_answer(
                rb[q]["raw_response"],
                valid_choices=rb[q].get("valid_choices") or valid_choices,
                finish_reason=rb[q].get("finish_reason"),
            ).answer
            == rb[q]["gold"]
            for q in subset_qids
        ]
        boot = paired_bootstrap_ci([float(x) for x in ca], [float(x) for x in cb], seed=42)
        mcn = mcnemar_test(ca, cb)
        return {
            "n": len(subset_qids),
            f"{model_a}_acc_pct": round(boot.mean_a * 100.0, 2),
            f"{model_b}_acc_pct": round(boot.mean_b * 100.0, 2),
            "delta_pp": round(boot.diff * 100.0, 2),
            "bootstrap_95_ci_pp": [round(boot.ci_low * 100.0, 2), round(boot.ci_high * 100.0, 2)],
            "perm_p_value": boot.p_value_two_sided,
            "mcnemar_p_value": mcn.p_value,
            "discordant": {"a_only": mcn.n_a_only, "b_only": mcn.n_b_only},
        }

    by_dom = {}
    for dom in ("Biology", "Chemistry", "Physics"):
        dq = [q for q in qids if _normalize_domain(str(ra[q].get("domain", ""))) == dom]
        if dq:
            by_dom[dom] = _calc(dq)

    return {
        "framework": framework,
        "overall": _calc(qids),
        "by_domain": by_dom,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze multi-framework GPQA-Diamond consistency")
    parser.add_argument("--gpqa-dir", default="runs/gpqa")
    parser.add_argument("--models", nargs="+", default=["gpt-6.1-sol", "gpt-6.3-astra"])
    parser.add_argument(
        "--frameworks",
        nargs="+",
        default=["opencompass", "evalscope", "lm_eval", "simple_evals", "openbench"],
    )
    parser.add_argument("--output", default="runs/gpqa/audit_summary.json")
    args = parser.parse_args()

    gpqa_dir = REPO_ROOT / args.gpqa_dir
    out: Dict[str, Any] = {"models": {}}
    for m in args.models:
        mdir = gpqa_dir / m
        if mdir.is_dir():
            out["models"][m] = audit_model_across_frameworks(mdir, args.frameworks)

    if len(args.models) >= 2 and all((gpqa_dir / m / "evalscope.jsonl").is_file() for m in args.models[:2]):
        out["model_comparison_evalscope"] = compare_models_on_gpqa(
            gpqa_dir, args.models[1], args.models[0], framework="evalscope"
        )

    out_path = REPO_ROOT / args.output
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
