"""Deterministic, stratified dataset loaders for all benchmark suites.

Raw benchmark files are cached locally under `data/` (gitignored) to avoid
committing copyrighted or canary-protected benchmark items (e.g. GPQA-Diamond)
to public repositories.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

from datasets import load_dataset
from huggingface_hub import hf_hub_download

GPQA_DIAMOND_URL = "https://openaipublic.blob.core.windows.net/simple-evals/gpqa_diamond.csv"


def question_fingerprint(text: str) -> str:
    """Stable SHA-256 fingerprint for matching questions across frameworks."""
    norm = " ".join((text or "").strip().split())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def ensure_gpqa_diamond_csv(data_dir: Path = Path("data")) -> Path:
    """Download the canonical 198-question GPQA-Diamond CSV if not cached."""
    data_dir.mkdir(parents=True, exist_ok=True)
    csv_path = data_dir / "gpqa_diamond.csv"
    if not csv_path.is_file() or csv_path.stat().st_size < 10000:
        req = urllib.request.Request(
            GPQA_DIAMOND_URL,
            headers={"User-Agent": "llm-eval-audit-suite/0.1"},
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            csv_path.write_bytes(r.read())
    return csv_path


def load_gpqa_diamond_canonical(data_dir: Path = Path("data")) -> List[Dict[str, Any]]:
    """Load all 198 GPQA-Diamond questions with canonical IDs, fingerprints, and domains."""
    csv_path = ensure_gpqa_diamond_csv(data_dir)
    rows: List[Dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            q = (row.get("Question") or "").strip()
            domain = (row.get("High-level domain") or "Unknown").strip()
            subdomain = (row.get("Subdomain") or "").strip()
            rows.append(
                {
                    "qid": idx,
                    "fingerprint": question_fingerprint(q),
                    "domain": domain,
                    "subdomain": subdomain,
                    "Question": q,
                    "Correct Answer": (row.get("Correct Answer") or "").strip(),
                    "Incorrect Answer 1": (row.get("Incorrect Answer 1") or "").strip(),
                    "Incorrect Answer 2": (row.get("Incorrect Answer 2") or "").strip(),
                    "Incorrect Answer 3": (row.get("Incorrect Answer 3") or "").strip(),
                }
            )
    return rows


def load_mmlu_pro_bio_chem(
    n_per_subject: int = 200,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Load stratified MMLU-Pro Biology + Chemistry subset (default: 400 items)."""
    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in ds:
        cat = str(row["category"]).lower()
        if cat in ("biology", "chemistry"):
            by_cat[cat].append(dict(row))

    rng = random.Random(seed)
    selected: List[Dict[str, Any]] = []
    for cat in ("biology", "chemistry"):
        pool = by_cat[cat]
        indices = list(range(len(pool)))
        rng.shuffle(indices)
        take = sorted(indices[: min(n_per_subject, len(pool))])
        for i in take:
            item = pool[i]
            selected.append(
                {
                    "question_id": int(item["question_id"]),
                    "category": cat,
                    "question": item["question"],
                    "options": list(item["options"]),
                    "answer": str(item["answer"]).strip().upper(),
                    "answer_index": int(item["answer_index"]),
                }
            )
    return selected


def load_livebench_stratified(
    n_per_category: int = 60,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Load stratified LiveBench contamination-free subset across 4 categories (default: 240 items)."""
    categories = ["reasoning", "math", "data_analysis", "instruction_following"]
    rng = random.Random(seed)
    selected: List[Dict[str, Any]] = []

    for cat in categories:
        ds = load_dataset(f"livebench/{cat}", split="test")
        by_task: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for row in ds:
            r = dict(row)
            r["lb_category"] = cat
            by_task[str(r.get("task", cat))].append(r)

        tasks = sorted(by_task.keys())
        base_quota = n_per_category // len(tasks)
        rem = n_per_category % len(tasks)
        for t_idx, task_name in enumerate(tasks):
            pool = by_task[task_name]
            quota = base_quota + (1 if t_idx < rem else 0)
            idxs = list(range(len(pool)))
            rng.shuffle(idxs)
            for i in sorted(idxs[: min(quota, len(pool))]):
                selected.append(pool[i])
    return selected


def load_pubmedqa_stratified(
    n_samples: int = 250,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Load stratified PubMedQA (pqa_labeled) preserving exact yes/no/maybe proportions."""
    ds = load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train")
    total = len(ds)
    by_label: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in ds:
        by_label[str(row["final_decision"]).lower()].append(dict(row))

    rng = random.Random(seed)
    selected: List[Dict[str, Any]] = []
    quotas: Dict[str, int] = {}
    assigned = 0
    labels = sorted(by_label.keys())
    for lbl in labels:
        q = int(round(n_samples * len(by_label[lbl]) / total))
        quotas[lbl] = min(q, len(by_label[lbl]))
        assigned += quotas[lbl]
    # Adjust rounding delta on largest class
    diff = n_samples - assigned
    if diff != 0:
        largest = max(labels, key=lambda l: len(by_label[l]))
        quotas[largest] += diff

    for lbl in labels:
        pool = by_label[lbl]
        idxs = list(range(len(pool)))
        rng.shuffle(idxs)
        for i in sorted(idxs[: quotas[lbl]]):
            item = pool[i]
            ctx = item.get("context", {})
            contexts = ctx.get("contexts", []) if isinstance(ctx, dict) else []
            selected.append(
                {
                    "pubid": int(item["pubid"]),
                    "question": item["question"],
                    "contexts": list(contexts),
                    "long_answer": item.get("long_answer", ""),
                    "final_decision": str(item["final_decision"]).lower(),
                }
            )
    return selected


def load_alpacaeval_stratified(
    n_samples: int = 200,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Load stratified AlpacaEval 2.0 instructions across all 5 source datasets."""
    local_json = hf_hub_download(
        repo_id="tatsu-lab/alpaca_eval",
        filename="alpaca_eval.json",
        repo_type="dataset",
    )
    rows = json.loads(Path(local_json).read_text(encoding="utf-8"))
    by_ds: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for idx, r in enumerate(rows):
        rec = dict(r)
        rec["eval_id"] = idx
        by_ds[str(rec.get("dataset", "unknown"))].append(rec)

    rng = random.Random(seed)
    total = len(rows)
    selected: List[Dict[str, Any]] = []
    datasets_sorted = sorted(by_ds.keys())
    quotas: Dict[str, int] = {}
    assigned = 0
    for dname in datasets_sorted:
        q = int(round(n_samples * len(by_ds[dname]) / total))
        quotas[dname] = min(q, len(by_ds[dname]))
        assigned += quotas[dname]
    diff = n_samples - assigned
    if diff != 0:
        largest = max(datasets_sorted, key=lambda d: len(by_ds[d]))
        quotas[largest] += diff

    for dname in datasets_sorted:
        pool = by_ds[dname]
        idxs = list(range(len(pool)))
        rng.shuffle(idxs)
        for i in sorted(idxs[: quotas[dname]]):
            selected.append(pool[i])
    return selected
