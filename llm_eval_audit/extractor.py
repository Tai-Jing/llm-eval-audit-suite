"""Unified Answer Extractor Harmonizer & Cross-Framework Failure Attribution.

Standardizes multiple-choice (A-D / A-J) and PubMedQA (yes/no/maybe) extraction across
OpenCompass, EvalScope, lm-evaluation-harness, Simple-evals, and OpenBench, with:
  - Explicit negation & hypothetical rejection ("the answer is not B", "cannot be C").
  - Candidate tracking and ambiguity detection.
  - Per-item disagreement root-cause attribution:
      * regex_extraction_miss
      * cot_truncation
      * mixed_extraction_and_prompt
      * prompt_template_sensitivity
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

# Matches negated statements right before a choice letter so we never extract "is not B".
_NEGATION_RE = re.compile(
    r"(?:\bnot\b|\bisn't\b|\bcannot\s+be\b|\bcan't\s+be\b|\brul(?:e|ing)\s+out\b|"
    r"\beliminat(?:e|ing)\b|\bincorrect\b|\bwrong\b|\bexcept\b)",
    re.IGNORECASE,
)

# Ordered from highest-confidence explicit answer patterns to safe tail patterns.
_EXPLICIT_PATTERNS: Tuple[re.Pattern[str], ...] = (
    # \boxed{\text{A}} or \boxed{(A)} or \boxed{A}
    re.compile(
        r"\\boxed\{\s*(?:\\text\{\s*)?\(?([A-J])\)?\s*(?:\})?\s*\}",
        re.IGNORECASE,
    ),
    # "Final Answer: (A)" / "ANSWER: B" / "**Answer**: **C**" / "The correct answer/choice is (D)"
    re.compile(
        r"(?:final\s+answer|correct\s+(?:answer|choice|option|starting\s+material|statement|response)|the\s+(?:answer|choice|option)|answer)\s*(?:is|:|=)\s*"
        r"(?!not\b|neither\b|none\b)"
        r"(?:\*{1,2}|`)?\s*(?:option\s+|choice\s+)?\(?\s*([A-J])\s*\)?\s*(?:\*{1,2}|`)?"
        r"(?:\s*[.\n\r,:;)\]]|\s*$|\s+[-–—]|\s+)",
        re.IGNORECASE,
    ),
    # Answer-first bold heading on line 1: "**(D) Superstring Theory**"
    re.compile(
        r"^\s*\*{1,2}\(\s*([A-J])\s*\)",
        re.IGNORECASE,
    ),
    # Concluding sentence: "Therefore, we select option C."
    re.compile(
        r"(?:therefore|thus|hence|conclude|select|choose)\b[^.\n]{0,50}?"
        r"(?:option|choice|answer)\s*(?:is\s*)?(?!not\b)\(?([A-J])\)?(?:\s*[.\n\r]|\s*$)",
        re.IGNORECASE,
    ),
    # Bold standalone choice on final line: **A** or **(A)** or **A.**
    re.compile(
        r"(?:^|\n)\s*\*{1,2}\(?\s*([A-J])\s*\)?\.?\*{1,2}\s*$",
        re.IGNORECASE,
    ),
    # Standalone letter on final line: "A" or "(A)" or "A."
    re.compile(
        r"(?:^|\n)\s*\(?\s*([A-J])\s*\)?\.?\s*$",
        re.IGNORECASE,
    ),
)

_FALLBACK_LAST_OPTION = re.compile(
    r"(?:^|[\s(:*`])([A-J])(?:[\s).*`.,;:]|$)"
)


@dataclass(frozen=True)
class ExtractionResult:
    answer: Optional[str]
    method: str
    truncated_suspect: bool = False
    ambiguous: bool = False
    candidates: Tuple[str, ...] = field(default_factory=tuple)


def is_likely_truncated(text: str, finish_reason: Optional[str] = None) -> bool:
    """Detect whether a model response was truncated mid-CoT."""
    if finish_reason == "length":
        return True
    s = (text or "").strip()
    if not s:
        return True
    if len(s) > 400 and s[-1] not in ".!?)}\"']`*" and not re.search(
        r"\b(?:answer|option|choice)\b[^.\n]{0,30}\b[A-J]\b", s[-160:], re.IGNORECASE
    ):
        return True
    return False


def _is_negated_match(text: str, match_start: int) -> bool:
    window = text[max(0, match_start - 40) : match_start]
    # Limit negation scope to the current clause (do not bleed across prior sentences/clauses)
    clause = re.split(r"[.!?\n;:]", window)[-1]
    return bool(_NEGATION_RE.search(clause))


def extract_mcq_answer(
    text: str,
    valid_choices: Sequence[str] = ("A", "B", "C", "D"),
    finish_reason: Optional[str] = None,
) -> ExtractionResult:
    """Unified, high-precision multiple-choice extractor.

    Rejects negated declarations (e.g. "the answer is not B"), prefers explicit
    answer grammar over prose fallbacks, and records candidate matches.
    """
    valid_set = {c.upper() for c in valid_choices}
    truncated = is_likely_truncated(text, finish_reason)
    if not text or not text.strip():
        return ExtractionResult(answer=None, method="empty", truncated_suspect=True)

    cleaned = text.strip()

    # Exact single-letter response
    m_single = re.fullmatch(
        r"\s*(?:\*{1,2}|`)?\(?\s*([A-J])\s*\)?\.?(?:\*{1,2}|`)?\s*",
        cleaned,
        re.IGNORECASE,
    )
    if m_single and m_single.group(1).upper() in valid_set:
        ans = m_single.group(1).upper()
        return ExtractionResult(answer=ans, method="exact_single", truncated_suspect=False, candidates=(ans,))

    # Check explicit patterns, filtering out negated matches
    for idx, pat in enumerate(_EXPLICIT_PATTERNS):
        matches: List[str] = []
        for m in pat.finditer(cleaned):
            letter = m.group(1).upper()
            if letter not in valid_set:
                continue
            if _is_negated_match(cleaned, m.start(1)):
                continue
            matches.append(letter)
        if matches:
            return ExtractionResult(
                answer=matches[-1],
                method=f"explicit_p{idx}",
                truncated_suspect=truncated,
                ambiguous=len(set(matches)) > 1,
                candidates=tuple(matches),
            )

    # Inspect the last 2 non-empty lines for parenthesized choice like "(B)"
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    tail = "\n".join(lines[-2:]) if lines else cleaned
    paren_matches = [
        m.group(1).upper()
        for m in re.finditer(r"\(([A-J])\)", tail)
        if m.group(1).upper() in valid_set and not _is_negated_match(tail, m.start(1))
    ]
    if paren_matches:
        unique = set(paren_matches)
        if len(unique) == 1:
            return ExtractionResult(
                answer=paren_matches[-1],
                method="tail_paren",
                truncated_suspect=truncated,
                candidates=tuple(paren_matches),
            )
        # Multiple distinct parenthesized letters on last 2 lines -> take last only if final line is unambiguous
        last_line_m = [
            m.group(1).upper()
            for m in re.finditer(r"\(([A-J])\)", lines[-1])
            if m.group(1).upper() in valid_set and not _is_negated_match(lines[-1], m.start(1))
        ]
        if len(set(last_line_m)) == 1:
            return ExtractionResult(
                answer=last_line_m[0],
                method="tail_paren_last_line",
                truncated_suspect=truncated,
                candidates=tuple(last_line_m),
            )
        return ExtractionResult(
            answer=None,
            method="ambiguous_tail_paren",
            truncated_suspect=truncated,
            ambiguous=True,
            candidates=tuple(paren_matches),
        )

    # Strict fallback: unambiguous standalone capital option letter in the final line only
    last_line = lines[-1] if lines else cleaned
    if len(last_line) <= 80:
        caps = [
            m.group(1)
            for m in _FALLBACK_LAST_OPTION.finditer(last_line)
            if m.group(1) in valid_set and not _is_negated_match(last_line, m.start(1))
        ]
        if len(set(caps)) == 1:
            return ExtractionResult(
                answer=caps[0],
                method="tail_fallback_cap",
                truncated_suspect=truncated,
                candidates=tuple(caps),
            )

    return ExtractionResult(answer=None, method="unparsed", truncated_suspect=truncated)


def extract_yes_no_maybe(text: str) -> Optional[str]:
    """Extract normalized PubMedQA decision (`yes`, `no`, `maybe`) with ambiguity & negation guards."""
    if not text or not text.strip():
        return None
    cleaned = text.strip()

    # 1. Exact standalone response
    m_exact = re.fullmatch(r"[\s`*\"'*(]*(yes|no|maybe)[\s`*\"'*).!]*", cleaned, re.IGNORECASE)
    if m_exact:
        return m_exact.group(1).lower()

    # 2. Explicit final-answer / decision declaration (rejecting "is not yes" etc.)
    explicit_pat = re.compile(
        r"(?:final\s+answer|final\s+decision|decision|conclusion|answer)\s*(?:is|:|=)\s*"
        r"(?!not\b)(?:\*{1,2}|`)?\b(yes|no|maybe)\b(?:\*{1,2}|`)?",
        re.IGNORECASE,
    )
    explicit_matches = [
        m.group(1).lower()
        for m in explicit_pat.finditer(cleaned)
        if not _is_negated_match(cleaned, m.start(1))
    ]
    if explicit_matches:
        return explicit_matches[-1]

    # 3. Standalone final line ("Yes.", "**No**", "Maybe")
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if lines:
        last_ln = lines[-1]
        m_line = re.fullmatch(r"[\s`*\"'*(]*(yes|no|maybe)[\s`*\"'*).!]*", last_ln, re.IGNORECASE)
        if m_line:
            return m_line.group(1).lower()
        # Tightly bounded short final line with a single unambiguous non-negated decision
        if len(last_ln) <= 60:
            found = [
                m.group(1).lower()
                for m in re.finditer(r"\b(yes|no|maybe)\b", last_ln, re.IGNORECASE)
                if not _is_negated_match(last_ln, m.start(1))
            ]
            if len(set(found)) == 1:
                return found[0]

    return None


def attribute_framework_disagreement(
    item_records_by_framework: Dict[str, Dict[str, object]],
    gold_answer: str,
    valid_choices: Sequence[str] = ("A", "B", "C", "D"),
) -> Dict[str, object]:
    """Attribute root cause when frameworks disagree on a single MCQ item."""
    gold = gold_answer.upper()
    native_correct_map: Dict[str, bool] = {}
    harmonized_pred_map: Dict[str, Optional[str]] = {}
    harmonized_correct_map: Dict[str, bool] = {}
    extraction_miss_fws: List[str] = []
    truncation_fws: List[str] = []

    for fw, rec in item_records_by_framework.items():
        raw = str(rec.get("raw_response") or "")
        native_pred = rec.get("native_pred")
        native_pred_norm = str(native_pred).strip().upper() if native_pred else None
        if "native_correct" in rec and not isinstance(rec["native_correct"], bool):
            raise TypeError(f"native_correct must be bool for {fw}, got {type(rec['native_correct'])}")
        native_ok = bool(rec["native_correct"]) if "native_correct" in rec else (native_pred_norm == gold)
        native_correct_map[fw] = native_ok

        ext = extract_mcq_answer(
            raw,
            valid_choices=valid_choices,
            finish_reason=rec.get("finish_reason"),  # type: ignore[arg-type]
        )
        harmonized_pred_map[fw] = ext.answer
        harm_ok = ext.answer == gold
        harmonized_correct_map[fw] = harm_ok

        if ext.truncated_suspect and ext.answer is None:
            truncation_fws.append(fw)
        elif native_pred_norm != ext.answer and (native_ok != harm_ok or native_pred_norm is None):
            extraction_miss_fws.append(fw)

    native_vals = set(native_correct_map.values())
    harm_vals = set(harmonized_correct_map.values())

    if len(native_vals) <= 1:
        cause = "unanimous_native"
    elif len(harm_vals) <= 1:
        cause = "regex_extraction_miss"
    elif truncation_fws:
        cause = "cot_truncation"
    elif extraction_miss_fws:
        cause = "mixed_extraction_and_prompt"
    else:
        cause = "prompt_template_sensitivity"

    return {
        "gold": gold,
        "cause": cause,
        "native_correct": native_correct_map,
        "harmonized_pred": harmonized_pred_map,
        "harmonized_correct": harmonized_correct_map,
        "extraction_miss_frameworks": extraction_miss_fws,
        "truncation_frameworks": truncation_fws,
    }


def summarize_harmonization(
    per_item_audits: Iterable[Dict[str, object]],
    frameworks: Sequence[str],
) -> Dict[str, object]:
    """Aggregate native vs harmonized accuracies, spread (pp), std, and cause counts."""
    items = list(per_item_audits)
    n = len(items)
    if n == 0:
        return {"n_items": 0, "native_acc": {}, "harmonized_acc": {}, "cause_counts": {}}

    native_acc: Dict[str, float] = {}
    harm_acc: Dict[str, float] = {}
    for fw in frameworks:
        native_acc[fw] = sum(1 for it in items if it["native_correct"][fw]) / n  # type: ignore[index]
        harm_acc[fw] = sum(1 for it in items if it["harmonized_correct"][fw]) / n  # type: ignore[index]

    n_vals = list(native_acc.values())
    h_vals = list(harm_acc.values())
    native_spread_pp = (max(n_vals) - min(n_vals)) * 100.0
    harm_spread_pp = (max(h_vals) - min(h_vals)) * 100.0

    def _std_pp(vals: List[float]) -> float:
        mean = sum(vals) / len(vals)
        return (sum((v - mean) ** 2 for v in vals) / len(vals)) ** 0.5 * 100.0

    causes: Dict[str, int] = {}
    for it in items:
        c = str(it["cause"])
        causes[c] = causes.get(c, 0) + 1

    disagreed_native = sum(1 for it in items if it["cause"] != "unanimous_native")
    disagreed_harm = sum(
        1 for it in items if len(set(it["harmonized_correct"].values())) > 1  # type: ignore[union-attr]
    )

    return {
        "n_items": n,
        "native_acc": {k: round(v, 4) for k, v in native_acc.items()},
        "harmonized_acc": {k: round(v, 4) for k, v in harm_acc.items()},
        "native_spread_pp": round(native_spread_pp, 2),
        "harmonized_spread_pp": round(harm_spread_pp, 2),
        "spread_reduction_pp": round(native_spread_pp - harm_spread_pp, 2),
        "native_std_pp": round(_std_pp(n_vals), 2),
        "harmonized_std_pp": round(_std_pp(h_vals), 2),
        "disagreed_items_native": disagreed_native,
        "disagreed_items_harmonized": disagreed_harm,
        "cause_counts": causes,
    }
