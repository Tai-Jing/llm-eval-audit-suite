"""Statistical Significance, Cross-Framework Agreement, and Judge Bias Metrics.

Implements:
- Paired Bootstrap 95% Confidence Intervals + calibrated paired sign-flip
  randomization (permutation) two-sided p-value under H0: E[A - B] = 0.
- McNemar's test (exact binomial for discordant n < 25, continuity-corrected chi2 otherwise).
- Pairwise disagreement matrix & Fleiss' kappa across multiple frameworks (with strict
  input validation and explicit `None` for mathematically undefined zero-denominator cases).
- Judge position bias audit: Position Flip Rate, Consistency Rate, and Cohen's kappa.
- Length-Controlled (LC) Win-Rate matching AlpacaEval 2.0 `length_controlled_minimal`
  (unregularized logistic GLM on `tanh((len_m - len_b) / std)` + bootstrap 95% CI).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy.stats import binomtest, chi2
from sklearn.linear_model import LogisticRegression


@dataclass(frozen=True)
class PairedBootstrapResult:
    mean_a: float
    mean_b: float
    diff: float
    ci_low: float
    ci_high: float
    p_value_two_sided: float
    p_value_method: str
    n: int
    n_resamples: int


@dataclass(frozen=True)
class McNemarResult:
    n_both_correct: int
    n_a_only: int
    n_b_only: int
    n_both_wrong: int
    statistic: float
    p_value: float
    method: str


def paired_bootstrap_ci(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    n_resamples: int = 10000,
    ci: float = 0.95,
    seed: int = 42,
) -> PairedBootstrapResult:
    """Compute paired percentile bootstrap CI and calibrated paired sign-flip permutation p-value."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or len(a) == 0:
        raise ValueError("scores_a and scores_b must be non-empty 1D sequences of equal length.")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("scores_a and scores_b must contain only finite numbers.")
    if n_resamples <= 0:
        raise ValueError("n_resamples must be a positive integer.")
    if not (0.0 < ci < 1.0):
        raise ValueError("ci must be strictly between 0 and 1.")

    n = len(a)
    diffs = a - b
    obs_diff = float(np.mean(diffs))
    rng = np.random.default_rng(seed)

    # 1. Percentile bootstrap CI
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_diffs = diffs[idx].mean(axis=1)
    alpha = 1.0 - ci
    ci_low = float(np.quantile(boot_diffs, alpha / 2.0))
    ci_high = float(np.quantile(boot_diffs, 1.0 - alpha / 2.0))

    # 2. Calibrated two-sided paired sign-flip randomization test under H0: symmetric around 0
    if np.all(diffs == 0.0):
        p_val = 1.0
    else:
        signs = rng.choice(np.array([-1.0, 1.0]), size=(n_resamples, n))
        perm_means = (signs * diffs[None, :]).mean(axis=1)
        p_val = float((np.sum(np.abs(perm_means) >= abs(obs_diff) - 1e-12) + 1) / (n_resamples + 1))

    return PairedBootstrapResult(
        mean_a=round(float(np.mean(a)), 6),
        mean_b=round(float(np.mean(b)), 6),
        diff=round(obs_diff, 6),
        ci_low=round(ci_low, 6),
        ci_high=round(ci_high, 6),
        p_value_two_sided=round(p_val, 6),
        p_value_method="paired_sign_flip_permutation",
        n=n,
        n_resamples=n_resamples,
    )


def mcnemar_test(
    correct_a: Sequence[bool],
    correct_b: Sequence[bool],
) -> McNemarResult:
    """Run McNemar's test on paired binary correctness arrays."""
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    if a.shape != b.shape or a.ndim != 1 or len(a) == 0:
        raise ValueError("correct_a and correct_b must be non-empty 1D sequences of equal length.")

    n11 = int(np.sum(a & b))
    n10 = int(np.sum(a & ~b))
    n01 = int(np.sum(~a & b))
    n00 = int(np.sum(~a & ~b))
    disc = n10 + n01

    if disc == 0:
        return McNemarResult(n11, n10, n01, n00, 0.0, 1.0, "degenerate")

    if disc < 25:
        pval = float(binomtest(min(n10, n01), disc, 0.5, alternative="two-sided").pvalue)
        stat = float(min(n10, n01))
        method = "exact_binomial"
    else:
        stat = float((abs(n10 - n01) - 1.0) ** 2 / disc)
        pval = float(chi2.sf(stat, df=1))
        method = "chi2_continuity_corrected"

    return McNemarResult(
        n_both_correct=n11,
        n_a_only=n10,
        n_b_only=n01,
        n_both_wrong=n00,
        statistic=round(stat, 6),
        p_value=round(pval, 6),
        method=method,
    )


def pairwise_disagreement_matrix(
    correct_by_framework: Dict[str, Sequence[bool]],
) -> Dict[str, Dict[str, float]]:
    """Compute pairwise disagreement rate (%) between every pair of frameworks."""
    fws = list(correct_by_framework.keys())
    if not fws:
        raise ValueError("correct_by_framework must be non-empty.")
    lengths = {len(correct_by_framework[fw]) for fw in fws}
    if len(lengths) != 1 or 0 in lengths:
        raise ValueError("All framework correctness arrays must have equal non-zero length.")

    mat: Dict[str, Dict[str, float]] = {}
    for fw1 in fws:
        a = np.asarray(correct_by_framework[fw1], dtype=bool)
        mat[fw1] = {}
        for fw2 in fws:
            b = np.asarray(correct_by_framework[fw2], dtype=bool)
            mat[fw1][fw2] = round(float(np.mean(a != b) * 100.0), 2)
    return mat


def fleiss_kappa_binary(correct_by_framework: Dict[str, Sequence[bool]]) -> Optional[float]:
    """Compute Fleiss' kappa for binary correctness ratings across k >= 2 frameworks.

    Returns None when expected agreement P_e == 1 and P_bar != 1 (mathematically undefined).
    """
    fws = list(correct_by_framework.keys())
    k = len(fws)
    if k < 2:
        raise ValueError("Fleiss' kappa requires at least 2 frameworks/raters.")
    lengths = {len(correct_by_framework[fw]) for fw in fws}
    if len(lengths) != 1 or 0 in lengths:
        raise ValueError("All frameworks must have equal non-zero item counts.")

    mat = np.column_stack([np.asarray(correct_by_framework[fw], dtype=int) for fw in fws])
    n_items = mat.shape[0]
    n_pos = mat.sum(axis=1)
    n_neg = k - n_pos
    p_i = (n_pos * (n_pos - 1) + n_neg * (n_neg - 1)) / (k * (k - 1))
    p_bar = float(np.mean(p_i))

    p_pos = float(np.sum(n_pos) / (n_items * k))
    p_neg = 1.0 - p_pos
    p_e = p_pos**2 + p_neg**2
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(p_bar - 1.0) < 1e-12 else None
    return round((p_bar - p_e) / (1.0 - p_e), 4)


def cohens_kappa(labels_1: Sequence[str], labels_2: Sequence[str]) -> Optional[float]:
    """Compute Cohen's kappa between two categorical label sequences.

    Returns None when expected agreement P_e == 1 and P_o != 1 (mathematically undefined).
    """
    if len(labels_1) != len(labels_2) or len(labels_1) == 0:
        raise ValueError("labels_1 and labels_2 must have equal non-zero length.")
    n = len(labels_1)
    cats = sorted(set(labels_1) | set(labels_2))
    p_o = sum(1 for x, y in zip(labels_1, labels_2) if x == y) / n
    p_e = sum(
        (sum(1 for x in labels_1 if x == c) / n)
        * (sum(1 for y in labels_2 if y == c) / n)
        for c in cats
    )
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(p_o - 1.0) < 1e-12 else None
    return round((p_o - p_e) / (1.0 - p_e), 4)


def position_bias_audit(
    winner_ab: Sequence[str],
    winner_ba_mapped: Sequence[str],
) -> Dict[str, Optional[float]]:
    """Audit Judge A/B position bias across original and swapped presentation orders."""
    if len(winner_ab) != len(winner_ba_mapped) or len(winner_ab) == 0:
        raise ValueError("Input winner sequences must be non-empty and equal length.")

    n = len(winner_ab)
    consistent = sum(1 for x, y in zip(winner_ab, winner_ba_mapped) if x == y)
    slot1_bias_flips = sum(
        1 for x, y in zip(winner_ab, winner_ba_mapped) if x == "model_a" and y == "model_b"
    )
    slot2_bias_flips = sum(
        1 for x, y in zip(winner_ab, winner_ba_mapped) if x == "model_b" and y == "model_a"
    )
    total_flips = n - consistent

    return {
        "n_pairs": n,
        "consistency_rate_pct": round(consistent / n * 100.0, 2),
        "position_flip_rate_pct": round(total_flips / n * 100.0, 2),
        "first_slot_bias_flips": slot1_bias_flips,
        "second_slot_bias_flips": slot2_bias_flips,
        "cohens_kappa": cohens_kappa(winner_ab, winner_ba_mapped),
    }


def _fit_lc_glm(prefs: np.ndarray, lm: np.ndarray, lb: np.ndarray) -> tuple[float, float]:
    """Fit AlpacaEval 2.0 `length_controlled_minimal` unregularized logistic GLM.

    Matches `alpaca_eval.metrics.glm_winrate.GLM_INFO['length_controlled_minimal']`:
        logit P(model wins | delta_len) = beta_0 + beta_len * tanh((len_m - len_b) / std(delta))
    with no L2 shrinkage (`penalty=None`) when classes are separable-safe, falling back to
    very weak regularization (`C=1e4`) only under quasi-complete separation.
    """
    delta = lm - lb
    std_delta = float(np.std(delta, ddof=0))
    if std_delta < 1e-9:
        return float(np.mean(prefs)), 0.0

    x_norm = np.tanh(delta / std_delta)
    xs: List[float] = []
    ys: List[int] = []
    ws: List[float] = []
    for p, x in zip(prefs, x_norm):
        if p >= 0.999:
            xs.append(float(x))
            ys.append(1)
            ws.append(1.0)
        elif p <= 0.001:
            xs.append(float(x))
            ys.append(0)
            ws.append(1.0)
        else:
            xs.extend([float(x), float(x)])
            ys.extend([1, 0])
            ws.extend([float(p), float(1.0 - p)])

    if len(set(ys)) < 2:
        return float(np.mean(prefs)), 0.0

    X = np.asarray(xs, dtype=np.float64).reshape(-1, 1)
    y = np.asarray(ys, dtype=np.int32)
    w = np.asarray(ws, dtype=np.float64)

    try:
        clf = LogisticRegression(C=np.inf, solver="lbfgs", max_iter=500)
        clf.fit(X, y, sample_weight=w)
        beta_0 = float(clf.intercept_[0])
        beta_len = float(clf.coef_[0][0])
        if not (math.isfinite(beta_0) and math.isfinite(beta_len)) or abs(beta_0) > 20.0:
            raise ValueError("Quasi-complete separation")
    except Exception:
        clf = LogisticRegression(C=1e4, solver="lbfgs", max_iter=500)
        clf.fit(X, y, sample_weight=w)
        beta_0 = float(clf.intercept_[0])
        beta_len = float(clf.coef_[0][0])

    lc_wr = 1.0 / (1.0 + math.exp(-beta_0))
    return lc_wr, beta_len


def length_controlled_win_rate(
    preferences: Sequence[float],
    len_model: Sequence[int],
    len_baseline: Sequence[int],
    n_bootstrap: int = 1000,
    random_state: int = 42,
) -> Dict[str, object]:
    """Compute Raw Win-Rate and AlpacaEval 2.0 `length_controlled_minimal` LC Win-Rate with 95% CI."""
    prefs = np.asarray(preferences, dtype=np.float64)
    lm = np.asarray(len_model, dtype=np.float64)
    lb = np.asarray(len_baseline, dtype=np.float64)
    if not (len(prefs) == len(lm) == len(lb)) or len(prefs) == 0:
        raise ValueError("Inputs must be non-empty equal-length sequences.")
    if not (np.all(np.isfinite(prefs)) and np.all(np.isfinite(lm)) and np.all(np.isfinite(lb))):
        raise ValueError("Inputs must contain only finite values.")
    if np.any((prefs < 0.0) | (prefs > 1.0)):
        raise ValueError("preferences must lie in [0, 1].")
    if np.any((lm < 0.0) | (lb < 0.0)):
        raise ValueError("Response lengths must be non-negative.")

    raw_wr = float(np.mean(prefs))
    lc_wr, beta_len = _fit_lc_glm(prefs, lm, lb)

    # Bootstrap 95% CI for LC Win-Rate (None when sample size is too small for valid resampling)
    rng = np.random.default_rng(random_state)
    n = len(prefs)
    ci_pair: Optional[List[float]] = None
    if n >= 5 and n_bootstrap > 0:
        boot_lcs: List[float] = []
        for _ in range(n_bootstrap):
            idx = rng.integers(0, n, size=n)
            b_lc, _ = _fit_lc_glm(prefs[idx], lm[idx], lb[idx])
            boot_lcs.append(b_lc * 100.0)
        ci_pair = [round(float(np.quantile(boot_lcs, 0.025)), 2), round(float(np.quantile(boot_lcs, 0.975)), 2)]

    return {
        "glm_spec": "alpaca_eval_length_controlled_minimal_unregularized",
        "raw_win_rate_pct": round(raw_wr * 100.0, 2),
        "lc_win_rate_pct": round(lc_wr * 100.0, 2),
        "lc_win_rate_95_ci_pct": ci_pair,
        "length_bias_delta_pp": round((lc_wr - raw_wr) * 100.0, 2),
        "beta_length": round(beta_len, 4),
        "mean_len_model": round(float(np.mean(lm)), 1),
        "mean_len_baseline": round(float(np.mean(lb)), 1),
    }
