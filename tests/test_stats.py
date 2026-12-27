"""Unit tests for statistical significance, agreement, and judge bias metrics."""

from __future__ import annotations

import math

import pytest

from llm_eval_audit.stats import (
    cohens_kappa,
    fleiss_kappa_binary,
    length_controlled_win_rate,
    mcnemar_test,
    paired_bootstrap_ci,
    pairwise_disagreement_matrix,
    position_bias_audit,
)


def test_paired_bootstrap_ci_and_permutation_p():
    a = [1.0] * 80 + [0.0] * 20
    b = [1.0] * 50 + [0.0] * 50
    res = paired_bootstrap_ci(a, b, n_resamples=2000, seed=7)
    assert math.isclose(res.diff, 0.30, abs_tol=1e-6)
    assert res.ci_low > 0.15
    assert res.ci_high < 0.45
    assert res.p_value_two_sided < 0.01
    assert res.p_value_method == "paired_sign_flip_permutation"


def test_mcnemar_exact_and_chi2():
    a = [True] * 10 + [True] * 9 + [False] * 1 + [False] * 10
    b = [True] * 10 + [False] * 9 + [True] * 1 + [False] * 10
    res_small = mcnemar_test(a, b)
    assert res_small.method == "exact_binomial"
    assert res_small.n_a_only == 9 and res_small.n_b_only == 1
    assert res_small.p_value < 0.03

    a2 = [True] * 30 + [False] * 5
    b2 = [False] * 30 + [True] * 5
    res_large = mcnemar_test(a2, b2)
    assert res_large.method == "chi2_continuity_corrected"
    assert res_large.p_value < 1e-4


def test_disagreement_and_fleiss_kappa_validation():
    data = {
        "fw1": [True, True, False, False],
        "fw2": [True, True, False, False],
        "fw3": [True, False, False, False],
    }
    mat = pairwise_disagreement_matrix(data)
    assert mat["fw1"]["fw2"] == 0.0
    assert mat["fw1"]["fw3"] == 25.0
    fk = fleiss_kappa_binary(data)
    assert fk is not None and 0.5 < fk < 1.0

    with pytest.raises(ValueError):
        fleiss_kappa_binary({"only_one": [True, False]})


def test_position_bias_and_cohens_kappa():
    ab = ["model_a"] * 10
    ba = ["model_b"] * 10
    audit = position_bias_audit(ab, ba)
    assert audit["position_flip_rate_pct"] == 100.0
    assert audit["first_slot_bias_flips"] == 10
    assert audit["cohens_kappa"] is not None and audit["cohens_kappa"] <= 0.0

    ab2 = ["model_a", "model_b", "model_a", "model_b"]
    assert cohens_kappa(ab2, ab2) == 1.0


def test_length_controlled_win_rate_reduces_verbosity_inflation():
    # Realistic noisy relationship where longer responses win more often
    prefs = [1.0] * 24 + [0.0] * 6 + [0.0] * 16 + [1.0] * 4
    len_a = [900] * 30 + [200] * 20
    len_b = [300] * 30 + [600] * 20
    res = length_controlled_win_rate(prefs, len_a, len_b, n_bootstrap=200)
    assert res["glm_spec"] == "alpaca_eval_length_controlled_minimal_unregularized"
    assert res["raw_win_rate_pct"] == 56.0
    assert res["beta_length"] > 0.5
    assert res["lc_win_rate_pct"] < res["raw_win_rate_pct"]
    assert len(res["lc_win_rate_95_ci_pct"]) == 2
