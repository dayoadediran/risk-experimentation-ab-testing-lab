"""Unit and statistical invariant tests for the Risk and Product Experimentation Lab."""

from __future__ import annotations

import numpy as np

from exp_lab.ab_engine import (
    check_srm,
    cuped_adjust,
    delta_method_ratio_test,
    run_aa_peeking_vs_sequential_audit,
)
from exp_lab.risk_guardrail_experiment import run_payments_risk_guardrail_ab


def test_srm_detects_broken_split_and_passes_clean_split():
    clean = check_srm(50120, 49880, expected_treatment_share=0.50, alpha=0.001)
    broken = check_srm(49000, 51000, expected_treatment_share=0.50, alpha=0.001)
    assert not clean.srm_detected
    assert broken.srm_detected and broken.p_value < 1e-6


def test_cuped_reduces_variance_without_biasing_ate():
    rng = np.random.default_rng(7)
    n = 15000
    x = rng.normal(0.0, 1.0, size=n)
    t = rng.binomial(1, 0.5, size=n)
    y = 2.0 * x + 0.15 * t + rng.normal(0.0, 1.0, size=n)

    res = cuped_adjust(y, x, t)
    assert res["variance_reduction_pct"] > 70.0
    assert abs(res["ate"] - 0.15) < 0.06


def test_sequential_methods_control_peeking_false_positives():
    rng = np.random.default_rng(13)
    y_pool = rng.binomial(1, 0.05, size=25000).astype(float)
    df = run_aa_peeking_vs_sequential_audit(
        y_pool, n_experiments=150, n_per_exp=3000, n_looks=15, alpha=0.05, seed=13
    ).set_index("testing_method")

    naive_fp = float(df.loc["Naive_Daily_Peeking_Unadjusted", "empirical_false_positive_rate_pct"])
    msprt_fp = float(df.loc["Always_Valid_mSPRT_Sequential", "empirical_false_positive_rate_pct"])
    assert naive_fp > 12.0, f"Expected peeking inflation, got {naive_fp}"
    assert msprt_fp <= 6.0, f"Expected mSPRT to hold Type I error near <=5%, got {msprt_fp}"


def test_payments_risk_guardrail_experiment_and_cluster_se_inflation():
    res = run_payments_risk_guardrail_ab(n_accounts=80000, seed=42)
    assert res.ship_decision == "SHIP"
    assert not res.srm_summary["srm_detected"]
    infl = res.clustering_se_audit_df["se_inflation_factor"].to_numpy()
    assert np.all(infl > 1.15), f"Expected cluster SE wider than naive txn SE, got {infl}"
