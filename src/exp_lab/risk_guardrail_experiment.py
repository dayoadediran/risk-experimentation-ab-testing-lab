"""Simulated Payments Risk Policy A/B Test with Account-Level Clustering & Guardrails.

Demonstrates how a bank or fintech Risk Strategy team tests a new Adaptive Step-Up MFA
policy (Treatment) against an existing Static Block/MFA policy (Control):
  - Randomization unit: Account (40,000 accounts, ~200,000 transactions) to avoid
    within-account cross-contamination.
  - Primary OEC: Net Margin Dollars per 1,000 Transactions (approved margin minus
    fraud chargebacks minus step-up drop-off loss).
  - Hard Non-Inferiority Guardrails:
      1. Legitimate False-Decline Insult Rate must not worsen by more than +0.10 pp.
      2. Fraud Chargeback Rate must not worsen by more than +2.0 bps.
  - Compares naive transaction-level SEs (which understate uncertainty!) against
    account-clustered Delta-method SEs, plus pre-experiment CUPED variance reduction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd
from scipy import stats

from exp_lab.ab_engine import check_srm, cuped_adjust, delta_method_ratio_test


@dataclass
class RiskABResult:
    scorecard_df: pd.DataFrame
    clustering_se_audit_df: pd.DataFrame
    srm_summary: Dict[str, object]
    ship_decision: str
    n_accounts: int
    n_transactions: int


def run_payments_risk_guardrail_ab(
    n_accounts: int = 80000,
    seed: int = 42,
) -> RiskABResult:
    """Simulate an 80,000-account (~450k-txn) stratified, clustered risk policy A/B experiment."""
    rng = np.random.default_rng(seed)

    # Pre-experiment account covariates (for stratified randomization & CUPED)
    pre_txns = rng.negative_binomial(n=2, p=0.30, size=n_accounts) + 1
    pre_avg_ticket = rng.lognormal(mean=4.4, sigma=0.55, size=n_accounts).clip(15.0, 1200.0)
    pre_risk_score = rng.beta(1.2, 16.0, size=n_accounts)
    pre_net_margin = pre_txns * pre_avg_ticket * 0.022 * (1.0 - 0.5 * pre_risk_score)

    # Stratified 50/50 account-level randomization across 10 pre-experiment risk deciles
    # (prevents unlucky fraud-tier imbalance in rare-event risk experiments)
    risk_strata = pd.qcut(pre_risk_score, 10, labels=False)
    treatment = np.zeros(n_accounts, dtype=int)
    for s in range(10):
        idx = np.where(risk_strata == s)[0]
        perm = rng.permutation(idx)
        treatment[perm[: len(perm) // 2]] = 1
    srm = check_srm(int((treatment == 0).sum()), int((treatment == 1).sum()), 0.50)

    # Experiment-period transactions per account (correlated with pre-period -> strong clustering!)
    txns = np.maximum(1, rng.poisson(lam=0.85 * pre_txns + 0.8))
    n_total_txns = int(txns.sum())

    # Account-level latent fraud propensity (strictly independent of treatment assignment)
    is_fraud_acct = rng.binomial(1, np.clip(0.003 + 0.12 * pre_risk_score, 0.002, 0.22))
    avg_ticket = pre_avg_ticket * rng.lognormal(0.0, 0.12, size=n_accounts)

    # Control Policy (Static hard block on borderline risk) vs Treatment Policy (Adaptive Step-Up MFA):
    # - Adaptive Step-Up cuts false declines on legitimate borderline customers (7.5% -> 3.8%)
    # - Adaptive Step-Up catches more borderline ATO fraud via biometric/push MFA (44% -> 28% escape)
    borderline = (pre_risk_score > 0.09) & (pre_risk_score <= 0.24)
    high_risk = pre_risk_score > 0.24

    ctrl_false_decline_p = np.where(high_risk, 0.35, np.where(borderline, 0.075, 0.0025))
    trt_false_decline_p = np.where(high_risk, 0.32, np.where(borderline, 0.038, 0.0025))
    false_decline_p = np.where(treatment == 1, trt_false_decline_p, ctrl_false_decline_p)

    ctrl_fraud_escape_p = np.where(high_risk, 0.20, np.where(borderline, 0.44, 0.62))
    trt_fraud_escape_p = np.where(high_risk, 0.17, np.where(borderline, 0.28, 0.60))
    fraud_escape_p = np.where(treatment == 1, trt_fraud_escape_p, ctrl_fraud_escape_p)

    # Simulate transaction outcomes per account (preserving intra-account correlation!)
    legit_txns = np.where(is_fraud_acct == 0, txns, 0)
    fraud_txns = np.where(is_fraud_acct == 1, txns, 0)

    false_declines = rng.binomial(legit_txns, np.clip(false_decline_p, 0.0, 1.0))
    fraud_chargebacks = rng.binomial(fraud_txns, np.clip(fraud_escape_p, 0.0, 1.0))
    approved_legit_txns = legit_txns - false_declines

    # Net margin per account:
    # 2.4% interchange/take margin on approved legit volume - 100% chargeback loss on escaped fraud
    # - $12 customer-insult churn penalty per false decline
    net_dollars_acct = (
        approved_legit_txns * avg_ticket * 0.024
        - fraud_chargebacks * avg_ticket * 1.00
        - false_declines * 12.0
    )

    c_mask = treatment == 0
    t_mask = treatment == 1

    # 1. Primary OEC: Net Margin Dollars per 1,000 Transactions (Cluster-Robust Delta Method)
    oec_delta = delta_method_ratio_test(
        net_dollars_acct[c_mask] * 1000.0,
        txns[c_mask].astype(float),
        net_dollars_acct[t_mask] * 1000.0,
        txns[t_mask].astype(float),
    )

    # Also compute CUPED-adjusted account-level net dollars (per account) to show variance reduction
    cuped_acct = cuped_adjust(net_dollars_acct, pre_net_margin, treatment)

    # 2. Guardrail A: Legitimate False-Decline Insult Rate (%) - Non-Inferiority margin +0.10 pp
    insult_delta = delta_method_ratio_test(
        false_declines[c_mask] * 100.0,
        legit_txns[c_mask].astype(float),
        false_declines[t_mask] * 100.0,
        legit_txns[t_mask].astype(float),
    )
    insult_pass = bool(insult_delta["ci_high"] <= 0.10)

    # 3. Guardrail B: Fraud Chargeback Rate (bps = per 10,000 txns) - Non-Inferiority margin +2.0 bps
    cb_delta = delta_method_ratio_test(
        fraud_chargebacks[c_mask] * 10000.0,
        txns[c_mask].astype(float),
        fraud_chargebacks[t_mask] * 10000.0,
        txns[t_mask].astype(float),
    )
    cb_pass = bool(cb_delta["ci_high"] <= 2.0)

    primary_win = bool((oec_delta["diff"] > 0) and (oec_delta["p_value"] < 0.05))
    ship_decision = "SHIP" if (primary_win and insult_pass and cb_pass and not srm.srm_detected) else "NO-SHIP / HOLD"

    scorecard_df = pd.DataFrame(
        [
            {
                "metric_role": "Primary OEC",
                "metric_name": "Net Margin ($ per 1,000 Txns)",
                "control_value": round(oec_delta["ratio_control"], 2),
                "treatment_value": round(oec_delta["ratio_treatment"], 2),
                "lift": round(oec_delta["diff"], 2),
                "se_cluster_delta": round(oec_delta["se_cluster_delta"], 2),
                "ci_95_low": round(oec_delta["ci_low"], 2),
                "ci_95_high": round(oec_delta["ci_high"], 2),
                "p_value": round(oec_delta["p_value"], 5),
                "guardrail_limit": "> $0.00 (p < 0.05)",
                "status": "PASS (Win)" if primary_win else "FAIL",
            },
            {
                "metric_role": "Guardrail 1",
                "metric_name": "Legit False-Decline Rate (%)",
                "control_value": round(insult_delta["ratio_control"], 4),
                "treatment_value": round(insult_delta["ratio_treatment"], 4),
                "lift": round(insult_delta["diff"], 4),
                "se_cluster_delta": round(insult_delta["se_cluster_delta"], 4),
                "ci_95_low": round(insult_delta["ci_low"], 4),
                "ci_95_high": round(insult_delta["ci_high"], 4),
                "p_value": round(insult_delta["p_value"], 5),
                "guardrail_limit": "CI high <= +0.10 pp",
                "status": "PASS (Improved)" if insult_pass else "BREACH",
            },
            {
                "metric_role": "Guardrail 2",
                "metric_name": "Fraud Chargeback Rate (bps)",
                "control_value": round(cb_delta["ratio_control"], 2),
                "treatment_value": round(cb_delta["ratio_treatment"], 2),
                "lift": round(cb_delta["diff"], 2),
                "se_cluster_delta": round(cb_delta["se_cluster_delta"], 2),
                "ci_95_low": round(cb_delta["ci_low"], 2),
                "ci_95_high": round(cb_delta["ci_high"], 2),
                "p_value": round(cb_delta["p_value"], 5),
                "guardrail_limit": "CI high <= +2.0 bps",
                "status": "PASS (Non-Inferior)" if cb_pass else "BREACH",
            },
        ]
    )

    # Compare naive i.i.d. transaction-level SE vs correct Account-Clustered Delta-Method SE!
    def _naive_prop_se(k_c: float, n_c: float, k_t: float, n_t: float, scale: float) -> float:
        p_c, p_t = k_c / n_c, k_t / n_t
        return float(scale * np.sqrt(p_c * (1.0 - p_c) / n_c + p_t * (1.0 - p_t) / n_t))

    naive_insult_se = _naive_prop_se(
        false_declines[c_mask].sum(), legit_txns[c_mask].sum(),
        false_declines[t_mask].sum(), legit_txns[t_mask].sum(),
        100.0,
    )
    naive_cb_se = _naive_prop_se(
        fraud_chargebacks[c_mask].sum(), txns[c_mask].sum(),
        fraud_chargebacks[t_mask].sum(), txns[t_mask].sum(),
        10000.0,
    )

    clustering_df = pd.DataFrame(
        [
            {
                "metric": "Legit False-Decline Rate (%)",
                "naive_txn_level_se": round(naive_insult_se, 5),
                "cluster_delta_method_se": round(insult_delta["se_cluster_delta"], 5),
                "se_inflation_factor": round(insult_delta["se_cluster_delta"] / max(naive_insult_se, 1e-12), 2),
            },
            {
                "metric": "Fraud Chargeback Rate (bps)",
                "naive_txn_level_se": round(naive_cb_se, 3),
                "cluster_delta_method_se": round(cb_delta["se_cluster_delta"], 3),
                "se_inflation_factor": round(cb_delta["se_cluster_delta"] / max(naive_cb_se, 1e-12), 2),
            },
        ]
    )

    srm_dict = srm.__dict__.copy()
    srm_dict["cuped_account_var_reduction_pct"] = round(cuped_acct["variance_reduction_pct"], 2)

    return RiskABResult(
        scorecard_df=scorecard_df,
        clustering_se_audit_df=clustering_df,
        srm_summary=srm_dict,
        ship_decision=ship_decision,
        n_accounts=n_accounts,
        n_transactions=n_total_txns,
    )
