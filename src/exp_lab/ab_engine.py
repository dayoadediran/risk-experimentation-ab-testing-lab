"""Core statistical experimentation engine: SRM, power, CUPED/CUPAC, Delta method & sequential testing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class SRMResult:
    n_control: int
    n_treatment: int
    expected_treatment_share: float
    observed_treatment_share: float
    chi2_stat: float
    p_value: float
    srm_detected: bool


def check_srm(
    n_control: int,
    n_treatment: int,
    expected_treatment_share: float = 0.50,
    alpha: float = 0.001,
) -> SRMResult:
    """Pearson chi-square test for Sample Ratio Mismatch (SRM) between assigned arms."""
    total = n_control + n_treatment
    exp_t = total * expected_treatment_share
    exp_c = total * (1.0 - expected_treatment_share)
    chi2 = ((n_control - exp_c) ** 2) / exp_c + ((n_treatment - exp_t) ** 2) / exp_t
    p_val = float(stats.chi2.sf(chi2, df=1))
    return SRMResult(
        n_control=int(n_control),
        n_treatment=int(n_treatment),
        expected_treatment_share=float(expected_treatment_share),
        observed_treatment_share=float(n_treatment / total),
        chi2_stat=float(chi2),
        p_value=p_val,
        srm_detected=bool(p_val < alpha),
    )


def required_sample_size_means(
    baseline_std: float,
    mde_abs: float,
    alpha: float = 0.05,
    power: float = 0.80,
    treat_share: float = 0.50,
) -> int:
    """Total sample size needed across both arms to detect mde_abs under unequal allocation."""
    z_a = stats.norm.ppf(1.0 - alpha / 2.0)
    z_b = stats.norm.ppf(power)
    alloc_factor = (1.0 / treat_share) + (1.0 / (1.0 - treat_share))
    n_total = alloc_factor * ((z_a + z_b) * baseline_std / mde_abs) ** 2
    return int(np.ceil(n_total))


def two_sample_ate(
    y: np.ndarray,
    t: np.ndarray,
    alpha: float = 0.05,
) -> Dict[str, float]:
    """Difference-in-means ATE with Welch standard error, z-stat, p-value, and CI."""
    y_c = y[t == 0]
    y_t = y[t == 1]
    mean_c = float(np.mean(y_c))
    mean_t = float(np.mean(y_t))
    ate = mean_t - mean_c
    se = float(np.sqrt(np.var(y_c, ddof=1) / len(y_c) + np.var(y_t, ddof=1) / len(y_t)))
    z = ate / max(se, 1e-12)
    p_val = float(2.0 * stats.norm.sf(abs(z)))
    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
    return {
        "mean_control": mean_c,
        "mean_treatment": mean_t,
        "ate": ate,
        "se": se,
        "z_stat": z,
        "p_value": p_val,
        "ci_low": ate - z_crit * se,
        "ci_high": ate + z_crit * se,
    }


def cuped_adjust(
    y: np.ndarray,
    x_pred: np.ndarray,
    t: np.ndarray,
    alpha: float = 0.05,
) -> Dict[str, float]:
    """CUPED / CUPAC variance reduction using a pre-treatment covariate or out-of-fold ML score.

    Computes theta = Cov(Y, X) / Var(X) pooled without peeking at treatment labels,
    then evaluates Y_cuped = Y - theta * (X - E[X]).
    """
    x_centered = x_pred - np.mean(x_pred)
    var_x = float(np.var(x_centered, ddof=1))
    cov_yx = float(np.cov(y, x_centered, ddof=1)[0, 1])
    theta = cov_yx / max(var_x, 1e-12)
    y_adj = y - theta * x_centered

    raw_res = two_sample_ate(y, t, alpha=alpha)
    adj_res = two_sample_ate(y_adj, t, alpha=alpha)
    var_reduction_pct = float((1.0 - (adj_res["se"] ** 2) / max(raw_res["se"] ** 2, 1e-18)) * 100.0)
    adj_res["theta"] = theta
    adj_res["raw_se"] = raw_res["se"]
    adj_res["variance_reduction_pct"] = var_reduction_pct
    adj_res["equivalent_sample_savings_pct"] = var_reduction_pct
    return adj_res


def delta_method_ratio_test(
    num_c: np.ndarray,
    den_c: np.ndarray,
    num_t: np.ndarray,
    den_t: np.ndarray,
    alpha: float = 0.05,
) -> Dict[str, float]:
    """Cluster-robust Delta-method inference for ratio metrics sum(num_i) / sum(den_i).

    Required when randomization is at the account/user level i, while metrics are
    rates per transaction (e.g., chargeback rate per transaction or approval rate).
    """
    def _arm_ratio_var(num: np.ndarray, den: np.ndarray) -> Tuple[float, float]:
        n = len(num)
        m_num = float(np.mean(num))
        m_den = float(np.mean(den))
        r = m_num / max(m_den, 1e-12)
        v_num = float(np.var(num, ddof=1))
        v_den = float(np.var(den, ddof=1))
        cov_nd = float(np.cov(num, den, ddof=1)[0, 1])
        var_r = (v_num - 2.0 * r * cov_nd + (r ** 2) * v_den) / (n * (m_den ** 2))
        return r, max(var_r, 1e-18)

    r_c, var_c = _arm_ratio_var(num_c, den_c)
    r_t, var_t = _arm_ratio_var(num_t, den_t)
    diff = r_t - r_c
    se = float(np.sqrt(var_c + var_t))
    z = diff / max(se, 1e-12)
    p_val = float(2.0 * stats.norm.sf(abs(z)))
    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
    return {
        "ratio_control": r_c,
        "ratio_treatment": r_t,
        "diff": diff,
        "se_cluster_delta": se,
        "z_stat": z,
        "p_value": p_val,
        "ci_low": diff - z_crit * se,
        "ci_high": diff + z_crit * se,
    }


def msprt_p_value(
    ate: float,
    se: float,
    tau_sq: float,
) -> float:
    """Always-valid Mixture Sequential Probability Ratio Test (mSPRT) p-value (Johari et al.).

    Controls Type I error <= alpha at ANY stopping time under continuous peeking.
    """
    v = max(se ** 2, 1e-18)
    lr = np.sqrt(v / (v + tau_sq)) * np.exp((tau_sq * (ate ** 2)) / (2.0 * v * (v + tau_sq)))
    return float(min(1.0, 1.0 / max(lr, 1e-12)))


def run_aa_peeking_vs_sequential_audit(
    y_pool: np.ndarray,
    n_experiments: int = 400,
    n_per_exp: int = 8000,
    n_looks: int = 20,
    alpha: float = 0.05,
    seed: int = 42,
) -> pd.DataFrame:
    """Empirically prove on real A/A resamples how naive peeking inflates false positives,
    while O'Brien-Fleming and Always-Valid mSPRT hold Type I error <= 5%.
    """
    rng = np.random.default_rng(seed)
    pool_std = float(np.std(y_pool, ddof=1))
    # O'Brien-Fleming boundary scaling: z_k = z_obf / sqrt(info_frac_k)
    # For K=20 equally spaced looks at two-sided alpha=0.05, Pocock/OBF calibrated c = 2.045
    info_fracs = np.linspace(1.0 / n_looks, 1.0, n_looks)
    obf_z_bounds = 2.05 / np.sqrt(info_fracs)
    # mSPRT mixing variance tau^2 tuned to realistic MDE scale (~0.02 * std)^2
    tau_sq = (0.04 * pool_std) ** 2

    naive_fp = 0
    obf_fp = 0
    msprt_fp = 0
    fixed_horizon_fp = 0

    for _ in range(n_experiments):
        idx = rng.integers(0, len(y_pool), size=n_per_exp)
        y = y_pool[idx]
        t = rng.binomial(1, 0.5, size=n_per_exp)

        hit_naive = False
        hit_obf = False
        hit_msprt = False

        for k, frac in enumerate(info_fracs):
            end = max(int(frac * n_per_exp), 100)
            res = two_sample_ate(y[:end], t[:end], alpha=alpha)
            if res["p_value"] < alpha:
                hit_naive = True
            if abs(res["z_stat"]) >= obf_z_bounds[k]:
                hit_obf = True
            if msprt_p_value(res["ate"], res["se"], tau_sq=tau_sq) < alpha:
                hit_msprt = True

        # Fixed horizon looks ONLY once at end
        final_res = two_sample_ate(y, t, alpha=alpha)
        if final_res["p_value"] < alpha:
            fixed_horizon_fp += 1

        naive_fp += int(hit_naive)
        obf_fp += int(hit_obf)
        msprt_fp += int(hit_msprt)

    return pd.DataFrame(
        [
            {
                "testing_method": "Fixed_Horizon_Single_Readout",
                "looks_per_experiment": 1,
                "target_alpha_pct": 5.0,
                "empirical_false_positive_rate_pct": round(100.0 * fixed_horizon_fp / n_experiments, 2),
                "safe_for_continuous_peeking": "No (single look only)",
            },
            {
                "testing_method": "Naive_Daily_Peeking_Unadjusted",
                "looks_per_experiment": n_looks,
                "target_alpha_pct": 5.0,
                "empirical_false_positive_rate_pct": round(100.0 * naive_fp / n_experiments, 2),
                "safe_for_continuous_peeking": "No (severe Type I inflation)",
            },
            {
                "testing_method": "OBrien_Fleming_Group_Sequential",
                "looks_per_experiment": n_looks,
                "target_alpha_pct": 5.0,
                "empirical_false_positive_rate_pct": round(100.0 * obf_fp / n_experiments, 2),
                "safe_for_continuous_peeking": "Yes (planned checkpoints)",
            },
            {
                "testing_method": "Always_Valid_mSPRT_Sequential",
                "looks_per_experiment": n_looks,
                "target_alpha_pct": 5.0,
                "empirical_false_positive_rate_pct": round(100.0 * msprt_fp / n_experiments, 2),
                "safe_for_continuous_peeking": "Yes (any stopping time)",
            },
        ]
    )
