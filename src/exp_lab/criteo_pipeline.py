"""Real 13.98M-row Criteo Randomized A/B Testing Pipeline (DuckDB + CUPED + Sequential + Uplift)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import duckdb
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

from exp_lab.ab_engine import (
    check_srm,
    cuped_adjust,
    required_sample_size_means,
    run_aa_peeking_vs_sequential_audit,
    two_sample_ate,
)

FEATURE_COLS = [f"f{i}" for i in range(12)]


def run_criteo_real_ab_suite(
    parquet_path: Path,
    sql_dir: Path,
    sample_n: int = 400_000,
    seed: int = 42,
) -> Dict[str, object]:
    """Execute full 13.98M-row DuckDB SRM/Balance audit + CUPED + Peeking + Uplift targeting."""
    con = duckdb.connect()
    con.execute(f"CREATE VIEW criteo_ab AS SELECT * FROM '{parquet_path.as_posix()}';")

    # 1. Exact 13.98M-row SQL aggregation for SRM & Covariate Balance
    sql_text = (sql_dir / "exp_01_srm_and_balance.sql").read_text(encoding="utf-8")
    arm_df = con.execute(sql_text).df()
    ctrl = arm_df[arm_df["treatment"] == 0].iloc[0]
    trt = arm_df[arm_df["treatment"] == 1].iloc[0]

    n_c = int(ctrl["n_users"])
    n_t = int(trt["n_users"])
    n_total = n_c + n_t

    # Criteo Uplift v2.1 design allocation is 85% treatment / 15% control
    srm_clean = check_srm(n_c, n_t, expected_treatment_share=0.85, alpha=0.001)
    # Demonstrate an injected 1.0% logging drop in control events (classic prod bug)
    srm_buggy = check_srm(int(n_c * 0.99), n_t, expected_treatment_share=0.85, alpha=0.001)

    # Full 13.98M-row ITT exact readout (Visit & Conversion)
    itt_rows = []
    for metric in ["visit", "conversion"]:
        m_c = float(ctrl[f"{metric}_rate"])
        m_t = float(trt[f"{metric}_rate"])
        s_c = float(ctrl[f"{metric}_std"])
        s_t = float(trt[f"{metric}_std"])
        ate = m_t - m_c
        se = float(np.sqrt((s_c ** 2) / n_c + (s_t ** 2) / n_t))
        z = ate / se
        p_val = float(2.0 * stats.norm.sf(abs(z)))
        itt_rows.append(
            {
                "metric": metric,
                "n_total_users": n_total,
                "control_rate_pct": round(100.0 * m_c, 4),
                "treatment_rate_pct": round(100.0 * m_t, 4),
                "abs_lift_pp": round(100.0 * ate, 4),
                "rel_lift_pct": round(100.0 * ate / max(m_c, 1e-12), 2),
                "se_pp": round(100.0 * se, 5),
                "z_stat": round(z, 2),
                "p_value": p_val,
            }
        )
    itt_df = pd.DataFrame(itt_rows)

    # Pre-treatment covariate balance (Standardized Mean Difference across all 13.98M rows)
    bal_rows = []
    for f in FEATURE_COLS:
        mc, sc = float(ctrl[f"mean_{f}"]), float(ctrl[f"std_{f}"])
        mt, st = float(trt[f"mean_{f}"]), float(trt[f"std_{f}"])
        pooled_sd = float(np.sqrt(0.5 * (sc ** 2 + st ** 2)))
        smd = (mt - mc) / max(pooled_sd, 1e-12)
        bal_rows.append({"feature": f, "control_mean": round(mc, 5), "treatment_mean": round(mt, 5), "smd": round(smd, 5)})
    balance_df = pd.DataFrame(bal_rows)

    # Identify strictly balanced pre-treatment covariates (|SMD| < 0.01) to avoid post-treatment CUPED bias!
    # In real Criteo v2.1, features with |SMD| >= 0.01 exhibit slight post-assignment drift.
    balanced_features = balance_df.loc[balance_df["smd"].abs() < 0.01, "feature"].tolist()
    if len(balanced_features) < 2:
        balanced_features = FEATURE_COLS[:4]

    # 2. Deterministic sample for out-of-fold CUPED / CUPAC, Sequential Peeking, and Uplift
    sample_df = con.execute(
        f"""
        SELECT f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, treatment, visit, conversion
        FROM criteo_ab
        USING SAMPLE {int(sample_n)} ROWS (reservoir, {int(seed)});
        """
    ).df()
    con.close()

    X_bal = sample_df[balanced_features].to_numpy(dtype=np.float32)
    X_all = sample_df[FEATURE_COLS].to_numpy(dtype=np.float32)
    t = sample_df["treatment"].to_numpy(dtype=int)
    y_visit = sample_df["visit"].to_numpy(dtype=float)
    y_conv = sample_df["conversion"].to_numpy(dtype=float)

    # Cross-fitted pre-treatment predictors strictly on balanced covariates (|SMD| < 0.01)
    kf = KFold(n_splits=3, shuffle=True, random_state=seed)
    cuped_rows = []
    for metric_name, y_vec in [("visit", y_visit), ("conversion", y_conv)]:
        oof_linear = np.zeros(len(y_vec), dtype=float)
        oof_ml = np.zeros(len(y_vec), dtype=float)
        for tr_idx, va_idx in kf.split(X_bal):
            ridge = Ridge(alpha=10.0)
            ridge.fit(X_bal[tr_idx], y_vec[tr_idx])
            oof_linear[va_idx] = ridge.predict(X_bal[va_idx])

            gbm = HistGradientBoostingClassifier(max_depth=4, max_iter=80, learning_rate=0.08, random_state=seed)
            gbm.fit(X_bal[tr_idx], y_vec[tr_idx].astype(int))
            oof_ml[va_idx] = gbm.predict_proba(X_bal[va_idx])[:, 1]

        raw_ate = two_sample_ate(y_vec, t)
        lin_cuped = cuped_adjust(y_vec, oof_linear, t)
        ml_cupac = cuped_adjust(y_vec, oof_ml, t)

        # Sample size needed to detect a 5% relative lift at 80% power, 5% alpha, 50/50 split
        mde_5pct = max(raw_ate["mean_control"] * 0.05, 1e-5)
        n_raw = required_sample_size_means(float(np.std(y_vec, ddof=1)), mde_5pct, treat_share=0.50)
        n_lin = int(np.ceil(n_raw * (1.0 - lin_cuped["variance_reduction_pct"] / 100.0)))
        n_ml = int(np.ceil(n_raw * (1.0 - ml_cupac["variance_reduction_pct"] / 100.0)))

        for meth, res_obj, vr_pct, n_req in [
            ("Unadjusted_Difference_in_Means", raw_ate, 0.0, n_raw),
            ("Linear_CUPED_Balanced_Covariates", lin_cuped, lin_cuped["variance_reduction_pct"], n_lin),
            ("ML_CUPAC_Balanced_CrossFit_GBDT", ml_cupac, ml_cupac["variance_reduction_pct"], n_ml),
        ]:
            cuped_rows.append(
                {
                    "metric": metric_name,
                    "estimator": meth,
                    "ate_pp": round(100.0 * res_obj["ate"], 4),
                    "se_pp": round(100.0 * res_obj["se"], 5),
                    "variance_reduction_pct": round(vr_pct, 2),
                    "sample_needed_for_5pct_rel_mde": n_req,
                }
            )
    cuped_df = pd.DataFrame(cuped_rows)

    # 3. Empirical Peeking vs O'Brien-Fleming vs Always-Valid mSPRT on real Criteo visit outcomes
    peeking_df = run_aa_peeking_vs_sequential_audit(
        y_pool=y_visit,
        n_experiments=350,
        n_per_exp=6000,
        n_looks=20,
        alpha=0.05,
        seed=seed,
    )

    # 4. Heterogeneous Treatment Effects (T-Learner Uplift Deciles on Real Holdout, balanced features only!)
    half = len(sample_df) // 2
    X_tr, X_te = X_bal[:half], X_bal[half:]
    t_tr, t_te = t[:half], t[half:]
    y_tr, y_te = y_visit[:half], y_visit[half:]

    m_ctrl = HistGradientBoostingClassifier(max_depth=4, max_iter=100, learning_rate=0.07, random_state=seed)
    m_trt = HistGradientBoostingClassifier(max_depth=4, max_iter=100, learning_rate=0.07, random_state=seed)
    m_ctrl.fit(X_tr[t_tr == 0], y_tr[t_tr == 0].astype(int))
    m_trt.fit(X_tr[t_tr == 1], y_tr[t_tr == 1].astype(int))

    pred_uplift = m_trt.predict_proba(X_te)[:, 1] - m_ctrl.predict_proba(X_te)[:, 1]
    te_df = pd.DataFrame({"pred_uplift": pred_uplift, "treatment": t_te, "visit": y_te})
    te_df["decile"] = pd.qcut(te_df["pred_uplift"].rank(method="first"), 10, labels=list(range(10, 0, -1)))

    uplift_rows = []
    for dec in range(1, 11):
        sub = te_df[te_df["decile"] == dec]
        ate_d = two_sample_ate(sub["visit"].to_numpy(), sub["treatment"].to_numpy())
        uplift_rows.append(
            {
                "uplift_decile": dec,
                "n_users": int(len(sub)),
                "control_visit_pct": round(100.0 * ate_d["mean_control"], 3),
                "treatment_visit_pct": round(100.0 * ate_d["mean_treatment"], 3),
                "observed_lift_pp": round(100.0 * ate_d["ate"], 3),
                "se_pp": round(100.0 * ate_d["se"], 3),
            }
        )
    uplift_df = pd.DataFrame(uplift_rows)

    return {
        "n_total_users": n_total,
        "srm_clean": srm_clean.__dict__,
        "srm_injected_1pct_drop": srm_buggy.__dict__,
        "max_abs_smd_all_features": float(balance_df["smd"].abs().max()),
        "balanced_covariates_used": balanced_features,
        "max_abs_smd_balanced": float(balance_df.loc[balance_df["feature"].isin(balanced_features), "smd"].abs().max()),
        "itt_df": itt_df,
        "balance_df": balance_df,
        "cuped_df": cuped_df,
        "peeking_df": peeking_df,
        "uplift_df": uplift_df,
    }
