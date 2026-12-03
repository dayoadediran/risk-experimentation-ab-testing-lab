"""End-to-end runner for the Risk and Product Experimentation Lab."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from exp_lab.criteo_pipeline import run_criteo_real_ab_suite
from exp_lab.reporting import (
    plot_cuped_and_peeking,
    plot_risk_guardrail_scorecard,
    plot_uplift_deciles,
)
from exp_lab.risk_guardrail_experiment import run_payments_risk_guardrail_ab


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Risk & Product Experimentation pipeline.")
    parser.add_argument("--skip-criteo", action="store_true")
    parser.add_argument("--skip-plots", action="store_true")
    parser.add_argument("--sample-n", type=int, default=400_000)
    args = parser.parse_args()

    out_dir = ROOT / "outputs"
    tables_dir = out_dir / "tables"
    charts_dir = out_dir / "charts"
    tables_dir.mkdir(parents=True, exist_ok=True)
    charts_dir.mkdir(parents=True, exist_ok=True)

    summary: dict = {}

    # Track 2: Simulated 80k-Account (~450k-Txn) Payments Risk Guardrail A/B Experiment
    print("\n[1/2] Running Track 2: Simulated Payments Risk Policy A/B Test (80k Stratified Accounts)...")
    risk_res = run_payments_risk_guardrail_ab(n_accounts=80000, seed=42)
    risk_res.scorecard_df.to_csv(tables_dir / "risk_ab_guardrail_scorecard.csv", index=False)
    risk_res.clustering_se_audit_df.to_csv(tables_dir / "risk_ab_cluster_se_audit.csv", index=False)
    print(f"  -> Simulated {risk_res.n_accounts:,} accounts ({risk_res.n_transactions:,} txns) | Decision: {risk_res.ship_decision}")
    print(risk_res.scorecard_df.to_string(index=False))
    print("\n  -> Account Clustering SE Audit:")
    print(risk_res.clustering_se_audit_df.to_string(index=False))

    summary["payments_risk_ab_simulated"] = {
        "n_accounts": risk_res.n_accounts,
        "n_transactions": risk_res.n_transactions,
        "ship_decision": risk_res.ship_decision,
        "srm": risk_res.srm_summary,
        "scorecard": risk_res.scorecard_df.to_dict(orient="records"),
        "clustering_se_audit": risk_res.clustering_se_audit_df.to_dict(orient="records"),
    }

    # Track 1: Real 13.98M-Row Criteo Randomized A/B Test
    pq_path = ROOT / "data" / "processed" / "criteo_uplift_14m.parquet"
    criteo_res = None
    if (not args.skip_criteo) and pq_path.exists():
        print("\n[2/2] Running Track 1: Real 13.98M-Row Criteo Randomized A/B Test Suite...")
        criteo_res = run_criteo_real_ab_suite(pq_path, ROOT / "sql", sample_n=args.sample_n, seed=42)
        criteo_res["itt_df"].to_csv(tables_dir / "criteo_01_itt_14m.csv", index=False)
        criteo_res["balance_df"].to_csv(tables_dir / "criteo_02_covariate_balance.csv", index=False)
        criteo_res["cuped_df"].to_csv(tables_dir / "criteo_03_cuped_variance_reduction.csv", index=False)
        criteo_res["peeking_df"].to_csv(tables_dir / "criteo_04_peeking_vs_sequential.csv", index=False)
        criteo_res["uplift_df"].to_csv(tables_dir / "criteo_05_uplift_deciles.csv", index=False)

        print(f"  -> Queried {criteo_res['n_total_users']:,} REAL randomized A/B test rows! Max |SMD| all={criteo_res['max_abs_smd_all_features']:.5f}, balanced={criteo_res['max_abs_smd_balanced']:.5f} ({criteo_res['balanced_covariates_used']})")
        print("  -> SRM Clean:", criteo_res["srm_clean"])
        print("  -> SRM 1% Bug:", criteo_res["srm_injected_1pct_drop"])
        print("\n  -> Full 13.98M ITT Readout:")
        print(criteo_res["itt_df"].to_string(index=False))
        print("\n  -> CUPED & ML CUPAC Variance Reduction:")
        print(criteo_res["cuped_df"].to_string(index=False))
        print("\n  -> Empirical Peeking vs Sequential Boundaries:")
        print(criteo_res["peeking_df"].to_string(index=False))
        print("\n  -> Uplift Deciles (Holdout):")
        print(criteo_res["uplift_df"].to_string(index=False))

        summary["criteo_14m_real_track"] = {
            "n_total_users": criteo_res["n_total_users"],
            "max_abs_smd_all_features": criteo_res["max_abs_smd_all_features"],
            "balanced_covariates_used": criteo_res["balanced_covariates_used"],
            "max_abs_smd_balanced": criteo_res["max_abs_smd_balanced"],
            "srm_clean": criteo_res["srm_clean"],
            "srm_injected_1pct_drop": criteo_res["srm_injected_1pct_drop"],
            "itt": criteo_res["itt_df"].to_dict(orient="records"),
            "cuped": criteo_res["cuped_df"].to_dict(orient="records"),
            "peeking": criteo_res["peeking_df"].to_dict(orient="records"),
            "uplift_deciles": criteo_res["uplift_df"].to_dict(orient="records"),
        }
    else:
        print("\n[2/2] Criteo Parquet not found (or --skip-criteo set); skipped Track 1.")

    if not args.skip_plots:
        plot_risk_guardrail_scorecard(
            risk_res.scorecard_df,
            risk_res.clustering_se_audit_df,
            charts_dir / "03_payments_risk_ab_guardrail_scorecard.png",
        )
        if criteo_res is not None:
            plot_cuped_and_peeking(
                criteo_res["cuped_df"],
                criteo_res["peeking_df"],
                charts_dir / "01_criteo_14m_cuped_and_peeking.png",
            )
            plot_uplift_deciles(
                criteo_res["uplift_df"],
                charts_dir / "02_criteo_uplift_targeting_deciles.png",
            )

    (out_dir / "summary_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[complete] Saved all outputs to {out_dir}")


if __name__ == "__main__":
    main()
