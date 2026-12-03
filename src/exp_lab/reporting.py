"""Dark-theme executive charts for the Risk and Product Experimentation Lab."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update(
    {
        "figure.facecolor": "#0F172A",
        "axes.facecolor": "#1E293B",
        "axes.edgecolor": "#334155",
        "axes.labelcolor": "#E2E8F0",
        "text.color": "#F8FAFC",
        "xtick.color": "#CBD5E1",
        "ytick.color": "#CBD5E1",
        "grid.color": "#334155",
        "grid.alpha": 0.45,
        "font.size": 10.2,
        "axes.titlesize": 11.8,
        "axes.titleweight": "bold",
    }
)


def plot_cuped_and_peeking(
    cuped_df: pd.DataFrame,
    peeking_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Two-panel chart: CUPED/CUPAC variance reduction & Peeking vs Sequential false positives."""
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2), dpi=180)

    # Panel A: Variance Reduction & Equivalent Sample Savings (Real Criteo)
    ax = axes[0]
    visit_sub = cuped_df[cuped_df["metric"] == "visit"]
    conv_sub = cuped_df[cuped_df["metric"] == "conversion"]
    est_labels = ["Unadjusted\nDiff-in-Means", "Linear CUPED\n(Pre-Covariates)", "ML CUPAC\n(Cross-Fit GBDT)"]
    x = np.arange(len(est_labels))
    w = 0.35
    b1 = ax.bar(x - w / 2, visit_sub["variance_reduction_pct"], width=w, color="#38BDF8", label="Visit Rate")
    b2 = ax.bar(x + w / 2, conv_sub["variance_reduction_pct"], width=w, color="#34D399", label="Conversion Rate")
    ax.set_xticks(x)
    ax.set_xticklabels(est_labels, fontsize=9.2)
    ymax = max(float(cuped_df["variance_reduction_pct"].max()) * 1.28, 30.0)
    ax.set_ylim(0, ymax)
    ax.set_ylabel("Variance Reduction / Sample Savings (%)")
    ax.set_title("A. CUPED & ML CUPAC Sample Savings (Real Criteo A/B)")
    ax.grid(axis="y", linestyle="--")
    ax.legend(frameon=True, facecolor="#0F172A", edgecolor="#334155", fontsize=8.8)
    for bars in (b1, b2):
        for b in bars:
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + ymax * 0.02,
                f"{b.get_height():.1f}%",
                ha="center",
                fontsize=8.6,
                fontweight="bold",
            )

    # Panel B: Empirical A/A False Positive Rate across 20 Daily Peeks
    ax2 = axes[1]
    short = ["Fixed Horizon\n(1 Look)", "Naive Daily\nPeeking (20x)", "O'Brien-Fleming\n(20 Looks)", "Always-Valid\nmSPRT (20 Looks)"]
    fprs = peeking_df["empirical_false_positive_rate_pct"].to_numpy()
    colors = ["#38BDF8", "#FB7185", "#F59E0B", "#34D399"]
    bars2 = ax2.bar(short, fprs, width=0.52, color=colors)
    ax2.axhline(5.0, color="#FACC15", linestyle="--", linewidth=1.8, label="Nominal 5.0% Alpha Limit")
    ax2.set_ylim(0, max(float(fprs.max()) * 1.28, 12.0))
    ax2.set_ylabel("Empirical A/A False Positive Rate (%)")
    ax2.set_title("B. Peeking Inflation vs Sequential Control (350 Real A/A Runs)")
    ax2.grid(axis="y", linestyle="--")
    ax2.legend(frameon=True, facecolor="#0F172A", edgecolor="#334155", fontsize=8.6)
    for b in bars2:
        ax2.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + max(float(fprs.max()) * 0.03, 0.5),
            f"{b.get_height():.1f}%",
            ha="center",
            fontsize=8.8,
            fontweight="bold",
        )

    fig.tight_layout(pad=2.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_uplift_deciles(
    uplift_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Two-panel chart: Real Criteo Uplift by Decile & Cumulative Incremental Visits."""
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.1), dpi=180)

    # Panel A: Observed Incremental Lift by Predicted Uplift Decile
    ax = axes[0]
    decs = uplift_df["uplift_decile"].to_numpy()
    lifts = uplift_df["observed_lift_pp"].to_numpy()
    ses = uplift_df["se_pp"].to_numpy() * 1.96
    bar_cols = ["#34D399" if v > 0 else "#FB7185" for v in lifts]
    ax.bar(decs, lifts, yerr=ses, capsize=3, width=0.65, color=bar_cols, alpha=0.9, ecolor="#E2E8F0")
    ax.axhline(0.0, color="#94A3B8", linewidth=1.0)
    ax.set_xticks(decs)
    ax.set_xlabel("Predicted Uplift Decile (1 = Highest Predicted Lift)")
    ax.set_ylabel("Observed Incremental Visit Lift (percentage points)")
    ax.set_title("A. Real Criteo Holdout Lift by Uplift Decile (95% CI)")
    ax.grid(axis="y", linestyle="--")

    # Panel B: Cumulative Incremental Visits Captured vs Random Targeting
    ax2 = axes[1]
    pct_targeted = np.concatenate([[0.0], np.arange(1, 11) * 10.0])
    inc_per_dec = (uplift_df["observed_lift_pp"].to_numpy() / 100.0) * uplift_df["n_users"].to_numpy()
    cum_inc = np.concatenate([[0.0], np.cumsum(inc_per_dec)])
    total_inc = cum_inc[-1]
    random_line = pct_targeted / 100.0 * total_inc

    ax2.plot(pct_targeted, cum_inc, color="#38BDF8", marker="o", linewidth=2.6, label="T-Learner Uplift Targeting")
    ax2.plot(pct_targeted, random_line, color="#94A3B8", linestyle="--", linewidth=1.8, label="Random Targeting Baseline")
    ax2.fill_between(pct_targeted, random_line, cum_inc, color="#38BDF8", alpha=0.14)
    ax2.set_xlabel("Share of Users Targeted (%)")
    ax2.set_ylabel("Cumulative Incremental Visits (Holdout)")
    ax2.set_title("B. Cumulative Uplift Curve (Real Holdout Targeting)")
    ax2.grid(True, linestyle="--")
    ax2.legend(frameon=True, facecolor="#0F172A", edgecolor="#334155", fontsize=8.8)

    fig.tight_layout(pad=2.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_risk_guardrail_scorecard(
    scorecard_df: pd.DataFrame,
    clustering_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Two-panel chart: Simulated Payments Risk A/B Decision Scorecard & Cluster SE Inflation."""
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.1), dpi=180)

    # Panel A: Standardized Z-Scores & Decision Bounds across Primary OEC + Guardrails
    ax = axes[0]
    labels = [
        "Primary OEC:\nNet Margin $/1k Txns\n(Higher is better)",
        "Guardrail 1:\nFalse-Decline Insult\n(Lower is better)",
        "Guardrail 2:\nFraud Chargeback bps\n(Lower is better)",
    ]
    lifts = scorecard_df["lift"].to_numpy()
    ses = scorecard_df["se_cluster_delta"].to_numpy()
    z_vals = lifts / np.maximum(ses, 1e-12)
    y_pos = np.arange(len(labels))
    colors = ["#34D399", "#38BDF8", "#F59E0B"]
    bars = ax.barh(y_pos, z_vals, height=0.48, color=colors)
    ax.axvline(0.0, color="#E2E8F0", linewidth=1.1)
    ax.axvline(1.96, color="#34D399", linestyle=":", linewidth=1.4, label="+1.96 (p=0.05 Win)")
    ax.axvline(-1.96, color="#38BDF8", linestyle=":", linewidth=1.4, label="-1.96 (p=0.05 Reduction)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.8)
    ax.invert_yaxis()
    z_pad = max(abs(z_vals).max() * 1.45, 4.0)
    ax.set_xlim(-z_pad, z_pad)
    ax.set_xlabel("Cluster-Robust Z-Statistic (Treatment minus Control)")
    ax.set_title("A. Payments Risk A/B Scorecard (Simulated 452k Txns)")
    ax.grid(axis="x", linestyle="--")
    ax.legend(frameon=True, facecolor="#0F172A", edgecolor="#334155", fontsize=8.0, loc="lower right")
    for b, lift, st in zip(bars, lifts, scorecard_df["status"]):
        w_val = b.get_width()
        if abs(w_val) > 10.0:
            ax.text(w_val * 0.5, b.get_y() + b.get_height() / 2, f"{lift:+.2f} ({st})", va="center", ha="center", fontsize=8.3, fontweight="bold", color="#0F172A")
        else:
            x_txt = w_val + (0.45 if w_val >= 0 else -0.45)
            ha = "left" if w_val >= 0 else "right"
            ax.text(x_txt, b.get_y() + b.get_height() / 2, f"{lift:+.2f} ({st})", va="center", ha=ha, fontsize=8.3, fontweight="bold")

    # Panel B: Why Account-Level Randomization Requires Cluster-Robust Delta-Method SEs
    ax2 = axes[1]
    m_labels = ["False-Decline\nRate (%)", "Fraud Chargeback\nRate (bps)"]
    infl = clustering_df["se_inflation_factor"].to_numpy()
    bars2 = ax2.bar(m_labels, infl, width=0.45, color=["#FB7185", "#F59E0B"])
    ax2.axhline(1.0, color="#94A3B8", linestyle="--", linewidth=1.6, label="Naive Txn-Level SE Baseline (1.0x)")
    ax2.set_ylim(0, max(float(infl.max()) * 1.32, 2.2))
    ax2.set_ylabel("True Cluster SE / Naive Txn-Level SE (x)")
    ax2.set_title("B. SE Underestimation When Ignoring Account Clustering")
    ax2.grid(axis="y", linestyle="--")
    ax2.legend(frameon=True, facecolor="#0F172A", edgecolor="#334155", fontsize=8.5)
    for b in bars2:
        ax2.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 0.06,
            f"{b.get_height():.2f}x wider SE",
            ha="center",
            fontsize=9.2,
            fontweight="bold",
        )

    fig.tight_layout(pad=2.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
