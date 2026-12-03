# Risk and Product Experimentation Lab (A/B Testing)

Production experimentation mechanics tested on **13,979,592 real randomized A/B test users** (Criteo Uplift v2.1 queried in DuckDB SQL) plus a separate **simulated 80,000-account (451,982-transaction) payments risk policy A/B test** with non-inferiority guardrails and cluster-robust standard errors.

## Why this repo exists

Running an A/B test in credit or fraud risk fails in four predictable ways: broken traffic splits (SRM), leaking post-treatment covariates into CUPED, peeking at p-values every morning, and computing naive transaction-level standard errors when randomization happened at the account level. This repo catches and measures all four.

## Part A: Real 13.98M-row randomized A/B test (Criteo Uplift v2.1)

- **SRM & balance audit across all 13,979,592 rows (real):** Control (`2,096,937`) vs Treatment (`11,882,655`) matched the 85/15 design split cleanly (`85.00001%`, chi-square `p = 0.9989`). Injecting a realistic 1.0% logging drop in control events triggered an immediate SRM halt (`p = 1.0e-40`).
- **Catching leaky covariates before CUPED (real):** Checking Standardized Mean Differences (`SMD`) across `f0..f11` flagged 8 features with real imbalance (`|SMD|` up to **0.0488** on `f3` and `f6`), which biased naive CUPED estimates. Filtering strictly to balanced covariates (`f0, f2, f4, f11`, max `|SMD| = 0.0080`) kept treatment lift clean while still cutting variance by **9.1% to 13.1%** with Linear CUPED and **23.7%** on visits with cross-fitted ML CUPAC (cutting sample needed for a 5% relative MDE from **380.8k** to **290.6k** users).
- **Daily peeking vs sequential boundaries across 350 real A/A runs (real):** Fixed-horizon single readouts held **4.86%** false positives (on the 5.0% target). Peeking 20 times without adjustment exploded false positives to **25.14%** (5x inflation). O'Brien-Fleming held **4.86%**, and Always-Valid mSPRT held **0.29%** at any stopping time.
- **Uplift targeting on real holdout (real):** Overall visit lift across 13.98M users was **+1.03 pp** (3.82% to 4.85%, +27.1% relative; conversion lift **+0.115 pp**, +59.5% relative). A T-Learner uplift model separated the top decile at **+5.01 pp** incremental lift (nearly 5x average) while deciles 4 through 9 sat near zero.

<p align="center"><img src="outputs/charts/01_criteo_14m_cuped_and_peeking.png" alt="Real Criteo CUPED variance reduction and empirical peeking inflation" width="740"></p>
<p align="center"><img src="outputs/charts/02_criteo_uplift_targeting_deciles.png" alt="Real Criteo holdout uplift deciles and cumulative Qini curve" width="740"></p>

## Part B: Payments risk policy A/B test with guardrails (simulated 80k accounts / 452k txns)

This second track is a **controlled simulation** (not real bank records) built to show how a payments risk team structures a multi-metric guardrail scorecard and corrects standard errors under account-level randomization. It compares a **simulated Adaptive Step-Up MFA Policy** vs **Static Fraud Rules**, stratified across 10 pre-experiment risk deciles:

| Role | Metric (Simulated 452k Txns) | Control | Treatment | Lift | Cluster Delta SE | 95% CI | Status |
|---|---|---:|---:|---:|---:|---|---|
| Primary OEC | Net Margin ($ per 1k Txns) | $1,281.67 | $1,570.50 | **+$288.83** | $59.14 | [+$172.92, +$404.74] | **PASS (Win)** |
| Guardrail 1 | Legit False-Decline Rate (%) | 2.772% | 1.719% | **-1.053 pp** | 0.059 pp | [-1.170, -0.937] | **PASS (Improved)** |
| Guardrail 2 | Fraud Chargeback Rate (bps) | 63.71 bps | 47.46 bps | **-16.24 bps** | 4.96 bps | [-25.97, -6.52] | **PASS (Non-Inferior)** |

- **Verdict: SHIP.** Primary OEC cleared `p < 0.0001` and both non-inferiority guardrails passed (`false-decline CI <= +0.10 pp`, `chargeback CI <= +2.0 bps`).
- **Why account-level clustering matters (simulated):** Computing naive transaction-level standard errors understated true uncertainty by **1.34x** on false declines (`0.044` vs `0.059`) and **2.24x** on chargebacks (`2.21` vs `4.96 bps`). Using the cluster-robust Delta method prevents shipping noisy fraud rules by mistake.

<p align="center"><img src="outputs/charts/03_payments_risk_ab_guardrail_scorecard.png" alt="Simulated payments risk A/B guardrail scorecard and cluster SE inflation" width="740"></p>

## Plain-English terms
- **SRM (Sample Ratio Mismatch):** A quick chi-square check verifying the real traffic split matches the planned split before trusting any lift number.
- **CUPED / CUPAC:** Using pre-experiment behavior to remove predictable user noise so an experiment reaches statistical significance with fewer users.
- **Sequential testing (O'Brien-Fleming / mSPRT):** Adjusted decision thresholds that let a team monitor experiments daily without inflating false positives.
- **Cluster-robust Delta method:** Correcting standard errors when you randomize accounts (who make multiple transactions) but measure rates per transaction.
- **Non-inferiority guardrail:** A safety check proving a new feature does not make fraud or customer friction unacceptably worse.

## Playbook and quick start
- Practical rollout checklist & math notes: [docs/EXPERIMENTATION_PLAYBOOK.md](docs/EXPERIMENTATION_PLAYBOOK.md)
- Interactive dashboard: [app/dashboard.py](app/dashboard.py) | SQL: [sql/exp_01_srm_and_balance.sql](sql/exp_01_srm_and_balance.sql)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_criteo_data.py   # 13.98M real Criteo A/B rows -> Parquet
python scripts/run_pipeline.py           # DuckDB SRM + CUPED + Peeking + Uplift + Risk A/B
pytest -v
```

*Author: Adedayo Adediran ([github.com/dayoadediran](https://github.com/dayoadediran)) | MIT License*
