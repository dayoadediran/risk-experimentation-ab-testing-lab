# Risk and Product Experimentation Lab (A/B Testing)

Launching a new fraud rule, credit offer, or product change through an A/B test sounds simple until real production data gets involved. In practice, experiments fail quietly in four common ways: a logging bug tilts the traffic split, a post-treatment variable sneaks into variance reduction and biases the lift, stakeholders check p-values every morning and ship false winners, or an analyst computes transaction-level standard errors when randomization actually happened at the account level.

This project demonstrates how to detect and solve all four issues using **13,979,592 real randomized A/B test users** (the public Criteo Uplift v2.1 benchmark, queried directly in DuckDB SQL) alongside a separate **simulated 80,000-account (451,982-transaction) payments risk policy experiment** built to show multi-metric guardrails and cluster-robust inference.

---

## Part 1: Real 13.98M-row randomized A/B test (Criteo Uplift v2.1)

### 1. Checking traffic integrity and catching leaky covariates before running CUPED (real)
Before trusting any treatment lift, an experimentation pipeline runs two automated sanity checks across all **13,979,592 rows**:
- **Sample Ratio Mismatch (SRM):** A Pearson chi-square test checking whether observed traffic matches the planned design split (85% treatment / 15% control in Criteo). On the real data, `2,096,937` control vs `11,882,655` treatment matched `85.00001%` (`p = 0.9989`, healthy). To show why SRM catches silent bugs early, simulating a realistic **1.0% logging drop** in control events immediately triggered an SRM halt (`p = 1.0e-40`).
- **Pre-treatment covariate balance:** Checking the **Standardized Mean Difference (SMD, the difference in averages between arms divided by their pooled standard deviation, where anything under 0.01 signals tight balance)** across anonymized features `f0` through `f11` uncovered a subtle real-data trap: 8 features showed systematic imbalance (`|SMD|` up to **0.0488** on `f3` and `f6`), which biased naive variance-adjusted lift downward when included blindly.
- **CUPED and ML CUPAC variance reduction:** **CUPED (Controlled-Experiment Using Pre-Experiment Data)** subtracts predictable user-level noise using pre-treatment behavior so experiments reach statistical significance faster with fewer users, while **CUPAC** uses a cross-fitted machine learning prediction in place of a single linear variable. Filtering strictly to the 4 verified balanced covariates (`f0, f2, f4, f11`, max `|SMD| = 0.0080`) kept the treatment estimate unbiased while cutting visit variance by **9.1%** (Linear CUPED) and **23.7%** (cross-fitted ML CUPAC), reducing the sample needed to detect a 5% relative lift (**MDE, Minimum Detectable Effect**) from **380.8k** to **290.6k** users.

### 2. Why daily p-value peeking breaks A/B tests, and how sequential bounds fix it (real)
Checking a live dashboard every day and stopping the moment `p < 0.05` quietly ruins false-positive control. Running **350 real A/A resamples** (splitting real Criteo visit outcomes randomly into fake treatment and control arms where true lift is zero) and checking results 20 times per test proved the gap:
- **Fixed-Horizon (1 look at the end):** **4.86%** false positives (right on the nominal 5.0% alpha limit).
- **Naive Daily Peeking (20 unadjusted looks):** **25.14%** false positives (**5x inflation**, meaning 1 in 4 completely useless features would look statistically significant).
- **O'Brien-Fleming Group Sequential (20 planned checkpoints):** **4.86%** false positives by requiring much stricter z-scores early in the test.
- **Always-Valid mSPRT (Mixture Sequential Probability Ratio Test):** **0.29%** false positives, providing valid p-values at any stopping time even under continuous monitoring.

<p align="center"><img src="outputs/charts/01_criteo_14m_cuped_and_peeking.png" alt="Real Criteo CUPED variance reduction and empirical peeking inflation" width="740"></p>

### 3. Moving past average lift with uplift targeting (real holdout)
Across all 13.98M users, the overall **Intent-to-Treat (ITT, average effect across everyone assigned)** visit lift was **+1.03 percentage points** (`3.82%` to `4.85%`, +27.1% relative; conversion lift **+0.115 pp**, +59.5% relative). Because average lift hides wide differences across users, I trained a **T-Learner uplift model** (separate treatment and control outcome models predicting each user's incremental gain) on half the sample and evaluated on the real holdout: the **top predicted decile delivered +5.01 pp** incremental lift (nearly 5x the overall average), while deciles 4 through 9 sat near zero.

<p align="center"><img src="outputs/charts/02_criteo_uplift_targeting_deciles.png" alt="Real Criteo holdout uplift deciles and cumulative Qini curve" width="740"></p>

---

## Part 2: Payments risk policy A/B test with guardrails (simulated 80k accounts / 452k txns)

To connect experimentation directly to banking and fraud strategy, this second track is a **controlled simulation** (not real bank records) modeling a **new Adaptive Step-Up MFA Policy** against **Existing Static Fraud Rules**. Randomization happens at the **account level** (stratified across 10 pre-experiment risk deciles so rare fraud accounts stay balanced between arms) rather than the transaction level, preventing one customer from seeing inconsistent rules across purchases.

Because one account generates multiple correlated transactions, measuring per-transaction rates requires **cluster-robust Delta-method standard errors** (which account for within-account correlation rather than pretending every transaction is independent). Decisions require winning on the **Primary Overall Evaluation Criterion (OEC, the single north-star business metric)** while clearing **non-inferiority guardrails** (proving customer friction and fraud chargebacks did not worsen beyond strict pre-set limits):

| Role | Metric (Simulated 452k Txns) | Control | Treatment | Lift | Cluster Delta SE | 95% CI | Status |
|---|---|---:|---:|---:|---:|---|---|
| Primary OEC | Net Margin ($ per 1k Txns) | $1,281.67 | $1,570.50 | **+$288.83** | $59.14 | [+$172.92, +$404.74] | **PASS (Win)** |
| Guardrail 1 | Legit False-Decline Rate (%) | 2.772% | 1.719% | **-1.053 pp** | 0.059 pp | [-1.170, -0.937] | **PASS (Improved)** |
| Guardrail 2 | Fraud Chargeback Rate (bps) | 63.71 bps | 47.46 bps | **-16.24 bps** | 4.96 bps | [-25.97, -6.52] | **PASS (Non-Inferior)** |

- **Verdict: SHIP.** Primary OEC cleared `p < 0.0001` and both guardrails cleared their non-inferiority bounds (`false-decline CI <= +0.10 pp`, `chargeback CI <= +2.0 basis points`, where 1 basis point = 0.01%).
- **Why ignoring account clustering breaks risk A/B tests:** Computing naive transaction-level standard errors understated true uncertainty by **1.34x** on false declines (`0.044` vs `0.059`) and **2.24x** on fraud chargebacks (`2.21` vs `4.96 bps`), which would routinely produce false alarms or miss real fraud spikes in production.

<p align="center"><img src="outputs/charts/03_payments_risk_ab_guardrail_scorecard.png" alt="Simulated payments risk A/B guardrail scorecard and cluster SE inflation" width="740"></p>

---

## Playbook and how to run

- Practical rollout checklist: [docs/EXPERIMENTATION_PLAYBOOK.md](docs/EXPERIMENTATION_PLAYBOOK.md)
- Interactive Streamlit app: [app/dashboard.py](app/dashboard.py) | DuckDB SQL: [sql/exp_01_srm_and_balance.sql](sql/exp_01_srm_and_balance.sql)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_criteo_data.py   # 13.98M real Criteo A/B rows -> Parquet
python scripts/run_pipeline.py           # DuckDB SRM + CUPED + Peeking + Uplift + Risk A/B
pytest -v
```

*Personal portfolio project by Adedayo Adediran ([github.com/dayoadediran](https://github.com/dayoadediran)) | MIT License*
