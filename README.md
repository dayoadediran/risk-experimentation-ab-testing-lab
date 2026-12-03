# Risk and Product Experimentation Lab (A/B Testing)

## Background
Companies run **A/B tests** (splitting users randomly into a Control group that sees the current experience and a Treatment group that sees a new rule or feature) to measure whether a change actually works before rolling it out to everyone. In theory, you just compare the two groups' averages. In practice, real experiments frequently break in four quiet ways:
- A software or logging bug tilts the traffic split so the two groups are no longer comparable.
- Analysts try to speed up a test using historical user data, but accidentally include a column that was affected by the test itself, biasing the result.
- Teams check statistical significance (**p-values**, the chance a result happened purely by luck) every morning and stop early, turning lucky noise into false "winners."
- In banking and payments, companies randomize **accounts** (so one customer does not get conflicting rules), yet analysts accidentally calculate error bars as if every individual transaction were independent, making noisy results look falsely significant.

## Objective
This project builds a practical experimentation toolkit to answer four questions:
1. How do you catch broken traffic splits and hidden feature imbalances across millions of users before trusting a test readout?
2. How much faster can pre-experiment user data (**CUPED / CUPAC**) let a team detect a real lift without biasing the answer?
3. How badly does daily peeking inflate false alarms, and how do sequential testing methods keep error rates honest?
4. How do you design, measure, and make a **Ship / Hold** call on a payments risk policy A/B test using account-level error bars and strict fraud/customer-friction guardrails?

## Data used (real vs simulated)
- **Real randomized A/B test data (Part 1):** **13,979,592 real randomized users** from the public **Criteo Uplift v2.1** benchmark dataset, queried directly in DuckDB SQL. This real dataset powers the traffic-split check, feature-balance audit, variance reduction, peeking experiment, and targeted uplift model.
- **Simulated payments risk A/B test (Part 2):** Public datasets do not contain live bank checkout fraud chargebacks and multi-factor authentication challenges. To show how a risk team structures a banking policy rollout, Part 2 simulates **80,000 accounts (451,982 transactions)** under stratified account-level randomization.

## Steps taken
1. **Converted 13.98M real A/B rows to Parquet and checked randomization health in DuckDB SQL:** Verified the 85/15 treatment split (**Sample Ratio Mismatch / SRM** test) and checked whether all 12 background features (`f0` to `f11`) were evenly balanced between arms.
2. **Filtered out imbalanced features and ran CUPED / ML CUPAC variance reduction (real):** Used only strictly balanced pre-test features to remove predictable user noise and calculated how many fewer users are needed to detect a 5% relative lift.
3. **Tested daily peeking against sequential rules on 350 real A/A splits (real):** Randomly split real Criteo users into fake control and treatment groups (where true lift is zero) and checked results 20 times per test to compare naive daily peeking against **O'Brien-Fleming** and **Always-Valid mSPRT** boundaries.
4. **Built a user-level uplift model on real holdout data (real):** Checked whether targeting only the most responsive user deciles beats rolling out uniformly to everyone.
5. **Simulated an 80,000-account payments risk policy test (Part 2):** Compared a simulated Adaptive Step-Up security policy against Static Fraud Rules using **cluster-robust Delta-method** standard errors and hard fraud and customer-friction guardrails.

---

## Key findings

### Part 1: Real 13.98M-row randomized A/B test (Criteo Uplift v2.1)
- **Traffic split (SRM) check caught bugs instantly (real):** Across all **13,979,592 users**, the real split (`2,096,937` control vs `11,882,655` treatment = `85.00001%`) matched the planned 85/15 split cleanly (`p = 0.9989`). Simulating just a **1.0% logging drop** in control events immediately triggered an SRM halt (`p = 1.0e-40`).
- **Catching imbalanced columns before variance reduction (real):** Checking the **Standardized Mean Difference (SMD, gap in feature averages scaled by spread, where under 0.01 means tight balance)** flagged 8 columns (`f1, f3, f5, f6, f7, f8, f9, f10`, with `|SMD|` up to **0.0488**) that drifted slightly between arms and would bias lift if used blindly. Using only the 4 cleanly balanced columns (`f0, f2, f4, f11`, max `|SMD| = 0.0080`), **CUPED** (linear pre-test adjustment) cut visit variance by **9.1%** and cross-fitted **ML CUPAC** (machine-learning pre-test adjustment) cut it by **23.7%**, reducing the sample needed to spot a 5% relative lift from **380.8k** to **290.6k** users.
- **Daily peeking inflated false positives 5x (350 real A/A runs):**
  - Checking once at the end (**Fixed Horizon**): **4.86%** false alarms (right on the 5.0% target).
  - Peeking 20 times with normal p-values (**Naive Daily Peeking**): **25.14%** false alarms (1 in 4 zero-effect changes looked like a winner).
  - **O'Brien-Fleming Group Sequential** (stricter early thresholds across 20 planned checks): **4.86%** false alarms.
  - **Always-Valid mSPRT** (valid even if you check continuously): **0.29%** false alarms.

<p align="center"><img src="outputs/charts/01_criteo_14m_cuped_and_peeking.png" alt="Real Criteo CUPED variance reduction and empirical peeking inflation" width="740"></p>

- **Targeted uplift beat uniform averages (real holdout):** Across all 13.98M users, average visit lift was **+1.03 percentage points** (`3.82%` to `4.85%`, +27.1% relative; conversion lift **+0.115 pp**, +59.5% relative). Ranking users by predicted incremental gain (**T-Learner uplift model**) found that the **top 10% of users gained +5.01 pp** (nearly 5x the average), while 6 middle deciles barely moved at all.

<p align="center"><img src="outputs/charts/02_criteo_uplift_targeting_deciles.png" alt="Real Criteo holdout uplift deciles and cumulative Qini curve" width="740"></p>

### Part 2: Payments risk policy A/B test with guardrails (simulated 80k accounts / 452k txns)
This controlled simulation tests a **new Adaptive Step-Up MFA Policy** vs **Existing Static Fraud Rules**. Accounts are randomized inside 10 pre-test risk tiers (**stratified randomization**) so rare fraud accounts stay balanced. Shipping requires winning on the **Primary Metric (OEC, Net Margin Dollars per 1,000 Transactions)** while clearing two safety **guardrails** (proving customer false declines and fraud chargebacks did not worsen past preset limits):

| Role | Metric (Simulated 452k Txns) | Control | Treatment | Lift | Account-Cluster SE | 95% Confidence Range | Status |
|---|---|---:|---:|---:|---:|---|---|
| Primary Metric | Net Margin ($ per 1k Txns) | $1,281.67 | $1,570.50 | **+$288.83** | $59.14 | [+$172.92, +$404.74] | **PASS (Win)** |
| Guardrail 1 | Legit False-Decline Rate (%) | 2.772% | 1.719% | **-1.053 pp** | 0.059 pp | [-1.170, -0.937] | **PASS (Improved)** |
| Guardrail 2 | Fraud Chargeback Rate (bps) | 63.71 bps | 47.46 bps | **-16.24 bps** | 4.96 bps | [-25.97, -6.52] | **PASS (Safe)** |

*(1 basis point, or **1 bps**, equals 0.01%.)*
- **Decision: SHIP.** Net margin increased significantly (`p < 0.0001`) while both guardrails improved well inside safety limits (`false-decline upper bound <= +0.10 pp`, `chargeback upper bound <= +2.0 bps`).
- **Why account-level clustering matters:** Pretending every transaction was independent understated true uncertainty by **1.34x** on false declines (`0.044` vs `0.059`) and **2.24x** on chargebacks (`2.21` vs `4.96 bps`). Using the **cluster-robust Delta method** keeps risk teams from shipping noisy fraud rules by mistake.

<p align="center"><img src="outputs/charts/03_payments_risk_ab_guardrail_scorecard.png" alt="Simulated payments risk A/B guardrail scorecard and cluster SE inflation" width="740"></p>

---

## Playbook and how to run

- Rollout checklist: [docs/EXPERIMENTATION_PLAYBOOK.md](docs/EXPERIMENTATION_PLAYBOOK.md)
- Interactive dashboard: [app/dashboard.py](app/dashboard.py) | SQL: [sql/exp_01_srm_and_balance.sql](sql/exp_01_srm_and_balance.sql)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_criteo_data.py   # 13.98M real Criteo A/B rows -> Parquet
python scripts/run_pipeline.py           # DuckDB SRM + CUPED + Peeking + Uplift + Risk A/B
pytest -v
```

*Personal portfolio project by Adedayo Adediran ([github.com/dayoadediran](https://github.com/dayoadediran)) | MIT License*
