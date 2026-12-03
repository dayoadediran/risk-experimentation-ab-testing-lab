# Risk and Product Experimentation Lab (A/B Testing)

## Background
Companies run **A/B tests** (splitting users randomly into a Control group that sees the current experience and a Treatment group that sees a new rule or feature) to measure whether a change actually works before launching it to everyone. In practice, real experiments frequently break in four quiet ways:
- A software or logging bug tilts the traffic split so the two groups are no longer comparable.
- Analysts try to speed up a test using historical user columns, but accidentally include a column that shifted after assignment, biasing the estimated lift.
- Teams check **p-values** (the chance a difference happened purely by luck) every morning and stop early, turning random noise into false "winners."
- In banking and payments, companies randomize **accounts** (so one customer does not get conflicting rules across purchases), yet analysts accidentally calculate error bars as if every single transaction were independent, making noisy fraud numbers look falsely significant.

## Objective
This project builds a practical experimentation toolkit to answer four questions:
1. How do you catch broken traffic splits and hidden feature imbalances across millions of users before trusting an A/B readout?
2. How much faster can pre-experiment data (**CUPED / CUPAC**) let a team detect a real lift without biasing the result?
3. How badly does daily peeking inflate false alarms, and how do sequential testing methods keep error rates honest?
4. How do you design, measure, and make a **Ship / Hold** call on a payments risk policy A/B test using account-level error bars and strict fraud and customer-friction guardrails?

## Data used (real vs simulated)
- **Real randomized A/B test data (Part 1):** **13,979,592 real randomized users** from the public **Criteo Uplift v2.1** dataset. **Criteo** is a large digital advertising platform; in this real randomized experiment, the **Treatment group (85% of users)** was eligible to be shown online display ads while the **Control group (15%)** was held out from ads, and outcomes tracked whether users visited the advertiser's site or made a purchase (**conversion**).
- **Simulated payments risk A/B test (Part 2):** Public datasets do not contain live bank fraud chargebacks and multi-factor authentication logs. To show how a banking risk team structures a policy rollout, Part 2 simulates **80,000 accounts (451,982 transactions)** under stratified account-level randomization.

## Steps taken
1. **Converted 13.98M real Criteo rows to Parquet and checked randomization health in DuckDB SQL:** Verified the 85/15 split (**Sample Ratio Mismatch / SRM** check) and audited balance across all 12 anonymized features (`f0` to `f11`).
2. **Excluded imbalanced columns and ran CUPED / ML CUPAC variance reduction (real):** Used only strictly balanced features to remove predictable user noise and calculated the sample savings to detect a 5% relative lift.
3. **Tested daily peeking against sequential rules on 350 real A/A splits (real):** Randomly split real Criteo visit outcomes into fake treatment and control arms (where true lift is zero) and checked results 20 times per test to compare naive daily peeking against **O'Brien-Fleming** and **Always-Valid mSPRT** boundaries.
4. **Built a user-level uplift model on real holdout data (real):** Measured whether targeting the most responsive user deciles beats rolling out uniformly.
5. **Simulated an 80,000-account payments risk policy test (Part 2):** Compared a simulated Adaptive Step-Up security policy against Static Fraud Rules using **cluster-robust Delta-method** standard errors and hard fraud and customer-friction guardrails.

---

## Key findings

### Part 1: Real 13.98M-row randomized A/B test (Criteo display-ad experiment)
- **Traffic split (SRM) check caught bugs instantly (real):** Across all **13,979,592 users**, the real split (`2,096,937` control vs `11,882,655` treatment = `85.00001%`) matched the planned 85/15 split cleanly (`p = 0.9989`). Simulating a **1.0% logging drop** in control events immediately triggered an SRM halt (`p = 1.0e-40`).
- **Why a randomized test showed feature imbalance, and why we filtered it out before CUPED (real):** In a pure pre-assignment table, all features should balance evenly. However, Criteo's public dataset contains anonymized columns where 8 features (`f1, f3, f5, f6, f7, f8, f9, f10`) reflect user activity logged around or after assignment, creating small systematic imbalances across 13.98M rows (**Standardized Mean Difference / SMD** up to **0.0488**, above the strict 0.01 balance threshold). Including post-assignment features inside variance reduction biases the treatment lift. Filtering strictly to the 4 cleanly balanced features (`f0, f2, f4, f11`, max `|SMD| = 0.0080`), **CUPED** (linear adjustment) cut visit variance by **9.1%** and cross-fitted **ML CUPAC** (machine-learning adjustment) cut it by **23.7%**, reducing the sample needed to spot a 5% relative lift from **380.8k** to **290.6k** users.
- **Daily peeking inflated false alarms 5x (350 real A/A runs, 5.0% target):**
  - Checking once at the end (**Fixed Horizon**): **4.86%** false alarms (`17 of 350` runs).
  - Peeking 20 times with normal p-values (**Naive Daily Peeking**): **25.14%** false alarms (`88 of 350` runs; 1 in 4 zero-effect changes looked significant).
  - **O'Brien-Fleming Group Sequential** (stricter early z-score cutoffs across 20 planned checks): **4.86%** false alarms (`17 of 350` runs; matching Fixed Horizon at `17/350`).
  - **Always-Valid mSPRT** (valid even under continuous monitoring): **0.29%** false alarms (`1 of 350` runs).

<p align="center"><img src="outputs/charts/01_criteo_14m_cuped_and_peeking.png" alt="Real Criteo CUPED variance reduction and empirical peeking inflation" width="740"></p>

- **Targeted uplift beat uniform averages (real holdout):** Across all 13.98M users, ad eligibility lifted average site visits by **+1.03 percentage points** (`3.82%` to `4.85%`, +27.1% relative; conversions **+0.115 pp**, +59.5% relative). Ranking users by predicted incremental gain (**T-Learner uplift model**) found that the **top 10% of users gained +5.01 pp** (nearly 5x average), while 6 middle deciles barely moved.

<p align="center"><img src="outputs/charts/02_criteo_uplift_targeting_deciles.png" alt="Real Criteo holdout uplift deciles and cumulative Qini curve" width="740"></p>

### Part 2: Payments risk policy A/B test with guardrails (simulated 80k accounts / 452k txns)
*Note: This entire Part 2 test is a controlled simulation designed to demonstrate guardrail scorecards and account-clustered standard errors, not a real bank launch (which is why treatment wins cleanly across all three metrics).*

Accounts are randomized inside 10 pre-test risk tiers (**stratified randomization**) so rare fraud accounts stay balanced. Shipping requires winning on the **Primary Metric (Net Margin Dollars per 1,000 Transactions)** while clearing two safety **guardrails** (proving customer false declines and fraud chargebacks did not worsen beyond preset limits):

| Role | Metric (Simulated 452k Txns) | Control | Treatment | Lift | Account-Cluster SE | 95% Confidence Range | Status |
|---|---|---:|---:|---:|---:|---|---|
| Primary Metric | Net Margin ($ per 1k Txns) | $1,281.67 | $1,570.50 | **+$288.83** | $59.14 | [+$172.92, +$404.74] | **PASS (Win)** |
| Guardrail 1 | Legit False-Decline Rate (%) | 2.772% | 1.719% | **-1.053 pp** | 0.059 pp | [-1.170, -0.937] | **PASS (Improved)** |
| Guardrail 2 | Fraud Chargeback Rate (bps) | 63.71 bps | 47.46 bps | **-16.24 bps** | 4.96 bps | [-25.97, -6.52] | **PASS (Safe)** |

*(1 basis point, or **1 bps**, equals 0.01%.)*
- **Decision: SHIP.** Net margin rose (`p < 0.0001`) while both guardrails cleared safety limits (`false-decline upper bound <= +0.10 pp`, `chargeback upper bound <= +2.0 bps`).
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
