# Experimentation Playbook for Risk, Pricing and Product Teams

**Author:** Adedayo Adediran  
**Purpose:** Practical decision checklist for designing, reading out, and shipping A/B tests in credit, fraud, payments, and digital products.

---

## 1. Pre-Launch Checklist

1. **Pick the right randomization unit:** In banking and payments, always randomize by **account or customer** rather than individual transaction. Splitting one customer's transactions across control and treatment causes cross-contamination and breaks standard error formulas.
2. **Stratify rare-event risk experiments:** Fraud and default events occur in ~0.5% to 3.0% of accounts. Stratifying assignment across pre-experiment risk deciles prevents unlucky imbalance in high-risk accounts.
3. **Define one Primary OEC and hard guardrails before launch:**
   - Primary OEC (Overall Evaluation Criterion): net risk-adjusted margin per 1,000 transactions or per offer.
   - Guardrails: legitimate customer false-decline rate and fraud chargeback basis points, tested with pre-set non-inferiority bounds.
4. **Size for the smallest worthwhile lift (MDE):** Use power calculations (`src/exp_lab/ab_engine.py`) and pre-experiment CUPED variance reduction to cut required runtime without lowering power below 80%.

## 2. Readout Hygiene (In Order)

1. **Run SRM first:** If chi-square `p < 0.001`, stop the readout immediately and inspect logging, bot filtering, or trigger eligibility bugs.
2. **Audit pre-treatment covariate balance (`|SMD| < 0.01`):** Never pass imbalanced or post-assignment features into CUPED. On the real 13.98M Criteo dataset, excluding imbalanced covariates (`|SMD| >= 0.01`) kept treatment lift unbiased while still delivering 9% to 24% variance reduction.
3. **Use cluster-robust Delta-method SEs for ratio metrics:** When randomizing accounts and evaluating per-transaction rates, naive transaction-level SEs understated chargeback uncertainty by **2.24x** in our payments simulation.
4. **Never peek with unadjusted p-values:** Looking 20 times on real A/A splits inflated false positives from **4.9%** to **25.1%**. Use planned O'Brien-Fleming checkpoints or Always-Valid mSPRT bounds whenever stakeholders want live dashboards.

## 3. When to Target Instead of Blanket Rollout

Average lift (ITT) hides large segment differences. On the real Criteo holdout, the top predicted uplift decile drove **+5.01 pp** incremental lift (nearly 5x the overall average), while six middle deciles showed almost zero incremental gain. Checking uplift heterogeneity lets risk and pricing teams target incentives or friction strictly where incremental ROI is positive.
