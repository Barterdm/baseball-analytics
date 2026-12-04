# MLB Player Valuation, Payroll Surplus & Age-Curve Analytics Pipeline

An end-to-end Baseball Operations & Quantitative R&D analytics pipeline built on **Python**, **Neon PostgreSQL**, **GitHub Actions**, and **Streamlit**. The system evaluates active MLB players across all 11 positions (`C`, `1B`, `2B`, `3B`, `SS`, `LF`, `CF`, `RF`, `DH`, `SP`, `RP`) by benchmarking position-neutral Hall of Fame pace against cohort-relative payroll surplus (`$K`) and forward MLB aging curves.

---

## Executive Summary

Front offices face a recurring roster-construction problem: **acquiring frontline on-field production without paying top-of-market free-agent premiums**. Raw box-score statistics overvalue bat-first corners (`1B`, `DH`) while underpricing defensive scarcity up the middle (`C`, `SS`, `2B`, `CF`) and controllable arbitration contracts.

This repository delivers a production-ready decision engine for **trade-deadline targeting**, **arbitration benchmarking**, and **pre-arbitration extension timing**:
1. **Automated Data Hygiene:** Weekly GitHub Actions ingestion merging Baseball Reference 2026 performance logs (`pybaseball`), ESPN/Spotrac active payrolls, and Chadwick Bureau historical career baselines into **Neon PostgreSQL**.
2. **Position-Neutral Valuation (`hof_score`):** Logistic regression trained on inducted Hall of Famers (~top 1.5% of MLB history), weighting offensive rate stats alongside positional defensive difficulty.
3. **Market Inefficiency Detection (`salary_surplus_k`):** Quantifies payroll savings (`Cohort Median (+) Salary − Player Salary`) using continuous medians (`PERCENTILE_CONT(0.5)`) across `field_player`, `starter`, and `reliever` cohorts—isolating controllable arbitration & free-agent deals (`> $850K`) from pre-arbitration contracts (`<= $850K`, clearing the $780K 2026 MLB minimum).
4. **Forward Durability Layer (`age_adj_value_index`):** Applies an MLB age-curve scalar (`1.12x` at age $\le 24$ down to `0.75x` at age $34+$) to separate pre-peak extension targets from post-peak veteran decline risks.
5. **Out-of-Sample Validation (1995–2013):** Rolling 3-year forward backtests across Chadwick historical seasons confirm positive Spearman rank correlation lift and top-decile (`D10`) precision gains over unadjusted valuation metrics.

---

## Visual Outputs & Front-Office Deliverables

### 1. 2026 Market Inefficiency Map (Performance vs. Payroll Surplus)
![2026 MLB Performance vs. Payroll Surplus](hof_value_quadrant_16x9.png)
* **Top-Right Quadrant (`hof_score >= 0`, `salary_surplus_k > 0`):** Controllable frontline bargains delivering Hall of Fame trajectory pace below the cohort median salary.
* **Top-Left Quadrant (`hof_score < 0`, `salary_surplus_k > 0`):** Cost-effective arbitration starters at scarce up-the-middle positions (`C`, `SS`, `2B`, `CF`).

### 2. MLB Age-Curve Impact (Risers vs. Aging Discounts)
![Impact of MLB Age Curve on Player Value Rankings](age_curve_impact_16x9.png)
* **Above the Diagonal (`rank_shift > 0`):** Pre-peak breakout players (ages 22–26) whose multi-year surplus justifies early extension buyouts before arbitration escalation.
* **Below the Diagonal (`rank_shift < 0`):** Post-peak veterans (ages 31+) whose current surplus carries multi-year regression and injury attrition risk.

### 3. Out-of-Sample Backtest Validation (1995–2013 Anchor Seasons)
![Out-of-Sample Backtest Validation](backtest_validation_16x9.png)
* Strict zero-leakage rolling backtest evaluating how anchor-season `T` rankings predict realized 3-year forward performance and payroll surplus across seasons `T+1` through `T+3`.

---

## System Architecture

```text
┌───────────────────────────┐     ┌──────────────────────────────────┐     ┌─────────────────────────────┐
│   External Data Sources   │     │   Python Ingestion & Modeling    │     │   Neon PostgreSQL & Apps    │
│                           │     │                                  │     │                             │
│ • Baseball Reference 2026 │────▶│ • 3-Tier Position Resolver       │────▶│ • active_player_scores      │
│   (pybaseball stats/fld)  │     │   (Fielding -> Pos -> Chadwick)  │     │ • Cohort Median Views       │
│ • ESPN / Spotrac Payrolls │     │ • HOF Trajectory Logistic Model  │     │ • Streamlit Live Dashboard  │
│ • Chadwick Bureau CSVs    │     │ • Age-Curve Scalar & Percentiles │     │ • 300-DPI Charts & PPTX     │
└───────────────────────────┘     └──────────────────────────────────┘     └─────────────────────────────┘
                                                   ▲
                                                   │
                                    GitHub Actions (weekly-sync.yml)