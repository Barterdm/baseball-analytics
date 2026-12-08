**Live Interactive Dashboard:** [https://mlb-market-project.streamlit.app/](https://mlb-market-project.streamlit.app/)

# MLB Player Valuation, Payroll Surplus & Age-Curve Analytics Pipeline

An end-to-end Baseball Operations & Quantitative R&D analytics pipeline built with **Python**, **Neon PostgreSQL**, **GitHub Actions**, **Streamlit**, and **matplotlib/seaborn**. The system evaluates active MLB players across `field_player`, `starter`, and `reliever` cohorts by pairing a **Performance Index** (`0.0` = All-Star / Tier-1 benchmark) with **cohort-relative payroll surplus** (measured in **`$100K` units**, where `1.0 = $100,000`) and **forward MLB age-curve multipliers**.

---

## 1. Theory & Baseball Economics Framework

### The Core Roster-Construction Problem
Baseball front offices operate under payroll and roster-spot constraints where paying top-of-market free-agent dollars for past production frequently yields poor multi-year return on investment. Two structural inefficiencies recur across MLB roster construction:
1. **Positional & Role Scarcity:** Defensive value up the middle (`C`, `SS`, `2B`, `CF`) and high-leverage pitching carry different marginal costs and replacement dynamics than bat-first corners (`1B`, `DH`).
2. **Asymmetric Aging vs. Contract Control:** Younger players (especially ages $\le 26$) often combine below-median salaries with ascending multi-year production, whereas older veterans (`30+`) frequently carry above-median salaries alongside rising injury and performance-decline risk.

### How the Valuation System Works
Rather than treating raw box-score totals and contract dollars in isolation, the pipeline separates **on-field production quality**, **contract efficiency**, and **forward age durability** into transparent stages:

* **Performance Index (`perf_index`):** Measures a player's normalized on-field rate/quality relative to a `0.0` All-Star / Tier-1 benchmark, incorporating positional defensive difficulty for field players and era/run-environment normalization plus recency weighting (`50% / 30% / 20%`) with sample shrinkage (`350 PA` / `90 SP IP` / `40 RP IP`).
* **Cohort Payroll Surplus (`salary_surplus_100k`):** Compares a player's salary against the continuous median salary (`PERCENTILE_CONT(0.5)`) of `+` benchmark players within the same role cohort in **`$100K` units**:
  $$\text{Salary Surplus (\$100K)} = \frac{\text{Cohort Median (+) Salary} - \text{Player Salary}}{100,000}$$
* **Calibrated Value Index (`0–100` Scale):** Blends within-cohort percentile ranks using empirically calibrated weights of **30% Payroll Surplus** and **70% Performance Index**:
  $$\text{Value Index} = 0.30 \times \text{Percentile}(\text{Salary Surplus}) + 0.70 \times \text{Percentile}(\text{Performance Index})$$
* **Forward Age-Curve Adjustment (`age_adj_value_index`):** Shifts the Performance Index onto a positive floor (`+2.5`) before applying an age multiplier so pre-peak players are boosted and post-peak veterans are discounted without distorting baseline market diagnostics:

| Age Bracket | Career Stage | Forward Multiplier | Strategic Implication |
| :--- | :--- | :---: | :--- |
| **$\le 24$** | Pre-Peak Ascent | `1.14x` | High-upside controllable core; prime extension/acquisition window |
| **$25\text{–}26$** | Early Prime | `1.07x` | Strong multi-year runway with manageable early-career risk |
| **$27\text{–}29$** | Peak Plateau | `1.00x` | Neutral baseline benchmark |
| **$30\text{–}31$** | Early Decline | `0.90x` | Moderate multi-year regression discount |
| **$32\text{–}33$** | Veteran Decline | `0.80x` | Stronger discount for aging and workload attrition |
| **$\ge 34$** | Late-Career Attrition | `0.68x` | Steepest discount for 3-year forward availability & decline risk |

---

## 2. System Architecture & Data Pipeline

```text
┌─────────────────────────────┐     ┌────────────────────────────────────┐     ┌───────────────────────────────┐
│   Data Sources              │     │   Processing & Modeling Layer      │     │   Storage & Delivery Layer    │
│                             │     │                                    │     │                               │
│ • Baseball Reference /      │────▶│ • 3-Tier Position Resolution       │────▶│ • Neon PostgreSQL             │
│   pybaseball (2024–2026)    │     │ • 3-Yr Weights (50/30/20) + Shrink │     │   (active_player_scores)      │
│ • Contract / Payroll Data   │     │ • Surplus ($100K) & Value Index    │     │ • Streamlit App (dashboard.py)│
│ • Chadwick Bureau CSVs      │     │ • Age-Curve & Rolling Backtester   │     │ • 300-DPI Charts & PPTX Deck  │
└─────────────────────────────┘     └────────────────────────────────────┘     └───────────────────────────────┘
                                                     ▲
                                                     │