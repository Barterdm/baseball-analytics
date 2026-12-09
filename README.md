# ⚾ MLB Player Valuation & Market Inefficiency Pipeline

[![Live Dashboard](https://mlb-market-project.streamlit.app/)
[![Database](https://neon.tech/)
[![Automation](https://github.com/Barterdm/baseball-analytics/actions)

**Explore the Live Interactive Dashboard:** 👉 **[mlb-market-project.streamlit.app](https://mlb-market-project.streamlit.app/)**

An automated baseball research and valuation pipeline designed to identify **undervalued pre-arbitration hitters and under-30 arbitration bargains**. By combining multi-year empirical Bayes production baselines, cohort payroll surplus denominated in **$1M base units**, biological aging curves, and Statcast batted-ball quality, the platform surfaces market inefficiencies before box-score stats or free-agent contracts catch up.

---

## 🎯 The Baseball Problem

Traditional player evaluation frequently runs into three front-office blind spots:

1. **Contract Distortion:** Comparing a `$780K` pre-arbitration breakout player directly against a `$25M` veteran obscures true roster-building efficiency.
2. **Small-Sample Noise & Position Misclassification:** Single-season `OPS+` or `ERA+` swings wildly for young players, while static roster labels often misclassify athletic utility players as full-time `DH`s.
3. **Lagging Box-Score Metrics:** For hitters age 25 and under, underlying bat speed and contact quality (`Barrel%`, `Hard-Hit%`) often stabilize months before traditional box-score results reflect their true ceiling.

---

## 🧠 How the Valuation Model Works

The scoring engine evaluates every active player across four sequential layers:

| Layer | Metric | What It Measures |
| :--- | :--- | :--- |
| **1. On-Field Production** | **Performance Index (`perf_index`)** | Role-specific composite (Hitters, Starters, Relievers) anchored at **`0.0`** for Tier-1 All-Star baselines. Uses empirical Bayes 3-year shrinkage (`shrunk_3yr_ops_plus`) and primary-position defensive adjustments (`rf9_above_pos`). |
| **2. Financial Efficiency** | **Payroll Surplus (`surplus_m`)** | Measured in **$1M base units** (`(Implied Production Value - Actual Salary) / 1,000,000`) relative to role cohort medians computed in PostgreSQL via `PERCENTILE_CONT(0.5)`. |
| **3. Calibrated Composite** | **30% Surplus / 70% Performance** | `surplus_m` is normalized onto the `perf_index` spread prior to blending so financial value complements—rather than overwhelms—on-field talent. |
| **4. Biological Trajectory** | **Age Multiplier (`1.14x` → `0.68x`)** | Applies a steeper aging schedule rewarding controllable youth upside (`1.14x` at age ≤ 23) and discounting post-prime decline (`0.68x` at age 35+). |

### ✨ Youth Contact Overlay & Defensive Hygiene
* **Statcast Youth Signal (Age ≤ 25):** Blends **`65% Barrel%`** and **`35% Hard-Hit%`** to detect pre-breakout hitters whose contact quality outpaces their surface `OPS+`.
* **Multi-Year Position Verification:** Audits players listed at `DH` against 3-year FanGraphs fielding logs so true middle-infield, catcher, and outfield defenders receive accurate positional scarcity credit.

---

## 📊 Out-of-Sample Backtest Validation (`1995–2013`)

To prevent overfitting, composite weights and aging slopes were calibrated on historical cohorts (`1995–2006`) and evaluated out-of-sample (`2007–2013`) against future multi-year player value:

* **Training Rank Correlation (`1995–2006`):** Spearman $r = \mathbf{0.5181}$
* **Out-of-Sample Test Correlation (`2007–2013`):** Spearman $r = \mathbf{0.4792}$
* **Key Takeaway:** Weighting **70% Performance Index / 30% Payroll Surplus ($1M units)** with a steeper **`1.14x–0.68x`** age curve consistently outperformed unweighted production or raw dollar-surplus rankings in identifying surplus-generating arbitration cohorts.

---

## 🏗️ System Architecture & Weekly Automation

The pipeline runs end-to-end every week via **GitHub Actions** (`.github/workflows/weekly-sync.yml`), refreshing **Neon PostgreSQL** (`active_player_scores`) with zero manual intervention:

```text
[Lahman Core + FanGraphs Fielding + Statcast Batted-Ball Data]
                             │
                             ▼
              1. sync_to_neon.py (Ingestion & Schema Sync)
                             │
                             ▼
              2. update_normalized_scores.py (Bayes Shrinkage, perf_index, surplus_m)
                             │
                             ▼
              3. fix_dh_positions.py (Multi-Year Fielding Log Hygiene)
                             │
                             ▼
              4. statcast_youth_valuation.py & age_curve_report.py
                             │
                             ▼
              [Neon PostgreSQL: active_player_scores]
                             │
                             ▼
              5. dashboard.py (Streamlit Community Cloud & Plotly UI)