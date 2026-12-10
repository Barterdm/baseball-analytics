# ⚾ MLB Player Valuation & Market Inefficiency Pipeline

[![Live Dashboard](https://mlb-market-project.streamlit.app/)
[![Database](https://neon.tech/)
[![Automation](https://github.com/Barterdm/baseball-analytics/actions)

**Explore the Live Interactive Dashboard:** 👉 **[mlb-market-project.streamlit.app](https://mlb-market-project.streamlit.app/)**

An automated end-to-end baseball research and player valuation pipeline designed to surface **undervalued pre-arbitration hitters and under-30 arbitration bargains**. By combining multi-year empirical Bayes production baselines, cohort payroll surplus denominated in **$1M base units (`surplus_m`)**, biological aging curves, official MLB Stats API + FanGraphs defensive position hygiene, and Statcast batted-ball quality, the platform identifies market inefficiencies before box-score stats or free-agent contracts catch up.

---

## 📊 Market Inefficiency & Aging Curve Diagnostics

![MLB Market Inefficiency & Valuation Diagnostics](assets/market_inefficiency.png)

> *Note: Save your generated chart PNG inside `assets/market_inefficiency.png` (or update the filename above to match your exported `.png` in the repository root).*

* **Prime Value Quadrant (`x > 0, y > 0`):** Isolates players outperforming their role benchmark while generating positive payroll surplus in **$1M base units**.
* **Role-Centered & All-Star Anchors:** Evaluates players both against **Tier-1 All-Star pace (`perf_index = 0.0`)** and against **role-median MLB regulars (`perf_index_above_avg = 0.0`)**.

---

## 🎯 The Baseball Problem

Traditional front-office player evaluation frequently runs into three blind spots:

1. **Contract & Unit Distortion:** Comparing a `$780K` pre-arbitration breakout player directly against a `$25M` veteran obscures true roster-building efficiency unless production and salary surplus are normalized onto comparable scales.
2. **Position Misclassification (`DH` Inflation):** Static roster feeds frequently label multi-position players and young stars as `DH` when appearances split across outfield or infield spots—depriving them of accurate positional scarcity credit.
3. **Lagging Box-Score Metrics:** For hitters age 25 and under, underlying bat speed and contact quality (`Barrel%`, `Hard-Hit%`) often stabilize months before traditional box-score `OPS+` reflects their true ceiling.

---

## 🧠 How the Valuation Model Works

The scoring engine evaluates every active player across four sequential layers:

| Layer | Metric | What It Measures |
| :--- | :--- | :--- |
| **1. On-Field Production** | **Performance Index (`perf_index` & `perf_index_above_avg`)** | Role-specific composite (`field_player`, `starter`, `reliever`) anchored at **`0.0`** for Tier-1 All-Star baselines (`perf_index`) and dynamically centered at **`0.0`** for role-median MLB players (`perf_index_above_avg` via SQL `PERCENTILE_CONT(0.5)`). Incorporates empirical Bayes 3-year shrinkage (`shrunk_3yr_ops_plus`) and primary-position defensive adjustments (`rf9_above_pos`). |
| **2. Financial Efficiency** | **Cohort Payroll Surplus (`surplus_m`)** | Measured in **$1M base units** (`(Implied Production Value - Actual Salary) / 1,000,000`) relative to role cohort medians computed in PostgreSQL via `PERCENTILE_CONT(0.5)`. |
| **3. Calibrated Composite** | **30% Surplus / 70% Performance** | `surplus_m` is scaled onto the `perf_index` spread (`surplus_m / 5.0`) prior to blending so financial efficiency complements—rather than overwhelms—on-field talent. |
| **4. Biological Trajectory** | **Age Multiplier (`1.14x` → `0.68x`)** | Applies a steeper aging schedule rewarding controllable youth upside (`1.14x` at age ≤ 23) and discounting post-prime decline (`0.68x` at age 35+). |

### ✨ Defensive Position Hygiene & Statcast Youth Overlay
* **Official MLB Stats API + FanGraphs Fielding Resolution (`fix_dh_positions.py`):** Cross-references multi-year FanGraphs fielding logs (`2024–2026`, parsing multi-position strings like `2B/SS` and `LF/RF`) with the official **MLB Stats API** (`statsapi.mlb.com`) so true position players are credited at their primary defensive spot rather than `DH`.
* **Statcast Youth Signal (Age ≤ 25):** Blends **`65% Barrel%`** and **`35% Hard-Hit%`** to detect pre-breakout hitters whose contact quality outpaces their surface `OPS+`.

---

## 📈 Out-of-Sample Backtest Validation (`1995–2013`)

To prevent overfitting, composite weights and aging slopes were calibrated on historical cohorts (`1995–2006`) and evaluated out-of-sample (`2007–2013`) against future multi-year player value:

* **Training Rank Correlation (`1995–2006`):** Spearman $r = \mathbf{0.5181}$
* **Out-of-Sample Test Correlation (`2007–2013`):** Spearman $r = \mathbf{0.4792}$
* **Key Takeaway:** Weighting **70% Performance Index / 30% Payroll Surplus ($1M units)** with a steeper **`1.14x–0.68x`** age curve consistently outperformed unweighted production or raw dollar-surplus rankings in identifying surplus-generating arbitration cohorts.

---

## 🏗️ System Architecture & Weekly Automation

The pipeline runs end-to-end every week via **GitHub Actions** (`.github/workflows/weekly-sync.yml`), refreshing **Neon PostgreSQL** (`active_player_scores`) automatically:

```text
[Lahman Core + FanGraphs Fielding + MLB Stats API + Statcast Data]
                                 │
                                 ▼
                  1. sync_to_neon.py (Ingestion & Schema Sync)
                                 │
                                 ▼
                  2. update_normalized_scores.py (Bayes Shrinkage, hof_score, surplus_m)
                                 │
                                 ▼
                  3. fix_dh_positions.py (MLB Stats API + Multi-Year Fielding Hygiene)
                                 │
                                 ▼
                  4. statcast_youth_valuation.py & age_curve_report.py
                                 │
                                 ▼
                  [Neon PostgreSQL: active_player_scores]
                                 │
                                 ▼
                  5. dashboard.py (Streamlit Community Cloud & Plotly UI)

                  🖥️ Interactive Dashboard FeaturesDual Benchmark Anchor Toggle: Switch seamlessly between Tier-1 All-Star Anchor (0.0 = All-Star) and Role-Average Anchor (0.0 = MLB Average).Market Inefficiency Quadrant: Shaded quadrant view with zoomed $1M surplus scaling, quadrant callouts, and non-overlapping top-target annotations.Young Hitters Statcast Watchlist (Age ≤ 25): Ranks pre-arbitration and rookie hitters by Statcast contact quality (65% Barrel% / 35% Hard-Hit%).Full Scouting Board & CSV Export: Filter by role (field_player, starter, reliever), verified primary position, age ceiling, and minimum $1M surplus, with one-click CSV download.🚀 Running LocallyBashgit clone [https://github.com/Barterdm/baseball-analytics.git](https://github.com/Barterdm/baseball-analytics.git)
cd baseball-analytics
pip install -r requirements.txt
export DATABASE_URL="postgresql://<user>:<password>@<neon-host>/neondb?sslmode=require"
streamlit run dashboard.py
📁 Repository StructureFile / DirectoryPurposedashboard.pyDark-themed Streamlit & Plotly interactive scouting application with dual benchmark anchorssync_to_neon.pyPulls seasonal stats, payrolls, and historical baselines into Neon PostgreSQLupdate_normalized_scores.pyCalculates empirical Bayes shrunk metrics, hof_score (perf_index), and $1M surplus_mfeature_engineering.pyCore feature transformations, cohort medians, and composite weighting logicfix_dh_positions.pyResolves misclassified DH/OF records via MLB Stats API and multi-year FanGraphs fielding logsstatcast_youth_valuation.pyApplies 65% Barrel% / 35% Hard-Hit% contact scoring for hitters age ≤ 25age_curve_report.pyGenerates biological aging-curve (1.14x–0.68x) diagnostics and cohort PNG visuals.github/workflows/weekly-sync.ymlAutomated weekly CI/CD pipeline executing all sync and enrichment scripts
---

### 2. Auto-Detect Your Generated `.png` & Push `README.md` in Codespaces

Run this command block in `/workspaces/baseball-analytics`—it automatically locates any `.png` file you generated in the repo (or `assets/`), links it cleanly inside `README.md`, and pushes to `main`:

```bash
cd /workspaces/baseball-analytics && \
mkdir -p assets && \
PNG_PATH=$(find . -maxdepth 2 -name "*.png" | head -n 1 | sed 's|^\./||') && \
if [ -z "$PNG_PATH" ]; then PNG_PATH="assets/market_inefficiency.png"; fi && \
echo "Linking PNG in README.md: $PNG_PATH" && \
cat << 'EOF' > README.md
# ⚾ MLB Player Valuation & Market Inefficiency Pipeline

[![Live Dashboard](https://img.shields.io/badge/Live_Dashboard-Streamlit_Cloud-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://mlb-market-project.streamlit.app/)
[![Database](https://img.shields.io/badge/Database-Neon_PostgreSQL-00E599?style=for-the-badge&logo=postgresql&logoColor=black)](https://neon.tech/)
[![Automation](https://img.shields.io/badge/CI%2FCD-GitHub_Actions_Weekly_Sync-2088FF?style=for-the-badge&logo=github-actions&logoColor=white)](https://github.com/Barterdm/baseball-analytics/actions)

**Explore the Live Interactive Dashboard:** 👉 **[mlb-market-project.streamlit.app](https://mlb-market-project.streamlit.app/)**

An automated end-to-end baseball research and player valuation pipeline designed to surface **undervalued pre-arbitration hitters and under-30 arbitration bargains**. By combining multi-year empirical Bayes production baselines, cohort payroll surplus denominated in **$1M base units (`surplus_m`)**, biological aging curves, official MLB Stats API + FanGraphs defensive position hygiene, and Statcast batted-ball quality, the platform identifies market inefficiencies before box-score stats or free-agent contracts catch up.

---

## 📊 Market Inefficiency & Aging Curve Diagnostics

![MLB Market Inefficiency & Valuation Diagnostics](PNG_PLACEHOLDER)

* **Prime Value Quadrant (`x > 0, y > 0`):** Isolates players outperforming their role benchmark while generating positive payroll surplus in **$1M base units**.
* **Role-Centered & All-Star Anchors:** Evaluates players both against **Tier-1 All-Star pace (`perf_index = 0.0`)** and against **role-median MLB regulars (`perf_index_above_avg = 0.0`)**.

---

## 🎯 The Baseball Problem

Traditional front-office player evaluation frequently runs into three blind spots:

1. **Contract & Unit Distortion:** Comparing a `$780K` pre-arbitration breakout player directly against a `$25M` veteran obscures true roster-building efficiency unless production and salary surplus are normalized onto comparable scales.
2. **Position Misclassification (`DH` Inflation):** Static roster feeds frequently label multi-position players and young stars as `DH` when appearances split across outfield or infield spots—depriving them of accurate positional scarcity credit.
3. **Lagging Box-Score Metrics:** For hitters age 25 and under, underlying bat speed and contact quality (`Barrel%`, `Hard-Hit%`) often stabilize months before traditional box-score `OPS+` reflects their true ceiling.

---

## 🧠 How the Valuation Model Works

The scoring engine evaluates every active player across four sequential layers:

| Layer | Metric | What It Measures |
| :--- | :--- | :--- |
| **1. On-Field Production** | **Performance Index (`perf_index` & `perf_index_above_avg`)** | Role-specific composite (`field_player`, `starter`, `reliever`) anchored at **`0.0`** for Tier-1 All-Star baselines (`perf_index`) and dynamically centered at **`0.0`** for role-median MLB players (`perf_index_above_avg` via SQL `PERCENTILE_CONT(0.5)`). Incorporates empirical Bayes 3-year shrinkage (`shrunk_3yr_ops_plus`) and primary-position defensive adjustments (`rf9_above_pos`). |
| **2. Financial Efficiency** | **Cohort Payroll Surplus (`surplus_m`)** | Measured in **$1M base units** (`(Implied Production Value - Actual Salary) / 1,000,000`) relative to role cohort medians computed in PostgreSQL via `PERCENTILE_CONT(0.5)`. |
| **3. Calibrated Composite** | **30% Surplus / 70% Performance** | `surplus_m` is scaled onto the `perf_index` spread (`surplus_m / 5.0`) prior to blending so financial efficiency complements—rather than overwhelms—on-field talent. |
| **4. Biological Trajectory** | **Age Multiplier (`1.14x` → `0.68x`)** | Applies a steeper aging schedule rewarding controllable youth upside (`1.14x` at age <= 23) and discounting post-prime decline (`0.68x` at age 35+). |

### ✨ Defensive Position Hygiene & Statcast Youth Overlay
* **Official MLB Stats API + FanGraphs Fielding Resolution (`fix_dh_positions.py`):** Cross-references multi-year FanGraphs fielding logs (`2024–2026`, parsing multi-position strings like `2B/SS` and `LF/RF`) with the official **MLB Stats API** (`statsapi.mlb.com`) so true position players are credited at their primary defensive spot rather than `DH`.
* **Statcast Youth Signal (Age <= 25):** Blends **`65% Barrel%`** and **`35% Hard-Hit%`** to detect pre-breakout hitters whose contact quality outpaces their surface `OPS+`.

---

## 📈 Out-of-Sample Backtest Validation (`1995–2013`)

To prevent overfitting, composite weights and aging slopes were calibrated on historical cohorts (`1995–2006`) and evaluated out-of-sample (`2007–2013`) against future multi-year player value:

* **Training Rank Correlation (`1995–2006`):** Spearman r = **0.5181**
* **Out-of-Sample Test Correlation (`2007–2013`):** Spearman r = **0.4792**
* **Key Takeaway:** Weighting **70% Performance Index / 30% Payroll Surplus ($1M units)** with a steeper **`1.14x–0.68x`** age curve consistently outperformed unweighted production or raw dollar-surplus rankings in identifying surplus-generating arbitration cohorts.

---

## 🏗️ System Architecture & Weekly Automation

The pipeline runs end-to-end every week via **GitHub Actions** (`.github/workflows/weekly-sync.yml`), refreshing **Neon PostgreSQL** (`active_player_scores`) automatically:

```text
[Lahman Core + FanGraphs Fielding + MLB Stats API + Statcast Data]
                                 │
                                 ▼
                  1. sync_to_neon.py (Ingestion & Schema Sync)
                                 │
                                 ▼
                  2. update_normalized_scores.py (Bayes Shrinkage, hof_score, surplus_m)
                                 │
                                 ▼
                  3. fix_dh_positions.py (MLB Stats API + Multi-Year Fielding Hygiene)
                                 │
                                 ▼
                  4. statcast_youth_valuation.py & age_curve_report.py
                                 │
                                 ▼
                  [Neon PostgreSQL: active_player_scores]
                                 │
                                 ▼
                  5. dashboard.py (Streamlit Community Cloud & Plotly UI)
## 🖥️ Interactive Dashboard Features

* **Dual Benchmark Anchor Toggle:** Switch seamlessly between **Tier-1 All-Star Anchor (`0.0 = All-Star`)** and **Role-Average Anchor (`0.0 = MLB Average`)**.
* **Market Inefficiency Quadrant:** Shaded quadrant view with zoomed `$1M` surplus scaling, quadrant callouts, and non-overlapping top-target annotations.
* **Young Hitters Statcast Watchlist (Age <= 25):** Ranks pre-arbitration and rookie hitters by Statcast contact quality (`65% Barrel% / 35% Hard-Hit%`).
* **Full Scouting Board & CSV Export:** Filter by role (`field_player`, `starter`, `reliever`), verified primary position, age ceiling, and minimum `$1M` surplus, with one-click CSV download.

---

## 🚀 Running Locally

```bash
git clone [https://github.com/Barterdm/baseball-analytics.git](https://github.com/Barterdm/baseball-analytics.git)
cd baseball-analytics
pip install -r requirements.txt
export DATABASE_URL="postgresql://<user>:<password>@<neon-host>/neondb?sslmode=require"
streamlit run dashboard.py