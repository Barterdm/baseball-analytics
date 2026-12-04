import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_OUT = os.path.join(BASE_DIR, "backtest_results_1995_2013.csv")
PNG_OUT = os.path.join(BASE_DIR, "backtest_validation_16x9.png")

# Chadwick Baseball Databank raw GitHub mirrors
DATABANK_URLS = [
    "https://raw.githubusercontent.com/chadwickbureau/baseballdatabank/master/core",
    "https://raw.githubusercontent.com/chadwickbureau/baseballdatabank/master/contrib",
    "https://raw.githubusercontent.com/cbwinslow/baseballdatabank/master/core",
    "https://raw.githubusercontent.com/cbwinslow/baseballdatabank/master/contrib",
    "https://raw.githubusercontent.com/chadwickbureau/baseballdatabank/2023.1/contrib",
]

POS_DIFFICULTY = {
    "C": 1.00,
    "SS": 0.90,
    "CF": 0.75,
    "2B": 0.75,
    "3B": 0.60,
    "OF": 0.45,
    "RF": 0.40,
    "LF": 0.30,
    "1B": 0.10,
    "DH": 0.00,
}


def fetch_chadwick_table(filename: str) -> pd.DataFrame:
    # Check local cache first if sync_to_neon.py already downloaded CSVs
    local_candidates = [
        os.path.join(BASE_DIR, "data", filename),
        os.path.join(BASE_DIR, filename),
    ]
    for path in local_candidates:
        if os.path.isfile(path):
            return pd.read_csv(path)

    last_err = None
    for base in DATABANK_URLS:
        try:
            return pd.read_csv(f"{base}/{filename}")
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Could not load {filename} from local disk or Chadwick mirrors: {last_err}")


def age_multiplier(age: float) -> float:
    if age <= 24:
        return 1.12
    if age <= 26:
        return 1.06
    if age <= 29:
        return 1.00
    if age <= 31:
        return 0.93
    if age <= 33:
        return 0.85
    return 0.75


def prepare_historical_panels():
    print("Loading Chadwick People, Batting, Pitching, Fielding, and Salaries tables...")
    people = fetch_chadwick_table("People.csv")[["playerID", "nameFirst", "nameLast", "birthYear", "birthMonth"]]
    batting = fetch_chadwick_table("Batting.csv")
    pitching = fetch_chadwick_table("Pitching.csv")
    fielding = fetch_chadwick_table("Fielding.csv")
    salaries = fetch_chadwick_table("Salaries.csv")

    people["player_name"] = (people["nameFirst"].fillna("") + " " + people["nameLast"].fillna("")).str.strip()
    # Baseball age as of June 30 of each season
    people["adj_birth_year"] = people["birthYear"] + np.where(people["birthMonth"].fillna(6) >= 7, 1, 0)

    # Aggregate multi-stint batting seasons
    bat_yr = (
        batting[batting["yearID"] >= 1985]
        .groupby(["playerID", "yearID"], as_index=False)
        .agg({"G": "sum", "AB": "sum", "H": "sum", "2B": "sum", "3B": "sum", "HR": "sum", "BB": "sum", "HBP": "sum", "SF": "sum"})
    )
    bat_yr["PA"] = bat_yr["AB"] + bat_yr["BB"] + bat_yr["HBP"].fillna(0) + bat_yr["SF"].fillna(0)
    bat_yr["1B"] = bat_yr["H"] - bat_yr["2B"] - bat_yr["3B"] - bat_yr["HR"]
    bat_yr["TB"] = bat_yr["1B"] + 2 * bat_yr["2B"] + 3 * bat_yr["3B"] + 4 * bat_yr["HR"]
    bat_yr["OBP"] = np.where(bat_yr["PA"] > 0, (bat_yr["H"] + bat_yr["BB"] + bat_yr["HBP"].fillna(0)) / bat_yr["PA"], 0.0)
    bat_yr["SLG"] = np.where(bat_yr["AB"] > 0, bat_yr["TB"] / bat_yr["AB"], 0.0)
    bat_yr["OPS"] = bat_yr["OBP"] + bat_yr["SLG"]

    # Primary position per player-season from Fielding.csv
    fld_yr = (
        fielding[(fielding["yearID"] >= 1985) & (fielding["POS"] != "P")]
        .groupby(["playerID", "yearID", "POS"], as_index=False)["G"]
        .sum()
        .sort_values(["playerID", "yearID", "G"], ascending=[True, True, False])
        .drop_duplicates(subset=["playerID", "yearID"])
        .rename(columns={"POS": "primary_pos", "G": "fld_g"})
    )

    bat_yr = bat_yr.merge(fld_yr[["playerID", "yearID", "primary_pos"]], on=["playerID", "yearID"], how="left")
    bat_yr["primary_pos"] = bat_yr["primary_pos"].fillna("DH")
    bat_yr["pos_weight"] = bat_yr["primary_pos"].map(POS_DIFFICULTY).fillna(0.0)

    # League-year OPS normalization so 1999 steroid-era stats compare fairly to 2014 pitcher-era stats
    lg_ops = bat_yr[bat_yr["PA"] >= 200].groupby("yearID")["OPS"].transform("mean")
    bat_yr["lg_ops"] = bat_yr.groupby("yearID")["OPS"].transform(lambda s: s[bat_yr.loc[s.index, "PA"] >= 200].mean())
    bat_yr["ops_plus_proxy"] = np.where(bat_yr["lg_ops"] > 0, (bat_yr["OPS"] / bat_yr["lg_ops"]) * 100.0, 100.0)

    # Position-neutral single-season talent rate (centered around 0.0 for ~95% HOF pace)
    bat_yr["hof_score"] = ((bat_yr["ops_plus_proxy"] - 125.0) / 30.0) + (bat_yr["pos_weight"] * 0.45)
    # Single-season realized value (rate * playing time so durability counts in forward window)
    bat_yr["season_realized_value"] = ((bat_yr["ops_plus_proxy"] / 100.0) + 0.25 * bat_yr["pos_weight"]) * (bat_yr["PA"] / 600.0)
    bat_yr["role"] = "field_player"

    # Aggregate multi-stint pitching seasons
    pit_yr = (
        pitching[pitching["yearID"] >= 1985]
        .groupby(["playerID", "yearID"], as_index=False)
        .agg({"G": "sum", "GS": "sum", "IPouts": "sum", "ER": "sum", "H": "sum", "BB": "sum", "SO": "sum"})
    )
    pit_yr["IP"] = pit_yr["IPouts"] / 3.0
    pit_yr["ERA"] = np.where(pit_yr["IP"] > 0, (pit_yr["ER"] * 9.0) / pit_yr["IP"], 4.50)
    pit_yr["WHIP"] = np.where(pit_yr["IP"] > 0, (pit_yr["H"] + pit_yr["BB"]) / pit_yr["IP"], 1.35)
    pit_yr["role"] = np.where((pit_yr["GS"] / pit_yr["G"].clip(lower=1)) >= 0.5, "starter", "reliever")
    pit_yr["primary_pos"] = np.where(pit_yr["role"] == "starter", "SP", "RP")

    pit_yr["lg_era"] = pit_yr.groupby("yearID")["ERA"].transform(lambda s: s[pit_yr.loc[s.index, "IP"] >= 50].mean())
    pit_yr["era_plus_proxy"] = np.where(pit_yr["ERA"] > 0, (pit_yr["lg_era"] / pit_yr["ERA"]) * 100.0, 100.0)
    pit_yr["era_plus_proxy"] = pit_yr["era_plus_proxy"].clip(40, 220)
    pit_yr["hof_score"] = (pit_yr["era_plus_proxy"] - 125.0) / 32.0
    pit_yr["season_realized_value"] = np.where(
        pit_yr["role"] == "starter",
        (pit_yr["era_plus_proxy"] / 100.0) * (pit_yr["IP"] / 180.0),
        (pit_yr["era_plus_proxy"] / 100.0) * (pit_yr["IP"] / 65.0),
    )

    # Combine hitters and pitchers (keep primary role per player-season by games)
    cols = ["playerID", "yearID", "role", "primary_pos", "G", "hof_score", "season_realized_value"]
    combined = pd.concat([bat_yr[cols], pit_yr[cols]], ignore_index=True)
    combined = combined.sort_values(["playerID", "yearID", "G"], ascending=[True, True, False]).drop_duplicates(["playerID", "yearID"])

    # Cumulative career games up through anchor year T (no future leakage)
    combined = combined.sort_values(["playerID", "yearID"])
    combined["career_g"] = combined.groupby("playerID")["G"].cumsum()

    # Merge salaries and age
    sal_yr = salaries.groupby(["playerID", "yearID"], as_index=False)["salary"].sum()
    panel = combined.merge(sal_yr, on=["playerID", "yearID"], how="inner")
    panel = panel.merge(people[["playerID", "player_name", "adj_birth_year"]], on="playerID", how="left")
    panel["age"] = panel["yearID"] - panel["adj_birth_year"]
    return panel


def run_rolling_backtest(panel: pd.DataFrame) -> pd.DataFrame:
    records = []
    # Anchor years 1995..2013 evaluated over forward 3-year windows (T+1..T+3 through 2016)
    for anchor_yr in range(1995, 2014):
        curr = panel[panel["yearID"] == anchor_yr].copy()
        # Exclude league-minimum rookies (bottom 25% of annual salaries) to mirror > $850K cohort logic
        min_sal_cutoff = curr["salary"].quantile(0.25)
        curr = curr[
            (curr["salary"] > min_sal_cutoff)
            & (curr["age"].between(21, 39))
            & (
                ((curr["role"] == "field_player") & (curr["career_g"] >= 150) & (curr["G"] >= 70))
                | ((curr["role"] == "reliever") & (curr["career_g"] >= 60) & (curr["G"] >= 30))
                | ((curr["role"] == "starter") & (curr["career_g"] >= 30) & (curr["G"] >= 15))
            )
        ].copy()

        if curr.empty:
            continue

        # Cohort median salary among '+' trajectory players in anchor year T
        cohort_medians = (
            curr[curr["hof_score"] >= 0]
            .groupby("role")["salary"]
            .median()
            .to_dict()
        )
        fallback_median = curr[curr["hof_score"] >= 0]["salary"].median()
        curr["cohort_median_sal"] = curr["role"].map(cohort_medians).fillna(fallback_median)
        curr["salary_surplus"] = curr["cohort_median_sal"] - curr["salary"]

        # Age-adjusted HOF trajectory score
        curr["age_mult"] = curr["age"].apply(age_multiplier)
        curr["age_adj_hof_score"] = ((curr["hof_score"] + 2.5) * curr["age_mult"]) - 2.5

        # Within-cohort percentiles & blended indices (60% Surplus + 40% Performance)
        curr["raw_hof_pct"] = curr.groupby("role")["hof_score"].rank(pct=True) * 100.0
        curr["adj_hof_pct"] = curr.groupby("role")["age_adj_hof_score"].rank(pct=True) * 100.0
        curr["surplus_pct"] = curr.groupby("role")["salary_surplus"].rank(pct=True) * 100.0

        curr["raw_value_index"] = 0.60 * curr["surplus_pct"] + 0.40 * curr["raw_hof_pct"]
        curr["age_adj_value_index"] = 0.60 * curr["surplus_pct"] + 0.40 * curr["adj_hof_pct"]

        # Forward 3-year realized value (T+1, T+2, T+3) — injured/retired players get 0 for missed seasons
        fwd = (
            panel[panel["yearID"].between(anchor_yr + 1, anchor_yr + 3)]
            .groupby("playerID", as_index=False)
            .agg(
                fwd_3yr_realized_value=("season_realized_value", "sum"),
                fwd_3yr_games=("G", "sum"),
                fwd_3yr_salary=("salary", "sum"),
            )
        )

        merged = curr.merge(fwd, on="playerID", how="left")
        merged["fwd_3yr_realized_value"] = merged["fwd_3yr_realized_value"].fillna(0.0)
        merged["fwd_3yr_games"] = merged["fwd_3yr_games"].fillna(0)
        # Forward 3-year surplus = 3 * anchor cohort median salary minus actual 3-yr salary paid (or replacement cost)
        merged["fwd_3yr_surplus"] = (3.0 * merged["cohort_median_sal"]) - merged["fwd_3yr_salary"].fillna(3.0 * min_sal_cutoff)
        merged["fwd_3yr_total_utility"] = (
            merged.groupby("role")["fwd_3yr_realized_value"].rank(pct=True) * 60.0
            + merged.groupby("role")["fwd_3yr_surplus"].rank(pct=True) * 40.0
        )
        records.append(merged)

    return pd.concat(records, ignore_index=True)


def summarize_and_plot(bt: pd.DataFrame) -> None:
    bt.to_csv(CSV_OUT, index=False)
    print(f"\nSaved {len(bt):,} player-season backtest observations (1995-2013) to {CSV_OUT}\n")

    summary_rows = []
    for cohort, grp in [("ALL COHORTS", bt)] + list(bt.groupby("role")):
        r_raw, p_raw = spearmanr(grp["raw_value_index"], grp["fwd_3yr_total_utility"])
        r_adj, p_adj = spearmanr(grp["age_adj_value_index"], grp["fwd_3yr_total_utility"])

        # Top-decile precision: % of Top 10% predicted bargains that finish in Top 25% of 3-yr forward utility
        top10_raw = grp[grp["raw_value_index"] >= grp["raw_value_index"].quantile(0.90)]
        top10_adj = grp[grp["age_adj_value_index"] >= grp["age_adj_value_index"].quantile(0.90)]
        hit_raw = (top10_raw["fwd_3yr_total_utility"] >= 75.0).mean() * 100.0
        hit_adj = (top10_adj["fwd_3yr_total_utility"] >= 75.0).mean() * 100.0
        avg_3yr_val_adj = top10_adj["fwd_3yr_realized_value"].mean()
        avg_3yr_val_raw = top10_raw["fwd_3yr_realized_value"].mean()

        summary_rows.append({
            "Cohort": cohort,
            "N": len(grp),
            "Raw Spearman r": round(r_raw, 4),
            "Age-Adj Spearman r": round(r_adj, 4),
            "Corr Lift": round(r_adj - r_raw, 4),
            "Top-10% Hit Rate (Raw)": f"{hit_raw:.1f}%",
            "Top-10% Hit Rate (Age-Adj)": f"{hit_adj:.1f}%",
            "Top-10% Avg 3-Yr Output (Raw vs Adj)": f"{avg_3yr_val_raw:.2f} -> {avg_3yr_val_adj:.2f}",
        })

    res_df = pd.DataFrame(summary_rows)
    print("=== OUT-OF-SAMPLE 3-YEAR FORWARD BACKTEST (1995–2013 ANCHORS) ===")
    print(res_df.to_string(index=False))

    # --- Plot Decile Calibration Curve (Raw vs. Age-Adjusted Index) ---
    bt["Raw Decile"] = pd.qcut(bt["raw_value_index"], 10, labels=[f"D{i}" for i in range(1, 11)])
    bt["Age-Adj Decile"] = pd.qcut(bt["age_adj_value_index"], 10, labels=[f"D{i}" for i in range(1, 11)])

    raw_dec = bt.groupby("Raw Decile", observed=False)["fwd_3yr_total_utility"].mean().reset_index()
    adj_dec = bt.groupby("Age-Adj Decile", observed=False)["fwd_3yr_total_utility"].mean().reset_index()

    sns.set_theme(style="whitegrid", context="talk")
    fig, ax = plt.subplots(figsize=(11.5, 6.8), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#F8FAFC")

    x = np.arange(10)
    width = 0.36
    ax.bar(x - width / 2, raw_dec["fwd_3yr_total_utility"], width, label="Unadjusted Value Index", color="#94A3B8", edgecolor="#475569")
    bars_adj = ax.bar(x + width / 2, adj_dec["fwd_3yr_total_utility"], width, label="Age-Adjusted Value Index", color="#059669", edgecolor="#0F172A")

    # Annotate top decile (D10) lift
    d10_raw = raw_dec["fwd_3yr_total_utility"].iloc[-1]
    d10_adj = adj_dec["fwd_3yr_total_utility"].iloc[-1]
    ax.annotate(
        f"Top Decile (D10)\nAge-Adj: {d10_adj:.1f} vs Raw: {d10_raw:.1f}",
        xy=(9 + width / 2, d10_adj),
        xytext=(6.2, d10_adj + 5.5),
        fontsize=11,
        fontweight="bold",
        color="#15803D",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#86EFAC"),
        arrowprops=dict(arrowstyle="->", color="#15803D", lw=1.3),
    )

    ax.set_xticks(x)
    ax.set_xticklabels([f"D{i}\n({'Lowest' if i==1 else 'Highest' if i==10 else ''})" for i in range(1, 11)], fontsize=11, fontweight="bold")
    ax.set_ylim(0, 88)
    ax.set_ylabel("Actual Forward 3-Year Realized Utility (0–100)", fontsize=12.5, fontweight="bold")
    ax.set_xlabel("Predicted Value Index Decile in Anchor Season T", fontsize=12.5, fontweight="bold")
    ax.set_title(
        "Out-of-Sample Backtest (1995–2013): Predicting Future 3-Year Player Value",
        loc="left", fontsize=16, fontweight="bold", color="#0F172A", pad=14,
    )
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=11)
    sns.despine(top=True, right=True)
    ax.grid(True, axis="y", linestyle=":", alpha=0.55)

    fig.savefig(PNG_OUT, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\nSaved backtest validation chart to: {PNG_OUT}")


if __name__ == "__main__":
    panel_df = prepare_historical_panels()
    backtest_df = run_rolling_backtest(panel_df)
    summarize_and_plot(backtest_df)
