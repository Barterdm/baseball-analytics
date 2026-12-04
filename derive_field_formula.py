import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sync_to_neon import get_engine, LAHMAN_BASE

POS_DIFFICULTY = {
    "C": 1.0,
    "SS": 0.9,
    "2B": 0.75,
    "CF": 0.75,
    "3B": 0.65,
    "OF": 0.45,
    "RF": 0.4,
    "LF": 0.3,
    "1B": 0.1,
    "DH": 0.0,
}

OFFENSE_FEATURES = ["OPS", "ISO", "HR_162", "R_162", "RBI_162", "BB_162", "SB_162"]
DEFENSE_FEATURES = ["pos_value", "rf9_above_pos", "fld_pct_above_pos", "gg_per_162"]


def build_field_player_dataset():
    """Load retired MLB field players with batting, decade-adjusted primary fielding, and Gold Gloves."""
    hof = pd.read_csv(f"{LAHMAN_BASE}/contrib/HallOfFame.csv")
    people = pd.read_csv(f"{LAHMAN_BASE}/core/People.csv")
    batting = pd.read_csv(f"{LAHMAN_BASE}/core/Batting.csv")
    fielding = pd.read_csv(f"{LAHMAN_BASE}/core/Fielding.csv")
    awards = pd.read_csv(f"{LAHMAN_BASE}/contrib/AwardsPlayers.csv")

    # 1. Identify primary position per player (excluding pitchers)
    pos_counts = fielding.groupby(["playerID", "POS"], as_index=False)["G"].sum()
    primary_pos = pos_counts.sort_values("G", ascending=False).drop_duplicates("playerID")
    primary_pos = primary_pos[primary_pos["POS"] != "P"].copy()
    field_players = set(primary_pos["playerID"])

    # Aggregate defensive stats strictly from rows at each player's primary position
    primary_fielding = fielding.merge(primary_pos[["playerID", "POS"]], on=["playerID", "POS"])
    def_agg = primary_fielding.groupby("playerID", as_index=False).agg(
        primary_def_G=("G", "sum"),
        primary_InnOuts=("InnOuts", "sum"),
        primary_PO=("PO", "sum"),
        primary_A=("A", "sum"),
        primary_E=("E", "sum"),
    )

    # 2. Career Gold Gloves
    gg = (
        awards[awards["awardID"] == "Gold Glove"]
        .groupby("playerID", as_index=False)
        .size()
        .rename(columns={"size": "gold_gloves"})
    )

    inducted_ids = set(
        hof[(hof["inducted"] == "Y") & (hof["category"] == "Player")]["playerID"]
    )

    # 3. Career batting totals
    career = batting[batting["playerID"].isin(field_players)].groupby("playerID", as_index=False).agg(
        last_year=("yearID", "max"),
        G=("G", "sum"),
        AB=("AB", "sum"),
        R=("R", "sum"),
        H=("H", "sum"),
        doubles=("2B", "sum"),
        triples=("3B", "sum"),
        HR=("HR", "sum"),
        RBI=("RBI", "sum"),
        SB=("SB", "sum"),
        BB=("BB", "sum"),
        HBP=("HBP", "sum"),
        SF=("SF", "sum"),
    )

    career = career[(career["AB"] >= 1500) & (career["last_year"] <= 2020)].copy()
    career = (
        career.merge(people[["playerID", "nameFirst", "nameLast"]], on="playerID", how="left")
        .merge(primary_pos[["playerID", "POS"]], on="playerID", how="left")
        .merge(def_agg, on="playerID", how="left")
        .merge(gg, on="playerID", how="left")
    )
    career["gold_gloves"] = career["gold_gloves"].fillna(0)
    career["full_name"] = career["nameFirst"] + " " + career["nameLast"]
    career["is_hof"] = career["playerID"].isin(inducted_ids).astype(int)
    career["decade"] = (career["last_year"] // 10) * 10

    # Offensive rate & per-162-game pace features
    singles = career["H"] - career["doubles"] - career["triples"] - career["HR"]
    tb = singles + 2 * career["doubles"] + 3 * career["triples"] + 4 * career["HR"]
    pa_est = (career["AB"] + career["BB"] + career["HBP"].fillna(0) + career["SF"].fillna(0)).replace(0, np.nan)

    career["AVG"] = career["H"] / career["AB"]
    career["OBP"] = (career["H"] + career["BB"] + career["HBP"].fillna(0)) / pa_est
    career["SLG"] = tb / career["AB"]
    career["OPS"] = career["OBP"] + career["SLG"]
    career["ISO"] = career["SLG"] - career["AVG"]
    career["HR_162"] = (career["HR"] / career["G"]) * 162
    career["R_162"] = (career["R"] / career["G"]) * 162
    career["RBI_162"] = (career["RBI"] / career["G"]) * 162
    career["BB_162"] = (career["BB"] / career["G"]) * 162
    career["SB_162"] = (career["SB"] / career["G"]) * 162

    # Primary-position defensive innings (InnOuts / 3; fallback to primary_def_G * 9 if InnOuts missing)
    primary_innings = np.where(
        career["primary_InnOuts"].fillna(0) > 0,
        career["primary_InnOuts"] / 3.0,
        career["primary_def_G"].fillna(0) * 9.0,
    )
    po = career["primary_PO"].fillna(0)
    assists = career["primary_A"].fillna(0)
    errors = career["primary_E"].fillna(0)
    chances = po + assists + errors

    career["rf_9"] = np.where(primary_innings > 0, ((po + assists) * 9.0) / primary_innings, np.nan)
    career["fld_pct"] = np.where(chances > 0, (po + assists) / chances, 0.980)

    # Compare strictly against peers sharing the same primary position AND decade
    career["rf9_above_pos"] = career["rf_9"] - career.groupby(["POS", "decade"])["rf_9"].transform("mean")
    career["fld_pct_above_pos"] = career["fld_pct"] - career.groupby(["POS", "decade"])["fld_pct"].transform("mean")
    career["pos_value"] = career["POS"].map(POS_DIFFICULTY).fillna(0.3)
    career["gg_per_162"] = (career["gold_gloves"] / np.maximum(career["primary_def_G"].fillna(career["G"]), 1.0)) * 162

    all_cols = OFFENSE_FEATURES + DEFENSE_FEATURES
    return career.dropna(subset=all_cols).reset_index(drop=True)


def derive_combined_formula():
    df = build_field_player_dataset()
    all_features = OFFENSE_FEATURES + DEFENSE_FEATURES

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[all_features].values)
    y = df["is_hof"].values

    clf = LogisticRegression(C=1.0, class_weight="balanced", random_state=42)
    clf.fit(X_scaled, y)

    n_off = len(OFFENSE_FEATURES)
    off_coefs = clf.coef_[0][:n_off]
    def_coefs = clf.coef_[0][n_off:]

    off_raw = X_scaled[:, :n_off] @ off_coefs
    def_raw = X_scaled[:, n_off:] @ def_coefs

    df["offense_score"] = np.round(off_raw, 3)
    df["defense_score"] = np.round(def_raw, 3)

    raw_combined = off_raw + def_raw
    cutoff_95 = np.percentile(raw_combined[df["is_hof"] == 1], 5)

    df["combined_score"] = np.round(raw_combined - cutoff_95, 3)
    df["rating"] = np.where(df["combined_score"] >= 0, "+", "-")

    hof_only = df[df["is_hof"] == 1]
    non_hof = df[df["is_hof"] == 0]

    print("=== UNIFIED 95% HOF FIELD PLAYER FORMULA (DECADE + POSITION RF/9) ===")
    off_terms = [f"({(c/s):+.4f}*{f})" for f, c, s in zip(OFFENSE_FEATURES, off_coefs, scaler.scale_[:n_off])]
    def_terms = [f"({(c/s):+.4f}*{f})" for f, c, s in zip(DEFENSE_FEATURES, def_coefs, scaler.scale_[n_off:])]
    print("Offense_Score  = " + " ".join(off_terms))
    print("Defense_Score  = " + " ".join(def_terms))
    print(f"Combined_Score = Offense_Score + Defense_Score - ({cutoff_95 + np.sum((clf.coef_[0] * scaler.mean_) / scaler.scale_):+.4f})")

    print(f"\nValidation (N={len(df)} Retired Field Players):")
    print(f"  - HOF Field Players Matched : {(hof_only['combined_score'] >= 0).mean()*100:.1f}% ({(hof_only['combined_score'] >= 0).sum()}/{len(hof_only)})")
    print(f"  - Non-HOF Players Passing   : {(non_hof['combined_score'] >= 0).mean()*100:.1f}% ({(non_hof['combined_score'] >= 0).sum()}/{len(non_hof)})")

    print("\nDecade-Adjusted RF/9 & Combined Score Check (Brooks Robinson & Ozzie Smith):")
    sample_names = [
        "Brooks Robinson", "Ozzie Smith", "Johnny Bench", "Ivan Rodriguez",
        "Babe Ruth", "Ted Williams", "Willie Mays", "Mike Schmidt"
    ]
    print(
        hof_only[hof_only["full_name"].isin(sample_names)]
        .sort_values("combined_score", ascending=False)
        [["full_name", "POS", "last_year", "rf_9", "rf9_above_pos", "offense_score", "defense_score", "combined_score", "rating"]]
        .to_string(index=False)
    )

    engine = get_engine(unpooled=False)
    df.to_sql("hof_field_player_formula", engine, if_exists="replace", index=False)
    print("\nUpdated 'hof_field_player_formula' in Neon PostgreSQL.")


if __name__ == "__main__":
    derive_combined_formula()
