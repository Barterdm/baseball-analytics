import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sync_to_neon import get_engine, LAHMAN_BASE

# Multiplier applied to standardized cy_young_per_10yr weight (> 1.0 gives extra credit for Cy Young wins)
CY_YOUNG_BOOST = 1.40

STARTER_FEATURES = [
    "era_vs_decade",
    "whip_vs_decade",
    "k9_vs_decade",
    "k_bb_ratio",
    "HR_9",
    "ip_per_g",
    "cy_young_per_10yr",
]

RELIEVER_FEATURES = [
    "era_vs_decade",
    "whip_vs_decade",
    "k9_vs_decade",
    "k_bb_ratio",
    "HR_9",
    "sv_per_162",
    "cy_young_per_10yr",
]


def build_pitcher_dataset():
    """Load retired MLB pitchers separated into Starters vs. Relievers with decade-adjusted rates."""
    hof = pd.read_csv(f"{LAHMAN_BASE}/contrib/HallOfFame.csv")
    people = pd.read_csv(f"{LAHMAN_BASE}/core/People.csv")
    pitching = pd.read_csv(f"{LAHMAN_BASE}/core/Pitching.csv")
    awards = pd.read_csv(f"{LAHMAN_BASE}/contrib/AwardsPlayers.csv")

    inducted_ids = set(
        hof[(hof["inducted"] == "Y") & (hof["category"] == "Player")]["playerID"]
    )

    cy = (
        awards[awards["awardID"] == "Cy Young Award"]
        .groupby("playerID", as_index=False)
        .size()
        .rename(columns={"size": "cy_youngs"})
    )

    career = pitching.groupby("playerID", as_index=False).agg(
        last_year=("yearID", "max"),
        seasons=("yearID", "nunique"),
        G=("G", "sum"),
        GS=("GS", "sum"),
        W=("W", "sum"),
        L=("L", "sum"),
        SV=("SV", "sum"),
        IPouts=("IPouts", "sum"),
        H=("H", "sum"),
        ER=("ER", "sum"),
        HR=("HR", "sum"),
        BB=("BB", "sum"),
        SO=("SO", "sum"),
    )

    career = career[career["last_year"] <= 2020].copy()
    career["IP"] = career["IPouts"] / 3.0
    career["gs_ratio"] = career["GS"] / career["G"].replace(0, np.nan)

    career["pitcher_role"] = np.where(career["gs_ratio"] >= 0.50, "starter", "reliever")
    starters = career[(career["pitcher_role"] == "starter") & (career["IP"] >= 500)].copy()
    relievers = career[(career["pitcher_role"] == "reliever") & ((career["IP"] >= 300) | (career["SV"] >= 100))].copy()
    career = pd.concat([starters, relievers], ignore_index=True)

    career = (
        career.merge(people[["playerID", "nameFirst", "nameLast"]], on="playerID", how="left")
        .merge(cy, on="playerID", how="left")
    )
    career["cy_youngs"] = career["cy_youngs"].fillna(0)
    career["full_name"] = career["nameFirst"] + " " + career["nameLast"]
    career["is_hof"] = career["playerID"].isin(inducted_ids).astype(int)
    career["decade"] = (career["last_year"] // 10) * 10

    ip = career["IP"]
    career["ERA"] = (career["ER"] * 9.0) / ip
    career["WHIP"] = (career["BB"] + career["H"]) / ip
    career["K_9"] = (career["SO"] * 9.0) / ip
    career["BB_9"] = (career["BB"] * 9.0) / ip
    career["HR_9"] = (career["HR"] * 9.0) / ip
    career["k_bb_ratio"] = career["SO"] / np.maximum(career["BB"], 1.0)
    career["ip_per_g"] = ip / career["G"].replace(0, np.nan)
    career["sv_per_162"] = (career["SV"] / career["G"].replace(0, np.nan)) * 162.0
    career["cy_young_per_10yr"] = (career["cy_youngs"] / np.maximum(career["seasons"], 1.0)) * 10.0

    career["era_vs_decade"] = career.groupby(["pitcher_role", "decade"])["ERA"].transform("mean") - career["ERA"]
    career["whip_vs_decade"] = career.groupby(["pitcher_role", "decade"])["WHIP"].transform("mean") - career["WHIP"]
    career["k9_vs_decade"] = career["K_9"] - career.groupby(["pitcher_role", "decade"])["K_9"].transform("mean")

    all_cols = list(set(STARTER_FEATURES + RELIEVER_FEATURES))
    return career.dropna(subset=all_cols).reset_index(drop=True)


def fit_role_formula(df_role: pd.DataFrame, features: list[str], role_label: str) -> pd.DataFrame:
    """Fit discriminative 95% HOF logistic formula with boosted Cy Young weighting."""
    df_role = df_role.copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_role[features].values)
    y = df_role["is_hof"].values

    clf = LogisticRegression(C=1.0, class_weight="balanced", random_state=42)
    clf.fit(X_scaled, y)

    # Boost the learned coefficient on cy_young_per_10yr
    coefs = clf.coef_[0].copy()
    if "cy_young_per_10yr" in features:
        cy_idx = features.index("cy_young_per_10yr")
        coefs[cy_idx] *= CY_YOUNG_BOOST

    raw_scores = X_scaled @ coefs + clf.intercept_[0]
    hof_scores = raw_scores[y == 1]

    cutoff_95 = np.percentile(hof_scores, 5)
    df_role["raw_formula_score"] = raw_scores
    df_role["signed_score"] = np.round(raw_scores - cutoff_95, 3)
    df_role["rating"] = np.where(df_role["signed_score"] >= 0, "+", "-")

    hof_only = df_role[df_role["is_hof"] == 1]
    non_hof = df_role[df_role["is_hof"] == 0]

    terms = [
        f"({(c / s):+.4f}*{f})"
        for f, c, s in zip(features, coefs, scaler.scale_)
    ]
    intercept_raw = clf.intercept_[0] - np.sum((coefs * scaler.mean_) / scaler.scale_) - cutoff_95

    print(f"\n=== 95% HOF {role_label.upper()} FORMULA (CY_YOUNG_BOOST={CY_YOUNG_BOOST}x) ===")
    print("Score = " + " ".join(terms) + f" {intercept_raw:+.4f}")
    print(f"Validation (N={len(df_role)} Retired {role_label}s):")
    print(f"  - HOF {role_label}s Matched    : {(hof_only['signed_score'] >= 0).mean()*100:.1f}% ({(hof_only['signed_score'] >= 0).sum()}/{len(hof_only)})")
    print(f"  - Non-HOF {role_label}s Passing: {(non_hof['signed_score'] >= 0).mean()*100:.1f}% ({(non_hof['signed_score'] >= 0).sum()}/{len(non_hof)})")

    return df_role


def derive_pitcher_formulas():
    df = build_pitcher_dataset()

    starters_scored = fit_role_formula(
        df[df["pitcher_role"] == "starter"], STARTER_FEATURES, "Starting Pitcher"
    )
    relievers_scored = fit_role_formula(
        df[df["pitcher_role"] == "reliever"], RELIEVER_FEATURES, "Relief Pitcher"
    )

    combined = pd.concat([starters_scored, relievers_scored], ignore_index=True)
    hof_only = combined[combined["is_hof"] == 1]

    print("\nTop 10 HOF Starters by Signed Score:")
    print(
        hof_only[hof_only["pitcher_role"] == "starter"]
        .sort_values("signed_score", ascending=False)
        [["full_name", "last_year", "cy_youngs", "ERA", "WHIP", "K_9", "signed_score", "rating"]]
        .head(10)
        .to_string(index=False)
    )

    print("\nAll Inducted HOF Relievers Scored:")
    print(
        hof_only[hof_only["pitcher_role"] == "reliever"]
        .sort_values("signed_score", ascending=False)
        [["full_name", "last_year", "cy_youngs", "ERA", "WHIP", "K_9", "SV", "signed_score", "rating"]]
        .to_string(index=False)
    )

    engine = get_engine(unpooled=False)
    combined.to_sql("hof_pitcher_formula", engine, if_exists="replace", index=False)
    print("\nSaved updated 'hof_pitcher_formula' table to Neon PostgreSQL.")


if __name__ == "__main__":
    derive_pitcher_formulas()
