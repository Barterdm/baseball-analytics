import numpy as np
import pandas as pd
from pybaseball import batting_stats_bref, pitching_stats_bref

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

# Recency weights: Year T (50%), Year T-1 (30%), Year T-2 (20%)
SEASON_WEIGHTS = {
    0: 0.50,
    1: 0.30,
    2: 0.20,
}

# Empirical stabilization priors (plate appearances / innings pitched)
PA_PRIOR = 350.0
SP_IP_PRIOR = 90.0
RP_IP_PRIOR = 40.0


def normalize_name(s: pd.Series) -> pd.Series:
    return (
        s.astype(str)
        .str.replace(r"[*#†]", "", regex=True)
        .str.normalize("NFKD")
        .str.encode("ascii", errors="ignore")
        .str.decode("utf-8")
        .str.lower()
        .str.strip()
    )


def get_numeric_col(df: pd.DataFrame, col: str, default: float = 0.0) -> pd.Series:
    """Safely extracts a numeric Series even when a column is missing from pybaseball output."""
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce").fillna(default)
    return pd.Series(default, index=df.index, dtype=float)


def compute_fip(df: pd.DataFrame, fip_constant: float = 3.15):
    """Computes Fielding Independent Pitching: ((13*HR + 3*(BB+HBP) - 2*SO) / IP) + C."""
    ip = get_numeric_col(df, "IP", 0.0)
    # Convert .1 and .2 baseball innings notation to true decimal thirds
    whole = np.floor(ip)
    rem = np.round((ip - whole) * 10)
    true_ip = whole + (rem / 3.0)

    hr = get_numeric_col(df, "HR", 0.0)
    bb = get_numeric_col(df, "BB", 0.0)
    hbp = get_numeric_col(df, "HBP", 0.0)
    so = get_numeric_col(df, "SO", 0.0)

    fip = np.where(true_ip > 0, ((13.0 * hr + 3.0 * (bb + hbp) - 2.0 * so) / true_ip) + fip_constant, np.nan)
    return pd.Series(fip, index=df.index), pd.Series(true_ip, index=df.index)


def fetch_3yr_batting_features(anchor_year: int = 2026) -> pd.DataFrame:
    """Pulls trailing 3 seasons of BRef batting stats with normalized OPS+ and 50/30/20 weights."""
    frames = []
    for lag, weight in SEASON_WEIGHTS.items():
        yr = anchor_year - lag
        print(f"Fetching Baseball Reference batting stats for {yr} (weight={weight:.2f})...")
        raw = batting_stats_bref(yr)
        raw["norm_name"] = normalize_name(raw["Name"])
        raw["pa"] = get_numeric_col(raw, "PA", 0.0)

        if "OPS+" in raw.columns:
            raw["ops_plus"] = get_numeric_col(raw, "OPS+", 100.0)
        else:
            # Compute OPS from OBP + SLG if OPS column is absent, then normalize to 100-centered OPS+
            if "OPS" in raw.columns:
                ops = get_numeric_col(raw, "OPS", 0.0)
            else:
                ops = get_numeric_col(raw, "OBP", 0.0) + get_numeric_col(raw, "SLG", 0.0)
            lg_ops = ops[raw["pa"] >= 150].mean()
            if pd.isna(lg_ops) or lg_ops <= 0:
                lg_ops = 0.715
            raw["ops_plus"] = np.where(ops > 0, (ops / lg_ops) * 100.0, 100.0)

        # Aggregate traded players across multiple stints within the same season (PA-weighted OPS+)
        raw["weighted_ops_num"] = raw["ops_plus"] * raw["pa"]
        agg = (
            raw.groupby("norm_name", as_index=False)
            .agg(pa=("pa", "sum"), weighted_ops_num=("weighted_ops_num", "sum"))
        )
        agg["ops_plus"] = np.where(agg["pa"] > 0, agg["weighted_ops_num"] / agg["pa"], 100.0)
        agg["lag"] = lag
        agg["season_weight"] = weight
        if lag == 0:
            agg["curr_ops_plus"] = agg["ops_plus"]
        frames.append(agg)

    all_yrs = pd.concat(frames, ignore_index=True)

    # Effective sample weight combines recency weight and playing-time volume
    all_yrs["eff_weight"] = all_yrs["season_weight"] * all_yrs["pa"]
    all_yrs["num"] = all_yrs["ops_plus"] * all_yrs["eff_weight"]

    grouped = (
        all_yrs.groupby("norm_name", as_index=False)
        .agg(
            total_eff_pa=("eff_weight", "sum"),
            total_num=("num", "sum"),
            pa_3yr=("pa", "sum"),
        )
    )
    raw_3yr_ops_plus = np.where(grouped["total_eff_pa"] > 0, grouped["total_num"] / grouped["total_eff_pa"], 100.0)

    # Bayesian shrinkage toward league average (100.0) using PA_PRIOR
    grouped["shrunk_3yr_ops_plus"] = (
        (raw_3yr_ops_plus * grouped["total_eff_pa"] + 100.0 * PA_PRIOR)
        / (grouped["total_eff_pa"] + PA_PRIOR)
    ).round(1)

    curr = all_yrs[all_yrs["lag"] == 0][["norm_name", "curr_ops_plus"]].drop_duplicates("norm_name")
    grouped = grouped.merge(curr, on="norm_name", how="left")
    grouped["curr_ops_plus"] = grouped["curr_ops_plus"].fillna(grouped["shrunk_3yr_ops_plus"]).round(1)
    return grouped[["norm_name", "curr_ops_plus", "shrunk_3yr_ops_plus", "pa_3yr"]]


def fetch_3yr_pitching_features(anchor_year: int = 2026) -> pd.DataFrame:
    """Pulls trailing 3 seasons of BRef pitching stats with ERA+, FIP+, and 50/30/20 weights."""
    frames = []
    for lag, weight in SEASON_WEIGHTS.items():
        yr = anchor_year - lag
        print(f"Fetching Baseball Reference pitching stats for {yr} (weight={weight:.2f})...")
        raw = pitching_stats_bref(yr)
        raw["norm_name"] = normalize_name(raw["Name"])
        raw["fip"], raw["true_ip"] = compute_fip(raw)

        if "ERA+" in raw.columns:
            raw["era_plus"] = get_numeric_col(raw, "ERA+", 100.0).clip(35, 250)
        else:
            era = get_numeric_col(raw, "ERA", 4.15)
            lg_era = era[(raw["true_ip"] >= 40) & (era > 0)].mean()
            if pd.isna(lg_era) or lg_era <= 0:
                lg_era = 4.15
            raw["era_plus"] = np.where(era > 0, (lg_era / era) * 100.0, 100.0).clip(35, 250)

        # League-average FIP for the season to convert FIP onto a 100-centered FIP+ scale
        lg_fip = raw.loc[raw["true_ip"] >= 40, "fip"].mean()
        if pd.isna(lg_fip) or lg_fip <= 0:
            lg_fip = 4.15
        raw["fip_plus"] = np.where(raw["fip"] > 0, (lg_fip / raw["fip"]) * 100.0, 100.0).clip(35, 250)

        # Blend 50% ERA+ and 50% defense-independent FIP+
        raw["pitch_plus"] = 0.50 * raw["era_plus"] + 0.50 * raw["fip_plus"]
        raw["num_pitch"] = raw["pitch_plus"] * raw["true_ip"]
        raw["num_era"] = raw["era_plus"] * raw["true_ip"]
        raw["num_fip"] = raw["fip"] * raw["true_ip"]

        agg = (
            raw.groupby("norm_name", as_index=False)
            .agg(
                true_ip=("true_ip", "sum"),
                num_pitch=("num_pitch", "sum"),
                num_era=("num_era", "sum"),
                num_fip=("num_fip", "sum"),
            )
        )
        agg["pitch_plus"] = np.where(agg["true_ip"] > 0, agg["num_pitch"] / agg["true_ip"], 100.0)
        agg["era_plus"] = np.where(agg["true_ip"] > 0, agg["num_era"] / agg["true_ip"], 100.0)
        agg["fip"] = np.where(agg["true_ip"] > 0, agg["num_fip"] / agg["true_ip"], lg_fip)
        agg["lag"] = lag
        agg["season_weight"] = weight
        frames.append(agg)

    all_yrs = pd.concat(frames, ignore_index=True)
    all_yrs["eff_ip"] = all_yrs["season_weight"] * all_yrs["true_ip"]
    all_yrs["num"] = all_yrs["pitch_plus"] * all_yrs["eff_ip"]

    grouped = (
        all_yrs.groupby("norm_name", as_index=False)
        .agg(
            total_eff_ip=("eff_ip", "sum"),
            total_num=("num", "sum"),
            ip_3yr=("true_ip", "sum"),
        )
    )
    grouped["raw_3yr_pitch_plus"] = np.where(grouped["total_eff_ip"] > 0, grouped["total_num"] / grouped["total_eff_ip"], 100.0)

    curr = all_yrs[all_yrs["lag"] == 0][["norm_name", "era_plus", "fip"]].drop_duplicates("norm_name")
    curr = curr.rename(columns={"era_plus": "curr_era_plus", "fip": "curr_fip"})
    grouped = grouped.merge(curr, on="norm_name", how="left")
    grouped["curr_era_plus"] = grouped["curr_era_plus"].fillna(grouped["raw_3yr_pitch_plus"]).round(1)
    grouped["curr_fip"] = grouped["curr_fip"].fillna(4.15).round(2)
    return grouped


def recalibrate_hof_score(df: pd.DataFrame) -> pd.Series:
    """
    Computes position-neutral, era-normalized, 3-year shrunk Performance Index.
    Centered at 0.0 for the All-Star / Tier-1 benchmark (~125 OPS+ / Pitch+).
    """
    scores = pd.Series(index=df.index, dtype=float)

    is_hitter = df["role"] == "field_player"
    pos_wt = df.loc[is_hitter, "primary_pos"].map(POS_DIFFICULTY).fillna(0.0)
    ops_p = get_numeric_col(df, "shrunk_3yr_ops_plus", 100.0).loc[is_hitter]
    scores.loc[is_hitter] = ((ops_p - 125.0) / 28.0) + (pos_wt * 0.45)

    # Derive pitch quality from 3-yr pitch_plus if present, else blend ERA+ and FIP-derived plus
    if "raw_3yr_pitch_plus" in df.columns:
        base_pitch = get_numeric_col(df, "raw_3yr_pitch_plus", 100.0)
    else:
        era_p = get_numeric_col(df, "era_plus", 100.0)
        fip_val = get_numeric_col(df, "fip", 4.15).replace(0, 4.15)
        fip_p = ((4.15 / fip_val) * 100.0).clip(35.0, 250.0)
        base_pitch = 0.50 * era_p + 0.50 * fip_p

    eff_ip = get_numeric_col(df, "total_eff_ip", 80.0)

    is_sp = df["role"] == "starter"
    sp_ip = eff_ip.loc[is_sp]
    sp_raw = base_pitch.loc[is_sp]
    sp_shrunk = (sp_raw * sp_ip + 100.0 * SP_IP_PRIOR) / (sp_ip + SP_IP_PRIOR)
    scores.loc[is_sp] = (sp_shrunk - 124.0) / 30.0

    is_rp = df["role"] == "reliever"
    rp_ip = eff_ip.loc[is_rp]
    rp_raw = base_pitch.loc[is_rp]
    rp_shrunk = (rp_raw * rp_ip + 100.0 * RP_IP_PRIOR) / (rp_ip + RP_IP_PRIOR)
    scores.loc[is_rp] = (rp_shrunk - 128.0) / 32.0

    return scores.round(3)
