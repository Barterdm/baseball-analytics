import os
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from pybaseball import statcast_batter_exitvelo_barrels
from feature_engineering import normalize_name, POS_DIFFICULTY

load_dotenv(".env.local")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_CSV = os.path.join(BASE_DIR, "youth_statcast_breakouts_2026.csv")
ANCHOR_YEAR = 2026
MAX_YOUTH_AGE = 25
MIN_BBE = 40  # Statcast stabilizes quickly (~40-50 batted-ball events)


def get_engine():
    url = os.getenv("DATABASE_URL")
    if not url:
        raise RuntimeError("DATABASE_URL not found in environment or .env.local")
    if url.startswith("postgres://"):
        url = url.replace("postgres://", "postgresql://", 1)
    return create_engine(url, pool_pre_ping=True)


def build_statcast_youth_report():
    engine = get_engine()

    # 1. Ensure Statcast columns exist in Neon for young hitter tracking
    ddl = """
    ALTER TABLE active_player_scores
        ADD COLUMN IF NOT EXISTS barrel_pct DOUBLE PRECISION,
        ADD COLUMN IF NOT EXISTS hard_hit_pct DOUBLE PRECISION,
        ADD COLUMN IF NOT EXISTS statcast_contact_plus DOUBLE PRECISION;
    """
    with engine.begin() as conn:
        conn.execute(text(ddl))

    # 2. Fetch 2026 Baseball Savant Exit Velocity & Barrels leaderboard
    print(f"Fetching {ANCHOR_YEAR} Baseball Savant Barrel% & Hard-Hit% (minBBE={MIN_BBE})...")
    sc = statcast_batter_exitvelo_barrels(ANCHOR_YEAR, minBBE=MIN_BBE)

    # Handle Baseball Savant "Last, First" name formatting -> "First Last"
    if "last_name, first_name" in sc.columns:
        parts = sc["last_name, first_name"].astype(str).str.split(",", n=1, expand=True)
        sc["clean_name"] = (parts[1].fillna("") + " " + parts[0].fillna("")).str.strip()
    elif "player_name" in sc.columns:
        sc["clean_name"] = sc["player_name"].astype(str)
    else:
        raise KeyError(f"Unexpected Statcast name columns: {list(sc.columns)}")

    sc["norm_name"] = normalize_name(sc["clean_name"])
    sc["barrel_pct"] = pd.to_numeric(sc["brl_percent"], errors="coerce")
    sc["hard_hit_pct"] = pd.to_numeric(sc["ev95percent"], errors="coerce")
    sc["bbe"] = pd.to_numeric(sc["attempts"], errors="coerce").fillna(0)

    # Standardize Barrel% (65% weight) and Hard-Hit% (35% weight) onto a 100-centered scale
    brl_mean, brl_std = sc["barrel_pct"].mean(), sc["barrel_pct"].std(ddof=0)
    hh_mean, hh_std = sc["hard_hit_pct"].mean(), sc["hard_hit_pct"].std(ddof=0)

    z_brl = (sc["barrel_pct"] - brl_mean) / (brl_std if brl_std > 0 else 1.0)
    z_hh = (sc["hard_hit_pct"] - hh_mean) / (hh_std if hh_std > 0 else 1.0)
    sc["statcast_contact_plus"] = (100.0 + 15.0 * (0.65 * z_brl + 0.35 * z_hh)).round(1)

    sc_clean = sc[["norm_name", "bbe", "barrel_pct", "hard_hit_pct", "statcast_contact_plus"]].drop_duplicates("norm_name")

    # 3. Merge with Neon active_player_scores
    df = pd.read_sql("SELECT * FROM active_player_scores;", engine)
    df["norm_name"] = normalize_name(df["player_name"])
    drop_cols = [c for c in ["barrel_pct", "hard_hit_pct", "statcast_contact_plus"] if c in df.columns]
    df = df.drop(columns=drop_cols).merge(sc_clean, on="norm_name", how="left")

    # Save Statcast columns back to Neon
    update_sql = text("""
        UPDATE active_player_scores
        SET barrel_pct = :barrel_pct,
            hard_hit_pct = :hard_hit_pct,
            statcast_contact_plus = :statcast_contact_plus
        WHERE player_name = :player_name
          AND role = :role;
    """)
    payload = (
        df[df["statcast_contact_plus"].notna()][
            ["player_name", "role", "barrel_pct", "hard_hit_pct", "statcast_contact_plus"]
        ]
        .to_dict(orient="records")
    )
    if payload:
        with engine.begin() as conn:
            conn.execute(update_sql, payload)
        print(f"Updated {len(payload)} hitters with 2026 Statcast Barrel% & Hard-Hit% in Neon.")

    # 4. Evaluate young hitters (Age <= 25, including pre-arb) using Statcast-informed prior
    youth = df[
        (df["role"] == "field_player")
        & (df["age"] <= MAX_YOUTH_AGE)
        & (df["statcast_contact_plus"].notna())
    ].copy()

    pos_wt = youth["primary_pos"].map(POS_DIFFICULTY).fillna(0.0)
    ops_col = next(
        (c for c in ["shrunk_3yr_ops_plus", "shrunk_ops_plus", "ops_plus_3yr", "ops_plus"] if c in youth.columns),
        None,
    )
    ops_3yr = youth[ops_col].fillna(100.0) if ops_col else pd.Series(100.0, index=youth.index)
    sc_plus = youth["statcast_contact_plus"]

    # Blend 55% Statcast Contact Quality + 45% 3-Yr Shrunk OPS+ for young hitters
    youth["youth_blended_ops_plus"] = (0.55 * sc_plus + 0.45 * ops_3yr).round(1)
    youth["youth_perf_index"] = (((youth["youth_blended_ops_plus"] - 125.0) / 28.0) + (pos_wt * 0.45)).round(3)
    youth["perf_gain_vs_box"] = (youth["youth_perf_index"] - youth["hof_score"]).round(3)
    youth["salary_100k"] = (youth["salary_usd"].fillna(780000) / 1000000.0).round(1)

    youth = youth.sort_values("youth_perf_index", ascending=False)
    youth.to_csv(OUT_CSV, index=False)

    cols = [
        "player_name", "team", "primary_pos", "age", "salary_100k",
        "bbe", "barrel_pct", "hard_hit_pct", "statcast_contact_plus",
        *[c for c in ["shrunk_3yr_ops_plus", "ops_plus"] if c in youth.columns], "youth_perf_index", "perf_gain_vs_box"
    ]
    print(f"\nTop 15 Young Hitters (Age <= {MAX_YOUTH_AGE}) Ranked by Barrel% & Hard-Hit% Informed Performance Index:")
    print(youth[cols].head(15).to_string(index=False))


if __name__ == "__main__":
    build_statcast_youth_report()
