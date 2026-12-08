import os
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from feature_engineering import (
    normalize_name,
    fetch_3yr_batting_features,
    fetch_3yr_pitching_features,
    recalibrate_hof_score,
)

load_dotenv(".env.local")
ANCHOR_YEAR = 2026


def get_engine():
    url = os.getenv("DATABASE_URL")
    if not url:
        raise RuntimeError("DATABASE_URL not found in environment or .env.local")
    if url.startswith("postgres://"):
        url = url.replace("postgres://", "postgresql://", 1)
    return create_engine(url, pool_pre_ping=True)


def run_migration_and_update():
    engine = get_engine()

    # 1. Add Step 1 & Step 2 columns to Neon table if not already present
    ddl = """
    ALTER TABLE active_player_scores
        ADD COLUMN IF NOT EXISTS raw_hof_score_v1 DOUBLE PRECISION,
        ADD COLUMN IF NOT EXISTS ops_plus DOUBLE PRECISION,
        ADD COLUMN IF NOT EXISTS shrunk_3yr_ops_plus DOUBLE PRECISION,
        ADD COLUMN IF NOT EXISTS era_plus DOUBLE PRECISION,
        ADD COLUMN IF NOT EXISTS fip DOUBLE PRECISION;
    """
    with engine.begin() as conn:
        conn.execute(text(ddl))
        # Preserve original v1 score once for audit comparison
        conn.execute(text("""
            UPDATE active_player_scores
            SET raw_hof_score_v1 = hof_score
            WHERE raw_hof_score_v1 IS NULL;
        """))

    df = pd.read_sql("SELECT * FROM active_player_scores;", engine)
    df["norm_name"] = normalize_name(df["player_name"])

    bat_3yr = fetch_3yr_batting_features(ANCHOR_YEAR)
    pit_3yr = fetch_3yr_pitching_features(ANCHOR_YEAR)

    # Drop old versions of new columns before clean merge
    drop_cols = [c for c in ["ops_plus", "shrunk_3yr_ops_plus", "era_plus", "fip"] if c in df.columns]
    df = df.drop(columns=drop_cols)

    df = df.merge(bat_3yr, on="norm_name", how="left")
    df = df.merge(pit_3yr, on="norm_name", how="left")

    df["ops_plus"] = df["curr_ops_plus"]
    df["era_plus"] = df["curr_era_plus"]
    df["fip"] = df["curr_fip"]

    # Compute new park-normalized, 3-year shrunk HOF score
    new_scores = recalibrate_hof_score(df)
    # Fall back to v1 score only if a player had zero 3-year BRef match
    has_match = df["shrunk_3yr_ops_plus"].notna() | df["raw_3yr_pitch_plus"].notna()
    df["hof_score"] = new_scores.where(has_match, df["raw_hof_score_v1"])
    df["rating"] = df["hof_score"].apply(lambda x: "+" if pd.notna(x) and x >= 0 else "-")

    # Push updated metrics back to Neon
    update_sql = text("""
        UPDATE active_player_scores
        SET ops_plus = :ops_plus,
            shrunk_3yr_ops_plus = :shrunk_3yr_ops_plus,
            era_plus = :era_plus,
            fip = :fip,
            hof_score = :hof_score,
            rating = :rating
        WHERE player_name = :player_name
          AND role = :role;
    """)

    payload = df[[
        "player_name", "role", "ops_plus", "shrunk_3yr_ops_plus",
        "era_plus", "fip", "hof_score", "rating"
    ]].where(pd.notna(df), None).to_dict(orient="records")

    with engine.begin() as conn:
        conn.execute(update_sql, payload)

    print(f"Updated {len(payload)} players in active_player_scores with park-adjusted 3-year shrunk ratings.")
    print("\nTop 12 Players by Park-Adjusted 3-Year Shrunk HOF Score:")
    preview = df.sort_values("hof_score", ascending=False).head(12)[
        ["player_name", "team", "primary_pos", "age", "ops_plus", "shrunk_3yr_ops_plus", "era_plus", "fip", "raw_hof_score_v1", "hof_score"]
    ]
    print(preview.to_string(index=False))


if __name__ == "__main__":
    run_migration_and_update()
