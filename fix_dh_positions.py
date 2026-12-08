import os
import re
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from pybaseball import fielding_stats
from feature_engineering import normalize_name, recalibrate_hof_score

load_dotenv(".env.local")

VALID_FIELD_POS = {"C", "1B", "2B", "3B", "SS", "LF", "CF", "RF"}
MIN_DEFENSIVE_GAMES = 5


def get_engine():
    url = os.getenv("DATABASE_URL")
    if not url:
        raise RuntimeError("DATABASE_URL not found in environment or .env.local")
    if url.startswith("postgres://"):
        url = url.replace("postgres://", "postgresql://", 1)
    return create_engine(url, pool_pre_ping=True)


def extract_first_field_pos(raw_val) -> str | None:
    if pd.isna(raw_val):
        return None
    tokens = re.split(r"[/,\-\s]+", str(raw_val).strip().upper())
    for tok in tokens:
        if tok in VALID_FIELD_POS:
            return tok
    return None


def build_primary_fielding_map(years=(2026, 2025, 2024)) -> pd.DataFrame:
    frames = []
    for yr in years:
        try:
            print(f"Fetching FanGraphs fielding logs for {yr}...")
            fg = fielding_stats(yr, qual=1)
            if fg is None or fg.empty:
                continue
            name_col = "Name" if "Name" in fg.columns else ("PlayerName" if "PlayerName" in fg.columns else None)
            pos_col = "Pos" if "Pos" in fg.columns else ("POS" if "POS" in fg.columns else None)
            g_col = "G" if "G" in fg.columns else ("GP" if "GP" in fg.columns else None)
            if not (name_col and pos_col and g_col):
                print(f"Skipping {yr}: missing expected columns {list(fg.columns)}")
                continue

            sub = pd.DataFrame({
                "norm_name": normalize_name(fg[name_col]),
                "pos": fg[pos_col].astype(str).str.strip().str.upper(),
                "g": pd.to_numeric(fg[g_col], errors="coerce").fillna(0.0),
            })
            # Recency weight across years: most recent year has highest weight
            yr_wt = 1.0 if yr == years[0] else (0.75 if yr == years[1] else 0.5)
            sub["weighted_g"] = sub["g"] * yr_wt
            sub = sub[sub["pos"].isin(VALID_FIELD_POS) & (sub["g"] > 0)]
            frames.append(sub[["norm_name", "pos", "g", "weighted_g"]])
        except Exception as exc:
            print(f"Warning: fielding_stats({yr}) failed ({exc})")

    if not frames:
        return pd.DataFrame(columns=["norm_name", "resolved_pos", "def_games"])

    all_fld = pd.concat(frames, ignore_index=True)
    agg = all_fld.groupby(["norm_name", "pos"], as_index=False).agg(
        def_games=("g", "sum"),
        score_g=("weighted_g", "sum"),
    )
    agg = agg[agg["def_games"] >= MIN_DEFENSIVE_GAMES].sort_values(
        ["norm_name", "score_g", "def_games"], ascending=[True, False, False]
    )
    return agg.drop_duplicates(subset=["norm_name"], keep="first")[["norm_name", "pos", "def_games"]].rename(
        columns={"pos": "resolved_pos"}
    )


def fix_misclassified_dh():
    engine = get_engine()
    primary_map = build_primary_fielding_map((2026, 2025, 2024))

    df = pd.read_sql("SELECT * FROM active_player_scores;", engine)
    df["norm_name"] = normalize_name(df["player_name"])
    df = df.merge(primary_map, on="norm_name", how="left")

    # Also check if an existing 'pos' column holds a specific defensive position when primary_pos is DH/OF
    if "pos" in df.columns:
        df["fallback_pos"] = df["pos"].apply(extract_first_field_pos)
    else:
        df["fallback_pos"] = None

    df["best_pos"] = df["resolved_pos"].fillna(df["fallback_pos"])

    needs_fix = (
        (df["role"] == "field_player")
        & (df["primary_pos"].isin(["DH", "OF"]))
        & (df["best_pos"].notna())
    )

    fixed_preview = df.loc[
        needs_fix, ["player_name", "team", "age", "primary_pos", "best_pos", "def_games"]
    ].copy()
    print(f"\nFound {len(fixed_preview)} players misclassified as DH/OF with verified field positions:")
    if not fixed_preview.empty:
        print(fixed_preview.sort_values("age").head(30).to_string(index=False))

    df.loc[needs_fix, "primary_pos"] = df.loc[needs_fix, "best_pos"]

    # Recalculate Performance Index (hof_score) & rating with updated positional weights
    new_scores = recalibrate_hof_score(df)
    ops_col = next(
        (c for c in ["shrunk_3yr_ops_plus", "shrunk_ops_plus", "ops_plus_3yr", "ops_plus"] if c in df.columns),
        None,
    )
    ops_mask = df[ops_col].notna() if ops_col else pd.Series(False, index=df.index)
    era_mask = df["era_plus"].notna() if "era_plus" in df.columns else pd.Series(False, index=df.index)
    has_3yr = ops_mask | era_mask
    df["hof_score"] = new_scores.where(has_3yr, df["hof_score"])
    df["rating"] = df["hof_score"].apply(lambda x: "+" if pd.notna(x) and x >= 0 else "-")

    update_sql = text("""
        UPDATE active_player_scores
        SET primary_pos = :primary_pos,
            hof_score = :hof_score,
            rating = :rating
        WHERE player_name = :player_name
          AND role = :role;
    """)

    field_df = df[df["role"] == "field_player"][["player_name", "role", "primary_pos", "hof_score", "rating"]]
    payload = field_df.where(pd.notna(field_df), None).to_dict(orient="records")

    with engine.begin() as conn:
        conn.execute(update_sql, payload)

    print(f"\nUpdated {len(payload)} field players in Neon with verified defensive positions and recalculated scores.")


if __name__ == "__main__":
    fix_misclassified_dh()
