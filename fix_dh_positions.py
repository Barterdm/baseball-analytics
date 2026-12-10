import os
import re
import requests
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
    if "OF" in tokens:
        return "OF"
    return None


def fetch_mlb_api_positions(years=(2026, 2025, 2024)) -> pd.DataFrame:
    """Fetch official primary field positions from the public MLB Stats API."""
    rows = []
    for yr in years:
        try:
            url = f"https://statsapi.mlb.com/api/v1/sports/1/players?season={yr}"
            resp = requests.get(url, timeout=15)
            resp.raise_for_status()
            people = resp.json().get("people", [])
            yr_wt = 1.0 if yr == years[0] else (0.75 if yr == years[1] else 0.5)
            for p in people:
                full_name = p.get("fullName")
                abbr = (p.get("primaryPosition") or {}).get("abbreviation", "").upper()
                if full_name and abbr in VALID_FIELD_POS:
                    rows.append({
                        "norm_name": normalize_name(pd.Series([full_name])).iloc[0],
                        "pos": abbr,
                        "g": 20.0,
                        "weighted_g": 20.0 * yr_wt,
                    })
            print(f"Fetched {len(people)} MLB Stats API player records for {yr}.")
        except Exception as exc:
            print(f"Warning: MLB Stats API fetch failed for {yr} ({exc})")

    if not rows:
        return pd.DataFrame(columns=["norm_name", "pos", "g", "weighted_g"])
    return pd.DataFrame(rows)


def build_primary_fielding_map(years=(2026, 2025, 2024)) -> pd.DataFrame:
    frames = []

    # 1. Try FanGraphs fielding logs (with multi-position token parsing)
    for yr in years:
        try:
            print(f"Fetching FanGraphs fielding logs for {yr}...")
            fg = fielding_stats(yr, qual=0)
            if fg is None or fg.empty:
                continue
            name_col = "Name" if "Name" in fg.columns else ("PlayerName" if "PlayerName" in fg.columns else None)
            pos_col = "Pos" if "Pos" in fg.columns else ("POS" if "POS" in fg.columns else None)
            g_col = "G" if "G" in fg.columns else ("GP" if "GP" in fg.columns else None)
            if not (name_col and pos_col and g_col):
                continue

            sub = pd.DataFrame({
                "norm_name": normalize_name(fg[name_col]),
                "pos": fg[pos_col].apply(extract_first_field_pos),
                "g": pd.to_numeric(fg[g_col], errors="coerce").fillna(0.0),
            })
            yr_wt = 1.0 if yr == years[0] else (0.75 if yr == years[1] else 0.5)
            sub["weighted_g"] = sub["g"] * yr_wt
            sub = sub[sub["pos"].isin(VALID_FIELD_POS) & (sub["g"] > 0)]
            frames.append(sub[["norm_name", "pos", "g", "weighted_g"]])
        except Exception as exc:
            print(f"Warning: fielding_stats({yr}) failed ({exc})")

    # 2. Always include official MLB Stats API positions as reliable coverage
    mlb_df = fetch_mlb_api_positions(years)
    if not mlb_df.empty:
        frames.append(mlb_df)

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

    # Check any existing 'pos' or 'positions' column in Neon as an extra fallback
    fallback = pd.Series(None, index=df.index, dtype="object")
    for col in ["pos", "positions", "all_positions"]:
        if col in df.columns:
            fallback = fallback.fillna(df[col].apply(extract_first_field_pos))

    df["best_pos"] = df["resolved_pos"].fillna(fallback)

    needs_fix = (
        (df["role"] == "field_player")
        & (df["primary_pos"].isin(["DH", "OF"]))
        & (df["best_pos"].notna())
        & (df["best_pos"] != "DH")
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
