import os
import unicodedata
from io import StringIO
import numpy as np
import pandas as pd
from bs4 import BeautifulSoup
from curl_cffi import requests as cffi_requests
from dotenv import load_dotenv
import pybaseball as pyb
from sklearn.covariance import EmpiricalCovariance
from sklearn.decomposition import PCA
from sklearn.preprocessing import RobustScaler
from sqlalchemy import create_engine, text

# Load Neon credentials from .env.local without printing secrets
load_dotenv(".env.local")
load_dotenv(".env")
pyb.cache.enable()

LAHMAN_BASE = "https://raw.githubusercontent.com/cbwinslow/baseballdatabank/master"


def normalize_name(name: str) -> str:
    """Normalize player names across sources (strip accents, suffixes, and punctuation)."""
    if not isinstance(name, str):
        return ""
    nfkd = unicodedata.normalize("NFKD", name)
    ascii_str = "".join(c for c in nfkd if not unicodedata.combining(c))
    for suffix in [" Jr.", " Sr.", " Jr", " Sr", " II", " III"]:
        ascii_str = ascii_str.replace(suffix, "")
    return ascii_str.replace(".", "").strip().lower()


def get_engine(unpooled: bool = False):
    """Build a SQLAlchemy engine for Neon (pooled for queries/writes, unpooled for DDL)."""
    env_var = "DATABASE_URL_UNPOOLED" if unpooled else "DATABASE_URL"
    raw_url = os.environ.get(env_var)
    if not raw_url:
        raise RuntimeError(f"Missing {env_var} in .env.local. Run 'neon deploy' first.")

    if raw_url.startswith("postgres://"):
        db_url = raw_url.replace("postgres://", "postgresql+psycopg2://", 1)
    elif raw_url.startswith("postgresql://"):
        db_url = raw_url.replace("postgresql://", "postgresql+psycopg2://", 1)
    else:
        db_url = raw_url

    if "channel_binding=" in db_url:
        base, query = db_url.split("?", 1)
        params = [p for p in query.split("&") if not p.startswith("channel_binding=")]
        db_url = f"{base}?{'&'.join(params)}" if params else base

    return create_engine(db_url, pool_pre_ping=True)


def init_schema(unpooled_engine):
    """Drop dependent view before replacing base table, and return DDL to recreate it."""
    ddl = """
    CREATE OR REPLACE VIEW underpaid_hof_trajectory AS
    WITH plus_avg AS (
        SELECT AVG(salary_usd) AS avg_plus_salary
        FROM active_player_scores
        WHERE rating = '+' AND salary_usd IS NOT NULL
    )
    SELECT
        p.player_name,
        p.team,
        p.age,
        p.role,
        p.hof_score,
        p.salary_usd,
        ROUND(a.avg_plus_salary::numeric, 0) AS plus_cohort_avg_salary,
        ROUND((a.avg_plus_salary - p.salary_usd)::numeric, 0) AS salary_surplus_usd
    FROM active_player_scores p
    CROSS JOIN plus_avg a
    WHERE p.rating = '+'
      AND p.salary_usd IS NOT NULL
      AND p.salary_usd < a.avg_plus_salary
    ORDER BY p.hof_score DESC;
    """
    with unpooled_engine.begin() as conn:
        conn.execute(text("DROP VIEW IF EXISTS underpaid_hof_trajectory;"))
    return ddl


def fetch_hof_baselines():
    """Fetch inducted Hall of Fame career stats and normalize to pace/rate metrics."""
    print("1. Fetching historical Hall of Fame baselines...")
    hof = pd.read_csv(f"{LAHMAN_BASE}/contrib/HallOfFame.csv")
    people = pd.read_csv(f"{LAHMAN_BASE}/core/People.csv")
    batting = pd.read_csv(f"{LAHMAN_BASE}/core/Batting.csv")
    pitching = pd.read_csv(f"{LAHMAN_BASE}/core/Pitching.csv")

    inducted = hof[(hof["inducted"] == "Y") & (hof["category"] == "Player")].merge(
        people[["playerID", "nameFirst", "nameLast"]], on="playerID", how="left"
    )
    inducted["full_name"] = inducted["nameFirst"] + " " + inducted["nameLast"]
    hof_ids = set(inducted["playerID"])

    # Batters (minimum 1500 career AB to exclude pitchers)
    bat = batting[batting["playerID"].isin(hof_ids)].groupby("playerID", as_index=False).agg(
        seasons=("yearID", "nunique"),
        G=("G", "sum"),
        AB=("AB", "sum"),
        R=("R", "sum"),
        H=("H", "sum"),
        HR=("HR", "sum"),
        RBI=("RBI", "sum"),
        SB=("SB", "sum"),
        BB=("BB", "sum"),
    )
    bat = bat[bat["AB"] >= 1500].merge(inducted[["playerID", "full_name", "yearID"]], on="playerID")
    bat["role"] = "batter"
    bat["hr_162"] = (bat["HR"] / bat["G"]) * 162
    bat["r_162"] = (bat["R"] / bat["G"]) * 162
    bat["rbi_162"] = (bat["RBI"] / bat["G"]) * 162
    bat["bb_162"] = (bat["BB"] / bat["G"]) * 162
    bat["sb_162"] = (bat["SB"] / bat["G"]) * 162
    bat["avg"] = bat["H"] / bat["AB"]
    bat["iso"] = (bat["HR"] * 3) / bat["AB"]

    # Pitchers (minimum 1500 IPouts = 500 career IP)
    pit = pitching[pitching["playerID"].isin(hof_ids)].groupby("playerID", as_index=False).agg(
        seasons=("yearID", "nunique"),
        IPouts=("IPouts", "sum"),
        H=("H", "sum"),
        ER=("ER", "sum"),
        HR=("HR", "sum"),
        BB=("BB", "sum"),
        SO=("SO", "sum"),
    )
    pit = pit[pit["IPouts"] >= 1500].merge(inducted[["playerID", "full_name", "yearID"]], on="playerID")
    ip = pit["IPouts"] / 3.0
    pit["role"] = "pitcher"
    pit["era"] = (pit["ER"] * 9) / ip
    pit["whip"] = (pit["BB"] + pit["H"]) / ip
    pit["k_9"] = (pit["SO"] * 9) / ip
    pit["bb_9"] = (pit["BB"] * 9) / ip
    pit["hr_9"] = (pit["HR"] * 9) / ip

    return bat, pit


def fetch_mlb_salaries(season: int = 2026) -> pd.DataFrame:
    """Fetch current MLB player salaries from ESPN with Spotrac Chrome-TLS fallback."""
    print(f"3. Fetching {season} MLB salaries...")
    rows = []

    # Primary: ESPN MLB Player Salaries (paginated HTML tables)
    for page in range(1, 30):
        url = f"https://www.espn.com/mlb/salaries/_/year/{season}/page/{page}"
        try:
            resp = cffi_requests.get(url, impersonate="chrome", timeout=15)
            if resp.status_code != 200:
                break
            tables = pd.read_html(StringIO(resp.text))
        except Exception:
            break

        if not tables or tables[0].empty:
            break

        df_page = tables[0]
        # Handle both integer-indexed and named columns
        name_col = "NAME" if "NAME" in df_page.columns else 1
        sal_col = "SALARY" if "SALARY" in df_page.columns else 3
        if name_col not in df_page.columns or sal_col not in df_page.columns:
            break

        df_page = df_page[df_page[name_col] != "NAME"]
        if df_page.empty:
            break

        for _, r in df_page.iterrows():
            raw_name = str(r[name_col]).split(",")[0].strip()
            clean_sal = str(r[sal_col]).replace("$", "").replace(",", "").strip()
            if clean_sal.isdigit():
                rows.append({"player_name": raw_name, "salary_usd": int(clean_sal)})

    # Fallback: Spotrac MLB Player Cap Rankings via Chrome TLS impersonation
    if not rows:
        print("   ESPN returned 0 rows; trying Spotrac fallback...")
        try:
            spotrac_url = f"https://www.spotrac.com/mlb/rankings/player/_/year/{season}/sort/cap_total"
            resp = cffi_requests.get(spotrac_url, impersonate="chrome", timeout=15)
            if resp.status_code == 200:
                soup = BeautifulSoup(resp.text, "lxml")
                for li in soup.select("ul.list-group li.list-group-item"):
                    name_el = li.select_one("a.link")
                    sal_el = li.select_one("span.medium")
                    if name_el and sal_el:
                        clean_sal = sal_el.get_text(strip=True).replace("$", "").replace(",", "")
                        if clean_sal.isdigit():
                            rows.append({
                                "player_name": name_el.get_text(strip=True),
                                "salary_usd": int(clean_sal),
                            })
        except Exception as exc:
            print(f"   Spotrac fallback error: {exc}")

    sal_df = pd.DataFrame(rows)
    if sal_df.empty:
        print("   Warning: 0 salary rows retrieved from upstream sources.")
        return pd.DataFrame(columns=["norm_name", "salary_usd"])

    sal_df["norm_name"] = sal_df["player_name"].apply(normalize_name)
    sal_df = sal_df[sal_df["norm_name"] != ""].drop_duplicates(subset=["norm_name"])
    print(f"   Retrieved {len(sal_df)} unique player salary records.")
    return sal_df[["norm_name", "salary_usd"]]


def apply_90pct_model(hof_df, act_df, cols, invert_cols):
    """Fit PCA + Mahalanobis baseline enclosing >=90% of HOFers and score active players."""
    Xh = hof_df[cols].copy()
    Xa = act_df[cols].copy()
    for c in invert_cols:
        Xh[c], Xa[c] = -Xh[c], -Xa[c]

    scaler = RobustScaler()
    Xh_s = scaler.fit_transform(Xh)
    Xa_s = scaler.transform(Xa)

    pca = PCA(n_components=0.90, random_state=42)
    Zh = pca.fit_transform(Xh_s)
    Za = pca.transform(Xa_s)

    cov = EmpiricalCovariance().fit(Zh)
    hof_dist = np.sqrt(cov.mahalanobis(Zh))
    radius_90 = np.percentile(hof_dist, 90)
    act_dist = np.sqrt(cov.mahalanobis(Za))

    hof_median = np.median(Xh_s, axis=0)
    act_perf = (Xa_s - hof_median).mean(axis=1)

    score = np.where(
        act_perf >= 0,
        act_perf + np.maximum(0, radius_90 - act_dist) * 0.25,
        (radius_90 - act_dist) * 0.5 + act_perf,
    )

    out = act_df[["player_key", "player_name", "team", "age", "role"]].copy()
    out["hof_score"] = np.round(score, 3)
    out["rating"] = np.where(out["hof_score"] >= 0, "+", "-")
    return out


def run_pipeline(season: int = 2026):
    engine = get_engine(unpooled=False)
    unpooled_engine = get_engine(unpooled=True)

    with engine.connect() as conn:
        db_ver = conn.execute(text("SELECT version();")).scalar()
        print("Connected to Neon:", db_ver.split(",")[0])

    hof_bat, hof_pit = fetch_hof_baselines()

    print(f"2. Fetching {season} active player stats (Baseball Reference)...")
    act_bat = pyb.batting_stats_bref(season)
    act_pit = pyb.pitching_stats_bref(season)

    act_bat = act_bat[pd.to_numeric(act_bat["PA"], errors="coerce") >= 50].copy()
    act_pit = act_pit[pd.to_numeric(act_pit["IP"], errors="coerce") >= 20].copy()
    salaries = fetch_mlb_salaries(season)

    for col in ["G", "AB", "H", "HR", "R", "RBI", "BB", "SB", "Age"]:
        act_bat[col] = pd.to_numeric(act_bat[col], errors="coerce")

    ab_df = pd.DataFrame({
        "player_key": act_bat["mlbID"].astype(str),
        "player_name": act_bat["Name"].str.replace(r"[*#]", "", regex=True).str.strip(),
        "team": act_bat["Tm"],
        "age": act_bat["Age"].fillna(0).astype(int),
        "role": "batter",
        "hr_162": (act_bat["HR"] / act_bat["G"].replace(0, np.nan)) * 162,
        "r_162": (act_bat["R"] / act_bat["G"].replace(0, np.nan)) * 162,
        "rbi_162": (act_bat["RBI"] / act_bat["G"].replace(0, np.nan)) * 162,
        "bb_162": (act_bat["BB"] / act_bat["G"].replace(0, np.nan)) * 162,
        "sb_162": (act_bat["SB"] / act_bat["G"].replace(0, np.nan)) * 162,
        "avg": act_bat["H"] / act_bat["AB"].replace(0, np.nan),
        "iso": (act_bat["HR"] * 3) / act_bat["AB"].replace(0, np.nan),
    }).dropna()

    for col in ["IP", "ERA", "WHIP", "SO", "BB", "HR", "Age"]:
        act_pit[col] = pd.to_numeric(act_pit[col], errors="coerce")

    ap_df = pd.DataFrame({
        "player_key": act_pit["mlbID"].astype(str),
        "player_name": act_pit["Name"].str.replace(r"[*#]", "", regex=True).str.strip(),
        "team": act_pit["Tm"],
        "age": act_pit["Age"].fillna(0).astype(int),
        "role": "pitcher",
        "era": act_pit["ERA"],
        "whip": act_pit["WHIP"],
        "k_9": (act_pit["SO"] * 9) / act_pit["IP"].replace(0, np.nan),
        "bb_9": (act_pit["BB"] * 9) / act_pit["IP"].replace(0, np.nan),
        "hr_9": (act_pit["HR"] * 9) / act_pit["IP"].replace(0, np.nan),
    }).dropna()

    bat_scored = apply_90pct_model(
        hof_bat, ab_df, ["hr_162", "r_162", "rbi_162", "bb_162", "sb_162", "avg", "iso"], []
    )
    pit_scored = apply_90pct_model(
        hof_pit, ap_df, ["era", "whip", "k_9", "bb_9", "hr_9"], ["era", "whip", "bb_9", "hr_9"]
    )

    final_df = pd.concat([bat_scored, pit_scored], ignore_index=True)
    final_df["norm_name"] = final_df["player_name"].apply(normalize_name)

    if not salaries.empty:
        final_df = final_df.merge(salaries, on="norm_name", how="left")
    else:
        final_df["salary_usd"] = np.nan

    final_df.drop(columns=["norm_name"], inplace=True)

    plus_count = int((final_df["rating"] == "+").sum())
    sal_matched = int(final_df["salary_usd"].notna().sum())
    print(f"   Scored {len(final_df)} players ('+' cohort: {plus_count} | Salaries matched: {sal_matched})")

    view_ddl = init_schema(unpooled_engine)

    print("4. Writing tables to Neon PostgreSQL...")
    hof_bat.to_sql("hof_career_batting", engine, if_exists="replace", index=False)
    hof_pit.to_sql("hof_career_pitching", engine, if_exists="replace", index=False)
    final_df.to_sql("active_player_scores", engine, if_exists="replace", index=False)

    with unpooled_engine.begin() as conn:
        conn.execute(text(view_ddl))

    underpaid = pd.read_sql("SELECT * FROM underpaid_hof_trajectory LIMIT 15;", engine)
    print("\nTop Underpaid '+' Trajectory Players:")
    print(underpaid.to_string(index=False))


if __name__ == "__main__":
    run_pipeline(season=2026)
