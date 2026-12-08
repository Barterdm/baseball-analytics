import os
import re
import unicodedata
from io import StringIO
import numpy as np
import pandas as pd
from bs4 import BeautifulSoup
from curl_cffi import requests as cffi_requests
from dotenv import load_dotenv
import pybaseball as pyb
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sqlalchemy import create_engine, text

# Load Neon credentials from .env.local without printing secrets
load_dotenv(".env.local")
load_dotenv(".env")
pyb.cache.enable()

LAHMAN_BASE = "https://raw.githubusercontent.com/cbwinslow/baseballdatabank/master"
CY_YOUNG_BOOST = 1.40
PRE_ARB_MAX_SALARY = 850_000  # 2026 MLB minimum is $780,000; renewals cluster <= $850K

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
STARTER_FEATURES = [
    "era_vs_decade", "whip_vs_decade", "k9_vs_decade",
    "k_bb_ratio", "HR_9", "ip_per_g", "cy_young_per_10yr",
]
RELIEVER_FEATURES = [
    "era_vs_decade", "whip_vs_decade", "k9_vs_decade",
    "k_bb_ratio", "HR_9", "sv_per_162", "cy_young_per_10yr",
]

# Active MLB Cy Young Award winners through the 2026 season (norm_name -> career count)
ACTIVE_CY_YOUNGS = {
    "jacob degrom": 2,
    "blake snell": 2,
    "tarik skubal": 2,
    "max scherzer": 3,
    "justin verlander": 3,
    "clayton kershaw": 3,
    "gerrit cole": 1,
    "sandy alcantara": 1,
    "corbin burnes": 1,
    "shane bieber": 1,
    "robbie ray": 1,
    "chris sale": 1,
    "paul skenes": 1,
    "cam schlittler": 1,
    "jacob misiorowski": 1,
}

# Official 2026 Rawlings Gold Glove Award winners (norm_name -> 1 for 2026 season pace)
ACTIVE_2026_GOLD_GLOVES = {
    "dillon dingler", "christian walker", "cole young", "caleb durbin", "taylor walls",
    "cody bellinger", "ceddanne rafaela", "wilyer abreu", "ezequiel duran",
    "gabriel moreno", "matt olson", "brice turang", "alex bregman", "geraldo perdomo",
    "jackson chourio", "pete crow-armstrong", "corbin carroll", "mauricio dubon",
}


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
    if unpooled and not os.getenv("DATABASE_URL_UNPOOLED") and os.getenv("DATABASE_URL"):
        os.environ["DATABASE_URL_UNPOOLED"] = os.getenv("DATABASE_URL").replace("-pooler.", ".")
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

    if db_url.startswith("postgres://"):
        db_url = db_url.replace("postgres://", "postgresql://", 1)
    return create_engine(db_url, pool_pre_ping=True)


def fetch_prior_career_games() -> tuple[dict, dict]:
    people = pd.read_csv(f"{LAHMAN_BASE}/core/People.csv")[["playerID", "nameFirst", "nameLast"]]
    people["norm_name"] = (people["nameFirst"].fillna("") + " " + people["nameLast"].fillna("")).apply(normalize_name)
    people = people[people["norm_name"] != ""].drop_duplicates(subset=["playerID"])
    bat_g = pd.read_csv(f"{LAHMAN_BASE}/core/Batting.csv").groupby("playerID", as_index=False)["G"].sum().merge(people[["playerID", "norm_name"]], on="playerID").groupby("norm_name")["G"].max().to_dict()
    pit_g = pd.read_csv(f"{LAHMAN_BASE}/core/Pitching.csv").groupby("playerID", as_index=False)["G"].sum().merge(people[["playerID", "norm_name"]], on="playerID").groupby("norm_name")["G"].max().to_dict()
    return bat_g, pit_g

def init_schema(unpooled_engine):
    """Drop dependent view before replacing base table, and return tier-aware DDL."""
    ddl = f"""
    CREATE OR REPLACE VIEW underpaid_hof_trajectory AS
    WITH market_cohort_median AS (
        SELECT
            role,
            PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY salary_usd) AS median_market_plus_salary
        FROM active_player_scores
        WHERE rating = '+'
          AND salary_usd IS NOT NULL
          AND salary_usd > {PRE_ARB_MAX_SALARY}
        GROUP BY role
    )
    SELECT
        p.player_name,
        p.team,
        p.age,
        p.role,
        p.primary_pos,
        CASE
            WHEN p.salary_usd <= {PRE_ARB_MAX_SALARY} THEN 'pre_arb'
            ELSE 'arb_or_fa'
        END AS contract_tier,
        p.offense_score,
        p.defense_score,
        p.hof_score,
        ROUND((p.salary_usd / 1000.0)::numeric, 0)::int AS salary_k,
        ROUND((c.median_market_plus_salary / 1000.0)::numeric, 0)::int AS cohort_plus_median_salary_k,
        ROUND(((c.median_market_plus_salary - p.salary_usd) / 1000.0)::numeric, 0)::int AS salary_surplus_k
    FROM active_player_scores p
    JOIN market_cohort_median c ON p.role = c.role
    WHERE p.rating = '+'
      AND p.salary_usd IS NOT NULL
      AND p.salary_usd < c.median_market_plus_salary
    ORDER BY
        CASE WHEN p.salary_usd <= {PRE_ARB_MAX_SALARY} THEN 1 ELSE 0 END ASC,
        p.hof_score DESC;
    """
    with unpooled_engine.begin() as conn:
        conn.execute(text("DROP VIEW IF EXISTS underpaid_hof_trajectory;"))
    return ddl


def fit_field_player_model():
    """Fit the 95% HOF field-player model (Offense + Decade-Adjusted Primary Defense)."""
    print("1a. Fitting 95% HOF Field-Player formula...")
    hof = pd.read_csv(f"{LAHMAN_BASE}/contrib/HallOfFame.csv")
    people = pd.read_csv(f"{LAHMAN_BASE}/core/People.csv")
    batting = pd.read_csv(f"{LAHMAN_BASE}/core/Batting.csv")
    fielding = pd.read_csv(f"{LAHMAN_BASE}/core/Fielding.csv")
    awards = pd.read_csv(f"{LAHMAN_BASE}/contrib/AwardsPlayers.csv")

    pos_counts = fielding.groupby(["playerID", "POS"], as_index=False)["G"].sum()
    primary_pos = pos_counts.sort_values("G", ascending=False).drop_duplicates("playerID")
    primary_pos = primary_pos[primary_pos["POS"] != "P"].copy()
    field_players = set(primary_pos["playerID"])

    primary_fielding = fielding.merge(primary_pos[["playerID", "POS"]], on=["playerID", "POS"])
    def_agg = primary_fielding.groupby("playerID", as_index=False).agg(
        primary_def_G=("G", "sum"),
        primary_InnOuts=("InnOuts", "sum"),
        primary_PO=("PO", "sum"),
        primary_A=("A", "sum"),
        primary_E=("E", "sum"),
    )

    gg = (
        awards[awards["awardID"] == "Gold Glove"]
        .groupby("playerID", as_index=False)
        .size()
        .rename(columns={"size": "gold_gloves"})
    )
    inducted_ids = set(hof[(hof["inducted"] == "Y") & (hof["category"] == "Player")]["playerID"])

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
    career["is_hof"] = career["playerID"].isin(inducted_ids).astype(int)
    career["decade"] = (career["last_year"] // 10) * 10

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
    career["rf9_above_pos"] = career["rf_9"] - career.groupby(["POS", "decade"])["rf_9"].transform("mean")
    career["fld_pct_above_pos"] = career["fld_pct"] - career.groupby(["POS", "decade"])["fld_pct"].transform("mean")
    career["pos_value"] = career["POS"].map(POS_DIFFICULTY).fillna(0.3)
    career["gg_per_162"] = (career["gold_gloves"] / np.maximum(career["primary_def_G"].fillna(career["G"]), 1.0)) * 162

    all_features = OFFENSE_FEATURES + DEFENSE_FEATURES
    career = career.dropna(subset=all_features).reset_index(drop=True)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(career[all_features].values)
    clf = LogisticRegression(C=1.0, class_weight="balanced", random_state=42)
    clf.fit(X_scaled, career["is_hof"].values)

    n_off = len(OFFENSE_FEATURES)
    off_coefs = clf.coef_[0][:n_off]
    def_coefs = clf.coef_[0][n_off:]
    raw_combined = (X_scaled[:, :n_off] @ off_coefs) + (X_scaled[:, n_off:] @ def_coefs)
    cutoff_95 = np.percentile(raw_combined[career["is_hof"] == 1], 5)

    return {
        "scaler": scaler,
        "off_coefs": off_coefs,
        "def_coefs": def_coefs,
        "cutoff_95": cutoff_95,
    }


def fit_pitcher_models():
    """Fit separate 95% HOF formulas for Starting Pitchers vs. Relief Pitchers."""
    print("1b. Fitting 95% HOF Starter & Reliever formulas...")
    hof = pd.read_csv(f"{LAHMAN_BASE}/contrib/HallOfFame.csv")
    pitching = pd.read_csv(f"{LAHMAN_BASE}/core/Pitching.csv")
    awards = pd.read_csv(f"{LAHMAN_BASE}/contrib/AwardsPlayers.csv")

    inducted_ids = set(hof[(hof["inducted"] == "Y") & (hof["category"] == "Player")]["playerID"])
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

    career = career.merge(cy, on="playerID", how="left")
    career["cy_youngs"] = career["cy_youngs"].fillna(0)
    career["is_hof"] = career["playerID"].isin(inducted_ids).astype(int)
    career["decade"] = (career["last_year"] // 10) * 10

    ip = career["IP"]
    career["ERA"] = (career["ER"] * 9.0) / ip
    career["WHIP"] = (career["BB"] + career["H"]) / ip
    career["K_9"] = (career["SO"] * 9.0) / ip
    career["HR_9"] = (career["HR"] * 9.0) / ip
    career["k_bb_ratio"] = career["SO"] / np.maximum(career["BB"], 1.0)
    career["ip_per_g"] = ip / career["G"].replace(0, np.nan)
    career["sv_per_162"] = (career["SV"] / career["G"].replace(0, np.nan)) * 162.0
    career["cy_young_per_10yr"] = (career["cy_youngs"] / np.maximum(career["seasons"], 1.0)) * 10.0

    career["era_vs_decade"] = career.groupby(["pitcher_role", "decade"])["ERA"].transform("mean") - career["ERA"]
    career["whip_vs_decade"] = career.groupby(["pitcher_role", "decade"])["WHIP"].transform("mean") - career["WHIP"]
    career["k9_vs_decade"] = career["K_9"] - career.groupby(["pitcher_role", "decade"])["K_9"].transform("mean")

    models = {}
    for role_name, feat_list in [("starter", STARTER_FEATURES), ("reliever", RELIEVER_FEATURES)]:
        sub = career[career["pitcher_role"] == role_name].dropna(subset=feat_list).copy()
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(sub[feat_list].values)
        y = sub["is_hof"].values

        clf = LogisticRegression(C=1.0, class_weight="balanced", random_state=42)
        clf.fit(X_scaled, y)

        coefs = clf.coef_[0].copy()
        if "cy_young_per_10yr" in feat_list:
            coefs[feat_list.index("cy_young_per_10yr")] *= CY_YOUNG_BOOST

        raw_scores = X_scaled @ coefs + clf.intercept_[0]
        cutoff_95 = np.percentile(raw_scores[y == 1], 5)
        models[role_name] = {
            "features": feat_list,
            "scaler": scaler,
            "coefs": coefs,
            "intercept": clf.intercept_[0],
            "cutoff_95": cutoff_95,
        }
    return models


POS_NUM_MAP = {
    "1": "P", "2": "C", "3": "1B", "4": "2B", "5": "3B",
    "6": "SS", "7": "LF", "8": "CF", "9": "RF", "D": "DH",
}


def parse_bref_pos(raw_pos) -> str:
    """Extract primary position from Baseball Reference Pos summary strings like *6/4H, H/8, or 789."""
    if pd.isna(raw_pos):
        return ""
    # Scan every digit/position token in order (skipping pinch-hit H / pinch-run R markers)
    cleaned = re.sub(r"[*#]", "", str(raw_pos)).upper()
    for ch in cleaned:
        if ch in POS_NUM_MAP and ch != "1":
            return POS_NUM_MAP[ch]
    for token in re.split(r"[^A-Z0-9]+", cleaned):
        if token in POS_DIFFICULTY and token != "P":
            return token
    return ""


def fetch_career_primary_positions() -> dict:
    """Return norm_name -> career primary POS from Chadwick Fielding.csv."""
    people = pd.read_csv(f"{LAHMAN_BASE}/core/People.csv")[["playerID", "nameFirst", "nameLast"]]
    people["norm_name"] = (people["nameFirst"].fillna("") + " " + people["nameLast"].fillna("")).apply(normalize_name)
    people = people[people["norm_name"] != ""].drop_duplicates(subset=["playerID"])

    fielding = pd.read_csv(f"{LAHMAN_BASE}/core/Fielding.csv")[["playerID", "POS", "G"]]
    fielding = fielding[fielding["POS"] != "P"]
    top_pos = (
        fielding.groupby(["playerID", "POS"], as_index=False)["G"].sum()
        .sort_values("G", ascending=False)
        .drop_duplicates("playerID")
        .merge(people[["playerID", "norm_name"]], on="playerID", how="inner")
    )
    return dict(zip(top_pos["norm_name"], top_pos["POS"]))


def fetch_active_fielding_bref(season: int = 2026) -> pd.DataFrame:
    """Fetch active season standard fielding stats from Baseball Reference for primary POS, RF/9, and FLD%."""
    url = f"https://www.baseball-reference.com/leagues/majors/{season}-standard-fielding.shtml"
    try:
        resp = cffi_requests.get(url, impersonate="chrome", timeout=20)
        if resp.status_code != 200:
            return pd.DataFrame()
        cleaned_html = resp.text.replace("<!--", "").replace("-->", "")
        tables = pd.read_html(StringIO(cleaned_html))
        target = None
        for t in tables:
            if isinstance(t.columns, pd.MultiIndex):
                t.columns = [c[-1] for c in t.columns]
            if "Name" in t.columns and "Pos" in t.columns and "Inn" in t.columns:
                target = t
                break
        if target is None:
            return pd.DataFrame()

        df = target[target["Name"] != "Name"].copy()
        df["player_name"] = df["Name"].str.replace(r"[*#]", "", regex=True).str.strip()
        df["norm_name"] = df["player_name"].apply(normalize_name)
        df["Inn"] = pd.to_numeric(df["Inn"], errors="coerce").fillna(0)
        df["PO"] = pd.to_numeric(df["PO"], errors="coerce").fillna(0)
        df["A"] = pd.to_numeric(df["A"], errors="coerce").fillna(0)
        df["E"] = pd.to_numeric(df["E"], errors="coerce").fillna(0)

        pos_num_map = {
            "1": "P", "2": "C", "3": "1B", "4": "2B", "5": "3B",
            "6": "SS", "7": "LF", "8": "CF", "9": "RF", "D": "DH",
        }

        def extract_pos(raw_pos):
            s = re.sub(r"[^0-9A-Za-z]", "", str(raw_pos))
            if not s:
                return "OF"
            first = s[0].upper()
            return pos_num_map.get(first, s[:2].upper())

        df["POS"] = df["Pos"].apply(extract_pos)
        df = df[df["POS"] != "P"].copy()

        df = df.sort_values("Inn", ascending=False).drop_duplicates(subset=["norm_name"])
        chances = df["PO"] + df["A"] + df["E"]
        df["rf_9"] = np.where(df["Inn"] > 0, ((df["PO"] + df["A"]) * 9.0) / df["Inn"], np.nan)
        df["fld_pct"] = np.where(chances > 0, (df["PO"] + df["A"]) / chances, 0.980)
        df["rf9_above_pos"] = df["rf_9"] - df.groupby("POS")["rf_9"].transform("mean")
        df["fld_pct_above_pos"] = df["fld_pct"] - df.groupby("POS")["fld_pct"].transform("mean")
        df["pos_value"] = df["POS"].map(POS_DIFFICULTY).fillna(0.3)

        return df[["norm_name", "POS", "pos_value", "rf9_above_pos", "fld_pct_above_pos"]].fillna(0.0)
    except Exception as exc:
        print(f"   Warning: active fielding scrape fallback ({exc}); defaulting neutral defense.")
        return pd.DataFrame()


def fetch_mlb_salaries(season: int = 2026) -> pd.DataFrame:
    """Fetch current MLB player salaries from ESPN with Spotrac Chrome-TLS fallback."""
    print(f"3. Fetching {season} MLB salaries...")
    rows = []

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
        return pd.DataFrame(columns=["norm_name", "salary_usd"])

    sal_df["norm_name"] = sal_df["player_name"].apply(normalize_name)
    sal_df = sal_df[sal_df["norm_name"] != ""].drop_duplicates(subset=["norm_name"])
    print(f"   Retrieved {len(sal_df)} unique player salary records.")
    return sal_df[["norm_name", "salary_usd"]]


def run_pipeline(season: int = 2026):
    engine = get_engine(unpooled=False)
    unpooled_engine = get_engine(unpooled=True)

    with engine.connect() as conn:
        db_ver = conn.execute(text("SELECT version();")).scalar()
        print("Connected to Neon:", db_ver.split(",")[0])

    # 1. Fit the three 95% HOF mathematical formulas
    field_model = fit_field_player_model()
    pitcher_models = fit_pitcher_models()

    # 2. Fetch active 2026 batting, fielding, pitching, and salaries
    print(f"2. Fetching {season} active player stats (Baseball Reference)...")
    act_bat = pyb.batting_stats_bref(season)
    act_pit = pyb.pitching_stats_bref(season)
    act_fld = fetch_active_fielding_bref(season)
    salaries = fetch_mlb_salaries(season)

    # --- SCORE ACTIVE FIELD PLAYERS ---
    act_bat = act_bat[pd.to_numeric(act_bat["PA"], errors="coerce") >= 100].copy()
    for col in ["G", "AB", "H", "2B", "3B", "HR", "R", "RBI", "BB", "SB", "HBP", "SF", "Age"]:
        act_bat[col] = pd.to_numeric(act_bat[col], errors="coerce").fillna(0)

    ab_df = pd.DataFrame({
        "player_key": act_bat["mlbID"].astype(str),
        "player_name": act_bat["Name"].str.replace(r"[*#]", "", regex=True).str.strip(),
        "team": act_bat["Tm"],
        "age": act_bat["Age"].astype(int),
        "role": "field_player",
        "G": act_bat["G"],
        "AB": act_bat["AB"],
        "H": act_bat["H"],
        "2B": act_bat["2B"],
        "3B": act_bat["3B"],
        "HR": act_bat["HR"],
        "R": act_bat["R"],
        "RBI": act_bat["RBI"],
        "BB": act_bat["BB"],
        "SB": act_bat["SB"],
        "HBP": act_bat["HBP"],
        "SF": act_bat["SF"],
    })
    ab_df["norm_name"] = ab_df["player_name"].apply(normalize_name)

    singles = ab_df["H"] - ab_df["2B"] - ab_df["3B"] - ab_df["HR"]
    tb = singles + 2 * ab_df["2B"] + 3 * ab_df["3B"] + 4 * ab_df["HR"]
    pa_est = (ab_df["AB"] + ab_df["BB"] + ab_df["HBP"] + ab_df["SF"]).replace(0, np.nan)

    ab_df["AVG"] = ab_df["H"] / ab_df["AB"].replace(0, np.nan)
    ab_df["OBP"] = (ab_df["H"] + ab_df["BB"] + ab_df["HBP"]) / pa_est
    ab_df["SLG"] = tb / ab_df["AB"].replace(0, np.nan)
    ab_df["OPS"] = ab_df["OBP"] + ab_df["SLG"]
    ab_df["ISO"] = ab_df["SLG"] - ab_df["AVG"]
    ab_df["HR_162"] = (ab_df["HR"] / ab_df["G"].replace(0, np.nan)) * 162
    ab_df["R_162"] = (ab_df["R"] / ab_df["G"].replace(0, np.nan)) * 162
    ab_df["RBI_162"] = (ab_df["RBI"] / ab_df["G"].replace(0, np.nan)) * 162
    ab_df["BB_162"] = (ab_df["BB"] / ab_df["G"].replace(0, np.nan)) * 162
    ab_df["SB_162"] = (ab_df["SB"] / ab_df["G"].replace(0, np.nan)) * 162

    bref_bat_pos = {}
    pos_col = next((c for c in act_bat.columns if c.lower() in ("pos", "pos summary", "pos_summary")), None)
    if pos_col:
        for _, r in act_bat.iterrows():
            nm = normalize_name(re.sub(r"[*#]", "", str(r.get("Name", ""))))
            parsed = parse_bref_pos(r.get(pos_col))
            if nm and parsed and parsed != "P":
                bref_bat_pos[nm] = parsed

    career_pos_map = fetch_career_primary_positions()

    if not act_fld.empty:
        ab_df = ab_df.merge(act_fld, on="norm_name", how="left")
    else:
        ab_df["POS"] = np.nan
        ab_df["pos_value"] = np.nan
        ab_df["rf9_above_pos"] = 0.0
        ab_df["fld_pct_above_pos"] = 0.0

    ab_df["POS"] = (
        ab_df["POS"]
        .fillna(ab_df["norm_name"].map(bref_bat_pos))
        .fillna(ab_df["norm_name"].map(career_pos_map))
        .fillna("DH")
    )
    ab_df["pos_value"] = ab_df["POS"].map(POS_DIFFICULTY).fillna(0.0)
    ab_df["rf9_above_pos"] = ab_df["rf9_above_pos"].fillna(0.0)
    ab_df["fld_pct_above_pos"] = ab_df["fld_pct_above_pos"].fillna(0.0)
    ab_df["gg_per_162"] = np.where(ab_df["norm_name"].isin(ACTIVE_2026_GOLD_GLOVES), 1.0, 0.0)

    all_field_cols = OFFENSE_FEATURES + DEFENSE_FEATURES
    ab_df = ab_df.dropna(subset=all_field_cols).copy()

    Xf_scaled = field_model["scaler"].transform(ab_df[all_field_cols].values)
    n_off = len(OFFENSE_FEATURES)
    off_raw = Xf_scaled[:, :n_off] @ field_model["off_coefs"]
    def_raw = Xf_scaled[:, n_off:] @ field_model["def_coefs"]
    combined_raw = off_raw + def_raw

    field_scored = pd.DataFrame({
        "player_key": ab_df["player_key"],
        "player_name": ab_df["player_name"],
        "norm_name": ab_df["norm_name"],
        "team": ab_df["team"],
        "age": ab_df["age"],
        "role": "field_player",
        "primary_pos": ab_df["POS"],
        "G": ab_df["G"].astype(int),
        "AB": ab_df["AB"].astype(int),
        "R": ab_df["R"].astype(int),
        "H": ab_df["H"].astype(int),
        "HR": ab_df["HR"].astype(int),
        "RBI": ab_df["RBI"].astype(int),
        "SB": ab_df["SB"].astype(int),
        "BB": ab_df["BB"].astype(int),
        "AVG": np.round(ab_df["AVG"], 3),
        "OBP": np.round(ab_df["OBP"], 3),
        "SLG": np.round(ab_df["SLG"], 3),
        "OPS": np.round(ab_df["OPS"], 3),
        "offense_score": np.round(off_raw, 3),
        "defense_score": np.round(def_raw, 3),
        "hof_score": np.round(combined_raw - field_model["cutoff_95"], 3),
    })
    field_scored["rating"] = np.where(field_scored["hof_score"] >= 0, "+", "-")

    # --- SCORE ACTIVE PITCHERS (STARTERS VS. RELIEVERS) ---
    for col in ["G", "GS", "SV", "IP", "ERA", "WHIP", "SO", "BB", "HR", "Age"]:
        act_pit[col] = pd.to_numeric(act_pit[col], errors="coerce").fillna(0)

    ap_df = pd.DataFrame({
        "player_key": act_pit["mlbID"].astype(str),
        "player_name": act_pit["Name"].str.replace(r"[*#]", "", regex=True).str.strip(),
        "team": act_pit["Tm"],
        "age": act_pit["Age"].astype(int),
        "G": act_pit["G"],
        "GS": act_pit["GS"],
        "SV": act_pit["SV"],
        "IP": act_pit["IP"],
        "ERA": act_pit["ERA"],
        "WHIP": act_pit["WHIP"],
        "SO": act_pit["SO"],
        "BB": act_pit["BB"],
        "HR": act_pit["HR"],
    })
    ap_df["norm_name"] = ap_df["player_name"].apply(normalize_name)
    ap_df["gs_ratio"] = ap_df["GS"] / ap_df["G"].replace(0, np.nan)
    ap_df["pitcher_role"] = np.where(ap_df["gs_ratio"] >= 0.50, "starter", "reliever")

    ap_df = ap_df[
        ((ap_df["pitcher_role"] == "starter") & (ap_df["IP"] >= 30))
        | ((ap_df["pitcher_role"] == "reliever") & (ap_df["IP"] >= 20))
    ].copy()

    ap_df["K_9"] = (ap_df["SO"] * 9.0) / ap_df["IP"]
    ap_df["HR_9"] = (ap_df["HR"] * 9.0) / ap_df["IP"]
    ap_df["k_bb_ratio"] = ap_df["SO"] / np.maximum(ap_df["BB"], 1.0)
    ap_df["ip_per_g"] = ap_df["IP"] / ap_df["G"].replace(0, np.nan)
    ap_df["sv_per_162"] = (ap_df["SV"] / ap_df["G"].replace(0, np.nan)) * 162.0

    est_seasons = np.maximum((ap_df["age"] - 21).clip(lower=1), 1)
    ap_df["cy_youngs"] = ap_df["norm_name"].map(ACTIVE_CY_YOUNGS).fillna(0)
    ap_df["cy_young_per_10yr"] = (ap_df["cy_youngs"] / est_seasons) * 10.0

    ap_df["era_vs_decade"] = ap_df.groupby("pitcher_role")["ERA"].transform("mean") - ap_df["ERA"]
    ap_df["whip_vs_decade"] = ap_df.groupby("pitcher_role")["WHIP"].transform("mean") - ap_df["WHIP"]
    ap_df["k9_vs_decade"] = ap_df["K_9"] - ap_df.groupby("pitcher_role")["K_9"].transform("mean")

    pitcher_frames = []
    for role_name in ["starter", "reliever"]:
        m = pitcher_models[role_name]
        sub = ap_df[ap_df["pitcher_role"] == role_name].dropna(subset=m["features"]).copy()
        if sub.empty:
            continue
        Xp_scaled = m["scaler"].transform(sub[m["features"]].values)
        raw_p = Xp_scaled @ m["coefs"] + m["intercept"]
        scored_p = pd.DataFrame({
            "player_key": sub["player_key"],
            "player_name": sub["player_name"],
            "norm_name": sub["norm_name"],
            "team": sub["team"],
            "age": sub["age"],
            "role": role_name,
            "primary_pos": "SP" if role_name == "starter" else "RP",
            "G": sub["G"].astype(int),
            "GS": sub["GS"].astype(int),
            "SV": sub["SV"].astype(int),
            "IP": np.round(sub["IP"], 1),
            "HR": sub["HR"].astype(int),
            "BB": sub["BB"].astype(int),
            "SO": sub["SO"].astype(int),
            "ERA": np.round(sub["ERA"], 2),
            "WHIP": np.round(sub["WHIP"], 2),
            "K_9": np.round(sub["K_9"], 1),
            "offense_score": np.nan,
            "defense_score": np.nan,
            "hof_score": np.round(raw_p - m["cutoff_95"], 3),
        })
        scored_p["rating"] = np.where(scored_p["hof_score"] >= 0, "+", "-")
        pitcher_frames.append(scored_p)

    final_df = pd.concat([field_scored] + pitcher_frames, ignore_index=True)

    bat_prior_g, pit_prior_g = fetch_prior_career_games()
    prior_g = np.where(final_df["role"] == "field_player", final_df["norm_name"].map(bat_prior_g).fillna(0), final_df["norm_name"].map(pit_prior_g).fillna(0))
    final_df["career_g"] = prior_g.astype(int) + final_df["G"].fillna(0).astype(int)
    if not salaries.empty:
        final_df = final_df.merge(salaries, on="norm_name", how="left")
    else:
        final_df["salary_usd"] = np.nan

    final_df.drop(columns=["norm_name"], inplace=True)

    print("\n=== 2026 ACTIVE COHORT SUMMARY ===")
    for r_name, grp in final_df.groupby("role"):
        plus_n = int((grp["rating"] == "+").sum())
        sal_n = int(grp["salary_usd"].notna().sum())
        print(f"  - {r_name:13s}: {len(grp):3d} scored | '+' trajectory: {plus_n:3d} ({plus_n/len(grp)*100:4.1f}%) | Salaries matched: {sal_n:3d}")

    view_ddl = init_schema(unpooled_engine)

    print("\n4. Writing updated 'active_player_scores' and view to Neon PostgreSQL...")
    final_df.to_sql("active_player_scores", engine, if_exists="replace", index=False)

    with unpooled_engine.begin() as conn:
        conn.execute(text(view_ddl))

    for tier, label in [
        ("arb_or_fa", "Arbitration & Free-Agent Veterans"),
        ("pre_arb", "Pre-Arbitration Rookies (<= $850K)"),
    ]:
        top_t = pd.read_sql(
            f"SELECT player_name, team, age, role, primary_pos, contract_tier, hof_score, salary_k, cohort_plus_median_salary_k, salary_surplus_k "
            f"FROM underpaid_hof_trajectory WHERE contract_tier = '{tier}' LIMIT 12;",
            engine,
        )
        print(f"\nTop Underpaid '+' {label} (2026):")
        print(top_t.to_string(index=False))


if __name__ == "__main__":
    run_pipeline(season=2026)
