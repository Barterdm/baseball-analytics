import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
from dotenv import load_dotenv
from sqlalchemy import create_engine

try:
    from adjustText import adjust_text
    HAS_ADJUST_TEXT = True
except ImportError:
    HAS_ADJUST_TEXT = False

load_dotenv(".env.local")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_PATH = os.path.join(BASE_DIR, "hof_value_quadrant_16x9.png")
MAX_AGE = 31
MIN_PERF = -0.45
MIN_SURPLUS_100K = -45.0  # Crops out mega-contracts (Skubal/Soto/Ohtani) to zoom on bargains & borderline players
INCLUDE_PRE_ARB = False


def get_engine():
    url = os.getenv("DATABASE_URL")
    if not url:
        raise RuntimeError("DATABASE_URL not found in environment or .env.local")
    if url.startswith("postgres://"):
        url = url.replace("postgres://", "postgresql://", 1)
    return create_engine(url, pool_pre_ping=True)


def fetch_quadrant_data() -> pd.DataFrame:
    tier_filter = "" if INCLUDE_PRE_ARB else "AND p.salary_usd > 850000"
    query = f"""
    WITH market_cohort_median AS (
        SELECT
            role,
            PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY salary_usd) AS median_market_plus_salary
        FROM active_player_scores
        WHERE rating = '+'
          AND salary_usd IS NOT NULL
          AND salary_usd > 850000
        GROUP BY role
    )
    SELECT
        p.player_name,
        p.team,
        p.age,
        p.role,
        p.primary_pos AS pos,
        p.career_g,
        p.rating,
        p.hof_score,
        ROUND((p.salary_usd / 100000.0)::numeric, 1) AS salary_100k,
        ROUND((m.median_market_plus_salary / 100000.0)::numeric, 1) AS cohort_median_100k,
        ROUND(((m.median_market_plus_salary - p.salary_usd) / 100000.0)::numeric, 1) AS salary_surplus_100k
    FROM active_player_scores p
    JOIN market_cohort_median m ON p.role = m.role
    WHERE p.salary_usd IS NOT NULL
      {tier_filter}
      AND p.age <= {MAX_AGE}
      AND p.hof_score >= {MIN_PERF}
      AND ((m.median_market_plus_salary - p.salary_usd) / 100000.0) >= {MIN_SURPLUS_100K}
      AND (
          (p.role = 'field_player' AND p.career_g >= 200)
          OR (p.role = 'reliever'  AND p.career_g >= 80)
          OR (p.role = 'starter'   AND p.career_g >= 40)
      );
    """
    return pd.read_sql(query, get_engine())


def build_slide_chart(df: pd.DataFrame, out_file: str) -> None:
    df = df.copy()
    df["hof_pct"] = df.groupby("role")["hof_score"].rank(pct=True) * 100
    df["surplus_pct"] = df.groupby("role")["salary_surplus_100k"].rank(pct=True) * 100
    df["bargain_index"] = 0.30 * df["surplus_pct"] + 0.70 * df["hof_pct"]

    role_labels = {
        "field_player": "Field Players",
        "starter": "Starting Pitchers (SP)",
        "reliever": "Relief Pitchers (RP)",
    }
    df["Cohort"] = df["role"].map(role_labels).fillna(df["role"])

    # Spotlight upper-right elite bargains + key borderline targets (near 0.0 performance or 0.0 surplus)
    upper_right = df[(df["hof_score"] >= 0.0) & (df["salary_surplus_100k"] > 0)].copy()
    borderline = df[
        ((df["hof_score"] >= -0.42) & (df["salary_surplus_100k"] >= -30))
        & ~((df["hof_score"] >= 0.0) & (df["salary_surplus_100k"] > 0))
    ].sort_values("bargain_index", ascending=False).head(12)

    spotlight = pd.concat([upper_right, borderline]).drop_duplicates(subset=["player_name", "pos"])
    background = df.drop(index=spotlight.index)

    sns.set_theme(style="white", context="talk")
    fig, ax = plt.subplots(figsize=(13.2, 8.0), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#F8FAFC")

    ax.scatter(
        background["hof_score"],
        background["salary_surplus_100k"],
        s=55,
        color="#64748B",
        alpha=0.45,
        edgecolors="white",
        linewidths=0.6,
        label=f"Other Borderline Players (n={len(background)})",
        zorder=2,
    )

    cohort_styles = {
        "Field Players": ("#2563EB", "o"),
        "Starting Pitchers (SP)": ("#059669", "s"),
        "Relief Pitchers (RP)": ("#D97706", "^"),
    }
    for cohort_name, (color, marker) in cohort_styles.items():
        sub = spotlight[spotlight["Cohort"] == cohort_name]
        if not sub.empty:
            ax.scatter(
                sub["hof_score"],
                sub["salary_surplus_100k"],
                s=165,
                c=color,
                marker=marker,
                alpha=0.95,
                edgecolors="#0F172A",
                linewidths=1.15,
                label=cohort_name,
                zorder=4,
            )

    ax.axvline(0, color="#334155", linestyle="--", linewidth=1.5, zorder=1)
    ax.axhline(0, color="#334155", linestyle="--", linewidth=1.5, zorder=1)

    x_min = min(-0.62, df["hof_score"].min() - 0.12)
    x_max = max(0.85, df["hof_score"].max() + 0.18)
    y_min = -48
    y_max = max(295, df["salary_surplus_100k"].max() + 55)

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)

    # Highlight Top-Right "Elite Bargains" quadrant
    ax.fill_between([0, x_max], 0, y_max, color="#DCFCE7", alpha=0.38, zorder=0)

    banner_bargain = ax.text(
        0.99, 0.982, "ELITE BARGAINS (+ Performance Index & Below-Median Pay)",
        transform=ax.transAxes, ha="right", va="top", fontsize=10, fontweight="bold",
        color="#15803D", bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#86EFAC", lw=1.2),
        zorder=7,
    )
    banner_depth = ax.text(
        0.012, 0.19, "VALUE DEPTH\n(Near-Benchmark, +Surplus)",
        transform=ax.transAxes, ha="left", va="bottom", fontsize=8.8, fontweight="bold",
        color="#475569", bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#CBD5E1", alpha=0.95),
        zorder=7,
    )
    banner_border = ax.text(
        0.99, 0.022, "BORDERLINE MARKET RATE (+ Performance, Slight Above-Median Pay)",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=9.0, fontweight="bold",
        color="#1E40AF", bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor="#BFDBFE", alpha=0.95),
        zorder=7,
    )

    texts = []
    for _, r in spotlight.iterrows():
        is_upper_right = (r["hof_score"] >= 0.0) and (r["salary_surplus_100k"] > 0)
        pill_edge = "#16A34A" if is_upper_right else "#93C5FD"
        texts.append(
            ax.text(
                r["hof_score"],
                r["salary_surplus_100k"],
                f" {r['player_name']} ({r['pos']}) ",
                fontsize=9.2,
                fontweight="bold",
                color="#0F172A",
                bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor=pill_edge, alpha=0.95),
                zorder=6,
            )
        )

    if HAS_ADJUST_TEXT and texts:
        adjust_text(
            texts,
            x=df["hof_score"].values,
            y=df["salary_surplus_100k"].values,
            ax=ax,
            objects=[banner_bargain, banner_depth, banner_border],
            expand=(1.40, 1.65),
            force_text=(0.95, 1.15),
            force_points=(0.65, 0.85),
            arrowprops=dict(arrowstyle="-", color="#334155", lw=1.0, shrinkA=6),
        )

    ax.yaxis.set_major_formatter(mtick.StrMethodFormatter("{x:,.0f} ($100K)"))
    ax.tick_params(labelsize=11)

    ax.set_xlabel("Performance Index  (0.0 = All-Star / Tier-1 Benchmark)", fontsize=12.5, fontweight="bold", labelpad=10)
    ax.set_ylabel("Salary Surplus vs. Cohort Median (Units of $100K)", fontsize=12, fontweight="bold", labelpad=10)
    ax.set_title(
        f"2026 Market Inefficiency Map: Elite Bargains & Borderline Targets (Age <= {MAX_AGE})",
        loc="left", fontsize=15.5, fontweight="bold", color="#0F172A", pad=34,
    )

    ax.legend(
        loc="upper left",
        bbox_to_anchor=(0.0, 1.06),
        ncol=4,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        fontsize=9.5,
    )
    sns.despine(top=True, right=True)
    ax.grid(True, linestyle=":", alpha=0.5, color="#CBD5E1")
    fig.savefig(out_file, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved zoomed 2026 Market Inefficiency Map to: {out_file}")


if __name__ == "__main__":
    data = fetch_quadrant_data()
    build_slide_chart(data, OUTPUT_PATH)
