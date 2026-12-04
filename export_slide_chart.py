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
MIN_HOF = -0.35
INCLUDE_PRE_ARB = False
BARGAIN_SPOTLIGHT_N = 10
RIGHT_SIDE_SPOTLIGHT_N = 8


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
        ROUND((p.salary_usd / 1000.0)::numeric, 0)::int AS salary_k,
        ROUND((m.median_market_plus_salary / 1000.0)::numeric, 0)::int AS cohort_median_k,
        ROUND(((m.median_market_plus_salary - p.salary_usd) / 1000.0)::numeric, 0)::int AS salary_surplus_k
    FROM active_player_scores p
    JOIN market_cohort_median m ON p.role = m.role
    WHERE p.salary_usd IS NOT NULL
      {tier_filter}
      AND p.age <= {MAX_AGE}
      AND p.hof_score >= {MIN_HOF}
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
    df["surplus_pct"] = df.groupby("role")["salary_surplus_k"].rank(pct=True) * 100
    df["bargain_index"] = 0.65 * df["hof_pct"] + 0.35 * df["surplus_pct"]

    role_labels = {
        "field_player": "Field Players",
        "starter": "Starting Pitchers (SP)",
        "reliever": "Relief Pitchers (RP)",
    }
    df["Cohort"] = df["role"].map(role_labels).fillna(df["role"])

    bargains = (
        df[df["salary_surplus_k"] > 0]
        .sort_values("bargain_index", ascending=False)
        .head(BARGAIN_SPOTLIGHT_N)
    )
    right_stars = (
        df[df["hof_score"] >= 1.25]
        .sort_values("hof_score", ascending=False)
        .head(RIGHT_SIDE_SPOTLIGHT_N)
    )

    spotlight = pd.concat([bargains, right_stars]).drop_duplicates(subset=["player_name", "pos"])
    background = df.drop(index=spotlight.index)

    sns.set_theme(style="white", context="talk")
    fig, ax = plt.subplots(figsize=(12.4, 7.4), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#F8FAFC")

    ax.set_yscale("symlog", linthresh=12000, linscale=1.15)

    ax.scatter(
        background["hof_score"],
        background["salary_surplus_k"],
        s=52,
        color="#64748B",
        alpha=0.45,
        edgecolors="white",
        linewidths=0.6,
        label=f"Other Qualified Players (n={len(background)})",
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
                sub["salary_surplus_k"],
                s=155,
                c=color,
                marker=marker,
                alpha=0.95,
                edgecolors="#0F172A",
                linewidths=1.15,
                label=cohort_name,
                zorder=4,
            )

    ax.axvline(0, color="#334155", linestyle="--", linewidth=1.4, zorder=1)
    ax.axhline(0, color="#334155", linestyle="--", linewidth=1.4, zorder=1)

    x_min = min(-0.85, df["hof_score"].min() - 0.35)
    x_max = df["hof_score"].max() + 0.65
    y_min = min(-115000, df["salary_surplus_k"].min() * 1.85)
    y_max = 45000

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)

    ax.fill_between([0, x_max], 0, y_max, color="#DCFCE7", alpha=0.35, zorder=0)

    # Pin quadrant callout boxes to outer edges away from player points
    banner_bargain = ax.text(
        0.99, 0.982, "ELITE BARGAINS (+ HOF Pace & Below-Median Pay)",
        transform=ax.transAxes, ha="right", va="top", fontsize=10, fontweight="bold",
        color="#15803D", bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#86EFAC", lw=1.2),
        zorder=7,
    )
    banner_stars = ax.text(
        0.99, 0.018, "FAIR-MARKET SUPERSTARS (+ HOF Pace, Above-Median Pay)",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=9.5, fontweight="bold",
        color="#1E40AF", bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#BFDBFE", alpha=0.95),
        zorder=7,
    )
    banner_depth = ax.text(
        0.012, 0.53, "VALUE DEPTH\n(Near-HOF, +Surplus)",
        transform=ax.transAxes, ha="left", va="bottom", fontsize=8.8, fontweight="bold",
        color="#475569", bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#CBD5E1", alpha=0.95),
        zorder=7,
    )

    labeled_df = pd.concat([
        bargains.head(6),
        right_stars.head(6),
    ]).drop_duplicates(subset=["player_name", "pos"])

    texts = []
    for _, r in labeled_df.iterrows():
        is_right_star = r["hof_score"] >= 1.25 and r["salary_surplus_k"] <= 0
        pill_edge = "#93C5FD" if is_right_star else "#86EFAC"
        texts.append(
            ax.text(
                r["hof_score"],
                r["salary_surplus_k"],
                f" {r['player_name']} ({r['pos']}) ",
                fontsize=9.8,
                fontweight="bold",
                color="#0F172A",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=pill_edge, alpha=0.95),
                zorder=6,
            )
        )

    if HAS_ADJUST_TEXT and texts:
        adjust_text(
            texts,
            x=df["hof_score"].values,
            y=df["salary_surplus_k"].values,
            ax=ax,
            objects=[banner_bargain, banner_stars, banner_depth],
            expand=(1.35, 1.55),
            force_text=(0.8, 1.0),
            force_points=(0.5, 0.7),
            arrowprops=dict(arrowstyle="-", color="#334155", lw=1.0, shrinkA=6),
        )

    yticks = [20000, 10000, 5000, 0, -5000, -10000, -25000, -50000]
    ax.set_yticks(yticks)
    ax.yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}K"))
    ax.tick_params(labelsize=11)

    ax.set_xlabel("HOF Trajectory Score  (0.0 = 95% Hall of Fame Pace)", fontsize=12.5, fontweight="bold", labelpad=10)
    ax.set_ylabel("Salary Surplus vs. Cohort Median ($K, Symlog Scale)", fontsize=12, fontweight="bold", labelpad=10)
    ax.set_title(
        f"2026 Market Inefficiency Map: Top Bargains & Elite HOF-Pace Stars (Age <= {MAX_AGE})",
        loc="left", fontsize=15.5, fontweight="bold", color="#0F172A", pad=34,
    )

    # Place legend cleanly in a single horizontal bar above the plot area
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
    print(f"Saved edge-aligned 2026 Market Inefficiency Map to: {out_file}")


if __name__ == "__main__":
    data = fetch_quadrant_data()
    build_slide_chart(data, OUTPUT_PATH)
