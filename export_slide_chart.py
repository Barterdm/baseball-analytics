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
MAX_AGE = 30
MIN_HOF = -0.35
INCLUDE_PRE_ARB = False
SPOTLIGHT_N = 15
LABEL_N = 9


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

    # Separate top spotlight bargains from background context dots
    spotlight = (
        df[df["salary_surplus_k"] > 0]
        .sort_values("bargain_index", ascending=False)
        .head(SPOTLIGHT_N)
    )
    background = df.drop(index=spotlight.index)

    sns.set_theme(style="white", context="talk")
    fig, ax = plt.subplots(figsize=(11.5, 7.2), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#F8FAFC")

    # Layer 1: Muted background population (prevents dot clutter)
    ax.scatter(
        background["hof_score"],
        background["salary_surplus_k"],
        s=34,
        color="#94A3B8",
        alpha=0.28,
        edgecolors="none",
        label=f"Other Qualified Players (n={len(background)})",
        zorder=1,
    )

    # Layer 2: High-contrast spotlight targets
    palette = {
        "Field Players": "#2563EB",
        "Starting Pitchers (SP)": "#059669",
        "Relief Pitchers (RP)": "#D97706",
    }
    for cohort_name, color in palette.items():
        sub = spotlight[spotlight["Cohort"] == cohort_name]
        if not sub.empty:
            ax.scatter(
                sub["hof_score"],
                sub["salary_surplus_k"],
                s=145,
                color=color,
                alpha=0.95,
                edgecolors="#0F172A",
                linewidths=1.1,
                label=cohort_name,
                zorder=4,
            )

    ax.axvline(0, color="#334155", linestyle="--", linewidth=1.5, zorder=2)
    ax.axhline(0, color="#334155", linestyle="--", linewidth=1.5, zorder=2)

    x_min, x_max = df["hof_score"].min() - 0.12, df["hof_score"].max() + 0.25
    y_min, y_max = df["salary_surplus_k"].min() - 2500, df["salary_surplus_k"].max() + 3200
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)

    # Highlight Top-Right "Elite Bargains" quadrant
    ax.axvspan(0, x_max, ymin=(0 - y_min) / (y_max - y_min), ymax=1.0, color="#DCFCE7", alpha=0.38, zorder=0)

    ax.text(
        0.98, 0.96, "ELITE BARGAINS\n+ HOF Pace & Below-Median Pay",
        transform=ax.transAxes, ha="right", va="top", fontsize=11.5, fontweight="bold",
        color="#15803D", bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#86EFAC", lw=1.2),
    )
    ax.text(
        0.98, 0.04, "FAIR-MARKET STARS (+ HOF, Above-Median Pay)",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=10, fontweight="bold", color="#1E40AF",
    )
    ax.text(
        0.02, 0.96, "VALUE DEPTH (Near-HOF, Below-Median Pay)",
        transform=ax.transAxes, ha="left", va="top", fontsize=10, fontweight="bold", color="#475569",
    )

    # Clean, large callout pills for top 9 targets only
    top_labels = spotlight.head(LABEL_N)
    texts = []
    for _, r in top_labels.iterrows():
        texts.append(
            ax.text(
                r["hof_score"],
                r["salary_surplus_k"],
                f" {r['player_name']} ({r['pos']}) ",
                fontsize=11,
                fontweight="bold",
                color="#0F172A",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#CBD5E1", alpha=0.92),
                zorder=6,
            )
        )

    if HAS_ADJUST_TEXT and texts:
        adjust_text(
            texts,
            x=spotlight["hof_score"].values,
            y=spotlight["salary_surplus_k"].values,
            ax=ax,
            expand=(1.45, 1.65),
            force_text=(0.8, 1.0),
            arrowprops=dict(arrowstyle="-", color="#334155", lw=1.1),
        )

    ax.yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}K"))
    ax.tick_params(labelsize=11.5)
    ax.set_xlabel("HOF Trajectory Score  (0.0 = 95% Hall of Fame Pace)", fontsize=13, fontweight="bold", labelpad=10)
    ax.set_ylabel("Salary Surplus vs. Cohort Median ($K)", fontsize=13, fontweight="bold", labelpad=10)
    ax.set_title(
        f"2026 Top-{SPOTLIGHT_N} Controllable Bargains (Age <= {MAX_AGE}, Arb/FA > $850K)",
        loc="left", fontsize=16.5, fontweight="bold", color="#0F172A", pad=14,
    )

    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0.015, 0.03),
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        fontsize=10.5,
    )
    sns.despine(top=True, right=True)
    ax.grid(True, linestyle=":", alpha=0.45, color="#CBD5E1")
    fig.savefig(out_file, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved clean quadrant chart to: {out_file}")


if __name__ == "__main__":
    data = fetch_quadrant_data()
    build_slide_chart(data, OUTPUT_PATH)
