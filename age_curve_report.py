import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from dotenv import load_dotenv
from sqlalchemy import create_engine

load_dotenv(".env.local")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_OUT = os.path.join(BASE_DIR, "age_curve_value_report.csv")
PNG_OUT = os.path.join(BASE_DIR, "age_curve_impact_16x9.png")
INCLUDE_PRE_ARB = False


def get_engine():
    url = os.getenv("DATABASE_URL")
    if not url:
        raise RuntimeError("DATABASE_URL not found in environment or .env.local")
    if url.startswith("postgres://"):
        url = url.replace("postgres://", "postgresql://", 1)
    return create_engine(url, pool_pre_ping=True)


def run_age_curve_report() -> None:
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
    ),
    age_adjusted_pool AS (
        SELECT
            p.primary_pos AS pos,
            p.role,
            p.player_name,
            p.team,
            p.age,
            p.career_g,
            CASE WHEN p.salary_usd <= 850000 THEN 'pre_arb' ELSE 'arb_or_fa' END AS contract_tier,
            p.rating,
            p.hof_score AS raw_hof_score,
            CASE
                WHEN p.age <= 24 THEN 1.12
                WHEN p.age BETWEEN 25 AND 26 THEN 1.06
                WHEN p.age BETWEEN 27 AND 29 THEN 1.00
                WHEN p.age BETWEEN 30 AND 31 THEN 0.93
                WHEN p.age BETWEEN 32 AND 33 THEN 0.85
                ELSE 0.75
            END AS age_multiplier,
            ROUND((
                ((p.hof_score + 2.5) * CASE
                    WHEN p.age <= 24 THEN 1.12
                    WHEN p.age BETWEEN 25 AND 26 THEN 1.06
                    WHEN p.age BETWEEN 27 AND 29 THEN 1.00
                    WHEN p.age BETWEEN 30 AND 31 THEN 0.93
                    WHEN p.age BETWEEN 32 AND 33 THEN 0.85
                    ELSE 0.75
                END) - 2.5
            )::numeric, 3) AS age_adj_hof_score,
            ROUND((p.salary_usd / 1000.0)::numeric, 0)::int AS salary_k,
            ROUND((m.median_market_plus_salary / 1000.0)::numeric, 0)::int AS cohort_median_k,
            ROUND(((m.median_market_plus_salary - p.salary_usd) / 1000.0)::numeric, 0)::int AS salary_surplus_k
        FROM active_player_scores p
        JOIN market_cohort_median m ON p.role = m.role
        WHERE p.salary_usd IS NOT NULL
          {tier_filter}
          AND (
              (p.role = 'field_player' AND p.career_g >= 150)
              OR (p.role = 'reliever'  AND p.career_g >= 60)
              OR (p.role = 'starter'   AND p.career_g >= 30)
          )
    ),
    percentiles_and_ranks AS (
        SELECT
            *,
            ROUND((PERCENT_RANK() OVER (PARTITION BY role ORDER BY raw_hof_score ASC) * 100)::numeric, 1) AS raw_hof_pct,
            ROUND((PERCENT_RANK() OVER (PARTITION BY role ORDER BY age_adj_hof_score ASC) * 100)::numeric, 1) AS adj_hof_pct,
            ROUND((PERCENT_RANK() OVER (PARTITION BY role ORDER BY salary_surplus_k ASC) * 100)::numeric, 1) AS surplus_pct
        FROM age_adjusted_pool
    ),
    scored_report AS (
        SELECT
            *,
            ROUND((0.60 * surplus_pct + 0.40 * raw_hof_pct)::numeric, 1) AS raw_value_index,
            ROUND((0.60 * surplus_pct + 0.40 * adj_hof_pct)::numeric, 1) AS age_adj_value_index,
            ROW_NUMBER() OVER (PARTITION BY pos ORDER BY (0.60 * surplus_pct + 0.40 * raw_hof_pct) DESC) AS raw_pos_rank,
            ROW_NUMBER() OVER (PARTITION BY pos ORDER BY (0.60 * surplus_pct + 0.40 * adj_hof_pct) DESC) AS adj_pos_rank
        FROM percentiles_and_ranks
    )
    SELECT
        pos, adj_pos_rank, raw_pos_rank, (raw_pos_rank - adj_pos_rank) AS rank_shift,
        player_name, team, age, age_multiplier, contract_tier,
        raw_hof_score, age_adj_hof_score, salary_k, cohort_median_k, salary_surplus_k,
        raw_value_index, age_adj_value_index
    FROM scored_report
    ORDER BY pos ASC, adj_pos_rank ASC;
    """
    df = pd.read_sql(query, get_engine())
    df.to_csv(CSV_OUT, index=False)
    print(f"Exported {len(df)} rows to {CSV_OUT}")

    # Build clean Dumbbell Chart of Top 9 Age-Curve Risers vs. Top 7 Aging Discounts (zero dot overlap)
    df["index_delta"] = df["age_adj_value_index"] - df["raw_value_index"]
    risers = df[df["age_adj_value_index"] >= 60].sort_values("index_delta", ascending=False).head(9)
    fallers = df[df["raw_value_index"] >= 60].sort_values("index_delta", ascending=True).head(7)
    movers = pd.concat([risers, fallers]).drop_duplicates(subset=["player_name", "pos"]).copy()
    movers = movers.sort_values("age_adj_value_index", ascending=True).reset_index(drop=True)
    movers["y_label"] = movers.apply(lambda r: f"{r['player_name']} ({r['pos']}, {r['age']}y)", axis=1)

    sns.set_theme(style="whitegrid", context="talk")
    fig, ax = plt.subplots(figsize=(11.5, 7.2), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#F8FAFC")

    y_pos = range(len(movers))
    for i, r in movers.iterrows():
        is_riser = r["index_delta"] >= 0
        line_col = "#059669" if is_riser else "#DC2626"
        ax.plot(
            [r["raw_value_index"], r["age_adj_value_index"]],
            [i, i],
            color=line_col,
            linewidth=3.2,
            alpha=0.85,
            zorder=2,
        )
        # Delta callout right beside the arrow tip
        offset = 1.3 if is_riser else -1.3
        ha_align = "left" if is_riser else "right"
        sign = "+" if r["index_delta"] >= 0 else ""
        ax.text(
            r["age_adj_value_index"] + offset,
            i,
            f"{sign}{r['index_delta']:.1f} pts",
            va="center",
            ha=ha_align,
            fontsize=10.5,
            fontweight="bold",
            color=line_col,
        )

    # Unadjusted baseline dots (slate) vs Age-Adjusted endpoint dots (green/red)
    ax.scatter(
        movers["raw_value_index"],
        y_pos,
        s=115,
        color="#64748B",
        edgecolors="white",
        linewidths=1.0,
        label="Unadjusted Value Index (Today's Pace)",
        zorder=3,
    )
    riser_mask = movers["index_delta"] >= 0
    ax.scatter(
        movers.loc[riser_mask, "age_adj_value_index"],
        [i for i, m in enumerate(riser_mask) if m],
        s=135,
        color="#059669",
        edgecolors="#0F172A",
        linewidths=1.0,
        label="Age-Adjusted Gain (Pre-Peak Upside <= 26y)",
        zorder=4,
    )
    ax.scatter(
        movers.loc[~riser_mask, "age_adj_value_index"],
        [i for i, m in enumerate(riser_mask) if not m],
        s=135,
        color="#DC2626",
        edgecolors="#0F172A",
        linewidths=1.0,
        label="Age-Adjusted Discount (Post-Peak >= 30y)",
        zorder=4,
    )

    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(movers["y_label"], fontsize=11.5, fontweight="bold", color="#0F172A")
    ax.set_xlim(35, 108)
    ax.tick_params(axis="x", labelsize=11.5)
    ax.set_xlabel("Composite Value-vs.-Performance Index (0–100 Scale)", fontsize=13, fontweight="bold", labelpad=10)
    ax.set_title(
        "Age-Curve Impact: Biggest Forward Risers vs. Veteran Discounts",
        loc="left", fontsize=16.5, fontweight="bold", color="#0F172A", pad=14,
    )

    ax.legend(
        loc="lower left",
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        fontsize=10.5,
    )
    sns.despine(top=True, right=True)
    ax.grid(True, axis="x", linestyle=":", alpha=0.55, color="#CBD5E1")
    ax.grid(False, axis="y")

    fig.savefig(PNG_OUT, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved clean dumbbell age-curve chart to: {PNG_OUT}")


if __name__ == "__main__":
    run_age_curve_report()
