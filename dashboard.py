import os
import pandas as pd
import streamlit as st
import plotly.express as px
from dotenv import load_dotenv
from sqlalchemy import create_engine

load_dotenv(".env.local")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

st.set_page_config(
    page_title="MLB Market Inefficiency & Age-Curve Analytics",
    page_icon="⚾",
    layout="wide",
)


def get_database_url() -> str:
    url = ""
    try:
        if "DATABASE_URL" in st.secrets:
            url = str(st.secrets["DATABASE_URL"]).strip()
    except Exception:
        url = ""
    if not url:
        url = os.getenv("DATABASE_URL", "").strip()
    if not url:
        st.error("DATABASE_URL not configured in Streamlit Secrets (.streamlit/secrets.toml) or .env.local.")
        st.stop()
    if url.startswith("postgres://"):
        url = url.replace("postgres://", "postgresql://", 1)
    sep = "&" if "?" in url else "?"
    if "sslmode=" not in url:
        url = f"{url}{sep}sslmode=require"
        sep = "&"
    if "connect_timeout=" not in url:
        url = f"{url}{sep}connect_timeout=15"
    return url


@st.cache_resource
def get_engine():
    return create_engine(
        get_database_url(),
        pool_pre_ping=True,
        pool_recycle=300,
    )


def age_mult_expr(col: str = "p.age") -> str:
    return f"""
        CASE
            WHEN {col} <= 24 THEN 1.14
            WHEN {col} BETWEEN 25 AND 26 THEN 1.07
            WHEN {col} BETWEEN 27 AND 29 THEN 1.00
            WHEN {col} BETWEEN 30 AND 31 THEN 0.90
            WHEN {col} BETWEEN 32 AND 33 THEN 0.80
            ELSE 0.68
        END
    """


@st.cache_data(ttl=300)
def load_player_valuation_data(include_pre_arb: bool) -> pd.DataFrame:
    tier_filter = "" if include_pre_arb else "AND p.salary_usd > 850000"
    mult_sql = age_mult_expr("p.age")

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
    base_pool AS (
        SELECT
            p.player_name,
            p.team,
            p.primary_pos AS pos,
            p.role,
            p.age,
            p.career_g,
            CASE WHEN COALESCE(p.salary_usd, 780000) <= 850000 THEN 'pre_arb' ELSE 'arb_or_fa' END AS contract_tier,
            p.rating,
            COALESCE(p.hof_score, 0.0) AS perf_index,
            ROUND((
                ((COALESCE(p.hof_score, 0.0) + 2.5) * ({mult_sql})) - 2.5
            )::numeric, 3) AS age_adj_perf_index,
            ROUND(COALESCE(p.shrunk_3yr_ops_plus, p.ops_plus)::numeric, 1) AS ops_plus_3yr,
            ROUND(COALESCE(p.era_plus, 0.0)::numeric, 1) AS era_plus_val,
            ROUND(COALESCE(p.fip, 0.0)::numeric, 2) AS fip_val,
            ROUND(COALESCE(p.barrel_pct, 0.0)::numeric, 1) AS barrel_pct_val,
            ROUND(COALESCE(p.hard_hit_pct, 0.0)::numeric, 1) AS hard_hit_pct_val,
            ROUND(COALESCE(p.statcast_contact_plus, 0.0)::numeric, 1) AS sc_contact_plus,
            ROUND((COALESCE(p.salary_usd, 780000) / 100000.0)::numeric, 1) AS salary_100k,
            ROUND((COALESCE(m.median_market_plus_salary, 1500000) / 100000.0)::numeric, 1) AS cohort_median_100k,
            ROUND(((COALESCE(m.median_market_plus_salary, 1500000) - COALESCE(p.salary_usd, 780000)) / 100000.0)::numeric, 1) AS surplus_100k
        FROM active_player_scores p
        LEFT JOIN market_cohort_median m ON p.role = m.role
        WHERE 1=1
          {tier_filter}
    ),
    pct_pool AS (
        SELECT
            *,
            ROUND((PERCENT_RANK() OVER (PARTITION BY role ORDER BY perf_index ASC) * 100)::numeric, 1) AS perf_pct,
            ROUND((PERCENT_RANK() OVER (PARTITION BY role ORDER BY age_adj_perf_index ASC) * 100)::numeric, 1) AS adj_perf_pct,
            ROUND((PERCENT_RANK() OVER (PARTITION BY role ORDER BY surplus_100k ASC) * 100)::numeric, 1) AS surplus_pct
        FROM base_pool
    )
    SELECT
        *,
        ROUND((0.30 * surplus_pct + 0.70 * perf_pct)::numeric, 1) AS value_index,
        ROUND((0.30 * surplus_pct + 0.70 * adj_perf_pct)::numeric, 1) AS age_adj_value_index
    FROM pct_pool;
    """
    return pd.read_sql(query, get_engine())


def main():
    st.title("⚾ MLB Market Inefficiency & Age-Curve Valuation")
    st.caption(
        "Dollar figures in **$100K base units** (`10.0 = $1.0M`, `150.0 = $15.0M`) • "
        "Calibrated Blend: **30% Payroll Surplus / 70% Performance Index** • "
        "Steeper Age Curve: **1.14x (<=24y) down to 0.68x (34y+)**"
    )

    with st.sidebar:
        st.header("Cohort & Market Filters")
        include_pre_arb = st.checkbox("Include Pre-Arbitration (<= $850K / 8.5 units)", value=False)
        df = load_player_valuation_data(include_pre_arb)

        roles_available = sorted(df["role"].dropna().unique().tolist())
        selected_roles = st.multiselect("Role Cohort", roles_available, default=roles_available)

        min_age, max_age = int(df["age"].min()), int(df["age"].max())
        age_range = st.slider("Age Range", min_value=min_age, max_value=max_age, value=(min_age, max_age))

        min_surplus = float(df["surplus_100k"].min())
        max_surplus = float(df["surplus_100k"].max())
        surplus_floor = st.slider(
            "Min Payroll Surplus ($100K Units)",
            min_value=round(min_surplus, 1),
            max_value=round(max_surplus, 1),
            value=round(max(min_surplus, -50.0), 1),
            step=5.0,
        )

    filtered = df[
        df["role"].isin(selected_roles)
        & (df["age"].between(age_range[0], age_range[1]))
        & (df["surplus_100k"] >= surplus_floor)
    ].reset_index(drop=True)

    tab1, tab2, tab3 = st.tabs([
        "Market Inefficiency & Age Curve",
        "Youth Statcast Watchlist (Age <= 25)",
        "1995–2013 Backtest & Calibration",
    ])

    with tab1:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Players Shown", f"{len(filtered):,}")
        c2.metric("Median Surplus ($100K)", f"{filtered['surplus_100k'].median():.1f}" if not filtered.empty else "0.0")
        c3.metric("Top Age-Adj Value Index", f"{filtered['age_adj_value_index'].max():.1f}" if not filtered.empty else "0.0")
        c4.metric(
            "Top Player",
            filtered.sort_values("age_adj_value_index", ascending=False).iloc[0]["player_name"] if not filtered.empty else "—",
        )

        col_chart, col_table = st.columns([1.3, 1.0])

        with col_chart:
            st.subheader("Interactive Quadrant Map (Hover or Click Any Point)")
            role_labels = {
                "field_player": "Field Players",
                "starter": "Starting Pitchers (SP)",
                "reliever": "Relief Pitchers (RP)",
            }
            plot_df = filtered.copy()
            plot_df["Cohort"] = plot_df["role"].map(role_labels).fillna(plot_df["role"])

            fig = px.scatter(
                plot_df,
                x="perf_index",
                y="surplus_100k",
                color="Cohort",
                symbol="Cohort",
                hover_name="player_name",
                custom_data=["player_name", "team", "pos", "age", "salary_100k", "surplus_100k", "perf_index", "age_adj_value_index"],
                color_discrete_map={
                    "Field Players": "#3B82F6",
                    "Starting Pitchers (SP)": "#10B981",
                    "Relief Pitchers (RP)": "#F59E0B",
                },
                labels={
                    "perf_index": "Performance Index (0.0 = Tier-1 Benchmark)",
                    "surplus_100k": "Payroll Surplus ($100K Units)",
                },
                height=520,
            )
            fig.update_traces(
                marker=dict(size=10, opacity=0.9, line=dict(width=1, color="#0F172A")),
                hovertemplate=(
                    "<b>%{customdata[0]}</b> (%{customdata[1]} • %{customdata[2]} • %{customdata[3]}y)<br>"
                    "Salary: %{customdata[4]:.1f} ($100K) | Surplus: %{customdata[5]:.1f} ($100K)<br>"
                    "Performance Index: %{customdata[6]:.3f} | Age-Adj Value Index: %{customdata[7]:.1f}"
                    "<extra></extra>"
                ),
            )
            fig.add_vline(x=0.0, line_dash="dash", line_color="#94A3B8", line_width=1.3)
            fig.add_hline(y=0.0, line_dash="dash", line_color="#94A3B8", line_width=1.3)
            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="#111827",
                plot_bgcolor="#0F172A",
                clickmode="event+select",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                margin=dict(l=20, r=20, t=40, b=20),
            )

            selection = st.plotly_chart(
                fig,
                use_container_width=True,
                on_select="rerun",
                selection_mode=("points", "box", "lasso"),
            )

            selected_points = selection.get("selection", {}).get("points", []) if selection else []
            if selected_points:
                picked_names = [pt["customdata"][0] for pt in selected_points if "customdata" in pt]
                picked_df = plot_df[plot_df["player_name"].isin(picked_names)]
                st.success(f"Selected Player(s): {', '.join(picked_df['player_name'].tolist())}")
                st.dataframe(
                    picked_df[[
                        "player_name", "team", "pos", "age", "salary_100k",
                        "surplus_100k", "perf_index", "age_adj_value_index"
                    ]],
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.caption("Tip: Click any dot (or drag a box/lasso) to inspect that player's contract & valuation breakdown.")

        with col_table:
            st.subheader("Top Age-Adjusted Value Targets")
            show_cols = [
                "player_name", "team", "pos", "age",
                "salary_100k", "surplus_100k", "perf_index", "age_adj_value_index"
            ]
            top_df = filtered.sort_values("age_adj_value_index", ascending=False)[show_cols].head(20)
            st.dataframe(top_df, use_container_width=True, hide_index=True, height=520)

    with tab2:
        st.subheader("Young Hitters (Age <= 25): Barrel% & Hard-Hit% Contact Quality")
        youth = df[(df["role"] == "field_player") & (df["age"] <= 25)].copy()
        min_brl = st.slider("Minimum Barrel% (2026 Statcast)", min_value=0.0, max_value=25.0, value=6.0, step=0.5)
        min_hh = st.slider("Minimum Hard-Hit% (2026 Statcast)", min_value=0.0, max_value=65.0, value=38.0, step=1.0)

        youth_filt = youth[(youth["barrel_pct_val"] >= min_brl) & (youth["hard_hit_pct_val"] >= min_hh)].sort_values(
            "sc_contact_plus", ascending=False
        )
        y_cols = [
            "player_name", "team", "pos", "age", "salary_100k",
            "barrel_pct_val", "hard_hit_pct_val", "sc_contact_plus", "ops_plus_3yr", "age_adj_value_index"
        ]
        st.dataframe(youth_filt[y_cols], use_container_width=True, hide_index=True)

    with tab3:
        st.subheader("1995–2013 Out-of-Sample Backtest & Calibration")
        st.markdown(
            "- **Grid Search (`1995–2006` Train):** **30% Payroll Surplus / 70% Performance Index** achieved the highest rank correlation (`Spearman r = 0.5181`), beating a `60/40` surplus-heavy blend (`0.3817`).\n"
            "- **Out-of-Sample Age Curve (`2007–2013` Test):** Steeper aging schedule (`1.14x` down to `0.68x`) reached `r = 0.4792` (vs. `0.4319` flat `1.00x`) and lifted Top-10% hit rate from `4.8%` to `6.6%`."
        )
        summary_csv = os.path.join(BASE_DIR, "backtest_calibration_summary.csv")
        if os.path.isfile(summary_csv):
            st.dataframe(pd.read_csv(summary_csv), use_container_width=True, hide_index=True)

        bt_img = os.path.join(BASE_DIR, "backtest_validation_16x9.png")
        if os.path.isfile(bt_img):
            st.image(bt_img, use_container_width=True)


if __name__ == "__main__":
    main()
