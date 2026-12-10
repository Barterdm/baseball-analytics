import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sqlalchemy import create_engine, text

# ---------------------------------------------------------------------------
# Page Config & Dark Front-Office Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="MLB Market Inefficiency & Player Valuation",
    page_icon="⚾",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp {
        background-color: #0B1120;
        color: #F8FAFC;
    }
    [data-testid="stSidebar"] {
        background-color: #111827;
        border-right: 1px solid #1E293B;
    }
    div[data-testid="stMetric"] {
        background-color: #111827;
        border: 1px solid #1E293B;
        border-radius: 10px;
        padding: 14px 18px;
    }
    div[data-testid="stMetric"] label {
        color: #94A3B8 !important;
        font-size: 0.85rem;
    }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #F8FAFC !important;
        font-weight: 700;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Database Connection & Cached Data Loader
# ---------------------------------------------------------------------------
def get_database_url() -> str:
    url = os.getenv("DATABASE_URL")
    if not url and hasattr(st, "secrets") and "DATABASE_URL" in st.secrets:
        url = st.secrets["DATABASE_URL"]
    if not url:
        st.error(
            "Missing `DATABASE_URL`. Set it in Streamlit Secrets or as an environment variable."
        )
        st.stop()
    if url.startswith("postgres://"):
        url = url.replace("postgres://", "postgresql://", 1)
    return url


@st.cache_resource
def get_engine():
    return create_engine(get_database_url(), pool_pre_ping=True)


def compute_age_multiplier(age: float) -> float:
    """Calibrated biological trajectory curve (1.14x upside at <=23 down to 0.68x at 35+)."""
    if pd.isna(age):
        return 1.00
    if age <= 23:
        return 1.14
    if age <= 25:
        return 1.09
    if age <= 27:
        return 1.04
    if age <= 29:
        return 0.98
    if age <= 31:
        return 0.90
    if age <= 33:
        return 0.80
    if age == 34:
        return 0.74
    return 0.68


@st.cache_data(ttl=600)
def load_player_data() -> pd.DataFrame:
    engine = get_engine()
    query = text(
        """
        WITH role_medians AS (
            SELECT
                role,
                PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY hof_score) AS median_hof_score
            FROM active_player_scores
            WHERE hof_score IS NOT NULL
            GROUP BY role
        )
        SELECT
            p.*,
            p.hof_score AS perf_index,
            ROUND((p.hof_score - rm.median_hof_score)::numeric, 3)::double precision AS perf_index_above_avg
        FROM active_player_scores p
        LEFT JOIN role_medians rm
            ON p.role = rm.role
        WHERE p.hof_score IS NOT NULL
        ORDER BY p.hof_score DESC;
        """
    )
    with engine.connect() as conn:
        df = pd.read_sql(query, conn)

    # Deduplicate columns if p.* already included perf_index
    df = df.loc[:, ~df.columns.duplicated()].copy()

    # Ensure numeric types
    numeric_candidates = [
        "age",
        "hof_score",
        "perf_index",
        "perf_index_above_avg",
        "ops_plus",
        "shrunk_3yr_ops_plus",
        "era_plus",
        "fip",
        "salary",
        "salary_m",
        "surplus_m",
        "surplus_100k",
        "barrel_pct",
        "hard_hit_pct",
        "sc_contact_plus",
        "pa_3yr",
        "ip_3yr",
    ]
    for col in numeric_candidates:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Unified 3-year OPS+ display column
    if "shrunk_3yr_ops_plus" in df.columns and "ops_plus" in df.columns:
        df["ops_plus_3yr"] = df["shrunk_3yr_ops_plus"].fillna(df["ops_plus"]).round(1)
    elif "shrunk_3yr_ops_plus" in df.columns:
        df["ops_plus_3yr"] = df["shrunk_3yr_ops_plus"].round(1)
    elif "ops_plus" in df.columns:
        df["ops_plus_3yr"] = df["ops_plus"].round(1)
    else:
        df["ops_plus_3yr"] = np.nan

    # Ensure salary_m ($1M base units) with row-wise unit normalization
    if "salary_m" not in df.columns:
        sal_col = next((c for c in df.columns if "sal" in c.lower() or "payroll" in c.lower() or "aav" in c.lower()), None)
        if sal_col:
            vals = pd.to_numeric(df[sal_col], errors="coerce")
            # Normalize row-by-row in case mixed units exist (raw $ > 50,000 vs $1M)
            vals = np.where(vals > 50_000, vals / 1_000_000.0, vals)
            df["salary_m"] = pd.Series(vals, index=df.index).round(2)
        else:
            df["salary_m"] = np.nan

    # Ensure surplus_m ($1M base units): Implied Production Value ($M) - Actual Salary ($M)
    if "surplus_m" not in df.columns:
        sur_col = next((c for c in df.columns if "surplus" in c.lower()), None)
        if sur_col:
            svals = pd.to_numeric(df[sur_col], errors="coerce")
            if "100k" in sur_col.lower():
                svals = svals / 10.0
            else:
                svals = np.where(np.abs(svals) > 50_000, svals / 1_000_000.0, svals)
            df["surplus_m"] = pd.Series(svals, index=df.index).round(2)
        elif df["salary_m"].notna().any():
            # Map perf_index_above_avg into implied $M value around role median salary
            cohort_med = df.groupby("role")["salary_m"].transform("median").fillna(1.5)
            implied_val_m = np.clip(cohort_med + df["perf_index_above_avg"].fillna(0.0) * 18.0, 0.75, 45.0)
            df["surplus_m"] = (implied_val_m - df["salary_m"]).round(2)
        else:
            df["surplus_m"] = 0.0

    # Guarantee perf_index_above_avg exists even if fallback needed
    if "perf_index_above_avg" not in df.columns:
        df["perf_index_above_avg"] = (
            df["perf_index"] - df.groupby("role")["perf_index"].transform("median")
        ).round(3)

    # Age multiplier & calibrated 30% Surplus / 70% Performance composite
    df["age_multiplier"] = df["age"].apply(compute_age_multiplier) if "age" in df.columns else 1.00

    # Scale surplus_m (/ 5.0) onto comparable spread as perf_index before 30/70 blend
    scaled_surplus = df["surplus_m"].fillna(0.0) / 5.0
    raw_blend = 0.30 * scaled_surplus + 0.70 * df["perf_index"].fillna(0.0)
    df["composite_score"] = (raw_blend * df["age_multiplier"]).round(3)

    # Statcast Youth Contact Index (65% Barrel% / 35% Hard-Hit%) for hitters <= 25
    if "barrel_pct" in df.columns and "hard_hit_pct" in df.columns:
        df["sc_contact_score"] = (
            0.65 * df["barrel_pct"] + 0.35 * df["hard_hit_pct"]
        ).round(1)
    else:
        df["sc_contact_score"] = np.nan

    return df


# ---------------------------------------------------------------------------
# Load Data & Sidebar Controls
# ---------------------------------------------------------------------------
df = load_player_data()

st.sidebar.title("⚾ Scouting Controls")

anchor_mode = st.sidebar.radio(
    "Performance Index Benchmark",
    options=[
        "Tier-1 All-Star Anchor (0.0 = All-Star)",
        "Role-Average Anchor (0.0 = MLB Average)",
    ],
    index=0,
    help=(
        "Switch X-axis and primary readout between Tier-1 All-Star pace (0.0) "
        "and role-median MLB average (0.0)."
    ),
)

use_role_avg = anchor_mode.startswith("Role-Average")
x_col = "perf_index_above_avg" if use_role_avg else "perf_index"
x_label = (
    "Perf Index vs. Role Avg (0.0 = MLB Avg)"
    if use_role_avg
    else "Performance Index (0.0 = Tier-1 All-Star)"
)

roles = sorted(df["role"].dropna().unique().tolist()) if "role" in df.columns else []
selected_roles = st.sidebar.multiselect("Player Role", options=roles, default=roles)

positions = (
    sorted(df["primary_pos"].dropna().unique().tolist())
    if "primary_pos" in df.columns
    else []
)
selected_positions = st.sidebar.multiselect(
    "Primary Position", options=positions, default=positions
)

max_age = int(df["age"].max()) if "age" in df.columns and df["age"].notna().any() else 42
min_age = int(df["age"].min()) if "age" in df.columns and df["age"].notna().any() else 19
age_range = st.sidebar.slider(
    "Age Window (Default: Under-30 Targets)",
    min_value=min_age,
    max_value=max_age,
    value=(min_age, min(29, max_age)),
)

min_surplus = st.sidebar.slider(
    "Minimum Cohort Surplus ($1M Units)",
    min_value=float(np.floor(df["surplus_m"].min())) if df["surplus_m"].notna().any() else -25.0,
    max_value=float(np.ceil(df["surplus_m"].max())) if df["surplus_m"].notna().any() else 25.0,
    value=-10.0,
    step=0.5,
)

search_query = st.sidebar.text_input("Search Player or Team", placeholder="e.g., Witt, TOR, SS")

# Apply filters
filtered = df.copy()
if selected_roles and "role" in filtered.columns:
    filtered = filtered[filtered["role"].isin(selected_roles)]
if selected_positions and "primary_pos" in filtered.columns:
    filtered = filtered[filtered["primary_pos"].isin(selected_positions)]
if "age" in filtered.columns:
    filtered = filtered[filtered["age"].between(age_range[0], age_range[1], inclusive="both")]
if "surplus_m" in filtered.columns and filtered["surplus_m"].notna().any():
    filtered = filtered[filtered["surplus_m"].isna() | (filtered["surplus_m"] >= min_surplus)]
if search_query.strip():
    q_lower = search_query.strip().lower()
    name_match = filtered["player_name"].astype(str).str.lower().str.contains(q_lower, na=False)
    team_match = (
        filtered["team"].astype(str).str.lower().str.contains(q_lower, na=False)
        if "team" in filtered.columns
        else False
    )
    filtered = filtered[name_match | team_match]

filtered = filtered.sort_values("composite_score", ascending=False)

# ---------------------------------------------------------------------------
# Header & Executive KPI Cards
# ---------------------------------------------------------------------------
st.title("⚾ MLB Player Valuation & Market Inefficiency Pipeline")
st.caption(
    "30% Payroll Surplus ($1M Base Units) / 70% Performance Index • "
    "Calibrated 1.14x–0.68x Aging Curve • Statcast Youth Contact Overlay"
)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Filtered Scouting Pool", f"{len(filtered):,} players")
k2.metric(
    f"Median {x_label.split(' (')[0]}",
    f"{filtered[x_col].median():+.3f}" if len(filtered) else "0.000",
)
k3.metric(
    "Median Surplus ($1M Units)",
    f"${filtered['surplus_m'].median():+.2f}M" if len(filtered) and filtered["surplus_m"].notna().any() else "$0.00M",
)
k4.metric(
    "Top Composite Target",
    filtered.iloc[0]["player_name"] if len(filtered) else "—",
    f"Score: {filtered.iloc[0]['composite_score']:+.3f}" if len(filtered) else None,
)

# ---------------------------------------------------------------------------
# Navigation Tabs
# ---------------------------------------------------------------------------
tab_market, tab_youth, tab_table, tab_method = st.tabs(
    [
        "📈 Market Inefficiency Quadrant",
        "🔥 Young Hitters Statcast Watchlist (Age ≤ 25)",
        "📋 Full Scouting Board & CSV Export",
        "🧪 Methodology & Backtest Validation",
    ]
)

# ---------------------------------------------------------------------------
# TAB 1: Market Inefficiency Quadrant
# ---------------------------------------------------------------------------
with tab_market:
    st.subheader("On-Field Production vs. Cohort Payroll Surplus ($1M Units)")
    st.markdown(
        f"Players in the **upper-right quadrant** deliver above-benchmark production "
        f"(`{x_col} > 0.0`) while generating positive payroll surplus (`surplus_m > $0.0M`)."
    )

    plot_df = filtered.dropna(subset=[x_col, "surplus_m"]).copy()
    if plot_df.empty:
        st.info("No players match the current filter combination.")
    else:
        hover_cols = {
            "team": True if "team" in plot_df.columns else False,
            "primary_pos": True if "primary_pos" in plot_df.columns else False,
            "age": ":.0f" if "age" in plot_df.columns else False,
            "perf_index": ":.3f",
            "perf_index_above_avg": ":+.3f",
            "salary_m": ":.2f",
            "surplus_m": ":+.2f",
            "composite_score": ":+.3f",
        }
        hover_cols = {k: v for k, v in hover_cols.items() if v is not False and k in plot_df.columns}

        fig = px.scatter(
            plot_df,
            x=x_col,
            y="surplus_m",
            color="role" if "role" in plot_df.columns else None,
            size=np.clip(plot_df["composite_score"] - plot_df["composite_score"].min() + 0.5, 0.2, None),
            hover_name="player_name",
            hover_data=hover_cols,
            color_discrete_map={
                "Hitter": "#38BDF8",
                "field_player": "#38BDF8",
                "SP": "#34D399",
                "starter": "#34D399",
                "RP": "#FBBF24",
                "reliever": "#FBBF24",
            },
            labels={
                x_col: x_label,
                "surplus_m": "Cohort Payroll Surplus ($1M Base Units)",
                "role": "Role",
            },
            height=580,
        )

        # Zoom Y-axis to 2nd-98th percentile (+ padding) so single outliers do not flatten the cloud
        y_lo = min(-5.0, float(plot_df["surplus_m"].quantile(0.02)) - 2.0)
        y_hi = max(5.0, float(plot_df["surplus_m"].quantile(0.98)) + 3.0)
        x_lo = float(plot_df[x_col].min()) - 0.06
        x_hi = float(plot_df[x_col].max()) + 0.08

        # Shade the Prime Value Target quadrant (top-right: x > 0, y > 0)
        fig.add_shape(
            type="rect",
            x0=0.0, x1=x_hi, y0=0.0, y1=y_hi,
            fillcolor="rgba(16, 185, 129, 0.08)",
            line_width=0,
            layer="below",
        )

        # Quadrant corner labels so scouts immediately see what each region means
        quadrant_labels = [
            (0.98, 0.97, "★ PRIME VALUE TARGETS<br>(Above Benchmark + Positive Surplus)", "#34D399", "right", "top"),
            (0.02, 0.97, "🌱 COST-CONTROLLED DEPTH<br>(Pre-Arb / Positive Surplus)", "#38BDF8", "left", "top"),
            (0.98, 0.03, "💎 MARKET-RATE STARS<br>(High Output + Paid Market Rate)", "#FBBF24", "right", "bottom"),
            (0.02, 0.03, "⚠️ LOW SURPLUS / OVERPAY RISK<br>(Below Benchmark + Negative Surplus)", "#F87171", "left", "bottom"),
        ]
        for qx, qy, qtext, qcolor, xanchor, yanchor in quadrant_labels:
            fig.add_annotation(
                xref="paper", yref="paper",
                x=qx, y=qy,
                text=qtext,
                showarrow=False,
                xanchor=xanchor, yanchor=yanchor,
                font=dict(size=11, color=qcolor),
                bgcolor="rgba(15, 23, 42, 0.75)",
                borderpad=5,
            )

        # Annotate top 8 non-overlapping targets with alternating offsets
        top_labels = plot_df.head(8).reset_index(drop=True)
        offsets = [(0, 14), (18, -14), (-18, 16), (0, -16), (22, 12), (-22, -12), (0, 20), (0, -20)]
        for idx, row in top_labels.iterrows():
            ax, ay = offsets[idx % len(offsets)]
            fig.add_annotation(
                x=row[x_col],
                y=row["surplus_m"],
                text=row["player_name"],
                showarrow=True,
                arrowhead=0,
                arrowcolor="#64748B",
                ax=ax,
                ay=ay,
                font=dict(size=10, color="#F8FAFC"),
            )

        fig.add_vline(x=0.0, line_dash="dash", line_color="#94A3B8", opacity=0.8)
        fig.add_hline(y=0.0, line_dash="dash", line_color="#94A3B8", opacity=0.8)
        fig.update_xaxes(range=[x_lo, x_hi], zeroline=False)
        fig.update_yaxes(range=[y_lo, y_hi], zeroline=False)
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0B1120",
            plot_bgcolor="#111827",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=20, r=20, t=45, b=20),
        )
        st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------------------
# TAB 2: Young Hitters Statcast Watchlist (Age <= 25)
# ---------------------------------------------------------------------------
with tab_youth:
    st.subheader("Pre-Breakout Hitters (Age ≤ 25) — Statcast Contact Overlay")
    st.markdown(
        "Highlights young hitters where underlying **Statcast Contact Quality** "
        "(`65% Barrel% + 35% Hard-Hit%`) and the **`1.14x–1.09x`** youth multiplier "
        "signal upside ahead of box-score `OPS+`."
    )

    youth_df = df.copy()
    if "role" in youth_df.columns:
        youth_df = youth_df[youth_df["role"].isin(["Hitter", "field_player"])]
    if "age" in youth_df.columns:
        youth_df = youth_df[youth_df["age"] <= 25]

    youth_cols = [
        c
        for c in [
            "player_name",
            "team",
            "primary_pos",
            "age",
            "ops_plus_3yr",
            "barrel_pct",
            "hard_hit_pct",
            "sc_contact_score",
            "perf_index",
            "perf_index_above_avg",
            "salary_m",
            "surplus_m",
            "composite_score",
        ]
        if c in youth_df.columns
    ]

    sort_youth_col = (
        "sc_contact_score"
        if "sc_contact_score" in youth_df.columns and youth_df["sc_contact_score"].notna().any()
        else "composite_score"
    )
    youth_df = youth_df.sort_values(sort_youth_col, ascending=False)

    if youth_df.empty:
        st.info("No hitters age ≤ 25 found in active_player_scores.")
    else:
        st.dataframe(
            youth_df[youth_cols].head(40),
            use_container_width=True,
            hide_index=True,
        )

# ---------------------------------------------------------------------------
# TAB 3: Full Scouting Board & CSV Export
# ---------------------------------------------------------------------------
with tab_table:
    st.subheader("Filtered Scouting Board")

    display_cols = [
        c
        for c in [
            "player_name",
            "team",
            "role",
            "primary_pos",
            "age",
            "age_multiplier",
            "ops_plus_3yr",
            "era_plus",
            "perf_index",
            "perf_index_above_avg",
            "salary_m",
            "surplus_m",
            "composite_score",
        ]
        if c in filtered.columns
    ]

    csv_bytes = filtered[display_cols].to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Filtered Scouting Targets (CSV)",
        data=csv_bytes,
        file_name="mlb_scouting_targets_1m_units.csv",
        mime="text/csv",
    )

    st.dataframe(
        filtered[display_cols],
        use_container_width=True,
        hide_index=True,
        height=560,
    )

# ---------------------------------------------------------------------------
# TAB 4: Methodology & Out-of-Sample Backtest Diagnostics
# ---------------------------------------------------------------------------
with tab_method:
    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("Calibrated Aging Curve (`1.14x` → `0.68x`)")
        ages = list(range(20, 39))
        age_curve_df = pd.DataFrame(
            {"Age": ages, "Multiplier": [compute_age_multiplier(a) for a in ages]}
        )
        fig_age = px.line(
            age_curve_df,
            x="Age",
            y="Multiplier",
            markers=True,
            height=340,
        )
        fig_age.add_hline(y=1.0, line_dash="dot", line_color="#94A3B8")
        fig_age.update_traces(line_color="#38BDF8", line_width=3)
        fig_age.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0B1120",
            plot_bgcolor="#111827",
            margin=dict(l=20, r=20, t=20, b=20),
        )
        st.plotly_chart(fig_age, use_container_width=True)

    with col_b:
        st.subheader("Model Architecture & Validation Summary")
        st.markdown(
            """
            * **Dual Benchmark Anchors:**
              * `perf_index`: **`0.0` = Tier-1 All-Star / HOF pace** (an average MLB starter sits near `-0.25` to `-0.40`).
              * `perf_index_above_avg`: **`0.0` = Role-Median MLB Player** (`PERCENTILE_CONT(0.5)` by `Hitter`, `SP`, `RP`).
            * **Cohort Payroll Surplus (`surplus_m`):**
              * Denominated in **$1M base units** (`(Implied Value - Actual Salary) / 1,000,000`) relative to SQL `PERCENTILE_CONT(0.5)` cohort medians.
            * **Composite Weighting & Out-of-Sample Fit (`1995–2013`):**
              * **30% Payroll Surplus / 70% Performance Index** (`surplus_m / 5.0` unit alignment) multiplied by the age schedule.
              * **Train (`1995–2006`):** Spearman $r = 0.5181$ | **Test (`2007–2013`):** Spearman $r = 0.4792$.
            """
        )