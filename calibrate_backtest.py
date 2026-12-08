import os
import subprocess
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "backtest_results_1995_2013.csv")
OUT_SUMMARY = os.path.join(BASE_DIR, "backtest_calibration_summary.csv")

AGE_SCHEDULES = {
    "flat_1.00": lambda a: 1.00,
    "baseline_current": lambda a: (
        1.12 if a <= 24 else 1.06 if a <= 26 else 1.00 if a <= 29 else 0.93 if a <= 31 else 0.85 if a <= 33 else 0.75
    ),
    "steeper_aging": lambda a: (
        1.14 if a <= 24 else 1.07 if a <= 26 else 1.00 if a <= 29 else 0.90 if a <= 31 else 0.80 if a <= 33 else 0.68
    ),
    "gentler_aging": lambda a: (
        1.10 if a <= 24 else 1.05 if a <= 26 else 1.00 if a <= 29 else 0.95 if a <= 31 else 0.90 if a <= 33 else 0.82
    ),
}


def ensure_backtest_csv() -> pd.DataFrame:
    if not os.path.isfile(CSV_PATH):
        print("backtest_results_1995_2013.csv not found; running backtest_age_curve.py first...")
        subprocess.run([sys.executable, os.path.join(BASE_DIR, "backtest_age_curve.py")], check=True)
    df = pd.read_csv(CSV_PATH)
    # Reconstruct cohort-year surplus percentile from saved columns
    df["surplus_pct_yr"] = df.groupby(["yearID", "role"])["salary_surplus"].rank(pct=True) * 100.0
    return df


def score_schedule(df: pd.DataFrame, sched_fn, w_surplus: float) -> pd.Series:
    mult = df["age"].apply(sched_fn)
    adj_hof = ((df["hof_score"] + 2.5) * mult) - 2.5
    adj_hof_pct = df.groupby(["yearID", "role"])["adj_hof_score_tmp"].rank(pct=True) * 100.0 if "adj_hof_score_tmp" in df.columns else None
    tmp = df.assign(_adj_hof=adj_hof)
    hof_pct = tmp.groupby(["yearID", "role"])["_adj_hof"].rank(pct=True) * 100.0
    return w_surplus * df["surplus_pct_yr"] + (1.0 - w_surplus) * hof_pct


def run_calibration(df: pd.DataFrame) -> None:
    train = df[df["yearID"] <= 2006].copy()
    test = df[df["yearID"] >= 2007].copy()

    # 1. Grid-search surplus weight (w_surplus) on train split using baseline age curve
    weights = [round(x * 0.1, 2) for x in range(0, 11)]
    w_rows = []
    for w in weights:
        s_train = score_schedule(train, AGE_SCHEDULES["baseline_current"], w)
        r_train, _ = spearmanr(s_train, train["fwd_3yr_total_utility"])
        w_rows.append({"w_surplus": w, "w_hof": round(1.0 - w, 2), "train_spearman_r": round(r_train, 4)})

    w_df = pd.DataFrame(w_rows).sort_values("train_spearman_r", ascending=False)
    best_w = float(w_df.iloc[0]["w_surplus"])

    print("=== 1. SURPLUS vs. HOF WEIGHT GRID SEARCH (TRAIN: 1995–2006) ===")
    print(w_df.to_string(index=False))
    print(f"\nBest train surplus weight: {best_w:.2f} (current model uses 0.60)\n")

    # 2. Compare age-curve schedules at both current w=0.60 and best train weight
    sched_rows = []
    for name, fn in AGE_SCHEDULES.items():
        tr_idx = score_schedule(train, fn, 0.60)
        te_idx = score_schedule(test, fn, 0.60)
        full_idx = score_schedule(df, fn, 0.60)

        r_tr, _ = spearmanr(tr_idx, train["fwd_3yr_total_utility"])
        r_te, _ = spearmanr(te_idx, test["fwd_3yr_total_utility"])
        r_all, _ = spearmanr(full_idx, df["fwd_3yr_total_utility"])

        top10_mask = full_idx >= np.nanpercentile(full_idx, 90)
        hit_rate = (df.loc[top10_mask, "fwd_3yr_total_utility"] >= 75.0).mean() * 100.0
        avg_3yr_val = df.loc[top10_mask, "fwd_3yr_realized_value"].mean()

        sched_rows.append({
            "schedule": name,
            "train_r_95_06": round(r_tr, 4),
            "oos_test_r_07_13": round(r_te, 4),
            "full_r_95_13": round(r_all, 4),
            "top10_hit_rate_pct": round(hit_rate, 1),
            "top10_avg_3yr_val": round(avg_3yr_val, 2),
        })

    s_df = pd.DataFrame(sched_rows)
    s_df.to_csv(OUT_SUMMARY, index=False)
    print("=== 2. AGE-CURVE SCHEDULE COMPARISON (w_surplus = 0.60) ===")
    print(s_df.to_string(index=False))
    print(f"\nSaved calibration table to {OUT_SUMMARY}")


if __name__ == "__main__":
    bt_df = ensure_backtest_csv()
    run_calibration(bt_df)
