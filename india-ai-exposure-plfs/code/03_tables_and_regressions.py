"""
03_tables_and_regressions.py
----------------------------
Computes weighted summary statistics, subgroup GenAI exposure profiles
(including Bengaluru Urban vs. Rest of Karnataka vs. All-India), and
Weighted Least Squares (WLS) log-earnings regressions with multi-way
Fixed Effects and Stata-equivalent district-clustered standard errors.

Outputs:
  - output/tables/table1_summary_stats.csv
  - output/tables/table2_exposure_by_group.csv
  - output/tables/table3_wage_regressions.csv
  - output/tables/table4_heterogeneity_robustness.csv
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
CLEAN_PATH = ROOT / "data" / "clean" / "analysis_final.csv"
TABLES_DIR = ROOT / "output" / "tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)


def wmean(x, w):
    m = np.isfinite(x) & np.isfinite(w) & (w > 0)
    return float(np.average(x[m], weights=w[m]))


def wsd(x, w):
    m = np.isfinite(x) & np.isfinite(w) & (w > 0)
    mu = np.average(x[m], weights=w[m])
    return float(np.sqrt(np.average((x[m] - mu) ** 2, weights=w[m])))


def wls_cluster(df, y_col, x_cols, fe_cols=None, weight_col="weight", cluster_col="district_id"):
    """
    Exact WLS with absorbed/explicit fixed effects and Stata-equivalent
    cluster-robust standard errors:
        V_CR = (G / (G - 1)) * ((N - 1) / (N - K)) * (X'WX)^-1 [sum_g s_g s_g'] (X'WX)^-1
    where s_g = sum_{i in g} w_i * x_i * e_i.
    """
    fe_cols = fe_cols or []
    use_cols = list(dict.fromkeys([y_col] + x_cols + fe_cols + ([weight_col] if weight_col else []) + [cluster_col]))
    sub = df[use_cols].dropna().copy()

    y = sub[y_col].to_numpy(dtype=float)
    w = sub[weight_col].to_numpy(dtype=float) if weight_col else np.ones(len(sub), dtype=float)
    # Normalize weights to mean 1 for numerical stability (invariant for beta & CR-SE)
    w = w / np.mean(w)

    X_parts = [pd.Series(1.0, index=sub.index, name="const"), sub[x_cols].astype(float)]
    for fc in fe_cols:
        dum = pd.get_dummies(sub[fc].astype(str), prefix=fc, drop_first=True, dtype=float)
        X_parts.append(dum)
    X_df = pd.concat(X_parts, axis=1)

    # Drop any collinear / zero-variance columns
    keep_mask = [c == "const" or X_df[c].std() > 1e-12 for c in X_df.columns]
    X_df = X_df.loc[:, keep_mask]
    col_names = list(X_df.columns)
    X = X_df.to_numpy(dtype=float)

    N, K = X.shape
    sw = np.sqrt(w)
    Xw = X * sw[:, None]
    yw = y * sw

    # Solve via SVD/lstsq (numerically stable even with many FE dummies)
    beta, _, rank, _ = np.linalg.lstsq(Xw, yw, rcond=None)
    resid = y - X @ beta

    # Weighted R^2
    y_bar = np.average(y, weights=w)
    tss = np.sum(w * (y - y_bar) ** 2)
    rss = np.sum(w * resid ** 2)
    r2 = 1.0 - rss / tss

    # Pseudo-inverse of X'WX
    XtWX = Xw.T @ Xw
    XtWX_inv = np.linalg.pinv(XtWX)

    # Cluster meat matrix: group score vectors s_g = sum_{i in g} w_i * e_i * x_i
    clusters, inv_idx = np.unique(sub[cluster_col].astype(str).to_numpy(), return_inverse=True)
    G = len(clusters)
    we = (w * resid)[:, None] * X  # N x K

    # Fast grouped sum using np.add.at
    S = np.zeros((G, K), dtype=float)
    np.add.at(S, inv_idx, we)
    meat = S.T @ S

    dof_adj = (G / (G - 1.0)) * ((N - 1.0) / max(N - rank, 1))
    V = dof_adj * (XtWX_inv @ meat @ XtWX_inv)
    se = np.sqrt(np.maximum(np.diag(V), 0.0))

    res_map = {}
    for i, name in enumerate(col_names):
        if name in x_cols or name == "const":
            t_stat = beta[i] / se[i] if se[i] > 0 else np.nan
            p_val = float(2.0 * stats.t.sf(abs(t_stat), df=max(G - 1, 1))) if np.isfinite(t_stat) else np.nan
            res_map[name] = {
                "beta": float(beta[i]),
                "se": float(se[i]),
                "t": float(t_stat),
                "p": p_val,
            }

    return {
        "params": res_map,
        "N": int(N),
        "G": int(G),
        "R2": float(r2),
        "K": int(rank),
    }


def make_table1(df):
    groups = [
        ("All Workers (15-64)", df),
        ("Urban", df[df["urban"] == 1]),
        ("Rural", df[df["urban"] == 0]),
        ("Male", df[df["female"] == 0]),
        ("Female", df[df["female"] == 1]),
        ("Formal Salaried", df[df["formal_job"] == 1]),
        ("Informal / Non-Formal", df[df["formal_job"] == 0]),
    ]
    rows = []
    for label, sub in groups:
        w = sub["weight"].to_numpy()
        earn_sub = sub[sub["monthly_earnings"].notna()]
        we = earn_sub["weight"].to_numpy()
        rows.append({
            "Group": label,
            "Unweighted_N": len(sub),
            "Weighted_Workers_Millions": round(w.sum() / 1e6, 2),
            "Mean_AI_Score_2025": round(wmean(sub["ai_score_2025"].to_numpy(), w), 4),
            "SD_AI_Score_2025": round(wsd(sub["ai_score_2025"].to_numpy(), w), 4),
            "High_Exposure_Share_Pct": round(100 * wmean(sub["high_ai_exposure"].to_numpy(), w), 2),
            "Very_High_Exposure_Pct": round(100 * wmean(sub["very_high_ai_exposure"].to_numpy(), w), 2),
            "Mean_Monthly_Earnings_INR": round(wmean(earn_sub["monthly_earnings"].to_numpy(), we), 0) if len(earn_sub) else np.nan,
            "Mean_Age": round(wmean(sub["age"].to_numpy(), w), 1),
            "Mean_Edu_Years": round(wmean(sub["edu_years"].to_numpy(), w), 2),
            "Graduate_Plus_Pct": round(100 * wmean(sub["graduate_plus"].to_numpy(), w), 2),
            "Female_Pct": round(100 * wmean(sub["female"].to_numpy(), w), 2),
            "Urban_Pct": round(100 * wmean(sub["urban"].to_numpy(), w), 2),
            "Formal_Job_Pct": round(100 * wmean(sub["formal_job"].to_numpy(), w), 2),
        })
    t1 = pd.DataFrame(rows)
    t1.to_csv(TABLES_DIR / "table1_summary_stats.csv", index=False)
    print("\n=== TABLE 1: Weighted Summary Statistics ===")
    print(t1[["Group", "Unweighted_N", "Weighted_Workers_Millions", "Mean_AI_Score_2025",
              "High_Exposure_Share_Pct", "Mean_Monthly_Earnings_INR"]].to_string(index=False))
    return t1


def make_table2(df):
    records = []

    def add_breakdown(dim_name, col_name, subset=None):
        sub_df = df if subset is None else subset
        total_w = sub_df["weight"].sum()
        for val, g in sub_df.groupby(col_name):
            w = g["weight"].to_numpy()
            es = g[g["monthly_earnings"].notna()]
            records.append({
                "Dimension": dim_name,
                "Category": str(val),
                "Unweighted_N": len(g),
                "Workforce_Share_Pct": round(100 * w.sum() / total_w, 2),
                "Mean_AI_Score_2025": round(wmean(g["ai_score_2025"].to_numpy(), w), 4),
                "High_Exposure_Pct": round(100 * wmean(g["high_ai_exposure"].to_numpy(), w), 2),
                "Very_High_Exposure_Pct": round(100 * wmean(g["very_high_ai_exposure"].to_numpy(), w), 2),
                "Mean_Monthly_Earnings_INR": round(wmean(es["monthly_earnings"].to_numpy(), es["weight"].to_numpy()), 0) if len(es) else np.nan,
            })

    add_breakdown("Education", "edu_group")
    add_breakdown("Employment Status", "emp_status")
    add_breakdown("Broad Industry Sector", "broad_sector")
    add_breakdown("Social Group", "social_group_label")

    # Urban x Gender intersection
    df = df.copy()
    df["urban_gender"] = np.where(df["urban"] == 1, "Urban", "Rural") + " - " + np.where(df["female"] == 1, "Female", "Male")
    add_breakdown("Urban x Gender", "urban_gender")

    # Geography benchmark: Bengaluru Urban vs Rest of Karnataka vs All-India
    df["geo_focus"] = np.select(
        [df["bengaluru_urban"] == 1, df["state_code"] == 29],
        ["Bengaluru Urban", "Rest of Karnataka"],
        default="Rest of India",
    )
    add_breakdown("Bengaluru Benchmark", "geo_focus")

    # Major States (weighted workforce >= 1 million)
    state_w = df.groupby("state_name")["weight"].sum()
    major_states = state_w[state_w >= 1e6].index
    add_breakdown("Major States", "state_name", subset=df[df["state_name"].isin(major_states)])

    t2 = pd.DataFrame(records)
    t2.to_csv(TABLES_DIR / "table2_exposure_by_group.csv", index=False)

    print("\n=== TABLE 2 HIGHLIGHTS: GenAI Exposure by Key Groups ===")
    for dim in ["Education", "Urban x Gender", "Bengaluru Benchmark", "Broad Industry Sector"]:
        print(f"\n--- {dim} ---")
        print(t2[t2["Dimension"] == dim][["Category", "Workforce_Share_Pct", "Mean_AI_Score_2025",
                                          "High_Exposure_Pct", "Mean_Monthly_Earnings_INR"]]
              .sort_values("High_Exposure_Pct", ascending=False).to_string(index=False))

    print("\n--- Top 10 Major States by High GenAI Exposure (%) ---")
    print(t2[t2["Dimension"] == "Major States"][["Category", "Unweighted_N", "Mean_AI_Score_2025",
                                                 "High_Exposure_Pct", "Mean_Monthly_Earnings_INR"]]
          .sort_values("High_Exposure_Pct", ascending=False).head(10).to_string(index=False))
    return t2


def make_table3_and_4(df):
    # Paid workers sample (positive monthly earnings)
    paid = df[df["log_earnings"].notna()].copy()

    # Construct explicit control dummies for regressions
    paid["is_salaried"] = (paid["emp_status"] == "Regular Salaried").astype(float)
    paid["is_casual"] = (paid["emp_status"] == "Casual Labor").astype(float)
    paid["is_st"] = (paid["social_group_label"] == "ST").astype(float)
    paid["is_sc"] = (paid["social_group_label"] == "SC").astype(float)
    paid["is_obc"] = (paid["social_group_label"] == "OBC").astype(float)
    paid["edu_primary"] = (paid["edu_group"] == "Up to Primary").astype(float)
    paid["edu_midsec"] = (paid["edu_group"] == "Middle / Secondary").astype(float)
    paid["edu_hs"] = (paid["edu_group"] == "Higher Sec / Diploma").astype(float)
    paid["edu_grad"] = (paid["edu_group"] == "Graduate & Above").astype(float)

    demo_cols = ["age", "age_sq", "female", "urban", "is_st", "is_sc", "is_obc", "is_salaried", "is_casual"]
    edu_cols = ["edu_years", "edu_primary", "edu_midsec", "edu_hs", "edu_grad"]

    specs = [
        ("(1) Bivariate WLS", paid, ["z_ai_2025"], [], "weight"),
        ("(2) + Demographics & Emp Status", paid, ["z_ai_2025"] + demo_cols, [], "weight"),
        ("(3) + Human Capital (Education)", paid, ["z_ai_2025"] + demo_cols + edu_cols, [], "weight"),
        ("(4) + State & 2-Digit Industry FE", paid, ["z_ai_2025"] + demo_cols + edu_cols, ["state_code", "nic2"], "weight"),
        ("(5) Salaried Only + Formality + FE", paid[paid["emp_status"] == "Regular Salaried"],
         ["z_ai_2025", "age", "age_sq", "female", "urban", "is_st", "is_sc", "is_obc", "formal_job"] + edu_cols,
         ["state_code", "nic2"], "weight"),
    ]

    t3_rows = []
    for name, s_df, xcols, fe, wcol in specs:
        res = wls_cluster(s_df, "log_earnings", xcols, fe_cols=fe, weight_col=wcol, cluster_col="district_id")
        p_ai = res["params"]["z_ai_2025"]
        p_fem = res["params"].get("female", {"beta": np.nan, "se": np.nan, "p": np.nan})
        p_urb = res["params"].get("urban", {"beta": np.nan, "se": np.nan, "p": np.nan})
        t3_rows.append({
            "Specification": name,
            "Beta_z_AI_2025": round(p_ai["beta"], 4),
            "SE_z_AI_2025": round(p_ai["se"], 4),
            "P_z_AI_2025": round(p_ai["p"], 6),
            "Implied_Pct_Premium_per_SD": round(100 * (np.exp(p_ai["beta"]) - 1), 2),
            "Beta_Female": round(p_fem["beta"], 4) if np.isfinite(p_fem["beta"]) else np.nan,
            "SE_Female": round(p_fem["se"], 4) if np.isfinite(p_fem["se"]) else np.nan,
            "Beta_Urban": round(p_urb["beta"], 4) if np.isfinite(p_urb["beta"]) else np.nan,
            "SE_Urban": round(p_urb["se"], 4) if np.isfinite(p_urb["se"]) else np.nan,
            "State_FE": "Yes" if "state_code" in fe else "No",
            "Industry_2d_FE": "Yes" if "nic2" in fe else "No",
            "R2": round(res["R2"], 4),
            "N": res["N"],
            "District_Clusters": res["G"],
        })
    t3 = pd.DataFrame(t3_rows)
    t3.to_csv(TABLES_DIR / "table3_wage_regressions.csv", index=False)
    print("\n=== TABLE 3: Weighted Log Monthly Earnings Regressions (District-Clustered SEs) ===")
    print(t3[["Specification", "Beta_z_AI_2025", "SE_z_AI_2025", "Implied_Pct_Premium_per_SD",
              "R2", "N", "District_Clusters"]].to_string(index=False))

    # Table 4: Heterogeneity & Robustness (based on preferred Spec 4 controls + State & NIC-2 FE)
    full_x = ["z_ai_2025"] + demo_cols + edu_cols
    t4_rows = []

    def run_row(group_type, label, s_df, xcols, fe, wcol="weight", ycol="log_earnings", key_x="z_ai_2025"):
        res = wls_cluster(s_df, ycol, xcols, fe_cols=fe, weight_col=wcol, cluster_col="district_id")
        p = res["params"][key_x]
        t4_rows.append({
            "Panel": group_type,
            "Subgroup_or_Check": label,
            "Beta_AI": round(p["beta"], 4),
            "SE_AI": round(p["se"], 4),
            "CI95_Low": round(p["beta"] - 1.96 * p["se"], 4),
            "CI95_High": round(p["beta"] + 1.96 * p["se"], 4),
            "P_Value": round(p["p"], 6),
            "Implied_Pct_Premium": round(100 * (np.exp(p["beta"]) - 1), 2),
            "R2": round(res["R2"], 4),
            "N": res["N"],
            "Clusters": res["G"],
        })

    # Panel A: Subgroup Heterogeneity
    run_row("Heterogeneity", "Male Workers", paid[paid["female"] == 0],
            [c for c in full_x if c != "female"], ["state_code", "nic2"])
    run_row("Heterogeneity", "Female Workers", paid[paid["female"] == 1],
            [c for c in full_x if c != "female"], ["state_code", "nic2"])
    run_row("Heterogeneity", "Urban Workers", paid[paid["urban"] == 1],
            [c for c in full_x if c != "urban"], ["state_code", "nic2"])
    run_row("Heterogeneity", "Rural Workers", paid[paid["urban"] == 0],
            [c for c in full_x if c != "urban"], ["state_code", "nic2"])
    run_row("Heterogeneity", "Graduate & Above", paid[paid["graduate_plus"] == 1],
            [c for c in full_x if c not in ["edu_primary", "edu_midsec", "edu_hs", "edu_grad"]], ["state_code", "nic2"])
    run_row("Heterogeneity", "Below Graduate", paid[paid["graduate_plus"] == 0],
            [c for c in full_x if c != "edu_grad"], ["state_code", "nic2"])
    run_row("Heterogeneity", "Formal Salaried", paid[paid["formal_job"] == 1],
            [c for c in full_x if c not in ["is_salaried", "is_casual"]], ["state_code", "nic2"])
    run_row("Heterogeneity", "Informal / Non-Formal", paid[paid["formal_job"] == 0],
            full_x, ["state_code", "nic2"])

    # Panel B: Robustness Checks
    # 1. ILO 2023 Scores instead of 2025
    run_row("Robustness", "ILO 2023 Exposure Index (z_ai_2023)", paid,
            ["z_ai_2023"] + demo_cols + edu_cols, ["state_code", "nic2"], key_x="z_ai_2023")
    # 2. Winsorized Earnings (1st / 99th pct)
    q01, q99 = paid["monthly_earnings"].quantile([0.01, 0.99])
    paid_w = paid.copy()
    paid_w["log_earn_win"] = np.log(paid_w["monthly_earnings"].clip(lower=q01, upper=q99))
    run_row("Robustness", "Winsorized Earnings (1% / 99%)", paid_w,
            full_x, ["state_code", "nic2"], ycol="log_earn_win")
    # 3. Unweighted OLS
    run_row("Robustness", "Unweighted OLS (No Survey Weights)", paid,
            full_x, ["state_code", "nic2"], wcol=None)
    # 4. Binary High-Exposure Indicator (score >= 0.40)
    run_row("Robustness", "Binary High-Exposure (>= 0.40)", paid,
            ["high_ai_exposure"] + demo_cols + edu_cols, ["state_code", "nic2"], key_x="high_ai_exposure")

    t4 = pd.DataFrame(t4_rows)
    t4.to_csv(TABLES_DIR / "table4_heterogeneity_robustness.csv", index=False)
    print("\n=== TABLE 4: Subgroup Heterogeneity & Robustness Checks ===")
    print(t4[["Panel", "Subgroup_or_Check", "Beta_AI", "SE_AI", "Implied_Pct_Premium", "N"]].to_string(index=False))
    return t3, t4


def main():
    df = pd.read_csv(CLEAN_PATH, dtype={"nco3": str, "district_id": str})
    print(f"Loaded final analysis dataset: {len(df):,} rows across {df['district_id'].nunique()} districts.")
    make_table1(df)
    make_table2(df)
    make_table3_and_4(df)


if __name__ == "__main__":
    main()
