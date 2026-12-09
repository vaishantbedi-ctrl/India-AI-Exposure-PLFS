"""
02_merge_ilo_exposure.py
------------------------
Aggregates the ILO 2025 Generative AI Occupational Exposure dataset
(Gmyrek, Berg & Bescond, ILO Working Paper 140 / 2025) from task-level
ISCO-08 4-digit codes to ISCO-08 3-digit minor groups, merges onto PLFS
2023-24 NCO-2015 3-digit occupation codes, verifies a 100% match rate,
and saves the final analysis dataset.
"""

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_ILO = ROOT / "data" / "raw" / "Final_Scores_ISCO08_Gmyrek_et_al_2025.xlsx"
CLEAN_DIR = ROOT / "data" / "clean"
TABLES_DIR = ROOT / "output" / "tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print("Loading cleaned PLFS workers and ILO 2025 GenAI exposure scores...")
    wk = pd.read_csv(CLEAN_DIR / "plfs_workers_clean.csv", dtype={"nco3": str, "district_id": str})
    ilo = pd.read_excel(RAW_ILO)

    # Standardize ISCO-08 4-digit and roll up to 3-digit minor group
    ilo["isco4"] = ilo["ISCO_08"].astype(str).str.strip().str.zfill(4)
    ilo["isco3"] = ilo["isco4"].str[:3]

    # Exposure gradient indicator (ILO 2025 Exposed Gradients 1-4 vs Not/Minimal Exposed)
    ilo["is_exposed_task"] = ilo["potential25"].str.startswith("Exposed", na=False).astype(float)
    ilo["is_high_exposed_task"] = ilo["potential25"].isin(
        ["Exposed: Gradient 3", "Exposed: Gradient 4"]
    ).astype(float)

    # First aggregate to 4-digit occupation mean (matching ILO paper unit), then
    # equal-weight average across 4-digit occupations within each 3-digit minor group
    ilo_4d = ilo.groupby(["isco3", "isco4"], as_index=False).agg(
        occ_score_2025=("score_2025", "mean"),
        occ_score_2023=("score_2023", "mean"),
        occ_sd_2025=("score_2025", "std"),
        occ_exposed_share=("is_exposed_task", "mean"),
        occ_high_exp_share=("is_high_exposed_task", "mean"),
        label1d=("label1d", "first"),
        n_tasks=("taskID", "count"),
    )

    ilo_3d = ilo_4d.groupby("isco3", as_index=False).agg(
        ai_score_2025=("occ_score_2025", "mean"),
        ai_score_2023=("occ_score_2023", "mean"),
        ai_sd_2025=("occ_sd_2025", "mean"),
        exposed_share_2025=("occ_exposed_share", "mean"),
        high_exposed_share_2025=("occ_high_exp_share", "mean"),
        isco_major_group=("label1d", "first"),
        n_isco4_groups=("isco4", "nunique"),
        n_tasks=("n_tasks", "sum"),
    )

    assert ilo_3d["isco3"].duplicated().sum() == 0, "Duplicate 3-digit ISCO codes!"

    # Merge onto PLFS workers via 3-digit NCO-2015 == ISCO-08
    merged = wk.merge(ilo_3d, left_on="nco3", right_on="isco3", how="left", validate="many_to_one")
    match_rate = 100.0 * merged["ai_score_2025"].notna().mean()
    n_codes_plfs = wk["nco3"].nunique()
    n_codes_matched = merged.loc[merged["ai_score_2025"].notna(), "nco3"].nunique()
    print(f"  Occupation crosswalk match rate: {match_rate:.2f}% "
          f"({n_codes_matched}/{n_codes_plfs} 3-digit NCO-2015 codes matched)")
    assert match_rate == 100.0, "Unmatched NCO-2015 codes found!"

    # Construct standardized AI exposure score (weighted mean 0, weighted SD 1)
    # and binary High-Exposure indicator (top quartile / score >= 0.40)
    w = merged["weight"].to_numpy()
    x = merged["ai_score_2025"].to_numpy()
    w_mean = np.average(x, weights=w)
    w_sd = np.sqrt(np.average((x - w_mean) ** 2, weights=w))
    merged["z_ai_2025"] = (merged["ai_score_2025"] - w_mean) / w_sd

    x23 = merged["ai_score_2023"].to_numpy()
    w_mean23 = np.average(x23, weights=w)
    w_sd23 = np.sqrt(np.average((x23 - w_mean23) ** 2, weights=w))
    merged["z_ai_2023"] = (merged["ai_score_2023"] - w_mean23) / w_sd23

    # ILO exposure buckets (score >= 0.40 corresponds to Exposed Gradient 1-4 threshold)
    merged["high_ai_exposure"] = (merged["ai_score_2025"] >= 0.40).astype(int)
    merged["very_high_ai_exposure"] = (merged["ai_score_2025"] >= 0.55).astype(int)

    # Save crosswalk summary & final analysis dataset
    ilo_3d.sort_values("ai_score_2025", ascending=False).to_csv(
        TABLES_DIR / "appendix_ilo_3digit_crosswalk.csv", index=False
    )
    out_path = CLEAN_DIR / "analysis_final.csv"
    merged.to_csv(out_path, index=False)
    print(f"  Weighted mean GenAI exposure (2025): {w_mean:.4f} (SD = {w_sd:.4f})")
    print(f"  Share of Indian workforce in high-exposure occupations (>=0.40): "
          f"{100 * np.average(merged['high_ai_exposure'], weights=w):.2f}%")
    print(f"  Saved final analysis dataset -> {out_path} ({len(merged):,} rows)")


if __name__ == "__main__":
    main()
