"""
01_clean_microdata.py
---------------------
Imports raw MoSPI PLFS 2023-24 Household (hhv1.csv) and Person (perv1.csv)
microdata, verifies composite primary keys (zero duplicates), performs a
1-to-many household-to-person merge, computes official MoSPI annual survey
weights, and constructs clean analysis variables for working-age (15-64)
employed individuals in India.

All paths are relative to the repository root (Gentzkow & Shapiro standard).
Raw files in data/raw/ are never modified.
"""

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_PLFS = ROOT / "data" / "raw" / "CSV_data_PLFS_2023_2024" / "CSV_data_PLFS_2023_2024"
CLEAN_DIR = ROOT / "data" / "clean"
CLEAN_DIR.mkdir(parents=True, exist_ok=True)

# Official MoSPI State/UT numeric codes (Census 2011 / PLFS 2023-24)
STATE_NAMES = {
    1: "Jammu & Kashmir", 2: "Himachal Pradesh", 3: "Punjab", 4: "Chandigarh",
    5: "Uttarakhand", 6: "Haryana", 7: "Delhi", 8: "Rajasthan", 9: "Uttar Pradesh",
    10: "Bihar", 11: "Sikkim", 12: "Arunachal Pradesh", 13: "Nagaland", 14: "Manipur",
    15: "Mizoram", 16: "Tripura", 17: "Meghalaya", 18: "Assam", 19: "West Bengal",
    20: "Jharkhand", 21: "Odisha", 22: "Chhattisgarh", 23: "Madhya Pradesh",
    24: "Gujarat", 25: "DNH & Daman Diu", 27: "Maharashtra", 28: "Andhra Pradesh",
    29: "Karnataka", 30: "Goa", 31: "Lakshadweep", 32: "Kerala", 33: "Tamil Nadu",
    34: "Puducherry", 35: "Andaman & Nicobar", 36: "Telangana", 37: "Ladakh",
}


def main():
    print("Loading raw PLFS 2023-24 Visit 1 files...")
    hh = pd.read_csv(RAW_PLFS / "hhv1.csv", low_memory=False)
    per = pd.read_csv(RAW_PLFS / "perv1.csv", low_memory=False)
    print(f"  hhv1 rows:  {len(hh):,}")
    print(f"  perv1 rows: {len(per):,}")

    # 1. Construct composite household key and assert uniqueness
    hh_key_h = ["qtr_hhv1", "visit_hhv1", "b1q3_hhv1", "state_hhv1",
                "distcode_hhv1", "b1q1_hhv1", "b1q13_hhv1", "b1q14_hhv1", "b1q15_hhv1"]
    hh_key_p = ["qtr_perv1", "visit_perv1", "b1q3_perv1", "state_perv1",
                "distcode_perv1", "b1q1_perv1", "b1q13_perv1", "b1q14_perv1", "b1q15_perv1"]

    assert hh.duplicated(subset=hh_key_h).sum() == 0, "Duplicate households in hhv1!"
    assert per.duplicated(subset=hh_key_p + ["b4q1_perv1"]).sum() == 0, "Duplicate persons in perv1!"

    hh["hh_id"] = hh[hh_key_h].astype(str).agg("_".join, axis=1)
    per["hh_id"] = per[hh_key_p].astype(str).agg("_".join, axis=1)
    per["person_id"] = per["hh_id"] + "_" + per["b4q1_perv1"].astype(str)

    # 2. Merge household-level attributes (social group, religion, HH size, UMPCE)
    hh_keep = hh[["hh_id", "b3q1_hhv1", "b3q3_hhv1", "b3q4_hhv1", "b3q5pt6_hhv1"]].rename(
        columns={
            "b3q1_hhv1": "hh_size",
            "b3q3_hhv1": "religion",
            "b3q4_hhv1": "social_group",
            "b3q5pt6_hhv1": "hh_monthly_exp",
        }
    )
    df = per.merge(hh_keep, on="hh_id", how="left", validate="many_to_one")
    match_pct = 100.0 * df["hh_size"].notna().mean()
    print(f"  HH-to-Person merge rate: {match_pct:.2f}% ({len(df):,} persons)")
    assert match_pct == 100.0, "Unmatched persons in household merge!"

    # 3. Official MoSPI PLFS annual survey weight formula
    #    w = mult / (100 * no_qtr) if NSS == NSC else mult / (200 * no_qtr)
    df["weight"] = np.where(
        df["NSS_perv1"] == df["NSC_perv1"],
        df["mult_perv1"] / (100.0 * df["no_qtr_perv1"]),
        df["mult_perv1"] / (200.0 * df["no_qtr_perv1"]),
    )
    assert (df["weight"] > 0).all(), "Non-positive survey weights detected!"
    print(f"  Weighted all-India population check: {df['weight'].sum() / 1e6:.2f} million")

    # 4. Filter to working-age (15-64) employed workers (Principal Activity Status 11-51)
    #    11: Own-account worker, 12: Employer, 21: Unpaid family helper,
    #    31: Regular wage/salaried, 41/51: Casual wage labor
    employed_codes = [11, 12, 21, 31, 41, 51]
    wk = df[
        df["b5pt1q3_perv1"].isin(employed_codes)
        & df["b4q6_perv1"].between(15, 64)
        & df["b5pt1q6_perv1"].notna()
    ].copy()
    print(f"  Working-age (15-64) employed sample: {len(wk):,} workers "
          f"(weighted: {wk['weight'].sum() / 1e6:.2f} million)")

    # 5. Construct clean demographic, geography, and labor variables
    wk["state_code"] = wk["state_perv1"].astype(int)
    wk["state_name"] = wk["state_code"].map(STATE_NAMES).fillna("Other")
    wk["dist_code"] = wk["distcode_perv1"].astype(int)
    wk["district_id"] = wk["state_code"].astype(str).str.zfill(2) + "_" + wk["dist_code"].astype(str).str.zfill(2)
    wk["bengaluru_urban"] = ((wk["state_code"] == 29) & (wk["dist_code"] == 18)).astype(int)

    wk["urban"] = (wk["b1q3_perv1"] == 2).astype(int)
    wk["female"] = (wk["b4q5_perv1"] == 2).astype(int)
    wk["age"] = wk["b4q6_perv1"].astype(float)
    wk["age_sq"] = wk["age"] ** 2
    wk["edu_years"] = wk["b4q10_perv1"].astype(float)

    # General education grouping (b4q8_perv1: 1=Illiterate, 2-6=Up to Primary,
    # 7=Middle, 8=Secondary, 10-11=Higher Sec/Diploma, 12=Graduate, 13=Postgrad+)
    edu_code = wk["b4q8_perv1"]
    wk["edu_group"] = np.select(
        [
            edu_code == 1,
            edu_code.isin([2, 3, 4, 5, 6]),
            edu_code.isin([7, 8]),
            edu_code.isin([10, 11]),
            edu_code.isin([12, 13]),
        ],
        [
            "Not Literate",
            "Up to Primary",
            "Middle / Secondary",
            "Higher Sec / Diploma",
            "Graduate & Above",
        ],
        default="Other",
    )
    wk["graduate_plus"] = edu_code.isin([12, 13]).astype(int)

    # Social group (b3q4_hhv1: 1=ST, 2=SC, 3=OBC, 9=General/Others)
    wk["social_group_label"] = wk["social_group"].map({1: "ST", 2: "SC", 3: "OBC", 9: "General"}).fillna("Other")

    # Employment status
    st = wk["b5pt1q3_perv1"]
    wk["emp_status"] = np.select(
        [st.isin([11, 12]), st == 21, st == 31, st.isin([41, 51])],
        ["Self-Employed", "Unpaid Family Helper", "Regular Salaried", "Casual Labor"],
        default="Other",
    )

    # Formal employment indicator (NSSO convention for salaried workers:
    # eligible for paid leave OR social security benefits OR written job contract > 1 yr)
    has_contract = wk["b5pt1q11_perv1"].isin([2, 3, 4])
    has_paid_leave = wk["b5pt1q12_perv1"] == 1
    has_soc_sec = wk["b5pt1q13_perv1"].isin([1, 2, 3, 4, 5, 6, 7])
    wk["formal_job"] = ((st == 31) & (has_contract | has_paid_leave | has_soc_sec)).astype(int)

    # Industry (NIC-2008 5-digit -> 2-digit and broad sector)
    wk["nic5"] = wk["b5pt1q5_perv1"].fillna(0).astype(int).astype(str).str.zfill(5)
    wk["nic2"] = wk["nic5"].str[:2].astype(int)
    wk["broad_sector"] = np.select(
        [
            wk["nic2"].between(1, 3),
            wk["nic2"].between(5, 39),
            wk["nic2"].between(41, 43),
            wk["nic2"].between(45, 56),
            wk["nic2"].between(58, 66),
            wk["nic2"].between(68, 99),
        ],
        [
            "Agriculture & Allied",
            "Mining, Manufacturing & Utilities",
            "Construction",
            "Trade, Transport & Hospitality",
            "IT, Finance & Communications",
            "Public Admin, Education, Health & Other Services",
        ],
        default="Other",
    )

    # Occupation (NCO-2015 3-digit code -> aligns 1-to-1 with ISCO-08 3-digit)
    wk["nco3"] = wk["b5pt1q6_perv1"].astype(int).astype(str).str.zfill(3)

    # Unified monthly earnings (INR):
    # - Regular salaried (31): b6q9_perv1 (preceding calendar month)
    # - Self-employed (11, 12): b6q10_perv1 (gross earnings last 30 days)
    # - Casual labor (41, 51): 7-day casual earnings * (30 / 7)
    # - Unpaid helpers (21): NA (excluded from earnings regressions)
    casual_cols = [c for c in wk.columns if "b6q9_3pt" in c or "b6q9_act2_3pt" in c]
    wk_casual_7d = wk[casual_cols].fillna(0).sum(axis=1)
    wk["monthly_earnings"] = np.where(
        st == 31,
        np.where(wk["b6q9_perv1"] > 0, wk["b6q9_perv1"], np.nan),
        np.where(
            st.isin([11, 12]),
            np.where(wk["b6q10_perv1"] > 0, wk["b6q10_perv1"], np.nan),
            np.where(
                st.isin([41, 51]),
                np.where(wk_casual_7d > 0, wk_casual_7d * (30.0 / 7.0), np.nan),
                np.nan,
            ),
        ),
    )
    wk["log_earnings"] = np.log(wk["monthly_earnings"])

    # Weekly hours worked (Block 6 daily activity 1 hours)
    hr_cols = [c for c in wk.columns if "b6q6_3pt" in c]
    wk["weekly_hours"] = wk[hr_cols].fillna(0).sum(axis=1)

    keep_cols = [
        "person_id", "hh_id", "qtr_perv1", "weight", "state_code", "state_name",
        "dist_code", "district_id", "bengaluru_urban", "urban", "female", "age", "age_sq",
        "edu_years", "edu_group", "graduate_plus", "social_group_label", "hh_size",
        "hh_monthly_exp", "emp_status", "formal_job", "nic2", "broad_sector", "nco3",
        "monthly_earnings", "log_earnings", "weekly_hours",
    ]
    out_path = CLEAN_DIR / "plfs_workers_clean.csv"
    wk[keep_cols].to_csv(out_path, index=False)
    print(f"  Saved cleaned worker microdata -> {out_path} ({len(wk):,} rows, "
          f"{wk['monthly_earnings'].notna().sum():,} with positive monthly earnings)")


if __name__ == "__main__":
    main()
