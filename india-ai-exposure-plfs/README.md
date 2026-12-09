# Generative AI Occupational Exposure and Earnings Inequality in India

**Empirical Evidence from PLFS 2023–24 and ILO 2025 Task-Based Scores**  
**Author:** Vaishant Bedi (MA Economics, Azim Premji University, Bengaluru)  
**Stack:** Python (`pandas`, `numpy`, `scipy`) & R (300-DPI graphics)

---

## Executive Summary & Key Findings

Combining unit-level Indian labor force microdata (**MoSPI PLFS 2023–24**: 101,920 households, 418,159 individuals, **157,790 working-age employed workers** representing **445.31 million Indian workers** across **744 districts**) with the **ILO 2025 Generative AI Occupational Exposure Index** (Gmyrek, Berg & Bescond, 2025; **127 / 127 = 100.0% 3-digit NCO-2015 ↔ ISCO-08 exact match**), this project quantifies which segments of India's workforce are most exposed to generative AI and estimates the within-industry earnings gradient of AI exposure.

1. **Aggregate exposure is modest, but concentration is extreme:** Across India's 445.3M working-age workforce, **5.37%** (~23.9M workers) work in high-exposure occupations (ILO 2025 3-digit score $\ge 0.40$). However, exposure jumps to **76.43%** in **IT, Finance & Communications**, **26.59%** among **Formal Salaried** workers (16.6× the informal rate of 1.60%), and **25.53%** among **Graduates & Above** (vs. 1.89% for Middle/Secondary).
2. **Bengaluru Urban is India's sharpest geographic outlier:** **28.70%** of Bengaluru Urban's workforce is in high-exposure occupations—**5.5× the rest of India (5.19%)**, **6.3× the rest of Karnataka (4.55%)**, and well above Delhi (17.58%) and Kerala (11.01%).
3. **Urban women face equal or slightly higher exposure at lower pay:** **13.31%** of urban female workers hold high-exposure roles versus **13.28%** of urban male workers, despite earning **30% less on average** (₹16,289 vs. ₹23,371/month), driven by concentration in clerical, administrative, and white-collar service roles.
4. **The within-industry earnings premium vanishes among formal graduates:** In MoSPI-weighted WLS regressions ($N = 130,626$, SEs clustered across 744 districts), a +1 SD increase in GenAI exposure carries a raw **+34.4%** earnings premium, which falls to **+7.94%** ($\beta = 0.0764$, $SE = 0.0049$, $R^2 = 0.500$) after adding demographics, education, State FE, and 2-digit NIC Industry FE. Strikingly, subgroup splits show the within-industry premium **nearly disappears for Formal Salaried (+0.83%, n.s.) and Graduate+ (+1.20%, n.s.) workers**, while remaining steep for **Informal (+11.42%)** and **Below-Graduate (+9.75%)** workers.

---

## Visual Highlights

### 1. Educational, Sectoral & Gender Gradient
![GenAI Exposure by Demographics](output/figures/fig1_exposure_by_demographics.png)

### 2. Geographic Concentration: Top States & Bengaluru Urban
![Geographic Concentration](output/figures/fig2_states_and_bengaluru_exposure.png)

### 3. Within-Industry Earnings Premium Across Subgroups (95% CI, District-Clustered)
![Earnings Gradient Heterogeneity](output/figures/fig3_earnings_premium_heterogeneity.png)

---

## Main Regression Results (Table 3: Weighted Log Monthly Earnings)

| Specification | $\hat{\beta}$ (`z_ai_2025`) | Clustered SE | Implied % Premium / SD | State FE | 2-Digit NIC FE | $R^2$ | $N$ | Clusters |
|---|---:|---:|---:|:---:|:---:|---:|---:|---:|
| (1) Bivariate WLS | 0.2953*** | (0.0086) | +34.36% | No | No | 0.1643 | 130,626 | 744 |
| (2) + Demographics & Emp. Status | 0.1827*** | (0.0067) | +20.05% | No | No | 0.3757 | 130,626 | 744 |
| (3) + Human Capital (Education) | 0.1003*** | (0.0047) | +10.55% | No | No | 0.4281 | 130,626 | 744 |
| **(4) + State & 2-Digit Industry FE (Preferred)** | **0.0764*** | **(0.0049)** | **+7.94%** | **Yes** | **Yes** | **0.5000** | **130,626** | **744** |
| (5) Regular Salaried Only + Formality + FE | 0.0153*** | (0.0050) | +1.54% | Yes | Yes | 0.5673 | 45,069 | 740 |

*Notes: MoSPI annual survey weights applied (`mult / (100 * no_qtr)` if `NSS == NSC`, else `mult / (200 * no_qtr)`). Standard errors clustered at the district level with Stata finite-sample adjustment. Robustness checks (winsorized 1%/99% earnings: +7.78%; unweighted OLS: +7.59%; ILO 2023 index: +2.56%; binary $\ge 0.40$ threshold: +4.45%) are in `output/tables/table4_heterogeneity_robustness.csv`.*

---

## Repository Architecture

```text
.
├── code/
│   ├── 00_master.py                  # Push-button master runner (relative paths only)
│   ├── 01_clean_microdata.py         # PLFS hhv1/perv1 ID assertions, annual weights, earnings
│   ├── 02_merge_ilo_exposure.py      # ILO 2025 ISCO-08 aggregation & 100% NCO-2015 merge
│   ├── 03_tables_and_regressions.py  # Summary stats, Bengaluru benchmark, FE WLS + clustered SEs
│   └── 04_figures.R                  # 300-DPI publication figures (base R, zero external deps)
├── data/
│   ├── raw/                          # Raw MoSPI PLFS & ILO files (excluded from git)
│   └── clean/                        # Generated analysis CSVs (excluded from git)
├── output/
│   ├── tables/                       # Tables 1–4 + 127-occupation crosswalk CSV
│   └── figures/                      # Three 300-DPI PNG figures
└── paper/
    └── research_brief.pdf            # 3-page empirical research brief
```

---

## How to Reproduce (Push-Button)

1. Download **PLFS 2023–24 Visit 1 CSVs** (`hhv1.csv`, `perv1.csv`) from MoSPI (`https://microdata.gov.in/NADA/index.php/catalog/213`) into `data/raw/CSV_data_PLFS_2023_2024/CSV_data_PLFS_2023_2024/`.
2. Download `Final_Scores_ISCO08_Gmyrek_et_al_2025.xlsx` from ILO (`https://github.com/pgmyrek/2025_GenAI_scores_ISCO08`) into `data/raw/`.
3. Run from the repository root:
   ```bash
   python code/00_master.py
   ```
   Every intermediate file, table, and 300-DPI figure regenerates automatically with zero hardcoded paths.
