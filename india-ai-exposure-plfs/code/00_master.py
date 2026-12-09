"""
00_master.py
------------
Push-button master script for:
  "Generative AI Occupational Exposure and Earnings Inequality in India:
   Evidence from PLFS 2023-24 and ILO 2025 Task-Based Scores"

Runs the entire empirical pipeline end-to-end using relative paths:
  1. 01_clean_microdata.py      -> Cleans PLFS 2023-24 hhv1 & perv1, computes annual weights
  2. 02_merge_ilo_exposure.py   -> Aggregates ILO 2025 scores & merges onto NCO-2015 (100% match)
  3. 03_tables_and_regressions.py -> Summary stats, Bengaluru/state profiles, FE WLS + clustered SEs
  4. 04_figures.R               -> Generates 300-DPI publication figures (if Rscript is available)
"""

from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "code"


def run_step(cmd, label):
    print(f"\n{'=' * 70}\nRUNNING: {label}\n{'=' * 70}")
    subprocess.run(cmd, check=True, cwd=str(ROOT))


def main():
    py = sys.executable
    run_step([py, str(CODE / "01_clean_microdata.py")], "Step 1: Clean PLFS 2023-24 Microdata")
    run_step([py, str(CODE / "02_merge_ilo_exposure.py")], "Step 2: Merge ILO 2025 AI Exposure")
    run_step([py, str(CODE / "03_tables_and_regressions.py")], "Step 3: Tables, WLS Regressions & Robustness")

    rscript = shutil.which("Rscript")
    if not rscript:
        for cand in [r"C:\Program Files\R\R-4.6.2\bin\Rscript.exe"]:
            if Path(cand).exists():
                rscript = cand
                break

    if rscript:
        run_step([rscript, str(CODE / "04_figures.R")], "Step 4: Generate 300-DPI Figures (R)")
    else:
        print("\nNote: Rscript not found on PATH; run code/04_figures.R in RStudio to regenerate PNG figures.")

    print("\nFull pipeline completed cleanly.")


if __name__ == "__main__":
    main()
