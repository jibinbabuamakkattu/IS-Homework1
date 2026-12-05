# Journal

## 2026-12-05 - Step 1: chose and downloaded the example

- Chosen because it is a regression task related to chip design (my Master's topic).
- Downloaded the repository and fixed it at commit `6e431f3`.
- The repository ships trained model files (`.joblib`). They were moved aside and
  not loaded, as a safety precaution.

## 2026-12-05 - Step 2: set up the software environment

- Windows 11, Intel i7-1165G7, 16 GB RAM, no CUDA GPU, Python 3.12.6.
- Created a virtual environment and installed the packages (68 seconds).

| Problem | Solution |
|---|---|
| The author's instructions use `make` and Linux paths. `make` is not installed on this Windows machine. | Run the three Python scripts directly (see `RUN.md`). |
| The full requirements file also lists tools for hardware simulation and notebooks (`cocotb`, `pytest`, `nbformat`, `ipykernel`), not needed for the machine learning part. | Installed only the remaining six packages. |

## 2026-12-05 - Step 3: saved the author's published results

- Running the scripts overwrites the author's output files, so they were copied to
  `results/published_by_author/` first, to compare with my own results.

## 2026-12-05 - Step 4: prepared the data (`prepare_data.py`)

- Ran without errors. Output in `logs/1_prepare.log`.
- 67 layout runs, 43 unique designs, 94 columns, no missing feature values.
- 38 runs are "clean"; the other 29 have some sign-off failure. Power is available for 59 runs.
- The regenerated table is identical to the author's `ml_table.csv`.

## 2026-12-05 - Step 5: trained the models (`train.py --seeds 3`)

- Finished in 486.3 s (about 8 minutes). Output in `logs/2_train.log`.
- 5 targets, repeated 5-group cross-validation with 3 seeds (15 folds), grouped by design.

| Problem | Solution |
|---|---|
| PowerShell reported that `..\.venv\Scripts\python.exe` "is not recognized". The file existed and the same path worked in a separate check. Cause not confirmed. | Stored the path in a variable (`$py = "..\.venv\Scripts\python.exe"`) and ran `& $py ...`. |
| A long pasted command was cut off after `Tee-Object`, so PowerShell asked for `FilePath`. | Cancelled with Ctrl+C and used the shorter command above. |

## 2026-12-05 - Step 6: evaluated (`evaluate.py`) and compared with the author

- Ran without errors. Output in `logs/3_evaluate.log`, screenshot `screenshots/03_results.png`.
- My outputs are in `results/my_run/`; the comparison is in `results/comparison_with_author.csv`.
- Best model is the same as the author's for all 10 rows.
- Set B cross-validation errors match to two decimals: area 4.73 %, cells 6.02 %, power 7.14 %, delay 9.31 %.
- Largest differences (all in Set A): 0.08 points in cross-validation, 0.35 points in the held-out test.
  The cause of these small differences was not investigated.
- With Set A, the simple ratio rule has lower error than the best model for area, cells and power.
  With Set B, the best model beats the rule for every target.
