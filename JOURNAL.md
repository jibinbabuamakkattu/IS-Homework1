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
- The ratio rule uses synthesis values. Models without them (Set A) were worse than this rule
  for area, cells and power; models with them (Set B) beat it for every target.

## 2026-12-05 - Step 7: prepared the test on different data

- Chose a public dataset of chip layout runs (`extra_data/SOURCE.md`) and wrote
  `extra_data/run_other_data.py`. It reuses the original's six models, hyperparameter
  choices, cross-validation folds and error measures.
- Checked that the script runs using one target and one repeat. That check was not saved.

| Problem found in the new data | How it is handled |
|---|---|
| The dataset page describes 1,440 runs; the file has 1,053. | Use what is in the file and report it. |
| 709 runs failed and many of their values are `-1` (missing). | Use only the 344 passing runs. The original also kept failed runs that had measured values. |
| The third design (`ai_accel`) has no passing run. | Two designs remain: `spm` (288 rows), `picorv32` (56 rows). |
| 72 rows repeat the settings of another row (all among failed runs). | Grouping by settings guards against it; no effect on the passing rows. |
| No synthesis-stage input columns. | Compare with the original's Set A (settings only). The ratio rule is not possible. |
| With only two designs, testing on an unseen design is not meaningful (their sizes differ greatly and no column describes the design). | Test on unseen settings of known designs, and add a per-design average as a baseline. |
| Targets are defined differently: core area (not standard-cell area), and a different power measure. | Compare patterns, not exact percentages. |
| Power columns are labelled uW but the values look implausibly small. | Noted as a possible unit error (not confirmed). Percentage error does not depend on units. |

## 2026-12-05 - Step 8: ran the test on different data

- Ran without errors in 67.8 s. Output in `logs/4_other_data.log`, tables in `results/other_data/`.
- Best model for all four targets: random forest (error: area 0.97 %, cells 0.07 %, power 0.71 %, delay 0.96 %).
- The linear models (ridge, lasso) were the weakest ML models for cells, delay and power.
  For delay their error (7.1-7.5 %) is higher than the per-design average rule (5.3 %).
- Errors are much lower than on the original data, but the task is easier: only two designs,
  few different outcome values, and every tested setting belongs to a design seen in training.
  This does not show that the models would work on a new design.
- 288 of the 344 rows are `spm`, so overall numbers mostly reflect that design.
  `picorv32` errors are higher: area 2.35 %, cells 0.37 %, power 3.46 %, delay 4.54 %.
