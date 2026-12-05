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
