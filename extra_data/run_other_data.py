"""Additional task: test the same method on a different public dataset.

Reused from the original example (imported from code/, not copied):
  - the six models and their hyperparameter choices   (get_model_specs)
  - the repeated grouped cross-validation folds        (make_repeated_group_folds)
  - the error measures                                 (compute_metrics)

Written for the new data, because its columns are different:
  - loading and filtering the rows
  - the input preparation (same steps as the original: scale numbers, one-hot text)
  - the inner tuning loop (same rule as the original: 3 grouped folds, log RMSE)
"""

import argparse
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

# importing ml.train first also limits the maths libraries to one thread
from ml.train import get_model_specs  # noqa: E402
from ml.common import compute_metrics, make_repeated_group_folds  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: E402

warnings.filterwarnings("ignore")

DATA = ROOT / "extra_data" / "sweep_results_backup.csv"
NUMBERS = ["clock_period", "core_util", "density"]
TEXT = ["design", "synth_strategy"]
SETTINGS = ["design", "clock_period", "core_util", "density", "synth_strategy"]
TARGETS = {
    "area": "core_area_um2",
    "cells": "cell_count",
    "power": "power_total",
    "delay": "critical_path_ns",
}


def load_data():
    raw = pd.read_csv(DATA)
    data = raw[raw["status"] == "PASS"].copy()
    data["power_total"] = (
        data["power_typical_internal_uW"]
        + data["power_typical_switching_uW"]
        + data["power_typical_leakage_uW"]
    )
    data["synth_strategy"] = data["synth_strategy"].astype(str)
    # runs with identical settings form one group, so a repeat can never be split
    # between training and testing (among passing rows each combination occurs once)
    data["group"] = data[SETTINGS].astype(str).agg("|".join, axis=1)
    print(f"Rows in file: {len(raw)} | passing rows used: {len(data)}")
    print(f"Passing rows per design: {data['design'].value_counts().to_dict()}")
    print(f"Unique setting groups: {data['group'].nunique()}")
    print("How many different values each target takes, per design:")
    print(data.groupby("design")[list(TARGETS.values())].nunique().to_string())
    return data.reset_index(drop=True)


def make_model(estimator, scale):
    number_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        number_steps.append(("scaler", StandardScaler()))
    prepare = ColumnTransformer(
        [
            ("num", Pipeline(number_steps), NUMBERS),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), TEXT),
        ]
    )
    return Pipeline([("prep", prepare), ("model", estimator)])


def tune(train, column, factory, scale, grid):
    """Pick hyperparameters using only the training rows."""
    X = train[NUMBERS + TEXT]
    y = np.log(train[column].to_numpy(dtype=float))
    best_score, best_params = float("inf"), grid[0]
    for params in grid:
        errors = []
        for fit_i, check_i in GroupKFold(n_splits=3).split(X, y, train["group"]):
            model = make_model(factory(params), scale)
            model.fit(X.iloc[fit_i], y[fit_i])
            difference = y[check_i] - model.predict(X.iloc[check_i])
            errors.append(np.sqrt(np.mean(difference**2)))
        if np.mean(errors) < best_score:
            best_score, best_params = np.mean(errors), params
    return best_params


def evaluate(data, name, column, seeds):
    folds = make_repeated_group_folds(data["group"], n_splits=5, seeds=seeds)
    print(f"[CV] target={name:<6} folds={len(folds)}", flush=True)
    rows = []
    for seed, fold, train_i, test_i in folds:
        train, test = data.iloc[train_i], data.iloc[test_i]
        true = test[column].to_numpy(dtype=float)
        log_train = np.log(train[column])

        predictions = {
            # always guess the average of all training rows
            "mean_baseline": np.full(len(test), np.exp(log_train.mean())),
            # guess the average of the same design: knows only which chip it is
            "design_mean_baseline": np.exp(
                test["design"].map(log_train.groupby(train["design"]).mean()).to_numpy()
            ),
        }
        for model_name, (factory, scale, grid) in get_model_specs().items():
            params = tune(train, column, factory, scale, grid)
            model = make_model(factory(params), scale)
            model.fit(train[NUMBERS + TEXT], log_train)
            predictions[model_name] = np.exp(model.predict(test[NUMBERS + TEXT]))

        for model_name, predicted in predictions.items():
            row = {"target": name, "model": model_name, "seed": seed, "fold": fold}
            row["mape"] = compute_metrics(true, predicted)["mape"]
            row["r2"] = compute_metrics(true, predicted)["r2"]
            for design in sorted(data["design"].unique()):
                mask = (test["design"] == design).to_numpy()
                row[f"mape_{design}"] = (
                    compute_metrics(true[mask], predicted[mask])["mape"] if mask.any() else np.nan
                )
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--targets", nargs="+", default=list(TARGETS), choices=list(TARGETS))
    parser.add_argument("--out", default=str(ROOT / "results" / "other_data"))
    args = parser.parse_args()
    start = time.time()

    data = load_data()
    rows = []
    for name in args.targets:
        rows += evaluate(data, name, TARGETS[name], tuple(range(args.seeds)))

    folds = pd.DataFrame(rows)
    scores = folds.drop(columns=["seed", "fold"]).groupby(["target", "model"]).mean()

    summary = []
    for name in args.targets:
        table = scores.loc[name]
        best = table.drop(["mean_baseline", "design_mean_baseline"])["mape"].idxmin()
        row = {
            "target": name,
            "mean_all": table.loc["mean_baseline", "mape"],
            "mean_per_design": table.loc["design_mean_baseline", "mape"],
            "best_model": best,
            "best_mape": table.loc[best, "mape"],
            "best_r2": table.loc[best, "r2"],
        }
        for column in table.columns:
            if column.startswith("mape_"):
                design = column[5:]
                row[f"best_{design}"] = table.loc[best, column]
                row[f"mean_{design}"] = table.loc["design_mean_baseline", column]
        summary.append(row)
    summary = pd.DataFrame(summary)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    folds.to_csv(out / "folds.csv", index=False)
    scores.to_csv(out / "all_models.csv")
    summary.to_csv(out / "summary.csv", index=False)

    print("\n=== OTHER DATA: error in % (MAPE), lower is better ===")
    print(summary.round(2).to_string(index=False))
    print(f"\nDone in {time.time() - start:.1f}s -> saved in {out}")


if __name__ == "__main__":
    main()
