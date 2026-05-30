#!/usr/bin/env python3
"""Compare current outputs against baseline statistical contract.

Usage:
  python baseline/check_regression.py <train_predictions.csv> <test_predictions.csv> <mse_history.csv>
"""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pandas as pd


RUNS_DIR = Path("baseline/runs")
TOL_PATH = Path("baseline/TOLERANCE.txt")


def _load_tolerance(path: Path) -> dict[str, float | str]:
    tol: dict[str, float | str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        try:
            tol[k] = float(v)
        except ValueError:
            tol[k] = v
    return tol


def _numeric_values(path: Path) -> np.ndarray:
    df = pd.read_csv(path)
    num_df = df.select_dtypes(include=[np.number])
    if num_df.empty:
        raise ValueError(f"No numeric columns found in {path}")
    return num_df.values.astype(np.float64)


def _loss_series(path: Path) -> np.ndarray:
    df = pd.read_csv(path)
    if "test_mse" in df.columns:
        col = "test_mse"
    elif "train_mse" in df.columns:
        col = "train_mse"
    else:
        raise ValueError(f"Neither test_mse nor train_mse column found in {path}")
    return df[col].to_numpy(dtype=np.float64)


def _fraction_index(length: int, fraction: float) -> int:
    if length <= 1:
        return 0
    idx = int(round((length - 1) * fraction))
    return max(0, min(length - 1, idx))


def main() -> int:
    if len(sys.argv) != 4:
        print("Usage: check_regression.py <train_predictions.csv> <test_predictions.csv> <mse_history.csv>")
        return 2

    train_path = Path(sys.argv[1])
    test_path = Path(sys.argv[2])
    mse_path = Path(sys.argv[3])

    if not TOL_PATH.exists():
        print(f"Missing tolerance file: {TOL_PATH}")
        return 2

    tol = _load_tolerance(TOL_PATH)
    n_runs = int(tol.get("n_baseline_runs", 0))
    if n_runs <= 0:
        print("Invalid n_baseline_runs in tolerance file")
        return 2

    baseline_train_runs = []
    baseline_test_runs = []
    baseline_loss_runs = []

    for i in range(1, n_runs + 1):
        baseline_train_runs.append(_numeric_values(RUNS_DIR / f"train_predictions_{i}.csv"))
        baseline_test_runs.append(_numeric_values(RUNS_DIR / f"test_predictions_{i}.csv"))
        baseline_loss_runs.append(_loss_series(RUNS_DIR / f"mse_history_{i}.csv"))

    baseline_train_mean = np.mean(np.stack(baseline_train_runs), axis=0)
    baseline_test_mean = np.mean(np.stack(baseline_test_runs), axis=0)

    baseline_final_loss_mean = float(np.mean([curve[-1] for curve in baseline_loss_runs]))

    current_train = _numeric_values(train_path)
    current_test = _numeric_values(test_path)
    current_loss = _loss_series(mse_path)

    pred_tol = float(tol["pred_tol"])
    loss_tol = float(tol["loss_tol"])

    train_pred_drift = float(np.max(np.abs(current_train - baseline_train_mean)))
    test_pred_drift = float(np.max(np.abs(current_test - baseline_test_mean)))
    pred_drift = max(train_pred_drift, test_pred_drift)

    final_loss_drift = abs(float(current_loss[-1]) - baseline_final_loss_mean)

    # Shape checkpoints: compare current curve vs baseline mean curve at 25/50/75% progress.
    min_len = min(len(current_loss), *(len(c) for c in baseline_loss_runs))
    cur = current_loss[:min_len]
    base_mean_curve = np.mean(np.stack([c[:min_len] for c in baseline_loss_runs]), axis=0)

    checkpoint_fracs = (0.25, 0.50, 0.75)
    checkpoint_drifts = []
    for frac in checkpoint_fracs:
        idx = _fraction_index(min_len, frac)
        checkpoint_drifts.append(abs(float(cur[idx]) - float(base_mean_curve[idx])))
    max_checkpoint_drift = max(checkpoint_drifts) if checkpoint_drifts else 0.0

    pred_ok = pred_drift <= pred_tol
    loss_ok = final_loss_drift <= loss_tol
    shape_ok = max_checkpoint_drift <= (loss_tol * 3.0)

    print(f"Train prediction drift: {train_pred_drift:.3e}")
    print(f"Test prediction drift:  {test_pred_drift:.3e}")
    print(f"Prediction drift max:   {pred_drift:.3e} (tol {pred_tol:.3e}) {'PASS' if pred_ok else 'FAIL'}")
    print(f"Final loss drift:       {final_loss_drift:.3e} (tol {loss_tol:.3e}) {'PASS' if loss_ok else 'FAIL'}")
    print(
        "Checkpoint drift max:  "
        f"{max_checkpoint_drift:.3e} (tol {(loss_tol * 3.0):.3e}) {'PASS' if shape_ok else 'FAIL'}"
    )

    return 0 if (pred_ok and loss_ok and shape_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
