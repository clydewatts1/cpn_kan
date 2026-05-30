#!/usr/bin/env python3
"""Compute statistical regression tolerances from repeated baseline runs.

Repository-adapted assumptions:
- Run artifacts are stored in baseline/runs as:
  - train_predictions_<i>.csv
  - test_predictions_<i>.csv
  - mse_history_<i>.csv
- Prediction CSVs are compared using all numeric columns.
- Loss is derived from test_mse by default (fallback: train_mse).
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

RUNS_DIR = Path("baseline/runs")
N_RUNS = 5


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


def _check_exists(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(path)


def main() -> int:
    train_runs = []
    test_runs = []
    loss_curves = []

    for i in range(1, N_RUNS + 1):
        train_path = RUNS_DIR / f"train_predictions_{i}.csv"
        test_path = RUNS_DIR / f"test_predictions_{i}.csv"
        mse_path = RUNS_DIR / f"mse_history_{i}.csv"

        _check_exists(train_path)
        _check_exists(test_path)
        _check_exists(mse_path)

        train_runs.append(_numeric_values(train_path))
        test_runs.append(_numeric_values(test_path))
        loss_curves.append(_loss_series(mse_path))

    train_stack = np.stack(train_runs)
    test_stack = np.stack(test_runs)

    train_std = np.std(train_stack, axis=0)
    test_std = np.std(test_stack, axis=0)

    max_train_pred_std = float(np.max(train_std))
    max_test_pred_std = float(np.max(test_std))
    max_pred_std = max(max_train_pred_std, max_test_pred_std)

    final_losses = np.array([curve[-1] for curve in loss_curves], dtype=np.float64)
    loss_mean = float(np.mean(final_losses))
    loss_std = float(np.std(final_losses))

    # 10x the observed noise floor is the protocol default.
    pred_tol = max(max_pred_std * 10.0, 1e-9)
    loss_tol = max(loss_std * 10.0, 1e-9)

    print(f"Baseline characterised over {N_RUNS} runs:")
    print(f"  Max train prediction stddev: {max_train_pred_std:.3e}")
    print(f"  Max test prediction stddev:  {max_test_pred_std:.3e}")
    print(f"  Max prediction stddev:       {max_pred_std:.3e}")
    print(f"  Final loss mean:             {loss_mean:.6e}")
    print(f"  Final loss stddev:           {loss_std:.3e}")
    print()
    print("Regression tolerances (10x noise floor):")
    print(f"  pred_tol = {pred_tol:.3e}")
    print(f"  loss_tol = {loss_tol:.3e}")

    tol_path = RUNS_DIR.parent / "TOLERANCE.txt"
    tol_path.write_text(
        "\n".join(
            [
                f"pred_tol={pred_tol:.6e}",
                f"loss_tol={loss_tol:.6e}",
                f"max_pred_std={max_pred_std:.6e}",
                f"max_train_pred_std={max_train_pred_std:.6e}",
                f"max_test_pred_std={max_test_pred_std:.6e}",
                f"loss_std={loss_std:.6e}",
                f"loss_mean={loss_mean:.6e}",
                f"n_baseline_runs={N_RUNS}",
                "loss_column=test_mse_or_train_mse",
                "prediction_files=train_predictions_i.csv,test_predictions_i.csv",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"\nWrote tolerance contract: {tol_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
