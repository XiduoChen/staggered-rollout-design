"""Reconstruct the public Walmart M5 6,319 x 27 item-state weekly panel from raw Kaggle data.

Download `sales_train_evaluation.csv` from the Kaggle M5 Forecasting - Accuracy
competition, then run:
    python3 reconstruct_m5_panel.py --input /path/to/sales_train_evaluation.csv --output m5_panel_6319x27.csv
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


def reconstruct_m5(input_csv: Path, output_csv: Path, n_weeks_keep: int = 27) -> pd.DataFrame:
    df = pd.read_csv(input_csv)
    day_cols = [c for c in df.columns if c.startswith("d_")]
    if len(day_cols) < 7 * n_weeks_keep:
        raise ValueError(f"Expected at least {7 * n_weeks_keep} daily columns, found {len(day_cols)}.")

    df["agg_id"] = df["item_id"] + "_" + df["state_id"]
    df_agg = df.groupby("agg_id")[day_cols].sum()

    n_weeks = len(day_cols) // 7
    weekly_blocks = [
        df_agg[day_cols[w * 7 : (w + 1) * 7]].sum(axis=1).to_numpy()
        for w in range(n_weeks)
    ]
    df_weekly = pd.DataFrame(
        np.asarray(weekly_blocks).T,
        index=df_agg.index,
        columns=[f"W_{w + 1}" for w in range(n_weeks)],
    )

    df_final = df_weekly.iloc[:, -n_weeks_keep:]
    df_final = df_final[(df_final > 0).all(axis=1)]

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df_final.to_csv(output_csv)
    sha256 = hashlib.sha256(output_csv.read_bytes()).hexdigest()
    print(f"Saved M5 panel to {output_csv}: shape={df_final.shape}, sha256={sha256}")
    return df_final


def main() -> None:
    parser = argparse.ArgumentParser(description="Reconstruct the 6,319 x 27 M5 weekly item-state panel.")
    parser.add_argument("--input", type=Path, required=True, help="Path to Kaggle M5 sales_train_evaluation.csv")
    parser.add_argument("--output", type=Path, default=Path("m5_panel_6319x27.csv"), help="Output CSV path")
    args = parser.parse_args()
    reconstruct_m5(args.input, args.output)


if __name__ == "__main__":
    main()
