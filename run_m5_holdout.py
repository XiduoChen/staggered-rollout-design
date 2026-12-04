"""Reproduce all public Walmart M5 temporal-holdout evaluations, estimand sensitivity
checks, disjoint-window summaries, and paired unit-trajectory bootstrap intervals.

Run:
    python3 run_m5_holdout.py --panel /path/to/m5_public_panel_large.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from rollout_scheduler import (
    StaggeredVarianceOracle,
    build_cs_contrasts,
    control_only_allocation,
    laminar_greedy_allocate,
    uniform_allocation,
)

G = T = 6
WINDOW = T + 1
BOOT_REPS = 2000
SEED = 20261204

COHORT_PROFILES = {
    "Equal": np.ones(G) / G,
    "Exposure-like": np.arange(G, 0, -1, dtype=float) / 21.0,
    "Priority early": np.array([4., 3., 2., 1., 1., 1.]) / 12.0,
    "Priority late": np.array([1., 1., 1., 2., 3., 4.]) / 12.0,
}

CONTRAST_SPECS = [
    ("Equal event-time (g-1 base)", "equal_event_time"),
    ("Early event-time (g-1 base)", "early_event_time"),
    ("Late event-time (g-1 base)", "late_event_time"),
    ("Common base t=0 (equal event-time)", "common_base_t0"),
]


def weighted_sample_cov(values: np.ndarray, counts: np.ndarray) -> np.ndarray:
    n = int(counts.sum())
    mean = (counts @ values) / n
    return ((values * counts[:, None]).T @ values - n * np.outer(mean, mean)) / (n - 1)


def evaluate_m5(panel_csv: Path, out_dir: Path, boot_reps: int = BOOT_REPS) -> None:
    frame = pd.read_csv(panel_csv, index_col=0)
    values = frame.to_numpy(dtype=float)
    N, periods = values.shape
    if periods != 27:
        raise ValueError(f"Expected 27 weekly columns, got {periods}.")

    full_cov = np.cov(values, rowvar=False)
    ref_n = uniform_allocation(N, G)
    splits = list(range(WINDOW, periods - WINDOW + 1))

    # 1. Fixed cohort-weight profiles + event-time/baseline specs (raw empirical lambda=0)
    rows = []
    specs = [(f"Cohort: {name}", w, "equal_event_time") for name, w in COHORT_PROFILES.items()]
    specs += [(label, COHORT_PROFILES["Equal"], spec) for label, spec in CONTRAST_SPECS[1:]]

    for label, weights, c_spec in specs:
        u = build_cs_contrasts(G, T, spec=c_spec)
        for split in splits:
            plan_cov = full_cov[split - WINDOW : split, split - WINDOW : split]
            eval_cov = full_cov[split : split + WINDOW, split : split + WINDOW]
            o_plan = StaggeredVarianceOracle(G, T, gamma_c=plan_cov, cohort_weights=weights, contrasts=u)
            o_eval = StaggeredVarianceOracle(G, T, gamma_c=eval_cov, cohort_weights=weights, contrasts=u)
            se_unif = o_eval.se(ref_n)
            for strategy, alloc in [
                ("Greedy", laminar_greedy_allocate(o_plan.coefs, N)),
                ("Control-only", control_only_allocation(o_plan.coefs, N)),
            ]:
                rows.append({
                    "estimand": label,
                    "strategy": strategy,
                    "split": split,
                    "plan_weeks": f"{frame.columns[split - WINDOW]}..{frame.columns[split - 1]}",
                    "test_weeks": f"{frame.columns[split]}..{frame.columns[split + WINDOW - 1]}",
                    "control_pct": 100.0 * alloc[-1] / N,
                    "se_gain_pct": 100.0 * (1.0 - o_eval.se(alloc) / se_unif),
                })

    df_splits = pd.DataFrame(rows)
    df_summary = df_splits.groupby(["estimand", "strategy"], sort=False).agg(
        control_median=("control_pct", "median"),
        control_min=("control_pct", "min"),
        control_max=("control_pct", "max"),
        gain_median=("se_gain_pct", "median"),
        gain_min=("se_gain_pct", "min"),
        gain_max=("se_gain_pct", "max"),
        positive=("se_gain_pct", lambda s: int((s > 0).sum())),
    ).reset_index()

    # 2. Paired unit-trajectory bootstrap on headline Equal weights
    rng = np.random.default_rng(SEED + 1)
    u_def = build_cs_contrasts(G, T, spec="equal_event_time")
    w_eq = COHORT_PROFILES["Equal"]
    probs = np.full(N, 1.0 / N)
    boot_gr = np.zeros((boot_reps, len(splits)))
    boot_co = np.zeros((boot_reps, len(splits)))
    boot_ctrl = np.zeros((boot_reps, len(splits)))

    for b in range(boot_reps):
        counts = rng.multinomial(N, probs).astype(float)
        cov_b = weighted_sample_cov(values, counts)
        for s_idx, split in enumerate(splits):
            o_p = StaggeredVarianceOracle(G, T, gamma_c=cov_b[split - WINDOW : split, split - WINDOW : split],
                                          cohort_weights=w_eq, contrasts=u_def)
            o_e = StaggeredVarianceOracle(G, T, gamma_c=cov_b[split : split + WINDOW, split : split + WINDOW],
                                          cohort_weights=w_eq, contrasts=u_def)
            se_u = o_e.se(ref_n)
            n_gr = laminar_greedy_allocate(o_p.coefs, N)
            n_co = control_only_allocation(o_p.coefs, N)
            boot_gr[b, s_idx] = 100.0 * (1.0 - o_e.se(n_gr) / se_u)
            boot_co[b, s_idx] = 100.0 * (1.0 - o_e.se(n_co) / se_u)
            boot_ctrl[b, s_idx] = 100.0 * n_gr[-1] / N

    def pct_ci(arr: np.ndarray) -> list[float]:
        return [float(x) for x in np.percentile(arr, [2.5, 97.5])]

    boot_summary = {
        "N": N,
        "B": boot_reps,
        "seed": SEED + 1,
        "median_se_gain_greedy_ci95": pct_ci(np.median(boot_gr, axis=1)),
        "median_se_gain_control_only_ci95": pct_ci(np.median(boot_co, axis=1)),
        "median_control_share_greedy_ci95": pct_ci(np.median(boot_ctrl, axis=1)),
        "disjoint_w7_gain_greedy_ci95": pct_ci(boot_gr[:, 0]),
        "disjoint_w14_gain_greedy_ci95": pct_ci(boot_gr[:, 7]),
        # Pointwise, conditional on the observed weeks and selected panel.
        "split_gain_greedy_ci95": {str(w): pct_ci(boot_gr[:, i]) for i, w in enumerate(splits)},
        "split_gain_control_only_ci95": {str(w): pct_ci(boot_co[:, i]) for i, w in enumerate(splits)},
        "min_greedy_lower_pct": float(np.percentile(boot_gr, 2.5, axis=0).min()),
        # Difference of medians, in percentage points. Use the same sampled
        # trajectories for both rules and all splits in each bootstrap draw.
        "control_only_minus_greedy_medians_pp_ci95": pct_ci(
            np.median(boot_co, axis=1) - np.median(boot_gr, axis=1)
        ),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    df_splits.to_csv(out_dir / "m5_splits.csv", index=False, float_format="%.10g")
    df_summary.to_csv(out_dir / "m5_summary.csv", index=False, float_format="%.10g")
    (out_dir / "m5_bootstrap.json").write_text(json.dumps(boot_summary, indent=2) + "\n")

    print("=== M5 Holdout Summary (lambda=0, Greedy) ===")
    print(df_summary[df_summary.strategy == "Greedy"].to_string(index=False))
    print("\n=== M5 Paired Unit-Trajectory Bootstrap (B=%d) ===" % boot_reps)
    print(json.dumps(boot_summary, indent=2))
    print(f"\nSaved split-level outputs to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run public M5 holdout & bootstrap evaluation.")
    parser.add_argument(
        "--panel",
        type=Path,
        default=Path("../data/m5_public_panel_large.csv"),
        help="Path to reconstructed 6,319 x 27 M5 panel CSV",
    )
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "outputs")
    parser.add_argument("--boot-reps", type=int, default=BOOT_REPS)
    args = parser.parse_args()
    evaluate_m5(args.panel, args.out, boot_reps=args.boot_reps)


if __name__ == "__main__":
    main()
