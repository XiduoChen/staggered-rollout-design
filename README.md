# Estimator-Aware Design of Staggered Rollouts (KDD 2027)

Reference implementation and reproducibility code for:

> **Xiduo Chen.** *Estimator-Aware Design of Staggered Rollouts: Exact Variance Separability and Optimal Control Sizing.* Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.1 (KDD '27), August 01--05, 2027, San Jose, CA, USA. DOI: `10.1145/3862868.3871227`.

This release includes the allocation solver, selected synthetic checks, and the public Walmart M5 reconstruction and holdout pipeline. Bootstrap intervals are computed for the equal-weight specification (including pointwise split-level intervals and the paired median-difference interval).

## Files

- `rollout_scheduler.py` — Exact separable variance oracle (`StaggeredVarianceOracle`, supporting both common planning covariance and regime-specific $\mathbf{\Gamma}_g$), period-contrast builders (default $g{-}1$ baseline, early/late event-time weights, universal $t{=}0$ baseline), continuous square-root rule, control-only rule, and $O(NG)$ suffix-minimum laminar-constrained exact integer greedy solver (`laminar_greedy_allocate`).
- `run_simulations.py` — Reproduces the regime-specific covariance Monte Carlo verification, 60-instance / 327-budget laminar greedy enumeration check, analytical $\mathbf{\Gamma}_g$ audit of the stochastic-effect DGP (`11.3335%` $\to$ `11.3301%`), and the Xiong-inspired no-lag linear-path misalignment (including control-rescaled ramp checks, analytical static GLS SEs and decaying-effect bias `28.9%`–`34.7%`) and fixed-share baseline benchmarks.
- `reconstruct_m5_panel.py` — Rebuilds the exact `6,319 x 27` item–state weekly panel from the public Kaggle M5 `sales_train_evaluation.csv` file.
- `run_m5_holdout.py` — Runs the 14-split temporal-holdout evaluation on the reconstructed M5 panel across all four fixed cohort-weight profiles, event-time/baseline contrast specifications, and $B=2{,}000$ paired unit-trajectory bootstrap replications, writing split-level CSVs and summary JSONs to `outputs/`.

## Quickstart

```bash
pip install -r requirements.txt

# 1. Run synthetic validations and theoretical audits
python3 run_simulations.py

# 2. Reconstruct the public M5 panel from Kaggle's sales_train_evaluation.csv
python3 reconstruct_m5_panel.py \
  --input /path/to/sales_train_evaluation.csv \
  --output m5_panel_6319x27.csv

# 3. Run M5 temporal-holdout evaluations and paired unit-trajectory bootstrap
python3 run_m5_holdout.py --panel m5_panel_6319x27.csv
```
