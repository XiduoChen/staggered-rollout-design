"""Reproduce synthetic experiments and theoretical audits from the paper (Section 5.1).

Run:
    python3 run_simulations.py
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
from scipy.stats import norm

from rollout_scheduler import (
    StaggeredVarianceOracle,
    ar1_covariance,
    build_cs_contrasts,
    laminar_greedy_allocate,
    uniform_allocation,
)

SEED = 20261204


def check_regime_specific_mc(rng: np.random.Generator, draws: int = 200_000) -> dict:
    """Verify Theorem 1 under regime-specific post-treatment covariances Gamma_g != Gamma_C."""
    G, T = 3, 4
    w = np.array([0.2, 0.3, 0.5])
    base = ar1_covariance(T, rho=0.6)
    gammas = []
    for k in range(G):
        load = np.zeros(T + 1)
        load[k + 1 :] = rng.normal(size=T - k)
        gammas.append(base + np.outer(load, load))
    gammas = np.asarray(gammas)

    oracle_exact = StaggeredVarianceOracle(G, T, gamma_c=base, gamma_g=gammas, cohort_weights=w)
    oracle_untreated = StaggeredVarianceOracle(G, T, gamma_c=base, cohort_weights=w)
    n = np.array([13, 17, 19, 23])

    means = [rng.multivariate_normal(np.zeros(T + 1), gammas[k] / n[k], size=draws) for k in range(G)]
    ctrl = rng.multivariate_normal(np.zeros(T + 1), base / n[-1], size=draws)
    estimates = sum(w[k] * (means[k] @ oracle_exact.U[k]) for k in range(G)) - ctrl @ oracle_exact.U_C
    mc_var = float(np.var(estimates, ddof=1))
    exact_var = oracle_exact.variance(n)
    return {
        "draws": draws,
        "exact_variance": exact_var,
        "mc_variance": mc_var,
        "relative_error_pct": 100.0 * abs(mc_var / exact_var - 1.0),
        "untreated_plugin_variance": oracle_untreated.variance(n),
    }


def check_laminar_greedy_enumeration(rng: np.random.Generator, instances: int = 60) -> dict:
    """Verify Algorithm 1 / Theorem 3 against exhaustive enumeration on cell-specific PSD covariances."""
    budgets_checked = 0
    for _ in range(instances):
        G, T = 3, 4
        w = rng.dirichlet(np.ones(G))
        mats = rng.normal(size=(G + 1, T + 1, T + 1))
        mats = np.einsum("gji,gjk->gik", mats, mats)
        oracle = StaggeredVarianceOracle(G, T, gamma_c=mats[-1], gamma_g=mats[:-1], cohort_weights=w)
        lo = rng.integers(1, 3, size=G + 1)
        hi = lo + rng.integers(1, 5, size=G + 1)
        ready = np.cumsum(lo[:-1]) + rng.integers(0, 5, size=G)
        feasible = [
            np.array(n, dtype=int)
            for n in itertools.product(*[range(int(l), int(h) + 1) for l, h in zip(lo, hi)])
            if np.all(np.cumsum(n[:-1]) <= ready)
        ]
        for budget in sorted({int(n.sum()) for n in feasible}):
            best = min(oracle.variance(n) for n in feasible if int(n.sum()) == budget)
            chosen = laminar_greedy_allocate(oracle.coefs, budget, lower=lo, upper=hi, readiness=ready)
            assert np.isclose(oracle.variance(chosen), best, rtol=1e-12, atol=1e-12)
            budgets_checked += 1
    return {"instances": instances, "attainable_budgets_checked": budgets_checked, "failures": 0}


def audit_end_to_end_stochastic_dgp() -> dict:
    """Exact analytic Gamma_g audit of the stochastic unit-by-period treatment-effect DGP (Table 2)."""
    N, G, T, rho = 1000, 5, 5, 0.5
    gamma_c = ar1_covariance(T, rho) + np.ones((T + 1, T + 1))
    oracle_untreated = StaggeredVarianceOracle(G, T, gamma_c=gamma_c)
    n_greedy = laminar_greedy_allocate(oracle_untreated.coefs, N)
    n_unif = uniform_allocation(N, G)

    # Effect scale set to 80%-power MDE of untreated oracle
    tau0 = (norm.ppf(0.975) + norm.ppf(0.80)) * oracle_untreated.se(n_greedy)
    # Independent N(1, 0.2^2) multiplier redrawn per unit and treated period with 0.8^(t-g) decay
    gamma_g = np.repeat(gamma_c[None, :, :], G, axis=0)
    for idx in range(G):
        g = idx + 1
        for t in range(g, T + 1):
            gamma_g[idx, t, t] += 0.04 * (tau0 ** 2) * (0.8 ** (2 * (t - g)))

    oracle_exact = StaggeredVarianceOracle(G, T, gamma_c=gamma_c, gamma_g=gamma_g)
    n_greedy_corr = laminar_greedy_allocate(oracle_exact.coefs, N)

    v0_gr, v1_gr = oracle_untreated.variance(n_greedy), oracle_exact.variance(n_greedy)
    v0_un, v1_un = oracle_untreated.variance(n_unif), oracle_exact.variance(n_unif)
    return {
        "allocation_untreated": n_greedy.tolist(),
        "allocation_corrected": n_greedy_corr.tolist(),
        "allocation_identical": bool(np.array_equal(n_greedy, n_greedy_corr)),
        "variance_increase_pct": 100.0 * (v1_gr / v0_gr - 1.0),
        "se_gain_untreated_pct": 100.0 * (1.0 - np.sqrt(v0_gr / v0_un)),
        "se_gain_corrected_pct": 100.0 * (1.0 - np.sqrt(v1_gr / v1_un)),
    }


def benchmark_misalignment_and_baselines() -> dict:
    """Reproduce the Xiong-inspired no-lag linear path vs CS-optimal comparison (Table 3 & Table 7)."""
    G, T, N, rho = 6, 6, 350, 0.8
    gamma = ar1_covariance(T, rho)
    oracle = StaggeredVarianceOracle(G, T, gamma_c=gamma)
    n_ours = laminar_greedy_allocate(oracle.coefs, N)
    n_unif = uniform_allocation(N, G)

    # Xiong-inspired no-lag linear path p_t = (2t - 1) / (2T)
    p = np.array([(2 * t - 1) / (2 * T) for t in range(1, T + 1)])
    cum = np.round(p * N).astype(int)
    n_lin_g = np.maximum(np.diff(np.r_[0, cum]), 1)
    n_lin = np.append(n_lin_g, N - int(n_lin_g.sum()))

    se_ours = oracle.se(n_ours)
    se_lin = oracle.se(n_lin)
    se_unif = oracle.se(n_unif)

    # Additional baselines at G=T=6, N=2000 (Table 7; uniform N_C = round(N/(G+1)), 8% control linear ramp)
    baselines = {}
    N_b = 2000
    def _cap_alloc(ctrl_share: float) -> np.ndarray:
        nc = int(round(N_b * ctrl_share))
        rest = N_b - nc
        ng = np.maximum(1, np.round(np.full(G, rest / G)).astype(int))
        ng[0] += rest - int(ng.sum())
        return np.append(ng, nc)
    u_b = _cap_alloc(1.0 / (G + 1))
    n_lin_b = _cap_alloc(0.08)
    for rho_b in [0.2, 0.5, 0.8]:
        o_b = StaggeredVarianceOracle(G, T, gamma_c=ar1_covariance(T, rho_b))
        se_u_b = o_b.se(u_b)
        n_gr_b = laminar_greedy_allocate(o_b.coefs, N_b)
        baselines[f"rho={rho_b}"] = {
            "linear_ramp_se_gain_pct": 100.0 * (1.0 - o_b.se(n_lin_b) / se_u_b),
            "ctrl_cap_20_se_gain_pct": 100.0 * (1.0 - o_b.se(_cap_alloc(0.20)) / se_u_b),
            "ctrl_cap_33_se_gain_pct": 100.0 * (1.0 - o_b.se(_cap_alloc(1.0 / 3.0)) / se_u_b),
            "ctrl_cap_50_se_gain_pct": 100.0 * (1.0 - o_b.se(_cap_alloc(0.50)) / se_u_b),
            "greedy_se_gain_pct": 100.0 * (1.0 - o_b.se(n_gr_b) / se_u_b),
        }

    return {
        "head_to_head_CS": {
            "ours_allocation": n_ours.tolist(),
            "linear_allocation": n_lin.tolist(),
            "se_ours": se_ours,
            "se_linear": se_lin,
            "se_uniform": se_unif,
            "linear_penalty_vs_ours_pct": 100.0 * (se_lin / se_ours - 1.0),
            "uniform_penalty_vs_ours_pct": 100.0 * (se_unif / se_ours - 1.0),
        },
        "additional_baselines_N2000": baselines,
    }


def main() -> None:
    rng = np.random.default_rng(SEED)
    results = {
        "seed": SEED,
        "regime_specific_mc": check_regime_specific_mc(rng),
        "laminar_greedy_enumeration": check_laminar_greedy_enumeration(rng),
        "end_to_end_stochastic_audit": audit_end_to_end_stochastic_dgp(),
        "misalignment_and_baselines": benchmark_misalignment_and_baselines(),
    }
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "simulation_results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    print(f"\nSaved simulation summary to {out_path}")


if __name__ == "__main__":
    main()
