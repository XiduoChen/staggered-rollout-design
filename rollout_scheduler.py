"""Core variance oracle, closed-form Neyman allocation, and laminar-constrained
exact integer greedy scheduler for staggered rollout experiments.

Implements Theorems 1--3 and Corollaries 1--2 of:
"Estimator-Aware Design of Staggered Rollouts: Exact Variance Separability and
Optimal Control Sizing" (KDD 2027).
"""

from __future__ import annotations

import heapq
from typing import Optional, Sequence

import numpy as np


def build_cs_contrasts(
    G: int,
    T: int,
    spec: str = "equal_event_time",
) -> np.ndarray:
    """Build (G, T+1) period-contrast matrix U whose rows sum to zero.

    Supported specifications:
        - "equal_event_time": cohort-specific g-1 baseline, equal post-period weights.
        - "early_event_time": cohort-specific g-1 baseline, linearly decaying post weights.
        - "late_event_time":  cohort-specific g-1 baseline, linearly increasing post weights.
        - "common_base_t0":   universal pre-rollout baseline t=0, equal post-period weights.
    """
    if not (1 <= G <= T):
        raise ValueError(f"Require 1 <= G <= T, got G={G}, T={T}.")
    u = np.zeros((G, T + 1), dtype=float)
    for idx in range(G):
        g = idx + 1
        m_g = T - g + 1
        if spec == "equal_event_time":
            post_w = np.full(m_g, 1.0 / m_g)
            base_t = g - 1
        elif spec == "early_event_time":
            raw = np.arange(m_g, 0, -1, dtype=float)
            post_w = raw / raw.sum()
            base_t = g - 1
        elif spec == "late_event_time":
            raw = np.arange(1, m_g + 1, dtype=float)
            post_w = raw / raw.sum()
            base_t = g - 1
        elif spec == "common_base_t0":
            post_w = np.full(m_g, 1.0 / m_g)
            base_t = 0
        else:
            raise ValueError(f"Unknown contrast spec: {spec}")
        u[idx, base_t] -= 1.0
        u[idx, g : T + 1] += post_w
    return u


def ar1_covariance(T: int, rho: float, sigma2: float = 1.0) -> np.ndarray:
    """Return (T+1, T+1) stationary AR(1) covariance matrix with marginal variance sigma2."""
    idx = np.arange(T + 1)
    return sigma2 * (rho ** np.abs(idx[:, None] - idx[None, :]))


class StaggeredVarianceOracle:
    """Exact separable variance oracle (Theorem 1 / Corollary 1).

    Supports both a single common planning covariance `gamma_c` (used for all regimes)
    and regime-specific treated covariances `gamma_g` of shape (G, T+1, T+1).
    """

    def __init__(
        self,
        G: int,
        T: int,
        gamma_c: np.ndarray,
        gamma_g: Optional[np.ndarray] = None,
        cohort_weights: Optional[Sequence[float]] = None,
        contrasts: Optional[np.ndarray] = None,
        contrast_spec: str = "equal_event_time",
    ) -> None:
        self.G = int(G)
        self.T = int(T)
        self.gamma_c = np.asarray(gamma_c, dtype=float)
        if self.gamma_c.shape != (T + 1, T + 1):
            raise ValueError(f"gamma_c must have shape {(T + 1, T + 1)}, got {self.gamma_c.shape}.")

        if gamma_g is None:
            self.gamma_g = np.broadcast_to(self.gamma_c[None, :, :], (G, T + 1, T + 1))
        else:
            self.gamma_g = np.asarray(gamma_g, dtype=float)
            if self.gamma_g.shape != (G, T + 1, T + 1):
                raise ValueError(f"gamma_g must have shape {(G, T + 1, T + 1)}, got {self.gamma_g.shape}.")

        if cohort_weights is None:
            self.W = np.full(G, 1.0 / G, dtype=float)
        else:
            w = np.asarray(cohort_weights, dtype=float)
            if w.shape != (G,) or np.any(w < 0) or w.sum() <= 0:
                raise ValueError("cohort_weights must be nonnegative of length G with positive sum.")
            self.W = w / w.sum()

        self.U = (
            build_cs_contrasts(G, T, spec=contrast_spec)
            if contrasts is None
            else np.asarray(contrasts, dtype=float)
        )
        if self.U.shape != (G, T + 1):
            raise ValueError(f"contrasts must have shape {(G, T + 1)}, got {self.U.shape}.")

        self.U_C = self.W @ self.U
        self.a_g = np.maximum((self.W ** 2) * np.einsum("gi,gij,gj->g", self.U, self.gamma_g, self.U), 0.0)
        self.a_c = float(max(self.U_C @ self.gamma_c @ self.U_C, 0.0))
        self.coefs = np.append(self.a_g, self.a_c)

    def variance(self, allocation: Sequence[int]) -> float:
        """Evaluate exact separable variance for allocation = (N_1, ..., N_G, N_C)."""
        n = np.asarray(allocation, dtype=float)
        if n.shape != (self.G + 1,) or np.any(n <= 0):
            return float("inf")
        return float(np.sum(self.coefs / n))

    def se(self, allocation: Sequence[int]) -> float:
        return float(np.sqrt(self.variance(allocation)))

    def continuous_optimum(self, N: int) -> np.ndarray:
        """Continuous Neyman allocation for positive coefficients.

        For a mix of zero and positive coefficients, return the limiting
        allocation on the closed simplex. The limit can have empty cells.
        Use laminar_greedy_allocate for a feasible integer experiment.
        """
        sqrt_a = np.sqrt(self.coefs)
        if sqrt_a.sum() <= 0:
            return np.full(self.G + 1, N / (self.G + 1))
        return N * sqrt_a / sqrt_a.sum()

    def optimal_control_share(self) -> float:
        """Optimal share for positive coefficients, limiting share for mixed zeros."""
        sqrt_a = np.sqrt(self.coefs)
        return float(sqrt_a[-1] / sqrt_a.sum()) if sqrt_a.sum() > 0 else 1.0 / (self.G + 1)


def uniform_allocation(N: int, G: int) -> np.ndarray:
    """Equal integer allocation across G+1 cells (remainder assigned to control)."""
    treated = np.full(G, N // (G + 1), dtype=int)
    return np.append(treated, N - int(treated.sum()))


def control_only_allocation(coefs: Sequence[float], N: int) -> np.ndarray:
    """Two-line rule: rounded square-root control size, uniform treated cohorts."""
    a = np.asarray(coefs, dtype=float)
    G = len(a) - 1
    sqrt_a = np.sqrt(np.maximum(a, 0.0))
    share_c = float(sqrt_a[-1] / sqrt_a.sum()) if sqrt_a.sum() > 0 else 1.0 / (G + 1)
    n_c = int(np.clip(round(N * share_c), 1, N - G))
    rem = N - n_c
    n_g = np.full(G, rem // G, dtype=int)
    for r in range(rem - int(n_g.sum())):
        n_g[r] += 1
    return np.append(n_g, n_c)


def laminar_greedy_allocate(
    coefs: Sequence[float],
    N: int,
    lower: Optional[Sequence[int]] = None,
    upper: Optional[Sequence[int]] = None,
    readiness: Optional[Sequence[int]] = None,
) -> np.ndarray:
    """Exact integer greedy scheduler under box and cumulative readiness constraints
    (Algorithm 1 / Theorem 3).

    Args:
        coefs: Nonnegative variance coefficients (a_1, ..., a_G, a_c).
        N: Total integer unit budget.
        lower: Cell lower bounds l_j >= 1 (default: all 1).
        upper: Cell upper bounds u_j (default: all N).
        readiness: Cumulative treated-prefix caps r_g for sum_{g' <= g} N_{g'} <= r_g
                   (length G; default: all N).
    """
    a = np.asarray(coefs, dtype=float)
    K = len(a)
    G = K - 1
    lo = np.ones(K, dtype=int) if lower is None else np.asarray(lower, dtype=int).copy()
    hi = np.full(K, N, dtype=int) if upper is None else np.asarray(upper, dtype=int).copy()
    r_caps = (
        np.full(G, N, dtype=int)
        if readiness is None
        else np.floor(np.asarray(readiness, dtype=float)).astype(int)
    )

    if np.any(lo < 1) or np.any(lo > hi) or np.any(np.cumsum(lo[:-1]) > r_caps):
        raise ValueError("Initial lower-bound vector is infeasible.")
    if int(lo.sum()) > N:
        raise ValueError("Budget N is smaller than sum of lower bounds.")

    # Fast exact path. For K = G + 1 cells, subtract K + 2 as a
    # conservative buffer below the continuous solution before heap updates.
    if np.all(lo == 1) and np.all(hi >= N) and np.all(r_caps >= N):
        sqrt_a = np.sqrt(np.maximum(a, 0.0))
        if sqrt_a.sum() <= 0:
            return uniform_allocation(N, G)
        cont = N * sqrt_a / sqrt_a.sum()
        n = np.maximum(1, np.floor(cont).astype(int) - (K + 2))
        while int(n.sum()) > N:
            n[int(np.argmax(n))] -= 1
        heap = [(-float(a[j]) / (int(n[j]) * (int(n[j]) + 1)), j) for j in range(K)]
        heapq.heapify(heap)
        for _ in range(N - int(n.sum())):
            _, j = heapq.heappop(heap)
            n[j] += 1
            heapq.heappush(heap, (-float(a[j]) / (int(n[j]) * (int(n[j]) + 1)), j))
        return n

    # General laminar box + readiness path initialized at lower bounds l_j
    n = lo.copy()
    while int(n.sum()) < N:
        best_j = -1
        best_gain = -1.0
        # A treated increment at j affects exactly the prefixes ending
        # at j or later. Compute the minimum slack over each suffix once.
        slack = r_caps - np.cumsum(n[:-1])
        suffix_min = np.minimum.accumulate(slack[::-1])[::-1]
        for j in range(K):
            if n[j] >= hi[j]:
                continue
            if j < G and suffix_min[j] < 1:
                continue
            gain = float(a[j]) / (int(n[j]) * (int(n[j]) + 1))
            if gain > best_gain:
                best_gain = gain
                best_j = j
        if best_j < 0:
            raise ValueError(f"Budget N={N} is unattainable under the specified constraints.")
        n[best_j] += 1
    return n
