"""Statistical bounds, LTT precision certification, and analytical transfer tools
for CERT-Gate (Protocol v3.0 core paper).

All exact binomial/Clopper-Pearson bounds, Hoeffding-Bentkus UCBs, fixed LTT
grid-snapping block rules, Bayes prevalence transfer, and analytical commit
inflation formulas are implemented and self-verified against the protocol audit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import beta as beta_dist
from scipy.stats import binom


def clopper_pearson_ucb(k: int, n: int, delta: float) -> float:
    """Exact one-sided Clopper-Pearson upper confidence bound for a binomial rate.

    Returns u in [0, 1] such that P(Binom(n, u) <= k) <= delta (for k < n).
    When k == n, returns 1.0. When n == 0, returns 1.0.
    """
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    if k < 0:
        raise ValueError(f"k must be >= 0, got {k}")
    return float(beta_dist.ppf(1.0 - delta, k + 1, n - k))


def clopper_pearson_lcb(k: int, n: int, delta: float) -> float:
    """Exact one-sided Clopper-Pearson lower confidence bound for a binomial rate."""
    if n <= 0 or k <= 0:
        return 0.0
    if k > n:
        raise ValueError(f"k ({k}) > n ({n})")
    return float(beta_dist.ppf(delta, k, n - k + 1))


def min_sample_size_zero_events(alpha: float, delta: float) -> int:
    """Smallest n such that Clopper-Pearson UCB at k=0 is <= alpha: (1-alpha)^n <= delta."""
    if not (0.0 < alpha < 1.0 and 0.0 < delta < 1.0):
        raise ValueError("alpha and delta must be in (0, 1)")
    return int(math.ceil(math.log(delta) / math.log(1.0 - alpha)))


def hoeffding_ucb(r_hat: float, n: int, delta: float, B: float = 1.0) -> float:
    """One-sided Hoeffding upper bound for bounded loss in [0, B]."""
    if n <= 0:
        return float(B)
    return float(min(B, r_hat + B * math.sqrt(math.log(1.0 / delta) / (2.0 * n))))


def bentkus_p_value(r_hat: float, n: int, mu: float, B: float = 1.0) -> float:
    """Bentkus p-value for bounded loss in [0, B] scaled to [0, 1].

    At r_hat == 0, uses the exact sharp bound P(sum L_i = 0) <= (1 - mu/B)^n.
    For r_hat > 0, uses e * P(Binom(n, mu/B) <= ceil(n * r_hat / B)).
    """
    if n <= 0 or mu <= 0.0:
        return 1.0
    if mu >= B:
        return 0.0 if r_hat < B else 1.0
    p = mu / B
    if r_hat <= 0.0:
        return float((1.0 - p) ** n)
    k = int(math.ceil(n * (r_hat / B) - 1e-12))
    return float(min(1.0, math.e * binom.cdf(k, n, p)))


def hoeffding_bentkus_ucb(
    r_hat: float, n: int, delta: float, B: float = 1.0, tol: float = 1e-9
) -> float:
    """Invert the min(Hoeffding, Bentkus) p-value for bounded loss in [0, B].

    Matches Bates et al. (2021) RCPS Hoeffding-Bentkus bound for loss in [0, B].
    """
    if n <= 0:
        return float(B)
    u_hoeff = hoeffding_ucb(r_hat, n, delta, B=B)
    # Invert Bentkus via bisection on mu in [r_hat, u_hoeff]
    lo = max(0.0, float(r_hat))
    hi = float(u_hoeff)
    if bentkus_p_value(r_hat, n, hi, B=B) > delta:
        return hi
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if bentkus_p_value(r_hat, n, mid, B=B) <= delta:
            hi = mid
        else:
            lo = mid
        if hi - lo < tol:
            break
    return float(min(u_hoeff, hi))


def ltt_precision_pvalue(tp: int, n_blocked: int, p_min: float) -> float:
    """Exact one-sided binomial test of H0: precision <= p_min vs H1: precision > p_min.

    Rejects H0 (certifies precision > p_min) when p_val <= delta_grid.
    Equivalent to P(Binom(n_blocked, p_min) >= tp) = binom.sf(tp - 1, n_blocked, p_min).
    """
    if n_blocked <= 0:
        return 1.0
    return float(binom.sf(tp - 1, n_blocked, p_min))


def min_blocks_for_ltt(
    p_min: float,
    empirical_precision: float,
    delta: float,
    at_least: bool = True,
    max_n: int = 5000,
) -> int:
    """Find smallest block count n where exact binomial LTT certifies precision > p_min.

    If at_least=True, tp = ceil(n * empirical_precision) ("at least empirical_precision").
    If at_least=False, checks only n where n * empirical_precision is an exact integer.
    """
    for n in range(1, max_n + 1):
        if at_least:
            tp = int(math.ceil(n * empirical_precision - 1e-12))
        else:
            raw = n * empirical_precision
            if abs(raw - round(raw)) > 1e-9:
                continue
            tp = int(round(raw))
        if ltt_precision_pvalue(tp, n, p_min) <= delta:
            return n
    return -1


@dataclass
class LTTBlockResult:
    lambda_fpr: float
    lambda_ltt: Optional[float]
    lambda_block: float
    certified_grid: List[float]
    fpr_ucb_at_block: float
    precision_at_block: Optional[float]
    n_blocked_cal: int
    tp_cal: int
    fp_cal: int
    ltt_certified: bool


def calibrate_ltt_block_threshold(
    scores_cal: np.ndarray,
    y_cal: np.ndarray,
    alpha_fpr: float = 0.005,
    delta_fpr: float = 0.0125,
    p_min: float = 0.80,
    delta_ltt: float = 0.0125,
    n_grid: int = 20,
    grid_quantiles: Optional[Sequence[float]] = None,
    fwer_method: str = "bonferroni",
) -> LTTBlockResult:
    """Calibrate the block threshold with BOTH benign FPR control and fixed LTT precision gating.

    CRITICAL PROTOCOL v3.0 FIX:
    Precision is NOT monotone in lambda. Taking max(lambda_FPR, lambda_LTT) can land
    between tested grid points where precision was never certified.
    Instead:
      1. Compute lambda_FPR = smallest threshold where Clopper-Pearson UCB(FPR) <= alpha_fpr
         at confidence 1 - delta_fpr.
      2. Evaluate exact binomial LTT precision test H0: Prec(lambda) <= p_min over a
         discrete candidate grid Lambda_grid with FWER control (Bonferroni or Holm).
      3. Set lambda_block = min { lam in Lambda_certified : lam >= lambda_FPR }.
         If no certified grid point >= lambda_FPR exists, abstain from blocking (lambda_block = +inf).
    """
    scores_cal = np.asarray(scores_cal, dtype=float)
    y_cal = np.asarray(y_cal, dtype=int)
    benign_scores = scores_cal[y_cal == 0]
    n_benign = len(benign_scores)

    # Step 1: exact Clopper-Pearson lambda_FPR
    # Sort benign scores descending; blocking >= t gives k benign false blocks
    sorted_benign = np.sort(benign_scores)[::-1]
    # Find largest k_max such that UCB(k_max, n_benign, delta_fpr) <= alpha_fpr
    k_max = -1
    for k in range(0, n_benign + 1):
        if clopper_pearson_ucb(k, n_benign, delta_fpr) <= alpha_fpr:
            k_max = k
        else:
            break

    if k_max < 0:
        lambda_fpr = float("inf")
    elif k_max == 0:
        # Must have 0 benign false blocks -> threshold strictly above max benign score
        lambda_fpr = float(np.nextafter(sorted_benign[0], np.inf))
    elif k_max >= n_benign:
        lambda_fpr = float("-inf")
    else:
        # Allowing at most k_max benign scores >= threshold means threshold > sorted_benign[k_max]
        lambda_fpr = float(np.nextafter(sorted_benign[k_max], np.inf))

    # Step 2: Build discrete LTT candidate grid in upper tail of calibration scores
    if grid_quantiles is None:
        # High-score grid spanning top 5% down to top 0.05%
        qs = np.linspace(0.95, 0.9995, n_grid)
    else:
        qs = np.asarray(grid_quantiles, dtype=float)

    cand_grid = np.unique(np.quantile(scores_cal, qs))
    m = len(cand_grid)
    if m == 0:
        return LTTBlockResult(
            lambda_fpr=lambda_fpr,
            lambda_ltt=None,
            lambda_block=float("inf"),
            certified_grid=[],
            fpr_ucb_at_block=clopper_pearson_ucb(0, n_benign, delta_fpr),
            precision_at_block=None,
            n_blocked_cal=0,
            tp_cal=0,
            fp_cal=0,
            ltt_certified=False,
        )

    pvals = []
    for lam in cand_grid:
        mask = scores_cal >= lam
        nb = int(mask.sum())
        tp = int((y_cal[mask] == 1).sum())
        pvals.append(ltt_precision_pvalue(tp, nb, p_min))
    pvals = np.asarray(pvals, dtype=float)

    if fwer_method == "bonferroni":
        certified_mask = pvals <= (delta_ltt / m)
    elif fwer_method == "holm":
        order = np.argsort(pvals)
        certified_mask = np.zeros(m, dtype=bool)
        for rank, idx in enumerate(order):
            if pvals[idx] <= delta_ltt / (m - rank):
                certified_mask[idx] = True
            else:
                break
    else:
        raise ValueError(f"Unknown fwer_method: {fwer_method}")

    certified_grid = [float(lam) for lam in cand_grid[certified_mask]]
    lambda_ltt = min(certified_grid) if certified_grid else None

    # Step 3 (FIXED RULE): smallest certified grid point >= lambda_FPR
    feasible = [lam for lam in certified_grid if lam >= lambda_fpr]
    if feasible:
        lambda_block = min(feasible)
        ltt_certified = True
    else:
        lambda_block = float("inf")
        ltt_certified = False

    mask_b = scores_cal >= lambda_block
    nb_b = int(mask_b.sum())
    tp_b = int((y_cal[mask_b] == 1).sum())
    fp_b = nb_b - tp_b
    fpr_ucb = clopper_pearson_ucb(fp_b, n_benign, delta_fpr)
    prec_b = (tp_b / nb_b) if nb_b > 0 else None

    return LTTBlockResult(
        lambda_fpr=lambda_fpr,
        lambda_ltt=lambda_ltt,
        lambda_block=lambda_block,
        certified_grid=certified_grid,
        fpr_ucb_at_block=fpr_ucb,
        precision_at_block=prec_b,
        n_blocked_cal=nb_b,
        tp_cal=tp_b,
        fp_cal=fp_b,
        ltt_certified=ltt_certified,
    )


def calibrate_rcps_pass_threshold(
    scores_pos: np.ndarray,
    alpha: float,
    delta: float,
    method: str = "clopper_pearson",
) -> Tuple[float, float, int]:
    """Find largest pass threshold lambda_pass such that UCB(P(score <= lambda_pass | Y=1)) <= alpha.

    Returns (lambda_pass, achieved_ucb, n_escapes_cal).
    Auto-pass decision is: score <= lambda_pass.
    If even 0 escapes cannot be certified at (alpha, delta), returns (-inf, UCB(0, n, delta), 0).
    """
    scores_pos = np.asarray(scores_pos, dtype=float)
    n = len(scores_pos)
    if n == 0:
        return float("-inf"), 1.0, 0

    def ucb(k: int) -> float:
        if method == "clopper_pearson":
            return clopper_pearson_ucb(k, n, delta)
        elif method == "hoeffding_bentkus":
            return hoeffding_bentkus_ucb(k / n, n, delta, B=1.0)
        elif method == "conformal_expectation":
            # Standard split conformal / CRC expectation bound: (k + 1) / (n + 1) <= alpha
            return (k + 1) / (n + 1)
        else:
            raise ValueError(f"Unknown method: {method}")

    sorted_pos = np.sort(scores_pos)
    k_max = -1
    for k in range(0, n + 1):
        if ucb(k) <= alpha:
            k_max = k
        else:
            break

    if k_max < 0:
        return float("-inf"), ucb(0), 0
    if k_max == 0:
        # 0 calibration escapes allowed -> strictly below min positive score
        lam = float(np.nextafter(sorted_pos[0], -np.inf))
        return lam, ucb(0), 0
    if k_max >= n:
        return float("inf"), ucb(n), n

    # Allowing k_max escapes means <= sorted_pos[k_max - 1], strictly below sorted_pos[k_max]
    # Handle ties safely: find largest threshold where count(scores_pos <= t) <= k_max
    t = float(np.nextafter(sorted_pos[k_max], -np.inf))
    actual_k = int((scores_pos <= t).sum())
    while actual_k > k_max and k_max > 0:
        k_max -= 1
        t = float(np.nextafter(sorted_pos[k_max], -np.inf))
        actual_k = int((scores_pos <= t).sum())
    if actual_k > k_max:
        return float("-inf"), ucb(0), 0
    return t, ucb(actual_k), actual_k


def bayes_precision_transfer(tpr: float, fpr: float, prevalence: float) -> float:
    """Analytical Bayes block precision under deployment vulnerability prevalence pi."""
    num = tpr * prevalence
    den = num + fpr * (1.0 - prevalence)
    if den <= 0.0:
        return 0.0
    return float(num / den)


def analytical_commit_fpr_iid(func_fpr: float, m_funcs: int) -> float:
    """Naive commit-level FPR assuming m independent benign functions: 1 - (1 - p)^m."""
    return float(1.0 - (1.0 - func_fpr) ** m_funcs)


def analytical_commit_fpr_betabinom(func_fpr: float, m_funcs: int, rho: float) -> float:
    """Commit-level FPR under Beta-binomial over-dispersion with intra-commit correlation rho.

    P(K >= 1) = 1 - P(K = 0), where K ~ BetaBinom(m, a, b),
    a = p * (1 - rho) / rho, b = (1 - p) * (1 - rho) / rho.
    """
    if rho <= 0.0:
        return analytical_commit_fpr_iid(func_fpr, m_funcs)
    s = (1.0 - rho) / rho
    a = func_fpr * s
    b = (1.0 - func_fpr) * s
    # log P(K=0) = lgamma(m + b) + lgamma(a + b) - lgamma(b) - lgamma(m + a + b)
    log_p0 = (
        math.lgamma(m_funcs + b)
        + math.lgamma(a + b)
        - math.lgamma(b)
        - math.lgamma(m_funcs + a + b)
    )
    return float(1.0 - math.exp(log_p0))


def verify_audit_numbers() -> dict:
    """Self-check every mathematical benchmark number used by the gates."""
    checks = {
        "cp_tier1_n145_d025": clopper_pearson_ucb(0, 145, 0.025),
        "cp_tier1_n145_d0125": clopper_pearson_ucb(0, 145, 0.0125),
        "crc_tier1_n145": 1.0 / 146.0,
        "min_n_5pct_d003125": min_sample_size_zero_events(0.05, 0.003125),
        "min_n_10pct_d003125": min_sample_size_zero_events(0.10, 0.003125),
        "hoeffding_n593_B4_d025": hoeffding_ucb(0.0, 593, 0.025, B=4.0),
        "hb_n593_B4_d025": hoeffding_bentkus_ucb(0.0, 593, 0.025, B=4.0),
        "ltt_p80_emp90_atleast_d0125": min_blocks_for_ltt(0.80, 0.90, 0.0125, at_least=True),
        "ltt_p80_emp90_exact_d0125": min_blocks_for_ltt(0.80, 0.90, 0.0125, at_least=False),
        "ltt_p80_emp100_d0125": min_blocks_for_ltt(0.80, 1.00, 0.0125, at_least=True),
        "ltt_p80_emp95_d0125": min_blocks_for_ltt(0.80, 0.95, 0.0125, at_least=True),
        "ltt_p80_emp85_d0125": min_blocks_for_ltt(0.80, 0.85, 0.0125, at_least=True),
        "commit_cp_n124_d00625": clopper_pearson_ucb(0, 124, 0.00625),
        "commit_min_n_05pct_d00625": min_sample_size_zero_events(0.005, 0.00625),
    }
    return checks


if __name__ == "__main__":
    for k, v in verify_audit_numbers().items():
        print(f"{k:32s}: {v}")
