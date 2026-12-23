"""CERT-Gate v4 Final Verification Suite (earlier run):

1. Strict TRAIN-only model selection (commit-grouped 85/15 split strictly inside Clean PrimeVul train,
   zero valid/test peeking -> Proposition 1 independence between scorer selection and valid holds strictly).
2. Properly RECALIBRATED Minimum-Length Deferral Guard (char_len >= L_min applied BEFORE PT-RCPS
   calibration by setting guarded score = +inf for len < L_min while keeping full tier denominator n_k,
   giving a completely fair comparison against recalibrated LengthOnly).
3. Original Icyrockton/MegaVul release (megavul.json, 2.67 GB, not third-party ods01 CSV):
   - Audits official MegaVul benign vs. vulnerable line-count & char-length distributions, verifying
     Icyrockton/MegaVul's built-in LargeNonVulFunctionFilter (120 lines) vs. LargeVulFunctionFilter (800 lines).
   - Evaluates symmetrically line-bounded MegaVul-C++ (<= 120 lines, zero character cap, deduplicated
     against PrimeVul by normalized code hash and commit hash) on a commit-grouped 50/50 split.
4. Exact paired McNemar tests AND commit-clustered bootstrap 95% CIs (B=2,000) for:
   - Equal-auto-pass escape reduction (10%, 20%, 30% matched auto-pass) with exact missed counts (k/N)
     on BOTH PrimeVul and symmetrically line-bounded original MegaVul-C++ (<= 120 lines).
   - Exact +/-5% length-matched pairwise AUROC (LM-AUROC) gain over LengthOnly.
   - Joint cal+test commit-clustered bootstrap (B=1,000) for both unguarded AND recalibrated-guard PT-RCPS.
5. 500-split random 50/50 commit-grouped split-sensitivity analysis (reported strictly as split dispersion
   and empirical overshoot rates, never as a significance test).
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import beta as beta_dist
from scipy.stats import binom, binomtest, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoTokenizer

MITRE_2026_TOP25_SET = {
    "CWE-79", "CWE-78", "CWE-89", "CWE-306", "CWE-284",
    "CWE-94", "CWE-22", "CWE-502", "CWE-416", "CWE-862",
    "CWE-20", "CWE-787", "CWE-918", "CWE-287", "CWE-434",
    "CWE-122", "CWE-288", "CWE-269", "CWE-121", "CWE-125",
    "CWE-200", "CWE-863", "CWE-693", "CWE-77", "CWE-98",
}
CVE_RE = re.compile(r"CVE-(\d{4})-(\d+)")
CWE_RE = re.compile(r"CWE-\d+")
TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+|[^\sA-Za-z0-9_]")


def norm_code_hash(code: str) -> str:
    return hashlib.sha1(" ".join((code or "").split()).encode("utf-8", errors="ignore")).hexdigest()


def parse_cwes(val) -> List[str]:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return []
    s = " ".join(str(x) for x in val) if isinstance(val, (list, tuple, np.ndarray)) else str(val)
    return sorted(set(CWE_RE.findall(s.upper())))


def assign_tier(cwes: List[str], y: int) -> int:
    if y == 0:
        return 0
    return 1 if any(c in MITRE_2026_TOP25_SET for c in cwes) else 2


# ==================== EXACT STATISTICAL BOUNDS ====================
def cp_ucb(k: int, n: int, delta: float) -> float:
    if n <= 0 or k >= n:
        return 1.0
    return float(beta_dist.ppf(1.0 - delta, k + 1, n - k))


def hoeffding_bentkus_ucb(r_hat: float, n: int, delta: float) -> float:
    if n <= 0:
        return 1.0
    r_hat = max(0.0, min(1.0, float(r_hat)))
    u_hoeff = min(1.0, r_hat + math.sqrt(math.log(1.0 / delta) / (2.0 * n)))
    if r_hat == 0.0:
        u_bent = 1.0 - (delta ** (1.0 / n))
        return float(min(u_hoeff, u_bent))
    k = int(math.ceil(n * r_hat - 1e-12))
    lo, hi = r_hat, u_hoeff
    if math.e * binom.cdf(k, n, hi) > delta:
        return float(hi)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if math.e * binom.cdf(k, n, mid) <= delta:
            hi = mid
        else:
            lo = mid
        if hi - lo < 1e-9:
            break
    return float(min(u_hoeff, hi))


def calibrate_rcps_pass_func(
    scores_pos: np.ndarray, alpha: float, delta: float, conformal_exp: bool = False
) -> Tuple[float, float, int]:
    """Exact Clopper-Pearson (or expectation split-conformal) pass threshold.
    Handles +inf entries cleanly (e.g., guarded functions < L_min that always defer):
    if scores_pos contains +inf, they never pass for any finite lambda while remaining in n.
    """
    n = len(scores_pos)
    if n == 0:
        return float("-inf"), 1.0, 0
    s = np.sort(scores_pos)
    k_max = -1
    for k in range(n + 1):
        u = ((k + 1) / (n + 1)) if conformal_exp else cp_ucb(k, n, delta)
        if u <= alpha:
            k_max = k
        else:
            break
    if k_max < 0:
        return float("-inf"), cp_ucb(0, n, delta), 0
    # Candidate threshold is just below the (k_max+1)-th smallest positive score
    # Exclude +inf from threshold value
    if k_max >= n:
        finite = s[np.isfinite(s)]
        lam = float(finite[-1]) if len(finite) > 0 else float("-inf")
    else:
        val = float(s[k_max])
        if not math.isfinite(val):
            finite = s[np.isfinite(s)]
            lam = float(finite[-1]) if len(finite) > 0 else float("-inf")
        else:
            lam = float(np.nextafter(val, -np.inf))
    k_real = int((scores_pos <= lam).sum())
    return lam, cp_ucb(k_real, n, delta), k_real


def calibrate_pass_commit_clustered(
    scores_pos: np.ndarray, cids_pos: np.ndarray, alpha: float, delta: float
) -> Tuple[float, float, int]:
    if len(scores_pos) == 0:
        return float("-inf"), 1.0, 0
    g = defaultdict(list)
    for s, c in zip(scores_pos, cids_pos):
        g[c].append(float(s))
    c_arrs = [np.asarray(v, dtype=np.float64) for v in g.values()]
    C = len(c_arrs)
    if hoeffding_bentkus_ucb(0.0, C, delta) > alpha:
        return float("-inf"), hoeffding_bentkus_ucb(0.0, C, delta), C
    uniq = np.unique(scores_pos[np.isfinite(scores_pos)])
    cands = np.concatenate([[float("-inf")], np.nextafter(uniq, -np.inf)])
    lo, hi = 0, len(cands) - 1
    best_idx = 0
    best_ucb = hoeffding_bentkus_ucb(0.0, C, delta)
    while lo <= hi:
        mid = (lo + hi) // 2
        lam = float(cands[mid])
        r_hat = float(np.mean([np.mean(arr <= lam) for arr in c_arrs]))
        u = hoeffding_bentkus_ucb(r_hat, C, delta)
        if u <= alpha:
            best_idx = mid
            best_ucb = u
            lo = mid + 1
        else:
            hi = mid - 1
    return float(cands[best_idx]), float(best_ucb), C


def calibrate_block_commit_clustered(
    scores: np.ndarray, y: np.ndarray, cids: np.ndarray,
    alpha_fpr: float = 0.005, delta_fpr: float = 0.0125,
    p_min: float = 0.80, delta_ltt: float = 0.0125, m_grid: int = 20,
) -> Dict:
    neg_mask = (y == 0)
    neg_scores = scores[neg_mask]
    neg_cids = cids[neg_mask]
    g_neg = defaultdict(list)
    for s, c in zip(neg_scores, neg_cids):
        g_neg[c].append(float(s))
    neg_groups = [np.asarray(v, dtype=np.float64) for v in g_neg.values()]
    C0 = len(neg_groups)

    # Empirical intra-commit ICC at 0.5% FPR operating point
    tau_05 = float(np.quantile(neg_scores, 1.0 - alpha_fpr))
    flags = (neg_scores >= tau_05).astype(np.float64)
    p_bar = float(flags.mean())
    if 0.0 < p_bar < 1.0 and C0 > 2:
        ns_c = np.array([len(v) for v in neg_groups], dtype=np.float64)
        means_c = np.array([float((v >= tau_05).mean()) for v in neg_groups], dtype=np.float64)
        N_tot = float(ns_c.sum())
        msb = float(np.sum(ns_c * (means_c - p_bar) ** 2)) / max(1.0, C0 - 1.0)
        msw = float(np.sum(ns_c * means_c * (1.0 - means_c))) / max(1.0, N_tot - C0)
        k0 = (N_tot - float(np.sum(ns_c ** 2)) / N_tot) / max(1.0, C0 - 1.0)
        denom = msb + (k0 - 1.0) * msw
        icc_rho = float(max(0.0, (msb - msw) / denom)) if denom > 0 else 0.0
    else:
        icc_rho = 0.0

    # Commit-clustered HB FPR bound
    zero_ucb_commit = hoeffding_bentkus_ucb(0.0, C0, delta_fpr)
    if zero_ucb_commit > alpha_fpr:
        lam_fpr_commit = float("inf")
        commit_fpr_certifiable = False
    else:
        commit_fpr_certifiable = True
        grid_fpr = np.unique(np.quantile(neg_scores, np.linspace(0.90, 1.0, 400)))
        lam_fpr_commit = float("inf")
        for lam in grid_fpr:
            r_hat = float(np.mean([np.mean(arr >= lam) for arr in neg_groups]))
            if hoeffding_bentkus_ucb(r_hat, C0, delta_fpr) <= alpha_fpr:
                lam_fpr_commit = float(lam)
                break

    # Function-level CP FPR bound for comparison
    s_neg_desc = np.sort(neg_scores)[::-1]
    n0 = len(s_neg_desc)
    lam_fpr_func = float("inf")
    for k in range(n0 + 1):
        if cp_ucb(k, n0, delta_fpr) <= alpha_fpr:
            lam_fpr_func = float(np.nextafter(s_neg_desc[k], np.inf)) if k < n0 else float(s_neg_desc[-1])
        else:
            break

    # Commit-level grid-snapping LTT precision test
    grid = np.unique(np.quantile(scores, np.linspace(0.95, 0.9995, m_grid)))
    bonf_d = delta_ltt / max(1, len(grid))
    g_all = defaultdict(list)
    for s, yi, c in zip(scores, y, cids):
        g_all[c].append((float(s), int(yi)))

    cert_commit, cert_func = [], []
    for lam in grid:
        n_c, s_c = 0, 0
        for items in g_all.values():
            blk = [yi for sv, yi in items if sv >= lam]
            if blk:
                n_c += 1
                if any(yi == 1 for yi in blk):
                    s_c += 1
        if n_c > 0 and float(binom.sf(s_c - 1, n_c, p_min)) <= bonf_d:
            cert_commit.append(float(lam))
        m_b = (scores >= lam)
        n_f = int(m_b.sum())
        if n_f > 0:
            s_f = int((m_b & (y == 1)).sum())
            if float(binom.sf(s_f - 1, n_f, p_min)) <= bonf_d:
                cert_func.append(float(lam))

    cands_c = [lam for lam in cert_commit if lam >= lam_fpr_commit]
    lam_blk_commit = min(cands_c) if cands_c else float("inf")
    cands_f = [lam for lam in cert_func if lam >= lam_fpr_func]
    lam_blk_func = min(cands_f) if cands_f else float("inf")

    return {
        "n_benign_commits": C0,
        "commit_fpr_zero_ucb_pct": round(100.0 * zero_ucb_commit, 3),
        "commit_fpr_certifiable_at_alpha": commit_fpr_certifiable,
        "empirical_benign_icc_rho": round(icc_rho, 4),
        "lam_fpr_commit": lam_fpr_commit,
        "lam_fpr_func": lam_fpr_func,
        "lam_block_commit": lam_blk_commit,
        "lam_block_func": lam_blk_func,
        "ltt_certified_commit": bool(math.isfinite(lam_blk_commit)),
        "ltt_certified_func": bool(math.isfinite(lam_blk_func)),
    }


# ==================== EXACT +/-5% LENGTH-MATCHED PAIRWISE AUROC ====================
def compute_length_matched_auroc(scores: np.ndarray, y: np.ndarray, char_lens: np.ndarray, tol_frac: float = 0.05) -> Dict:
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    neg_lens = char_lens[neg_idx]
    neg_scores = scores[neg_idx]
    order = np.argsort(neg_lens)
    neg_lens_s = neg_lens[order]
    neg_scores_s = neg_scores[order]

    per_pos = []
    n_pairs = 0
    for pi in pos_idx:
        L = char_lens[pi]
        lo = np.searchsorted(neg_lens_s, L * (1.0 - tol_frac), side="left")
        hi = np.searchsorted(neg_lens_s, L * (1.0 + tol_frac), side="right")
        if hi <= lo:
            continue
        ns = neg_scores_s[lo:hi]
        ps = scores[pi]
        wins = float((ps > ns).sum()) + 0.5 * float((ps == ns).sum())
        per_pos.append(wins / len(ns))
        n_pairs += len(ns)

    wq_vals = []
    q_bins = pd.qcut(char_lens, q=5, labels=False, duplicates="drop")
    for q in range(5):
        qm = (q_bins == q)
        if y[qm].sum() > 0 and (y[qm] == 0).sum() > 0:
            wq_vals.append(float(roc_auc_score(y[qm], scores[qm])))

    return {
        "length_matched_auroc": round(float(np.mean(per_pos)) if per_pos else 0.5, 4),
        "n_matched_pos": len(per_pos),
        "n_matched_pairs": int(n_pairs),
        "within_quintile_auroc": round(float(np.mean(wq_vals)) if wq_vals else 0.5, 4),
    }


# ==================== EQUAL-AUTO-PASS PARETO + MCNEMAR + COMMIT BOOTSTRAP CIs ====================
def eval_equal_autopass_with_ci(
    s_model: np.ndarray, s_len: np.ndarray, y: np.ndarray, tiers: np.ndarray, cids: np.ndarray,
    targets_pct: Sequence[float] = (5, 10, 15, 20, 25, 30, 40),
    B: int = 2000, seed: int = 42,
) -> List[Dict]:
    """Exact matched auto-pass comparison with missed vulnerability counts (k/N),
    exact two-sided McNemar test on discordant vulnerable functions, AND
    commit-clustered bootstrap 95% CI on escape reduction (delta_esc_all, delta_esc_t1)."""
    pos = (y == 1)
    t1 = (tiers == 1)
    n_pos = int(pos.sum())
    n_t1 = int(t1.sum())

    # Pre-index commits for fast bootstrap
    g = defaultdict(list)
    for idx, c in enumerate(cids):
        g[c].append(idx)
    groups = [np.asarray(v, dtype=np.int32) for v in g.values()]
    n_g = len(groups)

    # Precompute thresholds at each target auto-pass rate
    rows = []
    for tp in targets_pct:
        q = tp / 100.0
        lm_m = float(np.quantile(s_model, q))
        lm_l = float(np.quantile(s_len, q))
        pm_m = (s_model <= lm_m)
        pm_l = (s_len <= lm_l)

        k_all_m = int((pm_m & pos).sum())
        k_all_l = int((pm_l & pos).sum())
        k_t1_m = int((pm_m & t1).sum())
        k_t1_l = int((pm_l & t1).sum())

        # Exact two-sided McNemar on ALL vulnerable functions:
        # b = missed by length, caught by model; c = missed by model, caught by length
        b_all = int((pm_l & (~pm_m) & pos).sum())
        c_all = int((pm_m & (~pm_l) & pos).sum())
        p_mcnemar_all = float(binomtest(b_all, b_all + c_all, 0.5, alternative="two-sided").pvalue) if (b_all + c_all) > 0 else 1.0

        b_t1 = int((pm_l & (~pm_m) & t1).sum())
        c_t1 = int((pm_m & (~pm_l) & t1).sum())
        p_mcnemar_t1 = float(binomtest(b_t1, b_t1 + c_t1, 0.5, alternative="two-sided").pvalue) if (b_t1 + c_t1) > 0 else 1.0

        entry = {
            "target_autopass_pct": tp,
            "realized_autopass_model_pct": round(100.0 * float(pm_m.mean()), 2),
            "realized_autopass_len_pct": round(100.0 * float(pm_l.mean()), 2),
            "k_all_model": k_all_m,
            "k_all_len": k_all_l,
            "n_all": n_pos,
            "esc_all_pct": round(100.0 * k_all_m / max(1, n_pos), 2),
            "esc_all_len_pct": round(100.0 * k_all_l / max(1, n_pos), 2),
            "delta_esc_all_pp": round(100.0 * (k_all_l - k_all_m) / max(1, n_pos), 2),
            "mcnemar_all_b_c": [b_all, c_all],
            "mcnemar_all_p": round(p_mcnemar_all, 5),
            "k_t1_model": k_t1_m,
            "k_t1_len": k_t1_l,
            "n_t1": n_t1,
            "esc_t1_pct": round(100.0 * k_t1_m / max(1, n_t1), 2),
            "esc_t1_len_pct": round(100.0 * k_t1_l / max(1, n_t1), 2),
            "delta_esc_t1_pp": round(100.0 * (k_t1_l - k_t1_m) / max(1, n_t1), 2),
            "mcnemar_t1_b_c": [b_t1, c_t1],
            "mcnemar_t1_p": round(p_mcnemar_t1, 5),
        }

        # Commit-clustered bootstrap CIs for the headline operating points (10%, 20%, 30%)
        if tp in (10, 20, 30) and B > 0:
            rng = np.random.RandomState(seed + int(tp))
            # Per-commit sufficient stats for super-fast commit bootstrap (re-quantile inside draw!)
            d_all_boot, d_t1_boot, rr_all_boot = [], [], []
            for _ in range(B):
                draw = rng.randint(0, n_g, size=n_g)
                idx_b = np.concatenate([groups[i] for i in draw])
                sm_b, sl_b, yb, tb = s_model[idx_b], s_len[idx_b], y[idx_b], tiers[idx_b]
                p_b = (yb == 1)
                t1_b = (tb == 1)
                if p_b.sum() == 0 or t1_b.sum() == 0:
                    continue
                pm_mb = sm_b <= float(np.quantile(sm_b, q))
                pm_lb = sl_b <= float(np.quantile(sl_b, q))
                ea_m = 100.0 * float((pm_mb & p_b).sum()) / float(p_b.sum())
                ea_l = 100.0 * float((pm_lb & p_b).sum()) / float(p_b.sum())
                et_m = 100.0 * float((pm_mb & t1_b).sum()) / float(t1_b.sum())
                et_l = 100.0 * float((pm_lb & t1_b).sum()) / float(t1_b.sum())
                d_all_boot.append(ea_l - ea_m)
                d_t1_boot.append(et_l - et_m)
                if ea_l > 0:
                    rr_all_boot.append(ea_m / ea_l)
            da = np.asarray(d_all_boot)
            dt = np.asarray(d_t1_boot)
            p_all_b = min(1.0, 2.0 * min(float(np.mean(da <= 0.0)), float(np.mean(da >= 0.0))))
            p_t1_b = min(1.0, 2.0 * min(float(np.mean(dt <= 0.0)), float(np.mean(dt >= 0.0))))
            entry["boot_delta_esc_all_pp"] = {
                "mean": round(float(da.mean()), 2),
                "ci95": [round(float(np.percentile(da, 2.5)), 2), round(float(np.percentile(da, 97.5)), 2)],
                "p_two_sided": round(p_all_b, 5),
            }
            entry["boot_delta_esc_t1_pp"] = {
                "mean": round(float(dt.mean()), 2),
                "ci95": [round(float(np.percentile(dt, 2.5)), 2), round(float(np.percentile(dt, 97.5)), 2)],
                "p_two_sided": round(p_t1_b, 5),
            }
            if rr_all_boot:
                rr = np.asarray(rr_all_boot)
                entry["boot_escape_ratio_model_over_len"] = {
                    "mean": round(float(rr.mean()), 3),
                    "ci95": [round(float(np.percentile(rr, 2.5)), 3), round(float(np.percentile(rr, 97.5)), 3)],
                }
        rows.append(entry)
    return rows


# ==================== JOINT CAL+TEST COMMIT BOOTSTRAP (INCLUDING RECALIBRATED GUARD & LM-AUROC) ====================
def joint_cal_test_commit_bootstrap(
    s_cal: np.ndarray, y_cal: np.ndarray, t_cal: np.ndarray, cid_cal: np.ndarray, len_cal: np.ndarray,
    s_te: np.ndarray, y_te: np.ndarray, t_te: np.ndarray, cid_te: np.ndarray, len_te: np.ndarray,
    alpha_t1: float = 0.05, alpha_t2: float = 0.05, delta: float = 0.05,
    min_len_guard: int = 183, B: int = 1000, seed: int = 42,
) -> Dict:
    rng = np.random.RandomState(seed)
    d4 = delta / 4.0

    def _grp(cids):
        g = defaultdict(list)
        for i, c in enumerate(cids):
            g[c].append(i)
        return [np.asarray(v, dtype=np.int32) for v in g.values()]

    g_cal = _grp(cid_cal)
    g_te = _grp(cid_te)
    nc, nt = len(g_cal), len(g_te)

    # Fixed thresholds on original valid (unguarded + recalibrated-guard)
    l1_f, _, _ = calibrate_rcps_pass_func(s_cal[t_cal == 1], alpha_t1, d4)
    l2_f, _, _ = calibrate_rcps_pass_func(s_cal[t_cal == 2], alpha_t2, d4)
    lam_m_fixed = min(l1_f, l2_f)
    ll1_f, _, _ = calibrate_rcps_pass_func(len_cal[t_cal == 1].astype(float), alpha_t1, d4)
    ll2_f, _, _ = calibrate_rcps_pass_func(len_cal[t_cal == 2].astype(float), alpha_t2, d4)
    lam_l_fixed = min(ll1_f, ll2_f)

    d_auroc, d_lm_auroc = [], []
    d_ap_test_only, d_ap_joint, d_ap_guard_recal_joint = [], [], []

    for b_i in range(B):
        idx_c = np.concatenate([g_cal[i] for i in rng.randint(0, nc, size=nc)])
        idx_t = np.concatenate([g_te[i] for i in rng.randint(0, nt, size=nt)])

        sc, yc, tc, lc = s_cal[idx_c], y_cal[idx_c], t_cal[idx_c], len_cal[idx_c].astype(float)
        st, yt, tt, lt = s_te[idx_t], y_te[idx_t], t_te[idx_t], len_te[idx_t].astype(float)
        if yt.sum() == 0 or (yt == 0).sum() == 0 or (tc == 1).sum() == 0 or (tc == 2).sum() == 0:
            continue

        d_auroc.append(float(roc_auc_score(yt, st) - roc_auc_score(yt, lt)))

        # Compute LM-AUROC bootstrap on first 200 draws (fast, tight 95% CI)
        if b_i < 200:
            lm_m = compute_length_matched_auroc(st, yt, lt, tol_frac=0.05)["length_matched_auroc"]
            lm_l = compute_length_matched_auroc(lt, yt, lt, tol_frac=0.05)["length_matched_auroc"]
            d_lm_auroc.append(lm_m - lm_l)

        # Test-only delta auto-pass
        d_ap_test_only.append(100.0 * (float((st <= lam_m_fixed).mean()) - float((lt <= lam_l_fixed).mean())))

        # Joint cal+test unguarded
        l1, _, _ = calibrate_rcps_pass_func(sc[tc == 1], alpha_t1, d4)
        l2, _, _ = calibrate_rcps_pass_func(sc[tc == 2], alpha_t2, d4)
        ll1, _, _ = calibrate_rcps_pass_func(lc[tc == 1], alpha_t1, d4)
        ll2, _, _ = calibrate_rcps_pass_func(lc[tc == 2], alpha_t2, d4)
        d_ap_joint.append(100.0 * (float((st <= min(l1, l2)).mean()) - float((lt <= min(ll1, ll2)).mean())))

        # Joint cal+test RECALIBRATED min-length guard (guard BEFORE calibration!)
        sc_g = np.where(lc >= min_len_guard, sc, float("inf"))
        st_g = np.where(lt >= min_len_guard, st, float("inf"))
        lc_g = np.where(lc >= min_len_guard, lc, float("inf"))
        lt_g = np.where(lt >= min_len_guard, lt, float("inf"))
        g1, _, _ = calibrate_rcps_pass_func(sc_g[tc == 1], alpha_t1, d4)
        g2, _, _ = calibrate_rcps_pass_func(sc_g[tc == 2], alpha_t2, d4)
        gl1, _, _ = calibrate_rcps_pass_func(lc_g[tc == 1], alpha_t1, d4)
        gl2, _, _ = calibrate_rcps_pass_func(lc_g[tc == 2], alpha_t2, d4)
        d_ap_guard_recal_joint.append(100.0 * (float((st_g <= min(g1, g2)).mean()) - float((lt_g <= min(gl1, gl2)).mean())))

    def _summ(arr):
        a = np.asarray(arr, dtype=np.float64)
        lo, hi = np.percentile(a, [2.5, 97.5])
        p2 = min(1.0, 2.0 * min(float(np.mean(a <= 0.0)), float(np.mean(a >= 0.0))))
        return {
            "mean": round(float(a.mean()), 4), "sd": round(float(a.std(ddof=1)), 4),
            "ci95": [round(float(lo), 4), round(float(hi), 4)], "p_two_sided": round(p2, 5),
        }

    return {
        "B": B,
        "delta_auroc_commit_boot": _summ(d_auroc),
        "delta_lm_auroc_commit_boot_200": _summ(d_lm_auroc),
        "delta_autopass_pp_test_only_boot": _summ(d_ap_test_only),
        "delta_autopass_pp_JOINT_cal_test_boot": _summ(d_ap_joint),
        "delta_autopass_pp_RECAL_GUARD_JOINT_boot": _summ(d_ap_guard_recal_joint),
    }


def multi_split_sensitivity_study(
    s_pool: np.ndarray, y_pool: np.ndarray, t_pool: np.ndarray, cid_pool: np.ndarray, len_pool: np.ndarray,
    alpha_t1: float = 0.05, alpha_t2: float = 0.05, delta: float = 0.05,
    min_len_guard: int = 183, n_splits: int = 500, seed: int = 123,
) -> Dict:
    """Split-sensitivity dispersion & overshoot audit across 500 random 50/50 commit-grouped partitions
    of pooled valid+test (explicitly reported as split dispersion, NOT an independent significance test).
    Includes BOTH unguarded PT-RCPS and RECALIBRATED min-length guard PT-RCPS!
    """
    rng = np.random.RandomState(seed)
    d4 = delta / 4.0
    g = defaultdict(list)
    for idx, c in enumerate(cid_pool):
        g[c].append(idx)
    groups = [np.asarray(v, dtype=np.int32) for v in g.values()]
    n_g = len(groups)
    half = n_g // 2

    pt_ap, pt_t1, pt_t2, pt_all = [], [], [], []
    sm_ap, sm_t1, sm_t2, sm_all = [], [], [], []
    len_pt_ap, d_ap_splits = [], []
    grd_ap, len_grd_ap, d_grd_splits = [], [], []

    for _ in range(n_splits):
        perm = rng.permutation(n_g)
        c_idx = np.concatenate([groups[i] for i in perm[:half]])
        t_idx = np.concatenate([groups[i] for i in perm[half:]])

        sc, yc, tc, lc = s_pool[c_idx], y_pool[c_idx], t_pool[c_idx], len_pool[c_idx].astype(float)
        st, yt, tt, lt = s_pool[t_idx], y_pool[t_idx], t_pool[t_idx], len_pool[t_idx].astype(float)
        if (tt == 1).sum() == 0 or (tt == 2).sum() == 0:
            continue

        # Unguarded PT-RCPS
        l1, _, _ = calibrate_rcps_pass_func(sc[tc == 1], alpha_t1, d4)
        l2, _, _ = calibrate_rcps_pass_func(sc[tc == 2], alpha_t2, d4)
        pm_pt = st <= min(l1, l2)

        ll1, _, _ = calibrate_rcps_pass_func(lc[tc == 1], alpha_t1, d4)
        ll2, _, _ = calibrate_rcps_pass_func(lc[tc == 2], alpha_t2, d4)
        pm_l = lt <= min(ll1, ll2)

        # Recalibrated min-length guard PT-RCPS (guard BEFORE calibration!)
        sc_g = np.where(lc >= min_len_guard, sc, float("inf"))
        st_g = np.where(lt >= min_len_guard, st, float("inf"))
        lc_g = np.where(lc >= min_len_guard, lc, float("inf"))
        lt_g = np.where(lt >= min_len_guard, lt, float("inf"))
        g1, _, _ = calibrate_rcps_pass_func(sc_g[tc == 1], alpha_t1, d4)
        g2, _, _ = calibrate_rcps_pass_func(sc_g[tc == 2], alpha_t2, d4)
        gl1, _, _ = calibrate_rcps_pass_func(lc_g[tc == 1], alpha_t1, d4)
        gl2, _, _ = calibrate_rcps_pass_func(lc_g[tc == 2], alpha_t2, d4)
        pm_gm = st_g <= min(g1, g2)
        pm_gl = lt_g <= min(gl1, gl2)

        # Expectation split-conformal (Sahin & Mert)
        lam_sm, _, _ = calibrate_rcps_pass_func(sc[yc == 1], alpha_t2, delta, conformal_exp=True)
        pm_sm = st <= lam_sm

        pt_ap.append(100.0 * float(pm_pt.mean()))
        len_pt_ap.append(100.0 * float(pm_l.mean()))
        d_ap_splits.append(100.0 * (float(pm_pt.mean()) - float(pm_l.mean())))
        grd_ap.append(100.0 * float(pm_gm.mean()))
        len_grd_ap.append(100.0 * float(pm_gl.mean()))
        d_grd_splits.append(100.0 * (float(pm_gm.mean()) - float(pm_gl.mean())))

        pt_t1.append(100.0 * float((pm_pt & (tt == 1)).sum()) / float((tt == 1).sum()))
        pt_t2.append(100.0 * float((pm_pt & (tt == 2)).sum()) / float((tt == 2).sum()))
        pt_all.append(100.0 * float((pm_pt & (yt == 1)).sum()) / float((yt == 1).sum()))
        sm_ap.append(100.0 * float(pm_sm.mean()))
        sm_t1.append(100.0 * float((pm_sm & (tt == 1)).sum()) / float((tt == 1).sum()))
        sm_t2.append(100.0 * float((pm_sm & (tt == 2)).sum()) / float((tt == 2).sum()))
        sm_all.append(100.0 * float((pm_sm & (yt == 1)).sum()) / float((yt == 1).sum()))

    pt_t1_a, pt_t2_a = np.asarray(pt_t1), np.asarray(pt_t2)
    sm_t1_a, sm_t2_a = np.asarray(sm_t1), np.asarray(sm_t2)
    d_ap_a = np.asarray(d_ap_splits)
    d_grd_a = np.asarray(d_grd_splits)

    return {
        "n_splits": len(pt_ap),
        "pt_rcps_autopass_mean_sd": [round(float(np.mean(pt_ap)), 2), round(float(np.std(pt_ap, ddof=1)), 2)],
        "len_pt_rcps_autopass_mean_sd": [round(float(np.mean(len_pt_ap)), 2), round(float(np.std(len_pt_ap, ddof=1)), 2)],
        "delta_autopass_vs_len_mean_sd": [round(float(d_ap_a.mean()), 2), round(float(d_ap_a.std(ddof=1)), 2)],
        "recal_guard_autopass_mean_sd": [round(float(np.mean(grd_ap)), 2), round(float(np.std(grd_ap, ddof=1)), 2)],
        "len_recal_guard_autopass_mean_sd": [round(float(np.mean(len_grd_ap)), 2), round(float(np.std(len_grd_ap, ddof=1)), 2)],
        "delta_recal_guard_vs_len_mean_sd": [round(float(d_grd_a.mean()), 2), round(float(d_grd_a.std(ddof=1)), 2)],
        "pt_rcps_mean_esc_all_t1_t2": [round(float(np.mean(pt_all)), 2), round(float(np.mean(pt_t1_a)), 2), round(float(np.mean(pt_t2_a)), 2)],
        "pt_rcps_overshoot_t1_gt_5pct": round(100.0 * float(np.mean(pt_t1_a > 5.0)), 2),
        "pt_rcps_overshoot_t2_gt_5pct": round(100.0 * float(np.mean(pt_t2_a > 5.0)), 2),
        "pt_rcps_overshoot_either_gt_5pct": round(100.0 * float(np.mean((pt_t1_a > 5.0) | (pt_t2_a > 5.0))), 2),
        "sahin_mert_autopass_mean_sd": [round(float(np.mean(sm_ap)), 2), round(float(np.std(sm_ap, ddof=1)), 2)],
        "sahin_mert_mean_esc_all_t1_t2": [round(float(np.mean(sm_all)), 2), round(float(np.mean(sm_t1_a)), 2), round(float(np.mean(sm_t2_a)), 2)],
        "sahin_mert_overshoot_t1_gt_5pct": round(100.0 * float(np.mean(sm_t1_a > 5.0)), 2),
        "sahin_mert_overshoot_t2_gt_5pct": round(100.0 * float(np.mean(sm_t2_a > 5.0)), 2),
        "sahin_mert_overshoot_either_gt_5pct": round(100.0 * float(np.mean((sm_t1_a > 5.0) | (sm_t2_a > 5.0))), 2),
    }


def eval_single_split_complete(
    s_cal, y_cal, t_cal, cid_cal, len_cal,
    s_te, y_te, t_te, cid_te, len_te,
    alpha_t1=0.05, alpha_t2=0.05, alpha_fpr=0.005, p_min=0.80, delta=0.05,
    min_len_guard: int = 183,
) -> Dict:
    d4 = delta / 4.0
    pos = y_te == 1
    neg = y_te == 0
    t1 = t_te == 1
    t2 = t_te == 2
    q_bins = pd.qcut(len_te, q=5, labels=False, duplicates="drop")
    q1_m = q_bins == 0

    def _m(pass_m, block_m):
        block_m = block_m & (~pass_m)
        tp_b = int((block_m & pos).sum())
        fp_b = int((block_m & neg).sum())
        nb = tp_b + fp_b
        k_all = int((pass_m & pos).sum())
        k_t1 = int((pass_m & t1).sum())
        k_t2 = int((pass_m & t2).sum())
        n_t1 = max(1, int(t1.sum()))
        p_gt5 = float(binom.sf(k_t1 - 1, n_t1, 0.05)) if k_t1 > 0 else 1.0
        return {
            "auto_pass_pct": round(100.0 * float(pass_m.mean()), 2),
            "auto_block_pct": round(100.0 * float(block_m.mean()), 2),
            "defer_pct": round(100.0 * float((~pass_m & ~block_m).mean()), 2),
            "k_all_esc": k_all,
            "k_t1_esc": k_t1,
            "k_t2_esc": k_t2,
            "esc_all_pct": round(100.0 * k_all / max(1, int(pos.sum())), 2),
            "esc_t1_pct": round(100.0 * k_t1 / n_t1, 2),
            "esc_t2_pct": round(100.0 * k_t2 / max(1, int(t2.sum())), 2),
            "q1_esc_pct": round(100.0 * float((pass_m & pos & q1_m).sum()) / max(1, int((pos & q1_m).sum())), 2),
            "fpr_block_pct": round(100.0 * fp_b / max(1, int(neg.sum())), 3),
            "block_prec_pct": round(100.0 * tp_b / nb, 2) if nb > 0 else None,
            "t1_n": n_t1,
            "p_t1_gt_5pct": round(p_gt5, 4),
        }

    # 1. CERT-Gate PT-RCPS (unguarded)
    l1, _, _ = calibrate_rcps_pass_func(s_cal[t_cal == 1], alpha_t1, d4)
    l2, _, _ = calibrate_rcps_pass_func(s_cal[t_cal == 2], alpha_t2, d4)
    lam_pass = min(l1, l2)
    blk_info = calibrate_block_commit_clustered(s_cal, y_cal, cid_cal, alpha_fpr, d4, p_min, d4)
    lam_blk = blk_info["lam_block_commit"]

    m_pt5 = _m(s_te <= lam_pass, s_te >= lam_blk)
    m_pt5["ltt_certified_commit"] = blk_info["ltt_certified_commit"]
    m_pt5["ltt_certified_func"] = blk_info["ltt_certified_func"]

    # 1b. Commit-clustered pass verification
    lc1, _, nc1 = calibrate_pass_commit_clustered(s_cal[t_cal == 1], cid_cal[t_cal == 1], alpha_t1, d4)
    lc2, _, nc2 = calibrate_pass_commit_clustered(s_cal[t_cal == 2], cid_cal[t_cal == 2], alpha_t2, d4)
    m_pt5_cc = _m(s_te <= min(lc1, lc2), s_te >= lam_blk)
    m_pt5_cc["n_t1_commits_cal"] = nc1
    m_pt5_cc["n_t2_commits_cal"] = nc2

    # 1c. Strict Tier-1 (alpha1=3%, alpha2=5%)
    l1s, _, _ = calibrate_rcps_pass_func(s_cal[t_cal == 1], 0.03, d4)
    m_pt35 = _m(s_te <= min(l1s, l2), s_te >= lam_blk)

    # 2. PROPERLY RECALIBRATED Minimum-Length Deferral Guard (Item 3 fix!)
    # Guard is applied BEFORE calibration: functions < min_len_guard get score +inf (always deferred),
    # while all Tier-k calibration positives remain in the denominator n_k.
    sc_g = np.where(len_cal >= min_len_guard, s_cal.astype(float), float("inf"))
    st_g = np.where(len_te >= min_len_guard, s_te.astype(float), float("inf"))
    g1, _, _ = calibrate_rcps_pass_func(sc_g[t_cal == 1], alpha_t1, d4)
    g2, _, _ = calibrate_rcps_pass_func(sc_g[t_cal == 2], alpha_t2, d4)
    lam_guard_recal = min(g1, g2)
    m_guard_recal = _m(st_g <= lam_guard_recal, s_te >= lam_blk)
    m_guard_recal["min_len_guard_chars"] = min_len_guard
    m_guard_recal["lam_guard_recal"] = lam_guard_recal if math.isfinite(lam_guard_recal) else None

    # Also keep post-hoc guard strictly for comparison/transparency
    m_guard_posthoc = _m((s_te <= lam_pass) & (len_te >= min_len_guard), s_te >= lam_blk)

    # 3. Sahin & Mert (2026) Mondrian Conformal Deferral
    l_sm, _, _ = calibrate_rcps_pass_func(s_cal[y_cal == 1], alpha_t2, delta, conformal_exp=True)
    neg_s = np.sort(s_cal[y_cal == 0])
    tau_b = float(neg_s[min(len(neg_s) - 1, int(math.ceil((1.0 - alpha_fpr) * (len(neg_s) + 1))) - 1)])
    m_sm = _m(s_te <= l_sm, s_te >= tau_b)

    # 4. VD-S single-threshold (FPR=0.5%, zero deferral)
    m_vds = _m(s_te < tau_b, s_te >= tau_b)

    return {
        "PT_RCPS_a5": m_pt5,
        "PT_RCPS_a5_CommitClusteredPass": m_pt5_cc,
        "PT_RCPS_a1_3_a2_5": m_pt35,
        "PT_RCPS_MinLenGuard_Recal": m_guard_recal,
        "PT_RCPS_MinLenGuard_PostHoc": m_guard_posthoc,
        "Sahin_Mert_a5": m_sm,
        "VD_S_FPR05": m_vds,
        "block_cluster_audit": blk_info,
    }


def eval_paired_exact(scores_paired: np.ndarray, y_paired: np.ndarray) -> Dict:
    even_y = y_paired[0::2]
    sv = np.where(even_y == 1, scores_paired[0::2], scores_paired[1::2])
    sb = np.where(even_y == 0, scores_paired[0::2], scores_paired[1::2])
    wins = int((sv > sb).sum())
    losses = int((sv < sb).sum())
    ties = int((sv == sb).sum())
    n_pairs = len(sv)
    p_all = float(binomtest(wins, n_pairs, 0.5, alternative="two-sided").pvalue)
    p_notie = float(binomtest(wins, wins + losses, 0.5, alternative="two-sided").pvalue) if (wins + losses) > 0 else 1.0
    return {
        "paired_auroc": round(float(roc_auc_score(y_paired, scores_paired)), 4),
        "wins": wins, "losses": losses, "ties": ties, "n_pairs": n_pairs,
        "paired_win_pct": round(100.0 * wins / n_pairs, 2),
        "p_two_sided_vs_50pct": round(p_all, 4),
        "p_two_sided_excl_ties": round(p_notie, 4),
    }


# ==================== FAST L4 EMBEDDING EXTRACTOR ====================
def extract_encoder_embeddings(
    model_id: str,
    split_texts: Dict[str, List[str]],
    lengths: Sequence[int],
    ckpt_dir: Path,
    tag: str,
    max_tokens_per_batch: int = 24576,
) -> Dict[int, Dict[str, Path]]:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    lengths = sorted(lengths)
    paths: Dict[int, Dict[str, Path]] = {L: {} for L in lengths}

    all_ok = all((ckpt_dir / f"{tag}_L{L}_{sp}.npz").exists() for L in lengths for sp in split_texts)
    if all_ok:
        for L in lengths:
            for sp in split_texts:
                paths[L][sp] = ckpt_dir / f"{tag}_L{L}_{sp}.npz"
        return paths

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModel.from_pretrained(model_id, torch_dtype=dtype, trust_remote_code=True).cuda().eval()

    def _run_subset(texts_sub, max_len):
        n = len(texts_sub)
        if n == 0:
            d = model.config.hidden_size
            return np.zeros((0, d), dtype=np.float32), np.zeros((0, d), dtype=np.float32)
        order = np.argsort([len(s) for s in texts_sub])
        inv = np.argsort(order)
        st = [texts_sub[i] for i in order]
        m_out, c_out = [], []
        i = 0
        while i < n:
            est = min(max_len, max(32, len(st[i]) // 3 + 32))
            bs = max(4, min(128, max_tokens_per_batch // est))
            end = min(n, i + bs)
            while end > i + 1 and min(max_len, max(32, len(st[end - 1]) // 3 + 32)) * (end - i) > max_tokens_per_batch * 1.35:
                end = i + max(1, (end - i) // 2)
            enc = tok(st[i:end], padding=True, truncation=True, max_length=max_len, return_tensors="pt").to("cuda", non_blocking=True)
            with torch.inference_mode():
                h = model(**enc).last_hidden_state
                mask = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
                vm = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
                vc = h[:, 0, :]
            m_out.append(vm.float().cpu().numpy())
            c_out.append(vc.float().cpu().numpy())
            i = end
        return np.vstack(m_out)[inv].astype(np.float32), np.vstack(c_out)[inv].astype(np.float32)

    tok_lens = {}
    for sp, txts in split_texts.items():
        tl = []
        for s0 in range(0, len(txts), 4096):
            enc = tok(txts[s0:s0 + 4096], truncation=False, add_special_tokens=True)
            tl.extend(len(x) for x in enc["input_ids"])
        tok_lens[sp] = np.asarray(tl, dtype=np.int32)

    for idx_L, L in enumerate(lengths):
        prev_L = lengths[idx_L - 1] if idx_L > 0 else None
        for sp, txts in split_texts.items():
            out_p = ckpt_dir / f"{tag}_L{L}_{sp}.npz"
            paths[L][sp] = out_p
            if out_p.exists():
                continue
            t0 = time.time()
            if prev_L is None:
                em, ec = _run_subset(txts, L)
            else:
                pz = np.load(ckpt_dir / f"{tag}_L{prev_L}_{sp}.npz")
                em, ec = pz["mean"].copy(), pz["cls"].copy()
                re_idx = np.where(tok_lens[sp] > prev_L)[0]
                if len(re_idx) > 0:
                    sm, sc = _run_subset([txts[j] for j in re_idx], L)
                    em[re_idx], ec[re_idx] = sm, sc
            np.savez_compressed(out_p, mean=em, cls=ec)
            print(f"  [SAVED] {out_p.name} shape={em.shape} in {time.time()-t0:.1f}s", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return paths


def fit_5seed_gpu_mlp(X_tr, y_tr, X_dict: Dict[str, np.ndarray], seeds=(42, 43, 44, 45, 46), epochs=18, bs=1024):
    """5-seed regularized MLP trained strictly on X_tr (90/10 internal early stopping; zero valid/test leakage)."""
    sc = StandardScaler()
    Xtr_s = sc.fit_transform(X_tr).astype(np.float32)
    Xd_s = {k: sc.transform(v).astype(np.float32) for k, v in X_dict.items()}
    d_in = Xtr_s.shape[1]
    preds = {k: [] for k in X_dict}

    def _pred(model, Xnp):
        model.eval()
        out = []
        with torch.inference_mode():
            for i in range(0, len(Xnp), 4096):
                out.append(torch.sigmoid(model(torch.from_numpy(Xnp[i:i+4096]).cuda(non_blocking=True))).squeeze(-1).cpu().numpy())
        return np.concatenate(out).astype(np.float64)

    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.10, random_state=seed)
        tr_i, es_i = next(sss.split(Xtr_s, y_tr))
        model = nn.Sequential(
            nn.Linear(d_in, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.35),
            nn.Linear(256, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(0.25),
            nn.Linear(64, 1),
        ).cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        loss_fn = nn.BCEWithLogitsLoss()
        X_in, y_in = Xtr_s[tr_i], y_tr[tr_i].astype(np.float32)
        X_es, y_es = Xtr_s[es_i], y_tr[es_i]
        best_auc, best_st = -1.0, None
        for _ in range(epochs):
            model.train()
            perm = np.random.permutation(len(X_in))
            for i in range(0, len(X_in), bs):
                idx = perm[i:i+bs]
                opt.zero_grad(set_to_none=True)
                loss = loss_fn(model(torch.from_numpy(X_in[idx]).cuda(non_blocking=True)).squeeze(-1),
                               torch.from_numpy(y_in[idx]).cuda(non_blocking=True))
                loss.backward()
                opt.step()
            sched.step()
            auc = roc_auc_score(y_es, _pred(model, X_es))
            if auc > best_auc:
                best_auc = auc
                best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(best_st)
        for k, Xnp in Xd_s.items():
            preds[k].append(_pred(model, Xnp))
        del model, opt, sched, best_st
        torch.cuda.empty_cache()

    ens = {k: np.mean(v, axis=0) for k, v in preds.items()}
    return ens, preds


def simulate_clustered_fpr_failure(n_commits=614, m_per_commit=34, p=0.005, rho=0.05, delta=0.0125, n_trials=500, seed=7) -> Dict:
    rng = np.random.RandomState(seed)
    s = (1.0 - rho) / rho
    a, b = p * s, (1.0 - p) * s
    n_funcs = n_commits * m_per_commit
    fail_func, fail_commit = 0, 0
    for _ in range(n_trials):
        ps = rng.beta(a, b, size=n_commits)
        ks = rng.binomial(m_per_commit, ps)
        if cp_ucb(int(ks.sum()), n_funcs, delta) < p:
            fail_func += 1
        if hoeffding_bentkus_ucb(float(np.mean(ks / m_per_commit)), n_commits, delta) < p:
            fail_commit += 1
    return {
        "n_commits": n_commits, "m_per_commit": m_per_commit, "true_p": p, "rho": rho, "delta": delta,
        "func_cp_empirical_failure_pct": round(100.0 * fail_func / n_trials, 2),
        "commit_hb_empirical_failure_pct": round(100.0 * fail_commit / n_trials, 2),
    }


def quick_unit_test():
    rng = np.random.RandomState(0)
    n = 1400
    y = (rng.rand(n) < 0.15).astype(int)
    t = np.where(y == 0, 0, np.where(rng.rand(n) < 0.5, 1, 2))
    cids = np.array([f"c{i // 10}" for i in range(n)])
    lens = rng.randint(50, 3000, size=n)
    scores = rng.randn(n) + 1.4 * y + 0.0005 * lens
    res_l = eval_single_split_complete(lens[:700].astype(float), y[:700], t[:700], cids[:700], lens[:700],
                                       lens[700:].astype(float), y[700:], t[700:], cids[700:], lens[700:], min_len_guard=500)
    assert res_l["PT_RCPS_MinLenGuard_Recal"]["auto_pass_pct"] > 0.0, "Recalibrated LengthOnly guard must NOT collapse to 0%!"
    assert res_l["PT_RCPS_MinLenGuard_Recal"]["q1_esc_pct"] == 0.0
    eq = eval_equal_autopass_with_ci(scores[700:], lens[700:].astype(float), y[700:], t[700:], cids[700:], targets_pct=(10, 20), B=50)
    jb = joint_cal_test_commit_bootstrap(scores[:700], y[:700], t[:700], cids[:700], lens[:700],
                                         scores[700:], y[700:], t[700:], cids[700:], lens[700:], min_len_guard=500, B=30)
    ms = multi_split_sensitivity_study(scores, y, t, cids, lens, min_len_guard=500, n_splits=25)
    print("V4 UNIT TEST PASSED!")
    print("  LengthOnly Recal Guard Auto-Pass:", res_l["PT_RCPS_MinLenGuard_Recal"]["auto_pass_pct"], "% (PostHoc:", res_l["PT_RCPS_MinLenGuard_PostHoc"]["auto_pass_pct"], "%)")
    print("  Equal-AutoPass @10%:", eq[0])
    print("  Joint Boot Recal Guard:", jb["delta_autopass_pp_RECAL_GUARD_JOINT_boot"])
    print("  Multi-Split Recal Guard:", ms["recal_guard_autopass_mean_sd"], "vs Len:", ms["len_recal_guard_autopass_mean_sd"])


if __name__ == "__main__":
    quick_unit_test()
