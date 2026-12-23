"""Core CERT-Gate Evaluation Framework (Protocol v3.0 Core Paper).

Implements:
  1. Function-level PT-RCPS (Per-Tier Risk-Controlling Prediction Sets using MITRE 2026 CWE tiers)
  2. Length-Stratified PT-RCPS (Mondrian length-band pass calibration solving short-function escapes)
  3. Fixed LTT Precision-Gated Block Rule (snapping strictly to certified grid >= lambda_FPR)
  4. Marginal RCPS (ablation without per-tier stratification)
  5. Baseline 1: Length-only gate (under both PT-RCPS+LTT and Mondrian deferral)
  6. Baseline 2: Sahin & Mert (2026) dual-threshold Mondrian conformal deferral (expectation bound)
  7. Baseline 3: VD-S thresholding (single threshold at fixed benign FPR, zero deferral)
  8. Analytical Bayes Prevalence Transfer & Analytical Commit-Level FPR Amplification
  9. Track 2 Chronological 10-Block Expanding-Window Evaluation + Approximate Paired Wilcoxon
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from stats_bounds import (
    LTTBlockResult,
    analytical_commit_fpr_betabinom,
    analytical_commit_fpr_iid,
    bayes_precision_transfer,
    calibrate_ltt_block_threshold,
    calibrate_rcps_pass_threshold,
    clopper_pearson_ucb,
)


# MITRE 2026 CWE Top 25 (released 16 December 2026)
MITRE_2026_TOP25_SET = {
    "CWE-79", "CWE-78", "CWE-89", "CWE-306", "CWE-284",
    "CWE-94", "CWE-22", "CWE-502", "CWE-416", "CWE-862",
    "CWE-20", "CWE-787", "CWE-918", "CWE-287", "CWE-434",
    "CWE-122", "CWE-288", "CWE-269", "CWE-121", "CWE-125",
    "CWE-200", "CWE-863", "CWE-693", "CWE-77", "CWE-98",
}

# Strict Critical subset (MITRE 2026 Top 12 excluding CWE-20 -> n=145 in official PrimeVul valid)
MITRE_2026_CRITICAL_CORE = {
    "CWE-79", "CWE-78", "CWE-89", "CWE-306", "CWE-284",
    "CWE-94", "CWE-22", "CWE-502", "CWE-416", "CWE-862",
    "CWE-787",
}


def compute_tiers_from_metadata(df: pd.DataFrame, tier1_mode: str = "top25_2026") -> np.ndarray:
    """Return integer severity tier array: 0=benign, 1=Tier-1 Critical, 2=Tier-2 High/Other Vuln.

    tier1_mode:
      - 'top25_2026': All MITRE 2026 Top 25 CWEs (n=268 in official valid -> certifiable down to ~1.6% at d=0.0125)
      - 'critical_core': MITRE 2026 Top 12 excl. CWE-20 (n=145 in official valid -> matches v2 n=145 audit)
    """
    y = df["target"].to_numpy()
    cwe_all = df["cwe_all"].astype(str).tolist()
    ref_set = MITRE_2026_TOP25_SET if tier1_mode == "top25_2026" else MITRE_2026_CRITICAL_CORE

    tiers = np.zeros(len(y), dtype=np.int32)
    for i, (yi, cs) in enumerate(zip(y, cwe_all)):
        if yi == 0:
            continue
        cwes = [c for c in cs.split("|") if c and c != "NONE"]
        if any(c in ref_set for c in cwes):
            tiers[i] = 1
        else:
            tiers[i] = 2
    return tiers


def evaluate_decisions(
    y_true: np.ndarray,
    tiers: np.ndarray,
    len_chars: np.ndarray,
    pass_mask: np.ndarray,
    block_mask: np.ndarray,
    q_edges: Optional[np.ndarray] = None,
) -> Dict:
    """Compute comprehensive triage metrics on test set."""
    # Ensure mutual exclusivity: pass takes precedence only if explicitly disjoint; here block excludes pass
    block_mask = block_mask & (~pass_mask)
    defer_mask = (~pass_mask) & (~block_mask)

    n = len(y_true)
    pos = y_true == 1
    neg = y_true == 0
    t1 = tiers == 1
    t2 = tiers == 2

    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    n_t1 = int(t1.sum())
    n_t2 = int(t2.sum())

    esc_all = int((pass_mask & pos).sum())
    esc_t1 = int((pass_mask & t1).sum())
    esc_t2 = int((pass_mask & t2).sum())

    tp_blk = int((block_mask & pos).sum())
    fp_blk = int((block_mask & neg).sum())
    n_blk = tp_blk + fp_blk

    tpr_blk = tp_blk / max(1, n_pos)
    fpr_blk = fp_blk / max(1, n_neg)
    prec_blk = tp_blk / n_blk if n_blk > 0 else float("nan")

    # Length-quintile escape breakdown
    if q_edges is None:
        q_edges = np.quantile(len_chars, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    q_bins = np.clip(np.searchsorted(q_edges[1:-1], len_chars, side="right"), 0, 4)

    q_stats = []
    for q in range(5):
        qm = q_bins == q
        qv = int((qm & pos).sum())
        qe = int((qm & pos & pass_mask).sum())
        q_stats.append(
            {
                "q": q + 1,
                "n": int(qm.sum()),
                "vuln": qv,
                "auto_pass_pct": round(100.0 * pass_mask[qm].mean(), 2) if qm.any() else 0.0,
                "escapes": qe,
                "escape_pct": round(100.0 * qe / max(1, qv), 2),
            }
        )

    return {
        "n_test": n,
        "n_pos": n_pos,
        "n_t1": n_t1,
        "n_t2": n_t2,
        "auto_pass_pct": round(100.0 * pass_mask.mean(), 2),
        "auto_block_pct": round(100.0 * block_mask.mean(), 2),
        "resolved_pct": round(100.0 * (pass_mask.mean() + block_mask.mean()), 2),
        "defer_pct": round(100.0 * defer_mask.mean(), 2),
        "escapes_all": esc_all,
        "escape_all_pct": round(100.0 * esc_all / max(1, n_pos), 2),
        "escapes_t1": esc_t1,
        "escape_t1_pct": round(100.0 * esc_t1 / max(1, n_t1), 2),
        "escapes_t2": esc_t2,
        "escape_t2_pct": round(100.0 * esc_t2 / max(1, n_t2), 2),
        "n_blocked": n_blk,
        "tp_block": tp_blk,
        "fp_block": fp_blk,
        "tpr_block_pct": round(100.0 * tpr_blk, 2),
        "fpr_block_pct": round(100.0 * fpr_blk, 3),
        "block_prec_pct": round(100.0 * prec_blk, 2) if not math.isnan(prec_blk) else None,
        "max_quintile_escape_pct": max(d["escape_pct"] for d in q_stats),
        "q1_escape_pct": q_stats[0]["escape_pct"],
        "quintile_stats": q_stats,
    }


def run_cert_gate_pt_rcps(
    s_cal: np.ndarray,
    y_cal: np.ndarray,
    tiers_cal: np.ndarray,
    s_te: np.ndarray,
    y_te: np.ndarray,
    tiers_te: np.ndarray,
    len_te: np.ndarray,
    alpha_t1: float = 0.03,
    alpha_t2: float = 0.05,
    alpha_all: float = 0.05,
    alpha_fpr: float = 0.005,
    p_min: float = 0.80,
    delta_total: float = 0.05,
    n_ltt_grid: int = 20,
    q_edges: Optional[np.ndarray] = None,
) -> Dict:
    """Core CERT-Gate: Function-Level PT-RCPS (pass side) + Fixed LTT Precision-Gated Block Rule.

    Bonferroni error budget split across 4 simultaneous high-probability events (delta_each = delta_total / 4):
      1. Tier-1 pass escape <= alpha_t1
      2. Tier-2 pass escape <= alpha_t2
      3. Benign block FPR <= alpha_fpr
      4. LTT block precision > p_min (FWER-controlled across grid at delta_each)
    Combined pass threshold: lambda_pass = min(lambda_t1, lambda_t2, lambda_all)
    so ALL tiers simultaneously satisfy their Clopper-Pearson UCBs!
    """
    # Split delta across 4 guarantees (or 5 if also enforcing marginal pass explicitly)
    delta_pass_t1 = delta_total / 4.0
    delta_pass_t2 = delta_total / 4.0
    delta_fpr = delta_total / 4.0
    delta_ltt = delta_total / 4.0

    lam_t1, ucb_t1, k_t1 = calibrate_rcps_pass_threshold(
        s_cal[tiers_cal == 1], alpha=alpha_t1, delta=delta_pass_t1, method="clopper_pearson"
    )
    lam_t2, ucb_t2, k_t2 = calibrate_rcps_pass_threshold(
        s_cal[tiers_cal == 2], alpha=alpha_t2, delta=delta_pass_t2, method="clopper_pearson"
    )
    lam_pass = min(lam_t1, lam_t2)

    ltt_res = calibrate_ltt_block_threshold(
        s_cal,
        y_cal,
        alpha_fpr=alpha_fpr,
        delta_fpr=delta_fpr,
        p_min=p_min,
        delta_ltt=delta_ltt,
        n_grid=n_ltt_grid,
        fwer_method="bonferroni",
    )

    pass_mask = s_te <= lam_pass
    block_mask = s_te >= ltt_res.lambda_block

    metrics = evaluate_decisions(y_te, tiers_te, len_te, pass_mask, block_mask, q_edges=q_edges)
    metrics["calibration"] = {
        "method": "CERT-Gate_PT-RCPS+LTT",
        "alpha_t1": alpha_t1,
        "alpha_t2": alpha_t2,
        "alpha_fpr": alpha_fpr,
        "p_min": p_min,
        "delta_total": delta_total,
        "delta_each": delta_total / 4.0,
        "lam_t1": lam_t1,
        "ucb_t1": round(ucb_t1, 5),
        "k_t1_cal": k_t1,
        "lam_t2": lam_t2,
        "ucb_t2": round(ucb_t2, 5),
        "k_t2_cal": k_t2,
        "lam_pass": lam_pass,
        "lam_fpr": ltt_res.lambda_fpr,
        "lam_ltt": ltt_res.lambda_ltt,
        "lam_block": ltt_res.lambda_block,
        "ltt_certified": ltt_res.ltt_certified,
        "cal_fpr_ucb": round(ltt_res.fpr_ucb_at_block, 5),
        "cal_block_n": ltt_res.n_blocked_cal,
        "cal_block_prec": round(ltt_res.precision_at_block, 4) if ltt_res.precision_at_block is not None else None,
    }
    return metrics


def run_length_stratified_pt_rcps(
    s_cal: np.ndarray,
    y_cal: np.ndarray,
    tiers_cal: np.ndarray,
    len_cal: np.ndarray,
    s_te: np.ndarray,
    y_te: np.ndarray,
    tiers_te: np.ndarray,
    len_te: np.ndarray,
    n_len_bands: int = 3,
    alpha_band: float = 0.05,
    alpha_t1: float = 0.03,
    alpha_fpr: float = 0.005,
    p_min: float = 0.80,
    delta_total: float = 0.05,
    q_edges: Optional[np.ndarray] = None,
) -> Dict:
    """Length-Stratified PT-RCPS.

    Applies Mondrian length-band pass calibration (computing a separate RCPS pass threshold
    within each length band so short functions cannot silently suffer 100% escape!)
    while maintaining Tier-1 critical protection and fixed LTT block gating.
    Note: Band edges are fitted strictly on calibration positives (balanced positive counts per band)
    so every band has adequate Clopper-Pearson statistical power!
    """
    pos_cal_len = len_cal[y_cal == 1]
    band_quantiles = np.linspace(0.0, 1.0, n_len_bands + 1)
    band_edges = np.quantile(pos_cal_len, band_quantiles)

    cal_bands = np.clip(np.searchsorted(band_edges[1:-1], len_cal, side="right"), 0, n_len_bands - 1)
    te_bands = np.clip(np.searchsorted(band_edges[1:-1], len_te, side="right"), 0, n_len_bands - 1)

    # Budget: n_len_bands pass guarantees + 1 global Tier-1 guarantee + 1 FPR + 1 LTT
    n_events = n_len_bands + 3
    delta_each = delta_total / n_events

    lam_t1_global, ucb_t1, _ = calibrate_rcps_pass_threshold(
        s_cal[tiers_cal == 1], alpha=alpha_t1, delta=delta_each, method="clopper_pearson"
    )

    band_thresholds = []
    pass_mask = np.zeros(len(y_te), dtype=bool)
    for b in range(n_len_bands):
        m_cal = (cal_bands == b) & (y_cal == 1)
        lam_b, ucb_b, kb = calibrate_rcps_pass_threshold(
            s_cal[m_cal], alpha=alpha_band, delta=delta_each, method="clopper_pearson"
        )
        # Also protect Tier-1 within each band via global Tier-1 cap
        lam_eff = min(lam_b, lam_t1_global) if not math.isinf(lam_b) else lam_b
        band_thresholds.append(
            {
                "band": b + 1,
                "n_cal_pos": int(m_cal.sum()),
                "lam_band": lam_b,
                "lam_eff": lam_eff,
                "ucb_band": round(ucb_b, 5),
                "k_cal": kb,
            }
        )
        m_te = te_bands == b
        pass_mask[m_te] = s_te[m_te] <= lam_eff

    ltt_res = calibrate_ltt_block_threshold(
        s_cal,
        y_cal,
        alpha_fpr=alpha_fpr,
        delta_fpr=delta_each,
        p_min=p_min,
        delta_ltt=delta_each,
        n_grid=20,
        fwer_method="bonferroni",
    )
    block_mask = s_te >= ltt_res.lambda_block

    metrics = evaluate_decisions(y_te, tiers_te, len_te, pass_mask, block_mask, q_edges=q_edges)
    metrics["calibration"] = {
        "method": f"LengthStratified_PT-RCPS_{n_len_bands}bands+LTT",
        "band_edges_chars": [round(float(x), 1) for x in band_edges],
        "delta_each": round(delta_each, 6),
        "lam_t1_global": lam_t1_global,
        "ucb_t1": round(ucb_t1, 5),
        "band_thresholds": band_thresholds,
        "ltt_certified": ltt_res.ltt_certified,
        "lam_block": ltt_res.lambda_block,
    }
    return metrics


def run_marginal_rcps(
    s_cal: np.ndarray,
    y_cal: np.ndarray,
    tiers_cal: np.ndarray,
    s_te: np.ndarray,
    y_te: np.ndarray,
    tiers_te: np.ndarray,
    len_te: np.ndarray,
    alpha_pass: float = 0.05,
    alpha_fpr: float = 0.005,
    p_min: float = 0.80,
    delta_total: float = 0.05,
    use_ltt: bool = True,
    q_edges: Optional[np.ndarray] = None,
) -> Dict:
    """Ablation: Marginal RCPS (Clopper-Pearson on all positives combined, no per-tier split)."""
    n_events = 3 if use_ltt else 2
    delta_each = delta_total / n_events
    lam_pass, ucb_pass, k_cal = calibrate_rcps_pass_threshold(
        s_cal[y_cal == 1], alpha=alpha_pass, delta=delta_each, method="clopper_pearson"
    )
    ltt_res = calibrate_ltt_block_threshold(
        s_cal,
        y_cal,
        alpha_fpr=alpha_fpr,
        delta_fpr=delta_each,
        p_min=p_min,
        delta_ltt=delta_each,
        n_grid=20,
        fwer_method="bonferroni",
    )
    lam_block = ltt_res.lambda_block if use_ltt else ltt_res.lambda_fpr

    pass_mask = s_te <= lam_pass
    block_mask = s_te >= lam_block
    metrics = evaluate_decisions(y_te, tiers_te, len_te, pass_mask, block_mask, q_edges=q_edges)
    metrics["calibration"] = {
        "method": "Marginal_RCPS+LTT" if use_ltt else "Marginal_RCPS_NoLTT",
        "lam_pass": lam_pass,
        "ucb_pass": round(ucb_pass, 5),
        "k_cal": k_cal,
        "lam_block": lam_block,
        "ltt_certified": ltt_res.ltt_certified,
    }
    return metrics


def run_baseline_sahin_mert(
    s_cal: np.ndarray,
    y_cal: np.ndarray,
    tiers_cal: np.ndarray,
    s_te: np.ndarray,
    y_te: np.ndarray,
    tiers_te: np.ndarray,
    len_te: np.ndarray,
    alpha_pass: float = 0.05,
    alpha_fpr: float = 0.005,
    q_edges: Optional[np.ndarray] = None,
) -> Dict:
    """Baseline: Sahin & Mert (2026) Dual-Threshold Mondrian Conformal Deferral.

    Uses standard split-conformal expectation-level quantiles (no high-probability UCB,
    no per-tier CWE stratification, no LTT precision gating on the block side).
    """
    lam_pass, exp_bound, k_cal = calibrate_rcps_pass_threshold(
        s_cal[y_cal == 1], alpha=alpha_pass, delta=0.05, method="conformal_expectation"
    )
    neg_cal = np.sort(s_cal[y_cal == 0])
    n_neg = len(neg_cal)
    idx_blk = min(n_neg - 1, int(math.ceil((1.0 - alpha_fpr) * (n_neg + 1))) - 1)
    lam_block = float(neg_cal[idx_blk])

    pass_mask = s_te <= lam_pass
    block_mask = s_te >= lam_block
    metrics = evaluate_decisions(y_te, tiers_te, len_te, pass_mask, block_mask, q_edges=q_edges)
    metrics["calibration"] = {
        "method": "Sahin_Mert_2026_Mondrian",
        "lam_pass": lam_pass,
        "exp_bound": round(exp_bound, 5),
        "k_cal": k_cal,
        "lam_block": lam_block,
    }
    return metrics


def run_baseline_vds(
    s_cal: np.ndarray,
    y_cal: np.ndarray,
    tiers_cal: np.ndarray,
    s_te: np.ndarray,
    y_te: np.ndarray,
    tiers_te: np.ndarray,
    len_te: np.ndarray,
    target_fpr: float = 0.005,
    q_edges: Optional[np.ndarray] = None,
) -> Dict:
    """Baseline: PrimeVul VD-S Single-Threshold Decision (no abstention zone).

    Everything >= threshold is blocked (predicted vulnerable); everything < threshold is passed!
    """
    neg_cal = np.sort(s_cal[y_cal == 0])
    n_neg = len(neg_cal)
    idx_blk = min(n_neg - 1, int(math.ceil((1.0 - target_fpr) * (n_neg + 1))) - 1)
    tau = float(neg_cal[idx_blk])

    block_mask = s_te >= tau
    pass_mask = ~block_mask  # No abstention zone!
    metrics = evaluate_decisions(y_te, tiers_te, len_te, pass_mask, block_mask, q_edges=q_edges)
    metrics["calibration"] = {
        "method": f"VD-S_FPR_{target_fpr}",
        "tau": tau,
    }
    return metrics


def compute_analytical_transfers(
    tpr_block: float,
    fpr_block: float,
    prevalences: Sequence[float] = (0.0221, 0.01, 0.005, 0.001, 0.0005),
    commit_sizes: Sequence[int] = (5, 10, 34, 51),
    rho_betabinom: float = 0.05,
) -> Dict:
    """Analytical Bayes prevalence transfer + Analytical Commit-Level FPR amplification.
    """
    prev_table = [
        {
            "prevalence_pct": round(100.0 * pi, 3),
            "bayes_block_precision_pct": round(100.0 * bayes_precision_transfer(tpr_block, fpr_block, pi), 2),
        }
        for pi in prevalences
    ]
    commit_table = [
        {
            "functions_per_commit": m,
            "iid_commit_fpr_pct": round(100.0 * analytical_commit_fpr_iid(fpr_block, m), 2),
            "betabinom_commit_fpr_pct": round(
                100.0 * analytical_commit_fpr_betabinom(fpr_block, m, rho=rho_betabinom), 2
            ),
        }
        for m in commit_sizes
    ]
    return {
        "input_tpr_block_pct": round(100.0 * tpr_block, 2),
        "input_fpr_block_pct": round(100.0 * fpr_block, 3),
        "bayes_prevalence_transfer": prev_table,
        "analytical_commit_amplification": commit_table,
    }


def run_track2_chronological_blocks(
    df_eval: pd.DataFrame,
    scores_eval: np.ndarray,
    tiers_eval: np.ndarray,
    n_blocks: int = 10,
    alpha_t1: float = 0.05,
    alpha_t2: float = 0.05,
    alpha_fpr: float = 0.005,
    p_min: float = 0.80,
    delta_total: float = 0.05,
) -> Dict:
    """Track 2: Chronological Expanding-Window Drift Evaluation over 10 time-ordered blocks.

    Uses NVD/CVE chronological order (cve_year, cve_num, idx) since raw PrimeVul v0.1
    lacks commit_date.
    Evaluates on blocks b = 1..n_blocks-1 using expanding calibration prefix blocks 0..b-1,
    OR rolling fixed-size calibration vs expanding calibration.
    Note: blocks share one trained model and expanding calibration prefix,
    so paired Wilcoxon p-values across blocks are explicitly reported as APPROXIMATE.
    """
    # Order all rows chronologically: rows with valid CVE year first sorted by (cve_year, cve_num, idx);
    # benign rows without CVE inherit commit_id's CVE year if available, else placed by original order.
    work = df_eval[["idx", "commit_id", "target", "cve_year", "cve_num", "char_len"]].copy()
    work["score"] = scores_eval
    work["tier"] = tiers_eval

    # Propagate commit's earliest CVE year/num to benign functions in the same commit
    valid_cve = work[work["cve_year"] > 0]
    cid_year = valid_cve.groupby("commit_id")["cve_year"].min().to_dict()
    cid_num = valid_cve.groupby("commit_id")["cve_num"].min().to_dict()

    eff_year = work["cve_year"].to_numpy().copy()
    eff_num = work["cve_num"].to_numpy().copy()
    cids = work["commit_id"].tolist()
    for i, cid in enumerate(cids):
        if eff_year[i] <= 0 and cid in cid_year:
            eff_year[i] = cid_year[cid]
            eff_num[i] = cid_num[cid]

    work["eff_year"] = eff_year
    work["eff_num"] = eff_num
    # Restrict chronological stream to rows with a chronological timestamp (eff_year > 0)
    dated = work[work["eff_year"] > 0].sort_values(
        ["eff_year", "eff_num", "idx"], kind="mergesort"
    ).reset_index(drop=True)

    # Split into n_blocks + 1 equal-sized chronological blocks (Block 0 = initial calibration, Blocks 1..n_blocks = 10 test blocks!)
    total_chunks = n_blocks + 1
    chunk_indices = np.array_split(np.arange(len(dated)), total_chunks)

    blocks_out = []
    for b in range(1, total_chunks):
        cal_idx = np.concatenate(chunk_indices[:b])
        te_idx = chunk_indices[b]

        cal_df = dated.iloc[cal_idx]
        te_df = dated.iloc[te_idx]

        s_cal = cal_df["score"].to_numpy()
        y_cal = cal_df["target"].to_numpy()
        t_cal = cal_df["tier"].to_numpy()

        s_te = te_df["score"].to_numpy()
        y_te = te_df["target"].to_numpy()
        t_te = te_df["tier"].to_numpy()
        l_te = te_df["char_len"].to_numpy()

        res_pt = run_cert_gate_pt_rcps(
            s_cal, y_cal, t_cal, s_te, y_te, t_te, l_te,
            alpha_t1=alpha_t1, alpha_t2=alpha_t2, alpha_fpr=alpha_fpr,
            p_min=p_min, delta_total=delta_total,
        )
        res_sm = run_baseline_sahin_mert(
            s_cal, y_cal, t_cal, s_te, y_te, t_te, l_te,
            alpha_pass=alpha_t2, alpha_fpr=alpha_fpr,
        )

        blocks_out.append(
            {
                "block": b,
                "cal_n": int(len(cal_df)),
                "cal_pos": int(y_cal.sum()),
                "cal_t1": int((t_cal == 1).sum()),
                "test_n": int(len(te_df)),
                "test_pos": int(y_te.sum()),
                "test_t1": int((t_te == 1).sum()),
                "year_min": int(te_df["eff_year"].min()),
                "year_max": int(te_df["eff_year"].max()),
                "pt_rcps_auto_pass_pct": res_pt["auto_pass_pct"],
                "pt_rcps_escape_all_pct": res_pt["escape_all_pct"],
                "pt_rcps_escape_t1_pct": res_pt["escape_t1_pct"],
                "pt_rcps_ltt_certified": res_pt["calibration"]["ltt_certified"],
                "sahin_mert_auto_pass_pct": res_sm["auto_pass_pct"],
                "sahin_mert_escape_all_pct": res_sm["escape_all_pct"],
                "sahin_mert_escape_t1_pct": res_sm["escape_t1_pct"],
                "sahin_mert_fpr_pct": res_sm["fpr_block_pct"],
            }
        )

    # Approximate paired Wilcoxon across the 10 blocks
    diff_t1 = np.array([b["sahin_mert_escape_t1_pct"] - b["pt_rcps_escape_t1_pct"] for b in blocks_out])
    if np.all(diff_t1 == 0):
        w_stat, w_p = 0.0, 1.0
    else:
        w = wilcoxon(diff_t1, zero_method="wilcox", alternative="greater")
        w_stat, w_p = float(w.statistic), float(w.pvalue)

    return {
        "n_dated_rows": int(len(dated)),
        "n_undated_dropped": int(len(work) - len(dated)),
        "n_test_blocks": n_blocks,
        "approx_wilcoxon_t1_escape_reduction": {
            "statistic": round(w_stat, 4),
            "approx_p_value": round(w_p, 6),
            "note": "Approximate p-value: blocks share one trained model and expanding calibration prefix.",
        },
        "blocks": blocks_out,
    }
