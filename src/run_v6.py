"""CPU-only results for the corrected paper (v6). Everything here uses scores saved by fit_scorers.py.

python src/run_v6.py SECTION [NAME]   -> results/v6/SECTION[__NAME].json
Sections: train_scores, model, sim, boot, splits, bowdiff, within, track2, block, shift
"""
import json, math, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist, binom, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score
import v5_audit_suite as v5

OUT, SC = ROOT / "results/v6", ROOT / "data/scores"
GUARD, D = 184, 0.0125
COLS = ["cid", "y", "tier", "chars", "lines"]
_c = {}


def T(k):
    """Column arrays of one split: pv_train, pv_valid, pv_test, pv_test_paired, mv_valid, mv_test."""
    if k not in _c:
        c = COLS + (["project", "idx", "cve_year", "cve_num"] if k.startswith("pv") else [])
        _c[k] = {a: b.to_numpy() for a, b in pd.read_parquet(ROOT / f"data/cache/{k}.parquet", columns=c).items()}
    return _c[k]


def S(name, k):
    t = T(k)
    if name == "LengthOnly":
        return t["chars"].astype(float)
    if name == "ProjectPrior_NoCode":
        tr = pd.DataFrame({a: T("pv_train")[a] for a in ("project", "y")}); g = tr.y.mean()
        a = tr.groupby("project").y.agg(["sum", "count"])
        return pd.Series(t["project"]).map((a["sum"] + 10 * g) / (a["count"] + 10)).fillna(g).to_numpy()
    if name == "Perfect":
        return t["y"] + 1e-6 * np.random.default_rng(0).random(len(t["y"]))
    return np.load(SC / f"{name}__{ {'pv_train': 'train', 'pv_valid': 'valid', 'pv_test': 'test', 'pv_test_paired': 'paired'}.get(k, k)}.npy")


def has_mv(n):
    return n in ("LengthOnly", "Perfect") or (SC / f"{n}__mv_test.npy").exists()


def icc(flag, cid):
    _, inv = np.unique(cid, return_inverse=True)
    n, s = np.bincount(inv), np.bincount(inv, flag); k, N, m = len(n), n.sum(), s / n
    msb = (n * (m - flag.mean()) ** 2).sum() / (k - 1); msw = (s * (1 - m) ** 2 + (n - s) * m ** 2).sum() / (N - k)
    n0 = (N - (n ** 2).sum() / N) / (k - 1)
    return float((msb - msw) / (msb + (n0 - 1) * msw))


def model(name):
    va, te = T("pv_valid"), T("pv_test"); sv, st = S(name, "pv_valid"), S(name, "pv_test")
    g = lambda a, sa, b, sb: v5.eval_gates_with_loc(sa, a["y"], a["tier"], a["cid"], a["chars"], sb, b["y"], b["tier"], b["cid"], b["chars"], b["lines"], min_len_guard=GUARD)
    e = dict(test_auroc=float(roc_auc_score(te["y"], st)), test_auprc=float(average_precision_score(te["y"], st)),
             length_matched_auroc=v5.compute_length_matched_auroc(st, te["y"], te["chars"])["length_matched_auroc"],
             within_project=v5.compute_within_project_metrics(st, te["y"], te["chars"], te["project"], 5),
             spearman_len=float(spearmanr(st, te["chars"]).statistic), pv_gates=g(va, sv, te, st))
    b = va["y"] == 0
    e["icc"] = {str(p): icc((sv[b] >= np.quantile(sv[b], 1 - p)).astype(float), va["cid"][b]) for p in (0.005, 0.02)}
    # does the bound hold just below each cutoff and break at it?
    e["cutoff_check"] = {}
    for corpus, a, s in [("pv", va, sv)] + ([("mv", T("mv_valid"), S(name, "mv_valid"))] if has_mv(name) else []):
        for gd in (0, GUARD):
            x = np.where(a["chars"] >= gd, s, np.inf)
            for t in (1, 2):
                m = a["tier"] == t; cut, C = v5.calibrate_pass_commit_hb(x[m], a["cid"][m], .05, D)
                u = [v5.hoeffding_bentkus_ucb(v5.commit_averaged_escape(p, m, a["cid"])[0], C, D) for p in (x < cut, x <= cut)]
                e["cutoff_check"][f"{corpus}_guard{gd}_tier{t}"] = dict(below=u[0], at=u[1], ok=bool(u[0] <= .05 + 1e-6 < u[1]))
    if name != "ProjectPrior_NoCode":
        pa = T("pv_test_paired"); e["paired"] = v5.eval_paired_exact(S(name, "pv_test_paired"), pa["y"])
    if has_mv(name):
        a, c = T("mv_valid"), T("mv_test"); sa, sc = S(name, "mv_valid"), S(name, "mv_test")
        P = e["pv_gates"]
        e["megavul_le120"] = dict(
            test_auroc=float(roc_auc_score(c["y"], sc)), test_auprc=float(average_precision_score(c["y"], sc)),
            length_matched_auroc=v5.compute_length_matched_auroc(sc, c["y"], c["chars"])["length_matched_auroc"],
            gates_target_recal=g(a, sa, c, sc),
            gates_true_zeroshot_from_pv=v5.eval_true_zeroshot_transfer(*[P[k]["lam_pass"] for k in ("PT_RCPS_CommitHB", "PT_RCPS_FuncCP", "Sahin_Mert_a5")], sc, c["y"], c["tier"], c["cid"], c["lines"]),
            equal_autopass=v5.eval_equal_autopass_v5(sc, c["chars"].astype(float), c["y"], c["tier"], c["cid"], c["lines"], targets_pct=(10, 20), B=0))
    return e


def sim(name):
    """Share of 100 x trials where each bound lands below the true rate. name: LengthOnly, ..., or uniform / real05."""
    va = T("pv_valid"); b = va["y"] == 0; sizes = np.unique(va["cid"][b], return_counts=True)[1]; C = len(sizes)
    out = {}
    for p in (0.005, 0.02):
        if name == "uniform":
            sz, rho = np.full(C, 37), 0.05
        elif name == "real05":
            sz, rho = sizes, 0.05
        else:
            s = S(name, "pv_valid")[b]; sz, rho = sizes, icc((s >= np.quantile(s, 1 - p)).astype(float), va["cid"][b])
        rng = np.random.default_rng(1); a, bb = p * (1 - rho) / rho, (1 - p) * (1 - rho) / rho; N = int(sz.sum())
        ks = np.arange(0, int(3 * N * p) + 50); kf = ks[beta_dist.ppf(1 - D, ks + 1, N - ks) < p].max()
        rmax = v5.hb_r_max(C, p * (1 - 1e-9), D); f = h = 0; trials = 20000
        for _ in range(trials // 500):
            x = rng.binomial(sz[None], rng.beta(a, bb, size=(500, C)))
            f += int((x.sum(1) <= kf).sum()); h += int(((x / sz[None]).mean(1) <= rmax).sum()) if rmax >= 0 else 0
        out[str(p)] = dict(rho=rho, trials=trials, n_commits=C, mean_size=float(sz.mean()), func_cp_failure_pct=100 * f / trials,
                           commit_hb_failure_pct=100 * h / trials, commit_hb_can_fail=bool(rmax >= 0),
                           commit_hb_floor_pct=100 * (1 - D ** (1 / C)))
    return out


class Weighted:
    """Bootstrap replicates of commits as integer weights, so nothing is copied or re-sorted per replicate."""

    def __init__(s, t, cid, groups_from=None):
        s.t = t; seen = {}; s.g = np.array([seen.setdefault(c, len(seen)) for c in cid]); s.n = len(seen)

    def draw(s, rng):
        return np.bincount(rng.randint(0, s.n, size=s.n), minlength=s.n)


def wauc(y_o, w_o, last):
    """AUROC from arrays sorted by score; last[i] marks the end of a run of ties."""
    cp, cn = np.cumsum(w_o * y_o)[last], np.cumsum(w_o * (1 - y_o))[last]
    dp, dn = np.diff(cp, prepend=0), cn - np.diff(cn, prepend=0) / 2
    return float((dp * dn).sum() / (cp[-1] * cn[-1]))


def wap(y_o, w_o, last):
    """Average precision, same input as wauc (scores sorted upwards)."""
    cp, ct = np.cumsum(w_o * y_o)[last], np.cumsum(w_o)[last]; P, N = cp[-1], ct[-1]
    above_p, above_n = P - np.append(0, cp[:-1]), N - np.append(0, ct[:-1]); d = np.diff(cp, prepend=0); k = above_n > 0
    return float((d[k] / P * above_p[k] / above_n[k]).sum())


def boot(arg, B=10000, seed=42):
    """Model minus LengthOnly with calibration and test commits both resampled. arg = corpus:model."""
    corpus, name = arg.split(":"); a, c = T(f"{corpus}_valid"), T(f"{corpus}_test"); rng = np.random.RandomState(seed)
    ga, gc = Weighted(a, a["cid"]), Weighted(c, c["cid"]); yc = c["y"].astype(float)
    sets = {}
    for lab, sa, sc in (("m", S(name, f"{corpus}_valid"), S(name, f"{corpus}_test")), ("l", a["chars"].astype(float), c["chars"].astype(float))):
        o = np.argsort(sc, kind="mergesort"); so = sc[o]
        r = dict(o=o, so=so, yo=yc[o], go=gc.g[o], last=np.append(np.nonzero(np.diff(so))[0], len(so) - 1), tiers={})
        for gd in (0, GUARD):
            x = np.where(a["chars"] >= gd, sa, np.inf); r[f"okte{gd}"] = c["chars"][o] >= gd
            for t in (1, 2):
                i = np.nonzero(a["tier"] == t)[0]; i = i[np.argsort(x[i], kind="mergesort")]; xs = x[i]
                u, first = np.unique(xs, return_index=True); _, inv, cnt = np.unique(ga.g[i], return_inverse=True, return_counts=True)
                r["tiers"][gd, t] = (u, first, ga.g[i], 1.0 / cnt[inv], np.unique(ga.g[i]), xs)
        sets[lab] = r

    def passes(r, wa, wo, tot, gd, commit):
        cut = np.inf
        for t in (1, 2):
            u, first, g, inv, cs, xs = r["tiers"][gd, t]; w = wa[g]
            if commit:
                C = int(wa[cs].sum()); rm = v5.hb_r_max(C, .05, D)
                if rm < 0: return 0.0
                loss = np.concatenate([[0.0], np.cumsum(w * inv)])[first] / C
                # only values present in this replicate can be cutoffs
                present = np.add.reduceat(w, first) > 0
                cut = min(cut, u[np.nonzero((loss <= rm + 1e-12) & present)[0][-1]])
            else:
                n = int(w.sum()); km = v5.cp_k_max(n, .05, D)
                if km < 0: return 0.0
                v = xs[np.searchsorted(np.cumsum(w), km, side="right")]
                if not np.isfinite(v):
                    v = np.nextafter(xs[np.nonzero(np.isfinite(xs) & (w > 0))[0][-1]], np.inf)
                cut = min(cut, v)
        k = np.searchsorted(r["so"], cut, side="left")
        return 100.0 * float((wo[:k] * r[f"okte{gd}"][:k]).sum()) / tot

    def matched(r, wo, q, N, P):
        v = r["so"][np.searchsorted(np.cumsum(wo), int(math.floor(q * (N - 1))), side="right")]
        k = np.searchsorted(r["so"], v, side="right")
        return 100.0 * float((wo[:k] * r["yo"][:k]).sum()) / P

    keys = [("delta_pass_CommitHB_joint", 0, True), ("delta_pass_CommitHB_Guard184_joint", GUARD, True), ("delta_pass_FuncCP_Guard184_joint", GUARD, False)]

    def once(wa, wc):
        W = {l: wc[r["go"]].astype(float) for l, r in sets.items()}; N = float(W["m"].sum()); P = float((W["m"] * sets["m"]["yo"]).sum())
        d = {"delta_auroc": wauc(sets["m"]["yo"], W["m"], sets["m"]["last"]) - wauc(sets["l"]["yo"], W["l"], sets["l"]["last"])}
        for k, gd, cm in keys:
            d[k] = passes(sets["m"], wa, W["m"], N, gd, cm) - passes(sets["l"], wa, W["l"], N, gd, cm)
        for q in (10, 20):
            d[f"escape_reduction_at{q}"] = matched(sets["l"], W["l"], q / 100, N, P) - matched(sets["m"], W["m"], q / 100, N, P)
        return d

    obs = once(np.ones(ga.n, int), np.ones(gc.n, int)); R = []
    for _ in range(B):
        x = ga.draw(rng); R.append(once(x, gc.draw(rng)))
    out = {"B": B}
    for k, o in obs.items():
        z = np.array([r[k] for r in R]); lo, hi = np.percentile(z, [2.5, 97.5])
        out[k] = dict(observed=o, ci95=[lo, hi], sd=float(z.std(ddof=1)), p_two_sided=min(1.0, 2 * (1 + min(int((z <= 0).sum()), int((z >= 0).sum()))) / (B + 1)))
    return out


def splits(arg):
    corpus, name = arg.split(":"); a, c = T(f"{corpus}_valid"), T(f"{corpus}_test")
    j = lambda k: np.concatenate([a[k], c[k]])
    return v5.multi_split_audit_v5(np.concatenate([S(name, f"{corpus}_valid"), S(name, f"{corpus}_test")]), j("y"), j("tier"), j("cid"), j("chars"), j("lines"), min_len_guard=GUARD, n_splits=500)


def lm_pairs(y, L):
    """All (vulnerable, benign) pairs within 5% length, as flat index arrays."""
    neg = np.nonzero(y == 0)[0]; neg = neg[np.argsort(L[neg], kind="mergesort")]; ln = L[neg]; P, Q = [], []
    for i in np.nonzero(y == 1)[0]:
        lo, hi = np.searchsorted(ln, L[i] * .95, "left"), np.searchsorted(ln, L[i] * 1.05, "right")
        if hi > lo: P.append(np.full(hi - lo, i)); Q.append(neg[lo:hi])
    return np.concatenate(P), np.concatenate(Q)


def lm_eval(s, p, q):
    """Weighted length-matched AUROC as a function of integer row weights (sparse, one product per replicate)."""
    from scipy.sparse import csr_matrix
    st = np.append(0, np.nonzero(np.diff(p))[0] + 1); ends = p[st]; ptr = np.append(st, len(p)); shape = (len(st), len(s))
    win = csr_matrix((((s[p] > s[q]) + .5 * (s[p] == s[q])).astype(np.float32), q, ptr), shape=shape)
    one = csr_matrix((np.ones(len(q), np.float32), q, ptr), shape=shape)

    def f(w):
        w = w.astype(np.float64); d = one @ w; ok = (d > 0) & (w[ends] > 0)
        return float(np.average((win @ w)[ok] / d[ok], weights=w[ends][ok])) if ok.any() else float("nan")
    return f


def bowdiff(arg, B=2000):
    """Paired commit bootstrap of BoW+Len minus another scorer."""
    corpus, name = arg.split(":"); c = T(f"{corpus}_test"); y = c["y"]; g = Weighted(c, c["cid"]); rng = np.random.RandomState(7)
    p, q = lm_pairs(y, c["chars"]); s1, s2 = S("BoW_TFIDF_PlusLen", f"{corpus}_test"), S(name, f"{corpus}_test"); F = [lm_eval(x, p, q) for x in (s1, s2)]
    pre = []
    for x in (s1, s2):
        o = np.argsort(x, kind="mergesort"); pre.append((o, y[o].astype(float), np.append(np.nonzero(np.diff(x[o]))[0], len(o) - 1)))
    def once(w):
        a, b = ((wauc(yo, w[o], l), wap(yo, w[o], l)) for o, yo, l in pre)
        return [a[0] - b[0], a[1] - b[1], F[0](w) - F[1](w)]
    o = once(np.ones(len(y))); R = np.array([once(g.draw(rng)[g.g].astype(float)) for _ in range(B)])
    return {"B": B, **{k: dict(observed=o[i], ci95=np.percentile(R[:, i], [2.5, 97.5]).tolist()) for i, k in enumerate(("auroc", "auprc", "lm_auroc"))}}


def within(name, B=2000):
    """Within-project AUROC over the 19 projects, averaged with weights = vulnerable functions, two kinds of interval."""
    c = T("pv_test"); y, pr = c["y"], c["project"]; s = S(name, "pv_test"); rng = np.random.RandomState(11)
    P = [x for x in np.unique(pr) if x and (y[pr == x] == 1).sum() >= 5 and (y[pr == x] == 0).sum() >= 5]
    g = Weighted(c, c["cid"]); parts = []
    for x in P:
        i = np.nonzero(pr == x)[0]; p, q = lm_pairs(y[i], c["chars"][i]); parts.append((i, y[i], s[i], lm_eval(s[i], p, q)))
    def once(w):
        r = []
        for i, yi, si, f in parts:
            wi = w[i]; m = wi > 0; np_ = wi[yi == 1].sum()
            r.append((np_, roc_auc_score(yi[m], si[m], sample_weight=wi[m]) if np_ > 0 and wi[yi == 0].sum() > 0 else np.nan, f(wi) if np_ > 0 else np.nan))
        return np.array(r)
    o = once(np.ones(len(y))); av = lambda r: [float(np.average(r[~np.isnan(r[:, k]), k], weights=r[~np.isnan(r[:, k]), 0])) for k in (1, 2)]
    A = np.array([av(once(g.draw(rng)[g.g].astype(float))) for _ in range(B)])
    Z = np.array([av(o[rng.randint(0, len(P), len(P))]) for _ in range(B)])
    top = sorted(((int(r[0]), x) for r, x in zip(o, P)), reverse=True)[:3]
    ci = lambda M, k: np.percentile(M[:, k], [2.5, 97.5]).tolist()
    return dict(n_projects=len(P), n_vulnerable=int(o[:, 0].sum()), top3=top, B=B, **{n: dict(observed=av(o)[k], ci_commits=ci(A, k), ci_projects=ci(Z, k)) for k, n in enumerate(("auroc", "lm_auroc"))})


def track2(name):
    va, te = T("pv_valid"), T("pv_test"); j = lambda k: np.concatenate([va[k], te[k]]); s = np.concatenate([S(name, "pv_valid"), S(name, "pv_test")])
    d = pd.DataFrame({k: j(k) for k in ("y", "tier", "cid", "lines", "cve_year", "cve_num", "idx")}).assign(s=s)
    n_all = len(d); d = d[d.cve_year > 0].sort_values(["cve_year", "cve_num", "idx"]).reset_index(drop=True)
    bl = np.array_split(np.arange(len(d)), 11); out = {}; x = {k: d[k].to_numpy() for k in d}
    for rule in ("commit_hb", "func_cp", "sahin_mert"):
        R = []
        for b in range(1, 11):
            c = np.concatenate(bl[:b]); e = bl[b]
            if rule == "sahin_mert":
                cut = v5.calibrate_rcps_pass_func(x["s"][c][x["y"][c] == 1], .05, .05, conformal_exp=True)
            else:
                cut = min((v5.calibrate_pass_commit_hb(x["s"][c][x["tier"][c] == t], x["cid"][c][x["tier"][c] == t], .05, D)[0] if rule == "commit_hb"
                           else v5.calibrate_rcps_pass_func(x["s"][c][x["tier"][c] == t], .05, D)) for t in (1, 2))
            pm = x["s"][e] < cut
            R.append([100 * pm.mean()] + [100 * (pm & (x["tier"][e] == t)).sum() / max(1, (x["tier"][e] == t).sum()) for t in (1, 2)]
                     + [100 * v5.commit_averaged_escape(pm, x["tier"][e] == t, x["cid"][e])[0] for t in (1, 2)])
        R = np.array(R); out[rule] = dict(mean_pass=R[:, 0].mean(), mean_func_esc=R[:, 1:3].mean(0).tolist(), mean_commit_esc=R[:, 3:].mean(0).tolist(),
                                          blocks_func_t1_over5=int((R[:, 1] > 5).sum()), blocks_commit_t1_over5=int((R[:, 3] > 5).sum()), blocks_commit_t2_over5=int((R[:, 4] > 5).sum()))
    return dict(n_dated=len(d), n_dated_vulnerable=int(d.y.sum()), n_undated_dropped=n_all - len(d), rules=out)


def block(name):
    """Can auto-block be certified? Grid = 20 upper quantiles of the scores on PrimeVul train, fixed before calibration."""
    grid = np.unique(np.quantile(S(name, "pv_train"), np.linspace(.95, .9995, 20))); out = dict(grid_points=len(grid))
    for corpus in ("pv", "mv") if has_mv(name) else ("pv",):
        a, c = T(f"{corpus}_valid"), T(f"{corpus}_test"); sa, sc = S(name, f"{corpus}_valid"), S(name, f"{corpus}_test"); b = a["y"] == 0
        _, ib, nb = np.unique(a["cid"][b], return_inverse=True, return_counts=True); rows = []
        for lam in grid:
            h = sa >= lam; N = len(np.unique(a["cid"][h])); k = len(np.unique(a["cid"][h & ~b]))
            fpr = float((np.bincount(ib, h[b].astype(float), minlength=len(nb)) / nb).mean())
            rows.append((float(lam), fpr, N, k, float(binom.sf(k - 1, N, .8)) if N else 1.0))
        prec = [r[3] / r[2] for r in rows if r[2] >= 10]
        o = out[corpus] = dict(n_benign_commits=len(nb), max_commit_precision=max(prec) if prec else None, precision_test_passed=any(r[4] <= D / len(grid) for r in rows))
        for al in (.005, .02):
            rm = v5.hb_r_max(len(nb), al, D); ok = [r[0] for r in rows if rm >= 0 and r[1] <= rm + 1e-12 and r[4] <= D / len(grid)]
            f_ok = any(rm >= 0 and r[1] <= rm + 1e-12 for r in rows); r = dict(fpr_target=al, fpr_bound_reachable=bool(rm >= 0), fpr_test_passed=f_ok, certified=bool(ok))
            if ok:
                m = sc >= min(ok); r.update(test_block_pct=100 * float(m.mean()), test_precision=float(c["y"][m].mean()))
            o[str(al)] = r
    return out


def shift(name):
    va, mt = T("pv_valid"), T("mv_test"); sv, sm = S(name, "pv_valid"), S(name, "mv_test")
    cut = min(v5.calibrate_pass_commit_hb(sv[va["tier"] == t], va["cid"][va["tier"] == t], .05, D)[0] for t in (1, 2))
    return dict(cutoff=cut, benign_median_pv_valid=float(np.median(sv[va["y"] == 0])), benign_median_mv_test=float(np.median(sm[mt["y"] == 0])),
                share_pv_valid_below=100 * float((sv < cut).mean()), share_mv_test_below=100 * float((sm < cut).mean()))


def train_scores(name):
    import joblib, fit_scorers as F
    m = joblib.load(ROOT / f"data/models/{name}.joblib"); s = F.score(name, m, "train").astype(np.float64); np.save(SC / f"{name}__train.npy", s)
    return dict(n=len(s), q=np.quantile(s, [.5, .95, .9995]).tolist())


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True); sec, args = sys.argv[1], sys.argv[2:]; t0 = time.time()
    for a in args:
        r = globals()[sec](a); (OUT / f"{sec}__{a.replace(':', '_')}.json").write_text(json.dumps(r, indent=2, default=lambda o: o.item()))
        print(f"{sec} {a} {time.time() - t0:.0f}s", flush=True)
