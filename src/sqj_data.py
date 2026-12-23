"""Extra data behind the figures of the journal version -> results/v6/sqj_<section>.json

python src/sqj_data.py caps    line counts of the released MegaVul file, by class (reads megavul.json)
python src/sqj_data.py sizes   benign functions per PrimeVul validation commit
python src/sqj_data.py drift   Tier 2 escape per commit in each of the 10 time blocks, same steps as track2 in run_v6.py
python src/sqj_data.py shift   share of benign and vulnerable functions below the PrimeVul cutoff on both corpora, by scorer
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
NINE = ("LengthOnly", "BoW_TFIDF_PlusLen", "CodeBERT_512_PlusLen", "VulBERTa_512_PlusLen", "CB_VB_PlusLen_Lin", "UniXcoder_1024_PlusLen", "Fusion_3Backbone_Lin", "UniXcoder_1024_PlusLen_MLP5", "Fusion_3Backbone_MLP5")


def caps():
    import prep_data as p
    n = {0: [], 1: []}
    for it in p.stream_array(p.MV_JSON):
        if not str(it.get("file_path") or "").lower().endswith(p.CPP): continue
        y = int(bool(it.get("is_vul", False))); code = (it.get("func_before") if y else it.get("func")) or ""
        if code.strip(): n[y].append(code.count("\n") + 1)
    e = list(range(0, 861, 20)); r = {}
    for y, t in ((0, "benign"), (1, "vulnerable")):
        v = np.array(n[y]); r[t] = dict(n=len(v), max=int(v.max()), over120=int((v > 120).sum()), hist=np.histogram(v, bins=[x + .5 for x in e])[0].tolist())
    return dict(edges=e, **r)


def sizes():
    d = pd.read_parquet(ROOT / "data/cache/pv_valid.parquet", columns=["cid", "y"]); s = d[d.y == 0].groupby("cid").size().sort_values(ascending=False).to_numpy()
    top = int(np.ceil(.1 * len(s)))
    return dict(commits=len(s), functions=int(s.sum()), mean=float(s.mean()), median=float(np.median(s)), max=int(s.max()), single=int((s == 1).sum()), top10_commits=top, top10_share_pct=float(100 * s[:top].sum() / s.sum()), sizes=s.tolist())


def shift():
    r = {}; q = np.linspace(0, 1, 401)
    for name in ("LengthOnly", "BoW_TFIDF_Pure", *NINE[1:]):
        import run_v6 as rv
        c = json.loads((ROOT / f"results/v6/shift__{name}.json").read_text())["cutoff"]; o = r[name] = dict(cutoff=c)
        for t, f in (("primevul", "pv_valid"), ("megavul", "mv_test"), ("primevul_test", "pv_test")):
            tb, v = rv.T(f), rv.S(name, f); y = tb["y"]
            o[t] = dict(benign_below_pct=float(100 * (v[y == 0] < c).mean()), vuln_below_pct=float(100 * (v[y == 1] < c).mean()), benign_median=float(np.median(v[y == 0])), vuln_median=float(np.median(v[y == 1])))
            if name == "BoW_TFIDF_PlusLen": o[t].update(benign_q=np.quantile(v[y == 0], q).tolist(), vuln_q=np.quantile(v[y == 1], q).tolist())
    return r


def drift():
    import run_v6 as r, v5_audit_suite as v5
    out = {}
    for name in NINE:
        va, te = r.T("pv_valid"), r.T("pv_test"); s = np.concatenate([r.S(name, "pv_valid"), r.S(name, "pv_test")])
        d = pd.DataFrame({k: np.concatenate([va[k], te[k]]) for k in ("y", "tier", "cid", "cve_year", "cve_num", "idx")}).assign(s=s)
        d = d[d.cve_year > 0].sort_values(["cve_year", "cve_num", "idx"]).reset_index(drop=True); x = {k: d[k].to_numpy() for k in d}; bl = np.array_split(np.arange(len(d)), 11); R = []
        for b in range(1, 11):
            c, e = np.concatenate(bl[:b]), bl[b]
            cut = min(v5.calibrate_pass_commit_hb(x["s"][c][x["tier"][c] == t], x["cid"][c][x["tier"][c] == t], .05, r.D)[0] for t in (1, 2)); pm = x["s"][e] < cut
            R.append([100 * pm.mean(), *(100 * v5.commit_averaged_escape(pm, x["tier"][e] == t, x["cid"][e])[0] for t in (1, 2)), int((x["tier"][e] == 1).sum()), int((x["tier"][e] == 2).sum()), int(x["cve_year"][e].min()), int(x["cve_year"][e].max())])
        o = json.loads((ROOT / f"results/v6/track2__{name}.json").read_text())["rules"]["commit_hb"]; m = np.array(R, float)
        assert abs(m[:, 0].mean() - o["mean_pass"]) < 1e-9 and np.allclose(m[:, 1:3].mean(0), o["mean_commit_esc"]) and int((m[:, 2] > 5).sum()) == o["blocks_commit_t2_over5"], name
        out[name] = dict(zip(("pass_pct", "t1", "t2", "n1", "n2", "year_min", "year_max"), map(list, zip(*R))))
    return out


if __name__ == "__main__":
    k = sys.argv[1]; r = {"caps": caps, "sizes": sizes, "shift": shift, "drift": drift}[k]()
    (ROOT / f"results/v6/sqj_{k}.json").write_text(json.dumps(r, default=lambda o: o.item())); print(k, {a: (b if not isinstance(b, (list, dict)) else "...") for a, b in r.items()})
    if k == "caps": print({t: {a: r[t][a] for a in ("n", "max", "over120")} for t in ("benign", "vulnerable")})
