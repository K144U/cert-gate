"""Counts for the data table, read from the raw PrimeVul files and the cached clean tables -> results/v6/hygiene.json"""
import json, math, sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from prep_data import RAW, CACHE

raw = {}
for sp in ("train", "valid", "test"):
    with open(RAW / f"primevul_{sp}.jsonl", encoding="utf-8") as f:
        r = [(int(o["target"]), str(o.get("commit_id") or ""), str(o.get("project") or "")) for o in map(json.loads, f)]
    raw[sp] = pd.DataFrame(r, columns=["y", "cid", "project"])
a = pd.concat([d.assign(sp=s) for s, d in raw.items()]); a = a[a.cid != ""]
n = a.groupby("cid").agg(sp=("sp", "nunique"), pr=("project", "nunique")); lk = n[n.sp > 1]; z = a[a.cid.isin(lk.index)]
floor = lambda c, d=0.0125: 100 * (1 - d ** (1 / c))
out = {"raw_total": sum(map(len, raw.values())), "leaked_commits": len(lk), "leaked_cross_project": int((lk.pr > 1).sum()), "leaked_rows": len(z), "leaked_vulnerable": int(z.y.sum()), "need_positives": math.ceil(math.log(.0125) / math.log(.95)), "need_benign_commits": math.ceil(math.log(.0125) / math.log(.995))}
v = raw["valid"].groupby("cid").y.agg(["sum", "count"])
out["valid_commits"] = dict(all=len(v), positive=int((v["sum"] > 0).sum()), with_benign=int(((v["sum"] > 0) & (v["count"] > v["sum"])).sum()), benign_only=int((v["sum"] == 0).sum()))
for sp in ("train", "valid", "test"):
    d = pd.read_parquet(CACHE / f"pv_{sp}.parquet", columns=["y", "cid", "tier", "chars", "cve_year"]); q = d[d.y == 1]; b = d[d.y == 0]; m = b.groupby("cid").size()
    out[sp] = dict(raw=len(raw[sp]), raw_vuln=int(raw[sp].y.sum()), rows=len(d), vuln=len(q), t1=int((d.tier == 1).sum()), t2=int((d.tier == 2).sum()), leaked=int((z.sp == sp).sum()), leaked_vuln=int(z[z.sp == sp].y.sum()), benign_commits=len(m), benign_mean=float(m.mean()), benign_median=float(m.median()), benign_max=int(m.max()),
                   vuln_commits=int(q.cid.nunique()), t1_commits=int(q[q.tier == 1].cid.nunique()), t2_commits=int(q[q.tier == 2].cid.nunique()), floor=floor(len(m)), vuln_2022_pct=float(100 * (q.cve_year >= 2022).mean()), benign_dated=int((b.cve_year > 0).sum()), benign_undated=int((b.cve_year <= 0).sum()), p20_chars=float(np.percentile(d.chars, 20)))
mv = json.loads((ROOT / "results/megavul_build_counts.json").read_text())
for sp in ("valid", "test"): out[f"mv_{sp}_floor"] = floor(mv[sp]["benign_commits"])
(ROOT / "results/v6/hygiene.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out))
