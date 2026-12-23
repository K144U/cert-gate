"""Build the clean evaluation tables once and cache them, with the same rules as cell 2 of build_v5_colab.py.

python src/prep_data.py primevul   -> data/cache/pv_{train,valid,test,test_paired}.parquet
python src/prep_data.py megavul    -> data/cache/mv_{valid,test}.parquet, results/megavul_build_counts.json
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import v5_audit_suite as v5

RAW, CACHE = ROOT / "data/primevul/raw", ROOT / "data/cache"
MV_JSON = ROOT / "data/megavul/megavul.json"
CPP = (".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx")


def primevul():
    d = {}
    for sp in ("train", "valid", "test", "test_paired"):
        rows = []
        with open(RAW / f"primevul_{sp}.jsonl", encoding="utf-8") as f:
            for i, line in enumerate(f):
                o = json.loads(line)
                fn, y = o.get("func") or "", int(o["target"])
                m = v5.CVE_RE.search(str(o.get("cve") or ""))
                rows.append((i, int(o["idx"]), y, str(o.get("commit_id") or ""), str(o.get("project") or ""),
                             v5.assign_tier(v5.parse_cwes(o.get("cwe", [])), y), int(m.group(1)) if m else -1,
                             int(m.group(2)) if m else -1, len(fn), fn.count("\n") + 1 if fn else 0,
                             v5.norm_code_hash(fn), fn))
        d[sp] = pd.DataFrame(rows, columns=["row", "idx", "y", "cid", "project", "tier", "cve_year", "cve_num",
                                            "chars", "lines", "code_hash", "func"])
    three = pd.concat([d[s].assign(sp=s) for s in ("train", "valid", "test")])
    n = three[three.cid != ""].groupby("cid").sp.nunique()
    leaked = set(n[n > 1].index)
    three[["code_hash", "cid"]].to_parquet(CACHE / "pv_all_hashes.parquet")
    for sp in d:
        x = d[sp] if sp == "test_paired" else d[sp][~d[sp].cid.isin(leaked)]
        x.reset_index(drop=True).to_parquet(CACHE / f"pv_{sp}.parquet")
        print(sp, len(x), "vulnerable", int(x.y.sum()), "tiers", x.tier.value_counts().to_dict(), flush=True)
    print("leaked commits", len(leaked), "| train 20th percentile of length", np.percentile(
        d["train"][~d["train"].cid.isin(leaked)].chars, 20))


def stream_array(path, chunk=1 << 24):
    """Yield the items of a huge top-level JSON array without holding the whole file in memory."""
    dec, buf, pos, eof = json.JSONDecoder(), "", 0, False
    with open(path, encoding="utf-8") as f:
        buf = f.read(chunk)
        pos = buf.index("[") + 1
        while True:
            while pos < len(buf) and buf[pos] in " \r\n\t,":
                pos += 1
            if pos < len(buf) and buf[pos] == "]":
                return
            try:
                if pos >= len(buf):
                    raise ValueError
                item, pos = dec.raw_decode(buf, pos)
                yield item
            except ValueError:
                more = f.read(chunk)
                if not more:
                    raise
                buf, pos = buf[pos:] + more, 0


def megavul():
    h = pd.read_parquet(CACHE / "pv_all_hashes.parquet")
    pv_h, pv_c = set(h.code_hash), set(h.cid) - {""}
    c = dict(raw=0, cpp_benign=0, cpp_vulnerable=0, dup_primevul=0, dup_within=0, over120_vulnerable=0, over120_benign=0)
    seen, rows, shared = set(), [], []
    for i, it in enumerate(stream_array(MV_JSON)):
        c["raw"] += 1
        if not str(it.get("file_path") or "").lower().endswith(CPP):
            continue
        y = int(bool(it.get("is_vul", False)))
        code = (it.get("func_before") if y else it.get("func")) or ""
        if not code.strip():
            continue
        c["cpp_vulnerable" if y else "cpp_benign"] += 1
        ch, cid = v5.norm_code_hash(code), str(it.get("commit_hash") or f"mv_idx_{i}")
        if ch in pv_h or cid in pv_c:
            c["dup_primevul"] += 1
            if ch in pv_h:
                shared.append((ch, code))
            continue
        if ch in seen:
            c["dup_within"] += 1
            continue
        seen.add(ch)
        nl = code.count("\n") + 1
        if nl > 120:
            c["over120_vulnerable" if y else "over120_benign"] += 1
            continue
        rows.append((cid, y, v5.assign_tier(v5.parse_cwes(it.get("cwe_ids", [])), y), len(code), nl, ch, code))
    df = pd.DataFrame(rows, columns=["cid", "y", "tier", "chars", "lines", "code_hash", "func"])
    u = sorted(set(df.cid))
    perm = np.random.RandomState(2026).permutation(len(u))
    va = {u[k] for k in perm[: len(u) // 2]}
    for sp, m in (("valid", df.cid.isin(va)), ("test", ~df.cid.isin(va))):
        x = df[m].reset_index(drop=True)
        x.to_parquet(CACHE / f"mv_{sp}.parquet")
        v = x[x.y == 1]
        c[sp] = dict(rows=len(x), commits=int(x.cid.nunique()), vulnerable=len(v), tier1=int((x.tier == 1).sum()),
                     tier2=int((x.tier == 2).sum()), benign_commits=int(x[x.y == 0].cid.nunique()),
                     vulnerable_commits=int(v.cid.nunique()), tier1_commits=int(x[x.tier == 1].cid.nunique()),
                     tier2_commits=int(x[x.tier == 2].cid.nunique()),
                     vulnerable_per_commit=len(v) / v.cid.nunique())
    pd.DataFrame(shared, columns=["code_hash", "func"]).drop_duplicates("code_hash").to_parquet(CACHE / "mv_shared_with_pv.parquet")
    (ROOT / "results/megavul_build_counts.json").write_text(json.dumps(c, indent=2))
    print(json.dumps(c, indent=2))


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    {"primevul": primevul, "megavul": megavul}[sys.argv[1]]()
