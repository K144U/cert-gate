"""PrimeVul Table 5 gates with the old limit and the exact limit, on the same scores, next to the printed values.

python src/compare_gate_fix.py NAME [NAME ...] -> prints rows, writes results/fix1_before_after_NAME.json
"""
import importlib.util, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def mod(name, path):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    return m


new = mod("v5new", ROOT / "src/v5_audit_suite.py")
old = mod("v5old", ROOT / "backup_before_fixes_2026-12-23/src/v5_audit_suite.py")
printed = json.loads((ROOT / "backup_before_fixes_2026-12-23/results/v5_all_results.json").read_text())["models"]
C = ["cid", "y", "tier", "chars", "lines", "project"]
va, te = (pd.read_parquet(ROOT / f"data/cache/pv_{s}.parquet", columns=C) for s in ("valid", "test"))


def scores(n):
    if n == "LengthOnly":
        return va.chars.to_numpy(float), te.chars.to_numpy(float)
    if n == "ProjectPrior_NoCode":
        tr = pd.read_parquet(ROOT / "data/cache/pv_train.parquet", columns=["project", "y"])
        g = tr.y.mean(); a = tr.groupby("project").y.agg(["sum", "count"]); r = (a["sum"] + 10 * g) / (a["count"] + 10)
        return va.project.map(r).fillna(g).to_numpy(), te.project.map(r).fillna(g).to_numpy()
    return tuple(np.load(ROOT / f"data/scores/{n}__{s}.npy") for s in ("valid", "test"))


for n in sys.argv[1:]:
    sv, st = scores(n)
    arg = [x for s, d in ((sv, va), (st, te)) for x in (s, d.y.to_numpy(), d.tier.to_numpy(), d.cid.to_numpy(), d.chars.to_numpy())]
    o, w = (m.eval_gates_with_loc(*arg, te.lines.to_numpy()) for m in (old, new))
    out = {"auroc_refit": float(new.roc_auc_score(te.y, st)), "auroc_printed": printed[n]["test_auroc"]}
    print(f"{n}: AUROC refit {out['auroc_refit']:.4f} printed {out['auroc_printed']:.4f}")
    for g in ("PT_RCPS_CommitHB", "PT_RCPS_CommitHB_Guard184", "PT_RCPS_FuncCP", "PT_RCPS_FuncCP_Guard184"):
        f = lambda r: (r[g]["auto_pass_pct"], r[g]["loc_cleared_pct"], r[g]["k_all_esc"])
        out[g] = {"printed": f(printed[n]["pv_gates"]), "old_code": f(o), "new_code": f(w)}
        print(f"  {g[8:]:18s} printed {f(printed[n]['pv_gates'])}  old {f(o)}  new {f(w)}")
    # the limit holds just below the cutoff and breaks if the cutoff score passes too
    for t in (1, 2):
        m = va.tier.to_numpy() == t
        cut, nc = new.calibrate_pass_commit_hb(sv[m], va.cid.to_numpy()[m], 0.05, 0.0125)
        u = [new.hoeffding_bentkus_ucb(new.commit_averaged_escape(p, m, va.cid.to_numpy())[0], nc, 0.0125) for p in (sv < cut, sv <= cut)]
        out[f"tier{t}_bound_below_and_at_cutoff"] = u
        print(f"  tier {t}: bound below cutoff {u[0]:.5f}, at cutoff {u[1]:.5f}, check {'ok' if u[0] <= .05 + 1e-6 < u[1] else 'FAIL'}")
    (ROOT / f"results/fix1_before_after_{n}.json").write_text(json.dumps(out, indent=2))
