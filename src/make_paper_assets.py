"""Write every generated number and table of the paper from result files.

Reads results/v6/*.json (recomputed), results/v5_all_results.json (rows marked with a dagger) and results/megavul_build_counts.json.
Writes paper/generated/numbers.tex (used as \\val{key}), paper/generated/tab_*.tex and results/v6/holm.json.
"""
import json, math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
V6, GEN = ROOT / "results/v6", ROOT / "paper/generated"
GEN.mkdir(parents=True, exist_ok=True)
J = lambda s, n: json.loads((V6 / f"{s}__{n}.json").read_text())
OLD = json.loads((ROOT / "results/v5_all_results.json").read_text())
L, P, BP, B, C, V, X = "LengthOnly ProjectPrior_NoCode BoW_TFIDF_Pure BoW_TFIDF_PlusLen CodeBERT_512_PlusLen VulBERTa_512_PlusLen CB_VB_PlusLen_Lin".split()
U, FL, UM, FM = "UniXcoder_1024_PlusLen Fusion_3Backbone_Lin UniXcoder_1024_PlusLen_MLP5 Fusion_3Backbone_MLP5".split()
NAME = {L: "Length only", P: "Project prior", BP: "BoW", B: "BoW+Len", C: "CodeBERT+Len", V: "VulBERTa+Len", X: "CB+VB+Len",
        U: "UniXcoder+Len", FL: "3-backbone linear", UM: "UniXcoder MLP", FM: "3-backbone MLP", "Perfect": "Perfect detector"}
KEY = {L: "len", P: "prior", BP: "bow", B: "bowlen", C: "cb", V: "vb", X: "cbvb", U: "ux", FL: "fuslin", UM: "uxmlp", FM: "fusmlp"}
NEW, OLDM, OLDMV = [L, P, BP, B, C, V, X], [U, FL, UM, FM], [U, UM]
R = {n: J("model", n) for n in NEW} | {n: OLD["models"][n] for n in OLDM}
dag = lambda n: NAME[n] + (r"$^{\dagger}$" if n in OLDM else "")
CC, CG, FC, FG = "PT_RCPS_CommitHB PT_RCPS_CommitHB_Guard184 PT_RCPS_FuncCP PT_RCPS_FuncCP_Guard184".split()
num = {}


def put(k, v, f="{:.2f}"):
    num[k] = f.format(v) if not isinstance(v, str) else v


def table(name, spec, head, blocks, size=r"\footnotesize", sep="4pt"):
    body = "\n\\midrule\n".join("\n".join(" & ".join(r) + r" \\" for r in b) for b in blocks)
    (GEN / f"tab_{name}.tex").write_text(f"{size}\\setlength{{\\tabcolsep}}{{{sep}}}%\n\\begin{{tabular}}{{{spec}}}\n\\toprule\n{head}\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n", encoding="utf-8")


b = lambda s: r"\textbf{" + s + "}"
ge = lambda n, s: (r"$\geq$" + s) if n in OLDM else s
rng = lambda v, f="{:.1f}": (f.format(min(v)), f.format(max(v)))
sg = lambda v, d=3: f"${v:+.{d}f}$"
pv = lambda p: r"$<$0.001" if p < 0.001 else f"{p:.3f}"

# ---------------------------------------------------------------- Table 2: simulation at a true rate of 2%
sim = {k: J("sim", k)["0.02"] for k in ("uniform", "real05", L, B, C, V, X)}
lab = {"uniform": ("Equal, 37 each", "assumed"), "real05": ("Real", "assumed")}
table("sim", "llccc", "Commit sizes & Correlation from & $\\rho$ & Func-CP fails & Commit-HB fails \\\\",
      [[(lab[k][0], lab[k][1], f"{s['rho']:.3f}", f"{s['func_cp_failure_pct']:.1f}\\%", f"{s['commit_hb_failure_pct']:.2f}\\%") for k, s in list(sim.items())[:2]],
       [("Real", NAME[k], f"{s['rho']:.3f}", f"{s['func_cp_failure_pct']:.1f}\\%", f"{s['commit_hb_failure_pct']:.2f}\\%") for k, s in list(sim.items())[2:]]])
f = [sim[k]["func_cp_failure_pct"] for k in (L, B, C, V, X)]
num["sim.lo"], num["sim.hi"] = rng(f); num["sim.xlo"], num["sim.xhi"] = rng([v / 1.25 for v in f], "{:.0f}")
num["sim.rholo"], num["sim.rhohi"] = rng([sim[k]["rho"] for k in (L, B, C, V, X)], "{:.3f}")
put("sim.uniform", sim["uniform"]["func_cp_failure_pct"], "{:.1f}"); put("sim.real", sim["real05"]["func_cp_failure_pct"], "{:.1f}")
put("sim.hbmax", max(s["commit_hb_failure_pct"] for s in sim.values())); put("sim.floor", sim[L]["commit_hb_floor_pct"], "{:.3f}")
for n in (L, B, C, V, X): put(f"icc05.{KEY[n]}", R[n]["icc"]["0.005"], "{:.3f}")

# ---------------------------------------------------------------- Table 3: 500 splits
SP = {("pv", n): J("splits", f"pv_{n}") for n in (L, B, C, V, X)} | {("mv", n): J("splits", f"mv_{n}") for n in (L, B, C, V, X)}
SP |= {("pv", n): OLD["multi_split_500"][n]["primevul"] for n in (UM, FM)} | {("mv", UM): OLD["multi_split_500"][UM]["megavul_le120"]}
ca, fw, fc, sm = "CommitHB_commit_esc_overshoot_t1_t2_any CommitHB_func_esc_overshoot_t1_t2_any FuncCP_func_esc_overshoot_t1_t2_any SahinMert_func_esc_overshoot_t1_t2_any".split()
row = lambda c, n: (dag(n), *(ge(n, f"{SP[c, n][k][0]:.2f}") + f" $\\pm$ {SP[c, n][k][1]:.2f}" for k in ("CommitHB_autopass_mean_sd", "CommitHB_loc_cleared_mean_sd")),
                    ge(n, f"{SP[c, n][ca][2]:.1f}"), ge(n, f"{SP[c, n][fw][2]:.1f}"), f"{SP[c, n][fc][2]:.1f}", f"{SP[c, n][sm][2]:.1f}")
hd = lambda t, k: [(r"\multicolumn{%d}{l}{\emph{%s}}" % (k, t),)]
table("splits", "lcccccc", "& \\multicolumn{2}{c}{Commit-HB pass (\\%)} & \\multicolumn{4}{c}{Splits with escape over 5\\% (\\%)} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-7}\n"
      "& & & Commit-HB & Commit-HB & Func-CP & \\c{S}\\&M \\\\\nScorer & Functions & Lines & per commit & all vuln. & all vuln. & all vuln. \\\\",
      [hd("PrimeVul", 7) + [row("pv", n) for n in (L, B, C, V, X, UM, FM)], hd("MegaVul, at most 120 lines", 7) + [row("mv", n) for n in (L, B, C, V, X, UM)]])
mvm = (L, B, C, V, X, UM)
num["split.mv.fwlo"], num["split.mv.fwhi"] = rng([SP["mv", n][fw][2] for n in mvm]); num["split.mv.fclo"], num["split.mv.fchi"] = rng([SP["mv", n][fc][2] for n in mvm])
assert all(SP["mv", n][fw][2] > SP["mv", n][fc][2] for n in mvm), "claim: Commit-HB is worse than Func-CP on all-vulnerability escape on every MegaVul row"
put("split.camax", max(SP[k][ca][2] for k in SP), "{:.1f}"); num["split.pv.fclo"], num["split.pv.fchi"] = rng([SP["pv", n][fc][2] for n in (L, B, C, V, X, UM, FM)])
put("split.pv.fwmax", max(SP["pv", n][fw][2] for n in (L, B, C, V, X)), "{:.1f}")
num["split.pv.smlo"], num["split.pv.smhi"] = rng([SP["pv", n][sm][2] for n in (L, B, C, V, X, UM, FM)]); num["split.mv.smlo"], num["split.mv.smhi"] = rng([SP["mv", n][sm][2] for n in mvm])
for n in mvm: put(f"split.mv.fw.{KEY[n]}", SP["mv", n][fw][2], "{:.1f}"); put(f"split.mv.fc.{KEY[n]}", SP["mv", n][fc][2], "{:.1f}")

# ---------------------------------------------------------------- Table 4: discrimination
def disc(n):
    r = R[n]; m = r.get("megavul_le120") if n in NEW + OLDMV else None; w = r["within_project"]
    return (dag(n), f"{r['test_auroc']:.3f}", f"{r['test_auprc']:.3f}", f"{r['length_matched_auroc']:.3f}", f"{w['within_project_auroc']:.3f}", f"{w['within_project_lm_auroc']:.3f}",
            f"{r['paired']['paired_win_pct']:.1f}" if n != P else "n/a", f"{m['test_auroc']:.3f}" if m else "n/a", f"{m['length_matched_auroc']:.3f}" if m else "n/a")
table("disc", "lcccccccc", "& \\multicolumn{3}{c}{PrimeVul test} & \\multicolumn{2}{c}{Within project} & Fix pairs & \\multicolumn{2}{c}{MegaVul test} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-7}\\cmidrule(lr){8-9}\n"
      "Scorer & AUROC & AUPRC & LM & AUROC & LM & win (\\%) & AUROC & LM \\\\", [[disc(n) for n in (L, P, BP, B)], [disc(n) for n in (C, V, X)], [disc(n) for n in OLDM]])
for n in R:
    r = R[n]; k = KEY[n]; put(f"pv.auc.{k}", r["test_auroc"], "{:.3f}"); put(f"pv.ap.{k}", r["test_auprc"], "{:.3f}"); put(f"pv.lm.{k}", r["length_matched_auroc"], "{:.3f}")
    put(f"wp.lm.{k}", r["within_project"]["within_project_lm_auroc"], "{:.3f}")
    if n != P: put(f"pair.{k}", r["paired"]["paired_win_pct"], "{:.1f}")
    if n in NEW + OLDMV and "megavul_le120" in r: put(f"mv.auc.{k}", r["megavul_le120"]["test_auroc"], "{:.3f}"); put(f"mv.lm.{k}", r["megavul_le120"]["length_matched_auroc"], "{:.3f}")
v4 = pd.read_csv(ROOT / "results/v4_summary_tables.csv").set_index("model")
for k, n in (("cb", "CodeBERT_512"), ("vb", "VulBERTa_512"), ("ux", "UniXcoder_1024")): put(f"res.{k}", v4.loc[n + "_Residualized", "pair_win"], "{:.1f}"); put(f"resp.{k}", v4.loc[n + "_Residualized", "pair_p"], "{:.2f}")

# within-project intervals
W = {n: J("within", n) for n in (L, P, BP, B, C, V, X)}
ci = lambda c, d=3: f"[{c[0]:.{d}f}, {c[1]:.{d}f}]"
table("within", "lccc", "Scorer & LM-AUROC & 95\\% interval, commits & 95\\% interval, projects \\\\", [[(NAME[n], f"{W[n]['lm_auroc']['observed']:.3f}", ci(W[n]["lm_auroc"]["ci_commits"]), ci(W[n]["lm_auroc"]["ci_projects"])) for n in (L, BP, B, C, V, X)]])
put("wp.n", W[L]["n_projects"], "{:d}"); put("wp.nv", W[L]["n_vulnerable"], "{:d}"); put("wp.top3", sum(t[0] for t in W[L]["top3"]), "{:d}")
for n in (BP, B, C, V, X):
    c = W[n]["lm_auroc"]["ci_projects"]; put(f"wp.plo.{KEY[n]}", c[0]); put(f"wp.phi.{KEY[n]}", c[1])

# paired BoW+Len differences
pairs = [("pv", n) for n in (L, C, V, X)] + [("mv", n) for n in (L, C, V, X)]
BD = {k: J("bowdiff", f"{k[0]}_{k[1]}") for k in pairs if (V6 / f"bowdiff__{k[0]}_{k[1]}.json").exists()}
bd = lambda k: (NAME[k[1]], *(f"{sg(BD[k][m]['observed'])} [{BD[k][m]['ci95'][0]:+.3f}, {BD[k][m]['ci95'][1]:+.3f}]" for m in ("auroc", "auprc", "lm_auroc")))
table("bowdiff", "lccc", "BoW+Len minus & AUROC & AUPRC & LM-AUROC \\\\", [hd("PrimeVul test", 4) + [bd(k) for k in BD if k[0] == "pv"], hd("MegaVul test", 4) + [bd(k) for k in BD if k[0] == "mv"]], size=r"\scriptsize")
num["bd.allpositive"] = "yes" if all(BD[k][m]["ci95"][0] > 0 for k in BD for m in ("auroc", "auprc", "lm_auroc")) else "no"

# ---------------------------------------------------------------- Table 5: PrimeVul gates
def g5(n, a, g):
    p, q = R[n]["pv_gates"][a], R[n]["pv_gates"][g]; w = (lambda s: ge(n, s)) if a == CC else (lambda s: s)
    r = [dag(n), w(f"{p['auto_pass_pct']:.2f}"), w(f"{p['loc_cleared_pct']:.2f}"), w(str(p["k_all_esc"]))]
    if a == CC: r += [w(f"{p['commit_esc_t1_pct']:.2f}"), w(f"{p['commit_esc_t2_pct']:.2f}")]
    return tuple(r + [w(f"{q['auto_pass_pct']:.2f}"), w(f"{q['loc_cleared_pct']:.2f}"), w(str(q["k_all_esc"]))])
grp = [(L, P, BP, B), (C, V, X), OLDM]
table("pvgate", "lcccccccc", "& \\multicolumn{5}{c}{Commit-HB} & \\multicolumn{3}{c}{Commit-HB, guard 184} \\\\\n\\cmidrule(lr){2-6}\\cmidrule(lr){7-9}\nScorer & Pass & Lines & Missed & T1 esc. & T2 esc. & Pass & Lines & Missed \\\\", [[g5(n, CC, CG) for n in g] for g in grp])
table("pvfunc", "lcccccc", "& \\multicolumn{3}{c}{Func-CP} & \\multicolumn{3}{c}{Func-CP, guard 184} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\nScorer & Pass & Lines & Missed & Pass & Lines & Missed \\\\", [[g5(n, FC, FG) for n in g] for g in grp])
for n in NEW:
    for a, t in ((CC, "cc"), (CG, "cg"), (FC, "fc"), (FG, "fg")):
        q = R[n]["pv_gates"][a]; put(f"pv.{t}.pass.{KEY[n]}", q["auto_pass_pct"]); put(f"pv.{t}.loc.{KEY[n]}", q["loc_cleared_pct"]); put(f"pv.{t}.k.{KEY[n]}", q["k_all_esc"], "{:d}")
ln = (B, C, V, X); lr = lambda c, n: (R[n]["pv_gates"] if c == "pv" else R[n]["megavul_le120"]["gates_target_recal"])[CC]["loc_cleared_pct"]
ratio = {(c, n): lr(c, n) / lr(c, L) for c in ("pv", "mv") for n in (BP, B, C, V, X)}
for (c, n), v in ratio.items(): put(f"ratio.{c}.{KEY[n]}", v, "{:.1f}")
for c in ("pv", "mv"): num[f"ratio.{c}.lo"], num[f"ratio.{c}.hi"] = rng([v for (d, _), v in ratio.items() if d == c])
assert [k for k, v in ratio.items() if v >= 2] == [("pv", X), ("mv", X)], "claim: only CB+VB+Len reaches twice length only"
allp = [R[n]["pv_gates"][CC] for n in (L, BP, B, C, V, X)]; allm = [R[n]["megavul_le120"]["gates_target_recal"][CC] for n in (L, BP, B, C, V, X)]
for c, a in (("pv", allp), ("mv", allm)):
    num[f"{c}.cc.passlo"], num[f"{c}.cc.passhi"] = rng([q["auto_pass_pct"] for q in a]); num[f"{c}.cc.loclo"], num[f"{c}.cc.lochi"] = rng([q["loc_cleared_pct"] for q in a])

# ---------------------------------------------------------------- block side
BL = {n: J("block", n) for n in (L, P, BP, B, C, V, X, "Perfect")}
yn = lambda z: b("yes") if z["certified"] else ("no$^{*}$" if not z["fpr_bound_reachable"] else "no")
def blk(n):
    r = [NAME[n]]
    for c in ("pv", "mv"):
        q = BL[n].get(c); r += [f"{100 * q['max_commit_precision']:.0f}\\%", yn(q["0.005"]), yn(q["0.02"])] if q else ["n/a"] * 3
    return tuple(r)
table("block", "lcccccc", "& \\multicolumn{3}{c}{PrimeVul} & \\multicolumn{3}{c}{MegaVul} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\n& Best & \\multicolumn{2}{c}{Certified at} & Best & \\multicolumn{2}{c}{Certified at} \\\\\nScorer & precision & 0.5\\% & 2\\% & precision & 0.5\\% & 2\\% \\\\",
      [[blk("Perfect")], [blk(n) for n in (L, P, BP, B, C, V, X)]])
assert not any(BL[n][c][a]["certified"] for n in BL if n != "Perfect" for c in ("pv", "mv") if c in BL[n] for a in ("0.005", "0.02"))
num["blk.pv.plo"], num["blk.pv.phi"] = rng([100 * BL[n]["pv"]["max_commit_precision"] for n in BL if n != "Perfect"], "{:.0f}"); num["blk.mv.plo"], num["blk.mv.phi"] = rng([100 * BL[n]["mv"]["max_commit_precision"] for n in BL if n != "Perfect" and "mv" in BL[n]], "{:.0f}")

# ---------------------------------------------------------------- Table 6: MegaVul gates, own calibration and zero-shot
def mvg(n):
    g = R[n]["megavul_le120"]["gates_target_recal"]; p, q, f_ = g[CC], g[CG], g[FC]; w = lambda k: ge(n, f"{p[k]:.2f}")
    return (dag(n), w("auto_pass_pct"), w("loc_cleared_pct"), w("commit_esc_t1_pct"), w("commit_esc_t2_pct"), w("esc_t1_pct"), w("esc_t2_pct"), ge(n, f"{q['auto_pass_pct']:.2f}"), ge(n, f"{q['loc_cleared_pct']:.2f}"), f"{f_['auto_pass_pct']:.2f}")
table("mvgate", "lccccccccc", "& \\multicolumn{6}{c}{Commit-HB} & \\multicolumn{2}{c}{Guard 184} & Func-CP \\\\\n\\cmidrule(lr){2-7}\\cmidrule(lr){8-9}\\cmidrule(lr){10-10}\n& & & \\multicolumn{2}{c}{per commit} & \\multicolumn{2}{c}{all vuln.} & & & \\\\\nScorer & Pass & Lines & T1 & T2 & T1 & T2 & Pass & Lines & Pass \\\\",
      [[mvg(n) for n in (L, BP, B)], [mvg(n) for n in (C, V, X)], [mvg(n) for n in OLDMV]], sep="3.4pt")
ZG = lambda n: R[n]["megavul_le120"]["gates_true_zeroshot_from_pv"]; TG = lambda n: R[n]["megavul_le120"]["gates_target_recal"]
Z = {n: ZG(n)["PV_cal_CommitHB_on_MV"] for n in (L, BP, B, C, V, X)}; SH = {n: J("shift", n) for n in Z}
def zsr(n):
    z = ZG(n)["PV_cal_CommitHB_on_MV"]; e = lambda k: b(f"{z[k]:.2f}") if z[k] > 5 else ge(n, f"{z[k]:.2f}")
    return (dag(n), ge(n, f"{TG(n)[CC]['auto_pass_pct']:.2f}"), ge(n, f"{z['auto_pass_pct']:.2f}"), *(e(k) for k in ("commit_esc_t1_pct", "commit_esc_t2_pct", "esc_t1_pct", "esc_t2_pct")), f"{TG(n)[FC]['auto_pass_pct']:.2f}", f"{ZG(n)['PV_cal_FuncCP_on_MV']['auto_pass_pct']:.2f}")
table("zs", "lcccccccc", "& \\multicolumn{6}{c}{Commit-HB} & \\multicolumn{2}{c}{Func-CP} \\\\\n\\cmidrule(lr){2-7}\\cmidrule(lr){8-9}\n& Pass, & Pass, & \\multicolumn{2}{c}{Moved, per commit} & \\multicolumn{2}{c}{Moved, all vuln.} & Pass, & Pass, \\\\\nScorer & own & moved & T1 & T2 & T1 & T2 & own & moved \\\\", [[zsr(n) for n in Z], [zsr(n) for n in OLDMV]])
md = lambda n, v: f"{v:.0f}" if n == L else f"{v:.4f}"
table("shift", "lcccc", "& \\multicolumn{2}{c}{Median benign score} & \\multicolumn{2}{c}{Functions below the cutoff (\\%)} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\nScorer & PrimeVul valid & MegaVul test & PrimeVul valid & MegaVul test \\\\", [[(NAME[n], md(n, q["benign_median_pv_valid"]), md(n, q["benign_median_mv_test"]), f"{q['share_pv_valid_below']:.1f}", f"{q['share_mv_test_below']:.1f}") for n, q in SH.items()]])
for n in (L, BP, B, C, V, X, U, UM): put(f"zs.fc.own.{KEY[n]}", TG(n)[FC]["auto_pass_pct"], "{:.1f}"); put(f"zs.fc.mov.{KEY[n]}", ZG(n)["PV_cal_FuncCP_on_MV"]["auto_pass_pct"], "{:.1f}")
assert [n for n in Z if Z[n]["auto_pass_pct"] < TG(n)[CC]["auto_pass_pct"]] == [L], "claim: every code scorer passes more with the moved cutoff"
assert all(max(Z[n]["esc_t1_pct"], Z[n]["esc_t2_pct"]) > 5 for n in Z if n != L) and max(Z[L]["esc_t1_pct"], Z[L]["esc_t2_pct"]) < 5, "claim: moved cutoff lets over 5% of all vulnerabilities in a tier through for every code scorer"
for n, z in Z.items():
    k = KEY[n]; put(f"zs.pass.{k}", z["auto_pass_pct"], "{:.1f}"); put(f"zs.t2.{k}", z["commit_esc_t2_pct"]); put(f"zs.t1.{k}", z["commit_esc_t1_pct"]); m = R[n]["megavul_le120"]["gates_target_recal"][CC]
    put(f"mv.cc.pass.{k}", m["auto_pass_pct"], "{:.1f}"); put(f"mv.cc.loc.{k}", m["loc_cleared_pct"]); put(f"mv.cg.pass.{k}", R[n]["megavul_le120"]["gates_target_recal"][CG]["auto_pass_pct"])
over = [n for n in Z if Z[n]["commit_esc_t2_pct"] > 5 or Z[n]["commit_esc_t1_pct"] > 5]
assert over == [B, X], f"claim: zero-shot per-commit escape is over 5% for BoW+Len and CB+VB+Len only, got {over}"
assert all(SH[n]["benign_median_mv_test"] < SH[n]["benign_median_pv_valid"] for n in SH)
own = [R[n]["megavul_le120"]["gates_target_recal"][CC] for n in Z]; ce = [q[k] for q in own for k in ("commit_esc_t1_pct", "commit_esc_t2_pct")]
num["mv.own.celo"], num["mv.own.cehi"] = rng(ce, "{:.2f}"); put("mv.own.nfover", sum(max(q["esc_t1_pct"], q["esc_t2_pct"]) > 5 for q in own), "{:d}"); assert max(ce) < 5

# ---------------------------------------------------------------- Table 7: matched pass and one Holm family of 25
FAM = (B, C, V, X, UM); BT = {n: J("boot", f"mv_{n}") for n in FAM if n != UM}; raw = {}
tests = [("escape_reduction_at10", "At 10\\%"), ("escape_reduction_at20", "At 20\\%"), ("delta_pass_CommitHB_joint", "Commit-HB"), ("delta_pass_CommitHB_Guard184_joint", "Guard 184"), ("delta_auroc", "AUROC")]
for n in FAM:
    for t, _ in tests:
        if n != UM: raw[n, t] = BT[n][t]["p_two_sided"]
        else:
            o = OLD["holm_bonferroni_megavul"][UM]["raw_p"]; raw[n, t] = {"escape_reduction_at10": o["mv_at10_esc_boot"], "escape_reduction_at20": o["mv_at20_esc_boot"], "delta_auroc": o["mv_auroc_boot"]}.get(t, 1.0)
adj, prev = {}, 0.0
for i, (k, p) in enumerate(sorted(raw.items(), key=lambda z: z[1])): prev = max(prev, min(1.0, (len(raw) - i) * p)); adj[k] = prev
(V6 / "holm.json").write_text(json.dumps({f"{n}|{t}": dict(raw=raw[n, t], holm=adj[n, t]) for n, t in raw}, indent=2))
surv = [k for k in adj if adj[k] < .05]; assert sorted(surv) == sorted([(B, "delta_auroc"), (UM, "delta_auroc")]), surv
put("holm.auc.bowlen", adj[B, "delta_auroc"], "{:.3f}"); put("holm.auc.uxmlp", adj[UM, "delta_auroc"], "{:.3f}"); put("holm.n", len(raw), "{:d}")
nxt = min((k for k in adj if k not in surv), key=lambda k: adj[k]); put("holm.next", adj[nxt], "{:.3f}"); put("holm.k20.bowlen", adj[B, "escape_reduction_at20"], "{:.3f}")
def eq(n, t):
    r = {x["target_autopass_pct"]: x for x in R[n]["megavul_le120"]["equal_autopass"]}[t]; return r["k_all_model"], r["k_all_len"], r["n_all"]
kl = [eq(B, t)[1] for t in (10, 20)]
cell = lambda n, t: "not rerun" if n == UM and "CommitHB" in t else f"{pv(raw[n, t])} / " + (b(pv(adj[n, t])) if adj[n, t] < .05 else f"{adj[n, t]:.2f}")
table("holm", "lccccccc", "& \\multicolumn{2}{c}{Vuln. passed at} & \\multicolumn{5}{c}{Raw $p$ / Holm $p$ against length only} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-8}\nScorer & 10\\% & 20\\% & " + " & ".join(x for _, x in tests) + " \\\\",
      [[("Length only", str(kl[0]), str(kl[1]), *[""] * 5)] + [(dag(n), str(eq(n, 10)[0]), str(eq(n, 20)[0]), *(cell(n, t) for t, _ in tests)) for n in FAM]], size=r"\scriptsize", sep="2.2pt")
num["k10.len"], num["k20.len"] = map(str, kl)
for n in FAM: put(f"k20.{KEY[n]}", eq(n, 20)[0], "{:d}")

# ---------------------------------------------------------------- Track 2
T2 = {n: J("track2", n) for n in (L, B, C, V, X)}; q = lambda n, r: T2[n]["rules"][r]
for n in T2: put(f"t2.pass.{KEY[n]}", q(n, "commit_hb")["mean_pass"], "{:.1f}")
num["t2.passlo"], num["t2.passhi"] = rng([q(n, "commit_hb")["mean_pass"] for n in T2])
num["t2.t1lo"], num["t2.t1hi"] = rng([q(n, "commit_hb")["mean_commit_esc"][0] for n in T2], "{:.2f}"); num["t2.t2lo"], num["t2.t2hi"] = rng([q(n, "commit_hb")["mean_commit_esc"][1] for n in T2], "{:.2f}")
for r, t in (("commit_hb", "cc"), ("sahin_mert", "sm")):
    for s, k in ((1, "blocks_commit_t1_over5"), (2, "blocks_commit_t2_over5")): num[f"t2.{t}.b{s}lo"], num[f"t2.{t}.b{s}hi"] = rng([q(n, r)[k] for n in T2], "{:d}")
z = T2[L]; put("t2.benign", z["n_dated"] - z["n_dated_vulnerable"], "{:,d}"); put("t2.vuln", z["n_dated_vulnerable"], "{:,d}"); put("t2.undated", z["n_undated_dropped"], "{:,d}")

# ---------------------------------------------------------------- analytical transfer, from CB+VB+Len's uncertified block point
u = R[X]["pv_gates"]["VD_S_FPR05"]; tpr, fpr = 100 - u["esc_all_pct"], u["fpr_block_pct"]; put("an.tpr", tpr); put("an.fpr", fpr, "{:.3f}")
prec = lambda pi: 100 * pi * tpr / (pi * tpr + (1 - pi) * fpr); rl, rb = R[L]["icc"]["0.005"], R[B]["icc"]["0.005"]
def bb(m, r):
    p = fpr / 100
    if r == 0: return 100 * (1 - (1 - p) ** m)
    a, c = p * (1 - r) / r, (1 - p) * (1 - r) / r; return 100 * (1 - math.exp(math.lgamma(m + c) + math.lgamma(a + c) - math.lgamma(c) - math.lgamma(m + a + c)))
pis, ms = (.0221, .01, .005, .001, .0005), (5, 10, 37, 51)
table("analytic", "cc@{\\hspace{2em}}ccccc", f"Prevalence & Precision & Benign functions & $\\rho=0$ & $\\rho=0.05$ & $\\rho={rl:.3f}$ & $\\rho={rb:.3f}$ \\\\",
      [[(f"{100 * p:.2f}\\%", f"{prec(p):.2f}\\%", *((str(ms[i]), *(f"{bb(ms[i], r):.1f}\\%" for r in (0, .05, rl, rb))) if i < 4 else [""] * 5)) for i, p in enumerate(pis)]])
put("an.p221", prec(.0221), "{:.1f}"); put("an.p005", prec(.0005)); put("an.oneper", 100 / prec(.0005), "{:.0f}")
for k, r in (("iid", 0), ("r05", .05), ("rlen", rl), ("rbow", rb)): put(f"an.c37.{k}", bb(37, r), "{:.1f}")

# ---------------------------------------------------------------- appendix: joint bootstrap
BP_ = {("pv", n): J("boot", f"pv_{n}") for n in (B, C, V, X)} | {("mv", n): BT[n] for n in (B, C, V, X)}
jo = lambda c, n: OLD["joint_bootstrap_vs_len"][n]["primevul" if c == "pv" else "megavul_le120"]
def bt(c, n, k, d):
    if n in OLDM and "CommitHB" in k: return "not rerun"
    r = jo(c, n)[k] if n in OLDM else BP_[c, n][k]; return f"{sg(r['observed'], d)} [{r['ci95'][0]:+.{d}f}, {r['ci95'][1]:+.{d}f}] ({pv(r['p_two_sided'])})"
rowsets = (("pv", "PrimeVul", (B, C, V, X, FL, UM, FM)), ("mv", "MegaVul, at most 120 lines", (B, C, V, X, UM)))
table("boota", "lcc", "Scorer against length only & AUROC & Commit-HB pass (points) \\\\", [hd(t, 3) + [(dag(n), bt(c, n, "delta_auroc", 3), bt(c, n, "delta_pass_CommitHB_joint", 1)) for n in s] for c, t, s in rowsets])
table("bootb", "lcc", "Scorer against length only & Commit-HB pass, guard 184 (points) & Func-CP pass, guard 184 (points) \\\\", [hd(t, 3) + [(dag(n), bt(c, n, "delta_pass_CommitHB_Guard184_joint", 1), bt(c, n, "delta_pass_FuncCP_Guard184_joint", 1)) for n in s] for c, t, s in rowsets])
sdr = [BP_["pv", n][k]["sd"] for n in (B, C, V, X) for k in ("delta_pass_CommitHB_joint", "delta_pass_CommitHB_Guard184_joint")]; num["boot.pv.sdlo"], num["boot.pv.sdhi"] = rng(sdr)
put("boot.pv.minp", min(BP_["pv", n][k]["p_two_sided"] for n in (B, C, V, X) for k in ("delta_pass_CommitHB_joint", "delta_pass_CommitHB_Guard184_joint")), "{:.3f}")

# ---------------------------------------------------------------- facts about the data
va, te = (pd.read_parquet(ROOT / f"data/cache/pv_{s}.parquet", columns=["tier", "chars", "y", "cid"]) for s in ("valid", "test"))
s = va[(va.chars < 184) & (va.y == 1)]; put("short.valid", len(s), "{:d}"); put("short.t1", int((s.tier == 1).sum()), "{:d}"); put("short.t2", int((s.tier == 2).sum()), "{:d}"); put("short.test", int(((te.chars < 184) & (te.y == 1)).sum()), "{:d}")
put("vpc.pv", va.y.sum() / va[va.y == 1].cid.nunique()); mb = json.loads((ROOT / "results/megavul_build_counts.json").read_text()); put("vpc.mv", mb["valid"]["vulnerable_per_commit"])
E1 = json.loads((ROOT / "results/embedding_path_check.json").read_text()); put("emb.clang", E1["vulberta_megavul_path_vs_stored_primevul"]["cosine_median"]); put("emb.plain", E1["vulberta_without_clang_vs_stored_primevul"]["cosine_median"], "{:.5f}")
assert all(c["ok"] for n in NEW for c in R[n]["cutoff_check"].values()), "bound must hold below every cutoff and break at it"

# ---------------------------------------------------------------- data table and data facts
H = json.loads((V6 / "hygiene.json").read_text()); A4 = json.loads((ROOT / "results/v4_all_results.json").read_text()); M0 = A4["megavul_original_audit"]; hv, ht = H["valid"], H["test"]; mv_, mt_ = mb["valid"], mb["test"]; I = lambda v: f"{v:,d}"
table("data", "lcccc", "& \\multicolumn{2}{c}{PrimeVul} & \\multicolumn{2}{c}{MegaVul, at most 120 lines} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\n& Valid & Test & Valid & Test \\\\", [
    [("Rows in the official split", I(hv["raw"]), I(ht["raw"]), "n/a", "n/a"), ("Rows removed (leaked commits)", I(hv["leaked"]), I(ht["leaked"]), "n/a", "n/a"), ("Rows used", *(I(x["rows"]) for x in (hv, ht, mv_, mt_)))],
    [("Vulnerable functions", *(I(x) for x in (hv["vuln"], ht["vuln"], mv_["vulnerable"], mt_["vulnerable"]))), ("\\quad Tier 1 / Tier 2", *(f"{I(x)} / {I(y)}" for x, y in ((hv["t1"], hv["t2"]), (ht["t1"], ht["t2"]), (mv_["tier1"], mv_["tier2"]), (mt_["tier1"], mt_["tier2"])))), ("Commits with a Tier 1 / Tier 2 vulnerability", *(f"{I(x)} / {I(y)}" for x, y in ((hv["t1_commits"], hv["t2_commits"]), (ht["t1_commits"], ht["t2_commits"]), (mv_["tier1_commits"], mv_["tier2_commits"]), (mt_["tier1_commits"], mt_["tier2_commits"])))),
     ("Vulnerable functions per vulnerable commit", f"{hv['vuln'] / hv['vuln_commits']:.2f}", f"{ht['vuln'] / ht['vuln_commits']:.2f}", f"{mv_['vulnerable_per_commit']:.2f}", f"{mt_['vulnerable_per_commit']:.2f}")],
    [("Commits with a benign function", *(I(x) for x in (hv["benign_commits"], ht["benign_commits"], mv_["benign_commits"], mt_["benign_commits"]))), ("Lowest reachable commit bound", *(f"{x:.3f}\\%" for x in (hv["floor"], ht["floor"], H["mv_valid_floor"], H["mv_test_floor"]))), ("Vulnerable functions with a CVE from 2022 on", f"{hv['vuln_2022_pct']:.1f}\\%", f"{ht['vuln_2022_pct']:.1f}\\%", "n/a", "n/a")]], sep="5pt")
for k, v in dict(raw_total=H["raw_total"], lc=H["leaked_commits"], lr=H["leaked_rows"], lv=H["leaked_vulnerable"], lx=H["leaked_cross_project"], train=H["train"]["rows"], valid=hv["rows"], test=ht["rows"], testv=ht["vuln"], validv=hv["vuln"], c0=hv["benign_commits"], bmax=hv["benign_max"], p20=int(H["train"]["p20_chars"]), need86=H["need_positives"], need875=H["need_benign_commits"], ponly=H["valid_commits"]["benign_only"], mvraw=mb["raw"], mvb=mb["cpp_benign"], mvv=mb["cpp_vulnerable"], mvdup=mb["dup_primevul"], mvdupin=mb["dup_within"], mvover=mb["over120_vulnerable"], mvrows=mv_["rows"] + mt_["rows"], mvtest=mt_["rows"], mvtestv=mt_["vulnerable"], mvvalidv=mv_["vulnerable"], mvc0=mv_["benign_commits"], mvb120=M0["raw_benign_gt120_lines"], mvv120=M0["raw_vuln_gt120_lines"], mvn860=M0["unfiltered_length_test_block_n"], mvbmax=M0["raw_benign_max_lines"], mvvmax=M0["raw_vuln_max_lines"]).items(): put("d." + k, v, "{:,d}")
put("d.bmean", hv["benign_mean"], "{:.1f}"); put("d.bmed", hv["benign_median"], "{:.0f}"); put("d.floor", hv["floor"], "{:.3f}"); put("d.mvfloor", H["mv_valid_floor"], "{:.3f}"); put("d.artprec", M0["unfiltered_length_test_block_prec_pct"]); put("d.y22v", hv["vuln_2022_pct"], "{:.1f}"); put("d.y22t", ht["vuln_2022_pct"], "{:.1f}")
assert M0["unfiltered_length_ltt_commit_certified"] and H["train"]["p20_chars"] == 184
table("cap", "lccc", "Class & Functions & Longest (lines) & Above 120 lines \\\\", [[("Benign", I(mb["cpp_benign"]), I(M0["raw_benign_max_lines"]), I(M0["raw_benign_gt120_lines"])), ("Vulnerable", I(mb["cpp_vulnerable"]), I(M0["raw_vuln_max_lines"]), I(M0["raw_vuln_gt120_lines"]))],
      [(f"\\multicolumn{{4}}{{l}}{{Block rule on length alone: {M0['unfiltered_length_test_block_n']} functions blocked, {M0['unfiltered_length_test_block_prec_pct']}\\% of them vulnerable}}",)]])
table("lines", "lcccc", "& \\multicolumn{2}{c}{PrimeVul} & \\multicolumn{2}{c}{MegaVul} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\nScorer & Lines (\\%) & Times length only & Lines (\\%) & Times length only \\\\", [[(NAME[n], f"{lr('pv', n):.2f}", f"{lr('pv', n) / lr('pv', L):.1f}", f"{lr('mv', n):.2f}", f"{lr('mv', n) / lr('mv', L):.1f}") for n in (L, BP, B, C, V, X)]])
sel = A4["train_only_model_selection"][0]; put("sel.auc", sel["train_sel_auroc"], "{:.4f}"); put("sel.lm", sel["train_sel_lm_auroc"], "{:.4f}"); put("d.base", 100 * ht["raw_vuln"] / ht["raw"])
pf = BL["Perfect"]; put("perf.pv.block", pf["pv"]["0.02"]["test_block_pct"], "{:.1f}"); put("perf.pv.prec", 100 * pf["pv"]["0.02"]["test_precision"], "{:.0f}"); put("perf.mv.block", pf["mv"]["0.005"]["test_block_pct"], "{:.1f}"); put("perf.mv.prec", 100 * pf["mv"]["0.005"]["test_precision"], "{:.0f}")
assert not pf["pv"]["0.005"]["certified"] and pf["pv"]["0.02"]["certified"] and pf["mv"]["0.005"]["certified"] and pf["mv"]["0.02"]["certified"]
pp = [R[n]["pv_gates"][CC][k] for n in NEW for k in ("commit_esc_t1_pct", "commit_esc_t2_pct")]; assert max(pp) < 5; put("pv.cc.escmax", max(pp))
num["pairneu.lo"], num["pairneu.hi"] = rng([R[n]["paired"]["paired_win_pct"] for n in (C, V, X, *OLDM)])
num["bdlm.pv.lo"], num["bdlm.pv.hi"] = rng([BD["pv", n]["lm_auroc"]["observed"] for n in (C, V, X)], "{:.3f}")
for c in ("pv", "mv"):
    d = [BD[c, n]["auroc"]["observed"] for n in (C, V, X) if (c, n) in BD]; num[f"bdau.{c}.lo"], num[f"bdau.{c}.hi"] = rng(d, "{:.3f}")
assert len(BD) == 8
low = lambda c, n, m: BD[c, n][m]["ci95"][0]
ms_ = ("auroc", "auprc", "lm_auroc")
assert all(low("pv", n, m) > 0 for n in (L, C, V, X) for m in ms_) and all(low("mv", n, m) > 0 for n in (L, C) for m in ms_), "claim: BoW+Len ahead on PrimeVul, and of length and CodeBERT on MegaVul"
assert all(low("mv", n, "auprc") > 0 and low("mv", n, "auroc") < 0 < BD["mv", n]["auroc"]["observed"] and low("mv", n, "lm_auroc") < 0 < BD["mv", n]["lm_auroc"]["observed"] for n in (V, X)), "claim: against VulBERTa and CB+VB on MegaVul, ahead only on AUPRC"
W_ = {n: W[n]["lm_auroc"] for n in W if n != P}
assert [n for n in W_ if W_[n]["ci_projects"][0] > .5 and W_[n]["ci_commits"][0] > .5] == [BP, B], "claim: only BoW and BoW+Len stay above 0.5 under both intervals"
assert all(BP_["pv", n][k]["p_two_sided"] > .05 for n in (B, C, V, X) for k in BP_["pv", n] if k.startswith("delta_pass")), "claim: no PrimeVul pass-rate difference is significant"
assert max(SP["mv", n][fw][2] - SP["mv", n][fc][2] for n in (L, B, V, UM)) < min(SP["mv", n][fw][2] - SP["mv", n][fc][2] for n in (C, X)), "claim: the largest gaps belong to CodeBERT+Len and CB+VB+Len"
assert BL[P]["pv"]["max_commit_precision"] > .8 and all(BL[n][c]["max_commit_precision"] < .8 for n in BL if n not in (P, "Perfect") for c in ("pv", "mv") if c in BL[n]), "claim: only the project prior has a precision above 80%"

(GEN / "numbers.tex").write_text("% written by src/make_paper_assets.py, do not edit\n" + "\n".join(r"\expandafter\def\csname val@%s\endcsname{%s}" % (k, v) for k, v in sorted(num.items())) + "\n", encoding="utf-8")
(V6 / "paper_numbers.json").write_text(json.dumps(num, indent=1, sort_keys=True))
if __name__ == "__main__":
    print(len(num), "numbers,", len(list(GEN.glob("tab_*.tex"))), "tables | bowdiff pairs", len(BD)); print(json.dumps(num, sort_keys=True))
