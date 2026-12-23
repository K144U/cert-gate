"""Test every comparison that the journal text makes against the result files -> paper/sqj/claims-audit.md

python src/check_sqj.py   (after src/build_sqj.sh; exits with 1 if a claim fails)
"""
import json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src")); sys.stdout.reconfigure(encoding="utf-8")
import make_paper_assets as A
from make_paper_assets import B, BD, BL, BP, C, CC, CG, ENC, FAM, FC, FL, FM, L, LIN, M9, M10, NNS, P, R, U, UM, V, X, Z, adj, raw

S = ROOT / "paper/sqj"; tex = (S / "certgate_sqj.tex").read_text(encoding="utf-8"); flat = (S / "submission/certgate_sqj.tex").read_text(encoding="utf-8")
q = lambda n: json.loads((ROOT / f"results/v6/{n}.json").read_text()); RE = M10; M5 = M9; out = []


def ck(where, claim, ok, src): out.append((where, claim, bool(ok), src))


sim = {k: q(f"sim__{k}")["0.02"] for k in ("uniform", "real05", *M5)}; W = {n: q(f"within__{n}")["lm_auroc"] for n in RE}; sh = q("sqj_shift"); siz = q("sqj_sizes"); dr = q("sqj_drift"); au = lambda n, c="pv": R[n]["test_auroc"] if c == "pv" else R[n]["megavul_le120"]["test_auroc"]
sp = lambda c, n: A.SP[c, n]; any_ = lambda c, n, k: sp(c, n)[k][2]
ck("Abstract, RQ1", "Commit-HB never fails in the simulation; Func-CP fails far more often than 1.25%", all(v["commit_hb_failure_pct"] == 0 and v["func_cp_failure_pct"] > 1.25 for v in sim.values()), "results/v6/sim__*.json, Table B1")
ck("RQ1", "Commit-HB could have failed at the simulated rate (its floor is below 2%)", all(v["commit_hb_can_fail"] for v in sim.values()), "results/v6/sim__*.json")
ck("RQ1", "Per commit, Commit-HB is over 5% in fewer than 2.5% of the splits", all(any_(c, n, "CommitHB_commit_esc_overshoot_t1_t2_any") < 2.5 for c in ("pv", "mv") for n in M5), "results/v6/splits__*.json, Table B2")
ck("RQ1", "On PrimeVul the share of all vulnerabilities stays on target for Commit-HB", all(any_("pv", n, "CommitHB_func_esc_overshoot_t1_t2_any") < 2.5 for n in M5), "Table B2")
ck("RQ1", "On MegaVul, Commit-HB is over 5% of all vulnerabilities more often than Func-CP for every scorer", all(any_("mv", n, "CommitHB_func_esc_overshoot_t1_t2_any") > any_("mv", n, "FuncCP_func_esc_overshoot_t1_t2_any") for n in M5), "Table B2")
gap = {n: any_("mv", n, "CommitHB_func_esc_overshoot_t1_t2_any") - any_("mv", n, "FuncCP_func_esc_overshoot_t1_t2_any") for n in M5}
ck("RQ1", "The gap is largest for CB+VB+Len, the 3-backbone linear model and CodeBERT+Len, in this order", sorted(gap, key=gap.get, reverse=True)[:3] == [X, FL, C], "Table B2")
cap = q("sqj_caps")
ck("RQ2", "No released benign function is above 120 lines; 4,207 vulnerable ones are; the longest vulnerable one has 836", [cap[a][k] for a in ("benign", "vulnerable") for k in ("n", "max", "over120")] == [335898, 120, 0, 17975, 836, 4207] and all(z in flat for z in ("335,898", "17,975", "4,207", "836")), "results/v6/hygiene.json and sqj_caps.json (recounted from the raw file), Table B3; filter thresholds read in MegaVul's source, extract_commit_diff_filter.py")
ck("RQ3", "The perfect detector is certified on PrimeVul at 2% only and on MegaVul at both limits", BL["Perfect"]["pv"]["0.02"]["certified"] and not BL["Perfect"]["pv"]["0.005"]["certified"] and all(BL["Perfect"]["mv"][a]["certified"] for a in ("0.005", "0.02")), "results/v6/block__Perfect.json, Table B4")
tr = [n for n in BL if n != "Perfect"]
ck("RQ3", "No trained scorer is certified in any setting", not any(BL[n][c][a]["certified"] for n in tr for c in ("pv", "mv") if BL[n].get(c) for a in ("0.005", "0.02")), "results/v6/block__*.json, Table B4")
ck("RQ3", "Only the project prior has a best precision above 80%", [n for n in tr for c in ("pv", "mv") if BL[n].get(c) and BL[n][c]["max_commit_precision"] > .8] == [P], "Table B4")
ck("RQ3", "The false-block bound can be met at 2% on PrimeVul and at both limits on MegaVul", all(BL[n]["pv"]["0.02"]["fpr_test_passed"] for n in tr) and all(BL[n]["mv"][a]["fpr_test_passed"] for n in tr if BL[n].get("mv") for a in ("0.005", "0.02")), "results/v6/block__*.json")
ck("RQ4", "None of the five linear encoder models reaches BoW+Len's AUROC on either dataset", len(LIN) == 5 and all(au(n, c) < au(B, c) for n in LIN for c in ("pv", "mv")), "Table 4")
M3 = ("auroc", "auprc", "lm_auroc"); ahead = lambda c, n, m: BD[c, n][m]["ci95"][0] > 0; behind = lambda c, n, m: BD[c, n][m]["ci95"][1] < 0
ck("Abstract, RQ4", "PrimeVul: BoW+Len is ahead of length only and all linear encoder models on all three measures", all(ahead("pv", n, m) for n in (L, *LIN) for m in M3), "results/v6/bowdiff__pv_*.json, Table B6")
ck("RQ4", "MegaVul: ahead of length only, CodeBERT+Len and UniXcoder+Len on all three; of the other linear models on AUPRC only", all(ahead("mv", n, m) for n in (L, C, U) for m in M3) and all([m for m in M3 if ahead("mv", n, m)] == ["auprc"] for n in (V, X, FL)), "results/v6/bowdiff__mv_*.json, Table B6")
ck("Abstract, RQ4, Conclusion", "No encoder model, linear or neural, beats BoW+Len on any measure on either dataset", not any(behind(c, n, m) for c in ("pv", "mv") for n in ENC for m in M3), "Table B6")
ck("RQ4", "BoW+Len beats the neural networks only once: the 3-backbone MLP on AUPRC on PrimeVul", [(c, n, m) for c in ("pv", "mv") for n in NNS for m in M3 if ahead(c, n, m)] == [("pv", FM, "auprc")], "Table B6")
both = [n for n in RE if W[n]["ci_commits"][0] > .5 and W[n]["ci_projects"][0] > .5]
ck("RQ4", "Within projects, five scorers stay above 0.5 under both intervals: BoW, BoW+Len, 3-backbone linear and the two neural networks", both == [BP, B, FL, UM, FM], "results/v6/within__*.json, Table B7")
ck("RQ4", "The project intervals of CodeBERT, VulBERTa, CB+VB and UniXcoder (linear) include 0.5", all(W[n]["ci_projects"][0] < .5 < W[n]["ci_projects"][1] for n in (C, V, X, U)), "Table B7")
ck("RQ4", "All scorers rank the vulnerable version first in fewer than half of the pairs", all(R[n]["paired"]["paired_win_pct"] < 50 for n in RE), "Table 4")
rs = {e: q(f"residual__{e}") for e in ("codebert", "vulberta", "unixcoder1024")}
ck("RQ4", "After the length trend is removed, none of the three encoders differs from 50%", all(z["p_two_sided_vs_50pct"] > .05 for z in rs.values()), "results/v6/residual__*.json")
ck("RQ4", "Four of 40 tests survive: AUROC of BoW+Len and both neural networks, and misses at 20% of the UniXcoder MLP", len(raw) == 40 and {k for k in adj if adj[k] < .05} == {(B, "delta_auroc"), (UM, "delta_auroc"), (FM, "delta_auroc"), (UM, "escape_reduction_at20")}, "results/v6/holm.json, Table B8")
ck("RQ5", "All scorers stay below 5% escape per commit in both tiers on PrimeVul", all(max(R[n]["pv_gates"][CC][k] for k in ("commit_esc_t1_pct", "commit_esc_t2_pct")) < 5 for n in (*RE, P)), "Table 5")
ck("RQ5", "Only CB+VB+Len passes at least twice the lines of length only on both datasets", all(A.ratio[c, X] >= 2 for c in ("pv", "mv")) and all(min(A.ratio["pv", n], A.ratio["mv", n]) < 2 for n in (BP, *FAM) if n != X), "Table B9")
ck("RQ5", "On PrimeVul only the two UniXcoder models save fewer lines than length only; on MegaVul none does", [n for n in (BP, *FAM) if A.ratio["pv", n] < 1] == [U, UM] and all(A.ratio["mv", n] > 1 for n in (BP, *FAM)), "Table B9")
ck("RQ5", "With the guard, the 3-backbone MLP passes the most functions", max(RE, key=lambda n: R[n]["pv_gates"][CG]["auto_pass_pct"]) == FM, "Table 5")
ck("RQ5", "The project prior misses more vulnerabilities than any other scorer", all(R[P]["pv_gates"][CC]["k_all_esc"] > R[n]["pv_gates"][CC]["k_all_esc"] for n in RE), "Table 5")
bt = {(c, n): q(f"boot__{c}_{n}") for c in ("pv", "mv") for n in FAM}; D = ("delta_pass_CommitHB_joint", "delta_pass_CommitHB_Guard184_joint")
ck("RQ5", "No Commit-HB pass-rate difference on PrimeVul has p < 0.05", all(bt["pv", n][d]["p_two_sided"] >= .05 for n in FAM for d in D), "Tables B11 and B12")
ck("RQ5", "On MegaVul six guard differences have p < 0.05 before and none after the correction", sum(bt["mv", n][d]["p_two_sided"] < .05 for n in FAM for d in D) == 6 and all(adj[n, d] >= .05 for n in FAM for d in D), "Tables B8 and B12")
T = lambda n: R[n]["megavul_le120"]["gates_target_recal"]; mx = lambda z: max(z["esc_t1_pct"], z["esc_t2_pct"])
code = RE[1:]; over = [n for n in code if mx(Z[n]) > 5]; more = [n for n in code if Z[n]["auto_pass_pct"] > T(n)[CC]["auto_pass_pct"]]
ck("Abstract, RQ6", "Moved cutoff: over 5% of all vulnerabilities in a tier for seven of nine code scorers, all but the two UniXcoder models", len(code) == 9 and [n for n in code if n not in over] == [U, UM], "Table B14")
ck("RQ6", "Five of the seven are already over 5% with their own cutoff; moving it raises the share for six", sum(mx(T(n)[CC]) > 5 for n in over) == 5 and sum(mx(Z[n]) > mx(T(n)[CC]) for n in over) == 6, "Tables B13 and B14")
ck("RQ6", "The same six pass more functions with the moved cutoff", more == [n for n in over if mx(Z[n]) > mx(T(n)[CC])] and len(more) == 6, "Table B14")
ck("RQ6", "The two UniXcoder models pass fewer functions and stay within 5% in both tiers", all(Z[n]["auto_pass_pct"] < T(n)[CC]["auto_pass_pct"] and mx(Z[n]) < 5 for n in (U, UM)), "Table B14")
ck("RQ6", "Moved cutoff: per-commit Tier 2 escape over 5% for BoW+Len and CB+VB+Len only", [n for n in RE if Z[n]["commit_esc_t2_pct"] > 5] == [B, X], "Table B14")
tri = [n for n in code if sh[n]["megavul"]["vuln_below_pct"] > 3 * sh[n]["primevul"]["vuln_below_pct"]]
ck("RQ6, Conclusion", "The share of vulnerable functions below the moved cutoff more than triples for eight of nine code scorers", len(tri) == 8, "results/v6/sqj_shift.json, Table 6")
ck("RQ6", "The UniXcoder cutoffs are the strictest on PrimeVul (smallest benign share below)", sorted(code, key=lambda n: sh[n]["primevul"]["benign_below_pct"])[:2] == [U, UM], "Table 6")
ck("RQ6", "Escape per commit stays within 5% on MegaVul with its own cutoff", all(max(T(n)[CC][k] for k in ("commit_esc_t1_pct", "commit_esc_t2_pct")) < 5 for n in RE), "Table B13")
ck("RQ6", "MegaVul's vulnerable functions are shorter (median)", sh[L]["megavul"]["vuln_median"] < sh[L]["primevul"]["vuln_median"], "results/v6/sqj_shift.json")
ck("RQ6", "In the last time block Tier 2 escape is over 5% for all nine scorers", "dr.last.lo" in tex and float(re.search(r"dr\.last\.lo\\endcsname\{([\d.]+)", (A.GEN / "numbers_sqj.tex").read_text())[1]) > 5, "results/v6/sqj_drift.json, Figure 15")
before = Path(sys.argv[1]).read_text(encoding="utf-8") if len(sys.argv) > 1 else None

cite = [("Introduction", "Heartbleed: 24% to 55% of popular HTTPS sites; attacker-supplied length was trusted", "Durumeric et al. (2014), read"), ("Introduction", "90% accept up to 5% false warnings; 24% accept up to 20%", "Christakis and Bird (2016), read"), ("Introduction, Abstract", "88.8% to 91.5% of vulnerable functions missed at a 0.5% false-positive rate", "Ding et al. (2025), VD-S table, read"),
        ("Related work", "20% to 71% of vulnerable labels wrong", "Croft et al. (2023), read"), ("Related work", "At least three pitfalls in each of 30 papers", "Arp et al. (2022), read"), ("Related work, 5.3", "Nine pitfalls, 72 papers; 64.9% of PrimeVul's vulnerable functions exceed 512 tokens", "Evertz et al. (2026), checked in the earlier reference pass"), ("Threats", "PrimeVul label accuracy 86% to 92%", "Ding et al. (2025), read")]
md = ["# Claims audit: certgate_sqj.tex", "", "Written by `src/check_sqj.py`. Each comparison in the text is tested against the result files.", "", "## Claims from our own results", "", "| Where | Claim | Result | Backing |", "|---|---|---|---|"] + [f"| {w} | {c} | {'PASS' if o else '**FAIL**'} | {s} |" for w, c, o, s in out]
md += ["", "## Claims from cited sources", "", "| Where | Claim | Source |", "|---|---|---|"] + [f"| {a} | {b} | {c} |" for a, b, c in cite]
md += ["", "## Claims that no result file can back", "", "- Guarantee (Proposition 1): proof in Section 4.5; the bounds themselves are from Bates et al. (2021) and Angelopoulos et al. (2025).", "- Projected cost of blocking (Figure 9): computed from Equations 9 and 10. The text calls it a calculation.", "- Discussion of which bound to use and of stronger models: judgment, worded as such."]
body = re.sub(r"(?m)(?<!\\)%.*$", "", tex[tex.index("\\abstract"):tex.index("\\begin{appendices}")]); body = re.sub(r"\\(val|ref|label|citep?t?|input|gentable|includegraphics|url|texttt)\{[^}]*\}|\{[\d.]+\\textwidth\}|p\{[^}]*\}", " ", body)
hand = sorted(set(re.findall(r"(?<![\w.,\\])\d+(?:\.\d+)", body)), key=float); md += ["", "## Decimal numbers typed by hand", "", "These are settings or cited values: " + ", ".join(hand) + "."]
if before is not None:
    ks = lambda t: sorted(re.findall(r"\\val\{([^}]+)\}", t)); cs = lambda t: sorted(k.strip() for m in re.findall(r"\\cite[pt]?\{([^}]+)\}", t) for k in m.split(",")); eq = lambda t: re.findall(r"\\begin\{equation\}.*?\\end\{equation\}", t, re.S)
    d = lambda a, b: (sorted(set(a) - set(b)), sorted(set(b) - set(a))); print("value keys only before / only after:", d(ks(before), ks(tex))); print("citations only before / only after:", d(cs(before), cs(tex))); print("equations unchanged:", eq(before) == eq(tex)); nm = lambda t: sorted(set(re.findall(r"\d[\d,.]*\d|\d", re.sub(r"\\val\{[^}]*\}", "", t)))); print("typed numbers only before / only after:", d(nm(before), nm(tex)))
(S / "claims-audit.md").write_text("\n".join(md) + "\n", encoding="utf-8"); bad = [c for _, c, o, _ in out if not o]
print(f"{len(out) - len(bad)} of {len(out)} claims pass", *("FAILED: " + c for c in bad), "typed decimals: " + ", ".join(hand), sep="\n"); sys.exit(bool(bad))
