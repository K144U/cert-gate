"""Test every comparison that the journal text makes against the result files -> paper/sqj/claims-audit.md

python src/check_sqj.py   (after src/build_sqj.sh; exits with 1 if a claim fails)
"""
import json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src")); sys.stdout.reconfigure(encoding="utf-8")
import make_paper_assets as A
from make_paper_assets import B, BD, BL, BP, C, CC, CG, FC, FM, L, P, R, U, UM, V, X, Z, adj, raw

S = ROOT / "paper/sqj"; tex = (S / "certgate_sqj.tex").read_text(encoding="utf-8"); flat = (S / "submission/certgate_sqj.tex").read_text(encoding="utf-8")
q = lambda n: json.loads((ROOT / f"results/v6/{n}.json").read_text()); RE = (L, BP, B, C, V, X); ENC = (C, V, X); M5 = (L, B, C, V, X); out = []


def ck(where, claim, ok, src): out.append((where, claim, bool(ok), src))


sim = {k: q(f"sim__{k}")["0.02"] for k in ("uniform", "real05", *M5)}; W = {n: q(f"within__{n}")["lm_auroc"] for n in RE}; sh = q("sqj_shift"); siz = q("sqj_sizes"); dr = q("sqj_drift"); au = lambda n, c="pv": R[n]["test_auroc"] if c == "pv" else R[n]["megavul_le120"]["test_auroc"]
sp = lambda c, n: A.SP[c, n]; any_ = lambda c, n, k: sp(c, n)[k][2]
ck("Abstract, RQ1", "Commit-HB never fails in the simulation; Func-CP fails far more often than 1.25%", all(v["commit_hb_failure_pct"] == 0 and v["func_cp_failure_pct"] > 1.25 for v in sim.values()), "results/v6/sim__*.json, Table B1")
ck("RQ1", "Commit-HB could have failed at the simulated rate (its floor is below 2%)", all(v["commit_hb_can_fail"] for v in sim.values()), "results/v6/sim__*.json")
ck("RQ1", "Per commit, Commit-HB is over 5% in fewer than 2.5% of the splits", all(any_(c, n, "CommitHB_commit_esc_overshoot_t1_t2_any") < 2.5 for c in ("pv", "mv") for n in M5), "results/v6/splits__*.json, Table B2")
ck("RQ1", "On PrimeVul the share of all vulnerabilities stays on target for Commit-HB", all(any_("pv", n, "CommitHB_func_esc_overshoot_t1_t2_any") < 2.5 for n in M5), "Table B2")
ck("RQ1", "On MegaVul, Commit-HB is over 5% of all vulnerabilities more often than Func-CP for every scorer", all(any_("mv", n, "CommitHB_func_esc_overshoot_t1_t2_any") > any_("mv", n, "FuncCP_func_esc_overshoot_t1_t2_any") for n in M5), "Table B2 (UniXcoder MLP: lower bound 13.2 against 5.6)")
gap = {n: any_("mv", n, "CommitHB_func_esc_overshoot_t1_t2_any") - any_("mv", n, "FuncCP_func_esc_overshoot_t1_t2_any") for n in M5}
ck("RQ1", "The gap is largest for CodeBERT+Len and CB+VB+Len", set(sorted(gap, key=gap.get)[-2:]) == {C, X}, "Table B2")
cap = q("sqj_caps")
ck("RQ2", "No released benign function is above 120 lines; 4,207 vulnerable ones are; the longest vulnerable one has 836", [cap[a][k] for a in ("benign", "vulnerable") for k in ("n", "max", "over120")] == [335898, 120, 0, 17975, 836, 4207] and all(z in flat for z in ("335,898", "17,975", "4,207", "836")), "results/v6/hygiene.json and sqj_caps.json (recounted from the raw file), Table B3; filter thresholds read in MegaVul's source, extract_commit_diff_filter.py")
ck("RQ3", "The perfect detector is certified on PrimeVul at 2% only and on MegaVul at both limits", BL["Perfect"]["pv"]["0.02"]["certified"] and not BL["Perfect"]["pv"]["0.005"]["certified"] and all(BL["Perfect"]["mv"][a]["certified"] for a in ("0.005", "0.02")), "results/v6/block__Perfect.json, Table B4")
tr = [n for n in BL if n != "Perfect"]
ck("RQ3", "No trained scorer is certified in any setting", not any(BL[n][c][a]["certified"] for n in tr for c in ("pv", "mv") if BL[n].get(c) for a in ("0.005", "0.02")), "results/v6/block__*.json, Table B4")
ck("RQ3", "Only the project prior has a best precision above 80%", [n for n in tr for c in ("pv", "mv") if BL[n].get(c) and BL[n][c]["max_commit_precision"] > .8] == [P], "Table B4")
ck("RQ3", "The false-block bound can be met at 2% on PrimeVul and at both limits on MegaVul", all(BL[n]["pv"]["0.02"]["fpr_test_passed"] for n in tr) and all(BL[n]["mv"][a]["fpr_test_passed"] for n in tr if BL[n].get("mv") for a in ("0.005", "0.02")), "results/v6/block__*.json")
ck("RQ4", "No linear encoder model reaches BoW+Len's AUROC on either dataset", all(au(n) < au(B) for n in (*ENC, U, A.FL)) and all(au(n, "mv") < au(B, "mv") for n in (*ENC, U)), "Table 4")
ck("RQ4", "PrimeVul: BoW+Len is ahead on all three measures, all intervals above zero", all(BD["pv", n][m]["ci95"][0] > 0 for n in (L, *ENC) for m in ("auroc", "auprc", "lm_auroc")), "results/v6/bowdiff__pv_*.json, Table B6")
ck("RQ4", "MegaVul: ahead of length only and CodeBERT+Len on all three, of the other two on AUPRC only", all(BD["mv", n][m]["ci95"][0] > 0 for n in (L, C) for m in ("auroc", "auprc", "lm_auroc")) and all(BD["mv", n]["auprc"]["ci95"][0] > 0 and BD["mv", n]["auroc"]["ci95"][0] <= 0 and BD["mv", n]["lm_auroc"]["ci95"][0] <= 0 for n in (V, X)), "results/v6/bowdiff__mv_*.json, Table B6")
ck("RQ4", "Within projects, BoW and BoW+Len stay above 0.5 under both intervals", all(W[n][k][0] > .5 for n in (BP, B) for k in ("ci_commits", "ci_projects")), "results/v6/within__*.json, Table B7")
ck("RQ4", "The project intervals of the three encoder models include 0.5", all(W[n]["ci_projects"][0] < .5 < W[n]["ci_projects"][1] for n in ENC), "Table B7")
ck("RQ4", "Two of 25 tests survive the correction: AUROC of BoW+Len and of the UniXcoder MLP", len(raw) == 25 and {k for k in adj if adj[k] < .05} == {(B, "delta_auroc"), (UM, "delta_auroc")}, "results/v6/holm.json, Table B8")
ck("RQ5", "All scorers stay below 5% escape per commit in both tiers on PrimeVul", all(max(R[n]["pv_gates"][CC][k] for k in ("commit_esc_t1_pct", "commit_esc_t2_pct")) < 5 for n in (*RE, P)), "Table 5")
ck("RQ5", "Only CB+VB+Len passes at least twice the lines of length only on both datasets", all(A.ratio[c, X] >= 2 for c in ("pv", "mv")) and all(min(A.ratio["pv", n], A.ratio["mv", n]) < 2 for n in (BP, B, C, V)), "Table B9")
ck("RQ5", "The project prior misses more vulnerabilities than any other scorer", all(R[P]["pv_gates"][CC]["k_all_esc"] > R[n]["pv_gates"][CC]["k_all_esc"] for n in RE), "Table 5 (rows from the earlier run are lower bounds)")
bt = {(c, n): q(f"boot__{c}_{n}") for c in ("pv", "mv") for n in (B, C, V, X)}; D = ("delta_pass_CommitHB_joint", "delta_pass_CommitHB_Guard184_joint")
ck("RQ5", "No Commit-HB pass-rate difference on PrimeVul has p < 0.05", all(bt["pv", n][d]["p_two_sided"] >= .05 for n in (B, C, V, X) for d in D), "Tables B11 and B12")
ck("RQ5", "On MegaVul two guard differences have p < 0.05 before and none after the correction", sum(bt["mv", n][d]["p_two_sided"] < .05 for n in (B, C, V, X) for d in D) == 2 and all(adj[n, d] >= .05 for n in (B, C, V, X) for d in D), "Tables B8 and B12")
T = lambda n: R[n]["megavul_le120"]["gates_target_recal"]; mx = lambda z: max(z["esc_t1_pct"], z["esc_t2_pct"])
ck("RQ6", "With the moved cutoff length only passes less and all five code scorers pass more", Z[L]["auto_pass_pct"] < T(L)[CC]["auto_pass_pct"] and all(Z[n]["auto_pass_pct"] > T(n)[CC]["auto_pass_pct"] for n in RE[1:]), "Figure 13, Table B14")
ck("RQ6", "Moved cutoff: per-commit Tier 2 escape over 5% for BoW+Len and CB+VB+Len only", [n for n in RE if Z[n]["commit_esc_t2_pct"] > 5] == [B, X], "Table B14")
ck("RQ6", "Moved cutoff: over 5% of all vulnerabilities in a tier for all five code scorers", all(mx(Z[n]) > 5 for n in RE[1:]), "Table B14")
ck("RQ6, Conclusion", "The share of vulnerable functions below the moved cutoff more than triples for every code scorer", all(sh[n]["megavul"]["vuln_below_pct"] > 3 * sh[n]["primevul"]["vuln_below_pct"] for n in RE[1:]), "results/v6/sqj_shift.json, Table 6")
ck("RQ6", "MegaVul's vulnerable functions are shorter (median)", sh[L]["megavul"]["vuln_median"] < sh[L]["primevul"]["vuln_median"], "results/v6/sqj_shift.json")
ck("RQ6", "In the last time block Tier 2 escape is over 5% for all five scorers", "dr.last.lo" in tex and float(re.search(r"dr\.last\.lo\\endcsname\{([\d.]+)", (A.GEN / "numbers_sqj.tex").read_text())[1]) > 5, "results/v6/sqj_drift.json, Figure 15")
before = Path(sys.argv[1]).read_text(encoding="utf-8") if len(sys.argv) > 1 else None

cite = [("Introduction", "Heartbleed: 24% to 55% of popular HTTPS sites; attacker-supplied length was trusted", "Durumeric et al. (2014), read"), ("Introduction", "90% accept up to 5% false warnings; 24% accept up to 20%", "Christakis and Bird (2016), read"), ("Introduction, Abstract", "88.8% to 91.5% of vulnerable functions missed at a 0.5% false-positive rate", "Ding et al. (2025), VD-S table, read"),
        ("Related work", "20% to 71% of vulnerable labels wrong", "Croft et al. (2023), read"), ("Related work", "At least three pitfalls in each of 30 papers", "Arp et al. (2022), read"), ("Related work, 5.3", "Nine pitfalls, 72 papers; 64.9% of PrimeVul's vulnerable functions exceed 512 tokens", "Evertz et al. (2026), checked in the earlier reference pass"), ("Threats", "PrimeVul label accuracy 86% to 92%", "Ding et al. (2025), read")]
md = ["# Claims audit: certgate_sqj.tex", "", "Written by `src/check_sqj.py`. Each comparison in the text is tested against the result files.", "", "## Claims from our own results", "", "| Where | Claim | Result | Backing |", "|---|---|---|---|"] + [f"| {w} | {c} | {'PASS' if o else '**FAIL**'} | {s} |" for w, c, o, s in out]
md += ["", "## Claims from cited sources", "", "| Where | Claim | Source |", "|---|---|---|"] + [f"| {a} | {b} | {c} |" for a, b, c in cite]
md += ["", "## Claims that no result file can back", "", "- Guarantee (Proposition 1): proof in Section 4.5; the bounds themselves are from Bates et al. (2021) and Angelopoulos et al. (2025).", "- Projected cost of blocking (Figure 9): computed from Equations 9 and 10. The text calls it a calculation.", "- UniXcoder and 3-backbone rows: earlier run, not reproduced. The text marks them and gives Commit-HB values as lower bounds.", "- Discussion of which bound to use and of stronger models: judgment, worded as such."]
body = re.sub(r"(?m)(?<!\\)%.*$", "", tex[tex.index("\\abstract"):tex.index("\\begin{appendices}")]); body = re.sub(r"\\(val|ref|label|citep?t?|input|gentable|includegraphics|url|texttt)\{[^}]*\}|\{[\d.]+\\textwidth\}|p\{[^}]*\}", " ", body)
hand = sorted(set(re.findall(r"(?<![\w.,\\])\d+(?:\.\d+)", body)), key=float); md += ["", "## Decimal numbers typed by hand", "", "These are settings or cited values: " + ", ".join(hand) + "."]
if before is not None:
    ks = lambda t: sorted(re.findall(r"\\val\{([^}]+)\}", t)); cs = lambda t: sorted(k.strip() for m in re.findall(r"\\cite[pt]?\{([^}]+)\}", t) for k in m.split(",")); eq = lambda t: re.findall(r"\\begin\{equation\}.*?\\end\{equation\}", t, re.S)
    d = lambda a, b: (sorted(set(a) - set(b)), sorted(set(b) - set(a))); print("value keys only before / only after:", d(ks(before), ks(tex))); print("citations only before / only after:", d(cs(before), cs(tex))); print("equations unchanged:", eq(before) == eq(tex)); nm = lambda t: sorted(set(re.findall(r"\d[\d,.]*\d|\d", re.sub(r"\\val\{[^}]*\}", "", t)))); print("typed numbers only before / only after:", d(nm(before), nm(tex)))
(S / "claims-audit.md").write_text("\n".join(md) + "\n", encoding="utf-8"); bad = [c for _, c, o, _ in out if not o]
print(f"{len(out) - len(bad)} of {len(out)} claims pass", *("FAILED: " + c for c in bad), "typed decimals: " + ", ".join(hand), sep="\n"); sys.exit(bool(bad))
