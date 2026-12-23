"""Run the README's "Checks that must pass" against the result files and the built paper -> results/v6/checks.md

python src/check_paper.py   (after src/build_pdf.sh)
"""
import json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.stdout.reconfigure(encoding="utf-8")
import make_paper_assets as A
from make_paper_assets import CC, CG, FC, FG, L, P, C, V, X, R, NAME

FIRST = A.NEW[:7]  # the scorers that were refitted for the first correction
old = json.loads((ROOT / "results/v5_all_results.json").read_text())["models"]
out = []


def check(name, ok, detail): out.append((name, ok, detail))


g = lambda n, k: tuple(R[n]["pv_gates"][k][q] for q in ("auto_pass_pct", "loc_cleared_pct", "k_all_esc"))
want = {(L, FC): (20.04, 2.28, 7), (L, FG): (6.01, 1.13, 4), (P, FC): (11.87, 8.63, 19), (P, FG): (8.60, 8.48, 18)}
check("Func-CP has not moved (length only, project prior)", all(g(*k) == v for k, v in want.items()), "; ".join(f"{NAME[k[0]]} {g(*k)}" for k in want))
want = {(L, CC): (16.55, 1.73, 7), (L, CG): (4.86, .90, 2), (P, CC): (11.02, 8.17, 17), (P, CG): (7.83, 8.08, 17)}
q = R[L]["pv_gates"][CC]; cut = json.loads((ROOT / "results/v6/shift__LengthOnly.json").read_text())["cutoff"]
check("Four corrected Commit-HB rows, escapes and cutoff", all(g(*k) == v for k, v in want.items()) and (q["commit_esc_t1_pct"], q["commit_esc_t2_pct"], cut) == (.81, 1.78, 159), f"{[g(*k) for k in want]}; escapes {q['commit_esc_t1_pct']} / {q['commit_esc_t2_pct']}; cutoff length < {cut:.0f}")
w = {C: 17.33, V: 17.07, X: 22.91}; h = {n: g(n, CC)[0] for n in w}
check("CodeBERT, VulBERTa and CB+VB return to 17.33, 17.07 and 22.91", all(h[n] == w[n] for n in w), f"{h}; scores were not saved, so the models were refitted")
d = [(NAME[n], k[8:], old[n]["pv_gates"][k]["auto_pass_pct"], R[n]["pv_gates"][k]["auto_pass_pct"]) for n in FIRST for k in (CC, CG) if R[n]["pv_gates"][k]["auto_pass_pct"] < old[n]["pv_gates"][k]["auto_pass_pct"]]
low = []
for n in FIRST:
    f = json.loads((ROOT / f"results/fix1_before_after_{n}.json").read_text()); low += [(NAME[n], k) for k in (CC, CG) if f[k]["new_code"][0] < f[k]["old_code"][0]]
check("Same scores: corrected code never passes less than the old code", not low, f"{2 * len(FIRST)} gates compared, lower {low}")
check("No PrimeVul Commit-HB pass rate below the printed one", not d, f"lower: {d}" if d else "none lower")
s = A.SP["pv", L]["CommitHB_autopass_mean_sd"]
check("500 splits, length only on PrimeVul, near 18.4 with spread 3.5", abs(s[0] - 18.4) < .3 and abs(s[1] - 3.5) < .3, str(s))
t = [(n, k) for n in A.NEW for k, c in R[n]["cutoff_check"].items() if not c["ok"]]
check("Bound holds below each cutoff and fails at it (all models, tiers, corpora)", not t, f"{sum(len(R[n]['cutoff_check']) for n in A.NEW)} cutoffs tested, failures {t}")
b = A.BL["Perfect"]["pv"]; check("Perfect detector on PrimeVul: no at 0.5%, yes at 2%", not b["0.005"]["certified"] and b["0.02"]["certified"], str({k: b[k]["certified"] for k in ("0.005", "0.02")}))

if (ROOT / "paper/certgate_arxiv.tex").exists():  # these need the paper source, which is not in the public repository
    NUM = dict(re.findall(r"val@([^\\]+)\\endcsname\{(.*)\}", (ROOT / "paper/generated_arxiv/numbers.tex").read_text(encoding="utf-8")))  # that version is frozen
    tex = (ROOT / "paper/certgate_arxiv.tex").read_text(encoding="utf-8")
    cells = [float(x.replace(",", "")) for f in (ROOT / "paper/generated_arxiv").glob("tab_*.tex") for x in re.findall(r"(?<![\w.])\d[\d,]*\.?\d*", f.read_text(encoding="utf-8"))]
    part = lambda a, z: tex[tex.index(a):tex.index(z)]
    head = part(r"\begin{abstract}", r"\end{abstract}") + part(r"\section{Introduction}", r"\section{Related Work}") + part(r"\section{Conclusion}", r"\bibliographystyle")
    bad = []
    for k in sorted(set(re.findall(r"\\val\{([^}]+)\}", head))):
        v = NUM[k]; dp = len(v.split(".")[1]) if "." in v else 0; x = float(v.replace(",", ""))
        if not any(abs(c - x) <= .5 * 10 ** -dp + 1e-9 for c in cells): bad.append((k, v))
    check("Every generated number in the abstract, introduction and conclusion is in a table", not bad, f"{len(set(re.findall(r'val.([^}]+).', head)))} numbers, missing {bad}")
    typed = sorted(set(re.findall(r"(?<![\w.\\{])\d+\.\d+", re.sub(r"\\val\{[^}]*\}|\\cite\w*\{[^}]*\}", "", tex[tex.index(r"\begin{abstract}"):]))))
    check("Decimal numbers typed by hand are settings or cited values only", set(typed) <= {"0.5", "1.25", "2.5", "0.0125", "0.95", "0.9995", "88.8", "91.5", "64.9"}, str(typed))
    log = (ROOT / "paper/certgate_arxiv.log").read_text(errors="replace")
    check("PDF builds with no missing references or citations", not re.search(r"undefined|^!", log, re.M) and (ROOT / "paper/certgate_arxiv.pdf").stat().st_mtime > (ROOT / "paper/certgate_arxiv.tex").stat().st_mtime, "log searched for undefined references and errors; PDF newer than source")
    check("No em or en dash used as punctuation; no resizebox", not re.search(r"---|(?<!\w)--(?!\w)|\u2014|\u2013", tex) and "resizebox" not in tex, "paper source searched")
md = "| Check | Result | Detail |\n|---|---|---|\n" + "\n".join(f"| {a} | {'PASS' if o else 'FAIL'} | {str(e).replace('|', '/')} |" for a, o, e in out)
(ROOT / "results/v6/checks.md").write_text(md + "\n", encoding="utf-8"); print(md)
