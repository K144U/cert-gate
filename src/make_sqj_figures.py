"""Draw the figures of the journal version (Software Quality Journal) from the result files.

python src/make_sqj_figures.py  -> paper/sqj/Fig1.pdf ... Fig15.pdf (and .png previews), paper/generated/numbers_sqj.tex

Drawn at the journal's text width (31 pc) with 8 pt Arial, so printed sizes equal the sizes below. Patterns repeat what color shows.
"""
import json, sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

import make_paper_assets as A
from make_paper_assets import B, BD, BL, BP, C, CC, ENC, FAM, L, M9, M10, NAME, P, R, SP, UM, Z, ca, fc, fw, sim

OUT = A.ROOT / "paper/sqj"; OUT.mkdir(parents=True, exist_ok=True)
Q = {k: json.loads((A.V6 / f"sqj_{k}.json").read_text()) for k in ("caps", "sizes", "shift", "drift")}
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica"], "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
    "axes.axisbelow": True, "grid.alpha": .35, "grid.linewidth": .5, "legend.frameon": False, "legend.handlelength": 1.6, "pdf.fonttype": 42, "ps.fonttype": 42, "hatch.linewidth": .6, "axes.linewidth": .7})
W = 5.17
PV, MV, HB, CP, GR, RED, OK = "#4C8CBF", "#2E8B6F", "#1F3B5C", "#E08A3C", "#6B6B6B", "#B22222", "#2E7D4F"


ORDER = {15: 9, 9: 11, 11: 12, 12: 13, 13: 14, 14: 15}  # drawing function -> figure number in the paper


def save(fig, n):
    n = ORDER.get(n, n)
    fig.savefig(OUT / f"Fig{n}.pdf", bbox_inches="tight", pad_inches=.02); fig.savefig(OUT / f"Fig{n}.png", dpi=170, bbox_inches="tight", pad_inches=.02); plt.close(fig)


def panel(ax, s, x=-.02, y=1.03): ax.text(x, y, s, transform=ax.transAxes, fontsize=9, fontweight="bold", ha="right", va="bottom")
def lab(ax, bars, f="{:.1f}", dy=.5, fs=7):
    for b in bars: ax.text(b.get_x() + b.get_width() / 2, b.get_height() + dy, f.format(b.get_height()), ha="center", va="bottom", fontsize=fs)


def canvas(h):
    fig, ax = plt.subplots(figsize=(W, h)); fig.subplots_adjust(0, 0, 1, 1); ax.set_xlim(0, W); ax.set_ylim(0, h); ax.axis("off"); return fig, ax
def box(ax, x, y, w, h, t, body="", ec="#333333", fc_="#FFFFFF", fs=8, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05", facecolor=fc_, edgecolor=ec, linewidth=1, linestyle=ls))
    if body: ax.text(x + w / 2, y + h - .07, t, ha="center", va="top", fontsize=fs, fontweight="bold"); ax.text(x + w / 2, y + (h - .2) / 2 + .01, body, ha="center", va="center", fontsize=8, linespacing=1.2)
    else: ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, fontweight="bold", linespacing=1.2)
def arrow(ax, p, q, c="#333333", ls="-"): ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", color=c, lw=1.1, ls=ls, shrinkA=0, shrinkB=0))


def f1():  # how the gate works
    fig, ax = canvas(2.5)
    box(ax, .02, .92, .82, .66, "Function", "C or C++", PV, "#EEF4F9"); box(ax, 1.12, .92, .98, .66, "Scorer", "gives a risk\nscore", GR, "#F5F5F5"); box(ax, 2.4, .92, 1.02, .66, "Two cutoffs", "low and high", CP, "#FDF3E9")
    box(ax, 1.62, 1.92, 2.1, .52, "Past commits with known labels", "", CP, "#FFFFFF")
    box(ax, 3.86, 1.76, 1.29, .68, "Pass", "risk below the\nlow cutoff", OK, "#EAF5EE"); box(ax, 3.86, .91, 1.29, .68, "Defer", "a person\nreads it", GR, "#F5F5F5"); box(ax, 3.86, .06, 1.29, .68, "Block", "risk above the\nhigh cutoff", RED, "#FBECEC")
    arrow(ax, (.85, 1.25), (1.11, 1.25)); arrow(ax, (2.11, 1.25), (2.39, 1.25)); arrow(ax, (2.91, 1.91), (2.91, 1.59), CP); ax.text(2.84, 1.75, "set the cutoffs", ha="right", va="center")
    arrow(ax, (3.43, 1.35), (3.85, 1.98), OK); arrow(ax, (3.43, 1.25), (3.85, 1.25), GR); arrow(ax, (3.43, 1.15), (3.85, .5), RED); save(fig, 1)


def f2():  # study map
    fig, ax = canvas(2.95)
    def tag(x, y, t): ax.text(x, y, t, ha="center", va="center", fontsize=8, fontweight="bold", color="white", bbox=dict(boxstyle="round,pad=.22", fc=HB, ec="none"))
    box(ax, .02, 2.15, 1.12, .6, "PrimeVul", "224,533 functions", PV, "#EEF4F9"); box(ax, .02, 1.1, 1.12, .6, "MegaVul", "353,873 functions", MV, "#EAF4F0")
    box(ax, 1.42, 2.15, 1.05, .6, "Clean", "drop leaked\ncommits", GR); box(ax, 1.42, 1.1, 1.05, .6, "Clean", "one length limit\nfor both classes", GR)
    box(ax, 2.76, 2.15, 1.05, .6, "Train scorers", "from length to\nneural models", GR); box(ax, 4.1, 2.15, 1.05, .6, "Set cutoffs", "bounds count\ncommits", CP, "#FDF3E9")
    box(ax, 2.76, .06, 1.05, .62, "Pass side", "functions and\nlines passed", OK, "#EAF5EE"); box(ax, 4.1, .06, 1.05, .62, "Block side", "precision of\nblocking", RED, "#FBECEC"); box(ax, 2.76, 1.1, 1.05, .6, "Move cutoffs", "PrimeVul to\nMegaVul", MV, "#EAF4F0")
    for a, b in (((1.14, 2.45), (1.41, 2.45)), ((2.47, 2.45), (2.75, 2.45)), ((3.81, 2.45), (4.09, 2.45)), ((1.14, 1.4), (1.41, 1.4)), ((2.47, 1.4), (2.75, 1.4)), ((4.62, 2.15), (4.62, .69)), ((4.3, 2.15), (3.82, 1.62)), ((4.45, 2.15), (3.6, .69))): arrow(ax, a, b)
    for x, y, t in ((4.62, 2.86, "RQ1"), (1.94, .97, "RQ2"), (4.88, .82, "RQ3"), (3.28, 2.86, "RQ4"), (3.02, .82, "RQ5"), (3.02, 1.83, "RQ6")): tag(x, y, t)
    save(fig, 2)


def f3():  # two ways to count, made-up example
    fig, ax = canvas(1.75); n = [1] * 9 + [6]; miss = [0] * 9 + [3]; s = .165
    for i, (k, m) in enumerate(zip(n, miss)):
        x = .12 + i * .29
        for j in range(k): ax.add_patch(Rectangle((x, .42 + j * (s + .02)), s, s, facecolor="#C9D9E8" if j >= m else CP, edgecolor="#222222", lw=.7, hatch=None if j >= m else "////"))
        ax.text(x + s / 2, .35, str(i + 1), ha="center", va="top", fontsize=8)
    ax.text(1.5, .1, "Commit", ha="center", va="center"); ax.add_patch(Rectangle((.12, 1.42), s, s, facecolor="#C9D9E8", edgecolor="#222222", lw=.7)); ax.text(.34, 1.5, "vulnerable, caught", va="center"); ax.add_patch(Rectangle((1.42, 1.42), s, s, facecolor=CP, edgecolor="#222222", lw=.7, hatch="////")); ax.text(1.64, 1.5, "vulnerable, missed", va="center")
    box(ax, 3.15, .98, 2.0, .68, "Average over commits", "(9 × 0% + 50%) / 10 = 5%", HB, "#EEF2F7"); box(ax, 3.15, .12, 2.0, .68, "Share of all vulnerabilities", "3 missed of 15 = 20%", CP, "#FDF3E9"); save(fig, 3)


def f4():  # commit sizes
    s = np.array(Q["sizes"]["sizes"]); fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.05)); e = [1, 2, 3, 6, 11, 21, 51, 101, 1000]; h = np.histogram(s, bins=e)[0]
    lab(a, a.bar(range(len(h)), h, .78, color=PV, edgecolor="#222222", lw=.5), "{:.0f}", 2); a.set_xticks(range(len(h)), ["1", "2", "3–5", "6–10", "11–20", "21–50", "51–100", ">100"], rotation=45, ha="right"); a.set_xlabel("Benign functions in the commit"); a.set_ylabel("Commits"); a.set_ylim(0, h.max() * 1.15); panel(a, "a")
    x = 100 * np.arange(len(s) + 1) / len(s); y = 100 * np.concatenate([[0], np.cumsum(s)]) / s.sum(); b.plot(x, y, color=HB, lw=1.6); b.plot([0, 100], [0, 100], color=GR, ls="--", lw=.9); k = Q["sizes"]["top10_commits"]
    b.plot(x[k], y[k], "o", color=CP, ms=5); b.annotate("10% of commits hold\n50% of functions", (x[k], y[k]), xytext=(43, 6), fontsize=8, arrowprops=dict(arrowstyle="-", lw=.7, relpos=(0, .8))); b.text(74, 60, "equal sizes", rotation=30, fontsize=8, color=GR, ha="center")
    b.set_xlabel("Commits, largest first (%)"); b.set_ylabel("Benign functions (%)"); b.set_xlim(0, 100); b.set_ylim(0, 103); panel(b, "b"); fig.tight_layout(w_pad=1.5); save(fig, 4)


def f5():  # simulation
    ks = ["uniform", "real05", *sorted(M9, key=lambda k: sim[k]["func_cp_failure_pct"])]; v = [sim[k]["func_cp_failure_pct"] for k in ks]; y = np.arange(len(ks))[::-1]; fig, a = plt.subplots(figsize=(W, 2.95))
    h = a.barh(y, v, .62, color=CP, edgecolor="#222222", lw=.5, hatch="///", label="Func-CP"); a.plot([sim[k]["commit_hb_failure_pct"] for k in ks], y, "D", color=HB, ms=5, label="Commit-HB (0 in every case)", clip_on=False, zorder=5)
    for r, q in zip(h, v): a.text(q + .6, r.get_y() + .31, f"{q:.1f}", va="center")
    a.axvline(1.25, color="black", ls="--", lw=1, label="Allowed (1.25%)"); a.set_yticks(y, ["Equal commit sizes, ρ = 0.05", "Real commit sizes, ρ = 0.05"] + [f"Real sizes, ρ of {NAME[k]}" for k in ks[2:]]); a.set_xlim(0, max(v) * 1.15); a.grid(axis="y", visible=False); a.grid(axis="x", alpha=.35)
    a.set_xlabel("Simulations in which the bound fails (%)"); a.legend(loc="lower center", ncol=3, bbox_to_anchor=(.32, .98), columnspacing=1, handletextpad=.4); fig.tight_layout(); save(fig, 5)


def f6():  # 500 splits
    ks = M9; fig, ax = plt.subplots(2, 1, figsize=(W, 3.7), sharex=True, gridspec_kw=dict(height_ratios=[1, 2.1])); w = .27; x = np.arange(len(ks)); top = max(SP["mv", k][fw][2] for k in ks)
    for a, c, p in ((ax[0], "pv", "a"), (ax[1], "mv", "b")):
        for i, (key, col, ht, t) in enumerate(((ca, "#FFFFFF", "....", "Commit-HB, average per commit"), (fc, CP, "///", "Func-CP, all vulnerabilities"), (fw, HB, "", "Commit-HB, all vulnerabilities"))):
            h = a.bar(x + (i - 1) * w, [SP[c, k][key][2] for k in ks], w, color=col, edgecolor="#222222", lw=.5, hatch=ht, label=t)
            if c == "mv" and i or i == 1: lab(a, h, "{:.1f}" if c == "pv" else "{:.0f}", .15 if c == "pv" else .6)
        [t.set_bbox(dict(fc="white", ec="none", pad=.3)) for t in a.texts]; a.axhline(2.5, color="black", ls="--", lw=1, zorder=1.5, label="Allowed (2.5%)"); a.set_ylabel("Splits over\nthe limit (%)"); panel(a, p)
    ax[0].set_ylim(0, max(4, 1.25 * max(SP["pv", k][q][2] for k in ks for q in (ca, fc, fw)))); ax[1].set_ylim(0, top * 1.12); ax[1].set_xticks(x, [NAME[k] for k in ks], rotation=30, ha="right")
    h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(.53, 1.0), columnspacing=1.2); fig.tight_layout(h_pad=.8, rect=(0, 0, 1, .91)); save(fig, 6)


def f7():  # MegaVul length filter
    q = Q["caps"]; e = np.array(q["edges"]); fig, a = plt.subplots(figsize=(W, 2.1)); x = e[:-1] + 10
    for t, c, ht, n in (("benign", "#C9D9E8", "", "Benign"), ("vulnerable", CP, "////", "Vulnerable")):
        v = np.array(q[t]["hist"]); a.bar(x, np.where(v > 0, v, np.nan), 20, color=c, edgecolor="#222222", lw=.5, hatch=ht, label=n, alpha=1 if t == "benign" else .85)
    a.set_yscale("log"); a.set_ylim(.7, 1e6); a.set_xlim(0, 860); a.axvline(120, color="black", ls="--", lw=1); a.annotate("no benign function\nabove 120 lines", (120, 6e4), xytext=(175, 5e4), va="center", arrowprops=dict(arrowstyle="-|>", lw=.8)); a.text(420, 900, "every function here is vulnerable", ha="center"); a.set_xlabel("Lines in the function"); a.set_ylabel("Functions (log scale)"); a.legend(loc="upper right"); fig.tight_layout(); save(fig, 7)


def f8():  # precision of blocking
    ks = ["Perfect", P, B, BP, *ENC[::-1], L]; y = np.arange(len(ks))[::-1]; fig, a = plt.subplots(figsize=(W, 3.7)); g = lambda k, c: 100 * BL[k][c]["max_commit_precision"] if c in BL[k] else np.nan
    a.barh(y + .19, [g(k, "pv") for k in ks], .36, color=PV, edgecolor="#222222", lw=.5, label="PrimeVul"); a.barh(y - .19, [g(k, "mv") for k in ks], .36, color=MV, edgecolor="#222222", lw=.5, hatch="///", label="MegaVul")
    for k, i in zip(ks, y):
        for c, d in (("pv", .19), ("mv", -.19)):
            if c in BL[k]: a.text(g(k, c) + 1, i + d, f"{g(k, c):.0f}" + (" certified" if any(BL[k][c][t]["certified"] for t in ("0.005", "0.02")) else ""), va="center", fontsize=7)
    a.axvline(80, color="black", ls="--", lw=1); a.text(79, len(ks) - .45, "required, 80%", ha="right", va="bottom"); a.set_yticks(y, [NAME[k] for k in ks]); a.set_xlim(0, 118); a.set_xticks(range(0, 101, 20)); a.set_ylim(-.5, len(ks) + .1); a.grid(axis="y", visible=False); a.grid(axis="x", alpha=.35)
    a.set_xlabel("Best precision of blocking at any tested cutoff (%)"); a.legend(loc="lower right"); fig.tight_layout(); save(fig, 8)


def f9():  # signal beyond length, pairs
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 3.0), gridspec_kw=dict(width_ratios=[1.25, 1]), sharey=True); ks = [L, P, BP, B, *ENC][::-1]; y = np.arange(len(ks))
    a.plot([R[k]["length_matched_auroc"] for k in ks], y, "o", color=PV, mec="#222222", mew=.5, ms=6, label="PrimeVul"); m = [(R[k]["megavul_le120"]["length_matched_auroc"], j) for j, k in enumerate(ks) if k != P]; a.plot(*zip(*m), "s", color=MV, mec="#222222", mew=.5, ms=5.5, label="MegaVul")
    a.plot([R[k]["within_project"]["within_project_lm_auroc"] for k in ks], y, "D", color="white", mec=CP, mew=1.2, ms=5, label="Within project"); a.axvline(.5, color="black", ls="--", lw=1); a.set_yticks(y, [NAME[k] for k in ks]); a.set_ylim(-.6, len(ks) + .5); a.grid(axis="x", alpha=.35); a.set_xlim(.45, .7)
    a.set_xlabel("Length-matched AUROC"); a.legend(loc="upper center", ncol=3, columnspacing=.7, handletextpad=0, bbox_to_anchor=(.42, 1.14)); panel(a, "a", -.3)
    j = [i for i, k in enumerate(ks) if k != P]; v = [R[ks[i]]["paired"]["paired_win_pct"] for i in j]; b.barh(j, v, .62, color="#C9D9E8", edgecolor="#222222", lw=.5); b.axvline(50, color="black", ls="--", lw=1); b.text(49, len(ks) - .35, "coin toss", ha="right", va="bottom")
    for i, q in zip(j, v): b.text(q + .8, i, f"{q:.0f}", va="center")
    b.text(1, ks.index(P), "not applicable", va="center", color=GR); b.set_xlim(0, 60); b.grid(axis="y", visible=False); b.grid(axis="x", alpha=.35); b.tick_params(axis="y", length=0); b.set_xlabel("Vulnerable version ranked first (%)"); panel(b, "b"); fig.tight_layout(w_pad=.8); save(fig, 9)


def f10():  # paired differences
    fig, ax = plt.subplots(1, 3, figsize=(W, 2.9), sharey=True); ks = [L, *ENC]; n = len(ks) - 1
    for a, (m, t), p in zip(ax, (("auroc", "AUROC"), ("auprc", "AUPRC"), ("lm_auroc", "Length-matched AUROC")), "abc"):
        for c, col, mk, d in (("pv", PV, "o", .16), ("mv", MV, "s", -.16)):
            for i, k in enumerate(ks):
                q = BD[c, k][m]; o, (lo, hi) = q["observed"], q["ci95"]; a.errorbar(o, n - i + d, xerr=[[o - lo], [hi - o]], fmt=mk, color=col, mec="#222222", mew=.5, ms=5, capsize=2, lw=1.2, label={"pv": "PrimeVul", "mv": "MegaVul"}[c] if i == 0 else None)
        a.axvline(0, color="black", ls="--", lw=1); a.set_xlabel(t); a.grid(axis="y", visible=False); a.grid(axis="x", alpha=.35); a.set_ylim(-.5, n + .6); panel(a, p, .04)
    ax[0].set_yticks(range(n, -1, -1), [NAME[k] for k in ks]); h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(.56, 1.0)); fig.tight_layout(w_pad=.6, rect=(0, 0, 1, .95)); save(fig, 10)


def f11():  # functions against lines
    ks = M10; x = np.arange(len(ks)); fig, ax = plt.subplots(2, 1, figsize=(W, 3.5), sharex=True); w = .38
    for a, c, col, p in ((ax[0], "pv", PV, "a"), (ax[1], "mv", MV, "b")):
        g = lambda k: (R[k]["pv_gates"] if c == "pv" else R[k]["megavul_le120"]["gates_target_recal"])[CC]
        lab(a, a.bar(x - w / 2, [g(k)["auto_pass_pct"] for k in ks], w, color=col, edgecolor="#222222", lw=.5, label="Functions"), "{:.0f}", .3); lab(a, a.bar(x + w / 2, [g(k)["loc_cleared_pct"] for k in ks], w, color="white", edgecolor="#222222", lw=.5, hatch="////", label="Lines"), "{:.0f}", .3)
        a.set_xticks(x, [NAME[k] for k in ks], rotation=30, ha="right"); a.set_ylim(0, 1.6 * max(g(k)["auto_pass_pct"] for k in ks)); a.legend(loc="upper left", ncol=2, columnspacing=1); a.set_ylabel("Passed without\nreview (%)"); panel(a, p)
    fig.tight_layout(h_pad=.8); save(fig, 11)


def f12():  # moved cutoff
    ks = M10; x = np.arange(len(ks)); fig, (a, b) = plt.subplots(2, 1, figsize=(W, 3.7), sharex=True); w = .4; own = lambda k: R[k]["megavul_le120"]["gates_target_recal"][CC]; worst = lambda q: max(q["esc_t1_pct"], q["esc_t2_pct"])
    for ax, f, p, dy, ff in ((a, lambda q: q["auto_pass_pct"], "a", .4, "{:.0f}"), (b, worst, "b", .1, "{:.1f}")):
        lab(ax, ax.bar(x - w / 2, [f(own(k)) for k in ks], w, color=MV, edgecolor="#222222", lw=.5, label="Cutoff set on MegaVul"), ff, dy, 6.5); lab(ax, ax.bar(x + w / 2, [f(Z[k]) for k in ks], w, color=CP, edgecolor="#222222", lw=.5, hatch="///", label="Cutoff moved from PrimeVul"), ff, dy, 6.5)
        ax.set_ylim(0, 1.15 * max(max(f(own(k)), f(Z[k])) for k in ks)); ax.set_xticks(x, [NAME[k] for k in ks], rotation=30, ha="right"); panel(ax, p)
    a.set_ylabel("MegaVul functions\npassed (%)"); b.axhline(5, color="black", ls="--", lw=1, zorder=1.5); a.plot([], [], color="black", ls="--", lw=1, label="Limit (5%)"); [t.set_bbox(dict(fc="white", ec="none", pad=.4)) for t in b.texts if 4.4 <= float(t.get_text() if t.get_text() != "b" else 0) <= 5.0]; b.set_ylabel("Missed in the\nworse tier (%)")
    h, l = a.get_legend_handles_labels(); fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(.53, 1.0), columnspacing=1); fig.tight_layout(h_pad=.8, rect=(0, 0, 1, .95)); save(fig, 12)


def f13():  # why the cutoff does not move
    q = Q["shift"][B]; y = np.linspace(0, 100, 401); fig, ax = plt.subplots(1, 2, figsize=(W, 2.2)); c = q["cutoff"]
    for a, key, p, t, top in ((ax[0], "benign", "a", "Benign functions", 100), (ax[1], "vuln", "b", "Vulnerable functions", 100)):
        for d, col, ls, n in (("primevul", PV, "-", "PrimeVul"), ("megavul", MV, "--", "MegaVul")):
            a.plot(q[d][key + "_q"], y, color=col, ls=ls, lw=1.8, label=n); v = q[d][key + "_below_pct"]; a.plot(c, v, "o", color=CP, mec="#222222", mew=.5, ms=5, zorder=5)
        a.axvline(c, color="black", lw=1, ls=":"); a.set_xscale("log"); a.set_xlim(7e-4, .3); a.set_ylim(0, top); a.set_xlabel("Risk score (log scale)"); a.set_ylabel(t + "\nbelow the score (%)"); panel(a, p)
    g = lambda d, k: f"{q[d][k + '_below_pct']:.1f}%"; an = lambda a, t, xy, xt, ha="left": a.annotate(t, xy, xytext=xt, ha=ha, va="center", fontsize=7.5, arrowprops=dict(arrowstyle="-", lw=.7))
    an(ax[0], f"PrimeVul {g('primevul', 'benign')}\nMegaVul {g('megavul', 'benign')}", (c, q["primevul"]["benign_below_pct"]), (.016, 14)); an(ax[1], f"PrimeVul {g('primevul', 'vuln')}", (c, q["primevul"]["vuln_below_pct"]), (.022, 5)); an(ax[1], f"MegaVul\n{g('megavul', 'vuln')}", (c, q["megavul"]["vuln_below_pct"]), (.0019, 24), "center")
    ax[0].text(c * .9, 78, "cutoff", ha="right", va="center"); ax[1].legend(loc="upper left", handlelength=2, borderpad=.1, fontsize=7.5, frameon=True, framealpha=1, edgecolor="none").set_zorder(6); fig.tight_layout(w_pad=1); save(fig, 13)


def f14():  # drift
    d = Q["drift"]; x = np.arange(1, 11); fig, a = plt.subplots(figsize=(W, 2.2))
    t = np.array([d[k]["t2"] for k in M9]); a.fill_between(x, t.min(0), t.max(0), color="#C9D9E8", label="Range over all nine scorers")
    for k, c, m, ls in ((L, GR, "o", "-"), (B, CP, "s", "--")): a.plot(x, d[k]["t2"], color=c, marker=m, ms=4.5, ls=ls, lw=1.3, label=NAME[k], clip_on=False)
    a.axhline(5, color="black", ls="--", lw=1); a.text(1, 5.15, "limit, 5%", va="bottom"); yr = lambda i: (lambda p, q: str(p) if p == q else f"{p}–\n{q}")(d[L]["year_min"][i], d[L]["year_max"][i]); a.set_xticks(x, [yr(i) for i in range(10)]); a.set_ylim(0, 1.12 * t.max()); a.set_xlabel("Time block (years of the CVE entries)"); a.set_ylabel("Tier 2 escape\nper commit (%)")
    a.legend(loc="upper center", ncol=3, columnspacing=1.2, bbox_to_anchor=(.46, 1.2)); fig.tight_layout(); save(fig, 14)


def f15():  # projection
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.2)); pi = np.logspace(np.log10(3e-4), np.log10(.06), 150); a.plot(100 * pi, [A.prec(q) for q in pi], color=HB, lw=1.8); a.axhline(80, color="black", ls="--", lw=1); a.text(.032, 82, "required, 80%")
    for q, xy in ((.0221, (-6, 6)), (.0005, (0, 8))): a.plot(100 * q, A.prec(q), "o", color=CP, mec="#222222", mew=.5, ms=5); a.annotate(f"{A.prec(q):.2g}% at {100 * q:g}%", (100 * q, A.prec(q)), xytext=xy, textcoords="offset points", ha="right" if q > .01 else "left")
    a.set_xscale("log"); a.set_xticks([.05, .1, .5, 1, 5], ["0.05", "0.1", "0.5", "1", "5"]); a.minorticks_off(); a.set_ylim(0, 100); a.set_xlabel("Vulnerable share of functions (%)"); a.set_ylabel("Precision of a block (%)"); panel(a, "a")
    m = np.arange(1, 61)
    for r, c, ls in ((0, RED, "-"), (.05, PV, "--"), (A.rl, MV, "-."), (A.rb, GR, ":")): b.plot(m, [A.bb(int(q), r) for q in m], color=c, ls=ls, lw=1.6, label=f"ρ = {r:.3g}")
    b.axvline(37, color="black", lw=.8, ls=":"); b.text(38, .6, "mean, 37", fontsize=8); b.set_ylim(0, 33); b.set_xlabel("Benign functions in the commit"); b.set_ylabel("Benign commits blocked (%)"); b.legend(loc="upper left"); panel(b, "b"); fig.tight_layout(w_pad=1.2); save(fig, 15)


N = {"sz.top": f"{100 * Q['sizes']['top10_commits'] / Q['sizes']['commits']:.0f}", "sz.share": f"{Q['sizes']['top10_share_pct']:.0f}", "dr.last.lo": f"{min(d['t2'][-1] for d in Q['drift'].values()):.1f}", "dr.last.hi": f"{max(d['t2'][-1] for d in Q['drift'].values()):.1f}",
     "dr.last.n": str(Q["drift"][L]["n2"][-1])}
SH = Q["shift"]; CODE = (BP, *FAM); span = lambda t, k, f="{:.1f}": tuple(f.format(g(SH[n][t][k] for n in CODE)) for g in (min, max))
for t, a in (("primevul", "pv"), ("megavul", "mv")):
    N[f"sh.v.{a}.lo"], N[f"sh.v.{a}.hi"] = span(t, "vuln_below_pct"); N[f"sh.b.{a}.lo"], N[f"sh.b.{a}.hi"] = span(t, "benign_below_pct"); N[f"sh.v.{a}.len"] = f"{SH[L][t]['vuln_below_pct']:.1f}"; N[f"sh.med.{a}.len"] = f"{SH[L][t]['vuln_median']:,.0f}"
    N[f"sh.b.{a}.bowlen"] = f"{SH[B][t]['benign_below_pct']:.1f}"; N[f"sh.v.{a}.bowlen"] = f"{SH[B][t]['vuln_below_pct']:.1f}"
for n, k in ((A.U, "ux"), (UM, "uxmlp")): N[f"sh.b.pv.{k}"] = f"{SH[n]['primevul']['benign_below_pct']:.1f}"
N["sh.ratio.lo"], N["sh.ratio.hi"] = (f"{g(SH[n]['megavul']['vuln_median'] / SH[n]['primevul']['vuln_median'] for n in CODE):.2f}" for g in (min, max))
A.table("sqjshift", "lcccc", "& \\multicolumn{2}{c}{Benign below the cutoff (\\%)} & \\multicolumn{2}{c}{Vulnerable below the cutoff (\\%)} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\nScorer & PrimeVul & MegaVul & PrimeVul & MegaVul \\\\",
        [[(NAME[n], *(f"{SH[n][t][k]:.1f}" for k in ("benign_below_pct", "vuln_below_pct") for t in ("primevul", "megavul"))) for n in (L, *CODE)]])
assert Q["caps"]["benign"]["over120"] == 0 and f"{Q['caps']['vulnerable']['over120']:,}" == A.num["d.mvv120"] and Q["sizes"]["commits"] == int(A.num["d.c0"])
(A.GEN / "numbers_sqj.tex").write_text("% written by src/make_sqj_figures.py, do not edit\n" + "\n".join(r"\expandafter\def\csname val@%s\endcsname{%s}" % kv for kv in N.items()) + "\n", encoding="utf-8")

if __name__ == "__main__":
    for i in ([int(x) for x in sys.argv[1:]] or range(1, 16)): globals()[f"f{i}"]()
    print("figures written;", N)
