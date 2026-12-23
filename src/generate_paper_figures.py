"""Draw the five figures of the paper from the result files (through make_paper_assets, so tables and figures share one source).

python src/generate_paper_figures.py  -> paper/figures/fig{1..5}_*.pdf and .png

Figures are drawn at their printed width (6.4 in), so the font sizes below are the printed sizes.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

import make_paper_assets as A
from make_paper_assets import B, BP, C, CC, FM, L, NAME, P, R, SP, UM, V, X, ca, fc, fw, sim

FIG = A.ROOT / "paper/figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif", "font.size": 7.5,
    "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y", "axes.axisbelow": True,
    "grid.alpha": .3, "grid.linewidth": .5, "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42})
BLUE, ORANGE, GREEN, SKY, GRAY, RED = "#0072B2", "#D55E00", "#009E73", "#56B4E9", "#666666", "#B22222"
W = 6.4


def save(fig, stem):
    fig.savefig(FIG / f"{stem}.pdf", bbox_inches="tight"); fig.savefig(FIG / f"{stem}.png", dpi=200, bbox_inches="tight"); plt.close(fig); print("saved", stem)


def label(ax, bars, fmt="{:.1f}", size=6, dy=.5):
    for r in bars:
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + dy, fmt.format(r.get_height()), ha="center", va="bottom", fontsize=size)


def fig1():
    fig, ax = plt.subplots(figsize=(W, 2.75)); ax.set_xlim(0, 6.4); ax.set_ylim(0, 2.75); ax.axis("off")

    def box(x, y, w, h, title, body, fc_, ec):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.05", facecolor=fc_, edgecolor=ec, linewidth=1))
        ax.text(x + w / 2, y + h - .05, title, ha="center", va="top", fontsize=7.6, fontweight="bold")
        ax.text(x + w / 2, y + (h - .17) / 2, body, ha="center", va="center", fontsize=7, linespacing=1.25)

    def arrow(p, q, c="#333333"):
        ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", color=c, lw=1.1))

    box(.05, 1.02, .98, .68, "Function", "C or C++", "#EEF3F8", BLUE)
    box(1.28, .92, 1.32, .88, "Risk score $s(x)$", "from a scorer\nfixed on train", "#F5F0FA", "#5B3A7A")
    box(2.95, .92, 1.25, .88, "Two cutoffs", "$\\hat\\lambda_{\\mathrm{pass}}$ and $\\hat\\lambda_{\\mathrm{block}}$", "#FFF8E7", "#C98A00")
    box(1.75, 2.08, 2.5, .6, "Calibration commits (valid)", "error bounds counted per commit", "#FFFFFF", "#C98A00")
    box(4.75, 1.93, 1.58, .72, "Pass, no review", "$s(x) < \\hat\\lambda_{\\mathrm{pass}}$", "#E6F5EC", GREEN)
    box(4.75, 1.0, 1.58, .72, "Defer to a person", "everything in between", "#F3F3F3", GRAY)
    box(4.75, .07, 1.58, .72, "Block", "$s(x) \\geq \\hat\\lambda_{\\mathrm{block}}$", "#FDECEC", RED)
    arrow((1.06, 1.36), (1.25, 1.36)); arrow((2.63, 1.36), (2.92, 1.36)); arrow((3.56, 2.02), (3.56, 1.83), "#C98A00")
    arrow((4.23, 1.52), (4.69, 2.12), GREEN); arrow((4.23, 1.36), (4.69, 1.36), GRAY); arrow((4.23, 1.2), (4.69, .56), RED)
    save(fig, "fig1_certgate_architecture")


def fig2():
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 3.0), gridspec_kw=dict(width_ratios=[1, 1.4]))
    ks = ["uniform", "real05", L, B, C, V, X]; x = np.arange(len(ks)); v = [sim[k]["func_cp_failure_pct"] for k in ks]
    lab = ["Equal sizes", "Real sizes", *(NAME[k] for k in ks[2:])]
    label(a, a.bar(x, v, .62, color=ORANGE, label="Func-CP"), dy=.6)
    a.plot(x, [sim[k]["commit_hb_failure_pct"] for k in ks], "o", ms=4, color=BLUE, label="Commit-HB (0.0 in every case)", clip_on=False, zorder=5)
    a.axhline(1.25, color="black", ls="--", lw=.9, label="Allowed (1.25%)")
    a.set_xticks(x, lab, rotation=40, ha="right"); a.set_ylim(0, 58); a.set_ylabel("Simulations where the bound fails (%)"); a.set_title("(a) Block side, simulated"); a.legend(loc="upper left")
    ks = [L, B, C, V, X, UM]; x = np.arange(len(ks)); w = .27
    for i, (key, c, t) in enumerate(((ca, GREEN, "Commit-HB, average per commit"), (fc, ORANGE, "Func-CP, all vulnerabilities"), (fw, BLUE, "Commit-HB, all vulnerabilities"))):
        label(b, b.bar(x + (i - 1) * w, [SP["mv", k][key][2] for k in ks], w, color=c, label=t), size=5.8, dy=.6)
    b.axhline(2.5, color="black", ls="--", lw=.9, label="Allowed (2.5%)")
    b.set_xticks(x, [NAME[k] + ("$^\\dagger$" if k in A.OLDM else "") for k in ks], rotation=40, ha="right"); b.set_ylim(0, 92); b.set_ylabel("Splits with escape over 5% (%)"); b.set_title("(b) Pass side, 500 splits of MegaVul"); b.legend(loc="upper left")
    fig.tight_layout(w_pad=1.2); save(fig, "fig2_clustering_failure_and_overshoot")


def fig3():
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.85), gridspec_kw=dict(width_ratios=[1.25, 1]))
    ks = [L, P, BP, B, C, V, X, UM, FM][::-1]; y = np.arange(len(ks)); nm = [NAME[k] + ("$^\\dagger$" if k in A.OLDM else "") for k in ks]
    a.plot([R[k]["length_matched_auroc"] for k in ks], y, "o", color=BLUE, ms=5, label="PrimeVul")
    a.plot([R[k]["within_project"]["within_project_lm_auroc"] for k in ks], y, "D", color=ORANGE, ms=4.5, label="Within project")
    m = [(R[k]["megavul_le120"]["length_matched_auroc"], j) for j, k in enumerate(ks) if k not in (P, FM)]
    a.plot(*zip(*m), "s", color=GREEN, ms=4.5, label="MegaVul"); a.axvline(.5, color="black", ls="--", lw=.9)
    a.set_yticks(y, nm); a.set_ylim(-.6, len(ks) + .9); a.grid(axis="x", alpha=.3); a.set_xlabel("Length-matched AUROC (0.5 is chance)"); a.set_title("(a) Signal beyond length"); a.legend(loc="upper center", ncol=3, columnspacing=.8, handletextpad=.1, frameon=True, framealpha=1, edgecolor="none", borderpad=.1)
    ks = [L, BP, B, C, V, X, UM, FM][::-1]; y = np.arange(len(ks)); v = [R[k]["paired"]["paired_win_pct"] for k in ks]
    h = b.barh(y, v, .62, color=SKY); b.axvline(50, color="black", ls="--", lw=.9); b.text(49, len(ks) - .35, "chance", ha="right", va="bottom", fontsize=6.5)
    for r, q in zip(h, v): b.text(q + .8, r.get_y() + .31, f"{q:.1f}", va="center", fontsize=6.5)
    b.set_yticks(y, [NAME[k] + ("$^\\dagger$" if k in A.OLDM else "") for k in ks]); b.set_xlim(0, 60); b.set_ylim(-.6, len(ks) + .3); b.grid(axis="y", visible=False); b.grid(axis="x", alpha=.3)
    b.set_xlabel("Vulnerable version ranked first (%)"); b.set_title("(b) Vulnerable against fixed version")
    fig.tight_layout(w_pad=1); save(fig, "fig3_bow_project_and_within_project")


def fig4():
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.75)); ks = [L, BP, B, C, V, X]; x = np.arange(len(ks))
    g = lambda k: R[k]["megavul_le120"]["gates_target_recal"][CC]; p = lambda k: R[k]["pv_gates"][CC]; w = .27
    label(a, a.bar(x - w, [p(k)["auto_pass_pct"] for k in ks], w, color=SKY, label="PrimeVul, functions"), "{:.0f}", dy=.3)
    label(a, a.bar(x, [p(k)["loc_cleared_pct"] for k in ks], w, color=BLUE, label="PrimeVul, lines"), size=5.6, dy=.3)
    label(a, a.bar(x + w, [g(k)["loc_cleared_pct"] for k in ks], w, color=GREEN, label="MegaVul, lines"), size=5.6, dy=.3)
    a.set_xticks(x, [NAME[k] for k in ks], rotation=35, ha="right"); a.set_ylim(0, 34); a.set_ylabel("Passed without review (%)"); a.set_title("(a) Many functions, few lines"); a.legend(loc="upper left")
    w = .36
    label(b, b.bar(x - w / 2, [g(k)["auto_pass_pct"] for k in ks], w, color=BLUE, label="Cutoff set on MegaVul"), dy=.3)
    label(b, b.bar(x + w / 2, [A.Z[k]["auto_pass_pct"] for k in ks], w, color=ORANGE, label="Cutoff moved from PrimeVul"), dy=.3)
    b.set_xticks(x, [NAME[k] for k in ks], rotation=35, ha="right"); b.set_ylim(0, 41); b.set_ylabel("MegaVul functions passed (%)"); b.set_title("(b) Moving a cutoff to a new corpus"); b.legend(loc="upper left")
    fig.tight_layout(w_pad=1.2); save(fig, "fig4_loc_cleared_and_zeroshot_transfer")


def fig5():
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.6)); pi = np.logspace(np.log10(3e-4), np.log10(.06), 150)
    a.plot(100 * pi, [A.prec(q) for q in pi], color=ORANGE, lw=1.8, label="CB+VB+Len block point"); a.axhline(80, color="black", ls="--", lw=.9, label="Required precision (80%)")
    for q, d in ((.0221, (-4, 9)), (.0005, (2, 8))):
        a.plot(100 * q, A.prec(q), "o", color=ORANGE, ms=4.5); a.annotate(f"{A.prec(q):.2g}% at {100 * q:g}%", (100 * q, A.prec(q)), xytext=d, textcoords="offset points", fontsize=6.8, ha="right" if q > .01 else "left")
    a.set_xscale("log"); a.set_xticks([.05, .1, .5, 1, 5], ["0.05", "0.1", "0.5", "1", "5"]); a.minorticks_off(); a.set_ylim(0, 112); a.set_xlabel("Vulnerable share of functions (%)"); a.set_ylabel("Precision of a block (%)"); a.set_title("(a) Rare vulnerabilities"); a.legend(loc="upper left")
    m = np.arange(1, 61)
    for r, c, ls in ((0, RED, "-"), (.05, BLUE, "-"), (A.rl, GREEN, "--"), (A.rb, GRAY, ":")): b.plot(m, [A.bb(int(q), r) for q in m], color=c, ls=ls, lw=1.6, label=f"correlation {r:.3g}")
    b.axvline(37, color="black", lw=.7, ls="--"); b.text(37.8, .4, "mean, 37", fontsize=6.5); b.set_ylim(0, 40); b.set_xlabel("Benign functions in the commit"); b.set_ylabel("Benign commits blocked (%)"); b.set_title("(b) Large commits"); b.legend(loc="upper left")
    fig.tight_layout(w_pad=1.2); save(fig, "fig5_analytical_prevalence_and_commit_transfer")


if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig4, fig5): f()
