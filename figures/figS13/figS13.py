"""Fig. S13(b) (figs/figS13b.pdf): 7x8 torus over the full time range in the style of the main-text
Fig. 5: ASOC (chi = 2048, 4096, final cut), sampled PEPS, and A, B, O, A+B-O.

Reads the CSV files next to this script.

    python3 figS13.py [--out DIR]       # writes DIR/figS13b.pdf (default DIR: this folder)

Panel (a), figS13a.pdf, is a drawing with no data, drawn by figS13a.py.
"""
import argparse, csv
from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
H = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0]); ap.add_argument("--out", type=Path, default=H); A = ap.parse_args(); A.out.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"], "mathtext.fontset": "stix", "font.size": 9.5, "xtick.direction": "in", "ytick.direction": "in",
                     "xtick.top": True, "ytick.right": True, "pdf.fonttype": 42})
rd = lambda p: list(csv.DictReader(open(p)))
# ---- data
R = [{"t": float(r["Jt"]), "M2": float(r["A_plus_B_minus_O"]), "A": float(r["A"]), "B": float(r["B"]), "O": float(r["O"])} for r in rd(H / "abo_lineC_uniform.csv") if float(r["Jt"]) <= 2.5]
S = {}
for r in rd(H / "asoc_final_cut.csv"): S.setdefault(int(r["chi"]), {})[float(r["Jt"])] = float(r["value_final_cut"])
J = {}
for r in rd(H / "peps_sampled.csv"): J.setdefault(r["D"], []).append([float(r["Jt"]), float(r["value"]), float(r["error"])])
# ---- end of data loading
fig, b = plt.subplots(figsize=(4.6, 3.5)); fig.subplots_adjust(left=.115, right=.985, bottom=.12, top=.86); q = b.inset_axes([.37, .45, .615, .53]); t = [r["t"] for r in R]
for x, f in ((b, .85), (q, 1.1)):
    for c, col in ((2048, "#2858bd"), (4096, "#921d89")): k = sorted(S[c]); x.plot(k, [S[c][i] for i in k], "-", color=col, lw=1.4, label=rf"ASOC $\chi={c}$", zorder=2)
    # PEPS points at their sample times in both panels; different cap lengths
    # distinguish the two error bars where the estimates overlap
    for D, col, face, edge, size, width, cap in (
        ("32", "#138362", "#138362", "white", 3.1, .58, 2.4),
        ("48", "#7021AD", "none", "#7021AD", 4.9, .96, 1.5),
    ):
        a = [p for p in J[D] if D == "32" or p[0] >= 1.5]
        h = x.errorbar(*zip(*a), fmt="D", ms=size * f, color=col, mfc=face,
                       mec=edge, mew=width, elinewidth=.8, capsize=cap,
                       label=f"PEPS {D}", zorder=3.5)
        for bar in h[1]:
            bar.set_markeredgewidth(.8)
    for n, c, m in (("O", "#8c8c8c", "v"), ("A", "#009cbb", "s"), ("B", "#e8a300", "o")): x.plot(t, [r[n] for r in R], m + "-", lw=.8, color=c, ms=3.8 * f, mfc="white", mew=1, label=f"${n}$", zorder=4)
    x.plot(t, [r["M2"] for r in R], "^", color="#c8102e", ms=5.6 * f, mew=.5, mec="white", label="$A+B-O$", zorder=5)
b.set(xlim=(0, 6.15), ylim=(0, .6), xticks=range(7)); b.set_xlabel("$Jt$", labelpad=1); b.set_ylabel(r"$\langle Z_{\rm tot}^2\rangle$")
q.set(xlim=(.92, 2.6), ylim=(.125, .238), xticks=[1, 1.5, 2, 2.5], yticks=[.14, .16, .18, .2, .22]); q.tick_params(labelsize=8, pad=2)
h, l = b.get_legend_handles_labels(); g = dict(zip(l, h)); kw = dict(frameon=False, fontsize=8.8, handletextpad=.4, columnspacing=1.0, handlelength=1.5, loc="lower center")
u = [r"ASOC $\chi=2048$", r"ASOC $\chi=4096$"]; w = ["PEPS 32", "PEPS 48", "$A+B-O$", "$A$", "$B$", "$O$"]
fig.legend([g[i] for i in u], [r"ASOC $\chi=2048$", "4096"], ncol=2, bbox_to_anchor=(.55, .915), **kw); fig.legend([g[i] for i in w], [r"PEPS $D=32$", "48"] + w[2:], ncol=6, bbox_to_anchor=(.55, .855), **kw)
fig.savefig(A.out / "figS13b.pdf", dpi=220)
print("wrote", A.out / "figS13b.pdf")
