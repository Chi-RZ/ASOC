"""Fig. S8 (figS8.pdf): (a) PEPS and (b) PEPO on
97 qubits, (c) weights of the PEPO truncation on 31 qubits, (d) the 97 sites in the 13 x 13 grid. The ASOC and TEBD curves are read from ../fig4.
    python3 figS8.py [--out DIR]"""
import argparse, csv
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
from scipy.interpolate import CubicSpline
S = Path(__file__).resolve().parent; F4 = S.parent / "fig4"; p = argparse.ArgumentParser(); p.add_argument("--out", type=Path, default=S); out = p.parse_args().out
rd = lambda p: list(csv.DictReader(open(p)))  # noqa: E731
xy = lambda R, k="G": np.array(sorted((float(r["Jt"]), float(r[k])) for r in R)).T  # noqa: E731
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"], "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 9, "legend.fontsize": 7.5, "axes.linewidth": .7, "xtick.direction": "in",
                     "ytick.direction": "in", "xtick.top": True, "ytick.right": True, "pdf.fonttype": 42})
fig, ax = plt.subplots(2, 2, figsize=(5.67, 4.4), layout="constrained"); ax = ax.ravel()
A = xy([r for r in rd(F4 / "asoc.csv") if r["chi"] == "2048"], "G_final_cut"); x = np.linspace(0, 6, 300); y = CubicSpline(np.r_[0, A[0]], np.r_[0, A[1]])(x)
Q = rd(S / "peps_pepo_97.csv")
T = xy([r for r in rd(F4 / "tebd.csv") if r["chi"] == "2048"]); kw = dict(lw=1.1, ms=4, mfc="white", mew=.85)
for a, m, key, C, nm in ((ax[0], "PEPS", "D", {"64": ("#7cc47f", "x"), "96": ("#2f9e4f", "p"), "128": ("#0b4a22", "o")}, "D"), (ax[1], "PEPO", "D_O", {"64": ("#d9779a", "v"), "96": ("#841a3f", "D")}, "D_O")):
    a.plot(x, y, color="#2858bd", lw=1.1); a.plot(*A, "s", color="#2858bd", ms=3.7, mfc="white", mew=.8, zorder=5)
    h0, = a.plot([], [], "s-", color="#2858bd", **kw); h1, = a.plot(*xy([r for r in Q if r["method"] == "PEPS+PEPO"]), "^-", color="#00685c", zorder=6, **kw)
    ht, = a.plot(*T, color="#5f5f5f", lw=1.2, zorder=1); h = []
    for d, (col, mk) in C.items():
        X = xy([r for r in Q if r["method"] == m and r[key] == d]); z = 5.5 if mk == "x" else 4.5 if d == "128" else 4      # crosses on top: D = 64 and 128 coincide at Jt = 3
        h += a.plot(*X, mk + "-", color=col, zorder=z, **{**kw, "ms": 3.2 if mk == "D" else 4, "mew": 1.05 if mk == "x" else .85})
    a.legend([h0, ht, h1, *h], [r"ASOC $\chi\!=\!2048$", r"TEBD $\chi\!=\!2048$", "PEPS+PEPO", *[rf"{m} ${nm}\!=\!{d}$" for d in C]], frameon=False, loc="lower center", bbox_to_anchor=(.43, -.01), labelspacing=.25, handlelength=1.6)
    a.set(xlim=(.3, 4.25), ylim=(.062, .205), xticks=[1, 2, 3, 4], yticks=[.1, .15, .2])
c = ax[2]; c.axhline(0, color=".8", lw=.6); c.plot(*xy(rd(S / "exact_31.csv")), color="black", lw=1.4, label="Exact"); R = rd(S / "peps_pepo_31.csv")
for w, col, mk, fc, ls, l in (("identity", "#c4561a", "o", "white", "-", "Identity weight"), ("thermal", "#3b5ba9", "D", "#3b5ba9", "--", "Thermal weight"), ("two_site", "#8e44ad", "*", "white", "-", "Two-site weight")):
    c.plot(*xy([r for r in R if r["weight"] == w]), marker=mk, ls=ls, color=col, lw=1.1, ms=3 if mk == "D" else 6.4 if mk == "*" else 4.2, mfc=fc, mew=.85, label=l)
c.set(xlim=(0, 5.25), ylim=(-.145, .345), xticks=range(6)); c.legend(frameon=False, loc="lower left", labelspacing=.25, handlelength=1.8)
for a, t in zip(ax, ("(a) PEPS, 97 qubits", "(b) PEPO, 97 qubits", "(c) PEPO truncation weights, 31 qubits", r"(d) 97 qubits in a $13\times13$ grid")): a.set_title(t, loc="left", fontsize=9)
for a in ax[:3]: a.set_xlabel("$Jt$"); a.set_ylabel("$G(t)$")
d = ax[3]; inside = {(i, j) for i in range(13) for j in range(13) if 6 <= i + j <= 18 and abs(j - i) <= 7}; assert len(inside) == 97
for i in range(13):
    for j in range(13):
        for q in ((i + 1, j), (i, j + 1)):
            if max(q) < 13:
                real = (i, j) in inside and q in inside
                d.plot([i, q[0]], [j, q[1]], color="#103c56" if real else "#b9b9b9", lw=1.05 if real else .55, ls="-" if real else (0, (2, 1.6)), zorder=2 if real else 1)
d.plot(*zip(*sorted(inside)), "o", color="#2f9e4f", mec="#103c56", mew=.5, ms=3.9, zorder=3, label="qubit")
d.plot(*zip(*[(i, j) for i in range(13) for j in range(13) if (i, j) not in inside]), "o", mfc="white", mec="#9a9a9a", mew=.65, ms=2.9, zorder=3, label="trivial tensor")
d.set(aspect="equal", xlim=(-.7, 12.7), ylim=(-2., 12.7)); d.axis("off"); d.legend(frameon=False, loc="lower center", bbox_to_anchor=(.5, -.035), ncol=2, handletextpad=.1, columnspacing=1.6)
out.mkdir(parents=True, exist_ok=True); fig.savefig(out / "figS8.pdf", dpi=250); print("wrote", out / "figS8.pdf")
