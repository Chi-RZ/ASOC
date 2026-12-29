"""Fig. 4 (fig4.pdf); the PEPS and PEPO points are read from ../figS8.
    python3 fig4.py [--out DIR]
Curves through the ASOC points in (a) are cubic splines, for the eye only; omega and Gamma use the points themselves."""
import argparse, csv
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
from matplotlib.lines import Line2D
from scipy.interpolate import CubicSpline
H = Path(__file__).resolve().parent; p = argparse.ArgumentParser(); p.add_argument("--out", type=Path, default=H); out = p.parse_args().out
rd = lambda f: list(csv.DictReader(open(f)))  # noqa: E731
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"], "mathtext.fontset": "stix", "font.size": 9, "axes.labelsize": 10.5, "xtick.labelsize": 8.8, "ytick.labelsize": 8.8,
                     "legend.fontsize": 8.6, "axes.linewidth": .7, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True, "xtick.major.width": .6, "ytick.major.width": .6,
                     "xtick.major.size": 3, "ytick.major.size": 3, "pdf.fonttype": 42})
AC = {1024: "#009cbb", 2048: "#2858bd", 2896: "#6342b5", 4096: "#921d89"}; MK = {1024: ("o", 3.5), 2048: ("s", 3.2), 2896: ("D", 3.1), 4096: ("x", 3.9)}
GREY = ("#b9b9b9", "#8c8c8c", "#5f5f5f"); LS = {512: (0, (1, 1.65)), 1024: (0, (3.7, 1.6)), 2048: "-"}; DA = (0, (2.6, 1.7)); CTR = (.536, .159)
TN = {"PEPS+PEPO": ("#00685c", "^", "PEPS+PEPO", 3.9, .9, 30), "PEPS": ("#2a9d78", "p", r"PEPS $D\!=\!96$", 3.7, .85, 26), "PEPO": ("#8fd0b4", "v", r"PEPO $D_O\!=\!64$", 3.7, .85, 26)}
xy = lambda R, a, b: np.array([(float(r[a]), float(r[b])) for r in R]).T  # noqa: E731
A = {c: xy([r for r in rd(H / "asoc.csv") if int(r["chi"]) == c], "Jt", "G_final_cut") for c in AC}
T = {c: xy([r for r in rd(H / "tebd.csv") if int(r["chi"]) == c], "Jt", "G") for c in LS}
S = {c: [r for r in rd(H / "omega_gamma.csv") if int(r["chi"]) == c] for c in (1024, 2048, 2896)}
Q = rd(H.parent / "figS8/peps_pepo_97.csv")
N = {"PEPS+PEPO": [r for r in Q if r["method"] == "PEPS+PEPO"], "PEPS": [r for r in Q if r["method"] == "PEPS" and r["D"] == "96" and float(r["Jt"]) < 3.1],
     "PEPO": [r for r in Q if r["method"] == "PEPO" and r["D_O"] == "64" and float(r["Jt"]) < 3.1]}


def asoc(ax, t0=-1, s=1.):
    for c, (m, ms) in MK.items():
        t, v = A[c]; k = t > t0
        if c < 4096: x = np.linspace(0, t[-1], 400); y = CubicSpline(np.r_[0, t], np.r_[0, v])(x); j = x > t0 - .4; ax.plot(x[j], y[j], color=AC[c], lw=.9, ls="-" if c < 2896 else DA, zorder=4 + c / 1024)
        ax.plot(t[k], v[k], ls="none", marker=m, ms=ms * s, mfc="white" if c < 4096 else "none", mec=AC[c], mew=.8 if c < 4096 else 1., zorder=9 + c / 1024)


fig = plt.figure(figsize=(3.4, 4.55)); a = fig.add_axes([.145, .405, .84, .425]); a.axhline(0, color=".78", lw=.6, zorder=0)
for i, c in enumerate(LS): a.plot(*T[c], color=GREY[i], ls=LS[c], lw=1.1, zorder=2)
asoc(a, s=.95)
for k, (col, m, _, ms, mew, z) in TN.items(): a.plot(*xy(N[k], "Jt", "G"), color=col, lw=.9, marker=m, ms=ms, mfc="white", mec=col, mew=mew, zorder=z)
a.set(xlim=(0, 18.6), ylim=(-.205, .262), xticks=range(0, 19, 2), yticks=[-.2, -.1, 0, .1, .2]); a.set_xlabel("$Jt$", labelpad=1); a.set_ylabel("$G(t)$", labelpad=1)
z = a.inset_axes([.325, .635, .295, .345]); z.axhline(0, color=".78", lw=.6, zorder=0); asoc(z, 9.9, .95)
z.set(xlim=(9.7, 18.5), ylim=(-.050, .0195), xticks=range(10, 19, 2), yticks=[-.04, -.02, 0]); z.set_yticklabels(["", "$-0.02$", "0"]); z.tick_params(labelsize=7.6, pad=1.5, length=2.2)
for k, (box, key, lab, tol, band, lim, ticks, dy) in enumerate((([.145, .082, .335, .222], "omega_over_J", r"$\omega/J$", r"$\pm0.7\%$", .007, (.505, .575), [.52, .54, .56], .0012),
                                                               ([.65, .082, .335, .222], "Gamma_over_J", r"$\Gamma/J$", r"$\pm7.8\%$", .078, (.135, .197), [.14, .16, .18], .0015))):
    x = fig.add_axes(box); y0 = CTR[k]; x.axhspan(y0 * (1 - band), y0 * (1 + band), color="#dcdcdc", lw=0, zorder=0)
    for c in S:
        t, y = xy(S[c], "Jt_max", key); x.plot(t, y, color=AC[c], lw=.9, ls="-" if c < 2896 else DA, zorder=3 + c / 4096)
        x.plot(t, y, ls="none", marker=MK[c][0], ms=MK[c][1] - .9, mfc="white", mec=AC[c], mew=.75, zorder=4 + c / 1024)
    x.set(xlim=(4.8, 18.6), xticks=range(6, 19, 4), ylim=lim, yticks=ticks); x.set_ylabel(lab, labelpad=2); x.set_xlabel(r"$Jt_{\max}$", labelpad=1)
    x.text(18.3, y0 * (1 + band) + dy, tol, fontsize=7.6, color=".35", ha="right", va="bottom"); fig.text(box[0], box[1] + box[3] + .004, "(b)(c)"[3 * k:3 * k + 3], fontsize=10, ha="left", va="bottom")
fig.text(.145, .833, "(a)", fontsize=10, ha="left", va="bottom"); kw = dict(loc="upper center", frameon=False, columnspacing=1.0, handletextpad=.4, borderaxespad=0)
fig.legend([Line2D([], [], color=AC[c], lw=1.2 if c < 4096 else 0, ls="-" if c < 2896 else (0, (1.9, 1.)) if c < 4096 else "none", marker=m, ms=ms + .4, mfc="white" if c < 4096 else "none", mec=AC[c], mew=.95) for c, (m, ms) in MK.items()],
           [r"ASOC $\chi\!=\!1024$", "2048", "2896", "4096"], bbox_to_anchor=(.55, .993), ncol=4, handlelength=1.5, **kw)
fig.legend([Line2D([], [], color=GREY[i], ls=LS[c], lw=1.4) for i, c in enumerate(LS)], [r"TEBD $\chi\!=\!512$", "1024", "2048"], bbox_to_anchor=(.55, .953), ncol=3, handlelength=1.9, **kw)
fig.legend([Line2D([], [], color=q[0], lw=1, marker=q[1], ms=4.3, mfc="white", mec=q[0], mew=.9) for q in TN.values()], [q[2] for q in TN.values()], bbox_to_anchor=(.55, .913), ncol=3, handlelength=1.5, **kw)
out.mkdir(parents=True, exist_ok=True); fig.savefig(out / "fig4.pdf", dpi=300); print("wrote", out / "fig4.pdf")
