"""Fig. 5 of the paper (figs/fig5.pdf): 7x8 Ising torus, <Z_tot^2> against Jt.

Reads the CSV files next to this script; the orange chi -> infinity points are fitted here from
asoc_final_cut.csv.

    python3 fig5.py [--out DIR]

writes DIR/fig5.pdf and DIR/asoc_extrapolation.csv (default DIR: this folder).
Needs numpy, scipy, matplotlib (the paper's PDF was drawn with matplotlib 3.10.8).
"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.legend_handler import HandlerTuple
from scipy.optimize import minimize_scalar

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))                # paper_style.py
import paper_style as ps  # noqa: E402


# ----------------------------------------------------------------------------------------
# chi -> infinity fit
def fit_bond_power(bonds, values):
    """Equal-weight power fit, including the plateau limit p -> infinity."""
    chi = np.asarray(bonds, dtype=float)
    y = np.asarray(values, dtype=float)
    if len(y) < 3:
        return None
    doublings = np.log2(chi / chi[0])
    centered = y - y[0]

    def regression(ratio):
        # ratio = 2**(-p). This basis stays well conditioned as p tends to zero.
        if ratio == 1:
            shape = doublings
        elif ratio == 0:
            shape = (doublings > 0).astype(float)
        else:
            shape = -np.expm1(np.log(ratio) * doublings) / (1 - ratio)
        design = np.column_stack((np.ones_like(shape), shape))
        offset, slope = np.linalg.lstsq(design, centered, rcond=None)[0]
        error = centered - offset - slope * shape
        return error @ error, offset, slope

    result = minimize_scalar(lambda ratio: regression(ratio)[0], bounds=(0, 1),
                             method="bounded", options={"xatol": 1e-12})
    if not result.success:
        return None
    # Raw points may fluctuate about a plateau. At ratio zero the smallest
    # bond fits independently and all larger bonds have a common prediction.
    plateau_error = regression(0)[0]
    log_error = regression(1)[0]
    if plateau_error <= min(result.fun, log_error):
        limit = np.mean(y[1:])
        return limit, y[0] - limit, np.inf
    if result.fun >= log_error:
        return None
    ratio = result.x
    _, offset, slope = regression(ratio)
    amplitude = -slope / (1 - ratio)
    return y[0] + offset - amplitude, amplitude, -np.log2(ratio)


def jackknife_bond_power(bonds, values):
    """Full fit and its leave-one-out jackknife error over the bonds.

    Refits ``fit_bond_power`` with each bond dropped in turn; with the n admissible
    refits theta_i, sigma = sqrt((n - 1) / n * sum (theta_i - mean theta)^2).
    Returns (limit of the full fit, sigma, n), or None when the full fit is not
    admissible or fewer than two refits are.
    """
    full = fit_bond_power(bonds, values)
    if full is None:
        return None
    thetas = []
    for i in range(len(bonds)):
        r = fit_bond_power([b for j, b in enumerate(bonds) if j != i],
                           [v for j, v in enumerate(values) if j != i])
        if r is not None:
            thetas.append(r[0])
    if len(thetas) < 2:
        return None
    t = np.asarray(thetas)
    n = len(t)
    return full[0], float(np.sqrt((n - 1) / n * ((t - t.mean()) ** 2).sum())), n
# ----------------------------------------------------------------------------------------


p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--out", type=Path, default=HERE)
a = p.parse_args()

# ---- data
BONDS = (256, 512, 1024, 2048, 4096)
series = defaultdict(list)          # key -> [(Jt, value, error)]
with (HERE / "asoc_final_cut.csv").open() as f:
    for row in csv.DictReader(f):
        series[row["chi"]].append((float(row["Jt"]), float(row["value_final_cut"]), 0.0))
with (HERE / "peps_sampled.csv").open() as f:
    pr = list(csv.DictReader(f))
# ---- end of data loading


def values(key):
    return np.array(sorted(series[key])).T


ASOC = ps.ASOC
PEPS = ("#7021AD", "#138362")
COMBINED = "#C46A0A"
POWER_FIT = "#C46A0A"

ps.apply()
plt.rcParams.update({"font.size": 8.5, "axes.labelsize": 9.5, "xtick.labelsize": 8.2,
                     "ytick.labelsize": 8.2, "legend.fontsize": 7.3, "xtick.top": False,
                     "ytick.right": False, "axes.linewidth": .65})
LEG = 8.2
MS, MS_IN, SYM = 2.6, 2.0, 3.5      # ASOC dots in the panel and the inset; other methods' symbols


def marker(bond, size):
    """Bond 2048: filled square, half side .92 r; 4096: cross of half width 1.15 r and
    line width .8; the smaller bonds: dots of radius r = size / 2 (shapes_figs24.py)."""
    if bond == 2048:
        return dict(marker="s", ms=.92 * size, mew=0)
    if bond == 4096:
        return dict(marker="x", ms=1.15 * size, mew=.8, mec=ASOC[bond])
    return dict(marker="o", ms=size, mew=0)


def panel_with_inset(height, rect, top):
    fig, ax = plt.subplots(figsize=(ps.COLW, height))
    fig.subplots_adjust(left=.155, right=.97, bottom=.4 / height, top=top)
    ax.grid(False)
    ax.tick_params(pad=2, length=2.5, width=.65)
    bx = ax.inset_axes(rect)
    bx.grid(False)
    bx.tick_params(labelsize=6.8, pad=1.3, length=2, width=.55)
    bx.xaxis.label.set_size(7.2)
    bx.yaxis.label.set_size(7.2)
    return fig, ax, bx


def nan_gaps(t, v, step):
    gap = np.where(np.diff(t) > step)[0] + 1
    return np.insert(t, gap, np.nan), np.insert(v, gap, np.nan)


arms = {b: {round(t, 6): v for t, v, _ in series[str(b)]} for b in BONDS}
fits = {}
full_fits = {}
for time in sorted(arms[4096]):
    avail = [b for b in BONDS if time in arms[b]]
    jk = jackknife_bond_power(avail, [arms[b][time] for b in avail])
    if jk is None:
        raise ValueError(f"No valid ASOC extrapolation at Jt={time}")
    fits[time] = (jk[0], jk[0] - jk[1], jk[0] + jk[1])
    full_fits[time] = (fit_bond_power(avail, [arms[b][time] for b in avail]), jk[2], len(avail))

fig, ax, bx = panel_with_inset(3.1, [.525, .53, .45, .43], .81)
for bond in BONDS:
    t, v, _ = values(str(bond))
    tx, vx = nan_gaps(t, v, .251)
    ax.plot(tx, vx, "-", color=ASOC[bond], lw=.85, zorder=3, **marker(bond, MS),
            label=rf"ASOC $\chi={bond}$" if bond == 256 else str(bond))
    if bond >= 1024:
        bx.plot(tx, vx, "-", color=ASOC[bond], lw=.75, zorder=3, **marker(bond, MS_IN))
peps_label = r"PEPS $D\!=\!32,48$"
hs = []
# PEPS points at their sample times; the smaller D = 32 marker has a white edge, as in Fig. 2
for key, col, face, size, edge, width in (
    ("PEPS_D32", PEPS[1], PEPS[1], 3.1, "white", .58),
    ("PEPS_D48", PEPS[0], "none", 4.9, PEPS[0], .96),
):
    r = [x for x in pr if x["series"] == key]
    h = ax.errorbar([float(x["Jt"]) for x in r], [float(x["value"]) for x in r],
                    yerr=[float(x["error"]) for x in r],
                    fmt="D", color=col, mfc=face, ms=size,
                    mec=edge, mew=width, lw=.6, capsize=1, zorder=7)
    for cap in h[1]:
        cap.set_markeredgewidth(.6)
    hs.append(h)
ft = np.array(sorted(fits))
c = np.array([fits[x][0] for x in ft])
yerr = [c - [fits[x][1] for x in ft], [fits[x][2] for x in ft] - c]
ax.errorbar(ft, c, yerr=yerr, fmt="s", color=POWER_FIT, ms=SYM, mew=.6, lw=.7, capsize=1, zorder=6,
            label=r"ASOC $\chi\to\infty$")
bx.errorbar(ft, c, yerr=yerr, fmt="s", color=POWER_FIT, ms=MS_IN + .4, mew=.5, lw=.6, capsize=.8, zorder=6)
ax.set(xlabel="$Jt$", ylabel=r"$\langle Z_{\rm tot}^2\rangle$", xlim=(0, 6.15), ylim=(0, .6),
       yticks=[0, .1, .2, .3, .4, .5, .6], xticks=np.arange(7))
bx.set(xlim=(1.94, 6.1), ylim=(.15, .30), xticks=[2, 4, 6], yticks=[.15, .2, .25, .3])
h, l = ax.get_legend_handles_labels()
keyed = dict(zip(l, h))
keyed[peps_label] = tuple(hs)
first = [r"ASOC $\chi=256$", "512", "1024", "2048", "4096"]
rest = [peps_label, r"ASOC $\chi\to\infty$"]
fig.legend([keyed[x] for x in first], first, loc="lower center", bbox_to_anchor=(.55, .896),
           ncol=5, frameon=False, handlelength=1.3, columnspacing=.55, handletextpad=.3,
           borderaxespad=0, fontsize=LEG, markerscale=1.1)
fig.legend([keyed[x] for x in rest], rest, loc="lower center", bbox_to_anchor=(.55, .84),
           ncol=len(rest), frameon=False, handlelength=1.6, columnspacing=.6, handletextpad=.44,
           borderaxespad=0, labelspacing=.25, fontsize=LEG, markerscale=1.1,
           handler_map={tuple: HandlerTuple(ndivide=1),
                        keyed[peps_label]: HandlerTuple(ndivide=2, pad=.35)})
a.out.mkdir(parents=True, exist_ok=True)
fig.savefig(a.out / "fig5.pdf")
with (a.out / "asoc_extrapolation.csv").open("w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["Jt", "m_inf", "jackknife_error", "a", "p", "bonds_in_fit", "jackknife_refits"])
    for x in ft:
        (m, amp, pw), n_jk, n_b = full_fits[x]
        w.writerow([f"{x:g}", f"{fits[x][0]:.6f}", f"{fits[x][0] - fits[x][1]:.6f}",
                    f"{amp:.6g}", f"{pw:.6g}", n_b, n_jk])
print("wrote", a.out / "fig5.pdf")
