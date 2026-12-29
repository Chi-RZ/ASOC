"""Fig. S10 of the paper (figs/figS10.pdf): the fits in the bond dimension behind the
extrapolated points of Fig. 5, on the 7x8 torus at Jt = 3, 5, 6.

Reads asoc_final_cut.csv next to this script; the fit functions are those of ../fig5/fig5.py.

    python3 figS10.py [--out DIR]       # writes DIR/figS10.pdf (default DIR: this folder)
"""
import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))                # paper_style.py
import paper_style as ps  # noqa: E402


# chi -> infinity fit, the same functions as in ../fig5/fig5.py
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


p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--out", type=Path, default=HERE)
out = p.parse_args().out
out.mkdir(parents=True, exist_ok=True)

# ---- data
times = (3, 5, 6)
bonds = (256, 512, 1024, 2048, 4096)
with (HERE / "asoc_final_cut.csv").open() as f:
    points = {(float(r["Jt"]), int(r["chi"])): float(r["value_final_cut"]) for r in csv.DictReader(f)}
# ---- end of data loading

ps.apply()
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9.5, "xtick.labelsize": 8.5,
                     "ytick.labelsize": 8.5, "xtick.top": False, "ytick.right": False,
                     "axes.linewidth": .65, "savefig.bbox": None})
fig, axes = plt.subplots(1, 3, sharey=True, figsize=(ps.PAGEW, 1.93))
fig.subplots_adjust(left=.092, right=.994, bottom=.215, top=.809, wspace=.087)
x = 1000 / np.array(bonds)
u = np.unique(np.r_[x, x[0]*np.linspace(0, 1, 701)**4])
for ax, t, letter in zip(axes, times, "abc"):
    y = [points[t, b] for b in bonds]
    limit, a, p = fit_bond_power(bonds, y)
    mean, err, n = jackknife_bond_power(bonds, y)
    assert n == 5 and np.isclose(mean, limit)
    full = limit + a*(u/x[0])**p
    refits = []
    for j, b in enumerate(bonds):
        keep = bonds[:j]+bonds[j+1:]
        m, amp, exponent = fit_bond_power(keep, y[:j]+y[j+1:])
        refits.append(m + amp*(u*min(keep)/1000)**exponent)
    se = np.std(refits, axis=0)*np.sqrt(n-1)
    np.testing.assert_allclose(se[0], err, rtol=1e-12)
    print(f"Jt={t}: {limit:.8f} +/- {err:.8f}; omitting 4096: {refits[-1][0]:.8f}")
    zoom = ax.inset_axes([.415, .547, .54, .402])
    zoom.set(xlim=(-.009, .26), ylim=(.18, .29), xticks=[0,.12,.24],
             xticklabels=['0','0.12','0.24'], yticks=[.20,.24,.28])
    zoom.tick_params(pad=1.6, length=1.8, width=.45, labelsize=7.25)
    for spine in zoom.spines.values():
        spine.set_linewidth(.5)
    for panel in (ax, zoom):
        for j, b in enumerate(bonds):
            mask = u <= (x[0] if j else x[1])
            panel.plot(u[mask], refits[j][mask], color=ps.ASOC[b], lw=.83,
                       label=(rf"Omit $\chi={b}$" if j==0 else str(b)))
        panel.plot(u, full, lw=.96, color="#222733",label="Full fit")
    ax.plot(x, y, 'o', ms=3.55, mew=.7, mfc='white', mec='#222733', zorder=6)
    ax.errorbar(0, limit, yerr=err, fmt='s', ms=3.25, mew=.85, lw=.94,
                capsize=2.7, color='#C46A0A', zorder=5)
    ax.set(xlim=(-.225, 4.1), ylim=(.10,.29), xticks=range(5), yticks=[.10,.15,.20,.25])
    ax.tick_params(pad=2.2, length=2.7, width=.65)
    ax.annotate(rf"({letter})  $Jt={t}$", xy=(0,1), xycoords="axes fraction",
                xytext=(0,2.5), textcoords="offset points", va="bottom")
axes[0].set_ylabel(r"$\langle Z_{\rm tot}^2\rangle$", labelpad=3)
axes[1].set_xlabel(r"$10^3/\chi$", labelpad=1.8)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles[-1:]+handles[:-1], labels[-1:]+labels[:-1], loc="upper center",
           ncol=6, bbox_to_anchor=(.535,1.018), handlelength=1.7, handletextpad=.38,
           columnspacing=1.05, borderaxespad=.12, fontsize=8.7)
fig.savefig(out / "figS10.pdf")
print("wrote", out / "figS10.pdf")
