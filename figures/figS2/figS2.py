"""Fig. S2 (figs/figS2.pdf). Midpoint and magnetization errors in the 12-site Ising chain.

Reads the CSV files beside this script.
    python3 figS2.py [--out DIR]
"""
import argparse
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import paper_style as ps


def midpoint(chi):
    """Panel (a): {T: row} with columns ASOC_rho, ASOC_O, DM_rho, DM_O at one bond."""
    with (HERE / "figS2a_midpoint_errors.csv").open() as stream:
        return {float(r["T"]): r for r in csv.DictReader(stream) if r["chi"] == str(chi)}


def split(method, chi):
    """Panel (b): {T: {'mixed_diag': eps_diag, 'mixed_off': eps_off}} for one method."""
    with (HERE / "figS2b_error_split_chi8.csv").open() as stream:
        return {float(r["T"]): {"mixed_diag": r["eps_diag"], "mixed_off": r["eps_off"]}
                for r in csv.DictReader(stream) if r["method"] == method and r["chi"] == str(chi)}


def plot():
    ps.apply()
    mpl.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "axes.labelpad": 1.9, "legend.fontsize": 7.6, "savefig.bbox": None,
    })
    fig = plt.figure(figsize=(ps.PAGEW, 2.48))
    axes = [fig.add_axes((left, .165, .417, .744)) for left in (.068, .574)]
    blue, gold = "#197BB7", "#D08B1D"
    mid = {chi: midpoint(chi) for chi in (8, 16)}
    times = sorted(mid[8])
    assert times == list(range(2, 41, 2))
    assert sorted(mid[16]) == times

    def draw(ax, data, key, text, col, marker, dashed):
        ax.plot(times, [float(data[t][key]) for t in times], label=text,
                color=col, marker=marker, ms=2.9, mew=.62, lw=.92,
                mfc="white" if dashed else col, ls=(0, (2.25, 1.45)) if dashed else "-")

    a, b = axes
    # A two-column key identifies both bonds without repeating the four labels.
    for col, (chi, sym, colors) in enumerate([(8, "o", ("#65ADDA", "#E9B55B")),
                                              (16, "s", ("#10659C", "#BC680C"))]):
        x = .555 + .235*col
        a.text(x, .536, rf"$\chi={chi}$", transform=a.transAxes,
               ha="center", va="center", fontsize=mpl.rcParams["legend.fontsize"])
        for i, (name, part) in enumerate([("ASOC","rho"), ("ASOC","O"),
                                          ("DM","rho"), ("DM","O")]):
            y = .439 - .103*i
            color = colors[i//2]
            style = dict(color=color, marker=sym, ms=2.7, mew=.6, lw=.86,
                         mfc="white" if part=="O" else color,
                         ls=(0,(2.15,1.45)) if part=="O" else "-")
            a.plot(times, [float(mid[chi][t][name+"_"+part]) for t in times],
                   markevery=(col, 2), **style)
            a.plot([x-.07,x,x+.07], [y]*3, transform=a.transAxes, markevery=[1], **style)
            if col==1:
                a.text(.222, y, name + (r" $\rho$" if part=="rho" else r" $O$"),
                       fontsize=mpl.rcParams["legend.fontsize"], transform=a.transAxes, ha="left", va="center")
    a.set(ylim=(-.055, 1.3), yticks=[0, .4, .8, 1.2], ylabel="Relative Frobenius error")
    asoc = split("ASOC", 8)
    dm = split("sum", 8)
    b.axhline(0, color=".65", lw=.5)
    for data, name, col, mark in [(asoc, "ASOC", blue, "o"), (dm, "sum", gold, "s")]:
        draw(b, data, "mixed_diag", name+" diag.", col, mark, False)
        draw(b, data, "mixed_off", name+" off", col, mark, True)
    b.set(ylim=(-.45, .51), yticks=[-.4, -.2, 0, .2, .4])
    b.set_ylabel(r"$\epsilon(T)$")
    b.text(.045, .925, r"$\chi=8$", transform=b.transAxes, ha="left", va="center")
    for ax, panel in zip(axes, "ab"):
        ax.set(xlim=(0, 41), xticks=[0, 10, 20, 30, 40], xlabel=r"$T$")
        ax.tick_params(pad=2, length=2.5, width=.6, top=True, right=True)
        ax.set_title(f"({panel})", loc="left", pad=3)
        if ax is not a:
            ax.legend(loc="upper right", ncol=2, handlelength=1.42, handletextpad=.37,
                      borderaxespad=.55, borderpad=0, columnspacing=.9, labelspacing=.22)
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE)
    out = parser.parse_args().out
    out.mkdir(exist_ok=True, parents=True)
    fig = plot()
    fig.savefig(out/"figS2.pdf")
