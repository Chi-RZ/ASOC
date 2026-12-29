"""Fig. S7 (figS7.pdf), with the lattice read from files:
(a) MPS site order (snake along the lines y - x = const), (b) kick profile f_j of the lowest magnon mode,
(c) the four bond matchings of one Trotter step and the number of MPO layers each is split into.

xy97_lattice.json: site coordinates, MPS order, and for each bond [site, site, matching, MPO layer].
mode_profile.csv: f_j along the MPS order.
    python3 figS7.py [--out DIR]
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
from matplotlib.patches import FancyArrowPatch  # noqa: E402

HERE = Path(__file__).resolve().parent
p = argparse.ArgumentParser()
p.add_argument("--out", type=Path, default=HERE)
OUT = p.parse_args().out
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman"], "mathtext.fontset": "stix",
    "font.size": 8.5, "pdf.fonttype": 42,
})

# Colours of Fig. S9: path, nodes, end labels; matching colours from its layer palette
PATH, NODE, BOX = "#12699a", "#103c56", "#163343"
MCOL = {"S0": "#0072b2", "S1": "#d55e00", "L0": "#009e73", "L1": "#8e3b9e"}   # high contrast: vertical blue/vermilion, horizontal green/purple

lat = json.loads((HERE / "xy97_lattice.json").read_text())
XY = np.array(lat["sites"], float)
order = lat["mps_order"]
f = np.zeros(len(order))                        # lowest nonzero mode, odd under x <-> y, sum f_j^2 = 1
with (HERE / "mode_profile.csv").open() as fh:
    for r in csv.DictReader(fh):
        f[order[int(r["mps_position"])]] = float(r["f_j"])


def lattice_bonds(ax, **kw):
    for i, j, _, _ in lat["bonds"]:
        ax.plot(*XY[[i, j]].T, **kw)


PANEL = []


def frame(ax, title):
    ax.set_aspect("equal")
    ax.set_xlim(XY[:, 0].min() - 1.0, XY[:, 0].max() + 1.0)
    ax.set_ylim(XY[:, 1].min() - 1.0, XY[:, 1].max() + 1.0)
    ax.axis("off")
    ax.set_anchor("S")                                # bottoms aligned: the titles sit on one line
    ax.text(.5, -.03, title, transform=ax.transAxes, ha="center", va="top", fontsize=9)


def label_box(ax, s, text, dx, dy):
    x, y = XY[s]
    ax.text(x + dx, y + dy, text, ha="center", va="center", color="white", fontsize=7.5, zorder=6,
            bbox=dict(boxstyle="round,pad=0.22", fc=BOX, ec="none"))


fig, axs = plt.subplots(1, 3, figsize=(7.0, 3.25), gridspec_kw=dict(wspace=0.02, left=0.0, right=1.0, top=0.97, bottom=0.12,
                                                                    width_ratios=[1, 1, 1.38]))

# (a) MPS order
ax = axs[0]
lattice_bonds(ax, color=".86", lw=.5, zorder=0)
P = XY[order]
ax.plot(*P.T, color=PATH, lw=1.0, zorder=2)
for k in range(len(order) - 1):                  # arrows in the middle of the long runs
    a, b = P[k], P[k + 1]
    if np.hypot(*(b - a)) < 1.5 and k % 4 == 2:
        ax.add_patch(FancyArrowPatch(a, a + 0.6 * (b - a), arrowstyle="-|>", mutation_scale=6.5, color=PATH, lw=0, zorder=3))
ax.scatter(*XY.T, s=6, color=NODE, zorder=4, lw=0)
label_box(ax, order[0], "1", 0.8, -0.6)
label_box(ax, order[-1], "97", -0.85, 0.55)
frame(ax, "MPS order")
PANEL.append((ax, "(a)"))

# (b) kick profile
ax = axs[1]
lattice_bonds(ax, color=".80", lw=.5, zorder=0)
lim = np.abs(f).max()
sc = ax.scatter(*XY.T, c=f, s=22, cmap="RdBu_r", norm=TwoSlopeNorm(0, -lim, lim), edgecolors=".25", linewidths=.3, zorder=3)
frame(ax, r"Mode profile $f_j$")
PANEL.append((ax, "(b)"))
cax = ax.inset_axes([.03, .13, .27, .03])            # colour bar drawn as an image on exactly the axes box
cax.imshow(np.linspace(-lim, lim, 256)[None, :], extent=(-lim, lim, 0, 1), aspect="auto", cmap="RdBu_r",
           norm=TwoSlopeNorm(0, -lim, lim), interpolation="nearest")
cax.set_xlim(-lim, lim); cax.set_ylim(0, 1)
cax.set_yticks([]); cax.set_xticks([-0.1, 0, 0.1]); cax.set_xticklabels(["$-0.1$", "0", "0.1"])
cax.tick_params(labelsize=7.5, length=2, pad=1.5, width=.5)
for sp in cax.spines.values():
    sp.set_linewidth(.5)

# (c) MPO layers of one Trotter step: colour = bond group, number = position of the layer in the step (first half;
# the second half repeats the layers of L0, S1 and S0 in the same order)
ax = axs[2]
grp = {frozenset((i, j)): c for i, j, c, _ in lat["bonds"]}
lay = {frozenset((i, j)): k for i, j, _, k in lat["bonds"]}
first = sorted(set(lay.values()))
assert first == list(range(1, 18)), first
rng = {}
for e, k in lay.items():
    rng.setdefault(grp[e], set()).add(k)
from matplotlib.colors import to_rgb  # noqa: E402


def shade(c, k):
    """layer k of group c: from a light tint (first layer) to a dark shade (last layer) of the group's hue"""
    ks = sorted(rng[c])
    x = ks.index(k) / (len(ks) - 1)                     # 0 first layer .. 1 last layer
    base = np.array(to_rgb(MCOL[c]))
    light, dark = base + 0.45 * (1 - base), 0.68 * base  # tint toward white / shade toward black
    return tuple(light + x * (dark - light))


for e, k in lay.items():
    i, j = tuple(e)
    c = grp[e]
    col = shade(c, k)
    ax.plot(*XY[[i, j]].T, color=col, lw=1.3, solid_capstyle="butt", zorder=2)
    mx, my = XY[[i, j]].mean(0)
    ax.text(mx, my, str(k), ha="center", va="center", fontsize=5.8, fontweight="bold", color=col, zorder=5,
            bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none"))
ax.scatter(*XY.T, s=4, color=NODE, zorder=4, lw=0)
frame(ax, "MPO layers of one Trotter step")
PANEL.append((ax, "(c)"))
labels = {"S0": r"$y$ even", "S1": r"$y$ odd", "L0": r"$x$ even", "L1": r"$x$ odd"}
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
hs = [tuple(Line2D([], [], color=shade(c, k), lw=2.6, solid_capstyle="butt") for k in sorted(rng[c]))
      for c in ("S0", "S1", "L0", "L1")]
ls = [f"${c[0]}_{c[1]}$: layers {min(rng[c])}–{max(rng[c])}" for c in ("S0", "S1", "L0", "L1")]
ax.legend(hs, ls, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False, fontsize=7.8,
          handlelength=2.2, handletextpad=.4, labelspacing=.3, columnspacing=1.0, borderpad=0,
          handler_map={tuple: HandlerTuple(ndivide=None, pad=0)})

fig.canvas.draw()
top = max(a.get_position().y1 for a, _ in PANEL)
for a, lab in PANEL:                                  # panel labels on one line at the top
    fig.text(a.get_position().x0 + .005, top, lab, va="top", fontsize=9)
fig.savefig(OUT / "figS7.pdf", bbox_inches="tight", pad_inches=0.02)
print("wrote", OUT / "figS7.pdf")
