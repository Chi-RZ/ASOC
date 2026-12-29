"""Snake MPS order and MPO layers of one Trotter step, for Figs. S3 and S9.

Drawing helpers. The order and the gate groups
(``snake_order`` and ``_regroup`` at two gate lines per MPS bond) are read from
snake_layers.json in this folder; tests/test_figure_layouts.py checks them against
what the asoc package builds.
"""
from __future__ import annotations

import json
from itertools import groupby
from pathlib import Path

from matplotlib.collections import LineCollection

LAYOUT = json.loads((Path(__file__).resolve().parent / "snake_layers.json").read_text())


def _frozen(name):
    d = LAYOUT[name]
    order = [tuple(q) for q in d["order"]]
    groups = [{"gates": [(tuple(u), tuple(v), theta) for u, v, theta in g]} for g in d["groups"]]
    return order, groups, tuple(d["shape"]), d["pbc"]


def groups_open():
    return _frozen("open")


def groups_torus():
    return _frozen("torus")


def max_lines(order, gates):
    pos = {q: i for i, q in enumerate(order)}
    return max(sum(1 for u, v, _ in gates if min(pos[u], pos[v]) <= j < max(pos[u], pos[v]))
               for j in range(len(order) - 1))


def draw_order(path, order, shape):
    Lx, Ly = shape
    xs, ys = zip(*order)
    blue, ink = "#126999", "#113951"
    assert len(set(order)) == Lx * Ly == len(order)
    assert all(abs(x-u)+abs(y-v)==1 for (x,y),(u,v) in zip(order,order[1:]))
    path.plot(xs, ys, color=blue, lw=1.13, zorder=1, solid_joinstyle="round")
    path.scatter(xs, ys, s=6, color=ink, zorder=2)
    for (x, y), (u, v) in zip(order, order[1:]):
        if u != x or min(y,v) == Ly//2 - 1:
            path.scatter([(x+u)/2], [(y+v)/2], marker=">" if u != x else ("^" if v>y else "v"),
                         s=19, color=blue, linewidths=0, zorder=3)
    for idx in [0, len(order)-1]:
        x, y = order[idx]
        path.text(x, y, str(idx+1), ha="center", va="center", fontsize=7.2, color="white",
                  bbox=dict(boxstyle="round,pad=0.18", facecolor=ink, edgecolor="none"), zorder=4)
    path.set_aspect("equal")
    path.set_xlim(-.7, Lx-.3)
    path.set_ylim(-.5, Ly-.5)
    path.axis("off")
    path.set_title("MPS order", fontsize=10, pad=4)


# Labels identify the layers without relying on color.
PALETTE = ["#0076AB", "#B96332", "#167F70", "#875995", "#976E16", "#627590",
           "#A24664", "#46757D"]


# Fractions of a bond. Repeating at each site keeps the dashes clear of the dots.
OPEN_STYLES = {
    1: (1.95, [(0, 1)]),
    2: (1.65, [(0, .40), (.60, 1)]),
    3: (1.55, [(0, .21), (.37, .63), (.79, 1)]),
    4: (1.6, [(.17, .24), (.39, .83)]),
    5: (1.55, [(.20, .23), (.485, .515), (.77, .80)]),
    6: (.91, [(0, 1)]),
}


def draw_layers(ax, order, groups, shape, pbc):
    """Label runs of parallel gates on a single lattice. Stubs are periodic bonds."""
    Lx, Ly = shape
    layers = {frozenset((u, v)): k for k, group in enumerate(groups, 1)
              for u, v, _ in group["gates"]}
    def color(k):
        return PALETTE[(k - 1) % len(PALETTE)]

    def number(x, y, k, inline=False):
        bg = dict(boxstyle="round,pad=.04", fc="white", ec="none") if inline else None
        ax.text(x, y, str(k), va="center", ha="center", color=color(k), fontsize=9.2,
                fontweight="bold", zorder=5, bbox=bg)

    for horizontal in (True, False):
        lines, length = (Ly, Lx) if horizontal else (Lx, Ly)
        for row in range(lines):
            def xy(t):
                return (t, row) if horizontal else (row, t)

            seq = [layers[frozenset((xy(i), xy(i+1)))] for i in range(length-1)]
            for layer, run in groupby(range(length-1), key=seq.__getitem__):
                edges = list(run)
                lo, hi = edges[0], edges[-1]+1
                if pbc:
                    ax.plot(*zip(xy(lo), xy(hi)), color=color(layer), lw=1.58, zorder=1)
                else:
                    lw, pattern = OPEN_STYLES.get(layer, (1.58, [(0, 1)]))
                    segments = [(xy(i+a), xy(i+b)) for i in edges for a, b in pattern]
                    ax.add_collection(LineCollection(segments, colors=color(layer), linewidths=lw,
                                                     capstyle="round" if layer in (4, 5) else "butt",
                                                     zorder=1))
                if not pbc and lo == 0 and hi == length-1:
                    number(*xy(-.72 if horizontal else length-.23), layer)
                else:
                    middle = (lo + hi - 1)//2 + .5
                    number(*xy(middle), layer, inline=True)
            if pbc:
                k = layers[frozenset((xy(0), xy(length-1)))]
                for end, tip in [(0, -.50), (length-1, length-.50)]:
                    ax.plot(*zip(xy(end), xy(tip)), color=color(k), lw=1.6, zorder=1)
                number(*xy(-.91 if horizontal else length-.05), k)
    ax.scatter(*zip(*order), s=6.1, linewidths=0, color="#163343", zorder=3)
    ax.set_aspect("equal")
    ax.set_xlim((-1.26, Lx-.36) if pbc else (-1.15, Lx-.58))
    ax.set_ylim((-.66, Ly+.35) if pbc else (-.42, Ly+.16))
    ax.axis("off")
    ax.set_title("$ZZ$ gates by MPO layer", fontsize=10, pad=4)
