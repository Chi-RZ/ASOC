"""Fig. S13(a) (figS13a.pdf), a drawing without data:
TN torus ~ A (cylinder) + B (cylinder) - O (open sheet), the 7x8 network on shaded surfaces.   python3 figS13a.py [--out DIR]
The surfaces are z-buffered images (450 dpi, inside the vector PDF); bonds follow the surface; hidden parts shine through faintly."""
import argparse
from pathlib import Path
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.collections import LineCollection
H = Path(__file__).resolve().parent
p = argparse.ArgumentParser(); p.add_argument("--out", type=Path, default=H); OUT = p.parse_args().out; OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"], "mathtext.fontset": "stix", "pdf.fonttype": 42})
NI, NJ, D, PX = 8, 7, np.pi / 180, 450 / 72; STATE, OBS, CONE, MSG, WIRE = "#2171B5", "#E6820E", "#F6B56B", "#454D57", "#4F565D"
OPS = [(3, 2), (4, 4)]; NEAR = {(i + a, j + b) for i, j in OPS for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1))}


def view(x, y, z, tilt, turn):
    """orthographic view: x, y on the page and depth (larger = nearer)"""
    x, y, z = np.broadcast_arrays(np.asarray(x, float), y, z); c, s = np.cos(turn * D), np.sin(turn * D); x, y = c * x - s * y, s * x + c * y
    c, s = np.cos(tilt * D), np.sin(tilt * D); return np.stack([x, z * c + y * s, -y * c + z * s])


def torus(i, j, R=41, r=20.5):
    u, v = (-90 + (i - 3.5) * 45) * D, (42 + (j - 3) * 360 / NJ) * D; q = R + r * np.cos(v); return view(q * np.cos(u), q * np.sin(u), r * np.sin(v), 46, 8)


def cylA(i, j, r=27, d=11.5): v = (24 + (j - 3) * 360 / NJ) * D; return view((i - 3.5) * d, -r * np.cos(v), r * np.sin(v), 5, 24)
def cylB(i, j, r=29, d=10): u = (-90 + (i - 3.5) * 45) * D; return view(r * np.cos(u), r * np.sin(u), (j - 3) * d, 26, 0)
def sheet(i, j, d=11.5): return view((i - 3.5) * d, (j - 3) * d, 0., 48, 14)


def draw(ax, f, x0, y0, ri, rj, n=3000):
    a = np.linspace(-.62, NI - .38, n) if not ri else np.linspace(0, NI, n); b = np.linspace(-.62, NJ - .38, n) if not rj else np.linspace(0, NJ, n); I, J = np.meshgrid(a, b, indexing="ij")
    P = f(I, J); h = 1e-3; N = np.cross(f(I + h, J) - f(I - h, J), f(I, J + h) - f(I, J - h), axis=0); N /= np.linalg.norm(N, axis=0); 
    back = N[2] < 0 if f in (torus, sheet) else (N[2] < 0); N = np.where(N[2] < 0, -N, N); L = np.array([-.45, .62, .64]); L /= np.linalg.norm(L); sh = np.clip(np.tensordot(L, N, 1), 0, 1); hl = np.clip(N[2] * .8 + N[1] * .45 - N[0] * .3, 0, 1)**22
    W = 80; m = int(2 * W * PX); ix = np.clip(((P[0] + W) * PX).astype(int), 0, m - 1).ravel(); iy = np.clip(((P[1] + W) * PX).astype(int), 0, m - 1).ravel(); o = np.argsort(P[2].ravel()); Z = np.full((m, m), -1e9); C = np.zeros((m, m, 4))
    t = (.84 + .19 * sh) * np.where(back, INNER[f], 1.); col = np.stack([np.clip(k * t + .10 * hl, 0, 1) for k in to_rgb("#DCE8F4")], -1).reshape(-1, 3)
    Z[iy[o], ix[o]] = P[2].ravel()[o]; C[iy[o], ix[o], :3] = col[o]; C[iy[o], ix[o], 3] = .80
    vis = lambda p: p[2] >= Z[np.clip(((p[1] + W) * PX).astype(int), 0, m - 1), np.clip(((p[0] + W) * PX).astype(int), 0, m - 1)] - 2.2
    ax.imshow(C, extent=(x0 - W, x0 + W, y0 - W, y0 + W), origin="lower", zorder=3, interpolation="antialiased", aspect="auto")
    lines = [(np.linspace(i, i + 1, 25), np.full(25, float(j))) for i in range(NI if ri else NI - 1) for j in range(NJ)] + [(np.full(25, float(i)), np.linspace(j, j + 1, 25)) for i in range(NI) for j in range(NJ if rj else NJ - 1)]
    ends = ([] if ri else [((i, j), (i + s, j)) for j in range(NJ) for i, s in ((0, -.62), (NI - 1, .62))]) + ([] if rj else [((i, j), (i, j + s)) for i in range(NI) for j, s in ((0, -.62), (NJ - 1, .62))])
    lines += [(np.linspace(p[0], q[0], 25), np.linspace(p[1], q[1], 25)) for p, q in ends]; fr, bk = [], []
    for u, v in lines:
        p = f(u, v); g = vis(p); xy = np.c_[p[0] + x0, p[1] + y0]
        for k in range(24): (fr if g[k] and g[k + 1] else bk).append(xy[k:k + 2])
    ax.add_collection(LineCollection(bk, colors=WIRE, lw=.7, zorder=2, capstyle="round")); ax.add_collection(LineCollection(fr, colors=WIRE, lw=.85, zorder=4, capstyle="round"))
    for q in [(e[1], MSG, 2.9) for e in ends] + [((i, j), OBS if (i, j) in OPS else CONE if (i, j) in NEAR else STATE, 6.2 if (i, j) in OPS else 5) for i in range(NI) for j in range(NJ)]:
        p = f(*map(float, q[0])); g = bool(vis(p)); ax.plot(p[0] + x0, p[1] + y0, "o", ms=q[2], mfc=q[1], mec="white", mew=.4 if q[2] > 3 else 0, zorder=5 if g else 2.5)


INNER = {torus: 1., cylA: .86, cylB: .86, sheet: 1.}
Wd, Ht = 497, 132
fig = plt.figure(figsize=(Wd / 72, Ht / 72)); ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off"); Y = 74; X = (67, 210, 330, 436)
for x, f, a, b in zip(X, (torus, cylA, cylB, sheet), (1, 0, 1, 0), (1, 1, 0, 0)): draw(ax, f, x, Y, a, b)
ax.set(xlim=(0, Wd), ylim=(0, Ht))
for x, s in ((143, r"$\simeq$"), (281, "+"), (379, r"$-$")): ax.text(x, Y, s, ha="center", va="center", fontsize=15, zorder=9)
for x, s in zip(X, (r"$7\times8$ torus", r"$A$", r"$B$", r"$O$")): ax.text(x, 5, s, ha="center", va="baseline", fontsize=9.5, zorder=9)
fig.savefig(OUT / "figS13a.pdf", dpi=450); print("wrote", OUT / "figS13a.pdf")
