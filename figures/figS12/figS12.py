"""Fig. S12 (figs/figS12.pdf): how far the snake-MPS proposal is from the sampled torus PEPS, 7x8 instance.

Reads peps_sampled.csv next to this script.
Left: KL(target||proposal) in nats.
Right: ESS / N with N = 500 draws. States at Jt <= 1.25 are the same for D = 32 and 48, so those
points stand for both.

    python3 figS12.py [--out DIR]       # writes DIR/figS12.pdf (default DIR: this folder)
"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
import paper_style as ps  # noqa: E402

p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
p.add_argument("--out", type=Path, default=here)
a = p.parse_args()
a.out.mkdir(parents=True, exist_ok=True)

# ---- data
N = 500
rows = defaultdict(list)
with (here / "peps_sampled.csv").open() as f:
    for r in csv.DictReader(f):
        if r["KL_target_proposal"]:
            rows[r["series"]].append((float(r["Jt"]), float(r["KL_target_proposal"]), float(r["ESS"])))
# ---- end of data loading
PEPS = ("#70C7A8", "#159579")  # D = 48 lighter, D = 32 darker
style = {"PEPS_D32": dict(color=PEPS[1], marker="D", label=r"$D\!=\!32$"),
         "PEPS_D48": dict(color=PEPS[0], marker="D", label=r"$D\!=\!48$")}

ps.apply()
plt.rcParams.update({"font.size": 7.52, "axes.labelsize": 7.52, "xtick.labelsize": 7.1, "ytick.labelsize": 7.1})
# Keep the published axes fixed as the text size changes.
width, height = 241.67952, 129.28175
fig = plt.figure(figsize=(width / 72, height / 72))
ax, bx = [fig.add_axes((x / width, 26.19 / height, 84.04796 / width, 90.90812 / height))
          for x in (34.2525, 156.19156)]
plt.rcParams['savefig.bbox'] = None
for key in ("PEPS_D32", "PEPS_D48"):
    t, kpq, ess = zip(*sorted(rows[key]))
    st = style[key]
    ax.plot(t, kpq, "-", color=st["color"], marker=st["marker"], ms=2.6, mew=.55, lw=1, label=st["label"])
    bx.plot(t, [e / N for e in ess], "-", color=st["color"], marker=st["marker"], ms=2.6, mew=.55, lw=1)
ax.set(xlabel=r"$Jt$", ylabel=r"$D_{\rm KL}(p\Vert q)$", xlim=(0, 2.4), ylim=(-.035, 1.05))
bx.set(xlabel=r"$Jt$", ylabel=r"ESS$/N$", xlim=(0, 2.4), ylim=(0, 1.05))
ax.legend(frameon=False, fontsize=6.35, handlelength=1.6, loc="upper left")
for x, lab in ((ax, "(a)"), (bx, "(b)")):
    x.annotate(lab, xy=(0, 1), xycoords="axes fraction", xytext=(0, 2.2),
               textcoords="offset points", ha="left", va="bottom")
ax.set_yticks([0, .25, .5, .75, 1])
bx.set_yticks([0, .25, .5, .75, 1])
fig.savefig(a.out / "figS12.pdf")
print("wrote", a.out / "figS12.pdf")
