"""Fig. 6 (figs/fig6.pdf): the mixed-field Ising chain. (a) ASOC on L = 30 to T = 40
against the exact curve, with the rms errors of ASOC and the sum formula per bond (inset);
(b) the energy-diagonal weight of the state and the operator along the cut at T = 40 (L = 12,
chi = 16), two-sided (solid) and one-sided (dashed); (c) the diagonal and off-diagonal parts of
the magnetization error of ASOC and the sum formula (L = 12, chi = 16).

Reads the CSV files beside this script. Also writes chain_analysis_rms.csv (chi, ASOC_rms, sum_rms).
    python3 fig6.py [--out DIR]
"""
from pathlib import Path
import argparse
import csv
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
CHI_C = 16


def split_rows(method):
    """Panel (c): {T: {'mixed_diag': eps_diag, 'mixed_off': eps_off}} for one method at chi = 16."""
    with (HERE/'fig6c_error_split_chi16.csv').open() as stream:
        return {float(r['T']): {'mixed_diag': r['eps_diag'], 'mixed_off': r['eps_off']}
                for r in csv.DictReader(stream) if r['method'] == method and r['chi'] == str(CHI_C)}


SPLIT = {'ASOC': split_rows('ASOC'), 'sum': split_rows('sum')}
T_C = np.arange(2., 40.01, 2.)
sys.path.insert(0, str(HERE.parent))
import paper_style as ps  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('--out', type=Path, default=HERE)
args = p.parse_args()
out = args.out
out.mkdir(parents=True, exist_ok=True)

# Panel (a): series exact / ASOC / sum keyed by (series, chi).
data = defaultdict(list)
with (HERE/'fig6a_L30_magnetization.csv').open() as f:
    for row in csv.DictReader(f):
        data[row['series'], row['chi']].append((float(row['T']), float(row['X_c'])))


def get(series, chi=''):
    return np.array(data[series, str(chi)]).T


BLUE = {16: "#8EC9E8", 32: "#51A6D8", 64: "#197BB7", 128: "#12538F"}
CP = {"asoc": "#197BB7", "tebd": "#159579", "op": "#935DA9",
      "sum": "#D08B1D", "prod": "#D45536", "pe": "#96999C"}

targets = np.arange(.5, 40.01, .5)
t, exact = get('exact')
ii = np.searchsorted(t.round(4), targets)
np.testing.assert_allclose(t[ii], targets)
ref = exact[ii]
runs = {}
for chi in BLUE:
    ts, runs[chi] = get('ASOC', chi)
    np.testing.assert_allclose(ts, targets)
errors = np.array(list(runs.values()))-ref
rms = np.mean(errors**2, axis=1)**.5
sumrms = np.full(len(BLUE), np.nan)
for i, chi in enumerate(BLUE):
    tk, y = get('sum', chi)
    np.testing.assert_allclose(tk, targets)
    sumrms[i] = np.sqrt(np.mean((y-ref)**2))
np.savetxt(out/'chain_analysis_rms.csv', np.c_[list(BLUE), rms, sumrms], delimiter=',', header='chi,ASOC_rms,sum_rms', comments='')
print('sum RMS', sumrms)
print('ASOC RMS', rms)
ps.apply()
plt.rcParams.update({'font.size':8,'axes.labelsize':8.6,'axes.labelpad':1.2,'axes.linewidth':.65,'legend.frameon':False,'xtick.labelsize':7.5,'ytick.labelsize':7.5,'pdf.fonttype':42,'xtick.major.pad':1.6,'ytick.major.pad':1.6})
fig = plt.figure(figsize=(3.4, 3.64))
b = fig.add_axes([.134, .455, .839, .483])
c = fig.add_axes([.597, .085, .376, .258])
d = fig.add_axes([b.get_position().x0, .085, .337, .258])
b.set(xlim=(0,40), ylim=(.445,.655), xticks=range(0,41,10), yticks=[.45,.50,.55,.60], xlabel=r'$T$', ylabel=r'$\langle X_c\rangle$')
b.set_title(r'(a) ASOC, $L=30$', loc='left', fontsize=8.25, pad=3)
b.plot(t, exact, color='#202128', lw=.83, zorder=4, label='exact')
b.axhline(ref.mean(), color='.29', ls=':', lw=.83, zorder=1)
for chi, col in BLUE.items():
    b.plot(targets, runs[chi], lw=1.02, color=col, label=(r'$\chi=16$' if chi == 16 else str(chi)))
b.legend(ncol=5, loc='lower center', fontsize=7.4, columnspacing=.74, borderaxespad=.18, borderpad=.04, handletextpad=.27, handlelength=1.39)
tiny = b.inset_axes([.565, .742, .404, .226])
tiny.semilogy(range(4), rms, 'o-', lw=.85, ms=2.7, color=CP['asoc'])
tiny.set(xlim=(-.26,3.27), ylim=(.002,1.0), yticks=[.01,.1,1.])
tiny.set_xticks(range(4), list(BLUE))
tiny.minorticks_off()
tiny.text(.075, .085, r'$\chi$', fontsize=6.6, transform=tiny.transAxes)
gold = '#B46908'
tiny.plot(range(4), sumrms, ls='--', marker='D', ms=2.65, color=gold, mfc='white', lw=.95, mew=.7)
for yu, label, color, marker in [(.942,'sum rms',gold,'D'), (.857,'ASOC rms',CP['asoc'],'o')]:
    b.plot([.045,.112], [yu,yu], ls='--' if marker == 'D' else '-', lw=.9, transform=b.transAxes, color=color)
    b.plot(.077, yu, marker, color=color, mfc='white' if marker == 'D' else color, ms=2.85, mew=.8, transform=b.transAxes)
    b.text(.133, yu, label, transform=b.transAxes, color=color, fontsize=7.1, va='center')
for ax in (b, c, d, tiny):
    ax.grid(False)
    ax.tick_params(top=False, right=False, width=.6, length=2.2)
tiny.tick_params(labelsize=6.2, length=1.7, pad=1.)
for spine in tiny.spines.values():
    spine.set_linewidth(.5)
c.axhline(0, color=".60", lw=.55)
for method, marker, key in [("ASOC","o","asoc"), ("sum","s","sum")]:
    color = CP[key]
    for diag in (True, False):
        part = 'diag' if diag else 'off'
        T = T_C
        eps = np.array([float(SPLIT[method][t]['mixed_'+part]) for t in T])
        c.plot(T, eps, color=color, ls='-' if diag else (0,(2,1.35)),
               lw=.9, marker=marker, ms=2.5, mfc=color if diag else 'white', mew=.55,
               label=method+' '+part+('.' if diag else ''))
c.set(xlim=(0,41), ylim=(-.45,.54), xticks=[0,10,20,30,40], yticks=[-.4,-.2,0,.2,.4],
      xlabel=r"$T$", ylabel=r"$\epsilon(T)$")
c.legend(ncol=2, loc="upper center", fontsize=6.5, labelspacing=.26, borderpad=.1, handletextpad=.27, columnspacing=.62, handlelength=1.25)
c.set_title(rf"(c) $L=12,\ \chi={CHI_C}$", loc="left", fontsize=8, pad=3)
# Panel (b): series state_weight / operator_weight (two-sided;
# *_onesided, one-sided), x = cut time s, y = diagonal weight.
T_B, CHI_B = 40., 16
data_b = defaultdict(list)
with (HERE/'fig6b_diagonal_weight.csv').open() as f:
    for row in csv.DictReader(f):
        if row['chi'] == str(CHI_B):
            data_b[row['series']].append((float(row['s']), float(row['diag_weight'])))
get_b = lambda series: np.array(sorted(data_b[series])).T
assert all(len(data_b[s]) for s in ('state_weight', 'operator_weight'))
scale = T_B/60.                     # annotation positions were laid out for T = 60
d.set_title(rf"(b) $T={T_B:g},\ \chi={CHI_B}$", loc="left", fontsize=8, pad=3)
d.axvline(T_B/2, color=".58", lw=.56, ls=":")
for name, key, series, at, tx in [('state','tebd','state_weight',4.5,18), ('operator','op','operator_weight',55.65,41)]:
    col = CP[key]
    times, weight = get_b(series)
    y0 = .56
    if True:   # arrow tip where the solid curve crosses the label height; labels kept below the dashed curves
        y0 = .38 if name == 'state' else .30
        cross = np.flatnonzero(np.diff(np.sign(weight - y0)))
        i = cross[0] if name == 'state' else cross[-1]
        at = times[i] + (y0-weight[i])*(times[i+1]-times[i])/(weight[i+1]-weight[i])
        tx = at + (6 if name == 'state' else -7.5)
    d.plot(times, weight, lw=1, color=col)
    if data_b.get(series+'_onesided'):   # one-sided compression, same colour, dashed
        d.plot(*get_b(series+'_onesided'), lw=.8, color=col, ls=(0,(2.2,1.4)))
    d.annotate(name, (at, np.interp(at, times, weight)), xytext=(tx,y0), ha="center", va="center",
               fontsize=7, color=col, arrowprops=dict(arrowstyle="-|>", lw=.6, color=col, mutation_scale=5))
d.set(xlim=(-.7*scale,60.7*scale), ylim=(0,1.05), xticks=np.arange(0, T_B+.1, 20 if T_B > 40 else 10),
      xlabel=r"cut time $s$", ylabel="diagonal weight")
d.set_yticks([0,.5,1], ["0","0.5","1"])
with plt.rc_context({'savefig.bbox': None}):
    fig.savefig(out/'fig6.pdf', dpi=280)
