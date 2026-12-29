"""Fig. 3 of the paper (figs/fig3.pdf): long-time TFIM dynamics on 11x11
sites at chi = 128, 256, 512 against the Gibbs value.

Reads asoc_11x11_long.csv (ASOC, final cut) and gibbs.csv (the dotted line) from this
folder.
    python3 fig3.py [--out DIR]      # writes DIR/fig3.pdf (default: this folder)
"""
from pathlib import Path
import argparse
import numpy as np
import csv,sys
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import paper_style as ps
p=argparse.ArgumentParser()
p.add_argument('--out',type=Path,default=HERE)
OUT=p.parse_args().out
OUT.mkdir(parents=True,exist_ok=True)
ps.apply()
width = ps.COLW
axis, tick, legend = 11.54, 9.44, 9.025
mpl.rcParams.update({'font.size':axis,'axes.labelsize':axis,'axes.linewidth':.6,
                     'axes.grid':False,'xtick.top':False,'ytick.right':False,
                     'xtick.labelsize':tick,'ytick.labelsize':tick,'axes.labelpad':1.0,'mathtext.fontset':'stix',
                     'lines.linewidth':1,'legend.frameon':False,'legend.fontsize':legend})
def save(fig,key):
 with mpl.rc_context({'savefig.bbox':None}):
  fig.savefig(OUT/(key+'.pdf'))
def fmt(ax):
 ax.tick_params(pad=2,length=2.3,width=.6)
 ax.grid(False)
 ax.xaxis.set_minor_locator(NullLocator()); ax.yaxis.set_minor_locator(NullLocator())
# The square-lattice curves use the final cut of the last forward half-sweep.
tbl=list(csv.DictReader(open(HERE/'asoc_11x11_long.csv')))
gibbs=float(next(csv.DictReader(open(HERE/'gibbs.csv')))['value'])
curves={chi:{round(float(r['Jt']),6):float(r['value']) for r in tbl if r['series']==str(chi)}
        for chi in (128,256,512)}
assert {chi:len(v) for chi,v in curves.items()}=={128:107,256:107,512:91}
assert all(max(vals) == 10.08 for vals in curves.values())
height=1.50
fig=plt.figure(figsize=(width,height))
a=fig.add_axes([.156,.39/height,.817,1-.50/height]);fmt(a)
# Use the same marker times for all bonds, even where the sampling rate changes.
for chi in curves:
 col=ps.ASOC[chi]
 t,y=np.array(sorted(curves[chi].items())).T
 marks=np.flatnonzero(np.isclose(t/.32,np.rint(t/.32))).tolist()
 a.plot(t,y,'o-',color=col,label=(r'ASOC $\chi=128$' if chi==128 else str(chi)),
        lw=.88,ms=3.9,mew=0,markevery=marks)
a.axhline(gibbs,ls=':',lw=.9,color='.36',zorder=0,label='Thermal')
a.set(xlim=(0,10),ylim=(.78,1.0),ylabel=r'$\langle X_c\rangle$',xlabel=r'$Jt$',xticks=np.arange(0,11,2),yticks=[.8,.85,.9,.95,1])
a.set_yticklabels(['0.8','0.85','0.9','0.95','1.0'])
handles,labels=a.get_legend_handles_labels()
a.legend(handles,labels,loc='upper center',bbox_to_anchor=(.505,.998),ncol=len(handles),
         columnspacing=.52,handlelength=1.2,handletextpad=.3,markerscale=1.1)
save(fig,'fig3')
