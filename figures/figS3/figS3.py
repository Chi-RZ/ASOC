"""Fig. S3 of the paper (figs/figS3.pdf): (a) snake MPS order and (b) MPO
layers of the open 11x11 TFIM, (c) the 6x6 ASOC benchmark against the exact circuit.

Reads tfim6x6.csv (exact and ASOC final cut) and, through snake_layers.py, snake_layers.json
from this folder.
    python3 figS3.py [--out DIR]      # writes DIR/figS3.pdf (default: this folder)
"""
import argparse
import csv
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullLocator

parser = argparse.ArgumentParser()
here = Path(__file__).resolve().parent
parser.add_argument('--out', type=Path, default=here)
a = parser.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
sys.path[:0]=[str(here),str(here.parent)]   # snake_layers, paper_style
import paper_style  # noqa: E402
import snake_layers  # noqa: E402
snake = vars(snake_layers)
paper_style.apply()
W,H=504,170
# Match Fig. S2 at the printed width of one full page.
scale = W / (72 * paper_style.PAGEW)
axis, tick, legend, small = (pt * scale for pt in (9, 8.5, 8.35, 8.2))
plt.rcParams.update({'font.size':axis,'axes.labelsize':axis,'xtick.labelsize':tick,'ytick.labelsize':tick,
                     'xtick.top':False,'ytick.right':False,'axes.linewidth':.65})
order, groups, shape, pbc = snake['groups_open']()
assert [len(g['gates']) for g in groups] == [40,20,20,20,20,100]
y0,side=29,124
fig=plt.figure(figsize=(W/72,H/72))
for panel, x in zip("abc", (7, 146, 329)):
    fig.text(x/W, (y0+side+9.55)/H, f"({panel})", fontsize=axis, va="center", ha="left")
for x0,title in [(10,'MPS order'),(162,r'$ZZ$ gates by MPO layer')]:
    ax=fig.add_axes([(x0-side*.08)/W,(y0-side*.08)/H,1.16*side/W,1.16*side/H])
    if x0==10:
        snake['draw_order'](ax,order,shape)
        for tx in ax.texts:
            tx.set_fontsize(small)
            tx.get_bbox_patch().set_boxstyle('round,pad=.09')
    else:
        snake['draw_layers'](ax,order,groups,shape,pbc)
        for tx in ax.texts:
            tx.set_fontsize(tick)
    ax.set_title('')
    ax.set(xlim=(-.8,10.8),ylim=(-.8,10.8))
    fig.text((x0+side/2)/W,8/H,title,fontsize=axis,va='center',ha='center')
raw={}
# ASOC rows at the final cut; exact rows of the exact circuit.
with (here/'tfim6x6.csv').open() as f:
    for row in csv.DictReader(f):
        raw.setdefault(row['series'],[]).append((float(row['Jt']),float(row['value'])))
bx=fig.add_axes([332/W,y0/H,165/W,side/H])
bx.set(xlim=(0,10),ylim=(.75,1.02),xticks=np.arange(0,11,2),yticks=np.arange(75,101,5)/100)
bx.set_ylabel(r'$\langle X_c\rangle$',labelpad=1)
bx.tick_params(length=2.5,pad=2)
bx.grid(False)
fig.text(414.5/W,8/H,'$Jt$',fontsize=axis,ha='center',va='center')
bx.text(.035,.953,r'$6\times6$',transform=bx.transAxes,va='top',fontsize=small)
inset=bx.inset_axes([.365,.62,.595,.35])
ref={round(t,8):v for t,v in raw['tf6_exact']}
lines=[]
for bond,color,ms in [(256,'#8abbd9',1.45),(512,'#4b9bd0',1.95),(1024,'#0876bd',2.4)]:
    t,v=np.array(sorted(raw['tf6_'+str(bond)])).T
    err=abs(v-np.array([ref[round(x,8)] for x in t]))
    assert sum(t<=10)==62
    lines+=bx.plot(t,v,'o-',ms=ms,mew=.55 if bond==1024 else 0,mfc='white' if bond==1024 else color,lw=.8,color=color,label=rf'$\chi={bond}$')
    pos=err>0
    inset.semilogy(t[pos],err[pos],'o-',color=color,lw=.65,ms=1.4,mew=.45 if bond==1024 else 0,mfc='white' if bond==1024 else color)
    above=(err>2e-2)&(t>=2)&(t<=10)
    inset.plot(t[above],np.full(above.sum(),2e-2),'^',color=color,ms=2,mew=0,clip_on=False)
t,v=np.array(sorted(raw['tf6_exact'])).T
exact,=bx.plot(t,v,'--',dashes=(3,2),color='black',lw=.8,label='Exact circuit',zorder=4)
bx.legend(handles=[exact],loc='lower left',frameon=False,fontsize=legend,handlelength=1.4,handletextpad=.32,borderpad=.12)
fig.legend(handles=lines,loc='center',bbox_to_anchor=(420/W,(y0+side+9.55)/H),ncol=3,frameon=False,fontsize=legend,handlelength=1.25,handletextpad=.3,columnspacing=.8,borderaxespad=0,borderpad=0)
inset.set(xlim=(2,10),ylim=(2e-6,2e-2),xticks=[2,6,10],yticks=[1e-5,1e-4,1e-3,1e-2])
inset.set_ylabel(r'$|\delta\langle X_c\rangle|$',fontsize=small,labelpad=1)
inset.tick_params(labelsize=small,length=2,pad=1)
inset.yaxis.set_minor_locator(NullLocator())
inset.grid(False)
with plt.rc_context({'savefig.bbox':None}):
    fig.savefig(a.out/'figS3.pdf')
