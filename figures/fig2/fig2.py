"""Fig. 2 of the paper (figs/fig2.pdf): central magnetization on the open
11x11 TFIM. (a) ASOC, PEPS, PEPO and PEPS+PEPO. (b) ASOC at chi = 1024 and PEPS at
D = 48 at early times, on the finer time grid; the published results of other groups that
the paper draws in this panel are left out.

Reads asoc_11x11.csv (ASOC, final cut) and tn_11x11.csv (PEPS, PEPO, PEPS+PEPO) from this
folder.
    python3 fig2.py [--out DIR]      # writes DIR/fig2.pdf (default: this folder)
"""
from pathlib import Path
import argparse
import numpy as np, csv, sys
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from collections import defaultdict
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import paper_style
ap=argparse.ArgumentParser()
ap.add_argument('--out',type=Path,default=HERE)
OUT=ap.parse_args().out
OUT.mkdir(parents=True,exist_ok=True)
paper_style.apply()
mpl.rcParams.update({'xtick.top':False,'ytick.right':False,'axes.linewidth':.65,'xtick.major.pad':2,'ytick.major.pad':2,'xtick.major.size':2.6,'ytick.major.size':2.6,'xtick.labelsize':9.58,'ytick.labelsize':9.58,'axes.labelsize':11.71,'axes.labelpad':1.0,'mathtext.fontset':'stix','savefig.bbox':None})
# Data. Series keys: '256'...'2048' (1024 includes both segments), SU_D32, SU_D48,
# PEPO_thermal_D32, PEPO_thermal_D64, split_SU48_PEPO32.
allv=defaultdict(list)
for row in csv.DictReader((HERE/'asoc_11x11.csv').open()):
 allv[row['series']].append((float(row['Jt']),float(row['value'])))
for row in csv.DictReader((HERE/'tn_11x11.csv').open()):
 allv[row['series']].append((float(row['Jt']),float(row['value'])))
def xy(k):
 if str(k)=='1024':
    ordered=sorted(allv['1024'],key=lambda a:(a[0],-a[1]))
    return np.array(ordered).T
 return np.array(sorted(allv[str(k)])).T
C={256:'#e7a212',512:'#80ad30',1024:'#009cbb',2048:'#2858bd'}
def render():
 fig=plt.figure(figsize=(3.45,4.18))
 ax=fig.add_axes([.156,.4214,.817,.4392])
 late=ax.inset_axes([.216,.512,.748,.432],zorder=20)
 late.tick_params(labelsize=8.09,pad=1.45,width=.5,length=1.9)
 ins=fig.add_axes([.156,.0916,.817,.2404])
 color='0.1'
 ha=[]
 # In (a) both the line and its markers use the 0.16 grid.
 # For the duplicate restart time, keep the same reading as in the inset.
 def main_grid(t):
    return np.isclose(t/.16,np.rint(t/.16)) & np.r_[np.diff(t)!=0,True]
 for k in C:
    t,x=xy(k)
    sel=main_grid(t)
    h,=ax.plot(t[sel],x[sel],'o-',lw=.88 if k<2048 else 1.06,color=C[k],ms=3.9,mew=0,markevery=np.flatnonzero(t[sel]>0).tolist(),label=rf'ASOC $\chi\!=\!{k}$' if k==256 else str(k))
    ha.append(h)
    if k>=512:
        sel=(t>=2.9)&(t<=5.1)&np.r_[np.diff(t)!=0,True]
        late.plot(t[sel],x[sel],'o-',lw=.84,color=C[k],ms=2.85,mew=0,clip_on=True)
 sets=[('SU_D32','#63AC94','#138362','^',True,'--',4.05,6),('SU_D48','#138362','#138362','^',False,'--',5.8,7),('PEPO_thermal_D32','#D47F99','#AA3F62','s',True,':',3.6,5),('PEPO_thermal_D64','#AA3F62','#AA3F62','s',False,':',5.15,8),('split_SU48_PEPO32','#C46A0A','#C46A0A','D',True,'-',3.1,9)]
 hs=[]
 for k,c,e,m,filled,ls,s,o in sets:
    t,x=xy(k)
    sel=main_grid(t)
    z,=ax.plot(t[sel],x[sel],ls=ls,marker=m,ms=s,lw=.85,mec='white' if filled and m in ('^','s') else e,color=c,mfc=e if filled else 'none',mew=.65 if m=='D' else (.25 if filled else .65),zorder=o)
    hs.append(z)
 ax.set(xlim=(0,5.05),ylim=(.78,1),xticks=range(6),yticks=[.8,.85,.9,.95,1],yticklabels=['0.8','0.85','0.9','0.95','1.0'],ylabel=r'$\langle X_c\rangle$')
 late.set(xlim=(3,5.05),ylim=(.82,.86),xticks=[3,3.5,4,4.5,5],xticklabels=['3','3.5','4','4.5','5'],yticks=[.82,.84,.86])
 for a,l in [(ax,'(a)'),(ins,'(b)')]:a.annotate(l,xy=(0,1),xycoords='axes fraction',xytext=(0,1.5),textcoords='offset points',ha='left',va='bottom',fontsize=9.58,annotation_clip=False)
 opts=dict(loc='center',borderaxespad=0,borderpad=0,handletextpad=.3,fontsize=9.16,columnspacing=.56,markerscale=1.08)
 fig.legend(handles=ha,ncol=4,bbox_to_anchor=(.509,.9688),handlelength=1.25,**opts)
 fig.legend([tuple(hs[:2]),tuple(hs[2:4]),hs[4]],[r'PEPS $D\!=\!32,48$',r'PEPO $D_O\!=\!32,64$','PEPS+PEPO'],ncol=3,bbox_to_anchor=(.505,.9167),handler_map={tuple:HandlerTuple(ndivide=None,pad=.12)},handlelength=1.65,**opts)
 ins.set(xlim=(0,1.5),xticks=[0,.3,.6,.9,1.2,1.5],xticklabels=['0','0.3','0.6','0.9','1.2','1.5'],
         ylim=(.79,.87),yticks=[.79,.81,.83,.85,.87],xlabel='$Jt$',ylabel=r'$\langle X_c\rangle$')
 # (b) uses every time step, with the symbols of (a).
 for key,line in [(1024,ha[list(C).index(1024)]),('SU_D48',hs[1])]:
    t,x=xy(key)
    mask=(t>0)&(t<=1.5)
    ins.plot(t[t<=2],x[t<=2],color=line.get_color(),lw=line.get_linewidth(),
             ls=line.get_linestyle(),marker=line.get_marker(),ms=line.get_markersize(),
             mfc=line.get_markerfacecolor(),mec=line.get_markeredgecolor(),
             mew=line.get_markeredgewidth(),markevery=np.flatnonzero(mask).tolist(),
             zorder=3 if key==1024 else 4)
 fig.savefig(OUT/'fig2.pdf',dpi=245)
 plt.close(fig)
render()
