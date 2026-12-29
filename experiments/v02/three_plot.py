"""Plot archived results. Optionally provide input directory and output stem."""
from pathlib import Path
import csv,sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t

root=Path(__file__).resolve().parents[2]
d=Path(sys.argv[1]) if len(sys.argv)>1 else root/'data/three'
out=Path(sys.argv[2]) if len(sys.argv)>2 else root/'figures/three'
out.parent.mkdir(exist_ok=True,parents=True)


def rows(name):
    with (d/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


def ci(v):
    return t.ppf(.975,len(v)-1)*np.std(v,ddof=1)/np.sqrt(len(v))


plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,
                     'legend.frameon':False,'axes.titlelocation':'left','svg.fonttype':'none'})
fig,axes=plt.subplots(2,2,figsize=(8,5.6),layout='constrained')
(a,b),(c,e)=axes
blue,red,green='#205481','#ad421e','#12796c'
for mode,color,title in [('rf',blue,'RF'),('cap',red,'DC'),('both',green,'RF + DC')]:
    v=[[float(x['MC']) for x in rows('rc') if x['steps']=='64' and x['readout']=='shape'
        and x['mode']==mode and int(x['N'])==n] for n in (1,2,4,8)]
    a.errorbar(range(4),np.mean(v,axis=1),yerr=list(map(ci,v)),color=color,marker='o',ms=4,capsize=3,label=title)
a.set(xticks=range(4),xticklabels=['1','2','4','8'],xlabel='Particles',ylabel='Linear memory (10 delays)',title='(a) Reservoir, 10 trials')
a.legend(loc='upper left',fontsize=8)
b.axvline(0,color='.5',lw=.8)
for j,(task,n) in enumerate([('regression',4),('regression',2),('moons',4),('moons',2)]):
    def values(m):
        return np.array([float(x['test']) for x in rows('pnn') if x['steps']=='64' and x['task']==task and int(x['N'])==n and x['method']==m])
    v=values('gain')-values('joint')
    b.errorbar(v.mean(),j,xerr=ci(v),fmt='o',color=blue if j>1 else red,ms=4,capsize=3)
b.set(yticks=range(4),yticklabels=['NRMSE, 4','NRMSE, 2','Error, 4','Error, 2'],xlabel='Gain-only loss minus joint loss',title='(b) Physical tuning, 8 trials',ylim=(-.5,3.5))
for gap,color,label in [(1,green,'1 period'),(-1,blue,'Single'),(12,red,'12 periods')]:
    r=np.load(d/f'dop_2750_1_{gap}.npz')['r']
    phi=np.degrees(np.unwrap(np.arctan2(r[:,1],r[:,0])))
    c.plot(np.linspace(0,70,len(r)),phi-phi[0],label=label,lw=1.1,color=color,ls='--' if gap==12 else '-')
c.set(xlim=(0,21),xlabel='Time (RF periods)',ylabel='Pair rotation (degrees)',title='(c) Two particles, DOP853')
c.legend(fontsize=8,loc='center right')
def good(x,flip):
    return (x['status']=='0' and float(x['rest_mm'])<.01 and float(x['min_xy_mm'])>.04 and
            float(x['reset_mm'])<.01 and abs(abs(float(x['net_deg']))-180*flip)<10)
for kind,color,label in [('d',blue,'Diameter'),('q',red,'Charge')]:
    counts=[]
    for level in (0,.01,.02,.05,.1,.2):
        v=[x for x in rows('nonideal') if x['kind']==(kind if level else 'd') and float(x['amount'])==level]
        counts.append(sum(all(good(x,int(x['gap'])==1) for x in v if int(x['seed'])==i) for i in range(41,61)))
    e.plot(range(6),counts,'o-' if kind=='d' else 'x--',color=color,ms=5,label=label)
e.set(xticks=range(6),xticklabels=['0','1','2','5','10','20'],xlabel='Relative dispersion (%)',ylabel='Passed all controls (of 20)',title='(d) Pair response, fixed drive')
e.legend()
for fmt in ('png','svg'):
    fig.savefig(out.with_suffix('.'+fmt),dpi=200)
