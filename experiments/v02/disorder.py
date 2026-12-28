from phase import *
from scipy.stats import binomtest
from concurrent.futures import ThreadPoolExecutor
g=G
initial_state=steady(G,steps=128)[0][-1]
def heterogeneous(job):
    key,sigma,seed=job
    r=np.random.default_rng(seed+992)
    fac=np.clip(1+sigma*r.normal(size=8),.25,2)
    p=particles(8,40*fac if key=='d' else 40,80000*fac if key=='q' else 80000,2200*fac if key=='rho' else 2200)
    b=61/60
    S=drive(660,A,f)
    S[300:360,1]*=b;S[300:360,0]*=b**1.7
    if key=='rf':S[:,0]*=1+sigma*r.normal(size=len(S))
    if key=='phase':S[:,5]=sigma*r.normal(size=len(S))
    if key=='freq':S[:,1]*=1+sigma*r.normal(size=len(S))
    if key=='drift':
        p[:,1]*=1-sigma
    y,s=evolve(g,p,initial_state,S,f,96,flow=5. if key=='flow' else 0.)
    row=job+list(s[:6])
    if s[0]:return row+[np.nan]*4+[0]
    def measure(a):
        h=read(a);v=h[::2]-h[1::2]
        return v.mean(0),np.linalg.norm(v.std(0))
    u,e1=measure(y[240:300])
    v,e2=measure(y[-60:])
    mag=np.linalg.norm(u)
    mismatch=np.linalg.norm(u+v)/max(mag,1e-14)
    return row+[mag,e1,e2,mismatch,int(mag>.0002 and max(e1,e2)<.1*mag and mismatch<.2)]
jobs=[[k,s,i] for k in ('q','d','rho') for s in (.01,.02,.05,.1,.2) for i in range(24)]
jobs+=[[k,s,i] for k in ('rf','phase','freq') for s in (.001,.01) for i in range(12)]
jobs+=[['flow',0.,0]]+[['drift',s,0] for s in (.01,.02,.05,.1)]
with ThreadPoolExecutor(7) as pool:rows=list(pool.map(heterogeneous,jobs))
with open(out/'phase_disorder.csv','w',newline='') as f0:
    w=csv.writer(f0);w.writerow('variable sigma seed status cycles min_mm speed radius zmin magnitude jitter1 jitter2 mismatch success'.split());w.writerows(rows)

