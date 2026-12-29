"""Independent cross-checks. Outputs always go to a new directory."""
from pathlib import Path
import sys, csv, os
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.stats import ttest_rel
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'experiments'/s) for s in ('v04','v03')]
import prc04_core as pc
from dynamics04 import _benettin_ftle
import pnn03_core as pn
G=pc.G_NOM

def save(name, rows):
    with (out/(name+'.csv')).open('x',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(name,len(rows),flush=True)

def load(name):
    with (ROOT/'data'/name).open() as f:
        return list(csv.DictReader(f))

def fading():
    rows=[]
    u=np.random.default_rng(4242).uniform(-1,1,1500)
    for n in (1,2,4,8):
        P=pc.make_particles(n)
        for seed in range(5):
            pair=[]
            for j in (100,200):
                y,_,st=pc.run_single_split(P,u,seed_init=seed+j,prep=0,wash=0,temp=0.,sigma_um=0.)
                if st[0]: break
                pair.append(y[:,:,:3])
            for k in (1,10,50,100,300,800,1500):
                a=b=c=np.nan
                if len(pair)==2:
                    x,z=(p[k-1] for p in pair)
                    cost=cdist(x,z,'sqeuclidean')
                    a=1e3*np.linalg.norm(x-z)/np.sqrt(n)
                    b=1e3*np.sqrt(cost[linear_sum_assignment(cost)].mean())
                    c=1e3*np.linalg.norm(x.mean(0)-z.mean(0))
                rows.append(dict(N=n,seed=seed,cycle=k,status=int(st[0]),labels_um=a,assignment_um=b,com_um=c))
    save('fading',rows)

def stability():
    rows=[]
    for n,A,f in [(8,2500,80),(8,2450,55),(4,2600,55),(8,3350,80),(8,2150,55)]:
        for drive in (0,1):
            u=np.random.default_rng(888).uniform(-1,1,1200) if drive else None
            for h,cycles,seed in [(64,120,41),(64,1200,41),(128,1200,41),(128,1200,73)]:
                v,_,s,_=_benettin_ftle(pc.make_particles(n),A,f,260.,u,n_renorm=cycles,
                                         steps=h,seed_dir=seed+2*drive)
                rows.append(dict(N=n,A=A,f=f,driven=drive,h=h,cycles=cycles,seed=seed+2*drive,status=s,ftle=v))
    save('stability',rows)

def pulse():
    rows=[]
    P=pc.make_particles(2)
    for steps in (128,256):
        for gap in (-1,0,1,2,4,12):
            for repeat in (10,30,120):
                S=pc.drive(160+repeat*5,1800.,55.,260.)
                for start in range(160,len(S),repeat):
                    S[start,0]=2750
                    if gap>=0 and gap+1<repeat:S[start+1+gap,0]=2750
                if gap+1>=repeat:continue
                y,st=pc.evolve(G,P,pc.initial(2,pc.center(G,P,260.),13),S,55.,steps,samples=steps)
                for event in range(5):
                    lo=(160+event*repeat)*steps-1
                    z=y[lo:lo+repeat*steps+1]
                    r=z[:,1]-z[:,0]
                    a=np.unwrap(np.arctan2(r[:,1],r[:,0]))
                    angle=np.rad2deg(a[-1]-a[0])
                    order=-1 if np.dot(r[-1,:3],r[0,:3])<0 else 1
                    delta=z[-1,::order]-z[0]
                    rows.append(dict(steps=steps,gap=gap,interval=repeat,event=event,status=st[0],
                                     angle=angle,reset_um=np.linalg.norm(delta[:,:3])*1000,
                                     dv_mms=np.linalg.norm(delta[:,3:]),min_xy_um=np.linalg.norm(r[:,:2],axis=1).min()*1000))
    save('pulses',rows)

def response():
    rows=[]
    for n in [4,8]:
        P=pc.make_particles(n)
        for i in range(3):
            u=pc.make_uniform_splits(i)[2]
            def run(scale,c=1.):
                return pc.run_single_split(P,u*scale,coupling=c,seed_therm=82002+10*i,sigma_um=0.)
            _,_,s=run(1.,0.)
            prev=None
            for eps in (.01,.001,.0001,.00001):
                y,_,a=run(eps)
                z,_,b=run(-eps)
                assert not a[0] and not b[0]
                d=(y[:,:,:3]-z[:,:,:3])*500/eps
                rows.append(dict(N=n,seed=i,epsilon=eps,rms_um=np.sqrt(np.mean(d*d)),
                                 delta_um=np.sqrt(np.mean((d-prev)**2)) if prev is not None else np.nan,
                                 uncoupled_status=int(s[0]),uncoupled_cycles=s[1]))
                prev=d
    save('derivative',rows)

def matched():
    rows=[]
    for i in range(8):
        U=pc.make_uniform_splits(i)
        for enc in ['combined','time_code']:
            X=[]
            for j,u in enumerate(U):
                _,y,s=pc.run_single_split(pc.make_particles(8),u,encoding=enc,samples=4,
                                          seed_therm=7000+10*i+j,seed_cam=12000+10*i+j)
                assert s[0]==0
                X.append(y[:,:,:,:3].reshape(len(y),96))
            Y=[np.roll(u,1)[120:,None] for u in U]
            if i==0 and enc=='time_code':
                pred,_,_=pc.fit_ridge(X,Y)
                y=X[2].reshape(-1,4,8,3)
                np.savez_compressed(out/'timing.npz',u=U[2][120:],y=y,mask=pc.default_mask(4),
                                    predicted=pred.ravel(),target=Y[2].ravel())
            for d in (6,24,96):
                states=pc.fit_transform_pca(X,d)
                result=pc.compute_ipc(states,U,seed=5210+i)
                targets=[pc.make_iid_targets(u,120)['narma10'][0] for u in U]
                z,_,_=pc.fit_ridge(states,targets)
                rows.append(dict(encoding=enc,seed=i,D=d,MC=result['MC_lin_corr'],NL=result['IPC_nl_corr'],
                                 N10=pc.eval_metric(z,targets[2],'reg')))
    save('matched',rows)

def pnn():
    rows=[]
    data=load('v03/confirm.csv')
    for n in (1,2,4,8):
        for task in sorted({r['task'] for r in data}):
            def group(model):
                return {int(r['seed']):float(r['test']) for r in data if int(r['N'])==n and r['model']==model and r['task']==task and int(r['status'])==0}
            a,b=group('gain'),group('joint')
            assert a.keys()==b.keys() and len(a)==30
            x,y=([z[i] for i in sorted(a)] for z in (a,b))
            rows.append(dict(N=n,task=task,gain=np.mean(x)-np.mean(y),p=ttest_rel(x,y).pvalue))
    v=0
    for i,r in enumerate(sorted(rows,key=lambda r:r['p'])):
        v=min(1,max(v,r['p']*(len(rows)-i)))
        r['holm']=v
    save('pnn',rows)
    trials=[]
    for task,method in [('xor','random'),('rings','de')]:
        r=min((x for x in load('v03/shortlist.csv') if x['task']==task and x['method']==method),key=lambda x:float(x['holdout']))
        p=tuple(float(r[k]) for k in ('A','f','dc','ga','gd'))+(int(r['L']),int(r['mask']))
        for seed in range(800,805):
            for h in (48,144):
                z=pn.trial(2,task,seed,p,final=True,steps=h)
                trials.append(dict(task=task,seed=seed,h=h,**z))
    save('repeat',trials)

def pseudo():
    # Linearized radial motion near axis for one bead. Compare the secular
    # damping-corrected approximation to the exact RF monodromy.
    rows=[]
    from scipy.integrate import solve_ivp
    P=pc.make_particles(1)
    m,q,d,g=P[0]
    z=pc.center(G,P,260.)
    def slope(U):
        def F(x):return pc.field(x,0.,z,np.array(U,dtype=float),G)[0]
        return 1e6*q/m*(F(.001)-F(-.001))/.002
    dc=slope([0,0,0,0,260])
    k=slope([1,-1,1,-1,0])
    for f in (55,80,115):
        for A in range(1000,4001,100):
            w=2*np.pi*f
            def rhs(t,v):
                return (np.array([[0,1],[dc+k*A*np.cos(w*t),-g]])@v.reshape(2,2)).ravel()
            M=solve_ivp(rhs,(0,1/f),np.eye(2).ravel(),method='DOP853',rtol=1e-11,atol=1e-12).y[:,-1].reshape(2,2)
            mu=np.linalg.eigvals(M)
            eff=(k*A)**2/(2*(w*w+g*g))-dc
            rows.append(dict(f=f,A=A,z=z,dc=dc,k=k,rho=max(abs(mu)),pseudo_w2=eff,
                             pseudo_rho=np.exp(np.max(np.roots([1,g,eff]).real)/f)))
    save('pseudo',rows)

if __name__=='__main__':
    out=Path(sys.argv[1])
    out.mkdir(exist_ok=False,parents=True)
    for job in (pnn,pseudo,pulse,fading,response,stability,matched):
        job()

