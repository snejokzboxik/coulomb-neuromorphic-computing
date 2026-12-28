"""Constrained five-electrode experiments. Run from repo root with Python 3.12."""
import sys,csv,hashlib,json,platform
from pathlib import Path
from importlib.metadata import version
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.stats import qmc
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'src/v02'))
from memory import G,particles,center,initial,drive,evolve,aligned,targets,predict,score,control,WASH
from train import generate


def write(name,header,rows):
    with (dest/(name+'.csv')).open('x',newline='') as fp:
        w=csv.writer(fp)
        w.writerow(header.split())
        w.writerows(rows)


def rc(job):
    n,i,mode,steps=job
    streams=aligned(200+i)
    labels=[targets(u) for u in streams]
    p=particles(n)
    states=[]
    safety=[]
    for j,u in enumerate(streams):
        x=initial(n,center(G,p,260.),8100+i*10+j)
        v=np.r_[np.zeros(100),u]
        s=drive(len(v),2500.,80.,260.)
        if mode in ('cap','both'):s[:,2]+=8*v
        if mode in ('rf','both'):s[:,0]+=125*v
        y,status=evolve(G,p,x,s,80.,steps,temp=296.,seed=55000+i*10+j)
        np.savez_compressed(dest/f'rc_{n}_{i}_{mode}_{steps}_{j}.npz',x=x,u=v,status=status,y=y)
        safety.append(status)
        if status[0]:return [[*job,'failed',int(status[0]),*([np.nan]*10)]]
        q=y[100+WASH:,:,:3]
        q=q+np.random.default_rng(91000+i*10+j).normal(size=q.shape)*.0005
        c=q.mean(1)
        r=q-c[:,None,:]
        states.append(dict(center=c,shape=np.c_[c,(r*r).mean(1)],xyz=q.reshape(len(q),-1)))
    rows=[]
    for name in states[0]:
        X=[z[name] for z in states]
        rows.append([*job,name,0,min(s[2] for s in safety) if n>1 else np.nan,
                     max(s[4] for s in safety),min(s[5] for s in safety),*score(predict(X,labels)[0],labels[2])[:7]])
    if n==1 and mode=='both' and steps==64:
        for name in ('delay','esn','poly'):
            X=control(streams,name,6,200+i)
            rows.append([*job,name,0,np.nan,np.nan,np.nan,*score(predict(X,labels)[0],labels[2])[:7]])
    return rows


def run_rc(pool):
    jobs=[(n,i,m,64) for n in (1,2,4,8) for i in range(10) for m in ('cap','rf','both')]
    jobs += [(n,i,'both',128) for n in (1,2,4,8) for i in range(5)]
    write('rc','N seed mode steps readout status min_mm radius_mm zmin_mm MC IPC2 XOR parity N2 N5 N10',
          (r for job in pool.map(rc,jobs) for r in job))


def begin():
    global dest
    dest=Path(sys.argv[2])
    dest.mkdir(parents=True,exist_ok=False)
    meta=dict(python=platform.python_version(),versions={k:version(k) for k in ('numpy','scipy','numba','scikit-learn')},
              map_sha256=hashlib.sha256((root/'data/v02/nominal.npz').read_bytes()).hexdigest())
    (dest/'meta.json').write_text(json.dumps(meta,indent=2))
    with ThreadPoolExecutor(5) as pool:
        globals()['run_'+sys.argv[1]](pool)



def pnn(job):
    n,seed,task,steps=job
    p=particles(n)
    raw=[generate(task,m,73000+seed*10+j) for j,m in enumerate((160,80,200))]
    u=np.vstack([z for z,_ in raw])
    y=np.concatenate([z for _,z in raw])
    # Known input domain. Never estimate scale from held-out examples.
    u=np.clip(u/1.25,-1,1)
    target=y[:,None] if task=='regression' else np.eye(2)[y.astype(int)]
    errors=np.random.default_rng(25000+seed).normal(size=(len(u),n,3))*.0005
    nominal=np.array([2500.,260.,125.,8.])
    pool=qmc.scale(qmc.LatinHypercube(4,seed=823).random(11),
                   [2100,230,50,4],[3150,270,320,28])
    candidates=[nominal]+[np.r_[nominal[:2],r[2:]] for r in pool]+list(pool)
    def simulate(k,inds):
        a,dc,da,dv=candidates[k]
        x=initial(n,center(G,p,dc),1300+seed)
        prep,st=evolve(G,p,x,drive(140,a,80.,dc),80.,steps)
        if st[0]:return None
        result=[]
        for j in inds:
            schedule=drive(6,a+da*u[j,0],80.,dc+dv*u[j,1])
            z,st=evolve(G,p,prep[-1],schedule,80.,steps,temp=296.,seed=510000+seed*1000+j)
            if st[0]:return None
            result.append(z[-1,:,:3])
        return np.array(result)
    def measure(q):
        c=q.mean(1)
        return np.c_[c,((q-c[:,None,:])**2).mean(1)]
    def evaluate(X,final):
        h=440 if final else 240
        def split(z):return [z[:160],z[160:240],z[240:h]]
        te,va,_=predict(split(X),split(target))
        def loss(z,r):
            if task=='regression':return np.sqrt(np.mean((z[:,0]-r)**2))/r.std()
            return np.mean(z.argmax(1)!=r)
        return loss(va,y[160:240]),loss(te,y[240:]) if final else np.nan
    states=np.full((len(candidates),440,n,3),np.nan)
    val=np.full(len(candidates),np.inf)
    for k in range(len(candidates)):
        q=simulate(k,range(240))
        if q is not None:
            states[k,:240]=q
            val[k]=evaluate(measure(q+errors[:240]),False)[0]
    rows=[]
    for name,ids in [('fixed',[0]),('gain',list(range(12))),('joint',[0]+list(range(12,23)))]:
        k=min(ids,key=lambda t:val[t])
        q=simulate(k,range(240,440)) if np.isfinite(val[k]) else None
        if q is not None:
            states[k,240:]=q
            _,te=evaluate(measure(states[k]+errors),True)
        else:te=np.nan
        rows.append([*job,name,k,*candidates[k],val[k],te,int(q is None)])
    for name,z in [('linear',u),('poly',np.c_[u,u*u,u.prod(1)])]:
        rows.append([*job,name,-1,*([np.nan]*4),*evaluate(z,True),0])
    np.savez_compressed(dest/f'pnn_{n}_{seed}_{task}_{steps}.npz',u=u,y=y,states=states,
                        val=val,candidates=candidates,noise=errors)
    return rows


def run_pnn(pool):
    jobs=[(n,i,t,64) for n in (2,4) for t in ('moons','regression') for i in range(8)]
    jobs += [(4,i,t,128) for t in ('moons','regression') for i in range(3)]
    write('pnn','N seed task steps method index RF_V DC_V delta_RF delta_DC val test failed',
          (r for rows in pool.map(pnn,jobs) for r in rows))



def pulse(job):
    a,f,dc,level,cap,width,seed,steps=job
    p=particles(2)
    x=initial(2,center(G,p,dc),seed)
    S=drive(280,a,f,dc)
    S[160:160+width,0]=level
    S[160:160+width,2]=cap
    y,s=evolve(G,p,x,S,f,steps,samples=4)
    if s[0]:return [*job,int(s[0]),s[2],*([np.nan]*6)]
    r=y[:,1,:3]-y[:,0,:3]
    b=r[4*160-1]
    norm=np.linalg.norm(b[:2])
    residual=np.max(np.linalg.norm(r[4*140-1:4*160:4]-b,axis=1))
    r=r[4*160-1:]
    theta=np.unwrap(np.arctan2(r[:,1],r[:,0]))
    delta=np.degrees(theta-theta[0])
    minimal=np.linalg.norm(r[:,:2],axis=1).min()
    reset=min(np.linalg.norm(r[-1]-b),np.linalg.norm(r[-1]+b))
    if abs(delta[-1])>150 and minimal>.05:
        np.savez_compressed(dest/('pulse_'+'_'.join(map(str,job))+'.npz'),S=S,x=x,y=y)
    return [*job,0,s[2],norm,residual,minimal,delta[-1],max(abs(delta)),reset]


def run_snn(pool):
    jobs=[(a,f,260.,level,cap,w,13,64) for a,f in [(1800.,55.),(2100.,80.),(2500.,80.),(2900.,100.)]
          for level in (500.,1000.,1500.,2000.,2500.,3000.,3500.,4000.) for cap in (100.,180.,260.,300.)
          for w in (1,2,3,4)]
    jobs += [(a,f,260.,a,260.,1,13,64) for a,f in [(1800.,55.),(2100.,80.),(2500.,80.),(2900.,100.)]]
    write('snn','RF Hz DC pulseRF pulseDC width seed steps status min_mm initial_xy_mm residual_mm min_xy_mm net_deg max_deg reset_mm',
          pool.map(pulse,jobs))



def check_pair(job):
    level,cap,width,seed,steps,temp,gap=job
    p=particles(2)
    x=initial(2,center(G,p,260),seed)
    S=drive(280,1800.,55.,260.)
    def insert(start):
        S[start:start+width,0]=level
        S[start:start+width,2]=cap
    insert(160)
    if gap>=0:insert(160+width+gap)
    y,s=evolve(G,p,x,S,55.,steps,temp=temp,seed=800000+seed,samples=steps)
    if s[0]:return [*job,int(s[0]),s[2],*([np.nan]*5)]
    r=y[160*steps-1:,1,:3]-y[160*steps-1:,0,:3]
    angle=np.unwrap(np.arctan2(r[:,1],r[:,0]))
    theta=np.degrees(angle-angle[0])
    reset=min(np.linalg.norm(r[-1]-r[0]),np.linalg.norm(r[-1]+r[0]))
    if seed==13 and gap<0 and not temp and steps==256:
        np.savez_compressed(dest/('trace_'+'_'.join(map(str,job))+'.npz'),S=S,x=x,r=r)
    return [*job,0,s[2],np.linalg.norm(r[:,:2],axis=1).min(),theta[-1],
            max(abs(np.diff(theta))),reset,float(r[0,0])]


def run_pair(pool):
    cases=[(1800.,260.,1),(2500.,260.,4),(3000.,100.,1),(3000.,100.,2),(3000.,180.,2)]
    jobs=[(*case,i,h,t,-1) for case in cases for h in (64,128,256) for i in range(1,21) for t in (0.,296.)]
    write('pair','level cap width seed steps temp gap status min_mm min_xy_mm net_deg max_step_deg reset_mm xstart',
          pool.map(check_pair,jobs))



pair_header='level cap width seed steps temp gap status min_mm min_xy_mm net_deg max_step_deg reset_mm xstart'


def run_window(pool):
    jobs=[(a,260.,w,13,128,0.,gap) for w in (1,2,3,4) for a in range(1900,2801,50)
          for gap in (-1,0,1,2,3,4,6,8,12,16,22,32)]
    write('window',pair_header,pool.map(check_pair,jobs))



def run_confirm(pool):
    jobs=[(a,260.,w,i,h,296.,gap) for a,w in [(2750,1),(2800,1),(2400,4)]
          for h in (128,256) for i in range(21,41) for gap in (-1,0,1,2,3,4,6,12,22)]
    write('confirm',pair_header,pool.map(check_pair,jobs))


def dop_pair(a,w,gap):
    from scipy.integrate import solve_ivp
    from motion import field,K
    p=particles(2)
    x=initial(2,center(G,p,260.),13)
    m,q,d,gamma=p[0]
    f=55.
    y,s=evolve(G,p,x,drive(160,1800.,f,260.),f,256)
    assert not s[0]
    state=y[-1].ravel()
    seq=np.full(70,1800.)
    seq[:w]=a
    if gap>=0:seq[w+gap:2*w+gap]=a
    edges=np.r_[0,np.where(np.diff(seq)!=0)[0]+1,len(seq)]
    trace=[state.reshape(2,6)[:,:3]]
    def rhs(t,state):
        z=state.reshape(2,6)
        r=z[:,:3]
        v=z[:,3:]
        u=level*np.cos(2*np.pi*f*t)
        U=np.array([u,-u,u,-u,260.])
        if np.any((r[:,2]<.4)|(r[:,2]>6.1)) or np.max(np.linalg.norm(r[:,:2],axis=1))>2.5:
            raise ValueError('domain')
        e=np.array([field(*b,U,G) for b in r])
        rel=r[0]-r[1]
        sep=np.linalg.norm(rel)
        if sep<1000*d:raise ValueError('contact')
        drag=gamma*(1+.15*(1.2*d*.001*np.linalg.norm(v,axis=1)/1.82e-5)**.687)
        acc=1e6*q/m*e-drag[:,None]*v
        acc[:,2]-=9810.
        acc+=1e9*K*q*q/m/sep**3*np.array([rel,-rel])
        return np.column_stack((v,acc)).ravel()
    for lo,hi in zip(edges,edges[1:]):
        level=seq[lo]
        sol=solve_ivp(rhs,(lo/f,hi/f),state,method='DOP853',rtol=1e-9,atol=1e-10,
                      t_eval=np.linspace(lo/f,hi/f,(hi-lo)*128+1)[1:])
        assert sol.success
        trace.extend(sol.y.T.reshape(-1,2,6)[:,:,:3])
        state=sol.y[:,-1]
    r=np.diff(np.asarray(trace),axis=1)[:,0]
    np.savez_compressed(dest/f'dop_{a}_{w}_{gap}.npz',r=r,seq=seq)
    net=np.degrees(np.diff(np.unwrap(np.arctan2(r[:,1],r[:,0]))[[0,-1]])[0])
    return [a,w,gap,net,np.linalg.norm(r,axis=1).min(),np.linalg.norm(r[:,:2],axis=1).min(),
            min(np.linalg.norm(r[-1]+r[0]),np.linalg.norm(r[-1]-r[0]))]


def run_dop(pool):
    cases=[(2750,1,g) for g in (-1,0,1,4,12)]+[(2400,4,g) for g in (-1,1,12,22)]
    write('dop','level width gap net_deg min_mm min_xy_mm reset_mm',(dop_pair(*c) for c in cases))



def nonideal(job):
    kind,amount,seed,gap=job
    eps=np.random.default_rng(18000+seed).normal(size=2)*amount
    d=40*(1+eps) if kind=='d' else np.full(2,40.)
    ne=80000*(1+eps) if kind=='q' else 80000*(d/40)**2
    p=particles(2,d=d,ne=ne)
    x=initial(2,center(G,p,260),seed)
    k=32
    target=np.full(280*k,1800.)
    for start in ([160] if gap<0 else [160,161+gap]):
        target[start*k:(start+1)*k]=2750.
    if kind=='tau_ms':
        alpha=np.exp(-1000/(55*k*amount))
        for i in range(1,len(target)):
            target[i]=alpha*target[i-1]+(1-alpha)*target[i]
    S=drive(len(target),1800.,55.,260.)
    S[:,0]=target
    y,s=evolve(G,p,x,S,55.*k,4,temp=296.,seed=48000+seed,samples=4)
    if s[0]:return [*job,int(s[0]),s[2],*([np.nan]*4)]
    r=y[:,1,:3]-y[:,0,:3]
    start=160*128-1
    rest=np.linalg.norm(r[start]-r[start-128])
    r=r[start:]
    theta=np.degrees(np.unwrap(np.arctan2(r[:,1],r[:,0])))
    return [*job,0,s[2],np.linalg.norm(r[:,:2],axis=1).min(),theta[-1]-theta[0],
            min(np.linalg.norm(r[-1]+r[0]),np.linalg.norm(r[-1]-r[0])),rest]


def run_nonideal(pool):
    jobs=[(kind,a,i,gap) for kind,levels in [('tau_ms',[.5,1,2,5]),('d',[0,.01,.02,.05,.10,.20]),
          ('q',[.01,.02,.05,.10,.20])] for a in levels for i in range(41,61) for gap in (-1,1,12)]
    write('nonideal','kind amount seed gap status min_mm min_xy_mm net_deg reset_mm rest_mm',
          pool.map(nonideal,jobs))



def slew(job):
    tau,level,steps,seed,gap=job
    p=particles(2)
    x=initial(2,center(G,p,260),seed)
    S=drive(280*steps,1800.,55.,260.)
    t=(np.arange(len(S))+.5)/steps-160
    for start in ([0] if gap<0 else [0,1+gap]):
        scale=1000/(55*tau)
        S[:,0]+=(level-1800.)*(np.exp(-np.maximum(0,t-start-1)*scale)-np.exp(-np.maximum(0,t-start)*scale))
    y,s=evolve(G,p,x,S,55.*steps,1,temp=296.,seed=27000+seed)
    if s[0]:return [*job,int(s[0]),s[2],*([np.nan]*4)]
    r=y[:,1,:3]-y[:,0,:3]
    k=160*steps-1
    rest=np.linalg.norm(r[k]-r[k-steps])
    r=r[k:]
    angle=np.degrees(np.unwrap(np.arctan2(r[:,1],r[:,0])))
    return [*job,0,s[2],np.linalg.norm(r[:,:2],axis=1).min(),angle[-1]-angle[0],
            min(np.linalg.norm(r[-1]+r[0]),np.linalg.norm(r[-1]-r[0])),rest]


def run_slew(pool):
    jobs=[(tau,a,128,61,gap) for tau in (.5,1,2,5) for a in range(2350,3751,50) for gap in (-1,1,12)]
    write('slew','tau level steps seed gap status min_mm min_xy_mm net_deg reset_mm rest_mm',pool.map(slew,jobs))



def run_retune(pool):
    jobs=[(.5,a,h,i,gap) for h in (256,512) for a in (2750,3100)
          for i in range(62,82) for gap in (-1,1,12)]
    write('retune','tau level steps seed gap status min_mm min_xy_mm net_deg reset_mm rest_mm',pool.map(slew,jobs))


if __name__=="__main__":
    begin()
