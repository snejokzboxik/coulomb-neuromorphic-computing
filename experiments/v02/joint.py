from memory import *
from stability import conditional
from summary import write,read
def compute(job):
    n,A,seed=job
    seq=aligned(seed);Y=[targets(u) for u in seq];X=[]
    for u in seq:
        y,s=response(G,particles(n),np.r_[np.zeros(100),u],mode='both',A=float(A),steps=64)
        if s[0]:return job+[s[0]]+[np.nan]*9
        X.append(y[200:,:,:3].reshape(len(u)-100,-1))
    r=next(i for i in read('conditional') if int(i['N'])==n and float(i['A'])==A and float(i['gain'])==1.)
    return job+[0,scales(X[0]),float(r['exp_late']),*score(predict(X,Y)[0],Y[-1])[:7]]
def lyap(job):
    n,A,gain,seed,h=job
    P=particles(n);x=initial(n,center(G,P,260.))
    rng=np.random.default_rng(seed);delta=rng.normal(size=x.shape)
    scales=np.array([1.,1.,1.,500.,500.,500.])
    delta=delta/np.linalg.norm(delta)*1e-6*scales
    S=schedule(rngseq(31000+seed,4500),mode='both',gain=gain,A=A)
    logs=[]
    for j in range(0,len(S),10):
        def step(x):return evolve(G,P,x,S[j:j+10],80.,h)[0][-1]
        z=step(x+delta);x=step(x)
        norm=np.linalg.norm((z-x)/scales)
        if not np.isfinite(norm) or norm<1e-16:return job+[np.nan]*3
        delta=(z-x)*1e-6/norm
        logs.append(np.log(norm/1e-6)*8)
    return job+[np.mean(a) for a in np.split(np.array(logs),3)]
jobs=[[n,A,i] for n in [8,16] for A in range(2000,3751,250) for i in range(3)]
with ThreadPoolExecutor(6) as pool:
    write('joint','N A seed status PR exponent MC IPC2 XOR parity N2 N5 N10'.split(),list(pool.map(compute,jobs)))
    params=[[int(i['N']),float(i['A']),float(i['gain']),j,h] for i in read('conditional') if float(i['exp_late'])>0 for j in [1,2] for h in [64,128]]
    write('long','N A gain seed steps e1 e2 e3'.split(),list(pool.map(lyap,params)))

