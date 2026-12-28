from memory import *
from summary import write
def trial(job):
    seed,peak,steps,thermal=job
    seq=aligned(seed);Y=[targets(u) for u in seq];X=[]
    for j,u in enumerate(seq):
        y,s=response(G,particles(16),np.r_[np.zeros(100),u],mode='both',A=float(peak),steps=steps,noise=thermal,seed=100*seed+j)
        if s[0]:return [job+[0,s[0]]+[np.nan]*7]
        X.append(y[200:,:,:3].reshape(len(u)-WASH,-1))
    rows=[]
    for camera in [0.,.01,.1,.5,1.]:
        rng=np.random.default_rng(seed+99)
        Z=[z+camera*.001*rng.normal(size=z.shape) for z in X]
        rows.append(job+[camera,0,*score(predict(Z,Y)[0],Y[-1])[:7]])
    return rows
if __name__=='__main__':
    jobs=[[i,A,h,t] for i in range(31,36) for A in [2500,3750] for h,t in [(64,0.),(128,0.),(64,296.)]]
    with ThreadPoolExecutor(5) as pool:res=list(pool.map(trial,jobs))
    write('precision','seed peak steps temperature camera_um status MC IPC2 XOR parity N2 N5 N10'.split(),sum(res,[]))

