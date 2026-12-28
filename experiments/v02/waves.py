from tasks import *
from summary import write
def trial(job):
    n,seed,mode=job
    lab=[];Z=[];times=[];ctrl=[]
    for j,npts in enumerate(SIZES):
        # integer number of complete 20-symbol patterns in each independent stream
        u,t,_=data('wave',seed*10+j,20*(npts//20)+100)
        y,s=response(G,particles(n),np.r_[np.zeros(100),u],mode=mode,steps=64)
        assert not s[0]
        Y=t[119::20,None];lab.append(Y)
        X=y[219::20,:,:3]
        Z.append(X)
        R=u[100:].reshape(-1,20)
        ctrl.append(np.c_[R.std(1),abs(R).mean(1)])
    def acc(x):
        z=predict(x,lab)[0]
        return np.mean((z>.5)==lab[-1])
    rows=[]
    for sigma in [0.,.1,.5,1.,5.]:
        rng=np.random.default_rng(97+seed)
        H=[z+rng.normal(size=z.shape)*sigma*.001 for z in Z]
        S=[z.reshape(len(z),-1) for z in H]
        B=[z[:,:,[0,2]].reshape(len(z),-1) for z in H]
        O=[np.exp(-((z[:,:,0]-.1)**2+(z[:,:,2]-1.74)**2)/.25).mean(1)[:,None] for z in H]
        rows.append(job+[sigma,acc(S),acc(B),acc(O),acc(ctrl)])
    return rows
jobs=[[n,i,mode] for n in [2,8,16] for i in range(8) for mode in ['both','cap','quad']]
with ThreadPoolExecutor(6) as pool:
    write('wave_noise','N seed mode um xyz xz optical digital_moments'.split(),sum(pool.map(trial,jobs),[]))

