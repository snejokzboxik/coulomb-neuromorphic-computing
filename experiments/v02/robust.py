from memory import *
def run(job):
    key,sigma,seed=job
    g=CACHE[key] if key in CACHE else G
    rng=np.random.default_rng(777+seed)
    seq=aligned(seed%5);Y=[targets(u) for u in seq]
    n=2;fac=1+sigma*np.clip(rng.normal(size=n),-3,3)
    p=particles(n,40*fac if key=='d' else 40,80000*fac if key in ('q','comp') else 80000,2200*fac if key=='rho' else 2200)
    if key=='loss':p=particles(1)
    X=[];clean=[]
    for u in seq:
        w=np.r_[np.zeros(100),u];S=schedule(w,mode='both')
        if key=='rf':S[:,0]*=1+sigma*rng.normal(size=len(w))
        if key=='phase':S[:,5]=sigma*rng.normal(size=len(w))
        if key=='freq':S[:,1]*=1+sigma*rng.normal(size=len(w))
        if key=='band':
            for i in range(1,len(S)):S[i]=S[i-1]+sigma*(S[i]-S[i-1])
        if key=='drift':p[:,1]=80000*e*(1-sigma)
        x=initial(len(p),center(g,p,260.))
        if key=='initial':x[:,:3]+=rng.normal(size=(2,3))*sigma
        if key=='comp':S[:,2]*=np.clip((80000*e/particles()[0,0])/np.mean(p[:,1]/p[:,0]),.94,1.1)
        y,s=evolve(g,p,x,S,80.,48,flow=sigma if key=='flow' else 0.,temp=sigma if key=='thermal' else 0.,seed=int(rng.integers(1,100000)))
        if s[0]:return job+[s[0]]+[np.nan]*6
        pos=y[200:,:,:3].reshape(len(u)-WASH,-1)
        if key=='camera':pos+=rng.normal(size=pos.shape)*sigma*.001
        if key=='loss':pos=np.tile(pos,(1,2))
        X.append(pos)
    def metrics(y):
        v=score(y,Y[-1])
        return v[0],v[2],v[6]
    base=CLEAN[seed%5]
    return job+[0,*metrics(predict(base[:2]+X[2:],Y)[0]),*metrics(predict(X,Y)[0])]
if __name__=='__main__':
    CACHE={name:load(name) for name in ['offset','medium','fine','shell']}
    CLEAN={i:[response(G,particles(2),np.r_[np.zeros(100),u],mode='both')[0][200:,:,:3].reshape(len(u)-WASH,-1) for u in aligned(i)] for i in range(5)}
    jobs=[[k,v,i] for k in ('d','q','rho','comp') for v in [.01,.02,.05,.10,.20] for i in range(12)]
    for k,vals in dict(rf=[.001,.01],freq=[.001,.01],phase=[.001,.01],band=[.25,.5],initial=[.01,.05],camera=[.1,.5,1,5,10],flow=[1.,5.],drift=[.01,.05],loss=[1.],thermal=[296.],offset=[.03],fine=[0.],medium=[0.],shell=[0.]).items():
        jobs+=[[k,v,i] for v in vals for i in range(5)]
    with ThreadPoolExecutor(7) as pool:rows=list(pool.map(run,jobs))
    with open(out/'robust.csv','w',newline='') as fp:
        w=csv.writer(fp);w.writerow('key level seed status MC_frozen XOR_frozen N10_frozen MC_refit XOR_refit N10_refit'.split());w.writerows(rows)


