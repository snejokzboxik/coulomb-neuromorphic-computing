from responses import *
from concurrent.futures import ThreadPoolExecutor
import csv
G=load()
WASH=100
SIZES=(850,320,500)
def aligned(seed,sizes=SIZES):
    return [rngseq(10000+seed*10+j,n+WASH) for j,n in enumerate(sizes)]
def narma(u,n):
    x=(u+1)*.25;y=np.zeros(len(x))
    for j in range(n,len(y)):
        y[j]=(.4*y[j-1]+.4*y[j-1]*y[j-2]+.6*x[j]**3+.1) if n==2 else (.3*y[j-1]+.05*y[j-1]*y[j-n:j].sum()+1.5*x[j-n+1]*x[j]+.1)
    return y
def targets(u):
    x=np.array([np.roll(u,i) for i in range(1,11)]).T
    # Columns 0:10 linear, 10:20 P2, 20:30 all pairs of five previous symbols.
    t=[*x.T,*((3*x*x-1)/2).T,*[x[:,i]*x[:,j] for i in range(5) for j in range(i)]]
    t.extend([x[:,0]*x[:,1]<0,(x[:,:3]>0).sum(1)%2,*[narma(u,n) for n in [2,5,10]]])
    return np.array(t).T[WASH:]
def predict(X,Y,k=None,returnW=False):
    m=X[0].mean(0)
    B=[x-m for x in X]
    if k and B[0].shape[1]>k:
        H=np.linalg.eigh(B[0].T@B[0])[1][:,-k:]
        B=[x@H for x in B]
    sd=np.maximum(B[0].std(0),1e-7)
    X,V,T=[x/sd for x in B]
    avg=Y[0].mean(0)
    reg=[1e-5,.001,.1,10.,100.]
    weights=np.stack([np.linalg.solve(X.T@X+l*np.eye(len(sd)),X.T@(Y[0]-avg)) for l in reg])
    val=V@weights+avg
    ids=np.argmin(((val-Y[1])**2).mean(1),axis=0)
    i=np.arange(len(ids))
    return T@weights[ids,:,i].T+avg,val[ids,:,i].T,ids
def score(P,y):
    r=1-((P-y)**2).mean(0)/y.var(0)
    return np.r_[r[:10].clip(0).sum(),r[10:30].clip(0).sum(),((P[:,30:32]>.5)==y[:,30:32]).mean(0),np.sqrt(np.maximum(0,1-r[32:])),r[:30]]
def control(seq,name,k,seed):
    rng=np.random.default_rng(seed+67);H=rng.normal(size=(k,k))
    H*=.85/max(abs(np.linalg.eigvals(H)));a=rng.normal(size=k);b=rng.normal(size=k)*.3
    def make(u):
        x=np.zeros((len(u),k))
        for i,t in enumerate(u):
            v=H@x[i-1]+a*t+b
            x[i]=np.tanh(v) if name=='esn' else v
        if name=='delay':x=np.array([np.roll(u,j) for j in range(k)]).T
        if name=='poly':x=np.c_[u,np.roll(u,1),np.roll(u,2),np.roll(u,1)*np.roll(u,2),u*u,u**3]
        return x[WASH:]
    return [make(u) for u in seq]
def task(job):
    n,seed,A,mode,steps,noise=job
    seq=aligned(seed);Y=[targets(u) for u in seq];F=[];stat=[]
    rng=np.random.default_rng(seed+308)
    for j,u in enumerate(seq):
        warm=np.r_[np.zeros(100),u]
        y,s=response(G,particles(n),warm,steps=steps,mode=mode,A=A,samples=2)
        stat.append(s)
        if s[0]:return [],[job+[int(s[0]),j]]
        y=y[2*(100+WASH):]
        if noise:y[:,:,:3]+=rng.normal(size=y[:,:,:3].shape)*noise*.001
        z=features(y[1::2]);z['multi']=y[:,:,:3].reshape(len(y)//2,-1)
        z['coords6']=z['coords'];z['fixed6']=np.c_[z['com'],z['shape'][:,:3]]
        if n==2:
            z['distance']=np.linalg.norm(y[1::2,0,:3]-y[1::2,1,:3],axis=1)[:,None]
        if n>8:z={k:z[k] for k in ['coords','com','coords6','shape','fixed6']}
        F.append(z)
        if seed==0 and A==2500 and mode=='both' and steps==48 and not noise and n in (1,2,8):
            np.savez_compressed(out/f'rc{n}_{j}.npz',states=y,inputs=warm,targets=Y[j],physical=s)
    rows=[]
    for k in F[0]:
        X=[r[k] for r in F]
        P,_,_=predict(X,Y,6 if k=='coords6' else None)
        rows.append(job+[k,min(X[0].shape[1],6) if k=='coords6' else X[0].shape[1],scales(X[0]),min(r[2] for r in stat),max(r[4] for r in stat),*score(P,Y[-1])])
    if n==2 and mode=='both' and A==2500 and steps==48 and not noise:
        for k in ('esn','linear','delay','poly'):
            X=control(seq,k,6,seed)
            rows.append(job+[k,6,scales(X[0]),0,0,*score(predict(X,Y)[0],Y[-1])])
    return rows,[]
def batch(jobs,key):
    print(key,len(jobs),flush=True)
    with open(out/(key+'.csv'),'w',newline='') as fp,open(out/(key+'_reject.csv'),'w',newline='') as rej:
        wr=csv.writer(fp);w=csv.writer(rej)
        head='N seed peak mode steps noise_um'.split()
        wr.writerow(head+'readout columns PR min_mm radius_mm MC IPC2 XOR parity N2 N5 N10'.split()+['R%d'%i for i in range(30)])
        w.writerow(head+['status','split'])
        with ThreadPoolExecutor(6) as pool:
            for rows,fail in pool.map(task,jobs):
                wr.writerows(rows);w.writerows(fail);fp.flush()
if __name__=='__main__':
    batch([[n,i,2500,'both',48,0] for i in range(5) for n in (1,2,4,8,16,32)],'memory')
    batch([[n,i,2500,mode,48,0] for n in [2,8] for i in range(3) for mode in ['dip','hom','cap','phase','fm','quad','mix']]+[[2,i,A,'both',48,0] for i in range(3) for A in [1800,2000,2250,2750,3000,3250,3500,3750]]+[[2,i,2500,'both',s,0] for i in range(3) for s in (96,192)],'channels')
    batch([[n,i,2500,'both',48,0] for i in range(3) for n in [64,128]]+[[n,i,2500,'both',48,1] for i in range(3) for n in [1,2,4,8,16,32,64,128]],'large')

