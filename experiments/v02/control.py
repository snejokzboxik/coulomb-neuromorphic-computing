from memory import *
from scipy.spatial.distance import pdist
def vec(x,p):
    i,j=np.triu_indices(len(p),1)
    r=(x[i,:3]-x[j,:3])*.001
    l=np.linalg.norm(r,axis=1)
    v=r/l[:,None]
    return (K*(p[i,1]*p[j,1]/l**3)[:,None,None]*(3*v[:,None,:]*v[:,:,None]-np.eye(3))).ravel()
def baseline(n):
    p=particles(n)
    x,s=evolve(G,p,initial(n,center(G,p,260)),drive(400,2500.),80.,64)
    # use common 2500 V on all following steps
    x,s=evolve(G,p,x[-1],drive(300,2500.),80.,64)
    assert not s[0],(n,s)
    return p,x[-1]
def columns(n,h):
    p,x=baseline(n)
    def fn(v):
        s=drive(10,2500.)
        s[:,0]+=v[0];s[:,2]+=v[1];s[:,3]+=v[2];s[:,4]+=v[3]
        s[:,5]+=v[4]/2500
        y,st=evolve(G,p,x,s,80.,64)
        assert not st[0]
        return vec(y[-1],p)
    return np.array([(fn(v)-fn(-v))/(2*h) for v in np.eye(5)*h]).T
def linear(n,mode='both'):
    p,x=baseline(n)
    def fn(y,t):
        return evolve(G,p,y.reshape(n,6),schedule(np.array([t]),mode=mode),80.,64)[0][-1].ravel()
    h=1e-5
    M=np.array([(fn(x.ravel()+b,0)-fn(x.ravel()-b,0))/(2*h) for b in np.eye(n*6)*h]).T
    B=(fn(x,h)-fn(x,-h))/(2*h)
    def step(u):
        state=np.zeros_like(B);Z=[]
        for v in u:
            state=M@state+B*v;Z.append(state.reshape(n,6)[:,:3].ravel())
        return np.array(Z[WASH:])
    return step,max(abs(np.linalg.eigvals(M))),np.linalg.norm(fn(x,0)-x.ravel())
if __name__=='__main__':
    rows=[];lin=[];exc=[]
    for n in [2,4,8,16,32,64,128]:
        a=columns(n,.05);b=columns(n,.025)
        for k in [2,4,5]:
            s=np.linalg.svd(b[:,:k],compute_uv=False)
            rows.append([n,k,sum(s>1e-5*s[0]),np.linalg.norm(b-a)/np.linalg.norm(b),*np.pad(s,(0,5-k))])
        if n>16:continue
        step,mu,res=linear(n)
        for seed in range(5):
            seq=aligned(seed)
            Y=[targets(u) for u in seq];X=[step(u) for u in seq]
            lin.append([n,seed,mu,res,*score(predict(X,Y)[0],Y[-1])[:7]])
        p,x=baseline(n)
        for key in ['hom','dip','cap','quad','fm','phase','both']:
            u=rngseq(62,100);v=0*u
            y=response(G,p,u,start=x,mode=key)[0][:,:,:3]
            ref=response(G,p,v,start=x,mode=key)[0][:,:,:3]
            shift=y-ref
            cm=shift.mean(1,keepdims=True)
            exc.append([n,key,np.sqrt(np.mean(cm**2))*1000,np.sqrt(np.mean((shift-cm)**2))*1000])
    for name,header,data in [('jacobian','N channels rank discrepancy s1 s2 s3 s4 s5',rows),('linear','N seed mu residual MC IPC2 XOR parity N2 N5 N10',lin),('excitation','N mode com_um relative_um',exc)]:
        with open(out/(name+'.csv'),'w',newline='') as fp:
            w=csv.writer(fp);w.writerow(header.split());w.writerows(data)


