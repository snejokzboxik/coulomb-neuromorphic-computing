from train import *
from summary import read,write,stats
def compare(seed):
    seq=aligned(seed);Y=[targets(u) for u in seq]
    rows=[]
    for k in ('linear','esn','delay'):
        X=control(seq,k,24,seed)
        rows.append([seed,k,24,0,*score(predict(X,Y)[0],Y[-1])[:7]])
    for name,g,steps in [('base',G,96),('fine',load('fine'),96),('refined',G,192)]:
        X=[];null=[]
        for u in seq:
            y,s=response(g,particles(8),np.r_[np.zeros(100),u],steps=steps,mode='both')
            assert not s[0]
            z=y[200:,:,:3].reshape(len(u)-100,-1);X.append(z)
            null.append(np.roll(z,173,axis=0))
        rows.append([seed,name,24,steps,*score(predict(X,Y)[0],Y[-1])[:7]])
        if name=='base':rows.append([seed,'misaligned',24,steps,*score(predict(null,Y)[0],Y[-1])[:7]])
    # Independent replicas in eight separate identical traps have coincident responses
    X=[response(G,particles(),np.r_[np.zeros(100),u],mode='both')[0][200:,0,:3] for u in seq]
    rows.append([seed,'replicas',24,48,*score(predict([np.tile(z,(1,8)) for z in X],Y)[0],Y[-1])[:7]])
    return rows
def confirm(job):
    tag,seed=job
    params=pars[6 if tag=='tuned' else 0].copy()
    if tag=='gain_only':params[2:]=pars[6,2:]
    if tag=='field_only':params[:2]=pars[6,:2]
    A,dc,gx,gz=params
    dat=[generate('regression',n,25000+10*seed+i) for i,n in enumerate((250,150,300))]
    p=particles(2)
    rows=[]
    for steps in [48,192]:
        start,s=evolve(G,p,initial(2,center(G,p,dc)),drive(250,A,80.,dc),80.,steps)
        seq=[];Y=[]
        for x,y in dat:
            z=[]
            for u,v in x:
                S=drive(4,A,80.,dc);S[:,3]+=gx*u;S[:,2]+=gz*v
                w,s=evolve(G,p,start[-1],S,80.,steps)
                assert not s[0]
                z.append(w[-1,:,:3].ravel())
            seq.append(np.array(z));Y.append(y[:,None])
        for sigma in [0,.01,.1,1.]:
            rng=np.random.default_rng(73+seed)
            X=[z+rng.normal(size=z.shape)*sigma/1000 for z in seq]
            pred=predict(X,Y)[0]
            rows.append([seed,tag,steps,sigma,np.sqrt(np.mean((pred-Y[-1])**2))/Y[-1].std()])
    return rows
if __name__=='__main__':
    with ThreadPoolExecutor(6) as pool:
        res=list(pool.map(compare,range(5)))
        write('rc_check','seed control dimension steps MC IPC2 XOR parity N2 N5 N10'.split(),sum(res,[]))
        res=list(pool.map(confirm,[(tag,i) for tag in ['fixed','tuned','field_only','gain_only'] for i in range(6)]))
        write('confirm','seed model steps noise NRMSE'.split(),sum(res,[]))

