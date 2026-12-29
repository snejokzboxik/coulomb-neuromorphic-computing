from pnn03_core import *
from sklearn.preprocessing import PolynomialFeatures
def selections():
    with (OUT/'selected.csv').open() as f:
        return {(int(x['N']),x['task'],x['family']):int(x['k']) for x in csv.DictReader(f)}

def setting(n,task,family):
    if family=='fixed':return base
    return banks()[family][SEL[n,task,family]]

def run(job):
    n,task,i=job
    raw=[dataset(task,i,j) for j in range(3)]
    U,Y=zip(*raw)
    cache={}
    rows=[]
    def row(name,v=-1.,te=-1.,status=0,split=-1,k=-1,sep=-1.,radius=-1.,cycles=0):
        rows.append(dict(N=n,task=task,seed=i,model=name,k=k,val=v,test=te,status=status,
                         split=split,sep=sep,radius=radius,cycles=cycles))
    def scoreit(name,X,**kw):
        v,w=fit(task,X,Y)
        row(name,v,loss(task,predict(w,X[2]),Y[2]),**kw)
    for name in ('fixed','gain','field','time','joint','hybrid'):
        par=setting(n,task,'fixed' if name=='hybrid' else name)
        k=SEL.get((n,task,name),0)
        key=(par,name=='hybrid')
        if key not in cache:
            X=[];status=0;sep=100.;radius=0.;split=-1
            for j,u in enumerate(U):
                if name=='hybrid':
                    first=cache[(base,False)][0]
                    if j>=len(first):
                        status=cache[(base,False)][1]
                        split=j
                        break
                    # Two physical passes. Digitally convert measured mean height and
                    # transverse variance into bounded commands for a second stream.
                    z=first[j]
                    u=np.clip(np.c_[(z[:,2]-center(G,particles(n),260.))/.08,
                                    (z[:,3]+z[:,4])/.03-.5],-1,1)
                q,s=stream(n,u,par,i+(3000 if name=='hybrid' else 0),j)
                sep=min(sep,s[2]);radius=max(radius,s[4])
                if q is None:
                    status=int(s[0]);split=j;break
                X.append(features(q))
                if i==CFG['confirm_start']:
                    np.savez_compressed(CACHE/f'example_{task}_{n}_{name}_{j}.npz',u=u,y=Y[j],q=q,st=s)
            cache[key]=X,status,split,sep,radius
        X,status,split,sep,radius=cache[key]
        cycles=(12 if task=='wave' else par[5])+(6 if name=='hybrid' else 0)
        kw=dict(k=k,sep=sep if n>1 else -1.,radius=radius,cycles=cycles)
        if status:row(name,status=status,split=split,**kw)
        else:scoreit(name,X,**kw)
        if name=='fixed':
            if status:row('untrained',status=status,split=split,**kw)
            else:
                z=(X[2][:,2]-center(G,particles(n),260.))/.08
                p=z[:,None] if task=='regression' else np.eye(3)[np.digitize(z,[-.3,.3])] if task=='sectors' else np.c_[-z,z]
                row('untrained',te=loss(task,p,Y[2]),**kw)
    if n==1:
        scoreit('linear',U)
        scoreit('polynomial',[PolynomialFeatures(2,include_bias=False).fit_transform(u) for u in U])
        reg=task=='regression'
        cls=MLPRegressor if reg else MLPClassifier
        best=np.inf
        for j in range(3):
            model=cls(hidden_layer_sizes=(16,),solver='adam',learning_rate_init=.01,
                      alpha=[.0001,.01,.1][j],max_iter=180,random_state=38000+10*i+j)
            model.fit(U[0],Y[0])
            pred=lambda x:model.predict(x)[:,None] if reg else model.predict_proba(x)
            v=loss(task,pred(U[1]),Y[1])
            if v<best:best=v;selected=model
        model=selected
        row('mlp',best,loss(task,pred(U[2]),Y[2]))
    return rows
if __name__=='__main__':
    SEL=selections()
    jobs('confirm',[(n,t,i) for i in range(CFG['confirm_start'],CFG['confirm_start']+CFG['confirm_count'])
                    for t in CFG['tasks'] for n in CFG['counts']],run)
