"""Equal-budget bounded search on training and validation streams only."""
from probe import *
from scipy.special import ndtr
from scipy.spatial.distance import cdist

def pars(task,v):
    a,f,d,g,b,L,m=choices[task]
    return (a+v[0]*260,f+v[1]*8,d+v[2]*15,g+v[3]*115,b+v[4]*7,L,m)
def bayes(P,Y,rng):
    Z=rng.uniform(-1,1,(384,5))
    # Fixed kernel and a nugget. Include physical failures in the loss.
    def kernel(A,B):return np.exp(-.5*cdist(A,B,'sqeuclidean'))
    K=kernel(P,P)+.002*np.eye(len(P))
    c=kernel(Z,P)
    h=np.linalg.solve(K,c.T).T
    sd=np.sqrt(np.maximum(1e-9,1-(c*h).sum(1)))
    y=(Y-np.mean(Y))/max(.01,np.std(Y))
    delta=min(y)-h@y
    w=delta/sd
    return Z[np.argmax(delta*ndtr(w)+sd*np.exp(-w*w/2)/np.sqrt(2*np.pi))]
def optimize(job):
    task,i,method=job
    rows=[]
    rng=np.random.default_rng(65800+i)
    P=[];Y=[]
    def call(v):
        v=np.clip(v,-1,1)
        p=pars(task,v)
        a=trial(2,task,i,p)
        val=1. if a['status'] else a['val']
        P.append(v.copy());Y.append(val)
        rows.append(dict(task=task,seed=i,method=method,step=len(rows),score=val,status=a['status'],
                         **dict(zip('A f dc ga gd L mask'.split(),p))))
        return val
    for v in np.vstack((np.zeros(5),rng.uniform(-1,1,(5,5)))):call(v)
    pop=np.array(P);err=np.array(Y)
    while len(Y)<24:
        if method=='random':call(rng.uniform(-1,1,5))
        elif method=='gp':call(bayes(np.array(P),np.array(Y),rng))
        elif method=='de':
            j=len(Y)%6
            a,b,c=rng.choice(np.delete(np.arange(6),j),3,replace=False)
            z=pop[a]+.75*(pop[b]-pop[c])
            mask=rng.random(5)<.8
            mask[rng.integers(5)]=True
            score=call(np.where(mask,z,pop[j]))
            if score<err[j]:pop[j]=P[-1];err[j]=score
        else:
            # Two symmetric probes estimate a stochastic directional derivative.
            cur=P[np.argmin(Y)]
            h=.16
            d=rng.choice([-1.,1.],5)
            plus=call(cur+h*d);minus=call(cur-h*d)
            call(cur-1.2*(plus-minus)/(2*h)*d)
    return rows

def confirm_opt(job):
    task,i=job
    rows=[]
    for method in ('random','gp','de','spsa','pilot','gain'):
        if method=='pilot':p=choices[task]
        elif method=='gain':p=banks()['gain'][5 if task=='xor' else 3]
        else:p=selected[task,method]
        rows.append(dict(task=task,seed=i,method=method,**trial(2,task,i,p,final=True)))
    return rows

if __name__=='__main__':
    methods=('random','gp','de','spsa')
    r=jobs('search',[(t,i,m) for t in choices for i in range(500,504) for m in methods],optimize)
    selected={}
    def choose(job):
        task,method=job
        top=[min((x for x in r if x['task']==task and x['method']==method and x['seed']==i),key=lambda x:x['score']) for i in range(500,504)]
        rows=[]
        for k,x in enumerate(top):
            p=tuple(x[a] for a in 'A f dc ga gd L mask'.split())
            z=[trial(2,task,i,p) for i in range(510,514)]
            rows.append(dict(x,candidate=k,holdout=np.mean([a['val'] if not a['status'] else 1. for a in z])))
        return rows
    winners=jobs('shortlist',[(t,m) for t in choices for m in methods],choose)
    for t in choices:
        for m in methods:
            row=min((x for x in winners if x['task']==t and x['method']==m),key=lambda x:x['holdout'])
            selected[t,m]=tuple(row[a] for a in 'A f dc ga gd L mask'.split())
    jobs('opt_test',[(t,i) for t in choices for i in range(520,550)],confirm_opt)

